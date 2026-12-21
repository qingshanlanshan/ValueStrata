// Unified benchmark: TerarkDB engines (engine/, TerarkDB 1.4 on RocksDB 5.18).
//   --system=terark  stock TerarkDB key-value separation: flat value space,
//                    garbage-ratio GC, value rebuilds in key compactions,
//                    iterator scans (one value lookup per key)
//   --system=ours    ValueStrata: value tree with a fixed shape (--vt_runs,
//                    --vt_caps_mb), key-tree shape (--kt_runs, --kt_caps_mb),
//                    ScanValues scans (one sequential read per run and file),
//                    optional dual-path point lookups (--vt_spec_aio)
// Values of at least --blob_size bytes are separated in both.
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

#include "bench_core.h"
#include "rocksdb/cache.h"
#include "rocksdb/db.h"
#include "rocksdb/filter_policy.h"
#include "rocksdb/options.h"
#include "rocksdb/perf_context.h"
#include "rocksdb/iostats_context.h"
#include "rocksdb/perf_level.h"
#include "rocksdb/statistics.h"
#include "rocksdb/table.h"
#include "rocksdb/env.h"
#include "rocksdb/flush_block_policy.h"
#include "rocksdb/rate_limiter.h"
#include "table/block_builder.h"

using namespace TERARKDB_NAMESPACE;
namespace TERARKDB_NAMESPACE {
// db/value_tree.h (engine-internal header).
void SetValueCacheFill(bool on);
void SetValueTreeVersionRefreshMs(uint64_t ms);
void SetValueTreeSpecAio(bool on);
void SetValueTreeSpecStats(bool on);
void ValueTreeSpecStatsStart();
void ValueTreeSpecStatsStop();
std::string DescribeValueTreeSpecStats();
void SetKeyTreePlainSize(bool on);
void SetKeyTreeShape(const std::vector<int>& runs, const std::vector<uint64_t>& caps);
// util/file_reader_writer.cc: this thread's SSD (direct-I/O) reads: count, device bytes, time.
extern thread_local uint64_t g_rafr_reads, g_rafr_bytes, g_rafr_ns;
// table/block_based_table_reader.cc: value-tree extent read counters.
extern std::atomic<uint64_t> g_vs_extent[9];
}  // namespace TERARKDB_NAMESPACE

DEFINE_string(system, "ours", "ours | terark");
DEFINE_string(vt_runs, "8,3,1", "ours: value-tree run limits n_1,...,n_L (no value-tree level 0)");
DEFINE_string(vt_caps_mb, "1024,8192,32768",
              "ours: value-tree capacities C_1,...,C_L in MB");
DEFINE_int64(target_blob_file_mb, 64, "value SST size (MB)");
DEFINE_int64(blob_size, 8,
             "KV-separation threshold: values of at least this many bytes are separated, smaller ones stay in the "
             "key tree; default 8 with blob_large_key_ratio 1 = every value at least as large as its key");
DEFINE_bool(vt_spec_aio, false,
            "ours: dual-path point lookups - when the key-tree search first reads the SSD, the lookup locates the "
            "value's data block in the value tree in memory (Bloom filters on value SSTs) and submits its read "
            "asynchronously (Linux AIO with direct I/O, io_uring with buffered I/O), then waits for it only if the "
            "key tree finds a separated value; the value is used if its sequence number matches");
DEFINE_bool(vt_spec_stats, false,
            "point-lookup statistics over the measured test (with or without --vt_spec_aio): per point-lookup path "
            "counts and latency percentiles, key-tree / value-fetch SSD reads, dual-path waits and reads "
            "(SPEC_STATS/SPEC_PATH/SPEC_TASK lines), and process CPU, /proc/self/io and device reads (SPEC_PROC); "
            "times every direct SSD read");
DEFINE_bool(kt_plain_size, false,
            "size key-tree levels by key-tree bytes (TerarkDB counts the separated values a key SST points to: "
            "FileSizeWithBlob)");
DEFINE_string(kt_caps_mb, "",
              "key-tree level capacities C_1,...,C_L in MB (level 1 target and per-level multipliers; levels below "
              "the last get x10). Empty: --l1_mb and x10 per level");
DEFINE_string(kt_runs, "",
              "key-tree run limits n_1,...,n_K, one per --kt_caps_mb level: the key-tree shape of value_tree.h "
              "(logical level j = n_j physical levels, partial compaction; num_levels = 1 + sum). Empty: leveled");
DEFINE_int32(l0_trigger, 0, "key-tree level-0 file count that starts a compaction (0 = TerarkDB's 4)");
DEFINE_bool(vt_pace, false,
            "ours and --kv_mech, optional (off by default): write pacing, flush and compaction writes limited to "
            "the rate the shape needs, (1 + sum_i T_i/n_i) x the user bytes written per second over the last 10 s; "
            "no limit while no point or range lookup runs (load, post-load drain, idle)");
DEFINE_double(vt_pace_w, 0,
              "ours, --vt_pace: rewrite factor W from the cost model (1 + sum_i f_i T_i/n_i, f_i = survival); 0 = "
              "1 + sum_i T_i/n_i from --vt_runs/--vt_caps_mb");
DEFINE_bool(kv_mech, false,
            "TerarkDB mode (--system=terark) with ValueStrata's own data blocks for large values (ValueStrata's "
            "log choice); with --vt_pace, the log's rewrite factor is W = 1 + (1-g)/g, g = --terark_gc_ratio (GC "
            "rewrites a file's live share (1-g) to reclaim its garbage g)");
DEFINE_int32(vt_pace_fixed_mb, 0,
             "ours, --vt_pace: a fixed limit (MB/s) instead of W x ingest, with the same lifting "
             "(no lookups, write stalls); 0 = derived");
DEFINE_bool(vt_drain_after_load, false,
            "ours, prepare: after the load, drain every value-tree run above the last level into the last "
            "level (value_tree_drain_all), so the workload starts from the model's steady state");
DEFINE_double(terark_gc_ratio, 0.2, "terark: garbage ratio that starts GC (0.2, as BlobDB's force threshold; this TerarkDB branch defaults to 0.05)");
DEFINE_bool(scan_values, true, "ours: scans use DB::ScanValues (false: plain iterator)");

namespace {
// A value of at least this many bytes gets a data block of its own (ours and --kv_mech).
constexpr size_t kOwnBlockBytes = 4096;
// Lowest paced rate (MB/s), for foreground phases without updates (--vt_pace).
constexpr int64_t kPaceMinMb = 64;
// WaitIdle: consecutive idle polls (50 ms each), and the time after which a pending-GC count alone stops the wait.
constexpr int kIdleQuietPolls = 20;
constexpr int64_t kIdleMaxS = 600;
// Version refresh of value-tree compactions (ms, value_tree.h); stock TerarkDB keeps the stock rules (0).
constexpr uint64_t kVersionRefreshMs = 1000;

// RocksDB's size policy (block_size, 10 % deviation), plus a block boundary before and after every value of at least
// `big` bytes. With 4 KB blocks and log-normal values, a lookup's block often carries a neighbour's large value; a
// large value alone in its block lets a point lookup read about the value only.
class OwnBlockPolicy : public FlushBlockPolicy {
 public:
  OwnBlockPolicy(const BlockBasedTableOptions& t, const BlockBuilder& b, size_t big)
      : size_(FlushBlockBySizePolicyFactory::NewFlushBlockPolicy(t.block_size, t.block_size_deviation, b)),
        b_(b), big_(big) {}
  bool Update(const Slice& key, const Slice& value) override {
    const bool by_size = size_->Update(key, value);
    const bool large = value.size() >= big_;
    const bool flush = !b_.empty() && (by_size || large || last_large_);
    last_large_ = large;
    return flush;
  }
 private:
  std::unique_ptr<FlushBlockPolicy> size_;
  const BlockBuilder& b_;
  const size_t big_;
  bool last_large_ = false;
};
class OwnBlockPolicyFactory : public FlushBlockPolicyFactory {
 public:
  explicit OwnBlockPolicyFactory(size_t big) : big_(big) {}
  const char* Name() const override { return "OwnBlockPolicyFactory"; }
  FlushBlockPolicy* NewFlushBlockPolicy(const BlockBasedTableOptions& t, const BlockBuilder& b) const override {
    return new OwnBlockPolicy(t, b, big_);
  }
 private:
  const size_t big_;
};
// Point and range lookups so far (the pacer limits background writes only while lookups run: a load or a pause has
// none, so compaction there runs unpaced).
std::atomic<uint64_t> g_lookups{0};
// --vt_pace: value-tree compaction compacts sorted runs sequentially, so unpaced it writes at the SSD's full speed in
// bursts and point lookups wait behind them. The shape rewrites each ingested byte about W = 1 + sum_i T_i/n_i times
// (one flush, then T_i/n_i per value-tree level, T_1 = C_1 / write buffer), so maintenance needs W x ingest on
// average; the pacer spends exactly that, evenly. Every second it sets the rate limiter to max(kPaceMinMb,
// W x ingest), ingest = user bytes written over the last 10 s; with no point or range lookup in that window (the
// load, the post-load drain, the pause) the limit is lifted, and while the engine delays or stops writes it is lifted
// too, so pacing never causes a write stall (a stall would lower the ingest and with it the limit).
class Pacer {
 public:
  Pacer(DB* db, std::shared_ptr<RateLimiter> rl, std::shared_ptr<Statistics> st, double w, int64_t fixed)
      : db_(db), rl_(std::move(rl)), st_(std::move(st)), w_(w), fixed_(fixed), th_([this] { Loop(); }) {}
  ~Pacer() {
    { std::lock_guard<std::mutex> g(mu_); stop_ = true; }
    cv_.notify_all();
    th_.join();
  }
  double w() const { return w_; }
  // Time-weighted mean of the paced rate (MB/s) and the share of time paced, since the last call.
  std::string Summary() {
    std::lock_guard<std::mutex> g(mu_);
    char b[200];
    snprintf(b, sizeof b, "paced %.0f of %.0f s, mean limit %.0f MB/s, mean ingest %.1f MB/s, limit range %.0f-%.0f MB/s, "
             "lifted for write stalls %.0f s",
             paced_s_, total_s_, paced_s_ > 0 ? rate_s_ / paced_s_ : 0.0, paced_s_ > 0 ? ingest_s_ / paced_s_ : 0.0,
             lo_ < 1e18 ? lo_ : 0.0, hi_, stalled_s_);
    paced_s_ = total_s_ = rate_s_ = ingest_s_ = hi_ = stalled_s_ = 0; lo_ = 1e18;
    return b;
  }
  // "No limit" is a finite rate above what the SSD writes: the generic limiter carries unused credit over (up to two
  // refills), so an effectively infinite rate would bank a huge credit that a lower rate set later cannot take back.
  static constexpr int64_t kUnlimited = int64_t(2) << 30;

 private:
  uint64_t Ops() const { return g_lookups.load(std::memory_order_relaxed); }
  void Loop() {
    std::deque<std::pair<uint64_t, uint64_t>> win;  // (bytes written, foreground ops), one per second
    int64_t cur = kUnlimited;
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(1), [this] { return stop_; })) {
      win.emplace_back(st_->getTickerCount(BYTES_WRITTEN), Ops());
      if (win.size() > 11) win.pop_front();
      const double secs = double(win.size() - 1);
      const bool active = secs > 0 && win.back().second > win.front().second;
      const double ingest = secs > 0 ? double(win.back().first - win.front().first) / secs : 0;
      uint64_t delayed = 0, stopped = 0;
      db_->GetIntProperty("rocksdb.actual-delayed-write-rate", &delayed);
      db_->GetIntProperty("rocksdb.is-write-stopped", &stopped);
      const bool stalled = delayed > 0 || stopped > 0;
      stalled_s_ += stalled;
      const int64_t paced = fixed_ > 0 ? fixed_ : std::max(kPaceMinMb << 20, int64_t(w_ * ingest));
      const int64_t rate = active && !stalled ? paced : kUnlimited;
      if (rate != cur && (rate == kUnlimited || cur == kUnlimited || std::abs(double(rate - cur)) > 0.05 * cur)) {
        rl_->SetBytesPerSecond(rate);
        cur = rate;
      }
      total_s_ += 1;
      if (cur != kUnlimited) {
        const double mb = double(cur) / (1 << 20);
        paced_s_ += 1; rate_s_ += mb; ingest_s_ += ingest / (1 << 20);
        lo_ = std::min(lo_, mb); hi_ = std::max(hi_, mb);
      }
    }
  }
  DB* const db_;
  std::shared_ptr<RateLimiter> rl_;
  std::shared_ptr<Statistics> st_;
  const double w_;
  const int64_t fixed_;  // bytes/s; 0 = W x ingest
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  double paced_s_ = 0, total_s_ = 0, rate_s_ = 0, ingest_s_ = 0, lo_ = 1e18, hi_ = 0, stalled_s_ = 0;
  std::thread th_;  // last: starts after the members it uses
};
template <class T>
std::vector<T> ParseList(const std::string& s) {
  std::vector<T> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(T(std::stod(tok)));
  }
  return out;
}
}  // namespace

// --vt_spec_stats: process-level costs over the measured test.
namespace specproc {
struct Snap {
  double user_s = 0, sys_s = 0, client_cpu_s = 0;
  uint64_t io_read_bytes = 0, io_syscr = 0, dev_reads = 0, dev_sectors = 0, dev_read_ms = 0;
  int64_t wall_us = 0;
};
inline Snap g_start;
inline Snap Take() {
  Snap s;
  rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    s.user_s = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6;
    s.sys_s = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
  }
  timespec ts;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) s.client_cpu_s = ts.tv_sec + ts.tv_nsec / 1e9;
  std::ifstream io("/proc/self/io");
  std::string k;
  uint64_t v;
  while (io >> k >> v) {
    if (k == "read_bytes:") s.io_read_bytes = v;
    else if (k == "syscr:") s.io_syscr = v;
  }
  struct stat st;
  if (stat(FLAGS_path.c_str(), &st) == 0) {
    std::ifstream ds("/proc/diskstats");
    std::string line;
    while (std::getline(ds, line)) {
      unsigned ma, mi;
      char name[64];
      unsigned long long f[4];
      if (sscanf(line.c_str(), "%u %u %63s %llu %llu %llu %llu", &ma, &mi, name, &f[0], &f[1], &f[2], &f[3]) == 7 &&
          ma == major(st.st_dev) && mi == minor(st.st_dev)) {
        s.dev_reads = f[0]; s.dev_sectors = f[2]; s.dev_read_ms = f[3];
      }
    }
  }
  s.wall_us = bench::NowUs();
  return s;
}
}  // namespace specproc
inline void SpecProcStart() {
  ValueTreeSpecStatsStart();
  specproc::g_start = specproc::Take();
}
inline void SpecProcEnd() {
  ValueTreeSpecStatsStop();
  const specproc::Snap e = specproc::Take(), &b = specproc::g_start;
  const double wall = (e.wall_us - b.wall_us) / 1e6;
  printf("SPEC_PROC wall_s=%.1f user_cpu_s=%.2f sys_cpu_s=%.2f client_thread_cpu_s=%.2f "
         "proc_read_bytes=%" PRIu64 " proc_read_syscalls=%" PRIu64 " dev_reads=%" PRIu64 " dev_read_kb=%" PRIu64
         " dev_read_ms=%" PRIu64 "\n",
         wall, e.user_s - b.user_s, e.sys_s - b.sys_s, e.client_cpu_s - b.client_cpu_s,
         e.io_read_bytes - b.io_read_bytes, e.io_syscr - b.io_syscr, e.dev_reads - b.dev_reads,
         (e.dev_sectors - b.dev_sectors) / 2, e.dev_read_ms - b.dev_read_ms);
  printf("%s", DescribeValueTreeSpecStats().c_str());
  fflush(stdout);
}

class TerarkEngine {
 public:
  const char* Name() const { return FLAGS_system.c_str(); }
  bool ours() const { return FLAGS_system == "ours"; }
  std::string Config() const {
    char b[1024];
    if (ours()) {
      snprintf(b, sizeof b,
               "TerarkDB 1.4 + value tree: runs=%s caps_mb=%s value_sst=%lldMB blob_size=%lld scan_values=%d "
               "dual_path=%d | key tree: plain_size=%d caps_mb=%s runs=%s l0_trigger=%d",
               FLAGS_vt_runs.c_str(), FLAGS_vt_caps_mb.c_str(), (long long)FLAGS_target_blob_file_mb,
               (long long)FLAGS_blob_size, int(FLAGS_scan_values), int(FLAGS_vt_spec_aio), int(FLAGS_kt_plain_size),
               FLAGS_kt_caps_mb.empty() ? "default" : FLAGS_kt_caps_mb.c_str(),
               FLAGS_kt_runs.empty() ? "leveled" : FLAGS_kt_runs.c_str(), FLAGS_l0_trigger);
    } else {
      snprintf(b, sizeof b,
               "TerarkDB 1.4 stock separation: gc_ratio=%.2f value_sst=%lldMB blob_size=%lld kv_mech=%d | key tree: "
               "plain_size=%d caps_mb=%s runs=%s l0_trigger=%d",
               FLAGS_terark_gc_ratio, (long long)FLAGS_target_blob_file_mb, (long long)FLAGS_blob_size,
               int(FLAGS_kv_mech), int(FLAGS_kt_plain_size), FLAGS_kt_caps_mb.empty() ? "default" : FLAGS_kt_caps_mb.c_str(),
               FLAGS_kt_runs.empty() ? "leveled" : FLAGS_kt_runs.c_str(), FLAGS_l0_trigger);
    }
    return b;
  }
  bool Open(bool fresh, std::string* err) {
    fresh_ = fresh;
    drained_ = false;
    Options o;
    o.create_if_missing = true;
    o.compression = kNoCompression;
    o.bottommost_compression = kNoCompression;
    o.write_buffer_size = size_t(FLAGS_write_buffer_mb) << 20;
    o.compaction_style = kCompactionStyleLevel;
    o.num_levels = 7;
    o.max_bytes_for_level_base = uint64_t(FLAGS_l1_mb) << 20;
    o.max_bytes_for_level_multiplier = 10;
    SetKeyTreeShape({}, {});
    if (!FLAGS_kt_runs.empty()) {  // the key-tree shape (capacities and run limits, value_tree.h)
      auto runs = ParseList<int>(FLAGS_kt_runs);
      auto caps = ParseList<uint64_t>(FLAGS_kt_caps_mb);
      if (runs.size() != caps.size() || runs.empty()) {
        *err = "--kt_runs needs one run limit per --kt_caps_mb level";
        return false;
      }
      for (auto& c : caps) c <<= 20;
      SetKeyTreeShape(runs, caps);
      o.num_levels = 1;
      for (int n : runs) o.num_levels += std::max(1, n);
    } else if (!FLAGS_kt_caps_mb.empty()) {  // leveled key tree with the given level capacities
      auto caps = ParseList<uint64_t>(FLAGS_kt_caps_mb);
      // level i+1 = level i x multiplier x additional[i]; additional is an int, so the multiplier is 0.1 and
      // additional[i] = 10 x ratio (ratios to 0.1); levels below the given ones get x10 (additional 100)
      o.max_bytes_for_level_base = caps[0] << 20;
      o.max_bytes_for_level_multiplier = 0.1;
      o.max_bytes_for_level_multiplier_additional.assign(o.num_levels, 100);
      // (VersionStorageInfo::CalculateBaseBytes: level i = level i-1 x multiplier x additional[i-1], level 1 = base;
      // so level j+1 = caps[j] uses additional[j])
      for (size_t j = 1; j < caps.size(); ++j) {
        o.max_bytes_for_level_multiplier_additional[j] =
            std::max(10, int(std::lround(10.0 * double(caps[j]) / double(caps[j - 1]))));
      }
    }
    if (FLAGS_l0_trigger > 0) o.level0_file_num_compaction_trigger = FLAGS_l0_trigger;
    SetKeyTreePlainSize(FLAGS_kt_plain_size);
    o.target_file_size_base = uint64_t(FLAGS_target_file_mb) << 20;
    o.level_compaction_dynamic_level_bytes = false;
    o.compaction_pri = kMinOverlappingRatio;
    o.max_background_jobs = FLAGS_max_background_jobs;
    o.max_subcompactions = 1;  // TerarkDB's column-family default is 8
    o.use_direct_reads = FLAGS_direct_io;
    o.use_direct_io_for_flush_and_compaction = FLAGS_direct_io;
    o.statistics = CreateDBStatistics();
    stats_ = o.statistics;
    // blob_size is clamped to >= 8 and values are at least 16 bytes; a key/value
    // ratio of 1 separates any value >= the key (and >= blob_size).
    o.blob_size = size_t(std::max<int64_t>(8, FLAGS_blob_size));
    o.blob_large_key_ratio = 1.0;
    o.target_blob_file_size = uint64_t(FLAGS_target_blob_file_mb) << 20;
    o.blob_gc_ratio = FLAGS_terark_gc_ratio;
    if (ours()) {
      o.value_tree_run_numbers = ParseList<int>(FLAGS_vt_runs);
      for (auto c : ParseList<uint64_t>(FLAGS_vt_caps_mb)) {
        o.value_tree_level_capacities.push_back(c << 20);
      }
      if (o.value_tree_run_numbers.size() != o.value_tree_level_capacities.size()) {
        *err = "--vt_runs and --vt_caps_mb need one entry per level (n_1..n_L, C_1..C_L)";
        return false;
      }
    }
    // Separated values stay out of the block cache (it holds key-tree blocks only), for both systems.
    SetValueCacheFill(false);
    // Value-tree compactions refresh their version; stock TerarkDB keeps the stock obsolete-file rules.
    SetValueTreeVersionRefreshMs(ours() ? kVersionRefreshMs : 0);
    SetValueTreeSpecAio(ours() && FLAGS_vt_spec_aio);
    if (FLAGS_vt_spec_stats) {  // also stock TerarkDB (point-lookup breakdown)
      SetValueTreeSpecStats(true);
      bench::g_on_measure_start = SpecProcStart;
      bench::g_on_measure_end = SpecProcEnd;
    }
    BlockBasedTableOptions t;
    t.block_size = 4096;
    t.format_version = 4;
    t.checksum = kCRC32c;
    t.filter_policy.reset(NewBloomFilterPolicy(FLAGS_bloom_bits, false));
    if (ours() || FLAGS_kv_mech) {
      t.flush_block_policy_factory = std::make_shared<OwnBlockPolicyFactory>(kOwnBlockBytes);
    }
    if ((ours() || FLAGS_kv_mech) && FLAGS_vt_pace) {
      o.rate_limiter.reset(NewGenericRateLimiter(Pacer::kUnlimited));  // the pacer sets the rate
    }
    // Value SSTs are ordinary SSTs, so their blocks share this cache.
    LRUCacheOptions co;
    co.capacity = size_t(FLAGS_block_cache_mb) << 20;
    co.high_pri_pool_ratio = 0.5;
    t.block_cache = NewLRUCache(co);
    o.table_factory.reset(NewBlockBasedTableFactory(t));
    if (fresh) DestroyDB(FLAGS_path, o);
    Status s = DB::Open(o, FLAGS_path, &db_);
    if (!s.ok()) *err = s.ToString();
    if (s.ok() && (ours() || FLAGS_kv_mech) && FLAGS_vt_pace) {
      // W = 1 + sum_i T_i/n_i of the configured shape (T_1 = C_1 / write buffer); TerarkDB's log: 1 + (1-g)/g
      double w = 1;
      if (ours()) {
        const auto runs = ParseList<int>(FLAGS_vt_runs);
        const auto caps = ParseList<double>(FLAGS_vt_caps_mb);
        double prev = double(FLAGS_write_buffer_mb);
        for (size_t i = 0; i < caps.size(); ++i) { w += caps[i] / prev / runs[i]; prev = caps[i]; }
      } else {
        w = 1 + (1 - FLAGS_terark_gc_ratio) / FLAGS_terark_gc_ratio;
      }
      if (FLAGS_vt_pace_w > 0) w = FLAGS_vt_pace_w;
      pacer_.reset(new Pacer(db_, o.rate_limiter, stats_, w, int64_t(FLAGS_vt_pace_fixed_mb) << 20));
      if (FLAGS_vt_pace_fixed_mb > 0) {
        printf("  write pacing         : fixed limit %d MB/s while lookups run, none without lookups or while writes "
               "are delayed\n", FLAGS_vt_pace_fixed_mb);
      } else {
        printf("  write pacing         : limit = %.1f (%s) x ingest over 10 s, at least %d MB/s, none without lookups "
               "or while writes are delayed\n", w, FLAGS_vt_pace_w > 0 ? "model, with survival" : (ours() ? "1 + sum T_i/n_i" : "log: 1 + (1-g)/g"),
               int(kPaceMinMb));
      }
      fflush(stdout);
    }
    return s.ok();
  }
  void Close() {
    if (pacer_) {
      printf("PACE %s: %s %s\n", fresh_ ? "prepare" : "test",
             FLAGS_vt_pace_fixed_mb > 0 ? ("fixed=" + std::to_string(FLAGS_vt_pace_fixed_mb) + "MB/s").c_str()
                                        : ("W=" + std::to_string(pacer_->w()).substr(0, 5)).c_str(),
             pacer_->Summary().c_str());
      fflush(stdout);
      pacer_.reset();
    }
    delete db_;
    db_ = nullptr;
  }
  bool Put(const std::string& k, const std::string& v) { return db_->Put(wo_, k, v).ok(); }
  bool Get(const std::string& k, std::string* v) {
    g_lookups.fetch_add(1, std::memory_order_relaxed);
    return db_->Get(ro_, k, v).ok();
  }
  // SSD reads so far on this thread: count, bytes, device time (--scan_profile).
  struct IoSnap { uint64_t reads, bytes, ns; };
  static IoSnap IoNow() {
    return IoSnap{g_rafr_reads, g_rafr_bytes, g_rafr_ns};
  }
  void IoAdd(uint64_t* acc, const IoSnap& a, const IoSnap& b) {
    acc[0] += b.reads - a.reads; acc[1] += b.bytes - a.bytes; acc[2] += b.ns - a.ns;
  }
  size_t Scan(const std::string& start, int len, std::string* buf) {
    g_lookups.fetch_add(1, std::memory_order_relaxed);
    if (FLAGS_scan_profile && !perf_on_) { SetPerfLevel(PerfLevel::kEnableTimeExceptForMutex); perf_on_ = true; }
    if (ours() && FLAGS_scan_values) {
      // ScanValues already materialises each value once (like the copy the
      // other engines make into *buf); hand one over without a second copy.
      Status ss = db_->ScanValues(ro_, db_->DefaultColumnFamily(), start, size_t(len), &keys_, &vals_);
      if (!ss.ok()) {
        // A missing value (e.g. a broken pointer) is an error, not a short scan.
        if (scan_errors_++ < 5) fprintf(stderr, "SCAN_ERROR %s\n", ss.ToString().c_str());
      }
      for (const auto& v : vals_) {  // value bytes returned by range lookups
        ret_bytes_ += v.size();
        bench::NoteScanValue(v.data(), v.size());
      }
      if (!vals_.empty()) buf->swap(vals_.back());
      return keys_.size();
    }
    // Stock iterator scan; values are lazy, so key iteration and value fetch
    // are timed separately (scan time breakdown).
    IoSnap a = IoNow(), b;
    // Range-lookup parts: find keys (key-tree iteration), locate values (pointer -> value SST -> block, index search,
    // decode: value time minus SSD time), read values (SSD device time; needs --scan_profile), copy (copying the
    // value out).
    auto t = bench::NowNs();
    std::unique_ptr<Iterator> it(db_->NewIterator(ro_));
    size_t n = 0;
    it->Seek(start);
    auto t1 = bench::NowNs();
    scan_key_ns_ += t1 - t;
    parts_[0] += t1 - t;
    b = IoNow(); IoAdd(scan_key_io_, a, b); a = b;
    while (it->Valid() && n < size_t(len)) {
      t = bench::NowNs();
      Slice v = it->value();          // lazy value: locating and reading it happen here
      const auto tv = bench::NowNs();
      buf->assign(v.data(), v.size());
      bench::NoteScanValue(v.data(), v.size());
      t1 = bench::NowNs();
      scan_value_ns_ += t1 - t;
      b = IoNow();
      const uint64_t ssd = b.ns - a.ns;
      parts_[2] += ssd;
      parts_[1] += (tv - t) > int64_t(ssd) ? (tv - t) - ssd : 0;
      parts_[3] += t1 - tv;
      IoAdd(scan_value_io_, a, b); a = b;
      ++n;
      it->Next();
      const auto t2 = bench::NowNs();
      scan_key_ns_ += t2 - t1;
      parts_[0] += t2 - t1;
      b = IoNow(); IoAdd(scan_key_io_, a, b); a = b;
    }
    return n;
  }
  void WaitIdle() {
    WaitQuiet();
    if (!(fresh_ && ours() && FLAGS_vt_drain_after_load) || drained_) return;
    // Prepare only: move the loaded data into the last value-tree level, then
    // go back to the shape's normal compaction rule.
    drained_ = true;
    const int64_t t0 = bench::NowUs();
    Status s = db_->SetOptions({{"value_tree_drain_all", "true"}});
    if (!s.ok()) {
      fprintf(stderr, "vt_drain_after_load: SetOptions failed: %s\n", s.ToString().c_str());
      return;
    }
    WaitQuiet();
    s = db_->SetOptions({{"value_tree_drain_all", "false"}});
    if (!s.ok()) fprintf(stderr, "vt_drain_after_load: reset failed: %s\n", s.ToString().c_str());
    WaitQuiet();
    std::string p;
    db_->GetProperty("rocksdb.value-tree", &p);
    printf("drain after load: %.1f s\n%s", (bench::NowUs() - t0) / 1e6, p.c_str());
    fflush(stdout);
  }
  // No WaitForCompact in TerarkDB: poll until no flush, compaction or value-
  // tree compaction / GC is queued or running for several consecutive polls.
  void WaitQuiet() {
    db_->Flush(FlushOptions());
    int quiet = 0;
    const int64_t t0 = bench::NowUs();
    int64_t last_note = t0;
    while (quiet < kIdleQuietPolls) {
      const uint64_t fl = IntProp("rocksdb.num-running-flushes"),
                     co = IntProp("rocksdb.num-running-compactions"),
                     cp = IntProp("rocksdb.compaction-pending"),
                     gc = IntProp("rocksdb.num-pending-garbage-collections"),
                     mf = IntProp("rocksdb.mem-table-flush-pending");
      const bool busy = fl || co || cp || gc || mf;
      quiet = busy ? 0 : quiet + 1;
      const int64_t now = bench::NowUs();
      if (busy && now - last_note >= 60000000) {
        fprintf(stderr, "WaitIdle %.0fs: flushes %lu compactions %lu compaction-pending %lu gc %lu flush-pending %lu\n",
                (now - t0) / 1e6, (unsigned long)fl, (unsigned long)co, (unsigned long)cp,
                (unsigned long)gc, (unsigned long)mf);
        last_note = now;
      }
      // Only a pending-GC count left, nothing running: stock TerarkDB can keep a GC
      // "needed" that it never schedules. Give up after kIdleMaxS and say so.
      if (busy && !fl && !co && !cp && !mf && now - t0 >= kIdleMaxS * 1000000) {
        printf("  WaitIdle gave up after %.0f s: pending gc %lu, nothing running\n", (now - t0) / 1e6,
               (unsigned long)gc);
        fflush(stdout);
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }
  std::string Stats() {
    std::string out, p;
    if (db_->GetProperty("rocksdb.stats", &p)) out += p;
    if (db_->GetProperty("rocksdb.value-tree", &p)) out += "value tree:\n" + p;
    char b[512];
    snprintf(b, sizeof b, "\nSCAN_BREAKDOWN iterator key_s=%.2f value_s=%.2f (stock-iterator scans)\n",
             scan_key_ns_ / 1e9, scan_value_ns_ / 1e9);
    out += b;
    snprintf(b, sizeof b, "SCAN_ERRORS %lu\nSCAN_RETURNED returned_bytes=%lu\n", (unsigned long)scan_errors_,
             (unsigned long)ret_bytes_);
    out += b;
    snprintf(b, sizeof b,
             "VS_EXTENT started=%lu reads=%lu bytes=%lu one_block=%lu past_file=%lu blocks=%lu outside=%lu before=%lu "
             "reseek=%lu\n",
             (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[0].load(), (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[1].load(),
             (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[2].load(), (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[3].load(),
             (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[4].load(), (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[5].load(),
             (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[6].load(), (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[7].load(),
             (unsigned long)TERARKDB_NAMESPACE::g_vs_extent[8].load());
    out += b;
    snprintf(b, sizeof b,
             "SCAN_PARTS iterator find_keys_ns=%lu locate_ns=%lu read_ns=%lu copy_ns=%lu "
             "(stock-iterator scans; ScanValues prints its own SCAN_PARTS line)\n",
             (unsigned long)parts_[0], (unsigned long)parts_[1], (unsigned long)parts_[2], (unsigned long)parts_[3]);
    out += b;
    snprintf(b, sizeof b,
             "SCAN_IO iterator key_reads=%lu key_bytes=%lu key_io_ns=%lu value_reads=%lu value_bytes=%lu "
             "value_io_ns=%lu (stock-iterator scans; ScanValues prints its own SCAN_IO line)\n",
             (unsigned long)scan_key_io_[0], (unsigned long)scan_key_io_[1], (unsigned long)scan_key_io_[2],
             (unsigned long)scan_value_io_[0], (unsigned long)scan_value_io_[1], (unsigned long)scan_value_io_[2]);
    out += b;
    out += "  live sst bytes (key+value SSTs) : " +
           std::to_string(IntProp("rocksdb.live-sst-files-size")) + "\n";
    if (stats_) out += stats_->ToString();
    return out;
  }

 private:
  uint64_t IntProp(const char* name) {
    uint64_t v = 0;
    db_->GetIntProperty(name, &v);
    return v;
  }
  DB* db_ = nullptr;
  bool fresh_ = false, drained_ = false, perf_on_ = false;
  std::shared_ptr<Statistics> stats_;
  std::unique_ptr<Pacer> pacer_;
  WriteOptions wo_;
  ReadOptions ro_;
  std::vector<std::string> keys_, vals_;
  uint64_t scan_key_ns_ = 0, scan_value_ns_ = 0;
  uint64_t scan_errors_ = 0;
  uint64_t parts_[4] = {0, 0, 0, 0};  // range-lookup parts: find keys, locate values, read values (SSD), copy (ns)
  uint64_t ret_bytes_ = 0;  // value bytes returned by ScanValues range lookups
  uint64_t scan_key_io_[3] = {0, 0, 0}, scan_value_io_[3] = {0, 0, 0};  // reads, bytes, device ns
};

int main(int argc, char** argv) { return bench::RunBench<TerarkEngine>(argc, argv); }
