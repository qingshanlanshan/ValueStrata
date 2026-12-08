// Unified benchmark core. One workload generator, one timing and reporting
// path, one output format for every engine. Each engine binary (bench_rocksdb,
// bench_terark, bench_diffkv) includes this header once and supplies an
// adapter class with the interface described at RunBench().
//
// Workload:
//   keys      : ids 0..N-1, zero-padded decimal strings of 24 bytes.
//   prepare   : every key once, in a shuffled order, then wait for idle.
//   test      : --ops operations after --warmup_ops unmeasured ones. Each op is
//               a point read (--read_ratio), a range scan of --scan_length keys
//               (--scan_ratio) or an update (the rest; YCSB inserts and
//               read-modify-writes are carved out of the updates). Keys are
//               Zipf(--zipf) ranks, id = rank, so hot keys are contiguous
//               (--zipf_scramble scatters them), or follow MixGraph's model.
//   values    : log-normal sizes (--value_median, --value_sigma, capped at
//               --value_cap), content sliced from a fixed random buffer.
//   scans     : every engine materialises each returned value once into a
//               caller buffer (memcpy), so scan costs are comparable.
// Output: interval TAIL/MEAN lines (latency.h) and a final summary.
#pragma once

#include <gflags/gflags.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "latency.h"
#include "workload.h"

DEFINE_string(path, "/tmp/bench_db", "database directory");
DEFINE_string(workload, "test", "prepare | test | both");
DEFINE_int32(pause_before_test_s, 0,
             "both: idle seconds between the prepare (DB closed) and the test (lets the SSD finish its own "
             "background work after the load's writes)");
DEFINE_uint64(num_keys, 5000000, "live keys (prepared once each)");
DEFINE_double(value_median, 8192, "log-normal value size median (bytes)");
DEFINE_double(value_sigma, 2.5, "log-normal value size sigma");
DEFINE_int64(value_cap, 131072, "value size cap (bytes)");
DEFINE_double(zipf, 0.9, "Zipf exponent of the key choice (0 = uniform)");
// YCSB core workloads with these value sizes. All three default off, so the other workloads keep their exact
// operation stream.
DEFINE_double(insert_ratio, 0.0, "YCSB: share of inserts of new keys (ids N, N+1, ...; carved out of the updates)");
DEFINE_double(rmw_ratio, 0.0, "YCSB: share of read-modify-writes, a read and then an update of the same key, counted "
              "as one operation (carved out of the updates)");
DEFINE_bool(zipf_scramble, false, "YCSB scrambled Zipf: rank r -> key id FNV-1a64(r) mod N, so hot keys are scattered "
            "(default: id = rank, hot keys contiguous)");
DEFINE_double(read_ratio, 0.5, "share of point reads");
DEFINE_double(scan_ratio, 0.0, "share of range scans (updates = the rest)");
DEFINE_int32(scan_length, 16, "keys per range scan");
DEFINE_string(key_model, "zipf",
              "key choice: zipf (--zipf, or --zipf_read/--zipf_scan/--zipf_write per operation) | mixgraph "
              "(MixGraph's key-range model of Meta's FAST'20 workloads, the same for every operation)");
DEFINE_double(zipf_read, -1, "zipf key model: point-lookup Zipf exponent (-1 = --zipf)");
DEFINE_double(zipf_scan, -1, "zipf key model: range-lookup start-key Zipf exponent (-1 = --zipf)");
DEFINE_double(zipf_write, -1, "zipf key model: update Zipf exponent (-1 = --zipf)");
DEFINE_string(scan_len_dist, "",
              "range-lookup length per operation instead of the fixed --scan_length: weighted segments "
              "'w:lo-hi' (log-uniform integer in [lo,hi]; constant if lo == hi), comma separated, e.g. "
              "0.6:1-1,0.35:2-100,0.05:101-1000; or 'table:<file>' with 'length weight' lines; length 0 = seek only");
DEFINE_uint64(ops, 1000000, "measured operations");
DEFINE_uint64(warmup_ops, 100000, "unmeasured operations before measuring");
DEFINE_string(warmup_mix, "",
              "read:scan shares of the warm-up (updates = the rest), e.g. the default mix before a measured "
              "point-lookup test; empty = the test's mix");
DEFINE_double(steady_tol, 0.10,
              "end warm-up early once the last 3 intervals' throughput is within "
              "this relative spread (0 = full warm-up)");
DEFINE_uint64(report_interval, 100000, "operations per TAIL/MEAN line");
DEFINE_bool(scan_profile, false,
            "time SSD reads inside range lookups (perf level on for the benchmark thread) and print SCAN_IO: SSD reads, "
            "bytes and device time of the key phase and the value phase");
DEFINE_bool(verify_scan, false,
            "check every value a range or point lookup returns against the size and content fingerprint of the "
            "key's latest put (needs --workload=both); prints SCAN_VERIFY and GET_VERIFY");
// Configuration shared by every engine (each adapter maps these onto its own
// options, and pins every engine default that differs between code bases).
DEFINE_int64(block_cache_mb, 2048, "block cache (MB); shared with blob values where supported");
DEFINE_int64(write_buffer_mb, 64, "memtable size (MB)");
DEFINE_int32(bloom_bits, 10, "Bloom filter bits per key (key tree)");
DEFINE_bool(direct_io, true, "direct I/O for reads, flush and compaction");
DEFINE_int32(max_background_jobs, 16, "background threads");
DEFINE_int64(l1_mb, 256, "key-tree level-1 target size (MB); x10 per level");
DEFINE_int64(target_file_mb, 64, "key-tree SST target size (MB)");

namespace bench {

constexpr int kKeySize = 24;               // key bytes (zero-padded decimal)
constexpr uint64_t kSeed = 20260926;       // workload seed (same for every engine)

// Called on the client thread when the measured test starts (after the
// warm-up) and when it ends; unset by default.
inline void (*g_on_measure_start)() = nullptr;
inline void (*g_on_measure_end)() = nullptr;
// --verify_scan: size and content fingerprint (first and last 16 bytes) of each key's latest put, and the values the
// engine's last Scan returned (engines call NoteScanValue for each value when FLAGS_verify_scan is set).
inline std::vector<uint32_t> g_exp_size;
inline std::vector<uint64_t> g_exp_fp;
inline std::vector<uint32_t> g_scan_sizes;
inline std::vector<uint64_t> g_scan_fps;
inline uint64_t Fingerprint(const char* p, size_t n) {
  uint64_t h = 1469598103934665603ull ^ n;
  const size_t k = n < 16 ? n : 16;
  for (size_t i = 0; i < k; ++i) h = (h ^ uint8_t(p[i])) * 1099511628211ull;
  for (size_t i = n - k; i < n; ++i) h = (h ^ uint8_t(p[i])) * 1099511628211ull;
  return h;
}
inline void NoteScanValue(const char* p, size_t n) {
  if (!FLAGS_verify_scan) return;
  g_scan_sizes.push_back(uint32_t(n));
  g_scan_fps.push_back(Fingerprint(p, n));
}
inline void NotePut(uint64_t id, const std::string& v) {
  if (!FLAGS_verify_scan) return;
  if (g_exp_size.empty()) { g_exp_size.assign(FLAGS_num_keys, 0); g_exp_fp.assign(FLAGS_num_keys, 0); }
  if (id >= g_exp_size.size()) { g_exp_size.resize(id + 1, 0); g_exp_fp.resize(id + 1, 0); }   // --insert_ratio
  g_exp_size[id] = uint32_t(v.size());
  g_exp_fp[id] = Fingerprint(v.data(), v.size());
}

inline std::string Key(uint64_t id) {
  std::string s = std::to_string(id);
  const size_t w = size_t(kKeySize);
  if (s.size() >= w) return s.substr(0, w);
  return std::string(w - s.size(), '0') + s;
}

// Values are slices of one fixed random buffer at pseudo-random offsets.
class ValueSource {
 public:
  explicit ValueSource(uint64_t seed)
      : sizes_(seed, FLAGS_value_median, FLAGS_value_sigma, size_t(FLAGS_value_cap)),
        rng_(seed ^ 0x9e3779b97f4a7c15ull) {
    std::mt19937_64 g(0xC0FFEE);
    pool_.resize(size_t(FLAGS_value_cap) + (1u << 20));
    for (auto& c : pool_) c = char('!' + g() % 90);
  }
  void Next(std::string* v) {
    size_t n = sizes_.next();
    size_t off = rng_() % (pool_.size() - n);
    v->assign(pool_.data() + off, n);
  }

 private:
  lb::ValueGen sizes_;
  std::mt19937_64 rng_;
  std::string pool_;
};

class KeyPicker {
 public:
  KeyPicker(uint64_t n, double theta, uint64_t seed) : n_(n), rng_(seed) {
    if (theta > 0) {
      cdf_.resize(n);
      double sum = 0;
      for (uint64_t i = 1; i <= n; ++i) {
        sum += 1.0 / std::pow(double(i), theta);
        cdf_[i - 1] = sum;
      }
      for (auto& c : cdf_) c /= sum;
    }
  }
  uint64_t Next() {
    if (cdf_.empty()) return rng_() % n_;
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
    const uint64_t r = uint64_t(std::lower_bound(cdf_.begin(), cdf_.end(), u) - cdf_.begin());
    if (!FLAGS_zipf_scramble) return r;
    uint64_t h = 1469598103934665603ull;   // YCSB's ScrambledZipfian: FNV-1a 64 of the rank, mod the key count
    for (int b = 0; b < 8; ++b) h = (h ^ ((r >> (8 * b)) & 0xff)) * 1099511628211ull;
    return h % n_;
  }

 private:
  uint64_t n_;
  std::mt19937_64 rng_;
  std::vector<double> cdf_;
};

// MixGraph's key-range model (RocksDB db_bench mixgraph, Cao et al. FAST'20): the key space is cut into
// kKeyRangeNum equal ranges whose access weights follow a two-term exponential and are shuffled over the key space;
// within a range, a power model picks a seed that is hashed to a key offset (hot keys scattered in the range).
// Draws are independent (db_bench reuses one random number for the operation type, range and scan length).
// The parameters are db_bench's defaults for the model.
class MixGraphPicker {
 public:
  static constexpr int kKeyRangeNum = 30;   // key ranges (equal-sized slices of the key space)
  // range hotness a*exp(b*r) + c*exp(d*r), r = range index
  static constexpr double kRangeA = 14.18, kRangeB = -2.917, kRangeC = 0.0164, kRangeD = -0.08082;
  // in-range power model y = a*x^b
  static constexpr double kKeyA = 0.002312, kKeyB = 0.3467;

  MixGraphPicker(uint64_t n, uint64_t seed) : n_(n), rng_(seed) {
    size_ = std::max<uint64_t>(1, n / uint64_t(kKeyRangeNum));
    std::vector<double> w;
    for (int r = kKeyRangeNum; r >= 1; --r) {
      double p = kRangeA * std::exp(kRangeB * r) + kRangeC * std::exp(kRangeD * r);
      w.push_back(p < 1e-16 ? 0.0 : p);
    }
    order_.resize(w.size());
    for (size_t i = 0; i < order_.size(); ++i) order_[i] = i;
    std::shuffle(order_.begin(), order_.end(), std::mt19937_64(seed ^ 0x5bd1e995ull));
    double sum = 0;
    for (size_t i = 0; i < w.size(); ++i) { sum += w[order_[i]]; cdf_.push_back(sum); }
    for (auto& c : cdf_) c /= sum;
  }
  uint64_t Next() {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const uint64_t r = uint64_t(std::lower_bound(cdf_.begin(), cdf_.end(), U(rng_)) - cdf_.begin());
    const double seed = std::ceil(std::pow(U(rng_) / kKeyA, 1.0 / kKeyB));
    uint64_t z = uint64_t(seed) + 0x9e3779b97f4a7c15ull;   // splitmix64 of the seed
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31;
    const uint64_t off = z % size_;
    return std::min<uint64_t>(n_ - 1, r * size_ + off);
  }

 private:
  uint64_t n_, size_;
  std::mt19937_64 rng_;
  std::vector<size_t> order_;
  std::vector<double> cdf_;
};

// One key chooser per operation type (zipf with its own exponent, or mixgraph).
class OpPicker {
 public:
  OpPicker(uint64_t n, double theta, uint64_t seed) {
    if (FLAGS_key_model == "mixgraph") mg_.reset(new MixGraphPicker(n, seed));
    else zp_.reset(new KeyPicker(n, theta, seed));
  }
  uint64_t Next() { return mg_ ? mg_->Next() : zp_->Next(); }

 private:
  std::unique_ptr<KeyPicker> zp_;
  std::unique_ptr<MixGraphPicker> mg_;
};

// Range-lookup length per operation (--scan_len_dist).
class ScanLenDist {
 public:
  explicit ScanLenDist(uint64_t seed) : rng_(seed) {
    const std::string& s = FLAGS_scan_len_dist;
    if (s.empty()) return;
    if (s.rfind("table:", 0) == 0) {
      std::ifstream in(s.substr(6));
      double len, w;
      while (in >> len >> w) if (w > 0) add(w, int64_t(len), int64_t(len));
    } else {
      std::stringstream ss(s);
      std::string seg;
      while (std::getline(ss, seg, ',')) {
        double w; long long lo, hi;
        if (sscanf(seg.c_str(), "%lf:%lld-%lld", &w, &lo, &hi) == 3 && w > 0) add(w, lo, hi);
      }
    }
    double sum = 0;
    for (auto& g : seg_) { sum += g.w; g.w = sum; }
    for (auto& g : seg_) g.w /= sum;
  }
  bool active() const { return !seg_.empty(); }
  int Next() {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const double u = U(rng_);
    size_t i = size_t(std::lower_bound(seg_.begin(), seg_.end(), u, [](const Seg& g, double x) { return g.w < x; }) -
                      seg_.begin());
    if (i >= seg_.size()) i = seg_.size() - 1;
    const auto& g = seg_[i];
    if (g.lo >= g.hi) return int(g.lo);
    if (g.lo == 0) return int(rng_() % uint64_t(g.hi + 1));   // a range starting at 0: uniform
    const double x = std::exp(std::log(double(g.lo)) + U(rng_) * (std::log(double(g.hi) + 1.0) - std::log(double(g.lo))));
    return int(std::min<double>(double(g.hi), std::floor(x)));
  }

 private:
  struct Seg { double w; int64_t lo, hi; };
  void add(double w, int64_t lo, int64_t hi) { seg_.push_back(Seg{w, std::max<int64_t>(0, lo), std::max<int64_t>(lo, hi)}); }
  std::vector<Seg> seg_;
  std::mt19937_64 rng_;
};

// Bytes on disk under the database directory (space usage).
inline uint64_t DirBytes(const std::string& path) {
  uint64_t total = 0;
  std::error_code ec;
  for (auto it = std::filesystem::recursive_directory_iterator(path, ec);
       !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
    if (it->is_regular_file(ec)) total += it->file_size(ec);
  }
  return total;
}

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

inline int64_t NowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline void PrintConfig(const char* engine, const std::string& engine_config) {
  printf("engine               : %s\n", engine);
  printf("  %s\n", engine_config.c_str());
  printf("  keys                 : %" PRIu64 " x %d B\n", FLAGS_num_keys, kKeySize);
  printf("  values               : lognormal median %.0f sigma %.2f cap %" PRId64 "\n",
         FLAGS_value_median, FLAGS_value_sigma, FLAGS_value_cap);
  printf("  mix                  : read %.3f scan %.3f (len %d) update %.3f, zipf %.2f\n",
         FLAGS_read_ratio, FLAGS_scan_ratio, FLAGS_scan_length,
         1.0 - FLAGS_read_ratio - FLAGS_scan_ratio, FLAGS_zipf);
  if (FLAGS_insert_ratio > 0 || FLAGS_rmw_ratio > 0 || FLAGS_zipf_scramble)
    printf("  ycsb                 : insert %.3f rmw %.3f (both out of the updates), zipf scrambled %d\n",
           FLAGS_insert_ratio, FLAGS_rmw_ratio, int(FLAGS_zipf_scramble));
  if (FLAGS_key_model != "zipf" || FLAGS_zipf_read >= 0 || FLAGS_zipf_scan >= 0 || FLAGS_zipf_write >= 0 ||
      !FLAGS_scan_len_dist.empty())
    printf("  real-world model     : keys %s (zipf read/scan/write %.2f/%.2f/%.2f), scan lengths %s\n",
           FLAGS_key_model.c_str(), FLAGS_zipf_read, FLAGS_zipf_scan, FLAGS_zipf_write,
           FLAGS_scan_len_dist.empty() ? "fixed" : FLAGS_scan_len_dist.c_str());
  printf("  cache %" PRId64 " MB, write buffer %" PRId64 " MB, bloom %d, direct_io %d, bg jobs %d, L1 %" PRId64
         " MB, file %" PRId64 " MB\n",
         FLAGS_block_cache_mb, FLAGS_write_buffer_mb, FLAGS_bloom_bits, int(FLAGS_direct_io),
         FLAGS_max_background_jobs, FLAGS_l1_mb, FLAGS_target_file_mb);
  fflush(stdout);
}

// Engine adapter interface (duck-typed):
//   const char* Name() const;                 std::string Config() const;
//   bool Open(bool fresh, std::string* err);  void Close();
//   bool Put(const std::string& k, const std::string& v);
//   bool Get(const std::string& k, std::string* v);          // true if found
//   size_t Scan(const std::string& start, int len, std::string* buf);
//       -> number of keys; copies each value into *buf (assign), in key order
//   void WaitIdle();                          // flush + wait for all background work
//   std::string Stats();                      // engine statistics text
template <class Engine>
int Prepare(Engine& e) {
  std::string err;
  if (!e.Open(true, &err)) {
    fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  std::vector<uint64_t> ids(FLAGS_num_keys);
  for (uint64_t i = 0; i < ids.size(); ++i) ids[i] = i;
  std::shuffle(ids.begin(), ids.end(), std::mt19937_64(kSeed));
  ValueSource vs(kSeed + 1);
  std::string v;
  const int64_t t0 = NowUs();
  for (uint64_t i = 0; i < ids.size(); ++i) {
    vs.Next(&v);
    NotePut(ids[i], v);
    if (!e.Put(Key(ids[i]), v)) {
      fprintf(stderr, "prepare: put failed\n");
      return 1;
    }
  }
  const int64_t t1 = NowUs();
  e.WaitIdle();
  const int64_t t2 = NowUs();
  printf("prepare: %" PRIu64 " puts in %.1f s, idle after %.1f s more\n", FLAGS_num_keys,
         (t1 - t0) / 1e6, (t2 - t1) / 1e6);
  printf("SPACE,after_prepare,%" PRIu64 "\n", DirBytes(FLAGS_path));
  printf("%s\n", e.Stats().c_str());
  e.Close();
  return 0;
}

template <class Engine>
int Test(Engine& e) {
  std::string err;
  if (!e.Open(false, &err)) {
    fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  KeyPicker kp(FLAGS_num_keys, FLAGS_zipf, kSeed + 3);
  // Per-operation key choosers: the operation is drawn first, then its key from that operation's chooser. Without
  // these flags the key is drawn first, then the operation (one chooser for all).
  const bool per_op = FLAGS_key_model != "zipf" || FLAGS_zipf_read >= 0 || FLAGS_zipf_scan >= 0 || FLAGS_zipf_write >= 0;
  std::unique_ptr<OpPicker> pk_read, pk_scan, pk_write;
  if (per_op) {
    auto th = [](double t) { return t >= 0 ? t : FLAGS_zipf; };
    pk_read.reset(new OpPicker(FLAGS_num_keys, th(FLAGS_zipf_read), kSeed + 11));
    pk_scan.reset(new OpPicker(FLAGS_num_keys, th(FLAGS_zipf_scan), kSeed + 12));
    pk_write.reset(new OpPicker(FLAGS_num_keys, th(FLAGS_zipf_write), kSeed + 13));
  }
  ScanLenDist sld(kSeed + 14);
  ValueSource vs(kSeed + 2);
  std::mt19937_64 coin_rng(kSeed + 4);
  std::uniform_real_distribution<double> coin(0.0, 1.0);
  lat::Series lw, ls, lr;
  lat::Steady steady;
  steady.tol = FLAGS_steady_tol;
  uint64_t reads = 0, found = 0, writes = 0, scans = 0, scanned = 0;
  uint64_t inserts = 0, rmws = 0, next_insert = FLAGS_num_keys;   // --insert_ratio / --rmw_ratio
  double rmw_us = 0;
  const bool verify = FLAGS_verify_scan && g_exp_size.size() == FLAGS_num_keys;
  uint64_t v_checked = 0, v_bad = 0, v_bad_content = 0, v_short_scans = 0, v_exp_bytes = 0, v_got_bytes = 0;
  uint64_t g_checked = 0, g_bad = 0, g_missing = 0;
  double read_us = 0, write_us = 0, scan_us = 0;
  std::string v, buf;
  double read_ratio = FLAGS_read_ratio, scan_ratio = FLAGS_scan_ratio;
  const uint64_t ops_total = FLAGS_ops;
  bool warm = FLAGS_warmup_ops > 0;
  const double test_read_ratio = read_ratio, test_scan_ratio = scan_ratio;
  if (warm && !FLAGS_warmup_mix.empty() &&
      sscanf(FLAGS_warmup_mix.c_str(), "%lf:%lf", &read_ratio, &scan_ratio) == 2)
    printf("WARMUP_MIX read=%.3f scan=%.3f ops=%" PRIu64 "\n", read_ratio, scan_ratio, FLAGS_warmup_ops);
  uint64_t warm_end = FLAGS_warmup_ops;
  int64_t t0 = NowUs(), t_ival = t0;
  const uint64_t total = FLAGS_warmup_ops + ops_total;
  uint64_t measured = 0;
  if (!warm && g_on_measure_start) g_on_measure_start();
  for (uint64_t i = 0; measured < ops_total && i < total * 4; ++i) {
    if (warm && i == warm_end) {
      warm = false;
      read_ratio = test_read_ratio; scan_ratio = test_scan_ratio;
      lw.reset(); ls.reset(); lr.reset();
      t0 = t_ival = NowUs();
      printf("warmup done after %" PRIu64 " ops (epoch %.3f)\n", i, std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
      if (g_on_measure_start) g_on_measure_start();
    }
    uint64_t id_;
    double u_;
    if (per_op) {
      u_ = coin(coin_rng);
      id_ = u_ < read_ratio ? pk_read->Next() : u_ < read_ratio + scan_ratio ? pk_scan->Next() : pk_write->Next();
    } else {
      id_ = kp.Next();
      u_ = coin(coin_rng);
    }
    const uint64_t id = id_;
    const std::string k = Key(id);
    const double u = u_;
    const int64_t s0 = NowUs();
    if (u < read_ratio) {
      bool f = e.Get(k, &v);
      const int64_t d = NowUs() - s0;
      if (!warm) { read_us += d; ++reads; found += f; lr.add(d); }
      if (verify) {
        ++g_checked;
        if (!f) ++g_missing;
        else g_bad += (v.size() != g_exp_size[id] || Fingerprint(v.data(), v.size()) != g_exp_fp[id]);
      }
    } else if (u < read_ratio + scan_ratio) {
      if (verify) { g_scan_sizes.clear(); g_scan_fps.clear(); }
      const int slen = sld.active() ? sld.Next() : FLAGS_scan_length;
      size_t n = e.Scan(k, slen, &buf);
      const int64_t d = NowUs() - s0;
      if (!warm) { scan_us += d; ++scans; scanned += n; ls.add(d); }
      if (verify) {   // every key 0..N-1 exists (and every inserted one), so the scan returns keys id, id+1, ...
        const uint64_t nk = next_insert;
        const size_t want = size_t(std::min<uint64_t>(uint64_t(slen), nk - id));
        if (g_scan_sizes.size() != want) ++v_short_scans;
        for (size_t j = 0; j < g_scan_sizes.size() && id + j < nk; ++j) {
          const uint32_t ex = g_exp_size[id + j], got = g_scan_sizes[j];
          ++v_checked; v_bad += (ex != got); v_exp_bytes += ex; v_got_bytes += got;
          v_bad_content += (ex == got && g_scan_fps[j] != g_exp_fp[id + j]);
        }
      }
    } else if (u < read_ratio + scan_ratio + FLAGS_rmw_ratio) {
      bool f = e.Get(k, &v);   // read-modify-write: the read, then an update of the same key
      if (verify) {
        ++g_checked;
        if (!f) ++g_missing;
        else g_bad += (v.size() != g_exp_size[id] || Fingerprint(v.data(), v.size()) != g_exp_fp[id]);
      }
      vs.Next(&v);
      if (verify) NotePut(id, v);
      e.Put(k, v);
      const int64_t d = NowUs() - s0;
      if (!warm) { rmw_us += d; ++rmws; lw.add(d); }
    } else if (u < read_ratio + scan_ratio + FLAGS_rmw_ratio + FLAGS_insert_ratio) {
      const uint64_t nid = next_insert++;   // a new key, after every existing one
      vs.Next(&v);
      if (verify) NotePut(nid, v);
      e.Put(Key(nid), v);
      const int64_t d = NowUs() - s0;
      if (!warm) { write_us += d; ++writes; ++inserts; lw.add(d); }
    } else {
      vs.Next(&v);
      if (verify) NotePut(id, v);
      e.Put(k, v);
      const int64_t d = NowUs() - s0;
      if (!warm) { write_us += d; ++writes; lw.add(d); }
    }
    if (!warm) ++measured;
    const uint64_t done = warm ? i + 1 : measured;
    if (FLAGS_report_interval > 0 && done % FLAGS_report_interval == 0) {
      const int64_t now = NowUs();
      const double thr = FLAGS_report_interval * 1e6 / std::max<int64_t>(1, now - t_ival);
      t_ival = now;
      if (warm) {
        if (FLAGS_steady_tol > 0 && steady.add(thr)) {
          warm_end = i + 1;
          lw.reset(); ls.reset(); lr.reset();
        }
      } else {
        lat::IvalLine(done, (now - t0) / 1e6, FLAGS_path, lw, ls, lr);
      }
      fflush(stdout);
    }
  }
  const double elapsed = (NowUs() - t0) / 1e6;
  if (g_on_measure_end) g_on_measure_end();
  printf("test: %" PRIu64 " measured ops in %.1f s\n", measured, elapsed);
  if (verify)
    printf("SCAN_VERIFY checked=%" PRIu64 " mismatched=%" PRIu64 " wrong_content=%" PRIu64 " short_scans=%" PRIu64
           " expected_bytes=%" PRIu64 " returned_bytes=%" PRIu64 "\nGET_VERIFY checked=%" PRIu64 " wrong=%" PRIu64
           " missing=%" PRIu64 "\n", v_checked, v_bad, v_bad_content, v_short_scans, v_exp_bytes, v_got_bytes,
           g_checked, g_bad, g_missing);
  printf("  reads                : %" PRIu64 "  (found %" PRIu64 ")\n", reads, found);
  printf("  writes               : %" PRIu64 "\n", writes);
  printf("  scans                : %" PRIu64 "  (keys %" PRIu64 ")\n", scans, scanned);
  printf("  mean read  (us)      : %g\n", reads ? read_us / reads : 0.0);
  printf("  mean write (us)      : %g\n", writes ? write_us / writes : 0.0);
  printf("  mean scan  (us)      : %g\n", scans ? scan_us / scans : 0.0);
  if (FLAGS_insert_ratio > 0 || FLAGS_rmw_ratio > 0)
    printf("  inserts              : %" PRIu64 "  (of the writes; keys now %" PRIu64 ")\n  rmws                 : %" PRIu64
           "\n  mean rmw (us)        : %g\n", inserts, next_insert, rmws, rmws ? rmw_us / rmws : 0.0);
  printf("%s\n%s\n%s\n", lr.final_line("read").c_str(), lw.final_line("write").c_str(),
         ls.final_line("scan").c_str());
  {  // overall average and P99 latency: every measured operation, all types merged
    lat::Series all;
    all.v.reserve(lr.v.size() + lw.v.size() + ls.v.size());
    for (const lat::Series* x : {&lr, &lw, &ls}) all.v.insert(all.v.end(), x->v.begin(), x->v.end());
    const uint64_t n_all = reads + writes + scans;
    printf("  mean all   (us)      : %g\n", n_all ? (read_us + write_us + scan_us) / n_all : 0.0);
    printf("%s\n", all.final_line("all").c_str());
  }
  printf("  elapsed (s)          : %.3f\n", elapsed);
  fflush(stdout);
  const int64_t w0 = NowUs();
  e.WaitIdle();
  printf("  idle after test (s)  : %.1f\n", (NowUs() - w0) / 1e6);
  printf("SPACE,after_test,%" PRIu64 "\n", DirBytes(FLAGS_path));
  printf("%s\n", e.Stats().c_str());
  e.Close();
  return 0;
}

template <class Engine>
int RunBench(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (FLAGS_read_ratio < 0 || FLAGS_scan_ratio < 0 || FLAGS_read_ratio + FLAGS_scan_ratio > 1) {
    fprintf(stderr, "read_ratio + scan_ratio must be in [0, 1]\n");
    return 1;
  }
  Engine e;
  PrintConfig(e.Name(), e.Config());
  int rc = 0;
  if (FLAGS_workload == "prepare" || FLAGS_workload == "both") rc = Prepare(e);
  if (rc == 0 && FLAGS_workload == "both" && FLAGS_pause_before_test_s > 0) {
    printf("pause before test: %d s (DB closed)\n", FLAGS_pause_before_test_s);
    fflush(stdout);
    std::this_thread::sleep_for(std::chrono::seconds(FLAGS_pause_before_test_s));
  }
  if (rc == 0 && (FLAGS_workload == "test" || FLAGS_workload == "both")) rc = Test(e);
  return rc;
}

}  // namespace bench
