// Unified benchmark driver for the RocksDB 8.9 engines (the MooseLSM fork of
// RocksDB 8.9 with baselines/mooselsm.patch; stock code paths):
//   --system=rocksdb  values inline
//   --system=blobdb   integrated BlobDB: values >= --blob_min_size separated, blob GC on
//   --system=memento  BlobDB + a Memento range filter per SST for range lookups
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "bench_core.h"
#include "memento.h"
#include "memento_int.h"  // full QF definition (needed to embed filters)
#include "rocksdb/cache.h"
#include "rocksdb/db.h"
#include "rocksdb/filter_policy.h"
#include "rocksdb/iostats_context.h"
#include "rocksdb/options.h"
#include "rocksdb/perf_context.h"
#include "rocksdb/perf_level.h"
#include "rocksdb/statistics.h"
#include "rocksdb/table.h"
#include "rocksdb/table_properties.h"

DEFINE_string(system, "rocksdb", "rocksdb | blobdb | memento");
DEFINE_bool(get_profile, false,
            "time every point lookup with the perf context and print GET_SPLIT (key tree: memtable + SST search "
            "with its SSD block reads, vs the blob read) and GET_PATH (the same split per lookup path)");
DEFINE_uint64(get_path_min_value, 0,
              "GET_PATH counts only lookups whose value has at least this many bytes (the others are counted as "
              "small)");
DEFINE_double(blob_gc_force_threshold, 0.2, "BlobDB forced-GC garbage threshold");
DEFINE_uint64(blob_min_size, 0,
              "BlobDB separation threshold: values >= this many bytes go to blob files (min_blob_size); 0 = every "
              "value separated");

namespace {
// BlobDB configuration that is not a flag.
constexpr uint64_t kBlobFileMB = 256;        // blob file size
constexpr double kBlobGcAgeCutoff = 0.25;    // blob GC age cutoff
// Memento filter parameters.
constexpr uint64_t kMementoBits = 4;         // suffix bits
constexpr uint64_t kMementoFpBits = 8;       // fingerprint bits

// Point-lookup split over the measured test (reset when the measurement starts).
struct GetSplit { uint64_t n = 0, total = 0, value = 0, kt_ssd = 0, kt_reads = 0, value_reads = 0; };
GetSplit g_gs;
// The same split per lookup path (as ValueStrata's SPEC_PATH): separated (a blob read) or not, key tree cached (no
// SST block read) or read from the SSD; with per-path latency percentiles.
struct GetPath : GetSplit { std::vector<uint32_t> ns; };
GetPath g_gp[4];   // 2 * separated + key tree read the SSD
const char* const kGetPathName[4] = {"inline,kt-cached", "inline,kt-ssd", "sep,kt-cached", "sep,kt-ssd"};
uint64_t g_gp_small = 0;
void GetSplitReset() {
  g_gs = GetSplit();
  for (auto& p : g_gp) p = GetPath();
  g_gp_small = 0;
}
}  // namespace

namespace rocksdb {
// Integrated BlobDB GC time (ns): reading and writing relocated blobs (baselines/mooselsm.patch).
extern std::atomic<uint64_t> g_blob_gc_read_ns, g_blob_gc_write_ns;
}

namespace {
// ---------------------------------------------------------------- Memento
const char* kMementoProp = "memento.filter";
uint64_t KeyToInt(const rocksdb::Slice& k) {
  uint64_t v = 0;
  for (size_t i = 0; i < k.size(); i++) {
    char c = k[i];
    if (c < '0' || c > '9') break;
    v = v * 10 + uint64_t(c - '0');
  }
  return v;
}
bool BuildMementoFilter(const std::vector<uint64_t>& keys, std::string* out) {
  if (keys.empty()) return false;
  const uint64_t mb = kMementoBits, fp = kMementoFpBits, mask = (1ull << mb) - 1;
  uint64_t want = std::max<uint64_t>(64, uint64_t(keys.size() / 0.9) + 1), q = 0;
  while ((1ull << q) < want) q++;
  QF qf;
  if (!qf_malloc(&qf, 1ull << q, q + fp, mb, QF_HASH_DEFAULT, 1234567u)) return false;
  std::vector<uint64_t> ms;
  bool ok = true;
  for (size_t i = 0; i < keys.size() && ok;) {
    const uint64_t p = keys[i] >> mb;
    ms.clear();
    while (i < keys.size() && (keys[i] >> mb) == p) ms.push_back(keys[i++] & mask);
    if (qf_insert_mementos(&qf, p, ms.data(), ms.size(), QF_NO_LOCK) < 0) ok = false;
  }
  if (ok)
    out->assign(reinterpret_cast<const char*>(qf.metadata),
                sizeof(qfmetadata) + qf.metadata->total_size_in_bytes);
  qf_free(&qf);
  return ok;
}
class MementoCollector : public rocksdb::TablePropertiesCollector {
 public:
  rocksdb::Status AddUserKey(const rocksdb::Slice& key, const rocksdb::Slice&,
                             rocksdb::EntryType type, rocksdb::SequenceNumber,
                             uint64_t) override {
    if (type == rocksdb::kEntryRangeDeletion) return rocksdb::Status::OK();
    uint64_t v = KeyToInt(key);
    if (keys_.empty() || keys_.back() != v) keys_.push_back(v);
    return rocksdb::Status::OK();
  }
  rocksdb::Status Finish(rocksdb::UserCollectedProperties* props) override {
    std::string buf;
    if (!keys_.empty() && BuildMementoFilter(keys_, &buf)) (*props)[kMementoProp] = buf;
    return rocksdb::Status::OK();
  }
  const char* Name() const override { return "MementoCollector"; }
  rocksdb::UserCollectedProperties GetReadableProperties() const override { return {}; }

 private:
  std::vector<uint64_t> keys_;
};
class MementoCollectorFactory : public rocksdb::TablePropertiesCollectorFactory {
 public:
  rocksdb::TablePropertiesCollector* CreateTablePropertiesCollector(
      rocksdb::TablePropertiesCollectorFactory::Context) override {
    return new MementoCollector();
  }
  const char* Name() const override { return "MementoCollectorFactory"; }
};
struct MementoCache {
  struct Entry {
    QF qf;
    std::string buf;
    bool valid = false;
    ~Entry() {
      if (valid) qf_destroy(&qf);
    }
  };
  std::mutex mu;
  std::unordered_map<uint64_t, std::unique_ptr<Entry>> m;
  Entry* Get(const rocksdb::TableProperties& p) {
    std::lock_guard<std::mutex> g(mu);
    auto it = m.find(p.orig_file_number);
    if (it != m.end()) return it->second->valid ? it->second.get() : nullptr;
    auto e = std::make_unique<Entry>();
    auto pi = p.user_collected_properties.find(kMementoProp);
    if (pi != p.user_collected_properties.end()) {
      e->buf = pi->second;
      if (qf_use(&e->qf, &e->buf[0], e->buf.size()) <= e->buf.size()) e->valid = true;
    }
    Entry* r = e->valid ? e.get() : nullptr;
    m[p.orig_file_number] = std::move(e);
    return r;
  }
};
MementoCache g_mf_cache;
std::atomic<uint64_t> g_mf_queries{0}, g_mf_negatives{0}, g_mf_nofilter{0};
bool MementoMayContain(const QF& qf, uint64_t l, uint64_t r) {
  const uint64_t mb = kMementoBits, mask = (1ull << mb) - 1;
  for (uint64_t a = l; a <= r;) {
    uint64_t b = std::min(r, (((a >> mb) + 2) << mb) - 1);
    if (qf_range_query(&qf, a >> mb, a & mask, b >> mb, b & mask, QF_NO_LOCK) != 0) return true;
    if (b == UINT64_MAX) break;
    a = b + 1;
  }
  return false;
}
}  // namespace

class RocksEngine {
 public:
  const char* Name() const { return FLAGS_system.c_str(); }
  bool blob() const { return FLAGS_system == "blobdb" || FLAGS_system == "memento"; }
  bool memento() const { return FLAGS_system == "memento"; }
  std::string Config() const {
    char b[512];
    snprintf(b, sizeof b,
             "RocksDB 8.9 (MooseLSM fork): blob=%d memento=%d blob_file=%lluMB gc_cutoff=%.2f gc_force=%.2f "
             "min_blob=%llu key_tree=leveled",
             int(blob()), int(memento()), (unsigned long long)kBlobFileMB, kBlobGcAgeCutoff,
             FLAGS_blob_gc_force_threshold, (unsigned long long)FLAGS_blob_min_size);
    return b;
  }
  bool Open(bool fresh, std::string* err) {
    rocksdb::Options o;
    o.create_if_missing = true;
    o.compression = rocksdb::kNoCompression;
    o.bottommost_compression = rocksdb::kNoCompression;
    o.write_buffer_size = size_t(FLAGS_write_buffer_mb) << 20;
    o.compaction_style = rocksdb::kCompactionStyleLevel;
    o.num_levels = 7;
    o.max_bytes_for_level_base = uint64_t(FLAGS_l1_mb) << 20;
    o.max_bytes_for_level_multiplier = 10;
    o.target_file_size_base = uint64_t(FLAGS_target_file_mb) << 20;
    o.level_compaction_dynamic_level_bytes = false;
    o.compaction_pri = rocksdb::kMinOverlappingRatio;
    o.max_background_jobs = FLAGS_max_background_jobs;
    o.max_subcompactions = 1;
    o.use_direct_reads = FLAGS_direct_io;
    o.use_direct_io_for_flush_and_compaction = FLAGS_direct_io;
    o.statistics = rocksdb::CreateDBStatistics();
    stats_ = o.statistics;
    rocksdb::BlockBasedTableOptions t;
    t.block_size = 4096;
    t.format_version = 4;
    t.checksum = rocksdb::kCRC32c;
    t.filter_policy.reset(rocksdb::NewBloomFilterPolicy(FLAGS_bloom_bits, false));
    // The block cache holds SST blocks only; blob values are not cached.
    t.block_cache = rocksdb::NewLRUCache(size_t(FLAGS_block_cache_mb) << 20);
    if (blob()) {
      o.enable_blob_files = true;
      o.min_blob_size = FLAGS_blob_min_size;
      o.blob_file_size = kBlobFileMB << 20;
      o.blob_compression_type = rocksdb::kNoCompression;
      o.enable_blob_garbage_collection = true;
      o.blob_garbage_collection_age_cutoff = kBlobGcAgeCutoff;
      o.blob_garbage_collection_force_threshold = FLAGS_blob_gc_force_threshold;
    }
    if (memento()) {
      o.table_properties_collector_factories.emplace_back(
          std::make_shared<MementoCollectorFactory>());
    }
    o.table_factory.reset(rocksdb::NewBlockBasedTableFactory(t));
    if (fresh) rocksdb::DestroyDB(FLAGS_path, o);
    rocksdb::Status s = rocksdb::DB::Open(o, FLAGS_path, &db_);
    if (!s.ok()) *err = s.ToString();
    return s.ok();
  }
  void Close() {
    delete db_;
    db_ = nullptr;
  }
  bool Put(const std::string& k, const std::string& v) {
    return db_->Put(wo_, k, v).ok();
  }
  bool Get(const std::string& k, std::string* v) {
    if (!FLAGS_get_profile) return db_->Get(ro_, k, v).ok();
    if (!bench::g_on_measure_start) bench::g_on_measure_start = GetSplitReset;
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTimeExceptForMutex);  // a timed scan may have reset it
    auto* pc = rocksdb::get_perf_context();
    pc->Reset();
    const uint64_t t0 = bench::NowNs();
    const bool ok = db_->Get(ro_, k, v).ok();
    const uint64_t t = bench::NowNs() - t0;
    g_gs.n++; g_gs.total += t;
    g_gs.value += pc->blob_read_time; g_gs.value_reads += pc->blob_read_count;   // integrated BlobDB: inside Version::Get
    g_gs.kt_ssd += pc->block_read_time; g_gs.kt_reads += pc->block_read_count;
    if (ok && v->size() < FLAGS_get_path_min_value) {
      g_gp_small++;
    } else {
      GetPath& p = g_gp[2 * (pc->blob_read_count > 0) + (pc->block_read_count > 0)];
      p.n++; p.total += t; p.value += pc->blob_read_time; p.value_reads += pc->blob_read_count;
      p.kt_ssd += pc->block_read_time; p.kt_reads += pc->block_read_count;
      p.ns.push_back(uint32_t(std::min<uint64_t>(t, UINT32_MAX)));
    }
    return ok;
  }
  size_t Scan(const std::string& start, int len, std::string* buf) {
    return ScanImpl(start, len, buf, false);
  }
  // Key-only scan: blob values are left unfetched (ReadOptions::keys_only).
  size_t ScanKeys(const std::string& start, int len, std::string* buf) {
    return ScanImpl(start, len, buf, true);
  }
  size_t ScanImpl(const std::string& start, int len, std::string* buf, bool keys_only) {
    rocksdb::ReadOptions ro = ro_;
    ro.keys_only = keys_only;
    std::string upper;
    rocksdb::Slice ub;
    if (memento()) {
      const uint64_t l = KeyToInt(start), r = l + uint64_t(len) - 1;
      upper = bench::Key(r + 1);
      ub = upper;
      ro.iterate_upper_bound = &ub;
      ro.table_filter = [l, r](const rocksdb::TableProperties& p) {
        auto* e = g_mf_cache.Get(p);
        if (!e) {
          g_mf_nofilter++;
          return true;
        }
        g_mf_queries++;
        bool may = MementoMayContain(e->qf, l, r);
        if (!may) g_mf_negatives++;
        return may;
      };
    }
    // Scan time breakdown: blob reads (perf context) vs the rest (key iteration).
    const bool timed = !keys_only && blob();
    // RocksDB (values inline) with --scan_profile: the data-block reads are timed by the I/O stats (read_nanos of
    // this thread's file reads).
    const bool rtimed = !keys_only && !blob() && FLAGS_scan_profile;
    if (timed || rtimed) {
      rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTimeExceptForMutex);
      rocksdb::get_perf_context()->Reset();
    }
    const uint64_t t0 = bench::NowNs();
    const uint64_t io_b0 = rocksdb::get_iostats_context()->bytes_read,
                   io_n0 = rocksdb::get_iostats_context()->read_nanos;
    std::unique_ptr<rocksdb::Iterator> it(db_->NewIterator(ro));
    size_t n = 0;
    // Range-lookup parts: integrated BlobDB reads the blob inside Seek / Next, so each call's time is split with the
    // perf counters of that call: read values = blob read time (SSD), locate values = blob checksum + decompression
    // time, find keys = the rest of the call; copying the value out is timed apart. RocksDB (values inline): read =
    // the SSD time of Seek / Next's data-block reads (--scan_profile), find keys = the rest.
    const auto* pcx = rocksdb::get_perf_context();
    auto snap = [&](uint64_t* r, uint64_t* l) {
      *r = timed ? pcx->blob_read_time : rtimed ? rocksdb::get_iostats_context()->read_nanos : 0;
      *l = timed ? pcx->blob_checksum_time + pcx->blob_decompress_time : 0;
    };
    auto call = [&](uint64_t dt, uint64_t r0, uint64_t l0) {
      uint64_t r1, l1; snap(&r1, &l1);
      const uint64_t rd = r1 - r0, lc = l1 - l0;
      parts_[2] += rd; parts_[1] += lc;
      parts_[0] += dt > rd + lc ? dt - rd - lc : 0;
    };
    uint64_t r0, l0; snap(&r0, &l0);
    uint64_t c0 = t0;  // creating the iterator counts as finding keys
    it->Seek(start);
    if (!keys_only) call(bench::NowNs() - c0, r0, l0);
    while (it->Valid() && n < size_t(len)) {
      const uint64_t v0 = bench::NowNs();
      if (keys_only) {
        rocksdb::Slice k = it->key();
        buf->assign(k.data(), k.size());
      } else {
        rocksdb::Slice v = it->value();
        buf->assign(v.data(), v.size());
        bench::NoteScanValue(v.data(), v.size());
        parts_[3] += bench::NowNs() - v0;
      }
      ++n;
      snap(&r0, &l0); c0 = bench::NowNs();
      it->Next();
      if (!keys_only) call(bench::NowNs() - c0, r0, l0);
    }
    if (!keys_only) {
      const uint64_t total = bench::NowNs() - t0;
      const uint64_t blob_ns = timed ? rocksdb::get_perf_context()->blob_read_time : 0;
      scan_value_ns_ += blob_ns;
      scan_key_ns_ += total > blob_ns ? total - blob_ns : 0;
      if (timed) {
        // SSD reads: value phase = blob-file reads; key phase = the rest of this scan's reads (SST blocks, readahead
        // included in bytes and device time; the count is the block reads).
        const auto* pc = rocksdb::get_perf_context();
        const uint64_t all_b = rocksdb::get_iostats_context()->bytes_read - io_b0,
                       all_n = rocksdb::get_iostats_context()->read_nanos - io_n0;
        scan_value_io_[0] += pc->blob_read_count; scan_value_io_[1] += pc->blob_read_byte;
        scan_value_io_[2] += pc->blob_read_time;
        scan_key_io_[0] += pc->block_read_count;
        scan_key_io_[1] += all_b > pc->blob_read_byte ? all_b - pc->blob_read_byte : 0;
        scan_key_io_[2] += all_n > pc->blob_read_time ? all_n - pc->blob_read_time : 0;
      }
      if (timed) rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);
    }
    return n;
  }
  std::string ShapeTag() { return ""; }
  void WaitIdle() {
    rocksdb::WaitForCompactOptions w;
    w.flush = true;
    db_->WaitForCompact(w);
  }
  std::string Stats() {
    std::string out, p;
    char b[512];
    snprintf(b, sizeof b,
             "\nSCAN_BREAKDOWN iterator key_s=%.2f value_s=%.2f\nGC_BREAKDOWN blobdb read_s=%.2f "
             "write_s=%.2f lookup_s=0 update_s=0 (relocation during key-tree compaction)\n",
             scan_key_ns_ / 1e9, scan_value_ns_ / 1e9, rocksdb::g_blob_gc_read_ns.load() / 1e9,
             rocksdb::g_blob_gc_write_ns.load() / 1e9);
    out += b;
    snprintf(b, sizeof b, "SCAN_PARTS iterator find_keys_ns=%lu locate_ns=%lu read_ns=%lu copy_ns=%lu\n",
             (unsigned long)parts_[0], (unsigned long)parts_[1], (unsigned long)parts_[2], (unsigned long)parts_[3]);
    out += b;
    snprintf(b, sizeof b,
             "SCAN_IO iterator key_reads=%lu key_bytes=%lu key_io_ns=%lu value_reads=%lu value_bytes=%lu "
             "value_io_ns=%lu\n",
             (unsigned long)scan_key_io_[0], (unsigned long)scan_key_io_[1], (unsigned long)scan_key_io_[2],
             (unsigned long)scan_value_io_[0], (unsigned long)scan_value_io_[1], (unsigned long)scan_value_io_[2]);
    out += b;
    if (FLAGS_get_profile && g_gs.n) {
      const double n = double(g_gs.n);
      snprintf(b, sizeof b, "GET_SPLIT n=%lu total_us=%.2f keytree_us=%.2f keytree_ssd_us=%.2f value_us=%.2f "
               "keytree_reads=%.3f value_reads=%.3f\n", (unsigned long)g_gs.n, g_gs.total / n / 1e3,
               (g_gs.total - g_gs.value) / n / 1e3, g_gs.kt_ssd / n / 1e3, g_gs.value / n / 1e3, g_gs.kt_reads / n,
               g_gs.value_reads / n);
      out += b;
      snprintf(b, sizeof b, "GET_PATH path,count,share,mean_us,p50_us,p90_us,p99_us,p999_us,keytree_us,"
               "kt_ssd_reads_per_get,kt_us_per_ssd_read,value_us,value_ssd_reads_per_get,value_us_per_ssd_read "
               "(min_value=%lu small=%lu)\n", (unsigned long)FLAGS_get_path_min_value, (unsigned long)g_gp_small);
      out += b;
      for (int i = 0; i < 4; i++) {
        GetPath& p = g_gp[i];
        if (!p.n) continue;
        std::sort(p.ns.begin(), p.ns.end());
        auto pct = [&](double q) { return p.ns[std::min(p.ns.size() - 1, size_t(q * p.ns.size()))] / 1e3; };
        const double c = double(p.n);
        snprintf(b, sizeof b, "GET_PATH %s,%lu,%.4f,%.2f,%.1f,%.1f,%.1f,%.1f,%.2f,%.3f,%.1f,%.2f,%.3f,%.1f\n",
                 kGetPathName[i], (unsigned long)p.n, c / n, p.total / c / 1e3, pct(0.5), pct(0.9), pct(0.99),
                 pct(0.999), (p.total - p.value) / c / 1e3, p.kt_reads / c,
                 p.kt_reads ? p.kt_ssd / double(p.kt_reads) / 1e3 : 0.0, p.value / c / 1e3, p.value_reads / c,
                 p.value_reads ? p.value / double(p.value_reads) / 1e3 : 0.0);
        out += b;
      }
    }
    if (db_->GetProperty("rocksdb.stats", &p)) out += p;
    if (blob() && db_->GetProperty("rocksdb.blob-stats", &p)) out += p + "\n";
    uint64_t v = 0;
    if (db_->GetIntProperty("rocksdb.live-sst-files-size", &v))
      out += "  live sst bytes       : " + std::to_string(v) + "\n";
    if (db_->GetIntProperty("rocksdb.live-blob-file-size", &v))
      out += "  live blob bytes      : " + std::to_string(v) + "\n";
    if (memento()) {
      out += "  memento queries " + std::to_string(g_mf_queries.load()) + " negatives " +
             std::to_string(g_mf_negatives.load()) + " unfiltered " +
             std::to_string(g_mf_nofilter.load()) + "\n";
    }
    if (stats_) out += stats_->ToString();
    return out;
  }

 private:
  rocksdb::DB* db_ = nullptr;
  std::shared_ptr<rocksdb::Statistics> stats_;
  rocksdb::WriteOptions wo_;
  rocksdb::ReadOptions ro_;
  uint64_t scan_key_ns_ = 0, scan_value_ns_ = 0;
  uint64_t scan_key_io_[3] = {0, 0, 0}, scan_value_io_[3] = {0, 0, 0};  // reads, bytes, device ns
  uint64_t parts_[4] = {0, 0, 0, 0};  // range-lookup parts (ns): find keys, locate values, read values (SSD), copy
};

int main(int argc, char** argv) { return bench::RunBench<RocksEngine>(argc, argv); }
