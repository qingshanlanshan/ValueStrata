// Unified benchmark driver for DiffKV (Titan-based, with its own RocksDB; built with baselines/diffkv.patch and
// baselines/diffkv-rocksdb.patch). Key tree and value tree use DiffKV's own recommended configuration; cache, write
// buffer, Bloom bits, background jobs and direct I/O come from the common flags.
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include "bench_core.h"
#include "rocksdb/cache.h"
#include "rocksdb/filter_policy.h"
#include "rocksdb/iterator.h"
#include "rocksdb/iostats_context.h"
#include "rocksdb/options.h"
#include "rocksdb/perf_context.h"
#include "rocksdb/perf_level.h"
#include "rocksdb/statistics.h"
#include "rocksdb/table.h"
#include "titan/db.h"
#include "titan/options.h"

// DiffKV timers (global scope in the DiffKV sources; micros): value merge in compaction and Titan GC.
extern std::atomic<uint64_t> blob_merge_time, blob_read_time, gc_update_lsm, gc_read_lsm, gc_write_value,
    gc_sample, gc_total;
// Iterator blob-fetch profiling (baselines/diffkv.patch, src/db_iter.h): fetch time (ns), the fetches' SSD reads
// (count, bytes, device ns), and the number and record bytes of the fetches.
extern std::atomic<uint64_t> diffkv_iter_blob_ns;
extern std::atomic<uint64_t> diffkv_iter_blob_reads, diffkv_iter_blob_bytes, diffkv_iter_blob_io_ns;
extern std::atomic<uint64_t> diffkv_iter_blob_fetches, diffkv_iter_blob_rec_bytes;
// Reads issued by this thread (baselines/diffkv-rocksdb.patch, util/file_reader_writer.cc).
namespace rocksdb { extern thread_local uint64_t g_rafr_reads; }

namespace titan = rocksdb::titandb;

DEFINE_uint64(min_blob_size, 0, "DiffKV: values >= this are separated");
DEFINE_bool(get_profile, false,
            "time every point lookup with the perf context and print GET_SPLIT: key tree (the base DB's Get: "
            "snapshot, memtable, SST search, post) vs the value read after it");
DEFINE_uint64(mid_blob_size, 4294967296ull, "DiffKV: values >= this go to the vLog");

namespace {
constexpr int kMaxSortedRuns = 10;     // DiffKV: vTree sorted-run limit
constexpr int kIdleQuietPolls = 20;    // WaitIdle: consecutive idle polls (50 ms each)

// Point-lookup split over the measured test (reset when the measurement starts).
struct GetSplit { uint64_t n = 0, total = 0, keytree = 0, kt_ssd = 0, kt_reads = 0; };
GetSplit g_gs;
void GetSplitReset() { g_gs = GetSplit(); }
}  // namespace

class DiffKVEngine {
 public:
  const char* Name() const { return "diffkv"; }
  std::string Config() const {
    char b[256];
    snprintf(b, sizeof b, "DiffKV (Titan-based): min_blob=%llu mid_blob=%llu max_sorted_runs=%d",
             (unsigned long long)FLAGS_min_blob_size, (unsigned long long)FLAGS_mid_blob_size, kMaxSortedRuns);
    return b;
  }
  bool Open(bool fresh, std::string* err) {
    // Close() keeps the instance (see below); a later phase in the same
    // process (--workload=both) reuses it instead of reopening a locked DB.
    if (db_ != nullptr && !fresh) return true;
    titan::TitanOptions o;
    o.create_if_missing = true;
    o.write_buffer_size = size_t(FLAGS_write_buffer_mb) << 20;
    o.max_bytes_for_level_base = size_t(FLAGS_write_buffer_mb) << 20;
    o.target_file_size_base = 16 << 20;
    o.max_background_jobs = FLAGS_max_background_jobs;
    o.compression = rocksdb::kNoCompression;
    o.use_direct_reads = FLAGS_direct_io;
    o.use_direct_io_for_flush_and_compaction = FLAGS_direct_io;
    o.compaction_pri = rocksdb::kMinOverlappingRatio;
    o.level_compaction_dynamic_level_bytes = true;
    o.base_level_for_dynamic_level_bytes = 4;
    o.level_merge = true;
    o.range_merge = true;
    o.lazy_merge = true;
    o.sep_before_flush = true;
    o.max_sorted_runs = kMaxSortedRuns;
    o.mid_blob_size = FLAGS_mid_blob_size;
    o.min_blob_size = FLAGS_min_blob_size;
    o.blob_file_target_size = 8 << 20;
    o.disable_background_gc = false;
    o.max_background_gc = 4;
    o.min_gc_batch_size = 32 << 20;
    o.max_gc_batch_size = 64 << 20;
    o.blob_file_discardable_ratio = 0.3;
    o.statistics = rocksdb::CreateDBStatistics();
    stats_ = o.statistics;
    rocksdb::BlockBasedTableOptions t;
    t.block_cache = rocksdb::NewLRUCache(size_t(FLAGS_block_cache_mb) << 20);
    t.block_size = 4096;
    t.filter_policy.reset(rocksdb::NewBloomFilterPolicy(FLAGS_bloom_bits));
    o.table_factory.reset(rocksdb::NewBlockBasedTableFactory(t));
    if (fresh) rocksdb::DestroyDB(FLAGS_path, o);
    auto s = titan::TitanDB::Open(o, FLAGS_path, &db_);
    if (!s.ok()) *err = s.ToString();
    return s.ok();
  }
  // TitanDB's close path can crash on teardown, so the instance is never
  // closed; the process exits after its last phase.
  void Close() {}
  bool Put(const std::string& k, const std::string& v) { return db_->Put(wo_, k, v).ok(); }
  bool Get(const std::string& k, std::string* v) {
    if (!FLAGS_get_profile) return db_->Get(ro_, k, v).ok();
    if (!bench::g_on_measure_start) bench::g_on_measure_start = GetSplitReset;
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTimeExceptForMutex);
    auto* pc = rocksdb::get_perf_context();
    pc->Reset();
    const uint64_t t0 = bench::NowNs();
    const bool ok = db_->Get(ro_, k, v).ok();
    g_gs.n++; g_gs.total += bench::NowNs() - t0;
    g_gs.keytree += pc->get_snapshot_time + pc->get_from_memtable_time + pc->get_from_output_files_time +
                    pc->get_post_process_time;
    g_gs.kt_ssd += pc->block_read_time; g_gs.kt_reads += pc->block_read_count;
    return ok;
  }
  size_t Scan(const std::string& start, int len, std::string* buf) {
    // Scan time breakdown: blob fetches inside the iterator (db_iter.h timer) vs the rest.
    if (FLAGS_scan_profile && !perf_on_) {
      rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTimeExceptForMutex);
      perf_on_ = true;
    }
    // SSD reads of the whole scan; the blob fetches' share is counted inside the iterator.
    const uint64_t r0 = rocksdb::g_rafr_reads, io_b0 = rocksdb::get_iostats_context()->bytes_read,
                   io_n0 = rocksdb::get_iostats_context()->read_nanos;
    const uint64_t vr0 = diffkv_iter_blob_reads.load(), vb0 = diffkv_iter_blob_bytes.load(),
                   vn0 = diffkv_iter_blob_io_ns.load();
    const uint64_t b0 = diffkv_iter_blob_ns.load(), t0 = bench::NowNs();
    // Range-lookup parts: DiffKV fetches the blob when the iterator lands on the entry (timed inside the iterator,
    // with its SSD time): find keys = iterator time minus blob fetches, read values = SSD time of the blob fetches,
    // locate values = the rest of the blob fetches, copy = copying the value out.
    const uint64_t it0 = bench::NowNs(), bl0 = diffkv_iter_blob_ns.load(), bio0 = diffkv_iter_blob_io_ns.load();
    std::unique_ptr<rocksdb::Iterator> it(db_->NewIterator(ro_));
    size_t n = 0;
    uint64_t copy = 0;
    for (it->Seek(start); it->Valid() && n < size_t(len); it->Next(), ++n) {
      const uint64_t v0 = bench::NowNs();
      rocksdb::Slice v = it->value();
      buf->assign(v.data(), v.size());
      copy += bench::NowNs() - v0;
      ret_bytes_ += v.size();
      bench::NoteScanValue(v.data(), v.size());
    }
    {
      const uint64_t all = bench::NowNs() - it0, bl = diffkv_iter_blob_ns.load() - bl0,
                     bio = diffkv_iter_blob_io_ns.load() - bio0;
      parts_[3] += copy; parts_[2] += bio; parts_[1] += bl > bio ? bl - bio : 0;
      parts_[0] += all > bl + copy ? all - bl - copy : 0;
    }
    const uint64_t total = bench::NowNs() - t0, blob_ns = diffkv_iter_blob_ns.load() - b0;
    scan_value_ns_ += blob_ns;
    scan_key_ns_ += total > blob_ns ? total - blob_ns : 0;
    const uint64_t vr = diffkv_iter_blob_reads.load() - vr0, vb = diffkv_iter_blob_bytes.load() - vb0,
                   vn = diffkv_iter_blob_io_ns.load() - vn0;
    const uint64_t ar = rocksdb::g_rafr_reads - r0, ab = rocksdb::get_iostats_context()->bytes_read - io_b0,
                   an = rocksdb::get_iostats_context()->read_nanos - io_n0;
    scan_value_io_[0] += vr; scan_value_io_[1] += vb; scan_value_io_[2] += vn;
    scan_key_io_[0] += ar > vr ? ar - vr : 0; scan_key_io_[1] += ab > vb ? ab - vb : 0;
    scan_key_io_[2] += an > vn ? an - vn : 0;
    return n;
  }
  std::string ShapeTag() { return ""; }
  // Key-only scan: TitanReadOptions::key_only leaves blob values unfetched.
  size_t ScanKeys(const std::string& start, int len, std::string* buf) {
    titan::TitanReadOptions ro(ro_);
    ro.key_only = true;
    std::unique_ptr<rocksdb::Iterator> it(db_->NewIterator(ro, db_->DefaultColumnFamily()));
    size_t n = 0;
    for (it->Seek(start); it->Valid() && n < size_t(len); it->Next(), ++n) {
      rocksdb::Slice k = it->key();
      buf->assign(k.data(), k.size());
    }
    return n;
  }
  void WaitIdle() {
    db_->Flush(rocksdb::FlushOptions());
    int quiet = 0;
    while (quiet < kIdleQuietPolls) {
      bool busy = IntProp("rocksdb.num-running-flushes") ||
                  IntProp("rocksdb.num-running-compactions") ||
                  IntProp("rocksdb.compaction-pending") ||
                  IntProp("rocksdb.mem-table-flush-pending");
      quiet = busy ? 0 : quiet + 1;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }
  std::string Stats() {
    std::string out, p;
    char b[384];
    // DiffKV's own timers (micros): value merge in compaction (read/write values) and Titan GC.
    snprintf(b, sizeof b,
             "\nSCAN_BREAKDOWN iterator key_s=%.2f value_s=%.2f\nGC_BREAKDOWN diffkv merge_read_s=%.2f "
             "merge_write_s=%.2f gc_read_lsm_s=%.2f gc_update_lsm_s=%.2f gc_write_value_s=%.2f "
             "gc_sample_s=%.2f gc_total_s=%.2f\n",
             scan_key_ns_ / 1e9, scan_value_ns_ / 1e9, blob_read_time.load() / 1e6,
             blob_merge_time.load() / 1e6, gc_read_lsm.load() / 1e6, gc_update_lsm.load() / 1e6,
             gc_write_value.load() / 1e6, gc_sample.load() / 1e6, gc_total.load() / 1e6);
    out += b;
    snprintf(b, sizeof b, "SCAN_PARTS iterator find_keys_ns=%lu locate_ns=%lu read_ns=%lu copy_ns=%lu "
             "returned_bytes=%lu blob_fetches=%lu blob_rec_bytes=%lu\n",
             (unsigned long)parts_[0], (unsigned long)parts_[1], (unsigned long)parts_[2], (unsigned long)parts_[3],
             (unsigned long)ret_bytes_, (unsigned long)diffkv_iter_blob_fetches.load(),
             (unsigned long)diffkv_iter_blob_rec_bytes.load());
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
               "keytree_reads=%.3f\n", (unsigned long)g_gs.n, g_gs.total / n / 1e3, g_gs.keytree / n / 1e3,
               g_gs.kt_ssd / n / 1e3, (g_gs.total - g_gs.keytree) / n / 1e3, g_gs.kt_reads / n);
      out += b;
    }
    if (db_->GetProperty("rocksdb.stats", &p)) out += p;
    if (stats_) out += stats_->ToString();
    return out;
  }

 private:
  uint64_t IntProp(const char* name) {
    uint64_t v = 0;
    db_->GetIntProperty(name, &v);
    return v;
  }
  titan::TitanDB* db_ = nullptr;
  std::shared_ptr<rocksdb::Statistics> stats_;
  rocksdb::WriteOptions wo_;
  rocksdb::ReadOptions ro_;
  uint64_t scan_key_ns_ = 0, scan_value_ns_ = 0;
  uint64_t scan_key_io_[3] = {0, 0, 0}, scan_value_io_[3] = {0, 0, 0};  // reads, bytes, device ns
  uint64_t parts_[4] = {0, 0, 0, 0};  // range-lookup parts (ns): find keys, locate, read (SSD), copy
  uint64_t ret_bytes_ = 0;            // value bytes returned by range lookups
  bool perf_on_ = false;
};

int main(int argc, char** argv) { return bench::RunBench<DiffKVEngine>(argc, argv); }
