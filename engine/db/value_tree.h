// Value tree: the value space as an LSM tree of value SSTs with a fixed shape
// (ColumnFamilyOptions::value_tree_run_numbers / value_tree_level_capacities),
// plus the key-tree shape and the dual-path point lookup.
//
// A value-tree sorted run is either one value SST or a map SST at level -1
// whose elements route disjoint key ranges to value SSTs. Its root is that map
// SST (or the value SST itself); key-tree pointers name roots. Each root
// carries its value-tree level in TablePropertyCache::value_level.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "db/version_edit.h"

namespace TERARKDB_NAMESPACE {

class VersionStorageInfo;
class Version;
class InternalKeyComparator;
struct MutableCFOptions;

struct ValueTreeRun {
  FileMetaData* root = nullptr;
  uint64_t bytes = 0;    // bytes of the value SSTs of the run
  uint64_t entries = 0;  // entries of the value SSTs of the run
  // Value SSTs the run owns, in key order: the root itself, or the files its
  // map links that are still current. A link to a file that a partial
  // compaction moved into another run resolves (dependence map) to that run's
  // root and only forwards lookups; it is not owned.
  std::vector<FileMetaData*> files;
  bool busy = false;     // root or a linked value SST is being compacted
};

struct ValueTreeState {
  // levels[i] = runs of value-tree level i, oldest first (by file number).
  std::vector<std::vector<ValueTreeRun>> levels;
  // level_busy[i]: a run of level i is an input of a running value-tree
  // compaction. A new compaction may not read from or write to such a level.
  std::vector<bool> level_busy;
  bool any_busy = false;
  const InternalKeyComparator* icmp = nullptr;  // for key-range overlap
};

struct ValueTreePick {
  int source_level = -1;  // level whose trigger fired
  int output_level = -1;  // value-tree level of the output run
  double score = 0;
  std::vector<FileMetaData*> inputs;  // run roots
  // A single run that starts a new run of the output level: relabelled to the
  // output level in the manifest (value_level), no data is rewritten.
  bool move = false;
  // Partial compaction: `inputs` are value SSTs (the chosen source file(s) and
  // the overlapping files of the target run) plus `target_root`, the root the
  // compaction replaces; `untouched` are the target run's other value SSTs,
  // linked unchanged by the new root.
  bool partial = false;
  FileMetaData* target_root = nullptr;
  std::vector<FileMetaData*> untouched;
};

// Dual-path lookup (speculative value read). When a point lookup's key-tree
// search issues its first SSD read, the lookup's own thread locates the key in
// the value tree in memory (runs newest first: map SST, Bloom filter, index;
// Version::SpeculativeValueLocate) and submits the read of that data block
// asynchronously (Linux AIO with direct I/O, io_uring with buffered I/O), then
// continues the key-tree search. If the key tree finds a separated value, the
// lookup waits for that read, checks the block's checksum, parses it and uses
// the value only if its sequence number equals the key-tree pointer's, so a
// wrong guess costs one read, never a wrong value. A read that turns out
// unneeded is abandoned and reaped later without waiting. Needs Bloom filters
// on value SSTs (built while this is on). Process-wide, default off.
void SetValueTreeSpecAio(bool on);
bool ValueTreeSpecAio();
// Value SSTs are built with Bloom filters (dual-path lookup on).
bool ValueTreeValueFilters();
// The key-tree read that fires the dual-path lookup (file_reader_writer.cc,
// direct I/O): submitted with AIO, then the value read is started, then this
// read is waited for. Bytes read, or -1 if not read (the caller reads it).
long ValueTreeAioReadWhileFiring(int fd, char* buf, size_t len, uint64_t offset);
// Buffered I/O: reads [offset, offset + len) only if it is in the page cache
// (preadv2 RWF_NOWAIT); bytes read, or -1 if the read would block.
long ValueTreeBufferedProbe(int fd, char* buf, size_t len, uint64_t offset);
// Where a value-tree point lookup would read its data block: set by
// BlockBasedTable::Get instead of reading the block while g_vt_spec_locate
// is set (that Get then returns Status::Incomplete).
struct ValueTreeSpecLoc {
  bool found = false;
  bool no_filter = false;  // the table has no Bloom filter: the run is a guess
  void* table = nullptr;  // the BlockBasedTable
  uint64_t offset = 0, size = 0;  // the data block's handle
};
extern thread_local ValueTreeSpecLoc* g_vt_spec_locate;
struct ValueTreeSpecTask;
// The lookup's parked task: started by the key-tree search's first SSD read.
extern thread_local ValueTreeSpecTask* g_vt_spec_pending;
// Starts the parked task, if any (called before an SSD read).
void ValueTreeSpecFire();
struct ValueTreeSpecTask {
  const Version* version = nullptr;
  std::string user_key;
  uint64_t snapshot = 0;
  std::atomic<int> state{0};  // 0 new, 1 read submitted, 2 done
  bool found = false;
  uint64_t seq = 0;
  std::string value;
  int runs_probed = 0;
  // Statistics (ValueTreeSpecStats only; steady-clock ns and the value read).
  uint64_t t_fire = 0, t_start = 0, t_done = 0;
  uint64_t w_reads = 0, w_bytes = 0, w_read_ns = 0;
  // The located block and its AIO / io_uring slot (-1: none).
  ValueTreeSpecLoc loc;
  int aio_slot = -1;
  bool done_before_wait = false;  // the read had completed when the key tree finished
};
// Waits for the task's read (then parses the block into found/seq/value);
// returns the wait in ns.
uint64_t ValueTreeSpecWait(ValueTreeSpecTask* task);
// The lookup needs no value from the task: abandons its read (reaped later).
uint64_t ValueTreeSpecCancel(ValueTreeSpecTask* task);
// Point-lookup statistics: per lookup, its path, whole-Get latency histogram,
// key-tree search time and SSD reads, value fetch time and SSD reads, and the
// wait for the dual-path read; per dual-path read: locate and read times,
// whether the read finished before the key-tree search. Recorded only while
// measuring (Start..Stop, the benchmark's measured test), with or without the
// dual path, so a run without it gives the same paths for comparison. Enabling
// it also times every direct SSD read (g_rafr_time_all) and defers separated
// value fetches to DBImpl::GetImpl (as the dual path does) so the path is
// known.
void SetValueTreeSpecStats(bool on);
bool ValueTreeSpecStats();  // enabled and measuring
void ValueTreeSpecStatsStart();
void ValueTreeSpecStatsStop();
std::string DescribeValueTreeSpecStats();
inline uint64_t ValueTreeNowNanos() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}
enum ValueTreeGetPath {
  kVtgMemtable = 0,  // found in a memtable
  kVtgInline0,       // inline value (or none), key-tree search read no SSD block
  kVtgInline1,       // inline value (or none), key-tree search read the SSD
  kVtgSep0,          // separated value, key-tree search read no SSD block
  kVtgSep1,          // separated value, key-tree search read the SSD, no dual path
  kVtgSep1Used,      // ... dual path, its value was used
  kVtgSep1Fallback,  // ... dual path, not usable (not found / other version)
  kVtgPaths
};
struct ValueTreeGetSample {
  int path = kVtgMemtable;
  uint64_t total_ns = 0, keytree_ns = 0, kt_reads = 0, kt_read_ns = 0;
  uint64_t fetch_ns = 0, fetch_reads = 0, fetch_read_ns = 0, wait_ns = 0;
  const ValueTreeSpecTask* task = nullptr;  // the dual-path task, if one ran
  uint64_t t_keytree_done = 0;
};
void ValueTreeSpecRecordGet(const ValueTreeGetSample& g);
// Set by DBImpl::GetImpl while a dual-path read may be in flight: GetContext
// then returns a separated value unfetched (Version state, see
// GetSeparatedRef), so the caller can use the dual-path value instead of
// fetching it again.
extern thread_local bool g_vt_defer_value_fetch;
// Value caching: when off, reads of separated values (point-lookup fetch,
// ScanValues) never insert value-SST blocks into the block cache, so the cache
// holds key-tree blocks only. Default on (stock behaviour). Process-wide.
void SetValueCacheFill(bool on);
bool ValueCacheFill();
// Version refresh in value-tree compactions: a compaction pins the value SSTs
// it reads and, every `ms` milliseconds, does its liveness lookups on the
// current version instead of its input version, which it releases, so
// key-tree files compacted away meanwhile can be deleted (and SST files that
// left every version are deleted at once, see DBImpl::FindObsoleteFiles).
// 0 = off (the input version is held to the end; stock obsolete-file rules).
// Process-wide, default 1000.
void SetValueTreeVersionRefreshMs(uint64_t ms);
uint64_t ValueTreeVersionRefreshMs();

// Group the level -1 files of `vstorage` into value-tree runs by level.
void CollectValueTree(const VersionStorageInfo& vstorage,
                      const MutableCFOptions& mopts, ValueTreeState* state);

// Apply the shape rules. Returns true and fills `pick` when a value-tree
// compaction is due. Compactions whose source and output levels are both idle
// may run concurrently with others.
bool PickValueTree(const ValueTreeState& state, const MutableCFOptions& mopts,
                   ValueTreePick* pick);

// Value-tree level-0 run counts (flush files not yet compacted or relabelled
// into level 1) at which writes slow down and stop.
constexpr int kValueTreeL0SlowdownRuns = 8;
constexpr int kValueTreeL0StopRuns = 16;
// Runs of value-tree level 0 (backpressure input).
int ValueTreeL0Runs(const ValueTreeState& state);

// The shape, then one line per level: "level i: runs=k limit=n seal=s bytes=b [runs]".
std::string DescribeValueTree(const ValueTreeState& state,
                              const MutableCFOptions& mopts);

// Process-wide counters, printed with the rocksdb.value-tree property:
// value-tree compactions by kind (source level, self-merge flag) and the
// anatomy of ScanValues calls.
struct ValueTreeDiag {
  static constexpr int kLevels = 8;
  // merges, index = 2 * min(source, kLevels - 1) + (source == output)
  std::atomic<uint64_t> merges[2 * kLevels], in_bytes[2 * kLevels],
      in_entries[2 * kLevels], kept_entries[2 * kLevels],
      kept_bytes[2 * kLevels], out_bytes[2 * kLevels], micros[2 * kLevels];
  // ScanValues
  std::atomic<uint64_t> scans, keys, sep_values, runs_touched, seeks, steps,
      prefetch_bytes, value_bytes;
  std::atomic<uint64_t> runs_hist[17];  // runs touched per scan (16 = 16+)
  std::atomic<uint64_t> level_values[kLevels], level_runs[kLevels];
  // by hotness of the scan's start key: bucket = number of decimal digits of
  // the key's numeric id (the benchmark's ids are Zipf ranks, 0 = hottest)
  std::atomic<uint64_t> hot_scans[kLevels], hot_runs[kLevels],
      hot_values[kLevels], hot_last_values[kLevels];
  // Time breakdowns (nanoseconds). Value-tree compaction: reading entries,
  // key-tree lookups for liveness, writing output. Stock TerarkDB GC: the same
  // three. ScanValues: pass 1 (key-tree iteration, collecting pointers) and
  // pass 2 (value reads, including the copy into the result).
  std::atomic<uint64_t> vtc_read_ns, vtc_lookup_ns, vtc_write_ns, vtc_total_ns;
  std::atomic<uint64_t> gc_read_ns, gc_lookup_ns, gc_write_ns, gc_total_ns;
  std::atomic<uint64_t> scan_pass1_ns, scan_pass2_ns;
  // Runs moved to the next level without rewriting (ValueTreePick::move).
  std::atomic<uint64_t> moves, move_bytes;
  // Point-lookup profiling (only while the calling thread's perf level times):
  // the lazy value fetch at the end of DBImpl::GetImpl, i.e. after the key
  // tree has been searched. Block reads and table-cache lookups inside it.
  std::atomic<uint64_t> get_fetch_count, get_fetch_ns, get_fetch_block_reads,
      get_fetch_block_read_ns, get_fetch_find_table_ns, get_fetch_cache_hits;
  // ScanValues SSD reads per pass: count, bytes and device time (the time only
  // while the calling thread's perf level times operations), and pass 2's
  // table-cache lookups (finding each run's value SSTs).
  std::atomic<uint64_t> scan_key_reads, scan_key_bytes, scan_key_io_ns,
      scan_val_reads, scan_val_bytes, scan_val_io_ns, scan_val_find_ns,
      scan_val_mem_reads;
  // Time spent copying values out in pass 2.
  std::atomic<uint64_t> scan_val_copy_ns;
  // Point lookups: SSD reads and their time inside the value fetch (the
  // get_fetch_block_* counters also count blocks read from in-memory files).
  std::atomic<uint64_t> get_fetch_ssd_reads, get_fetch_ssd_ns;
  // Partial compactions: count, value SSTs rewritten from the target run,
  // value SSTs kept without rewrite (moved source files and untouched target
  // files), bytes written.
  std::atomic<uint64_t> partial_count, partial_rewritten, partial_untouched,
      partial_out_bytes;
  // Picks a partial compaction could not express (whole-run compaction instead).
  std::atomic<uint64_t> partial_fallback;
  // Dual-path lookups: started by a key-tree SSD read, reads submitted, used
  // (sequence matched), found a different or no version though the key tree
  // pointed to a separated value, not needed (the key tree found an inline
  // value, a deletion or nothing), runs probed, and the wait for the reads.
  std::atomic<uint64_t> spec_fired, spec_submitted, spec_used, spec_mismatch,
      spec_unneeded, spec_runs_probed, spec_wait_ns;
};
// Key-tree level sizes by key-tree bytes. TerarkDB scores a level by
// FileSizeWithBlob (a key SST plus the separated values it points to), so with
// separated values the key tree's real levels are far smaller than their
// targets. Process-wide, default off.
void SetKeyTreePlainSize(bool on);
bool KeyTreePlainSize();
// Key-tree shape: Moose's configuration space for the key tree (per-level capacities and run limits) with RocksDB's
// partial, file-at-a-time compaction. Logical key-tree level j (1..K) holds at most caps[j-1] bytes (compensated
// key-tree bytes, as the level scores) in at most runs[j-1] sorted runs; level 0 stays RocksDB's (flush files,
// level0_file_num_compaction_trigger). Logical level j owns the physical levels first[j-1] .. Bottom(j), one sorted run
// each; runs fill the slots from the bottom up, so the deepest slot holds the oldest run and a lookup, which searches
// the physical levels in order, meets newer versions first. Compactions (the key-tree-shape path of
// LevelCompactionBuilder in compaction_picker.cc):
//  - inflow into level j (all level-0 files, or one file of level j-1's oldest run with its clean-cut expansion) goes
//    into the newest run of level j while that run is below its seal size C_j / n_j or no slot above it is free, else
//    as a new run into the free slot above it (KeyTreeInflowSlot);
//  - drain: while level j (j < K) holds more than C_j bytes, files of its oldest run go one at a time into level j+1,
//    as RocksDB's leveled compaction does (min-overlapping-ratio order, against the run they go into); a file that
//    overlaps nothing there moves without a rewrite;
//  - shift: a run whose slot below it (in the same logical level) is empty moves down with a metadata-only move, so a
//    drained bottom slot frees a slot for a new run at the top. While a shift is pending in a level, no compaction
//    reads from or writes into that level.
// With every run limit 1 this is RocksDB's leveled compaction with per-level capacities. The last level is never
// drained: it is sized to hold all keys. Process-wide (one DB per process); set before the DB opens, with
// num_levels = 1 + sum(runs).
struct KeyTreeShape {
  std::vector<int> runs;       // n_1 .. n_K
  std::vector<uint64_t> caps;  // C_1 .. C_K, bytes
  std::vector<int> first;      // first physical level of logical level j at first[j-1]
  std::vector<int> logical;    // logical level of physical level p (0 for level 0)
  int num_levels = 0;          // 1 + sum(runs)
  int K() const { return int(runs.size()); }
  int Bottom(int j) const { return first[j - 1] + runs[j - 1] - 1; }
  uint64_t Seal(int j) const {
    return std::max<uint64_t>(1, caps[j - 1] / uint64_t(std::max(1, runs[j - 1])));
  }
};
void SetKeyTreeShape(const std::vector<int>& runs, const std::vector<uint64_t>& caps);
const KeyTreeShape* GetKeyTreeShape();  // nullptr when no shape is set
// Bytes of physical level p (compensated sizes, files being compacted included).
uint64_t KeyTreeSlotBytes(const VersionStorageInfo& vstorage, int p);
// Physical level that inflow into logical level j writes to (see above).
int KeyTreeInflowSlot(const VersionStorageInfo& vstorage, int j);
// The deepest slot of logical level j that holds files above an empty slot of the same level (a pending shift), or
// -1. A level with a pending shift takes part in no other compaction.
int KeyTreeShiftSlot(const VersionStorageInfo& vstorage, int j);
// Runs (non-empty slots) of logical level j.
int KeyTreeRuns(const VersionStorageInfo& vstorage, int j);
// One line per logical level: "kt level j: runs=r/n bytes=b/C [slot bytes, newest first]".
std::string DescribeKeyTree(const VersionStorageInfo& vstorage);
// Key-tree-shape compactions by kind (process-wide).
struct KeyTreeDiag {
  std::atomic<uint64_t> l0_merge{0}, l0_new_run{0}, drain_merge{0}, drain_new_run{0}, shifts{0}, shift_files{0},
      intra_l0{0}, blocked_by_shift{0}, in_place{0};  // in_place: marked files rewritten within their run
  std::atomic<uint64_t> l0_skips{0}, l0_skipped_levels{0};  // level 0 compacted past empty levels it overflows
};
extern KeyTreeDiag g_key_tree_diag;
std::string DescribeKeyTreeDiag();

extern ValueTreeDiag g_value_tree_diag;
// Set by DBImpl::GetImpl while a point lookup runs on this thread: the value
// fetch (Version::fetch_buffer) then adds its share to the get_fetch_* counters.
extern thread_local bool g_value_tree_in_get;
std::string DescribeValueTreeDiag();

}  // namespace TERARKDB_NAMESPACE
