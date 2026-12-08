// Value tree: run collection, shape rules, key-tree shape, dual-path lookup and
// description. See db/value_tree.h.
#include "db/value_tree.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <memory>
#include <mutex>
#include <unordered_set>

#include <libaio.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cstring>
#include <stdlib.h>
#include <time.h>

#include "db/version_set.h"
#include "options/cf_options.h"
#include "table/block_based_table_reader.h"
#include "table/format.h"
#include "util/file_reader_writer.h"

namespace TERARKDB_NAMESPACE {

namespace {
std::atomic<bool> g_value_cache_fill{true};
}  // namespace
void SetValueCacheFill(bool on) { g_value_cache_fill = on; }
bool ValueCacheFill() { return g_value_cache_fill.load(std::memory_order_relaxed); }
namespace {
// A value-tree compaction can run for minutes; holding its input version that
// long keeps every key-tree file compacted away meanwhile on disk.
std::atomic<uint64_t> g_version_refresh_ms{1000};
}  // namespace
void SetValueTreeVersionRefreshMs(uint64_t ms) { g_version_refresh_ms = ms; }
uint64_t ValueTreeVersionRefreshMs() {
  return g_version_refresh_ms.load(std::memory_order_relaxed);
}

// Direct SSD reads issued by the calling thread (util/file_reader_writer.cc).
extern thread_local uint64_t g_rafr_reads, g_rafr_bytes, g_rafr_ns;
extern std::atomic<bool> g_rafr_time_all;
thread_local ValueTreeSpecTask* g_vt_spec_pending = nullptr;
thread_local ValueTreeSpecLoc* g_vt_spec_locate = nullptr;
namespace {
// Dual-path lookup (value_tree.h): per-thread Linux AIO context; a slot holds
// one read and its aligned buffer.
std::atomic<bool> g_spec_aio{false};
constexpr int kAioSlots = 32;
struct AioSlot {
  iocb cb;
  char* buf = nullptr;
  size_t cap = 0, skip = 0;  // skip: block start within the aligned read
  bool busy = false;       // submitted, not yet released
  bool done = false;       // completion seen
  bool abandoned = false;  // released by its lookup before completion
  long res = 0;
  uint64_t t_done = 0;
};
struct AioThread {
  io_context_t ctx = 0;
  bool ok = false, tried = false;
  AioSlot slots[kAioSlots];
  bool Init() {
    if (!tried) {
      tried = true;
      ok = io_setup(kAioSlots, &ctx) == 0;
    }
    return ok;
  }
  // Collects completed reads (blocking: at least one); an abandoned read's
  // slot becomes free.
  void Reap(bool block) {
    io_event ev[kAioSlots];
    timespec zero{0, 0};
    const int n = io_getevents(ctx, block ? 1 : 0, kAioSlots, ev, block ? nullptr : &zero);
    const uint64_t now = ValueTreeNowNanos();
    for (int i = 0; i < n; ++i) {
      AioSlot* a = static_cast<AioSlot*>(ev[i].data);
      a->res = long(ev[i].res);
      a->t_done = now;
      if (a->abandoned) {
        a->busy = false;
        a->abandoned = false;
      } else {
        a->done = true;
      }
    }
  }
  ~AioThread() {
    if (ok) {
      for (;;) {
        bool any = false;
        for (auto& a : slots) any |= a.busy && !a.done;
        if (!any) break;
        Reap(true);
      }
      io_destroy(ctx);
    }
    for (auto& a : slots) free(a.buf);
  }
};
thread_local AioThread g_aio;
// Buffered I/O: Linux AIO is synchronous on buffered files, so without direct
// I/O the value read goes through a per-thread io_uring (raw syscalls), which
// reads buffered files asynchronously and fills the page cache. A task's
// aio_slot >= kUringBase names an io_uring slot.
constexpr int kUringSlots = 32;
constexpr int kUringBase = 1000;
struct UringSlot {
  char* buf = nullptr;
  size_t cap = 0;
  bool busy = false, done = false, abandoned = false;
  long res = 0;
  uint64_t t_done = 0;
};
struct UringThread {
  int fd = -1;
  bool ok = false, tried = false;
  unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
  unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
  io_uring_sqe* sqes = nullptr;
  io_uring_cqe* cqes = nullptr;
  void *sq_ptr = nullptr, *cq_ptr = nullptr;
  size_t sq_len = 0, cq_len = 0, sqe_len = 0;
  UringSlot slots[kUringSlots];
  bool Init() {
    if (tried) return ok;
    tried = true;
    io_uring_params p;
    memset(&p, 0, sizeof p);
    fd = int(syscall(__NR_io_uring_setup, kUringSlots, &p));
    if (fd < 0) return false;
    sq_len = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_len = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) sq_len = cq_len = std::max(sq_len, cq_len);
    sq_ptr = mmap(nullptr, sq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; close(fd); fd = -1; return false; }
    cq_ptr = single ? sq_ptr
                    : mmap(nullptr, cq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; return false; }
    sqe_len = p.sq_entries * sizeof(io_uring_sqe);
    void* e = mmap(nullptr, sqe_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (e == MAP_FAILED) return false;
    sqes = static_cast<io_uring_sqe*>(e);
    char* sq = static_cast<char*>(sq_ptr);
    char* cq = static_cast<char*>(cq_ptr);
    sq_head = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
    sq_tail = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask = reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_array = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    cq_head = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask = reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cqes = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
    ok = true;
    return ok;
  }
  // Queues and submits one read; false if the kernel did not take it (the
  // entry may still be submitted later: the caller marks the slot abandoned).
  bool Submit(int slot, int file_fd, char* buf, size_t len, uint64_t off) {
    const unsigned tail = *sq_tail;  // only this thread writes the tail
    const unsigned head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
    if (tail - head >= unsigned(kUringSlots)) return false;
    const unsigned idx = tail & *sq_mask;
    io_uring_sqe* e = &sqes[idx];
    memset(e, 0, sizeof *e);
    e->opcode = IORING_OP_READ;
    e->fd = file_fd;
    e->addr = reinterpret_cast<uint64_t>(buf);
    e->len = unsigned(len);
    e->off = off;
    e->user_data = uint64_t(slot);
    sq_array[idx] = idx;
    __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
    return syscall(__NR_io_uring_enter, fd, 1, 0, 0, nullptr, 0) == 1;
  }
  // Collects completed reads (blocking: until at least one); an abandoned
  // read's slot becomes free.
  void Reap(bool block) {
    for (;;) {
      unsigned head = *cq_head;
      const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      const uint64_t now = ValueTreeNowNanos();
      bool got = false;
      for (; head != tail; ++head) {
        const io_uring_cqe* c = &cqes[head & *cq_mask];
        if (c->user_data < uint64_t(kUringSlots)) {
          UringSlot& a = slots[c->user_data];
          a.res = long(c->res);
          a.t_done = now;
          if (a.abandoned) {
            a.busy = false;
            a.abandoned = false;
          } else {
            a.done = true;
          }
        }
        got = true;
      }
      __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
      if (got || !block) return;
      syscall(__NR_io_uring_enter, fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
    }
  }
  ~UringThread() {
    if (ok) {
      for (;;) {
        bool any = false;
        for (auto& a : slots) any |= a.busy && !a.done;
        if (!any) break;
        Reap(true);
      }
    }
    if (sqes) munmap(sqes, sqe_len);
    if (cq_ptr && cq_ptr != sq_ptr) munmap(cq_ptr, cq_len);
    if (sq_ptr) munmap(sq_ptr, sq_len);
    if (fd >= 0) close(fd);
    for (auto& a : slots) free(a.buf);
  }
};
thread_local UringThread g_uring;
// Outcomes of dual-path lookups: not located (no run may hold the key, or a
// run without a Bloom filter), located; for the reads waited for: short read,
// block not usable (checksum, compression, parse), key past the block, another
// key, another type, found.
std::atomic<uint64_t> g_aio_not_located{0}, g_aio_no_filter{0}, g_aio_located{0}, g_aio_short{0},
    g_aio_bad_block{0}, g_aio_past_block{0}, g_aio_other_key{0}, g_aio_other_type{0}, g_aio_found{0};
// Locates the value's data block and submits its read; state 1 if submitted.
void SpecAioStart(ValueTreeSpecTask* t) {
  t->t_fire = ValueTreeNowNanos();
  if (!g_aio.Init()) return;
  g_aio.Reap(false);
  int probed = 0;
  const bool located = t->version->SpeculativeValueLocate(Slice(t->user_key), t->snapshot, &t->loc, &probed);
  t->runs_probed = probed;
  g_value_tree_diag.spec_runs_probed += uint64_t(probed);
  if (!located) {
    (t->loc.found && t->loc.no_filter ? g_aio_no_filter : g_aio_not_located)++;
    return;
  }
  g_aio_located++;
  auto* table = static_cast<BlockBasedTable*>(t->loc.table);
  RandomAccessFileReader* fr = table->SpecFile();
  if (fr == nullptr) return;
  if (!fr->use_direct_io()) {  // buffered I/O: io_uring, the block's exact bytes, no alignment
    const intptr_t bfd = fr->file()->FileDescriptor();
    if (bfd < 0 || !g_uring.Init()) return;
    g_uring.Reap(false);
    const size_t blen = size_t(t->loc.size + kBlockTrailerSize);
    int bidx = -1;
    for (int pass = 0; pass < 2 && bidx < 0; ++pass) {
      for (int i = 0; i < kUringSlots; ++i) {
        if (!g_uring.slots[i].busy) {
          bidx = i;
          break;
        }
      }
      if (bidx < 0) g_uring.Reap(true);
    }
    if (bidx < 0) return;
    UringSlot& u = g_uring.slots[bidx];
    if (u.cap < blen) {
      free(u.buf);
      u.buf = static_cast<char*>(malloc(blen));
      u.cap = u.buf ? blen : 0;
      if (u.buf == nullptr) return;
    }
    if (!g_uring.Submit(bidx, int(bfd), u.buf, blen, t->loc.offset)) {
      u.busy = true;        // the entry may still complete: free the slot then
      u.done = false;
      u.abandoned = true;
      return;
    }
    u.busy = true;
    u.done = false;
    u.abandoned = false;
    t->aio_slot = kUringBase + bidx;
    t->t_start = ValueTreeNowNanos();
    t->w_reads = 1;
    t->w_bytes = blen;
    t->state.store(1, std::memory_order_relaxed);
    g_value_tree_diag.spec_submitted++;
    return;
  }
  const intptr_t fd = fr->file()->FileDescriptor();
  const size_t align = std::max<size_t>(512, fr->file()->GetRequiredBufferAlignment());
  if (fd < 0) return;
  const uint64_t off = t->loc.offset / align * align;
  const uint64_t end = t->loc.offset + t->loc.size + kBlockTrailerSize;
  const size_t len = size_t((end - off + align - 1) / align * align);
  int idx = -1;
  for (int pass = 0; pass < 2 && idx < 0; ++pass) {
    for (int i = 0; i < kAioSlots; ++i) {
      if (!g_aio.slots[i].busy) {
        idx = i;
        break;
      }
    }
    if (idx < 0) g_aio.Reap(true);
  }
  if (idx < 0) return;
  AioSlot& a = g_aio.slots[idx];
  if (a.cap < len) {
    free(a.buf);
    a.buf = nullptr;
    a.cap = 0;
    void* p = nullptr;
    if (posix_memalign(&p, align, len) != 0) return;
    a.buf = static_cast<char*>(p);
    a.cap = len;
  }
  io_prep_pread(&a.cb, int(fd), a.buf, len, static_cast<long long>(off));
  a.cb.data = &a;
  iocb* cbs[1] = {&a.cb};
  if (io_submit(g_aio.ctx, 1, cbs) != 1) return;
  a.busy = true;
  a.done = false;
  a.abandoned = false;
  a.skip = size_t(t->loc.offset - off);
  t->aio_slot = idx;
  t->t_start = ValueTreeNowNanos();
  t->w_reads = 1;
  t->w_bytes = len;
  t->state.store(1, std::memory_order_relaxed);
  g_value_tree_diag.spec_submitted++;
}
// Looks the key up in the block a dual-path read returned (res bytes read into
// buf, the block starting at buf + skip).
void SpecCheckBlock(ValueTreeSpecTask* t, const char* buf, size_t skip, long res) {
  t->found = false;
  if (res >= long(skip + t->loc.size + kBlockTrailerSize)) {
    LookupKey lkey(Slice(t->user_key), t->snapshot);
    bool found = false;
    int why = 0;
    SequenceNumber seq = 0;
    Status st = static_cast<BlockBasedTable*>(t->loc.table)
                    ->SpecGetFromBlock(buf + skip, t->loc.size, lkey.internal_key(), &found, &seq, &t->value, &why);
    if (st.ok() && found) {
      t->found = true;
      t->seq = seq;
      g_aio_found++;
    } else if (!st.ok()) {
      g_aio_bad_block++;
    } else {
      (why == 1 ? g_aio_past_block : why == 2 ? g_aio_other_key : g_aio_other_type)++;
    }
  } else {
    g_aio_short++;
  }
}
// Buffered I/O: waits for the task's io_uring read.
uint64_t SpecUringWait(ValueTreeSpecTask* t) {
  UringSlot& a = g_uring.slots[t->aio_slot - kUringBase];
  const uint64_t t0 = ValueTreeNowNanos();
  g_uring.Reap(false);
  t->done_before_wait = a.done;
  while (!a.done) g_uring.Reap(true);
  const uint64_t w = a.t_done > t0 ? ValueTreeNowNanos() - t0 : 0;
  t->t_done = a.t_done;
  SpecCheckBlock(t, a.buf, 0, a.res);
  a.busy = false;
  a.done = false;
  t->aio_slot = -1;
  t->state.store(2, std::memory_order_release);
  g_value_tree_diag.spec_wait_ns += w;
  return w;
}
// Waits for the task's read and looks the key up in the block.
uint64_t SpecAioWait(ValueTreeSpecTask* t) {
  if (t->aio_slot >= kUringBase) return SpecUringWait(t);
  AioSlot& a = g_aio.slots[t->aio_slot];
  const uint64_t t0 = ValueTreeNowNanos();
  g_aio.Reap(false);
  t->done_before_wait = a.done;
  while (!a.done) g_aio.Reap(true);
  const uint64_t w = a.t_done > t0 ? ValueTreeNowNanos() - t0 : 0;
  t->t_done = a.t_done;
  SpecCheckBlock(t, a.buf, a.skip, a.res);
  a.busy = false;
  a.done = false;
  t->aio_slot = -1;
  t->state.store(2, std::memory_order_release);
  g_value_tree_diag.spec_wait_ns += w;
  return w;
}
}  // namespace
long ValueTreeBufferedProbe(int fd, char* buf, size_t len, uint64_t offset) {
  if (fd < 0) return -1;
  iovec iov{buf, len};
  const ssize_t r = preadv2(fd, &iov, 1, off_t(offset), RWF_NOWAIT);
  return r < 0 ? -1 : long(r);
}
// The key-tree search's read that fires the dual-path lookup: submitted first,
// so the locate (memory) and the value read's submission overlap it.
long ValueTreeAioReadWhileFiring(int fd, char* buf, size_t len, uint64_t offset) {
  if (fd < 0 || !g_aio.Init()) {
    ValueTreeSpecFire();
    return -1;
  }
  g_aio.Reap(false);
  int idx = -1;
  for (int i = 0; i < kAioSlots; ++i) {
    if (!g_aio.slots[i].busy) {
      idx = i;
      break;
    }
  }
  if (idx < 0) {
    ValueTreeSpecFire();
    return -1;
  }
  AioSlot& a = g_aio.slots[idx];
  io_prep_pread(&a.cb, fd, buf, len, static_cast<long long>(offset));
  a.cb.data = &a;
  iocb* cbs[1] = {&a.cb};
  if (io_submit(g_aio.ctx, 1, cbs) != 1) {
    ValueTreeSpecFire();
    return -1;
  }
  a.busy = true;
  a.done = false;
  a.abandoned = false;
  ValueTreeSpecFire();  // locate + submit the value read (another slot)
  while (!a.done) g_aio.Reap(true);
  const long res = a.res;
  a.busy = false;
  a.done = false;
  return res;
}
namespace {
std::atomic<bool> g_kt_plain_size{false};
}  // namespace
void SetKeyTreePlainSize(bool on) { g_kt_plain_size = on; }
bool KeyTreePlainSize() { return g_kt_plain_size.load(std::memory_order_relaxed); }

namespace {
KeyTreeShape g_kt_shape;   // set before the DB opens, read-only afterwards
bool g_kt_shape_set = false;
}  // namespace
KeyTreeDiag g_key_tree_diag;
void SetKeyTreeShape(const std::vector<int>& runs, const std::vector<uint64_t>& caps) {
  g_kt_shape = KeyTreeShape();
  g_kt_shape_set = !runs.empty() && runs.size() == caps.size();
  if (!g_kt_shape_set) return;
  g_kt_shape.runs = runs;
  g_kt_shape.caps = caps;
  g_kt_shape.logical.push_back(0);
  int p = 1;
  for (size_t j = 0; j < runs.size(); ++j) {
    g_kt_shape.runs[j] = std::max(1, runs[j]);
    g_kt_shape.first.push_back(p);
    for (int k = 0; k < g_kt_shape.runs[j]; ++k, ++p) g_kt_shape.logical.push_back(int(j) + 1);
  }
  g_kt_shape.num_levels = p;
}
const KeyTreeShape* GetKeyTreeShape() { return g_kt_shape_set ? &g_kt_shape : nullptr; }

uint64_t KeyTreeSlotBytes(const VersionStorageInfo& vstorage, int p) {
  uint64_t b = 0;
  for (auto* f : vstorage.LevelFiles(p)) b += f->compensated_file_size;
  return b;
}

int KeyTreeInflowSlot(const VersionStorageInfo& vstorage, int j) {
  const KeyTreeShape& s = g_kt_shape;
  int top = -1;
  for (int p = s.first[j - 1]; p <= s.Bottom(j); ++p) {
    if (!vstorage.LevelFiles(p).empty()) {
      top = p;
      break;
    }
  }
  if (top < 0) return s.Bottom(j);  // an empty level: its first run goes to the bottom slot
  if (top == s.first[j - 1] || KeyTreeSlotBytes(vstorage, top) < s.Seal(j)) return top;
  return top - 1;                   // the newest run is sealed and a slot above it is free: a new run
}

int KeyTreeShiftSlot(const VersionStorageInfo& vstorage, int j) {
  const KeyTreeShape& s = g_kt_shape;
  for (int p = s.Bottom(j) - 1; p >= s.first[j - 1]; --p) {
    if (!vstorage.LevelFiles(p).empty() && vstorage.LevelFiles(p + 1).empty()) return p;
  }
  return -1;
}

int KeyTreeRuns(const VersionStorageInfo& vstorage, int j) {
  const KeyTreeShape& s = g_kt_shape;
  int r = 0;
  for (int p = s.first[j - 1]; p <= s.Bottom(j); ++p) r += !vstorage.LevelFiles(p).empty();
  return r;
}

std::string DescribeKeyTree(const VersionStorageInfo& vstorage) {
  if (!g_kt_shape_set) return "";
  const KeyTreeShape& s = g_kt_shape;
  std::string out;
  char b[256];
  snprintf(b, sizeof b, "kt level 0: files=%zu bytes=%" PRIu64 "\n", vstorage.LevelFiles(0).size(),
           KeyTreeSlotBytes(vstorage, 0));
  out += b;
  for (int j = 1; j <= s.K(); ++j) {
    uint64_t total = 0;
    std::string slots;
    for (int p = s.first[j - 1]; p <= s.Bottom(j); ++p) {
      const uint64_t x = KeyTreeSlotBytes(vstorage, p);
      total += x;
      snprintf(b, sizeof b, "%s%.1f", slots.empty() ? "" : " ", double(x) / 1048576.0);
      slots += vstorage.LevelFiles(p).empty() ? std::string(slots.empty() ? "-" : " -") : std::string(b);
    }
    snprintf(b, sizeof b, "kt level %d: runs=%d/%d bytes=%.1f/%.1f MB [slots MB, newest first: %s]\n", j,
             KeyTreeRuns(vstorage, j), s.runs[j - 1], double(total) / 1048576.0, double(s.caps[j - 1]) / 1048576.0,
             slots.c_str());
    out += b;
  }
  return out;
}

std::string DescribeKeyTreeDiag() {
  auto& d = g_key_tree_diag;
  char b[640];
  snprintf(b, sizeof b,
           "key-tree shape compactions: L0 into newest run %" PRIu64 ", L0 as new run %" PRIu64
           ", drain into newest run %" PRIu64 ", drain as new run %" PRIu64 ", shifts %" PRIu64 " (%" PRIu64
           " files), intra-L0 %" PRIu64 ", marked files rewritten in place %" PRIu64
           ", picks blocked by a pending shift %" PRIu64 ", L0 past empty levels %" PRIu64 " (%" PRIu64
           " levels skipped)\n",
           d.l0_merge.load(), d.l0_new_run.load(), d.drain_merge.load(), d.drain_new_run.load(), d.shifts.load(),
           d.shift_files.load(), d.intra_l0.load(), d.in_place.load(), d.blocked_by_shift.load(), d.l0_skips.load(),
           d.l0_skipped_levels.load());
  return b;
}
void SetValueTreeSpecAio(bool on) { g_spec_aio = on; }
bool ValueTreeSpecAio() { return g_spec_aio.load(std::memory_order_relaxed); }
bool ValueTreeValueFilters() { return ValueTreeSpecAio(); }
void ValueTreeSpecFire() {
  ValueTreeSpecTask* t = g_vt_spec_pending;
  g_vt_spec_pending = nullptr;
  if (t != nullptr) {
    g_value_tree_diag.spec_fired++;
    SpecAioStart(t);
  }
}
thread_local bool g_vt_defer_value_fetch = false;
uint64_t ValueTreeSpecCancel(ValueTreeSpecTask* task) {
  if (task->aio_slot >= kUringBase) {
    // Abandon the buffered read: its slot is freed when the completion is reaped.
    UringSlot& u = g_uring.slots[task->aio_slot - kUringBase];
    if (u.done) {
      u.busy = false;
      u.done = false;
    } else {
      u.abandoned = true;
    }
    task->aio_slot = -1;
    task->t_done = ValueTreeNowNanos();
    task->state.store(2, std::memory_order_release);
    return 0;
  }
  if (task->aio_slot >= 0) {
    // Abandon the read: its slot is freed when the completion is reaped.
    AioSlot& a = g_aio.slots[task->aio_slot];
    if (a.done) {
      a.busy = false;
      a.done = false;
    } else {
      a.abandoned = true;
    }
    task->aio_slot = -1;
    task->t_done = ValueTreeNowNanos();
    task->state.store(2, std::memory_order_release);
    return 0;
  }
  return 0;
}
uint64_t ValueTreeSpecWait(ValueTreeSpecTask* task) {
  if (task->aio_slot >= 0) return SpecAioWait(task);
  return 0;
}

// Point-lookup statistics (value_tree.h, ValueTreeSpecStats).
namespace {
std::atomic<bool> g_spec_stats_on{false}, g_spec_stats_active{false};
constexpr int kStatBuckets = 768;
// Latency buckets in 0.1 us units: exact below 6.4 us, then 32 per power of 2
// (<= 3.2 % wide).
inline int StatBucket(uint64_t ns) {
  const uint64_t v = ns / 100;
  if (v < 64) return int(v);
  const int msb = 63 - __builtin_clzll(v);
  const int b = 64 + (msb - 6) * 32 + int((v >> (msb - 5)) & 31);
  return std::min(b, kStatBuckets - 1);
}
inline double StatBucketUs(int b) {  // lower bound
  if (b < 64) return b / 10.0;
  const int msb = 6 + (b - 64) / 32, sub = (b - 64) % 32;
  return double(uint64_t(32 + sub) << (msb - 5)) / 10.0;
}
struct PathStats {
  std::atomic<uint64_t> n{0}, total_ns{0}, keytree_ns{0}, kt_reads{0}, kt_read_ns{0},
      fetch_ns{0}, fetch_reads{0}, fetch_read_ns{0}, wait_ns{0}, wait_n{0};
  std::atomic<uint64_t> hist[kStatBuckets];
  PathStats() { for (auto& h : hist) h = 0; }
};
// Dual-path reads by outcome: used, fallback (separated, not usable),
// unneeded (the key tree found no separated value).
enum { kOutUsed = 0, kOutFallback, kOutUnneeded, kOuts };
struct TaskStats {
  std::atomic<uint64_t> n{0}, dispatch_ns{0}, worker_ns{0}, kt_left_ns{0},
      worker_first{0}, found{0}, w_reads{0}, w_bytes{0}, w_read_ns{0},
      tasks_with_read{0}, runs_probed{0}, hidden_ns{0};
};
PathStats g_path_stats[kVtgPaths];
TaskStats g_task_stats[kOuts];
std::atomic<uint64_t> g_stats_t0{0}, g_stats_t1{0};
const char* const kPathNames[kVtgPaths] = {"memtable", "inline,kt-cached", "inline,kt-ssd",
                                           "sep,kt-cached", "sep,kt-ssd,no-spec",
                                           "sep,kt-ssd,spec-used", "sep,kt-ssd,spec-fallback"};
const char* const kOutNames[kOuts] = {"used", "fallback", "unneeded"};
void ResetStats() {
  for (auto& p : g_path_stats) {
    p.n = 0; p.total_ns = 0; p.keytree_ns = 0; p.kt_reads = 0; p.kt_read_ns = 0;
    p.fetch_ns = 0; p.fetch_reads = 0; p.fetch_read_ns = 0; p.wait_ns = 0; p.wait_n = 0;
    for (auto& h : p.hist) h = 0;
  }
  for (auto& t : g_task_stats) {
    t.n = 0; t.dispatch_ns = 0; t.worker_ns = 0; t.kt_left_ns = 0; t.worker_first = 0;
    t.found = 0; t.w_reads = 0; t.w_bytes = 0; t.w_read_ns = 0; t.tasks_with_read = 0;
    t.runs_probed = 0; t.hidden_ns = 0;
  }
}
}  // namespace
void SetValueTreeSpecStats(bool on) {
  g_spec_stats_on = on;
  g_rafr_time_all = on;
}
bool ValueTreeSpecStats() {
  return g_spec_stats_active.load(std::memory_order_relaxed);
}
void ValueTreeSpecStatsStart() {
  if (!g_spec_stats_on.load()) return;
  ResetStats();
  g_stats_t0 = ValueTreeNowNanos();
  g_spec_stats_active = true;
}
void ValueTreeSpecStatsStop() {
  if (!g_spec_stats_active.load()) return;
  g_spec_stats_active = false;
  g_stats_t1 = ValueTreeNowNanos();
}
void ValueTreeSpecRecordGet(const ValueTreeGetSample& g) {
  auto& p = g_path_stats[g.path];
  p.n++;
  p.total_ns += g.total_ns; p.keytree_ns += g.keytree_ns;
  p.kt_reads += g.kt_reads; p.kt_read_ns += g.kt_read_ns;
  p.fetch_ns += g.fetch_ns; p.fetch_reads += g.fetch_reads; p.fetch_read_ns += g.fetch_read_ns;
  p.wait_ns += g.wait_ns; p.wait_n += g.wait_ns > 0;
  p.hist[StatBucket(g.total_ns)]++;
  const ValueTreeSpecTask* t = g.task;
  if (t == nullptr || t->t_fire == 0 || t->t_done == 0) return;
  const int o = g.path == kVtgSep1Used ? kOutUsed : g.path == kVtgSep1Fallback ? kOutFallback : kOutUnneeded;
  auto& s = g_task_stats[o];
  s.n++;
  s.dispatch_ns += t->t_start - t->t_fire;
  s.worker_ns += t->t_done - t->t_start;
  const uint64_t kt_left = g.t_keytree_done > t->t_fire ? g.t_keytree_done - t->t_fire : 0;
  s.kt_left_ns += kt_left;
  s.worker_first += t->done_before_wait || t->t_done <= g.t_keytree_done;
  // Value-read time taken off the critical path: the read's time that
  // overlapped the key-tree search (used reads only).
  if (o == kOutUsed) s.hidden_ns += std::min(t->t_done - t->t_fire, kt_left);
  s.found += t->found;
  s.w_reads += t->w_reads; s.w_bytes += t->w_bytes; s.w_read_ns += t->w_read_ns;
  s.tasks_with_read += t->w_reads > 0;
  s.runs_probed += uint64_t(t->runs_probed);
}
std::string DescribeValueTreeSpecStats() {
  if (!g_spec_stats_on.load()) return "";
  std::string out;
  char buf[640];
  const double secs = (g_stats_t1.load() > g_stats_t0.load() ? g_stats_t1.load() - g_stats_t0.load() : 0) / 1e9;
  uint64_t gets = 0;
  for (auto& p : g_path_stats) gets += p.n.load();
  snprintf(buf, sizeof buf, "SPEC_STATS window_s=%.1f gets=%" PRIu64 " speculate=%d\n", secs, gets,
           int(ValueTreeSpecAio()));
  out += buf;
  out += "SPEC_PATH path,count,share,mean_us,p50_us,p90_us,p99_us,p999_us,keytree_us,kt_ssd_reads_per_get,"
         "kt_us_per_ssd_read,fetch_us,fetch_ssd_reads_per_get,fetch_us_per_ssd_read,wait_us,waits\n";
  for (int i = 0; i < kVtgPaths; ++i) {
    auto& p = g_path_stats[i];
    const uint64_t n = p.n.load();
    if (n == 0) continue;
    double pct[4] = {0, 0, 0, 0};
    const double q[4] = {0.5, 0.9, 0.99, 0.999};
    uint64_t acc = 0;
    int qi = 0;
    for (int b = 0; b < kStatBuckets && qi < 4; ++b) {
      acc += p.hist[b].load();
      while (qi < 4 && acc >= uint64_t(q[qi] * n + 0.5) && acc > 0) pct[qi++] = StatBucketUs(b);
    }
    const double dn = double(n);
    snprintf(buf, sizeof buf,
             "SPEC_PATH %s,%" PRIu64 ",%.4f,%.2f,%.1f,%.1f,%.1f,%.1f,%.2f,%.3f,%.1f,%.2f,%.3f,%.1f,%.2f,%" PRIu64 "\n",
             kPathNames[i], n, gets ? dn / gets : 0.0, p.total_ns.load() / dn / 1e3, pct[0], pct[1], pct[2], pct[3],
             p.keytree_ns.load() / dn / 1e3, p.kt_reads.load() / dn,
             p.kt_reads.load() ? p.kt_read_ns.load() / double(p.kt_reads.load()) / 1e3 : 0.0,
             p.fetch_ns.load() / dn / 1e3, p.fetch_reads.load() / dn,
             p.fetch_reads.load() ? p.fetch_read_ns.load() / double(p.fetch_reads.load()) / 1e3 : 0.0,
             p.wait_ns.load() / dn / 1e3, p.wait_n.load());
    out += buf;
  }
  // dispatch_us: locate and submit; worker_us: the value read.
  out += "SPEC_TASK outcome,count,dispatch_us,worker_us,keytree_left_us,worker_first,found,"
         "tasks_with_ssd_read,ssd_reads_per_task,kb_per_task,us_per_ssd_read,runs_probed_per_task,hidden_us_per_task\n";
  for (int o = 0; o < kOuts; ++o) {
    auto& t = g_task_stats[o];
    const uint64_t n = t.n.load();
    if (n == 0) continue;
    const double dn = double(n);
    snprintf(buf, sizeof buf,
             "SPEC_TASK %s,%" PRIu64 ",%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%.3f,%.2f,%.1f,%.2f,%.2f\n",
             kOutNames[o], n, t.dispatch_ns.load() / dn / 1e3, t.worker_ns.load() / dn / 1e3,
             t.kt_left_ns.load() / dn / 1e3, t.worker_first.load() / dn, t.found.load() / dn,
             t.tasks_with_read.load() / dn, t.w_reads.load() / dn, t.w_bytes.load() / dn / 1024.0,
             t.w_reads.load() ? t.w_read_ns.load() / double(t.w_reads.load()) / 1e3 : 0.0,
             t.runs_probed.load() / dn, t.hidden_ns.load() / dn / 1e3);
    out += buf;
  }
  return out;
}

namespace {
// n_i with defaults: missing entries count as 1 (leveled). There is no
// value-tree level 0 in the shape: a flush writes one staging file (level 0)
// that is compacted into level 1 at once (limit 1), or relabelled to level 1
// when it starts a new level-1 run (a trivial move, no rewrite);
// value_tree_run_numbers holds n_1, ..., n_L.
int RunLimit(const MutableCFOptions& mopts, size_t level) {
  if (level == 0) return 1;
  const auto& rn = mopts.value_tree_run_numbers;
  int n = level - 1 < rn.size() ? rn[level - 1] : 1;
  return std::max(1, n);
}
// C_i / n_i: the size at which a level-i run (i >= 1) is sealed.
uint64_t SealBytes(const MutableCFOptions& mopts, size_t level) {
  const auto& caps = mopts.value_tree_level_capacities;
  if (level == 0 || caps.empty()) return 0;
  uint64_t cap = level - 1 < caps.size() ? caps[level - 1] : caps.back();
  return std::max<uint64_t>(1, cap / uint64_t(RunLimit(mopts, level)));
}
}  // namespace

void CollectValueTree(const VersionStorageInfo& vstorage,
                      const MutableCFOptions& mopts, ValueTreeState* state) {
  const size_t L = mopts.value_tree_level_capacities.size();
  state->levels.assign(L + 1, {});
  state->level_busy.assign(L + 1, false);
  state->any_busy = false;
  state->icmp = const_cast<VersionStorageInfo&>(vstorage).InternalComparator();
  const auto& hidden = vstorage.LevelFiles(-1);
  const auto& dependence_map = vstorage.dependence_map();
  // Value SSTs linked by a map SST at level -1 are members of that map's run,
  // if the link still names the file itself: a link to a file that a partial
  // compaction consumed resolves to another run's root and only forwards.
  auto owned = [&](uint64_t file_number) -> FileMetaData* {
    auto find = dependence_map.find(file_number);
    if (find == dependence_map.end()) return nullptr;
    FileMetaData* g = find->second;
    if (g->fd.GetNumber() != file_number || g->prop.is_map_sst()) return nullptr;
    return g;
  };
  std::unordered_set<uint64_t> linked;
  for (auto* f : hidden) {
    if (f->prop.is_map_sst()) {
      for (auto& d : f->prop.dependence) {
        if (owned(d.file_number) != nullptr) linked.insert(d.file_number);
      }
    }
  }
  for (auto* f : hidden) {
    if (linked.count(f->fd.GetNumber())) continue;
    ValueTreeRun run;
    run.root = f;
    run.busy = f->being_compacted;
    if (f->prop.is_map_sst()) {
      for (auto& d : f->prop.dependence) {
        FileMetaData* g = owned(d.file_number);
        if (g == nullptr) continue;
        run.bytes += g->fd.GetFileSize();
        run.entries += g->prop.num_entries;
        run.busy |= g->being_compacted;
        run.files.push_back(g);
      }
      // A root that owns nothing forwards lookups only; it is not a run.
      if (run.files.empty()) continue;
      const InternalKeyComparator* icmp =
          const_cast<VersionStorageInfo&>(vstorage).InternalComparator();
      std::sort(run.files.begin(), run.files.end(),
                [icmp](const FileMetaData* a, const FileMetaData* b) {
                  return icmp->Compare(a->smallest, b->smallest) < 0;
                });
    } else {
      run.bytes = f->fd.GetFileSize();
      run.entries = f->prop.num_entries;
      run.files.push_back(f);
    }
    size_t level = std::min<size_t>(f->prop.value_level, L);
    state->levels[level].push_back(run);
    state->any_busy |= run.busy;
    if (run.busy) state->level_busy[level] = true;
  }
  for (auto& runs : state->levels) {
    std::sort(runs.begin(), runs.end(),
              [](const ValueTreeRun& a, const ValueTreeRun& b) {
                return a.root->fd.GetNumber() < b.root->fd.GetNumber();
              });
  }
}

namespace {
// The shape rules. `levels` holds the runs by level, oldest first.
bool PickRuns(const std::vector<std::vector<const ValueTreeRun*>>& levels,
              const MutableCFOptions& mopts, const InternalKeyComparator* icmp,
              ValueTreePick* pick) {
  const size_t L = mopts.value_tree_level_capacities.size();
  if (L == 0 || levels.size() != L + 1) return false;
  std::vector<bool> level_busy(L + 1, false);
  for (size_t i = 0; i <= L; ++i) {
    for (auto* r : levels[i]) level_busy[i] = level_busy[i] || r->busy;
  }
  // Busy state is per run: a run that is an input of a running value-tree
  // compaction is ignored here. Idle runs of the same level can still trigger
  // a compaction, and a compaction into a level whose open run is busy starts
  // a new run there instead of waiting.
  auto idle = [&](size_t i) {
    std::vector<const ValueTreeRun*> out;
    for (auto* r : levels[i]) {
      if (!r->busy) out.push_back(r);
    }
    return out;
  };
  // The open run of level i (1 <= i <= L) for `incoming` bytes: its newest
  // run, if idle, below the seal size C_i / n_i, and the run with the incoming
  // data is closer to C_i / n_i than the run without it. Otherwise the incoming
  // data starts a new run.
  auto open_run_of = [&](size_t i, uint64_t incoming) -> const ValueTreeRun* {
    const auto& runs = levels[i];
    if (runs.empty()) return nullptr;
    const auto* newest = runs.back();
    const uint64_t seal = SealBytes(mopts, i);
    if (newest->busy || newest->bytes >= seal) return nullptr;
    const uint64_t merged = newest->bytes + incoming;
    const bool fits = merged <= seal || merged - seal < seal - newest->bytes;
    return fits ? newest : nullptr;
  };
  auto open_run = [&](size_t i, uint64_t incoming) -> FileMetaData* {
    const ValueTreeRun* r = open_run_of(i, incoming);
    return r ? r->root : nullptr;
  };
  // A run is sealed once it reaches C_i / n_i or a newer run exists in its
  // level (the newer run was started because this one could not take more).
  auto sealed_idle = [&](size_t i) {
    const auto& runs = levels[i];
    size_t k = 0;
    for (size_t j = 0; j < runs.size(); ++j) {
      if (runs[j]->busy) continue;
      k += runs[j]->bytes >= SealBytes(mopts, i) || j + 1 < runs.size();
    }
    return k;
  };
  // Partial compaction, RocksDB's some-to-some compaction: the whole source
  // runs `src` (level `source`) go into the open run of level `output` in one
  // compaction, at file granularity. All their value SSTs and the target run's
  // value SSTs are grouped by transitively overlapping key ranges; a group of
  // two or more files is merged and rewritten, a file that overlaps nothing is
  // kept as it is (a source file moves into the output run, a target file
  // stays). The source runs' roots and the target run's root are consumed and
  // inherited by the new root, so pointers resolve in one step. Without an
  // open run a single source run is relabelled into `output` (no rewrite);
  // several source runs form a new run the same way (overlapping files merged,
  // the rest moved).
  // `rewrite_all`: every value SST of the source runs and the target run is
  // rewritten and inherited, none kept: a whole-run compaction done at file
  // level. A run map can link files a partial compaction kept (pointers to
  // their values name the file itself, not the root) and links that only
  // forward to another run, so a whole-run compaction through the run's map
  // would read other runs' values and leave the kept files' pointers on the
  // old copies.
  auto make_partial = [&](const std::vector<const ValueTreeRun*>& src,
                          int source, int output, double score,
                          ValueTreePick* out, bool rewrite_all) -> bool {
    if (src.empty() || icmp == nullptr) return false;
    const auto* ucmp = icmp->user_comparator();
    uint64_t incoming = 0;
    for (auto* r : src) incoming += r->bytes;
    const ValueTreeRun* target = open_run_of(size_t(output), incoming);
    ValueTreePick d;
    d.source_level = source;
    d.output_level = output;
    d.score = score;
    if (target == nullptr && src.size() == 1) {
      d.inputs.push_back(src.front()->root);
      d.move = true;
      *out = std::move(d);
      return true;
    }
    struct F {
      FileMetaData* f;
      bool from_target;
    };
    std::vector<F> all;
    for (auto* r : src) {
      for (auto* f : r->files) all.push_back(F{f, false});
    }
    if (target != nullptr) {
      for (auto* g : target->files) all.push_back(F{g, true});
    }
    auto ukey = [](const InternalKey& k) { return ExtractUserKey(k.Encode()); };
    std::sort(all.begin(), all.end(), [&](const F& a, const F& b) {
      return ucmp->Compare(ukey(a.f->smallest), ukey(b.f->smallest)) < 0;
    });
    // Sweep: a group grows while the next file starts at or before the
    // group's largest user key (a user key is never split across files).
    size_t g0 = 0;
    Slice group_max;
    bool rewrites = false;
    auto flush_group = [&](size_t g1) {
      if (g1 - g0 >= 2 || rewrite_all) {
        rewrites = true;
        for (size_t k = g0; k < g1; ++k) d.inputs.push_back(all[k].f);
      } else if (g1 - g0 == 1) {
        d.untouched.push_back(all[g0].f);
      }
    };
    for (size_t k = 0; k < all.size(); ++k) {
      if (k > g0 && ucmp->Compare(ukey(all[k].f->smallest), group_max) > 0) {
        flush_group(k);
        g0 = k;
      }
      if (k == g0 || ucmp->Compare(ukey(all[k].f->largest), group_max) > 0) {
        group_max = ukey(all[k].f->largest);
      }
    }
    flush_group(all.size());
    // Map roots are consumed (the new root inherits them). Kept files are
    // inputs too, so that they are locked, but the compaction neither reads,
    // deletes nor inherits them: they stay current and the new root links
    // them (a kept single-file root included).
    bool consumes_root = false;
    for (auto* r : src) {
      if (r->root->prop.is_map_sst()) {
        d.inputs.push_back(r->root);
        consumes_root = true;
      }
    }
    if (target != nullptr && target->root->prop.is_map_sst()) {
      d.inputs.push_back(target->root);
      consumes_root = true;
    }
    // A new root that rewrites no file and consumes no map root inherits
    // nothing, so no key-tree pointer reaches it and VersionBuilder drops it as
    // unreferenced; the kept files would then stay runs of their old level and
    // the same no-op compaction would be picked forever (e.g. several
    // key-disjoint flush runs into an empty level 1). The caller then rewrites
    // all (rewrite_all).
    if (!rewrites && !consumes_root) return false;
    for (auto* f : d.untouched) {
      if (f->prop.is_map_sst()) return false;
      d.inputs.push_back(f);
    }
    d.partial = true;
    d.target_root = target != nullptr ? target->root : nullptr;
    *out = std::move(d);
    return true;
  };
  // After a bulk load (value_tree_drain_all): every idle run above the last
  // level goes into the last level in one value-tree compaction.
  if (mopts.value_tree_drain_all) {
    for (size_t i = 0; i <= L; ++i) {
      if (level_busy[i]) return false;
    }
    // The drain as one partial compaction: every run above the last level into
    // the last level's open run.
    std::vector<const ValueTreeRun*> src;
    int lowest = -1;
    for (size_t i = 0; i < L; ++i) {
      for (auto* r : idle(i)) {
        src.push_back(r);
        if (lowest < 0) lowest = int(i);
      }
    }
    if (src.empty()) return false;
    {
      ValueTreePick d;
      if (make_partial(src, lowest, int(L), 1, &d, false)) {
        *pick = std::move(d);
        return true;
      }
      // A drain a partial compaction cannot express is done as a whole-run
      // drain at file level (rewrite_all); no compaction here would leave
      // writes stopped once value-tree level 0 filled.
      g_value_tree_diag.partial_fallback++;
      if (make_partial(src, lowest, int(L), 1, &d, true)) {
        *pick = std::move(d);
        return true;
      }
    }
    ValueTreePick d;
    d.source_level = 0;
    d.output_level = int(L);
    d.score = 1;
    uint64_t incoming = 0;
    for (size_t i = 0; i < L; ++i) {
      for (auto* r : idle(i)) {
        d.inputs.push_back(r->root);
        incoming += r->bytes;
      }
    }
    if (!d.inputs.empty()) {
      bool into_open = false;
      if (auto* open = open_run(L, incoming)) {
        d.inputs.push_back(open);
        into_open = true;
      }
      d.move = !into_open && d.inputs.size() == 1;
      *pick = std::move(d);
      return true;
    }
    return false;
  }
  ValueTreePick best;
  auto consider = [&](int source, int output, double score) {
    if (score < 1.0) return;
    // One compaction per source level at a time.
    if (level_busy[size_t(source)]) return;
    // Never compact into a full intermediate level: it holds its limit of idle
    // sealed runs and must be compacted into the next level first.
    if (output != source && size_t(output) < L &&
        sealed_idle(size_t(output)) >= size_t(RunLimit(mopts, size_t(output)))) {
      return;
    }
    if (score > best.score ||
        (score == best.score && source > best.source_level)) {
      best.source_level = source;
      best.output_level = output;
      best.score = score;
    }
  };
  consider(0, 1, double(idle(0).size()) / RunLimit(mopts, 0));
  for (size_t i = 1; i < L; ++i) {
    consider(int(i), int(i + 1), double(sealed_idle(i)) / RunLimit(mopts, i));
  }
  // The last level is never a source: it is sized to hold all data after the
  // workload (C_L = n_L runs of C_L / n_L), so it never fills.
  if (best.source_level < 0) return false;
  if (best.output_level != best.source_level) {
    ValueTreePick d;
    if (make_partial(idle(size_t(best.source_level)), best.source_level,
                     best.output_level, best.score, &d, false)) {
      *pick = std::move(d);
      return true;
    }
    // Not expressible as a partial compaction: a whole-run compaction at file
    // level (rewrite_all) instead of no compaction, which would stall writes.
    g_value_tree_diag.partial_fallback++;
    if (make_partial(idle(size_t(best.source_level)), best.source_level,
                     best.output_level, best.score, &d, true)) {
      *pick = std::move(d);
      return true;
    }
  }
  uint64_t incoming = 0;
  for (auto* r : idle(size_t(best.source_level))) {
    best.inputs.push_back(r->root);
    incoming += r->bytes;
  }
  bool into_open = false;
  if (best.output_level != best.source_level) {
    if (auto* open = open_run(size_t(best.output_level), incoming)) {
      best.inputs.push_back(open);
      into_open = true;
    }
  }
  if (best.inputs.empty()) return false;
  // One run starting a new run of the output level: relabelled, not rewritten.
  best.move = !into_open && best.inputs.size() == 1 &&
              best.output_level != best.source_level;
  *pick = std::move(best);
  return true;
}
}  // namespace

bool PickValueTree(const ValueTreeState& state, const MutableCFOptions& mopts,
                   ValueTreePick* pick) {
  const size_t L = mopts.value_tree_level_capacities.size();
  if (L == 0) return false;
  std::vector<std::vector<const ValueTreeRun*>> levels(L + 1);
  for (size_t i = 0; i < state.levels.size(); ++i) {
    for (auto& r : state.levels[i]) levels[std::min(i, L)].push_back(&r);
  }
  ValueTreePick cand;
  if (!PickRuns(levels, mopts, state.icmp, &cand)) return false;
  *pick = std::move(cand);
  return true;
}

int ValueTreeL0Runs(const ValueTreeState& state) {
  return state.levels.empty() ? 0 : int(state.levels[0].size());
}

std::string DescribeValueTree(const ValueTreeState& state,
                              const MutableCFOptions& mopts) {
  std::string out;
  char buf[256];
  {
    const auto& r = mopts.value_tree_run_numbers;
    const auto& c = mopts.value_tree_level_capacities;
    out += "shape: runs=";
    for (size_t i = 0; i < r.size(); ++i) out += (i ? "," : "") + std::to_string(r[i]);
    out += " caps_MB=";
    for (size_t i = 0; i < c.size(); ++i) out += (i ? "," : "") + std::to_string(c[i] >> 20);
    out += "\n";
  }
  const size_t L = mopts.value_tree_level_capacities.size();
  for (size_t i = 0; i < state.levels.size() && i <= L; ++i) {
    uint64_t bytes = 0;
    for (auto& r : state.levels[i]) bytes += r.bytes;
    snprintf(buf, sizeof buf,
             "level %zu: runs=%zu limit=%d seal=%" PRIu64 " bytes=%" PRIu64 " [",
             i, state.levels[i].size(), RunLimit(mopts, i), SealBytes(mopts, i),
             bytes);
    out += buf;
    size_t j = 0;
    for (auto& r : state.levels[i]) {
      snprintf(buf, sizeof buf, "%s#%" PRIu64 ":%" PRIu64 "%s%s", j++ ? " " : "",
               r.root->fd.GetNumber(), r.bytes,
               r.root->prop.is_map_sst() ? "m" : "", r.busy ? "*" : "");
      out += buf;
    }
    out += "]\n";
  }
  return out;
}

ValueTreeDiag g_value_tree_diag;
thread_local bool g_value_tree_in_get = false;

std::string DescribeValueTreeDiag() {
  auto& d = g_value_tree_diag;
  std::string out = "value-tree compactions (by source level; self = last-level self-merge):\n";
  char buf[512];
  for (int k = 0; k < 2 * ValueTreeDiag::kLevels; ++k) {
    uint64_t m = d.merges[k].load();
    if (m == 0) continue;
    snprintf(buf, sizeof buf,
             "  merge L%d%s: count=%" PRIu64 " in_bytes=%" PRIu64
             " in_entries=%" PRIu64 " kept_entries=%" PRIu64
             " kept_bytes=%" PRIu64 " out_bytes=%" PRIu64 " seconds=%.1f\n",
             k / 2, (k % 2) ? " self" : "", m, d.in_bytes[k].load(),
             d.in_entries[k].load(), d.kept_entries[k].load(),
             d.kept_bytes[k].load(), d.out_bytes[k].load(),
             d.micros[k].load() / 1e6);
    out += buf;
  }
  snprintf(buf, sizeof buf,
           "value scans: scans=%" PRIu64 " keys=%" PRIu64 " sep_values=%" PRIu64
           " runs_touched=%" PRIu64 " seeks=%" PRIu64 " steps=%" PRIu64
           " prefetch_bytes=%" PRIu64 " value_bytes=%" PRIu64 "\n",
           d.scans.load(), d.keys.load(), d.sep_values.load(),
           d.runs_touched.load(), d.seeks.load(), d.steps.load(),
           d.prefetch_bytes.load(), d.value_bytes.load());
  out += buf;
  out += "  runs per scan:";
  for (int i = 0; i <= 16; ++i) {
    snprintf(buf, sizeof buf, " %d:%" PRIu64, i, d.runs_hist[i].load());
    out += buf;
  }
  out += "\n  values by level:";
  for (int i = 0; i < ValueTreeDiag::kLevels; ++i) {
    snprintf(buf, sizeof buf, " L%d=%" PRIu64 "/%" PRIu64 "runs", i,
             d.level_values[i].load(), d.level_runs[i].load());
    out += buf;
  }
  snprintf(buf, sizeof buf,
           "\ntime breakdown (s): value-tree compaction read=%.2f lookup=%.2f write=%.2f total=%.2f"
           " | stock GC read=%.2f lookup=%.2f write=%.2f total=%.2f | ScanValues pass1(keys)=%.2f"
           " pass2(values)=%.2f",
           d.vtc_read_ns.load() / 1e9, d.vtc_lookup_ns.load() / 1e9,
           d.vtc_write_ns.load() / 1e9, d.vtc_total_ns.load() / 1e9,
           d.gc_read_ns.load() / 1e9, d.gc_lookup_ns.load() / 1e9,
           d.gc_write_ns.load() / 1e9, d.gc_total_ns.load() / 1e9,
           d.scan_pass1_ns.load() / 1e9, d.scan_pass2_ns.load() / 1e9);
  out += buf;
  snprintf(buf, sizeof buf,
           "\nvalue-tree moves (relabelled, not rewritten): count=%" PRIu64 " bytes=%" PRIu64,
           d.moves.load(), d.move_bytes.load());
  out += buf;
  snprintf(buf, sizeof buf,
           "\nget value fetch: count=%" PRIu64 " ns=%" PRIu64 " block_reads=%" PRIu64
           " block_read_ns=%" PRIu64 " find_table_ns=%" PRIu64 " cache_hits=%" PRIu64
           " ssd_reads=%" PRIu64 " ssd_ns=%" PRIu64,
           d.get_fetch_count.load(), d.get_fetch_ns.load(), d.get_fetch_block_reads.load(),
           d.get_fetch_block_read_ns.load(), d.get_fetch_find_table_ns.load(),
           d.get_fetch_cache_hits.load(), d.get_fetch_ssd_reads.load(), d.get_fetch_ssd_ns.load());
  out += buf;
  snprintf(buf, sizeof buf,
           "\nSCAN_IO ScanValues key_reads=%" PRIu64 " key_bytes=%" PRIu64 " key_io_ns=%" PRIu64
           " value_reads=%" PRIu64 " value_bytes=%" PRIu64 " value_io_ns=%" PRIu64 " value_find_ns=%" PRIu64
           " value_mem_reads=%" PRIu64 "\n",
           d.scan_key_reads.load(), d.scan_key_bytes.load(), d.scan_key_io_ns.load(),
           d.scan_val_reads.load(), d.scan_val_bytes.load(), d.scan_val_io_ns.load(),
           d.scan_val_find_ns.load(), d.scan_val_mem_reads.load());
  out += buf;
  // find keys = pass 1; read = SSD time of pass 2 (SCAN_IO value_io_ns, needs the
  // thread's perf level); locate = pass 2 - read - copy.
  snprintf(buf, sizeof buf,
           "SCAN_PARTS ScanValues find_keys_ns=%" PRIu64 " pass2_ns=%" PRIu64 " read_ns=%" PRIu64
           " copy_ns=%" PRIu64 "\n",
           d.scan_pass1_ns.load(), d.scan_pass2_ns.load(), d.scan_val_io_ns.load(),
           d.scan_val_copy_ns.load());
  out += buf;
  snprintf(buf, sizeof buf,
           "partial compaction: count=%" PRIu64 " rewritten_target_files=%" PRIu64
           " kept_files=%" PRIu64 " out_bytes=%" PRIu64 " whole_run_fallbacks=%" PRIu64 "\n",
           d.partial_count.load(), d.partial_rewritten.load(),
           d.partial_untouched.load(), d.partial_out_bytes.load(), d.partial_fallback.load());
  out += buf;
  snprintf(buf, sizeof buf,
           "dual-path lookups: on=%d fired=%" PRIu64 " submitted=%" PRIu64 " used=%" PRIu64
           " mismatch=%" PRIu64 " unneeded=%" PRIu64 " runs_probed=%" PRIu64 " wait_s=%.2f\n",
           int(ValueTreeSpecAio()), d.spec_fired.load(), d.spec_submitted.load(),
           d.spec_used.load(), d.spec_mismatch.load(), d.spec_unneeded.load(),
           d.spec_runs_probed.load(), d.spec_wait_ns.load() / 1e9);
  out += buf;
  if (ValueTreeSpecAio()) {
    snprintf(buf, sizeof buf,
             "dual-path lookups (reads): not_located=%" PRIu64 " no_filter=%" PRIu64 " located=%" PRIu64
             " | waited: short=%" PRIu64 " bad_block=%" PRIu64 " past_block=%" PRIu64 " other_key=%" PRIu64
             " other_type=%" PRIu64 " found=%" PRIu64 "\n",
             g_aio_not_located.load(), g_aio_no_filter.load(), g_aio_located.load(), g_aio_short.load(),
             g_aio_bad_block.load(), g_aio_past_block.load(), g_aio_other_key.load(), g_aio_other_type.load(),
             g_aio_found.load());
    out += buf;
  }
  snprintf(buf, sizeof buf, "value cache fill: %d\n", int(ValueCacheFill()));
  out += buf;
  out += "  by start-key rank digits (scans runs values last-level-values):";
  for (int i = 0; i < ValueTreeDiag::kLevels; ++i) {
    if (d.hot_scans[i].load() == 0) continue;
    snprintf(buf, sizeof buf, " d%d=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64, i,
             d.hot_scans[i].load(), d.hot_runs[i].load(), d.hot_values[i].load(),
             d.hot_last_values[i].load());
    out += buf;
  }
  out += "\n";
  return out;
}

}  // namespace TERARKDB_NAMESPACE
