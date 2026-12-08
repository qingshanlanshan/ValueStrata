// Tail-latency, space and write sampling shared by the benchmark drivers.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>
namespace lat {
struct Series {
  std::vector<uint32_t> v;  // microseconds per op (uint32 is enough: <71 min)
  size_t ival_start = 0;
  void reset() { v.clear(); ival_start = 0; }
  void add(int64_t us) { v.push_back(us < 0 ? 0u : (us > 0xFFFFFFFFll ? 0xFFFFFFFFu : (uint32_t)us)); }
  static double pct(std::vector<uint32_t> a, double p) {
    if (a.empty()) return 0;
    std::sort(a.begin(), a.end());
    size_t i = (size_t)(p * (a.size() - 1) + 0.5);
    return a[std::min(i, a.size() - 1)];
  }
  std::string final_line(const char* name) const {
    char b[256];
    snprintf(b, sizeof b, "  %-5s p50/p90/p99/p999/max (us): %.0f / %.0f / %.0f / %.0f / %.0f  (n=%zu)", name,
             pct(v, 0.5), pct(v, 0.9), pct(v, 0.99), pct(v, 0.999), v.empty() ? 0.0 : (double)*std::max_element(v.begin(), v.end()), v.size());
    return b;
  }
  // percentiles of the ops since the previous interval; advances the window
  std::string ival(double* p50, double* p99, double* p999, size_t* n = nullptr, double* mean = nullptr) {
    std::vector<uint32_t> w(v.begin() + ival_start, v.end());
    ival_start = v.size();
    *p50 = pct(w, 0.5); *p99 = pct(w, 0.99); *p999 = pct(w, 0.999);
    if (n) *n = w.size();
    if (mean) { double sum = 0; for (uint32_t x : w) sum += x; *mean = w.empty() ? 0.0 : sum / w.size(); }
    return "";
  }
};
// Steady-state detection for the warm-up phase: the warm-up ends once the throughput of the last `k` report
// intervals stays within `tol` (relative spread) of their mean, or when the warm-up op budget is exhausted.
struct Steady {
  std::vector<double> thr; size_t k = 3; double tol = 0.10;
  bool add(double ops_per_s) {
    thr.push_back(ops_per_s); if (thr.size() < k) return false;
    double lo = 1e300, hi = 0, sum = 0; for (size_t i = thr.size() - k; i < thr.size(); i++) { lo = std::min(lo, thr[i]); hi = std::max(hi, thr[i]); sum += thr[i]; }
    return (hi - lo) <= tol * (sum / k);
  }
};
inline uint64_t DirBytes(const std::string& path) {  // recursive, regular files only
  uint64_t total = 0;
  DIR* d = opendir(path.c_str());
  if (!d) return 0;
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if (n == "." || n == "..") continue;
    std::string p = path + "/" + n;
    struct stat st;
    if (stat(p.c_str(), &st) != 0) continue;
    if (S_ISDIR(st.st_mode)) total += DirBytes(p); else total += (uint64_t)st.st_size;
  }
  closedir(d);
  return total;
}
inline uint64_t ProcWriteBytes() {  // bytes this process has caused to be written to storage (all files: WAL, SST, blobs)
  std::ifstream f("/proc/self/io"); std::string k; uint64_t v = 0;
  while (f >> k >> v) if (k == "write_bytes:") return v;
  return 0;
}
// One interval line, same format for every engine:
// TAIL,ops,elapsed_s,db_bytes,proc_write_bytes,w_p50,w_p99,w_p999,s_p50,s_p99,s_p999,r_p50,r_p99,r_p999
// followed by the interval means of the same window (for latency-over-time curves):
// MEAN,ops,elapsed_s,w_n,w_mean,s_n,s_mean,r_n,r_mean
inline void IvalLine(uint64_t ops, double elapsed_s, const std::string& path, Series& w, Series& s, Series& r) {
  double wp50, wp99, wp999, sp50, sp99, sp999, rp50, rp99, rp999, wm, sm, rm; size_t wn, sn, rn;
  w.ival(&wp50, &wp99, &wp999, &wn, &wm); s.ival(&sp50, &sp99, &sp999, &sn, &sm); r.ival(&rp50, &rp99, &rp999, &rn, &rm);
  printf("TAIL,%lu,%.1f,%lu,%lu,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f\n", (unsigned long)ops, elapsed_s,
         (unsigned long)DirBytes(path), (unsigned long)ProcWriteBytes(), wp50, wp99, wp999, sp50, sp99, sp999, rp50, rp99, rp999);
  printf("MEAN,%lu,%.1f,%zu,%.1f,%zu,%.1f,%zu,%.1f\n", (unsigned long)ops, elapsed_s, wn, wm, sn, sm, rn, rm);
  fflush(stdout);
}
}  // namespace lat
