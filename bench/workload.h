// Value-size generator: log-normal sizes (median, sigma), at least 16 bytes and
// capped. One seeded RNG per generator so every system sees the same sequence.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
namespace lb {
struct ValueGen {
  std::mt19937_64 rng; std::lognormal_distribution<double> d; size_t cap;
  ValueGen(uint64_t seed, double median, double sigma, size_t cap_) : rng(seed), d(std::log(median), sigma), cap(cap_) {}
  size_t next() { double v = d(rng); if (v < 16) v = 16; if (v > (double)cap) v = (double)cap; return (size_t)v; }
};
}  // namespace lb
