// Holds spare memory while the weights are read, so that they stand on whole memory.
// The idea: evanwtf/local-llm (docs/connectx-slowdown.md).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sieve {

constexpr uint64_t kBlock = 1ull << 30;
constexpr uint64_t kSpare = 22ull << 30;  // left free beside the weights
constexpr int kMost = 32;                 // blocks held at most
constexpr int kFirst = 14;                // blocks held until the store is sized

// The blocks to hold. free: memory the GPU can have at once.
inline int blocks(uint64_t free, uint64_t weights) {
  const uint64_t need = weights + kSpare;
  return free <= need ? 0 : (int)std::min<uint64_t>(kMost, (free - need) / kBlock);
}

// Blocks of device memory, the last taken given back first.
template <class Take, class Give>
class Sieve {
 public:
  Sieve(Take take, Give give) : take_(take), give_(give) {}
  ~Sieve() { keep(0); }
  Sieve(const Sieve&) = delete;
  Sieve& operator=(const Sieve&) = delete;
  int hold(int n) {
    while ((int)b_.size() < n) {
      void* p = take_();
      if (!p) break;
      b_.push_back(p);
    }
    return (int)b_.size();
  }
  void keep(int n) {
    while ((int)b_.size() > n) give_(b_.back()), b_.pop_back();
  }

 private:
  Take take_;
  Give give_;
  std::vector<void*> b_;
};

}  // namespace sieve
