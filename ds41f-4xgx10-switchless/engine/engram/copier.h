// The rows of a prompt's lookups that the cache holds in the display reservation (display.h), copied out by helper threads. One fast core reads a row there in some
// 440 ns, against 35 from ordinary memory; four of the small cores together in 40 to 100, the rows in the order of their slots. The store's worker collects the rows and
// posts them in batches; a slot whose row waits to be copied is busy, and its next row may be written only after wait_slot().
#pragma once
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace engram {

class Copier {
 public:
  static constexpr uint32_t kBatch = 16384;  // rows collected before they go out
  struct Job {
    uint32_t slot;
    uint8_t* to;
  };

  // `region`: the slots' memory, `slots` of them, `row` bytes each. threads 0: off.
  void start(const uint8_t* region, size_t slots, size_t row, int threads) {
    if (threads < 1 || !region || !slots) return;
    region_ = region, row_ = row;
    busy_.assign((slots + 63) / 64, 0);
    while ((slots >> shift_) >= kBins) ++shift_;
    in_.reserve(kBatch);
    for (Batch& b : batch_) b.jobs.resize(kBatch);
    small_cores(&set_);
    for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { help(); });
  }
  ~Copier() {
    stop_.store(true, std::memory_order_seq_cst);
    ring();
    for (std::thread& t : threads_) t.join();
  }
  bool on() const { return !threads_.empty(); }

  // ---- the store's worker alone ----
  // Row `slot` for `to`, of request `req`; all rows collected at a time are of one request. True: a batch went out.
  bool add(uint32_t slot, uint8_t* to, uint32_t req) {
    busy_[slot / 64] |= uint64_t(1) << (slot % 64);
    in_.push_back({slot, to}), req_ = req;
    return in_.size() == kBatch && post();
  }
  // Sends out what was collected; false: nothing was
  bool post() {
    if (in_.empty()) return false;
    Batch* b = nullptr;
    while (!b) {
      for (Batch& x : batch_)
        if (x.free) b = &x;
      if (!b) work();  // all are out: the worker copies too, and collect() cannot free one from here
      if (!b)
        for (Batch& x : batch_)
          if (x.done.load(std::memory_order_acquire) == x.n) settle(x), b = &x;
    }
    uint32_t at[kBins + 1] = {};
    for (const Job& j : in_) ++at[(j.slot >> shift_) + 1];
    for (uint32_t i = 1; i <= kBins; ++i) at[i] += at[i - 1];
    for (const Job& j : in_) b->jobs[at[j.slot >> shift_]++] = j;
    b->n = uint32_t(in_.size()), b->req = req_, b->free = false;
    in_.clear();
    b->done.store(0, std::memory_order_relaxed);
    b->left.store(uint64_t(++epoch_) << 32 | b->n, std::memory_order_release);
    ring();
    return true;
  }
  // The requests of the batches copied since the last call, one entry a batch
  template <class F>
  bool collect(F&& done) {
    bool did = false;
    for (Batch& x : batch_)
      if (!x.free && x.done.load(std::memory_order_acquire) == x.n) settle(x);
    for (const uint32_t r : settled_) done(r), did = true;
    settled_.clear();
    return did;
  }
  uint32_t request() const { return req_; }  // of the rows collected
  bool busy(uint32_t slot) const { return on() && busy_[slot / 64] >> (slot % 64) & 1; }
  bool out() const {
    for (const Batch& x : batch_)
      if (!x.free) return true;
    return !settled_.empty();
  }
  // The row of `slot` is copied, and the slot is not busy any more; collect() still tells of the batches done meanwhile
  template <class F>
  void wait_slot(uint32_t slot, F&& posted) {
    if (busy(slot) && post()) posted();  // it may be among the rows collected
    while (busy(slot)) {
      bool any = false;
      for (Batch& x : batch_)
        if (!x.free && x.done.load(std::memory_order_acquire) == x.n) settle(x), any = true;
      if (!any) work();
    }
  }

  // The cores of the lowest capacity (GB10: its ten small ones); all, where they are alike
  static void small_cores(cpu_set_t* set) {
    long cap[CPU_SETSIZE], low = -1;
    CPU_ZERO(set);
    int n = 0;
    for (; n < CPU_SETSIZE; ++n) {
      char p[80];
      std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
      FILE* f = std::fopen(p, "r");
      if (!f) break;
      if (std::fscanf(f, "%ld", &cap[n]) != 1) cap[n] = 0;
      std::fclose(f);
      if (low < 0 || cap[n] < low) low = cap[n];
    }
    for (int i = 0; i < n; ++i)
      if (cap[i] == low) CPU_SET(i, set);
  }

 private:
  static constexpr uint32_t kBins = 2048, kTake = 64;
  struct Batch {
    std::vector<Job> jobs;
    uint32_t n = 0, req = 0;
    bool free = true;                               // the worker's
    alignas(64) std::atomic<uint64_t> left{0};      // epoch << 32 | rows nobody has taken yet
    alignas(64) std::atomic<uint32_t> done{0};      // rows copied
  };

  void settle(Batch& x) {
    for (uint32_t i = 0; i < x.n; ++i) busy_[x.jobs[i].slot / 64] &= ~(uint64_t(1) << (x.jobs[i].slot % 64));
    // a slot in two batches stays busy for the other one
    for (const Batch& o : batch_)
      if (&o != &x && !o.free)
        for (uint32_t i = 0; i < o.n; ++i) busy_[o.jobs[i].slot / 64] |= uint64_t(1) << (o.jobs[i].slot % 64);
    for (const Job& j : in_) busy_[j.slot / 64] |= uint64_t(1) << (j.slot % 64);
    x.free = true;
    settled_.push_back(x.req);
  }
  // Copies up to kTake rows of some batch; false: there are none
  bool work() {
    for (Batch& b : batch_) {
      uint64_t s = b.left.load(std::memory_order_acquire);
      while (uint32_t(s)) {
        const uint32_t k = std::min(uint32_t(s), kTake);
        if (!b.left.compare_exchange_weak(s, s - k, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
        // taken: the batch cannot be used again before these are counted. The first rows go first.
        const uint32_t e = b.n - uint32_t(s) + k;
        for (uint32_t i = e - k; i < e; ++i) std::memcpy(b.jobs[i].to, region_ + size_t(b.jobs[i].slot) * row_, row_);
        b.done.fetch_add(k, std::memory_order_acq_rel);
        return true;
      }
    }
    return false;
  }
  void ring() {
    bell_.fetch_add(1, std::memory_order_seq_cst);
    if (asleep_.load(std::memory_order_seq_cst)) syscall(SYS_futex, &bell_, FUTEX_WAKE_PRIVATE, 1 << 30, nullptr, nullptr, 0);
  }
  void help() {
    sched_setaffinity(0, sizeof set_, &set_);
    while (!stop_.load(std::memory_order_relaxed)) {
      const uint32_t v = bell_.load(std::memory_order_seq_cst);
      if (work()) continue;
      asleep_.fetch_add(1, std::memory_order_seq_cst);
      if (!stop_.load(std::memory_order_seq_cst)) syscall(SYS_futex, &bell_, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
      asleep_.fetch_sub(1, std::memory_order_seq_cst);
    }
  }

  const uint8_t* region_ = nullptr;
  size_t row_ = 0;
  uint32_t shift_ = 0, epoch_ = 0, req_ = 0;
  std::vector<uint64_t> busy_;  // a bit a slot
  std::vector<Job> in_;
  std::vector<uint32_t> settled_;
  Batch batch_[4];
  cpu_set_t set_;
  std::atomic<uint32_t> bell_{0};
  std::atomic<int> asleep_{0};
  std::atomic<bool> stop_{false};
  std::vector<std::thread> threads_;
};

}  // namespace engram
