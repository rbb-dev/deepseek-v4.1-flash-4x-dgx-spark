// A new prompt's ids go from rank 0 to every rank on sockets of their own; each rank reads the Engram rows of the first
// positions into its cache while the prompt waits (engram.h early_rows). No command and no step waits for them.
#pragma once
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace earlyrows {

constexpr int kMost = 32768;    // positions of one prompt: its first piece
constexpr int kLeast = 32;      // shorter prompts are not sent
constexpr size_t kQueue = 64;   // prompts waiting to be sent; a further one is left out
constexpr int kBefore = 3;      // ids in front of a position its rows are named by
constexpr uint32_t kMagic = 0x524c5945;

struct Head {
  uint32_t magic = kMagic;
  int32_t first = 0, n = 0;  // rows of [first, first + n); first + n ids follow
};
inline bool good(const Head& h) { return h.magic == kMagic && h.first >= 0 && h.first <= kBefore && h.n > 0 && h.n <= kMost; }

// DSGB10_EARLY_ROWS=0: no ids are sent
inline bool on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_EARLY_ROWS");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return v;
}

class Sender {
 public:
  using Rows = std::function<void(const int32_t* ids, int first, int n)>;
  // prev, next: the sockets from the rank before and to the rank after (-1: none); they stay their owner's. last: nothing is sent on
  Sender(int rank, bool last, int prev, int next, Rows rows) : rank_(rank), prev_(prev), next_(last ? -1 : next), rows_(std::move(rows)) {
    th_ = std::thread([this] {
      cpu_set_t set;  // the small cores the engine does not pin
      CPU_ZERO(&set);
      for (int c : {1, 2, 3, 4, 11, 12, 13, 14}) CPU_SET(c, &set);
      pthread_setaffinity_np(pthread_self(), sizeof set, &set);
      rank_ == 0 ? send() : pass();
    });
  }
  ~Sender() {
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (int fd : {prev_, next_})
      if (fd >= 0) shutdown(fd, SHUT_RDWR);
    th_.join();
  }
  Sender(const Sender&) = delete;
  Sender& operator=(const Sender&) = delete;

  // Rank 0, any thread. suffix: ids stand before these, so the first ones' rows are not known
  void ask(const std::vector<int32_t>& prompt, bool suffix) {
    const int first = suffix ? kBefore : 0, n = (int)std::min<size_t>(prompt.size(), (size_t)(first + kMost)) - first;
    if (!on() || n < kLeast) return;
    {
      std::lock_guard<std::mutex> l(mu_);
      if (q_.size() >= kQueue) return;
      q_.push_back({Head{kMagic, first, n}, std::vector<int32_t>(prompt.begin(), prompt.begin() + first + n)});
    }
    cv_.notify_one();
  }

 private:
  void send() {
    for (;;) {
      std::pair<Head, std::vector<int32_t>> m;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [this] { return stop_ || !q_.empty(); });
        if (stop_) return;
        m = std::move(q_.front());
        q_.pop_front();
      }
      if (next_ >= 0 && !(all(next_, &m.first, sizeof m.first) && all(next_, m.second.data(), m.second.size() * 4))) next_ = -1;
      rows_(m.second.data(), m.first.first, m.first.n);
    }
  }
  void pass() {
    std::vector<int32_t> ids;
    for (Head h; prev_ >= 0 && read(prev_, &h, sizeof h) && good(h);) {
      ids.resize((size_t)(h.first + h.n));
      if (!read(prev_, ids.data(), ids.size() * 4)) return;
      if (next_ >= 0 && !(all(next_, &h, sizeof h) && all(next_, ids.data(), ids.size() * 4))) return;
      rows_(ids.data(), h.first, h.n);
    }
  }
  static bool all(int fd, const void* p, size_t n) {
    for (const char* c = static_cast<const char*>(p); n > 0;) {
      const ssize_t w = ::send(fd, c, n, MSG_NOSIGNAL);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      c += w, n -= (size_t)w;
    }
    return true;
  }
  static bool read(int fd, void* p, size_t n) {
    for (char* c = static_cast<char*>(p); n > 0;) {
      const ssize_t r = ::recv(fd, c, n, 0);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) return false;
      c += r, n -= (size_t)r;
    }
    return true;
  }

  const int rank_;
  const int prev_;
  int next_;
  Rows rows_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::pair<Head, std::vector<int32_t>>> q_;
  bool stop_ = false;
  std::thread th_;
};

}  // namespace earlyrows
