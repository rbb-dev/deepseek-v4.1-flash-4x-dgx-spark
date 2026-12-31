// The side thread of each rank that sets its Spark's borrowers' kernel limits through the helper pico-memlimit: once a second, or when
// the target changes, it reads the helper (the read-back limit, the cgroup's anon + shmem, the container's id) and raises or lowers the
// worker's limit to the target (a lower never under anon + shmem), and on rank 0's Spark dsfront's MemoryHigh to 840 MiB + S. Each call
// has a 2 s timeout; the thread never waits on the engine and the engine never waits on it: the server reads what it last read back
// (applied). A new container id has its limit applied again. No helper (an empty socket path):
// nothing is set and applied() says "no limit" (every grant passes), as on a deployment without the media workers' limits.
#pragma once
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

#include "server/memlimit.h"

namespace memlimit {

// One line to the helper and its one-line answer ("err ..." when it cannot be reached or does not answer in kTimeoutS)
inline std::string call(const std::string& sock, const std::string& line) {
  const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return "err socket";
  timeval tv{};
  tv.tv_sec = (time_t)kTimeoutS, tv.tv_usec = (suseconds_t)((kTimeoutS - (double)(time_t)kTimeoutS) * 1e6);
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  std::strncpy(a.sun_path, sock.c_str(), sizeof a.sun_path - 1);
  std::string out;
  if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && write(fd, line.data(), line.size()) == (ssize_t)line.size()) {
    char b[512];
    for (ssize_t n; out.find('\n') == std::string::npos && (n = read(fd, b, sizeof b)) > 0;) out.append(b, (size_t)n);
  }
  close(fd);
  return out.empty() ? "err no answer" : out.substr(0, out.find('\n'));
}

// A start (during a burst too): the worker's limit brought to its idle line and waited for (its cgroup's use under
// it), at most timeout_s, before the store is sized from what the system has. True when settled; false (the helper does not answer, or
// the worker holds more for that long): the start goes on, and the leases learn of it from the limiter
inline bool settle_idle(const std::string& sock, uint64_t idle, double timeout_s) {
  if (sock.empty()) return true;
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    const Read r = parse_read(call(sock, read_line()));
    if (idle_settled(r, idle)) return true;
    if (r.ok && r.worker_limit > page_up(idle)) (void)call(sock, set_line("worker", lower_to(idle, r.worker_anon_shmem)));
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
}

inline double steady_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class Limiter {
 public:
  Limiter(std::string socket, uint64_t idle, bool node1, uint64_t front_base, double (*clock)() = steady_s)
      : sock_(std::move(socket)), idle_(idle), node1_(node1), front_base_(front_base), clock_(clock) {
    if (!sock_.empty()) th_ = std::thread([this] { loop(); });
  }
  // The engine stops: the worker's limit goes back to its idle line and, on rank
  // 0, dsfront's MemoryHigh to --front-mib, each never under what its cgroup
  // holds, so no limit stays raised for memory the engine no longer lends.
  ~Limiter() {
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    if (sock_.empty()) return;
    const Read r = parse_read(call(read_line()));
    (void)call(set_line("worker", lower_to(idle_, r.ok ? r.worker_anon_shmem : 0)));
    if (node1_ && front_base_ && !front_unmanaged_) {
      const uint64_t to = front_floor(front_base_, r);
      // a floor past the helper's range: the top, never the lent line left in place
      if (const std::string a = call(set_line("front", to)); !answer_ok(a))
        if (const uint64_t top = range_max(a) / kPage * kPage; top > 0 && top < to) (void)call(set_line("front", top));
    }
  }
  bool on() const { return !sock_.empty(); }
  // For the tests: the side thread has nothing in hand.
  bool settled() const {
    std::lock_guard<std::mutex> l(mu_);
    return !poke_ && !busy_;
  }
  // the target: tenant 2's bytes on this rank (T) and, rank 0 only, the leases' F + E (rank 0's slice S: node1_split)
  void want(uint64_t tenant_bytes, const Fe& fe) {
    {
      std::lock_guard<std::mutex> l(mu_);
      t_ = tenant_bytes;
      s_ = node1_ ? std::min(front_max_, node1_split(tenant_bytes, fe.want, fe.held, fe.held_all, fe.largest, fe.want_all).s) : 0;
      target_ = worker_line(s_);
      poke_ = true;  // the side thread reads the helper at once
    }
    cv_.notify_all();
  }
  // This rank's Applied, from where each limit may stand
  Applied applied_tenant() const {
    if (!on()) return {};
    std::lock_guard<std::mutex> l(mu_);
    Applied a;
    a.hold = over(std::max(worker_top_, target_), idle_) + (fronts() ? std::max(front_top_, s_) : 0);
    a.w_top = over(worker_max_, idle_);
    if (fronts()) a.fe_top = front_max_;
    if (down_.load()) {
      a.w = raise_refused_now_.load() ? kDown : kDownSilent;
      return a;
    }
    a.w = over(std::min(worker_, target_), idle_);
    if (fronts()) a.fe = std::min(front_, s_);
    return a;
  }

 private:
  bool fronts() const { return node1_ && front_base_ && !front_unmanaged_.load(); }
  uint64_t worker_line(uint64_t s) const { return std::min(worker_max_, worker_limit(idle_, t_, s, node1_)); }
  // From the helper's answer to a line past its ranges.
  void learn_ranges() {
    const uint64_t w = range_max(call(set_line("worker", kPastRange))), f = node1_ && front_base_ ? range_max(call(set_line("front", kPastRange))) : 0;
    std::lock_guard<std::mutex> l(mu_);
    worker_max_ = w ? w / kPage * kPage : ~0ull, front_max_ = f ? over(f / kPage * kPage, front_base_) : ~0ull;
  }
  enum class Line { Set, RaiseRefused, LowerRefused };
  // dsfront's line to the newest S, to `most` at the highest
  Line set_front(uint64_t most) {
    uint64_t s, low, top;
    {
      std::lock_guard<std::mutex> l(mu_);
      low = front_, top = front_top_, s = std::min(s_, std::max(most, low));
      if (front_known_ && s == low && s == top) return Line::Set;
      front_ = std::min(low, s), front_top_ = std::max(top, s);
    }
    const std::string a = call(set_line("front", front_base_ + s));
    std::lock_guard<std::mutex> l(mu_);
    if (answer_ok(a)) front_ = front_top_ = s, front_known_ = true;
    else if (a.find("no front") != std::string::npos) front_unmanaged_ = true, front_ = front_top_ = 0;
    else if (const uint64_t m = range_max(a)) front_ = low, front_top_ = top, front_max_ = over(m / kPage * kPage, front_base_);
    else return s > low ? Line::RaiseRefused : Line::LowerRefused;
    return Line::Set;
  }
  std::string call(const std::string& line) { return memlimit::call(sock_, line); }
  void loop() {
    std::string id;
    double ranges_at = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> l(mu_);
        busy_ = false;
        cv_.wait_for(l, std::chrono::seconds(1), [&] { return stop_ || poke_; });
        if (stop_) return;
        poke_ = false, busy_ = true;
      }
      const double now = clock_();
      if (last_ok_ == 0) last_ok_ = now;
      Read r = parse_read(call(read_line()));
      if (r.ok && now >= ranges_at) learn_ranges(), ranges_at = now + kRangesS, r = parse_read(call(read_line()));
      if (!r.ok) {  // the helper or dockerd did not answer in time: tried again next second; down after kDownS of it
        raise_refused_now_ = raise_refused_, ranges_at = 0;
        down_ = down(now - last_ok_, 0, raise_refused_);
        continue;
      }
      last_ok_ = now;
      const Line first = fronts() && front_known_ ? set_front(0) : Line::Set;
      uint64_t s, want, to;
      bool raise, set;
      {
        std::lock_guard<std::mutex> l(mu_);
        s = s_;
        const uint64_t target = worker_line(s);
        want = r.worker_limit > target ? target : std::max(r.worker_limit, worker_line(std::max(s, front_top_)));
        raise = want > r.worker_limit, set = r.worker_id != id || want != r.worker_limit;
        to = raise ? want : lower_to(want, r.worker_anon_shmem);
        worker_ = worker_top_ = r.worker_limit;
        if (set) worker_ = std::min(worker_, to), worker_top_ = std::max(worker_top_, to);
      }
      raise_refused_ = false;
      bool lower_refused = first == Line::LowerRefused;
      if (set) {
        const std::string a = call(set_line("worker", to));
        const bool ok = answer_ok(a);
        const uint64_t m = range_max(a);
        if (ok) id = r.worker_id;
        if (raise) raise_refused_ = !ok && !m;
        else lower_refused = lower_refused || !ok;
        std::lock_guard<std::mutex> l(mu_);
        if (ok) worker_ = worker_top_ = to;
        else if (m) worker_max_ = m / kPage * kPage, worker_top_ = r.worker_limit;
      }
      const Line last = fronts() ? set_front(s) : Line::Set;
      raise_refused_ = raise_refused_ || last == Line::RaiseRefused, lower_refused = lower_refused || last == Line::LowerRefused;
      lower_failed_since_ = !lower_refused ? 0 : lower_failed_since_ ? lower_failed_since_ : now;
      raise_refused_now_ = raise_refused_;
      down_ = down(lower_failed_since_ ? now - lower_failed_since_ : 0, 0, raise_refused_);
    }
  }
  std::string sock_;
  uint64_t idle_;
  bool node1_;
  uint64_t front_base_;
  double (*clock_)();
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  bool busy_ = false;  // under mu_
  bool poke_ = false;  // under mu_: a new target came (want): read the helper now, not at the end of the second
  uint64_t t_ = 0, s_ = 0;
  uint64_t target_ = 0;                                 // under mu_: the worker's limit the last target asks
  uint64_t worker_ = 0, worker_top_ = 0;                // under mu_: the lowest and the highest it may stand at
  uint64_t front_ = 0, front_top_ = 0;                  // ... and the front's line, over its base
  uint64_t worker_max_ = ~0ull, front_max_ = ~0ull;     // the tops of the helper's ranges
  bool front_known_ = false;                            // set at least once
  std::atomic<bool> down_{false}, front_unmanaged_{false};
  bool raise_refused_ = false;
  std::atomic<bool> raise_refused_now_{false};  // raise_refused_ as the server reads it (kDown, not kDownSilent)
  double last_ok_ = 0;
  double lower_failed_since_ = 0;  // the first of the lowers the helper refused in a row (0 means none)
  std::thread th_;
};

}  // namespace memlimit
