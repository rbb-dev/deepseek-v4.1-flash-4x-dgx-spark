// The media workers' and dsfront's kernel limits through the helper pico-memlimit: the lines it
// takes and answers, the limits each Spark's borrowers get from tenant 2's bytes, and the order of a change: a limit is raised only
// after the groups left the store, and lowered before they come back, never under what the worker's cgroup holds (anon + shmem, or the
// kernel kills inside it). Host only: the socket and the side thread are memlimit_client.h.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "lease.h"

namespace memlimit {

constexpr uint64_t kPage = 4096;
constexpr uint64_t kPastRange = 1ull << 49;  // over any range
constexpr double kRangesS = 60.0;  // between two looks at the helper's ranges
constexpr double kTimeoutS = 2.0;  // every call: a hung dockerd fails it, never holds the engine

// The request lines (exactly these: the helper refuses anything else)
inline std::string set_line(const char* what, uint64_t bytes) { return std::string("set ") + what + " " + std::to_string(bytes) + "\n"; }
inline std::string read_line() { return "read\n"; }

// The answer to `read`: "ok worker_id=<id> worker_limit=<b> worker_max=<b|max> worker_anon_shmem=<b> [front_high=<b> front_cg_high=<b>]"
struct Read {
  bool ok = false;
  std::string worker_id;
  uint64_t worker_limit = 0, worker_anon_shmem = 0, front_high = 0;
  uint64_t front_anon_shmem = 0;
  uint64_t front_current = 0;
};
inline bool answer_ok(const std::string& line) { return line.rfind("ok", 0) == 0 && (line.size() == 2 || line[2] == ' ' || line[2] == '\n'); }
inline Read parse_read(const std::string& line) {
  Read r;
  if (!answer_ok(line)) return r;
  r.ok = true;
  size_t i = 2;
  while (i < line.size()) {
    while (i < line.size() && line[i] == ' ') ++i;
    const size_t e = line.find(' ', i), eq = line.find('=', i);
    const size_t end = e == std::string::npos ? line.size() : e;
    if (eq != std::string::npos && eq < end) {
      const std::string k = line.substr(i, eq - i), v = line.substr(eq + 1, end - eq - 1);
      const uint64_t n = std::strtoull(v.c_str(), nullptr, 10);
      if (k == "worker_id") r.worker_id = v;
      else if (k == "worker_limit") r.worker_limit = n;
      else if (k == "worker_anon_shmem") r.worker_anon_shmem = n;
      else if (k == "front_high") r.front_high = n;
      else if (k == "front_anon_shmem") r.front_anon_shmem = n;
      else if (k == "front_current") r.front_current = n;
    }
    i = end;
  }
  return r;
}

// Each Spark's worker limit: its idle line and tenant 2's bytes on that rank, less rank 0's front-and-engine slice S (rank 0 only),
// rounded up to the page
inline uint64_t page_up(uint64_t b) { return lease::pages(b); }
inline uint64_t worker_limit(uint64_t idle, uint64_t tenant_bytes, uint64_t s_slice, bool node1) {
  const uint64_t t = node1 ? (tenant_bytes > s_slice ? tenant_bytes - s_slice : 0) : tenant_bytes;
  return page_up(idle + t);
}
// A lower goes to the target or to what the cgroup holds, whichever is larger (rounded up to the page): never under its anon + shmem
inline uint64_t lower_to(uint64_t target, uint64_t anon_shmem) { return page_up(target > anon_shmem ? target : anon_shmem); }
// The line dsfront's MemoryHigh goes to when the engine stops: --front-mib, never under what dsfront holds,
// taken from memory.current (front_current); an older helper gives anon + shmem.
inline uint64_t front_floor(uint64_t front_base, const Read& r) {
  if (!r.ok) return page_up(front_base);
  return lower_to(front_base, r.front_current ? r.front_current : r.front_anon_shmem);
}
// The top of the helper's range, from its refusal of a line past it; 0 for any other answer
inline uint64_t range_max(const std::string& answer) {
  const size_t a = answer.find("out of range ["), c = answer.find(',', a), e = answer.find(']', c);
  if (a == std::string::npos || c == std::string::npos || e == std::string::npos) return 0;
  return std::strtoull(answer.c_str() + c + 1, nullptr, 10);
}

// Rank 0's tenant-2 bytes T: its front-and-engine slice S (the
// leases' F + E) and its worker (W).
// fe_want: the open and waiting leases' F + E; fe_held: the
// granted ones'; held_all: every granted byte; fe_largest: one
// lease's largest F + E.
// S is all of fe_want where T holds want_all; else fe_held
// and, while an ask waits, up to one fe_largest of the rest
struct Fe {
  uint64_t want = 0, held = 0, held_all = 0, largest = 0, want_all = ~0ull;  // node1_split's
};
struct Node1Split {
  uint64_t s = 0, worker = 0;
};
inline Node1Split node1_split(uint64_t tenant, uint64_t fe_want, uint64_t fe_held, uint64_t held_all, uint64_t fe_largest, uint64_t want_all = ~0ull) {
  Node1Split r;
  const uint64_t spare = tenant > held_all ? tenant - held_all : 0;
  const bool every = want_all < tenant && tenant - want_all >= kPage;
  const uint64_t w = page_up(held_all - fe_held), most = tenant > w ? tenant - w : 0;
  r.s = std::min(most, page_up(every ? fe_want : fe_held + (fe_want > fe_held ? std::min(fe_largest, spare) : 0)));
  r.worker = tenant - r.s;
  return r;
}

inline uint64_t over(uint64_t limit, uint64_t idle) { return limit > idle ? limit - idle : 0; }
// tenant 2's want: the leases' asks, and while the helper limits rank 0's Spark one largest F + E more, so its worker gets T - S >= its W
inline uint64_t tenant_want(uint64_t asks, uint64_t largest_fe, bool limited) { return asks + (limited ? largest_fe : 0); }
// Tenant 2's goal and the borrowers' limits' target, MiB, from what it holds
// (`have`), what it should hold (`want`) and, with a helper, the most any
// rank's limit still covers (`hold`). A shrink goes no lower than `hold`.
struct MediaSteer {
  int64_t goal_mib = 0, limit_mib = 0;
};
inline int64_t mib_up(uint64_t b) { return (int64_t)((b + (1u << 20) - 1) >> 20); }
inline MediaSteer media_steer(uint64_t have, uint64_t want, bool limited, uint64_t hold) {
  MediaSteer m;
  m.goal_mib = mib_up(want);
  if (limited && m.goal_mib < mib_up(have)) m.goal_mib = std::max<int64_t>(m.goal_mib, mib_up(std::min(have, hold)));
  m.limit_mib = std::min<int64_t>(mib_up(have), mib_up(want));
  return m;
}
// A helper that answered no read for kDownS, or refused a raise, is down: the server refuses what waits on it (the
// waiting asks; the groups go back), never lends groups no grant can use
constexpr double kDownS = 5.0;
// While a helper is reported down and asks wait, the limits are gathered again (kCmdLimits) at most this often, not on every pass
constexpr double kDownRereadS = 0.2;
inline bool down_reread_due(bool down, bool asks_wait, double now, double last) { return down && asks_wait && now - last >= kDownRereadS; }
// The next gather of the limits; `reads`: lagging ones in a
// row
constexpr double kCoverRereadS = 0.05;
constexpr int kLowerReads = 10;  // a lower's read-backs, kCoverRereadS apart
inline double limits_next_at(double now, bool cover_waits, int reads) {
  if (!cover_waits) return now + 1.0;
  double d = kCoverRereadS;
  for (int i = 0; i < reads && d < 1.0; ++i) d *= 2.0;
  return now + (d < 1.0 ? d : 1.0);
}
inline bool down(double since_read_s, double since_raise_refused_s, bool raise_refused) {
  (void)since_raise_refused_s;
  return since_read_s >= kDownS || raise_refused;
}
constexpr uint64_t kDown = ~0ull - 1;        // applied_tenant's answer while down after a refused raise (no rank answers more: ~0 is "no helper")
constexpr uint64_t kDownSilent = ~0ull - 2;  // ... while down because the helper answered no read for kDownS
inline bool is_down(uint64_t applied) { return applied == kDown || applied == kDownSilent; }
// A rank's answer to a gather: the W and the F + E covered,
// the most its limits may stand at. ~0: not limited here; w
// kDown or kDownSilent while the helper is down
struct Applied {
  uint64_t w = ~0ull, fe = ~0ull, hold = ~0ull;
  uint64_t w_top = ~0ull, fe_top = ~0ull;  // of the helper's ranges
};
// The server's view of the helpers across its gathers of the limits: when they went down, and whether they are down now. A reading of
// kDownSilent says the helper went silent kDownS before it; one of kDown, at that reading.
constexpr int kUpSettle = 2;  // up readings in a row before a helper that went down counts as up again
struct DownClock {
  double since = 0;  // when the helpers went down (0: up)
  int ups = 0;
  void reading(bool down, bool silent, double now) {
    if (down) {
      const double at = silent ? now - kDownS : now;  // a silent helper's last answer was kDownS (or a read more) before this reading
      if (since == 0 || at < since) since = at;
      ups = 0;
      return;
    }
    if (since != 0 && ++ups >= kUpSettle) since = 0, ups = 0;  // a flapping helper keeps its down time until it stays up
  }
};
// Rank 0's view of the limits. `held`: tenant 2's bytes less a
// give-back in flight; `fits(room)`: the first waiting ask fits
struct Pace {
  double next_at = 0;
  uint64_t w = ~0ull, fe = ~0ull;    // covered on every rank
  uint64_t hold = 0;                 // the most any rank's limits may stand at
  bool down = false;                 // a rank's helper is down
  int down_rank = -1;
  double down_since = 0;
  uint64_t w_top = ~0ull, fe_top = ~0ull;
  lease::Room lendable(uint64_t held) const { return {held, w, fe, w_top, fe_top}; }
  lease::Room bytes(uint64_t held) const { return {held, ~0ull, ~0ull, w_top, fe_top}; }  // ... were the limits there
  // An ask waits only for the limits, and none was sent for it
  template <class F>
  bool raise_due(uint64_t held, F fits) const {
    return !down && reads_ == 0 && fits(bytes(held)) && !fits(lendable(held));
  }
  // An ask waits only for a gather that is due.
  template <class F>
  bool ask_due(double now, uint64_t held, F fits) const {
    return (now >= next_at || raise_due(held, fits)) && fits(bytes(held));
  }
  // The next gather is due. `at_work`: a lease is open or tenant
  // 2 holds bytes; `size`: the limits' target, MiB
  template <class F>
  bool due(double now, bool at_work, bool asks_wait, int64_t size, uint64_t held, F fits) {
    if (size < target_.first) next_at = std::min(next_at, now);
    if (down_reread_due(down, asks_wait, now, reread_at_)) next_at = reread_at_ = now;
    if (raise_due(held, fits)) next_at = std::min(next_at, now);
    return at_work && now >= next_at;
  }
  // When a lower is next sent or read back.
  double lower_at(bool at_work, int64_t size) const {
    if (!at_work) return 1e18;
    if (size < target_.first) return 0;
    return hold > (uint64_t)target_.first << 20 ? next_at : 1e18;
  }
  // The ranks' answers. True: the helpers went down or came up
  template <class F>
  bool answer(const Applied* all, int n, double now, std::pair<int64_t, uint64_t> target, uint64_t held, F fits) {
    const bool was = down;
    bool silent = false;
    w = fe = w_top = fe_top = ~0ull, hold = 0, down_rank = -1;
    for (int r = 0; r < n; ++r) {
      w_top = std::min(w_top, all[r].w_top), fe_top = std::min(fe_top, all[r].fe_top);
      if (is_down(all[r].w)) {
        if (down_rank < 0) down_rank = r;
        silent = silent || all[r].w == kDownSilent;
        continue;
      }
      if (all[r].hold != ~0ull) hold = std::max(hold, all[r].hold);
      w = std::min(w, all[r].w), fe = std::min(fe, all[r].fe);
    }
    down = down_rank >= 0;
    if (down) w = fe = 0;
    clock_.reading(down, silent, now);
    down_since = clock_.since;
    const bool lags = !down && fits(bytes(held)) && !fits(lendable(held));
    const bool high = hold > (uint64_t)target.first << 20;
    if (!lags || target != target_) reads_ = 0;
    if (!high || target != target_) lowers_ = 0;
    target_ = target;
    next_at = std::min(limits_next_at(now, lags, reads_), limits_next_at(now, high, std::max(0, lowers_ - kLowerReads)));
    reads_ += lags, lowers_ += high;
    return down != was;
  }
  int reads() const { return reads_; }

 private:
  int reads_ = 0, lowers_ = 0;  // gathers in a row for one target: lagged; still high
  std::pair<int64_t, uint64_t> target_{-1, 0};
  DownClock clock_;
  double reread_at_ = 0;
};
// The worker's idle line the engine assumes: the line pico-media.service starts the container at and the helper floors at
constexpr int kMediaIdleMibDefault = 128;

// A worker brought to its idle line (a start during a burst): its read-back limit at the idle line and what its
// cgroup holds under it
inline bool idle_settled(const Read& r, uint64_t idle) {
  return r.ok && r.worker_limit <= page_up(idle) && r.worker_anon_shmem <= page_up(idle);
}

}  // namespace memlimit
