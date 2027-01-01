// When a decoding run must end so that a tenant's change can move (host only: tests/lend_pace_test.cpp and model/tests/tenant_test.cpp).
// A tenant's change (Model::tenant_lend) is a command: begin and each poll go to every rank between runs, and the front-end's CONFIG is
// read between runs too. A batch of long responses is one run for minutes, so the run itself asks to pause, after the step it is on, when
//   - a CONFIG frame is waiting (the setting would otherwise wait for the run's end),
//   - a change is wanted and the server would begin it now (the same test lend_tick uses: not backed off, not waiting out a busy answer),
//   - a change is in flight and its next poll is due,
//   - a settle of owed groups is due (otherwise owed groups wait for the run's end).
// A change for images may ride between two steps instead
// (lend_ride.h). The memory watch is no reason: it is read
// between runs. A pause is what a new request causes too; only
// a setting that changes a step's work applies in it
// (setting_now). STATS goes out from the run loops at its
// limit and when a change lands or fails. The log names why a
// run ended (pause_why); the step hook asks once a step.
// PICO_OLD_RULES builds the run that pauses for the watch as well (and publishes only at the loop's top).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "model/store_geom.h"

namespace lendpace {

struct State {
  bool config_waiting = false;
  bool change_active = false;   // a tenant's change is in flight
  bool begin_wanted = false;    // the server would begin a change now
  bool settle_due = false;      // groups are owed, the settle's interval has passed and a window command may run
  bool watch_due = false;       // the memory watch's period has passed (a reason only under PICO_OLD_RULES)
  bool lease_due = false;       // an image request's lease needs the loop (--leases)
  bool admission_due = false;   // an image request may be admitted
  bool limits_due = false;      // a gather of the limits is due and rides
  double now = 0, poll_at = 0;  // the time, and when the next poll of a change in flight is due
  bool rides = false;           // the change's next command rides
  bool ride_asked = false;      // a ride no step has read yet
  bool answer_waits = false;    // a ride's answer is for the loop
  bool copy_due = false;        // a piece waited too long for its copy
};

// Which of the terms is true, the first in this order: a setting (the CONFIG waiting), a tenant's change in flight whose poll is due, a change the server
// would begin, an image request's admission, its lease, a
// settle of owed groups, a copy. None: no term is
enum class Why { None, Setting, Change, Begin, Settle, Lease, Admission, Copy };

inline bool change_due(const State& s) { return s.change_active ? s.now >= s.poll_at : s.begin_wanted; }
inline Why pause_why(const State& s) {
  if (s.config_waiting) return Why::Setting;
  if (s.answer_waits) return Why::Change;
  if (change_due(s) && !s.rides && !s.ride_asked) return s.change_active ? Why::Change : Why::Begin;
  if (s.admission_due) return Why::Admission;
  if (s.lease_due) return Why::Lease;
  if (s.settle_due) return Why::Settle;
  if (s.copy_due) return Why::Copy;
  return Why::None;
}

// Whether rank 0 asks for a ride after this step.
inline bool ride_due(const State& s) { return !s.ride_asked && (s.limits_due || (s.rides && change_due(s))) && pause_why(s) == Why::None; }

// The words of the line a run that ended on it prints (serve: the run was paused for ...): a begin and a poll are both a tenant's change.
inline const char* why_text(Why w) {
  switch (w) {
    case Why::Setting: return "a setting";
    case Why::Change:
    case Why::Begin: return "a tenant's change";
    case Why::Settle: return "groups owed";
    case Why::Lease: return "an image request's lease";
    case Why::Admission: return "an image request's admission";
    case Why::Copy: return "a copy to the SSD";
    case Why::None: break;
  }
  return "";
}

inline bool pause_due(const State& s) {
#ifdef PICO_OLD_RULES
  if (s.watch_due) return true;
#endif
  return pause_why(s) != Why::None;
}

// A tenant's change the server could begin: wanted (its goal differs, not backed off), a grow or not, and a grow has room (the
// pool's free numbers and what eviction and the idle lines give cover the groups the next command takes).
struct Want {
  int id = -1;
  bool wanted = false;
  bool grow = false;
  bool has_room = true;
};

// The tenant whose change is begun now: the first in the queue's order that is wanted and, when it is a grow, has room; -1: none. A grow
// with no room is skipped, so the next tenant's change (the prefill loan's give-back) is looked at and a run is not paused for a change
// that cannot begin. PICO_OLD_RULES: the first wanted one, room or not (a grow with no room holds the queue and pauses the run).
inline int next_change(const Want* w, int n) {
  for (int i = 0; i < n; ++i) {
#ifdef PICO_OLD_RULES
    if (w[i].wanted) return w[i].id;
#else
    if (w[i].wanted && (!w[i].grow || w[i].has_room)) return w[i].id;
#endif
  }
  return -1;
}

// The seconds before a change that answered busy is asked again: `count` busy answers in a row (1 for the first): 1, 2, 4 ... 60.
// Back to the first after any other answer or a new setting. PICO_OLD_RULES: every second.
inline double busy_delay(int count) {
#ifdef PICO_OLD_RULES
  (void)count;
  return 1.0;
#else
  double d = 1.0;
  for (int i = 1; i < count && d < 60.0; ++i) d *= 2.0;
  return d < 60.0 ? d : 60.0;
#endif
}

// A grow of an image request that got no room for groups is asked again in a second when a tenant gave way,
// else when the room changes (the server sets the time back to 0 there), or after kRoomWaitS at the latest.
constexpr double kRoomWaitS = 60;
inline double room_retry_at(double now, bool gave_way) {
#ifdef PICO_OLD_RULES
  (void)gave_way;
  return now + 1.0;
#else
  return now + (gave_way ? 1.0 : kRoomWaitS);
#endif
}
// An image take's next try: a group-room grow waits for a room event; a grow short of numbers asks its
// reclaim again a second later.
inline double image_retry_at(double now, bool groups, bool gave) { return groups ? room_retry_at(now, gave) : now + 1.0; }
// An image tenant's change that failed or answered same this many times in a row is refused.
constexpr int kImageFailsMax = 3;
inline bool image_fails_over(int fails) { return fails >= kImageFailsMax; }
inline int image_fails_kept(int fails, bool asks_wait) { return asks_wait ? fails : 0; }
// A failed grow is tried again 3 s later and refused at its third
// failure in a row, as a window is. "Same size" counts nothing.
constexpr double kImageFailRetryS = 3.0;
inline int image_fails_after(int fails, bool failed, bool grow) { return failed && grow ? fails + 1 : fails; }
inline double image_fail_retry_at(double now, bool failed, bool grow) { return now + (failed && grow ? kImageFailRetryS : 1.0); }
// Whether a grow's next ask waits for an event, not its second.
inline bool room_waits(double now, double at) { return at - now > 1.5; }
// Whether an image tenant may ask for a change now: its next time has come and a failed grow's fence is over.
inline bool image_may_ask(double now, double next, double fence) { return now >= next && now >= fence; }

// connections waiting for a STATS frame
template <class C>
class StatsAsks {
 public:
  void add(C c) {
    std::lock_guard<std::mutex> l(mu_);
    who_.push_back(std::move(c));
    any_.store(true, std::memory_order_release);
  }
  bool any() const { return any_.load(std::memory_order_acquire); }
  std::vector<C> take() {
    std::lock_guard<std::mutex> l(mu_);
    any_.store(false, std::memory_order_release);
    return std::exchange(who_, {});
  }

 private:
  std::mutex mu_;
  std::vector<C> who_;
  std::atomic<bool> any_{false};
};

// Whether the expert re-route the dashboard asked for is
// applied now, at the top of the main loop, where no command
// runs: the run the waiting CONFIG paused has ended.
// `differs`: it is not the one in force; `idle`: the loop's
// idle branch; `running`: a request is in flight, paused or a
// long prompt queued. PICO_OLD_RULES: only when idle.
inline bool setting_now(bool differs, bool idle, bool running) {
#ifdef PICO_OLD_RULES
  return differs && idle && !running;
#else
  (void)idle, (void)running;
  return differs;
#endif
}

// The size the disk tier has when `asked` GiB is set: the tier is made of whole blocks (model/block_pool.h), so the size in force is a multiple of a block,
// the GiB asked for, rounded down, never exactly it.
inline uint64_t ssd_tier_bytes(int64_t asked) {
  return ((uint64_t)asked << 30) / model::sgeom::kQuarterDiskBytes * model::sgeom::kQuarterDiskBytes;
}

// Whether a size asked for (GiB) is the size in force (`cap_bytes`): the size the GiB gives (whole blocks), or the figure the dashboard shows for the tier (its size
// rounded to the nearest GiB: a tier cut at a start to the offer is no whole GiB). PICO_OLD_RULES: the exact size only.
inline bool ssd_in_force(int64_t asked, uint64_t cap_bytes) {
#ifdef PICO_OLD_RULES
  return ssd_tier_bytes(asked) == cap_bytes;
#else
  return ssd_tier_bytes(asked) == cap_bytes || (int64_t)((cap_bytes + (1ull << 29)) >> 30) == asked;
#endif
}

// The disk tier's size waiting for a moment with no request in flight, after a CONFIG asks for `asked` GiB: `pending` the size already waiting
// (0: none), `cap_bytes` the size in force (0: no disk tier). A field outside 1..131071 (not sent) changes nothing; a size other than the one in
// force waits; the size in force takes back the one waiting, so the last size asked for is the one the tier ends at.
// PICO_OLD_RULES: the size in force is ignored, and the size
// waiting is applied later all the same.
inline int64_t ssd_pending_after(int64_t asked, uint64_t cap_bytes, int64_t pending) {
  if (asked < 1 || asked > 131071 || cap_bytes == 0) return pending;
  if (!ssd_in_force(asked, cap_bytes)) return asked;
#ifdef PICO_OLD_RULES
  return pending;
#else
  return 0;
#endif
}

// A CONFIG for the size in force changes nothing, but it is a size chosen: it waits (`chosen`, GiB) for the moment with no request in flight, and the ranks then drop
// the record of the size to grow back to (model/disk_want.h). A different size waits as `pending` and does the same itself, so it takes the choice back.
inline int64_t ssd_chosen_after(int64_t asked, uint64_t cap_bytes, int64_t chosen) {
  if (asked < 1 || asked > 131071 || cap_bytes == 0) return chosen;
  return ssd_in_force(asked, cap_bytes) ? asked : 0;
}

// The kStDiskSize argument, in 64 KiB grains, for what waits: a different size as asked; a size in force as the size in force itself (the exact GiB would grow the
// file by part of a block). 0: nothing waits.
inline int32_t ssd_op_grains(int64_t pending, int64_t chosen, uint64_t cap_bytes) {
  if (pending) return (int32_t)(pending << 14);
  return chosen ? (int32_t)(cap_bytes >> 16) : 0;
}

// How long the loop may sleep on the io queue, at most `most` ms: to the nearest due step of the store;
// `again`: the next step is due at once.
struct IdleDue {
  bool again = false;
  bool changing = false;  // a tenant's change is in flight
  double poll_at = 0;
  bool asks = false;
  double limits_at = 0;   // the limits' next gather
  double media_at = 0, work_at = 0;
  double lower_at = 1e18;  // the limits' next lower (memlimit::Pace)
};
inline int idle_ms(const IdleDue& d, double now, int most) {
  if (d.again) return 0;
  double at = now + most / 1e3;
  if (d.changing) at = std::min(at, d.poll_at);
  at = std::min(at, d.lower_at);
  if (d.asks) {
    at = std::min(at, d.limits_at);
    if (d.media_at > now) at = std::min(at, d.media_at);
    if (d.work_at > now) at = std::min(at, d.work_at);
  }
  const int ms = (int)std::ceil(1e3 * (at - now) - 1e-3);
  return ms < 1 ? 1 : ms > most ? most : ms;
}

}  // namespace lendpace
