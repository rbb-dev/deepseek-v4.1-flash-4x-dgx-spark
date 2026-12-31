// Which memory of the pool gives way: the decisions of the server's reclaim, window plan, window close and live set, with
// no engine state (tested by tests/reclaim_test.cpp and tests/resv_test.cpp). The rule (docs/engine.md, "Memory given back
// on demand"): everything in the pool that no running request uses is cache and gives way, to the disk tier or dropped; a
// request never waits on, fails on or is degraded by cache; memory is given back only when a consumer asks.
//
// A request is running when it is in flight and not paused between turns. A paused request (time-slicing) holds nothing a
// step is using: its line can be detached, and it resumes through go() when its line did not survive.
//
// PICO_OLD_RULES (never defined by the engine) builds each decision without the rule, so the tests can show they fail on
// it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace reclaim {

inline bool running(bool in_flight, bool paused) { return in_flight && !paused; }

// Whether a slot's session goes into Cmd::live: the store never evicts the sessions of the slots a command names live
// (state_pin), and drops the images of none of them to make room in the disk tier's file.
inline bool counts_as_live(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  (void)in_flight, (void)paused;
  return true;  // without the rule: every slot's session, whether or not a request uses it
#else
  return running(in_flight, paused);
#endif
}

// A pass of run() took no flight, every flight of it that holds a line waited for an extension, nothing is being imaged, no join runs, no prompt is being prefilled:
// nothing in flight can move until a request ends. PICO_OLD_RULES: every flight waited for an extension.
inline bool ext_standstill(int taken, int holders, int holders_ext, bool imager_work, bool join_active, bool reading) {
#ifdef PICO_OLD_RULES
  (void)imager_work, (void)join_active, (void)reading;
  return taken == 0 && holders_ext > 0 && holders_ext == holders;
#else
  return taken == 0 && holders > 0 && holders_ext == holders && !imager_work && !join_active && !reading;
#endif
}
// A refused extension, part (i): a refused extension puts a flight back only when its reservation is used up (`left` = positions left of it); else it runs on with what it holds
// (both decode paths already end a run at the reservation). PICO_OLD_RULES: always.
inline bool ext_blocks(int left) {
#ifdef PICO_OLD_RULES
  (void)left;
  return true;
#else
  return left < 1;
#endif
}
#ifdef PICO_OLD_RULES
// The rule before the park: the waiter with the longest response (`outs` in rotation order); ties go to the last in the rotation; -1: none.
inline int ext_pick(const std::vector<int>& outs) {
  int best = -1;
  for (int i = 0; i < (int)outs.size(); ++i)
    if (best < 0 || outs[i] >= outs[best]) best = i;
  return best;
}
#endif
// The standstill's pick: the flight whose conversation holds the most numbers (`held` in rotation order, the flights that wait for an
// extension); ties go to the last in the rotation; -1: none. A request alone, or no disk tier, parks nothing: one flight alone has
// nobody to leave room for, and without a disk tier there is nowhere to put it. PICO_OLD_RULES: the rule before the park, the
// largest of them whatever the count of flights and the tier. `reader_waits`: a begun prompt read waits for the store's room for its
// image rows: it is someone to leave room for, so one waiter is enough (the reader itself cannot be parked halfway).
inline int park_pick(const std::vector<int>& held, bool disk_tier, bool reader_waits = false) {
#ifdef PICO_OLD_RULES
  (void)disk_tier, (void)reader_waits;
  return ext_pick(held);
#else
  if (!disk_tier || held.size() < (reader_waits ? 1u : 2u)) return -1;
  int best = -1;
  for (int i = 0; i < (int)held.size(); ++i)
    if (best < 0 || held[i] >= held[best]) best = i;
  return best;
#endif
}
// Whether a parked flight may come back now: no flight that holds a line waited for an extension in the last pass (`ext_waiters`), and the
// pool can hold the flight's whole need (`pool_holds`, the count admission uses). Without this a parked request would take back
// its own freed numbers in the next pass and the standstill would return. `reader_waits`: a begun prompt read waits for the store's room
// for its image rows: the parked flight stays parked until it has it (else the numbers the park freed go back before the reader's
// next try). PICO_OLD_RULES: always.
inline bool park_may_resume(int ext_waiters, bool pool_holds, bool reader_waits = false) {
#ifdef PICO_OLD_RULES
  (void)ext_waiters, (void)pool_holds, (void)reader_waits;
  return true;
#else
  return ext_waiters == 0 && !reader_waits && pool_holds;
#endif
}
// For goes_on: `waits` for memory or a line, `live` holds one
struct Waiter {
  bool waits = false, parked = false, live = false;
  double t_parked = 0;
};
// The first in the line that can go on, null: none. holds asks
// the pool; of the parked only the oldest is asked
template <class Line, class At, class Holds>
auto goes_on(const Line& line, int ext_waiters, bool reader_waits, At at, Holds holds) -> decltype(&*line.begin()) {
  double oldest = 0;
  for (const auto& f : line)
    if (const Waiter w = at(f); w.parked && (oldest == 0 || w.t_parked < oldest)) oldest = w.t_parked;
  for (const auto& f : line) {
    const Waiter w = at(f);
    if (!w.waits) continue;
    if (w.parked && !w.live && !(w.t_parked == oldest && park_may_resume(ext_waiters, true, reader_waits))) continue;
    if (holds(f, w.live)) return &f;
  }
  return nullptr;
}
// Whether the standstill that has held for `held_s` parks a request now: it has held 2 s and none was parked in the last 2 s. (PICO_OLD_RULES: never.)
inline bool ext_end_due(double held_s, double since_last_end_s) {
#ifdef PICO_OLD_RULES
  (void)held_s, (void)since_last_end_s;
  return false;
#else
  return held_s >= 2.0 && since_last_end_s >= 2.0;
#endif
}

// a request that is not running takes nothing from one that is. Whether a line's conversation is idle for ANY taker (a request's
// admission, a bookmark, a growth, a window): no request is in flight on it, paused or not. PICO_OLD_RULES: a paused request's line is idle for a reservation.
inline bool idle_for_taker(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  return !in_flight || paused;
#else
  (void)paused;
  return !in_flight;
#endif
}

// Whether a line's conversation may be detached to give a read-back unit its numbers: no request is in flight on it. A paused request's line
// is detached only in a pass that makes a reservation (give_back's default), never by a unit: the unit's pieces are idle store until the
// request begins, and the paused line would come back for them.
inline bool unit_may_detach(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  return !in_flight || paused;
#else
  (void)paused;
  return !in_flight;
#endif
}

// Whether a command names every request in flight live, as a split's does (split_names_live), rather than only the running ones
// (counts_as_live): a command that takes numbers from the pool, a tenant's change or a window's opening. Such a command is issued
// between runs, where every decoder is paused, so naming only the running requests would name none, and a request in flight whose
// conversation is on no line would lose its clean pieces to the command's room.
inline bool names_flights(bool takes_numbers) {
#ifdef PICO_OLD_RULES
  (void)takes_numbers;
  return false;  // without the rule: a tenant's change and a window's opening name only the running requests
#else
  return takes_numbers;
#endif
}

// Whether a split command names a request's session live. For the split a request runs from its admission to its finish: in
// flight, on a line or off it, reading, decoding or paused between turns. A split command is always issued between runs, where
// every decoder is paused, so "not paused" protects nothing there.
inline bool split_names_live(bool in_flight, bool paused) {
#ifdef PICO_OLD_RULES
  return running(in_flight, paused);  // without the rule: a paused request's conversation is split like an idle one
#else
  (void)paused;
  return in_flight;
#endif
}

// Whether finish() zeroes a kept session's reservation on its line. The reservation is a reservation for a running request;
// a finished one has none, and a leftover one (up to --grow-ahead positions) is counted as reserved by every sum that
// refuses a consumer (Model::slot_uncommitted, take_extra, the window's unheld sum, the dashboard's reserved).
inline bool unreserve_at_finish() {
#ifdef PICO_OLD_RULES
  return false;  // without the rule: finish() issues kStSave only, and the reservation stays until the line is released
#else
  return true;
#endif
}

// Whether finish() releases the line's reservation before it takes the end bookmark, in the same command. The end bookmark's take must
// leave every unheld reservation covered, and the line's own is dead by then (its request is over): counted, it stands against the
// bookmark's few numbers on a full store: the bookmark is refused (or the conversation's own window bookmarks leave memory for it), where
// the reservation's numbers were free one operation later. park() releases first for the same reason.
// PICO_OLD_RULES: the bookmark first.
inline bool unreserve_before_end_bookmark() {
#ifdef PICO_OLD_RULES
  return false;
#else
  return true;
#endif
}

// The numbers the lines are reserved but do not hold, summed over the slots. Zero whenever no request is in flight (the
// server's tripwire reads it).
// `reservation` is the line's reservation beyond what it holds (Model::slot_unheld_reservation); -1: not given, and committed beyond mapped stands for it.
// `committed` counts the whole numbers a split conversation's quarter slots stand for, so on an idle split line it is no reservation.
struct SlotNums {
  int64_t committed = 0, mapped = 0, reservation = -1;
};
inline int64_t idle_reserves(const std::vector<SlotNums>& slots) {
  int64_t n = 0;
  for (const SlotNums& s : slots) {
#ifdef PICO_OLD_RULES
    n += s.committed > s.mapped ? s.committed - s.mapped : 0;
#else
    n += s.reservation >= 0 ? s.reservation : (s.committed > s.mapped ? s.committed - s.mapped : 0);
#endif
  }
  return n;
}

// A line whose conversation a consumer may take (idle: no running request uses it, and it is not the consumer's own
// conversation or its base, nor in the run being built).
struct Line {
  int slot = -1;
  uint64_t id = 0;
  uint64_t used = 0;      // Session::used: the least recently used goes first
  int64_t committed = 0;  // Model::slot_committed: a line holding and reserving nothing frees nothing
  bool idle = false;
};

// The least recently used idle line that has something to give, ties to the lowest slot; -1: none. `skip_slot` is the
// consumer's own line.
inline int pick_victim(const std::vector<Line>& lines, int skip_slot) {
  int best = -1;
  uint64_t used = 0;
  for (const Line& l : lines) {
    if (l.slot == skip_slot || !l.idle || l.committed <= 0) continue;
    if (best < 0 || l.used < used || (l.used == used && l.slot < best)) best = l.slot, used = l.used;
  }
  return best;
}

// Server::reclaim's loop: while `short_by()` holds, the least recently used idle line is detached (`detach(slot)`: the
// conversation goes to the store, the line's memory to the pool). Each pass takes one line, so at most lines.size() passes.
// Returns the lines detached; the caller asks `short_by()` again for the verdict.
template <class Short, class Detach>
int detach_until(std::vector<Line> lines, int skip_slot, Short short_by, Detach detach) {
  int n = 0;
  while (short_by()) {
    const int v = pick_victim(lines, skip_slot);
    if (v < 0) break;
    detach(v);
    for (Line& l : lines)
      if (l.slot == v) l.idle = false, l.committed = 0;
    ++n;
  }
  return n;
}

// A session that holds a number at or above a window's top (Model::window_plan); slot < 0: it is on no line.
struct Holder {
  uint64_t id = 0;
  int slot = -1;
};
struct WindowActions {
  std::vector<int> detach;        // slots of idle holders: each detached before the window command
  std::vector<uint64_t> running;  // holders a running request uses: the window waits for them, with no command
};
// What a window plan asks of the server. Nothing: the pool moves what sits above the window's top (a line's cache, a stored
// conversation's, a bookmark's, an image flight's rows) below it, so no holder is detached and none waited for. `idle(id)` is the
// server's test of a holder. PICO_OLD_RULES: the holders on lines that no running request uses are detached, the others are named.
template <class Idle>
WindowActions window_actions(const std::vector<Holder>& holders, Idle idle) {
  WindowActions a;
#ifdef PICO_OLD_RULES
  for (const Holder& h : holders) {
    if (h.slot < 0) continue;
    if (idle(h.id)) a.detach.push_back(h.slot);
    else a.running.push_back(h.id);
  }
#else
  (void)holders, (void)idle;
#endif
  return a;
}
// Whether a window waits for the image flights that hold numbers above its top: they move with the rest. PICO_OLD_RULES: it waits.
inline bool window_waits_for_rows() {
#ifdef PICO_OLD_RULES
  return true;
#else
  return false;
#endif
}

// The windows (factors 32 and 64) as the close sees them.
struct Win {
  int factor = 0;
  bool open = false;
  bool in_use = false;  // a request of this factor exists anywhere: queued, waiting, held, in a run, in turns, or being read
  double used_at = 0;
};
// The window to close when a consumer is short: the least recently used open one no request needs; 0: none.
inline int window_to_close(const std::vector<Win>& w) {
  int best = 0;
  double at = 0;
  for (const Win& x : w) {
    if (!x.open || x.in_use) continue;
    if (!best || x.used_at < at) best = x.factor, at = x.used_at;
  }
  return best;
}

// --window-idle-s: a window unused this long is freed by time when an operator turned it on. Never by default.
#ifdef PICO_OLD_RULES
constexpr int kWindowIdleS = 300;  // without the rule: freed after 300 s whatever a request wants next
#else
constexpr int kWindowIdleS = 0;
#endif
inline bool timer_may_close(int idle_s, double now, double used_at, bool in_use) {
#ifdef PICO_OLD_RULES
  (void)in_use;
  return idle_s > 0 && now - used_at >= idle_s;
#else
  return idle_s > 0 && !in_use && now - used_at >= idle_s;
#endif
}

// Window bookmarks a decode run takes: one at each multiple of `every` in (pos0, pos0 + max_new + slack], an upper bound
// (the run may stop early, and keep_snap thins some). slack covers the positions a queued or drafted step writes past
// max_new.
inline int run_snaps(int pos0, int max_new, int every, int slack) {
  if (every <= 0 || max_new <= 0) return 0;
  const int64_t end = (int64_t)pos0 + max_new + slack;
  const int64_t n = end / every - (int64_t)pos0 / every;
  return n > 0 ? (int)n : 0;
}

// The numbers a consumer's command copies first, of the cache at rest that has no copy on the SSD yet: what the consumer still lacks after
// the spare numbers and the cache that is already copied (`clean`), never more than there is (`uncopied`). 0: nothing to copy, or nothing
// lacking. The copy is made in the consumer's own pause and the numbers are then taken by bookkeeping (Server::give_back). The older rule:
// 0 always (uncopied cache was not counted: lines were detached and the prefill's second set sent back instead).
inline int64_t copy_need(int64_t want, int64_t spare, int64_t clean, int64_t uncopied) {
#ifdef PICO_OLD_RULES
  (void)want, (void)spare, (void)clean, (void)uncopied;
  return 0;
#else
  const int64_t lack = want - spare - clean;
  return lack <= 0 || uncopied <= 0 ? 0 : std::min(lack, uncopied);
#endif
}

// The sessions the copy's command names so that the store leaves them alone: the consumer's own conversation and its fork base. The
// consumer's lack is counted without them, so a copy of their pieces would give it nothing (and they may well be the least recently used:
// a conversation that returns after a pause). The older rule: none named, the copy took the least recently used of all.
inline std::vector<int> copy_pins(const std::vector<int>& own) {
#ifdef PICO_OLD_RULES
  (void)own;
  return {};
#else
  return own;
#endif
}

// How much one copy command is asked to free. A consumer that would otherwise wait or fail (`waits`) has exactly its lack copied. A bookmark's
// room is asked before every decoding run and is best effort: copying only its few numbers would put a copy's pause before every run on a
// store of uncopied cache, so a batch of kBookmarkBatch numbers is copied (never more than there is) and the next runs find copied cache:
// at most one such pause per kBookmarkBatch numbers of bookmark room taken. The older rule: the lack, every time.
constexpr int64_t kBookmarkBatch = 32;
inline int64_t copy_batch(int64_t need, int64_t uncopied, bool waits) {
#ifdef PICO_OLD_RULES
  (void)uncopied, (void)waits;
  return need;
#else
  if (need <= 0 || waits) return need;
  return std::min(uncopied, std::max(need, kBookmarkBatch));
#endif
}

// The positions of an entry a decoding run can write before it ends, for the room its bookmarks are asked: with a step limit (the turn rule's
// turn_steps) the steps times the most positions a step accepts; with none, kRunHorizonSnaps bookmarks' worth (a run that goes on past them takes
// its later bookmarks from the numbers that are free then, as a run whose room was refused does). Never more than the entry's max_new.
// The older rule: max_new itself, the whole reply's bookmarks asked again at every run (measured under an agent load: 357 idle lines detached for them, and the
// prefill's second set sent back 898 times).
constexpr int kRunHorizonSnaps = 2;
inline int run_reach(int max_new, int turn_steps, int per_step, int every) {
#ifdef PICO_OLD_RULES
  (void)turn_steps, (void)per_step, (void)every;
  return max_new;
#else
  if (max_new <= 0) return 0;
  const int64_t r = turn_steps > 0 ? (int64_t)turn_steps * std::max(1, per_step) : (int64_t)kRunHorizonSnaps * std::max(1, every);
  return (int)std::min<int64_t>(max_new, r);
#endif
}

// The lend (docs/vision.md "The known limit"). A begun image read in pieces that waits for its next image's pixels holds its line's reservation
// for every position it has not read, and a request that waits to grow beside it waits for the pixels too. With a disk tier that has room for the borrower's bytes
// the read lends to that request, in the pass it waited in: the reservation goes down to what the request needs (never below the read's position and kLendKeep
// pieces), the request's growth is granted at once, and what it did not take goes back to the line, so no other request is let into the lent
// room. A regrow before a piece that finds no room is paid by parking a borrower, whose loan then goes back. PICO_OLD_RULES: no lend.
constexpr int kLendKeep = 2;
inline bool lend_may(int64_t disk_free, int64_t borrower_bytes, bool in_pieces, bool pixel_wait, bool borrower_waits) {
#ifdef PICO_OLD_RULES
  (void)disk_free, (void)borrower_bytes, (void)in_pieces, (void)pixel_wait, (void)borrower_waits;
  return false;
#else
  return disk_free > 0 && disk_free >= borrower_bytes && in_pieces && pixel_wait && borrower_waits;
#endif
}
// The lowest reservation (positions) a lending line goes to: the read's position and kLendKeep pieces, never above `cur`.
inline int lend_floor(int pos, int cap, int cur) {
#ifdef PICO_OLD_RULES
  (void)pos, (void)cap;
  return cur;
#else
  return std::min(cur, pos + kLendKeep * cap);
#endif
}
// The reservation a lending read has before a piece of `rows`: that piece and one more, never past the prompt's end (`n`) or `upto`. The last piece
// takes its rows only; the reply's horizon comes at the read's end. PICO_OLD_RULES: all of `upto`.
inline int regrow_upto(int pos, int rows, int cap, int n, int upto) {
#ifdef PICO_OLD_RULES
  (void)pos, (void)rows, (void)cap, (void)n;
  return upto;
#else
  return std::min({pos + rows + cap, n, upto});
#endif
}
// Where a line's reservation goes when `numbers` come back to it: the highest of [lowered, was] whose unheld numbers (`unheld(p)`, which never
// falls as p rises) exceed those of `lowered` by at most `numbers`. PICO_OLD_RULES: all the way back.
template <class Unheld>
inline int lend_return(int lowered, int was, int64_t numbers, Unheld unheld) {
#ifdef PICO_OLD_RULES
  (void)lowered, (void)numbers, (void)unheld;
  return was;
#else
  if (numbers <= 0) return lowered;
  int lo = lowered, hi = was;
  while (lo < hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    if (unheld(mid) - unheld(lowered) <= numbers) lo = mid;
    else hi = mid - 1;
  }
  return lo;
#endif
}

// A lend pays when the borrower decodes for at least kLendWorth parks' time: the read goes on `runway` positions before its line needs the room
// back (at most `left`, its positions to its end) at `rate` positions a second, and the park that then follows holds the read and every decoder for
// `park_s`. No rate yet: no lend. PICO_OLD_RULES: no lend.
constexpr double kLendWorth = 2.0;
inline bool lend_pays(double rate, int64_t runway, int64_t left, double park_s) {
#ifdef PICO_OLD_RULES
  (void)rate, (void)runway, (void)left, (void)park_s;
  return false;
#else
  if (!(rate > 0)) return false;
  return (double)std::min(runway, left) / rate >= kLendWorth * park_s;
#endif
}
// The positions a lent line goes on before it needs room back: what it keeps (`kept`) beyond the read's position and kLendKeep pieces.
inline int64_t lend_runway(int kept, int pos, int cap) { return std::max<int64_t>(0, (int64_t)kept - ((int64_t)pos + (int64_t)kLendKeep * cap)); }
// What a park costs: the conversation's `bytes` at the rate parks have had (`bytes_per_s`; 0: none timed yet, and kParkBytesPerS is an ESTIMATE,
// not a measurement), at least kParkMinS. PICO_OLD_RULES: nothing.
constexpr double kParkMinS = 1.0, kParkBytesPerS = 1.0e9;
inline double park_cost_s(double bytes, double bytes_per_s) {
#ifdef PICO_OLD_RULES
  (void)bytes, (void)bytes_per_s;
  return 0;
#else
  return std::max(kParkMinS, bytes / (bytes_per_s > 0 ? bytes_per_s : kParkBytesPerS));
#endif
}
// The numbers a settled lend leaves free (less than a step of the line's numbers) go to the read, as image numbers, so that none is free to be
// taken by another request. PICO_OLD_RULES: none.
inline int64_t lend_leftover(int64_t spare) {
#ifdef PICO_OLD_RULES
  (void)spare;
  return 0;
#else
  return std::max<int64_t>(0, spare);
#endif
}

// The rate (positions a second) a read has had over its last kRatePieces - 1 intervals, from where it stood after its last kRatePieces pieces (time, position), oldest first: the
// gate prices a lend by what the read is doing now, not by its average since it began (a slow start would let a lend through that a park outweighs).
// None (0) before it has made that many. PICO_OLD_RULES: the average since the read began (`t0`, `q`).
constexpr int kRatePieces = 5;
inline double piece_rate(const std::vector<std::pair<double, int>>& at, double t0, int q, double now) {
#ifdef PICO_OLD_RULES
  return at.empty() || now <= t0 ? 0 : (double)(at.back().second - q) / (now - t0);
#else
  (void)t0, (void)q, (void)now;
  if ((int)at.size() < kRatePieces) return 0;
  const auto& a = at[at.size() - (size_t)kRatePieces];
  const auto& b = at.back();
  return b.first > a.first ? (double)(b.second - a.second) / (b.first - a.first) : 0;
#endif
}
// When the next lend may be made after a park of `park_s` (`next`: when it could be before): not before two parks on. PICO_OLD_RULES: not held back.
inline double lend_next_after_park(double now, double next, double park_s) {
#ifdef PICO_OLD_RULES
  (void)now, (void)park_s;
  return next;
#else
  return std::max(next, now + kLendWorth * park_s);
#endif
}

// The gate's verdict, with its reason: no rate yet, a tier with no room for what a park writes, a lend that does not pay; else yes. PICO_OLD_RULES: no lend.
enum LendVerdict { kLendYes = 0, kLendNoRate, kLendNoTier, kLendNoPay };
inline LendVerdict lend_verdict(double rate, int64_t tier_free, int64_t tier_need, int64_t runway, int64_t left, double park_s) {
  if (!(rate > 0)) return kLendNoRate;
  if (!lend_may(tier_free, tier_need, true, true, true)) return kLendNoTier;
  if (!lend_pays(rate, runway, left, park_s)) return kLendNoPay;
  return kLendYes;
}
// What a lend needs of the tier: the borrower's bytes, those of the borrowers the read has lent to already (their parks may all be asked), and the
// bookmarks a park writes beside a conversation. PICO_OLD_RULES: the borrower alone.
inline int64_t lend_tier_need(int64_t borrower, int64_t others, int64_t bookmarks) {
#ifdef PICO_OLD_RULES
  (void)others, (void)bookmarks;
  return borrower;
#else
  return borrower + others + bookmarks;
#endif
}
// A lent line short of room waits for the tiers before a borrower is parked, as a decoder's extension does: while a tier (the Engram cache's
// group, the prefill's second set) can still give (`tier_groups`), until the room has been short for kLendTierWaitS (`short_s`). PICO_OLD_RULES: no wait.
constexpr double kLendTierWaitS = 2.0;
inline bool lend_waits_for_tiers(int tier_groups, double short_s) {
#ifdef PICO_OLD_RULES
  (void)tier_groups, (void)short_s;
  return false;
#else
  return tier_groups > 0 && short_s < kLendTierWaitS;
#endif
}
// The groups the tiers can give a lent line short of room (`engram`, `set`: what each can still give): the prefill's second set counts only while no prompt is being read
// on it (`set_in_use`): it goes back when its reader ends, and the lender is often that reader. PICO_OLD_RULES: it counts whoever uses it.
inline int lend_tier_groups(int engram, int set, bool set_in_use) {
#ifdef PICO_OLD_RULES
  (void)set_in_use;
  return engram + set;
#else
  return engram + (set_in_use ? 0 : set);
#endif
}
// What a park's sample is worth as a rate (bytes a second): none when it wrote under kParkSampleMinBytes or took under 50 ms (a conversation that was
// mostly imaged already is a fast park of little: it must not price the next one). PICO_OLD_RULES: any sample.
constexpr double kParkSampleMinBytes = 64.0 * 1048576;
inline double park_rate_sample(double bytes, double dt) {
#ifdef PICO_OLD_RULES
  return dt > 0 ? bytes / dt : 0;
#else
  return bytes >= kParkSampleMinBytes && dt >= 0.05 ? bytes / dt : 0;
#endif
}

}  // namespace reclaim
