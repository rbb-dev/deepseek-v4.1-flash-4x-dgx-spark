// reclaim.h's decisions against tables of cases (host only, no GPU): which line gives way first, the loop that detaches lines
// while a consumer is short, what a window plan asks of the server, the window close, the live set, the reservation at a
// request's end, the bookmarks a run takes. Built with -DPICO_OLD_RULES the cases that describe the rule fail (exit 1): the
// window plan names every holder on a line as busy (the own conversation and its base pinned), the live set is every slot's
// session, a finished request keeps its reservation, the window timer ignores the requests that need the window.
// The lend of an image read that waits for pixels: a walk of one read, decoders that wait to grow and a stream of arrivals.
// Exit 0 when every case passes.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <utility>
#include <vector>

#include "../../model/pool_rules.h"
#include "../reclaim.h"

static int g_bad = 0, g_n = 0;
static void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}
static void eq(long long got, long long want, const char* what) {
  ++g_n;
  if (got != want) ++g_bad, std::printf("FAIL: %s: %lld, want %lld\n", what, got, want);
}

// The server's session sets as the test sees them: ids in flight, ids in the turns (paused)
struct World {
  std::set<uint64_t> flying, paused;
  bool run(uint64_t id) const { return reclaim::running(flying.count(id) > 0, paused.count(id) > 0); }
};

// The lend, one pass at a time. A store of `total` numbers (the engine's steps: 1 or 3 numbers at a time, 5 to 16,384 positions). One read of
// `n` positions in pieces of `cap`, its reservation n + `horizon`, a piece's pixels coming `gap` passes after the piece before. `ndec`
// decoders hold the rest of the store at the ends of their reservations; each decodes a token a pass and asks `grow` positions more at its end.
// A request of `arr_n` numbers asks every `arr_every` passes and is taken when that many are spare. A park costs `park_s` passes. `lend` off:
// the same run without the lend (the control); `give_back` and `leftover` off: a settle that leaks (the instrument).
struct LendCfg {
  bool lend = true, disk = true, give_back = true, leftover = true;
  int total = 700, n = 400000, cap = 4096, gap = 20, grow = 131072, ndec = 1, arr_every = 0, arr_n = 10, end_at = 0, horizon = 8;
  double park_s = 20;
  int gap_first = 0;           // the first piece's pixels come this many passes after the start (0: `gap`)
  bool avg_rate = false;       // the gate takes the average rate since the read began (the instrument)
  int64_t disk_free = 1000000; // the tier's free numbers
  bool park_fails = false;     // no borrower can be parked (its end bookmark does not fit)
  int bm = 0;                  // numbers of bookmarks a park writes beside a borrower's conversation
};
struct LendOut {
  int tokens_in_waits = 0, parks = 0, parks_in_read = 0, lends = 0, adm_before_park = 0, read_waits = 0, done_pass = 0;
  int64_t free_after_lend = 0;  // the most numbers free right after a lend is settled
  bool read_done = false, fell_back = false;  // fell_back: at the read's end no room and no borrower to park, the line stays as it is
};
static int nums(int64_t p) { return (int)((p + 8191) / 8192 + 3 * ((p + 4095) / 16384)); }
static LendOut lend_walk(const LendCfg& c) {
  struct Dec {
    int pos = 0, upto = 0;
    bool parked = false, done = false;
  };
  struct Loan {
    size_t dec;
    int64_t numbers;
  };
  LendOut w;
  const int upto = c.n + c.horizon;
  int r_pos = 0, r_resv = upto, next_px = c.gap_first ? c.gap_first : c.gap;
  std::vector<std::pair<double, int>> at;  // where the read stood after each of its last pieces: (pass, position)
  int64_t r_img = 0;  // the read's image numbers
  std::vector<Dec> D((size_t)c.ndec);
  std::vector<int> arr;  // the requests taken, in numbers
  {
    const int per = (c.total - nums(r_resv)) / c.ndec;
    int p = (int)((int64_t)per * 16384 / 5);
    while (nums(p) > per) --p;
    for (Dec& d : D) d.pos = d.upto = p;
  }
  auto spare = [&] {
    int64_t s = c.total - nums(r_resv) - r_img;
    for (const Dec& d : D)
      if (!d.parked && !d.done) s -= nums(d.upto);
    for (const int a : arr) s -= a;
    return s;
  };
  auto unheld = [&](int p) { return std::max(0, nums(p) - nums(r_pos)); };
  auto pick_loan = [&](const std::vector<Loan>& loans) {  // the borrower that holds the most (park_pick)
    std::vector<int> held;
    for (const Loan& l : loans) held.push_back(nums(D[l.dec].upto));
    return c.park_fails ? -1 : reclaim::park_pick(held, c.disk, true);
  };
  std::vector<Loan> loans;
  int ext_last = 0;
  bool room_wait = false;
  for (int pass = 1; pass < 6000 && !(w.read_done && pass > next_px + 50); ++pass) {
    const bool px_wait = !w.read_done && pass < next_px;
    if (c.end_at && pass == c.end_at) D[0].done = true;
    for (size_t k = 0; k < loans.size();) {  // a borrower that is gone pays its loan back before anything else runs
      const Dec& d = D[loans[k].dec];
      if (!d.parked && !d.done) {
        ++k;
        continue;
      }
      const int64_t owed = loans[k].numbers;
      const int now = reclaim::lend_return(r_resv, upto, std::min<int64_t>(owed, std::max<int64_t>(0, spare())), unheld);
      const int64_t paid = unheld(now) - unheld(r_resv);
      r_resv = now;
      if (owed > paid) loans[k].numbers = owed - paid, ++k;
      else loans.erase(loans.begin() + (std::ptrdiff_t)k);
    }
    int ext_waits = 0;
    for (size_t i = 0; i < D.size(); ++i) {
      Dec& d = D[i];
      if (d.done) continue;
      if (d.parked) {
        if (reclaim::park_may_resume(ext_last, spare() >= nums(d.upto), room_wait)) d.parked = false;
        continue;
      }
      if (d.pos < d.upto) {
        ++d.pos;
        if (px_wait) ++w.tokens_in_waits;
        continue;
      }
      const int need = d.pos + c.grow, add = nums(need) - nums(d.upto);
      if (spare() >= add) {
        d.upto = need;
        continue;
      }
      if (c.lend && px_wait) {
        const int cur = r_resv, lo = reclaim::lend_floor(r_pos, c.cap, cur);
        if (lo < cur) {
          // what the read would keep and how long it goes on before it needs the room back, against what the park that ends the lend costs
          const int64_t freed = unheld(cur) - unheld(lo), take = std::max<int64_t>(0, add - std::max<int64_t>(0, spare()));
          const int est = reclaim::lend_return(lo, cur, freed - take, unheld);
          const double rate = c.avg_rate ? (double)r_pos / pass : reclaim::piece_rate(at, 0, 0, pass);
          int64_t others = 0;  // the loans' borrowers are on the tier too
          for (const Loan& l : loans) others += nums(D[l.dec].upto);
          const int64_t tier_need = reclaim::lend_tier_need(nums(d.upto), others, (int64_t)c.bm * (1 + (int)loans.size()));
          if (reclaim::lend_verdict(rate, c.disk ? c.disk_free : 0, tier_need, reclaim::lend_runway(est, r_pos, c.cap), c.n - r_pos, c.park_s) == reclaim::kLendYes) {
            r_resv = lo;
            if (spare() >= add) {
              d.upto = need;
              const int back = c.give_back ? reclaim::lend_return(lo, cur, spare(), unheld) : lo;
              const int64_t lent = unheld(cur) - unheld(back);
              r_resv = back;
              if (c.leftover) r_img += reclaim::lend_leftover(spare());
              w.free_after_lend = std::max(w.free_after_lend, spare());
              loans.push_back({i, lent}), ++w.lends;
              continue;
            }
            r_resv = cur;
          }
        }
      }
      ++ext_waits;
    }
    ext_last = ext_waits;
    if (c.arr_every && pass % c.arr_every == 0 && spare() >= c.arr_n) {
      arr.push_back(c.arr_n);
      if (r_resv < upto && !w.read_done && w.parks == 0) ++w.adm_before_park;
    }
    room_wait = false;
    if (!w.read_done && !px_wait) {
      const int R = std::min(c.cap, c.n - r_pos);
      int to = r_resv < upto ? reclaim::regrow_upto(r_pos, R, c.cap, c.n, upto) : r_resv;
      if (to > r_resv) {
        while (nums(to) - nums(r_resv) > spare() && !loans.empty()) {  // no room: a borrower is parked, its loan paid back at once
          const int pick = pick_loan(loans);
          if (pick < 0) break;
          const Loan l = loans[(size_t)pick];
          loans.erase(loans.begin() + pick);
          D[l.dec].parked = true, ++w.parks, ++w.parks_in_read;
          r_resv = reclaim::lend_return(r_resv, upto, l.numbers, unheld);
        }
        if (nums(to) - nums(r_resv) > spare()) room_wait = true, ++w.read_waits;
        else if (to > r_resv) r_resv = to;
      }
      if (!room_wait) {
        r_pos += R, next_px = pass + c.gap;
        at.push_back({(double)pass, r_pos});
        if (at.size() > (size_t)reclaim::kRatePieces) at.erase(at.begin());
        if (r_pos >= c.n) {
          w.read_done = true, w.done_pass = pass;
          // the read's end: the line reserves the reply's horizon again, a borrower parked for it when the store has none
          while (r_resv < upto && nums(upto) - nums(r_resv) > spare() && !loans.empty()) {
            const int pick = pick_loan(loans);
            if (pick < 0) break;
            const Loan l = loans[(size_t)pick];
            loans.erase(loans.begin() + pick);
            D[l.dec].parked = true, ++w.parks;
            r_resv = reclaim::lend_return(r_resv, upto, l.numbers, unheld);
          }
          if (r_resv < upto && nums(upto) - nums(r_resv) <= spare()) r_resv = upto;
          else if (r_resv < upto) w.fell_back = true;
        }
      }
    }
  }
  return w;
}

int main() {
  // ---- who is running
  {
    World w;
    w.flying = {1, 2, 3};
    w.paused = {2};
    check(w.run(1), "in flight and not paused: running");
    check(!w.run(2), "in flight and paused: not running (its line can be detached)");
    check(!w.run(4), "not in flight: not running");
    // a queued Long is in flying_ from its admission and in no turns: running, never detached, named when it blocks
    check(w.run(3), "a queued long prompt (in flight, in no turns) is running");
  }

  // ---- the split: a request runs from its admission to its finish
  {
    check(reclaim::split_names_live(true, false), "split: a decoding request's session is named live");
    check(reclaim::split_names_live(true, true), "split: a paused request's session is named live (a split command runs where every decoder is paused)");
    check(!reclaim::split_names_live(false, false) && !reclaim::split_names_live(false, true), "split: a conversation no request is in flight on is split");
  }

  // ---- a tenant's change and a window's opening name every request in flight, as a split does
  {
    check(reclaim::names_flights(true), "red: a command that takes numbers names the paused requests too (it runs where every decoder is paused)");
    check(!reclaim::names_flights(false), "a command that takes no numbers keeps the running-only naming");
    check(reclaim::names_flights(true) && reclaim::split_names_live(true, true),
          "a paused request's session is named live by a tenant's change and a window's opening, as by a split");
  }

  // ---- a unit of a return detaches only lines no request is in flight on
  {
    check(!reclaim::unit_may_detach(true, true), "red: a paused request's line is not detached by a read-back unit");
    check(!reclaim::unit_may_detach(true, false), "a running request's line is not detached");
    check(reclaim::unit_may_detach(false, false) && reclaim::unit_may_detach(false, true), "a line no request is in flight on may be");
    // detach_until over lines marked by it leaves the paused request's line: slot 1 is paused, slots 0 and 2 idle
    std::vector<reclaim::Line> l = {{0, 10, 30, 5, reclaim::unit_may_detach(false, false)}, {1, 11, 10, 5, reclaim::unit_may_detach(true, true)},
                                    {2, 12, 20, 5, reclaim::unit_may_detach(false, false)}};
    std::vector<int> gone;
    reclaim::detach_until(l, -1, [] { return true; }, [&](int t) { gone.push_back(t); });
    check(gone == std::vector<int>({2, 0}), "red: with the shortage never ending, the idle lines go (least recently used first) and the paused request's line stays");
  }

  // ---- the victim: least recently used idle line with something to give, ties to the lowest slot
  {
    std::vector<reclaim::Line> l = {{0, 10, 50, 5, true}, {1, 11, 20, 5, true}, {2, 12, 20, 5, true}, {3, 13, 5, 5, false},
                                    {4, 14, 1, 0, true}};
    eq(reclaim::pick_victim(l, -1), 1, "least recently used idle line; tie 20/20 to the lower slot; a running line (used 5) and an empty one (used 1) skipped");
    eq(reclaim::pick_victim(l, 1), 2, "the consumer's own line is skipped");
    for (auto& x : l) x.idle = false;
    eq(reclaim::pick_victim(l, -1), -1, "no idle line: none");
    // a line whose conversation is fully split holds no whole number and reserves none, yet its slots stand for numbers: still a victim
    namespace rules = model::rules;
    std::vector<reclaim::Line> sp = {{0, 20, 30, rules::line_committed(0, 0, 40), true}, {1, 21, 10, rules::line_committed(0, 0, 0), true}};
    eq(reclaim::pick_victim(sp, -1), 0, "red: an idle line whose conversation is fully split (40 slots = 10 numbers) is a victim; an empty one (older) is not");
  }

  // ---- the loop: lines detach until the consumer is no longer short, one per pass, then it stops
  {
    std::vector<reclaim::Line> l;
    for (int i = 0; i < 32; ++i) l.push_back({i, (uint64_t)(100 + i), (uint64_t)(1000 - i), 100, true});  // slot 31 is the oldest
    std::vector<int> order;
    long long freed = 0;
    int n = reclaim::detach_until(
        l, -1, [&] { return freed < 250; }, [&](int s) { order.push_back(s), freed += 100; });
    eq(n, 3, "short by 250 with 100 a line: three lines detach");
    check(order.size() == 3 && order[0] == 31 && order[1] == 30 && order[2] == 29, "oldest first");
    freed = 0, order.clear();
    n = reclaim::detach_until(
        l, -1, [&] { return freed < 100000; }, [&](int s) { order.push_back(s), freed += 100; });
    eq(n, 32, "32 idle lines, still short: 32 detaches, then it stops (no line left)");
    std::set<int> seen(order.begin(), order.end());
    eq((long long)seen.size(), 32, "no line detached twice");
    freed = 0;
    n = reclaim::detach_until(
        l, -1, [&] { return false; }, [&](int) { ++freed; });
    eq(n, 0, "not short: nothing detaches");
  }

  // ---- the window plan (lines of finished requests hold the numbers above the window's top)
  {
    World w;
    w.flying = {20, 21, 22};  // 20 runs; 21 is paused; 22 is a queued long prompt
    w.paused = {21};
    auto idle = [&](uint64_t id) { return !w.run(id); };
    // holders: 241's finished line (slot 3), the request's own conversation on a line (slot 5), a paused flight (slot 2),
    // a stored conversation on no line, a running request (20, slot 1), a queued long prompt (22, slot 6)
    const std::vector<reclaim::Holder> holders = {{241, 3}, {248, 5}, {21, 2}, {300, -1}, {20, 1}, {22, 6}};
    const reclaim::WindowActions a = reclaim::window_actions(holders, idle);
    check(a.detach.empty(), "h5: no holder on a line is detached for a window: the pool moves what sits above its top");
    check(a.running.empty(), "h5: no running request and no queued long prompt is waited for");
    check(!reclaim::window_waits_for_rows(), "h5: a window does not wait for the image flights that hold numbers above its top");
    const std::vector<reclaim::Holder> idle_only = {{241, 3}, {248, 5}};
    const reclaim::WindowActions b = reclaim::window_actions(idle_only, idle);
    check(b.running.empty() && b.detach.empty(), "h5: idle blockers only: nothing to detach, nothing to wait for");
    const reclaim::WindowActions c = reclaim::window_actions({{22, 6}}, idle);
    check(c.detach.empty() && c.running.empty(), "h5: a queued long prompt whose conversation holds the tail: the window does not wait for it");
  }

  // ---- the window close: the least recently used open window no request needs
  {
    std::vector<reclaim::Win> w = {{32, true, false, 100}, {64, true, false, 50}};
    eq(reclaim::window_to_close(w), 64, "both open and unused: the less recently used");
    w[1].in_use = true;
    eq(reclaim::window_to_close(w), 32, "the window a request needs is never closed");
    w[0].in_use = true;
    eq(reclaim::window_to_close(w), 0, "every open window needed: none");
    w[0].in_use = false, w[0].open = false;
    eq(reclaim::window_to_close(w), 0, "a window that is closed already is not a candidate");
  }

  // ---- the window timer: off by default, and never under a request of its factor
  {
    eq(reclaim::kWindowIdleS, 0, "--window-idle-s defaults to 0: no window is freed by time");
    check(!reclaim::timer_may_close(0, 1000, 0, false), "timer 0: never");
    check(reclaim::timer_may_close(300, 1000, 0, false), "timer on, idle long enough, no request of the factor: freed");
    check(!reclaim::timer_may_close(300, 1000, 0, true), "timer on, but a request of that factor exists: kept");
    check(!reclaim::timer_may_close(300, 100, 0, false), "timer on, not idle long enough: kept");
  }

  // ---- the live set: running sessions only, so an idle line's conversation is cache (disk file space, eviction)
  {
    check(reclaim::counts_as_live(true, false), "a running request's session is live");
    check(!reclaim::counts_as_live(false, false), "a finished request's session on its line is not live");
    check(!reclaim::counts_as_live(true, true), "a paused request's session is not live");
  }

  // ---- a finished request's reservation
  {
    check(reclaim::unreserve_at_finish(), "finish() zeroes the reservation of the line it keeps");
    // two lines finished with their horizon left over; a third is held by a running request
    std::vector<reclaim::SlotNums> s = {{300, 120}, {200, 200}, {50, 10}};
    eq(reclaim::idle_reserves(s), 180 + 0 + 40, "the reservations over the slots: committed beyond mapped");
    std::vector<reclaim::SlotNums> z = {{120, 120}, {200, 200}, {10, 10}};
    eq(reclaim::idle_reserves(z), 0, "nothing reserved once the reservations are zeroed");
    // an idle line holding nothing and reserving nothing, whose 348 quarter slots stand for 87 numbers (committed): no reservation
    std::vector<reclaim::SlotNums> sp = {{87, 0, 0}, {16, 0, 0}};
    eq(reclaim::idle_reserves(sp), 0, "red: an idle split line (committed 87, held 0, reserved 0) is no reservation (the tripwire read 87)");
    std::vector<reclaim::SlotNums> rs = {{87, 0, 40}, {300, 120, 0}};
    eq(reclaim::idle_reserves(rs), 40, "a real reservation is one (40), whatever the slots stand for");
  }

  // ---- the bookmarks a decode run takes: one at each multiple of snap_every it crosses
  {
    eq(reclaim::run_snaps(1000, 64, 1024, 7), 1, "1000 + 64 crosses 1024");
    eq(reclaim::run_snaps(100, 64, 1024, 7), 0, "100 + 64 crosses none");
    eq(reclaim::run_snaps(1000, 2100, 1024, 7), 3, "1000 + 2100 crosses 1024, 2048, 3072");
    eq(reclaim::run_snaps(1024, 64, 1024, 0), 0, "starting on a multiple: that one is not taken again");
    eq(reclaim::run_snaps(1000, 64, 0, 7), 0, "no bookmarks when snap_every is 0");
    eq(reclaim::run_snaps(1020, 0, 1024, 7), 0, "no tokens, no bookmark");
    // prompts first: a consumer short of numbers has the cache at rest copied for exactly what it lacks (red on the old rules: nothing)
    eq((int)reclaim::copy_need(72, 0, 0, 2568), 72, "red: a request of 72 numbers, nothing spare, nothing copied, 2,568 uncopied at rest: 72 are copied");
    eq((int)reclaim::copy_need(72, 30, 20, 2568), 22, "red: only what the spare numbers and the copied cache do not cover");
    eq((int)reclaim::copy_need(72, 100, 0, 2568), 0, "nothing lacking: nothing copied");
    eq((int)reclaim::copy_need(72, 0, 0, 40), 40, "red: never more than there is (the consumer then asks the next tier for the rest)");
    eq((int)reclaim::copy_need(72, 0, 0, 0), 0, "no uncopied cache: nothing to copy");
    // the copy's command names the consumer's own conversation and its fork base, so the store does not copy them for this take (red on the
    // old rules: none named, and the consumer's own conversation, the least recently used after a pause, was copied first)
    eq((int)reclaim::copy_pins({7, 3}).size(), 2, "red: the consumer's own conversation and its base are named in the copy's command");
    eq((int)reclaim::copy_pins({}).size(), 0, "a consumer with no conversation (a tenant's take) names none");
    // a bookmark's room is asked before every run: its copy is a batch, so the pause does not come before every run (red on the old rules)
    eq((int)reclaim::copy_batch(72, 2568, true), 72, "a request that waits has exactly its lack copied");
    eq((int)reclaim::copy_batch(6, 2568, false), 32, "red: a bookmark's room of 6 numbers has a batch of 32 copied");
    eq((int)reclaim::copy_batch(6, 20, false), 20, "red: never more than there is");
    eq((int)reclaim::copy_batch(50, 2568, false), 50, "a larger lack is copied whole");
    eq((int)reclaim::copy_batch(0, 2568, false), 0, "nothing lacking: nothing copied");
    {
      // 100 decoding runs on a store whose only cache at rest is uncopied, each run's bookmarks taking 6 numbers of what was copied
      int64_t clean = 0, uncopied = 2568;
      int pauses = 0;
      for (int run = 0; run < 100; ++run) {
        const int64_t need = reclaim::copy_batch(std::min<int64_t>(uncopied, std::max<int64_t>(0, 6 - clean)), uncopied, false);  // the lack, then the batch
        if (need > 0) ++pauses, clean += need, uncopied -= need;
        clean -= std::min<int64_t>(clean, 6);
      }
      std::printf("     100 runs each taking 6 numbers of bookmark room from uncopied cache: %d copy pauses\n", pauses);
      eq(pauses <= 20 ? 1 : 0, 1, "red: at most one copy pause in five runs for the bookmarks' room (not one before every run)");
    }
    // a request's end releases the line's reservation before it takes the end bookmark (red on the old rules: the bookmark first)
    eq(reclaim::unreserve_before_end_bookmark() ? 1 : 0, 1, "red: the finished request's reservation is released before its end bookmark is taken");
    // the room is asked for what the run can cross, not for the whole reply (red on the old rules: max_new)
    eq(reclaim::run_reach(32000, 3, 8, 1024), 24, "red: a run of 3 steps of at most 8 positions reaches 24 positions, whatever max_new");
    eq(reclaim::run_reach(10, 3, 8, 1024), 10, "never more than max_new");
    eq(reclaim::run_reach(32000, 0, 8, 1024), 2048, "red: a run with no step limit: two bookmarks' worth");
    eq(reclaim::run_reach(0, 3, 8, 1024), 0, "no tokens, no reach");
    {
      int whole = 0, run = 0;  // 8 decoders at max_new 32,000, the measured load's shape
      for (int k = 0; k < 8; ++k) {
        whole += reclaim::run_snaps(100000 + 300 * k, 32000, 1024, 9);
        run += reclaim::run_snaps(100000 + 300 * k, reclaim::run_reach(32000, 3, 8, 1024), 1024, 9);
      }
      eq(whole >= 8 * 31 ? 1 : 0, 1, "8 decoders' whole replies cross 248 bookmarks or more (what every run asked room for)");
      eq(run <= 8 ? 1 : 0, 1, "red: the same 8 decoders in a run of 3 steps cross at most one bookmark each");
    }
  }

  // ---- the lines of 32 idle sessions, a window wanted: no holder detaches (the pool moves what sits above the top)
  {
    World w;  // nothing in flight
    std::vector<reclaim::Holder> holders;
    for (int i = 0; i < 32; ++i) holders.push_back({(uint64_t)(500 + i), i});
    const reclaim::WindowActions a = reclaim::window_actions(holders, [&](uint64_t id) { return !w.run(id); });
    eq((long long)a.detach.size(), 0, "h5: 32 idle lines holding the tail: no detach planned, the pool moves them");
    check(a.running.empty(), "and nobody to wait for");
  }

  // a request that is not running takes nothing from one that is. The only room is a paused request's line: give_back gives 0 of it, the newcomer waits.
  {
    check(!reclaim::idle_for_taker(true, true), "red: a paused request's line is not idle for any taker (the old rule took it: idle for a reservation)");
    check(!reclaim::idle_for_taker(true, false) && reclaim::idle_for_taker(false, false) && reclaim::idle_for_taker(false, true), "a running request's line is not, a line no request is in flight on is");
    // scenario: a pool whose only room is slot 0's line, a paused decoder's (the oldest); slot 1 is a running one's. A taker asks for the room.
    std::vector<reclaim::Line> lines = {{0, 11, 5, 40, reclaim::idle_for_taker(true, true)}, {1, 12, 9, 40, reclaim::idle_for_taker(true, false)}};
    int gave = 0;
    int short_ = 40;
    reclaim::detach_until(lines, -1, [&] { return short_ > 0; }, [&](int t) { ++gave, short_ -= 40; (void)t; });
    eq(gave, 0, "red: give_back gives 0 of a running or paused request's line: the newcomer waits (the old rule took the paused decoder's)");
    lines[0].idle = true;  // an idle conversation's line beside them: it, and only it, goes
    gave = 0, short_ = 40;
    reclaim::detach_until(lines, -1, [&] { return short_ > 0; }, [&](int t) { ++gave, short_ -= 40; eq(t, 0, "the idle line is the one detached"); });
    eq(gave, 1, "an idle line completes the room: one detach");
  }

  // the standstill
  {
    check(!reclaim::ext_standstill(0, 1, 1, true, false, false), "red (control: today's rule prints): one waiter alone with image work pending: no standstill");
    check(reclaim::ext_standstill(0, 5, 5, false, false, false), "red (control: today's rule is silent when a line-less flight waits too): five holders all waiting for an extension, nothing to image: standstill");
    check(!reclaim::ext_standstill(1, 5, 4, false, false, false), "a holder that was taken: no standstill");
    check(!reclaim::ext_standstill(0, 5, 5, false, true, false) && !reclaim::ext_standstill(0, 5, 5, false, false, true), "a join running, or a prompt being read: no standstill");
    check(!reclaim::ext_standstill(0, 0, 0, false, false, false), "no holder at all: no standstill");
    check(reclaim::ext_blocks(0) && reclaim::ext_blocks(-3) && !reclaim::ext_blocks(1) && !reclaim::ext_blocks(500), "red (control: old rules always true): a refused extension blocks only when the reservation is used up");
    check(reclaim::park_pick({10, 40, 25, 7}, true) == 1, "red (control: the old rule's pick): the park's pick is the flight whose conversation holds the most numbers");
    check(reclaim::park_pick({10, 40, 40, 7}, true) == 2, "ties go to the last in the rotation");
    check(reclaim::park_pick({}, true) == -1, "none: -1");
    check(reclaim::park_pick({40}, true) == -1, "red (control: the old rule ends the one flight): one flight alone parks nothing");
    check(reclaim::park_pick({10, 40, 25}, false) == -1, "red (control: the old rule ignores the tier): no disk tier, nothing is parked");
    check(!reclaim::park_may_resume(1, true), "red (control: old rule: always): a holder that waits to grow keeps the parked flight parked");
    check(!reclaim::park_may_resume(0, false), "red (control: old rule: always): the pool that cannot hold its need keeps it parked");
    check(reclaim::park_may_resume(0, true), "no holder waits and the pool holds the need: it comes back");
    // a prompt read that waits for the store's room for its image rows is someone to leave room for
    check(reclaim::park_pick({40}, true, true) == 0, "one decoder waiting beside a reader that waits for room is parked (disk tier)");
    check(reclaim::park_pick({40}, false, true) == -1 && reclaim::park_pick({}, true, true) == -1,
          "no disk tier, or no decoder waiting: nothing is parked");
    check(!reclaim::park_may_resume(0, true, true), "a parked flight stays parked while the reader waits for room");
    check(!reclaim::ext_end_due(1.9, 10) && reclaim::ext_end_due(2.0, 10), "red (control: never under old rules): not before 2 s, then due");
    check(!reclaim::ext_end_due(5, 1.9) && reclaim::ext_end_due(5, 2.0), "at most one every 2 s");
  }

  // the lend: a read whose pixels come late lends its unread line to the decoder that waits to grow, and to no one else
  {
    LendCfg c;
    c.arr_every = 3;
    const LendOut on = lend_walk(c);
    LendCfg off = c;
    off.lend = false;
    const LendOut ctl = lend_walk(off);
    char what[260];
    std::snprintf(what, sizeof what, "the control (no lend): the decoder at its reservation's end gets no token while the read waits for pixels (%d), and the read ends", ctl.tokens_in_waits);
    check(ctl.tokens_in_waits == 0 && ctl.read_done && ctl.lends == 0, what);
    std::snprintf(what, sizeof what, "red (control: no lend): the decoder decodes while the read waits for pixels (%d tokens, %d lend)", on.tokens_in_waits, on.lends);
    check(on.tokens_in_waits > 0 && on.lends == 1, what);
    std::snprintf(what, sizeof what, "the read ends in the pass it ends without the lend (%d, with %d)", on.done_pass, ctl.done_pass);
    check(on.read_done && on.done_pass == ctl.done_pass && on.read_waits == 0, what);
    std::snprintf(what, sizeof what, "the borrower is parked at most once, by the read's regrow (%d)", on.parks);
    check(on.parks <= 1, what);
    std::snprintf(what, sizeof what, "red (control: no lend): no request is taken into the lent room before a park (%d), and none of it is left free (%lld numbers)", on.adm_before_park,
                  (long long)on.free_after_lend);
    check(on.lends == 1 && on.adm_before_park == 0 && on.free_after_lend == 0, what);
    LendCfg raw = c;
    raw.give_back = false, raw.leftover = false;
    const LendOut leak = lend_walk(raw);
    std::snprintf(what, sizeof what, "the instrument: a settle that keeps what the borrower did not take lets requests into it (%d taken, %lld numbers free)", leak.adm_before_park,
                  (long long)leak.free_after_lend);
    check(leak.lends == 1 && leak.adm_before_park > 0 && leak.free_after_lend > 0, what);
    LendCfg left = c;
    left.leftover = false;
    const LendOut lf = lend_walk(left);
    std::snprintf(what, sizeof what, "red (control: nothing given): the numbers a step of the line leaves over go to the read, none is left free (%lld; without: %lld)",
                  (long long)on.free_after_lend, (long long)lf.free_after_lend);
    check(lf.lends == 1 && lf.free_after_lend > 0 && on.free_after_lend == 0, what);
    LendCfg nod = c;
    nod.disk = false;
    const LendOut nd = lend_walk(nod);
    check(nd.lends == 0 && nd.tokens_in_waits == 0 && nd.read_done && nd.done_pass == ctl.done_pass,
          "no disk tier: nothing is lent (the documented limit), and the read ends as before");
    LendCfg two = c;
    two.ndec = 2;
    const LendOut t = lend_walk(two);
    check(t.lends == 2 && t.tokens_in_waits > 0 && t.parks <= 2 && t.read_done && t.done_pass == ctl.done_pass && t.read_waits == 0 && t.adm_before_park == 0 && t.free_after_lend == 0,
          "red (control: no lend): two borrowers: each lent to once, each parked at most once, nothing taken into the lent room before the first park, the read ends in its own pass");
    LendCfg two_leak = two;
    two_leak.give_back = false, two_leak.leftover = false;
    const LendOut tl = lend_walk(two_leak);
    check(tl.lends >= 1 && tl.adm_before_park > 0, "the instrument, two borrowers: a leaking settle is seen by the same row");
    LendCfg gone = c;
    gone.end_at = 300;
    const LendOut g = lend_walk(gone);
    check(g.lends == 1 && g.parks == 0 && g.adm_before_park == 0 && g.read_done && g.done_pass == ctl.done_pass,
          "a borrower that ends pays its loan back at once: no park, no request taken into it, the read ends in its own pass");
    LendCfg hor = c;
    hor.horizon = 131072;
    const LendOut h = lend_walk(hor);
    std::snprintf(what, sizeof what, "red (control: whole): a read whose reply horizon was lent loses no piece to a park: %d parks in the read, %d in all, ends in pass %d", h.parks_in_read, h.parks, h.done_pass);
    check(h.lends == 1 && h.tokens_in_waits > 0 && h.parks_in_read == 0 && h.parks == 1 && h.read_waits == 0, what);
    LendCfg small = c;
    small.total = 200, small.n = 100000;
    const LendOut sm = lend_walk(small);
    check(sm.lends == 0 && sm.read_done, "a read whose unread line is less than the borrower asks lends nothing, and ends");
    // a short read beside the same decoder: the lend would buy a few passes of decoding for a park
    LendCfg sh = c;
    sh.total = 200, sh.n = 170000, sh.park_s = 60;
    const LendOut shl = lend_walk(sh);
    LendCfg shc = sh;
    shc.lend = false;
    const LendOut shk = lend_walk(shc);
    LendCfg sho = sh;
    sho.park_s = 0;
    const LendOut so = lend_walk(sho);
    std::snprintf(what, sizeof what, "red (control: always): a read too short to pay for a park lends nothing: %d lends, %d parks, %d tokens, ends in pass %d (control %d)", shl.lends, shl.parks,
                  shl.tokens_in_waits, shl.done_pass, shk.done_pass);
    check(shl.lends == 0 && shl.parks == 0 && shl.tokens_in_waits == shk.tokens_in_waits && shl.read_done && shl.done_pass == shk.done_pass, what);
    check(so.lends == 1 && so.parks == 1, "the instrument: the same read lends when a park costs nothing (the gate is what held it back)");
    // a read that began slowly and reads fast: the gate goes by the pieces it has just made, not by the average since it began
    LendCfg sl = c;
    sl.total = 200, sl.n = 170000, sl.gap = 2, sl.gap_first = 300, sl.park_s = 5;
    const LendOut slo = lend_walk(sl);
    LendCfg sla = sl;
    sla.avg_rate = true;
    const LendOut sa = lend_walk(sla);
    std::snprintf(what, sizeof what, "red (control: the average): a read that began slowly and reads fast does not lend on its average rate: %d lends, %d parks, %d tokens", slo.lends, slo.parks,
                  slo.tokens_in_waits);
    check(slo.lends == 0 && slo.parks == 0 && slo.read_done, what);
    check(sa.lends == 1 && sa.parks == 1, "the instrument: the same read lends, and parks, when the gate takes the average since its begin");
    // a tier with no room for the borrower's bytes cannot take its park
    LendCfg tier = c;
    tier.disk_free = 3;
    const LendOut tr = lend_walk(tier);
    check(tr.lends == 0 && tr.tokens_in_waits == 0 && tr.read_done && tr.done_pass == ctl.done_pass, "red (control: any tier): a tier too small for the borrower's bytes lends nothing, and the read ends as before");
    // two borrowers on a tier that holds one of them: the second is not lent to; bookmarks are on the tier too
    LendCfg tier2 = two;
    tier2.disk_free = 290;
    const LendOut t2 = lend_walk(tier2);
    check(t2.lends == 1 && t2.read_done && t2.done_pass == ctl.done_pass && t2.read_waits == 0, "red (control: one borrower): a tier that holds one borrower is lent against once, not twice");
    LendCfg bmk = c;
    bmk.disk_free = 578;
    const LendOut b0 = lend_walk(bmk);
    bmk.bm = 3;
    const LendOut b3 = lend_walk(bmk);
    check(b0.lends == 1 && b3.lends == 0 && b3.read_done, "red (control: no bookmarks): the tier must hold the bookmarks a park writes too (the same tier lends with none, not with three numbers of them)");
    // the read's end with no room and nobody that can be parked: the line stays as it is, the read ends in its own pass
    LendCfg pf = hor;
    pf.park_fails = true;
    const LendOut pfo = lend_walk(pf);
    check(pfo.lends == 1 && pfo.parks == 0 && pfo.read_done && pfo.fell_back && pfo.read_waits == 0 && pfo.done_pass == ctl.done_pass,
          "no borrower can be parked at the read's end: the read ends in its own pass and its line stays as it is (the request asks to grow as a decoder does)");
    check(reclaim::lend_floor(1000, 4096, 50000) == 9192 && reclaim::lend_floor(48000, 4096, 50000) == 50000 && reclaim::lend_floor(1000, 4096, 5000) == 5000,
          "red (control: no lend): the lend keeps the read's position and two pieces, never more than it had");
    check(reclaim::regrow_upto(1000, 4096, 4096, 40000, 41000) == 9192 && reclaim::regrow_upto(36000, 4000, 4096, 40000, 41000) == 40000 &&
              reclaim::regrow_upto(36000, 4000, 4096, 50000, 41000) == 41000,
          "red (control: whole): a regrow reaches the piece and one more, never past the prompt's end: the last piece takes its rows, the horizon comes at the read's end");
    auto per_k = [](int p) { return p / 1000; };
    check(reclaim::lend_return(5000, 20000, 7, per_k) == 12999 && reclaim::lend_return(5000, 20000, 0, per_k) == 5000 &&
              reclaim::lend_return(5000, 20000, 100, per_k) == 20000 && reclaim::lend_return(5000, 20000, -3, per_k) == 5000,
          "red (control: all back): what comes back raises the line by that many numbers, no further");
    std::vector<std::pair<double, int>> at5 = {{0, 0}, {10, 100}, {20, 300}, {30, 600}, {40, 1000}}, at4 = {{10, 100}, {20, 300}, {30, 600}, {40, 1000}};
    std::vector<std::pair<double, int>> at6 = at5;
    at6.push_back({50, 1500});
    check(reclaim::piece_rate(at5, 0, 0, 40) == 25.0 && reclaim::piece_rate(at6, 0, 0, 50) == 35.0 && reclaim::piece_rate(at4, 0, 0, 40) == 0.0 && reclaim::piece_rate({}, 0, 0, 30) == 0.0,
          "red (control: three intervals): the rate is over the last four intervals (five stamps); fewer, none");
    check(reclaim::lend_verdict(100, 9, 10, 3000, 50000, 20) == reclaim::kLendNoTier, "lend_verdict: with the tier and the pay both failing, the tier is named (the order the log says)");
    check(reclaim::lend_verdict(0, 100, 10, 50000, 50000, 20) == reclaim::kLendNoRate && reclaim::lend_verdict(100, 9, 10, 50000, 50000, 20) == reclaim::kLendNoTier &&
              reclaim::lend_verdict(100, 100, 10, 3000, 50000, 20) == reclaim::kLendNoPay && reclaim::lend_verdict(100, 100, 10, 50000, 50000, 20) == reclaim::kLendYes,
          "red (control: always): the gate says why it refuses: no rate, a tier too small, a lend that does not pay; else yes");
    check(reclaim::lend_tier_need(5, 7, 3) == 15 && reclaim::lend_tier_need(5, 0, 0) == 5, "red (control: the borrower alone): a lend needs on the tier the borrower, the loans' borrowers and the bookmarks");
    check(reclaim::park_rate_sample(1 << 20, 1.0) == 0.0 && reclaim::park_rate_sample(209715200, 0.5) == 419430400.0 && reclaim::park_rate_sample(1e9, 0.01) == 0.0,
          "red (control: any sample): a park that wrote under 64 MiB or took under 50 ms gives no rate");
    check(reclaim::lend_next_after_park(100, 50, 3) == 106.0 && reclaim::lend_next_after_park(100, 120, 3) == 120.0 && reclaim::lend_next_after_park(100, 0, 0) == 100.0,
          "red (control: not held back): after a park the next lend is no earlier than two parks on, and never earlier than it was");
    check(reclaim::lend_may(10, 5, true, true, true) && reclaim::lend_may(10, 10, true, true, true) && !reclaim::lend_may(10, 11, true, true, true) && !reclaim::lend_may(0, 0, true, true, true) &&
              !reclaim::lend_may(10, 5, false, true, true) && !reclaim::lend_may(10, 5, true, false, true) && !reclaim::lend_may(10, 5, true, true, false),
          "red (control: any tier): a lend needs a tier with room for the borrower's bytes, a read in pieces in a pixel wait and a borrower that waits");
    check(reclaim::lend_pays(100, 10000, 50000, 20) && !reclaim::lend_pays(100, 3000, 50000, 20) && !reclaim::lend_pays(100, 10000, 3000, 20) &&
              reclaim::lend_pays(100, 4000, 4000, 20) && !reclaim::lend_pays(0, 10000, 50000, 20) && !reclaim::lend_pays(-1, 10000, 50000, 20),
          "red (control: always): a lend pays when the borrower decodes two parks' worth: the runway and the read's time left, at the read's rate; no rate, no lend");
    check(reclaim::lend_runway(50000, 1000, 4096) == 40808 && reclaim::lend_runway(9000, 1000, 4096) == 0,
          "red (control: stub): the runway is what the line keeps beyond the read's position and two pieces");
    check(reclaim::lend_leftover(2) == 2 && reclaim::lend_leftover(0) == 0 && reclaim::lend_leftover(-3) == 0,
          "red (control: nothing): the numbers left free by a step go to the read");
    check(reclaim::park_cost_s(5e9, 0) == 5.0 && reclaim::park_cost_s(5e9, 2.5e9) == 2.0 && reclaim::park_cost_s(1e6, 1e9) == reclaim::kParkMinS,
          "red (control: free): a park costs the conversation's bytes at the measured rate (1 GB/s until one is measured), at least kParkMinS");
    check(!reclaim::lend_waits_for_tiers(0, 0) && !reclaim::lend_waits_for_tiers(0, 5) && reclaim::lend_waits_for_tiers(1, 0) && reclaim::lend_waits_for_tiers(3, 1.9),
          "red (control: park at once): a lent line short of room waits while a tier can still give, a borrower is parked at once when none can");
    check(reclaim::lend_tier_groups(0, 3, true) == 0 && reclaim::lend_tier_groups(0, 3, false) == 3 && reclaim::lend_tier_groups(2, 3, true) == 2 && reclaim::lend_tier_groups(2, 3, false) == 5,
          "red (control: the set counts whoever uses it): the second row set is a tier for a lent line only while no prompt is being read on it");
    check(!reclaim::lend_waits_for_tiers(reclaim::lend_tier_groups(0, 3, true), 0) && reclaim::lend_waits_for_tiers(reclaim::lend_tier_groups(1, 3, true), 0),
          "red (control: the set counts whoever uses it): a lender on the set (the served default) with no Engram group to give parks at once, as before the wait");
    check(!reclaim::lend_waits_for_tiers(1, reclaim::kLendTierWaitS) && !reclaim::lend_waits_for_tiers(2, 30),
          "red (control: park at once): after kLendTierWaitS of it the borrower is parked whatever the tiers hold");
  }

  std::printf("%d cases, %d failed\n", g_n, g_bad);
  return g_bad ? 1 : 0;
}
