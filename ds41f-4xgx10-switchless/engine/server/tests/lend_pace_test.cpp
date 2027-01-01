// server/lend_pace.h: when a decoding run asks to pause. A waiting CONFIG, a change to begin or a poll of one in flight, and a due settle
// pause a run; the memory watch does not (it rides the run: mem_watch.h). Built twice: with -DPICO_OLD_RULES (the run pauses for
// the watch too) the cases marked "red" fail. Host only.
#include <cstdio>
#include <string>
#include <thread>

#include "../lend_pace.h"
#include "../memlimit.h"
#include "model/store_geom.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  {
    lendpace::State s;
    s.watch_due = true, s.now = 11.0;
    check(!lendpace::pause_due(s), "red: the watch due alone pauses nothing");
  }
  {
    lendpace::State s;
    check(!lendpace::pause_due(s), "nothing wanted, nothing waiting: the run goes on");
  }
  {
    lendpace::State s;
    s.config_waiting = true, s.watch_due = true;
    check(lendpace::pause_due(s), "a CONFIG waiting pauses, the watch due or not");
  }
  {
    lendpace::State s;
    s.begin_wanted = true;
    check(lendpace::pause_due(s), "a change the server would begin now pauses");
  }
  {
    lendpace::State s;
    s.change_active = true, s.begin_wanted = true, s.now = 1.0, s.poll_at = 1.1;
    check(!lendpace::pause_due(s), "a change in flight whose poll is not due does not pause");
    s.now = 1.1;
    check(lendpace::pause_due(s), "a change in flight whose poll is due pauses");
  }
  {
    lendpace::State s;
    s.settle_due = true;
    check(lendpace::pause_due(s), "a due settle pauses");
  }
  {  // an image request whose lease can be granted, or that may be admitted, waits for the loop: the run pauses for it as for an arrival
    lendpace::State s;
    s.lease_due = true;
    check(lendpace::pause_due(s) && lendpace::pause_why(s) == lendpace::Why::Lease && std::string(lendpace::why_text(lendpace::Why::Lease)) == "an image request's lease",
          "an image request's lease due pauses the run (Why::Lease)");
  }
  {
    // a run of 30 s at 10 ms a step with the watch due every 10 s and nothing else: it never pauses
    int pauses = 0;
    double now = 0, watch_at = 0;
    for (int step = 1; step <= 3000; ++step) {
      now += 0.01;
      lendpace::State s;
      s.watch_due = now - watch_at >= 10, s.now = now;
      if (lendpace::pause_due(s)) watch_at = now, ++pauses;
    }
    check(pauses == 0, "red: a run of 30 s with the watch due three times is never ended for it");
  }
  {  // which term paused a run: the first true one in the order setting, change, begin, settle
    using lendpace::Why;
    lendpace::State s;
    check(lendpace::pause_why(s) == Why::None && !lendpace::pause_due(s), "nothing true: no reason and no pause");
    s = {};
    s.config_waiting = true, s.settle_due = true, s.begin_wanted = true;
    check(lendpace::pause_why(s) == Why::Setting, "a setting waiting is named before the others");
    s = {};
    s.change_active = true, s.now = 2.0, s.poll_at = 1.0, s.settle_due = true;
    check(lendpace::pause_why(s) == Why::Change, "a change whose poll is due is named before a settle");
    s = {};
    s.begin_wanted = true, s.settle_due = true;
    check(lendpace::pause_why(s) == Why::Begin, "a change the server would begin is named before a settle");
    s = {};
    s.change_active = true, s.now = 1.0, s.poll_at = 1.1, s.begin_wanted = true, s.settle_due = true;
    check(lendpace::pause_why(s) == Why::Settle, "a change in flight whose poll is not due: its begin is not a reason; the settle is");
    s = {};
    s.change_active = true, s.now = 1.0, s.poll_at = 1.1, s.begin_wanted = true;
    check(lendpace::pause_why(s) == Why::None && !lendpace::pause_due(s), "a change in flight not yet due and a begin wanted: no reason");
    s = {};
    s.watch_due = true, s.now = 11.0;
    check(lendpace::pause_why(s) == Why::None, "the watch due alone has no reason to name (under the old rules it pauses with none)");
    // pause_due is exactly "some reason" without the old rules' watch term
    int disagree = 0;
    for (int bits = 0; bits < 32; ++bits) {
      lendpace::State x;
      x.config_waiting = bits & 1, x.change_active = bits & 2, x.begin_wanted = bits & 4, x.settle_due = bits & 8;
      x.now = (bits & 16) ? 2.0 : 1.0, x.poll_at = 1.5;
      disagree += lendpace::pause_due(x) != (lendpace::pause_why(x) != Why::None);
    }
    check(disagree == 0, "pause_due is true exactly when a reason is named (32 combinations)");
    check(std::string(lendpace::why_text(Why::Setting)) == "a setting" && std::string(lendpace::why_text(Why::Change)) == "a tenant's change" &&
              std::string(lendpace::why_text(Why::Begin)) == "a tenant's change" && std::string(lendpace::why_text(Why::Settle)) == "groups owed",
          "the words of the log line");
  }
  {  // a change between two steps ends no run (lend_ride.h)
    using lendpace::Why;
    lendpace::State s;
    s.begin_wanted = true, s.rides = true;
    check(!lendpace::pause_due(s) && lendpace::ride_due(s), "a begin that rides: asked for, no pause");
    s = {}, s.change_active = true, s.now = 1.0, s.poll_at = 1.1, s.rides = true;
    check(!lendpace::pause_due(s) && !lendpace::ride_due(s), "a poll that is not due: neither");
    s.now = 1.1;
    check(!lendpace::pause_due(s) && lendpace::ride_due(s), "a due poll rides");
    s.ride_asked = true;
    check(!lendpace::pause_due(s) && !lendpace::ride_due(s), "asked for and not read yet: neither asked again nor a pause");
    s.ride_asked = false, s.rides = false;
    check(lendpace::pause_why(s) == Why::Change && !lendpace::ride_due(s), "a due poll that does not ride pauses as before");
    s = {}, s.answer_waits = true;
    check(lendpace::pause_why(s) == Why::Change && !lendpace::ride_due(s), "an answer that waits for the loop pauses");
    s = {}, s.begin_wanted = true, s.rides = true, s.lease_due = true;
    check(lendpace::pause_why(s) == Why::Lease && !lendpace::ride_due(s), "a run that ends for a lease takes the change along: no ride");
    s.lease_due = false, s.config_waiting = true;
    check(lendpace::pause_why(s) == Why::Setting && !lendpace::ride_due(s), "and one that ends for a setting");
    s = {}, s.limits_due = true;
    check(!lendpace::pause_due(s) && lendpace::ride_due(s), "a gather of the limits that rides: asked for, no pause");
    s.ride_asked = true;
    check(!lendpace::ride_due(s), "once");
    s = {}, s.limits_due = true, s.admission_due = true;
    check(lendpace::pause_why(s) == Why::Admission && !lendpace::ride_due(s) && std::string(lendpace::why_text(Why::Admission)) == "an image request's admission",
          "an admission ends the run, and the loop gathers");
    s.lease_due = true;
    check(lendpace::pause_why(s) == Why::Admission, "it is named before a lease");
    s = {}, s.change_active = true, s.now = 1.1, s.poll_at = 1.1, s.limits_due = true;
    check(lendpace::pause_why(s) == Why::Change && !lendpace::ride_due(s), "a due poll that does not ride pauses, whatever the limits ask");
  }
  {
    // the expert re-route asked for is applied between two commands, while requests run too (the run paused for its CONFIG)
    check(lendpace::setting_now(true, false, true), "red (false under OLD=1, the switch waited for idle): applied while requests run");
    check(lendpace::setting_now(true, true, false), "and from the idle branch with nothing running");
    check(!lendpace::setting_now(false, false, true) && !lendpace::setting_now(false, true, false), "nothing when the setting is in force");
  }
  {
    // the disk tier's size from the dashboard waits for a moment with no request in flight; the last size asked for is the one it ends at
    // the tier is whole blocks: the size in force after N GiB was set is N GiB rounded down to a block, not N GiB (they are the same for a
    // multiple of 3 GiB only). A config that asks for the size in force sends no command, whatever N.
    constexpr uint64_t blk = model::sgeom::kQuarterDiskBytes;
    const uint64_t gib128 = (128ull << 30) / blk * blk;
    check(gib128 < (128ull << 30) && gib128 % blk == 0, "the size in force of a 128 GiB tier is not 128 GiB");
    bool same = true;
    for (const int64_t g : {1, 2, 3, 5, 100, 128, 192, 1000, 4096, 131071}) {
      const uint64_t cap = ((uint64_t)g << 30) / blk * blk;
      same = same && lendpace::ssd_pending_after(g, cap, 0) == 0 && lendpace::ssd_pending_after(g, cap, 777) == 0;
    }
    check(same, "red: a config with the size already in force sends no command and takes back one that waits, whatever the GiB (the size compared was the exact GiB, true for a multiple of 3 only)");
    check(lendpace::ssd_tier_bytes(128) == gib128 && lendpace::ssd_tier_bytes(3) == 3ull << 30 && lendpace::ssd_tier_bytes(1) == 1365 * blk,  // NEW-API
          "the size in force of N GiB is N GiB rounded down to whole blocks");  // NEW-API
    int64_t p = lendpace::ssd_pending_after(256, gib128, 0);
    check(p == 256, "a size other than the one in force waits");
    check(lendpace::ssd_pending_after(384, gib128, p) == 384, "a second size replaces the one waiting");
    check(lendpace::ssd_pending_after(128, gib128, p) == 0,
          "red: the size in force asked for while another waits takes that one back (the old rule kept 256 waiting: the tier went to 256)");
    check(lendpace::ssd_pending_after(-1, gib128, p) == p && lendpace::ssd_pending_after(0, gib128, p) == p && lendpace::ssd_pending_after(131072, gib128, p) == p,
          "a field not sent or out of range keeps what waits");
    check(lendpace::ssd_pending_after(256, 0, 0) == 0, "no disk tier: nothing waits");
    check(lendpace::ssd_pending_after(128, gib128, 0) == 0, "the size in force with nothing waiting: nothing waits");
    // a size equal to the one in force is still a size chosen: it is sent to the ranks (they drop the record of the size to grow back to), as the size in force itself
    check(lendpace::ssd_chosen_after(128, gib128, 0) == 128 && lendpace::ssd_chosen_after(128, gib128, 77) == 128, "a config for the size in force is a size chosen: it waits");
    check(lendpace::ssd_chosen_after(256, gib128, 128) == 0, "a different size takes the choice back (it waits as the pending size and does the same itself)");
    check(lendpace::ssd_chosen_after(-1, gib128, 128) == 128 && lendpace::ssd_chosen_after(131072, gib128, 128) == 128 && lendpace::ssd_chosen_after(0, gib128, 128) == 128,
          "a field not sent or out of range keeps what waits");
    check(lendpace::ssd_chosen_after(128, 0, 0) == 0, "no disk tier: nothing is chosen");
    bool both = true;
    for (const int64_t g : {1, 2, 3, 128, 480, 1000, 131071}) {
      const uint64_t cap = lendpace::ssd_tier_bytes(g);
      int64_t pend = 0, chosen = 0;
      pend = lendpace::ssd_pending_after(g, cap, pend), chosen = lendpace::ssd_chosen_after(g, cap, chosen);  // the same size asked: in force
      both = both && pend == 0 && chosen == g;
      const int32_t grains = lendpace::ssd_op_grains(pend, chosen, cap);
      both = both && (uint64_t)grains * 65536 == cap;  // the op names the size in force exactly: the resize changes nothing and the file does not grow by part of a block
      pend = lendpace::ssd_pending_after(g + 1 <= 131071 ? g + 1 : g - 1, cap, 0), chosen = lendpace::ssd_chosen_after(g + 1 <= 131071 ? g + 1 : g - 1, cap, g);  // another size asked
      both = both && pend != 0 && chosen == 0 && lendpace::ssd_op_grains(pend, chosen, cap) == (int32_t)(pend << 14);
    }
    check(both, "the size the op carries: a different size as asked (GiB in 64 KiB grains), a size in force as the size in force exactly (whole blocks, so no growth of the file)");
    check(lendpace::ssd_op_grains(0, 0, gib128) == 0 && lendpace::ssd_op_grains(256, 128, gib128) == (int32_t)(256 << 14), "nothing waiting sends nothing; a size waiting is sent as asked, before a choice");
    // a tier cut at a start to the offer is no whole GiB; the dashboard shows it rounded to the nearest GiB, and that figure is the size in force
    const uint64_t cut = ((47ull << 30) + (300ull << 20)) / blk * blk, up = ((47ull << 30) + (600ull << 20)) / blk * blk;  // 47.29 GiB, shown 47; 47.59 GiB, shown 48
    check(cut % (1ull << 30) != 0 && up % (1ull << 30) != 0, "the sizes a start cuts to are not whole GiB");
    check(lendpace::ssd_pending_after(47, cut, 0) == 0 && lendpace::ssd_pending_after(47, cut, 46) == 0 && lendpace::ssd_chosen_after(47, cut, 0) == 47,
          "red: the size the dashboard shows (47 of a 47.29 GiB tier) is the size in force: it waits as no size, takes one back, and is a size chosen (no cut of 0.29 GiB)");
    check(lendpace::ssd_pending_after(48, up, 0) == 0 && lendpace::ssd_chosen_after(48, up, 0) == 48,
          "red: shown rounded up (48 of a 47.59 GiB tier) it is the size in force too (no grow of 0.41 GiB)");
    check(lendpace::ssd_pending_after(48, cut, 0) == 48 && lendpace::ssd_pending_after(46, cut, 0) == 46 && lendpace::ssd_chosen_after(46, cut, 47) == 0 && lendpace::ssd_chosen_after(48, cut, 47) == 0,
          "another figure than the one shown waits as asked, and takes a choice back");
    check((uint64_t)lendpace::ssd_op_grains(0, 47, cut) * 65536 == cut && lendpace::ssd_op_grains(48, 0, cut) == (int32_t)(48 << 14), "the choice is sent as the size in force exactly, a different size as asked");
    check(lendpace::ssd_in_force(47, cut) && lendpace::ssd_in_force(48, up) && !lendpace::ssd_in_force(48, cut) && !lendpace::ssd_in_force(46, cut) && lendpace::ssd_in_force(128, gib128),
          "ssd_in_force: the figure shown for the tier, or its exact size");
  }
  {  // h6: a grow with no room pauses nothing and holds no queue; a busy answer backs off 1, 2, 4 ... 60 s
    // the server's tenants in queue order: the Engram cache's grow (no room), the prefill loan's give-back, a window's
    lendpace::Want w[3];
    w[0].id = 1, w[0].wanted = true, w[0].grow = true, w[0].has_room = false;
    w[1].id = 4, w[1].wanted = true, w[1].grow = false;
    w[2].id = 15, w[2].wanted = false;
    check(lendpace::next_change(w, 3) == 4, "red: a grow with no room is passed over to the loan's give-back, which is chosen");
    lendpace::State s;
    s.begin_wanted = lendpace::next_change(w, 1) >= 0;  // only the grow wanted, no room
    check(!s.begin_wanted && !lendpace::pause_due(s), "red: no pause while the only wanted change is a grow with no room (the watch off)");
    w[0].has_room = true;
    check(lendpace::next_change(w, 3) == 1, "the same grow with room is chosen first, in queue order");
    w[0].grow = false, w[0].has_room = false;
    check(lendpace::next_change(w, 3) == 1, "a shrink needs no room");
    // the watch and the clock: ten seconds of a wanted grow with no room, a pause due every second under the old rule, never under the new
    int pauses = 0;
    for (int sec = 0; sec < 10; ++sec) {
      lendpace::Want g;
      g.id = 1, g.wanted = true, g.grow = true, g.has_room = false;
      lendpace::State x;
      x.begin_wanted = lendpace::next_change(&g, 1) >= 0;
      pauses += lendpace::pause_due(x);
    }
    check(pauses == 0, "red: ten seconds of a grow wanted with no room: no pause (the old rule paused every second)");
    check(lendpace::busy_delay(1) == 1 && lendpace::busy_delay(2) == 2 && lendpace::busy_delay(3) == 4 && lendpace::busy_delay(4) == 8 &&
              lendpace::busy_delay(5) == 16 && lendpace::busy_delay(6) == 32 && lendpace::busy_delay(7) == 60 && lendpace::busy_delay(40) == 60,
          "red: busy answers back off 1, 2, 4, 8, 16, 32, 60, 60 ... seconds (the old rule asked every second)");
  }
  {
    int asks = 0;
    double next = 0;
    for (int sec = 0; sec < 60; ++sec)
      if (sec >= next) ++asks, next = lendpace::room_retry_at(sec, false);
    check(asks == 1, "red: a minute of an image grow with no room and nothing to give way: asked once (the old rule asked every second, 60 pauses)");
    check(lendpace::room_retry_at(10, true) == 11, "a tier gave way (its change under way): asked again in a second");
    check(lendpace::room_waits(10, lendpace::room_retry_at(10, false)) && !lendpace::room_waits(10, 11),
          "red: the long wait is told from the second's (the server's room events ask again at once only after it)");
  }
  std::printf("     image_retry_at(10, false, false): %.0f\n", lendpace::image_retry_at(10, false, false));
  check(lendpace::image_retry_at(10, false, false) == 11, "red: a grow short of numbers asks its reclaim again a second later, not at every pass: 11 [10]");
  check(lendpace::image_retry_at(10, true, true) == 11, "a group-room grow whose tier gave: a second later");
  std::printf("     image_fails_over(3): %d\n", (int)lendpace::image_fails_over(3));
  check(lendpace::image_fails_over(3), "red: an image tenant's change that fails three times in a row is refused: true [false]");
  check(!lendpace::image_fails_over(2), "twice: false");
  std::printf("     image_fails_after(2, false, true): %d; (2, true, false): %d; image_fail_retry_at(10, true, true): %.0f\n",
              lendpace::image_fails_after(2, false, true), lendpace::image_fails_after(2, true, false), lendpace::image_fail_retry_at(10, true, true));
  check(lendpace::image_fails_after(2, false, true) == 2, "red: a same-size answer is not a failure: 2 [3]");
  check(lendpace::image_fails_after(2, true, false) == 2, "red: a failed shrink is not a failure of a grow: 2 [3]");
  check(lendpace::image_fail_retry_at(10, true, true) == 13, "red: a failed grow is tried again 3 s later, as a window is: 13 [11]");
  check(lendpace::image_fails_after(2, true, true) == 3, "a failed grow: 3");
  check(lendpace::image_fail_retry_at(10, false, true) == 11, "a same-size answer: asked again a second later, 11");
  std::printf("     image_may_ask(10.5, 0, 13): %d\n", (int)lendpace::image_may_ask(10.5, 0, 13));
  check(!lendpace::image_may_ask(10.5, 0, 13), "red: a room event (next set back to 0) does not bring a failed grow's 3 s retry forward: false [true]");
  check(lendpace::image_may_ask(13, 0, 13) && lendpace::image_may_ask(11, 11, 0), "the fence's time come, or no fence: asked");
  check(!lendpace::image_may_ask(10.5, 11, 0), "no fence, the next time not come: not asked");
  {
    int f = lendpace::image_fails_after(lendpace::image_fails_after(0, true, true), true, true);
    check(lendpace::image_fails_kept(f, true) == 2, "the asks still wait: both failures count");
    f = lendpace::image_fails_after(lendpace::image_fails_kept(f, false), true, true);
    std::printf("     the next request's first failure counts as %d\n", f);
    check(f == 1 && !lendpace::image_fails_over(f), "red: the next request is not refused at its first failure: 1 [3, refused]");
  }
  {
    double t = 0;
    lendpace::IdleDue d;
    d.asks = true, d.again = true;  // the change just ended
    t += 1e-3 * lendpace::idle_ms(d, t, 250);
    d.again = false, d.limits_at = t + 0.05;  // this pass sent the raise
    t += 1e-3 * lendpace::idle_ms(d, t, 250);
    std::printf("     the grow's end to the read-back: %.0f ms\n", 1e3 * t);
    check(t < 0.052, "red: a solo image request: the raise is read back 50 ms after the grow ended [500]");
    lendpace::IdleDue c;
    c.changing = true, c.poll_at = 10.05;
    check(lendpace::idle_ms(c, 10, 250) <= 51, "red: a change in flight is polled at its time: 50 ms [250]");
    lendpace::IdleDue far;
    far.asks = true, far.limits_at = 1e18, far.media_at = 70, far.work_at = 0;
    check(lendpace::idle_ms(far, 10, 250) == 250 && lendpace::idle_ms({}, 10, 250) == 250 && lendpace::idle_ms({}, 10, 50) == 50, "nothing due sooner: the full sleep");
    far.media_at = 10, far.work_at = 9;
    check(lendpace::idle_ms(far, 10, 250) == 250, "an ask whose time has passed waits for room, not for the clock: the loop does not turn without a pause");
    far.limits_at = 9.9;
    check(lendpace::idle_ms(far, 10, 250) == 1, "red: a gather overdue goes at the next pass: 1 ms [250]");
    // an idle engine whose last lease ended: the loop's sleeps
    // until the limits are down
    const auto down = [](double helper, double until, int* passes) {
      memlimit::Pace p;
      const auto none = [](const lease::Room&) { return false; };
      const uint64_t lent = 2ull << 20;
      const auto answer = [&](double t, int64_t size, uint64_t hold) {
        memlimit::Applied a;
        a.hold = hold;
        p.answer(&a, 1, t, {size, 0}, lent, none);
      };
      answer(0, 2, lent);
      double t = 0.5, asked = 0;
      for (*passes = 0; t < until; ++*passes) {
        if (p.due(t, true, false, 0, lent, none)) {
          if (!asked) asked = t;
          answer(t, 0, t - asked >= helper ? 0 : lent);
          if (p.hold == 0) break;
        }
        lendpace::IdleDue d;
        d.limits_at = p.next_at, d.lower_at = p.lower_at(true, 0);
        t += 1e-3 * lendpace::idle_ms(d, t, 250);
      }
      return t - 0.5;
    };
    int passes = 0;
    const double s = down(0.03, 100, &passes);
    std::printf("     an idle engine's limits are down %.0f ms after the last lease, %d passes\n", 1e3 * s, passes);
    check(s < 0.06, "red: an idle engine lowers the limits at once and reads them back 50 ms on [500]");
    down(1e9, 60.5, &passes);
    check(passes < 280, "one that never comes: the loop sleeps as before");
    memlimit::Pace p;
    p.hold = 5ull << 20;
    check(p.lower_at(false, 0) == 1e18 && p.lower_at(true, 0) == 1e18, "nothing lent, or no target sent: nothing to wait for");
  }
  {  // the statistics: a frame for those that asked, none otherwise
    lendpace::StatsAsks<int> asks;
    int frames = 0;
    const auto step = [&] {
      if (!asks.any()) return std::vector<int>{};
      ++frames;
      return asks.take();
    };
    for (int i = 0; i < 1000; ++i) step();
    check(frames == 0, "red: a thousand steps nobody asked at make no frame");
    asks.add(1), asks.add(2), asks.add(1);
    check(step() == std::vector<int>{1, 2, 1} && frames == 1, "three asks: one frame, three answers");
    check(step().empty() && frames == 1, "then none again");
    std::thread reader([&] { for (int i = 0; i < 20000; ++i) asks.add(i); });
    std::vector<int> got;
    while (got.size() < 20000)
      for (const int c : step()) got.push_back(c);
    reader.join();
    bool each = step().empty();
    for (int i = 0; i < 20000; ++i) each = each && got[(size_t)i] == i;
    check(each, "asks beside the steps: every one answered, once");
  }
  std::printf("%s\n", fails ? "lend_pace_test FAILED" : "lend_pace_test passed");
  return fails ? 1 : 0;
}
