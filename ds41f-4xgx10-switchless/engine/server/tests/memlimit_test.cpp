// server/memlimit.h: the helper's lines, its read answer, the limits each borrower gets from
// tenant 2's bytes, and the lower rule (never under what the worker's cgroup holds). Host only.
#include <array>
#include <cstdio>

#include "../memlimit.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
constexpr uint64_t MiB = 1ull << 20;
}  // namespace

int main() {
  check(memlimit::set_line("worker", 512 * MiB) == "set worker 536870912\n" && memlimit::set_line("front", 840 * MiB) == "set front 880803840\n",
        "set lines: exactly 'set worker|front <bytes>'");
  check(memlimit::read_line() == "read\n", "the read line");
  const memlimit::Read r = memlimit::parse_read("ok worker_id=abc123def456 worker_limit=536870912 worker_max=536870912 worker_anon_shmem=104857600 front_high=880803840 front_cg_high=880803840");
  check(r.ok && r.worker_id == "abc123def456" && r.worker_limit == 512 * MiB && r.worker_anon_shmem == 100 * MiB && r.front_high == 840 * MiB,
        "the read answer's fields");
  check(r.front_anon_shmem == 0, "an answer with no front_anon_shmem (an older helper): 0, the stop sets --front-mib as before");
  check(memlimit::parse_read("ok front_high=880803840 front_cg_high=880803840 front_anon_shmem=1258291200").front_anon_shmem == 1200 * MiB,
        "the front's anon + shmem from the read answer (front_anon_shmem)");
  {
    const uint64_t base = 840 * MiB;
    const memlimit::Read all = memlimit::parse_read("ok front_high=1 front_current=1300000000 front_anon_shmem=1200000000");
    check(all.front_current == 1300000000ull, "the front's memory.current from the read answer (front_current)");
    check(memlimit::front_floor(base, all) == memlimit::page_up(1300000000ull), "red: the floor is memory.current (1,300,000,000), not anon + shmem");
    check(memlimit::front_floor(base, memlimit::parse_read("ok front_high=1 front_anon_shmem=1200000000")) == memlimit::page_up(1200000000ull),
          "an answer without front_current: anon + shmem");
    check(memlimit::front_floor(base, memlimit::parse_read("ok front_high=1")) == memlimit::page_up(base) &&
              memlimit::front_floor(base, memlimit::parse_read("err timeout")) == memlimit::page_up(base),
          "neither field, or no answer: --front-mib, as before");
    check(memlimit::front_floor(base, memlimit::parse_read("ok front_current=300000000")) == memlimit::page_up(base), "under --front-mib: --front-mib");
    check(memlimit::range_max("err out of range [134217728, 4294967296]") == 4294967296ull && memlimit::range_max("err timeout") == 0 &&
              memlimit::range_max("ok front 1") == 0,
          "red: a refusal for a line past the helper's range names its top (the stop sets that)");
  }
  check(!memlimit::parse_read("err timeout").ok && !memlimit::answer_ok("err below usage: anon+shmem 1") && memlimit::answer_ok("ok worker 536870912"),
        "an err answer is not ok");
  check(memlimit::worker_limit(32 * MiB, 1024 * MiB, 0, false) == 1056 * MiB, "ranks 1-3: the worker's limit is idle + T");
  check(memlimit::worker_limit(32 * MiB, 1024 * MiB, 100 * MiB, true) == 956 * MiB, "rank 0: idle + T - S");
  check(memlimit::worker_limit(32 * MiB, 1, 0, false) % memlimit::kPage == 0, "... rounded up to the page");
  check(memlimit::lower_to(64 * MiB, 100 * MiB) == 100 * MiB && memlimit::lower_to(200 * MiB, 100 * MiB) == 200 * MiB,
        "a lower never goes under the cgroup's anon + shmem");
  check(memlimit::node1_split(1000 * MiB, 50 * MiB, 30 * MiB, 200 * MiB, 20 * MiB).s == 50 * MiB,
        "S: the held leases' F + E and, while an ask waits for F + E, one largest of headroom (node1_split)");
  check(memlimit::over(1152 * MiB, 128 * MiB) == 1024 * MiB && memlimit::over(100 * MiB, 128 * MiB) == 0, "a limit gives what stands over its idle line, one under it nothing");
  // tenant 2 holds rank 0's headroom too: T covers the leases' F + E + W and one largest F + E (rank 0's worker gets T - S >= W)
  check(memlimit::tenant_want(1000 * MiB, 300 * MiB, true) == 1300 * MiB && memlimit::tenant_want(1000 * MiB, 300 * MiB, false) == 1000 * MiB,
        "tenant 2's want: the asks, plus one largest F + E while the helper limits rank 0's Spark");
  // a helper that answers no read for kDownS, or refuses a raise, is down: the server refuses what waits on it
  check(memlimit::down(10.0, 0.0, false) && !memlimit::down(3.0, 0.0, false) && memlimit::down(0.0, 0.0, true) && memlimit::kDownS == 5.0,
        "the helper is down after 5 s with no answered read, or at a refused raise");
  // the worker's idle line the engine assumes is the line the worker starts at and the helper floors at (pico-media.service)
  check(memlimit::kMediaIdleMibDefault == 128, "--media-idle-mib's default is the worker's 128 MiB start line");
  // a start during a burst first brings every worker's limit to its idle line and waits for it, then sizes the store:
  // settled when the read-back limit is at the idle line (page-rounded) and what the cgroup holds is under it
  check(memlimit::idle_settled(memlimit::parse_read("ok worker_id=a worker_limit=134217728 worker_max=134217728 worker_anon_shmem=104857600"), 128 * MiB),
        "a worker at its idle line holding less: settled");
  check(!memlimit::idle_settled(memlimit::parse_read("ok worker_id=a worker_limit=1073741824 worker_max=1073741824 worker_anon_shmem=104857600"), 128 * MiB),
        "a worker still at a lent limit: not settled");
  check(!memlimit::idle_settled(memlimit::parse_read("ok worker_id=a worker_limit=134217728 worker_max=134217728 worker_anon_shmem=900000000"), 128 * MiB),
        "a worker over its idle line in use: not settled");
  check(!memlimit::idle_settled(memlimit::parse_read("err timeout"), 128 * MiB), "no answer: not settled");
  {  // rank 0's S must not count the WAITING asks' F + E, which hold nothing, nor coverage be judged only as a sum: with T short of its
     // goal the worker would sit at its idle line under a granted W (its pixel call over its lease)
    const memlimit::Node1Split a = memlimit::node1_split(114 * MiB, 724 * MiB, 14 * MiB, 114 * MiB, 710 * MiB);  // A held (14 F+E, 100 W), B waits (710 F+E)
    check(a.worker >= 100 * MiB, "rank 0, T = what is held (114 MiB) while a 710 MiB ask waits: the worker part covers the held W (100 MiB)");
    check(a.s >= 14 * MiB && a.s + a.worker == 114 * MiB, "... S the held F + E, and both make T");
    const memlimit::Node1Split b = memlimit::node1_split(1534 * MiB, 724 * MiB, 14 * MiB, 114 * MiB, 710 * MiB);  // T at its goal: asks + one largest
    check(b.s >= 724 * MiB && b.worker >= 100 * MiB, "T at its goal: the waiting ask is covered, S holds its F + E, the worker its W");
    // what is held keeps its lines; at its goal a waiting ask fits
    uint64_t x = 88172645463325252ull;
    auto rnd = [&](uint64_t m) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return m ? x % m : 0; };
    int bad = 0;
    for (int i = 0; i < 20000; ++i) {
      const uint64_t largest = (1 + rnd(1434)) * MiB, hfe = rnd(1434) * MiB, hw = rnd(1434) * MiB, wfe = rnd(1 + largest / MiB) * MiB;
      const uint64_t xw = rnd(1434) * MiB, goal = memlimit::tenant_want(hfe + hw + wfe + xw, largest, true), t = i % 2 ? goal : hfe + hw + rnd(6000) * MiB;
      const memlimit::Node1Split s = memlimit::node1_split(t, hfe + wfe, hfe, hfe + hw, largest);
      const bool holds = s.s + s.worker == t && s.s >= hfe && s.worker >= hw, fits = s.s >= hfe + wfe && s.worker >= hw + xw;
      if ((!holds || (t >= goal && !fits)) && bad++ == 0)
        std::printf("  first: T %llu held F+E %llu W %llu, the ask F+E %llu W %llu: S %llu worker %llu\n", (unsigned long long)(t / MiB),
                    (unsigned long long)(hfe / MiB), (unsigned long long)(hw / MiB), (unsigned long long)(wfe / MiB), (unsigned long long)(xw / MiB),
                    (unsigned long long)(s.s / MiB), (unsigned long long)(s.worker / MiB));
    }
    check(bad == 0, "20,000 random splits: S and the worker's part make T, what is held keeps both its lines, and a T at its goal fits the ask that waits in both");
  }
  {  // several asks: one move of the two lines covers them all
    uint64_t x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&](uint64_t m) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return m ? x % m : 0; };
    int bad = 0;
    for (int i = 0; i < 20000; ++i) {
      uint64_t fe[2] = {0, 0}, w[2] = {0, 0}, largest = 0;  // held, waiting
      for (int k = 0, n = 1 + (int)rnd(8); k < n; ++k) {
        const uint64_t f = 1 + rnd(400 * MiB), v = rnd(400 * MiB), at = rnd(2);
        fe[at] += f, w[at] += v, largest = std::max(largest, f);
      }
      const uint64_t all = fe[0] + fe[1] + w[0] + w[1], held = memlimit::page_up(fe[0]) + memlimit::page_up(w[0]);
      const uint64_t t = i % 2 ? memlimit::page_up(memlimit::tenant_want(all, largest, true) + memlimit::kPage) : held + memlimit::page_up(rnd(3) ? rnd(all) : 0);
      const memlimit::Node1Split s = memlimit::node1_split(t, fe[0] + fe[1], fe[0], fe[0] + w[0], largest, all);
      if (s.s + s.worker != t || s.s < fe[0] || s.worker < w[0] || (i % 2 && (s.s < fe[0] + fe[1] || s.worker < w[0] + w[1]))) ++bad;
    }
    check(bad == 0, "red: 20,000 random books: both lines cover every ask that waits once tenant 2 holds them all, and what is held always");
  }
  {  // what a grant lets be held in T has both its lines
    int bad = 0;
    for (uint64_t k = 1; k < 4000; ++k) {
      const uint64_t fe = k * 7919, w = k * 104729, t = memlimit::page_up(fe + w) + (k % 2) * memlimit::kPage;
      const memlimit::Node1Split s = memlimit::node1_split(t, fe, fe, fe + w, fe, fe + w);
      bad += lease::Room(t).holds({fe, 0, w}) && (s.s < fe || s.worker < w);
    }
    check(bad == 0, "red: what fits tenant 2's bytes fits rank 0's two lines");
  }
  {  // tenant 2 gives its groups back once nothing is lent: the limits come down to what it should hold, the goal follows what they cover
    uint64_t have = 178 * MiB, hold = 178 * MiB;  // one group held after the last lease ended, every rank's limit still covering it
    for (int pass = 0; pass < 5; ++pass) {
      const memlimit::MediaSteer s = memlimit::media_steer(have, 0, true, hold);
      check(s.goal_mib >= memlimit::mib_up(std::min(have, hold)) || pass > 0, "a shrink goes no lower than any rank's limit still covers");
      hold = (uint64_t)s.limit_mib << 20;  // the helpers set the limits to the target; the next read reports them
      have = (uint64_t)s.goal_mib << 20;   // the tenant follows its goal
    }
    const std::string what = "no lease and the linger over: tenant 2 and every limit come down to nothing within a few passes (held " +
                             std::to_string(have >> 20) + " MiB, limits " + std::to_string(hold >> 20) + " MiB)";
    check(have == 0 && hold == 0, what.c_str());
    const memlimit::MediaSteer g = memlimit::media_steer(178 * MiB, 534 * MiB, true, 178 * MiB);
    check(g.goal_mib == 534 && g.limit_mib == 178, "a grow: the goal is the want, the limits cover what is held until the groups come");
  }
  check(memlimit::down_reread_due(true, true, 10.0, 9.7) && !memlimit::down_reread_due(true, true, 10.0, 9.9),
        "a down helper with asks waiting: the limits gathered again at most every 0.2 s, not every pass");
  check(!memlimit::down_reread_due(false, true, 10.0, 0) && !memlimit::down_reread_due(true, false, 10.0, 0), "and only while down with asks waiting");
  {  // the limits across their gathers (Pace)
    using memlimit::Applied;
    const auto fits = [](const lease::Room& r) { return r.all >= 100 && r.w >= 70 && r.fe >= 30; };
    const auto none = [](const lease::Room&) { return false; };
    const auto is = [](const lease::Room& r, uint64_t all, uint64_t w, uint64_t fe) { return r.all == all && r.w == w && r.fe == fe; };
    // rank 0, two that say more, one with no helper
    const auto all = [](uint64_t w, uint64_t fe, uint64_t hold) { return std::array<Applied, 4>{Applied{w, fe, hold}, Applied{w + 7, ~0ull, hold}, Applied{w, ~0ull, hold + 9}, Applied{}}; };
    memlimit::Pace p;
    check(is(p.lendable(150), 150, ~0ull, ~0ull), "no gather yet, or no helper: every byte held may be lent");
    check(p.due(0, true, false, 150, 150, none) && !p.due(0, false, false, 0, 0, none), "at work the first gather is due at once; with no lease and no bytes none is");
    p.next_at = 11;
    check(!p.answer(all(0, 0, 40).data(), 4, 10, {150, 0}, 150, fits) && p.w == 0 && p.fe == 0 && p.hold == 49 && p.next_at == 10.05 && p.reads() == 1, "the raise is sent: nothing covered yet, read back 50 ms on");
    check(!p.raise_due(150, fits) && !p.due(10.04, true, true, 150, 150, fits) && p.due(10.05, true, true, 150, 150, fits), "no second raise, the read-back at its time");
    p.answer(all(150, 0, 40).data(), 4, 10.05, {150, 0}, 150, fits);
    check(p.next_at == 10.15, "the front's line still short: twice as long");
    p.answer(all(120, 30, 150).data(), 4, 10.15, {150, 0}, 150, fits);
    check(is(p.lendable(150), 150, 120, 30) && fits(p.lendable(150)) && p.next_at == 11.15 && p.reads() == 0, "covered: the ask may be granted, the next gather in a second");
    check(!p.due(10.5, true, false, 150, 150, none) && p.due(10.5, true, false, 0, 150, none) && p.next_at == 10.5, "a lease ends: the lower goes out at once");
    p.answer(all(0, 0, 150ull << 20).data(), 4, 10.5, {0, 0}, 150, none);
    check(p.w == 0 && p.hold == (150ull << 20) + 9 && p.next_at == 10.55, "a lower is sent: it covers nothing, the old limits still count, read back 50 ms on");
    int reads = 1;
    double t = 10.55;
    for (; t < 20; t = p.next_at) p.answer(all(0, 0, 150ull << 20).data(), 4, t, {0, 0}, 150, none), ++reads;
    const std::string back = "one that does not come (the worker holds its memory): read back ever less often, once a second in the end (" + std::to_string(reads) + " in 9.5 s)";
    check(reads > 12 && reads < 26 && p.next_at - t < 1.01, back.c_str());
    p.answer(all(0, 0, 0).data(), 4, 11.15, {0, 0}, 150, none);
    check(p.next_at == 12.15, "made: the next gather in a second");
    check(p.raise_due(150, fits) && p.due(11.2, true, true, 0, 150, fits) && p.next_at == 11.2, "an ask that comes now sends its raise at once");
    check(!p.raise_due(80, fits) && !p.ask_due(12, 80, fits) && p.ask_due(12, 150, fits), "one that needs more groups waits for them, not for the limits");
    std::array<Applied, 4> bad = all(150, 150, 150);
    bad[2] = Applied{memlimit::kDown, ~0ull, 400};
    check(p.answer(bad.data(), 4, 20, {150, 0}, 150, fits) && p.down && p.down_rank == 2 && is(p.lendable(150), 150, 0, 0) && p.down_since == 20, "a refused raise: down, by the rank that says so");
    check(p.hold == 150, "red: what that rank's limit was left at holds no group back");
    bad[0].fe_top = 90, bad[3].w_top = 70;
    p.answer(bad.data(), 4, 20, {150, 0}, 150, fits);
    check(p.lendable(150).fe_top == 90 && p.lendable(150).w_top == 70 && p.bytes(150).fe_top == 90 && !p.bytes(150).ever({0, 0, 71}), "red: the lowest top of any rank's ranges counts");
    check(!p.due(20.1, true, false, 150, 150, fits) && p.due(20.2, true, true, 150, 150, fits) && !p.answer(bad.data(), 4, 20.2, {150, 0}, 150, fits), "down with an ask waiting: read again every 0.2 s");
    check(p.answer(all(150, 150, 150).data(), 4, 20.4, {150, 0}, 150, fits) && !p.down && is(p.lendable(150), 150, 150, 150), "up again");
  }
  {  // the helpers' down time: a silent helper went down kDownS before the reading that says so; a refused raise, at that reading
    memlimit::DownClock a, b;
    a.reading(true, true, 10.0);
    b.reading(true, false, 10.0);
    check(a.since == 10.0 - memlimit::kDownS && b.since == 10.0,
          "down since the helper's last answer (silent: kDownS before the reading), or the refused raise's reading");
    // a flapping helper (an answer now and then) keeps its down time: up again only after kUpSettle up readings in a row
    memlimit::DownClock f;
    f.reading(true, false, 10.0);
    f.reading(false, false, 11.0);
    f.reading(true, false, 12.0);
    f.reading(false, false, 13.0);
    f.reading(true, false, 16.0);
    check(f.since == 10.0, "a helper that flaps keeps the down time of its first down reading (an ask is refused 5 s after it)");
    f.reading(false, false, 17.0);
    f.reading(false, false, 18.0);
    check(f.since == 0, "two up readings in a row: up again");
  }
  {
    char m[160];
    std::snprintf(m, sizeof m, "an ask waiting only for the limits' read-back is read again 50 ms on: %.2f", memlimit::limits_next_at(10, true, 0));
    check(memlimit::limits_next_at(10, true, 0) == 10.05, m);
    check(memlimit::limits_next_at(10, false, 0) == 11 && memlimit::limits_next_at(10, false, 9) == 11, "no ask waits on the read-back: once a second, 11");
    const auto seen = [](double lat, int* gathers) {
      double t = 0;
      for (*gathers = 1; t < lat || *gathers == 1; ++*gathers) t = memlimit::limits_next_at(t, true, *gathers - 1);
      return t;
    };
    int n = 0;
    seen(60.0, &n);
    std::snprintf(m, sizeof m, "red: a read-back that lags for a minute (a tight store): at most 66 gathers, each a pause of the decoders: %d [1202]", n);
    check(n <= 66, m);
    for (const double lat : {0.02, 0.1, 0.3, 0.7, 1.2}) {
      const double at = seen(lat, &n);
      std::snprintf(m, sizeof m, "a raise that takes %.0f ms is seen %.0f ms after it was sent, %d gathers: within twice its time and 50 ms", 1e3 * lat, 1e3 * at, n);
      check(at <= 2 * lat + 0.0501 && at - lat <= 1.0001, m);
    }
  }
  std::printf("memlimit_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
