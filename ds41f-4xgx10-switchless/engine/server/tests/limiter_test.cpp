// server/memlimit_client.h Limiter against a stand-in helper on a unix socket: the side thread raises the worker's limit to its idle
// line and what tenant 2 lends, and dsfront's MemoryHigh to --front-mib and S; when the engine stops (the Limiter is destroyed) both go
// back to their idle lines, so a stopped engine leaves no raised limit behind. Host only.
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "server/memlimit_client.h"
#include "server/tests/memlimit_helper.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
constexpr uint64_t MiB = 1ull << 20;
bool wait_for(const std::function<bool()>& ok, double s) {
  const auto t0 = std::chrono::steady_clock::now();
  while (!ok()) {
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > s) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return true;
}
}  // namespace

int main() {
  char dir[] = "/tmp/limiter_test.XXXXXX";
  if (!mkdtemp(dir)) return 2;
  Helper h(std::string(dir) + "/helper.sock");
  const uint64_t idle = 128 * MiB, front_base = 840 * MiB;
  {
    memlimit::Limiter l(h.path, idle, true, front_base);
    // tenant 2 lends 512 MiB; one held lease of 100 MiB of F + E: rank 0's slice S is 100 MiB
    l.want(512 * MiB, memlimit::Fe{100 * MiB, 100 * MiB, 100 * MiB, 100 * MiB});
    const memlimit::Node1Split s = memlimit::node1_split(512 * MiB, 100 * MiB, 100 * MiB, 100 * MiB, 100 * MiB);
    check(wait_for([&] { return h.w() == memlimit::page_up(idle + s.worker); }, 6.0),
          "the side thread raises the worker's limit to its idle line and what tenant 2 lends it (" + std::to_string(h.w() >> 20) + " MiB)");
    check(wait_for([&] { return h.f() == memlimit::page_up(front_base + s.s); }, 6.0),
          "and dsfront's MemoryHigh to --front-mib and S (" + std::to_string(h.f() >> 20) + " MiB)");
    // a new target wakes the side thread: it reads the helper at once, not at the end of its second (a helper that recovered is seen
    // before an ask waits on a stale "down")
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    int prompt = 0;
    for (int i = 0; i < 5; ++i) {
      const int r0 = h.r();
      l.want((uint64_t)(256 + 64 * i) * MiB, memlimit::Fe{});
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      prompt += h.r() > r0;
    }
    check(prompt >= 4, "a new target is read at once: " + std::to_string(prompt) + " of 5 within 150 ms");
  }  // the engine stops
  check(h.w() == memlimit::page_up(idle), "a stopped engine leaves the worker at its idle line (" + std::to_string(h.w() >> 20) + " MiB)");
  check(h.f() == memlimit::page_up(front_base), "and dsfront at --front-mib (" + std::to_string(h.f() >> 20) + " MiB)");
  {
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front_anon = 1200 * MiB + 123;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == memlimit::page_up(1200 * MiB + 123),
          "a stop with dsfront holding 1,200 MiB: its MemoryHigh at what it holds, not under it (" + std::to_string(h.f() >> 20) + " MiB)");
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front_anon = 300 * MiB;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == memlimit::page_up(front_base), "a stop with dsfront under --front-mib: back to --front-mib (" + std::to_string(h.f() >> 20) + " MiB)");
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front_anon = 1200 * MiB, h.front_current = 1300 * MiB;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == memlimit::page_up(1300 * MiB), "red: a stop with dsfront's memory.current at 1,300 MiB: its MemoryHigh at that, the counter the kernel holds it to (" +
                                                       std::to_string(h.f() >> 20) + " MiB)");
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front = 2000 * MiB, h.front_current = 3000 * MiB, h.front_max = 2048 * MiB;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == 2048 * MiB, "red: a floor past the helper's range (3,000 MiB, top 2,048): the line goes to the top, not left where it was (" +
                                   std::to_string(h.f() >> 20) + " MiB)");
  }
  {  // an image request right after another: the first one's limit is on its way down, so the second may not count on it
    const uint64_t lent = 178 * MiB;
    memlimit::Limiter l(h.path, idle, false, 0);
    auto cover = [&] { return l.applied_tenant().w; };
    auto hold = [&] { return l.applied_tenant().hold; };
    // the cover is never more than the limit in force, now or 300 ms on, until it reaches `to`
    auto safe_until = [&](uint64_t to) {
      bool safe = true;
      const bool got = wait_for([&] {
        const uint64_t c = cover();
        if (c && h.w() < idle + c) safe = false;
        return c == to;
      }, 3.0);
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      return got && safe && h.w() >= idle + to;
    };
    l.want(lent, memlimit::Fe{});
    check(cover() == 0 && safe_until(lent), "a raise: the lent bytes are covered once the limit is there");
    h.set_ms = 200;
    l.want(0, memlimit::Fe{});
    check(cover() == 0 && hold() == lent, "red: a lower that was sent covers nothing at once; the old limit is still held (tenant 2's shrink waits for it)");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    l.want(lent, memlimit::Fe{});
    check(cover() == 0, "red: the next request's raise covers nothing while the lower is being made");
    check(safe_until(lent), "red: and then no more than the limit in force, up to what it asked");
    h.set_ms = 0;
    auto holds = [&](uint64_t b) {
      std::lock_guard<std::mutex> lk(h.mu);
      h.worker_anon = b;
    };
    holds(idle + 100 * MiB);
    l.want(0, memlimit::Fe{});
    check(wait_for([&] { return hold() == 100 * MiB; }, 3.0) && cover() == 0, "red: a worker that still holds 100 MiB keeps its limit there, and none of it is covered");
    h.set_ms = 200;
    holds(0);  // the worker lets go: the side thread lowers the rest by itself at its next second
    const bool second = wait_for([&] { return h.w() == idle || hold() == 0; }, 3.0);
    l.want(60 * MiB, memlimit::Fe{});
    check(second && safe_until(60 * MiB), "red: an ask that comes as that second lower is made is covered only by the raise after it");
    h.set_ms = 0;
    holds(idle + 100 * MiB);
    l.want(40 * MiB, memlimit::Fe{});
    check(safe_until(40 * MiB), "a worker that holds more than the target: the target is covered (no ask waits for it to let go)");
    holds(0);
  }
  {  // rank 0: two lines, the worker's and dsfront's
    memlimit::Limiter l(h.path, idle, true, front_base);
    auto now = [&] { return l.applied_tenant(); };
    auto comes = [&](uint64_t w, uint64_t fe) { return wait_for([&] { return now().w == w * MiB && now().fe == fe * MiB; }, 3.0); };
    l.want(100 * MiB, memlimit::Fe{30 * MiB, 30 * MiB, 40 * MiB, 30 * MiB});
    check(comes(70, 30) && now().hold == 100 * MiB, "rank 0: the workers' part and the front's line, both together tenant 2's bytes");
    h.set_ms = 200;  // of the worker's limit
    l.want(100 * MiB, memlimit::Fe{10 * MiB, 10 * MiB, 80 * MiB, 10 * MiB});
    check(now().fe <= 10 * MiB && now().w <= 70 * MiB, "red: a front's line on its way down covers its target at most, the worker no more than before");
    bool safe = true;
    const bool done = wait_for([&] {
      const memlimit::Applied a = now();
      safe = safe && h.w() + h.f() <= idle + front_base + 100 * MiB && h.w() >= idle + a.w && h.f() >= front_base + a.fe;
      return a.w == 90 * MiB && a.fe == 10 * MiB;
    }, 3.0);
    check(done && safe, "red: the front's line comes down before the worker's limit rises into its bytes, never more than tenant 2's bytes together");
    l.want(20 * MiB, memlimit::Fe{10 * MiB, 10 * MiB, 10 * MiB, 10 * MiB});
    check(now().hold >= 100 * MiB, "red: on the way down the old limits still count");
    check(comes(10, 10) && wait_for([&] { return now().hold == 20 * MiB; }, 3.0), "and then the new ones");
    h.set_ms = 0;
  }
  {  // what counts while a set is on its way
    std::mutex mu;
    std::condition_variable cv;
    int parked = 0, let = 0;
    bool park = false;
    std::atomic<uint64_t> w{idle}, f{front_base}, most{0}, least{~0ull}, least_f{~0ull};
    const auto both = [&] { most = std::max(most.load(), w + f), least = std::min(least.load(), w.load()), least_f = std::min(least_f.load(), f.load()); };
    Helper s(std::string(dir) + "/way.sock", [&] {
      std::unique_lock<std::mutex> lk(mu);
      if (!park) return;
      const int me = ++parked;
      cv.notify_all();
      cv.wait(lk, [&] { return !park || let >= me; });
    }, [&](uint64_t v) { w = v, both(); }, [&](uint64_t v) { f = v, both(); });
    const auto next_set = [&](int n) {  // the n-th set since `hold` is on its way
      std::unique_lock<std::mutex> lk(mu);
      return cv.wait_for(lk, std::chrono::seconds(10), [&] { return parked >= n; });
    };
    const auto hold = [&](bool on) {
      std::lock_guard<std::mutex> lk(mu);
      park = on, parked = let = 0;
      cv.notify_all();
    };
    memlimit::Limiter l(s.path, idle, true, front_base);
    const auto fe = [](uint64_t b) { return memlimit::Fe{b * MiB, b * MiB, b * MiB, b * MiB}; };
    l.want(100 * MiB, fe(30));
    bool ok = wait_for([&] { return l.applied_tenant().fe == 30 * MiB && l.applied_tenant().w == 70 * MiB; }, 5.0);
    hold(true);
    l.want(100 * MiB, fe(10));
    ok = ok && next_set(1);
    l.want(100 * MiB, fe(30));
    check(ok && l.applied_tenant().fe <= 10 * MiB, "red: the front's line on its way down: a higher target sent after it is not covered yet");
    hold(false);
    ok = wait_for([&] { return l.applied_tenant().fe == 30 * MiB && l.applied_tenant().w == 70 * MiB && l.settled(); }, 5.0);
    most = 0;
    l.want(100 * MiB, fe(5));
    ok = ok && wait_for([&] { return l.applied_tenant().w == 95 * MiB && l.applied_tenant().fe == 5 * MiB; }, 5.0);
    l.want(100 * MiB, fe(40));
    ok = ok && wait_for([&] { return l.applied_tenant().w == 60 * MiB && l.applied_tenant().fe == 40 * MiB; }, 5.0);
    check(ok && most <= idle + front_base + 100 * MiB, "red: whichever line rises, the other is down first: never more than tenant 2's bytes together");
    l.want(100 * MiB, fe(30));
    ok = wait_for([&] { return l.applied_tenant().fe == 30 * MiB && l.applied_tenant().w == 70 * MiB && l.settled(); }, 5.0);
    hold(true);
    l.want(100 * MiB, fe(20));
    ok = ok && next_set(1);
    l.want(80 * MiB, fe(5));
    const uint64_t may = l.applied_tenant().w;
    least = ~0ull;
    hold(false);
    ok = ok && wait_for([&] { return l.applied_tenant().w == 75 * MiB && l.applied_tenant().fe == 5 * MiB && l.settled(); }, 5.0);
    check(ok && least >= idle + may, "red: the front's line comes down in two moves: the worker's limit never goes under what it covered meanwhile");
    l.want(100 * MiB, fe(30));
    ok = wait_for([&] { return l.applied_tenant().fe == 30 * MiB && l.applied_tenant().w == 70 * MiB && l.settled(); }, 5.0);
    hold(true);
    l.want(100 * MiB, fe(20));
    ok = ok && next_set(1);
    l.want(100 * MiB, fe(10));
    {
      std::lock_guard<std::mutex> lk(mu);
      let = 1;
    }
    cv.notify_all();
    ok = ok && next_set(2);  // the worker's
    l.want(100 * MiB, fe(20));
    const uint64_t may_fe = l.applied_tenant().fe;
    least_f = ~0ull;
    hold(false);
    ok = ok && wait_for([&] { return l.applied_tenant().w == 80 * MiB && l.applied_tenant().fe == 20 * MiB && l.settled(); }, 5.0);
    check(ok && may_fe == 20 * MiB && least_f >= front_base + may_fe, "red: the front's line never goes under what it covered while the worker's limit was set");
    hold(true);
    l.want(300 * MiB, fe(40));
    ok = ok && next_set(1);
    l.want(60 * MiB, fe(40));
    check(ok && l.applied_tenant().hold >= 300 * MiB, "red: a raise on its way counts, whatever is asked after it");
    hold(false);
    check(wait_for([&] { return l.applied_tenant().hold == 60 * MiB; }, 5.0), "... until it is lowered again");
  }
  {  // the tops of the helper's ranges
    Helper s(std::string(dir) + "/tops.sock");
    s.front_max = front_base + 200 * MiB, s.worker_max = 1000 * MiB;
    memlimit::Limiter l(s.path, idle, true, front_base);
    l.want(0, memlimit::Fe{});
    check(wait_for([&] { return l.applied_tenant().fe_top == 200 * MiB && l.applied_tenant().w_top == 1000 * MiB - idle; }, 3.0), "red: the tops are known before anything is asked");
    const int over = s.over();
    l.want(2000 * MiB, memlimit::Fe{500 * MiB, 0, 0, 500 * MiB, 600 * MiB});
    check(wait_for([&] { return l.applied_tenant().fe == 200 * MiB && l.applied_tenant().w == 1000 * MiB - idle; }, 3.0) && s.over() == over && s.f() == front_base + 200 * MiB,
          "red: a target over them goes to the tops, nothing past them is asked");
    check(!memlimit::is_down(l.applied_tenant().w), "red: and the helper is not down for it");
  }
  {  // dsfront's line refused for another reason than its range
    static std::atomic<double> clock{100.0};
    Helper s(std::string(dir) + "/line.sock");
    memlimit::Limiter l(s.path, idle, true, front_base, [] { return clock.load(); });
    const auto w = [&] { return l.applied_tenant().w; };
    const auto again = [&](const memlimit::Fe& fe) {
      const int r = s.r();
      l.want(200 * MiB, fe);
      return wait_for([&] { return s.r() > r && l.settled(); }, 5.0);
    };
    const memlimit::Fe high{140 * MiB, 140 * MiB, 140 * MiB, 140 * MiB}, low{10 * MiB, 10 * MiB, 10 * MiB, 10 * MiB};
    bool ok = again(low) && w() == 190 * MiB;
    s.refuse_front_raise = true;
    ok = ok && again(high);
    check(ok && w() == memlimit::kDown, "red: a raise of the front's line refused: the helper is down");
    s.refuse_front_raise = false;
    check(again(high) && w() == 60 * MiB && l.applied_tenant().fe == 140 * MiB, "red: and up again once it is made");
    s.refuse_front_lower = true;
    ok = again(low) && !memlimit::is_down(w());
    clock = 100 + memlimit::kDownS;
    check(ok && again(low) && w() == memlimit::kDownSilent, "red: its lowers refused for kDownS: down");
    s.refuse_front_lower = false;
    check(again(low) && w() == 190 * MiB, "... and up again once one is made");
  }
  {  // ranges that change while the engine runs
    static std::atomic<double> clock{100.0};
    Helper s(std::string(dir) + "/range.sock");
    s.front_max = front_base + 200 * MiB, s.worker_max = 1000 * MiB;
    memlimit::Limiter l(s.path, idle, true, front_base, [] { return clock.load(); });
    const auto tops = [&](uint64_t fe, uint64_t worker) {
      return wait_for([&] {
        l.want(0, memlimit::Fe{});
        return l.applied_tenant().fe_top == fe * MiB && l.applied_tenant().w_top == worker * MiB - idle;
      }, 3.0);
    };
    bool ok = tops(200, 1000);
    {
      std::lock_guard<std::mutex> lk(s.mu);
      s.front_max = front_base + 2868 * MiB, s.worker_max = 8192 * MiB;
    }
    clock = 161;
    check(ok && tops(2868, 8192), "red: a range widened under a running engine is known a minute on");
    const int over = s.over();
    for (int k = 0; k < 5; ++k) l.want(0, memlimit::Fe{}), wait_for([&] { return l.settled(); }, 3.0);
    check(s.over() == over, "... and not asked for at every read");
  }
  {
    for (const int every : {100, 40}) {
      Helper s(std::string(dir) + "/stream.sock");
      s.read_ms = 60;
      memlimit::Limiter l(s.path, idle, true, front_base);
      bool covered = false;
      for (int k = 0; k * every < 4000 && !covered; ++k) {
        const uint64_t fe = (uint64_t)(10 + k) * MiB;
        l.want(1024 * MiB, memlimit::Fe{fe, fe, fe, fe});
        std::this_thread::sleep_for(std::chrono::milliseconds(every));
        covered = l.applied_tenant().w >= 800 * MiB && l.applied_tenant().fe >= 10 * MiB;
      }
      check(covered, "red: a read of 60 ms and a new target every " + std::to_string(every) + " ms: the limits are set all the same");
    }
    Helper s(std::string(dir) + "/each.sock");
    std::atomic<memlimit::Limiter*> to{nullptr};
    std::atomic<int> k{0};
    s.on_read = [&] {
      if (memlimit::Limiter* l = to.load()) ++k, l->want((uint64_t)(100 + k) * MiB, memlimit::Fe{});
    };
    {
      memlimit::Limiter l(s.path, idle, false, 0);
      to = &l;
      l.want(100 * MiB, memlimit::Fe{});
      const bool ten = wait_for([&] { return k >= 10; }, 20.0);
      check(ten && s.w() >= idle + 105 * MiB, "red: and with a new target during every read");
      to = nullptr;
    }
  }
  {  // one lower refused, then a raise: the helper is not down
    static std::atomic<double> clock{100.0};
    Helper s(std::string(dir) + "/once.sock");
    memlimit::Limiter l(s.path, idle, false, 0, [] { return clock.load(); });
    l.want(178 * MiB, memlimit::Fe{});
    bool ok = wait_for([&] { return l.applied_tenant().w == 178 * MiB; }, 5.0);
    s.refuse_lower = true;
    l.want(100 * MiB, memlimit::Fe{});
    ok = ok && wait_for([&] { return l.settled(); }, 5.0);
    s.refuse_lower = false;
    l.want(300 * MiB, memlimit::Fe{});
    ok = ok && wait_for([&] { return l.applied_tenant().w == 300 * MiB; }, 5.0);
    clock = 200;
    const int r = s.r();
    l.want(300 * MiB, memlimit::Fe{});
    ok = ok && wait_for([&] { return s.r() > r && l.settled(); }, 5.0);
    check(ok && !memlimit::is_down(l.applied_tenant().w), "red: a lower refused once, a raise made after it: the helper is not down later");
  }
  {  // the engine's side of a gather never waits for the helper
    std::mutex mu;
    std::condition_variable cv;
    bool parked = false, go = false;
    Helper s(std::string(dir) + "/slow.sock", [&] {
      std::unique_lock<std::mutex> lk(mu);
      parked = true, cv.notify_all();
      cv.wait(lk, [&] { return go; });
    });
    memlimit::Limiter l(s.path, idle, true, front_base);
    l.want(64 * MiB, memlimit::Fe{});
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return parked; });
    }
    for (int k = 0; k < 40; ++k) l.want((uint64_t)(k % 16 < 8 ? 64 : 32) * MiB, memlimit::Fe{}), (void)l.applied_tenant();
    check(s.w() == 128 * MiB, "a helper that does not answer: 40 targets left and 40 readings taken meanwhile");
    {
      std::lock_guard<std::mutex> lk(mu);
      go = true;
    }
    cv.notify_all();
  }
  {  // a helper that refuses every lower: the rank covers nothing, and after kDownS it is down (its waiting asks are answered, not left)
    memlimit::Limiter l(h.path, idle, false, 0);
    l.want(178 * MiB, memlimit::Fe{});
    wait_for([&] { return l.applied_tenant().w == 178 * MiB; }, 3.0);
    h.refuse_lower = true;
    l.want(0, memlimit::Fe{});
    check(l.applied_tenant().w == 0, "red: a refused lower covers nothing");
    check(wait_for([&] { return memlimit::is_down(l.applied_tenant().w); }, memlimit::kDownS + 3.0), "red: lowers refused for kDownS: the rank is down");
    check(l.applied_tenant().hold == 178 * MiB, "red: and its limit still counts, where it was left");
    h.refuse_lower = false;
    check(wait_for([&] { return !memlimit::is_down(l.applied_tenant().w); }, 4.0), "and up again once a lower is made");
  }
  rmdir(dir);
  std::printf("limiter_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
