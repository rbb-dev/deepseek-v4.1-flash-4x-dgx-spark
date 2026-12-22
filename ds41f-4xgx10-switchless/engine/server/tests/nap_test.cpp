// common/nap.h: the switch's text and the deadline's arithmetic on any machine; on a CPU with WFET, that a nap ends at a store to its
// word, at another core's signal, at its deadline, and at once when the word had moved. Naps may end early (the kernel's event stream,
// interrupts), so each case naps in the callers' loop and is judged by when its condition was seen.
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "common/nap.h"

static int fails = 0;
static void check(bool ok, const char* what) {
  std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
  fails += !ok;
}
[[maybe_unused]] static double now_us() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
[[maybe_unused]] static double median(std::vector<double> v) {
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

int main() {
  check(!nap::asked(nullptr) && !nap::asked("") && !nap::asked("0"), "unset, empty and 0 leave the waits as they were");
  check(nap::asked("1"), "1 asks for the naps");
  check(nap::ticks_at(1000000000, 50) == 50000 && nap::ticks_at(24000000, 50) == 1200, "50 us at 1 GHz and at 24 MHz");
  check(nap::ticks_at(0, 50) == 0, "a counter that says no rate gives no deadline");
#if defined(__aarch64__)
  if (!nap::available()) {
    std::printf("no WFET on this CPU: the naps were not run\n");
    std::ifstream f("/proc/cpuinfo");  // the kernel's own list, read another way
    const std::string s((std::istreambuf_iterator<char>(f)), {});
    check(s.find(" wfxt") == std::string::npos, "/proc/cpuinfo does not name wfxt either");
    return fails != 0;
  }
  constexpr unsigned kLong = 20000;  // us: longer than every case but the deadline's, so an end by the deadline shows
  alignas(64) static std::atomic<uint32_t> w32{0};
  alignas(64) static std::atomic<uint64_t> w64{0}, other{0};
  const auto* p32 = reinterpret_cast<const uint32_t*>(&w32);
  const auto* p64 = reinterpret_cast<const uint64_t*>(&w64);
  // the word had moved: no wait
  w32 = 7, w64 = 7;
  double t = now_us();
  for (int i = 0; i < 1000; ++i) nap::once(p32, 6u, kLong), nap::once(p64, uint64_t(6), kLong);
  check(now_us() - t < 5000, "a word that had moved is not waited for");
  // a store ends the nap: the time from the store to the waiter's reading of it
  for (int width : {32, 64}) {
    std::vector<double> lat;
    int naps = 0;
    for (int i = 0; i < 300; ++i) {
      w32 = 0, w64 = 0;
      std::atomic<double> at{0};
      std::thread th([&] {
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        at.store(now_us(), std::memory_order_relaxed);
        if (width == 32) w32.store(1, std::memory_order_release);
        else w64.store(1, std::memory_order_release);
      });
      while (width == 32 ? w32.load(std::memory_order_acquire) == 0 : w64.load(std::memory_order_acquire) == 0) {
        if (width == 32) nap::once(p32, 0u, kLong);
        else nap::once(p64, uint64_t(0), kLong);
        ++naps;
      }
      const double seen = now_us();
      th.join();
      lat.push_back(seen - at.load(std::memory_order_relaxed));
    }
    std::printf("a store to a %d-bit word is seen %.2f us after it (median of 300), %.1f naps a wait\n", width, median(lat), naps / 300.0);
    check(median(lat) < 10, "a store to the word ends the nap");
    check(naps < 300 * 100, "the waiter slept: it did not read in a loop");
  }
  // a signal ends a nap on another word
  {
    std::vector<double> lat;
    w32 = 0;
    for (int i = 0; i < 300; ++i) {
      other = 0;
      std::atomic<double> at{0};
      std::thread th([&] {
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        at.store(now_us(), std::memory_order_relaxed);
        other.store(1, std::memory_order_release);
        nap::signal();
      });
      while (other.load(std::memory_order_acquire) == 0) nap::once(p32, 0u, kLong);
      const double seen = now_us();
      th.join();
      lat.push_back(seen - at.load(std::memory_order_relaxed));
    }
    std::printf("a signal ends a nap on another word %.2f us after it (median of 300)\n", median(lat));
    check(median(lat) < 10, "a signal ends a nap on another word");
  }
  // nothing stores: the deadline ends it
  {
    w32 = 0;
    std::vector<double> d;
    for (int i = 0; i < 300; ++i) {
      t = now_us();
      nap::once(p32, 0u);
      d.push_back(now_us() - t);
    }
    std::sort(d.begin(), d.end());
    std::printf("a nap nothing ends: median %.1f us, longest %.1f us (deadline %u)\n", d[150], d.back(), nap::kMaxUs);
    check(d[150] > 5 && d[270] < nap::kMaxUs + 20, "the deadline ends a nap");
  }
#else
  std::printf("not aarch64: the naps were not run\n");
  check(!nap::on(), "no naps on another architecture");
#endif
  std::printf("nap_test: %d failed\n", fails);
  return fails != 0;
}
