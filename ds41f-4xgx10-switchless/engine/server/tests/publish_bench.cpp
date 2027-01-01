// What STATS publishing costs a decode step on the host: the
// clock read and the look for an ask, and publish()'s part
// with no model behind it: the StatsFrame filled, copied and
// swapped under a mutex. ns a call and the share of a step.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include "common/frontend_protocol.h"
#include "server/lend_pace.h"

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  const int N = 20000000;
  lendpace::StatsAsks<int> asks;
  double last = 0;
  long yes = 0;
  const double t0 = now_s();
  for (int i = 0; i < N; ++i)
    last = now_s(), yes += asks.any() && last > 0;
  const double check_ns = (now_s() - t0) / N * 1e9;

  std::mutex mu;
  std::vector<char> stats;
  const int M = 2000000;
  volatile uint64_t sink = 0;
  const double t1 = now_s();
  for (int i = 0; i < M; ++i) {
    fe::StatsFrame sf{};
    sf.version = fe::kStatsVersion, sf.n_fields = fe::kStatsFields;
    uint64_t* f = &sf.pool_numbers;
    for (uint32_t k = 0; k < fe::kStatsFields; ++k) f[k] = (uint64_t)i + k;
    std::vector<char> frame(sizeof sf + 8);
    std::memcpy(frame.data() + 8, &sf, sizeof sf);
    std::lock_guard<std::mutex> l(mu);
    stats.swap(frame);
    sink += stats[16];
  }
  const double build_ns = (now_s() - t1) / M * 1e9;
  std::printf("a decode step nobody asked at: %.1f ns a call (%ld asks in %d calls)\n", check_ns, yes, N);
  std::printf("publish's host part (frame fill, copy, swap): %.0f ns a publish\n", build_ns);
  std::printf("at a 20 ms step: the check is %.5f %% of a step; a publish every 10 s adds %.7f %% of the time\n", check_ns / 20e6 * 100,
              build_ns / 10e9 * 100);
  std::printf("PASS publish_bench\n");
  return 0;
}
