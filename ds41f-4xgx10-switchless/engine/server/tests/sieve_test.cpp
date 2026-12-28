// common/sieve.h against a model of the kernel's free memory. Host only.
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <vector>

#include "../../common/sieve.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  fails += !ok;
}
constexpr uint64_t GiB = 1ull << 30;
// Free memory in units of 1 GiB; small pieces are handed out first.
struct Kernel {
  int bad, good;
  std::vector<char> kind;  // of every block handed out, by its handle - 1
  void* take() {
    if (bad + good == 0) return nullptr;
    const bool b = bad > 0;
    --(b ? bad : good), kind.push_back(b);
    return reinterpret_cast<void*>(kind.size());
  }
  void give(void* p) { ++(kind[reinterpret_cast<size_t>(p) - 1] ? bad : good); }
};
// One start: how much of the weights and the fixed buffers stands on small pieces.
struct Start { int weights = 0, fixed = 0, store = 0, size = 0; };
Start start(int free, int bad, bool with) {
  Kernel k{bad, free - bad, {}};
  auto take = [&] { return k.take(); };
  auto give = [&](void* p) { k.give(p); };
  sieve::Sieve<decltype(take), decltype(give)> s(take, give);
  Start r;
  auto use = [&](int n) { int on = 0; for (int i = 0; i < n; ++i) { void* p = k.take(); if (!p) { check(false, "memory ran out"); return on; } on += k.kind[reinterpret_cast<size_t>(p) - 1]; } return on; };
  if (with) s.hold(sieve::blocks((uint64_t)free * GiB, 71 * GiB));
  r.weights = use(71);
  s.keep(sieve::kFirst);
  r.fixed = use(18);
  s.keep(0);
  r.size = k.bad + k.good;
  r.store = use(r.size);
  return r;
}
}  // namespace

int main() {
  const Start without = start(117, 13, false), with = start(117, 13, true), clean = start(117, 0, true);
  check(without.weights == 13, "without the sieve the weights stand on the small pieces");
  check(with.weights == 0 && with.fixed == 0, "with it neither the weights nor the fixed buffers do");
  check(with.store == 13 && with.size == without.size, "the store does, and is as large as without it");
  check(clean.weights == 0 && clean.store == 0 && clean.size == 117 - 71 - 18, "fresh memory: the same store");
  for (int free = 90; free <= 125; ++free) {
    const Start s = start(free, 13, true);
    check(s.weights + s.fixed == 0 || sieve::blocks((uint64_t)free * GiB, 71 * GiB) < 13, "red: less memory: the start fits, nothing stands on the small pieces");
  }
  check(sieve::blocks(117 * GiB, 71 * GiB) == 24 && sieve::blocks(200 * GiB, 71 * GiB) == 32, "what the weights and the spare leave, 32 blocks at most");
  check(sieve::blocks(93 * GiB, 71 * GiB) == 0 && sieve::blocks(20 * GiB, 71 * GiB) == 0, "too little memory: none");
  int given = 0, n = 0;
  auto take = [&]() -> void* { return n < 5 ? reinterpret_cast<void*>((size_t)++n) : nullptr; };
  auto give = [&](void*) { ++given; };
  {
    sieve::Sieve<decltype(take), decltype(give)> s(take, give);
    check(s.hold(9) == 5, "an allocation that fails ends the taking");
  }
  check(given == 5, "all blocks go back at the end");
  std::printf("sieve_test %s\n", fails ? "FAILED" : "passed");
  return fails != 0;
}
