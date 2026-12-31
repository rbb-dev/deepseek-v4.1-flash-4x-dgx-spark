// halves.h
#include "model/halves.h"
#include <cstdio>
#include <initializer_list>
int main() {
  int bad = 0, same = 0, cut = 0, early = 0, big = 0, whole = 0;
  const int cap = 8192;
  for (int M = 1; M <= 2 * cap + 200; ++M) {
    const int A = (M / 2 + 63) & ~63, B = M - A;  // cut in the middle, at a multiple of 64
    same += model::first_half(M, 0, cap) != (M >= 2624 && A <= cap && B <= cap ? A : 0);
    for (const int from : {model::kPairLeast, 2624, 3072, 3584, 4096}) {
      const int a = model::first_half(M, from, cap);
      early += a && M < from, whole += !a && M >= from && M <= 2 * cap;
      cut += a && (a % 64 || M - 2 * a > 1 || 2 * a - M > 126 || M - a < 1024);
      big += a && (a > cap || M - a > cap);
    }
  }
  auto check = [&](int n, const char* what) { bad += n != 0, std::printf("%s %s (%d)\n", n ? "FAIL" : "ok  ", what, n); };
  check(same, "nothing asked: from 2,624 rows, cut in the middle"), check(early, "none below the rows asked for"), check(whole, "every size from there on is cut");
  check(cut, "the halves are alike, the second has 1,024 rows at least"), check(big, "neither is more than its buffers hold");
  std::printf(bad ? "halves_test FAILED\n" : "halves_test passed\n");
  return bad != 0;
}
