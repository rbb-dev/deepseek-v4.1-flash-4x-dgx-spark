// the prompts' last rows reach their places across four ranks
#include "model/group_tail.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int kRanks = 4, kMost = 16;
int rows_a_rank(int M) { return ((M + 3) / 4 + 7) & ~7; }  // model::detail::q_rows
}  // namespace

int main() {
  long cases = 0, wrong = 0, outside = 0;
  uint32_t seed = 1;
  const auto rnd = [&] { return seed = seed * 1664525u + 1013904223u, seed >> 8; };
  for (int S = 1; S <= kMost; ++S)
    for (int round = 0; round < 400; ++round) {
      std::vector<int> last(S);
      int M = 0;
      for (int k = 0; k < S; ++k) M += 1 + (int)(rnd() % (round % 2 ? 128 : 9)), last[k] = M - 1;
      const model::GroupTail t{rows_a_rank(M), rows_a_rank(S)};
      std::vector<std::vector<int>> out(kRanks, std::vector<int>(kRanks * t.to, -1)), in = out;
      for (int s = 0; s < kRanks; ++s)
        for (int k = 0; k < S; ++k)
          if (t.src(last[k]) == s) out[s][k] = last[k];
      for (int r = 0; r < kRanks; ++r)
        for (int s = 0; s < kRanks; ++s)
          for (int j = 0; j < t.to; ++j) in[r][s * t.to + j] = out[s][r * t.to + j];
      for (int k = 0; k < S; ++k) {
        const int r = t.dst(k), at = t.in_at(k, last[k]);
        ++cases;
        if (r < 0 || r >= kRanks || k >= kRanks * t.to || at < 0 || at >= kRanks * t.to || t.src(last[k]) >= kRanks) ++outside;
        else wrong += in[r][at] != last[k];
      }
    }
  std::printf("%s every row arrives where it is read (%ld of %ld wrong)\n", wrong ? "FAIL" : "ok  ", wrong, cases);
  std::printf("%s nothing outside the buffers (%ld)\n", outside ? "FAIL" : "ok  ", outside);
  return wrong || outside;
}
