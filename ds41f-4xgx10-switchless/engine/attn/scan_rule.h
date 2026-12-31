// Whether a dense index scan is worth splitting over the ranks
// ratio: positions a key (1: with the pool's candidates)
// keys: the scanned keys of each group's sessions, summed
// row_keys: the same summed over the rows
// Split: a quarter a rank, then the candidates are exchanged
// Every rank sees the same positions and chooses alike
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define SCAN_RULE_HD __host__ __device__
#else
#define SCAN_RULE_HD
#endif

namespace attn::scanrule {
SCAN_RULE_HD constexpr bool split(int ratio, int64_t keys, int64_t row_keys, int rows) {
  const int64_t r = rows > 16 ? rows : 16;
  return ratio > 1 ? 16 * (5 * keys + 2 * row_keys) > 1200000 * r : 16 * (20 * keys + row_keys) > 3200000 * r;
}
}  // namespace attn::scanrule
