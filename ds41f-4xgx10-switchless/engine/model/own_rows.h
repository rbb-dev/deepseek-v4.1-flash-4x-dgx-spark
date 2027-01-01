// What a rank needs of a prompt pass's token rows and Engram cells, and no more: the plans of two all-to-alls (host only, no GPU; tests/own_rows_test.cpp).
//
// Both kinds lie split over the ranks: a token's embedding with the rank whose quarter of the vocabulary holds it, an Engram cell with the rank whose part of the
// table holds it. A pass's rows are split otherwise: rank d calculates rows [d Q, (d + 1) Q). So rank k holds, for rank d, those of d's rows (or cells) that are
// its own, about a quarter of them. Every rank knows every token, and with it every count and place below.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace model::own {

constexpr int kWorld = 4;

// Token rows, a token that comes more than once in a rank's rows only once. part_of: a token's shard. send [kWorld][most]: the s-th token whose row rank `rank` sends
// to rank d, -1 behind the last. from [rows of rank]: row t's place among the rows received, k most + s. ids: all tokens lie in [0, ids). Returns most, the longest
// list of any pair of ranks: what each pair exchanges.
template <class PartOf>
int token_rows(const int32_t* tok, int M, int Q, int rank, int ids, PartOf part_of, int32_t* send, int32_t* from, int* crossing = nullptr) {
  if (crossing) *crossing = 0;
  std::vector<int32_t> place(ids), seen(ids, -1);  // of a token in rank d's lists; d
  std::vector<int32_t> list[kWorld];               // what this rank sends to d
  int n[kWorld][kWorld] = {}, most = 1;
  for (int i = 0; i < M; ++i) {
    const int t = tok[i], d = i / Q;
    if (seen[t] != d) {
      const int k = part_of(t);
      seen[t] = d, place[t] = n[k][d]++;
      if (k == rank) list[d].push_back(t);
      most = std::max(most, n[k][d]);
    }
    if (d == rank) from[i - d * Q] = place[t];
  }
  for (int t = 0; t < std::min(M - rank * Q, Q); ++t) from[t] += part_of(tok[rank * Q + t]) * most;
  if (crossing)
    for (int k = 0; k < kWorld; ++k)
      for (int d = 0; d < kWorld; ++d)
        if (k != d) *crossing += n[k][d];
  std::fill(send, send + (size_t)kWorld * most, -1);
  for (int d = 0; d < kWorld; ++d) std::copy(list[d].begin(), list[d].end(), send + (size_t)d * most);
  return most;
}

// The positions of a pass whose Engram rows differ. ids [M][width]: a position's cells, both layers'; positions of one rank's rows with the same ones (the same four
// tokens before them) have the same row, which is looked up, sent and multiplied once. Packs ids to the first position of each, in place; first [d]: where rank d's
// begin among them, first [kWorld] their number. row [rows of rank]: row t's among its own. Images' positions are all one row.
inline void distinct(uint32_t* ids, int M, int width, int Q, int rank, int32_t* row, int first[kWorld + 1]) {
  int bits = 4;
  while ((1 << bits) < 2 * Q) ++bits;
  std::vector<int32_t> table((size_t)1 << bits);
  int u = 0;
  for (int d = 0; d < kWorld; ++d) {
    first[d] = u;
    std::fill(table.begin(), table.end(), -1);
    for (int i = std::min(M, d * Q); i < std::min(M, (d + 1) * Q); ++i) {
      const uint32_t* a = ids + (size_t)i * width;
      uint64_t h = 0;
      for (int c = 0; c < width; ++c) h = (h ^ a[c]) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
      size_t at = h >> (64 - bits);
      while (table[at] >= 0 && std::memcmp(ids + (size_t)table[at] * width, a, width * 4)) at = (at + 1) & (table.size() - 1);
      if (table[at] < 0) {
        if (u != i) std::memcpy(ids + (size_t)u * width, a, width * 4);
        table[at] = u++;
      }
      if (d == rank) row[i - d * Q] = table[at] - first[d];
    }
  }
  first[kWorld] = u;
}

// Engram cells: rank k's lie packed in the order of the positions, `rec` bytes each, so what rank d needs of them is one stretch. bytes: the longest stretch of any
// pair, on whole 16 bytes: what each pair exchanges. at [d]: where rank `rank`'s stretch for rank d starts in its own cells, rounded down to 16 bytes. end: the
// last 16 bytes of its cells that may be read. rows [d]: the first position of rank d's among the distinct ones (above). off [its rows][cols]: where each cell of the
// rows of `rank` lies among the bytes received (rank k's from k bytes on).
struct Cells {
  size_t at[kWorld];
  size_t bytes, end;
};
inline Cells cells(const uint8_t* owner, const uint32_t* index, const int rows[kWorld + 1], int cols, int rec, int rank, uint32_t* off) {
  uint32_t first[kWorld][kWorld + 1] = {};  // rank k's cells at the positions before rank d's rows
  {
    uint32_t n[kWorld] = {};
    for (int d = 0; d < kWorld; ++d) {
      for (int k = 0; k < kWorld; ++k) first[k][d] = n[k];
      for (size_t i = (size_t)rows[d] * cols, e = (size_t)rows[d + 1] * cols; i < e; ++i) ++n[owner[i]];
    }
    for (int k = 0; k < kWorld; ++k) first[k][kWorld] = n[k];
  }
  Cells c{};
  c.bytes = 16;
  for (int k = 0; k < kWorld; ++k)
    for (int d = 0; d < kWorld; ++d) {
      const size_t lo = (size_t)first[k][d] * rec / 16 * 16, hi = ((size_t)first[k][d + 1] * rec + 15) / 16 * 16;
      if (first[k][d + 1] > first[k][d]) c.bytes = std::max(c.bytes, hi - lo);
      if (k == rank) c.at[d] = lo;
    }
  const size_t mine = ((size_t)first[rank][kWorld] * rec + 15) / 16 * 16;
  c.end = mine ? mine - 16 : 0;
  for (size_t b = (size_t)rows[rank] * cols, i = b, e = (size_t)rows[rank + 1] * cols; i < e; ++i) {
    const int k = owner[i];
    off[i - b] = (uint32_t)(k * c.bytes + (size_t)first[k][rank] * rec % 16 + (size_t)(index[i] - first[k][rank]) * rec);
  }
  return c;
}

}  // namespace model::own
