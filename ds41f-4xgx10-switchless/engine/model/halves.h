#pragma once
// From how many rows on a piece runs as two halves, and its
// cut (prefill_two.cu): the same row on every rank
namespace model {
constexpr int kPairFrom = 2624, kHalfRows = 1024, kPairLeast = 2 * kHalfRows + 64;  // kPairLeast: from here on every size can be cut
// from: 0, kPairFrom.
constexpr bool pair_at(int M, int from) { return M >= (from ? from : kPairFrom); }
// The first half's rows; 0: one pass. cap: a half's most rows
constexpr int first_half(int M, int from, int cap) {
  const int A = (M / 2 + 63) & ~63, B = M - A;
  return !pair_at(M, from) || A > cap || B > cap || B < kHalfRows ? 0 : A;
}
}  // namespace model
