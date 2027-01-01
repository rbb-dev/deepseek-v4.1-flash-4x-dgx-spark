#pragma once
// which decoder replay row lies where, and whose it is
#include <algorithm>
#include <cstdint>

namespace model {

struct CedKept {
  static constexpr int kRows = 128;
  int pos[kRows], src[kRows];
  uint64_t whose[kRows];  // who_of the read that left the row
  int end = -1;  // where the last chunk ended
  static uint64_t who_of(int handle, int slot) { return (uint64_t)(uint32_t)handle << 32 | (uint32_t)slot; }
  void clear() { std::fill(pos, pos + kRows, -1); }
  // a chunk of M rows from a on begins
  void chunk(int a, int M, bool ced) {
    if (ced && a != end) clear();
    end = ced ? a + M : -1;
  }
  // it goes on after a pause; was: end as it left it
  void resumed(int was) {
    if (end != was) clear(), end = was;
  }
  // its last kRows rows are kept, rq rows a rank
  void keep(int a, int M, int rq, uint64_t who) {
    for (int q = std::max(a, a + M - kRows); q < a + M; ++q) pos[q % kRows] = q, src[q % kRows] = (q - a) / rq, whose[q % kRows] = who;
  }
  // the first position of the kRows before P that is not held for who; -1: all are
  int missing(int P, uint64_t who) const {
    for (int q = P - kRows; q < P; ++q)
      if (pos[q % kRows] != q || whose[q % kRows] != who) return q;
    return -1;
  }
};

}  // namespace model
