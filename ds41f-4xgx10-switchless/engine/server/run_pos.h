// A step's rows against those the host has for the reply, and
// its next position against the tokens it gave: a difference is
// logged, the reply goes on.
#pragma once
#include <cstdio>

namespace runpos {

constexpr long kLines = 20;  // a process logs so many, then one each time their number doubles
inline long g_off = 0;       // differences seen
inline long g_lost = 0;      // rows lost (row_held)

inline bool said(long n) { return n <= kLines || !(n & (n - 1)); }

inline bool step(int rank, int slot, int i, int pos, int rows, int taken, int next_pos, int want_pos, int want_rows) {
  if (pos == want_pos && rows == want_rows && next_pos == pos + taken) return true;
  if (!said(++g_off)) return false;
  std::printf("serve: POSITION OFF: rank %d, slot %d, step %d of its run: %d rows at %d, the host has %d at %d; %d taken, the next at %d (%ld so far)\n", rank, slot, i, rows, pos, want_rows, want_pos, taken,
              next_pos, g_off);
  std::fflush(stdout);
  return false;
}

// false if the restart at `pos` lost a row (the last step reached `to`)
inline bool row_held(int rank, int slot, int pos, int to) {
  if (pos % 2 == 0 || to < pos + 16) return true;
  if (!said(++g_lost)) return false;
  std::printf("serve: ROW LOST: rank %d, slot %d goes on at %d behind a step with rows up to %d (%ld so far)\n", rank, slot, pos, to, g_lost);
  std::fflush(stdout);
  return false;
}

}  // namespace runpos
