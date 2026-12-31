// The end of a prompt, kept for the same prompt sent again: Model::prompt_end_*.
// Host only; tests/restart_plan_test.cpp.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace keptend {

constexpr int kPrompts = 256;  // the latest ones

struct Mark {  // a conversation's
  int n = -1, row = -1;
  uint64_t serial = 0;
  float ablit = 0;
};

class Table {
  uint64_t owner_[kPrompts] = {}, last_ = 0;

 public:
  Mark take(int n, float ablit) {
    const int i = (int)(last_ % kPrompts);
    owner_[i] = ++last_;
    return {n, i, last_, ablit};
  }
  // The row of a prompt of n positions (-1: none)
  int row(const Mark& m, int n) const { return m.n == n && m.row >= 0 && owner_[m.row] == m.serial ? m.row : -1; }
};

// Whether a prompt's end can be kept; latest: no pass since
inline bool keeps(int n, int row, const std::vector<int>& snaps, bool latest = true) {
#ifdef PICO_KEPT_ANY  // test only
  latest = true;
#endif
  return latest && n >= 128 && row >= 0 && std::find(snaps.begin(), snaps.end(), n) != snaps.end();
}

}  // namespace keptend
