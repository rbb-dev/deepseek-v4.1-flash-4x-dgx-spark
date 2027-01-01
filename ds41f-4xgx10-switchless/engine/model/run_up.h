// A prompt pass that begins before its first new row: the rows between fill the encoder's windows and store nothing (host only;
// tests/run_up_test.cpp).
#pragma once
#include <algorithm>

namespace model::runup {

struct Cut {
  int from = -1;  // the first row read: no key before it is looked at (-1: the rings hold the rows before the pass)
  int first = 0;  // the first new row: those before it store no entry
};

// Rows before the first new one after which each of `layers` layers has a true window of `window` rows (the row itself counted)
constexpr int rows(int layers, int window) { return layers * window; }

// The pass [a, a + M): the position its window buffer begins at, the lowest key a row looks at, its rows that store nothing
inline int base(const Cut& c, int a, int window) { return std::max({0, a - (window - 1), c.from}); }
inline int low(const Cut& c) { return std::max(0, c.from); }
inline int skip(const Cut& c, int a, int M) { return std::clamp(c.first - a, 0, M); }

// Why the pass cannot run (null: it can). ced: the encoder's layers alone; ends: the prompt's last pass, its replay behind it
inline const char* refused(const Cut& c, int a, int M, bool ced, bool ends, int window) {
  if (c.from < 0) return c.first > 0 ? "new rows named without the first row read" : nullptr;
  if (!ced) return "it goes through every layer";
  if (a < c.from) return "it begins before the first row read";
  if (c.first < c.from) return "its first new row is not read";
  if (c.first % 2) return "its first new row is odd";
  if (ends && a + M - c.first < window) return "its replay holds rows before the first new one";
  return nullptr;
}

}  // namespace model::runup
