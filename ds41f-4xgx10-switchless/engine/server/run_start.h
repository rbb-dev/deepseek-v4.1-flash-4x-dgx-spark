// How a decode run starts. The run before leaves each request
// the rows its last step chose: the next token and its drafts.
// The first step verifies them, whole or not at all: a draft
// proposed and not verified counts as a wrong one.
// A reply without any gets them from a draft pass.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace runstart {

constexpr int kMost = 16;          // a request's rows of a shared step, at most
constexpr int kAlone = 8;          // of a step of its own; a longer one is a long copy's
constexpr double kSlack = 1.5;     // the first step's estimate counts as so much
constexpr double kSpareMs = 20.0;  // and so much of the gap stays free

struct Kept {
  int32_t pos0 = -1, rows = 0;  // rows 0: none; those chosen for pos0 were not taken
  int32_t tok[kMost] = {};
  // after a step that chose `n` rows at `pos`: kept when they
  // follow the history's end (its last token `last`, at `end`)
  void take(int pos, int n, const int32_t* t, int end, int32_t last, int most) {
    pos0 = pos, rows = 0;
    if (n < 1 || n > std::min(most, kMost) || pos != end || t[0] != last) return;
    rows = n;
    std::copy(t, t + n, tok);
  }
};

// The rows a request brings to a run at `pos` with `last`;
// 0: the run cannot start from kept rows.
// None chosen for `pos`: one row; chosen and not usable: none
inline int rows_of(const Kept& k, int pos, int32_t last, int pos_end, int most) {
  if (pos >= pos_end) return 0;
  if (k.pos0 != pos) return 1;
  if (k.rows < 1 || k.rows > most || k.tok[0] != last || pos + k.rows > pos_end) return 0;
  return k.rows;
}

// The first step from kept rows ends within the decoders' gap:
// silent_ms so far, first_ms the step, more_ms the kept rows'
inline bool in_gap(double silent_ms, double first_ms, double more_ms, double gap_ms) {
  return gap_ms <= 0 || silent_ms + kSlack * (first_ms + std::max(0.0, more_ms)) + kSpareMs <= gap_ms;
}

// The kept rows of n replies, rows(k) reply k's; 0: one each
template <class Rows>
inline int sum_of(int n, int most, Rows rows) {
  int sum = 0;
  for (int k = 0; k < n; ++k) {
    const int r = rows(k);
    if (!r) return 0;
    sum += r;
  }
  return sum == n || sum > most ? 0 : sum;
}

// Whether that step fits the gap; price(r): ms.
template <class Price>
inline bool fits(int n, int rows, Price price, double first_ms, double silent_ms, double gap_ms) {
  return in_gap(silent_ms, std::max<double>(first_ms, price(n)), price(rows) - price(n), gap_ms);
}
// A run's first step: its rows (0: one a reply), their ms.
struct First {
  int rows = 0;
  double more_ms = 0;
};
template <class Rows, class Price>
inline First first_step(int n, int most, Rows rows, Price price, double first_ms, double silent_ms, double gap_ms) {
  const int sum = sum_of(n, most, rows);
  if (!sum || !fits(n, sum, price, first_ms, silent_ms, gap_ms)) return {};
  return {sum, (double)price(sum) - price(n)};
}

// No rows chosen for `pos`, and room for a draft below pos_end
inline bool fresh(const Kept& k, int pos, int pos_end) { return k.pos0 != pos && pos + 2 <= pos_end; }
// A draft pass for n replies, as the gap counts it
inline double pass_ms(int n) { return kSlack * (2.5 + 0.25 * (n - 1)); }
// The last of `from` to `most` rows up to which ok holds
template <class Ok>
inline int grown(int from, int most, Ok ok) {
  while (from < most && ok(from + 1)) ++from;
  return from;
}

// DSGB10_KEEP_ROWS=0: every run starts with one row each
inline bool on_from(const char* e) { return !(e && std::strcmp(e, "0") == 0); }
inline bool on() {
  static const bool v = on_from(std::getenv("DSGB10_KEEP_ROWS"));
  return v;
}

// Whether a run may start from kept rows; steps 0: no count.
inline bool may_start(int steps, bool window) {
#ifdef PICO_WINDOW_PLAIN  // test only
  if (window) return false;
#endif
  return on() && (window || steps != 1);
}

}  // namespace runstart
