// How a decode run starts. The run before leaves each request
// the rows its last step chose: the next token and its drafts.
// The first step verifies at least kAlone of them.
// A reply without any gets them from a draft pass.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace runstart {

constexpr int kMost = 16;          // a request's rows of a shared step, at most
constexpr int kAlone = 8;          // of a step of its own; the longer ones have even numbers of rows
constexpr double kLater = .5;      // a row's price past kAlone, of the last one's below
constexpr double kSpareMs = 40.0;  // what of the gap stays free behind a first step
constexpr int kFresh = 4;          // a draft pass's rows for a reply, in a plan

struct Kept {
  int32_t pos0 = -1, rows = 0;  // rows 0: none; those chosen for pos0 were not taken
  int32_t tok[kMost] = {};
  // after a step that chose `n` rows at `pos`: the first of them,
  // when they follow the history's end (its last token `last`, at `end`)
  void take(int pos, int n, const int32_t* t, int end, int32_t last) {
    pos0 = pos, rows = 0;
    if (n < 1 || pos != end || t[0] != last) return;
    rows = std::min(n, kMost);
    std::copy(t, t + rows, tok);
  }
};

// The rows a request brings to a run at `pos` with `last`;
// 0: the run cannot start from kept rows.
// None chosen for `pos`: one row; chosen and not usable: none
inline int rows_of(const Kept& k, int pos, int32_t last, int pos_end, int most, bool alone = false) {
  if (pos >= pos_end) return 0;
  if (k.pos0 != pos) return 1;
  int r = std::min(k.rows, std::max(kAlone, std::min(most, pos_end - pos)));
  if (alone && r > kAlone) r -= r % 2;
  if (r < 1 || k.tok[0] != last || pos + r > pos_end) return 0;
  return r;
}
// A step of its own, ms by its rows; ms: those of 1 to kAlone
inline double alone_ms(const float* ms, int r) {
  return r <= kAlone ? ms[r - 1] : ms[kAlone - 1] + kLater * (r - kAlone) * (ms[kAlone - 1] - ms[kAlone - 2]);
}

// A step's price in a plan: never under the set one
inline double plan_price(double learned_ms, double set_ms) {
#ifdef PICO_LEARNED_ALONE  // test only
  return learned_ms;
#else
  return std::max(learned_ms, set_ms);
#endif
}
// A first step of n replies and `rows` rows; price(r): ms
template <class Price>
inline double first_ms(int n, int rows, Price price) {
#ifdef PICO_FIRST_FIXED  // test only
  return std::max(75.0, (double)price(n)) + price(rows) - price(n);
#else
  (void)n;
  return price(rows);
#endif
}
// What the gap must leave it
inline double need_ms(double first_ms) { return first_ms + kSpareMs; }
// What a read must: as much again for its own plan, or what was
// learned beyond the step (il::Edge)
inline double read_leaves_ms(double first_ms, double beyond_ms = 0) { return need_ms(first_ms) + std::max(kSpareMs, beyond_ms); }
inline bool in_gap(double silent_ms, double first_ms, double gap_ms) { return gap_ms <= 0 || silent_ms + need_ms(first_ms) <= gap_ms; }

// The kept rows of n replies, rows(k) reply k's; 0: one each.
// Those a step has no room for come off the longest sets.
// each: what every reply brings
template <class Rows>
inline int sum_of(int n, int most, Rows rows, int* each = nullptr) {
  int sum = 0;
  std::vector<int> x((size_t)n);
  for (int k = 0; k < n; ++k) {
    if (!(x[(size_t)k] = rows(k))) return 0;
    sum += x[(size_t)k];
  }
  for (; sum > most; --sum) {
    int& longest = *std::max_element(x.begin(), x.end());
    if (longest <= kAlone) return 0;
    --longest;
  }
  if (each) std::copy(x.begin(), x.end(), each);
  return sum == n ? 0 : sum;
}

// Whether that step fits the gap.
template <class Price>
inline bool fits(int n, int rows, Price price, double silent_ms, double gap_ms) {
  return in_gap(silent_ms, first_ms(n, rows, price), gap_ms);
}
// A run's first step: its rows (0: one a reply), its ms, the
// draft pass before it.
struct First {
  int rows = 0;
  double ms = 0, pass_ms = 0;
};
template <class Rows, class Price>
inline First first_step(int n, int most, Rows rows, Price price, double silent_ms, double gap_ms, int* each = nullptr) {
  const int sum = sum_of(n, most, rows, each);
  if (!sum || !fits(n, sum, price, silent_ms, gap_ms)) return {0, first_ms(n, n, price)};
  return {sum, first_ms(n, sum, price)};
}

// No rows chosen for `pos`, and room for a draft below pos_end
inline bool fresh(const Kept& k, int pos, int pos_end) { return k.pos0 != pos && pos + 2 <= pos_end; }
// The end of a lone run's rows: the last token's own row is one of them.
inline int rows_end(int64_t limit, int64_t pos0, int64_t max_new) { return (int)std::min(limit, pos0 + max_new + 1); }
// A draft pass for n replies, as the gap counts it
inline double pass_ms(int n) { return 3.75 + 0.375 * (n - 1); }
// The last of `from` to `most` rows up to which ok holds
template <class Ok>
inline int grown(int from, int most, Ok ok) {
  while (from < most && ok(from + 1)) ++from;
  return from;
}

// first_step as a plan counts it, with the pass for m of the
// replies when their drafts have room
template <class Rows, class Price>
inline First planned(int n, int m, int most, Rows rows, Price price, double silent_ms, double gap_ms) {
  const First kept = first_step(n, most, rows, price, silent_ms, gap_ms);
#ifdef PICO_PLAN_PLAIN  // test only
  return kept;
#endif
  int sum = 0;
  for (int k = 0; k < n; ++k) {
    const int r = rows(k);
    if (!r) return kept;
    sum += r;
  }
  const double pass = pass_ms(m);
  const int r = grown(sum, std::min(most, sum + (kFresh - 1) * m), [&](int x) { return fits(n, x, price, silent_ms + pass, gap_ms); });
  if (r <= sum) return kept;
  return {r, first_ms(n, r, price), pass};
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
