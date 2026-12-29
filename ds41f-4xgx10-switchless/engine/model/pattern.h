// Record drafts: tables, lists and JSON go on by the pattern of their last records.
// Verified like the drafter's own. The idea: SmallTide and Cohorra (ds41-fast).
#pragma once
#include <cstdint>

#include "model/copy.h"
#include "model/number_ids.h"

namespace model::pattern {

constexpr int kBack = 4096;    // tokens looked back
constexpr int kMost = 8;       // drafts behind the drafter's
constexpr int kUnits = 4;      // units that must agree; a number is one
constexpr int kLongKey = 8;    // asked first
constexpr int kFound = 3;      // occurrences read on together
constexpr int kDigits = 15;    // of a number, at most
constexpr int kWindow = kBack + 64;  // and kMost more for the drafts
constexpr int kIdEnd = 40000;  // number ids are below it
constexpr float kLeast = .3f;  // the least chance that the drafter's drafts hold whole

// code[id] = 1000 x digits + value, 0: no number.
struct Numbers {
  int16_t code[kIdEnd];
  int32_t id[kNumbers];
};
inline void fill_numbers(Numbers& t) {
  for (int i = 0; i < kIdEnd; ++i) t.code[i] = 0;
  for (int i = 0; i < kNumbers; ++i) {
    const int digits = i < 10 ? 1 : i < 110 ? 2 : 3, value = i - (i < 10 ? 0 : i < 110 ? 10 : 110);
    t.id[i] = kNumberIds[i];
    t.code[kNumberIds[i]] = (int16_t)(1000 * digits + value);
  }
}
CPY_HD inline int code_of(const Numbers& t, int32_t id) { return id >= 0 && id < kIdEnd ? t.code[id] : 0; }

// A number read from tokens [i, end).
struct Number {
  int64_t value = 0;
  int digits = 0, end = 0;  // digits 0: too long
  bool zero = false;        // written with a zero in front
};
CPY_HD inline Number number_at(const int16_t* c, int N, int i) {
  Number n;
  n.zero = c[i] % 1000 < (c[i] >= 3000 ? 100 : c[i] >= 2000 ? 10 : 0);
  for (; i < N && c[i]; ++i) {
    const int d = c[i] / 1000;
    if (n.digits + d > kDigits) return Number{0, 0, i, false};
    n.value = n.value * (d == 1 ? 10 : d == 2 ? 100 : 1000) + c[i] % 1000;
    n.digits += d;
  }
  n.end = i;
  return n;
}
// The tokens and codes of a number of `digits` digits, at most `most`.
CPY_HD inline int write_number(const Numbers& t, int64_t v, int digits, int32_t* out, int16_t* code, int most) {
  int n = 0;
  for (int left = digits; left > 0 && n < most; ++n) {
    const int d = left < 3 ? left : 3;
    int64_t p = 1;
    for (int i = 0; i < left - d; ++i) p *= 10;
    const int x = (int)(v / p);
    out[n] = t.id[(d == 1 ? 0 : d == 2 ? 10 : 110) + x], code[n] = (int16_t)(1000 * d + x);
    v %= p;
    left -= d;
  }
  return n;
}
CPY_HD inline int digits_of(int64_t v) {
  int n = 1;
  while (v >= 10) v /= 10, ++n;
  return n;
}

// The last units of the window w[0 .. N), the last first: the token, or kNumber.
constexpr int32_t kNumber = -2;
struct Tail {
  int32_t unit[kLongKey];
  int n;  // up to an image position or the window's start
};
CPY_HD inline Tail tail_of(const int32_t* w, const int16_t* c, int N) {
  Tail t{};
  for (int b = N; t.n < kLongKey && b > 0 && (c[b - 1] || w[b - 1] >= 0); ++t.n) {
    t.unit[t.n] = c[b - 1] ? kNumber : w[b - 1];
    if (c[b - 1]) while (b > 0 && c[b - 1]) --b;
    else --b;
  }
  return t;
}
// How many units before p are the window's last.
CPY_HD inline int like(const Tail& t, const int32_t* w, const int16_t* c, int p) {
  if (t.unit[0] == kNumber && c[p]) return 0;  // inside a number
  int u = 0;
  for (int a = p; u < t.n && a > 0 && (c[a - 1] ? t.unit[u] == kNumber : t.unit[u] == w[a - 1]); ++u) {
    if (c[a - 1]) while (a > 0 && c[a - 1]) --a;
    else --a;
  }
  return u;
}
// The digits of the number that ends before e (0: none does).
CPY_HD inline int digits_before(const int16_t* c, int e) {
  int d = 0;
  for (; e > 0 && c[e - 1]; --e) d += c[e - 1] / 1000;
  return d;
}

// Reads on from the places found (at[0] the latest), over its own drafts too.
CPY_HD inline int read_on(const Numbers& t, int32_t* w, int16_t* c, int N, const int* at, int found) {
  if (found < 2 || digits_before(c, N) != digits_before(c, at[0])) return 0;  // a number not whole, or made longer by the drafter
  int q[kFound], n = 0, m = found < kFound ? found : kFound;
  for (int i = 0; i < m; ++i) q[i] = at[i];
  while (n < kMost && q[0] < N + n) {
    if (!c[q[0]]) {
      const int32_t x = w[q[0]];
      if (x < 0 || w[q[1]] != x) break;
      w[N + n] = x, c[N + n++] = 0;
      int k = 0;
      for (int i = 0; i < m; ++i)
        if (w[q[i]] == x) q[k++] = q[i] + 1;
      m = k;
      continue;
    }
    if (!c[q[1]]) break;
    const Number a = number_at(c, N + n, q[0]), b = number_at(c, N + n, q[1]);
    if (a.end >= N + n || !a.digits || !b.digits) break;
    int64_t v = a.value;
    int digits = a.digits;
    if (a.value != b.value || a.digits != b.digits) {
      if (m < 3 || !c[q[2]]) break;
      const Number z = number_at(c, N + n, q[2]);
      const int64_t d = a.value - b.value;
#ifndef PICO_PATTERN_ANY  // test only
      if (b.value - z.value != d) break;
#endif
      if (!z.digits || a.value + d < 0) break;
      v = a.value + d;
      const int need = digits_of(v);
      digits = a.zero && a.digits > need ? a.digits : need;
      if (digits > kDigits) break;
      q[2] = z.end;
    } else if (m == 3) {
      if (c[q[2]]) q[2] = number_at(c, N + n, q[2]).end;
      else m = 2;
    }
    q[0] = a.end, q[1] = b.end;
    n += write_number(t, v, digits, w + N + n, c + N + n, kMost - n);
  }
  if (n > 0 && n < kMost) w[N + n] = q[0] < N + n && w[q[0]] >= 0 ? w[q[0]] : w[N + n - 1];  // the filler: what the last record has there
  return n;
}
// The longer key's places if they go on, else the shorter key's.
CPY_HD inline int read_both(const Numbers& t, int32_t* w, int16_t* c, int N, int* longer, int nl, const int* at, int n) {
  if (nl == 2)
    for (int i = 0; i < n && nl < kFound; ++i)
      if (at[i] < longer[1]) longer[nl++] = at[i];
  const int k = read_on(t, w, c, N, longer, nl);
  return k ? k : read_on(t, w, c, N, at, n);
}
// The rule on the host; on the device: spec.cu k_spec_pattern.
inline int guess(const Numbers& t, int32_t* w, int16_t* c, int N) {
  int at[2][kFound], n[2] = {0, 0};
  const Tail tail = tail_of(w, c, N);
  if (tail.n < kUnits) return 0;
  for (int p = N - 1; p > 0 && p > N - kBack; --p) {
    const int u = like(tail, w, c, p);
    if (u >= kUnits && n[0] < kFound) at[0][n[0]++] = p;
    if (u >= kLongKey && n[1] < kFound) at[1][n[1]++] = p;
  }
  return read_both(t, w, c, N, at[1], n[1], at[0], n[0]);
}

struct Guess {
  int32_t pos, n;  // the drafts follow position pos (the bonus) and the drafter's block
  int32_t tok[kMost];
};

// ---- how far they are trusted, a unit each ----
struct Learn {
  float right, tried;
  int32_t end;      // the next step starts here: another start is another conversation
  int32_t base, n;  // the pending step: the drafter's drafts, then n of ours
  int32_t first;    // n 0: our first draft, not verified but scored (-1: none)
};
constexpr float kRight = 9.f, kTried = 10.f, kMemory = 64.f;
CPY_HD inline void learn(Learn& l, bool verify, int pos0, int count, int32_t bonus) {
  if (!verify || l.end != pos0 || !(l.tried > 0.f)) {
    l = Learn{kRight, kTried, pos0, 0, 0, -1};
    return;
  }
  const int held = count - 1 - l.base;
  if (l.n > 0 && held >= 0) l.right += (float)(held < l.n ? held : l.n), l.tried += (float)(held < l.n ? held + 1 : l.n);
  if (l.n == 0 && l.first >= 0 && held == 0) l.right += bonus == l.first ? 1.f : 0.f, l.tried += 1.f;
  if (l.tried > kMemory) l.right *= .5f, l.tried *= .5f;
  l.n = 0, l.first = -1;
}
// What a gate asks of a further draft (ops.h kGate*).
enum Gate { kThresh, kMarginal, kRatio };

// ---- a request alone ----
// Bodies for 1 .. kPlainRows rows, then 10, 12, 14 and 16. No row may be a pad.
constexpr int kPlainRows = 8, kSizes = 4;
constexpr float kLater = .5f;  // the price of a row past kPlainRows, in rows before it
CPY_HD constexpr int size_rows(int i) { return 10 + 2 * i; }
CPY_HD constexpr int size_of(int rows) { return (rows - 9) / 2; }  // of 9 .. 16 rows
CPY_HD constexpr int body_rows(int rows) { return rows <= kPlainRows ? rows : size_rows(size_of(rows)); }
// How many of our n drafts to verify behind the drafter's k. last: the chance that the k hold; e: 1 + their chances;
// ms: a step's time by its drafts, 0 .. most.
CPY_HD inline int choose(const Learn& l, int n, int k, int room, float last, float e, const float* ms, int most, Gate gate, float thresh) {
  const float each = l.right / l.tried;
  float p = last, sum = 0.f, best = 0.f;
  int take = 0;
  for (int j = 1; j <= n && k + j <= room; ++j) {
    p *= each, sum += p;
    const int rows = body_rows(1 + k + j);
    if (rows - 1 > room) continue;
    const int late = rows > kPlainRows ? rows - kPlainRows : 0;
    const float more = (float)(rows - late - 1 - k) + kLater * (float)late;  // rows, at the price of the first eight
    const float t = rows - 1 <= most ? ms[rows - 1] : ms[most] + kLater * (float)(rows - 1 - most) * (ms[most] - ms[most - 1]);
    const float gain = gate == kRatio ? (e + sum) / t - e / ms[k] : gate == kMarginal ? sum - thresh * (t - ms[k]) : sum - thresh * more;
    if (gain > best) best = gain, take = j;
  }
  return take;
}

// ---- a request in a shared step ----
// The chances of our n drafts behind the drafter's k; how many pass the entry's gate. The step's trims follow.
CPY_HD inline int offer(const Learn& l, int n, int k, int room, float last, const float* ms, int most, Gate gate, float thresh, float* out) {
  const float each = l.right / l.tried;
  float p = last;
  int j = 0;
  for (; j < n && k + j < room; ++j) {
    p *= each;
    const int d = k + j + 1 < most ? k + j + 1 : most;
    if (p < (gate == kThresh ? thresh : thresh * (ms[d] - ms[d - 1]))) break;
    out[j] = p;
  }
  return j;
}
}  // namespace model::pattern
