// What a shared step costs by its size, learned while serving from the steps' own GPU times, by trial. A step's gate weighs its least likely drafts against
// the time the larger step takes (spec_batch.h wide_step_price). Set prices are right for one clock, one build and one number of sessions. Watching the steps
// is not enough: a step that is small of itself has few sessions, one that was cut to that size keeps all of them and takes longer (40 rows of 16 sessions:
// 112.6 ms against 118.7, so a cut from 48 seemed to save 16 ms and saved 10). So of `every` steps two run one size off the gate's pick, chosen by a counter and
// not by what is in them, and only the difference to the steps left alone prices a size against the next. Which drafts a step verifies changes no token.
// Rank 0 takes in the times the run's loop reads in any case, a few additions a step on the host; the next run's command carries the prices to every rank
// (Cmd::price): no message, no wait and no work on the device of their own.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "model/spec_batch.h"

struct StepPrices {
  static constexpr int kB = model::ops::kPriceBodies, kClasses = 6, k16 = model::kDecodeRows - 1;  // k16: the body of 16 rows
  static constexpr int kMostS[kClasses] = {4, 6, 8, 12, 20, 32};                                    // a class's most sessions in a step
  static constexpr float kMost = 64.f;  // a mean is over about the last so many steps: it follows a change of the clock
  static constexpr float kSet = 3.f;    // the set price of a size against the next counts as so many trials
  static constexpr float kLo = .5f, kHi = 2.f;   // a learned difference stays within so many times the set one: no stalled step can price a size out
  static constexpr int kLearn = 8, kServe = 32;  // trials: 2 of so many steps while a class is new, and later
  struct Mean {
    float m = 0.f, n = 0.f;
    void add(float t) { n = std::min(n + 1.f, kMost), m += (t - m) / n; }
  };
  struct Step {  // one step (DSGB10_STEP_LOG=1)
    int16_t S, from, pick, rows, emitted;
    float ms;
  };
  bool on = true, log = false;
  int trial = -1;  // DSGB10_STEP_TRIAL: every()'s answer (tests)
  float set[kB] = {};                   // the set prices
  Mean left[kClasses][kB];              // steps left at the pick
  Mean cut[kClasses][kB];               // of them, those that had more rows to give
  Mean diff[kClasses][kB];              // a body over the next smaller one, each trial against the steps left alone about then
  float given[kClasses][kB] = {};       // DSGB10_STEP_PRICES
  unsigned trials[kClasses] = {}, told[kClasses] = {};  // a class's trials so far; when it was last worth a line in the log
  std::vector<Step> steps;

  static int cls(int S) {
    int c = 0;
    while (c < kClasses - 1 && S > kMostS[c]) ++c;
    return c;
  }
  static int rows(int b) { return b < model::kDecodeRows ? b + 1 : model::ops::wide_bucket_rows(b - model::kDecodeRows); }
  void init(const float* wcost) {  // ops.h StepIn::wcost
    const float none[4] = {};
    for (int b = 0; b < kB; ++b) set[b] = model::ops::wide_step_price(wcost, none, 0, rows(b));
  }
  // Measured over set, by the size picked most (0: too little seen); that size
  float scale(int c, int* at = nullptr) const {
    int a = k16;
    for (int b = k16; b < kB; ++b)
      if (left[c][b].n > left[c][a].n) a = b;
    if (at) *at = a;
    return left[c][a].n >= 4.f && set[a] > 0.f ? left[c][a].m / set[a] : 0.f;
  }
  float set_step(int b) const { return std::max(set[b] - set[b - 1], .01f * set[b]); }
  // A step of S sessions and R rows, the gate's pick for it (SampleOut::trim_*) and its GPU time
  void add(int S, int R, int from, int pick, float t) {
    if (S < 2 || R < S || R > rows(kB - 1) || pick < model::kDecodeRows || from <= model::kDecodeRows || !std::isfinite(t) || t <= 0.f) return;
    const int c = cls(S), b = model::ops::spec_body(R), p = model::ops::spec_body(pick);
    const float k = scale(c);
    const float ref = set[b] * (k > 0.f ? k : 1.f), lo = k > 0.f ? .67f : .5f, hi = k > 0.f ? 1.5f : 2.f;  // wider while the class has no level of its own
    t = std::min(std::max(t, lo * ref), hi * ref);  // a step beside other work of the GPU
    if (b == p) {
      for (int i = k16; i < kB; ++i)
        if (i != p) left[c][i].n *= 1.f - 1.f / kMost;  // the size picked most of late is the anchor
      left[c][p].add(t);
      if (model::ops::spec_body(from) > p) cut[c][p].add(t);
    } else if (b == p - 1 && left[c][p].n >= 3.f) tried(c, p, left[c][p].m - t, k);
    else if (b == p + 1 && cut[c][p].n >= 3.f) tried(c, p + 1, t - cut[c][p].m, k);
  }
  void tried(int c, int b, float d, float k) {
    ++trials[c];
    if (k > 0.f) diff[c][b].add(std::min(std::max(d, 0.f), 2.f * kHi * k * set_step(b)));
  }
  int seen(int c) const {
    float n = 0.f;
    for (int b = k16 + 1; b < kB; ++b) n += diff[c][b].n;
    return (int)n;
  }
  int every(int S) const { return !on || S < 2 ? 0 : trial >= 0 ? trial : seen(cls(S)) < 48 ? kLearn : kServe; }
  // Step number `tick` of the engine's shared steps: is it a trial (StepIn::nudge)? An odd period, so that two groups taking turns both get theirs
  static int nudge(uint64_t tick, int every) {
    if (every < 4) return 0;
    const int p = every | 1, i = (int)(tick % p);
    return i == 1 ? -1 : i == 1 + p / 2 ? 1 : 0;
  }
  // The prices for steps of S sessions; false (p[0] 0): too little tried yet, the set ones hold
  bool fill(int S, float* p) const {
    std::fill(p, p + kB, 0.f);
    if (!on || S < 2) return false;
    const int c = cls(S);
    if (given[c][0] > 0.f) return std::copy(given[c], given[c] + kB, p), true;
    int a;
    const float k = scale(c, &a);  // the size picked most: its own time is the anchor, the others follow by the differences
    if (seen(c) < 12 || !(k > 0.f)) return false;
    auto step = [&](int b) {
      const float d = k * set_step(b), &n = diff[c][b].n;
      return std::min(std::max((n * diff[c][b].m + kSet * d) / (n + kSet), kLo * d), kHi * d);
    };
    p[a] = left[c][a].m;
    for (int b = a + 1; b < kB; ++b) p[b] = p[b - 1] + step(b);
    for (int b = a; b > k16; --b) p[b - 1] = std::max(p[b] - step(b), .25f * p[a]);
    for (int b = k16; b > 0; --b) p[b - 1] = p[k16] * set[b - 1] / set[k16];  // no trim that reads them goes below 16 rows
    return true;
  }
  // "sessions:rows=ms,rows=ms/sessions:..", as print writes it: the prices of those classes as they are (tests)
  bool load(const char* e) {
    while (e && *e) {
      int S = 0, k = 0, last = -1;
      if (std::sscanf(e, "%d:%n", &S, &k) != 1 || !k || S < 2 || S > kMostS[kClasses - 1]) return false;
      float* const g = given[cls(S)];
      for (e += k; *e && *e != '/'; e += *e == ',') {
        int R = 0;
        float t = 0.f;
        if (std::sscanf(e, "%d=%f%n", &R, &t, &k) != 2 || R < 1 || R > rows(kB - 1) || !(t > 0.f)) return false;
        const int b = model::ops::spec_body(R);
        if (b <= last) return false;
        for (int i = last + 1; i <= b; ++i) g[i] = last < 0 ? t * set[i] / set[b] : g[last] + (t - g[last]) * (float)(i - last) / (float)(b - last);
        last = b, e += k;
        if (*e && *e != ',' && *e != '/') return false;
      }
      if (last < 0) return false;
      for (int i = last + 1; i < kB; ++i) g[i] = g[last] * set[i] / set[last];
      e += *e == '/';
    }
    return true;
  }
  // Worth a line: a class's first prices, then each time its trials have doubled
  bool news(int S) {
    const int c = cls(S);
    if (trials[c] < std::max(12u, 2 * told[c])) return false;
    return told[c] = trials[c], true;
  }
  void print(const char* what) const {
    std::printf("%s ", what);
    const char* sep = "";
    float p[kB];
    for (int c = 0; c < kClasses; ++c)
      if (fill(kMostS[c], p)) {
        std::printf("%s%d:", sep, kMostS[c]);
        for (int b = k16; b < kB; ++b) std::printf(b > k16 ? ",%d=%.1f" : "%d=%.1f", rows(b), p[b]);
        sep = "/";
      }
    std::printf("\n");
    for (int c = 0; c < kClasses; ++c)
      for (int b = k16; b < kB; ++b)
        if (left[c][b].n + diff[c][b].n > 0.f)
          std::printf("  up to %d sessions, %d rows: %.1f ms (%.0f steps left at the pick), %.1f of them cut to it (%.0f); %.1f ms over the next smaller size (%.0f trials)\n", kMostS[c], rows(b), left[c][b].m,
                      left[c][b].n, cut[c][b].m, cut[c][b].n, diff[c][b].m, diff[c][b].n);
    for (const Step& s : steps) std::printf("step %d %d %d %d %d %.2f\n", s.S, s.from, s.pick, s.rows, s.emitted, s.ms);
  }
};
