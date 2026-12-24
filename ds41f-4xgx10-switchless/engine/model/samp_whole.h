// A truncated row (top-p / top-k) whose cut the exchanged candidates do not reach (sample.cu, tests/samp_rule_test.cpp).
//
// Each rank sends its best kCand logits of a row at most, so the union is known to be the row's best tokens only down to `tx`, the
// largest logit any rank left out. Three cases, in this order:
//   trunc_settled   the cut lies among the known tokens: the walk over the union is the exact rule
//   trunc_certain   the cut does not, but no token left out can change which token is drawn: the drawn token is known all the same
//   whole_draw      neither: the ranks exchange the whole row, and each draws from it
// The first two run on one thread over the union. whole_draw runs over a `Row`, which gives it
//   each(f)        f(logit, id) for this thread's share of the row's tokens, NaN left out (the host: all of them)
//   sum(v)         v summed over the threads
//   best(v, id)    the first in samp_better's order over the threads
//   clear()        kWholeBins empty bins, shared by the threads; add(b, w) puts w into bin b
//   find(x, down)  the first bin, from the last one down or from the first one up, at which the running sum reaches x
// so the device (1,024 threads of one block) and the host run one code. Its sums are integers (a token's weight in units of 2^-40 of
// the best token's): they do not depend on the order of addition, so every rank draws the same token.
#pragma once
#include <climits>
#include <cstring>

#include "model/samp_rule.h"

namespace model::ops {

// The walk over the union is exact: `keep` tokens kept of the sorted union, `exact` of it known to be the row's best, `cum` the share
// of the kept tokens. With a top-k the shares are of the top k, so all k must be known.
SAMP_HD inline bool trunc_settled(int keep, int exact, float cum, int top_k, float top_p) {
  return keep <= exact && (top_k > 0 ? top_k <= exact : cum >= top_p);
}

// Room for the rounding of the float sums below (at most 256 + 160 additions of each share): a decision closer than this is left open.
constexpr float kTruncSlack = 5e-5f;

// The sum of the kept tokens lies in [lo, hi] (weights relative to the best token's).
struct KeptSum {
  float lo, hi;
};
// The bounds of the top k's sum: uv[0 .. exact) the row's best tokens, sorted; wt: no other token weighs more; Z: the whole row's sum
SAMP_HD inline KeptSum topk_sum(const float* uv, int exact, float wt, float Z, int top_k, float invT) {
  if (top_k <= 0) return {Z, Z};
  const int n = top_k < exact ? top_k : exact;
  float s = 0.f;
  for (int i = 0; i < n; ++i) s += expf((uv[i] - uv[0]) * invT);
  if (top_k <= exact) return {s, s};
  const float more = s + (float)(top_k - exact) * wt;
  return {s < Z ? s : Z, more < Z ? more : Z};
}

// The token a draw by the walk (one uniform u over the kept tokens' sum) takes, as an index into uv, when the tokens left out cannot
// change it; -1: they can. The kept sum is known within one token's weight, and the walk's target u * sum within as much: when both
// ends of it fall on one known token, that token is drawn.
SAMP_HD inline int trunc_certain(const float* uv, int exact, float tx, float Z, int top_k, float top_p, float invT, float u) {
  if (exact < 1) return -1;
  const float wt = expf((tx - uv[0]) * invT);
  const KeptSum norm = topk_sum(uv, exact, wt, Z, top_k, invT);
  KeptSum kept = norm;
  if (top_p < 1.f) {  // the shortest prefix that holds top_p of norm: its sum passes top_p * norm by less than its last token
    const float xlo = top_p * norm.lo * (1.f - kTruncSlack), xhi = top_p * norm.hi * (1.f + kTruncSlack);
    const int n = top_k > 0 && top_k < exact ? top_k : exact;
    float cum = 0.f, lo = -1.f, hi = -1.f;
    for (int i = 0; i < n && hi < 0.f; ++i) {
      cum += expf((uv[i] - uv[0]) * invT);
      if (lo < 0.f && cum >= xlo) lo = cum;
      if (cum >= xhi) hi = cum;
    }
    kept.lo = lo < 0.f ? xlo : lo;
    kept.hi = hi < 0.f ? xhi + wt : hi;
    if (kept.hi > norm.hi) kept.hi = norm.hi;
  }
  const float tlo = u * kept.lo * (1.f - kTruncSlack), thi = u * kept.hi * (1.f + kTruncSlack);
  float cum = 0.f;
  int first = -1;
  for (int i = 0; i < exact; ++i) {
    cum += expf((uv[i] - uv[0]) * invT);
    if (first < 0 && cum > tlo) first = i;
    if (cum > thi) return first == i ? i : -1;
  }
  return -1;
}

// The same on the Gumbel path: (gi) the Gumbel-max winner over the whole vocabulary. When it is surely kept it wins among the kept
// tokens too: a known token with less than top_p of the sum before it, and within the top k.
SAMP_HD inline int trunc_certain_gumbel(const float* uv, const int* ui, int exact, float tx, float Z, int top_k, float top_p, float invT,
                                        int gi) {
  if (exact < 1) return -1;
  const float need = top_p * topk_sum(uv, exact, expf((tx - uv[0]) * invT), Z, top_k, invT).lo * (1.f - kTruncSlack);
  float cum = 0.f;
  for (int i = 0; i < exact && (top_k <= 0 || i < top_k); ++i) {
    if (top_p < 1.f && cum >= need) return -1;
    if (ui[i] == gi) return i;
    cum += expf((uv[i] - uv[0]) * invT);
  }
  return -1;
}

// ---- the whole row ----------------------------------------------------------------------------------------------------
struct WholePick {
  int token;
  float value;  // its logit
};
// A prefix of the row in samp_better's order: the tokens whose logit's order number is above o, and of those at o the ids up to id
struct WholeCut {
  uint32_t o;
  int id;
};
// A logit's order number: a < b exactly when whole_order(a) < whole_order(b); -0 is +0, as samp_better compares them
SAMP_HD inline uint32_t whole_order(float l) {
  l += 0.f;
  uint32_t b;
  memcpy(&b, &l, 4);
  return b >> 31 ? ~b : b | 0x80000000u;
}
SAMP_HD inline float whole_logit(uint32_t o) {
  const uint32_t b = o >> 31 ? o & 0x7fffffffu : ~o;
  float l;
  memcpy(&l, &b, 4);
  return l;
}
SAMP_HD inline bool whole_in(const WholeCut& c, float l, int id) {
  const uint32_t o = whole_order(l);
  return o > c.o || (o == c.o && id <= c.id);
}
SAMP_HD inline uint64_t whole_weight(float l, float peak, float invT) {
  return l >= peak ? 1ull << 40 : (uint64_t)(expf((l - peak) * invT) * 1099511627776.f);
}

constexpr int kWholeBins = 512;  // nine bits of an order number or of an id a pass
struct WholeBin {
  int bin;
  uint64_t before, total;  // the bins passed before it; all of them
};
// The shortest prefix whose weights sum to at least X (1 <= X <= the row's sum): its last token is the one that passes X, `sum` what it
// holds. need(total) gives X from the row's sum. The order number's bits from the top, nine a pass, then the ids of the tokens tied there.
struct WholeCross {
  WholeCut cut;
  uint64_t sum;
};
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <class Row, class Weight, class Need>
SAMP_HD inline WholeCross whole_cross(Row& row, Weight weight, Need need) {
  uint32_t o = 0;
  uint64_t X = 0, above = 0;
  for (int hi = 32; hi > 0;) {  // the bits below hi are still open
    const int sh = hi > 9 ? hi - 9 : 0;
    row.clear();
    row.each([&](float l, int) {
      const uint32_t a = whole_order(l);
      if (hi < 32 && (a >> hi) != (o >> hi)) return;
      if (const uint64_t w = weight(l)) row.add((int)((a >> sh) & ((1u << (hi - sh)) - 1u)), w);
    });
    if (hi == 32) X = need(row.find(0, true).total);
    const WholeBin b = row.find(X - above, true);
    above += b.before, o |= (uint32_t)b.bin << sh, hi = sh;
  }
  const uint64_t w = weight(whole_logit(o)), j = (X - above + w - 1) / w;  // the j-th of the tokens at o
  int id = 0;
  uint64_t before = 0;
  for (int sh = 9; sh >= 0; sh -= 9) {
    row.clear();
    row.each([&](float l, int i) {
      if (whole_order(l) == o && (sh || (i >> 9) == (id >> 9))) row.add(sh ? i >> 9 : i & 511, 1);
    });
    const WholeBin b = row.find(j - before, false);
    before += b.before, id |= b.bin << sh;
  }
  return {{o, id}, above + j * w};
}

// Temperature, then top-k (renormalised), then top-p over the whole row, and the draw: on the Gumbel path the kept tokens' largest
// logit / T + noise, else the walk with the row's one uniform u. The row holds a token that is not NaN.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <class Row>
SAMP_HD inline WholePick whole_draw(Row& row, int top_k, float top_p, float invT, bool gum, uint64_t base, float u) {
  float peak = -INFINITY;
  int pi = INT_MAX;
  row.each([&](float l, int id) {
    if (samp_better(l, id, peak, pi)) peak = l, pi = id;
  });
  row.best(peak, pi);
  const auto weight = [=](float l) { return whole_weight(l, peak, invT); };
  WholeCross kept{{0, INT_MAX}, 0};  // every token
  if (top_k > 0) kept = whole_cross(row, [](float) { return (uint64_t)1; }, [=](uint64_t n) { return (uint64_t)top_k < n ? (uint64_t)top_k : n; });
  if (top_k > 0 || !(top_p < 1.f)) {  // what the top k weigh
    kept.sum = 0;
    row.each([&](float l, int id) {
      if (whole_in(kept.cut, l, id)) kept.sum += weight(l);
    });
    row.sum(kept.sum);
  }
  if (top_p < 1.f) {
    const uint64_t of_k = kept.sum;
    kept = whole_cross(row, weight, [=](uint64_t all) {
      const uint64_t norm = top_k > 0 ? of_k : all, x = (uint64_t)ceil((double)top_p * (double)norm);
      return x < 1 ? 1 : x > norm ? norm : x;
    });
  }
  if (gum) {
    float g = -INFINITY;
    int gi = INT_MAX;
    row.each([&](float l, int id) {
      if (!whole_in(kept.cut, l, id)) return;
      const float v = l * invT + gumbel_noise_at(base, id);
      if (samp_better(v, id, g, gi)) g = v, gi = id;
    });
    row.best(g, gi);
    float l1 = -INFINITY;  // the winner's logit, from the thread that holds it
    int i1 = INT_MAX;
    row.each([&](float l, int id) {
      if (id == gi) l1 = l, i1 = id;
    });
    row.best(l1, i1);
    return {gi, l1};
  }
  const uint64_t target = (uint64_t)((double)u * (double)kept.sum) + 1, x = target < kept.sum ? target : kept.sum;
  const WholeCut c = whole_cross(row, weight, [=](uint64_t) { return x; }).cut;
  return {c.id, whole_logit(c.o)};
}

// The best token after (v, id) in samp_better's order: from (INFINITY, -1) on, the row's top tokens one by one
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <class Row>
SAMP_HD inline void whole_next(Row& row, float& v, int& id) {
  float bv = -INFINITY;
  int bi = INT_MAX;
  row.each([&](float l, int i) {
    if (samp_better(v, id, l, i) && samp_better(l, i, bv, bi)) bv = l, bi = i;
  });
  row.best(bv, bi);
  v = bv, id = bi;
}

}  // namespace model::ops
