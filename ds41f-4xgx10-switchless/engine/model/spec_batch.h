// B3 (docs/batching.md): the batch spec step's layout and verdicts, one code for the device (spec.cu's
// k_spec_in_batch, sample.cu's k_sample) and the host (tests/spec_batch_test.cu checks them against a
// reference per entry, no GPU needed).
#pragma once
#include "model/ops.h"

namespace model::ops {

// wide64 (docs/wide64.md): a batch spec step of R > kDecodeRows rows runs the switch body of the smallest bucket
// that holds it, its rows past R pad rows (copies of row R - 1, masked from every state write). Bodies 0 .. 15: R
// rows exactly; 16 + i: kWideBuckets[i] rows. Buckets 80 and 96 are the steps of 65 to 96 rows of a 96 or 128 build, 112 and 128 the
// steps of 97 to 128 rows of a 128 build (kMaxRows): a body is captured only when the start's row limit (DSGB10_WIDE, at most the
// build's) reaches it, so a 64-row start has the eight it had and a 96-row start the ten.
// model/copy_run.h's bucket_rows is the same list (spec.cu stops the start when the two differ).
constexpr int kNumWideBuckets = 12;
__host__ __device__ inline int wide_bucket_rows(int i) {
  const int b[kNumWideBuckets] = {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128};
  return b[i];
}
__host__ __device__ inline int spec_body(int R) {  // the switch body of a step of R rows
  if (R <= kDecodeRows) return R - 1;
  int i = 0;
  while (i < kNumWideBuckets - 1 && wide_bucket_rows(i) < R) ++i;
  return kDecodeRows + i;
}
__host__ __device__ inline int spec_body_rows(int R) {  // the rows that body runs
  return R <= kDecodeRows ? R : wide_bucket_rows(spec_body(R) - kDecodeRows);
}

// The price of a step of R rows in the gate's tokens-per-ms trim (ms, on the line's scale): R <= kDecodeRows: wcost[0] + wcost[1] R; a
// wide body of Rb rows: wcost[2] + wcost[3] Rb (the line, DSGB10_WIDE_COST). A body past 96 rows with a measured table (wbig: the full
// step's ms in the 112- and in the 128-row body over its ms in the 96-row body, at 24 and at 32 sessions; DSGB10_WIDE_PRICE) costs the
// line's price of the 96-row body times that ratio at the step's sessions (linear from 24 to 32, the nearer point outside them). The trim
// compares prices only by their ratios, so a measured ratio carries over to the line's scale, which reads the wide steps low by a
// constant share. A table of zeros gives the line: the trims choose as without one. The same values on every rank.
static_assert(kPriceBodies == kDecodeRows + kNumWideBuckets, "StepIn::price");
__host__ __device__ inline float wide_step_price(const float* wcost, const float* wbig, int sessions, int R, const float* price = nullptr) {
  if (price && price[0] > 0.f) return price[spec_body(R)];  // learned (StepIn::price)
  if (R <= kDecodeRows) return wcost[0] + wcost[1] * R;
  const int rb = spec_body_rows(R);
  const float line = wcost[2] + wcost[3] * rb;
  if (rb <= 96) return line;
  const int i = rb <= 112 ? 0 : 1;  // the 112- or the 128-row body
  const float r24 = wbig[i], r32 = wbig[2 + i];
  if (!(r24 > 0.f) || !(r32 > 0.f)) return line;
  const float r = sessions <= 24 ? r24 : sessions >= 32 ? r32 : r24 + (r32 - r24) * ((float)(sessions - 24) / 8.f);
  return (wcost[2] + wcost[3] * 96) * r;
}

// The rows of a trial beside the gate's pick of `pick` rows out of `from` (StepIn::nudge): one body smaller, never below the decode rows, or one larger,
// up to what the entries brought; `pick` where there is none
__host__ __device__ inline int nudged_rows(int from, int pick, int nudge) {
  const int b = spec_body(pick);
  if (!nudge || pick < kDecodeRows || from <= kDecodeRows) return pick;
  if (nudge < 0) return b <= spec_body(kDecodeRows) ? pick : spec_body_rows(b == kDecodeRows ? kDecodeRows : wide_bucket_rows(b - kDecodeRows - 1));
  if (spec_body(from) == b) return pick;
  const int r = wide_bucket_rows(b + 1 - kDecodeRows);
  return r < from ? r : from;
}

// A batch verify step's rows from the entries' spec states: the entries on (sess_on), in entry order,
// each its next_rows rows (its bonus token, then its drafts) at next_pos0 .., with its slot (sess_slot), its
// YaRN factor (sess_fac) and its entry index in sess[]; the entries past R repeat the last row's; row0[k] entry k's
// first row (an entry off: where it would have started). Returns R, which the host keeps within
// kMaxRows (the entries' caps) and above 0 (it launches with an entry on).
__host__ __device__ inline int spec_batch_layout(StepIn& d, const SpecState* ss, int* row0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int R = 0;
  for (int k = 0; k < ns; ++k) {
    row0[k] = R;
    if (!d.sess_on[k]) continue;
    int nk = ss[k].next_rows;
    nk = nk < 1 ? 1 : nk > kSessTok ? kSessTok : nk;
    for (int j = 0; j < nk && R < kMaxRows; ++j, ++R) {
      d.tokens[R] = ss[k].next_tok[j];
      d.pos[R] = ss[k].next_pos0 + j;
      d.slot[R] = d.sess_slot[k];
      d.fac[R] = d.sess_fac[k];
      d.sess[R] = k;
    }
  }
  for (int k = ns; k < kMaxSess; ++k) row0[k] = 0;
  if (R < 1) R = 1;  // never: the host launches with an entry on
  d.rows = R;
  for (int r = R; r < kMaxRows; ++r) {  // the entries past R repeat the last row's (wide64: its token too, so that a
    d.tokens[r] = d.tokens[R - 1];      // wide bucket's pad rows compute row R - 1's values and add no experts)
    d.pos[r] = d.pos[R - 1], d.slot[r] = d.slot[R - 1], d.sess[r] = d.sess[R - 1];
    d.fac[r] = d.fac[R - 1];
  }
  return R;
}

// The draft pass's switch over the entries on (S of them): a body for every count, 1 .. kMaxSess, body S - 1 running S entries. A padded
// body (a bucket of 20, 24, 28, 32 entries with the last entry repeated) is not built: a repeated entry's two result writes are not shown to
// be the same bits (the pass calls some kernels in groups of 15 rows, and a last call of 8 rows or fewer takes another kernel), so every
// count has its own body until a test shows, on all four ranks, that the repeat changes no id, confidence, survival or window byte.
__host__ __device__ inline int pass_body(int S) { return S < 1 ? 0 : S - 1; }  // the switch body of S entries on
__host__ __device__ inline int pass_body_ents(int S) { return S < 1 ? 1 : S; }  // the entries that body runs
__host__ __device__ inline int pass_bodies(int entries) { return entries; }     // bodies for runs of up to `entries`

// How far the drafter's confidence can be trusted, learned while serving: for each draft of a chain, apart for greedy sessions, those whose drafts are picked with
// the sampler's own noise (kSampGumbel; more of those hold than their confidence says, the first above all) and other sampled ones, an offset on the logit of "it
// holds, given the ones before". Every checked draft moves it by what came of it over what is known so far (a Newton step on the log-loss, forgetting). The gates choose which drafts
// a step checks by the chances so put right; that changes no token. The same on every rank: the same kernels on the same inputs, summed in entry order.
struct Trust {
  static constexpr int kDepths = kLongDrafts, kKinds = 3;  // greedy, shared dice, sampled without them
  static constexpr float kPrior = 40.f;        // what the starting offsets count for, in units of p (1 - p): about 250 checked drafts
  static constexpr float kMostH = 400.f;       // and the most the past counts: about 2,500
  struct Cell {
    float b, h;
  } c[kKinds][kDepths];
  struct Pend {  // by session unit: the drafts its next step checks, the logits they came to the gate with
    int32_t pos, n, kind;
    float x[kLongDrafts];
  } pend[kMaxUnits];
};
// `corrected`: another setting puts the confidence right already (DSGB10_BATCH_CAL, DSGB10_GCOUPLE_CF): every offset starts at 0
__host__ __device__ inline void trust_start(Trust& t, bool corrected = false) {
  const float dice[Trust::kDepths] = {.42f, .13f, .07f, 0.f, 0.f, -.2f, -.4f};  // measured on public questions with shared dice
  for (int k = 0; k < Trust::kKinds; ++k)
    for (int d = 0; d < Trust::kDepths; ++d) t.c[k][d] = {k == 1 && !corrected ? dice[d] : 0.f, Trust::kPrior};
  for (int u = 0; u < kMaxUnits; ++u) t.pend[u].n = 0;
}
__host__ __device__ inline int trust_kind(float temperature, int32_t top_k) { return !(temperature > 0.f) ? 0 : (top_k & kSampGumbel) ? 1 : 2; }
__host__ __device__ inline float trust_logit(float p) {
  p = p < 1e-6f ? 1e-6f : p > 1.f - 1e-6f ? 1.f - 1e-6f : p;
  return logf(p / (1.f - p));
}
__host__ __device__ inline float trust_p(const Trust::Cell* c, int j, float x) { return 1.f / (1.f + expf(-(x + c[j < Trust::kDepths ? j : Trust::kDepths - 1].b))); }
// surv [made]: the chances that all drafts up to j hold, put right in place; x: the logits behind them, for the outcome
__host__ __device__ inline void trust_apply(const Trust& t, int kind, float* surv, int made, float* x) {
  float in = 1.f, out = 1.f;
  for (int j = 0; j < made; ++j) {
    x[j] = trust_logit(surv[j] / (in > 1e-12f ? in : 1e-12f));
    in = surv[j], out *= trust_p(t.c[kind], j, x[j]), surv[j] = out;
  }
}
// What one step's checked drafts say: `e` the sums of held - believed, `w` of p (1 - p), by depth. held: how many of the chain's `n` held
struct TrustSum {
  float e[Trust::kDepths], w[Trust::kDepths];
};
__host__ __device__ inline void trust_seen(const Trust::Cell* c, const float* x, int n, int held, TrustSum& s) {
  for (int j = 0; j < n && j <= held; ++j) {
    const int d = j < Trust::kDepths ? j : Trust::kDepths - 1;
    const float p = trust_p(c, j, x[j]);
    s.e[d] += (held > j ? 1.f : 0.f) - p, s.w[d] += p * (1.f - p);
  }
}
__host__ __device__ inline void trust_learn(Trust::Cell* c, const TrustSum& s) {
  for (int d = 0; d < Trust::kDepths; ++d) {
    if (!(s.w[d] > 0.f)) continue;
    c[d].h += s.w[d];
    float b = c[d].b + s.e[d] / c[d].h;
    c[d].b = b < -1.f ? -1.f : b > 1.f ? 1.f : b;
    if (c[d].h > Trust::kMostH) c[d].h = Trust::kMostH;
  }
}

// How many drafts an entry a pass makes: kBatchDrafts, the drafter's own block; kShortDrafts when drafts 4 and 5 were lately worth less than their time
// (DSGB10_DRAFT_SHORT; passes of kShortMin to kShortMax entries); kLongDrafts when two more would be worth theirs (DSGB10_DRAFT_LONG; passes of few entries, at
// most kLongMax). Both after ds41-fast's include/ds41_dspark_adapt_blk.hpp and ds41_conc_unify.hpp, MIT, which go by the accepted runs. A second and a third row
// of bodies, after the bodies above. Which drafts are made changes no token.
constexpr int kShortDrafts = 3, kShortMin = 4, kShortMax = 16;
constexpr int kLongMax = 16;  // the most entries a pass of kLongDrafts (ops.h) is built for
struct DraftDepth {
  float late;      // what drafts 4 and 5 add to a step, in expected tokens: a running mean
  int32_t next;    // the drafts of the next pass of kShortMin entries or more
  int32_t now;     // of this step's
  int32_t passes;  // short ones so far
  float deep;      // what drafts 6 and 7 add to a step of few entries
  int32_t few;     // the drafts of the next pass over few entries: kBatchDrafts or kLongDrafts
  int32_t longs;   // long ones so far
};
struct DepthTimes {  // of a pass over n entries, a + b n ms
  float late[2] = {0.35f, 0.07f};  // drafts 4 and 5
  float deep[2] = {0.35f, 0.07f};  // drafts 6 and 7
  int32_t longs = 8;               // the most entries that may draft seven
};
// The bodies of the draft passes' switch: `ents` of kBatchDrafts, then those of kShortDrafts (kShortMin entries on), then those of kLongDrafts (1 entry on)
struct PassBodies {
  int32_t ents, shorts, longs;
  __host__ __device__ int count() const { return ents + shorts + longs; }
};
__host__ __device__ inline int short_bodies(int entries) { return entries < kShortMin ? 0 : (entries < kShortMax ? entries : kShortMax) - kShortMin + 1; }
// The body of a pass over S entries of nd drafts, and what body b runs
__host__ __device__ inline int pass_body(int S, int nd, const PassBodies& n) {
  return nd == kShortDrafts ? n.ents + S - kShortMin : nd == kLongDrafts ? n.ents + n.shorts + S - 1 : pass_body(S);
}
__host__ __device__ inline void body_pass(int b, const PassBodies& n, int* S, int* nd) {
  if (b < n.ents) *S = b + 1, *nd = kBatchDrafts;
  else if (b < n.ents + n.shorts) *S = b - n.ents + kShortMin, *nd = kShortDrafts;
  else *S = b - n.ents - n.shorts + 1, *nd = kLongDrafts;
}
// The drafts of a pass over S entries: `few` for up to `longs` of them, `want` from kShortMin on
__host__ __device__ inline int pass_drafts(int S, int want, int few = kBatchDrafts, int longs = 0) {
  if (few == kLongDrafts && S <= longs) return kLongDrafts;
  return want == kShortDrafts && S >= kShortMin && S <= kShortMax ? kShortDrafts : kBatchDrafts;
}
// What drafts [lo, hi) of the entries' chains are worth in a step whose pass made `now`: the survival of those the gate kept, or, of a pass that made `lo`,
// their survival foretold from the last two where the gate kept them all, down to `least`, the least survival it kept in the step
template <class Surv, class Kept>
__host__ __device__ inline float drafts_worth(int entries, Surv&& surv, Kept&& kept, int now, int lo, int hi, float least) {
  float w = 0.f;
  for (int q = 0; q < entries; ++q) {
    const int c = kept(q);
    if (now > lo) {
      for (int j = lo; j < c && j < hi; ++j) w += surv(q, j);
    } else if (now == lo && c == lo) {
      const float b = surv(q, lo - 2), a = surv(q, lo - 1), r = b > a ? a / b : 1.f;
      float s = a * r;
      for (int j = lo; j < hi && s >= least; ++j, s *= r) w += s;
    }
  }
  return w;
}
// One step's reading: surv(q, j) the survival of entry q's draft j, kept(q) the drafts of its chain the gate kept (< 0: off), `need` the expected tokens the time
// of drafts 4 and 5 would give, `need_deep` that of drafts 6 and 7; `longs`: steps of at most that many entries choose between five and seven
template <class Surv, class Kept>
__host__ __device__ inline void draft_depth_step(DraftDepth& d, int entries, Surv&& surv, Kept&& kept, float least, float need, float need_deep = 0.f, int longs = 0) {
  int on = 0;
  for (int q = 0; q < entries; ++q) on += kept(q) >= 0;
  if (on >= 1 && on <= longs && d.now >= kBatchDrafts) {  // a pass of three says nothing about drafts 6 and 7
    d.deep += 0.25f * (drafts_worth(entries, surv, kept, d.now, kBatchDrafts, kLongDrafts, least) - d.deep);
    if (d.now == kLongDrafts) ++d.longs;
    if (d.few == kLongDrafts ? d.deep < 0.85f * need_deep : d.deep > 1.15f * need_deep) d.few = d.few == kLongDrafts ? kBatchDrafts : kLongDrafts;
  }
  if (on < kShortMin || on > kShortMax) return;  // such a step never drafts three: it says nothing about the others
  d.late += 0.1f * (drafts_worth(entries, surv, kept, d.now, kShortDrafts, kBatchDrafts, least) - d.late);
  if (d.now == kShortDrafts) ++d.passes;
  if (d.next == kBatchDrafts ? d.late < 0.85f * need : d.late > 1.15f * need) d.next = d.next == kBatchDrafts ? kShortDrafts : kBatchDrafts;
}

// B3 phase 2a: the draft passes of a batch step (dspark::Draft::draft_batch). bent [kMaxSess]: the entries on in
// entry order (the compact list; the rest 0); pstab [kMaxSess * kBatchDrafts]: their rows' slot tables, the c-th entry
// on at rows [kBatchDrafts c, kBatchDrafts c + kBatchDrafts) (pass p takes bent + 3 p and pstab + 3 p * kBatchDrafts; the rest slot
// 0, never read). Returns S, the entries on (the switch over the passes runs body S - 1).
// `want`, `few`, `longs`: the drafts an entry wanted (pass_drafts); `now`: the pass's; with other than kBatchDrafts the tables' rows lie that much closer or wider.
__host__ __device__ inline int spec_batch_passes(const StepIn& d, int* bent, int* pstab, int want = kBatchDrafts, int* now = nullptr, int few = kBatchDrafts, int longs = 0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int S = 0;
  for (int k = 0; k < ns; ++k)
    if (d.sess_on[k]) bent[S++] = k;
  for (int c = S; c < kMaxSess; ++c) bent[c] = 0;
  const int nd = pass_drafts(S, want, few, longs);
  for (int r = 0; r < kMaxSess * kBatchDrafts; ++r) pstab[r] = r < S * nd ? d.sess_slot[bent[r / nd]] : 0;
  if (now) *now = nd;
  return S;
}

// A batch given step's row0 from the host's layout: sess[r] the row's entry, the entries on in order.
__host__ __device__ inline void spec_batch_row0(const StepIn& d, int* row0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int r = 0;
  for (int k = 0; k < ns; ++k) {
    row0[k] = r;
    if (!d.sess_on[k]) continue;
    while (r < d.rows && d.sess[r] == k) ++r;
  }
  for (int k = ns; k < kMaxSess; ++k) row0[k] = 0;
}

// The verdicts per entry of a batch spec step: fb[r] row r's sample, in.tokens[r] what it was fed. Entry
// k's rows are its run in sess[]: its first row is final and, in a verify step, each row after it is
// accepted while its token is the sample of the row before it (the one-session rule, over its rows
// alone; no row reads another entry's). v[k]: step_rows 0 for an entry with no rows; else its row0,
// step_rows, rows (the tokens it emits: the accepted drafts, then the token after them), pos0 and bonus
// (the sample of its last final row).
struct SpecVerdict {
  int32_t row0, step_rows, rows, pos0, bonus;
};
__host__ __device__ inline void spec_batch_verdicts(const StepIn& in, const volatile int32_t* fb, bool verify,
                                                    SpecVerdict* v) {
  for (int k = 0; k < kMaxSess; ++k) v[k] = SpecVerdict{0, 0, 0, 0, 0};
  const int R = in.rows < 1 ? 1 : in.rows > kMaxRows ? kMaxRows : in.rows;
  int r0 = 0;
  while (r0 < R) {
    const int k = in.sess[r0] < 0 ? 0 : in.sess[r0] >= kMaxSess ? kMaxSess - 1 : in.sess[r0];
    int nk = 1;
    while (r0 + nk < R && in.sess[r0 + nk] == in.sess[r0]) ++nk;
    int n = nk - 1;
    if (verify) {
      n = 0;
      while (n < nk - 1 && fb[r0 + n] == in.tokens[r0 + n + 1]) ++n;
    }
    v[k] = SpecVerdict{r0, nk, n + 1, in.pos[r0], fb[r0 + n]};
    r0 += nk;
  }
}

}  // namespace model::ops
