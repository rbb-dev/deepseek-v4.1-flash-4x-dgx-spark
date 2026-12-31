// The decode step's L2 prefetch (model::Options::l2pf; docs/engine.md, "A paced L2 prefetch in the step's windows"):
// while a collective, or the attention, leaves DRAM idle, one warp on a side stream issues
// cp.async.bulk.prefetch.L2 of the weights the step reads next, 8 KiB chunks at a token bucket's pace
// (TensorFold's paced one-block prefetch, as sudoingX/dgx-spark-deepseek-v41's exl3_l2pf.cu runs it;
// Apache-2.0, this code is ours). It writes nothing the model reads, so no output changes.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

#include "common/check.h"
#include "kernels/dsk.h"

namespace dsk {
namespace {

constexpr uint32_t kChunk = 8192;
// chunks a request in steps of 9 to 32 rows
constexpr uint32_t kAsk = 8;
constexpr int kRanges = kL2pfRanges;
// a draft-pass site's prefetch time (us): the pass runs 18 collectives with no weight kernel running for 0.57-0.59 ms of
// a step (rank 0, one capture), about 32 us each
constexpr float kDraftUs = 32;
// the pace. Measured with 2 to 8 sessions: at 225 steps of 3 to 7 rows are 1.6 % shorter than at 200, of 8 to 12 0.4 %, larger ones level; 250 gains no more
constexpr float kGbps = 225;

struct Queue {  // a layer's planned weights in the order the step reads them
  const uint8_t* p[kRanges];
  uint32_t n[kRanges];    // bytes (multiples of 16)
  uint32_t end[kRanges];  // chunks up to and including range i
  int count;
};

__device__ __forceinline__ unsigned long long ld_volatile(const unsigned long long* p) {
  return *(volatile const unsigned long long*)p;
}

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// One warp: from chunk max(first, where the layer's earlier windows ended) of the queue, up to budget chunks, one
// due every ns_chunk ns (a poll issues those due, up to 32; `ask` a request). It ends early once the window's collective has arrived
// (the next kernel is about to start): *arrived changed since the start, or is ahead of *finished (the collectives
// run one at a time, so the one in flight has arrived, perhaps before this started). It leaves where it ended in
// *state.
__global__ void __launch_bounds__(32) k_l2pf(const __grid_constant__ Queue q, int layer, uint32_t first,
                                             uint32_t budget, uint32_t ns_chunk, const unsigned long long* arrived,
                                             const unsigned long long* finished, L2pfState* state, uint32_t ask) {
  const int lane = threadIdx.x;
  uint32_t c0 = 0;
  unsigned long long a0 = 0;
  if (lane == 0) {
    if (state->layer == layer) c0 = state->chunk;
    if (arrived) a0 = ld_volatile(arrived);
  }
  c0 = max(__shfl_sync(~0u, c0, 0), first);
  const uint32_t total = q.count ? q.end[q.count - 1] : 0, last = min(total, c0 + budget);
  const unsigned long long t0 = __shfl_sync(~0u, gtimer(), 0);
  uint32_t done = min(c0, last);
  while (done < last) {
    unsigned long long t = 0;
    int quit = 0;
    if (lane == 0) {
      t = gtimer();
      if (arrived) {
        const unsigned long long a = ld_volatile(arrived);
        quit = a != a0 || a > ld_volatile(finished);
      }
    }
    if (__shfl_sync(~0u, quit, 0)) break;
    t = __shfl_sync(~0u, t, 0);
    const unsigned long long by_now = c0 + (t - t0) / ns_chunk + 1;
    const uint32_t cap = min(last, done + 32), due = by_now < cap ? (uint32_t)by_now : cap;
    const uint32_t c = done + lane;
    if (c < due) {
      int i = 0;
      while (c >= q.end[i]) ++i;
      const uint32_t off = (c - (i ? q.end[i - 1] : 0)) * kChunk, left = q.n[i] - off;
      const uint32_t g = off / kChunk % ask;
      if (g == 0 || c == c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(q.p[i] + off), "r"(min(left, (ask - g) * kChunk))
                     : "memory");
    }
    if (due > done) done = due;
    else __nanosleep(64);
  }
  if (lane == 0) state->layer = layer, state->chunk = done;
}

// The draft pass's prefetch (l2pf_draft): one warp, the ranges in the order the pass reads them, budget chunks at the
// pace from the launch. No stop: a site's window holds no single collective's arrival to end on, and the next site
// starts only after this one's kernel (one stream).
__global__ void __launch_bounds__(32) k_l2pf_d(const __grid_constant__ Queue q, uint32_t budget, uint32_t ns_chunk, L2pfWhen when) {
  if (when.v)
    if (const int v = *(const volatile int*)when.v; v < when.lo || v > when.hi) return;
  const int lane = threadIdx.x;
  const uint32_t total = q.count ? q.end[q.count - 1] : 0, last = min(total, budget);
  const unsigned long long t0 = __shfl_sync(~0u, gtimer(), 0);
  uint32_t done = 0;
  while (done < last) {
    unsigned long long t = lane == 0 ? gtimer() : 0ull;
    t = __shfl_sync(~0u, t, 0);
    const unsigned long long by_now = (t - t0) / ns_chunk + 1;
    const uint32_t cap = min(last, done + 32), due = by_now < cap ? (uint32_t)by_now : cap;
    const uint32_t c = done + lane;
    if (c < due) {
      int i = 0;
      while (c >= q.end[i]) ++i;
      const uint32_t off = (c - (i ? q.end[i - 1] : 0)) * kChunk, left = q.n[i] - off;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(q.p[i] + off), "r"(min(left, kChunk))
                   : "memory");
    }
    if (due > done) done = due;
    else __nanosleep(64);
  }
}

// What the windows fetch, and for how long, in steps of 2 to 8 rows ([0]), of 9 to 16 ([1]), of 17 to 32 ([2]) and of more ([3]): targets, a bit each (kL2pfWqb ..), and the four budgets in us
// (0: the formula of l2pf_plan). A collective's window ends with its arrival anyway; the attention's goes on under the output projections, whose own weights are
// in the L2 by then; with 256 in the targets it starts with wq_b in place of the attention. DSGB10_L2PF_T=TARGETS,W1,W2,W3,W4 sets [1], DSGB10_L2PF_S [0] and DSGB10_L2PF_W [2] and [3], for measuring.
struct PfTune {
  unsigned targets;
  int w[5];
};
constexpr unsigned kPfEarly = 256;  // window 3 starts with wq_b
constexpr unsigned kOut = 1u << kL2pfWoa | 1u << kL2pfWob | 1u << kL2pfGate | 1u << kL2pfKeys;
const PfTune& pf_tune(int R) {
  static const std::array<PfTune, 4> t = [] {
    std::array<PfTune, 4> v{PfTune{kOut, {0, 0, 0, 0, 0}}, PfTune{kOut | 1u << kL2pfWqb | 1u << kL2pfSh13 | kPfEarly, {0, 120, 60, 120, 60}},
                            PfTune{kOut | 1u << kL2pfWqb, {0, 120, 60, 60, 60}}, PfTune{kOut | 1u << kL2pfWqb | 1u << kL2pfSh13, {0, 90, 35, 35, 40}}};
    for (int i = 0; i < 4; ++i) {
      const char* n = i == 0 ? "DSGB10_L2PF_S" : i == 1 ? "DSGB10_L2PF_T" : "DSGB10_L2PF_W";
      const char* e = getenv(n);
      if (e && *e && sscanf(e, "%u,%d,%d,%d,%d", &v[i].targets, &v[i].w[1], &v[i].w[2], &v[i].w[3], &v[i].w[4]) != 5) die("%s=%s: five numbers", n, e);
    }
    return v;
  }();
  return t[(R > kLowRows) + (R > kMaxRows) + (R > 2 * kMaxRows)];
}

}  // namespace

bool l2pf_early(int R) { return R > 1 && (pf_tune(R).targets & kPfEarly) != 0; }

bool l2pf_plan(const L2pfTarget (&t)[kL2pfTargets], int window, int R, L2pfPlan* plan) {
  if (window < 1 || window > 4) die("l2pf_window: window %d", window);
  // the plan: wo_a, wo_b and the router gate; at one row and from nine wq_b too, whose kernels there start once and gain from L2 (the
  // one between starts a block for every eight weight rows and does not)
  const PfTune& pt = pf_tune(R);
  const unsigned targets = R == 1 ? kOut | 1u << kL2pfWqb : pt.targets;
  static const int kFrom[5] = {0, kL2pfWqa, kL2pfWqb, kL2pfWoa, kL2pfGate};  // a window's first target not read
  L2pfPlan q{};
  uint32_t c = 0, first = 0;
  for (int k = 0; k < kL2pfTargets; ++k) {
    const int i = k ? k - 1 : kL2pfKeys;  // the keys' tables, then the rest in reading order
    if (!(targets >> i & 1)) continue;
    for (int j = 0; j < 4; ++j) {
      const size_t n = t[i].n[j] & ~(size_t)15;
      if (!t[i].p[j] || n < 16) continue;
      if (q.count == kRanges) die("l2pf_window: more than %d ranges", kRanges);
      q.p[q.count] = static_cast<const uint8_t*>(t[i].p[j]);
      q.n[q.count] = (uint32_t)n;
      c += (uint32_t)((n + kChunk - 1) / kChunk);
      q.end[q.count++] = c;
    }
    if (i == kL2pfKeys ? window > 1 : i < kFrom[window]) first = c;
  }
  if (first >= c) return false;
  // the budget: the window's time at the pace. The collectives' at about their 75th percentile on rank 0 of the
  // engine's 1k decode (a stop ends them earlier); the attention's at about its 5th (nothing does).
  const int r = std::min(R, 8);
  const bool idx = t[kL2pfWqb].n[2] > 0;
  const float us = R > 1 && pt.w[window] ? (float)pt.w[window]
                   : window == 1   ? 18 + 5.1f * (r - 1)
                   : window == 2 ? 18
                   : window == 3 ? (idx ? 30 : 11)
                                 : 14 + 1.2f * (r - 1);
  q.ns_chunk = (uint32_t)(kChunk / kGbps + 0.5f);
  q.budget = (uint32_t)(us * 1000 / q.ns_chunk);
  q.first = first;
  *plan = q;
  return true;
}

void l2pf_window(const L2pfTarget (&t)[kL2pfTargets], int layer, int window, int R, const unsigned long long* arrived,
                 const unsigned long long* finished, L2pfState* state, cudaStream_t s) {
  if (!arrived != !finished) die("l2pf_window: arrived and finished go together");
  L2pfPlan pl;
  if (!l2pf_plan(t, window, R, &pl)) return;
  Queue q{};
  q.count = pl.count;
  for (int i = 0; i < pl.count; ++i) q.p[i] = pl.p[i], q.n[i] = pl.n[i], q.end[i] = pl.end[i];
  k_l2pf<<<1, 32, 0, s>>>(q, layer, pl.first, pl.budget, pl.ns_chunk, arrived, finished, state, R > kLowRows && R <= 2 * kMaxRows ? kAsk : 1u);
  CUDA_CHECK(cudaGetLastError());
}

bool l2pf_draft_plan(const void* const* p, const size_t* n, int count, int site, L2pfPlan* plan, float us) {
  if (site < 0 || site >= kL2pfDraftSites) return false;
  L2pfPlan q{};
  uint32_t c = 0;
  for (int i = 0; i < count; ++i) {
    const size_t b = n[i] & ~(size_t)15;
    if (!p[i] || b < 16) continue;
    if (q.count == kRanges) die("l2pf_draft: more than %d ranges", kRanges);
    if (b > 0xfffffff0ull) die("l2pf_draft: a range of %zu bytes", b);
    q.p[q.count] = static_cast<const uint8_t*>(p[i]);
    q.n[q.count] = (uint32_t)b;
    c += (uint32_t)((b + kChunk - 1) / kChunk);
    q.end[q.count++] = c;
  }
  if (!c) return false;
  // a site's time at the pace: a collective's share of the stretch of the draft pass in which no weight kernel runs
  // (every site is a collective and the mHC front or kernels around it)
  q.ns_chunk = (uint32_t)(kChunk / kGbps + 0.5f);
  q.budget = (uint32_t)((us > 0 ? us : kDraftUs) * 1000 / q.ns_chunk);
  *plan = q;
  return true;
}

bool l2pf_draft(const void* const* p, const size_t* n, int count, int site, cudaStream_t s, float us, L2pfWhen when) {
  L2pfPlan pl;
  if (!l2pf_draft_plan(p, n, count, site, &pl, us)) return false;
  Queue q{};
  q.count = pl.count;
  for (int i = 0; i < pl.count; ++i) q.p[i] = pl.p[i], q.n[i] = pl.n[i], q.end[i] = pl.end[i];
  k_l2pf_d<<<1, 32, 0, s>>>(q, pl.budget, pl.ns_chunk, when);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

}  // namespace dsk
