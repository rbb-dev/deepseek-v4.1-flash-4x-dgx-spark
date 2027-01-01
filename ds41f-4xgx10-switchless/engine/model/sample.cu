// The step's sampling fused with its collective (ops.h sample). One block per row: the producer half
// reduces this rank's 32320 logits of the row to a RowCand, the consumer half picks the token from the
// four RowCands in rank order, so every rank picks the same one.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "attn/launch.h"
#include "comm/grid_blocks.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/samp_rule.h"
#include "model/samp_whole.h"
#include "model/spec_batch.h"

namespace model::ops {
namespace {

constexpr int kThreads = 1024;
constexpr int kVec = kVocabPart / 4;  // float4 per row
static_assert(kVocabPart % 4 == 0, "vocab part");

struct RowCand {   // one rank's view of one row
  float m;         // max logit
  int32_t mi;      // its lowest id
  float z;         // sum of exp((l - m) / T') over the rank's logits (T' = T, or 1 when greedy)
  float gv;        // Gumbel winner: l / T + g
  int32_t gi;
  float gl;        // its logit
  float t;         // every logit left out of the candidates is <= t (-inf: none)
  int32_t n;       // candidates
  float v[kCand];  // their logits, descending (ties: ascending id)
  int32_t id[kCand];
  float dl;        // c1fast: the logit of row b + 1's draft when this rank holds its id (-inf: not here)
  float z1;        // sum of exp(l - m) over the rank's logits: z at temperature 1 (the row's z itself when it is greedy or asks for no logprobs)
  int32_t pad_[2];
};
static_assert(sizeof(RowCand) % 16 == 0, "RowCand");
constexpr int kHdr = 16;  // rank 0's control word, padded
// a rank's contribution: the control word and a RowCand per row (RB = sample's max_rows: kLowRows, kDecodeRows, kStdWideRows, kMidWideRows
// or kMaxRows)
template <int RB>
constexpr uint32_t kBytes = kHdr + RB * sizeof(RowCand);
constexpr int kChunks = sizeof(RowCand) / 16;

__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return samp_better(a, ia, b, ib); }

// Block reductions (fixed order, the result in every thread).
__device__ void block_argmax(float& v, int& i, float* sv, int* si) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
  __syncthreads();
  v = sv[0], i = si[0];
  for (int k = 1; k < nw; ++k)
    if (better(sv[k], si[k], v, i)) v = sv[k], i = si[k];
  __syncthreads();
}
__device__ float block_sum(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s += sv[k];
  __syncthreads();
  return s;
}
__device__ float block_max(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s = fmaxf(s, sv[k]);
  __syncthreads();
  return s;
}

// Candidate bins: a logit l falls in bin floor((m - l) * 4) when that is below 256 (within 64 of the max) (samp_rule.h).
__device__ __forceinline__ int bin_of(float m, float l) { return cand_bin(m, l); }

// The candidates of a row whose bin 0 alone holds more than kCand logits (more than kCand within 0.25 of this rank's max m): bin 0's
// kCand best into mine, one block argmax each below the one before (samp_rule.h cand_select); returns the largest logit left out;
// *n (shared memory) is their count. A function of its own: no
// register of the rows that are not.
__device__ __noinline__ float flat_cands(const float4* l4, float m, int vocab0, RowCand* mine, int* n, float* sv, int* si) {
  const int t = threadIdx.x;
  float pv = INFINITY;
  int pi = -1, nc = 0;
  for (int k = 0; k < kCand; ++k) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = t; i < kVec; i += kThreads) {
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
      for (int c = 0; c < 4; ++c) {
        const int id = vocab0 + 4 * i + c;
        if (bin_of(m, e[c]) == 0 && better(pv, pi, e[c], id) && better(e[c], id, bv, bi)) bv = e[c], bi = id;
      }
    }
    block_argmax(bv, bi, sv, si);  // the result in every thread; ends with a barrier
    if (bi == INT_MAX) break;
    if (t == 0) mine->v[k] = bv, mine->id[k] = bi;
    pv = bv, pi = bi, nc = k + 1;
  }
  float ex = -INFINITY;
  for (int i = t; i < kVec; i += kThreads) {
    const float4 q = l4[i];
    const float e[4] = {q.x, q.y, q.z, q.w};
    for (int c = 0; c < 4; ++c)
      if (better(pv, pi, e[c], vocab0 + 4 * i + c)) ex = fmaxf(ex, e[c]);
  }
  if (t == 0) *n = nc;
  return block_max(ex, sv);  // its barriers also publish *n and mine
}

// ---- a row the candidates do not settle (samp_whole.h) ----------------------------------------------------------------
// In functions of their own, as flat_cands is.

// The token of a truncated row whose cut lies past the known candidates, as an index into the union; -1: only the whole row tells.
// One thread. Z: the row's sum of exp((l - its best) / T); gi: the Gumbel-max winner over the vocabulary.
__device__ __noinline__ int open_pick(const float* uv, const int* ui, int exact, float tx, float Z, const StepSamp& sp, int pos, int gi) {
  const float invT = 1.f / sp.temperature;
  const int top_k = samp_top_k(sp.top_k);
  if (samp_gumbel(sp.top_k, sp.temperature)) return trunc_certain_gumbel(uv, ui, exact, tx, Z, top_k, sp.top_p, invT, gi);
  return trunc_certain(uv, exact, tx, Z, top_k, sp.top_p, invT, walk_unit(sp.seed, pos));
}

// The whole row in the ring's buffers after its all-gather (collective s), shared by the block's threads (samp_whole.h's Row)
struct GatheredRow {
  const comm::DevChannel& ch;
  uint64_t s;
  float* sv;
  int* si;
  unsigned long long* bins;  // [kWholeBins]
  WholeBin* hit;
  template <class F>
  __device__ __forceinline__ void each(F&& f) const {
    for (int r = 0; r < kRanks; ++r) {
      const uint8_t* p = comm::src(ch, s, r);
      for (int i = threadIdx.x; i < kVec; i += kThreads) {
        const uint4 q = comm::ld_cv16(p + 16 * (size_t)i);
        const float e[4] = {__uint_as_float(q.x), __uint_as_float(q.y), __uint_as_float(q.z), __uint_as_float(q.w)};
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (e[c] == e[c]) f(e[c], r * kVocabPart + 4 * i + c);
      }
    }
  }
  __device__ void sum(uint64_t& v) const {
    unsigned long long x = v;
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    clear();
    if ((threadIdx.x & 31) == 0) add(0, x);
    __syncthreads();
    v = bins[0];
    __syncthreads();
  }
  __device__ void clear() const {
    __syncthreads();
    if (threadIdx.x < kWholeBins) bins[threadIdx.x] = 0;
    __syncthreads();
  }
  // two 32-bit adds, the carry by the thread whose add wrapped
  __device__ __forceinline__ void add(int b, uint64_t w) const {
    uint32_t* p = reinterpret_cast<uint32_t*>(&bins[b]);
    const uint32_t lo = (uint32_t)w, was = atomicAdd(p, lo), hi = (uint32_t)(w >> 32) + (was + lo < was ? 1u : 0u);
    if (hi) atomicAdd(p + 1, hi);
  }
  __device__ WholeBin find(uint64_t x, bool down) const {
    __syncthreads();
    if (threadIdx.x == 0) {
      uint64_t cum = 0;
      WholeBin f{down ? 0 : kWholeBins - 1, 0, 0};
      bool found = false;
      for (int k = 0; k < kWholeBins; ++k) {
        const int b = down ? kWholeBins - 1 - k : k;
        const uint64_t w = bins[b];
        if (!found && w && cum + w >= x) f.bin = b, f.before = cum, found = true;
        cum += w;
      }
      f.total = cum;
      *hit = f;
    }
    __syncthreads();
    const WholeBin f = *hit;
    __syncthreads();
    return f;
  }
  __device__ void best(float& v, int& id) const { block_argmax(v, id, sv, si); }
};

// The rows that wait for the whole vocabulary, one after the other: each an all-gather of its logits, posted and consumed by this one
// block after every block has left collective s (the ranks agree on the rows: they read the same candidates). The step's tokens are
// not read before it returns. Returns how many there were, in every thread.
__device__ __noinline__ int whole_rows(const comm::DevChannel& ch, uint64_t s, const float* logits, const StepIn* in, SampleOut& o,
                                        int32_t* fb, uint32_t* counter, float* sv, int* si) {
  __shared__ unsigned long long bins[kWholeBins];
  __shared__ WholeBin hit;
  SampWait* wait = reinterpret_cast<SampWait*>(counter + 4);
  const int t = threadIdx.x, R = in->rows;
  int n = 0;
  for (int b = 0; b < R; ++b) {
    const uint32_t need = __ldcg(&wait[b].need);
    if (!need) continue;
    ++s, ++n;
    float4* dst = reinterpret_cast<float4*>(comm::send_buf(ch, s));
    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    for (int i = t; i < kVec; i += kThreads) dst[i] = l4[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) comm::ring_bell(ch, s, kVocabPart * sizeof(float));
    if (t < 32) comm::poll_arrived(ch, s);
    __syncthreads();
    GatheredRow row{ch, s, sv, si, bins, &hit};
    const StepSamp sp = in->samp[min(max(in->sess[b], 0), kMaxSess - 1)];
    const float rT = __ldcg(&wait[b].rT), rZ = __ldcg(&wait[b].rZ);
    if (need & kNeedToken) {
      const int pos = in->pos[b];
      const WholePick p = whole_draw(row, samp_top_k(sp.top_k), sp.top_p, 1.f / sp.temperature, samp_gumbel(sp.top_k, sp.temperature),
                                     noise_base(sp.seed, pos), walk_unit(sp.seed, pos));
      if (t == 0) {
        o.row[b] = SampleRow{p.token, p.value * rT - rZ, p.value, 0};
        fb[b] = p.token;
      }
    }
    if (need & kNeedTop) {
      const int n_top = min(max(sp.n_top, 0), kTopLogprobs);
      float v = INFINITY;
      int id = -1;
      for (int i = 0; i < n_top; ++i) {
        whole_next(row, v, id);
        if (t == 0) o.top_id[b][i] = id, o.top_lp[b][i] = v * rT - rZ;
      }
    }
    __syncthreads();
    if (t == 0) {
      o.row[b].flags = kSampWhole;
      wait[b].need = 0;
      *reinterpret_cast<volatile unsigned long long*>(ch.seq) = s;  // consumed: the next collective is s + 1
    }
    __syncthreads();
  }
  if (t == 0) counter[1] = 0;
  return n;
}

// RB rows (the step's at most RB): the instance of kLowRows is the kernel of before B4, launch and bytes alike,
// the one of kDecodeRows serves steps of 9..16 rows; both a block per row (G = RB). wide64: kStdWideRows rows in G = 16
// blocks (a kernel that waits must have every block resident), block g taking rows g, g + 16, .. in turn, each row
// by the same arithmetic; the 96-row instance (steps of 65 to 96 rows) is the same kernel with 6 rows a block, and the instance of 64
// stays for the steps of 17 to 64 rows. The 128-row instance (a 128 build, steps of 97 to 128 rows) runs 32 blocks of 4 rows: 16
// blocks of 8 would pass the 16 KiB of candidates a block holds (8 rows x 4 ranks x 560 B); 32 blocks of 1,024 threads are all
// resident on the GPU's 48 SMs, as a kernel that waits needs.
template <int RB>
constexpr int sample_grid() { return RB < 16 ? RB : RB <= 96 ? 16 : 32; }
// a post+wait grid: within the SMs beside decode leaves (comm/grid_blocks.h)
static_assert(sample_grid<kMaxRows>() <= comm::kMainFixedGrid, "sample grid within the static SM budget");
// least top 24 bits of unit() reaching noise k, with margin
__constant__ uint32_t kNoiseFrom[18] = {6171984, 11613191, 14653598, 15962372, 16472719, 16664543, 16735672, 16761916, 16771580,
                                        16775137, 16776446, 16776927, 16777104, 16777170, 16777194, 16777202, 16777206, 16777207};
template <int RB>
__global__ void __launch_bounds__(kThreads) k_sample(comm::DevChannel ch, const float* logits, int vocab0,
                                                     const StepIn* in, const uint64_t* ctl, SampleOut* outs,
                                                     int32_t* fb, uint32_t* counter, SpecState* ss, float relax, float lpmin) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ int hist[257];
  __shared__ int s_n, s_b;
  __shared__ float s_gl;
  __shared__ float cv[kCand];
  __shared__ int ci[kCand];
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  __shared__ __align__(16) RowCand all[PER][kRanks];
  static_assert(RB % G == 0 && (size_t)PER * kRanks * sizeof(RowCand) <= 16 * 1024, "sample: a block's rows' candidates fit its shared memory");
  __shared__ float uv[kRanks * kCand];
  __shared__ int ui[kRanks * kCand];
  __shared__ uint32_t s_ctl, s_ctl_hi;

  wait_prev();
  const int t = threadIdx.x;
  const int R = in->rows;
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if (blockIdx.x == 0 && t == 0) {
    const uint64_t c = ch.rank == 0 ? *reinterpret_cast<const volatile uint64_t*>(ctl) : 0ull;  // one 8-byte read: both halves of one word
    *reinterpret_cast<uint4*>(sb) = make_uint4((uint32_t)c, (uint32_t)(c >> 32), 0, 0);
  }
#define ROW_PARAMS                                                                                          \
  const StepSamp sp = in->samp[min(max(b < R ? in->sess[b] : 0, 0), kMaxSess - 1)]; /* row b's session's */ \
  const float T = sp.temperature;                                                                           \
  const bool greedy = !(T > 0.f);                                                                           \
  const float invT = greedy ? 1.f : 1.f / T;                                                                \
  const int top_k = samp_top_k(sp.top_k); /* the Gumbel-path bit is not a top-k */                          \
  const bool gum = samp_gumbel(sp.top_k, T);                                                                \
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);                                              \
  const int n_top = min(max(sp.n_top, 0), kTopLogprobs);                                                    \
  const bool cand = trunc || n_top > 0;                                                                     \
  const int pos = in->pos[b];                                                                               \
  (void)n_top, (void)cand, (void)pos, (void)trunc, (void)gum, (void)top_k;
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  RowCand* mine = reinterpret_cast<RowCand*>(sb + kHdr) + b;
  if (b < R) {
    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)
    float m = -INFINITY;
    int mi = INT_MAX;
    for (int i = t; i < kVec; i += kThreads) {
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (e[c] > m) m = e[c], mi = vocab0 + 4 * i + c;
    }
    block_argmax(m, mi, sv, si);
    // partition sum, and the Gumbel-max winner (noise hashed from the seed, position and id)
    float z = 0.f, z1 = 0.f, gv = -INFINITY, gl = 0.f;
    int gi = INT_MAX;
    // a sampled row that asks for log-probabilities reports the model's own distribution, not the one its temperature made
    const bool own = n_top > 0 && !greedy;
    const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
    // noise: for sampled rows not cut, or cut on the Gumbel path
    const bool noisy = !greedy && (!trunc || gum);
    // the top word's noisy score, in logits; -inf: skip none
    const float lim = noisy && T >= 1e-3f && T <= 1e3f ? (m * invT - logf(-logf(unit(mix64(base + (uint64_t)mi * 0xD1B54A32D192ED03ull))))) * T : -INFINITY;
    for (int i = t; i < kVec; i += kThreads) {
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        z += expf((e[c] - m) * invT);
        if (own) z1 += expf(e[c] - m);
        if (noisy) {
          const int id = vocab0 + 4 * i + c;
          const uint64_t h = mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
          const float under = (lim - e[c]) * invT;
          if (!(under >= 0.5f) || (uint32_t)(h >> 40) >= kNoiseFrom[min((int)(under - 0.5f), 17)]) {
            const float g = e[c] * invT - logf(-logf(unit(h)));
            if (g > gv) gv = g, gi = id, gl = e[c];
          }
        }
      }
    }
    z = block_sum(z, sv);
    if (own) z1 = block_sum(z1, sv);
    if (!greedy) {
      const int my = gi;
      const float myl = gl;
      block_argmax(gv, gi, sv, si);
      if (my == gi) s_gl = myl;
    }
    // candidates: the logits of the best bins that together hold at most kCand
    float tcut = -INFINITY;
    int nc = 0;
    if (cand) {
      for (int k = t; k < 257; k += kThreads) hist[k] = 0;
      if (t == 0) s_n = 0;
      __syncthreads();
      for (int i0 = 0; i0 < kVec; i0 += kThreads) {  // whole warps in step (__match_any_sync)
        const int i = i0 + t;
        const float4 q = i < kVec ? l4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k = bin_of(m, e[c]);
          // warp-aggregated: one atomic per distinct bin of the warp
          const unsigned peers = __match_any_sync(0xffffffffu, k);
          if (k < 256 && (t & 31) == __ffs(peers) - 1) atomicAdd(&hist[k], __popc(peers));
        }
      }
      __syncthreads();
      if (t == 0) s_b = cand_last_bin(hist, kCand);
      __syncthreads();
      const int last = s_b;
      if (last >= 0) {
        float ex = -INFINITY;
        for (int i = t; i < kVec; i += kThreads) {
          const float4 q = l4[i];
          const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            if (bin_of(m, e[c]) <= last) {
              const int k = atomicAdd(&s_n, 1);
              cv[k] = e[c];
              ci[k] = vocab0 + 4 * i + c;
            } else {
              ex = fmaxf(ex, e[c]);
            }
          }
        }
        tcut = block_max(ex, sv);  // its barriers also publish cv, ci, s_n
        nc = s_n;
        if (t < nc) {  // sort by counting: rank = the candidates that come before
          const float v = cv[t];
          const int id = ci[t];
          int rk = 0;
          for (int k = 0; k < nc; ++k) rk += better(cv[k], ci[k], v, id);
          mine->v[rk] = v;
          mine->id[rk] = id;
        }
      } else {
        tcut = flat_cands(l4, m, vocab0, mine, &s_n, sv, si);
        nc = s_n;
      }
    }
    __syncthreads();
    if (t == 0) {
      float dl = -INFINITY;
      if (relax > 0.f && greedy && ss && in->spec == kSpecVerify && !in->sbatch && b + 1 < R) {
        const int d = in->tokens[b + 1];
        if (d >= vocab0 && d < vocab0 + kVocabPart) dl = logits[(size_t)b * kVocabPart + (d - vocab0)];
      }
      mine->dl = dl;
      mine->m = m, mine->mi = mi, mine->z = z, mine->z1 = own ? z1 : z;
      mine->gv = gv, mine->gi = gi, mine->gl = greedy ? 0.f : s_gl;
      mine->t = tcut, mine->n = nc;
    }
  } else if (t == 0) {
    mine->m = -INFINITY, mine->mi = INT_MAX, mine->z = 0.f, mine->z1 = 0.f;
    mine->gv = -INFINITY, mine->gi = INT_MAX, mine->gl = 0.f;
    mine->t = -INFINITY, mine->n = 0;
    mine->dl = -INFINITY;
  }
  if (PER > 1) __syncthreads();  // wide64: the block's shared memory serves the next row
  }
  comm::post_grid(ch, s, kBytes<RB>);
  comm::wait_all(ch, s);
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R)
      for (int k = t; k < kRanks * kChunks; k += kThreads) {
        const int r = k / kChunks, c = k % kChunks;
        reinterpret_cast<uint4*>(&all[j][r])[c] =
            comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(RowCand) + 16 * c);
      }
  }
  if (t == 0) {
    const uint4 hdr = comm::ld_cv16(comm::src(ch, s, 0));
    s_ctl = hdr.x, s_ctl_hi = hdr.y;
  }
  comm::finish_grid(ch, s);  // starts with a barrier: the copies above are done

  SampleOut& o = outs[in->step % kOutSlots];
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  const RowCand* all_ = all[j];
  if (b < R) {
    // the union of the candidates, sorted (thread k: candidate k)
    int nu = 0;
    float tx = -INFINITY;
    if (cand) {
      int off[kRanks + 1];
      off[0] = 0;
      for (int r = 0; r < kRanks; ++r) off[r + 1] = off[r] + all_[r].n, tx = fmaxf(tx, all_[r].t);
      nu = off[kRanks];
      if (t < nu) {
        int r = 0;
        while (t >= off[r + 1]) ++r;
        const float v = all_[r].v[t - off[r]];
        const int id = all_[r].id[t - off[r]];
        int rk = 0;
        for (int q = 0; q < kRanks; ++q)
          for (int j = 0; j < all_[q].n; ++j) rk += better(all_[q].v[j], all_[q].id[j], v, id);
        uv[rk] = v;
        ui[rk] = id;
      }
      __syncthreads();
    }
    if (t == 0) {
      float M = -INFINITY;
      int Mi = INT_MAX;
      for (int r = 0; r < kRanks; ++r)
        if (better(all_[r].m, all_[r].mi, M, Mi)) M = all_[r].m, Mi = all_[r].mi;
      float Z = 0.f;
      for (int r = 0; r < kRanks; ++r)
        if (all_[r].z > 0.f) Z += all_[r].z * expf((all_[r].m - M) * invT);
      const float logZ = M * invT + logf(Z);
      // the reported log-probabilities (the chosen token's and the top ones): the model's own distribution (temperature 1) for a
      // sampled row that asked for them; every other row reports what it always did. The choice of the token never reads them.
      const bool own = n_top > 0 && !greedy;
      float Z1 = 0.f;
      if (own)
        for (int r = 0; r < kRanks; ++r)
          if (all_[r].z1 > 0.f) Z1 += all_[r].z1 * expf(all_[r].m - M);
      const float rT = own ? 1.f : invT;
      const float rZ = own ? M + logf(Z1) : logZ;
      int tok = Mi;
      float val = M, lp = M * rT - rZ;
      uint32_t need = 0, fl = 0;
      int exact = 0;  // of the union, the tokens known to be the row's best: no rank left out a larger logit
      while (exact < nu && uv[exact] > tx) ++exact;
      if (!greedy && (!trunc || nu == 0)) {  // Gumbel-max over the whole vocabulary
        float g = -INFINITY, gl = 0.f;
        int gi = INT_MAX;
        for (int r = 0; r < kRanks; ++r)
          if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi, gl = all_[r].gl;
        tok = gi, val = g, lp = gl * rT - rZ;
      } else if (trunc) {  // temperature -> top-k -> top-p over the union, one uniform from (seed, position)
        int K = nu;
        if (top_k > 0 && top_k < K) K = top_k;
        float lz = logZ;
        if (top_k > 0) {  // renormalised over the top k
          float zz = 0.f;
          for (int i = 0; i < K; ++i) zz += expf((uv[i] - uv[0]) * invT);
          lz = uv[0] * invT + logf(zz);
        }
        int keep = K;
        float cum = 0.f;
        for (int i = 0; i < K; ++i) {
          cum += expf(uv[i] * invT - lz);
          if (cum >= sp.top_p) {
            keep = i + 1;
            break;
          }
        }
        int pick = keep - 1;
        bool summed = true;  // a rank with a NaN logit has no sum, and Z leaves it out
        for (int r = 0; r < kRanks; ++r) summed &= !(all_[r].m > -INFINITY) || all_[r].z > 0.f;
        if (!summed || !trunc_settled(keep, exact, cum, top_k, sp.top_p)) {
          int gi = INT_MAX;
          float g = -INFINITY;
          for (int r = 0; r < kRanks; ++r)
            if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi;
          pick = summed ? open_pick(uv, ui, exact, tx, Z, sp, pos, gi) : -1;
          fl = kSampBounds;
          if (pick < 0) need |= kNeedToken, pick = 0;
        } else if (gum) {
          // the Gumbel-max winner among the kept tokens: token i wins with probability exp(uv[i] / T) / sum over the kept,
          // what the walk below draws. The noise is the untruncated sampler's g(seed, position, id), so a draft row and the
          // row that verifies it see the same noise.
          pick = gumbel_pick(uv, ui, keep, invT, noise_base(sp.seed, pos));
        } else {
          float tot = 0.f;
          for (int i = 0; i < keep; ++i) tot += expf(uv[i] * invT - lz);
          const float target = walk_unit(sp.seed, pos) * tot;
          float acc = 0.f;
          for (int i = 0; i < keep; ++i) {
            acc += expf(uv[i] * invT - lz);
            if (acc > target) {
              pick = i;
              break;
            }
          }
        }
        tok = ui[pick], val = uv[pick], lp = uv[pick] * rT - rZ;
      }
      // c1fast (DSGB10_RELAX, lossy, greedy one-session verify steps only): row b + 1's draft becomes row b's
      // token when its logit is within relax of the max, so the verdict accepts it
      if (relax > 0.f && greedy && tok == Mi) {
        float D = -INFINITY;
        for (int r = 0; r < kRanks; ++r) D = fmaxf(D, all_[r].dl);
        if (D > -INFINITY && M - D <= relax && D - logZ >= lpmin) {
          const int d = in->tokens[b + 1];
          if (d != tok) tok = d, val = D, lp = D * invT - logZ;
        }
      }
      if (n_top > exact && nu > 0) need |= kNeedTop;
      if (need) {  // the last block completes the row before anything reads it (whole_rows)
        reinterpret_cast<SampWait*>(counter + 4)[b] = SampWait{need, rT, rZ, 0};
        reinterpret_cast<volatile uint32_t*>(counter)[1] = 1;
      }
      o.row[b] = SampleRow{tok, lp, val, fl};
      fb[b] = tok;
      for (int i = 0; i < n_top; ++i) {
        o.top_id[b][i] = i < nu ? ui[i] : -1;
        o.top_lp[b][i] = i < nu ? uv[i] * rT - rZ : -INFINITY;
      }
    }
  }
  if (PER > 1) __syncthreads();
  }
#undef ROW_PARAMS
  // the last block to finish publishes the step
  __threadfence_system();
  __syncthreads();
  const bool last = t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1;
  if (last) __threadfence();  // after the count: what the other blocks wrote before theirs is read below
  if (t == 0) s_b = last && __ldcg(counter + 1) != 0;
  __syncthreads();
  const int whole = s_b ? whole_rows(ch, s, logits, in, o, fb, counter, sv, si) : 0;
  if (last) {
    *counter = 0;
    __threadfence_system();
    o.ctl = s_ctl;
    o.ctl_hi = s_ctl_hi;
    o.whole = (uint32_t)whole;
    int nt = 0;  // the most of any session's
    for (int i = 0; i < min(in->nsess, kMaxSess); ++i) nt = max(nt, min(max(in->samp[i].n_top, 0), kTopLogprobs));
    o.n_top = nt;
    const int spec = ss ? in->spec : kSpecOff;
    if (spec == kSpecOff) {
      o.rows = R;
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;
    }
    const volatile int32_t* vfb = fb;
    if (in->sbatch) {
      // A batch spec step (docs/batching.md, B3): the verdict per entry over its own rows, each by exactly the
      // one-session rule below (spec_batch.h; no row reads another entry's). Entry k's rows are consecutive,
      // sess[r] = k; the step is published after the entries' draft passes (spec.cu, k_spec_publish_batch).
      SpecVerdict v[kMaxSess];
      spec_batch_verdicts(*in, vfb, spec == kSpecVerify, v);
      for (int k = 0; k < kMaxSess; ++k) {
        o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows;
        o.sess_pos0[k] = v[k].pos0;
        o.next_srows[k] = 0, o.next_spos0[k] = 0;
        if (!v[k].step_rows) continue;
        ss[k].count = v[k].rows;
        ss[k].pos0 = v[k].pos0;
        ss[k].bonus = in->force >= 0 ? in->force : v[k].bonus;
      }
      o.rows = R;
      o.pos0 = in->pos[0];
      o.step_rows = R;
      return;
    }
    // A spec step's final rows: a verify step's up to the first draft that is not the sample of the row
    // before it (row[] then holds exactly the tokens it emits), and the token after them. Published
    // after the draft pass (spec.cu).
    int n = R - 1;
    if (spec == kSpecVerify) {
      n = 0;
      while (n < R - 1 && vfb[n] == in->tokens[n + 1]) ++n;
    }
    o.rows = n + 1;
    o.pos0 = in->pos[0];
    o.step_rows = R;
    ss->count = n + 1;
    ss->pos0 = in->pos[0];
    ss->bonus = in->force >= 0 ? in->force : vfb[n];
  }
}

}  // namespace

int resident_room(const void* kernel, int threads, int grid) {
  int dev = 0, sms = 0, occ = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, threads, 0));
  return occ * sms - grid;
}

int sample_resident_room(char* what, size_t len) {
  const struct {
    const void* k;
    int grid, rows;
  } inst[] = {
      {(const void*)k_sample<kStdWideRows>, sample_grid<kStdWideRows>(), kStdWideRows},
      {(const void*)k_sample<kMidWideRows>, sample_grid<kMidWideRows>(), kMidWideRows},
      {(const void*)k_sample<kMaxRows>, sample_grid<kMaxRows>(), kMaxRows},
  };
  int least = INT_MAX;
  for (const auto& i : inst) {
    const int r = resident_room(i.k, kThreads, i.grid);
    if (r < least) {
      least = r;
      if (what) std::snprintf(what, len, "the sampler of steps of up to %d rows: %d blocks of %d threads, room %d against what an idle GPU holds at once",
                              i.rows, i.grid, kThreads, r);
    }
  }
  return least;
}

void sample_check_resident() {
  char what[200] = "";
  if (sample_resident_room(what, sizeof what) < 0)
    die("sample: %s. It waits until all its blocks have posted, so its grid must fit at once on an idle GPU, and it does not: the steps of "
        "these rows would wait for themselves forever, and the start stops here (a build whose sampler takes more registers or shared "
        "memory a block, or a GPU with fewer SMs). On an idle GPU is the case that matters: nothing that waits for other work runs beside "
        "a step's sampler (docs/wide64.md)", what);
}

void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows) {
  // c1fast: DSGB10_RELAX=G (logit gap) and/or DSGB10_RELAX_P=P (the draft's probability floor); either on turns the
  // relaxed accept on, both must hold when both are set
  static const float lpmin = [] {
    const char* e = getenv("DSGB10_RELAX_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : -INFINITY;
  }();
  static const float relax = [] {
    const char* e = getenv("DSGB10_RELAX");
    float v = e ? (float)atof(e) : 0.f;
    if (!(v > 0.f) && lpmin > -INFINITY) v = INFINITY;
    if (v > 0.f) fprintf(stderr, "sample: DSGB10_RELAX=%g DSGB10_RELAX_P lp>=%g: greedy one-session drafts accepted near the max (lossy)\n", v, lpmin);
    return v;
  }();
  constexpr uint32_t most = kBytes<kMaxRows> > kVocabPart * sizeof(float) ? kBytes<kMaxRows> : (uint32_t)(kVocabPart * sizeof(float));  // the candidates, or a whole row
  if (most > ch.cap) die("sample: %u bytes exceed the channel's %u", most, ch.cap);
  if (max_rows == kLowRows)
    attn::launch(k_sample<kLowRows>, dim3(kLowRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs, fb,
                 counter, ss, relax, lpmin);
  else if (max_rows == kDecodeRows)
    attn::launch(k_sample<kDecodeRows>, dim3(kDecodeRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs,
                 fb, counter, ss, relax, lpmin);
  else if (max_rows == kStdWideRows)
    attn::launch(k_sample<kStdWideRows>, dim3(sample_grid<kStdWideRows>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl,
                 outs, fb, counter, ss, relax, lpmin);
  else if (kMidWideRows > kStdWideRows && max_rows == kMidWideRows)  // a 96 or 128 build: the instance of the steps of 65 to 96 rows
    attn::launch(k_sample<kMidWideRows>, dim3(sample_grid<kMidWideRows>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl,
                 outs, fb, counter, ss, relax, lpmin);
  else if (kMaxRows > kMidWideRows && max_rows == kMaxRows)  // a 128 build: the instance of the steps of 97 to 128 rows
    attn::launch(k_sample<kMaxRows>, dim3(sample_grid<kMaxRows>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl,
                 outs, fb, counter, ss, relax, lpmin);
  else
    die("sample: max_rows %d (%d, %d, %d, %d or %d)", max_rows, kLowRows, kDecodeRows, kStdWideRows, kMidWideRows, kMaxRows);
}

}  // namespace model::ops
