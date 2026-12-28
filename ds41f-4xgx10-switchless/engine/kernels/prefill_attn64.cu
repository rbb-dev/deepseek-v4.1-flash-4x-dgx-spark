// Sparse attention for prefill chunks whose rows are whole on this rank (the attention by rows): all 64 heads of a row in one pass.
//
// sparse_attn_p (prefill_attn.cu) computes 16 heads a call, so the attention by rows calls it four times and every row's 640 keys are read and
// widened four times. Here one CTA takes a row's 64 heads with eight warps (four groups of 16 heads x two halves of the 512 dims); a key is
// widened once, to f16 in shared memory, and every warp reads it through ldmatrix, for Q*K and for P*V.
//
// Two stages of 32 keys: while the warps multiply with one stage, the same warps fill the other between their MMAs (picks: e2m1 codes, copied
// into shared memory a block ahead, widened here; window keys: widened for the whole pass beforehand by k_wide_keys, since neighbouring rows
// share 127 of 128, and copied in as they are). A block of 64 keys (stages 0 and 1) runs
//   Q*K 0 | fill 1 -> Q*K 1 | copy the next block's codes -> P -> P*V 0 -> P*V 1 | fill 0 with the next block's first half
//
// The arithmetic is sparse_attn_p's, group by group, bit for bit: the same MMAs on the same operands in the same order (a k-step holds dims
// 64t + 4s .. +3 of a half for t = 0..3), the two halves' scores added once, P taken a block of 64 keys at a time against a lazy running maximum
// that a group of 16 heads moves together, the block sums in the same order. The ideas: a row's 64 heads in one block and the loads under
// the multiplications: ds41-fast (MIT), Aldrise (Apache-2.0); the window widened once a pass: Aldrise.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <type_traits>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kHead;
using attn::kHeads;
using attn::kRope;
using attn::kWindow;

constexpr int kThreads = 256, kBlk = 64, kTile = 32, kMaxK = 512, kGroups = 4;
constexpr float kLazy = 8.0f;
constexpr int kWideB = kHead * 2;           // a widened key: [dim half][k-step 16][half of the step][t 4] pairs of f16
constexpr int kRowB = kWideB + 16;          // and its pad: the 8 rows of an ldmatrix fall in different banks
constexpr int kStageB = kTile * kRowB;
constexpr int kOffPk = 2 * kStageB;         // a block of picks: packed codes, 256 B a key
constexpr int kOffPs = kOffPk + kBlk * kHead / 2;  // their scales, 32 B a key
constexpr int kOffSx = kOffPs + kBlk * 32;  // the scores the two halves of the dims trade
constexpr int kOffTk = kOffSx + 8 * 2 * 32 * 16;
constexpr int kOffTab = kOffTk + kMaxK * 4;
constexpr int kOffVal = kOffTab + 2 * (kRope / 2) * 8;
constexpr int kSmem = kOffVal + 2 * kTile;
static_assert(kSmem <= 101376, "shared memory");

struct P64Args {
  const uint16_t* q;  // [group][row][16][512], groups q_stride elements apart
  size_t q_stride;
  const int* pos;
  int rows;
  attn::Rope table;
  const uint8_t* wide;  // the window's keys widened: key pos[0] - 127 + i at i * 1024
  attn::Compressed ckv;
  const int* topk;
  int kmax, nb, win_lo;
  const float* sink;  // [64]
  float scale;
  uint16_t* out;  // as q
  int* redo;      // [0]: how many, [1..]: the rows attn_p32_kernel leaves to attn_p64_kernel; null: attn_p64_kernel takes all rows itself
};

// 16-byte piece c of packed key k: the four pieces a thread reads (t' = 0..3) land in different banks for neighbouring keys
__device__ __forceinline__ int psw(int k, int c) { return (c & 9) | ((((c >> 1) + k) & 3) << 1); }

__device__ __forceinline__ uint4 ldsm4(uint32_t a) {
  uint4 r;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}
__device__ __forceinline__ uint4 ldsm4t(uint32_t a) {
  uint4 r;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}

__device__ __forceinline__ void issue_tab(const P64Args& a, uint8_t* sm, int p, int slot) {
  if (a.table.table) {
    if (threadIdx.x < kRope / 4)
      pa::cp16(sm + kOffTab + slot * kRope * 4 + threadIdx.x * 16, reinterpret_cast<const uint8_t*>(a.table.table + (size_t)p * 32) + threadIdx.x * 16, true);
  } else if (threadIdx.x < kRope / 2) {
    reinterpret_cast<float2*>(sm + kOffTab + slot * kRope * 4)[threadIdx.x] = attn::rope_cs(a.table.p, p, threadIdx.x);
  }
}
// the packed keys of the picks' block b (>= 2) of this row
__device__ __forceinline__ void issue_picks(const P64Args& a, uint8_t* sm, int b) {
  const int* tk = reinterpret_cast<const int*>(sm + kOffTk) + kBlk * (b - 2);
  const int c = threadIdx.x & 15, k0 = threadIdx.x >> 4;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int k = k0 + 16 * it, e0 = tk[k];
    const bool ok = e0 >= 0;
    const size_t e = ok ? (size_t)e0 : 0;
    pa::cp16(sm + kOffPk + k * 256 + psw(k, c) * 16, a.ckv.kv + e * (kHead / 2) + c * 16, ok);
    if (c < 2) pa::cp16(sm + kOffPs + k * 32 + c * 16, a.ckv.sc + e * 32 + c * 16, ok);
  }
}

// The window's keys of a whole pass, positions pos[0] - 127 .. pos[rows - 1], widened to f16 as the stages hold them; before win_lo: zeros.
__global__ void __launch_bounds__(kThreads) k_wide_keys(attn::Window win, const int* pos, int nkeys, int win_lo, uint8_t* wide, int* redo) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *redo = 0;
  const int first = __ldg(pos) - (kWindow - 1);
  for (int j = blockIdx.x * kThreads + threadIdx.x; j < nkeys * 4; j += gridDim.x * kThreads) {
    const int k = j >> 2, dg = (j >> 1) & 1, sh = j & 1, kp = first + k;  // a key, a half of its dims, eight of the half's k-steps
    const bool ok = kp >= win_lo;
    uint4* dst = reinterpret_cast<uint4*>(wide + (size_t)k * kWideB + dg * 512 + sh * 256);
    const size_t slot = ok ? (size_t)((kp - win.base) & win.mask) : 0;
    const uint8_t* src = win.kv + slot * kHead + dg * 256 + sh * 32;
    uint4 v[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int i = 0; i < 2; ++i) v[t][i] = ok ? *reinterpret_cast<const uint4*>(src + t * 64 + i * 16) : make_uint4(0u, 0u, 0u, 0u);
    const uint2 e = ok ? *reinterpret_cast<const uint2*>(win.sc + slot * 16 + dg * 8) : make_uint2(0u, 0u);
    uint32_t hs[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t h = pa::ue8m0_h(((t < 2 ? e.x : e.y) >> (16 * (t & 1) + 8 * sh)) & 0xffu);
      hs[t] = h | h << 16;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t w[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) w[t] = pa::hmul2(pa::e4m3x2_h2(pa::word_of(v[t][s >> 2], s & 3) >> (16 * hf)), hs[t]);
        dst[2 * s + hf] = make_uint4(w[0], w[1], w[2], w[3]);
      }
  }
}

// window tile j (of 4) of the row at position p into stage j & 1
__device__ __forceinline__ void fetch_window(const P64Args& a, uint8_t* sm, int p, int pos0, int j) {
  const int tid = threadIdx.x, st = j & 1;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = tid + it * kThreads, k = i >> 6, c = i & 63;
    pa::cp16(sm + st * kStageB + k * kRowB + c * 16, a.wide + (size_t)(p - pos0 + kTile * j + k) * kWideB + c * 16, true);
  }
  if (tid < kTile) sm[kOffVal + st * kTile + tid] = p - (kWindow - 1) + kTile * j + tid >= a.win_lo;
}

// Half h (32 keys) of the picks' block in shared memory, widened into stage h. A thread has one key, one half of its dims and four of the
// half's k-steps (64 dims, 16 at each of the four t'); chunk(c) makes one k-step, so the work spreads between MMAs. Which one differs by thread: were it the same for
// all, the eight threads of a key would write to one 16-byte column of the shared memory, and read one word of it by twos, each waiting for the others.
struct Widen {
  const uint8_t* src;
  uint4* dst;
  uint32_t hs[4];
  int k, turn;
  __device__ __forceinline__ void begin(uint8_t* sm, int b, int h) {
    const int tid = threadIdx.x, k0 = tid >> 3, dg = (tid >> 2) & 1, q4 = tid & 3;
    k = kTile * h + k0;
    turn = tid & 7;
    src = sm + kOffPk + k * 256 + (8 * dg + (q4 >> 1)) * 16 + 8 * (q4 & 1);
    dst = reinterpret_cast<uint4*>(sm + h * kStageB + k0 * kRowB + dg * 512 + q4 * 128);
    const uint4 e = *reinterpret_cast<const uint4*>(sm + kOffPs + k * 32 + dg * 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t by = (pa::word_of(e, t) >> (8 * q4)) & 0xffu;
      hs[t] = pa::e4m3x2_h2(by | by << 8);
    }
    if ((tid & 7) == 0) sm[kOffVal + h * kTile + k0] = reinterpret_cast<const int*>(sm + kOffTk)[kBlk * (b - 2) + k] >= 0;
  }
  __device__ __forceinline__ void chunk(int c) const {
    const int s = ((c + turn) & 3) ^ ((turn >> 2) << 1);
    const uint8_t* at = src + 2 * s;
    uint4* to = dst + 2 * s;
    uint32_t v[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) v[t] = *reinterpret_cast<const uint16_t*>(at + ((t + k) & 3) * 32);  // psw's place of piece 8 dg + 2 t + ..
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint32_t w[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) w[t] = pa::hmul2(pa::e2m1x2_h2(v[t] >> (8 * hf)), hs[t]);
      to[hf] = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
};

// q fragments of heads g, g + 8 of the warp's group, dims 256 dg + 64 t .. +63: k-step s holds + 4 s .. +3 (load_q of prefill_attn.cu). Read
// raw while the row before is finished, turned into f16 when it is done.
__device__ __forceinline__ void read_q(const uint16_t* q, int dg, uint4 (&v)[2][8]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh)
#pragma unroll
    for (int i = 0; i < 8; ++i) v[hh][i] = reinterpret_cast<const uint4*>(q + (g + 8 * hh) * kHead + 256 * dg + 64 * t)[i];
}
__device__ __forceinline__ void turn_q(const uint4 (&v)[2][8], const float2* tb, int dg, uint32_t (&qa)[16][4]) {
  const int t = threadIdx.x & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d0 = 256 * dg + 64 * t + 8 * i;
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v[hh][i], j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
}

__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
  return (uint32_t)attn::f2bf(x0) | (uint32_t)attn::f2bf(x1) << 16;
}

__global__ void __launch_bounds__(kThreads, 1) attn_p64_kernel(P64Args a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  const int G = gridDim.x, all = a.redo ? *a.redo : a.rows, nrows = all > (int)blockIdx.x ? (all - 1 - (int)blockIdx.x) / G + 1 : 0, nb = a.nb;
  if (!nrows) return;
  auto row_at = [&](int ri) { return a.redo ? a.redo[1 + blockIdx.x + ri * G] : (int)blockIdx.x + ri * G; };
  const int first = row_at(0);
  // ldmatrix rows: matrix m = lane / 8. Q*K: matrices (tile, half of the k-step), rows keys; P*V: (tile, keys 0-7 / 8-15 of the k-step), rows keys
  const uint32_t kv0 = pa::smem_u32(sm) + dg * 512;
  const uint32_t la = kv0 + ((lane & 7) + 8 * (lane >> 4)) * kRowB + ((lane >> 3) & 1) * 16;
  const uint32_t lb = kv0 + ((lane & 7) + 8 * ((lane >> 3) & 1)) * kRowB + (lane >> 4) * 16;
  float4* sx = reinterpret_cast<float4*>(sm + kOffSx);
  const int pos0 = __ldg(a.pos);
  int p = __ldg(a.pos + first);
  uint4 qraw[2][8];
  uint32_t qa[16][4];
  float o[32][4], s[8][4];
  uint32_t pk[8][2];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  // Q * K of stage h: 32 keys in four n-tiles, two at a time; the two halves of the dims trade their scores after each pair
  auto qk = [&](auto H, bool fill, const Widen& wd) {
    constexpr int h = decltype(H)::value;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float x[2][4] = {};
      const uint32_t at = la + h * kStageB + c * 16 * kRowB;
      uint4 nx = ldsm4(at);  // each step's keys are on their way under the step before (ds41-fast's flash attention, MIT)
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const uint4 v = nx;
        if (k < 15) nx = ldsm4(at + (k + 1) * 32);
        pa::mma_f16(x[0], qa[k], v.x, v.y);
        pa::mma_f16(x[1], qa[k], v.z, v.w);
        if (h == 0 && (k & 7) == 3 && fill) wd.chunk(2 * c + (k >> 3));
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) sx[(w * 2 + j) * 32 + lane] = make_float4(x[j][0], x[j][1], x[j][2], x[j][3]);
      pa::bar_sync(1 + hg, 64);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 y = sx[((w ^ 1) * 2 + j) * 32 + lane];
        const float z[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
          s[4 * h + 2 * c + j][e] = sm[kOffVal + h * kTile + 16 * c + 8 * j + 2 * t + (e & 1)] ? __fmul_rn(__fadd_rn(x[j][e], z[e]), a.scale) : -INFINITY;
      }
      if (c == 0) pa::bar_sync(1 + hg, 64);  // read before the next pair is written
    }
  };
  // O += P * V of stage h, the 16 keys of a k-step after the other
  auto pv = [&](auto H, bool fill, const Widen& wd) {
    constexpr int h = decltype(H)::value;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t af[4] = {pk[4 * h + 2 * k][0], pk[4 * h + 2 * k][1], pk[4 * h + 2 * k + 1][0], pk[4 * h + 2 * k + 1][1]};
      const uint32_t at = lb + h * kStageB + k * 16 * kRowB;
      uint4 nx = ldsm4t(at);
#pragma unroll
      for (int n = 0; n < 32; n += 2) {
        const uint4 v = nx;
        if (n < 30) nx = ldsm4t(at + (n + 2) * 16);
        pa::mma_f16(o[n], af, v.x, v.y);
        pa::mma_f16(o[n + 1], af, v.z, v.w);
        if (h == 1 && (n & 15) == 6 && fill) wd.chunk(2 * k + (n >> 4));
      }
    }
  };
  using S0 = std::integral_constant<int, 0>;
  using S1 = std::integral_constant<int, 1>;
  issue_tab(a, sm, p, 0);
  fetch_window(a, sm, p, pos0, 0);
  pa::cp_commit();
  read_q(a.q + (size_t)hg * a.q_stride + (size_t)first * kHeads * kHead, dg, qraw);
  pa::cp_wait_all();
  __syncthreads();
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = row_at(ri), rn = ri + 1 < nrows ? row_at(ri + 1) : r, pn = ri + 1 < nrows ? __ldg(a.pos + rn) : -1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + (ri & 1) * kRope * 4);
    const size_t at = (size_t)hg * a.q_stride + (size_t)r * kHeads * kHead;
    turn_q(qraw, tb, dg, qa);
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    m0 = m1 = -1e30f;
    l0 = l1 = 0.f;
    for (int b = 0; b < nb; ++b) {
      Widen wd;
      if (b < 2) {
        fetch_window(a, sm, p, pos0, 2 * b + 1);
        pa::cp_commit();
      } else {
        wd.begin(sm, b, 1);
      }
      qk(S0{}, b >= 2, wd);
      pa::cp_wait_all();
      __syncthreads();  // stage 1 is full, the block's packed codes are spent
      if (b == 0) {
        for (int i = tid; i < a.kmax / 4; i += kThreads) pa::cp16(sm + kOffTk + i * 16, a.topk + (size_t)r * a.kmax + i * 4, true);
      } else if (b + 1 < nb) {
        issue_picks(a, sm, b + 1);
      }
      if (b == 1 && pn >= 0) {  // the next row: its rotation, and its queries into the L2
        issue_tab(a, sm, pn, (ri + 1) & 1);
        const uint8_t* nq = reinterpret_cast<const uint8_t*>(a.q + (size_t)(tid >> 6) * a.q_stride + (size_t)rn * kHeads * kHead);
#pragma unroll
        for (int i = 0; i < 2; ++i) asm volatile("prefetch.global.L2 [%0];" ::"l"(nq + ((tid & 63) + 64 * i) * 128));
      }
      pa::cp_commit();
      qk(S1{}, false, wd);
      // the lazy maximum, moved by the 16 heads of the group together
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1])), mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
      }
      if (__any_sync(0xffffffffu, b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
        l0 = __fmul_rn(l0, al0);
        l1 = __fmul_rn(l1, al1);
        if (b > 0) {
#pragma unroll
          for (int n = 0; n < 32; ++n) {
            o[n][0] = __fmul_rn(o[n][0], al0);
            o[n][1] = __fmul_rn(o[n][1], al0);
            o[n][2] = __fmul_rn(o[n][2], al1);
            o[n][3] = __fmul_rn(o[n][3], al1);
          }
        }
        m0 = mn0;
        m1 = mn1;
      }
      // P = exp(s - m) in bf16, its sums by 16 keys
      float r0 = 0.f, r1 = 0.f;
#pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 2 * kg; j < 2 * kg + 2; ++j) {
          const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], m0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], m0)));
          const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], m1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], m1)));
          s0 = __fadd_rn(__fadd_rn(s0, p0), p1);
          s1 = __fadd_rn(__fadd_rn(s1, p2), p3);
          pk[j][0] = pa::pack_h2(p0, p1);
          pk[j][1] = pa::pack_h2(p2, p3);
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, x));
          s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, x));
        }
        r0 = kg ? __fadd_rn(r0, s0) : s0;
        r1 = kg ? __fadd_rn(r1, s1) : s1;
      }
      l0 = __fadd_rn(l0, r0);
      l1 = __fadd_rn(l1, r1);
      const bool last = b + 1 == nb;
      pv(S0{}, false, wd);
      pa::cp_wait_all();
      __syncthreads();  // stage 0 is free, the next block's packed codes are in
      if (b == 0) {
        fetch_window(a, sm, p, pos0, 2);
        pa::cp_commit();
      } else if (!last) {
        wd.begin(sm, b + 1, 0);
      } else if (pn >= 0) {
        fetch_window(a, sm, pn, pos0, 0);
        pa::cp_commit();
      }
      pv(S1{}, b > 0 && !last, wd);
      pa::cp_wait_all();
      __syncthreads();  // stage 0 is full, stage 1 is free
    }
    // the next row's q, in under this row's end. Always read (the last row reads its own again): a conditional load would keep its 64 registers alive
    // through the block loop
    read_q(a.q + (size_t)hg * a.q_stride + (size_t)rn * kHeads * kHead, dg, qraw);
    // finish the row: the sink, the division, bf16, the inverse rotation
    const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), m0)));
    const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), m1)));
    const int db = 256 * dg + 64 * t;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const float dd = hh ? d1 : d0;
      uint4* row = reinterpret_cast<uint4*>(a.out + at + (g + 8 * hh) * kHead + db);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int w = (i & 4) * 4 + 4 * j + (i & 3);  // the 16 words of 32 columns as a 4 x 4 table, stored by its columns: wo_a's order (prefill_attn.h)
          wv[j] = finish_pair(__fdiv_rn(o[w][2 * hh], dd), __fdiv_rn(o[w][2 * hh + 1], dd), db + 2 * w, tb);
        }
        row[i] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
      }
    }
    p = pn;
  }
}

// attn_p64_kernel's sums, bit for bit, 32 keys at a time: half of the scores are alive at once, and the registers they leave free are the ones attn_p64_kernel spills.
// What a row's bits depend on is the maximum m that P = exp(s - m) is rounded against. attn_p64_kernel sets it from the first block of 64 keys and moves it only when a later
// score beats it by kLazy. So the window's two blocks are scored whole here too (their first halves' scores wait in shared memory), every half of the picks is
// multiplied out as soon as it is scored, and a row in which a pick's score does beat m by kLazy goes on a list: attn_p64_kernel does it again.
// The half-steps i: keys 32 i .. 32 i + 31 in stage i & 1. While one runs, the next half's keys are made in the other stage, and the packed codes of the one after
// are on their way into the half of kOffPk that the last half-step emptied.
__device__ __forceinline__ void issue_picks32(const P64Args& a, uint8_t* sm, int i) {
  const int h = i & 1, *tk = reinterpret_cast<const int*>(sm + kOffTk) + kTile * (i - 4);
  const int c = threadIdx.x & 15, k0 = threadIdx.x >> 4;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int j = k0 + 16 * it, k = kTile * h + j, e0 = tk[j];
    const bool ok = e0 >= 0;
    const size_t e = ok ? (size_t)e0 : 0;
    pa::cp16(sm + kOffPk + k * 256 + psw(k, c) * 16, a.ckv.kv + e * (kHead / 2) + c * 16, ok);
    if (c < 2) pa::cp16(sm + kOffPs + k * 32 + c * 16, a.ckv.sc + e * 32 + c * 16, ok);
  }
}
__global__ void __launch_bounds__(kThreads, 1) attn_p32_kernel(P64Args a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  const int G = gridDim.x, nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (!nrows) return;
  const uint32_t kv0 = pa::smem_u32(sm) + dg * 512;
  const uint32_t la = kv0 + ((lane & 7) + 8 * (lane >> 4)) * kRowB + ((lane >> 3) & 1) * 16;
  const uint32_t lb = kv0 + ((lane & 7) + 8 * ((lane >> 3) & 1)) * kRowB + (lane >> 4) * 16;
  float4* sx = reinterpret_cast<float4*>(sm + kOffSx);
  // a first half's scores while its second half is scored: the two warps of a group have the same ones, one writes. In the place of the picks' second half, empty then
  float4* park = reinterpret_cast<float4*>(sm + kOffPk + kTile * kHead / 2) + (hg * 32 + lane) * 4;
  const int pos0 = __ldg(a.pos);
  int p = __ldg(a.pos + blockIdx.x);
  uint4 qraw[2][8];
  uint32_t qa[16][4];
  float o[32][4];
  issue_tab(a, sm, p, 0);
  fetch_window(a, sm, p, pos0, 0);
  pa::cp_commit();
  read_q(a.q + (size_t)hg * a.q_stride + (size_t)blockIdx.x * kHeads * kHead, dg, qraw);
  pa::cp_wait_all();
  __syncthreads();
  // Q * K of stage h, its 32 keys' four tiles side by side (four sums on their way at once: none waits for its own last step), then the two halves of the dims trade
  // their scores, two tiles at a time
  auto qk = [&](auto H, float (&s)[4][4], bool fill, const Widen& wd) {
    constexpr int h = decltype(H)::value;
    const uint32_t k0 = la + h * kStageB, k1 = k0 + 16 * kRowB;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    uint4 n0 = ldsm4(k0), n1 = ldsm4(k1);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint4 v0 = n0, v1 = n1;
      if (k < 15) n0 = ldsm4(k0 + (k + 1) * 32);
      pa::mma_f16(s[0], qa[k], v0.x, v0.y);
      pa::mma_f16(s[1], qa[k], v0.z, v0.w);
      if (k < 15) n1 = ldsm4(k1 + (k + 1) * 32);
      pa::mma_f16(s[2], qa[k], v1.x, v1.y);
      pa::mma_f16(s[3], qa[k], v1.z, v1.w);
      if ((k & 3) == 1 && fill) wd.chunk(k >> 2);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int j = 0; j < 2; ++j) sx[(w * 2 + j) * 32 + lane] = make_float4(s[2 * c + j][0], s[2 * c + j][1], s[2 * c + j][2], s[2 * c + j][3]);
      pa::bar_sync(1 + hg, 64);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 y = sx[((w ^ 1) * 2 + j) * 32 + lane];
        const float z[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
          s[2 * c + j][e] = sm[kOffVal + h * kTile + 16 * c + 8 * j + 2 * t + (e & 1)] ? __fmul_rn(__fadd_rn(s[2 * c + j][e], z[e]), a.scale) : -INFINITY;
      }
      if (c == 0) pa::bar_sync(1 + hg, 64);  // read before the next pair is written
    }
  };
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, r0 = 0.f, r1 = 0.f;
  auto top = [&](const float (&s)[4][4], float& mx0, float& mx1) {
    mx0 = mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1])), mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
  };
  // P = exp(s - m) in bf16, its sums by 16 keys, and O += P * V of stage h: the h-th half of a block of 64 keys
  auto pv = [&](auto H, const float (&s)[4][4], bool fill, const Widen& wd) {
    constexpr int h = decltype(H)::value;
    uint32_t pk[4][2];
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int j = 2 * kg; j < 2 * kg + 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], m0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], m0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], m1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], m1)));
        s0 = __fadd_rn(__fadd_rn(s0, p0), p1);
        s1 = __fadd_rn(__fadd_rn(s1, p2), p3);
        pk[j][0] = pa::pack_h2(p0, p1);
        pk[j][1] = pa::pack_h2(p2, p3);
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, x));
        s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, x));
      }
      r0 = h == 0 && kg == 0 ? s0 : __fadd_rn(r0, s0);
      r1 = h == 0 && kg == 0 ? s1 : __fadd_rn(r1, s1);
    }
    if (h == 1) l0 = __fadd_rn(l0, r0), l1 = __fadd_rn(l1, r1);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t af[4] = {pk[2 * k][0], pk[2 * k][1], pk[2 * k + 1][0], pk[2 * k + 1][1]};
      const uint32_t va = lb + h * kStageB + k * 16 * kRowB;
      uint4 nx = ldsm4t(va);
#pragma unroll
      for (int n = 0; n < 32; n += 2) {
        const uint4 v = nx;
        if (n < 30) nx = ldsm4t(va + (n + 2) * 16);
        pa::mma_f16(o[n], af, v.x, v.y);
        pa::mma_f16(o[n + 1], af, v.z, v.w);
        if ((n & 15) == 6 && fill) wd.chunk(2 * k + (n >> 4));
      }
    }
  };
  using S0 = std::integral_constant<int, 0>;
  using S1 = std::integral_constant<int, 1>;
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = blockIdx.x + ri * G, pn = r + G < a.rows ? __ldg(a.pos + r + G) : -1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + (ri & 1) * kRope * 4);
    const size_t at = (size_t)hg * a.q_stride + (size_t)r * kHeads * kHead;
    turn_q(qraw, tb, dg, qa);
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    l0 = l1 = 0.f;
    bool bad = false;
    float s[4][4], mx0, mx1;
    Widen wd;
    // The window's two blocks: a block's 64 keys are scored before any is rounded, so the maximum moves as attn_p64_kernel moves it, at the first block and, with the row's
    // nearest keys, often at the second
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
      fetch_window(a, sm, p, pos0, 2 * b + 1);
      if (b == 0)
        for (int j = tid; j < a.kmax / 4; j += kThreads) pa::cp16(sm + kOffTk + j * 16, a.topk + (size_t)r * a.kmax + j * 4, true);
      else if (a.nb > 2) issue_picks32(a, sm, 4);
      pa::cp_commit();
      qk(S0{}, s, false, wd);
      float my0, my1;
      top(s, my0, my1);
      if (dg == 0)
#pragma unroll
        for (int j = 0; j < 4; ++j) park[j] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
      pa::cp_wait_all();
      __syncthreads();
      qk(S1{}, s, false, wd);
      top(s, mx0, mx1);
      mx0 = fmaxf(mx0, my0), mx1 = fmaxf(mx1, my1);
      if (__any_sync(0xffffffffu, b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {
        const float mn0 = fmaxf(b ? m0 : -1e30f, mx0), mn1 = fmaxf(b ? m1 : -1e30f, mx1);
        if (b) {
          const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
          l0 = __fmul_rn(l0, al0);
          l1 = __fmul_rn(l1, al1);
#pragma unroll
          for (int n = 0; n < 32; ++n) {
            o[n][0] = __fmul_rn(o[n][0], al0);
            o[n][1] = __fmul_rn(o[n][1], al0);
            o[n][2] = __fmul_rn(o[n][2], al1);
            o[n][3] = __fmul_rn(o[n][3], al1);
          }
        }
        m0 = mn0, m1 = mn1;
      }
      {
        float s0[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 y = park[j];
          s0[j][0] = y.x, s0[j][1] = y.y, s0[j][2] = y.z, s0[j][3] = y.w;
        }
        pv(S0{}, s0, false, wd);
      }
      pa::cp_wait_all();
      __syncthreads();  // stage 0 is free
      if (b == 0) {
        fetch_window(a, sm, p, pos0, 2);
      } else if (a.nb > 2) {
        issue_picks32(a, sm, 5);
        wd.begin(sm, 2, 0);
      } else if (pn >= 0) {
        fetch_window(a, sm, pn, pos0, 0);
      }
      if (b == 1 && pn >= 0) {  // the next row: its rotation, and its queries into the L2
        issue_tab(a, sm, pn, (ri + 1) & 1);
        const uint8_t* nq = reinterpret_cast<const uint8_t*>(a.q + (size_t)(tid >> 6) * a.q_stride + (size_t)(r + G) * kHeads * kHead);
#pragma unroll
        for (int j = 0; j < 2; ++j) asm volatile("prefetch.global.L2 [%0];" ::"l"(nq + ((tid & 63) + 64 * j) * 128));
      }
      pa::cp_commit();
      pv(S1{}, s, b == 1 && a.nb > 2, wd);
      pa::cp_wait_all();
      __syncthreads();
    }
    for (int b = 2; b < a.nb; ++b) {
      const bool last = b + 1 == a.nb;
      // the block's first half; under it the second half's keys, and the codes of the next block's first half
      wd.begin(sm, b, 1);
      if (!last) issue_picks32(a, sm, 2 * b + 2);
      pa::cp_commit();
      qk(S0{}, s, true, wd);
      top(s, mx0, mx1);
      bad |= mx0 > m0 + kLazy || mx1 > m1 + kLazy;
      pv(S0{}, s, false, wd);
      pa::cp_wait_all();
      __syncthreads();
      // its second half; under it the next block's first half, and the codes of its second
      if (!last) wd.begin(sm, b + 1, 0), issue_picks32(a, sm, 2 * b + 3);
      else if (pn >= 0) fetch_window(a, sm, pn, pos0, 0);
      pa::cp_commit();
      qk(S1{}, s, !last, wd);
      top(s, mx0, mx1);
      bad |= mx0 > m0 + kLazy || mx1 > m1 + kLazy;
      pv(S1{}, s, false, wd);
      pa::cp_wait_all();
      __syncthreads();
    }
    read_q(a.q + at + (pn >= 0 ? (size_t)G * kHeads * kHead : 0), dg, qraw);  // always, as in attn_p64_kernel: conditional, it spills four times as much
    if (__syncthreads_or(bad)) {  // attn_p64_kernel does the row again: nothing of it is stored here
      if (tid == 0) a.redo[1 + atomicAdd(a.redo, 1)] = r;
      p = pn;
      continue;
    }
    // finish the row: the sink, the division, bf16, the inverse rotation
    const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), m0)));
    const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), m1)));
    const int db = 256 * dg + 64 * t;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const float dd = hh ? d1 : d0;
      uint4* row = reinterpret_cast<uint4*>(a.out + at + (g + 8 * hh) * kHead + db);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int w = (i & 4) * 4 + 4 * j + (i & 3);  // the 16 words of 32 columns as a 4 x 4 table, stored by its columns: wo_a's order (prefill_attn.h)
          wv[j] = finish_pair(__fdiv_rn(o[w][2 * hh], dd), __fdiv_rn(o[w][2 * hh + 1], dd), db + 2 * w, tb);
        }
        row[i] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
      }
    }
    p = pn;
  }
}

}  // namespace

void sparse_attn_p64(const uint16_t* q_pre, size_t stride, const int* pos, int rows, attn::Rope table, attn::Window win, attn::Compressed ckv,
                     const int* topk, int kmax, const float* sink, uint8_t* wide, uint16_t* out, cudaStream_t s, int win_lo) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_p64: kmax %d", kmax);
  if (rows <= 0) return;
  P64Args a{};
  a.q = q_pre, a.q_stride = stride, a.pos = pos, a.rows = rows, a.table = table, a.wide = wide, a.ckv = ckv, a.topk = topk;
  a.kmax = kmax, a.nb = 2 + kmax / kBlk, a.win_lo = win_lo, a.sink = sink, a.scale = (float)std::pow(512.0, -0.5), a.out = out;
  static const bool by32 = [] { const char* e = getenv("DSK_ATTN_P32"); return !e || atoi(e) != 0; }();  // 0: 64 keys at a time, every row; for measuring and as the test's reference
  int* redo = reinterpret_cast<int*>(wide + ((size_t)rows + kWindow - 1) * kWideB);
  k_wide_keys<<<nsm, kThreads, 0, s>>>(win, pos, rows + kWindow - 1, win_lo, wide, redo);
  if (by32) {
    a.redo = redo;
    attn_p32_kernel<<<std::min(rows, nsm), kThreads, kSmem, s>>>(a);
  }
  attn_p64_kernel<<<std::min(rows, nsm), kThreads, kSmem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
