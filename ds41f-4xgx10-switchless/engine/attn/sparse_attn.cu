// Sparse attention over a row's window and its selected compressed entries (MQA: one 512-wide latent
// per key serves all 16 local heads as both K and V). Online softmax in blocks of 64 keys as the
// reference's tilelang kernel: running max from -1e30, fp32 P summed, P rounded to bf16 for PV, the
// sink added to the denominator at the end. Keys are dequantised to bf16 in shared memory (exactly:
// e4m3 x 2^k and e2m1 x e4m3 both fit bf16) and multiplied with bf16 mma.sync m16n8k16.
#include <cmath>
#include <cstdlib>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"

namespace attn {
namespace {

constexpr int kBlk = 64;          // keys per block
constexpr int kRowS = kHead + 8;  // padded smem row (bf16 elements): 16 B shift per row, no ldmatrix conflicts
constexpr int kPS = kBlk + 8;
constexpr int kWinBlocks = kWindow / kBlk;
constexpr int kWinBlocksMax = 3;     // with explicit bounds: up to 192 window keys (DSpark: 128 main + the 5 drafts)
constexpr size_t kAttnSmem = (size_t)(kHeads + kBlk) * kRowS * 2 + kHeads * kPS * 2 + 2 * 4 * kHeads * 4 + kBlk * 4;

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { return (uint32_t)f2bf(lo) | (uint32_t)f2bf(hi) << 16; }

struct AttnArgs {
  const uint16_t* q;
  const int* pos;
  WinBounds wb;
  Rope table;
  Window win;
  Compressed ckv;
  const int* topk;
  int kmax;
  const float* sink;
  float scale;
  int nwin, nblocks, per_split, splits;
  uint16_t* out;
  float* po;
  float* pml;
  int old;             // kOldPicks, kOldWindow (attn.h)
};

// o (bf16) of heads h, dims (d, d+1), with the inverse RoPE on dims 448..511 applied to the bf16 values
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, bool rope, float2 cs) {
  uint32_t w = pair_bf16(x0, x1);
  if (rope) {
    x0 = pair_lo(w), x1 = pair_hi(w);
    rope_pair(x0, x1, cs.x, cs.y, true);
    w = pair_bf16(x0, x1);
  }
  return w;
}
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const RopeRow& tb) {
  bool rope = d >= kHead - kRope;
  return finish_pair(x0, x1, rope, rope ? tb[(d - (kHead - kRope)) >> 1] : make_float2(0.f, 0.f));
}

// The act_quant scale of 32 dims that T lanes side by side hold (4: a quad; 8: two).
__device__ __forceinline__ float quad_max(float m) {
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  return fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
}
template <int T>
__device__ __forceinline__ float block_scale(float a, float b, float c = 0.f, float d = 0.f) {
  float m = quad_max(fmaxf(fmaxf(a, b), fmaxf(c, d)));
  if (T == 8) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  return fp8_block_scale(m);
}

// DSGB10_SPARSE_LB1 (a CMake option, off; adapted from
// tu95/tu95-dgx-ds4.1, MIT): __launch_bounds__(128, 1). It
// changes the registers and the schedule, never a sum.
#ifdef DSGB10_SPARSE_LB1
#define DSGB10_ATTN_BOUNDS __launch_bounds__(128, 1)
#else
#define DSGB10_ATTN_BOUNDS __launch_bounds__(128)
#endif

// grid (splits, rows), 4 warps. Block b of a row: b < nwin are window positions wlo + 64b + i (up to whi),
// the rest compressed entries topk[r][64(b-nwin) + i]. Warp w scores keys 16w..16w+15 and owns output dims
// 128w..128w+127.
// PAIR: writes this split's partials, starts the next
__device__ __forceinline__ void next_split(const AttnArgs& a, int r, int& split, float& m0, float& m1, float& l0, float& l1, float (&o)[16][4]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const size_t base = ((size_t)r * a.splits + split) * kHeads;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int d = warp * 128 + i * 8 + 2 * t;
    *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
    *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
    o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  }
  if (warp == 0 && t == 0) {
    *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
  }
  m0 = m1 = -1e30f, l0 = l1 = 0.f;
  ++split;
}

// PAIR: block x takes splits 2x and 2x + 1
template <bool PAIR>
__global__ void DSGB10_ATTN_BOUNDS attn_kernel(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];  // e2m1_to_f by table: the compressed blocks' decode is ALU-bound otherwise
  pdl_trigger();
  if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  if (!a.old) pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);  // [16][kRowS]
  uint16_t* ks = qs + kHeads * kRowS;                    // [64][kRowS]
  uint16_t* ps = ks + kBlk * kRowS;                      // [16][kPS]
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  int r = blockIdx.y, split = PAIR ? 2 * blockIdx.x : blockIdx.x;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int p = a.pos[r];
  const Window win = win_at(a.win, r);  // the row's session's
  const Compressed ckv = ckv_at(a.ckv, r);
  int whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const RopeRow tb{a.table, p, rope_off(a.table, r)};
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g and g+8 (every warp keeps the same copy)
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  int b0 = split * a.per_split, b1 = min(a.nblocks, b0 + (PAIR ? 2 : 1) * a.per_split);
  // Blocks past this row's window are skipped (uniform in the CTA); the others run in order.
  auto skipped = [&](int bk) { return bk < a.nwin && wlo + bk * kBlk > whi; };
  auto first_live = [&](int bk) {
    while (bk < b1 && skipped(bk)) ++bk;
    return bk;
  };
  // A block's keys are fetched one block ahead: the positions first (lane k < 16 holds key k's, -1 = none), then
  // every key's codes and scale at once. The next block's fetch is issued as soon as this block's codes are
  // dequantised, so its loads overlap the block's scores, softmax and PV. A compressed block's codes (8 bytes a
  // lane) sit in .x, .y of the uint4 that holds a window block's 16.
  int my_kp = -1;
  uint4 kc[16];
  uint32_t ke[16];
  auto fetch = [&](int bk) {
    my_kp = -1;
    if (lane < 16) {
      int key = warp * 16 + lane;
      if (bk < a.nwin) {
        int kp = wlo + bk * kBlk + key;
        my_kp = kp <= whi ? kp : -1;
      } else {
        my_kp = a.topk[(size_t)r * a.kmax + (bk - a.nwin) * kBlk + key];
      }
    }
    if (bk < a.nwin) {  // e4m3 x ue8m0 per 32: lane holds elements 16 lane .. +15
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk), slot = (kp - win.base) & win.mask;
        kc[kk] = kp >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + lane * 16)
                         : make_uint4(0, 0, 0, 0);
        ke[kk] = kp >= 0 ? win.sc[slot * 16 + lane / 2] : 127u;
      }
    } else {  // e2m1 x e4m3 per 16: lane holds elements 16 lane .. +15
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk);
        const uint2 v = kp >= 0 ? *reinterpret_cast<const uint2*>(ckv.kv + (size_t)kp * (kHead / 2) + lane * 8)  // kp: a pool entry
                                : make_uint2(0, 0);
        kc[kk] = make_uint4(v.x, v.y, 0u, 0u);
        ke[kk] = kp >= 0 ? ckv.sc[(size_t)kp * 32 + lane] : 0u;
      }
    }
  };
  int blk = first_live(b0);
  const bool ahead = blk < b1 && (blk < a.nwin ? blk == 0 && wlo == p - (kWindow - 1) && (a.old & kOldWindow) : (a.old & kOldPicks) != 0);  // the first block is an old one
  if (a.old && !ahead) pdl_wait();
  if (blk < b1) fetch(blk);
  if (ahead) pdl_wait();
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 128; ++it) {  // every load in flight at once
    int i = threadIdx.x + 128 * it;
    int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }
  while (blk < b1) {
    if constexpr (PAIR)
      while (blk >= (split + 1) * a.per_split) next_split(a, r, split, m0, m1, l0, l1, o);
    __syncthreads();  // the previous block's ks/ps are consumed (and qs is ready)
    if (lane < 16) kvalid[warp * 16 + lane] = my_kp >= 0;
    if (blk < a.nwin) {
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float s = ue8m0_to_f(ke[kk]);
        const uint32_t cw[4] = {kc[kk].x, kc[kk].y, kc[kk].z, kc[kk].w};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b = cw[j >> 1] >> (16 * (j & 1));
          w[j] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float s = e4m3_to_f(ke[kk]);
        const uint32_t cw[2] = {kc[kk].x, kc[kk].y};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b = cw[j >> 2] >> (8 * (j & 3));
          w[j] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
    const int nxt = first_live(blk + 1);
    if (nxt < b1) fetch(nxt);
    __syncthreads();
    // S = q . k for this warp's 16 keys (two n-tiles), all 16 heads
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 8
    for (int kk = 0; kk < kHead / 16; ++kk) {
      uint32_t af[4], bf[4];
      ldsm_x4(af, qs + (lane & 15) * kRowS + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kRowS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_bf16(s[0], af, bf[0], bf[1]);
      mma_bf16(s[1], af, bf[2], bf[3]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        if (j < 2)
          mx0 = fmaxf(mx0, s[nt][j]);
        else
          mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) {
      red[4 * kHeads + warp * kHeads + g] = sum0;
      red[4 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0;
    m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1);
      o[i][3] = __fmul_rn(o[i][3], al1);
    }
    // O += P V over the block's 64 keys, this warp's 128 dims
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kRowS + warp * 128 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af, bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af, bf[2], bf[3]);
      }
    }
    blk = nxt;
  }
  if constexpr (PAIR) {
    const int s1 = min(a.splits, 2 * (int)blockIdx.x + 2);
    while (split < s1) next_split(a, r, split, m0, m1, l0, l1, o);
  } else if (a.splits == 1) {
    float d0 = __fadd_rn(l0, expf(__fsub_rn(a.sink[g], m0))), d1 = __fadd_rn(l1, expf(__fsub_rn(a.sink[g + 8], m1)));
    uint16_t* orow = a.out + (size_t)r * kHeads * kHead;
    uint32_t v[16][2];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int d = warp * 128 + i * 8 + 2 * t;
      v[i][0] = finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
      v[i][1] = finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float sc = block_scale<4>(pair_absmax(v[4 * b][h]), pair_absmax(v[4 * b + 1][h]), pair_absmax(v[4 * b + 2][h]), pair_absmax(v[4 * b + 3][h])), inv = scale_inv(sc);
#pragma unroll
        for (int i = 4 * b; i < 4 * b + 4; ++i)
          *reinterpret_cast<uint32_t*>(orow + (g + 8 * h) * kHead + warp * 128 + i * 8 + 2 * t) = pair_round(v[i][h], sc, inv);
      }
  } else {
    size_t base = ((size_t)r * a.splits + split) * kHeads;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int d = warp * 128 + i * 8 + 2 * t;
      *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
      *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
    }
    if (warp == 0 && t == 0) {
      *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
      *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
    }
  }
}

// one CTA per (row, head): merge the splits' (m, l, O), add the sink, normalise, inverse RoPE (the sink loads
// before the PDL wait)
__global__ void __launch_bounds__(128) attn_combine_kernel(const float* po, const float* pml, const float* sink,
                                                           const int* pos, Rope table, int splits,
                                                           uint16_t* out) {
  int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x * 4;
  pdl_trigger();
  float sk = sink[h];
  pdl_wait();
  const RopeRow tb{table, pos[r], rope_off(table, r)};
  bool rope = d >= kHead - kRope;
  float2 cs0 = make_float2(0.f, 0.f), cs1 = cs0;
  if (rope) {
    cs0 = tb[(d - (kHead - kRope)) >> 1];
    cs1 = tb[(d + 2 - (kHead - kRope)) >> 1];
  }
  size_t base = (size_t)r * splits * kHeads + h;
  float m = -1e30f;
  for (int s = 0; s < splits; ++s) m = fmaxf(m, pml[(base + (size_t)s * kHeads) * 2]);
  float l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < splits; ++s) {
    float2 ml = *reinterpret_cast<const float2*>(pml + (base + (size_t)s * kHeads) * 2);
    float f = expf(__fsub_rn(ml.x, m));
    l = __fadd_rn(l, __fmul_rn(ml.y, f));
    float4 v = *reinterpret_cast<const float4*>(po + (base + (size_t)s * kHeads) * kHead + d);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(v.x, f));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(v.y, f));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(v.z, f));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(v.w, f));
  }
  l = __fadd_rn(l, expf(__fsub_rn(sk, m)));
  uint32_t w0 = finish_pair(__fdiv_rn(acc[0], l), __fdiv_rn(acc[1], l), rope, cs0);
  uint32_t w1 = finish_pair(__fdiv_rn(acc[2], l), __fdiv_rn(acc[3], l), rope, cs1);
  const float sc = block_scale<8>(pair_absmax(w0), pair_absmax(w1)), inv = scale_inv(sc);
  *reinterpret_cast<uint2*>(out + ((size_t)r * kHeads + h) * kHead + d) = make_uint2(pair_round(w0, sc, inv), pair_round(w1, sc, inv));
}

// ---- a whole row in one block (steps of many rows) ----
// attn_kernel gives each 64-key block of a row a CTA, merged
// through memory by attn_combine_kernel. Here one CTA does a
// row: it scores all blocks first, for the row's maximum, then
// adds their sums in the combine's order, in registers: the
// same bits. Blocks without a key are left out.
// C: the CTAs of a row, a thread block cluster where SMs are left (row_attn_parts). Each scores every C-th block and gives the others its P, maxima and sums; then
// each adds up its share of the output's dims, over all blocks, for which it reads that part of the keys only.
constexpr int kRowThreads = 512, kRowWarps = kRowThreads / 32, kRowBlocks = 2 + 512 / kBlk;
struct RowSmem {  // of the 99 KB a CTA may have
  uint16_t ks[kBlk][kRowS];  // a block's keys, bf16
  union {
    struct {
      uint16_t q[kHeads][kRowS];
      float s[kHeads][kBlk];  // a block's scores
    } a;                      // while the keys are scored, then
    uint16_t p[kRowBlocks][kHeads][kPS];
  };
  uint4 lut[256];                 // by a scale byte: the bf16 values of the e2m1 magnitudes 0..7, their low bytes (x, y) and high bytes (z, w)
  int kp[kRowBlocks][kBlk];       // the keys' positions or pool entries, -1: none
  float m[kRowBlocks][kHeads], l[kRowBlocks][kHeads];  // each block's maximum and sum
  float top[kRowWarps][kHeads];                        // the output's largest magnitudes, by warp
  int live[kRowBlocks], list[kRowBlocks];              // the blocks with a key, in order
  float2 rope[kRope / 2];                              // the row's rotation (one place that computes it: it is much code)
};
static_assert(sizeof(RowSmem) <= 101376, "attn_row_kernel: an SM's shared memory");
// every thread of the row's CTAs has come here, and sees what the others wrote before
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ int cluster_rank() {
  uint32_t r;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
template <class T>
__device__ __forceinline__ T* cluster_at(T* p, int rank) {  // the same shared memory of another CTA of the cluster
  uint64_t d;
  asm("mapa.u64 %0, %1, %2;" : "=l"(d) : "l"(reinterpret_cast<uint64_t>(p)), "r"(rank));
  return reinterpret_cast<T*>(d);
}
// 16 e2m1 codes x their scale, as bf16: the eight words attn_kernel makes with a table look-up and a product an element
__device__ __forceinline__ void dec_e2m1(uint32_t (&w)[8], uint32_t x, uint32_t y, uint4 t) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t c = h ? y : x, c4 = c << 4;  // the even codes' signs are c4's bytes' top bits, the odd ones' c's
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t i = (q ? c >> 16 : c) & 0x7777u;
      const uint32_t lo = __byte_perm(t.x, t.y, i), hi = __byte_perm(t.z, t.w, i) ^ (__byte_perm(c4, c, q ? 0x7362u : 0x5140u) & 0x80808080u);
      w[4 * h + 2 * q] = __byte_perm(lo, hi, 0x5140u);
      w[4 * h + 2 * q + 1] = __byte_perm(lo, hi, 0x7362u);
    }
  }
}
// 16 e4m3 codes x 2^(e - 127), as bf16: the exponents add up; codes with exponent 0 and far scales take the products
__device__ __forceinline__ void dec_e4m3(uint32_t (&w)[8], uint4 v, uint32_t e) {
  const uint32_t cw[4] = {v.x, v.y, v.z, v.w};
  uint32_t zero = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x = cw[i] & 0x78787878u;
    zero |= (x - 0x01010101u) & ~x & 0x80808080u;
  }
  if (zero || e < 16u || e > 240u) {
    const float s = ue8m0_to_f((uint8_t)e);
    for (int j = 0; j < 8; ++j) {
      const uint32_t b = cw[j >> 1] >> (16 * (j & 1));
      w[j] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
    }
    return;
  }
  const uint32_t add = ((e - 7u) << 7) * 0x00010001u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t q = __byte_perm(cw[j >> 1], 0u, j & 1 ? 0x4342u : 0x4140u);
    w[j] = (((q << 4) & 0x07f007f0u) + add) | ((q << 8) & 0x80008000u);
  }
}
template <int C>
__global__ void __launch_bounds__(kRowThreads, 1) attn_row_kernel(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  RowSmem& sm = *reinterpret_cast<RowSmem*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, r = blockIdx.x / C, part = C > 1 ? cluster_rank() : 0;
  pdl_trigger();
  {
    uint32_t w[4] = {0, 0, 0, 0};
    const float s = e4m3_to_f((uint8_t)tid);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t v = f2bf(__fmul_rn(e2m1_to_f(i), s));
      w[i >> 2] |= (v & 0xffu) << (8 * (i & 3)), w[2 + (i >> 2)] |= (v >> 8) << (8 * (i & 3));
    }
    if (tid < 256) sm.lut[tid] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  const float sk0 = a.sink[g], sk1 = a.sink[g + 8];
  constexpr int kQ = kHeads * kHead / 8 / kRowThreads;
  uint4 qv[kQ];
  auto wait_q = [&] {  // the kernel before is done: its q
    pdl_wait();
#pragma unroll
    for (int it = 0; it < kQ; ++it) qv[it] = reinterpret_cast<const uint4*>(a.q + (size_t)r * kHeads * kHead)[tid + kRowThreads * it];
  };
  const bool old = a.old & kOldPicks;
  if (!old) wait_q();
  const int p = a.pos[r], whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const Window win = win_at(a.win, r);  // the row's session's
  const Compressed ckv = ckv_at(a.ckv, r);
  if (tid < kRope / 2) {
    const RopeRow tb{a.table, p, rope_off(a.table, r)};
    sm.rope[tid] = tb[tid];
  }
  for (int i = tid; i < a.nblocks * kBlk; i += kRowThreads)
    sm.kp[i / kBlk][i % kBlk] = i < a.nwin * kBlk ? (wlo + i <= whi ? wlo + i : -1) : a.topk[(size_t)r * a.kmax + i - a.nwin * kBlk];
  __syncthreads();
  for (int b = warp; b < a.nblocks; b += kRowWarps) {
    const bool any = __any_sync(~0u, sm.kp[b][lane] >= 0 || sm.kp[b][lane + 32] >= 0);
    if (lane == 0) sm.live[b] = any;
  }
  __syncthreads();
  const bool mine = lane < a.nblocks && sm.live[min(lane, kRowBlocks - 1)];
  const uint32_t mask = __ballot_sync(~0u, mine);
  if (warp == 0 && mine) sm.list[__popc(mask & ((1u << lane) - 1u))] = lane;
  __syncthreads();
  const int n = __popc(mask);
  // A thread holds 16 elements of kKeys / P keys of a block: of all 512 (P 1), or of this CTA's P-th of them. Their codes come a block ahead.
  constexpr int kKeys = kBlk * kHead / 16 / kRowThreads, kPart = kHead / C;
  uint4 kc[kKeys];
  uint32_t ke[kKeys];
  auto place = [&]<int P>(int j, int& key, int& eo) {
    const int it = tid + kRowThreads * j;
    key = it / (32 / P), eo = (P > 1 ? part * kPart : 0) + it % (32 / P) * 16;
  };
  auto fetch = [&]<int P>(int i) {
    const int b = sm.list[i];
    const bool window = b < a.nwin;
#pragma unroll
    for (int j = 0; j < kKeys / P; ++j) {
      int key, eo;
      place.template operator()<P>(j, key, eo);
      const int k = sm.kp[b][key];
      if (window) {
        const int slot = (k - win.base) & win.mask;
        kc[j] = k >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + eo) : make_uint4(0, 0, 0, 0);
        ke[j] = k >= 0 ? win.sc[slot * 16 + eo / 32] : 127u;
      } else {
        const uint2 v = k >= 0 ? *reinterpret_cast<const uint2*>(ckv.kv + (size_t)k * (kHead / 2) + eo / 2) : make_uint2(0, 0);
        kc[j] = make_uint4(v.x, v.y, 0u, 0u);
        ke[j] = k >= 0 ? ckv.sc[(size_t)k * 32 + eo / 16] : 0u;
      }
    }
  };
  auto decode = [&]<int P>(int i) {
    const bool window = sm.list[i] < a.nwin;
#pragma unroll
    for (int j = 0; j < kKeys / P; ++j) {
      int key, eo;
      place.template operator()<P>(j, key, eo);
      uint32_t w[8];
      if (window) dec_e4m3(w, kc[j], ke[j]);
      else dec_e2m1(w, kc[j].x, kc[j].y, sm.lut[ke[j]]);
      // 32 bytes a thread, in two stores: every other four threads begin with their second half, or eight threads a store would share a 16-byte column of the memory's banks
      uint4* dst = reinterpret_cast<uint4*>(&sm.ks[key][eo]);
      const int f = (lane >> 2) & 1;
      dst[f] = f ? make_uint4(w[4], w[5], w[6], w[7]) : make_uint4(w[0], w[1], w[2], w[3]);
      dst[f ^ 1] = f ? make_uint4(w[0], w[1], w[2], w[3]) : make_uint4(w[4], w[5], w[6], w[7]);
    }
  };
  // ---- the scores of every key, each block's maximum, sum and P; from the last block to the first, whose keys then stay for the sums
  const int hd = warp + 8 * (lane >> 4), k0 = 16 * ((lane >> 2) & 3) + 2 * t;  // of the scores: a warp heads warp and warp + 8, a lane four keys of a head
  uint2 pk[kRowBlocks];
  const int last = n - 1 - part < 0 ? -1 : (n - 1 - part) / C * C + part;  // this CTA's blocks: part, part + C, ..
  const bool ahead = old && last >= C && sm.list[last - C] >= a.nwin;  // the first two blocks are picks
  if (old && !ahead) wait_q();
  if (last >= 0) fetch.template operator()<1>(last);
  for (int i = last; i >= 0; i -= C) {
    __syncthreads();  // the block before is read
    decode.template operator()<1>(i);
    if (i >= C) fetch.template operator()<1>(i - C);
    else if (C == 1 && n > 1) fetch.template operator()<1>(1);
    if (i == last) {
      if (ahead) wait_q();
#pragma unroll
      for (int it = 0; it < kQ; ++it) {
        const int i = tid + kRowThreads * it, h = i >> 6, c = (i & 63) * 8;
        if (c >= kHead - kRope) {
          uint32_t w[4] = {qv[it].x, qv[it].y, qv[it].z, qv[it].w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
            const float2 cs = sm.rope[((c - (kHead - kRope)) >> 1) + j];
            rope_pair(x0, x1, cs.x, cs.y, false);
            w[j] = pack_bf16(x0, x1);
          }
          qv[it] = make_uint4(w[0], w[1], w[2], w[3]);
        }
        *reinterpret_cast<uint4*>(&sm.a.q[h][c]) = qv[it];
      }
    }
    __syncthreads();
    if (warp < 8) {  // an MMA scores eight keys
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int kk = 0; kk < kHead / 16; kk += 2) {
      uint32_t a0[4], a1[4], bf[4];
      ldsm_x4(a0, sm.a.q[lane & 15] + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, sm.ks[8 * warp + (lane & 7)] + kk * 16 + (lane >> 3) * 8);
      ldsm_x4(a1, sm.a.q[lane & 15] + kk * 16 + 16 + (lane >> 4) * 8);
      mma_bf16(s, a0, bf[0], bf[1]);
      mma_bf16(s, a1, bf[2], bf[3]);
    }
    {
      const int key = 8 * warp + 2 * t;
      const int* kp = sm.kp[sm.list[i]] + key;
      const bool v0 = kp[0] >= 0, v1 = kp[1] >= 0;
      *reinterpret_cast<float2*>(&sm.a.s[g][key]) = make_float2(v0 ? __fmul_rn(s[0], a.scale) : -INFINITY, v1 ? __fmul_rn(s[1], a.scale) : -INFINITY);
      *reinterpret_cast<float2*>(&sm.a.s[g + 8][key]) = make_float2(v0 ? __fmul_rn(s[2], a.scale) : -INFINITY, v1 ? __fmul_rn(s[3], a.scale) : -INFINITY);
    }
    }
    __syncthreads();
    if (warp >= 8) continue;
    const float2 s0 = *reinterpret_cast<const float2*>(&sm.a.s[hd][k0]), s1 = *reinterpret_cast<const float2*>(&sm.a.s[hd][k0 + 8]);
    float mx = fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    mx = fmaxf(-1e30f, mx);
    const float p0 = expf(__fsub_rn(s0.x, mx)), p1 = expf(__fsub_rn(s0.y, mx)), p2 = expf(__fsub_rn(s1.x, mx)), p3 = expf(__fsub_rn(s1.y, mx));
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3);
    sum = __fadd_rn(sum, __shfl_xor_sync(~0u, sum, 1));
    sum = __fadd_rn(sum, __shfl_xor_sync(~0u, sum, 2));
    float bs = __shfl_sync(~0u, sum, lane & 16);
#pragma unroll
    for (int w = 1; w < 4; ++w) bs = __fadd_rn(bs, __shfl_sync(~0u, sum, (lane & 16) + 4 * w));
    if ((lane & 15) == 0) sm.m[i][hd] = mx, sm.l[i][hd] = bs;
    pk[i] = make_uint2(pack_bf16(p0, p1), pack_bf16(p2, p3));
  }
  if (C > 1 && n > 0) fetch.template operator()<C>(0);
  if (C == 1) __syncthreads();  // q and the scores are read
  else cluster_sync();          // in every CTA of the row
  for (int i = part; i < n && warp < 8; i += C)
#pragma unroll
    for (int q = 0; q < C; ++q) {
      RowSmem* const to = C > 1 ? cluster_at(&sm, q) : &sm;
      *reinterpret_cast<uint32_t*>(&to->p[i][hd][k0]) = pk[i].x;
      *reinterpret_cast<uint32_t*>(&to->p[i][hd][k0 + 8]) = pk[i].y;
      if (C > 1 && q != part && (lane & 15) == 0) to->m[i][hd] = sm.m[i][hd], to->l[i][hd] = sm.l[i][hd];
    }
  if (C > 1) cluster_sync();
  float m0 = -1e30f, m1 = -1e30f;
  for (int i = 0; i < n; ++i) m0 = fmaxf(m0, sm.m[i][g]), m1 = fmaxf(m1, sm.m[i][g + 8]);
  __syncthreads();
  // ---- the sums, a warp kDims dims: a block's P V, then its share of the row, block after block
  constexpr int kDims = kPart / kRowWarps < 16 ? 16 : kPart / kRowWarps, kT = kDims / 8;  // an MMA pair takes 16
  const bool sums = warp < kPart / kDims;
  float acc[kT][4], l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int k = 0; k < kT; ++k) acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f;
  for (int i = 0; i < n; ++i) {
    if (C > 1 || i > 0) {
      __syncthreads();
      decode.template operator()<C>(i);
      if (i + 1 < n) fetch.template operator()<C>(i + 1);
      __syncthreads();
    }
    if (!sums) continue;
    const float f0 = expf(__fsub_rn(sm.m[i][g], m0)), f1 = expf(__fsub_rn(sm.m[i][g + 8], m1));
    l0 = __fadd_rn(l0, __fmul_rn(sm.l[i][g], f0));
    l1 = __fadd_rn(l1, __fmul_rn(sm.l[i][g + 8], f1));
    float v[kT][4];
#pragma unroll
    for (int k = 0; k < kT; ++k) v[k][0] = v[k][1] = v[k][2] = v[k][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, sm.p[i][lane & 15] + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < kDims / 16; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, sm.ks[kk * 16 + (lane & 15)] + part * kPart + warp * kDims + np * 16 + (lane >> 4) * 8);
        mma_bf16(v[2 * np], af, bf[0], bf[1]);
        mma_bf16(v[2 * np + 1], af, bf[2], bf[3]);
      }
    }
#pragma unroll
    for (int k = 0; k < kT; ++k) {
      acc[k][0] = __fadd_rn(acc[k][0], __fmul_rn(v[k][0], f0));
      acc[k][1] = __fadd_rn(acc[k][1], __fmul_rn(v[k][1], f0));
      acc[k][2] = __fadd_rn(acc[k][2], __fmul_rn(v[k][2], f1));
      acc[k][3] = __fadd_rn(acc[k][3], __fmul_rn(v[k][3], f1));
    }
  }
  if (!sums) return;
  l0 = __fadd_rn(l0, expf(__fsub_rn(sk0, m0)));
  l1 = __fadd_rn(l1, expf(__fsub_rn(sk1, m1)));
  uint16_t* orow = a.out + (size_t)r * kHeads * kHead;
  uint32_t v[kT][2];
  float m[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kT; ++i) {
    const int d = part * kPart + warp * kDims + i * 8 + 2 * t;
    const bool turn = d >= kHead - kRope;
    const float2 cs = turn ? sm.rope[(d - (kHead - kRope)) >> 1] : make_float2(0.f, 0.f);
    v[i][0] = finish_pair(__fdiv_rn(acc[i][0], l0), __fdiv_rn(acc[i][1], l0), turn, cs), v[i][1] = finish_pair(__fdiv_rn(acc[i][2], l1), __fdiv_rn(acc[i][3], l1), turn, cs);
    m[0] = fmaxf(m[0], pair_absmax(v[i][0])), m[1] = fmaxf(m[1], pair_absmax(v[i][1]));
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) m[h] = quad_max(m[h]);
  if constexpr (kDims < 32) {  // a scale's 32 dims lie in two warps
    static_assert(kDims == 16);
    if (t == 0) sm.top[warp][g] = m[0], sm.top[warp][g + 8] = m[1];
    __syncthreads();
    m[0] = fmaxf(m[0], sm.top[warp ^ 1][g]), m[1] = fmaxf(m[1], sm.top[warp ^ 1][g + 8]);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float sc = fp8_block_scale(m[h]), inv = scale_inv(sc);
#pragma unroll
    for (int i = 0; i < kT; ++i) *reinterpret_cast<uint32_t*>(orow + (g + 8 * h) * kHead + part * kPart + warp * kDims + i * 8 + 2 * t) = pair_round(v[i][h], sc, inv);
  }
}

// attn_row_kernel for more key blocks than its memory holds the P of (a drafter's rows alone: other bits). A CTA of the row's C takes every C-th
// block; a block is scored and summed while its keys lie decoded, the sums so far turned to the greater maximum. At the end each CTA adds up
// its share of the dims over the C.
constexpr int kFoldBlocks = 16;
struct FoldSmem {
  union {
    uint16_t ks[kBlk][kRowS];  // a block's keys, bf16; then
    float acc[kHeads][kHead];  // this CTA's sums
  };
  struct {
    uint16_t q[kHeads][kRowS];
    float s[kHeads][kBlk];
  } a;
  uint16_t p[kHeads][kPS];
  uint4 lut[256];
  int kp[kFoldBlocks][kBlk];
  float m[kHeads], l[kHeads];    // the block's
  float ma[kHeads], la[kHeads];  // over the CTA's blocks
  int live[kFoldBlocks], list[kFoldBlocks];
  float2 rope[kRope / 2];
};
static_assert(sizeof(FoldSmem) <= 101376, "attn_fold_kernel: an SM's shared memory");
static_assert(kRowThreads == 512, "attn_fold_kernel: 16 warps");
template <int C>
__global__ void __launch_bounds__(kRowThreads, 1) attn_fold_kernel(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  FoldSmem& sm = *reinterpret_cast<FoldSmem*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, r = blockIdx.x / C, part = C > 1 ? cluster_rank() : 0;
  pdl_trigger();
  {
    uint32_t w[4] = {0, 0, 0, 0};
    const float s = e4m3_to_f((uint8_t)tid);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t v = f2bf(__fmul_rn(e2m1_to_f(i), s));
      w[i >> 2] |= (v & 0xffu) << (8 * (i & 3)), w[2 + (i >> 2)] |= (v >> 8) << (8 * (i & 3));
    }
    if (tid < 256) sm.lut[tid] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  pdl_wait();
  const int p = a.pos[r], whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const Window win = win_at(a.win, r);  // the row's session's
  const Compressed ckv = ckv_at(a.ckv, r);
  if (tid < kRope / 2) {
    const RopeRow tb{a.table, p, rope_off(a.table, r)};
    sm.rope[tid] = tb[tid];
  }
  for (int i = tid; i < a.nblocks * kBlk; i += kRowThreads)
    sm.kp[i / kBlk][i % kBlk] = i < a.nwin * kBlk ? (wlo + i <= whi ? wlo + i : -1) : a.topk[(size_t)r * a.kmax + i - a.nwin * kBlk];
  static_assert(kHeads * kHead / 8 / kRowThreads == 2, "two pieces of q a thread");
  uint4 qv[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) qv[it] = reinterpret_cast<const uint4*>(a.q + (size_t)r * kHeads * kHead)[tid + kRowThreads * it];
  __syncthreads();  // the rotation
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int i = tid + kRowThreads * it, h = i >> 6, c = (i & 63) * 8;
    if (c >= kHead - kRope) {
      uint32_t w[4] = {qv[it].x, qv[it].y, qv[it].z, qv[it].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        const float2 cs = sm.rope[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      qv[it] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(&sm.a.q[h][c]) = qv[it];
  }
  __syncthreads();
  for (int b = warp; b < a.nblocks; b += kRowWarps) {
    const bool any = __any_sync(~0u, sm.kp[b][lane] >= 0 || sm.kp[b][lane + 32] >= 0);
    if (lane == 0) sm.live[b] = any;
  }
  __syncthreads();
  const bool mine = lane < a.nblocks && sm.live[min(lane, kFoldBlocks - 1)];
  const uint32_t mask = __ballot_sync(~0u, mine);
  if (warp == 0 && mine) sm.list[__popc(mask & ((1u << lane) - 1u))] = lane;
  __syncthreads();
  const int n = __popc(mask);
  constexpr int kKeys = kBlk * kHead / 16 / kRowThreads;  // pieces of 16 elements a thread
  uint4 kc[kKeys];
  uint32_t ke[kKeys];
  auto fetch = [&](int i) {  // a block ahead
    const int b = sm.list[i];
    const bool window = b < a.nwin;
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
      const int it = tid + kRowThreads * j, key = it / 32, eo = it % 32 * 16, k = sm.kp[b][key];
      if (window) {
        const int slot = (k - win.base) & win.mask;
        kc[j] = k >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + eo) : make_uint4(0, 0, 0, 0);
        ke[j] = k >= 0 ? win.sc[slot * 16 + eo / 32] : 127u;
      } else {
        const uint2 v = k >= 0 ? *reinterpret_cast<const uint2*>(ckv.kv + (size_t)k * (kHead / 2) + eo / 2) : make_uint2(0, 0);
        kc[j] = make_uint4(v.x, v.y, 0u, 0u);
        ke[j] = k >= 0 ? ckv.sc[(size_t)k * 32 + eo / 16] : 0u;
      }
    }
  };
  auto decode = [&](int i) {
    const bool window = sm.list[i] < a.nwin;
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
      const int it = tid + kRowThreads * j;
      uint32_t w[8];
      if (window) dec_e4m3(w, kc[j], ke[j]);
      else dec_e2m1(w, kc[j].x, kc[j].y, sm.lut[ke[j]]);
      uint4* dst = reinterpret_cast<uint4*>(&sm.ks[it / 32][it % 32 * 16]);  // two stores in attn_row_kernel's order
      const int f = (lane >> 2) & 1;
      dst[f] = f ? make_uint4(w[4], w[5], w[6], w[7]) : make_uint4(w[0], w[1], w[2], w[3]);
      dst[f ^ 1] = f ? make_uint4(w[0], w[1], w[2], w[3]) : make_uint4(w[4], w[5], w[6], w[7]);
    }
  };
  const int hd = warp + 8 * (lane >> 4), k0 = 16 * ((lane >> 2) & 3) + 2 * t;
  constexpr int kDims = kHead / kRowWarps, kT = kDims / 8;  // of the sums a warp's
  float acc[kT][4], m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int k = 0; k < kT; ++k) acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f;
  if (part < n) fetch(part);
  for (int i = part; i < n; i += C) {
    __syncthreads();  // the block before is read
    decode(i);
    if (i + C < n) fetch(i + C);
    __syncthreads();
    if (warp < 8) {  // an MMA scores eight keys
      float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
      for (int kk = 0; kk < kHead / 16; kk += 2) {
        uint32_t a0[4], a1[4], bf[4];
        ldsm_x4(a0, sm.a.q[lane & 15] + kk * 16 + (lane >> 4) * 8);
        ldsm_x4(bf, sm.ks[8 * warp + (lane & 7)] + kk * 16 + (lane >> 3) * 8);
        ldsm_x4(a1, sm.a.q[lane & 15] + kk * 16 + 16 + (lane >> 4) * 8);
        mma_bf16(s, a0, bf[0], bf[1]);
        mma_bf16(s, a1, bf[2], bf[3]);
      }
      const int key = 8 * warp + 2 * t;
      const int* kp = sm.kp[sm.list[i]] + key;
      const bool v0 = kp[0] >= 0, v1 = kp[1] >= 0;
      *reinterpret_cast<float2*>(&sm.a.s[g][key]) = make_float2(v0 ? __fmul_rn(s[0], a.scale) : -INFINITY, v1 ? __fmul_rn(s[1], a.scale) : -INFINITY);
      *reinterpret_cast<float2*>(&sm.a.s[g + 8][key]) = make_float2(v0 ? __fmul_rn(s[2], a.scale) : -INFINITY, v1 ? __fmul_rn(s[3], a.scale) : -INFINITY);
    }
    __syncthreads();
    if (warp < 8) {  // heads warp and warp + 8: maximum, P, sum
      const float2 s0 = *reinterpret_cast<const float2*>(&sm.a.s[hd][k0]), s1 = *reinterpret_cast<const float2*>(&sm.a.s[hd][k0 + 8]);
      float mx = fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y));
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
      mx = fmaxf(-1e30f, mx);
      const float p0 = expf(s0.x - mx), p1 = expf(s0.y - mx), p2 = expf(s1.x - mx), p3 = expf(s1.y - mx);
      float sum = p0 + p1 + p2 + p3;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) sum = __fadd_rn(sum, __shfl_xor_sync(~0u, sum, o));
      if ((lane & 15) == 0) sm.m[hd] = mx, sm.l[hd] = sum;
      *reinterpret_cast<uint32_t*>(&sm.p[hd][k0]) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(&sm.p[hd][k0 + 8]) = pack_bf16(p2, p3);
    }
    __syncthreads();
    // P V for the warp's dims, onto the sums so far
    const float b0 = sm.m[g], b1 = sm.m[g + 8], n0 = fmaxf(m0, b0), n1 = fmaxf(m1, b1);
    const float o0 = expf(m0 - n0), o1 = expf(m1 - n1), f0 = expf(b0 - n0), f1 = expf(b1 - n1);
    float v[kT][4];
#pragma unroll
    for (int k = 0; k < kT; ++k) v[k][0] = v[k][1] = v[k][2] = v[k][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, sm.p[lane & 15] + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < kDims / 16; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, sm.ks[kk * 16 + (lane & 15)] + warp * kDims + np * 16 + (lane >> 4) * 8);
        mma_bf16(v[2 * np], af, bf[0], bf[1]);
        mma_bf16(v[2 * np + 1], af, bf[2], bf[3]);
      }
    }
#pragma unroll
    for (int k = 0; k < kT; ++k) {
      acc[k][0] = fmaf(acc[k][0], o0, v[k][0] * f0), acc[k][1] = fmaf(acc[k][1], o0, v[k][1] * f0);
      acc[k][2] = fmaf(acc[k][2], o1, v[k][2] * f1), acc[k][3] = fmaf(acc[k][3], o1, v[k][3] * f1);
    }
    l0 = fmaf(l0, o0, sm.l[g] * f0), l1 = fmaf(l1, o1, sm.l[g + 8] * f1), m0 = n0, m1 = n1;
  }
  __syncthreads();  // the keys are read: their place takes the sums
#pragma unroll
  for (int k = 0; k < kT; ++k) {
    const int d = warp * kDims + k * 8 + 2 * t;
    *reinterpret_cast<float2*>(&sm.acc[g][d]) = make_float2(acc[k][0], acc[k][1]);
    *reinterpret_cast<float2*>(&sm.acc[g + 8][d]) = make_float2(acc[k][2], acc[k][3]);
  }
  if (warp == 0 && t == 0) sm.ma[g] = m0, sm.ma[g + 8] = m1, sm.la[g] = l0, sm.la[g + 8] = l1;
  if (C == 1) __syncthreads();
  else cluster_sync();
  // the row: this CTA's share of the dims, a thread a head's run of 4 values at a time
  constexpr int kPart = kHead / C;
  for (int i = tid; i < kHeads * kPart / 4; i += kRowThreads) {
    const int h = i / (kPart / 4), d = part * kPart + i % (kPart / 4) * 4;
    float mx = -1e30f, m[C], l = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) m[c] = (C > 1 ? cluster_at(&sm, c) : &sm)->ma[h], mx = fmaxf(mx, m[c]);
    float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const FoldSmem* const from = C > 1 ? cluster_at(&sm, c) : &sm;
      const float f = expf(m[c] - mx);
      const float4 u = *reinterpret_cast<const float4*>(&from->acc[h][d]);
      l = fmaf(from->la[h], f, l);
      o[0] = fmaf(u.x, f, o[0]), o[1] = fmaf(u.y, f, o[1]), o[2] = fmaf(u.z, f, o[2]), o[3] = fmaf(u.w, f, o[3]);
    }
    l += expf(a.sink[h] - mx);
    uint32_t* const out = reinterpret_cast<uint32_t*>(a.out + ((size_t)r * kHeads + h) * kHead + d);
    uint32_t v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool turn = d + 2 * k >= kHead - kRope;
      const float2 cs = turn ? sm.rope[(d + 2 * k - (kHead - kRope)) >> 1] : make_float2(0.f, 0.f);
      v[k] = finish_pair(__fdiv_rn(o[2 * k], l), __fdiv_rn(o[2 * k + 1], l), turn, cs);
    }
    const float sc = block_scale<8>(pair_absmax(v[0]), pair_absmax(v[1])), inv = scale_inv(sc);
    out[0] = pair_round(v[0], sc, inv), out[1] = pair_round(v[1], sc, inv);
  }
  if (C > 1) cluster_sync();  // no CTA leaves while another reads its memory
}

int g_row_min = -1;  // steps of at least so many rows run attn_row_kernel (row_attn_min)

}  // namespace

int row_attn_min() {
  if (g_row_min < 0) {
    const char* e = getenv("DSGB10_ATTN_ROW");
    g_row_min = e && *e ? atoi(e) : kRowAttnMin;
    if (g_row_min < 0 || g_row_min > 1000) die("DSGB10_ATTN_ROW=%s: 0 (never) or a number of rows", e);
  }
  return g_row_min;
}
void set_row_attn_min(int rows) { g_row_min = rows; }

static int g_pair = 1;
void set_attn_pair(int mode) { g_pair = mode; }
bool attn_pair_takes(int rows, int kmax) { return g_pair == 2 || (g_pair == 1 && rows >= 5 && rows <= 8 && kmax > 0); }
// The CTAs a row: as many as leave one an SM (GB10: 48)
static int row_attn_parts(int rows) { return rows <= 12 ? 4 : rows <= 24 ? 2 : 1; }

void sparse_attn(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, Rope table, Window win,
                 Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, int splits,
                 AttnScratch scratch, cudaStream_t s, bool pdl, int old) {
  static bool once = [] {
    CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_row_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(RowSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(attn_row_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(RowSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(attn_row_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(RowSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(attn_fold_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(FoldSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(attn_fold_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(FoldSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(attn_fold_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(FoldSmem)));
    return true;
  }();
  (void)once;
  if (kmax % kBlk) die("sparse_attn: kmax %d", kmax);
  check_slots(win, "sparse_attn");
  if (kmax > 0) check_slots(ckv, "sparse_attn");  // layers without compression take no cache
  AttnArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.wb = wb;
  a.nwin = wb.lo || wb.hi ? kWinBlocksMax : kWinBlocks;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.nblocks = a.nwin + kmax / kBlk;
  splits = std::max(1, std::min(splits, a.nblocks));
  a.per_split = (a.nblocks + splits - 1) / splits;
  a.splits = (a.nblocks + a.per_split - 1) / a.per_split;
  if (a.splits > 1 && a.splits > scratch.max_splits) die("sparse_attn: %d splits, scratch for %d", a.splits, scratch.max_splits);
  a.out = out;
  a.po = scratch.o;
  a.pml = scratch.ml;
  a.old = pdl && !wb.lo && !wb.hi ? old : 0;
  if ((a.old & kOldWindow) && rows > 64) die("sparse_attn: the window's first block is not old at %d rows", rows);
  if (row_attn_min() && rows >= row_attn_min() && (a.per_split == 1 || wb.lo) && a.nblocks > 1 && a.nblocks <= kRowBlocks) {  // wb.lo: the drafter's, where the bits are free
    const int c = row_attn_parts(rows);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows * c), cfg.blockDim = dim3(kRowThreads), cfg.dynamicSmemBytes = sizeof(RowSmem), cfg.stream = s;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization, attr[0].val.programmaticStreamSerializationAllowed = pdl;
    attr[1].id = cudaLaunchAttributeClusterDimension, attr[1].val.clusterDim.x = c, attr[1].val.clusterDim.y = attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr, cfg.numAttrs = c > 1 ? 2 : 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, c == 4 ? attn_row_kernel<4> : c == 2 ? attn_row_kernel<2> : attn_row_kernel<1>, a));
    return;
  }
  // DSGB10_ATTN_FOLD (default 1): the drafter's rows over more key blocks than attn_row_kernel takes
  static const bool fold = !getenv("DSGB10_ATTN_FOLD") || atoi(getenv("DSGB10_ATTN_FOLD")) != 0;
  if (fold && wb.lo && a.nblocks > kRowBlocks && a.nblocks <= kFoldBlocks) {
    const int c = row_attn_parts(rows);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows * c), cfg.blockDim = dim3(kRowThreads), cfg.dynamicSmemBytes = sizeof(FoldSmem), cfg.stream = s;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization, attr[0].val.programmaticStreamSerializationAllowed = pdl;
    attr[1].id = cudaLaunchAttributeClusterDimension, attr[1].val.clusterDim.x = c, attr[1].val.clusterDim.y = attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr, cfg.numAttrs = c > 1 ? 2 : 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, c == 4 ? attn_fold_kernel<4> : c == 2 ? attn_fold_kernel<2> : attn_fold_kernel<1>, a));
    return;
  }
  // a block a split, or (PAIR) two splits a block
  if (a.splits > 1 && attn_pair_takes(rows, kmax))
    launch(attn_kernel<true>, dim3((a.splits + 1) / 2, rows), dim3(128), kAttnSmem, s, pdl, a);
  else
    launch(attn_kernel<false>, dim3(a.splits, rows), dim3(128), kAttnSmem, s, pdl, a);
  CUDA_CHECK(cudaGetLastError());
  if (a.splits > 1) {
    launch(attn_combine_kernel, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl, (const float*)scratch.o,
           (const float*)scratch.ml, sink, pos, table, a.splits, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace attn
