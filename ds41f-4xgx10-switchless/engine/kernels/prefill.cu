// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
//  - moe_prefill: the routed experts as a grouped GEMM. Rows are bucketed by expert (count, scan,
//    scatter), 64-row tiles of one expert, experts by descending count. Up: gathered e4m3 rows x
//    MXFP4 w1/w3 streamed from global, SwiGLU, routing weight, bf16, act_quant fused. Down: x w2,
//    each expert's output rounded to bf16. A combine sums each row's experts in ascending id order
//    in fp32 and adds the shared expert (dense FP8 GEMMs) last, as the reference does. The routed
//    scales from their 1-bit code when the weights carry it (dsk.h, ScaleCode), as in the decode.
#include <algorithm>
#include <type_traits>

#include "comm/collectives.h"
#include "comm/grid_blocks.h"
#include "comm/ring_dev.cuh"
#include "common/alloc_seal.h"
#include "common/check.h"
#include "kernels/band_pair.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

#include <sys/stat.h>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace dsk {

namespace {

constexpr int kDimP = 5120, kInterP = 576;
constexpr int kKB1P = kDimP / 32, kKB2P = kInterP / 32;  // 160, 18 scale blocks per row
constexpr int kP1P = kDimP / 64, kP2P = kInterP / 64;    // 80, 9 steps of 64
constexpr size_t kS13P = (size_t)kInterP * kKB1P;  // w1 and w3 stand MoeWeights::step13 apart
static_assert(kExpertBytes13 == (size_t)kInterP * kDimP / 2, "an expert's w1 (dsk.h)");
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2, kS2P = (size_t)kDimP * kKB2P;
constexpr int kTileRows = 64;  // rows (token, expert pairs) per grouped-GEMM tile
// the experts' scale code (scale_code): 16-row tiles a matrix, words of a tile's code block
constexpr int kT13P = kInterP / 16, kT2P = kDimP / 16, kB13P = code_block_words(kP1P), kB2P = code_block_words(kP2P);

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 / 8 bytes global -> shared, zero-filled when !pred (the source is then not read).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}
// 4 bytes, of which the source's first n are read (0 to 4) and the rest zero.
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
// Keeps a running pointer in its registers: the compiler sees a new value each time and cannot work it out again from the loop's index.
__device__ __forceinline__ void hold(const uint8_t*& p) { asm volatile("" : "+l"(p)); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Fetch the 128-byte line holding p into L2 (no registers held).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// L2 eviction priority per access (MoE): 0 normal (the default), 1 evict_first for weights that
// stream once, 2 evict_last for data that later CTAs of the same launch read again.
__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// With H the access carries the policy; without, it is the plain instruction (no cache-hint operand).
template <bool H>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 16 : 0), "l"(pol)
                 : "memory");
  else
    cp_async16(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 8 : 0), "l"(pol)
                 : "memory");
  else
    cp_async8(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream128(p);
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream32(p);
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
// ldg32 of a when flags & mask, else of b (common.cuh's ldg_stream32_sel), with the policy.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_sel(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t pol) {
  if constexpr (!H) return ldg_stream32_sel(flags, mask, a, b);
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ void stg128(void* p, uint4 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint4*>(p) = v;
}
// A running total that several blocks add to in turn: loads that never come from the L1, with the L2 policy, and the hand-over word.
__device__ __forceinline__ float4 ldg_cg_f4(const void* p, uint64_t pol) {
  float4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p), "l"(pol)
               : "memory");
  return r;
}
__device__ __forceinline__ void stg_f4(void* p, float4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ uint2 ldg64(const void* p, uint64_t pol) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// An entry of k_moe_bucket's list. Before the wait: only where
// each kernel since the bucket passes on
__device__ __forceinline__ int4 ld_tile(const int4* p) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
  return make_int4(ld_relaxed(q), ld_relaxed(q + 1), ld_relaxed(q + 2), ld_relaxed(q + 3));
}
__device__ __forceinline__ void st_relaxed(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// After a relaxed load, or before a relaxed store, of a hand-over word: the order an acquire or a release gives.
__device__ __forceinline__ void fence_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
template <bool H>
__device__ __forceinline__ void stg_f8(float* p, const float (&s)[8], uint64_t pol) {
  stg128<H>(p, make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])),
            pol);
  stg128<H>(p + 4,
            make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])), pol);
}

// Shared memory by its own 32-bit address: a register and a constant (through a C++ pointer every stage builds the address anew).
template <int AT = 0>
__device__ __forceinline__ uint32_t lds1(uint32_t p) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1+%2];" : "=r"(v) : "r"(p), "n"(AT));
  return v;
}
// The same, never merged with its neighbours: an MMA wants the four words of its activations in a row in its own order. Out of 8-byte loads (written so, or made so by
// ptxas from two of these without `volatile`) every MMA has four register copies in front of it.
template <int AT = 0>
__device__ __forceinline__ uint32_t lds1v(uint32_t p) {
  uint32_t v;
  asm volatile("ld.volatile.shared.b32 %0, [%1+%2];" : "=r"(v) : "r"(p), "n"(AT));
  return v;
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// 8 e4m3 bytes (k = 0..7) times 2^(s-127) -> 4 bf16x2 words (k pairs 01, 23, 45, 67), exact for s <= 134.
__device__ __forceinline__ void widen8(uint2 u, uint32_t s, uint32_t (&o)[4]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    // a halfword: the byte, above it its sign eight times (prmt's selectors from 8 up); four bits up, the sign, exponent and mantissa stand where bf16 has them
    uint32_t lo, hi;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(lo) : "r"(v[j]));
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(hi) : "r"(v[j]));
    lo = (lo << 4) & 0x87F087F0u, hi = (hi << 4) & 0x87F087F0u;
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// The reference's SwiGLU on bf16 gate/up values: up clamped to +-10, gate to <= 10, silu in fp32.
__device__ __forceinline__ float swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// act_quant of 8 consecutive values per lane, 4 lanes per 32-block (lanes 4j..4j+3, all 32 lanes of
// the warp present): the e4m3 bytes, and the block's ue8m0 byte in e.
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  uint32_t b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) b[i] = quant_e4m3(v[i], e);
  return make_uint2(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24, b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24);
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}

template <class K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// =============================================================================================
// FP8 x FP8 GEMM. CTA tile BM x BN, K in stages of 64 (one L1 block). Shared memory per stage: A
// [BM][64] and B [BN][64], 16-byte chunk c of row r stored at chunk c ^ ((r >> 1) & 3), which keeps
// both the cp.async writes and the ldmatrix reads free of bank conflicts.
enum { kEpiBf16 = 0, kEpiSwiglu = 1 };

struct GemmArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][K], ue8m0 [M][K/32]
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];     // SwiGLU: seg[0] = w1, seg[1] = w3
  int tile0[kMaxSegs + 1];  // first n-tile of each segment
  uint8_t *hq, *hs;         // SwiGLU out: e4m3 [M][n_inter], ue8m0 [M][n_inter / 32]
  int n_inter;
  int slab;  // SF: row tiles a slab (0: none)
};

// SF (the default tile, K a multiple of 128): the scales come ahead of their stage. A's: a row's scale bytes of two stages are one 4-byte
// copy into a ring of two pairs after the stages' data, read from there when the stage is multiplied. B's: each lane loads the word of two
// stages of the one or two 32-row blocks its columns are in, two stages ahead. The copies' sources are pointers that step on from stage to
// stage. Without it each lane loads every scale by itself from global memory a stage ahead (12 loads and 40 registers), waits for them, and
// the compiler, short of registers, works the copies' addresses out anew at every stage. The same bytes enter the same MMAs either way.
// Two CTAs an SM: a CTA's shared memory and the driver's 1,024 bytes must fit half of the 102,400 the SM is set to, so the ring has 1,024.
template <int BM, int BN, int WM, int WN, int STAGES>
constexpr bool kScalesAhead = STAGES == 3 && BM == BM / WM * (BN / WN) * 32 && 2 * (STAGES * (BM + BN) * 64 + 2 * BM * 4 + 1024) <= 102400;

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, bool SF>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  // n-tiles along x: the CTAs that read the same activation rows run together. With slabs (gemm_slab) the same tiles go slab by slab of row
  // tiles, inside a slab n-tile by n-tile with the rows fastest.
  int bx = blockIdx.x, by = blockIdx.y;
  if constexpr (SF)
    if (a.slab) {
      const int nx = gridDim.x, lin = by * nx + bx, s0 = lin / (a.slab * nx) * a.slab, w = lin - s0 * nx, h = min(a.slab, (int)gridDim.y - s0);
      by = s0 + w % h, bx = w / h;
    }
  const int m0 = by * BM, nt = bx;
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  // weight row of tile row r (SwiGLU: rows [0, BN/2) of w1, then the same rows of w3)
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  // scale bytes of both 32-blocks of a stage in one 16-bit word (KB is even)
  constexpr int NB = NI > 4 ? NI / 4 : 1;  // the 32-row blocks of B this warp's columns are in
  static_assert(!SF || kScalesAhead<BM, BN, WM, WN, STAGES>, "scales ahead: a thread for each row of A, two pairs, two CTAs an SM");
  const uint8_t* sp = nullptr;  // the scale row of A this thread copies, and the bytes to read of a pair: none past the last row (zeros then)
  const int sn = m0 + tid < M ? 4 : 0;
  const uint8_t* bp[NB];
  uint32_t bc[NB], bn[NB];  // B's scale words: the pair of stages being multiplied, the next
  if constexpr (SF) {
    sp = a.xs + (size_t)(sn ? m0 + tid : 0) * KB;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const Fp8Seg* sg;
      const int b = wrow(((wn * WN) >> 5) * 32 + 32 * j, sg) >> 5;
      bp[j] = sg->S + (size_t)b * KB, hold(bp[j]);
    }
#pragma unroll
    for (int j = 0; j < ACH; ++j) hold(asrc[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) hold(bsrc[j]);
    hold(sp);
  }
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + ni * 8, sg);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };
  const uint32_t s_base = smem_addr(smem), sc_base = s_base + STAGES * STG;
  auto ring_at = [&](int kt) { return ((kt >> 1) & 1) * BM * 4; };  // the pair of stage kt: written after the barrier that follows its last read
  // stages are loaded in order: with SF the pointers step on
  auto load_x = [&](int kt, int buf) {
#pragma unroll
    for (int j = 0; j < ACH; ++j) {
      cp_async16(s_base + buf * STG + adst[j], asrc[j] + (SF ? 0 : kt * 64), aok[j]);
      if constexpr (SF) asrc[j] += 64, hold(asrc[j]);
    }
  };
  auto load_w = [&](int kt, int buf) {
#pragma unroll
    for (int j = 0; j < BCH; ++j) {
      cp_async16(s_base + buf * STG + bdst[j], bsrc[j] + (SF ? 0 : (size_t)kt * 512), true);
      if constexpr (SF) bsrc[j] += 512, hold(bsrc[j]);
    }
  };
  auto load_xs = [&](int kt) {
    if constexpr (SF)
      if ((kt & 1) == 0) cp_async4(sc_base + ring_at(kt) + tid * 4, sp, sn), sp += 4, hold(sp);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < KT) load_w(s, s);
  cp_async_commit();
  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_x(s, s), load_xs(s);
    cp_async_commit();
  }
  auto next_words = [&] {
#pragma unroll
    for (int j = 0; j < NB; ++j) bn[j] = __ldg(reinterpret_cast<const uint32_t*>(bp[j])), bp[j] += 4, hold(bp[j]);
  };
  if constexpr (SF) next_words();
  else load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
    if (!SF) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
      if (kt + 1 < KT) load_sf(kt + 1);
    }
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if constexpr (SF) {
      if ((kt & 1) == 0) {
#pragma unroll
        for (int j = 0; j < NB; ++j) bc[j] = bn[j];
        if (kt + 2 < KT) next_words();
      }
      const uint8_t* pa = smem + STAGES * STG + ring_at(kt) + (kt & 1) * 2 + (wm * WM + g + 8 * (lane & 1)) * 4;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const uint32_t v = *reinterpret_cast<const uint16_t*>(pa + mi * 64);
        sfa[0][mi] = v, sfa[1][mi] = v >> 8;
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint32_t v = bc[j] >> (16 * (kt & 1));
#pragma unroll
        for (int ni = 4 * j; ni < NI && ni < 4 * j + 4; ++ni) sfb[0][ni] = v, sfb[1][ni] = v >> 8;
      }
    }
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_x(nk, nk % STAGES), load_w(nk, nk % STAGES), load_xs(nk);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[kb][mi],
                        sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // bf16 C tile through shared memory: coalesced stores, and the SwiGLU pairs gate with up
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else {
    constexpr int NB = BN / 64;  // 32-wide blocks of h per row; 8 blocks per warp and pass
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, bool SF>
void launch_gemm_fp8_sf(const GemmArgs& a, int ntiles, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64 + (SF ? 2 * BM * 4 : 0), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI, SF>, smem), attr = true;
  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI, SF>, dim3(ntiles, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, a);
}

// gemm_fp8_sum4_p: k_gemm_fp8's default tile with the scales ahead of their stage (SF above), run through four parts of K without a stop: the ring of stages
// goes on into the next part while this one is multiplied. At a part's end the outputs are rounded to bf16 as k_gemm_fp8 rounds them, turned by
// 4 x 4 shuffles so that a lane holds eight columns of a row, and added in fp32 to the tile's running total, which the same lane wrote at the
// part before (64 KB a tile, in the L2 all the while); the last part writes the bf16 sum and drops the total's lines.
struct Sum4Args {
  const uint8_t *xq, *xs, *W, *S;
  int M, K, N, slab;
  size_t jx, jxs, jW, jS;  // from the end of a part's row to the next part's
  __nv_bfloat16* y;
  float* total;
};

__global__ void __launch_bounds__(128) k_gemm_fp8_sum4(Sum4Args a) {
  constexpr int BM = 128, BN = 128, WM = 64, WN = 64, STAGES = 3, NWM = 2, NTH = 128, MI = 4, NI = 8, NB = 2, NP = 4;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB, ACH = 4, BCH = 4;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, KP = a.K / 64, KT = NP * KP, KB = a.K / 32;  // stages a part, in all
  int bx = blockIdx.x, by = blockIdx.y;  // slabs of row tiles, inside a slab n-tile by n-tile with the rows fastest (k_gemm_fp8)
  {
    const int nx = gridDim.x, lin = by * nx + bx, s0 = lin / (a.slab * nx) * a.slab, w = lin - s0 * nx, h = min(a.slab, (int)gridDim.y - s0);
    by = s0 + w % h, bx = w / h;
  }
  const int m0 = by * BM, n0 = bx * BN;
  const uint8_t *asrc[ACH], *bsrc[BCH], *bp[NB];
  uint32_t adst[ACH], bdst[BCH], bc[NB], bn[NB];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * a.K + 16 * c, hold(asrc[j]);
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n0 + r;
    bsrc[j] = a.W + (size_t)(n >> 3) * KP * 512 + (n & 7) * 64 + 16 * c, hold(bsrc[j]);
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const int sn = m0 + tid < M ? 4 : 0;
  const uint8_t* sp = a.xs + (size_t)(sn ? m0 + tid : 0) * KB;
  hold(sp);
#pragma unroll
  for (int j = 0; j < NB; ++j) bp[j] = a.S + (size_t)((n0 + wn * WN + 32 * j) >> 5) * KB, hold(bp[j]);
  const uint32_t s_base = smem_addr(smem), sc_base = s_base + STAGES * STG;
  auto ring_at = [&](int kt) { return ((kt >> 1) & 1) * BM * 4; };
  // in order: the pointers step on, over the gap at a part's end
  auto load_x = [&](int kt, int buf) {
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s_base + buf * STG + adst[j], asrc[j], aok[j]), asrc[j] += 64 + ((kt + 1) % KP ? 0 : a.jx), hold(asrc[j]);
  };
  auto load_w = [&](int kt, int buf) {
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s_base + buf * STG + bdst[j], bsrc[j], true), bsrc[j] += 512 + ((kt + 1) % KP ? 0 : a.jW), hold(bsrc[j]);
  };
  auto load_xs = [&](int kt) {
    if ((kt & 1) == 0) cp_async4(sc_base + ring_at(kt) + tid * 4, sp, sn), sp += 4 + ((kt + 2) % KP == 0 ? a.jxs : 0), hold(sp);
  };
  auto next_words = [&](int kt) {  // B's scale words of stages kt, kt + 1
#pragma unroll
    for (int j = 0; j < NB; ++j) bn[j] = __ldg(reinterpret_cast<const uint32_t*>(bp[j])), bp[j] += 4 + ((kt + 2) % KP == 0 ? a.jS : 0), hold(bp[j]);
  };
  float acc[MI][NI][4];
  auto clear = [&] {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
  };
  clear();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) load_w(s, s);
  cp_async_commit();
  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    load_x(s, s), load_xs(s);
    cp_async_commit();
  }
  next_words(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if ((kt & 1) == 0) {
#pragma unroll
      for (int j = 0; j < NB; ++j) bc[j] = bn[j];
      if (kt + 2 < KT) next_words(kt + 2);
    }
    const uint8_t* pa = smem + STAGES * STG + ring_at(kt) + (kt & 1) * 2 + (wm * WM + g + 8 * (lane & 1)) * 4;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const uint32_t v = *reinterpret_cast<const uint16_t*>(pa + mi * 64);
      sfa[0][mi] = v, sfa[1][mi] = v >> 8;
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const uint32_t v = bc[j] >> (16 * (kt & 1));
#pragma unroll
      for (int ni = 4 * j; ni < 4 * j + 4; ++ni) sfb[0][ni] = v, sfb[1][ni] = v >> 8;
    }
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_x(nk, nk % STAGES), load_w(nk, nk % STAGES), load_xs(nk);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[kb][mi], sfb[kb][ni]);
    }
    if ((kt + 1) % KP) continue;
    // the part's end
    const int q = kt / KP;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t v[4];  // lane t: columns 8 j + 2 t, + 1 of each j; after the shuffles: columns 8 t .. + 7
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = pack_bf16x2(acc[mi][4 * nb + j][2 * hh], acc[mi][4 * nb + j][2 * hh + 1]);
          {
            const uint32_t x0 = __shfl_xor_sync(0xffffffffu, t & 2 ? v[0] : v[2], 2), x1 = __shfl_xor_sync(0xffffffffu, t & 2 ? v[1] : v[3], 2);
            if (t & 2) v[0] = x0, v[1] = x1;
            else v[2] = x0, v[3] = x1;
          }
          {
            const uint32_t x0 = __shfl_xor_sync(0xffffffffu, t & 1 ? v[0] : v[1], 1), x1 = __shfl_xor_sync(0xffffffffu, t & 1 ? v[2] : v[3], 1);
            if (t & 1) v[0] = x0, v[2] = x1;
            else v[1] = x0, v[3] = x1;
          }
          const int row = m0 + wm * WM + mi * 16 + g + 8 * hh, col = n0 + wn * WN + 32 * nb + 8 * t;
          float4* tp = reinterpret_cast<float4*>(a.total + (size_t)min(row, M - 1) * a.N + col);
          if (row < M) {
            float4 u[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) u[i] = make_float4(bf16_lo(v[2 * i]), bf16_hi(v[2 * i]), bf16_lo(v[2 * i + 1]), bf16_hi(v[2 * i + 1]));
            if (q) {
              const float4 p0 = tp[0], p1 = tp[1];
              u[0].x = p0.x + u[0].x, u[0].y = p0.y + u[0].y, u[0].z = p0.z + u[0].z, u[0].w = p0.w + u[0].w;
              u[1].x = p1.x + u[1].x, u[1].y = p1.y + u[1].y, u[1].z = p1.z + u[1].z, u[1].w = p1.w + u[1].w;
            }
            if (q < NP - 1) {
              tp[0] = u[0], tp[1] = u[1];
            } else {
              *reinterpret_cast<uint4*>(a.y + (size_t)row * a.N + col) =
                  make_uint4(pack_bf16x2(u[0].x, u[0].y), pack_bf16x2(u[0].z, u[0].w), pack_bf16x2(u[1].x, u[1].y), pack_bf16x2(u[1].z, u[1].w));
            }
          }
          if (q == NP - 1) {
            __syncwarp();  // the four lanes of a line have read it
            if (t == 0 && row < M) asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(tp) : "memory");
          }
        }
    clear();
  }
}

// =============================================================================================
// bf16 GEMM: A bf16 [M][lda] (block-diagonal: the CTA's rows' group selects a K-wide slice), B bf16
// (L2 layout) or FP8 widened to bf16 (L1 layout, [N/32][K/32] scales). Stages of 64 k. Each lane
// owns k = 8t..8t+7 of every 32 (lds.128 of A, of bf16 B, lds.64 of FP8 B); the k order inside the
// two MMAs that cover them is permuted alike for A and B.
struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;  // K: per group
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;          // fp32 out [M][N], or
  __nv_bfloat16* yb;  // bf16 out [M][N] and/or
  uint8_t *q, *qs;    // act_quant(bf16 out)
  // gemm_bf16_rows_p: row-major bf16 weights, rows n < N0 of W (row stride ldw elements) into yf [M][N0],
  // the rest from W1 into yf1 [M][N - N0]; rnd rounds the fp32 outputs to bf16 values
  int ldw = 0, N0 = 0;
  const uint8_t* W1 = nullptr;
  float* yf1 = nullptr;
  bool rnd = false;
  GemmGroups grp = {};  // GRP: one group a grid layer (blockIdx.z)
};

// TURN: x's words stand in the order the MMAs take them (sparse_attn_p64's rows): of every 32 k (16 words of two) word 4 t + c at place 4 c + t. ldmatrix then
// brings an MMA's four registers in order, where 16-byte loads need four copies an MMA; the same 16 products meet in each MMA either way.
__device__ __forceinline__ uint4 ldsm_x4(uint32_t p) {
  uint4 r;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(p) : "memory");
  return r;
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN, bool GRP = false, bool TURN = false>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm16(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  if constexpr (GRP) {
    const size_t z = blockIdx.z;
    a.x += z * a.grp.x, a.W += z * a.grp.W, a.S += z * a.grp.S, a.q += z * a.grp.y, a.qs += z * a.grp.ys;
  }
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;  // n-tiles along x, as in k_gemm_fp8
  const int xoff = (n0 / a.group_rows) * K;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst[j] = r * 128 + 16 * (TURN ? c ^ (r & 7) : c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if constexpr (WIDEN) {
      const int r = i >> 2, c = i & 3, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
      bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
    } else {
      const int r = i >> 3, c = i & 7, n = n0 + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0 < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = WIDEN ? a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32) : nullptr;
  uint32_t sb_n[NI];  // both scale bytes of the next stage (K / 32 is even)
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = WIDEN ? __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni])) : 0;
  const uint32_t s_base = smem_addr(smem);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_x = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 128, aok[j]);
  };
  auto load_w = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) load_w(s, s);
  cp_async_commit();
  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_x(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_x(nk, nk % STAGES), load_w(nk, nk % STAGES);
      cp_async_commit();
    }
    uint32_t sb[2][NI];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
      if (kt + 1 < KT)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);
    }
    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];  // TURN: the first and the second MMA's registers
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        if constexpr (TURN) {
          const int r = wm * WM + mi * 16 + 8 * ((lane >> 3) & 1) + (lane & 7), c = 4 * q + (lane >> 4);  // the row and the 16 bytes this lane names
          const uint32_t p = s_base + (kt % STAGES) * STG + r * 128;
          xa[mi] = ldsm_x4(p + 16 * (c ^ (r & 7))), xb[mi] = ldsm_x4(p + 16 * ((c + 2) ^ (r & 7)));
          continue;
        }
        const int r = wm * WM + mi * 16 + g;
        const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        uint32_t w[4];
        if constexpr (WIDEN) {
          const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
          widen8(u, sb[q][ni], w);
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
          w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float* d = PART ? part[mi][ni] : acc[mi][ni];
          if constexpr (TURN) {
            mma_bf16(d, xa[mi].x, xa[mi].y, xa[mi].z, xa[mi].w, w[0], w[1]);
            mma_bf16(d, xb[mi].x, xb[mi].y, xb[mi].z, xb[mi].w, w[2], w[3]);
          } else {
            mma_bf16(d, xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
            mma_bf16(d, xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
          }
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
  }
  cp_async_wait<0>();

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN, bool TURN = false>
void launch_gemm16(const G16Args& a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  if (a.K < 64 * (STAGES - 1)) die("launch_gemm16: K=%d", a.K);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if constexpr (WIDEN && BM == 128)
    if (a.grp.n > 1) {
      static bool gattr = false;
      if (!gattr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN, true, TURN>, smem), gattr = true;
      return launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN, true, TURN>, dim3(a.N / BN, (a.M + BM - 1) / BM, a.grp.n), dim3(NTH), smem, st, true, a);
    }
  if (a.grp.n > 1) die("gemm_woa_p: groups in this tile shape");
  if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN, false, TURN>, smem), attr = true;
  launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN, false, TURN>, dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true,
             a);
}

// Four bf16 partials summed in fp32 in order, rounded once (comm's sum8_bf16 and reduce16).
__global__ void k_sum4_bf16(const uint4* __restrict__ part, size_t slot16, size_t n16, uint4* __restrict__ out) {
  pdl_launch_dependents();
  pdl_wait();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    float s[8], f[8];
    bf16x8(part[i], s);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      bf16x8(part[k * slot16 + i], f);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += f[j];
    }
    out[i] = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                        pack_bf16x2(s[6], s[7]));
  }
}

// =============================================================================================
// Routed experts.
struct MoePArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][5120], ue8m0 [M][160]
  const int* idx;          // [M][6] expert ids
  const float* wts;        // [M][6] routing weights
  int M, E;
  MoeWeights w;
  int *cnt, *off, *cursor, *ntiles;
  int4* tiles;     // per 64-row tile: expert, first bucket position, rows, the expert's picks (k_moe_bucket)
  int* perm_tok;   // [P] token of each bucketed pair
  float* perm_w;   // [P] its routing weight
  int* pos_of;     // [M][6] bucket position of each pick
  uint8_t *hq, *hs;           // [P][576], [P][18]: the re-quantised SwiGLU output
  __nv_bfloat16* dout;        // [P][5120]: each pick's expert output, bf16
  const __nv_bfloat16* shout; // [M][5120]: the shared expert's output, bf16
  float* y;                   // [M][5120]
  int* done;                  // [40][ceil(M / 64)] picks finished per (column block, row group): fused combine
  int cb0, ncb;               // down and combine: column blocks [cb0, cb0 + ncb) of 128
  int l2;  // L2 priorities, bits: 1 up's weights evict_first for experts with one tile, 2 down's
           // likewise (and the combine's single-use traffic evict_first), 4 x (up), h and the fused
           // down's outputs evict_last;
           // 8 alone: the hinted instructions with evict_normal everywhere; 0: no hints at all
  int gcb;  // k_moe_down_g: column blocks per CTA
  int upf;  // k_moe_up_p: weights prefetched into L2 this many chunks past the registers' (0: none)
  void* room = nullptr;  // k_moe_up_pipe: pipe_room_bytes
  int early = 0;  // kEarlyUp, kEarlyDown: loads before the wait
};
enum { kEarlyUp = 1, kEarlyDown = 2 };

constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;

// Where the i-th of nt tiles in descending order runs when k > 0: the order takes one tile from the
// front (the experts with most picks, whose later tiles find the weights in L2 and compute) and then k
// from the back (one-tile experts, which stream their weights), so that DRAM and the tensor cores work
// side by side.
__device__ __forceinline__ int tile_pos(int i, int nt, int k) {
  if (k <= 0) return i;
  const int f = (nt + k) / (k + 1);  // front tiles
  if (i < f) return i * (k + 1);
  const int j = nt - 1 - i;
  return j / k * (k + 1) + 1 + j % k;
}

// One CTA of 1024 threads, E <= 1024: the picks per expert (shared-memory atomics, one per group
// of lanes with the same expert), offsets by expert id, cursors reset, and the tile list: experts by
// descending count, ties by id (the longest-running tiles first), then reordered by tile_pos(ord).
__global__ void __launch_bounds__(1024) k_moe_bucket(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                                                     int* __restrict__ off, int* __restrict__ cursor,
                                                     int* __restrict__ ntiles, int4* __restrict__ tiles,
                                                     int* __restrict__ done, int ndone, int ord) {
  __shared__ int sc[1024], snt[1024], wsum[32], stot;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  pdl_launch_dependents();
  pdl_wait();
  for (int i = e; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();
  for (int i = e; i < P; i += 1024) {
    const int x = idx[i];
    const unsigned peers = __match_any_sync(__activemask(), x);
    if (lane == __ffs(peers) - 1) atomicAdd(&sc[x], __popc(peers));
  }
  __syncthreads();
  const int c = sc[e];
  // block-wide exclusive scan of v (the same pattern twice)
  auto scan = [&](int v) {
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int w = wsum[lane], wi = w;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, wi, o);
        if (lane >= o) wi += u;
      }
      wsum[lane] = wi - w;
    }
    __syncthreads();
    const int ex = incl - v + wsum[warp];
    __syncthreads();
    return ex;
  };
  const int ex = scan(c);
  if (e < E) {
    cnt[e] = c, off[e] = ex, cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  int rank = e;
  if (e < E) {
    rank = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      rank += cj > c || (cj == c && j < e);
    }
  }
  const int nt = (c + kTileRows - 1) / kTileRows;
  snt[rank] = nt;
  __syncthreads();
  const int mine = snt[e];  // tiles of the expert ranked e
  const int start = scan(mine);
  snt[e] = start;
  if (e == 1023) *ntiles = stot = start + mine;
  __syncthreads();
  if (e < E)
    for (int j = 0; j < nt; ++j)
      tiles[tile_pos(snt[rank] + j, stot, ord)] = make_int4(e, ex + j * kTileRows, min(kTileRows, c - j * kTileRows), c);
}

__global__ void k_moe_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int n,
                              const int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ perm_tok,
                              float* __restrict__ perm_w, int* __restrict__ pos_of) {
  pdl_pass_on();  // the tiles
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  // one atomic per group of lanes with the same expert; a pick's place inside its bucket does not
  // change any result
  const int e = idx[i];
  const unsigned peers = __match_any_sync(__activemask(), e);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cursor[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

// Each row's six bucket positions in ascending expert id (the order the combine sums them in).
__global__ void k_moe_sortpos(const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
                              int* __restrict__ pos_srt, uint8_t* __restrict__ slot) {
  pdl_pass_on();  // the tiles
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], pos[k] = pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) pos_srt[m * kTopK + k] = pos[k], slot[pos[k]] = (uint8_t)k;
}




// Up: CTA = (64 intermediate rows q, one 64-row tile of an expert), 4 warps; warp w streams w1 and w3
// rows q*64 + 16w .. +15 (L3 layout: each lane loads its own 16 bytes per 64 k) straight from global
// into registers, KU steps ahead, while the tile's gathered activation rows pass through shared
// memory in chunks of 64*KU k (double-buffered cp.async). Activation fragments follow L3's k order.
// CS: w1's and w3's scales from their 1-bit code (a.w.c1, c3): a step's word is its code word or, flagged
// raw, the raw one (the decode's k_moe_up), into the same MMAs in the same order. The tiles' flags are read
// first, in by the time the weights' loads go out (they wait for the tile's token ids).
template <int KU, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_up_p(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  __shared__ __align__(16) uint8_t sA[2][kTileRows * KC];
  __shared__ __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];  // (read beside the count: entries past it are stale, never used)
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;  // this warp's n16 group of w1 / w3
  const int mt = (rows + 15) / 16;              // m16 tiles with rows
  // CS: the tiles' code blocks (cbo: their word offset) and raw flags: sfl[warp][3 mat + j], steps 32j .. 32j + 31
  // of w1 (mat 0) or w3, read beside the token ids (in shared memory: in registers they spill)
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  // weights evict_first unless another tile of the expert reads them again
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < kTileRows * (KC / 16) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16<H>(sA0 + buf * kTileRows * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < kTileRows)
      cp_async8<H>(sS0 + buf * kTileRows * (KC / 32) + tid * (KC / 32),
                   a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * a.w.step13 + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * a.w.step13 + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  // the L2 prefetch of a chunk: lanes 0-15 the 16 lines of this warp's w1 rows, 16-31 of w3's, lanes 0
  // and 1 the line of s1's and s3's
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * a.w.step13 + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  // CS: steps p0 .. p0 + KU - 1's raw flags of w1 (mat 0) or w3
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u,
                               pol_w);
        s[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u,
                               pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[4][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        sw[u][mat] = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;  // 32-k block within the chunk
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            uint32_t b0, b1;
            e2m1x8_split(word, b0, b1);  // the word expanded at once (common.cuh)
            const uint32_t sfb = (sw[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> sH
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// ---- The up kernel, producer/consumer (k_moe_up_ws).
// mbarriers in shared memory, CTA scope: a stage's 'full' completes when the producer's copies into it have
// landed, its 'empty' when every consumer warp has finished reading it. mbar_init, mbar_arrive and mbar_wait are in common.cuh.
// One arrive on bar once every cp.async this thread issued before has landed (the barrier's count includes it).
__device__ __forceinline__ void mbar_arrive_cp_async(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory");
}
// mma_e4m3_e2m1_sel (whole scale words, the bytes picked by the MMA's selectors) is in common.cuh.
// N (4, 8 or 16) bytes global -> shared, zero-filled when !pred, with the L2 policy when H.
template <bool H, int N>
__device__ __forceinline__ void cp_async_n(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  static_assert(N == 4 || N == 8 || N == 16, "cp.async moves 4, 8 or 16 bytes");
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], %2, %3, %4;\n" ::"r"(dst), "l"(src), "n"(N),
                 "r"(pred ? N : 0), "l"(pol)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(dst), "l"(src), "n"(N), "r"(pred ? N : 0)
                 : "memory");
}

// The shared memory of k_moe_up_ws<C, KU, S>: a ring of S stages, each [activations 64 x KC (k_moe_up_p's
// swizzle) | their scales 64 x KC/32 | weights: per consumer warp, matrix (w1, w3) and 64-k step, 512 bytes,
// each lane's 16 at lane * 16 | scale words: likewise 32 bytes, the 8 words of g, or (coded) the code word
// first]; then the barriers (full[S], empty[S]), the tile's token ids and routing weights, the code's raw flags.
// After the k loop the epilogue's bf16 rows sit over the ring.
template <int C, int KU, int S>
struct UpWs {
  static constexpr int KC = 64 * KU, NCH = kDimP / KC, NT = 32 * (C + 1);
  static constexpr int kA = kTileRows * KC, kSA = kTileRows * (KC / 32), kW = C * 2 * KU * 512, kWS = C * 2 * KU * 32;
  static constexpr int kStage = kA + kSA + kW + kWS;
  static constexpr int kHS = 16 * C + 8;  // the epilogue's row stride, bf16
  static constexpr int kH = kTileRows * kHS * 2;
  static constexpr int kRing = S * kStage > kH ? S * kStage : kH;
  static constexpr int kSmem = kRing + 2 * S * 8 + kTileRows * 8 + C * 8 * 4;
  static constexpr int kMinBlocks = 2 * kSmem <= 99 * 1024 ? 2 : 1;
};

// Up kernel, producer/consumer: C consumer warps and one producer warp (the last). Consumer warp w computes the n16
// group q * C + w of w1 and w3 against one 64-row tile of an expert; the producer copies each KC-wide chunk
// (activations, scales, weights, or the scale code) global -> shared with cp.async into a ring of S stages, counted on
// the stage's 'full' barrier; consumers release a stage on 'empty'. No block-wide barrier in the k loop.
template <int C, int KU, int S, bool H, bool CS>
__global__ void __launch_bounds__(32 * (C + 1), UpWs<C, KU, S>::kMinBlocks) k_moe_up_ws(MoePArgs a) {
  using L = UpWs<C, KU, S>;
  constexpr int KC = L::KC, NCH = L::NCH;
  static_assert(KU >= 2, "the activations' swizzle needs 4 units of 32 bytes a row");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  static_assert(36 % C == 0 && C % 2 == 0, "C n16 groups a CTA: whole tiles of the 576 columns, whole 32-column blocks");
  extern __shared__ __align__(16) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::kRing);
  int* stok = reinterpret_cast<int*>(bars + 2 * S);
  float* srw = reinterpret_cast<float*>(stok + kTileRows);
  uint32_t* sfl = reinterpret_cast<uint32_t*>(srw + kTileRows);  // CS: [warp][3 mat + j], steps 32j .. 32j + 31
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool early = a.early & kEarlyUp;
  if (!early) pdl_wait();
  const int4 te = ld_tile(a.tiles + blockIdx.y);  // entries past the count are stale, never used
  if (blockIdx.y >= ld_relaxed(reinterpret_cast<const uint32_t*>(a.ntiles))) return;
  const int e = te.x, base = te.y, rows = te.z, q = blockIdx.x;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint32_t s0 = smem_addr(smem), full0 = smem_addr(bars), empty0 = full0 + 8 * S;
  const uint32_t w0 = max(s0 + lane * 16, 1u) + L::kA + L::kSA;  // max: keeps the sum in one register (sass_ur_check)
  auto copy_w = [&](int c) {  // the producer: chunk c's weights
    const uint32_t sW = w0 + c % S * L::kStage;
#pragma unroll
    for (int j = 0; j < C * 2 * KU; ++j) {  // j = (w * 2 + mat) * KU + u
      const int w = j / (2 * KU), mat = j / KU % 2, u = j % KU;
      const uint8_t* src = (mat ? a.w.w3 : a.w.w1) + (size_t)e * a.w.step13 + ((size_t)(q * C + w) * kP1P + c * KU + u) * 512;
      cp_async16<H>(sW + j * 512, src + lane * 16, true, pol_w);
    }
  };
  if (warp == C)
#pragma unroll
    for (int c = 0; c < S; ++c) copy_w(c);
  if (warp == C) pdl_wait();  // its copies are under way
  else pdl_pass_on();         // the tiles, to the down kernel
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if constexpr (CS)
    for (int i = tid; i < C * 6; i += L::NT) {
      const int w = i / 6, k = i % 6;
      sfl[w * 8 + k] = __ldg((k < 3 ? a.w.c1.code : a.w.c3.code) + ((uint32_t)e * kT13P + q * C + w) * kB13P + kP1P + k % 3);
    }
  if (tid == 0)
    for (int s = 0; s < S; ++s) mbar_init(full0 + 8 * s, 32), mbar_init(empty0 + 8 * s, C);
  __syncthreads();
  // CS: steps p0 .. p0 + KU - 1's raw flags of consumer w's w1 (mat 0) or w3
  auto chunk_flags = [&](int w, int p0, int mat) -> uint32_t {
    return (sfl[w * 8 + 3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };

  if (warp == C) {  // the producer
    for (int c = 0; c < NCH; ++c) {
      const int s = c % S;
      if (c >= S) mbar_wait(empty0 + 8 * s, (uint32_t)(c / S - 1) & 1u);
      const uint32_t sA = s0 + s * L::kStage, sSA = sA + L::kA, sWS = sSA + L::kSA + L::kW;
#pragma unroll
      for (int j = 0; j < kTileRows * (KC / 16) / 32; ++j) {
        const int i = lane + 32 * j, r = i / (KC / 16), c16 = i % (KC / 16);
        cp_async16<H>(sA + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                      a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
      }
#pragma unroll
      for (int r = lane; r < kTileRows; r += 32)
        cp_async_n<H, KC / 32>(sSA + r * (KC / 32), a.xs + (size_t)stok[r] * kKB1P + c * (KC / 32), r < rows, pol_x);
      if (c >= S) copy_w(c);
      for (int i = lane; i < C * 2 * KU * 2; i += 32) {  // the scale words' 16-byte halves
        const int j = i >> 1, half = i & 1, w = j / (2 * KU), mat = j / KU % 2, u = j % KU, nq = q * C + w, p = c * KU + u;
        const uint8_t* raw = (mat ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + ((size_t)nq * kP1P + p) * 32 + 16 * half;
        if constexpr (CS) {
          if (chunk_flags(w, c * KU, mat) >> u & 1u)
            cp_async16<H>(sWS + j * 32 + 16 * half, raw, true, pol_w);
          else if (!half)
            cp_async_n<H, 4>(sWS + j * 32, (mat ? a.w.c3.code : a.w.c1.code) + ((uint32_t)e * kT13P + nq) * kB13P + p, true,
                             pol_w);
        } else {
          cp_async16<H>(sWS + j * 32 + 16 * half, raw, true, pol_w);
        }
      }
      mbar_arrive_cp_async(full0 + 8 * s);
    }
    return;
  }

  // the consumers
  float acc[4][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  for (int c = 0; c < NCH; ++c) {
    const int s = c % S, p0 = c * KU;
    mbar_wait(full0 + 8 * s, (uint32_t)(c / S) & 1u);
    const uint8_t* A = smem + s * L::kStage;
    const uint8_t* SA = A + L::kA;
    const uint4* W = reinterpret_cast<const uint4*>(SA + L::kSA) + warp * 2 * KU * 32;
    const uint32_t* WS = reinterpret_cast<const uint32_t*>(SA + L::kSA + L::kW) + warp * 2 * KU * 8;
    uint4 w[KU][2];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        w[u][mat] = W[(mat * KU + u) * 32 + lane];
        if constexpr (CS) {
          const bool raw = chunk_flags(warp, p0, mat) >> u & 1u;
          const uint32_t s1 = WS[(mat * KU + u) * 8 + (raw ? g : 0)];
          sw[u][mat] = raw ? s1 : ((s1 >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
        } else {
          sw[u][mat] = WS[(mat * KU + u) * 8 + g];
        }
      }
    // The activations' scale words: this lane's row of each m16 tile, the chunk's 2 KU bytes (4 a word); the MMA
    // takes a whole word and its byte selector picks the 32-k unit's byte (and the weights' word likewise).
    uint32_t sfaw[4][(KU + 1) / 2];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < (KU + 1) / 2; ++j)
        sfaw[mi][j] = reinterpret_cast<const uint32_t*>(SA + (mi * 16 + g + 8 * (lane & 1)) * (KC / 32))[j];
    // The chunk's MMAs; FULL (all 4 m16 tiles have rows: most tiles of a long chunk) without a branch between
    // them, so that the compiler can interleave the next unit's loads and unpacking with this one's MMAs.
    auto chunk = [&](auto full) {
      constexpr bool FULL = decltype(full)::value;
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int unit = 2 * u + blk;  // 32-k block within the chunk
          uint32_t af[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (!FULL && mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
            const int r = mi * 16 + g;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
            af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          }
#pragma unroll
          for (int mat = 0; mat < 2; ++mat)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (&w[u][mat].x)[2 * h + blk];
              uint32_t b0, b1;
              e2m1x8_split(word, b0, b1);  // the word expanded at once (common.cuh)
#pragma unroll
              for (int mi = 0; mi < 4; ++mi)
                if (FULL || mi < mt)
                  mma_e4m3_e2m1_sel(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1,
                                    sfaw[mi][unit >> 2], (uint16_t)(unit & 3), sw[u][mat], (uint16_t)(2 * h + blk));
            }
        }
    };
    if (mt == 4)
      chunk(std::true_type{});
    else
      chunk(std::false_type{});
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * s);
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> rows over the ring
  // (every consumer is past its last stage first), then act_quant per 32 columns
  asm volatile("bar.sync 1, %0;" ::"n"(32 * C) : "memory");
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r * L::kHS + col]) = pack_bf16x2(v[0], v[1]);
      }
  asm volatile("bar.sync 1, %0;" ::"n"(32 * C) : "memory");
  constexpr int NB = C / 2;  // 32-column blocks of the tile
  for (int u = warp; u < rows * NB; u += C) {
    const int r = u / NB, jb = u % NB;
    const float v = bf2f(sH[r * L::kHS + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 16 * C + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * NB + jb] = (uint8_t)ex;
  }
}

#include "kernels/up_pipe.cuh"

// The fused combine for one (column block, row group) whose picks are all done: per row, the outputs
// summed in ascending expert id in fp32, then the shared expert; 16 threads per row, 8 columns each.
// The dout lines are dead afterwards and leave L2 without a write-back.
template <bool H>
__device__ void combine_group(const MoePArgs& a, int cb, int grp) {
  const int sub = threadIdx.x & 15, c0 = cb * 128 + 8 * sub;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  const int m_end = min(a.M, (grp + 1) * kGroupRows);
  for (int m0 = grp * kGroupRows; m0 < m_end; m0 += 8) {
    const int m = m0 + (threadIdx.x >> 4);
    const bool ok = m < m_end;
    int ex[kTopK], pos[kTopK];
    if (ok) {
#pragma unroll
      for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
      for (int i = 1; i < kTopK; ++i)
#pragma unroll
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            const int te = ex[j], tp = pos[j];
            ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
          }
      float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + c0));
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      }
      const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + c0, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      stg_f8<H>(a.y + (size_t)m * kDimP + c0, s, pol_s);
    }
    __syncwarp();
    if (ok && (sub & 7) == 0)
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.dout + (size_t)pos[k] * kDimP + c0) : "memory");
  }
}

// Down: CTA = (128 output columns, one 64-row tile of an expert), 4 warps of 2 n16 groups each; the
// tile's h rows (all of K = 576) sit in shared memory, w2 streams from global into registers.
// FUSED: column-block-major order (one column block of all picks' outputs, P x 256 B, stays in L2),
// and each CTA counts its rows into their (column block, 64-row group); the CTA that completes a
// group runs its combine. Otherwise k_moe_combine runs afterwards over outputs that went to DRAM.
// CS: w2's scales from their 1-bit code (a.w.c2), as in k_moe_up_p; the flags read before the h rows.
template <bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_down_p(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP;  // 9 steps in 3 batches
  __shared__ __align__(16) uint8_t sA[kTileRows * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[kTileRows * kKB2P];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool early = a.early & kEarlyDown;
  if (!early) pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int ng = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x);  // output columns ng*128 .. +127
  const int4 te = ld_tile(a.tiles + tile);
  if (tile >= (int)ld_relaxed(reinterpret_cast<const uint32_t*>(a.ntiles))) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t* cp[2] = {};  // CS: this warp's two tiles' code blocks and raw flags (bit p: step p)
  uint32_t fl[2] = {};
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cp[i] + kP2P);
    }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS)
          s[u][i] = ldg32_sel<H>(fl[i] >> p0, 1u << u, sp[i] + (size_t)(p0 + u) * 32, cp[i] + p0 + u, pol_w);
        else
          s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  if (early) pdl_wait();
  pdl_launch_dependents();
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[u][i] = s[u][i];
        if constexpr (CS)
          if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        // acc[mi][j] receives one MMA per (step, blk) in the loop's order. The weight operands of the four
        // (group, h) pairs are expanded once; then each m16 tile loads its activation quad once and issues its
        // four MMAs. `mt` is uniform per CTA.
        uint32_t b0[4], b1[4], sfb[4];  // [2 * i + h]
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            e2m1x8_split(word, b0[2 * i + h], b1[2 * i + h]);  // the word expanded at once (common.cuh)
            sfb[2 * i + h] = (sw[u][i] >> (8 * (2 * h + blk))) & 0xFFu;
          }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint8_t* pa = sA + r * LDA + off;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(pa);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(pa + 8 * LDA);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(pa + 4);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(pa + 8 * LDA + 4);
          const uint32_t sfa = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
#pragma unroll
          for (int n = 0; n < 4; ++n) mma_e4m3_e2m1(acc[mi][n], a0, a1, a2, a3, b0[n], b1[n], sfa, sfb[n]);
        }
      }
  };
  cp_async_wait<0>();
  __syncthreads();
  compute(wa, sa, 0);
  load_w(wa, sa, 2 * KU);
  compute(wb, sb, KU);
  compute(wa, sa, 2 * KU);
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __shared__ int sgrp[kTileRows], nsgrp;
    if (tid == 0) nsgrp = 0;
    __syncthreads();  // every thread's stores precede the releases below
    const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
    if (tid < rows) {
      const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
      const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      __threadfence();
      if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
    __syncthreads();
    for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
  }
}

// ---- The down kernel, producer/consumer (k_moe_down_ws).
// Eight packed e2m1 nibbles (a word, low nibble first) -> two words of four bytes with the value in bits 5:2: the
// bytes of e2m1x4_expand(word & 0xFFFF) and e2m1x4_expand(word >> 16), from the even and the odd nibbles.
__device__ __forceinline__ void e2m1x8_expand(uint32_t w, uint32_t& lo, uint32_t& hi) {
  const uint32_t ev = (w << 2) & 0x3C3C3C3Cu, od = (w >> 2) & 0x3C3C3C3Cu;
  lo = __byte_perm(ev, od, 0x5140);
  hi = __byte_perm(ev, od, 0x7362);
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}

// The shared memory of k_moe_down_ws<C, KU, S>: the tile's h rows (k_moe_down_p's swizzle) and their scales (a row of
// 9 words, word p holding the bytes of step p's two 32-k units, so that one 32-bit load serves a step's MMAs), then a
// ring of S stages;
// a stage holds KU 64-k steps of the CTA's 8 n16 groups: per group and step the weights (512 bytes, each lane's 16 at
// lane * 16) and the scale words (32 bytes: the 8 words of g, or (coded) the code word first). Then the barriers:
// full[S], empty[S] and the rows'. After the k loop the outputs' bf16 rows sit over the h rows.
template <int C, int KU, int S>
struct DownWs {
  static constexpr int NCH = kP2P / KU, NT = 32 * (C + 1), kLdS = 4 * kP2P;
  static constexpr int kA = kTileRows * kInterP, kSS = kTileRows * kLdS;
  static constexpr int kW = 8 * KU * 512, kWS = 8 * KU * 32, kStage = kW + kWS;
  static constexpr int kRing = kA + kSS, kBars = kRing + S * kStage;
  static constexpr int kSmem = kBars + (2 * S + 1) * 8;
  static constexpr int kMinBlocks = 2 * kSmem <= 99 * 1024 ? 2 : 1;
};

// Down kernel, producer/consumer: C consumer warps and one mover warp (the last). A CTA is k_moe_down_p's: 128
// output columns (8 n16 groups) of one 64-row tile; consumer warp w computes the 8 / C groups w * 8 / C ... of them,
// the same MMAs in the same order. The mover copies the weight steps into the ring (counted on the stage's 'full'
// barrier), then the tile's h rows and their scales, then the remaining steps as the consumers release stages on
// 'empty'. No block-wide barrier in the k loop.
template <int C, int KU, int S, bool H, bool CS>
__global__ void __launch_bounds__(32 * (C + 1), DownWs<C, KU, S>::kMinBlocks) k_moe_down_ws(MoePArgs a) {
  using L = DownWs<C, KU, S>;
  constexpr int GPW = 8 / C, NCH = L::NCH, LDA = kInterP;
  static_assert(8 % C == 0, "8 n16 groups a CTA");
  static_assert(kP2P % KU == 0, "whole stages");
  extern __shared__ __align__(16) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::kBars);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int ng = a.cb0 + blockIdx.x;  // output columns ng*128 .. +127
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(a.l2 & 2 ? 1 : 0);
  const uint32_t s0 = smem_addr(smem), full0 = smem_addr(bars), empty0 = full0 + 8 * S, rows0 = full0 + 16 * S;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) mbar_init(full0 + 8 * s, 32), mbar_init(empty0 + 8 * s, C);
    mbar_init(rows0, 64);
  }
  __syncthreads();

  if (warp == C) {  // the mover
    uint32_t flg = 0;  // CS: the raw flags (bit p: step p) of the group this lane's quad copies
    if constexpr (CS) flg = __ldg(a.w.c2.code + ((size_t)e * kT2P + ng * 8 + (lane >> 2)) * kB2P + kP2P);
    (void)flg;
    const uint32_t ring0 = s0 + L::kRing;
    auto issue = [&](int c) {
      const uint32_t sW = ring0 + (c % S) * L::kStage, sWS = sW + L::kW;
#pragma unroll
      for (int u = 0; u < KU; ++u) {
        const int p = c * KU + u;
#pragma unroll
        for (int gq = 0; gq < 8; ++gq)
          cp_async16<H>(sW + (u * 8 + gq) * 512 + lane * 16,
                        a.w.w2 + (size_t)e * kW2P + ((size_t)(ng * 8 + gq) * kP2P + p) * 512 + lane * 16, true, pol_w);
        const int gq = lane >> 2, q4 = lane & 3, nq = ng * 8 + gq;
        const uint8_t* raw = a.w.s2 + (size_t)e * kS2P + ((size_t)nq * kP2P + p) * 32 + 16 * q4;
        if constexpr (CS) {
          if (flg >> p & 1u) {
            if (q4 < 2) cp_async16<H>(sWS + (u * 8 + gq) * 32 + 16 * q4, raw, true, pol_w);
          } else if (q4 == 0) {
            cp_async_n<H, 4>(sWS + (u * 8 + gq) * 32, a.w.c2.code + ((size_t)e * kT2P + nq) * kB2P + p, true, pol_w);
          }
        } else if (q4 < 2) {
          cp_async16<H>(sWS + (u * 8 + gq) * 32 + 16 * q4, raw, true, pol_w);
        }
      }
      mbar_arrive_cp_async(full0 + 8 * (c % S));
    };
    constexpr int PRE = S < NCH ? S : NCH;
    for (int c = 0; c < PRE; ++c) issue(c);
    // the tile's h rows, then their scales (plain loads and stores: 18 bytes a row are not 4-byte aligned)
    for (int i = lane; i < kTileRows * (LDA / 16); i += 32) {
      const int r = i / (LDA / 16), c16 = i % (LDA / 16);
      cp_async16<H>(s0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                    a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
    }
    mbar_arrive_cp_async(rows0);
    // all loads first (kTileRows * kP2P / 32 = 18 a lane): their latencies overlap
    uint32_t sv[kTileRows * kP2P / 32];
#pragma unroll
    for (int j = 0; j < kTileRows * kP2P / 32; ++j) {
      const int i = lane + 32 * j, r = i / kP2P, k = i % kP2P;
      sv[j] = r < rows ? *reinterpret_cast<const uint16_t*>(a.hs + (size_t)(base + r) * kKB2P + 2 * k) : 0x7F7Fu;
    }
#pragma unroll
    for (int j = 0; j < kTileRows * kP2P / 32; ++j) {
      const int i = lane + 32 * j, r = i / kP2P, k = i % kP2P;
      *reinterpret_cast<uint32_t*>(smem + L::kA + r * L::kLdS + 4 * k) = sv[j];
    }
    mbar_arrive(rows0);
    for (int c = PRE; c < NCH; ++c) {
      mbar_wait(empty0 + 8 * (c % S), (uint32_t)(c / S - 1) & 1u);
      issue(c);
    }
    return;
  }

  // the consumers
  uint32_t fl[GPW] = {};  // CS: this warp's groups' raw flags (bit p: step p)
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < GPW; ++i) fl[i] = __ldg(a.w.c2.code + ((size_t)e * kT2P + ng * 8 + GPW * warp + i) * kB2P + kP2P);
  float acc[4][2 * GPW][4];  // [m16 tile][group i: lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2 * GPW; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  mbar_wait(rows0, 0);
  const uint32_t abase = s0 + g * LDA + 8 * t;
  // 0, but not known to be: the fragment's words 0 and 2 stay two 32-bit loads, which land in the MMA's registers
  // directly (a 64-bit load of the pair would need four moves to build the fragment's order)
  const uint32_t nomerge = (uint32_t)a.cb0 >> 20;
  const uint8_t* sS = smem + L::kA;
  for (int c = 0; c < NCH; ++c) {
    const int s = c % S;
    mbar_wait(full0 + 8 * s, (uint32_t)(c / S) & 1u);
    const uint8_t* ST = smem + L::kRing + s * L::kStage;
    const uint4* W = reinterpret_cast<const uint4*>(ST);
    const uint32_t* WS = reinterpret_cast<const uint32_t*>(ST + L::kW);
    uint4 w[KU][GPW];
    uint32_t sw[KU][GPW];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < GPW; ++i) {
        const int gq = GPW * warp + i;
        w[u][i] = W[(u * 8 + gq) * 32 + lane];
        if constexpr (CS) {
          const bool raw = fl[i] >> (c * KU + u) & 1u;
          const uint32_t s1 = WS[(u * 8 + gq) * 8 + (raw ? g : 0)];
          sw[u][i] = raw ? s1 : ((s1 >> g) & 0x01010101u) + a.w.c2.base4;
        } else {
          sw[u][i] = WS[(u * 8 + gq) * 8 + g];
        }
      }
    // The activations' scale words: this lane's row of each m16 tile, one word a step (byte blk: the unit's).
    uint32_t sfaw[KU][4];
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
        sfaw[u][mi] = reinterpret_cast<const uint32_t*>(sS + (mi * 16 + g + 8 * (lane & 1)) * L::kLdS)[c * KU + u];
    auto chunk = [&](auto full) {
      constexpr bool FULL = decltype(full)::value;
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          // this lane's fragment base for the step's unit blk (the swizzle flips the unit's low bit for rows 2, 3 mod 4)
          const uint32_t aa = abase + 64 * (c * KU + u) + 32 * (blk ^ ((g >> 1) & 1)), ab = aa + 4 + nomerge;
          uint32_t b0[2 * GPW], b1[2 * GPW];  // [2 * i + h]
#pragma unroll
          for (int i = 0; i < GPW; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) e2m1x8_expand((&w[u][i].x)[2 * h + blk], b0[2 * i + h], b1[2 * i + h]);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (!FULL && mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
            // the fragment's four words, one 32-bit load each (rows r and r + 8 share the swizzle)
            const uint32_t pa = aa + mi * 16 * LDA, pb = ab + mi * 16 * LDA;
            const uint32_t a0 = lds32(pa), a1 = lds32(pa + 8 * LDA), a2 = lds32(pb), a3 = lds32(pb + 8 * LDA);
#pragma unroll
            for (int i = 0; i < GPW; ++i)
#pragma unroll
              for (int h = 0; h < 2; ++h)
                mma_e4m3_e2m1_sel(acc[mi][2 * i + h], a0, a1, a2, a3, b0[2 * i + h], b1[2 * i + h], sfaw[u][mi],
                                  (uint16_t)blk, sw[u][i], (uint16_t)(2 * h + blk));
          }
        }
    };
    if (mt == 4)
      chunk(std::true_type{});
    else
      chunk(std::false_type{});
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * s);
  }

  // bf16 outputs through shared memory (over the h rows, once every consumer is past its last read), then
  // 16-byte stores of whole 256-byte row pieces
  asm volatile("bar.sync 1, %0;" ::"n"(32 * C) : "memory");
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2 * GPW; ++j) {
      const int r = mi * 16 + g, cc = 16 * GPW * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + cc]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + cc]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  asm volatile("bar.sync 1, %0;" ::"n"(32 * C) : "memory");
  for (int i = tid; i < rows * 16; i += 32 * C) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
}

// Down, a CTA per (tile, a.gcb column blocks of 128): the tile's h rows go to shared memory once, w2
// streams from global into registers D steps of 64 k ahead with no break between column blocks, and
// each block's bf16 outputs leave through shared memory, 32 rows at a time, while the next block's
// first weights are in flight (46.7 KB of shared memory: 2 CTAs per SM, as k_moe_down_p). FUSED as in
// k_moe_down_p: the grid runs column group by column group, and the CTA that completes a (column
// block, 64-row group) runs its combine. Every output is k_moe_down_p's sum, in its order.
constexpr int kDownGSmem = kTileRows * kInterP + kTileRows * kKB2P + 32 * (128 + 8) * 2;

template <int D, bool FUSED, bool H>
__global__ void __launch_bounds__(128) k_moe_down_g(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        // acc[mi][j] receives one MMA per (step, blk) in the loop's order. The weight operands of the four
        // (group, h) pairs are expanded once; then each m16 tile loads its activation quad once and issues its
        // four MMAs. `mt` is uniform per CTA.
        uint32_t b0[4], b1[4], sfb[4];  // [2 * i + h]
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            e2m1x8_split(word, b0[2 * i + h], b1[2 * i + h]);  // the word expanded at once (common.cuh)
            sfb[2 * i + h] = (s[j][i] >> (8 * (2 * h + blk))) & 0xFFu;
          }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint8_t* pa = sA + r * LDA + off;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(pa);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(pa + 8 * LDA);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(pa + 4);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(pa + 8 * LDA + 4);
          const uint32_t sfa = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
#pragma unroll
          for (int n = 0; n < 4; ++n) mma_e4m3_e2m1(acc[mi][n], a0, a1, a2, a3, b0[n], b1[n], sfa, sfb[n]);
        }
      }
      // the slot's next step: D past this one, in this block or the next
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

// k_moe_down_g with w2's scales from their 1-bit code (a.w.c2), as k_moe_down_p<.., true> reads them: a step's
// scale word is its code word, rebuilt as ((word >> g) & 0x01010101) + base4, or, flagged raw, the raw word. The
// rebuilt word is the raw word byte for byte (k_scale_code, moe.cu, codes a step only when all its 32 scales are b or
// b + 1), so every MMA takes the same operands in the same order as k_moe_down_g's. A separate kernel, launched only
// with DSGB10_PF_DOWN_CS=1 and weights that carry the code (launch_down_g); k_moe_down_g itself is unchanged.
template <int D, bool FUSED, bool H>
__global__ void __launch_bounds__(128) k_moe_down_g_cs(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  // the code blocks of the same groups (k_moe_down_p's cp: tile ng * 8 + 2 * warp + i), and the raw flags (bit p: step p)
  // of the column block being computed (fc) and of the next (fn): a load runs at most D <= kP2P steps ahead, so it
  // reaches the next block, never the one after
  const uint32_t* c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
  uint32_t fc[2], fn[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    fc[i] = __ldg(c0 + (size_t)i * kB2P + kP2P);
    if (nb > 1) fn[i] = __ldg(c0 + (size_t)(8 + i) * kB2P + kP2P);
  }
  uint4 w[D][2];
  uint32_t s[D][2];  // a step's scale word: raw (flagged) or its code word
  auto load = [&](int j, int b, int p, bool next) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      s[j][i] = ldg32_sel<H>(next ? fn[i] : fc[i], 1u << p, s0 + st * 32, c0 + (size_t)(8 * b + i) * kB2P + p, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j, false);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];  // the scale words (rebuilt from the code unless flagged raw), as k_moe_down_p's CS build
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if (!(fc[i] >> p & 1u)) sw[i] = ((sw[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        // acc[mi][j] receives one MMA per (step, blk) in the loop's order. The weight operands of the four
        // (group, h) pairs are expanded once; then each m16 tile loads its activation quad once and issues its
        // four MMAs. `mt` is uniform per CTA.
        uint32_t b0[4], b1[4], sfb[4];  // [2 * i + h]
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            e2m1x8_split(word, b0[2 * i + h], b1[2 * i + h]);  // the word expanded at once (common.cuh)
            sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
          }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint8_t* pa = sA + r * LDA + off;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(pa);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(pa + 8 * LDA);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(pa + 4);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(pa + 8 * LDA + 4);
          const uint32_t sfa = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
#pragma unroll
          for (int n = 0; n < 4; ++n) mma_e4m3_e2m1(acc[mi][n], a0, a1, a2, a3, b0[n], b1[n], sfa, sfb[n]);
        }
      }
      // the slot's next step: D past this one, in this block or the next
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS, (p + D) / NS != 0);
    }
    // the next block's flags become the current; the one after it is fetched (first read by a load of the next block)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      fc[i] = fn[i];
      if (b + 2 < nb) fn[i] = __ldg(c0 + (size_t)(8 * (b + 2) + i) * kB2P + kP2P);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

template <bool H>
__global__ void __launch_bounds__(128) k_moe_combine(MoePArgs a) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  for (int c = a.cb0 * 16 + threadIdx.x; c < (a.cb0 + a.ncb) * 16; c += 128) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const uint4 v = ldg128<H>(a.dout + (size_t)pos[k] * kDimP + 8 * c, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    }
    const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + 8 * c, pol_s);
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    stg_f8<H>(a.y + (size_t)m * kDimP + 8 * c, s, pol_s);
  }
}

// The combine fused into the reduce-scatter of its output (moe_combine_rs). A quarter (rank k's rows
// [k rq, (k + 1) rq) of the column group) is one stream of rq * cols fp32, posted in pieces of up to
// cap / 4 bytes as comm's bulk reduce-scatter posts them, with its pipeline: piece i + 1 summed into
// its send buffer while i travels, then i reduced and i + 2 summed in. A send buffer's 16 bytes are
// four columns of a row: its six outputs in ascending expert id, then the shared expert, in fp32 from
// 0 as k_moe_combine adds them (zeros past M). This rank's quarter of the four contributions is summed
// in rank order (comm's sum4_f32) and rounded to bf16.
struct CombRsArgs {
  const __nv_bfloat16 *dout, *shout;
  const int* pos_srt;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

// A thread has four 16-byte units in flight, not one: in the copy those of the four ranks' quarters, in the reduction those of four turns of its loop. A unit
// waits for its picks' places and then for their outputs, two trips to memory.
__global__ void __launch_bounds__(256) k_moe_combine_rs(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)a.rq * a.cols * 4, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 4;  // element of the quarter's stream
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      int pos[4][kTopK];
      uint2 v[4][kTopK + 1];
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int x = 0; x < kTopK; ++x) pos[k][x] = k * a.rq + r < a.M ? __ldg(a.pos_srt + (k * a.rq + r) * kTopK + x) : 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int m = k * a.rq + r;
        const bool ok = m < a.M;
#pragma unroll
        for (int x = 0; x < kTopK; ++x)
          v[k][x] = ok ? __ldcs(reinterpret_cast<const uint2*>(a.dout + (size_t)pos[k][x] * kDimP + col)) : make_uint2(0u, 0u);
        v[k][kTopK] = ok ? __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col)) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        if (k * a.rq + r < a.M)
#pragma unroll
          for (int y = 0; y <= kTopK; ++y)
            x[0] += bf16_lo(v[k][y].x), x[1] += bf16_hi(v[k][y].x), x[2] += bf16_lo(v[k][y].y), x[3] += bf16_hi(v[k][y].y);
        sb[(size_t)k * pl + j] = make_uint4(__float_as_uint(x[0]), __float_as_uint(x[1]), __float_as_uint(x[2]), __float_as_uint(x[3]));
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j0 = t0; j0 < pl; j0 += 4 * stride) {
      uint4 v[4][comm::kRanks];
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int k = 0; k < comm::kRanks; ++k)
          if (j0 + u * stride < pl) v[u][k] = comm::ld_cv16(comm::src(ch, s, k) + qoff + (size_t)(j0 + u * stride) * 16);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t j = j0 + u * stride;
        if (j >= pl) break;
        float x[4] = {__uint_as_float(v[u][0].x), __uint_as_float(v[u][0].y), __uint_as_float(v[u][0].z), __uint_as_float(v[u][0].w)};
#pragma unroll
        for (int k = 1; k < comm::kRanks; ++k)
          x[0] += __uint_as_float(v[u][k].x), x[1] += __uint_as_float(v[u][k].y), x[2] += __uint_as_float(v[u][k].z), x[3] += __uint_as_float(v[u][k].w);
        const size_t e = (i * piece + (size_t)j * 16) / 4;
        const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);  // s - 1's send buffer, as in comm's reduce_scatter_bulk_kernel
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

#include "kernels/down_band.cuh"

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

// Workspace carve-up (shared by moe_prefill and its size query).
struct MoePWs {
  int *cnt, *off, *cursor, *ntiles, *done;
  int4* tiles;
  uint8_t* slot;
  void* room;  // k_moe_up_pipe's tiles
  BandHead* band;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs, *shq, *shs;
  __nv_bfloat16 *dout, *shout;
  size_t bytes;
};

// bands: for two passes that go through in bands (moe_band_up / moe_band_down with the shared expert in them), which need no output of a pick or of the shared expert in
// memory, only one band's running totals (8,192 rows).
MoePWs carve(void* base, int M, int E, bool bands = false) {
  const size_t P = (size_t)M * kTopK, maxt = E + P / kTileRows + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePWs w;
  w.cnt = reinterpret_cast<int*>(take(E * 4));
  w.off = reinterpret_cast<int*>(take((E + 1) * 4));
  w.cursor = reinterpret_cast<int*>(take(E * 4));
  w.ntiles = reinterpret_cast<int*>(take(4));
  w.done = reinterpret_cast<int*>(take((size_t)kColBlocks * ((M + kGroupRows - 1) / kGroupRows) * 4));
  w.tiles = reinterpret_cast<int4*>(take(maxt * 16));
  w.perm_tok = reinterpret_cast<int*>(take(P * 4));
  w.pos_of = reinterpret_cast<int*>(take(P * 4));
  w.pos_srt = reinterpret_cast<int*>(take(P * 4));
  w.perm_w = reinterpret_cast<float*>(take(P * 4));
  w.hq = take(P * kInterP);
  w.hs = take(P * kKB2P);
  w.shq = take((size_t)M * kInterP);
  w.shs = take((size_t)M * kKB2P);
  w.dout = reinterpret_cast<__nv_bfloat16*>(take(bands ? (size_t)8192 * kBandCols * 4 : P * kDimP * 2));
  w.shout = reinterpret_cast<__nv_bfloat16*>(take(bands ? 0 : (size_t)M * kDimP * 2));
  w.slot = take(P);  // each pick's place in its row, by expert id (k_moe_down_band)
  w.room = take(pipe_room_bytes(P, E));
  w.band = reinterpret_cast<BandHead*>(take(band_room_bytes(M, E)));
  w.bytes = o;
  return w;
}

PrefillTuning g_tune;
// k_moe_down_g's column blocks per CTA by default, for the separate and the fused combine (0: k_moe_down_p)
constexpr int kDownGroup = 0, kDownGroupF = 0;
constexpr int kTileOrder = 0;   // tile_pos's k by default (0: descending count)
constexpr int kUpPrefetch = 0;  // k_moe_up_p's L2 prefetch distance in chunks by default (0: none)
constexpr int kUpKernel = 1;    // the up kernel by default: k_moe_up_ws's shape 1 (4 consumer warps, 2 stages of 128 k)
constexpr int kDownKernel = 1;  // the down kernel for chunks of down_ws_rows() rows or more: k_moe_down_ws's shape (down_ws_shape)
constexpr int kDownWsRows = 4096;  // below it k_moe_down_p: a short chunk has too few tiles for the mover's ring to pay
// DSGB10_PF_DWS: unset, the default (kDownWsRows); 0, k_moe_down_p at every size; N > 0, k_moe_down_ws from N rows a chunk
int down_ws_rows() {
  static const int rows = [] {
    const char* e = std::getenv("DSGB10_PF_DWS");
    if (!e || !*e) return kDownWsRows;
    const int v = std::atoi(e);
    return v > 0 ? v : INT_MAX;
  }();
  return rows;
}

// DSGB10_PF_DOWN_CS=1: k_moe_down_g reads w2's scales from their 1-bit code when the weights carry it (k_moe_down_g_cs:
// the same bits, fewer scale bytes); unset or anything else, the raw scales (k_moe_down_g). Read once.
bool pf_down_cs() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_PF_DOWN_CS");
    const bool v = e && e[0] == '1' && e[1] == 0;
    if (v) std::fprintf(stderr, "pf: k_moe_down_g reads w2's scales from their code (DSGB10_PF_DOWN_CS=1)\n");
    return v;
  }();
  return on;
}

// k_moe_down_g by column groups of G blocks, with g_tune.dring (3 or 9) weight steps in flight; cs: k_moe_down_g_cs
void launch_down_g(MoePArgs a, int G, int maxt, bool fused, bool h, cudaStream_t st, bool cs = false) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2][2] = {{{k_moe_down_g<3, false, false>, k_moe_down_g<3, false, true>},
                                 {k_moe_down_g<3, true, false>, k_moe_down_g<3, true, true>}},
                                {{k_moe_down_g<9, false, false>, k_moe_down_g<9, false, true>},
                                 {k_moe_down_g<9, true, false>, k_moe_down_g<9, true, true>}}};
  static const K kc[2][2][2] = {{{k_moe_down_g_cs<3, false, false>, k_moe_down_g_cs<3, false, true>},
                                 {k_moe_down_g_cs<3, true, false>, k_moe_down_g_cs<3, true, true>}},
                                {{k_moe_down_g_cs<9, false, false>, k_moe_down_g_cs<9, false, true>},
                                 {k_moe_down_g_cs<9, true, false>, k_moe_down_g_cs<9, true, true>}}};
  a.gcb = G;
  const int ncg = (a.ncb + G - 1) / G;
  launch_pdl((cs ? kc : ks)[g_tune.dring == 9][fused][h], fused ? dim3(maxt, ncg) : dim3(ncg, maxt), dim3(128), kDownGSmem,
             st, true, a);
}

// k_moe_up_ws's shapes (PrefillTuning::upk 1..): consumer warps C, 64-k steps a stage KU, stages S.
struct UpWsShape {
  int C, KU, S;
};
constexpr UpWsShape kUpWsShapes[] = {{0, 0, 0}, {4, 2, 2}, {6, 2, 2}, {12, 2, 2}, {4, 4, 2}, {6, 2, 3}, {4, 2, 3}};
constexpr int kUpWsN = sizeof(kUpWsShapes) / sizeof(kUpWsShapes[0]);

template <int C, int KU, int S>
void launch_up_ws_shape(const MoePArgs& a, int maxt, bool h, bool cs, cudaStream_t st) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2] = {{k_moe_up_ws<C, KU, S, false, false>, k_moe_up_ws<C, KU, S, false, true>},
                             {k_moe_up_ws<C, KU, S, true, false>, k_moe_up_ws<C, KU, S, true, true>}};
  static const bool once = [] {
    for (auto& r : ks)
      for (K k : r) {
        set_smem(k, UpWs<C, KU, S>::kSmem);
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
      }
    return true;
  }();
  (void)once;
  launch_pdl(ks[h][cs], dim3(kInterP / (16 * C), maxt), dim3(UpWs<C, KU, S>::NT), UpWs<C, KU, S>::kSmem, st, true, a);
}

// k_moe_up_pipe: its tiles, then one block an SM. room: pipe_room_bytes(P, E), 128-byte aligned
constexpr int kUpPipe = 7;  // PrefillTuning::upk
constexpr int kUpPipeRows = 4096;  // below, its one block an SM has too few pieces (level at 4,096 rows, 5 % faster at 8,192); a test of the kernels sets kUpPipe with fewer
void launch_up_pipe(const MoePArgs& a, void* room, bool cs, cudaStream_t st) {
  using K = void (*)(MoePArgs, PipeHead*, const int4*);
  static const K ks[2] = {k_moe_up_pipe<false>, k_moe_up_pipe<true>};
  static const bool once = [] {
    for (K k : ks) {
      set_smem(k, kPipeSmem);
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
    return true;
  }();
  (void)once;
  PipeHead* const head = static_cast<PipeHead*>(room);
  int4* const tiles = reinterpret_cast<int4*>(head + 1);
  launch_pdl(k_moe_pipe_tiles, dim3(1), dim3(1024), 0, st, true, (const int*)a.cnt, (const int*)a.off, a.E, head, tiles);
  launch_pdl(ks[cs], dim3(48), dim3(kPipeThreads), kPipeSmem, st, true, a, head, (const int4*)tiles);
}

void launch_up_ws(const MoePArgs& a, int v, int maxt, bool h, bool cs, cudaStream_t st) {
  switch (v) {
    case 1: return launch_up_ws_shape<4, 2, 2>(a, maxt, h, cs, st);
    case 2: return launch_up_ws_shape<6, 2, 2>(a, maxt, h, cs, st);
    case 3: return launch_up_ws_shape<12, 2, 2>(a, maxt, h, cs, st);
    case 4: return launch_up_ws_shape<4, 4, 2>(a, maxt, h, cs, st);
    case 5: return launch_up_ws_shape<6, 2, 3>(a, maxt, h, cs, st);
    case 6: return launch_up_ws_shape<4, 2, 3>(a, maxt, h, cs, st);
    case kUpPipe: return launch_up_pipe(a, a.room, cs, st);
    default: die("up kernel variant %d (1..%d)", v, kUpWsN - 1);
  }
}

// k_moe_down_ws's shapes (PrefillTuning::dwk 1..): consumer warps C, 64-k steps a stage KU, stages S.
constexpr UpWsShape kDownWsShapes[] = {{0, 0, 0}, {4, 1, 2}, {8, 1, 2}, {2, 1, 2}, {4, 1, 3}, {4, 3, 2}, {4, 1, 4}};
constexpr int kDownWsN = sizeof(kDownWsShapes) / sizeof(kDownWsShapes[0]);

template <int C, int KU, int S>
void launch_down_ws_shape(const MoePArgs& a, int maxt, bool h, bool cs, cudaStream_t st) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2] = {{k_moe_down_ws<C, KU, S, false, false>, k_moe_down_ws<C, KU, S, false, true>},
                             {k_moe_down_ws<C, KU, S, true, false>, k_moe_down_ws<C, KU, S, true, true>}};
  static const bool once = [] {
    for (auto& r : ks)
      for (K k : r) {
        set_smem(k, DownWs<C, KU, S>::kSmem);
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
      }
    return true;
  }();
  (void)once;
  launch_pdl(ks[h][cs], dim3(a.ncb, maxt), dim3(DownWs<C, KU, S>::NT), DownWs<C, KU, S>::kSmem, st, true, a);
}

void launch_down_ws(const MoePArgs& a, int v, int maxt, bool h, bool cs, cudaStream_t st) {
  switch (v) {
    case 1: return launch_down_ws_shape<4, 1, 2>(a, maxt, h, cs, st);
    case 2: return launch_down_ws_shape<8, 1, 2>(a, maxt, h, cs, st);
    case 3: return launch_down_ws_shape<2, 1, 2>(a, maxt, h, cs, st);
    case 4: return launch_down_ws_shape<4, 1, 3>(a, maxt, h, cs, st);
    case 5: return launch_down_ws_shape<4, 3, 2>(a, maxt, h, cs, st);
    case 6: return launch_down_ws_shape<4, 1, 4>(a, maxt, h, cs, st);
    default: die("down kernel variant %d (1..%d)", v, kDownWsN - 1);
  }
}

// Where the scales ahead of their stage are faster (measured from 128 to 8,192 rows with the engine's widths, 9 and 14 tiles). K = 5120: 1 to 14 %,
// but not at 140 and 144 tiles, a first wave of two tiles an SM and then about one for each: there the launch ends later than the other kernel's.
// K = 1280 and 2048: up to 4 % from this much work on; below it the last wave decides, -5 to +4 %.
bool scales_ahead_wins(int K, int tiles) {
  return (int64_t)tiles * K >= 960 * 2048 || (K >= 4096 && (tiles <= 136 || tiles > 144));
}

// Row tiles a slab. Weights larger than the L2 (24 MiB) are read from memory again for every row of tiles when the n-tiles go first; the Engram's
// (4 x 6,400 columns, K = 6144, 150 MiB) ran at 55 TFLOPS, bound by memory. In slabs whose activations stay in the L2 every weight is read once
// a slab: 170 to 180 TFLOPS with 9 MiB a slab, 12 row tiles (4 to 20 measured, from 1,024 to 8,192 rows).
int gemm_slab(int K, int bm, int64_t weights) { return weights > 24 << 20 ? std::max(1, (9 << 20) / (bm * K)) : 0; }

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void launch_gemm_fp8(const GemmArgs& a, int ntiles, cudaStream_t st) {
  if constexpr (kScalesAhead<BM, BN, WM, WN, STAGES>)
    if (a.K % 128 == 0 && (g_tune.sf == 2 || (g_tune.sf == 1 && scales_ahead_wins(a.K, ntiles * ((a.M + BM - 1) / BM))))) {
      GemmArgs b = a;
      b.slab = g_tune.slab >= 0 ? g_tune.slab : gemm_slab(a.K, BM, (int64_t)ntiles * BN * a.K);
      return launch_gemm_fp8_sf<BM, BN, WM, WN, STAGES, EPI, true>(b, ntiles, st);
    }
  launch_gemm_fp8_sf<BM, BN, WM, WN, STAGES, EPI, false>(a, ntiles, st);
}

void gemm_fp8_any(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, int epi,
                  uint8_t* hq, uint8_t* hs, int n_inter, cudaStream_t st) {
  if (M < 1 || K % 64 || nseg < 1 || nseg > kMaxSegs) die("gemm_fp8_p: M=%d K=%d nseg=%d", M, K, nseg);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = nseg, a.hq = hq, a.hs = hs, a.n_inter = n_inter;
  bool all128 = true;
  for (int i = 0; i < nseg; ++i) {
    a.seg[i] = segs[i];
    if (segs[i].N % 64) die("gemm_fp8_p: segment %d N=%d not a multiple of 64", i, segs[i].N);
    all128 &= segs[i].N % 128 == 0;
  }
  // Tiles (measured at M = 2048 / 4096, docs in README): 128x128 with 4 warps of 64x64 and 3 stages
  // (48 KB, two CTAs per SM) beats 8-warp and 128x256 / 256x128 tiles by 5-25 %.
  const int v = g_tune.fp8;
  if (epi == kEpiSwiglu) {
    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);
    if (g_tune.small || M <= g_tune.sh_m) {  // 32 columns of w1 and w3 a tile: one act_quant group
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      return;
    }
    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);
    return;
  }
  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged
    const int sb = g_tune.small == 1 ? 64 : 32;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);
      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
    }
    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  int bn = v == 2 || v == 5 ? 256 : 128;
  for (int i = 0; i < nseg; ++i)
    if (segs[i].N % bn) bn = all128 ? 128 : 64;
  a.tile0[0] = 0;
  for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
  const int nt = a.tile0[nseg];
  if (bn == 64) launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256 && v == 5) launch_gemm_fp8<128, 256, 64, 64, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256) launch_gemm_fp8<128, 256, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 1) launch_gemm_fp8<128, 128, 64, 32, 3, kEpiBf16>(a, nt, st);
  else if (v == 3) launch_gemm_fp8<256, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiBf16>(a, nt, st);
  else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
}

}  // namespace

void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st);
}

void gemm_fp8_sum4_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg& seg, int K, const GemmGroups& grp, float* total, cudaStream_t st) {
  if (M < 1 || K % 128 || seg.N % 128 || grp.n != 4 || (reinterpret_cast<uintptr_t>(total) & 127)) die("gemm_fp8_sum4_p: M=%d N=%d K=%d", M, seg.N, K);
  constexpr size_t smem = 3 * 256 * 64 + 2 * 128 * 4;
  static const bool once = [] { set_smem(k_gemm_fp8_sum4, smem); return true; }();
  (void)once;
  const int mt = (M + 127) / 128, slabs = std::max(1, (mt + 10) / 11);  // a slab's rows (128 x 4 K bytes a tile), the totals in flight and the weights' front in the L2
  const Sum4Args a{xq, xs, seg.W, seg.S, M, K, seg.N, (mt + slabs - 1) / slabs, grp.x - K, grp.xs - K / 32, grp.W - (size_t)K * 8, grp.S - K / 32, seg.y, total};
  launch_pdl(k_gemm_fp8_sum4, dim3(seg.N / 128, mt), dim3(128), smem, st, true, a);
}

void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st) {
  if (n % 8 || slot % 8) die("sum4_bf16_p: n=%zu slot=%zu", n, slot);
  if (!n) return;
  const size_t n16 = n / 8;
  const int blocks = (int)std::min<size_t>((n16 + 255) / 256, 48 * 8);
  launch_pdl(k_sum4_bf16, dim3(blocks), dim3(256), 0, st, true, reinterpret_cast<const uint4*>(part), slot / 8, n16,
             reinterpret_cast<uint4*>(out));
}

void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  // small-M tiles (the router gate: N = 384 in 12 or 24 CTAs per M tile instead of 3)
  if ((g_tune.small == 1 || (N == 384 && M <= g_tune.gate_m)) && N % 32 == 0) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
  if (g_tune.small == 2 && N % 16 == 0) return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
  if (N % 128 == 0) launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else if (N % 64 == 0) launch_gemm16<128, 64, 64, 32, 3, false>(a, st);
  else launch_gemm16<128, 32, 32, 32, 3, false>(a, st);
}

void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st) {
  if (M < 1 || K % 64 || N0 % 64 || N % 64 || N0 > N || (N > N0 && !W1))
    die("gemm_bf16_rows_p: M=%d N0=%d N=%d K=%d", M, N0, N, K);
  G16Args a{x, K, M, K, reinterpret_cast<const uint8_t*>(W0), nullptr, N, N, y0, nullptr, nullptr, nullptr};
  a.ldw = K, a.N0 = N0, a.W1 = reinterpret_cast<const uint8_t*>(W1), a.yf1 = y1, a.rnd = round_bf16;
  // 128x128 tiles while they make two waves, else 64x64 (both divide every segment)
  if (N0 % 128 == 0 && N % 128 == 0 && N / 128 * ((M + 127) / 128) >= 96)
    launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else
    launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
}

void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st, const GemmGroups& grp, bool turned) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, y, q, qs};
  a.grp = grp;
  if (grp.n > 1 && (y || !q)) die("gemm_woa_p: groups go out as act_quant");
  // 128x256 tiles while they make two waves or more; smaller tiles for short chunks
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (turned) {
    if (t256 && N / 256 * mtiles * grp.n >= 96) return launch_gemm16<128, 256, 64, 64, 3, true, true>(a, st);
    if (N / 128 * mtiles >= 96 || grp.n > 1) return launch_gemm16<128, 128, 64, 32, 3, true, true>(a, st);
    return launch_gemm16<64, 64, 32, 32, 4, true, true>(a, st);
  }
  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);
  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  if (g_tune.w16 == 4 && t256) return launch_gemm16<128, 256, 64, 32, 3, true>(a, st);  // 16 warps: four a sub-core take turns at its MMAs, not two
  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (g_tune.w16 == 2) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else if (g_tune.w16 == 3) launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
  else if (t256 && N / 256 * mtiles * grp.n >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96 || grp.n > 1) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st) {
  if (M < 1 || K % 64 || N % 64) die("gemm_fp8w_f32_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};
  // one M tile of 128 rows: W read once
  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);
}

void prefill_tuning(const PrefillTuning& t) { g_tune = t; }
int prefill_rs_blocks() { return g_tune.rs; }
int prefill_comb_blocks() { return g_tune.comb; }
bool prefill_two() { return g_tune.two != 0; }
bool prefill_pair() { return g_tune.pair != 0; }
int prefill_from() { return g_tune.from; }

namespace {
std::string g_pf_file, g_pf_text = "\x01";
long g_pf_stamp = -2;
int g_pf_rank = -1;
bool g_two_fixed = false;  // `two` decides which collectives run: chosen at the start, never again from a file that the ranks read one by one
void pf_apply(const std::string& text) {
  if (text == g_pf_text) return;
  g_pf_text = text;
  const PrefillTuning def;
  int hc = 0, gate = 0, sh = 0, down = 0, sf = 0, rs = def.rs, comb = def.comb, hcr = 0, hcp = -1, two = def.two, pair = def.pair, from = def.from;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    std::string tok = text.substr(i, j - i);
    i = j + 1;
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    const std::string name = tok.substr(0, eq);
    const int v = eq == std::string::npos ? -1 : std::atoi(tok.c_str() + eq + 1);
    if (name == "hc") hc = v >= 0 ? v : 344;
    else if (name == "gate") gate = v >= 0 ? v : 256;
    else if (name == "sh") sh = v >= 0 ? v : 256;
    else if (name == "small") gate = sh = v >= 0 ? v : 256;
    else if (name == "down") down = v >= 0 ? v : 4096;
    else if (name == "sf") sf = v >= 0 ? v : 1;
    else if (name == "rs") rs = v;
    else if (name == "comb") comb = v;
    else if (name == "hcr") hcr = v;
    else if (name == "hcp") hcp = v;
    else if (name == "two") two = v != 0;
    else if (name == "pair") pair = v != 0;
    else if (name == "from") from = v;
    else die("DSGB10_PF_TUNE: unknown item '%s' (hc, gate, sh, small, down, sf, rs, comb, hcr, hcp, two, from, pair)", tok.c_str());
  }
  if (sf > 2) die("DSGB10_PF_TUNE: sf=%d (0, 1 or 2)", sf);
  if (hc > 512) die("DSGB10_PF_TUNE: hc=%d (at most 512 rows a rank)", hc);
  // every block of an exchange's kernel waits for the others, so all of them must run at once: at most one per SM
  if (rs < 1 || rs > 48 || comb < 1 || comb > 48) die("DSGB10_PF_TUNE: rs=%d comb=%d (1 to 48 blocks)", rs, comb);
  if (hcr && hcr != 4 && hcr != 8 && hcr != 16 && hcr != 32) die("DSGB10_PF_TUNE: hcr=%d (4, 8, 16 or 32 rows)", hcr);
  if (from && (from < 2112 || from > 8128 || from % 64)) die("DSGB10_PF_TUNE: from=%d (2112 to 8128 rows, a multiple of 64)", from);
  if (hcp < -1 || hcp > 16) die("DSGB10_PF_TUNE: hcp=%d (0 to 16 blocks)", hcp);
  g_tune.gate_m = gate, g_tune.sh_m = sh, g_tune.down_m = down, g_tune.sf = sf, g_tune.rs = rs, g_tune.comb = comb, g_tune.pair = pair, g_tune.from = from;
  if (!g_two_fixed) g_tune.two = two;
  hc_boundary_split(hc, 0);
  hc_boundary_tuning(hcr, hcp);
  std::fprintf(stderr, "pf: rank %d: prefill tuning hc %d gate %d sh %d down %d sf %d rs %d comb %d hcr %d hcp %d two %d from %d pair %d\n", g_pf_rank, hc, gate, sh, down, sf, rs, comb, hcr, hcp, (int)g_tune.two, from, pair);
}
}  // namespace

void prefill_tune_env(int rank) {
  g_pf_rank = rank;
  const char* e = std::getenv("DSGB10_PF_TUNE");
  if (!e || !*e) return;
  if (*e == '@') {
    g_pf_file = e + 1;
    if (g_pf_file.rfind("~/", 0) == 0 && std::getenv("HOME")) g_pf_file = std::string(std::getenv("HOME")) + g_pf_file.substr(1);
    hc_boundary_split(344, 0), hc_boundary_split(0, 0);  // the split kernel's scratch, once, before the session store is sized
    prefill_tune_poll();
  } else {
    pf_apply(e);
  }
  g_two_fixed = true;
}

void prefill_tune_poll() {
  if (g_pf_file.empty()) return;
  struct stat sb;
  long stamp = -1;
  if (stat(g_pf_file.c_str(), &sb) == 0) stamp = (long)sb.st_mtim.tv_sec * 1000000L + sb.st_mtim.tv_nsec / 1000 + sb.st_size;
  if (stamp == g_pf_stamp) return;
  g_pf_stamp = stamp;
  std::string text;
  if (stamp >= 0)
    if (FILE* f = std::fopen(g_pf_file.c_str(), "r")) {
      char buf[256];
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      text.assign(buf, n);
      const size_t nl = text.find('\n');
      if (nl != std::string::npos) text.resize(nl);
    }
  pf_apply(text);
}

bool down_ws_shape(int v, int* C, int* KU, int* S) {
  if (v < 1 || v >= kDownWsN) return false;
  *C = kDownWsShapes[v].C, *KU = kDownWsShapes[v].KU, *S = kDownWsShapes[v].S;
  return true;
}

bool up_ws_shape(int v, int* C, int* KU, int* S) {
  if (v == kUpPipe) return *C = kPipeCalc, *KU = 1, *S = kPipeStages, true;
  if (v < 1 || v >= kUpWsN) return false;
  *C = kUpWsShapes[v].C, *KU = kUpWsShapes[v].KU, *S = kUpWsShapes[v].S;
  return true;
}

size_t moe_prefill_workspace_bytes(int M, int E, bool bands) { return carve(nullptr, M, E, bands).bytes; }

void moe_prefill_shared(void* ws, int M, int E, const uint8_t** hq, const uint8_t** hs) {
  const MoePWs b = carve(ws, M, E);
  *hq = b.shq;
  *hs = b.shs;
}

const __nv_bfloat16* moe_prefill_shared_out(void* ws, int M, int E) { return carve(ws, M, E).shout; }

// Adapted from tu95/tu95-dgx-ds4.1 (MIT): the shared expert on a range of rows, to run while the FFN's all-gather travels.
void moe_shared_rows(const uint8_t* xq, const uint8_t* xs, int row0, int nrows, int M, int E, const MoeWeights& w, void* ws,
                     cudaStream_t st, bool first) {
  if (nrows <= 0) return;
  if (row0 < 0 || row0 + nrows > M) die("moe_shared_rows: rows %d +%d of %d", row0, nrows, M);
  const MoePWs b = carve(ws, M, E);
  gemm_fp8_swiglu_p(xq + (size_t)row0 * kDimP, xs + (size_t)row0 * kKB1P, nrows, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP,
                    kDimP, b.shq + (size_t)row0 * kInterP, b.shs + (size_t)row0 * kKB2P, st);
  if (first) return;
  const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout + (size_t)row0 * kDimP, kDimP};
  gemm_fp8_p(b.shq + (size_t)row0 * kInterP, b.shs + (size_t)row0 * kKB2P, nrows, &sh2, 1, kInterP, st);
}

bool moe_prefill_fuses(int M) {
  const size_t P = (size_t)M * kTopK;
  return g_tune.down == 0 ? P * (256 + kInterP) <= (12u << 20) : g_tune.down == 2;
}

void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 4)
    die("moe_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  CombRsArgs a{b.dout, b.shout, b.pos_srt, M, rq, col0, cols, out, ld_out};
  k_moe_combine_rs<<<comm::launch_blocks(blocks, st), 256, 0, st>>>(ch, a, (comm::piece_cap(ch) / 4) & ~63u);  // at most the SMs outside the encoder's (comm/grid_blocks.h)
  CUDA_CHECK(cudaGetLastError());
}

namespace {
int tile_order(int M) { return g_tune.tord >= 0 ? g_tune.tord : g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder; }
}  // namespace

bool moe_band_fits(const comm::DevChannel& ch, int QA, int QB) {
  const int Q = std::max(QA, QB);
  return QA % 8 == 0 && QB % 8 == 0 && (size_t)4 * (Q / band_groups(Q)) * kBandCols * 4 <= ch.cap;
}
bool moe_band_pair(const comm::DevChannel& ch, int QA, int QB) {
  return QA > 0 && QB > 0 && QA % 8 == 0 && QB % 8 == 0 && QA + QB <= kBandGroup && (size_t)4 * (QA + QB) * kBandCols * 4 <= ch.cap;
}

void moe_band_up(const uint8_t* xq, const uint8_t* xs, int MA, int MB, int QA, int QB, const int* idx, const float* wts, int E, const MoeWeights& w, void* ws, cudaStream_t st,
                 bool pair) {
  const int M = MA + MB, P = M * kTopK, maxt = E + P / kTileRows + 1;
  if (MA < 1 || MB < 0 || E < kTopK || E > 1024 || 4 * QA < MA || 4 * QB < MB) die("moe_band_up: %d + %d rows, E=%d", MA, MB, E);
  const MoePWs b = carve(ws, M, E, true);
  const BandShape sh{MA, QA, std::max(QB, 2)};
  int4* const tiles = reinterpret_cast<int4*>(b.band + 1);
  launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.done, 0, tile_order(M));
  launch_pdl(k_moe_band_count, dim3(1), dim3(1024), 0, st, true, idx, P, E, (const int*)b.off, sh, b.band, tiles, band_tiles_max(M, E));
  if (pair) launch_pdl(k_moe_band_whole, dim3(1), dim3(1024), 0, st, true, P, E, (const int*)b.off, b.band, tiles + band_tiles_max(M, E));
  launch_pdl(k_moe_band_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, sh, b.band, b.perm_tok, b.perm_w, b.pos_of);
  launch_pdl(k_moe_sortpos, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt, b.slot);
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, 0,
                   kColBlocks, l2, 0, g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch, b.room};
  launch_up_ws(a, g_tune.upk > 0 ? g_tune.upk : M >= kUpPipeRows ? kUpPipe : kUpKernel, maxt, l2 != 0, w.c1.code && w.c3.code, st);
}

void BandRun::make(cudaStream_t st) {
  const alloc_seal::Scoped seal(alloc_seal::kRegion);
  for (auto& e : st_ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  for (auto& e : cs_ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  CUDA_CHECK(cudaMalloc(&turn, (size_t)4 * 8192 * 2 * 4));
  CUDA_CHECK(cudaMemsetAsync(turn, 0, (size_t)4 * 8192 * 2 * 4, st));
  made = true;
}
void BandRun::begin(const comm::DevChannel& ch, void* ws, int M, int E, cudaStream_t st, cudaStream_t cs) {
  if (!made) make(st);
  nth = 0;
  k_band_mark<<<1, 1, 0, cs>>>(ch, &carve(ws, M, E, true).band->mark[0]);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(cs_ev[0], cs));  // the first band waits for it, not the experts' first half: other gathers may still run before the mark
}

void moe_band_down(const comm::DevChannel& ch, BandRun& run, int which, int MA, int MB, int QA, int QB, int E, const MoeWeights& w, void* ws, __nv_bfloat16* out, size_t ld_out,
                   cudaStream_t st, cudaStream_t cs, int blocks, __nv_bfloat16* out2) {
  const bool pair = which == kBandPair, last = which == kBandLast || which == kBandLast + 1;
  if (last) which -= kBandLast;
  if (pair && (!out2 || !moe_band_pair(ch, QA, QB))) die("moe_band_down: %d + %d rows a rank in one band", QA, QB);
  const int M = MA + MB, Q = pair ? QA + QB : which ? QB : QA, groups = band_groups(Q), hq = Q / groups, l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const MoePWs b = carve(ws, M, E, true);
  const bool code = w.c2.code != nullptr && pf_down_cs();
  using K = void (*)(const MoePArgs, const BandArgs);
  static const K ks[4] = {k_moe_down_band<false>, k_moe_down_band<true>, k_moe_down_band<false, true>, k_moe_down_band<true, true>};
  static const bool once = [] {
    for (K k : ks) {
      set_smem(k, sizeof(BandSmem));
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
    CUDA_CHECK(cudaFuncSetAttribute(k_band_rs<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(k_band_rs<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(k_band_arrive, cudaFuncAttributePreferredSharedMemoryCarveout, 100));  // it waits: its SM must not lose the shared memory the bands need
    CUDA_CHECK(cudaFuncSetAttribute(k_band_bell, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    // the running totals' lines belong to them alone, as ds41-fast's StreamL2PolicyGuard keeps them; from 17 MiB on the weights' own reuse goes
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)kBandPinMiB << 20));
    return true;
  }();
  (void)once;
  const MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr,
                   b.done, 0, kColBlocks, l2, 0, 0};
  float* const room = reinterpret_cast<float*>(b.dout);  // the outputs' room, not used here
  cudaStreamAttrValue win{};
  size_t most = 0;
  const size_t bytes = (size_t)4 * hq * kBandCols * 4;
  CUDA_CHECK(cudaDeviceGetLimit(&most, cudaLimitPersistingL2CacheSize));
  win.accessPolicyWindow.base_ptr = room, win.accessPolicyWindow.num_bytes = bytes;
  win.accessPolicyWindow.hitRatio = most >= bytes ? 1.f : (float)most / (float)bytes;
  win.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting, win.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &win));
  blocks = comm::launch_blocks(blocks, cs);
  for (int half = 0; half < groups; ++half)
    for (int band = last ? kBands - 1 : 0; band < (pair ? kBands - 1 : kBands); ++band, ++run.nth) {
      const int n = run.nth, c = pair ? 1 : which * 2 + half;
      BandArgs q{reinterpret_cast<const int4*>(b.band + 1) + (size_t)c * band_tiles_max(M, E), &b.band->ntiles[c], &b.band->ctr[c * kBands + band], b.slot, run.turn, room,
                 &b.band->mark[0], {}, n, band, which && !pair ? MA : 0, Q, half, pair ? M : which ? MB : MA, b.shq, b.shs, MA, QA};
      for (int i = 0; i < comm::kSlots; ++i) q.sb[i] = ch.src[i][ch.rank];
      if (n == 0) CUDA_CHECK(cudaStreamWaitEvent(st, run.cs_ev[0], 0));
      // its buffer set is free: n - 2 has arrived, so n - 3 is through everywhere, and here its sums are done
      if (n >= 2) CUDA_CHECK(cudaStreamWaitEvent(st, run.cs_ev[(n - 2) % 4], 0));
      ks[2 * pair + code]<<<n == 0 ? 48 : 46, kBandThreads, sizeof(BandSmem), st>>>(a, q);  // two SMs for the receiving side
      CUDA_CHECK(cudaGetLastError());
      // the transfer goes out from here, and the band after next starts once it has arrived, not once it is added up
      if (n >= 1) CUDA_CHECK(cudaStreamWaitEvent(st, run.cs_ev[(n - 1) % 4], 0));
      k_band_bell<<<1, 1, 0, st>>>(ch, &b.band->mark[0], n, (uint32_t)((size_t)4 * hq * kBandCols * 4));
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(run.st_ev[n % 4], st));
      CUDA_CHECK(cudaStreamWaitEvent(cs, run.st_ev[n % 4], 0));
      k_band_arrive<<<1, 32, 0, cs>>>(ch);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(run.cs_ev[n % 4], cs));
      if (pair) k_band_rs<true><<<blocks, 256, 0, cs>>>(ch, hq, kBandCols, out + band * kBandCols, ld_out, out2 + band * kBandCols, QA);
      else k_band_rs<false><<<blocks, 256, 0, cs>>>(ch, hq, kBandCols, out + (size_t)half * hq * ld_out + band * kBandCols, ld_out, nullptr, 0);
      CUDA_CHECK(cudaGetLastError());
    }
  win.accessPolicyWindow.num_bytes = 0;
  CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &win));
}

void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  if (M < 1 || E < kTopK || E > 1024) die("moe_prefill: M=%d E=%d", M, E);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  // L2 priorities (MoePArgs::l2): 7 = weights evict_first unless the expert has several tiles, the
  // combine's single-use traffic evict_first, re-read activations evict_last. At M = 8192 that is
  // 19.2 ms against 21.5 without hints (weights of multi-tile experts stay for their next tile).
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > kDimP) die("moe_prefill: columns %d +%d", cfg.col0, cfg.cols);
  const int cb0 = cfg.col0 / 128, ncb = cfg.cols ? cfg.cols / 128 : kColBlocks - cb0;
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, cb0, ncb, l2, 0,
             g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch, b.room};
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  // Fused combine while one column block of all picks' outputs plus the h rows it re-reads per column
  // block (P x (256 + 576) B) fit L2 comfortably: up to M ~ 2.5k (saves ~0.7 ms at M = 2048); beyond,
  // the re-read h rows thrash L2 and a separate combine over outputs in DRAM is faster.
  const bool fused = moe_prefill_fuses(M);
  // The shared expert (compute-bound) can run on a side stream while the routed experts stream
  // their weights; the combine joins both.
  static thread_local cudaEvent_t ev[2] = {nullptr, nullptr};
  const bool fork = cfg.side && (cfg.phases & 2);
  if (fork && !ev[0])
    for (auto& e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(cfg.side, ev[0], 0));
  }
  if (cfg.phases & 2) {
    const cudaStream_t s2 = fork ? cfg.side : st;
    gemm_fp8_swiglu_p(xq, xs, M, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, s2);
    const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout, kDimP};
    gemm_fp8_p(b.shq, b.shs, M, &sh2, 1, kInterP, s2);
    if (fork) CUDA_CHECK(cudaEventRecord(ev[1], cfg.side));
  }
  if (cfg.phases & 1) {
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, g_tune.tord >= 0 ? g_tune.tord : g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder);
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
    if (!fused)
      launch_pdl(k_moe_sortpos, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt, b.slot);
  }
  const bool h = l2 != 0;
  // the routed scales from their code when the weights carry it (k_moe_down_g, a tuning, reads them raw unless
  // DSGB10_PF_DOWN_CS=1)
  const bool cs13 = w.c1.code && w.c3.code, cs2 = w.c2.code != nullptr;
  const int upk = g_tune.upk >= 0 ? g_tune.upk : M >= kUpPipeRows ? kUpPipe : kUpKernel;
  if ((cfg.phases & 5) == 5 && upk > 0 && upk < kUpPipe) a.early = kEarlyUp;  // only the scatter and the positions since the bucket
  if ((cfg.phases & 12) == 12 && upk > 0 && upk < kUpPipe) a.early |= kEarlyDown;
  if ((cfg.phases & 4) && upk > 0) {
    launch_up_ws(a, upk, maxt, h, cs13, st);
  } else if (cfg.phases & 4) {
    launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true> : k_moe_up_p<4, false, true>)
                    : (h ? k_moe_up_p<4, true> : k_moe_up_p<4, false>),
               dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
  }
  if (fork) CUDA_CHECK(cudaStreamWaitEvent(st, ev[1], 0));
  if (cfg.phases & 8) {  // with the combine fused, after the shared expert (above)
    const int G = g_tune.dgrp >= 0 ? g_tune.dgrp : fused ? kDownGroupF : g_tune.down_m > 0 && M >= g_tune.down_m ? 10 : kDownGroup;
    const int dwk = g_tune.dwk >= 0 ? g_tune.dwk : M >= down_ws_rows() ? kDownKernel : 0;
    if (G > 0)
      launch_down_g(a, G, maxt, fused, h, st, cs2 && pf_down_cs());
    else if (!fused && dwk > 0)
      launch_down_ws(a, dwk, maxt, h, cs2, st);
    else if (fused)
      launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true> : k_moe_down_p<true, false, true>)
                     : (h ? k_moe_down_p<true, true> : k_moe_down_p<true, false>),
                 dim3(maxt, ncb), dim3(128), 0, st, true, a);
    else
      launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true> : k_moe_down_p<false, false, true>)
                     : (h ? k_moe_down_p<false, true> : k_moe_down_p<false, false>),
                 dim3(ncb, maxt), dim3(128), 0, st, true, a);
  }
  if (!fused && (cfg.phases & 16))
    launch_pdl(h ? k_moe_combine<true> : k_moe_combine<false>, dim3(M), dim3(128), 0, st, true, a);
}

}  // namespace dsk
