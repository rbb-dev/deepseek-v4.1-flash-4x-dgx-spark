// Packed 8-bit weights: fp8z.h has the format.
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/fp8z.h"

namespace dsk {
namespace {

__device__ __forceinline__ int lane_off(int t) { return 16 * (t & 1) + 8 * (t >> 1); }

// ---- packing
__device__ __forceinline__ int rank_of(uint32_t lut, uint32_t e) {
  for (int r = 0; r < 7; ++r)
    if (((lut >> (4 * r)) & 15) == e) return r;
  return 7;
}
struct Lane {  // a lane's 32 weights
  uint32_t sm[4], p0, p1, b1, b2, esc[4];
  int n1, n2, ne;
};
__device__ Lane lane_pack(const uint8_t* W, int K, int row, int block, int lane, uint32_t lut) {
  Lane a{};
  const int g = lane >> 2, off = lane_off(lane & 3);
  for (int j = 0; j < 4; ++j)
    for (int k = 0; k < 8; ++k) {
      const int c = block * kZCols + 32 * j + off + k;
      const uint32_t v = W[(size_t)row * 8 * K + (size_t)(c / 64) * 512 + g * 64 + c % 64];
      a.sm[j] |= ((v >> 7) << 3 | (v & 7)) << (4 * (2 * (k & 3) + (k >> 2)));
      const uint32_t e = (v >> 3) & 15, bit = 1u << (8 * j + k);
      const int r = rank_of(lut, e);
      if (r == 1 || r >= 4) a.p0 |= bit;
      if (r >= 2) {
        a.p1 |= bit;
        if (r == 3 || r >= 6) a.b1 |= 1u << a.n1;
        ++a.n1;
      }
      if (r >= 4) {
        if (r == 5 || r == 7) a.b2 |= 1u << a.n2;
        ++a.n2;
      }
      if (r == 7) a.esc[a.ne >> 3] |= e << (4 * (a.ne & 7)), ++a.ne;
    }
  return a;
}
// n's sum over the lanes before this one; total: over all
__device__ int before(int n, int lane, int& total) {
  int s = n;
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, s, o);
    if (lane >= o) s += u;
  }
  total = __shfl_sync(0xffffffffu, s, 31);
  return s - n;
}

__global__ void k_fp8z_hist(const uint8_t* __restrict__ W, size_t n, unsigned* __restrict__ hist) {
  __shared__ unsigned h[16];
  const int t = threadIdx.x;
  if (t < 16) h[t] = 0;
  __syncthreads();
  for (size_t i = (size_t)blockIdx.x * blockDim.x + t; i * 4 < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(W)[i];
    for (int b = 0; b < 4; ++b) atomicAdd(h + ((v >> (8 * b + 3)) & 15), 1u);
  }
  __syncthreads();
  if (t < 16) atomicAdd(hist + t, h[t]);
}
__global__ void k_fp8z_count(const uint8_t* __restrict__ W, int blocks, int K, uint32_t lut, uint8_t* __restrict__ words) {
  const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, B = K / kZCols;
  if (i >= blocks) return;
  const Lane a = lane_pack(W, K, i / B, i % B, lane, lut);
  int t1, t2, te;
  before(a.n1, lane, t1), before(a.n2, lane, t2), before(a.ne, lane, te);
  if (lane == 0) words[i] = (uint8_t)((((t1 + t2 + 3) & ~3) + 4 * te + 31) >> 5);
}
__device__ void put_bits(uint32_t* w, int at, uint32_t v, int n) {
  if (n <= 0) return;
  if (n < 32) v &= (1u << n) - 1;
  atomicOr(w + (at >> 5), v << (at & 31));
  if ((at & 31) + n > 32) atomicOr(w + (at >> 5) + 1, v >> (32 - (at & 31)));
}
__global__ void k_fp8z_write(const uint8_t* __restrict__ W, int blocks, int K, uint32_t lut, const uint32_t* __restrict__ table, uint8_t* __restrict__ data) {
  __shared__ uint32_t buf[4][200];
  const int warp = threadIdx.x >> 5, i = blockIdx.x * (blockDim.x >> 5) + warp, lane = threadIdx.x & 31, B = K / kZCols;
  if (i >= blocks) return;
  const int row = i / B, block = i % B;
  const Lane a = lane_pack(W, K, row, block, lane, lut);
  const uint32_t* tb = table + (size_t)row * 8;
  const uint8_t* len = reinterpret_cast<const uint8_t*>(tb + 1);
  uint32_t* fix = reinterpret_cast<uint32_t*>(data + (size_t)i * kZFixed);
  for (int j = 0; j < 4; ++j) fix[4 * lane + j] = a.sm[j];
  fix[128 + 2 * lane] = a.p0, fix[129 + 2 * lane] = a.p1;
  int at = 0;
  for (int b = 0; b < block; ++b) at += len[b];
  uint32_t* out = reinterpret_cast<uint32_t*>(data + (size_t)blocks * kZFixed) + tb[0] + at;
  uint32_t* w = buf[warp];
  for (int k = lane; k < 200; k += 32) w[k] = 0;
  __syncwarp();
  int t1, t2, te;
  const int o1 = before(a.n1, lane, t1), o2 = before(a.n2, lane, t2), oe = before(a.ne, lane, te);
  put_bits(w, o1, a.b1, a.n1);
  put_bits(w, t1 + o2, a.b2, a.n2);
  const int e0 = (t1 + t2 + 3) & ~3;
  for (int q = 0; q < 4; ++q) put_bits(w, e0 + 4 * (oe + 8 * q), a.esc[q], min(32, 4 * (a.ne - 8 * q)));
  __syncwarp();
  for (int k = lane; k < len[block]; k += 32) out[k] = w[k];
}

// ---- unpacking
// x's low bits, one after the other, to the set bits of m (Hacker's Delight, expand)
__device__ __forceinline__ uint32_t deposit(uint32_t x, uint32_t m) {
  const uint32_t m0 = m;
  uint32_t mk = ~m << 1, mv[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    uint32_t mp = mk ^ (mk << 1);
    mp ^= mp << 2, mp ^= mp << 4, mp ^= mp << 8, mp ^= mp << 16;
    mv[i] = mp & m;
    m = (m ^ mv[i]) | (mv[i] >> (1 << i));
    mk &= ~mp;
  }
#pragma unroll
  for (int i = 4; i >= 0; --i) x = (x & ~mv[i]) | ((x << (1 << i)) & mv[i]);
  return x & m0;
}
// Bits 0..7 of m to the lowest bits of the eight nibbles
__device__ __forceinline__ uint32_t to_nibbles(uint32_t m) {
  m = (m | m << 12) & 0x000F000Fu;
  m = (m | m << 6) & 0x03030303u;
  return (m | m << 3) & 0x11111111u;
}
struct Luts {  // the exponents in place (bits 6:3 of a byte), ranks 0..3 and 4..6
  uint32_t lo, hi;
};
__device__ __forceinline__ Luts luts(uint32_t l) {
  Luts r{0, 0};
#pragma unroll
  for (int i = 0; i < 4; ++i) r.lo |= ((l >> (4 * i)) & 15) << (8 * i + 3);
#pragma unroll
  for (int i = 0; i < 3; ++i) r.hi |= ((l >> (16 + 4 * i)) & 15) << (8 * i + 3);
  return r;
}
// A block's bytes for this lane: w[2 j] the weights (j, 0..3), w[2 j + 1] (j, 4..7). word(i): word i of the variable part, every lane its own i
template <class Word>
__device__ __forceinline__ void block_unpack(const uint4& sm, uint32_t p0, uint32_t p1, const Luts& lut, int lane, Word word, uint32_t (&w)[8]) {
  const uint32_t m2 = p0 & p1;
  uint32_t s = (uint32_t)__popc(p1) | (uint32_t)__popc(m2) << 16;
  const uint32_t own = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t u = __shfl_up_sync(0xffffffffu, s, o);
    if (lane >= o) s += u;
  }
  const uint32_t all = __shfl_sync(0xffffffffu, s, 31);
  s -= own;
  const int t1 = all & 0xFFFF, o1 = s & 0xFFFF, o2 = t1 + (s >> 16);
  auto bits = [&](int at) {
    const uint32_t a = word(at >> 5), b = word((at >> 5) + 1);
    return __funnelshift_r(a, b, at);
  };
  const uint32_t b1 = deposit(bits(o1), p1), b2 = deposit(bits(o2), m2);
  uint32_t esc = m2 & b1 & b2;
  // the rank's bits: (p1, p0) 00 -> 0, 01 -> 1, 10 -> 2 + b1, 11 -> 4 + 2 b1 + b2
  const uint32_t i0 = (m2 & b2) | (~m2 & ((p1 & b1) | (~p1 & p0))), i1 = (m2 & b1) | (~m2 & p1);
  const uint32_t v[4] = {sm.x, sm.y, sm.z, sm.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t sel = to_nibbles((i0 >> (8 * j)) & 255) | to_nibbles((i1 >> (8 * j)) & 255) << 1 | to_nibbles((m2 >> (8 * j)) & 255) << 2;
    w[2 * j] = __byte_perm(lut.lo, lut.hi, sel & 0xFFFF) | (v[j] & 0x07070707u) | ((v[j] << 4) & 0x80808080u);
    w[2 * j + 1] = __byte_perm(lut.lo, lut.hi, sel >> 16) | ((v[j] >> 4) & 0x07070707u) | (v[j] & 0x80808080u);
  }
  if (__any_sync(0xffffffffu, esc)) {  // rank 7 took byte 7 of the table, which is 0
    int n = __popc(esc), e = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, e, o);
      if (lane >= o) e += u;
    }
    int at = (((all & 0xFFFF) + (all >> 16) + 3) & ~3u) + 4 * (e - n);
    do {
      uint32_t x = bits(at);  // eight of this lane's at once
      at += 32;
      for (int q = 0; q < 8 && esc; ++q, x >>= 4) {
        const int k = __ffs((int)esc) - 1;
        const uint32_t e4 = (x & 15) << (8 * (k & 3) + 3), lo = k & 4 ? 0u : e4, hi = k & 4 ? e4 : 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // selects, not an index: the words stay in registers
          const uint32_t m = (k >> 3) == j ? 0xffffffffu : 0u;
          w[2 * j] |= lo & m, w[2 * j + 1] |= hi & m;
        }
        esc &= esc - 1;
      }
    } while (__any_sync(0xffffffffu, esc));
  }
}
__device__ __forceinline__ uint4 ldz128(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldz64(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
struct Raw {  // a block as it is stored, a lane's part; lane i has word i of the variable part
  uint4 sm;
  uint2 p;
  uint32_t tail;
  int n;  // the variable part's words
};
// Word i of the variable part, i of each lane its own: lane k has word k; the few past 32 are read again
__device__ __forceinline__ uint32_t tail_word(uint32_t mine, const uint32_t* tl, int i) {
  const uint32_t v = __shfl_sync(0xffffffffu, mine, i & 31);
  return i < 32 ? v : __ldg(tl + i);
}
// A row tile's reader. issue: the loads of the next block
struct Reader {
  const uint8_t *fix, *len;  // the row tile's fixed parts; its blocks' lengths
  const uint32_t* tail;
  int blocks, lane, nb, nw;
  __device__ __forceinline__ void open(const Fp8z& z, int row, int K, int lane_) {
    const uint32_t* tb = z.table + (size_t)row * 8;
    lane = lane_, blocks = K / kZCols, len = reinterpret_cast<const uint8_t*>(tb + 1);
    fix = z.data + (size_t)row * blocks * kZFixed, tail = reinterpret_cast<const uint32_t*>(z.data + z.tail) + __ldg(tb);
    nb = nw = 0;
  }
  __device__ __forceinline__ void issue(Raw& r) {
    if (nb >= blocks) return;
    const uint8_t* f = fix + (size_t)nb * kZFixed;
    r.sm = ldz128(f + 16 * lane), r.p = ldz64(f + 512 + 8 * lane);
    r.tail = ldg_stream32(tail + nw + lane);
    r.n = __ldg(len + nb);
    nw += r.n, ++nb;
  }
};

// gemv_fp8_rs's walk (gemv_fp8.cu) for one group of 16 rows: one warp a row tile, all slices of its sum in order
struct ZSegs {
  Fp8zSeg s[kMaxSegs];
  int row0[kMaxSegs + 1];
  int n;
};
template <int U>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8z_rs(const uint8_t* __restrict__ at, const uint8_t* __restrict__ sc, int M, const __grid_constant__ ZSegs segs,
                                                          int K, int wk) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * (blockDim.x >> 5) + warp;
  const bool live = tile < segs.row0[segs.n] / 8;
  int si = 0;
  while (si + 1 < segs.n && 8 * tile >= segs.row0[si + 1]) ++si;
  Raw q[U];
  Reader rd;
  int used = 0;  // the variable words before the block unpacked next
  const Luts lut = luts(segs.s[si].z.lut);
  const int P = K / 64, pend = live ? P / 2 : 0;
  const uint8_t* srow = segs.s[si].S + (size_t)((live ? 8 * tile - segs.row0[si] : 0) / 32) * (K / 32);
  if (live) {
    rd.open(segs.s[si].z, tile - segs.row0[si] / 8, K, lane);
#pragma unroll
    for (int i = 0; i < U; ++i) rd.issue(q[i]);
  }
  pdl_launch_dependents();
  pdl_wait();
  // the activation tile is the kernel before's output: never loaded with .nc (gemv_fp8.cu)
  const uint8_t* atp = at + (size_t)lane * 16;
  const uint8_t* stp = sc + (size_t)((lane & 1) ? g + 8 : g) * 8;
  float c[4] = {0.f, 0.f, 0.f, 0.f}, v[4] = {0.f, 0.f, 0.f, 0.f};
  int acc = P;  // gemv_fp8_rs's slice ends
#pragma unroll 1
  for (int b0 = 0; b0 < pend; b0 += U)
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u;
      if (b >= pend) break;
      uint4 a[4];
      uint32_t sa[2];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const size_t step = 2 * b + s;
        a[2 * s] = __ldca(reinterpret_cast<const uint4*>(atp + step * 1024)), a[2 * s + 1] = __ldca(reinterpret_cast<const uint4*>(atp + step * 1024 + 512));
        sa[s] = __ldca(reinterpret_cast<const uint16_t*>(stp + step * 128));
      }
      const uint32_t sw = __ldg(reinterpret_cast<const uint16_t*>(srow + 4 * b)) | (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + 4 * b + 2)) << 16;
      uint32_t w[8];
      const Raw& r = q[u];
      const uint32_t* tl = rd.tail + used;
      block_unpack(r.sm, r.p.x, r.p.y, lut, lane, [&](int i) { return tail_word(r.tail, tl, i); }, w);
      used += r.n;
      rd.issue(q[u]);  // each block in flight has registers of its own: a move of one that is still loading would wait for it
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const uint32_t f0 = sa[s] & 255, f1 = sa[s] >> 8;
        mma_e4m3_e4m3(c, a[2 * s].x, a[2 * s].y, a[2 * s].z, a[2 * s].w, w[4 * s], w[4 * s + 1], f0, (sw >> (16 * s)) & 255);
        mma_e4m3_e4m3(c, a[2 * s + 1].x, a[2 * s + 1].y, a[2 * s + 1].z, a[2 * s + 1].w, w[4 * s + 2], w[4 * s + 3], f1, (sw >> (16 * s + 8)) & 255);
        if ((2 * b + s + 2) * wk > acc) {  // the end of a slice
#pragma unroll
          for (int k = 0; k < 4; ++k) v[k] += c[k], c[k] = 0.f;
          acc += P;
        }
      }
    }
  if (!live) return;
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
  const int N = segs.s[si].N, n = 8 * tile - segs.row0[si];
  if (g < M) y[(size_t)g * N + n + 2 * t] = __float2bfloat16_rn(v[0]), y[(size_t)g * N + n + 2 * t + 1] = __float2bfloat16_rn(v[1]);
  if (g + 8 < M) y[(size_t)(g + 8) * N + n + 2 * t] = __float2bfloat16_rn(v[2]), y[(size_t)(g + 8) * N + n + 2 * t + 1] = __float2bfloat16_rn(v[3]);
}

// The same product with every block of 128 columns in a warp of its own (after Aldrise's fp8h_p2144_gemv_kernel): the unpacking, a long chain of instructions
// that wait for each other, runs side by side. The sums keep gemv_fp8_rs's slices: a slice that goes on from the block before takes that block's part after the first
// barrier, and par_ok() lets only slices in whose way no whole block lies, so one hand-over is enough.
__device__ __forceinline__ uint32_t byte_sum(uint32_t x, int n) {  // of the first n bytes
  if (n < 4) x &= n > 0 ? (1u << (8 * n)) - 1 : 0u;
  x = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  return (x + (x >> 16)) & 0xFFFFu;
}
__host__ __device__ inline bool slice_starts(int unit, int P, int wk) {  // units of 64 columns; the walk's rule: unit u ends slice s when (u + 2) wk > (s + 1) P
  if (unit == 0) return true;
  int acc = P;
  for (int u = 0; u < unit; ++u)
    if ((u + 2) * wk > acc) {
      if (u + 1 == unit) return true;
      acc += P;
    }
  return false;
}
bool par_ok(int K, int wk) {
  const int P = K / 64;
  for (int b = 0; b < P / 2; ++b) {
    if (slice_starts(2 * b, P, wk) || slice_starts(2 * b + 1, P, wk)) continue;
    if (2 * b + 2 < P && !slice_starts(2 * b + 2, P, wk)) return false;  // a whole block inside a slice that goes on
  }
  return true;
}
// xq, xs: the rows as they are (M x K, M x K / 32), no tile kernel before this one. HI: more than 8 rows. CARRY: slices cross the blocks' borders
template <int SK, int MINB, bool HI, bool CARRY>
__global__ void __launch_bounds__(SK * 32, MINB) k_gemv_fp8z_par(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                                                                 const __grid_constant__ ZSegs segs, int K, uint32_t starts) {  // starts: bit u: unit u starts a slice
  __shared__ float4 part[CARRY ? 3 : 1][SK][32];  // [0]: the sum of the units since the last slice began in this block; [1]: the slice that ends after its first unit; [2]: one that goes through it
  const int b = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, tile = blockIdx.x;
  if (tile >= segs.row0[segs.n] / 8) return;
  int si = 0;
  while (si + 1 < segs.n && 8 * tile >= segs.row0[si + 1]) ++si;
  const Fp8z& z = segs.s[si].z;
  const int row = tile - segs.row0[si] / 8;
  const uint32_t* tb = z.table + (size_t)row * 8;
  Raw r;
  const uint8_t* fix = z.data + (size_t)(row * SK + b) * kZFixed;
  r.sm = ldz128(fix + 16 * lane), r.p = ldz64(fix + 512 + 8 * lane);
  const uint4 t0 = __ldg(reinterpret_cast<const uint4*>(tb)), t1 = SK > 12 ? __ldg(reinterpret_cast<const uint4*>(tb + 4)) : make_uint4(0, 0, 0, 0);
  const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(segs.s[si].S + (size_t)(row / 4) * (K / 32) + 4 * b));
  uint32_t used = byte_sum(t0.y, b) + byte_sum(t0.z, b - 4) + byte_sum(t0.w, b - 8);
  if constexpr (SK > 12) used += byte_sum(t1.x, b - 12) + byte_sum(t1.y, b - 16) + byte_sum(t1.z, b - 20) + byte_sum(t1.w, b - 24);
  const uint32_t lw = b < 4 ? t0.y : b < 8 ? t0.z : b < 12 ? t0.w : b < 16 ? t1.x : b < 20 ? t1.y : b < 24 ? t1.z : t1.w;
  const int n = (lw >> (8 * (b & 3))) & 255;
  const uint32_t* tl = reinterpret_cast<const uint32_t*>(z.data + z.tail) + t0.x + used;
  r.tail = lane <= n ? ldg_stream32(tl + lane) : 0u;  // word n: bits() asks for one more than there is
  pdl_launch_dependents();
  uint32_t w[8];
  block_unpack(r.sm, r.p.x, r.p.y, luts(z.lut), lane, [&](int i) { return tail_word(r.tail, tl, i); }, w);
  pdl_wait();
  // k_atile_fp8's words, read where they are: rows g and g + 8, 8 bytes a thread of each 32. The kernel before's output: never .nc
  uint4 a[4];
  uint32_t sa;
  {
    const uint8_t* x = xq + (size_t)b * kZCols + lane_off(t);
    const bool u = g < M, h = HI && g + 8 < M;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint2 p = u ? __ldca(reinterpret_cast<const uint2*>(x + (size_t)g * K + 32 * j)) : make_uint2(0, 0);
      const uint2 q = h ? __ldca(reinterpret_cast<const uint2*>(x + (size_t)(g + 8) * K + 32 * j)) : make_uint2(0, 0);
      a[j] = make_uint4(p.x, q.x, p.y, q.y);
    }
    const int ar = (lane & 1) ? g + 8 : g;
    sa = ar < M ? __ldca(reinterpret_cast<const uint32_t*>(xs + (size_t)ar * (K / 32) + 4 * b)) : 0x7F7F7F7Fu;
  }
  float c[4];
  auto zero = [&] { c[0] = c[1] = c[2] = c[3] = 0.f; };
  auto unit = [&](int s) {
    mma_e4m3_e4m3(c, a[2 * s].x, a[2 * s].y, a[2 * s].z, a[2 * s].w, w[4 * s], w[4 * s + 1], (sa >> (16 * s)) & 255, (sw >> (16 * s)) & 255);
    mma_e4m3_e4m3(c, a[2 * s + 1].x, a[2 * s + 1].y, a[2 * s + 1].z, a[2 * s + 1].w, w[4 * s + 2], w[4 * s + 3], (sa >> (16 * s + 8)) & 255, (sw >> (16 * s + 8)) & 255);
  };
  auto put = [&](int k) { part[k][b][lane] = make_float4(c[0], c[1], c[2], c[3]); };
  const bool s0 = !CARRY || ((starts >> (2 * b)) & 1), s1 = CARRY && ((starts >> (2 * b + 1)) & 1);
  zero();
  if (s0) {
    unit(0);
    if (s1) put(1), zero();
  }
  if (s0 || s1) unit(1), put(0);
  if constexpr (CARRY) {
    __syncthreads();
    if (!s0) {  // the slice goes on from the block before
      const float4 v = part[0][b - 1][lane];
      c[0] = v.x, c[1] = v.y, c[2] = v.z, c[3] = v.w;
      unit(0);
      if (s1) put(1);
      else unit(1), put(2);
    }
  }
  __syncthreads();
  if (b) return;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  auto take = [&](const float4& x) { v[0] += x.x, v[1] += x.y, v[2] += x.z, v[3] += x.w; };
#pragma unroll
  for (int k = 0; k < SK; ++k) {
    if constexpr (CARRY) {
      const uint32_t f = starts >> (2 * k);
      if (f & 2) take(part[1][k][lane]);
      if (k + 1 == SK || (f & 4)) take(part[f & 3 ? 0 : 2][k][lane]);
    } else {
      take(part[0][k][lane]);
    }
  }
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
  const int N = segs.s[si].N, m = 8 * row;
  if (g < M) *reinterpret_cast<__nv_bfloat162*>(y + (size_t)g * N + m + 2 * t) = __floats2bfloat162_rn(v[0], v[1]);
  if (HI && g + 8 < M) *reinterpret_cast<__nv_bfloat162*>(y + (size_t)(g + 8) * N + m + 2 * t) = __floats2bfloat162_rn(v[2], v[3]);
}

// Every byte again: into W, or compared with it (bad: the words that differ)
template <bool CHECK>
__global__ void k_fp8z_unpack(const __grid_constant__ Fp8z z, int rows, int K, uint8_t* __restrict__ W, unsigned long long* __restrict__ bad) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, g = lane >> 2, off = lane_off(lane & 3);
  if (row >= rows) return;
  Reader rd;
  rd.open(z, row, K, lane);
  const Luts lut = luts(z.lut);
  int used = 0, n = 0;
  for (int b = 0; b < K / kZCols; ++b) {
    Raw r;
    rd.issue(r);
    const uint32_t* tl = rd.tail + used;
    uint32_t w[8];
    block_unpack(r.sm, r.p.x, r.p.y, lut, lane, [&](int i) { return tail_word(r.tail, tl, i); }, w);
    used += r.n;
    for (int j = 0; j < 4; ++j) {
      const int c = b * kZCols + 32 * j + off;
      uint2* p = reinterpret_cast<uint2*>(W + (size_t)row * 8 * K + (size_t)(c / 64) * 512 + g * 64 + c % 64);
      if constexpr (CHECK) {
        const uint2 v = *p;
        n += (v.x != w[2 * j]) + (v.y != w[2 * j + 1]);
      } else {
        *p = make_uint2(w[2 * j], w[2 * j + 1]);
      }
    }
  }
  if (CHECK && n) atomicAdd(bad, (unsigned long long)n);
}
}  // namespace

Fp8zPlan fp8z_plan(const uint8_t* W, int N, int K, cudaStream_t st) {
  if (N < 8 || N % 8 || K < kZCols || K % kZCols || K / kZCols > kZMaxBlocks) die("fp8z: %d x %d", N, K);
  const int B = K / kZCols, blocks = N / 8 * B;
  unsigned* hist;
  uint8_t* words;
  CUDA_CHECK(cudaMalloc(&hist, 64));
  CUDA_CHECK(cudaMalloc(&words, blocks));
  CUDA_CHECK(cudaMemsetAsync(hist, 0, 64, st));
  k_fp8z_hist<<<256, 256, 0, st>>>(W, (size_t)N * K, hist);
  CUDA_CHECK(cudaGetLastError());
  unsigned h[16];
  CUDA_CHECK(cudaMemcpyAsync(h, hist, 64, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  Fp8zPlan p;
  p.N = N, p.K = K;
  int order[16];
  for (int i = 0; i < 16; ++i) order[i] = i;
  std::stable_sort(order, order + 16, [&](int a, int b) { return h[a] > h[b]; });
  for (int r = 0; r < 7; ++r) p.lut |= (uint32_t)order[r] << (4 * r);
  k_fp8z_count<<<(blocks + 3) / 4, 128, 0, st>>>(W, blocks, K, p.lut, words);
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint8_t> n(blocks);
  CUDA_CHECK(cudaMemcpyAsync(n.data(), words, blocks, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(hist));
  CUDA_CHECK(cudaFree(words));
  p.table.assign((size_t)N / 8 * 8, 0);
  size_t at = 0;
  for (int r = 0; r < N / 8; ++r) {
    uint32_t* tb = &p.table[(size_t)r * 8];
    tb[0] = (uint32_t)at;
    for (int b = 0; b < B; ++b) at += n[(size_t)r * B + b], reinterpret_cast<uint8_t*>(tb + 1)[b] = n[(size_t)r * B + b];
  }
  p.bytes = (size_t)blocks * kZFixed + 4 * at + kZGuard;
  return p;
}

Fp8z fp8z_write(const Fp8zPlan& p, const uint8_t* W, uint8_t* data, uint32_t* table, cudaStream_t st) {
  const int blocks = p.N / 8 * (p.K / kZCols);
  CUDA_CHECK(cudaMemcpyAsync(table, p.table.data(), p.table.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemsetAsync(data, 0, p.bytes, st));
  k_fp8z_write<<<(blocks + 3) / 4, 128, 0, st>>>(W, blocks, p.K, p.lut, table, data);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(st));
  return Fp8z{data, table, p.lut, (uint32_t)((size_t)blocks * kZFixed)};
}

void fp8z_unpack(const Fp8z& z, int N, int K, uint8_t* W, cudaStream_t st) {
  k_fp8z_unpack<false><<<(N / 8 + 7) / 8, 256, 0, st>>>(z, N / 8, K, W, nullptr);
  CUDA_CHECK(cudaGetLastError());
}
size_t fp8z_check(const Fp8z& z, const uint8_t* W, int N, int K, cudaStream_t st) {
  unsigned long long *bad, n = 0;
  CUDA_CHECK(cudaMalloc(&bad, 8));
  CUDA_CHECK(cudaMemsetAsync(bad, 0, 8, st));
  k_fp8z_unpack<true><<<(N / 8 + 7) / 8, 256, 0, st>>>(z, N / 8, K, const_cast<uint8_t*>(W), bad);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(&n, bad, 8, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(bad));
  return n;
}

// k_gemv_fp8z_par reads the weights' scales four bytes at a time
static bool words_apart(const Fp8zSeg* seg, int nseg) {
  for (int i = 0; i < nseg; ++i)
    if (reinterpret_cast<uintptr_t>(seg[i].S) % 4) return false;
  return true;
}

// the one-kernel form's case for a call (2 x blocks + carry), 0: none of the instances
static int par_case(int K, int wk) {
  uint32_t starts = 0;
  for (int u = 0; u < K / 64 && u < 32; ++u) starts |= (uint32_t)slice_starts(u, K / 64, wk) << u;
  bool carry = false;
  for (int b = 0; b < K / kZCols; ++b) carry |= ((starts >> (2 * b)) & 3) != 1;  // a border inside a block, or none at its start
  const int c = 2 * (K / kZCols) + carry;
  return c == 3 || c == 21 || c == 32 ? c : 0;
}

bool fp8z_one_kernel(int M, const Fp8zSeg* seg, int nseg, int K, GemvCfg cfg) {
  static const int form = getenv("DSK_FP8Z_FORM") ? atoi(getenv("DSK_FP8Z_FORM")) : 2;  // 1: the walk; 2: a warp a block of columns; for measuring
  return form == 2 && M >= 1 && M <= kMaxRows && nseg >= 1 && nseg <= kMaxSegs && K % kZCols == 0 && cfg.wk >= 1 && cfg.wk <= K / 64 && par_ok(K, cfg.wk) &&
         words_apart(seg, nseg) && par_case(K, cfg.wk) != 0;
}

void gemv_fp8z(const uint8_t* xq, const uint8_t* xs, int M, const Fp8zSeg* seg, int nseg, int K, GemvCfg cfg, cudaStream_t st,
               cudaGraphDeviceNode_t* node) {
  if (fp8z_one_kernel(M, seg, nseg, K, cfg)) {
    ZSegs segs{};
    segs.n = nseg;
    for (int i = 0; i < nseg; ++i) segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
    uint32_t starts = 0;
    for (int u = 0; u < K / 64 && u < 32; ++u) starts |= (uint32_t)slice_starts(u, K / 64, cfg.wk) << u;
    auto par = [&](auto* lo, auto* hi) { launch_pdl_node(M > 8 ? hi : lo, dim3(segs.row0[nseg] / 8), dim3(32 * (K / kZCols)), 0, st, cfg.pdl, node, xq, xs, M, segs, K, starts); };
    switch (par_case(K, cfg.wk)) {
      case 3: return par(k_gemv_fp8z_par<1, 8, false, true>, k_gemv_fp8z_par<1, 8, true, true>);
      case 21: return par(k_gemv_fp8z_par<10, 4, false, true>, k_gemv_fp8z_par<10, 4, true, true>);
      case 32: return par(k_gemv_fp8z_par<16, 3, false, false>, k_gemv_fp8z_par<16, 2, true, false>);
    }
  }
  uint8_t *at, *sc;
  fp8_tile_scratch(&at, &sc);
  atile_fp8(xq, xs, M, K, at, sc, cfg.pdl, st);
  gemv_fp8z_rs(at, sc, M, seg, nseg, K, cfg, st, node);
}
void gemv_fp8z_rs(const uint8_t* at, const uint8_t* sc, int M, const Fp8zSeg* seg, int nseg, int K, GemvCfg cfg, cudaStream_t st,
                  cudaGraphDeviceNode_t* node) {
  if (M < 1 || M > kMaxRows || nseg < 1 || nseg > kMaxSegs || K % kZCols || K / kZCols > kZMaxBlocks || (cfg.rs != 4 && cfg.rs != 8 && cfg.rs != 16) ||
      cfg.wk < 1 || cfg.wk > K / 64)
    die("gemv_fp8z: unsupported call M=%d K=%d wk=%d rs=%d", M, K, cfg.wk, cfg.rs);
  ZSegs segs{};
  segs.n = nseg;
  for (int i = 0; i < nseg; ++i) segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
  const int ntile = segs.row0[nseg] / 8, w = cfg.rs;
  static const int ahead = getenv("DSK_FP8Z_AHEAD") ? atoi(getenv("DSK_FP8Z_AHEAD")) : 3;  // blocks a thread has in flight, for measuring
  auto run = [&](auto* k) { launch_pdl_node(k, dim3((ntile + w - 1) / w), dim3(32 * w), 0, st, cfg.pdl, node, at, sc, M, segs, K, cfg.wk); };
  switch (ahead) {
    case 2: run(k_gemv_fp8z_rs<2>); break;
    case 3: run(k_gemv_fp8z_rs<3>); break;
    case 4: run(k_gemv_fp8z_rs<4>); break;
    default: die("DSK_FP8Z_AHEAD=%d: 2 to 4", ahead);
  }
}
}  // namespace dsk
