// The certified head on two 4-bit planes: cert4.h says what runs when, kernels/head4.h holds the codec and the bounds.
#include "model/cert4.h"

#include <climits>
#include <type_traits>

#include "attn/launch.h"
#include "kernels/common.cuh"
#include "kernels/head4.h"
#include "model/cert_dev.h"

namespace model {
namespace {
namespace h4 = ::head4;
constexpr int kDim4 = h4::kDim, kSeeds = 8, kCta = 16;  // kCta: output rows of a CTA of the exact head
static_assert(kDim4 == kDim && kCert4Rows == 96 && kCert4Narrow == 64);

__device__ __forceinline__ uint64_t once_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 ld16(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// ---- the encoder: a CTA a row of the vocabulary, a thread for every 32 columns (no two write the same word)
__global__ void __launch_bounds__(h4::kBlocks) k_cert4_build(const uint8_t* __restrict__ head, uint8_t* __restrict__ coarse, uint8_t* __restrict__ fine,
                                                             float* __restrict__ b1, float* __restrict__ b2) {
  __shared__ double part[h4::kBlocks][3];
  const int v = blockIdx.x, b = threadIdx.x, s = b >> 3, j = (b >> 2) & 1, word = b & 3, c = v & 7;
  float w[32], r1[32], r2[32];
  // tile_fp8's order with 2K bytes a row: tiles of 8 rows x 32 values, 64 bytes a row
  const uint16_t* src = reinterpret_cast<const uint16_t*>(head + ((size_t)(v >> 3) * (2 * kDim4 / 64) + b) * 512 + c * 64);
  for (int i = 0; i < 32; ++i) w[i] = __uint_as_float((uint32_t)src[i] << 16);
  const h4::Block p1 = h4::encode(w, r1), p2 = h4::encode(r1, r2);
  uint8_t* tile = coarse + (size_t)(v >> 3) * h4::kTileBytes;
  uint8_t* row = fine + (size_t)v * h4::kRowBytes;
  for (int t = 0; t < 4; ++t) {
    reinterpret_cast<uint32_t*>(tile + h4::tile_nibbles(c, s, j, t))[word] = p1.word[t];
    reinterpret_cast<uint32_t*>(row + h4::row_nibbles(s, j, t))[word] = p2.word[t];
  }
  for (int g = 0; g < 2; ++g) tile[h4::tile_scales(c, s) + (b & 7) * 2 + g] = p1.scale[g], row[h4::row_scales(s) + (b & 7) * 2 + g] = p2.scale[g];
  double sum[3] = {0., 0., 0.};
  for (int i = 0; i < 32; ++i) sum[0] += (double)w[i] * w[i], sum[1] += (double)r1[i] * r1[i], sum[2] += (double)r2[i] * r2[i];
  for (int i = 0; i < 3; ++i) part[b][i] = sum[i];
  __syncthreads();
  if (b) return;
  for (int k = 1; k < h4::kBlocks; ++k)
    for (int i = 0; i < 3; ++i) sum[i] += part[k][i];
  const double n = sqrt(sum[0]), n1 = sqrt(sum[1]), n2 = sqrt(sum[2]);
  const bool ok = isfinite(n) && isfinite(n1) && isfinite(n2);  // else the row is always left
  b1[v] = ok ? h4::bound1(n, n1) : INFINITY, b2[v] = ok ? h4::bound2(n, n1, n2) : INFINITY;
}

// ---- reading a plane against x: every warp streams groups of 8 rows of its own, two steps of 256 columns in flight. The CTA fills an SM; x lies in shared memory
// as the MMA's fragments, all of it for up to 8 step rows, a slice of the columns at a time for 16, 32, 48 and 64. emit(group, d): d[q][0], d[q][1] step row 16 q + g
// (g: lane >> 2), columns 2t and 2t + 1 of the group; d[q][2], d[q][3] step row 16 q + g + 8.
struct Step {
  uint4 scale, nib[2];
};
struct Coarse {  // group: 8 vocabulary rows
  const uint8_t* plane;
  __device__ __forceinline__ const uint8_t* open(int group, int) const { return plane + (size_t)group * h4::kTileBytes; }
  __device__ __forceinline__ void load(Step& q, const uint8_t* at, int s, int c, int t, uint64_t pol) const {
    q.scale = ld16(at + h4::tile_scales(c, s), pol);
    q.nib[0] = ld16(at + h4::tile_nibbles(c, s, 0, t), pol), q.nib[1] = ld16(at + h4::tile_nibbles(c, s, 1, t), pol);
  }
};
struct Fine {  // group: 8 rows of the list
  const uint8_t* plane;
  const int* ids;
  int n;
  __device__ __forceinline__ const uint8_t* open(int group, int c) const { return plane + (size_t)ids[min(group * 8 + c, n - 1)] * h4::kRowBytes; }
  __device__ __forceinline__ void load(Step& q, const uint8_t* at, int s, int, int t, uint64_t pol) const {
    q.scale = ld16(at + h4::row_scales(s), pol);
    q.nib[0] = ld16(at + h4::row_nibbles(s, 0, t), pol), q.nib[1] = ld16(at + h4::row_nibbles(s, 1, t), pol);
  }
};
template <int MT>
constexpr int kSlices = MT == 8 ? 1 : MT == 16 ? 2 : MT >= 64 ? 10 : 5;
template <int MT>
constexpr int kWords = MT == 8 ? 2 : 4;
template <int MT>
constexpr int kGroups = MT <= 16 ? 1 : MT / 16;  // of 16 step rows
template <int MT>
constexpr size_t kXBytes = (size_t)kDim4 / kSlices<MT> * MT * 2;  // 80, 80, 64, 96 and 64 KB
constexpr size_t kBlockSmem = 101376;  // a block's shared memory at most on a GB10: a larger request compiles and ends the start

template <int MT, class Plane, class Emit>
__device__ __forceinline__ void read_plane(Plane plane, const __nv_bfloat16* x, int R, int groups, Emit emit) {
  constexpr int W = kWords<MT>, H = kSlices<MT>, S = h4::kSteps / H, D = 2, G = kGroups<MT>, kSet = S * 16 * 32 * W;
  static_assert(S % D == 0 && S * H == h4::kSteps && kXBytes<MT> <= kBlockSmem);
  extern __shared__ __align__(16) uint32_t xf[];  // [G][S * 16 k16 steps][32 lanes][W]
  const int tid = threadIdx.x, lane = tid & 31, c = lane >> 2, t = lane & 3, nt = blockDim.x, stride = (nt >> 5) * gridDim.x;
  const uint64_t pol = once_policy();
  int group = (tid >> 5) * gridDim.x + blockIdx.x, next = group, ns = 0;  // next, ns: where the next load stands
  const uint8_t* at = next < groups ? plane.open(next, c) : nullptr;
  Step q[D];
  auto fetch = [&](Step& e) {
    if (next < groups) plane.load(e, at, ns, c, t, pol);
    if (++ns == h4::kSteps) {
      ns = 0, next += stride;
      if (next < groups) at = plane.open(next, c);
    }
  };
#pragma unroll
  for (int i = 0; i < D; ++i) fetch(q[i]);
  auto load_x = [&](int h) {
    constexpr int per = kDim4 / 8 / H;  // 16-byte pieces of a row in this slice
    const uint4* src = reinterpret_cast<const uint4*>(x);
    for (int i = tid; i < R * per; i += nt) {
      const int m = i / per, k = i % per;
      const uint4 v = __ldg(src + m * (kDim4 / 8) + h * per + k);
      uint32_t* to = xf + (m >> 4) * kSet + h4::frag(W, m & 15, k >> 1, k & 1, 0);
      to[0] = v.x, to[W] = v.y, to[2 * W] = v.z, to[3 * W] = v.w;
    }
  };
  load_x(0);
  __syncthreads();
  for (int r = 0; r * stride + (int)blockIdx.x < groups; ++r, group += stride) {
    const bool on = group < groups;
    float d[G][4];
#pragma unroll
    for (int j = 0; j < G; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
#pragma unroll 1
    for (int h = 0; h < H; ++h) {
      if (H > 1 && r + h > 0) {
        __syncthreads();
        load_x(h);
        __syncthreads();
      }
      if (!on) continue;
#pragma unroll 1
      for (int s = 0; s < S; s += D)
#pragma unroll
        for (int i = 0; i < D; ++i) {
          const uint32_t* xs = xf + ((s + i) * 16 * 32 + lane) * W;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            uint32_t p[4];
            h4::unpack(word_of(q[i].nib[w >> 2], w & 3), p);
            const uint32_t sc = word_of(q[i].scale, w >> 1);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int k16 = 2 * w + e;
              const uint32_t two = h4::scale_x2((sc >> (8 * (k16 & 3))) & 0xFF);
              const uint32_t b0 = mul_bf16x2(p[2 * e], two), b1 = mul_bf16x2(p[2 * e + 1], two);
#pragma unroll
              for (int j = 0; j < G; ++j) {
                const uint32_t* a = xs + j * kSet + k16 * 32 * W;
                if constexpr (W == 2) {
                  const uint2 v = *reinterpret_cast<const uint2*>(a);
                  dsk::mma_bf16(d[j], v.x, 0u, v.y, 0u, b0, b1);
                } else {
                  const uint4 v = *reinterpret_cast<const uint4*>(a);
                  dsk::mma_bf16(d[j], v.x, v.y, v.z, v.w, b0, b1);
                }
              }
            }
          }
          fetch(q[i]);
        }
    }
    if (on) emit(group, d);
  }
}

__device__ __forceinline__ uint32_t ordered(float f) {  // larger for a larger f
  const uint32_t u = __float_as_uint(f);
  return u >> 31 ? ~u : u | 0x80000000u;
}
// Every row of the step is one the bounds serve
__device__ __forceinline__ bool served(const ops::StepIn* in, int R, bool samp) {
  bool ok = true;
  for (int b = 0; b < R; ++b) {
    const ops::StepSamp& sp = in->samp[min(max(in->sess[b], 0), ops::kMaxSess - 1)];
    ok = ok && ops::cert_row_ok(sp.n_top, sp.temperature, sp.top_p, sp.top_k, samp);
  }
  return ok;
}

// A lane's step rows g + 8 h: up to 16 rows in registers,
// above read again at each group
template <int MT>
struct Rows {
  static constexpr int H = MT / 8;
  static constexpr bool kKeep = H <= 2;
  const ops::StepIn* in;
  int g, R;
  CertRow cr[kKeep ? H : 1];
  __device__ __forceinline__ Rows(const ops::StepIn* in_, int g_, int R_) : in(in_), g(g_), R(R_) {
    if constexpr (kKeep) {
#pragma unroll
      for (int h = 0; h < H; ++h) cr[h] = cert_row(in, min(g + 8 * h, R - 1));
    }
  }
  __device__ __forceinline__ CertRow at(int h) const {
    if constexpr (kKeep) return cr[h];
    else return cert_row(in, min(g + 8 * h, R - 1));
  }
};

// ---- scan
template <int MT>
__global__ void __launch_bounds__(kCert4Warps * 32, 1) k_cert4_scan(Cert4 a, const __nv_bfloat16* __restrict__ x, int R, int vocab0,
                                                                    const ops::StepIn* __restrict__ in, bool samp) {
  dsk::pdl_wait();
  if (!served(in, R, samp)) return;  // the seeds kernel says so
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  constexpr int H = MT / 8;
  const Rows<MT> rows(in, g, R);
  uint64_t top[H] = {};
  read_plane<MT>(Coarse{a.coarse}, x, R, a.rows / h4::kTileRows, [&](int tile, const float (&d)[kGroups<MT>][4]) {
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const int b = g + 8 * h;
      if (b >= R) continue;
      const CertRow cr = rows.at(h);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int v = tile * h4::kTileRows + 2 * t + e;
        const float y = d[h >> 1][2 * (h & 1) + e];
        a.y1[(size_t)b * a.rows + v] = y;
        const float score = cr.samp ? y * cr.invT - cert_noise(cr.base, vocab0 + v) : y;
        const uint64_t key = (uint64_t)ordered(score) << 32 | (uint32_t)v;
        if (score == score && key > top[h]) top[h] = key;
      }
    }
  });
  const int warp = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;
#pragma unroll
  for (int h = 0; h < H; ++h) {
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
      const uint64_t v = __shfl_xor_sync(0xffffffffu, top[h], o);
      if (v > top[h]) top[h] = v;
    }
    if (t == 0 && g + 8 * h < R) a.cand[(size_t)(g + 8 * h) * kCert4Sms * kCert4Warps + warp] = top[h];
  }
}

// ---- seeds: CTA b the step's row b. Its 8 best rows by the coarse plane, refined with the fine one, give a lower bound of its best score
__global__ void __launch_bounds__(256) k_cert4_seeds(Cert4 a, const __nv_bfloat16* __restrict__ x, int R, int vocab0, const ops::StepIn* __restrict__ in, bool samp) {
  __shared__ uint4 row[kSeeds][h4::kRowBytes / 16];
  __shared__ __nv_bfloat16 xs[kDim4];
  __shared__ uint64_t top[8];
  __shared__ float part[8][kSeeds + 1];
  static_assert(h4::kRowBytes % 16 == 0);
  dsk::pdl_wait();
  const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool go = served(in, R, samp);
  if (b == 0) {
    for (int i = tid; i < a.rows / kCta; i += 256) a.mask[i] = go ? 0 : 1;
    if (tid == 0) a.state[0] = go, a.state[1] = 0;
  }
  if (!go || b >= R) {
    if (tid == 0) a.best[b] = comm::ArgMax{-INFINITY, INT_MAX}, a.xn[b] = 0.f;
    return;
  }
  // the 8 best keys, one after the other
  constexpr int nc = kCert4Sms * kCert4Warps, mine = nc / 256;
  static_assert(nc % 256 == 0);
  uint64_t key[mine];
#pragma unroll
  for (int i = 0; i < mine; ++i) key[i] = a.cand[(size_t)b * nc + i * 256 + tid];
  int id[kSeeds];
  uint64_t last = ~0ull;
#pragma unroll 1
  for (int k = 0; k < kSeeds; ++k) {
    uint64_t m = 0;
#pragma unroll
    for (int i = 0; i < mine; ++i)
      if (key[i] < last && key[i] > m) m = key[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint64_t v = __shfl_xor_sync(0xffffffffu, m, o);
      if (v > m) m = v;
    }
    if (lane == 0) top[warp] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w)
      if (top[w] > m) m = top[w];
    __syncthreads();
    last = m, id[k] = m ? (int)(uint32_t)m : -1;
  }
  // their fine rows and x
  constexpr int nr = kSeeds * h4::kRowBytes / 16;
  for (int i = tid; i < nr; i += 256) {
    const int k = i / (h4::kRowBytes / 16);
    row[k][i % (h4::kRowBytes / 16)] = id[k] < 0 ? make_uint4(0, 0, 0, 0) : __ldg(reinterpret_cast<const uint4*>(a.fine + (size_t)id[k] * h4::kRowBytes) + i % (h4::kRowBytes / 16));
  }
  for (int i = tid; i < kDim4 / 8; i += 256) reinterpret_cast<uint4*>(xs)[i] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)b * kDim4) + i);
  __syncthreads();
  float sum[kSeeds + 1] = {};
  for (int k = tid; k < kDim4; k += 256) {
    const float xv = __bfloat162float(xs[k]);
    int word, scale, pair, e;
    h4::row_place(k, word, scale, pair, e);
#pragma unroll
    for (int i = 0; i < kSeeds; ++i) {
      const uint8_t* r = reinterpret_cast<const uint8_t*>(row[i]);
      sum[i] = fmaf(xv, h4::row_value(*reinterpret_cast<const uint32_t*>(r + word), r[scale], pair, e), sum[i]);
    }
    sum[kSeeds] = fmaf(xv, xv, sum[kSeeds]);
  }
#pragma unroll
  for (int i = 0; i <= kSeeds; ++i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], o);
    if (lane == 0) part[warp][i] = sum[i];
  }
  __syncthreads();
  if (tid) return;
#pragma unroll
  for (int i = 0; i <= kSeeds; ++i) {
    sum[i] = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum[i] += part[w][i];
  }
  const float n = sqrtf(sum[kSeeds]) * 1.001f;
  const CertRow cr = cert_row(in, b);
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = 0; i < kSeeds; ++i) {
    if (id[i] < 0) continue;
    float lo = a.y1[(size_t)b * a.rows + id[i]] + sum[i] - n * a.b2[id[i]];
    if (cr.samp) lo = (lo - 1e-3f) * cr.invT - cert_noise(cr.base, vocab0 + id[i]);
    if (lo > m) m = lo, mi = vocab0 + id[i];
  }
  a.xn[b] = n, a.best[b] = comm::ArgMax{m - 1e-3f, mi};
}

// A score's upper bound from a logit's y and its bound
__device__ __forceinline__ float upper(const CertRow& cr, float y, float bound, int id) {
  const float hi = y + bound + 1e-3f;
  return cr.samp ? hi * cr.invT - cert_noise(cr.base, id) + 1e-3f : hi;
}

// ---- keep: a thread a row of the vocabulary; bit b of its mask: the step's row b may have it as its winner. N: the rows
// of its forms, kCert4Narrow or kCert4Rows
template <int N>
__global__ void __launch_bounds__(256) k_cert4_keep(Cert4 a, int R, int vocab0, const ops::StepIn* __restrict__ in, float* __restrict__ logits) {
  constexpr bool kTwo = N > kCert4Narrow;
  __shared__ CertRow cr[N];
  __shared__ float T[N], xn[N];
  dsk::pdl_wait();
  if (!a.state[0]) return;
  const int tid = threadIdx.x, lane = tid & 31, v = blockIdx.x * 256 + tid;
  if (tid < R) cr[tid] = cert_row(in, tid), T[tid] = a.gbest[tid].v, xn[tid] = a.xn[tid];
  __syncthreads();
  uint64_t m = 0, m2 = 0;  // m2: rows 64 on
  if (v < a.rows)
    for (int b = 0; b < R; ++b) {
      logits[(size_t)b * a.rows + v] = -INFINITY;
      // a threshold or a norm that is no number leaves every row
      const float hi = upper(cr[b], a.y1[(size_t)b * a.rows + v], xn[b] * a.b1[v], vocab0 + v);
      if (!(hi < T[b]) || !(fabsf(T[b]) < INFINITY)) {
        if (kTwo && b >= 64) m2 |= 1ull << (b - 64);
        else m |= 1ull << b;
      }
    }
  const uint32_t on = __ballot_sync(0xffffffffu, (m | m2) != 0);
  if (!on) return;
  const int first = __ffs((int)on) - 1;
  int at = lane == first ? atomicAdd(a.state + 1, __popc(on)) : 0;
  at = __shfl_sync(0xffffffffu, at, first) + __popc(on & ((1u << lane) - 1));
  if (!(m | m2)) return;
  a.ids[at] = v;
  if (kTwo) a.masks[2 * at] = m, a.masks[2 * at + 1] = m2;
  else a.masks[at] = m;
}

// ---- refine: the rows left against the fine plane; a row that may still win sets its CTA of the exact head
template <int MT>
__global__ void __launch_bounds__(kCert4Warps * 32, 1) k_cert4_refine(Cert4 a, const __nv_bfloat16* __restrict__ x, int R, int vocab0, const ops::StepIn* __restrict__ in) {
  dsk::pdl_wait();
  const int n = a.state[1];
  if (!a.state[0] || n <= 0) return;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  constexpr int H = MT / 8;
  const Rows<MT> rows(in, g, R);
  read_plane<MT>(Fine{a.fine, a.ids, n}, x, R, (n + 7) / 8, [&](int group, const float (&d)[kGroups<MT>][4]) {
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const int b = g + 8 * h;
      if (b >= R) continue;
      const CertRow cr = rows.at(h);
      const float T = a.gbest[b].v, xn = a.xn[b];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int i = group * 8 + 2 * t + e;
        if (i >= n) continue;
        uint64_t rows_of;
        if constexpr (MT > kCert4Narrow) rows_of = a.masks[2 * i + (b >> 6)] >> (b & 63);
        else rows_of = a.masks[i] >> b;
        if (!(rows_of & 1)) continue;
        const int v = a.ids[i];
        const float hi = upper(cr, a.y1[(size_t)b * a.rows + v] + d[h >> 1][2 * (h & 1) + e], xn * a.b2[v], vocab0 + v);
        if (!(hi < T) || !(fabsf(T) < INFINITY)) a.mask[v / kCta] = 1;
      }
    }
  });
}

// The kernels that hold x, by the step's rows; their shared memory set once
template <class F>
void by_rows(int R, F f) {
  auto go = [&](auto mt) {
    constexpr int MT = decltype(mt)::value;
    static const bool set = [] {
      CUDA_CHECK(cudaFuncSetAttribute(k_cert4_scan<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXBytes<MT>));
      CUDA_CHECK(cudaFuncSetAttribute(k_cert4_refine<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXBytes<MT>));
      return true;
    }();
    (void)set;
    f(mt);
  };
  if (R <= 8) go(std::integral_constant<int, 8>{});
  else if (R <= 16) go(std::integral_constant<int, 16>{});
  else if (R <= 32) go(std::integral_constant<int, 32>{});
  else if (R <= 48) go(std::integral_constant<int, 48>{});
  else if (R <= kCert4Narrow) go(std::integral_constant<int, kCert4Narrow>{});
  else go(std::integral_constant<int, kCert4Rows>{});
}
}  // namespace

void cert4_build(const uint8_t* head, int rows, uint8_t* coarse, uint8_t* fine, float* b1, float* b2, cudaStream_t st) {
  if (rows < 16 || rows % 16) die("cert4: %d vocabulary rows", rows);
  attn::launch(k_cert4_build, dim3(rows), dim3(h4::kBlocks), 0, st, false, head, coarse, fine, b1, b2);
}

void cert4_scan(const Cert4& c, const __nv_bfloat16* x, int R, int vocab0, const ops::StepIn* in, bool samp, cudaStream_t st) {
  if (R < 1 || R > kCert4Rows) die("cert4: %d rows", R);
  by_rows(R, [&](auto mt) { attn::launch(k_cert4_scan<decltype(mt)::value>, dim3(kCert4Sms), dim3(kCert4Warps * 32), kXBytes<decltype(mt)::value>, st, true, c, x, R, vocab0, in, samp); });
  attn::launch(k_cert4_seeds, dim3(cert4_best_rows(R)), dim3(256), 0, st, true, c, x, R, vocab0, in, samp);
}

void cert4_rest(const Cert4& c, const __nv_bfloat16* x, int R, int vocab0, const ops::StepIn* in, float* logits, cudaStream_t st) {
  const auto keep = R <= kCert4Narrow ? k_cert4_keep<kCert4Narrow> : k_cert4_keep<kCert4Rows>;
  attn::launch(keep, dim3((c.rows + 255) / 256), dim3(256), 0, st, true, c, R, vocab0, in, logits);
  by_rows(R, [&](auto mt) { attn::launch(k_cert4_refine<decltype(mt)::value>, dim3(kCert4Sms), dim3(kCert4Warps * 32), kXBytes<decltype(mt)::value>, st, true, c, x, R, vocab0, in); });
}

}  // namespace model
