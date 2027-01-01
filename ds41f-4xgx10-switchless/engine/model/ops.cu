#include "model/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "attn/attn.h"
#include "attn/pick_nodes.h"
#include "common/check.h"
#include "common/embed_shard.h"
#include "model/config.h"

namespace model::ops {
static_assert(embed_shard::kPart == kVocabPart && embed_shard::kVocab == kVocab && embed_shard::kRanks == kRanks,
              "the embedding's vocabulary cut is the head's");
namespace {

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }

__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

// Block-wide sum of one float (blockDim.x a multiple of 32, <= 1024); every thread gets the result.
__device__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x / 32, nw = blockDim.x / 32;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < nw; ++i) s += red[i];
  return s;
}

// One row of the lookup's slot for token id: the shard's row or -0.0 (common/embed_shard.h); a token no rank owns stops
// the kernel rather than leaving a row of -0.0 in the stream.
__device__ void embed_part_row(const bf16* shard, int base, int id, uint32_t* dst) {
  if (!embed_shard::id_ok(id)) __trap();
  const uint32_t* src = reinterpret_cast<const uint32_t*>(shard);
  for (int i = threadIdx.x; i < kDim / 2; i += blockDim.x) dst[i] = embed_shard::slot_word(src, base, id, kDim / 2, i);
}

__global__ void k_embed_part(const bf16* shard, int base, const int* tokens, bf16* slot) {
  const int r = blockIdx.x;
  embed_part_row(shard, base, tokens[r], reinterpret_cast<uint32_t*>(slot + (size_t)r * kDim));
}

// Row r of rows [..][5120] into the 4 copies of x's row, and the identity pre mix.
__device__ void fan_row(const bf16* row, bf16* x, float* pre_mix) {
  const uint4* src = reinterpret_cast<const uint4*>(row);
  uint4* dst = reinterpret_cast<uint4*>(x);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) {
    const uint4 v = src[i];
#pragma unroll
    for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + i] = v;
  }
  if (threadIdx.x < kHc) pre_mix[threadIdx.x] = threadIdx.x == 0 ? 1.f : 0.f;
}

__global__ void k_embed_fan(const bf16* rows, bf16* x, float* pre_mix) {
  const int r = blockIdx.x;
  fan_row(rows + (size_t)r * kDim, x + (size_t)r * kHcDim, pre_mix + r * kHc);
}

// Block i: the row of the i-th token of this rank's lists (own_rows.h), packed as the all-to-all sends them; -1: the end of a list.
__global__ void k_embed_send(const bf16* shard, int base, const int* tokens, bf16* part) {
  const int i = blockIdx.x;
  const int id = tokens[i];
  if (id < 0) return;
  if (!embed_shard::id_ok(id) || embed_shard::owner(id) != base / kVocabPart) __trap();
  const uint4* src = reinterpret_cast<const uint4*>(shard + (size_t)embed_shard::row_of(id) * kDim);
  uint4* dst = reinterpret_cast<uint4*>(part + (size_t)i * kDim);
  for (int k = threadIdx.x; k < kDim / 8; k += blockDim.x) dst[k] = src[k];
}

__global__ void k_embed_pick(const bf16* recv, const int* from, bf16* x, float* pre_mix) {
  const int t = blockIdx.x;
  fan_row(recv + (size_t)from[t] * kDim, x + (size_t)t * kHcDim, pre_mix + t * kHc);
}

// Row r of x from four quarters: quarter k of it at q + (k * rq + j0 + r) * 1280, the all-to-all's block from rank k
// (columns [1280 k, 1280 k + 1280) of the image row), into the 4 hc copies, as k_inject_rows writes a whole row: the same bytes.
__global__ void k_inject_quarters(const bf16* q, int rq, int j0, bf16* x) {
  const int r = blockIdx.x;
  constexpr int kQ8 = kDim / 4 / 8;  // a quarter's 16-byte words (160)
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHcDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) {
    const int k = i / kQ8;
    const uint4 v = reinterpret_cast<const uint4*>(q + ((size_t)k * rq + j0 + r) * (kDim / 4))[i - k * kQ8];
#pragma unroll
    for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + i] = v;
  }
}

__global__ void k_inject_rows(const bf16* rows, bf16* x) {
  const int r = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(rows + (size_t)r * kDim);
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHcDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) {
    const uint4 v = src[i];
#pragma unroll
    for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + i] = v;
  }
}

__global__ void k_unpack_attn(const uint8_t* gath, int R, int ncomp, size_t per_rank, bf16* qa, bf16* kv, float* ckv,
                              float* csc) {
  const int p = blockIdx.x;
  for (int r = 0; r < kRanks; ++r) {
    const uint8_t* b = gath + per_rank * r;
    const bf16* bqa = reinterpret_cast<const bf16*>(b) + (size_t)p * kQaPart;
    const bf16* bkv = reinterpret_cast<const bf16*>(b + (size_t)R * kQaPart * 2) + (size_t)p * kKvPart;
    for (int j = threadIdx.x; j < kQaPart; j += blockDim.x) qa[(size_t)p * kQLora + kQaPart * r + j] = bqa[j];
    for (int j = threadIdx.x; j < kKvPart; j += blockDim.x) kv[(size_t)p * kHead + kKvPart * r + j] = bkv[j];
    if (ncomp > 0) {
      const float* bck = reinterpret_cast<const float*>(b + (size_t)R * (kQaPart + kKvPart) * 2) + (size_t)p * kCompPart;
      for (int j = threadIdx.x; j < kCompPart; j += blockDim.x) ckv[(size_t)p * kHead + kCompPart * r + j] = bck[j];
    }
    if (ncomp > 1) {
      const float* bcs =
          reinterpret_cast<const float*>(b + (size_t)R * (kQaPart + kKvPart) * 2 + (size_t)R * kCompPart * 4) +
          (size_t)p * kCompPart;
      for (int j = threadIdx.x; j < kCompPart; j += blockDim.x) csc[(size_t)p * kHead + kCompPart * r + j] = bcs[j];
    }
  }
}

__global__ void k_unpack_gate(const float* gath, int R, float* logits) {
  const int p = blockIdx.x;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) {
    const int r = i / kGatePart, j = i % kGatePart;
    logits[(size_t)p * kExperts + i] = gath[((size_t)r * R + p) * kGatePart + j];
  }
}

__global__ void k_f32_to_bf16(const float* in, bf16* out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = __float2bfloat16_rn(in[i]);
}

__global__ void k_round_bf16(float* x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
}

__global__ void k_iota(int* pos, int p0, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) pos[i] = p0 + i;
}

__global__ void k_mul_bf16(const bf16* a, const bf16* b, float* out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = __fmul_rn(bf(a[i]), bf(b[i]));
}

// One block per row: 24 records of 264 bytes (8-byte aligned) -> 256 values + 8 scales each.
__global__ void k_engram_pack(const uint8_t* rows, const uint32_t* off, uint8_t* xq, uint8_t* xs) {
  const int p = blockIdx.x;
  for (int i = threadIdx.x; i < kEngramCols * 33; i += blockDim.x) {
    const int c = i / 33, w = i % 33;
    const uint2 v = reinterpret_cast<const uint2*>(rows + off[p * kEngramCols + c])[w];
    if (w < 32)
      reinterpret_cast<uint2*>(xq + (size_t)p * kEngramK + c * 256)[w] = v;
    else
      reinterpret_cast<uint2*>(xs + (size_t)p * (kEngramK / 32) + c * 8)[0] = v;
  }
}

// grid (R, 5): y < 4 -> copy y's partial dot and key sum of squares; y == 4 -> the value slice.
__global__ void k_engram_partial(const bf16* x, const bf16* kv, const float* w, int rank, uint8_t* out) {
  __shared__ float red[32];
  const int p = blockIdx.x, c = blockIdx.y;
  const bf16* kvp = kv + (size_t)p * kEngramN;
  uint8_t* o = out + (size_t)p * kEngramPartBytes;
  if (c == 4) {
    bf16* v = reinterpret_cast<bf16*>(o + 32);
    for (int j = threadIdx.x; j < kEngramSeg; j += blockDim.x) v[j] = kvp[4 * kEngramSeg + j];
    return;
  }
  const bf16* h = x + ((size_t)p * kHc + c) * kDim + kEngramSeg * rank;
  const float* wc = w + (size_t)c * kDim + kEngramSeg * rank;
  float dot = 0.f, sq = 0.f;
  for (int j = threadIdx.x; j < kEngramSeg; j += blockDim.x) {
    const float k = bf(kvp[c * kEngramSeg + j]);
    dot = fmaf(__fmul_rn(bf(h[j]), wc[j]), k, dot);
    sq = fmaf(k, k, sq);
  }
  dot = block_sum(dot, red);
  sq = block_sum(sq, red);
  if (threadIdx.x == 0) {
    reinterpret_cast<float*>(o)[c] = dot;
    reinterpret_cast<float*>(o)[4 + c] = sq;
  }
}

__device__ __forceinline__ int engram_slot(const uint32_t* id, int slots) {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < kEngramKeyIds; ++i) h = (h ^ id[i]) * 0x100000001B3ull;
  return (int)((h ^ (h >> 32)) & (uint64_t)(slots - 1));
}

// one block, a thread a row
__global__ void k_engram_seen(EngramSeen c, const uint32_t* ids, int R, attn::PickTable* t, int body) {
  __shared__ int miss[32];
  const int r = threadIdx.x;
  if (r < R) {
    const uint32_t* id = ids + (size_t)r * kEngramKeyIds;
    const int s = engram_slot(id, c.slots);
    int ok = c.held[s];
    for (int i = 0; i < kEngramKeyIds; ++i) ok &= c.key[(size_t)s * kEngramKeyIds + i] == id[i];
    miss[r] = !ok;
  }
  __syncthreads();
  if (r) return;
  int any = 0;
  for (int q = 0; q < R; ++q) any |= miss[q];
  attn::pick_seen(t, body, !any);
}

__global__ void k_engram_seen_get(EngramSeen c, const uint32_t* ids, int e, bf16* kv) {  // grid R
  const size_t s = (size_t)engram_slot(ids + (size_t)blockIdx.x * kEngramKeyIds, c.slots);
  const bf16* src = c.rows + (s * 2 + e) * kEngramN;
  bf16* dst = kv + (size_t)blockIdx.x * kEngramN;
  for (int j = threadIdx.x; j < kEngramN; j += blockDim.x) dst[j] = src[j];
}

__global__ void k_engram_seen_put(EngramSeen c, const uint32_t* ids, int R, int e, const bf16* kv) {  // grid R
  const int r = blockIdx.x;
  const uint32_t* id = ids + (size_t)r * kEngramKeyIds;
  const int s = engram_slot(id, c.slots);
  for (int q = r + 1; q < R; ++q)
    if (engram_slot(ids + (size_t)q * kEngramKeyIds, c.slots) == s) return;  // a later row of the step takes the slot
  if (threadIdx.x == 0 && e == 0) c.held[s] = 0;
  bf16* dst = c.rows + ((size_t)s * 2 + e) * kEngramN;
  const bf16* src = kv + (size_t)r * kEngramN;
  for (int j = threadIdx.x; j < kEngramN; j += blockDim.x) dst[j] = src[j];
  __syncthreads();
  if (threadIdx.x == 0 && e == 1) {
    for (int i = 0; i < kEngramKeyIds; ++i) c.key[(size_t)s * kEngramKeyIds + i] = id[i];
    c.held[s] = 1;
  }
}

// A copy's gate from the sums of its squares, of its dots with the keys and of the keys' squares
__device__ __forceinline__ float engram_gate(float hs, float dot, float ks) {
  const float rstd = __fmul_rn(rsqrtf(__fadd_rn(__fdiv_rn(hs, (float)kDim), kNormEps)),
                               rsqrtf(__fadd_rn(__fdiv_rn(ks, (float)kDim), kNormEps)));
  const float d = __fmul_rn(__fmul_rn(dot, rstd), 0.013975424859373685f);  // dim ** -0.5
  return 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
}

// grid (R, 4): one copy of one row.
__global__ void k_engram_combine(const bf16* x, const uint8_t* gath, int R, bf16* y) {
  __shared__ float red[32];
  const int p = blockIdx.x, c = blockIdx.y;
  const bf16* h = x + ((size_t)p * kHc + c) * kDim;
  float hs = 0.f;
  for (int j = threadIdx.x; j < kDim; j += blockDim.x) {
    const float v = bf(h[j]);
    hs = fmaf(v, v, hs);
  }
  hs = block_sum(hs, red);
  float dot = 0.f, ks = 0.f;
  for (int r = 0; r < kRanks; ++r) {  // rank order: identical on every rank
    const float* f = reinterpret_cast<const float*>(gath + ((size_t)r * R + p) * kEngramPartBytes);
    dot = r ? __fadd_rn(dot, f[c]) : f[c];
    ks = r ? __fadd_rn(ks, f[4 + c]) : f[4 + c];
  }
  const float g = engram_gate(hs, dot, ks);
  bf16* yo = y + ((size_t)p * kHc + c) * kDim;
  __syncthreads();  // every h read above happened before y (which may alias x) is written
  for (int j = threadIdx.x; j < kDim; j += blockDim.x) {
    const int r = j / kEngramSeg;
    const bf16* v = reinterpret_cast<const bf16*>(gath + ((size_t)r * R + p) * kEngramPartBytes + 32);
    yo[j] = __float2bfloat16_rn(__fadd_rn(bf(h[j]), __fmul_rn(g, bf(v[j % kEngramSeg]))));
  }
}

// Both for a prompt's rows, every rank's keys and value at hand: k_engram_partial's sums and k_engram_combine's row, each number read once. A block takes a row; row[p]:
// its own among kv's (rank r's quarter ld elements after rank r - 1's), -1: none, the value is 0. The sums go as theirs do, thread by thread and rank by rank.
__global__ void __launch_bounds__(256) k_engram_rows(bf16* x, const bf16* kv, size_t ld, const float* w, const int* row) {
  constexpr int kLanes = 256, kMine = kDim / kLanes, kSegMine = kEngramSeg / kLanes;  // 20 numbers of a row a thread, 5 of a rank's quarter
  static_assert(kDim % kLanes == 0 && kEngramSeg % kLanes == 0);
  __shared__ float red[9][kLanes / 32];
  const int p = blockIdx.x, u = row[p], t = threadIdx.x;
  const bf16* const k0 = kv + (size_t)u * kEngramN;
  bf16 val[kMine];
  if (u >= 0)
#pragma unroll
    for (int i = 0; i < kMine; ++i) val[i] = k0[(size_t)(i / kSegMine) * ld + 4 * kEngramSeg + (i % kSegMine) * kLanes + t];
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    bf16* const h = x + ((size_t)p * kHc + c) * kDim;
    bf16 v[kMine];
    float sum[9];  // the row's squares; each rank's dots; its keys' squares
    sum[0] = 0.f;
#pragma unroll
    for (int i = 0; i < kMine; ++i) {
      v[i] = h[i * kLanes + t];
      sum[0] = fmaf(bf(v[i]), bf(v[i]), sum[0]);
    }
    if (u < 0) {
#pragma unroll
      for (int i = 0; i < kMine; ++i) h[i * kLanes + t] = __float2bfloat16_rn(__fadd_rn(bf(v[i]), 0.f));
      continue;
    }
#pragma unroll
    for (int r = 0; r < kRanks; ++r) {
      float dot = 0.f, sq = 0.f;
#pragma unroll
      for (int i = 0; i < kSegMine; ++i) {
        const int j = i * kLanes + t;
        const float k = bf(k0[(size_t)r * ld + c * kEngramSeg + j]);
        dot = fmaf(__fmul_rn(bf(v[r * kSegMine + i]), w[c * kDim + r * kEngramSeg + j]), k, dot);
        sq = fmaf(k, k, sq);
      }
      sum[1 + r] = dot, sum[5 + r] = sq;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int q = 0; q < 9; ++q) sum[q] += __shfl_xor_sync(0xffffffffu, sum[q], o);
    __syncthreads();
    if (t % 32 < 9) red[t % 32][t / 32] = sum[t % 32];
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 9; ++q) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < kLanes / 32; ++i) s += red[q][i];
      sum[q] = s;
    }
    const float dot = __fadd_rn(__fadd_rn(__fadd_rn(sum[1], sum[2]), sum[3]), sum[4]), ks = __fadd_rn(__fadd_rn(__fadd_rn(sum[5], sum[6]), sum[7]), sum[8]);
    const float g = engram_gate(sum[0], dot, ks);
#pragma unroll
    for (int i = 0; i < kMine; ++i) h[i * kLanes + t] = __float2bfloat16_rn(__fadd_rn(bf(v[i]), __fmul_rn(g, bf(val[i]))));
    __syncthreads();  // red is the next copy's
  }
}

__global__ void k_step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* d) {
  constexpr int n = sizeof(StepIn) / 4;
  static_assert(sizeof(StepIn) % 4 == 0 && offsetof(StepIn, tokens) == 0, "StepIn");
  const uint32_t slot = *counter % kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    uint32_t v = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
    if (i < kMaxRows && (int32_t)v < 0) v = (uint32_t)fb[-1 - (int32_t)v];
    reinterpret_cast<uint32_t*>(d)[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) *counter += 1;
}

__global__ void k_wait_seq(const uint64_t* flag, const uint64_t* seq) {
  const uint64_t want = *seq;
  while (ld_acquire_sys(flag) != want) __nanosleep(100);
}

}  // namespace

void step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* dev, cudaStream_t s) {
  k_step_in<<<1, 128, 0, s>>>(ring, counter, fb, dev);
  CUDA_CHECK(cudaGetLastError());
}

void embed_part(const bf16* shard, int rank, const int* tokens, int R, bf16* slot, cudaStream_t s) {
  k_embed_part<<<R, 256, 0, s>>>(shard, rank * kVocabPart, tokens, slot);
  CUDA_CHECK(cudaGetLastError());
}

void embed_fan(const bf16* rows, int R, bf16* x, float* pre_mix, cudaStream_t s) {
  k_embed_fan<<<R, 256, 0, s>>>(rows, x, pre_mix);
  CUDA_CHECK(cudaGetLastError());
}

void embed_deal_pack(const bf16* table, bf16* pack, cudaStream_t s) {
  constexpr int kOut = kVocabPart / embed_shard::kRanks;
  const size_t rb = (size_t)kDim * 2;
  for (int d = 0; d < embed_shard::kRanks; ++d)
    CUDA_CHECK(cudaMemcpy2DAsync(pack + (size_t)d * kOut * kDim, rb, table + (size_t)d * kDim, embed_shard::kRanks * rb, rb, kOut,
                                 cudaMemcpyDeviceToDevice, s));
}

void embed_send(const bf16* shard, int rank, const int* tokens, int rows, bf16* part, cudaStream_t s) {
  k_embed_send<<<rows, 256, 0, s>>>(shard, rank * kVocabPart, tokens, part);
  CUDA_CHECK(cudaGetLastError());
}

void embed_pick(const bf16* recv, const int* from, int n, bf16* x, float* pre_mix, cudaStream_t s) {
  if (n <= 0) return;
  k_embed_pick<<<n, 256, 0, s>>>(recv, from, x, pre_mix);
  CUDA_CHECK(cudaGetLastError());
}

void inject_rows(const bf16* rows, int R, bf16* x, cudaStream_t s) {
  if (R <= 0) return;
  k_inject_rows<<<R, 256, 0, s>>>(rows, x);
  CUDA_CHECK(cudaGetLastError());
}

void inject_quarters(const bf16* q, int rq, int j0, int R, bf16* x, cudaStream_t s) {
  if (R <= 0) return;
  k_inject_quarters<<<R, 256, 0, s>>>(q, rq, j0, x);
  CUDA_CHECK(cudaGetLastError());
}

size_t attn_pack_bytes(int R, int ncomp) { return (size_t)R * ((kQaPart + kKvPart) * 2 + (size_t)ncomp * kCompPart * 4); }

void unpack_attn(const uint8_t* gath, int R, int ncomp, bf16* qa, bf16* kv, float* ckv, float* csc, cudaStream_t s) {
  k_unpack_attn<<<R, 128, 0, s>>>(gath, R, ncomp, attn_pack_bytes(R, ncomp), qa, kv, ckv, csc);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_gate(const float* gath, int R, float* logits, cudaStream_t s) {
  k_unpack_gate<<<R, 128, 0, s>>>(gath, R, logits);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t s) {
  k_f32_to_bf16<<<(n + 1023) / 1024, 256, 0, s>>>(in, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_hc_bulk(const comm::DevChannel& ch, const void* part, bool f32, int mode, int R, const bf16* res,
                       const float* post, const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub,
                       float* sums, cudaStream_t s, bool keep) {
  const size_t n = (size_t)R * kDim;
  auto U = [](const bf16* p) { return reinterpret_cast<const uint16_t*>(p); };
  auto W = [](bf16* p) { return reinterpret_cast<uint16_t*>(p); };
  if (!f32) {
    comm::allreduce_bulk_bf16(ch, static_cast<const bf16*>(part), sub, n, s);
  } else if (mode >= 2) {
    comm::allreduce_bulk_f32_bf16(ch, static_cast<const float*>(part), sub, n, s);
  } else {
    comm::allreduce_bulk_f32(ch, static_cast<const float*>(part), sums, n, s);
    f32_to_bf16(sums, sub, (int)n, s);
  }
  attn::hc_post(U(sub), U(res), post, comb, R, W(stream), s, false, keep);
  attn::hc_pre(U(stream), pre, R, nullptr, W(yraw), nullptr, s, false, keep);
}

void round_bf16(float* x, size_t n, cudaStream_t s) {
  k_round_bf16<<<(unsigned)std::min<size_t>((n + 1023) / 1024, 4096), 256, 0, s>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void iota(int* pos, int p0, int n, cudaStream_t s) {
  k_iota<<<(n + 255) / 256, 256, 0, s>>>(pos, p0, n);
  CUDA_CHECK(cudaGetLastError());
}

void mul_bf16(const bf16* a, const bf16* b, float* out, int n, cudaStream_t s) {
  k_mul_bf16<<<(n + 1023) / 1024, 256, 0, s>>>(a, b, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void engram_pack(const uint8_t* rows, const uint32_t* off, int R, uint8_t* xq, uint8_t* xs, cudaStream_t s) {
  k_engram_pack<<<R, 256, 0, s>>>(rows, off, xq, xs);
  CUDA_CHECK(cudaGetLastError());
}

void engram_seen_choose(const EngramSeen& c, const uint32_t* ids, int R, attn::PickTable* t, int body, cudaStream_t s) {
  k_engram_seen<<<1, 32, 0, s>>>(c, ids, R, t, body);
  CUDA_CHECK(cudaGetLastError());
}

void engram_seen_get(const EngramSeen& c, const uint32_t* ids, int R, int e, bf16* kv, cudaStream_t s) {
  k_engram_seen_get<<<R, 256, 0, s>>>(c, ids, e, kv);
  CUDA_CHECK(cudaGetLastError());
}

void engram_seen_put(const EngramSeen& c, const uint32_t* ids, int R, int e, const bf16* kv, cudaStream_t s) {
  k_engram_seen_put<<<R, 256, 0, s>>>(c, ids, R, e, kv);
  CUDA_CHECK(cudaGetLastError());
}

void engram_partial(const bf16* x, const bf16* kv, const float* w, int rank, int R, uint8_t* out, cudaStream_t s) {
  k_engram_partial<<<dim3(R, 5), 256, 0, s>>>(x, kv, w, rank, out);
  CUDA_CHECK(cudaGetLastError());
}

void engram_combine(const bf16* x, const uint8_t* gath, int R, bf16* y, cudaStream_t s) {
  k_engram_combine<<<dim3(R, kHc), 256, 0, s>>>(x, gath, R, y);
  CUDA_CHECK(cudaGetLastError());
}

void engram_rows(bf16* x, const bf16* kv, size_t ld, const float* w, const int* row, int R, cudaStream_t s) {
  k_engram_rows<<<R, 256, 0, s>>>(x, kv, ld, w, row);
  CUDA_CHECK(cudaGetLastError());
}

void wait_seq(const uint64_t* flag, const uint64_t* seq, cudaStream_t s) {
  k_wait_seq<<<1, 1, 0, s>>>(flag, seq);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::ops
