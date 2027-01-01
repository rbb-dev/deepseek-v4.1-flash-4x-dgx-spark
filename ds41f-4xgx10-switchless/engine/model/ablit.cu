// Runtime abliteration (ablit.h): v1 (shared Q) and v2 (per-layer Q, per-row R, the input vectors Z), multi-slot.
#include "model/ablit.h"

#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "attn/launch.h"
#include "common/check.h"
#include "kernels/common.cuh"

namespace model {
namespace ablit {

namespace {

constexpr int kDimA = 5120, kInterA = 2304, kInterR = 576, kThreads = 256;
constexpr int kInputA = kRanks * kOPart;  // wo_b's input
constexpr char kMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'A', 'B'};

[[noreturn]] void bad_file(const char* what, const std::string& path) {
  std::fprintf(stderr, "ablit: %s: %s\n", path.c_str(), what);
  std::exit(1);
}

__device__ __forceinline__ int row_slot(const ops::StepIn* in, int r) {
  const int k = min(max(in->sess[r], 0), ops::kMaxSess - 1);
  const float v = in->samp[k].ablit;
  return v >= 0.5f ? (int)(v + 0.5f) : 0;
}

__device__ __forceinline__ float e4m3(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return float(v);
}

// The block's sums of a and b, in every thread.
__device__ __forceinline__ void block_sum2(float& a, float& b) {
  __shared__ float sa[kThreads / 32], sb[kThreads / 32];
  for (int o = 16; o > 0; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
  }
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) sa[w] = a, sb[w] = b;
  __syncthreads();
  a = 0.f, b = 0.f;
  for (int i = 0; i < kThreads / 32; ++i) a += sa[i], b += sb[i];
  __syncthreads();
}

struct RowsArg {
  const float* Q[kMaxSlots];
  const float* R[kMaxSlots];
  float s[kMaxSlots];
  int n;
};

struct ShexpArg {
  const float* G[kMaxSlots];
  const float* Q[kMaxSlots];
  float s[kMaxSlots];
  int n;
};

// A step's edits sit between two kernels that hand over early (PDL), and most steps have no row for them: they come early too, look, and only wait for the kernel in
// front. The one behind them is let in at once; it waits for these, which end behind the front one, so its inputs are there.
__device__ __forceinline__ void hand_through() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

// y[r] = R_v * (y[r] - s_v Q_v (Q_v^T y[r])) over the first 5120 elements of row r (a block a row).
// in: step input carrying each session's 1-based slot index (0 = stock untouched); nullptr: slot_all for every row.
template <class T>
__global__ void k_rows(T* y, int ld, RowsArg a, const ops::StepIn* in, int slot_all) {
  const int r = blockIdx.x;
  hand_through();
  const int slot = in ? row_slot(in, r) : slot_all;
  if (slot < 1 || slot > a.n) return;
  const float* Q = nullptr;
  const float* R = nullptr;
  float s = 0.f;
  switch (slot) {
    case 1: Q = a.Q[0], R = a.R[0], s = a.s[0]; break;
    case 2: Q = a.Q[1], R = a.R[1], s = a.s[1]; break;
    case 3: Q = a.Q[2], R = a.R[2], s = a.s[2]; break;
    case 4: Q = a.Q[3], R = a.R[3], s = a.s[3]; break;
    default: return;
  }
  if (s == 0.f || !Q) return;
  T* row = y + (size_t)r * ld;
  float d0 = 0.f, d1 = 0.f;
  for (int i = threadIdx.x; i < kDimA; i += kThreads) {
    const float v = (float)row[i];
    d0 = fmaf(Q[2 * i], v, d0);
    d1 = fmaf(Q[2 * i + 1], v, d1);
  }
  block_sum2(d0, d1);
  for (int i = threadIdx.x; i < kDimA; i += kThreads) {
    const float v = (float)row[i];
    float out = v - s * fmaf(Q[2 * i], d0, Q[2 * i + 1] * d1);
    if (R) out *= R[i];
    row[i] = (T)out;
  }
}

// Z^T x of a row's quarter, Z [2048][2]
__device__ __forceinline__ void dots_z(const uint8_t* xq, const uint8_t* xs, const float* __restrict__ Z, float& c0, float& c1) {
  c0 = 0.f, c1 = 0.f;
  for (int j = threadIdx.x; j < kOPart; j += kThreads) {
    const float x = e4m3(xq[j]) * dsk::ue8m0_to_f32(xs[j / 32]);
    c0 = fmaf(Z[2 * j], x, c0);
    c1 = fmaf(Z[2 * j + 1], x, c1);
  }
  block_sum2(c0, c1);
}

struct InputArg {
  const float* Z[kMaxSlots];  // this rank's quarter
  const uint8_t *xq, *xs;
};

// k_rows with the dot products from wo_b's input where a slot has Z
__global__ void k_rows_input(__nv_bfloat16* y, int ld, RowsArg a, InputArg x, const ops::StepIn* in) {
  const int r = blockIdx.x;
  hand_through();
  const int slot = row_slot(in, r);
  if (slot < 1 || slot > a.n) return;
  const float *Q = nullptr, *R = nullptr, *Z = nullptr;
  float s = 0.f;
  switch (slot) {
    case 1: Q = a.Q[0], R = a.R[0], s = a.s[0], Z = x.Z[0]; break;
    case 2: Q = a.Q[1], R = a.R[1], s = a.s[1], Z = x.Z[1]; break;
    case 3: Q = a.Q[2], R = a.R[2], s = a.s[2], Z = x.Z[2]; break;
    case 4: Q = a.Q[3], R = a.R[3], s = a.s[3], Z = x.Z[3]; break;
    default: return;
  }
  if (s == 0.f || !Q) return;
  __nv_bfloat16* row = y + (size_t)r * ld;
  float d0 = 0.f, d1 = 0.f;
  if (Z) {
    dots_z(x.xq + (size_t)r * kOPart, x.xs + (size_t)r * (kOPart / 32), Z, d0, d1);
  } else {
    for (int i = threadIdx.x; i < kDimA; i += kThreads) {
      const float v = (float)row[i];
      d0 = fmaf(Q[2 * i], v, d0);
      d1 = fmaf(Q[2 * i + 1], v, d1);
    }
    block_sum2(d0, d1);
  }
  for (int i = threadIdx.x; i < kDimA; i += kThreads) {
    const float v = (float)row[i];
    float out = v - s * fmaf(Q[2 * i], d0, Q[2 * i + 1] * d1);
    if (R) out *= R[i];
    row[i] = (__nv_bfloat16)out;
  }
}

// Whole sums, all four quarters at hand; the gathered form's bits
__global__ void k_input4(__nv_bfloat16* y, int ld, Input4 x, const float* __restrict__ Q, const float* __restrict__ Z, float s) {
  const int r = blockIdx.x;
  float c0 = 0.f, c1 = 0.f;
#pragma unroll
  for (int k = 0; k < kRanks; ++k) {
    float d0, d1;
    dots_z(x.xq[k] + (size_t)r * kOPart, x.xs[k] + (size_t)r * (kOPart / 32), Z + (size_t)k * kOPart * kK, d0, d1);
    c0 += d0, c1 += d1;
  }
  __nv_bfloat16* row = y + (size_t)r * ld;
  for (int j = threadIdx.x; j < kDimA; j += kThreads) {
    const float v = __bfloat162float(row[j]);
    row[j] = __float2bfloat16_rn(v - s * fmaf(Q[2 * j], c0, Q[2 * j + 1] * c1));
  }
}

__global__ void k_input_dots(float* c, const uint8_t* xq, const uint8_t* xs, const float* __restrict__ Z) {
  const int r = blockIdx.x;
  float c0, c1;
  dots_z(xq + (size_t)r * kOPart, xs + (size_t)r * (kOPart / 32), Z, c0, c1);
  if (threadIdx.x == 0) c[2 * r] = c0, c[2 * r + 1] = c1;
}

// G^T h of one row: h the shared expert's e4m3 activations with their ue8m0 scale per 32, G [576][2]
__device__ __forceinline__ void dots_g(const uint8_t* hq, const uint8_t* hs, const float* __restrict__ G, float& c0,
                                       float& c1) {
  c0 = 0.f, c1 = 0.f;
  for (int j = threadIdx.x; j < kInterR; j += kThreads) {
    const float h = e4m3(hq[j]) * dsk::ue8m0_to_f32(hs[j / 32]);
    c0 = fmaf(G[2 * j], h, c0);
    c1 = fmaf(G[2 * j + 1], h, c1);
  }
  block_sum2(c0, c1);
}

__global__ void k_shexp(float* y, int ld, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                        ShexpArg a, const ops::StepIn* in) {
  const int r = blockIdx.x;
  hand_through();
  const int slot = row_slot(in, r);
  if (slot < 1 || slot > a.n) return;
  const float* G = nullptr;
  const float* Q = nullptr;
  float s = 0.f;
  switch (slot) {
    case 1: G = a.G[0], Q = a.Q[0], s = a.s[0]; break;
    case 2: G = a.G[1], Q = a.Q[1], s = a.s[1]; break;
    case 3: G = a.G[2], Q = a.Q[2], s = a.s[2]; break;
    case 4: G = a.G[3], Q = a.Q[3], s = a.s[3]; break;
    default: return;
  }
  if (s == 0.f || !G || !Q) return;
  float c0, c1;
  dots_g(hq + (size_t)r * hq_row, hs + (size_t)r * hs_row, G, c0, c1);
  float* row = y + (size_t)r * ld;
  for (int i = threadIdx.x; i < kDimA; i += kThreads) row[i] -= s * fmaf(Q[2 * i], c0, Q[2 * i + 1] * c1);
}

__global__ void k_shexp_dots(float* c, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                             const float* __restrict__ G) {
  const int r = blockIdx.x;
  float c0, c1;
  dots_g(hq + (size_t)r * hq_row, hs + (size_t)r * hs_row, G, c0, c1);
  if (threadIdx.x == 0) c[2 * r] = c0, c[2 * r + 1] = c1;
}

// rows [r0, r0 + n) of the chunk: c = the four ranks' dot products added in rank order (every rank adds the same
// numbers in the same order, so a row's edit is the same whichever rank holds the row)
__global__ void k_shexp_apply(__nv_bfloat16* y, int ld, const float* c_all, int Mp, int r0, const float* __restrict__ Q,
                              float s) {
  const int i = blockIdx.x, r = r0 + i;
  float c0 = 0.f, c1 = 0.f;
  for (int k = 0; k < 4; ++k) c0 += c_all[((size_t)k * Mp + r) * 2], c1 += c_all[((size_t)k * Mp + r) * 2 + 1];
  __nv_bfloat16* row = y + (size_t)i * ld;
  for (int j = threadIdx.x; j < kDimA; j += kThreads) {
    const float v = __bfloat162float(row[j]);
    row[j] = __float2bfloat16_rn(v - s * fmaf(Q[2 * j], c0, Q[2 * j + 1] * c1));
  }
}

// S^T h of one row: h the normed FFN input's e4m3 codes and their ue8m0 scale per 32, S [5120][2]
__device__ __forceinline__ void dots_s(const uint8_t* hq, const uint8_t* hs, const float* __restrict__ S, float& c0, float& c1) {
  c0 = 0.f, c1 = 0.f;
  for (int j = threadIdx.x; j < kDimA; j += kThreads) {
    const float h = e4m3(hq[j]) * dsk::ue8m0_to_f32(hs[j / 32]);
    c0 = fmaf(S[2 * j], h, c0);
    c1 = fmaf(S[2 * j + 1], h, c1);
  }
  block_sum2(c0, c1);
}

struct SteerArg {
  const float* Q[kMaxSlots];
  const float* S[kMaxSlots];
  float s[kMaxSlots];
  int n;
};

// A steering file's edit on a step's fp32 partial y: y[r] -= s Q (S^T h[r])
__global__ void k_steer(float* y, int ld, const uint8_t* yq, const uint8_t* ys, SteerArg a, const ops::StepIn* in) {
  const int r = blockIdx.x;
  hand_through();
  const int slot = row_slot(in, r);
  if (slot < 1 || slot > a.n) return;
  const float *Q = nullptr, *S = nullptr;
  float s = 0.f;
  switch (slot) {
    case 1: Q = a.Q[0], S = a.S[0], s = a.s[0]; break;
    case 2: Q = a.Q[1], S = a.S[1], s = a.s[1]; break;
    case 3: Q = a.Q[2], S = a.S[2], s = a.s[2]; break;
    case 4: Q = a.Q[3], S = a.S[3], s = a.s[3]; break;
    default: return;
  }
  if (s == 0.f || !Q || !S) return;
  float c0, c1;
  dots_s(yq + (size_t)r * kDimA, ys + (size_t)r * (kDimA / 32), S, c0, c1);
  float* row = y + (size_t)r * ld;
  for (int i = threadIdx.x; i < kDimA; i += kThreads) row[i] -= s * fmaf(Q[2 * i], c0, Q[2 * i + 1] * c1);
}

// The same on n rows of a chunk's bf16 sum y, from the h rows at yq / ys
__global__ void k_steer_bf16(__nv_bfloat16* y, int ld, const uint8_t* yq, const uint8_t* ys, const float* __restrict__ Q,
                             const float* __restrict__ S, float s) {
  const int r = blockIdx.x;
  float c0, c1;
  dots_s(yq + (size_t)r * kDimA, ys + (size_t)r * (kDimA / 32), S, c0, c1);
  __nv_bfloat16* row = y + (size_t)r * ld;
  for (int j = threadIdx.x; j < kDimA; j += kThreads) {
    const float v = __bfloat162float(row[j]);
    row[j] = __float2bfloat16_rn(v - s * fmaf(Q[2 * j], c0, Q[2 * j + 1] * c1));
  }
}

}  // namespace

int load(Pack& p, const std::string& path, int rank) {
  if (p.n_slots >= kMaxSlots) bad_file("too many --ablit slots (max 4)", path);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) bad_file("cannot open", path);
  uint8_t head[64];
  if (std::fread(head, 1, 64, f) != 64 || std::memcmp(head, kMagic, 8)) bad_file("not an ablit file (magic)", path);
  uint32_t h[6];
  std::memcpy(h, head + 8, sizeof h);
  const uint32_t version = h[0], layers = h[1], dim = h[2], inter = h[3], k = h[4], flags = h[5];
  if ((version != 1 && version != 2) || layers != (uint32_t)kLayers || dim != (uint32_t)kDimA ||
      inter != (uint32_t)kInterA || k < 1 || k > (uint32_t)kK)
    bad_file("unsupported version or shape", path);
  if (version == 1 && flags != 0) bad_file("v1 file with non-zero flags", path);
  if (version == 2 && (flags & ~(kFlagPerLayerQ | kFlagRowScale | kFlagFfnAll | kFlagInput | kFlagSteer)) != 0)
    bad_file("unsupported v2 flags", path);
  const bool input = version == 2 && (flags & kFlagInput) != 0;
  if (input && flags != (kFlagInput | kFlagPerLayerQ)) bad_file("the input vectors (bit 3) go with bit 0 alone", path);
  const bool steer = version == 2 && (flags & kFlagSteer) != 0;
  if (steer && flags != (kFlagSteer | kFlagPerLayerQ)) bad_file("the steering vectors (bit 4) go with bit 0 alone", path);
  const bool per_layer_q = version == 2 && (flags & kFlagPerLayerQ) != 0;
  const bool has_row_scale = version == 2 && (flags & kFlagRowScale) != 0;
  const bool ffn_all = version == 2 && (flags & kFlagFfnAll) != 0;

  const size_t q_layers = per_layer_q ? (size_t)layers : 1u;
  std::vector<float> q(q_layers * dim * k), sc((size_t)layers * 2);
  const bool has_g = !ffn_all && !input && !steer;
  std::vector<float> g(has_g ? (size_t)layers * inter * k : 0u);
  const size_t zin_rows = input ? (size_t)kInputA : (size_t)kDimA;
  std::vector<float> zin(input || steer ? (size_t)layers * zin_rows * k : 0u);
  std::vector<float> rscale(has_row_scale ? (size_t)layers * dim : 0u);
  if (std::fread(q.data(), 4, q.size(), f) != q.size() || std::fread(sc.data(), 4, sc.size(), f) != sc.size() ||
      (has_g && std::fread(g.data(), 4, g.size(), f) != g.size()) ||
      ((input || steer) && std::fread(zin.data(), 4, zin.size(), f) != zin.size()) ||
      (has_row_scale && std::fread(rscale.data(), 4, rscale.size(), f) != rscale.size()))
    bad_file("short file", path);
  if (std::fgetc(f) != EOF) bad_file("trailing bytes", path);
  std::fclose(f);
  if (input)
    for (int L = 0; L < kLayers; ++L)
      if (sc[(size_t)L * 2 + 1] != 0.f) bad_file("a file with input vectors edits wo_b alone", path);
  if (steer)
    for (int L = 0; L < kLayers; ++L)
      if (sc[(size_t)L * 2] != 0.f) bad_file("a steering file edits the FFN output alone", path);

  Slot& sl = p.slots[p.n_slots];
  // the file's fingerprint: its bytes in the order read (head, Q, the scales, G (none with bits 2 and 3), the row scale, Z)
  uint64_t print = ::ablit_print::fnv1a64(head, sizeof head);
  print = ::ablit_print::fnv1a64(q.data(), q.size() * 4, print);
  print = ::ablit_print::fnv1a64(sc.data(), sc.size() * 4, print);
  print = ::ablit_print::fnv1a64(g.data(), g.size() * 4, print);
  if (has_row_scale) print = ::ablit_print::fnv1a64(rscale.data(), rscale.size() * 4, print);
  if (input || steer) print = ::ablit_print::fnv1a64(zin.data(), zin.size() * 4, print);
  sl.print = print;
  sl.ffn_all = ffn_all;
  sl.steer = steer;
  std::vector<float> q2((size_t)kDimA * kK, 0.f);
  if (!per_layer_q) {
    for (int i = 0; i < kDimA; ++i)
      for (uint32_t c = 0; c < k; ++c) q2[(size_t)i * kK + c] = q[(size_t)i * k + c];
    float* q_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&q_dev, q2.size() * 4));
    CUDA_CHECK(cudaMemcpy(q_dev, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice));
    for (int L = 0; L < kLayers; ++L) sl.Q[L] = q_dev;
  }
  std::vector<float> gr((size_t)kInterR * kK);
  for (int L = 0; L < kLayers; ++L) {
    sl.s[L][0] = sc[(size_t)L * 2], sl.s[L][1] = sc[(size_t)L * 2 + 1];
    if (per_layer_q && (sl.s[L][0] != 0.f || sl.s[L][1] != 0.f)) {
      std::fill(q2.begin(), q2.end(), 0.f);
      const size_t base = (size_t)L * dim * k;
      for (int i = 0; i < kDimA; ++i)
        for (uint32_t c = 0; c < k; ++c) q2[(size_t)i * kK + c] = q[base + (size_t)i * k + c];
      CUDA_CHECK(cudaMalloc(&sl.Q[L], q2.size() * 4));
      CUDA_CHECK(cudaMemcpy(sl.Q[L], q2.data(), q2.size() * 4, cudaMemcpyHostToDevice));
    }
    if (has_row_scale && sl.s[L][0] != 0.f) {
      CUDA_CHECK(cudaMalloc(&sl.R[L], (size_t)kDimA * 4));
      CUDA_CHECK(cudaMemcpy(sl.R[L], rscale.data() + (size_t)L * dim, (size_t)kDimA * 4, cudaMemcpyHostToDevice));
    }
    if (input && sl.s[L][0] != 0.f) {
      std::vector<float> z2((size_t)kInputA * kK, 0.f);
      for (int j = 0; j < kInputA; ++j)
        for (uint32_t c = 0; c < k; ++c) z2[(size_t)j * kK + c] = zin[((size_t)L * kInputA + j) * k + c];
      CUDA_CHECK(cudaMalloc(&sl.Z[L], z2.size() * 4));
      CUDA_CHECK(cudaMemcpy(sl.Z[L], z2.data(), z2.size() * 4, cudaMemcpyHostToDevice));
    }
    if (steer && sl.s[L][1] != 0.f) {
      std::vector<float> s2((size_t)kDimA * kK, 0.f);
      for (int j = 0; j < kDimA; ++j)
        for (uint32_t c = 0; c < k; ++c) s2[(size_t)j * kK + c] = zin[((size_t)L * kDimA + j) * k + c];
      CUDA_CHECK(cudaMalloc(&sl.S[L], s2.size() * 4));
      CUDA_CHECK(cudaMemcpy(sl.S[L], s2.data(), s2.size() * 4, cudaMemcpyHostToDevice));
    }
    if (has_g && sl.s[L][1] != 0.f) {
      std::fill(gr.begin(), gr.end(), 0.f);
      for (int j = 0; j < kInterR; ++j)  // rank r holds intermediate units [576 r, 576 r + 576) (weights/plan.cpp)
        for (uint32_t c = 0; c < k; ++c) gr[(size_t)j * kK + c] = g[((size_t)L * inter + (size_t)rank * kInterR + j) * k + c];
      CUDA_CHECK(cudaMalloc(&sl.G[L], gr.size() * 4));
      CUDA_CHECK(cudaMemcpy(sl.G[L], gr.data(), gr.size() * 4, cudaMemcpyHostToDevice));
    }
  }
  p.n_slots++;
  p.on = true;
  p.rank = rank;
  return p.n_slots;
}

void reserve(Pack& p, int M) {
  const int Mp = (M + 1) & ~1;
  if (Mp <= p.c_rows) return;
  if (p.c_part) CUDA_CHECK(cudaFree(p.c_part));
  if (p.c_all) CUDA_CHECK(cudaFree(p.c_all));
  CUDA_CHECK(cudaMalloc(&p.c_part, (size_t)Mp * kK * 4));
  CUDA_CHECK(cudaMalloc(&p.c_all, (size_t)4 * Mp * kK * 4));
  CUDA_CHECK(cudaMemset(p.c_part, 0, (size_t)Mp * kK * 4));
  p.c_rows = Mp;
}

void rows_bf16(uint16_t* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st, const uint8_t* xq, const uint8_t* xs) {
  if (!p.on || !p.any_wo_b(L) || R <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) a.Q[i] = p.slots[i].Q[L], a.R[i] = p.slots[i].R[L], a.s[i] = p.slots[i].s[L][0];
  if (p.any_input(L)) {
    if (!xq || !xs) {
      std::fprintf(stderr, "ablit: BUG: layer %d's edit needs wo_b's input\n", L);
      std::exit(1);
    }
    InputArg x{};
    x.xq = xq, x.xs = xs;
    for (int i = 0; i < p.n_slots; ++i) x.Z[i] = p.slots[i].Z[L] ? p.slots[i].Z[L] + (size_t)p.rank * kOPart * kK : nullptr;
    attn::launch(k_rows_input, dim3(R), dim3(kThreads), 0, st, true, reinterpret_cast<__nv_bfloat16*>(y), ld, a, x, in);
    return;
  }
  attn::launch(k_rows<__nv_bfloat16>, dim3(R), dim3(kThreads), 0, st, true, reinterpret_cast<__nv_bfloat16*>(y), ld, a, in, 0);
}

void input_rows_bf16_lam(uint16_t* y, int n, int ld, const Input4& x, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.slot_input(slot, L) || n <= 0) return;
  const Slot& sl = p.slots[slot - 1];
  k_input4<<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, x, sl.Q[L], sl.Z[L], sl.s[L][0]);
  CUDA_CHECK(cudaGetLastError());
}

void input_dots(const Pack& p, int L, int M, const uint8_t* xq, const uint8_t* xs, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.slot_input(slot, L) || M <= 0) return;
  k_input_dots<<<M, kThreads, 0, st>>>(p.c_part, xq, xs, p.slots[slot - 1].Z[L] + (size_t)p.rank * kOPart * kK);
  CUDA_CHECK(cudaGetLastError());
}

void input_apply_bf16(uint16_t* y, int n, int ld, int r0, int M, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.slot_input(slot, L) || n <= 0) return;
  const Slot& sl = p.slots[slot - 1];
  k_shexp_apply<<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, p.c_all, (M + 1) & ~1, r0, sl.Q[L], sl.s[L][0]);
  CUDA_CHECK(cudaGetLastError());
}

void shexp(float* y, int R, int ld, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row, const Pack& p,
           int L, const ops::StepIn* in, cudaStream_t st) {
  if (!p.on || !p.any_shexp(L) || R <= 0) return;
  ShexpArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.G[i] = p.slots[i].ffn_all ? nullptr : p.slots[i].G[L];
    a.Q[i] = p.slots[i].Q[L];
    a.s[i] = p.slots[i].ffn_all ? 0.f : p.slots[i].s[L][1];
  }
  attn::launch(k_shexp, dim3(R), dim3(kThreads), 0, st, true, y, ld, hq, hq_row, hs, hs_row, a, in);
}

void ffn_rows_f32(float* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st) {
  if (!p.on || !p.any_ffn_all(L) || R <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.Q[i] = p.slots[i].Q[L];
    a.R[i] = nullptr;
    a.s[i] = p.slots[i].ffn_all ? p.slots[i].s[L][1] : 0.f;
  }
  attn::launch(k_rows<float>, dim3(R), dim3(kThreads), 0, st, true, y, ld, a, in, 0);
}

void rows_bf16_lam(uint16_t* y, int n, int ld, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.on || slot < 1 || slot > p.n_slots || p.slots[slot - 1].s[L][0] == 0.f || p.slots[slot - 1].Z[L] || n <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) a.Q[i] = p.slots[i].Q[L], a.R[i] = p.slots[i].R[L], a.s[i] = p.slots[i].s[L][0];
  k_rows<__nv_bfloat16><<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, a, nullptr, slot);
  CUDA_CHECK(cudaGetLastError());
}

void ffn_rows_bf16_lam(uint16_t* y, int n, int ld, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.on || !p.slot_ffn_all(slot, L) || n <= 0) return;
  RowsArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.Q[i] = p.slots[i].Q[L];
    a.R[i] = nullptr;
    a.s[i] = p.slots[i].ffn_all ? p.slots[i].s[L][1] : 0.f;
  }
  k_rows<__nv_bfloat16><<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, a, nullptr, slot);
  CUDA_CHECK(cudaGetLastError());
}

void steer_f32(float* y, int R, int ld, const Pack& p, int L, const ops::StepIn* in, cudaStream_t st, const uint8_t* yq, const uint8_t* ys) {
  if (!p.on || !p.any_steer(L) || R <= 0) return;
  SteerArg a{};
  a.n = p.n_slots;
  for (int i = 0; i < p.n_slots; ++i) {
    a.Q[i] = p.slots[i].Q[L], a.S[i] = p.slots[i].steer ? p.slots[i].S[L] : nullptr,
    a.s[i] = p.slots[i].steer ? p.slots[i].s[L][1] : 0.f;
  }
  attn::launch(k_steer, dim3(R), dim3(kThreads), 0, st, true, y, ld, yq, ys, a, in);
}

void steer_bf16_lam(uint16_t* y, int n, int ld, const uint8_t* yq, const uint8_t* ys, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (!p.on || !p.slot_steer(slot, L) || n <= 0) return;
  const Slot& sl = p.slots[slot - 1];
  k_steer_bf16<<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, yq, ys, sl.Q[L], sl.S[L], sl.s[L][1]);
  CUDA_CHECK(cudaGetLastError());
}

void shexp_dots(const Pack& p, int L, int M, const uint8_t* hq, size_t hq_row, const uint8_t* hs, size_t hs_row,
                cudaStream_t st, int slot) {
  if (M <= 0 || slot < 1 || slot > p.n_slots || !p.slots[slot - 1].G[L]) return;
  k_shexp_dots<<<M, kThreads, 0, st>>>(p.c_part, hq, hq_row, hs, hs_row, p.slots[slot - 1].G[L]);
  CUDA_CHECK(cudaGetLastError());
}

void shexp_apply_bf16(uint16_t* y, int n, int ld, int r0, int M, const Pack& p, int L, float ablit, cudaStream_t st) {
  const int slot = slot_of(ablit);
  if (n <= 0 || slot < 1 || slot > p.n_slots) return;
  const Slot& sl = p.slots[slot - 1];
  if (sl.s[L][1] == 0.f || !sl.Q[L]) return;
  const int Mp = (M + 1) & ~1;
  k_shexp_apply<<<n, kThreads, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y), ld, p.c_all, Mp, r0, sl.Q[L], sl.s[L][1]);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ablit
}  // namespace model
