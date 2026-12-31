// The experts' calls, for gemv_fills.sh
//   moe_fills rows|prefill ROWS [EXPERTS]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"
#include "server/served.h"

namespace {
constexpr int kD = 5120, kInter = 576, kCalls = 6;
__global__ void k_noise(uint32_t* p, size_t n, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 31, x *= 0xBF58476D1CE4E5B9ull, x ^= x >> 29;
    p[i] = ((uint32_t)(x >> 16) & mask) + add;
  }
}
__global__ void k_touch(const uint4* p, size_t n, uint32_t* out) {
  uint32_t a = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a ^= __ldcg(p + i).x;
  if (a == 0x12345678u) *out = a;
}
template <class T>
T* noise(size_t n, uint32_t mask, uint32_t add) {
  uint8_t* p;
  const size_t b = (n * sizeof(T) + 511) & ~(size_t)255;
  CUDA_CHECK(cudaMalloc(&p, b));
  k_noise<<<4096, 256>>>(reinterpret_cast<uint32_t*>(p), b / 4, mask, add);
  CUDA_CHECK(cudaGetLastError());
  return reinterpret_cast<T*>(p);
}
}  // namespace

int main(int argc, char** argv) {
  const bool pf = argc > 1 && !std::strcmp(argv[1], "prefill");
  const int M = argc > 2 ? std::atoi(argv[2]) : 0, E = 384, N = argc > 3 ? std::atoi(argv[3]) : E;  // N: the experts the rows choose from
  if (argc < 3 || (!pf && std::strcmp(argv[1], "rows")) || M < 1 || N < 6 || N > E) die("moe_fills rows|prefill ROWS [EXPERTS]");
  served::env_for(true, [](const char* name, const char* value) { setenv(name, value, 0); });
  dsk::moe_hand_init();
  const size_t w13 = (size_t)kInter * kD / 2, s13 = (size_t)kInter * kD / 32, w2 = w13, s2 = s13;
  dsk::MoeWeights w{};
  w.w1 = noise<uint8_t>(E * w13, ~0u, 0), w.w3 = noise<uint8_t>(E * w13, ~0u, 0), w.w2 = noise<uint8_t>(E * w2, ~0u, 0);
  uint8_t *a1 = noise<uint8_t>(E * s13, 0x01010101u, 0x78787878u), *a3 = noise<uint8_t>(E * s13, 0x01010101u, 0x78787878u), *a2 = noise<uint8_t>(E * s2, 0x01010101u, 0x78787878u);
  w.s1 = a1, w.s3 = a3, w.s2 = a2;
  const size_t nc13 = dsk::scale_code_words(E, kInter, kD / 32), nc2 = dsk::scale_code_words(E, kD, kInter / 32);
  uint32_t* c = noise<uint32_t>(2 * nc13 + nc2, 0, 0);
  dsk::ScaleCode code[3];
  for (int i = 0; i < 3; ++i) {
    int b = 0;
    dsk::scale_code(i == 0 ? a1 : i == 1 ? a3 : a2, E, i < 2 ? kInter : kD, i < 2 ? kD / 32 : kInter / 32, c + i * nc13, &b, 0);
    code[i].code = c + i * nc13, code[i].base4 = (uint32_t)b * 0x01010101u;
  }
  w.c1 = code[0], w.c3 = code[1], w.c2 = code[2];
  w.sh_w1 = noise<uint8_t>((size_t)kInter * kD, 0xBFBFBFBFu, 0), w.sh_w3 = noise<uint8_t>((size_t)kInter * kD, 0xBFBFBFBFu, 0), w.sh_w2 = noise<uint8_t>((size_t)kD * kInter, 0xBFBFBFBFu, 0);
  w.sh_s1 = noise<uint8_t>(18 * 160, 0x03030303u, 0x76767676u), w.sh_s3 = noise<uint8_t>(18 * 160, 0x03030303u, 0x76767676u), w.sh_s2 = noise<uint8_t>(18 * 160, 0x03030303u, 0x76767676u);
  uint8_t *xq = noise<uint8_t>((size_t)M * kD, 0xBFBFBFBFu, 0), *xs = noise<uint8_t>((size_t)M * kD / 32, 0x03030303u, 0x76767676u);
  std::mt19937 g(5);
  std::vector<int> id((size_t)M * 6), n(E, 0);
  std::vector<float> wt((size_t)M * 6, 0.2f);
  for (int r = 0; r < M; ++r) {
    std::vector<int> p;
    while (p.size() < 6) {
      const double u = std::uniform_real_distribution<>(0, 1)(g);
      const int e = std::min(N - 1, (int)(N * u * u));
      if (std::find(p.begin(), p.end(), e) == p.end()) p.push_back(e), ++n[e];
    }
    std::copy(p.begin(), p.end(), id.begin() + (size_t)r * 6);
  }
  int un = 0, big = 0, most = 0;
  for (int e = 0; e < E; ++e) un += n[e] > 0, big += n[e] > 32, most = std::max(most, n[e]);
  int* idx = noise<int>((size_t)M * 6, 0, 0);
  float *wts = noise<float>((size_t)M * 6, 0, 0), *y = noise<float>((size_t)M * kD, 0, 0);
  CUDA_CHECK(cudaMemcpy(idx, id.data(), id.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(wts, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice));
  uint8_t *ws = noise<uint8_t>(std::max(dsk::moe_rows_workspace_bytes(), pf ? dsk::moe_prefill_workspace_bytes(M, E) : 0), 0, 0), *evict = noise<uint8_t>((size_t)64 << 20, 0, 0);
  uint32_t* sink = noise<uint32_t>(1, 0, 0);
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  const double up = 2.0 * w13 * un + 8.0 * nc13 / E * un + 2.0 * kInter * kD, down = (double)w2 * un + 4.0 * nc2 / E * un + (double)kInter * kD;
  std::printf("%s, %d rows: %d calls, each needs %.0f KB (up %.0f, down %.0f): %d experts and the shared one, %d of more than 32 rows, the most %d\n", argv[1], M, kCalls,
              (up + down) / 1e3, up / 1e3, down / 1e3, un, big, most);
  std::vector<float> t;
  for (int i = 0; i < kCalls; ++i) {
    k_touch<<<4096, 256, 0, st>>>(reinterpret_cast<const uint4*>(evict), ((size_t)64 << 20) / 16, sink);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaEventRecord(e0, st));
    if (pf) dsk::moe_prefill(xq, xs, M, idx, wts, E, w, ws, y, st);
    else dsk::moe_rows(xq, xs, M, idx, wts, w, ws, y, st);
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  std::printf("a call %.3f ms (median)\n", t[t.size() / 2]);
  return 0;
}
