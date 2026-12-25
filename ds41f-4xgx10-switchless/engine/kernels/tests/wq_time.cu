// The attention side's FP8 projections at a few rows, on one GB10: microseconds a call of the kernels as served and of the slice-serial kernel with several block
// sizes, the weights cold and in the L2, and whether the outputs are the same bits.   wq_time [ROWS,ROWS,..]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

constexpr int kSets = 24, kR = 64;
__global__ void k_noise(uint32_t* p, size_t n, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 31, x *= 0xBF58476D1CE4E5B9ull, x ^= x >> 29;
    p[i] = ((uint32_t)(x >> 16) & mask) + add;
  }
}
__global__ void k_touch(const uint4* p, size_t n, uint32_t* out) {  // the bytes into the L2
  uint32_t a = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a ^= __ldcg(p + i).x;
  if (a == 0x12345678u) *out = a;
}
uint8_t* noise(size_t bytes, uint32_t mask, uint32_t add) {
  uint8_t* p;
  CUDA_CHECK(cudaMalloc(&p, (bytes + 255) & ~(size_t)255));
  k_noise<<<4096, 256>>>(reinterpret_cast<uint32_t*>(p), (bytes + 3) / 4, mask, add);
  CUDA_CHECK(cudaGetLastError());
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::vector<int> rows = {1, 2, 4, 8, 12, 16, 24, 32, 48};
  if (argc > 1) {
    rows.clear();
    for (char* p = strtok(argv[1], ","); p; p = strtok(nullptr, ",")) rows.push_back(atoi(p));
  }
  struct Shape {
    const char* name;
    int K, wk, n;
    int N[2];
  };
  const Shape shapes[] = {{"wq_b", 1280, 8, 1, {8192, 0}}, {"wq_b + the indexer's", 1280, 8, 2, {8192, 4096}}, {"wo_b", 2048, 16, 1, {5120, 0}}, {"wq_a + wkv", 5120, 8, 2, {320, 128}}};
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  uint32_t* sink;
  CUDA_CHECK(cudaMalloc(&sink, 4));
  uint8_t* evict = noise((size_t)64 << 20, 0, 0);
  int fails = 0;
  for (const Shape& s : shapes) {
    const size_t wb = (size_t)(s.N[0] + s.N[1]) * s.K, sb = (size_t)(s.N[0] + s.N[1]) / 32 * (s.K / 32);
    uint8_t *W = noise(wb * kSets, 0xBFBFBFBFu, 0x40404040u & 0), *S = noise(sb * kSets, 0x03030303u, 0x76767676u);
    uint8_t *xq = noise((size_t)kR * s.K, 0xBFBFBFBFu, 0), *xs = noise((size_t)kR * s.K / 32, 0x03030303u, 0x76767676u);
    uint8_t *at = noise(dsk::atile_bytes(s.K, 8), 0, 0), *sc = noise(dsk::atile_scale_bytes(s.K), 0, 0);
    std::vector<__nv_bfloat16*> y(2);
    for (auto& p : y) p = reinterpret_cast<__nv_bfloat16*>(noise((size_t)kR * (s.N[0] + s.N[1]) * 2, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const int M : rows) {
      if (M > kR) continue;
      std::vector<uint8_t> ref;
      auto call = [&](int form, int set, __nv_bfloat16* out) {  // form 0: as served, else the slice-serial kernel with so many warps a block
        dsk::Fp8Seg seg[2] = {{W + wb * set, S + sb * set, out, s.N[0]}, {W + wb * set + (size_t)s.N[0] * s.K, S + sb * set + (size_t)s.N[0] / 32 * (s.K / 32), out + (size_t)kR * s.N[0], s.N[1]}};
        dsk::GemvCfg c{1, 1, s.wk};
        c.tiled = true;
        if (form) {
          c.rs = form;
          dsk::atile_fp8(xq, xs, M, s.K, at, sc, true, st);
          dsk::gemv_fp8_rs(at, sc, M, seg, s.n, s.K, c, st);
        } else if (M <= 16) {
          dsk::gemv_fp8_multi(xq, xs, M, seg, s.n, s.K, c, st);
        } else {
          c.rs = 16;
          dsk::gemv_fp8_rows(xq, xs, M, seg, s.n, s.K, c, st);
        }
      };
      std::printf("%-21s rows %2d:", s.name, M);
      for (const int form : {0, 4, 8, 16}) {
        double us[2];
        for (int hot = 0; hot < 2; ++hot) {
          std::vector<double> t;
          for (int set = 0; set < kSets; ++set) {
            k_touch<<<4096, 256, 0, st>>>(reinterpret_cast<const uint4*>(evict), ((size_t)64 << 20) / 16, sink);
            if (hot) k_touch<<<1024, 256, 0, st>>>(reinterpret_cast<const uint4*>(W + wb * set), wb / 16, sink);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaEventRecord(e0, st));
            call(form, set, y[form ? 1 : 0]);
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(1e3 * ms);
          }
          std::sort(t.begin(), t.end()), us[hot] = t[t.size() / 2];
        }
        std::vector<uint8_t> h((size_t)kR * (s.N[0] + s.N[1]) * 2);
        CUDA_CHECK(cudaMemcpy(h.data(), y[form ? 1 : 0], h.size(), cudaMemcpyDeviceToHost));
        bool same = true;
        if (!form) ref = h;
        else
          for (int g = 0; g < s.n; ++g) {
            const size_t at0 = g ? (size_t)kR * s.N[0] * 2 : 0;
            same = same && !std::memcmp(h.data() + at0, ref.data() + at0, (size_t)M * s.N[g] * 2);
          }
        fails += !same;
        std::printf("  %s%d %.0f / %.0f%s", form ? "w" : "served", form, us[0], us[1], same ? "" : " DIFFERENT BITS");
      }
      std::printf("\n");
    }
  }
  std::printf("wq_time: cold / in the L2, us a call; %d with other bits\n", fails);
  return fails ? 1 : 0;
}
