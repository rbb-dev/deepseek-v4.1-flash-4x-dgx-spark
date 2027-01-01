// Head output with several rows a pass against one, bit for bit
//   head_rows_test: exit 0 when equal and the control differs
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "kernels/dsk.h"
#include "model/config.h"

namespace {

constexpr int kN = model::kVocabPart, kK = 5120, kRows = 16;
constexpr float kEps = 1e-6f;

__global__ void k_fill(__nv_bfloat16* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t x = (uint32_t)i * 2654435761u ^ seed;
    x ^= x >> 15, x *= 0x2c1b3ce5u, x ^= x >> 12, x *= 0x297a2d39u, x ^= x >> 15;
    p[i] = __float2bfloat16(((float)(x & 0xFFFF) - 32768.f) / 16384.f);
  }
}

__nv_bfloat16* filled(size_t n, uint32_t seed) {
  __nv_bfloat16* p;
  CUDA_CHECK(cudaMalloc(&p, n * 2));
  k_fill<<<2048, 256>>>(p, n, seed);
  CUDA_CHECK(cudaGetLastError());
  return p;
}

}  // namespace

int main() {
  const __nv_bfloat16 *head = filled((size_t)kN * kK, 1), *x = filled((size_t)kRows * kK, 2), *norm = filled(kK, 3);
  size_t bytes = 0;
  int raw = 0;
  const uint8_t* coded = dsk::bf16x_encode(reinterpret_cast<const uint8_t*>(head), kN, kK, &bytes, &raw, 0);
  if (dsk::bf16x_check(coded, reinterpret_cast<const uint8_t*>(head), kN, kK, 0)) die("head_rows_test: the coded head does not decode");
  float* y;
  CUDA_CHECK(cudaMalloc(&y, (size_t)kRows * kN * 4));
  const dsk::GemvCfg cfg{2, 1, 16};  // the model's chead
  int bad = 0;
  for (int form = 0; form < 2; ++form) {
    const auto run = [&](int m, int first) {  // the rows in passes of m, from row `first` on
      std::vector<float> out((size_t)kRows * kN);
      CUDA_CHECK(cudaMemset(y, 0xFF, (size_t)kRows * kN * 4));
      for (int r = first; r < kRows; r += m) {
        const int n = m < kRows - r ? m : kRows - r;
        if (form == 0)
          dsk::gemv_bf16x_norm(x + (size_t)r * kK, norm, kEps, n, coded, kN, kK, y + (size_t)(r - first) * kN, nullptr, cfg, 0);
        else
          dsk::gemv_bf16_norm(x + (size_t)r * kK, norm, kEps, n, reinterpret_cast<const uint8_t*>(head), kN, kK, y + (size_t)(r - first) * kN, nullptr, cfg, 0);
      }
      CUDA_CHECK(cudaMemcpy(out.data(), y, (size_t)kRows * kN * 4, cudaMemcpyDeviceToHost));
      return out;
    };
    const char* const name = form == 0 ? "coded head" : "raw head";
    const std::vector<float> own = run(1, 0);
    const std::vector<float> moved = run(1, 1);  // the control: every row against the next one's
    const bool control = std::memcmp(own.data(), moved.data(), (size_t)(kRows - 1) * kN * 4) != 0;
    std::printf("%s: the control (each row against the next row's) %s\n", name, control ? "differs" : "IS EQUAL: the comparison is blind");
    bad += !control;
    for (const int m : {2, 3, 4, 5, 6, 7, 8, 16}) {
      const std::vector<float> got = run(m, 0);
      size_t diff = 0;
      for (size_t i = 0; i < own.size(); ++i) diff += std::memcmp(&own[i], &got[i], 4) != 0;
      std::printf("%s: passes of %2d rows against one row at a time: %s (%zu of %zu values differ)\n", name, m, diff ? "DIFFER" : "equal", diff, own.size());
      if (m <= 8) bad += diff != 0;
    }
  }
  std::printf("%s\n", bad ? "FAIL" : "pass: a group may run the head in passes of up to 8 rows");
  return bad != 0;
}
