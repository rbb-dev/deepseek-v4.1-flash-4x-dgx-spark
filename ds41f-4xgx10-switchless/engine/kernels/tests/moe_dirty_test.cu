// The large steps' expert pair behind modified lines in the L2: its time and its bits. Random weights and picks.
//   moe_dirty_test       exit 0: passed
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

constexpr int kD = 5120, kI = 576, kE = 384, R = 24, kCalls = 200;
constexpr size_t kDirty = 8u << 20, kClear = 64u << 20;
constexpr double kLimitUs = 20;

__global__ void k_fill(uint8_t* p, size_t n, uint32_t seed, int e4m3) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t x = (uint32_t)i * 2654435761u ^ seed;
    x ^= x >> 15, x *= 0x2c1b3ce5u, x ^= x >> 12, x *= 0x297a2d39u, x ^= x >> 15;
    if (e4m3) x &= 0xF7F7F7F7u;  // no NaN
    reinterpret_cast<uint32_t*>(p)[i] = x;
  }
}

// leaves the L2 full of clean lines
__global__ void k_touch(const uint4* p, size_t n, uint32_t* sink) {
  uint32_t x = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = __ldg(p + i);
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (x == 0x5eed5eedu) sink[0] = 1;
}

__global__ void k_dirty(uint4* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = make_uint4((uint32_t)i, (uint32_t)i, (uint32_t)i, (uint32_t)i);
}

template <class T>
T* dev(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

uint8_t* filled(size_t n, uint32_t seed, bool e4m3 = false) {
  uint8_t* p = dev<uint8_t>(n);
  k_fill<<<1024, 256>>>(p, n, seed, e4m3);
  CUDA_CHECK(cudaGetLastError());
  return p;
}

// scales of [n][per] bytes in groups of 32: two neighbouring codes, one group in 50 with a third (the engine's experts)
const uint8_t* scales(size_t bytes, uint32_t seed) {
  std::vector<uint8_t> h(bytes);
  uint32_t r = seed;
  auto rnd = [&] { return (r = r * 1664525u + 1013904223u) >> 8; };
  for (size_t g = 0; g + 32 <= bytes; g += 32) {
    for (int i = 0; i < 32; ++i) h[g + i] = rnd() % 5 < 3 ? 120 : 121;
    if (rnd() % 50 == 0) h[g + rnd() % 32] = (uint8_t)(116 + rnd() % 4 + (rnd() & 1) * 6);
  }
  uint8_t* p = dev<uint8_t>(bytes);
  CUDA_CHECK(cudaMemcpy(p, h.data(), bytes, cudaMemcpyHostToDevice));
  return p;
}

dsk::MoeWeights pool() {
  dsk::MoeWeights w{};
  const size_t w4 = (size_t)kI * kD / 2, s13 = (size_t)kI * kD / 32, s2 = (size_t)kD * kI / 32, sh = (size_t)kI * kD;
  w.w1 = filled(kE * w4, 1), w.w3 = filled(kE * w4, 2), w.w2 = filled(kE * w4, 3);
  w.s1 = scales(kE * s13, 11), w.s3 = scales(kE * s13, 12), w.s2 = scales(kE * s2, 13);
  w.sh_w1 = filled(sh, 4, true), w.sh_w3 = filled(sh, 5, true), w.sh_w2 = filled(sh, 6, true);
  w.sh_s1 = scales(s13, 14), w.sh_s3 = scales(s13, 15), w.sh_s2 = scales(s2, 16);
  const size_t n13 = dsk::scale_code_words(kE, kI, kD / 32), n2 = dsk::scale_code_words(kE, kD, kI / 32);
  uint32_t* code = dev<uint32_t>(2 * n13 + n2);
  int b1, b3, b2;
  dsk::scale_code(w.s1, kE, kI, kD / 32, code, &b1, 0);
  dsk::scale_code(w.s3, kE, kI, kD / 32, code + n13, &b3, 0);
  dsk::scale_code(w.s2, kE, kD, kI / 32, code + 2 * n13, &b2, 0);
  w.c1 = {code, (uint32_t)b1 * 0x01010101u};
  w.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
  w.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
  return w;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  dsk::set_moe_down_async(1), dsk::set_moe_down_nch(4), dsk::set_moe_down_f(3), dsk::set_moe_up_form(3), dsk::set_moe_hand(true);
  const dsk::MoeWeights w = pool();
  uint8_t *ws = dev<uint8_t>(dsk::moe_rows_workspace_bytes()), *dq = dev<uint8_t>((size_t)R * kD), *dqs = dev<uint8_t>((size_t)R * kD / 32);
  float *y = dev<float>((size_t)R * kD), *wts = dev<float>((size_t)R * 6);
  int* idx = dev<int>((size_t)R * 6);
  uint8_t *touched = dev<uint8_t>(kClear), *dirty = dev<uint8_t>(kDirty);
  CUDA_CHECK(cudaMemset(touched, 1, kClear));
  uint32_t* sink = dev<uint32_t>(1);
  {
    std::vector<uint16_t> x((size_t)R * kD);  // bf16 in about [-2, 2]
    uint32_t r = 7;
    for (auto& v : x) r = r * 1664525u + 1013904223u, v = (uint16_t)(0x3c00 + (r >> 9 & 0x03FF) + (r & 0x8000));
    auto* dx = dev<__nv_bfloat16>(x.size());
    CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    dsk::act_quant(dx, R, kD, dq, dqs, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dx));
  }
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<double> t[2];
  std::vector<float> got[2];
  got[0].resize((size_t)R * kD), got[1].resize((size_t)R * kD);
  size_t differ = 0;
  uint32_t r = 99;
  for (int call = 0; call < kCalls; ++call) {
    std::vector<int> hi((size_t)R * 6);
    std::vector<float> hw((size_t)R * 6);
    for (int m = 0; m < R; ++m) {
      float sum = 0;
      for (int k = 0; k < 6; ++k) {
        bool again = true;
        while (again) {
          r = r * 1664525u + 1013904223u, hi[m * 6 + k] = (int)((r >> 8) % kE);
          again = false;
          for (int j = 0; j < k; ++j) again |= hi[m * 6 + j] == hi[m * 6 + k];
        }
        r = r * 1664525u + 1013904223u, sum += hw[m * 6 + k] = 0.1f + (float)(r >> 8) / 16777216.f;
      }
      for (int k = 0; k < 6; ++k) hw[m * 6 + k] /= sum;
    }
    CUDA_CHECK(cudaMemcpy(idx, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wts, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    for (int q = 0; q < 2; ++q) {
      const int mod = (q + call) & 1;  // each first in turn
      CUDA_CHECK(cudaMemsetAsync(y, 0xFF, (size_t)R * kD * 4, st));
      k_touch<<<1024, 256, 0, st>>>(reinterpret_cast<const uint4*>(touched), kClear / 16, sink);
      if (mod) k_dirty<<<512, 256, 0, st>>>(reinterpret_cast<uint4*>(dirty), kDirty / 16);
      CUDA_CHECK(cudaEventRecord(e0, st));
      dsk::moe_rows(dq, dqs, R, idx, wts, w, ws, y, st, 0, 7);
      CUDA_CHECK(cudaEventRecord(e1, st));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      t[mod].push_back(1e3 * ms);
      CUDA_CHECK(cudaMemcpy(got[mod].data(), y, (size_t)R * kD * 4, cudaMemcpyDeviceToHost));
    }
    differ += std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) != 0;
  }
  std::vector<double> d(kCalls);
  for (int i = 0; i < kCalls; ++i) d[i] = t[1][i] - t[0][i];
  const double more = median(d);
  const bool ok = more < kLimitUs && !differ && dsk::moe_hand_zero();
  std::printf("24 rows, %d calls: clean L2 %.1f us, behind 8 MB of modified lines %.1f us, %+.1f us a call (limit %.0f); outputs %s; %s\n", kCalls,
              median(t[0]), median(t[1]), more, kLimitUs, differ ? "DIFFER" : "bits equal", ok ? "passed" : "FAILED");
  return ok ? 0 : 1;
}
