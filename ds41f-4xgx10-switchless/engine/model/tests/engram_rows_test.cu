// ops::engram_rows against engram_partial of every rank and engram_combine, on one GPU: the same bytes for rows of their own, shared rows and rows without one (an
// image's), a control that must differ, and the time of both.
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "model/config.h"
#include "model/ops.h"

using namespace model;
using ops::bf16;

int main() {
  constexpr int R = 4096, U = 2900;
  const size_t ld = (size_t)R * kEngramN, nx = (size_t)R * kHcDim;
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  std::mt19937 g(5);
  std::vector<uint16_t> hx(nx), hkv(kRanks * ld), hall(kRanks * ld), a(nx), b(nx);
  std::vector<float> hw((size_t)kHc * kDim);
  std::vector<int> row(R);
  for (int p = 0; p < R; ++p) row[p] = p % 97 == 5 ? -1 : (int)(g() % U);
  auto num = [&](int e) { return (uint16_t)((g() & 0x807f) | (uint32_t)(127 - e + (int)(g() % 9)) << 7); };  // magnitudes of 2^-e and up, both signs
  for (auto& v : hx) v = num(6);
  for (size_t i = 0; i < 64; ++i) hx[i * 131] = 0x8000;
  for (auto& v : hkv) v = num(8);
  for (auto& v : hw) v = (float)((int)(g() % 2001) - 1000) / 700.f;
  for (int r = 0; r < kRanks; ++r)
    for (int p = 0; p < R; ++p) std::memcpy(&hall[r * ld + (size_t)p * kEngramN], &hkv[r * ld + (size_t)(row[p] < 0 ? 0 : row[p]) * kEngramN], kEngramN * 2);
  bf16 *x, *y, *kv, *all;
  float* w;
  int* map;
  uint8_t* part;
  CUDA_CHECK(cudaMalloc(&x, nx * 2));
  CUDA_CHECK(cudaMalloc(&y, nx * 2));
  CUDA_CHECK(cudaMalloc(&kv, kRanks * ld * 2));
  CUDA_CHECK(cudaMalloc(&all, kRanks * ld * 2));
  CUDA_CHECK(cudaMalloc(&w, hw.size() * 4));
  CUDA_CHECK(cudaMalloc(&part, (size_t)kRanks * R * kEngramPartBytes));
  CUDA_CHECK(cudaMallocHost(&map, R * 4));
  std::memcpy(map, row.data(), R * 4);
  CUDA_CHECK(cudaMemcpy(kv, hkv.data(), kRanks * ld * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(all, hall.data(), kRanks * ld * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
  cudaEvent_t e[3];
  for (auto& v : e) CUDA_CHECK(cudaEventCreate(&v));
  float ms[2] = {1e9f, 1e9f};
  for (int k = 0; k < 6; ++k) {
    CUDA_CHECK(cudaMemcpy(x, hx.data(), nx * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(y, hx.data(), nx * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e[0], st));
    for (int r = 0; r < kRanks; ++r) ops::engram_partial(x, all + r * ld, w, r, R, part + (size_t)r * R * kEngramPartBytes, st);
    for (int p = 0; p < R; ++p)
      if (row[p] < 0 && k == 0)
        for (int r = 0; r < kRanks; ++r) CUDA_CHECK(cudaMemsetAsync(part + ((size_t)r * R + p) * kEngramPartBytes + 32, 0, (size_t)kEngramSeg * 2, st));
    ops::engram_combine(x, part, R, x, st);
    CUDA_CHECK(cudaEventRecord(e[1], st));
    ops::engram_rows(y, kv, ld, w, map, R, st);
    CUDA_CHECK(cudaEventRecord(e[2], st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (k == 0) {
      CUDA_CHECK(cudaMemcpy(a.data(), x, nx * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b.data(), y, nx * 2, cudaMemcpyDeviceToHost));
      continue;
    }
    for (int i = 0; i < 2; ++i) {
      float t;
      CUDA_CHECK(cudaEventElapsedTime(&t, e[i], e[i + 1]));
      ms[i] = std::min(ms[i], t);
    }
  }
  size_t bad = 0, moved = 0;
  for (size_t i = 0; i < nx; ++i) bad += a[i] != b[i], moved += a[i] != hx[i];
  map[0] = row[0] == 1 ? 2 : 1;  // control: one row takes another's
  CUDA_CHECK(cudaMemcpy(y, hx.data(), nx * 2, cudaMemcpyHostToDevice));
  ops::engram_rows(y, kv, ld, w, map, R, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(b.data(), y, nx * 2, cudaMemcpyDeviceToHost));
  size_t off = 0;
  for (size_t i = 0; i < nx; ++i) off += a[i] != b[i];
  const bool ok = bad == 0 && moved > nx / 2 && off > 0 && off <= kHcDim;
  std::printf("engram_rows_test: %d rows from %d: %zu of %zu numbers differ, %zu moved, control %zu; %.2f ms in %d launches, %.2f ms in one: %s\n", R, U, bad, nx, moved, off, ms[0],
              kRanks + 1, ms[1], ok ? "ok" : "FAILED");
  return !ok;
}
