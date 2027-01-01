// Live-row FP8 GEMV against the row GEMV; dead chunks are not read
#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {
constexpr int kM = 128, kK = 5120, kN = 128, kLive = 100;

template <class T>
T* up(const std::vector<T>& h) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
}  // namespace

int main() {
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  std::mt19937 rng(7);
  auto codes = [&](size_t n) {  // e4m3, exponent field 4..11: never NaN
    std::vector<uint8_t> h(n);
    for (auto& b : h) b = (uint8_t)((rng() & 0x80) | (4 + rng() % 8) << 3 | (rng() & 7));
    return h;
  };
  auto scales = [&](size_t n) {  // ue8m0, 2^-10 .. 2^-6
    std::vector<uint8_t> h(n);
    for (auto& b : h) b = (uint8_t)(117 + rng() % 5);
    return h;
  };
  const uint8_t *W = up(codes((size_t)kN * kK)), *S = up(scales((size_t)(kN / 32) * (kK / 32)));
  const uint8_t *xq = up(codes((size_t)kM * kK)), *xs = up(scales((size_t)kM * (kK / 32)));
  std::vector<uint16_t> zero((size_t)kM * kN, 0);
  uint16_t *a = up(zero), *b = up(zero);
  dsk::GemvCfg c{1, 1, 16};
  c.tiled = true;
  int* live = up(std::vector<int>{kLive});
  const dsk::Fp8Seg sa{W, S, reinterpret_cast<__nv_bfloat16*>(a), kN}, sb{W, S, reinterpret_cast<__nv_bfloat16*>(b), kN};
  dsk::gemv_fp8_rows(xq, xs, kM, &sa, 1, kK, c, st);
  dsk::gemv_fp8_rows_live(xq, xs, kM, &sb, 1, kK, c, live, st);
  std::vector<uint16_t> ha((size_t)kLive * kN), hb((size_t)kLive * kN);
  CUDA_CHECK(cudaMemcpyAsync(ha.data(), a, ha.size() * 2, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemcpyAsync(hb.data(), b, hb.size() * 2, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  // live rows of a later chunk
  bool later = true;
  for (int from : {16, 64, 96}) {
    uint16_t* d = up(zero);
    const dsk::Fp8Seg sd{W, S, reinterpret_cast<__nv_bfloat16*>(d + (size_t)from * kN), kN};
    dsk::gemv_fp8_rows_live(xq + (size_t)from * kK, xs + (size_t)from * (kK / 32), kM - from, &sd, 1, kK, c, live, st, from);
    std::vector<uint16_t> hd((size_t)(kLive - from) * kN);
    CUDA_CHECK(cudaMemcpyAsync(hd.data(), d + (size_t)from * kN, hd.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    later = later && std::memcmp(hd.data(), ha.data() + (size_t)from * kN, hd.size() * 2) == 0;
    CUDA_CHECK(cudaFree(d));
  }
  std::printf("%s a later chunk's rows that count equal the row GEMV's\n", later ? "ok  " : "FAIL");
  const bool same = std::memcmp(ha.data(), hb.data(), ha.size() * 2) == 0 && later;
  std::printf("%s %d rows of %d that count equal the row GEMV's\n", same ? "ok  " : "FAIL", kLive, kM);

  // at most kWideRows rows are one launch
  auto launches = [&](int M) {
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    dsk::gemv_fp8_rows_live(xq, xs, M, &sb, 1, kK, c, live, st);
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    size_t n = 0, kernels = 0;
    CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &n));
    for (cudaGraphNode_t v : nodes) {
      cudaGraphNodeType t;
      CUDA_CHECK(cudaGraphNodeGetType(v, &t));
      kernels += t == cudaGraphNodeTypeKernel;
    }
    CUDA_CHECK(cudaGraphDestroy(g));
    return kernels;
  };
  bool once = true;
  for (int M : {16, 96, 97, 128}) once = once && launches(M) == 1;
  std::printf("%s a call of up to %d rows is one launch (%zu for %d)\n", once ? "ok  " : "FAIL", kM, launches(kM), kM);

  // last: a fault leaves the context unusable
  CUdeviceptr nothing = 0;
  if (cuMemAddressReserve(&nothing, (size_t)32 << 20, 0, 0, 0) != CUDA_SUCCESS) die("rows_live_test: no address range");
  const dsk::Fp8Seg sn{reinterpret_cast<const uint8_t*>(nothing), S, reinterpret_cast<__nv_bfloat16*>(b), kN};
  const std::vector<int> none{0};
  CUDA_CHECK(cudaMemcpy(live, none.data(), 4, cudaMemcpyHostToDevice));
  dsk::gemv_fp8_rows_live(xq, xs, 64, &sn, 1, kK, c, live, st, 96);  // rows 96 .. 159 of the count, none live
  const cudaError_t e = cudaStreamSynchronize(st);
  std::printf("%s a chunk with no row that counts reads no weight (%s)\n", e == cudaSuccess ? "ok  " : "FAIL", cudaGetErrorString(e));
  std::fflush(stdout);
  _exit(!same || !once || e != cudaSuccess);
}
