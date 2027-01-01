// CopyPieces against one copy each, with timing
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "kernels/copy_pieces.h"

namespace {

struct Piece {
  size_t dst, src, bytes;
};
constexpr size_t kBytes = size_t(64) << 20;
cudaStream_t st;
uint8_t *a, *b, *c;
int fails = 0;

void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  fails += !ok;
}

// both ways into buffers of one pattern; the whole buffers compared
bool same(const std::vector<Piece>& v) {
  for (uint8_t* to : {b, c}) CUDA_CHECK(cudaMemsetAsync(to, 0xA5, kBytes, st));
  for (const Piece& p : v) CUDA_CHECK(cudaMemcpyAsync(b + p.dst, a + p.src, p.bytes, cudaMemcpyDeviceToDevice, st));
  dsk::CopyPieces cp(st);
  for (const Piece& p : v) cp.add(c + p.dst, a + p.src, p.bytes);
  cp.run();
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<uint8_t> hb(kBytes), hc(kBytes);
  CUDA_CHECK(cudaMemcpy(hb.data(), b, kBytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hc.data(), c, kBytes, cudaMemcpyDeviceToHost));
  return hb == hc;
}

void nodes(const std::vector<Piece>& v, size_t* kernels, size_t* copies) {
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  dsk::CopyPieces cp(st);
  for (const Piece& p : v) cp.add(c + p.dst, a + p.src, p.bytes);
  cp.run();
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  size_t n = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
  std::vector<cudaGraphNode_t> all(n);
  CUDA_CHECK(cudaGraphGetNodes(g, all.data(), &n));
  *kernels = *copies = 0;
  for (cudaGraphNode_t x : all) {
    cudaGraphNodeType t;
    CUDA_CHECK(cudaGraphNodeGetType(x, &t));
    *kernels += t == cudaGraphNodeTypeKernel;
    *copies += t == cudaGraphNodeTypeMemcpy;
  }
  CUDA_CHECK(cudaGraphDestroy(g));
}

// count pieces, each in a slot of its own in both buffers: offsets and sizes multiples of `unit`
std::vector<Piece> pieces(std::mt19937& rng, int count, size_t most, size_t unit) {
  std::vector<Piece> v;
  const size_t slot = kBytes / count;
  for (int i = 0; i < count; ++i) {
    const size_t cap = std::min(most, slot - 2 * unit), n = unit * (1 + rng() % (cap / unit));
    const size_t room = (slot - n) / unit;
    v.push_back({i * slot + unit * (rng() % room), i * slot + unit * (rng() % room), n});
  }
  return v;
}

}  // namespace

int main() {
  CUDA_CHECK(cudaStreamCreate(&st));
  CUDA_CHECK(cudaMalloc(&a, kBytes));
  CUDA_CHECK(cudaMalloc(&b, kBytes));
  CUDA_CHECK(cudaMalloc(&c, kBytes));
  std::mt19937 rng(7);
  std::vector<uint8_t> h(kBytes);
  for (auto& x : h) x = (uint8_t)rng();
  CUDA_CHECK(cudaMemcpy(a, h.data(), kBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());

  for (int k = 0; k < 3; ++k) check(same(pieces(rng, 200, 200000, 16)), "200 pieces of up to 200,000 bytes");
  std::vector<Piece> edge;
  size_t e = 0;
  for (size_t n : {16, 32768 - 16, 32768, 32768 + 16, 65536, 3 * 32768 + 48}) edge.push_back({e * 200000, e * 200000 + 64, n}), ++e;
  check(same(edge), "pieces at a part's edges");
  check(same(pieces(rng, 1500, 16384, 16)), "more parts than one launch takes");
  check(same(pieces(rng, 100, 4000, 8)), "pieces on 8-byte bounds");
  check(same(pieces(rng, 100, 999, 1)), "pieces on any byte");

  // the pieces of a window bookmark
  std::vector<Piece> mark;
  size_t at = 0;
  for (int L = 0; L < 43; ++L)
    for (size_t row : {size_t(512), size_t(16)})
      for (size_t n : {size_t(47), size_t(81)}) mark.push_back({at, at, n * row}), at += n * row;
  check(same(mark), "a window bookmark's pieces");
  size_t kernels = 0, copies = 0;
  nodes(mark, &kernels, &copies);
  std::printf("     %zu pieces: %zu kernels, %zu copies\n", mark.size(), kernels, copies);
  check(kernels == 1 && copies == 0, "a window bookmark's pieces are one kernel");

  for (int k = 0; k < 3; ++k)
    for (int one : {0, 1}) {
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto t0 = std::chrono::steady_clock::now();
      if (one) {
        dsk::CopyPieces cp(st);
        for (const Piece& p : mark) cp.add(c + p.dst, a + p.src, p.bytes);
        cp.run();
      } else {
        for (const Piece& p : mark) CUDA_CHECK(cudaMemcpyAsync(c + p.dst, a + p.src, p.bytes, cudaMemcpyDeviceToDevice, st));
      }
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      CUDA_CHECK(cudaStreamSynchronize(st));
      const double all = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      std::printf("     %s: queued in %.0f us, done after %.0f us\n", one ? "one kernel " : "a copy each", us, all);
    }
  std::printf("%d failed\n", fails);
  return fails != 0;
}
