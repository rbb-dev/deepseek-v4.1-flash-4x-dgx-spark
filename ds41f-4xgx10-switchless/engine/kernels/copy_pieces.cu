#include "kernels/copy_pieces.h"

#include <algorithm>

#include "common/check.h"
#include "kernels/common.cuh"

namespace dsk {
namespace {

constexpr int kParts = 512;               // parts a launch
constexpr size_t kPartBytes = 32 << 10;   // a part: one block's copy
constexpr int kThreads = 256;

struct Parts {
  uint64_t dst[kParts], src[kParts];
  uint32_t words[kParts];
};

__global__ void __launch_bounds__(kThreads) k_copy_parts(Parts p) {
  const int b = blockIdx.x;
  const uint4* s = reinterpret_cast<const uint4*>(p.src[b]);
  uint4* d = reinterpret_cast<uint4*>(p.dst[b]);
  const uint32_t n = p.words[b];
  for (uint32_t i = threadIdx.x; i < n; i += kThreads) d[i] = ldg_stream128(s + i);
  asm volatile("fence.acq_rel.gpu;" ::: "memory");  // ordered before dependents start
  pdl_launch_dependents();
}

}  // namespace

void CopyPieces::add(void* dst, const void* src, size_t bytes) {
  const uint64_t d = reinterpret_cast<uintptr_t>(dst), s = reinterpret_cast<uintptr_t>(src);
  if ((d | s | bytes) % 16) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st_));
    return;
  }
  for (size_t off = 0; off < bytes; off += kPartBytes) {
    dst_.push_back(d + off), src_.push_back(s + off);
    words_.push_back((uint32_t)(std::min(kPartBytes, bytes - off) / 16));
  }
}

void CopyPieces::run() {
  for (size_t at = 0; at < words_.size(); at += kParts) {
    const int n = (int)std::min<size_t>(kParts, words_.size() - at);
    Parts p{};
    std::copy_n(dst_.data() + at, n, p.dst);
    std::copy_n(src_.data() + at, n, p.src);
    std::copy_n(words_.data() + at, n, p.words);
    k_copy_parts<<<n, kThreads, 0, st_>>>(p);
    CUDA_CHECK(cudaGetLastError());
  }
  dst_.clear(), src_.clear(), words_.clear();
}

}  // namespace dsk
