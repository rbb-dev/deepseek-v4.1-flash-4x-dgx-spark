// Device-to-device copies of disjoint pieces as one kernel, in stream order.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace dsk {

class CopyPieces {
 public:
  explicit CopyPieces(cudaStream_t st) : st_(st) {}
  // 16-byte aligned pieces wait for run(), others copy at once
  void add(void* dst, const void* src, size_t bytes);
  void run();

 private:
  cudaStream_t st_;
  std::vector<uint64_t> dst_, src_;  // the parts
  std::vector<uint32_t> words_;      // 16-byte words a part
};

}  // namespace dsk
