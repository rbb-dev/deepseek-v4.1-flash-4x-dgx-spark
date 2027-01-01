// Stand-ins for the CUDA headers, to compile server/cmd.cpp
// without a GPU (lend_ride_test.cpp)
#pragma once
#include <cstddef>
#include <cstdint>
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
struct float2 {
  float x, y;
};
struct float4 {
  float x, y, z, w;
};
struct dim3 {
  unsigned x = 1, y = 1, z = 1;
};
enum cudaError_t { cudaSuccess = 0 };
using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaGraphExec_t = void*;
using cudaGraphDeviceNode_t = void*;
inline const char* cudaGetErrorString(cudaError_t) { return "stub"; }
