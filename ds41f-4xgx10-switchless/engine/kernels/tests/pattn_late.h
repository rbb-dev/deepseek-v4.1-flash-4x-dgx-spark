// sparse_attn_p with the early fp4 key load off (kEarlyFp4 = false in prefill_attn.cu): the same file compiled a second
// time for test_pattn and bench_pattn only, with cmake -DDSK_PATTN_LATE=ON (CMakeLists.txt, dsk_pattn_late). Same
// arguments as sparse_attn_p. Without the option nothing is compiled in: kPattnLate is false and the entry does nothing.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "attn/attn.h"

namespace dsk {
#ifdef DSK_PATTN_LATE
constexpr bool kPattnLate = true;
void sparse_attn_p_late(const uint16_t* q_pre, const int* pos, int rows, attn::Rope table, attn::Window win,
                        attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint8_t* oq, uint8_t* os,
                        cudaStream_t s, int win_lo);
bool sparse_attn_p_late_setting();  // the second object's kEarlyFp4: false
#else
constexpr bool kPattnLate = false;
inline void sparse_attn_p_late(const uint16_t*, const int*, int, attn::Rope, attn::Window, attn::Compressed, const int*,
                               int, const float*, uint8_t*, uint8_t*, cudaStream_t, int) {}
inline bool sparse_attn_p_late_setting() { return false; }
#endif
}  // namespace dsk
