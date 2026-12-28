// The 8-bit weights of a dense step, packed without loss (about 6.75 bits a weight) and unpacked by the thread that multiplies with them. After Aldrise's FP8H
// (aldrise-dsv41-spark-quant, include/v2_fp8h.cuh, Apache-2.0): a weight's sign and mantissa stay 4 bits; its exponent has a prefix code by the matrix's seven commonest
// exponents. Theirs too: the bits put in their places by a parallel deposit. Ours: the bytes lie as this engine's MMAs take them (the outputs are the
// unpacked kernel's bit for bit), every block of columns has a warp of its own whatever the slices of the sum are, and the variable part's words are handed round between the threads.
//
//   exponent's rank   0    1    2      3      4       5       6       other
//   (p1, p0)          00   01   10     10     11      11      11      11
//   b1                          0      1      0       0       1       1
//   b2                                        0       1       0       1     and 4 bits: the exponent itself
//
// A matrix [N][K], N % 8 == 0, K % 128 == 0, K <= 3584. Blocks of 8 rows x 128 columns. Lane l = 4 g + t of a block has row g's weights of the columns
// 32 j + off(t) + k, j 0..3, k 0..7, off(t) = 16 (t & 1) + 8 (t >> 1).
//   the data             all blocks' fixed parts, 768 bytes each, a row tile (8 rows) after the other: their places need no table, so their loads wait for nothing; then all variable parts, whole words each
//   fixed part           words [4 l + j]: weight (j, k)'s sign and mantissa in bits 4 (2 (k & 3) + (k >> 2)); words [128 + 2 l], [129 + 2 l]: p0, p1, weight (j, k) in bit 8 j + k
//   variable part        the b1 bits, lane after lane; the b2 bits; from the next multiple of 4 bits on the exponents of rank "other"
//   the table            [N / 8][8] words: [0] the first word of the row tile's variable parts, bytes 4.. its blocks' variable words (at most 193)
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "kernels/dsk.h"

namespace dsk {

constexpr int kZCols = 128, kZFixed = 768, kZMaxBlocks = 28, kZGuard = 128;  // guard: bytes behind the last variable part that may be read

struct Fp8z {
  const uint8_t* data = nullptr;
  const uint32_t* table = nullptr;
  uint32_t lut = 0;   // the seven exponents, rank r in bits 4 r
  uint32_t tail = 0;  // the variable parts' start in data, bytes
};
struct Fp8zPlan {  // what a matrix takes, before it is written
  int N = 0, K = 0;
  uint32_t lut = 0;
  std::vector<uint32_t> table;
  size_t bytes = 0;  // the data, the guard included; the table: table.size() * 4
};

// W: tiled as gemv_fp8's (tile_fp8). Both wait for st.
Fp8zPlan fp8z_plan(const uint8_t* W, int N, int K, cudaStream_t st);
Fp8z fp8z_write(const Fp8zPlan& p, const uint8_t* W, uint8_t* data, uint32_t* table, cudaStream_t st);
// Unpacked again, in gemv_fp8's tiles (the check after a load)
void fp8z_unpack(const Fp8z& z, int N, int K, uint8_t* W, cudaStream_t st);
size_t fp8z_check(const Fp8z& z, const uint8_t* W, int N, int K, cudaStream_t st);  // the words that do not come back as W's; waits for st

struct Fp8zSeg {
  Fp8z z;
  const uint8_t* S;
  __nv_bfloat16* y;
  int N;
};
// gemv_fp8_rs of at most 16 rows on packed weights: the same bits. at, sc: atile_fp8's. cfg.rs: warps a block; cfg.wk: the slices of the sum.
void gemv_fp8z_rs(const uint8_t* at, const uint8_t* sc, int M, const Fp8zSeg* seg, int nseg, int K, GemvCfg cfg, cudaStream_t st);
// gemv_fp8_rows with cfg.rs (the activation tile, then the call above)
void gemv_fp8z(const uint8_t* xq, const uint8_t* xs, int M, const Fp8zSeg* seg, int nseg, int K, GemvCfg cfg, cudaStream_t st);

}  // namespace dsk
