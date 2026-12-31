// The compressor of the kv-source layers: projections, pooling, norm, and the two things each
// completed entry produces (an index key for the indexer and an fp4 KV entry for attention).
#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/compressor.cuh"
#include "common/check.h"

namespace attn {
namespace {

// One 128-thread CTA per row (compressor.cuh emit_row), into the row's session's state.
__global__ void __launch_bounds__(128) emit_kernel(const float* kv, const float* score, const int* pos, int rows,
                                                   CompressorWeights w, CompressorCarry carry, Rope table,
                                                   Compressed ckv, IndexKeys ik, uint16_t* dbg_latent, int dbg_base,
                                                   const int* nrows, int row_base) {
  const int r = blockIdx.x;
  if (!(nrows && r >= *nrows - row_base))  // wide64: a pad row
    emit_row(r, r > 0 && same_session(carry.slot, r - 1, r), kv, score, pos, w, carry_at(carry, r), table, rope_off(table, r),
             ckv_at(ckv, r), ik_at(ik, r), dbg_latent, dbg_base);
  pdl_done();
}

// keep the last (up to) 16 rows' ratio-2 projections, by position; with session slots each session's last 16 (a block a row)
__global__ void carry_kernel(const float* kv, const float* score, const int* pos, int rows, CompressorCarry carry,
                             const int* nrows, int row_base) {
  if (nrows) rows = min(rows, *nrows - row_base);  // wide64: the real rows only (the last 16 of them)
  int r = rows - 1 - blockIdx.x;
  if (r >= 0 && !(carry.slot && r + 16 < rows && same_session(carry.slot, r, r + 16)))  // a session's rows are consecutive: row r + 16 takes this slot
    carry_row(r, kv, score, pos, carry_at(carry, r));
  pdl_done();
}

// Entries e0 .. e0 + n - 1 of a pool out of or into one piece [n][256] kv, [n][32] sc, [n][64] key, [n][4] key scale
constexpr int kEntryWords = kCompEntryBytes / 4;
template <bool PACK>
__global__ void __launch_bounds__(256) piece_kernel(Compressed ckv, IndexKeys ik, uint32_t e0, int n, uint32_t* piece) {
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n * kEntryWords; i += gridDim.x * 256) {
    const int e = i / kEntryWords, w = i % kEntryWords;
    const uint32_t en = e0 + e;
    uint8_t* pool;
    size_t at;
    if (w < 64) pool = ckv.kv + pool_ent(ckv.list, en) * 256 + w * 4, at = (size_t)e * 64 + w;
    else if (w < 72) pool = ckv.sc + pool_ent(ckv.list, en) * 32 + (w - 64) * 4, at = (size_t)n * 64 + e * 8 + (w - 64);
    else if (w < 88) pool = ik.k + pool_ent(ik.list, en) * 64 + (w - 72) * 4, at = (size_t)n * 72 + e * 16 + (w - 72);
    else pool = ik.sc + pool_ent(ik.list, en) * 4, at = (size_t)n * 88 + e;
    if constexpr (PACK) piece[at] = *reinterpret_cast<const uint32_t*>(pool);
    else *reinterpret_cast<uint32_t*>(pool) = piece[at];
  }
}

}  // namespace

void compressor_piece(const Compressed& ckv, const IndexKeys& ik, uint32_t e0, int n, void* piece, bool pack, cudaStream_t s) {
  if (n <= 0) return;
  if (ckv.slot || ik.slot || n % 4) die("compressor_piece: %d entries, or session slots", n);
  if (pack) piece_kernel<true><<<48, 256, 0, s>>>(ckv, ik, e0, n, static_cast<uint32_t*>(piece));
  else piece_kernel<false><<<48, 256, 0, s>>>(ckv, ik, e0, n, static_cast<uint32_t*>(piece));
  CUDA_CHECK(cudaGetLastError());
}
void compressor_carry(const float* kv, const float* score, const int* pos, int rows, const CompressorCarry& carry, cudaStream_t s, const int* nrows) {
  carry_kernel<<<carry.slot || rows < 16 ? rows : 16, 128, 0, s>>>(kv, score, pos, rows, carry, nrows, 0);
  CUDA_CHECK(cudaGetLastError());
}

void compressor_project(const uint16_t* x, const CompressorWeights& w, float* kv, float* score, int rows,
                        cudaStream_t s) {
  gemv_bf16(x, rows, kDim, w.wkv, w.wgate, kHead, w.ratio > 1 ? 2 * kHead : kHead, kv, score, w.ratio == 1, s);
}

void compressor_emit(const float* kv, const float* score, const int* pos, int rows, const CompressorWeights& w,
                     CompressorCarry carry, Rope table, Compressed ckv, IndexKeys ik,
                     uint16_t* debug_latent, int debug_base, cudaStream_t s, const int* nrows, int row_base, bool keep) {
  check_slots(carry, "compressor_emit");
  check_slots(ckv, "compressor_emit");
  check_slots(ik, "compressor_emit");
  emit_kernel<<<rows, 128, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, debug_latent, debug_base, nrows,
                                   row_base);
  CUDA_CHECK(cudaGetLastError());
  if (w.ratio > 1 && keep) {
    carry_kernel<<<carry.slot || rows < 16 ? rows : 16, 128, 0, s>>>(kv, score, pos, rows, carry, nrows, row_base);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace attn
