// The certified head on two 4-bit planes (kernels/head4.h), for steps of up to 64 rows, of one session or several. In place of the FP8 copy's 165 MB a rank reads the
// coarse plane, 93 MB, bounds every logit, and refines what the bound leaves:
//   scan     coarse plane, every vocabulary row              y1, and each warp's best row for every step row
//   seeds    the fine plane of the 8 best                    a lower bound of the row's best score
//   (the largest over the ranks: comm::argmax_rows)
//   keep     upper bound >= that                             the rows left, all logits -inf
//   refine   the fine plane of the rows left                 the head's CTAs that may hold a winner
// and the exact head kernel runs on those CTAs alone (dsk::gemv_bf16x_norm_masked): the sampler finds the token the full head gives. The chain is ds41-fast's
// (knapcio, MIT: src/runtime/16b_lm_head_g16.cuh); the bounds of the scores, the seeds' refinement and the last stage are this engine's.
// A step with a row the bound does not serve (cert_row_ok: a top-p, a top-k, top logprobs, a temperature above 1) reads no plane and sets every CTA: the full head.
#pragma once
#include <cstdint>

#include "comm/collectives.h"
#include "model/ops.h"

namespace model {

// kCert4Narrow: up to here a winner's rows are one 64-bit mask, above it two
constexpr int kCert4Rows = 96, kCert4Narrow = 64, kCert4Sms = 48, kCert4Warps = 16;
// The rows whose bounds go through the exchange: a body's own number of rows, 16 at least (those at or past R are -inf)
constexpr int cert4_best_rows(int R) { return R <= 16 ? 16 : R <= 32 ? 32 : R <= kCert4Narrow ? kCert4Narrow : kCert4Rows; }
struct Cert4 {
  int rows = 0;  // of the vocabulary's slice, a multiple of 16
  const uint8_t *coarse = nullptr, *fine = nullptr;
  const float *b1 = nullptr, *b2 = nullptr;    // [rows]
  float* y1 = nullptr;                         // [kCert4Rows][rows]
  uint64_t* cand = nullptr;                    // [kCert4Rows][kCert4Sms * kCert4Warps]
  float* xn = nullptr;                         // [kCert4Rows]: an upper bound of |x|
  comm::ArgMax *best = nullptr, *gbest = nullptr;  // [kCert4Rows]: this rank's lower bounds, the largest over the ranks
  int* state = nullptr;                        // [0] the step is served, [1] rows left by keep
  int* ids = nullptr;                          // [rows]
  uint64_t* masks = nullptr;                   // [2 rows]: bit b: the step's row b may have this one as its winner; two words a row above kCert4Narrow
  uint8_t* mask = nullptr;                     // [rows / 16]: the head's CTAs to run
};
// The planes and the bounds of the raw bf16 head (tile_fp8's order with 2K bytes a row)
void cert4_build(const uint8_t* head, int rows, uint8_t* coarse, uint8_t* fine, float* b1, float* b2, cudaStream_t st);
// x [R][K]: the exact head's normed rows. vocab0: the slice's first id. samp: sampled rows too. Before the exchange of best into gbest, and after it
void cert4_scan(const Cert4& c, const __nv_bfloat16* x, int R, int vocab0, const ops::StepIn* in, bool samp, cudaStream_t st);
void cert4_rest(const Cert4& c, const __nv_bfloat16* x, int R, int vocab0, const ops::StepIn* in, float* logits, cudaStream_t st);

}  // namespace model
