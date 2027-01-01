// The runner's own small kernels: the glue between engine/kernels, engine/attn and engine/comm
// (embedding, unpacking all-gathers, Engram's gate, the head's local argmax).
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "comm/collectives.h"
#include "model/config.h"
#include "model/samp_rule.h"

#ifdef __CUDACC__
#define OPS_HD __host__ __device__
#else
#define OPS_HD
#endif

namespace attn {
struct PickTable;  // attn/pick_nodes.h
}

namespace model::ops {

using bf16 = __nv_bfloat16;

// What the host decides for a step, written to pinned memory before the launch (a ring of kInSlots,
// so the next step can be queued while one runs); step_in copies the next slot to device memory first
// thing, so one captured graph serves every step of its row count.
constexpr int kInSlots = 4;
constexpr int kDrafts = 7;       // DSpark's drafts per one-session pass AT MOST (dspark::kDraft; the pass runs dspark::draft_rows(): 5 unless DSGB10_DRAFT_MAX)
constexpr int kBatchDrafts = 5;  // the passes over several entries: drafts per entry (dspark::kDraftModel)
constexpr int kLongDrafts = 7;   // the same, at most: a pass over few entries (spec_batch.h DraftDepth)
enum : int32_t { kSpecOff = 0, kSpecGiven = 1, kSpecVerify = 2 };
// How a spec step chooses the next step's drafts (StepIn::gate; spec.cu k_spec_next):
// - kGateThresh: draft j while survival[j - 1] >= thresh;
// - kGateRatio: the prefix of n drafts with the most expected tokens per ms,
//   (1 + survival[0] + .. + survival[n - 1]) / step_ms[n];
// - kGateMarginal: draft j while survival[j - 1] >= thresh * (step_ms[j] - step_ms[j - 1]), thresh then
//   being the tokens per ms of the steps so far.
enum : int32_t { kGateThresh = 0, kGateRatio = 1, kGateMarginal = 2 };
// Sessions in a step, at most: up to this many requests decode
// with no turns; a step takes as many as the cost table says
// (server/turns.h). Each has a cancel bit (ctl_word.h).
constexpr int kMaxSess = 32;
constexpr int kPriceBodies = 28;  // spec_batch.h's switch bodies: 1 to 16 rows, then the 12 wide buckets
// The runner's kernels whose launch geometry holds the rows (sample's grid and posted bytes, fused.cu's block
// sizes) launch as they did before B4 up to kLowRows rows, and sized for the step's budget past them (row_budget below, as dsk's):
// a step of at most 8 rows runs the kernels and launches it ran.
constexpr int kLowRows = 8;
// 17 to 64 rows: the 64-row instance (kStdWideRows), to 96 the
// 96-row one (kMidWideRows), to 128 the 128-row one.
constexpr int row_budget(int R) {
  return R <= kLowRows ? kLowRows : R <= kDecodeRows ? kDecodeRows : R <= kStdWideRows ? kStdWideRows : R <= kMidWideRows ? kMidWideRows : kMaxRows;
}
// Copy drafting (copy.h) appends rows to the chain's drafts: a session's drafts in a step, at most (copy::kMaxDrafts)
constexpr int kCopyDrafts = 7;
constexpr int kShareDrafts = kMaxShareRows - 1;  // a copying session's in a shared step (copy_run.h)
constexpr int kSessTok = 1 + kShareDrafts;  // a session's rows in a spec step, at most: its bonus token and its drafts
static_assert(kCopyDrafts + 1 <= kMaxSessRows && kSessTok <= kMaxShareRows, "a session's spec rows fit its rows of a step");
static_assert(kCopyDrafts >= kDrafts, "the chain's drafts are among a session's");
struct StepSamp {  // one session's sampling (model::Sampling)
  uint64_t seed;
  float temperature;  // 0: greedy
  float top_p;        // 1: off
  int32_t top_k;      // 0: off; the bit kSampGumbel (samp_rule.h) set: the session is on the Gumbel path
  int32_t n_top;      // top logprobs per row, 0..kTopLogprobs
  float ablit;        // the runtime abliteration on this session's rows (model/ablit.h): 0 off, 1 on
};
struct StepIn {
  int32_t tokens[kMaxRows];  // >= 0: the token; -1 - j: row j of the previous step's sample (decode
                             // queued before the previous step ended)
  int32_t pos[kMaxRows];
  int32_t slot[kMaxRows];  // row r's session slot (Model::use_slot), in every entry, so that a spec step's draft
                           // pass finds its session's in any of its rows; read only with Options::slots > 1
  int32_t sess[kMaxRows];  // row r's session within the step (0 .. nsess - 1), in every entry: its sampling is
                           // samp[sess[r]]
  uint64_t e_wait[2];  // Engram: the store's completion seq to wait for, per Engram layer
  int32_t rows;        // R
  int32_t nsess;       // the step's sessions (a batch step's; 1 otherwise)
  uint32_t step;       // the host's step number: where the sample goes, and its seq
  // speculative steps (spec.cu): kSpecGiven, the host's rows, every one final; kSpecVerify, the rows the
  // previous spec step chose (its last token, then the drafts it decided to verify)
  int32_t spec;
  float thresh;        // the next step verifies draft j while survival[j - 1] >= thresh (kGateThresh)
  int32_t max_drafts;  // and at most this many (0..kDrafts)
  int32_t pos_end;     // and its rows stay below this position
  int32_t force;       // >= 0: draft from this token, not the sampled one (teacher-forced diagnostics)
  int32_t probe[kDrafts];  // EXPERIMENT (Options::tree_probe): the path of the drafter's probe
  int32_t gate;        // kGateThresh, kGateRatio or kGateMarginal
  float step_ms[kCopyDrafts + 1];  // kGateRatio, kGateMarginal: the modelled ms of a step verifying n drafts
                                   // (n + 1 rows), its draft pass included; past kDrafts only copy drafting reads them
  StepSamp samp[kMaxSess];     // each session's sampling
  // Batch spec steps (spec.cu, docs/batching.md B3: drafts across sessions). Entry k (0 .. nsess - 1) is one
  // session; its rows are consecutive (sess[r] = k), its bonus token then its drafts. Read only when
  // sbatch = 1; the one-session path never reads them.
  int32_t sbatch;               // 1: a batch spec step (k_spec_in_batch's layout, verdicts per entry)
  int32_t sess_on[kMaxSess];    // entry k takes part in this step (the host writes it before every launch)
  int32_t sess_slot[kMaxSess];  // entry k's session slot
  int32_t scap[kMaxSess];       // entry k's drafts for the next step, at most (0..kBatchDrafts)
  union {
    int32_t spos_end[kMaxSess];  // entry k's rows stay below this position
    int32_t stop[kMaxSess];      // a one-session step's: the reply's stop ids, n_stop of them
  };
  float sthresh[kMaxSess];      // entry k's threshold (kGateThresh)
  // night T2/T4: > 0: the next step's rows in all, at most (the entries' caps may sum past it); the gate then
  // keeps the drafts with the highest survival across the entries (lossless: only which drafts are verified)
  union {
    int32_t rbudget;
    int32_t n_stop;  // a one-session step queued behind another (0: none): it gives way when that one fed a stop token (fed_stop)
  };
  // wide64: with rbudget > kDecodeRows, rows past kDecodeRows keep only drafts whose survival is at least this
  float wsmin;
  // wide64: the gate's step cost (ms): R <= kDecodeRows:
  // wcost[0] + wcost[1] R; a bucket of Rb rows: wcost[2] +
  // wcost[3] Rb
  float wcost[4];
  // copy drafting (copy.h): copy::mode()'s bits and the shortest match a proposal needs; 0: the step is as without it
  int32_t copy;
  int32_t copy_min;
  float wbig[4];
  // the switch bodies' prices learned from the steps' own GPU times (server/step_prices.h): [spec_body(R)], ms; price[0] 0: the lines above
  float price[kPriceBodies];
  int32_t nudge;  // a trial: the next step runs one body smaller (-1) or larger (1) than the gate picks, where it can (server/step_prices.h); 0: none
  // Each entry's offset into the YaRN table (attn::Rope::roff; rope_offsets below), made where pos is made (the host's steps,
  // k_spec_in, k_spec_in_batch), for every entry, those past rows included.
  int32_t roff[kMaxRows];
  // Each entry's YaRN factor (16, 32 or 64), written by the host with slot and sess, in every entry (the entries past rows
  // repeat the last row's). A batch spec step lays its rows out on the device: there it is entry k's sess_fac[k].
  int8_t fac[kMaxRows];
  int8_t sess_fac[kMaxSess];
  // control bits; a queued step gives way when the one before read one
  uint32_t yields;
};
static_assert(sizeof(StepIn) % 4 == 0, "StepIn is copied word by word");

// StepIn::roff of every entry from pos and fac: 0 for an entry of factor 16 (it reads the table at its own positions); an
// entry e < rows of factor 32 or 64 reads its positions pos - 1 and pos at its two rows of the table's tail (attn.h
// rope_tail_off; tail: the table's first tail row), which the step writes first (attn::rope_tail); an entry past rows takes
// the last row's offset (its pos and fac are the last row's). False when an entry of factor 16 is at a position the table
// does not hold (the tail's rows or past them).
OPS_HD inline bool rope_offset_at(StepIn& d, int r, int tail) {  // entry r's (rope_offsets); false: factor 16 past the table
  const int R = d.rows < 1 ? 1 : d.rows > kMaxRows ? kMaxRows : d.rows;
  const bool lng = d.fac[r] == 32 || d.fac[r] == 64;
  d.roff[r] = lng ? ::attn::rope_tail_off(tail, r < R ? r : R - 1, d.pos[r]) : 0;
  return lng || d.pos[r] < tail;
}
OPS_HD inline bool rope_offsets(StepIn& d, int tail) {
  bool ok = true;
  for (int r = 0; r < kMaxRows; ++r) ok = rope_offset_at(d, r, tail) && ok;
  return ok;
}
// slot = *counter % kInSlots of ring -> dev, feedback tokens resolved from fb, ++*counter.
void step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* dev, cudaStream_t s);

// ---- sampling (sample.cu) ----
constexpr int kTopLogprobs = 20;  // top logprobs per row, at most
constexpr int kCand = 64;         // candidates per rank and row for top-k / top-p / top logprobs
constexpr int kOutSlots = 4;
constexpr int kProbeWords = 20 * kDrafts;  // sizeof(dspark::ProbeOut) / 4
struct SampleRow {
  int32_t token;
  float logprob;   // of token under the model's own distribution (softmax of the logits at temperature 1), before top-k / top-p
  float value;     // what won: the logit (greedy, top-k / top-p) or the Gumbel-perturbed logit / T
  uint32_t flags;  // how a truncated row, or its top logprobs, came about when the known candidates alone did not give it (0: they did)
};
enum : uint32_t {
  kSampWhole = 1,   // from the row's whole logits, exchanged for it
  kSampBounds = 2,  // the bounds on the tokens left out named the token (samp_whole.h trunc_certain)
};
// The sampler's device memory (sample's counter), zero before the first call: the blocks done, whether any row waits for the whole
// vocabulary (samp_whole.h), then what each such row still needs
struct SampWait {
  uint32_t need;  // kNeedToken, kNeedTop; 0: nothing
  float rT, rZ;   // a token's reported log-probability is its logit * rT - rZ
  uint32_t pad;
};
enum : uint32_t { kNeedToken = 1, kNeedTop = 2 };
constexpr size_t kSamplerWords = 4 + kMaxRows * (sizeof(SampWait) / 4);
// One step's result in pinned memory (a ring of kOutSlots, by StepIn::step), the same on every rank. Its
// rows are the step's, up to kMaxRows (a batch step's) or kMaxSessRows (one session's).
struct SampleOut {
  uint32_t seq;  // StepIn::step + 1, written last
  uint32_t ctl;  // rank 0's control word as the step read it: its low half (the high half is ctl_hi, at the end of the struct)
  int32_t rows;  // rows of row[]: the step's rows; a verify step's: the tokens it emits (accepted drafts,
                 // then the token after them), row[j] and top_*[j] from row j's distribution
  int32_t n_top;  // the most top logprobs of any session; row r has its own session's n_top
  SampleRow row[kMaxRows];
  int32_t top_id[kMaxRows][kTopLogprobs];  // the n_top most likely ids, logprobs as SampleRow's
  float top_lp[kMaxRows][kTopLogprobs];
  // speculative steps: this step's rows, the next step's (the device's choice), the draft pass
  int32_t pos0, step_rows;
  int32_t next_pos0, next_rows;
  int32_t next_tok[kMaxRows];
  int32_t drafts[kDrafts];
  float survival[kDrafts];
  float cf[16];  // stack4: the confidence MLP's inputs of this draft pass (shipped logits, margins, log p1; 5 each)
  uint32_t probe[kProbeWords];  // EXPERIMENT (Options::tree_probe): the draft pass's dspark::ProbeOut
  // Batch spec steps (StepIn::sbatch): entry k's rows of this step and the device's choice for its next
  int32_t sess_row0[kMaxSess], sess_step_rows[kMaxSess];  // its rows: row[sess_row0 .. sess_row0 + sess_step_rows)
  int32_t sess_rows[kMaxSess];  // of them, the tokens it emits (accepted drafts, then the token after them)
  int32_t sess_pos0[kMaxSess];  // its first row's position
  int32_t next_srows[kMaxSess], next_spos0[kMaxSess];  // its rows of the next step (0: it was off this step)
  int32_t next_stok[kMaxSess][kSessTok];
  // copy drafting with the learner (copy::kAdapt), written by the gate every step: copy_obs[k] one packed word for entry k
  // (copy.h pack_obs: the outcome taken from its last proposal, the rows it verified and kept, the conversation's ratio), a
  // one-session step uses entry 0; copy_chance the shared first-token chance by match bucket in 1/65535.
  uint32_t copy_obs[kMaxSess];
  uint32_t copy_chance[4];
  uint32_t ctl_hi;  // the control word's high half (the entries' cancel bits, server/ctl_word.h); a new field goes at the end
  uint32_t whole;   // the step's rows drawn, or their top logprobs listed, from the whole vocabulary (samp_whole.h)
  // the wide trim's choice for the next step (0: it had none to make): the rows before it, those it picked, those the step gets (StepIn::nudge)
  union {
    int32_t trim_from;
    int32_t ahead;  // a one-session step: what it did to the text written ahead, and its words in the next one (ahead.h)
  };
  int32_t trim_pick, trim_rows;
};
// The device's side of speculative steps (spec.cu), in device memory: what a spec step's sampling
// decided, and the rows of the verify step after it.
struct SpecState {
  int32_t count, pos0;  // the step's final rows: positions pos0 .. pos0 + count - 1
  int32_t bonus;        // the token after them (what the next draft pass starts from)
  int32_t next_rows, next_pos0;
  int32_t next_tok[kMaxRows];
};

OPS_HD inline bool gives_way(const StepIn& d, const SampleOut* outs) {
  return d.yields && (reinterpret_cast<const volatile uint32_t&>(outs[(d.step + kOutSlots - 1) % kOutSlots].ctl) & d.yields);
}
// Word j of step `o` is a stop id with a word behind it: the reply ended there, and a row of that very step fed it
OPS_HD inline bool fed_stop(const SampleOut& o, int j, const int32_t* stop, int n_stop) {
  if (j + 1 >= reinterpret_cast<const volatile int32_t&>(o.rows)) return false;
  const int32_t t = reinterpret_cast<const volatile int32_t&>(o.row[j].token);
  for (int k = 0; k < n_stop; ++k)
    if (t == stop[k]) return true;
  return false;
}
constexpr unsigned kNoBody = 1u << 20;  // a switch's value past its bodies: none runs

// The step's sampling for rows [0, in->rows) of this rank's logits [R][32320] (global ids from vocab0),
// fused with its collective: every rank sends, per row, its max, partition sum, Gumbel winner and
// (for top-k / top-p / top logprobs) its best <= kCand logits; every rank then picks the same token:
// greedy (ties to the lowest id), Gumbel-max over the whole vocabulary (temperature only), or
// temperature -> top-k -> top-p with one uniform from (seed, position), over the candidates' union when that
// settles the row and else over the whole vocabulary (samp_whole.h). Each row by its own session's
// parameters, samp[sess[r]].
// Collectives: one a step, and one more for each row drawn from the whole vocabulary (SampleOut::whole), all
// consumed before the kernel ends: a kernel after it reads comm::next_seq once it depends on this one's end.
// Rank 0 also sends *ctl (the 64-bit control word in host memory, read when the kernel runs), which comes back in SampleOut::ctl (low half)
// and ::ctl_hi (high half).
// Out: outs[in->step % kOutSlots] and the tokens in fb [kMaxRows] (device, the next step's feedback).
// Spec steps (in->spec, ss given): the draft in row j + 1 of a verify step is accepted when it is row j's
// sample. Greedy, that is the longest matching prefix; sampled, it is speculative sampling with the
// draft as a one-hot proposal q: accepting with probability min(1, p(d) / q(d)) = p(d) and else drawing
// from p without d is the same law as drawing from p and accepting when the draw is d, and the draw is
// the non-speculative sampler's (noise from the seed and position), so the tokens are its tokens. The
// step's final rows and the token after them go to ss and row[] (SampleOut::rows); the step is
// published later, after its draft pass (spec.cu).
// max_rows (kLowRows, kDecodeRows, kStdWideRows or, in a 96 or 128 build, kMidWideRows and kMaxRows: row_budget): the grid, a block per row, and the bytes each
// rank posts; the step's rows must not exceed it (a captured launch serves every step of its graph: the one-session spec graph's
// kLowRows, a batch graph body's row_budget of its rows).
void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss = nullptr,
            int max_rows = kDecodeRows);
// The sampler of a wide step (16 blocks of 1,024 threads up to 96 rows, 32 at 97 to 128) waits until every block has posted, so all its
// blocks must be resident at once. sample_resident_room: for each of this build's wide instances, the blocks an IDLE GPU holds at once
// (blocks an SM x SMs) less its grid (an idle-GPU bound: what may run beside the sampler is in docs/wide64.md, none of it waits on it); the least of them (>= 0: every grid fits), what names that instance. sample_check_resident ends
// the start when it is negative (server/main.cpp, every rank). resident_room is the same arithmetic for any kernel (the tests' control:
// an over-large grid must come out negative).
int resident_room(const void* kernel, int threads, int grid);
int sample_resident_room(char* what = nullptr, size_t len = 0);
void sample_check_resident();

// The embedding lookup (common/embed_shard.h: the rows dealt out by id). embed_part: slot [R][5120] = this rank's part of each
// row: the table's row `tokens[r]` where this rank's table holds it, bf16 -0.0 elsewhere; an id
// outside [0, kVocab) stops the kernel. The caller sums the slots over the ranks (all-reduce, in place). embed_fan:
// x [R][4][5120] = the summed rows in every copy; pre_mix [R][4] = (1, 0, 0, 0).
void embed_part(const bf16* shard, int rank, const int* tokens, int R, bf16* slot, cudaStream_t s);
void embed_fan(const bf16* rows, int R, bf16* x, float* pre_mix, cudaStream_t s);
// A rank file's range rows [32320][5120] packed for the all-to-all that deals them out: pack [4][8080][5120], block d the rows d, d + 4, ...
void embed_deal_pack(const bf16* table, bf16* pack, cudaStream_t s);
// Prefill's form, by the lists of own_rows.h: embed_send: part [4][most][5120], the rows of this rank's shard that each rank needs, one behind the other (tokens
// [4 most], -1 behind a list's end: that row of part is not read). The all-to-all (rows = most) lands rank k's list for this rank at recv [k][most]; embed_pick:
// x [n][4][5120], row t from recv's row from[t], pre_mix [n][4] = (1, 0, 0, 0).
void embed_send(const bf16* shard, int rank, const int* tokens, int rows, bf16* part, cudaStream_t s);
void embed_pick(const bf16* recv, const int* from, int n, bf16* x, float* pre_mix, cudaStream_t s);
// vision: rows [R][kDim] (bf16, may be pinned host memory) into the 4 hc copies of x's first R rows
void inject_rows(const bf16* rows, int R, bf16* x, cudaStream_t s);
// vision: rows j0 .. j0 + R of this rank's rows from their four quarters, q = the all-to-all's output (rank k's block
// of rq rows of 1280 at q + k * rq * 1280), into the 4 hc copies of x's first R rows: the bytes inject_rows writes from whole rows
void inject_quarters(const bf16* q, int rq, int j0, int R, bf16* x, cudaStream_t s);

// The attention input projections' all-gather. Each rank's block (bytes_per_rank) is
// [qa R x 320 bf16 | kv R x 128 bf16 | ckv R x 128 f32 | csc R x 128 f32]; ncomp = 0 (no compressor),
// 1 (ckv only, ratio 1) or 2 (ckv and csc). Out: qa [R][1280], kv [R][512], ckv/csc [R][512].
size_t attn_pack_bytes(int R, int ncomp);
inline constexpr int kMixStride = 32;  // floats per row of a block of mix partials (25 used)
void unpack_attn(const uint8_t* gath, int R, int ncomp, bf16* qa, bf16* kv, float* ckv, float* csc, cudaStream_t s);
// The router logits' all-gather [4][R][96] -> [R][384].
void unpack_gate(const float* gath, int R, float* logits, cudaStream_t s);
void f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t s);

// Engram. rows: the all-gathered row segments; off [R][24] byte offsets of each cell's 264-byte record.
// -> xq [R][6144] e4m3, xs [R][192] ue8m0: the dequantised rows' exact act_quant equivalent.
void engram_pack(const uint8_t* rows, const uint32_t* off, int R, uint8_t* xq, uint8_t* xs, cudaStream_t s);
// This rank's share of the gate: per row the 4 partial dots sum(h * w * key) and key sums of squares
// over its 1280 columns of each copy, then its 1280 value columns (kEngramPartBytes per row).
// kv [R][6400] from wkv; w [4][5120] = q_weight * k_weight (fp32).
void engram_partial(const bf16* x, const bf16* kv, const float* w, int rank, int R, uint8_t* out, cudaStream_t s);
// y = bf16(h + gate * value) from the gathered parts [4][R][kEngramPartBytes]; y may alias x.
void engram_combine(const bf16* x, const uint8_t* gath, int R, bf16* y, cudaStream_t s);
// A prompt's rows, in place: x [R][4][5120] and, for row p, row[p]'s keys and value in kv ([rows][6400] of every rank, ld elements apart; -1: none, its value is 0): the
// bytes that engram_partial of every rank and engram_combine give
void engram_rows(bf16* x, const bf16* kv, size_t ld, const float* w, const int* row, int R, cudaStream_t s);
// Engram rows kept from step to step: a row's kv of both layers depends on its table ids alone. One slot a hash of the ids;
// key, held, rows: [slots] of them
constexpr int kEngramKeyIds = 2 * kEngramCols;
struct EngramSeen {
  uint32_t* key;  // [slots][kEngramKeyIds]
  int* held;      // [slots]: the rows below are the key's
  bf16* rows;     // [slots][2][kEngramN]
  int slots;      // a power of two
};
// ids: [R][kEngramKeyIds], R <= 32. choose: are all rows held, and body's nodes set (attn/pick_nodes.h). get: layer e's
// kept rows into kv. put: layer e's rows of kv kept, the second layer's last
void engram_seen_choose(const EngramSeen& c, const uint32_t* ids, int R, attn::PickTable* t, int body, cudaStream_t s);
void engram_seen_get(const EngramSeen& c, const uint32_t* ids, int R, int e, bf16* kv, cudaStream_t s);
void engram_seen_put(const EngramSeen& c, const uint32_t* ids, int R, int e, const bf16* kv, cudaStream_t s);

// allreduce_hc in two rounds, two collectives, for many rows.
// The same bits.
void allreduce_hc_rs(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res, const float* post, const float* comb, const float* pre,
                     bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s, bool keep = false);  // keep: attn.h hc_pre

// ---- collectives fused with their neighbours (fused.cu) ----
// A PDL launch: it waits for the kernel before it, posts, lets
// the next launch start loading, then waits for the other
// ranks. sub = bf16(sum of the partials in rank order) (part:
// bf16 [R][5120], or fp32 with f32); stream = hc_post(sub,
// res, post, comb) [R][20480]; optionally yraw =
// hc_pre(stream, pre) without norm_w, and sub. Bit-identical
// to the separate kernels. hide (one row): the large-shared
// carveout and 64 threads (DSK_AMOE).
void allreduce_hc(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res, const float* post,
                  const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s,
                  bool hide = false);
// allreduce_hc's outputs by the bulk chain, for a wide step
// (DSGB10_WIDE_AR): allreduce_bulk_bf16 / _f32, then
// attn::hc_post and hc_pre: the same bits. mode 1: fp32
// partials into sums ([R][5120]; may be part), then bf16; mode
// 2: each quarter rounded before the all-gather (sums unused,
// part and sub apart). bf16 partials ignore both. R * 5120
// elements must make a multiple of 128 bytes.
void allreduce_hc_bulk(const comm::DevChannel& ch, const void* part, bool f32, int mode, int R, const bf16* res,
                       const float* post, const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub,
                       float* sums, cudaStream_t s, bool keep = false);
// allreduce_hc with the sublayer's mixes riding along: chunks
// [nchunks][R][25] is attn::hc_project of this rank's columns
// of res; their sum goes with part, the ranks' sums are added
// in rank order, and hc_finish's arithmetic (scale [3], base
// [24]) gives pre, post and comb [R][4|4|16]. Bit-identical on
// every rank.
void allreduce_hc_mix(const comm::DevChannel& ch, const void* part, bool f32, int R, const float* chunks, int nchunks,
                      const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                      bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s);
// comm::allgather of the attention pack (attn_pack_bytes(R, ncomp) per rank) and unpack_attn in one.
void allgather_attn(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, bf16* qa, bf16* kv, float* ckv,
                    float* csc, cudaStream_t s);
// The same with the attention's mixes riding along (allreduce_hc_mix's mix partials, for a sublayer whose
// mixes are wanted before its all-reduce): chunks [nchunks][R][25], attn::hc_project of this rank's copy,
// summed in chunk order, follow the pack; mix [4][R][kMixStride] gets the four ranks' sums, for mix_ranks.
void allgather_attn_mix(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, const float* chunks,
                        int nchunks, bf16* qa, bf16* kv, float* ckv, float* csc, float* mix, cudaStream_t s);
// A sublayer's mixes by a collective of their own, for a side stream whose work can overlap the sublayer
// (one block, no PDL; it must be the only collective between the one before it and the one after it,
// e.g. forked after the previous all-reduce and joined before the sublayer's own): chunks as in
// allreduce_hc_mix, pre, post and comb out, bit for bit allreduce_hc_mix's.
void mix_allreduce(const comm::DevChannel& ch, const float* chunks, int nchunks, int R, const float* scale,
                   const float* base, float* pre, float* post, float* comb, cudaStream_t s);
// DSGB10_MIX_SPLIT (model.cu ffn, steps of 1..kDecodeRows rows): mix_allreduce in two kernels on the side stream, so that every rank posts
// when its hc_project ends and mix_finish's one block waits on its SM only for the spread of the four ranks' hc_project ends, not for a
// post that comes only when another rank's experts' up kernel frees an SM. hc_project_post is attn::hc_project of this
// rank's copy of the stream (columns [5120 rank, +5120); fn and fn_ld as there) into chunks, whose last block sums them in chunk order
// and posts them as the next collective, without waiting (no PDL, forked after the attention's all-reduce has ended); mix_finish, right
// after it on the same stream, waits for every rank's sums (posted by their hc_project too), works out pre, post and comb and consumes
// the collective: mix_allreduce's second half. Bit for bit hc_project + mix_allreduce (coll_tests posted); the FFN's all-reduce after
// the join is the unchanged allreduce_hc. hc_project_post checks everything mix_finish and the all-reduce would refuse, before it posts.
void hc_project_post(const comm::DevChannel& ch, const bf16* stream, int R, const float* fn, int rank, float* chunks, cudaStream_t s,
                     int fn_ld = 0);
void mix_finish(const comm::DevChannel& ch, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
                cudaStream_t s);
// pre, post and comb [R][4|4|16] from allgather_attn_mix's mix: the ranks' sums added in rank order and
// attn::hc_finish's arithmetic, bit for bit what allreduce_hc_mix makes of the same partials. One block;
// no PDL (a side-stream kernel).
void mix_ranks(const float* mix, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
               cudaStream_t s);

// x[i] = bf16(x[i]) in place (fp32 GEMM outputs that model.py computes in bf16).
void round_bf16(float* x, size_t n, cudaStream_t s);
// pos[i] = p0 + i, i < n.
void iota(int* pos, int p0, int n, cudaStream_t s);

// q_weight * k_weight in fp32 ([4][5120] bf16 each).
void mul_bf16(const bf16* a, const bf16* b, float* out, int n, cudaStream_t s);

// Spin until *flag == *seq (flag: host memory written by another agent, e.g. the Engram store's worker).
void wait_seq(const uint64_t* flag, const uint64_t* seq, cudaStream_t s);

}  // namespace model::ops
