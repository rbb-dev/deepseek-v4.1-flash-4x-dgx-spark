// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order. The exception
// is a row of a request that asks for the abliteration (model/ablit.h): decode edits each rank's partial
// sum before the all-reduce, prefill edits the rounded bf16 sum after it, so such a row's bits differ
// between the two paths. Stock rows are untouched in both.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - attention by rows (DSGB10_PF_DP=1, row_attn_rule.h; the encoder's layers in passes of 1,024 rows or more): the all-gather
//   carries the keys and the compressor's rows, not the queries, on the comm stream; under it and after it this rank's own rows
//   run q_norm, wq_b, the top-k (not gathered), sparse attention and wo_a for all 64 heads, a launch for each rank's 16 with that
//   rank's weights (PLayer), so that wo_b's inputs are here and no all-to-all brings them: the same bits (row_attn.h);
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"

#include "model/exact_rule.h"
#include "kernels/deepselect_rule.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "common/embed_shard.h"
#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/row_attn.h"
#include "model/spec.h"
#include "model/state.h"

namespace model {

using namespace detail;

// The standing set's allocator: a failed allocation stops the engine, the buffers are zeroed (dalloc, halloc).
struct StandingAlloc {
  bool ok = true;
  template <class T>
  T* d(size_t n) { return dalloc<T>(n); }
  template <class T>
  T* h(size_t n) { return halloc<T>(n); }
};

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  {  // DSGB10_PF_DEEPSELECT: a value other than 0 and 1 stops the start (exact::env_error)
    const int ds = std::max(0, dsk::deepselect::mode(std::getenv("DSGB10_PF_DEEPSELECT")));
    dsk::index_deepselect(ds);
    if (ds)
      std::printf("rank %d: the indexer's top 512 by DeepSelect (DSGB10_PF_DEEPSELECT=%d): scans of %d positions or more\n", rank, ds,
                  dsk::deepselect::kMinPositions);
  }
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  const int M = std::max(opt.prefill_rows, kReplay);  // CED replays 128 rows
  StandingAlloc sa;
  rows_alloc(p.rows, M, sa);
  if (ch.room_bytes >= placed_room(opt.prefill_rows_max) + placed_one(M)) {
    // the experts' inputs of a pass on the standing set in the ring's room, behind the pairs' (a paused pair's stay there): a rank writes its rows of a layer into the
    // others' after their sums of the layer before have come, which each sends when its experts have read them
    p.rows.yq = ch.room + placed_room(opt.prefill_rows_max), p.rows.ys = p.rows.yq + (size_t)kRanks * p.rows.Q * kDim;
  }
  if (opt.prefill_rows_max > p.rows.cap && !tenants.find(lend::kTenantPrefill))
    tenants.add(lend::kTenantPrefill, lend::kKindDevice, lend::kOnDemand);  // the lent set (rows_lend.cu): never evicts, the first to give way
  if (dsk::prefill_two() && opt.prefill_rows_max > p.rows.cap) p.band.make(st);
  for (Prefill::Slice& s : p.slice)
    if (!s.co.reserve()) die("model: no address space for a prompt pass's stack");
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  while (mf > 1 && !dsk::moe_prefill_fuses(mf)) --mf;
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.ymoe = dalloc<float>((size_t)4 * q_rows(mf) * kDim);
  p.gath = dalloc<uint8_t>((size_t)kRanks * kDim * 2);
  p.score_cap = kRanks * q_rows(opt.prefill_rows);
  p.sc_gath = dalloc<bf16>((size_t)kRanks * Prefill::kScoreRows * kDim);
  p.sc_want = dalloc<int>(p.score_cap);
  p.sc_mine = dalloc<Prefill::Score>(p.score_cap), p.sc_all = dalloc<Prefill::Score>((size_t)kRanks * p.score_cap);
  p.sc_host = halloc<Prefill::Score>((size_t)kRanks * p.score_cap);
  p.key_q = q_rows(std::max(M, opt.prefill_rows_max));  // the lent set's chunks use these keys too
  p.keys = dalloc<uint16_t>(std::max((size_t)kIdxBatch * scan_[0].stride, (size_t)p.key_q * kPoolBlocks * 8));
  p.bkeys = dalloc<uint16_t>((size_t)kIdxBatch * scan_[0].stride / 8);
  scan_[0].pkeys = p.keys, scan_[0].pbkeys = p.bkeys;
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
    p.ovl_ffn = exact::pf_ovl_ffn(std::getenv("DSGB10_PF_OVL_FFN")) == 1;  // a value outside 0 and 1 stops the start (exact::env_error)
    if (p.ovl_ffn)
      std::printf("rank %d: the FFN's all-gather under the shared expert (DSGB10_PF_OVL_FFN): passes of %d rows or more\n", rank, kOvlFfnRows);
    p.wob_dist = std::max(0, exact::pf_wob_dist(std::getenv("DSGB10_PF_WOB_DIST")));  // a value outside 0 to 128 stops the start (exact::env_error)
    if (p.wob_dist)
      std::printf("rank %d: wo_b by every rank's own slice on all rows, the partials exchanged (DSGB10_PF_WOB_DIST): passes of up to %d rows\n", rank,
                  p.wob_dist);
    const char* ps = std::getenv("DSGB10_PF_STALL");
    p.stall = ps && std::atoi(ps) != 0;
    if (p.stall) {
      for (auto& pr : p.ev_jn)
        for (auto& e : pr) CUDA_CHECK(cudaEventCreate(&e));
      for (auto& e : p.ev_fl) CUDA_CHECK(cudaEventCreate(&e));
    }
  }
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  p.ced.clear();
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h)
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
    // made before the weights load (reserve_gathered): this rank's slot already holds its slice, which decode reads
    const GatheredW pre = pgw.empty() ? GatheredW{} : pgw[L];
    auto take = [](uint8_t* have, size_t n) { return have ? have : dalloc<uint8_t>(n); };
    g.wqa = take(pre.wqa, (size_t)kQLora * kDim);
    g.sqa = take(pre.sqa, (size_t)kQLora / 32 * (kDim / 32));
    g.wkv = take(pre.wkv, (size_t)kHead * kDim);
    g.skv = take(pre.skv, (size_t)kHead / 32 * (kDim / 32));
    g.wob = take(pre.wob, (size_t)kRanks * kDim * kOPart);
    g.sob = take(pre.sob, (size_t)kRanks * (kDim / 32) * (kOPart / 32));
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (engram_layer(L) && store) g.ewkv = take(pre.ewkv, kRanks * ewb), g.eskv = take(pre.eskv, kRanks * esb);
    if (rowattn::holds(row_attn, L)) {
      g.wqb = take(pre.wqb, kRanks * rowattn::kQb), g.sqb = take(pre.sqb, kRanks * rowattn::kQbS);
      g.woa = take(pre.woa, kRanks * rowattn::kOa), g.soa = take(pre.soa, kRanks * rowattn::kOaS);
      g.sink = dalloc<float>((size_t)kRanks * kHeads);
    }
  }
  if (ring) ring->barrier();
  float *hc_whole = nullptr, *hc_gath = nullptr;
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    // the parts come from the whole projection: a quarter file's whole is gathered into one transient buffer, reused
    // by every sublayer and freed below; a file cut by rows holds its whole already
    for (int h = 0; h < 2; ++h) {
      const float* fn = w.hc_fn[h];
      if (w.hc_ld) {
        if (!hc_whole) hc_whole = dalloc<float>((size_t)kMix * kHcDim), hc_gath = dalloc<float>((size_t)kMix * kHcDim);
        comm::allgather(ch, w.hc_fn[h], hc_gath, (size_t)kMix * kDim * 4, st);
        for (int r = 0; r < kRanks; ++r)
          CUDA_CHECK(cudaMemcpy2DAsync(hc_whole + (size_t)kDim * r, (size_t)kHcDim * 4, hc_gath + (size_t)kMix * kDim * r,
                                       (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
        fn = hc_whole;
      }
      dsk::hc_fn_parts(fn, w.p_hcfn[h], st);
    }
    // (this rank's own slot is already in place, where decode reads it: the gather writes the same bytes back)
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, g.wob, (size_t)kDim * kOPart},
                               {w.sob, g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (kv_src(L)) {  // this rank's 128 rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
    if (rowattn::holds(row_attn, L)) {
      const comm::AgSeg gr[5] = {{w.wqb, g.wqb, rowattn::kQb}, {w.sqb, g.sqb, rowattn::kQbS}, {w.woa, g.woa, rowattn::kOa},
                                 {w.soa, g.soa, rowattn::kOaS}, {w.sink, g.sink, rowattn::kSink}};
      comm::allgather_multi(ch, gr, 5, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  if (hc_whole) {
    CUDA_CHECK(cudaFree(hc_whole));
    CUDA_CHECK(cudaFree(hc_gath));
  }
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free)\n", rank,
              M, (double)(free0 - free1 + pgw_bytes) / 1073741824.0, free1 / 1073741824.0);
  if (row_attn.on)
    std::printf("rank %d: prompt attention by rows (DSGB10_PF_DP): passes of %d rows or more, layers 0-%d; wq_b, wo_a and the sinks of the "
                "four ranks take %.1f MiB, %.1f MiB of it %s\n", rank, row_attn.min_rows, rowattn::kEncoder - 1,
                rowattn::kWholeBytes / 1048576.0, rowattn::kOwnBytes / 1048576.0,
                pgw.empty() ? "a second copy of this rank's own" : "this rank's own, which decode reads there");
  pgw.clear(), pgw_bytes = 0;
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_PF_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_PF_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.rs->ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif

bool Model::Impl::routes_dumped() {
#ifdef DSGB10_NVTX
  return route_dump_dir() != nullptr;
#else
  return false;
#endif
}


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : 3;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
// The draft tap's rows a call of a prompt's pieces: 64, the piece of the build before the steps of 65 to 96 rows. It is not dspark::kMaxHidden
// (a batch spec step's rows, up to kMaxRows): the prompt path's launches are the same in a 64, a 96 and a 128 build.
constexpr int kFeatPiece = 64;
static_assert(kFeatPiece <= dspark::kMaxHidden, "a prompt's piece fits the main_hidden tap");
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.rs->Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.rs->Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.rs->Q * kFeatRow);
    g_feat_rows = p.rs->Q;
  }
  for (int r = 0; r < p.n; r += kFeatPiece) {
    const int m = std::min(kFeatPiece, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.rs->x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.rs->yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.rs->Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.rs->Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

// Lets go of unused lookups made ahead
void Model::Impl::lookups_drop(int pos0, const uint64_t* done, const uint64_t* wait) {
  if (pos0 < 0) return;  // a launched piece has them
  bool left = false;
  for (int i = 0; i < 2; ++i)
    if (__atomic_load_n(&done[i], __ATOMIC_ACQUIRE) < wait[i]) store->drop(wait[i]), left = true;
  if (left) store->needed();  // the reads already out go first
}
void Model::Impl::prefill_engram(int a, int M, int set, std::vector<engram::Request>* later) {
  Prefill& p = *pf;
  if (store) lookups_drop(p.rs->e_pos0[set], p.rs->e_done + 2 * set, p.rs->e_wait + 2 * set);
  p.rs->e_pos0[set] = a, p.rs->e_n[set] = M;
  p.rs->e_unit[set] = cur_unit, p.rs->e_ep[set] = hist_ep[cur_unit];
  if (!store) return;
  lookups_overlap(a, set);
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.rs->e_done[i], __ATOMIC_ACQUIRE) < p.rs->e_wait[i]) {
    }
  if (hist.end() < a + M) die("prefill: Engram lookups for [%d, %d) with %d tokens", a, a + M, hist.end());
  if (hist.base > 0 && a < hist.base + 3) die("prefill: Engram lookups from %d, history held from %d", a, hist.base);
  p.rs->ids[set].resize((size_t)M * 2 * kEngramCols);
  engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.rs->ids[set].data(), hist.base);
  engram_ask(M, set, later);
}

// The lookups of a pass of M rows
void Model::Impl::engram_ask(int M, int set, std::vector<engram::Request>* later) {
  Prefill& p = *pf;
  int first[kRanks + 1];
  own::distinct(p.rs->ids[set].data(), M, 2 * kEngramCols, q_rows(M), rank, p.rs->e_row[set], first);
  const int U = first[kRanks];
  p.rs->e_rows[set] = first[rank + 1] - first[rank];
  bool over = false;
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.rs->ids[set].data(), U);
    p.rs->e_cells[set][e] = own::cells(cm.owner.data(), cm.index.data(), first, kEngramCols, kEngramRow, rank, p.rs->e_off[set][e]);
    over |= cm.seg_bytes() > (size_t)p.rs->cap * kEngramCols * kEngramRow / 2;
  }
  // The two passes of a pair have half of every send buffer each. It is made for the case that one rank owns every row of a pass; with more than half of them the
  // piece runs as one pass after the other (pair_lookups; the same on every rank: the same ids).
  p.rs->e_over[set] = over;
  if (p.rs == &p.two && (over || p.big.e_over[set])) {
    p.two.e_over[set] = true, p.two.e_pos0[set] = -1;
    return;
  }
  for (int e = 0; e < 2; ++e) {
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.rs->ids[set].data();
    rq.n_pos = U;
    rq.out = p.rs->e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.rs->e_done[2 * set + e]);
    rq.seq = p.rs->e_wait[2 * set + e] = ++e_seq;
    if (later && e > 0) later->push_back(rq);  // the store works its requests off in order: two passes' first layer comes before either's second
    else store->submit(rq);
  }
}

// The lookups of this rank's rows, of one pass or both of a pair: from every rank the cells it holds of them
void Model::Impl::engram_fetch(int L, const Lookups* of, int n, cudaStream_t s, int blocks) {
  const int e = engram_index(L);
  comm::A2aPart part[2];
  if (n > 2) die("model: the lookups of %d passes at once", n);
  for (int i = 0; i < n; ++i) {
    Prefill::Rows& r = *of[i].rs;
    const int set = of[i].set;
    const own::Cells& c = r.e_cells[set][e];
    ops::wait_seq(&r.e_done[2 * set + e], &r.e_wait[2 * set + e], s);
    part[i] = {r.e_send[set][e], {c.at[0], c.at[1], c.at[2], c.at[3]}, c.end, r.e_gath, c.bytes};
  }
  comm::alltoall_parts(ch, part, n, s, blocks);
}

// This rank's rows from their cells (engram_fetch): the keys and the value of each distinct one with every rank's weights (one GEMM of four segments), then each row of
// the stream with its own's
void Model::Impl::engram_apply_p(int L, int set) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L), n = p.n, u = p.rs->e_rows[set];
  const PLayer& g = p.pl[L];
  if (n == 0) return;
  ops::engram_pack(p.rs->e_gath, p.rs->e_off[set][e], u, p.rs->e_xq, p.rs->e_xs, st);
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32), ld = (size_t)p.rs->Q * kEngramN;
  dsk::Fp8Seg seg[kRanks];
  for (int r = 0; r < kRanks; ++r) seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.rs->e_kv + r * ld, kEngramN};
  dsk::gemm_fp8_p(p.rs->e_xq, p.rs->e_xs, u, seg, kRanks, kEngramK, st);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) { std::fill(p.rs->e_row[set] + i0, p.rs->e_row[set] + i1, -1); });
  ops::engram_rows(p.rs->x, p.rs->e_kv, ld, lw[L].e_w, p.rs->e_row[set], n, st);
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out, const Before* before, int off) {
  Prefill& p = *pf;
  dsk::HcBoundary b;
  if (before) b.sub0 = U(before->sub), b.post0 = before->post, b.comb0 = before->comb;
  const bool x_dead = before && before->x_dead;
  b.sub = U(sub), b.res = U(res), b.post = post, b.comb = comb, b.pre = pre, b.y = U(out);
  b.x_out = U(p.rs->yraw);
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    // off: the rows are this rank's from row off on
    b.x_out = U(p.rs->y + (size_t)off * kDim), b.xq = p.rs->yq + (size_t)(p.r0 + off) * kDim, b.xs = p.rs->ys + (size_t)(p.r0 + off) * (kDim / 32);
    b.pre_out = pre_out, b.post_out = post_out, b.comb_out = comb_out;
    b.x_dead = x_dead;
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot; own (the attention by rows): written into this rank's rows of the slot, nothing gathered. On
// entry qq/qs hold this rank's rows' queries' act_quant (at row r0) and y this rank's normed input.
void Model::Impl::index_p(int L, int a, int M, bool own) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const int slot = idx_slot(L);
  int* const mine = own ? p.rs->topk[slot] + (size_t)p.r0 * kIdxTopk : p.rs->topk_mine;
  if (p.n > 0) {
    index_in_p(L);
    index_scan_p(L, 0, p.n, a + M, kvs[kv_slot(kv_source(L))].keys(), mine);
  }
  if (!own) comm::allgather(ch, mine, p.rs->topk[slot], (size_t)p.rq * kIdxTopk * 4, st);
}

// This rank's rows' index queries and head weights, before their rotation
void Model::Impl::index_in_p(int L) {
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.rs->iq, kIdxQ};
  dsk::gemm_fp8_p(p.rs->qq + (size_t)p.r0 * kQLora, p.rs->qs + (size_t)p.r0 * kQLora / 32, p.n, &qs, 1, kQLora, st);
  dsk::gemm_bf16_p(p.rs->y, p.n, w.p_wproj, kIdxHeads, kDim, p.rs->wpf, st);
  ops::round_bf16(p.rs->wpf, (size_t)p.n * kIdxHeads, st);  // a bf16 F.linear, as the decode step's
}

// The top-k of this rank's rows [i, i + n), all of one conversation.
void Model::Impl::index_scan_p(int L, int i, int n, int end, const attn::IndexKeys& ik, int* mine) {
  Prefill& p = *pf;
  const int ratio = ratio_of(L), *const pos = p.rs->pos + p.r0 + i;
  const size_t o = i;
  const uint16_t* const iq = U(p.rs->iq + o * kIdxQ);
  const float* const wpf = p.rs->wpf + o * kIdxHeads;
  int *const to = mine + o * kIdxTopk, *const pool = p.rs->pool + o * kPoolBlocks;
  uint16_t* const key = p.rs->topkey + o * kIdxTopk;
  if (reindex(L)) {  // layer 20's pool: a CTA per (2048 positions, row)
    attn::IndexScan sc;
    sc.blocks = pool;
    sc.nblocks = kPoolBlocks;
    const attn::IndexSel top{kIdxTopk, to, key, kIdxTopk};
    attn::index_fused(iq, wpf, pos, yarn(), n, ratio, ik, sc, kPoolBlocks * 8, scan().pkeys, kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{},
                      p.rs->counters + o, false, st);
  } else {  // every position so far: the prefill scan, a CTA per 256 positions and rows, in batches of rows
    const int max_scan = std::min(scan().stride, (end / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
    const attn::IndexQ q{p.rs->iqf + o * kIdxHeads * 64, p.rs->iqsc + o * kIdxHeads, p.rs->iqw + o * kIdxHeads};
    attn::index_q_prep(iq, wpf, pos, yarn(), q, nullptr, n, st);
    dsk::index_topk_p(q, pos, n, ratio, ik, max_scan, kIdxBatch, scan().pkeys, scan().stride, kIdxTopk, to, key, L == 20 ? scan().pbkeys : nullptr,
                      kPoolBlocks, pool, p.rs->poolkey + o * kPoolBlocks, st);
  }
}

// ---- the window ------------------------------------------------------------------------------------

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin, int unit, int row) {
  Prefill& p = *pf;
  constexpr size_t kv = kHead, sc = kHead / 32;
  if (unit < 0) unit = cur_unit;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    uint8_t* rk = ring_kv0[L] + unit * kRingKvBytes + slot * kv;
    uint8_t* rs = ring_sc0[L] + unit * kRingScBytes + slot * sc;
    uint8_t* lk = p.rs->lin_kv + (size_t)(row + q - base) * kv;
    uint8_t* ls = p.rs->lin_sc + (size_t)(row + q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, st));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters. `kind` is which join (0 the attention's, 1 the MoE's);
// with the join clock on, two events on the main stream bracket the wait: their distance is the time the stream stood
// at the join (0 when the comm stream had finished).
static void rs_join(Prefill& p, cudaStream_t st, int kind) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  const bool clk = p.jn_on && p.jn_n < Prefill::kJoinMax;
  if (clk) CUDA_CHECK(cudaEventRecord(p.ev_jn[p.jn_n][0], st));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
  if (clk) {
    CUDA_CHECK(cudaEventRecord(p.ev_jn[p.jn_n][1], st));
    p.jn_kind[p.jn_n++] = (uint8_t)kind;
  }
}

// ---- attention ---------------------------------------------------------------------------------------

// This rank's rows of wq_a, wkv and the compressor's projections.
void Model::Impl::attn_in_p(int L, int ncomp) {
  Prefill& p = *pf;
  const PLayer& g = p.pl[L];
  const int r0 = p.r0, n = p.n;
  const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.rs->qa + (size_t)r0 * kQLora, kQLora},
                              {g.wkv, g.skv, p.rs->kvx + (size_t)r0 * kHead, kHead}};
  dsk::gemm_fp8_p(p.rs->yq + (size_t)r0 * kDim, p.rs->ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
  if (ncomp) {
    dsk::gemm_bf16_p(p.rs->y, n, g.ckv, kHead, kDim, p.rs->ckvf + (size_t)r0 * kHead, st);
    if (ncomp > 1) dsk::gemm_bf16_p(p.rs->y, n, g.cgate, kHead, kDim, p.rs->cscf + (size_t)r0 * kHead, st);
    else ops::round_bf16(p.rs->ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);  // ratio 1: model.py projects in bf16
  }
}

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, const std::vector<uint32_t>*>>& snaps, int win_lo, int tail) {
  NVTX_RANGE("attn L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const bool rows = rowattn::by_rows(row_attn, L, M, Q, p.rs->cap);  // the attention by rows; else by heads
  const rowattn::Weights rw{g.wqb, g.sqb, g.woa, g.soa, g.wob, g.sob, g.sink};
  // this rank's rows of wq_a, wkv and the compressor (all of each), then every row by one all-gather
  const runup::Cut up = win_lo >= 0 ? runup::Cut{win_lo, a + M} : p.own_slice().up;  // win_lo: the replay, whose rows store nothing
  const int skip = runup::skip(up, a, M), ncomp = kv_src(L) && skip < M ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  if (n > 0) attn_in_p(L, ncomp);
  // the window: 127 positions before the chunk, then its own keys
  const int base = runup::base(up, a, attn::kWindow);
  const attn::Rope tab = L < 2 ? plain() : yarn();
  const attn::Window win{p.rs->lin_kv, p.rs->lin_sc, -1, base};
  if (n > 0) {  // packed before they travel
    attn::kv_write(U(p.rs->kvx + (size_t)r0 * kHead), U(w.kv_norm), p.rs->pos + r0, tab, win, nullptr, n, st);
    if (!rows) {
      attn::q_norm(U(p.rs->qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.rs->qr + (size_t)r0 * kQLora), n, st);
      dsk::act_quant(p.rs->qr + (size_t)r0 * kQLora, n, kQLora, p.rs->qq + (size_t)r0 * kQLora, p.rs->qs + (size_t)r0 * (kQLora / 32), st);
    }
  }
  uint8_t *const wk = p.rs->lin_kv + (size_t)(a - base) * kHead, *const wsc = p.rs->lin_sc + (size_t)(a - base) * (kHead / 32);
  const comm::AgSeg ag[6] = {{p.rs->qq + (size_t)r0 * kQLora, p.rs->qq, (size_t)Q * kQLora},
                             {p.rs->qs + (size_t)r0 * (kQLora / 32), p.rs->qs, (size_t)Q * (kQLora / 32)},
                             {wk + (size_t)r0 * kHead, wk, (size_t)Q * kHead},
                             {wsc + (size_t)r0 * (kHead / 32), wsc, (size_t)Q * (kHead / 32)},
                             {p.rs->ckvf + (size_t)r0 * kHead, p.rs->ckvf, (size_t)Q * kHead * 4},
                             {p.rs->cscf + (size_t)r0 * kHead, p.rs->cscf, (size_t)Q * kHead * 4}};
  if (rows) {  // the queries stay here; the rest travels while this rank's rows make theirs
    cs_after(p, st, 0);
    comm::allgather_multi(ch, ag + 2, 2 + ncomp, p.cs, dsk::prefill_rs_blocks());
    rowattn::queries(rw, w.q_norm, n, Q, p.rs->qa + (size_t)r0 * kQLora, p.rs->qr + (size_t)r0 * kQLora, p.rs->qq + (size_t)r0 * kQLora,
                     p.rs->qs + (size_t)r0 * (kQLora / 32), p.rs->q, st);
    rs_join(p, st, 0);
  } else {
    comm::allgather_multi(ch, ag, 4 + ncomp, st);
  }
  ring_copy(L, base, a, base, true);
  if (ncomp) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    attn::compressor_emit(p.rs->ckvf + (size_t)skip * kHead, p.rs->cscf + (size_t)skip * kHead, p.rs->pos + skip, M - skip, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc},
                          yarn(), k.compressed(), k.keys(), nullptr, 0, st);
  }
  // queries: wq_b; the index layers' top-k
  if (tail && (rows || idx_src(L))) die("model: the last rows' attention at layer %d, by rows or with its own index", L);
  const int s0 = tail ? M - tail : 0, nq = M - s0;  // the rows whose queries, attention and output are made
  if (!rows) {
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.rs->q + (size_t)s0 * kQ, kQ};
    dsk::gemm_fp8_p(p.rs->qq + (size_t)s0 * kQLora, p.rs->qs + (size_t)s0 * (kQLora / 32), nq, &qseg, 1, kQLora, st);
  }
  if (idx_src(L)) index_p(L, a, M, rows);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.rs->topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  if (rows) {
    // the widened window keys, in the place of another rank's rows of qa (by rows only this rank's are made): Q x 2,560 bytes hold (Q + 127) x 1,024 from 85 rows on
    uint8_t* wide = Q >= 128 ? reinterpret_cast<uint8_t*>(p.rs->qa + (rank == 0 ? (size_t)Q * kQLora : 0)) : nullptr;
    rowattn::attend(rw, n, Q, p.rs->q, p.rs->pos + r0, tab, win, ckv, tk ? tk + (size_t)r0 * kIdxTopk : nullptr, kmax, p.rs->oe(), p.rs->oes(), st, wide, runup::low(up));
  } else
    dsk::sparse_attn_p(U(p.rs->q + (size_t)s0 * kQ), p.rs->pos + s0, nq, tab, win, ckv, tk ? tk + (size_t)s0 * kIdxTopk : nullptr, kmax, w.sink, p.rs->oe() + (size_t)s0 * kQ,
                       p.rs->oes() + (size_t)s0 * (kQ / 32), st,
                       runup::low(up));
  // the window's last 256 positions back into the ring; snapshots of it inside the chunk
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    bk_copy(*sn.second, snap_kv_off(L), p.rs->lin_kv + off * kHead, kSnapKv, true);
    bk_copy(*sn.second, snap_sc_off(L), p.rs->lin_sc + off * (kHead / 32), kSnapSc, true);
  }
  if (rows) {  // by rows: every group's wo_a and wo_b are this rank's work, nothing travels
    rowattn::output(rw, n, Q, p.rs->oe(), p.rs->oes(), p.rs->oqa, p.rs->osa, p.rs->part, p.rs->sub, st);
    ablit_input_p(L, n, Q, p.rs->oqa, p.rs->osa, p.rs->sub);
  } else if (tail) {
    attn_out_last(L, M, tail);
  } else {
    attn_out_p(L, M);
  }
  if (n > 0) {
    ablit::rows_bf16_lam(U(p.rs->sub), n, kDim, ab, L, pf_ablit, st);  // these rows' whole sums
    boundary_p(n, p.rs->sub, p.rs->x, p.rs->a_post, p.rs->a_comb, p.rs->a_pre, p.rs->mid, L, 1, p.rs->pm, p.rs->f_post, p.rs->f_comb);
  }
}

// the output of the pass's last `tail` rows
void Model::Impl::attn_out_last(int L, int M, int tail) {
  Prefill& p = *pf;
  const int Q = p.rq, r0 = p.r0, n = p.n, q = tail / kRanks;
  CUDA_CHECK(cudaMemcpyAsync(p.rs->oe(), p.rs->oe() + (size_t)(M - tail) * kQ, (size_t)tail * kQ, cudaMemcpyDeviceToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.rs->oes(), p.rs->oes() + (size_t)(M - tail) * (kQ / 32), (size_t)tail * (kQ / 32), cudaMemcpyDeviceToDevice, st));
  p.rq = q, p.r0 = rank * q, p.n = q;
  attn_out_p(L, tail);
  p.rq = Q, p.r0 = r0, p.n = n;
  if (rank == kRanks - 1) CUDA_CHECK(cudaMemcpyAsync(p.rs->sub + (size_t)(n - q) * kDim, p.rs->sub, (size_t)q * kDim * 2, cudaMemcpyDeviceToDevice, st));
}

// Output projections, by heads: wo_a on every row; then wo_b
// on this rank's rows with every rank's slice, whose inputs an
// all-to-all brings while this rank's own computes. The bf16
// partials are added in rank order.
void Model::Impl::attn_out_p(int L, int M) {
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  dsk::gemm_woa8_p(p.rs->oe(), p.rs->oes(), M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, p.rs->oq, p.rs->os, st);
  // DSGB10_PF_WOB_DIST (adapted from tu95/tu95-dgx-ds4.1, MIT),
  // up to p.wob_dist rows: each rank multiplies every row of its
  // wo_a output by its own slice of wo_b, the bf16 partials go
  // in one all-to-all (through the queries' q buffer), and the
  // rank adds those of its rows in rank order: the served form's
  // bits (test_kernels wobdist).
  if (p.wob_dist > 0 && M <= p.wob_dist && (size_t)4 * Q * kDim <= (size_t)p.rs->cap * kQ &&
      (size_t)Q * kDim * 2 * kRanks <= ch.cap) {
    const dsk::Fp8Seg mine{g.wob + (size_t)rank * kDim * kOPart, g.sob + (size_t)rank * (kDim / 32) * (kOPart / 32), p.rs->q, kDim};
    dsk::gemm_fp8_p(p.rs->oq, p.rs->os, M, &mine, 1, kOPart, st);
    const comm::A2aSeg wseg{p.rs->q, (size_t)kDim * 2, p.rs->part, (size_t)kDim * 2, (size_t)kDim * 2};
    comm::alltoall_rows(ch, &wseg, 1, Q, st, dsk::prefill_rs_blocks());
    if (n > 0) dsk::sum4_bf16_p(p.rs->part, (size_t)Q * kDim, (size_t)n * kDim, p.rs->sub, st);
    if (ab.slot_input(ablit::slot_of(pf_ablit), L)) {  // a collective: every rank takes part
      ablit::input_dots(ab, L, M, p.rs->oq, p.rs->os, pf_ablit, st);
      comm::allgather(ch, ab.c_part, ab.c_all, (size_t)((M + 1) & ~1) * ablit::kK * 4, st);
      ablit::input_apply_bf16(U(p.rs->sub), n, kDim, r0, M, ab, L, pf_ablit, st);
    }
  } else {
    cs_after(p, st, 0);
    const comm::A2aSeg oa[2] = {{p.rs->oq, kOPart, p.rs->oqa, kOPart, kOPart},
                                {p.rs->os, kOPart / 32, p.rs->osa, kOPart / 32, kOPart / 32}};
    comm::alltoall_rows(ch, oa, 2, Q, p.cs, dsk::prefill_rs_blocks());
    auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
      const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                            p.rs->part + (size_t)k * Q * kDim, kDim};
      dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
    };
    if (n > 0) wob(rank, p.rs->oq + (size_t)r0 * kOPart, p.rs->os + (size_t)r0 * (kOPart / 32));
    rs_join(p, st, 0);
    if (n > 0) {
      for (int k = 0; k < kRanks; ++k)
        if (k != rank) wob(k, p.rs->oqa + (size_t)k * Q * kOPart, p.rs->osa + (size_t)k * Q * (kOPart / 32));
      dsk::sum4_bf16_p(p.rs->part, (size_t)Q * kDim, (size_t)n * kDim, p.rs->sub, st);
      ablit_input_p(L, n, Q, p.rs->oqa, p.rs->osa, p.rs->sub, p.rs->oq + (size_t)r0 * kOPart, p.rs->os + (size_t)r0 * (kOPart / 32));
    }
  }
}

// The edit through wo_b's input; own_q, own_s: this rank's quarter, if apart
void Model::Impl::ablit_input_p(int L, int n, int Q, const uint8_t* xq, const uint8_t* xs, __nv_bfloat16* sub, const uint8_t* own_q, const uint8_t* own_s) {
  ablit::Input4 x;
  for (int k = 0; k < kRanks; ++k) x.xq[k] = xq + (size_t)k * Q * kOPart, x.xs[k] = xs + (size_t)k * Q * (kOPart / 32);
  if (own_q) x.xq[rank] = own_q, x.xs[rank] = own_s;
  ablit::input_rows_bf16_lam(U(sub), n, kDim, x, ab, L, pf_ablit, st);
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
//
// DSGB10_PF_OVL_FFN, passes of kOvlFfnRows rows or more (Adapted from tu95/tu95-dgx-ds4.1, MIT): the main stream waits at the
// all-gather of every row's act_quant and routes before the MoE, and the shared expert needs only the act_quant. So the gather goes
// out in two parts on the comm stream (the same bytes, in the same order within each), and the main stream works while each is in flight:
//   1. yq / ys travel while it runs the gate, the router and the shared expert for this rank's own rows;
//   2. ridx / rwts travel while it runs the shared expert for the other rows (those before this rank's and those after),
// and the MoE then runs without its shared-expert phase. A row of the shared expert is the same 576 columns through the same
// kernel whichever rows it is launched with (moe_shared_rows), and what follows it (bucketing, up, down, the combine, the
// abliteration's dots of the shared expert's output) finds the workspace whole: the bits of one launch of all the rows.
// Every rank issues the same two collectives (the switch is compared across the ranks at the start; a pass's rows are the same).
void Model::Impl::ffn_p(int L, int M, int one) {
  NVTX_RANGE("ffn L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const bool ovl = p.ovl_ffn && M >= kOvlFfnRows;
  auto route = [&] {  // the gate and routes of this rank's rows
    if (n == 0) return;
    dsk::gemm_bf16_p(p.rs->y, n, w.gate, kExperts, kDim, p.rs->gl, st);
    dsk::router_topk(p.rs->gl, w.gate_bias, n, kExperts, p.rs->ridx + (size_t)r0 * kTopK, p.rs->rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (!img_span.empty() && w.gate_bias_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.rs->gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                         p.rs->ridx + (size_t)(r0 + i0) * kTopK, p.rs->rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  };
  if (ovl) {
    const comm::AgSeg agy[2] = {{p.rs->yq + (size_t)r0 * kDim, p.rs->yq, (size_t)Q * kDim},
                                {p.rs->ys + (size_t)r0 * (kDim / 32), p.rs->ys, (size_t)Q * (kDim / 32)}};
    cs_after(p, st, 0);  // the comm stream continues after the boundary that produced yq / ys
    if (!comm::allgather_placed(ch, agy, 2, p.cs)) comm::allgather_multi(ch, agy, 2, p.cs, dsk::prefill_rs_blocks());
    route();
    if (n > 0) dsk::moe_shared_rows(p.rs->yq, p.rs->ys, r0, n, M, kExperts, w.moe, p.rs->moe_ws, st);
    rs_join(p, st, 2);  // every row's yq / ys are here
    const comm::AgSeg agr[2] = {{p.rs->ridx + (size_t)r0 * kTopK, p.rs->ridx, (size_t)Q * kTopK * 4},
                                {p.rs->rwts + (size_t)r0 * kTopK, p.rs->rwts, (size_t)Q * kTopK * 4}};
    cs_after(p, st, 1);  // after the router
    comm::allgather_multi(ch, agr, 2, p.cs, dsk::prefill_rs_blocks());
    if (r0 > 0) dsk::moe_shared_rows(p.rs->yq, p.rs->ys, 0, std::min(r0, M), M, kExperts, w.moe, p.rs->moe_ws, st);
    if (r0 + n < M) dsk::moe_shared_rows(p.rs->yq, p.rs->ys, r0 + n, M - (r0 + n), M, kExperts, w.moe, p.rs->moe_ws, st);
    rs_join(p, st, 2);  // every row's routes are here
  } else {
    route();
    // every row's act_quant and routes for the MoE
    const comm::AgSeg ag[4] = {{p.rs->yq + (size_t)r0 * kDim, p.rs->yq, (size_t)Q * kDim},
                               {p.rs->ys + (size_t)r0 * (kDim / 32), p.rs->ys, (size_t)Q * (kDim / 32)},
                               {p.rs->ridx + (size_t)r0 * kTopK, p.rs->ridx, (size_t)Q * kTopK * 4},
                               {p.rs->rwts + (size_t)r0 * kTopK, p.rs->rwts, (size_t)Q * kTopK * 4}};
    comm::allgather_multi(ch, ag, 4, st);
  }
  for (int r = 0; one >= 0 && r < M; ++r) {  // the caller reads row `one` only
    if (r == one) continue;
    CUDA_CHECK(cudaMemcpyAsync(p.rs->ridx + (size_t)r * kTopK, p.rs->ridx + (size_t)one * kTopK, kTopK * 4, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.rs->rwts + (size_t)r * kTopK, p.rs->rwts + (size_t)one * kTopK, kTopK * 4, cudaMemcpyDeviceToDevice, st));
  }
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  // the MoE (bucketing, shared expert, up), then down in column groups. Each group's combine and its
  // reduce-scatter by rows (fp32 sums in rank order, rounded to bf16) run as one kernel on the comm
  // stream under the next group's down; for chunks whose combine runs inside the down kernel
  // (moe_prefill_fuses), each group's fp32 outputs are reduce-scattered instead
  dsk::MoePCfg mc;
  mc.phases = ovl ? 1 | 4 : 1 | 2 | 4;  // the shared expert is done when the gather was overlapped
  dsk::moe_prefill(p.rs->yq, p.rs->ys, M, p.rs->ridx, p.rs->rwts, kExperts, w.moe, p.rs->moe_ws, p.ymoe, st, mc);
  const bool fuses = dsk::moe_prefill_fuses(M);
  // The groups' columns. A group's sums travel under the next
  // group's down: the last group is small. Where the combine
  // goes with them, the first is. With few rows a trip has no
  // bytes: equal groups.
  static constexpr int kFused[kColGroups] = {2176, 1664, 896, 384}, kSplit[kColGroups] = {384, 1152, 1664, 1920};
  for (int c = 0, col = 0; c < kColGroups; col += mc.cols, ++c) {
    mc.phases = fuses ? 8 | 16 : 8, mc.col0 = col, mc.cols = M > 4096 || M < 1200 ? kGroupCols : fuses ? kFused[c] : kSplit[c];
    dsk::moe_prefill(p.rs->yq, p.rs->ys, M, p.rs->ridx, p.rs->rwts, kExperts, w.moe, p.rs->moe_ws, p.ymoe, st, mc);
    cs_after(p, st, c);
    if (fuses)
      comm::reduce_scatter_rows_f32(ch, p.ymoe + mc.col0, kDim, p.ysum + mc.col0, kDim, Q, mc.cols, p.cs,
                                    dsk::prefill_rs_blocks());
    else
      dsk::moe_combine_rs(ch, p.rs->moe_ws, M, kExperts, Q, mc.col0, mc.cols, p.rs->sub, kDim, p.cs, dsk::prefill_comb_blocks());
  }
  rs_join(p, st, 1);
  // the abliteration's shared-expert share: every rank's dot products of every row (each rank holds its 576 of the
  // intermediate units), gathered on every rank (a collective: a rank without rows of its own takes part)
  const int ab_slot = ablit::slot_of(pf_ablit);
  const bool ab_sh = ab.slot_shexp(ab_slot, L);
  if (ab_sh) {
    const uint8_t *hq, *hs;
    dsk::moe_prefill_shared(p.rs->moe_ws, M, kExperts, &hq, &hs);
    ablit::shexp_dots(ab, L, M, hq, 576, hs, 18, st, ab_slot);
    comm::allgather(ch, ab.c_part, ab.c_all, (size_t)((M + 1) & ~1) * ablit::kK * 4, st);
  }
  if (n == 0) return;
  if (fuses) ops::f32_to_bf16(p.ysum, p.rs->sub, n * kDim, st);
  if (ab_sh) ablit::shexp_apply_bf16(U(p.rs->sub), n, kDim, r0, M, ab, L, pf_ablit, st);
  if (ab.slot_ffn_all(ab_slot, L)) ablit::ffn_rows_bf16_lam(U(p.rs->sub), n, kDim, ab, L, pf_ablit, st);
  // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
  // layer only the head's collapse
  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;
  boundary_p(n, p.rs->sub, p.rs->mid, p.rs->f_post, p.rs->f_comb, p.rs->pm, L + 1 < kLayers ? p.rs->x : nullptr, nL, 0, p.rs->a_pre, p.rs->a_post,
             p.rs->a_comb);
}

// The last layer's experts run on the last row only: the head reads no other.
// Each rank keeps two rows, an exchange unit.
void Model::Impl::ffn_last_p(int M) {
  Prefill& p = *pf;
  constexpr int q = 2;
  const int Q = p.rq, r0 = p.r0, n = p.n, a = p.a_cur, own = (M - 1) / Q, last = M - own * Q, k = last >= 2 * q ? q : 1;
  const int m = rank < own ? q : rank == own ? k : 0, i = n - m, to = rank * q;
  if (!feat_dir().empty() || routes_dumped()) return ffn_p(kLayers - 1, M);  // the dumps take every row
  auto row = [&](auto* buf, size_t w, int src, int dst, int cnt) {
    if (cnt > 0 && src != dst) CUDA_CHECK(cudaMemcpyAsync(buf + (size_t)dst * w, buf + (size_t)src * w, (size_t)cnt * w * sizeof(*buf), cudaMemcpyDeviceToDevice, st));
  };
  row(p.rs->y, kDim, i, 0, m), row(p.rs->yq, kDim, r0 + i, to, m), row(p.rs->ys, kDim / 32, r0 + i, to, m);
  row(p.rs->mid, kHcDim, i, 0, m), row(p.rs->pm, kHc, i, 0, m), row(p.rs->f_post, kHc, i, 0, m), row(p.rs->f_comb, kHc * kHc, i, 0, m);
  p.rq = q, p.r0 = to, p.n = m, p.a_cur = a + r0 + i - to;  // the position of this rank's first row
  ffn_p(kLayers - 1, own * q + k, own * q + k - 1);
  row(p.rs->yraw, kDim, m - 1, n - 1, std::min(m, 1));  // where the head looks for it
  p.rq = Q, p.r0 = r0, p.n = n, p.a_cur = a;
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
void detail::ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.rs->x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.rs->y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.rs->yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.rs->ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.rs->a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.rs->a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.rs->a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  const int skip = runup::skip(p.own_slice().up, p.a_cur, M);
  if (skip == M) return;
  if (p.n > 0) {
    dsk::gemm_bf16_p(p.rs->y, p.n, p.pl[L].ckv, kHead, kDim, p.rs->ckvf + (size_t)p.r0 * kHead, st);
    ops::round_bf16(p.rs->ckvf + (size_t)p.r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
  }
  const KvSrc& k = kvs[kv_slot(L)];
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  if (!skip) {
    // each rank makes its own rows' entries (one a row) and sends those: rank j holds the rows from j rq on, the last ones fewer or none
    if (p.n > 0)
      attn::compressor_emit(p.rs->ckvf + (size_t)p.r0 * kHead, nullptr, p.rs->pos + p.r0, p.n, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, yarn(), k.compressed(), k.keys(),
                            nullptr, 0, st);
    uint8_t* const all = reinterpret_cast<uint8_t*>(p.rs->cscf);  // no scores at this layer
    const size_t piece = (size_t)p.rq * attn::kCompEntryBytes;
    attn::compressor_piece(k.compressed(), k.keys(), (uint32_t)(p.a_cur + p.r0), p.n, all + rank * piece, true, st);
    const comm::AgSeg own{all + rank * piece, all, piece};
    comm::allgather_multi(ch, &own, 1, st);
    for (int j = 0; j < kRanks; ++j)
      if (j != rank) attn::compressor_piece(k.compressed(), k.keys(), (uint32_t)(p.a_cur + j * p.rq), std::min(p.rq, M - j * p.rq), all + j * piece, false, st);
    return;
  }
  const comm::AgSeg ag{p.rs->ckvf + (size_t)p.r0 * kHead, p.rs->ckvf, (size_t)p.rq * kHead * 4};
  comm::allgather_multi(ch, &ag, 1, st);
  attn::compressor_emit(p.rs->ckvf + (size_t)skip * kHead, p.rs->cscf + (size_t)skip * kHead, p.rs->pos + skip, M - skip, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, yarn(),
                        k.compressed(), k.keys(), nullptr, 0, st);
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  p.ced.keep(a, M, p.rq, pf_who);
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's 32 from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
void Model::Impl::ced_replay(int P, const std::vector<std::pair<int, const std::vector<uint32_t>*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  Prefill& p = *pf;
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  if (const int q = p.ced.missing(P, pf_who); q >= 0) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  // runs of consecutive slots from one rank
  auto runs = [&](int i0, int i1, auto&& f) {
    for (int i = i0; i < i1;) {
      const int slot = (s + i) % kReplay, src = p.ced.src[slot];
      int cnt = 1;
      while (i + cnt < i1 && slot + cnt < kReplay && p.ced.src[slot + cnt] == src) ++cnt;
      f(i, slot, src, cnt);
      i += cnt;
    }
  };
  // each rank gets the records of its own rows
  uint8_t *const in = p.ced_gath, *const out = p.ced_gath + (size_t)kReplay * kCedRow;
  runs(0, M, [&](int i, int slot, int src, int cnt) {
    if (src == rank)
      CUDA_CHECK(cudaMemcpyAsync(out + (size_t)i * kCedRow, p.ced_rows + (size_t)slot * kCedRow, (size_t)cnt * kCedRow, cudaMemcpyDeviceToDevice, st));
  });
  const comm::A2aSeg rec{out, kCedRow, in, kCedRow, kCedRow};
  comm::alltoall_rows(ch, &rec, 1, p.rq, st);
  runs(p.r0, p.r0 + p.n, [&](int i, int, int src, int cnt) { ced_copy(p, in + (size_t)(src * p.rq + i - p.r0) * kCedRow, i - p.r0, cnt, false, st); });
  ops::iota(p.rs->pos, s, M, st);
  for (int L = 20; L < kLayers; ++L) {
    if (L <= kSpecLayer0 && pause_at(L)) return;
    NVTX_RANGE("rep L%02d", L);
    // here x holds this rank's replay rows' layer-L input (DSpark's hidden-state hook, a = s, M = 128)
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    // the head reads the last row: the last layer does 2 rows a rank
    const int tail = L + 1 == kLayers && feat_dir().empty() && !routes_dumped() ? 2 * kRanks : 0;
    attention_p(L, s, M, snaps, s, tail);
    if (L + 1 < kLayers) ffn_p(L, M);
    else ffn_last_p(M);
  }
}

// ---- the prompt's log-probabilities -----------------------------------------------------------------

// This rank's part of a row's log softmax.
static __global__ void k_score(const float* logits, int n, int v0, const int* want, Prefill::Score* out) {
  __shared__ double part[32];
  __shared__ int first[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x / 32, r = blockIdx.x;
  const float* l = logits + (size_t)r * n;
  float m = -INFINITY;
  for (int i = tid; i < n; i += blockDim.x) m = fmaxf(m, l[i]);
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) part[warp] = m;
  __syncthreads();
  for (int k = 0; k < warps; ++k) m = fmaxf(m, (float)part[k]);
  __syncthreads();
  double s = 0;
  int at = n;
  for (int i = tid; i < n; i += blockDim.x) {
    s += expf(l[i] - m);
    if (l[i] == m && i < at) at = i;
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o), at = min(at, __shfl_xor_sync(0xffffffffu, at, o));
  if (lane == 0) part[warp] = s, first[warp] = at;
  __syncthreads();
  if (tid == 0) {
    double t = 0;
    for (int k = 0; k < warps; ++k) t += part[k], at = min(at, first[k]);
    const int w = want[r] - v0;
    out[r] = {m, (float)t, w >= 0 && w < n ? l[w] : -INFINITY, v0 + at};
  }
}

// The rows of an all-layer pass through the head, in batches.
void Model::Impl::score_rows(int a, int M) {
  NVTX_RANGE("score");
  Prefill& p = *pf;
  const int Q = p.rq;
  if (kRanks * Q > p.score_cap) die("model: %d rows to score, room for %d", kRanks * Q, p.score_cap);
  std::vector<int32_t> want((size_t)kRanks * Q, -1);
  for (int r = 0; r < M && a + r + 1 < hist.end(); ++r) want[r] = hist.at(a + r + 1);
  CUDA_CHECK(cudaMemcpyAsync(p.sc_want, want.data(), want.size() * 4, cudaMemcpyHostToDevice, st));  // pageable: staged before the call returns
  for (int i = 0; i < Q; i += Prefill::kScoreRows) {
    const int b = std::min<int>(Prefill::kScoreRows, Q - i);
    comm::allgather(ch, p.rs->yraw + (size_t)i * kDim, p.sc_gath, (size_t)b * kDim * 2, st);
    for (int k = 0; k < kRanks; ++k) {
      const int row = k * Q + i, rows = std::min(b, M - row);
      if (rows < 1) continue;
      const bf16* x = p.sc_gath + (size_t)k * b * kDim;
      if (head_coded) dsk::gemv_bf16x_norm(x, norm_w, kNormEps, rows, head, kVocabPart, kDim, logits, nullptr, chead, st);
      else dsk::gemv_bf16_norm(x, norm_w, kNormEps, rows, head, kVocabPart, kDim, logits, nullptr, chead, st);
      k_score<<<rows, 512, 0, st>>>(logits, kVocabPart, kVocabPart * rank, p.sc_want + row, p.sc_mine + row);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  comm::allgather(ch, p.sc_mine, p.sc_all, (size_t)kRanks * Q * sizeof(Prefill::Score), st);
  CUDA_CHECK(cudaMemcpyAsync(p.sc_host, p.sc_all, (size_t)kRanks * kRanks * Q * sizeof(Prefill::Score), cudaMemcpyDeviceToHost, st));
  p.score_a = a, p.score_n = std::min(M, hist.end() - 1 - a);
}

// ---- a chunk ---------------------------------------------------------------------------------------

void Model::Impl::prefill_use(int rows_set) {
  Prefill& p = *pf;
  if (rows_set == 1 && pf_big_ready()) {
    p.rs = &p.big;
  } else if (rows_set == 0) {
    p.rs = &p.rows;
  } else {
    die("model: prefill on row set %d, which this rank does not hold (%s)", rows_set, rows_set == 1 ? "the lent set is not whole" : "no such set");
  }
}

// this chunk's Engram lookups, unless prefill_lookup() started them
int Model::Impl::prefill_set(int a, int M, std::vector<engram::Request>* later) {
  Prefill& p = *pf;
  int set = -1;
  for (int k = 0; k < 2; ++k)
    if (p.rs->e_pos0[k] == a && p.rs->e_n[k] == M && p.rs->e_unit[k] == cur_unit && p.rs->e_ep[k] == hist_ep[cur_unit]) set = k;
  if (set < 0) {  // after the drain either set is free on the device
    set = 1 - p.rs->e_last;
    prefill_engram(a, M, set, later);
  }
  if (store) store->needed();
  p.rs->e_last = set;
  return set;
}

// The embeddings of a pass's rows (own_rows.h)
void Model::Impl::embed_p(const std::vector<int32_t>& tok) {
  Prefill& p = *pf;
  const int M = (int)tok.size(), bad = embed_shard::first_bad_id(tok.data(), M), Q4 = kRanks * p.rs->Q;
  if (bad >= 0) die("model: a prompt pass of %d rows: token id %d at row %d is outside the vocabulary", M, tok[bad], bad);
  int crossing = 0;
  const int most = own::token_rows(tok.data(), M, p.rq, rank, kVocab, embed_shard::owner, p.rs->tok_h, p.rs->tok_h + Q4, &crossing);
  embed_sent += kRanks * (kRanks - 1) * most, embed_needed += crossing;
  CUDA_CHECK(cudaMemcpyAsync(p.rs->tok, p.rs->tok_h, (size_t)(Q4 + p.rs->Q) * 4, cudaMemcpyHostToDevice, st));
  ops::embed_send(embed, rank, p.rs->tok, kRanks * most, p.rs->part, st);
  const comm::A2aSeg es{p.rs->part, (size_t)kDim * 2, p.rs->mid, (size_t)kDim * 2, (size_t)kDim * 2};
  comm::alltoall_rows(ch, &es, 1, most, st);
  ops::embed_pick(p.rs->mid, p.rs->tok + Q4, p.n, p.rs->x, p.rs->pm, st);
}

void Model::Impl::rows_in(int a, int M) {
  Prefill& p = *pf;
  std::vector<int32_t> tok(hist.data() + (a - hist.base), hist.data() + (a - hist.base) + M);
  p.a_cur = a;
  if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
    for (int32_t& t : tok)
      if (t < 0) t = 129264;
  ops::iota(p.rs->pos, a, M, st);
  embed_p(tok);
  // vision: each rank holds its quarter of every image row (img_rows.h), and a row is injected on the rank whose row of the
  // piece it is. Quarters go to each row's owner in one all-to-all.
  // Every rank takes part when any row of the piece is an image's (the view and the piece are the same on every rank).
  bool reach = false;
  imgrows::ByOwner count(p.rq, kRanks), put(p.rq, kRanks);
  img_runs(a, M, [&](size_t, int i0, int i1) {
    reach = true;
    count.run(i0, i1, [](int, int, int, int) {});
  });
  if (reach) {
    const int block = count.block();
    uint8_t* const pack = reinterpret_cast<uint8_t*>(p.rs->part);
    img_runs(a, M, [&](size_t k, int i0, int i1) {
      // an image encoded in the engine is encoded before the first chunk that reaches its span (serve.cpp): a span reached with its rows
      // unwritten is a bug in that rule, and the engine stops
      if (!vit_span_written(img_key, k)) die("model: the prefill at position %d reached image %zu of flight %d before its rows were written", a, k, img_key);
      put.run(i0, i1, [&](int d, int at, int i, int n) {
        const size_t row = img_row0[k] + (size_t)(a + i - img_span[k].first);
        imgrows::runs(row, row + (size_t)n, [&](size_t r, size_t cnt) {  // 819 quarters to a number
          CUDA_CHECK(cudaMemcpyAsync(pack + (size_t)(d * block + at + (r - row)) * imgrows::kQuarterBytes, img_row(img_key, r), cnt * imgrows::kQuarterBytes,
                                     cudaMemcpyDeviceToDevice, st));
        });
      });
    });
    const comm::A2aSeg is{p.rs->part, imgrows::kQuarterBytes, p.rs->mid, imgrows::kQuarterBytes, imgrows::kQuarterBytes};
    comm::alltoall_rows(ch, &is, 1, block, st);
    int at = 0;  // this rank's image rows so far, as packed
    if (p.n > 0)
      img_runs(a + p.r0, p.n, [&](size_t, int i0, int i1) {
        ops::inject_quarters(p.rs->mid, block, at, i1 - i0, p.rs->x + (size_t)i0 * kHcDim, st);
        at += i1 - i0;
      });
  }
}

// A slice's end, before layer L; prefill_resume and prefill_drop go on here.
bool Model::Impl::pause_at(int L) {
  Prefill& p = *pf;
  Prefill::Slice& s = p.own_slice();
  if (s.cut <= 0 || s.cut != s.base + L) return false;
  comm_join();
  Prefill::Rows* const rs = p.rs;
  const int rq = p.rq, r0 = p.r0, n = p.n, a = p.a_cur, end = p.ced.end, slot = cur_slot;
  const uint64_t who = pf_who;
  const float ablit = pf_ablit;
  s.cut = 0, s.layer = s.base + L, s.was = true;
  s.co.pause();
  if (cur_slot != slot) die("model: a paused chunk of slot %d resumed in slot %d", slot, cur_slot);
  s.layer = 0;
  p.rs = rs, p.rq = rq, p.r0 = r0, p.n = n, p.a_cur = a;
  p.ced.resumed(end);  // another chunk ran: its kept rows are not this prompt's
  pf_who = who;
  pf_ablit = ablit, sf = slot_fac[cur_slot];
  if (s.drop) return true;
  comm_after();  // the comm stream starts behind the steps queued since: its first kernel may read the ring's next number (k_band_mark)
  return false;
}

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced, float ablit, int rows_set) {
  NVTX_RANGE("chunk a=%d M=%d%s%s", a, M, ced ? " ced" : "", sp ? " sample" : "");
  if (!bound) die("model: prefill before bind");
  sf = slot_fac[cur_slot];  // a batch step before it may have left another factor
  pf_who = CedKept::who_of(handle, cur_slot);  // whose the rows this chunk keeps and replays are
  pf_ablit = ab.on ? ablit : 0.f;  // every rank gets the same command, so every rank takes the same branches
  if (pf_ablit != 0.f) ablit::reserve(ab, ced ? std::max(M, kReplay) : M);
  prefill_alloc();
  prefill_use(rows_set);
  Prefill& p = *pf;
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE: every rank reads it before it chooses
  bool two = false;  // more rows than one set holds: two passes together, or one after the other
  if (rows_set == 1 && M > p.rs->cap && two_ready() && M <= p.big.cap + p.two.cap) {
    two = two_fits(M, ced);
    if (two) {
      drain();  // before the lookups: either set is free
      two = pair_lookups(a, M);
    }
    if (!two) {
      // not all the set holds when the second part would be shorter than the replay, whose rows must be its own: a chunk read while it is paused drops the first part's
      const int first = M - p.big.cap < kReplay ? p.big.cap - 1024 : p.big.cap;
      std::vector<int> s0, s1;
      for (const int s : snap_pos) (s <= a + first ? s0 : s1).push_back(s);
      Prefill::Slice& sl = p.own_slice();
      sl.layers = sl.base + 2 * kEncoderLayers, sl.rows = first;
      prefill(a, first, nullptr, handle, s0, ced, ablit, rows_set);
      if (sl.drop) return ~0ull;
      sl.base += kEncoderLayers, sl.rows = M - first;
      return prefill(a + first, M - first, sp, handle, s1, ced, ablit, rows_set);
    }
  }
  const int half = rows_set == 1 && !two && M <= p.rs->cap ? halves_first(M, ced) : 0;  // one piece as two passes in the same set
  two |= half > 0;
  if (M < 1 || (M > p.rs->cap && !two) || a < 0 || a + M > slot_ctx_[cur_slot]) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  ensure_mapped(cur_slot, a + M - 1);  // the chunk's entries and the Reindex layers' over-read, before any work is queued
  if (hist.end() < a + M) die("model: prefill [%d, %d) with %d tokens", a, a + M, hist.end());
  if (a < hist.base) die("model: prefill [%d, %d), history held from %d", a, a + M, hist.base);
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  const runup::Cut up = p.own_slice().up;
  if (const char* const why = runup::refused(up, a, M, ced, sp != nullptr, kReplay)) die("model: a prefill of [%d, %d) read from %d, new from %d: %s", a, a + M, up.from, up.first, why);
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  const int set = two ? -1 : prefill_set(a, M);
  std::vector<std::pair<int, const std::vector<uint32_t>*>> snaps;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    if (s < up.first) die("model: snapshot at %d before the first new row %d", s, up.first);
    if (const std::vector<uint32_t>* b = state_snap_buf(handle, s)) {  // none: no room
      // a pass of the encoder writes layers 0-19 of it: the rest reads as zero on every rank, whatever its numbers held
      if (ced && !(sp && s == a + M)) bk_zero(*b, core->snap_bytes());
      snaps.emplace_back(s, b);
    }
  }
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  p.jn_n = 0, p.jn_on = p.stall;
  if (p.stall) {  // the pair's own cost: two records with nothing between them
    CUDA_CHECK(cudaEventRecord(p.ev_fl[0], st));
    CUDA_CHECK(cudaEventRecord(p.ev_fl[1], st));
  }
  if (!two) rows_in(a, M);
  p.ced.chunk(a, M, ced);
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  if (two) two_encode(a, M, snaps, half);
  for (int L = 0; L < (two ? 0 : ced ? 20 : kLayers); ++L) {
    if (L <= kSpecLayer0 && pause_at(L)) break;
    NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
    bool fresh = L == 0;
    if (engram_layer(L) && store) {
      const Lookups of{p.rs, set};
      engram_fetch(L, &of, 1, st);
      engram_apply_p(L, set);
      fresh = true;
    }
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.rs->x, nullptr, nullptr, p.rs->pm, nullptr, L, 0, p.rs->a_pre, p.rs->a_post, p.rs->a_comb);
    if (spec) spec_prefill_hidden(L, a, M, snap_pos);  // DSpark: main_hidden of the rows its windows take
    if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);  // drafter2: feature dump
    attention_p(L, a, M, snaps);
    if ((opt.wave_probe >> L & 1) && a == opt.wave_probe_at) wave_probe(L, a, M);
    if (L + 1 < kLayers || p.score || (!sp && !feat_dir().empty())) ffn_p(L, M);
    else if (sp) ffn_last_p(M);  // a piece before the last: nothing reads its experts' output
  }
  const auto next_slot = [&] {
    const int now = (int)(n_steps % ops::kOutSlots);
    if (now == slot) return;
    slot = now;
    CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  };
  next_slot();
  if (!two) p.rs->e_pos0[set] = -1;  // used
  p.jn_on = false;     // the replay's layers are not the join clock's
  const auto dropped = [&] {
    if (!p.own_slice().drop) return false;
    p.ced.end = -1, p.score = p.split_ok = false;
    return true;
  };
  if (dropped()) return ~0ull;
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + (a - hist.base), st);  // drafter2: feature dump
  if (ced) {
    if (!two) ced_project(M), ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, const std::vector<uint32_t>*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      ced_replay(a + M, at_end);
      if (dropped()) return ~0ull;
      next_slot();
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  const int Mh = ced ? kReplay : M;  // the rows of the pass the head reads
  uint64_t n = ~0ull;
  if (sp) {  // the last row through the head and the sampling, as a step of one row
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    comm::allgather(ch, p.rs->yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    prompt_end_last(0, last);
    n = head_row(last, a + M, *sp);
  }
  if (p.score) p.score = false, score_rows(a, M);
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, ced, sp);  // into the draft module's windows
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  p.split_ok = !(p.own_slice().inside && p.own_slice().was);
  hist.prefilled(a + M);  // the prompt's last chunk: the history may be trimmed (Model::trim_history)
  return n;
}

// A prompt's last row through the head and the sampling, as a step of one row.
uint64_t Model::Impl::head_row(const bf16* last, int end, const Sampling& sp) {
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  const int32_t t = hist.at(end - 1) < 0 ? 129264 : hist.at(end - 1);  // vision: -1 marks an image position
  next_in(n, 1, end - 1, &t, sp);
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
  else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
  n_steps = n + 1;
  return n;
}

// ---- kept ends of prompts (server/kept_end.h): row, then carry ----
namespace {
constexpr size_t kEndRow = (size_t)kDim * 2, kEndCarry = (size_t)kHead * 4;  // bytes: the row, one source's carry (twice: keys, scales)
constexpr size_t kEndEntry = kEndRow + 2 * kKvSlots * kEndCarry;
}  // namespace

void Model::Impl::prompt_end_alloc() {
  pe_last = dalloc<bf16>((size_t)Model::kGroupMax * kDim);
  pe_kept = dalloc<uint8_t>(Model::kPromptEnds * kEndEntry);
  pe_slot = dalloc<bf16>((size_t)nunits * kDim);
}
void Model::Impl::prompt_end_last(int k, const bf16* row) {
  CUDA_CHECK(cudaMemcpyAsync(pe_last + (size_t)k * kDim, row, kEndRow, cudaMemcpyDeviceToDevice, st));
}
void Model::Impl::prompt_end_carry(int i, int end, bool keep) {
  uint8_t* e = pe_kept + (size_t)i * kEndEntry + kEndRow;
  const size_t at = (size_t)((end - 1) & 15) * kHead;
  for (int k = 0; k < kKvSlots; ++k)
    for (float* c : {kvs[k].carry_kv + at, kvs[k].carry_sc + at}) {
      CUDA_CHECK(cudaMemcpyAsync(keep ? (void*)e : c, keep ? (void*)c : e, kEndCarry, cudaMemcpyDeviceToDevice, st));
      e += kEndCarry;
    }
}

// ---- Model -----------------------------------------------------------------------------------------

void Model::prompt_end_keep(int i, int k, int end) {
  if (i < 0 || i >= kPromptEnds || k < 0 || k >= kGroupMax || end < 1) die("model: prompt_end_keep(%d, %d, %d)", i, k, end);
  CUDA_CHECK(cudaMemcpyAsync(d_->pe_kept + (size_t)i * kEndEntry, d_->pe_last + (size_t)k * kDim, kEndRow, cudaMemcpyDeviceToDevice, d_->st));
  d_->prompt_end_carry(i, end, true);
}
void Model::prompt_end_take(int i, int end) {
  if (i < 0 || i >= kPromptEnds || end < 1) die("model: prompt_end_take(%d, %d)", i, end);
  CUDA_CHECK(cudaMemcpyAsync(d_->pe_slot + (size_t)d_->cur_unit * kDim, d_->pe_kept + (size_t)i * kEndEntry, kEndRow, cudaMemcpyDeviceToDevice, d_->st));
  d_->prompt_end_carry(i, end, false);
}
uint64_t Model::prompt_end_sample(int end, const Sampling& sp) {
  if (end < 1) die("model: prompt_end_sample(%d)", end);
  const int slot = (int)(d_->n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(d_->ev_beg[slot], d_->st));
  const uint64_t n = d_->head_row(d_->pe_slot + (size_t)d_->cur_unit * kDim, end, sp);
  CUDA_CHECK(cudaEventRecord(d_->ev_end[slot], d_->st));
  return n;
}

void Model::set_tokens(int pos0, int n, const int32_t* tokens, bool mirror_whole) {
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  d_->hist_ep[d_->cur_unit] = ++d_->tok_epoch;  // lookups hashed from the unit's earlier tokens are stale
  h.assign(pos0, n, tokens);
  // copy drafting's mirror (mirror_whole: the tail of a history the mirror holds below pos0; the table as the whole history's)
  if (d_->spec && d_->spec->copy) d_->spec->copy->set_tokens(d_->cur_unit, pos0, n, tokens, d_->st, mirror_whole);
}

std::vector<int32_t> Model::mirror_tokens(int n) {
  if (!d_->spec || !d_->spec->copy || n <= 0) return {};
  const copy::Index& ix = *d_->spec->copy;
  if (d_->cur_unit < 0 || d_->cur_unit >= (int)ix.plan().size() || ix.plan()[d_->cur_unit].cap <= 0) return {};
  CUDA_CHECK(cudaStreamSynchronize(d_->st));  // the sets and steps queued before it have written the mirror
  return ix.tokens_copy(d_->cur_unit, n);
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

void Model::take_embed_rows(uint64_t* sent, uint64_t* needed) {
  *sent = d_->embed_sent, *needed = d_->embed_needed;
  d_->embed_sent = d_->embed_needed = 0;
}

int Model::prefill_rows_cap(int rows_set) const {
  if (!d_->pf) return rows_set == 0 ? std::max(d_->opt.prefill_rows, detail::kReplay) : 0;
  if (rows_set == 1) {  // two passes' rows only where they run together: one after the other they are two pieces, and the sessions that decode get a turn between them
    const int one = d_->pf_big_ready() ? d_->pf->big.cap : 0, both = one && d_->two_ready() ? one + d_->pf->two.cap : 0;
    return both && d_->two_fits(both, true) ? both : one;
  }
  return rows_set == 0 ? d_->pf->rows.cap : 0;
}

void Model::score_next() {
  d_->prefill_alloc();
  d_->pf->score = true;
}

PromptScores Model::scores() const {
  const Prefill& p = *d_->pf;
  const int n = std::max(0, p.score_n);
  PromptScores o{std::vector<float>(n), std::vector<int32_t>(n), std::vector<float>(n)};
  for (int r = 0; r < n; ++r) {
    const Prefill::Score* c[kRanks];
    for (int k = 0; k < kRanks; ++k) c[k] = &p.sc_host[(size_t)k * kRanks * p.rq + r];
    int best = 0;
    double want = -INFINITY, sum = 0;
    for (int k = 0; k < kRanks; ++k) best = c[k]->max > c[best]->max ? k : best, want = std::max<double>(want, c[k]->want);
    for (int k = 0; k < kRanks; ++k) sum += c[k]->sum * std::exp((double)c[k]->max - c[best]->max);
    o.lp[r] = (float)(want - c[best]->max - std::log(sum)), o.top[r] = c[best]->top, o.top_lp[r] = (float)-std::log(sum);
  }
  return o;
}

void Model::rows_early(const int32_t* ids, int first, int n) const {
  if (d_->store && d_->emap) engram::early_rows(*d_->store, *d_->emap, d_->rank, ids, first, n);
}

void Model::prefill_lookup(int a, int M, int rows_set) {
  d_->prefill_alloc();
  d_->prefill_use(rows_set);
  Prefill& p = *d_->pf;
  if (const int half = rows_set == 1 && M <= p.rs->cap ? d_->halves_first(M, true) : 0) {
    std::vector<engram::Request> later;
    d_->same_set();
    for (int k = 0; k < 2; ++k) {
      p.rs = &p.hv.h[k];
      d_->prefill_engram(k ? a + half : a, k ? M - half : half, 1 - p.rs->e_last, &later);
    }
    d_->prefill_use(rows_set);
    for (const engram::Request& rq : later) d_->store->submit(rq);
    return;
  }
  // not the set of the chunk in flight; the other one's chunk has finished (prefill() drains first)
  const int first = std::min(M, p.rs->cap);
  std::vector<engram::Request> later;
  if (M > first) d_->same_set();
  d_->prefill_engram(a, first, 1 - p.rs->e_last, &later);
  if (M > first) {  // two passes: the second's on its own set
    p.rs = &p.two;
    d_->prefill_engram(a + first, M - first, 1 - p.rs->e_last, &later);
    d_->prefill_use(rows_set);
  }
  for (const engram::Request& rq : later) d_->store->submit(rq);
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced,
                        float ablit, int rows_set, runup::Cut up) {
  if (prefill_paused(rows_set)) die("model: a chunk on row set %d beside the paused one", rows_set);
  d_->prefill_alloc();
  d_->pf->slice[rows_set].up = up;
  return d_->prefill(a, M, sp, handle, snaps, ced, ablit, rows_set);
}

uint64_t Model::prefill_slice(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced, float ablit, int rows_set, int cut, runup::Cut up) {
  d_->prefill_alloc();
  if (rows_set < 0 || rows_set > 1 || prefill_paused(rows_set)) die("model: a chunk on row set %d, where one is paused or none is held", rows_set);
  Prefill::Slice& s = d_->pf->slice[rows_set];
  s.base = 0, s.layers = kEncoderLayers, s.replay = sp || !ced ? kLayers - kEncoderLayers : 0, s.rows = M;
  if (cut <= 0) return prefill(a, M, sp, handle, snaps, ced, ablit, rows_set, up);
  s.up = up;
  s.cut = cut, s.n = ~0ull, s.was = false;
  const Sampling keep = sp ? *sp : Sampling{};
  const bool sample = sp != nullptr;
  s.inside = true;
  if (!s.co.start([=, this] { d_->pf->slice[rows_set].n = d_->prefill(a, M, sample ? &keep : nullptr, handle, snaps, ced, ablit, rows_set); }))
    die("model: no stack for a chunk that can pause");
  s.inside = false;
  if (!s.co.paused()) s.cut = 0;
  return s.co.paused() ? ~0ull : s.n;
}

uint64_t Model::prefill_resume(int cut, int rows_set) {
  if (!prefill_paused(rows_set)) die("model: no paused chunk to resume on row set %d", rows_set);
  Prefill::Slice& s = d_->pf->slice[rows_set];
  s.cut = cut;
  s.inside = true;
  s.co.resume();
  s.inside = false;
  if (!s.co.paused()) s.cut = 0;
  return s.co.paused() ? ~0ull : s.n;
}

void Model::prefill_drop(int rows_set) {
  if (!prefill_paused(rows_set)) die("model: no paused chunk to let go of on row set %d", rows_set);
  Prefill::Slice& s = d_->pf->slice[rows_set];
  s.drop = true;
  prefill_resume(0, rows_set);
  s.drop = false;
  if (s.co.paused()) die("model: a chunk that was let go of paused again before layer %d", s.layer);
  d_->drain();
}

int Model::prefill_paused(int set) const { return d_->pf && d_->pf->slice[set].co.paused() ? d_->pf->slice[set].layer : 0; }
int Model::prefill_layers(int set) const { return d_->pf ? d_->pf->slice[set].layers : detail::kEncoderLayers; }
int Model::prefill_replay(int set) const { return d_->pf ? d_->pf->slice[set].replay : 0; }
int Model::prefill_part_rows(int set) const { return d_->pf ? d_->pf->slice[set].rows : 0; }
int Model::prefill_part_base(int set) const { return d_->pf ? d_->pf->slice[set].base : 0; }

}  // namespace model
