// The TP=4 forward (model.h). Layer structure follows ref/inference/model.py (Block.forward with the
// single-pass mHC, Attention, Indexer, Compressor, MoE, Engram, ParallelHead); docs/engine.md has the
// per-step sequence and where each collective sits.
#include "model/l2pf_skip.h"
#include "model/model.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "attn/launch.h"
#include "common/nap.h"
#include "common/stream_prio.h"
#include "common/alloc_seal.h"
#include "model/exact_rule.h"
#include "kernels/head4.h"
#include "model/cert_dev.h"
#include "model/impl.h"
#include "model/store_trace.h"
#include "model/prefill.h"
#include "model/spec.h"
#include "model/state.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

// Long copy steps (copy_run.h): true while an exact body of the one-session step graph is captured. Inside it the families of a wide
// step run through the decode kernels' sums whatever DSGB10_WIDE_EXACT and DSGB10_NORM_EXACT say, so no variable can make a long
// copy step inexact.
namespace detail {
bool g_xbody = false;
}

// DSGB10_MIX_SPLIT (test control; unset or 1: on, 0: off): the
// same collectives and bits; main.cpp has the ranks agree.
// DSGB10_L2PF_SKIP=LO-HI[:WINDOWS] (test control): no L2
// prefetch in steps of LO to HI rows, in the windows listed (1
// the FFN's all-reduce, 2 the attention's all-gather, 3 the
// attention, 4 its all-reduce; none: all). Read once.
using L2pfSkip = l2pf::Skip;
const L2pfSkip& l2pf_skip() {
  static const L2pfSkip v = [] {
    L2pfSkip k;
    const char* e = getenv("DSGB10_L2PF_SKIP");
    if (!e || !e[0]) return k;
    if (!l2pf::parse(e, kMaxRows, k)) die("DSGB10_L2PF_SKIP=%s: LO-HI[:WINDOWS], 1 <= LO <= HI <= %d, windows digits 1-4, nothing else", e, kMaxRows);
    return k;
  }();
  return v;
}

int mix_split_setting() {
  static const int v = [] {
    const char* e = getenv("DSGB10_MIX_SPLIT");
    if (!e || !e[0] || !strcmp(e, "1")) return 1;
    if (!strcmp(e, "0")) {
      std::fprintf(stderr, "model: DSGB10_MIX_SPLIT=0: the FFN's mixes by a collective of their own on the side stream (the test control)\n");
      return 0;
    }
    die("DSGB10_MIX_SPLIT=%s: 0 or 1", e);
  }();
  return v;
}

// DSGB10_GSAMPLE, DSGB10_GCOUPLE (Td per depth) and DSGB10_GCOUPLE_CF (A, B): read once, every rank (main.cpp compares them)
const ops::GSettings& gsample_settings() {
  static const ops::GSettings g = [] {
    ops::GSettings v;
    const char* e = getenv("DSGB10_GSAMPLE");
    v.mode = ops::parse_gsample(e);
    if (v.mode < 0) die("DSGB10_GSAMPLE=%s: 0, 1 or 2", e);
    const char* c = getenv("DSGB10_GCOUPLE");
    const int cp = ops::parse_gcouple(c, v.td);
    if (cp < 0) die("DSGB10_GCOUPLE=%s: Td[,Td2,..], each in (0, 4]", c);
    v.coupled = cp;
    if (cp) {
      const char* f = getenv("DSGB10_GCOUPLE_CF");
      float ab[2] = {1.f, 0.f};
      if (ops::parse_ab(f, ab) < 0) die("DSGB10_GCOUPLE_CF=%s: A,B", f);
      v.cf_a = ab[0], v.cf_b = ab[1];
    }
    if (v.mode)
      std::fprintf(stderr, "sample: DSGB10_GSAMPLE=%d: %s on the Gumbel path (top-p / top-k rows: Gumbel-max among the kept tokens)\n", v.mode,
                   v.mode == 1 ? "sampled requests without a client seed" : "every sampled request");
    return v;
  }();
  return g;
}

namespace {

// Bench only (Model::set_route_shift): row blockIdx.x's router logits [kExperts] rotated by
// shift * (row / group).
// DIAGNOSTICS (DSGB10_ROUTE_DUMP=FILE, rank 0): layer L's routed experts of every row into a ring by step,
// with the step's rows, slots and positions; the host appends each finished step to FILE (wait()).
__global__ void k_route_copy(const int* ridx, const ops::StepIn* in, int L, RouteRec* ring) {
  RouteRec& rr = ring[in->step % kRouteRing];
  const int R = in->rows < kMaxRows ? in->rows : kMaxRows;
  for (int i = threadIdx.x; i < R * kTopK; i += blockDim.x) rr.e[L][i / kTopK][i % kTopK] = (int16_t)ridx[i];
  if (L == 0 && threadIdx.x < kMaxRows) {
    rr.slot[threadIdx.x] = in->slot[threadIdx.x], rr.pos[threadIdx.x] = in->pos[threadIdx.x];
    if (threadIdx.x == 0) rr.R = R, rr.step = in->step;
  }
}

// DSGB10_GATE_SEP=1: an empty kernel without PDL between the
// router gate and the MoE.
__global__ void k_gate_sep(const float* gl, int* sink) {
  if (sink && gl[blockIdx.x * kExperts + threadIdx.x] > 3.0e38f) *sink = 1;
}

__global__ void route_rotate(float* gl, int shift, int group) {
  __shared__ float s[kExperts];
  float* g = gl + (size_t)blockIdx.x * kExperts;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) s[i] = g[i];
  __syncthreads();
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) g[(i + shift * (blockIdx.x / group)) % kExperts] = s[i];
}

// DSGB10_WIDE_SH=1: a wide step's shared expert (moe_prefill phase 2: its w1 + w3 SwiGLU GEMM and its w2 GEMM) runs on the
// side stream sb from ffn_norm on, beside the gate GEMM, router_topk and the bucketing + routed up (phases 1 | 4), which
// otherwise run one after another with the shared expert between the router and the routed experts. It needs only the
// normed, quantised input, not the routes; the routed down (phases 8 | 16) starts after its join. The same kernels on
// the same inputs: every output has the same bits.
bool wide_sh() {
  static const bool u = [] {
    const bool on = getenv("DSGB10_WIDE_SH") && atoi(getenv("DSGB10_WIDE_SH"));
    if (on) std::fprintf(stderr, "wide steps: the shared expert beside the gate and the router (DSGB10_WIDE_SH)\n");
    return on;
  }();
  return u;
}

// The experts' up kernel at 2 to 16 rows: past its first wave
// a block takes the next task when it is free (MoeCfg::dyn).
// The same bits. DSGB10_MOE_QUEUE=0, a test control: fixed
// shares.
bool moe_queue() {
  static const bool u = [] {
    const char* e = getenv("DSGB10_MOE_QUEUE");
    if (e && e[0] && std::strcmp(e, "0") && std::strcmp(e, "1")) die("model: DSGB10_MOE_QUEUE=%s (0 or 1)", e);
    return !(e && e[0] == '0');
  }();
  return u;
}

// DSGB10_WIDE_AR=1|2: a wide step's all-reduces (the attention's bf16 partials, the FFN's fp32 ones) run as
// comm::allreduce_bulk_* (each quarter reduced on one rank, then all-gathered) followed by the separate hc_post and
// hc_pre kernels, instead of ops::allreduce_hc, in which every rank receives the other three partials whole. The same
// sums in the same order and the same hc_post / hc_pre arithmetic (ops.h: allreduce_hc is bit-identical to this chain).
// 2: the FFN's bulk all-reduce rounds each quarter to bf16
// before the all-gather (allreduce_bulk_f32_bf16): same sums.
int wide_ar_mode() {
  static const int u = [] {
    const int m = getenv("DSGB10_WIDE_AR") ? atoi(getenv("DSGB10_WIDE_AR")) : 0;
    if (m >= 1)
      std::fprintf(stderr, "wide steps: the all-reduce as reduce-scatter + all-gather, %s (DSGB10_WIDE_AR=%d)\n",
                   m >= 2 ? "the FFN's gather in bf16" : "the FFN's gather in fp32", m);
    return m;
  }();
  return u;
}
bool wide_ar() { return wide_ar_mode() >= 1; }

// DSGB10_FUSED16=1 uses the fused prologues.
bool unfused16() {
  static const bool u = !(getenv("DSGB10_FUSED16") && atoi(getenv("DSGB10_FUSED16")));
  return u;
}
// DSGB10_RS_FEW, up to 16 rows on the slice-serial kernel:
// wo_b (1), from 9 rows wq_b too (2), from 2 rows (3, the
// default). packed: whether a step reads the packed copies
// (fp8z.h).
static bool packed(const LayerW& w, int R) { return w.z_wob.data && R <= dsk::kLowRows; }
static int rs_few() {
  static const int v = [] {
    const char* e = getenv("DSGB10_RS_FEW");
    if (e && *e && (e[0] < '0' || e[0] > '3' || e[1])) die("DSGB10_RS_FEW=%s: 0, 1, 2 or 3", e);
    return e && *e ? e[0] - '0' : 3;
  }();
  return v;
}

// DSGB10_ROUNDS2 (exact_rule.h): whether a step of R rows adds up the experts' (ffn) or the attention's partial sums in two rounds; one that does not fit the ring's buffers goes the
// other ways, which cut it into pieces
static bool two_rounds(const comm::DevChannel& ch, bool ffn, int R) {
  static const exact::Rounds2 v = [] {
    exact::Rounds2 r;
    if (!exact::rounds2(getenv("DSGB10_ROUNDS2"), &r)) die("DSGB10_ROUNDS2=%s: three row counts", getenv("DSGB10_ROUNDS2"));
    return r;
  }();
  if ((size_t)R * kDim * (ffn ? 4 : 2) > ch.cap) return false;
  return ffn ? v.ffn && R >= v.ffn : v.attn && R >= v.attn && R <= v.attn_to;
}

// Exact shared steps (docs/batching.md): a row of a wide step
// computes as in the 1..8-row kernels, so a request gets the
// bits it gets alone (ranges: exact_rule.h).
// DSGB10_WIDE_EXACT=bits, above 16 rows in groups of
// kDecodeRows: 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the
// router gate, 8 the MoE, 16 the Engram's GEMV; 64: these
// through the row-group kernels. 95: the whole exact body. 0:
// the wide one.
int wide_exact() {
  if (g_xbody) return exact::kWideMax;
  static const int v = [] {
    const int x = exact::wide_exact(getenv("DSGB10_WIDE_EXACT"));
    if (x > 0) std::fprintf(stderr, "exact shared steps: 17..64-row steps through the decode kernels' sums, families %d (DSGB10_WIDE_EXACT)\n", x);
    return x;
  }();
  return v;
}
// DSGB10_WIDE_EXACT_GQ (0, 2, 4, + 16): moe_rows' groups of 16 row slots a pass; 0 picks by the step's rows.
int wide_gq() {
  static const int v = std::max(0, exact::wide_gq(getenv("DSGB10_WIDE_EXACT_GQ")));
  return v;
}
// DSGB10_WIDE_EXACT_SH (0, 1; unset follows DSGB10_WIDE_SH): with the row-group MoE (bits 8 and 64) the shared expert's tasks of
// moe_rows run as their own launch on the side stream sb, from ffn_norm on beside the gate and the router, joined before the
// down kernel; the routed launch then runs the routed tasks only. The same kernel code on the same slots: every output has the
// same bits.
bool wide_exact_sh() {
  static const bool u = [] {
    const int v = std::max(0, exact::wide_exact_sh(getenv("DSGB10_WIDE_EXACT_SH"), wide_sh()));
    if (v) std::fprintf(stderr, "exact shared steps: the shared expert beside the gate and the router (DSGB10_WIDE_EXACT_SH)\n");
    return v != 0;
  }();
  return u;
}
// DSGB10_WIDE_EXACT_MT (1, 2): wo_b's tiles a warp.
int wide_mt() {
  static const int v = std::max(1, exact::wide_mt(getenv("DSGB10_WIDE_EXACT_MT")));
  return v;
}
// DSGB10_WIDE_EXACT_RS (0, 1, 2): exact::fp8_form's kernels,
// the same bits and collectives; the ranks need not agree
int wide_rs_mode() {
  static const int v = [] {
    const int x = std::max(0, exact::wide_rs(getenv("DSGB10_WIDE_EXACT_RS")));
    if (x == 2)
      std::fprintf(stderr, "exact shared steps: the projections' kernels by site and rows (DSGB10_WIDE_EXACT_RS=2)\n");
    else if (x == 1)
      std::fprintf(stderr, "exact shared steps: the slice-serial kernel at every row count (DSGB10_WIDE_EXACT_RS=1)\n");
    else
      std::fprintf(stderr, "exact shared steps: the row-group kernel at every row count (DSGB10_WIDE_EXACT_RS=0)\n");
    return x;
  }();
  return v;
}
// DSGB10_NORM_EXACT=1: the RMSNorm launches of a 9..128-row
// step add the squares in the order of a step of at most 8
// rows: the same bits in a step of any size. 0 / unset: D / 8
// threads (the 1/rms may differ in its last bit).
int norm_nt(const dsk::GemvCfg& c, int R) {
  static const bool on = [] {
    const bool x = exact::norm_exact(getenv("DSGB10_NORM_EXACT")) > 0;
    if (x) std::fprintf(stderr, "exact shared steps: the RMSNorm launches add in the fused kernels' order (DSGB10_NORM_EXACT)\n");
    return x;
  }();
  return (on || g_xbody) && (R <= kDecodeRows || wide_exact()) ? 32 * c.wn * c.wk : 0;
}
// DSGB10_R16_EXACT=bits (test only): parts of a 9..16-row step
// in two groups through the 8-row kernels: 1 wq_a + wkv and
// wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE, 16 the
// Engram's GEMV, 32 the head. 0: the 16-row kernels.
int r16_exact() {
  static const int v = [] {
    const int x = std::max(0, exact::r16_exact(getenv("DSGB10_R16_EXACT")));
    if (x > 0) std::fprintf(stderr, "exact shared steps: 9..16-row steps in two groups of 8 rows, families %d (DSGB10_R16_EXACT)\n", x);
    return x;
  }();
  return v;
}
// DSGB10_NARROW_MOE=LO (2..16, + 32; model/exact_rule.h; unset or 0: off): a step of LO..16 rows runs its experts with the wide exact
// steps' kernels (the router as its own launch, then moe_rows over the step's union) in place of moe_routed: the same bits. A test switch.
int narrow_moe() {
  static const int v = [] {
    const int x = std::max(0, exact::narrow_moe(getenv("DSGB10_NARROW_MOE")));
    if (x > 0)
      std::fprintf(stderr, "narrow steps: the experts of a step of %d..%d rows on the wide steps' kernels%s (DSGB10_NARROW_MOE=%d)\n", x & 31,
                   kDecodeRows, x & 32 ? ", one-group up" : "", x);
    return x;
  }();
  return v;
}
// test only (DSGB10_TF_SOLO=1, the tool's teacher-forced runs of one session with DSGB10_TF_SESSROWS): a given step of more than
// kDecodeRows rows runs as the exact bodies of the one-session step graph do. Never set in serve.
bool tf_solo() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_TF_SOLO");
    const bool v = e && atoi(e) > 0;
    if (v) std::fprintf(stderr, "batch steps: DSGB10_TF_SOLO: steps of more than %d rows run as an exact body (test only)\n", kDecodeRows);
    return v;
  }();
  return on;
}
// Any exact setting in force: a step of one session's rows is then never re-routed by DSGB10_OEA (its text must not depend on its
// step's width). Unset: the re-routing applies to every call of its minimum rows, as before.
bool exact_any() {
  if (g_xbody) return true;
  static const bool v = exact::norm_exact(getenv("DSGB10_NORM_EXACT")) > 0 || exact::wide_exact(getenv("DSGB10_WIDE_EXACT")) > 0 ||
                        exact::r16_exact(getenv("DSGB10_R16_EXACT")) > 0;
  return v;
}

}  // namespace

Model::Impl::Impl(int r, const Options& op) : rank(r), opt(op) {
  tenants.add(lend::kTenantWindows, lend::kKindDevice, lend::kRequired);  // a request's window must not be given away under it
#ifdef DSGB10_TEST_FAULTS
  tenants.add(15, lend::kKindDevice, lend::kOnDemand);  // the dummy block of the hand-over's GPU test
#endif
  // the main stream is one level above the least priority, where the image encoder's streams are; the side
  // streams' small kernels go ahead of its queued GEMV CTAs (common/stream_prio.h)
  int pri_lo = 0, pri_hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
  const streamprio::Prios sp = streamprio::stream_prios(pri_lo, pri_hi);
  CUDA_CHECK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, sp.main));
  if (rank == 0)
    std::printf("model: stream priorities: the device's range is [%d, %d] (least, greatest); the encoder (beside decode and in place) %d, the main stream %d%s, the store's image stream %d, the side streams %d%s\n",
                pri_lo, pri_hi, sp.encoder, sp.main, sp.above() ? " (above the encoder)" : " (NO level above the encoder: it cannot yield to decode)", sp.imager, sp.side,
                sp.side_shares_main() ? " (the main stream's level: their small kernels no longer go ahead of its queued GEMV CTAs)" : "");
  CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, sp.side));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.side));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sr, cudaStreamNonBlocking, sp.side));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sx, cudaStreamNonBlocking, sp.side));
  if (opt.l2pf) {
    CUDA_CHECK(cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, sp.side));
    l2s = dalloc<dsk::L2pfState>(1);
    if (const L2pfSkip& k = l2pf_skip(); k.hi >= k.lo && rank == 0)
      std::printf("model: the L2 prefetch skipped in steps of %d to %d rows, windows%s%s%s%s (DSGB10_L2PF_SKIP, a test control)\n", k.lo, k.hi,
                  k.wins & 2 ? " 1" : "", k.wins & 4 ? " 2" : "", k.wins & 8 ? " 3" : "", k.wins & 16 ? " 4" : "");
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  for (auto& e : ev_join) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_keys, cudaEventDisableTiming));
  c8k.tiled = c8.tiled = cqb2.tiled = true;
  const int R = kMaxRows;
  if (opt.slots < 1 || opt.slots > kMaxSlots) die("model: %d session slots (1..%d)", opt.slots, kMaxSlots);
  nslots = opt.slots;
  nunits = nslots;  // a slot is one unit of the slot tables, and every slot can hold the whole context
  for (int s = 0; s < nslots; ++s) unit_of[s] = s, slot_ctx_[s] = opt.max_ctx;
  // per-layer window rings, and the kv sources' caches, keys and carries: one of each per unit
  for (int L = 0; L < kLayers; ++L) {
    ring_kv0[L] = dalloc<uint8_t>(nunits * kRingKvBytes);
    ring_sc0[L] = dalloc<uint8_t>(nunits * kRingScBytes);
  }
  {
    // The chunk pool (attn.h Compressed): the kv sources' caches are four pool-wide arrays cut into chunk numbers of
    // attn::kChunkEntries entries (KV 2 MiB, KV scales 256 KiB, index keys 512 KiB, key scales 32 KiB a number), made
    // and mapped whole at the start. A slot takes numbers as its session grows, lowest free first, the same on every
    // rank. Number 0 is the guard.
    for (int L : {2, 8, 14, 20}) kvs0[kv_slot(L)].cap = opt.max_ctx / ratio_of(L) + 64;
    list_len = ((opt.max_ctx + 64) / attn::kChunkEntries + 2 + 7) / 8 * 8;  // layer 20's entries, a guard, rounded
    const int per = numbers_for(0, opt.max_ctx - 1);
    const size_t image = (size_t)attn::kChunkEntries * (kKvEntryBytes[0] + kKvEntryBytes[1] + kKvEntryBytes[2] + kKvEntryBytes[3]);
    size_t n = (size_t)nslots * per;
    const size_t full = n;
    if (opt.slot_gib > 0) n = std::min(full, (size_t)(opt.slot_gib * 1073741824.0) / image);
    if (opt.pool_one_line) n = per;  // serve: the pool grows to its chosen size before serving (main.cpp, state_reserve)
    if (n < (size_t)per)
      die("model: a chunk pool of %zu numbers (%.2f GiB) cannot hold one slot of %d positions (%d numbers)", n,
          n * (double)image / 1073741824.0, opt.max_ctx, per);
    const size_t nums = n + 1;
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    pool_max = total_b / image + 1;  // the arrays' address space: the whole device (the store's numbers join later)
    size_t bytes[4], vch = 0;
    for (int a = 0; a < 4; ++a) {
      bytes[a] = (nums * attn::kChunkEntries * kKvEntryBytes[a] + vmm::kChunk - 1) / vmm::kChunk * vmm::kChunk;
      vch += bytes[a] / vmm::kChunk;
    }
    std::string err;
    std::unique_ptr<vmm::Backend> be = vmm::make_cuda_backend(&err);
    if (!be) die("model: chunk pool: %s", err.c_str());
    const auto t0 = std::chrono::steady_clock::now();
    slot_pool = std::make_unique<vmm::Pool>(std::move(be), vch);
    if (!slot_pool->ok())
      die("model: chunk pool: %s (%zu of %zu chunks made): a smaller pool (--pool-free-gib, --pool-tokens) or fewer --slots", slot_pool->error().c_str(),
          slot_pool->created(), vch);
    const char* pz = getenv("DSGB10_VMM_POISON");
    pool_poison = pz && std::atoi(pz) > 0;  // debug: the pool starts 0xFF, a chunk number is filled again when taken
    slot_pool->set_poison(pool_poison);
    for (int a = 0; a < 4; ++a) {
      const size_t va = (pool_max * attn::kChunkEntries * kKvEntryBytes[a] + vmm::kChunk - 1) / vmm::kChunk * vmm::kChunk;
      const int id = slot_pool->add_array(va, 1);
      if (id != a) die("model: chunk pool: array %d: %s", a, slot_pool->error().c_str());
      pool_arr[a] = reinterpret_cast<uint8_t*>(slot_pool->base(id));
    }
    if (slot_pool->add_slot(0, 1) != 0 || !slot_pool->ensure(0, bytes)) die("model: chunk pool: %s", slot_pool->error().c_str());
    calloc = std::make_unique<chunks::Alloc>((uint32_t)nums);
    make_store();
    if (!pool_poison)  // the guard (number 0) reads as zero; with poison 0xFF, so an over-read that is not masked shows
      for (int a = 0; a < 4; ++a) CUDA_CHECK(cudaMemset(pool_arr[a], 0, (size_t)attn::kChunkEntries * kKvEntryBytes[a]));
    for (int L : {2, 8, 14, 20}) {
      KvSrc& k = kvs0[kv_slot(L)];
      k.ckv = k.csc = k.ik = k.iksc = nullptr;  // no per-unit regions: the store's copies go through the lists
      k.carry_kv = dalloc<float>(nunits * KvSrc::kCarryStride);
      k.carry_sc = dalloc<float>(nunits * KvSrc::kCarryStride);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rank == 0)
      std::printf("model: chunk pool: %zu numbers of %.2f MiB (%.2f GiB; the %d slots whole would take %zu, %d each) made and "
                  "mapped once in %.2f s; a slot takes numbers as its session grows, lowest free first\n",
                  n, image / 1048576.0, n * (double)image / 1073741824.0, nslots, full, per, dt);
  }
  {  // the chunk lists (attn.h Compressed): every entry names the guard until a slot grows
    const size_t cnt = (size_t)kKvSlots * nunits * list_len;
    lists_d = dalloc<uint32_t>(cnt);
    CUDA_CHECK(cudaMemset(lists_d, 0, cnt * sizeof(uint32_t)));
    CUDA_CHECK(cudaMallocHost(&lists_h, cnt * sizeof(uint32_t)));
    std::memset(lists_h, 0, cnt * sizeof(uint32_t));
    for (int k = 0; k < kKvSlots; ++k) {
      KvSrc& s = kvs0[k];
      s.pkv = pool_arr[0], s.psc = pool_arr[1], s.pik = pool_arr[2], s.pisc = pool_arr[3];
      s.list = lists_d + (size_t)k * nunits * list_len, s.list_len = list_len;
    }
  }
  use_slot(0);
  if (const char* e = getenv("DSGB10_GATE_SEP")) {
    if (std::sscanf(e, "%d,%d,%d", &gate_sep, &gate_sep_lo, &gate_sep_hi) < 1 || gate_sep < 0 || gate_sep > 1)
      die("model: DSGB10_GATE_SEP=%s (MODE[,LO,HI], MODE 0 or 1)", e);
    if (rank == 0 && gate_sep) std::printf("model: DSGB10_GATE_SEP=%d in steps of %d..%d rows\n", gate_sep, gate_sep_lo, gate_sep_hi);
  }
  if (dsk::hide2_mask() < 0) die("model: DSK_HIDE2=%s (0, 2, 8 or 10)", getenv("DSK_HIDE2"));
  if (rank == 0) {
    const int m = dsk::hide2_mask();
    if (m)
      std::printf("model: DSK_HIDE2=%d:%s%s\n", m, m & dsk::kHide2Wqb && rs_few() < 3 ? " in steps of 2..8 rows wq_b on two MMA tiles a warp;" : "",
                  m & dsk::kHide2Draft ? " the draft pass's L2 prefetch" : "");
    else
      std::printf("model: DSK_HIDE2=0: wq_b on one MMA tile a warp at every row count; no L2 prefetch in the draft pass\n");
  }
  if (const char* rd = getenv("DSGB10_ROUTE_DUMP"); rd && rank == 0) {
    route_ring = dalloc<RouteRec>(kRouteRing);
    route_f = fopen(rd, "wb");
    if (!route_f) die("model: DSGB10_ROUTE_DUMP %s", rd);
  }
  // The rotations at factor 16 are tables (rope_y16, rope_plain_tab) holding a factor-16 session's window
  // and a margin; sessions at factors 32 and 64 reach past them: their YaRN rows read the table's tail,
  // which the step writes, and their plain rotation is computed (attn::rope_plain_calc, the same bits).
  {
    const int rows = attn::rope_table_rows(opt.max_ctx, 8);
    rope_plain_tab = dalloc<float2>((size_t)rows * 32);
    attn::rope_table_build(rope_plain_tab, rows, false, st);
    if (rank == 0)
      std::printf("model: plain RoPE table of %d positions (%.2f GiB per rank); computed past it\n", rows,
                  (double)rows * 32 * sizeof(float2) / (1024.0 * 1024.0 * 1024.0));
  }
  rope_y16_rows = attn::rope_table_rows(opt.max_ctx);
  rope_y16 = dalloc<float2>(((size_t)rope_y16_rows + (size_t)attn::kRopeTailRows * kMaxRows) * 32);
  attn::rope_table_build(rope_y16, rope_y16_rows, true, 16, st);
  rope_freq_d = dalloc<float>(3 * 32);
  attn::rope_freqs(rope_freq_d, st);
  // Serving past 1M opens the windows of factors 32 and 64 when a request first needs them (window.cu): what is made
  // here is what factor 16's window of 1,048,576 positions needs, whatever --max-ctx is.
  lazy_win = opt.pool_one_line && opt.max_ctx > 65536 * 16;
  scan_[0].stride = scan_stride_of(16);
  scan_[0].open = true;

  x = dalloc<bf16>((size_t)R * kHcDim);
  mid = dalloc<bf16>((size_t)R * kHcDim);
  y = dalloc<bf16>((size_t)R * kDim);
  yraw = dalloc<bf16>((size_t)R * kDim);
  sub = dalloc<bf16>((size_t)R * kDim);
  part = dalloc<bf16>((size_t)R * kDim);
  qa = dalloc<bf16>((size_t)R * kQLora);
  kvx = dalloc<bf16>((size_t)R * kHead);
  q = dalloc<bf16>((size_t)R * kQ);
  iqpre = dalloc<bf16>((size_t)R * kIdxQ);
  o = dalloc<bf16>((size_t)R * kQ);
  hfin = dalloc<bf16>((size_t)R * kDim);
  for (auto& p : pm) p = dalloc<float>((size_t)R * kHc);
  a_pre = dalloc<float>((size_t)R * kHc);
  a_post = dalloc<float>((size_t)R * kHc);
  a_comb = dalloc<float>((size_t)R * kHc * kHc);
  f_post = dalloc<float>((size_t)R * kHc);
  f_comb = dalloc<float>((size_t)R * kHc * kHc);
  hc_chunks = dalloc<float>((size_t)attn::hc_chunks(0, kDim) * R * 25);
  amix = dalloc<float>((size_t)kRanks * R * ops::kMixStride);
  ckvf = dalloc<float>((size_t)R * kHead);
  cscf = dalloc<float>((size_t)R * kHead);
  wproj = dalloc<float>((size_t)R * kIdxHeads);
  dense_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  gl = dalloc<float>((size_t)R * kExperts);
  ridx = dalloc<int>((size_t)R * kTopK);
  rwts = dalloc<float>((size_t)R * kTopK);
  ymoe = dalloc<float>((size_t)R * kDim);
  logits = dalloc<float>((size_t)R * kVocabPart);
  lgath = dalloc<float>((size_t)kRanks * R * kVocabPart);
  po = dalloc<float>((size_t)R * kMaxSplits * kHeads * kHead);
  pml = dalloc<float>((size_t)R * kMaxSplits * kHeads * 2);
  yq = dalloc<uint8_t>((size_t)R * kDim);
  ys = dalloc<uint8_t>((size_t)R * kDim / 32);
  oq = dalloc<uint8_t>((size_t)R * kOPart);
  os = dalloc<uint8_t>((size_t)R * kOPart / 32);
  pack = dalloc<uint8_t>(ops::attn_pack_bytes(R, 2));
  // the index scans' key buffers: one group of kDecodeRows rows (wide64 steps run the indexer in groups)
  scan_[0].keys = dalloc<uint16_t>((size_t)kDecodeRows * scan_[0].stride);
  scan_[0].bkeys = dalloc<uint16_t>((size_t)kDecodeRows * scan_[0].stride / 8);
  for (int i = 0; i < kIdxSlots; ++i) {
    topk[i] = dalloc<int>((size_t)R * kIdxTopk);
    topkey[i] = dalloc<uint16_t>((size_t)R * kIdxTopk);
  }
  pool = dalloc<int>((size_t)R * kPoolBlocks);
  poolkey = dalloc<uint16_t>((size_t)R * kPoolBlocks);
  if (opt.pscan != PScan::Off) {  // the candidates of the four ranks' parts (one set serves the four layers: they run in turn)
    cand_pos = dalloc<int>((size_t)kRanks * R * kIdxTopk);
    cand_key = dalloc<uint16_t>((size_t)kRanks * R * kIdxTopk);
    pcand_pos = dalloc<int>((size_t)kRanks * R * kPoolBlocks);
    pcand_key = dalloc<uint16_t>((size_t)kRanks * R * kPoolBlocks);
    scan_whole = dalloc<uint32_t>(1);
  }
  moe_ws = dalloc<uint8_t>(dsk::moe_workspace_bytes());
  moe_pws = dalloc<uint8_t>(std::max(dsk::moe_prefill_workspace_bytes(kMaxRows, kExperts), dsk::moe_rows_workspace_bytes()));  // wide64: moe_prefill's (exact wide: moe_rows')
  in_h = halloc<ops::StepIn>(ops::kInSlots);
  in_d = dalloc<ops::StepIn>(1);
  tok_d = in_d->tokens;
  pos_d = in_d->pos;
  roff_d = in_d->roff;
  in_ctr = dalloc<uint32_t>(1);
  fb = dalloc<int32_t>(kMaxRows);
  emb_slot = dalloc<bf16>((size_t)kMaxRows * kDim);
  out_h = halloc<ops::SampleOut>(ops::kOutSlots);
  ctl_h = halloc<uint64_t>(1);
  samp_ctr = dalloc<uint32_t>(ops::kSamplerWords);
  prompt_end_alloc();
  for (auto& e : ev_beg) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_end) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_pf) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_mark) CUDA_CHECK(cudaEventCreate(&e));

  for (int e = 0; e < 2; ++e) {
    e_send[e] = halloc<uint8_t>(kEngramSegMax);
    e_off[e] = halloc<uint32_t>((size_t)R * kEngramCols);
  }
  e_key = halloc<uint32_t>((size_t)R * ops::kEngramKeyIds);
  e_done = halloc<uint64_t>(2);
  e_gath = dalloc<uint8_t>(kRanks * kEngramSegMax);
  e_xq = dalloc<uint8_t>((size_t)R * kEngramK);
  e_xs = dalloc<uint8_t>((size_t)R * kEngramK / 32);
  e_kv = dalloc<bf16>((size_t)R * kEngramN);
  e_part = dalloc<uint8_t>((size_t)R * kEngramPartBytes);
  e_pgath = dalloc<uint8_t>((size_t)kRanks * R * kEngramPartBytes);
  ids.resize((size_t)R * 2 * kEngramCols);

  inj_h = halloc<uint8_t>((size_t)R * (kHcDim * 2 + kHc * 4));
  inj_g = dalloc<uint8_t>((size_t)kRanks * R * (kHcDim * 2 + kHc * 4));
  CUDA_CHECK(cudaStreamSynchronize(st));
}

Model::Impl::~Impl() {
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  cudaStreamDestroy(sa);
  cudaStreamDestroy(sb);
  cudaStreamDestroy(sr);
  cudaStreamDestroy(sx);
}

void Model::Impl::dump(Sink* sink, int L, const char* name, int pos0, int R, const void* dev, size_t row_bytes) {
  sync();
  dump_buf.resize(R * row_bytes);
  CUDA_CHECK(cudaMemcpy(dump_buf.data(), dev, R * row_bytes, cudaMemcpyDeviceToHost));
  sink->tensor(L, name, pos0, R, dump_buf.data(), row_bytes);
}

// golden injection: rank 0's Sink::fill, all-gathered so every rank takes the same rows
void Model::Impl::inject(Sink* sink, int L, const char* name, int pos0, int R, void* dev, size_t row_bytes) {
  sync();
  if (rank == 0) sink->fill(L, name, pos0, R, inj_h, row_bytes);
  comm::allgather(ch, inj_h, inj_g, (size_t)R * row_bytes, st);
  CUDA_CHECK(cudaMemcpyAsync(dev, inj_g, (size_t)R * row_bytes, cudaMemcpyDeviceToDevice, st));
}

// ---- weights ----------------------------------------------------------------------------------

// The slices of wq_a, wkv, wo_b (and their scales) and Engram's wkv concatenate rank by rank (the L1 tiles of 8 rows
// and the scale rows of 32 are whole per rank), so slot r of a gathered buffer holds rank r's tensor byte for byte.
// Slots: weights in 128 bytes, scales in 64 (gemv_fp8.cu)
namespace {
constexpr size_t kSlotQa = (size_t)kQaPart * kDim, kSlotQaS = (size_t)kQaPart / 32 * (kDim / 32);
constexpr size_t kSlotKv = (size_t)kKvPart * kDim, kSlotKvS = (size_t)kKvPart / 32 * (kDim / 32);
constexpr size_t kSlotOb = (size_t)kDim * kOPart, kSlotObS = (size_t)(kDim / 32) * (kOPart / 32);
constexpr size_t kSlotGate = (size_t)kGatePart * kDim * 2;
constexpr size_t kSlotEw = (size_t)kEngramN * kEngramK, kSlotEwS = (size_t)kEngramN / 32 * (kEngramK / 32);
static_assert(kSlotQa % 128 == 0 && kSlotQaS % 64 == 0 && kSlotKv % 128 == 0 && kSlotKvS % 64 == 0 &&
                  kSlotOb % 128 == 0 && kSlotObS % 64 == 0 && kSlotGate % 128 == 0 && kSlotEw % 128 == 0 && kSlotEwS % 64 == 0,
              "a slot of a gathered tensor must keep every rank's slice aligned: weights 128 bytes, scales 64");
}  // namespace

void Model::Impl::reserve_gathered(bool engram) {
  if (!pgw.empty()) die("reserve_gathered: twice");
  pgw.assign(kLayers, GatheredW{});
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    GatheredW& g = pgw[L];
    g.wqa = dalloc<uint8_t>(kRanks * kSlotQa), g.sqa = dalloc<uint8_t>(kRanks * kSlotQaS);
    g.wkv = dalloc<uint8_t>(kRanks * kSlotKv), g.skv = dalloc<uint8_t>(kRanks * kSlotKvS);
    g.wob = dalloc<uint8_t>(kRanks * kSlotOb), g.sob = dalloc<uint8_t>(kRanks * kSlotObS);
    pgw_bytes += kRanks * (kSlotQa + kSlotQaS + kSlotKv + kSlotKvS + kSlotOb + kSlotObS);
    g.gate = dalloc<uint8_t>(kRanks * kSlotGate);  // not in pgw_bytes: bind's buffer of decode, whatever prefill does
    if (engram && engram_layer(L)) {
      g.ewkv = dalloc<uint8_t>(kRanks * kSlotEw), g.eskv = dalloc<uint8_t>(kRanks * kSlotEwS);
      pgw_bytes += kRanks * (kSlotEw + kSlotEwS);
    }
    if (rowattn::holds(row_attn, L)) {
      g.wqb = dalloc<uint8_t>(kRanks * rowattn::kQb), g.sqb = dalloc<uint8_t>(kRanks * rowattn::kQbS);
      g.woa = dalloc<uint8_t>(kRanks * rowattn::kOa), g.soa = dalloc<uint8_t>(kRanks * rowattn::kOaS);
      pgw_bytes += kRanks * (rowattn::kQb + rowattn::kQbS + rowattn::kOa + rowattn::kOaS);
    }
  }
}

void* Model::Impl::gathered_dest(const std::string& name, uint64_t bytes) {
  if (pgw.empty() || name.rfind("layers.", 0) != 0) return nullptr;
  char* end = nullptr;
  const long L = std::strtol(name.c_str() + 7, &end, 10);
  if (end == name.c_str() + 7 || *end != '.' || L < opt.first_layer || L >= opt.n_layers) return nullptr;
  const std::string what = end + 1;
  const GatheredW& g = pgw[L];
  struct Row {
    const char* name;
    uint8_t* GatheredW::*buf;
    size_t slot;
  };
  static const Row rows[] = {
      {"attn.wq_a.weight", &GatheredW::wqa, kSlotQa},   {"attn.wq_a.scale", &GatheredW::sqa, kSlotQaS},
      {"attn.wkv.weight", &GatheredW::wkv, kSlotKv},    {"attn.wkv.scale", &GatheredW::skv, kSlotKvS},
      {"attn.wo_b.weight", &GatheredW::wob, kSlotOb},   {"attn.wo_b.scale", &GatheredW::sob, kSlotObS},
      {"attn.wq_b.weight", &GatheredW::wqb, rowattn::kQb}, {"attn.wq_b.scale", &GatheredW::sqb, rowattn::kQbS},
      {"attn.wo_a.weight", &GatheredW::woa, rowattn::kOa}, {"attn.wo_a.scale", &GatheredW::soa, rowattn::kOaS},
      {"ffn.gate.weight", &GatheredW::gate, kSlotGate}, {"engram.wkv.weight", &GatheredW::ewkv, kSlotEw}, {"engram.wkv.scale", &GatheredW::eskv, kSlotEwS}};
  for (const Row& r : rows) {
    if (what != r.name || !(g.*r.buf) || bytes != r.slot) continue;
    uint8_t* at = g.*r.buf + (size_t)rank * r.slot;
    const int al = what.find(".weight") != std::string::npos ? 128 : 64;
    if (reinterpret_cast<uintptr_t>(at) % al) die("gathered weights: %s would sit at %p, not %d-byte aligned", name.c_str(), (void*)at, al);
    ++alias_n, alias_bytes += r.slot;
    return at;
  }
  return nullptr;
}

void Model::Impl::bind(dsw::WeightFile& wf, comm::Ring& ring) {
  ch = ring.dev();
  host_ring = &ring;
  store_notes();
  auto need = [&](const std::string& n, dsw::DType t, std::initializer_list<int64_t> shape, bool side = false) -> uint8_t* {
    const dsw::DeviceTensor& d = side ? wf.paired(n) : wf[n];  // side: may lie beside its partner
    if (d.dtype != t || d.ndim != (int)shape.size())
      die("weights: %s has dtype %s ndim %d", n.c_str(), dsw::dtype_name(d.dtype), d.ndim);
    int i = 0;
    for (int64_t s : shape) {
      if (s >= 0 && d.shape[i] != s)
        die("weights: %s dim %d is %lld, expected %lld", n.c_str(), i, (long long)d.shape[i], (long long)s);
      ++i;
    }
    return static_cast<uint8_t*>(d.data);
  };
  using dsw::DType;
  using dsw::Layout;
  // The kernels read tiled layouts (engine/kernels/README.md); a file from before version 2 (or a tensor
  // the converter leaves natural, e.g. Engram's wkv) is re-laid here.
  auto grow = [&](size_t bytes) {
    if (bytes <= scratch_bytes) return;
    sync();
    if (scratch) CUDA_CHECK(cudaFree(scratch));
    scratch = dalloc<uint8_t>(bytes);
    scratch_bytes = bytes;
  };
  auto layout = [&](const std::string& n) { return wf.paired(n).layout; };
  auto tile8 = [&](const std::string& n, uint8_t* p, int N, int Kb, Layout want) {
    const Layout l = layout(n);
    if (l == want) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected %s", n.c_str(), dsw::layout_name(l), dsw::layout_name(want));
    grow((size_t)N * Kb);
    dsk::tile_fp8(p, scratch, N, Kb, st);
    CUDA_CHECK(cudaMemcpyAsync(p, scratch, (size_t)N * Kb, cudaMemcpyDeviceToDevice, st));
  };
  auto tile4 = [&](const std::string& n, uint8_t* w, uint8_t* s, int N, int K) {
    const Layout l = layout(n + ".weight");
    if (l != layout(n + ".scale")) die("weights: %s values and scales differ in layout", n.c_str());
    if (l == Layout::L3) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected L3", n.c_str(), dsw::layout_name(l));
    const size_t wb = (size_t)N * K / 2, sb = (size_t)N * K / 32;
    grow(wb + sb);
    dsk::tile_fp4(w, s, scratch, scratch + wb, N, K, st);
    CUDA_CHECK(cudaMemcpyAsync(w, scratch, wb, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(s, scratch + wb, sb, cudaMemcpyDeviceToDevice, st));
  };

  embed = reinterpret_cast<const bf16*>(need("embed.weight", DType::BF16, {kVocabPart, kDim}));
  {  // the file holds a range of rows: the ranks deal them out by id (common/embed_shard.h), each into its own table
    static_assert(kVocabPart % kRanks == 0);
    bf16* pack = nullptr;
    const size_t rb = (size_t)kDim * 2;
    CUDA_CHECK(cudaMalloc(&pack, (size_t)kVocabPart * rb));
    ops::embed_deal_pack(embed, pack, st);
    host_ring->barrier();  // waits for every rank's load
    const comm::A2aSeg seg{pack, rb, const_cast<bf16*>(embed), rb, rb};
    comm::alltoall_rows(ch, &seg, 1, kVocabPart / kRanks, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(pack));
  }
  std::printf("model: embedding rows dealt out by id: rank %d holds the token ids with id %% %d == %d, %.3f GiB of the table's %.3f GiB\n", rank,
              kRanks, rank, (double)kVocabPart * kDim * 2 / 1073741824.0, (double)kVocab * kDim * 2 / 1073741824.0);
  norm_w = reinterpret_cast<const bf16*>(need("norm.weight", DType::BF16, {kDim}));
  {
    uint8_t* h = need("head.weight", DType::BF16, {kVocabPart, kDim});
    tile8("head.weight", h, kVocabPart, kDim * 2, Layout::L2);
    head = h;
  }
  double code_share = 0;  // the experts' scale codes: the share of 32-scale groups coded, summed over layers
  size_t code_bytes = 0;
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    LayerW& w = lw[L];
    const std::string p = "layers." + std::to_string(L) + ".";
    auto f8 = [&](const std::string& n, int N, int K, const uint8_t** W, const uint8_t** S) {
      uint8_t* wp = need(p + n + ".weight", DType::F8_E4M3, {N, K});
      *S = need(p + n + ".scale", DType::F8_E8M0, {(N + 31) / 32, K / 32});
      tile8(p + n + ".weight", wp, N, K, Layout::L1);
      *W = wp;
    };
    f8("attn.wq_a", kQaPart, kDim, &w.wqa, &w.sqa);
    f8("attn.wkv", kKvPart, kDim, &w.wkv, &w.skv);
    f8("attn.wq_b", kQ, kQLora, &w.wqb, &w.sqb);
    f8("attn.wo_a", kOPart, kWoaK, &w.woa, &w.soa);
    f8("attn.wo_b", kDim, kOPart, &w.wob, &w.sob);
    w.q_norm = reinterpret_cast<const bf16*>(need(p + "attn.q_norm.weight", DType::BF16, {kQLora}));
    w.kv_norm = reinterpret_cast<const bf16*>(need(p + "attn.kv_norm.weight", DType::BF16, {kHead}));
    w.attn_norm = reinterpret_cast<const bf16*>(need(p + "attn_norm.weight", DType::BF16, {kDim}));
    w.ffn_norm = reinterpret_cast<const bf16*>(need(p + "ffn_norm.weight", DType::BF16, {kDim}));
    w.sink = reinterpret_cast<const float*>(need(p + "attn.attn_sink", DType::F32, {kHeads}));
    if (kv_src(L)) {
      // version 1 holds the whole compressor on every rank; this rank projects rows [128r, +128)
      const std::string c = p + "attn.compressor.";
      const dsw::DeviceTensor& t = wf[c + "wkv.weight"];
      const int64_t rows = t.shape[0];
      if (rows != kHead && rows != kCompPart) die("weights: %swkv.weight has %lld rows", c.c_str(), (long long)rows);
      const size_t off = rows == kHead ? (size_t)kCompPart * rank * kDim : 0;
      w.c_wkv = reinterpret_cast<const bf16*>(need(c + "wkv.weight", DType::BF16, {rows, kDim})) + off;
      if (ratio_of(L) > 1)
        w.c_wgate = reinterpret_cast<const bf16*>(need(c + "wgate.weight", DType::BF16, {rows, kDim})) + off;
      w.c_norm = reinterpret_cast<const bf16*>(need(c + "norm.weight", DType::BF16, {kHead}));
      w.c_wk = reinterpret_cast<const bf16*>(need(p + "attn.indexer.wk.weight", DType::BF16, {kIdxDim, kHead}));
      w.c_knorm = reinterpret_cast<const bf16*>(need(p + "attn.indexer.k_norm.weight", DType::BF16, {kIdxDim}));
    }
    if (idx_src(L)) {
      f8("attn.indexer.wq_b", kIdxQ, kQLora, &w.ix_wqb, &w.ix_sqb);
      w.ix_wproj = reinterpret_cast<const bf16*>(need(p + "attn.indexer.weights_proj.weight", DType::BF16, {kIdxHeads, kDim}));
    }
    {
      uint8_t* g = need(p + "ffn.gate.weight", DType::BF16, {kGatePart, kDim});
      tile8(p + "ffn.gate.weight", g, kGatePart, kDim * 2, Layout::L2);
      w.gate = !pgw.empty() && pgw[L].gate ? pgw[L].gate : dalloc<uint8_t>((size_t)kExperts * kDim * 2);
      comm::allgather(ch, g, w.gate, (size_t)kGatePart * kDim * 2, st);
      w.gate_bias = reinterpret_cast<const float*>(need(p + "ffn.gate.bias", DType::F32, {kExperts}));
      if (const dsw::DeviceTensor* vl = wf.find(p + "ffn.gate.bias_vl"))  // vision (prefill of image spans only)
        if (vl->dtype == DType::F32 && vl->ndim == 1 && vl->shape[0] == kExperts)
          w.gate_bias_vl = reinterpret_cast<const float*>(vl->data);
    }
    {
      dsk::MoeWeights& m = w.moe;
      const std::string e = p + "ffn.experts.";
      uint8_t* w1 = need(e + "w1.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2}, true);
      uint8_t* s1 = need(e + "w1.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w3 = need(e + "w3.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2}, true);
      uint8_t* s3 = need(e + "w3.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w2 = need(e + "w2.weight", DType::E2M1X2, {kExperts, kDim, kInterPart / 2});
      uint8_t* s2 = need(e + "w2.scale", DType::F8_E8M0, {kExperts, kDim, kInterPart / 32});
      tile4(e + "w1", w1, s1, kExperts * kInterPart, kDim);
      tile4(e + "w3", w3, s3, kExperts * kInterPart, kDim);
      tile4(e + "w2", w2, s2, kExperts * kDim, kInterPart);
      m.w1 = w1, m.s1 = s1, m.w3 = w3, m.s3 = s3, m.w2 = w2, m.s2 = s2;
      m.step13 = dsw::side_step(wf.paired(e + "w1.weight"), wf.paired(e + "w3.weight"), dsk::kExpertBytes13);
      // the scales' 1-bit codes (dsk::scale_code), which the decode and prefill MoE kernels read; the codes'
      // raw groups read the scales themselves, which stay
      const size_t n13 = dsk::scale_code_words(kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      code_share += dsk::scale_code(s1, kExperts, kInterPart, kDim / 32, code, &b1, st) / 3;  // as many groups each
      code_share += dsk::scale_code(s3, kExperts, kInterPart, kDim / 32, code + n13, &b3, st) / 3;
      code_share += dsk::scale_code(s2, kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st) / 3;
      m.c1 = {code, (uint32_t)b1 * 0x01010101u};
      m.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      m.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      code_bytes += (2 * n13 + n2) * 4;
      f8("ffn.shared_experts.w1", kInterPart, kDim, &m.sh_w1, &m.sh_s1);
      f8("ffn.shared_experts.w3", kInterPart, kDim, &m.sh_w3, &m.sh_s3);
      f8("ffn.shared_experts.w2", kDim, kInterPart, &m.sh_w2, &m.sh_s2);
    }
    // mHC: version 1 splits hc_fn by rows (6 of 24), version 2 by columns (rank r: [5120r, +5120)). Decode reads only
    // this rank's columns, so a version 2 file keeps its quarter as the operand (the whole is made by prefill_alloc, for
    // the prefill's parts only); a version 1 file's rows are all-gathered into the whole, which decode reads.
    for (int h = 0; h < 2; ++h) {
      const std::string n = p + (h ? "hc_ffn_" : "hc_attn_");
      const dsw::DeviceTensor& t = wf[n + "fn"];
      const bool by_rows = t.shape[0] == kMix / kRanks;
      const float* local = reinterpret_cast<const float*>(
          need(n + "fn", DType::F32, {by_rows ? kMix / kRanks : kMix, by_rows ? kHcDim : kDim}));
      if (by_rows) {
        float* whole = dalloc<float>((size_t)kMix * kHcDim);
        comm::allgather(ch, local, whole, (size_t)kMix * kHcDim * 4 / kRanks, st);
        w.hc_fn[h] = whole;
        w.hc_ld = 0;
      } else {
        w.hc_fn[h] = local;
        w.hc_ld = kDim;
      }
      w.hc_base[h] = reinterpret_cast<const float*>(need(n + "base", DType::F32, {kMix}));
      w.hc_scale[h] = reinterpret_cast<const float*>(need(n + "scale", DType::F32, {3}));
    }
    if (engram_layer(L)) {
      uint8_t* ew = need(p + "engram.wkv.weight", DType::F8_E4M3, {kEngramN, kEngramK});
      w.e_skv = need(p + "engram.wkv.scale", DType::F8_E8M0, {kEngramN / 32, kEngramK / 32});
      tile8(p + "engram.wkv.weight", ew, kEngramN, kEngramK, Layout::L1);
      w.e_wkv = ew;
      const bf16* qw = reinterpret_cast<const bf16*>(need(p + "engram.q_weight", DType::BF16, {kHc, kDim}));
      const bf16* kw = reinterpret_cast<const bf16*>(need(p + "engram.k_weight", DType::BF16, {kHc, kDim}));
      w.e_w = dalloc<float>((size_t)kHc * kDim);
      ops::mul_bf16(qw, kw, w.e_w, kHc * kDim, st);
    }
  }
  sync();
  if (scratch) CUDA_CHECK(cudaFree(scratch));
  scratch = nullptr;
  scratch_bytes = 0;
  if (opt.n_layers > opt.first_layer)
    std::printf("moe: the experts' scale codes, %.1f MiB: %.2f %% of their 32-scale groups coded\n", code_bytes / 1048576.0,
                100 * code_share / (opt.n_layers - opt.first_layer));
  if (rank == 0) {
    std::printf("model: the experts' up kernel in steps of 2..16 rows: %s (DSGB10_MOE_QUEUE=%d)\n",
                moe_queue() ? "the task queue, claimed as a task starts" : "fixed shares", moe_queue() ? 1 : 0);
  }
  for (size_t i = 0; i < opt.ablit.size(); ++i) {
    const int slot = ablit::load(ab, opt.ablit[i], rank);
    if (rank == 0) std::printf("model: runtime abliteration slot %d from %s\n", slot, opt.ablit[i].c_str());
  }
  if (rank == 0 && ab.n_slots > 0)
    std::printf("model: abliteration variants %d, fingerprint %08x (a front end forgets the variant conversations made under another)\n",
                ab.n_slots, ab.print());
  // DSGB10_PACK8=1: the 8-bit weights of wq_b (the indexer's too) and wo_b a second time, packed without loss, for the steps of up to 8 rows
  if (const char* e = getenv("DSGB10_PACK8"); e && atoi(e) != 0) {
    size_t raw = 0, put = 0;
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      pack8(L);
      const LayerW& w = lw[L];
      raw += (size_t)kQ * kQLora + (size_t)kDim * kOPart + (idx_src(L) ? (size_t)kIdxQ * kQLora : 0), put += w.zn_wqb + w.zn_ixqb + w.zn_wob;
    }
    std::fprintf(stderr, "model: rank %d: packed copies of the attention's large 8-bit weights: %.1f MB for %.1f (%.1f %%), every byte checked\n", rank, put / 1e6, raw / 1e6,
                 100. * put / raw);
  }
  bound = true;
}

void Model::Impl::pack8(int L) {
  LayerW& w = lw[L];
  auto one = [&](const uint8_t* W, int N, int K, dsk::Fp8z* z, size_t* bytes) {
    const dsk::Fp8zPlan p = dsk::fp8z_plan(W, N, K, st);
    uint8_t* d = dalloc<uint8_t>(p.bytes);
    uint32_t* t = dalloc<uint32_t>(p.table.size());
    *z = dsk::fp8z_write(p, W, d, t, st);
    *bytes = p.bytes;
    if (const size_t bad = dsk::fp8z_check(*z, W, N, K, st)) die("model: layer %d: %zu words of a packed matrix differ", L, bad);
  };
  one(w.wqb, kQ, kQLora, &w.z_wqb, &w.zn_wqb);
  if (idx_src(L)) one(w.ix_wqb, kIdxQ, kQLora, &w.z_ixqb, &w.zn_ixqb);
  one(w.wob, kDim, kOPart, &w.z_wob, &w.zn_wob);
}

// The head's coding: made beside the head, decoded and compared with it in full, then copied over it (the
// weight file's arena cannot give back the rest of the slot). Every reader moves at once: the head GEMVs
// here and in prefill.cu by head_coded, DSpark's bf16 head by spec_head_coded (its FP8 copy, made in bind_spec, is
// not touched). No step graph may hold the raw head's GEMV yet.
size_t Model::Impl::code_head(int* raw_tiles) {
  if (!bound || head_coded) die("model: code_head before bind, or twice");
  if (!graphs.empty()) die("model: code_head after a step was captured");
  sync();
  size_t bytes = 0;
  int raw = 0;
  uint8_t* x = dsk::bf16x_encode(head, kVocabPart, kDim, &bytes, &raw, st);
  if (const uint64_t bad = dsk::bf16x_check(x, head, kVocabPart, kDim, st))
    die("model: the coded head decodes wrong in %llu places", (unsigned long long)bad);
  if (raw_tiles) *raw_tiles = raw;
  if (bytes < (size_t)kVocabPart * kDim * 2) {
    CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(head), x, bytes, cudaMemcpyDeviceToDevice, st));
    head_coded = true;
  }
  sync();
  CUDA_CHECK(cudaFree(x));
  if (head_coded && spec) spec_head_coded();
  return head_coded ? bytes : 0;
}

// ---- session slots ----------------------------------------------------------------------------

void Model::Impl::use_slot(int s) {
  if (s < 0 || s >= nslots) die("model: slot %d of %d", s, nslots);
  const int u = unit_of[s];
  if (u != cur_unit) hist.swap(hists[cur_unit]), hist.swap(hists[u]);  // Engram's history: slot s's
  if (u != cur_unit) {  // and its prompt's images
    const auto park = [&](ImgSet& d) {
      std::swap(img_span, d.span), std::swap(img_row0, d.row0), std::swap(img_key, d.key);
    };
    park(imgs[cur_unit]), park(imgs[u]);
  }
  cur_slot = s, cur_unit = u;
  sf = slot_fac[s];  // the eager paths rotate with the slot's factor
  for (int L = 0; L < kLayers; ++L) ring_kv[L] = ring_kv0[L] + u * kRingKvBytes, ring_sc[L] = ring_sc0[L] + u * kRingScBytes;
  for (int k = 0; k < kKvSlots; ++k) kvs[k] = kvs0[k].at(u);
  spec_use_slot(u);  // the draft module's windows, once bound
}

// ---- session slot memory ------------------------------------------------------------------------------
//
// A step or copy reaching position P touches entries [0, P / ratio + 1 + kMapSlackEntries) of every kv source; layer
// 20's block-list scan loads whole 8-entry blocks up to entry P + 7 (indexer.cu load_tile). A chunk is not cleared when
// mapped: whatever a kernel reads was written, and over-read entries only feed rows it masks. DSGB10_VMM_POISON=1
// fills every chunk with 0xFF, which turns any other read into different tokens.

namespace {
constexpr int kMapSlackEntries = 64;  // entries past the position's own (layer 20's block over-read needs 7)
}  // namespace

// ---- the chunk pool -------------------------------------------------------------------------------------
// A slot's lists hold its session's entries [0, P / ratio + 1 + kMapSlackEntries) of every kv source when the step
// that reaches position P runs (the reach above), plus the lookahead, so a step takes numbers in the host gap, not every
// step. Numbers are taken lowest free first, in the same order on every rank. A list entry past the list's end names the
// guard (number 0).

int Model::Impl::numbers_for(int s, int upto) const {
  upto = std::max(0, std::min(upto, slot_ctx_[s] - 1));
  int n = 0;
  for (int k = 0; k < kKvSlots; ++k) {
    const int ratio = k < 3 ? 2 : 1, entries = upto / ratio + 1 + kMapSlackEntries;
    n += std::min(list_len, (entries + attn::kChunkEntries - 1) / attn::kChunkEntries);
  }
  return n;
}

int Model::Impl::slot_chunks_for(int s, int need) const {
  // the request's last position, the lookahead past it and the drafts' rows (a verify step's bound)
  return numbers_for(s, need - 1 + kMapLookahead + kMapSlackEntries);
}

// More numbers in the pool (the store's share, or a window's memory coming back): made and mapped, into the arrays'
// address space (reserved for the whole device at the start).
void Model::Impl::pool_grow(size_t more) {
  const size_t nums = calloc->numbers() + more;
  if (nums > pool_max) die("model: a chunk pool of %zu numbers is past the device's %zu", nums, pool_max);
  size_t bytes[4], want = 0;
  for (int a = 0; a < 4; ++a) {
    bytes[a] = (nums * attn::kChunkEntries * kKvEntryBytes[a] + vmm::kChunk - 1) / vmm::kChunk * vmm::kChunk;
    want += bytes[a] / vmm::kChunk;
  }
  const size_t have = slot_pool->total();
  if (want > have && slot_pool->add_chunks(want - have) != want - have)
    die("model: the chunk pool's %zu more numbers: %s: a smaller pool (--pool-free-gib, --pool-tokens)", more, slot_pool->error().c_str());
  if (!slot_pool->ensure(0, bytes)) die("model: the chunk pool's %zu more numbers: %s", more, slot_pool->error().c_str());
  calloc->grow((uint32_t)nums);
}

attn::Window Model::Impl::step_win(int L) const {
  attn::Window w{ring_kv0[L], ring_sc0[L]};
  if (nunits > 1) w.slot = in_d->slot, w.kv_stride = kRingKvBytes, w.sc_stride = kRingScBytes;
  return w;
}

attn::Compressed Model::Impl::step_ckv(int k) const {
  attn::Compressed c = kvs0[k].compressed();  // unit 0's row: with a slot table, the rows of every unit
  if (nunits > 1) c.slot = in_d->slot;
  return c;
}

attn::IndexKeys Model::Impl::step_keys(int k) const {
  attn::IndexKeys ik = kvs0[k].keys();
  if (nunits > 1) ik.slot = in_d->slot;
  return ik;
}

attn::CompressorCarry Model::Impl::step_carry(int k) const {
  attn::CompressorCarry c{kvs0[k].carry_kv, kvs0[k].carry_sc};
  if (nunits > 1) c.slot = in_d->slot, c.stride = KvSrc::kCarryStride;
  return c;
}

// ---- Engram -----------------------------------------------------------------------------------

// Host side, once a step's tokens are known: hash the rows' n-grams and ask the store for this rank's
// records of both Engram layers (completion seqs seq[0], seq[1]); the GPU waits for them only when it
// reaches layer 1 / 14.
// pad_to > R (a long copy step in an exact body of pad_to rows): the pad rows look up row R - 1's n-grams again, as a wide bucket's do in
// engram_rows, so that the gathered segments and offsets are the body's and the pad rows compute row R - 1's values
void Model::Impl::engram_prepare(int pos0, int R, const uint64_t seq[2], int pad_to) {
  engram::hash_positions(*emap, hist.data(), nullptr, pos0, R, ids.data(), hist.base);
  for (int r = R; r < pad_to; ++r)
    std::copy(ids.begin() + (size_t)(R - 1) * 2 * kEngramCols, ids.begin() + (size_t)R * 2 * kEngramCols,
              ids.begin() + (size_t)r * 2 * kEngramCols);
  engram_submit(std::max(R, pad_to), seq);
}

void Model::Impl::engram_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot, const uint64_t seq[2],
                              int pad_to) {
  for (int r = 0; r < R; ++r) {
    TokWin& h = hist_of(slot[r]);
    if (h.end() < pos[r]) die("model: slot %d's history ends at %d, a row at %d", slot[r], h.end(), pos[r]);
    hist_put(h, pos[r], 1, tok + r);
  }
  for (int r0 = 0, r1; r0 < R; r0 = r1) {  // a session's rows: consecutive positions of one slot
    for (r1 = r0 + 1; r1 < R && slot[r1] == slot[r0] && pos[r1] == pos[r1 - 1] + 1;) ++r1;
    const TokWin& h = hist_of(slot[r0]);
    engram::hash_positions(*emap, h.data(), nullptr, pos[r0], r1 - r0, ids.data() + (size_t)r0 * 2 * kEngramCols, h.base);
  }
  // wide64: a wide bucket's pad rows look up row R - 1's n-grams again, so that the gathered segments and offsets
  // are the bucket's (the captured body's engram_seg) and the pad rows compute row R - 1's values
  for (int r = R; r < pad_to; ++r)
    std::copy(ids.begin() + (size_t)(R - 1) * 2 * kEngramCols, ids.begin() + (size_t)R * 2 * kEngramCols,
              ids.begin() + (size_t)r * 2 * kEngramCols);
  engram_submit(std::max(R, pad_to), seq);
}

void Model::Impl::engram_submit(int R, const uint64_t seq[2]) {
  std::copy(ids.begin(), ids.begin() + (size_t)R * ops::kEngramKeyIds, e_key);  // read where e_off is (engram_apply)
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, ids.data(), R);
    for (int i = 0; i < R * kEngramCols; ++i)
      e_off[e][i] = (uint32_t)(cm.owner[i] * engram_seg(R) + (size_t)cm.index[i] * kEngramRow);
    engram::Request rq;
    rq.layer = e;
    rq.ids = ids.data();
    rq.n_pos = R;
    rq.out = e_send[e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&e_done[e]);
    rq.seq = seq[e];
    store->submit(rq);
  }
}

void Model::Impl::engram_apply(int L, int R) {
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  ops::wait_seq(&e_done[e], &in_d->e_wait[e], st);
  comm::allgather(ch, e_send[e], e_gath, engram_seg(R), st);
  // a captured step of a few rows keeps its rows' kv: where every row's is kept, it is copied and the weights are not read
  const bool kept = pick_nodes && seen.slots && R <= dsk::kLowRows;
  if (kept && !e) ops::engram_seen_choose(seen, e_key, R, pick_table_dev, pick_body, st);
  ops::engram_pack(e_gath, e_off[e], R, e_xq, e_xs, st);
  attn::PickSpan span;
  std::vector<cudaGraphDeviceNode_t> copied;
  if (kept) {
    span.mark(st);
    ops::engram_seen_get(seen, e_key, R, e, e_kv, st);
    copied = span.take();
    span.mark(st);
  }
  const int eg = R > kDecodeRows ? ((wide_exact() & 16) ? kDecodeRows : 0)
                                 : R > dsk::kLowRows && (r16_exact() & 16) ? dsk::kLowRows : 0;
  if (eg && R > kDecodeRows && (wide_exact() & 64)) {  // exact wide: the decode GEMV's sums, one read of the weights
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::GemvCfg ce = c8k;
    exact::use_form(ce, exact::fp8_form(wide_rs_mode(), exact::kRsEngram, R));
    dsk::gemv_fp8_rows(e_xq, e_xs, R, &es, 1, kEngramK, ce, st);
  } else if (eg) {  // exact: the decode GEMV in groups
    for (int r0 = 0; r0 < R; r0 += eg)
      dsk::gemv_fp8(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), std::min(eg, R - r0), w.e_wkv, w.e_skv,
                    kEngramN, kEngramK, e_kv + (size_t)r0 * kEngramN, c8k, st);
  } else if (R > kDecodeRows) {  // wide64
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::gemm_fp8_p(e_xq, e_xs, R, &es, 1, kEngramK, st);
  } else {
    dsk::gemv_fp8(e_xq, e_xs, R, w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv, c8k, st);
  }
  if (kept) {
    ops::engram_seen_put(seen, e_key, R, e, e_kv, st);
    const std::vector<cudaGraphDeviceNode_t> read = span.take();
    for (size_t i = 0; i < std::max(read.size(), copied.size()); ++i)
      pick_nodes->push_back({i < read.size() ? read[i] : nullptr, i < copied.size() ? copied[i] : nullptr, 3});
  }
  ops::engram_partial(x, e_kv, w.e_w, rank, R, e_part, st);
  comm::allgather(ch, e_part, e_pgath, (size_t)R * kEngramPartBytes, st);
  ops::engram_combine(x, e_pgath, R, x, st);
}

// ---- attention --------------------------------------------------------------------------------

// The index scores and top-k (layer 20: also the candidate pool) in one launch, from the indexer's
// wq_b output iqpre and head weights wproj (both made by attention()). Every rank scans everything: the
// dense scans with index_dense, the Reindex layers' (layer 20's pool) with index_dense_blocks. With pscan_split each rank
// scans its quarter of every session's keys (index_dense's part), one all-gather brings the four quarters' candidates, and
// index_merge2 merges them in place into the picks the whole scan would write (the same bits: attn/indexer.cu).
// wide64: a step of more than kDecodeRows rows scans in groups of kDecodeRows rows, in row order (each row's
// selection is what it is in any call: attn.h).
void Model::Impl::indexer(int L, int R, int ctx) {
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const attn::IndexKeys ik0 = step_keys(kv_slot(kv_source(L)));
  // a listing node beside each search; the input kernel picks one
  const bool listed = pick_nodes != nullptr;
  if (listed) fork(sx);
  for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
    const int m = std::min(kDecodeRows, R - r0);
    if (r0) CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));  // each search behind that kernel, not the first alone
    attn::IndexKeys ik = ik0;
    if (ik.slot) ik.slot += r0;
    const attn::IndexSel top{kIdxTopk, topk[slot] + (size_t)r0 * kIdxTopk, topkey[slot] + (size_t)r0 * kIdxTopk, kIdxTopk};
    const uint16_t* iq = U(iqpre) + (size_t)r0 * kIdxQ;
    const float* wp = wproj + (size_t)r0 * kIdxHeads;
    const attn::IndexSel ps = L == 20 ? attn::IndexSel{kPoolBlocks, pool + (size_t)r0 * kPoolBlocks,
                                                       poolkey + (size_t)r0 * kPoolBlocks, kPoolBlocks}
                                      : attn::IndexSel{};
    attn::PickNode node{};
    node.when = ratio;
    if (listed)
      attn::index_lists(pos_d + r0, m, ratio, ik, top, ps, !reindex(L) && pscan_split() ? scan_whole : nullptr, sx, &node.other);
    cudaGraphDeviceNode_t* const search = listed ? &node.usual : nullptr;
    if (reindex(L)) {
      attn::index_dense_blocks(iq, wp, pos_d + r0, yarn_step(r0), m, ratio, ik, pool + (size_t)r0 * kPoolBlocks, kPoolBlocks,
                               scan().keys, scan().stride, top, dense_scratch, true, st, -1, search);
    } else if (pscan_split()) {  // this group's candidates; gather and merge behind the last
      const size_t t = (size_t)rank * R * kIdxTopk + (size_t)r0 * kIdxTopk, p = ((size_t)rank * R + r0) * kPoolBlocks;
      const attn::ScanChoice choice{scan_whole, top, ps, R, pos_d, ik0.slot};  // short scans: whole on every rank, no gather, no merge
      const attn::IndexSel ctop{kIdxTopk, cand_pos + t, cand_key + t, kIdxTopk};
      const attn::IndexSel cpool = L == 20 ? attn::IndexSel{kPoolBlocks, pcand_pos + p, pcand_key + p, kPoolBlocks} : attn::IndexSel{};
      attn::index_dense(iq, wp, pos_d + r0, yarn_step(r0), m, ratio, ik, ctx / ratio, scan().keys, scan().stride, scan().bkeys,
                        scan().stride / 8, ctop, cpool, dense_scratch, true, st, -1, rank, kRanks, &choice, search);
    } else {
      attn::index_dense(iq, wp, pos_d + r0, yarn_step(r0), m, ratio, ik, ctx / ratio, scan().keys, scan().stride, scan().bkeys,
                        scan().stride / 8, top, ps, dense_scratch, true, st, -1, 0, 1, nullptr, search);
    }
    if (listed) pick_nodes->push_back(node);
  }
  if (listed) join(sx);
  if (reindex(L) || !pscan_split()) return;
  // each rank's quarter is in place: R rows of 512 positions and
  // keys and, on layer 20, of 2,048 pool blocks and keys, all
  // multiples of 16 bytes
  const size_t t = (size_t)R * kIdxTopk, p = (size_t)R * kPoolBlocks;
  comm::AgSeg seg[4] = {{cand_pos + rank * t, cand_pos, t * sizeof(int)},
                        {cand_key + rank * t, cand_key, t * sizeof(uint16_t)},
                        {pcand_pos + rank * p, pcand_pos, p * sizeof(int)},
                        {pcand_key + rank * p, pcand_key, p * sizeof(uint16_t)}};
  comm::allgather_multi_unless(ch, seg, L == 20 ? 4 : 2, scan_whole, st);
  attn::index_merge2(R, cand_pos, cand_key, kRanks * kIdxTopk, attn::IndexSel{kIdxTopk, topk[slot], topkey[slot], kIdxTopk},
                     L == 20 ? pcand_pos : nullptr, L == 20 ? pcand_key : nullptr, kRanks * kPoolBlocks,
                     L == 20 ? attn::IndexSel{kPoolBlocks, pool, poolkey, kPoolBlocks} : attn::IndexSel{}, true, st, kRanks, scan_whole);
}

// A sublayer's mixes, sinkhorn(hc_fn . stream), are needed
// only in the all-reduce ending it: each rank projects its
// columns of the stream on the side stream, and the partial
// sums ride the attention's all-gather (ops::mix_ranks) or go
// in a small collective of their own during the FFN: up to
// kDecodeRows rows ops::hc_project_post and mix_finish
// (DSGB10_MIX_SPLIT=0: mix_allreduce), above mix_allreduce.
void Model::Impl::project(const bf16* stream, int L, int h, int R) {
  fork(sa);
  attn::hc_project(U(stream), R, lw[L].hc_fn[h], kDim * rank, kDim * (rank + 1), hc_chunks, true, sa,
                  lw[L].hc_ld, exact::stream_keep(R));
}

// On entry yraw holds hc_pre(x, pre_mix) before attn_norm. The
// mix partials ride the attention's all-gather
// (allgather_attn_mix); the side stream makes the mixes.
void Model::Impl::attention(int L, int R, int ctx, bool dumps, bool sub_in, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  project(x, L, 0, R);
  // attn_norm + wq_a + wkv of this rank in one launch (CTA 0 also writes the normed input y);
  // the compressor's slice, then all into the full rows by one fused all-gather
  const int ncomp = kv_src(L) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  bf16* pqa = reinterpret_cast<bf16*>(pack);
  bf16* pkv = pqa + (size_t)R * kQaPart;
  float* pck = reinterpret_cast<float*>(pkv + (size_t)R * kKvPart);
  float* pcs = pck + (size_t)R * kCompPart;
  const dsk::Fp8Seg seg[2] = {{w.wqa, w.sqa, pqa, kQaPart}, {w.wkv, w.skv, pkv, kKvPart}};
  const bool wide = R > kDecodeRows;  // wide64 (docs/wide64.md): the prefill GEMMs
  const int wx = wide ? wide_exact() : 0;                       // exact: the families of a wide step on the decode kernels' sums
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;  // exact (test): the families of a 9..16-row step in groups of 8
  // the normed rows in bf16 are read by an index layer's compressor and index query alone (and a dump)
  bf16* const yn = dumps || idx_src(L) ? y : nullptr;
  if (lx & 1) {  // exact: the fused kernels of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_norm(yraw + (size_t)r0 * kDim, w.attn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, 2, kDim, c8k, st,
                         yn ? yn + (size_t)r0 * kDim : nullptr);
    }
  } else if ((wx & 65) == 65) {  // exact wide: the 16-row GEMV's sums, one read of the weights
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, yn, yq, ys, st, norm_nt(c8k, R));
    dsk::GemvCfg ca = c8k;
    exact::use_form(ca, exact::fp8_form(wide_rs_mode(), exact::kRsWqaWkv, R));
    dsk::gemv_fp8_rows(yq, ys, R, seg, 2, kDim, ca, st);
  } else if (wx & 1) {  // exact: the 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, yn, yq, ys, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_multi(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), std::min(kDecodeRows, R - r0), g, 2, kDim, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, yn, yq, ys, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(yq, ys, R, seg, 2, kDim, st);
  } else if ((R == 1 || R > dsk::kLowRows) && unfused16()) {  // the norm in a launch of its own (same bits)
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, yn, yq, ys, st, R == 1 ? 32 * c8k.wn * c8k.wk : norm_nt(c8k, R));
    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);  // c8k: the fused call's split-K, same bits
  } else {
    dsk::gemv_fp8_norm(yraw, w.attn_norm, kNormEps, R, seg, 2, kDim, c8k, st, yn);
  }
  if (dumps) dump(sink, L, "attn_in", pos0, R, y, kDim * 2);
  if (ncomp) {  // this rank's 128 rows of the compressor's wkv (and wgate)
    const attn::CompressorWeights cw{ratio_of(L), U(w.c_wkv), U(w.c_wgate), nullptr, nullptr, nullptr};
    attn::compressor_project_rows(U(y), cw, 0, kCompPart, pck, pcs, R, true, st);
  }
  if (idx_src(L)) {  // the indexer's head weights need only y
    fork(sx);
    attn::gemv_bf16(U(y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, wproj, nullptr, true, sx);
  }
  l2pf(2, L, R);
  join(sa);  // the mix partials
  ops::allgather_attn_mix(ch, pack, R, ncomp, hc_chunks, attn::hc_chunks(0, kDim), qa, kvx, ckvf, cscf, amix, st);
  fork(sa);
  ops::mix_ranks(amix, R, w.hc_scale[0], w.hc_base[0], a_pre, a_post, a_comb, sa);
  // window KV and compressed KV on the side; q_norm + wq_b (+ the indexer's wq_b) in one launch
  const attn::Rope tab = L < 2 ? plain() : yarn_step(0);
  const attn::Window win = step_win(L);
  // A layer with an index of its own needs the new entries first: its scan reads their keys. The window's rows (read by the attention behind the
  // scan) and the carry (read by the next step) are written under the scan.
  const int* const real = R > kDecodeRows ? &in_d->rows : nullptr;
  const bool keys_first = ncomp && idx_src(L);
  auto window = [&] { attn::kv_write(U(kvx), U(w.kv_norm), pos_d, tab, win, nullptr, R, sb, real); };
  fork(sb);
  if (!keys_first) {
    window();
    CUDA_CHECK(cudaEventRecord(ev_keys, sb));
  }
  if (ncomp) {
    const int k = kv_slot(L);
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    const attn::CompressorCarry ca = step_carry(k);
    attn::compressor_emit(ckvf, cscf, pos_d, R, cw, ca, yarn_step(0), step_ckv(k), step_keys(k), nullptr, 0, sb, real, 0, false);
    if (keys_first) {
      CUDA_CHECK(cudaEventRecord(ev_keys, sb));
      window();
    }
    if (cw.ratio > 1) attn::compressor_carry(ckvf, cscf, pos_d, R, ca, sb, real);
    if (g_xbody && mh_on && ncomp == 2 && R > kDecodeRows) spec_copy_save(k, R, sb);  // long copy steps (spec.cu): the projections the carries are repaired from
  }
  const dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, q, kQ}, {w.ix_wqb, w.ix_sqb, iqpre, kIdxQ}};
  if (dsk::l2pf_early(R)) l2pf(3, L, R);
  if (lx & 1) {  // exact: the fused kernels of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_norm(qa + (size_t)r0 * kQLora, w.q_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, idx_src(L) ? 2 : 1,
                         kQLora, c8k, st);
    }
  } else if ((wx & 65) == 65) {  // exact wide
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    dsk::GemvCfg cq = c8k;
    exact::use_form(cq, exact::fp8_form(wide_rs_mode(), idx_src(L) ? exact::kRsWqbIx : exact::kRsWqb, R));
    dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st);
  } else if (wx & 1) {  // exact: the 16-row GEMV in groups
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_multi(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32), std::min(kDecodeRows, R - r0), g,
                          idx_src(L) ? 2 : 1, kQLora, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
  } else if ((R > dsk::kLowRows && unfused16()) || (R > 1 && rs_few() >= 3) || packed(w, R)) {  // wq_b's input normed once (oq/os are free until wo_a)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, R == 1 ? 32 * c8k.wn * c8k.wk : norm_nt(c8k, R));  // one row: the fused kernel's order
    dsk::GemvCfg cq = c8k;
    if (packed(w, R)) {
      const dsk::Fp8zSeg z[2] = {{w.z_wqb, w.sqb, q, kQ}, {w.z_ixqb, w.ix_sqb, iqpre, kIdxQ}};
      cq.rs = 8;
      if (pick_nodes && idx_src(L) && dsk::fp8z_one_kernel(R, z, 2, kQLora, cq) && dsk::fp8z_one_kernel(R, z, 1, kQLora, cq)) {
        // with and without the index query, one of the two on
        attn::PickNode node{};
        node.when = ratio_of(L);
        fork(sx);
        dsk::gemv_fp8z(oq, os, R, z, 1, kQLora, cq, sx, &node.other);
        dsk::gemv_fp8z(oq, os, R, z, 2, kQLora, cq, st, &node.usual);
        join(sx);
        pick_nodes->push_back(node);
      } else {
        dsk::gemv_fp8z(oq, os, R, z, idx_src(L) ? 2 : 1, kQLora, cq, st);
      }
    } else {
      cq.rs = rs_few() < 2 ? 0 : idx_src(L) ? 16 : 8;
      dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st);
    }
  } else {
    // DSK_HIDE2 bit 2: wq_b (+ the indexer's) on two MMA tiles a warp at 2..8 rows, the same bits
    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora,
                       dsk::hide2_on(dsk::kHide2Wqb, R) ? cqb2 : c8k, st);
  }
  if (!dsk::l2pf_early(R)) l2pf(3, L, R);
  CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));  // behind sb's first kernel (pdl_done)
  if (idx_src(L)) {
    after(st, sx);  // the head weights
    indexer(L, R, ctx);
    join(sb);  // and the attention: behind sb's last
    if (dumps) dump(sink, L, "index_topk", pos0, R, topk[idx_slot(L)], kIdxTopk * 4);
    if (dumps && L == 20) dump(sink, L, "pool", pos0, R, pool, kPoolBlocks * 4);
  }
  // sparse attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : step_ckv(kv_slot(kv_source(L)));
  attn::sparse_attn(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink, U(o), 2 + kmax / 64,
                    attn::AttnScratch{po, pml, kMaxSplits}, st, true,
                    (picks_old(L) ? attn::kOldPicks : 0) | (R <= dsk::kLowRows ? attn::kOldWindow : 0));
  // output projections; wo_b is row-parallel: partial sums, all-reduced in fp32 in rank order, then
  // hc_post into mid and the FFN's collapse (by attn_pre) in the same kernel
  if ((wx & 66) == 66) {  // exact wide: wo_a and wo_b with the 16-row kernels' sums, one read of the weights
    dsk::gemv_woa_rows(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, st, oq, os);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::GemvCfg cb = c8;
    cb.mt = wide_mt();
    exact::use_form(cb, exact::fp8_form(wide_rs_mode(), exact::kRsWob, R));
    dsk::gemv_fp8_rows(oq, os, R, &bseg, 1, kOPart, cb, st);
  } else if ((wx | lx) & 2) {  // exact: wo_a and wo_b as the 16-row (wide) or 8-row (9..16 rows) step runs them, in groups
    const size_t ostride = (size_t)(kOPart / kOGroupRows) * kWoaK;
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_woa(o + r0 * ostride, m, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st,
                    oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32));
    }
    for (int r0 = 0; r0 < R; r0 += kDecodeRows)
      dsk::gemv_fp8(oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32), std::min(kDecodeRows, R - r0), w.wob, w.sob, kDim,
                    kOPart, part + (size_t)r0 * kDim, c8, st);
  } else if (wide) {
    dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, oq, os, st);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
  } else {
    dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::GemvCfg cb = c8;
    if (packed(w, R)) {
      const dsk::Fp8zSeg z{w.z_wob, w.sob, part, kDim};
      cb.rs = 8;
      dsk::gemv_fp8z(oq, os, R, &z, 1, kOPart, cb, st);
    } else {
      cb.rs = rs_few() >= 1 ? 8 : 0;
      dsk::gemv_fp8_rows(oq, os, R, &bseg, 1, kOPart, cb, st);
    }
  }
  ablit::rows_bf16(U(part), R, kDim, ab, L, in_d, st, oq, os);  // this rank's partial: the all-reduce sums projected parts
  l2pf(4, L, R);
  // 17 to 32 rows: prefetch of the shared expert
  if (const L2pfSkip& k = l2pf_skip(); sc && sc_live && !(R >= k.lo && R <= k.hi && (k.wins & 16))) {
    const auto& m = lw[L].moe;
    const size_t nw = (size_t)kInterPart * kDim, ns = (size_t)((kInterPart + 31) / 32) * (kDim / 32);
    dsk::l2pf_shared({m.sh_w1, m.sh_s1, m.sh_w3, m.sh_s3}, {nw, ns, nw, ns}, R, sc);
  }
  join(sa);
  const bool keep = exact::stream_keep(R);
  if (two_rounds(ch, false, R)) {  // two rounds (same bits)
    ops::allreduce_hc_rs(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st, keep);
  } else if (R > kDecodeRows && wide_ar()) {  // bulk all-reduce + the separate kernels (same bits)
    ops::allreduce_hc_bulk(ch, part, false, wide_ar_mode(), R, x, a_post, a_comb, a_pre, mid, yraw, sub, nullptr, st, keep);
  } else {
    ops::allreduce_hc(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
  }
  if (dumps) {
    dump(sink, L, "attn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    dump(sink, L, "hc_attn_pre", pos0, R, a_pre, kHc * 4);
    dump(sink, L, "hc_attn_post", pos0, R, a_post, kHc * 4);
    dump(sink, L, "hc_attn_comb", pos0, R, a_comb, kHc * kHc * 4);
  }
  if (sub_in) {  // the golden FFN input stream, collapsed again
    inject(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    attn::hc_pre(U(mid), a_pre, R, nullptr, U(yraw), nullptr, st);
  }
}

// Options::l2pf (kernels/l2pf.cu): a paced prefetch of layer
// L's next weights, on sc.
// when the index query is not read (packed weights)
dsk::ShortRows Model::Impl::iq_unread(int L, int R) const {
  static_assert(kPoolBlocks * 8 >= kIdxTopk, "the pool's picks hold every entry the top's do");
  if (!idx_src(L) || !packed(lw[L], R)) return {};
  return dsk::ShortRows{pos_d, R, ratio_of(L), kIdxTopk};
}

void Model::Impl::l2pf(int win, int L, int R) {
  if (!sc || L > opt.n_layers || (L == opt.n_layers && win != 1)) return;
  if (const L2pfSkip& k = l2pf_skip(); R >= k.lo && R <= k.hi && ((k.wins >> win) & 1)) return;  // DSGB10_L2PF_SKIP (no fork: see sc_live)
  if (L == opt.n_layers) {
    dsk::L2pfTarget h[dsk::kL2pfTargets] = {};
    h[dsk::kL2pfGate] = {{!cert_cap ? head : cert.four.rows ? cert.four.coarse : cert.h8}, {(size_t)8 << 20}};
    fork(sc);
    sc_live = true;
    dsk::l2pf_window(h, L, win, R, ch.ready, ch.seq, l2s, sc);
    return;
  }
  const LayerW& w = lw[L];
  auto s8 = [](int N, int K) { return (size_t)((N + 31) / 32) * (K / 32); };  // an f8 tensor's scales
  const size_t ix = idx_src(L) ? (size_t)kIdxQ * kQLora : 0;
  const bool z = packed(w, R);  // the step reads the packed copies
  const dsk::L2pfTarget t[dsk::kL2pfTargets] = {
      {{w.wqa, w.sqa, w.wkv, w.skv},
       {(size_t)kQaPart * kDim, s8(kQaPart, kDim), (size_t)kKvPart * kDim, s8(kKvPart, kDim)}},
      {{z ? w.z_wqb.data : w.wqb, w.sqb, z && ix ? w.z_ixqb.data : w.ix_wqb, w.ix_sqb}, {z ? w.zn_wqb : (size_t)kQ * kQLora, s8(kQ, kQLora), z && ix ? w.zn_ixqb : ix, ix ? s8(kIdxQ, kQLora) : 0}},
      {{w.woa, w.soa}, {(size_t)kOPart * kWoaK, s8(kOPart, kWoaK)}},
      {{z ? w.z_wob.data : w.wob, w.sob}, {z ? w.zn_wob : (size_t)kDim * kOPart, s8(kDim, kOPart)}},
      {{w.gate}, {(size_t)kExperts * kDim * 2}},
      {{w.moe.sh_w1, w.moe.sh_s1, w.moe.sh_w3, w.moe.sh_s3},
       {(size_t)kInterPart * kDim, s8(kInterPart, kDim), (size_t)kInterPart * kDim, s8(kInterPart, kDim)}},
      {{w.c_wk, w.ix_wproj}, {w.c_wk ? (size_t)attn::kIdxDim * attn::kHead * 2 : 0, w.ix_wproj ? (size_t)kIdxHeads * kDim * 2 : 0}}};
  fork(sc);
  sc_live = true;
  const bool coll = win != 3;  // the attention's window has no collective to stop it
  dsk::l2pf_window(t, L, win, R, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, l2s, sc, iq_unread(L, R));
}

// Behind the last layer: what is read next
void Model::Impl::tail_fetch(const void* const* p, const size_t* n, int count, int site, float us, dsk::L2pfWhen when) {
  if (!sc || !dsk::hide2_on(dsk::kHide2Draft, 0)) return;
  if (dsk::L2pfPlan plan; !dsk::l2pf_draft_plan(p, n, count, site, &plan, us)) return;
  fork(sc);
  sc_live = dsk::l2pf_draft(p, n, count, site, sc, us, when);
}
void Model::Impl::tail_join() {
  if (sc && sc_live) join(sc);
  sc_live = false;
}
void Model::Impl::accept_fetch(float us, dsk::L2pfWhen when) {
  if (!accept_near) return;
  const void* p[2];
  size_t n[2];
  spec->draft->accept_weights(p, n);
  tail_fetch(p, n, 2, 5, us, when);
}
// The first layer's: the first behind the word chain, the rest
// beside the choice of the next rows
constexpr size_t kNextFirst = (size_t)4 << 20;
void Model::Impl::next_weights() {
  const LayerW& w = lw[opt.first_layer];
  dspark::Draft::Next first[2] = {};
  for (auto& x : sp_next) x = {};
  const auto put = [&](int k, const uint8_t* qb, size_t nqb, dsk::L2pfWhen when) {
    const size_t a = std::min(nqb, kNextFirst);
    first[k] = {{w.wqa, w.sqa, w.wkv, w.skv, qb}, {(size_t)kQaPart * kDim, (size_t)kQaPart / 32 * (kDim / 32), (size_t)kKvPart * kDim, (size_t)kKvPart / 32 * (kDim / 32), a}, when};
    sp_next[k] = {{qb + a, w.sqb, w.woa}, {nqb - a, (size_t)kQ / 32 * (kQLora / 32), (size_t)kOPart * kWoaK}, when};
  };
  const size_t plain = (size_t)kQ * kQLora;
  if (packed(w, 1)) put(0, w.z_wqb.data, w.zn_wqb, {&in_d->rows, 1, dsk::kLowRows}), put(1, w.wqb, plain, {&in_d->rows, dsk::kLowRows + 1, kMaxRows});
  else put(0, w.wqb, plain, {});
  spec->draft->set_next(first);
}
void Model::Impl::next_fetch() {
  for (const auto& x : sp_next)
    if (x.p[0]) tail_fetch(x.p, x.n, 3, 6, 35, x.when);
}

// ---- FFN ----------------------------------------------------------------------------------------

// On entry yraw holds hc_pre(mid, attn_pre) before ffn_norm.
void Model::Impl::ffn(int L, int R, bool dumps, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  float* next_pm = pm[(L + 1) & 1];
  // the mixes' collective (1..kDecodeRows rows): posted by hc_project's last block, finished by its own one-block kernel on the side
  // stream (DSGB10_MIX_SPLIT); else mix_allreduce
  const bool posted = R <= kDecodeRows && mix_split_setting();
  if (posted) {
    fork(sa);
    ops::hc_project_post(ch, mid, R, w.hc_fn[1], rank, hc_chunks, sa, w.hc_ld);
    ops::mix_finish(ch, R, w.hc_scale[1], w.hc_base[1], next_pm, f_post, f_comb, sa);
  } else {
    project(mid, L, 1, R);
    ops::mix_allreduce(ch, hc_chunks, attn::hc_chunks(0, kDim), R, w.hc_scale[1], w.hc_base[1], next_pm, f_post, f_comb,
                       sa);
  }
  if (dumps) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, nullptr, nullptr, st);
    dump(sink, L, "ffn_in", pos0, R, y, kDim * 2);
  }
  // ffn_norm + the router's 384 logits in one launch (CTA 0 also quantises the normed input for the
  // experts); the MoE runs the top-6 selection itself
  const bool wide = R > kDecodeRows;
  const int wx = wide ? wide_exact() : 0;                       // exact: the families of a wide step on the decode kernels' sums
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;  // exact (test): the families of a 9..16-row step in groups of 8
  const int* osess = exact_any() ? in_d->sess : nullptr;        // exact: no re-routing of one session's rows
  // the wide step's shared expert beside the gate and the router (side stream sb), whenever the wide MoE (moe_prefill) runs; with
  // DSGB10_WIDE_EXACT's decode MoE (bit 8) it computes the shared expert itself, unless the row-group MoE's (bits 8 and 64) shared
  // tasks run on sb (DSGB10_WIDE_EXACT_SH)
  const bool xsh = wide && (wx & 72) == 72 && wide_exact_sh() && !dsk::moe_hand();  // the row-group MoE's shared tasks on the side stream
  const bool wsh = (wide && !(wx & 8) && wide_sh()) || xsh;
  const int nm = !wide && !(lx & 8) ? narrow_moe() : 0;
  const bool nrg = nm && R >= (nm & 31);  // DSGB10_NARROW_MOE: this step's experts on the wide steps' kernels
  auto shared_side = [&] {
    fork(sb);
    if (xsh) {  // moe_rows' shared tasks: no route read, so no wait for the router
      dsk::moe_rows(yq, ys, R, nullptr, nullptr, w.moe, moe_pws, ymoe, sb, wide_gq(), 2);
      return;
    }
    dsk::MoePCfg sh;
    sh.phases = 2;
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, sb, sh);
  };
  if (lx & 4) {  // exact: the fused gate of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows)
      dsk::gemv_bf16_norm(yraw + (size_t)r0 * kDim, w.ffn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), w.gate, kExperts,
                          kDim, gl + (size_t)r0 * kExperts, nullptr, cgate, st, yq + (size_t)r0 * kDim,
                          ys + (size_t)r0 * (kDim / 32));
  } else if (wx & 4) {  // exact: the gate's 16-row GEMV
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if (wx & 64) {  // exact wide: one read of the gate
      dsk::gemv_bf16_rows(y, R, w.gate, kExperts, kDim, gl, cgate, st);
    } else {
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)
        dsk::gemv_bf16(y + (size_t)r0 * kDim, std::min(kDecodeRows, R - r0), w.gate, kExperts, kDim, gl + (size_t)r0 * kExperts,
                       nullptr, cgate, false, st);
    }
  } else if (wide) {  // wide64: the gate as a GEMM, then router_topk and the grouped prefill MoE (one read of the union)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();  // the shared expert beside the gate and the router
    dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // the gate on the normed rows (y is free after the attention)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
  } else {
    dsk::gemv_bf16_norm(yraw, w.ffn_norm, kNormEps, R, w.gate, kExperts, kDim, gl, nullptr, cgate, st, yq, ys);
  }
  if (!wide && gate_sep == 1 && R >= gate_sep_lo && R <= gate_sep_hi) k_gate_sep<<<R, 128, 0, st>>>(gl, nullptr);  // no PDL
  if (route_shift) route_rotate<<<R, 128, 0, st>>>(gl, route_shift, route_group);  // bench only
  if ((wx & 72) == 72) {  // exact wide: the MoE's sums over the whole step's union
    // the wide step's re-routing (lossy) when its setting is on (dsk::oea_dev, read when the step runs), as the plain wide body below
    if (xsh) {  // the routed tasks here, the shared expert's join, then the down
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st, osess, &in_d->rows);
      dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, wide_gq(), 1);
      join(sb);
      dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, wide_gq(), 4);
    } else {
      dsk::moe_rows_routed(gl, w.gate_bias, kExperts, kRouteScale, osess, &in_d->rows, ridx, rwts, yq, ys, R, w.moe, moe_pws, ymoe, st, wide_gq());
    }
  } else if ((wx | lx) & 8) {  // exact: the decode MoE (its own top-6) in groups of 16 (wide) or 8 rows: each group reads its experts
    if (ab.any_shexp(L))
      die("DSGB10_WIDE_EXACT / DSGB10_R16_EXACT bit 8 without the row-group MoE (bit 64 with bit 8) keeps only the last group's "
          "shared-expert activations: the abliteration needs 95");
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::MoeCfg mc{};
      mc.down = m == 1 ? 2 : 4;
      dsk::moe_routed(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, gl + (size_t)r0 * kExperts, w.gate_bias, kExperts,
                      kRouteScale, w.moe, moe_ws, ymoe + (size_t)r0 * kDim, mc, st, ridx + (size_t)r0 * kTopK,
                      rwts + (size_t)r0 * kTopK, osess, &in_d->rows, r0);
    }
  } else if (wide) {
    // wide64: DSGB10_WIDE_OEA=K0,KP (default: DSGB10_OEA's K0,KP when that is set) re-routes the wide step's rows
    // toward the batch's core experts (lossy, as DSGB10_OEA in moe_routed); the setting is read when the step runs
    // (dsk::oea_dev), so it can change between steps
    dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st, osess, &in_d->rows);
    if (wide_sh()) {  // bucketing + routed up, the shared expert's join, then down (+ combine)
      dsk::MoePCfg mc;
      mc.phases = 1 | 4;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      mc.phases = 8 | 16;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    } else {
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st);
    }
  } else if (nrg) {
    dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st, osess, &in_d->rows, true);
    dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, nm & 32 ? 1 : 0);
  } else {
    dsk::MoeCfg mc{};
    mc.down = R == 1 ? 2 : 4;
    mc.dyn = R > 1 && moe_queue();
    if (R == 1 && dsk::amoe_on()) mc.carveout = 100;  // DSK_AMOE: the all-reduce below is the other half
    dsk::moe_routed(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, w.moe, moe_ws, ymoe, mc, st, ridx, rwts, osess, &in_d->rows);
  }
  if (ab.any_shexp(L)) {  // the shared expert's share of this rank's partial, through its activations
    const uint8_t *hq, *hs;
    if (nrg || (wide && (wx & 72) == 72)) {  // the shared expert's activations moe_rows left
      dsk::moe_rows_shared(moe_pws, &hq, &hs);
    } else if (wide) {
      dsk::moe_prefill_shared(moe_pws, R, kExperts, &hq, &hs);
    } else {  // moe_routed's workspace: the shared expert is the slot after the union's (dsk.h moe_hs_offset)
      const int RB = dsk::row_budget(R);
      hq = static_cast<const uint8_t*>(moe_ws) + (size_t)RB * kTopK * RB * 576;
      hs = static_cast<const uint8_t*>(moe_ws) + dsk::moe_hs_offset(R) + (size_t)RB * kTopK * RB * 18;
    }
    ablit::shexp(ymoe, R, kDim, hq, 576, hs, 18, ab, L, in_d, st);
  }
  if (ab.any_ffn_all(L)) ablit::ffn_rows_f32(ymoe, R, kDim, ab, L, in_d, st);
  if (route_ring) k_route_copy<<<1, 128, 0, st>>>(ridx, in_d, L, route_ring);
  l2pf(1, L + 1, R);
  join(sa);  // the mixes (posted: hc_project_post and mix_finish; nothing between takes a ring number)
  // the experts' partial sums all-reduced, hc_post into the next block's input, and its collapse
  const bool keep = exact::stream_keep(R);
  if (two_rounds(ch, true, R)) {  // two rounds (same bits)
    ops::allreduce_hc_rs(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st, keep);
  } else if (R > kDecodeRows && wide_ar()) {  // bulk all-reduce + the separate kernels (same bits)
    ops::allreduce_hc_bulk(ch, ymoe, true, wide_ar_mode(), R, mid, f_post, f_comb, next_pm, x, yraw, sub, ymoe, st, keep);
  } else {
    ops::allreduce_hc(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st,
                      R == 1 && dsk::amoe_on());
  }
  if (dumps) {
    dump(sink, L, "ffn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "route_idx", pos0, R, ridx, kTopK * 4);
    dump(sink, L, "route_w", pos0, R, rwts, kTopK * 4);
    dump(sink, L, "hc_ffn_pre", pos0, R, next_pm, kHc * 4);
    dump(sink, L, "hc_ffn_post", pos0, R, f_post, kHc * 4);
    dump(sink, L, "hc_ffn_comb", pos0, R, f_comb, kHc * kHc * 4);
    dump(sink, L, "out", pos0, R, x, kHcDim * 2);
    dump(sink, L, "pre_mix", pos0, R, next_pm, kHc * 4);
  }
}

// ---- the step -----------------------------------------------------------------------------------

ops::StepIn& Model::Impl::next_in(uint64_t n, int R, int pos0, const int32_t* tokens, const Sampling& sp) {
  if (R > kMaxSessRows)
    die("model: a step of %d rows of one session (at most %d: config.h kMaxSessRows; more rows need a batch of "
        "several sessions)", R, kMaxSessRows);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {
    in.tokens[r] = r < R ? tokens[r] : 0;
    const int d = R - 1 - std::min(r, R - 1);  // rows after this one (bench: set_pos_stride)
    in.pos[r] = pos0 + R - 1 - d / pos_group * pos_stride - d % pos_group;
    in.slot[r] = cur_unit;
    in.sess[r] = 0;
  }
  for (ops::StepSamp& s : in.samp) s = samp_of(sp);
  in.rows = R;
  in.nsess = 1;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  const int f = slot_fac[cur_slot];
  step_rope(in, [&](int) { return f; });
  return in;
}

uint64_t Model::Impl::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  if (!bound) die("model: step before bind");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot] ||
      pos_last - (R - 1) / pos_group * pos_stride - (R - 1) % pos_group < 0)
    die("model: bad step R=%d pos0=%d", R, pos0);
  ensure_mapped(cur_slot, pos_last);
  sf = slot_fac[cur_slot];
  if (opt.first_layer > 0 && !(flags & kFlagInject) && (flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  for (int r = 0; r < R; ++r) device_tokens |= tokens[r] < 0;
  if (device_tokens && (flags & ~kFlagProfile)) die("model: golden checks need the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (device_tokens) {
      if (late.on) die("model: two steps wait for their tokens");
      late.on = true, late.any = false, late.batch = false;
      late.pos0 = pos0, late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
    } else {
      if (late.on) die("model: a step waits for its tokens");
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      hist_put(hist, pos0, R, tokens);
      engram_prepare(pos0, R, seq, R);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), flags, sink, pos0);
}

uint64_t Model::Impl::launch_batch(const Batch& b) {
  if (!bound) die("model: step before bind");
  const int R = b.R;
  if (R < 1 || R > kMaxRows || b.nsess < 1 || b.nsess > ops::kMaxSess || b.sess[0] != 0 || b.sess[R - 1] != b.nsess - 1)
    die("model: a batch step of %d rows, %d sessions", R, b.nsess);
  if (opt.first_layer > 0 && !(b.flags & kFlagInject) && (b.flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  int pos_last = 0;
  for (int r = 0; r < R; ++r) {
    const bool same = r > 0 && b.sess[r] == b.sess[r - 1];  // the session of the row before
    bool ok = b.slot[r] >= 0 && b.slot[r] < nslots && b.pos[r] >= 0 && b.pos[r] < slot_ctx_[b.slot[r]];
    if (r > 0 && !same) ok &= b.sess[r] == b.sess[r - 1] + 1;
    if (same) ok &= b.slot[r] == b.slot[r - 1] && b.pos[r] == b.pos[r - 1] + 1;
    int run = 1;  // the session's rows so far: at most kMaxSessRows (config.h: attn's race past it)
    while (run <= r && b.sess[r - run] == b.sess[r]) ++run;
    // test only (the tool's teacher-forced batch mode with DSGB10_TF_SESSROWS set): a session may hold more rows in a step
    static const bool tf_sessrows = [] {
      const bool on = getenv("DSGB10_TF_SESSROWS") != nullptr;
      if (on) std::fprintf(stderr, "batch steps: a session may hold up to %d rows of a step (DSGB10_TF_SESSROWS, test only)\n", kMaxRows);
      return on;
    }();
    if (run > kMaxSessRows && !tf_sessrows)
      die("model: a batch step with %d rows of one session (at most %d: config.h kMaxSessRows)", run, kMaxSessRows);
    for (int q = 0; q < r; ++q) ok &= b.sess[q] == b.sess[r] || b.slot[q] != b.slot[r];  // a slot each
    if (!ok) die("model: batch row %d: position %d, slot %d, session %d", r, b.pos[r], b.slot[r], b.sess[r]);
    device_tokens |= b.tokens[r] < 0;
    pos_last = std::max(pos_last, b.pos[r]);
  }
  for (int r = 0; r < R; ++r) ensure_mapped(b.slot[r], b.pos[r]);  // every row's slot, before any work is queued
  sf = level_of_slots(b.slot, R);  // for this step's launch or capture; use_slot / launch put the current slot's back
  if (device_tokens && (b.flags & ~kFlagProfile)) die("model: golden checks need the batch step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {  // the entries past R repeat the last row's
    const int q = std::min(r, R - 1);
    in.tokens[r] = r < R ? b.tokens[r] : 0;
    in.pos[r] = b.pos[q], in.slot[r] = unit_of[b.slot[q]], in.sess[r] = b.sess[q];
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.nsess - 1)]);
  in.rows = R;
  in.nsess = b.nsess;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  step_rope(in, [&](int r) { return slot_fac[b.slot[std::min(r, R - 1)]]; });
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (late.on) die("model: a step waits for its tokens");
    if (device_tokens) {
      late.on = true, late.any = false, late.batch = true;
      late.pos0 = b.pos[0], late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
      std::copy(b.pos, b.pos + kMaxRows, late.pos);
      std::copy(in.slot, in.slot + kMaxRows, late.slot);  // units
    } else {
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      engram_rows(R, b.tokens, b.pos, in.slot, seq, R);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), b.flags, b.sink, b.pos[0]);
}

int Model::Impl::level_of_slots(const int32_t* slots, int n) const {
  int f = 16;
  for (int r = 0; r < n; ++r) f = std::max(f, slot_fac[slots[r]]);
  return f;
}

uint64_t Model::Impl::run_step(uint64_t n, int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  // Golden checks run eagerly. Rank 0's dumps add no collectives, so the other ranks may still replay.
  uint32_t eager = flags & (kFlagInject | kFlagInjectSub | kFlagLogits);
  if (rank == 0 && sink) eager |= flags & kFlagDump;
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  if (opt.graphs && !eager && warm[R]) {
    CUDA_CHECK(cudaGraphLaunch(graph(R, ctx), st));
  } else {
    forward(R, ctx, flags, sink, pos0);
    warm[R] = true;  // the kernels' one-time setup (smem attributes) has run outside a capture
  }
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

void Model::Impl::engram_late(int pos0, int R, const int32_t* tokens) {
  if (!store) return;
  if (!late.on || late.batch || (!late.any && (late.pos0 != pos0 || late.R != R)))
    die("model: engram_late(%d, %d) for a step at %d, %d rows", pos0, R, late.on ? late.pos0 : -1, late.R);
  if (R < 1 || R > kMaxRows) die("model: engram_late(%d, %d)", pos0, R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  hist_put(hist, pos0, R, tokens);
  engram_prepare(pos0, R, late.seq, spec && spec->xlong && R > kDecodeRows ? ops::spec_body_rows(R) : R);  // a long copy step: its body's rows
  late.on = false;
}

void Model::Impl::engram_late_batch(const int32_t* tokens) {
  if (!store) return;
  if (!late.on || !late.batch || late.any) die("model: engram_late_batch with no batch step waiting for its tokens");
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  engram_rows(late.R, tokens, late.pos, late.slot, late.seq, late.R);
  late.on = false;
}

// B3: a batch verify step's rows, as the device lays them out (spec.cu k_spec_in_batch), from the host's
// copy of the step before's choices
void Model::Impl::engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot) {
  if (!store) return;
  if (!late.on || !late.batch || !late.any) die("model: engram_late_rows with no batch verify step waiting for its tokens");
  if (R < 1 || R > kMaxRows) die("model: engram_late_rows(%d)", R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  int32_t u[kMaxRows];  // the server's slots -> units
  for (int r = 0; r < R; ++r) u[r] = unit_of[slot[r]];
  engram_rows(R, tok, pos, u, late.seq, ops::spec_body_rows(R));  // wide64: the bucket's rows
  late.on = false;
}

// for a step that gave way: no lookup is made
void Model::Impl::engram_none() {
  if (!store) return;
  if (!late.on) die("model: engram_none with no step waiting for its tokens");
  late.on = false;
}

const ops::SampleOut& Model::Impl::wait(uint64_t n) {
  if (n >= n_steps) die("model: wait for step %llu, %llu launched", (unsigned long long)n, (unsigned long long)n_steps);
  const ops::SampleOut& o = out_h[n % ops::kOutSlots];
  const uint32_t want = (uint32_t)n + 1;
  const bool naps = nap::on();
  auto asked = std::chrono::steady_clock::now();
  for (;;) {
    const uint32_t s = __atomic_load_n(&o.seq, __ATOMIC_ACQUIRE);
    if (s == want) break;
    if (wait_hook)
      if (const auto t = std::chrono::steady_clock::now(); t - asked > std::chrono::microseconds(500)) {
        asked = t;
        if (wait_hook()) wait_hook = nullptr;
      }
    if ((int32_t)(s - want) > 0) die("model: the sample of step %llu was overwritten", (unsigned long long)n);
    if (naps) nap::once(&o.seq, s);
  }
  n_done = std::max(n_done, n + 1);
  if (n >= whole_upto) n_whole += o.whole, whole_upto = n + 1;
  last_n = n;
  if (route_f) {
    RouteRec r;
    CUDA_CHECK(cudaMemcpy(&r, route_ring + n % kRouteRing, sizeof r, cudaMemcpyDeviceToHost));
    if (r.step == (uint32_t)n) fwrite(&r, sizeof r, 1, route_f), fflush(route_f);
  }
  return o;
}

cudaGraphExec_t Model::Impl::graph(int R, int ctx) {
  const auto key = std::make_tuple(R, ctx, sf);  // the level: its scan buffers, the scans' split and the tail's writes are baked
  const auto it = graphs.find(key);
  if (it != graphs.end()) return it->second;
  // a plain step graph of a level above factor 16's is its window's (win_graphs_drop frees it at the close): the window's class; a
  // graph of level 0 keeps the scope the caller is in
  std::optional<alloc_seal::Scoped> seal;
  if (sf > 16) seal.emplace(alloc_seal::kRegion);
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  forward(R, ctx, 0, nullptr, 0);
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  graphs.emplace(key, e);
  return e;
}

void Model::Impl::forward(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  // test only (DSGB10_TF_SOLO): a given step of more than kDecodeRows rows runs as the exact bodies of the one-session step graph
  // do, eager or captured alike (a row count's first step runs eagerly, outside graph())
  const bool solo = tf_solo() && R > kDecodeRows;
  if (solo) g_xbody = true;
  forward_rows(R, ctx, flags, sink, pos0);
  if (solo) g_xbody = false;
  // the sampler's grid by the row budget: a step of at most 8 rows launches what it did before B4
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, ops::row_budget(R));
}

// ---- stack4: the certified head ------------------------------------------------------------------------------------
namespace {
constexpr int kCertRowsCta = 16;                       // the head GEMV's output rows per CTA (chead: mt 2, wn 1)
constexpr int kCertCtas = kVocabPart / kCertRowsCta;
constexpr int kCertRows = 8;                           // step rows of a certified body, at most (argmax_rows: an even count)
static_assert(kVocabPart % kCertRowsCta == 0 && kMaxSessRows <= kCertRows, "cert");

// Row b = blockIdx.x: xn[b] = an upper bound of ||x_b||_2 (x the normed final hidden); cand[b] = this rank's largest
// lower bound of a logit, coarse - xn B (B[v]: the row's residual norm plus the rounding slack of both kernels), or of
// a sampled row's score. Block 0 clears the CTA mask and counts the step.
__global__ void __launch_bounds__(1024) k_cert_lo(const float* C, const bf16* x, const float* B, int R, int vocab0,
                                                  float* xn, comm::ArgMax* cand, uint8_t* mask, uint32_t* stats,
                                                  float bscale, const ops::StepIn* in) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    for (int i = t; i < kCertCtas; i += 1024) mask[i] = 0;
#ifdef DSGB10_DEV  // the step count DSGB10_CERT_FORCE reads (development builds only)
    if (t == 0) stats[0] += 1;
#else
    (void)stats;
#endif
  }
  if (b >= R) {
    if (t == 0) cand[b] = comm::ArgMax{-INFINITY, INT_MAX};
    return;
  }
  float s = 0.f;
  for (int i = t; i < kDim; i += 1024) {
    const float v = __bfloat162float(x[(size_t)b * kDim + i]);
    s = fmaf(v, v, s);
  }
  sv[t] = s;
  __syncthreads();
  if (t == 0) {
    float a = 0.f;
    for (int i = 0; i < 1024; ++i) a += sv[i];
    si[0] = __float_as_int(sqrtf(a) * 1.001f * bscale);
    xn[b] = __int_as_float(si[0]);
  }
  __syncthreads();
  const float n = __int_as_float(si[0]);
  __syncthreads();
  const float* c = C + (size_t)b * kVocabPart;
  const CertRow cr = cert_row(in, b);
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    float lo = c[i] - n * B[i];
    if (cr.samp) lo = (lo - 1e-3f) * cr.invT - cert_noise(cr.base, vocab0 + i);
    if (lo > m) m = lo, mi = vocab0 + i;
  }
  sv[t] = m, si[t] = mi;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i)
      if (sv[i] > m || (sv[i] == m && si[i] < mi)) m = sv[i], mi = si[i];
    cand[b] = comm::ArgMax{m - 1e-3f, mi};
  }
}
// Row b: with g[b].v the largest lower bound over the ranks, a vocabulary row whose upper bound coarse + xn B (a
// sampled row: its score's) reaches it may hold the winner: its CTA's mask byte is set; every logit of the row becomes
// -inf and the masked exact GEMV writes the surviving CTAs'. A forced step, or a non-finite threshold or norm, sets every CTA.
__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,
                                                    const comm::ArgMax* g, int R, float* logits, uint8_t* mask,
                                                    uint32_t* stats, int force, const ops::StepIn* in, int vocab0) {
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  const float T = g[b].v, n = xn[b];
#ifdef DSGB10_DEV  // DSGB10_CERT_FORCE: every Nth step runs every CTA (development builds only)
  const bool forced = force > 0 && stats[0] % (uint32_t)force == 0;
  if (b == 0 && t == 0 && forced) stats[6] += 1;
#else
  const bool forced = false;
  (void)stats, (void)force;
#endif
  const bool all = forced || !(fabsf(T) < INFINITY) || !(n < INFINITY);
  const float* c = C + (size_t)b * kVocabPart;
  float* l = logits + (size_t)b * kVocabPart;
  const CertRow cr = cert_row(in, b);
  for (int i = t; i < kVocabPart; i += 1024) {
    l[i] = -INFINITY;
    float hi = c[i] + n * B[i] + 1e-3f;
    if (cr.samp) hi = hi * cr.invT - cert_noise(cr.base, vocab0 + i) + 1e-3f;
    if (all || !(hi < T)) mask[i / kCertRowsCta] = 1;
  }
}
#ifdef DSGB10_DEV  // the certified head's check against the full head (development builds only)
// DSGB10_CERT_CHECK: row b's maximum and its lowest id in the certified logits against the full head's (l2). The token
// is the best (max, lowest id) over the ranks, so the certified step gives the full head's token when on every rank
// the two agree, or the full head's maximum of this rank is below the threshold g[b].v (a lower bound of some logit, so
// this rank does not hold the winner under either head). Anything else counts in stats[2]; stats[7] counts the rows
// where this rank's two maxima agree. Also the largest |coarse - exact| / (xn B) (stats[4], float bits), the CTAs set.
__global__ void __launch_bounds__(1024) k_cert_check(const float* logits, const float* l2, const float* C, const float* B,
                                                     const float* xn, int R, const uint8_t* mask, uint32_t* stats,
                                                     const comm::ArgMax* g, const ops::StepIn* in, int vocab0) {
  __shared__ float sv[1024], sw[1024], sr[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < kCertCtas; i += 1024) cnt += mask[i] != 0;
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  const float* a = logits + (size_t)b * kVocabPart;
  const float* e = l2 + (size_t)b * kVocabPart;
  const float* c = C + (size_t)b * kVocabPart;
  const float n = xn[b];
  const CertRow cr = cert_row(in, b);  // a sampled row: the scores' winners compared
  float m1 = -INFINITY, m2 = -INFINITY, rt = 0.f;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    float av = a[i], ev = e[i];
    if (cr.samp) {
      const float nz = cert_noise(cr.base, vocab0 + i);
      av = av * cr.invT - nz, ev = ev * cr.invT - nz;
    }
    if (av > m1) m1 = av, i1 = i;
    if (ev > m2) m2 = ev, i2 = i;
    rt = fmaxf(rt, fabsf(c[i] - e[i]) / (n * B[i]));
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2, sr[t] = rt;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
      rt = fmaxf(rt, sr[i]);
    }
    atomicAdd(stats + 1, 1u);
    const bool same = __float_as_uint(m1) == __float_as_uint(m2) && i1 == i2;
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
    atomicMax(stats + 4, __float_as_uint(rt));
  }
}
#endif
}  // namespace

constexpr float kAcceptUs = 75, kSampleUs = 25;  // the head's stages behind the scan; the sampler alone
constexpr int kAcceptRows = 24;                  // the largest step that prefetches for the accept
void Model::Impl::cert_head(int R) {
  if (R > (cert.four.rows ? kCert4Rows : kCertRows)) die("model: a certified body of %d rows", R);
  // the exact head's own normed rows, bit for bit (its thread count): the bound is about one x
  if (R > kDecodeRows) dsk::prenorm_rows(yraw, norm_w, kNormEps, R, kDim, hfin, chead, st);
  else dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);
  if (const Cert4& f = cert.four; f.rows) {
    cert4_scan(f, hfin, R, kVocabPart * rank, in_d, cert.samp, st);
    if (R <= kAcceptRows) accept_fetch(kAcceptUs, {f.state, 1, 1});
    comm::argmax_rows(ch, f.best, f.gbest, cert4_best_rows(R), st);  // COLLECTIVE: each row's threshold over the ranks
    cert4_rest(f, hfin, R, kVocabPart * rank, in_d, logits, st);
    dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, chead, f.mask, st, R > kDecodeRows ? hfin : nullptr);
    accept_fetch(kSampleUs, R <= kAcceptRows ? dsk::L2pfWhen{f.state, 0, 0} : dsk::L2pfWhen{});  // 0: not served
#ifdef DSGB10_DEV
    if (cert.check) {
      dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, R, head, true, kVocabPart, kDim, cert.logits2, chead, st, nullptr);
      attn::launch(k_cert_check, dim3(kCert4Rows), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2, (const float*)f.y1,
                   f.b1, (const float*)f.xn, R, (const uint8_t*)f.mask, cert.stats, (const comm::ArgMax*)f.gbest, (const ops::StepIn*)in_d,
                   kVocabPart * rank);
    }
#endif
    return;
  }
  dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  attn::launch(k_cert_lo, dim3(kCertRows), dim3(1024), 0, st, false, (const float*)cert.clog, (const bf16*)hfin,
               (const float*)cert.B, R, kVocabPart * rank, cert.xn, cert.cand, cert.mask, cert.stats, cert.bscale,
               (const ops::StepIn*)in_d);
  comm::argmax_rows(ch, cert.cand, cert.gcand, kCertRows, st);  // COLLECTIVE: each row's threshold over the ranks
  attn::launch(k_cert_mask, dim3(kCertRows), dim3(1024), 0, st, false, (const float*)cert.clog, (const float*)cert.B,
               (const float*)cert.xn, (const comm::ArgMax*)cert.gcand, R, logits, cert.mask, cert.stats, cert.force,
               (const ops::StepIn*)in_d, kVocabPart * rank);
  dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);
#ifdef DSGB10_DEV
  if (cert.check) {
    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, cert.logits2, nullptr, chead, st);
    attn::launch(k_cert_check, dim3(kCertRows), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 (const float*)cert.clog, (const float*)cert.B, (const float*)cert.xn, R, (const uint8_t*)cert.mask,
                 cert.stats, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, kVocabPart * rank);
  }
#endif
}

// The bound of every vocabulary row of this rank's slice, from the raw bf16 head and its FP8 copy (bind_spec, before the
// head is coded): B[v] = 1.001 (||w_v - w8_v|| + K 2^-21 (||w_v|| + ||w8_v||)). Then |exact kernel's logit - FP8 kernel's|
// <= ||x|| B[v]: Cauchy-Schwarz on the residual, and each kernel's fp32 sums within K 2^-21 sum |w x| of the true dot.
void Model::Impl::cert_setup(const uint8_t* head_raw, const uint8_t* q, const uint8_t* s) {
  const char* e = getenv("DSGB10_CERT");
  if (!e || atoi(e) == 0) return;
  if (getenv("DSGB10_RELAX") || getenv("DSGB10_RELAX_P")) die("model: DSGB10_CERT with a relaxed accept");
  cert.samp = !getenv("DSGB10_CERT_SAMPLED") || atoi(getenv("DSGB10_CERT_SAMPLED")) != 0;
  if (const char* f = getenv("DSGB10_CERT4"); !f || atoi(f) != 0) return cert4_setup(head_raw);
  double* acc = dalloc<double>((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * kVocabPart * 8, st));
  dspark::head_fp8_bound(head_raw, q, s, acc, st);
  sync();
  std::vector<double> h((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(acc));
  std::vector<float> B(kVocabPart);
  double sum = 0, mx = 0;
  for (int v = 0; v < kVocabPart; ++v) {
    const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
    B[v] = std::nextafter((float)b, INFINITY);
    sum += b, mx = std::max(mx, b);
  }
  cert.B = dalloc<float>(kVocabPart);
  CUDA_CHECK(cudaMemcpy(cert.B, B.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
  cert.h8 = q, cert.h8s = s;
  cert.clog = dalloc<float>((size_t)kCertRows * kVocabPart);
  cert.xn = dalloc<float>(kCertRows);
  cert.cand = dalloc<comm::ArgMax>(kCertRows);
  cert.gcand = dalloc<comm::ArgMax>(kCertRows);
  cert.mask = dalloc<uint8_t>(kCertCtas);
  cert.stats = dalloc<uint32_t>(8);
  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));
  CUDA_CHECK(cudaMemset(cert.mask, 0, kCertCtas));
#ifdef DSGB10_DEV  // the check and the forced steps: development builds only
  cert.check = getenv("DSGB10_CERT_CHECK") && atoi(getenv("DSGB10_CERT_CHECK")) != 0;
  if (cert.check) cert.logits2 = dalloc<float>((size_t)kCertRows * kVocabPart);
  cert.force = getenv("DSGB10_CERT_FORCE") ? atoi(getenv("DSGB10_CERT_FORCE")) : 0;
#endif
  cert.bscale = getenv("DSGB10_CERT_BSCALE") ? (float)atof(getenv("DSGB10_CERT_BSCALE")) : 1.f;
  if (!(cert.bscale >= 1.f)) die("model: DSGB10_CERT_BSCALE below 1");
  cert.on = true;
  std::fprintf(stderr, "cert: rank %d: certified head on (FP8 coarse read; bound mean %.4f max %.4f; sampled rows %d; check %d "
                       "force %d bscale %g)\n",
               rank, sum / kVocabPart, mx, (int)cert.samp, (int)cert.check, cert.force, cert.bscale);
}

// The two planes and their bounds from the raw bf16 head (bind_spec, before the head is coded): 186 MB a rank, where the FP8 copy takes 170
void Model::Impl::cert4_setup(const uint8_t* head_raw) {
  Cert4& f = cert.four;
  uint8_t *coarse = dalloc<uint8_t>(head4::plane_bytes(kVocabPart)), *fine = dalloc<uint8_t>(head4::plane_bytes(kVocabPart));
  float *b1 = dalloc<float>(kVocabPart), *b2 = dalloc<float>(kVocabPart);
  cert4_build(head_raw, kVocabPart, coarse, fine, b1, b2, st);
  sync();
  std::vector<float> h(2 * (size_t)kVocabPart);
  CUDA_CHECK(cudaMemcpy(h.data(), b1, (size_t)kVocabPart * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h.data() + kVocabPart, b2, (size_t)kVocabPart * 4, cudaMemcpyDeviceToHost));
  const float wide = getenv("DSGB10_CERT_BSCALE") ? (float)atof(getenv("DSGB10_CERT_BSCALE")) : 1.f;
  if (!(wide >= 1.f)) die("model: DSGB10_CERT_BSCALE below 1");
  if (wide > 1.f) {
    for (float& b : h) b *= wide;
    CUDA_CHECK(cudaMemcpy(b1, h.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b2, h.data() + kVocabPart, (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
  }
  double s1 = 0, s2 = 0;
  for (int v = 0; v < kVocabPart; ++v) s1 += h[v], s2 += h[kVocabPart + v];
  f.coarse = coarse, f.fine = fine, f.b1 = b1, f.b2 = b2;
  f.y1 = dalloc<float>((size_t)kCert4Rows * kVocabPart);
  f.cand = dalloc<uint64_t>((size_t)kCert4Rows * kCert4Sms * kCert4Warps);
  f.xn = dalloc<float>(kCert4Rows);
  f.best = dalloc<comm::ArgMax>(kCert4Rows), f.gbest = dalloc<comm::ArgMax>(kCert4Rows);
  f.state = dalloc<int>(4);
  f.ids = dalloc<int>(kVocabPart), f.masks = dalloc<uint64_t>(2 * kVocabPart);
  f.mask = dalloc<uint8_t>(kVocabPart / 16);
  cert.stats = dalloc<uint32_t>(8);
  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));
#ifdef DSGB10_DEV  // the check: development builds only
  if (getenv("DSGB10_CERT_FORCE")) die("model: DSGB10_CERT_FORCE is the 8-bit form's (DSGB10_CERT4=0)");
  cert.check = getenv("DSGB10_CERT_CHECK") && atoi(getenv("DSGB10_CERT_CHECK")) != 0;
  if (cert.check) cert.logits2 = dalloc<float>((size_t)kCert4Rows * kVocabPart);
#endif
  const char* e = getenv("DSGB10_CERT4");
  cert.shared = !e || atoi(e) != 2;
  f.rows = kVocabPart, cert.on = true;
  std::fprintf(stderr, "cert: rank %d: certified head on (two 4-bit planes; bounds mean %.4f, %.4f; sampled rows %d; shared steps %d; check %d)\n", rank,
               s1 / kVocabPart, s2 / kVocabPart, (int)cert.samp, (int)cert.shared, (int)cert.check);
}

void Model::Impl::forward_rows(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool inj = flags & kFlagInject, sub_in = flags & kFlagInjectSub, dumps = (flags & kFlagDump) && lead;
  // the embedding: each rank's rows of the table, summed over the ranks (bf16 -0.0 where a rank holds no row)
  ops::embed_part(embed, rank, tok_d, R, emb_slot, st);
  if ((size_t)R * kDim * 2 <= ch.cap) comm::allreduce_bf16(ch, emb_slot, emb_slot, (size_t)R * kDim, st);
  else comm::allreduce_bulk_bf16(ch, emb_slot, emb_slot, (size_t)R * kDim, st);
  ops::embed_fan(emb_slot, R, x, pm[0], st);
  // A step above level 0 may hold rows of factors 32 and 64: their rotations go into the YaRN table's tail (attn::rope_tail) on
  // sr, beside layers 0-1, which rotate with the computed plain rotation and read no table; joined before layer 2's attention,
  // the tail's first reader. A step of level 0 has no such row and writes nothing.
  bool tail = sf > 16;
  if (tail) {
    fork(sr);
    attn::rope_tail(rope_y16, rope_y16_rows, rope_freq_d, pos_d, in_d->fac, &in_d->rows, R, sr);
  }
  // Each sublayer starts from yraw, its input collapsed by the pre mix but not yet normed: the
  // all-reduce kernel ending the previous sublayer makes it; here only where the stream changed since.
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    if (tail && L >= 2) join(sr), tail = false;
    bool fresh = L == opt.first_layer;
    if (inj && L > 0) {  // golden block inputs
      inject(sink, L, "x", pos0, R, x, kHcDim * 2);
      inject(sink, L, "pre_mix", pos0, R, pm[L & 1], kHc * 4);
      fresh = true;
    }
    if (engram_layer(L) && store) {
      engram_apply(L, R);
      if (dumps) dump(sink, L, "engram_out", pos0, R, x, kHcDim * 2);
      fresh = true;
    }
    if (mh_on && L >= kSpecLayer0) spec_hidden(L, R);  // DSpark's main_hidden: the layer's input stream
    if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
    attention(L, R, ctx, dumps, sub_in, sink, pos0);
    ffn(L, R, dumps, sink, pos0);
  }
  if (tail) join(sr);  // a model of fewer than three layers
  // sc is joined only when forked here: a join of a stream
  // with no captured work ends a graph capture
  if (sc && sc_live) join(sc);
  sc_live = false;
  if (exact::stream_keep(R)) {  // beside the head
    fork(sa);
    attn::stream_release(U(x), U(mid), R, sa);
  }
  // final norm (fused into the vocab-split head; yraw is the final collapse) and the sampling
  if (dumps) {
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st);
    dump(sink, -1, "final_pre_norm", pos0, R, yraw, kDim * 2);
    dump(sink, -1, "final_hidden", pos0, R, hfin, kDim * 2);
  }
  // wide64: DSGB10_HEADG (default on; 0: off) runs a wide step's head in one read of the weights (the coded-head
  // GEMM, dsk::gemv_bf16_norm_rows: the same bits as the 16-row groups below)
  static const bool headg = !getenv("DSGB10_HEADG") || atoi(getenv("DSGB10_HEADG")) != 0;
  const auto full_head = [&](cudaStream_t s) {
    if (R > kDecodeRows && headg) {
      // DSGB10_HEADG=2: rows normalised once into hfin for the head
      static const bool headpre = [] {
        const bool on = getenv("DSGB10_HEADG") && atoi(getenv("DSGB10_HEADG")) >= 2;
        if (on) std::fprintf(stderr, "wide steps: the head on rows normalised once (DSGB10_HEADG=2)\n");
        return on;
      }();
      dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, R, head, head_coded, kVocabPart, kDim, logits, chead, s,
                               headpre && !dumps ? hfin : nullptr);
      return;
    }
    // head GEMVs in groups of rows
    for (int r0 = 0, hg = R > dsk::kLowRows && R <= kDecodeRows && (r16_exact() & 32) ? dsk::kLowRows : kDecodeRows; r0 < R; r0 += hg) {
      const int m = std::min(hg, R - r0);
      const bf16* hin = yraw + (size_t)r0 * kDim;
      float* lo = logits + (size_t)r0 * kVocabPart;
      if (head_coded) dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, s);
      else dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, s);
    }
  };
  // both heads captured, the input kernel turns one on
  const bool both = cert_cap && head_both && pick_nodes;
  attn::PickSpan span;
  std::vector<cudaGraphDeviceNode_t> whole, certified;
  if (both) {
    fork(sx);
    span.mark(st);
    full_head(sx);
    whole = span.take();
    span.mark(st);
    cert_head(R);
    certified = span.take();
    join(sx);
  } else if (cert_cap) {
    cert_head(R);  // a certified body of the one-session graph
  } else {
    full_head(st);
  }
  if (exact::stream_keep(R)) join(sa);
  if (both) span.mark(st);
  if (!cert_cap || both) accept_fetch(kSampleUs);
  if (both) {
    for (cudaGraphDeviceNode_t n : span.take()) whole.push_back(n);
    for (size_t i = 0; i < std::max(whole.size(), certified.size()); ++i)
      pick_nodes->push_back({i < certified.size() ? certified[i] : nullptr, i < whole.size() ? whole[i] : nullptr, 0});
  }
  if (flags & kFlagLogits) {
    comm::allgather(ch, logits, lgath, (size_t)R * kVocabPart * 4, st);
    if (lead) {
      sync();
      std::vector<float> g((size_t)kRanks * R * kVocabPart), full((size_t)R * kVocab);
      CUDA_CHECK(cudaMemcpy(g.data(), lgath, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < kRanks; ++r)
        for (int p = 0; p < R; ++p)
          std::memcpy(&full[(size_t)p * kVocab + (size_t)r * kVocabPart], &g[((size_t)r * R + p) * kVocabPart],
                      kVocabPart * 4);
      sink->logits(pos0, R, full.data());
    }
  }
}

// ---- Model ----------------------------------------------------------------------------------------

Model::Model(int rank, const Options& opt) : d_(std::make_unique<Impl>(rank, opt)) { store_trace::init(); }
Model::~Model() = default;
void Model::bind(dsw::WeightFile& wf, comm::Ring& ring) { d_->bind(wf, ring); }
void Model::reserve_gathered(bool engram) { d_->reserve_gathered(engram); }
void* Model::gathered_dest(const std::string& name, uint64_t bytes) { return d_->gathered_dest(name, bytes); }
void Model::aliased(size_t* tensors, size_t* bytes) const { *tensors = d_->alias_n, *bytes = d_->alias_bytes; }
void Model::bind_ring2(comm::Ring& ring) { d_->ch2 = ring.dev(), d_->has_ch2 = true; }
size_t Model::code_head(int* raw_tiles) { return d_->code_head(raw_tiles); }
void Model::use_slot(int s) { d_->use_slot(s); }
void Model::set_wait_hook(std::function<bool()> f) { d_->wait_hook = std::move(f); }
void Model::set_slot_factor(int s, int factor) {
  if (s < 0 || s >= d_->nslots) die("model: set_slot_factor: slot %d of %d", s, d_->nslots);
  if (factor != 16 && factor != 32 && factor != 64) die("model: set_slot_factor: YaRN factor %d (16, 32 or 64)", factor);
  if (d_->lazy_win && !d_->scan_[Impl::level_of(factor)].open)
    die("model: set_slot_factor: factor %d's window is not open (window_open comes first)", factor);
  d_->slot_fac[s] = factor;
  if (s == d_->cur_slot) d_->sf = factor;
}
int Model::slot_factor(int s) const {
  if (s < 0 || s >= d_->nslots) die("model: slot_factor: slot %d of %d", s, d_->nslots);
  return d_->slot_fac[s];
}
int Model::slot() const { return d_->cur_slot; }
int Model::slots() const { return d_->nslots; }
int Model::slot_ctx(int s) const { return d_->slot_ctx_[s]; }
int Model::slot_chunks_for(int s, int need) const { return d_->slot_chunks_for(s, need); }
// what the line's request holds or has reserved, whichever is more; a conversation split on the line counts the whole numbers its
// slots stand for (4 slots = 1), so that an idle line whose conversation is fully split still has something to give (reclaim.h)
int Model::slot_committed(int s) const {
  return d_->calloc ? rules::line_committed(d_->core->resv[s], d_->held(s), d_->core->held_slots(s)) : 0;
}
// the numbers the line is reserved beyond what it holds (they end with its detach)
int Model::slot_unheld_reservation(int s) const { return d_->calloc ? std::max(0, d_->core->resv[s] - d_->held(s)) : 0; }
int Model::slot_mapped(int s) const { return d_->calloc ? d_->held(s) : 0; }
// free numbers no running request has been reserved (its reservation past what its session holds), signed (rules::spare): below 0
// where the reservations are backed by stored conversations; what evicting the sessions no line holds would give back is the server's
// to add (state_giveable)
int64_t Model::slot_spare() const {
  if (!d_->calloc) return 0;
  int64_t reserved = 0;
  for (int s = 0; s < d_->nslots; ++s) reserved += std::max(0, d_->core->resv[s] - d_->held(s)) + d_->core->resv_img[s];
  return rules::spare((int64_t)d_->calloc->free(), reserved);
}
// the same held at 0 (the log lines')
int Model::slot_uncommitted() const { return (int)std::max<int64_t>(0, slot_spare()); }
void Model::slot_attach(int s, int h, int upto) { d_->slot_attach(s, h, upto); }
int Model::slot_chunks_total() const { return d_->calloc ? (int)d_->calloc->total() : 0; }
int Model::ablit_slots() const { return d_->ab.n_slots; }
uint32_t Model::ablit_print() const { return d_->ab.print(); }
int Model::slot_chunks_peak() const { return (int)d_->core->held_peak; }
void Model::slot_reserve(int s, int need, int img) { d_->slot_reserve(s, need, img); }
void Model::slot_release(int s) { d_->slot_release(s); }
void Model::set_engram(const engram::HashMap* map, engram::Store* store) {
  d_->emap = map;
  d_->store = store;
  d_->el.enabled = store && store->cache_max_bytes() > 0;
  if (d_->el.enabled) d_->tenants.add(lend::kTenantEngram, lend::kKindHost, lend::kCache);
}
uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  return d_->launch(R, pos0, tokens, sp, flags, sink);
}
void Model::engram_late(int pos0, int R, const int32_t* tokens) { d_->engram_late(pos0, R, tokens); }
uint64_t Model::launch_batch(const Batch& b) { return d_->launch_batch(b); }
void Model::engram_late_batch(const int32_t* tokens) { d_->engram_late_batch(tokens); }
bool Model::step_waits() const { return d_->late.on; }
void Model::engram_none() { d_->engram_none(); }
void Model::engram_late_rows(int R, const int32_t* tokens, const int32_t* pos, const int32_t* slot) {
  d_->engram_late_rows(R, tokens, pos, slot);
}
const SampleOut& Model::wait(uint64_t n) { return d_->wait(n); }
uint64_t Model::whole_rows() const { return d_->n_whole; }
void Model::set_ctl(uint64_t v) { __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE); }
void Model::step(const Ctl& c, int32_t* sampled, Sink* sink) {
  Sampling sp;
  sp.temperature = c.temperature;
  sp.seed = c.seed;
  const SampleOut& o = d_->wait(d_->launch(c.rows, c.pos0, c.tokens, sp, c.flags, sink));
  for (int r = 0; r < c.rows; ++r) sampled[r] = o.row[r].token;
}
void Model::reset() { d_->hist.clear(); }
void Model::trim_history() {
  for (TokWin& h : d_->hists) h.trim();
  d_->hist.trim();
}
void Model::set_images(int n, const int32_t* lo, const int32_t* hi, int key) {
  Impl& I = *d_;
  I.img_span.clear(), I.img_row0.clear(), I.img_key = 0;
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    if (hi[i] <= lo[i] || lo[i] < 0 || (i && lo[i] < hi[i - 1])) die("model: image span %d [%d, %d)", i, lo[i], hi[i]);
    I.img_span.emplace_back(lo[i], hi[i]), I.img_row0.push_back(total), total += hi[i] - lo[i];
  }
  if (!n) return;
  // a flight registered for the encoder grows its rows image by image (a pulling read): its view may name spans whose
  // rows are not taken yet; a span is read only once written (prefill.cu), and its rows are taken before it is encoded
  const imgrows::Ledger::Rows* r = I.core->img_find(key);
  bool grows;
  {
    std::lock_guard<std::mutex> l(I.vit.mu);
    grows = I.vit.written.count(key) > 0;
  }
  if (!r && !grows) die("model: the images of flight %d are not in the store", key);
  if (r && (grows ? r->rows > total : r->rows != total)) die("model: flight %d holds %zu image rows, its spans name %zu", key, r->rows, total);
  I.img_key = key;
}
bool Model::image_take(int key, size_t rows, int slot) { return d_->img_take(key, rows, slot); }
void Model::image_fill(int key, size_t row0, size_t n, const uint16_t* src) { d_->img_fill(key, row0, n, src); }
void Model::image_free(int key) { d_->img_free(key); }
void Model::image_trim(int key, size_t below) { d_->img_trim(key, below); }
size_t Model::image_numbers() const { return d_->img_numbers(); }
void Model::set_pos_stride(int stride, int group) {
  d_->pos_stride = std::max(1, stride);
  d_->pos_group = std::max(1, group);
}

void Model::Impl::graphs_drop() {
  if (graphs.empty()) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& g : graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  graphs.clear();
}

void Model::set_route_shift(int shift, int group) {
  group = std::max(1, group);
  if (shift == d_->route_shift && group == d_->route_group) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& g : d_->graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  d_->graphs.clear();
  d_->route_shift = shift;
  d_->route_group = group;
}
float Model::last_gpu_ms() const {
  const int slot = (int)(d_->last_n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
void Model::prefill_split(PrefillSplit* ms) const {
  if (!d_->pf || !d_->pf->split_ok) return void(*ms = {});
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[4]));
  for (int i = 0; i < PrefillSplit::kParts; ++i) CUDA_CHECK(cudaEventElapsedTime(ms->part(i), d_->ev_pf[i], d_->ev_pf[i + 1]));
}
bool Model::prefill_joins(PrefillJoins* ms, int* pairs) const {
  const detail::Prefill* p = d_->pf.get();
  if (!p || !p->stall) return false;
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[4]));
  ms->attn = ms->moe = ms->ffn = 0.f;
  for (int i = 0; i < p->jn_n; ++i) {
    float t = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&t, p->ev_jn[i][0], p->ev_jn[i][1]));
    *ms->kind(p->jn_kind[i]) += t;
  }
  CUDA_CHECK(cudaEventElapsedTime(&ms->pair, p->ev_fl[0], p->ev_fl[1]));
  *pairs = p->jn_n;
  return true;
}
void Model::mark(int i) { CUDA_CHECK(cudaEventRecord(d_->ev_mark[i], d_->st)); }
float Model::mark_ms(int i, int j) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_mark[j]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_mark[i], d_->ev_mark[j]));
  return ms;
}
float Model::last_logit(int r) const { return d_->out_h[d_->last_n % ops::kOutSlots].row[r].value; }
int Model::graph_count() const { return (int)d_->graphs.size(); }
#ifdef DSGB10_DEV
bool Model::cert_stats(uint32_t out[8]) const {
  if (!d_->cert.on) return false;
  CUDA_CHECK(cudaMemcpy(out, d_->cert.stats, 32, cudaMemcpyDeviceToHost));
  return true;
}
#endif
int Model::rank() const { return d_->rank; }
cudaStream_t Model::stream() const { return d_->st; }

void lossy_init() { dsk::oea_init(); }
void lossy_set(bool on) { dsk::oea_set(on); }
bool lossy_on() { return dsk::oea_on(); }

}  // namespace model
