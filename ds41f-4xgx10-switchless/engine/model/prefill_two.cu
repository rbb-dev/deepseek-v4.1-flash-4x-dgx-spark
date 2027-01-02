// Two passes of a prompt through the encoder together (Model::Impl::two_encode), A = the first rows, B = the rows after them. A piece of more rows than the lent set
// has: two whole passes, the second one's own arrays in the room the experts' workspace does not need here (pair_ready). A piece of 6,144 rows or more that fits the
// set: two passes of half of it, each on half of every array (halves_ready). A layer:
//
//   up(A + B)  bands(A)  bands(B)  pre(A, L+1)  pre(B, L+1)  rest(A, L+1)  rest(B, L+1)
//
//   up     the shared expert for the rows whose inputs came last, the experts' first half for both passes: one read of its weights
//   bands  a pass's second half in bands of columns, each band's sums on their way under the next (dsk::moe_band_down)
//   pre    the layer's end (the boundary after the experts), Engram's rows, wq_a and wkv; the keys' gather goes out
//   rest   the queries, the window, the compressor, the index, attention, the outputs, the boundary into the FFN, the router, the shared expert for this rank's
//          rows; the gathers of the FFN's input and of the routes go out
//
// The main stream has work of one pass while the other's rows travel. The collectives go out on the comm stream one after the other in that order, the same on every
// rank; where the main stream issues one itself (an Engram layer's rows, the replay), it waits for the comm stream first. A step waits for the transfer it reads,
// not for all of them.
//
// Two passes that take turns, the sums by bands, after
// ds41-fast (MIT). Every kernel's inputs are those of one pass
// after the other: the same bits.
#include "common/alloc_seal.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "model/halves.h"
#include "model/prefill.h"
#include "model/row_attn.h"
#include "model/nvtx.h"

namespace model {

using namespace detail;

constexpr int kCutRows = 1536;  // a pass of fewer rows a rank sends the FFN's inputs in one part
constexpr size_t kCompTail = (size_t)16 * kHead * 4;  // 16 rows' keys, and again their scores
inline size_t comp_piece(int q) { return (size_t)q / 2 * attn::kCompEntryBytes + 2 * kCompTail; }

struct Model::Impl::Half {
  Prefill::Rows* rs = nullptr;
  int a = 0, M = 0, set = 0;    // its first position, rows, Engram lookups
  int base = 0, skip = 0;       // the position its window buffer begins at, its rows that store nothing
  int rq = 0, r0 = 0, n = 0;    // rows a rank, this rank's first row and count
  std::vector<std::pair<int, const std::vector<uint32_t>*>> snaps;
  bool early = false;             // both passes' Engram lookups were asked for before this piece began
  int which = 0, jm = 0, jr = 0;  // the first or the second pass, the rows of both, this one's first among them
  int cut = 0;                    // the row the second part begins at; 0: one part
  bool pair = false;              // both passes' second halves in one read (dsk::moe_band_pair)
  bool local = false;             // each rank compresses its own rows and sends the entries (layers of ratio 2); else the projections travel
  uint8_t* comp = nullptr;        // the entries as they travel
  // Only the window keys another rank reads travel.
  bool keys8 = false;
  bf16* wkv_out = nullptr;
  uint8_t* box = nullptr;         // those rows, a part a rank
  int box_rows = 0;               // rows of a part
  // The compressor's entries and the experts' routes go straight into place; two places for the routes, by the layer's parity.
  bool comp_room = false, routes_room = false;
  int* ridx_at[2] = {};
  float* rwts_at[2] = {};
  attn::WinRuns mine, theirs;
  cudaEvent_t keys = nullptr, routes = nullptr, sums = nullptr, cells = nullptr;  // the comm stream has passed its keys' gather, its routes', its experts' last sums
};

bool Model::Impl::two_ready() { return pair_ready(); }

// Two passes of M rows each in the ring's room, where it holds them: false, and nothing set, where it does not.
static bool in_room(Prefill::Joint& j, const comm::DevChannel& ch, int M) {
  if (ch.room_bytes < placed_room(M)) return false;
  const size_t J = (size_t)2 * M;
  j.yq = ch.room, j.ys = ch.room + J * kDim;
  for (int k = 0; k < 2; ++k) j.kvx[k] = reinterpret_cast<bf16*>(ch.room + J * (kDim + kDim / 32)) + (size_t)k * M * kHead;
  return true;
}

bool Model::Impl::pair_ready() {
  if (!pf || !row_attn.on || !pf_big_ready() || pf->big.blocks.empty()) return false;
  Prefill& p = *pf;
  if (p.pair.of == p.big.blocks[0].first) return !p.pair.refused;
  p.pair.of = p.big.blocks[0].first, p.pair.refused = true;
  const int M = p.big.cap, Q = q_rows(M), J = 2 * M;
  const alloc_seal::Scoped seal(alloc_seal::kRegion);  // the pinned arrays of the second pass
  size_t size = 0, at = 0, k = 0;
  for (const auto& b : p.big.blocks)
    if (b.first == p.big.moe_ws) size = b.second;
  auto take = [&]<class T>(T*& to, size_t n) {
    to = reinterpret_cast<T*>(static_cast<char*>(p.big.moe_ws) + at);
    at += (n * sizeof(T) + 255) & ~(size_t)255;
  };
  auto own = [&]<class T>(T*& to, size_t n) {  // pinned host memory: the store writes there
    const size_t need = n * sizeof(T);
    if (k == p.pair.spare.size()) p.pair.spare.emplace_back(reinterpret_cast<char*>(halloc<uint8_t>(need)), need);
    if (p.pair.spare[k].second != need) die("model: the pair's own array of %zu bytes was %zu", need, p.pair.spare[k].second);
    to = reinterpret_cast<T*>(p.pair.spare[k++].first);
  };
  Prefill::Rows r = p.big;  // the scratch of both
  r.blocks.clear(), r.moe_ws = nullptr;
  for (int s = 0; s < 2; ++s) r.ids[s].clear(), r.e_pos0[s] = -1, r.e_n[s] = 0, r.e_unit[s] = -1;
  take(r.x, (size_t)Q * kHcDim), take(r.mid, (size_t)Q * kHcDim), take(r.sub, (size_t)Q * kDim), take(r.y, (size_t)Q * kDim);
  take(r.a_pre, (size_t)Q * kHc), take(r.a_post, (size_t)Q * kHc), take(r.a_comb, (size_t)Q * kHc * kHc);
  take(r.pm, (size_t)Q * kHc), take(r.f_post, (size_t)Q * kHc), take(r.f_comb, (size_t)Q * kHc * kHc);
  take(r.qa, (size_t)4 * Q * kQLora), take(r.kvx, (size_t)4 * Q * kHead);
  take(r.ckvf, (size_t)4 * Q * kHead), take(r.cscf, (size_t)4 * Q * kHead);  // passes from an odd position gather their projections, one while the other writes its own
  take(r.tok, (size_t)5 * Q), take(r.pos, M), take(r.counters, Q);
  for (int L = 0; L < kEncoderLayers; ++L)
    if (idx_src(L)) take(r.topk[idx_slot(L)], (size_t)4 * Q * kIdxTopk);
  Prefill::Joint j;
  // the experts' inputs in the ring's room where it has one: every rank writes its rows straight into the others' (comm::allgather_placed). A pass's rows of a layer are
  // overwritten only after its sums of the layer before have come from every rank, which each sends when its experts have read them.
  // The window keys likewise: a rank writes a layer's into its own ring before its experts run.
  if (!in_room(j, ch, M)) take(j.yq, (size_t)J * kDim), take(j.ys, (size_t)J * (kDim / 32));
  take(j.ridx, (size_t)J * kTopK), take(j.rwts, (size_t)J * kTopK);
  for (auto& c : j.comp) take(c, kRanks * comp_piece(Q));
  uint8_t* ws = nullptr;
  take(ws, dsk::moe_prefill_workspace_bytes(J, kExperts, true));
  j.ws = ws;
  const size_t seg = (size_t)M * kEngramCols * kEngramRow;  // of e_send; the lent set's pass uses the first half, this one the second
  own(r.tok_h, (size_t)5 * Q);
  r.e_gath = p.big.e_gath + seg / 2 * 3;  // both passes' cells lie there at once
  for (int s = 0; s < 2; ++s)
    for (int e = 0; e < 2; ++e) r.e_send[s][e] = p.big.e_send[s][e] + seg / 2, own(r.e_off[s][e], (size_t)Q * kEngramCols);
  for (auto& row : r.e_row) own(row, Q);
  const bool fresh = p.pair.spare.size() <= k;
  own(r.e_done, 4), own(r.e_wait, 4);
  if (fresh) std::fill(r.e_done, r.e_done + 4, 0), std::fill(r.e_wait, r.e_wait + 4, 0);
  for (auto& half : p.ev_two)
    for (auto& ev : half)
      if (!ev) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  p.pair.refused = at > size;
  if (rank == 0) std::printf("prefill: two passes of %d rows in one set of buffers: %.0f of the experts' %.0f MB%s\n", M, at / 1e6, size / 1e6, at > size ? ", they do not fit" : "");
  if (p.pair.refused) return false;
  p.two = std::move(r), p.joint = j;
  return true;
}

// Where a half set's array of `need` bytes lies in the set's of `bytes`; -1: it does not halve
inline int64_t half_at(size_t need, size_t bytes, int half) {
  const size_t at = half ? (bytes - need) & ~(size_t)255 : 0;
  return 2 * need <= bytes && (!half || at >= need) ? (int64_t)at : -1;
}
constexpr size_t kHalfOwnMax = (size_t)16 << 20;  // the MoE's workspace is larger: both halves use the whole set's

struct SizeAlloc {  // the bytes of every array rows_alloc asks for, in its order
  bool ok = true;
  std::vector<size_t> v;
  template <class T>
  T* d(size_t n) { return v.push_back(n * sizeof(T)), reinterpret_cast<T*>(16); }
  template <class T>
  T* h(size_t n) { return d<T>(n); }
};

uint64_t detail::two_own_bytes(int M) {
  SizeAlloc set, half;
  Prefill::Rows r;
  rows_alloc(r, M, set), rows_alloc(r, M / 2, half);
  uint64_t own = (uint64_t)5 * q_rows(M) * sizeof(*r.tok_h) + 4 * (uint64_t)q_rows(M) * kEngramCols * sizeof(**r.e_off[0]) + 2 * (uint64_t)q_rows(M) * sizeof(**r.e_row) + 4 * sizeof(*r.e_done) + 4 * sizeof(*r.e_wait);  // pair_ready's
  for (size_t k = 0; k < half.v.size(); ++k)
    for (int h = 0; h < 2; ++h)
      if (half.v[k] <= kHalfOwnMax && half_at(half.v[k], set.v[k], h) < 0) own += half.v[k];
  return own + 2 * kRanks * comp_piece(q_rows(M / 2));
}

// Hands out a half of every array of a set that rows_alloc made, in the same order. What does not halve (rows + 127, a few flags) comes from its own memory.
struct HalfAlloc {
  bool ok = true;
  const std::vector<std::pair<char*, size_t>>& of;
  int half;
  std::vector<std::pair<char*, size_t>>& spare;
  size_t k = 0, own = 0;
  int none = 0;  // arrays without a half
  template <class T, bool HOST>
  T* take(size_t n) {
    const size_t need = n * sizeof(T);
    if (k >= of.size()) die("model: a half set of row buffers asks for %zu arrays, the set has %zu", k + 1, of.size());
    const auto& [p, bytes] = of[k++];
    if (const int64_t at = half_at(need, bytes, half); at >= 0) return reinterpret_cast<T*>(p + at);
    if (need > kHalfOwnMax) return ++none, nullptr;
    if (own == spare.size()) {
      spare.emplace_back(HOST ? reinterpret_cast<char*>(halloc<uint8_t>(need)) : reinterpret_cast<char*>(dalloc<uint8_t>(need)), need);
      if (HOST) std::fill(spare[own].first, spare[own].first + need, (char)0);  // the flags count from 0
    }
    if (spare[own].second != need) die("model: a half set's own array of %zu bytes was %zu", need, spare[own].second);
    return reinterpret_cast<T*>(spare[own++].first);
  }
  template <class T>
  T* d(size_t n) { return take<T, false>(n); }
  template <class T>
  T* h(size_t n) { return take<T, true>(n); }
};

bool Model::Impl::halves_ready() {
  if (!pf || !row_attn.on || !pf_big_ready() || pf->big.blocks.empty()) return false;
  Prefill& p = *pf;
  if (p.hv.of == p.big.blocks[0].first) return true;
  const int H = p.big.cap / 2;
  const alloc_seal::Scoped seal(alloc_seal::kRegion);  // the few arrays that do not halve
  for (auto& half : p.ev_two)
    for (auto& ev : half)
      if (!ev) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  for (int k = 0; k < 2; ++k) {
    Prefill::Rows r;
    HalfAlloc al{true, p.big.blocks, k, p.hv.spare[k]};
    rows_alloc(r, H, al);
    if (al.none != !r.moe_ws) die("model: %d arrays of a set of %d rows do not halve", al.none, p.big.cap);
    r.e_last = p.big.e_last;
    p.hv.h[k] = std::move(r);
    p.hv.h[k].moe_ws = nullptr;
    if (!p.hv.comp[k]) p.hv.comp[k] = dalloc<uint8_t>(kRanks * comp_piece(q_rows(H)));
  }
  p.hv.of = p.big.blocks[0].first;
  if (rank == 0) {
    size_t own = 0;
    for (const auto* v : {&p.pair.spare, &p.hv.spare[0], &p.hv.spare[1]})
      for (const auto& b : *v) own += b.second;
    std::printf("prefill: two passes of %d rows in one set of buffers; arrays of their own beside it, the pair's included: %.1f MB of %.1f\n", H,
                (own + 2 * kRanks * comp_piece(q_rows(H))) / 1e6, two_own_bytes(p.big.cap) / 1e6);
  }
  return true;
}

// The lent set, its halves and the second pass of a pair write their Engram rows into the same buffers. Before a lookup from position a on into set `set` of one of
// them, a lookup of another that no chunk used is waited for and forgotten; not the one it is the partner of (the pass before it, into its own half of the buffers).
void Model::Impl::lookups_overlap(int a, int set) {
  Prefill& p = *pf;
  Prefill::Rows* const all[4] = {&p.big, &p.two, &p.hv.h[0], &p.hv.h[1]};
  if (std::find(all, all + 4, p.rs) == all + 4) return;
  for (Prefill::Rows* r : all) {
    if (r == p.rs || !r->cap || !r->e_done) continue;
    const bool partner = (p.rs == &p.two && r == &p.big) || (p.rs == &p.hv.h[1] && r == &p.hv.h[0]);
    if (partner && r->e_pos0[set] >= 0 && r->e_pos0[set] + r->e_n[set] == a && r->e_ep[set] == hist_ep[cur_unit]) continue;
    lookups_drop(r->e_pos0[set], r->e_done + 2 * set, r->e_wait + 2 * set);
    for (int i = 2 * set; i < 2 * set + 2; ++i)
      while (__atomic_load_n(&r->e_done[i], __ATOMIC_ACQUIRE) < r->e_wait[i]) {
      }
    r->e_pos0[set] = -1;
  }
}
void Model::Impl::same_set() {
  Prefill& p = *pf;
  p.two.e_last = p.hv.h[0].e_last = p.hv.h[1].e_last = p.big.e_last;
}
bool Model::Impl::pair_lookups(int a, int M) {
  Prefill& p = *pf;
  std::vector<engram::Request> later;
  same_set();
  p.rs = &p.big;
  const int s = prefill_set(a, p.big.cap, &later);
  p.rs = &p.two;
  const int t = prefill_set(a + p.big.cap, M - p.big.cap, &later);
  p.rs = &p.big;
  for (const engram::Request& rq : later) store->submit(rq);
  if (store) store->needed();
  if (s != t) die("model: a pair's Engram lookups in sets %d and %d", s, t);
  const bool fits = !store || !p.two.e_over[t];
  p.big.e_last = fits ? s : 1 - s;  // not used yet
  same_set();
  return fits;
}

int Model::pair_rows() {
  dsk::prefill_tune_poll();
  return dsk::prefill_from() ? dsk::prefill_from() : kPairFrom;
}
void Model::prefill_from(int rows) { d_->pf_from = rows; }
bool Model::prefill_apart_asked() {
  dsk::prefill_tune_poll();
  return !dsk::prefill_pair();
}
void Model::prefill_apart(bool apart) { d_->pf_apart = apart; }
int Model::Impl::halves_first(int M, bool ced) {
  if (!dsk::prefill_two() || !ced || opt.wave_probe || !pair_at(M, pf_from)) return 0;  // the probe times a single pass
  if (!halves_ready()) return 0;
  const Prefill& p = *pf;
  const int cap = p.hv.h[0].cap, A = first_half(M, pf_from, cap), B = M - A;
  if (!A || !dsk::moe_band_fits(ch, q_rows(A), q_rows(B))) return 0;
  for (const int m : {A, B})
    if (!rowattn::by_rows(row_attn, 0, m, q_rows(m), cap)) return 0;
  return A;
}

// Whether a piece of more rows than the lent set has may run as two passes: the encoder alone, both by rows, the sums of a band in the ring's buffers
bool Model::Impl::two_fits(int M, bool ced) const {
  const Prefill& p = *pf;
  const int A = p.big.cap, B = M - A;
  if (!dsk::prefill_two() || !ced || B < 1024 || B > p.two.cap || opt.wave_probe) return false;
  if (!dsk::moe_band_fits(ch, q_rows(A), q_rows(B)) || A != kRanks * q_rows(A)) return false;
  for (const int m : {A, B})
    if (!rowattn::by_rows(row_attn, 0, m, q_rows(m), p.big.cap)) return false;
  return true;
}

void Model::Impl::half_use(const Half& h) {
  Prefill& p = *pf;
  p.rs = h.rs, p.rq = h.rq, p.r0 = h.r0, p.n = h.n, p.a_cur = h.a;
}

// The comm stream goes on after the main stream's work so far
void Model::Impl::comm_after() {
  Prefill& p = *pf;
  CUDA_CHECK(cudaEventRecord(p.ev_grp[0], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[0], 0));
}
void Model::Impl::comm_join() {
  Prefill& p = *pf;
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// The end of layer L - 1 and the first part of layer L's attention (L = 20: the end alone, y and its mixes for layer 20's compressor and the replay)
void Model::Impl::half_pre(Half& h, int L) {
  NVTX_RANGE("two pre L%02d a=%d", L, h.a);
  half_use(h);
  Prefill& p = *pf;
  Prefill::Rows& r = *h.rs;
  const int n = h.n;
  const bool eng = L < kEncoderLayers && engram_layer(L) && store;
  if (L > 0) {
    CUDA_CHECK(cudaStreamWaitEvent(st, h.sums, 0));
    if (n > 0) {
      // The experts' sums lie in the room of the stream between the attention and the experts (r.mid), which nobody wrote: boundary_p calculates it again. The
      // attention reads y as bytes only, but in the layers that compress.
      ablit_ffn(L - 1, r.mid, n, h.jr + h.r0, h.jm);
      const Before att{r.sub, r.a_post, r.a_comb, L < kEncoderLayers && !kv_src(L)};
      boundary_p(n, r.mid, r.x, r.f_post, r.f_comb, r.pm, r.x, eng ? -1 : L, 0, r.a_pre, r.a_post, r.a_comb, &att);
    }
  }
  if (L == kEncoderLayers) return;
  if (eng) {
    CUDA_CHECK(cudaStreamWaitEvent(st, h.cells, 0));
    engram_apply_p(L, h.set);
  }
  if ((L == 0 || eng) && n > 0) boundary_p(n, nullptr, r.x, nullptr, nullptr, r.pm, nullptr, L, 0, r.a_pre, r.a_post, r.a_comb);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = h.rq;
  const size_t r0 = h.r0;
  const int ncomp = kv_src(L) && h.skip < h.M ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, r.qa + r0 * kQLora, kQLora}, {g.wkv, g.skv, h.wkv_out, kHead}};
    dsk::gemm_fp8_p(r.yq + r0 * kDim, r.ys + r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (ncomp) {
      dsk::gemm_bf16_p(r.y, n, g.ckv, kHead, kDim, r.ckvf + r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(r.y, n, g.cgate, kHead, kDim, r.cscf + r0 * kHead, st);
      else ops::round_bf16(r.ckvf + r0 * kHead, (size_t)n * kHead, st);
    }
  }
  const bool local = h.local && ncomp == 2;
  if (local) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::CompressorWeights cw{2, nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    if (n > 0)
      attn::compressor_emit(r.ckvf + r0 * kHead, r.cscf + r0 * kHead, r.pos + r0, n, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, yarn(), k.compressed(), k.keys(),
                            nullptr, 0, st);
    uint8_t* const mine = h.comp + rank * comp_piece(Q);
    attn::compressor_piece(k.compressed(), k.keys(), (uint32_t)(h.a + (int)r0) / 2, n / 2, mine, true, st);
    if (n >= 16) {  // the carry's rows: the last rank with rows has as many (h.local)
      const size_t last = (r0 + n - 16) * kHead, at = (size_t)Q / 2 * attn::kCompEntryBytes;
      CUDA_CHECK(cudaMemcpyAsync(mine + at, r.ckvf + last, kCompTail, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(mine + at + kCompTail, r.cscf + last, kCompTail, cudaMemcpyDeviceToDevice, st));
    }
  }
  if (h.keys8) {
    const int base = h.base;
    if (n > 0) attn::kv_write(U(h.wkv_out), U(w.kv_norm), r.pos + r0, L < 2 ? plain() : yarn(), attn::Window{r.lin_kv, r.lin_sc, -1, base}, nullptr, n, st);
    attn::window_runs(r.lin_kv, r.lin_sc, h.box, h.box_rows, h.mine, true, st);
  }
  const comm::AgSeg agl[2] = {{r.kvx + r0 * kHead, r.kvx, (size_t)Q * kHead * 2}, {h.comp + rank * comp_piece(Q), h.comp, comp_piece(Q)}};
  const comm::AgSeg ag[3] = {{r.kvx + r0 * kHead, r.kvx, (size_t)Q * kHead * 2},
                             {r.ckvf + r0 * kHead, r.ckvf, (size_t)Q * kHead * 4},
                             {r.cscf + r0 * kHead, r.cscf, (size_t)Q * kHead * 4}};
  comm_after();
  const size_t part = (size_t)h.box_rows * attn::kWinRowBytes;
  const comm::AgSeg ag8[3] = {{h.box + rank * part, h.box, part}, local ? agl[1] : ag[1], ag[2]};
  const comm::AgSeg* const s = h.keys8 ? ag8 : local ? agl : ag;
  const int segs = local ? 2 : 1 + ncomp;
  const int direct = h.keys8 && local && h.comp_room ? 2 : 1, placed = comm::allgather_placed(ch, s, direct, p.cs) ? direct : 0;  // straight into place
  if (segs > placed) comm::allgather_multi(ch, s + placed, segs - placed, p.cs, dsk::prefill_rs_blocks());
  CUDA_CHECK(cudaEventRecord(h.keys, p.cs));
}

// Layer L's attention from the queries on, and the FFN's first part
void Model::Impl::half_rest(Half& h, int L) {
  NVTX_RANGE("two rest L%02d a=%d", L, h.a);
  half_use(h);
  Prefill& p = *pf;
  Prefill::Rows& r = *h.rs;
  if (h.routes_room) {
    p.joint.ridx = h.ridx_at[L & 1], p.joint.rwts = h.rwts_at[L & 1];
    r.ridx = p.joint.ridx + (size_t)h.jr * kTopK, r.rwts = p.joint.rwts + (size_t)h.jr * kTopK;
  }
  auto send_routes = [&](const comm::AgSeg* s) {
    if (!h.routes_room || !comm::allgather_placed(ch, s, 2, p.cs)) comm::allgather_multi(ch, s, 2, p.cs, dsk::prefill_rs_blocks());
  };
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int n = h.n, Q = h.rq, M = h.M, a = h.a;
  const size_t r0 = h.r0;
  const int ncomp = kv_src(L) && h.skip < h.M ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  const rowattn::Weights rw{g.wqb, g.sqb, g.woa, g.soa, g.wob, g.sob, g.sink};
  rowattn::queries(rw, w.q_norm, n, Q, r.qa + r0 * kQLora, r.qr + r0 * kQLora, r.qq + r0 * kQLora, r.qs + r0 * (kQLora / 32), r.q, st);
  CUDA_CHECK(cudaStreamWaitEvent(st, h.keys, 0));
  const int base = h.base;
  const attn::Rope tab = L < 2 ? plain() : yarn();
  const attn::Window win{r.lin_kv, r.lin_sc, -1, base};
  ring_copy(L, base, a, base, true);
  if (h.keys8) attn::window_runs(r.lin_kv, r.lin_sc, h.box, h.box_rows, h.theirs, false, st);
  else attn::kv_write(U(r.kvx), U(w.kv_norm), r.pos, tab, win, nullptr, M, st);
  if (ncomp) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    if (h.local && ncomp == 2) {
      for (int j = 0; j < kRanks; ++j)
        if (j != rank) attn::compressor_piece(k.compressed(), k.keys(), (uint32_t)(a + j * Q) / 2, std::min(Q, M - j * Q) / 2, h.comp + j * comp_piece(Q), false, st);
      const uint8_t* const tail = h.comp + (M - 1) / Q * comp_piece(Q) + (size_t)Q / 2 * attn::kCompEntryBytes;
      attn::compressor_carry(reinterpret_cast<const float*>(tail), reinterpret_cast<const float*>(tail + kCompTail), r.pos + M - 16, 16,
                             attn::CompressorCarry{k.carry_kv, k.carry_sc}, st);
    } else {
      attn::compressor_emit(r.ckvf + (size_t)h.skip * kHead, r.cscf + (size_t)h.skip * kHead, r.pos + h.skip, M - h.skip, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, yarn(), k.compressed(),
                            k.keys(), nullptr, 0, st);
    }
  }
  if (idx_src(L)) index_p(L, a, M, true);
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : r.topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  uint8_t* wide = Q >= 128 ? reinterpret_cast<uint8_t*>(r.qa + (rank == 0 ? (size_t)Q * kQLora : 0)) : nullptr;  // as attention_p
  rowattn::attend(rw, n, Q, r.q, r.pos + r0, tab, win, ckv, tk ? tk + r0 * kIdxTopk : nullptr, kmax, r.oe(), r.oes(), st, wide, runup::low(p.own_slice().up));
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : h.snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    bk_copy(*sn.second, snap_kv_off(L), r.lin_kv + off * kHead, kSnapKv, true);
    bk_copy(*sn.second, snap_sc_off(L), r.lin_sc + off * (kHead / 32), kSnapSc, true);
  }
  // rows [o, o + m) of this rank's: the output projections, the boundary into y; then the gate and the routes
  auto out = [&](size_t o, int m) {
    if (m < 1) return;
    rowattn::output(rw, m, Q, r.oe() + o * kQ, r.oes() + o * (kQ / 32), r.oqa + o * kOPart, r.osa + o * (kOPart / 32), r.part, r.sub + o * kDim, st);
    ablit_input_p(L, m, Q, r.oqa + o * kOPart, r.osa + o * (kOPart / 32), r.sub + o * kDim);
    ablit::rows_bf16_lam(U(r.sub + o * kDim), m, kDim, ab, L, pf_ablit, st);
    boundary_p(m, r.sub + o * kDim, r.x + o * kHcDim, r.a_post + o * 4, r.a_comb + o * 16, r.a_pre + o * 4, nullptr, L, 1, r.pm + o * 4, r.f_post + o * 4, r.f_comb + o * 16,
               nullptr, (int)o);
  };
  auto route = [&](size_t o, int m) {
    if (m < 1) return;
    dsk::gemm_bf16_p(r.y + o * kDim, m, w.gate, kExperts, kDim, r.gl + o * kExperts, st);
    auto top = [&](size_t i, int k, const float* bias) {
      dsk::router_topk(r.gl + i * kExperts, bias, k, kExperts, r.ridx + (r0 + i) * kTopK, r.rwts + (r0 + i) * kTopK, kRouteScale, st);
    };
    top(o, m, w.gate_bias);
    if (!img_span.empty() && w.gate_bias_vl)  // vision: an image's rows route with the bias of their own (ffn_p)
      img_runs(a + h.r0 + (int)o, m, [&](size_t, int i0, int i1) { top(o + i0, i1 - i0, w.gate_bias_vl); });
  };
  if (h.cut) {
    // The second pass's FFN inputs go out in two parts (after ds41-fast, MIT). Every rank cuts at the same row.
    for (int i = 0; i < 2; ++i) {
      const size_t o = i ? (size_t)h.cut : 0;
      const int m = i ? n - h.cut : std::min(n, h.cut);
      out(o, m);
      auto seg = [&](auto* a, size_t w, int part) {  // that part of every rank's rows
        using T = std::remove_pointer_t<decltype(a)>;
        const size_t at = part ? (size_t)h.cut : 0, rows = part ? (size_t)(Q - h.cut) : (size_t)h.cut;
        return comm::AgSeg{a + (r0 + at) * w, a + at * w, rows * w * sizeof(T), (size_t)Q * w * sizeof(T)};
      };
      const comm::AgSeg s[4] = {seg(r.yq, kDim, i), seg(r.ys, kDim / 32, i), seg(r.ridx, kTopK, 0), seg(r.rwts, kTopK, 0)};
      comm_after();
      if (!comm::allgather_placed(ch, s, 2, p.cs)) comm::allgather_multi(ch, s, i ? 4 : 2, p.cs, dsk::prefill_rs_blocks());  // with the second part the routes
      else if (i) send_routes(s + 2);
      route(o, m);
      if (i == 0) continue;
      const comm::AgSeg t[2] = {seg(r.ridx, kTopK, 1), seg(r.rwts, kTopK, 1)};
      comm_after();
      send_routes(t);
      CUDA_CHECK(cudaEventRecord(h.routes, p.cs));
    }
    dsk::moe_shared_rows(p.joint.yq, p.joint.ys, h.jr + (int)r0, n, h.jm, kExperts, w.moe, p.joint.ws, st, true);
    return;
  }
  out(0, n);
  // the FFN's input goes out; under it the router and the shared expert for this rank's rows; then the routes
  const comm::AgSeg agy[2] = {{r.yq + r0 * kDim, r.yq, (size_t)Q * kDim}, {r.ys + r0 * (kDim / 32), r.ys, (size_t)Q * (kDim / 32)}};
  comm_after();
  if (!comm::allgather_placed(ch, agy, 2, p.cs)) comm::allgather_multi(ch, agy, 2, p.cs, dsk::prefill_rs_blocks());
  route(0, n);
  dsk::moe_shared_rows(p.joint.yq, p.joint.ys, h.jr + (int)r0, n, h.jm, kExperts, w.moe, p.joint.ws, st, true);
  const comm::AgSeg agr[2] = {{r.ridx + r0 * kTopK, r.ridx, (size_t)Q * kTopK * 4}, {r.rwts + r0 * kTopK, r.rwts, (size_t)Q * kTopK * 4}};
  comm_after();
  send_routes(agr);
  CUDA_CHECK(cudaEventRecord(h.routes, p.cs));
}

// The abliteration's share in the experts' sums `y` of layer L: rows [row, row + n) of the `rows` both passes have (ffn_p; both_up made the dot products)
void Model::Impl::ablit_ffn(int L, bf16* y, int n, int row, int rows) {
  const int slot = ablit::slot_of(pf_ablit);
  if (ab.slot_shexp(slot, L)) ablit::shexp_apply_bf16(U(y), n, kDim, row, rows, ab, L, pf_ablit, st);
  if (ab.slot_ffn_all(slot, L)) ablit::ffn_rows_bf16_lam(U(y), n, kDim, ab, L, pf_ablit, st);
}

// Layer L's Engram cells of both passes, where it takes any, while the experts of the layer before work. In one exchange that starts before them: a second kernel would
// find no room beside their first half, and the bands wait for it.
void Model::Impl::both_cells(Half& A, Half& B, int L) {
  if (L >= kEncoderLayers || !engram_layer(L) || !store) return;
  Prefill& p = *pf;
  comm_after();
  const Lookups of[2] = {{A.rs, A.set}, {B.rs, B.set}};
  engram_fetch(L, of, 2, p.cs, dsk::prefill_rs_blocks());
  for (Half* h : {&A, &B}) CUDA_CHECK(cudaEventRecord(h->cells, p.cs));
}

// The experts' first half for both passes: one read of its weights
void Model::Impl::both_up(Half& A, Half& B, int L) {
  NVTX_RANGE("two up L%02d a=%d and %d", L, A.a, B.a);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  for (Half* h : {&A, &B}) {  // A's shared-expert rows run while B's inputs arrive
    CUDA_CHECK(cudaStreamWaitEvent(st, h->routes, 0));
    const int end = h->r0 + h->n;
    dsk::moe_shared_rows(p.joint.yq, p.joint.ys, h->jr, std::min(h->r0, h->M), h->jm, kExperts, w.moe, p.joint.ws, st, true);
    if (end < h->M) dsk::moe_shared_rows(p.joint.yq, p.joint.ys, h->jr + end, h->M - end, h->jm, kExperts, w.moe, p.joint.ws, st, true);
  }
  if (const int slot = ablit::slot_of(pf_ablit); ab.slot_shexp(slot, L)) {  // every rank's dot products of every row, gathered before the bands' numbers begin
    const uint8_t *hq, *hs;
    dsk::moe_prefill_shared(p.joint.ws, A.jm, kExperts, &hq, &hs);
    ablit::shexp_dots(ab, L, A.jm, hq, 576, hs, 18, st, slot);
    comm_after();
    comm::allgather(ch, ab.c_part, ab.c_all, (size_t)((A.jm + 1) & ~1) * ablit::kK * 4, p.cs);
  }
  if (L > 0 || A.early) both_cells(A, B, L + 1);
  p.band.begin(ch, p.joint.ws, A.M + B.M, kExperts, st, p.cs);
  dsk::moe_band_up(p.joint.yq, p.joint.ys, A.M, B.M, A.rq, B.rq, p.joint.ridx, p.joint.rwts, kExperts, w.moe, p.joint.ws, st, A.pair);
}

// Both passes' second halves band by band, their sums behind them (dsk::moe_band_down)
void Model::Impl::both_down(Half& A, Half& B, int L) {
  NVTX_RANGE("two bands L%02d a=%d and %d", L, A.a, B.a);
  Prefill& p = *pf;
  if (A.pair)
    dsk::moe_band_down(ch, p.band, dsk::kBandPair, A.M, B.M, A.rq, B.rq, kExperts, lw[L].moe, p.joint.ws, A.rs->mid, kDim, st, p.cs, dsk::prefill_comb_blocks(), B.rs->mid);
  for (Half* h : {&A, &B}) {
    dsk::moe_band_down(ch, p.band, A.pair ? dsk::kBandLast + h->which : h->which, A.M, B.M, A.rq, B.rq, kExperts, lw[L].moe, p.joint.ws, h->rs->mid, kDim, st, p.cs, dsk::prefill_comb_blocks());
    CUDA_CHECK(cudaEventRecord(h->sums, p.cs));
  }
}
// The encoder's 20 layers over [a, a + M) as two passes; rows_in: a pass's tokens and embeddings into the row set in use (prefill's first part)
// The window rows other ranks read, as runs. false: too many runs.
template <class H>
static bool window_box(H& h, int rank, size_t room, bool last) {
  const int back = h.a - h.base;  // the window's rows before the pass
  h.mine.n = h.theirs.n = h.box_rows = 0;
  for (int k = 0; k < kRanks; ++k) {
    const int lo = std::min(h.M, k * h.rq), hi = std::min(h.M, lo + h.rq);
    attn::WinRuns& w = k == rank ? h.mine : h.theirs;
    int slot = 0;
    auto run = [&](int from, int to) {  // rows of the pass
      from = std::max(from, lo), to = std::min(to, hi);
      if (from >= to) return true;
      if (w.n == attn::kMaxWinRuns) return false;
      w.r[w.n++] = {back + from, k, slot, to - from};
      slot += to - from;
      return true;
    };
    // the piece's end goes back to the ring
    if (!run(last && hi > h.M - attn::kRing ? std::min(hi - 128, h.M - attn::kRing) : hi - 128, hi)) return false;
    for (const auto& sn : h.snaps)
      if (!run(sn.first - kSnapRows - h.a, sn.first - h.a)) return false;
    h.box_rows = std::max(h.box_rows, slot);
  }
  return h.rq >= 128 && (size_t)kRanks * h.box_rows * attn::kWinRowBytes <= room;  // whether it fits kvx
}

void Model::Impl::two_encode(int a, int M, const std::vector<std::pair<int, const std::vector<uint32_t>*>>& snaps, int half) {
  Prefill& p = *pf;
  Prefill::Rows* const set[2] = {half ? &p.hv.h[0] : &p.big, half ? &p.hv.h[1] : &p.two};
  const int first = half ? half : p.big.cap;
  const Prefill::Joint whole = p.joint;
  if (half) {
    p.joint = {p.big.yq, p.big.ys, p.big.ridx, p.big.rwts, p.big.moe_ws, {}, {p.hv.comp[0], p.hv.comp[1]}};
    in_room(p.joint, ch, p.big.cap / 2);
  }
  same_set();
  Half h[2];
  struct Own {  // each set's own arrays while the joint ones stand in for them
    uint8_t *yq, *ys;
    int* ridx;
    float* rwts;
    bf16* kvx;
    uint8_t *lin_kv, *lin_sc;
  } own[2];
  std::vector<engram::Request> later;
  for (int k = 0; k < 2; ++k) {
    Half& x = h[k];
    x.rs = set[k];
    x.a = k ? a + first : a, x.M = k ? M - first : first;
    x.base = runup::base(p.own_slice().up, x.a, attn::kWindow), x.skip = runup::skip(p.own_slice().up, x.a, x.M);
    x.rq = q_rows(x.M), x.r0 = rank * x.rq, x.n = std::max(0, std::min(x.rq, x.M - x.r0));
    x.keys = p.ev_two[k][0], x.routes = p.ev_two[k][1], x.sums = p.ev_two[k][2], x.cells = p.ev_two[k][3];
    for (const auto& sn : snaps)
      if (sn.first > x.a && sn.first <= x.a + x.M) x.snaps.push_back(sn);
    own[k] = {x.rs->yq, x.rs->ys, x.rs->ridx, x.rs->rwts, x.rs->kvx, x.rs->lin_kv, x.rs->lin_sc};
    // a pass's place in the room
    const size_t place = p.joint.kvx[1] ? (size_t)(p.joint.kvx[1] - p.joint.kvx[0]) * sizeof(bf16) : 0;
    x.keys8 = p.joint.kvx[k] && window_box(x, rank, place / 4, k == 1);
    x.comp_room = x.keys8 && kRanks * comp_piece(x.rq) <= place / 8 * 3;
    if (x.keys8) {
      x.box = reinterpret_cast<uint8_t*>(p.joint.kvx[k]);
      x.wkv_out = x.rs->kvx + (size_t)3 * x.rq * kHead;
      x.rs->lin_kv = reinterpret_cast<uint8_t*>(x.rs->kvx);
      x.rs->lin_sc = x.rs->lin_kv + (size_t)(127 + kRanks * x.rq) * kHead;
    } else {
      if (p.joint.kvx[k]) x.rs->kvx = p.joint.kvx[k];
      x.wkv_out = x.rs->kvx + x.r0 * kHead;
    }
    x.which = k, x.jm = M, x.jr = k ? first : 0;
    const size_t j = x.jr;
    x.rs->yq = p.joint.yq + j * kDim, x.rs->ys = p.joint.ys + j * (kDim / 32), x.rs->ridx = p.joint.ridx + j * kTopK, x.rs->rwts = p.joint.rwts + j * kTopK;
    half_use(x);
    x.set = prefill_set(x.a, x.M, &later);
    rows_in(x.a, x.M);
  }
  for (const engram::Request& rq : later) store->submit(rq);
  if (store) store->needed();
  h[0].early = later.empty();  // every rank's: the same commands
  p.big.e_last = set[0]->e_last;  // now, not at the end: the next piece's lookups come while this one is paused, and take the other set
  same_set();
  Half &A = h[0], &B = h[1];
  B.cut = B.rq >= kCutRows ? (B.rq / 2 + 127) & ~127 : 0;
  A.pair = !pf_apart && dsk::moe_band_pair(ch, A.rq, B.rq);
  // local: from an even position on, with 16 rows or more on the last rank that has any (the carry is made from them)
  for (int k = 0; k < 2; ++k) h[k].local = !h[k].skip && h[k].a % 2 == 0 && h[k].rq >= 16 && h[k].M - (h[k].M - 1) / h[k].rq * h[k].rq >= 16, h[k].comp = h[k].comp_room ? h[k].box + (reinterpret_cast<uint8_t*>(p.joint.kvx[1]) - reinterpret_cast<uint8_t*>(p.joint.kvx[0])) / 4 : p.joint.comp[k];
  if (h[1].keys8) {
    const size_t place = (size_t)(p.joint.kvx[1] - p.joint.kvx[0]) * sizeof(bf16), slot = place / 16 * 3, half_slot = slot / 2;
    if ((size_t)M * kTopK * 4 > half_slot) die("model: the routes of %d rows in %zu bytes of the ring's room", M, half_slot);
    for (Half& x : h) {
      x.routes_room = true;
      for (int e = 0; e < 2; ++e) {
        uint8_t* const at = reinterpret_cast<uint8_t*>(p.joint.kvx[1]) + place / 8 * 5 + e * slot;
        x.ridx_at[e] = reinterpret_cast<int*>(at), x.rwts_at[e] = reinterpret_cast<float*>(at + half_slot);
      }
    }
  }
  half_pre(A, 0), half_rest(A, 0);
  half_pre(B, 0), half_rest(B, 0);
  // the order of a layer is ds41-fast's (MIT): nothing between the bands, then both passes' keys, then both passes' attention
  bool dropped = false;
  for (int L = 0; L < kEncoderLayers; ++L) {
    if ((dropped = pause_at(L))) break;
    both_up(A, B, L), both_down(A, B, L);
    if (L == 0 && !A.early && engram_layer(1) && store) {
      // a prompt's first lookups are still being read: the first pass goes through its attention with its own while the second one's arrive
      for (Half* h : {&A, &B}) {
        comm_after();
        const Lookups of{h->rs, h->set};
        engram_fetch(1, &of, 1, p.cs, dsk::prefill_rs_blocks());
        CUDA_CHECK(cudaEventRecord(h->cells, p.cs));
        half_pre(*h, 1), half_rest(*h, 1);
      }
      continue;
    }
    half_pre(A, L + 1), half_pre(B, L + 1);
    if (L + 1 < kEncoderLayers) half_rest(A, L + 1), half_rest(B, L + 1);
  }
  comm_join();
  for (Half& x : h) {
    x.rs->e_pos0[x.set] = -1;  // used
    if (dropped) continue;
    half_use(x);
    ced_project(x.M);
    ced_keep(x.a, x.M);
  }
  for (int k = 0; k < 2; ++k) h[k].rs->yq = own[k].yq, h[k].rs->ys = own[k].ys, h[k].rs->ridx = own[k].ridx, h[k].rs->rwts = own[k].rwts, h[k].rs->kvx = own[k].kvx, h[k].rs->lin_kv = own[k].lin_kv, h[k].rs->lin_sc = own[k].lin_sc;
  p.joint = whole;
  p.rs = &p.big;  // the replay and the head use the whole set
}

}  // namespace model
