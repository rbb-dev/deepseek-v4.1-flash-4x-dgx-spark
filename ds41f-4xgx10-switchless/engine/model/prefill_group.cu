// Several short prompts read by one pass (prefill_group), each
// with the bits it gets alone. Layers 0-19 read every row,
// layers 20-39 the last 128 of each prompt.
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "dspark/dspark.h"
#include "kernels/prefill_attn.h"
#include "model/group_tail.h"
#include "model/nvtx.h"
#include "model/prefill.h"
#include "model/spec.h"

namespace model {

using namespace detail;

// f(prompt, first row of the pass, rows) for the rows a rank owns, prompt by prompt
template <class V, class F>
static void own_pieces(const V& v, int r0, int n, F&& f) {
  for (const auto& x : v) {
    const int lo = std::max(x.row, r0), hi = std::min(x.row + x.M, r0 + n);
    if (lo < hi) f(x, lo, hi - lo);
  }
}

int Model::group_rows_cap() const {
  const int cap = d_->pf ? d_->pf->rows.cap : std::max(d_->opt.prefill_rows, kReplay);
  // room for the rows as they arrive and for every window
  const int windows = (cap + 127 - 31 - kGroupMax * 127) / 2;
  // the replay's records use the queries' and the attention's buffers
  const int records = kRanks * (int)((size_t)cap * kQ * sizeof(bf16) / (kRanks * kCedRow) & ~(size_t)7);
  return std::clamp(records < kGroupMax * kReplay ? std::min(windows, records) : windows, 0, kGroupRows);
}

// The pass's layout for the next layers.
void Model::Impl::group_rows(std::vector<GroupRows>& v, int M) {
  Prefill& p = *pf;
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  int at = kRanks * p.rq;
  for (GroupRows& x : v) {
    x.base = std::max(x.lo, x.a - 127);
    if (x.base == x.a) x.lin = x.row;
    else x.lin = at, at += x.a - x.base + x.M;
    ops::iota(p.rs->pos + x.row, x.a, x.M, st);
  }
  if (at > p.rs->cap + 127) die("model: a group's windows take %d rows of a buffer of %d", at, p.rs->cap + 127);
}

void Model::Impl::group_engram(const std::vector<GroupRows>& v, int M, int set) {
  Prefill& p = *pf;
  if (store) lookups_drop(p.rs->e_pos0[set], p.rs->e_done + 2 * set, p.rs->e_wait + 2 * set);
  p.rs->e_pos0[set] = -1;
  if (!store) return;
  // an unused lookup may still write the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.rs->e_done[i], __ATOMIC_ACQUIRE) < p.rs->e_wait[i]) {
    }
  constexpr size_t width = 2 * kEngramCols;
  p.rs->ids[set].resize((size_t)M * width);
  for (const GroupRows& x : v) {
    const TokWin& h = hist_of(x.unit);
    if (h.base > 0 && x.a < h.base + 3) die("prefill: Engram lookups from %d, history held from %d", x.a, h.base);
    engram::hash_positions(*emap, h.data(), nullptr, x.a, x.M, p.rs->ids[set].data() + x.row * width, h.base);
  }
  engram_ask(M, set, nullptr);
  store->needed();
}

// Attention for the prompts of v, M rows in all.
void Model::Impl::group_attention(int L, const std::vector<GroupRows>& v, int M) {
  NVTX_RANGE("group attn L%02d", L);
  Prefill& p = *pf;
  Prefill::Rows& r = *p.rs;
  const LayerW& w = lw[L];
  const int n = p.n;
  const size_t r0 = p.r0, Q = p.rq;
  const int ncomp = kv_src(L) && L < kEncoderLayers ? 2 : 0;  // layer 20's compressor has run
  const attn::Rope tab = L < 2 ? plain() : yarn();
  if (n > 0) {
    attn_in_p(L, ncomp);
    own_pieces(v, p.r0, n, [&](const GroupRows& x, int i, int m) {
      const attn::Window win{r.lin_kv + (size_t)x.row * kHead, r.lin_sc + (size_t)x.row * (kHead / 32), -1, x.a};
      attn::kv_write(U(r.kvx + (size_t)i * kHead), U(w.kv_norm), r.pos + i, tab, win, nullptr, m, st);
    });
    attn::q_norm(U(r.qa + r0 * kQLora), U(w.q_norm), U(r.qr + r0 * kQLora), n, st);
    dsk::act_quant(r.qr + r0 * kQLora, n, kQLora, r.qq + r0 * kQLora, r.qs + r0 * (kQLora / 32), st);
  }
  const comm::AgSeg ag[6] = {{r.qq + r0 * kQLora, r.qq, Q * kQLora},
                             {r.qs + r0 * (kQLora / 32), r.qs, Q * (kQLora / 32)},
                             {r.lin_kv + r0 * kHead, r.lin_kv, Q * kHead},
                             {r.lin_sc + r0 * (kHead / 32), r.lin_sc, Q * (kHead / 32)},
                             {r.ckvf + r0 * kHead, r.ckvf, Q * kHead * 4},
                             {r.cscf + r0 * kHead, r.cscf, Q * kHead * 4}};
  comm::allgather_multi(ch, ag, 4 + ncomp, st);
  for (const GroupRows& x : v) {
    if (x.lin == x.row) continue;
    ring_copy(L, x.base, x.a, x.base, true, x.unit, x.lin);
    const size_t to = x.lin + x.a - x.base;
    CUDA_CHECK(cudaMemcpyAsync(r.lin_kv + to * kHead, r.lin_kv + (size_t)x.row * kHead, (size_t)x.M * kHead, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(r.lin_sc + to * (kHead / 32), r.lin_sc + (size_t)x.row * (kHead / 32), (size_t)x.M * (kHead / 32), cudaMemcpyDeviceToDevice, st));
  }
  if (ncomp) {
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    for (const GroupRows& x : v) {
      const KvSrc k = kvs0[kv_slot(L)].at(x.unit);
      attn::compressor_emit(r.ckvf + (size_t)x.row * kHead, r.cscf + (size_t)x.row * kHead, r.pos + x.row, x.M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, yarn(),
                            k.compressed(), k.keys(), nullptr, 0, st);
    }
  }
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, r.q, kQ};
  dsk::gemm_fp8_p(r.qq, r.qs, M, &qseg, 1, kQLora, st);
  if (idx_src(L)) {
    if (n > 0) {
      index_in_p(L);
      own_pieces(v, p.r0, n, [&](const GroupRows& x, int i, int m) {
        index_scan_p(L, i - p.r0, m, x.a + x.M, kvs0[kv_slot(kv_source(L))].at(x.unit).keys(), r.topk_mine);
      });
    }
    comm::allgather(ch, r.topk_mine, r.topk[idx_slot(L)], Q * kIdxTopk * 4, st);
  }
  for (const GroupRows& x : v) {
    const size_t i = x.row;
    const attn::Window win{r.lin_kv + (size_t)x.lin * kHead, r.lin_sc + (size_t)x.lin * (kHead / 32), -1, x.base};
    const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs0[kv_slot(kv_source(L))].at(x.unit).compressed();
    dsk::sparse_attn_p(U(r.q + i * kQ), r.pos + i, x.M, tab, win, ckv, L < 2 ? nullptr : r.topk[idx_slot(index_source(L))] + i * kIdxTopk, L < 2 ? 0 : kIdxTopk, w.sink,
                       r.oe() + i * kQ, r.oes() + i * (kQ / 32), st, x.lo);
    ring_copy(L, std::max(x.a, x.a + x.M - attn::kRing), x.a + x.M, x.a, false, x.unit, x.row);
  }
  attn_out_p(L, M);
  if (n > 0) {
    ablit::rows_bf16_lam(U(r.sub), n, kDim, ab, L, pf_ablit, st);
    boundary_p(n, r.sub, r.x, r.a_post, r.a_comb, r.a_pre, r.mid, L, 1, r.pm, r.f_post, r.f_comb);
  }
}

// Layer 20's compressor for every row.
void Model::Impl::group_project(const std::vector<GroupRows>& v) {
  NVTX_RANGE("group project");
  Prefill& p = *pf;
  Prefill::Rows& r = *p.rs;
  constexpr int L = kEncoderLayers;
  const LayerW& w = lw[L];
  const size_t r0 = p.r0, Q = p.rq;
  if (p.n > 0) {
    dsk::gemm_bf16_p(r.y, p.n, p.pl[L].ckv, kHead, kDim, r.ckvf + r0 * kHead, st);
    ops::round_bf16(r.ckvf + r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
  }
  const comm::AgSeg ag{r.ckvf + r0 * kHead, r.ckvf, Q * kHead * 4};
  comm::allgather_multi(ch, &ag, 1, st);
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  for (const GroupRows& x : v) {
    const KvSrc k = kvs0[kv_slot(L)].at(x.unit);
    attn::compressor_emit(r.ckvf + (size_t)x.row * kHead, r.cscf + (size_t)x.row * kHead, r.pos + x.row, x.M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, yarn(),
                          k.compressed(), k.keys(), nullptr, 0, st);
  }
}

// Layer 20's input of the rows that go on, sent to the ranks that take them over.
void Model::Impl::group_replay(const std::vector<GroupRows>& enc, std::vector<GroupRows>& dec, int M) {
  NVTX_RANGE("group replay rows");
  Prefill& p = *pf;
  const int from_q = p.rq, q = q_rows(M);
  // records by the rank they go to
  uint8_t *const out = reinterpret_cast<uint8_t*>(p.rs->q), *const in = reinterpret_cast<uint8_t*>(p.rs->o);
  if ((size_t)kRanks * q * kCedRow > (size_t)p.rs->cap * kQ * sizeof(bf16)) die("model: a group's %d replay rows do not fit", M);
  // runs of rows with one sender and one receiver
  auto runs = [&](auto&& f) {
    for (size_t k = 0; k < dec.size(); ++k) {
      const int e = enc[k].row + enc[k].M - dec[k].M, d = dec[k].row;
      for (int i = 0; i < dec[k].M;) {
        const int src = (e + i) / from_q, dst = (d + i) / q;
        const int cnt = std::min({dec[k].M - i, (src + 1) * from_q - (e + i), (dst + 1) * q - (d + i)});
        f(e + i, d + i, src, dst, cnt);
        i += cnt;
      }
    }
  };
  runs([&](int e, int d, int src, int, int cnt) {
    if (src == rank) ced_copy(p, out + (size_t)d * kCedRow, e - p.r0, cnt, true, st);
  });
  const comm::A2aSeg rec{out, kCedRow, in, kCedRow, kCedRow};
  comm::alltoall_rows(ch, &rec, 1, q, st);
  group_rows(dec, M);
  runs([&](int, int d, int src, int dst, int cnt) {
    if (dst == rank) ced_copy(p, in + ((size_t)src * q + d - p.r0) * kCedRow, d - p.r0, cnt, false, st);
  });
}

// last-layer experts on each prompt's last row only
std::vector<Model::Impl::GroupRows> Model::Impl::group_tail(const std::vector<GroupRows>& v) {
  NVTX_RANGE("group last rows");
  Prefill& p = *pf;
  Prefill::Rows& r = *p.rs;
  const int S = (int)v.size(), q = q_rows(S), r0 = p.r0;
  const GroupTail t{p.rq, q};
  // what ffn_p reads of a row; whole: a row's place in the pass, else in the rank's own rows
  struct Field {
    uint8_t* buf;
    size_t bytes;
    bool whole;
  };
  const Field f[7] = {{reinterpret_cast<uint8_t*>(r.y), (size_t)kDim * 2, false},      {reinterpret_cast<uint8_t*>(r.mid), (size_t)kHcDim * 2, false},
                      {reinterpret_cast<uint8_t*>(r.pm), (size_t)kHc * 4, false},      {reinterpret_cast<uint8_t*>(r.f_post), (size_t)kHc * 4, false},
                      {reinterpret_cast<uint8_t*>(r.f_comb), (size_t)kHc * kHc * 4, false}, {r.yq, (size_t)kDim, true},
                      {r.ys, (size_t)kDim / 32, true}};
  constexpr size_t kRec = (size_t)kDim * 2 + (size_t)kHcDim * 2 + (size_t)kHc * 4 * (2 + kHc) + kDim + kDim / 32;
  uint8_t *const out = reinterpret_cast<uint8_t*>(r.q), *const in = reinterpret_cast<uint8_t*>(r.o);  // attention is done with them
  auto copy = [&](uint8_t* to, const uint8_t* from, size_t bytes) { CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, st)); };
  for (int k = 0; k < S; ++k) {
    const int last = v[k].row + v[k].M - 1;
    if (t.src(last) != rank) continue;
    uint8_t* at = out + (size_t)k * kRec;
    for (const Field& x : f) copy(at, x.buf + (size_t)(x.whole ? last : last - r0) * x.bytes, x.bytes), at += x.bytes;
  }
  const comm::A2aSeg rec{out, kRec, in, kRec, kRec};
  comm::alltoall_rows(ch, &rec, 1, q, st);
  p.rq = q, p.r0 = rank * q, p.n = std::max(0, std::min(q, S - p.r0));
  for (int j = 0; j < p.n; ++j) {
    const int k = p.r0 + j, last = v[k].row + v[k].M - 1;
    const uint8_t* from = in + (size_t)t.in_at(k, last) * kRec;
    for (const Field& x : f) copy(x.buf + (size_t)(x.whole ? k : j) * x.bytes, from, x.bytes), from += x.bytes;
  }
  ffn_p(kLayers - 1, S);
  std::vector<GroupRows> tail(v);
  for (int k = 0; k < S; ++k) tail[k].row = k, tail[k].a = tail[k].lo = v[k].a + v[k].M - 1, tail[k].M = 1;
  return tail;
}

// Every prompt's last row through the head, then one sampling step.
uint64_t Model::Impl::group_head(const GroupPrompt* g, const std::vector<GroupRows>& v) {
  NVTX_RANGE("group head");
  Prefill& p = *pf;
  const int S = (int)v.size();
  static_assert(Model::kGroupMax <= Prefill::kScoreRows && Model::kGroupMax <= kDecodeRows && Model::kGroupMax <= ops::kMaxSess);
  auto last = [&](int k) { return v[k].row + v[k].M - 1; };
  bf16* const mine = p.sc_gath + (size_t)rank * S * kDim;
  for (int k = 0; k < S; ++k)
    if (last(k) / p.rq == rank)
      CUDA_CHECK(cudaMemcpyAsync(mine + (size_t)k * kDim, p.rs->yraw + (size_t)(last(k) - p.r0) * kDim, (size_t)kDim * 2, cudaMemcpyDeviceToDevice, st));
  const comm::AgSeg ag{mine, p.sc_gath, (size_t)S * kDim * 2};
  comm::allgather_multi(ch, &ag, 1, st);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {  // the rest repeat the last one's
    const int k = std::min(r, S - 1), pos = v[k].a + v[k].M - 1;
    in.tokens[r] = r < S ? hist_of(v[k].unit).at(pos) : 0;
    in.pos[r] = pos, in.slot[r] = v[k].unit, in.sess[r] = k;
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(g[std::min(k, S - 1)].sp);
  in.rows = in.nsess = S;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  step_rope(in, [&](int) { return sf; });
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  // the head over the last rows, several a pass (tests/head_rows_test.cu)
  for (int k = 0; k < S; ++k) prompt_end_last(k, p.sc_gath + ((size_t)(last(k) / p.rq) * S + k) * kDim);
  for (int k = 0; k < S; k += dsk::kLowRows) {
    const int m = std::min(dsk::kLowRows, S - k);
    if (head_coded) dsk::gemv_bf16x_norm(pe_last + (size_t)k * kDim, norm_w, kNormEps, m, head, kVocabPart, kDim, logits + (size_t)k * kVocabPart, nullptr, chead, st);
    else dsk::gemv_bf16_norm(pe_last + (size_t)k * kDim, norm_w, kNormEps, m, head, kVocabPart, kDim, logits + (size_t)k * kVocabPart, nullptr, chead, st);
  }
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::prefill_group(const GroupPrompt* g, int S, int cap) {
  NVTX_RANGE("group of %d", S);
  if (!bound) die("model: prefill before bind");
  if (S < 1 || S > Model::kGroupMax) die("model: a group of %d prompts (at most %d)", S, Model::kGroupMax);
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  prefill_use(0);
  Prefill& p = *pf;
  dsk::prefill_tune_poll();
  std::vector<GroupRows> enc(S), dec(S);
  int M = 0, Md = 0;
  for (int k = 0; k < S; ++k) {
    const GroupPrompt& x = g[k];
    if (x.slot < 0 || x.slot >= nslots) die("model: slot %d of %d", x.slot, nslots);
    const int u = unit_of[x.slot], end = x.a + x.M;
    if (x.a < 0 || x.M < 1 || end > slot_ctx_[x.slot] || (x.ced != 0) != (x.M >= kReplay)) die("model: bad prompt [%d, +%d) of a group in slot %d", x.a, x.M, x.slot);
    for (int j = 0; j < k; ++j)
      if (enc[j].unit == u) die("model: two prompts of a group in slot %d", x.slot);
    if (slot_fac[x.slot] != slot_fac[g[0].slot] || x.sp.ablit != g[0].sp.ablit) die("model: a group of two rotations or two abliterations");
    if (!(u == cur_unit ? img_span : imgs[u].span).empty()) die("model: a prompt with images in a group (slot %d)", x.slot);
    if (hist_of(u).end() < end || x.a < hist_of(u).base) die("model: prefill [%d, %d), tokens held [%d, %d)", x.a, end, hist_of(u).base, hist_of(u).end());
    enc[k].unit = u, enc[k].a = x.a, enc[k].M = x.M, enc[k].row = M;
    dec[k] = enc[k], dec[k].row = Md;
    if (x.ced) dec[k].M = kReplay, dec[k].a = dec[k].lo = end - kReplay;
    M += x.M, Md += dec[k].M;
  }
  if (M > cap) die("model: a group of %d rows (at most %d)", M, cap);
  for (int k = 0; k < S; ++k) ensure_mapped(g[k].slot, g[k].a + g[k].M - 1);  // before any work is queued
  sf = slot_fac[g[0].slot];
  pf_ablit = ab.on ? g[0].sp.ablit : 0.f;
  if (pf_ablit != 0.f) ablit::reserve(ab, std::max(M, Md));
  drain();  // the buffers are free
  const int set = 1 - p.rs->e_last;
  group_engram(enc, M, set);
  p.rs->e_last = set;
  const int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  p.jn_n = 0, p.a_cur = 0;
  group_rows(enc, M);
  {
    std::vector<int32_t> tok;
    tok.reserve(M);
    for (const GroupRows& x : enc) {
      const TokWin& h = hist_of(x.unit);
      tok.insert(tok.end(), h.data() + (x.a - h.base), h.data() + (x.a - h.base) + x.M);
    }
    embed_p(tok);
  }
  const bool whole = routes_dumped();  // the route dump takes every row of the last layer too
  for (int L = 0; L < kLayers; ++L) {
    if (L == kEncoderLayers) {
      CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
      group_project(enc);
      if (Md < M) group_replay(enc, dec, Md);
      else group_rows(dec, Md);  // the rows stay
    }
    NVTX_RANGE("group L%02d", L);
    const bool eng = engram_layer(L) && store;
    if (eng) {
      const Lookups of{p.rs, set};
      engram_fetch(L, &of, 1, st);
      engram_apply_p(L, set);
    }
    if ((L == 0 || eng) && p.n > 0)
      boundary_p(p.n, nullptr, p.rs->x, nullptr, nullptr, p.rs->pm, nullptr, L, 0, p.rs->a_pre, p.rs->a_post, p.rs->a_comb);
    if (spec) spec_group_hidden(L);
    group_attention(L, L < kEncoderLayers ? enc : dec, L < kEncoderLayers ? M : Md);
    if (L + 1 < kLayers || whole) ffn_p(L, L < kEncoderLayers ? M : Md);
  }
  const int rq = p.rq, r0 = p.r0, own = p.n;
  const std::vector<GroupRows> tail = whole ? dec : group_tail(dec);  // only the prompts' last rows go through the last experts
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  const uint64_t n = group_head(g, tail);
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  p.rq = rq, p.r0 = r0, p.n = own;  // the drafter reads the rows where the layers left them
  if (spec) spec_group_accept(dec);
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  p.split_ok = true;
  for (const GroupRows& x : enc) hist_of(x.unit).prefilled(x.a + x.M);
  return n;
}

uint64_t Model::prefill_group(const GroupPrompt* g, int n) {
  d_->prefill_alloc();
  if (prefill_paused(0)) die("model: a group beside a paused chunk on its row set");
  return d_->prefill_group(g, n, group_rows_cap());
}

uint64_t Model::prompt_end_digest(int k) {
  d_->drain();
  std::vector<uint64_t> row(kDim / 4);
  CUDA_CHECK(cudaMemcpy(row.data(), d_->pe_last + (size_t)k * kDim, row.size() * 8, cudaMemcpyDeviceToHost));
  uint64_t h = 1469598103934665603ull;
  for (const uint64_t v : row) h = (h ^ v) * 1099511628211ull, h ^= h >> 29;
  return h;
}

std::array<uint64_t, 4> Model::state_digest(int n) {
  Impl& m = *d_;
  m.drain();
  std::array<uint64_t, 4> h;
  h.fill(1469598103934665603ull);
  std::vector<uint64_t> buf;
  auto add = [&](int part, const void* dev, size_t bytes) {
    buf.resize((bytes + 7) / 8);
    if (bytes) buf.back() = 0;
    CUDA_CHECK(cudaMemcpy(buf.data(), dev, bytes, cudaMemcpyDeviceToHost));
    for (const uint64_t v : buf) h[part] = (h[part] ^ v) * 1099511628211ull, h[part] ^= h[part] >> 29;
  };
  auto ring = [&](int part, const uint8_t* kv, const uint8_t* sc, int rows) {
    for (int q = std::max(0, n - rows); q < n; ++q) {
      const size_t s = q & (attn::kRing - 1);
      add(part, kv + s * kHead, kHead), add(part, sc + s * (kHead / 32), kHead / 32);
    }
  };
  for (int L = 0; L < kLayers; ++L) ring(0, m.ring_kv[L], m.ring_sc[L], L < kEncoderLayers ? attn::kRing : kReplay);
  for (int k = 0; k < kKvSlots; ++k) {
    const int ratio = k < 3 ? 2 : 1, e = n / ratio;
    for (int a = 0; a < 4; ++a)
      for (int j = 0; j < e;) {
        const int c = std::min(e - j, attn::kChunkEntries - (j & (attn::kChunkEntries - 1)));
        add(1, m.ent_addr(k, a, j), (size_t)c * kKvEntryBytes[a]);
        j += c;
      }
    if (ratio == 2)
      for (int q = std::max(0, n - 16); q < n; ++q)
        add(2, m.kvs[k].carry_kv + (size_t)(q & 15) * kHead, kHead * 4), add(2, m.kvs[k].carry_sc + (size_t)(q & 15) * kHead, kHead * 4);
  }
  if (m.spec)
    for (int b = 0; b < dspark::kBlocks; ++b) {
      const attn::Window w = m.spec->draft->window(b);
      ring(3, w.kv, w.sc, kReplay);
    }
  return h;
}

}  // namespace model
