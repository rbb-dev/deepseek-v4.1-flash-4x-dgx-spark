// A prompt's rows in a group pass against a pass of its own, bit for bit, on one GB10 (stop the engine first).
// Random weights and inputs, every kernel at the engine's shapes; the controls must differ.
//   group_rows_test [--seeds N] [--case NAME] [--time]
// --time: times both.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "common/check.h"
#include "fill.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "model/config.h"
#include "model/ops.h"
#include "model/prefill.h"
#include "testutil.h"

namespace {

namespace fill = attn_test::fill;
using attn_test::Dev;
using bf16 = __nv_bfloat16;
using namespace model;
using model::detail::q_rows;

int fails = 0;
void say(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++fails;
}

bf16* B(uint16_t* p) { return reinterpret_cast<bf16*>(p); }

// e4m3 codes of 2^-3 to 1.875, both signs
__global__ void k_e4m3(uint8_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = fill::hash32(i, seed);
    p[i] = (uint8_t)((h & 0x87u) | ((4u + ((h >> 8) & 3u)) << 3));
  }
}
void e4m3(Dev<uint8_t>& d) { k_e4m3<<<1024, 256>>>(d.p, d.n, fill::g_seed++); }
// the experts' scales
__global__ void k_scales(uint8_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = fill::hash32(i, seed), g = fill::hash32(i / 32, seed + 1);
    p[i] = (uint8_t)(g % 50 == 0 && (g >> 8) % 32 == i % 32 ? 117 : 120 + (h & 1));
  }
}
void scales(Dev<uint8_t>& d) { k_scales<<<1024, 256>>>(d.p, d.n, fill::g_seed), fill::g_seed += 2; }

struct Prompt {
  int a, M;  // its first position, its rows
};
struct Case {
  std::string name;
  std::vector<Prompt> p;
  int rows() const {
    int t = 0;
    for (const Prompt& x : p) t += x.M;
    return t;
  }
};

constexpr int kE = kExperts;
constexpr int kKeyStride = 12544, kKeysOf = 16384;  // index keys a row's scan writes, entries a prompt's cache has
constexpr int kMaxPrompts = 16;

// One layer's weights, one rank's part (wo_b: every rank's slice)
struct Weights {
  Dev<uint8_t> wqa{(size_t)kQLora * kDim}, sqa{(size_t)kQLora * kDim / 1024}, wkv{(size_t)kHead * kDim}, skv{(size_t)kHead * kDim / 1024};
  Dev<uint8_t> wqb{(size_t)kQ * kQLora}, sqb{(size_t)kQ * kQLora / 1024}, ixb{(size_t)kIdxQ * kQLora}, sxb{(size_t)kIdxQ * kQLora / 1024};
  Dev<uint8_t> woa{(size_t)kOPart * kWoaK}, soa{(size_t)kOPart * kWoaK / 1024};
  Dev<uint8_t> wob{(size_t)kRanks * kDim * kOPart}, sob{(size_t)kRanks * kDim * kOPart / 1024};
  Dev<uint8_t> ewkv{(size_t)kRanks * kEngramN * kEngramK}, eskv{(size_t)kRanks * kEngramN * kEngramK / 1024};
  Dev<uint16_t> ckv{(size_t)kHead * kDim}, gate{(size_t)kE * kDim}, wproj{(size_t)kIdxHeads * kDim}, qn{(size_t)kQLora}, nw{(size_t)kDim}, kn{(size_t)kHead};
  Dev<float> bias{(size_t)kE}, sink{(size_t)kHeads}, fn{(size_t)kMix * kHcDim}, hsc{3}, hba{(size_t)kMix}, ew{(size_t)kHcDim};
  Dev<uint32_t> parts{dsk::hc_fn_parts_bytes() / 4};
  Dev<uint8_t> w1{(size_t)kE * kInterPart * kDim / 2}, w3{(size_t)kE * kInterPart * kDim / 2}, w2{(size_t)kE * kInterPart * kDim / 2};
  Dev<uint8_t> s1{(size_t)kE * kInterPart * kDim / 32}, s3{(size_t)kE * kInterPart * kDim / 32}, s2{(size_t)kE * kInterPart * kDim / 32};
  Dev<uint8_t> h1{(size_t)kInterPart * kDim}, h3{(size_t)kInterPart * kDim}, h2{(size_t)kInterPart * kDim};
  Dev<uint8_t> t1{(size_t)kInterPart * kDim / 1024}, t3{(size_t)kInterPart * kDim / 1024}, t2{(size_t)kInterPart * kDim / 1024};
  Dev<uint32_t> code;
  dsk::MoeWeights moe{};

  void make() {
    for (Dev<uint8_t>* d : {&wqa, &wkv, &wqb, &ixb, &woa, &wob, &ewkv, &h1, &h3, &h2}) e4m3(*d);
    for (Dev<uint8_t>* d : {&sqa, &skv, &sqb, &sxb, &soa, &sob, &eskv, &t1, &t3, &t2}) fill::u8(*d, 3, 119);
    fill::bf16(ckv, 0.05f), fill::bf16(gate, 0.05f), fill::bf16(wproj, 0.05f);
    fill::bf16_range(qn, 0.5f, 1.5f), fill::bf16_range(nw, 0.5f, 1.5f), fill::bf16_range(kn, 0.5f, 1.5f);
    fill::f32(bias, 1.f), fill::f32(sink, 6.f), fill::f32(fn, 0.02f), fill::f32_range(hsc, 0.2f, 0.4f), fill::f32(hba, 1.f), fill::f32(ew, 0.02f);
    fill::u8(w1, 0xFF, 0), fill::u8(w3, 0xFF, 0), fill::u8(w2, 0xFF, 0);
    scales(s1), scales(s3), scales(s2);
    CUDA_CHECK(cudaGetLastError());
    dsk::hc_fn_parts(fn.p, parts.p, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t n13 = dsk::scale_code_words(kE, kInterPart, kDim / 32), n2 = dsk::scale_code_words(kE, kDim, kInterPart / 32);
    if (!code.p) code = Dev<uint32_t>(2 * n13 + n2);
    int b1 = 0, b3 = 0, b2 = 0;
    const double f1 = dsk::scale_code(s1.p, kE, kInterPart, kDim / 32, code.p, &b1, 0), f3 = dsk::scale_code(s3.p, kE, kInterPart, kDim / 32, code.p + n13, &b3, 0),
                 f2 = dsk::scale_code(s2.p, kE, kDim, kInterPart / 32, code.p + 2 * n13, &b2, 0);
    moe = dsk::MoeWeights{w1.p, s1.p, w3.p, s3.p, w2.p, s2.p, h1.p, t1.p, h3.p, t3.p, h2.p, t2.p};
    moe.c1 = {code.p, (uint32_t)b1 * 0x01010101u}, moe.c3 = {code.p + n13, (uint32_t)b3 * 0x01010101u}, moe.c2 = {code.p + 2 * n13, (uint32_t)b2 * 0x01010101u};
    std::printf("weights: %d experts, scale groups in the code %.1f, %.1f, %.1f %%\n", kE, 100 * f1, 100 * f3, 100 * f2);
  }
};

struct Out {
  const void* p;
  size_t row;  // bytes
};
struct Kernel {
  std::string name;
  std::vector<Out> outs;
  std::function<void(int, int)> run;  // rows [r0, r0 + n) of the T
};

// The T rows of a case: inputs of every kernel, outputs of every kernel
struct Pass {
  const Weights& w;
  Case c;
  int T;
  std::vector<int> at;  // a prompt's first row
  Dev<int> pos, idx, zero, iota, ridx, topk, topk2, pool, tk;
  Dev<uint16_t> x, res, sub0, qa, o, iq, topkey, topkey2, poolkey, keys, bkeys, kvx;
  Dev<float> lg, wts, pre, post, comb, wpi;
  Dev<uint8_t> xq, xs, qqi, qsi, oqi, osi, cells, kk, ksc, ckv, csc, lin, lsc;
  Dev<uint32_t> off;
  // outputs
  Dev<uint16_t> ya, yk, qr, q, iqo, part, sum, y, xo, sub, ex, ekv;
  Dev<uint8_t> att, ats, o8, o8s;  // the attention's output and what wo_a reads
  Dev<uint8_t> qq, qs, oq, os, yq, ys, exq, exs, iqf, wk, wks, ws;
  Dev<uint32_t> iqsc;
  Dev<float> ck, wp, gl, rw, ym, po, qo, co, iqw;

  Pass(const Weights& weights, const Case& k) : w(weights), c(k), T(k.rows()) {
    const size_t t = T;
    std::vector<int> ph(t), io(t), tkh(t * kIdxTopk, -1);
    int r = 0;
    uint32_t rs = 77;
    auto rnd = [&] { return rs = rs * 1664525u + 1013904223u, rs >> 8; };
    for (size_t s = 0; s < c.p.size(); ++s) {
      at.push_back(r);
      for (int i = 0; i < c.p[s].M; ++i, ++r) {
        ph[r] = c.p[s].a + i, io[r] = r;
        const int lim = (ph[r] + 1) / 2;
        for (int j = 0; j < std::min(lim, kIdxTopk); ++j) tkh[(size_t)r * kIdxTopk + j] = (int)(s * kKeysOf + rnd() % (uint32_t)lim);
      }
    }
    pos = Dev<int>(ph.data(), t), iota = Dev<int>(io.data(), t), tk = Dev<int>(tkh.data(), tkh.size()), zero = Dev<int>(t);
    x = Dev<uint16_t>(t * kDim), res = Dev<uint16_t>(t * kHcDim), sub0 = Dev<uint16_t>(t * kDim), qa = Dev<uint16_t>(t * kQLora), o = Dev<uint16_t>(t * kQ);
    iq = Dev<uint16_t>(t * kIdxQ), kvx = Dev<uint16_t>(t * kHead), lg = Dev<float>(t * kE), wpi = Dev<float>(t * kIdxHeads);
    pre = Dev<float>(t * kHc), post = Dev<float>(t * kHc), comb = Dev<float>(t * kHc * kHc);
    fill::bf16(x, 2.f), fill::bf16(res, 2.f), fill::bf16(sub0, 0.7f), fill::bf16(qa, 2.f), fill::bf16(o, 2.f), fill::bf16(iq, 2.f), fill::bf16(kvx, 2.f);
    fill::f32(lg, 4.f), fill::f32_range(wpi, 0.f, 0.1f), fill::f32_range(pre, 0.1f, 0.5f), fill::f32_range(post, 0.1f, 0.5f), fill::f32_range(comb, 0.f, 0.5f);
    xq = Dev<uint8_t>(t * kDim), xs = Dev<uint8_t>(t * kDim / 32), qqi = Dev<uint8_t>(t * kQLora), qsi = Dev<uint8_t>(t * kQLora / 32);
    oqi = Dev<uint8_t>(t * kOPart), osi = Dev<uint8_t>(t * kOPart / 32);
    dsk::act_quant(B(x.p), T, kDim, xq.p, xs.p, 0);
    e4m3(qqi), fill::u8(qsi, 3, 122), e4m3(oqi), fill::u8(osi, 3, 122);
    idx = Dev<int>(t * kTopK), wts = Dev<float>(t * kTopK);
    dsk::router_topk(lg.p, w.bias.p, T, kE, idx.p, wts.p, kRouteScale, 0);
    {  // Engram's cells
      std::vector<uint8_t> h(4096 * kEngramRow);
      for (size_t i = 0; i < h.size(); ++i) h[i] = i % kEngramRow < 256 ? (uint8_t)((rnd() & 0x87u) | ((4u + (rnd() & 3u)) << 3)) : (uint8_t)(119 + (rnd() & 3));
      std::vector<uint32_t> f(t * kEngramCols);
      for (auto& v : f) v = rnd() % 4096 * kEngramRow;
      cells = Dev<uint8_t>(h.data(), h.size()), off = Dev<uint32_t>(f.data(), f.size());
    }
    kk = Dev<uint8_t>((size_t)kMaxPrompts * kKeysOf * 64), ksc = Dev<uint8_t>((size_t)kMaxPrompts * kKeysOf * 4);
    ckv = Dev<uint8_t>((size_t)kMaxPrompts * kKeysOf * 256), csc = Dev<uint8_t>((size_t)kMaxPrompts * kKeysOf * 32);
    fill::u8(kk, 0xFF, 0), fill::u8(ksc, 7, 120), fill::u8(ckv, 0xFF, 0), fill::u8(csc, 0x1F, 0x10);
    lin = Dev<uint8_t>((t + 127 * c.p.size()) * kHead), lsc = Dev<uint8_t>((t + 127 * c.p.size()) * kHead / 32);
    e4m3(lin), fill::u8(lsc, 3, 125);
    CUDA_CHECK(cudaGetLastError());

    ya = Dev<uint16_t>(t * kQLora), yk = Dev<uint16_t>(t * kHead), qr = Dev<uint16_t>(t * kQLora), q = Dev<uint16_t>(t * kQ), iqo = Dev<uint16_t>(t * kIdxQ);
    part = Dev<uint16_t>(kRanks * t * kDim), sum = Dev<uint16_t>(t * kDim), y = Dev<uint16_t>(t * kHcDim), xo = Dev<uint16_t>(t * kDim), sub = Dev<uint16_t>(t * kDim);
    ex = Dev<uint16_t>(t * kHcDim), ekv = Dev<uint16_t>(kRanks * t * kEngramN), att = Dev<uint8_t>(t * kQ), ats = Dev<uint8_t>(t * (kQ / 32)), o8 = Dev<uint8_t>(t * kQ), o8s = Dev<uint8_t>(t * (kQ / 32));
    e4m3(o8), fill::u8(o8s, 3, 122);
    qq = Dev<uint8_t>(t * kQLora), qs = Dev<uint8_t>(t * kQLora / 32), oq = Dev<uint8_t>(t * kOPart), os = Dev<uint8_t>(t * kOPart / 32);
    yq = Dev<uint8_t>(t * kDim), ys = Dev<uint8_t>(t * kDim / 32), exq = Dev<uint8_t>(t * kEngramK), exs = Dev<uint8_t>(t * kEngramK / 32);
    iqf = Dev<uint8_t>(t * kIdxHeads * 64), iqsc = Dev<uint32_t>(t * kIdxHeads), iqw = Dev<float>(t * kIdxHeads);
    wk = Dev<uint8_t>(t * kHead), wks = Dev<uint8_t>(t * kHead / 32), ws = Dev<uint8_t>(dsk::moe_prefill_workspace_bytes(T, kE));
    ck = Dev<float>(t * kHead), wp = Dev<float>(t * kIdxHeads), gl = Dev<float>(t * kE), rw = Dev<float>(t * kTopK), ym = Dev<float>(t * kDim);
    po = Dev<float>(t * kHc), qo = Dev<float>(t * kHc), co = Dev<float>(t * kHc * kHc), ridx = Dev<int>(t * kTopK);
    topk = Dev<int>(t * kIdxTopk), topkey = Dev<uint16_t>(t * kIdxTopk), topk2 = Dev<int>(t * kIdxTopk), topkey2 = Dev<uint16_t>(t * kIdxTopk);
    pool = Dev<int>(t * kPoolBlocks), poolkey = Dev<uint16_t>(t * kPoolBlocks);
    keys = Dev<uint16_t>(std::max<size_t>((size_t)detail::kIdxBatch * kKeyStride, t * kPoolBlocks * 8)), bkeys = Dev<uint16_t>((size_t)detail::kIdxBatch * kKeyStride / 8);
    queries(0, T);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  // rows [r0, r0 + n) prompt by prompt: f(prompt, first row, rows)
  template <class F>
  void pieces(int r0, int n, F&& f) const {
    for (size_t s = 0; s < c.p.size(); ++s) {
      const int lo = std::max(r0, at[s]), hi = std::min(r0 + n, at[s] + c.p[s].M);
      if (lo < hi) f((int)s, lo, hi - lo);
    }
  }
  attn::IndexQ iq_of(int r) const { return {iqf.p + (size_t)r * kIdxHeads * 64, iqsc.p + (size_t)r * kIdxHeads, iqw.p + (size_t)r * kIdxHeads}; }
  attn::IndexKeys keys_of(int s) const {
    return attn_test::listed(attn::IndexKeys{kk.p + (size_t)s * kKeysOf * 64, ksc.p + (size_t)s * kKeysOf * 4, kKeysOf}, kKeysOf);
  }
  void queries(int r0, int n) {
    attn::index_q_prep(iq.p + (size_t)r0 * kIdxQ, wpi.p + (size_t)r0 * kIdxHeads, pos.p + r0, attn::rope_yarn_calc(16), iq_of(r0), nullptr, n, 0);
  }
  void scan(int r0, int n, int ratio, bool blocks, int* out, uint16_t* key) {
    pieces(r0, n, [&](int s, int r, int m) {
      const int max_n = ((c.p[s].a + c.p[s].M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign;
      dsk::index_topk_p(iq_of(r), pos.p + r, m, ratio, keys_of(s), max_n, detail::kIdxBatch, keys.p, kKeyStride, kIdxTopk, out + (size_t)r * kIdxTopk,
                        key + (size_t)r * kIdxTopk, blocks ? bkeys.p : nullptr, kPoolBlocks, pool.p + (size_t)r * kPoolBlocks, poolkey.p + (size_t)r * kPoolBlocks, 0);
    });
  }
  // a prompt's window as the pass lays it out
  attn::Window window(int s) const {
    const size_t row = (size_t)at[s] + 127 * (size_t)s;
    return {lin.p + row * kHead, lsc.p + row * (kHead / 32), -1, std::max(0, c.p[s].a - 127)};
  }
  void attend(int s, int r, int m, const attn::Window& win, uint8_t* to, uint8_t* tos) {
    dsk::sparse_attn_p(o.p + (size_t)r * kQ, pos.p + r, m, attn::rope_yarn_calc(16), win, attn_test::listed(attn::Compressed{ckv.p, csc.p, kMaxPrompts * kKeysOf}, kMaxPrompts * kKeysOf),
                       tk.p + (size_t)r * kIdxTopk, kIdxTopk, w.sink.p, to + (size_t)r * kQ, tos + (size_t)r * (kQ / 32), 0);
  }
  void boundary(int kind, int r0, int n) {
    dsk::HcBoundary b;
    const size_t r = r0;
    b.res = res.p + r * kHcDim, b.pre = pre.p + r * kHc, b.x_out = xo.p + r * kDim;
    if (kind != 1) b.sub = sub0.p + r * kDim, b.post = post.p + r * kHc, b.comb = comb.p + r * kHc * kHc;
    if (kind == 0) b.y = y.p + r * kHcDim;
    if (kind != 2) {
      b.fn_parts = w.parts.p, b.scale = w.hsc.p, b.base = w.hba.p, b.norm_w = w.nw.p;
      b.xq = yq.p + r * kDim, b.xs = ys.p + r * (kDim / 32), b.pre_out = po.p + r * kHc, b.post_out = qo.p + r * kHc, b.comb_out = co.p + r * kHc * kHc;
    }
    dsk::hc_boundary_p(b, n, 0);
  }
  // as Model::Impl::ffn_p runs them
  void experts(int r0, int n) {
    if (!dsk::moe_prefill_fuses(n)) die("group_rows_test: %d rows: the combine is not in the down kernel", n);
    constexpr int fused[4] = {2176, 1664, 896, 384};
    const size_t r = r0;
    dsk::MoePCfg mc;
    mc.phases = 1 | 2 | 4;
    auto go = [&] { dsk::moe_prefill(xq.p + r * kDim, xs.p + r * (kDim / 32), n, idx.p + r * kTopK, wts.p + r * kTopK, kE, w.moe, ws.p, ym.p + r * kDim, 0, mc); };
    go();
    for (int g = 0, col = 0; g < 4; col += mc.cols, ++g) mc.phases = 8 | 16, mc.col0 = col, mc.cols = n < 1200 ? kDim / 4 : fused[g], go();
    ops::f32_to_bf16(ym.p + r * kDim, B(sub.p) + r * kDim, n * kDim, 0);
  }

  std::vector<Kernel> kernels() {
    const size_t t = T;
    auto fp8 = [&](const Dev<uint8_t>& xq_, const Dev<uint8_t>& xs_, int K, const Dev<uint8_t>& W, const Dev<uint8_t>& S, int N, Dev<uint16_t>& to, int r0, int n) {
      const dsk::Fp8Seg s{W.p, S.p, B(to.p) + (size_t)r0 * N, N};
      dsk::gemm_fp8_p(xq_.p + (size_t)r0 * K, xs_.p + (size_t)r0 * (K / 32), n, &s, 1, K, 0);
    };
    auto w16 = [&](const Dev<uint16_t>& W, int N, Dev<float>& to, int r0, int n) {
      dsk::gemm_bf16_p(B(x.p) + (size_t)r0 * kDim, n, reinterpret_cast<const uint8_t*>(W.p), N, kDim, to.p + (size_t)r0 * N, 0);
    };
    std::vector<Kernel> k;
    k.push_back({"wq_a + wkv", {{ya.p, kQLora * 2}, {yk.p, kHead * 2}}, [=, this](int r0, int n) {
      const dsk::Fp8Seg s[2] = {{w.wqa.p, w.sqa.p, B(ya.p) + (size_t)r0 * kQLora, kQLora}, {w.wkv.p, w.skv.p, B(yk.p) + (size_t)r0 * kHead, kHead}};
      dsk::gemm_fp8_p(xq.p + (size_t)r0 * kDim, xs.p + (size_t)r0 * (kDim / 32), n, s, 2, kDim, 0);
    }});
    k.push_back({"compressor's projection", {{ck.p, kHead * 4}}, [=, this](int r0, int n) {
      w16(w.ckv, kHead, ck, r0, n), ops::round_bf16(ck.p + (size_t)r0 * kHead, (size_t)n * kHead, 0);
    }});
    k.push_back({"window keys", {{wk.p, kHead}, {wks.p, kHead / 32}}, [=, this](int r0, int n) {
      pieces(r0, n, [&](int s, int r, int m) {
        const attn::Window win{wk.p + (size_t)at[s] * kHead, wks.p + (size_t)at[s] * (kHead / 32), -1, c.p[s].a};
        attn::kv_write(kvx.p + (size_t)r * kHead, w.kn.p, pos.p + r, attn::rope_yarn_calc(16), win, nullptr, m, 0);
      });
    }});
    k.push_back({"q_norm + act_quant", {{qr.p, kQLora * 2}, {qq.p, kQLora}, {qs.p, kQLora / 32}}, [=, this](int r0, int n) {
      const size_t r = r0;
      attn::q_norm(qa.p + r * kQLora, w.qn.p, qr.p + r * kQLora, n, 0);
      dsk::act_quant(B(qr.p) + r * kQLora, n, kQLora, qq.p + r * kQLora, qs.p + r * (kQLora / 32), 0);
    }});
    k.push_back({"wq_b", {{q.p, kQ * 2}}, [=, this](int r0, int n) { fp8(qqi, qsi, kQLora, w.wqb, w.sqb, kQ, q, r0, n); }});
    k.push_back({"indexer's wq_b", {{iqo.p, kIdxQ * 2}}, [=, this](int r0, int n) { fp8(qqi, qsi, kQLora, w.ixb, w.sxb, kIdxQ, iqo, r0, n); }});
    k.push_back({"indexer's head weights", {{wp.p, kIdxHeads * 4}}, [=, this](int r0, int n) {
      w16(w.wproj, kIdxHeads, wp, r0, n), ops::round_bf16(wp.p + (size_t)r0 * kIdxHeads, (size_t)n * kIdxHeads, 0);
    }});
    k.push_back({"index queries", {{iqf.p, kIdxHeads * 64}, {iqsc.p, kIdxHeads * 4}, {iqw.p, kIdxHeads * 4}}, [=, this](int r0, int n) { queries(r0, n); }});
    k.push_back({"index scan, ratio 2", {{topk.p, kIdxTopk * 4}}, [=, this](int r0, int n) { scan(r0, n, 2, false, topk.p, topkey.p); }});
    k.push_back({"index scan with the pool", {{topk.p, kIdxTopk * 4}, {pool.p, kPoolBlocks * 4}}, [=, this](int r0, int n) { scan(r0, n, 1, true, topk.p, topkey.p); }});
    k.push_back({"index scan of the pool", {{topk2.p, kIdxTopk * 4}}, [=, this](int r0, int n) {  // reads the pool the kernel before left
      pieces(r0, n, [&](int s, int r, int m) {
        attn::IndexScan sc;
        sc.blocks = pool.p + (size_t)r * kPoolBlocks, sc.nblocks = kPoolBlocks;
        const attn::IndexSel top{kIdxTopk, topk2.p + (size_t)r * kIdxTopk, topkey2.p + (size_t)r * kIdxTopk, kIdxTopk};
        attn::index_fused(iq.p + (size_t)r * kIdxQ, wpi.p + (size_t)r * kIdxHeads, pos.p + r, attn::rope_yarn_calc(16), m, 1, keys_of(s), sc, kPoolBlocks * 8, keys.p,
                          kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, zero.p + r, false, 0);
      });
    }});
    k.push_back({"sparse attention", {{att.p, kQ}, {ats.p, kQ / 32}}, [=, this](int r0, int n) {
      pieces(r0, n, [&](int s, int r, int m) { attend(s, r, m, window(s), att.p, ats.p); });
    }});
    k.push_back({"wo_a + act_quant", {{oq.p, kOPart}, {os.p, kOPart / 32}}, [=, this](int r0, int n) {
      const size_t r = r0;
      dsk::gemm_woa8_p(o8.p + r * kQ, o8s.p + r * (kQ / 32), n, w.woa.p, w.soa.p, kOPart, kWoaK, kOGroupRows, oq.p + r * kOPart, os.p + r * (kOPart / 32), 0);
    }});
    k.push_back({"wo_b, four slices and their sum", {{part.p, kDim * 2}, {part.p + t * kDim, kDim * 2}, {part.p + 2 * t * kDim, kDim * 2}, {part.p + 3 * t * kDim, kDim * 2}, {sum.p, kDim * 2}},
                 [=, this](int r0, int n) {
      const size_t r = r0;
      for (int j = 0; j < kRanks; ++j) {
        const dsk::Fp8Seg s{w.wob.p + (size_t)j * kDim * kOPart, w.sob.p + (size_t)j * (kDim * kOPart / 1024), B(part.p) + (j * t + r) * kDim, kDim};
        dsk::gemm_fp8_p(oqi.p + r * kOPart, osi.p + r * (kOPart / 32), n, &s, 1, kOPart, 0);
      }
      dsk::sum4_bf16_p(B(part.p) + r * kDim, t * kDim, (size_t)n * kDim, B(sum.p) + r * kDim, 0);
    }});
    k.push_back({"boundary into the next sublayer", {{y.p, kHcDim * 2}, {xo.p, kDim * 2}, {yq.p, kDim}, {ys.p, kDim / 32}, {po.p, kHc * 4}, {qo.p, kHc * 4}, {co.p, kHc * kHc * 4}},
                 [=, this](int r0, int n) { boundary(0, r0, n); }});
    k.push_back({"boundary of a fresh stream", {{xo.p, kDim * 2}, {yq.p, kDim}, {ys.p, kDim / 32}, {po.p, kHc * 4}, {qo.p, kHc * 4}, {co.p, kHc * kHc * 4}},
                 [=, this](int r0, int n) { boundary(1, r0, n); }});
    k.push_back({"the last boundary", {{xo.p, kDim * 2}}, [=, this](int r0, int n) { boundary(2, r0, n); }});
    k.push_back({"router", {{gl.p, kE * 4}, {ridx.p, kTopK * 4}, {rw.p, kTopK * 4}}, [=, this](int r0, int n) {
      const size_t r = r0;
      w16(w.gate, kE, gl, r0, n);
      dsk::router_topk(gl.p + r * kE, w.bias.p, n, kE, ridx.p + r * kTopK, rw.p + r * kTopK, kRouteScale, 0);
    }});
    k.push_back({"experts, shared expert, sums", {{ym.p, kDim * 4}, {sub.p, kDim * 2}}, [=, this](int r0, int n) { experts(r0, n); }});
    k.push_back({"Engram", {{exq.p, kEngramK}, {exs.p, kEngramK / 32}, {ex.p, kHcDim * 2}}, [=, this](int r0, int n) {
      const size_t r = r0, wb = (size_t)kEngramN * kEngramK, ld = t * kEngramN;
      ops::engram_pack(cells.p, off.p + r * kEngramCols, n, exq.p + r * kEngramK, exs.p + r * (kEngramK / 32), 0);
      dsk::Fp8Seg s[kRanks];
      for (int j = 0; j < kRanks; ++j) s[j] = {w.ewkv.p + j * wb, w.eskv.p + j * (wb / 1024), B(ekv.p) + j * ld + r * kEngramN, kEngramN};
      dsk::gemm_fp8_p(exq.p + r * kEngramK, exs.p + r * (kEngramK / 32), n, s, kRanks, kEngramK, 0);
      CUDA_CHECK(cudaMemcpyAsync(ex.p + r * kHcDim, res.p + r * kHcDim, (size_t)n * kHcDim * 2, cudaMemcpyDeviceToDevice, 0));
      ops::engram_rows(B(ex.p) + r * kHcDim, B(ekv.p) + r * kEngramN, ld, w.ew.p, iota.p, n, 0);
    }});
    return k;
  }

  void ranks(int r0, int M, const std::function<void(int, int)>& run) const {
    const int Q = q_rows(M);
    for (int r = 0; r < kRanks; ++r)
      if (const int n = std::max(0, std::min(Q, M - r * Q))) run(r0 + r * Q, n);
  }
  void cut(int how, const std::function<void(int, int)>& run) const {
    if (how == 0)
      for (size_t s = 0; s < c.p.size(); ++s) run(at[s], c.p[s].M);
    if (how == 1)
      for (size_t s = 0; s < c.p.size(); ++s) ranks(at[s], c.p[s].M, run);
    if (how == 2) run(0, T);
    if (how == 3) ranks(0, T, run);
  }
};

std::vector<uint8_t> grab(const Kernel& k, int T) {
  std::vector<uint8_t> h;
  for (const Out& o : k.outs) {
    const size_t at = h.size(), n = o.row * T;
    h.resize(at + n);
    CUDA_CHECK(cudaMemcpy(h.data() + at, o.p, n, cudaMemcpyDeviceToHost));
  }
  return h;
}
size_t differing(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
  return d;
}
template <class F>
double ms_of(F&& f) {
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<float> v;
  for (int i = 0; i < 6; ++i) {
    float ms = 0;
    CUDA_CHECK(cudaEventRecord(e0, 0));
    f();
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (i) v.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void run_case(const Weights& w, const Case& c, bool timed) {
  Pass p(w, c);
  char what[256];
  static const char* const kHow[4] = {"alone", "alone by ranks", "pass", "pass by ranks"};
  double sum_pass = 0, sum_alone = 0;
  for (const Kernel& k : p.kernels()) {
    std::vector<uint8_t> ref;
    std::string res;
    bool ok = true;
    for (int how = 0; how < 4; ++how) {
      for (const Out& o : k.outs) CUDA_CHECK(cudaMemset(const_cast<void*>(o.p), 0xA5, o.row * p.T));
      p.cut(how, k.run);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint8_t> h = grab(k, p.T);
      if (how == 0) {
        ref = std::move(h);
        continue;
      }
      const size_t d = differing(ref, h);
      ok &= d == 0;
      std::snprintf(what, sizeof what, " %s %zu", kHow[how], d);
      res += what;
    }
    // the control: the rows one place further
    size_t off = 0, base = 0;
    for (const Out& o : k.outs) {
      for (size_t i = 0; i < o.row * (p.T - 1); ++i) off += ref[base + i] != ref[base + i + o.row];
      base += o.row * p.T;
    }
    ok &= off > 0;
    std::snprintf(what, sizeof what, "%s, %zu prompts, %d rows: %-32s bytes that differ:%s; CONTROL one row further %zu of %zu", c.name.c_str(), c.p.size(), p.T, k.name.c_str(),
                  res.c_str(), off, ref.size());
    say(ok, what);
    if (timed) {
      const double a = ms_of([&] { p.cut(2, k.run); }), b = ms_of([&] { p.cut(0, k.run); });
      sum_pass += a, sum_alone += b;
      std::printf("     TIME %-32s all rows %.3f ms, a call a prompt %.3f ms\n", k.name.c_str(), a, b);
    }
  }
  if (timed) std::printf("     TIME sum of the kernels: all rows %.2f ms, a call a prompt %.2f ms\n", sum_pass, sum_alone);
  {  // a prompt's window among the others' rows
    size_t d = 0;
    Dev<uint8_t> to((size_t)p.T * kQ), tos((size_t)p.T * (kQ / 32));
    Dev<uint8_t> l(p.lin.n), s(p.lsc.n);
    for (size_t i = 0; i < c.p.size(); ++i) {
      const int M = c.p[i].M, r = p.at[i], base = std::max(0, c.p[i].a - 127), rows = c.p[i].a - base + M;
      const attn::Window a = p.window((int)i);
      CUDA_CHECK(cudaMemset(l.p, 0x7F, l.n));
      CUDA_CHECK(cudaMemset(s.p, 0xFF, s.n));
      const size_t at = (size_t)(a.kv - p.lin.p) / kHead;
      CUDA_CHECK(cudaMemcpy(l.p + at * kHead, a.kv, (size_t)rows * kHead, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(s.p + at * (kHead / 32), a.sc, (size_t)rows * (kHead / 32), cudaMemcpyDeviceToDevice));
      p.attend((int)i, r, M, a, p.att.p, p.ats.p);
      p.attend((int)i, r, M, attn::Window{l.p + at * kHead, s.p + at * (kHead / 32), -1, base}, to.p, tos.p);
      CUDA_CHECK(cudaDeviceSynchronize());
      const size_t nq = (size_t)M * kQ, ns = nq / 32;
      std::vector<uint8_t> g(nq + ns), h(nq + ns);
      CUDA_CHECK(cudaMemcpy(g.data(), p.att.p + (size_t)r * kQ, nq, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(g.data() + nq, p.ats.p + (size_t)r * (kQ / 32), ns, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h.data(), to.p + (size_t)r * kQ, nq, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h.data() + nq, tos.p + (size_t)r * (kQ / 32), ns, cudaMemcpyDeviceToHost));
      for (size_t j = 0; j < g.size(); ++j) d += g[j] != h[j];
    }
    std::snprintf(what, sizeof what, "%s: a prompt's window among the others' rows against NaN codes around it: %zu values differ", c.name.c_str(), d);
    say(d == 0, what);
  }
}

// Control: the decode kernels add in another order.
void controls(const Weights& w) {
  Case c{"controls", {}};
  for (int i = 0; i < 16; ++i) c.p.push_back({0, 30});
  Pass p(w, c);
  char what[200];
  std::vector<Kernel> ks = p.kernels();
  auto check = [&](const char* name, const Kernel& k, size_t out, const void* got) {
    p.cut(2, k.run);
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t n = k.outs[out].row * p.T;
    std::vector<uint8_t> a(n), b(n);
    CUDA_CHECK(cudaMemcpy(a.data(), k.outs[out].p, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), got, n, cudaMemcpyDeviceToHost));
    const size_t d = differing(a, b);
    std::snprintf(what, sizeof what, "CONTROL %s by the decode kernel, 8 rows a call: %zu of %zu bytes differ (neither none nor most)", name, d, n);
    say(d > 0 && d < n / 2, what);
  };
  auto named = [&](const char* s) -> const Kernel& {
    for (const Kernel& k : ks)
      if (k.name.rfind(s, 0) == 0) return k;
    die("group_rows_test: no kernel %s", s);
  };
  dsk::GemvCfg g{1, 1, 8};
  g.tiled = true;
  Dev<uint16_t> ya((size_t)p.T * kQLora);
  Dev<float> ym((size_t)p.T * kDim);
  Dev<uint8_t> ws(dsk::moe_workspace_bytes());
  for (int r = 0; r < p.T; r += 8) {
    dsk::gemv_fp8(p.xq.p + (size_t)r * kDim, p.xs.p + (size_t)r * (kDim / 32), 8, w.wqa.p, w.sqa.p, kQLora, kDim, B(ya.p) + (size_t)r * kQLora, g, 0);
    dsk::moe(p.xq.p + (size_t)r * kDim, p.xs.p + (size_t)r * (kDim / 32), 8, p.idx.p + (size_t)r * kTopK, p.wts.p + (size_t)r * kTopK, w.moe, ws.p, ym.p + (size_t)r * kDim, dsk::MoeCfg{}, 0);
  }
  check("wq_a", named("wq_a"), 0, ya.p);
  check("the experts", named("experts"), 0, ym.p);
}

}  // namespace

int main(int argc, char** argv) {
  int seeds = 3;
  bool timed = false;
  std::string only;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "--time") timed = true;
    else if (s == "--seeds" && i + 1 < argc) seeds = std::max(1, std::atoi(argv[++i]));
    else if (s == "--case" && i + 1 < argc) only = argv[++i];
    else {
      std::fprintf(stderr, "usage: group_rows_test [--seeds N] [--case NAME] [--time]\n");
      return 2;
    }
  }
  setenv("DSGB10_PF_TUNE", "hc,small,down,sf", 0);  // as served
  setenv("DSGB10_PF_DOWN_CS", "1", 0);
  dsk::prefill_tune_env(0);
  dsk::index_deepselect(1);
  auto many = [](int n, int a, int M) { return std::vector<Prompt>((size_t)n, Prompt{a, M}); };
  const std::vector<Case> cases = {
      {"two", {{0, 9}, {0, 12}}},
      {"16x30", many(16, 0, 30)},
      {"mixed", {{0, 9}, {0, 27}, {0, 28}, {0, 31}, {0, 32}, {0, 33}, {0, 38}, {0, 64}, {0, 100}, {0, 127}}},
      {"tails", {{3000, 9}, {130, 40}, {12000, 127}, {50, 30}, {9000, 75}, {0, 20}}},
      {"8x150", {{0, 142}, {0, 150}, {0, 156}, {0, 149}, {0, 151}, {0, 144}, {0, 153}, {0, 147}}},
      {"8xreplay", many(8, 22, 128)},
      {"16xreplay", many(16, 500, 128)},
      {"16x150", many(16, 0, 150)},
      {"long", {{0, 700}, {4000, 650}, {0, 100}, {0, 31}}},
  };
  for (int s = 0; s < seeds; ++s) {
    attn_test::fill::g_seed = 1 + 100000 * s;
    std::printf("seed %d\n", s);
    Weights w;
    w.make();
    controls(w);
    for (const Case& c : cases)
      if (only.empty() || only == c.name) run_case(w, c, timed && s == 0);
  }
  std::printf("%s group_rows_test: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
