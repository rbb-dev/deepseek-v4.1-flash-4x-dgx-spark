// The sparse attention with a row in one CTA (sparse_attn.cu attn_row_kernel) against a CTA a block and the combine kernel: every output bit, on random state, for
// 1 to 128 rows of one or many sessions, short and long contexts, full, short and empty picks. No reference data.
// Then with q and the step's own rows late (kOldPicks,
// kOldWindow).
//   attn_row_test          the bits, with a control (one key's code changed in the one form only must show)
//   attn_row_test ncu N    four calls of N rows for a profiler
//   attn_row_test time     microseconds a layer of both forms, by rows: PDL chains of 40 layers, codes as a model's (no zero exponents)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "testutil.h"

using attn::kHead;
using attn::kHeads;
using attn_test::Dev;

namespace {

constexpr int kMaxRows = 128, kTopk = 512, kPools = 8, kSplits = 16;
std::mt19937_64 g_rng(20);

void put(void* dst, const std::vector<uint8_t>& h) { CUDA_CHECK(cudaMemcpy(dst, h.data(), h.size(), cudaMemcpyHostToDevice)); }
std::vector<uint8_t> bytes(size_t n, uint64_t mask, uint64_t add) {  // mask / add: a byte's, repeated
  std::vector<uint8_t> h((n + 7) / 8 * 8);
  for (size_t i = 0; i < h.size(); i += 8) {
    const uint64_t v = (g_rng() & (mask * 0x0101010101010101ull)) | add * 0x0101010101010101ull;
    std::memcpy(&h[i], &v, 8);
  }
  h.resize(n);
  return h;
}

struct State {
  int sessions, ctx;
  size_t cap;
  Dev<uint8_t> wkv, wsc, ckv, csc;  // [pools][sessions]...
  Dev<uint32_t> list;
  Dev<float2> table;
  Dev<uint16_t> q;
  Dev<float> sink;
  Dev<float> po, pml;
  // any: codes of every kind, zero exponents and far scales included; else as a model's
  State(int sessions_, int ctx_, bool any) : sessions(sessions_), ctx(ctx_), cap(ctx_ / 2 + 64) {
    const size_t ring = (size_t)kPools * sessions * attn::kRing, ent = (size_t)kPools * sessions * cap;
    wkv = Dev<uint8_t>(ring * kHead), wsc = Dev<uint8_t>(ring * 16), ckv = Dev<uint8_t>(ent * (kHead / 2)), csc = Dev<uint8_t>(ent * 32);
    std::vector<uint8_t> w = bytes(ring * kHead, any ? 0xff : 0xbf, any ? 0 : 0x40);
    for (uint8_t& b : w)
      if ((b & 0x7f) == 0x7f) b ^= 1;  // no NaN: the quantiser saturates below it
    put(wkv.p, w);
    std::vector<uint8_t> e(ring * 16);
    for (uint8_t& b : e) b = any && g_rng() % 50 == 0 ? (uint8_t)(8 + g_rng() % 8) : (uint8_t)(112 + g_rng() % 6);
    put(wsc.p, e);
    put(ckv.p, bytes(ent * (kHead / 2), 0xff, 0));
    put(csc.p, bytes(ent * 32, 0x1f, 0x20));
    std::vector<uint32_t> l((size_t)sessions * 1, 0u);
    list = Dev<uint32_t>(l.data(), l.size());
    std::vector<float2> tb((size_t)(ctx + 1) * 32);
    for (size_t i = 0; i < tb.size(); ++i) {
      const float a = (float)(g_rng() % 100000) * 6.2831853e-5f;
      tb[i] = make_float2(std::cos(a), std::sin(a));
    }
    table = Dev<float2>(tb.data(), tb.size());
    std::vector<uint16_t> qh((size_t)kMaxRows * kHeads * kHead);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (uint16_t& v : qh) {
      const float f = nd(g_rng);
      uint32_t b;
      std::memcpy(&b, &f, 4), v = (uint16_t)(b >> 16);
    }
    q = Dev<uint16_t>(qh.data(), qh.size());
    std::vector<float> sk(kHeads);
    for (float& v : sk) v = nd(g_rng);
    sink = Dev<float>(sk.data(), sk.size());
    po = Dev<float>((size_t)kMaxRows * kSplits * kHeads * kHead), pml = Dev<float>((size_t)kMaxRows * kSplits * kHeads * 2);
  }
};

// The rows of a step: `rows` over `sess` sessions, consecutive positions up to `last`; the picks as pool entries of the row's session
struct Step {
  int rows;
  Dev<int> pos, slot, topk;
  Step(const State& st, int rows_, int sess, int last, int picks /* -1: per row, some none */) : rows(rows_) {
    std::vector<int> hp(rows), hs(rows), ht((size_t)rows * kTopk, -1);
    for (int r = 0; r < rows; ++r) {
      const int s = (int)((long)r * sess / rows);
      int first = r;
      while (first > 0 && (int)((long)(first - 1) * sess / rows) == s) --first;
      hs[r] = s, hp[r] = std::min(last + (r - first), st.ctx - 1);
      const int n = std::min((hp[r] + 1) / 2, (int)st.cap), want = picks >= 0 ? picks : (r % 4 == 3 ? 0 : kTopk - 61 * (r % 5));
      std::vector<int> all(n);
      std::iota(all.begin(), all.end(), 0);
      std::mt19937_64 rs((uint64_t)s * 977 + (picks == kTopk ? 0 : r));  // a session's rows pick nearly the same entries
      const int k = std::min(want, n);
      for (int i = 0; i < k; ++i) std::swap(all[i], all[i + rs() % (n - i)]);
      std::sort(all.begin(), all.begin() + k);
      for (int i = 0; i < k; ++i) ht[(size_t)r * kTopk + i] = all[i] + (int)(s * st.cap);
    }
    pos = Dev<int>(hp.data(), rows), slot = Dev<int>(hs.data(), rows), topk = Dev<int>(ht.data(), ht.size());
  }
};

void run(const State& st, const Step& x, int pool, int kmax, uint16_t* out, cudaStream_t s, int old = 0) {
  attn::Window w{st.wkv.p + (size_t)pool * st.sessions * attn::kRing * kHead, st.wsc.p + (size_t)pool * st.sessions * attn::kRing * 16};
  w.slot = x.slot.p, w.kv_stride = (size_t)attn::kRing * kHead, w.sc_stride = (size_t)attn::kRing * 16;
  attn::Compressed c{st.ckv.p + (size_t)pool * st.sessions * st.cap * (kHead / 2), st.csc.p + (size_t)pool * st.sessions * st.cap * 32, (int)st.cap};
  c.slot = x.slot.p, c.list = st.list.p, c.list_stride = 1;
  attn::sparse_attn(st.q.p, x.pos.p, {}, x.rows, attn::Rope(st.table.p), w, c, x.topk.p, kmax, st.sink.p, out, 2 + kmax / 64,
                    attn::AttnScratch{st.po.p, st.pml.p, kSplits}, s, true, old);
}

// What a step writes just before its attention
struct Fresh {
  uint4 *q, *kv, *sc, *topk;
};
constexpr int kQ16 = kMaxRows * kHeads * kHead / 8;
// `to` from `from`, ns late; the next kernel starts at once
__global__ void k_late(Fresh to, Fresh from, const int* pos, const int* slot, int rows, unsigned long long ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  while (t - t0 < ns);
  const int tid = threadIdx.x;
  for (int i = tid; i < kQ16; i += 1024) to.q[i] = from.q[i];
  for (int i = tid; i < rows * kTopk / 4 && from.topk; i += 1024) to.topk[i] = from.topk[i];
  for (int i = tid; i < rows * 33; i += 1024) {
    const int r = i / 33, c = i % 33, at = slot[r] * attn::kRing + (pos[r] & (attn::kRing - 1));
    if (c < 32) to.kv[at * 32 + c] = from.kv[at * 32 + c];
    else to.sc[at] = from.sc[at];
  }
}

int late() {
  int fails = 0, n = 0, seen = 0;
  const State st(32, 3000, true);
  const size_t rowb = (size_t)kHeads * kHead, ring = (size_t)st.sessions * attn::kRing;
  Dev<uint16_t> a(kMaxRows * rowb), b(kMaxRows * rowb);
  Dev<uint4> q(kQ16), bad(kQ16), kv(ring * 32), sc(ring), none((size_t)kMaxRows * kTopk / 4);
  CUDA_CHECK(cudaMemcpy(q.p, st.q.p, (size_t)kQ16 * 16, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemset(bad.p, 0x3f, (size_t)kQ16 * 16)); CUDA_CHECK(cudaMemset(none.p, 0xff, none.n * 16));
  CUDA_CHECK(cudaMemcpy(kv.p, st.wkv.p, ring * kHead, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(sc.p, st.wsc.p, ring * 16, cudaMemcpyDeviceToDevice));
  auto at = [](auto* p) { return reinterpret_cast<uint4*>(p); };
  const size_t pool1 = ring * kHead;  // pool 0 is the step's, pool 1's rows are the wrong ones
  for (int kmax : {0, kTopk})
    for (int last : {1, 63, 64, 126, 127, 128, 190, 2900})
      for (int rows : {1, 2, 5, 8, 9, 13, 16, 24, 33})
        for (int picks : {-1, kTopk})
          for (int form : {0, 1}) {
            if (kmax != kTopk && picks == kTopk) continue;
            const Step x(st, rows, std::min(rows, rows > 8 ? 1 + rows / 6 : 1 + rows / 3), last, picks);
            Dev<uint4> topk((size_t)rows * kTopk / 4);
            CUDA_CHECK(cudaMemcpy(topk.p, x.topk.p, topk.n * 16, cudaMemcpyDeviceToDevice));
            const Fresh to{at(st.q.p), at(st.wkv.p), at(st.wsc.p), at(x.topk.p)}, right{q.p, kv.p, sc.p, topk.p};
            attn::set_row_attn_min(form);
            for (const bool control : {false, true}) {
              if (control && (!kmax || last != 2900 || picks != kTopk)) continue;
              CUDA_CHECK(cudaMemset(a.p, 0xee, a.n * 2)); CUDA_CHECK(cudaMemset(b.p, 0xee, b.n * 2));
              k_late<<<1, 1024>>>(to, right, x.pos.p, x.slot.p, rows, 0);
              run(st, x, 0, kmax, a.p, 0);
              const Fresh wrong{bad.p, at(st.wkv.p + pool1), at(st.wsc.p + ring * 16), control ? none.p : nullptr};
              k_late<<<1, 1024>>>(to, wrong, x.pos.p, x.slot.p, rows, 0);
              CUDA_CHECK(cudaDeviceSynchronize());
              k_late<<<1, 1024>>>(to, right, x.pos.p, x.slot.p, rows, 100000);
              run(st, x, 0, kmax, b.p, 0, (kmax ? attn::kOldPicks : 0) | attn::kOldWindow);
              CUDA_CHECK(cudaDeviceSynchronize());
              const auto ha = a.host(), hb = b.host();
              size_t d = 0;
              for (size_t i = 0; i < ha.size(); ++i) d += ha[i] != hb[i];
              ++n;
              if (control) ++seen, fails += d == 0;
              else fails += d != 0;
              if (control ? !d : d != 0)
                std::printf("FAIL late%s, kmax %d last %d rows %d picks %d form %d: %zu outputs differ\n", control ? " control: the picks came late and it did not show" : "", kmax, last, rows,
                            picks, form, d);
            }
          }
  std::printf("attn_row_test late: %d cases (%d controls that must differ), %d failed\n", n, seen, fails);
  return fails ? 1 : 0;
}

int bits() {
  int fails = 0, n = 0;
  const State st(32, 3000, true);
  Dev<uint16_t> a((size_t)kMaxRows * kHeads * kHead), b((size_t)kMaxRows * kHeads * kHead);
  const size_t rowb = (size_t)kHeads * kHead;
  for (int kmax : {0, 64, kTopk})
    for (int last : {0, 1, 63, 64, 127, 128, 700, 2900})
      for (int rows : {1, 2, 5, 8, 9, 16, 33, 48, 49, 64, 96, 128})
        for (int picks : {-1, kTopk}) {
          if (kmax != kTopk && picks == kTopk) continue;
          if (rows > 16 && last != 1 && last != 2900) continue;
          const Step x(st, rows, std::min(rows, rows > 8 ? 1 + rows / 6 : rows), last, picks);
          CUDA_CHECK(cudaMemset(a.p, 0xee, a.n * 2)); CUDA_CHECK(cudaMemset(b.p, 0xee, b.n * 2));
          attn::set_row_attn_min(0), run(st, x, n % kPools, kmax, a.p, 0);
          attn::set_row_attn_min(1), run(st, x, n % kPools, kmax, b.p, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          const auto ha = a.host(), hb = b.host();
          size_t d = 0, nz = 0;
          for (size_t i = 0; i < ha.size(); ++i) d += ha[i] != hb[i], nz += i < rows * rowb && (ha[i] & 0x7fff) != 0;
          ++n;
          if (d || nz < rows * rowb / 2) {
            ++fails;
            std::printf("FAIL kmax %d last %d rows %d picks %d: %zu of %zu outputs differ (%zu not zero)\n", kmax, last, rows, picks, d, rows * rowb, nz);
          }
        }
  // the drafter's rows: windows given by their bounds (its passes' last 128 positions and the block itself), no picks; every way of the one form (4, 2 blocks a row or 1)
  for (int rows : {1, 9, 12, 16, 24, 33, 48, 96, 128})
    for (int last : {5, 200, 2900}) {
      const Step x(st, rows, 1 + rows / 5, last, 0);
      std::vector<int> lo(rows), hi(rows);
      const int keys[] = {1, 63, 64, 65, 127, 128, 129, 133};
      for (int r = 0; r < rows; ++r) hi[r] = last + r % 6, lo[r] = std::max(0, hi[r] - keys[(r + rows) % 8] + 1);
      const Dev<int> dlo(lo.data(), rows), dhi(hi.data(), rows);
      auto go = [&](int least, uint16_t* out) {
        attn::Window w{st.wkv.p, st.wsc.p};
        w.slot = x.slot.p, w.kv_stride = (size_t)attn::kRing * kHead, w.sc_stride = (size_t)attn::kRing * 16;
        attn::set_row_attn_min(least);
        attn::sparse_attn(st.q.p, x.pos.p, {dlo.p, dhi.p}, rows, attn::Rope(st.table.p), w, attn::Compressed{}, nullptr, 0, st.sink.p, out, 3,
                          attn::AttnScratch{st.po.p, st.pml.p, kSplits}, 0, true);
      };
      CUDA_CHECK(cudaMemset(a.p, 0xee, a.n * 2));
      CUDA_CHECK(cudaMemset(b.p, 0xee, b.n * 2));
      go(0, a.p), go(1, b.p);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto ha = a.host(), hb = b.host();
      size_t d = 0, nz = 0;
      for (size_t i = 0; i < ha.size(); ++i) d += ha[i] != hb[i], nz += i < rows * rowb && (ha[i] & 0x7fff) != 0;
      ++n;
      if (d || nz < rows * rowb / 2) ++fails, std::printf("FAIL bounds, last %d rows %d: %zu of %zu outputs differ (%zu not zero)\n", last, rows, d, rows * rowb, nz);
    }
  // the control: a bit of one key's code, in the one form's run only
  {
    const Step x(st, 16, 4, 2900, kTopk);
    attn::set_row_attn_min(0), run(st, x, 0, kTopk, a.p, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    int e = 0;
    CUDA_CHECK(cudaMemcpy(&e, x.topk.p + 5 * kTopk + 300, 4, cudaMemcpyDeviceToHost));
    uint8_t c = 0;
    uint8_t* at = st.ckv.p + (size_t)e * (kHead / 2) + 77;
    CUDA_CHECK(cudaMemcpy(&c, at, 1, cudaMemcpyDeviceToHost));
    c ^= 0x40;
    CUDA_CHECK(cudaMemcpy(at, &c, 1, cudaMemcpyHostToDevice));
    attn::set_row_attn_min(1), run(st, x, 0, kTopk, b.p, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto ha = a.host(), hb = b.host();
    size_t d = 0;
    for (size_t i = 0; i < 16 * rowb; ++i) d += ha[i] != hb[i];
    fails += d == 0;
    std::printf("CONTROL one code changed: %zu outputs differ (must be > 0)\n", d);
  }
  std::printf("attn_row_test: %d cases, %d failed\n", n, fails);
  return fails ? 1 : 0;
}

void times() {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  const State st(32, 60000, false);
  Dev<uint16_t> out((size_t)kMaxRows * kHeads * kHead);
  for (int last : {400, 59000})
    for (int rows : {1, 2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128}) {
      const Step x(st, rows, std::max(1, std::min(32, rows / 5)), last, kTopk);
      double us[2][9];
      for (int rep = 0; rep < 9; ++rep)
        for (int f = 0; f < 2; ++f) {
          attn::set_row_attn_min(f);
          run(st, x, 0, kTopk, out.p, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          const auto t0 = std::chrono::steady_clock::now();
          for (int l = 0; l < 40; ++l) run(st, x, l % kPools, kTopk, out.p, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          us[f][rep] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 40;
        }
      for (auto& u : us) std::sort(u, u + 9);
      std::printf("TIME context %5d rows %3d: a CTA a block %6.1f us a layer, a row a CTA %6.1f us\n", last, rows, us[0][4], us[1][4]);
    }
}

void profile(int rows) {  // four calls for a profiler
  const State st(32, 60000, false);
  Dev<uint16_t> out((size_t)kMaxRows * kHeads * kHead);
  const Step x(st, rows, std::max(1, rows / 5), 59000, kTopk);
  attn::set_row_attn_min(1);
  for (int l = 0; l < 4; ++l) run(st, x, l, kTopk, out.p, 0), cudaDeviceSynchronize();
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc > 1 && !std::strcmp(argv[1], "time")) return times(), 0;
  if (argc > 2 && !std::strcmp(argv[1], "ncu")) return profile(atoi(argv[2])), 0;
  const int f = bits();
  return late() | f;
}
