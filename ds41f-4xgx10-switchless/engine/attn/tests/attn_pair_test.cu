// Two splits a block against one: same bits, and layer time
//   attn_pair_test FILE | attn_pair_test sum FILE
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "testutil.h"

using attn::kHead;
using attn::kHeads;
using attn_test::Dev;

namespace {

constexpr int kMaxRows = 8, kTopk = 512, kPools = 8, kSplits = 16, kSess = 4, kLayers = 40;
std::mt19937_64 g_rng(20);

void put(void* dst, const std::vector<uint8_t>& h) { CUDA_CHECK(cudaMemcpy(dst, h.data(), h.size(), cudaMemcpyHostToDevice)); }
std::vector<uint8_t> bytes(size_t n, uint64_t mask, uint64_t add) {
  std::vector<uint8_t> h((n + 7) / 8 * 8);
  for (size_t i = 0; i < h.size(); i += 8) {
    const uint64_t v = (g_rng() & (mask * 0x0101010101010101ull)) | add * 0x0101010101010101ull;
    std::memcpy(&h[i], &v, 8);
  }
  h.resize(n);
  return h;
}

// codes like a model's
struct State {
  int sessions, ctx;
  size_t cap;
  Dev<uint8_t> wkv, wsc, ckv, csc;
  Dev<uint32_t> list;
  Dev<float2> table;
  Dev<uint16_t> q;
  Dev<float> sink, po, pml;
  State(int sessions_, int ctx_) : sessions(sessions_), ctx(ctx_), cap(ctx_ / 2 + 64) {
    const size_t ring = (size_t)kPools * sessions * attn::kRing, ent = (size_t)kPools * sessions * cap;
    wkv = Dev<uint8_t>(ring * kHead), wsc = Dev<uint8_t>(ring * 16), ckv = Dev<uint8_t>(ent * (kHead / 2)), csc = Dev<uint8_t>(ent * 32);
    std::vector<uint8_t> w = bytes(ring * kHead, 0xbf, 0x40);
    for (uint8_t& b : w)
      if ((b & 0x7f) == 0x7f) b ^= 1;
    put(wkv.p, w);
    std::vector<uint8_t> e(ring * 16);
    for (uint8_t& b : e) b = (uint8_t)(112 + g_rng() % 6);
    put(wsc.p, e);
    put(ckv.p, bytes(ent * (kHead / 2), 0xff, 0));
    put(csc.p, bytes(ent * 32, 0x1f, 0x20));
    std::vector<uint32_t> l((size_t)sessions, 0u);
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

struct Step {
  int rows;
  Dev<int> pos, slot, topk;
  Step(const State& st, int rows_, int sess, int last) : rows(rows_) {
    std::vector<int> hp(rows), hs(rows), ht((size_t)rows * kTopk, -1);
    for (int r = 0; r < rows; ++r) {
      const int s = (int)((long)r * sess / rows);
      int first = r;
      while (first > 0 && (int)((long)(first - 1) * sess / rows) == s) --first;
      hs[r] = s, hp[r] = std::min(last + (r - first), st.ctx - 1);
      const int n = std::min((hp[r] + 1) / 2, (int)st.cap);
      std::vector<int> all(n);
      std::iota(all.begin(), all.end(), 0);
      std::mt19937_64 rs((uint64_t)s * 977);  // rows of a session pick nearly the same entries
      const int k = std::min(kTopk, n);
      for (int i = 0; i < k; ++i) std::swap(all[i], all[i + rs() % (n - i)]);
      std::sort(all.begin(), all.begin() + k);
      for (int i = 0; i < k; ++i) ht[(size_t)r * kTopk + i] = all[i] + (int)(s * st.cap);
    }
    pos = Dev<int>(hp.data(), rows), slot = Dev<int>(hs.data(), rows), topk = Dev<int>(ht.data(), ht.size());
  }
};

void run(const State& st, const Step& x, int pool, uint16_t* out, cudaStream_t s, int pair, int old) {
  attn::Window w{st.wkv.p + (size_t)pool * st.sessions * attn::kRing * kHead, st.wsc.p + (size_t)pool * st.sessions * attn::kRing * 16};
  w.slot = x.slot.p, w.kv_stride = (size_t)attn::kRing * kHead, w.sc_stride = (size_t)attn::kRing * 16;
  attn::Compressed c{st.ckv.p + (size_t)pool * st.sessions * st.cap * (kHead / 2), st.csc.p + (size_t)pool * st.sessions * st.cap * 32, (int)st.cap};
  c.slot = x.slot.p, c.list = st.list.p, c.list_stride = 1;
  attn::set_attn_pair(pair);
  attn::sparse_attn(st.q.p, x.pos.p, {}, x.rows, attn::Rope(st.table.p), w, c, x.topk.p, kTopk, st.sink.p, out, 2 + kTopk / 64,
                    attn::AttnScratch{st.po.p, st.pml.p, kSplits}, s, true, old);
}

struct Fresh {
  uint4 *q, *kv, *sc, *topk;
};
constexpr int kQ16 = kMaxRows * kHeads * kHead / 8;
// writes the step's inputs late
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
// a wait while the host queues a chain
__global__ void k_gate(unsigned long long ns) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  while (t - t0 < ns);
}
// a kernel on every unit before each layer
constexpr int kFullBlocks = 48, kFullSmem = 80 << 10;
__global__ void k_full(unsigned long long ns) {
  extern __shared__ uint8_t held[];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  held[threadIdx.x] = 1;
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  while (t - t0 < ns);
}

const int kContexts[3] = {400, 16384, 65536};
// one reply's rows, and several replies' (4 at most)
std::vector<int> sessions_of(int rows) { return rows > 1 ? std::vector<int>{1, std::min(rows, kSess)} : std::vector<int>{1}; }

int checks(const State* const* st) {
  int fails = 0, n = 0, controls = 0, seen = 0;
  Dev<uint16_t> a((size_t)kMaxRows * kHeads * kHead), b((size_t)kMaxRows * kHeads * kHead);
  const size_t rowb = (size_t)kHeads * kHead;
  Dev<uint4> q(kQ16), bad(kQ16), none((size_t)kMaxRows * kTopk / 4), bad_kv((size_t)kSess * attn::kRing * 32), bad_sc((size_t)kSess * attn::kRing);
  CUDA_CHECK(cudaMemset(bad.p, 0x3f, (size_t)kQ16 * 16));
  CUDA_CHECK(cudaMemset(bad_kv.p, 0x42, bad_kv.n * 16));
  CUDA_CHECK(cudaMemset(bad_sc.p, 0x75, bad_sc.n * 16));
  CUDA_CHECK(cudaMemset(none.p, 0xff, none.n * 16));
  for (int c = 0; c < 3; ++c)
    for (int rows = 1; rows <= 8; ++rows)
      for (int sess : sessions_of(rows)) {
        const State& s = *st[c];
        const Step x(s, rows, sess, kContexts[c] - 1 - rows);
        for (int old : {0, 1}) {
          const int flags = old ? attn::kOldPicks | attn::kOldWindow : 0;
          CUDA_CHECK(cudaMemset(a.p, 0xee, a.n * 2));
          CUDA_CHECK(cudaMemset(b.p, 0xee, b.n * 2));
          run(s, x, n % kPools, a.p, 0, 0, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          if (old) {  // inputs wrong until a kernel in front writes them
            CUDA_CHECK(cudaMemcpy(q.p, s.q.p, (size_t)kQ16 * 16, cudaMemcpyDeviceToDevice));
            Dev<uint4> topk((size_t)rows * kTopk / 4);
            CUDA_CHECK(cudaMemcpy(topk.p, x.topk.p, topk.n * 16, cudaMemcpyDeviceToDevice));
            const size_t pool = (size_t)(n % kPools) * s.sessions * attn::kRing;
            auto at = [](auto* p) { return reinterpret_cast<uint4*>(p); };
            const Fresh to{at(s.q.p), at(s.wkv.p + pool * kHead), at(s.wsc.p + pool * 16), at(x.topk.p)};
            Dev<uint4> kv((size_t)s.sessions * attn::kRing * 32), sc((size_t)s.sessions * attn::kRing);
            CUDA_CHECK(cudaMemcpy(kv.p, to.kv, kv.n * 16, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(sc.p, to.sc, sc.n * 16, cudaMemcpyDeviceToDevice));
            const Fresh right{q.p, kv.p, sc.p, topk.p}, wrong{bad.p, bad_kv.p, bad_sc.p, none.p};
            k_late<<<1, 1024>>>(to, wrong, x.pos.p, x.slot.p, rows, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            k_late<<<1, 1024>>>(to, right, x.pos.p, x.slot.p, rows, 100000);
          }
          run(s, x, n % kPools, b.p, 0, 2, flags);
          CUDA_CHECK(cudaDeviceSynchronize());
          const auto ha = a.host(), hb = b.host();
          size_t d = 0, nz = 0;
          for (size_t i = 0; i < ha.size(); ++i) d += ha[i] != hb[i], nz += i < rows * rowb && (ha[i] & 0x7fff) != 0;
          ++n;
          if (d || nz < rows * rowb / 2) ++fails, std::printf("FAIL %d positions, %d rows, %d sessions, late %d: %zu outputs differ (%zu not zero)\n", kContexts[c], rows, sess, old, d, nz);
        }
        // control: one bit differs
        if (rows == 1 || rows == 6 || rows == 8) {
          run(s, x, 0, a.p, 0, 0, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          int e = 0;
          CUDA_CHECK(cudaMemcpy(&e, x.topk.p + (size_t)(rows - 1) * kTopk + 100, 4, cudaMemcpyDeviceToHost));
          uint8_t* at = s.ckv.p + (size_t)e * (kHead / 2) + 77;
          uint8_t code = 0;
          CUDA_CHECK(cudaMemcpy(&code, at, 1, cudaMemcpyDeviceToHost));
          const uint8_t flipped = code ^ 0x40;
          CUDA_CHECK(cudaMemcpy(at, &flipped, 1, cudaMemcpyHostToDevice));
          run(s, x, 0, b.p, 0, 2, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(at, &code, 1, cudaMemcpyHostToDevice));
          const auto ha = a.host(), hb = b.host();
          size_t d = 0;
          for (size_t i = 0; i < rows * rowb; ++i) d += ha[i] != hb[i];
          ++controls, seen += d != 0;
        }
      }
  std::printf("checks: %d cases, %d failed; controls that differ: %d of %d\n", n, fails, seen, controls);
  return fails || seen != controls;
}

void times(const State* const* st, FILE* out) {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaFuncSetAttribute(k_full, cudaFuncAttributeMaxDynamicSharedMemorySize, kFullSmem));
  Dev<uint16_t> o((size_t)kMaxRows * kHeads * kHead);
  const int flags = attn::kOldPicks | attn::kOldWindow;
  for (int c = 0; c < 3; ++c)
    for (int rows = 1; rows <= 8; ++rows)
      for (int sess : sessions_of(rows)) {
        const Step x(*st[c], rows, sess, kContexts[c] - 1 - rows);
        for (int full = 0; full < 2; ++full) {
          std::vector<double> us[2];
          for (int rep = -1; rep < 11; ++rep)
            for (int k = 0; k < 2; ++k) {
              const int f = (k + rep + 2) % 2;  // in turn, either first
              k_gate<<<1, 32, 0, s>>>(3000000);  // queue the chain before it starts
              CUDA_CHECK(cudaEventRecord(e0, s));
              for (int l = 0; l < kLayers; ++l) {
                if (full) k_full<<<kFullBlocks, 32, kFullSmem, s>>>(10000);
                run(*st[c], x, l % kPools, o.p, s, f ? 2 : 0, flags);
              }
              CUDA_CHECK(cudaEventRecord(e1, s));
              CUDA_CHECK(cudaEventSynchronize(e1));
              float ms = 0;
              CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
              if (rep >= 0) us[f].push_back(1e3 * ms / kLayers);
            }
          for (auto& u : us) std::sort(u.begin(), u.end());
          const double a = us[0][us[0].size() / 2], b = us[1][us[1].size() / 2];
          std::fprintf(out, "%d %d %d %d %.3f %.3f\n", kContexts[c], rows, sess, full, a, b);
        }
      }
  attn::set_attn_pair(0);
}

int sum(const char* path) {
  FILE* f = std::fopen(path, "r");
  if (!f) die("attn_pair_test: cannot open %s", path);
  std::map<std::tuple<int, int, int, int>, std::vector<std::pair<double, double>>> m;
  int c, r, s, full;
  double a, b;
  while (std::fscanf(f, "%d %d %d %d %lf %lf", &c, &r, &s, &full, &a, &b) == 6) m[{full, c, r, s}].push_back({a, b});
  std::fclose(f);
  std::printf("us a layer, mean of the starts' medians; new minus served with its standard error over the starts\n");
  std::printf("%-28s %9s %4s %8s %6s %8s %8s %14s\n", "in front of a layer", "positions", "rows", "sessions", "starts", "served", "new", "new - served");
  for (const auto& [k, v] : m) {
    double sa = 0, sb = 0, d = 0, d2 = 0;
    for (const auto& [x, y] : v) sa += x, sb += y, d += y - x, d2 += (y - x) * (y - x);
    const double n = (double)v.size(), md = d / n, se = n > 1 ? std::sqrt(std::max(0.0, d2 / n - md * md) / (n - 1)) : 0;
    std::printf("%-28s %9d %4d %8d %6zu %8.2f %8.2f %+8.2f +- %.2f\n", std::get<0>(k) ? "a kernel on every unit" : "nothing", std::get<1>(k), std::get<2>(k),
                std::get<3>(k), v.size(), sa / n, sb / n, md, se);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc > 2 && !std::strcmp(argv[1], "sum")) return sum(argv[2]);
  if (argc < 2) die("attn_pair_test FILE | attn_pair_test sum FILE");
  // default mode
  for (int rows = 1; rows <= 16; ++rows)
    for (int kmax : {0, kTopk})
      if (attn::attn_pair_takes(rows, kmax) != (rows >= 5 && rows <= 8 && kmax > 0))
        return std::printf("FAIL as served: %d rows, %d picks: %s\n", rows, kmax, attn::attn_pair_takes(rows, kmax) ? "two splits a block" : "one"), 1;
  const State s0(kSess, 400), s1(kSess, 16384), s2(kSess, 65536);
  const State* const st[3] = {&s0, &s1, &s2};
  if (checks(st)) return 1;
  FILE* out = std::fopen(argv[1], "a");
  if (!out) die("attn_pair_test: cannot open %s", argv[1]);
  times(st, out);
  std::fclose(out);
  std::printf("this start's times appended to %s\n", argv[1]);
  return 0;
}
