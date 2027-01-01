// The certified head on two 4-bit planes (model/cert4.h) against the full head, on one GPU: a head of the rank's size with random rows, step rows of 1 to 64, greedy and
// sampled. For every step row the winner (score, then the lowest id) and its logit must be the full head's, bit for bit; when the exchange brings a larger threshold
// from another rank, a row whose winner is lost must have lost to it; this rank's own threshold is never above its best score. The bounds hold for every logit. Two
// equal rows: the lower id wins. A NaN leaves every CTA. A step with a row the bounds do not serve gives every logit of the full head. Control: bounds a hundred
// times too small must lose winners.
//   cert4_test [--time]
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

#include "attn/launch.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/head4.h"
#include "model/cert4.h"
#include "model/cert_dev.h"

using namespace model;
using bf16 = __nv_bfloat16;
namespace {
constexpr int V = 32320, K = 5120, kMax = kCert4Rows;
int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what);
}
template <class T>
T* dev(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
uint16_t to_bf(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
// The scores' winner of a row of logits, as the sampler takes it; on the device because the noise is
struct Win {
  float score, logit;
  int id;
};
__global__ void k_win(const float* l, int R, int vocab0, const ops::StepIn* in, Win* out) {
  __shared__ Win w[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  const CertRow cr = cert_row(in, b);
  Win m{-INFINITY, 0.f, INT_MAX};
  for (int i = t; i < V; i += 1024) {
    const float y = l[(size_t)b * V + i], s = cr.samp ? y * cr.invT - cert_noise(cr.base, vocab0 + i) : y;
    if (s > m.score) m = Win{s, y, i};
  }
  w[t] = m;
  __syncthreads();
  if (t) return;
  for (int i = 1; i < 1024; ++i)
    if (w[i].score > m.score || (w[i].score == m.score && w[i].id < m.id)) m = w[i];
  out[b] = m;
}
// The rows whose coarse logit misses the exact one by more than the bound; the largest share of the bound used
__global__ void k_bound(const float* l, const float* y1, const float* b1, const float* xn, int R, unsigned* bad, float* most) {
  const int v = blockIdx.x * 256 + threadIdx.x;
  if (v >= V) return;
  for (int b = 0; b < R; ++b) {
    const float d = fabsf(l[(size_t)b * V + v] - y1[(size_t)b * V + v]), a = xn[b] * b1[v];
    if (!(d <= a)) atomicAdd(bad, 1u);
    atomicMax(reinterpret_cast<unsigned*>(most), __float_as_uint(d / a));
  }
}
}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && !std::strcmp(argv[1], "--time");
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  std::mt19937_64 g(17);
  std::normal_distribution<float> nd(0.f, 1.f);
  // the head: random rows of unlike lengths; the engine's order (tiles of 8 rows x 32 values)
  std::vector<uint16_t> h((size_t)V * K);
  auto at = [](int v, int k) { return ((size_t)(v / 8) * (2 * K / 64) + k / 32) * 256 + (v % 8) * 32 + k % 32; };
  std::vector<float> dir((size_t)64 * K);  // directions the step rows lean on, so that some logits stand out as a model's do
  for (float& x : dir) x = nd(g);
  for (int v = 0; v < V; ++v) {
    if (v % 1000 == 999) {  // the row before it again: two equal rows, in one CTA or in two
      for (int k = 0; k < K; ++k) h[at(v, k)] = h[at(v - (v % 2000 == 999 ? 1 : 500), k)];
      continue;
    }
    // the rows that come twice are longer than any other, so that a step row along one has it as its winner
    const float len = v % 2000 == 998 || v % 2000 == 1499 ? 0.035f : std::min(0.03f, 0.01f * std::exp(0.25f * nd(g))), lean = v % 5 == 0 ? 0.6f : 0.1f;
    const float* a = &dir[(size_t)(v * 7919 % 64) * K];
    for (int k = 0; k < K; ++k) h[at(v, k)] = to_bf(len * (nd(g) + lean * a[k]));
  }
  uint8_t* raw = dev<uint8_t>((size_t)V * K * 2);
  CUDA_CHECK(cudaMemcpy(raw, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  size_t bytes = 0;
  int rawt = 0;
  uint8_t* coded = dsk::bf16x_encode(raw, V, K, &bytes, &rawt, st);
  Cert4 c;
  c.rows = V;
  uint8_t *coarse = dev<uint8_t>(head4::plane_bytes(V)), *fine = dev<uint8_t>(head4::plane_bytes(V));
  float *b1 = dev<float>(V), *b2 = dev<float>(V);
  cert4_build(raw, V, coarse, fine, b1, b2, st);
  c.coarse = coarse, c.fine = fine, c.b1 = b1, c.b2 = b2;
  c.y1 = dev<float>((size_t)kMax * V), c.cand = dev<uint64_t>((size_t)kMax * kCert4Sms * kCert4Warps), c.xn = dev<float>(kMax), c.best = dev<comm::ArgMax>(kMax);
  c.gbest = dev<comm::ArgMax>(kMax), c.state = dev<int>(4), c.ids = dev<int>(V), c.masks = dev<uint64_t>(2 * V), c.mask = dev<uint8_t>(V / 16);
  float *full = dev<float>((size_t)kMax * V), *part = dev<float>((size_t)kMax * V);
  bf16 *x = dev<bf16>((size_t)kMax * K), *xn = dev<bf16>((size_t)kMax * K), *norm = dev<bf16>(K);
  ops::StepIn* in = dev<ops::StepIn>(1);
  Win *w0 = dev<Win>(kMax), *w1 = dev<Win>(kMax);
  unsigned* bad = dev<unsigned>(2);
  {
    std::vector<uint16_t> n(K);
    for (auto& e : n) e = to_bf(1.f + 0.2f * nd(g));
    CUDA_CHECK(cudaMemcpy(norm, n.data(), K * 2, cudaMemcpyHostToDevice));
  }
  const dsk::GemvCfg ch{2, 1, 16};
  const int vocab0 = 2 * V;
  auto set_x = [&](int R, float lean) {
    std::vector<uint16_t> e((size_t)R * K);
    for (int b = 0; b < R; ++b) {
      const float* a = &dir[(size_t)(g() % 64) * K];
      for (int k = 0; k < K; ++k) e[(size_t)b * K + k] = to_bf(3.f * (nd(g) + lean * a[k]));
    }
    CUDA_CHECK(cudaMemcpy(x, e.data(), e.size() * 2, cudaMemcpyHostToDevice));
  };
  auto normed = [&](int R) {  // as model.cu cert_head
    if (R > 16) dsk::prenorm_rows(x, norm, 1e-6f, R, K, xn, ch, st);
    else dsk::rmsnorm(x, norm, R, K, 1e-6f, xn, nullptr, nullptr, st, 512);
  };
  auto exact = [&](int R) { dsk::gemv_bf16_norm_rows(x, norm, 1e-6f, R, coded, true, V, K, full, ch, st, nullptr); };
  auto chain = [&](int R, const Cert4& f, bool other) {  // other: a threshold from another rank, above this one's for the odd rows
    normed(R);
    cert4_scan(f, xn, R, vocab0, in, true, st);
    if (!other) CUDA_CHECK(cudaMemcpyAsync(f.gbest, f.best, kMax * sizeof(comm::ArgMax), cudaMemcpyDeviceToDevice, st));
    else {
      comm::ArgMax t[kMax];
      CUDA_CHECK(cudaMemcpyAsync(t, f.best, sizeof t, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int b = 1; b < R; b += 2) t[b].v += 0.05f * (float)(g() % 40);
      CUDA_CHECK(cudaMemcpy(f.gbest, t, sizeof t, cudaMemcpyHostToDevice));
    }
    cert4_rest(f, xn, R, vocab0, in, part, st);
    dsk::gemv_bf16x_norm_masked(x, norm, 1e-6f, R, coded, V, K, part, ch, f.mask, st, R > 16 ? xn : nullptr);
  };
  auto rows = [&](int R, int kind) {  // 0 greedy, 1 sampled, 2 mixed, 3 one row with a top-p
    ops::StepIn s{};
    s.rows = R, s.nsess = 1;
    for (int b = 0; b < R; ++b) s.sess[b] = b % ops::kMaxSess, s.pos[b] = 1000 + (int)(g() % 100000);
    for (int b = 0; b < ops::kMaxSess; ++b) s.samp[b].top_p = 1.f, s.samp[b].seed = g(), s.samp[b].temperature = kind == 1 || (kind == 2 && b % 2) ? 0.3f + 0.1f * (float)(b % 8) + (g() % 2 ? 1.f : 0.f) : 0.f;  // up to 2
    if (kind == 3) s.samp[(R - 1) % ops::kMaxSess].temperature = 1.f, s.samp[(R - 1) % ops::kMaxSess].top_p = 0.9f;
    CUDA_CHECK(cudaMemcpy(in, &s, sizeof s, cudaMemcpyHostToDevice));
  };
  std::map<int, std::pair<size_t, int>> by;
  size_t left = 0, ctas = 0, steps = 0, lost = 0, seen = 0;
  float most = 0.f;
  char what[200];
  for (int trial = 0; trial < 40; ++trial)
    for (const int R : {1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 20, 24, 32, 40, 48, 64, 65, 80, 81, 96}) {
      const int kind = trial % 4;
      const bool other = trial % 8 >= 4 && kind != 3;
      set_x(R, trial % 3 == 0 ? 0.f : trial % 3 == 1 ? 0.15f : 0.5f), rows(R, kind);
      CUDA_CHECK(cudaMemset(part, 0x7F, (size_t)kMax * V * 4));
      chain(R, c, other);
      exact(R);
      attn::launch(k_win, dim3(R), dim3(1024), 0, st, false, (const float*)full, R, vocab0, (const ops::StepIn*)in, w0);
      attn::launch(k_win, dim3(R), dim3(1024), 0, st, false, (const float*)part, R, vocab0, (const ops::StepIn*)in, w1);
      Win a[kMax], b[kMax];
      comm::ArgMax T[kMax];
      int state[4];
      CUDA_CHECK(cudaMemcpyAsync(a, w0, sizeof a, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(b, w1, sizeof b, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(T, c.gbest, sizeof T, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(state, c.state, sizeof state, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::snprintf(what, sizeof what, "trial %d, %d rows, kind %d: served", trial, R, kind);
      check(state[0] == (kind != 3), what);
      if (kind == 3) {
        std::vector<float> f((size_t)R * V), p((size_t)R * V);
        CUDA_CHECK(cudaMemcpy(f.data(), full, f.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(p.data(), part, p.size() * 4, cudaMemcpyDeviceToHost));
        std::snprintf(what, sizeof what, "trial %d, %d rows with a top-p: every logit is the full head's", trial, R);
        check(!std::memcmp(f.data(), p.data(), f.size() * 4), what);
        continue;
      }
      for (int r = 0; r < R; ++r) {
        const bool same = a[r].id == b[r].id && !std::memcmp(&a[r].logit, &b[r].logit, 4);
        std::snprintf(what, sizeof what, "trial %d, %d rows, kind %d, row %d: winner %d (%g) for %d (%g), threshold %g", trial, R, kind, r, b[r].id, b[r].score, a[r].id, a[r].score, T[r].v);
        const bool raised = other && (r & 1);  // only a threshold from another rank may take a winner away
        check(same || (raised && a[r].score < T[r].v), what);
        std::snprintf(what, sizeof what, "trial %d, %d rows, kind %d, row %d: this rank's threshold %g is above its best score %g", trial, R, kind, r, T[r].v, a[r].score);
        if (!raised) check(T[r].v <= a[r].score, what);
        lost += !same, ++seen;
      }
      CUDA_CHECK(cudaMemset(bad, 0, 8));
      attn::launch(k_bound, dim3((V + 255) / 256), dim3(256), 0, st, false, (const float*)full, (const float*)c.y1, c.b1, (const float*)c.xn, R, bad, reinterpret_cast<float*>(bad + 1));
      unsigned q[2];
      CUDA_CHECK(cudaMemcpyAsync(q, bad, 8, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      float u;
      std::memcpy(&u, &q[1], 4);
      most = std::max(most, u);
      std::snprintf(what, sizeof what, "trial %d, %d rows: %u logits outside the coarse bound", trial, R, q[0]);
      check(q[0] == 0, what);
      std::vector<uint8_t> m(V / 16);
      CUDA_CHECK(cudaMemcpy(m.data(), c.mask, m.size(), cudaMemcpyDeviceToHost));
      const size_t n = (size_t)std::count(m.begin(), m.end(), 1);
      left += (size_t)state[1], ctas += n, ++steps;
      if (trial % 3 == 2 && !other) by[R].first += n, ++by[R].second;  // step rows with a winner that stands out, as a model's
    }
  for (const auto& [R, n] : by) {
    const double mean = (double)n.first / n.second;
    std::snprintf(what, sizeof what, "%d rows: %.1f of %d CTAs of the exact head run", R, mean, V / 16);
    std::printf("%s\n", what);
    check(mean < V / 16 / 2, what);  // a chain that lets everything through is right and useless
  }
  std::printf("winners: %zu rows, %zu lost to another rank's threshold; the coarse bound used up to %.3f; a step leaves %.0f of %d rows after the coarse plane, %.1f of %d CTAs after both\n", seen, lost, most,
              (double)left / (double)steps, V, (double)ctas / (double)steps, V / 16);
  // ties: step rows along a head row that exists twice (greedy): the lower id wins, and both rows stay. A NaN in x leaves every CTA of the exact head
  {
    std::vector<uint16_t> e((size_t)kMax * K), nw(K);
    CUDA_CHECK(cudaMemcpy(nw.data(), norm, K * 2, cudaMemcpyDeviceToHost));
    auto f32 = [](uint16_t b) {
      const uint32_t u = (uint32_t)b << 16;
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    for (int b = 0; b < 16; ++b)
      for (int k = 0; k < K; ++k) e[(size_t)b * K + k] = to_bf(100.f * f32(h[at(1000 * (b + 1) + 999, k)]) / f32(nw[k]));
    CUDA_CHECK(cudaMemcpy(x, e.data(), e.size() * 2, cudaMemcpyHostToDevice));
    rows(16, 0), chain(16, c, false);
    attn::launch(k_win, dim3(16), dim3(1024), 0, st, false, (const float*)part, 16, vocab0, (const ops::StepIn*)in, w1);
    Win b[16];
    CUDA_CHECK(cudaMemcpyAsync(b, w1, sizeof b, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> p((size_t)16 * V);
    CUDA_CHECK(cudaMemcpy(p.data(), part, p.size() * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < 16; ++r) {
      const int hi = 1000 * (r + 1) + 999, lo = hi - (hi % 2000 == 999 ? 1 : 500);
      std::snprintf(what, sizeof what, "tie of rows %d and %d: winner %d, logits %g and %g", lo, hi, b[r].id, p[(size_t)r * V + lo], p[(size_t)r * V + hi]);
      check(b[r].id == lo && p[(size_t)r * V + lo] == p[(size_t)r * V + hi], what);
    }
    for (size_t i = (size_t)16 * K; i < e.size(); ++i) e[i] = e[i % ((size_t)16 * K)];  // a wide step's other rows
    e[(size_t)3 * K + 77] = 0x7FC0;
    CUDA_CHECK(cudaMemcpy(x, e.data(), e.size() * 2, cudaMemcpyHostToDevice));
    for (const int R : {4, 16, 40, 96}) {
      rows(R, 0), chain(R, c, false);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<uint8_t> m(V / 16);
      CUDA_CHECK(cudaMemcpy(m.data(), c.mask, m.size(), cudaMemcpyDeviceToHost));
      std::snprintf(what, sizeof what, "a NaN in one of %d rows: %d of %d CTAs", R, (int)std::count(m.begin(), m.end(), 1), V / 16);
      check((int)std::count(m.begin(), m.end(), 1) == V / 16, what);
    }
  }
  // control: bounds a hundredth of theirs
  {
    std::vector<float> f(V);
    float *s1 = dev<float>(V), *s2 = dev<float>(V);
    for (auto [from, to] : {std::pair{b1, s1}, std::pair{b2, s2}}) {
      CUDA_CHECK(cudaMemcpy(f.data(), from, V * 4, cudaMemcpyDeviceToHost));
      for (float& e : f) e *= 0.01f;
      CUDA_CHECK(cudaMemcpy(to, f.data(), V * 4, cudaMemcpyHostToDevice));
    }
    Cert4 k = c;
    k.b1 = s1, k.b2 = s2;
    for (const int R : {16, 40, 64, 96}) {
      int wrong = 0;
      for (int trial = 0; trial < 20; ++trial) {
        set_x(R, 0.f), rows(R, trial % 2), chain(R, k, false);
        exact(R);
        attn::launch(k_win, dim3(R), dim3(1024), 0, st, false, (const float*)full, R, vocab0, (const ops::StepIn*)in, w0);
        attn::launch(k_win, dim3(R), dim3(1024), 0, st, false, (const float*)part, R, vocab0, (const ops::StepIn*)in, w1);
        Win a[kMax], b[kMax];
        CUDA_CHECK(cudaMemcpyAsync(a, w0, sizeof a, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(b, w1, sizeof b, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int r = 0; r < R; ++r) wrong += a[r].id != b[r].id;
      }
      std::printf("control: bounds a hundredth of theirs lose %d of %d winners at %d rows\n", wrong, 20 * R, R);
      check(wrong > 0, "control: too small a bound is seen");
    }
  }
  if (timing) {
    // each form 200 times in a row, the GPU's time between two events; the caches hold nothing of the head from one to the next (each reads more than the L2 holds)
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto us = [&](auto f) {
      for (int i = 0; i < 20; ++i) f();
      CUDA_CHECK(cudaEventRecord(e0, st));
      for (int i = 0; i < 200; ++i) f();
      CUDA_CHECK(cudaEventRecord(e1, st));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      return ms * 5.f;
    };
    for (const int R : {1, 2, 4, 8, 9, 12, 16, 20, 32, 40, 64, 80, 96}) {
      set_x(R, 0.5f), rows(R, 1);
      const float a = us([&] { R > 16 ? dsk::gemv_bf16_norm_rows(x, norm, 1e-6f, R, coded, true, V, K, full, ch, st, xn) : exact(R); });
      const float b = us([&] { chain(R, c, false); });
      const float s = us([&] { normed(R); cert4_scan(c, xn, R, vocab0, in, true, st); });
      rows(R, 3);
      const float n = us([&] { chain(R, c, false); });
      std::printf("time %2d rows: the full head %.0f us, certified %.0f (to the threshold %.0f); a step it does not serve %.0f\n", R, a, b, s, n);
    }
  }
  std::printf("cert4_test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
