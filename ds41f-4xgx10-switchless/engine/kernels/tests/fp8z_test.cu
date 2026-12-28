// The packed 8-bit weights (kernels/fp8z.h) on one GPU: every byte of a matrix comes back, for weights as a model has them, for random bytes (variable parts of more than 32
// words), for one value and for zeros; the products are gemv_fp8_rows's bit for bit, 1 to 16 rows, one and two matrices a call. Control: one wrong bit in a variable part
// must be seen by both. DSK_FP8Z_AHEAD=2, 3, 4: each once.   fp8z_test [--time]
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/fp8z.h"

using bf16 = __nv_bfloat16;
namespace {
int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what);
}
template <class T>
T* dev(size_t n) {
  T* p;
  if (!n) die("fp8z_test: an array of nothing");  // it has no address to read
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
std::vector<uint8_t> host(const void* p, size_t n) {
  std::vector<uint8_t> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
  return h;
}
uint8_t e4m3(float f) {  // near enough for a test's weights
  const uint8_t s = f < 0 ? 0x80 : 0;
  f = std::fabs(f);
  if (f < 0x1p-10f) return s;
  int e;
  const float m = std::frexp(f, &e);  // f = m 2^e, m in [0.5, 1)
  const int x = e - 1 + 7;
  if (x < 1) return s | (uint8_t)std::lround(f * 0x1p9f);
  const int v = (x << 3) + (int)std::lround((2 * m - 1) * 8);
  return s | (uint8_t)std::min(v, 0x7E);
}
struct Mat {
  int N, K;
  uint8_t *W, *S;
  dsk::Fp8z z;
  dsk::Fp8zPlan p;
};
enum Kind { kModel, kBytes, kOne, kZero };
const char* const kName[] = {"model-like", "random bytes", "one value", "zeros"};
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // what passed before an abort is seen
  const bool timing = argc > 1 && !std::strcmp(argv[1], "--time");
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  std::mt19937 g(3);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto make = [&](int N, int K, Kind kind) {
    std::vector<uint8_t> w((size_t)N * K), s((size_t)((N + 31) / 32) * (K / 32));  // a last group of fewer than 32 rows has its scales too
    std::vector<float> spread(K / 32);
    for (float& f : spread) f = std::exp(0.4f * nd(g));
    for (size_t i = 0; i < w.size(); ++i) w[i] = kind == kModel ? e4m3(0.9f * spread[(i / 512 * 64 + i % 64) % K / 32] * nd(g)) : kind == kBytes ? (uint8_t)g() : kind == kOne ? 0xB5 : 0;
    for (auto& e : s) e = (uint8_t)(118 + g() % 4);
    Mat m{N, K, dev<uint8_t>(w.size()), dev<uint8_t>(s.size()), {}, {}};
    CUDA_CHECK(cudaMemcpy(m.W, w.data(), w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.S, s.data(), s.size(), cudaMemcpyHostToDevice));
    m.p = dsk::fp8z_plan(m.W, N, K, st);
    m.z = dsk::fp8z_write(m.p, m.W, dev<uint8_t>(m.p.bytes), dev<uint32_t>(m.p.table.size()), st);
    return m;
  };
  char what[200];
  uint8_t *xq = dev<uint8_t>(16 * 4096), *xs = dev<uint8_t>(16 * 128);
  {
    std::vector<uint8_t> a(16 * 4096), s(16 * 128);
    for (auto& e : a) do e = (uint8_t)g(); while ((e & 0x7F) == 0x7F);
    for (auto& e : s) e = (uint8_t)(120 + g() % 5);
    CUDA_CHECK(cudaMemcpy(xq, a.data(), a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(xs, s.data(), s.size(), cudaMemcpyHostToDevice));
  }
  bf16 *y0 = dev<bf16>(16 * 12288), *y1 = dev<bf16>(16 * 12288);
  auto same = [&](const std::vector<const Mat*>& ms, int M, int wk) {
    dsk::Fp8Seg a[2];
    dsk::Fp8zSeg b[2];
    size_t out = 0;
    int n = 0;
    for (const Mat* m : ms) a[n] = {m->W, m->S, y0 + out, m->N}, b[n++] = {m->z, m->S, y1 + out, m->N}, out += (size_t)M * m->N;
    dsk::GemvCfg c{1, 1, wk};
    c.tiled = true, c.rs = 8;
    CUDA_CHECK(cudaMemsetAsync(y0, 0x11, out * 2, st));
    CUDA_CHECK(cudaMemsetAsync(y1, 0x22, out * 2, st));
    dsk::gemv_fp8_rows(xq, xs, M, a, n, ms[0]->K, c, st);
    dsk::gemv_fp8z(xq, xs, M, b, n, ms[0]->K, c, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    return host(y0, out * 2) == host(y1, out * 2);
  };
  for (const Kind kind : {kModel, kBytes, kOne, kZero})
    for (const auto& [N, K, wk] : {std::tuple{8192, 1280, 8}, {5120, 2048, 16}, {4096, 1280, 8}, {576, 3584, 7}, {8, 128, 2}}) {
      Mat m = make(N, K, kind);
      uint8_t* back = dev<uint8_t>((size_t)N * K);
      CUDA_CHECK(cudaMemset(back, 0xAA, (size_t)N * K));
      dsk::fp8z_unpack(m.z, N, K, back, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::snprintf(what, sizeof what, "%s, %d x %d: the bytes back", kName[kind], N, K);
      check(host(back, (size_t)N * K) == host(m.W, (size_t)N * K) && dsk::fp8z_check(m.z, m.W, N, K, st) == 0, what);
      if (N >= 4096) std::printf("%s, %d x %d: %.2f bits a weight\n", kName[kind], N, K, 8. * (double)(m.p.bytes + m.p.table.size() * 4) / ((double)N * K));
      if (kind == kBytes) continue;  // NaN codes among them: products of no use
      for (const int M : {1, 2, 5, 8, 9, 16}) {
        std::snprintf(what, sizeof what, "%s, %d x %d, %d rows: the products", kName[kind], N, K, M);
        check(same({&m}, M, wk), what);
      }
    }
  {
    const Mat a = make(8192, 1280, kModel), b = make(4096, 1280, kModel);
    for (const int M : {1, 7, 16}) {
      std::snprintf(what, sizeof what, "two matrices, %d rows: the products", M);
      check(same({&a, &b}, M, 8), what);
    }
    // control: bit 0 of the first variable word of row tile 100 the other way round (a b1 bit: the exponent of a weight of rank 2 or 3)
    uint8_t* w = const_cast<uint8_t*>(a.z.data) + a.z.tail + (size_t)a.p.table[100 * 8] * 4;
    uint8_t v = host(w, 1)[0] ^ 1;
    CUDA_CHECK(cudaMemcpy(w, &v, 1, cudaMemcpyHostToDevice));
    uint8_t* back = dev<uint8_t>((size_t)8192 * 1280);
    dsk::fp8z_unpack(a.z, 8192, 1280, back, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    check(host(back, (size_t)8192 * 1280) != host(a.W, (size_t)8192 * 1280), "control: a wrong bit is seen in the bytes");
    check(dsk::fp8z_check(a.z, a.W, 8192, 1280, st) > 0, "control: a wrong bit is seen by the check");
    check(!same({&a}, 16, 8), "control: a wrong bit is seen in the products");
  }
  if (timing) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (const auto& [N, K, wk] : {std::tuple{8192, 1280, 8}, {5120, 2048, 16}}) {
      std::vector<Mat> ms;
      for (int i = 0; i < 8; ++i) ms.push_back(make(N, K, kModel));  // 84 MB: more than the L2 holds
      for (const int M : {1, 2, 4, 8, 16}) {
        float us[2];
        for (int p = 0; p < 2; ++p) {
          auto pass = [&] {
            for (auto& m : ms) {
              dsk::GemvCfg c{1, 1, wk};
              c.tiled = true, c.rs = 8;
              const dsk::Fp8Seg a{m.W, m.S, y0, N};
              const dsk::Fp8zSeg b{m.z, m.S, y1, N};
              p ? dsk::gemv_fp8z(xq, xs, M, &b, 1, K, c, st) : dsk::gemv_fp8_rows(xq, xs, M, &a, 1, K, c, st);
            }
          };
          pass();
          CUDA_CHECK(cudaEventRecord(e0, st));
          for (int r = 0; r < 25; ++r) pass();
          CUDA_CHECK(cudaEventRecord(e1, st));
          CUDA_CHECK(cudaEventSynchronize(e1));
          CUDA_CHECK(cudaEventElapsedTime(&us[p], e0, e1));
          us[p] *= 1e3f / (25 * 8);
        }
        std::printf("time %d x %d, %2d rows: %.1f us, packed %.1f\n", N, K, M, us[0], us[1]);
      }
    }
  }
  std::printf("fp8z_test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
