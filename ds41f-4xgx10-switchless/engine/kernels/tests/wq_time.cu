// The FP8 projections in every form: us a call, the bits of
// 8-row calls, two wrong orders of the sums
//   wq_time [ROWS,ROWS,.. [SITE]]
//   wq_time fills ROWS SITE   (gemv_fills.sh)
// up to 16 rows: the time a call adds behind k_front
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"
#include "model/exact_rule.h"

namespace {

constexpr int kSets = 6, kR = dsk::kWideRows;
__global__ void k_noise(uint32_t* p, size_t n, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 31, x *= 0xBF58476D1CE4E5B9ull, x ^= x >> 29;
    p[i] = ((uint32_t)(x >> 16) & mask) + add;
  }
}
// each run's second half = its first ^ flip
__global__ void k_mirror(uint32_t* p, size_t n, size_t run, uint32_t flip) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (i % run >= run / 2) p[i] = p[i - run / 2] ^ flip;
}
__global__ void k_touch(const uint4* p, size_t n, uint32_t* out) {
  uint32_t a = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a ^= __ldcg(p + i).x;
  if (a == 0x12345678u) *out = a;
}
// the exchange in front of a call: the next kernel may start
constexpr uint32_t kFrontNs = 30000;
__global__ void k_front(uint32_t ns) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint64_t t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  while (t - t0 < ns);
}
uint8_t* noise(size_t bytes, uint32_t mask, uint32_t add) {
  uint8_t* p;
  CUDA_CHECK(cudaMalloc(&p, (bytes + 255) & ~(size_t)255));
  k_noise<<<4096, 256>>>(reinterpret_cast<uint32_t*>(p), (bytes + 3) / 4, mask, add);
  CUDA_CHECK(cudaGetLastError());
  return p;
}
void mirror(uint8_t* p, size_t bytes, size_t run, uint32_t flip) {
  k_mirror<<<4096, 256>>>(reinterpret_cast<uint32_t*>(p), bytes / 4, run / 4, flip);
  CUDA_CHECK(cudaGetLastError());
}

struct Site {
  const char* name;
  int K, wk, n, N[2], id;  // exact_rule.h's site
  bool norm;               // up to 16 rows with the RMSNorm in front
  bool live;               // the drafter's (gemv_fp8_rows_live)
};
namespace ex = model::exact;
const Site kSites[] = {{"wq_b", 1280, 8, 1, {8192, 0}, ex::kRsWqb, true, false},
                       {"wq_b+ix", 1280, 8, 2, {8192, 4096}, ex::kRsWqbIx, true, false},
                       {"wo_b", 2048, 16, 1, {5120, 0}, ex::kRsWob, false, false},
                       {"wq_a+wkv", 5120, 8, 2, {320, 128}, ex::kRsWqaWkv, true, false},
                       {"engram", 6144, 8, 1, {6400, 0}, ex::kRsEngram, false, false},
                       {"main_proj", 15360, 16, 1, {1280, 0}, -1, false, true},
                       {"mtp_wkv", 5120, 8, 2, {256, 128}, -1, false, true}};
constexpr float kEps = 1e-6f;

// ex::Fp8Form, then: the norm in the kernel, a room of 48 and
// 96 rows, 8 rows a call
enum { kFused = ex::kShared + 1, kLive48, kLive96, kEights };
const char* const kNames[] = {"row-group", "pairs", "w4", "w8", "w16", "split", "shared", "fused", "live48", "live96"};
int engine_form(const Site& s, int M) {
  if (s.live) return kLive96;
  if (M > dsk::kMaxRows) return ex::fp8_form(2, s.id, M);
  if (M > 1 && s.id == ex::kRsWqbIx) return ex::kSerial16;
  if (s.id == ex::kRsWob || (M > 1 && s.id == ex::kRsWqb)) return ex::kSerial8;
  return s.norm && M <= dsk::kLowRows && (M > 1 || s.id != ex::kRsWqaWkv) ? (int)kFused : ex::kRowGroup;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const bool count = argc > 1 && !std::strcmp(argv[1], "fills");
  if (count && argc != 4) die("wq_time fills ROWS SITE");
  const char *list = argc > 1 + count ? argv[1 + count] : "1,2,3,4,5,6,8,10,12,14,16,17,20,24,28,32,40,48,56,64,65,80,81,96,97,112,113,128", *only = argc > 2 + count ? argv[2 + count] : nullptr;
  std::vector<int> rows;
  for (const char* p = list; p; p = std::strchr(p, ',')) rows.push_back(std::atoi(p += *p == ','));
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  uint32_t* sink;
  CUDA_CHECK(cudaMalloc(&sink, 4));
  uint8_t* evict = noise((size_t)64 << 20, 0, 0);
  int fails = 0, done = 0;
  auto elapsed = [&](bool front, auto&& run) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaEventRecord(e0, st));
    if (front) dsk::launch_pdl(k_front, dim3(40), dim3(256), 0, st, true, kFrontNs);
    run();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return 1e3 * ms;
  };
  std::vector<double> alone;
  for (int i = 0; i < 25; ++i) alone.push_back(elapsed(true, [] {}));
  std::sort(alone.begin(), alone.end());
  const double front_us = alone[12];
  for (const Site& s : kSites) {
    if (only && std::strcmp(only, s.name)) continue;
    const size_t N = s.N[0] + s.N[1], wb = N * s.K, sb = N / 32 * (s.K / 32);
    uint8_t *W = noise(wb * kSets, 0xBFBFBFBFu, 0), *S = noise(sb * kSets, 0x0F0F0F0Fu, 0x70707070u);
    uint8_t *xq = noise((size_t)kR * s.K, 0xBFBFBFBFu, 0), *xs = noise((size_t)kR * s.K / 32, 0x0F0F0F0Fu, 0x70707070u);
    // every second set cancels to rounding
    mirror(xq, (size_t)kR * s.K, s.K, 0), mirror(xs, (size_t)kR * s.K / 32, s.K / 32, 0);
    for (int set = 1; set < kSets; set += 2) mirror(W + wb * set, wb, (size_t)8 * s.K, 0x80808080u), mirror(S + sb * set, sb, s.K / 32, 0);
    uint8_t *at = noise(dsk::atile_bytes(s.K, 8), 0, 0), *sc = noise(dsk::atile_scale_bytes(s.K), 0, 0);
    auto *x = reinterpret_cast<__nv_bfloat16*>(noise((size_t)dsk::kMaxRows * s.K * 2, 0x80FF80FFu, 0x3F003F00u)), *nw = reinterpret_cast<__nv_bfloat16*>(noise((size_t)s.K * 2, 0x007F007Fu, 0x3F803F80u)),
         *ny = reinterpret_cast<__nv_bfloat16*>(noise((size_t)dsk::kMaxRows * s.K * 2, 0, 0));
    uint8_t *nq = noise((size_t)dsk::kMaxRows * s.K, 0, 0), *ns = noise((size_t)dsk::kMaxRows * s.K / 32, 0, 0);
    mirror(reinterpret_cast<uint8_t*>(x), (size_t)dsk::kMaxRows * s.K * 2, (size_t)s.K * 2, 0), mirror(reinterpret_cast<uint8_t*>(nw), (size_t)s.K * 2, (size_t)s.K * 2, 0);
    const size_t yb = (size_t)kR * N * 2;
    __nv_bfloat16* y[2];
    for (auto& p : y) p = reinterpret_cast<__nv_bfloat16*>(noise(yb, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto segs = [&](dsk::Fp8Seg (&seg)[2], int set, __nv_bfloat16* out) {
      seg[0] = {W + wb * set, S + sb * set, out, s.N[0]};
      seg[1] = {W + wb * set + (size_t)s.N[0] * s.K, S + sb * set + (size_t)s.N[0] / 32 * (s.K / 32), out + (size_t)kR * s.N[0], s.N[1]};
    };
    auto config = [&](int form) {
      dsk::GemvCfg c{1, 1, s.wk};
      c.tiled = true;
      if (form <= ex::kShared) ex::use_form(c, (ex::Fp8Form)form);
      return c;
    };
    int* rows_n = reinterpret_cast<int*>(noise(4, 0, 0));
    auto call = [&](int M, int form, int set, __nv_bfloat16* out, int ctl = 0) {
      dsk::Fp8Seg seg[2];
      segs(seg, set, out);
      const dsk::GemvCfg c = config(form);
      const bool norm = s.norm && M <= dsk::kMaxRows;
      if (form == kLive48 || form == kLive96) return dsk::gemv_fp8_rows_live(xq, xs, form == kLive48 ? 48 : 96, seg, s.n, s.K, c, rows_n, st);
      if (form == kFused) return dsk::gemv_fp8_norm(x, nw, kEps, M, seg, s.n, s.K, c, st);
      if (form == kEights) {
        for (int r0 = 0; r0 < M; r0 += dsk::kLowRows) {
          dsk::Fp8Seg s8[2] = {seg[0], seg[1]};
          const int m = std::min(dsk::kLowRows, M - r0);
          for (int g = 0; g < s.n; ++g) s8[g].y += (size_t)r0 * s.N[g];
          if (norm) dsk::gemv_fp8_norm(x + (size_t)r0 * s.K, nw, kEps, m, s8, s.n, s.K, c, st);
          else dsk::gemv_fp8_multi(xq + (size_t)r0 * s.K, xs + (size_t)r0 * (s.K / 32), m, s8, s.n, s.K, c, st);
        }
        return;
      }
      if (norm) dsk::rmsnorm(x, nw, M, s.K, kEps, ny, nq, ns, st, 32 * s.wk);
      const uint8_t *q = norm ? nq : xq, *qs = norm ? ns : xs;
      if (ctl) dsk::atile_fp8(q, qs, M, s.K, at, sc, true, st), dsk::gemv_fp8_rs(at, sc, M, seg, s.n, s.K, c, st, ctl);
      else dsk::gemv_fp8_rows(q, qs, M, seg, s.n, s.K, c, st);
    };
    auto behind = [&](int M) {
      k_touch<<<4096, 256, 0, st>>>(reinterpret_cast<const uint4*>(evict), ((size_t)64 << 20) / 16, sink);
      for (const auto& [p, n] : {std::pair(xq, (size_t)M * s.K), std::pair(xs, (size_t)M * s.K / 32), std::pair(reinterpret_cast<uint8_t*>(x), (size_t)std::min(M, dsk::kMaxRows) * s.K * 2)}) k_touch<<<256, 256, 0, st>>>(reinterpret_cast<const uint4*>(p), n / 16, sink);
      CUDA_CHECK(cudaStreamSynchronize(st));
    };
    auto differ = [&](int M, int form, int ctl) {
      size_t d = 0;
      std::vector<uint16_t> h[2] = {std::vector<uint16_t>(yb / 2), std::vector<uint16_t>(yb / 2)};
      for (int set = 0; set < kSets; ++set) {
        for (int i = 0; i < 2; ++i) {
          CUDA_CHECK(cudaMemsetAsync(y[i], 0xFF, yb, st));
          call(M, i ? form : kEights, set, y[i], i ? ctl : 0);
          CUDA_CHECK(cudaStreamSynchronize(st));
          CUDA_CHECK(cudaMemcpy(h[i].data(), y[i], yb, cudaMemcpyDeviceToHost));
        }
        for (int g = 0; g < s.n; ++g)
          for (size_t k = 0, b = g ? (size_t)kR * s.N[0] : 0; k < (size_t)kR * s.N[g]; ++k)
            d += (form == kLive48 || form == kLive96) && k >= (size_t)M * s.N[g] && k < (size_t)(M + 15) / 16 * 16 * s.N[g] ? h[1][b + k] != 0 : h[0][b + k] != h[1][b + k];  // a row that is not there: 0
      }
      return d;
    };
    for (const int M : rows) {
      if (M < 1 || M > kR || (count && !s.live && M <= dsk::kMaxRows) || (s.live && M > 96)) continue;
      ++done;
      CUDA_CHECK(cudaMemcpy(rows_n, &M, 4, cudaMemcpyHostToDevice));
      if (count) {
        const int form = engine_form(s, M);
        for (int set = 0; set < kSets; ++set) behind(M), call(M, form, set, y[0]);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::printf("%s, %d rows, %s: %d calls, each needs %zu KB\n", s.name, M, kNames[form], kSets, (wb + sb) / 1000);
        continue;
      }
      std::printf("%-9s rows %3d:", s.name, M);
      int best[2] = {0, 0};
      double least[2] = {1e30, 1e30};
      for (int form = 0; form < kEights; ++form) {
        if (s.live ? form && (form < kLive48 || (form == kLive48 && M > 48)) : form > kFused) continue;
        if ((form == kFused && (!s.norm || M > dsk::kMaxRows)) || (form == ex::kShared && M <= 3 * dsk::kMaxRows) || (form == ex::kSplit && M <= dsk::kMaxRows) || (form == ex::kPairs && s.wk > 8)) continue;
        double us[2];
        for (int hot = 0; hot < 2; ++hot) {
          std::vector<double> t;
          for (int i = 0; i < 4 * kSets; ++i) {
            const int set = i % kSets;
            behind(M);
            if (hot) k_touch<<<1024, 256, 0, st>>>(reinterpret_cast<const uint4*>(W + wb * set), wb / 16, sink);
            const bool front = M <= dsk::kMaxRows && !s.live;
            t.push_back(elapsed(front, [&] { call(M, form, set, y[0]); }) - (front ? front_us : 0));
          }
          std::sort(t.begin(), t.end()), us[hot] = t[t.size() / 2];
          if (us[hot] < least[hot]) least[hot] = us[hot], best[hot] = form;
        }
        const size_t d = differ(M, form, 0);
        fails += d > 0;
        std::printf("  %s %.1f / %.1f", kNames[form], us[0], us[1]);
        if (d) std::printf(" DIFFERENT BITS (%zu)", d);
      }
      std::printf("\n                   fastest %s / %s, the engine runs %s", kNames[best[0]], kNames[best[1]], kNames[engine_form(s, M)]);
      if (M > dsk::kMaxRows && !s.live) {
        std::printf("; wrong orders change");
        for (const int form : {ex::kSerial16, ex::kSplit, ex::kShared})
          for (const int ctl : {1, 2}) {  // each slice ends a step later; the slices reversed
            if (form == ex::kShared && M <= 3 * dsk::kMaxRows) continue;
            const size_t d = differ(M, form, ctl);
            fails += !d;
            std::printf(" %zu%s", d, d ? "" : " (MUST)");
          }
        std::printf(" outputs");
      }
      std::printf("\n");
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (void* p : {(void*)W, (void*)S, (void*)xq, (void*)xs, (void*)at, (void*)sc, (void*)y[0], (void*)y[1], (void*)x, (void*)nw, (void*)ny, (void*)nq, (void*)ns, (void*)rows_n}) CUDA_CHECK(cudaFree(p));
  }
  if (!done) die("wq_time: no such rows or site");
  if (!count) std::printf("wq_time: behind other data / behind the weights, us a call; %d failures\n", fails);
  return fails ? 1 : 0;
}
