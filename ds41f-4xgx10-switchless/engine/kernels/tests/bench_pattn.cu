// Per-rank timing of the prefill attention-side kernels (prefill_attn.h) against engine/attn's
// decode-shaped kernels, on synthetic state: a chunk of R rows ending at a context of ctx tokens, 16 heads
// (TP=4). Every timed replay is a CUDA graph launched after an L2 flush (median of N), as attn's bench.
//   bench_pattn [--rows R] [--iters N] [--only attn|index|comp|mhc|mhcr|mhcs|dec|layer] [--ref] [--kmax 0,512]
//               [--batch 64,128] [--gemm-ms G] [--deepselect] [--late] ctx...
// --deepselect also times the Full layer's top-512 with DeepSelect (index_deepselect(1)) beside each batch's time.
// --late (needs cmake -DDSK_PATTN_LATE=ON) also times sparse_attn_p with the early fp4 key load off (kEarlyFp4 = false,
// pattn_late.h) beside each sparse_attn_p time, alternately: sparse_attn_p, off, sparse_attn_p, off (four medians), so
// neither is favoured by the clock state.
// --ref also times engine/attn's kernels on the same state. Without --only (or with layer) it ends with the
// per-layer sums by layer type for each context and the chunk's projected prefill rate with G ms of GEMMs
// per layer (default 15.22, kernels/README.md at M = 4096), then CED's decoder replay (docs/ced.md: the
// 128-row chunk through layers 20-39, attention side) at each context.
#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "attn/attn.h"
#include "attn/tests/testutil.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "kernels/tests/pattn_late.h"

using namespace attn_test;

namespace {

bool g_ds = false;                 // --deepselect
std::map<std::string, float> g_t;  // results by name, for the per-layer sums
std::string key(const char* what, int a, int b = -1) {
  return std::string(what) + "/" + std::to_string(a) + (b >= 0 ? "/" + std::to_string(b) : "");
}

__device__ __forceinline__ uint32_t hash32(uint64_t i, uint32_t seed) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)seed * 0xD1B54A32D192ED03ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return (uint32_t)(x >> 16);
}
__global__ void fill_u8(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)((hash32(i, seed) & mask) + add);
}
__global__ void fill_bf16(uint16_t* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
    uint32_t b = __float_as_uint(v);
    p[i] = (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
  }
}
__global__ void fill_f32(float* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
}
// Ascending selections of k = min(kmax, n) of row r's n = (pos+1)/ratio entries, one per stratum of n/k;
// rows r with equal r >> share pick the same offsets (share 0: every row its own, 3: groups of 8 rows).
__global__ void fill_topk(int* top, int rows, int kmax, const int* pos, int ratio, int share, uint32_t seed) {
  int r = blockIdx.x;
  if (r >= rows) return;
  int n = (pos[r] + 1) / ratio, k = min(kmax, n);
  for (int i = threadIdx.x; i < kmax; i += blockDim.x) {
    int v = -1;
    if (i < k) {
      long a = (long)i * n / k, b = (long)(i + 1) * n / k;
      v = (int)(a + hash32((uint64_t)(r >> share) * kmax + i, seed) % (uint32_t)(b - a));
    }
    top[(size_t)r * kmax + i] = v;
  }
}

uint32_t g_seed = 1;
void rnd_u8(Dev<uint8_t>& d, uint32_t mask, uint32_t add) { fill_u8<<<1024, 256>>>(d.p, d.n, g_seed++, mask, add); }
void rnd_bf16(Dev<uint16_t>& d, float scale) { fill_bf16<<<1024, 256>>>(d.p, d.n, g_seed++, scale); }
void rnd_f32(Dev<float>& d, float scale) { fill_f32<<<1024, 256>>>(d.p, d.n, g_seed++, scale); }

struct Timer {
  cudaStream_t s;
  int iters;
  Dev<uint8_t> flush;
  Timer(int it) : iters(it), flush((size_t)256 << 20) { CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  template <class F>
  float us(F&& f) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    f();
    CUDA_CHECK(cudaStreamEndCapture(s, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<float> t;
    for (int i = 0; i < iters + 2; ++i) {
      CUDA_CHECK(cudaMemsetAsync(flush.p, i & 0xff, flush.n, s));
      CUDA_CHECK(cudaEventRecord(a, s));
      CUDA_CHECK(cudaGraphLaunch(ge, s));
      CUDA_CHECK(cudaEventRecord(b, s));
      CUDA_CHECK(cudaEventSynchronize(b));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      if (i >= 2) t.push_back(ms * 1000.f);
    }
    std::sort(t.begin(), t.end());
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
    return t[t.size() / 2];
  }
};

// ---- sparse attention -------------------------------------------------------------------------------
void bench_attn(Timer& T, int R, int ctx, bool ref, const std::vector<int>& kmaxs, bool late) {
  const int cap = ctx / 2 + 64;
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = ctx - R + r;
  Dev<int> pos(ph.data(), R);
  Dev<float2> tab((size_t)(ctx + 16) * 32);
  attn::rope_table_build(tab.p, ctx + 16, true, 0);
  Dev<uint16_t> q((size_t)R * 16 * 512), out((size_t)R * 16 * 512);
  Dev<uint8_t> oq((size_t)R * 16 * 512), os((size_t)R * 16 * 16);
  Dev<uint8_t> wkv((size_t)(R + 128) * 512), wsc((size_t)(R + 128) * 16), ckv((size_t)cap * 256), csc((size_t)cap * 32);
  Dev<float> sink(16);
  Dev<int> topk((size_t)R * 512);
  rnd_bf16(q, 1.0f);
  rnd_u8(wkv, 0x77, 0);
  rnd_u8(wsc, 7, 120);
  rnd_u8(ckv, 0xFF, 0);
  rnd_u8(csc, 0x1F, 0x28);
  rnd_f32(sink, 1.0f);
  attn::Window win{wkv.p, wsc.p, -1, ctx - R - 128};
  const attn::Compressed cc = listed(attn::Compressed{ckv.p, csc.p, cap}, cap);
  for (int share : {0, 3}) {
    fill_topk<<<R, 256>>>(topk.p, R, 512, pos.p, 2, share, 77);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int kmax : kmaxs) {
      if (kmax != 512 && share) continue;
      auto early_fn = [&] { dsk::sparse_attn_p(q.p, pos.p, R, tab.p, win, cc, topk.p, kmax, sink.p, oq.p, os.p, T.s); };
      auto late_fn = [&] {
        dsk::sparse_attn_p_late(q.p, pos.p, R, tab.p, win, cc, topk.p, kmax, sink.p, oq.p, os.p, T.s, 0);
      };
      float t = T.us(early_fn);
      float tl = 0.f, t2 = 0.f, tl2 = 0.f;
      if (late) {
        tl = T.us(late_fn);
        t2 = T.us(early_fn);
        tl2 = T.us(late_fn);
      }
      float tr = !ref ? 0.f : T.us([&] {
        attn::sparse_attn(q.p, pos.p, {}, R, tab.p, win, cc, kmax ? topk.p : nullptr, kmax, sink.p, out.p, 1,
                          attn::AttnScratch{nullptr, nullptr, 0}, T.s);
      });
      if (!share) g_t[key("attn", ctx, kmax)] = t;
      double gflop = 2.0 * 2 * 16 * 512 * (128.0 + kmax) * R * 1e-9;
      std::printf("attn  ctx %6d rows %5d %-10s %-12s %8.1f us  %6.1f TFLOPS", ctx, R, ("window+" + std::to_string(kmax)).c_str(),
                  kmax ? (share ? "topk shared/8" : "topk own") : "", t, gflop / t * 1e3);
      if (ref) std::printf("  | attn::sparse_attn %8.1f us (x%.1f)", tr, tr / t);
      if (late)
        std::printf("  | early fp4 load %.1f, %.1f us; off %.1f, %.1f us (off/early %.3f)", t, t2, tl, tl2,
                    (tl + tl2) / (t + t2));
      std::printf("\n");
    }
  }
}

// ---- a row's 64 heads in one pass (sparse_attn_p64) against four calls of sparse_attn_p: every output bit, then the time ----
int bench_attn64(Timer& T, int R, int ctx) {
  const int cap = ctx / 2 + 64;
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = ctx - R + r;
  Dev<int> pos(ph.data(), R);
  Dev<float2> tab((size_t)(ctx + 16) * 32);
  attn::rope_table_build(tab.p, ctx + 16, true, 0);
  const size_t S = (size_t)R * 16 * 512, S1 = S + 4096;  // the groups of the second form lie further apart than their size
  Dev<uint16_t> q(4 * S1);
  Dev<uint8_t> o4(4 * S1 + 4 * S1 / 32), o1(4 * S1 + 4 * S1 / 32);  // e4m3, then the scales
  uint8_t *const s4 = o4.p + 4 * S1, *const s1 = o1.p + 4 * S1;
  Dev<uint8_t> wkv((size_t)(R + 128) * 512), wsc((size_t)(R + 128) * 16), ckv((size_t)cap * 256), csc((size_t)cap * 32);
  Dev<float> sink(64);
  Dev<int> topk((size_t)R * 512);
  Dev<uint8_t> wide(dsk::sparse_attn_p64_scratch(R));
  rnd_u8(wkv, 0x77, 0), rnd_u8(wsc, 7, 120), rnd_u8(ckv, 0xFF, 0), rnd_u8(csc, 0x1F, 0x28), rnd_f32(sink, 1.0f);
  Dev<uint8_t> wsc2((size_t)(R + 128) * 16);  // a window of small keys: the picks' scores are the ones that move the maximum, and only they send a row back
  rnd_u8(wsc2, 7, 112);
  attn::Window win{wkv.p, wsc.p, -1, ctx - R - 128};
  const attn::Compressed cc = listed(attn::Compressed{ckv.p, csc.p, cap}, cap);
  fill_topk<<<R, 256>>>(topk.p, R, 512, pos.p, 2, 0, 77);
  CUDA_CHECK(cudaDeviceSynchronize());
  int fails = 0;
  size_t once = 0, again = 0;  // rows whose maximum stayed where the first 64 keys put it, and rows done again
  for (const float qs : {0.02f, 0.2f, 1.0f, 8.0f})  // scores that leave the running maximum where the first block put it, and scores that move it in later blocks
    for (const int kmax : {0, 512})
      for (const int rows : {1, 47, 48, 49, 1000, R})
        for (const int lo : {0, ph[0] + rows / 2 - 60}) {
          if (rows > R || lo < 0) continue;
          rnd_bf16(q, qs);
          win.sc = qs == 8.0f && kmax ? wsc2.p : wsc.p;
          CUDA_CHECK(cudaMemset(o4.p, 0xAB, o4.n));
          CUDA_CHECK(cudaMemset(o1.p, 0xAB, o1.n));
          CUDA_CHECK(cudaDeviceSynchronize());  // T.s does not wait for the default stream
          const attn::Rope rope = rows == 47 ? attn::Rope(attn::rope_params(true, 16)) : attn::Rope(tab.p);
          for (int k = 0; k < 4; ++k)
            dsk::sparse_attn_p(q.p + k * S1, pos.p, rows, rope, win, cc, topk.p, kmax, sink.p + 16 * k, o4.p + k * S1, s4 + k * S1 / 32, T.s, lo);
          dsk::sparse_attn_p64(q.p, S1, pos.p, rows, rope, win, cc, topk.p, kmax, sink.p, wide.p, o1.p, s1, T.s, lo);
          CUDA_CHECK(cudaStreamSynchronize(T.s));
          std::vector<uint8_t> h4(o4.n), h1(o1.n);
          CUDA_CHECK(cudaMemcpy(h4.data(), o4.p, o4.n, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(h1.data(), o1.p, o1.n, cudaMemcpyDeviceToHost));
          int redo;
          CUDA_CHECK(cudaMemcpy(&redo, wide.p + ((size_t)rows + 127) * 1024, 4, cudaMemcpyDeviceToHost));
          if (lo == 0) again += redo, once += rows - redo;  // win_lo in the pass: rows without a key are no proof
          size_t d = 0, set = 0, first = 0;
          for (size_t i = 0; i < h4.size(); ++i) {
            if (h4[i] != h1[i] && !d++) first = i;
            set += h4[i] != 0xAB;
          }
          const bool bad = d || set < (size_t)rows * 64 * 512 * 9 / 10;
          if (bad || rows == R)
            std::printf("  bits: q x%.2f window+%d rows %d (%d done again) win_lo %d: %s (%zu of %zu differ, first at group %zu row %zu head %zu dim %zu)\n", qs, kmax, rows, redo, lo,
                        d ? "DIFFER" : set < (size_t)rows * 64 * 512 * 9 / 10 ? "BLIND" : "same", d, set, first / S1, first % S1 / 8192, first % S1 % 8192 / 512,
                        first % 512);
          fails += bad;
        }
  if (!getenv("DSK_ATTN_P32") && (once < 1000 || again < 1000)) std::printf("  BLIND: %zu rows once, %zu again: one of the two kernels was not tested\n", once, again), ++fails;
  win.sc = wsc.p;
  for (const float qs : {0.02f, 1.0f})
  for (const int kmax : {0, 512}) {
    rnd_bf16(q, qs);
    auto four = [&] {
      for (int k = 0; k < 4; ++k) dsk::sparse_attn_p(q.p + k * S1, pos.p, R, tab.p, win, cc, topk.p, kmax, sink.p + 16 * k, o4.p + k * S1, s4 + k * S1 / 32, T.s);
    };
    auto one = [&] { dsk::sparse_attn_p64(q.p, S1, pos.p, R, tab.p, win, cc, topk.p, kmax, sink.p, wide.p, o1.p, s1, T.s); };
    const float a = T.us(four), b = T.us(one), a2 = T.us(four), b2 = T.us(one);
    const double gf = 2.0 * 2 * 64 * 512 * (128.0 + kmax) * R * 1e-9;
    int redo;
    CUDA_CHECK(cudaMemcpy(&redo, wide.p + ((size_t)R + 127) * 1024, 4, cudaMemcpyDeviceToHost));
    std::printf("attn64 ctx %d rows %d (%d done again) window+%d: four calls %.1f, %.1f us (%.1f TFLOPS); one pass %.1f, %.1f us (%.1f TFLOPS): %+.1f %%\n", ctx, R, redo, kmax, a, a2,
                gf / a * 1e3, b, b2, gf / b * 1e3, 100 * ((b + b2) / (a + a2) - 1));
  }
  std::printf("attn64: %s\n", fails ? "FAILED" : "every output has the bits of the four calls");
  return fails;
}

// ---- indexer ----------------------------------------------------------------------------------------
// head weights as index_q_prep makes them: bf16 values times 2^-6
__global__ void fill_w(float* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * 2.0f;
    p[i] = __uint_as_float(__float_as_uint(v) & 0xffff0000u) * 0x1p-6f;
  }
}
// One rank's share of a Full layer's indexer for a chunk of R rows ending at ctx: rows interleaved across
// the 4 ranks (this is the last rank, the longest rows), scores of all compressed positions so far and
// the top-512 per row. Also layer 20's (ratio 1, with the pool) for the decoder's 128 rows split 4 ways.
void bench_index(Timer& T, int R, int ctx, bool ref, const std::vector<int>& batches) {
  for (int which = 0; which < 2; ++which) {
    const int ratio = which ? 1 : 2, rows = which ? 128 / 4 : R / 4, K = 512, KB = 2048;
    const int n = ctx / ratio, cap = n + 64, stride = (n + 255) / 256 * 256;
    const bool pool = which == 1;
    std::vector<int> ph(rows);
    const int span = which ? 128 : R;
    for (int i = 0; i < rows; ++i) ph[i] = ctx - span + 4 * i + 3;
    Dev<int> pos(ph.data(), rows);
    Dev<uint8_t> qq((size_t)rows * 32 * 64), kk((size_t)cap * 64), ksc((size_t)cap * 4), qsc8((size_t)rows * 32 * 4);
    Dev<float> qw((size_t)rows * 32);
    rnd_u8(qq, 0xFF, 0);
    rnd_u8(kk, 0xFF, 0);
    rnd_u8(ksc, 7, 120);
    rnd_u8(qsc8, 7, 122);
    fill_w<<<512, 256>>>(qw.p, qw.n, g_seed++);
    attn::IndexQ q{qq.p, reinterpret_cast<uint32_t*>(qsc8.p), qw.p};
    const attn::IndexKeys ik = listed(attn::IndexKeys{kk.p, ksc.p, cap}, cap);
    Dev<uint16_t> keys((size_t)rows * stride), bkeys((size_t)rows * stride / 8), ky((size_t)rows * K),
        pk((size_t)rows * KB);
    Dev<int> top((size_t)rows * K), pl((size_t)rows * KB);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double gflop = 2.0 * 32 * 128 * rows * ((double)n - span / 2.0 / ratio) * 1e-9;
    const char* nm = which ? "layer 20 (pool), 32 decoder rows" : "Full layer";
    float ts = T.us([&] {
      dsk::index_score_p(q, pos.p, rows, ratio, ik, n, keys.p, stride, pool ? bkeys.p : nullptr, stride / 8, T.s);
    });
    std::printf("index ctx %6d %-34s %5d rows: scores %8.1f us (%5.1f TFLOPS)", ctx, nm, rows, ts, gflop / ts * 1e3);
    if (ref) {
      float tr = T.us([&] {
        attn::index_score(q, pos.p, rows, ratio, ik, attn::IndexScan{}, n, keys.p, stride, pool ? bkeys.p : nullptr,
                          stride / 8, T.s);
      });
      float tt = T.us([&] {
        attn::index_topk(keys.p, stride, pos.p, rows, ratio, attn::IndexScan{}, n, false, K, top.p, ky.p, K, T.s);
        if (pool)
          attn::index_topk(bkeys.p, stride / 8, pos.p, rows, ratio, attn::IndexScan{}, n, true, KB, pl.p, pk.p, KB, T.s);
      });
      std::printf(" | attn::index_score %8.1f us, select from DRAM %8.1f us", tr, tt);
    }
    std::printf("\n");
    for (int b : batches) {
      if (b > rows && b != batches.front()) continue;
      float tb = T.us([&] {
        dsk::index_topk_p(q, pos.p, rows, ratio, ik, n, b, keys.p, stride, K, top.p, ky.p, pool ? bkeys.p : nullptr, KB,
                          pl.p, pk.p, T.s);
      });
      std::printf("index ctx %6d %-34s       scores + top-k in batches of %4d rows: %8.1f us\n", ctx, nm, b, tb);
      if (g_ds && !pool && b <= rows) {  // DeepSelect: the same picks from the same buffer, no scores written
        dsk::index_deepselect(1);
        const float td = T.us([&] {
          dsk::index_topk_p(q, pos.p, rows, ratio, ik, n, b, keys.p, stride, K, top.p, ky.p, nullptr, KB, pl.p, pk.p, T.s);
        });
        dsk::index_deepselect(0);
        std::printf("index ctx %6d %-34s       DeepSelect, room of batches of %4d rows:  %8.1f us (x%.2f)\n", ctx, nm, b, td, tb / td);
      }
      const std::string k = key(which ? "pool" : "index", ctx);
      if (!g_t.count(k) || tb < g_t[k]) g_t[k] = tb;
    }
  }
}

// ---- compressor ------------------------------------------------------------------------------------
// The kv-source layers' compressor for a chunk: ratio 2 (layers 2, 8, 14) and ratio 1 (layer 20), on this
// rank's quarter of the rows (rows split) and on all of them (replicated).
void bench_comp(Timer& T, int R, bool ref) {
  for (int ratio : {2, 1})
    for (int rows : {R / 4, R}) {
      const int p0 = 2 * R, maxpos = p0 + rows + 1, cap = maxpos / ratio + 1;
      Dev<float2> table((size_t)maxpos * 32);
      attn::rope_table_build(table.p, maxpos, true, 0);
      Dev<uint16_t> x((size_t)rows * 5120), wkv(512 * 5120), wgate(512 * 5120), norm(512), wk(128 * 512), knorm(128);
      rnd_bf16(x, 2.0f);
      rnd_bf16(wkv, 0.03f);
      rnd_bf16(wgate, 0.05f);
      rnd_bf16(wk, 0.08f);
      rnd_bf16(norm, 1.0f);
      rnd_bf16(knorm, 1.0f);
      attn::CompressorWeights w{ratio, wkv.p, ratio > 1 ? wgate.p : nullptr, norm.p, wk.p, knorm.p};
      std::vector<int> ph(rows);
      for (int r = 0; r < rows; ++r) ph[r] = p0 + r;
      Dev<int> pos(ph.data(), rows);
      Dev<float> kv((size_t)rows * 512), score((size_t)rows * 512), ck(16 * 512), cs(16 * 512);
      Dev<uint8_t> ckv((size_t)cap * 256), csc((size_t)cap * 32), ik((size_t)cap * 64), isc((size_t)cap * 4);
      const attn::Compressed cc = listed(attn::Compressed{ckv.p, csc.p, cap}, cap);
      const attn::IndexKeys ii = listed(attn::IndexKeys{ik.p, isc.p, cap}, cap);
      CUDA_CHECK(cudaDeviceSynchronize());
      dsk::compressor_project_p(x.p, w, kv.p, score.p, rows, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const float tp = T.us([&] { dsk::compressor_project_p(x.p, w, kv.p, score.p, rows, T.s); });
      const float te = T.us([&] { dsk::compressor_emit_p(kv.p, score.p, pos.p, rows, w, {ck.p, cs.p}, table.p, cc, ii, T.s); });
      const double gflop = 2.0 * rows * 512 * ratio * 5120 * 1e-9;
      std::printf("comp  ratio %d rows %5d: projection %7.1f us (%5.1f TFLOPS), %5d entries %7.1f us", ratio, rows, tp,
                  gflop / tp * 1e3, rows / ratio, te);
      if (ref) {
        const float tpr = T.us([&] { attn::compressor_project(x.p, w, kv.p, score.p, rows, T.s); });
        const float ter = T.us([&] {
          attn::compressor_emit(kv.p, score.p, pos.p, rows, w, {ck.p, cs.p}, table.p, cc, ii, nullptr, 0, T.s);
        });
        std::printf(" | attn: %8.1f + %7.1f us", tpr, ter);
      }
      std::printf("\n");
      g_t[key("comp", ratio, rows)] = tp + te;
    }
}

// A pass's entries made by quarters, each packed and unpacked into a second pool (what the ranks do with prefill_local), against one emit of all rows: the pools and
// the carry, byte for byte; the control must see a pool without one of the pieces.
int bench_comp_local(const std::vector<int>& rowsv) {
  int fails = 0;
  for (int rows : rowsv) {
    const int p0 = 24576, maxpos = p0 + rows + 1, cap = maxpos / 2 + 1, q = rows / 4;
    Dev<float2> table((size_t)maxpos * 32);
    attn::rope_table_build(table.p, maxpos, true, 0);
    Dev<uint16_t> norm(512), wk(128 * 512), knorm(128);
    rnd_bf16(wk, 0.08f), rnd_bf16(norm, 1.0f), rnd_bf16(knorm, 1.0f);
    attn::CompressorWeights w{2, nullptr, nullptr, norm.p, wk.p, knorm.p};
    std::vector<int> ph(rows);
    for (int r = 0; r < rows; ++r) ph[r] = p0 + r;
    Dev<int> pos(ph.data(), rows);
    Dev<float> kv((size_t)rows * 512), score((size_t)rows * 512), ck0(16 * 512), cs0(16 * 512), ck1(16 * 512), cs1(16 * 512);
    rnd_f32(kv, 1.0f), rnd_f32(score, 2.0f);
    const size_t n = cap;
    Dev<uint8_t> kv0(n * 256), sc0(n * 32), ik0(n * 64), is0(n * 4), kv1(n * 256), sc1(n * 32), ik1(n * 64), is1(n * 4), piece(n * attn::kCompEntryBytes);
    for (auto* d : {&kv0, &sc0, &ik0, &is0, &kv1, &sc1, &ik1, &is1}) CUDA_CHECK(cudaMemset(d->p, 0x5A, d->n));
    const attn::Compressed c0 = listed(attn::Compressed{kv0.p, sc0.p, cap}, cap), c1 = listed(attn::Compressed{kv1.p, sc1.p, cap}, cap);
    const attn::IndexKeys i0 = listed(attn::IndexKeys{ik0.p, is0.p, cap}, cap), i1 = listed(attn::IndexKeys{ik1.p, is1.p, cap}, cap);
    CUDA_CHECK(cudaDeviceSynchronize());
    attn::compressor_emit(kv.p, score.p, pos.p, rows, w, {ck0.p, cs0.p}, table.p, c0, i0, nullptr, 0, 0);
    auto diff = [&](const void* p, const void* r, size_t b) {
      std::vector<uint8_t> u(b), v(b);
      CUDA_CHECK(cudaMemcpy(u.data(), p, b, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(v.data(), r, b, cudaMemcpyDeviceToHost));
      size_t d = 0;
      for (size_t i = 0; i < b; ++i) d += u[i] != v[i];
      return d;
    };
    auto all = [&] { return diff(kv0.p, kv1.p, n * 256) + diff(sc0.p, sc1.p, n * 32) + diff(ik0.p, ik1.p, n * 64) + diff(is0.p, is1.p, n * 4); };
    size_t control = 0;
    for (int k = 0; k < 4; ++k) {
      Dev<uint8_t> tk(n * 256), ts(n * 32), ti(n * 64), tz(n * 4);  // this rank's own pool
      Dev<float> a(16 * 512), b(16 * 512);
      const attn::Compressed ct = listed(attn::Compressed{tk.p, ts.p, cap}, cap);
      const attn::IndexKeys it = listed(attn::IndexKeys{ti.p, tz.p, cap}, cap);
      attn::compressor_emit(kv.p + (size_t)k * q * 512, score.p + (size_t)k * q * 512, pos.p + k * q, q, w, {a.p, b.p}, table.p, ct, it, nullptr, 0, 0);
      attn::compressor_piece(ct, it, (uint32_t)(p0 + k * q) / 2, q / 2, piece.p, true, 0);
      if (k == 3) control = all();
      attn::compressor_piece(c1, i1, (uint32_t)(p0 + k * q) / 2, q / 2, piece.p, false, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    attn::compressor_carry(kv.p + (size_t)(rows - 16) * 512, score.p + (size_t)(rows - 16) * 512, pos.p + rows - 16, 16, {ck1.p, cs1.p}, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t d = all(), dc = diff(ck0.p, ck1.p, 16 * 512 * 4) + diff(cs0.p, cs1.p, 16 * 512 * 4);
    fails += d || dc || !control;
    std::printf("comploc rows %5d: %zu bytes of the pools differ, %zu of the carry (control, a piece missing: %zu)  %s\n", rows, d, dc, control, d || dc || !control ? "FAILED" : "ok");
  }
  return fails ? 1 : 0;
}

// ---- mHC --------------------------------------------------------------------------------------------
// One sublayer boundary (hc_post, projection + Sinkhorn, hc_pre + norm, act_quant) on this rank's quarter
// of the rows and on all of them.
void bench_mhc(Timer& T, const std::vector<int>& rowsv, bool ref) {
  Dev<float> fn(24 * 20480), scale(3), base(24);
  rnd_f32(fn, 0.01f);
  rnd_f32(scale, 0.5f);
  rnd_f32(base, 1.0f);
  Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
  dsk::hc_fn_parts(fn.p, parts.p, 0);
  for (int rows : rowsv) {
    Dev<uint16_t> x((size_t)rows * 20480), y((size_t)rows * 20480), sub((size_t)rows * 5120), xo((size_t)rows * 5120),
        nw(5120);
    Dev<uint8_t> xq((size_t)rows * 5120), xs((size_t)rows * 160);
    Dev<float> pre(rows * 4), post(rows * 4), comb(rows * 16), po(rows * 4), qo(rows * 4), co(rows * 16);
    rnd_bf16(x, 4.0f);
    rnd_bf16(sub, 1.0f);
    rnd_bf16(nw, 1.0f);
    rnd_f32(pre, 0.5f);
    rnd_f32(post, 1.0f);
    rnd_f32(comb, 0.5f);
    CUDA_CHECK(cudaDeviceSynchronize());
    dsk::HcBoundary a;
    a.sub = sub.p, a.res = x.p, a.pre = pre.p, a.post = post.p, a.comb = comb.p, a.fn_parts = parts.p;
    a.scale = scale.p, a.base = base.p, a.norm_w = nw.p, a.y = y.p, a.x_out = xo.p, a.xq = xq.p, a.xs = xs.p;
    a.pre_out = po.p, a.post_out = qo.p, a.comb_out = co.p;
    const float tq = T.us([&] { dsk::hc_boundary_p(a, rows, T.s); });
    dsk::HcBoundary b = a;
    b.xq = b.xs = nullptr;
    const float tb = T.us([&] { dsk::hc_boundary_p(b, rows, T.s); });
    b.y = nullptr;  // CED: layer 20's projection of the rows before the replay needs x only
    const float tn = T.us([&] { dsk::hc_boundary_p(b, rows, T.s); });
    const double mb = rows * (10240.0 + 2 * 40960 + 10240 + 5280) * 1e-6;
    std::printf("mhc   rows %5d: boundary %7.1f us (%5.0f GB/s), without act_quant %7.1f us, nor y %7.1f us", rows, tq,
                mb / tq * 1e3, tb, tn);
    g_t[key("mhc_x", rows)] = tn;
    if (ref) {
      Dev<float> chunks((size_t)attn::hc_chunks(0, 20480) * rows * 25), part(rows * 25);
      const float tr = T.us([&] {
        attn::hc_post(sub.p, x.p, post.p, comb.p, rows, y.p, T.s);
        attn::hc_partial(y.p, rows, fn.p, 0, 20480, chunks.p, part.p, T.s);
        attn::hc_finish(part.p, rows, scale.p, base.p, po.p, qo.p, co.p, T.s);
        attn::hc_pre(y.p, pre.p, rows, nw.p, xo.p, nullptr, T.s);
        dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(xo.p), rows, 5120, xq.p, xs.p, T.s);
      });
      std::printf(" | attn's kernels %8.1f us", tr);
      g_t[key("mhc_attn", rows)] = tr;
    }
    std::printf("\n");
    g_t[key("mhc", rows)] = tq;
  }
}

// hc_boundary_p's rows per CTA and L2 prefetch distance (hc_boundary_tuning) on a whole boundary (hc_post,
// y, act_quant, the projection), cold L2 as every boundary has its own hc_fn: us per variant and rows
void bench_mhc_rows(Timer& T, const std::vector<int>& rowsv) {
  Dev<float> fn(24 * 20480), scale(3), base(24);
  rnd_f32(fn, 0.01f);
  rnd_f32(scale, 0.5f);
  rnd_f32(base, 1.0f);
  Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
  dsk::hc_fn_parts(fn.p, parts.p, 0);
  const int Rs[] = {32, 16, 8, 4}, pfs[] = {0, 2, 4, 8};
  std::printf("mhc boundary by rows per CTA R and L2 prefetch distance pf (blocks), us:\n   rows");
  for (int R : Rs)
    for (int pf : pfs) std::printf("  R%-2d pf%d", R, pf);
  std::printf("\n");
  for (int rows : rowsv) {
    Dev<uint16_t> x((size_t)rows * 20480), y((size_t)rows * 20480), sub((size_t)rows * 5120), xo((size_t)rows * 5120),
        nw(5120);
    Dev<uint8_t> xq((size_t)rows * 5120), xs((size_t)rows * 160);
    Dev<float> pre(rows * 4), post(rows * 4), comb(rows * 16), po(rows * 4), qo(rows * 4), co(rows * 16);
    rnd_bf16(x, 4.0f);
    rnd_bf16(sub, 1.0f);
    rnd_bf16(nw, 1.0f);
    rnd_f32(pre, 0.5f);
    rnd_f32(post, 1.0f);
    rnd_f32(comb, 0.5f);
    CUDA_CHECK(cudaDeviceSynchronize());
    dsk::HcBoundary a;
    a.sub = sub.p, a.res = x.p, a.pre = pre.p, a.post = post.p, a.comb = comb.p, a.fn_parts = parts.p;
    a.scale = scale.p, a.base = base.p, a.norm_w = nw.p, a.y = y.p, a.x_out = xo.p, a.xq = xq.p, a.xs = xs.p;
    a.pre_out = po.p, a.post_out = qo.p, a.comb_out = co.p;
    std::printf("  %5d", rows);
    for (int R : Rs)
      for (int pf : pfs) {
        dsk::hc_boundary_tuning(R, pf);
        std::printf(" %8.1f", T.us([&] { dsk::hc_boundary_p(a, rows, T.s); }));
        std::fflush(stdout);
      }
    std::printf("\n");
  }
  dsk::hc_boundary_tuning(0, -1);
}

// A layer's two boundaries: the attention's writing the stream and the experts' reading it, against the attention's without and the experts' with sub0, in place
// (y = res, the mixes over post0 / comb0): every output bit for bit, and the times.
// B, ahead: hc_boundary_tuning's (0, -1: hc_form's)
int bench_mhc_skip(Timer& T, const std::vector<int>& rowsv, int B, int ahead) {
  const std::string form = B ? "blocks of " + std::to_string(B) + " rows, " + std::to_string(ahead) + " ahead" : "by hc_form";
  Dev<float> fn(24 * 20480), scale(3), base(24);
  rnd_f32(fn, 0.01f), rnd_f32(scale, 0.5f), rnd_f32(base, 1.0f);
  Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
  dsk::hc_fn_parts(fn.p, parts.p, 0);
  int fails = 0;
  for (int rows : rowsv) {
    const size_t R = rows;
    Dev<uint16_t> x(R * 20480), x2(R * 20480), mid(R * 20480), y(R * 20480), sa(R * 5120), sf(R * 5120), nw(5120), h1(R * 5120), h2(R * 5120), xo0(R * 5120), xo1(R * 5120);
    Dev<uint8_t> xq0(R * 5120), xq1(R * 5120), xs0(R * 160), xs1(R * 160), q(R * 5120), qs(R * 160);
    Dev<float> pre(R * 4), post(R * 4), comb(R * 16), fpre(R * 4), fpost(R * 4), fcomb(R * 16), po0(R * 4), po1(R * 4), qo0(R * 4), qo1(R * 4), co0(R * 16), co1(R * 16);
    rnd_bf16(x, 4.0f), rnd_bf16(sa, 1.0f), rnd_bf16(sf, 1.0f), rnd_bf16(nw, 1.0f), rnd_f32(pre, 0.5f), rnd_f32(post, 1.0f), rnd_f32(comb, 0.5f);
    CUDA_CHECK(cudaMemcpy(x2.p, x.p, R * 40960, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());  // the fills ran on the default stream
    dsk::HcBoundary a;  // the attention's
    a.sub = sa.p, a.res = x.p, a.pre = pre.p, a.post = post.p, a.comb = comb.p, a.fn_parts = parts.p, a.scale = scale.p, a.base = base.p, a.norm_w = nw.p, a.y = mid.p;
    a.x_out = h1.p, a.xq = q.p, a.xs = qs.p, a.pre_out = fpre.p, a.post_out = fpost.p, a.comb_out = fcomb.p;
    dsk::hc_boundary_tuning(0, -1);
    dsk::hc_boundary_p(a, rows, T.s);
    dsk::HcBoundary f = a;  // the experts'
    f.sub = sf.p, f.res = mid.p, f.pre = fpre.p, f.post = fpost.p, f.comb = fcomb.p, f.y = y.p, f.x_out = xo0.p, f.xq = xq0.p, f.xs = xs0.p;
    f.pre_out = po0.p, f.post_out = qo0.p, f.comb_out = co0.p;
    dsk::hc_boundary_p(f, rows, T.s);
    CUDA_CHECK(cudaMemcpy(qo1.p, post.p, R * 16, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(co1.p, comb.p, R * 64, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    dsk::HcBoundary a2 = a, f2 = f;
    a2.y = nullptr, a2.x_out = h2.p;
    f2.res = f2.y = x2.p, f2.y = x2.p, f2.sub0 = sa.p, f2.post0 = qo1.p, f2.comb0 = co1.p, f2.x_out = xo1.p, f2.xq = xq1.p, f2.xs = xs1.p;
    f2.pre_out = po1.p, f2.post_out = qo1.p, f2.comb_out = co1.p;
    dsk::hc_boundary_tuning(B, ahead);
    dsk::hc_boundary_p(a2, rows, T.s);
    dsk::hc_boundary_p(f2, rows, T.s);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto diff = [&](const void* p, const void* r, size_t n) {
      std::vector<uint8_t> u(n), v(n);
      CUDA_CHECK(cudaMemcpy(u.data(), p, n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(v.data(), r, n, cudaMemcpyDeviceToHost));
      size_t d = 0;
      for (size_t i = 0; i < n; ++i) d += u[i] != v[i];
      return d;
    };
    const size_t d = diff(y.p, x2.p, R * 40960) + diff(h1.p, h2.p, R * 10240) + diff(xo0.p, xo1.p, R * 10240) + diff(xq0.p, xq1.p, R * 5120) + diff(xs0.p, xs1.p, R * 160) +
                     diff(po0.p, po1.p, R * 16) + diff(qo0.p, qo1.p, R * 16) + diff(co0.p, co1.p, R * 64);
    {  // x as scratch: everything else as before
      CUDA_CHECK(cudaMemcpy(x2.p, x.p, R * 40960, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(qo1.p, post.p, R * 16, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(co1.p, comb.p, R * 64, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemset(xq1.p, 0x11, R * 5120));
      CUDA_CHECK(cudaDeviceSynchronize());
      f2.x_dead = true;
      dsk::hc_boundary_p(f2, rows, T.s);
      CUDA_CHECK(cudaDeviceSynchronize());
      const size_t e = diff(y.p, x2.p, R * 40960) + diff(xq0.p, xq1.p, R * 5120) + diff(xs0.p, xs1.p, R * 160) + diff(po0.p, po1.p, R * 16) + diff(qo0.p, qo1.p, R * 16) + diff(co0.p, co1.p, R * 64);
      std::printf("mhcskip rows %5d, x dropped: %zu bytes differ  %s\n", rows, e, e ? "FAILED" : "ok");
      fails += e != 0;
    }
    const size_t moved = diff(y.p, x.p, R * 40960);  // the test can see a stream that was not updated
    fails += d != 0 || !moved;
    dsk::hc_boundary_tuning(0, -1);
    const float t1 = T.us([&] { dsk::hc_boundary_p(a, rows, T.s); }), t2 = T.us([&] { dsk::hc_boundary_p(f, rows, T.s); });
    f2.post_out = qo0.p, f2.comb_out = co0.p;
    dsk::hc_boundary_tuning(B, ahead);
    const float t3 = T.us([&] { dsk::hc_boundary_p(a2, rows, T.s); }), t4 = T.us([&] { dsk::hc_boundary_p(f2, rows, T.s); });
    std::printf("mhcskip rows %5d, %s: %zu bytes differ (%zu moved)  written %.0f + %.0f us, calculated again %.0f + %.0f us  %s\n", rows, form.c_str(), d, moved, t1, t2, t3, t4, d || !moved ? "FAILED" : "ok");
  }
  dsk::hc_boundary_tuning(0, -1);
  return fails ? 1 : 0;
}

// the split boundary (hc_boundary_split) against the default and the by-chunk tuning: a whole boundary as
// bench_mhc_rows, cold L2; GB/s of its bytes (the stream read, y, x written, re-read and written, act_quant,
// hc_fn's parts)
void bench_mhc_split(Timer& T, const std::vector<int>& rowsv) {
  Dev<float> fn(24 * 20480), scale(3), base(24);
  rnd_f32(fn, 0.01f);
  rnd_f32(scale, 0.5f);
  rnd_f32(base, 1.0f);
  Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
  dsk::hc_fn_parts(fn.p, parts.p, 0);
  std::printf("mhc split boundary, us (GB/s): default R32, R4 pf2, split R4 / R8 / R16 / by rows\n");
  for (int rows : rowsv) {
    Dev<uint16_t> x((size_t)rows * 20480), y((size_t)rows * 20480), sub((size_t)rows * 5120), xo((size_t)rows * 5120),
        nw(5120);
    Dev<uint8_t> xq((size_t)rows * 5120), xs((size_t)rows * 160);
    Dev<float> pre(rows * 4), post(rows * 4), comb(rows * 16), po(rows * 4), qo(rows * 4), co(rows * 16);
    rnd_bf16(x, 4.0f);
    rnd_bf16(sub, 1.0f);
    rnd_bf16(nw, 1.0f);
    rnd_f32(pre, 0.5f);
    rnd_f32(post, 1.0f);
    rnd_f32(comb, 0.5f);
    CUDA_CHECK(cudaDeviceSynchronize());
    dsk::HcBoundary a;
    a.sub = sub.p, a.res = x.p, a.pre = pre.p, a.post = post.p, a.comb = comb.p, a.fn_parts = parts.p;
    a.scale = scale.p, a.base = base.p, a.norm_w = nw.p, a.y = y.p, a.x_out = xo.p, a.xq = xq.p, a.xs = xs.p;
    a.pre_out = po.p, a.post_out = qo.p, a.comb_out = co.p;
    const double bytes = (double)rows * (10240 + 40960 + 40960 + 3 * 10240 + 5120 + 160) + dsk::hc_fn_parts_bytes();
    std::printf("  %5d", rows);
    auto one = [&](int R, int pf, int split) {
      dsk::hc_boundary_tuning(R, pf);
      dsk::hc_boundary_split(split ? 512 : 0, split > 0 ? split : 0);
      const double us = T.us([&] { dsk::hc_boundary_p(a, rows, T.s); });
      std::printf(" %7.1f (%3.0f)", us, bytes / us * 1e-3);
      std::fflush(stdout);
    };
    one(32, 0, 0);
    one(4, 2, 0);
    for (int sp : {4, 8, 16, -1}) one(32, 0, sp);
    std::printf("\n");
  }
  dsk::hc_boundary_tuning(0, -1);
  dsk::hc_boundary_split(0);
}

// ---- the rest of the attention side (attn's row-wise kernels, already fine for many rows) ----------------
void bench_misc(Timer& T, int R, int Q, const std::string& tag) {
  Dev<float2> tab((size_t)(2 * R + 16) * 32);
  attn::rope_table_build(tab.p, 2 * R + 16, true, 0);
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = R + r;
  Dev<int> pos(ph.data(), R);
  Dev<uint16_t> qa((size_t)R * 1280), qw(1280), qr((size_t)R * 1280), kvp((size_t)R * 512), kvw(512), xin((size_t)Q * 5120),
      wp(32 * 5120), iq((size_t)Q * 32 * 128);
  Dev<uint8_t> win((size_t)R * 512), wsc((size_t)R * 16), iqq((size_t)Q * 32 * 64);
  Dev<uint32_t> iqs((size_t)Q * 32);
  Dev<float> iw((size_t)Q * 32), wpo((size_t)Q * 32);
  rnd_bf16(qa, 1.0f);
  rnd_bf16(qw, 1.0f);
  rnd_bf16(kvp, 1.0f);
  rnd_bf16(kvw, 1.0f);
  rnd_bf16(xin, 1.0f);
  rnd_bf16(wp, 0.05f);
  rnd_bf16(iq, 1.0f);
  CUDA_CHECK(cudaDeviceSynchronize());
  const float t1 = T.us([&] { attn::q_norm(qa.p, qw.p, qr.p, R, T.s); });
  const float t2 = T.us([&] { attn::kv_write(kvp.p, kvw.p, pos.p, tab.p, attn::Window{win.p, wsc.p, -1, R}, nullptr, R, T.s); });
  const float t3 = T.us([&] { attn::gemv_bf16(xin.p, Q, 5120, wp.p, nullptr, 32, 32, wpo.p, nullptr, true, T.s); });
  const float t4 = T.us([&] { attn::index_q_prep(iq.p, wpo.p, pos.p, tab.p, attn::IndexQ{iqq.p, iqs.p, iw.p}, nullptr, Q, T.s); });
  std::printf("misc  q_norm %d rows %6.1f us, kv_write %d rows %6.1f us, weights_proj %d rows %6.1f us, index_q_prep %d "
              "rows %6.1f us (attn's kernels)\n", R, t1, R, t2, Q, t3, Q, t4);
  g_t[tag + "/all"] = t1 + t2;
  g_t[tag + "/index"] = t3 + t4;
}

// ---- CED decoder replay (docs/ced.md) ----------------------------------------------------------------
// Layers 20-39 over one chunk of 128 rows [P-128, P), per rank: attention on all 128 rows (16 heads, the
// window causal inside the chunk, top-512 of layer 20's ratio-1 KV), layer 20's indexer over all P index
// keys with the pool (2048 blocks of 8) and top-512, Reindex (24, 28, 32, 36: the row's pool, top-512).
// The indexer and Reindex on 32 rows (split 4 ways) and on all 128.
void bench_decoder(Timer& T, int P) {
  const int R = 128, K = 512, KB = 2048, s = P - R, cap = P + 64;
  {
    std::vector<int> ph(R), lh(R, s);
    for (int r = 0; r < R; ++r) ph[r] = s + r;
    Dev<int> pos(ph.data(), R), lo(lh.data(), R);
    Dev<float2> tab((size_t)(P + 16) * 32);
    attn::rope_table_build(tab.p, P + 16, true, 0);
    Dev<uint16_t> q((size_t)R * 16 * 512), out((size_t)R * 16 * 512);
    Dev<uint8_t> wkv((size_t)R * 512), wsc((size_t)R * 16), ckv((size_t)cap * 256), csc((size_t)cap * 32);
    Dev<float> sink(16), so((size_t)R * 10 * 16 * 512), sml((size_t)R * 10 * 16 * 2);
    Dev<int> topk((size_t)R * K);
    rnd_bf16(q, 1.0f);
    rnd_u8(wkv, 0x77, 0);
    rnd_u8(wsc, 7, 120);
    rnd_u8(ckv, 0xFF, 0);
    rnd_u8(csc, 0x1F, 0x28);
    rnd_f32(sink, 1.0f);
    fill_topk<<<R, 256>>>(topk.p, R, K, pos.p, 1, 0, 78);
    CUDA_CHECK(cudaDeviceSynchronize());
    attn::Window win{wkv.p, wsc.p, -1, s};
    const attn::Compressed cc = listed(attn::Compressed{ckv.p, csc.p, cap}, cap);
    Dev<uint8_t> oq((size_t)R * 16 * 528);
    const float ta = T.us([&] { dsk::sparse_attn_p(q.p, pos.p, R, tab.p, win, cc, topk.p, K, sink.p, oq.p, oq.p + (size_t)R * 16 * 512, T.s, s); });
    const float tr = T.us([&] {
      attn::sparse_attn(q.p, pos.p, attn::WinBounds{lo.p, nullptr}, R, tab.p, win, cc, topk.p, K, sink.p, out.p, 10,
                        attn::AttnScratch{so.p, sml.p, 10}, T.s);
    });
    std::printf("dec   P %6d attention 128 rows: sparse_attn_p %7.1f us | attn::sparse_attn, 10 splits %7.1f us\n", P, ta,
                tr);
    g_t[key("dattn", P)] = std::min(ta, tr);
  }
  for (int nr : {32, 128}) {
    const int stride = (P + 255) / 256 * 256, ms = KB * 8;
    std::vector<int> ph(nr);
    for (int i = 0; i < nr; ++i) ph[i] = nr == R ? s + i : s + 4 * i + 3;
    Dev<int> pos(ph.data(), nr);
    Dev<uint8_t> qq((size_t)nr * 32 * 64), kk((size_t)cap * 64), ksc((size_t)cap * 4), qsc8((size_t)nr * 32 * 4);
    Dev<float> qw((size_t)nr * 32);
    rnd_u8(qq, 0xFF, 0);
    rnd_u8(kk, 0xFF, 0);
    rnd_u8(ksc, 7, 120);
    rnd_u8(qsc8, 7, 122);
    fill_w<<<512, 256>>>(qw.p, qw.n, g_seed++);
    attn::IndexQ q{qq.p, reinterpret_cast<uint32_t*>(qsc8.p), qw.p};
    const attn::IndexKeys ik = listed(attn::IndexKeys{kk.p, ksc.p, cap}, cap);
    Dev<uint16_t> keys((size_t)nr * stride), bkeys((size_t)nr * stride / 8), ky((size_t)nr * K), pk((size_t)nr * KB),
        rkeys((size_t)nr * ms);
    Dev<int> top((size_t)nr * K), pl((size_t)nr * KB);
    CUDA_CHECK(cudaDeviceSynchronize());
    const float ti = T.us([&] {
      dsk::index_topk_p(q, pos.p, nr, 1, ik, P, nr, keys.p, stride, K, top.p, ky.p, bkeys.p, KB, pl.p, pk.p, T.s);
    });
    attn::IndexScan sc;  // the pool just picked, scored again (another layer's queries in the engine)
    sc.blocks = pl.p, sc.nblocks = KB;
    const float tre = T.us([&] {
      attn::index_score(q, pos.p, nr, 1, ik, sc, ms, rkeys.p, ms, nullptr, 0, T.s);
      attn::index_topk(rkeys.p, ms, pos.p, nr, 1, sc, ms, false, K, top.p, ky.p, K, T.s);
    });
    std::printf("dec   P %6d indexer %3d rows: layer 20 (all P keys, pool, top-512) %7.1f us, Reindex (pool of %d, "
                "top-512, attn's kernels) %7.1f us\n", P, nr, ti, ms, tre);
    g_t[key("dindex", P, nr)] = ti;
    g_t[key("dreindex", P, nr)] = tre;
  }
}

void decoder_table(const std::vector<int>& ctxs) {
  auto get = [&](const std::string& k) {
    auto it = g_t.find(k);
    return it == g_t.end() ? NAN : it->second * 1e-3;
  };
  std::printf("\nCED decoder replay, per rank, ms (128 rows through layers 20-39; attention on all rows):\n");
  std::printf("%7s %5s | %-24s | %-24s | %8s | %10s\n", "P", "split", "layer 20", "Reindex 24, 28, 32, 36", "the rest",
              "20 layers");
  for (int P : ctxs)
    for (int nr : {32, 128}) {
      const double at = get(key("dattn", P)), mh = 2 * std::min(get(key("mhc", nr)), get(key("mhc_attn", nr)));
      const double misc = get("dmisc/all"), misci = get("dmisc/index");
      const double l20 = at + get(key("dindex", P, nr)) + mh + misc + misci, lre = at + get(key("dreindex", P, nr)) + mh +
                                                                                  misc + misci,
                   lr = at + mh + misc, tot = l20 + 4 * lre + 15 * lr;
      char a[64], b[64];
      std::snprintf(a, sizeof a, "%.3f (idx %.3f)", l20, get(key("dindex", P, nr)));
      std::snprintf(b, sizeof b, "%.3f (reidx %.3f)", lre, get(key("dreindex", P, nr)));
      std::printf("%7d %5s | %-24s | %-24s | %8.3f | %10.2f\n", P, nr == 32 ? "rows" : "none", a, b, lr, tot);
    }
  std::printf("(each layer: attention %s, 2 mHC boundaries on the split's rows, q_norm + kv_write; indexer layers also "
              "weights_proj + index_q_prep; no GEMMs, no collectives)\n", "min(sparse_attn_p, attn's split kernel)");
}

// Per-layer sums by type at R rows, per rank: attention (all rows, 16 heads), the indexer (R/4 rows, rows
// split), the compressor (R/4 rows), two mHC boundaries (R/4 rows), and attn's row-wise kernels.
void layer_table(int R, const std::vector<int>& ctxs, double gemm_ms) {
  auto get = [&](const std::string& k) {
    auto it = g_t.find(k);
    return it == g_t.end() ? NAN : it->second * 1e-3;
  };
  const int Q = R / 4;
  const double mhc = 2 * get(key("mhc", Q)), misc = get("misc/all"), misci = get("misc/index");
  const double comp2 = get(key("comp", 2, Q)), comp1 = get(key("comp", 1, Q)) + get(key("mhc_x", Q));
  std::printf("\nper rank, ms per layer at %d rows (attention on all rows; indexer, compressor and mHC on %d rows):\n", R, Q);
  std::printf("%7s | %-22s | %-22s | %-22s | %8s | %9s | %8s | %9s\n", "ctx", "window 0-1", "Full 2, 8, 14",
              "reuse 3-7, 9-13, 15-19", "layer 20", "20 layers", "+ GEMMs", "tokens/s");
  for (int ctx : ctxs) {
    const double aw = get(key("attn", ctx, 0)), as = get(key("attn", ctx, 512)), ix = get(key("index", ctx));
    const double lw = aw + mhc + misc, lf = as + ix + comp2 + mhc + misc + misci, lr = as + mhc + misc;
    const double tot = 2 * lw + 3 * lf + 15 * lr + comp1, all = tot + 20 * gemm_ms;
    char a[64], b[64], c[64];
    std::snprintf(a, sizeof a, "%.2f (attn %.2f)", lw, aw);
    std::snprintf(b, sizeof b, "%.2f (idx %.2f)", lf, ix);
    std::snprintf(c, sizeof c, "%.2f (attn %.2f)", lr, as);
    std::printf("%7d | %-22s | %-22s | %-22s | %8.2f | %9.1f | %8.1f | %9.0f\n", ctx, a, b, c, comp1, tot, all,
                R / (all * 1e-3));
  }
  std::printf("(each layer: 2 mHC boundaries %.2f, q_norm + kv_write %.2f; Full layers also the compressor %.2f and "
              "weights_proj + index_q_prep %.2f; layer 20 (CED: x for every row): one boundary without y and its "
              "compressor; GEMMs %.2f ms per layer, 20 layers; no collectives)\n",
              mhc, misc, comp2, misci, gemm_ms);
}

}  // namespace

int main(int argc, char** argv) {
  int rows = 4096, iters = 20;
  double gemm_ms = 15.22;
  bool ref = false, late = false;
  std::string only;
  std::vector<int> ctxs, kmaxs = {0, 512}, batches = {64, 128, 256}, sizes;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--rows") rows = std::atoi(argv[++i]);
    else if (a == "--iters") iters = std::atoi(argv[++i]);
    else if (a == "--only") only = argv[++i];
    else if (a == "--ref") ref = true;
    else if (a == "--late") {
      if (!dsk::kPattnLate) die("--late: this bench was built without -DDSK_PATTN_LATE=ON");
      late = true;
    }
    else if (a == "--deepselect") g_ds = true;
    else if (a == "--gemm-ms") gemm_ms = std::atof(argv[++i]);
    else if (a == "--batch") {
      batches.clear();
      for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) batches.push_back(std::atoi(t));
    } else if (a == "--sizes") {
      for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) sizes.push_back(std::atoi(t));
    } else if (a == "--kmax") {
      kmaxs.clear();
      for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) kmaxs.push_back(std::atoi(t));
    }
    else ctxs.push_back(std::atoi(a.c_str()));
  }
  if (ctxs.empty()) ctxs = {16384, 65536, 131072};
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s, %d SMs, L2 %d MB; chunk of %d rows ending at the context, median of %d replays after an L2 flush\n",
              prop.name, prop.multiProcessorCount, prop.l2CacheSize >> 20, rows, iters);
  Timer T(iters);
  if (only == "attn64") {
    int f = 0;
    for (int ctx : ctxs) f += bench_attn64(T, rows, ctx);
    return f ? 1 : 0;
  }
  const bool layer = only.empty() || only == "layer";
  if (layer) kmaxs = {0, 512};
  for (int ctx : ctxs) {
    if (layer || only == "attn") bench_attn(T, rows, ctx, ref, kmaxs, late);
    if (layer || only == "index") bench_index(T, rows, ctx, ref, batches);
  }
  if (layer || only == "comp") bench_comp(T, rows, ref);
  if (layer || only == "mhc") bench_mhc(T, {rows / 4, rows}, ref);
  if (only == "comploc") return bench_comp_local({16384, 12928, 1024, 64});
  if (only == "mhck") {  // rows of 8K, 15.5K and 32K prompts, and odd ones
    int bad = 0;
    if (!sizes.empty()) {  // --sizes: the forms hc_form chooses from, and its choice
      for (const auto& [B, ahead] : {std::pair{32, 0}, {32, 2}, {16, 4}, {0, -1}}) bad |= bench_mhc_skip(T, sizes, B, ahead);
      return bad;
    }
    for (const int B : {32, 16})
      for (const int ahead : {0, 2, 4, 8}) bad |= bench_mhc_skip(T, {1024, 1933, 4096, 4095, 33}, B, ahead);
    return bad | bench_mhc_skip(T, {1024, 1933, 4096, 4095, 33}, 0, -1);
  }
  if (only == "mhcr") bench_mhc_rows(T, sizes.empty() ? std::vector<int>{32, 50, 128, 500, 2000, 2048, 8192} : sizes);
  if (only == "mhcs") bench_mhc_split(T, {8, 16, 32, 56, 88, 128, 184, 344, 512});
  if (layer) {
    bench_misc(T, rows, rows / 4, "misc");
    layer_table(rows, ctxs, gemm_ms);
  }
  if (layer || only == "dec") {
    std::printf("\nCED decoder replay (one chunk of 128 rows)\n");
    bench_mhc(T, {32, 128}, true);
    bench_misc(T, 128, 32, "dmisc");
    for (int ctx : ctxs) bench_decoder(T, ctx);
    decoder_table(ctxs);
  }
  return 0;
}
