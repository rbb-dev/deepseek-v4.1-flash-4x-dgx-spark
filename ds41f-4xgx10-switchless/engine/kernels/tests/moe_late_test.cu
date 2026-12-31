// moe_prefill with late routes, on a list of other routes,
// against the same routes in time, bit for bit
// Control: a late list must show, and not without early starts
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/prefill.cu"  // the kernels and their launches, in this translation unit
// what prefill.cu calls outside itself, never here
namespace dsk {
void hc_boundary_split(int, int) {}
void hc_boundary_tuning(int, int) {}
}
namespace comm {
int launch_blocks(int blocks, cudaStream_t) { return blocks; }
}

namespace dsk {
namespace {
struct Words {
  uint32_t* to;
  const uint32_t* from;
  size_t n;
};
__global__ void k_late(Words a, Words b, unsigned long long ns) {
  pdl_launch_dependents();
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  while (t - t0 < ns);
  for (size_t i = threadIdx.x; i < a.n; i += blockDim.x) a.to[i] = a.from[i];
  for (size_t i = threadIdx.x; i < b.n; i += blockDim.x) b.to[i] = b.from[i];
}
__global__ void k_noise(uint32_t* p, size_t n, uint32_t mask, uint32_t add, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = (i + 1 + ((uint64_t)seed << 40)) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 31, x *= 0xBF58476D1CE4E5B9ull, x ^= x >> 29;
    p[i] = ((uint32_t)(x >> 16) & mask) + add;
  }
}
template <class T>
T* room(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, (n * sizeof(T) + 511) & ~(size_t)255));
  return p;
}
uint32_t g_seed = 0;
uint8_t* noise(size_t bytes, uint32_t mask, uint32_t add) {
  uint8_t* p = room<uint8_t>(bytes);
  k_noise<<<1024, 256>>>(reinterpret_cast<uint32_t*>(p), (bytes + 3) / 4, mask, add, ++g_seed);
  CUDA_CHECK(cudaGetLastError());
  return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
template <class T>
size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return d;
}
Words words(void* to, const void* from, size_t bytes) { return {static_cast<uint32_t*>(to), static_cast<const uint32_t*>(from), bytes / 4}; }

int test() {
  constexpr int E = 48;
  constexpr unsigned long long kNs = 300000;
  MoeWeights w{};
  w.w1 = noise(E * dsk::kExpertBytes13, ~0u, 0), w.w3 = noise(E * dsk::kExpertBytes13, ~0u, 0), w.w2 = noise(E * kW2P, ~0u, 0);
  w.s1 = noise(E * kS13P, 0x03030303u, 0x76767676u), w.s3 = noise(E * kS13P, 0x03030303u, 0x76767676u), w.s2 = noise(E * kS2P, 0x03030303u, 0x76767676u);
  w.sh_w1 = noise(2 * dsk::kExpertBytes13, 0xBFBFBFBFu, 0), w.sh_w3 = noise(2 * dsk::kExpertBytes13, 0xBFBFBFBFu, 0), w.sh_w2 = noise(2 * kW2P, 0xBFBFBFBFu, 0);
  w.sh_s1 = noise(18 * 160, 0x03030303u, 0x76767676u), w.sh_s3 = noise(18 * 160, 0x03030303u, 0x76767676u), w.sh_s2 = noise(160 * 18, 0x03030303u, 0x76767676u);
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  int fails = 0, n = 0;
  for (const int M : {1, 12, 20, 40, 100, 700, 3000}) {  // the last: past the fused combine
    const size_t P = (size_t)M * kTopK, routes = P * 4;
    uint8_t *xq = noise((size_t)M * kDimP, 0xBFBFBFBFu, 0), *xs = noise((size_t)M * kKB1P, 0x03030303u, 0x76767676u);
    void* ws = room<uint8_t>(moe_prefill_workspace_bytes(M, E));
    int *idx = room<int>(P), *at[2] = {room<int>(P), room<int>(P)};
    float *wts = room<float>(P), *wt[2] = {room<float>(P), room<float>(P)}, *y = room<float>((size_t)M * kDimP);
    std::mt19937 g(M);
    for (int k = 0; k < 2; ++k) {
      std::vector<int> hi(P);
      std::vector<float> hw(P);
      for (int r = 0; r < M; ++r)  // the two routings differ in most experts
        for (int j = 0, e = (int)(g() % 4) + k * 20; j < kTopK; ++j, e += 1 + (int)(g() % 3)) hi[(size_t)r * kTopK + j] = e, hw[(size_t)r * kTopK + j] = .05f + (float)(g() % 1000) * 1e-3f;
      CUDA_CHECK(cudaMemcpy(at[k], hi.data(), routes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(wt[k], hw.data(), routes, cudaMemcpyHostToDevice));
    }
    auto put = [&](int k) {
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(idx, at[k], routes, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(wts, wt[k], routes, cudaMemcpyDeviceToDevice));
    };
    auto run = [&](int phases) {
      MoePCfg c;
      c.phases = phases;
      moe_prefill(xq, xs, M, idx, wts, E, w, ws, y, st, c);
    };
    auto out = [&] {
      CUDA_CHECK(cudaStreamSynchronize(st));
      return host(y, (size_t)M * kDimP);
    };
    std::vector<float> want[2];
    for (int k = 0; k < 2; ++k) put(k), run(31), want[k] = out();
    ++n;
    if (!differ(want[0], want[1])) ++fails, std::printf("FAIL %d rows: the two routings give the same outputs, nothing is tested\n", M);
    for (const int phases : {31, 29})  // all, and without the shared expert's kernels
      for (const int k : {1, 0}) {
        put(1 - k), run(31);
        CUDA_CHECK(cudaStreamSynchronize(st));
        k_late<<<1, 1024, 0, st>>>(words(idx, at[k], routes), words(wts, wt[k], routes), kNs);
        run(phases);
        const size_t d = differ(want[k], out());
        ++n, fails += d > 0;
        if (d) std::printf("FAIL %d rows, phases %d, routes %d late: %zu of %zu outputs differ\n", M, phases, k, d, want[k].size());
      }
    // the control: the list itself late
    const MoePWs b = carve(ws, M, E);
    const int maxt = E + (int)(P / kTileRows) + 1;
    const size_t list = (size_t)maxt * 16;
    int4* tiles[2] = {room<int4>(maxt), room<int4>(maxt)};
    int* count[2] = {room<int>(1), room<int>(1)};
    std::vector<uint8_t> hq;
    for (int k = 0; k < 2; ++k) {
      put(k), run(31);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(tiles[k], b.tiles, list, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(count[k], b.ntiles, 4, cudaMemcpyDeviceToDevice));
      if (k) hq = host(b.hq, P * kInterP);
    }
    for (const int early : {0, (int)kEarlyUp}) {
      MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, 0, kColBlocks, 7, 0, 0};
      a.early = early;
      CUDA_CHECK(cudaMemcpy(b.tiles, tiles[0], list, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(b.ntiles, count[0], 4, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemset(b.hq, 0, P * kInterP));
      k_late<<<1, 1024, 0, st>>>(words(b.tiles, tiles[1], list), words(b.ntiles, count[1], 4), kNs);
      launch_up_ws(a, kUpKernel, maxt, true, false, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const size_t d = differ(hq, host(b.hq, P * kInterP));
      ++n;
      if (early ? !d : d > 0) ++fails, std::printf("FAIL %d rows, control: the list late, the up kernel %s: %zu bytes differ\n", M, early ? "early, and it did not show" : "waits first", d);
    }
    for (void* p : {(void*)xq, (void*)xs, ws, (void*)idx, (void*)at[0], (void*)at[1], (void*)wts, (void*)wt[0], (void*)wt[1], (void*)y, (void*)tiles[0], (void*)tiles[1], (void*)count[0], (void*)count[1]})
      CUDA_CHECK(cudaFree(p));
  }
  std::printf("moe_late_test: %d checks, %d failed\n", n, fails);
  return fails ? 1 : 0;
}
}  // namespace
}  // namespace dsk

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  return dsk::test();
}
