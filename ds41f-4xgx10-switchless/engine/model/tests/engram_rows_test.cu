// ops::engram_rows against engram_partial of every rank and engram_combine, on one GPU: the same bytes for rows of their own, shared rows and rows without one (an
// image's), a control that must differ, and the time of both.
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "attn/pick_nodes.h"
#include "common/check.h"
#include "model/config.h"
#include "model/ops.h"

using namespace model;
using ops::bf16;

// Kept rows (ops::engram_seen_*), chained as a captured step chains them, in a switch body: looked up once, then for each
// layer either the kept rows are copied or the rows are made and kept. "Made" here is a number of the row's ids, the layer
// and the place.
__device__ __host__ inline uint16_t seen_value(const uint32_t* id, int e, int j) {
  uint32_t h = 2166136261u ^ (uint32_t)(e * 7 + j);
  for (int i = 0; i < ops::kEngramKeyIds; ++i) h = (h ^ id[i]) * 16777619u;
  return (uint16_t)(h >> 7);
}
__global__ void k_made(const uint32_t* ids, int e, uint16_t* kv, int* ran) {  // grid R
  const uint32_t* id = ids + (size_t)blockIdx.x * ops::kEngramKeyIds;
  for (int j = threadIdx.x; j < kEngramN; j += blockDim.x) kv[(size_t)blockIdx.x * kEngramN + j] = seen_value(id, e, j);
  if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(ran, 1);
}
__global__ void k_taken(const uint16_t* kv, uint16_t* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = kv[blockIdx.x * blockDim.x + threadIdx.x]; }

bool seen_kept(cudaStream_t st) {
  constexpr int R = 4, kKeys = 6, kSlots = 4, kSteps = 300;  // more keys than slots: rows of one step share a slot too
  const size_t n = (size_t)R * kEngramN;
  ops::EngramSeen c{};
  c.slots = kSlots;
  uint16_t *kv, *out[2];
  int* ran;
  uint32_t* ids;
  attn::PickTable* table;
  CUDA_CHECK(cudaMalloc(&c.key, (size_t)kSlots * ops::kEngramKeyIds * 4));
  CUDA_CHECK(cudaMalloc(&c.held, kSlots * 4));
  CUDA_CHECK(cudaMalloc(&c.rows, (size_t)kSlots * 2 * kEngramN * 2));
  CUDA_CHECK(cudaMemset(c.held, 0, kSlots * 4));
  CUDA_CHECK(cudaMalloc(&kv, n * 2));
  for (auto& o : out) CUDA_CHECK(cudaMalloc(&o, n * 2));
  CUDA_CHECK(cudaMalloc(&ran, 4));
  CUDA_CHECK(cudaMalloc(&table, sizeof *table));
  CUDA_CHECK(cudaHostAlloc(&ids, (size_t)R * ops::kEngramKeyIds * 4, cudaHostAllocDefault));
  bf16* const kvb = reinterpret_cast<bf16*>(kv);
  std::vector<attn::PickNode> pairs;
  cudaGraph_t g;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault));
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = h, cp.conditional.type = cudaGraphCondTypeSwitch, cp.conditional.size = 1;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, nullptr, nullptr, 0, &cp));
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  ops::engram_seen_choose(c, ids, R, table, 0, st);
  for (int e = 0; e < 2; ++e) {
    attn::PickSpan span;
    span.mark(st);
    ops::engram_seen_get(c, ids, R, e, kvb, st);
    const std::vector<cudaGraphDeviceNode_t> copied = span.take();
    span.mark(st);
    k_made<<<R, 256, 0, st>>>(ids, e, kv, ran);
    ops::engram_seen_put(c, ids, R, e, kvb, st);
    const std::vector<cudaGraphDeviceNode_t> made = span.take();
    for (size_t i = 0; i < made.size(); ++i) pairs.push_back({made[i], i < copied.size() ? copied[i] : nullptr, 3});
    k_taken<<<(int)((n + 1023) / 1024), 1024, 0, st>>>(kv, out[e]);
  }
  cudaGraph_t body;
  CUDA_CHECK(cudaStreamEndCapture(st, &body));
  cudaGraphExec_t x;
  auto host = attn::pick_blank();
  attn::pick_add(host[0], 0, pairs);
  CUDA_CHECK(cudaGraphInstantiate(&x, g, 0));
  attn::pick_put(table, host[0], x, st);
  std::mt19937 rnd(11);
  uint32_t keys[kKeys][ops::kEngramKeyIds];
  for (int k = 0; k < kKeys; ++k)
    for (int i = 0; i < ops::kEngramKeyIds; ++i) keys[k][i] = i ? keys[0][i] : (uint32_t)(1000 + k);  // one id apart
  for (int i = 1; i < ops::kEngramKeyIds; ++i) keys[0][i] = rnd() % 1000000;
  for (int k = 1; k < kKeys; ++k) std::memcpy(keys[k] + 1, keys[0] + 1, (ops::kEngramKeyIds - 1) * 4);
  std::vector<uint16_t> got(n);
  int wrong = 0, kept = 0, made = 0;
  for (int step = 0; step < kSteps; ++step) {
    const int pool = step % 40 < 20 ? 2 : kKeys;  // stretches of few keys (rows kept) and of many (slots taken over)
    for (int r = 0; r < R; ++r) std::memcpy(ids + (size_t)r * ops::kEngramKeyIds, keys[rnd() % pool], ops::kEngramKeyIds * 4);
    CUDA_CHECK(cudaMemset(ran, 0, 4));
    CUDA_CHECK(cudaGraphLaunch(x, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    int runs;
    CUDA_CHECK(cudaMemcpy(&runs, ran, 4, cudaMemcpyDeviceToHost));
    kept += runs == 0, made += runs == 2;
    bool ok = runs == 0 || runs == 2;  // both layers the same way
    for (int e = 0; e < 2; ++e) {
      CUDA_CHECK(cudaMemcpy(got.data(), out[e], n * 2, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R && ok; ++r)
        for (int j = 0; j < kEngramN && ok; ++j) ok = got[(size_t)r * kEngramN + j] == seen_value(ids + (size_t)r * ops::kEngramKeyIds, e, j);
    }
    wrong += !ok;
  }
  CUDA_CHECK(cudaGraphExecDestroy(x));
  CUDA_CHECK(cudaGraphDestroy(g));
  const bool ok = wrong == 0 && kept > 20 && made > 20;
  std::printf("engram_rows_test: kept rows, %d steps of %d rows over %d keys in %d slots: %d copied, %d made, %d wrong: %s\n", kSteps, R, kKeys, kSlots, kept, made, wrong,
              ok ? "ok" : "FAILED");
  return ok;
}

int main() {
  constexpr int R = 4096, U = 2900;
  const size_t ld = (size_t)R * kEngramN, nx = (size_t)R * kHcDim;
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  std::mt19937 g(5);
  std::vector<uint16_t> hx(nx), hkv(kRanks * ld), hall(kRanks * ld), a(nx), b(nx);
  std::vector<float> hw((size_t)kHc * kDim);
  std::vector<int> row(R);
  for (int p = 0; p < R; ++p) row[p] = p % 97 == 5 ? -1 : (int)(g() % U);
  auto num = [&](int e) { return (uint16_t)((g() & 0x807f) | (uint32_t)(127 - e + (int)(g() % 9)) << 7); };  // magnitudes of 2^-e and up, both signs
  for (auto& v : hx) v = num(6);
  for (size_t i = 0; i < 64; ++i) hx[i * 131] = 0x8000;
  for (auto& v : hkv) v = num(8);
  for (auto& v : hw) v = (float)((int)(g() % 2001) - 1000) / 700.f;
  for (int r = 0; r < kRanks; ++r)
    for (int p = 0; p < R; ++p) std::memcpy(&hall[r * ld + (size_t)p * kEngramN], &hkv[r * ld + (size_t)(row[p] < 0 ? 0 : row[p]) * kEngramN], kEngramN * 2);
  bf16 *x, *y, *kv, *all;
  float* w;
  int* map;
  uint8_t* part;
  CUDA_CHECK(cudaMalloc(&x, nx * 2));
  CUDA_CHECK(cudaMalloc(&y, nx * 2));
  CUDA_CHECK(cudaMalloc(&kv, kRanks * ld * 2));
  CUDA_CHECK(cudaMalloc(&all, kRanks * ld * 2));
  CUDA_CHECK(cudaMalloc(&w, hw.size() * 4));
  CUDA_CHECK(cudaMalloc(&part, (size_t)kRanks * R * kEngramPartBytes));
  CUDA_CHECK(cudaMallocHost(&map, R * 4));
  std::memcpy(map, row.data(), R * 4);
  CUDA_CHECK(cudaMemcpy(kv, hkv.data(), kRanks * ld * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(all, hall.data(), kRanks * ld * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
  cudaEvent_t e[3];
  for (auto& v : e) CUDA_CHECK(cudaEventCreate(&v));
  float ms[2] = {1e9f, 1e9f};
  for (int k = 0; k < 6; ++k) {
    CUDA_CHECK(cudaMemcpy(x, hx.data(), nx * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(y, hx.data(), nx * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e[0], st));
    for (int r = 0; r < kRanks; ++r) ops::engram_partial(x, all + r * ld, w, r, R, part + (size_t)r * R * kEngramPartBytes, st);
    for (int p = 0; p < R; ++p)
      if (row[p] < 0 && k == 0)
        for (int r = 0; r < kRanks; ++r) CUDA_CHECK(cudaMemsetAsync(part + ((size_t)r * R + p) * kEngramPartBytes + 32, 0, (size_t)kEngramSeg * 2, st));
    ops::engram_combine(x, part, R, x, st);
    CUDA_CHECK(cudaEventRecord(e[1], st));
    ops::engram_rows(y, kv, ld, w, map, R, st);
    CUDA_CHECK(cudaEventRecord(e[2], st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (k == 0) {
      CUDA_CHECK(cudaMemcpy(a.data(), x, nx * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b.data(), y, nx * 2, cudaMemcpyDeviceToHost));
      continue;
    }
    for (int i = 0; i < 2; ++i) {
      float t;
      CUDA_CHECK(cudaEventElapsedTime(&t, e[i], e[i + 1]));
      ms[i] = std::min(ms[i], t);
    }
  }
  size_t bad = 0, moved = 0;
  for (size_t i = 0; i < nx; ++i) bad += a[i] != b[i], moved += a[i] != hx[i];
  map[0] = row[0] == 1 ? 2 : 1;  // control: one row takes another's
  CUDA_CHECK(cudaMemcpy(y, hx.data(), nx * 2, cudaMemcpyHostToDevice));
  ops::engram_rows(y, kv, ld, w, map, R, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(b.data(), y, nx * 2, cudaMemcpyDeviceToHost));
  size_t off = 0;
  for (size_t i = 0; i < nx; ++i) off += a[i] != b[i];
  const bool ok = bad == 0 && moved > nx / 2 && off > 0 && off <= kHcDim;
  std::printf("engram_rows_test: %d rows from %d: %zu of %zu numbers differ, %zu moved, control %zu; %.2f ms in %d launches, %.2f ms in one: %s\n", R, U, bad, nx, moved, off, ms[0],
              kRanks + 1, ms[1], ok ? "ok" : "FAILED");
  const bool kept = seen_kept(st);
  return !(ok && kept);
}
