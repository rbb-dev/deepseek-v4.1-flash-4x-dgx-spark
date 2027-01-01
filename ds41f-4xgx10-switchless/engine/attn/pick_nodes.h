// Device choice between step-graph nodes, set only when it changes
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <map>
#include <tuple>
#include <vector>

#include "common/check.h"

namespace attn {

struct PickNode {
  cudaGraphDeviceNode_t usual, other;  // one of the two is on, or neither where it is null
  int when;  // 1, 2: rows fit at that ratio; 0: a row unserved; 3: Engram rows kept
};
constexpr int kPickBodies = 32, kPickPairs = 96;  // a graph's bodies, a body's pairs
struct PickTable {
  int n[kPickBodies];      // a body's pairs
  int state[kPickBodies];  // bits: fits ratio 1, fits ratio 2, unserved; -1 unset
  int seen[kPickBodies];   // 1: Engram rows kept; -1 unset
  PickNode node[kPickBodies][kPickPairs];
};

// one table a graph key
struct PickSlots {
  std::map<std::tuple<bool, int, int>, int> of;  // shared step or not, scan length, YaRN factor
  int take(bool batch, int ctx, int sf) { return of.emplace(std::make_tuple(batch, ctx, sf), (int)of.size()).first->second; }
};

// blank host table, on the heap
inline std::vector<PickTable> pick_blank() {
  std::vector<PickTable> t(1);
  std::fill_n(t[0].state, kPickBodies, -1);
  std::fill_n(t[0].seen, kPickBodies, -1);
  return t;
}
inline void pick_add(PickTable& t, int body, const std::vector<PickNode>& found) {
  if (body >= kPickBodies || found.size() > (size_t)kPickPairs) die("pick_add: body %d has %zu pairs", body, found.size());
  t.n[body] = (int)found.size();
  std::copy(found.begin(), found.end(), t.node[body]);
}
// writes a new graph's table, then uploads the graph
inline void pick_put(PickTable* to, const PickTable& t, cudaGraphExec_t e, cudaStream_t s) {
  CUDA_CHECK(cudaMemcpy(to, &t, sizeof t, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaGraphUpload(e, s));
}

// makes a captured node device-updatable
inline cudaGraphDeviceNode_t pick_optin(cudaGraphNode_t n) {
  cudaKernelNodeAttrValue v{};
  v.deviceUpdatableKernelNode.deviceUpdatable = 1;
  CUDA_CHECK(cudaGraphKernelNodeSetAttribute(n, cudaLaunchAttributeDeviceUpdatableKernelNode, &v));
  cudaKernelNodeAttrValue got{};
  CUDA_CHECK(cudaGraphKernelNodeGetAttribute(n, cudaLaunchAttributeDeviceUpdatableKernelNode, &got));
  if (!got.deviceUpdatableKernelNode.devNode) die("pick_optin: no handle for the node");
  return got.deviceUpdatableKernelNode.devNode;
}

// kernel nodes captured between mark and take, made updatable
struct PickSpan {
  cudaGraph_t g = nullptr;
  std::vector<cudaGraphNode_t> before;
  static std::vector<cudaGraphNode_t> nodes(cudaGraph_t g) {
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> v(n);
    CUDA_CHECK(cudaGraphGetNodes(g, v.data(), &n));
    return v;
  }
  void mark(cudaStream_t s) {
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &cs, nullptr, &g, nullptr, nullptr, nullptr));
    before = nodes(g);
  }
  std::vector<cudaGraphDeviceNode_t> take() {
    std::vector<cudaGraphDeviceNode_t> out;
    for (cudaGraphNode_t n : nodes(g)) {
      if (std::find(before.begin(), before.end(), n) != before.end()) continue;
      cudaGraphNodeType type;
      CUDA_CHECK(cudaGraphNodeGetType(n, &type));
      if (type == cudaGraphNodeTypeKernel) out.push_back(pick_optin(n));
      else if (type != cudaGraphNodeTypeEmpty && type != cudaGraphNodeTypeWaitEvent && type != cudaGraphNodeTypeEventRecord)
        die("pick span: a node of type %d cannot be switched off", (int)type);
    }
    return out;
  }
};

#ifdef __CUDACC__
// stop on a failed switch
__device__ inline void pick_set(const PickNode& p, bool other) {
  if ((p.usual && cudaGraphKernelNodeSetEnabled(p.usual, !other) != cudaSuccess) || (p.other && cudaGraphKernelNodeSetEnabled(p.other, other) != cudaSuccess)) __trap();
}
// sets a body's Engram nodes
__device__ inline void pick_seen(PickTable* t, int body, bool kept) {
  const int state = kept ? 1 : 0;
  if (t->seen[body] == state) return;
  for (int i = 0; i < t->n[body]; ++i)
    if (t->node[body][i].when == 3) pick_set(t->node[body][i], kept);
  t->seen[body] = state;
}
// sets a body's nodes for a step of these rows
__device__ inline void pick_choose(PickTable* t, int body, const int* pos, int rows, int kmax, bool unserved) {
  if (!t || body < 0 || body >= kPickBodies) return;
  bool fit1 = true, fit2 = true;
  for (int r = 0; r < rows; ++r) {
    fit1 = fit1 && pos[r] + 1 <= kmax;
    fit2 = fit2 && (pos[r] + 1) / 2 <= kmax;
  }
  const int state = (fit1 ? 1 : 0) | (fit2 ? 2 : 0) | (unserved ? 4 : 0);
  if (t->state[body] == state) return;
  for (int i = 0; i < t->n[body]; ++i) {
    const PickNode& p = t->node[body][i];
    if (p.when != 3) pick_set(p, p.when == 2 ? fit2 : p.when == 1 ? fit1 : unserved);
  }
  t->state[body] = state;
}
#endif

}  // namespace attn
