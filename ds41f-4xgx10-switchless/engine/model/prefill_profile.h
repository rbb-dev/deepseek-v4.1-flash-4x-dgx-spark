// The prefill's timings by part, as the model reports them and the server sums and logs them. One struct each, with named fields, shared by the three
// places that used to agree on a raw float array's order: the model's report (Model::prefill_split, prefill_joins), the server's per-request sum
// (Turn::add_split) and the log lines that print them. Host only: no CUDA.
#pragma once

namespace model {

// The last prefill chunk's GPU time in ms by part (Model::prefill_split). In the order of the parts of a chunk, which is the order the log prints.
struct PrefillSplit {
  float encoder = 0;  // the encoder (layers 0-19; every layer without ced)
  float ced = 0;      // CED's projection, keep and replay
  float head = 0;     // the head and the sampling
  float draft = 0;    // the draft module's windows
  static constexpr int kParts = 4;
  // The part `i` (0 to kParts - 1), in field order.
  float* part(int i) {
    float* p[kParts] = {&encoder, &ced, &head, &draft};
    return p[i];
  }
  void add(const PrefillSplit& o) {
    encoder += o.encoder, ced += o.ced, head += o.head, draft += o.draft;
  }
};

// The last prefill chunk's join clock (DSGB10_PF_STALL; Model::prefill_joins): the ms the main stream stood at each kind of join.
struct PrefillJoins {
  float attn = 0;  // the attention's joins of layers 0-19 (every layer without ced)
  float moe = 0;   // the MoE's
  float ffn = 0;   // the FFN all-gather's (the two per layer of DSGB10_PF_OVL_FFN; 0 without it)
  float pair = 0;  // one pair's own cost (the floor)
  static constexpr int kKinds = 3;  // attn, moe, ffn: the kinds the joins are timed by (Prefill::jn_kind)
  // The join kind `k` (0 to kKinds - 1).
  float* kind(int k) {
    float* p[kKinds] = {&attn, &moe, &ffn};
    return p[k];
  }
  void add(const PrefillJoins& o) {
    attn += o.attn, moe += o.moe, ffn += o.ffn, pair += o.pair;
  }
};

}  // namespace model
