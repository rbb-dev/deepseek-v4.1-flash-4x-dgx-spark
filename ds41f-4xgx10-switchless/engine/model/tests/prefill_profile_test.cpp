// model/prefill_profile.h: the prefill's timing structs keep the order the model fills them in and the server's log prints them in:
//   split: encoder (layers 0-19), CED's replay, head, draft windows;   joins: attention, MoE, FFN gather, one pair's floor.
// A reordered or added field breaks a static_assert or a check here before it can shift a number into another column of the log. Host only.
#include <cstddef>
#include <cstdio>

#include "model/prefill_profile.h"

using model::PrefillJoins;
using model::PrefillSplit;

static_assert(sizeof(PrefillSplit) == PrefillSplit::kParts * sizeof(float), "the split is its parts and nothing else");
static_assert(offsetof(PrefillSplit, encoder) == 0 * sizeof(float) && offsetof(PrefillSplit, ced) == 1 * sizeof(float) &&
                  offsetof(PrefillSplit, head) == 2 * sizeof(float) && offsetof(PrefillSplit, draft) == 3 * sizeof(float),
              "the split's order: encoder, ced, head, draft (the log's)");
static_assert(sizeof(PrefillJoins) == (PrefillJoins::kKinds + 1) * sizeof(float), "the joins are three kinds and the pair's cost");
static_assert(offsetof(PrefillJoins, attn) == 0 * sizeof(float) && offsetof(PrefillJoins, moe) == 1 * sizeof(float) &&
                  offsetof(PrefillJoins, ffn) == 2 * sizeof(float) && offsetof(PrefillJoins, pair) == 3 * sizeof(float),
              "the joins' order: attention, MoE, FFN gather, pair (the log's)");

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  PrefillSplit s;
  for (int i = 0; i < PrefillSplit::kParts; ++i) *s.part(i) = (float)(i + 1);
  check(s.encoder == 1 && s.ced == 2 && s.head == 3 && s.draft == 4, "split: part i is the i-th field, in the log's order");
  PrefillSplit t;
  t.add(s), t.add(s);
  check(t.encoder == 2 && t.ced == 4 && t.head == 6 && t.draft == 8, "split: add sums every part, each into its own");
  PrefillJoins j;
  for (int k = 0; k < PrefillJoins::kKinds; ++k) *j.kind(k) = (float)(k + 1);
  check(j.attn == 1 && j.moe == 2 && j.ffn == 3 && j.pair == 0, "joins: kind k is the k-th field; the pair's cost is not a kind");
  j.pair = 0.25f;
  PrefillJoins u;
  u.add(j), u.add(j);
  check(u.attn == 2 && u.moe == 4 && u.ffn == 6 && u.pair == 0.5f, "joins: add sums every field, the pair's cost included");
  std::printf("prefill_profile_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
