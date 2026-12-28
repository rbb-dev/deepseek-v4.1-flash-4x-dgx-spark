// The L2 prefetch's plan (kernels/l2pf.cu l2pf_plan, l2pf_draft_plan) on known inputs: each window's queue, where it
// starts and its budget, the draft pass's sites (DSK_HIDE2 part 8), and DSK_HIDE2's setting (hide2_parse). Host only: no
// kernel is launched, no GPU is touched; the pointers are never read.
#include <cstdint>
#include <cstdio>

#include "kernels/dsk.h"

namespace {

int g_fail = 0, g_ok = 0;

void check(bool ok, const char* what, long a = 0, long b = 0) {
  if (ok) {
    ++g_ok;
    return;
  }
  ++g_fail;
  printf("FAIL %s (%ld, %ld)\n", what, a, b);
}

constexpr uint32_t kChunk = 8192;
const void* fake(uintptr_t k) { return reinterpret_cast<const void*>(0x100000000ull + k * 0x10000000ull); }

dsk::L2pfTarget target(int k, size_t n0, size_t n1, size_t n2 = 0, size_t n3 = 0) {
  dsk::L2pfTarget t{};
  const size_t n[4] = {n0, n1, n2, n3};
  for (int j = 0; j < 4; ++j) t.p[j] = n[j] ? fake(k * 4 + j) : nullptr, t.n[j] = n[j];
  return t;
}

}  // namespace

int main() {
  using namespace dsk;
  // the sizes of one layer: wq_b 10.49 MB (+ scales), wo_a, wo_b, the router gate 3.93 MB (480 chunks)
  const L2pfTarget t[kL2pfTargets] = {target(0, 2293760, 2240),
                                      target(1, 10485760, 10240),
                                      target(2, 8388608, 8192),
                                      target(3, 5242880, 5120),
                                      target(4, 3932160, 0),
                                      target(5, 2949120, 2880, 2949120, 2880),
                                      target(6, 0, 0)};
  auto chunks = [](size_t n) { return (uint32_t)(((n & ~(size_t)15) + kChunk - 1) / kChunk); };
  const uint32_t woa = chunks(8388608) + chunks(8192), wob = chunks(5242880) + chunks(5120), gate = chunks(3932160);
  const uint32_t wqb = chunks(10485760) + chunks(10240), sh13 = 2 * (chunks(2949120) + chunks(2880));
  check(gate == 480, "the gate is 480 chunks", gate);

  auto plan = [&](int window, int R) {
    L2pfPlan p{};
    const bool ok = l2pf_plan(t, window, R, &p);
    check(ok, "a plan exists", window, R);
    return p;
  };

  // the window plans: 3 rows, wo_a, wo_b, the gate; window 4 starts at the gate with 400 of its 480 chunks
  {
    const L2pfPlan w4 = plan(4, 3), w1 = plan(1, 3);
    check(w4.ns_chunk == 41, "ns_chunk 41", w4.ns_chunk);
    check(w4.end[w4.count - 1] == woa + wob + gate, "the queue ends at the gate", w4.end[w4.count - 1]);
    check(w4.first == woa + wob, "window 4 starts at the gate", w4.first);
    check(w4.budget == 400, "window 4 at 3 rows is 400 chunks", w4.budget);
    check(w1.budget == 687, "window 1 at 3 rows is 687 chunks", w1.budget);
    // from nine rows on wq_b joins, to sixteen the shared expert's w1 and w3 behind the gate as well
    const L2pfPlan w8 = plan(1, 8), w9 = plan(1, 9), w17 = plan(1, 17), w33 = plan(1, 33), w3 = plan(3, 9), w49 = plan(4, 9);
    check(w8.end[w8.count - 1] == woa + wob + gate, "eight rows: wo_a, wo_b, the gate", w8.end[w8.count - 1]);
    check(w9.end[w9.count - 1] == wqb + woa + wob + gate + sh13 && w9.first == 0, "nine rows: wq_b first, the shared expert last", w9.end[w9.count - 1], w9.first);
    check(w17.end[w17.count - 1] == wqb + woa + wob + gate && w17.first == 0, "seventeen rows: wq_b, no shared expert", w17.end[w17.count - 1], w17.first);
    check(w33.end[w33.count - 1] == wqb + woa + wob + gate + sh13 && w33.first == 0, "thirty-three rows: the shared expert as well", w33.end[w33.count - 1], w33.first);
    for (int w = 1; w <= 4; ++w) {  // the windows of 17 to 32 rows last longer than those of more
      const uint32_t mid[5] = {0, 2926, 1463, 1463, 1463}, wide[5] = {0, 2195, 853, 853, 975};
      check(plan(w, 17).budget == mid[w] && plan(w, 32).budget == mid[w], "17 to 32 rows: 120, 60, 60, 60 us", w, plan(w, 32).budget);
      check(plan(w, 33).budget == wide[w] && plan(w, 128).budget == wide[w], "more rows: 90, 35, 35, 40 us", w, plan(w, 33).budget);
    }
    check(w3.first == wqb && w49.first == wqb + woa + wob, "window 3 starts behind wq_b, window 4 at the gate", w3.first, w49.first);
    check(!l2pf_early(8) && l2pf_early(9) && l2pf_early(16) && !l2pf_early(17), "window 3 starts with wq_b from nine rows to sixteen");
    check(plan(4, 2).budget == 370 && plan(4, 8).budget == 546, "window 4 at 2 and 8 rows is 370 and 546 chunks", plan(4, 2).budget,
          plan(4, 8).budget);
    check(plan(1, 2).budget == 563 && plan(1, 8).budget == 1309, "window 1 at 2 and 8 rows is 563 and 1309 chunks", plan(1, 2).budget,
          plan(1, 8).budget);
  }
  // a layer with an index of its own: its small tables first, in window 1 alone
  {
    L2pfTarget k[kL2pfTargets];
    for (int i = 0; i < kL2pfTargets; ++i) k[i] = t[i];
    k[kL2pfKeys] = target(6, 131072, 327680);
    const uint32_t keys = chunks(131072) + chunks(327680);
    for (int R : {1, 3, 9, 24}) {
      L2pfPlan a{}, b{}, a0 = plan(1, R), b0 = plan(3, R);
      check(l2pf_plan(k, 1, R, &a) && l2pf_plan(k, 3, R, &b), "a plan exists", R);
      check(a.first == 0 && a.p[0] == fake(24) && a.end[1] == keys && a.end[a.count - 1] == a0.end[a0.count - 1] + keys && a.budget == a0.budget, "the keys' tables come first", R, a.end[1]);
      check(b.first == b0.first + keys && b.budget == b0.budget, "a later window starts where it did, behind them", R, b.first);
      L2pfPlan w2{};
      check(l2pf_plan(k, 2, R, &w2) && w2.first == keys, "window 2 leaves them out", R, w2.first);
    }
  }
  // a step's windows share one queue, or a window's start would mean another chunk to the next
  for (int R : {1, 2, 5, 8, 9, 16, 17, 24, 33, 64})
    for (int w = 2; w <= 4; ++w) {
      const L2pfPlan p = plan(w, R), q = plan(1, R);
      check(p.count == q.count && p.end[p.count - 1] == q.end[q.count - 1], "one queue for a step's windows", w, R);
    }

  // the draft pass's sites: ranges in reading order, the chunk ends, the site's budget (32 us at the pace)
  {
    const void* const p[3] = {fake(1), nullptr, fake(2)};
    const size_t n[3] = {kChunk * 10, 4096, 100000};
    for (int site = 0; site < kL2pfDraftSites; ++site) {
      L2pfPlan d{};
      const bool ok = l2pf_draft_plan(p, n, 3, site, &d);
      check(ok, "a draft plan exists", site);
      if (!ok) continue;
      check(d.count == 2 && d.end[0] == 10 && d.end[1] == 10 + 13, "draft: ranges and chunk ends", d.count, d.end[1]);
      check(d.first == 0 && d.ns_chunk == 41 && d.budget == 780, "draft: starts at 0, 780 chunks", d.first, d.budget);
    }
    L2pfPlan d{};
    check(!l2pf_draft_plan(p, n, 3, kL2pfDraftSites, &d), "draft: a site past the last has no plan");
    check(!l2pf_draft_plan(p, n, 3, -1, &d), "draft: site -1 has no plan");
    const void* const none[1] = {nullptr};
    const size_t zero[1] = {0};
    check(!l2pf_draft_plan(none, zero, 1, 0, &d), "draft: no ranges, no plan");
  }
  // DSK_HIDE2's setting: unset is 10 (wq_b on two tiles and the draft pass's prefetch); 0, 2, 8 and 10 are the values, any
  // other stops the start
  {
    check(hide2_parse(nullptr) == 10, "DSK_HIDE2 unset reads 10", hide2_parse(nullptr));
    check(hide2_parse("0") == 0, "DSK_HIDE2=0 reads 0", hide2_parse("0"));
    check(hide2_parse("2") == kHide2Wqb && hide2_parse("8") == kHide2Draft && hide2_parse("10") == (kHide2Wqb | kHide2Draft),
          "DSK_HIDE2 2, 8 and 10 read as they are");
    for (const char* bad : {"1", "4", "15", "3", "12", "-1", "16", "", "x", "10x", " 10", "2.0"})
      check(hide2_parse(bad) == -1, bad, hide2_parse(bad));
  }
  printf("l2pf_plan_test: %d ok, %d FAIL\n", g_ok, g_fail);
  return g_fail ? 1 : 0;
}
