// The L2 prefetch's plan (kernels/l2pf.cu l2pf_plan, l2pf_draft_plan) on known inputs: each window's queue, where it
// starts and its budget, the draft pass's sites (DSK_HIDE2 part 8), and DSK_HIDE2's setting (hide2_parse). Host only: no
// kernel is launched, no GPU is touched. --gpu: also
// l2pf_draft's launches under a condition.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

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

// A fetch under a condition: it runs with the value in range
void conditions() {
  const size_t bytes = (size_t)256 << 20;
  uint8_t* buf = nullptr;
  int* v = nullptr;
  if (cudaMalloc(&buf, bytes) || cudaMalloc(&v, 4)) return check(false, "gpu: memory");
  const void* const p[1] = {buf};
  const auto run = [&](dsk::L2pfWhen when) {
    double best = 1e9;
    for (int i = 0; i < 8; ++i) {
      const auto t = std::chrono::steady_clock::now();
      check(dsk::l2pf_draft(p, &bytes, 1, 6, 0, 1000, when), "gpu: a launch");
      if (cudaDeviceSynchronize()) check(false, "gpu: a run");
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
    }
    return (long)best;
  };
  const long all = run({});
  check(all >= 900, "gpu: a fetch without a condition takes its time", all);
  const struct { int value, lo, hi; bool runs; } cases[] = {{1, 1, 1, true}, {0, 1, 1, false}, {0, 0, 0, true}, {1, 0, 0, false}, {1, 1, 8, true}, {8, 1, 8, true}, {9, 1, 8, false}, {9, 9, 128, true}, {8, 9, 128, false}, {128, 9, 128, true}};
  for (const auto& c : cases) {
    if (cudaMemcpy(v, &c.value, 4, cudaMemcpyHostToDevice)) check(false, "gpu: a copy");
    const long us = run({v, c.lo, c.hi});
    check(c.runs ? us >= 900 : us < 600, c.runs ? "gpu: a fetch runs with its value in range" : "gpu: a fetch ends at once outside", c.value, us);
  }
  printf("gpu: %ld us a whole fetch\n", all);
  const void* const sh[4] = {buf, buf + (4 << 20), buf + (8 << 20), buf + (12 << 20)};
  const size_t nsh[4] = {576 * 5120, 18 * 160, 576 * 5120, 18 * 160};
  check(dsk::l2pf_shared(sh, nsh, 24, 0) && !cudaDeviceSynchronize(), "gpu: the shared expert asked at 24 rows");
  cudaFree(buf), cudaFree(v);
}

}  // namespace

// a short step's window skips wq_b's second matrix
void short_step() {
  uint8_t* buf = nullptr;
  int* pos = nullptr;
  dsk::L2pfState* state = nullptr;
  constexpr size_t kBig = (size_t)64 << 20;
  if (cudaMalloc(&buf, kBig + ((size_t)4 << 20)) || cudaMalloc(&pos, 4) || cudaMalloc(&state, sizeof(*state))) return check(false, "gpu: memory");
  dsk::L2pfTarget t[dsk::kL2pfTargets] = {};
  const size_t n[4] = {64 * kChunk, 8 * kChunk, 64 * kChunk, 8 * kChunk};  // wq_b, its scales, the index query's, its scales
  size_t at = 0;
  for (int j = 0; j < 4; ++j) t[dsk::kL2pfWqb].p[j] = buf + at, t[dsk::kL2pfWqb].n[j] = n[j], at += n[j];
  t[dsk::kL2pfWoa].p[0] = buf + at, t[dsk::kL2pfWoa].n[0] = kBig;
  dsk::L2pfPlan pl;
  if (!dsk::l2pf_plan(t, 2, 1, &pl) || pl.budget <= 144) return check(false, "gpu: a window that reaches past the target", pl.budget);
  const struct { int pos, ratio; bool passed; const char* what; } cases[] = {
      {511, 1, true, "gpu: a short step passes the index query's ranges"}, {512, 1, false, "gpu: a row over the mark: everything is fetched"},
      {1023, 2, true, "gpu: short at ratio 2"}, {1025, 2, false, "gpu: over the mark at ratio 2"}};
  for (const auto& c : cases) {
    if (cudaMemcpy(pos, &c.pos, 4, cudaMemcpyHostToDevice) || cudaMemset(state, 0, sizeof(*state))) check(false, "gpu: a copy");
    dsk::l2pf_window(t, 0, 2, 1, nullptr, nullptr, state, nullptr, dsk::ShortRows{pos, 1, c.ratio, 512});
    dsk::L2pfState got{};
    if (cudaDeviceSynchronize() || cudaMemcpy(&got, state, sizeof got, cudaMemcpyDeviceToHost)) check(false, "gpu: a run");
    const long want = (long)pl.first + pl.budget + (c.passed ? 72 : 0);
    check((long)got.chunk == want, c.what, got.chunk, want);
  }
}

int main(int argc, char** argv) {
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

  // the window plans: 3 rows, wo_a, wo_b, the gate
  {
    const L2pfPlan w4 = plan(4, 3), w1 = plan(1, 3);
    check(w4.ns_chunk == 36, "ns_chunk 36", w4.ns_chunk);
    check(w4.end[w4.count - 1] == woa + wob + gate, "the queue ends at the gate", w4.end[w4.count - 1]);
    check(w4.first == woa + wob, "window 4 starts at the gate", w4.first);
    check(w4.budget == 455, "window 4 at 3 rows is 455 chunks", w4.budget);
    check(w1.budget == 783, "window 1 at 3 rows is 783 chunks", w1.budget);
    // from nine rows on wq_b joins, to sixteen the shared expert's w1 and w3 behind the gate as well
    const L2pfPlan w8 = plan(1, 8), w9 = plan(1, 9), w17 = plan(1, 17), w33 = plan(1, 33), w3 = plan(3, 9), w49 = plan(4, 9);
    check(w8.end[w8.count - 1] == woa + wob + gate, "eight rows: wo_a, wo_b, the gate", w8.end[w8.count - 1]);
    check(w9.end[w9.count - 1] == wqb + woa + wob + gate + sh13 && w9.first == 0, "nine rows: wq_b first, the shared expert last", w9.end[w9.count - 1], w9.first);
    check(w17.end[w17.count - 1] == wqb + woa + wob + gate && w17.first == 0, "seventeen rows: wq_b, no shared expert", w17.end[w17.count - 1], w17.first);
    check(w33.end[w33.count - 1] == wqb + woa + wob + gate + sh13 && w33.first == 0, "thirty-three rows: the shared expert as well", w33.end[w33.count - 1], w33.first);
    for (int w = 1; w <= 4; ++w) {  // the windows of 17 to 32 rows last longer than those of more
      const uint32_t mid[5] = {0, 3333, 1666, 1666, 1666}, wide[5] = {0, 2500, 972, 972, 1111};
      check(plan(w, 17).budget == mid[w] && plan(w, 32).budget == mid[w], "17 to 32 rows: 120, 60, 60, 60 us", w, plan(w, 32).budget);
      check(plan(w, 33).budget == wide[w] && plan(w, 128).budget == wide[w], "more rows: 90, 35, 35, 40 us", w, plan(w, 33).budget);
    }
    check(w3.first == wqb && w49.first == wqb + woa + wob, "window 3 starts behind wq_b, window 4 at the gate", w3.first, w49.first);
    check(!l2pf_early(8) && l2pf_early(9) && l2pf_early(16) && !l2pf_early(17), "window 3 starts with wq_b from nine rows to sixteen");
    check(plan(4, 2).budget == 422 && plan(4, 8).budget == 622, "window 4 at 2 and 8 rows is 422 and 622 chunks", plan(4, 2).budget,
          plan(4, 8).budget);
    check(plan(1, 2).budget == 641 && plan(1, 8).budget == 1491, "window 1 at 2 and 8 rows is 641 and 1491 chunks", plan(1, 2).budget,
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
  // behind the last layer: the head's first bytes alone
  for (int R : {1, 3, 8, 16, 24, 64}) {
    L2pfTarget h[kL2pfTargets] = {};
    h[kL2pfGate] = target(6, 8 << 20, 0);
    L2pfPlan q{};
    const bool ok = l2pf_plan(h, 1, R, &q);
    check(ok && q.count == 1 && q.first == 0 && q.end[0] == chunks(8 << 20) && q.budget == plan(1, R).budget, "the head's first bytes under the last exchange", R, q.budget);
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
      check(d.first == 0 && d.ns_chunk == 36 && d.budget == 888, "draft: starts at 0, 888 chunks", d.first, d.budget);
    }
    L2pfPlan d{};
    check(!l2pf_draft_plan(p, n, 3, kL2pfDraftSites, &d), "draft: a site past the last has no plan");
    check(!l2pf_draft_plan(p, n, 3, -1, &d), "draft: site -1 has no plan");
    const void* const none[1] = {nullptr};
    const size_t zero[1] = {0};
    check(!l2pf_draft_plan(none, zero, 1, 0, &d), "draft: no ranges, no plan");
  }
  // the shared expert ahead: its rows, and every chunk within the budget
  {
    const void* const p[4] = {fake(1), fake(2), fake(3), fake(4)};
    const size_t n[4] = {576 * 5120, 18 * 160, 576 * 5120, 18 * 160};
    for (int R : {1, 8, 9, 16, 33, 128}) {
      L2pfPlan d{};
      check(!l2pf_shared_plan(p, n, R, &d), "shared ahead: no plan at these rows", R);
      check(!l2pf_shared(p, n, R, 0), "shared ahead: nothing asked at these rows", R);
    }
    for (int R : {17, 24, 32}) {
      L2pfPlan d{};
      const bool ok = l2pf_shared_plan(p, n, R, &d);
      check(ok && d.count == 4 && d.first == 0 && d.p[0] == fake(1) && d.p[1] == fake(2) && d.p[2] == fake(3) && d.p[3] == fake(4), "shared ahead: the four ranges", R);
      check(ok && d.end[3] == chunks(576 * 5120) * 2 + 2 && d.budget >= d.end[3], "shared ahead: all of them within the budget", R, ok ? d.budget : 0);
    }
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
  if (argc > 1 && !strcmp(argv[1], "--gpu")) conditions(), short_step();
  printf("l2pf_plan_test: %d ok, %d FAIL\n", g_ok, g_fail);
  return g_fail ? 1 : 0;
}
