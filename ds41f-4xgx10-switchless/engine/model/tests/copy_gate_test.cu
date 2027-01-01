// Copy drafting's learner in the two gate kernels of spec.cu, on a GB10 (the CMake target copy_gate_test; one rank, no ring, no
// weights, allocations of a few MiB, so it can run beside an engine). Not run by the build: it needs a GPU.
//   copy_gate_test
// What it proves, each against something other than the kernel's own code:
//  1. The one-session kernel (k_spec_next) on a stream with a known continuation, a step at a time with the verdict the sampler would
//     give: every step's cells, conversation counts, pending record, observation word and chosen rows equal the host
//     reference of model/copy.h bit for bit, on a stream with phrases and one whose copies fail.
//  2. The batch kernel (k_spec_gate_batch_all) with entries that join and leave the step (sess_on changing), each over its own stream:
//     the same bit-for-bit equality, and a word of 0 for every entry that did not run, every step.
//  3. The attach reset: a conversation's counts are cleared by a new handle and kept by the same one.
//  5. A draft pass beside other sessions (with_rows): the trim
//     against every choice, and a control.
//  4. Cost: both kernels with and without the learner, 2,000 launches each in a graph, per-launch microseconds (a measurement, no pass bar).
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "model/spec_batch.h"
#include "common/check.h"
#include "dspark/dspark.h"
#include "model/copy_dev.h"

using namespace model;
using namespace model::copy;

namespace {

uint64_t g_rng = 0xA24BAED4963EE407ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, int it = 0) {
  ++checks;
  if (ok) return;
  if (++fails <= 40) std::printf("FAIL (step %d): %s\n", it, what);
}

// A token stream with repeated phrases; noise changes a token now and then (a copy that fails); `noise` per thousand.
std::vector<int32_t> stream(int n, int alpha, int phrase_p, int noise) {
  std::vector<int32_t> s;
  while ((int)s.size() < n) {
    if (s.size() > 20 && (int)(rnd() % 100) < phrase_p) {
      const int len = 8 + rnd() % 40, from = rnd() % (s.size() - 10);
      for (int i = 0; i < len && (int)s.size() < n && from + i < (int)s.size(); ++i)
        s.push_back((int)(rnd() % 1000) < noise ? (int32_t)(rnd() % alpha) : s[from + i]);
    } else {
      s.push_back(rnd() % alpha);
    }
  }
  return s;
}

struct Host {  // the host's unit with the same shape as the device's
  std::vector<int32_t> tok;
  std::vector<uint32_t> tab;
  Unit u{};
  explicit Host(const Unit& d) : tok(d.cap, 0), tab((size_t)d.mask + 1, 0) {
    u.tok = tok.data(), u.tab = tab.data(), u.mask = d.mask, u.cap = d.cap, u.len = 0;
  }
  void set(const std::vector<int32_t>& t) {
    for (size_t i = 0; i < t.size(); ++i) tok[i] = t[i];
    u.len = (int)t.size();
    index_range(u, 0, u.len - 1);
  }
};

// What a gate run does for one unit, from the host's side (the same functions the kernels call, in the kernels' order).
struct Ref {
  Host h;
  UnitLearn ul{};
  Taken tk;
  int n_copy = 0, m = 0;
  int32_t ctok[kMaxDrafts] = {};
  Match mt;
  explicit Ref(const Unit& d) : h(d) {}
  // phase 1: the outcome and the conversation's counts, then the proposal and the rows the gate keeps
  void run(const Learn& L, int pos0, int count, const int32_t* rows, int32_t bonus, float thresh, int pos_end, int min_match) {
    append_step(h.u, pos0, count, rows, bonus);
    tk = outcome(ul.pend, true, -1, pos0, count, bonus);
    sess_apply(ul.sess, L, tk);
    const int P = pos0 + count;
    n_copy = 0, m = 0, mt = Match{};
    std::memset(ctok, 0, sizeof ctok);
    const int maxm = std::min(kMaxDrafts, pos_end - 1 - P);
    if (maxm > 0) {
      m = propose(h.u, P, nullptr, 0, maxm, min_match, ctok, &mt);
      if (m > 0) {
        float lt[1][kMaxDrafts], cs[kMaxDrafts], step_ms[kMaxDrafts + 1] = {};
        gate_row(L, ul.sess, mt.bucket, prior_table().t[mt.bucket], m, lt[0]);
        n_copy = gate_rows(0, thresh, step_ms, 1.f, 1.f, 0, m, 0, lt, cs);
      }
    }
    Pend pd{};
    if (m > 0) {
      pd.pos = P, pd.k = 0, pd.n = (int8_t)n_copy, pd.m = (int8_t)m, pd.bucket = (int8_t)mt.bucket, pd.whole = 1;
      for (int j = 0; j < m; ++j) pd.tok[j] = ctok[j];
    }
    ul.pend = pd;
  }
  uint32_t obs() const { return pack_obs(tk, n_copy, m > 0, ratio(ul.sess)); }
};

bool same_learn(const Learn& a, const Learn& b) { return std::memcmp(&a, &b, sizeof(Learn)) == 0; }
bool same_unit(const UnitLearn& a, const UnitLearn& b) { return std::memcmp(&a, &b, sizeof(UnitLearn)) == 0; }

ops::StepIn* new_in() {
  ops::StepIn* p;
  CUDA_CHECK(cudaMalloc(&p, sizeof(ops::StepIn)));
  return p;
}
void put_in(ops::StepIn* d, const ops::StepIn& h) { CUDA_CHECK(cudaMemcpy(d, &h, sizeof h, cudaMemcpyHostToDevice)); }

// ---- 1. one session, a stream of known continuation ----
struct Counts {
  long scored[kBuckets] = {}, first_right[kBuckets] = {};
};

Counts run_single(const char* name, const std::vector<int32_t>& S, int prompt, int steps, cudaStream_t st) {
  const int ctx[1] = {(int)S.size() + 64};
  Index ix(ctx, 1, (size_t)8 << 20, st);
  const std::vector<int32_t> pr(S.begin(), S.begin() + prompt);
  ix.set_tokens(0, 0, prompt, pr.data(), st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  Learn L;  // the host reference's shared cells
  learn_init(&L, prior_table());
  Ref ref(ix.view(0));
  ref.h.set(pr);

  ops::StepIn* din = new_in();
  ops::SpecState* dss;
  int *ddr;
  float* dsv;
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMalloc(&dss, sizeof(ops::SpecState)));
  CUDA_CHECK(cudaMalloc(&ddr, sizeof(int) * ops::kDrafts));
  CUDA_CHECK(cudaMalloc(&dsv, sizeof(float) * ops::kDrafts));
  CUDA_CHECK(cudaMemset(ddr, 0, sizeof(int) * ops::kDrafts));
  CUDA_CHECK(cudaMemset(dsv, 0, sizeof(float) * ops::kDrafts));  // no chain drafts: survival 0 is under every threshold
  CUDA_CHECK(cudaMallocHost(&outs, sizeof(ops::SampleOut) * ops::kOutSlots));
  std::memset(outs, 0, sizeof(ops::SampleOut) * ops::kOutSlots);
  Args cp{ix.dev(), nullptr};

  Counts C;
  std::vector<int32_t> rows{S[prompt]};
  int pos0 = prompt;
  const float thresh = 0.30f;
  const int pos_end = (int)S.size() - 2;
  for (int i = 0; i < steps; ++i) {
    // the sampler's verdict: row j's token is the stream's at pos0 + j + 1; a draft is accepted when it is that token
    const int R = (int)rows.size();
    int acc = 0;
    while (acc < R - 1 && rows[acc + 1] == S[pos0 + acc + 1]) ++acc;
    const int count = acc + 1;
    const int32_t bonus = S[pos0 + count];
    if (pos0 + count + 9 >= (int)S.size()) break;
    ops::StepIn in{};
    for (int j = 0; j < R; ++j) in.tokens[j] = rows[j], in.pos[j] = pos0 + j;
    in.rows = R, in.nsess = 1, in.step = (uint32_t)(100 + i), in.spec = ops::kSpecVerify, in.thresh = thresh, in.max_drafts = ops::kDrafts;
    in.pos_end = pos_end, in.force = -1, in.gate = ops::kGateThresh, in.copy = kRows | kAdapt, in.copy_min = kOrder;
    put_in(din, in);
    ops::SpecState ss{};
    ss.count = count, ss.pos0 = pos0, ss.bonus = bonus;
    CUDA_CHECK(cudaMemcpy(dss, &ss, sizeof ss, cudaMemcpyHostToDevice));
    test::gate_one(din, dss, ddr, dsv, outs, cp, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const ops::SampleOut& o = outs[in.step % ops::kOutSlots];
    ref.run(L, pos0, count, rows.data(), bonus, thresh, pos_end, kOrder);
    Taken one[1] = {ref.tk};
    fold_all(L, one, 1);
    Learn dl;
    std::vector<UnitLearn> du;
    ix.learn_copy(&dl, &du);
    check(same_learn(dl, L), "the shared cells equal the host reference", i);
    check(same_unit(du[0], ref.ul), "the conversation's counts and the pending record equal the host reference", i);
    check(o.copy_obs[0] == ref.obs(), "the observation word equals the host reference", i);
    check(o.next_rows == 1 + ref.n_copy && o.next_tok[0] == bonus, "the rows chosen equal the host reference", i);
    for (int j = 0; j < ref.n_copy; ++j) check(o.next_tok[1 + j] == ref.ctok[j], "a copy row's token equals the host reference", i);
    for (int b = 0; b < kBuckets; ++b)
      check(o.copy_chance[b] == round_u32(fmul_rn(L.chance[b][0], 65535.f)), "the published chance equals the host reference", i);
    const Obs ob = unpack_obs(o.copy_obs[0]);
    if (ob.taken) C.scored[ob.bucket]++, C.first_right[ob.bucket] += (ob.landed >= 1 || ob.fr == 1) ? 1 : 0;
    rows.assign(o.next_tok, o.next_tok + o.next_rows);
    pos0 = o.next_pos0;
  }
  std::printf("%s: %ld proposals scored by the kernel\n", name, C.scored[0] + C.scored[1] + C.scored[2] + C.scored[3]);
  cudaFree(din), cudaFree(dss), cudaFree(ddr), cudaFree(dsv), cudaFreeHost(outs);
  return C;
}

// ---- 2. the batch kernel with entries that join and leave: 2 entries, and 17, 24 and 32 (a step takes every decoder; the gate's copy part
// has one thread an entry, shared arrays by kMaxSess and the outcomes folded in entry order). A step holds at most 8 entries' rows at once
// (8 rows each, kMaxRows 64), the entries rotating in and out of it. ----
void run_batch(cudaStream_t st, int kE) {
  std::vector<std::vector<int32_t>> S(kE);
  for (int k = 0; k < kE; ++k) S[k] = k % 2 ? stream(30000, 40, 60, 150) : stream(30000, 40, 80, 20);
  const std::vector<int> ctx(kE, 30064);
  Index ix(ctx.data(), kE, (size_t)16 << 20, st);
  Learn L;
  learn_init(&L, prior_table());
  std::vector<Ref> ref;
  ref.reserve(kE);
  std::vector<std::vector<int32_t>> rows(kE);
  std::vector<int> pos0(kE);
  const int prompt = 200;
  for (int k = 0; k < kE; ++k) {
    const std::vector<int32_t> pr(S[k].begin(), S[k].begin() + prompt);
    ix.set_tokens(k, 0, prompt, pr.data(), st);
    ref.emplace_back(ix.view(k));
    ref[k].h.set(pr);
    rows[k] = {S[k][prompt]};
    pos0[k] = prompt;
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  ops::StepIn* din = new_in();
  ops::SpecState* dss;
  int *dtok, *drow0;
  float* dsurv;
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMalloc(&dss, sizeof(ops::SpecState) * ops::kMaxSess));
  CUDA_CHECK(cudaMalloc(&dtok, sizeof(int) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMalloc(&dsurv, sizeof(float) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMalloc(&drow0, sizeof(int) * ops::kMaxSess));
  CUDA_CHECK(cudaMemset(dss, 0, sizeof(ops::SpecState) * ops::kMaxSess));
  CUDA_CHECK(cudaMemset(dtok, 0, sizeof(int) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMemset(dsurv, 0, sizeof(float) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMallocHost(&outs, sizeof(ops::SampleOut) * ops::kOutSlots));
  std::memset(outs, 0xAB, sizeof(ops::SampleOut) * ops::kOutSlots);  // stale words from other steps: the kernel must overwrite every one it owns
  const float thresh = 0.30f;
  const int pos_end = 29900;
  long idle_words_nonzero = 0, steps_run = 0;
  for (int i = 0; i < 1500; ++i) {
    std::vector<char> on(kE, 0);
    if (kE == 2) {
      on[0] = rnd() % 4 != 0, on[1] = rnd() % 3 != 0;  // entries join and leave the step
      if (!on[0] && !on[1]) on[rnd() % 2] = true;
    } else {  // up to 8 entries on, from a window that moves round the entries (every entry comes back), each on with chance 3 in 4
      int taken = 0;
      for (int q = 0; q < kE && taken < 8; ++q) {
        const int k = (i * 3 + q) % kE;
        if (rnd() % 4 != 0) on[k] = 1, ++taken;
      }
      if (!taken) on[(i * 3) % kE] = 1;
    }
    ops::StepIn in{};
    std::vector<ops::SpecState> ss(kE);
    int row0[ops::kMaxSess] = {}, r = 0;
    bool room = true;
    for (int k = 0; k < kE; ++k) {
      if (!on[k]) continue;
      const int R = (int)rows[k].size();
      int acc = 0;
      while (acc < R - 1 && rows[k][acc + 1] == S[k][pos0[k] + acc + 1]) ++acc;
      ss[k].count = acc + 1, ss[k].pos0 = pos0[k], ss[k].bonus = S[k][pos0[k] + acc + 1];
      if (pos0[k] + acc + 12 >= (int)S[k].size() || pos0[k] + acc + 12 >= pos_end) room = false;
      row0[k] = r;
      for (int j = 0; j < R; ++j) in.tokens[r + j] = rows[k][j], in.pos[r + j] = pos0[k] + j, in.sess[r + j] = k, in.slot[r + j] = k;
      r += R;
    }
    if (!room) break;
    in.rows = r, in.nsess = kE, in.step = (uint32_t)(500 + i), in.spec = ops::kSpecVerify, in.sbatch = 1, in.force = -1;
    in.gate = ops::kGateThresh, in.copy = kRows | kAdapt, in.copy_min = kOrder, in.rbudget = kE == 2 ? kDecodeRows : 64;  // room for 8 entries of 8 rows: the budget never decides (the reference has none); 0 would ask for no copy rows
    for (int k = 0; k < kE; ++k)
      in.sess_on[k] = on[k] ? 1 : 0, in.sess_slot[k] = k, in.scap[k] = ops::kDrafts, in.spos_end[k] = pos_end, in.sthresh[k] = thresh;
    put_in(din, in);
    // ss of an entry that did not run is what its last run left it: the device keeps it, the test only writes the entries that run
    for (int k = 0; k < kE; ++k)
      if (on[k]) CUDA_CHECK(cudaMemcpy(dss + k, &ss[k], sizeof(ops::SpecState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(drow0, row0, sizeof row0, cudaMemcpyHostToDevice));
    test::gate_batch(din, dss, dtok, 8, dsurv, 8, outs, Args{ix.dev(), drow0}, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const ops::SampleOut& o = outs[in.step % ops::kOutSlots];
    std::vector<Taken> tk(kE);
    for (int k = 0; k < kE; ++k) {
      if (!on[k]) continue;
      ref[k].run(L, ss[k].pos0, ss[k].count, in.tokens + row0[k], ss[k].bonus, thresh, pos_end, kOrder);
      tk[k] = ref[k].tk;
    }
    fold_all(L, tk.data(), kE);
    Learn dl;
    std::vector<UnitLearn> du;
    ix.learn_copy(&dl, &du);
    check(same_learn(dl, L), "batch: the shared cells equal the host reference", i);
    for (int k = 0; k < ops::kMaxSess; ++k) {
      if (k < kE && on[k]) {
        check(o.copy_obs[k] == ref[k].obs(), "batch: an entry's observation word equals the host reference", i);
        check(same_unit(du[k], ref[k].ul), "batch: an entry's counts and pending record equal the host reference", i);
        check(o.next_srows[k] == 1 + ref[k].n_copy, "batch: an entry's rows equal the host reference", i);
        rows[k].assign(o.next_stok[k], o.next_stok[k] + o.next_srows[k]);
        pos0[k] = o.next_spos0[k];
      } else {
        idle_words_nonzero += o.copy_obs[k] != 0;  // an entry that did not run, or does not exist, says nothing
      }
    }
    ++steps_run;
  }
  check(idle_words_nonzero == 0, "batch: every word of an entry that did not run is 0 on every step");
  std::printf("batch: %ld steps, entries joining and leaving; %ld words of idle entries not 0\n", steps_run, idle_words_nonzero);
  cudaFree(din), cudaFree(dss), cudaFree(dtok), cudaFree(dsurv), cudaFree(drow0), cudaFreeHost(outs);
}

// ---- 3. the attach reset ----
void run_attach(cudaStream_t st) {
  const int ctx[2] = {4096, 4096};
  Index ix(ctx, 2, (size_t)4 << 20, st);
  // the mode bit is read at construction: without DSGB10_COPY_ADAPT in the environment attach does nothing, which this checks too
  const bool adapt = (mode() & kAdapt) != 0;
  UnitLearn mark{};
  mark.sess.n = 5, mark.sess.miss = 2, mark.sess.exp16 = 777;
  UnitLearn* dev_ul = reinterpret_cast<UnitLearn*>(reinterpret_cast<uint8_t*>(ix.dev()) + offsetof(Dev, ul));
  CUDA_CHECK(cudaMemcpy(dev_ul, &mark, sizeof mark, cudaMemcpyHostToDevice));
  ix.attach(0, 41, st);  // a new handle
  Learn L;
  std::vector<UnitLearn> u;
  CUDA_CHECK(cudaStreamSynchronize(st));
  ix.learn_copy(&L, &u);
  check(adapt ? u[0].sess.n == 0 : u[0].sess.n == 5, "attach with a new handle clears the counts (with DSGB10_COPY_ADAPT=1 in the environment; else it leaves them)");
  CUDA_CHECK(cudaMemcpy(dev_ul, &mark, sizeof mark, cudaMemcpyHostToDevice));
  ix.attach(0, 41, st);  // the same handle again
  CUDA_CHECK(cudaStreamSynchronize(st));
  ix.learn_copy(&L, &u);
  check(u[0].sess.n == 5 && u[0].sess.exp16 == 777, "attach with the same handle keeps the counts");
  std::printf("attach: tested with %s\n", adapt ? "DSGB10_COPY_ADAPT=1 (the reset)" : "the switch off (nothing to reset): run again with DSGB10_COPY_ADAPT=1 DSGB10_COPY=1");
}

// ---- 4. the cost ----
void time_kernels(cudaStream_t st) {
  const std::vector<int32_t> S = stream(30000, 40, 80, 20);
  const int ctx[2] = {30064, 30064};
  Index ix(ctx, 2, (size_t)16 << 20, st);
  const std::vector<int32_t> pr(S.begin(), S.begin() + 2000);
  for (int k = 0; k < 2; ++k) ix.set_tokens(k, 0, 2000, pr.data(), st);
  ops::StepIn* din = new_in();
  ops::SpecState* dss;
  int *ddr, *drow0;
  float* dsv;
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMalloc(&dss, sizeof(ops::SpecState) * ops::kMaxSess));
  CUDA_CHECK(cudaMalloc(&ddr, sizeof(int) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMalloc(&dsv, sizeof(float) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMalloc(&drow0, sizeof(int) * ops::kMaxSess));
  CUDA_CHECK(cudaMemset(ddr, 0, sizeof(int) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMemset(dsv, 0, sizeof(float) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMemset(drow0, 0, sizeof(int) * ops::kMaxSess));
  CUDA_CHECK(cudaMallocHost(&outs, sizeof(ops::SampleOut) * ops::kOutSlots));
  std::memset(outs, 0, sizeof(ops::SampleOut) * ops::kOutSlots);
  ops::SpecState ss[2] = {};
  for (int k = 0; k < 2; ++k) ss[k].count = 3, ss[k].pos0 = 1990, ss[k].bonus = S[1993];
  CUDA_CHECK(cudaMemcpy(dss, ss, sizeof ss, cudaMemcpyHostToDevice));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  const int kLaunches = 2000;
  double us[2][2];  // [batch][adapt]
  for (int batch = 0; batch < 2; ++batch)
    for (int adapt = 0; adapt < 2; ++adapt) {
      ops::StepIn in{};
      for (int j = 0; j < 8; ++j) in.tokens[j] = S[1990 + j], in.pos[j] = 1990 + j;
      in.rows = batch ? 8 : 4, in.nsess = batch ? 2 : 1, in.step = 900, in.spec = ops::kSpecVerify, in.thresh = 0.30f, in.max_drafts = ops::kDrafts;
      in.pos_end = 29900, in.force = -1, in.gate = ops::kGateThresh, in.copy = kRows | (adapt ? kAdapt : 0), in.copy_min = kOrder;
      in.sbatch = batch;
      for (int k = 0; k < 2; ++k) in.sess_on[k] = 1, in.sess_slot[k] = k, in.scap[k] = ops::kDrafts, in.spos_end[k] = 29900, in.sthresh[k] = 0.30f;
      in.rbudget = batch ? kDecodeRows : 0;
      put_in(din, in);
      const int row0[2] = {0, 4};
      CUDA_CHECK(cudaMemcpy(drow0, row0, sizeof row0, cudaMemcpyHostToDevice));
      cudaGraph_t g;
      cudaGraphExec_t ge;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < kLaunches; ++i) {
        if (batch) test::gate_batch(din, dss, ddr, 8, dsv, 8, outs, Args{ix.dev(), drow0}, st);
        else test::gate_one(din, dss, ddr, dsv, outs, Args{ix.dev(), nullptr}, st);
      }
      CUDA_CHECK(cudaStreamEndCapture(st, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
      CUDA_CHECK(cudaGraphLaunch(ge, st));  // warm
      CUDA_CHECK(cudaStreamSynchronize(st));
      double best = 1e30;
      for (int rep = 0; rep < 5; ++rep) {
        CUDA_CHECK(cudaEventRecord(e0, st));
        CUDA_CHECK(cudaGraphLaunch(ge, st));
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, 1000.0 * ms / kLaunches);
      }
      us[batch][adapt] = best;
      cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
    }
  std::printf("cost, microseconds a launch (best of 5 graphs of %d launches, a stream of phrases, state evolving): one-session off %.2f on %.2f (+%.2f); "
              "batch off %.2f on %.2f (+%.2f)\n", kLaunches, us[0][0], us[0][1], us[0][1] - us[0][0], us[1][0], us[1][1], us[1][1] - us[1][0]);
  cudaFree(din), cudaFree(dss), cudaFree(ddr), cudaFree(dsv), cudaFree(drow0), cudaFreeHost(outs);
}

}  // namespace

// The confidence put right by what came of the checked drafts (spec_batch.h Trust): both gate kernels against the same rule on the host, step after step; high units
// as well, sessions of the three kinds, a session that leaves the step for a while. Which drafts are checked, what is learned and what waits.
void run_trust(cudaStream_t st, bool batch) {
  const int kE = batch ? 6 : 1, units[6] = {batch ? 3 : 90, 70, 0, 100, 127, 64};
  ops::StepIn* din;
  ops::SpecState* dss;
  int *dtok, *drow0;
  float* dsurv;
  ops::Trust* dtr;
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMalloc(&din, sizeof(ops::StepIn)));
  CUDA_CHECK(cudaMalloc(&dss, sizeof(ops::SpecState) * ops::kMaxSess));
  CUDA_CHECK(cudaMalloc(&dtok, sizeof(int) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMalloc(&dsurv, sizeof(float) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMalloc(&drow0, sizeof(int) * ops::kMaxSess));
  CUDA_CHECK(cudaMalloc(&dtr, sizeof(ops::Trust)));
  CUDA_CHECK(cudaMallocHost(&outs, sizeof(ops::SampleOut) * ops::kOutSlots));
  CUDA_CHECK(cudaMemset(dss, 0, sizeof(ops::SpecState) * ops::kMaxSess));
  CUDA_CHECK(cudaMemset(dtok, 0, sizeof(int) * ops::kMaxSess * 8));
  CUDA_CHECK(cudaMemset(drow0, 0, sizeof(int) * ops::kMaxSess));
  auto h = std::make_unique<ops::Trust>(), d = std::make_unique<ops::Trust>();
  std::memset(h.get(), 0, sizeof *h);
  ops::trust_start(*h);
  CUDA_CHECK(cudaMemcpy(dtr, h.get(), sizeof *h, cudaMemcpyHostToDevice));
  const int made = batch ? ops::kBatchDrafts : ops::kDrafts;
  const float thresh = .4f;
  int pos[6] = {100, 200, 300, 400, 500, 600}, rows[6] = {1, 1, 1, 1, 1, 1};
  bool same_rows = true, same_cells = true, same_pend = true;
  for (int i = 0; i < 400; ++i) {
    ops::StepIn in{};
    std::vector<ops::SpecState> ss(ops::kMaxSess);
    std::vector<float> sv(ops::kMaxSess * 8, 0.f);
    int r = 0, want[6] = {};
    bool on[6] = {};
    ops::TrustSum sum[ops::Trust::kKinds]{};
    ops::Trust next = *h;
    for (int k = 0; k < kE; ++k) {
      if (batch && rnd() % 5 == 0) continue;
      on[k] = true;
      ss[k].pos0 = pos[k], ss[k].count = 1 + (int)(rnd() % rows[k]), ss[k].bonus = 5;
      for (int j = 0; j < rows[k]; ++j, ++r) in.tokens[r] = 9, in.pos[r] = pos[k] + j, in.sess[r] = k, in.slot[r] = units[k];
      const int P = ss[k].pos0 + ss[k].count, kind = batch ? k % 3 : i / 140;
      in.samp[k].temperature = kind ? 1.f : 0.f, in.samp[k].top_k = kind == 1 ? ops::kSampGumbel : 0;
      float s = 1.f, x[ops::kLongDrafts], c[ops::kLongDrafts];
      for (int j = 0; j < made; ++j) c[j] = sv[8 * k + j] = s *= .55f + .0044f * (float)(rnd() % 100);
      const ops::Trust::Pend& pd = h->pend[units[k]];
      if (pd.n > 0 && pd.pos == ss[k].pos0) ops::trust_seen(h->c[pd.kind], pd.x, pd.n, ss[k].count - 1, sum[pd.kind]);
      ops::trust_apply(*h, kind, c, made, x);
      while (want[k] < made && c[want[k]] >= thresh) ++want[k];
      ops::Trust::Pend& np = next.pend[units[k]];
      np.pos = P, np.n = want[k], np.kind = kind;
      for (int j = 0; j < ops::kLongDrafts; ++j) np.x[j] = j < want[k] ? x[j] : 0.f;
      in.sess_on[k] = 1;
    }
    if (!r) continue;
    in.rows = r, in.nsess = kE, in.step = (uint32_t)(900 + i), in.spec = ops::kSpecVerify, in.sbatch = batch, in.force = -1, in.gate = ops::kGateThresh, in.thresh = thresh;
    in.max_drafts = ops::kDrafts, in.pos_end = 1 << 20;
    const bool tight = batch && i % 3 == 0;  // fewer rows than the drafts want: the budget drops the least likely ones, and only the checked ones wait for an outcome
    in.rbudget = tight ? 12 : 0;
    for (int k = 0; k < kE; ++k) in.sess_slot[k] = units[k], in.scap[k] = ops::kLongDrafts, in.spos_end[k] = 1 << 20, in.sthresh[k] = thresh;
    put_in(din, in);
    for (int k = 0; k < kE; ++k)
      if (on[k]) CUDA_CHECK(cudaMemcpy(dss + k, &ss[k], sizeof(ops::SpecState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsurv, sv.data(), sv.size() * 4, cudaMemcpyHostToDevice));
    if (batch) test::gate_batch(din, dss, dtok, 8, dsurv, 8, outs, Args{}, st, dtr);
    else test::gate_one(din, dss, dtok, dsurv, outs, Args{}, st, dtr);
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int kd = 0; kd < ops::Trust::kKinds; ++kd) ops::trust_learn(next.c[kd], sum[kd]);
    *h = next;
    CUDA_CHECK(cudaMemcpy(d.get(), dtr, sizeof *d, cudaMemcpyDeviceToHost));
    const ops::SampleOut& o = outs[in.step % ops::kOutSlots];
    int total = 0;
    for (int kd = 0; kd < ops::Trust::kKinds; ++kd)
      for (int j = 0; j < ops::Trust::kDepths; ++j) same_cells = same_cells && std::fabs(d->c[kd][j].b - h->c[kd][j].b) < 2e-3f && std::fabs(d->c[kd][j].h - h->c[kd][j].h) < .05f * h->c[kd][j].h;
    for (int k = 0; k < kE; ++k) {
      if (!on[k]) continue;
      const int got = batch ? o.next_srows[k] : o.next_rows;
      ops::Trust::Pend& b = h->pend[units[k]];
      const ops::Trust::Pend& a = d->pend[units[k]];
      total += got;
      same_rows = same_rows && (tight ? got >= 1 && got <= 1 + want[k] : got == 1 + want[k]);
      b.n = got - 1;
      for (int j = b.n; j < ops::kLongDrafts; ++j) b.x[j] = 0.f;
      same_pend = same_pend && a.pos == b.pos && a.n == b.n && a.kind == b.kind;
      for (int j = 0; j < b.n; ++j) same_pend = same_pend && std::fabs(a.x[j] - b.x[j]) < 1e-3f;
      pos[k] += ss[k].count, rows[k] = got;
    }
    same_rows = same_rows && (!tight || total <= 12);
    if (!same_rows || !same_cells || !same_pend) break;
  }
  const char* w = batch ? "shared steps" : "one session's steps";
  std::printf("trust, %s: offsets %+.2f %+.2f %+.2f\n", w, h->c[0][0].b, h->c[1][0].b, h->c[2][0].b);
  check(same_rows, "trust: the drafts checked equal the host's", batch);
  check(same_pend, "trust: what waits for its outcome equals the host's, by unit", batch);
  check(same_cells, "trust: what is learned equals the host's", batch);
  check(std::fabs(h->c[1][0].b - .42f) > .01f, "trust: something was learned", batch);
}

// 5. with_rows against every choice; the control: without them
void run_join(cudaStream_t st) {
  ops::StepIn* din;
  ops::SpecState* dss;
  int* dtok;
  float* dsurv;
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMalloc(&din, sizeof *din));
  CUDA_CHECK(cudaMalloc(&dss, ops::kMaxSess * sizeof *dss));
  CUDA_CHECK(cudaMalloc(&dtok, ops::kMaxSess * 8 * 4));
  CUDA_CHECK(cudaMalloc(&dsurv, ops::kMaxSess * 8 * 4));
  CUDA_CHECK(cudaHostAlloc(&outs, ops::kOutSlots * sizeof *outs, 0));
  CUDA_CHECK(cudaMemset(dtok, 0, ops::kMaxSess * 8 * 4));
  const float wcost[4] = {15.5f, 3.33f, 57.f, 1.1f}, none[4] = {};
  constexpr int K = ops::kBatchDrafts;
  int best_n = 0, blind = 0, runs = 0;
  for (int i = 0; i < 600; ++i) {
    const int S = 1 + i % 3, others = (int)(rnd() % 60);
    const float tok = .7f * (float)others;
    ops::StepIn in{};
    std::vector<ops::SpecState> ss(ops::kMaxSess);
    std::vector<float> sv(ops::kMaxSess * 8, 0.f);
    for (int k = 0; k < S; ++k) {
      ss[k].pos0 = 99, ss[k].count = 1, ss[k].bonus = 5;
      in.tokens[k] = 9, in.pos[k] = 99, in.sess[k] = k, in.sess_on[k] = 1, in.sess_slot[k] = in.slot[k] = k;
      in.scap[k] = K, in.spos_end[k] = 1 << 20, in.sthresh[k] = 0.f;
      float s = 1.f;
      for (int j = 0; j < K; ++j) sv[8 * k + j] = s *= .4f + .0059f * (float)(rnd() % 100);
    }
    in.rows = in.nsess = S, in.step = (uint32_t)i, in.spec = ops::kSpecGiven, in.sbatch = 1, in.force = -1, in.gate = ops::kGateThresh;
    in.max_drafts = K, in.pos_end = 1 << 20, in.rbudget = i % 2 ? 120 : 16;
    std::copy(wcost, wcost + 4, in.wcost);
    const int room = std::min(in.rbudget, dspark::Draft::accept_room(S));
    float top = 0.f;
    std::vector<int> want(S), n(S);
    for (int c = 0, all = (int)std::pow(K + 1, S); c < all; ++c) {
      int R = S;
      float e = tok + (float)S;
      for (int k = 0, v = c; k < S; ++k, v /= K + 1) {
        n[k] = v % (K + 1), R += n[k];
        for (int j = 0; j < n[k]; ++j) e += sv[8 * k + j];
      }
      if (const float r = e / ops::wide_step_price(wcost, none, S, others + R); R <= room && r > top) top = r, want = n;
    }
    for (const bool told : {true, false}) {
      put_in(din, in);
      CUDA_CHECK(cudaMemcpy(dss, ss.data(), S * sizeof(ops::SpecState), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dsurv, sv.data(), sv.size() * 4, cudaMemcpyHostToDevice));
      test::gate_batch(din, dss, dtok, 8, dsurv, 8, outs, Args{}, st, nullptr, told ? others : 0, told ? tok : 0.f);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const ops::SampleOut& o = outs[in.step % ops::kOutSlots];
      bool same = true;
      for (int k = 0; k < S; ++k) same = same && o.next_srows[k] == 1 + want[k];
      if (!others) continue;
      if (told) ++runs, best_n += same;
      else blind += same;
    }
  }
  std::printf("a pass beside others: the best choice in %d of %d, without their rows in %d\n", best_n, runs, blind);
  check(runs > 500 && best_n == runs, "join: the trim weighs the step the drafts join");
  check(blind < runs / 2, "join: the control without the others' rows chooses differently");
}

__global__ void k_mark(int* p, int v) { *p = v; }

// a queued step that gives way keeps the state
void run_yield(cudaStream_t st) {
  constexpr int kBodies = 16;
  const auto dev = [](size_t n) {
    void* p;
    CUDA_CHECK(cudaMalloc(&p, n));
    return p;
  };
  ops::StepIn* ring;
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMallocHost(&ring, ops::kInSlots * sizeof *ring));
  CUDA_CHECK(cudaMallocHost(&outs, ops::kOutSlots * sizeof *outs));
  ops::StepIn* const d = (ops::StepIn*)dev(sizeof *d);
  ops::SpecState* const ss = (ops::SpecState*)dev(ops::kMaxSess * sizeof *ss);
  uint32_t* const counter = (uint32_t*)dev(4);
  int* const mark = (int*)dev(8);
  int* const lists = (int*)dev((size_t)ops::kMaxSess * (2 + dspark::kMaxAcc + ops::kBatchDrafts) * 4);
  int* const drafts = (int*)dev((size_t)ops::kMaxSess * 8 * 4);
  float* const surv = (float*)dev((size_t)ops::kMaxSess * 16 * 4);
  CUDA_CHECK(cudaMemset(drafts, 0, (size_t)ops::kMaxSess * 8 * 4));
  CUDA_CHECK(cudaMemset(surv, 0, (size_t)ops::kMaxSess * 16 * 4));
  for (const bool shared : {false, true}) {
    cudaGraph_t g, cap;
    cudaGraphExec_t ge;
    cudaGraphConditionalHandle h, hp;
    CUDA_CHECK(cudaGraphCreate(&g, 0));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hp, g, 0, 0));
    std::vector<cudaGraphNode_t> tail;
    const auto section = [&](const auto& body) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), cudaStreamCaptureModeThreadLocal));
      body();
      cudaStreamCaptureStatus cs;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    };
    const auto marks = [&](cudaGraphConditionalHandle which, int at, int bodies) {
      cudaGraphNodeParams p{};
      p.type = cudaGraphNodeTypeConditional;
      p.conditional.handle = which, p.conditional.type = cudaGraphCondTypeSwitch, p.conditional.size = bodies;
      cudaGraphNode_t sw;
      CUDA_CHECK(cudaGraphAddNode(&sw, g, tail.data(), nullptr, tail.size(), &p));
      for (int b = 0; b < bodies; ++b) {
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, p.conditional.phGraph_out[b], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        k_mark<<<1, 1, 0, st>>>(mark + at, b + 1);
        CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      }
      tail.assign(1, sw);
    };
    section([&] {
      if (shared) test::step_in_shared(ring, counter, ss, d, outs, lists, nullptr, h, hp, st);
      else test::step_in(ring, counter, ss, d, outs, h, st);
    });
    marks(h, 0, kBodies);
    if (!shared) section([&] { test::dyn(d, ss, Args{}, hp, 4, st); });
    marks(hp, 1, shared ? kBodies : 2);
    section([&] {
      if (shared) test::gate_batch(d, ss, drafts, 8, surv, 16, outs, Args{nullptr, lists}, st), test::publish_shared(d, outs, st);
      else test::gate_one(d, ss, drafts, surv, outs, Args{}, st);
    });
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
    struct Ran {
      int body, pass;
      bool same;  // the spec state
      uint32_t seq, counter;
      int step_rows;
    };
    const auto ran = [&](uint32_t yields, uint32_t word, const std::vector<int>& words = {}, const std::vector<int>& stop = {}, int past = 0) {  // words: the step before's; past: a stale one behind them
      constexpr uint32_t kStep = 6;
      std::memset(ring, 0, ops::kInSlots * sizeof *ring), std::memset(outs, 0, ops::kOutSlots * sizeof *outs);
      ops::StepIn& in = ring[2];
      in.step = kStep, in.spec = ops::kSpecVerify, in.rows = 1, in.nsess = shared ? 3 : 1, in.sbatch = shared, in.pos_end = 1000, in.max_drafts = 5, in.force = -1, in.yields = yields;
      for (int k = 0; k < 3; ++k) in.sess_on[k] = 1, in.sess_slot[k] = k, in.scap[k] = 5, in.spos_end[k] = 1000;
      std::fill(in.fac, in.fac + model::kMaxRows, (int8_t)16), std::fill(in.sess_fac, in.sess_fac + ops::kMaxSess, (int8_t)16);
      ops::SampleOut& before = outs[(kStep - 1) % ops::kOutSlots];
      before.ctl = word, before.rows = (int)words.size(), outs[kStep % ops::kOutSlots].step_rows = 77;
      for (size_t j = 0; j < words.size(); ++j) before.row[j].token = words[j];
      if (past) before.row[words.size()].token = before.row[words.size() + 1].token = past;
      if (!shared) in.n_stop = (int)stop.size(), std::copy(stop.begin(), stop.end(), in.stop);
      std::vector<ops::SpecState> was(ops::kMaxSess), now(ops::kMaxSess);
      for (int k = 0; k < 3; ++k) {
        ops::SpecState& s = was[(size_t)k];
        s.count = 2, s.pos0 = 98 + 10 * k, s.bonus = 7 + k, s.next_rows = 3, s.next_pos0 = 100 + 10 * k;
        for (int j = 0; j < 3; ++j) s.next_tok[j] = 7 + k + 20 * j;
      }
      const uint32_t at = 2;
      const int none[2] = {};
      Ran r{};
      CUDA_CHECK(cudaMemcpyAsync(ss, was.data(), was.size() * sizeof was[0], cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(counter, &at, 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(mark, none, 8, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaGraphLaunch(ge, st));
      CUDA_CHECK(cudaMemcpyAsync(now.data(), ss, now.size() * sizeof now[0], cudaMemcpyDeviceToHost, st));
      int m[2];
      CUDA_CHECK(cudaMemcpyAsync(m, mark, 8, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(&r.counter, counter, 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      r.body = m[0], r.pass = m[1], r.same = !std::memcmp(was.data(), now.data(), was.size() * sizeof was[0]);
      r.seq = outs[kStep % ops::kOutSlots].seq, r.step_rows = outs[kStep % ops::kOutSlots].step_rows;
      return r;
    };
    constexpr uint32_t kPause = 1u << 31;
    const std::string who = shared ? "a shared step: " : "one reply's step: ";
    const Ran gone = ran(kPause, kPause | 5), other = ran(kPause, 5), never = ran(0, kPause);
    check(!gone.body && !gone.pass, (who + "behind a pause no body and no draft pass runs").c_str());
    check(gone.same, (who + "every byte of the spec state stays").c_str());
    check(gone.seq == 7 && gone.step_rows == 0 && gone.counter == 3, (who + "its end is told, with no rows").c_str());
    check(other.body == (shared ? 9 : 3) && other.pass && !other.same && other.seq == 7, (who + "without that bit it runs").c_str());
    check(never.body == other.body && never.pass == other.pass, (who + "one that does not yield runs behind a pause").c_str());
    if (!shared) {
      const auto runs = [&](const Ran& x) { return x.body == other.body && x.pass == other.pass && !x.same && x.step_rows != 0 && x.seq == 7; };
      const auto gone_too = [&](const Ran& x) { return !x.body && !x.pass && x.same && x.step_rows == 0 && x.seq == 7 && x.counter == 3; };
      std::vector<int> far(model::kMaxRows, 50), last = far, all(ops::kMaxSess);
      far[far.size() - 2] = 1, last.back() = 1;
      for (size_t k = 0; k < all.size(); ++k) all[k] = 900 + (int)k;
      check(gone_too(ran(0, 5, {50, 1, 60}, {9, 1})) && gone_too(ran(0, 5, {1, 60}, {1})) && gone_too(ran(0, 5, far, {9, 1})) && gone_too(ran(0, 5, {50, all.back(), 60}, all)) &&
                gone_too(ran(kPause, kPause, {50, 1, 60}, {1})),
            "one reply's step: behind a step that fed a stop token nothing runs");
      check(runs(ran(0, 5, {50, 60, 1}, {9, 1})) && runs(ran(0, 5, {1}, {1})) && runs(ran(0, 5, last, {9, 1})), "one reply's step: behind one whose last word is the stop token it runs, and feeds it");
      check(runs(ran(0, 5, {50, 1, 60}, {})) && runs(ran(0, 5, {50, 1, 60}, {9, 2})) && runs(ran(0, 5, {50, 60}, {1}, 1)), "one reply's step: without that word among the step's it runs");
    }
    cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
  }
  cudaFreeHost(ring), cudaFreeHost(outs);
  for (void* p : {(void*)d, (void*)ss, (void*)counter, (void*)mark, (void*)lists, (void*)drafts, (void*)surv}) cudaFree(p);
}

// The switch over the draft passes: which body runs for a step (0: none).
void run_dyn(cudaStream_t st) {
  ops::StepIn* din;
  ops::SpecState* dss;
  int* mark;
  CUDA_CHECK(cudaMalloc(&din, sizeof *din));
  CUDA_CHECK(cudaMalloc(&dss, sizeof *dss));
  CUDA_CHECK(cudaMalloc(&mark, sizeof *mark));
  cudaGraph_t g, body;
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  test::dyn(din, dss, Args{}, h, 4, st);
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &body));
  cudaGraphNodeParams p{};
  p.type = cudaGraphNodeTypeConditional;
  p.conditional.handle = h;
  p.conditional.type = cudaGraphCondTypeSwitch;
  p.conditional.size = 2;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &p));
  for (int b = 0; b < 2; ++b) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, p.conditional.phGraph_out[b], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    k_mark<<<1, 1, 0, st>>>(mark, b + 1);
    CUDA_CHECK(cudaStreamEndCapture(st, &body));
  }
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  const auto ran = [&](int kind, int max_drafts, int force, int count) {
    ops::StepIn in{};
    in.spec = kind, in.max_drafts = max_drafts, in.force = force, in.rows = count, in.pos_end = 1000;
    ops::SpecState ss{};
    ss.count = count, ss.pos0 = 100;
    const int none = 0;
    int m = -1;
    CUDA_CHECK(cudaMemcpyAsync(din, &in, sizeof in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(dss, &ss, sizeof ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(mark, &none, sizeof none, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaMemcpyAsync(&m, mark, sizeof m, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return m;
  };
  check(ran(ops::kSpecVerify, 5, -1, 1) == 1, "a verify step drafts, the short pass after no accepted draft");
  check(ran(ops::kSpecVerify, 5, -1, 6) == 2, "the long pass after five accepted drafts");
  check(ran(ops::kSpecGiven, 5, -1, 1) == 1, "a given step that may take drafts makes them");
  check(ran(ops::kSpecGiven, 0, 7, 1) == 1, "a forced step drafts for its reader");
  check(ran(ops::kSpecGiven, 0, -1, 1) == 0, "a given step that may take none makes none");
  check(ran(ops::kSpecGiven, 0, -1, 6) == 0, "nor after many rows");
  cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
  cudaFree(din), cudaFree(dss), cudaFree(mark);
}

int main() {
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  run_dyn(st);
  run_yield(st);
  // 1. a stream with phrases and little noise, and one whose copies mostly fail
  for (int variant = 0; variant < 2; ++variant) {
    const std::vector<int32_t> S = variant == 0 ? stream(40000, 40, 80, 20) : stream(40000, 40, 70, 400);
    const char* name = variant ? "one session, copies that fail" : "one session, phrases";
    run_single(name, S, 300, 6000, st);
  }
  for (const int entries : {2, 17, 24, 32}) {
    std::printf("batch of %d entries\n", entries);
    run_batch(st, entries);
  }
  run_attach(st);
  run_trust(st, true), run_trust(st, false);
  run_join(st);
  time_kernels(st);
  std::printf("copy_gate_test: %d checks, %d failures\n", checks, fails);
  return fails ? 1 : 0;
}
