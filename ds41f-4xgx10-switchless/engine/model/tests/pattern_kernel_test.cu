// Record drafts on the GPU against the host's rule. Not run by the build.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "common/check.h"
#include "dspark/dspark.h"
#include "model/copy_dev.h"
#include "model/pattern.h"

using namespace model;
using namespace model::pattern;

namespace {
uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd(uint32_t n) {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33) % n;
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, const std::string& name, int step) {
  ++checks;
  if (!ok && ++fails <= 20) std::printf("FAIL %s, step %d: %s\n", name.c_str(), step, what);
}
Numbers T;
void put(std::vector<int32_t>& v, const char* s) {
  while (*s) v.push_back(60000 + (unsigned char)*s++);
}
void put(std::vector<int32_t>& v, int64_t x) {
  int32_t t[8];
  int16_t c[8];
  v.insert(v.end(), t, t + write_number(T, x, digits_of(x), t, c, 8));
}
// 0: a rising number and its square, 1: two rising, 2: letters now and then, 3: image positions, 4: any text, 5: long runs of digits, 6: a digit at every second place
std::vector<int32_t> table(int kind, int n) {
  std::vector<int32_t> v;
  while (kind == 5 && (int)v.size() < n) {
    for (int j = 1 + rnd(rnd(4) ? 8 : 700); j > 0; --j) v.push_back(T.id[rnd(kNumbers)]);
    v.push_back(60000 + (int)rnd(2));
  }
  while (kind == 6 && (int)v.size() < n) v.push_back(60000), v.push_back(T.id[1]);
  for (int i = 900 + (int)rnd(200); (int)v.size() < n; ++i) {
    put(v, "{a:"), put(v, i), put(v, ",b:"), put(v, kind == 0 ? (int64_t)i * i : kind == 1 ? 3 * (int64_t)i : 7);
    if (kind == 2 && !rnd(6)) put(v, "xy");
    if (kind == 3 && !rnd(5)) v.insert(v.end(), 3, -1);
    if (kind == 4)
      for (int j = rnd(20); j > 0; --j) v.push_back(60000 + (int)rnd(30));
    put(v, "}\n");
  }
  return v;
}

template <typename D>
D* device(const D* from, size_t n = 1) {
  D* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(D)));
  if (from) CUDA_CHECK(cudaMemcpy(p, from, n * sizeof(D), cudaMemcpyHostToDevice));
  else CUDA_CHECK(cudaMemset(p, 0, n * sizeof(D)));
  return p;
}

int run(const std::string& name, const std::vector<int32_t>& S, int prompt, size_t arena, int wrong, cudaStream_t st) {
  const int ctx[1] = {(int)S.size() + 64};
  copy::Index ix(ctx, 1, arena, st);
  ix.set_tokens(0, 0, prompt, S.data(), st);
  static Numbers* dn = device(&T);
  static ops::StepIn* din = device<ops::StepIn>(nullptr);
  static ops::SpecState* dss = device<ops::SpecState>(nullptr);
  static int* ddr = device<int>(nullptr, ops::kDrafts);
  static float* dsv = device<float>(nullptr, ops::kDrafts);
  static Guess* dg = device<Guess>(nullptr);
  static ops::SampleOut* outs = [] {
    ops::SampleOut* p;
    CUDA_CHECK(cudaMallocHost(&p, sizeof(ops::SampleOut) * ops::kOutSlots));
    return p;
  }();
  Learn* dl = device<Learn>(nullptr, kMaxUnits);
  Learn l{};
  std::vector<int32_t> rows{S[prompt]};
  int pos0 = prompt, longer = 0;
  static int filled = 0;
  const int pos_end = (int)S.size() - 24;
  for (int i = 0; pos0 + 1 < pos_end; ++i) {
    int count = 1;
    while (count < (int)rows.size() && rows[count] == S[pos0 + count]) ++count;
    const int P = pos0 + count;
    ops::StepIn in{};
    for (int j = 0; j < (int)rows.size(); ++j) in.tokens[j] = rows[j], in.pos[j] = pos0 + j;
    in.rows = (int)rows.size(), in.nsess = 1, in.step = (uint32_t)i, in.spec = ops::kSpecVerify, in.thresh = .2f, in.max_drafts = ops::kDrafts;
    in.pos_end = pos_end, in.force = -1, in.gate = ops::kGateThresh, in.copy = copy::kRows | copy::kAdapt, in.copy_min = copy::kOrder;
    ops::SpecState ss{};
    ss.count = count, ss.pos0 = pos0, ss.bonus = S[P];
    int d[ops::kDrafts];
    float sv[ops::kDrafts];
    const bool whole = rnd(8) != 0, low = rnd(10) == 0;
    for (int j = 0; j < ops::kDrafts; ++j) d[j] = (int)rnd(100) < wrong ? 60001 : std::max(S[P + 1 + j], 0), sv[j] = whole || j < 5 ? (low ? .1f : 1.f - .05f * (float)j) : 0.f;
    const copy::Unit u = ix.view(0);  // before the step's own tokens are in it
    CUDA_CHECK(cudaMemcpy(din, &in, sizeof in, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dss, &ss, sizeof ss, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ddr, d, sizeof d, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv, sv, sizeof sv, cudaMemcpyHostToDevice));
    test::step(din, dss, ddr, dsv, outs, copy::Args{ix.dev(), nullptr}, dn, dg, dl, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    Guess g;
    CUDA_CHECK(cudaMemcpy(&g, dg, sizeof g, cudaMemcpyDeviceToHost));
    std::vector<int32_t> w(S.begin() + copy::lo(u), S.begin() + P + 1);
    const int made = whole ? ops::kLongDrafts : ops::kBatchDrafts;
    w.insert(w.end(), d, d + made);
    if ((int)w.size() > kWindow) w.erase(w.begin(), w.end() - kWindow);
    const int N = (int)w.size();
    std::vector<int16_t> c;
    for (int32_t t : w) c.push_back((int16_t)code_of(T, t));
    w.resize(N + kMost), c.resize(N + kMost);
    const int n = low ? 0 : guess(T, w.data(), c.data(), N);
    check((!n || g.pos == P) && g.n == n && std::equal(g.tok, g.tok + n, w.begin() + N), "the device's guess is the host's", name, i);
    const ops::SampleOut& o = outs[in.step % ops::kOutSlots];
    learn(l, true, pos0, count, ss.bonus);
    l.first = -1;
    int k = 0, take = 0;
    while (k < std::min(ops::kDrafts, pos_end - 1 - P) && sv[k] >= in.thresh) ++k;
    if (o.next_rows > 1 + copy::kMaxDrafts && o.next_rows < copy::kSoloLong) ++longer;
    if (o.next_rows < copy::kSoloLong) {  // no long copy step
      if (k == made && n > 0) {
        take = choose(l, n, k, pos_end - 1 - P, sv[k - 1], 1.f, in.step_ms, ops::kDrafts, kThresh, in.thresh);
        if (!take && o.next_rows == 1 + k) l.first = w[N];  // copy rows behind the chain: not scored
      }
      if (k == made && take) {
        check(o.next_rows == body_rows(1 + k + take), "the rows of the next step", name, i);
        if (o.next_rows > 1 + k + take) ++filled, check(o.next_tok[1 + k + take] == w[N + take], "one draft more", name, i);
        for (int j = 0; j < take; ++j) check(o.next_tok[1 + k + j] == w[N + j], "our drafts stand behind the drafter's", name, i);
      }
    }
    l.end = P, l.base = k, l.n = take;
    Learn got;
    CUDA_CHECK(cudaMemcpy(&got, dl, sizeof got, cudaMemcpyDeviceToHost));
    check(got.right == l.right && got.tried == l.tried && got.n == l.n && got.first == l.first && got.end == l.end, "what is learned", name, i);
    rows.assign(o.next_tok, o.next_tok + o.next_rows);
    pos0 = P;
  }
  CUDA_CHECK(cudaFree(dl));
  return longer;
}

// entries of a shared step, each with a table of its own
int run_shared(int S, int wrong, int copying, cudaStream_t st) {
  const std::string name = std::to_string(S) + " entries, " + std::to_string(wrong) + " % wrong drafts, " + std::to_string(copying) + " copying";
  const auto unsure = [&](int e) { return S > 8 && e >= 10; };  // as in prose: leaves room in the step
  std::vector<std::vector<int32_t>> T0;
  std::vector<int> ctx(S);
  for (int e = 0; e < S; ++e) T0.push_back(table(e % 5, 3000)), ctx[e] = 3064;
  for (int e = 0; e < copying; ++e)  // a passage again and again: long copies
    for (size_t i = 0; i < T0[e].size(); ++i) T0[e][i] = i < 250 ? 60000 + (int)rnd(30000) : T0[e][i - 250];
  copy::Index ix(ctx.data(), S, (size_t)64 << 20, st);
  for (int e = 0; e < S; ++e) ix.set_tokens(e, 0, 300 + 7 * e, T0[e].data(), st);
  Numbers* dn = device(&T);
  ops::StepIn* din = device<ops::StepIn>(nullptr);
  ops::SpecState* dss = device<ops::SpecState>(nullptr, ops::kMaxSess);
  int* dtok = device<int>(nullptr, 8 * ops::kMaxSess);
  float* dsv = device<float>(nullptr, 16 * ops::kMaxSess);
  int* drow0 = device<int>(nullptr, ops::kMaxSess);
  Guess* dg = device<Guess>(nullptr, ops::kMaxSess);
  Learn* dl = device<Learn>(nullptr, kMaxUnits);
  ops::SampleOut* outs;
  CUDA_CHECK(cudaMallocHost(&outs, sizeof(ops::SampleOut) * ops::kOutSlots));
  std::vector<std::vector<int32_t>> rows(S);
  std::vector<int> pos0(S);
  for (int e = 0; e < S; ++e) pos0[e] = 300 + 7 * e, rows[e] = {T0[e][pos0[e]]};
  int ours = 0, copies = 0, most = 0;
  for (int i = 0; i < 150; ++i) {
    ops::StepIn in{};
    std::vector<ops::SpecState> ss(ops::kMaxSess);
    std::vector<int> tok(8 * ops::kMaxSess), row0(ops::kMaxSess), P(S);
    std::vector<float> sv(16 * ops::kMaxSess);
    std::vector<copy::Unit> u;
    int R = 0;
    for (int e = 0; e < S; ++e) {
      const auto& t = T0[e];
      in.sess_on[e] = (i + e) % 7 != 0;
      in.sess_slot[e] = e, in.scap[e] = ops::kBatchDrafts, in.sthresh[e] = .2f;
      row0[e] = R;
      if (in.sess_on[e])
        for (int32_t x : rows[e]) in.tokens[R++] = x;
      int count = 1;
      while (count < (int)rows[e].size() && rows[e][count] == t[pos0[e] + count]) ++count;
      P[e] = pos0[e] + count;
      in.spos_end[e] = e < copying ? P[e] + 10 : (int)t.size() - 24;
      ss[e].count = count, ss[e].pos0 = pos0[e], ss[e].bonus = t[P[e]], ss[e].next_rows = (int)rows[e].size();
      for (int j = 0; j < ops::kBatchDrafts; ++j) tok[8 * e + j] = (int)rnd(100) < wrong ? 60001 : std::max(t[P[e] + 1 + j], 0), sv[16 * e + j] = unsure(e) ? .1f : 1.f - .05f * (float)j;
      u.push_back(ix.view(e));
    }
    in.rows = R, in.nsess = S, in.sbatch = 1, in.step = (uint32_t)i, in.spec = ops::kSpecVerify, in.force = -1, in.gate = ops::kGateThresh, in.rbudget = kMaxRows;
    in.copy = copy::kRows | copy::kAdapt | 1 << 10 | 2 << 8 | 40 << 16, in.copy_min = copy::kOrder;  // copy.h long_bits
    CUDA_CHECK(cudaMemcpy(din, &in, sizeof in, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dss, ss.data(), ss.size() * sizeof ss[0], cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv, sv.data(), sv.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(drow0, row0.data(), row0.size() * 4, cudaMemcpyHostToDevice));
    test::shared_step(din, dss, dtok, 8, dsv, 16, outs, copy::Args{ix.dev(), drow0}, dn, dg, dl, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<Guess> g(ops::kMaxSess);
    std::vector<Learn> l(kMaxUnits);
    CUDA_CHECK(cudaMemcpy(g.data(), dg, g.size() * sizeof g[0], cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(l.data(), dl, l.size() * sizeof l[0], cudaMemcpyDeviceToHost));
    const ops::SampleOut& o = outs[in.step % ops::kOutSlots];
    int total = 0, wide = 0;
    const int on = (int)std::count(in.sess_on, in.sess_on + S, 1);
    for (int e = 0; e < S; ++e) {
      if (!in.sess_on[e]) continue;
      const auto& t = T0[e];
      std::vector<int32_t> w(t.begin() + copy::lo(u[e]), t.begin() + P[e] + 1);
      w.insert(w.end(), tok.begin() + 8 * e, tok.begin() + 8 * e + ops::kBatchDrafts);
      if ((int)w.size() > kWindow) w.erase(w.begin(), w.end() - kWindow);
      const int N = (int)w.size(), K = ops::kBatchDrafts;
      std::vector<int16_t> c;
      for (int32_t x : w) c.push_back((int16_t)code_of(T, x));
      w.resize(N + kMost), c.resize(N + kMost);
      const int n = unsure(e) ? 0 : guess(T, w.data(), c.data(), N), r = o.next_srows[e];
      check(g[e].n == n && (!n || g[e].pos == P[e]) && std::equal(g[e].tok, g[e].tok + n, w.begin() + N), "shared: the device's guess is the host's", name, i);
      total += r, wide += r > 8, copies += r > 8 && l[e].n == 0;
      bool ok = r >= 1 && r <= ops::kSessTok && o.next_stok[e][0] == ss[e].bonus;
      if (l[e].n > 0) {
        ++ours, ok = ok && l[e].base == K && r == 1 + K + l[e].n;
        for (int j = 0; ok && j < K; ++j) ok = o.next_stok[e][1 + j] == tok[8 * e + j];
        for (int j = 0; ok && j < l[e].n; ++j) ok = o.next_stok[e][1 + K + j] == w[N + j];
      }
      check(ok, "shared: ours stand behind the entry's own drafts", name, i);
      check(l[e].end == P[e] && (l[e].n > 0 || l[e].first < 0 || l[e].first == w[N]), "shared: what waits for the verdict", name, i);
      rows[e].assign(o.next_stok[e], o.next_stok[e] + r), pos0[e] = P[e];
      if (pos0[e] + 60 > (int)t.size()) i = 150;  // this text is at its end
    }
    check(total <= std::min(in.rbudget, dspark::Draft::accept_room(on)), "shared: the rows of a step, and those the drafter accepts", name, i);
    most = std::max(most, wide);
  }
  check(S < 32 || most > 2, "shared: many entries, more than two of them long", name, most);
  check(!copying || copies > 40, "shared: long copies stood beside ours", name, copies);
  return ours;
}
}  // namespace

int main() {
  fill_numbers(T);
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  int longer = 0;
  for (int kind = 0; kind < 7; ++kind)
    for (int wrong : {0, 4, 40}) {
      const std::string name = "table " + std::to_string(kind) + ", " + std::to_string(wrong) + " % wrong drafts";
      const int n = run(name, table(kind, 5000), 200, (size_t)8 << 20, wrong, st);
      const int r = run(name + ", short ring", table(kind, 5000), 4000, (size_t)8 << 10, wrong, st);
      std::printf("%s: %d and %d longer steps\n", name.c_str(), n, r), longer += n + r;
    }
  for (int S : {2, 3, 8, 32})
    for (int wrong : {0, 10}) {
      const int n = run_shared(S, wrong, 0, st);
      std::printf("%d entries, %d %% wrong drafts: %d times in a step\n", S, wrong, n);
      check(n > 20 * std::min(S, 10), "shared: record drafts were used", "all", S);
    }
  for (int S : {4, 8, 32}) run_shared(S, 0, 1, st), run_shared(S, 0, 2, st);
  check(longer > 500, "record drafts were in many steps", "all", 0);
  std::printf("pattern_kernel_test: %d checks, %d failed\n", checks, fails);
  return fails != 0;
}
