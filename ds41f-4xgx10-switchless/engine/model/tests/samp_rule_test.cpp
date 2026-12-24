// The sampler's shared rules (model/samp_rule.h) and the draft module's copy of the noise (dspark/noise.h), on the host, no GPU.
// Holds:
//  H1  the certified head's row test: a row of T <= 1, top-p 1, no real top-k, no logprobs takes the certified bodies whether
//      or not it carries the Gumbel-path bit; a real top-k, a top-p or logprobs still keep a row off them
//  H2  which requests ride the Gumbel path, for modes 0, 1 and 2: mode 0 never; greedy never; mode 1 leaves a seeded truncated
//      request alone; a client value of 2^30 or more never reads as the bit; the real top-k survives the bit
//  H3  the Gumbel-max pick over 1 .. 64 kept tokens draws token i with probability exp(l_i / T) / sum (chi-square, p > 1e-4,
//      2,000,000 positions a case)
//  H4  the draft module's noise equals the sampler's bit for bit, and its path test equals the rule's
//  H5  the settings' parsers
//  H6  the noise's uniform stays inside the open interval (0, 1): the top bin, (2^24 - 1 + 0.5) / 2^24, rounds to 1.0 in float32,
//      where -log(-log(u)) is +inf and that id would win whatever its logit; it takes the float just under 1, and every other bin
//      keeps its bits; the draft module's copy the same
//  H7  a rank's candidates (cand_select, the rule k_sample computes): with more than 64 logits within 0.25 of the rank's max, its 64
//      best (logit descending, id ascending) and the cut at the next, never none, so the union and the top logprobs hold them;
//      every row whose bin 0 holds 64 or fewer gets the old rule's candidates and cut bit for bit (300 rows, NaN and -inf among them)
//  H8  a truncated row whose cut the candidates do not reach (samp_whole.h), 24,000 rows of 2,000 tokens over the spreads, temperatures,
//      top-k and top-p of a request, both draws, ties, -inf and NaN among them, against a sort of the whole row in double: the walk over
//      the union where trunc_settled holds, trunc_certain's token, and whole_draw's always, are the reference's; and whole_next's list
//      is the sorted row's
//  H9  whole_draw at the served size (129,280 tokens): flat rows, against the same reference
// Every row has its control: the wrong rule compiled into this test must FAIL the same check (reported as "control rejected").
// Command: samp_rule_test (exit 0 = all pass)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "dspark/noise.h"
#include "model/samp_rule.h"
#include "model/samp_whole.h"

using namespace model::ops;

namespace {

int fails = 0, checks = 0;
void check(bool ok, const char* what, long a = 0, long b = 0) {
  ++checks;
  if (ok) return;
  if (++fails <= 40) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
}

uint64_t g_rng = 0x2545F4914F6CDD1Dull;
uint64_t rnd64() {
  g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
  return g_rng;
}
double rnd01() { return (double)(rnd64() >> 11) * (1.0 / 9007199254740992.0); }

// ---- H1 ---------------------------------------------------------------------------------------------------------------
// the predicate before the bit existed: `!(top_k > 0)`
bool old_cert(int32_t n_top, float T, float top_p, int32_t top_k, bool cert_samp) {
  return n_top <= 0 && (!(T > 0.f) || (cert_samp && T <= 1.f && !(top_k > 0) && !(top_p < 1.f)));
}
template <class F>
int h1(F rule) {
  int bad = 0;
  const float Ts[] = {0.f, 0.3f, 1.f, 1.2f};
  const float Ps[] = {1.f, 0.95f};
  const int32_t Ks[] = {-1, 0, 5, 1 << 20, (1 << 30) - 1};
  for (float T : Ts)
    for (float P : Ps)
      for (int32_t k : Ks)
        for (int32_t flag : {0, (int32_t)kSampGumbel})
          for (int nt : {0, 1})
            for (int cs : {0, 1}) {
              const int32_t top_k = k > 0 ? (k | flag) : flag;  // a request's StepSamp::top_k
              const bool real_k = k > 0;
              // the expectation, from the contract: logprobs keep a row off; greedy is certified; a sampled row needs
              // cert_samp, T <= 1, no real top-k and no top-p (the bit alone changes nothing)
              const bool want = nt == 0 && (!(T > 0.f) || (cs && T <= 1.f && !real_k && !(P < 1.f)));
              if (rule(nt, T, P, top_k, cs != 0) != want) ++bad;
            }
  return bad;
}

// ---- H2 ---------------------------------------------------------------------------------------------------------------
// a client's top-k as the request path clamped it before the bit existed
int32_t old_clamp(uint32_t v) { return (int32_t)std::min<uint32_t>(v, 1u << 30); }
// the rule as the old clamp would feed it: no clamp inside, the bit set from the (already clamped) value
int32_t ctl_gsample(int mode, int32_t top_k, float T, float top_p, bool seeded) {
  if (mode <= 0) return top_k;
  const bool trunc = top_k > 0 || top_p < 1.f;
  return T > 0.f && (mode >= 2 || !seeded || !trunc) ? (top_k | kSampGumbel) : top_k;
}
template <class F, class C>
int h2(F rule, C clamp) {
  int bad = 0;
  const uint32_t clients[] = {0u, 5u, (1u << 30) - 1u, 1u << 30, 0x7FFFFFFFu, 0xFFFFFFFFu};
  for (int mode = 0; mode <= 2; ++mode)
    for (float T : {0.f, 0.7f, 1.f})
      for (int seeded = 0; seeded < 2; ++seeded)
        for (float P : {1.f, 0.95f})
          for (uint32_t v : clients) {
            const int32_t k = clamp(v);
            const int32_t r = rule(mode, k, T, P, seeded != 0);
            const int32_t k_exp = (int32_t)std::min<uint32_t>(v, (1u << 30) - 1u);  // 0 stays 0
            const bool trunc = k_exp > 0 || P < 1.f;
            const bool flag_exp = mode > 0 && T > 0.f && (mode == 2 || !seeded || !trunc);
            if (samp_top_k(r) != k_exp) ++bad;
            if (samp_gumbel(r, T) != flag_exp) ++bad;
            if (r < 0) ++bad;  // the field stays a non-negative int
          }
  return bad;
}

// ---- H3 ---------------------------------------------------------------------------------------------------------------
// the regularised upper incomplete gamma Q(a, x) (series below a + 1, continued fraction above)
double gamma_q(double a, double x) {
  if (x <= 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; ++n) {
      ap += 1, del *= x / ap, sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1.0 / b, h = d;
  for (int i = 1; i < 1000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b, d = std::fabs(d) < 1e-300 ? 1e-300 : d;
    c = b + an / c, c = std::fabs(c) < 1e-300 ? 1e-300 : c;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-14) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

struct Pick {  // the rule under test: the index it picks among n tokens
  int (*fn)(const float*, const int*, int, float, uint64_t, int keep);
  const char* name;
};
int pick_real(const float* uv, const int* ui, int keep, float invT, uint64_t base, int) { return gumbel_pick(uv, ui, keep, invT, base); }
int pick_no_invT(const float* uv, const int* ui, int keep, float, uint64_t base, int) { return gumbel_pick(uv, ui, keep, 1.f, base); }
// the pick over one token more than are kept: the scored arrays hold keep + 1 tokens
int pick_keep_plus_1(const float* uv, const int* ui, int keep, float invT, uint64_t base, int) { return gumbel_pick(uv, ui, keep + 1, invT, base); }

// returns the smallest p over the cases (1.0 when every case drew exactly the kept tokens); fills *extra with picks past keep
double h3_case(int keep, float T, Pick rule, long N, long* extra, bool plus1) {
  std::vector<float> uv(keep + 1);
  std::vector<int> ui(keep + 1);
  // distinct ids, logits spread over [-3, 3] (every kept token's probability at T = 0.7 stays above 1e-5)
  for (int i = 0; i <= keep; ++i) {
    ui[i] = (int)(rnd64() % 129280);
    for (int j = 0; j < i; ++j)
      if (ui[j] == ui[i]) ui[i] = (ui[i] + 1) % 129280, j = -1;
    uv[i] = (float)(rnd01() * 6.0 - 3.0);
  }
  std::vector<double> p(keep);
  double z = 0;
  for (int i = 0; i < keep; ++i) p[i] = std::exp((double)uv[i] / T), z += p[i];
  for (int i = 0; i < keep; ++i) p[i] /= z;
  std::vector<long> cnt(keep + 1, 0);
  const uint64_t seed = rnd64();
  const float invT = 1.f / T;
  for (long n = 0; n < N; ++n) {
    const uint64_t base = noise_base(seed, (int)n);
    const int k = rule.fn(uv.data(), ui.data(), keep, invT, base, keep);
    ++cnt[k < keep + 1 ? k : keep];
  }
  *extra = plus1 ? cnt[keep] : 0;
  // bins: tokens in order, pooling any whose expected count is under 5 into one
  double chi = 0;
  int bins = 0;
  double pool_e = 0;
  long pool_o = 0;
  for (int i = 0; i < keep; ++i) {
    const double e = p[i] * N;
    if (e < 5) pool_e += e, pool_o += cnt[i];
    else chi += (cnt[i] - e) * (cnt[i] - e) / e, ++bins;
  }
  if (pool_e >= 5) chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e, ++bins;
  if (bins < 2) return keep == 1 ? (cnt[0] == N ? 1.0 : 0.0) : 1.0;
  return gamma_q((bins - 1) / 2.0, chi / 2.0);
}

// ---- H4 / H5 ----------------------------------------------------------------------------------------------------------
uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// ---- H7 ---------------------------------------------------------------------------------------------------------------
// The candidate rule before the fallback, as k_sample ran it: the bins' counts, the last bin whose
// running count stays within kcand (-1 when bin 0 alone holds more), every logit of a bin up to it, then sorted.
int old_select(const float* l, int n, int id0, int kcand, float* v, int* id, float* t) {
  float m = -INFINITY;
  for (int i = 0; i < n; ++i)
    if (l[i] > m) m = l[i];
  int hist[256] = {};
  for (int i = 0; i < n; ++i) {
    const float d = (m - l[i]) * 4.f;
    const int k = d < 256.f ? (int)d : 256;
    if (k < 256) ++hist[k];
  }
  int cum = 0, last = -1;
  for (int k = 0; k < 256 && cum + hist[k] <= kcand; ++k) cum += hist[k], last = k;
  int nc = 0;
  float ex = -INFINITY;
  for (int i = 0; i < n; ++i) {
    const float d = (m - l[i]) * 4.f;
    const int k = d < 256.f ? (int)d : 256;
    if (k <= last) v[nc] = l[i], id[nc] = id0 + i, ++nc;
    else ex = fmaxf(ex, l[i]);
  }
  std::vector<int> o(nc);
  for (int i = 0; i < nc; ++i) o[i] = i;
  std::sort(o.begin(), o.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && id[a] < id[b]); });
  std::vector<float> vv(nc);
  std::vector<int> ii(nc);
  for (int i = 0; i < nc; ++i) vv[i] = v[o[i]], ii[i] = id[o[i]];
  for (int i = 0; i < nc; ++i) v[i] = vv[i], id[i] = ii[i];
  *t = ex;
  return nc;
}
using Select = int (*)(const float*, int, int, int, float*, int*, float*);
// The merge's union over four ranks (sample.cu's consumer half): every rank's candidates, sorted by samp_better, and tx, the
// largest logit any rank left out. Returns the union's ids in order.
std::vector<int> merged(const std::vector<std::vector<float>>& q, Select sel, float* tx, int* exact) {
  std::vector<std::pair<float, int>> u;
  *tx = -INFINITY;
  for (int r = 0; r < 4; ++r) {
    float v[64], t;
    int id[64];
    const int n = sel(q[r].data(), (int)q[r].size(), r * (int)q[r].size(), 64, v, id, &t);
    for (int i = 0; i < n; ++i) u.push_back({v[i], id[i]});
    *tx = fmaxf(*tx, t);
  }
  std::sort(u.begin(), u.end(), [](auto a, auto b) { return samp_better(a.first, a.second, b.first, b.second); });
  std::vector<int> ids;
  *exact = 0;
  for (auto& p : u) ids.push_back(p.second), *exact += p.first > *tx;
  return ids;
}


// ---- H8, H9 -----------------------------------------------------------------------------------------------------------
struct HostRow {  // samp_whole.h's Row on the host: every token, no reduction
  const std::vector<std::vector<float>>& q;
  template <class F>
  void each(F&& f) const {
    int id = 0;
    for (const auto& r : q)
      for (float l : r) {
        if (l == l) f(l, id);
        ++id;
      }
  }
  void sum(uint64_t&) const {}
  void best(float&, int&) const {}
  mutable std::vector<uint64_t> bins = std::vector<uint64_t>(model::ops::kWholeBins);
  void clear() const { std::fill(bins.begin(), bins.end(), 0); }
  void add(int b, uint64_t w) const { bins[b] += w; }
  model::ops::WholeBin find(uint64_t x, bool down) const {
    model::ops::WholeBin f{down ? 0 : model::ops::kWholeBins - 1, 0, 0};
    bool found = false;
    for (int k = 0; k < model::ops::kWholeBins; ++k) {
      const int b = down ? model::ops::kWholeBins - 1 - k : k;
      if (!found && bins[b] && f.total + bins[b] >= x) f.bin = b, f.before = f.total, found = true;
      f.total += bins[b];
    }
    return f;
  }
};
struct Req {
  int top_k;
  float top_p, T;
  bool gum;
  uint64_t seed;
  int pos;
};
// the rule itself: the whole row sorted, its weights summed in double
std::vector<std::pair<float, int>> sorted_row(const std::vector<std::vector<float>>& q) {
  std::vector<std::pair<float, int>> u;
  HostRow{q}.each([&](float l, int id) { u.push_back({l, id}); });
  std::sort(u.begin(), u.end(), [](auto a, auto b) { return samp_better(a.first, a.second, b.first, b.second); });
  return u;
}
int reference(const std::vector<std::pair<float, int>>& u, const Req& r) {
  const float invT = 1.f / r.T;
  const auto w = [&](size_t i) { return (double)expf((u[i].first - u[0].first) * invT); };
  size_t k = r.top_k > 0 ? std::min<size_t>(r.top_k, u.size()) : u.size();
  double norm = 0;
  for (size_t i = 0; i < k; ++i) norm += w(i);
  size_t keep = k;
  double kept = norm;
  if (r.top_p < 1.f) {
    kept = 0;
    for (size_t i = 0; i < k; ++i) {
      kept += w(i);
      if (kept >= (double)r.top_p * norm) { keep = i + 1; break; }
    }
  }
  if (r.gum) {
    float g = -INFINITY;
    int gi = INT_MAX;
    for (size_t i = 0; i < keep; ++i) {
      const float v = u[i].first * invT + gumbel_noise(r.seed, r.pos, u[i].second);
      if (samp_better(v, u[i].second, g, gi)) g = v, gi = u[i].second;
    }
    return gi;
  }
  const double target = (double)walk_unit(r.seed, r.pos) * kept;
  double acc = 0;
  for (size_t i = 0; i < keep; ++i)
    if ((acc += w(i)) > target) return u[i].second;
  return u[keep - 1].second;
}
// what k_sample's consumer half has of a row: the sorted union, tx, the sum over the row in float, the whole vocabulary's Gumbel winner
struct Union {
  std::vector<float> v;
  std::vector<int> id;
  int exact = 0;
  float tx = -INFINITY, Z = 0.f;
  int gi = INT_MAX;
  bool summed = true;  // every rank's sum is a number: a NaN logit makes its rank's NaN, and k_sample's Z leaves that rank out
};
Union make_union(const std::vector<std::vector<float>>& q, int kcand, const Req& r) {
  Union u;
  std::vector<std::pair<float, int>> c;
  int id0 = 0;
  float M = -INFINITY, g = -INFINITY;
  for (const auto& l : q) {
    std::vector<float> v(kcand);
    std::vector<int> id(kcand);
    float t;
    const int n = cand_select(l.data(), (int)l.size(), id0, kcand, v.data(), id.data(), &t);
    for (int i = 0; i < n; ++i) c.push_back({v[i], id[i]});
    u.tx = fmaxf(u.tx, t);
    id0 += (int)l.size();
  }
  std::sort(c.begin(), c.end(), [](auto a, auto b) { return samp_better(a.first, a.second, b.first, b.second); });
  for (auto& p : c) u.v.push_back(p.first), u.id.push_back(p.second), u.exact += p.first > u.tx;
  M = u.v.empty() ? 0.f : u.v[0];
  const float invT = 1.f / r.T;
  for (const auto& l : q) {
    float z = 0.f;
    for (float x : l) z += expf((x - M) * invT);
    if (z > 0.f) u.Z += z;
    else u.summed = z == 0.f && u.summed;
  }
  HostRow{q}.each([&](float l, int id) {
    const float x = l * invT + gumbel_noise(r.seed, r.pos, id);
    if (x > g) g = x, u.gi = id;
  });
  return u;
}
// k_sample's walk over the union; *settled: samp_whole.h's test of it
int union_walk(const Union& u, const Req& r, bool* settled, bool* old_flag) {
  const float invT = 1.f / r.T, logZ = u.v[0] * invT + logf(u.Z);
  const int nu = (int)u.v.size();
  const int K = r.top_k > 0 && r.top_k < nu ? r.top_k : nu;
  float lz = logZ;
  if (r.top_k > 0) {
    float zz = 0.f;
    for (int i = 0; i < K; ++i) zz += expf((u.v[i] - u.v[0]) * invT);
    lz = u.v[0] * invT + logf(zz);
  }
  int keep = K;
  float cum = 0.f;
  for (int i = 0; i < K; ++i) {
    cum += expf(u.v[i] * invT - lz);
    if (cum >= r.top_p) { keep = i + 1; break; }
  }
  *settled = trunc_settled(keep, u.exact, cum, r.top_k, r.top_p);
  *old_flag = keep > u.exact;
  if (r.gum) return u.id[gumbel_pick(u.v.data(), u.id.data(), keep, invT, noise_base(r.seed, r.pos))];
  float tot = 0.f;
  for (int i = 0; i < keep; ++i) tot += expf(u.v[i] * invT - lz);
  const float target = walk_unit(r.seed, r.pos) * tot;
  float acc = 0.f;
  for (int i = 0; i < keep; ++i)
    if ((acc += expf(u.v[i] * invT - lz)) > target) return u.id[i];
  return u.id[keep - 1];
}

}  // namespace

int main() {
  // H1
  {
    const int real = h1([](int nt, float T, float P, int32_t k, bool cs) { return cert_row_ok(nt, T, P, k, cs); });
    const int ctl = h1(old_cert);
    check(real == 0, "H1 the certified head's row test", real);
    check(ctl > 0, "H1 control: the old predicate (top_k > 0) must fail the test", ctl);
    std::printf("H1: rule %d wrong rows, control (the old predicate) %d wrong rows\n", real, ctl);
  }
  // H2
  {
    const int real = h2([](int m, int32_t k, float T, float P, bool s) { return gsample_top_k_mode(m, k, T, P, s); },
                        [](uint32_t v) { return (int32_t)std::min<uint32_t>(v, (1u << 30) - 1u); });
    const int via = h2([](int m, int32_t k, float T, float P, bool s) { return gsample_top_k_mode(m, k, T, P, s); },
                       [](uint32_t v) { return client_top_k(v); });
    const int ctl = h2(ctl_gsample, old_clamp);
    check(real == 0, "H2 the flag rule", real);
    check(via == 0, "H2 the flag rule through client_top_k", via);
    check(ctl > 0, "H2 control: the old clamp (1u << 30) must fail the test", ctl);
    std::printf("H2: rule %d wrong rows, client_top_k path %d, control (the old clamp) %d wrong rows\n", real, via, ctl);
    // the raw values the design lists, straight into the rule, in every mode (a raw -1 is no top-k)
    for (int m = 0; m <= 2; ++m)
      for (int32_t k : {-1, 0, 5, (1 << 30) - 1, 1 << 30, 0x7FFFFFFF}) {
        const int32_t r = gsample_top_k_mode(m, k, 1.f, 0.95f, false);
        check(samp_top_k(r) == (k > 0 ? std::min<int32_t>(k, (1 << 30) - 1) : 0), "H2 raw top-k survives", m, k);
        check(samp_gumbel(r, 1.f) == (m > 0), "H2 raw top-k flag", m, k);
        check(!samp_gumbel(r, 0.f), "H2 greedy never flagged", m, k);
      }
    check(gsample_top_k_mode(0, -1, 1.f, 1.f, false) == -1, "H2 mode 0 returns the value it was given");
  }
  // H3
  {
    const long N = 2000000;
    double worst = 1.0;
    int ctl_a_rejected = 0, ctl_a_cases = 0, ctl_b_rejected = 0, ctl_b_cases = 0;
    for (int keep : {1, 3, 8, 24, 64})
      for (float T : {0.7f, 1.0f, 1.3f}) {
        long ex = 0;
        const double p = h3_case(keep, T, {pick_real, "real"}, N, &ex, false);
        worst = std::min(worst, p);
        check(p > 1e-4, "H3 the pick's distribution", keep, (long)(T * 10));
        if (keep >= 8) {  // controls: a pick that scores without 1 / T (T != 1), a pick over keep + 1 tokens
          if (T != 1.0f) {
            ++ctl_a_cases;
            const double pc = h3_case(keep, T, {pick_no_invT, "no 1/T"}, N, &ex, false);
            if (pc < 1e-4) ++ctl_a_rejected;
          }
          if (T == 1.0f) {
            ++ctl_b_cases;
            const double pc = h3_case(keep, T, {pick_keep_plus_1, "keep + 1"}, N, &ex, true);
            if (pc < 1e-4 || ex > 0) ++ctl_b_rejected;
          }
        }
      }
    check(ctl_a_rejected == ctl_a_cases && ctl_a_cases > 0, "H3 control: scores without 1 / T must be rejected", ctl_a_rejected, ctl_a_cases);
    check(ctl_b_rejected == ctl_b_cases && ctl_b_cases > 0, "H3 control: a pick over keep + 1 tokens must be rejected", ctl_b_rejected, ctl_b_cases);
    std::printf("H3: 15 cases of %ld positions, smallest p %.3g; control without 1/T rejected %d of %d, control over keep+1 rejected %d of %d\n", N,
                worst, ctl_a_rejected, ctl_a_cases, ctl_b_rejected, ctl_b_cases);
  }
  // H4
  {
    long diff = 0;
    for (int i = 0; i < 1000000; ++i) {
      const uint64_t seed = rnd64();
      const int pos = (int)(rnd64() % 3000000), id = (int)(rnd64() % 129280);
      if (bits(dspark::nz_gumbel(seed, pos, id)) != bits(gumbel_noise(seed, pos, id))) ++diff;
      if (dspark::nz_mix64(seed) != mix64(seed)) ++diff;
    }
    check(diff == 0, "H4 the draft module's noise equals the sampler's", diff);
    // a changed constant in either copy must be seen by the same comparison
    long ctl = 0;
    for (int i = 0; i < 1000; ++i) {
      const uint64_t seed = rnd64();
      const int pos = (int)(rnd64() % 3000000), id = (int)(rnd64() % 129280);
      const uint64_t base = mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C16ull);  // one bit off
      const float other = -logf(-logf(unit(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull))));
      if (bits(other) != bits(gumbel_noise(seed, pos, id))) ++ctl;
    }
    check(ctl > 900, "H4 control: a changed constant must be seen", ctl);
    long pd = 0;
    for (int32_t k : {-1, 0, 5, (1 << 30) - 1, 1 << 30, (1 << 30) | 7, 0x7FFFFFFF})
      for (float T : {0.f, 0.5f, 1.f})
        if (dspark::nz_on(T, k) != samp_gumbel(k, T)) ++pd;
    check(pd == 0, "H4 the draft module's path test equals the rule's", pd);
    check(dspark::kNoiseGumbel == kSampGumbel, "H4 the bit is the same constant");
    std::printf("H4: 1,000,000 draws equal bit for bit; control (one constant changed) seen in %ld of 1000\n", ctl);
  }
  // H6
  {
    const auto old_unit = [](uint64_t h) { return ((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f); };
    long moved = 0, out = 0, draft = 0;
    for (uint64_t b = 0; b < (1ull << 24); ++b) {
      const uint64_t h = (b << 40) | (b * 0x9E3779B9ull & 0xFFFFFFFFFFull);  // the low 40 bits are not the bin's
      const float u = unit(h);
      if (!(u > 0.f && u < 1.f)) ++out;
      if (b + 1 < (1ull << 24) && bits(u) != bits(old_unit(h))) ++moved;
      if (bits(dspark::nz_unit(h)) != bits(u)) ++draft;
    }
    const uint64_t top = 0xFFFFFFull << 40;
    const float g = -logf(-logf(unit(top)));
    check(out == 0, "H6 every bin's uniform inside (0, 1)", out);
    check(moved == 0, "H6 every bin but the top keeps its bits", moved);
    check(draft == 0, "H6 the draft module's uniform equals the sampler's", draft);
    check(std::isfinite(g), "H6 the top bin's noise is finite");
    check(unit(top) == 0x1.fffffep-1f, "H6 the top bin takes the float just under 1");
    check(old_unit(top) == 1.0f && std::isinf(-logf(-logf(old_unit(top)))), "H6 control: the old formula reaches 1.0 and +inf");
    std::printf("H6: 16,777,216 bins: %ld outside (0, 1), %ld moved below the top, top bin %a, noise %.3f; control: old top %a\n", out,
                moved, unit(top), g, old_unit(top));
  }
  // H5
  {
    float td[kGDepths];
    check(parse_gsample(nullptr) == 0 && parse_gsample("") == 0 && parse_gsample("0") == 0 && parse_gsample("1") == 1 &&
              parse_gsample("2") == 2 && parse_gsample("3") == -1 && parse_gsample("11") == -1 && parse_gsample("x") == -1,
          "H5 DSGB10_GSAMPLE");
    check(parse_gcouple(nullptr, td) == 0 && parse_gcouple("", td) == 0 && parse_gcouple("0", td) == 0 && parse_gcouple("-1", td) == 0,
          "H5 DSGB10_GCOUPLE off");
    check(parse_gcouple("0.8", td) == 1 && td[0] == 0.8f && td[4] == 0.8f, "H5 one Td repeats");
    check(parse_gcouple("0.8,0.9,1", td) == 1 && td[1] == 0.9f && td[2] == 1.f && td[3] == 1.f && td[4] == 1.f, "H5 the last Td repeats");
    check(parse_gcouple("0.8,0.9,1,1,1,1,1", td) == 1, "H5 more values than depths are ignored");
    check(parse_gcouple("0.8x", td) == -1 && parse_gcouple("0.8,0", td) == -1 && parse_gcouple("5", td) == -1 && parse_gcouple("0.8,,1", td) == -1,
          "H5 DSGB10_GCOUPLE malformed");
    float ab[2] = {1.f, 0.f};
    check(parse_ab(nullptr, ab) == 0 && parse_ab("", ab) == 0 && parse_ab("1.5,-0.25", ab) == 1 && ab[0] == 1.5f && ab[1] == -0.25f &&
              parse_ab("1.5", ab) == -1 && parse_ab("a,b", ab) == -1,
          "H5 DSGB10_GCOUPLE_CF");
  }
  // H7: the candidates of a rank whose bin 0 holds more than 64 logits; every other row as before, bit for bit
  {
    constexpr int kN = 32320;  // a rank's vocabulary quarter
    std::vector<float> l(kN);
    float v0[64], v1[64], t0, t1;
    int i0[64], i1[64];
    // (a) ordinary rows (spreads 0.5 to 4, a few NaN and -inf, a few near ties under 64): old and new rule give the same bits
    long rows = 0, same = 0, fell = 0;
    for (int r = 0; r < 300; ++r) {
      const double sd = 0.5 + 3.5 * rnd01();
      for (int i = 0; i < kN; ++i) {
        const double g = std::sqrt(-2 * std::log(rnd01() + 1e-300)) * std::cos(6.283185307179586 * rnd01());
        l[i] = (float)(sd * g);
      }
      if (r % 3 == 1) for (int k = 0; k < 40; ++k) l[rnd64() % kN] = 12.f;  // 40 tied at the top: bin 0 within 64
      if (r % 5 == 2) l[rnd64() % kN] = NAN, l[rnd64() % kN] = -INFINITY;
      const int n0 = old_select(l.data(), kN, kN * (r & 3), 64, v0, i0, &t0);
      const int n1 = cand_select(l.data(), kN, kN * (r & 3), 64, v1, i1, &t1);
      int hist0 = 0;
      float m = -INFINITY;
      for (float x : l) m = x > m ? x : m;
      for (float x : l) hist0 += cand_bin(m, x) == 0;
      if (hist0 > 64) { ++fell; continue; }
      ++rows;
      bool eq = n0 == n1 && bits(t0) == bits(t1);
      for (int i = 0; eq && i < n0; ++i) eq = bits(v0[i]) == bits(v1[i]) && i0[i] == i1[i];
      same += eq;
    }
    check(same == rows && rows > 0, "H7 every row with bin 0 within 64: the new rule's candidates and cut equal the old's bit for bit", rows - same);
    std::printf("H7: %ld ordinary rows, %ld identical to the old rule (%ld had bin 0 past 64 and were skipped)\n", rows, same, fell);
    // (b) 100 logits tied at the max in one quarter
    for (int i = 0; i < kN; ++i) l[i] = (float)(rnd01() * 6.0 - 3.0);
    std::vector<int> tied;
    for (int k = 0; k < 100; ++k) tied.push_back((int)((k * 7919 + 13) % kN));
    for (int i : tied) l[i] = 10.f;
    std::sort(tied.begin(), tied.end());
    const int base = 2 * kN;
    const int nn = cand_select(l.data(), kN, base, 64, v1, i1, &t1);
    bool lowest = nn == 64 && t1 == 10.f;
    for (int i = 0; lowest && i < 64; ++i) lowest = v1[i] == 10.f && i1[i] == base + tied[i];
    check(lowest, "H7 100 tied logits: 64 candidates, the tied ones' lowest ids in order, the cut at the tie", nn);
    const int no = old_select(l.data(), kN, base, 64, v0, i0, &t0);
    check(no == 0, "H7 control: the old rule gives this row no candidate", no);
    std::printf("H7: 100 tied at the max: new rule %d candidates (first id %d, cut %g); control: old rule %d candidates, cut %g\n",
                nn, nn ? i1[0] : -1, t1, no, t0);
    // (c) the four ranks' union: rank 2 holds the 100 ties at 10, the others logits below 8
    std::vector<std::vector<float>> q(4, std::vector<float>(kN));
    for (int r = 0; r < 4; ++r)
      for (int i = 0; i < kN; ++i)  // the others: spread 2 around 0, their largest near 8, bin 0 sparse (a model's logits)
        q[r][i] = r == 2 ? l[i] : (float)(2.0 * std::sqrt(-2 * std::log(rnd01() + 1e-300)) * std::cos(6.283185307179586 * rnd01()));
    float txn, txo;
    int exn, exo;
    const std::vector<int> un = merged(q, cand_select, &txn, &exn), uo = merged(q, old_select, &txo, &exo);
    bool top20 = un.size() >= 20;
    for (int i = 0; top20 && i < 20; ++i) top20 = un[i] == base + tied[i];
    check(top20, "H7 the union's first 20 (the top logprobs) are rank 2's tied tokens, lowest ids first", (long)un.size());
    bool old20 = uo.size() >= 20;
    for (int i = 0; old20 && i < 20; ++i) old20 = uo[i] == base + tied[i];
    check(!old20, "H7 control: the old rule's union misses them");
    std::printf("H7: union first id new %d (rank %d), old %d (rank %d); tx new %g old %g\n", un.empty() ? -1 : un[0],
                un.empty() ? -1 : un[0] / kN, uo.empty() ? -1 : uo[0], uo.empty() ? -1 : uo[0] / kN, txn, txo);
  }
  // H8
  {
    const float sds[] = {0.1f, 0.5f, 1.f, 2.f, 4.f}, Ts[] = {0.3f, 1.f, 1.7f}, Ps[] = {1.f, 0.999f, 0.95f, 0.6f};
    const int Ks[] = {0, 3, 40, 64, 100, 300, 1200, 5000};
    long rows = 0, settled = 0, certain = 0, open = 0, bad_walk = 0, bad_certain = 0, bad_whole = 0, bad_list = 0, old_miss = 0, blind = 0, unflagged = 0, holes = 0, hole_miss = 0;
    for (int n = 0; n < 24000; ++n) {
      const float sd = sds[rnd64() % 5];
      std::vector<std::vector<float>> q(4, std::vector<float>(500));
      for (auto& l : q)
        for (float& x : l) {
          x = (float)(sd * std::sqrt(-2 * std::log(rnd01() + 1e-300)) * std::cos(6.283185307179586 * rnd01()));
          if (n % 3 == 0) x = std::round(x * 16.f) / 16.f;  // ties
          if (n % 5 == 0 && rnd64() % 50 == 0) x = rnd64() % 2 ? -INFINITY : NAN;
          if (n % 7 == 0 && x == 0.f && rnd64() % 2) x = -0.f;
        }
      Req r{Ks[rnd64() % 8], Ps[rnd64() % 4], Ts[rnd64() % 3], rnd64() % 3 == 0, rnd64(), (int)(rnd64() % 3000000)};
      if (r.top_k == 0 && !(r.top_p < 1.f)) r.top_p = 0.95f;  // not a truncated row
      const auto all = sorted_row(q);
      const int want = reference(all, r);
      const Union u = make_union(q, 16, r);
      if (u.v.empty()) continue;
      ++rows;
      const float invT = 1.f / r.T;
      bool ok = false, flag = false;
      const int walk = union_walk(u, r, &ok, &flag);
      if (!u.summed) {  // a rank without a sum: always the whole row; control: taken as it is, the rule is missed
        ++holes;
        const int c = ok || r.gum ? -1 : trunc_certain(u.v.data(), u.exact, u.tx, u.Z, r.top_k, r.top_p, invT, walk_unit(r.seed, r.pos));
        hole_miss += ok ? walk != want : c >= 0 && u.id[c] != want;
      } else if (ok) ++settled, bad_walk += walk != want;
      else {
        old_miss += walk != want, unflagged += !flag;
        const int c = r.gum ? trunc_certain_gumbel(u.v.data(), u.id.data(), u.exact, u.tx, u.Z, r.top_k, r.top_p, invT, u.gi)
                            : trunc_certain(u.v.data(), u.exact, u.tx, u.Z, r.top_k, r.top_p, invT, walk_unit(r.seed, r.pos));
        if (c >= 0) ++certain, bad_certain += u.id[c] != want;
        else ++open;
        if (!r.gum) {  // control: the bounds without the tokens left out
          const int b = trunc_certain(u.v.data(), u.exact, -INFINITY, u.Z, r.top_k, r.top_p, invT, walk_unit(r.seed, r.pos));
          blind += b >= 0 && u.id[b] != want;
        }
      }
      HostRow row{q};
      const WholePick p = whole_draw(row, r.top_k, r.top_p, invT, r.gum, noise_base(r.seed, r.pos), walk_unit(r.seed, r.pos));
      float at = NAN;
      row.each([&](float l, int id) { if (id == p.token) at = l; });
      bad_whole += p.token != want || p.value != at;
      if (n % 40 == 0) {
        float v = INFINITY;
        int id = -1;
        for (int i = 0; i < 20; ++i) whole_next(row, v, id), bad_list += id != all[i].second || v != all[i].first;
      }
    }
    check(bad_walk == 0, "H8 a settled row's walk is the rule", bad_walk, settled);
    check(bad_certain == 0, "H8 a certain token is the rule's", bad_certain, certain);
    check(bad_whole == 0, "H8 whole_draw is the rule", bad_whole, rows);
    check(bad_list == 0, "H8 whole_next lists the sorted row", bad_list);
    check(settled > 1000 && certain > 1000 && open > 1000, "H8 every case occurs", certain, open);
    check(old_miss > 0 && unflagged > 0, "H8 control: the walk over an unsettled union must miss the rule", old_miss, unflagged);
    check(holes > 100 && hole_miss > 0, "H8 control: a row with a rank left out of the sum, taken as it is, must miss the rule", holes, hole_miss);
    check(blind > 0, "H8 control: bounds blind to the tokens left out must miss the rule", blind);
    std::printf("H8: %ld rows: %ld settled, %ld certain, %ld open, wrong %ld / %ld / %ld; the old walk wrong on %ld unsettled rows (%ld of them it did not flag), blind bounds on %ld; %ld rows with a NaN, %ld of them wrong if taken as they are\n",
                rows, settled, certain, open, bad_walk, bad_certain, bad_whole, old_miss, unflagged, blind, holes, hole_miss);
  }
  // H9
  {
    int bad = 0, n = 0;
    for (float sd : {0.05f, 1.f, 2.5f})
      for (int k : {0, 1000, 100000})
        for (bool gum : {false, true}) {
          std::vector<std::vector<float>> q(4, std::vector<float>(32320));
          for (auto& l : q)
            for (float& x : l) x = (float)(sd * std::sqrt(-2 * std::log(rnd01() + 1e-300)) * std::cos(6.283185307179586 * rnd01()));
          const Req r{k, 0.95f, 1.f, gum, rnd64(), (int)(rnd64() % 3000000)};
          HostRow row{q};
          const WholePick p = whole_draw(row, k, r.top_p, 1.f, gum, noise_base(r.seed, r.pos), walk_unit(r.seed, r.pos));
          ++n, bad += p.token != reference(sorted_row(q), r);
        }
    check(bad == 0, "H9 whole_draw at the served size", bad, n);
    std::printf("H9: %d rows of 129,280 tokens, %d wrong\n", n, bad);
  }
  std::printf("samp_rule_test: %d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
