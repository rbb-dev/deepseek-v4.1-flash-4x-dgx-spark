// B3 (docs/batching.md): spec_batch.h's layout and verdicts against a host reference, on the host (no
// GPU; the CMake target spec_batch_test). Random entries on and off, random rows per entry within the
// budget, random samples with matches planted: the device's layout of a verify step (k_spec_in_batch)
// and the verdicts per entry (k_sample) must equal what each entry gets in a step of its own under the
// one-session rule; a given step's row0 and verdicts too. Runs of 17 to 32 entries (a step takes every decoder): the layout, the
// verdicts and the draft passes' compact list and bodies (one for every count).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "server/step_prices.h"

#include <random>
#include "model/spec_batch.h"

using namespace model;
using namespace model::ops;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, int it) {
  ++checks;
  if (ok) return;
  if (++fails <= 20) std::printf("FAIL (iteration %d): %s\n", it, what);
}

// the one-session rule for a step of R rows: fb[r] row r's sample, tok[r] what it was fed; the rows it
// emits (sample.cu's k_sample for one session)
int lone_rows(int R, const int32_t* fb, const int32_t* tok, bool verify) {
  int n = R - 1;
  if (verify) {
    n = 0;
    while (n < R - 1 && fb[n] == tok[n + 1]) ++n;
  }
  return n + 1;
}

}  // namespace

static_assert(kMaxSess == 32, "RED: a step takes up to 32 entries (it was 16)");
constexpr int kRopeRowsTest = 2;  // an entry's rows of the YaRN table's tail (attn.h kRopeTailRows), written out
static_assert(attn::kRopeTailRows == kRopeRowsTest, "the tail's rows per entry");

int main() {
  // the draft pass's bodies: one for every count 1 .. 32, no padded body (a repeated entry's writes are not shown to be the same bits)
  {
    bool ok = true;
    for (int S = 1; S <= kMaxSess; ++S) ok = ok && pass_body(S) == S - 1 && pass_body_ents(S) == S;
    check(ok, "pass bodies: every count of 1 to 32 entries has a body of its own running exactly that many entries", 0);
    check(pass_bodies(16) == 16 && pass_bodies(kMaxSess) == 32, "pass bodies: 16 for a run of 16 entries (the bodies of before), 32 for 32", 0);
  }
  // the wide bodies of 65 to 96 rows (the list is the build's whatever its limit): every R from 1 to 96 has the smallest body that holds it
  // (bodies 0..15: R rows; 16 + i: wide_bucket_rows(i)); 80 and 96 rows are bodies of their own, 64 stays its own (RED: with eight buckets
  // a step of 65 rows fell into the 64-row body, which holds 64)
  {
    bool ok = true;
    for (int R = 1; R <= 96; ++R) {
      const int b = spec_body(R), rows = spec_body_rows(R);
      ok = ok && rows >= R && b >= 0 && b < kDecodeRows + kNumWideBuckets;
      if (R <= kDecodeRows) ok = ok && b == R - 1 && rows == R;
      else ok = ok && b >= kDecodeRows && (b == kDecodeRows ? kDecodeRows : wide_bucket_rows(b - kDecodeRows - 1)) < R;
    }
    check(ok, "wide bodies: every row count of 1 to 96 has the smallest body that holds it", 0);
    check(wide_bucket_rows(7) == 64 && wide_bucket_rows(8) == 80 && wide_bucket_rows(9) == 96, "wide bodies: 64, 80, 96 follow each other", 0);
    check(spec_body(64) == kDecodeRows + 7 && spec_body_rows(64) == 64, "wide bodies: 64 rows keep the 64-row body (body 23)", 0);
    check(spec_body(65) == kDecodeRows + 8 && spec_body_rows(65) == 80, "wide bodies: 65 rows run the 80-row body (body 24)", 0);
    check(spec_body(80) == kDecodeRows + 8 && spec_body_rows(80) == 80, "wide bodies: 80 rows run the 80-row body", 0);
    check(spec_body(81) == kDecodeRows + 9 && spec_body_rows(81) == 96, "wide bodies: 81 rows run the 96-row body (body 25)", 0);
    check(spec_body(96) == kDecodeRows + 9 && spec_body_rows(96) == 96, "wide bodies: 96 rows run the 96-row body", 0);
    for (int R = 17; R <= 64; ++R)  // the steps of 64 rows or fewer run the bodies they ran with eight buckets
      check(spec_body_rows(R) == (R <= 20 ? 20 : R <= 24 ? 24 : R <= 28 ? 28 : R <= 32 ? 32 : R <= 40 ? 40 : R <= 48 ? 48 : R <= 56 ? 56 : 64),
            "wide bodies: 17 to 64 rows run the same bodies as before", R);
  }
  // the wide bodies of 97 to 128 rows (the list is the build's whatever its limit): every R from 1 to 128 has the smallest body that holds
  // it; 112 and 128 rows are bodies of their own, 96 stays its own (RED: with ten buckets a step of 97 rows fell into the 96-row body,
  // which holds 96)
  {
    bool ok = true;
    for (int R = 1; R <= 128; ++R) {
      const int b = spec_body(R), rows = spec_body_rows(R);
      ok = ok && rows >= R && b >= 0 && b < kDecodeRows + kNumWideBuckets;
      if (R <= kDecodeRows) ok = ok && b == R - 1 && rows == R;
      else ok = ok && b >= kDecodeRows && (b == kDecodeRows ? kDecodeRows : wide_bucket_rows(b - kDecodeRows - 1)) < R;
    }
    check(ok, "wide bodies: every row count of 1 to 128 has the smallest body that holds it", 0);
    check(kNumWideBuckets == 12 && wide_bucket_rows(10) == 112 && wide_bucket_rows(11) == 128, "wide bodies: the list ends 96, 112, 128", 0);
    check(spec_body(96) == kDecodeRows + 9 && spec_body_rows(96) == 96, "wide bodies: 96 rows keep the 96-row body (body 25)", 0);
    check(spec_body(97) == kDecodeRows + 10 && spec_body_rows(97) == 112, "wide bodies: 97 rows run the 112-row body (body 26)", 0);
    check(spec_body(112) == kDecodeRows + 10 && spec_body_rows(112) == 112, "wide bodies: 112 rows run the 112-row body", 0);
    check(spec_body(113) == kDecodeRows + 11 && spec_body_rows(113) == 128, "wide bodies: 113 rows run the 128-row body (body 27)", 0);
    check(spec_body(128) == kDecodeRows + 11 && spec_body_rows(128) == 128, "wide bodies: 128 rows run the 128-row body", 0);
    for (int R = 65; R <= 96; ++R)  // the steps of 65 to 96 rows run the bodies they ran with ten buckets
      check(spec_body_rows(R) == (R <= 80 ? 80 : 96), "wide bodies: 65 to 96 rows run the same bodies as before", R);
  }
  // the prices of the bodies past 96 rows (wide_step_price): a table of zeros gives the line at every row count and session count, the
  // trims then choosing as without it; a measured table prices the 112- and 128-row bodies by the 96-row body's line price times its ratio
  // at the step's sessions; and a step whose tokens' gain sits between the line's ratio and the table's goes wide with the table only
  // (RED: without wide_step_price the gate has only the line)
  {
    const float wc[4] = {15.5f, 3.33f, 57.f, 1.1f};  // the served line (server/served.h DSGB10_WIDE_COST)
    // the equalities below on a line whose products and sums are exact in fp32 (eighths): whether the compiler fuses a multiply and an
    // add (one rounding or two) then changes no bit, so the checks compare the code paths, not the host compiler's contraction
    const float wx[4] = {16.f, 3.25f, 57.f, 1.125f};
    const float zero[4] = {0.f, 0.f, 0.f, 0.f}, tab[4] = {1.09f, 1.17f, 1.08f, 1.15f};
    bool ok = true;
    for (int S = 1; S <= kMaxSess; ++S)
      for (int R = 1; R <= 128; ++R)
        ok = ok && wide_step_price(wx, zero, S, R) == (R <= kDecodeRows ? wx[0] + wx[1] * R : wx[2] + wx[3] * spec_body_rows(R));
    check(ok, "prices: a table of zeros gives the line at every row count and session count", 0);
    const float p96 = wc[2] + wc[3] * 96;
    ok = true;
    for (int R = 1; R <= 96; ++R)
      for (int S : {8, 24, 32}) ok = ok && wide_step_price(wx, tab, S, R) == wide_step_price(wx, zero, S, R);
    check(ok, "prices: a table changes no price of a body of 96 rows or fewer", 0);
    auto near = [](float a, float b) { return std::fabs(a - b) <= 1e-5f * b; };
    check(near(wide_step_price(wc, tab, 24, 100), p96 * 1.09f) && near(wide_step_price(wc, tab, 24, 128), p96 * 1.17f) &&
              near(wide_step_price(wc, tab, 32, 112), p96 * 1.08f) && near(wide_step_price(wc, tab, 32, 113), p96 * 1.15f),
          "prices: 112 and 128 rows at 24 and 32 sessions are the 96-row body's price times the table's ratio", 0);
    check(near(wide_step_price(wc, tab, 16, 128), p96 * 1.17f) && near(wide_step_price(wc, tab, 40, 128), p96 * 1.15f) &&
              near(wide_step_price(wc, tab, 28, 128), p96 * 1.16f),
          "prices: below 24 sessions the 24-session ratio, above 32 the 32-session one, linear between", 0);
    // tokens 1.18 x the 96-row step's in the 128-row body at 32 sessions: the line (1.22 x) keeps 96 rows, the table (1.15 x) goes to 128
    const float t96 = 82.7f, t128 = 82.7f * 1.18f;
    const bool line_wide = t128 / wide_step_price(wc, zero, 32, 128) > t96 / wide_step_price(wc, zero, 32, 96);
    const bool tab_wide = t128 / wide_step_price(wc, tab, 32, 128) > t96 / wide_step_price(wc, tab, 32, 96);
    check(!line_wide && tab_wide, "prices: a gain between the line's ratio and the table's goes wide with the table, not with the line", 0);
    float half[4] = {1.09f, 0.f, 1.08f, 1.15f};
    check(wide_step_price(wc, half, 32, 128) == wc[2] + wc[3] * 128, "prices: a body whose ratios are not both set keeps the line", 0);
  }
  // the layout of steps of 65 to 96 rows (a 96 build: the entries' rows up to kMaxRows): entries of 8 rows, each its bonus and 7 drafts;
  // the pad rows of the body repeat the last row, token too
  if (kMaxRows >= 96) {
    for (int rows_of_last : {1, 8}) {
      for (int full : {8, 9, 10, 11}) {  // 8 entries of 8 rows and one of 1 (65); 9 + 1 (73) ...; 11 entries of 8 and one of 8 (96)
        StepIn d{};
        SpecState ss[kMaxSess]{};
        const int ns = full + 1;
        d.nsess = ns, d.spec = kSpecVerify, d.sbatch = 1;
        int want = 0;
        for (int k = 0; k < ns; ++k) {
          d.sess_on[k] = 1, d.sess_slot[k] = k + 1;
          ss[k].next_rows = k < full ? 8 : rows_of_last;
          ss[k].next_pos0 = 100 * (k + 1);
          for (int j = 0; j < 8; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
          want += ss[k].next_rows;
        }
        int row0[kMaxSess];
        const int R = spec_batch_layout(d, ss, row0);
        check(R == want && d.rows == R && R > 64 && R <= 96, "layout 65..96: the rows are the entries' sum", R);
        bool ok = true;
        for (int k = 0, r = 0; k < ns; r += ss[k].next_rows, ++k) {
          ok = ok && row0[k] == r;
          for (int j = 0; j < ss[k].next_rows; ++j)
            ok = ok && d.tokens[r + j] == ss[k].next_tok[j] && d.pos[r + j] == ss[k].next_pos0 + j && d.sess[r + j] == k && d.slot[r + j] == k + 1;
        }
        check(ok, "layout 65..96: every entry's rows, positions, slot and entry index", R);
        for (int r = R; r < spec_body_rows(R); ++r)
          ok = ok && d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1];
        check(ok && spec_body_rows(R) >= R, "layout 65..96: the pad rows of the body repeat the last row, its token too", R);
        int32_t fb[kMaxRows];
        for (int r = 0; r < kMaxRows; ++r) fb[r] = d.tokens[std::min(r + 1, kMaxRows - 1)];  // every draft accepted
        SpecVerdict v[kMaxSess];
        spec_batch_verdicts(d, fb, true, v);
        bool all = true;
        for (int k = 0; k < ns; ++k) all = all && v[k].row0 == row0[k] && v[k].step_rows == ss[k].next_rows && v[k].rows == ss[k].next_rows;
        check(all, "verdicts 65..96: every entry accepts its rows alone, whole", R);
      }
    }
  } else {
    std::printf("spec_batch_test: the layout blocks of 65 to 96 rows are skipped (a 64 build: kMaxRows %d)\n", kMaxRows);
  }
  // the layout of steps of 97 to 128 rows (a 128 build): 12 to 15 entries of 8 rows and a last of 1 or 8 (97 .. 128 rows); the pad rows of
  // the 112- and 128-row bodies repeat the last row, token too; every entry accepts its rows alone
  if (kMaxRows >= 128) {
    for (int rows_of_last : {1, 8}) {
      for (int full : {12, 13, 14, 15}) {
        StepIn d{};
        SpecState ss[kMaxSess]{};
        const int ns = full + 1;
        d.nsess = ns, d.spec = kSpecVerify, d.sbatch = 1;
        int want = 0;
        for (int k = 0; k < ns; ++k) {
          d.sess_on[k] = 1, d.sess_slot[k] = k + 1;
          ss[k].next_rows = k < full ? 8 : rows_of_last;
          ss[k].next_pos0 = 100 * (k + 1);
          for (int j = 0; j < 8; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
          want += ss[k].next_rows;
        }
        int row0[kMaxSess];
        const int R = spec_batch_layout(d, ss, row0);
        check(R == want && d.rows == R && R > 96 && R <= 128, "layout 97..128: the rows are the entries' sum", R);
        bool ok = true;
        for (int k = 0, r = 0; k < ns; r += ss[k].next_rows, ++k) {
          ok = ok && row0[k] == r;
          for (int j = 0; j < ss[k].next_rows; ++j)
            ok = ok && d.tokens[r + j] == ss[k].next_tok[j] && d.pos[r + j] == ss[k].next_pos0 + j && d.sess[r + j] == k && d.slot[r + j] == k + 1;
        }
        check(ok, "layout 97..128: every entry's rows, positions, slot and entry index", R);
        for (int r = R; r < spec_body_rows(R); ++r)
          ok = ok && d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1];
        check(ok && spec_body_rows(R) >= R, "layout 97..128: the pad rows of the body repeat the last row, its token too", R);
        int32_t fb[kMaxRows];
        for (int r = 0; r < kMaxRows; ++r) fb[r] = d.tokens[std::min(r + 1, kMaxRows - 1)];  // every draft accepted
        SpecVerdict v[kMaxSess];
        spec_batch_verdicts(d, fb, true, v);
        bool all = true;
        for (int k = 0; k < ns; ++k) all = all && v[k].row0 == row0[k] && v[k].step_rows == ss[k].next_rows && v[k].rows == ss[k].next_rows;
        check(all, "verdicts 97..128: every entry accepts its rows alone, whole", R);
      }
    }
  } else {
    std::printf("spec_batch_test: the layout blocks of 97 to 128 rows are skipped (kMaxRows %d)\n", kMaxRows);
  }
  constexpr int kIters = 20000;
  for (int it = 0; it < kIters; ++it) {
    StepIn d{};
    SpecState ss[kMaxSess]{};
    const int ns = 1 + (int)(rnd() % kMaxSess);
    d.nsess = ns;
    d.spec = kSpecVerify;
    d.sbatch = 1;
    // the entries: on or off (one on at least), each in a slot; their rows within the host's cap
    int S = 0;
    for (int k = 0; k < ns; ++k) {
      d.sess_on[k] = rnd() % 4 != 0;
      d.sess_slot[k] = (k * 3 + 1) % kMaxSlots;
      S += d.sess_on[k];
    }
    if (!S) d.sess_on[rnd() % ns] = 1, S = 1;
    const int rows_lim = ns > kDecodeRows ? kMaxRows : kDecodeRows;  // a run of 17 to 32 entries has the wide steps' rows
    const int cap = std::max(0, std::min(kBatchDrafts, (rows_lim - S) / S));
    int want_R = 0, row0_ref[kMaxSess] = {};
    for (int k = 0; k < ns; ++k) {
      ss[k].next_rows = 1 + (int)(rnd() % (cap + 1));
      ss[k].next_pos0 = 100 * (k + 1) + (int)(rnd() % 50);
      for (int j = 0; j < kMaxRows; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
      row0_ref[k] = want_R;
      if (d.sess_on[k]) want_R += ss[k].next_rows;
    }
    // the verify step's layout
    int row0[kMaxSess];
    const int R = spec_batch_layout(d, ss, row0);
    check(R == want_R && d.rows == R && R >= 1 && R <= kMaxRows, "layout: the row count is the entries' sum", it);
    check(spec_body_rows(R) >= R && spec_body(R) >= 0, "layout: a wide body holds the step's rows (up to kMaxRows)", it);
    for (int k = 0; k < ns; ++k) {
      check(row0[k] == row0_ref[k], "layout: row0", it);
      if (!d.sess_on[k]) continue;
      for (int j = 0; j < ss[k].next_rows; ++j) {
        const int r = row0[k] + j;
        check(d.tokens[r] == ss[k].next_tok[j] && d.pos[r] == ss[k].next_pos0 + j && d.slot[r] == d.sess_slot[k] &&
                  d.sess[r] == k,
              "layout: an entry's rows (its tokens, positions, slot and entry index)", it);
      }
    }
    for (int r = R; r < kMaxRows; ++r)
      check(d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1],
            "layout: the entries past R repeat the last row's", it);
    // B3 phase 2a: the draft passes' compact list and slot tables (k_spec_in_batch, the switch over the entries on)
    int bent[kMaxSess], pstab[kMaxSess * kBatchDrafts];
    const int Sp = spec_batch_passes(d, bent, pstab);
    check(Sp == S, "passes: the count is the entries on", it);
    check(pass_body(Sp) == Sp - 1, "passes: the switch runs body S - 1", it);
    int c = 0;
    for (int k = 0; k < ns; ++k) {
      if (!d.sess_on[k]) continue;
      check(c < Sp && bent[c] == k, "passes: the compact list is the entries on, in order", it);
      for (int j = 0; j < kBatchDrafts; ++j)
        check(pstab[c * kBatchDrafts + j] == d.sess_slot[k], "passes: an entry's rows take its slot", it);
      ++c;
    }
    for (; c < kMaxSess; ++c) {
      check(bent[c] == 0, "passes: the list past the entries on is 0", it);
      for (int j = 0; j < kBatchDrafts; ++j) check(pstab[c * kBatchDrafts + j] == 0, "passes: the tables past the entries on are 0", it);
    }
    {  // a short pass: three rows an entry, the tables that much closer; outside its range of entries the usual five
      int now = 0;
      const int S3 = spec_batch_passes(d, bent, pstab, kShortDrafts, &now);
      check(S3 == S && now == (S >= kShortMin && S <= kShortMax ? kShortDrafts : kBatchDrafts), "short passes: the drafts by the entries on", it);
      bool ok = true;
      for (int r = 0; r < kMaxSess * kBatchDrafts; ++r) ok = ok && pstab[r] == (r < S * now ? d.sess_slot[bent[r / now]] : 0);
      check(ok, "short passes: each row its entry's slot", it);
      const PassBodies pn{pass_bodies(kMaxSess), short_bodies(kMaxSess), kLongMax};
      const int b3 = pass_body(S, now, pn);
      check(now == kShortDrafts ? b3 >= pn.ents && b3 < pn.ents + pn.shorts : b3 == S - 1, "short passes: a body of their own", it);
      // a long pass: seven rows an entry for few of them, whatever the others want; its own body
      const int S7 = spec_batch_passes(d, bent, pstab, kShortDrafts, &now, kLongDrafts, kLongMax);
      check(S7 == S && now == (S <= kLongMax ? kLongDrafts : S <= kShortMax ? kShortDrafts : kBatchDrafts), "long passes: the drafts by the entries on", it);
      ok = true;
      for (int r = 0; r < kMaxSess * kBatchDrafts; ++r) ok = ok && pstab[r] == (r < S * now ? d.sess_slot[bent[r / now]] : 0);
      check(ok, "long passes: each row its entry's slot", it);
      int bS = 0, bn = 0;
      body_pass(pass_body(S, now, pn), pn, &bS, &bn);
      check(bS == S && bn == now, "long passes: the switch runs the body made for them", it);
    }
    // the verdicts: samples with matches planted (row r's sample is row r + 1's token, two times in three)
    int32_t fb[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r)
      fb[r] = rnd() % 3 ? d.tokens[std::min(r + 1, kMaxRows - 1)] : (int32_t)(5000 + rnd() % 7);
    SpecVerdict v[kMaxSess];
    spec_batch_verdicts(d, fb, true, v);
    for (int k = 0; k < kMaxSess; ++k) {
      if (k >= ns || !d.sess_on[k]) {
        check(v[k].step_rows == 0 && v[k].rows == 0, "verdicts: an entry off has no rows", it);
        continue;
      }
      const int nk = ss[k].next_rows, r0 = row0[k];
      const int rows = lone_rows(nk, fb + r0, d.tokens + r0, true);
      check(v[k].row0 == r0 && v[k].step_rows == nk, "verdicts: the entry's rows", it);
      check(v[k].rows == rows && v[k].pos0 == d.pos[r0] && v[k].bonus == fb[r0 + rows - 1],
            "verdicts: the one-session rule over the entry's rows alone", it);
    }
    // a given step: one row per entry on, the host's layout; row0 and the verdicts (every row final)
    StepIn g{};
    g.nsess = ns;
    g.spec = kSpecGiven;
    g.sbatch = 1;
    int r = 0;
    for (int k = 0; k < ns; ++k) {
      g.sess_on[k] = d.sess_on[k], g.sess_slot[k] = d.sess_slot[k];
      if (!g.sess_on[k]) continue;
      g.tokens[r] = 7000 + k, g.pos[r] = 300 + 10 * k, g.slot[r] = g.sess_slot[k], g.sess[r] = k;
      ++r;
    }
    g.rows = r;
    for (int q = r; q < kMaxRows; ++q) g.tokens[q] = 0, g.pos[q] = g.pos[r - 1], g.slot[q] = g.slot[r - 1], g.sess[q] = g.sess[r - 1];
    int row0g[kMaxSess];
    spec_batch_row0(g, row0g);
    for (int q = 0; q < kMaxRows; ++q) fb[q] = 9000 + q;
    spec_batch_verdicts(g, fb, false, v);
    int rr = 0;
    for (int k = 0; k < ns; ++k) {
      if (!g.sess_on[k]) {
        check(v[k].step_rows == 0, "given: an entry off has no rows", it);
        continue;
      }
      check(row0g[k] == rr, "given: row0", it);
      check(v[k].row0 == rr && v[k].step_rows == 1 && v[k].rows == 1 && v[k].pos0 == g.pos[rr] && v[k].bonus == fb[rr],
            "given: one final row per entry", it);
      ++rr;
    }
  }
  // StepIn::fac and roff (ops::rope_offsets): an entry of factor 16 reads the table at its own positions (offset 0); an entry of
  // factor 32 or 64 reads its positions pos - 1 and pos at its own two tail rows; the entries past rows take the last row's
  // offset; a factor-16 entry past the table's positions is refused. A batch verify step lays the factors out with its rows.
  {
    const int tail = 1048576 + 4096;  // the served table's positions (attn::rope_table_rows at 1M and more)
    for (int it = 0; it < 200; ++it) {
      StepIn d{};
      const int R = 1 + (int)(rnd() % kMaxRows);
      d.rows = R;
      for (int r = 0; r < kMaxRows; ++r) {
        const int q = std::min(r, R - 1);
        if (r < R) {
          const int f = 16 << (rnd() % 3);
          d.fac[r] = (int8_t)f;
          d.pos[r] = f == 16 ? (int)(rnd() % tail) : 1 + (int)(rnd() % (65536 * f - 1));
        } else {
          d.fac[r] = d.fac[q], d.pos[r] = d.pos[q];  // the hosts' and the device's layouts: the entries past rows repeat the last row
        }
      }
      check(rope_offsets(d, tail), "offsets: every factor-16 entry within the table is taken", it);
      bool own = true, tailrows = true, pads = true;
      std::vector<int> used;
      for (int r = 0; r < R; ++r) {
        if (d.fac[r] == 16) {
          own = own && d.roff[r] == 0;
          continue;
        }
        const int lo = d.pos[r] - 1 + d.roff[r], hi = d.pos[r] + d.roff[r];  // the rows its two positions read
        tailrows = tailrows && lo == tail + kRopeRowsTest * r && hi == lo + 1;
        used.push_back(lo), used.push_back(hi);
      }
      for (int r = R; r < kMaxRows; ++r) pads = pads && d.roff[r] == d.roff[R - 1];
      std::sort(used.begin(), used.end());
      const bool distinct = std::adjacent_find(used.begin(), used.end()) == used.end();
      bool inside = true;
      for (int u : used) inside = inside && u >= tail && u < tail + kRopeRowsTest * kMaxRows;
      check(own, "offsets: an entry of factor 16 has offset 0 (today's table addresses)", it);
      check(tailrows, "offsets: an entry of factor 32 / 64 reads pos - 1 and pos at tail + 2e and tail + 2e + 1", it);
      check(distinct && inside, "offsets: no two entries share a tail row, every one within the tail", it);
      check(pads, "offsets: the entries past rows take the last row's offset", it);
    }
    {  // the refusal (the input kernel's check): a factor-16 entry at the table's last position is taken, one past it is not
      StepIn d{};
      d.rows = 2;
      for (int r = 0; r < kMaxRows; ++r) d.fac[r] = 16, d.pos[r] = r == 0 ? 5 : tail - 1;
      check(rope_offsets(d, tail), "offsets: a factor-16 entry at the table's last position is taken", 0);
      for (int r = 1; r < kMaxRows; ++r) d.pos[r] = tail;
      check(!rope_offsets(d, tail), "offsets: a factor-16 entry past the table is refused (it would read the tail or past it)", 0);
      for (int r = 1; r < kMaxRows; ++r) d.fac[r] = 32;
      check(rope_offsets(d, tail) && d.roff[1] == tail + 2 - (tail - 1), "offsets: the same position at factor 32 reads its tail rows", 0);
    }
    {  // a batch verify step: each entry's factor (sess_fac) goes to its rows, the pad rows repeat the last; then the offsets
      StepIn d{};
      SpecState ss[kMaxSess]{};
      const int ns = 4, facs[ns] = {16, 64, 32, 16};
      d.nsess = ns, d.spec = kSpecVerify, d.sbatch = 1;
      for (int k = 0; k < ns; ++k) {
        d.sess_on[k] = 1, d.sess_slot[k] = k + 1, d.sess_fac[k] = (int8_t)facs[k];
        ss[k].next_rows = 1 + k;
        ss[k].next_pos0 = facs[k] == 16 ? 1000 * (k + 1) : 2000000 + 1000 * k;
      }
      int row0[kMaxSess];
      const int R = spec_batch_layout(d, ss, row0);
      bool ok = R == 10;
      for (int k = 0; k < ns; ++k)
        for (int j = 0; j < ss[k].next_rows; ++j) ok = ok && d.fac[row0[k] + j] == facs[k];
      for (int r = R; r < kMaxRows; ++r) ok = ok && d.fac[r] == d.fac[R - 1];
      check(ok, "layout: each row carries its entry's factor, the pad rows the last row's", 0);
      check(rope_offsets(d, tail), "layout: the offsets of a mixed step", 0);
      bool offs = true;
      for (int r = 0; r < R; ++r)
        offs = offs && (d.fac[r] == 16 ? d.roff[r] == 0 : d.pos[r] + d.roff[r] == tail + kRopeRowsTest * r + 1);
      check(offs, "layout: factor-16 rows at their own positions, the others at their tail rows", 0);
    }
  }
  {  // the depth: chat (drafts 4 and 5 worth little) goes to three, code (they are worth much) stays at five and comes back to it
    auto run = [&](DraftDepth d, float p, int steps, float need, int entries = 8, int on = 8) {
      for (int t = 0; t < steps; ++t) {
        d.now = d.next;
        auto surv = [&](int, int j) { return std::pow(p, (float)(j + 1)); };
        auto kept = [&](int q) { if (q >= on) return -1; int n = 0; while (n < d.now && surv(0, n) >= 0.35f) ++n; return n; };
        draft_depth_step(d, entries, surv, kept, 0.35f, need);
      }
      return d;
    };
    const DraftDepth d0{1.f, kBatchDrafts, kBatchDrafts, 0};
    const DraftDepth chat = run(d0, 0.65f, 60, 0.17f), code = run(d0, 0.92f, 60, 0.35f), back = run(chat, 0.92f, 60, 0.35f);
    check(chat.next == kShortDrafts && chat.passes > 20, "depth: chat drafts three", 0);
    check(code.next == kBatchDrafts && code.passes == 0, "depth: code drafts five", 0);
    check(back.next == kBatchDrafts, "depth: a batch that turns to code goes back to five", 0);
    const DraftDepth few = run(d0, 0.65f, 60, 0.17f, 8, 3), many = run(d0, 0.65f, 60, 0.17f, 20, 20), four = run(d0, 0.65f, 60, 0.17f, 8, 4);
    check(few.next == kBatchDrafts && few.late == d0.late && many.next == kBatchDrafts && many.late == d0.late, "depth: steps of fewer than 4 or more than 16 entries change nothing", 0);
    check(four.next == kShortDrafts, "depth: four entries on are enough", 0);
    // seven for few entries: code goes to it and stays, chat never, and only steps of at most `longs` entries say so
    auto deep = [&](DraftDepth d, float p, int steps, int on, int longs) {
      for (int t = 0; t < steps; ++t) {
        d.now = pass_drafts(on, d.next, d.few, longs);
        auto surv = [&](int, int j) { return std::pow(p, (float)(j + 1)); };
        auto kept = [&](int q) { if (q >= on) return -1; int n = 0; while (n < d.now && surv(0, n) >= 0.35f) ++n; return n; };
        draft_depth_step(d, 8, surv, kept, 0.35f, 0.17f, 0.1f, longs);
      }
      return d;
    };
    const DraftDepth l0{1.f, kBatchDrafts, kBatchDrafts, 0, 0.f, kBatchDrafts, 0};
    const DraftDepth code2 = deep(l0, 0.92f, 40, 2, 2), chat2 = deep(l0, 0.65f, 40, 2, 2), code3 = deep(l0, 0.92f, 40, 3, 2), turn2 = deep(code2, 0.65f, 40, 2, 2);
    check(code2.few == kLongDrafts && code2.longs > 30 && code2.late == l0.late, "depth: two code entries draft seven", 0);
    check(chat2.few == kBatchDrafts && chat2.longs == 0, "depth: two chat entries draft five", 0);
    check(code3.few == kBatchDrafts && code3.deep == 0.f, "depth: three entries say nothing about seven where two are the most", 0);
    check(turn2.few == kBatchDrafts, "depth: code that turns to chat goes back to five", 0);
    DraftDepth three = code2;
    three.now = kShortDrafts;
    draft_depth_step(three, 8, [](int, int) { return 0.9f; }, [](int q) { return q < 4 ? 3 : -1; }, 0.35f, 0.17f, 0.1f, 4);
    check(three.deep == code2.deep && three.few == kLongDrafts, "depth: a pass of three leaves the judgement of seven alone", 0);
    for (int b = 0; b < 32 + short_bodies(32) + kLongMax; ++b) {
      const PassBodies pn{32, short_bodies(32), kLongMax};
      int S = 0, nd = 0;
      body_pass(b, pn, &S, &nd);
      check(pass_body(S, nd, pn) == b && b < pn.count(), "bodies: each has one count of entries and of drafts", 0);
    }
    check(short_bodies(3) == 0 && short_bodies(4) == 1 && short_bodies(32) == 13, "bodies: none of three drafts for fewer than four entries", 0);
  }
  {  // the step prices learned by trial (server/step_prices.h). The world: a step of S sessions and R rows takes 27 + 1.25 body rows + 2.2 S ms; small steps
     // have fewer sessions, a cut one keeps all of its own. Set prices far off
    const float set[4] = {15.5f, 3.33f, 57.f, 1.1f};
    auto body = [](int R) { return spec_body_rows(R); };
    auto real = [&](int S, int R) { return 27.f + 1.25f * body(R) + 2.2f * S; };
    StepPrices p;
    p.init(set);
    float q[kPriceBodies];
    check(!p.fill(16, q) && q[0] == 0.f && p.every(16) == StepPrices::kLearn, "prices: nothing tried, the set ones and many trials", 0);
    std::mt19937 g(3);
    int tried = 0;
    for (uint64_t t = 0; t < 1500; ++t) {
      const int S = 13 + (int)(g() % 4), from = 3 * S + 4 + (int)(g() % 24), pick = std::min(from, S < 15 ? 40 : 48), R = nudged_rows(from, pick, StepPrices::nudge(t, p.every(S)));
      tried += R != pick;
      p.add(S, R, from, pick, real(S, R) * (1.f + .04f * std::sin((float)t)));
    }
    check(p.fill(16, q) && p.fill(13, q) && !p.fill(32, q) && !p.fill(6, q), "prices: a class goes by its own trials", 0);
    check(p.every(16) == StepPrices::kServe && tried > 60 && tried < 160, "prices: fewer trials once a class is known", tried);
    p.fill(16, q);
    const float d = q[spec_body(48)] - q[spec_body(40)], e = q[spec_body(40)] - q[spec_body(32)];
    check(std::fabs(d - 10.f) < 2.5f && std::fabs(e - 10.f) < 3.5f, "prices: a size against the next at the same sessions, not as the steps of that size happen to be", (int)(10 * d));
    bool up = true;
    for (int b = 1; b < kPriceBodies; ++b) up = up && q[b] > q[b - 1];
    check(up, "prices: a larger step always costs more", 0);
    const float was = q[spec_body(48)];
    p.add(16, 48, 60, 48, 2000.f), p.add(16, 48, 60, 48, NAN), p.add(16, 48, 60, 48, -1.f), p.add(16, 24, 60, 48, 5.f), p.add(16, 12, 12, 0, 40.f), p.fill(16, q);
    check(std::fabs(q[spec_body(48)] / was - 1.f) < .03f, "prices: one step beside other work moves little, others are not taken", 0);
    for (uint64_t t = 0; t < 6000; ++t) {
      const int S = 13 + (int)(g() % 4), from = 3 * S + 4 + (int)(g() % 24), pick = std::min(from, 48), R = nudged_rows(from, pick, StepPrices::nudge(t, 8));
      p.add(S, R, from, pick, 1.3f * real(S, R));
    }
    p.fill(16, q);
    check(std::fabs(q[spec_body(48)] - q[spec_body(40)] - 13.f) < 2.f, "prices: a slower clock is followed", (int)(10 * (q[spec_body(48)] - q[spec_body(40)])));
    {  // one trial that stood still while a class is new: no size is priced out; a slowdown while only one kind of trial comes in is not taken for a price
      StepPrices z;
      z.init(set);
      for (int i = 0; i < 6; ++i) z.add(16, 48, 60, 48, real(16, 48));
      z.add(16, 40, 60, 48, 5.f), z.add(16, 40, 60, 48, 900.f);
      for (int i = 0; i < 12; ++i) z.add(16, 48, 60, 48, real(16, 48)), z.add(16, 56, 60, 48, i ? real(16, 56) : 900.f);
      check(z.fill(16, q) && q[spec_body(40)] > .8f * q[spec_body(48)] && q[spec_body(16)] > .4f * q[spec_body(48)] && q[spec_body(56)] < 1.2f * q[spec_body(48)], "prices: a stalled trial prices no size out", (int)q[spec_body(16)]);
      for (int i = 0; i < 40; ++i) z.add(16, 48, 60, 48, 1.3f * real(16, 48));
      z.fill(16, q);
      const float s0 = q[spec_body(48)] - q[spec_body(40)];
      check(s0 > 6.f && s0 < 20.f, "prices: a general slowdown is not a size's price", (int)(10 * s0));
    }
    {  // the first step of a class stood still; later its picks move on to another size
      StepPrices z;
      z.init(set);
      z.add(16, 48, 60, 48, 3000.f);
      for (int i = 0; i < 60; ++i) z.add(16, 48, 60, 48, real(16, 48)), z.add(16, 40, 60, 48, real(16, 40));
      check(z.fill(16, q) && std::fabs(q[spec_body(48)] / real(16, 48) - 1.f) < .05f, "prices: a stalled first step is soon forgotten", (int)q[spec_body(48)]);
      for (int i = 0; i < 200; ++i) z.add(16, 64, 80, 64, real(16, 64));
      int at = 0;
      check(z.scale(5) == 0.f && z.scale(4, &at) > 0.f && at == spec_body(64), "prices: the anchor is the size picked most of late", at);
    }
    int odd = 0, even = 0, sum = 0;
    for (uint64_t t = 0; t < 990; ++t) { const int k = StepPrices::nudge(t, 32); sum += k, (t & 1 ? odd : even) += k != 0; }
    check(!sum && odd == 30 && even == 30 && StepPrices::nudge(1, 0) == 0, "prices: as many smaller as larger, for both of two groups in turn", odd);
    StepPrices l;
    l.init(set);
    check(l.load("8:16=58.9,20=69.2/16:16=66,48=128.3") && l.fill(7, q) && q[spec_body(20)] == 69.2f && l.fill(16, q) && q[spec_body(48)] == 128.3f && q[spec_body(32)] > 66.f && !l.load("8:16") && !l.load("99:16=1") && !l.load("8:20=3,16=2"),
          "prices: a text of them", 0);
    // the rows of a trial
    bool ok = nudged_rows(60, 48, 0) == 48 && nudged_rows(60, 48, -1) == 40 && nudged_rows(60, 48, 1) == 56 && nudged_rows(50, 48, 1) == 50 && nudged_rows(48, 48, 1) == 48 && nudged_rows(30, 20, -1) == 16 &&
              nudged_rows(30, 16, -1) == 16 && nudged_rows(30, 16, 1) == 20 && nudged_rows(18, 16, 1) == 18 && nudged_rows(14, 14, 1) == 14;
    for (int from = 17; from <= 128; ++from)
      for (int pick = 16; pick <= from; ++pick)
        for (int k : {-1, 1}) {
          const int r = nudged_rows(from, pick, k);
          ok = ok && r >= 16 && r <= from && (r == pick || spec_body(r) == spec_body(pick) + k);
        }
    check(ok, "trials: one body off, within what the entries brought", 0);
  }
  {  // the confidence put right: the world's drafts hold more often than the drafter says (logit + 0.6 at the first, - 0.4 at the third)
    Trust tr;
    trust_start(tr);
    const float off[kLongDrafts] = {.6f, 0.f, -.4f, 0.f, 0.f, 0.f, 0.f};
    std::mt19937 g(9);
    std::uniform_real_distribution<float> u(0.f, 1.f), lg(-1.f, 3.f);
    auto step = [&](int kind, bool turned) {
      float sv[5], x[kLongDrafts], s = 1.f;
      for (int j = 0; j < 5; ++j) sv[j] = s *= 1.f / (1.f + std::exp(-lg(g)));
      trust_apply(tr, kind, sv, 5, x);
      int held = 0;
      while (held < 5 && u(g) < 1.f / (1.f + std::exp(-(x[held] + (turned ? -off[held] : off[held]))))) ++held;
      TrustSum t{};
      trust_seen(tr.c[kind], x, 5, held, t);
      trust_learn(tr.c[kind], t);
    };
    const float was = tr.c[0][0].b;
    for (int i = 0; i < 6000; ++i) step(1, false);
    check(std::fabs(tr.c[1][0].b - .6f) < .15f && std::fabs(tr.c[1][1].b) < .15f && std::fabs(tr.c[1][2].b + .4f) < .2f, "trust: each draft's own offset is found", (int)(1000 * tr.c[1][0].b));
    check(tr.c[0][0].b == was, "trust: the other kind of session is left alone", 0);
    for (int i = 0; i < 12000; ++i) step(1, true);
    check(std::fabs(tr.c[1][0].b + .6f) < .15f, "trust: a change of the text is followed", (int)(1000 * tr.c[1][0].b));
    float sv[3] = {.9f, .5f, 0.f}, x[kLongDrafts];
    trust_apply(tr, 0, sv, 3, x);
    check(std::fabs(sv[0] - .9f) < 1e-4f && std::fabs(sv[1] - .5f) < 1e-4f && sv[2] >= 0.f && sv[2] < 1e-5f, "trust: no offset, no change; a draft not made stays at nothing", 0);
    TrustSum none{};
    trust_seen(tr.c[0], x, 0, 0, none);
    const float b0 = tr.c[0][0].b;
    trust_learn(tr.c[0], none);
    check(tr.c[0][0].b == b0, "trust: a step without drafts teaches nothing", 0);
  }
  std::printf("spec_batch_test: %d checks over %d iterations, %d failed\n", checks, kIters, fails);
  return fails ? 1 : 0;
}
