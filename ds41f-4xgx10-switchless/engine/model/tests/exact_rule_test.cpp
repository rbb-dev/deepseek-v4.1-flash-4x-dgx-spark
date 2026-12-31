// The exact shared steps' settings (model/exact_rule.h), on the host, no GPU. Holds:
//  H1  DSGB10_NORM_EXACT: unset / empty / 0 / 1 are values; 2, -1, "01x", " 1", "1 " and "on" are refused
//  H2  DSGB10_WIDE_EXACT: every value 0..95 without bit 32 is a value (and returns itself); 32..63 with bit 32, 96 and up, signs
//      and text are refused; 95 is the whole exact wide body
//  H3  DSGB10_WIDE_EXACT_MT: 1 and 2 only, default 1; GQ: 0, 2, 4 and each plus 16, default 0; R16_EXACT: 0..63
//  H3b DSGB10_WIDE_EXACT_RS: 0, 1, 2 only, default 0; fp8_form
//  H4  env_error names the first setting outside its range, with its text, and says 0 for a good set; unset settings are good
//  H5  the defaults are the present behaviour: every parser of an unset setting returns 0 (MT: 1)
//  H6  DSGB10_WIDE_EXACT_SH: 0 and 1 are values; unset / empty follow DSGB10_WIDE_SH (the second argument); 2, -1, "01", "on" are refused;
//      env_error names it with its text, and the five-setting overload still says 0 for a good set
//  H7  DSGB10_WIDE (wide_rows): the row limit of a start for a 64 and a 96 build: 17..build taken, above it the build's, 16 and under 0
//  H8  DSGB10_NARROW_MOE: off when unset, empty or 0; 2..16 and each plus 32 are values; 1, 17..33, 49 and up, signs and text are refused
//  H9  wide_disagree: four ranks alike agree; one rank of another build limit, another DSGB10_WIDE in force, or another DSGB10_WIDE_PRICE
//      ratio is named (rank and both values). Its RED: built with -DPICO_OLD_RULES (no comparison) H9 fails
//  H10 DSGB10_DRAFT_HEAD4_BATCH (dspark/draft_rule.h): unset, empty and 0 are off; 1..160 are values and return themselves; 161 and up,
//      signs, spaces and text are refused; env_error names a value outside the range with its text
//  H12 DSGB10_DRAFT_FP4: unset, empty and 0 are none; 1..15 are values (a sum of 1, 2, 4 and 8); 16 and up, signs and text are refused;
//      env_error names a value outside them with its text
//  H13 DSGB10_PF_OVL_FFN: unset, empty and 0 are off, 1 is on; 2, signs, spaces and text are refused; env_error names it
//  H14 DSGB10_PF_DEEPSELECT (kernels/deepselect_rule.h): unset, empty, 0 and 1 are values; others, signs, spaces and text are refused;
//      env_error names it
//  H15 DSGB10_MOE_UP_V2 and DSGB10_MOE_DN_V2 (kernels/moe_v2_rule.h): unset, empty, 0 and 1 are values; 2, signs, spaces, text and a
//      second digit are refused; env_error names each with its text, and each setting is checked on its own
//  H16 DSGB10_PF_WOB_DIST (model/exact_rule.h): unset and empty are 128 (the default), 0 is off, 1 to 128 are the most rows of a pass that takes the
//      distributed wo_b; 129, signs, spaces and text are refused; env_error names it; the four ranks must agree on its effective value (kAgreeEnv,
//      agree_env_hash: unset, empty and 128 are one value)
//  H17 DSGB10_MOE_RSV_SM (kernels/moe_rsv_rule.h): unset, empty and 0 are off, 1 to 8 are the SMs left free; 9, signs, spaces and text are
//      refused; env_error names it. It is not one of the settings the ranks must share: it moves no byte any rank sends
//  H18 DSGB10_MOE_DN54, DSGB10_MOE_UP_R16B and DSGB10_MOE_FUSED16 (kernels/moe_v2_rule.h, the same parser): the values of H15; env_error
//      names each with its text, each checked on its own and with the other two on
// Every row has its control: a parser that accepts everything, or one that refuses one value too many, compiled into this test must
// FAIL the same check (reported as "control rejected").
// Command: exact_rule_test (exit 0 = all pass)
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>

#include "attn/scan_rule.h"
#include "kernels/moe_rsv_rule.h"
#include "kernels/moe_v2_rule.h"
#include "model/exact_rule.h"

namespace {

int fails = 0, checks = 0;
bool quiet = false;  // the controls' expected failures are not printed
void check(bool ok, const char* what, long a = 0, long b = 0) {
  ++checks;
  if (ok) return;
  if (++fails <= 40 && !quiet) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
}

// the wrong rules the controls run
int accept_all(const char* e) { return e && *e ? std::atoi(e) : 0; }  // no range at all
int off_by_one_wide(const char* e) {                                   // refuses 95
  const int v = model::exact::wide_exact(e);
  return v == 95 ? -1 : v;
}

// each check runs against the real parser and the control: the control must fail it
template <class F>
void both(const char* what, F&& body) {
  const int before = fails;
  body(+[](const char* e) { return model::exact::wide_exact(e); }, false);
  const bool real_ok = fails == before;
  const int mid = fails, cmid = checks;
  quiet = true;
  body(accept_all, true);
  body(off_by_one_wide, true);
  quiet = false;
  const bool control_failed = fails > mid;
  fails = mid, checks = cmid;  // the controls' failures are expected: not counted
  check(control_failed, what);
  if (real_ok && control_failed) std::printf("control rejected: %s\n", what);
}

}  // namespace

int main() {
  using namespace model::exact;

  // H1
  check(norm_exact(nullptr) == 0 && norm_exact("") == 0 && norm_exact("0") == 0 && norm_exact("1") == 1, "H1 norm values");
  for (const char* bad : {"2", "-1", "01x", " 1", "1 ", "on", "10", "1.0"}) check(norm_exact(bad) == -1, bad);

  // H2
  int wide_bad = 0;
  for (int v = 0; v <= 200; ++v) {
    char t[16];
    std::snprintf(t, sizeof t, "%d", v);
    const bool allowed = v <= 95 && !(v & 32);
    if (allowed ? wide_exact(t) != v : wide_exact(t) != -1) ++wide_bad;
  }
  check(wide_bad == 0, "H2 wide values 0..200 (allowed: 0..95 without bit 32)", wide_bad);
  check(wide_exact("95") == 95 && wide_exact("95") == (kWideFamilies | kWideRowGroup), "H2 95 is the whole exact wide body");
  for (const char* bad : {"-1", "96", "127", "32", "33", "x", "9 5", "0x5f", "+95"}) check(wide_exact(bad) == -1, bad);
  check(wide_exact(nullptr) == 0 && wide_exact("") == 0, "H2 unset is 0");

  // H3
  check(wide_mt(nullptr) == 1 && wide_mt("") == 1 && wide_mt("1") == 1 && wide_mt("2") == 2, "H3 mt values");
  for (const char* bad : {"0", "3", "-1", "x", "12"}) check(wide_mt(bad) == -1, bad);
  for (const char* good : {"0", "2", "4", "16", "18", "20"}) check(wide_gq(good) == std::atoi(good), good);
  for (const char* bad : {"1", "3", "5", "6", "8", "17", "19", "32", "-2", "x"}) check(wide_gq(bad) == -1, bad);
  int r16_bad = 0;
  for (int v = 0; v <= 100; ++v) {
    char t[16];
    std::snprintf(t, sizeof t, "%d", v);
    if (v <= 63 ? r16_exact(t) != v : r16_exact(t) != -1) ++r16_bad;
  }
  check(r16_bad == 0, "H3 r16 values 0..100 (allowed 0..63)", r16_bad);

  // H4
  char msg[200];
  check(env_error(nullptr, nullptr, nullptr, nullptr, nullptr, msg, sizeof msg) == 0, "H4 all unset is good");
  check(env_error("1", "95", "2", "4", "0", msg, sizeof msg) == 0, "H4 the served set is good");
  check(env_error("2", "96", "3", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_NORM_EXACT=2"), "H4 names the first", 0, 0);
  check(env_error("1", "96", "3", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT=96"), "H4 wide", 0, 0);
  check(env_error("1", "95", "3", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_MT=3"), "H4 mt", 0, 0);
  check(env_error("1", "95", "2", "1", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_GQ=1"), "H4 gq", 0, 0);
  check(env_error("1", "95", "2", "4", "64", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_R16_EXACT=64"), "H4 r16", 0, 0);

  // H3b DSGB10_WIDE_EXACT_RS: 0, 1 and 2 only, default 0; env_error(msg, n) names it
  check(wide_rs(nullptr) == 0 && wide_rs("") == 0 && wide_rs("0") == 0 && wide_rs("1") == 1 && wide_rs("2") == 2, "H3b rs values");
  for (const char* bad : {"3", "-1", "x", "10", "01 "}) check(wide_rs(bad) == -1, bad);
  // the forms by site at the wide steps' row counts (mode 2)
  struct { int rows; Fp8Form wqa, wqb, engram; } forms[] = {
      {17, kPairs, kSerial4, kRowGroup}, {20, kPairs, kSerial4, kRowGroup}, {24, kPairs, kSerial4, kRowGroup}, {28, kPairs, kSerial4, kRowGroup},
      {32, kSplit, kSerial4, kRowGroup}, {40, kSplit, kSerial4, kSplit},    {48, kSplit, kSerial4, kSplit},    {56, kSplit, kSerial4, kShared},
      {64, kSplit, kSerial4, kShared},   {80, kSplit, kSerial4, kShared},   {96, kSplit, kSerial4, kShared},   {112, kSplit, kSerial4, kShared},
      {128, kSplit, kSerial4, kShared}};
  for (const auto& f : forms)
    check(fp8_form(2, kRsWqaWkv, f.rows) == f.wqa && fp8_form(2, kRsWqb, f.rows) == f.wqb && fp8_form(2, kRsWqbIx, f.rows) == f.wqb &&
              fp8_form(2, kRsWob, f.rows) == f.wqb && fp8_form(2, kRsEngram, f.rows) == f.engram, "RED: the forms of mode 2", f.rows);
  for (int site = 0; site <= kRsEngram; ++site)
    for (int r : {17, 32, 64, 96, 128})
      check(fp8_form(1, site, r) == (site == kRsWqaWkv ? kSerial4 : kSerial16) && fp8_form(0, site, r) == kRowGroup, "modes 1 and 0: every site, every row count");
  struct Cfg { int wn = 1, rs = -1; bool rp = true, rm = true; };
  for (const auto& [f, wn, rs, rp] : {std::tuple(kRowGroup, 1, 0, false), std::tuple(kPairs, 2, 0, false), std::tuple(kSerial4, 1, 4, false), std::tuple(kSerial8, 1, 8, false),
                                      std::tuple(kSerial16, 1, 16, false), std::tuple(kSplit, 1, 0, true), std::tuple(kShared, 1, 0, false)}) {
    Cfg c;
    use_form(c, f);
    check(c.wn == wn && c.rs == rs && c.rp == rp && c.rm == (f == kShared), "a form's settings", (int)f);
  }
  setenv("DSGB10_WIDE_EXACT_RS", "3", 1);
  check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_RS=3"), "H3b env_error names RS=3", 0, 0);
  setenv("DSGB10_WIDE_EXACT_RS", "2", 1);
  check(!(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_RS")), "H3b RS=2 is a value", 0, 0);
  unsetenv("DSGB10_WIDE_EXACT_RS");

  // H5
  check(norm_exact(nullptr) == 0 && wide_exact(nullptr) == 0 && wide_gq(nullptr) == 0 && r16_exact(nullptr) == 0 && wide_mt(nullptr) == 1,
        "H5 the defaults are the present behaviour");

  // H6
  check(wide_exact_sh("1", false) == 1 && wide_exact_sh("0", true) == 0, "H6 0 and 1 are values whatever WIDE_SH says");
  check(wide_exact_sh(nullptr, true) == 1 && wide_exact_sh("", true) == 1 && wide_exact_sh(nullptr, false) == 0 && wide_exact_sh("", false) == 0,
        "H6 unset follows DSGB10_WIDE_SH");
  for (const char* bad : {"2", "-1", "01", "on", " 1", "1 ", "10", "1.0"}) check(wide_exact_sh(bad, true) == -1, bad);
  check(env_error("1", "95", "2", "4", "0", "1", msg, sizeof msg) == 0, "H6 the served set with the setting is good");
  check(env_error("1", "95", "2", "4", "0", "2", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_EXACT_SH=2"), "H6 names it", 0, 0);
  check(env_error(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, msg, sizeof msg) == 0, "H6 all unset, with the setting, is good");
  {  // control: a parser with no range (any number is a value) must fail the refusals above
    auto accept_any = [](const char* e) { return e && *e ? std::atoi(e) : 0; };
    quiet = true;
    const int mid = fails, cmid = checks;
    check(accept_any("2") == -1, "control");
    const bool failed = fails > mid;
    fails = mid, checks = cmid;
    quiet = false;
    check(failed, "H6 control: a parser with no range is caught by 2");
  }

  // H7: DSGB10_WIDE, the row limit of a start (wide_rows(value, decode rows, the build's rows)): the limit's range for a 64 and a 96 build
  {
    bool clamped = true;
    check(wide_rows(nullptr, 16, 64) == 0 && wide_rows("", 16, 64) == 0 && wide_rows("0", 16, 64) == 0 && wide_rows("16", 16, 64) == 0,
          "H7 unset, empty, 0 and 16: the steps stay within 16 rows");
    check(wide_rows("17", 16, 64) == 17 && wide_rows("48", 16, 64) == 48 && wide_rows("64", 16, 64) == 64, "H7 a 64 build takes 17 to 64");
    check(wide_rows("65", 16, 64, &clamped) == 64 && clamped, "H7 a 64 build clamps 65 to 64 and says so");
    check(wide_rows("96", 16, 64, &clamped) == 64 && clamped, "H7 a 64 build clamps 96 to 64 and says so (the limit asked is not the limit in force)");
    check(wide_rows("64", 16, 64, &clamped) == 64 && !clamped, "H7 64 on a 64 build is not clamped");
    check(wide_rows("65", 16, 96) == 65 && wide_rows("80", 16, 96) == 80 && wide_rows("81", 16, 96) == 81 && wide_rows("96", 16, 96) == 96,
          "H7 a 96 build takes 65 to 96");
    check(wide_rows("96", 16, 96, &clamped) == 96 && !clamped, "H7 96 on a 96 build is not clamped");
    check(wide_rows("97", 16, 96, &clamped) == 96 && clamped && wide_rows("128", 16, 96) == 96, "H7 a 96 build clamps 97 and 128 to 96");
    check(wide_rows("64", 16, 96) == 64, "H7 the null arm: 64 on a 96 build is a 64-row limit");
  }

  // H8: DSGB10_NARROW_MOE, against the list written out
  {
    check(narrow_moe(nullptr) == 0 && narrow_moe("") == 0 && narrow_moe("0") == 0, "H8 unset, empty and 0 are off");
    int wrong = 0, wrong_all = 0;
    for (int v = 1; v <= 80; ++v) {
      const std::string t = std::to_string(v);
      const bool good = (v >= 2 && v <= 16) || (v >= 34 && v <= 48);
      wrong += narrow_moe(t.c_str()) != (good ? v : -1);
      wrong_all += accept_all(t.c_str()) != (good ? v : -1);
    }
    check(wrong == 0, "H8 1..80: 2..16 and 34..48 are values, the rest is refused", wrong);
    check(wrong_all > 0, "H8 control: a parser with no range is caught");
    for (const char* t : {"-9", "9x", " 9", "9 ", "on"}) check(narrow_moe(t) == -1, "H8 text is refused");
  }

  // H9: the wide steps' settings across the four ranks
  {
    WideAgree a[4];
    for (auto& x : a) x.build_rows = 128, x.wide_rows = 128;
    char msg[256];
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 four ranks alike agree");
    a[2].build_rows = 96, a[2].wide_rows = 96;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSK_WIDE_ROWS") && std::strstr(msg, "rank 2") && std::strstr(msg, "96"),
          "H9 a rank built for 96 beside 128 is named");
    a[2].build_rows = 128;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE") && std::strstr(msg, "rank 2"),
          "H9 a rank whose DSGB10_WIDE is 96 is named");
    a[2].wide_rows = 128, a[3].price[1] = 1.2f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_PRICE") && std::strstr(msg, "rank 3"),
          "H9 a rank with its own DSGB10_WIDE_PRICE is named");
    for (auto& x : a) x.price[1] = 1.2f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 the same prices on all four agree");
    // the gate's other per-rank inputs (RED: built with -DPICO_AGREE_LIMITS_ONLY, which compares the limits only, these FAIL)
    for (auto& x : a) x.cost[0] = 15.5f, x.cost[1] = 3.33f, x.cost[2] = 57.f, x.cost[3] = 1.1f, x.trim16 = 1, x.tc[0] = 19.f, x.tc[1] = 2.9f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 the served cost and trim on all four agree");
    a[1].cost[3] = 0.01f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_COST") && std::strstr(msg, "rank 1"),
          "H9 gate a rank with its own DSGB10_WIDE_COST is named");
    a[1].cost[3] = 1.1f, a[3].smin = 0.5f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_SMIN") && std::strstr(msg, "rank 3"),
          "H9 gate a rank with its own DSGB10_WIDE_SMIN is named");
    a[3].smin = 0.f, a[2].trim16 = 0;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_BATCH_TRIM") && std::strstr(msg, "rank 2"),
          "H9 gate a rank with the trim off is named");
    a[2].trim16 = 1, a[2].tc[1] = 3.f;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_BATCH_TRIM_COST") && std::strstr(msg, "rank 2"),
          "H9 gate a rank with its own DSGB10_BATCH_TRIM_COST is named");
    // every other per-rank input of the rows, gates and draft pass, and the confidence network's file
    // (RED: built with -DPICO_AGREE_NO_ENV, which leaves them out, these FAIL)
    a[2].tc[1] = a[0].tc[1];
    for (int r = 0; r < 4; ++r) {
      for (int i = 0; i < kAgreeEnvN; ++i) a[r].env[i] = env_text_hash(i % 3 ? "4" : nullptr);
      a[r].cf_file = fnv32("weights", 7) | 1u;
    }
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 env the same settings and file on all four agree");
    a[3].env[1] = env_text_hash("6");  // DSGB10_WIDE_S=6 on rank 3 only
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_WIDE_S") && std::strstr(msg, "rank 3"),
          "H9 env red: a rank with its own DSGB10_WIDE_S is named");
    a[3].env[1] = a[0].env[1], a[1].env[0] = env_text_hash("1");  // DSGB10_BUDGET set on rank 1 only
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_BUDGET") && std::strstr(msg, "rank 1"),
          "H9 env red: a setting set on one rank and unset on rank 0 is named");
    a[1].env[0] = a[0].env[0], a[2].cf_file = fnv32("weightz", 7) | 1u;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_CF_MLP") && std::strstr(msg, "rank 2") &&
              std::strstr(msg, "a different or damaged file") && std::strstr(msg, "hash"),
          "H9 env red: a rank whose confidence network file differs is named");
    // the abliteration variants: every rank applies its own file's edit to its slice of wo_b, so a rank whose file differs (replaced
    // by hand, a different revision) would mix two edits into one reply; the set's fingerprint must be the same on all four
    a[2].cf_file = a[0].cf_file;
    for (int r = 0; r < 4; ++r) a[r].ablit_print = 0x5eed0002u;
    check(wide_disagree(a, 4, msg, sizeof msg) == 0, "H9 ablit the same variant files on all four agree");
    a[1].ablit_print = 0x5eed0003u;
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "abliteration") && std::strstr(msg, "rank 1"),
          "H9 ablit red: a rank whose variant files differ is named");
    a[1].ablit_print = a[0].ablit_print;
    check(env_text_hash("") != env_text_hash(nullptr), "H9 env an empty setting is not an unset one");
    static_assert(kAgreeEnvN == 33, "the agreement's names: each one needs its case below");
    for (const char* name : {"DSGB10_CF_TAIL", "DSGB10_WIDE_AR", "DSGB10_RING_RSBAL", "DSGB10_PF_OVL_FFN", "DSGB10_PF_WOB_DIST", "DSGB10_OEA",
                             "DSGB10_WIDE_OEA", "DSGB10_NORM_EXACT", "DSGB10_WIDE_EXACT", "DSGB10_R16_EXACT", "DSGB10_CERT_SAMPLED", "DSGB10_DRAFT_SHORT", "DSGB10_DRAFT_LONG", "DSGB10_ROUNDS2", "DSGB10_CERT4", "DSGB10_DRAFT_SEE", "DSGB10_PATTERN", "DSGB10_PF_PLACED", "DSGB10_TRUST"}) {  // each one is compared
      int i = 0;
      while (i < kAgreeEnvN && std::strcmp(kAgreeEnv[i], name) != 0) ++i;
      check(i < kAgreeEnvN, "H9 env: the name is in the agreement");
      if (i == kAgreeEnvN) continue;
      const uint32_t keep = a[2].env[i];
      a[2].env[i] = env_text_hash("7");
      check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, kAgreeEnv[i]) && std::strstr(msg, "rank 2") &&
                std::strstr(msg, a[0].env[i] ? "another value" : "unset on rank 0"), "H9 env red: a rank's own DSGB10_CF_TAIL / _WIDE_AR / _RING_RSBAL / _PF_OVL_FFN / _PF_WOB_DIST is named");
      a[2].env[i] = keep;
    }
    a[1].env[2] = 0, a[0].env[2] = env_text_hash("1");  // set on rank 0, unset on rank 1
    check(wide_disagree(a, 4, msg, sizeof msg) == 1 && std::strstr(msg, "unset on that rank") && std::strstr(msg, "rank 1"),
          "H9 env red: a setting rank 0 has and another rank lacks says that rank lacks it");
  }

  // H10 DSGB10_DRAFT_HEAD4_BATCH
  {
    using dspark::rule::head4_batch;
    using dspark::rule::kMaxPassRows;
    check(head4_batch(nullptr) == 0 && head4_batch("") == 0 && head4_batch("0") == 0, "H10 unset, empty and 0 are off");
    int bad = 0;
    for (int v = 1; v <= kMaxPassRows; ++v) bad += head4_batch(std::to_string(v).c_str()) != v;
    check(bad == 0, "H10 every row count 1..160 is a value", bad);
    for (const char* t : {"161", "1000", "-1", "+8", " 8", "8 ", "08x", "x", "0x10", "8.5", "99999999999999999999"})
      check(head4_batch(t) == -1, t);
    check(kMaxPassRows == 5 * 32, "H10 the most rows are 5 a session for 32 sessions");
    const char* old = std::getenv("DSGB10_DRAFT_HEAD4_BATCH");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_DRAFT_HEAD4_BATCH", "161", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_DRAFT_HEAD4_BATCH=161") && std::strstr(msg, "1..160"), "H10 env_error names it");
    setenv("DSGB10_DRAFT_HEAD4_BATCH", "16", 1);
    check(env_error(msg, sizeof msg) == 0, "H10 env_error: 16 is good");
    if (old) setenv("DSGB10_DRAFT_HEAD4_BATCH", keep.c_str(), 1);
    else unsetenv("DSGB10_DRAFT_HEAD4_BATCH");
  }

  // H11 DSGB10_ROUNDS2
  {
    Rounds2 v;
    using attn::scanrule::split;
    check(!split(2, 65536, 65536, 1) && split(2, 262144, 262144, 1) && split(2, 65536, 65536 * 8, 1), "H13 one long conversation is split, sooner with more rows");
    check(!split(1, 131072, 131072, 1) && split(1, 262144, 262144, 1) && split(1, 131072, 131072 * 8, 1), "H13 the same where the pool is searched");
    check(!split(2, 8 * 8192, 16 * 8192, 1) && split(2, 8 * 32768, 8 * 32768, 1) && !split(1, 8 * 16384, 8 * 16384, 1) && split(1, 8 * 32768, 8 * 32768, 1), "H13 several conversations count together");
    check(!split(1, 8 * 16384, 128 * 16384, 128) && split(1, 8 * 131072, 128 * 131072, 128), "H13 a large step is judged by the group");
    check(!stream_keep(1) && !stream_keep(16) && stream_keep(17) && stream_keep(128), "H12 the stream is kept from 17 rows on");
    check(rounds2(nullptr, &v) && v.ffn == 8 && v.attn == 16 && v.attn_to == 32, "H11 unset: the defaults");
    check(rounds2("", &v) && v.ffn == 8, "H11 empty: the defaults");
    check(rounds2("0,0,0", &v) && v.ffn == 0 && v.attn == 0 && v.attn_to == 0, "H11 none");
    check(rounds2("9,12,40", &v) && v.ffn == 9 && v.attn == 12 && v.attn_to == 40, "H11 three counts");
    for (const char* t : {"8", "8,16", "8,16,32,1", "8,16,32x", "-1,16,32", "8,-1,32", "8,16,-1", "x", "on"}) check(!rounds2(t, &v), t);
    const char* old = std::getenv("DSGB10_ROUNDS2");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_ROUNDS2", "8,16", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_ROUNDS2=8,16"), "H11 env_error names it");
    setenv("DSGB10_ROUNDS2", "0,0,0", 1);
    check(env_error(msg, sizeof msg) == 0, "H11 env_error: 0,0,0 is good");
    if (old) setenv("DSGB10_ROUNDS2", keep.c_str(), 1);
    else unsetenv("DSGB10_ROUNDS2");
  }

  // H12 DSGB10_DRAFT_FP4
  {
    using dspark::rule::draft_fp4;
    check(draft_fp4(nullptr) == 0 && draft_fp4("") == 0 && draft_fp4("0") == 0, "H12 unset, empty and 0 are none");
    for (int v = 0; v <= 20; ++v) {
      const bool ok = v <= 15;
      check(draft_fp4(std::to_string(v).c_str()) == (ok ? v : -1), "H12 the sums of 1, 2, 4 and 8 are values, nothing else", v);
    }
    for (const char* t : {"-2", "+2", " 2", "2 ", "02x", "x", "0x4", "1e1", "99999999999999999999"}) check(draft_fp4(t) == -1, t);
    const char* old = std::getenv("DSGB10_DRAFT_FP4");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_DRAFT_FP4", "16", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_DRAFT_FP4=16"), "H12 env_error names it");
    setenv("DSGB10_DRAFT_FP4", "15", 1);
    check(env_error(msg, sizeof msg) == 0, "H12 env_error: 15 is good");
    if (old) setenv("DSGB10_DRAFT_FP4", keep.c_str(), 1);
    else unsetenv("DSGB10_DRAFT_FP4");
  }

  // H13 DSGB10_PF_OVL_FFN
  {
    check(pf_ovl_ffn(nullptr) == 0 && pf_ovl_ffn("") == 0 && pf_ovl_ffn("0") == 0 && pf_ovl_ffn("1") == 1, "H13 unset, empty, 0 and 1");
    for (const char* t : {"2", "10", "01", "-1", "+1", " 1", "1 ", "on", "true"}) check(pf_ovl_ffn(t) == -1, t);
    const char* old = std::getenv("DSGB10_PF_OVL_FFN");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_PF_OVL_FFN", "2", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_PF_OVL_FFN=2"), "H13 env_error names it");
    setenv("DSGB10_PF_OVL_FFN", "1", 1);
    check(env_error(msg, sizeof msg) == 0, "H13 env_error: 1 is good");
    if (old) setenv("DSGB10_PF_OVL_FFN", keep.c_str(), 1);
    else unsetenv("DSGB10_PF_OVL_FFN");
  }

  // H14 DSGB10_PF_DEEPSELECT
  {
    using dsk::deepselect::mode;
    check(mode(nullptr) == 0 && mode("") == 0 && mode("0") == 0 && mode("1") == 1, "H14 unset, empty, 0, 1");
    for (const char* t : {"2", "3", "10", "01", "-1", "+1", " 1", "1 ", "on", "true"}) check(mode(t) == -1, t);
    const char* old = std::getenv("DSGB10_PF_DEEPSELECT");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_PF_DEEPSELECT", "3", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_PF_DEEPSELECT=3"), "H14 env_error names it");
    setenv("DSGB10_PF_DEEPSELECT", "1", 1);
    check(env_error(msg, sizeof msg) == 0, "H14 env_error: 1 is good");
    if (old) setenv("DSGB10_PF_DEEPSELECT", keep.c_str(), 1);
    else unsetenv("DSGB10_PF_DEEPSELECT");
  }

  // H15 DSGB10_MOE_UP_V2 and DSGB10_MOE_DN_V2
  {
    using dsk::moev2::flag;
    check(flag(nullptr) == 0 && flag("") == 0 && flag("0") == 0 && flag("1") == 1, "H15 unset, empty, 0, 1");
    for (const char* t : {"2", "10", "01", "00", "-1", "+1", " 1", "1 ", "on", "true", "1x", "0x1"}) check(flag(t) == -1, t);
    // the controls: one set of probes (each value and each refusal) through the real parser passes, and through a parser with no range, and
    // through one that refuses 1, fails
    int (*real)(const char*) = +[](const char* e) { return dsk::moev2::flag(e); };
    int (*accept_any)(const char*) = +[](const char* e) { return e && *e ? std::atoi(e) : 0; };
    int (*refuse_one)(const char*) = +[](const char* e) { const int v = dsk::moev2::flag(e); return v == 1 ? -1 : v; };
    auto probes = [](int (*f)(const char*)) {
      return f(nullptr) == 0 && f("") == 0 && f("0") == 0 && f("1") == 1 && f("2") == -1 && f("01") == -1 && f(" 1") == -1 &&
             f("on") == -1 && f("-1") == -1;
    };
    check(probes(real), "H15 probes pass on the real parser");
    check(!probes(accept_any), "H15 control rejected: a parser with no range passes the probes");
    check(!probes(refuse_one), "H15 control rejected: a parser that refuses 1 passes the probes");
    for (const char* name : {"DSGB10_MOE_UP_V2", "DSGB10_MOE_DN_V2"}) {
      const char* old = std::getenv(name);
      const std::string keep = old ? old : "";
      char msg[200];
      setenv(name, "2", 1);
      check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, name) && std::strstr(msg, "=2"), "H15 env_error names it");
      setenv(name, "1", 1);
      check(env_error(msg, sizeof msg) == 0, "H15 env_error: 1 is good");
      setenv(name, "0", 1);
      check(env_error(msg, sizeof msg) == 0, "H15 env_error: 0 is good");
      if (old) setenv(name, keep.c_str(), 1);
      else unsetenv(name);
    }
  }

  // H16 DSGB10_PF_WOB_DIST
  {
    check(pf_wob_dist("0") == 0 && pf_wob_dist("1") == 1 && pf_wob_dist("64") == 64 && pf_wob_dist("128") == 128, "H16 0 (off), 1, 64, 128");
    check(pf_wob_dist(nullptr) == 128 && pf_wob_dist("") == 128, "H16 unset or empty is the default, every pass of up to 128 rows");
    int bad = 0;
    for (int v = 1; v <= 128; ++v) bad += pf_wob_dist(std::to_string(v).c_str()) != v;
    check(bad == 0, "H16 every row count 1..128 is a value", bad);
    for (const char* t : {"129", "1000", "-1", "+8", " 8", "8 ", "8x", "x", "0x10", "8.5", "99999999999999999999"}) check(pf_wob_dist(t) == -1, t);
    const char* old = std::getenv("DSGB10_PF_WOB_DIST");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_PF_WOB_DIST", "129", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_PF_WOB_DIST=129"), "H16 env_error names it");
    setenv("DSGB10_PF_WOB_DIST", "128", 1);
    check(env_error(msg, sizeof msg) == 0, "H16 env_error: 128 is good");
    if (old) setenv("DSGB10_PF_WOB_DIST", keep.c_str(), 1);
    else unsetenv("DSGB10_PF_WOB_DIST");
    // the controls: one set of probes through the real parser passes; through a parser with no upper bound, and through one that refuses 128,
    // it fails
    int (*real)(const char*) = +[](const char* e) { return pf_wob_dist(e); };
    int (*no_range)(const char*) = +[](const char* e) { return e && *e ? std::atoi(e) : 128; };
    int (*refuse_top)(const char*) = +[](const char* e) { const int v = pf_wob_dist(e); return v == 128 ? -1 : v; };
    auto probes = [](int (*f)(const char*)) {
      return f(nullptr) == 128 && f("") == 128 && f("0") == 0 && f("128") == 128 && f("129") == -1 && f("-1") == -1 && f("x") == -1;
    };
    check(probes(real), "H16 probes pass on the real parser");
    check(!probes(no_range), "H16 control rejected: a parser with no upper bound passes the probes");
    check(!probes(refuse_top), "H16 control rejected: a parser that refuses 128 passes the probes");

    // the ranks agree on the setting's effective value, not its text: unset, empty and 128 all mean every pass of up to 128 rows
    const char* kName = "DSGB10_PF_WOB_DIST";
    int wi = 0;
    while (wi < kAgreeEnvN && std::strcmp(kAgreeEnv[wi], kName) != 0) ++wi;
    check(wi < kAgreeEnvN, "H16 the setting is one the ranks must agree on");
    if (wi < kAgreeEnvN) {
      auto ranks_say = [&](const char* t0, const char* t1, const char* t2, const char* t3, char* m, size_t n) {
        WideAgree a[4] = {};
        const char* t[4] = {t0, t1, t2, t3};
        for (int r = 0; r < 4; ++r) a[r].build_rows = 128, a[r].env[wi] = agree_env_hash(kName, t[r]);
        return wide_disagree(a, 4, m, n);
      };
      char m[300];
      check(ranks_say(nullptr, "128", "", "128", m, sizeof m) == 0, "H16 agree: unset, 128, empty and 128 are one value");
      check(ranks_say("128", nullptr, "", nullptr, m, sizeof m) == 0, "H16 agree: 128 on rank 0, the others unset or empty");
      check(ranks_say(nullptr, nullptr, nullptr, nullptr, m, sizeof m) == 0, "H16 agree: unset on all four");
      check(ranks_say("64", "64", "64", "64", m, sizeof m) == 0, "H16 agree: 64 on all four");
      check(ranks_say(nullptr, "0", nullptr, nullptr, m, sizeof m) == 1 && std::strstr(m, kName) && std::strstr(m, "rank 1"),
            "H16 refused: off (0) on a rank, the default on the others");
      check(ranks_say("0", nullptr, nullptr, nullptr, m, sizeof m) == 1 && std::strstr(m, kName) && std::strstr(m, "rank 1"),
            "H16 refused: off (0) on rank 0, the default on the others");
      check(ranks_say("64", "128", "64", "64", m, sizeof m) == 1 && std::strstr(m, kName) && std::strstr(m, "rank 1"),
            "H16 refused: 64 against 128");
      check(ranks_say("64", "64", nullptr, "64", m, sizeof m) == 1 && std::strstr(m, kName) && std::strstr(m, "rank 2"),
            "H16 refused: 64 against unset (128)");
      check(ranks_say("64", "064", "64", "64", m, sizeof m) == 0, "H16 agree: 064 is 64");
      check(ranks_say(nullptr, "129", nullptr, nullptr, m, sizeof m) == 1 && std::strstr(m, kName) && std::strstr(m, "rank 1"),
            "H16 refused: a value outside 0 to 128 is never taken for the default");
    }
    // the other settings keep comparing their texts: an empty one is not an unset one, and the name decides nothing for them
    check(agree_env_hash("DSGB10_CF_TAIL", "") != agree_env_hash("DSGB10_CF_TAIL", nullptr), "H16 other names: empty is not unset");
    check(agree_env_hash("DSGB10_CF_TAIL", "128") != agree_env_hash("DSGB10_CF_TAIL", nullptr), "H16 other names: 128 is not unset");
    check(agree_env_hash("DSGB10_PF_OVL_FFN", "1") == env_text_hash("1") && agree_env_hash("DSGB10_PF_OVL_FFN", nullptr) == 0u,
          "H16 other names: the text's hash, 0 for unset");
  }

  // H17 DSGB10_MOE_RSV_SM
  {
    using dsk::moersv::value;
    check(value(nullptr) == 0 && value("") == 0 && value("0") == 0 && value("1") == 1 && value("8") == 8, "H17 unset, empty, 0, 1, 8");
    for (const char* t : {"9", "10", "01", "00", "-1", "+1", " 1", "1 ", "on", "true", "1x", "0x1", "99999999999999999999"})
      check(value(t) == -1, t);
    const char* old = std::getenv("DSGB10_MOE_RSV_SM");
    const std::string keep = old ? old : "";
    char msg[200];
    setenv("DSGB10_MOE_RSV_SM", "9", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_MOE_RSV_SM=9"), "H17 env_error names it");
    setenv("DSGB10_MOE_RSV_SM", "8", 1);
    check(env_error(msg, sizeof msg) == 0, "H17 env_error: 8 is good");
    if (old) setenv("DSGB10_MOE_RSV_SM", keep.c_str(), 1);
    else unsetenv("DSGB10_MOE_RSV_SM");
    // the controls: one set of probes through the real parser passes; through a parser with no upper bound, and through one that refuses 8, it fails
    int (*real)(const char*) = +[](const char* e) { return dsk::moersv::value(e); };
    int (*no_range)(const char*) = +[](const char* e) { return e && *e ? std::atoi(e) : 0; };
    int (*refuse_top)(const char*) = +[](const char* e) { const int v = dsk::moersv::value(e); return v == 8 ? -1 : v; };
    auto probes = [](int (*f)(const char*)) {
      return f(nullptr) == 0 && f("") == 0 && f("0") == 0 && f("8") == 8 && f("9") == -1 && f("01") == -1 && f("-1") == -1 && f("x") == -1;
    };
    check(probes(real), "H17 probes pass on the real parser");
    check(!probes(no_range), "H17 control rejected: a parser with no upper bound passes the probes");
    check(!probes(refuse_top), "H17 control rejected: a parser that refuses 8 passes the probes");
  }

  // H18 DSGB10_MOE_DN54, DSGB10_MOE_UP_R16B and DSGB10_MOE_FUSED16
  {
    const char* names[3] = {"DSGB10_MOE_DN54", "DSGB10_MOE_UP_R16B", "DSGB10_MOE_FUSED16"};
    int (*real)(const char*) = +[](const char* e) { return dsk::moev2::flag(e); };
    int (*accept_any)(const char*) = +[](const char* e) { return e && *e ? std::atoi(e) : 0; };
    int (*refuse_one)(const char*) = +[](const char* e) { const int v = dsk::moev2::flag(e); return v == 1 ? -1 : v; };
    auto probes = [](int (*f)(const char*)) {
      return f(nullptr) == 0 && f("") == 0 && f("0") == 0 && f("1") == 1 && f("2") == -1 && f("11") == -1 && f(" 1") == -1 &&
             f("yes") == -1 && f("-1") == -1;
    };
    check(probes(real), "H18 probes pass on the real parser");
    check(!probes(accept_any), "H18 control rejected: a parser with no range passes the probes");
    check(!probes(refuse_one), "H18 control rejected: a parser that refuses 1 passes the probes");
    std::string keep[3];
    bool had[3];
    for (int i = 0; i < 3; ++i) {
      const char* old = std::getenv(names[i]);
      had[i] = old != nullptr;
      keep[i] = old ? old : "";
      unsetenv(names[i]);
    }
    char msg[200];
    check(env_error(msg, sizeof msg) == 0, "H18 env_error: all three unset is good");
    for (int i = 0; i < 3; ++i) {
      for (const char* bad : {"2", "10", "-1", " 1", "on"}) {
        setenv(names[i], bad, 1);
        check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, names[i]) && std::strstr(msg, bad), "H18 env_error names it with its text");
      }
      setenv(names[i], "1", 1);
      check(env_error(msg, sizeof msg) == 0, "H18 env_error: 1 is good");
      setenv(names[i], "0", 1);
      check(env_error(msg, sizeof msg) == 0, "H18 env_error: 0 is good");
      unsetenv(names[i]);
    }
    // the other two on and valid, one bad: still named
    for (int j = 0; j < 3; ++j) setenv(names[j], "1", 1);
    setenv(names[2], "3", 1);
    check(env_error(msg, sizeof msg) == 1 && std::strstr(msg, names[2]), "H18 env_error names the bad one with the other two on");
    for (int i = 0; i < 3; ++i) {
      if (had[i]) setenv(names[i], keep[i].c_str(), 1);
      else unsetenv(names[i]);
    }
  }

  // the controls: the wrong rules must fail the checks above
  both("control: no range (accept_all) is caught by 96 and 32", [](int (*f)(const char*), bool) {
    check(f("96") == -1, "96 refused");
    check(f("32") == -1, "32 refused");
  });
  both("control: refusing 95 is caught by 95", [](int (*f)(const char*), bool) { check(f("95") == 95, "95 accepted"); });

  {  // DSGB10_DRAFT_SEE: which places of a block a place looks at, against the rule written out place by place
    auto right = [](auto f) {
      bool ok = true;
      for (int nd = 5; nd <= 7; ++nd)
        for (int see = 5; see <= 7; ++see)
          for (int j = 0; j < nd; ++j)
            for (int k = 0; k < nd; ++k)  // place k stands at position 100 + 1 + k
              ok = ok && (101 + k <= f(100, j, nd, see)) == !(j < see && k >= see);
      return ok;
    };
    using dspark::rule::sees_to;
    check(right([](int p, int j, int nd, int see) { return sees_to(p, j, nd, see); }), "see: the first places look at each other alone, the others at every place");
    bool same = true;
    for (int j = 0; j < 5; ++j) same = same && sees_to(40, j, 7, 5) == sees_to(40, j, 5, 5) && sees_to(40, j, 6, 5) == sees_to(40, j, 5, 7);
    check(same, "see: the first five of a longer block see what a block of five sees");
    check(!right([](int p, int, int nd, int see) { return p + (see < nd ? see : nd); }), "control: the bound put on every place is caught");
    check(!right([](int p, int j, int nd, int see) { return sees_to(p, j + 1, nd, see); }), "control: one place too few is caught");
    check(!right([](int p, int, int nd, int) { return p + nd; }), "control: no bound is caught");
  }

  std::printf("exact_rule_test: %d checks, %d failed\n", checks, fails);
  return fails != 0;
}
