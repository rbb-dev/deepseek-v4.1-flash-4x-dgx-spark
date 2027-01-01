// Long copy steps' rule (model/copy_run.h) and the 7-draft block's rule, on the host, no GPU. Holds:
//  H1  the cursor and the ladder against a plain reference on planted streams: a verbatim repeat of 4K tokens reaches steps of
//      63 drafts (a rule that never leaves 7 drafts, as before, fails here); every draft of a long step is the source's token; a
//      step is at most 8 rows, 29..32 rows or 57..64 rows; a repeat with edits has its long steps rejected in part and the cursor
//      comes back only after `enter << fails` matching tokens; a stream with no repeat never gets a long step
//  H2  copy_fit: for every n and both settings the step is at most 8 rows or fills a bucket with an exact body, the result is the
//      largest such n at most the asked one
//  H6  a copying session in a shared step: 15 drafts at most, the source's tokens, the same ladder, the two longest matches of a step; the cursor goes on when
//      steps of the two kinds alternate
//  H4  the settings: the parsers, the range refusals, the bits in StepIn::copy
//  H5  a long step's learner record is void (m = 0): outcome() takes nothing from it
//  L8  the 7-draft block runs only when no cursor is live at the bonus
//  P1  the rows a long step verifies past its first rejected row (LongRows, long_line): the cases, a count against an oracle
//      that scans the tokens, planted streams with and without edits, and the request line's text
//  R1  past the mirror's cap (a ring of its latest cap positions): a repeat whose sources lie within the ring still reaches long
//      steps of 63 drafts and the 7-draft proposals; the cursor never walks a position the ring gave away (on 186142b, whose
//      mirror stops at cap, none of this is found)
// Every row that guards a rule has its control: the wrong rule, compiled in, must FAIL the same check (printed "control rejected"):
// no walk; no `fails`; a ladder that climbs on a partly accepted step; a 16-row body allowed; the block without its rule; the first
// rejected row counted; a step of 8 rows counted; the bonus row counted.
// Build flags that show RED for the rule as it was before this change: -DCOPY_RUN_TEST_PRESENT_RULE (steps never leave 7 drafts),
// -DCOPY_RUN_TEST_NO_BLOCK_RULE (the block without the rule). Command: copy_run_test (exit 0 = all pass)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "model/copy_run.h"

using namespace model::copy;

namespace {

int fails = 0, checks = 0, controls = 0;
bool quiet = false;
bool say(bool ok, const char* what) {
  ++checks;
  if (!ok) {
    ++fails;
    if (!quiet) std::printf("FAIL: %s\n", what);
  }
  return ok;
}
// a check under a wrong rule must fail: its failure is counted as a rejected control, not as a failure
template <class F>
void control(const char* what, F&& body) {
  const int f0 = fails;
  quiet = true;
  body();
  quiet = false;
  const bool rejected = fails > f0;
  fails = f0;
  ++checks;
  if (rejected) {
    ++controls;
    std::printf("control rejected: %s\n", what);
  } else {
    ++fails;
    std::printf("FAIL: the control '%s' was not rejected (the check cannot see its rule)\n", what);
  }
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}

// ---- the simulated unit and the engine's step loop ---------------------------------------------------------------
struct Sim {
  std::vector<int32_t> tok;
  std::vector<uint32_t> tab;
  Unit u;
  explicit Sim(int cap, int tab_log2 = 15) : tok(cap, 0), tab((size_t)1 << tab_log2, 0) {
    u.tok = tok.data(), u.tab = tab.data(), u.mask = (uint32_t)tab.size() - 1, u.cap = cap, u.len = 0;
  }
};

struct Rules {  // the wrong rules of the controls
  bool no_walk = false;     // the cursor is not kept: dropped after every step
  bool no_fails = false;    // a long step rejected in part is forgotten
};

struct Result {
  int steps = 0, long_steps = 0, whole_long = 0, partial_long = 0, max_drafts = 0, bad_rows = 0, bad_tokens = 0, early_entry = 0;
  int out_tokens = 0;
  int long_rows = 0, long_past = 0;  // the long steps' drafts and those after the first rejected one, by a scan of the tokens
  LongRows lr;                       // the same, as the host counts them from each step's rows and emitted tokens
};

// The reply: positions P0 .. P0 + L - 1 hold text[0 .. L) with `edits` (position -> other token). The model's sample of row r
// (position P + r) is truth(P + r + 1). rows: the DSGB10_COPY_ROWS value (8 = long steps off). ring: the mirror's cap (0: room for
// the whole history, as before the ring); a smaller one holds the history's last `ring` positions.
int sure_n = 0, sure_wrong = 0, long_n = 0;  // long_follows against the step that came
Result drive(const std::vector<int32_t>& text, int L, const std::vector<int>& edits, int rows, int enter, const Rules& rl,
             bool present_rule, int ring = 0, int shared = 0) {  // shared: 1 every step a shared one, 2 every other one
  const int P0 = (int)text.size();
  Sim s(ring > 0 ? ring : P0 + L + 256);
  for (int i = 0; i < P0; ++i) s.tok[i % s.u.cap] = text[i];
  s.u.len = P0;
  index_range(s.u, 0, P0 - 1);
  auto truth = [&](int q) -> int32_t {  // the token at position q >= P0 of the reply
    const int j = q - P0;
    for (int e : edits)
      if (e == j) return 99991 + j % 7;  // an id nothing else holds
    return j < L ? text[j % P0] : 12345 + j;
  };
  const int cap = cap_idx(rows), xb = exact_mask(rows);
  Run run{}, ref{};  // ref: the right rule fed the same steps, for the shadow of `fails`
  Result R;
  // the given step: the first 8 tokens of the reply, the bonus after them
  int32_t rowtok[kMaxLong + 1];
  int pos0 = P0, count = 8;
  for (int r = 0; r < 8; ++r) rowtok[r] = truth(P0 + r);
  int32_t bonus = truth(P0 + 8);
  int step_rows = 8;
  bool verify = false;
  int32_t drafts[kMaxLong + 1];
  while (true) {
    const int P = pos0 + count;
    const bool plain = !present_rule && !shared && !rl.no_walk && !rl.no_fails;
    const bool sure = plain && verify && long_follows(run, s.u, pos0, step_rows, count, rowtok, bonus, P, P0 + L + 100 - 1 - P, cap, enter, xb);
    append_step(s.u, pos0, count, rowtok, bonus);
    ++R.steps;
    R.out_tokens += count;
    if (P - P0 >= L - (rows > 64 ? 134 : 70)) break;
    const int room = P0 + L + 100 - 1 - P;
    int n = 0;
    if (present_rule) {  // the rule before this change: the proposal after the bare tail, at most 7 drafts
      Match mt;
      n = propose(s.u, P, nullptr, 0, 7, kOrder, drafts, &mt);
    } else {
      const int prev_fails = run.fails, prev_idx = run.idx;
      (void)prev_idx;
      Run before = run;
      if (rl.no_walk && verify) run.cur = 0;  // the cursor was not kept
      const bool sh = shared == 1 || (shared == 2 && R.steps % 2);
      n = sh ? share_step(run, s.u, verify, pos0, step_rows, count, rowtok, bonus, P, room, cap, enter, drafts)
             : run_step(run, s.u, verify, pos0, step_rows, count, rowtok, bonus, P, room, cap, enter, xb, drafts);
      if (sh && n > kShareDrafts) ++R.bad_rows;
      int32_t refout[kMaxLong + 1];
      if (sh) share_step(ref, s.u, verify, pos0, step_rows, count, rowtok, bonus, P, room, cap, enter, refout);
      else run_step(ref, s.u, verify, pos0, step_rows, count, rowtok, bonus, P, room, cap, enter, xb, refout);
      if (rl.no_fails) run.fails = 0;
      (void)before;
      (void)prev_fails;
      // the entry rule: a long step may begin only when the cursor's match was `enter << fails` long
      if (n > kMaxDrafts && run.idx == 1 && run.len < (enter << ref.fails) && before.idx == 0) ++R.early_entry;
    }
    if (n > R.max_drafts) R.max_drafts = n;
    const bool is_long = n > kMaxDrafts;
    if (plain) long_n += is_long, sure_n += sure && is_long, sure_wrong += sure && !is_long;
    const int rws = 1 + n;
    if (!(rws <= 8 || (shared && rws <= 16) || (rws >= 29 && rws <= 32 && rows >= 32) || (rws >= 57 && rws <= 64 && rows >= 64) || (rws >= 113 && rws <= 128 && rows >= 128))) ++R.bad_rows;
    if (is_long) ++R.long_steps;
    rowtok[0] = bonus;
    for (int j = 0; j < n; ++j) rowtok[1 + j] = drafts[j];
    int acc = 0;  // drafts accepted: draft j (row j + 1) is the sample of row j
    while (acc < n && rowtok[1 + acc] == truth(P + 1 + acc)) ++acc;
    if (is_long) {
      // a long step's tokens are the source's: they are the mirror's tokens from the cursor on
      if (!present_rule)
        for (int j = 0; j < n; ++j)
          if (drafts[j] != tok_at(s.u, run.cur + j) || !held(s.u, run.cur + j)) ++R.bad_tokens;
      if (acc == n) ++R.whole_long; else ++R.partial_long;
      bool rejected = false;
      for (int j = 0; j < n; ++j) {  // every draft after the first one that is not the sample of the row before it
        if (rejected) ++R.long_past;
        if (rowtok[1 + j] != truth(P + 1 + j)) rejected = true;
      }
      R.long_rows += n;
    }
    R.lr.add(rws, 1 + acc);
    pos0 = P, count = 1 + acc, step_rows = rws, bonus = truth(P + count), verify = true;
  }
  return R;
}

std::vector<int32_t> random_text(int n, int vocab = 5000) {
  std::vector<int32_t> t(n);
  for (auto& x : t) x = (int32_t)(rnd() % vocab);
  return t;
}

void h1_stream() {
  const std::vector<int32_t> text = random_text(4096);
  const Rules ok;
  {  // a verbatim repeat of 4K tokens
    const Result r64 = drive(text, 4000, {}, 64, 32, ok, false);
    say(r64.max_drafts == 63, "H1: ROWS=64 reaches steps of 63 drafts on a verbatim repeat");
    say(r64.bad_rows == 0, "H1: ROWS=64: every step is at most 8 rows or 29..32 or 57..64 rows");
    say(r64.bad_tokens == 0, "H1: every draft of a long step is the source's token");
    say(r64.partial_long == 0 && r64.long_steps > 40, "H1: ROWS=64: long steps all accepted whole on a verbatim repeat");
    const Result r32 = drive(text, 4000, {}, 32, 32, ok, false);
    say(r32.max_drafts == 31 && r32.bad_rows == 0, "H1: ROWS=32 stops at 31 drafts and 29..32 rows");
    const Result r8 = drive(text, 4000, {}, 8, 32, ok, false);
    const Result r128 = drive(text, 4000, {}, 128, 32, ok, false);
    say(r128.bad_rows == 0 && r128.bad_tokens == 0 && r128.max_drafts == 127 && r128.partial_long == 0 && r128.steps < r64.steps * 2 / 3, "S1: ROWS=128: 127 drafts a step, every row count has a body, a third fewer steps");
    say(r8.max_drafts == 0 || r8.max_drafts <= 0, "H1: ROWS=8 never runs a long step");
    say(r64.steps < r32.steps && r32.steps < r8.steps, "H1: more rows, fewer steps for the same text");
  }
  {  // no repeat: every reply token differs from the text's
    std::vector<int> all;
    for (int j = 0; j < 700; ++j) all.push_back(j);
    const Result r = drive(text, 600, all, 64, 32, ok, false);
    say(r.long_steps == 0 && r.bad_rows == 0, "H1: a reply that repeats nothing never gets a long step");
  }
  {  // a repeat with edits: partial long steps, and no long step begins before enter << fails tokens matched
    std::vector<int> edits;
    for (int j = 300; j < 3900; j += 331) edits.push_back(j);
    const Result e128 = drive(text, 4000, edits, 128, 32, ok, false);
    say(e128.bad_rows == 0 && e128.bad_tokens == 0, "S3: ROWS=128: a repeat with edits: every row count has a body, every draft is the source's");
    const Result r = drive(text, 4000, edits, 64, 32, ok, false);
    say(r.long_steps > 0 && r.partial_long > 0, "H1: edits: long steps run and some are rejected in part");
    say(r.early_entry == 0, "H1: edits: a long step begins only after enter << fails matching tokens");
    say(r.bad_rows == 0 && r.bad_tokens == 0, "H1: edits: rows and tokens as allowed");
  }
}

// H6: a copying session in shared steps
void h6_shared() {
  const std::vector<int32_t> text = random_text(4096);
  const Rules ok;
  const Result r8 = drive(text, 4000, {}, 8, 32, ok, false), r = drive(text, 4000, {}, 64, 32, ok, false, 0, 1), m = drive(text, 4000, {}, 64, 32, ok, false, 0, 2);
  say(r.max_drafts == kShareDrafts && r.bad_rows == 0 && r.bad_tokens == 0, "H6: a verbatim repeat reaches 15 drafts, the source's tokens");
  say(r.partial_long == 0 && r.long_steps > 200 && r.steps * 8 < r8.steps, "H6: accepted whole, in far fewer steps");
  say(m.max_drafts == 63 && m.bad_rows == 0 && m.bad_tokens == 0 && m.partial_long == 0 && m.steps < r.steps, "H6: steps of the two kinds in turn keep one cursor");
  std::vector<int> all, edits;
  for (int j = 0; j < 700; ++j) all.push_back(j);
  for (int j = 300; j < 3900; j += 331) edits.push_back(j);
  say(drive(text, 600, all, 64, 32, ok, false, 0, 1).long_steps == 0, "H6: a reply that repeats nothing never gets one");
  const Result e = drive(text, 4000, edits, 64, 32, ok, false, 0, 1);
  say(e.partial_long > 0 && e.early_entry == 0 && e.bad_rows == 0 && e.bad_tokens == 0, "H6: edits: rejected in part, and back only after enter << fails tokens");
  control("H6: no walk reaches 15 drafts", [&] {
    Rules rl;
    rl.no_walk = true;
    say(drive(text, 4000, {}, 64, 32, rl, false, 0, 1).max_drafts == kShareDrafts, "no walk");
  });
  bool falls = share_worth(0) == kShareHold && share_worth(6) > 0.89f && share_worth(7) == kShareTail && share_worth(kShareDrafts - 1) <= kShareTail;
  for (int j = 1; j < kShareDrafts; ++j) falls = falls && share_worth(j) <= share_worth(j - 1) && share_worth(j) > 0.5f;
  say(falls, "H6: what a copied row is taken for falls along the run, and the rows past the seventh are worth less than likely drafts");
  const int len[6] = {0, 40, 90, 40, 33, 0};
  const bool want[6] = {false, true, true, false, false, false};
  for (int k = 0; k < 6; ++k) say(share_takes(len, 6, k) == want[k], "H6: the two longest matches of a step, the earlier entry on a tie");
  const int three[3] = {40, 33, 90};
  say(share_takes(three, 3, 0) && share_takes(three, 3, 1) && share_takes(three, 3, 2), "H6: all of a step of three");
  const int one[3] = {0, 0, 32};
  say(share_takes(one, 3, 2) && !share_takes(one, 3, 0), "H6: one alone");
  Sim s(64);
  Run q{};
  q.idx = 1, q.cur = 10, s.u.len = 40;
  for (int i = 0; i < 40; ++i) s.tok[i] = 100 + i;
  int32_t out[64];
  say(share_plan(q, s.u, 39, 100, out) == 15 && out[0] == 110 && out[14] == 124, "H6: from the cursor");
  say(share_plan(q, s.u, 39, 9, out) == 9 && share_plan(q, s.u, 39, 7, out) == 0 && share_plan(q, s.u, 39, 0, out) == 0, "H6: within the room; 7 or fewer is the short proposal's");
  say(share_plan(q, s.u, 20, 100, out) == 11, "H6: the source ends at the bonus");
  s.tok[19] = -1;
  say(share_plan(q, s.u, 39, 100, out) == 9, "H6: it stops at what is no token");
  q.idx = 0;
  say(share_plan(q, s.u, 39, 100, out) == 0, "H6: not on the first rung");
  say(share_from(nullptr) == 1 && share_from("") == 1 && share_from("0") == 0 && share_from("1") == 1 && share_from("2") == -1 && share_from("on") == -1 && share_from("01") == -1,
      "H6: DSGB10_COPY_SHARE");
}

// the present rule must fail the first check; the wrong rules must fail theirs
void h1_controls() {
  const std::vector<int32_t> text = random_text(4096);
  control("the present rule (7 drafts at most) reaches 63 drafts", [&] {
    const Result r = drive(text, 4000, {}, 64, 32, Rules{}, true);
    say(r.max_drafts == 63, "present rule reaches 63");
  });
  control("no walk: the cursor is dropped every step", [&] {
    Rules rl;
    rl.no_walk = true;
    const Result r = drive(text, 4000, {}, 64, 32, rl, false);
    say(r.max_drafts == 63, "no walk reaches 63");
  });
  std::vector<int> edits;
  for (int j = 300; j < 3900; j += 331) edits.push_back(j);
  control("no fails: a long step rejected in part is forgotten", [&] {
    Rules rl;
    rl.no_fails = true;
    const Result r = drive(text, 4000, edits, 64, 32, rl, false);
    say(r.early_entry == 0, "no fails: entry only after enter << fails");
  });
  control("the ladder climbs on a step whose drafts were not all accepted", [&] {
    const bool climb_partial = true;  // the wrong rule: the ladder is given count = step_rows whatever was accepted
    Run r{};
    r.cur = 100, r.len = 100, r.idx = 2, r.pos = 5;
    run_ladder(r, 64, 20, 2, 32);  // a long step with 20 of 64 tokens: the rung falls to 0
    say(r.idx == 0, "a partial step sets the rung to 0");
    Run q{};
    q.cur = 100, q.len = 100, q.idx = 2, q.pos = 5;
    run_ladder(q, 64, 64, 2, 32);
    say(q.idx == 2, "a whole step keeps the top rung");
    // the control rule: the ladder given count = step_rows always
    Run c{};
    c.cur = 100, c.len = 100, c.idx = 2, c.pos = 5;
    run_ladder(c, 64, climb_partial ? 64 : 20, 2, 32);
    say(c.idx == 0, "(control) the partial step set the rung to 0");
  });
}

void h1_ladder() {
  Run r{};
  r.cur = 50, r.len = 40, r.pos = 7;
  run_ladder(r, 8, 8, 2, 32);
  say(r.idx == 1, "ladder: whole step with len >= enter: rung 0 -> 1");
  run_ladder(r, 32, 32, 2, 32);
  say(r.idx == 2, "ladder: whole long step: rung 1 -> 2");
  run_ladder(r, 64, 64, 2, 32);
  say(r.idx == 2, "ladder: the top stays");
  run_ladder(r, 64, 10, 2, 32);
  say(r.idx == 0 && r.fails == 1, "ladder: a long step rejected in part: rung 0, fails 1");
  r.cur = 50, r.len = 40;
  run_ladder(r, 8, 8, 2, 32);
  say(r.idx == 0, "ladder: after one fail the entry needs enter << 1 = 64 matching tokens");
  r.len = 64;
  run_ladder(r, 8, 8, 2, 32);
  say(r.idx == 1, "ladder: 64 matching tokens enter again");
  run_ladder(r, 32, 32, 2, 32);
  say(r.fails == 0, "ladder: a long step accepted whole clears fails");
  for (int i = 0; i < 6; ++i) {
    r.idx = 2, r.cur = 5;
    run_ladder(r, 64, 3, 2, 32);
  }
  say(r.fails == kMaxFails, "ladder: fails stops at 3");
  r.cur = 50, r.len = 72, r.idx = 0;
  run_ladder(r, 8, 8, 0, 32);
  say(r.idx == 0, "ladder: ROWS=8 (cap 0) never climbs");
  r.cur = 0, r.idx = 1;
  run_ladder(r, 8, 8, 2, 32);
  say(r.idx == 0, "ladder: a dropped cursor sets the rung to 0");
}

void h1_walk() {
  Sim s(64);
  for (int i = 0; i < 40; ++i) s.tok[i] = i + 1;
  s.u.len = 40;
  Run r{};
  r.cur = 10, r.len = 9, r.pos = 30;
  const int32_t rows[3] = {99, 11, 12};  // rows[0] is the old bonus; accepted drafts tok[10], tok[11]... = 11, 12
  run_walk(r, s.u, 30, rows, 3, 13);  // emitted 11, 12, then the bonus 13 = tok[12]
  say(r.cur == 13 && r.len == 12, "walk: three tokens that equal the source advance the cursor by three");
  Run q{};
  q.cur = 10, q.len = 9, q.pos = 30;
  run_walk(q, s.u, 30, rows, 3, 77);
  say(q.cur == 0 && q.len == 0, "walk: a bonus that differs drops the cursor");
  Run w{};
  w.cur = 10, w.len = 9, w.pos = 31;
  run_walk(w, s.u, 30, rows, 3, 13);
  say(w.cur == 0, "walk: a cursor stamped at another position (another graph ran a step) is dropped");
  Run e{};
  e.cur = 39, e.len = 9, e.pos = 30;
  const int32_t one[1] = {5};
  run_walk(e, s.u, 30, one, 1, 40);  // tok[39] = 40: matches; then cur 40 is at the history's end
  say(e.cur == 40, "walk: reaches the history's end");
  run_walk(e, s.u, 40, one, 1, 41);
  say(e.cur == 0, "walk: never reads past the history");
  // a ring of 16 past its cap: positions [24, 40) held, position p in slot p % 16
  Sim g(16);
  for (int p = 0; p < 40; ++p) g.tok[p % 16] = p + 1;
  g.u.len = 40;
  Run a{};
  a.cur = 30, a.len = 9, a.pos = 50;
  const int32_t r3[3] = {99, 31, 32};
  run_walk(a, g.u, 50, r3, 3, 33);
  say(a.cur == 33 && a.len == 12, "R1 walk: a ring past its cap: the cursor walks the positions it holds");
  Run b{};
  b.cur = 20, b.len = 9, b.pos = 50;  // position 20's slot (4) holds position 36's token, 37; then 38, 39
  const int32_t r4[3] = {99, 37, 38};
  run_walk(b, g.u, 50, r4, 3, 39);
  say(b.cur == 0, "R1 walk: a source position the ring gave away drops the cursor, though its slot's tokens compare equal");
}

// R1: a text of period 1,000 (4,000 tokens) and a reply that goes on with it, on a mirror of 3,000 positions: the history passes
// the cap before the reply starts, and every source lies within the ring's last 1,000 positions.
void r1_past_cap() {
  std::vector<int32_t> text = random_text(1000);
  for (int i = 1000; i < 4000; ++i) text.push_back(text[i - 1000]);
  const Result r = drive(text, 4000, {}, 64, 32, Rules{}, false, 3000);
  say(r.max_drafts == 63 && r.long_steps > 40, "R1: past the cap (a ring of 3,000): long steps of 63 drafts on a repeat within it");
  say(r.bad_rows == 0 && r.bad_tokens == 0, "R1: past the cap: rows as allowed, every draft the held source's token");
  say(r.partial_long == 0, "R1: past the cap: the long steps of a verbatim repeat are accepted whole");
  const Result p = drive(text, 4000, {}, 8, 32, Rules{}, true, 3000);
  say(p.max_drafts == 7, "R1: past the cap: the proposals of up to 7 drafts go on too");
  const Result w = drive(text, 4000, {}, 64, 32, Rules{}, false, 999);  // a ring shorter than the period: no source is held
  say(w.long_steps == 0 && w.max_drafts == 0, "R1: a ring shorter than the repeat's period holds no source: nothing is copied");
}

void h2_fit() {
  for (int rows : {32, 64}) {
    const int xb = exact_mask(rows);
    int prev = -1;
    for (int n = 0; n <= 63; ++n) {
      const int f = copy_fit(n, xb);
      const int R = 1 + f;
      bool ok = f <= n;
      ok = ok && (R <= 8 || (R >= 21 && R <= 24) || (R >= 29 && R <= 32) || (rows >= 64 && ((R >= 41 && R <= 48) || (R >= 57 && R <= 64))));
      // the largest n' <= n with such a row count
      int best = 0;
      for (int m = 0; m <= n; ++m) {
        const int Rm = 1 + m;
        if (Rm <= 8 || (Rm >= 21 && Rm <= 24) || (Rm >= 29 && Rm <= 32) || (rows >= 64 && ((Rm >= 41 && Rm <= 48) || (Rm >= 57 && Rm <= 64)))) best = m;
      }
      ok = ok && f == best;
      char what[96];
      std::snprintf(what, sizeof what, "H2: rows %d, n %d -> %d (largest allowed %d)", rows, n, f, best);
      say(ok, what);
      ok = ok && f >= prev;
      prev = f;
    }
  }
  // with the record forms' bodies: 10, 12, 14 and 16 rows too, never another count from 9 to 16
  for (int rows : {32, 64}) {
    auto there = [rows](int R) {
      return R <= 8 || (R >= 10 && R <= 16 && R % 2 == 0) || (R >= 21 && R <= 24) || (R >= 29 && R <= 32) ||
             (rows >= 64 && ((R >= 41 && R <= 48) || (R >= 57 && R <= 64)));
    };
    for (int n = 0; n <= 63; ++n) {
      const int f = copy_fit(n, exact_mask(rows) | kForms);
      int best = 0;
      for (int m = 0; m <= n; ++m)
        if (there(1 + m)) best = m;
      char what[96];
      std::snprintf(what, sizeof what, "H2: record forms, rows %d, n %d -> %d (largest there %d)", rows, n, f, best);
      say(f == best, what);
    }
  }
  control("a 16-row body allowed", [&] {
    // the wrong rule: bucket 3 .. plus a body of 16 rows: 9..16 rows become allowed
    auto fit16 = [](int n) {
      const int xb = exact_mask(64);
      return (n >= 8 && n <= 15) ? n : copy_fit(n, xb);
    };
    for (int n = 8; n <= 15; ++n) say(1 + fit16(n) <= 8 || 1 + fit16(n) > 16, "never 9..16 rows");
  });
  say(copy_fit(63, exact_mask(32)) == 31 && copy_fit(40, exact_mask(32)) == 31, "H2: ROWS=32: 63 and 40 drafts fit to 31");
  say(copy_fit(55, exact_mask(64)) == 47, "H2: ROWS=64: 55 drafts (a bucket without a body) fit to 47");
}

void h4_settings() {
  say(rows_from(nullptr) == 8 && rows_from("") == 8 && rows_from("8") == 8 && rows_from("32") == 32 && rows_from("64") == 64 && rows_from("128") == 128,
      "H4: DSGB10_COPY_ROWS: unset, 8, 32, 64");
  for (const char* bad : {"16", "0", "9", "033", "64 ", " 32", "x", "-8", "4"})
    say(rows_from(bad) == -1, "H4: DSGB10_COPY_ROWS: a value outside 8 / 32 / 64 / 128 is refused");
  say(enter_from(nullptr) == 32 && enter_from("") == 32 && enter_from("8") == 8 && enter_from("72") == 72 && enter_from("16") == 16,
      "H4: DSGB10_COPY_ENTER: default 32, range 8..72");
  for (const char* bad : {"7", "73", "-1", "x", "3 2", "99999999999"})
    say(enter_from(bad) == -1, "H4: DSGB10_COPY_ENTER: a value outside 8..72 is refused");
  char msg[128];
  say(run_env_error(nullptr, nullptr, msg, sizeof msg) == 0, "H4: unset settings are good");
  say(run_env_error("16", nullptr, msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_COPY_ROWS=16"), "H4: the refusal names the setting and its text");
  say(run_env_error("64", "5", msg, sizeof msg) == 1 && std::strstr(msg, "DSGB10_COPY_ENTER=5"), "H4: the second setting is checked too");
  say(cap_idx(8) == 0 && cap_idx(32) == 1 && cap_idx(64) == 2 && cap_idx(128) == 3, "H4: the ladder's top by ROWS");
  say(exact_mask(128) == ((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11)) && long_drafts(3) == 127 && kMaxLong == 127,
      "H4: ROWS=128: bodies of 24, 32, 48, 64, 96 and 128 rows, 127 drafts");
  say(copy_fit(127, exact_mask(128)) == 127 && copy_fit(126, exact_mask(128)) == 126 && copy_fit(111, exact_mask(128)) == 95 && copy_fit(64, exact_mask(128)) == 63 && copy_fit(50, exact_mask(128)) == 47,
      "H2: ROWS=128: a count without a body falls to the next one below");
  say(exact_mask(8) == 0 && exact_mask(32) == ((1 << 1) | (1 << 3)) && exact_mask(64) == ((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7)), "H4: the exact buckets by ROWS");
  say(bucket_rows(kBucket24) == 24 && bucket_rows(kBucket32) == 32 && bucket_rows(kBucket48) == 48 && bucket_rows(kBucket64) == 64 && bucket_rows(kBucket96) == 96 &&
          bucket_rows(kBucket128) == 128,
      "H4: the bucket indices name the bodies' rows");
  // the table of twelve (the wide bodies of a 96 and a 128 build): the eight before, then 80, 96, 112 and 128 rows; a copy step never
  // reaches them (63 drafts at most). RED on the table of ten: bucket 10 is not 112 rows, 97 rows fall into the 96-row bucket
  {
    const int want[12] = {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128};
    bool ok = kNumBuckets == 12;
    for (int i = 0; i < 12 && ok; ++i) ok = ok && bucket_rows(i) == want[i];
    say(ok, "H4: the buckets are 20 24 28 32 40 48 56 64 80 96 112 128 rows");
    say(bucket_of_rows(97) == 10 && bucket_of_rows(112) == 10 && bucket_of_rows(113) == 11 && bucket_of_rows(128) == 11,
        "H4: 97 to 112 rows are bucket 10, 113 to 128 bucket 11");
    say(copy_fit(127, exact_mask(64)) == 63, "H2: 127 drafts fit to 63 (the 64-row body), never to a body of 112 or 128 rows");
    say(bucket_of_rows(17) == 0 && bucket_of_rows(33) == 4 && bucket_of_rows(64) == 7, "H4: 17 to 64 rows keep their buckets");
    say(bucket_of_rows(65) == 8 && bucket_of_rows(80) == 8 && bucket_of_rows(81) == 9 && bucket_of_rows(96) == 9,
        "H4: 65 to 80 rows are bucket 8, 81 to 96 bucket 9");
    say((exact_mask(64) >> 8) == 0 && (exact_mask(32) >> 8) == 0, "H4: no exact body past bucket 7: a long step stays within 64 rows");
    say(copy_fit(64, exact_mask(64)) == 63 && copy_fit(95, exact_mask(64)) == 63,
        "H2: more than 63 drafts fit to 63 (the 64-row body), never to a body of 80 or 96 rows");
  }
  // the same on two ranks, or the start stops: Settings compares word for word
  Settings a{1, 8, 64, 32, 0}, b = a;
  say(std::memcmp(&a, &b, sizeof a) == 0, "H4: equal settings compare equal");
  b.rows = 32;
  say(std::memcmp(&a, &b, sizeof a) != 0, "H4: a rank with another ROWS differs");
  b = a, b.enter = 16;
  say(std::memcmp(&a, &b, sizeof a) != 0, "H4: a rank with another ENTER differs");
  // the bits in StepIn::copy: the mode bits stay below them
  const int32_t w = (int32_t)(kRows | kAdapt) | (int32_t)(2 << 8 | 40 << 16);
  say(long_top(w) == 2 && long_enter(w) == 40 && (w & 255) == (kRows | kAdapt), "H4: the long bits sit beside the mode bits");
}

void h5_learner() {
  Pend p{};  // a long step's record is written void
  const Taken t = outcome(p, true, -1, 100, 5, 7);
  say(t.bucket < 0, "H5: a long step's void record gives no outcome");
  Pend q{};
  q.pos = 100, q.k = 0, q.n = 2, q.m = 3, q.bucket = 1, q.whole = 1;
  q.tok[0] = 7;
  say(outcome(q, true, -1, 100, 3, 7).bucket == 1, "H5: a short step's record still gives its outcome");
  say(kMaxDrafts == 7, "H5: the learner's proposals stay at 7 rows");
  say(verify_reach(5, true) == 7 && verify_reach(5, true, 8) == 7 && verify_reach(5, true, 32) == 63 && verify_reach(5, true, 64) == 63 && verify_reach(5, true, 128) == 127 && verify_reach(5, false, 64) == 5,
      "H4: the host's reach widens to 63 rows with long steps, and only with copy rows on");
}

void l8_block() {
  Run live{};
  live.cur = 40;
  Run dead{};
  say(!block_runs(live, 7, 5), "L8: no block while a cursor is live at the bonus");
  control("the block without its rule", [&] {
    auto wrong = [](const Run&, int accepted, int dyn) { return accepted >= dyn; };
    say(!wrong(live, 7, 5), "L8: no block while a cursor is live (wrong rule)");
  });
  say(block_runs(dead, 7, 5), "L8: the block runs after a step that accepted at least L drafts and no cursor is live");
  say(!block_runs(dead, 4, 5), "L8: the block waits for L accepted drafts");
}

// block_step: the decision k_spec_dyn takes, on a mirror whose source repeats (tokens 100 .. 119 twice) and a cursor left on it.
void l8_step() {
  int32_t tok[64];
  for (int i = 0; i < 20; ++i) tok[i] = 100 + i, tok[20 + i] = 100 + i;
  Unit known{};  // the second copy is being written: positions [0, 36) are known, the bonus is token 35's successor
  known.tok = tok, known.cap = 64, known.len = 36;
  Run rec{};
  rec.cur = 16, rec.len = 12, rec.pos = 36;  // predicts tok[16] = 116 for position 36 (the bonus after the last step)
  // a step that accepted 5 drafts emitted 6 tokens: rows[0 .. 5], and the bonus after them; the source continues 116 117 118 119 100 101
  const int32_t on_source[8] = {99, 116, 117, 118, 119, 100, 0, 0};  // rows[0] is the bonus the cursor was left at
  const int32_t off_source[8] = {99, 116, 117, 999, 119, 100, 0, 0};
  say(!block_step(rec, known, true, 36, on_source, 6, 101, 5), "L8: tokens that walk the live cursor keep the block out");
  say(block_step(rec, known, true, 36, off_source, 6, 101, 5), "L8: tokens that leave the source let the block run");
  say(!block_step(rec, known, true, 36, on_source, 4, 101, 5), "L8: fewer than L accepted drafts: no block, cursor or not");
  Run stale = rec;
  stale.pos = 30;  // left by a step another graph ran: the next walk drops it
  say(block_step(stale, known, true, 36, on_source, 6, 101, 5), "L8: a stale cursor does not hold the block back");
  say(block_step(rec, known, false, 36, on_source, 6, 101, 5), "L8: a given step starts the cursor over: the block runs");
  Run none{};
  say(block_step(none, known, true, 36, on_source, 6, 101, 5), "L8: no cursor: the block runs");
  say(rec.cur == 16 && rec.len == 12 && rec.pos == 36, "L8: the decision leaves the unit's record as it was");
  control("the cursor not walked", [&] {
    // a decision that reads the record without walking it keeps the block out for tokens that left the source too
    say(block_runs(rec, 5, 5), "L8: tokens that leave the source let the block run (cursor not walked)");
  });
}

void l8_ms() {
  float a[8] = {21.10f, 25.38f, 29.26f, 32.76f, 35.61f, 38.70f, 0.f, 0.f};
  extend_step_ms(a, 5, 7);
  say(std::fabs(a[6] - (38.70f + (38.70f - 35.61f))) < 1e-4f && std::fabs(a[7] - (a[6] + (a[6] - a[5]))) < 1e-4f,
      "L8: copy rows past the chain's 5 drafts extend by the last difference");
  float b[8] = {21.10f, 25.38f, 29.26f, 32.76f, 35.61f, 38.70f, 41.70f, 44.70f};
  extend_step_ms(b, 7, 7);
  say(b[6] == 41.70f && b[7] == 44.70f, "L8: with a block of 7 the given values stay");
  float c[8] = {1.f, 2.f, 3.f, 4.f, 5.f, 4.f, 0.f, 0.f};  // a falling difference adds nothing
  extend_step_ms(c, 5, 7);
  say(c[6] == 4.f && c[7] == 4.f, "L8: a difference below 0 extends flat");
}


// ---- P1. the rows a long step verifies past its first rejected row ----------------------------------------------------
struct Wrong1 {  // the first rejected row counted too
  int rows = 0, past = 0;
  void add(int sr, int n) {
    if (sr < kSoloLong || n < 1 || n > sr) return;
    rows += sr - 1, past += n < sr ? sr - n : 0;
  }
};
struct Wrong2 {  // a step of kStepRows rows counted
  int rows = 0, past = 0;
  void add(int sr, int n) {
    if (sr < kStepRows || n < 1 || n > sr) return;
    rows += sr - 1, past += n < sr ? sr - n - 1 : 0;
  }
};
struct Wrong3 {  // the bonus row counted among the rows
  int rows = 0, past = 0;
  void add(int sr, int n) {
    if (sr < kSoloLong || n < 1 || n > sr) return;
    rows += sr, past += n < sr ? sr - n - 1 : 0;
  }
};

// (step_rows, tokens emitted) -> the long rows verified and those past the first reject; one step each, then all of them in one object
template <class Acc>
bool p1_cases() {
  struct C {
    int sr, n, rows, past;
  };
  const C cs[] = {
      {1, 1, 0, 0},    {6, 3, 0, 0},   {8, 1, 0, 0},    {8, 8, 0, 0},    {11, 4, 0, 0},  // short steps count nothing, nor record drafts
      {32, 32, 31, 0},                                                    // every draft accepted
      {32, 1, 31, 30},                                                    // the first draft rejected: the other 30 were for nothing
      {32, 31, 31, 0},                                                    // the last draft rejected: nothing after it
      {32, 30, 31, 1},
      {29, 12, 28, 16},
      {64, 64, 63, 0},  {64, 1, 63, 62}, {64, 63, 63, 0}, {64, 10, 63, 53}, {57, 2, 56, 54},
      {64, 0, 0, 0},   {64, 65, 0, 0},                                    // a count the step cannot have is not counted
  };
  bool ok = true;
  Acc all;
  int rows = 0, past = 0;
  for (const C& c : cs) {
    Acc a;
    a.add(c.sr, c.n);
    if (a.rows != c.rows || a.past != c.past) {
      if (!quiet) std::printf("  P1: step of %d rows, %d emitted: rows %d past %d, want %d %d\n", c.sr, c.n, a.rows, a.past, c.rows, c.past);
      ok = false;
    }
    all.add(c.sr, c.n);
    rows += c.rows, past += c.past;
  }
  return ok && all.rows == rows && all.past == past;
}

void p1_count() {
  say(p1_cases<LongRows>(), "P1: the cases: short steps nothing; rows past the first reject by step");
  control("the first rejected row counted too", [] { say(p1_cases<Wrong1>(), "P1: the first rejected row counted too"); });
  control("a step of 8 rows counted", [] { say(p1_cases<Wrong2>(), "P1: a step of 8 rows counted"); });
  control("the bonus row counted among the rows", [] { say(p1_cases<Wrong3>(), "P1: the bonus row counted"); });
  {  // two requests' slices added, as the request's end adds its decode slices
    LongRows a, b, c;
    a.add(32, 5), a.add(64, 64), a.add(5, 2);
    b.add(64, 1), b.add(32, 31);
    c.add(32, 5), c.add(64, 64), c.add(5, 2), c.add(64, 1), c.add(32, 31);
    a.merge(b);
    say(a.rows == c.rows && a.past == c.past && c.rows == 31 + 63 + 63 + 31 && c.past == 26 + 0 + 62 + 0, "P1: merged slices equal one run's count");
  }
  {  // against an oracle that scans the tokens: random steps, drafts right with a chance p per row
    LongRows lr;
    int rows = 0, past = 0;
    for (int it = 0; it < 20000; ++it) {
      const int kind = (int)(rnd() % 4);
      const int sr = kind == 0 ? 1 + (int)(rnd() % 8) : kind == 1 ? 29 + (int)(rnd() % 4) : kind == 2 ? 57 + (int)(rnd() % 8) : 1 + (int)(rnd() % 64);
      const int n = sr - 1;
      const double pr = (rnd() % 10) / 9.0;
      std::vector<int32_t> draft(n), sample(n);
      for (int j = 0; j < n; ++j) sample[j] = (int32_t)(rnd() % 1000), draft[j] = ((rnd() & 0xFFFF) / 65536.0 < pr) ? sample[j] : sample[j] + 1;
      int acc = 0;  // the engine's accept: the longest matching prefix
      while (acc < n && draft[acc] == sample[acc]) ++acc;
      lr.add(sr, 1 + acc);
      if (sr >= kSoloLong) {  // up to 16 rows: record drafts, not a copy step
        bool rejected = false;
        rows += n;
        for (int j = 0; j < n; ++j) {
          if (rejected) ++past;
          if (draft[j] != sample[j]) rejected = true;
        }
      }
    }
    say(lr.rows == rows && lr.past == past && past > 0, "P1: 20,000 random steps: the count equals the oracle's scan of the tokens");
  }
  {  // the planted streams
    const std::vector<int32_t> text = random_text(4096);
    const Rules ok;
    const Result rep = drive(text, 4000, {}, 64, 32, ok, false);
    say(rep.lr.rows == rep.long_rows && rep.lr.rows > 0 && rep.lr.past == 0, "P1: a verbatim repeat: long rows verified, none past a reject");
    std::vector<int> edits;
    for (int j = 300; j < 3900; j += 331) edits.push_back(j);
    const Result ed = drive(text, 4000, edits, 64, 32, ok, false);
    say(ed.long_steps > 0 && ed.partial_long > 0 && ed.long_past > 0, "P1: premise: a repeat with edits has long steps rejected before their last draft");
    say(ed.lr.past == ed.long_past && ed.lr.rows == ed.long_rows, "P1: a repeat with edits: the count equals the scan of the tokens");
    const Result r32 = drive(text, 4000, edits, 32, 32, ok, false);
    say(r32.long_rows > 0 && r32.lr.past == r32.long_past && r32.lr.rows == r32.long_rows, "P1: ROWS=32: the same");
    std::vector<int> all;
    for (int j = 0; j < 700; ++j) all.push_back(j);
    const Result none = drive(text, 600, all, 64, 32, ok, false);
    say(none.lr.rows == 0 && none.lr.past == 0, "P1: a reply that repeats nothing: no long steps, nothing counted");
    const Result off = drive(text, 4000, edits, 8, 32, ok, false);
    say(off.lr.rows == 0 && off.lr.past == 0, "P1: ROWS=8: no long steps, nothing counted");
  }
}

void p1_line() {
  char b[256];
  LongRows l;
  l.rows = 345, l.past = 12;
  const int n = long_line(b, sizeof b, l, 6789);
  const char* want = ", long copy steps: rows past the first reject 12 of 345, of 6789 verify rows";
  say(std::strcmp(b, want) == 0 && n == (int)std::strlen(want), "P1: the request line's text and length");
  LongRows z;
  long_line(b, sizeof b, z, 0);
  say(std::strcmp(b, ", long copy steps: rows past the first reject 0 of 0, of 0 verify rows") == 0, "P1: a request with no long steps prints zeros");
  char s[16];
  const int m = long_line(s, sizeof s, l, 6789);
  say(m == (int)std::strlen(want) && std::strlen(s) == sizeof s - 1, "P1: a short buffer is cut at its end and the length asked for is returned");
}

}  // namespace

int main() {
  h1_stream();
  h1_ladder();
  h1_walk();
  h1_controls();
  h6_shared();
  h2_fit();
  h4_settings();
  h5_learner();
  l8_block();
  l8_step();
  l8_ms();
  r1_past_cap();
  p1_count();
  p1_line();
  for (const int above : {0, 4, 8, 12, 16}) {  // a full ring, the cursor just above its oldest position
    const int cap = 256, len = 1000, count = 8, pos0 = len - 1, P = pos0 + count;
    Sim s(cap);
    const auto tok = [](int q) { return (int32_t)(100 + q % 193); };
    for (int q = len - cap; q < len; ++q) s.tok[q % cap] = tok(q);
    s.u.len = len;
    Run r{};
    r.cur = len - cap + above, r.pos = pos0, r.len = 200, r.idx = 1;
    int32_t rows[9], out[kMaxLong + 1];
    for (int j = 0; j <= count; ++j) rows[j] = tok(r.cur + j - 1);
    const bool sure = long_follows(r, s.u, pos0, count, count, rows, rows[count], P, 1000, cap_idx(64), 16, exact_mask(64));
    append_step(s.u, pos0, count, rows, rows[count]);
    const int n = run_step(r, s.u, true, pos0, count, count, rows, rows[count], P, 1000, cap_idx(64), 16, exact_mask(64), out);
    say(!sure || n > kMaxDrafts, "red: a cursor the ring drops at this step promises no long one");
    say(sure == (n > kMaxDrafts), "and one it keeps does");
  }
  {  // Model::launch_drafts: a given step of a prompt's last token
    std::vector<int32_t> t;
    for (int i = 0; i < 40; ++i) t.push_back(500 + i);
    for (int i = 0; i < 30; ++i) t.push_back(900 + i);
    for (int i = 0; i < 20; ++i) t.push_back(500 + i);
    const int n = (int)t.size(), first = 520;  // inside the passage
    Sim a(256), b(256);
    const auto set = [&](Sim& s, int to) { std::copy(t.begin(), t.begin() + to, s.tok.begin()), s.u.len = to, index_range(s.u, 0, to - 1); };
    set(a, n), set(b, n - 1);
    append_step(a.u, n - 1, 1, &t[n - 1], first), append_step(b.u, n - 1, 1, &t[n - 1], first);
    say(a.u.len == n + 1 && a.u.len == b.u.len && a.u.base == b.u.base && a.tok == b.tok && a.tab == b.tab, "the mirror is as after a step that read the last token");
    Pend pd{};
    int32_t out[kMaxDrafts];
    Match m;
    const int got = propose(a.u, n, nullptr, 0, kMaxDrafts, kOrder, out, &m);
    say(got == kMaxDrafts && out[0] == 521 && out[got - 1] == 520 + got, "the first token's copies");
    pd.pos = n, pd.n = pd.m = (int8_t)got, pd.bucket = (int8_t)m.bucket, pd.whole = 1;
    std::copy(out, out + got, pd.tok);
    say(outcome(pd, false, -1, n - 1, 1, first).bucket < 0 && outcome(pd, false, -1, n, 1, 521).bucket < 0, "neither the pass nor a run that starts with one row scores them");
    const Taken k = outcome(pd, true, -1, n, 1 + got, 521 + got);
    say(k.bucket == m.bucket && k.landed == got, "the step that verifies them does");
  }
  say(sure_wrong == 0, "long_follows: a step it is sure of is a long one, its draft pass is not needed");
  say(long_n > 100 && 10 * sure_n >= 9 * long_n, "red: and it is sure of nine in ten");
  std::printf("long steps %d, known before the draft pass %d\n", long_n, sure_n);
  std::printf("copy_run_test: %d checks, %d failed, %d controls rejected\n", checks, fails, controls);
  return fails ? 1 : 0;
}
