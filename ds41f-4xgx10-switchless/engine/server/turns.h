// The turns' line between runs: which waiting request leads the next run, how long a turn is, when a freed seat is worth a
// new run (no engine state; tested by tests/turns_test.cpp). A run takes requests of any YaRN factor (a step rotates each
// of its rows by its own factor: model::ops::StepIn::fac); DSGB10_YARN_MIX=0 (a test control) keeps one factor a run, the
// factors taking turns (yarn_mix, same_run, lead_other_factor, waiting_groups).
//
// `--slice N` keeps the older rule: turns of N tokens.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <utility>

namespace turns {

// DSGB10_YARN_MIX: unset or anything but "0", a run's requests may have different YaRN factors; "0" (the A/B's control): a run
// holds one factor and the factors take turns. Read once.
inline bool yarn_mix_from(const char* e) { return !(e && std::strcmp(e, "0") == 0); }
inline bool yarn_mix() {
  static const bool on = yarn_mix_from(std::getenv("DSGB10_YARN_MIX"));
  return on;
}
// Whether a request of factor `fac` joins a run whose first request has factor `first`: any factor with mix, else its own only.
inline bool same_run(int first, int fac, bool mix) { return mix || fac == first; }

// Before a run without mix (a run of one factor): when a request of another factor than the last run's waits, the first such
// request leads the run, so the factors alternate. Without it a request paused part-way through its turn (with drafts, the last row of a batch
// whose others ended their turn pauses to go on alone), which goes back to the front of the line, leads every run at
// its factor, and a request of another factor runs only when every request of that factor ends its turn in the same
// run. Requests of the same factor keep their order; with one factor waiting, nothing moves.
template <class Line, class FacOf>
void lead_other_factor(Line& line, int last_fac, FacOf fac_of) {
  if (last_fac == 0) return;
  auto it = std::find_if(line.begin(), line.end(), [&](const auto& f) { return fac_of(f) != last_fac; });
  if (it == line.end() || it == line.begin()) return;
  auto f = std::move(*it);
  line.erase(it);
  line.push_front(std::move(f));
}

// ---- the turn rule ----

// A request's place in the line: its last token's time; on a
// tie the one that waited more recently; then its id.
using GapKey = std::tuple<double, double, uint64_t>;

// What a request remembers of its waits: whether the last run before now took it (ran_last), and when its last wait ended (t_wait).
struct Wait {
  bool ran_last = false;
  double t_wait = 0;
};
// A run is formed with this request in it at `now`: if the run before did not take it, its wait ends now.
inline void formed(Wait& w, double now) {
  if (!w.ran_last) w.t_wait = now;
  w.ran_last = true;
}
// A run is formed without this request: it waits.
inline void left_out(Wait& w) { w.ran_last = false; }

// The line in the turn rule's order: the request longest without a token first. key_of(f) is a GapKey.
template <class Line, class KeyOf>
void order_by_gap(Line& line, KeyOf key_of) {
  std::stable_sort(line.begin(), line.end(), [&](const auto& a, const auto& b) { return key_of(a) < key_of(b); });
}

// f enters a line already in that order, behind every request that has gone longer without a token (equal keys: behind).
template <class Line, class Item, class KeyOf>
void insert_by_gap(Line& line, Item&& f, KeyOf key_of) {
  const GapKey k = key_of(f);
  auto it = std::upper_bound(line.begin(), line.end(), k, [&](const GapKey& v, const auto& x) { return v < key_of(x); });
  line.insert(it, std::forward<Item>(f));
}

// Who of a line is longest without a token, and its wait in
// ms; at(f): a Seat
struct Seat {
  double t_tok;  // s; 0: none yet
  bool decodes;  // il::decodes
  uint64_t id;
};
struct Oldest {
  uint64_t id = 0;
  double ms = 0;
};
template <class Line, class At>
Oldest oldest(const Line& line, double now, At at) {
  Oldest o;
  double t = now;
  for (const auto& f : line)
    if (const Seat s = at(f); s.t_tok > 0 && s.decodes && s.t_tok < t) t = s.t_tok, o.id = s.id;
  o.ms = 1e3 * (now - t);
  return o;
}

// The groups the waiting requests make for the turns: the requests in sets of `cap` (a run's size). With mix, one line of
// every factor; without, per YaRN factor (a run's rows then share one factor, so each factor waiting is at least one group).
// Only those a turn can serve make groups; one at least while
// anyone waits
struct Anyone {
  template <class F>
  bool operator()(const F&) const {
    return true;
  }
};
template <class Line, class FacOf, class Served = Anyone>
int waiting_groups(const Line& waiting, size_t cap, FacOf fac_of, bool mix = false, Served served = {}) {
  if (cap == 0) return 0;
  std::map<int, size_t> n;
  for (const auto& f : waiting)
    if (served(f)) ++n[mix ? 0 : fac_of(f)];
  int g = 0;
  for (const auto& kv : n) g += (int)((kv.second + cap - 1) / cap);
  return std::max(g, waiting.empty() ? 0 : 1);
}

// The length of a turn in ms. G the bound, groups the number of sets of requests waiting for a turn beside the one that runs
// (K - 1 in the design), c the cost of a turn change, age the time the request longest without a token has already waited.
// No group waiting: no turn (infinity). Else the longest the bound allows: G / groups - c, and cut so that the request longest
// without a token is back within G of its last token (G - age - c). Not below 0.
inline double turn_ms(double G, int groups, double c, double age) {
  if (groups <= 0 || G <= 0) return std::numeric_limits<double>::infinity();
  const double t = std::min(G / groups - c, G - age - c);
  return t > 0 ? t : 0;
}

inline double step_prior_ms(size_t n) {
  static const double at[7][2] = {{2, 40}, {3, 48}, {4, 63}, {8, 82}, {16, 143}, {24, 146.5}, {32, 153.2}};
  if (n < 2) return 25.77;
  for (int j = 1; j < 7; ++j)
    if ((double)n <= at[j][0]) return at[j - 1][1] + (at[j][1] - at[j - 1][1]) * ((double)n - at[j - 1][0]) / (at[j][0] - at[j - 1][0]);
  return at[6][1];
}

// Nobody decodes: 0. PICO_OLD_RULES: a line by two points.
inline double decoders_step_ms(size_t n, double last_ms, size_t last_n) {
  if (n == 0) return 0.0;
#ifdef PICO_OLD_RULES
  (void)last_ms, (void)last_n;
  const size_t m = std::min<size_t>(n, 32);
  return 25.77 + 15.9 * (double)(std::min<size_t>(m, 16) - 1) + (m > 16 ? 0.55 * (double)(m - 16) : 0.0);
#else
  const double p = step_prior_ms(n);
  return last_ms > 0 && last_n > 0 ? last_ms * p / step_prior_ms(last_n) : p;
#endif
}

// The steps of a run: the last one's time and sessions.
struct RunSteps {
  size_t on;       // entries in the step in progress
  double ms = 0;   // the last step's time
  size_t n = 0;    // and its entries
  size_t sum = 0;  // the entries of every step
  int steps = 0;
  explicit RunSteps(size_t entries) : on(entries) {}
  void step(double step_ms, size_t on_after) {
    if (on > 0) ms = step_ms, n = on, sum += on, ++steps;  // nobody is in the step behind the last one
    on = on_after;
  }
  size_t mean_n() const { return steps ? std::max<size_t>(1, (sum + steps / 2) / steps) : 0; }
};

// The shared steps' GPU time by their rows, for the log
template <int kRows>
struct StepLog {
  double since = 0;  // s, the first step's; 0: none yet
  double ms[kRows + 1] = {};
  int64_t n[kRows + 1] = {};
  // A run's; the line when every_s have passed, else empty.
  std::string add(double now_s, const double* run_ms, const int* run_n, double every_s = 600) {
    int64_t steps = 0;
    for (int r = 0; r <= kRows; ++r) ms[r] += run_ms[r], n[r] += run_n[r], steps += n[r];
    if (!steps) return "";
    if (since <= 0) since = now_s;
    if (now_s - since < every_s) return "";
    std::string s = "shared steps, ms by rows (steps):";
    char b[48];
    for (int r = 0; r <= kRows; ++r)
      if (n[r]) std::snprintf(b, sizeof b, " %d: %.1f (%lld)", r, ms[r] / (double)n[r], (long long)n[r]), s += b;
    *this = {};
    return s;
  }
};

// A turn in steps: the turn's ms over the step's ms, at least one step. ms infinite (no turn): 0 (no limit).
inline int turn_steps(double ms, double step_ms) {
  if (!std::isfinite(ms)) return 0;
  const int n = step_ms > 0 ? (int)(ms / step_ms) : 1;
  return n < 1 ? 1 : n;
}

// Tokens a second a run loses with `empty` of its seats empty.
inline double seats_lost_tps(int empty) {
  static const double at[] = {0, 5, 9, 13, 17, 28, 40, 54, 68};
  if (empty <= 0) return 0;
  if (empty < 9) return at[empty];
  return at[8] + 14.0 * (empty - 8);
}

// Whether a run with `empty` seats and `left_ms` to go is
// worth ending for the waiting requests: the tokens lost
// against what a run's start costs.
inline bool refill_pays(int empty, double left_ms, double cost_tokens = 21.0) {
  return seats_lost_tps(empty) * left_ms / 1000.0 >= cost_tokens;
}

// Which set of prompt buffers a reader begins on (Cmd::rows_set). second: the second set is held and wanted. rest: the rows it has to read; standing: the most the
// standing set takes at once; pair: from how many rows on a piece in the second set runs as two passes. there_left: the rows left of a longer prompt that is read
// on the second set (0: none). brief: read beside decoders, it does not wait for that prompt when it is shorter or goes first.
inline int begins_on_set(bool second, int rest, int standing, int pair, bool slices, int there_left, bool brief, bool first) {
  if (!second || rest < std::min(standing + 1, pair)) return 0;
  return slices && brief && there_left > (first ? 0 : rest) ? 0 : 1;
}
// A prompt read whole uses the standing set while a pass is paused in the second.
inline bool whole_on_standing(int rows_set, bool other_paused) { return rows_set == 1 && other_paused; }
// Another reader's pass is paused in the second set, where this one is to go on: it goes on in the standing set instead of waiting, when its rest fits there
inline bool leaves_second_set(bool other_paused, int mid_rows, int rest, int standing) { return other_paused && mid_rows == 0 && rest <= standing; }

// A pause (the control word's pause bit) seen at a step: the entries go on through the step already queued, whose rows run
// in any case and whose tokens are the entry's own (the tokens of a step are kept), and stop after it. A step is queued
// behind the one just read when `queued_on`; with none queued the entry stops now.
// A run ended by its count: a window's count (kBatchWindow) is a pause, a turn rule's count is a turn's end.
inline bool ends_paused(bool paused, bool window_count) {
#ifdef PICO_EDGE_V1
  (void)window_count;
  return paused;
#else
  return paused || window_count;
#endif
}
inline bool stops_at_pause(bool queued_on) { return !queued_on; }
// A run of one session (spec_loop) with a count (turn_steps): it launches no step past the count, so
// nothing is in flight when the last one is read; its end by the count emits every token of that step and
// launches no feeding step.
// A pause (`paused`: a step read kCtlPause) ends it the same way: no further step, the queued one read to its end. Cut inside a step, a run in
// long copy steps would go on from a position whose compressor carry later rows of that step, or of the queued one, had overwritten.
inline bool solo_may_launch(int launched, int count, bool paused) {
  if (paused) return false;
#ifdef PICO_EDGE_V1
  (void)launched, (void)count;
  return true;
#else
  return count <= 0 || launched < count;
#endif
}
// Whether the step queued as number `launched` of its run (from 0) gives way to a pause: a run keeps its first three steps.
inline bool yields(int launched) {
#ifdef PICO_QUEUED_RUNS  // test only
  (void)launched;
  return false;
#else
  return launched >= 3;
#endif
}
// Whether spec_loop may queue a step behind one that is not read yet: that one has the rows [pos, pos + rows), the queued one starts behind its last accepted
// row and its own last row lies at most `reach` further. A window bookmark at b copies the keys b - 128 .. b - 1 out of a ring of 256 when the step that passed
// b is read, behind everything queued: a queued row at b + 128 or later would have taken their places. next: the first bookmark not made yet.
inline bool solo_ahead_keeps_window(int pos, int rows, int reach, int next) { return next > pos + rows || pos + rows + reach < next + 128; }
inline bool solo_feeds_last(bool by_count) {
#ifdef PICO_EDGE_V1
  (void)by_count;
  return true;
#else
  return !by_count;
#endif
}

// Ms; G 0: never.
inline bool clock_end_due(double age_ms, double G, double longest_step_ms, double first_step_ms, double margin_ms) {
  return G > 0 && age_ms + 3 * longest_step_ms + first_step_ms + margin_ms >= G;
}

struct Margin {
  double over[8] = {};
  int n = 0;
  void add(double forecast_ms, double measured_ms) { over[n++ % 8] = measured_ms - forecast_ms; }
  double get(double one_step_ms) const {
    if (n < 8) return one_step_ms;
    double m = 0;
    for (double x : over) m = x > m ? x : m;
    return m;
  }
};

// How an entry that stopped has its last token settled (spec_batch_loop): a step queued behind with the entry in it carries the
// entry's KV (Pend); else when its last token is not fed yet and a step will still be launched, that step feeds it (FedByNext); else
// the entry is finished at once, its history ending before its last token (a pause, a turn's end, or a run whose launches are over).
// `pause_like`: the entry ends by a pause or a turn's end.
enum class Settle { Pend, FedByNext, Finish };
inline Settle settle(bool queued_on, bool last_unfed, bool may_launch_more, bool pause_like) {
  if (queued_on) return Settle::Pend;
  if (last_unfed && !pause_like && may_launch_more) return Settle::FedByNext;
  return Settle::Finish;
}

// Before the next prompt of a burst is processed: whether a decode step must run first, because the request longest without a
// token would pass the bound waiting for the prompt (its time) and a run's first step (F). Ages and times in ms.
inline bool step_before_prompt(double oldest_age_ms, double prompt_ms, double first_step_ms, double G) {
  return G > 0 && oldest_age_ms + prompt_ms + first_step_ms > G;
}

// The loop's step before an arrival (burst_step_due): at most
// one decode step for each arrival that waits, then it is
// taken: a rule asked again after every step would hold it
// until the last decoder ends. PICO_BURST_STEP_V1: that rule
// (a test).
struct BurstStep {
  bool stepped = false;  // the waiting arrival's step has run
  bool due(double oldest_age_ms, double prompt_ms, double first_step_ms, double G) const {
#ifndef PICO_BURST_STEP_V1
    if (stepped) return false;
#endif
    return step_before_prompt(oldest_age_ms, prompt_ms, first_step_ms, G);
  }
  void step_ran() { stepped = true; }
  void arrival_taken() { stepped = false; }
};

// A reader's last token when it enters the turns: the one its
// read just sent (`t_sent`); a resume's first token is long
// past. PICO_RESUME_TTOK_V1 (a test): t_first whenever set.
inline double reader_t_tok(bool resume, double t_first, double t_sent) {
#ifndef PICO_RESUME_TTOK_V1
  if (resume) return t_sent;
#else
  (void)resume;
#endif
  return t_first > 0 ? t_first : t_sent;
}

// The token a read sends (t_sent), for both of a resume's reads (in pieces, il_pass; whole, go() in run()) and a first read: a resume's
// silence (its last token before it -> t_sent) goes into gap_max as any token's gap does (serve.cpp note_token), and its last token is
// reader_t_tok's. So its first decode step's gap starts at the token its read sent, by either path. A first read changes no gap.
inline void reader_token(double& t_tok, double& gap_max_ms, bool resume, double t_first, double t_sent) {
  if (resume && t_tok > 0) gap_max_ms = std::max(gap_max_ms, 1e3 * (t_sent - t_tok));
  t_tok = reader_t_tok(resume, t_first, t_sent);
}

// ---- the sessions a step takes ----

// How many entries a run holds: the slots served, the entries
// compiled (ops::kMaxSess), the test's control
// (DSGB10_SESS_MAX). The rest take turns.
inline size_t run_cap(size_t slots, int compiled_entries, int control_limit) {
  size_t cap = std::min<size_t>(slots, compiled_entries > 0 ? (size_t)compiled_entries : 0);
  if (control_limit > 0) cap = std::min<size_t>(cap, (size_t)control_limit);
  return cap;
}

// `first`: the fewest sessions the table speaks for.
struct StepPoint {
  int sessions;
  double rate;
};
struct StepTable {
  int n;
  StepPoint at[4];
  int first() const { return at[0].sessions; }
  double rate(int s) const {
    if (s <= at[0].sessions) return at[0].rate;
    for (int i = 1; i < n; ++i)
      if (s <= at[i].sessions)
        return at[i - 1].rate + (at[i].rate - at[i - 1].rate) * (double)(s - at[i - 1].sessions) / (double)(at[i].sessions - at[i - 1].sessions);
    return at[n - 1].rate;
  }
};
// The table of a step's row limit: up to 64, 80, 96 and more.
inline const StepTable& step_table(int rows_limit) {
  static const StepTable t64 = {4, {{12, 0.419}, {16, 0.4253}, {24, 0.4273}, {32, 0.4112}}};
  static const StepTable t80 = {3, {{16, 0.434}, {24, 0.4709}, {32, 0.4690}, {32, 0.4690}}};
  static const StepTable t96 = {3, {{16, 0.438}, {24, 0.5123}, {32, 0.5102}, {32, 0.5102}}};
  return rows_limit <= 64 ? t64 : rows_limit <= 80 ? t80 : t96;
}

// Runs of at most 16 entries, or whose half the table does not
// cover, are never split. Rank 0 decides
// from the entries it holds and the row limit, and the command carries the answer.
inline int step_groups(int entries, int rows_limit, const StepTable& t, double margin = 0.03) {
  if (entries <= 16 || rows_limit < 64) return 1;
  const int half = (entries + 1) / 2;
  if (half < t.first()) return 1;
  return t.rate(half) > t.rate(entries) * (1.0 + margin) ? 2 : 1;
}
inline int step_groups(int entries, int rows_limit) { return step_groups(entries, rows_limit, step_table(rows_limit)); }

// The group entry k belongs to, made when the run is formed and kept to its end.
inline int group_of(int k, int groups) { return groups > 1 ? k % groups : 0; }

// The end of a run's loop (no step is queued and none launches more: a pause, the turn's last step, or every entry done): what becomes of an
// entry. One that is not live, or whose last rows a queued step still carries (`pend`), is left to that step. One that stopped (`ending`)
// and has not been settled is finished as it stopped. One that was live and resting (the other group's, when a pause or the turn's last step
// was read in a group's step with none of the other's queued) is finished as paused or turn-over, its history ending before its last token:
// the loop settles an entry only in a step it was on in, so without this it would leave with the default end (a stop, nothing fed).
enum class AtEnd { Keep, Ended, Rests };
inline AtEnd settle_at_end(bool live, bool ending, bool pend) {
  if (!live || pend) return AtEnd::Keep;
  return ending ? AtEnd::Ended : AtEnd::Rests;
}
// Where the KV of an entry finished with its last token unfed ends: H the history's end, F the last position whose KV is final.
inline int kv_end_unfed(int H, int F) { return H <= F ? H + 1 : F + 1; }

// The group whose step comes next: the first after `last` (cyclic) with an entry that can run; -1 when none has. has(g): group g holds
// a live entry. With one group it is that group while it holds one.
template <class Has>
int next_group(int last, int groups, Has has) {
  for (int i = 1; i <= groups; ++i) {
    const int g = ((last + i) % groups + groups) % groups;
    if (has(g)) return g;
  }
  return -1;
}

// Whether entry k is in the step of group `cur`: live, and of that group; or a given step (the first of a run: one row each, every entry).
inline bool in_step(int k, int groups, int cur, bool live, bool given) { return live && (given || group_of(k, groups) == cur); }

// An entry of the other group that stopped (its last token still to be fed) joins the step of group `cur` when the rows the step then holds
// still fit the row limit: its rows are those its last step chose, and the group's own were budgeted for the group alone. When they do
// not fit it waits for its own group's step, or is finished with its history ending before its last token when the run launches no more.
inline bool joiner_fits(int rows_in_step, int rows_of_entry, int rows_cap) { return rows_in_step + rows_of_entry <= rows_cap; }

}  // namespace turns
