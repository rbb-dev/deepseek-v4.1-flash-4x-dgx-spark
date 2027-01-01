// Exit 0 when every case passes.
#include <cmath>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

#include "../interleave.h"
#include "../reclaim.h"
#include "../run_start.h"
#include "../split_pace.h"
#include "../turns.h"
#include "../vit_sched.h"

static int g_bad = 0, g_n = 0;
static void check(bool ok, const char* what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what);
}
static void eq(int got, int want, const char* what) {
  ++g_n;
  if (got != want) ++g_bad, std::printf("FAIL: %s: %d, want %d\n", what, got, want);
}
static void near(double got, double want, const char* what) {
  ++g_n;
  if (std::fabs(got - want) > 1e-6 * std::max(1.0, std::fabs(want))) ++g_bad, std::printf("FAIL: %s: %g, want %g\n", what, got, want);
}

// Turns of decoders beside waiting requests, over a pool of
// numbers: the run asks after every step, the forming between
// two runs takes who can go on
struct TurnsBeside {
  struct Reply {
    uint64_t id = 0;
    int need = 0;
    bool parked = false, live = false;
    double t_parked = 0;
    bool refused = false;    // the forming refuses it, whatever the pool holds
    bool in_pieces = false;  // it leaves the turns for the queue's front
    double on_at = -1;
  };
  double step_ms = 40, turn_ms = 6000;
  double form_ms = 1, refuse_ms = 0;  // between two runs, and a refused begin of the queued one
  int free = 0, ext = 0;
  bool reader = false;
  std::deque<Reply> line;
  Reply front;  // id 0: nobody queued
  double front_rests = 0;

  double now = 0;
  int runs_ended = 0, asks = 0, pool_asked = 0;
  std::vector<uint64_t> missed;
  std::vector<Reply> on;
  splitpace::Ender ender;

  const Reply* ready() {
    return reclaim::goes_on(line, ext, reader, [](const Reply& r) { return reclaim::Waiter{true, r.parked, r.live, r.t_parked}; },
                            [&](const Reply& r, bool) { return ++pool_asked, free >= r.need; });
  }
  bool ask() {
    const splitpace::Ender::Answer a = ender.ask(now, [&]() -> uint64_t { return front.id && now >= front_rests && free >= front.need ? front.id : 0; },
                                                 [&]() -> uint64_t {
                                                   ++asks;
                                                   const Reply* const r = ready();
                                                   return r ? r->id : 0;
                                                 });
    for (const uint64_t id : a.missed)
      if (id) missed.push_back(id);
    return a.go != 0;
  }
  void goes(Reply r) { ender.moved(r.id), free -= r.need, r.on_at = now, on.push_back(r); }
  void form() {
    now += form_ms / 1e3;
    if (front.id && now >= front_rests && free >= front.need) {
      if (front.refused) now += refuse_ms / 1e3, front_rests = now + 0.05;
      else goes(front), front = {};
    }
    double oldest = 0;
    for (const Reply& r : line)
      if (r.parked && (oldest == 0 || r.t_parked < oldest)) oldest = r.t_parked;
    for (size_t i = 0; i < line.size();) {
      const Reply r = line[i];
      const bool can = !r.refused && (!r.parked || r.live || (r.t_parked == oldest && reclaim::park_may_resume(ext, true, reader))) && free >= r.need;
      if (!can) {
        ++i;
        continue;
      }
      line.erase(line.begin() + (long)i);
      if (!r.in_pieces) goes(r);
      else ender.moved(r.id), front = r;
    }
  }
  // until `end` s; at(now) between two steps changes the pool
  template <class At>
  void run(double end, At at) {
    while (now < end) {
      form();
      const double from = now;
      while (now < end && 1e3 * (now - from) < turn_ms) {
        now += step_ms / 1e3;
        at(now);
        if (ask()) {
          ++runs_ended;
          break;
        }
      }
    }
  }
  double went(uint64_t id) const {
    for (const Reply& r : on)
      if (r.id == id) return r.on_at;
    return -1;
  }
};

// The timeline of one request read beside decoders stepping every step_ms: the scheduler's choice (whole or pieces, the piece
// sizes, a decode window after each piece) with every unit costing what the fit says. Returns the longest time between two
// decode steps from the request's arrival (the decoders stepped just before it) to the end of its read plus one step.
struct Timeline {
  double silence_ms = 0;
  int units = 0;  // runs of the request: 1 = read whole
  bool whole = false;
  double end_ms = 0;  // the read's end (its first token), from its arrival
};
// share_windows: every piece followed by the share's window, as a long prompt's (the gap rule's comparison for a brief reader)
static Timeline timeline(const il::Settings& st, const il::Cost& c, double step_ms, int rows, bool image, bool decoders = true,
                         bool share_windows = false) {
  Timeline t;
  double now = 0, last_step = 0;
  auto steps_until = [&](double until) {  // decode steps that start before until: the first ends one step after the window opens
    for (double at = now + step_ms; at - step_ms < until - 1e-9; at += step_ms)
      t.silence_ms = std::max(t.silence_ms, at - last_step), last_step = at, now = at;
  };
  const double edge = il::Edge{}.value(step_ms);
  // an image's line here is one step, as the image cases below were written; a text prompt's the edge (the gap rule, il::read_edge_ms)
  t.whole = il::read_whole(st, rows, il::whole_read_ms(c, rows, decoders, image),
                           decoders ? (image ? step_ms : il::read_edge_ms(false, step_ms, edge)) : 0.0);
  const bool brief = !share_windows && il::brief_reader(st, rows, image);
  if (t.whole) {
    now = c.piece_ms(rows), t.units = 1;
  } else {
    for (int pos = 0; pos < rows;) {
      const int R = il::adjust_piece(il::piece_rows(st, c, il::sizing_step_ms(brief, step_ms, edge), decoders), pos, rows, false, st.prefill_rows);
      now += c.piece_ms(R), pos += R, ++t.units;
      if (decoders && pos < rows) {
        const double w = std::max(step_ms, il::reader_window_ms(st, c.piece_ms(R), brief, edge, step_ms));
        steps_until(now + w);  // the window ends with the step that was running when it closed
      }
    }
  }
  t.end_ms = now;
  if (decoders) steps_until(now + step_ms);  // the first step after the read
  return t;
}

// The same for a pixel request of n images (each `patches` patches, `rows` rows of span): the encode is units of its own (vit_sched.h)
// between the decoders' windows, then the rows in pieces. Whole: read_whole counted the encode in the read's time, so the request is one
// run, and the encode is not cut. silence_ms: the longest time between two decode steps; encode_ms: the longest single encode unit.
struct TimelineE {
  double silence_ms = 0, encode_ms = 0, encode_silence_ms = 0;  // encode_silence_ms: the decoders' silence across the longest encode unit
  int units = 0;
  bool whole = false;
};
// `edge_extra_ms`: a run's edge beyond one step: the decoders
// are silent for the unit, this extra and one step. A unit's
// budget is the gap less il::Edge; the old rules: one step.
static TimelineE timeline_enc(const il::Settings& st, const il::Cost& c, const vitsched::EncCost& ec, double step_ms, int n, int patches, int rows_each,
                              bool decoders = true, double edge_extra_ms = 0) {
  TimelineE t;
  std::vector<vitsched::Img> im;
  for (int i = 0; i < n; ++i) im.push_back({i * (rows_each + 2), rows_each, patches, false});
  const int rows = n * (rows_each + 2);
  double now = 0, last_step = 0;
  auto steps_until = [&](double until) {
    for (double at = now + step_ms; at - step_ms < until - 1e-9; at += step_ms)
      t.silence_ms = std::max(t.silence_ms, at - last_step), last_step = at, now = at;
  };
  const double enc_all = vitsched::encode_ms(im, 0, ec);
  il::Edge edge;
  t.whole = il::read_whole(st, rows, decoders ? il::img_read_ms(c, rows, enc_all) : 0.0, decoders ? edge.value(step_ms) : 0.0);
  if (t.whole) {
    now = c.piece_ms(rows) + enc_all, t.units = 1, t.encode_ms = enc_all;
  } else {
    vitsched::Mark mark;
    for (int pos = 0; pos < rows && t.units < 10000;) {
      const double budget = decoders ? st.gap_ms - edge.value(step_ms) : 1e18;
      const int R = il::adjust_piece(il::piece_rows(st, c, step_ms, decoders), pos, rows, false, st.prefill_rows);
      const vitsched::Unit u = vitsched::next_unit(im, pos, R, budget, ec, mark, 1);
      double ms = 0;
      if (u.kind == vitsched::Unit::Rows) {
        ms = c.piece_ms(R), pos += R;
      } else {
        for (int k = 0; k < u.count; ++k) {
          const int i = u.first + k, b0 = u.count == 1 ? u.b0 : 0, b1 = u.count == 1 ? u.b1 : vitsched::kBlocks;
          ms += ec.ms(patches, b1 - b0);
          mark.ran(1, i, b1);
          if (b1 == vitsched::kBlocks) im[(size_t)i].written = true;
        }
        t.encode_ms = std::max(t.encode_ms, ms);
      }
      now += ms, ++t.units;
      if (decoders && pos < rows) {
        steps_until(now + edge_extra_ms + std::max(step_ms, il::window_ms(st, ms)));
        if (u.kind != vitsched::Unit::Rows) {
          edge.observe(ms + edge_extra_ms + step_ms, ms);  // the silence the server reads across this unit
          t.encode_silence_ms = std::max(t.encode_silence_ms, ms + edge_extra_ms + step_ms);
        }
      }
    }
  }
  if (decoders) steps_until(now + step_ms);
  return t;
}

// Two pixel requests at a gap of `gap_ms` beside one decoder: A is the largest image (9,189 patches, 1,024 rows), cut by blocks when the room is
// smaller than its time; B, a single 768 x 768 image, arrives in A's first window. B may start only when no other request's image is between its
// blocks (vitsched::may_start); a B that starts anyway meets Hold, which stops the engine. b_start is when B's first unit runs, a_encoded when A's
// last block ended; silence_ms the longest time between two decode steps.
struct TwoE {
  bool stopped = false;
  double b_start = -1, a_encoded = -1, silence_ms = 0;
};
static TwoE timeline_two(const il::Settings& st, const il::Cost& c, const vitsched::EncCost& ec, double step_ms) {
  TwoE t;
  std::vector<vitsched::Img> A = {{0, 1024, 9189, false}}, B = {{0, 382, 3025, false}};
  vitsched::Mark mark;
  const double budget = st.gap_ms - step_ms;
  double now = 0, last_step = 0;
  auto steps_until = [&](double until) {
    for (double at = now + step_ms; at - step_ms < until - 1e-9; at += step_ms)
      t.silence_ms = std::max(t.silence_ms, at - last_step), last_step = at, now = at;
  };
  int pa = 0, pb = 0;
  bool arrived = false;
  auto unit = [&](std::vector<vitsched::Img>& im, int& pos, int rows, uint64_t req) {  // one unit of a request; false: Hold
    const int R = il::adjust_piece(il::piece_rows(st, c, step_ms, true), pos, rows, false, st.prefill_rows);
    const vitsched::Unit u = vitsched::next_unit(im, pos, R, budget, ec, mark, req);
    if (u.kind == vitsched::Unit::Hold) return false;
    double ms = 0;
    if (u.kind == vitsched::Unit::Rows) {
      ms = c.piece_ms(R), pos += R;
    } else {
      for (int k = 0; k < u.count; ++k) {
        const int i = u.first + k, b0 = u.count == 1 ? u.b0 : 0, b1 = u.count == 1 ? u.b1 : vitsched::kBlocks;
        ms += ec.ms(im[(size_t)i].patches, b1 - b0);
        mark.ran(req, i, b1);
        if (b1 == vitsched::kBlocks) im[(size_t)i].written = true;
      }
    }
    now += ms;
    steps_until(now + std::max(step_ms, il::window_ms(st, ms)));
    if (req == 1 && t.a_encoded < 0 && A[0].written) t.a_encoded = now;
    return true;
  };
  while ((pa < 1024 || pb < 382) && !t.stopped) {
    if (pa < 1024) unit(A, pa, 1024, 1), arrived = true;
    if (arrived && pb < 382) {
      if (!vitsched::may_start(mark, true, 2)) continue;  // waits
      if (t.b_start < 0) t.b_start = now;
      if (!unit(B, pb, 382, 2)) t.stopped = true;
    }
  }
  steps_until(now + step_ms);
  return t;
}

// The run that follows has no window; run()'s pass queues the
// crossing's resume in pfq_ and takes the other live, alone;
// each step asks pause_for_others with no window. Returns the
// steps of that run, the scheduler's next two actions, and the
// steps of a later run that queued nothing (no thrash).
// `front_waits`: an older long prompt at the front waits for
// the pool. `resume_waits`: the resume itself cannot begin.
// `arrival`: a submit that can be admitted waits from the
// first step.
struct CrossSeq {
  int run_steps = 0, run2_steps = 0;
  il::Next next1 = il::Next::Idle, next2 = il::Next::Idle;
};
static CrossSeq cross_seq(bool arrival, bool resume_waits, bool front_waits = false, int horizon = 7300, double step_ms = 25.77) {
  CrossSeq r;
  bool begun = false, arr = arrival;
  const bool reading = false, pf_waits = front_waits || resume_waits;  // pf_waits_ is the front's
  const bool pf_busy = splitpace::pfq_busy(true, reading, pf_waits);
  auto run = [&](bool queued_here) {  // one step, then its callback asks
    int k = 1;
    for (; k <= horizon; ++k) {
      splitpace::PauseIn o;
      o.batch = false, o.pf = !begun, o.pf_busy = pf_busy, o.queued_here = queued_here;
      o.burst_over = splitpace::window_over(0, k * step_ms, o.pf, o.pf_busy);
      o.submit = arr, o.admissible = arr;
      if (splitpace::pause_for_others(o)) break;
    }
    return k > horizon ? horizon : k;
  };
  r.run_steps = run(true);
  auto pass = [&] {  // il_pass: the other is back in rot_; the first queued prompt that can begin is the front (il::first_that_begins)
    std::vector<bool> fits;
    if (front_waits) fits.push_back(false);
    fits.push_back(!resume_waits);
    il::State s;
    s.decoders = true, s.owed_ms = 0, s.reader = begun, s.queued = !begun, s.reader_fits = il::first_that_begins(fits) >= 0, s.arrivals = arr;
    const il::Next nx = il::next(s);
    if (nx == il::Next::Admit) arr = false;
    if (nx == il::Next::BeginReader) begun = true;
    return nx;
  };
  r.next1 = pass();
  r.next2 = pass();
  r.run2_steps = begun ? 0 : run(false);  // a later run with no window whose pass queued nothing
  return r;
}

// ---- a short prompt in parts (-DPICO_SHORT_WHOLE fails) ----
// The device.
struct ShortDevice {
  double step = 60, around = 20, replay = 70, start = 15, inside = 1.1;
  double wobble = 0;  // steps longer and shorter in turn
  double layer(int rows) const {  // a line between these
    static const double at[][2] = {{100, 4.7}, {300, 5.6}, {500, 6.6}, {800, 8.3}, {1200, 9.8}, {2600, 15.9}, {4200, 21.0}, {6000, 25.4}, {8192, 29.0}, {16384, 53.0}};
    for (int i = 1; i < 10; ++i)
      if (rows <= at[i][0]) return at[i - 1][1] + (at[i][1] - at[i - 1][1]) * (rows - at[i - 1][0]) / (at[i][0] - at[i - 1][0]);
    return 53.0 * rows / 16384;
  }
  double span(int rows, int from, int to) const {
    return (from == 0 ? start : 0) + (layer(rows) - start / 20) * std::max(0, std::min(to, 20) - from) + replay / 20 * std::max(0, to - std::max(from, 20));
  }
};
struct Told {
  double longest = 0, delay = 0;  // of the replies; of the prompt
  int parts = 0, stood = 0;
  bool ends = false;
};
// The prompt's pass, as serve.cpp plans it.
// image: a piece of a prompt with images, `last` its end.
Told read_short(il::SliceCost& c, const ShortDevice& d, int rows, double gap = 600, double plan_step = 0, int arrival = 0, bool image = false, bool last = true) {
  Told t;
  const double step = plan_step > 0 ? plan_step : d.step, edge = 1.4 * step;
  il::Part p{rows, 0, 20, last ? 20 : 0};
  const double part = image ? il::piece_part_ms(c, p, step, gap) : il::part_ms(c.read_ms(rows), step, gap);
  double work = 0, lost = 0;
  for (int at = 0, turns = 0;; ++turns) {
    if (turns > 60) return t;
    const int cut = il::next_cut(c, p, at, last, il::part_room(part, gap - edge), false), to = cut ? cut : p.total();
    if (cut && (cut <= at || cut > p.total() - (last ? il::kReplayEnd : 1))) return t.stood = cut, t;
    const double ms = d.span(rows, at, to);
    if (!image) il::observe_slice(c, p, at, to, ms);
    work += ms, ++t.parts, t.longest = std::max(t.longest, ms + d.step + d.around);
    if (!cut) break;
    at = to, lost += d.step + d.around;
    const il::Slices s = il::run_slices(c, p, at, il::part_room(part, gap - edge) / (1 + il::kPartOver));
    if (s.end <= at) continue;  // a run of one step
    const int rate = std::min(s.rate, il::weave_rate(c, rows, 10, step, gap));
    il::Woven w{rate, s.end - at, step};
    w.step(d.step);
    const int steps = arrival ? std::min(arrival, il::weave_steps(rate, s.end - at)) : il::weave_steps(rate, s.end - at);
    int was = at;
    for (int k = 1; k <= steps; ++k) {
      const int now = std::min(at + il::weave_layers(rate, k), s.end);
      const double in = d.span(rows, was, now) * d.inside;
      work += in, lost += d.step, ++t.parts, w.step(in + d.step * (1 + (k % 2 ? d.wobble : -d.wobble))), t.longest = std::max(t.longest, in + d.step), was = now;
    }
    if (!image && s.end <= p.end()) il::observe_woven(c, rows, w);
    at = was;
  }
  t.delay = lost + work - d.span(rows, 0, p.total()), t.ends = true;
  return t;
}

void short_prompts() {
  const int sizes[] = {60, 150, 300, 800, 1200, 1800, 2600, 3500, 4200, 5500};
  char what[220];
  {  // a layer's cost
    const ShortDevice d;
    const il::SliceCost c;
    for (const int rows : sizes) {
      std::snprintf(what, sizeof what, "red: %d rows: a layer %.1f ms before the first sample, %.1f measured", rows, c.layer(rows), d.layer(rows));
      check(std::fabs(c.layer(rows) - d.layer(rows)) <= 0.2 * d.layer(rows), what);
    }
    bool rising = true;
    for (int rows = 1; rows < 40000; rows += 7) rising = rising && c.layer(rows + 7) >= c.layer(rows);
    check(rising && c.layer(1) >= 4.0, "red: it never falls with the rows, and a pass of one row pays for its weights");
    near(c.layers_ms(8192, 1), 26.5, "from 8,192 rows on by the rows alone");
  }
  for (const double step : {52.0, 55.0, 60.0, 75.0, 82.0, 87.0, 92.0, 97.0, 104.0}) {
    ShortDevice d;
    d.step = step;
    int over = 0, late = 0, steps = 0;
    for (const int rows : sizes) {
      il::SliceCost c;
      Told first = read_short(c, d, rows), t = first;
      for (int i = 0; i < 30; ++i) t = read_short(c, d, rows);
      std::snprintf(what, sizeof what, "red: %d rows beside steps of %.0f ms: silence %.0f ms (the first %.0f), whole %.0f; first token %.0f ms later, %d parts", rows, step, t.longest, first.longest, d.span(rows, 0, 40) + step + d.around,
                    t.delay, t.parts);
      check(first.ends && t.ends && std::max(first.longest, t.longest) <= 300.0 && std::max(first.delay, t.delay) <= (rows <= 4200 ? 300.0 : 370.0), what);
      over += std::max(first.longest, t.longest) > 250.0, late += t.delay > 2.5 * step + 15, steps += t.parts - 1;
      if (step >= 55 && step < 90 && rows <= 1800) check(t.parts <= 2, (std::string("red: one step inside is enough: ") + (what + 5)).c_str());
      std::printf("     %s\n", what + 5);
    }
    std::snprintf(what, sizeof what, "red: steps of %.0f ms: %d of 10 sizes silent for more than 250 ms, %d first tokens too late, %d steps inside the ten reads", step, over, late, steps);
    check((step >= 70 || over <= 1) && late <= 1 && steps <= 19, what);
  }
  {  // pieces with images (red with -DPICO_IMAGE_WHOLE)
    const struct { int rows; bool last; } pieces[] = {{1578, true}, {3022, true}, {3072, false}, {1622, true}};
    for (const auto& x : pieces)
      for (const double step : {52.0, 60.0, 75.0, 87.0, 97.0}) {
        ShortDevice d;
        d.step = step;
        il::SliceCost c;
        const Told t = read_short(c, d, x.rows, 600, 0, 0, true, x.last);
        const double one = d.span(x.rows, 0, x.last ? 40 : 20) + step + d.around;
        std::snprintf(what, sizeof what, "red: %d rows of a prompt with images%s, steps of %.0f ms: silence %.0f ms, in one piece %.0f; %.0f ms later, %d parts", x.rows, x.last ? "" : ", more behind them", step, t.longest, one, t.delay, t.parts);
        check(t.ends && t.longest <= 300.0 && t.longest <= 0.72 * one && t.delay <= 300.0, what);
        std::printf("     %s\n", what + 5);
      }
    const il::SliceCost c;
    const int cut = il::next_cut(c, il::Part{3072, 0, 20, 0}, 0, false, 160.0, false);
    check(cut >= 6 && cut <= 10, ("red: the first part of a piece with more behind it has a small pass's start: before layer " + std::to_string(cut)).c_str());
    int n = 0, bad = 0;
    for (int rows = 1; rows <= 9000; rows += 83)
      for (const double step : {26.0, 60.0, 110.0, 190.0})
        for (const double plan : {0.9, 1.0, 1.1})
          for (const bool last : {true, false})
            for (const double gap : {600.0, 300.0}) {
              ShortDevice d;
              d.step = step;
              il::SliceCost k;
              const Told t = read_short(k, d, rows, gap, plan * step, 0, true, last);
              ++n, bad += !t.ends || t.longest > std::max(gap, d.layer(rows) * d.inside + step + d.around + d.start);
            }
    check(bad == 0, (std::to_string(n) + " such pieces of 1 to 9,000 rows end within the gap").c_str());
  }
  {  // every size, step, plan error and arrival
    int n = 0, stuck = 0, over = 0;
    double worst = 0;
    il::SliceCost c;
    for (int rows = 1; rows <= 32768; rows += rows < 9000 ? 97 : 1021)
      for (const double step : {26.0, 60.0, 110.0, 190.0})
        for (const double plan : {0.9, 1.0, 1.1})
          for (const int arrival : {0, 1, 2})
            for (const double gap : {600.0, 300.0}) {
              ShortDevice d;
              d.step = step;
              const Told t = read_short(c, d, rows, gap, plan * step, arrival);
              const double one = d.layer(rows) * d.inside + step + d.around + d.start;  // the least
              ++n, stuck += !t.ends, over += t.longest > std::max(gap, one), worst = gap == 600.0 ? std::max(worst, t.longest) : worst;
            }
    std::snprintf(what, sizeof what, "%d reads of 1 to 32,768 rows: %d did not end, %d over the gap, the longest of 600 ms %.0f", n, stuck, over, worst);
    check(stuck == 0 && over == 0, what);
  }
  {  // the parts
    eq(il::read_parts(183, 60), 2, "red: 300 rows beside steps of 60 ms");
    eq(il::read_parts(183, 97, 600), 2, "red: but two where that silence would pass half the limit");
    eq(il::read_parts(183, 97), 1, "steps longer than half the read: at once");
    eq(il::read_parts(495, 60), 3, "red: 4,200 rows");
    eq(il::read_parts(495, 0), 1, "nobody decodes: at once");
    eq(il::read_parts(560, 97), 2, "red: two where the third saves less than its step");
    eq(il::read_parts(560, 97, 600), 4, "red: but more where a silence would pass half the limit, until that is felt less than the steps");
    eq(il::read_parts(495, 60, 600), il::read_parts(495, 60), "not where it is under it");
    eq(il::read_parts(560, 250, 600), il::read_parts(560, 250) + 1, "red: one, too, where that does not bring it there: long steps");
    eq(il::read_parts(500, 97, 400), 4, "red: a limit no part can halve");
    eq(il::read_parts(183, 190, 600), 2, "red: a short read beside long steps too");
    eq(il::read_parts(20, 230, 600), 1, "a few ms of a read stay whole");
    bool least = true;
    for (double read = 50; read < 3000; read += 13)
      for (double step = 20; step < 260; step += 7) {
        for (const double gap : {0.0, 600.0, 300.0}) {
          const int k = il::read_parts(read, step, gap);
          for (int j = 1; j <= 40; ++j) least = least && il::felt_ms(read, step, k, gap) <= il::felt_ms(read, step, j, gap) + 1e-9;
        }
      }
#ifndef PICO_SHORT_WHOLE
    check(least, "no other number of parts is felt less");
#endif
  }
  {  // the replay in parts
    const il::SliceCost c;
    const il::Part p{300, 0, 20, 20}, two{890, 20, 40, 20}, first{16384, 0, 40, 20};
    eq(p.total(), 40, "the prompt's last pass: the encoder's layers and the replay's");
    const int cut = il::next_cut(c, p, 18, true, 40.0, false);
    check(cut > 20 && cut <= 37, "red: a slice goes on into the replay and ends there");
    eq(il::next_cut(c, p, 30, true, 23.0, false), 35, "red: the replay's layers by their own cost");
    eq(il::next_cut(c, p, 36, true, 1.0, false), 37, "red: the last cut there is");
    eq(il::next_cut(c, p, 37, true, 1.0, false), 0, "red: the last three layers are never parted: they fill the draft windows' rows");
    eq(il::next_cut(c, two, 57, true, 1.0, false), 0, "nor in a chunk of two parts");
    eq(il::next_cut(c, first, 18, true, 5000.0, false), 20, "a chunk's first part still ends at its own end");
    for (int from = 1; from < 40; ++from)
      for (const double part : {20.0, 45.0, 70.0, 130.0}) {
        const il::Slices s = il::run_slices(c, p, from, part);
        if (s.end < from || s.end > std::max(from, 37) || s.rate < 1) check(false, "a run's slices stay inside the pass and leave its end");
        if (s.end > from && il::span_ms(c, p, s.end, 40) > (1 + il::kPartOver) * part && s.end < 37) check(false, "what a run leaves is one part");
      }
    for (const int rows : sizes)  // against every other end
      for (const double step : {60.0, 87.0}) {
        const il::Part q{rows, 0, 20, 20};
        const double part = il::part_ms(c.read_ms(rows), step);
        const int at = il::next_cut(c, q, 0, true, il::part_room(part, 500), false);
        const il::Slices s = il::run_slices(c, q, at, part);
        if (!at || s.end == at) continue;
        const int steps = il::weave_steps(s.rate, s.end - at);
        const auto longest = [&](int end) {
          const int most = (end - at + steps - 1) / steps;
          return std::max(il::kWovenFirst * il::span_ms(c, q, at, std::min(end, at + most)), il::span_ms(c, q, end, 40));
        };
        double least = 1e9;
        for (int end = at + 1; end <= 37; ++end)
          if (end == 37 || il::span_ms(c, q, end, 40) <= il::part_room(part, 1e9)) least = std::min(least, longest(end));
        std::snprintf(what, sizeof what, "red: %d rows, steps of %.0f ms: the run ends at layer %d, its longest part or the rest %.0f ms, the least there is %.0f", rows, step, s.end, longest(s.end), least);
        check(longest(s.end) <= least + 0.01, what);
      }
    check(il::run_slices(c, p, 20, 80.0).end == 20, "what is left is one part: the run carries none");
  }
  {  // prompts that wait together, against one by one
    const il::Cost cost;
    const il::GroupCost gc;
    const il::SliceCost c;
    for (const auto& [n, rows] : {std::pair{2, 300}, {4, 300}, {2, 1200}, {8, 150}}) {
      il::Group g;
      double apart = -60;
      for (int i = 0; i < n; ++i) {
        il::GroupCand x;
        x.rows = rows, g.add(x), apart += c.read_ms(rows) + 60 * il::read_parts(c.read_ms(rows), 60);
      }
      const double one = gc.ms(cost, g.prompts, g.rows, g.last_rows);
      std::snprintf(what, sizeof what, "red: %d prompts of %d rows: the last one's first token after %.0f ms by one pass, %.0f one after another", n, rows, one, apart);
      check(apart > 1.5 * one, what);
      std::printf("     %s\n", what + 5);
    }
  }
  {  // the plan as the step's time moves
    const ShortDevice d;
    for (const int rows : sizes) {
      const il::SliceCost c;
      const double read = c.read_ms(rows);
      int changes = 0, was = il::read_parts(read, 52, 600);
      double jump = 0;
      bool down = true;
      for (double step = 52.5; step <= 97; step += 0.5) {
        const int k = il::read_parts(read, step, 600);
        if (k != was) ++changes, down = down && k == was - 1, jump = std::max(jump, std::fabs(il::felt_ms(read, step, k, 600) - il::felt_ms(read, step, was, 600)));
        was = k;
      }
      std::snprintf(what, sizeof what, "%d rows, steps of 52 to 97 ms: %d change(s) of the parts, one fewer each, felt %.1f ms apart there", rows, changes, jump);
      check(changes <= 1 && down && jump <= 2.0, what);
      std::printf("     %s\n", what);
      // with uneven steps
      for (const double step : {55.0, 64.0, 75.0, 90.0}) {
        il::SliceCost a, b;
        ShortDevice even, uneven;
        even.step = uneven.step = step, uneven.wobble = 0.15;
        const Told x = read_short(a, even, rows, 600, step), y = read_short(b, uneven, rows, 600, step);
        if (x.parts != y.parts) std::snprintf(what, sizeof what, "%d rows, steps of %.0f ms and 15 %% more or less: %d parts, %d with even ones", rows, step, y.parts, x.parts), check(false, what);
      }
    }
  }
  {  // tighter limits
    int longer = 0, fewer = 0, plans = 0, most = 0;
    std::string first;
    for (const int rows : {60, 300, 800, 1200, 1800, 2600, 3500, 4200, 5500, 9000, 16000})
      for (double step = 26; step <= 250; step += 3) {
        const double read = il::SliceCost{}.read_ms(rows);
        for (double gap = 595; gap >= 200; gap -= 5) {
          const int k = il::read_parts(read, step, gap), was = il::read_parts(read, step, gap + 5);
          ++plans, fewer += k < was, longer += read / k + step > read / was + step + 1e-9;
          if (k < was && first.empty()) std::snprintf(what, sizeof what, " (%d rows, steps of %.0f ms: %d parts at %.0f ms, %d at %.0f)", rows, step, was, gap + 5, k, gap), first = what;
          }
        const int k = il::read_parts(read, step, 600), was = il::read_parts(read, step);
        if (rows <= 5500) most = std::max(most, k - was);
      }
    std::snprintf(what, sizeof what, "red: limits of 600 to 200 ms, %d plans: a tighter one gives fewer parts in %d, a longer silence in %d%s", plans, fewer, longer, first.c_str());
    check(fewer == 0 && longer == 0, what);
    std::snprintf(what, sizeof what, "the limit of 600 ms adds %d parts at most to a read of up to 5,500 rows", most);
    check(most <= 2, what);
  }
  {  // a run from kept rows between two parts
    eq(il::window_steps(60, 64, 60, true), 1, "red: every reply has its drafts in the first step: one is enough");
    eq(il::window_steps(60, 33, 60, false), 2, "without them two, as ever");
    eq(il::window_steps(200, 64, 60, true), 4, "a longer window: the steps that fit behind the dearer first one");
    eq(il::window_steps(0, 64, 60, true), 0, "no window");
  }
  {  // a long prompt beside short ones without end
    for (const double step : {60.0, 87.0})
      for (const int rows : {300, 1200, 4200})
        for (const bool cut : {false, true}) {  // cut: an arrival in every run
          const il::SliceCost c;
          const double shorts = c.read_ms(rows), long_layer = c.layer(16000), all = 60 * long_layer;  // a prompt of three passes
          const int parts = il::read_parts(shorts, step, 600);
          double own = 0, due = 0, others = 0, now = 0, wait = 0, since = 0;
          int n = 0;
          while (own < all && n < 4000) {
            const int who = il::next_read({{rows, 0, false}, {48000, due, false}}, 0);
            const auto runs = [&](double ms) { own += ms, now += ms, due = il::due_after(due, true, ms); };
            if (who == 0) {  // a short one
              wait = std::max(wait, now - since), ++n;
              others += shorts, now += shorts + (parts - 1) * step, due = il::due_after(due, false, shorts), since = now;
            } else {
              runs(2 * long_layer);  // a slice between two runs
            }
            now += step;  // the run behind it
            const int layers = cut ? 0 : il::due_layers(c, 16000, due);
            if (layers) runs(layers * long_layer), now += step * std::ceil(layers / 4.0);
          }
          std::snprintf(what, sizeof what, "red: %d rows without end, steps of %.0f ms%s: a long prompt's %.0f ms of layers are read in %.0f ms, behind %.0f ms of the others'; those wait %.0f ms at most", rows, step,
                        cut ? ", every run cut short" : "", all, now, others, wait);
          check(own >= all && others <= 2 * all + 2 * shorts && now <= 7.0 * all, what);
          check(wait <= il::kDue * shorts + 4 * long_layer + 4 * step, (std::string("red: the short ones' wait is bounded: ") + (what + 5)).c_str());
          std::printf("     %s\n", what + 5);
        }
    eq(il::next_read({{300, 0, false}, {48000, 0, false}}, 0), 0, "the fewest rows left goes first");
    eq(il::next_read({{300, 0, false}, {48000, 90, false}}, 0), 1, "red: unless another has something due");
    eq(il::next_read({{300, 0, true}, {48000, 90, false}}, 0), 0, "a pass in parts is not left for it");
    eq(il::next_read({{300, 0, false}, {48000, 90, false}, {9000, 120, true}}, 0), 2, "red: the most due first");
    eq(il::next_read({{1, 0, false}, {1, 0, false, true}, {1, 0, false, true}}, 0), 1, "of three with one row each, a kept end goes before the one that is read");
    eq(il::next_read({{300, 0, true}, {48000, 90, false}, {1, 0, false, true}}, 0), 2, "and before a pass in parts and what is due");
    eq(il::due_layers(il::SliceCost{}, 16000, 0), 0, "nothing due: no layer");
    eq(il::due_layers(il::SliceCost{}, 16000, 1), 1, "red: something: one at least");
  }
  {  // the log's record of a read (-DPICO_BESIDE_EARLY fails)
    std::vector<il::BesideRead> said;
    std::vector<double> last;  // the replies' last tokens
    il::BesideLog log;
    const auto token = [&](size_t k, double now) { log.token(last[k], now), last[k] = now; };
    const auto close = [&] {
      log.close([&](double to) { return std::any_of(last.begin(), last.end(), [&](double t) { return t > 0 && t < to; }); }, [&](const il::BesideRead& b) { said.push_back(b); });
    };
    const auto begin = [&](uint64_t req, double from) { log.v.push_back({req, from, 1200}), said.clear(); };
    last = {9.95, 9.80};
    log.v.push_back({7, 10.0, 1200});
    token(1, 9.95);
    check(log.v[0].longest_ms == 0, "a silence over before the read is none of it");
    token(0, 10.20), token(0, 10.20), token(1, 10.20), token(0, 10.26), token(1, 10.26);
    check(std::fabs(log.v[0].longest_ms - 250.0) < 1e-6, "red: the one it began in counts from the reply's last token");
    // a read that ends with its first token
    log.of(7)->to = 10.45, last.push_back(0), close();
    check(said.empty() && !log.of(7), "red: the request ended with its first token: its line waits for the replies' next step");
    token(0, 10.58), close();
    check(said.empty(), "red: for every reply's: one that waits for a seat still holds it open");
    token(0, 10.64), token(1, 10.96), close();
    check(said.size() == 1 && std::fabs(said[0].longest_ms - 700.0) < 1e-6 && log.v.empty(), "red: the longest one ended last, behind another's second token");
    // the same request read again
    begin(7, 11.0), log.of(7)->parts = 3, log.of(7)->to = 11.2, last = {11.0};
    log.v.push_back({7, 11.21, 40}), log.of(7)->parts = 1;
    check(log.v[0].parts == 3 && log.of(7) == &log.v[1], "red: a second read of the same request has its own record");
    token(0, 11.3), close();
    check(said.size() == 1 && said[0].parts == 3 && log.v.size() == 1, "red: and the first one's line is its own");
    // nobody decodes any more
    log.of(7)->to = 11.5, last = {11.5}, close();
    check(said.size() == 2 && log.v.empty(), "with no reply left the line comes at once");
  }
  {  // learned
    const ShortDevice d;
    il::SliceCost c;
    for (int i = 0; i < 60; ++i) il::observe_slice(c, {2600, 0, 20, 20}, 6, 12, 6 * 30.0);
    check(std::fabs(c.layer(2600) - 30.0) < 0.5 && c.layer_ms == il::SliceCost{}.layer_ms, "red: a short pass's layer is learned, a long one's left alone");
    for (int i = 0; i < 60; ++i) il::observe_slice(c, {2600, 0, 20, 20}, 25, 40, 15 * 5.0);
    check(std::fabs(c.end_ms - 100.0) < 1.0, "red: the replay from the layers a slice had of it");
    il::SliceCost s;
    il::observe_slice(s, {2600, 0, 20, 20}, 0, 40, 60000.0);
    check(s.end_ms == il::SliceCost{}.end_ms && s.few == 1.0, "a read at once tells nothing of its parts");
    for (int i = 0; i < 3; ++i) il::observe_slice(s, {2600, 0, 20, 20}, 6, 12, 60000.0);
    check(s.few <= 2.0, "stalls do not turn it");
    il::SliceCost m;
    for (int i = 0; i < 300; ++i) il::observe_slice(m, {8000, 0, 20, 20}, 6, 12, 6 * 40.0);
    check(m.layer(300) < 1.5 * il::SliceCost{}.layer(300), "red: a pass of 8,000 rows does not make one of 300 dear");
  }
  {  // the decoders between two reads of one silence
    check(!il::steps_before_part(true, 10.0, 60.0), "red: a prompt that has just begun goes on at once");
    check(il::steps_before_part(true, 60.0, 60.0), "one whose begin took a part's time waits for a step");
    check(!il::steps_before_part(false, 200.0, 60.0), "right after a run it never does");
  }
  eq(il::rows_left(2600, 0, 2600, 2600, 0, 30), 1, "a pass in its replay: still one to read");
}

// A scored prompt beside replies.
void scored_prompts() {
  std::printf("a scored prompt beside replies\n");
  il::Settings st;
  st.share = 33, st.burst_max_ms = 1500, st.burst_gap = 1;
  const auto took = [](int rows) { return 40 * (4.2 + 0.0042425 * rows) + 0.07323 * rows + 14; };  // the device's ms
  check(std::abs(took(4000) - il::scored_cost().piece_ms(4000)) < 1.0, "red: 4,000 tokens in one pass: the plan knows its time");
  struct Read {
    double longest = 0, all = 0;
    int pieces = 0;
    bool aligned = true;
  };
  // spent: ms read before it in the same silence
  const auto read = [&](il::Cost c, int n, double edge, double spent) {
    Read r;
    bool ran = spent > 0;
    for (int pos = 0; pos < n && r.pieces < 200;) {
      const il::Unit u = il::burst_unit(st, c, pos, n, false, edge, spent, ran);
      if (u.rows == 0) {  // the replies' steps
        r.longest = std::max(r.longest, spent + edge), spent = 0, ran = false;
        continue;
      }
      const double ms = took(u.rows);
      il::observe_piece(c, u.rows, 0, ms, false);
      pos += u.rows, spent += ms, r.all += ms, ran = true, ++r.pieces;
      r.aligned = r.aligned && (pos == n || pos % il::kFine == 0);
    }
    r.longest = std::max(r.longest, spent + edge);
    return r;
  };
  for (const int n : {129, 1300, 4000, 8192})
    for (const double edge : {98.0, 130.0, 180.0, 250.0})
      for (const double spent : {0.0, 100.0}) {
        const Read r = read(il::scored_cost(), n, edge, spent);
        const std::string what = std::to_string(n) + " tokens, the replies' step " + std::to_string((int)edge) + " ms, " + std::to_string((int)spent) + " ms read before it: " +
                                 std::to_string(r.pieces) + " pieces, the longest silence " + std::to_string((int)r.longest) + " ms";
        check(r.longest <= st.gap_ms + 0.5 && r.pieces < 200 && r.aligned, ("red: " + what).c_str());
      }
  {
    const Read r = read(il::scored_cost(), 4000, 98.0, 0.0);
    eq(r.pieces, 4, "red: 4,000 tokens beside four replies: 1,024 at a time");
    check(read(il::Cost{}, 4000, 98.0, 0.0).longest > 1200, "at another prompt's price: one piece, over a second");
  }
  il::Cost text;
  eq(il::fit_rows(st, text, 480.0, false), 0, "another prompt's piece is never under 1,024 rows");
  eq(il::fit_rows(st, il::scored_cost(), 250.0, false), 512, "red: a scored one's is a half where 1,024 do not fit");
  check(!il::read_whole(st, 4000, il::whole_read_ms(il::scored_cost(), 4000, true, false), 98.0) && il::read_whole(st, 4000, il::whole_read_ms(text, 4000, true, false), 98.0),
        "red: 4,000 scored tokens are not read whole beside replies, 4,000 others are by this rule");
}

int main() {
  il::Settings st;
  il::Cost c;
  // piece sizes (the default cost fit, and the decoders' step for one and for three sessions)
  eq(il::piece_rows(st, c, 25.77, false), 8192, "nobody decodes: prefill_rows");
  eq(il::piece_rows(st, c, 25.77, true), 5120, "one decoder, gap 600: (600-25.77-76)/0.092 = 5415 -> 5120");
  eq(il::piece_rows(st, c, 57.6, true), 4096, "three decoders, gap 600: 5069 -> 4096");
  st.gap_ms = 300;
  eq(il::piece_rows(st, c, 25.77, true), 2048, "gap 300: 2154 -> 2048");
  st.gap_ms = 150;
  eq(il::piece_rows(st, c, 25.77, true), 1024, "gap 150: 1,024 rows do not fit (170 ms + 25.77): the default reads 1,024 (the floor)");
  st.gap_ms = 5000;
  eq(il::piece_rows(st, c, 25.77, true), 8192, "a long gap: capped by prefill_rows");
  st.gap_ms = 600;
  c.k = 1.25;
  eq(il::piece_rows(st, c, 25.77, true), 4096, "pieces 25 % slower than the fit: (600-25.77-95)/0.115 = 4167 -> 4096");
  c.k = 1.0;
  st.rows = 3000;
  eq(il::piece_rows(st, c, 25.77, true), 2048, "a fixed size: to a multiple of 1024");
  st.rows = 100000;
  eq(il::piece_rows(st, c, 25.77, true), 8192, "a fixed size: at most prefill_rows");
  st.rows = 0;
  st.prefill_rows = 4096;
  eq(il::piece_rows(st, c, 25.77, true), 4096, "exact mode's 4096 buffers cap it");
  eq(il::piece_rows(st, c, 25.77, false), 4096, "and nobody decoding takes them whole");
  st.prefill_rows = 8192;
  {  // every piece beside decoders is sized with the run's edge, a long prompt's too: the decoders are silent for the piece and the edge
     // (their last step before it and the one-row step after it), so a piece sized with one step breaks the gap whenever the edge is longer
    const double step = 100, edge = 250;
    const int long_piece = il::piece_rows(st, c, il::sizing_step_ms(false, step, edge), true);
    const int brief_piece = il::piece_rows(st, c, il::sizing_step_ms(true, step, edge), true);
    check(c.piece_ms(long_piece) + edge <= st.gap_ms, "red: a long prompt's piece and the run's edge fit the gap (step 100 ms, edge 250 ms)");
    check(c.piece_ms(brief_piece) + edge <= st.gap_ms, "a brief reader's piece and the run's edge fit the gap");
    check(long_piece == brief_piece, "red: a long prompt's piece is sized as a brief reader's");
  }
  st.prefill_rows = 8192;
  // decode windows: share of the time, capped
  near(il::window_ms(st, 547.0), 547.0 * 10 / 90, "share 10, the default, a 5120 piece (547 ms)");
  st.share = 40;
  near(il::window_ms(st, 547.0), 547.0 * 40 / 60, "share 40");
  st.share = 90;
  near(il::window_ms(st, 547.0), 1000.0, "share 90: 4923 ms capped at 1000");
  st.share = 50;
  near(il::window_ms(st, 453.0), 453.0, "share 50: as long as the piece");
  st.share = 0;
  near(il::window_ms(st, 100.0), 100.0 / 99, "share 0 clamps to 1 %");
  st.share = 40;
  // whole or long, by rows to compute (what is left after the restart point), not by the prompt's length
  check(il::read_whole(st, 10000), "650K prompt with 640K cached: 10K rows -> whole");
  check(il::read_whole(st, 32768), "32,768 rows -> whole");
  check(!il::read_whole(st, 32769), "32,769 rows -> long");
  st.on = false;
  check(il::read_whole(st, 1000000), "interleave off: everything whole");
  check(!il::second_reader(st, 50000), "interleave off: no second reader");
  st.on = true;
  check(il::second_reader(st, 50000), "50K rows: may read beside a long prompt");
  check(il::second_reader(st, 131072), "131,072 rows: at the push size");
  check(!il::second_reader(st, 131073), "131,073 rows: waits");
  check(!il::second_reader(st, 20000), "20K rows: read whole, not a reader");
  // pieces: alignment of a first piece from an unaligned restart, and the CED tail
  eq(il::adjust_piece(5120, 5000, 200000, true, 8192), 4216, "restart at 5000: the first piece ends at 9216");
  eq(il::adjust_piece(5120, 9216, 200000, true, 8192), 5120, "aligned: unchanged");
  eq(il::adjust_piece(4096, 0, 4150, true, 8192), 4150, "CED: 54 rows would be left: they join this piece");
  eq(il::adjust_piece(8192, 0, 8250, true, 8192), 8122, "CED: 58 left and the buffers full: this piece leaves 128");
  eq(il::adjust_piece(4096, 0, 4150, false, 8192), 4096, "not CED: no tail rule");
  eq(il::adjust_piece(8192, 196608, 200000, true, 8192), 3392, "the last piece: what is left");
  // the scheduler's next action
  il::State s;
  check(il::next(s) == il::Next::Idle, "nothing: idle");
  s.arrivals = true;
  check(il::next(s) == il::Next::Admit, "a request, nobody decoding: admit");
  s.decoders = true, s.owed_ms = 200;
  check(il::next(s) == il::Next::Decode, "a request while decoders are owed time: decode first");
  s.owed_ms = 0;
  check(il::next(s) == il::Next::Admit, "owed nothing: admit");
  s = {};
  s.queued = true, s.reader_fits = true, s.decoders = true, s.owed_ms = 300;
  check(il::next(s) == il::Next::BeginReader, "a queued long prompt starts even while others decode (setup only)");
  s.reader_fits = false;
  check(il::next(s) == il::Next::Decode, "it cannot fit yet: decode");
  s = {};
  s.reader = true;
  check(il::next(s) == il::Next::Piece, "a reader, nobody decoding: pieces back to back");
  s.decoders = true, s.owed_ms = 50;
  check(il::next(s) == il::Next::Decode, "a reader and decoders owed time: decode");
  s.owed_ms = 0;
  check(il::next(s) == il::Next::Piece, "owed nothing: the next piece");
  s = {};
  s.reader = true, s.arrivals = true;
  check(il::next(s) == il::Next::Admit, "a reader and a short request: admit it");
  s.admitted_last = true;
  check(il::next(s) == il::Next::Piece, "right after an admission: the reader's piece (no starving behind a stream)");
  s.reader = false, s.queued = true, s.reader_fits = false;
  check(il::next(s) == il::Next::Admit, "no reader yet: admissions do not alternate");
  s = {};
  s.reader = true, s.push_fits = true, s.decoders = true, s.owed_ms = 100;
  check(il::next(s) == il::Next::BeginReader, "a reader, a push-sized prompt queued: it begins beside (setup only)");
  s.push_fits = false;
  check(il::next(s) == il::Next::Decode, "no push-sized prompt: decode as owed");
  // a reader whose next unit waits for pixels the front-end has not sent reads nothing, so it is owed nothing and
  // holds nobody: the decoders decode, arrivals are admitted every pass, and with neither the loop sleeps on the socket and the slots
  s = {};
  s.reader = true, s.pending = true;
  check(il::next(s) == il::Next::Idle, "the only reader's pixels pending, nobody decoding, no arrival: idle (not a piece that would wait)");
  s.decoders = true;
  check(il::next(s) == il::Next::Decode, "decoders beside a reader whose pixels are pending: they decode (no piece)");
  s.arrivals = true, s.admitted_last = true;
  check(il::next(s) == il::Next::Admit, "an arrival while the reader's pixels are pending: admitted, even right after an admission");
  s.arrivals = false, s.push_fits = true;
  check(il::next(s) == il::Next::BeginReader, "a push-sized prompt begins beside a reader whose pixels are pending");
  s.push_fits = false, s.pending = false;
  check(il::next(s) == il::Next::Piece, "its pixels came: the next piece");
  // a queued long prompt the pool cannot give a line is not begun: it waits for the pool, holding nothing, and its client hears so
  // (else a queued request can wait 70 to 90 s with no kWait)
  check(il::queued_waits(false, false, false), "a queued prompt the pool gives no line hears that it waits for the pool");
  check(!il::queued_waits(false, false, true), "one that can have its line now is begun, not told it waits");
  check(!il::queued_waits(true, false, false) && !il::queued_waits(false, true, false),
        "one being read, or joining its conversation back, is not a queued wait");
  // a begun reader waiting for pixels or room computes nothing: it is not "reading" for the standstill, so decoders that
  // wait for an extension beside it can be parked and make room (else the two wait for each other)
  check(!il::reads(true, false, true), "a begun reader whose next unit waits for pixels or room is not reading");
  check(il::reads(true, false, false) && il::reads(false, true, false), "a begun reader that computes, or a join whose unit reads, is reading");
  // while the front reader waits, the first queued prompt that can begin is begun as the front in its place
  check(il::front_yields(true, true, false, false, false, true, true),
        "the front waits for pixels or room, no second reader: a queued prompt that fits begins as the front");
  check(!il::front_yields(true, false, false, false, false, true, true), "the front reads: the queued prompt waits its turn");
  check(!il::front_yields(true, true, true, false, false, true, true), "a second reader is taken: the waiting front cannot become it");
  check(!il::front_yields(true, true, false, false, false, false, true), "a candidate that may not begin beside the waiting front (il::may_begin_beside) does not");
  check(!il::front_yields(true, true, false, false, false, true, false) && !il::front_yields(true, true, false, false, true, true, true),
        "a candidate that does not fit now, or joins its conversation back, does not begin");
  // the yield swaps only a prompt whose begin answered Began; one that waits stays queued behind the waiting front
  check(!il::yield_swaps(false), "a queued prompt whose begin waits (or ended) is not moved in front of the waiting reader");
  check(il::yield_swaps(true), "one that began is the front, the waiting reader the second");
  // a front whose pixels came since its last unit does not wait for them, though Reader::pending still names the image
  check(!il::front_waits(true, false, false), "a front whose pixels have come does not yield");
  check(il::front_waits(true, false, true) && il::front_waits(true, true, false), "one whose pixels are not here, or that waits for room, waits");
  check(!il::front_waits(false, false, true), "a front with no pending unit does not wait");
  // an image request beside decoders: the longest silence (default settings, one decoder at 25.77 ms a step)
  {
    il::Settings k;
    il::Cost cost;
    const double step = 25.77;
    const int clip_rows = 32 * 382;  // 32 images of 768 x 768: 382 rows each
    const Timeline clip = timeline(k, cost, step, clip_rows, true);
    check(clip.silence_ms <= k.gap_ms, "a 32-image clip beside one decoder: no silence above the gap");
    check(!clip.whole && clip.units == 3, "the clip is read in pieces (5120 + 5120 + 1984 rows)");
    const Timeline one = timeline(k, cost, step, 382, true);
    check(one.whole && one.units == 1, "a single 768 x 768 image stays one run");
    check(one.silence_ms <= k.gap_ms, "and its silence is within the gap");
    const Timeline big = timeline(k, cost, step, 8000, true);
    check(!big.whole && big.units > 1 && big.silence_ms <= k.gap_ms, "an image larger than the room is cut, within the gap");
    const Timeline alone = timeline(k, cost, step, clip_rows, true, false);
    check(alone.whole, "nobody decoding: the clip is one run (nothing to keep waiting)");
    const Timeline text = timeline(k, cost, step, 12288, false);
    check(!text.whole && text.units > 1 && text.silence_ms <= k.gap_ms, "red: the gap rule: a text prompt of the same rows is cut too, within the gap (it was one run)");
    k.gap_ms = 300;
    const Timeline tight = timeline(k, cost, step, clip_rows, true);
    check(tight.silence_ms <= 300 && tight.units > 3, "a gap of 300: smaller pieces, still within it");
    k.gap_ms = 600;
    eq(il::read_whole(k, 382, il::img_read_ms(cost, 382), step) ? 1 : 0, 1, "image: 111 ms + a step fits the gap");
    check(!il::read_whole(k, 12224, il::img_read_ms(cost, 12224), step), "image: 1,201 ms does not");
    check(!il::read_whole(k, 12224, il::img_read_ms(cost, 12224, 0.0), 0.0), "decoders absent: the step is 0, the read alone still above the gap");
    check(!il::read_whole(k, 382, il::img_read_ms(cost, 382, 600.0), step), "the encode time joins the read's: 111 + 600 ms does not fit");
    check(il::read_whole(k, 10000), "no image time given: the rows rule as before");
    check(!il::read_whole(k, 40000, 1.0, 0.0), "an image request above whole_rows is a long prompt as before");
    k.on = false;
    check(il::read_whole(k, 12224, il::img_read_ms(cost, 12224), step), "interleave off: whole");
    check(il::may_begin_beside(false, true) && il::may_begin_beside(true, false) && il::may_begin_beside(false, false),
          "a prompt may begin beside a reader unless both are images");
    check(!il::may_begin_beside(true, true), "images encoded in place: an image never begins while another image is between its pieces");
    check(il::may_begin_beside(true, true, false, true), "red: images encoded beside decode: two image requests are read beside each other");
    check(!il::may_begin_beside(true, true, true, true), "... but not one whose return is not whole");
    check(il::front_yields(true, true, false, false, false, il::may_begin_beside(true, true, false, true), true),
          "red: a front that waits for its images' encode lets the next image request begin, as it lets a text one");
    check(!il::may_begin_beside(false, false, true) && il::may_begin_beside(false, false, false), "a prompt whose return is not whole is not begun beside a reader");
    // a queued prompt whose start waited is not begun again before its retry, and the decoders decode meanwhile
    il::JoinWait w;
    w.stuck(10.0);
    check(!il::begin_fits(true, w, 10.01), "red: a prompt whose start waited is not begun before its retry time");
    check(il::begin_fits(true, w, 10.06) && !il::begin_fits(false, w, 99.0), "its retry time reached it is begun when a slot is picked; never without one");
    il::State ws;
    ws.decoders = true, ws.queued = true;
    ws.reader_fits = il::begin_fits(true, w, 10.01);
    check(il::next(ws) == il::Next::Decode, "red: the start waited: the decoders decode meanwhile, the prompt is not begun again");
    ws.reader_fits = il::begin_fits(true, w, 10.06);
    check(il::next(ws) == il::Next::BeginReader, "after the retry time the prompt is begun");
    il::JoinWait fresh;
    check(il::begin_fits(true, fresh, 0.0), "a prompt that never waited is begun at once");
  }
  // a pixel request: the encode inside the scheduler's units (default settings, one decoder at 25.77 ms a step)
  {
    il::Settings k;
    il::Cost cost;
    const vitsched::EncCost ec;
    const double step = 25.77;
    const TimelineE clip = timeline_enc(k, cost, ec, step, 32, 3025, 382);
    check(!clip.whole && clip.silence_ms <= k.gap_ms, "encode: a 32-image clip beside one decoder: no silence above the gap (red on the old rules: one run of 2.5 s)");
    check(clip.encode_ms + step <= k.gap_ms, "encode: no encode piece above the gap less a step (red on the old rules)");
    const TimelineE one = timeline_enc(k, cost, ec, step, 1, 3025, 382);
    check(one.whole && one.units == 1 && one.silence_ms <= k.gap_ms, "encode: a single 768 x 768 image is one run, within the gap");
    const TimelineE alone = timeline_enc(k, cost, ec, step, 32, 3025, 382, false);
    check(alone.whole && alone.units == 1, "encode: nobody decoding: the clip is one run, the encode not cut");
    k.gap_ms = 200;
    const TimelineE big = timeline_enc(k, cost, ec, step, 1, 9189, 1024);
    check(!big.whole && big.units >= 3 && big.silence_ms <= k.gap_ms, "encode: an image larger than the room is cut by blocks, within the gap (red on the old rules: one 274 ms run)");
    k.gap_ms = 300;
    const TimelineE tight = timeline_enc(k, cost, ec, step, 32, 3025, 382);
    check(tight.silence_ms <= 300, "encode: a gap of 300: smaller encode pieces, still within it (red on the old rules)");
    k.gap_ms = 600;
    {
      const double s130 = 130.0;
      const TimelineE edged = timeline_enc(k, cost, ec, s130, 32, 3025, 382, true, 1.4 * s130);
      check(edged.encode_silence_ms <= k.gap_ms,
            "encode: beside 8 decoders at the measured run edge (1.4 steps beyond one) the silence across an encode unit is at most the gap (red on the old rules: gap and a half step over)");
    }
    k.gap_ms = 200;
    const TwoE two = timeline_two(k, cost, ec, step);
    check(!two.stopped && two.b_start >= two.a_encoded && two.a_encoded > 0 && two.silence_ms <= k.gap_ms,
          "encode: a single 768 x 768 image arriving in the first window of a largest image cut by blocks starts after that image's last block, no silence above the gap (red on the old rules: Hold)");
    k.gap_ms = 600;
    check(!il::read_whole(k, 12224, il::img_read_ms(cost, 12224, vitsched::encode_ms([&] {
                                                                   std::vector<vitsched::Img> v;
                                                                   for (int i = 0; i < 32; ++i) v.push_back({i * 384, 382, 3025, false});
                                                                   return v;
                                                                 }(), 0, ec)), step),
          "encode: the clip's encode time keeps it from being one run beside decoders (red on the old rules)");
  }
  // ---- a split conversation's return: the estimate is the time ahead of the rows
  {
    il::Settings k;
    il::JoinCost jc;
    near(jc.est_ms(10, 0, 0), 0.6, "10 pieces taken back: 0.06 ms each");
    near(jc.est_ms(0, 10, 0), 2.0, "10 exchanged: 0.2 ms each");
    near(jc.est_ms(0, 0, 4), 3.6, "red: 4 from the SSD: 0.9 ms each (measured 298.1 ms for 346 pieces; the start value was 0.5)");
    near(jc.est_ms(100, 3000, 0), 606.0, "a 1M conversation (3,000 pieces exchanged) is about 0.6 s");
    il::JoinCost c2 = jc;
    c2.learn_join(40.0, 0, 100);  // 100 exchanged pieces took 40 ms: 0.4 ms each
    check(c2.exch_ms > jc.exch_ms && c2.exch_ms < 0.4 && c2.back_ms == jc.back_ms, "an exchange command moves the exchanged average, a step toward 0.4");
    c2.learn_join(3.0, 100, 0);
    check(c2.back_ms < 0.06 && c2.back_ms > 0.03, "a command of pieces taken back moves the taken-back average toward 0.03");
    c2.learn_join(10.0, 20, 10);  // the taken-back part (20 x 0.06) comes off the time before the exchanged ones are averaged
    check(c2.exch_ms > 0, "a mixed command: the exchanged average from what is left of its time");
    // the request is a long prompt when the join does not fit the gap, whatever its rows
    const double step = 100.0;
    check(il::read_whole(k, 5000, jc.est_ms(10, 0, 0), step), "a join of 0.6 ms beside a 100 ms step fits the 600 ms gap: read whole");
    check(!il::read_whole(k, 5000, jc.est_ms(0, 3000, 0), step), "red: a join of 600 ms and a step does not fit the gap: a long prompt, though its rows are few");
    check(il::read_whole(k, 5000, 0.0, step), "nobody's join: the rows rule as before");
  }
  // ---- units by the per-command bound, not by the gap; a unit that found no number waits
  {
    check(il::join_in_units(300.0, 250, 137.0, 600, true), "red: a join of 300 ms beside decoders is units with --kv-join-whole-ms 250 (the gap rule let it go whole)");
    check(!il::join_in_units(250.0, 250, 137.0, 600, true), "a join of exactly 250 ms goes back to back");
    check(!il::join_in_units(900.0, 250, 137.0, 600, false), "nobody decoding: back to back whatever it costs");
    check(il::join_in_units(0.5, 0, 137.0, 600, true), "red: --kv-join-whole-ms 0 makes every join beside decoders units (the row that proves the units path)");
    il::JoinWait jw;
    check(jw.may_try(10.0) && !jw.live, "a join not begun: a unit may go, nothing in flight");
    jw.moved();
    check(jw.live, "a unit that made progress: a join is in flight (the store change in the tenants' one queue)");
    jw.stuck(10.0);
    check(!jw.live && !jw.may_try(10.01) && jw.may_try(10.06), "red: a unit that found no number holds nothing up and tries again 50 ms later");
  }
  // ---- a return's pieces on the SSD are units of at most J like the rest
  {
    il::JoinCost jc;
    check(il::join_in_units(jc.est_ms(0, 0, 346), 250, 137.0, 600, true),
          "red: a 1M conversation (346 pieces on the SSD, none split) is estimated over 250 ms: units beside decoders (it was 172 ms: one command of 298)");
    check(il::return_asks(0, 0, 346), "red: a return of pieces only on the SSD has work for units (it had none: one read-back outside the plan)");
    check(!il::return_asks(0, 0, 0), "a conversation whole in the pool has no return");
    // the plan of a return: 346 lists on the SSD then 40 slots, J = 64: every command at most 64, every piece in exactly one
    int disk = 346, split = 40, cmds = 0, biggest = 0, total = 0, order_ok = 1, last_read = -1;
    while (disk + split > 0 && cmds < 100) {
      const il::ReturnUnit u = il::return_unit(disk, split, 64);
      const int n = u.read + u.join;
      if (n == 0) break;
      biggest = std::max(biggest, n), total += n, ++cmds;
      if (u.read > 0 && u.join > 0) order_ok = 0;  // a command is one kind
      if (u.read > 0) last_read = cmds;
      if (u.join > 0 && disk > 0) order_ok = 0;      // the SSD's pieces come before the slots
      disk -= u.read, split -= u.join;
    }
    check(biggest <= 64, "red: no command of a return handles more than J = 64 pieces whatever their source (the old plan: one command of 346)");
    eq(total, 386, "every piece of the return is in exactly one command");
    eq(cmds, 6 + 1, "346 on the SSD are 6 commands (5 of 64, one of 26) and the 40 slots are one more");
    check(order_ok == 1 && last_read == 6, "the SSD's pieces first, then the slots");
    const il::ReturnUnit one = il::return_unit(3, 0, 64);
    check(one.read == 3 && one.join == 0, "a short return is one command of its own size");
    const il::ReturnUnit j1 = il::return_unit(0, 100, 64);
    check(j1.read == 0 && j1.join == 64, "slots only: a join of J");
    // a return's SSD pieces are units only while the pool gives them without a running request's line
    check(!il::return_fits(310, 64), "red: 310 lists on the SSD and room for 64: the units would take decoders' lines, they are not units");
    check(il::return_fits(310, 310), "room for exactly the lists: units");
    check(il::return_fits(0, 0), "nothing on the SSD: fits");
    check(!il::return_fits(1, 0) && il::return_fits(5, 428), "no room for one list: not units; room for five among 428: units");
  }
  {
    // the decoders' step that sizes the pieces (turns::decoders_step_ms), at the standing gap of 600 ms
    il::Settings s0;
    near(turns::decoders_step_ms(16, 0, 0), 143.0, "RED: 16 decoders, no run measured: the measured median, 143 ms (the old line: 264)");
    eq(il::piece_rows(s0, c, turns::decoders_step_ms(16, 0, 0), true), 4096, "RED: 16 decoders beside a long prompt: 4,096-row pieces (2,048 by the old line)");
    near(turns::decoders_step_ms(32, 0, 0), 153.2, "RED: 32 decoders, no run measured: 153.2 ms");
    near(turns::decoders_step_ms(1, 0, 0), 25.77, "one decoder: the one-session step");
    near(turns::decoders_step_ms(16, 171.6, 16), 171.6, "a measured run of the same size is taken as it is");
    near(turns::decoders_step_ms(8, 171.6, 16), 171.6 * 82.0 / 143.0, "a measured run of 16 carried to 8 decoders along the prior");
    near(turns::decoders_step_ms(0, 171.6, 16), 0.0, "nobody decodes: 0");
    eq(il::piece_rows(s0, c, turns::decoders_step_ms(16, 260.0, 16), true), 2048, "a run measured at 260 ms (a long context) keeps 2,048-row pieces");
  }
  {
    // the gap rule: beside decoders a text prompt is read whole
    // only when its read and the run's edge fit the gap; with
    // nobody decoding by the rows rule
    il::Settings st;
    st.share = 40;  // this case's share
    st.prefill_rows = 16384;
    const il::Cost c0;
    const double step4 = turns::decoders_step_ms(4, 0, 0);  // 63 ms: four decoders, the scheduler's median
    const double edge4 = il::Edge{}.value(step4);
    const double e4 = il::read_edge_ms(false, step4, edge4);
    near(e4, 2.5 * step4, "red: a text prompt's read is judged with the run's edge, as an image request's (the old rule: one step)");
    check(il::whole_read_ms(c0, 26688, true, false) > 0.0, "red: a text prompt's read beside decoders has a time");
    near(il::whole_read_ms(c0, 26688, false, false), 0.0, "nobody decodes: no time (the rows rule decides)");
    near(il::whole_read_ms(c0, 382, true, true, 10.0), il::img_read_ms(c0, 382, 10.0), "an image request: its read and its encode, as before");
    check(!il::read_whole(st, 26688, il::whole_read_ms(c0, 26688, true, false), e4), "red: 26,688 text rows beside four decoders are a long prompt");
    check(il::read_whole(st, 26688, il::whole_read_ms(c0, 26688, false, false), 0.0), "the same rows with nobody decoding: whole, as before");
    check(il::read_whole(st, 2000, il::whole_read_ms(c0, 2000, true, false), e4), "2,000 rows (260 ms) and the edge fit the gap: whole");
    check(!il::read_whole(st, 5010, il::whole_read_ms(c0, 5010, true, false), e4),
          "red: 5,010 rows (537 ms), whole by a one-step line, are a long prompt: with the edge their silence would pass the gap");
    // the line between whole and pieces is the brief reader's piece rule: whatever is not read whole is at least two pieces
    const int fit = (int)((st.gap_ms - e4 - c0.fixed_ms) / c0.per_row_ms);  // 3,983 rows at 157.5 ms
    check(il::read_whole(st, fit, il::whole_read_ms(c0, fit, true, false), e4), "the largest read that fits the gap is whole");
    check(!il::read_whole(st, fit + 1, il::whole_read_ms(c0, fit + 1, true, false), e4), "red: one row more is a long prompt");
    eq(il::piece_rows(st, c0, il::sizing_step_ms(true, step4, edge4), true), 3072, "red: a brief reader's pieces are sized with the edge: 3,072 rows");
    check(il::piece_rows(st, c0, il::sizing_step_ms(true, step4, edge4), true) < fit + 1, "and its first piece is smaller than the line: at least two pieces");
    eq(il::piece_rows(st, c0, il::sizing_step_ms(false, step4, edge4), true), 3072, "red: a long prompt's pieces are sized with the edge too: 3,072 rows");
    // the brief reader: a text prompt of at most whole_rows rows read in pieces; after each piece the edge, or the share when shorter
    check(il::brief_reader(st, 26688, false), "red: 26,688 text rows are a brief reader");
    check(!il::brief_reader(st, 40000, false) && !il::brief_reader(st, 2000, true), "a prompt over whole_rows, and any image request, is not");
    near(il::reader_window_ms(st, 452.8, true, 157.5, 63.0), 157.5, "a brief reader's window: the run's edge");
    near(il::reader_window_ms(st, 452.8, false, 157.5, 63.0), il::window_ms(st, 452.8), "a long prompt's: the share, as before");
    near(il::reader_window_ms(st, 452.8, true, 5000.0, 63.0), il::window_ms(st, 452.8), "never longer than the share's window");
    near(il::reader_window_ms(il::Settings{}, 452.8, true, 157.5, 63.0), 63.0, "at the default share: one step, the share's 50 ms being shorter");
    // sixteen decoders (143 ms a step, the edge 357.5): the brief piece is 1,024 rows (170 ms), the share's window 113 ms, one step floors it
    const double step16 = turns::decoders_step_ms(16, 0, 0), edge16 = il::Edge{}.value(step16);
    const int p16 = il::piece_rows(st, c0, il::sizing_step_ms(true, step16, edge16), true);
    eq(p16, 1024, "red: sixteen decoders: a brief reader's pieces are the smallest, 1,024 rows");
    near(il::reader_window_ms(st, c0.piece_ms(p16), true, edge16, step16), step16, "sixteen decoders: its window is one step (the share's is shorter, the edge longer)");
    check(il::reader_window_ms(st, c0.piece_ms(p16), true, edge16, step16) <= std::max(step16, il::window_ms(st, c0.piece_ms(p16))),
          "never longer than what a long prompt's decoders get");
    // where a brief reader joins the queue of long prompts: before the first long prompt that has not begun
    std::vector<il::Queued> q{{true, false}, {false, false}};
    eq((int)il::queue_at(q, true), 1, "red: behind the reader that reads, before the long prompt that waits for its slot or the pool");
    eq((int)il::queue_at({{false, false}}, true), 0, "red: a long prompt that has not begun: the brief reader is the front");
    eq((int)il::queue_at({{true, false}, {true, true}, {false, true}, {false, false}}, true), 3, "behind readers and earlier brief ones, in order");
    eq((int)il::queue_at(q, false), 2, "a long prompt goes last, as before");
    eq((int)il::queue_at({}, true), 0, "an empty queue: first");
    // a text prompt that fits one brief piece is read whole, whatever the edge (cutting it could not shorten the wait)
    check(il::one_piece(st, c0, 3072, false, step4, edge4), "red: 3,072 rows beside four decoders (one brief piece) are read whole");
    check(!il::one_piece(st, c0, 3073, false, step4, edge4), "one row more is two pieces: a brief reader");
    check(il::one_piece(st, c0, 50, false, 230.0, il::Edge{530.0}.value(230.0)), "red: a 50-row turn with a measured edge of 530 ms is read whole, not cut");
    check(!il::read_whole(st, 50, il::whole_read_ms(c0, 50, true, false), 530.0), "red: (the gap rule alone would cut it: 76 + 5 + 530 ms > 600)");
    check(!il::one_piece(st, c0, 1000, true, step4, edge4), "an image request: the gap rule only, as before");
    // the burst rule: a burst is read whole by the rows rule; only a lone prompt beside streaming decoders is cut. The cases marked
    // "red (burst)" fail when built with -DPICO_NO_BURST (the gap rule alone: 32 texts together never passed 39 rows a step)
    check(il::burst(1, 0, false), "red (burst): another request waiting to be admitted: the arrival is part of a burst");
    check(il::burst(0, 1, false), "red (burst): a brief reader already waiting unbegun: the arrival is part of a burst");
    check(!il::burst(0, 0, false), "nothing else waiting: a lone arrival");
    check(il::burst(0, 2, true) && il::burst(1, 0, true), "red (burst): queued brief readers are read whole when two wait or an arrival waits");
    check(!il::burst(0, 1, true), "one brief reader waiting alone (behind a reader) stays a brief reader");
    const double r8 = il::whole_read_ms(c0, 8000, true, false);
    check(il::read_whole_now(st, c0, 8000, false, r8, e4, step4, true), "red (burst): 8,000 text rows in a burst are read whole (the rows rule)");
    check(!il::read_whole_now(st, c0, 8000, false, r8, e4, step4, false), "red: the same prompt alone beside streaming decoders is cut (the gap rule)");
    check(!il::read_whole_now(st, c0, 40000, false, il::whole_read_ms(c0, 40000, true, false), e4, step4, true), "a burst never reads a long prompt (over whole_rows) whole");
    check(!il::read_whole_now(st, c0, 8000, true, il::img_read_ms(c0, 8000), edge4, step4, true), "an image request in a burst: the image rule, as before");
    check(il::read_whole_now(st, c0, 8000, false, 0.0, 0.0, 0.0, false), "nobody decoding: whole, as before");
    // a resume that reads its context again (serve.cpp run(): whole_now(f, rows, true), never in a burst). A paused request keeps its line,
    // so the context is read again only after a window crossing (rows = the whole conversation, past 1,048,576) or a park on the SSD.
    // With --interleave-whole-rows at or above the crossing's rows, that resume is a brief reader beside decoders; with the default,
    // a long prompt; a resume that fits one brief piece is read whole.
    {
      il::Settings wide = st;
      wide.whole_rows = 2097152;
      const int cross = 1048800;  // the prompt and the reply at the crossing, read again at factor 32
      const bool b = il::burst_for(true, 2, 0, false);
      check(!il::read_whole_now(wide, c0, cross, false, il::whole_read_ms(c0, cross, true, false), e4, step4, b),
            "red: a crossing's resume under --interleave-whole-rows 2097152 beside four decoders is read in pieces (the gap rule)");
      check(il::brief_reader(wide, cross, false), "red: as a brief reader");
      check(il::read_whole_now(wide, c0, cross, false, 0.0, 0.0, 0.0, b), "the same resume with nobody decoding: whole (the rows rule)");
      check(!il::read_whole_now(st, c0, cross, false, il::whole_read_ms(c0, cross, true, false), e4, step4, b) && !il::brief_reader(st, cross, false),
            "with the default whole_rows the crossing's resume is a long prompt, not a brief reader");
      check(il::read_whole_now(st, c0, 128, false, il::whole_read_ms(c0, 128, true, false), e4, step4, b),
            "a resume from its end bookmark (at most 128 rows to read again) is read whole beside decoders");
    }
    // the burst rule's guards: a queued reader's rows counted again, the owed time and a join respected, resumes never in a burst.
    // The cases marked "red (guard)" fail when built with -DPICO_BURST_UNGUARDED (the burst rule without its guards)
    check(!il::burst_for(true, 3, 2, false), "red (guard): a resume is never read whole by a burst (it is already in the batch)");
    check(il::burst_for(false, 3, 0, false), "red (burst): an arrival with others waiting is still part of a burst");
    check(!il::counts_in_burst(true, false, false, true, false, false), "red (guard): a resume reading again is not a burst's brief reader");
    check(!il::counts_in_burst(true, false, false, false, true, false), "red (guard): a brief reader stuck waiting for the pool does not make every lone arrival a burst");
    check(il::counts_in_burst(true, false, false, false, false, false), "a brief reader waiting unbegun counts");
    // a pulling request queued to encode its images ahead is read whole only once they are encoded (its own read): a burst that read it
    // whole would meet an image whose pixels are not here and end the request in an error
    check(!il::counts_in_burst(true, false, false, false, false, true), "a pulling request queued to encode its images ahead is not a burst's brief reader");
    check(!il::brief_whole_pass(true, true, 0.0, 0), "red (guard): no whole read of a queued brief reader during a join (nothing is admitted meanwhile)");
    check(!il::brief_whole_pass(false, true, 120.0, 0), "red (guard): not while the decoders are owed time");
    check(il::brief_whole_pass(false, false, 120.0, 0), "nobody decoding: nothing is owed to anyone");
    check(!il::brief_whole_pass(false, true, 0.0, 1), "red (guard): one a pass, so the decoders get their window between two whole reads");
    check(il::brief_whole_pass(false, true, 0.0, 0), "the first, with nothing owed and no join: read whole");
    // a begin's credit starts after what an earlier credit owed (credit_start), and every credit sets how far it owed (il::credit), so a begin
    // right after a piece, an admission or a join unit owes the decoders its own setup only. The decoders' last run ended at 10.0 s;
    // the credit runs 10.0 to 10.5 s, the begin 10.5 to 10.6 s. The cases marked "red (owed)" fail with -DPICO_OWED_V1 (a credit that does
    // not say how far it owed: the begin owes the credit's 500 ms again)
    check(il::credit_start(10.0, 10.5, 0.0) == 10.0, "with no earlier credit: from the decoders' last run");
    check(il::credit_start(5.0, 10.5, 0.0) == 9.5, "at most a second back");
    {
      const double dec_end = 10.0, t_credit = 10.5, t_begin_end = 10.6;
      const auto owed_after = [&](double credit_ms) {  // the credit, then the begin's credit (serve.cpp il_pass, BeginReader)
        double owed = 0, upto = 0;
        il::credit(owed, upto, credit_ms, t_credit);
        il::credit(owed, upto, il::window_ms(st, 1e3 * (t_begin_end - il::credit_start(dec_end, t_credit, upto))), t_begin_end);
        return owed;
      };
      const double begin_ms = il::window_ms(st, 100.0);                                    // the begin's own 100 ms
      const double piece = il::reader_window_ms(st, 500.0, false, edge4, step4);           // a long prompt's piece of 500 ms
      const double brief = il::reader_window_ms(st, 500.0, true, edge4, step4);            // a brief reader's piece
      const double admit = il::window_ms(st, 500.0);                                       // an admission read whole, or a join unit
      char m[200];
      std::snprintf(m, sizeof m, "red (owed): a begin right after a piece owes %.1f ms (the piece's window and its own), not the piece's 500 ms again (%.1f)",
                    piece + begin_ms, owed_after(piece));
      near(owed_after(piece), piece + begin_ms, m);
      near(owed_after(brief), brief + begin_ms, "red (owed): after a brief reader's piece, the same");
      near(owed_after(admit), admit + begin_ms, "red (owed): after an admission (or a join unit) of 500 ms, the begin owes its own 100 ms only");
      double owed = 0, upto = 0;
      il::credit(owed, upto, admit, t_credit);
      near(upto, t_credit, "red (owed): every credit says how far it owed");
    }
    // a resume judged last in its pass (serve.cpp run(): the flights the pass already took are in `fl`, none left in rot_) is judged beside
    // them (il::decoders_beside). The cases marked "red (decoders)" fail with -DPICO_DECODERS_V1 (the turns only: nobody decodes)
    {
      il::Settings wide = st;
      wide.whole_rows = 2097152;
      const int cross = 1048800;
      const size_t last = il::decoders_beside(0, 3), first = il::decoders_beside(3, 0);
      eq((int)last, 3, "red (decoders): a resume judged after the three other flights of its pass is judged beside three decoders");
      eq((int)first, 3, "a resume judged first in its pass: the three still in the turns");
      eq((int)il::decoders_beside(0, 0), 0, "nobody in the pass or the turns: nobody decodes");
      const double ms = last > 0 ? il::whole_read_ms(c0, cross, true, false) : 0.0;  // serve.cpp whole_ms: 0 when decoders_now() is 0
      check(!il::read_whole_now(wide, c0, cross, false, ms, e4, step4, false),
            "red (decoders): the crossing's resume judged last in its pass beside three decoders is read in pieces, not whole (a ~97 s silence)");
      check(il::join_in_units(400.0, 250, step4, st.gap_ms, last > 0),
            "red (decoders): its return of 400 ms estimated goes out as units beside them, not back to back");
    }
    // when nobody reads, the first queued prompt that can begin begins
    eq(il::first_that_begins({false, true, true}), 1, "red: a front that finds no line does not hold back the one behind it that can begin");
    eq(il::first_that_begins({true, true}), 0, "the front first when it can");
    check(il::waits_for_base(60000, 32768), "the base has far more left than they share: still one read of what they share");
    check(il::waits_for_base(30000, 25000) && !il::waits_for_base(8191, 0), "a short common start is read again");
    check(!il::waits_for_base(100000, 150000) && !il::waits_for_base(30000, 30000) && il::waits_for_base(30000, 29999), "the base has read what they share: the fork begins");
    // the restart point at the place where the queued prompt parts from its base: even, with the decoder's replay left after it
    eq(il::shared_point(22549, 42700), 22548, "where they part, even");
    eq(il::shared_point(22548, 42700), 22548, "an even place as it is");
    eq(il::shared_point(30000, 30050), 29922, "the fork reads at least its last 128");
    eq(il::shared_point(8191, 42700), -1, "a share too short to wait for");
    eq(il::shared_point(9000, 200), -1, "no room for a restart point");
    eq(il::first_that_begins({false, false}), -1, "none can: none");
    // a brief reader begins beside the front and a second reader that is not brief, and reads first
    check(il::third_reader(false, false), "red: beside a second reader of up to 131,072 rows a brief one begins (a 6K prompt does not wait ~20 s)");
    check(!il::third_reader(true, false), "not beside a brief second reader (one brief reader at a time)");
    check(!il::third_reader(false, true), "not when a third reads already");
    const Timeline whole = timeline(st, c0, step4, 26688, false, false);
    const Timeline brief = timeline(st, c0, step4, 26688, false);
    const Timeline share = timeline(st, c0, step4, 26688, false, true, true);
    check(whole.whole && whole.units == 1, "nobody decoding: one run");
    check(!brief.whole && brief.units == 9 && brief.silence_ms <= st.gap_ms, "red: beside four decoders, 9 pieces and nobody waits past the gap");
    near(brief.end_ms, 8 * c0.piece_ms(3072) + c0.piece_ms(2112) + 8 * 3 * step4, "red: its first token after its pieces and eight windows of three steps (4,651 ms)");
    check(brief.end_ms < share.end_ms, "sooner than a long prompt's handling (4,877 ms)");
    check(brief.end_ms < 1.9 * c0.piece_ms(26688), "and under 1.9 times its read in one run (2,531 ms)");
  }
  {  // a crossing's resume queued by run()'s own pass beside one decoder, in a run with no window
    const CrossSeq a = cross_seq(false, false);
    eq(a.run_steps, 1, "red (PICO_WINDOW_V1 + PICO_QUEUED_V1, 8aa2c0d's rules: 7300, the decoder's reservation): the run with no window ends after one step for the queued resume");
    check(a.next1 == il::Next::BeginReader, "red: and the next pass begins the resume's reader");
    const CrossSeq b = cross_seq(true, false);
    eq(b.run_steps, 1, "red (PICO_WINDOW_V1 + PICO_QUEUED_V1: 7300): an arrival during that run is looked at, the run ends after one step");
    check(b.next1 == il::Next::Admit && b.next2 == il::Next::BeginReader, "the arrival is admitted, then the reader begins");
    const CrossSeq f = cross_seq(false, false, true);
    eq(f.run_steps, 1, "red (PICO_QUEUED_V1: 7300): behind a front that waits for the pool, the resume queued by the run's own pass ends that run after one step");
    check(f.next1 == il::Next::BeginReader, "and the next pass begins the resume (the first queued prompt that can begin)");
    const CrossSeq c = cross_seq(false, true);
    eq(c.run_steps, 1, "red (PICO_QUEUED_V1: 7300): a resume that waits for the pool, queued by the pass: that run ends once");
    check(c.next1 == il::Next::Decode, "nothing can begin: the decoders run");
    eq(c.run2_steps, 7300, "no thrash: a later run with no window that queued nothing is not ended by the waiting resume (can_begin_ask's path)");
    const CrossSeq d = cross_seq(true, true);
    eq(d.run_steps, 1, "control (PICO_OLD_RULES: 7300): beside a front that waits, an arrival is looked at, as before");
  }
  // ---- an image request's read beside decoders behaves as a text read of its size (the decoders' gaps beside it are a text read's):
  // its pieces cost what text pieces cost, and with the encoder beside decode it is a brief reader as text is
  {
    il::Settings st;
    il::Cost c;
    c.img_row_ms = 0.01;
    const double step = 60;
    const int rt = il::piece_rows(st, c, step, true);
    const int ri = il::piece_rows_img(st, c, step, true, [](int R) { return R; });  // a piece of image rows only
    check(c.piece_ms(ri, ri) <= c.piece_ms(rt) + 1e-9 && ri < rt,
          "an image piece's predicted time is at most a text piece's: smaller where its rows are image rows");
    check(il::piece_rows_img(st, c, step, true, [](int) { return 0; }) == rt, "with no image rows in reach it is the text size");
    il::Cost o;
    o.img_row_ms = 0.0;
    const double k0 = o.k;
    il::observe_piece(o, 4096, 2048, o.piece_ms(4096) + 20.0);  // 20 ms beyond its text cost over 2,048 image rows
    check(o.img_row_ms > 0.0 && o.k == k0, "a piece with image rows teaches the image row's cost, not k");
    il::observe_piece(o, 4096, 0, 1.1 * o.piece_ms(4096));
    check(o.k > k0, "a text piece teaches k");
    check(il::brief_reader(st, 2000, true, true) && !il::brief_reader(st, 2000, true, false) && !il::brief_reader(st, 40000, true, true),
          "with the encoder beside decode an image request of whole_rows or less is a brief reader (its pieces sized with the run's edge, as text's)");
  }
  {
    const il::Settings s0, sd;
    const il::Cost c0;
    eq(il::piece_rows(sd, c0, 450.0, true), 1024, "the default at an edge of 450 ms: 1,024 rows, over the gap");
    check(!il::piece_fits(sd, c0, 450.0) && il::piece_fits(sd, c0, 420.0), "and the server is told no piece fits there (it logs it), but one does at 420 ms");
    eq(il::piece_rows(s0, c0, 420.0, true), 1024, "an edge of 420 ms: 1,024 rows still fit (170.2 + 420 ms)");
    eq(il::piece_rows(s0, c0, 700.0, true), 1024, "an edge past the gap: 1,024 rows");
    {
      il::Settings fx = s0;
      fx.rows = 2048;
      eq(il::piece_rows(fx, c0, 500.0, true), 2048, "a fixed piece size is kept as set");
    }
    check(!il::one_piece(s0, c0, 800, false, 192.0, 480.0), "red: an 800-row turn at that edge is read in pieces (384 rows fit, the floor read it whole)");
    check(il::one_piece(s0, c0, 50, false, 230.0, il::Edge{530.0}.value(230.0)) && !il::one_piece(s0, c0, 1000, false, 230.0, il::Edge{530.0}.value(230.0), c0.last_extra_ms()),
          "red: where no piece fits, a 50-row turn (too short to cut) is read whole and a 1,000-row CED turn is not (its last piece is cut)");
    int bad_tail = 0, empty = 0, runs = 0;
    for (double edge = 300.0; edge <= 560.0; edge += 5.0)
      for (const int n : {200, 1000, 1100, 3000, 5000, 10290})
        for (const int start : {0, 37, 1000}) {
          int pos = start;
          if (pos >= n) continue;
          ++runs;
          while (pos < n) {
            const int R = il::adjust_piece(il::piece_rows(s0, c0, edge, true), pos, n, true, s0.prefill_rows, il::last_piece_rows(s0, c0, edge, true));
            if (R <= 0) { ++empty; break; }
            pos += R;
            bad_tail += n - pos > 0 && n - pos < il::kReplay;
          }
        }
    check(bad_tail == 0 && empty == 0, ("a CED prompt's tail is never 1-127 rows and no piece is empty (" + std::to_string(runs) + " prompts)").c_str());
  }
  {
    const il::Settings s0;
    il::Cost c0;
    near(c0.last_ms(128), c0.piece_ms(128) + 89.0, "red: a CED prompt's last piece of 128 rows costs a piece and the replay with the head (89 ms more)");
    const double e1 = 2.5 * 25.77;
    eq(il::piece_rows(s0, c0, e1, true), 4096, "one decoder: pieces of 4,096 rows");
    eq(il::last_piece_rows(s0, c0, e1, true), 3072, "red: its last piece holds at most 3,072 rows: (600-64.4-89-76)/0.092 = 4028");
    eq(il::last_piece_rows(s0, c0, e1, false), 8192, "nobody decodes: prefill_rows, as any piece");
    const int lf = il::last_piece_rows(s0, c0, e1, true);
    eq(il::adjust_piece(4096, 8192, 12288, true, 8192, lf), 1024, "red: 4,096 rows left of a CED prompt: 1,024 now ...");
    eq(il::adjust_piece(4096, 9216, 12288, true, 8192, lf), 3072, "... and 3,072 as the last piece");
    eq(il::adjust_piece(4096, 8192, 12288, false, 8192, lf), 4096, "a prompt with no replay: as before");
    eq(il::adjust_piece(4096, 8192, 12288, true, 8192, 0), 4096, "nobody decodes (no last_fit): as before");
    eq(il::adjust_piece(4096, 8192, 11000, true, 8192, lf), 2808, "a last piece that fits is left alone");
    eq(il::adjust_piece(4096, 4096, 12288, true, 8192, lf), 4096, "a piece that does not end the prompt is left alone");
    eq(il::last_rows(10240, 1024), 1024, "the last piece starts on a multiple of 1,024: 1,024 rows of 10,240");
    eq(il::last_rows(10000, 1024), 784, "10,000 rows: the 784 after 9,216");
    eq(il::last_rows(10000, 2048), 1808, "with room for 2,048: the 1,808 after 8,192");
    eq(il::last_rows(10290, 1024), 1024, "a tail of 50 rows is no replay's worth: 1,024 rows, the cut off the multiple");
    eq(il::last_rows(10000, 64), 128, "never under the replay's 128 rows");
    eq(il::adjust_piece(3200, 8114, 11314, true, 8192, 3172), 3200, "left whole when the part before the cut would be under 128 rows (78 here)");
    const auto last_silence = [&](int n) {
      int pos = 0, R = 0;
      while (pos < n) {
        R = il::adjust_piece(il::piece_rows(s0, c0, e1, true), pos, n, true, s0.prefill_rows, il::last_piece_rows(s0, c0, e1, true));
        pos += R;
      }
      return c0.piece_ms(R) + 89.0 + e1;
    };
    std::printf("     one decoder, a CED prompt of 12,288 rows: the last piece's silence %.0f ms (gap %d)\n", last_silence(12288), s0.gap_ms);
    check(last_silence(12288) <= s0.gap_ms, "red: the last piece and its replay fit the gap (606 ms with the last piece sized as any piece)");
    check(il::one_piece(s0, c0, 4096, false, 25.77, e1), "4,096 rows fit one piece ...");
    check(!il::one_piece(s0, c0, 4096, false, 25.77, e1, c0.last_extra_ms()), "red: ... but not with a replay: a CED prompt of 4,096 rows is two pieces");
    check(il::one_piece(s0, c0, 3072, false, 25.77, e1, c0.last_extra_ms()), "3,072 rows and the replay fit one piece");
    check(il::read_whole(s0, 4500, il::whole_read_ms(c0, 4500, true, false), e1) && !il::read_whole(s0, 4500, il::whole_read_ms(c0, 4500, true, false, c0.last_extra_ms()), e1),
          "red: the gap rule counts the replay: 4,500 rows fit the gap alone (490 + 64 ms) and not with it (643 ms)");
    eq(il::last_piece_rows(s0, c0, 425.0, true), il::kReplay, "red: at an edge of 425 ms no last piece fits with its replay: kReplay rows, not 1,024 (the default)");
    {
      const il::Settings& sx = s0;
      double over = 0, at = 0;
      for (double edge = 380.0; edge <= 560.0; edge += 1.0)
        for (const int n : {1000, 20000}) {
          double worst = 0;
          if (il::one_piece(sx, c0, n, false, edge / 2.5, edge, c0.last_extra_ms())) {
            worst = c0.piece_ms(n) + c0.replay_ms + edge;
          } else {
            int pos = 0;
            while (pos < n) {
              const int R = il::adjust_piece(il::piece_rows(sx, c0, edge, true), pos, n, true, sx.prefill_rows, il::last_piece_rows(sx, c0, edge, true));
              pos += R;
              worst = std::max(worst, c0.piece_ms(R) + (pos >= n ? c0.replay_ms : 0.0) + edge);
            }
          }
          const double bound = std::max<double>(sx.gap_ms, c0.piece_ms(il::kReplay) + c0.replay_ms + edge) + c0.k * c0.per_row_ms * il::kFine;
          if (worst - bound > over) over = worst - bound, at = edge;
        }
      check(over < 0.5, (std::string("red: a CED turn's silence is never over the gap or the least last piece's (") +
                            std::to_string((int)over) + " ms over at an edge of " + std::to_string((int)at) + " ms)").c_str());
    }
    il::Cost o = c0;
    il::observe_piece(o, 128, 0, o.piece_ms(128) + 120.0, true);
    near(o.replay_ms, 0.8 * 89.0 + 0.2 * 120.0, "red: a last piece that took 120 ms beyond its rows moves the replay's time toward it");
    near(o.k, 1.0, "red: and leaves the pieces' fit alone (the old rule read it as a piece 2.4 times slower)");
  }
  {
    il::Settings sb;
    sb.burst_gap = 1;
    const il::Cost c0;
    near(il::room_ms(sb, 160.0, 0.0), 440.0, "room: gap 600, edge 160, nothing spent: 440 ms");
    near(il::room_ms(sb, 160.0, 359.0), 81.0, "red: after a unit of 359 ms: 81 ms");
    check(il::room_ms(sb, 160.0, 718.0) < 0, "red: after two: none");
    const double e4 = 123.0;
    const il::Unit a = il::burst_unit(sb, c0, 0, 2000, true, e4, 0.0, false);
    check(a.rows == 2000 && a.last, "a 2,000-row prompt with nothing spent is read whole (76 + 184 + 89 = 349 ms with its replay)");
    const double spent_a = c0.piece_ms(2000) + c0.last_extra_ms();
    const il::Unit b = il::burst_unit(sb, c0, 0, 2000, true, e4, spent_a, true);
    check(b.rows == 0, "red: a second one in the same gap is not whole and gets no piece (the decoders run)");
    eq(il::burst_unit(sb, c0, 0, 22700, true, e4, 0.0, false).rows, 4096, "red: a 22,700-row prompt with nothing spent: a piece of 4,096 rows");
    struct Burst {
      std::vector<double> first;
      double worst = 0;
      double all = 0;
      int most_in_gap = 0;
    };
    const auto burst_run = [&](const il::Settings& st, const std::vector<int>& rows, int n0, std::vector<int> arrival = {}) {
      Burst r;
      std::vector<il::BurstCand> v;
      std::vector<int> pos(rows.size(), 0);
      for (size_t i = 0; i < rows.size(); ++i) v.push_back({rows[i], arrival.empty() ? (long long)i : arrival[i], 0, false});
      r.first.assign(rows.size(), -1);
      double t = 0, spent = 3.0;
      bool ran = false;
      int n = n0, in_gap = 0, guard = 0;
      while (++guard < 100000) {
        const double step = turns::decoders_step_ms((size_t)n + 1, 0, 0), edge = il::Edge{}.value(step);
        const int i = il::burst_pick(v);
        if (i < 0) break;
        const il::Unit u = il::burst_unit(st, c0, pos[i], rows[i], true, edge, spent, ran);
        if (u.rows > 0) {
          const double ms = c0.piece_ms(u.rows) + (u.last ? c0.last_extra_ms() : 0.0);
          if (!v[i].begun) il::burst_passed(v, i);
          t += ms, spent += ms, pos[i] += u.rows, v[i].rows_left -= u.rows, v[i].begun = true, ran = true;
          if (u.last) r.first[i] = t, ++n, ++in_gap;
          continue;
        }
        r.worst = std::max(r.worst, spent + il::Edge{}.value(turns::decoders_step_ms((size_t)n, 0, 0)));
        r.most_in_gap = std::max(r.most_in_gap, in_gap);
        const double step_n = turns::decoders_step_ms((size_t)n, 0, 0);
        t += il::burst_window_ms(st, spent, il::Edge{}.value(step_n), step_n), spent = 3.0, in_gap = 0, ran = false;
      }
      const double edge = il::Edge{}.value(turns::decoders_step_ms((size_t)n, 0, 0));
      r.worst = std::max(r.worst, spent + edge), r.most_in_gap = std::max(r.most_in_gap, in_gap);
      for (const double f : r.first) r.all = std::max(r.all, f);
      return r;
    };
    const std::vector<int> b4{8000, 15300, 22700, 30000}, b8{8000, 11100, 14300, 17400, 20600, 23700, 26900, 30000};
    for (const auto* rows : {&b4, &b8}) {
      const Burst r = burst_run(sb, *rows, 4);
      bool read = true, ordered = true;
      for (size_t i = 0; i < rows->size(); ++i) read = read && r.first[i] >= 0, ordered = ordered && (i == 0 || r.first[i] > r.first[i - 1]);
      std::printf("     a burst of %zu beside 4 decoders: the decoders' longest silence %.0f ms, the last first token %.1f s\n", rows->size(), r.worst, r.all / 1e3);
      check(r.worst <= sb.gap_ms + 0.5, ("red: a burst of " + std::to_string(rows->size()) + " beside four decoders: every gap's silence is at most the gap (longest " +
                                         std::to_string((int)r.worst) + " ms; the RED build models the rule before without its forced step)").c_str());
      check(read && ordered, "and every prompt is read, the first tokens in the order of the prompts' sizes");
    }
    {
      const Burst r = burst_run(sb, {30000, 22700, 15300, 8000}, 4);
      std::printf("     b4 largest first: first tokens %.1f %.1f %.1f %.1f s\n", r.first[0] / 1e3, r.first[1] / 1e3, r.first[2] / 1e3, r.first[3] / 1e3);
      check(r.first[3] < r.first[2] && r.first[2] < r.first[1] && r.first[1] < r.first[0], "red: b4 arriving largest first: the 8K prompt's first token comes first");
    }
    {
      const Burst r = burst_run(sb, std::vector<int>(32, 250), 1);
      bool all = true;
      for (const double f : r.first) all = all && f >= 0;
      std::printf("     32 prompts of 250 rows beside one decoder: %d at most in a gap, the last first token %.1f s, the longest silence %.0f ms\n", r.most_in_gap,
                  r.all / 1e3, r.worst);
      check(r.most_in_gap >= 2, "a batch forming: at least two prompts are read in one gap while the edge allows");
      check(r.worst <= sb.gap_ms + 0.5 && all && r.all <= 16000.0,
            ("red: 32 prompts of 250 rows: every gap's silence at most the gap (longest " + std::to_string((int)r.worst) +
             " ms; a 250-row prompt left whole after the gap's units waits for the decoders when it no longer fits), and all 32 joined within 16 s")
                .c_str());
    }
    {
      std::vector<il::BurstCand> v{{30000, 0, 0, false}};
      int passed_it = 0;
      bool picked_long = false;
      for (int k = 1; k <= 40 && !picked_long; ++k) {
        v.push_back({2000, k, 0, false});
        const int i = il::burst_pick(v);
        if (i == 0) picked_long = true;
        else ++passed_it, il::burst_passed(v, i), v[i].rows_left = 0;
      }
      check(picked_long && passed_it <= il::kBurstPassed, ("a 30,000-row prompt is read after at most 8 smaller arrivals passed it (shortest first starves nothing: " + std::to_string(passed_it) + ")").c_str());
    }
    check(il::burst_pick({{100, 0, 0, true}, {100, 1, 0, true}, {100, 2, 0, true}, {50, 3, 0, false}}) != 3,
          "an unbegun prompt waits while three are begun (each holds a line)");
    eq(il::burst_unit(sb, c0, 0, 20000, true, 480.0, 0.0, false).rows, 1024, "red: 1,024 rows with nothing spent");
    eq(il::burst_unit(sb, c0, 0, 20000, true, 480.0, 1.0, true).rows, 0, "red: and none once a unit of the budget ran in this gap");
    eq(il::burst_unit(sb, c0, 0, 20000, true, 480.0, 3.0, false).rows, 1024, "red: an edge of 480 ms, 3 ms spent, nothing budgeted since the run: 1,024 rows");
    check(il::short_turn_whole(false, 3.0) && !il::short_turn_whole(true, 3.0),
          "red: a turn too short to cut is read whole where no piece fits when nothing of the budget ran, 3 ms spent or not; not once one did");
    {
      const double e1 = il::Edge{}.value(25.77);
      eq(il::burst_unit(sb, c0, 8192, 12288, true, e1, 0.0, false).rows, 1024, "red: 4,096 rows left of a CED prompt beside one decoder: 1,024 now (with its replay 606 ms) ...");
      const il::Unit l = il::burst_unit(sb, c0, 9216, 12288, true, e1, 0.0, false);
      check(l.rows == 3072 && l.last, "... and 3,072 as its last unit, with the replay");
    }
    check(!il::decode_now(2, true, true, 500.0, 2000.0) && il::decode_now(2, false, true, 500.0, 2000.0), "red: value 2: a member waits while the burst is read, an earlier decoder does not");
    check(il::decode_now(2, true, true, 2000.0, 2000.0) && il::decode_now(2, true, false, 10.0, 2000.0), "a member joins at the turn bound, and every one once the burst is read");
    check(il::decode_now(1, true, true, 10.0, 2000.0) && il::decode_now(0, true, true, 10.0, 2000.0), "values 0 and 1: everyone decodes");
    {
      const il::BurstReader text{true, true, false, false}, image_waits{true, true, true, false}, unbegun{true, false, false, true}, stuck{true, false, false, false};
      check(il::burst_reads(text) && il::burst_reads(unbegun), "a brief reader that reads, and one that can begin, are a burst");
      check(!il::burst_reads(image_waits), "red: a begun image reader whose pixels are not here is no burst: false [true]");
      check(!il::burst_reads(stuck), "red: nor is a queued prompt no line or memory is free for: false [true]");
      check(!il::burst_reads({false, true, false, false}), "a long prompt is never one");
      int tokens = 0;
      for (double t = 0, last = 0; t < 1500.0; t += 25.0)
        if (il::decode_now(2, true, il::burst_reads(image_waits), t - last, 2000.0)) ++tokens, last = t;
      eq(tokens, 60, "red: the text prompt's session decodes at every step of the image reader's wait: 60 tokens [0]");
      il::State s;
      s.decoders = s.reader = s.pending = true;
      int empty = 0;
      for (int pass = 0; pass < 1000 && il::next(s) == il::Next::Decode; ++pass)
        if (!il::decode_now(2, true, il::hold_members(true, s), 0.0, 2000.0)) ++empty;
      eq(empty, 0, "red: no reader reads and only a member is left: no pass of 1,000 takes nobody [1000]");
      s.pending = false, s.owed_ms = 100;
      check(il::hold_members(true, s), "a reader reads: the members wait out the decoders' window, as before");
    }
    {
      std::vector<il::Decoder> parked{{10.0, false}, {10.2, false}};
      near(il::spent_since_ms(20.0, parked), 0.0, "every decoder parked: nothing spent (a run with no flight cannot reset the count)");
      check(il::burst_unit(sb, c0, 0, 2000, true, e4, il::spent_since_ms(20.0, parked), false).rows > 0, "and the reader reads on");
      std::vector<il::Decoder> one{{10.0, false}, {19.7, true}};
      near(il::spent_since_ms(20.0, one), 300.0, "red: one that can run, its last token 0.3 s ago, beside one parked 10 s ago: 300 ms");
      near(il::spent_since_ms(20.0, {}), 0.0, "nobody decoding: 0");
    }
    {
      const double e = e4, spent = c0.piece_ms(2000) + c0.last_extra_ms();
      const int R = il::piece_rows(sb, c0, e, true);
      const bool first = il::decoders_first(1, false, true, spent);
      const double silence = first ? c0.piece_ms(R) + e : spent + c0.piece_ms(R) + e;
      check(first && silence <= sb.gap_ms + 0.5, ("red: a long prompt's piece after a burst's whole read in one gap waits for the decoders' run (its silence " +
                                                   std::to_string((int)silence) + " ms)").c_str());
      check(!il::decoders_first(1, true, true, spent) && !il::decoders_first(0, false, true, spent), "the budget's own units, and value 0: no extra run");
      check(!il::decoders_first(1, false, false, 5.0), "red: a long prompt's piece right after a decode run (5 ms spent, nothing budgeted since) reads at once");
    }
    {
      const double e = e4, step = e4 / 2.5;
      int long_left = 60000, pieces = 0, passes = 0;
      std::vector<int> burst{2000, 3000, 2500};
      size_t bi = 0;
      bool ran = false;
      double spent = 3.0, worst = 0;
      while ((long_left > 0 || bi < burst.size()) && ++passes < 2000) {
        if (bi < burst.size()) {
          const il::Unit u = il::burst_unit(sb, c0, 0, burst[bi], true, e, spent, ran);
          if (u.rows > 0) {
            spent += c0.piece_ms(u.rows) + (u.last ? c0.last_extra_ms() : 0.0), ran = true;
            if (u.last) ++bi;
            continue;
          }
        } else if (!il::decoders_first(1, false, ran, spent)) {
          const int R = std::min(long_left, il::piece_rows(sb, c0, e, true));
          spent += c0.piece_ms(R), long_left -= R, ++pieces;
        }
        worst = std::max(worst, spent + e);
        spent = 3.0, ran = false;
        (void)step;
      }
      check(long_left == 0 && bi == burst.size(), ("red: a long prompt beside a burst is read (" + std::to_string(pieces) + " pieces in " + std::to_string(passes) +
                                                    " passes; the burst read), not held behind decode runs").c_str());
      check(worst <= sb.gap_ms + 3.5, ("red: and every gap's silence is the gap's (longest " + std::to_string((int)worst) + " ms)").c_str());
    }
    {
      std::vector<il::BurstCand> v{{900000, 0, 0, false}};
      int passed_it = 0;
      bool begun_long = false;
      for (int k = 1; k <= 40 && !begun_long; ++k) {
        v.push_back({40000, k, 0, false});
        const int i = il::burst_pick(v);
        if (i == 0) begun_long = true;
        else ++passed_it, il::burst_passed(v, i), v[i].rows_left = 0;
      }
      check(begun_long && passed_it <= il::kBurstPassed, ("a 900,000-row long prompt begins after at most 8 shorter long prompts began past it (" +
                                                           std::to_string(passed_it) + ")").c_str());
    }
    {
      const std::vector<il::Decoder> d{{8.5, false}, {11.0, true}, {11.02, true}};
      near(il::oldest_tok(d), 11.0, "the oldest last token is the runnable sessions' (11.0 s), not the held member's (8.5 s)");
      near(il::edge_silence_ms(true, 11.05, 11.04, il::oldest_tok(d)), 50.0, "red: so a unit's silence is the edge (50 ms) against the runnable sessions, not the member's wait");
    }
    check(il::third_reader(true, false, true) && !il::third_reader(true, true, true), "red: with the budget a brief third begins beside a brief second (not beside a third)");
    check(!il::third_reader(true, false, false) && il::third_reader(false, false, false), "without it, as before: only beside a second that is not brief");
    {
      const il::Settings s0;
      check(s0.burst_gap == 0, "a Settings no start has read holds the burst rule before (the engine's default is set at its start: start_controls)");
      const double rd = il::whole_read_ms(c0, 20000, true, false, c0.last_extra_ms());
      check(il::read_whole_now(s0, c0, 20000, false, rd, e4, e4 / 2.5, true, c0.last_extra_ms()), "value 0: a 20,000-row prompt in a burst is read whole (the rule before)");
      check(!il::read_whole_now(sb, c0, 20000, false, rd, e4, e4 / 2.5, true, c0.last_extra_ms()), "red: value 1: it is not: the gap's budget decides");
    }
  }
  {
    il::Edge e;
    e.ms = 30.0;
    near(e.value(143.0), 143.0, "today: a full step is charged (143 ms)");
    const il::Edge none;
    near(none.value(143.0), 357.5, "today before any unit: 2.5 steps (357.5 ms)");
    near(none.ms + none.margin(), 0.0, "before any unit: nothing beyond the first step's price");
    near(il::edge_silence_ms(false, 10.300, 10.000, 9.857), 300.0, "today: against the last token any session sent (300 ms)");
    near(il::edge_silence_ms(true, 10.300, 10.000, 9.857), 443.0, "red: measured: against the oldest last token of the sessions in the turns (300 + 143 ms)");
    il::Edge m;
    m.ms = 30.0;
    for (const double x : {12.0, 0.0, 3.0, 5.0, 7.0, 9.0, 10.0, 11.0}) m.add_overrun(x);
    near(m.margin(), 12.0, "red: eight units with overruns of 0 to 12 ms: the margin is 12 ms");
    m.add_overrun(0.0);
    near(m.margin(), 11.0, "red: a ninth with 0 drops the oldest (12): it is 11 ms");
    il::Edge o;
    o.observe(200.0, 160.0);
    o.observe(250.0, 160.0);
    near(o.margin(), 50.0, "a unit whose edge passes the mean is an overrun of the difference");
    il::Edge z;
    z.observe(160.0, 160.0), z.observe(170.0, 160.0);
    near(z.ms, 2.0, "red: a mean of nothing is a mean: the next one counts a fifth");
    near(z.margin(), 10.0, "red: and is an overrun");
    {
      il::Settings s16;
      const il::Cost c0;
      il::Edge m16;
      m16.ms = 40.0;
      m16.add_overrun(10.0);
      eq(il::fit_rows(s16, c0, m16.value(143.0), false), 4096, "today at 16 decoders: 600 - 143 leaves a piece of 4,096 rows");
      eq(il::fit_rows(s16, c0, 52.0, false), 5120, "red: an edge of 52 ms: a piece of 5,120 rows");
    }
    eq(il::window_steps(48.0, 22.0, 48.0), 2, "red: a window of one step (48 ms; first step 22, step 48): 2 steps");
    eq(il::window_steps(302.0, 22.0, 60.0), 6, "red: a share window of 302 ms (first 22, step 60): 6 steps");
    eq(il::window_steps(0.0, 22.0, 48.0), 0, "no window: 0 (the path before)");
    eq(il::window_steps(1.0, 22.0, 48.0), 2, "red: never 1");
    eq(il::window_steps(48.0, 40.0, 48.0, true), 1, "red: from kept rows a window of one step is one");
    eq(il::window_steps(60.0, 40.0, 48.0, true), 2, "a longer one takes what fits");
    eq(il::run_steps(48.0, 22.0, 48.0, false), 4, "a window of one step ended by the pause word: 4 steps (the measured minimum)");
    eq(il::run_steps(48.0, 22.0, 48.0, true), 2, "red: counted: 2 steps");
    eq(il::run_count(6, 3), 3, "the turn rule's 3 against a window's 6: 3");
    eq(il::run_count(2, 9), 2, "red: a window's 2 against the turn rule's 9: 2");
    eq(il::run_count(2, 1), 1, "a forced step (1) stays 1");
    eq(il::run_count(0, 5), 5, "no window: the turn rule's");
    check(turns::ends_paused(false, true) && !turns::ends_paused(false, false) && turns::ends_paused(true, false),
          "red: a window's count ends labelled as a pause, the turn rule's count as a turn's end (with the turn rule both re-enter by their gap)");
    check(turns::solo_may_launch(1, 2, false) && !turns::solo_may_launch(2, 2, false) && turns::solo_may_launch(5, 0, false),
          "red: a lone run with a count of 2 launches the given step and one verify step, no third; with no count, as today");
    check(!turns::solo_may_launch(1, 0, true) && !turns::solo_may_launch(1, 9, true), "a paused lone run launches nothing more, with a count or without");
    {  // a bookmark's keys against what a queued step writes, place by place in a ring of 256
      int bad = 0, without = 0, kept = 0;
      for (const int reach : {7, 8, 63, 127})
        for (int rows = 1; rows <= reach + 1; ++rows)
          for (int next = 1001; next <= 1000 + rows + 1; ++next)  // the bookmarks the step at 1000 can pass, and the one behind them
            for (int F = next - 1; F < 1000 + rows; ++F) {        // it passes `next` when its last accepted row is F
              bool hit = false;
              for (int r = F + 1; r <= F + 1 + reach; ++r) hit = hit || (r - 256 >= next - 128 && r - 256 < next);
              const bool may = turns::solo_ahead_keeps_window(1000, rows, reach, next);
              bad += may && hit, without += hit, kept += may;
            }
      check(bad == 0 && without > 0 && kept > 0, "no step is queued that would write over the keys of a bookmark still to be made; without the rule some are");
      check(turns::solo_ahead_keeps_window(1000, 64, 63, 1001) && turns::solo_ahead_keeps_window(1000, 1, 127, 1001) && !turns::solo_ahead_keeps_window(1000, 8, 127, 1001) &&
                turns::solo_ahead_keeps_window(1000, 128, 127, INT32_MAX),
            "steps of 64 rows never wait for a bookmark, steps of 128 only near one");
    // the second set of prompt buffers: who begins on it, and who leaves it when another reader's pass is paused there
    check(turns::begins_on_set(true, 8193, 8192, 3584, true, 0, false, false) == 1 && turns::begins_on_set(true, 3584, 8192, 3584, true, 0, true, false) == 1 &&
              turns::begins_on_set(true, 3583, 8192, 3584, true, 0, true, false) == 0 && turns::begins_on_set(false, 30000, 8192, 3584, true, 0, false, false) == 0,
          "begins_on_set: from the pair's rows on, while the set is there");
    check(turns::begins_on_set(true, 5000, 8192, 3584, true, 100000, true, false) == 0 && turns::begins_on_set(true, 20000, 8192, 3584, true, 100000, true, false) == 0 &&
              turns::begins_on_set(true, 20000, 8192, 3584, true, 100000, false, false) == 1 && turns::begins_on_set(true, 20000, 8192, 3584, false, 100000, true, false) == 1,
          "begins_on_set: a brief reader stays off a set that a long prompt may pause in");
    check(turns::begins_on_set(true, 20000, 8192, 3584, true, 0, true, false) == 1, "begins_on_set: a short prompt on the set keeps nobody off it");
    check(turns::begins_on_set(true, 15617, 8192, 3584, true, 5500, true, false) == 1, "red: begins_on_set: goes after a prompt with fewer rows left");
    check(turns::begins_on_set(true, 30000, 8192, 3584, true, 9000, true, true) == 0, "red: begins_on_set: read whole or third: not on the paused pass's set");
    check(turns::begins_on_set(true, 30000, 8192, 3584, true, 0, true, true) == 1, "begins_on_set: read whole with nobody on the set: the set");
    check(turns::whole_on_standing(1, true) && !turns::whole_on_standing(1, false) && !turns::whole_on_standing(0, true), "red: a whole read leaves the set another's pass is paused in");
    check(turns::begins_on_set(true, 15617, 8192, 3584, true, 15618, true, false) == 0, "begins_on_set: it goes before the one on the set: the standing set, at once");
    check(turns::leaves_second_set(true, 0, 5000, 8192) && !turns::leaves_second_set(true, 0, 8193, 8192) && !turns::leaves_second_set(true, 4096, 5000, 8192) &&
              !turns::leaves_second_set(false, 0, 5000, 8192),
          "leaves_second_set: behind another's paused pass, when the rest fits the standing set and no pass of its own is paused");
    }
    check(!turns::solo_feeds_last(true) && turns::solo_feeds_last(false), "red: its end by the count feeds no last token; a stop id, the length or the word still do");
    {
      const il::Settings s0;
      check(!s0.edge_measured && !s0.window_counted, "a Settings no start has read: neither bit (the engine's default, both, is set at its start)");
    }
  }
  {
    const il::Settings sd;
    const il::Cost c0;
    bool st = true;
    int changes = 0;
    for (int i = 0; i < 20; ++i) {
      const bool now = il::gap_state(st, sd, c0, i % 2 ? 432.0 : 428.0);
      changes += now != st, st = now;
    }
    check(changes == 1, ("red: an edge moving around the threshold changes the line's state once, not every piece (" + std::to_string(changes) + " changes)").c_str());
    check(il::gap_state(false, sd, c0, 390.0), "it leaves the state once a piece fits with 5 % of the gap to spare (390 ms)");
    check(il::control_taken("DSGB10_BURST_GAP", "1") && il::control_taken("DSGB10_BURST_GAP", "2") && !il::control_taken("DSGB10_BURST_GAP", "3") &&
              !il::control_taken("DSGB10_BURST_GAP", "on") && !il::control_taken("DSGB10_RUN_EDGE", "4") && il::control_taken("DSGB10_RUN_EDGE", "3") &&
              !il::control_taken("DSGB10_BURST_GAP", "1x"),
          "a control's value it does not take is named (the start prints it, and the default runs)");
    {
      il::Settings d;
      il::start_controls(d, nullptr, nullptr);
      std::printf("     unset: burst_gap %d, edge_measured %d, window_counted %d\n", d.burst_gap, (int)d.edge_measured, (int)d.window_counted);
      check(d.burst_gap == 1 && d.edge_measured && d.window_counted, "red: unset, the engine runs DSGB10_BURST_GAP=1 and DSGB10_RUN_EDGE=3 (both bits) [2; before: 0, neither]");
      il::Settings z;
      il::start_controls(z, "0", "0");
      check(z.burst_gap == 0 && !z.edge_measured && !z.window_counted, "0 still selects the rules before: the burst rule, neither bit");
      il::Settings o;
      il::start_controls(o, "2", "2");
      check(o.burst_gap == 2 && !o.edge_measured && o.window_counted, "a value it takes is that value: 2, and bit 2 alone");
      il::Settings b;
      il::start_controls(b, "on", "4");
      std::printf("     a value it does not take: burst_gap %d, edge_measured %d, window_counted %d\n", b.burst_gap, (int)b.edge_measured, (int)b.window_counted);
      check(b.burst_gap == 1 && b.edge_measured && b.window_counted, "red: a value it does not take runs the default: 1 and 3 [2; before: 0, neither]");
    }
  }
  {  // a prompt's pass in slices of layers
    il::SliceCost c;  // a layer, the start, the end
    near(c.layers_ms(32768, 2), 212.0, "a layer costs by its rows");
    eq(il::slice_cut(c, 32768, 0, false, 450.0), 3, "a pass's first slice: the layers the gap leaves beside its start");
    eq(il::slice_cut(c, 32768, 5, false, 450.0), 9, "a later one: four layers of 106 ms in 450 ms");
    eq(il::slice_cut(c, 32768, 17, false, 450.0), 0, "the rest of the pass fits: it runs to its end");
    {  // four prompts of 6 passes at once, the second reader begun after the front's first pass: they end one after the other, the front one first
      int left[4] = {6, 6, 6, 6}, order[4], n = 0, front = 0, push = -1;
      for (int t = 0; t < 24; ++t) {
        int& l = push >= 0 && il::second_first(left[push], left[front]) ? left[push] : left[front];
        if (--l == 0) {
          const int who = &l == &left[front] ? front : push;
          order[n++] = who;
          if (who == front) front = push;
          push = -1;
        }
        if (push < 0)
          for (int k = 0; k < 4; ++k)
            if (left[k] == 6 && k != front) { push = k; break; }
      }
      check(n == 4 && order[0] == 0 && order[1] == 1 && order[2] == 2 && order[3] == 3, "long prompts of one length end in the order they came");
      check(il::second_first(4, 5) && !il::second_first(5, 5) && !il::second_first(6, 5), "the one with fewer rows left first, the front one when level");
    }
    // a chunk read in two parts, 20 layers each
    const il::Part big{16384, 0, 40}, small{890, 20, 40}, one{15461};
    eq(il::next_cut(c, one, 0, true, 380.0, false), il::slice_cut(c, 15461, 0, true, 380.0), "a chunk of one part: as slice_cut");
    eq(il::next_cut(c, big, 18, true, 5000.0, false), 20, "red: the first part ends at its own end, whatever the gap leaves");
    eq(il::next_cut(c, small, 20, true, 400.0, false), 0, "the second part is priced by its own rows");
    eq(il::next_cut(c, big, 10, true, 400.0, true), 12, "beside runs with slices: about 110 ms");
    eq(il::next_cut(c, big, 19, true, 400.0, true), 20, "red: and no further than the part's end");
    eq(il::next_cut(c, small, 20, true, 400.0, true), 34, "the second part: 14 of its cheap layers at once, about 110 ms");
    eq(il::next_cut(c, small, 39, true, 400.0, true), 0, "its last layer: to the chunk's end");
    eq(il::weave_end(big, true), 20, "red: a run's slices end at the first part's end");
    eq(il::weave_end(small, true), 39, "the prompt's last layer is left for between runs");
    eq(il::weave_end(small, false), 40, "of a chunk that is not the last none is");
    eq(il::weave_end(one, true), 19, "one part, the prompt's last chunk");
    {  // the edge of a silence with several reads in it
      enum { kPiece, kEnd, kWhole };  // a piece that goes on, one that ends it, a whole read
      const std::pair<const char*, std::vector<int>> cases[] = {{"two pieces", {kPiece, kPiece}}, {"two short prompts", {kEnd, kEnd}}, {"one short prompt", {kEnd}}, {"a piece, then an admission", {kPiece, kWhole}}, {"an admission, then a piece", {kWhole, kPiece}}};
      for (const auto& [name, reads] : cases) {
        il::Edge e;
        il::Silence q;
        double t = 1.0, sil = 0, in_reads = 0;
        int learned = 0;
        q.token(t, true, true, &sil, &in_reads);
        for (int i = 0; i < 40; ++i) {
          const double tok = t;
          const auto token = [&](bool run) {
            if (q.token(t, run, true, &sil, &in_reads)) e.observe(sil, in_reads + 75.0), ++learned;
          };
          t += 0.005;
          for (const int r : reads) {
            if (r == kWhole) q.begin(t);
            t += 0.200;
            if (r != kWhole) q.read(t, 200.0, tok);
            if (r != kPiece) t += 0.0005, token(false);
          }
          t += 0.075, token(true);
        }
        char what[160];
        std::snprintf(what, sizeof what, "red: %s in one silence: %.0f ms beyond the reads and a first step of 75, 5 to find", name, e.ms + e.margin());
        check(learned == 40 && e.ms + e.margin() >= 3.0 && e.ms + e.margin() <= 8.0, what);
      }
      {  // after an idle spell: a newcomer, then a short prompt
        il::Edge e;
        il::Silence q;
        double sil = 0, in_reads = 0;
        q.token(1.0, true, true, &sil, &in_reads);
        q.token(601.0, false, true, &sil, &in_reads);
        q.read(601.2, 199.0, 601.0);
        check(q.token(601.28, true, true, &sil, &in_reads) && std::fabs(sil - 280.0) < 1.0 && std::fabs(in_reads - 199.0) < 2.0, "red: a silence begins with the token of the oldest that waits, not before an idle spell");
        q.read(700.0, 100.0, 0.0);
        check(!q.token(700.1, true, true, &sil, &in_reads), "red: with nobody waiting there is no silence to learn from");
      }
      il::Silence q;
      double sil = 0, in_reads = 0;
      q.token(5.0, true, true, &sil, &in_reads), q.begin(5.01);
      check(std::fabs(q.spent_ms(5.26) - 250.0) < 1e-6, "the time since an admission counts against the next piece");
      q.token(5.3, true, true, &sil, &in_reads);
      check(q.spent_ms(5.4) == 0.0, "and is forgotten with the run's first token");
    }
    {  // a layer's cost learned from the silence before a step (fails with -DPICO_WOVEN_V1)
      const auto run_of = [](il::SliceCost& c, int rows, int span, int steps, double layer, double own, double first, double plan, double dear = 0) {  // dear: the layers before a run's third step
        il::Woven o{il::weave_rate(c, rows, 10, plan, 600.0), span, plan};
        double worst = 0;
        for (int k = 0; k < steps; ++k) {
          const int l = k ? std::min(il::weave_layers(o.rate, k), span) - std::min(il::weave_layers(o.rate, k - 1), span) : 0;
          const double silence = l * (dear > 0 && k == 2 ? dear : layer) + (k ? own : first);
          worst = std::max(worst, silence), o.step(silence);
        }
        il::observe_woven(c, rows, o);
        return worst;
      };
      for (const auto& [rows, layer] : {std::pair{32768, 105.0}, {15461, 48.0}}) {
        il::SliceCost w;
        double worst = 0;
        for (int i = 0; i < 60; ++i) {
          const double ms = run_of(w, rows, i % 3 == 1 ? 4 : 19, i % 3 == 2 ? 2 : 4, layer, 45.0, 60.0, 70.0);
          if (i >= 12) worst = std::max(worst, ms);
        }
        char what[160];
        std::snprintf(what, sizeof what, "red: %d rows in slices: silence %.0f ms, within the gap (layer %.1f, learned %.1f)", rows, worst, layer * 16384 / rows, w.woven_ms > 0 ? w.woven_ms : w.layer_ms);
        check(worst <= 600.0, what);
        check(w.woven_ms >= 0.9 * layer * 16384 / rows && w.woven_ms <= 1.1 * layer * 16384 / rows, "red: and the layer's cost is the one there is");
      }
      {  // one step of each run is dearer
        il::SliceCost d;
        double worst = 0;
        for (int i = 0; i < 40; ++i) {
          const double ms = run_of(d, 32768, 19, 4, 88.0, 45.0, 60.0, 70.0, 130.0);
          if (i >= 12) worst = std::max(worst, ms);
        }
        char what[160];
        std::snprintf(what, sizeof what, "red: the dearest step of a run counts: silence %.0f ms (learned %.1f)", worst, d.woven_ms);
        check(worst <= 600.0 && d.woven_ms >= 0.9 * 65.0 - 6.5, what);
        il::Woven o{1024 * 5, 20, 45.0, true}, open{1024 * 5, 20, 45.0};
        for (const double s : {60.0, 545.0, 545.0, 545.0, 1045.0}) o.step(s), open.step(s);
        check(std::fabs(o.ms - 100.0) < 0.1 && open.ms > 150.0, "red: the wait for a part's end is not a layer's time");
        il::SliceCost told;
        told.woven_ms = told.layer_ms;
        const auto silence = [&](double step, int groups) { return il::weave_layers(il::weave_rate(told, 32768, 10, step, 600.0, groups), 1) * told.layers_ms(32768, 1) + step; };
        const auto layers = [&](const il::SliceCost& c, bool shut) { return il::weave_layers(il::weave_rate(c, 16384, 10, 75.0, 600.0, 1, shut), 1); };
        check(layers(told, true) * told.layer_ms + told.start_ms + 75.0 <= 600.0 && layers(told, false) > layers(told, true), "red: a part that ends inside the run: the next one's start counts");
        check(layers(il::SliceCost{}, false) * 1.25 * told.layer_ms + 75.0 <= 600.0 && layers(il::SliceCost{}, false) < layers(told, false), "red: before a run has told, a layer inside one is reckoned dearer");
        {  // the first runs after a start
          il::SliceCost n;
          n.layer_ms = 45.0;
          double worst = 0;
          for (int i = 0; i < 6; ++i) worst = std::max(worst, run_of(n, 16384, 19, 3, 56.0, 75.0, 90.0, 75.0));
          char what[160];
          std::snprintf(what, sizeof what, "red: the first runs after a start: silence %.0f ms, within the gap", worst);
          check(worst <= 600.0, what);
        }
        check(silence(200.0, 1) <= 600.0, "a long step counts itself");
        {  // steps longer than planned keep the gap
          int over = 0, planned = 0;
          for (double step = 20.0; step <= 200.0; step += 1.0)
            for (double layer = 40.0; layer <= 72.0; layer += 0.5) {
              il::SliceCost m;
              m.woven_ms = layer;
              const int l = il::weave_layers(il::weave_rate(m, 32768, 10, step, 600.0), 1);
              if (l > 1) ++planned, over += l * 2 * layer + step + 42.0 > 600.0;
            }
          char what[160];
          std::snprintf(what, sizeof what, "red: the margin covers a step longer than planned (%d of %d plans do not)", over, planned);
          check(planned > 5000 && over == 0, what);
        }
        check(silence(75.0, 1) > 480.0 && silence(75.0, 1) <= 600.0, "red: sixteen replies: the gap is used");
        check(2 * silence(75.0, 2) <= 600.0, "two groups of replies wait for each other's step and slice");
      }
      {  // a step whose time holds more than the step
        il::StepClock c;
        c.at = 1.0;
        const double a = c.step(1.030, 1.031);
        c.skip = true;
        const double b = c.step(1.160, 1.161), d = c.step(1.192, 1.193);
#ifndef PICO_LAUNCH_CLOCK
        check(std::fabs(a - 30.0) < 1e-6 && std::fabs(b - 30.0) < 1e-6 && std::fabs(d - 32.0) < 1e-6, "a skipped step is told as the one before it, the next from its own start");
#else
        (void)a, (void)b, (void)d;
#endif
      }
      {  // the launch waits while more than 7 layers are queued
        const auto layer_ms = [](int rows) { return 2.9 + 2.905e-3 * rows; };
        struct Seen {
          double worst = 0, first = 0;  // the longest silence; the first step as the run counts it
        };
        const auto run = [&](il::SliceCost& c, int rows, int span, double step, double plan) {
          const int rate = il::weave_rate(c, rows, 10, plan, 600.0), steps = il::weave_steps(rate, span) + 1;
          il::Woven o{rate, span, plan};
          il::StepClock clock;
          Seen r;
          double read = 1e-3 * step;
          for (int k = 0; k < steps; ++k) {
            const auto at = [&](int j) { return std::min(il::weave_layers(rate, j), span); };
            const int next = k + 1 < steps ? at(k + 1) - at(k) : 0;
            const double ms = clock.step(read, read + 1e-3 * std::max(0, next - 7) * layer_ms(rows));
            o.step(ms);
            if (k == 0) r.first = ms;
            const double silence = next * layer_ms(rows) + step;
            if (k + 1 < steps) r.worst = std::max(r.worst, silence), read += 1e-3 * silence;
          }
          il::observe_woven(c, rows, o);
          return r;
        };
        for (const int rows : {8300, 11725, 13249, 15342}) {
          il::SliceCost m;
          Seen worst;
          for (int i = 0; i < 40; ++i) {
            const Seen r = run(m, rows, 17, 75.0, i % 2 ? 90.0 : 75.0);
            if (i >= 12) worst.worst = std::max(worst.worst, r.worst), worst.first = std::max(worst.first, r.first);
          }
          char what[200];
          std::snprintf(what, sizeof what, "red: %d rows beside replies: silence %.0f ms, within the gap (a layer %.0f ms, learned %.0f)", rows, worst.worst, layer_ms(rows), m.woven_ms * rows / 16384);
          check(worst.worst <= 600.0, what);
          std::snprintf(what, sizeof what, "red: %d rows: the run's first step %.0f ms, without the wait for the launch behind it", rows, worst.first);
          check(worst.first <= 76.0, what);
        }
        {  // small prompts, all in one silence, then a larger one
          il::SliceCost m;
          double worst = 0;
          for (int i = 0; i < 36; ++i) {
            const Seen r = run(m, i % 6 < 5 ? 8300 + 100 * (i % 6) : 15342, 17, 75.0, 75.0);
            if (i % 6 == 5) worst = std::max(worst, r.worst);
          }
          char what[200];
          std::snprintf(what, sizeof what, "red: a prompt of 15,342 rows behind five of 8,500: silence %.0f ms", worst);
          check(worst <= 600.0, what);
        }
        {  // a prompt's last layers, few before one step
          for (const int rows : {8500, 11725, 13249, 15342}) {
            il::SliceCost m;
            for (int i = 0; i < 60; ++i) run(m, rows, 17, i % 2 ? 80.0 : 92.0, 60.0);
            const double learned = m.woven_ms * rows / 16384;
            char what[200];
            std::snprintf(what, sizeof what, "red: %d rows, steps 20 to 32 ms over the plan: a layer %.1f ms, learned %.1f", rows, layer_ms(rows), learned);
            check(learned <= 1.15 * layer_ms(rows) && learned >= layer_ms(rows), what);
          }
        }
        {  // prompts of all sizes in turn
          il::SliceCost m;
          int n = 0, over = 0;
          double worst = 0;
          uint32_t x = 1;
          const auto pick = [&](int lo, int hi) { return x = x * 1664525u + 1013904223u, lo + (int)((x >> 8) % (uint32_t)(hi - lo + 1)); };
          for (int i = 0; i < 4000; ++i) {
            const int rows = pick(0, 3) ? pick(8192, 16384) : pick(16385, 32768), step = pick(45, 110);
            const Seen r = run(m, rows, 17, step, step + pick(-15, 15));
            if (i >= 12) ++n, over += r.worst > 600.0, worst = std::max(worst, r.worst);
          }
          char what[200];
          std::snprintf(what, sizeof what, "red: prompts of 8K to 32K rows in turn: %d of %d over the gap, the longest %.0f ms", over, n, worst);
          check(over == 0, what);
        }
      }
      il::SliceCost w;
      for (int i = 0; i < 40; ++i) run_of(w, 32768, 19, 4, 150.0, 45.0, 60.0, 45.0);
      check(std::fabs(w.woven_ms - 75.0) < 0.5 && w.layer_ms == il::SliceCost{}.layer_ms, "a layer's cost in a run is kept beside the one of the slices between runs");
      const double before = w.woven_ms;
      run_of(w, 890, 19, 4, 500.0, 45.0, 60.0, 45.0), il::observe_woven(w, 16384, il::Woven{1024, 19, 45.0});
      check(w.woven_ms == before, "a part of 890 rows teaches nothing, nor does a run without a layer");
      il::Woven stall{1024, 19, 45.0};
      stall.step(60.0), stall.step(60000.0), il::observe_woven(w, 16384, stall);
      check(w.woven_ms <= 1.6 * before, "one stall does not turn it");
      for (int i = 0; i < 40; ++i) run_of(w, 32768, 19, 4, 100.0, 45.0, 60.0, 45.0);
      check(std::fabs(w.woven_ms - 50.0) < 1.0, "and it comes down again");
    }
    eq(il::next_cut(il::SliceCost{}, {15461}, 4, true, 60.0, true), 5, "a short slice too ends where the room does");
    // a paused chunk counts by its layers
    eq(il::rows_left(17274, 0, 0, 0, 0, 0), 17274, "nothing begun: all of it");
    eq(il::rows_left(17274, 0, 17274, 16384, 0, 10), 17274 - 8192, "red: ten of twenty layers: half of the part is read");
    eq(il::rows_left(17274, 0, 17274, 890, 20, 30), 445, "red: the second part, half read: its other half is left");
    eq(il::rows_left(100000, 32768, 32768, 32768, 0, 5), 100000 - 32768 - 8192, "red: a later chunk: the chunks before it and its own layers");
    check(!il::second_first(15617, il::rows_left(17274, 0, 17274, 16384, 0, 10)), "red: a half read prompt of 17,274 is not overtaken by a new one of 15,617");
    check(il::second_first(4000, il::rows_left(131072, 0, 32768, 32768, 0, 10)), "a short one still goes before a long one");
    eq(il::slice_cut(c, 32768, 17, true, 380.0), 19, "the prompt's end counts: the replay and the head do not fit behind three layers");
    eq(il::slice_cut(c, 32768, 5, false, 10.0), 6, "one layer at least");
    eq(il::slice_layers(c, 32768, il::kSliceMs), 1, "a slice between two runs that carry slices: one layer of 32,768 rows");
    eq(il::slice_layers(c, 8192, il::kSliceMs), 4, "four of 8,192");
    il::SliceCost cw = c;
    cw.woven_ms = cw.layer_ms;
    const int r = il::weave_rate(cw, 32768, 40, 60.0, 600.0);
    check(std::fabs(r / 1024.0 * c.layers_ms(32768, 1) / 60.0 - 1.5) < 0.01, "layers and steps stand 60 to 40");
    eq(il::weave_layers(r, 0), 0, "nothing before the first step");
    bool rising = true, reach = true;
    for (int k = 1; k < 200; ++k) rising = rising && il::weave_layers(r, k) - il::weave_layers(r, k - 1) <= 1;
    check(rising, "less than a layer a step: never two at once");
    for (int layers = 1; layers <= 19; ++layers) {
      const int k = il::weave_steps(r, layers);
      reach = reach && il::weave_layers(r, k) >= layers && il::weave_layers(r, k - 1) < layers;
    }
    check(reach, "weave_steps is the first step before which that many layers are queued");
    check(il::weave_rate(cw, 32768, 60, 60.0, 600.0) < r, "a larger share for the decoders: fewer layers a step");
    for (const int rows : {8192, 15461, 32768})  // a small share keeps the gap
      for (const int users : {1, 4, 8, 16, 32}) {
        const double step = turns::decoders_step_ms(users, 0, 0);
        const int w = il::weave_rate(cw, rows, 10, step, 600.0);
        int most = 0;
        for (int k = 1; k < 200; ++k) most = std::max(most, il::weave_layers(w, k) - il::weave_layers(w, k - 1));
        char what[160];
        std::snprintf(what, sizeof what, "red: share 10, %d replies, %d rows: %d layers, %.0f ms and the step of %.0f fit the gap", users, rows, most, c.layers_ms(rows, most), step);
        check(most <= 1 || c.layers_ms(rows, most) + step <= 600.0, what);
      }
    check(il::weave_rate(cw, 8192, 10, 20.0, 600.0) > 1024 * 6, "where the gap has room the share decides");
    il::SliceCost l = c;
    for (int i = 0; i < 40; ++i) il::observe_slice(l, {32768}, 5, 7, 180.0);
    check(std::fabs(l.layer_ms - 45.0) < 0.1, "the layer's cost is learned from the slices");
    il::observe_slice(l, {32768}, 5, 7, 60000.0);
    check(l.layer_ms < 45.0 * 1.6, "one stall does not turn it");
  }
  short_prompts();
  scored_prompts();
  {  // short prompts read together (fails with -DPICO_NO_GROUP)
    const il::Cost c;
    const il::GroupCost gc;
    const double inf = INFINITY;
    auto take = [&](const std::vector<il::GroupCand>& v, double room, il::Group* out = nullptr) {  // how many of them one pass reads
      il::Group g;
      for (const il::GroupCand& x : v)
        if (il::group_takes(g, x, c, gc, room, 16, 2400)) g.add(x);
      if (out) *out = g;
      return g.prompts;
    };
    auto many = [](int n, int rows) { return std::vector<il::GroupCand>((size_t)n, il::GroupCand{rows}); };
    {  // replies wait while the next prompts are read together
      const auto price = [](int r) { return 21.0 + 3.0 * r; };
      const auto longest = [&](int more) {  // room for so many more
        double worst = 0;
        for (int n = 1; n <= 25; ++n)
          for (int rows = 60; rows <= 400; rows += 5) {
            const int k = take(many(7, rows), 600.0 - runstart::read_leaves_ms(runstart::first_ms(n + more, n + more, price)));
            if (k > 1) worst = std::max(worst, gc.ms(c, k, k * rows, std::min(k * rows, 128 * k)) + price(n + k) + 18 + 10);
          }
        return worst;
      };
      const double worst = longest(7);
      char what[160];
      std::snprintf(what, sizeof what, "up to seven more replies in the next run, both as far off as measured: silence %.0f ms, within the gap", worst);
      check(worst <= 560.0, what);
      check(longest(0) > 560.0, "red: with room for those that wait alone not with 40 ms to spare");
      const auto set = [](int r) { return r <= 16 ? 15.5 + 3.33 * r : 57 + 1.1 * (r + 3) / 4 * 4; };
      for (const int n : {4, 8, 16, 30})
        eq(take(many(8, 1000), 600.0 - runstart::read_leaves_ms(runstart::first_ms(n + 2, n + 2, set))), 2, "red: two prompts of 1,000 rows go together beside many replies too");
    }
    eq(take(many(1, 150), inf), 1, "red: a prompt alone is a group of one: it starts at once");
    eq(take(many(8, 150), inf), 8, "red: eight prompts of 150 rows that wait are read by one pass");
    eq(take(many(20, 100), inf), 16, "red: at most 16 prompts, a sampling step's");
    eq(take(many(16, 200), inf), 12, "red: at most 2,400 rows");
    il::Group g;
    eq(take({{30}, {150}, {9}}, inf, &g), 3, "red: prompts of either kind go together");
    eq(g.rows, 189, "red: every row runs the first layers");
    eq(g.last_rows, 30 + 128 + 9, "red: the last layers' rows");
    // beside decoders the pass keeps the gap
    const il::Settings st;
    const double edge = 60.0;
    eq(take(many(1, 150), 10.0), 1, "red: the first one is read now in any case: it was judged by itself");
    const int n = take(many(16, 150), il::room_ms(st, edge, 0.0), &g);
    check(n > 4 && n < 16 && gc.ms(c, g.prompts, g.rows, g.last_rows) + edge <= st.gap_ms, "red: beside decoders as many as the gap leaves room for");
    check(gc.ms(c, n + 1, 150 * (n + 1), 128 * (n + 1)) + edge > st.gap_ms, "red: and one more would break it");
    check(take(many(16, 150), il::room_ms(st, edge, 200.0)) < n, "red: time already spent in this gap leaves room for fewer");
    {  // eight at once: the first alone, the others together
      const double e1 = runstart::read_leaves_ms(45.0), room = il::room_ms(st, e1, 20.0);
      eq(take(many(7, 150), room, &g), 7, "red: seven prompts of 150 rows beside one decoder go in one pass");
      const double silence = gc.ms(c, g.prompts, g.rows, g.last_rows) + e1 + 20.0;
      check(silence <= st.gap_ms, "and the decoder's silence stays within the gap");
      double worst = 0;  // the longest that still takes all seven
      while (take(many(7, 150), il::room_ms(st, worst + 1, 0.0)) == 7) worst += 1;
      std::printf("     7 x 150 rows beside one decoder: the plan %.0f ms, its silence %.0f ms of %d; one pass up to an edge and time spent of %.0f ms\n",
                  gc.ms(c, 7, 1050, 896), silence, st.gap_ms, worst);
    }
    // who stays out
    auto with = [&](il::GroupCand x) { return take({{150}, x, {150}}, inf); };
    auto cand = [](auto f) { il::GroupCand x{150}; f(x); return x; };
    eq(with(cand([](auto& x) { x.text = false; })), 2, "red: images, a resume, scored prompts: not in a group; those behind it are");
    eq(with(cand([](auto& x) { x.stepped = true; })), 2, "red: a prompt that a decode step reads");
    eq(with(cand([](auto& x) { x.marked = true; })), 2, "red: a window bookmark inside its rows");
    eq(with(cand([](auto& x) { x.one_stage = true; })), 2, "red: a long prompt in one stage (--exact)");
    eq(with(cand([](auto& x) { x.factor = 32; })), 2, "red: another window factor");
    eq(with(cand([](auto& x) { x.ablit = 1; })), 2, "red: another variant");
    eq(with(cand([](auto& x) { x.base_in = true; })), 2, "red: one that goes on from a prompt of the group is read after it");
    eq(take({cand([](auto& x) { x.factor = 32; }), cand([](auto& x) { x.factor = 32; })}, inf), 2, "red: two of the same factor go together");
    // one pass costs less, and the cost is learned
    for (const int k : {2, 4, 8})
      check(gc.ms(c, k, 150 * k, 128 * k) < k * (c.piece_ms(150) + c.last_extra_ms()), "a group's pass takes less than its prompts one by one");
    il::GroupCost l = gc;
    for (int i = 0; i < 40; ++i) l.observe(c, 8, 1200, 1024, 500.0, true);
    check(std::fabs(l.ms(c, 8, 1200, 1024) - 500.0) < 1.0, "the cost is learned from the groups read");
    l = gc;
    l.observe(c, 8, 1200, 1024, 60000.0, true);
    check(l.k < 1.5, "one stall does not turn it");
    {
      il::GroupCost n = gc;
      n.observe(c, 5, 8, 8, 30.0, false), n.observe(c, 5, 8, 8, 300.0, false);
      check(n.k == gc.k, "a pass without a replay teaches nothing");
    }
    {
      const auto two = [&](const il::GroupCost& p) {  // short prompts beside replies
        il::Group g;
        for (int i = 0; i < 2; ++i)
          if (il::group_takes(g, il::GroupCand{300}, c, p, 500.0, 16, 2400)) g.add(il::GroupCand{300});
        return g.prompts;
      };
      eq(two(l), 2, "and two prompts still go together");
      for (int i = 0; i < 12; ++i) l.observe(c, 8, 1200, 1024, gc.ms(c, 8, 1200, 1024), true);
      check(std::fabs(l.k / gc.k - 1) < 0.03, "after good passes it is back");
    }
    {  // follow-ups of a few rows, as read by the engine
      struct Seen {
        int prompts, rows;
        double ms;
      };
      int low = 0, high = 0;
      for (const Seen& x : {Seen{2, 2, 45.0}, Seen{2, 4, 56.5}, Seen{2, 4, 56.6}, Seen{5, 8, 77.7}, Seen{5, 8, 78.4}, Seen{2, 60, 110.5}, Seen{2, 60, 110.0}, Seen{2, 60, 114.4},
                            Seen{3, 61, 106.5}, Seen{3, 90, 125.2}, Seen{3, 90, 125.3}, Seen{3, 90, 126.1}, Seen{3, 90, 127.7}, Seen{3, 90, 125.1}, Seen{3, 131, 145.9}}) {
        const double plan = gc.ms(c, x.prompts, x.rows, x.rows);
        low += plan < x.ms, high += plan > 1.45 * x.ms;
      }
      check(low == 0 && high == 0, "red: a pass of few new rows is planned by what it takes");
      bool same = true, rises = true;
      for (int n = 1; n <= 16; ++n)
        for (int rows = n; rows <= 2400; ++rows) {
          const int last = std::min(rows, 128 * n);
          if (last >= 128) same = same && std::fabs(il::GroupCost::base_ms(c, 6.0, n, rows, last) - (c.piece_ms(rows) + c.replay_ms + c.k * c.per_row_ms * (last - 128) + 6.0 * (n - 1))) < 1e-9;
          if (rows > n) rises = rises && gc.ms(c, n, rows, last) > gc.ms(c, n, rows - 1, std::min(rows - 1, 128 * n));
        }
      check(same, "from a whole replay on nothing changes");
      check(rises, "each further row costs more");
      eq(take(many(8, 2), 150.0), 8, "red: eight prompts sent again go together with little of the gap left");
      eq(take(many(2, 30), 150.0), 2, "red: and two follow-ups of thirty rows");
    }
    {  // eighteen prompts at the same moment, read in waves
      struct Seen {
        double cost_k, replay, before, edge, first, second, rest, step, seen;
      };
      constexpr double kRow = 3.33;
      for (const Seen& x : {Seen{.918, 84.0, 36.2, 68.8, 473.0, 488.0, 16.6, 67.2, 608}, Seen{.717, 133.4, 37.4, 71.8, 480.1, 493.8, 15.3, 68.5, 615}}) {
        il::Cost cost;
        cost.k = x.cost_k, cost.replay_ms = x.replay;
        const auto read = [&](bool rule, int* waves, int few = 0) {  // the longest silence; behind `few` passes of short follow-ups
          il::GroupCost p;
          for (int i = 0; i < few; ++i) p.observe(cost, 2, 4, 4, 60.0, false);
          double longest = 0;
          int at = 0;
          for (*waves = 0; at < 18; ++*waves) {
            il::Group g;
            while (at + g.prompts < 18 && (*waves || g.prompts < 7)) {
              const il::GroupCand y{300 + 3 * (at + g.prompts)};
              const double room = *waves ? 600 - (x.edge + kRow * (at + g.prompts + 1 - 14)) - x.before : INFINITY;
              if (!il::group_takes(g, y, cost, p, room, 16, 2400)) break;
              g.add(y);
            }
            const double base = il::GroupCost::base_ms(cost, p.each_ms, g.prompts, g.rows, g.last_rows);
            const double pass = base * (*waves ? x.second / il::GroupCost::base_ms(cost, p.each_ms, 7, 2310, 896) : x.first / il::GroupCost::base_ms(cost, p.each_ms, 7, 2163, 896));
            const double rest = x.rest * g.prompts / 7;
            if (*waves) longest = std::max(longest, x.before + pass + rest + x.step + kRow * (at + g.prompts - 14));
            if (rule) p.observe(cost, g.prompts, g.rows, g.last_rows, pass + rest, true);
            else p.k = 0.8 * p.k + 0.2 * pass / base;
            at += g.prompts;
          }
          return longest;
        };
        int waves0 = 0, waves = 0;
        const double was = read(false, &waves0), now = read(true, &waves);
        char b[200];
        std::snprintf(b, sizeof b, "eighteen prompts at once: the longest silence %.0f ms in %d passes; by the passes alone and their mean %.0f ms in %d", now, waves, was, waves0);
        check(std::fabs(was - x.seen) < 1.0 && waves0 == 3, (std::string(b) + ": as in the engine").c_str());
        check(now <= 600.0 && waves == 3, ("red: " + std::string(b)).c_str());
        check(read(true, &waves, 5) == now && waves == 3, "red: passes without a replay before it change nothing");
      }
    }
    std::printf("     a group's estimated ms: 2 x 150 rows %.0f, 4: %.0f, 8: %.0f, 16: %.0f; 4 x 30: %.0f, 16: %.0f\n", gc.ms(c, 2, 300, 256), gc.ms(c, 4, 600, 512),
                gc.ms(c, 8, 1200, 1024), gc.ms(c, 16, 2400, 2048), gc.ms(c, 4, 120, 120), gc.ms(c, 16, 480, 480));
  }
  // those that wait for memory or a line beside a run
  {
    char m[200];
    const auto free_at = [](TurnsBeside& s, double when, int n) { return [&s, when, n](double now) { if (now >= when && s.free < n && s.on.empty()) s.free = n; }; };
    {
      TurnsBeside s;
      s.line = {{7, 4}};
      s.run(12, free_at(s, 1.0, 4));
      std::snprintf(m, sizeof m, "red: memory comes free at 1.0 s of a turn of 6 s: the reply that waits for it goes on at %.2f s [within 0.1]", s.went(7));
      check(s.went(7) >= 1.0 && s.went(7) <= 1.1 && s.runs_ended == 1 && s.missed.empty(), m);
    }
    {
      TurnsBeside s;
      s.step_ms = 5, s.refuse_ms = 8, s.free = 8;
      s.front = {1, 4, false, false, 0, true}, s.line = {{2, 4, false, false, 0, true}};
      s.run(10, [](double) {});
      std::snprintf(m, sizeof m, "red (one grant for both): a queued one and a waiting one, both refused at every forming: %d runs ended in 10 s, %zu misses [at most 10 each a second apart]", s.runs_ended, s.missed.size());
      check(s.runs_ended <= 20 && std::count(s.missed.begin(), s.missed.end(), 1u) >= 8 && std::count(s.missed.begin(), s.missed.end(), 2u) >= 8, m);
    }
    {
      TurnsBeside s;
      s.free = 2;
      s.line = {{2, 2, false, false, 0, true}}, s.front = {1, 4};
      double freed = 0;
      s.run(12, [&](double now) { if (!s.missed.empty() && !freed) freed = now, s.free = 4; });
      std::snprintf(m, sizeof m, "red (one rest for both): a waiting one missed at %.2f s, the queued one can begin then: it does at %.2f s [within 0.2]", freed, s.went(1));
      check(freed > 0 && s.went(1) >= freed && s.went(1) <= freed + 0.2, m);
    }
    {
      TurnsBeside s;
      for (int i = 0; i < 20; ++i) s.line.push_back({(uint64_t)(100 + i), 4, true, false, 50.0 - i});
      s.run(2.9, [](double) {});
      std::snprintf(m, sizeof m, "red (every parked one is asked): 20 parked, the pool asked %d times in %d asks", s.pool_asked, s.asks);
      check(s.asks > 20 && s.pool_asked == s.asks, m);
      s.free = 4;
      s.run(4, [](double) {});
      check(s.on.size() == 1 && s.on[0].id == 119 && s.missed.empty(), "the one parked longest goes on first, with no run ended for another");
      s.ext = 1, s.free = 4, s.pool_asked = 0;
      s.run(5, [](double) {});
      s.ext = 0, s.reader = true;
      s.run(6, [](double) {});
      check(s.on.size() == 1 && s.pool_asked == 0, "a holder that waits to grow, or a read that waits for room, comes before the parked: the pool is not asked for them");
      s.reader = false;
      s.line.push_back({200, 4, true, true, 60.0});
      s.free = 4, s.ext = 1;
      s.run(7, [](double) {});
      check(s.went(200) > 0 && s.on.size() == 2, "one parked that still holds its line goes on beside them");
    }
    {
      TurnsBeside s;
      s.line = {{7, 4, false, false, 0, false, true}};
      s.run(3, [&](double now) { if (now >= 1.0 && s.on.empty() && !s.front.id) s.free = 4; });
      check(s.went(7) > 0 && s.missed.empty(), "one that goes on by a read in pieces: no miss when the queue asks for it");
      splitpace::Ender e;
      const auto none = []() -> uint64_t { return 0; };
      const auto seven = []() -> uint64_t { return 7; };
      check(e.ask(1.0, none, seven).go == 7 && !e.ask(1.02, none, seven).go, "asked at most every 50 ms");
      e.moved(7);
      check(e.ask(1.1, none, seven).go == 7 && e.ask(1.2, none, seven).missed[1] == 7 && !e.ask(1.9, none, seven).go && e.ask(2.3, none, seven).go == 7,
            "it went on and waits anew: a new grant; not having moved: a miss, then a rest of 1 s");
    }
  }
  std::printf("interleave_test: %d of %d cases pass\n", g_n - g_bad, g_n);
  return g_bad ? 1 : 0;
}
