// cmd.cpp's run loops over a stand-in device (host only)
#include <array>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "../cmd.cpp"
#include "model/ahead.h"
#include "model/pattern.h"

namespace ops = model::ops;
namespace {
std::mt19937_64 rng;
int pick(int n) { return (int)(rng() % (uint64_t)n); }
bool chance(double p) { return (double)(rng() % 1000000) < p * 1e6; }

int g_alphabet = 3;
long g_ends = 0, g_lost = 0, g_caps = 0, g_wrong_row = 0, g_layers = 0, g_snaps = 0, g_long = 0;
// the text of slot s: runs of equal tokens, few kinds
int32_t text(int s, int pos) {
  uint64_t h = (uint64_t)(s + 1) * 0x9E3779B97F4A7C15ull + (uint64_t)(pos / 2) * 0xBF58476D1CE4E5B9ull;
  h ^= h >> 29, h *= 0x94D049BB133111EBull, h ^= h >> 32;
  return (int32_t)(h % (uint64_t)g_alphabet);
}

enum Plant { kNone, kBehind, kUnchecked, kStaleSet, kShort } g_plant = kNone;
double g_plant_p = 0;
long g_planted = 0, g_stood_off = 0, g_short = 0, g_nofit = 0, g_gone = 0, g_gone1 = 0, g_fed_inside = 0, g_fed_behind = 0, g_stop_gone = 0, g_stop_ran = 0;  // g_nofit: lone starts no step form fits

struct Step {
  bool given = false, batch = false, drafts = false, waits = false, ran = false, gone = false;  // gone: it gave way to a pause
  uint32_t yields = 0;
  std::vector<int32_t> stop;
  ops::StepIn in{};
  std::vector<int> end;
};
struct Dev {
  std::vector<Step> steps;
  std::map<uint64_t, model::SampleOut> out;
  ops::SpecState ss[ops::kMaxSess] = {}, told[ops::kMaxSess] = {};  // told: the next rows as the host was given them
  std::map<int, std::vector<int32_t>> keys;  // a slot's inputs as its keys hold them
  std::map<int, std::array<int, 16>> carry;   // the compressor's last rows: the position each place holds
  std::map<int, std::vector<char>> entry;     // a slot's entries of two rows: made of the right ones
  uint64_t ctl = 0, done = 0;
  int slot = 0;
  bool late = false;
  bool told_one = false;  // the next rows of one entry were just told
  int pass_slot = -1, pass_at = 0;            // a paused prompt's line; the layer before which it stands
  std::vector<std::pair<int, int>> snaps;     // queued: the line, the position
  int lone = 0;  // of a shared run: steps with one entry on
  long bad_snaps = 0, rows = 0, accepted = 0, repeats = 0;
  struct Ahead {
    model::ahead::Text t;
    std::vector<int32_t> words;
  };
  std::map<int, Ahead> text;  // a slot's text written ahead
} D;

[[noreturn]] void broken(const std::string& s) { std::printf("FAIL the stand-in: %s\n", s.c_str()), std::exit(2); }

// The model: right while every key below is right
int32_t model_says(int slot, int pos) {
  const auto& k = D.keys[slot];
  for (int q = std::max(0, pos - 80); q <= pos; ++q)
    if (k[(size_t)q] != text(slot, q) || (q % 2 && !D.entry[slot][(size_t)q / 2])) return (text(slot, pos + 1) + 1 + pick(g_alphabet - 1)) % g_alphabet;
  return text(slot, pos + 1);
}
// A step's entries, then its rows into the carry (compressor.cu)
void compress(const ops::StepIn& d, int R) {
  for (int r = 0; r < R; ++r) {
    const int p = d.pos[r], s = d.slot[r];
    if (p % 2 == 0) continue;
    const bool prev = r > 0 && d.slot[r - 1] == s && d.pos[r - 1] == p - 1;
    auto& e = D.entry[s];
    if (e.size() <= (size_t)p / 2) e.resize((size_t)p / 2 + 1, 1);
    e[(size_t)p / 2] = prev || D.carry[s][(size_t)(p - 1) & 15] == p - 1;
    g_wrong_row += !e[(size_t)p / 2];
  }
  for (int r = 0; r < R; ++r)
    if (r + 16 >= R || d.slot[r + 16] != d.slot[r]) D.carry[d.slot[r]][(size_t)d.pos[r] & 15] = d.pos[r];
}
void fed(int slot, int n) {  // by a prompt
  D.entry[slot].assign((size_t)n / 2 + 1, 1);
  for (int p = std::max(0, n - 16); p < n; ++p) D.carry[slot][(size_t)p & 15] = p;
}

// The next rows of an entry: right, wrong, or a piece of the text taken too early or too late
int drafts_for(int slot, int P, int32_t bonus, int room, int most, int32_t* tok) {
  tok[0] = bonus;
  const int n = std::max(0, std::min({room, most - 1, chance(.2) ? 0 : chance(.15) ? most - 1 : pick(8)}));
  const int shift = chance(.5) ? 0 : chance(.6) ? -1 : pick(5) - 2;
  for (int j = 1; j <= n; ++j) tok[j] = chance(.06) ? pick(g_alphabet) : text(slot, std::max(0, P + j + shift));
  return n + 1;
}

long g_text[4] = {}, g_text_deep = 0, g_text_held = 0, g_text_void = 0, g_text_rides = 0, g_text_stays = 0;
// The text's part in a lone reply's next step, as k_spec_next takes it
int32_t from_text(const Step& s, int slot, int room) {
  const auto it = D.text.find(slot);
  if (it == D.text.end() || it->second.t.n <= 0) return 0;
  model::ahead::Text& t = it->second.t;
  ops::SpecState& x = D.ss[0];
  auto& keys = D.keys[slot];
  model::copy::Unit u{};
  u.tok = keys.data(), u.cap = u.len = (int)keys.size();
  const int P = x.pos0 + x.count, used = t.used;
  if (!s.given && used > 0) ++g_text[s.in.rows <= 16 ? 0 : s.in.rows <= 32 ? 1 : s.in.rows <= 64 ? 2 : 3], g_text_held += x.count == s.in.rows;
  const int32_t got = model::ahead::walk(t, u, s.given, x.pos0, s.in.rows, x.count, s.in.tokens, x.bonus);
  g_text_void += (got & model::ahead::kVoid) != 0;
  constexpr int xb = model::copy::exact_mask(model::kMaxRows) | model::copy::kForms, top = model::copy::cap_idx(model::kMaxRows);
  int32_t* const d = x.next_tok + 1;
  if (const int n = t.used = model::ahead::plan(t, P, room, top, xb, d)) return x.next_rows = 1 + n, got | n;
  if (room >= 7 && chance(.7)) {  // the draft model's whole block
    x.next_rows = chance(.5) ? 8 : 6;
    for (int j = 0; j < x.next_rows - 1; ++j) d[j] = text(slot, P + 1 + j);
  }
  const int k = x.next_rows - 1;
  const int n = k == 5 || k == 7 ? model::ahead::behind(t, P, d, k, room, xb, d + k) : 0;
  if (n > 0) x.next_rows += n, t.used = k + n;
  return got | t.used;
}
void run_one(Step& s, uint64_t id) {
  model::SampleOut& o = D.out[id];
  o = {};
  o.ctl = ctlw::low(D.ctl), o.ctl_hi = ctlw::high(D.ctl);
  ops::StepIn& d = s.in;
  int row0[ops::kMaxSess] = {};
  if (s.drafts) {
    for (int k = 0; k < d.nsess; ++k) {
      const int P = D.ss[k].pos0 + D.ss[k].count;
      ops::SpecState& x = D.ss[k];
      x.next_rows = drafts_for(d.sess_slot[k], P, x.bonus, d.spos_end[k] - 1 - P, std::min(16, model::kMaxRows / 20), x.next_tok), x.next_pos0 = P;
      o.next_srows[k] = x.next_rows, o.next_spos0[k] = P, std::copy(x.next_tok, x.next_tok + ops::kSessTok, o.next_stok[k]);
    }
    s.ran = true;
    return;
  }
  if (!s.given) {
    if (g_plant == kBehind && chance(g_plant_p)) {  // one entry a position behind
      const int k = 0;
      ops::SpecState& x = D.ss[k];
      const int sl = s.batch ? d.sess_slot[k] : d.slot[0];
      if ((!s.batch || d.sess_on[k]) && x.next_pos0 > 1) {
        ++g_planted;
        x.next_pos0 -= 1;
        for (int j = x.next_rows - 1; j > 0; --j) x.next_tok[j] = x.next_tok[j - 1];
        x.next_tok[0] = D.keys[sl][(size_t)x.next_pos0];
      }
    }
    for (int k = 0; k < (s.batch ? d.nsess : 1); ++k)
      if (!s.batch || d.sess_on[k]) g_stood_off += D.ss[k].next_pos0 != D.told[k].next_pos0 || D.ss[k].next_rows != D.told[k].next_rows;
    if (s.batch) ops::spec_batch_layout(d, D.ss, row0);
    else {
      d.rows = D.ss[0].next_rows;
      g_nofit += D.told_one && d.rows > model::kMaxSessRows && model::pattern::body_rows(d.rows) != d.rows;
      for (int r = 0; r < d.rows; ++r) d.tokens[r] = D.ss[0].next_tok[r], d.pos[r] = D.ss[0].next_pos0 + r, d.slot[r] = d.slot[0], d.sess[r] = 0;
    }
  }
  D.told_one = false;
  const int R = d.rows;
  if (R < 1 || R > model::kMaxRows) broken("a step of " + std::to_string(R) + " rows");
  int32_t fb[model::kMaxRows];
  for (int r = 0; r < R; ++r) {
    auto& k = D.keys[d.slot[r]];
    while ((int)k.size() < d.pos[r]) { if (g_plant == kNone) broken("a hole in the keys"); k.push_back(pick(g_alphabet)); }
    if ((int)k.size() == d.pos[r]) k.push_back(0);
    k[(size_t)d.pos[r]] = d.tokens[r];
  }
  compress(d, R);
  for (int r = 0; r < R; ++r) fb[r] = model_says(d.slot[r], d.pos[r]), o.row[r].token = fb[r];
  D.rows += R, g_long += !s.batch && R > 16;
  const auto next = [&](int k, int slot, int end, int most) {
    ops::SpecState& x = D.ss[k];
    const int P = x.pos0 + x.count;
    x.next_rows = drafts_for(slot, P, x.bonus, end - 1 - P, most, x.next_tok), x.next_pos0 = P;
    if (g_plant == kShort && chance(g_plant_p)) {  // one position short, and the host is told so
      ++g_planted, ++g_short, x.next_pos0 = P - 1;
      for (int j = x.next_rows - 1; j > 0; --j) x.next_tok[j] = x.next_tok[j - 1];
      x.next_tok[0] = D.keys[slot][(size_t)P - 1];
    }
    D.told[k] = x;
  };
  if (s.batch) {
    int on = 0;
    for (int k = 0; k < d.nsess; ++k) on += d.sess_on[k] != 0;
    D.lone += on == 1;
    ops::SpecVerdict v[ops::kMaxSess];
    ops::spec_batch_verdicts(d, fb, !s.given, v);
    for (int k = 0; k < ops::kMaxSess; ++k) {
      if (!v[k].step_rows) continue;
      if (g_plant == kUnchecked && !s.given && v[k].rows < v[k].step_rows && chance(g_plant_p)) ++g_planted, ++v[k].rows, v[k].bonus = fb[v[k].row0 + v[k].rows - 1];
      o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows, o.sess_pos0[k] = v[k].pos0;
      D.ss[k].count = v[k].rows, D.ss[k].pos0 = v[k].pos0, D.ss[k].bonus = v[k].bonus;
      D.accepted += v[k].rows - 1;
      next(k, d.sess_slot[k], d.spos_end[k], std::min(16, model::kMaxRows / std::max(1, d.nsess)));
      o.next_srows[k] = D.ss[k].next_rows, o.next_spos0[k] = D.ss[k].next_pos0;
      std::copy(D.ss[k].next_tok, D.ss[k].next_tok + ops::kSessTok, o.next_stok[k]);
    }
    o.step_rows = R, o.rows = R, o.pos0 = d.pos[0];
  } else {
    int n = R - 1;
    if (!s.given)
      for (n = 0; n < R - 1 && fb[n] == d.tokens[n + 1];) ++n;
    o.rows = n + 1, o.pos0 = d.pos[0], o.step_rows = R;
    D.ss[0].count = n + 1, D.ss[0].pos0 = d.pos[0], D.ss[0].bonus = fb[n];
    D.accepted += n;
    for (int q = n; R > 16 && q >= 0 && q > n - 16; --q) D.carry[d.slot[0]][(size_t)(d.pos[0] + q) & 15] = d.pos[0] + q;  // k_run_repair
    next(0, d.slot[0], d.pos_end, chance(.1) ? 16 : chance(.04) ? model::kMaxRows : 8);
    if (g_plant == kNone) o.ahead = from_text(s, d.slot[0], d.pos_end - 1 - D.ss[0].pos0 - D.ss[0].count), D.told[0] = D.ss[0];
    o.next_rows = D.ss[0].next_rows, o.next_pos0 = D.ss[0].next_pos0;
    std::copy(D.ss[0].next_tok, D.ss[0].next_tok + model::kMaxRows, o.next_tok);
  }
  s.ran = true;
}
// spec.cu k_spec_in: nothing runs behind a step that read a pause or fed the reply's stop token
bool aside(const Step& s, const model::SampleOut& was) {
  for (int j = 0; j < was.rows; ++j)
    if (ops::fed_stop(was, j, s.stop.data(), (int)s.stop.size())) return true;
  return was.ctl & s.yields;
}
void run_to(uint64_t n) {
  for (; D.done < n; ++D.done) {
    Step& s = D.steps[D.done];
    if (D.done && aside(s, D.out[D.done - 1])) {
      g_stop_gone += !(D.out[D.done - 1].ctl & s.yields);
      D.out[D.done] = {}, s.ran = s.gone = true, ++g_gone, g_gone1 += !s.batch;
      continue;
    }
    if (s.waits) broken("a step runs before its lookups");
    run_one(s, D.done);
  }
  if (D.done < D.steps.size()) return;
  for (const auto& [s, pos] : D.snaps) {  // what a bookmark holds is the reply's own
    const auto& k = D.keys[s];
    bool right = (int)k.size() >= pos;
    for (int q = 0; right && q < pos; ++q) right = k[(size_t)q] == text(s, q);
    D.bad_snaps += !right;
    ++g_snaps;
  }
  D.snaps.clear();
}
void maybe_early() {  // the device is ahead of the host, or not
  if (!D.late && chance(.5)) run_to(D.steps.size());
}
uint64_t put(Step s) {
  if (D.late) broken("a step behind one that waits");
  D.late = s.waits = !s.given && !s.drafts;
  D.steps.push_back(s);
  maybe_early();
  return D.steps.size() - 1;
}
bool gives_way() {  // the step launched last
  const Step& s = D.steps.back();
  return D.steps.size() > 1 && aside(s, D.out[D.steps.size() - 2]);
}
void asked(bool none = false) {
  if (!D.late) broken("lookups for no step");
  if (!none && gives_way()) broken("lookups for a step that gives way: they would go on into the next one's buffers");
  D.late = false, D.steps.back().waits = false;
  maybe_early();
}
Step of(const model::SpecBatch& b, bool given) {
  Step s;
  s.given = given, s.batch = true, s.yields = b.cfg.yields;
  ops::StepIn& d = s.in;
  d.nsess = b.n;
  for (int k = 0; k < b.n; ++k) {
    d.sess_on[k] = b.on[k], d.sess_slot[k] = b.slot[k], d.spos_end[k] = b.pos_end[k];
    if (given && b.on[k]) d.tokens[d.rows] = b.token[k], d.pos[d.rows] = b.pos0[k], d.slot[d.rows] = b.slot[k], d.sess[d.rows++] = k;
  }
  return s;
}
alignas(64) char g_model[sizeof(model::Model)], g_ring[sizeof(comm::Ring)];
model::Model& M() { return *reinterpret_cast<model::Model*>(g_model); }
}  // namespace

std::string comm::Ring::describe() const { return ""; }
void comm::Ring::allgather_host(const void* mine, void* all, size_t n, uint32_t) {  // four ranks that say the same
  for (int r = 0; r < 4; ++r) {
    std::memcpy((char*)all + (size_t)r * n, mine, n);
    if (n == sizeof(lendride::Wire)) ((lendride::Wire*)all)[r].rank = r;
  }
}
namespace model {
int Model::rank() const { return 0; }
void Model::lend_readings(uint64_t* a, uint64_t* b, uint64_t* c, uint64_t* d, uint64_t* e) const { *a = *b = *c = *d = *e = 0; }
bool Model::ahead_takes() const { return true; }
void Model::ahead_set(int slot, int pos, int n, const int32_t* tok) {
  run_to(D.steps.size());  // behind the steps launched so far
  Dev::Ahead& a = D.text[slot];
  g_text_deep += n && a.t.n > 0 && a.t.idx > 0;
  a.words.assign(tok, tok + n), a.t.tok = a.words.data(), a.t.pos = a.t.seen = pos, a.t.n = n;
  if (!n) a.t.idx = a.t.used = 0;
}
void Model::ahead_drop(int slot) {
  if (D.text.count(slot)) ahead_set(slot, 1, 0, nullptr);
}
int Model::slot() const { return D.slot; }
void Model::use_slot(int s) { D.slot = s; }
bool Model::spec() const { return true; }
int Model::spec_batch_rows() const { return kMaxRows; }
int Model::spec_batch_entries() const { return ops::kMaxSess; }
int Model::batch_drafts(int) const { return 5; }
void Model::set_ctl(uint64_t v) { D.ctl = v; }
float Model::gpu_ms(uint64_t) const { return 10.f; }
void Model::state_snap(int h, int pos) {
  if (D.slot != h - 1) broken("a bookmark of another line");
  D.snaps.push_back({D.slot, pos});
}
int Model::prefill_paused(int) const { return D.pass_at; }
int Model::prefill_layers(int) const { return 20; }
int Model::prefill_replay(int) const { return 0; }
uint64_t Model::prefill_resume(int cut, int) {
  if (D.slot != D.pass_slot) broken("a pass goes on in another line");
  if (D.late) broken("a pass goes on while a step waits for its lookups");
  const int to = cut ? cut : 20;
  g_layers += to - D.pass_at, D.pass_at = cut;
  D.keys[D.slot].assign(64, pick(g_alphabet)), fed(D.slot, 64);
  return ~0ull;
}
void Model::state_pin(const std::vector<int>&, const std::vector<int>&, const std::vector<int>&) {}
bool Model::step_waits() const { return D.late; }
const SampleOut& Model::wait(uint64_t n) {
  run_to(n + 1);
  maybe_early();
  while (D.out.size() > 8) D.out.erase(D.out.begin());
  return D.out.at(n);
}
uint64_t Model::launch_spec(int, int pos0, const int32_t* t, const Sampling&, const SpecCfg& c) {
  if (c.yields) broken("a step whose words are given gives way");
  Step s;
  s.given = true, s.in.rows = 1, s.in.tokens[0] = t[0], s.in.pos[0] = pos0, s.in.slot[0] = D.slot, s.in.pos_end = c.pos_end, s.in.max_drafts = c.max_drafts;
  return put(s);
}
uint64_t Model::launch_verify(const Sampling&, const SpecCfg& c, int) {
  Step s;
  s.in.slot[0] = D.slot, s.in.pos_end = c.pos_end, s.yields = c.yields, s.stop.assign(c.stop, c.stop + c.n_stop);
  return put(s);
}
uint64_t Model::launch_spec_batch(const SpecBatch& b) {
  if (b.cfg.yields) broken("a step whose words are given gives way");
  return put(of(b, true));
}
uint64_t Model::launch_verify_batch(const SpecBatch& b) { return put(of(b, false)); }
uint64_t Model::launch_drafts(const SpecBatch& b) {
  run_to(D.steps.size());
  Step s = of(b, false);
  s.drafts = true;
  for (int k = 0; k < b.n; ++k) D.ss[k] = {}, D.ss[k].count = 1, D.ss[k].pos0 = b.pos0[k] - 1, D.ss[k].bonus = b.token[k];
  return put(s);
}
void Model::spec_set_next(int n, const SpecNext* x) {
  run_to(D.steps.size());
  D.told_one = n == 1;
  for (int k = 0; k < n; ++k) D.told[k].next_rows = x[k].rows, D.told[k].next_pos0 = x[k].pos0;
  if (g_plant == kStaleSet && chance(g_plant_p)) return void(++g_planted);  // the upload does not arrive
  for (int k = 0; k < n; ++k) D.ss[k].next_rows = x[k].rows, D.ss[k].next_pos0 = x[k].pos0, std::copy(x[k].tok, x[k].tok + ops::kSessTok, D.ss[k].next_tok);
}
bool Model::record_forms() const { return true; }
void Model::engram_late(int, int, const int32_t*) { asked(); }
void Model::engram_late_rows(int, const int32_t*, const int32_t*, const int32_t*) { asked(); }
void Model::engram_none() {
  if (!gives_way()) broken("no lookups for a step that runs");
  asked(true);
}
}  // namespace model

namespace {
struct Reply {
  int slot = 0, prompt = 0, most = 0;
  std::vector<int32_t> out;
  runstart::Kept kept;
  bool over = false;
};
long g_runs, g_kept, g_passes, g_tokens, g_long_starts;
// A text on its way: right, right for a while, or wrong from its first word
struct Up {
  aheadtext::TextP t;
  int slot = 0, pos = 0;
} g_up;
void write_ahead(const Reply& r) {
  const int out = (int)r.out.size(), at = std::max(0, out - pick(12)), n = 1 + pick(chance(.3) ? 1000 : 60), wrong = chance(.5) ? n : chance(.8) ? pick(n) : 0;
  auto t = std::make_shared<aheadtext::Text>();
  t->at = (uint32_t)at;
  for (int i = 0; i < n; ++i) t->ids.push_back(i < wrong ? text(r.slot, r.prompt + at + i) : pick(g_alphabet));
  t->check = fe::ahead_check(t->at, (uint32_t)n, (const uint32_t*)t->ids.data());
  g_up = {t, r.slot, r.prompt + at};
}

// One conversation mix; the glue as in serve.cpp's decode_one and decode_batch
bool mix(uint64_t seed, std::string* why) {
  rng.seed(seed);
  D = Dev{};
  g_alphabet = 2 + pick(3);
  static srv::Watchdog& wd = *new srv::Watchdog(1000, *reinterpret_cast<comm::Ring*>(g_ring));
  std::vector<Reply> all;
  int made = 0;
  const int snap_every = chance(.6) ? 16 << pick(4) : 0;
  const int replies = 1 + pick(6) + (chance(.1) ? 14 : 0), later = pick(12);
  const auto add = [&] {
    Reply r;
    r.slot = made++, r.prompt = 2 + pick(chance(.3) ? 300 : 60), r.most = chance(.4) ? 1 + pick(8) : 20 + pick(chance(.1) ? 1500 : 250);
    for (int p = 0; p < r.prompt; ++p) D.keys[r.slot].push_back(text(r.slot, p));
    fed(r.slot, r.prompt);
    r.out.push_back(text(r.slot, r.prompt)), r.over = r.most <= 1;
    all.push_back(r);
  };
  for (int i = 0; i < replies; ++i) add();
  for (int turn = 0; turn < 4000; ++turn) {
    std::vector<int> who;
    for (int i = 0; i < (int)all.size(); ++i)
      if (!all[i].over && (int)who.size() < 20 && !chance(.03)) who.push_back(i);
    if (who.empty()) {
      bool left = false;
      for (const Reply& r : all) left |= !r.over;
      if (!left && made >= replies + later) break;
      if (!left) add();
      continue;
    }
    if (made < replies + later && chance(.15)) add();
    const int n = (int)who.size();
    std::vector<srv::BatchEntry> e((size_t)n);
    for (int k = 0; k < n; ++k) {
      Reply& r = all[(size_t)who[k]];
      e[k].slot = r.slot, e[k].handle = r.slot + 1, e[k].snap_every = snap_every, e[k].pos0 = r.prompt + (int)r.out.size() - 1, e[k].token = r.out.back();
      e[k].max_new = r.most - (int)r.out.size(), e[k].limit = 1 << 20, e[k].spec_tok = 2, e[k].spec_ms = 20;
      if (chance(.1)) e[k].limit = e[k].pos0 + 2 + pick(20);
      if (chance(.15)) e[k].max_new = std::min(e[k].max_new, 1 + pick(30));  // the line holds no more yet
    }
    const auto end = [&](int k) { return n > 1 ? (int)std::min<int64_t>(e[k].limit, (int64_t)e[k].pos0 + e[k].max_new) : runstart::rows_end(e[k].limit, e[k].pos0, e[k].max_new); };
    const bool all_kept = n == 1 && chance(.3);  // the loop is handed rows its steps have no form for
    const int room = chance(.3) ? runstart::kMost + pick(40) : model::kMaxRows;  // a step's rows
    std::vector<int> brings((size_t)n);
    srv::Cmd c{};
    const uint32_t yields = chance(.8) ? srv::kYields | srv::kStopGate : 0u;
    const long gone0 = g_gone;
    c.n = n, c.spec = 1, c.spec_drafts = 5, c.ahead = chance(.8), c.turn_steps = chance(.6) ? 1 + pick(4) : 0, c.groups = n > 16 && chance(.5) ? 2 : 1;
    const bool window = chance(.5);
    if (window && c.groups < 2 && chance(.5)) {  // a paused prompt's layers between the steps
      D.pass_slot = 900 + pick(4), D.pass_at = 1 + pick(6);
      c.weave_slot = D.pass_slot, c.weave_to = std::min(20, D.pass_at + 1 + pick(16)), c.weave_rate = 300 + pick(5000);
      c.ahead = 0, c.turn_steps = il::weave_steps(c.weave_rate, c.weave_to - D.pass_at) + 1;
    }
    bool kept = c.groups < 2 && chance(.9);
    if (kept && chance(.8)) {  // first_drafts
      std::vector<int> fresh;
      for (int k = 0; k < n; ++k)
        if (runstart::fresh(all[(size_t)who[k]].kept, e[k].pos0, end(k))) fresh.push_back(k);
      if (!fresh.empty()) {
        std::vector<srv::BatchEntry> x;
        for (const int k : fresh) x.push_back(e[k]), x.back().limit = std::min(e[k].limit, e[k].pos0 + (n > 1 ? runstart::kMost : runstart::kAlone)), x.back().max_new += n == 1;
        srv::Cmd d = c;
        d.op = srv::kCmdDrafts, d.n = (int)x.size(), d.rows = 64;
        const std::vector<runstart::Kept> got = srv::run_drafts(M(), d, x, wd);
        for (size_t j = 0; j < fresh.size(); ++j) all[(size_t)who[fresh[j]]].kept = got[j];
        ++g_passes;
      }
    }
    const auto rows = [&](int k) { return runstart::rows_of(all[(size_t)who[k]].kept, e[k].pos0, e[k].token, end(k), runstart::kMost, n == 1 && !all_kept); };
    kept = kept && runstart::sum_of(n, room, rows, brings.data()) > 0;
    ++g_runs, g_kept += kept;
    uint64_t word = 0;
    const double quit = chance(.5) ? .05 : .3;
    const auto maybe_pause = [&] {
      if (chance(quit)) D.ctl = word |= srv::kCtlPause;
    };
    std::vector<char> left((size_t)n, 0);  // the reply's client has gone
    const auto give = [&](int k, int32_t t) {
      all[(size_t)who[k]].out.push_back(t), ++g_tokens, maybe_pause();
      if (chance(.004)) left[(size_t)k] = 1, D.ctl = word |= n == 1 ? 1ull : ctlw::entry_bit(k);
    };
    std::vector<srv::DecodeEnd> d;
    if (n == 1) {
      M().use_slot(e[0].slot);
      c.op = srv::kCmdDecode, c.flags = yields, c.slot = e[0].slot, c.handle = e[0].handle, c.snap_every = snap_every, c.pos0 = e[0].pos0, c.tokens[0] = e[0].token, c.max_new = e[0].max_new, c.limit = e[0].limit;
      c.spec_tok = 2, c.spec_ms = 20;
      const Reply& me = all[(size_t)who[0]];
      if (chance(.3)) c.n_stop = 2, c.stop[0] = -7, c.stop[1] = text(me.slot, me.prompt + (int)me.out.size() + pick(std::min(40, me.most - (int)me.out.size())));
      if (kept) c.rows = brings[0], std::copy(all[(size_t)who[0]].kept.tok, all[(size_t)who[0]].kept.tok + c.rows, c.tokens);
      const double writes = g_plant == kNone && !c.weave_rate && chance(.6) ? .15 : 0;
      bool asked = false;
      g_up = {};
      if (D.text.count(c.slot) && D.text[c.slot].t.n > 0 && chance(.8)) c.flags |= srv::kTextStays, ++g_text_stays;
      d.push_back(srv::decode_loop(M(), c, wd, [&](int, const model::SampleOut& o, int r) { give(0, o.row[r].token); }, [&] {
        if (asked && !g_up.t) asked = false;
        if (!asked && writes > 0 && !(word & srv::kCtlPause) && chance(writes)) write_ahead(all[(size_t)who[0]]), asked = true, D.ctl = word ^= srv::kCtlLend;
        maybe_pause();
      }));
      const ops::StepIn& last = D.steps.back().in;
      const int H = e[0].pos0 + d[0].sampled;  // the last token's position, when a step was launched for it alone
      if (c.n_stop) {
        const auto& o = me.out;
        const bool there = std::find(o.end() - d[0].sampled, o.end(), c.stop[1]) != o.end();
        if (there != (d[0].why == srv::kEndStop) && d[0].why != srv::kEndCancel && !(there && o.back() == c.stop[1])) return *why = "seed " + std::to_string(seed) + ": a stop token and the reply goes on", false;
        if (d[0].why == srv::kEndStop) {
          const bool inside = last.pos[0] > H || (!D.steps.back().gone && last.pos[0] + last.rows > H && last.pos[0] < H);
          if (yields && !D.steps.back().gone && last.pos[0] > H) return *why = "seed " + std::to_string(seed) + ": a step runs behind a stop token that is fed", false;
          g_stop_ran += !D.steps.back().gone && !inside;
        }
      }
      if (d[0].why == srv::kEndLength) {  // nothing runs behind a last token that is fed
        if (last.pos[0] > H || (last.pos[0] == H && !D.steps.back().given))
          return *why = "seed " + std::to_string(seed) + ": a step was queued behind the one that ended the reply", false;
        ++(last.pos[0] < H && last.pos[0] + last.rows > H ? g_fed_inside : g_fed_behind);
      }
      if (!c.ahead && last.pos[0] == H && last.rows > 1) return *why = "seed " + std::to_string(seed) + ": a step of " + std::to_string(last.rows) + " rows feeds one last token", false;
      if (!c.ahead && last.pos[0] == H && last.rows == 1 && last.max_drafts) return *why = "seed " + std::to_string(seed) + ": the step that feeds a last token makes guesses", false;
      const int chosen = D.told[0].next_rows;
      if (kept && !all_kept && c.rows > runstart::kAlone && model::pattern::body_rows(c.rows) != c.rows) return *why = "seed " + std::to_string(seed) + ": a run of one starts with " + std::to_string(c.rows) + " rows, a size no step of its own has", false;
      g_long_starts += kept && c.rows > runstart::kAlone;
      if (d[0].why == srv::kEndPause && d[0].kept.rows != std::min(chosen, runstart::kMost)) return *why = "seed " + std::to_string(seed) + ": a reply alone leaves " + std::to_string(d[0].kept.rows) + " of the " + std::to_string(chosen) + " rows chosen for it", false;
    } else {
      c.op = srv::kCmdSpecBatch, c.flags = srv::kBatchKeep | (yields & srv::kYields) | (window ? srv::kBatchWindow : 0u) | (chance(.3) ? srv::kBatchSolo : 0u);
      if (kept) {
        c.flags |= srv::kBatchKept;
        for (int k = 0; k < n; ++k) e[k].rows = brings[(size_t)k], std::copy(all[(size_t)who[k]].kept.tok + 1, all[(size_t)who[k]].kept.tok + e[k].rows, e[k].drafts);
      }
      D.lone = 0;
      d = srv::spec_batch_loop(M(), c, e, wd, [&](int k, const model::SampleOut& o, int r) { give(k, o.row[r].token); }, nullptr, maybe_pause);
    }
    if (n > 1 && (c.flags & srv::kBatchSolo) && D.lone > 1) return *why = "seed " + std::to_string(seed) + ": the last reply of a shared run does not go on alone", false;
    D.ctl = 0, D.pass_at = 0;
    for (int k = 0; k < n && g_gone > gone0; ++k) {  // behind a step that gave way the last tokens are fed all the same
      const int H = e[k].pos0 + d[k].sampled;
      if ((d[k].why == srv::kEndStop || d[k].why == srv::kEndLength) && H <= std::min<int64_t>(end(k), e[k].limit - 1) && d[k].fed != d[k].sampled + 1)
        return *why = "seed " + std::to_string(seed) + ": a reply that ended beside a step that gave way keeps " + std::to_string(d[k].fed) + " of " + std::to_string(d[k].sampled + 1) + " positions", false;
    }
    for (int k = 0; k < n; ++k) {
      Reply& r = all[(size_t)who[k]];
      r.kept = d[k].kept;
      for (size_t i = 0; i < r.out.size(); ++i)
        if (r.out[i] != text(r.slot, r.prompt + (int)i)) {
          *why = "seed " + std::to_string(seed) + ": run " + std::to_string(turn) + " (" + std::to_string(n) + " in it), reply " + std::to_string(who[k]) + ": token " + std::to_string(i) + " of " + std::to_string(r.out.size()) + " is wrong";
          return false;
        }
      if ((left[(size_t)k] && d[k].why == srv::kEndCancel) || d[k].why == srv::kEndStop) r.most = (int)r.out.size();
      g_caps += (int)r.out.size() < r.most && (d[k].why == srv::kEndLength || d[k].why == srv::kEndContext);
      if ((int)r.out.size() < r.most) continue;
      r.over = true, ++g_ends;
      const int E = e[k].pos0 + d[k].fed;  // where the conversation goes on
      if (E % 2 == 0 || D.carry[r.slot][(size_t)(E - 1) & 15] == E - 1) continue;
      ++g_lost;  // restart_plan.h then steps back by what the run wrote
      if (E - 1 >= d[k].written - 16) return *why = "seed " + std::to_string(seed) + ": the next turn at " + std::to_string(E) + " takes another row for the one before it", false;
    }
  }
  if (D.bad_snaps) return *why = "seed " + std::to_string(seed) + ": a bookmark of other tokens", false;
  for (const Reply& r : all)
    if (!r.over || (int)r.out.size() != r.most) return *why = "seed " + std::to_string(seed) + ": a reply of " + std::to_string(r.out.size()) + " tokens, not " + std::to_string(r.most), false;
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  const long seeds = argc > 1 ? atol(argv[1]) : 3000;
  srv::split_ride_init(reinterpret_cast<comm::Ring*>(g_ring));
  srv::lend_ride_set({[](srv::Cmd& c, memlimit::Fe&) {
                        if (!g_up.t) return false;
                        c.op = srv::kCmdAhead, c.tenant = g_up.slot, c.rows = (int32_t)g_up.t->ids.size(), c.pos0 = g_up.pos;
                        return true;
                      }, nullptr, nullptr, [] { return ++g_text_rides, std::exchange(g_up.t, nullptr); }});
  int bad = 0, lines = 0;
  for (long n = 1; n <= 100000; ++n) lines += runpos::said(n);
  bad += lines != 32;
  const long was = runpos::g_lost;
  for (const auto& [pos, to, held] : {std::tuple{101, 117, false}, {101, 116, true}, {100, 140, true}, {101, 164, false}}) bad += runpos::row_held(0, 0, pos, to) != held;
  bad += runpos::g_lost != was + 2;
  std::printf("%s 100,000 steps off their position: %d lines\n", bad ? "FAIL" : "ok  ", lines);
  for (const auto& [plant, p, name] : {std::tuple{kNone, 0., "the loops as they are"}, {kBehind, .0005, "planted: a step starts one position behind"},
                                       {kUnchecked, .0005, "planted: a draft taken without its check"}, {kStaleSet, .002, "planted: the kept rows do not reach the device"}, {kShort, .0005, "planted: the device's next step is one short, and it says so"}}) {
    g_plant = plant, g_plant_p = p, g_planted = g_stood_off = g_short = runpos::g_off = g_ends = g_lost = g_caps = g_wrong_row = runpos::g_lost = g_layers = g_snaps = g_long = g_long_starts = g_nofit = g_gone = g_gone1 = g_fed_inside = g_fed_behind = g_stop_gone = g_stop_ran = g_runs = g_kept = g_passes = g_tokens = 0;
    long wrong = 0, rows = 0, acc = 0;
    std::string first;
    for (long s = 1; s <= (plant == kNone ? seeds : std::min(seeds, 2000L)); ++s) {
      std::string why;
      if (!mix((uint64_t)s, &why)) ++wrong, first = first.empty() ? why : first;
      rows += D.rows, acc += D.accepted;
    }
    const bool ok = (plant == kNone ? !wrong && !g_wrong_row && !g_nofit && !runpos::g_lost && g_gone1 && g_gone > g_gone1 && g_fed_inside && g_stop_gone && g_stop_ran : wrong > 0) && runpos::g_off == g_stood_off + g_short && (runpos::g_off > 0) == (plant == kBehind || plant == kStaleSet || plant == kShort);
    bad += !ok;
    if (plant == kNone) {
      const bool all = g_text[0] && g_text[1] && g_text[2] && (g_text[3] || model::kMaxRows < 128) && g_text_void && g_text_stays && g_text_deep;
      bad += !all;
      std::printf("%s texts written ahead: %ld placed, %ld kept for the next run, %ld replaced in large steps, %ld voided; steps with their words: %ld of up to 16 rows, %ld of 32, %ld of 64, %ld of 128, %ld held whole\n", all ? "ok  " : "FAIL", g_text_rides,
                  g_text_stays, g_text_deep, g_text_void, g_text[0], g_text[1], g_text[2], g_text[3], g_text_held);
    }
    if (plant == kNone) std::printf("%s lone starts with rows no step form fits: %ld\n", g_nofit ? "FAIL" : "ok  ", g_nofit);
    if (plant == kNone) std::printf("%s replies alone that end by a stop token: behind %ld nothing runs, %ld are fed by a step behind\n", g_stop_gone && g_stop_ran ? "ok  " : "FAIL", g_stop_gone, g_stop_ran);
    if (plant == kNone) std::printf("%s last tokens of a reply alone: %ld fed in the step that ended it, %ld by a step behind it\n", g_fed_inside ? "ok  " : "FAIL", g_fed_inside, g_fed_behind);
    std::printf("%s %s: %ld mixes wrong (%ld planted), %ld steps off their position, %ld logged; %ld runs, %ld from kept rows (%ld alone with more than eight), %ld draft passes, %ld layers of a prompt between steps, %ld bookmarks, %ld steps of a long copy, %ld gave way to a pause (%ld alone), %ld runs ended by a limit, %ld replies ended, %ld of them without the row before the next turn, %ld tokens, %ld rows, %ld drafts accepted%s%s\n", ok ? "ok  " : "FAIL", name, wrong, g_planted, g_stood_off + g_short, runpos::g_off, g_runs,
                g_kept, g_long_starts, g_passes, g_layers, g_snaps, g_long, g_gone, g_gone1, g_caps, g_ends, g_lost, g_tokens, rows, acc, first.empty() ? "" : "; first: ", first.c_str());
  }
  std::fflush(stdout);
  _exit(bad != 0);
}
