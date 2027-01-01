// lend_ride.h: commands between two steps of a decoding run.
// cmd.cpp's own loops on four processes over a stand-in device
// that hangs on a change at the wrong place; driver, leases,
// limits and limiters are the real ones, helpers stand-ins.
// -DPICO_LEND_STOPS, -DPICO_LIMITS_STOP: the "red" cases fail.
// Host only.
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "../cmd.cpp"
#include "model/tenant.h"
#include "server/cancel.h"
#include "server/interleave.h"
#include "server/kept_end.h"
#include "server/lease_table.h"
#include "server/lend_pace.h"
#include "server/split_pace.h"
#include "server/tests/memlimit_helper.h"

namespace lend = model::lend;
namespace tenant = model::tenant;
namespace ops = model::ops;

namespace {

constexpr int kSteps = 4096;
// What rank 0 counts in a case.
struct Tally {
  int runs = 0, stops = 0, rides = 0, empty = 0, lands = 0, busy = 0, failures = 0, kept = 0, groups[2] = {};
  uint64_t reply = 0, launches = 0;  // every token of every reply; every launch in its order
  // why runs ended for image requests
  int note = 0, grant = 0, raise = 0, read = 0, room = 0, admission = 0;
  int gathers = 0, between = 0, admitted = 0, refused = 0, closed = 0, twice = 0, broken = 0;  // gathers in runs and between them; how the requests ended
  double wait_s[8] = {}, idle_s = 0;  // each request's wait; the longest an unasked group stayed
  char what[200] = {};
  int parts = 0, inside = 0, woven = 0, ended = 0;  // slices, those in runs, runs with slices, those ended early
  int both = 0, window_steps = 0, window_tokens = 0, window_runs = 0;  // slices beside a paused pass; steps, tokens, runs beside one
  double longest = 0, first[2] = {};  // ms: the longest silence; each prompt's first token
  uint64_t prompt = 0;                // the prompts' own replies
  int drops = 0;                      // passes let go of
  double gone_ms = 0;                 // the longest from a client's leaving to its request's end, past the step that ran
  int waited = 0, before = 0;         // the steps an arrival inside a step waits for; its run's steps over when it came
  int fed = 0;                        // of them a last one, of one row for each reply that had just ended
};
// What the four processes share.
struct Shared {
  std::atomic<uint64_t> gate[4];              // calls of the host all-gather a rank has entered
  std::atomic<uint64_t> left[4];              // and left
  char box[4][1 << 14];
  uint32_t call[4];
  std::atomic<uint64_t> launched[4], asked[4];  // steps launched, steps whose lookups were asked for
  std::atomic<uint64_t> latched;              // steps whose control word is read
  uint64_t word[kSteps];
  std::atomic<uint64_t> ctl;                  // rank 0's control word
  std::atomic<int> failed;                    // a rank that stopped: its number + 1
  char why[4][400];
  uint64_t digest[4];
  std::atomic<uint64_t> limit[4], front;      // the workers' limits and rank 0's front-end line
  Tally t;
};
Shared* S = nullptr;
int R = 0;  // this process's rank

[[noreturn]] void stop(const std::string& why) {
  std::snprintf(S->why[R], sizeof S->why[R], "rank %d: %s", R, why.c_str());
  int none = 0;
  S->failed.compare_exchange_strong(none, R + 1);
  _exit(1);
}
template <class F>
void until(const char* what, F f) {
  const double t0 = srv::now_s();
  for (int k = 0; !f(); ++k) {
    if (S->failed) _exit(1);
    if (srv::now_s() - t0 > 60) stop(std::string("hangs in ") + what);
    if (k < 1000) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
}
void mix(uint64_t& h, uint64_t x) { h = (h ^ (x + 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull, h ^= h >> 29; }

struct Script {  // how long a body takes, what goes wrong, when a word is read
  int polls = 0, busy = 0, fail_rank = -1;
  bool dies = false;
  int early = 0;  // words read before the step in front: 0 none, 1 all, 2 half
} F;

// ---- the helpers ----
// A read is answered at the next step, a limit set some steps
// after; a step waits for its limiter: a case runs alike.
struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  long step = 0, due = 0, delay = 1;
  bool parked = false;
  void enter(long steps) {
    std::unique_lock<std::mutex> l(mu);
    due = step + steps, parked = true;
    cv.wait(l, [&] { return step >= due; });
    parked = false;
  }
  bool waits() {
    std::lock_guard<std::mutex> l(mu);
    return parked && step < due;
  }
  double now() {
    std::lock_guard<std::mutex> l(mu);
    return 1 + 0.025 * (double)step;
  }
  void tick() {
    {
      std::lock_guard<std::mutex> l(mu);
      ++step;
    }
    cv.notify_all();
  }
} *G = nullptr;
void helpers_step() {
  if (!G) return;
  const auto still = [] { return srv::g_limiter->settled() || G->waits(); };
  until("the limiter's thread", still);
  G->tick();
  until("the limiter's thread", still);
}

// ---- the device ----
struct Step {
  bool given = false, late = false;
  int32_t token = -1;  // a prompt's first, from a kept end
  int n = 0;
  int on[ops::kMaxSess] = {}, pos[ops::kMaxSess] = {}, slot[ops::kMaxSess] = {};
  uint32_t yields = 0;  // gives way to a word with one of these bits, read by the step before
};
constexpr double kStepMs = 60;
struct Pass {  // a prompt's, on this rank
  int slot = -1, rows = 0, from = 0, at = 0;  // at: paused before this layer; 0: not paused
  int replay = 0;
  int total() const { return 20 + replay; }
};
struct Dev {
  Pass pass[2];           // one a row set
  int32_t end_last = 0, end_kept[256] = {}, end_slot[64] = {};  // a prompt's end: the last pass's, those kept, a slot's
  bool in_run = false;    // rank 0
  bool timed = false;     // a prompt is being read
  double front = 0, clock = 0;  // ms: layers since the last step; since the prompt came
  std::vector<Step> steps;
  bool late = false;                    // the last step launched waits for its lookups
  int next_rows[ops::kMaxSess] = {}, next_pos[ops::kMaxSess] = {};
  uint64_t read = 0;                    // steps finished here
  model::SampleOut out[ops::kOutSlots] = {};
  int slot = 0;
  std::vector<int> used, live, last;    // the store's pins
  uint64_t log = 0;
  std::function<void()> wait_hook;      // rank 0, while a step runs
  size_t gone = 0;                      // steps that gave way to a pause
  int32_t token(int s, int pos) const { return 1000 + (s * 7919 + pos * 104729) % 100000; }  // of the reply in slot s
} D;

// Steps below `n` are over on this rank.
void finish(uint64_t n, const char* what) {
  if (D.late && n >= D.steps.size() && !D.steps.empty()) stop(std::string(what) + ": the last step launched waits for its lookups, which this thread asks for");
  for (; D.read < n; ++D.read) {
    const uint64_t s = D.read;
    until(what, [&] {
      for (int r = 0; r < 4; ++r)
        if (S->launched[r] <= s || S->asked[r] <= s) return false;
      return true;
    });
    const auto latch = [&](uint64_t k) {
      if (S->latched == k) S->word[k] = S->ctl.load(), S->latched = k + 1;
    };
    helpers_step();
    if (R == 0 && D.wait_hook) D.wait_hook();
    if (R == 0) latch(s);
    if (R == 0 && s + 1 < D.steps.size() && (F.early == 1 || (F.early == 2 && s % 2))) latch(s + 1);
    until("the control word", [&] { return S->latched > s; });
    const Step& st = D.steps[s];
    model::SampleOut& o = D.out[s % ops::kOutSlots];
    if (st.yields && s > 0 && (ctlw::low(S->word[s - 1]) & st.yields)) {
      o = {}, ++D.gone;
      continue;
    }
    o.ctl = ctlw::low(S->word[s]), o.ctl_hi = ctlw::high(S->word[s]);
    int row = 0;
    for (int k = 0; k < st.n; ++k) {
      if (!st.on[k]) continue;
      const int rows = st.given ? 1 : D.next_rows[k], pos = st.given ? st.pos[k] : D.next_pos[k], kept = std::max(1, rows - (pos % 3 == 0));
      o.sess_row0[k] = row, o.sess_step_rows[k] = rows, o.sess_rows[k] = kept, o.sess_pos0[k] = pos;
      for (int j = 0; j < rows; ++j) o.row[row + j].token = st.token >= 0 ? st.token : D.token(st.slot[k], pos + j);
      row += rows;
      o.next_spos0[k] = pos + kept, o.next_srows[k] = 1 + pos % 4;
      for (int j = 0; j < o.next_srows[k]; ++j) o.next_stok[k][j] = D.token(st.slot[k], pos + kept - 1 + j);
      D.next_rows[k] = o.next_srows[k], D.next_pos[k] = o.next_spos0[k];
    }
    o.step_rows = row;
    o.pos0 = o.sess_pos0[0], o.rows = o.sess_rows[0], o.next_pos0 = o.next_spos0[0], o.next_rows = o.next_srows[0];  // a run of one reads these
    for (int j = 0; j < o.next_rows; ++j) o.next_tok[j] = o.next_stok[0][j];
  }
}
uint64_t queue_step(Step st, bool of_prompt = false) {
  if (D.late) stop("a step is launched while the one before waits for its lookups");
  if (R == 0 && !of_prompt && (D.timed || D.front > 0)) S->t.longest = std::max(S->t.longest, D.front + kStepMs), D.clock += kStepMs, D.front = 0;
  mix(D.log, st.given), mix(D.log, st.n);
  for (int k = 0; k < st.n; ++k) mix(D.log, st.on[k] ? 1 + st.pos[k] : 0);
  st.late = !st.given;
  D.late = st.late;
  D.steps.push_back(st);
  if (D.steps.size() > kSteps) stop("too many steps");
  if (F.dies && D.steps.size() == 20) raise(SIGKILL);
  S->launched[R] = D.steps.size();
  if (!st.late) S->asked[R] = D.steps.size();
  return D.steps.size() - 1;
}
void asked() {
  if (!D.late) stop("lookups for no step");
  D.late = false;
  S->asked[R] = D.steps.size();
}

// ---- the pool and its tenants ----
comm::Ring* ring() {
  static char raw[sizeof(comm::Ring)];
  return reinterpret_cast<comm::Ring*>(raw);
}
struct Env {
  size_t n = 4096 + 1, free_n = 3000;
  uint64_t agree(uint64_t v, bool least) {
    uint64_t all[4];
    ring()->allgather_host(&v, all, sizeof v, comm::kCallTenant0);
    return least ? *std::min_element(all, all + 4) : *std::max_element(all, all + 4);
  }
  size_t numbers() const { return n; }
  bool make_room(size_t) { return true; }
  bool vacate(size_t) {
    if (F.busy > 0) return --F.busy, true;
    finish(D.steps.size(), "a take's wait for the device");
    return false;
  }
  bool release(size_t top, int) {
    finish(D.steps.size(), "a cut's wait for the device");
    free_n -= n - top, n = top;
    return true;
  }
  bool grow_all(size_t more) {
    if (D.late) stop("memory is mapped while a launched step waits for this thread");
    n += more, free_n += more;
    return true;
  }
  uint64_t handles() const { return n / 64; }
  uint64_t avail() const { return (1ull << 40) - n / 64 * lend::kMiB; }
  uint64_t chunks_for(size_t m) const { return m / 64; }
  uint64_t chunk_bytes() const { return lend::kMiB; }
  size_t whole(int) const { return 100; }
  size_t room_whole(int) const { return 100; }
  int later_groups() { return 0; }
  uint64_t null_bytes() const { return 0; }
  bool fault(tenant::Step) { return false; }
  uint64_t agree_min(uint64_t v, tenant::Step) { return agree(v, true); }
  bool agree_all(bool ok, tenant::Step) { return agree(ok, true) != 0; }
  bool agree_any(bool bad, tenant::Step) { return agree(bad, false) != 0; }
};
struct Body {
  uint64_t cur = 0, target = 0;
  int left = 0;
  bool bad = false;
  tenant::BodyPlan plan(uint64_t want, int room) {
    tenant::BodyPlan p;
    p.groups = std::min((int)((want + lend::kMiB - 1) / lend::kMiB), room), p.bytes = (uint64_t)p.groups * lend::kMiB;
    p.status = p.bytes == cur ? lend::kPlanSame : p.bytes > cur ? lend::kPlanGrow : lend::kPlanShrink;
    return p;
  }
  uint64_t size_for_groups(int g) { return (uint64_t)g * lend::kMiB; }
  bool begin(uint64_t bytes) {
    target = bytes, left = F.polls, bad = F.fail_rank == R;
    F.fail_rank = -1;
    return true;
  }
  tenant::BodyState state() {
    if (left > 0) return --left, tenant::kBodyRunning;
    if (std::exchange(bad, false)) return tenant::kBodyFailed;
    cur = target;
    return tenant::kBodyDone;
  }
  tenant::BodyInfo info() { return tenant::BodyInfo{}; }
  bool at_size(uint64_t bytes) { return cur == bytes; }
  void ack() {}
  void say(tenant::Note, const tenant::Change&, const tenant::BodyInfo&, int, bool) {}
};
struct Pool {
  Env e;
  lend::Ledger led;
  lend::Tenants tn;
  tenant::Driver<Env> d{e, led, tn};
  Body body[16];
  Pool() {
    tn.add(lend::kTenantEngram, lend::kKindOutside, lend::kCache);
    tn.add(lend::kTenantMedia, lend::kKindOutside, lend::kOnDemand);
    tn.add(lend::kTenantWork, lend::kKindOutside, lend::kOnDemand);
  }
  uint64_t digest() const {
    uint64_t h = 0;
    for (const uint64_t x : {(uint64_t)e.n, (uint64_t)e.free_n, (uint64_t)led.groups, (uint64_t)led.owed, (uint64_t)d.change().phase}) mix(h, x);
    for (int i = 0; i < tn.size(); ++i) mix(h, (uint64_t)tn.at(i).groups);
    return h;
  }
} *P = nullptr;

model::Model& M() {
  alignas(16) static char raw[sizeof(model::Model)];
  return *reinterpret_cast<model::Model*>(raw);
}

}  // namespace

// ---- the ring and the model the loops call ----
void comm::Ring::allgather_host(const void* mine, void* all, size_t n, uint32_t call) {
  static uint64_t c = 0;
  if (n > sizeof S->box[0]) stop("a word too large");
  until("a host all-gather's start", [&] {
    for (int r = 0; r < 4; ++r)
      if (S->left[r] < c) return false;
    return true;
  });
  std::memcpy(S->box[R], mine, n), S->call[R] = call;
  S->gate[R] = c + 1;
  until("a host all-gather", [&] {
    for (int r = 0; r < 4; ++r)
      if (S->gate[r] < c + 1) return false;
    return true;
  });
  for (int r = 0; r < 4; ++r) {
    if (S->call[r] != call) stop(std::string("out of step: ") + comm::host_call_name(call) + " meets " + comm::host_call_name(S->call[r]));
    std::memcpy(static_cast<char*>(all) + r * n, S->box[r], n);
  }
  S->left[R] = ++c;
}
std::string comm::Ring::describe() const { return ""; }

namespace model {
int Model::rank() const { return R; }
int Model::slot() const { return D.slot; }
void Model::use_slot(int s) { D.slot = s; }
bool Model::spec() const { return true; }
int Model::spec_batch_rows() const { return kDecodeRows; }
int Model::spec_batch_entries() const { return ops::kMaxSess; }
int Model::batch_drafts(int) const { return 5; }
int Model::prefill_paused(int set) const { return D.pass[set].at; }
int Model::prefill_layers(int) const { return 20; }
int Model::prefill_replay(int set) const { return D.pass[set].replay; }
void Model::drain() { finish(D.steps.size(), "a drain"); }
// The pass goes on to the cut or its end.
static uint64_t pass_to(int cut, int set) {
  Pass& p = D.pass[set];
  if (D.slot != p.slot) stop("a pass goes on in another session");
  if (D.late) stop("a pass goes on while a launched step waits for its lookups");
  const int to = cut >= p.from && cut <= p.total() - (p.replay ? 3 : 1) && cut > 0 ? cut : p.total();
  const double ms = il::span_ms(il::SliceCost{}, {p.rows, 0, 20, p.replay}, p.from, to);
  mix(D.log, 0xA5 + set), mix(D.log, p.from), mix(D.log, to);
  if (R == 0) ++S->t.parts, S->t.inside += D.in_run, S->t.both += D.pass[1 - set].at > 0, D.front += ms, D.clock += ms;
  p.from = to, p.at = to < p.total() ? to : 0;
  if (p.at || !p.replay) return ~0ull;
  if (D.in_run) stop("a prompt's first token is drawn inside a run");
  Step s;
  s.given = true, s.n = 1, s.on[0] = 1, s.pos[0] = 0, s.slot[0] = p.slot;
  D.end_last = D.token(p.slot, 0);
  return queue_step(s, true);
}
void Model::prompt_end_keep(int i, int, int) { D.end_kept[i] = D.end_last; }
void Model::prompt_end_take(int i, int) { D.end_slot[D.slot] = D.end_kept[i]; }
uint64_t Model::prompt_end_sample(int, const Sampling&) {
  Step s;
  s.given = true, s.n = 1, s.on[0] = 1, s.pos[0] = 0, s.slot[0] = D.slot, s.token = D.end_slot[D.slot];
  return queue_step(s, true);
}
void Model::prefill_apart(bool) {}
void Model::prefill_from(int) {}
uint64_t Model::prefill_slice(int, int M, const Sampling* sp, int, const std::vector<int>&, bool, float, int set, int cut, runup::Cut) {
  if (D.pass[set].at) stop("a pass on the row set of a paused one");
  D.pass[set] = {D.slot, M, 0, 0, sp ? 20 : 0};
  return pass_to(cut, set);
}
void Model::prefill_drop(int set) {
  if (!D.pass[set].at) stop("no paused pass to let go of");
  if (D.slot != D.pass[set].slot) stop("a pass is let go of in another session");
  mix(D.log, 0xD0 + set), mix(D.log, D.pass[set].at);
  D.pass[set] = {};
  finish(D.steps.size(), "the end of a pass that was let go of");
}
uint64_t Model::prefill_resume(int cut, int set) {
  if (!D.pass[set].at) stop("no paused pass to go on with");
  return pass_to(cut, set);
}
void Model::set_ctl(uint64_t v) { S->ctl = v; }
float Model::gpu_ms(uint64_t) const { return 10.f; }
void Model::trim_history() {}
void Model::state_snap(int, int) {}
std::vector<int> Model::state_evicted() { return {}; }
void Model::vision_drain(int, bool) {}
static std::function<bool()> hook;
void Model::set_wait_hook(std::function<bool()> f) { hook = std::move(f); }
const SampleOut& Model::wait(uint64_t n) {
  if (hook && hook()) hook = nullptr;
  finish(n + 1, "the wait for a step");
  return D.out[n % ops::kOutSlots];
}
uint64_t Model::launch_spec(int, int pos0, const int32_t*, const Sampling&, const SpecCfg&) {
  Step s;
  s.given = true, s.n = 1, s.on[0] = 1, s.pos[0] = pos0, s.slot[0] = D.slot;
  return queue_step(s);
}
uint64_t Model::launch_verify(const Sampling&, const SpecCfg& c, int bound) {
  Step s;
  s.n = 1, s.on[0] = 1, s.pos[0] = bound, s.slot[0] = D.slot, s.yields = c.yields;
  return queue_step(s);
}
static Step of(const SpecBatch& b, bool given) {
  Step s;
  s.given = given, s.n = b.n, s.yields = b.cfg.yields;
  for (int k = 0; k < b.n; ++k) s.on[k] = b.on[k], s.pos[k] = given ? b.pos0[k] : b.bound[k], s.slot[k] = b.slot[k];
  return s;
}
uint64_t Model::launch_spec_batch(const SpecBatch& b) { return queue_step(of(b, true)); }
uint64_t Model::launch_verify_batch(const SpecBatch& b) { return queue_step(of(b, false)); }
void Model::spec_set_next(int n, const SpecNext* x) {
  finish(D.steps.size(), "the kept rows");
  for (int k = 0; k < n; ++k) D.next_rows[k] = x[k].rows, D.next_pos[k] = x[k].pos0;
}
void Model::engram_late(int, int, const int32_t*) {
  if (D.late) asked();  // a given step asked at its launch
}
void Model::engram_late_rows(int, const int32_t*, const int32_t*, const int32_t*) { asked(); }
void Model::engram_none() { asked(); }
void Model::ahead_drop(int) {}
bool Model::step_waits() const { return D.late; }
void Model::state_pin(const std::vector<int>& h, const std::vector<int>& live, const std::vector<int>& last) { D.used = h, D.live = live, D.last = last; }
Model::StorePins Model::state_pins() const { return {D.used, D.live, D.last}; }
uint64_t Model::store_digest() const { return P->digest(); }
bool Model::tenant_table_ok() const { return P->tn.consistent(P->led); }
void Model::lend_readings(uint64_t* numbers, uint64_t* free, uint64_t* lent, uint64_t* owed, uint64_t* change) const {
  *numbers = P->e.n, *free = P->e.free_n, *lent = (uint64_t)P->led.groups, *owed = (uint64_t)P->led.owed, *change = (uint64_t)P->d.change().phase;
}
int Model::tenant_lend(int id, int phase, int64_t mib) {
  Body& b = P->body[id];
  return phase == kLendBegin ? P->d.begin(id, b, (uint64_t)mib << 20) : P->d.poll(b);
}
}  // namespace model

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++fails;
}

struct Want {
  int at = 0, tenant = 0, groups = 0;  // from this many tokens on, the size the tenant goes to
};
// An image request: its lease in notes, `at` s from the start
// (< 0: behind the end of the one before)
struct Ask {
  lease::Size size;
  double at = -1.0;
  int notes = 8;
  double reply = 0.8;  // s it runs on behind its prompt's last piece
  enum Way { kDone, kClosed, kShrunk, kDead } way = kDone;  // how it ends; kShrunk: staged again at half its size
  uint64_t body = 0;  // the first note's F (0: an even part)
};
struct Case {
  int replies = 1, tokens = 300;
  std::vector<Want> wants;
  Script script;
  int cancel_at = 0;     // the first reply is cancelled at this many tokens
  int arrival_at = 0;    // another request pauses the run
  int arrives = 0;       // it comes inside the step behind so many tokens
  bool covered = true;   // a grow has its room without a command
  bool named = true;     // a command can name every request in flight
  int turn = 0;          // the runs are turns of so many steps
  int groups = 1;        // the entries take the steps in so many groups
  bool kept = false;     // a shared run starts from the rows its replies kept
  // image requests beside the replies (serve_leases)
  std::vector<Ask> asks;
  bool slices = false;   // the runs carry a prompt's layers
  int helper = 1;        // steps a helper takes to set a limit
  bool refuse_front = false;  // rank 0's helper raises no front-end line
  int refuse_rank = -1;  // refuses every raise, or with sets those behind so many
  int sets = -1;
  uint64_t lease_max = 64 * lend::kMiB, fe_top = 0, w_top = 0;  // the largest lease; the helpers' ranges (0: any)
  int area_looks = 0;    // looks until the work areas have room
  int prompt_at[2] = {}, prompt_rows[2] = {};  // the longest reply's tokens when a prompt comes; its rows
  bool at_once = false;  // read whole
  int gone_at[2] = {};   // the longest reply's tokens when that prompt's client leaves
  int waiter_gone_at = 0;  // and when a waiting request's does
  bool by_token = false;   // a cancel is looked for at a token only
  int ends = 0;          // serve_ends: the first read ends 1 with its pass, 2 later
};

// The replies, in runs of cmd.cpp's loops.
struct Replies {
  std::vector<std::vector<int32_t>> out;
  std::vector<runstart::Kept> kept;
  std::vector<char> done;
  srv::Watchdog& wd = *new srv::Watchdog(1000, *ring());  // never joined: the process leaves with _exit
  explicit Replies(int n) : out(n, std::vector<int32_t>(1, 7)), kept(n), done(n, 0) {}
  std::vector<int> open() const {
    std::vector<int> who;
    for (int k = 0; k < (int)done.size(); ++k)
      if (!done[k]) who.push_back(k);
    return who;
  }
  int longest() const {
    size_t most = 0;
    for (const auto& v : out) most = std::max(most, v.size());
    return (int)most;
  }
  static srv::Cmd plain(const Case& c) {
    srv::Cmd r{};
    r.spec = 1, r.ahead = 1, r.turn_steps = c.turn;
    return r;
  }
  // r: the run's plan; kBatchWindow: beside a prompt's read
  void run(const Case& c, srv::Cmd r, uint64_t& word, const std::function<void(int, int32_t)>& token, const std::function<void()>& hook) {
    const std::vector<int> who = open();
    const uint32_t window = std::exchange(r.flags, 0u) & srv::kBatchWindow;
    ++S->t.runs;
    D.in_run = true;
    std::vector<uint32_t> end(who.size());
    if (who.size() == 1) {
      const int k = who[0];
      r.op = srv::kCmdDecode, r.flags = srv::kYields, r.slot = k, r.handle = 41 + k, r.live[0] = 41 + k;
      r.pos0 = (int)out[k].size() - 1, r.tokens[0] = out[k].back(), r.max_new = c.tokens - (int)out[k].size(), r.limit = 1 << 20;
      const int rows = runstart::rows_of(kept[k], r.pos0, r.tokens[0], r.pos0 + r.max_new, runstart::kMost, true);
      if (rows > 1) r.rows = rows, std::copy(kept[k].tok, kept[k].tok + rows, r.tokens);
      srv::bcast(*ring(), r);
      srv::apply_ops(M(), r);
      const srv::DecodeEnd e = srv::decode_loop(M(), r, wd, [&](int, const model::SampleOut& o, int row) { out[k].push_back(o.row[row].token), token(k, o.row[row].token); }, hook);
      end[0] = e.why, kept[k] = e.kept;
    } else {
      std::vector<srv::BatchEntry> e(who.size());
      for (size_t i = 0; i < who.size(); ++i) {
        const int k = who[i];
        e[i].slot = k, e[i].handle = 41 + k, e[i].pos0 = (int)out[k].size() - 1, e[i].token = out[k].back(), e[i].max_new = c.tokens - (int)out[k].size(), e[i].limit = 1 << 20;
        r.live[i] = 41 + k;
      }
      r.op = srv::kCmdSpecBatch, r.n = (int)who.size(), r.slot = who[0], r.flags = srv::kBatchKeep | srv::kYields | window, r.groups = c.groups;
      std::vector<int> rows;
      for (size_t i = 0; i < who.size(); ++i) rows.push_back(runstart::rows_of(kept[who[i]], e[i].pos0, e[i].token, e[i].pos0 + e[i].max_new, runstart::kMost));
      if (c.kept && runstart::may_start(r.turn_steps, window != 0) && runstart::sum_of((int)rows.size(), 64, [&](int i) { return rows[(size_t)i]; }, rows.data())) {
        r.flags |= srv::kBatchKept, ++S->t.kept;
        for (size_t i = 0; i < who.size(); ++i) e[i].rows = rows[i], std::copy(kept[who[i]].tok + 1, kept[who[i]].tok + rows[i], e[i].drafts);
      }
      srv::bcast(*ring(), r);
      srv::apply_ops(M(), r);
      srv::bcast_payload(*ring(), e.data(), e.size() * sizeof e[0], 0);
      const std::vector<srv::DecodeEnd> d = srv::spec_batch_loop(M(), r, e, wd, [&](int i, const model::SampleOut& o, int row) { out[who[(size_t)i]].push_back(o.row[row].token), token(who[(size_t)i], o.row[row].token); }, nullptr, hook);
      for (size_t i = 0; i < who.size(); ++i) end[i] = d[i].why, kept[who[i]] = d[i].kept;
    }
    D.in_run = false;
    if (D.used.size() != who.size() || D.live.size() != who.size()) stop("the run's own pins are gone");
    if (word) M().set_ctl(0);
    for (size_t i = 0; i < who.size(); ++i)
      if (end[i] != srv::kEndPause && end[i] != srv::kEndTurn) done[who[i]] = 1;
  }
};

// Rank 0: the replies in runs, a change by the server's rules
void serve_case(const Case& c) {
  using W = lendpace::Why;
  const int n = c.replies + 2;  // the replies, then the prompts'
  Replies re(n);
  for (int k = c.replies; k < n; ++k) re.out[k].clear(), re.done[k] = 1;  // until they are read
  std::map<int, int> goal;
  size_t asked_for = 0;
  double now = 0, poll_at = 0, next_at = 0;
  bool cancelled = false, arrived = false, came_inside = false;
  bool came[2] = {}, reads[2] = {};  // the prompts
  bool gone[2] = {}, left_at[2] = {}, waiter = c.waiter_gone_at > 0, waiter_gone = false;
  uint64_t cancels = 0;
  double gone_t = 0;
  cancel::Looked looked;
  const il::SliceCost cost;
  const double room = 600 - 1.4 * kStepMs;
  const auto part = [&](int set) { return il::part_ms(cost.read_ms(c.prompt_rows[set]), kStepMs, 600); };
  const auto left = [&](int set) {
    const int at = M().prefill_paused(set);
    return il::rows_left(c.prompt_rows[set], 0, at ? c.prompt_rows[set] : 0, c.prompt_rows[set], 0, at);
  };
  const auto reading = [&] { return !reads[0] ? reads[1] ? 1 : -1 : reads[1] && left(1) < left(0) ? 1 : 0; };
  lendride::Rider rider;
  const auto size = [&](int id) { return P->tn.groups_of(id); };
  const auto total = [&] { return re.longest(); };
  const auto wants = [&] {  // the tenant whose change the server would begin: -1 none
    for (; asked_for < c.wants.size() && total() >= c.wants[asked_for].at; ++asked_for) goal[c.wants[asked_for].tenant] = c.wants[asked_for].groups;
    if (now < next_at) return -1;
    for (const auto& [id, g] : goal)
      if (g != size(id)) return id;
    return -1;
  };
  const auto next = [&](int id) {
    lendride::Next x;
    x.takes = rider.takes, x.tenant = id, x.begin = !P->d.active(), x.grow = id >= 0 && goal[id] > size(id), x.covered = c.covered;
    return x;
  };
  const auto answer = [&](int id, int st) {
    if (st == tenant::kPending) poll_at = now + 5;
    if (st == tenant::kDone) ++S->t.lands;
    if (st == tenant::kBusy) ++S->t.busy, next_at = now + 20;
    if (st == tenant::kFailed) ++S->t.failures, goal[id] = size(id);
  };
  const auto command = [&](srv::Cmd& x) {
    if (P->d.active()) return x.tenant = P->d.change().id, x.rows = model::Model::kLendPoll, true;
    const int id = wants();
    if (id < 0) return false;
    return x.tenant = id, x.rows = model::Model::kLendBegin, x.pos0 = goal[id], true;
  };
  srv::lend_ride_set({
      [&](srv::Cmd& x, memlimit::Fe&) {
        x.op = srv::kCmdLend, x.live[0] = 41;
        const bool rides = command(x) && lendride::rides(next(x.tenant));
        S->t.empty += !rides || !c.named;
        return rider.begin(rides, rides && c.named, srv::now_s());
      },
      [&](const srv::Cmd& x, int st) {
        ++S->t.rides;
        if (rider.end(x.tenant, st, srv::now_s())) answer(x.tenant, st);
      },
      nullptr});
  while (!re.open().empty() || reading() >= 0) {
    // between two runs
    ++now;
    if (rider.waits()) answer(rider.left.tenant, rider.left.status), rider.left = {};
    for (const int i : {0, 1}) {  // the requests whose clients left
      if (!gone[i]) continue;
      if (M().prefill_paused(i)) {
        srv::Cmd f{};
        f.op = srv::kCmdPrefill, f.slot = c.replies + i, f.rows = c.prompt_rows[i], f.rows_set = i, f.handle = 41 + f.slot, f.flags = srv::kPfResume | srv::kPfDrop;
        srv::bcast(*ring(), f);
        srv::apply_ops(M(), f);
        srv::run_prefill(M(), f);
        ++S->t.drops;
      } else if (!reads[i]) {
        continue;
      }
      gone[i] = false, reads[i] = true, S->t.gone_ms = std::max(S->t.gone_ms, D.clock - gone_t);
    }
    if (waiter_gone) waiter = waiter_gone = false, S->t.gone_ms = std::max(S->t.gone_ms, D.clock - gone_t);
    srv::Cmd x{};
    x.op = srv::kCmdLend;
    if ((!P->d.active() || now >= poll_at) && command(x)) {
      srv::bcast(*ring(), x);
      srv::apply_ops(M(), x);
      answer(x.tenant, srv::run_lend(M(), x));
    }
    if (const int set = reading(); set >= 0) {  // the prompt's next part, by serve.cpp's rules
      const il::Part p{c.prompt_rows[set], 0, 20, 20};
      const int at = M().prefill_paused(set), cut = c.at_once || re.open().empty() ? 0 : il::next_cut(cost, p, at, true, il::part_room(part(set), room), false);
      const int k = c.replies + set;
      srv::Cmd f{};
      f.op = srv::kCmdPrefill, f.slot = k, f.rows = c.prompt_rows[set], f.rows_set = set, f.cut = cut, f.handle = 41 + k;
      f.flags = at ? srv::kPfResume : srv::kPfSample | srv::kPfCed;
      srv::bcast(*ring(), f);
      srv::apply_ops(M(), f);
      const uint64_t id = srv::run_prefill(M(), f);
      if (M().prefill_paused(set) != cut) stop("a slice ended at " + std::to_string(M().prefill_paused(set)) + ", not at " + std::to_string(cut));
      if (cut) {
        M().drain();
      } else {
        S->t.first[set] = D.clock, reads[set] = false, D.timed = reading() >= 0;
        re.out[k] = {M().wait(id).row[0].token}, re.done[k] = 0;
        M().drain();
      }
    }
    // a run
    const std::vector<int> who = re.open();
    if (who.empty()) continue;
    uint64_t word = 0;
    W why = W::None;
    bool pausing = false, inside = false;
    srv::Cmd r = Replies::plain(c);
    int to = 0;  // the layer the run's slices end at
    const int set = reading();
    if (set >= 0) {
      const il::Part p{c.prompt_rows[set], 0, 20, 20};
      const int at = M().prefill_paused(set);
      const il::Slices in = at ? il::run_slices(cost, p, at, std::min(part(set), room)) : il::Slices{};
      r.turn_steps = 1, r.flags = srv::kBatchWindow;
      if (in.end > at) {
        r.weave_slot = c.replies + set, r.weave_set = set, r.weave_to = to = in.end, r.weave_rate = std::min(in.rate, il::weave_rate(cost, c.prompt_rows[set], 10, kStepMs, 600));
        r.turn_steps = il::weave_steps(r.weave_rate, in.end - at) + 1, r.ahead = 0, ++S->t.woven;
      }
    }
    rider.run(true, to > 0);
    const auto hook = [&] {
      ++now;
      if (pausing) return;
      lendpace::State s;
      s.now = now, s.poll_at = poll_at, s.change_active = P->d.active();
      const int id = s.change_active ? P->d.change().id : wants();
      s.begin_wanted = !s.change_active && id >= 0;
      s.ride_asked = rider.asked, s.answer_waits = rider.waits();
      s.rides = lendpace::change_due(s) && !s.ride_asked && !s.answer_waits && lendride::rides(next(id));
      if (lendpace::ride_due(s)) {
        rider.asked = true, M().set_ctl(word ^= srv::kCtlLend);
        return;
      }
      why = lendpace::pause_why(s);
      if (why != W::None) pausing = true, M().set_ctl(word |= srv::kCtlPause);
    };
    const auto look = [&] {
      if (!pausing && looked.ends_run(cancels, [&] { return gone[0] || gone[1] || waiter_gone; })) pausing = true, M().set_ctl(word |= srv::kCtlPause);
    };
    D.wait_hook = [&] {  // the clients that leave do so while a step runs
      for (const int i : {0, 1})
        if (c.gone_at[i] && reads[i] && !left_at[i] && total() >= c.gone_at[i]) left_at[i] = gone[i] = true, ++cancels, gone_t = D.clock;
      if (waiter && !waiter_gone && total() >= c.waiter_gone_at) waiter_gone = true, ++cancels, gone_t = D.clock;
      if (to > 0 && !c.by_token) look();
    };
    const auto token = [&](int k, int32_t) {
      if (c.cancel_at && !cancelled && k == 0 && total() >= c.cancel_at) cancelled = true, M().set_ctl(word |= who.size() == 1 ? 1ull : ctlw::entry_bit(0));
      if (inside && !pausing) pausing = true, M().set_ctl(word |= srv::kCtlPause);  // at the step's end
      if (c.arrival_at && !arrived && total() >= c.arrival_at) arrived = true, pausing = true, M().set_ctl(word |= srv::kCtlPause);
      for (const int i : {0, 1})
        if (c.prompt_rows[i] && !came[i] && total() >= c.prompt_at[i]) came[i] = reads[i] = true, pausing = true, M().set_ctl(word |= srv::kCtlPause);
      look();
      if (set >= 0) ++S->t.window_tokens;
    };
    const size_t steps0 = D.steps.size(), gone0 = D.gone;
    size_t over = 0;  // the steps over when it came
    if (c.arrives && !came_inside)
      M().set_wait_hook([&] {
        if (total() < c.arrives) return false;
        inside = came_inside = true, over = D.read;
        splitpace::PauseIn o;
        o.submit = o.admissible = true;
        if (splitpace::arrival_ends(o, D.read == steps0)) pausing = true, M().set_ctl(word |= srv::kCtlPause);
        return true;
      });
    re.run(c, r, word, token, hook);
    D.wait_hook = nullptr;
    if (inside && D.steps.size() > over + 1) S->t.fed = D.steps.back().given;
    if (inside) S->t.waited = (int)(D.steps.size() - over - (D.gone - gone0)), S->t.before = (int)(over - steps0);
    D.timed = reading() >= 0;
    if (set >= 0) S->t.window_steps += (int)(who.size() * (D.steps.size() - steps0)), ++S->t.window_runs;
    if (to && M().prefill_paused(set) < to) ++S->t.ended;
    if (to && M().prefill_paused(set) > to) stop("a run's slices went past their end");
    rider.over();
    if (why == W::Change || why == W::Begin) ++S->t.stops;
  }
  for (size_t k = 0; k < re.out.size(); ++k)
    for (const int32_t t : re.out[k]) mix((int)k < c.replies ? S->t.reply : S->t.prompt, (uint64_t)t);
  S->t.groups[0] = size(lend::kTenantMedia), S->t.groups[1] = size(lend::kTenantWork);
  srv::bcast(*ring(), srv::Cmd{});
}

// Rank 0 with image requests, by the server's rules
constexpr uint64_t kIdle = 128ull << 20, kFront = 840ull << 20;
void serve_leases(const Case& c) {
  using W = lendpace::Why;
  constexpr double kStep = 0.025;
  constexpr int kAreas = 2, kPieces = 7;
  Replies re(c.replies);
  lease::Table table(c.lease_max);
  memlimit::Pace pace;
  lendride::Rider rider;
  double now = 0, poll_at = 0;
  std::array<double, 128> unasked{};
  int64_t media_goal = 0, limit_mib = 0, work_goal = 0;
  std::pair<int64_t, uint64_t> target;
  bool ask_new = false, short_media = false, short_work = false, room = c.covered, grow = false;
  int looks = 0;
  // the front-end: notes, SUBMIT, the prompt in pieces, a reply
  struct Img {
    int notes = 0, pieces = 0;
    bool asked = false, shrunk = false, submitted = false, arrived = false, admitted = false, ended = false;
    double first = 0, granted_at = 0, admitted_at = 0, ended_at = 0;
    bool waits() const { return arrived && !admitted && !ended; }
    bool piece_due(double t) const { return admitted && !ended && pieces < kPieces && t >= admitted_at + 0.2 * (pieces + 1); }
  };
  std::vector<Img> img(c.asks.size());
  struct Note {
    size_t k;
    lease::Size size;
    bool last;
  };
  std::vector<Note> inbox;
  const auto answers = [&] {
    for (const lease::Effect& e : table.take_effects())
      if (e.kind == lease::Effect::kFrame && e.st.state == fe::kStagedGranted) img[e.req - 1].asked = false, img[e.req - 1].granted_at = now;
  };
  const auto size = [&](int id) { return P->tn.groups_of(id); };
  const auto held = [&] { return (uint64_t)P->d.staying(lend::kTenantMedia) * lend::kMiB; };
  const auto fits = [&](auto bytes) { return table.book().grantable(bytes); };
  const auto broken = [&](const std::string& what) {
    if (!S->t.broken++) std::snprintf(S->t.what, sizeof S->t.what, "%s at %.3f s", what.c_str(), now);
  };
  const auto stays = [&] {
    const tenant::Change& ch = P->d.change();
    return (uint64_t)(ch.phase == 2 && ch.id == lend::kTenantMedia ? ch.target_groups : size(lend::kTenantMedia)) * lend::kMiB;
  };
  const auto check_order = [&] {
    const uint64_t granted = table.book().held_bytes(), fe = table.book().fe_held();
    if (granted > stays()) broken("granted " + std::to_string(granted) + " bytes of " + std::to_string(stays()) + " that stay with tenant 2");
    for (int r = 0; r < 4; ++r)
      if (S->limit[r] < kIdle + granted - fe) broken("rank " + std::to_string(r) + "'s worker may use " + std::to_string(granted - fe) + " bytes on a limit of " + std::to_string(S->limit[r] - kIdle));
    if (S->front < kFront + fe) broken("the front-end holds " + std::to_string(fe) + " bytes on a line of " + std::to_string(S->front - kFront));
  };
  const auto next_book = [&] { return table.book().next(pace.lendable(0)); };
  const auto want_bytes = [&] {
    const lease::Book b = next_book();
    return (uint64_t)lend::media_plan(memlimit::tenant_want(b.held_size().paged(), b.fe_largest(), true), 0, 0, 1 << 30, lend::kMiB).groups * lend::kMiB;
  };
  const auto front = [&] {
    const auto over = [&] { return std::count_if(img.begin(), img.end(), [](const Img& x) { return x.ended; }); };
    const auto before = over();
    for (size_t k = 0; k < img.size(); ++k) {
      Img& x = img[k];
      const Ask& a = c.asks[k];
      const uint64_t id = k + 1;
      if (x.ended) continue;
      if ((x.admitted && x.pieces == kPieces && now >= x.admitted_at + 0.2 * kPieces + a.reply) || (x.notes && !table.has(id, id))) {
        if (x.admitted) table.request_end(id, id);
        else ++S->t.refused;
        x.ended = true, x.ended_at = now;
        continue;
      }
      if (a.at < 0 && k && !img[k - 1].ended) continue;
      const double start = a.at >= 0 ? a.at : k ? img[k - 1].ended_at - a.at : 0.5;
      if (x.notes < a.notes && now >= start + 2 * kStep * x.notes && !(a.body && x.notes && (x.asked || now < x.granted_at + 0.4))) {
        if (!x.notes) x.first = now;
        ++x.notes, x.asked = true;
        const auto part = [&](uint64_t b) { return b * x.notes / a.notes; };
        const bool body = a.body && x.notes < a.notes;
        inbox.push_back({k, body ? lease::Size{a.body, 0, 0} : lease::Size{part(a.size.f), part(a.size.e), part(a.size.w)}, x.notes == a.notes});
      } else if (x.notes == a.notes && !x.submitted && std::none_of(inbox.begin(), inbox.end(), [&](const Note& n) { return n.k == k; }) && table.peek(id, id, false, 0, true, false) == lease::Admit::Go) {
        if (a.way == Ask::kShrunk && !x.shrunk) {
          x.shrunk = true, inbox.push_back({k, {a.size.f / 2, a.size.e / 2, a.size.w / 2}, false});
          continue;
        }
        if (a.way == Ask::kClosed || a.way == Ask::kDead) {
          if (a.way == Ask::kDead) table.conn_dead(id);
          else inbox.push_back({k, {}, false});
          x.ended = true, x.ended_at = now, ++S->t.closed;
          continue;
        }
        x.submitted = true, S->t.wait_s[k % 8] = now - x.first;
      }
    }
    S->t.twice += over() - before > 1;
  };
  const auto any = [&](auto f) { return std::any_of(img.begin(), img.end(), f); };
  const auto stages = [&] {
    const bool waited = table.book().waiting() > 0;
    for (const Note& n : inbox) table.stage(n.k + 1, n.k + 1, n.size, n.last, now);
    inbox.clear();
    ask_new = ask_new || (!waited && table.book().waiting() > 0);
  };
  const auto grant = [&] { table.grant(pace.lendable(held())), answers(), check_order(); };
  const auto goals = [&] {
    const memlimit::MediaSteer m = memlimit::media_steer(held(), want_bytes(), true, pace.hold);
    media_goal = m.goal_mib, limit_mib = m.limit_mib;
    const lease::Areas a = lease::areas_goal(table.any_may_encode(), any([](const Img& x) { return x.waits(); }) || table.any_wants_areas(), size(lend::kTenantWork) == kAreas);
    work_goal = a == lease::Areas::Take ? kAreas : a == lease::Areas::GiveBack ? 0 : size(lend::kTenantWork);
  };
  const auto limits_due = [&] { return pace.due(now, table.open() > 0 || held() > 0, table.book().waiting() > 0, limit_mib, held(), fits); };
  const auto limits_ask = [&](srv::Cmd& x, memlimit::Fe& fe) {
    pace.next_at = now + 1.0;
    goals();
    const lease::Book &b = table.book(), n = next_book();
    x.op = srv::kCmdLimits, x.pos0 = (int32_t)limit_mib;
    fe = {n.fe_held(), b.fe_held(), b.held_bytes(), n.fe_largest(), n.held_bytes()}, target = {limit_mib, n.fe_held()};
  };
  const auto settle = [&] {
    if (pace.down) table.unavailable(now, pace.down_since);
    grant(), goals();
  };
  const auto begin_id = [&] {
    short_media = media_goal > size(lend::kTenantMedia) && !room;
    short_work = work_goal > size(lend::kTenantWork) && looks < c.area_looks;
    if (media_goal != size(lend::kTenantMedia) && !short_media) return (int)lend::kTenantMedia;
    return work_goal != size(lend::kTenantWork) && !short_work ? (int)lend::kTenantWork : -1;
  };
  const auto change = [&](srv::Cmd& x, int id) {
    const int64_t goal = id == lend::kTenantMedia ? media_goal : work_goal;
    x.op = srv::kCmdLend, x.tenant = id, x.rows = P->d.active() ? model::Model::kLendPoll : model::Model::kLendBegin, x.pos0 = P->d.active() ? 0 : (int32_t)goal;
    grow = goal > size(id), poll_at = now + 0.1;
  };
  const auto answer = [&](int id, int st) {
    if (st == tenant::kPending) poll_at = now + (id == lend::kTenantMedia && !grow ? 0 : 0.05);
    if (st != tenant::kDone) return;
    ++S->t.lands;
    if (id != lend::kTenantMedia) return;
    if (grow) return void(pace.next_at = 0);
    for (int r = 0; r < 4; ++r)
      if (r != pace.down_rank && S->limit[r] - kIdle + (r ? 0 : S->front - kFront) > held()) broken("groups given back under rank " + std::to_string(r) + "'s limits");
    check_order();
  };
  const auto next = [&](int id) {
    lendride::Next x;
    x.takes = rider.takes, x.tenant = id, x.begin = !P->d.active(), x.grow = true, x.covered = true;
    return x;
  };
  srv::lend_ride_set({
      [&](srv::Cmd& x, memlimit::Fe& fe) {
        if (rider.limits() && limits_due()) return stages(), limits_ask(x, fe), rider.begin(true, true, srv::now_s());
        if (!P->d.active()) goals();
        const int id = P->d.active() ? P->d.change().id : begin_id();
        const bool rides = lendride::rides(next(id));
        if (rides) change(x, id);
        return rider.begin(rides, rides, srv::now_s());
      },
      [&](const srv::Cmd& x, int st) {
        ++S->t.rides;
        if (rider.end(x.tenant, st, srv::now_s())) answer(x.tenant, st);
      },
      [&](const memlimit::Applied* all) {
        ++S->t.gathers;
        rider.gathered(srv::now_s()), pace.answer(all, 4, now, target, held(), fits), settle();
      }});
  while (!re.open().empty()) {
    // a pass of the loop
    now += 0.001;
    stages();
    if (limits_due()) {
      srv::Cmd x{};
      memlimit::Fe fe;
      memlimit::Applied all[4];
      limits_ask(x, fe);
      srv::bcast(*ring(), x), srv::apply_ops(M(), x), srv::run_limits(*ring(), x, fe, all);
      ++S->t.between, pace.answer(all, 4, now, target, held(), fits);
    }
    settle();
    for (size_t k = 0; k < img.size(); ++k) {
      Img& x = img[k];
      if (x.submitted && !x.admitted && !x.ended) {
        x.arrived = true;
        if (table.admit(k + 1, k + 1, false, 0, size(lend::kTenantWork) == kAreas) == lease::Admit::Go) x.admitted = true, x.admitted_at = now, ++S->t.admitted;
      } else if (x.piece_due(now)) {
        now += 0.05;
        if (++x.pieces == kPieces) table.encode_done(k + 1, k + 1);
      }
    }
    goals();
    if (rider.waits()) answer(rider.left.tenant, rider.left.status), rider.left = {};
    int id = P->d.active() ? (now >= poll_at ? P->d.change().id : -1) : begin_id();
    if (!P->d.active() && id < 0) room = room || short_media, looks += short_work, ask_new = false;  // the loop makes the room
    if (id >= 0) {
      srv::Cmd x{};
      change(x, id);
      srv::bcast(*ring(), x), srv::apply_ops(M(), x), answer(id, srv::run_lend(M(), x));
    }
    // a run
    uint64_t word = 0;
    bool pausing = false;
    int* cause = nullptr;
    rider.run(true, c.slices);
    const auto hook = [&] {
      now += kStep;
      front();
      const bool waited = table.book().waiting() > 0;
      if (!inbox.empty()) stages();
      if (table.book().waiting() > 0) grant();
      const bool asks = !waited && table.book().waiting() > 0 && !rider.limits();
      answers(), check_order();
      for (uint64_t g = 0; g < unasked.size(); ++g) {  // group g + 1 stays, and since when nobody asks for it
        if (want_bytes() > g * lend::kMiB) unasked[g] = 0;
        else if (unasked[g] == 0) unasked[g] = now;
        else if (stays() > g * lend::kMiB) S->t.idle_s = std::max(S->t.idle_s, now - unasked[g]);
      }
      if (pausing) return;
      lendpace::State s;
      s.now = now, s.poll_at = poll_at, s.change_active = P->d.active();
      goals();
      const int begin = s.change_active ? -1 : begin_id();
      s.begin_wanted = begin >= 0;
      for (size_t k = 0; k < img.size(); ++k) s.admission_due = s.admission_due || (img[k].waits() && table.peek(k + 1, k + 1, false, 0, size(lend::kTenantWork) == kAreas) != lease::Admit::Wait);
      if (table.book().waiting() == 0) ask_new = false;
      if (rider.limits()) s.limits_due = limits_due(), s.lease_due = !s.change_active && ask_new && (short_media || short_work);
      else s.lease_due = asks || fits(pace.lendable(held())) || pace.ask_due(now, held(), fits);
      s.ride_asked = rider.asked, s.answer_waits = rider.waits();
      s.rides = lendpace::change_due(s) && !s.ride_asked && !s.answer_waits && lendride::rides(next(s.change_active ? P->d.change().id : begin));
      const W why = lendpace::pause_why(s);
      if (any([&](const Img& x) { return (x.submitted && !x.arrived && !x.ended) || x.piece_due(now); })) pausing = true;  // a SUBMIT, or the next piece's turn
      else if (lendpace::ride_due(s)) return rider.asked = true, M().set_ctl(word ^= srv::kCtlLend);
      else if (why == W::Admission) cause = &S->t.admission;
      else if (why == W::Lease) cause = asks ? &S->t.note : rider.limits() ? &S->t.room : fits(pace.lendable(held())) ? &S->t.grant : pace.raise_due(held(), fits) ? &S->t.raise : &S->t.read;
      else if (why != W::None) cause = &S->t.stops;
      if (cause) ++*cause, pausing = true;
      if (pausing) M().set_ctl(word |= srv::kCtlPause);
    };
    re.run(c, Replies::plain(c), word, [](int, int32_t) {}, hook);
    rider.over();
  }
  for (const auto& v : re.out)
    for (const int32_t t : v) mix(S->t.reply, (uint64_t)t);
  S->t.groups[0] = size(lend::kTenantMedia), S->t.groups[1] = size(lend::kTenantWork);
  srv::bcast(*ring(), srv::Cmd{});
}

// Rank 0: a read whose pass another read finished.
void serve_ends(const Case& c) {
  keptend::Table table;
  keptend::Mark mark;
  uint64_t sampled = 0, own = 0;
  const auto command = [&](srv::Cmd x) {
    srv::bcast(*ring(), x);
    srv::apply_ops(M(), x);
    return x;
  };
  const auto pass = [&](int slot, uint32_t flags, int cut) {
    srv::Cmd x{};
    x.op = srv::kCmdPrefill, x.slot = slot, x.rows = 1500, x.cut = cut, x.flags = flags;
    const uint64_t id = srv::run_prefill(M(), command(x));
    int32_t t = -1;
    if (id != ~0ull) t = M().wait(id).row[0].token, ++sampled;
    M().drain();
    return t;
  };
  const auto end = [&] {
    if (!keptend::keeps(1500, 0, {1500}, own == sampled)) return;
    mark = table.take(1500, 0);
    srv::Cmd x{};
    x.op = srv::kCmdState, x.slot = 0, x.ops[x.n_ops++] = {srv::kStEndKeep, 41, mark.row, 1500};
    command(x);
  };
  const uint32_t whole = srv::kPfSample | srv::kPfCed;
  pass(0, whole, 7);
  const int32_t first = pass(0, srv::kPfResume, 0);  // finished for the other
  own = sampled;
  if (c.ends == 1) end();
  pass(1, whole, 0);
  if (c.ends == 2) end();
  int32_t again = -1;
  if (const int row = table.row(mark, 1500); row >= 0) {
    srv::Cmd x{};
    x.op = srv::kCmdPromptEnd, x.slot = 0, x.pos0 = 1500, x.rows = 1, x.ops[x.n_ops++] = {srv::kStEndTake, 41, row, 1500};
    command(x);
    again = M().wait(M().prompt_end_sample(x.pos0, x.sp)).row[0].token, ++S->t.kept;
  } else {
    again = pass(0, whole, 0);
  }
  S->t.prompt = again == first;
  srv::bcast(*ring(), srv::Cmd{});
}

struct Result {
  Tally s;
  std::string why;
  bool ok() const { return why.empty(); }
};
Result run(const Case& c) {
  new (S) Shared();
  for (auto& l : S->limit) l = kIdle;
  S->front = kFront;
  std::fflush(stdout);
  pid_t pid[4];
  for (int r = 0; r < 4; ++r)
    if (!(pid[r] = fork())) {
      R = r, F = c.script, P = new Pool;
      g_die_handler = +[](const std::string& m) { stop(m); };
      srv::split_ride_init(ring());
      if (!c.asks.empty()) {
        const std::string sock = "/tmp/lend_ride_test." + std::to_string(getppid()) + "." + std::to_string(r);
        G = new Gate, G->delay = c.helper;
        Helper* h = new Helper(sock, [] { G->enter(G->delay); }, [r](uint64_t v) { S->limit[r] = v; }, [](uint64_t v) { S->front = v; });
        if (c.refuse_rank == r) h->refuse_raise = c.sets < 0, h->sets_left = c.sets;
        h->on_read = [] { G->enter(1); };
        h->refuse_front_raise = c.refuse_front;
        if (c.fe_top) h->front_max = kFront + c.fe_top;
        if (c.w_top) h->worker_max = kIdle + c.w_top;
        srv::g_limiter = new memlimit::Limiter(sock, kIdle, r == 0, kFront, [] { return G->now(); });  // rank 0's helper limits the front-end too
      }
      if (r == 0) {
        c.ends ? serve_ends(c) : c.asks.empty() ? serve_case(c) : serve_leases(c);
      } else {
        srv::follow(M(), *ring(), *new srv::Watchdog(1000, *ring()), r);
      }
      S->digest[r] = P->digest();
      mix(S->digest[r], D.log);
      if (r == 0) S->t.launches = D.log;
      unlink(("/tmp/lend_ride_test." + std::to_string(getppid()) + "." + std::to_string(r)).c_str());
      std::fflush(stdout);
      _exit(0);
    }
  std::string dead;
  for (int r = 0; r < 4; ++r) {
    int st = 0;
    waitpid(pid[r], &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st)) dead += " " + std::to_string(r) + (WIFSIGNALED(st) ? " (signal " + std::to_string(WTERMSIG(st)) + ")" : "");
  }
  Result x;
  x.s = S->t;
  if (S->failed) x.why = S->why[S->failed - 1];
  else if (!dead.empty()) x.why = "ranks that died:" + dead;
  else if (S->digest[0] != S->digest[1] || S->digest[0] != S->digest[2] || S->digest[0] != S->digest[3]) x.why = "the ranks' pools differ";
  return x;
}
std::string told(const Result& r) {
  char b[200];
  std::snprintf(b, sizeof b, " (runs %d, ended by a change %d, commands inside a run %d, landed %d%s%s)", r.s.runs, r.s.stops, r.s.rides, r.s.lands, r.ok() ? "" : "; ", r.why.c_str());
  return b;
}

std::string leases(const Result& r) {
  char b[420];
  std::snprintf(b, sizeof b, " (runs ended by a new ask %d, a grant %d, a raise %d, a read-back %d, room %d, a change %d, an admission %d; gathers inside runs %d, between %d; admitted %d, refused %d%s%s%s%s)",
                r.s.note, r.s.grant, r.s.raise, r.s.read, r.s.room, r.s.stops, r.s.admission, r.s.gathers, r.s.between, r.s.admitted, r.s.refused, r.s.broken ? "; BROKEN: " : "", r.s.what, r.ok() ? "" : "; ", r.why.c_str());
  return b;
}

constexpr int kMedia = lend::kTenantMedia, kWork = lend::kTenantWork;

}  // namespace

int main() {
  S = static_cast<Shared*>(mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  for (const int kind : {0, 1, 2, 3, 4, 5}) {
    const int n = kind & 1 ? 3 : 1, early = kind / 2;
    const std::string who = std::string(n == 1 ? "one reply" : "three replies") + (early == 0 ? ": " : early == 1 ? ", the word read early: " : ", the word read early every other step: ");
    Case plain;
    plain.replies = n, plain.script.early = early;
    const Result p = run(plain);
    check(p.ok() && p.s.runs == 1 && p.s.rides == 0, who + "no change: one run" + told(p));

    Case c = plain;  // an image request's take and give-back of both tenants
    c.wants = {{20, kMedia, 3}, {50, kWork, 2}, {110, kMedia, 0}, {160, kWork, 0}};
    c.script.polls = 2;
    const Result r = run(c);
    check(r.ok() && r.s.lands == 4 && r.s.groups[0] == 0 && r.s.groups[1] == 0, who + "a grow and a give-back of image staging and of the work areas land, four ranks alike" + told(r));
    check(r.ok() && r.s.stops == 0 && r.s.runs == 1, who + "red: begins, polls and landings end no run" + told(r));
    check(r.ok() && r.s.rides >= 4 * 4, who + "red: every begin and every poll rode" + told(r));
    check(r.ok() && r.s.reply == p.s.reply && r.s.launches == p.s.launches, who + "red: the same tokens from the same launches in the same order as with no change");

    c = plain, c.wants = {{20, kMedia, 3}}, c.script.busy = 1;
    const Result b = run(c);
    check(b.ok() && b.s.busy == 1 && b.s.lands == 1 && b.s.groups[0] == 3 && b.s.reply == p.s.reply, who + "a busy answer: asked again, it lands" + told(b));
    check(b.ok() && b.s.stops == 1, who + "red: the busy answer ends the run once, for the loop's follow-up" + told(b));

    c = plain, c.wants = {{20, kWork, 2}}, c.script.fail_rank = 2, c.script.polls = 2;
    const Result f = run(c);
    check(f.ok() && f.s.failures == 1 && f.s.groups[1] == 0 && f.s.reply == p.s.reply, who + "a body that fails on one rank: the groups are back on all" + told(f));
    check(f.ok() && f.s.stops == 1, who + "red: the failure ends the run once" + told(f));

    c = plain, c.wants = {{20, lend::kTenantEngram, 2}};
    const Result e = run(c);
    check(e.ok() && e.s.lands == 1 && e.s.rides == 0 && e.s.stops >= 2, who + "another tenant's change ends the run as before" + told(e));

    c = plain, c.wants = {{20, kMedia, 3}}, c.covered = false;
    const Result g = run(c);
    check(g.ok() && g.s.lands == 1 && g.s.stops >= 1, who + "a grow that needs a command for its room ends the run" + told(g));
    check(g.ok() && g.s.stops == 1, who + "red: and its polls ride" + told(g));

    // every place of the flip against every end of the run
    int bad = 0, stops = 0;
    std::string first;
    for (int at = 270; at < 300 && !bad; ++at) {
      c = plain, c.wants = {{at, kMedia, 3}}, c.script.polls = 1;
      const Result x = run(c);
      if (!x.ok() || x.s.reply != p.s.reply) ++bad, first = first.empty() ? told(x) : first;
      stops += x.s.stops;
    }
    check(bad == 0, who + "a run that ends while a change is asked for or under way" + first);
    check(stops == 0, who + "red: and no run ended for it");
    bad = 0, first.clear();
    for (int at = 60; at < 80 && !bad; ++at) {
      c = plain, c.wants = {{66, kMedia, 3}}, c.script.polls = 2, c.cancel_at = at;
      const Result x = run(c);
      if (!x.ok() || (n > 1 && x.s.lands != 1)) ++bad, first = first.empty() ? told(x) : first;
    }
    check(bad == 0, who + "a reply cancelled at any step of a change" + first);
    bad = 0, first.clear();
    for (int at = 60; at < 80 && !bad; ++at) {
      c = plain, c.wants = {{66, kMedia, 3}}, c.script.polls = 2, c.arrival_at = at;
      const Result x = run(c);
      if (!x.ok() || x.s.lands != 1 || x.s.reply != p.s.reply || x.s.stops) ++bad, first = first.empty() ? told(x) : first;
    }
#ifndef PICO_LEND_STOPS
    check(bad == 0, who + "an arrival pauses the run at any step of a change, which lands once" + first);
#endif
  }
  {  // every rule of what rides, over every state
    int wrong = 0;
    for (int bits = 0; bits < 64; ++bits)
      for (const int id : {-1, (int)lend::kTenantWindows, (int)lend::kTenantEngram, kMedia, kWork, (int)lend::kTenantPrefill, 15}) {
        lendride::Next x;
        x.takes = bits & 1, x.joining = bits & 2, x.begin = bits & 4, x.grow = bits & 8, x.covered = bits & 16, x.encoding = bits & 32, x.tenant = id;
        bool want = id == kMedia || id == kWork;
        if (!x.takes || x.joining) want = false;                             // no drafts, a prompt's layers, or a join under way
        if (x.begin && x.grow && !x.covered) want = false;                   // its room needs a command
        if (x.begin && !x.grow && id == kWork && x.encoding) want = false;   // the encoder still works on the areas
        wrong += lendride::rides(x) != want;
      }
    check(wrong == 0, "red: what rides, over 64 states of 7 tenants");
    lendride::Next x;
    x.takes = true, x.tenant = kWork;
    check(lendride::rides(x), "red: a poll rides");
    x.joining = true;
    check(!lendride::rides(x), "nothing rides while a join is under way");
    x.joining = false, x.begin = true, x.encoding = true;
    check(!lendride::rides(x), "the work areas do not go back while the encoder works");
    x.tenant = kMedia;
    check(lendride::rides(x), "red: image staging does");
  }
  {  // turns, two groups, kept rows, against every timing
    int cases = 0, bad = 0, stops = 0, kept = 0, inside = 0;
    std::string first;
    for (const int n : {1, 3, 20}) {
      Case plain;
      plain.replies = n, plain.groups = n > 16 ? 2 : 1;
      const Result p = run(plain);
      check(p.ok() && p.s.runs == 1, std::to_string(n) + " replies" + (n > 16 ? " in two groups" : "") + ": one run" + told(p));
      for (int turn = 0; turn <= 9; ++turn)
        for (const int early : {0, 1, 2})
          for (const bool from_kept : {false, true}) {
            if (from_kept && (n > 16 || !turn)) continue;  // two groups start with a row each
            Case c = plain;
            c.turn = turn, c.kept = from_kept, c.script.early = early, c.script.polls = 1;
            c.wants = {{30, kMedia, 3}, {90, kWork, 2}, {150, kMedia, 0}};
            const Result x = run(c);
            ++cases, stops += x.s.stops, kept += x.s.kept, inside += x.s.rides;
            if (!x.ok() || x.s.lands != 3 || x.s.reply != p.s.reply || x.s.groups[0] != 0 || x.s.groups[1] != 2)
              if (++bad, first.empty()) first = " (" + std::to_string(n) + " replies, turns of " + std::to_string(turn) + told(x) + ")";
          }
    }
    check(bad == 0, std::to_string(cases) + " cases of turns, groups and kept rows: three changes land, the replies are the same" + first);
    check(stops == 0 && inside > cases, "red: no run ended for them, " + std::to_string(inside) + " commands inside runs");
    check(kept > 0, "and " + std::to_string(kept) + " shared runs started from kept rows");
  }
  {  // a request for a ride that finds nothing to carry
    int bad = 0, stops = 0, empty = 0;
    for (int k = 0; k < 36; ++k) {
      Case c;
      c.replies = 3, c.script.early = k / 12, c.wants = {{60, kMedia, 3}, {61 + k % 12, kMedia, 0}, {150, kWork, 2}};
      const Result x = run(c);
      bad += !x.ok() || x.s.groups[0] != 0 || x.s.groups[1] != 2, stops += x.s.stops, empty += x.s.empty;
    }
    check(bad == 0 && stops == 0, "red: a change withdrawn before its step: the run's next one still rides (runs ended by a change: " + std::to_string(stops) + ")");
#ifndef PICO_LEND_STOPS
    check(empty > 0, "it happened " + std::to_string(empty) + " times");
#endif
    Case c;
    c.replies = 3, c.wants = {{60, kMedia, 3}}, c.named = false;
    const Result x = run(c);
    check(x.ok() && x.s.lands == 1 && x.s.stops >= 1 && x.s.empty <= x.s.stops, "more requests in flight than a command names: asked for once a run, then the run ends for it" + told(x));
  }
  // image requests beside the replies; a lease in sixteenths of
  // a group: the front-end's and rank 0's, the workers'
  const auto shape = [](int fe, int w) { return lease::Size{fe * lend::kMiB / 32, fe * lend::kMiB / 32, w * lend::kMiB / 16}; };
  const auto fine = [](const Result& r, size_t asks) { return r.ok() && !r.s.broken && (size_t)(r.s.admitted + r.s.closed) == asks && r.s.refused == 0; };
  const auto ends = [](const Result& r) { return r.s.note + r.s.grant + r.s.raise + r.s.read + r.s.room + r.s.stops; };
  {  // only their admissions end a run
    for (const int n : {1, 3}) {
      const std::string who = n == 1 ? "four image requests beside one reply" : "four image requests beside three replies";
      Case c;
      c.replies = n, c.tokens = 2200;
      const Result p = run(c);
      for (const int each : {1, 2}) {
        c.asks.assign(4, Ask{shape(2 * each, 8 * each)}), c.script.early = each;
        const Result r = run(c);
        const std::string tag = who + ", " + std::to_string(each) + (each == 1 ? " group each" : " groups each");
        check(fine(r, 4) && r.s.reply == p.s.reply, tag + ": all admitted, in order, the replies are the same" + leases(r));
        check(ends(r) == 0 && r.s.admission == 4, "red: " + tag + ": their admissions end four runs, nothing else ends one" + leases(r));
        check(r.s.groups[0] == 0 && r.s.groups[1] == 0 && r.s.idle_s <= 0.5, "red: " + tag + ": groups nobody asks for are back in the pool within " + std::to_string(r.s.idle_s) + " s");
      }
    }
  }
  {  // different shapes, behind each other and overlapping
    const lease::Size front = shape(12, 2), worker = shape(2, 13), small = shape(2, 2);
    struct Mix {
      const char* what;
      std::vector<lease::Size> sizes;
    };
    for (const Mix& m : {Mix{"the front-end's bytes, then the workers'", {front, worker}}, Mix{"the workers' bytes, then the front-end's", {worker, front}},
                         Mix{"a small one beside, then one of each", {small, front, worker}}, Mix{"two that end before the third", {worker, small, front}}})
      for (const int way : {1, 8, -1, -8}) {  // < 0: the runs carry a prompt's layers
        const int notes = std::abs(way);
        int cases = 0, bad = 0, stops = 0;
        double idle[2] = {0, 0};
        std::string first;
        for (int k = 0; k < 56; ++k)
          for (const int helper : {1, 5}) {
            Case c;
            c.replies = 3, c.tokens = 900, c.helper = helper, c.slices = way < 0;
            for (size_t i = 0; i < m.sizes.size(); ++i) c.asks.push_back({m.sizes[i], i + 1 < m.sizes.size() ? 0.5 + 0.1 * (double)i : 0.55 + 0.05 * k, notes, 0.1 + 0.1 * (double)i});
            const Result r = run(c);
            ++cases, stops += ends(r), idle[helper > 1] = std::max(idle[helper > 1], r.s.idle_s);
            if (!fine(r, c.asks.size()))
              if (++bad, first.empty()) first = " (the last at " + std::to_string(c.asks.back().at) + " s, " + std::to_string(helper) + " steps a limit" + leases(r) + ")";
          }
        check(bad == 0, std::string(m.what) + (notes == 1 ? ", asked whole" : ", asked image by image") + (way < 0 ? ", beside a prompt's layers: " : ": ") + std::to_string(cases) + " cases, " + std::to_string(bad) + " past a limit" + first);
        if (way > 0) check(stops == 0, "red: and no run ended for them but by the admissions");
        check(idle[0] <= 0.5 && idle[1] <= 1.0, "red: no groups nobody asks for longer than " + std::to_string(idle[0]) + " s, " + std::to_string(idle[1]) + " s where a limit takes 0.125 s to set");
      }
  }
  {  // every way a lease's bytes go, another ask waiting or coming
    const lease::Size front = shape(12, 2), worker = shape(2, 13);
    for (const auto& [way, what] : {std::pair{Ask::kClosed, "closed before its SUBMIT"}, std::pair{Ask::kShrunk, "staged again at half its size"}, std::pair{Ask::kDead, "its connection dead"}, std::pair{Ask::kDone, "its reply over"}}) {
      int bad = 0, twice = 0;
      std::string first;
      for (const int kind : {0, 1, 2, 3})
        for (int k = 0; k < 24; ++k) {
          const bool turned = kind & 1, together = kind & 2;
          Case c;
          c.replies = 3, c.tokens = 900;
          c.asks = {{turned ? worker : front, 0.5, 1, 0.1, way}, {turned ? worker : front, together ? 0.5 : 0.6, together ? 1 : 2, 0.1, way}, {turned ? front : worker, 0.55 + 0.05 * k, 1, 0.1}};
          const Result r = run(c);
          twice += r.s.twice > 0;
          if (!fine(r, 3))
            if (++bad, first.empty()) first = " (the last at " + std::to_string(c.asks.back().at) + " s" + leases(r) + ")";
        }
      check(bad == 0, std::string("two leases, each ") + what + ", and a third of another shape: 96 cases, both at one step in " + std::to_string(twice) + ", " + std::to_string(bad) + " past a limit" + first);
      check(way == Ask::kShrunk || twice >= 24, "... both at one step in enough of them");
    }
  }
  {  // more asks than the helpers' ranges have room for
    const auto mib = [](uint64_t v) { return v * lend::kMiB / 178; };
    struct Many {
      const char* what;
      int n;
      uint64_t fe, w, body;
    };
    for (const Many& m : {Many{"12 of 250 MiB of F + E", 12, 250, 40, 0}, Many{"24 of 250", 24, 250, 40, 0}, Many{"4 of 800", 4, 800, 40, 0}, Many{"12 of 800", 12, 800, 40, 0},
                          Many{"4 whose bodies are held, then 800 each", 4, 800, 40, 40}, Many{"24 whose bodies of 130 fill the range, then 800 each", 24, 800, 40, 130},
                          Many{"10 of 1,000 MiB of W", 10, 20, 1000, 0}, Many{"20 of 1,000 MiB of W", 20, 20, 1000, 0}}) {
      Case c;
      c.replies = 3, c.tokens = m.n > 12 ? 5600 : 3600, c.lease_max = mib(1434), c.fe_top = memlimit::page_up(mib(2868)), c.w_top = memlimit::page_up(mib(8064));
      for (int i = 0; i < m.n; ++i) c.asks.push_back({{mib(m.fe), 0, mib(m.w)}, 0.5, m.body ? 2 : 1, 0.1, Ask::kDone, mib(m.body)});
      const Result r = run(c);
      check(fine(r, (size_t)m.n), std::string("more than the ranges hold, ") + m.what + ": every one granted in its turn" + leases(r));
    }
    Case c;
    c.replies = 3, c.tokens = 1600, c.lease_max = mib(1434), c.fe_top = memlimit::page_up(mib(600));
    c.asks = {{{mib(100), 0, mib(40)}, 0.5, 1, 0.3}, {{mib(800), 0, mib(40)}, 0.6, 1, 0.3}, {{mib(500), 0, mib(40)}, 0.7, 1, 0.3}, {{mib(500), 0, mib(40)}, 0.75, 1, 0.3}};
    const Result r = run(c);
    check(r.ok() && !r.s.broken && r.s.admitted == 3 && r.s.refused == 1, "an ask over the range is refused, those behind it are granted in turn" + leases(r));
  }
  {  // crowds of any shapes, ends, ranges and helpers
    uint64_t x = 0x9e3779b97f4a7c15ull;
    const auto rnd = [&](uint64_t m) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return m ? x % m : 0; };
    int bad = 0;
    std::string first;
    for (int k = 0; k < 150; ++k) {
      Case c;
      c.replies = 1 + (int)rnd(3), c.tokens = c.replies == 1 ? 1200 : 2600, c.helper = 1 + (int)rnd(6), c.slices = rnd(3) == 0, c.script.early = (int)rnd(3);
      c.lease_max = lend::kMiB * (1 + rnd(4));
      if (rnd(2)) c.fe_top = memlimit::page_up(c.lease_max + rnd(2 * c.lease_max));
      if (rnd(3) == 0) c.w_top = memlimit::page_up(c.lease_max + rnd(2 * c.lease_max));
      for (int n = 2 + (int)rnd(7); n > 0; --n) {
        const uint64_t fe = 1 + rnd(c.lease_max * 3 / 4), w = 1 + rnd(c.lease_max - fe);
        Ask a{{fe / 2, fe - fe / 2, w}, 0.5 + 0.025 * (double)rnd(80), 1 + (int)rnd(8), 0.05 * (double)rnd(12), (Ask::Way)rnd(4)};
        if (rnd(3) == 0) a.notes = 2, a.body = 1 + rnd(fe / 2);
        c.asks.push_back(a);
      }
      const Result r = run(c);
      if (!fine(r, c.asks.size()))
        if (++bad, first.empty()) first = " (case " + std::to_string(k) + leases(r) + ")";
    }
    check(bad == 0, "150 random crowds of image requests: " + std::to_string(bad) + " past a limit, stuck or refused" + first);
  }
  {  // asks that come together are granted together
    double wait[2] = {0, 0};
    for (const int n : {1, 8}) {
      Case c;
      c.replies = 3, c.tokens = 1200, c.asks.assign(n, Ask{shape(3, 5), 0.5, 1, 0.3});
      const Result r = run(c);
      check(fine(r, n) && ends(r) == 0, "red: " + std::to_string(n) + " at once: admitted, in order" + leases(r));
      wait[n > 1] = *std::max_element(r.s.wait_s, r.s.wait_s + n);
    }
    check(wait[1] <= wait[0] + 0.05, "red: eight wait for their leases as long as one: " + std::to_string(wait[1]) + " s, " + std::to_string(wait[0]) + " s");
  }
  {
    Case c;
    c.replies = 3, c.tokens = 900, c.asks = {{shape(2, 8)}}, c.helper = 1 << 30;
    const Result r = run(c);
    check(r.ok() && r.s.runs == 1 && r.s.gathers > 3 && r.s.admitted == 0 && !r.s.broken, "red: helpers that never answer: the run goes on to its end, gathers and all, and nothing is granted" + leases(r));
    c = {}, c.replies = 3, c.tokens = 2200, c.asks.assign(2, Ask{shape(2, 8)}), c.refuse_rank = 2;
    const Result f = run(c);
    check(f.ok() && f.s.refused == 2 && f.s.admitted == 0 && !f.s.broken, "a helper that refuses the raise: the asks that waited 5 s are refused" + leases(f));
    check(ends(f) == 0, "red: and no run ended for them");
    c.refuse_rank = -1, c.refuse_front = true;
    const Result q = run(c);
    check(q.ok() && q.s.refused == 2 && q.s.admitted == 0 && !q.s.broken, "red: one that refuses the front-end's line: refused too" + leases(q));
    c = {}, c.replies = 3, c.tokens = 3600, c.asks = {{shape(2, 8), 0.5}, {shape(4, 24), 1.5}}, c.refuse_rank = 2, c.sets = 2;  // its idle line and the first group
    const Result d = run(c);
    check(d.ok() && !d.s.broken && d.s.admitted == 1 && d.s.refused == 1, "a helper that sets nothing any more, its limit left raised: the ask that needs it is refused" + leases(d));
    check(d.s.groups[0] == 0 && d.s.idle_s <= 2 + memlimit::kDownS, "red: and every group is back in the pool once the helper is down, " + std::to_string(d.s.idle_s) + " s after nobody asks for it");
    c = {}, c.replies = 3, c.tokens = 1100, c.asks = {{shape(2, 8)}}, c.covered = false;
    const Result x = run(c);
    check(fine(x, 1) && x.s.room == (x.s.note ? 0 : 1), "an ask the pool has no room for ends the run once, for the loop to make it" + leases(x));
    c = {}, c.replies = 3, c.tokens = 1100, c.asks = {{shape(2, 6), 0.5}, {shape(2, 6), 2.0}}, c.area_looks = 2;
    const Result a = run(c);
    check(fine(a, 2) && a.s.room == (a.s.note ? 0 : 1), "an ask that comes while the work areas have no room ends the run once too" + leases(a));
    c = {}, c.replies = 3, c.tokens = 1100, c.asks = {{shape(2, 8)}}, c.slices = true;
    const Result w = run(c);
    check(fine(w, 1) && w.s.stops > 0, "runs that carry a prompt's layers: the changes end them" + leases(w));
    check(w.s.note + w.s.grant + w.s.raise + w.s.read == 0 && w.s.gathers > 0, "red: the limits' gathers do not");
  }
  {
    Case c;
    c.script.dies = true;
    const Result x = run(c);
    check(!x.ok(), "a rank that dies fails its case" + told(x));
  }
  {  // an arrival inside a step
    int runs = 0, bad = 0, first = 0, kept3 = 0, most = 0, least = 99, fed = 0;
    for (const int n : {1, 3})
      for (const bool kept : {false, true})
        for (int at = 1; at <= 60; ++at) {
          Case plain;
          plain.replies = n, plain.kept = kept;
          Case c = plain;
          c.arrives = at;
          const Result p = run(plain), x = run(c);
          ++runs, bad += !x.ok() || x.s.reply != p.s.reply;
          if (x.s.before < 2) {  // a run keeps three steps
            ++first, kept3 += x.s.before + x.s.waited == 3;
            continue;
          }
          fed += x.s.fed, most = std::max(most, x.s.waited - x.s.fed), least = std::min(least, x.s.waited - x.s.fed);
        }
    check(bad == 0, std::to_string(runs) + " runs ended by an arrival inside a step: the replies are the same");
    check(first > 0 && kept3 == first, "red: one in a run's first two steps leaves the replies three: " + std::to_string(kept3) + " of " + std::to_string(first));
    check(most == 1 && least == 1, "red: a later one waits for the running step alone: " + std::to_string(least) + " to " + std::to_string(most) + " steps, and " + std::to_string(fed) + " times for the last words of replies that ended in it");
  }
  {  // a short prompt in parts (red with -DPICO_SHORT_WHOLE)
    for (const int n : {1, 3})
      for (const int rows : {60, 300, 1200, 2600, 3500, 4200, 5500}) {
        Case plain;
        plain.replies = n;
        const Result p = run(plain);
        Case c = plain;
        c.prompt_at[0] = 60, c.prompt_rows[0] = rows, c.at_once = true;
        const Result whole = run(c);
        c.at_once = false;
        const Result x = run(c);
        char b[240];
        std::snprintf(b, sizeof b, "%d replies, a prompt of %d rows: %d slices, %d inside %d runs, the longest silence %.0f ms (at once %.0f), its first token after %.0f (%.0f)", n, rows, x.s.parts, x.s.inside, x.s.woven,
                      x.s.longest, whole.s.longest, x.s.first[0], whole.s.first[0]);
        check(p.ok() && whole.ok() && x.ok() && x.s.reply == p.s.reply && whole.s.reply == p.s.reply && x.s.prompt == whole.s.prompt, std::string(b) + ": every reply is the same" + (x.ok() ? "" : " " + x.why));
        check(x.s.longest <= 250 && x.s.longest < whole.s.longest && x.s.first[0] <= whole.s.first[0] + 200, "red: " + std::string(b));
        if (rows >= 2600) check(x.s.inside > 0 && x.s.woven > 0, "red: and part of it lies inside a run");
        else check(x.s.parts == 2 && x.s.inside == 0, "red: and it goes in two parts, one step between");
      }
    // an arrival, an end, a cancel, a change, at every place
    int bad = 0, early = 0, cases = 0, lands = 0;
    std::string first;
    for (const int n : {1, 3})
      for (const int rows : {300, 2600, 5500})
        for (const bool kept : {false, true})
          for (int k = 0; k < 14; ++k)
            for (const int what : {0, 1, 2, 3}) {
              Case plain;
              plain.replies = n, plain.tokens = 100, plain.script.early = k % 3, plain.kept = kept;
              Case c = plain;
              c.prompt_at[0] = 60, c.prompt_rows[0] = rows;
              if (what == 0) c.arrival_at = 60 + k;
              if (what == 1) c.prompt_at[0] = 100 - 14 + k;
              if (what == 2) c.cancel_at = plain.cancel_at = 60 + k;
              if (what == 3) c.wants = {{60 + k, kMedia, 3}}, c.script.polls = k % 4;
              const Result p = run(plain), x = run(c);
              ++cases, early += x.s.ended, lands += x.s.lands;
              if (!x.ok() || (what != 2 && x.s.reply != p.s.reply) || (what == 3 && x.s.lands != 1) || !x.s.first[0]) {
                if (first.empty()) first = " (" + std::to_string(n) + " replies, " + std::to_string(rows) + " rows, " + std::to_string(what) + " at " + std::to_string(k) + told(x) + ")";
                ++bad;
              }
            }
    check(bad == 0, std::to_string(cases) + " cases of a run with layers that ends early: the prompt is read, the replies are the same" + first);
    check(early >= 36 && lands == 168, "red: " + std::to_string(early) + " runs ended before their last slice; every change of the memory landed");
  }
  {  // a client leaves in every step, read or waiting (red with -DPICO_CANCEL_LATE)
    int bad = 0, cases = 0, drops = 0;
    double most = 0, by_token = 0;
    std::string why;
    for (const int n : {1, 3})
      for (const int rows : {2600, 5500, 16000})
        for (int k = 0; k < 16; ++k)
          for (const int what : {0, 1, 2}) {  // read; waiting; read beside another's paused pass
            Case plain;
            plain.replies = n, plain.script.early = k % 3, plain.prompt_at[0] = 60, plain.prompt_rows[0] = rows;
            if (what == 2) plain.prompt_at[1] = 60, plain.prompt_rows[1] = 16000;
            Case c = plain;
            (what == 1 ? c.waiter_gone_at : c.gone_at[0]) = 61 + k;
            const Result p = run(plain), x = run(c);
            c.by_token = true;
            const Result t = run(c);
            ++cases, drops += x.s.drops, most = std::max(most, x.s.gone_ms), by_token = std::max(by_token, t.s.gone_ms);
            for (const Result* y : {&x, &t})
              if (!p.ok() || !y->ok() || y->s.reply != p.s.reply || y->s.prompt != p.s.prompt || !y->s.first[0] || (what == 1 && y->s.drops)) {
                if (why.empty()) why = " (" + std::to_string(n) + " replies, " + std::to_string(rows) + " rows, " + std::to_string(what) + " at " + std::to_string(k) + told(*y) + ")";
                ++bad;
              }
          }
    char b[240];
    std::snprintf(b, sizeof b, "%d cases of a client that leaves beside replies: %d passes let go of; behind the step that ran, a request ends within %.0f ms (looked for with a token only: %.0f)", cases, drops, most, by_token);
    check(bad == 0, std::string(b) + "; the replies and the next prompt on that row set are the same" + why);
    check(drops >= 60 && most < by_token - kStepMs, "red: " + std::string(b));
  }
  {  // two paused passes
    int bad = 0, both = 0, cases = 0;
    std::string why;
    double longest = 0, late = 0;
    for (const int n : {1, 3})
      for (const int rows : {60, 300, 2600})
        for (int k = 0; k < 12; ++k) {
          Case plain;
          plain.replies = n, plain.script.early = k % 3;
          Case alone = plain;
          alone.prompt_at[0] = 60, alone.prompt_rows[0] = rows;
          Case c = plain;
          c.prompt_at[1] = 60, c.prompt_rows[1] = 16000, c.prompt_at[0] = 62 + 2 * k, c.prompt_rows[0] = rows;
          const Result p = run(plain), a = run(alone), x = run(c);
          ++cases, both += x.s.both, longest = std::max(longest, x.s.longest);
          if (x.s.first[0] < x.s.first[1]) late = std::max(late, x.s.first[0]);
          if (!x.ok() || !a.ok() || x.s.reply != p.s.reply || !x.s.first[0] || !x.s.first[1]) ++bad, why = why.empty() ? told(x) : why;
        }
    char b[200];
    std::snprintf(b, sizeof b, "%d cases of a short prompt beside a long one's paused pass: %d slices with both paused, the longest silence %.0f ms", cases, both, longest);
    check(bad == 0, std::string(b) + ", the replies are the same" + why);
    check(both > 0 && longest <= 420, "red: " + std::string(b));
  }
  {  // kept drafts between the parts (red with -DPICO_WINDOW_PLAIN)
    int with = 0, without = 0, steps = 0, steps0 = 0, kept = 0, runs = 0;
    bool same = true;
    for (int q = 0; q < 4 * 2 * 12; ++q) {  // twelve places for its arrival
      const bool on = q / 12 % 2;
      Case c;
      c.replies = 3, c.kept = on, c.prompt_at[0] = 60 + q % 12, c.prompt_rows[0] = std::array{300, 1200, 2600, 4200}[(size_t)(q / 24)];
      Case plain;
      plain.replies = 3;
      const Result x = run(c), p = run(plain);
      same = same && x.ok() && x.s.reply == p.s.reply;
      (on ? with : without) += x.s.window_tokens, (on ? steps : steps0) += x.s.window_steps;
      if (on) kept += x.s.kept, runs += x.s.window_runs;
    }
    char b[200];
    std::snprintf(b, sizeof b, "windows beside a prompt: %.2f tokens a reply and step from the kept drafts, %.2f without; %d runs started so, %d of them windows", (double)with / steps, (double)without / steps0, kept, runs);
    check(same, std::string(b) + ": the replies are the same");
    check(kept > 0 && with * steps0 > 1.05 * without * steps, "red: " + std::string(b));
  }
  {  // a pass finished for another read (red with -DPICO_KEPT_ANY)
    Case c;
    c.ends = 1;
    const Result now = run(c);
    c.ends = 2;
    const Result late = run(c);
    check(now.ok() && now.s.prompt && now.s.kept == 1, "a read that ends with its pass: the same prompt again takes its first token from the end kept, the same one" + told(now));
    check(late.ok() && late.s.prompt && late.s.kept == 0, "red: one that ended behind another's pass keeps none: the prompt is read again, the token is the same" + told(late));
  }
  {  // the bit
    lendride::Seen s;
    check(!s.due(0, srv::kCtlPause) && s.due(srv::kCtlLend, srv::kCtlPause) && !s.due(srv::kCtlLend, srv::kCtlPause) && s.due(0, srv::kCtlPause), "each flip is seen once, both ways");
    check(!s.due(srv::kCtlLend | srv::kCtlPause, srv::kCtlPause) && !s.due(srv::kCtlLend, srv::kCtlPause), "a flip in the word of a pause is the loop's");
    check(memwatch::ends_reply(srv::kCtlLend) == 0 && memwatch::ends_reply(srv::kCtlLend | 1) == 1, "red without the mask: the bit cancels no reply");
  }
  {  // the ranks' words
    lendride::Wire w[4];
    for (int r = 0; r < 4; ++r) w[r].rank = r, w[r].numbers = 7000, w[r].free = 90;
    check(lendride::differs(w, 4).empty(), "four words alike");
    w[2].free = 89;
    check(lendride::differs(w, 4) == "ranks differ in free numbers: 90 90 89 90", "a rank with another count of free numbers is named: " + lendride::differs(w, 4));
    w[2].free = 90, w[1].rank = 3;
    check(!lendride::differs(w, 4).empty(), "a word from another rank is refused");
  }
  std::printf("%s\n", fails ? "lend_ride_test FAILED" : "lend_ride_test passed");
  return fails ? 1 : 0;
}
