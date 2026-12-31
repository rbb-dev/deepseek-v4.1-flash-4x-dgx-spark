// Image memory lent per request: rank 0's book of the leases. A lease is a request's F
// (dsfront's bytes on rank 0's Spark), E (rank 0's frame bytes) and W (its worker calls' bytes on each Spark), staged by the front-end with
// kStage before the request's SUBMIT, each kStage its whole size. The book answers each kStage, grants the waiting asks in the order
// they were staged as tenant 2 holds the bytes, says which request may be admitted (its final size held: the reader never waits for
// memory), and holds every part of a lease to its request's DONE (lease_table.h ends it there). The groups tenant 2 must hold are
// what the open leases ask or hold (want_bytes). Host only: no engine, no GPU.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace lease {

struct Size {
  uint64_t f = 0, e = 0, w = 0;
  uint64_t sum() const { return f + e + w; }
  uint64_t paged() const;  // F + E and W each in whole pages
  // over `max` with no wrap: each part first, then their sum (each at most max <= 2^63, so the sum does not wrap)
  bool over(uint64_t max) const { return f > max || e > max || w > max || f + e > max || f + e + w > max; }
  bool zero() const { return f == 0 && e == 0 && w == 0; }
  bool covers(const Size& o) const { return f >= o.f && e >= o.e && w >= o.w; }
};

// A limit is set in whole pages.
inline uint64_t pages(uint64_t b) { return (b + 4095) / 4096 * 4096; }
inline uint64_t Size::paged() const { return pages(f + e) + pages(w); }

// What the leases may hold together: all of it, W, F + E.
struct Room {
  uint64_t all = 0, w = ~0ull, fe = ~0ull;
  uint64_t w_top = ~0ull, fe_top = ~0ull;  // of the helper's ranges
  Room(uint64_t bytes) : all(bytes) {}
  Room(uint64_t bytes, uint64_t w_bytes, uint64_t fe_bytes, uint64_t w_most = ~0ull, uint64_t fe_most = ~0ull)
      : all(bytes), w(w_bytes), fe(fe_bytes), w_top(w_most), fe_top(fe_most) {}
  bool holds(const Size& s, uint64_t kept = 0) const { return s.paged() + kept <= all && s.w <= w && s.f + s.e <= fe && ever(s); }
  bool ever(const Size& s) const { return s.w <= w_top && s.f + s.e <= fe_top; }
};

// What a kStage is answered with: kStaged granted (now), nothing yet (a kWait kWaitLease while it waits), kStaged refused (over the
// largest lease: nothing held), DONE kError (a charge bug: it grows after the SUBMIT, or a second final), kStaged closed (all 0)
enum class Answer { Granted, Waits, Refused, ChargeBug, Closed };

struct Lease {
  Size asked, granted;
  bool final_size = false;  // kStageFinal came: it never grows again
  bool submitted = false;   // its SUBMIT came
  bool charge_bug = false;  // a kStage after its SUBMIT grew it (or a second final): the request ends with an error
  uint64_t order = 0;       // 0: nothing waits; else the lease's age (born): a waiting ask is granted oldest lease first:
                            // a younger lease's growth never passes an older one's, so two growing leases cannot hold each other up)
  uint64_t born = 0;        // its first kStage's place among all leases
};

class Book {
 public:
  explicit Book(uint64_t max_bytes) : max_(max_bytes) {}
  Answer stage(uint64_t id, const Size& s, bool final_size) {
    if (s.zero()) {
      open_.erase(id);
      return Answer::Closed;
    }
    if (s.over(max_)) {  // over the largest lease: refused, and a lease it would grow is closed (what it held goes back);
      const auto it = open_.find(id);  // after the SUBMIT a growth is a charge bug: the request ends, and its end closes the lease
      if (it != open_.end() && it->second.submitted) {
        it->second.charge_bug = true;
        return Answer::ChargeBug;
      }
      if (it != open_.end()) open_.erase(it);
      return Answer::Refused;
    }
    Lease& l = open_[id];
    if (!l.born) l.born = ++seq_;
    const bool grows = !l.asked.covers(s);
    if ((l.submitted && (grows || final_size)) || (l.final_size && grows)) {
      l.charge_bug = true;  // the size stays: the request ends (now if it reads, else at its admission)
      return Answer::ChargeBug;
    }
    l.asked = s;
    l.final_size = l.final_size || final_size;
    if (!l.submitted)  // a smaller re-stage before the SUBMIT: the grant follows it down; after it, E is the reader's
      l.granted = Size{std::min(l.granted.f, s.f), std::min(l.granted.e, s.e), std::min(l.granted.w, s.w)};
    if (l.granted.covers(s)) {
      l.order = 0;
      return Answer::Granted;
    }
    if (l.order == 0) l.order = l.born;
    return Answer::Waits;
  }
  void submitted(uint64_t id) {
    const auto it = open_.find(id);
    if (it != open_.end()) it->second.submitted = true;
  }
  bool has(uint64_t id) const { return open_.count(id) > 0; }
  uint64_t max_bytes() const { return max_; }
  // a kStage after the SUBMIT grew the lease (Answer::ChargeBug), kept for the request's admission
  bool charge_bug(uint64_t id) const {
    const Lease* l = find(id);
    return l && l->charge_bug;
  }
  // the request may be admitted: its lease's final size is held
  bool holds(uint64_t id) const {
    const Lease* l = find(id);
    return l && l->final_size && l->granted.covers(l->asked);
  }
  const Lease* find(uint64_t id) const {
    const auto it = open_.find(id);
    return it == open_.end() ? nullptr : &it->second;
  }
  // No room is kept for a growing lease: asks are granted as staged, oldest first; rank 0 refuses the
  // oldest waiting ask when nothing else will free room (img_room.h).
  uint64_t kept_room(uint64_t* oldest) const {
#ifndef PICO_OLD_RULES
    if (oldest) *oldest = 0;
    return 0;
#endif
    const Lease* o = nullptr;
    uint64_t oid = 0;
    for (const auto& [id, l] : open_) {
      if (l.submitted || (l.final_size && l.granted.covers(l.asked))) continue;
      if (!o || l.born < o->born) o = &l, oid = id;
    }
    if (oldest) *oldest = oid;
    if (!o) return 0;
    const uint64_t top = o->final_size ? std::max(o->granted.f, o->asked.f) + std::max(o->granted.e, o->asked.e) + std::max(o->granted.w, o->asked.w)
                                       : max_;
    const uint64_t g = o->granted.sum();
    return top > g ? top - g : 0;
  }
  // The oldest lease that may still grow.
  const Lease* growing() const {
    const Lease* o = nullptr;
    for (const auto& [id, l] : open_)
      if (!l.submitted && !(l.final_size && l.granted.covers(l.asked)) && (!o || l.born < o->born)) o = &l;
    return o;
  }
  // Whether the oldest growing lease still reaches its largest
  // size with `then` held
  bool leaves_way(const Lease& l, const Size& then, const Room& r) const {
    const Lease* o = growing();
    if (!o || o == &l) return true;
    const uint64_t fe = o->final_size ? o->asked.f + o->asked.e : std::min(max_, r.fe_top), w = o->final_size ? o->asked.w : std::min(max_, r.w_top);
    const uint64_t has = o->granted.f + o->granted.e;
    return then.f + then.e + (fe > has ? fe - has : 0) <= r.fe_top && then.w + (w > o->granted.w ? w - o->granted.w : 0) <= r.w_top;
  }
  // The book with its first `n` waiting asks granted
  Book next(Room tops, size_t n = ~size_t(0)) const {
    Book b = *this;
    tops.all = tops.w = tops.fe = ~0ull;
    b.grant(tops, n);
    for (auto& kv : b.open_)
      if (kv.second.order) kv.second.asked = kv.second.granted, kv.second.order = 0;
    return b;
  }
  // The waiting asks granted in their order while they fit, `n`
  // at most; their ids
  std::vector<uint64_t> grant(const Room& lent, size_t n = ~size_t(0)) {
    std::vector<std::pair<uint64_t, uint64_t>> wait;  // (order, id)
    for (const auto& [id, l] : open_)
      if (l.order) wait.emplace_back(l.order, id);
    std::sort(wait.begin(), wait.end());
    std::vector<uint64_t> got;
    Size held = held_size();
    for (const auto& [ord, id] : wait) {
      Lease& l = open_[id];
      const Size to{std::max(l.granted.f, l.asked.f), std::max(l.granted.e, l.asked.e), std::max(l.granted.w, l.asked.w)};
      const Size then{held.f + to.f - l.granted.f, held.e + to.e - l.granted.e, held.w + to.w - l.granted.w};
      uint64_t oldest = 0;
      const uint64_t room = kept_room(&oldest);
      if (got.size() == n || !lent.holds(then, oldest == id ? 0 : room) || !leaves_way(l, then, lent)) break;  // in order: a later, smaller ask does not pass it
      held = then, l.granted = to, l.order = 0;
      got.push_back(id);
    }
    return got;
  }
  // whether grant(lent) would grant an ask now: the first waiting one (in the order asks began to wait) fits beside what is held and the
  // room kept for the oldest
  bool grantable(const Room& lent) const {
    const Lease* first = nullptr;
    uint64_t first_id = 0;
    for (const auto& kv : open_)
      if (kv.second.order && (!first || kv.second.order < first->order)) first = &kv.second, first_id = kv.first;
    if (!first) return false;
    const Size to{std::max(first->granted.f, first->asked.f), std::max(first->granted.e, first->asked.e), std::max(first->granted.w, first->asked.w)};
    uint64_t oldest = 0;
    const uint64_t room = kept_room(&oldest);
    const Size held = held_size(), was = first->granted, then{held.f + to.f - was.f, held.e + to.e - was.e, held.w + to.w - was.w};
    return lent.holds(then, oldest == first_id ? 0 : room) && leaves_way(*first, then, lent);
  }
  void close(uint64_t id) { open_.erase(id); }
  // The bytes granted to leases that wait for nothing and whose SUBMIT has not come.
  uint64_t granted_unsubmitted() const {
    uint64_t b = 0;
    for (const auto& kv : open_)
      if (kv.second.order == 0 && !kv.second.submitted) b += kv.second.granted.sum();
    return b;
  }
  uint64_t first_waiting() const {
    uint64_t id = 0, ord = 0;
    for (const auto& kv : open_)
      if (kv.second.order && (!id || kv.second.order < ord)) id = kv.first, ord = kv.second.order;
    return id;
  }
  uint64_t held_bytes() const { return held_size().sum(); }
  Size held_size() const {
    Size s;
    for (const auto& kv : open_) s.f += kv.second.granted.f, s.e += kv.second.granted.e, s.w += kv.second.granted.w;
    return s;
  }
  // what tenant 2 must hold: each open lease's grant or its waiting ask, the larger part by part
  uint64_t want_bytes() const {
    uint64_t b = 0;
    for (const auto& kv : open_) {
      const Lease& l = kv.second;
      b += std::max(l.granted.f, l.asked.f) + std::max(l.granted.e, l.asked.e) + std::max(l.granted.w, l.asked.w);
    }
    return b;
  }
  // What tenant 2 should hold beyond the asks: 0, never for growth that may not come.
  uint64_t reserve_want() const {
#ifndef PICO_OLD_RULES
    return 0;
#endif
    uint64_t oid = 0;
    if (kept_room(&oid) == 0) return 0;
    const auto it = open_.find(oid);
    if (it == open_.end() || it->second.final_size) return 0;
    bool younger_waits = false;
    for (const auto& [id, l] : open_) younger_waits = younger_waits || (l.order != 0 && id != oid);
    if (!younger_waits) return 0;
    const Lease& o = it->second;
    const uint64_t own = std::max(o.granted.f, o.asked.f) + std::max(o.granted.e, o.asked.e) + std::max(o.granted.w, o.asked.w);
    return max_ > own ? max_ - own : 0;
  }
  // rank 0's slice S's parts (memlimit::node1_split): the open and waiting leases' F + E, and the largest one's
  uint64_t fe_want() const {
    uint64_t b = 0;
    for (const auto& kv : open_) b += std::max(kv.second.granted.f, kv.second.asked.f) + std::max(kv.second.granted.e, kv.second.asked.e);
    return b;
  }
  uint64_t fe_held() const {  // the granted leases' F + E (rank 0's slice S holds these: memlimit::node1_split)
    uint64_t b = 0;
    for (const auto& kv : open_) b += kv.second.granted.f + kv.second.granted.e;
    return b;
  }
  uint64_t fe_largest() const {
    uint64_t b = 0;
    for (const auto& kv : open_)
      b = std::max(b, std::max(kv.second.granted.f, kv.second.asked.f) + std::max(kv.second.granted.e, kv.second.asked.e));
    return b;
  }
  size_t open() const { return open_.size(); }
  // the ids of the asks that wait, in the order they began to wait
  std::vector<uint64_t> waiting_ids() const {
    std::vector<std::pair<uint64_t, uint64_t>> w;
    for (const auto& kv : open_)
      if (kv.second.order) w.emplace_back(kv.second.order, kv.first);
    std::sort(w.begin(), w.end());
    std::vector<uint64_t> ids;
    for (const auto& p : w) ids.push_back(p.second);
    return ids;
  }
  size_t waiting() const {
    size_t n = 0;
    for (const auto& kv : open_) n += kv.second.order != 0;
    return n;
  }

 private:
  uint64_t max_;
  uint64_t seq_ = 0;
  std::map<uint64_t, Lease> open_;
};

// ---- the encoder's work areas, tenant 3, taken at first use ----

// Whether a request's images are refused at admission on a lease engine: pixels from a connection below protocol 9 (no lease runs them),
// and rows sent as rows from any connection (no lease accounts for them: a front-end of any version with its own encoder)
inline bool images_refused(bool leases, bool pixels, bool rows, bool conn_has_lease) { return leases && (rows || (pixels && !conn_has_lease)); }
// The settings images are served in: the leases, the helper that sets the media workers' limits (`helper`: --memlimit-socket) and the
// encoder beside decode (every other mode is untested and refused)
inline bool images_mode_ok(bool leases, int beside_sms, bool helper) { return leases && helper && beside_sms > 0; }
// The other settings images are not tested in: nullptr when the start's are the tested ones, else which is not (max_rows: the build's
// widest step, kMaxRows; wide_env: DSGB10_WIDE's value, 0 unset; kv_split_mode: 0 off, 1 tiered, 2 max). Tested on the Sparks: the
// 128-row build (CMake's default DSK_WIDE_ROWS, the one the encoder-freeze test runs), --kv-split tiered (served.h's default, which every
// GPU case starts with), not --exact (which reads every prompt whole, in place)
inline const char* images_untested(int max_rows, int wide_env, int kv_split_mode, bool exact) {
  if (max_rows != 128) return "a build of other than 128-row steps (DSK_WIDE_ROWS)";
  if (wide_env != 0 && wide_env != 128) return "DSGB10_WIDE other than 128";
  if (kv_split_mode != 1) return "--kv-split off or max";
  if (exact) return "--exact";
  return nullptr;
}


// What the server asks of the work areas: Take when a request that may encode is admitted or waits; Keep
// while any may encode; GiveBack when none may and none waits.
enum class Areas { Keep, Take, GiveBack };
inline Areas areas_goal(bool any_may_encode, bool any_waits, bool held) {
  if (any_may_encode || any_waits) return held ? Areas::Keep : Areas::Take;
  return held ? Areas::GiveBack : Areas::Keep;
}
// Whether the work-area tenant is idle (the first to give way to a taker): while a request may encode, or waits for the areas (areas_goal keeps or takes
// them), it is not.
inline bool areas_idle(bool any_may_encode, bool any_waits) { return !(any_may_encode || any_waits); }
// At a pulling read's begin: whether it asks the table for the encoder's work areas now: its restart reaches an image (`img_go`), its images are not set up yet
// (`img_set`) and its admission did not let it encode (`may_encode`): a read told "no image" whose restart proved lower, or a read again after its encoding ended.
inline bool begin_asks_areas(bool pulling, bool img_go, bool img_set, bool may_encode) { return pulling && img_go && !img_set && !may_encode; }
// Whether a pixel request asks for the encoder's work areas at its admission: unless it is told its read reaches no image (`told_none`), and always once its begin found
// that it reaches one (`must_encode`): a read told "no image" that proved to reach one must not be told so again each time it is admitted, or its ask would come and go.
inline bool needs_areas(bool must_encode, bool told_none) { return must_encode || !told_none; }
// What image staging holds: what the leases want, never more
inline uint64_t media_hold(uint64_t want, uint64_t have) { (void)have; return want; }

// Whether a pixel request's read has encoded every image it reaches, so that its work areas are owed no more: each span from the first the
// read holds (img_first) is written (enc 1) or lies wholly behind the read position `pos`. An image queued beside decode (enc 2) or a stored
// one being read back is still owed. True when the read reaches no image (img_first past the spans). False when the request has no pixels
// or no encode state (enc is not one entry per span: its rows were freed at the read's end). `Span` has `start` and `rows`.
template <class Span>
inline bool encode_finished(bool pixel, const std::vector<Span>& spans, const std::vector<char>& enc, int img_first, int pos) {
  if (!pixel || spans.empty()) return false;
  if ((size_t)img_first >= spans.size()) return true;  // reaches no image: no encode state, nothing owed
  if (enc.size() != spans.size()) return false;
  for (size_t i = (size_t)img_first; i < spans.size(); ++i)
    if (enc[i] != 1 && (int)(spans[i].start + spans[i].rows) > pos) return false;
  return true;
}

// ---- the request-frames line: the reader never waits, so what it reads for an image is lent first ----

// The most a SUBMIT with no lease may be: the text ids of the largest prompt (4 B a position of --max-ctx), the stop ids and the head. Two
// such frames (the payload and the request's copy) are what stays reserved; a larger frame with no lease is refused unread
inline uint64_t text_frame_max(uint64_t max_ctx) { return 4 * max_ctx + (64u << 10); }  // the ids, and 64 KiB for the head and the stop ids
// Whether the reader reads a SUBMIT of `frame_bytes` (its head read: its flags): a whole-frame pixel SUBMIT only within its lease's E (2 x
// its frame: the payload and the request's copy of its rows), anything else only within the text bound. false: refused with DONE,
// never read beyond its head, never waited for
inline bool frame_readable(uint64_t frame_bytes, bool pixels, bool pulling, uint64_t granted_e, uint64_t text_max) {
  if (pixels && !pulling) return 2 * frame_bytes <= granted_e;
  return frame_bytes <= text_max;
}
// A pulling request's E must hold its read's window (the pull slots it may fill: pull.h kWindowBytes); less is a charge bug
inline bool pull_covered(uint64_t granted_e, uint64_t window_bytes) { return granted_e >= window_bytes; }

// The whole groups of `group_bytes` that cover `bytes` (tenant 2 lends whole groups)
inline uint64_t groups_for(uint64_t bytes, uint64_t group_bytes) { return group_bytes ? (bytes + group_bytes - 1) / group_bytes : 0; }

}  // namespace lease
