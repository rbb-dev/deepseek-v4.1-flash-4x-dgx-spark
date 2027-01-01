// The restart a request takes from a conversation it continues: the position, how its state is rebuilt there, and how far the conversation is read back for it, decided from
// what the session and the store hold (host only: no engine state; tested by tests/restart_plan_test.cpp).
#pragma once
#include <algorithm>
#include <cstdint>

#include "model/run_up.h"
#include "server/admission_ops.h"
#include "server/resend.h"

namespace restartplan {

enum { kCold, kLive, kEnd, kSnap, kRunUp };

struct Plan {
  int q = 0, how = kCold, snap = -1;
  int upto = INT32_MAX;  // how far the restart reads its source back (admission::restart_upto; choose() sets it): the read-back before the command, its attach, one value. Not set: everything (fail safe, as admission::In::upto)
  bool end = false;  // from the kept end (kept_end.h): q is n
  int from = -1;     // a run-up (model/run_up.h): the first row read; the rows before q store nothing
  int first() const { return from >= 0 ? from : q; }
  static Plan cold() {  // a restart at 0 restores nothing, so nothing is read
    Plan p;
    p.upto = 0;
    return p;
  }
};

// Whether the rings, written from lo to w, still hold the window before q.
inline bool ring_has(int q, int lo, int w) { return std::max(0, q - 128) >= std::max(lo, w - 256); }

// The restart point for continuing session s (its state live or stored) after a common prefix of p, for a prompt of n positions; `ced`: CED prefill is on.
// `other`: s is not the request's own conversation (its base).
// `end`: s holds the prompt's kept end.
// Sess: `hist`, the live state's ranges `lo`, `clo`, `w`, `dec_lo`, the end snapshot's `end_lo`, `end_clo`, `end_w`, `end_dec_lo` and `enc_snaps`, as Session has them;
// Info: `saved`, `end_pos` and `snaps`, as Model::StateInfo has them.
template <class Sess, class Info>
Plan choose(const Sess& s, const Info& info, bool live, int p, int n, bool ced, bool other = false, bool end = false) {
  Plan best;
  if (end && p == n - 1 && (live || info.saved >= n) && std::find(info.snaps.begin(), info.snaps.end(), n) != info.snaps.end() &&
      std::find(s.enc_snaps.begin(), s.enc_snaps.end(), n) == s.enc_snaps.end()) {
    best.q = n, best.how = kSnap, best.snap = n, best.end = true;
    best.upto = admission::restart_upto(kSnap, n, n, info.end_pos);
    return best;
  }
  p = live ? p : std::min(p, info.saved);  // a stored session's compressed caches go as far as its pages
  auto consider = [&](int q, int how, int snap) {
    if (q > best.q) best = Plan{q, how, snap};
  };
  // Read alone, a prompt of 128 positions or more replays the decoder over its last 128; going on from the rings of a conversation it leaves gives other numbers. A reply
  // may not depend on who came before, so a prompt that shares only the beginning of ANOTHER conversation (`other`), or only the preamble every prompt has, replays
  // them wherever it restarts. The same prompt sent again (p = n - 1) finds the state its own cold read left, and a conversation that goes on keeps its rings.
  const bool alone = (other || p < resend::kReplay) && n >= resend::kReplay && p < (int)s.hist.size() && p < n - 1;
  // CED: a restart at q leaving fewer than 128 positions needs the decoder's rings valid at q
  auto usable = [&](int q, bool dec_ok) { return !ced || n - q >= resend::kReplay || (dec_ok && !alone); };
  // with the ring and the carries as they were at position `end` (exact for [max(lo, w - 256), end)
  // and [max(clo, w - 16), end)), at most at `cap`
  auto from_ring = [](int end, int cap, int lo, int clo, int w) {
    int q = std::min(cap, end);
    if ((q & 1) && q - 1 < std::max(clo, w - 16)) --q;
    return q >= 0 && ring_has(q, lo, w) ? q : -1;
  };
  // CED: else the latest restart that replays the decoder
  auto ring = [&](int end, int lo, int clo, int w, int dec_lo) {
    const int q = from_ring(end, p, lo, clo, w);
    return q < 0 || usable(q, std::max(0, q - 127) >= dec_lo) ? q
                                                               : from_ring(end, std::min(p, n - resend::kReplay), lo, clo, w);
  };
  if (live) consider(ring((int)s.hist.size(), s.lo, s.clo, s.w, s.dec_lo), kLive, -1);
  if (info.end_pos >= 0) consider(ring(info.end_pos, s.end_lo, s.end_clo, s.end_w, s.end_dec_lo), kEnd, -1);
  for (const int sn : info.snaps) {
    const int q = resend::from_snap(sn, p, n, alone || std::find(s.enc_snaps.begin(), s.enc_snaps.end(), sn) != s.enc_snaps.end(), ced);
    if (q >= 0) consider(q, kSnap, sn);
  }
  // how far its state is read back: made here, from metadata the store keeps whether the pieces are in the pool or not, so the read-back before the command
  // (restore_ask) and the command's attach stop at the same position. A read that cuts the session (a bad checksum, no room) only removes candidates: the plan made
  // after it is never above this one, and everything below this one has been read.
  best.upto = admission::restart_upto(best.how, best.q, best.snap, info.end_pos);
  return best;
}

// The rows before q that fill the encoder's windows (main.cpp holds it against the model's layers and window)
constexpr int kRunUpRows = model::runup::rows(20, 128);
// A restart at q = min(p, n - kReplay) from the stored keys alone, where it reads fewer rows than `best`. The prompt's last rows replay the
// decoder. CED only.
inline Plan run_up(const Plan& best, bool live, int saved, int p, int n) {
  const int q = std::min(live ? p : std::min(p, saved), n - resend::kReplay) & ~1, from = q - kRunUpRows;
  if (best.end || from <= best.q) return best;
  Plan pl;
  pl.q = q, pl.how = kRunUp, pl.from = from, pl.upto = admission::restart_upto(kRunUp, q, -1, -1);
  return pl;
}

// How far a stored conversation is read back: for the plan with the kept end and the one without.
template <class Sess, class Info>
int read_upto(const Sess& s, const Info& info, int p, int n, bool ced, bool other, bool end, bool up = false) {
  const Plan pl = choose(s, info, false, p, n, ced, other);
  const int upto = (up ? run_up(pl, false, info.saved, p, n) : pl).upto;
  return end ? std::max(upto, choose(s, info, false, p, n, ced, other, true).upto) : upto;
}

// The plan where a join stopped for want of a number (some lists are still quarter slots): a stored bookmark may still be one, so it is not read, and only the line's own
// state or a cold start is taken. `slots` gives the quarter slots the source names; it is asked only when the answer matters.
template <class Slots>
Plan whole_only(const Plan& pl, bool join_stopped, Slots slots) {
  return join_stopped && pl.how != kLive && pl.how != kCold && slots() > 0 ? Plan::cold() : pl;
}

}  // namespace restartplan
