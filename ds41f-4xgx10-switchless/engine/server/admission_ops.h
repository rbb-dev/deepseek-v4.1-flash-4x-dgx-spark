// The state operations a request's admission puts in the command that carries its prompt, as a function of what the server decided (host only; tested by
// tests/admission_ops_test.cpp). The server saves the slot's own conversation first (its ops are `persist`), reserves the request's memory, attaches the slot to
// the request's session, sets the factor, tells the store the conversation's id (a new session only), and then loads, restores and copies from the base. A command
// holds kMaxOps operations; the most a request needs is kMostOps, and the test builds every combination.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "server/state_ops.h"

namespace admission {

enum : int { kHowCold = 0, kHowLive = 1, kHowEnd = 2, kHowSnap = 3 };  // the server's kCold, kLive, kEnd, kSnap

struct In {
  bool slot_other = false;               // another conversation holds the request's slot: it is saved and let go, or (a live base) saved after the reservation
  std::vector<srv::StateOp> persist;     // the ops that save that conversation's turn (the server's persist_ops; empty if none or its session is unknown)
  bool src_live = false;                 // the base is on a line
  int32_t slot = 0, need = 0, img_extra = 0;  // the slot, the positions committed, the numbers for the image rows
  int32_t s_h = 0;                       // the request's session
  bool new_session = false;              // it was made for this request, so the store is told the conversation's id
  uint64_t conv = 0;                     // the front end's id of the conversation (the key the session is made under)
  bool has_src = false;                  // there is a base to restart from or fork (the server's src)
  int32_t src_h = 0;
  bool src_is_s = false;                 // the base is the request's own session
  int q = 0, how = kHowCold, snap = 0, fac = 0;  // the restart position, how the restart is taken, its snapshot, the factor
  int end_row = -1;                      // the prompt's kept end (kept_end.h)
  int upto = INT32_MAX;                  // how far the attach brings the base back: restart_upto of this restart (the server computes it once, in choose()). Not set: everything (fail safe)
};

// How far a request's restart reads its source conversation back, one value for the whole request: the server's read-back before the command stops here (restore_ask)
// and the command's attach brings the base back to here (kStAttach). It is the position the restart's state is rebuilt from, never less than the restart point q:
//   - a window snapshot: the snapshot's position (q is one less when it is odd, and the restore reads the snapshot at its own position);
//   - the end bookmark: its position (q can lie a few positions below it, and the restore reads the bookmark whole; the load before it has dropped the images of the
//     pieces above q, so a piece below the bookmark that was left on the disk tier could not be read afterwards: the restore would cut the session and die);
//   - live (the state is on its line: nothing is read) or cold: q. A restart at 0 reads nothing, so 0 (the attach's op carries it as -1: 0 there means no base).
// Everything above it is discarded by the command's drop(q).
inline int restart_upto(int how, int q, int snap, int end_pos) {
  switch (how) {
    case kHowSnap: return std::max({q, snap, 0});
    case kHowEnd: return std::max({q, end_pos, 0});
    default: return std::max(q, 0);
  }
}

// The operations in order. `*fork_base` is the base's handle when the request is a fork (its split is noted once the command is issued), otherwise -1.
inline std::vector<srv::StateOp> build(const In& in, int32_t* fork_base) {
  using namespace srv;
  std::vector<StateOp> v, pv;  // pv: a fork's base's turn on this line, saved after the reservation
  *fork_base = -1;
  if (in.slot_other) {
    (in.src_live ? pv : v).insert((in.src_live ? pv : v).end(), in.persist.begin(), in.persist.end());
    if (!in.src_live) v.push_back({kStRelease, 0, in.slot, 0});
  }
  v.push_back({kStReserve, in.img_extra, in.slot, in.need});
  v.insert(v.end(), pv.begin(), pv.end());
  v.push_back({kStAttach, in.s_h, in.slot, in.has_src ? (in.upto > 0 ? in.upto : -1) : 0});  // bounded by the restart (the contract is StoreCore::slot_attach's): the kStDrop below ends it
  v.push_back({kStFactor, in.s_h, in.slot, in.fac});
  if (in.new_session) v.push_back({kStConv, in.s_h, (int32_t)(uint32_t)in.conv, (int32_t)(uint32_t)(in.conv >> 32)});
  if (in.has_src) {
    if (in.q > 0 && (!in.src_live || !in.src_is_s)) v.push_back({kStLoad, in.src_h, in.q, 0});
    if (in.how == kHowSnap) v.push_back({kStRestore, in.src_h, in.snap, 0});
    if (in.end_row >= 0) v.push_back({kStEndTake, in.src_h, in.end_row, in.q});
    if (in.how == kHowEnd) v.push_back({kStRestoreEnd, in.src_h, 0, 0});
    if (!in.src_is_s) v.push_back({kStCopySnaps, in.src_h, in.s_h, in.q}), *fork_base = in.src_h;
    else v.push_back({kStDrop, in.s_h, in.q, 0});
  }
  return v;
}

// The most operations build() gives: the slot's turn (two ops, saved before or after the reservation), the release (no live base), the reservation, the attach,
// the factor, the conversation's id, a load, a restore, a kept end's carry, and a copy of the base's snapshots or a drop.
constexpr int kMostOps = 2 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1;
static_assert(kMostOps <= srv::kMaxOps, "a request's admission fits one command");

}  // namespace admission
