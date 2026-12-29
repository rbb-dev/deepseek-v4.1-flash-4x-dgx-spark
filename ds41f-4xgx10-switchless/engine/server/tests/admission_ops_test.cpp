// server/admission_ops.h: the state operations of a request's admission, for every combination of what the server decides. The list is the one the server built
// inline before the function existed (reference() below is that code, line for line, with the conversation's id left out), plus one op, kStConv, for a session made for the
// request; it never holds more than a command does (host only).
#include <cstdio>
#include <string>
#include <vector>

#include "server/admission_ops.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

using srv::StateOp;
using namespace srv;

// the server's admission as it was written inline (serve.cpp before admission_ops.h), over the same decisions
std::vector<StateOp> reference(const admission::In& in, int32_t* fork_base) {
  std::vector<StateOp> v, pv;
  *fork_base = -1;
  const bool src = in.has_src;
  const int s = in.slot;
  if (in.slot_other) {
    std::vector<StateOp>& to = in.src_live ? pv : v;
    to.insert(to.end(), in.persist.begin(), in.persist.end());
    if (!in.src_live) v.push_back({kStRelease, 0, s, 0});
  }
  v.push_back({kStReserve, in.img_extra, s, in.need});
  v.insert(v.end(), pv.begin(), pv.end());
  v.push_back({kStAttach, in.s_h, s, src ? (in.upto > 0 ? in.upto : -1) : 0});  // a bound of 0 is -1 in the op: the attach's 0 means no base
  v.push_back({kStFactor, in.s_h, s, in.fac});
  if (src) {
    if (in.q > 0 && (!in.src_live || !in.src_is_s)) v.push_back({kStLoad, in.src_h, in.q, 0});
    if (in.how == admission::kHowSnap) v.push_back({kStRestore, in.src_h, in.snap, 0});
    if (in.end_row >= 0) v.push_back({kStEndTake, in.src_h, in.end_row, in.q});  // a kept end's carry
    if (in.how == admission::kHowEnd) v.push_back({kStRestoreEnd, in.src_h, 0, 0});
    if (!in.src_is_s) v.push_back({kStCopySnaps, in.src_h, in.s_h, in.q}), *fork_base = in.src_h;
    else v.push_back({kStDrop, in.s_h, in.q, 0});
  }
  return v;
}

bool same(const StateOp& a, const StateOp& b) { return a.op == b.op && a.h == b.h && a.a == b.a && a.b == b.b; }
}  // namespace

int main() {
  size_t combos = 0, equal = 0, fits = 0, conv_once = 0, conv_none = 0, conv_after_factor = 0, conv_value = 0, fork_same = 0;
  size_t most = 0;
  const uint64_t conv = 0x1122334455667788ull;
  for (const bool slot_other : {false, true})
    for (const int np : {0, 1, 2})
      for (const bool src_live : {false, true})
        for (const bool has_src : {false, true})
          for (const bool src_is_s : {false, true})
            for (const int how : {0, 1, 2, 3})
              for (const int q : {0, 1, 5000})
                for (const bool new_session : {false, true})
                for (const int end_row : {-1, 7}) {
                  if (!slot_other && np > 0) continue;
                  if (!has_src && src_is_s) continue;
                  if (end_row >= 0 && (!has_src || how != admission::kHowSnap || !q)) continue;  // only with the snapshot at the end
                  admission::In in;
                  in.slot_other = slot_other, in.src_live = src_live, in.has_src = has_src, in.src_is_s = src_is_s;
                  in.slot = 2, in.need = 70000, in.img_extra = 3, in.s_h = 41, in.new_session = new_session, in.conv = conv;
                  in.src_h = src_is_s ? 41 : 17, in.q = q, in.how = how, in.snap = 8192, in.fac = 32, in.upto = q + (how == 2 ? 100 : how == 3 ? 1 : 0), in.end_row = end_row;
                  for (int i = 0; i < np; ++i) in.persist.push_back({i == 0 ? kStSave : kStSnapEnd, 9, 100 + i, 200 + i});
                  int32_t fb = -2, rb = -2;
                  const std::vector<StateOp> v = admission::build(in, &fb);
                  const std::vector<StateOp> r = reference(in, &rb);
                  ++combos;
                  most = std::max(most, v.size());
                  fits += v.size() <= (size_t)kMaxOps;
                  fork_same += fb == rb;
                  std::vector<StateOp> w;
                  size_t nconv = 0, at = 0;
                  for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i].op == kStConv) {
                      ++nconv, at = i;
                      conv_value += v[i].h == 41 && ((uint64_t)(uint32_t)v[i].a | (uint64_t)(uint32_t)v[i].b << 32) == conv;
                    } else {
                      w.push_back(v[i]);
                    }
                  }
                  bool eq = w.size() == r.size();
                  for (size_t i = 0; eq && i < w.size(); ++i) eq = same(w[i], r[i]);
                  equal += eq;
                  conv_once += new_session && nconv == 1;
                  conv_none += !new_session && nconv == 0;
                  conv_after_factor += new_session && nconv == 1 && at > 0 && v[at - 1].op == kStFactor;
                }
  std::printf("  %zu combinations; the most operations in one: %zu (kMostOps %d, kMaxOps %d)\n", combos, most, admission::kMostOps, kMaxOps);
  check(equal == combos, "every list is the inline list of before, but for the conversation's id: same operations, same order, same fields");
  check(fits == combos && most == (size_t)admission::kMostOps, "no list holds more than a command does, and the most it holds is the constant's");
  check(conv_once > 0 && conv_once == conv_none && conv_once + conv_none == combos, "the id is one operation for a session made for the request and none for another");
  check(conv_after_factor == conv_once && conv_value == conv_once, "it follows the factor, names the session, and carries the whole 64-bit id");
  check(fork_same == combos, "the fork's base is named as before");
  // the attach's bound is one value for the whole request: the position its restart reads its source up to (admission::restart_upto), the one the server's read-back
  // before the command stops at too. It reaches the end bookmark's position for an end restart (the restore reads the bookmark, and `load` drops the images of what
  // lies above the restart point: nothing below the bookmark may be left on the disk tier) and the snapshot's for a snapshot restart (q is one less when it is odd)
  {
    const struct {
      int how, q, snap, end_pos, want;
      const char* what;
    } cases[] = {
        {admission::kHowSnap, 8192, 8192, 20412, 8192, "a snapshot restart at an even snapshot: its position"},
        // (a bound of q here instead is invisible to the store's rows: the restore then reads the piece that starts at q after load dropped its image, the read cuts the
        // session at q, which the drop does anyway; only this check sees it)
        {admission::kHowSnap, 8192, 8193, 20412, 8193, "a snapshot restart at an odd snapshot (q one less): the snapshot's position, the piece that starts at q is read"},
        {admission::kHowEnd, 98300, 0, 98400, 98400, "an end restart some positions below the end bookmark: the bookmark's position"},
        {admission::kHowEnd, 98400, 0, 98400, 98400, "an end restart at the bookmark: its position"},
        {admission::kHowLive, 5000, 0, 5000, 5000, "a live restart: q"},
        {admission::kHowCold, 0, 0, -1, 0, "a cold restart (q = 0) reads nothing: 0"},
        {admission::kHowCold, 0, 0, 20412, 0, "a cold restart does not read the end bookmark: 0"},
        {admission::kHowLive, 0, 0, 20412, 0, "a live restart at 0 reads nothing: 0"},
        {admission::kHowSnap, 49152, 49152, 200000, 49152, "a diverging prompt as long as a 200,000-position history: the snapshot, not the history's end"},
    };
    size_t good = 0;
    for (const auto& c : cases) {
      const int got = admission::restart_upto(c.how, c.q, c.snap, c.end_pos);
      good += got == c.want;
      if (got != c.want) std::printf("  FAIL %s: %d, wanted %d\n", c.what, got, c.want);
    }
    check(good == sizeof cases / sizeof *cases, "restart_upto: the bound of a snapshot, an end, a live and a cold restart");
    admission::In in;
    in.has_src = true, in.src_is_s = true, in.q = 98300, in.how = admission::kHowEnd, in.upto = 98400, in.new_session = false, in.s_h = 41, in.src_h = 41, in.slot = 1;
    int32_t fb = -2;
    const std::vector<StateOp> v = admission::build(in, &fb);
    int at = -1;
    for (size_t i = 0; i < v.size(); ++i)
      if (v[i].op == kStAttach) at = (int)i;
    check(at >= 0 && v[at].b == 98400, "an end restart's attach carries the end bookmark's position, not q (" + std::to_string(at >= 0 ? v[at].b : -1) + ")");
    // a restart at 0 attaches with the bound -1 (0 is a request with no base), which the command reads as a bound of 0: nothing comes back
    in.q = 0, in.how = admission::kHowCold, in.upto = admission::restart_upto(in.how, in.q, 0, 20412);
    const std::vector<StateOp> z = admission::build(in, &fb);
    int atz = -1;
    for (size_t i = 0; i < z.size(); ++i)
      if (z[i].op == kStAttach) atz = (int)i;
    check(atz >= 0 && z[atz].b == -1 && srv::attach_bound(z[atz].b) == 0, "a restart at 0 attaches with the bound 0 (the op's -1), not with the first piece");
    check(srv::attach_bound(0) == INT32_MAX && srv::attach_bound(8192) == 8192 && srv::attach_bound(-1) == 0, "the command reads the op's bound: > 0 itself, 0 everything (no base), < 0 nothing");
    // a caller that does not set it gets the whole conversation back (the fail-safe: an end restore after a bound that stopped short could abort)
    admission::In dflt;
    dflt.has_src = true, dflt.src_is_s = true, dflt.q = 98300, dflt.how = admission::kHowEnd, dflt.s_h = 41, dflt.src_h = 41, dflt.slot = 1;
    const std::vector<StateOp> d = admission::build(dflt, &fb);
    int atd = -1;
    for (size_t i = 0; i < d.size(); ++i)
      if (d[i].op == kStAttach) atd = (int)i;
    check(atd >= 0 && d[atd].b == INT32_MAX && srv::attach_bound(d[atd].b) == INT32_MAX, "an In whose upto is not set attaches with no bound: the whole conversation comes back");
    in.has_src = false;
    const std::vector<StateOp> w = admission::build(in, &fb);
    int at2 = -1;
    for (size_t i = 0; i < w.size(); ++i)
      if (w[i].op == kStAttach) at2 = (int)i;
    check(at2 >= 0 && w[at2].b == 0, "a request with no base attaches with no bound (0: everything)");
  }
  std::printf("%s\n", fails ? "FAILED" : "admission_ops_test: all checks passed");
  return fails ? 1 : 0;
}
