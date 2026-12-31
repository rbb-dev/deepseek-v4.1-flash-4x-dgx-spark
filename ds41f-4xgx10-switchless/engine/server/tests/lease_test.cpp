// server/lease.h and frames.h's protocol 9: image memory lent per request. The frames byte
// for byte and by version; the book's answers to kStage (whole sizes, granted at once when held, refused over the largest lease, a
// charge bug when it grows after the SUBMIT), the grants in the order the asks began to wait, the admission only when the final size is
// held, a lease held to its request's DONE, and the groups tenant 2 must hold. Host only.
#include <cstdio>
#include <cstring>
#include <vector>

#include "../frames.h"
#include "../lease.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
constexpr uint64_t MiB = 1ull << 20;
}  // namespace

int main() {
  // ---- the frames
  check(fe::kVersionLease == 9 && fe::kStage == 0x08 && fe::kStaged == 0x89 && fe::kWaitLease == 5 && fe::kPixelsGone == 1,
        "protocol 9: kStage 0x08, kStaged 0x89, kWaitLease 5, kPixelsGone 1");
  check(frames::version_ok(fe::kVersionLease) && frames::has_prefix(fe::kVersionLease) && frames::has_pull(fe::kVersionLease),
        "version 9 is accepted and has everything 8 has");
  check(frames::has_lease(fe::kVersionLease) && !frames::has_lease(fe::kVersionPull), "version 9 leases; version 8 does not");
  frames::LeaseCaps lc;
  lc.lease_max_bytes = 1434 * MiB, lc.lease_unit_bytes = 2916352, lc.pull_window_bytes = 2 * 9216 * 588, lc.text_frame_max_bytes = 33554432,
  lc.linger_ms = 30000, lc.ablit_slots = 2, lc.ablit_print = 0xdeadbeefu;
  {
    const std::vector<char> c8 = frames::caps_frame(fe::kVersionPull, 1234, lc), c9 = frames::caps_frame(fe::kVersionLease, 1234, lc);
    fe::FrameHeader h8{}, h9{};
    fe::Caps cp{};
    std::memcpy(&h8, c8.data(), sizeof h8);
    if (c9.size() >= sizeof h9) std::memcpy(&h9, c9.data(), sizeof h9);
    if (c9.size() == 8 + sizeof cp) std::memcpy(&cp, c9.data() + 8, sizeof cp);
    check(c8.size() == 8 + 16 && h8.size == 16, "Caps to version 8: its 16 bytes, unchanged");
    check(c9.size() == 8 + 64 && h9.size == 64 && cp.max_image_rows == 1234 && cp.lease_max_bytes == 1434 * MiB && cp.lease_unit_bytes == 2916352 &&
              cp.pull_window_bytes == 2 * 9216 * 588 && cp.text_frame_max_bytes == 33554432 && cp.linger_ms == 30000 &&
              cp.flags == (fe::kCapsHeldFollows | fe::kCapsAblitSlots | fe::kCapsAblitPrint) && cp.ablit_slots == 2 && cp.ablit_print == 0xdeadbeefu,
          "Caps to version 9: 64 bytes, the lease fields, HELD follows, the abliteration variants loaded and their fingerprint");
  }
  {
    const fe::Staged st{77, 1 * MiB, 2 * MiB, 3 * MiB, fe::kStagedReadEnded, fe::kMayReadAgain};
    const std::vector<char> b = frames::staged_frame(fe::kVersionLease, st);
    fe::FrameHeader h{};
    fe::Staged got{};
    if (b.size() == 8 + 40) std::memcpy(&h, b.data(), 8), std::memcpy(&got, b.data() + 8, 40);
    check(b.size() == 8 + 40 && h.type == fe::kStaged && h.size == 40 && got.req_id == 77 && got.w_bytes == 3 * MiB && got.state == fe::kStagedReadEnded &&
              got.flags == fe::kMayReadAgain,
          "kStaged: 0x89, 40 bytes: req_id, F, E, W, state, flags");
    check(frames::staged_frame(fe::kVersionPull, st).empty(), "no kStaged to a connection of version 8");
  }
  {
    fe::Stage x{9, 4 * MiB, 10 * MiB, 0, fe::kStageFinal, 0}, got{};
    char b[48];
    std::memcpy(b, &x, 40);
    check(frames::parse_stage(b, 40, fe::kVersionLease, &got) && got.req_id == 9 && got.e_bytes == 10 * MiB && got.flags == fe::kStageFinal,
          "kStage: 40 bytes read on version 9");
    check(!frames::parse_stage(b, 40, fe::kVersionPull, &got), "kStage on version 8: malformed");
    check(!frames::parse_stage(b, 39, fe::kVersionLease, &got) && !frames::parse_stage(b, 41, fe::kVersionLease, &got), "kStage of any other length: malformed");
    x.reserved = 1;
    std::memcpy(b, &x, 40);
    check(!frames::parse_stage(b, 40, fe::kVersionLease, &got), "kStage with its reserved field set: malformed");
  }
  {
    fe::PixelsHeader h{5, 2, fe::kPixelsGone};
    check(frames::pixels_gone(fe::kVersionLease, h, 0), "kPixels with kPixelsGone and no bytes on version 9: the images were let go");
    check(!frames::pixels_gone(fe::kVersionPull, h, 0), "... not on version 8 (its reserved field is 0 there)");
    h.reserved = 0;
    check(!frames::pixels_gone(fe::kVersionLease, h, 588), "a kPixels frame with bytes is an image");
  }

  // ---- the book
  lease::Book bk(1434 * MiB);
  const lease::Size a{4 * MiB, 10 * MiB, 100 * MiB};
  check(bk.stage(1, a, false) == lease::Answer::Waits && bk.has(1) && bk.waiting() == 1, "a first ask waits for the store's groups");
  check(!bk.holds(1), "... and its request is not admitted");
  check(bk.want_bytes() == a.sum() && bk.held_bytes() == 0, "tenant 2 must hold what the open asks want");
  const lease::Size b{2 * MiB, 10 * MiB, 50 * MiB};
  check(bk.stage(2, b, true) == lease::Answer::Waits, "a second ask waits behind it");
  std::vector<uint64_t> g = bk.grant(a.sum() + 1);
  check(g == std::vector<uint64_t>{1}, "the store lends enough for the first only: the first is granted, in order (not the smaller second)");
  check(!bk.holds(1), "a size held but not final: not yet (the SUBMIT follows the final kStage)");
  g = bk.grant(a.sum() + b.sum());
  check(g == std::vector<uint64_t>{2}, "red: the second is granted beside the first: no room is kept for growth of the first that may never come");
  check(bk.stage(1, a, true) == lease::Answer::Granted && bk.holds(1), "the first's final size, as held: granted at once");
  g = bk.grant(a.sum() + b.sum());
  check(bk.waiting() == 0 && bk.held_bytes() == a.sum() + b.sum(), "both held, nothing waits");
  check(bk.holds(2), "a final size held: its request is admitted");
  check(bk.stage(1, {4 * MiB, 10 * MiB, 60 * MiB}, true) == lease::Answer::Granted && bk.holds(1), "a final size under what is held: granted at once");
  bk.submitted(1);
  check(!bk.charge_bug(1), "no charge bug before one");
  check(bk.stage(1, {4 * MiB, 10 * MiB, 200 * MiB}, false) == lease::Answer::ChargeBug, "a lease that grows after its SUBMIT: a charge bug");
  // the charge bug stays on the lease: a request still waiting for admission when it comes (no pull slot yet) is ended with it at
  // admission, so the error is never lost and the request never waits for pixels until --pull-timeout-s
  check(bk.charge_bug(1) && bk.find(1)->asked.w == 60 * MiB, "the charge bug is kept on the lease (its size unchanged) for the request's admission");
  check(!bk.charge_bug(2) && !bk.charge_bug(99), "other leases and an unknown one: none");
  check(bk.stage(3, {1434 * MiB, 0, 1}, false) == lease::Answer::Refused && !bk.has(3), "over the largest lease: refused, nothing held");
  check(bk.fe_want() == (4 + 10 + 2 + 10) * MiB && bk.fe_largest() == 14 * MiB, "rank 0's slice: the leases' F + E, and the largest");
  const lease::Lease* l2 = bk.find(2);
  check(l2 && l2->granted.f == b.f && l2->granted.e == b.e && l2->granted.w == b.w, "a lease holds its F, E and W until it is closed (its request's end)");
  const lease::Lease* l1 = bk.find(1);
  check(l1 && l1->granted.f == a.f && l1->granted.e == a.e, "the first one too");
  check(bk.stage(2, {}, false) == lease::Answer::Closed && !bk.has(2), "a kStage of 0: closed");
  bk.close(1);
  check(bk.open() == 0 && bk.want_bytes() == 0 && bk.held_bytes() == 0, "the request ended: closed, nothing held");
  check(lease::groups_for(0, 64 * 2916352ull) == 0 && lease::groups_for(1, 64 * 2916352ull) == 1 &&
            lease::groups_for(64 * 2916352ull + 1, 64 * 2916352ull) == 2,
        "tenant 2 lends whole groups covering the bytes");

  // ---- the work areas at first use
  using A = lease::Areas;
  check(lease::areas_goal(true, false, false) == A::Take, "a request that may encode and no areas: take them");
  check(lease::areas_goal(false, true, false) == A::Take, "a request waiting for them: take them");
  check(lease::areas_goal(true, false, true) == A::Keep, "held while one may encode: keep");
  check(lease::areas_goal(false, false, false) == A::Keep, "not held and nobody wants them: nothing to do");
  check(lease::areas_goal(false, false, true) == A::GiveBack, "S6, the areas go back at once: GiveBack [Keep]");
  {  // a read the begin found to reach an image asks for the areas at every later admission, whatever the tell says
    check(lease::needs_areas(false, false) && !lease::needs_areas(false, true) && lease::needs_areas(true, true) && lease::needs_areas(true, false),
          "needs_areas: asks unless told it reads no image, and always once its begin found it does");
  }
  {  // the begin asks for the areas only for a pulling read that reaches an image with its images not set up and no leave to encode
    check(lease::begin_asks_areas(true, true, false, false), "a read told no image whose restart reaches one: asks");
    check(!lease::begin_asks_areas(true, false, false, false) && !lease::begin_asks_areas(false, true, false, false) && !lease::begin_asks_areas(true, true, true, false) &&
              !lease::begin_asks_areas(true, true, false, true),
          "no image reached, a whole read, images set up already, already let encode: does not ask");
  }
  {  // the tenant is idle exactly when the areas are given back, never while they are kept or taken for a request
    bool agree = true;
    for (const bool may : {false, true})
      for (const bool waits : {false, true}) agree = agree && lease::areas_idle(may, waits) == (lease::areas_goal(may, waits, true) == A::GiveBack);
    check(agree, "the work tenant is idle exactly when areas_goal gives the areas back (no request may encode and none waits)");
    check(!lease::areas_idle(false, true) && !lease::areas_idle(true, false) && lease::areas_idle(false, false), "a request waiting for the areas (promoted to admission): the tenant is not idle");
  }
  check(lease::media_hold(0, 9 * 64 * 2916352ull) == 0, "S6, image staging holds only the asks: media_hold(0, 9 groups) == 0 [9 groups]");

  // ---- the end of a read's encoding: the work areas are owed no more
  {
    struct Sp {
      uint32_t start, rows;
    };
    const std::vector<Sp> sp{{10, 4}, {30, 4}, {50, 4}};
    using V = std::vector<char>;
    check(!lease::encode_finished(false, sp, V{1, 1, 1}, 0, 0), "encode_finished: not a pixel request: false");
    check(!lease::encode_finished(true, std::vector<Sp>{}, V{}, 0, 0), "encode_finished: no spans: false");
    check(!lease::encode_finished(true, sp, V{1, 1}, 0, 0) && !lease::encode_finished(true, sp, V{1, 1, 1, 1}, 0, 0),
          "encode_finished: no encode state (not one entry a span): false");
    check(lease::encode_finished(true, sp, V{1, 1, 1}, 0, 0), "encode_finished: every image written: true");
    check(!lease::encode_finished(true, sp, V{1, 1, 0}, 0, 0), "encode_finished: the last image not yet written, the read at the start: false");
    check(!lease::encode_finished(true, sp, V{1, 1, 0}, 0, 53), "encode_finished: an unwritten image ends one row past the read position: false");
    check(lease::encode_finished(true, sp, V{1, 1, 0}, 0, 54), "encode_finished: an unwritten image wholly behind the read position: true");
    check(!lease::encode_finished(true, sp, V{1, 1, 2}, 0, 0) && lease::encode_finished(true, sp, V{1, 1, 2}, 0, 54),
          "encode_finished: an image queued beside decode (2) is owed until the read is past it");
    check(!lease::encode_finished(true, sp, V{1, 1, 3}, 0, 0), "encode_finished: only 1 means written");
    check(lease::encode_finished(true, sp, V{0, 1, 1}, 1, 0) && !lease::encode_finished(true, sp, V{0, 1, 1}, 0, 0),
          "encode_finished: the images before img_first are not this read's");
    check(lease::encode_finished(true, sp, V{0, 0, 0}, 3, 0), "encode_finished: a read that holds no span (img_first past them): true");
    // a follow-up read that reaches no image: no encode state, img_first past the spans; it owes the encoder nothing
    check(lease::encode_finished(true, sp, V{}, 3, 0), "encode_finished: a read that reaches no image has no encode state (enc empty, img_first past the spans): true");
    check(lease::encode_finished(true, sp, V{}, 3, 500), "encode_finished: the same, the read at any position: true");
    check(!lease::encode_finished(true, sp, V{}, 0, 0), "encode_finished: enc freed at a read's end, img_first not past the spans: still false (not finished)");
    check(!lease::encode_finished(true, sp, V{}, 2, 0), "encode_finished: enc empty, the last span still reached: false");
    check(!lease::encode_finished(false, sp, V{}, 3, 0), "encode_finished: no pixels: false, whatever img_first");
  }

  // ---- the request-frames line
  {
    const uint64_t tmax = lease::text_frame_max(4194304);
    check(tmax >= 4ull * 4194304 && tmax <= 4ull * 4194304 + (1u << 20), "a text SUBMIT may be the largest prompt's ids (4 B a position) and a little more");
    check(lease::frame_readable(tmax, false, false, 0, tmax) && !lease::frame_readable(tmax + 1, false, false, 0, tmax),
          "a SUBMIT with no lease over the text bound: refused unread");
    check(lease::frame_readable(10 * MiB, true, false, 20 * MiB, tmax) && !lease::frame_readable(10 * MiB + 1, true, false, 20 * MiB, tmax),
          "a whole-frame pixel SUBMIT: read within half its lease's E (the payload and the request's copy), refused past it");
    check(!lease::frame_readable(tmax + 1, true, true, 1ull << 40, tmax), "a pulling SUBMIT holds no pixels: the text bound");
    check(lease::pull_covered(2 * 9216 * 588, 2 * 9216 * 588) && !lease::pull_covered(2 * 9216 * 588 - 1, 2 * 9216 * 588),
          "a pulling request's E holds its read's window");
  }

  {  // whether a pass of the loop would grant a waiting ask now (a decoding run pauses for it, so an image request never waits for its
     // lease's grant until a long run of the decoders ends)
    lease::Book g(1434 * MiB);
    check(!g.grantable(100 * MiB), "no ask waiting: nothing to grant");
    g.stage(1, {4 * MiB, 10 * MiB, 30 * MiB}, true);  // 44 MiB
    g.stage(2, {4 * MiB, 10 * MiB, 10 * MiB}, true);  // 24 MiB, behind it
    check(!g.grantable(40 * MiB), "the first ask does not fit (the later, smaller one does not pass it): not grantable");
    check(g.grantable(44 * MiB), "the first ask fits: grantable");
    g.grant(44 * MiB);
    check(!g.grantable(60 * MiB) && g.grantable(68 * MiB), "the second after the first is held: only once the bytes cover both");
    g.grant(68 * MiB);
    check(!g.grantable(1000 * MiB), "every ask granted: nothing to grant");
  }
  {  // a grant fits three lines: T, W and F + E
    lease::Book g(1434 * MiB);
    g.stage(1, {30 * MiB, 10 * MiB, 20 * MiB}, true);
    check(!g.grantable({100 * MiB, 19 * MiB, 40 * MiB}) && !g.grantable({100 * MiB, 20 * MiB, 39 * MiB}) && !g.grantable({59 * MiB, 20 * MiB, 40 * MiB}) && g.grantable({60 * MiB, 20 * MiB, 40 * MiB}),
          "red: an ask short of any one of them waits");
    check(g.grant({100 * MiB, 19 * MiB, 81 * MiB}).empty() && g.held_bytes() == 0 && g.grant({100 * MiB, 60 * MiB, 40 * MiB}).size() == 1, "red: and is granted once it fits all");
    g.stage(2, {5 * MiB, 0, 40 * MiB}, true);
    check(!g.grantable({200 * MiB, 60 * MiB, 40 * MiB}), "red: what the first holds counts on each line of its own");
    g.stage(1, {0, 0, 0}, false);
    check(!g.grantable({200 * MiB, 39 * MiB, 40 * MiB}) && g.grantable({200 * MiB, 40 * MiB, 40 * MiB}), "red: the first one's F + E, gone, give the next no W");
  }
  {  // a limit is set in whole pages
    lease::Book g(1434 * MiB);
    g.stage(1, {MiB + 1, 0, MiB - 1}, true);
    check(!g.grantable(2 * MiB) && g.grantable(2 * MiB + 4096), "red: an ask whose parts share a page waits for one more");
  }
  {  // the tops: the oldest growing lease always has its way
    const uint64_t any = ~0ull;
    lease::Book g(100 * MiB);
    for (uint64_t id = 1; id <= 5; ++id) g.stage(id, {60 * MiB, 0, 10 * MiB}, true);
    const lease::Room tops(any, any, any, any, 200 * MiB);
    check(g.next(tops).held_bytes() == 3 * 70 * MiB && g.next(tops).waiting() == 0, "red: as many asks as the top holds, in order, are what the memory is for");
    check(g.grant(tops) == std::vector<uint64_t>({1, 2, 3}) && !g.grantable(tops), "red: and are granted, the others wait");
    g.close(2);
    check(g.grant(tops) == std::vector<uint64_t>({4}), "red: the next one follows as one ends");
    lease::Book b(100 * MiB);
    b.stage(1, {40 * MiB, 0, 0}, false), b.grant(tops), b.stage(2, {90 * MiB, 0, 0}, false), b.stage(3, {60 * MiB, 0, 0}, false);
    check(b.grant(tops) == std::vector<uint64_t>({2}), "red: a younger ask waits where the oldest lease could no longer reach the largest one's size");
    b.stage(1, {50 * MiB, 0, 0}, true);
    check(b.grant(tops) == std::vector<uint64_t>({1}), "... that one never");
    b.submitted(1), b.close(1);
    check(b.grant(tops) == std::vector<uint64_t>({3}), "... and is granted once that one has ended");
  }
  {  // any number of growing leases under any tops: every one ends
    uint64_t x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&](uint64_t m) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return m ? x % m : 0; };
    int stuck = 0, over = 0;
    for (int c = 0; c < 400; ++c) {
      const uint64_t most = 100, fe_top = most + rnd(200), w_top = most + rnd(200);
      const lease::Room tops(~0ull, ~0ull, ~0ull, w_top, fe_top);
      lease::Book b(most);
      const int n = 2 + (int)rnd(30);
      struct L { int stage = 0, runs = 0; lease::Size s; };
      std::vector<L> l((size_t)n);
      int open = n;
      for (int t = 0; t < 4000 && open; ++t) {
        for (int i = 0; i < n; ++i) {
          L& a = l[(size_t)i];
          const uint64_t id = (uint64_t)i + 1;
          if (a.stage < 0 || rnd(3)) continue;
          const lease::Lease* at = b.find(id);
          if (at && at->order) continue;  // it waits for an answer
          if (a.stage == 3) {
            b.submitted(id);
            if (++a.runs > 5) b.close(id), a.stage = -1, --open;
            continue;
          }
          const uint64_t room = most - a.s.sum();
          a.s.f += rnd(room + 1) / (a.stage == 2 ? 1 : 2) + (a.s.zero() ? 1 : 0), a.s.f = std::min(a.s.f, most);
          a.s.w += rnd(most - a.s.sum() + 1);
          b.stage(id, a.s, ++a.stage == 3);
        }
        b.grant(tops);
        const lease::Size h = b.held_size();
        over += h.f + h.e > fe_top || h.w > w_top;
      }
      stuck += open > 0;
    }
    std::printf("400 crowds of growing leases under random tops: %d stuck, %d over a top\n", stuck, over);
    check(stuck == 0 && over == 0, "red: under random tops every one of many growing leases ends");
  }
  {  // an engine without --leases still speaks protocol 9 (Caps' lease fields 0); a front-end that stages anyway is
     // answered at once, never left waiting: a growing ask granted as asked, a close closed (the reader answers it; nothing is queued)
    const fe::Stage grow{7, 4 * MiB, 10 * MiB, 0, (uint32_t)fe::kStageFinal, 0}, shut{7, 0, 0, 0, 0, 0};
    const fe::Staged a = frames::staged_without_leases(grow), b = frames::staged_without_leases(shut);
    check(a.req_id == 7 && a.state == fe::kStagedGranted && a.f_bytes == 4 * MiB && a.e_bytes == 10 * MiB && a.w_bytes == 0,
          "no leases: a kStage is granted at once as asked");
    check(b.req_id == 7 && b.state == fe::kStagedClosed && b.f_bytes == 0, "no leases: a close is answered closed");
  }
  {  // a re-stage over the largest lease closes the lease (what it held goes back), never leaves it orphaned
    lease::Book r(1434 * MiB);
    r.stage(5, {100 * MiB, 10 * MiB, 0}, false);
    r.grant(200 * MiB);
    check(r.find(5) && r.held_bytes() == 110 * MiB, "a lease granted (110 MiB held)");
    check(r.stage(5, {1430 * MiB, 10 * MiB, 0}, true) == lease::Answer::Refused, "its growth past the largest lease: refused");
    check(!r.has(5) && r.held_bytes() == 0 && r.want_bytes() == 0, "... and closed: nothing of it stays in the book");
    // sizes that would wrap a u64 sum are over the largest lease, whatever the sum wraps to
    check(r.stage(6, {1ull << 63, 1ull << 63, 5}, false) == lease::Answer::Refused && !r.has(6), "f = e = 2^63: refused (the sum would wrap to 5)");
    check(r.stage(7, {~0ull, 2, 0}, false) == lease::Answer::Refused && !r.has(7), "f = 2^64-1: refused (the sum would wrap to 1)");
    // a shrinking re-stage before the SUBMIT lowers the grant: the memory the front-end gave back is lent no more
    r.stage(8, {64 * MiB, 10 * MiB, 0}, false);
    r.grant(100 * MiB);
    check(r.stage(8, {16 * MiB, 10 * MiB, 0}, true) == lease::Answer::Granted && r.find(8)->granted.f == 16 * MiB && r.held_bytes() == 26 * MiB,
          "a smaller re-stage before the SUBMIT: the grant follows it down (26 MiB held)");
  }
  {  // when the sum of the waiting asks is more than tenant 2 can grow to, its goal falls to the held leases and the
     // first waiting ask (in grant order), so that one is granted; the rest follow one at a time
    lease::Book w(1434 * MiB);
    w.stage(1, {4 * MiB, 10 * MiB, 0}, true);
    w.grant(14 * MiB);  // held
    w.stage(2, {700 * MiB, 10 * MiB, 0}, true);  // first waiting
    w.stage(3, {700 * MiB, 10 * MiB, 0}, true);  // second waiting
    check(w.want_bytes() == (14 + 710 + 710) * MiB, "the sum: everything held and asked (1434 MiB)");
    check(w.next(0, 1).held_bytes() == (14 + 710) * MiB && w.next(0).held_bytes() == w.want_bytes(), "the first ask's goal: the held leases and the first waiting ask (724 MiB)");
    w.grant(724 * MiB);
    check(w.next(0, 1).held_bytes() == (14 + 710 + 710) * MiB, "once it is granted, the next waiting ask is the first");
    lease::Book none(1434 * MiB);
    check(none.next(0, 1).held_bytes() == 0, "an empty book: 0");
    w.stage(4, {300 * MiB, 0, 0}, false), w.grant({~0ull});
    w.stage(5, {200 * MiB, 0, 0}, false), w.stage(4, {900 * MiB, 0, 0}, true);
    check(w.next(0, 1).held_bytes() == (14 + 710 + 710 + 900) * MiB, "a waiting lease's own part counts once it is granted the rest");
    w.stage(6, {50 * MiB, 0, 0}, false), w.grant({~0ull}), w.stage(6, {60 * MiB, 0, 0}, false), w.stage(5, {250 * MiB, 0, 0}, false);
    check(w.next(0, 1).held_bytes() == (14 + 710 + 710 + 900 + 250 + 50) * MiB, "red: the first ask's goal holds what later ones hold already");
  }
  {
    lease::Book k(100 * MiB);
    k.stage(1, {10 * MiB, 10 * MiB, 10 * MiB}, false);  // A: 30 MiB, not final
    k.grant(60 * MiB);
    check(k.find(1)->granted.sum() == 30 * MiB, "A, the oldest, granted its 30 MiB");
    k.stage(2, {10 * MiB, 10 * MiB, 10 * MiB}, false);  // B: 30 MiB, not final
    k.grant(60 * MiB);
    check(k.find(2)->granted.sum() == 30 * MiB, "red: B is granted its 30 MiB beside A: nothing of the store is kept for A's growth");
    k.stage(1, {20 * MiB, 10 * MiB, 20 * MiB}, false);  // A grows to 50 MiB
    k.stage(2, {20 * MiB, 10 * MiB, 10 * MiB}, false);  // B grows to 40 MiB
    k.grant(60 * MiB);
    check(k.waiting() == 2 && k.first_waiting() == 1, "red: both wait to grow, A first in line");
    check(k.granted_unsubmitted() == 0, "red: nothing granted to a lease that waits for nothing: nothing will free room for A");
    k.close(1);
    k.grant(60 * MiB);
    check(k.find(2)->granted.sum() == 40 * MiB, "then B is granted its 40 MiB");
  }
  {
    lease::Book k(100 * MiB);
    k.stage(1, {10 * MiB, 10 * MiB, 10 * MiB}, false);
    k.grant(30 * MiB);
    k.stage(1, {20 * MiB, 10 * MiB, 20 * MiB}, false);
    k.grant(30 * MiB);
    check(k.held_bytes() == 30 * MiB && k.first_waiting() == 1 && k.granted_unsubmitted() == 0,
          "a lone lease waiting to grow: 30 MiB held, all its own: nothing else will free room (2569bc3 counted held_bytes, 30 MiB, as another's)");
    lease::Book k2(100 * MiB);
    k2.stage(1, {10 * MiB, 10 * MiB, 10 * MiB}, false);
    k2.grant(30 * MiB);
    k2.stage(2, {1 * MiB, 1 * MiB, 1 * MiB}, true);
    k2.grant(33 * MiB);
    k2.stage(1, {20 * MiB, 10 * MiB, 20 * MiB}, false);
    k2.grant(33 * MiB);
    check(k2.find(2)->granted.sum() == 3 * MiB && k2.first_waiting() == 1 && k2.granted_unsubmitted() == 3 * MiB,
          "red: another lease granted (beside A's part, no room kept) and not waiting: its 3 MiB count, and A waits for it");
  }
  {
    lease::Book k(100 * MiB);
    k.stage(1, {1 * MiB, 1 * MiB, 1 * MiB}, true);
    k.stage(2, {2 * MiB, 2 * MiB, 1 * MiB}, true);
    k.grant(8 * MiB);
    k.submitted(1);
    k.stage(3, {10 * MiB, 10 * MiB, 10 * MiB}, false);
    k.grant(8 * MiB);
    check(k.find(1)->granted.sum() == 3 * MiB && k.find(2)->granted.sum() == 5 * MiB && k.waiting() == 1 && k.granted_unsubmitted() == 5 * MiB,
          "S1 and img_grow, only a lease with no request yet counts: granted_unsubmitted() == 5 MiB [8 MiB]");
  }
  {
    lease::Book k(100 * MiB);
    k.stage(1, {10 * MiB, 10 * MiB, 10 * MiB}, false);  // A: 30 MiB, not final
    k.grant(k.want_bytes() + k.reserve_want());
    k.stage(2, {10 * MiB, 10 * MiB, 10 * MiB}, false);  // B: 30 MiB
    check(k.reserve_want() == 0, "red: a younger ask waits beside the oldest, not final: tenant 2 wants the asks only (the old rule: 70 MiB more)");
    check(k.grantable(k.want_bytes()), "red: with the asks held the younger ask is grantable");
  }
  {  // images only in the settings they were tested in on the Sparks: the 128-row build (the one the encoder-freeze test runs, CMake's
     // default DSK_WIDE_ROWS), DSGB10_WIDE unset or 128, --kv-split tiered (served.h's default, which every GPU case starts with), not
     // --exact
    check(lease::images_untested(128, 0, 1, false) == nullptr && lease::images_untested(128, 128, 1, false) == nullptr,
          "the tested settings: images served (128 rows, DSGB10_WIDE unset or 128, --kv-split tiered, not --exact)");
    check(lease::images_untested(96, 0, 1, false) != nullptr && lease::images_untested(64, 0, 1, false) != nullptr, "a 64- or 96-row build: refused");
    check(lease::images_untested(128, 96, 1, false) != nullptr, "DSGB10_WIDE under 128: refused");
    check(lease::images_untested(128, 0, 0, false) != nullptr && lease::images_untested(128, 0, 2, false) != nullptr, "--kv-split off or max: refused");
    check(lease::images_untested(128, 0, 1, true) != nullptr, "--exact: refused");
    // the leases need the helper: without it nothing raises a media worker's container above its idle line, so every leased call
    // would be refused (its charge over a limit of idle + 0)
    check(lease::images_mode_ok(true, 8, true), "images: --leases, the helper and the encoder beside decode");
    check(lease::images_refused(true, true, false, false) && lease::images_refused(true, false, true, false),
          "a lease engine refuses an older connection's images, pixels or rows sent as rows");
    check(lease::images_refused(true, false, true, true), "a lease engine refuses rows sent as rows on a protocol-9 connection too (no lease accounts for them)");
    check(!lease::images_refused(true, true, false, true) && !lease::images_refused(true, false, false, false) &&
              !lease::images_refused(false, false, true, false),
          "a protocol-9 connection's pixels, an older one's text, and any rows on an engine without leases go on");
    check(!lease::images_mode_ok(true, 8, false), "images with --leases but no helper (--memlimit-socket): refused");
    check(!lease::images_mode_ok(false, 8, true) && !lease::images_mode_ok(true, 0, true), "images without --leases, or without the encoder beside decode: refused");
  }
  {  // kHeld at the connect (kVersionLease): u32 n, u32 0, u64 session_id[n]; nothing to an older connection
    const std::vector<uint64_t> ids{0x11, 0x7265636c6c000001ull, 42};
    const std::vector<char> f = frames::held_frame(fe::kVersionLease, ids);
    fe::FrameHeader h{};
    fe::ReconcileHead rh{};
    bool ok = f.size() == sizeof h + sizeof rh + 3 * 8;
    if (ok) {
      std::memcpy(&h, f.data(), sizeof h), std::memcpy(&rh, f.data() + sizeof h, sizeof rh);
      std::vector<uint64_t> got(rh.n);
      if (rh.n == 3) std::memcpy(got.data(), f.data() + sizeof h + sizeof rh, 3 * 8);
      ok = h.type == fe::kHeld && h.size == sizeof rh + 3 * 8 && rh.n == 3 && rh.reserved == 0 && got == ids;
    }
    check(ok, "kHeld: header, n and 0, then the held sessions' ids");
    const std::vector<char> none = frames::held_frame(fe::kVersionLease, {});
    check(none.size() == sizeof(fe::FrameHeader) + sizeof(fe::ReconcileHead), "kHeld with no session: the head alone (n 0)");
    check(frames::held_frame(fe::kVersionPull, ids).empty(), "no kHeld to a connection below protocol 9");
  }
  {  // the reconcile frames, both ways (protocol 9): u32 n, u32 0, u64 req_id[n]
    std::vector<uint64_t> ids{3, 9, 12};
    std::vector<char> f = frames::reconciled_frame(fe::kVersionLease, ids);
    check(f.size() == sizeof(fe::FrameHeader) + 8 + 3 * 8, "kReconciled: header, n, then the ids");
    std::vector<uint64_t> got;
    check(frames::parse_reconcile(f.data() + sizeof(fe::FrameHeader), f.size() - sizeof(fe::FrameHeader), fe::kVersionLease, &got) && got == ids,
          "kReconcile parses what kReconciled writes (the same layout)");
    check(!frames::parse_reconcile(f.data() + sizeof(fe::FrameHeader), f.size() - sizeof(fe::FrameHeader) - 1, fe::kVersionLease, &got) &&
              !frames::parse_reconcile(f.data() + sizeof(fe::FrameHeader), f.size() - sizeof(fe::FrameHeader), fe::kVersionPull, &got) &&
              frames::reconciled_frame(fe::kVersionPull, ids).empty(),
          "a wrong length or protocol 8: malformed; nothing sent below protocol 9");
  }
  std::printf("lease_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
