// The start's rule for the disk tier's files (model/start_rule.h, model/disk_want.h; host only, no GPU): whether the four ranks reuse the files they found, how
// big the tier is, whether it is cut to the smallest offer after the start took the kept conversations back, and whether a cut that was forced by room is undone
// when the room comes back. Each rank brings its offer (free space less the margin, at most --disk-gib), whether its file is fit to reuse, the file's size, the
// identity of its header, the size the file had before a start cut it for want of room (recorded beside the file) and whether its offer is its free space; the
// decision is made from the four ranks' answers alone, so every rank reaches the same one.
//
//   K  a rank's offer is never less than what its file holds of the disk, up to --disk-gib
//   A  every file fit, of one size and identity, every offer at least the size: reused as it is, nothing cut, nothing grown
//   B  the files fit and are alike but the smallest offer is below their size (a start that was offered 511.93 GiB for a 512.00 GiB file because other tags' files
//      filled the disk): reused, and the tier is cut to the smallest offer after the start
//   C  every other refusal stands: a file that is not fit, identities that differ, --cache-wipe, no file: new files of the smallest offer, no cut, even when an offer
//      is below the size
//   D  a smallest offer under 1 GiB is no tier this start, but fit files are left as they are for the next start (never deleted for a transient shortage); files
//      that are not fit are not kept
//   E  files of different sizes (a cut that was interrupted between ranks) are reused: every file is cut to the smallest size or the smallest offer
//   F  the same decision from the four answers in any order
//   G  the floor is a parameter (the store tests have small files): a smaller floor lets a smaller cut through, and the default is 1 GiB
//   H  a cut forced by room is recorded and undone when the room comes back, never past the offer (--disk-gib is in it), never when the size was chosen by
//      --disk-gib or the dashboard, never together with a cut
//   I  the record beside the file: written whole, read back, cleared, and a damaged one reads as none
//   J  a tier that is reused is opened whatever its size: a cut to 1 GiB leaves a whole number of blocks, a little under 1 GiB, and the next start (and the one after)
//      must find it and keep it, never delete it for being under the least a NEW tier is made of
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "model/disk_want.h"
#include "model/start_rule.h"
#include "model/store_geom.h"
#include "model/tests/tmp_dirs.h"

using model::startrule::Check;
using model::startrule::Decision;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what.c_str());
  else std::printf("ok   %s\n", what.c_str());
}

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t kIdent = 0x1234abcd5678ef01ull;

// four ranks that found a fit file of `bytes`, each with the offer given
struct Four {
  Check c[4];
  Four(uint64_t bytes, uint64_t o0, uint64_t o1, uint64_t o2, uint64_t o3) {
    const uint64_t offers[4] = {o0, o1, o2, o3};
    for (int r = 0; r < 4; ++r) c[r] = {offers[r], 1, bytes, kIdent, 0, 0};
  }
  Decision decide() const { return model::startrule::decide(c); }
};

static std::string gib(uint64_t b) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.2f GiB", b / (double)GiB);
  return buf;
}

static bool nothing_else(const Decision& d) { return !d.keep && d.want == 0 && !d.clear_want && d.grow_to == 0 && !d.grow_full; }

int main() {
  // ---- A: nothing to cut or grow
  {
    const Decision d = Four(512 * GiB, 600 * GiB, 600 * GiB, 600 * GiB, 600 * GiB).decide();
    check(d.reuse && d.bytes == 512 * GiB && d.shrink_to == 0 && nothing_else(d), "A: every offer above the file: reused, the tier is the file's size, nothing cut, nothing recorded, nothing grown");
    const Decision e = Four(512 * GiB, 512 * GiB, 700 * GiB, 512 * GiB, 900 * GiB).decide();
    check(e.reuse && e.bytes == 512 * GiB && e.shrink_to == 0 && nothing_else(e), "A: an offer exactly the file's size is enough: reused, no cut");
  }

  // ---- K: a rank's offer
  {
    using model::startrule::offer;
    const uint64_t margin = 32 * GiB, cap = 512 * GiB;
    check(offer(900 * GiB, 0, cap, margin) == cap && offer(100 * GiB, 0, cap, margin) == 68 * GiB && offer(20 * GiB, 0, cap, margin) == 0, "K: no file yet: the free space less the margin, at most --disk-gib");
    check(offer(cap + 31 * GiB, cap, cap, margin) == cap && offer(cap, cap, cap, margin) == cap, "K: red: other files leave under 32 GiB, or nothing: the file's own space is offered whole");
    const uint64_t o = offer(cap + GiB, cap, cap, margin), roomy = offer(900 * GiB, cap, cap, margin);
    const Decision d = Four(cap, roomy, o, roomy, roomy).decide();
    check(d.reuse && d.shrink_to == 0 && nothing_else(d), "K: red: so a full disk on one Spark cuts nothing on any");
    Four fresh(cap, cap, cap, cap, cap);  // a full disk everywhere, and files that are not fit
    for (Check& c : fresh.c) c.fit = 0, c.fresh = offer(cap + 10 * GiB, 0, cap, margin);
    check(!fresh.decide().reuse && fresh.decide().bytes == cap - 22 * GiB, "K: red: new files leave the margin free again");
    check(offer(900 * GiB, cap, 256 * GiB, margin) == 256 * GiB && offer(cap, cap, 256 * GiB, margin) == 256 * GiB, "K: a lowered --disk-gib still makes it smaller");
    check(offer(300 * GiB, 200 * GiB, cap, margin) == 268 * GiB, "K: and with room it can grow");
  }

  // ---- B: the files fit, the smallest offer is a little below them
  {
    const uint64_t node1 = (uint64_t)(511.93 * (double)GiB);  // one rank's offer, 0.07 GiB under the file's 512.00 GiB
    const Decision d = Four(512 * GiB, node1, 530 * GiB, 530 * GiB, 530 * GiB).decide();
    check(d.reuse, "B: the file is 0.07 GiB over node1's offer and every file fit: the files are reused, not made anew");
    check(d.bytes == 512 * GiB, "B: the files open at their own size (" + gib(d.bytes) + ")");
    check(d.shrink_to == node1, "B: the tier is cut to the smallest offer, " + gib(d.shrink_to) + " (node1's)");
    const Decision w = Four(512 * GiB, 530 * GiB, 530 * GiB, 200 * GiB, 530 * GiB).decide();
    check(w.reuse && w.bytes == 512 * GiB && w.shrink_to == 200 * GiB, "B: a much smaller offer of another rank (200 GiB): reused and cut to 200 GiB");
    const Decision one = Four(512 * GiB, 512 * GiB - 1, 600 * GiB, 600 * GiB, 600 * GiB).decide();
    check(one.reuse && one.shrink_to == 512 * GiB - 1, "B: one byte under the file's size is a cut too (the store rounds it to whole blocks)");
  }

  // ---- C: every other refusal stands
  {
    const uint64_t small = 400 * GiB;
    Four n(512 * GiB, small, 530 * GiB, 530 * GiB, 530 * GiB);
    n.c[2].fit = 0;  // rank 2's file is not fit to reuse (no file, a bad header, another layout or version, or --cache-wipe)
    Decision d = n.decide();
    check(!d.reuse && !d.keep && d.bytes == small && d.shrink_to == 0, "C: one rank's file is not fit: new files of the smallest offer, no cut, nothing kept");
    Four i(512 * GiB, small, 530 * GiB, 530 * GiB, 530 * GiB);
    i.c[1].ident ^= 1;  // another file set or version numbers
    d = i.decide();
    check(!d.reuse && !d.keep && d.bytes == small && d.shrink_to == 0, "C: one header has another identity: new files, no cut");
    Four first(512 * GiB, small, 530 * GiB, 530 * GiB, 530 * GiB);
    first.c[0].fit = 0;  // the rank whose numbers the others are compared with
    d = first.decide();
    check(!d.reuse && !d.keep && d.shrink_to == 0, "C: rank 0's file is not fit: new files, no cut");
    Four wiped(512 * GiB, 530 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : wiped.c) c.fit = 0;  // --cache-wipe: no file is fit anywhere
    d = wiped.decide();
    check(!d.reuse && !d.keep && d.bytes == 530 * GiB && d.shrink_to == 0, "C: nothing fit (--cache-wipe): new files of the offer, no cut");
    Four none(512 * GiB, small, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : none.c) c.fit = 0, c.bytes = 0, c.ident = 0;  // no file on any rank
    d = none.decide();
    check(!d.reuse && !d.keep && d.bytes == small && d.shrink_to == 0, "C: no file at all: a new file of the smallest offer, no cut");
  }

  // ---- D: under 1 GiB is no tier this start, and fit files are not deleted for it
  {
    const Decision d = Four(512 * GiB, GiB / 2, 530 * GiB, 530 * GiB, 530 * GiB).decide();
    check(!d.reuse && d.keep && d.bytes == GiB / 2 && d.shrink_to == 0 && d.grow_to == 0, "D: the smallest offer is 0.5 GiB: no tier this start, every file fit and left as it is (keep), nothing cut");
    const Decision e = Four(512 * GiB, GiB - 1, 530 * GiB, 530 * GiB, 530 * GiB).decide();
    check(!e.reuse && e.keep && e.shrink_to == 0, "D: one byte under 1 GiB is still no tier, and still kept");
    const Decision f = Four(512 * GiB, GiB, 530 * GiB, 530 * GiB, 530 * GiB).decide();
    check(f.reuse && !f.keep && f.bytes == 512 * GiB && f.shrink_to == GiB, "D: exactly 1 GiB is a tier: the files are reused and cut to it");
    const Decision g = Four(512 * GiB, 0, 530 * GiB, 530 * GiB, 530 * GiB).decide();
    check(!g.reuse && g.keep && g.bytes == 0, "D: no free space at all on a rank: no tier this start, the files kept");
    Four unfit(512 * GiB, GiB / 2, 530 * GiB, 530 * GiB, 530 * GiB);
    unfit.c[3].fit = 0;
    const Decision h = unfit.decide();
    check(!h.reuse && !h.keep, "D: files that are not all fit are not kept: they are of no use to the next start either");
    Four other(512 * GiB, GiB / 2, 530 * GiB, 530 * GiB, 530 * GiB);
    other.c[2].ident ^= 4;
    check(!other.decide().keep, "D: files of different identities are not kept");
  }

  // ---- E: files of different sizes
  {
    const uint64_t shorter = (uint64_t)(511.9 * (double)GiB);
    Four u(512 * GiB, 600 * GiB, 600 * GiB, 600 * GiB, 600 * GiB);
    u.c[2].bytes = shorter;  // a cut that reached rank 2 first (or last): its file is shorter than the others'
    Decision d = u.decide();
    check(d.reuse && !d.keep && d.bytes == shorter && d.shrink_to == shorter, "E: one file 0.1 GiB shorter: the files are reused, every file above the shortest is cut to it (" + gib(d.shrink_to) + ")");
    Four v(512 * GiB, 450 * GiB, 600 * GiB, 600 * GiB, 600 * GiB);
    v.c[1].bytes = 400 * GiB;
    d = v.decide();
    check(d.reuse && d.bytes == 400 * GiB && d.shrink_to == 400 * GiB, "E: files 512 / 400 / 512 / 512 and an offer of 450: cut to the shortest file, 400 (the offer does not cut further)");
    Four w(512 * GiB, 300 * GiB, 600 * GiB, 600 * GiB, 600 * GiB);
    w.c[3].bytes = 400 * GiB;
    d = w.decide();
    check(d.reuse && d.bytes == 400 * GiB && d.shrink_to == 300 * GiB, "E: the same with an offer of 300: cut to 300");
    Four same(512 * GiB, 600 * GiB, 600 * GiB, 600 * GiB, 600 * GiB);
    check(same.decide().shrink_to == 0, "E: the control: files of one size and offers above them cut nothing");
  }

  // ---- F: the same decision from the four answers in any order
  {
    Four base(512 * GiB, 530 * GiB, 511 * GiB, 600 * GiB, 520 * GiB);
    base.c[1].bytes = 505 * GiB, base.c[2].bytes = 512 * GiB, base.c[0].bytes = 509 * GiB, base.c[3].bytes = 512 * GiB;
    base.c[1].want = 512 * GiB, base.c[1].by_room = 1;
    std::array<int, 4> p = {0, 1, 2, 3};
    const Decision ref = model::startrule::decide(base.c);
    bool same = true;
    int perms = 0;
    do {
      Check c[4];
      for (int r = 0; r < 4; ++r) c[r] = base.c[p[r]];
      const Decision d = model::startrule::decide(c);
      same = same && d.reuse == ref.reuse && d.keep == ref.keep && d.bytes == ref.bytes && d.shrink_to == ref.shrink_to && d.grow_to == ref.grow_to && d.want == ref.want &&
             d.clear_want == ref.clear_want && d.grow_full == ref.grow_full;
      ++perms;
    } while (std::next_permutation(p.begin(), p.end()));
    check(perms == 24 && same && ref.reuse, "F: the decision is the same for all 24 orders of the four answers (no rank's answer is special)");
  }

  // ---- G: the floor
  {
    const Four small(64 << 20, 40 << 20, 90 << 20, 90 << 20, 90 << 20);  // a store test's small files: 64 MiB, one offer of 40 MiB
    const Decision d = model::startrule::decide(small.c);
    check(!d.reuse && d.keep && d.shrink_to == 0, "G: with the default floor (1 GiB) a 40 MiB offer is no tier (the files are kept)");
    const Decision e = model::startrule::decide(small.c, 1 << 20);
    check(e.reuse && e.bytes == 64ull << 20 && e.shrink_to == 40ull << 20, "G: with a floor of 1 MiB the cut to 40 MiB goes through");
    check(model::startrule::kMinTier == GiB, "G: the default floor is 1 GiB, the least main.cpp makes a tier of");
  }

  // ---- H: a cut forced by room is recorded and undone
  {
    const uint64_t node1 = (uint64_t)(511.93 * (double)GiB);
    Four room(512 * GiB, node1, 530 * GiB, 530 * GiB, 530 * GiB);
    room.c[0].by_room = 1;
    Decision d = room.decide();
    check(d.shrink_to == node1 && d.want == 512 * GiB && !d.clear_want && d.grow_to == 0, "H: a cut by room records the size the files had (" + gib(d.want) + ") and grows nothing");
    Four disk(512 * GiB, 300 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);  // by_room 0: --disk-gib is the offer
    d = disk.decide();
    check(d.shrink_to == 300 * GiB && d.want == 0 && d.clear_want && d.grow_to == 0, "H: a cut because --disk-gib was lowered records nothing and clears any record: the size is the operator's");
    Four older(400 * GiB, 300 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    older.c[0].by_room = 1;
    for (Check& c : older.c) c.want = 512 * GiB;  // cut before to 400, from 512
    d = older.decide();
    check(d.shrink_to == 300 * GiB && d.want == 512 * GiB, "H: a second cut by room keeps the largest size recorded, 512 (not the 400 it was cut to)");
    Four back(400 * GiB, 530 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : back.c) c.want = 512 * GiB;
    d = back.decide();
    check(d.reuse && d.shrink_to == 0 && d.grow_to == 512 * GiB && d.grow_full && d.want == 0 && !d.clear_want, "H: the room is back: the files grow to the recorded 512 GiB, and the record is done with");
    Four part(400 * GiB, 450 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : part.c) c.want = 512 * GiB;
    d = part.decide();
    check(d.grow_to == 450 * GiB && !d.grow_full, "H: room for part of it: grown to the offer, 450 GiB (never past it: --disk-gib and the free space are in it), the record stays");
    Four missing(400 * GiB, 530 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : missing.c) c.want = 512 * GiB;
    missing.c[2].want = 0;  // one rank has no record: its own size is all it can say
    d = missing.decide();
    check(d.grow_to == 0, "H: a record missing on one rank grows nothing (the four grow alike or not at all)");
    Four none(400 * GiB, 530 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    check(none.decide().grow_to == 0 && nothing_else(none.decide()), "H: no record: a file smaller than the offer stays as it is (the dashboard's size, or a size chosen)");
    Four unequal(512 * GiB, 600 * GiB, 600 * GiB, 600 * GiB, 600 * GiB);
    unequal.c[0].bytes = 400 * GiB, unequal.c[1].bytes = 400 * GiB, unequal.c[3].bytes = 400 * GiB;
    unequal.c[0].want = unequal.c[1].want = unequal.c[3].want = 512 * GiB;  // a cut that reached three ranks
    d = unequal.decide();
    check(d.reuse && d.shrink_to == 400 * GiB && d.want == 512 * GiB && d.grow_to == 0, "H: a cut that reached three ranks: the fourth is cut to match, the record is kept on all four, nothing grows in the same start");
    // never a cut and a growth together
    bool never_both = true;
    for (uint64_t o : {300 * GiB, 400 * GiB, 450 * GiB, 512 * GiB, 600 * GiB}) {
      Four t(400 * GiB, o, 600 * GiB, 600 * GiB, 600 * GiB);
      for (Check& c : t.c) c.want = 512 * GiB;
      const Decision x = t.decide();
      never_both = never_both && !(x.shrink_to && x.grow_to) && (x.grow_to == 0 || x.grow_to > 400 * GiB);
    }
    check(never_both, "H: a start never cuts and grows");
  }

  // ---- H2: --disk-gib lowered to the files' own size: no cut and no growth, but a size was chosen, so the record of the size to grow back to goes
  {
    constexpr uint64_t blk = 786432;  // a block of the tier (model/store_geom.h kQuarterDiskBytes): a file is whole blocks, a little under its GiB
    const uint64_t files = (100 * GiB) / blk * blk;
    Four held(files, 100 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);  // --disk-gib 100: the offer, a hair above the files
    for (Check& c : held.c) c.want = 200 * GiB;                    // cut before, by room, from 200
    Decision d = held.decide();
    check(d.reuse && d.shrink_to == 0 && d.grow_to == 0 && d.clear_want && d.want == 0, "H2: --disk-gib lowered to the files' size (offer under one block above it): nothing is cut or grown and the record goes");
    Four exact(files, files, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : exact.c) c.want = 200 * GiB;
    d = exact.decide();
    check(d.grow_to == 0 && d.clear_want, "H2: the offer exactly the files' size: the record goes");
    Four room(files, 100 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    room.c[0].by_room = 1;  // the offer is the free space: still short of room, the record stays
    for (Check& c : room.c) c.want = 200 * GiB;
    d = room.decide();
    check(d.grow_to == 0 && !d.clear_want && d.want == 0, "H2: the same offer made by the free space: nothing grows and the record stays");
    Four more(files, 120 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);  // --disk-gib 120: room to grow to it, the record stays until the files are there
    for (Check& c : more.c) c.want = 200 * GiB;
    d = more.decide();
    check(d.grow_to == 120 * GiB && !d.grow_full && !d.clear_want, "H2: --disk-gib 120 with files of 100: they grow to 120 and the record stays");
    Four there((120 * GiB) / blk * blk, 120 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);  // the next start: the files are at the setting
    for (Check& c : there.c) c.want = 200 * GiB;
    d = there.decide();
    check(d.grow_to == 0 && d.clear_want, "H2: the next start, the files at the setting below the record: the record goes");
    // the record is the files' size to within a block, whoever made the offer: it is reached, and goes
    Four reached(files, 100 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    for (Check& c : reached.c) c.want = files + blk / 2;
    reached.c[0].by_room = 1;
    d = reached.decide();
    check(d.grow_to == 0 && d.clear_want, "H2: a record within a block above the files is reached, even by room: it goes");
    // the slack is a block's worth: kGrowMin must exceed a tier's block, or the rule above is a no-op
    static_assert(model::sgeom::kQuarterDiskBytes < model::startrule::kGrowMin, "a growth under kGrowMin is none only because a tier is whole blocks smaller than it");
    check(model::sgeom::kQuarterDiskBytes < model::startrule::kGrowMin, "H2: a tier's block is under the growth the rule ignores (kGrowMin)");
    Four norec(files, 100 * GiB, 530 * GiB, 530 * GiB, 530 * GiB);
    d = norec.decide();
    check(d.grow_to == 0 && d.want == 0 && !d.clear_want && !d.keep, "H2: no record: nothing to clear");
  }

  // ---- I: the record beside the file
  {
    const std::string dir = tmpdirs::make("/tmp/start_rule_test.XXXXXX");
    const std::string base = dir + "/rank2.cold";
    check(model::diskwant::read(base) == 0, "I: no record reads as 0");
    check(model::diskwant::write(base, 549755813888ull) && model::diskwant::read(base) == 549755813888ull, "I: written and read back (512 GiB)");
    struct stat st;
    check(stat((base + ".want").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "I: the record is base.want, private (0600)");
    check(stat((base + ".want.new").c_str(), &st) != 0, "I: nothing is left beside it (it was written whole and renamed)");
    check(model::diskwant::write(base, 12345) && model::diskwant::read(base) == 12345, "I: a second write replaces it");
    check(model::diskwant::base_of_spill("/home/x/dsgb10/spill/rank1.cold.spill") == "/home/x/dsgb10/spill/rank1.cold" && model::diskwant::base_of_spill("/a/b") == "/a/b",
          "I: the base is the spill path without .spill");
    model::diskwant::clear(base);
    check(model::diskwant::read(base) == 0 && stat((base + ".want").c_str(), &st) != 0, "I: cleared: gone, reads as 0");
    model::diskwant::clear(base);
    check(model::diskwant::read(base) == 0, "I: clearing what is not there is no error");
    const char* bad[] = {"", "\n", "abc\n", "12x\n", "-5\n", "1 2\n", "99999999999999999999999\n", " 7\n"};
    bool all_zero = true;
    for (const char* b : bad) {
      const int fd = open((base + ".want").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd >= 0) (void)!write(fd, b, strlen(b)), close(fd);
      all_zero = all_zero && model::diskwant::read(base) == 0;
    }
    check(all_zero, "I: a damaged record (empty, text, sign, overflow, extra words) reads as none");
    unlink((base + ".want").c_str());
    check(model::diskwant::read(dir + "/no/such/dir/rank0.x") == 0 && !model::diskwant::write(dir + "/no/such/dir/rank0.x", 5), "I: a missing folder: reads 0, a write says it failed");
  }

  // ---- J: a reused tier is opened whatever its size
  {
    constexpr uint64_t kBlockBytes = 12 * 65536;  // sgeom::kQuarterDiskBytes: a tier is whole blocks of 768 KiB
    // the cut to 1 GiB, as the store makes it: whole blocks, so a little under 1 GiB (1365 blocks = 1,073,479,680 bytes)
    const uint64_t cut = GiB / kBlockBytes * kBlockBytes;
    check(cut < GiB && GiB - cut < kBlockBytes, "J: premise: a tier cut to 1 GiB is " + std::to_string(cut) + " bytes, under 1 GiB by less than a block");
    Decision d = Four(512 * GiB, GiB, 600 * GiB, 600 * GiB, 600 * GiB).decide();
    check(d.reuse && d.shrink_to == GiB && model::startrule::tier_opens(d), "J: the start that cuts to 1 GiB opens its tier");
    uint64_t size = cut;
    bool survives = true;
    for (int start = 1; start <= 3; ++start) {  // the next starts, the same offer: the files are the cut size, which is under the floor and above nothing else
      d = Four(size, GiB, GiB, GiB, GiB).decide();
      survives = survives && d.reuse && !d.keep && d.shrink_to == 0 && d.bytes == size && model::startrule::tier_opens(d);
    }
    check(survives, "J: three starts after the cut, every one reuses the " + std::to_string(size) + "-byte files, opens them and cuts nothing: nothing is deleted");
    d = Four(size, 600 * GiB, 600 * GiB, 600 * GiB, 600 * GiB).decide();
    check(d.reuse && model::startrule::tier_opens(d), "J: with room again the same files are opened as they are");
    Four small(512 * GiB, GiB / 2, GiB / 2, GiB / 2, GiB / 2);
    for (Check& c : small.c) c.fit = 0, c.bytes = 0, c.ident = 0;
    d = small.decide();
    check(!d.reuse && !d.keep && !model::startrule::tier_opens(d), "J: new files under 1 GiB are no tier (nothing to open: main.cpp makes none)");
    for (Check& c : small.c) c.offer = 600 * GiB;
    d = small.decide();
    check(!d.reuse && model::startrule::tier_opens(d), "J: new files of a tier of 600 GiB are opened");
    d = Four(512 * GiB, GiB / 2, 600 * GiB, 600 * GiB, 600 * GiB).decide();
    check(d.keep && !model::startrule::tier_opens(d), "J: files kept for a short disk are not opened (no tier this start)");
  }

  std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "all passed", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
