// Whether a start reuses the disk tier's files, and how big the tier is (host only; tested by tests/start_rule_test.cpp, four_rank_test.cpp and store_crash_test.cpp).
// Each rank brings what it found: the offer of space (its free space less the margin, at most --disk-gib), whether its file is fit to reuse (its header is whole and written
// with this build's sizes and version numbers; none with --cache-wipe), the file's size, the identity of its header (the file set and the three version numbers), the size
// the file had before an earlier start cut it for want of room (model/disk_want.h) and whether its offer is its free space.
//
// The four reuse their files when every one is fit and the identities are the same, whatever the sizes: a cut that reached only some ranks (the engine died in between)
// leaves files of different sizes, and starting new files then would lose every kept conversation. Every file is then cut to `shrink_to`, the smaller of the smallest
// file and the smallest offer, once the start has taken the conversations back (StoreCore::disk_resize drops the conversations with a piece past the cut and cuts the
// file): a few GiB short of the kept size is not a reason to lose every kept conversation. When that cut was forced by free space, the size the files had is recorded
// (`want`); the next start with room grows them back to it (`grow_to`), never past the smallest offer (which has --disk-gib in it), and never when the size was chosen
// (a cut because --disk-gib was lowered clears the record, as the dashboard's resize does; so does a start whose --disk-gib holds the files at their size with no room to
// grow, and the next one after a growth up to a --disk-gib below the record). An offer under the least a tier is made of is no tier this start; fit files
// are then left as they are (`keep`), for the next start. Otherwise (a file that is not fit, identities that differ, --cache-wipe) all four make new files of the
// smallest offer. Nothing about the program, the weights or the options is in it.
#pragma once
#include <algorithm>
#include <cstdint>

namespace model::startrule {

constexpr uint64_t kMinTier = 1ull << 30;  // an offer under this is no tier (server/main.cpp makes none of it)
constexpr uint64_t kGrowMin = 1ull << 20;  // a growth under this is none: a tier is whole blocks (under 1 MiB each), so an offer this close above the files holds them

struct Check {
  uint64_t offer = 0;    // the bytes this rank can give the tier
  uint64_t fit = 0;      // its file can be reused (0 for no file, a bad header, another layout or version, or --cache-wipe)
  uint64_t bytes = 0;    // the file's size
  uint64_t ident = 0;    // the header's file set and version numbers
  uint64_t want = 0;     // the size the file had before a start cut it for want of room (0: none recorded)
  uint64_t by_room = 0;  // 1: the offer is the free space (below --disk-gib); 0: --disk-gib is the offer
};
struct Decision {
  bool reuse = false;       // the files are reused (each rank opens its own file at its own size)
  bool keep = false;        // not reused, no tier this start, and every file is fit and alike: they are left as they are (never deleted for a short disk)
  uint64_t bytes = 0;       // reused: the smallest file's size; otherwise the smallest offer
  uint64_t shrink_to = 0;   // not 0: every file above this size is cut to it once the start has taken the kept conversations back
  uint64_t grow_to = 0;     // not 0: the files (all of one size) grow to this size, as far as the free space allows
  bool grow_full = false;   // with grow_to: it is the recorded size itself (not an offer below it): the record is done with once it is reached
  uint64_t want = 0;        // not 0: every rank records this as the size its file is to grow back to (before the cut)
  bool clear_want = false;  // every rank removes its record: a size was chosen
};

// `min_tier`: the least offer a tier is made of (kMinTier, which the engine uses; the store's tests have small files and pass less)
inline Decision decide(const Check all[4], uint64_t min_tier = kMinTier) {
  Decision d;
  uint64_t min_offer = all[0].offer, smallest = all[0].bytes, largest = all[0].bytes, want_any = 0, want_top = 0, want_low = UINT64_MAX;
  bool fit = true, alike = true;
  for (int r = 0; r < 4; ++r) {
    min_offer = std::min(min_offer, all[r].offer);
    smallest = std::min(smallest, all[r].bytes), largest = std::max(largest, all[r].bytes);
    fit = fit && all[r].fit != 0;
    alike = alike && all[r].ident == all[0].ident;
    const uint64_t eff = std::max(all[r].want, all[r].bytes);  // a rank with no record can say only what its file is
    want_any = std::max(want_any, all[r].want), want_top = std::max(want_top, eff), want_low = std::min(want_low, eff);
  }
  d.bytes = min_offer;
  if (!fit || !alike) return d;  // new files of the smallest offer
  if (min_offer < min_tier) {    // no tier this start; these files are fit and alike: left alone for the next
    d.keep = true;
    return d;
  }
  d.reuse = true;
  d.bytes = smallest;
  const uint64_t target = std::min(smallest, min_offer);
  if (largest > target) d.shrink_to = target;
  if (min_offer < smallest) {  // the offer cuts every file
    bool by_room = false;
    for (int r = 0; r < 4; ++r) by_room = by_room || (all[r].offer == min_offer && all[r].by_room != 0);
    if (by_room) d.want = want_top;  // lost room, not a choice: the size the files had is the one to come back to
    else d.clear_want = true;        // --disk-gib was lowered: that size is the operator's
  } else if (largest > smallest) {   // files of different sizes (an earlier cut that reached some ranks): the record, if any, stays on all four
    d.want = want_any;
  } else if (want_low > smallest) {  // alike and not cut: grow back to the recorded size as far as the offer goes
    d.grow_to = std::min(want_low, min_offer);
    d.grow_full = want_low <= min_offer;
    if (d.grow_to <= smallest + kGrowMin) {  // no room to grow
      d.grow_to = 0, d.grow_full = false;
      bool by_room = false;
      for (int r = 0; r < 4; ++r) by_room = by_room || (all[r].offer == min_offer && all[r].by_room != 0);
      if (!by_room || want_low <= smallest + kGrowMin) d.clear_want = true;  // --disk-gib holds the files at their size (the operator's: the record of a larger one goes), or the record is reached
    }
  }
  return d;
}

// Whether the start opens a disk tier at all. Reused files are opened whatever their size: min_tier is the least a NEW tier is made of, and a tier that was cut to it is
// a whole number of blocks, a little under it (1 GiB is 1365 blocks and 262,144 bytes), which is a fit cache and not a reason to delete it. Files kept for a short disk (`keep`)
// are not opened.
inline bool tier_opens(const Decision& d, uint64_t min_tier = kMinTier) { return !d.keep && (d.reuse || d.bytes >= min_tier); }

}  // namespace model::startrule
