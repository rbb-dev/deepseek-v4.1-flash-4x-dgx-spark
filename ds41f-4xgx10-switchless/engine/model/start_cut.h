// The start's cut of the disk tier, once the scan has taken the kept conversations back (host only). server/main.cpp calls it; tests/store_crash_test.cpp runs it on four fake
// ranks (K rows) with an all-gather of its own, so what main.cpp runs is what the tests run.
//
// Every rank plans the cut and the four compare the conversations that would stay (vote 1). If they differ, nothing is recorded and no kept conversation is handed to the server;
// the tiers are still cut alike. Otherwise the size to grow back to is recorded (or removed), the tier is cut, the four vote that the cut left what was planned (vote 2; any
// rank that differs makes all four hand the server nothing kept), and a tier cut for room earlier grows back. Nothing here stops the engine.
//
// `Ops` (one rank's calls): sessions() (the conversations in the store), cut_plan(bytes), resize(bytes), drain() (the cut's drops are told to nobody), capacity(), forget()
// (hand the server nothing kept), log(fmt, ...) and gather(mine, bytes, all, vote) (the four ranks' all-gather; `vote` is kVotePlan or kVoteCut).
#pragma once
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "model/disk_want.h"
#include "model/start_rule.h"

namespace model::startcut {

constexpr int kVotePlan = 0, kVoteCut = 1;

struct Result {
  std::vector<int> plan;             // the conversations this rank's plan drops
  bool forgot = false;               // no kept conversation is handed to the server
  size_t freed = 0;                  // the conversations this rank's store held and freed with it (0: none, or not forgotten)
  uint64_t cut_to = 0, grew_to = 0;  // the size the tier was cut or grown to (0: it was not)
};

inline uint64_t digest_of(const std::vector<int>& v) {
  uint64_t h = 1469598103934665603ull;
  for (const int x : v) h = (h ^ (uint64_t)(uint32_t)x) * 1099511628211ull;
  return h;
}

// `kbytes`: this rank's file size; `offers`: the four ranks' offers (for the log)
template <class Ops>
Result apply(Ops& o, const startrule::Decision& d, const std::string& base, int rank, uint64_t kbytes, const uint64_t offers[4]) {
  const double gib = 1073741824.0;
  Result r;
  const size_t was = o.capacity();
  const std::vector<int> kept = o.sessions();
  r.plan = d.shrink_to ? o.cut_plan((size_t)d.shrink_to) : std::vector<int>();
  std::vector<int> survive;
  std::set_difference(kept.begin(), kept.end(), r.plan.begin(), r.plan.end(), std::back_inserter(survive));
  const uint64_t vote[2] = {(uint64_t)survive.size(), digest_of(survive)};
  uint64_t votes[4][2];
  o.gather(vote, sizeof vote, votes, kVotePlan);
  bool same = true;
  for (int i = 1; i < 4; ++i) same = same && votes[i][0] == votes[0][0] && votes[i][1] == votes[0][1];
  if (!same) {
    o.log("rank %d: kept sessions: ERROR: the four ranks would keep different conversations at the cut of the cache files (conversations kept on ranks 0-3: %llu %llu %llu %llu; their digests "
          "%016llx %016llx %016llx %016llx): the store is not the same on every rank. Nothing is recorded and no kept conversation is handed to the server this start; "
          "the tier is cut only to the shortest file or the smallest offer, and the engine serves without them. Keep the four logs and report it\n",
          rank, (unsigned long long)votes[0][0], (unsigned long long)votes[1][0], (unsigned long long)votes[2][0], (unsigned long long)votes[3][0], (unsigned long long)votes[0][1],
          (unsigned long long)votes[1][1], (unsigned long long)votes[2][1], (unsigned long long)votes[3][1]);
  } else if (d.want) {  // before the cut: the size the files had (a cut that dies half way still leaves it)
    if (!model::diskwant::write(base, d.want)) o.log("rank %d: kept sessions: the size to grow back to could not be recorded beside the file\n", rank);
  } else if (d.clear_want) {  // a size was chosen (--disk-gib lowered)
    model::diskwant::clear(base);
  }
  if (d.shrink_to) {  // the one cut, to the smallest file or offer: one size on every rank, never above the offer
    o.resize((size_t)d.shrink_to);
    r.cut_to = d.shrink_to;
    if (same) o.drain();  // the server has not listed the kept conversations yet
  }
  if (!same) {
    r.freed = o.sessions().size();
    o.forget();
    o.log("rank %d: kept sessions: %zu conversations of this rank's own store were freed with them (the server frees only what rank 0 lists)\n", rank, r.freed);
    r.forgot = true;
    return r;
  }
  if (d.shrink_to) {
    const uint64_t good = o.sessions() == survive;
    uint64_t goods[4];
    o.gather(&good, sizeof good, goods, kVoteCut);
    const bool all_good = goods[0] && goods[1] && goods[2] && goods[3];
    o.log("rank %d: kept sessions: the cache file (%.2f GiB) is reused and the tier is cut from %.2f to %.2f GiB, %s (free space minus 32 GiB or --disk-gib, "
          "ranks 0-3: %.2f %.2f %.2f %.2f GiB): %zu of %zu kept conversations had a piece past the cut and are dropped, %zu stay%s\n",
          rank, kbytes / gib, was / gib, o.capacity() / gib,
          d.want ? "the offer is the free space, the size is recorded beside the file to grow back to" : "the smallest file or the smallest offer", offers[0] / gib, offers[1] / gib,
          offers[2] / gib, offers[3] / gib, kept.size() - survive.size(), kept.size(), survive.size(), o.capacity() == was ? " (the tier did not change: the cut is under one block)" : "");
    if (!all_good) {
      o.log("rank %d: kept sessions: ERROR: after the cut the ranks found other conversations than they planned (ranks 0-3 agree with their plan: %llu %llu %llu %llu): no kept conversation "
            "is handed to the server this start; the cut that was made stays. Keep the four logs and report it\n",
            rank, (unsigned long long)goods[0], (unsigned long long)goods[1], (unsigned long long)goods[2], (unsigned long long)goods[3]);
      r.freed = o.sessions().size();
      o.forget();
      o.log("rank %d: kept sessions: %zu conversations of this rank's own store were freed with them (the server frees only what rank 0 lists)\n", rank, r.freed);
      r.forgot = true;
    }
  }
  if (d.grow_to && !d.shrink_to) {  // the free space is back: the files grow to the size a cut for room took them from, as far as every rank can
    o.resize((size_t)d.grow_to);
    r.grew_to = d.grow_to;
    o.log("rank %d: kept sessions: the tier grows back from %.2f to %.2f GiB (%s)\n", rank, was / gib, o.capacity() / gib,
          d.grow_full ? "the size it had before a cut for want of room" : "toward the size it had before a cut for want of room, as far as the smallest offer goes now");
    if (d.grow_full && o.capacity() + (1ull << 20) >= d.grow_to) model::diskwant::clear(base);  // reached: the record is done with
  }
  return r;
}

}  // namespace model::startcut
