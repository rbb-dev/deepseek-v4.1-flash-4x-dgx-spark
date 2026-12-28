// server/restart_plan.h: the restart a request takes from a conversation it continues (Server::choose's decisions), and how far that restart reads it back.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "server/restart_plan.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

using restartplan::kCold;
using restartplan::kEnd;
using restartplan::kLive;
using restartplan::kSnap;
using restartplan::Plan;

// The fields choose() reads, named as serve.cpp's Session and Model::StateInfo name them
struct Sess {
  std::vector<int32_t> hist;
  int lo = 0, clo = 0, w = 0, dec_lo = 0;
  int end_lo = 0, end_clo = 0, end_w = 0, end_dec_lo = 0;
  std::vector<int> enc_snaps;
};
struct Info {
  int saved = 0, end_pos = -1;
  std::vector<int> snaps;
};

// a conversation of `len` positions whose live state is exact up to its end, and the same as its end bookmark
Sess whole(int len) {
  Sess s;
  s.hist.assign((size_t)len, 1);
  s.w = s.end_w = len;
  return s;
}

void expect(const Plan& pl, int q, int how, int snap, int upto, const std::string& what) {
  check(pl.q == q && pl.how == how && pl.snap == snap && pl.upto == upto,
        what + " (q " + std::to_string(pl.q) + " how " + std::to_string(pl.how) + " snap " + std::to_string(pl.snap) + " upto " + std::to_string(pl.upto) + ")");
}
}  // namespace

int main() {
  const auto choose = [](const Sess& s, const Info& i, bool live, int p, int n, bool ced = true) { return restartplan::choose(s, i, live, p, n, ced); };
  const auto other = [](const Sess& s, const Info& i, bool live, int p, int n, bool ced = true) { return restartplan::choose(s, i, live, p, n, ced, true); };
  // ---- the plan's defaults ----
  check(Plan{}.q == 0 && Plan{}.how == kCold && Plan{}.upto == INT32_MAX, "a plan not filled in reads everything (fail safe)");
  check(Plan::cold().q == 0 && Plan::cold().how == kCold && Plan::cold().upto == 0, "a cold plan made on purpose reads nothing");
  static_assert((int)kCold == admission::kHowCold && (int)kLive == admission::kHowLive && (int)kEnd == admission::kHowEnd && (int)kSnap == admission::kHowSnap);

  // ---- nothing to restart from ----
  expect(choose(Sess{}, Info{}, false, 500, 1000), 0, kCold, -1, 0, "nothing held: cold, nothing read");

  // ---- the live state ----
  expect(choose(whole(1000), Info{}, true, 1000, 1300), 1000, kLive, -1, 1000, "a continuation from the line's state");
  expect(choose(whole(1000), Info{}, true, 100, 1300), 0, kCold, -1, 0, "a prompt that parts before what the ring holds: cold");
  expect(choose(whole(1000), Info{}, true, 999, 1300), 999, kLive, -1, 999, "an odd position the carries reach");
  expect(choose(whole(1000), Info{}, true, 901, 1300), 900, kLive, -1, 900, "an odd position before the carries: one less");
  expect(choose(whole(1000), Info{}, false, 1000, 1300), 0, kCold, -1, 0, "not on a line: its live ranges count for nothing");
  {  // the first tokens every prompt has in common (a preamble of 28 here), held by another conversation: the reply may not depend on it. Read alone, a prompt of
     // 128 positions or more replays the decoder over its last 128; so it does here
    expect(choose(whole(60), Info{}, true, 28, 140), 12, kLive, -1, 12, "a preamble shared, a short rest: back to where the decoder is replayed, as alone");
    expect(choose(whole(60), Info{}, true, 28, 155), 26, kLive, -1, 26, "a preamble shared: one position too few (an even position)");
    expect(choose(whole(60), Info{}, true, 28, 156), 28, kLive, -1, 28, "a preamble shared, 128 positions left: replayed in any case");
    expect(choose(whole(60), Info{}, true, 28, 127), 28, kLive, -1, 28, "a prompt of fewer than 128 positions: never replayed, alone neither");
    expect(choose(whole(60), Info{}, true, 28, 128), 0, kCold, -1, 0, "a prompt of 128: read alone");
    expect(choose(whole(60), Info{}, true, 60, 140), 60, kLive, -1, 60, "the conversation itself goes on: from its end");
    expect(choose(whole(200), Info{}, true, 139, 140), 138, kLive, -1, 138, "the same prompt sent again: from its end (an even position)");
    expect(choose(whole(60), Info{}, true, 28, 140, false), 28, kLive, -1, 28, "CED off: every restart is exact");
    // a longer beginning shared with another conversation (one system prompt), a short rest
    const Info i{5000, 5000, {3072, 4096}};
    expect(other(whole(5000), i, false, 4200, 4250), 4096, kSnap, 4096, 4096, "another's 4,200 tokens and 50 more: 154 left at the bookmark, replayed");
    expect(other(whole(5000), i, false, 4110, 4150), 3072, kSnap, 3072, 3072, "54 left at the bookmark: the one before it");
    expect(choose(whole(5000), i, false, 4110, 4150), 4096, kSnap, 4096, 4096, "the same within one conversation: on from the bookmark");
    expect(other(whole(4150), Info{4150, 4150, {3072}}, true, 4110, 4170), 4042, kLive, -1, 4042, "another's live state: back to 128 before the end");
    expect(other(whole(4100), Info{4100, 4100, {}}, true, 4100, 4150), 4100, kLive, -1, 4100, "all of its history: the same conversation in a second request");
    expect(other(whole(5000), Info{5000, 5000, {}}, true, 4899, 4900), 4898, kLive, -1, 4898, "the same prompt sent by another: from its end");
    expect(other(whole(5000), i, false, 4110, 4150, false), 4096, kSnap, 4096, 4096, "CED off: every restart is exact");
  }

  // ---- CED: a restart that leaves fewer than 128 positions needs the decoder's rings ----
  {
    Sess s = whole(1000);
    s.dec_lo = 900;
    expect(choose(s, Info{}, true, 1000, 1050), 922, kLive, -1, 922, "a short tail without the decoder's rings: back to 128 before the prompt's end");
    expect(choose(s, Info{}, true, 1000, 1050, false), 1000, kLive, -1, 1000, "CED off: the history's end");
    expect(choose(s, Info{}, true, 1000, 1200), 1000, kLive, -1, 1000, "a long tail replays the decoder: the history's end");
  }

  // ---- the first position each range reaches, and the one before it ----
  {
    Sess s = whole(1000);
    s.dec_lo = 873;
    expect(choose(s, Info{}, true, 1000, 1050), 1000, kLive, -1, 1000, "the decoder's rings hold the last 127 positions: the history's end");
    expect(choose(whole(1000), Info{}, true, 985, 1300), 985, kLive, -1, 985, "the first odd position the carries reach");
    expect(choose(whole(1000), Info{}, true, 969, 1300), 968, kLive, -1, 968, "an odd position below the carries: one less");
    expect(choose(whole(1000), Info{}, true, 872, 1300), 872, kLive, -1, 872, "the first position the ring restarts from");
    expect(choose(whole(1000), Info{}, true, 870, 1300), 0, kCold, -1, 0, "below the ring: cold");
    expect(choose(whole(1001), Info{}, true, 872, 1300), 0, kCold, -1, 0, "one below the ring: cold");
    Sess e = whole(5000);
    e.lo = 4999;
    expect(choose(e, Info{5000, 5000, {}}, false, 5000, 5300), 5000, kEnd, -1, 5000, "the end bookmark is judged by its own ranges, not the line's");
  }

  // ---- the end bookmark ----
  {
    const Sess s = whole(5000);
    const Info i{5000, 5000, {}};
    expect(choose(s, i, false, 5000, 5300), 5000, kEnd, -1, 5000, "a stored conversation from its end bookmark");
    expect(choose(s, i, false, 4999, 5300), 4999, kEnd, -1, 5000, "the restart point below the bookmark: read back to the bookmark, which is restored whole");
    expect(choose(s, i, true, 5000, 5300), 5000, kLive, -1, 5000, "live and bookmark at one position: the line's state is kept");
  }

  // ---- window snapshots ----
  {
    const Sess s = whole(5000);
    expect(choose(s, Info{4000, 5000, {2048, 3072}}, false, 5000, 5300), 3072, kSnap, 3072, 3072, "a stored conversation goes no further than its saved caches");
    expect(choose(s, Info{9000, -1, {1024, 2048, 3072}}, false, 3000, 5300), 2048, kSnap, 2048, 2048, "the latest snapshot at or before the common prefix");
    expect(choose(s, Info{9000, -1, {8193}}, false, 9000, 9300), 8192, kSnap, 8193, 8193, "an odd snapshot restarts one before it and is read at its own position");
    expect(choose(s, Info{5000, 5000, {5000}}, false, 5000, 5300), 5000, kEnd, -1, 5000, "bookmark and snapshot at one position: the bookmark");
  }
  {
    Sess s = whole(1000);
    s.enc_snaps = {960};
    expect(choose(s, Info{1000, -1, {960}}, false, 1000, 1050), 0, kCold, -1, 0, "an encoder-only snapshot does not serve a tail under 128");
    expect(choose(s, Info{1000, -1, {960}}, false, 1000, 1200), 960, kSnap, 960, 960, "it serves a longer one");
    expect(choose(s, Info{1000, -1, {960}}, false, 1000, 1050, false), 960, kSnap, 960, 960, "and, with CED off, a short one");
    s.enc_snaps.clear();
    expect(choose(s, Info{1000, -1, {960}}, false, 1000, 1050), 960, kSnap, 960, 960, "a snapshot of every layer serves a short tail");
  }

  // ---- over random conversations: never past the common prefix, the read reaches what is restored ----
  {
    uint64_t seed = 99;
    const auto rnd = [&seed](int m) { return (seed = seed * 6364136223846793005ull + 1442695040888963407ull, (int)((seed >> 33) % (uint64_t)m)); };
    int bad = 0, kinds[4] = {};
    for (int it = 0; it < 200000; ++it) {
      const int len = rnd(3000), n = 1 + rnd(3200), p = rnd(std::min(len, n - 1) + 1);
      Sess s = whole(len);
      s.lo = rnd(2) ? 0 : rnd(len + 1), s.clo = rnd(2) ? 0 : rnd(len + 1), s.dec_lo = rnd(2) ? 0 : rnd(len + 1);
      s.end_lo = rnd(2) ? 0 : rnd(len + 1), s.end_dec_lo = rnd(2) ? 0 : rnd(len + 1);
      Info i{rnd(len + 1), rnd(3) ? len : -1, {}};
      for (int at = 1 + rnd(700); at < len; at += 1 + rnd(700)) i.snaps.push_back(at);
      const bool live = rnd(2) != 0;
      const Plan pl = choose(s, i, live, p, n, rnd(2) != 0);
      ++kinds[pl.how];
      const bool ok = pl.q >= 0 && pl.q <= p && pl.upto >= pl.q && pl.upto == admission::restart_upto(pl.how, pl.q, pl.snap, i.end_pos) && (pl.how != kCold || (pl.q == 0 && pl.upto == 0)) &&
                      (pl.how != kLive || live) && (pl.how != kEnd || i.end_pos >= 0) && (pl.how == kSnap) == (std::find(i.snaps.begin(), i.snaps.end(), pl.snap) != i.snaps.end());
      bad += !ok;
    }
    check(bad == 0, "200000 random conversations: the restart is never past the common prefix and the read reaches what is restored");
    check(kinds[kCold] && kinds[kLive] && kinds[kEnd] && kinds[kSnap], "(all four kinds of restart among them)");
  }

  // ---- a join that stopped short: a bookmark that may still be a quarter slot is not read ----
  {
    int asked = 0;
    const auto slots = [&asked](int k) { return [&asked, k] { return ++asked, k; }; };
    for (const int how : {(int)kEnd, (int)kSnap}) {
      const Plan pl{700, how, how == kSnap ? 700 : -1, 700};
      expect(restartplan::whole_only(pl, true, slots(2)), 0, kCold, -1, 0, "join stopped, quarter slots left, a stored bookmark: cold, nothing read");
      expect(restartplan::whole_only(pl, true, slots(0)), 700, how, pl.snap, 700, "no quarter slot left: kept");
    }
    asked = 0;
    expect(restartplan::whole_only(Plan{700, kLive, -1, 700}, true, slots(2)), 700, kLive, -1, 700, "the line's own state is kept");
    expect(restartplan::whole_only(Plan::cold(), true, slots(2)), 0, kCold, -1, 0, "a cold plan stays cold");
    expect(restartplan::whole_only(Plan{700, kEnd, -1, 700}, false, slots(2)), 700, kEnd, -1, 700, "the join finished: kept");
    check(asked == 0, "and in those three the store is not asked for the slots");
  }
  std::printf("%s\n", fails ? "FAILED" : "restart_plan_test: all checks passed");
  return fails ? 1 : 0;
}
