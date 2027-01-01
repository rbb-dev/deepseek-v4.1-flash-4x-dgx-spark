// server/restart_plan.h: the restart a request takes from a conversation it continues (Server::choose's decisions), and how far that restart reads it back.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "server/kept_end.h"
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

  // ---- a run-up: from the stored keys alone ----
  {
    const auto up = [](const Plan& best, bool live, int saved, int p, int n, int q, const std::string& what) {
      const Plan pl = restartplan::run_up(best, live, saved, p, n);
      const bool ran = pl.how == restartplan::kRunUp;
      check(q < 0 ? !ran && pl.q == best.q && pl.first() == best.q : ran && pl.q == q && pl.from == q - 2560 && pl.first() == q - 2560 && pl.upto == q,
            what + " (q " + std::to_string(pl.q) + " from " + std::to_string(pl.from) + ")");
    };
    const auto at = [](int q) { Plan b; b.q = q, b.how = q ? kSnap : kCold; return b; };
    up(at(0), false, 100000, 50001, 60000, 50000, "a change at an odd place: the pair before it is whole");
    up(at(0), false, 40000, 50000, 60000, 40000, "no further than the saved caches");
    up(at(0), true, 0, 50000, 60000, 50000, "on a line the saved caches set no end");
    up(at(0), false, 100000, 50000, 50100, 49972, "the last 128 positions are new rows: they replay the decoder");
    up(at(0), false, 100000, 50000, 50099, 49970, "the same with an odd end");
    up(at(47440), false, 100000, 50000, 60000, -1, "a bookmark as near: from the bookmark");
    up(at(47438), false, 100000, 50000, 60000, 50000, "one pair further back: the run-up");
    up(at(0), false, 100000, 2560, 60000, -1, "the run-up would begin at 0: cold");
    up(at(0), false, 100000, 2562, 60000, 2562, "the first place it serves");
    Plan e = at(50000);
    e.end = true;
    up(e, false, 100000, 99999, 100000, -1, "a kept end stays");
    const Sess s = whole(100000);
    const Info i{100000, 100000, {32768}};
    check(restartplan::read_upto(s, i, 50000, 60000, true, false, false, true) == 50000 && restartplan::read_upto(s, i, 50000, 60000, true, false, false) == 32768,
          "read back as far as the run-up's first new row");
  }

  // ---- the same prompt sent again (kept_end.h) ----
  {
    const auto end = [](const Sess& s, const Info& i, bool live, int p, int n, bool oth = false) { return restartplan::choose(s, i, live, p, n, true, oth, true); };
    const Info i{5000, 5000, {3072, 4096, 4300}};
    for (const int n : {4096, 4300}) {
      expect(end(whole(5000), i, true, n - 1, n), n, kSnap, n, n, "from the snapshot at its end, on a line");
      expect(end(whole(5000), i, false, n - 1, n, true), n, kSnap, n, n, "from the store, by another conversation too");
    }
    check(end(whole(5000), i, true, 4299, 4300).end && !choose(whole(5000), i, true, 4299, 4300).end, "the plan says so, and never without a kept end");
    expect(end(whole(5000), Info{5000, 5000, {4301}}, true, 4300, 4301), 4301, kSnap, 4301, 4301, "an odd length: the kept carry serves it");
    check(!end(whole(5000), i, true, 4298, 4300).end, "another last token but one: read as before");
    check(!end(whole(5000), Info{5000, 5000, {4096}}, true, 4299, 4300).end, "no snapshot there: read as before");
    check(!end(whole(5000), Info{4200, 5000, {4300}}, false, 4299, 4300).end, "the store holds less than the prompt: read as before");
    Sess e = whole(5000);
    e.enc_snaps = {4300};
    check(!end(e, i, true, 4299, 4300).end, "a snapshot of the encoder half only: read as before");
    const std::vector<int> at{1024, 4300};
    check(keptend::keeps(4300, 0, at) && keptend::keeps(4300, 7, at) && keptend::keeps(128, 0, {128}), "a prompt's end is kept: its row and its snapshot are there");
    check(!keptend::keeps(4300, 0, at, false), "red: nor one whose row a later pass has written over");
    check(!keptend::keeps(4300, -1, at) && !keptend::keeps(4299, 0, at) && !keptend::keeps(127, 0, {127}), "no row, no snapshot, a short prompt: nothing kept");
    {  // the read-back before the plan reaches what either plan reads
      const Info b{4400, 4400, {4096, 4300}};
      Sess x = whole(4400);
      const int with = end(x, b, false, 4299, 4300).upto, without = choose(x, b, false, 4299, 4300).upto, read = restartplan::read_upto(x, b, 4299, 4300, true, false, true);
      check(with == 4300 && without == 4400 && read == 4400, "the end bookmark above the kept end: read back to the bookmark");
      uint64_t seed = 7;
      const auto rnd = [&seed](int m) { return (seed = seed * 6364136223846793005ull + 1442695040888963407ull, (int)((seed >> 33) % (uint64_t)m)); };
      int bad = 0, more = 0;
      for (int it = 0; it < 200000; ++it) {
        const int len = 200 + rnd(3000), n = 129 + rnd(len - 128);
        Sess y = whole(len);
        y.end_lo = rnd(2) ? 0 : rnd(len + 1), y.end_clo = rnd(2) ? 0 : rnd(len + 1), y.end_dec_lo = rnd(2) ? 0 : rnd(len + 1);
        Info j{rnd(4) ? len : rnd(len + 1), rnd(3) ? len : -1, {}};
        for (int k = 1 + rnd(700); k < n; k += 1 + rnd(700)) j.snaps.push_back(k);
        if (rnd(4)) j.snaps.push_back(n);
        const bool ced = rnd(2) != 0, o = rnd(2) != 0, e = rnd(4) != 0;
        const int up = restartplan::read_upto(y, j, n - 1, n, ced, o, e), a = restartplan::choose(y, j, false, n - 1, n, ced, o).upto, c = restartplan::choose(y, j, false, n - 1, n, ced, o, true).upto;
        bad += up < a || (e && up < c), more += e && a > c;
      }
      check(bad == 0 && more > 1000, "200000 random conversations: the plan made after the read-back is never above it");
    }
    keptend::Table t;
    const keptend::Mark a = t.take(4300, 0.f), b = t.take(4300, 0.f);
    check(t.row(a, 4300) >= 0 && t.row(b, 4300) >= 0 && t.row(a, 4300) != t.row(b, 4300), "two prompts of one length: two rows");
    check(t.row(a, 4299) < 0 && t.row(keptend::Mark{}, -1) < 0, "another length, or none kept: no row");
    for (int k = 0; k < keptend::kPrompts - 2; ++k) t.take(200 + k, 0.f);
    check(t.row(a, 4300) >= 0, "the oldest of a full table stands");
    t.take(77, 0.f);
    check(t.row(a, 4300) < 0 && t.row(b, 4300) >= 0, "one more: the oldest is gone, the next one stands");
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
  {  // a pass of rows [32768, 65536) let go of: it wrote over the window before 32768
    Sess s = whole(32768);
    s.w = 65536;
    s.enc_snaps = {16384, 32768};
    expect(choose(s, Info{32768, -1, {16384, 32768}}, true, 40000, 40001), 32768, kSnap, 32768, 32768, "the same prompt again: from the bookmark at the pass's begin");
    expect(choose(s, Info{32768, -1, {16384}}, true, 40000, 40001), 16384, kSnap, 16384, 16384, "from an older one when it has none there");
    expect(choose(s, Info{}, true, 40000, 40001), 0, kCold, -1, 0, "without one: cold, never from the line");
    check(!restartplan::ring_has(32768, 0, 65536) && restartplan::ring_has(32768, 0, 32768), "and no end bookmark is made of such rings");
    check(restartplan::ring_has(32768, 0, 32768 + 128) && !restartplan::ring_has(32768, 0, 32768 + 129), "128 rows past its end leave the window whole");
    check(restartplan::ring_has(0, 0, 256) && !restartplan::ring_has(100, 0, 300), "a prompt's first pass");
  }
  std::printf("%s\n", fails ? "FAILED" : "restart_plan_test: all checks passed");
  return fails ? 1 : 0;
}
