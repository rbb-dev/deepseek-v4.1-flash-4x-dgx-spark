// A change of image staging or of the work areas, and a gather
// of the limits, inside a decoding run (docs/store.md).
// Rank 0 flips kBit of its control word; every rank runs the
// command after the step that read it, before it launches.
// PICO_LEND_STOPS, PICO_LIMITS_STOP (tests): none rides.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

#include "ctl_word.h"
#include "model/lend.h"
#include "model/tenant.h"

namespace lendride {

constexpr uint32_t kBit = ctlw::kLend;
constexpr int kLive = 64;            // model::kMaxSlots (cmd.cpp static_asserts it)
constexpr int kRanks = 4;

// Whether the step just read brought a flip and no pause.
struct Seen {
  uint32_t last = 0;
  bool due(uint32_t ctl, uint32_t pause) {
    const uint32_t b = ctl & kBit;
    const bool flipped = b != last;
    last = b;
    return flipped && !(ctl & pause);
  }
};

// The change's next command, as rank 0 sees it.
struct Next {
  bool takes = false;     // the run takes changes
  bool joining = false;
  int tenant = -1;
  bool begin = false, grow = false;
  bool covered = false;   // a grow that needs no command for its room
  bool encoding = false;
};
inline bool rides(const Next& n) {
#ifdef PICO_LEND_STOPS
  (void)n;
  return false;
#else
  if (!n.takes || n.joining || !model::lend::image_tenant(n.tenant)) return false;
  if (!n.begin) return true;
  return n.grow ? n.covered : n.tenant != model::lend::kTenantWork || !n.encoding;
#endif
}

// Whether an answer needs no command to follow it.
inline bool settled(int status) { return status == model::tenant::kPending || status == model::tenant::kDone; }

// Rank 0's side.
struct Answer {
  int tenant = -1, status = 0;
  bool grow = false;
};
struct Rider {
  bool drafts = false;  // the run has drafts
  bool takes = false;   // ... and carries no slices
  bool asked = false;  // no step has brought the flip back yet
  bool rode = false;   // in this turn of the loop
  bool grow = false;
  int rides = 0, gathers = 0;  // in this run
  double at = 0, longest_ms = 0, gather_ms = 0;
  Answer left;         // for the loop
  void run(bool with_drafts, bool slices) { drafts = with_drafts, takes = with_drafts && !slices, asked = rode = false, rides = gathers = 0, longest_ms = gather_ms = 0; }
  // Whether a gather of the limits rides.
  bool limits() const {
#ifdef PICO_LIMITS_STOP
    return false;
#else
    return drafts;
#endif
  }
  // The bit was read; `named`: every request in flight is named
  bool begin(bool rides, bool named, double now) {
    asked = false, at = now;
    if (rides && !named) takes = false;
    return rides && named;
  }
  // False: the answer is for the loop.
  bool end(int tenant, int status, double now) {
    rode = true, ++rides, longest_ms = std::max(longest_ms, 1e3 * (now - at));
    if (settled(status)) return true;
    left = {tenant, status, grow};
    return false;
  }
  void gathered(double now) { rode = true, ++gathers, gather_ms = std::max(gather_ms, 1e3 * (now - at)); }
  bool waits() const { return left.tenant >= 0; }
  // True: something rode in the run.
  bool over() {
    drafts = takes = asked = rode = false;
    return rides > 0 || gathers > 0;
  }
};

// What each rank sends.
struct Wire {
  int32_t rank = 0, op = 0, tenant = -1, phase = 0, mib = 0;  // rank 0's command (op 0: none); a text: its slot, words and position
  uint32_t at = 0;     // a text's place in the reply
  uint64_t check = 0;  // and its check value
  uint64_t numbers = 0, free = 0, lent = 0, owed = 0, change = 0;  // the same on every rank
  int32_t live[kLive] = {};  // rank 0's sessions in flight
};
// "" or what differs between the ranks.
inline std::string differs(const Wire* all, int n) {
  char b[320];
  for (int r = 0; r < n; ++r)
    if (all[r].rank != r) {
      std::snprintf(b, sizeof b, "the word at place %d says it is rank %d", r, all[r].rank);
      return b;
    }
  const auto same = [&](const char* name, uint64_t Wire::*f) {
    for (int r = 1; r < n; ++r)
      if (all[r].*f != all[0].*f) {
        std::string s = std::string("ranks differ in ") + name + ":";
        for (int q = 0; q < n; ++q) s += " " + std::to_string(all[q].*f);
        return s;
      }
    return std::string();
  };
  const std::pair<const char*, uint64_t Wire::*> fields[] = {
      {"the pool's numbers", &Wire::numbers}, {"free numbers", &Wire::free}, {"groups lent", &Wire::lent}, {"groups owed", &Wire::owed}, {"the change in flight", &Wire::change}};
  for (const auto& [name, f] : fields)
    if (std::string e = same(name, f); !e.empty()) return e;
  return "";
}

}  // namespace lendride
