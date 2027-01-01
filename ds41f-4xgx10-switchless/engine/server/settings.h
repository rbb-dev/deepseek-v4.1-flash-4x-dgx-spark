// The dashboard's settings as CONFIG frames carry them (host only): two frames joined, a value checked against its range, and the lines
// the log says about them.
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

#include "common/frontend_protocol.h"

namespace settings {

// A field that leaves the value in force: not sent, or -1. kConfigStart asks for the value this engine started with.
inline bool keeps(int64_t v) { return v < 0 && v != fe::kConfigStart; }

// Two frames the main loop has not taken yet, as one: what the later one (`f`) keeps is as the one before (`w`) set it.
inline void join(int64_t* f, const int64_t* w, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (keeps(f[i])) f[i] = w[i];
}

// The value field `name` asks for, in `*to`; false when the one in force stays. A value outside lo..hi stays out and is named in `*refused`.
inline bool take(const char* name, int64_t asked, int64_t lo, int64_t hi, int64_t start, int64_t* to, std::string* refused) {
  if (keeps(asked)) return false;
  if (asked == fe::kConfigStart) return *to = start, true;
  if (asked < lo || asked > hi) {
    *refused += (refused->empty() ? "" : "; ") + std::string(name) + " " + std::to_string(asked) + " is outside " + std::to_string(lo) + " to " + std::to_string(hi);
    return false;
  }
  return *to = asked, true;
}

struct Value {
  const char* name;
  int64_t now, start;
};
// The settings whose value is not the one this engine started with, each with the start's in brackets; "" when all are.
inline std::string other_than_start(std::initializer_list<Value> all) {
  std::string s;
  for (const Value& v : all)
    if (v.now != v.start) s += (s.empty() ? "" : ", ") + std::string(v.name) + " " + std::to_string(v.now) + " (" + std::to_string(v.start) + ")";
  return s;
}

// The disk tier's size (GiB) a CONFIG asks for, as the rules of lend_pace.h take it: the start's for kConfigStart when a size was chosen or waits (-1, kept, when none is: a
// tier cut for want of room is not resized by it). `*back`: the choice is to be taken back, not recorded.
inline int64_t ssd_asked(int64_t asked, int64_t start_gib, bool chosen, bool* back) {
  if (asked == fe::kConfigStart) return chosen ? (*back = true, start_gib) : -1;
  if (asked >= 1 && asked <= 131071) *back = false;
  return asked;
}

}  // namespace settings
