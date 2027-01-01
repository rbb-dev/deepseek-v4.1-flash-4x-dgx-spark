// Text written ahead by the front end: guesses by position
#pragma once
#include <cstdint>

#include "model/copy_run.h"

namespace model::ahead {

constexpr int kMost = 4096;  // words (frontend_protocol.h kMaxAhead)

// A line's text
struct Text {
  int32_t* tok = nullptr;
  int32_t pos = 0, n = 0;  // tok[i] is the guess for position pos + i; n 0: no text
  int32_t seen = 0;        // the words below this position agree with the reply
  // kept when a text is replaced
  int32_t idx = 0;         // 0: behind the draft model's block; 1 .. 3: copy::long_drafts without it
  int32_t used = 0;        // its words in the step chosen last
  int32_t pad = 0;
};

// what a step did to the text (SampleOut::ahead)
enum : int32_t { kUsed = 0xffff, kVoid = 1 << 16, kDone = 1 << 17 };

CPY_HD inline int end_of(const Text& t) { return t.pos + t.n; }
CPY_HD inline int32_t over(Text& t, int32_t why) { return t.n = t.idx = 0, why; }

// The reply's word at position q after a step at pos0 with count final rows
CPY_HD inline int32_t word_at(const copy::Unit& u, int pos0, int count, const int32_t* rows, int32_t bonus, int q) {
  return q < pos0 ? copy::tok_at(u, q) : q < pos0 + count ? rows[q - pos0] : bonus;
}

// compares the words written; a whole step of the text grows the next
CPY_HD inline int32_t walk(Text& t, const copy::Unit& u, bool given, int pos0, int step_rows, int count, const int32_t* rows, int32_t bonus) {
  if (t.n <= 0) return 0;
  const int P = pos0 + count, used = t.used;
  t.used = 0;
  if (given && pos0 < t.seen) t.seen = pos0;
  int q = t.seen > t.pos ? t.seen : t.pos;
  if (u.cap <= 0 || pos0 > u.len || (q < pos0 && q < copy::lo(u))) return over(t, kVoid);
  for (; q <= P && q < end_of(t); ++q)
    if (word_at(u, pos0, count, rows, bonus, q) != t.tok[q - t.pos]) return over(t, kVoid);
  t.seen = P + 1;
  if (t.seen >= end_of(t)) return over(t, kDone);
  if (used > 0 && !given) t.idx = count < step_rows ? 0 : t.idx < 3 ? t.idx + 1 : 3;
  return 0;
}

// words left behind P, within room
CPY_HD inline int left(const Text& t, int P, int room) {
  if (t.n <= 0 || P + 1 < t.pos) return 0;
  const int n = end_of(t) - (P + 1);
  return n < room ? n : room;
}

// drafts of a text-only step, 0 if the draft model goes first
CPY_HD inline int plan(const Text& t, int P, int room, int top, int xb, int32_t* out) {
  const int idx = t.idx < top ? t.idx : top;
  if (idx <= 0) return 0;
  int n = left(t, P, room);
  if (n > copy::long_drafts(idx)) n = copy::long_drafts(idx);
  n = copy::copy_fit(n, xb);
  if (n < copy::kMaxDrafts) return 0;
  for (int j = 0; out && j < n; ++j) out[j] = t.tok[P + 1 + j - t.pos];
  return n;
}

// words behind the draft block, where both agree
CPY_HD inline int behind(const Text& t, int P, const int32_t* chain, int k, int room, int xb, int32_t* out) {
  int n = left(t, P, room);
  if (n <= k) return 0;
  for (int j = 0; j < k; ++j)
    if (t.tok[P + 1 + j - t.pos] != chain[j]) return 0;
  if (n > 15) n = 15;
  n = copy::copy_fit(n, xb & copy::kForms);
  for (int j = k; j < n; ++j) out[j - k] = t.tok[P + 1 + j - t.pos];
  return n > k ? n - k : 0;
}

// whether the next step takes only the text
CPY_HD inline bool follows(Text t, const copy::Unit& u, bool given, int pos0, int step_rows, int count, const int32_t* rows, int32_t bonus, int room, int top, int xb) {
  if (t.n <= 0) return false;
  walk(t, u, given, pos0, step_rows, count, rows, bonus);
  return plan(t, pos0 + count, room, top, xb, nullptr) > 0;
}

}  // namespace model::ahead
