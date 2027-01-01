// Restart places for the prompts waiting behind a read. Host only.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "server/interleave.h"

namespace forkplace {

#ifdef PICO_FORK_COUNT  // test only: pairs compared
inline long compared = 0;
#endif

// Ids alike from the start, up to the first image.
template <class Rq>
inline int shared_ids(const Rq& a, const Rq& b) {
  size_t n = std::min(a.prompt.size(), b.prompt.size());
  for (const auto* spans : {&a.spans, &b.spans})
    for (const auto& s : *spans) n = std::min(n, (size_t)s.start);
  return (int)(std::mismatch(a.prompt.begin(), a.prompt.begin() + (std::ptrdiff_t)n, b.prompt.begin()).first - a.prompt.begin());
}

// One piece: rows (pos, end], from `first` on, `cap` places.
struct Piece {
  int pos, end, first;
  int32_t* snaps;
  int32_t& n;
  int cap;
};
inline void keep(const Piece& p, int at) {
  if (at > p.pos && at <= p.end && at >= p.first && p.n < p.cap && std::find(p.snaps, p.snaps + p.n, at) == p.snaps + p.n) p.snaps[p.n++] = at;
}
// Ids a waiting prompt shares with the one being read, kept on it by
// the read's request id. One with a named prefix shares that too.
template <class Rq>
inline int alike(const Rq& reader, const Rq& waiter) {
  const uint64_t read = reader.h.req_id + 1;  // 0: never compared
  if (waiter.alike_of == read) return waiter.alike;
#ifdef PICO_FORK_COUNT
  ++compared;
#endif
  waiter.alike_of = read;
  if (!waiter.n_prefix || waiter.built) return waiter.alike = shared_ids(waiter, reader);
  const size_t k = waiter.n_prefix;
  if (reader.prompt.size() < k) return waiter.alike = 0;
  const size_t m = std::min(waiter.prompt.size(), reader.prompt.size() - k);
  const auto own = std::mismatch(waiter.prompt.begin(), waiter.prompt.begin() + (std::ptrdiff_t)m, reader.prompt.begin() + (std::ptrdiff_t)k).first;
  return waiter.alike = (int)(k + (size_t)(own - waiter.prompt.begin()));
}
// The place for one waiting prompt of conversation `base`.
template <class Rq>
inline void keep_for(const Piece& p, uint64_t base, const Rq& reader, const Rq& waiter) {
  if (waiter.h.base_session_id != base) return;
  const size_t n = waiter.prompt.size() + (waiter.n_prefix && !waiter.built ? waiter.n_prefix : 0);
  keep(p, il::shared_point(alike(reader, waiter), (int)n));
}
// queued long reads, waiting lists, submits not yet taken in
template <class Queued, class Lists, class Submits, class Rq>
inline void keep_waiting(const Piece& p, uint64_t base, const Rq& reader, const Queued& queued, const Lists& lists, Submits&& each_submit) {
  for (const auto& y : queued)
    if (!y->begun && !y->resume) keep_for(p, base, reader, y->f.rq);
#ifndef PICO_OLD_RULES  // test only: the long reads' queue alone
  for (const auto* l : lists)
    for (const Rq& r : *l) keep_for(p, base, reader, r);
  each_submit([&](const Rq& r) { keep_for(p, base, reader, r); });
#else
  (void)lists, (void)each_submit;
#endif
}

}  // namespace forkplace
