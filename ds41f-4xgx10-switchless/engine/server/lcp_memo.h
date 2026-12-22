// A request's common prefix with its session's history (the server's lcp_img), kept across the passes of a wait (host only; tested by tests/lcp_memo_test.cpp).
// restore_ask asks for it on every pass of a request that waits for room (mem_ok, room_for, the wait's lines): a pass over a 1M-token prompt is about a millisecond. The memory is
// the request's own (so a new prompt starts empty) and is good while the same session (its store handle) holds the same history and images (their version, which every
// change of either moves: hist_vec.h) and the prompt has the same length (a resume continues with what it has sent: longer).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "common/die.h"

namespace lcpmemo {

struct Memo {
  bool ok = false;
  uint64_t sid = 0, h = 0, hv = 0;
  size_t n = 0;
  int p = 0;
  uint64_t computed = 0, kept = 0;  // how often it was computed and how often the kept value was used (the request's detail line)
};

// The check, a test switch (DSGB10_LCP_CHECK=1, off in service): every kept value is also computed directly, and the engine stops if the two differ.
inline bool check_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_LCP_CHECK");
    return e && std::atoi(e) == 1;
  }();
  return on;
}

// the value for (sid, h, hv, n): kept when asked for again, computed by `compute` when it is not; no memory (null): always computed
template <class F>
inline int get(Memo* m, uint64_t sid, uint64_t h, uint64_t hv, size_t n, F compute, bool check = check_on()) {
  if (!m) return compute();
  if (m->ok && m->sid == sid && m->h == h && m->hv == hv && m->n == n) {
    ++m->kept;
    if (check)
      if (const int now = compute(); now != m->p)
        die("lcpmemo: DSGB10_LCP_CHECK: the kept common prefix %d is not the computed %d (session %016llx, store handle %llu, version %llu, a prompt of %zu positions): "
            "the history, the images or the prompt changed and the key did not",
            m->p, now, (unsigned long long)sid, (unsigned long long)h, (unsigned long long)hv, n);
    return m->p;
  }
  m->p = compute();
  m->ok = true, m->sid = sid, m->h = h, m->hv = hv, m->n = n;
  ++m->computed;
  return m->p;
}

// The prefix a count may use. While the session's ids are out of memory its history is empty and no prefix can be computed (lcp_img would say 0, an under-count of what
// the read-back needs): the count takes the longest a prefix of an n-position prompt can be, n - 1, which can only be too big; the memory is neither read nor written.
template <class F>
inline int get_or_bound(Memo* m, bool ids_out, uint64_t sid, uint64_t h, uint64_t hv, size_t n, F compute, bool check = check_on()) {
  if (ids_out) return (int)n - 1;
  return get(m, sid, h, hv, n, compute, check);
}

}  // namespace lcpmemo
