// fork_places_test: restart places for waiting prompts (server/fork_places.h).
// Host only; exit 0 when all pass. Red with -DPICO_OLD_RULES.
#include <climits>
#include <cstdio>
#include <deque>
#include <initializer_list>
#include <memory>
#include <vector>

#define PICO_FORK_COUNT  // counts compared pairs
#include "server/fork_places.h"

namespace {

int fails = 0, checks = 0;
void check(bool ok, const char* what) {
  ++checks;
  if (!ok) ++fails, std::printf("FAIL %s\n", what);
}

struct Span {
  uint32_t start = 0, rows = 0;
};
struct Request {
  struct {
    uint64_t base_session_id = 0, req_id = 0;
  } h;
  std::vector<int32_t> prompt;
  std::vector<Span> spans;
  uint32_t n_prefix = 0;
  bool built = true;
  mutable uint64_t alike_of = 0;
  mutable int alike = 0;
};
struct Long {
  struct {
    Request rq;
  } f;
  bool begun = false, resume = false;
};

// 60,000 ids alike, then `own` of its own
Request fork(int own, int tag, uint64_t base = 7) {
  Request r;
  r.h.base_session_id = base;
  for (int i = 0; i < 60000; ++i) r.prompt.push_back(i % 1000);
  for (int i = 0; i < own; ++i) r.prompt.push_back(2000 + tag);
  return r;
}

struct Line {
  std::vector<std::unique_ptr<Long>> queued;
  std::deque<Request> waiting, ready, not_taken_in;
};
// places the piece (pos, pos + rows] keeps
std::vector<int> places(const Line& l, const Request& reader, int pos, int end, int first = 0, int cap = 32, std::vector<int> have = {}) {
  std::vector<int32_t> snaps(64, 0);
  int32_t n = 0;
  for (const int s : have) snaps[n++] = s;
  const forkplace::Piece p{pos, end, first, snaps.data(), n, cap};
  const std::initializer_list<const std::deque<Request>*> lists{&l.waiting, &l.ready};
  forkplace::keep_waiting(p, 7, reader, l.queued, lists, [&](auto&& f) {
    for (const Request& r : l.not_taken_in) f(r);
  });
  return std::vector<int>(snaps.begin(), snaps.begin() + n);
}

}  // namespace

int main() {
  const Request reader = fork(900, 0, 0);
  {
    Line l;
    l.queued.push_back(std::make_unique<Long>());
    l.queued.back()->f.rq = fork(900, 1);
    check(places(l, reader, 32768, 60900) == std::vector<int>{60000}, "a fork queued as a long read");
    l.queued.back()->begun = true;
    check(places(l, reader, 32768, 60900).empty(), "a begun read reads for itself");
  }
  {
    Line l;
    l.waiting.push_back(fork(900, 1));
    check(places(l, reader, 32768, 60900) == std::vector<int>{60000}, "a fork that waits outside the queue of long reads");
    l.waiting.clear(), l.ready.push_back(fork(300, 2));
    check(places(l, reader, 32768, 60900) == std::vector<int>{60000}, "a fork let go and not begun");
    l.ready.clear(), l.not_taken_in.push_back(fork(5000, 3));
    check(places(l, reader, 32768, 60900) == std::vector<int>{60000}, "a fork not taken in yet");
    l.waiting.push_back(fork(900, 1)), l.ready.push_back(fork(300, 2));
    check(places(l, reader, 32768, 60900) == std::vector<int>{60000}, "three forks of one place: one bookmark");
  }
  {
    Line l;
    Request r = fork(900, 1);  // came with its own ids behind a prefix of 50,000
    r.prompt.erase(r.prompt.begin(), r.prompt.begin() + 50000), r.n_prefix = 50000, r.built = false;
    l.not_taken_in.push_back(r);
    check(places(l, reader, 32768, 60900) == std::vector<int>{60000}, "a fork that names a prefix and sends the rest");
  }
  {
    Line l;
    l.waiting.push_back(fork(900, 1, 8));
    check(places(l, reader, 32768, 60900).empty(), "another conversation's fork");
    l.waiting.back().h.base_session_id = 7;
    check(places(l, reader, 0, 32768).empty() && places(l, reader, 60000, 60900).empty(), "a place outside the piece is not its to keep");
    check(places(l, reader, 32768, 60900, 60001).empty(), "a run-up keeps nothing before its first new row");
    check(places(l, reader, 32768, 60900, 0, 2, {33792, 34816}) == std::vector<int>({33792, 34816}), "no more than the command carries");
    check(places(l, reader, 32768, 60900, 0, 32, {60000}) == std::vector<int>{60000}, "a place listed already is not listed twice");
    check(places(l, reader, 0, INT_MAX) == std::vector<int>{60000}, "at the turn's end: every waiting place, wherever it lies");
    l.waiting.back().spans = {{1000, 10}}, l.waiting.back().alike_of = 0;  // another prompt
    check(places(l, reader, 32768, 60900).empty(), "an image ends what two prompts share");
  }
  {
    Request read = reader;
    read.h.req_id = 100;
    Line l;
    l.waiting.push_back(fork(900, 1)), l.not_taken_in.push_back(fork(300, 2));
    forkplace::compared = 0;
    places(l, read, 0, 32768), places(l, read, 32768, 60900), places(l, read, 0, INT_MAX);
    check(forkplace::compared == 2, "a waiting prompt is compared once for a read");
    l.waiting.front().prompt.resize(20000), l.waiting.front().prompt.resize(60900, 1);
    check(places(l, read, 32768, 60900) == std::vector<int>{60000}, "what was found stands for that read");
    read.h.req_id = 101;
    forkplace::compared = 0;
    check(places(l, read, 0, INT_MAX) == std::vector<int>({20000, 60000}) && forkplace::compared == 2, "another read is compared again");
  }
  std::printf("fork_places_test: %d checks, %d failed\n", checks, fails);
  return fails != 0;
}
