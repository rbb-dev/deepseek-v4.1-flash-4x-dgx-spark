// server/lcp_memo.h: a request's common prefix with its session's history, kept across the passes of a wait (host only). restore_ask asks for it on every pass of a
// request that waits for room (mem_ok, room_for): a pass over a 1M-token prompt is the cost this keeps to once, until the prompt or the session changes.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/die.h"
#include "server/lcp_memo.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

// DSGB10_LCP_CHECK=1 in the environment, in a process of its own (the switch is read once): a kept value that the direct computation no longer gives ends the process, as it
// ends the engine
void check_the_env_switch() {
  int fd[2];
  if (pipe(fd)) return check(false, "no pipe");
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    close(fd[0]), dup2(fd[1], 2);
    setenv("DSGB10_LCP_CHECK", "1", 1);
    lcpmemo::Memo m;
    lcpmemo::get(&m, 7, 3, 100, 10, [] { return 4; });
    lcpmemo::get_or_bound(&m, false, 7, 3, 100, 10, [] { return 5; });  // the same key, another value, asked as serve.cpp asks
    _exit(0);
  }
  close(fd[1]);
  std::string err;
  char buf[512];
  for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) err.append(buf, (size_t)n);
  close(fd[0]);
  int st = 0;
  waitpid(pid, &st, 0);
  check(WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT && err.find("DSGB10_LCP_CHECK") != std::string::npos && err.find("common prefix 4 is not the computed 5") != std::string::npos,
        "DSGB10_LCP_CHECK=1: a kept value that is not the computed one stops the process, naming both");
}
}  // namespace

int main() {
  unsetenv("DSGB10_LCP_CHECK");
  check_the_env_switch();
  lcpmemo::Memo m;
  int calls = 0;
  const auto compute = [&](int v) { return [&calls, v] { return ++calls, v; }; };
  int got = 0;
  for (int pass = 0; pass < 10; ++pass) got = lcpmemo::get(&m, 7, 3, 100, 1000000, compute(55));
  check(got == 55 && calls == 1 && m.computed == 1, "ten passes of one request on one session: the prefix is computed once");
  check(m.kept == 9, "and the other nine asks count as taken from the kept value");
  got = lcpmemo::get(&m, 7, 3, 101, 1000000, compute(56));
  check(got == 56 && calls == 2, "the session's history changed (its version moved): computed again");
  got = lcpmemo::get(&m, 7, 3, 101, 1000000, compute(99));
  check(got == 56 && calls == 2, "and kept again");
  got = lcpmemo::get(&m, 7, 3, 101, 1000008, compute(57));
  check(got == 57 && calls == 3, "the prompt grew (a resume continues with what it has sent): computed again");
  got = lcpmemo::get(&m, 8, 3, 101, 1000008, compute(58));
  check(got == 58 && calls == 4, "another conversation's id: computed again");
  got = lcpmemo::get(&m, 8, 4, 101, 1000008, compute(59));
  check(got == 59 && calls == 5, "the same id on a new session (another store handle): computed again");
  got = lcpmemo::get(nullptr, 8, 4, 101, 1000008, compute(60));
  check(got == 60 && calls == 6, "no memory (a caller without a request): computed, never kept");
  got = lcpmemo::get(nullptr, 8, 4, 101, 1000008, compute(61));
  check(got == 61 && calls == 7, "and again");
  // while a session's ids are out of memory its history is empty and no prefix can be computed: the count takes the longest a prefix of the prompt can be (n - 1), never the 0 an
  // empty history would give (an under-count of what the read-back needs); the memory is neither read nor written
  {
    lcpmemo::Memo b;
    int cb = 0;
    const auto comp = [&cb] { return ++cb, 0; };
    int p = lcpmemo::get_or_bound(&b, true, 7, 3, 1, 5000, comp);
    check(p == 4999 && cb == 0 && b.computed == 0 && b.kept == 0, "ids out: the bound n - 1, nothing computed, nothing remembered");
    p = lcpmemo::get_or_bound(&b, false, 7, 3, 1, 5000, comp);
    check(p == 0 && cb == 1 && b.computed == 1, "the ids back: the prefix is computed (0 here)");
    p = lcpmemo::get_or_bound(&b, true, 7, 3, 2, 5000, comp);
    check(p == 4999 && cb == 1, "out again (its version moved): the bound again, not the prefix kept from before");
    p = lcpmemo::get_or_bound(nullptr, true, 7, 3, 2, 5000, comp);
    check(p == 4999, "with no memory too");
  }
  // the check: a kept value is computed again, the same is returned, another one stops; without it a kept value is not computed
  {
    g_die_handler = [](const std::string& msg) { throw std::runtime_error(msg); };
    const auto stops = [](auto&& ask) {
      try {
        ask();
      } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("DSGB10_LCP_CHECK") != std::string::npos;
      }
      return false;
    };
    lcpmemo::Memo c;
    int cc = 0;
    const auto comp = [&cc](int v) { return [&cc, v] { return ++cc, v; }; };
    int p = lcpmemo::get(&c, 7, 3, 1, 5000, comp(10), true);
    check(p == 10 && cc == 1, "the check, a first ask: computed once");
    p = lcpmemo::get(&c, 7, 3, 1, 5000, comp(10), true);
    check(p == 10 && cc == 2 && c.computed == 1 && c.kept == 1, "the check, a kept value: computed again beside it, returned when equal; counted as kept, not as computed");
    check(stops([&] { lcpmemo::get(&c, 7, 3, 1, 5000, comp(11), true); }), "the check, a kept value that differs: the process ends");
    check(stops([&] { lcpmemo::get_or_bound(&c, false, 7, 3, 1, 5000, comp(11), true); }), "the fork's ask checks too");
    cc = 0;
    p = lcpmemo::get(&c, 7, 3, 1, 5000, comp(11), false);
    check(p == 10 && cc == 0, "off: the kept value, nothing computed");
    p = lcpmemo::get(&c, 7, 3, 1, 5000, comp(11));
    check(p == 10 && cc == 0, "off is what an unset environment gives");
    g_die_handler = nullptr;
  }
  // A model of the server's sessions and a request that asks about them, pass after pass: the memory against a prefix computed directly. A session's version moves at every
  // site that changes its history (the admission's assign, the prefill's append, the decode's, the rewind, the ids read back) and at the one that empties it (the ids go
  // out: the history is freed). Without the last bump the memory answers with a prefix computed while the ids were in memory: stale, the 934 of 120,000 asks of the review.
  // (`get` asks the memory alone: the version is its only protection; `get_or_bound` is what restore_ask's fork branch asks, which does not read it for a session whose ids are out)
  for (const bool use_bound : {false, true})
  for (const bool bump_on_evict : {true, false}) {
    struct Sess {
      std::vector<int> hist, kept;  // kept: what the history was when the ids went out
      uint64_t hv = 0, h = 1;
      bool ids_out = false;
    };
    uint64_t seed = 12345;
    const auto rnd = [&seed](uint64_t m) { return (seed = seed * 6364136223846793005ull + 1442695040888963407ull, (seed >> 33) % m); };
    size_t asks = 0, stale = 0;
    for (int run = 0; run < 400; ++run) {
      std::vector<Sess> ss(3);
      for (size_t i = 0; i < ss.size(); ++i) ss[i].h = i + 1;
      std::vector<int> prompt;
      for (int i = 0; i < 60; ++i) prompt.push_back((int)rnd(2));
      lcpmemo::Memo m;
      const size_t n = prompt.size();
      const auto ask = [&](Sess& a) {  // the request asks about a session, as a pass of its wait does
        const auto direct = [&] {
          size_t i = 0;
          while (i < a.hist.size() && i < n && a.hist[i] == prompt[i]) ++i;
          return std::min((int)i, (int)n - 1);
        };
        const int want = use_bound && a.ids_out ? (int)n - 1 : direct();  // a count may not take less than the truth: an out session is bounded, not 0
        const int got = use_bound ? lcpmemo::get_or_bound(&m, a.ids_out, 1, a.h, a.hv, n, direct) : lcpmemo::get(&m, 1, a.h, a.hv, n, direct);
        ++asks, stale += got != want;
      };
      for (int step = 0; step < 60; ++step) {
        Sess& s = ss[rnd(ss.size())];
        ask(s);  // a pass before the event, one after it (and sometimes about another session between)
        switch (rnd(6)) {
          case 0:  // the admission: the history is the prompt's first q
            if (!s.ids_out) s.hist.assign(prompt.begin(), prompt.begin() + rnd(prompt.size())), ++s.hv;
            break;
          case 1:  // the prefill and the decode append
            if (!s.ids_out) s.hist.push_back((int)rnd(2)), ++s.hv;
            break;
          case 2:  // the rewind
            if (!s.ids_out && !s.hist.empty()) s.hist.resize(rnd(s.hist.size())), ++s.hv;
            break;
          case 3:  // the ids go out of memory
            if (!s.ids_out && !s.hist.empty()) {
              s.kept = s.hist, s.hist.clear(), s.ids_out = true;
              if (bump_on_evict) ++s.hv;
            }
            break;
          case 4:  // the ids come back
            if (s.ids_out) s.hist = s.kept, s.ids_out = false, ++s.hv;
            break;
          default: break;
        }
        if (rnd(3) == 0) ask(ss[rnd(ss.size())]);
        ask(s);
      }
    }
    const std::string who = use_bound ? "get_or_bound" : "get alone";
    if (bump_on_evict) check(stale == 0, "the model, " + who + ", the version bumped at every site: no stale answer in " + std::to_string(asks) + " asks");
    else if (!use_bound) check(stale > 0, "the model, get alone, without the bump at the ids' eviction: stale answers (" + std::to_string(stale) + " of " + std::to_string(asks) + "): the model sees the defect");
    else check(stale == 0, "the model, get_or_bound, without that bump: still none (the bound does not read the memory for a session whose ids are out), the bump is the second guard");
  }
  std::printf("%s\n", fails ? "FAILED" : "lcp_memo_test: all checks passed");
  return fails ? 1 : 0;
}
