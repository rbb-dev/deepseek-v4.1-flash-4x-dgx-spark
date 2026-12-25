// coroutine.h: a call that pauses in the middle keeps its locals, goes on where it stopped and can run again; two at a time do not mix.
#include <cstdio>
#include <vector>

#include "../coroutine.h"

static int g_bad = 0;
static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  g_bad += !ok;
}

int main() {
  model::Coroutine a, b;
  std::vector<int> seen;
  auto body = [&](model::Coroutine& me, int id, int n) {
    return [&seen, &me, id, n] {
      int local[256];
      for (int i = 0; i < 256; ++i) local[i] = id * 1000 + i;
      for (int k = 0; k < n; ++k) {
        seen.push_back(local[k]);
        me.pause();
      }
      seen.push_back(-local[n]);
    };
  };
  check(!a.paused() && !a.resume(), "nothing to resume before a start");
  check(a.start(body(a, 1, 3)) && a.paused(), "it runs to its first pause");
  check(!a.start(body(a, 9, 1)), "no second start while it is paused");
  check(b.start(body(b, 2, 2)) && b.paused(), "another one beside it");
  while (a.paused() || b.paused()) a.resume(), b.resume();
  check(seen == std::vector<int>({1000, 2000, 1001, 2001, 1002, -2002, -1003}), "each goes on where it stopped, with its own locals");
  check(!a.resume(), "nothing to resume after its end");
  seen.clear();
  check(a.start(body(a, 3, 0)) && !a.paused() && seen == std::vector<int>({-3000}), "it can run again, and end without a pause");
  std::printf("coroutine_test: %s\n", g_bad ? "FAILED" : "all pass");
  return g_bad ? 1 : 0;
}
