// a replay takes only its own conversation's rows
#include "model/ced_kept.h"

#include <cstdio>

int main() {
  using model::CedKept;
  int bad = 0;
  const auto check = [&](bool ok, const char* what) { bad += !ok, std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); };
  const uint64_t a = CedKept::who_of(7, 1), b = CedKept::who_of(8, 2), a2 = CedKept::who_of(9, 1);
  const auto fresh = [] {
    CedKept k;
    k.clear();
    return k;
  };
  {
    CedKept k = fresh();
    k.chunk(0, 1000, true), k.keep(0, 1000, 256, b);
    k.chunk(1000, 50, true), k.keep(1000, 50, 16, b);
    check(k.missing(1050, b) == -1, "a short last piece takes the rows of its own piece before");
  }
  {  // b's rows, then a's over them, up to where b's next piece begins
    CedKept k = fresh();
    k.chunk(0, 1000, true), k.keep(0, 1000, 256, b);
    k.chunk(800, 200, true), k.keep(800, 200, 56, a);
    check(k.missing(1000, a) == -1, "a conversation holds its own rows");
    k.chunk(1000, 50, true), k.keep(1000, 50, 16, b);
    check(k.missing(1050, b) == 922, "rows another conversation left at the same positions are not taken");
  }
  {  // a slot used again by another conversation is another conversation
    CedKept k = fresh();
    k.chunk(0, 1000, true), k.keep(0, 1000, 256, a);
    k.chunk(1000, 50, true), k.keep(1000, 50, 16, a2);
    check(k.missing(1050, a2) == 922, "the slot alone does not make rows one's own");
  }
  {  // another read between, not ending where the next piece begins
    CedKept k = fresh();
    k.chunk(0, 1000, true), k.keep(0, 1000, 256, b);
    k.chunk(5000, 300, true), k.keep(5000, 300, 80, a);
    k.chunk(1000, 50, true), k.keep(1000, 50, 16, b);
    check(k.missing(1050, b) == 922, "another run of positions clears what was kept");
  }
  {  // paused, another read ends where this one does, and it goes on
    CedKept k = fresh();
    k.chunk(0, 1000, true);
    const int was = k.end;
    k.chunk(800, 200, true), k.keep(800, 200, 56, a);
    k.resumed(was), k.keep(0, 1000, 256, b);
    check(k.missing(1000, b) == -1, "a piece that went on holds its own rows");
    check(k.missing(1000, a) == 872, "and no other's");
  }
  std::printf("%d failed\n", bad);
  return bad != 0;
}
