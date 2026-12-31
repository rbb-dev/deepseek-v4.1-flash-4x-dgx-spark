// run_start.h: a run's first rows and their gap. Host only.
#include <cmath>
#include <cstdio>

#include "../run_start.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  using namespace runstart;
  int32_t t[kMost + 1] = {7, 11, 12, 13};
  Kept k;
  k.take(100, 4, t, 100, 7, kMost);
  check(k.rows == 4 && k.pos0 == 100 && k.tok[3] == 13, "the rows after the last token are kept");
  check(rows_of(k, 100, 7, 1000, kMost) == 4, "the next run takes them all");
  check(rows_of(k, 100, 8, 1000, kMost) == 0, "another last token: none");
  check(rows_of(k, 101, 7, 1000, kMost) == 1, "another position: the rows chosen for the old one are nothing to it, it brings one");
  check(rows_of(k, 100, 7, 104, kMost) == 4, "rows up to the last position the run may compute");
  check(rows_of(k, 100, 7, 103, kMost) == 0, "past it: none, never a part of them");
  k.take(101, 4, t, 100, 7, kMost);
  check(k.rows == 0 && rows_of(k, 100, 7, 1000, kMost) == 1, "rows past the history's end (a step whose tokens were dropped) are not kept, the ones before are gone, and it brings one row");
  k.take(100, 4, t, 100, 9, kMost);
  check(k.rows == 0, "rows that do not start with the last token are not kept");
  k.take(100, kMost + 1, t, 100, 7, 128);
  check(k.rows == 0, "more rows than a shared step takes are not kept");
  k.take(100, kAlone + 1, t, 100, 7, kAlone);
  check(k.rows == 0, "nor a long copy's of a request alone");
  k.take(100, kAlone + 1, t, 100, 7, kMost);
  check(rows_of(k, 100, 7, 1000, kMost) == kAlone + 1 && rows_of(k, 100, 7, 1000, kAlone) == 0, "a shared step's longer rows go to a shared run, not to a run of one");
  k.take(100, 0, t, 100, 7, kMost);
  check(k.rows == 0, "no rows chosen: none");
  check(rows_of(k, 100, 7, 1000, kMost) == 0, "rows chosen for this position and not taken: none, one row would count its drafts as wrong");
  check(rows_of(Kept{}, 50, 3, 1000, kMost) == 1, "a newcomer brings its one row");
  check(rows_of(Kept{}, 50, 3, 50, kMost) == 0, "a newcomer with no position left: none");
  check(in_gap(200, 40, 50, 600), "a short prompt's pause leaves room");
  check(!in_gap(520, 40, 50, 600), "a pause planned up to the limit does not");
  check(in_gap(445.0, 40, 50, 600) && !in_gap(445.1, 40, 50, 600), "the limit is the gap less the spare, not the gap");
  check(!in_gap(560, 40, 0, 600), "nor with nothing added");
  check(!in_gap(575, 10, -30, 600) && in_gap(565, 10, -30, 600), "rows that cost less than expected give the pause nothing back");
  check(!in_gap(481, 75, 15, 600), "red: after sixteen prompts read together the first step takes half as long again as reckoned");
  check(in_gap(1e6, 40, 50, 0), "no gap set: no limit");
  {  // a shared run's first step
    const int rows[] = {4, 1, 6}, plain[] = {1, 1, 1}, none[] = {4, 0, 6};
    check(sum_of(3, 64, [&](int k) { return rows[k]; }) == 11, "the rows its replies kept");
    check(sum_of(3, 10, [&](int k) { return rows[k]; }) == 0, "not more than a step takes");
    check(sum_of(3, 64, [&](int k) { return plain[k]; }) == 0 && sum_of(3, 64, [&](int k) { return none[k]; }) == 0, "none kept, or one reply's cannot be taken: a row each");
    check(may_start(1, true) && may_start(2, true) && may_start(0, true), "red: the replies' window beside a prompt starts from them, one step long too");
    check(!may_start(1, false) && may_start(0, false) && may_start(3, false), "a turn of one step does not: an arrival waits for its end");
  }
  {  // the one decision on it, for the plan and for the run
    const auto price = [](int r) { return 20.0 + 3.0 * r; };
    const auto rows = [](int) { return 4; };
    const First a = first_step(4, 64, rows, price, 30, 100, 600);
    check(a.rows == 16 && std::fabs(a.more_ms - 36.0) < 1e-9, "red: the rows kept and what they cost beyond a row a reply");
    check(first_step(4, 64, rows, price, 30, 520, 600).rows == 0, "red: not where the gap would not hold");
    check(first_step(4, 15, rows, price, 30, 100, 600).rows == 0 && first_step(4, 64, [](int k) { return k ? 4 : 0; }, price, 30, 100, 600).rows == 0, "red: nor more than a step takes, nor without one reply's");
    bool alike = true;  // fits() against first_step()
    for (int silent = 0; silent < 600; silent += 7)
      for (int r = 5; r <= 64; ++r) alike = alike && fits(4, r, price, 30, silent, 600) == (first_step(4, 64, [&](int k) { return k ? 1 : r - 3; }, price, 30, silent, 600).rows == r);
    check(alike, "red: both ask by one rule");
    check(!fits(8, 32, [](int r) { return r <= 8 ? 45.0 : 45.0 + 50.1 * (r - 8) / 24; }, 75, 422.5, 600), "red: 24 rows more behind a long silence");
  }
  check(on_from(nullptr) && on_from("1") && on_from("") && !on_from("0"), "on unless set to 0");

  // a run's first drafts
  check(fresh(Kept{}, 50, 60), "a newcomer has no drafts");
  check(fresh(Kept{}, 50, 52) && !fresh(Kept{}, 50, 51), "it gets some while one fits below its end");
  k.take(100, 4, t, 100, 7, kMost);
  check(!fresh(k, 100, 1000) && fresh(k, 101, 1000), "one with rows for its position has them, one whose history moved has none");
  k.take(100, 0, t, 100, 7, kMost);
  check(!fresh(k, 100, 1000), "rows chosen and not taken are not made again");
  {
    const auto price = [](int r) {  // by the row up to 16, then by sizes
      int b = r;
      if (r > 16) b = r <= 32 ? (r + 3) / 4 * 4 : (r + 7) / 8 * 8;
      return r <= 16 ? 15.5 + 3.33 * r : 57 + 1.1 * b;
    };
    // n replies, m of them fresh, the others with 4 rows each
    const auto room = [&](int n, int m, int most, double silent, double gap) {
      return grown(4 * (n - m) + m, most, [&](int r) { return fits(n, r, price, 75, silent + pass_ms(m), gap); });
    };
    int made = 0, lost = 0, asked = 0;
    for (int n = 2; n <= 16; ++n)
      for (int m = 1; m <= n; ++m)
        for (int silent = 0; silent < 600; silent += 3) {
          const int one = 4 * (n - m) + m, most = n < 3 ? 16 : 128, cap = room(n, m, most, silent, 600);
          ++asked, made += cap > one;
          for (int r = one + 1; r <= cap; ++r) {  // the first fresh reply has the pass's rows
            const auto rows = [&](int k) { return k == 0 ? 1 + r - one : k < m ? 1 : 4; };
            lost += first_step(n, most, rows, price, 75, silent + pass_ms(m), 600).rows != r || first_step(n, most, rows, price, 75, silent, 600).rows != r;
          }
        }
    check(made > 5000 && made < asked && lost == 0, "red: whatever a pass brings, the run starts with it");
    check(room(8, 1, 80, 420, 600) == 29, "red: seven with their drafts, silent for long: no pass, or theirs would be lost");
    check(room(8, 1, 80, 300, 600) > 29, "silent for less: a pass");
    {  // a pass that runs over
      int by_clock = 0, by_pass = 0;
      const auto four = [](int) { return 4; };
      for (int silent = 0; silent < 600; ++silent) {
        if (room(8, 1, 80, silent, 600) < 32) continue;
        by_clock += !first_step(8, 80, four, price, 75, silent + pass_ms(1) + 5, 600).rows, by_pass += !first_step(8, 80, four, price, 75, silent + pass_ms(1), 600).rows;
      }
      check(by_clock > 0 && by_pass == 0, "red: a start by the clock refuses what a slow pass made, one by the pass's silence takes it");
    }
    check(room(8, 1, 80, 1e6, 0) == 80, "no gap set: all the rows a step takes");
    check(room(8, 1, 20, 0, 600) == 29, "the others' rows fill the step: no pass");
    check(pass_ms(8) > pass_ms(1) && pass_ms(1) > 0, "a pass for more replies counts more");
  }
  std::printf("%s\n", fails ? "FAILED" : "passed");
  return fails != 0;
}
