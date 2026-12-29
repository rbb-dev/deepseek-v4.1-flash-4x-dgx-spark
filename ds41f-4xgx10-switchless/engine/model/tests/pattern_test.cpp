// Record drafts, host only. -DPICO_PATTERN_ANY: the cases marked red fail.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "model/pattern.h"

using namespace model::pattern;
static int checks = 0, failed = 0;
static void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) ++failed, std::printf("FAIL %s\n", what.c_str());
}
static Numbers T;

// Numbers as the tokenizer cuts them, else a token a character.
static std::vector<int32_t> tokens(const std::string& s) {
  std::vector<int32_t> v;
  for (size_t i = 0; i < s.size();) {
    if (s[i] < '0' || s[i] > '9') {
      v.push_back(60000 + (unsigned char)s[i++]);
      continue;
    }
    size_t n = i;
    while (n < s.size() && s[n] >= '0' && s[n] <= '9') ++n;
    for (size_t k = i; k < n; k += 3) {
      const std::string d = s.substr(k, std::min<size_t>(3, n - k));
      v.push_back(T.id[(d.size() == 1 ? 0 : d.size() == 2 ? 10 : 110) + std::stoi(d)]);
    }
    i = n;
  }
  return v;
}
static std::string text(const int32_t* t, int n) {
  std::string s;
  for (int i = 0; i < n; ++i) {
    const int c = code_of(T, t[i]);
    char b[40];
    if (c) std::snprintf(b, sizeof b, "%0*d", c / 1000, c % 1000), s += b;
    else s += t[i] < 0 ? '?' : (char)(t[i] - 60000);
  }
  return s;
}
static std::string next(std::vector<int32_t> w) {
  if ((int)w.size() > kWindow) w.erase(w.begin(), w.end() - kWindow);
  std::vector<int16_t> c;
  for (int32_t t : w) c.push_back((int16_t)code_of(T, t));
  const int N = (int)w.size();
  w.resize(N + kMost), c.resize(N + kMost);
  const int n = guess(T, w.data(), c.data(), N);
  return text(w.data() + N, n);
}
static std::string next(const std::string& s) { return next(tokens(s)); }
static void goes_on(const std::string& s, const std::string& want, const std::string& what) {
  const std::string got = next(s);
  check(got == want, what + ": \"" + got + "\" instead of \"" + want + "\"");
}
static std::string rows(int from, int n, int step, int (*value)(int), const char* a, const char* b, const char* end) {
  std::string s;
  for (int i = 0; i < n; ++i) s += a + std::to_string(from + i * step) + b + std::to_string(value(from + i * step)) + end;
  return s;
}

int main() {
  fill_numbers(T);
  {
    int bad = 0;
    for (int i = 0; i < kNumbers; ++i) bad += T.code[kNumberIds[i]] == 0 || kNumberIds[i] >= kIdEnd;
    check(!bad, "every number has a code");
    check(text(tokens("0,07,300,1024,65536").data(), 11) == "0,07,300,1024,65536", "the test's own tokens");
  }
  const auto square = [](int x) { return x * x; };
  const auto twice = [](int x) { return 2 * x; };
  const auto same = [](int) { return 5; };
  goes_on("a1;b\na2;b\na3;b\na4;b\na", "5;b\na6;b", "a rising number, and the record after it");
  goes_on(rows(7, 6, 1, square, "{x", ":", "}\n") + "{x13:169}\n", "{x14:", "red: it stops at a square");
  goes_on(rows(7, 6, 1, twice, "{x", ":", "}\n") + "{x13:26}\n", "{x14:28}\n{", "two rising numbers");
  goes_on(rows(97, 6, 1, same, "[", ",", "]\n"), "[103,5]\n[104", "a number that stays");
  goes_on(rows(996, 4, 1, same, "[", ",", "]\n"), "[1000,5]\n[", "999 to 1000: one token more");
  goes_on(rows(9996, 6, 1, same, "[", ",", "]\n"), "[10002,5]\n[", "a number of two tokens");
  goes_on("r006 r007 r008 r009 r", "010 r011 r012 ", "zeros in front stay");
  goes_on("r6 r7 r8 r9 r", "10 r11 r12 ", "a digit more");
  goes_on("k40, k30, k20, k10, k", "0, k", "falling, not below zero");
  goes_on("p1 q\np5 q\np7 q\np12 q\np", "", "red: unevenly rising: nothing");
  check(next("id 1001;id 1002;id 100") == "" && next("[1024]\n[1025]\n[1026]\n[102") == "", "a number that may not be whole: nothing");
  goes_on("(1, 2.4074), (2, 3.5023), (3, 5.1207), (4, 4.8810", "), (5, ", "a value of as many digits as before");
  goes_on("(1, 2.4074), (2, 3.5023), (3, 5.1207), (4, 4.881881", "", "one of more digits: the drafter repeats itself");
  goes_on("k 1234567890123456,k 1234567890123456,k 1234567890123456,k ", "", "more than 15 digits: nothing");
  goes_on("x: 1, y: 2; x: 3, y: ", "", "two units alike are not enough");
  goes_on("a,x:7;b,x:7;c,x:", "", "nor three");
  goes_on(",000111,111222,444555,666777", ",", "never from inside a number");
  goes_on("Cats sleep by day; dogs bark at noise.", "", "prose: nothing");
  goes_on("abcdXabcdYabcd", "", "two places that go on differently: nothing");
  goes_on("one: yes\ntwo: yes\nsix: yes", "\n", "fixed text as far as both agree");
  {
    std::vector<int32_t> w = tokens("ab12cd"), v;
    for (int i = 0; i < 3; ++i) v.insert(v.end(), w.begin(), w.end()), v.push_back(-1);
    v.insert(v.end(), w.begin(), w.end());
    check(next(v) == "", "an image's position is never guessed");
    const std::vector<int32_t> i{-1, -1, -1, -1, 60065, -1, -1, -1, -1, 60065, -1, -1, -1, -1};
    check(next(i) == "", "nor taken for text that agrees");
  }
  {
    std::string s;
    for (int i = 0; i < 400; ++i) s += "<" + std::to_string(i) + ">";
    goes_on(s, "<400><401><402", "a long text: the last places count");
  }
  {  // columns that look alike by their nearest units
    std::string s;
    for (int i = 100; i < 106; ++i) s += std::to_string(i) + "|7|5|9|\n";
    goes_on(s + "106|7|", "5|9|\n107|7", "the longer key tells the column");
  }
  {  // trust and sizes
    Learn l{};
    learn(l, true, 100, 3, 0);
    check(l.right == kRight && l.tried == kTried && l.end == 100, "a new conversation starts afresh");
    float ms[8];
    for (int i = 0; i < 8; ++i) ms[i] = 35.f - 2.4f * (float)(7 - i);
    const auto take = [&](int n, int room = 100, Gate g = kMarginal, float last = .9f, int k = 7) { return choose(l, n, k, room, last, 6.f, ms, 7, g, .15f); };
    check(take(8) == 8 && take(7) == 7 && take(3) == 3 && take(1) == 1, "9 to 16 rows, a body of 10, 12, 14 or 16");
    check(body_rows(8) == 8 && body_rows(9) == 10 && body_rows(10) == 10 && body_rows(13) == 14 && body_rows(16) == 16 && size_of(9) == 0 && size_of(16) == kSizes - 1, "the body of each");
    check(take(8, 12) == 4 && take(8, 11) == 4 && take(8, 9) == 2 && take(8, 8) == 0 && take(8, 7) == 0, "never past the room, the body's last row too");
    check(take(8, 100, kMarginal, .9f, 5) == 8 && take(1, 100, kMarginal, .9f, 5) == 1 && take(3, 100, kMarginal, .9f, 5) == 3, "behind five: 7 to 14 rows");
    float p[kMost];
    check(offer(l, 8, 5, 15, .9f, ms, 7, kMarginal, .15f, p) == 8 && p[0] == .9f * .9f && p[7] < p[6], "a shared step: every chance, falling");
    check(offer(l, 8, 5, 7, .9f, ms, 7, kMarginal, .15f, p) == 2 && offer(l, 8, 5, 15, .3f, ms, 7, kMarginal, .15f, p) == 0, "its room and its gate");
    check(take(8, 100, kMarginal, .1f) == 0 && take(8, 100, kThresh, .9f) == 8 && take(8, 100, kRatio, .95f) > 0, "each gate");
    const auto at = [&](float thresh, float last, int k, int n) { return choose(l, n, k, 100, last, 6.f, ms, 7, kThresh, thresh); };
    check(at(.6f, .5f, 7, 8) > 0 && at(.6f, .5f, 5, 2) == 0 && at(.6f, .2f, 7, 8) == 0, "a row past the eighth costs half");
    l.end = 200, l.base = 7, l.n = 8;
    learn(l, true, 200, 16, 0);
    check(l.right == kRight + 8 && l.tried == kTried + 8, "all eight held");
    l.end = 300, l.base = 7, l.n = 8;
    learn(l, true, 300, 10, 0);
    check(l.right == kRight + 10 && l.tried == kTried + 11, "two held, the third did not");
    l.end = 310, l.base = 7, l.n = 8;
    learn(l, true, 310, 4, 0);
    check(l.right == kRight + 10 && l.tried == kTried + 11 && l.n == 0, "the drafter's own failed: nothing learned");
    for (int i = 0; i < 100; ++i) l.end = i, l.base = 7, l.n = 8, learn(l, true, i, 8, 0);
    check(take(8) == 0 && l.tried <= kMemory + 1, "always wrong: given up");
    const float was = l.tried;
    l.end = 500, l.base = 7, l.n = 0, l.first = 42;
    learn(l, true, 500, 8, 42);
    check(l.tried == was + 1 && l.first == -1, "given up: still scored by the token that came");
    for (int i = 0; i < 60; ++i) l.end = i, l.base = 7, l.n = 0, l.first = 42, learn(l, true, i, 8, 42);
    check(take(8) > 0, "and trusted again");
    l.end = 600, l.base = 7, l.n = 0, l.first = 42;
    const float keep = l.tried;
    learn(l, true, 600, 5, 42);
    check(l.tried == keep, "the drafter's own failed: that token says nothing");
    l.end = 700, l.base = 7, l.n = 0, l.first = -1;
    learn(l, true, 700, 8, 42);
    check(l.tried == keep, "no guess: nothing scored");
    learn(l, true, 999, 5, 0);
    check(l.right == kRight && l.n == 0, "another start: another conversation");
  }
  std::printf("pattern_test: %d checks, %d failed\n", checks, failed);
  return failed != 0;
}
