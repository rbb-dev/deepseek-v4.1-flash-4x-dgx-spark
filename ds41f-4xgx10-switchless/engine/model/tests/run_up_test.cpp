// run_up.h: which rows, keys and stored entries of a changed text are true when it is read from before the change (host only, no
// GPU). A row of a layer is true when its input is and every key it looks at is a true one of its own position; a stored entry of a pair when
// both rows are. The engine's passes run over rings of 256 rows as they do (attention_p, half_rest): the window buffer from the ring, the
// attention, the last rows back. Exit 0 when every case passes; each rule once wrong must fail.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "model/run_up.h"

namespace {

using model::runup::Cut;
constexpr int kLayers = 20, kWindow = 128, kRing = 256;
constexpr int kNeeded = model::runup::rows(kLayers, kWindow);

int g_n = 0, g_bad = 0;
void check(bool ok, const std::string& what) {
  ++g_n;
  if (!ok) ++g_bad, std::printf("FAIL: %s\n", what.c_str());
}

// The rules as a pass asks them, each of which a control turns wrong
struct Rules {
  int base(const Cut& c, int a) const { return model::runup::base(c, a, kWindow); }
  int low(const Cut& c) const { return no_bound ? 0 : model::runup::low(c); }
  int skip(const Cut& c, int a, int M) const { return store_all ? 0 : store_none ? M : model::runup::skip(c, a, M); }
  bool no_bound = false, store_all = false, store_none = false;
};

struct Row {
  int pos = -1;
  bool ok = false;
};

struct Text {
  int n;
  Row ring[kLayers][kRing];
  std::vector<char> pair[kLayers], entry;  // layers 2, 8, 14: a pair's stored entry; the encoder's output: one a row
  bool outside = false;                    // a key before the window buffer was looked at
  explicit Text(int n_) : n(n_), entry(n_, 0) {
    for (const int L : {2, 8, 14}) pair[L].assign(n / 2, 0);
  }
  static bool stores(int L) { return L == 2 || L == 8 || L == 14; }

  void pass(const Rules& u, const Cut& c, int a, int M) {
    std::vector<char> in(M, 1);  // the tokens
    const int base = u.base(c, a), low = u.low(c), skip = u.skip(c, a, M);
    for (int L = 0; L < kLayers; ++L) {
      std::vector<Row> lin(a + M - base);
      for (int p = base; p < a; ++p) lin[p - base] = ring[L][p & (kRing - 1)];
      for (int r = 0; r < M; ++r) lin[a + r - base] = {a + r, in[r] != 0};
      if (stores(L))
        for (int r = skip; r < M; ++r)
          if ((a + r) % 2) pair[L][(a + r) / 2] = in[r] && (r > skip ? in[r - 1] != 0 : ring[L][(a + r - 1) & (kRing - 1)].pos == a + r - 1 && ring[L][(a + r - 1) & (kRing - 1)].ok);
      // the entries a row may pick: those stored below it, of the layer's source
      const int src = L < 2 ? -1 : L < 8 ? 2 : L < 14 ? 8 : 14;
      std::vector<char> out(M);
      std::vector<int> bad(a + M - base + 1, 0);
      for (size_t i = 0; i < lin.size(); ++i) bad[i + 1] = bad[i] + !(lin[i].ok && lin[i].pos == base + (int)i);
      int wrong = 0, seen = 0;  // stored entries below the row that are not true
      for (int r = 0; r < M; ++r) {
        const int p = a + r, lo = std::max(low, std::max(0, p - (kWindow - 1)));
        if (lo < base) outside = true;
        if (src >= 0)
          for (; seen < (p + 1) / 2; ++seen) wrong += !pair[src][seen];
        const int from = std::max(lo, base) - base;
        const bool cut = lo > std::max(0, p - (kWindow - 1));  // keys of its window left out
        out[r] = in[r] && !cut && bad[p - base + 1] == bad[from] && !wrong;
      }
      for (int p = std::max(base, a + M - kRing); p < a + M; ++p) ring[L][p & (kRing - 1)] = lin[p - base];
      in = out;
    }
    for (int r = skip; r < M; ++r) entry[a + r] = in[r];
  }
  void read(const Rules& u, const Cut& c, int from, int to, int cap) {
    for (int a = from; a < to; a += cap) pass(u, c, a, std::min(cap, to - a));
  }
  // what is not true of a text of n rows: "" when all is
  std::string untrue() const {
    std::string s;
    for (const int L : {2, 8, 14})
      if (const auto i = std::find(pair[L].begin(), pair[L].end(), 0); i != pair[L].end()) s += " layer " + std::to_string(L) + "'s entry " + std::to_string(i - pair[L].begin());
    if (const auto i = std::find(entry.begin(), entry.end(), 0); i != entry.end()) s += " the output's entry " + std::to_string(i - entry.begin());
    for (int L = 0; L < kLayers; ++L)
      for (int p = std::max(0, n - kWindow); p < n; ++p)
        if (const Row& r = ring[L][p & (kRing - 1)]; !r.ok || r.pos != p) {
          s += " layer " + std::to_string(L) + "'s window row " + std::to_string(p);
          break;
        }
    if (outside) s += " a key before the buffer";
    return s;
  }
};

// The text of n rows read cold, then changed from q on and read from `rows` before q in passes of `cap`
std::string changed(int q, int add, int rows, int cap, const Rules& u = {}) {
  Text t(q + add);
  t.read({}, {}, 0, q + add, 4096);
  if (!t.untrue().empty()) return "a whole read:" + t.untrue();
  for (const int L : {2, 8, 14}) std::fill(t.pair[L].begin() + q / 2, t.pair[L].end(), 0);
  std::fill(t.entry.begin() + q, t.entry.end(), 0);
  for (auto& L : t.ring)
    for (Row& r : L) r.ok = false;  // other rows, or the old text's
  const Cut c{std::max(0, q - rows), q};
  t.read(u, c, c.from, q + add, cap);
  return t.untrue();
}

}  // namespace

int main() {
  char m[240];
  constexpr int kLeast = kLayers * (kWindow - 1);
  check(kNeeded >= kLeast, "the rows taken cover the least that is needed");
  for (const int q : {2560, 2562, 4098, 8192, 10000})
    for (const int add : {128, 300, 1201, 4200})
      for (const int cap : {8192, 4096, 1024, 777, 96}) {
        const std::string s = changed(q, add, kNeeded, cap);
        std::snprintf(m, sizeof m, "changed at %d, %d new rows, %d before it, passes of %d:%s", q, add, kNeeded, cap, s.c_str());
        check(s.empty(), m);
      }
  for (const int q : {2, 126, 128, 1000, 2558}) check(changed(q, 300, kNeeded, 8192).empty(), "changed at " + std::to_string(q) + ": read from the text's start");
  {
    const std::string at = changed(8192, 300, kLeast, 8192), under = changed(8192, 300, kLeast - 1, 8192);
    std::snprintf(m, sizeof m, "%d rows are enough:%s", kLeast, at.c_str());
    check(at.empty(), m);
    std::snprintf(m, sizeof m, "%d rows are one too few:%s [the output's first new row]", kLeast - 1, under.c_str());
    check(under.find("the output's entry 8192") != std::string::npos, m);
    check(changed(8192, 128, 128, 8192).find("layer 2's entry 4096") != std::string::npos, "one window of rows: the first new entry of layer 2 is not true");
    check(!changed(8192, 300, (kLayers - 1) * (kWindow - 1), 8192).empty(), "a layer too few");
    check(!changed(8192, 300, kLayers * (kWindow - 2), 8192).empty(), "a window of a row too few");
  }
  {  // each rule wrong
    Rules u;
    u.no_bound = true;
    check(changed(8192, 300, kNeeded, 8192, u).find("a key before the buffer") != std::string::npos, "the attention is not told of the first row read");
    u = {}, u.store_all = true;
    check(changed(8192, 300, kNeeded, 8192, u).find("layer 2's entry 28") != std::string::npos, "the rows before the change store: true entries are lost");
    u = {}, u.store_none = true;
    check(changed(8192, 300, kNeeded, 8192, u).find("layer 2's entry 4096") != std::string::npos, "the new rows store nothing: their entries are missing");
  }
  {
    using namespace model::runup;
    const Cut none, c{1000, 3560};
    check(base(none, 0, 128) == 0 && base(none, 100, 128) == 0 && base(none, 5000, 128) == 4873 && low(none) == 0 && skip(none, 5000, 700) == 0, "a pass with nothing before it is as it was");
    check(base(c, 1000, 128) == 1000 && base(c, 1100, 128) == 1000 && base(c, 1127, 128) == 1000 && base(c, 1128, 128) == 1001 && low(c) == 1000, "the buffer never begins before the first row read");
    check(skip(c, 1000, 2000) == 2000 && skip(c, 3000, 2000) == 560 && skip(c, 3560, 100) == 0 && skip(c, 9000, 100) == 0, "the rows before the first new one, pass by pass");
    const Cut replay{500, 628};
    check(base(replay, 500, 128) == 500 && low(replay) == 500 && skip(replay, 500, 128) == 128, "the replay: its own rows alone, nothing stored");
    check(!refused(none, 7, 9, false, true, 128) && !refused(c, 1000, 2688, true, true, 128) && !refused(c, 1000, 2560, true, false, 128), "what can run");
    check(refused(c, 1000, 2687, true, true, 128) && refused(c, 999, 4000, true, false, 128) && refused(c, 1000, 4000, false, true, 128) && refused({1000, 3561}, 1000, 4000, true, true, 128) &&
              refused({1000, 998}, 1000, 4000, true, true, 128) && refused({-1, 10}, 0, 4000, true, true, 128),
          "what cannot");
  }
  std::printf("run_up_test: %d cases, %d failed\n", g_n, g_bad);
  return g_bad ? 1 : 0;
}
