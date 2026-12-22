// server/hist_vec.h: a session's token ids and images, read like a const vector and changed only through their own calls, each of which moves the version lcp_memo.h keys on.
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "server/hist_vec.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

using Ids = histvec::Tracked<int32_t>;

// what a caller must not be able to do (each a way to change the data that moves no version)
template <class T> concept writes_element = requires(T& t) { t[0] = 1; };
template <class T> concept writes_data = requires(T& t) { *t.data() = 1; };
template <class T> concept writes_iterator = requires(T& t) { *t.begin() = 1; };
template <class T> concept has_clear = requires(T& t) { t.clear(); };
template <class T> concept has_swap = requires(T& t, std::vector<int32_t>& v) { t.swap(v); };
template <class T> concept has_erase = requires(T& t) { t.erase(t.begin()); };

// The session fields the two calls on the ids act on
struct Sess {
  Ids hist;
  histvec::Tracked<int> img;
  bool ids_out = false;
  size_t ids_n = 0;
  size_t len() const { return ids_out ? ids_n : hist.size(); }  // Session's
};

size_t size_of(const std::vector<int32_t>& v) { return v.size(); }  // a reader that takes a const vector
}  // namespace

int main() {
  // ---- read like a const vector ----
  {
    Ids t;
    check(t.empty() && t.size() == 0 && t.version() == 0, "made empty, version 0");
    const std::vector<int32_t> src{5, 6, 7};
    t.assign(src.begin(), src.end());
    check(t.size() == 3 && t.data()[1] == 6 && t[2] == 7 && std::vector<int32_t>(t.begin(), t.end()) == src, "size, data, [], begin/end give what was put in");
    const std::vector<int32_t>& v = t;
    check(&v == &t.vec() && size_of(t) == 3, "converts to the const vector itself, not a copy");
    static const std::vector<int32_t> none;
    const Ids* some = &t;
    check(&(some ? some->vec() : none) == &t.vec() && &(some ? *some : none) == &t.vec(), "as one arm of a conditional too: no copy");
  }
  // ---- changed only through its own calls ----
  check(!writes_element<Ids> && !writes_data<Ids> && !writes_iterator<Ids>, "no element can be written through [], data() or begin()");
  check(!has_clear<Ids> && !has_swap<Ids> && !has_erase<Ids> && !std::is_convertible_v<Ids&, std::vector<int32_t>&>, "no clear, swap, erase, and no way to a plain vector to change");
  check(!std::is_copy_constructible_v<Ids> && !std::is_copy_assignable_v<Ids>, "no copies: a copy assigned back could take the version backwards");
  check(std::is_default_constructible_v<Ids> && std::is_nothrow_move_constructible_v<Ids> && std::is_move_assignable_v<Ids>, "default-constructible and movable");
  // ---- each call moves the version, and does to the data what the vector's own call does (capacity too: ids_mem.h counts it) ----
  {
    Ids t;
    std::vector<int32_t> m;  // the same calls on a plain vector
    uint64_t last = t.version();
    const auto moved = [&](const std::string& what) {
      check(t.version() > last && t.vec() == m && t.vec().capacity() == m.capacity(), what + ": the version moves, data and capacity as the vector's");
      last = t.version();
    };
    const std::vector<int32_t> a{1, 2, 3, 4, 5}, b(70000, 9);
    t.assign(a.begin(), a.begin() + 3), m.assign(a.begin(), a.begin() + 3), moved("assign(first, last)");
    for (int i = 0; i < 100; ++i) t.push_back(i), m.push_back(i);
    moved("push_back");
    t.append(a.begin(), a.end()), m.insert(m.end(), a.begin(), a.end()), moved("append");
    t.append(a.begin(), a.begin()), moved("append of nothing");
    t.resize(4), m.resize(4), moved("resize shorter");
    t.resize(4), moved("resize to the same size");
    t = a, m = a, moved("= a vector");
    std::vector<int32_t> x = b, y = b;
    t = std::move(x), m = std::move(y), moved("= a moved vector");
    check(t.vec().capacity() >= b.size(), "(its buffer was taken over)");
    t.release(), m = std::vector<int32_t>(), moved("release");
    check(t.vec().capacity() == 0, "release frees the buffer");
    Ids u;
    u = a;
    t = u.vec(), m = a, moved("= another one's data");
  }
  // ---- a move takes the data: the version goes with it and both sides say they changed ----
  {
    Ids a;
    for (int i = 0; i < 5; ++i) a.push_back(i);
    const uint64_t va = a.version();
    Ids b(std::move(a));
    check(b.size() == 5 && b.version() == va && a.empty() && a.version() > va, "move-constructed: the data and the version go over; the source is empty, its version moved");
    Ids c;
    for (int i = 0; i < 20; ++i) c.push_back(i);
    const uint64_t vb = b.version(), vc = c.version();
    c = std::move(b);
    check(c.size() == 5 && c.version() > vc && c.version() > vb && b.empty() && b.version() > vb, "move-assigned: the target's version passes both; the source moved");
    Ids* self = &c;
    c = std::move(*self);
    check(c.size() == 5, "a move onto itself keeps the data");
  }
  // ---- the session's two calls on its ids, and the version of the pair ----
  {
    Sess s;
    for (int i = 0; i < 1000; ++i) s.hist.push_back(i);
    s.img.push_back(3);
    const uint64_t v0 = histvec::version_of(s);
    histvec::ids_leave(s);
    check(s.ids_out && s.ids_n == 1000 && s.len() == 1000 && s.hist.empty() && s.hist.vec().capacity() == 0, "ids_leave: the count kept, the flag set, the buffer freed; len() as before");
    check(histvec::version_of(s) > v0, "and the version moved");
    const uint64_t v1 = histvec::version_of(s);
    std::vector<int32_t> back(1000, 4);
    histvec::ids_return(s, std::move(back));
    check(!s.ids_out && s.ids_n == 0 && s.len() == 1000 && s.hist.size() == 1000 && s.hist[0] == 4, "ids_return: the history is what was read, the flag and the count cleared");
    check(histvec::version_of(s) > v1, "and the version moved");
  }
  // ---- the pair's version names its contents: one version is never seen with two contents, over random changes of either ----
  {
    Sess s;
    std::map<uint64_t, std::pair<std::vector<int32_t>, std::vector<int>>> seen;
    uint64_t seed = 7;
    const auto rnd = [&seed](uint64_t m) { return (seed = seed * 6364136223846793005ull + 1442695040888963407ull, (seed >> 33) % m); };
    bool ok = true, back = false;
    uint64_t last = 0;
    for (int i = 0; i < 4000; ++i) {
      switch (rnd(5)) {
        case 0: s.hist.push_back((int32_t)rnd(3)); break;
        case 1: s.hist.resize(rnd(s.hist.size() + 1)); break;
        case 2: s.img.push_back((int)rnd(3)); break;
        case 3: s.img = std::vector<int>(rnd(3), 1); break;
        default:
          if (s.ids_out) histvec::ids_return(s, std::vector<int32_t>(s.ids_n, 2));
          else histvec::ids_leave(s);
      }
      const uint64_t v = histvec::version_of(s);
      back = back || v < last, last = v;
      const auto [it, fresh] = seen.emplace(v, std::make_pair(s.hist.vec(), s.img.vec()));
      ok = ok && (fresh || (it->second.first == s.hist.vec() && it->second.second == s.img.vec()));
    }
    check(ok && !back, "4000 random changes: the version of history and images never goes back and never names two contents");
  }
  std::printf("%s\n", fails ? "FAILED" : "hist_vec_test: all checks passed");
  return fails ? 1 : 0;
}
