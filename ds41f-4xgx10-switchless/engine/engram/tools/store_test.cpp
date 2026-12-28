// The row store (engram.h Store) over two small tables made here, every byte of a row known: requests of 1 to 16,384 positions, rows asked for many times, steps queued
// behind prompts, a cache that holds all, a little, or nothing, reads rounded up or not (StoreConfig::read_batch). Every record of every request is compared.
// Host only; needs io_uring and a file system with O_DIRECT (the current folder).
//   engram_store_test
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "engram/engram.h"

using namespace engram;

namespace {
constexpr int64_t kRows = 400'000;  // of a table; a rank owns a quarter
constexpr int kRank = 2;
int g_fail = 0, g_checks = 0;
void check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what);
}
uint64_t mix(uint64_t x) {
  x ^= x >> 31, x *= 0x7fb5d329728ea185ull, x ^= x >> 27, x *= 0x81dadef4bc2dd44dull;
  return x ^ (x >> 33);
}
// Byte b of row `row` of table l
void row_bytes(int l, uint32_t row, uint8_t* out) {
  for (int i = 0; i < kRowBytes; i += 8) {
    const uint64_t v = mix((uint64_t(l + 1) << 40) ^ (uint64_t(row) << 8) ^ uint64_t(i));
    std::memcpy(out + i, &v, 8);
  }
}
std::string make_table(int l, int64_t lo, int64_t hi) {
  std::string name = "./engram-store-test-XXXXXX";
  const int fd = mkstemp(name.data());
  if (fd < 0) std::perror("mkstemp"), std::exit(1);
  std::vector<uint8_t> buf(4096 + size_t(hi - lo) * kRowBytes);
  const uint64_t h[6] = {0x31344E4531565344ull, uint64_t(l ? 14 : 1), uint64_t(lo), uint64_t(hi), uint64_t(kRows), uint64_t(kRowBytes)};
  std::memcpy(buf.data(), h, sizeof h);
  for (int64_t r = lo; r < hi; ++r) row_bytes(l, uint32_t(r), &buf[4096 + size_t(r - lo) * kRowBytes]);
  for (size_t at = 0; at < buf.size();) {
    const ssize_t n = write(fd, &buf[at], buf.size() - at);
    if (n <= 0) std::perror("write"), std::exit(1);
    at += size_t(n);
  }
  fsync(fd), close(fd);
  return name;
}

struct Ask {  // one request and what must come back
  std::vector<uint32_t> ids;
  std::vector<uint8_t> out;
  std::atomic<uint64_t> done{0};
  Request r;
};
uint64_t g_rnd = 88172645463325252ull;
uint32_t rnd() { return uint32_t((g_rnd ^= g_rnd << 13, g_rnd ^= g_rnd >> 7, g_rnd ^= g_rnd << 17) >> 16); }
std::unique_ptr<Ask> make(const Split& sp, int l, int n, uint32_t span) {  // span: rows drawn from this many (repeats when few)
  auto a = std::make_unique<Ask>();
  a->ids.resize(size_t(n) * kLayers * kCols);
  size_t own = 0;
  for (size_t i = 0; i < a->ids.size(); ++i) a->ids[i] = uint32_t((uint64_t(rnd() % span) * uint64_t(kRows)) / span);
  for (int p = 0; p < n; ++p)
    for (int c = 0; c < kCols; ++c) own += sp.owner(l, a->ids[(size_t(p) * kLayers + l) * kCols + c]) == kRank;
  a->out.assign((own + 1) * kRowBytes, 0xEE);  // one record more: nothing may be written past the last
  a->r = Request{l, a->ids.data(), n, a->out.data(), &a->done, 1};
  return a;
}
// Records of `a` that are not what the table holds, in order; `shift`: compared with the next record's row (the comparison's own control)
size_t wrong(const Split& sp, const Ask& a, int shift = 0) {
  std::vector<uint32_t> rows;
  for (int p = 0; p < a.r.n_pos; ++p)
    for (int c = 0; c < kCols; ++c)
      if (const uint32_t row = a.ids[(size_t(p) * kLayers + a.r.layer) * kCols + c]; sp.owner(a.r.layer, row) == kRank) rows.push_back(row);
  size_t bad = 0;
  uint8_t want[kRowBytes];
  for (size_t i = 0; i < rows.size(); ++i) {
    row_bytes(a.r.layer, rows[(i + size_t(shift)) % rows.size()], want);
    bad += std::memcmp(want, &a.out[i * kRowBytes], kRowBytes) != 0;
  }
  for (int i = 0; i < kRowBytes; ++i) bad += a.out[rows.size() * kRowBytes + size_t(i)] != 0xEE;
  return bad;
}
}  // namespace

int main() {
  {  // the remainder without a division, at random and at both sides of every multiple's edge
    long bad = 0;
    for (const uint64_t p : {uint64_t(2), uint64_t(3), uint64_t(7), uint64_t(65537), uint64_t(16000057), uint64_t(16777213), uint64_t(4294967291)}) {
      const uint64_t inv = prime_inv(p);
      for (int i = 0; i < 200000; ++i) {
        const uint64_t x = uint64_t(rnd()) << 32 | rnd(), e = (~uint64_t(0) / p - uint64_t(i)) * p;
        for (const uint64_t v : {x, e, e - 1, e + 1, uint64_t(i), ~uint64_t(0) - uint64_t(i)}) bad += mod_prime(v, p, inv) != v % p;
      }
    }
    check(bad == 0, "mod_prime is the remainder");
    check(mod_prime(16000057, 16000057, 0) == 0 && mod_prime(48000171, 16000057, 0) != 0, "control: without the inverse it is not");
  }
  HashMap m;
  m.layer_ids[0] = 1, m.layer_ids[1] = 14, m.num_embeddings[0] = m.num_embeddings[1] = kRows;
  const Split sp = Split::of(m);
  std::string file[kLayers];
  for (int l = 0; l < kLayers; ++l) file[l] = make_table(l, sp.lo[l][kRank], sp.lo[l][kRank + 1]);
  struct Kind { int batch, threads; size_t cache, region; };
  std::vector<Kind> kinds;
  for (const int batch : {1, 8})
    for (const size_t cache : {size_t(0), size_t(1) << 20, size_t(128) << 20}) kinds.push_back({batch, 0, cache, 0});
  // rows in a region, copied by helpers: all of the cache and small, so that rows leave while they wait to be copied; half of it; all, by the worker itself
  for (const int threads : {1, 4}) kinds.push_back({8, threads, size_t(1) << 20, size_t(1) << 20}), kinds.push_back({1, threads, size_t(6) << 20, size_t(3) << 20});
  kinds.push_back({8, 4, size_t(128) << 20, size_t(128) << 20}), kinds.push_back({8, 0, size_t(128) << 20, size_t(128) << 20});
  for (const auto& [batch, threads, cache, region] : kinds) {
      std::vector<uint8_t> reg(region);
      StoreConfig c;
      c.rank = kRank, c.shard[0] = file[0], c.shard[1] = file[1], c.cache_bytes = cache, c.read_batch = batch;
      c.display_region = region ? reg.data() : nullptr, c.display_bytes = region, c.copy_threads = threads;
      Store st(c, m);
      char what[240];
      for (const uint32_t span : {uint32_t(kRows), 3000u}) {
        for (const int n : {1, 7, 255, 256, 257, 1000, 4096, 16384})
          for (int l = 0; l < kLayers; ++l) {
            auto a = make(sp, l, n, span);
            st.submit(a->r), Store::wait(a->r);
            std::snprintf(what, sizeof what, "batch %d, cache %zu MiB (%zu in a region, %d helpers), %d positions of table %d, %u rows: every record", batch, cache >> 20, region >> 20, threads, n, l, span);
            check(wrong(sp, *a) == 0, what);
            if (n == 4096 && span == uint32_t(kRows)) check(wrong(sp, *a, 1) > 1000, "control: the next record's row is told from a record's own");
          }
        // two prompts' passes of both tables, and steps behind them
        std::vector<std::unique_ptr<Ask>> big, step;
        for (int i = 0; i < 2; ++i)
          for (int l = 0; l < kLayers; ++l) big.push_back(make(sp, l, 16384 - 100 * i, span));
        for (int i = 0; i < 60; ++i) step.push_back(make(sp, i & 1, 1 + int(rnd() % 40), span));
        for (auto& a : big) st.submit(a->r);
        size_t bad = 0, early = 0;
        for (auto& a : step) st.submit(a->r), Store::wait(a->r), bad += wrong(sp, *a), early += big.back()->done.load() == 0;
        for (auto& a : big) Store::wait(a->r), bad += wrong(sp, *a);
        std::snprintf(what, sizeof what, "batch %d, cache %zu MiB (%zu in a region, %d helpers), %u rows: four passes with 60 steps behind them: every record", batch, cache >> 20, region >> 20, threads, span);
        check(bad == 0, what);
        if (!cache && span == uint32_t(kRows)) check(early == step.size(), "every step's rows are there before the passes' are");
      }
      const StoreStats s = st.stats();
      check(s.lookups == s.hits + s.joined + s.reads, "a cell is found in the cache, joins a read, or is read");
    }
  {  // a prompt nearly all in the cache: few reads, far apart in its cells. They are rounded up once, at its end
    StoreConfig c;
    c.rank = kRank, c.shard[0] = file[0], c.shard[1] = file[1], c.cache_bytes = size_t(128) << 20, c.read_batch = 8;
    Store st(c, m);
    const uint32_t lo = uint32_t(sp.lo[0][kRank]), half = uint32_t(kRows / kWorld / 2);
    auto a = make(sp, 0, 16384, uint32_t(kRows));
    for (uint32_t& row : a->ids)
      if (row >= lo + half && row < lo + 2 * half) row -= half;  // of this rank's rows the lower half
    st.submit(a->r), Store::wait(a->r);
    for (int i = 0; i < 40; ++i) {
      uint32_t* row = &a->ids[size_t(i) * 400 * kLayers * kCols];
      while (sp.owner(0, *row) != kRank) ++row;
      *row += half;  // rows of the upper half: not in the cache
    }
    std::fill(a->out.begin(), a->out.end(), uint8_t(0xEE)), a->done = 0;
    const StoreStats s0 = st.stats();
    st.submit(a->r), Store::wait(a->r);
    const StoreStats s1 = st.stats();
    char what[240];
    std::snprintf(what, sizeof what, "a warm prompt's %llu reads are rounded up with %llu discarded ones, at most 7", (unsigned long long)(s1.reads - s0.reads),
                  (unsigned long long)(s1.pad_reads - s0.pad_reads));
    check(s1.reads - s0.reads >= 30 && s1.pad_reads - s0.pad_reads <= 7, what);
    check(wrong(sp, *a) == 0, "every record of the warm prompt");
  }
  for (const std::string& f : file) unlink(f.c_str());
  std::printf("engram_store_test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
