// The Engram row store: one worker thread per store owns an io_uring, a hot-row cache and the
// bookkeeping of reads in flight. The control thread hands it Requests through a ring; the worker
// resolves each owned cell from the cache, by joining a read already in flight, or by a new
// O_DIRECT read of the smallest 512-byte-aligned window around the record.
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "common/check.h"
#include "common/nap.h"
#include "engram/copier.h"
#include "engram/cache.h"
#include "engram/rowcache.h"
#include "engram/engram.h"
#include "engram/uring.h"
#include "weights/safetensors.h"

namespace engram {

namespace {

constexpr uint32_t kNone = kNoSlot;
constexpr unsigned kWin = 1024;  // the largest aligned window around a record of <= 264 bytes
constexpr uint64_t kShardMagic = 0x31344E4531565344ull;
constexpr uint64_t kDiscard = uint64_t(1) << 63;  // user_data of reads whose data is not wanted:
constexpr uint64_t kKeepAlive = kDiscard | 1;       //   keeping the SSD awake
constexpr uint64_t kPad = kDiscard | 2;             //   rounding a batch up to read_batch

inline uint64_t key_of(int layer, uint32_t row) { return (uint64_t(layer) << 32) | row; }
inline uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

struct Store::Impl {
  StoreConfig cfg;
  Split sp;
  int64_t table_rows[kLayers];

  // where a layer's rows are read from
  struct Src {
    int file = -1, sfile = -1;  // registered file indices (sfile: the scale's file, Checkpoint only)
    uint64_t base = 0, sbase = 0;
    uint64_t lo = 0, hi = 0;  // rows this source holds
  } src[kLayers];
  std::vector<int> fds;
  bool two_part = false;

  std::unique_ptr<Uring> ring;
  int qd = 0;
  uint8_t* bounce = nullptr;  // qd slots x 2 parts x kWin, then one kWin for keep-alive reads
  size_t bounce_bytes = 0;
  uint64_t last_io = 0;       // when the last read was issued
  bool ka_inflight = false;
  uint32_t unseen = 0;        // reads submitted whose completions have not been reaped
  bool pad_due = false;       // reads went out and were not rounded up yet (issue)
  uint64_t ka_rnd = 0x9E3779B97F4A7C15ull;

  struct Slot {
    uint32_t miss = kNone;
    uint8_t parts_left = 0;
    uint16_t rec_off[2] = {0, 0};
    uint16_t need[2] = {0, 0};  // bytes the read must return (a window may run past the end of the file)
  };
  std::vector<Slot> slots;
  std::vector<uint32_t> free_slots;

  struct Miss {
    uint64_t key = kNoKey;
    uint32_t waiters = kNone;  // head of the waiter list
    uint32_t next = kNone, prev = kNone;  // its place in the line it waits in
    int8_t line = -1;          // that line; -1: being read
    bool early = false;        // made by early_pass
  };
  std::vector<Miss> misses;
  std::vector<uint32_t> free_misses;
  // Misses not yet read, in three lines: a decode step's first (requests of at most kSmall positions), then a
  // prompt's, and the rows wanted soon. A prompt's request also leaves kKeep misses and waiters free, so that a step's lookups never wait for the tens of thousands of a prompt's pass.
  struct Line { uint32_t head = kNone, tail = kNone; };
  Line pend[3];
  uint32_t n_pend[3] = {0, 0, 0};  // misses in each line
  void line_push(int l, uint32_t mi) {
    Miss& m = misses[mi];
    m.line = int8_t(l), m.next = kNone, m.prev = pend[l].tail;
    (m.prev == kNone ? pend[l].head : misses[m.prev].next) = mi;
    pend[l].tail = mi;
    n_pend[l]++;
  }
  void line_take(uint32_t mi) {
    Miss& m = misses[mi];
    (m.prev == kNone ? pend[m.line].head : misses[m.prev].next) = m.next;
    (m.next == kNone ? pend[m.line].tail : misses[m.next].prev) = m.prev;
    n_pend[m.line]--;
    m.line = -1, m.next = m.prev = kNone;
  }
  static constexpr int kSmall = 256;
  static constexpr size_t kKeep = 8192;
  // A prompt's request is resolved a slice a pass of the loop:
  // until kAhead misses wait for a read or kSlice cells are
  // done, by the rows' places in the table, one of each of
  // kStrata parts in turn: the reads are spread over the whole
  // table, and a step's lookups wait for a slice, not for the
  // whole pass.
  static constexpr uint32_t kAhead = 512, kSlice = 96, kFetch = 16;  // kFetch: cells ahead whose keys are loaded, and twice that whose table lines are
  static constexpr int kPromptRows = 16384;                          // the most positions a request of the engine has
  static constexpr uint32_t kStrata = 8192;
  static constexpr int kPlaceShift = 14;                             // rows of one place: 16,384, 4.1 MiB
  struct Cell { uint32_t row, k; };                                  // a row this rank owns, and its record's index in the request's output
  std::vector<Cell> cells, sorted;                                   // of the prompt's request being resolved: as asked, and by place
  std::vector<uint32_t> place;                                       // the counting sort's counters
  uint32_t n_cells = 0;
  SlotTable inflight;  // key -> miss
  uint32_t n_inflight_reads = 0;

  struct Waiter {
    uint8_t* dest;
    uint32_t req;
    uint32_t next;
  };
  std::vector<Waiter> waiters;
  std::vector<uint32_t> free_waiters;

  RowCache cache;
  Copier copier;  // a prompt's rows from the cache's display slots

  // requests: a single-producer ring; the worker scans them in order and they complete in any order
  static constexpr uint32_t kQ = 256;
  struct Active {
    Request r;
    int p = 0, c = 0;
    uint32_t k = 0, pending = 0;
    bool scanned = false, complete = false, sorted = false;
    std::atomic<bool> dropped{false};
    uint32_t found = 0, joined = 0, read = 0;  // its cells
    uint64_t t_ask = 0, t_scan = 0;
  };
  Active q[kQ];
  std::atomic<uint32_t> q_tail{0}, q_head{0};
  uint32_t q_scan = 0;  // worker: next request to scan

  std::atomic<uint32_t> futex_word{0};
  std::atomic<bool> sleeping{false}, stop{false};
  std::atomic<int> clear_state{0};
  // a live resize: the control thread posts a target and a request, the worker works through it a slice a pass
  enum : int { kRzIdle, kRzReq, kRzRun, kRzDone, kRzFailed };
  std::atomic<int> rz_state{kRzIdle};
  std::atomic<uint64_t> rz_target{0}, rz_slots{0}, rz_block{0}, rz_rss0{0}, rz_rss1{0}, rz_huge1{0}, rz_ms{0};
  uint64_t rz_t0 = 0;
#ifdef DSGB10_TEST_FAULTS
  // DSGB10_ENGRAM_BREAK=<layer>:<row>: that row has its first byte flipped in what the request receives, whether the row came
  // from the cache or from the disk (a test build's control: every rank serves the same value, whatever its cache holds, so the
  // ranks' states stay equal and the output differs); <layer>:all: every row of that layer (a control that needs no knowledge
  // of which rows a prompt reads)
  uint64_t break_key = kNoKey;
  int break_layer = -1;
  bool break_logged = false;
  void read_break() {
    const char* e = std::getenv("DSGB10_ENGRAM_BREAK");
    int l = 0;
    unsigned long r = 0;
    char all[4] = {};
    if (e && std::sscanf(e, "%d:%3s", &l, all) == 2 && std::strcmp(all, "all") == 0) break_layer = l;
    else if (e && std::sscanf(e, "%d:%lu", &l, &r) == 2) break_key = key_of(l, uint32_t(r));
  }
  bool broken(uint64_t key) const { return key == break_key || (break_layer >= 0 && int(key >> 32) == break_layer); }
  void serve_break(uint64_t key, uint8_t* dest) {
    if (!broken(key)) return;
    dest[0] = break_byte(dest[0]);
    if (!break_logged) std::fprintf(stderr, "engram: test break: row %llx served with a flipped byte\n", (unsigned long long)key), break_logged = true;
  }
#endif
  std::thread worker;

  std::atomic<uint64_t> st_requests{0}, st_lookups{0}, st_hits{0}, st_joined{0}, st_reads{0}, st_bytes{0},
      st_evictions{0}, st_pads{0}, st_early{0};

  Impl(const StoreConfig& c, const HashMap& m) : cfg(c), sp(Split::of(m)) {
    for (int l = 0; l < kLayers; l++) table_rows[l] = m.num_embeddings[l];
    if (cfg.rank < -1 || cfg.rank >= kWorld) die("engram: bad rank %d", cfg.rank);
    open_sources(m);
    qd = cfg.queue_depth < 1 ? 1 : cfg.queue_depth;
    ring = std::make_unique<Uring>(unsigned(2 * qd));
    ring->register_files(fds.data(), unsigned(fds.size()));
    bounce_bytes = (size_t(qd) * 2 + 1) * kWin;
    bounce = static_cast<uint8_t*>(big_alloc(bounce_bytes));
    std::memset(bounce, 0, bounce_bytes);
    iovec iov{bounce, bounce_bytes};
    ring->register_buffers(&iov, 1);
    slots.resize(qd);
    for (int i = qd - 1; i >= 0; i--) free_slots.push_back(uint32_t(i));
    const size_t max_miss = size_t(1) << 17, max_wait = size_t(1) << 19;
    misses.resize(max_miss);
    for (size_t i = max_miss; i-- > 0;) free_misses.push_back(uint32_t(i));
    inflight.init(max_miss * 2);
    waiters.resize(max_wait);
    for (size_t i = max_wait; i-- > 0;) free_waiters.push_back(uint32_t(i));
    cells.resize(size_t(kPromptRows) * kCols), sorted.resize(size_t(kPromptRows) * kCols);
    uint64_t rows = 0;
    for (const Src& x : src) rows = std::max(rows, x.hi - x.lo);
    place.resize(size_t(rows >> kPlaceShift) + 2);
    if (cfg.cache_max_bytes) {
      if (!cache.init_growable(cfg.cache_max_bytes, cfg.display_region, cfg.display_bytes))
        die("engram: cannot reserve address space for a cache of %zu MiB", cfg.cache_max_bytes >> 20);
    } else {
      cache.init(cfg.cache_bytes, cfg.display_region, cfg.display_bytes);
    }
#ifdef DSGB10_TEST_FAULTS
    read_break();
#endif
    copier.start(cfg.display_region, cache.split, kRowBytes, cfg.copy_threads);
    worker = std::thread([this] { run(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_seq_cst);
    wake();
    worker.join();
    if (bounce) munmap(bounce, bounce_bytes);
    for (int fd : fds) close(fd);
  }

  void open_sources(const HashMap& m) {
    if (cfg.source == Source::KitShard) {
      if (cfg.rank < 0) die("engram: the kit shards hold one rank each; single-box mode reads the checkpoint");
      for (int l = 0; l < kLayers; l++) {
        const int fd = open(cfg.shard[l].c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) die("engram: open %s: %s", cfg.shard[l].c_str(), strerror(errno));
        uint64_t h[6];
        if (pread(fd, h, sizeof(h), 0) != sizeof(h)) {
          // O_DIRECT may refuse a small unaligned read; fall back to a buffered descriptor
          const int bfd = open(cfg.shard[l].c_str(), O_RDONLY);
          if (bfd < 0 || pread(bfd, h, sizeof(h), 0) != sizeof(h)) die("engram: %s: header", cfg.shard[l].c_str());
          close(bfd);
        }
        if (h[0] != kShardMagic || h[5] != uint64_t(kRowBytes) || int64_t(h[1]) != m.layer_ids[l] ||
            int64_t(h[4]) != m.num_embeddings[l])
          die("engram: %s is not the layer-%lld shard of this model", cfg.shard[l].c_str(), (long long)m.layer_ids[l]);
        if (int64_t(h[2]) != sp.lo[l][cfg.rank] || int64_t(h[3]) != sp.lo[l][cfg.rank + 1])
          die("engram: %s holds rows [%llu, %llu), rank %d owns [%lld, %lld)", cfg.shard[l].c_str(),
              (unsigned long long)h[2], (unsigned long long)h[3], cfg.rank, (long long)sp.lo[l][cfg.rank],
              (long long)sp.lo[l][cfg.rank + 1]);
        src[l] = {int(fds.size()), -1, 4096, 0, h[2], h[3]};
        fds.push_back(fd);
      }
    } else {
      const dsw::Checkpoint ck = dsw::Checkpoint::open(cfg.checkpoint);
      two_part = true;
      std::vector<int> shard_file(ck.shards.size(), -1);
      auto file_of = [&](int shard) {
        if (shard_file[shard] < 0) {
          const int fd = open(ck.shards[shard].c_str(), O_RDONLY | O_DIRECT);
          if (fd < 0) die("engram: open %s: %s", ck.shards[shard].c_str(), strerror(errno));
          shard_file[shard] = int(fds.size());
          fds.push_back(fd);
        }
        return shard_file[shard];
      };
      for (int l = 0; l < kLayers; l++) {
        const std::string pre = "layers." + std::to_string(m.layer_ids[l]) + ".engram.embed.";
        const dsw::SrcTensor& w = ck.at(pre + "weight");
        const dsw::SrcTensor& s = ck.at(pre + "scale");
        if (int64_t(w.shape[0]) != m.num_embeddings[l] || w.shape[1] != uint64_t(kWeightBytes) ||
            s.shape[1] != uint64_t(kRowBytes - kWeightBytes))
          die("engram: checkpoint table shapes do not match");
        src[l] = {file_of(w.shard), file_of(s.shard), w.offset, s.offset, 0, uint64_t(m.num_embeddings[l])};
      }
    }
  }

  // ---- control thread side ----
  void submit(const Request& r) {
    const uint32_t t = q_tail.load(std::memory_order_relaxed);
    while (t - q_head.load(std::memory_order_acquire) >= kQ) {
    }
    Active& a = q[t % kQ];
    a.r = r;
    a.p = a.c = 0;
    a.k = a.pending = 0;
    a.scanned = a.complete = a.sorted = false;
    a.dropped.store(false, std::memory_order_relaxed);
    a.found = a.joined = a.read = 0, a.t_scan = 0;
    if (cfg.say) a.t_ask = now_ns();
    q_tail.store(t + 1, std::memory_order_seq_cst);
    if (nap::on()) nap::signal();  // the worker may be napping on the completion ring's tail
    if (sleeping.load(std::memory_order_seq_cst)) wake();
  }
  std::atomic<uint32_t> need{0};  // requests before this one are for a piece that runs
  void needed() { need.store(q_tail.load(std::memory_order_relaxed), std::memory_order_release); }
  void drop(uint64_t seq) {
    for (uint32_t i = q_head.load(std::memory_order_acquire), t = q_tail.load(std::memory_order_relaxed); i != t; ++i)
      if (q[i % kQ].r.seq == seq) q[i % kQ].dropped.store(true, std::memory_order_release);
  }
  void wake() {
    futex_word.fetch_add(1, std::memory_order_seq_cst);
    syscall(SYS_futex, &futex_word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  // ---- any thread ----
  struct Early {
    int layer = 0;
    std::vector<uint32_t> rows;
  };
  std::mutex early_mu;
  std::deque<Early> early_q;               // under early_mu
  std::atomic<size_t> early_left{0};       // rows of the lists not gone through
  void early(int layer, std::vector<uint32_t> rows) {
    if (rows.empty()) return;
    {
      std::lock_guard<std::mutex> l(early_mu);
      if (early_left.load(std::memory_order_relaxed) + rows.size() > kEarlyMost) return;
      early_left.fetch_add(rows.size(), std::memory_order_seq_cst);
      early_q.push_back({layer, std::move(rows)});
    }
    if (nap::on()) nap::signal();
    if (sleeping.load(std::memory_order_seq_cst)) wake();
  }

  // ---- worker ----
  static constexpr uint32_t kEarlyReads = 64, kEarlyShare = 96;  // most in flight: alone, beside one ahead
  Early early_now;
  size_t early_at = 0;
  uint32_t n_early = 0;  // early misses not finished
  bool early_turn = false;
  // A request that is needed now is not complete yet
  bool hurry() const { return int32_t(need.load(std::memory_order_acquire) - q_head.load(std::memory_order_relaxed)) > 0; }
  // A slice of the rows wanted soon. True on progress.
  bool early_pass() {
    if (early_left.load(std::memory_order_acquire) == 0 || stop.load(std::memory_order_relaxed)) return false;
    if (pend[0].head != kNone || hurry() || free_misses.size() <= kKeep) return false;
    const uint32_t most = q_scan == q_tail.load(std::memory_order_acquire) && pend[1].head == kNone ? kEarlyReads : kEarlyShare;
    uint32_t n = 0;
    for (; n < 4 * kSlice && n_early < most; ++n) {
      if (early_at == early_now.rows.size()) {
        std::lock_guard<std::mutex> l(early_mu);
        if (early_q.empty()) break;
        early_now = std::move(early_q.front()), early_at = 0;
        early_q.pop_front();
      }
      const auto key = [&](size_t i) { return key_of(early_now.layer, early_now.rows[i]); };
      if (early_at + 2 * kFetch < early_now.rows.size()) cache.idx.prefetch(key(early_at + 2 * kFetch));
      if (early_at + kFetch < early_now.rows.size()) cache.idx.prefetch_slot(key(early_at + kFetch));
      const uint64_t k = key(early_at++);
      early_left.fetch_sub(1, std::memory_order_release);
      if (cache.idx.has(k) || inflight.find(k, [this](uint32_t i) { return misses[i].key; }) != kNone) continue;
      const uint32_t mi = free_misses.back();
      free_misses.pop_back();
      Miss& m = misses[mi];
      m.key = k, m.waiters = kNone, m.early = true;
      inflight.insert(k, mi);
      line_push(2, mi);
      ++n_early;
      st_early.fetch_add(1, std::memory_order_relaxed);
    }
    return n > 0;
  }

  // a dropped request's other rows are read later
  void hand_over(Active& a) {
    const Request& r = a.r;
    std::vector<uint32_t> rows;
    if (a.sorted) {
      for (; a.k < n_cells; ++a.k) rows.push_back(nth(a.k).row);
    } else {
      for (int p = 0; p < r.n_pos; ++p)
        for (int c = 0; c < kCols; ++c)
          if (const uint32_t row = r.ids[(size_t(p) * kLayers + r.layer) * kCols + c]; cfg.rank < 0 || sp.owner(r.layer, row) == cfg.rank) rows.push_back(row);
    }
    early(r.layer, std::move(rows));
  }
  uint64_t t_came = 0, t_longest = 0;  // for the log: last read in, longest gap
  void tell(const Active& a) {
    const uint64_t t = now_ns();
    std::printf("engram: rank %d: %d positions of table %d%s: %.1f ms from its asking on, the first %.1f behind others; cells found %u, joined %u, read %u; %zu rows wanted soon left; longest without a read coming %.1f ms\n", cfg.rank,
                a.r.n_pos, a.r.layer, a.dropped.load(std::memory_order_relaxed) ? " (dropped)" : "", (t - a.t_ask) / 1e6, a.t_scan > a.t_ask ? (a.t_scan - a.t_ask) / 1e6 : 0.0, a.found, a.joined, a.read,
                early_left.load(std::memory_order_relaxed), t_longest / 1e6);
    t_longest = 0;
  }
  void complete(Active& a) {
    if (cfg.say && a.r.n_pos > kSmall) tell(a);
    a.complete = true;
    st_requests.fetch_add(1, std::memory_order_relaxed);
    a.r.done->store(a.r.seq, std::memory_order_release);
  }

  // The copies the helpers have made since the last pass. True while some are out: the worker does not sleep then
  bool copied() {
    if (!copier.on() || !copier.out()) return false;
    copier.collect([this](uint32_t at) {
      Active& a = q[at % kQ];
      if (--a.pending == 0 && a.scanned) complete(a);
    });
    retire();
    return true;
  }
#ifdef DSGB10_TEST_FAULTS
  bool direct(uint64_t key) const { return broken(key); }  // its byte is flipped where the row is copied
#else
  static constexpr bool direct(uint64_t) { return false; }
#endif

  uint64_t lookups = 0, hits = 0, joined = 0;  // of the scan in progress
  // Row `key` for `dest`, of request number `at`: from the cache, or its read is asked for in line `line` (or joined). False: out of misses or waiters (`keep` stay free)
  bool take(uint32_t at, uint64_t key, uint8_t* dest, int line, size_t keep) {
    if (const uint32_t s = cache.idx.find(key); s != kNoSlot) {
      if (line == 1 && copier.on() && s < cache.split && !direct(key)) {
        if (copier.add(s, dest, at)) q[at % kQ].pending++;
      } else {
        std::memcpy(dest, cache.slot(s), kRowBytes);
      }
#ifdef DSGB10_TEST_FAULTS
      if (direct(key)) serve_break(key, dest);
#endif
      hits++, q[at % kQ].found++;
    } else {
      if (free_waiters.size() <= keep) return false;
      uint32_t mi = inflight.find(key, [this](uint32_t i) { return misses[i].key; });
      if (mi == kNone) {
        if (free_misses.size() <= keep) return false;
        mi = free_misses.back();
        free_misses.pop_back();
        Miss& m = misses[mi];
        m.key = key;
        m.waiters = kNone;
        inflight.insert(key, mi);
        line_push(line, mi);
        q[at % kQ].read++;
      } else {
        if (misses[mi].line > line) line_take(mi), line_push(line, mi);  // a step waits for it now, not only a prompt
        joined++, q[at % kQ].joined++;
      }
      const uint32_t wi = free_waiters.back();
      free_waiters.pop_back();
      waiters[wi] = {dest, at, misses[mi].waiters};
      misses[mi].waiters = wi;
      q[at % kQ].pending++;
    }
    lookups++;
    return true;
  }
  // Resolves the cells of a step's request, number `at`, until resources run out: true then. `did`: some cell was resolved.
  bool scan_one(uint32_t at, bool& did) {
    Active& a = q[at % kQ];
    const Request& r = a.r;
    for (; a.p < r.n_pos; a.p++, a.c = 0) {
      const uint32_t* ids = r.ids + (size_t(a.p) * kLayers + r.layer) * kCols;
      for (; a.c < kCols; a.c++) {
        const uint32_t row = ids[a.c];
        if (cfg.rank >= 0 && sp.owner(r.layer, row) != cfg.rank) continue;
        if (!take(at, key_of(r.layer, row), r.out + size_t(cfg.rank >= 0 ? a.k : uint32_t(a.p) * kCols + a.c) * kRowBytes, 0, 0)) return true;
        a.k++;
        did = true;
      }
    }
    a.scanned = true;
    did = true;
    if (a.pending == 0) complete(a);
    return false;
  }

  // The cells of a prompt's request, by place
  void sort_cells(const Request& r) {
    const size_t most = size_t(r.n_pos) * kCols;
    if (cells.size() < most) cells.resize(most), sorted.resize(most);  // made for kPromptRows positions at the start
    std::fill(place.begin(), place.end(), 0u);
    const uint32_t lo = uint32_t(src[r.layer].lo);
    uint32_t n = 0;
    for (int p = 0; p < r.n_pos; ++p) {
      const uint32_t* ids = r.ids + (size_t(p) * kLayers + r.layer) * kCols;
      for (int c = 0; c < kCols; ++c)
        if (cfg.rank < 0 || sp.owner(r.layer, ids[c]) == cfg.rank) cells[n] = {ids[c], n}, ++place[((ids[c] - lo) >> kPlaceShift) + 1], ++n;
    }
    for (size_t i = 1; i < place.size(); ++i) place[i] += place[i - 1];
    for (uint32_t i = 0; i < n; ++i) sorted[place[(cells[i].row - lo) >> kPlaceShift]++] = cells[i];
    n_cells = n;
  }
  // The i-th cell to resolve: the sorted cells in kStrata equal parts, one of each part in turn
  const Cell& nth(uint32_t i) const {
    const uint32_t part = n_cells / kStrata, more = n_cells % kStrata;  // the first `more` parts have one cell more
    const uint32_t round = i / kStrata, s = i % kStrata;                 // the last, short round goes over the first `more` parts
    return sorted[s * part + std::min(s, more) + round];
  }
  // The next slice of prompt request number `at`: as scan_one
  bool scan_prompt(uint32_t at, bool& did) {
    Active& a = q[at % kQ];
    const Request& r = a.r;
    if (cfg.say && !a.t_scan) a.t_scan = now_ns();
    if (a.dropped.load(std::memory_order_acquire)) {
      hand_over(a);
      if (copier.on() && copier.post()) a.pending++;
      a.scanned = did = true;
      if (a.pending == 0) complete(a);
      return false;
    }
    if (!a.sorted) sort_cells(r), a.sorted = true;  // requests are resolved one after the other: the cells are this one's until it is done
    const uint32_t end = std::min(n_cells, a.k + kSlice);
    for (; a.k < end; ++a.k) {
      if (n_pend[1] >= kAhead) return true;
      if (a.k + 2 * kFetch < n_cells) cache.idx.prefetch(key_of(r.layer, nth(a.k + 2 * kFetch).row));
      if (a.k + kFetch < n_cells) cache.idx.prefetch_slot(key_of(r.layer, nth(a.k + kFetch).row));
      const Cell& c = nth(a.k);
      if (!take(at, key_of(r.layer, c.row), r.out + size_t(c.k) * kRowBytes, 1, kKeep)) return true;
      did = true;
    }
    if (a.k < n_cells) return true;
    if (copier.on() && copier.post()) a.pending++;
    a.scanned = did = true;
    if (a.pending == 0) complete(a);
    return false;
  }

  // The small requests first, whatever waits before them; then the others in order. Returns true on progress.
  bool scan() {
    bool did = false;
    const uint32_t tail = q_tail.load(std::memory_order_acquire);
    lookups = hits = joined = 0;
    for (uint32_t i = q_scan; i != tail; ++i)
      if (Active& a = q[i % kQ]; !a.scanned && a.r.n_pos <= kSmall && scan_one(i, did)) break;
    for (; q_scan != tail; ++q_scan)
      if (const Active& a = q[q_scan % kQ]; !a.scanned && (a.r.n_pos <= kSmall ? scan_one(q_scan, did) : scan_prompt(q_scan, did))) break;
    st_lookups.fetch_add(lookups, std::memory_order_relaxed);
    st_hits.fetch_add(hits, std::memory_order_relaxed);
    st_joined.fetch_add(joined, std::memory_order_relaxed);
    retire();
    return did;
  }

  void retire() {
    uint32_t h = q_head.load(std::memory_order_relaxed);
    while (h != q_scan && q[h % kQ].complete) h++;
    q_head.store(h, std::memory_order_release);
  }

  // Starts reads for pending misses while slots are free. Returns true if any were queued.
  bool issue() {
    bool did = false;
    const bool first = hurry();
    while ((pend[0].head != kNone || pend[1].head != kNone || pend[2].head != kNone) && !free_slots.empty()) {
      const int l = pend[0].head != kNone ? 0 : pend[2].head == kNone ? 1 : pend[1].head == kNone ? 2 : first ? 1 : (early_turn = !early_turn) ? 2 : 1;
      const uint32_t mi = pend[l].head;
      line_take(mi);
      const uint32_t si = free_slots.back();
      free_slots.pop_back();
      Slot& s = slots[si];
      s.miss = mi;
      const int layer = int(misses[mi].key >> 32);
      const uint64_t row = misses[mi].key & 0xffffffffu;
      const Src& sr = src[layer];
      uint8_t* buf = bounce + size_t(si) * 2 * kWin;
      auto part = [&](int idx, int file, uint64_t off, unsigned len) {
        const uint64_t a = off & ~uint64_t(511), e = (off + len + 511) & ~uint64_t(511);
        io_uring_sqe* q = ring->sqe();
        if (!q) die("engram: submission ring full");
        ring->prep_read_fixed(q, file, buf + idx * kWin, unsigned(e - a), a, 0, (uint64_t(si) << 1) | unsigned(idx));
        unseen++, pad_due = true;
        s.rec_off[idx] = uint16_t(off - a);
        s.need[idx] = uint16_t(off - a + len);
        st_bytes.fetch_add(e - a, std::memory_order_relaxed);
      };
      if (!two_part) {
        part(0, sr.file, sr.base + (row - sr.lo) * kRowBytes, kRowBytes);
        s.parts_left = 1;
      } else {
        part(0, sr.file, sr.base + row * kWeightBytes, kWeightBytes);
        part(1, sr.sfile, sr.sbase + row * (kRowBytes - kWeightBytes), kRowBytes - kWeightBytes);
        s.parts_left = 2;
      }
      n_inflight_reads++;
      st_reads.fetch_add(1, std::memory_order_relaxed);
      did = true;
    }
    // With nothing more to issue, round the reads outstanding up to a multiple of read_batch, once, so the
    // last completion trips the SSD's interrupt threshold instead of its timer. While misses are still
    // pending, or a prompt's request is still being resolved, completions keep coming and no padding is needed.
    if (cfg.read_batch > 1 && pad_due && pend[0].head == kNone && pend[1].head == kNone && pend[2].head == kNone && q_scan == q_tail.load(std::memory_order_acquire)) {
      pad_due = false;
      while (unseen % unsigned(cfg.read_batch) && discard_read(kPad)) st_pads.fetch_add(1, std::memory_order_relaxed), did = true;
    }
    if (!did) return false;
    last_io = now_ns();
    return true;
  }

  // One 512-byte read of a random record window of layer 1's source, into a scratch window and
  // discarded on completion. Returns false if the submission ring is full.
  bool discard_read(uint64_t tag) {
    ka_rnd ^= ka_rnd << 13;
    ka_rnd ^= ka_rnd >> 7;
    ka_rnd ^= ka_rnd << 17;
    const Src& sr = src[0];
    const uint64_t rows = (sr.hi - sr.lo) - 2;  // keep the window inside the table
    const uint64_t off = two_part ? sr.base + (ka_rnd % rows) * kWeightBytes : sr.base + (ka_rnd % rows) * kRowBytes;
    io_uring_sqe* q = ring->sqe();
    if (!q) return false;
    ring->prep_read_fixed(q, sr.file, bounce + size_t(qd) * 2 * kWin, 512, off & ~uint64_t(511), 0, tag);
    unseen++;
    return true;
  }
  void keepalive() {
    if (!discard_read(kKeepAlive)) return;
    ka_inflight = true;
    last_io = now_ns();
  }

  // Handles completed reads. Returns true if any of the store's own reads completed.
  bool reap() {
    const unsigned n = ring->cq_ready();
    if (!n) return false;
    bool did = false;
    if (cfg.say) {
      const uint64_t t = now_ns();
      if (t_came) t_longest = std::max(t_longest, t - t_came);
      t_came = n_inflight_reads > n ? t : 0;
    }
    if (n > 1) {  // what finish() touches of each: the record, its miss and first waiter, the cache's table for the row that comes and the row that goes
      for (unsigned i = 0; i < n; i++) {
        const io_uring_cqe& c = ring->cqe(i);
        if (c.user_data & kDiscard) continue;
        const uint32_t si = uint32_t(c.user_data >> 1);
        const Miss& m = misses[slots[si].miss];
        load_ahead(bounce + size_t(si) * 2 * kWin + slots[si].rec_off[0]);
        cache.idx.prefetch(m.key), cache.idx.prefetch_drop(i);
        if (m.waiters == kNone) continue;
        const uint8_t* d = waiters[m.waiters].dest;
        for (unsigned k = 0; k < unsigned(kRowBytes); k += 64) __builtin_prefetch(d + k, 1);
      }
    }
    for (unsigned i = 0; i < n; i++) {
      const io_uring_cqe& c = ring->cqe(i);
      if (c.user_data & kDiscard) {
        if (c.user_data == kKeepAlive) ka_inflight = false;
        continue;
      }
      did = true;
      const uint32_t si = uint32_t(c.user_data >> 1);
      const unsigned idx = unsigned(c.user_data & 1);
      Slot& s = slots[si];
      if (c.res < int(s.need[idx])) die("engram: read returned %d, needed %u", c.res, unsigned(s.need[idx]));
      if (--s.parts_left == 0) finish(si);
    }
    ring->cq_advance(n);
    unseen -= n;
    return did;
  }

  void finish(uint32_t si) {
    Slot& s = slots[si];
    const uint8_t* buf = bounce + size_t(si) * 2 * kWin;
    uint8_t tmp[kRowBytes];
    const uint8_t* rec = buf + s.rec_off[0];
    if (two_part) {
      std::memcpy(tmp, buf + s.rec_off[0], kWeightBytes);
      std::memcpy(tmp + kWeightBytes, buf + kWin + s.rec_off[1], kRowBytes - kWeightBytes);
      rec = tmp;
    }
    Miss& m = misses[s.miss];
    bool evicted = false;
    if (const uint32_t to = cache.idx.insert(m.key, &evicted); to != kNoSlot) {
      if (to < cache.split && copier.busy(to)) copier.wait_slot(to, [this] { q[copier.request() % kQ].pending++; });  // the row that leaves is still to be copied
      std::memcpy(cache.slot(to), rec, kRowBytes);
    }
    if (evicted) st_evictions.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t wi = m.waiters; wi != kNone;) {
      const Waiter w = waiters[wi];
      std::memcpy(w.dest, rec, kRowBytes);
#ifdef DSGB10_TEST_FAULTS
      serve_break(m.key, w.dest);
#endif
      Active& a = q[w.req % kQ];
      if (--a.pending == 0 && a.scanned) complete(a);
      free_waiters.push_back(wi);
      wi = w.next;
    }
    inflight.erase(m.key, [this](uint32_t i) { return misses[i].key; });
    m.key = kNoKey;
    if (m.early) m.early = false, --n_early;
    free_misses.push_back(s.miss);
    s.miss = kNone;
    free_slots.push_back(si);
    n_inflight_reads--;
    retire();
  }

  // The worker's share of a live resize: starts a posted one, then one slice of the running one. True while it has work.
  bool resize_pass() {
    int rs = rz_state.load(std::memory_order_acquire);
    if (rs == kRzReq) {
      uint64_t rss, huge;
      cache.block().resident(&rss, &huge);
      rz_rss0.store(rss, std::memory_order_relaxed);
      rz_t0 = now_ns();
      if (!cache.resize_begin(size_t(rz_target.load(std::memory_order_relaxed)))) {
        rz_state.store(kRzFailed, std::memory_order_release);
        return false;
      }
      rz_state.store(kRzRun, std::memory_order_release);
      rs = kRzRun;
    }
    if (rs != kRzRun) return false;
    const Step st = cache.resize_step();
    if (st == Step::More) return true;
    uint64_t rss = 0, huge = 0;
    cache.block().resident(&rss, &huge);
    rz_rss1.store(rss, std::memory_order_relaxed);
    rz_huge1.store(huge, std::memory_order_relaxed);
    rz_slots.store(cache.slots(), std::memory_order_relaxed);
    rz_block.store(cache.block().committed_total(), std::memory_order_relaxed);
    rz_ms.store((now_ns() - rz_t0) / 1000000, std::memory_order_relaxed);
    rz_state.store(st == Step::Done ? kRzDone : kRzFailed, std::memory_order_release);
    return false;
  }

  void run() {
    if (cfg.cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cfg.cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    const uint64_t spin_ns = cfg.spin_us < 0 ? ~uint64_t(0) : uint64_t(cfg.spin_us) * 1000;
    const uint64_t ka_ns = uint64_t(cfg.keepalive_ms < 0 ? 0 : cfg.keepalive_ms) * 1000000;
    const bool naps = nap::on();
    uint64_t last = now_ns();
    last_io = last;
    for (;;) {
      bool did = scan();
      did |= resize_pass();
      did |= early_pass();
      if (issue()) {
        ring->submit();
        did = true;
      }
      did |= reap();
      did |= copied();
      if (did) {
        last = now_ns();
        continue;
      }
      if (stop.load(std::memory_order_relaxed)) break;
      if (clear_state.load(std::memory_order_acquire) == 1 && n_inflight_reads == 0 &&
          q_head.load(std::memory_order_relaxed) == q_tail.load(std::memory_order_acquire)) {
        cache.clear();
        clear_state.store(2, std::memory_order_release);
        continue;
      }
      const uint64_t t = now_ns();
      if (ka_ns && !ka_inflight && !n_inflight_reads && t - last_io >= ka_ns) {
        keepalive();
        ring->submit();
        continue;
      }
      if (t - last < spin_ns) {  // spin: lowest latency for the next request or completion
        if (naps) {
          if (n_inflight_reads) ring->nap();
          else nap::once(reinterpret_cast<const uint32_t*>(&q_tail), q_scan);
        }
        continue;
      }
      if (n_inflight_reads) {
        ring->submit(1);  // block until a read completes
        continue;
      }
      // idle: sleep until submit() wakes us or the next keep-alive read is due
      timespec to, *top = nullptr;
      if (ka_ns) {
        const uint64_t due = last_io + ka_ns;
        const uint64_t rem = ka_inflight || due <= t ? 1000000 : due - t;
        to = {time_t(rem / 1000000000), long(rem % 1000000000)};
        top = &to;
      }
      const uint32_t v = futex_word.load(std::memory_order_seq_cst);
      sleeping.store(true, std::memory_order_seq_cst);
      if (q_tail.load(std::memory_order_seq_cst) == q_scan && !stop.load(std::memory_order_seq_cst) &&
          clear_state.load(std::memory_order_seq_cst) != 1 && early_left.load(std::memory_order_seq_cst) == 0 &&
          (rz_state.load(std::memory_order_seq_cst) == kRzIdle || rz_state.load(std::memory_order_seq_cst) >= kRzDone))
        syscall(SYS_futex, &futex_word, FUTEX_WAIT_PRIVATE, v, top, nullptr, 0);
      sleeping.store(false, std::memory_order_seq_cst);
      // `last` stays: a request that woke us counts as work on the next pass, a timeout does not
    }
  }
};

Store::Store(const StoreConfig& cfg, const HashMap& map) : impl_(std::make_unique<Impl>(cfg, map)) {}
Store::~Store() = default;
void Store::submit(const Request& r) { impl_->submit(r); }
void Store::needed() { impl_->needed(); }
void Store::drop(uint64_t seq) { impl_->drop(seq); }
void Store::early(int layer, std::vector<uint32_t> rows) { impl_->early(layer, std::move(rows)); }
bool Store::early_idle() const { return impl_->early_left.load(std::memory_order_acquire) == 0; }
const Split& Store::split() const { return impl_->sp; }
size_t Store::cache_display_bytes() const { return impl_->cache.split * kRowBytes; }

StoreStats Store::stats() const {
  StoreStats s;
  s.requests = impl_->st_requests.load(std::memory_order_relaxed);
  s.lookups = impl_->st_lookups.load(std::memory_order_relaxed);
  s.hits = impl_->st_hits.load(std::memory_order_relaxed);
  s.joined = impl_->st_joined.load(std::memory_order_relaxed);
  s.reads = impl_->st_reads.load(std::memory_order_relaxed);
  s.read_bytes = impl_->st_bytes.load(std::memory_order_relaxed);
  s.evictions = impl_->st_evictions.load(std::memory_order_relaxed);
  s.early_reads = impl_->st_early.load(std::memory_order_relaxed);
  s.pad_reads = impl_->st_pads.load(std::memory_order_relaxed);
  return s;
}

size_t Store::cache_max_bytes() const { return impl_->cfg.cache_max_bytes; }

bool Store::resize_begin(size_t cache_bytes) {
  if (!impl_->cfg.cache_max_bytes || cache_bytes > impl_->cfg.cache_max_bytes) return false;
  const size_t slots = cache_bytes / kRowBytes;
  int idle = Impl::kRzIdle;
  if (slots == impl_->rz_slots.load(std::memory_order_relaxed) || impl_->rz_state.load(std::memory_order_acquire) != idle) return false;
  impl_->rz_target.store(slots, std::memory_order_relaxed);
  impl_->rz_state.store(Impl::kRzReq, std::memory_order_seq_cst);
  impl_->wake();
  return true;
}

Store::Resize Store::resize_state() const {
  switch (impl_->rz_state.load(std::memory_order_acquire)) {
    case Impl::kRzReq:
    case Impl::kRzRun: return Resize::Running;
    case Impl::kRzDone: return Resize::Done;
    case Impl::kRzFailed: return Resize::Failed;
    default: return Resize::Idle;
  }
}

void Store::resize_ack() {
  const int s = impl_->rz_state.load(std::memory_order_acquire);
  if (s == Impl::kRzDone || s == Impl::kRzFailed) impl_->rz_state.store(Impl::kRzIdle, std::memory_order_release);
}

Store::CacheInfo Store::cache_info() const {
  CacheInfo c;
  c.slots = impl_->rz_slots.load(std::memory_order_relaxed);
  c.block_bytes = impl_->rz_block.load(std::memory_order_relaxed);
  c.rss_before = impl_->rz_rss0.load(std::memory_order_relaxed);
  c.rss_after = impl_->rz_rss1.load(std::memory_order_relaxed);
  c.huge_after = impl_->rz_huge1.load(std::memory_order_relaxed);
  c.resize_ms = impl_->rz_ms.load(std::memory_order_relaxed);
  return c;
}

void Store::clear_cache() {
  impl_->clear_state.store(1, std::memory_order_seq_cst);
  impl_->wake();
  while (impl_->clear_state.load(std::memory_order_acquire) != 2) {
  }
  impl_->clear_state.store(0, std::memory_order_release);
}

void early_rows(Store& s, const HashMap& m, int rank, const int32_t* tokens, int first, int n) {
  int end = 0;
  while (end < first + n && tokens[end] < int64_t(m.token_map.size())) ++end;
  constexpr int kBlock = 4096;
  std::vector<uint32_t> ids(size_t(std::min(n, kBlock)) * kLayers * kCols);
  std::vector<std::vector<uint32_t>> later;
  for (int a = first; a < end; a += kBlock) {
    const int b = std::min(kBlock, end - a);
    hash_positions(m, tokens, nullptr, a, b, ids.data());
    for (int l = 0; l < kLayers; ++l) {
      std::vector<uint32_t> rows;
      for (int p = 0; p < b; ++p)
        for (int c = 0; c < kCols; ++c)
          if (const uint32_t row = ids[(size_t(p) * kLayers + l) * kCols + c]; rank < 0 || s.split().owner(l, row) == rank) rows.push_back(row);
      if (l == 0) s.early(l, std::move(rows));
      else later.push_back(std::move(rows));
    }
  }
  static_assert(kLayers == 2);
  for (auto& rows : later) s.early(1, std::move(rows));
}

}  // namespace engram
