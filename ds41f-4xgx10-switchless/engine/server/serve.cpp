// Rank 0 as a server (serve.h, docs/protocol.md).
//
// Threads: the reader takes the front-end's frames (a new connection replaces the old one, whose
// requests then count as cancelled); the writer sends HELLO / TOKENS / DONE, so the engine never
// blocks on the socket; the engine (the caller's thread) runs the requests, every model call mirrored on
// the other ranks by a command (cmd.h).
//
// Scheduling (docs/batching.md). A request's first run prefills its prompt into a session slot
// and sends its first token; then it decodes with the others, as many as there are slots, a row each
// per step (batch_loop), or alone through the speculative loop (with drafts). A request that comes while
// others decode pauses them (prefill first), if it can have a slot: a free one, one whose session no
// request uses, or, with time-slicing (--slice), the slot of the paused request whose turn comes last.
// While more requests decode than there are slots, they take turns: by the turn rule (turns.h) the request
// longest without a token decodes first, a turn is a number of steps (the same for every entry) from the one
// bound --wait-bound-ms and the measured step time, and a seat that frees is refilled when that pays; with
// --slice N (a test control) turns of N tokens, a request out of its prompt or paused first in line. With one
// slot, one request decodes at a time, and a new one pauses it.
//
// Sessions. Each slot's working state (window rings, compressor carries, compressed caches) belongs to
// one session, live there. Every other kept session lives in the store (state.cu): its compressed
// caches by pages, an end snapshot (the whole ring and the carries at its last position) and window
// snapshots (the ring's last 128 positions) at the end of its last prompt and every snap_every positions,
// thinned further back (win_snaps.h). A request continues from the longest common prefix p of the session's history and its prompt
// (at most n - 1: the last prompt position runs again for its logits), restarting at the largest
// position q <= p from which the state can be rebuilt exactly:
//   - live: the working ring still holds q - 127 .. q - 1 when q >= E - 128 (E: the history's end),
//     and a ratio-2 entry completing at an odd q finds q - 1's projection in the carry when q - 1 >= E - 16;
//   - the end snapshot: the same about its position;
//   - a window snapshot at s: q = s (s even) or s - 1 (no carry is kept with it, so q is even);
//   - otherwise q = 0.
// The compressed caches are per position and append-only: entries below q are kept as they are (in the
// working buffers, or loaded from the store's pages); entries from q on are rewritten as the prefill
// passes them, and no row reads an entry beyond its own position.
// The ring's entries are exact for positions [max(lo, w - 256), end) and the carries' for [max(clo,
// w - 16), end): lo is where the state's lineage begins (a restored snapshot's first position), w past
// the last position anything wrote (a queued step, rejected drafts, the draft module's block keys).
// The draft module's windows (DSpark) follow the ring: every snapshot and restart carries them.
//
// CED (ServeOptions::ced, docs/ced.md): a turn of at least 128 new positions (n - q >= 128) runs the
// encoder over them and replays the decoder over [n - 128, n) from fresh rings, so it needs only the
// encoder's state at q; a shorter one runs every layer (an exact continuation) and needs the decoder
// layers' rings too. Those are not valid everywhere: window snapshots taken inside a CED prefill hold
// the encoder's rings only (Session::enc_snaps), and the live rings are valid from dec_lo on (from the
// replay's first position after a CED turn; nowhere after a cancelled one). The draft module's windows
// are the decoder's: the replay seeds them, and the encoder's snapshots hold none.
//
// Kept sessions (docs/engine.md): a planned stop moves the sessions to the disk tier and every rank
// indexes its file (state.cu); this server writes their histories beside it (keep). The next start
// whose store reused those files reads them back in (load_kept), and the front-end's session ids find
// their sessions as before the stop.
#include "dspark/dspark.h"
#include "server/serve.h"
#include "server/admission_ops.h"
#include "server/kept_end.h"
#include "server/lcp_memo.h"
#include "server/hist_vec.h"
#include "server/bounds.h"
#include "server/cancel.h"
#include "server/img_hold.h"
#include "server/img_room.h"
#include "server/img_twin.h"
#include "server/reclaim.h"
#include "server/rows_loan.h"
#include "server/split_pace.h"
#include "server/ctl_word.h"
#include "server/turns.h"
#include "server/tier_note.h"
#include "server/wait_note.h"
#include "server/win_snaps.h"
#include "server/fork_places.h"
#include "model/cache_versions.h"
#include "model/disk_want.h"
#include "server/zone_part.h"
#include "server/resend.h"
#include "server/restart_plan.h"
#include "server/pmirror.h"
#include "server/vit_sched.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_profiler_api.h>

#include "common/check.h"
#include "common/heap.h"
#include "model/copy.h"
#include "model/lend.h"
#include "server/lend_pace.h"
#include "server/settings.h"
#include "model/nvtx.h"
#include "model/pool_rules.h"
#include "common/frontend_protocol.h"
#include "common/keepfile.h"
#include "server/ids_mem.h"
#include "server/alt_map.h"
#include "server/frames.h"
#include "server/held.h"
#include "server/lease.h"
#include "server/lease_table.h"
#include "server/memlimit_client.h"
#include "server/mem_watch.h"
#include "server/pixels.h"
#include "server/pull.h"
#include "vision/vit_rank.h"
#include "server/prefix.h"
#include "server/refusal.h"

namespace srv {
namespace {

// A whole frame's image rows plus room for a 1M-token prompt and framing; matches frontend/src/protocol.rs. A whole frame carries at most
// kMaxFrameImages images; a pulled request's images (up to kMaxImages) come one a kPixels frame, far under it.
constexpr uint32_t kMaxFrame = fe::kMaxFrameImages * fe::kMaxImageRows * fe::kImageDim * 2u + (8u << 20);
static_assert(uint64_t(fe::kMaxFrameImages) * fe::kMaxImageRows * fe::kImageDim * 2u + (8u << 20) < (uint64_t(1) << 32), "kMaxFrame is a u32");
// the smallest command budget that takes an end marker whole is the largest number of blocks its image can have, which the start table's imager buffers are sized for
static_assert(uint64_t(splitpace::kEndUnits) * model::rules::kImageBlockBytes == model::rules::kEndImageBlockBytes, "an end marker costs a budget its blocks");
constexpr int kIoCpu = 12;

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_cancels{0};  // CANCELs and closed connections so far
bool g_prof = false;  // rank 0 opened nsys's capture range (--profile-from-req)
void on_signal(int) { g_stop = true; }

bool read_all(int fd, void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  while (n > 0) {
    const ssize_t r = read(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

bool write_all(int fd, const void* p, size_t n) {
  auto* b = static_cast<const char*>(p);
  while (n > 0) {
    const ssize_t r = write(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

uint64_t us(double s) { return s > 0 ? uint64_t(s * 1e6) : 0; }

double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// One front-end connection. Once it is closed or replaced its requests count as cancelled and frames
// for it are dropped; the descriptor closes with the last reference.
struct Conn {
  const int fd;
  std::atomic<bool> dead{false};
  std::atomic<uint32_t> version{fe::kVersion};  // what its HELLO said (fe::kVersionPrefix: the prefix frames); fe::kVersion until it says
  std::mutex mu;
  cancel::Set reqs;  // the requests in flight and the CANCELs received for them (ids are per connection; under mu)
  bounds::OutQueue outq;  // the bytes queued for the writer; past bounds::kOutCap the connection is dropped (Io::send)
  aheadtext::Box texts;   // the texts written ahead for its requests (under mu)
  pull::Slots pulls;      // the images its pulling requests were asked for (kPull) and the kPixels frames that came (pull.h)
  explicit Conn(int f) : fd(f) {}
  ~Conn() { close(fd); }
  void kill() {
    if (!dead.exchange(true)) ++g_cancels, shutdown(fd, SHUT_RDWR);
  }
};
using ConnP = std::shared_ptr<Conn>;

struct Request {
  ConnP conn;
  fe::SubmitHeader h{};
  std::vector<int32_t> stop, prompt;
  // kFlagPrefix: `prompt` is the suffix until admit builds the whole prompt from the conversation's history (built); the epoch and
  // the count the frame named are used once
  uint64_t epoch = 0;
  uint32_t n_prefix = 0;
  bool built = true;
  mutable uint64_t alike_of = 0;  // fork_places.h: read's id + 1, ids alike
  mutable int alike = 0;
  // positions of the whole prompt, built or not
  size_t len() const { return prompt.size() + (built ? 0 : n_prefix); }
  double t_recv = 0;
  // vision (fe::kFlagImages): the image spans and their rows, bf16 [sum rows][kImageDim]; empty for text
  std::vector<fe::ImageSpan> spans;
  std::vector<uint16_t> img;
  mutable lcpmemo::Memo lcp;  // its common prefix with its session's history, asked on every pass of a wait (restore_ask)
  // vision (fe::kFlagPixels): the frame's payload, held until the request ends (the images' bytes at px.off); `refuse`: why a
  // well-formed pixel frame is answered and not run (empty: nothing wrong with the frame)
  pixels::Parsed px;
  std::vector<char> pix;
  std::string refuse;
  // vision: `pixel` the request's images are pixels the engine encodes (a well-formed fe::kFlagPixels frame, whole or pulled); `pulling`
  // its images are not in the frame: each is asked for (kPull) when the read is about to encode it, and comes in a kPixels frame
  // (pull.h); `pix` stays empty
  bool pixel = false, pulling = false;
  // admission found that its read reaches an image, or could not tell: it asks for the encoder's work areas (false: it reaches none and asks for none)
  bool needs_areas = true;
  bool must_encode = false;  // its begin found that its read reaches an image: it asks for the areas at every admission, whatever admission tells
  // what the request waits for while it waits for memory (wait_note.h); kept through every queue and into its flight. Mutable: done(),
  // which takes the request as it is, ends the wait of one that is cancelled or refused
  mutable waitnote::Rec wait;
};

struct Event {
  bool release = false;
  uint64_t session = 0;  // release
  Request rq;            // submit
};

// A frame: header, fixed struct, then arrays.
struct Frame {
  std::vector<char> buf;
  explicit Frame(uint16_t type) : buf(sizeof(fe::FrameHeader)) {
    const fe::FrameHeader h{0, type, 0};
    std::memcpy(buf.data(), &h, sizeof h);
  }
  template <class T>
  Frame& add(const T* p, size_t n = 1) {
    const char* c = reinterpret_cast<const char*>(p);
    buf.insert(buf.end(), c, c + n * sizeof(T));
    return *this;
  }
  std::vector<char> take() {
    const uint32_t size = uint32_t(buf.size() - sizeof(fe::FrameHeader));
    std::memcpy(buf.data(), &size, sizeof size);
    return std::move(buf);
  }
};

class Io {
 public:
  Io(const std::string& path, std::vector<char> hello, uint64_t frame_cap, uint64_t max_image_rows, const frames::LeaseCaps& lease_caps = {},
     earlyrows::Sender* early = nullptr)
      : path_(path), hello_(std::move(hello)), frame_cap_(frame_cap), max_image_rows_(max_image_rows), lease_caps_(lease_caps), early_(early) {
    lfd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (lfd_ < 0 || path.size() >= sizeof addr.sun_path) die("serve: cannot make the socket %s", path.c_str());
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    unlink(path.c_str());
    const mode_t old = umask(0177);  // the socket is created 0600
    const int rc = bind(lfd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
    umask(old);
    if (rc != 0 || listen(lfd_, 4) != 0) die("serve: cannot listen on %s: %s", path.c_str(), std::strerror(errno));
    chmod(path.c_str(), 0600);
    rd_ = std::thread([this] {
      pin_self(kIoCpu);
      reader();
    });
    wr_ = std::thread([this] {
      pin_self(kIoCpu);
      writer();
    });
  }
  ~Io() {
    stop_ = true;
    wcv_.notify_all();
    rd_.join();
    wr_.join();
    close(lfd_);
    unlink(path_.c_str());
  }
  bool pop(Event& e, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    const bool got = cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return !ev_.empty() || woken_; });
    woken_ = false;
    if (!got || ev_.empty() || config_pending()) return false;  // the settings that came before a request are in force before it is taken
    e = std::move(ev_.front());
    ev_.pop_front();
    return true;
  }
  // A pulled image came, or a pulling request's error (pull.h): the loop's wait for an event ends at once (pop returns false with no
  // event), so a read whose pixels were pending goes on without sleeping out its slice. Only a pulling request's frames call it.
  void wake() {
    {
      std::lock_guard<std::mutex> l(mu_);
      woken_ = true;
    }
    cv_.notify_one();
  }
  // a SUBMIT waits to be taken (time-slicing pauses the decode in flight for it)
  bool submit_waiting() {
    std::lock_guard<std::mutex> l(mu_);
    for (const Event& e : ev_)
      if (!e.release && !e.rq.conn->dead) return true;
    return false;
  }
  // f(rq) per SUBMIT not taken. Main loop only: f runs unlocked.
  template <class F>
  void each_submit(F&& f) {
    std::vector<const Request*> there;
    {
      std::lock_guard<std::mutex> l(mu_);
      for (const Event& e : ev_)
        if (!e.release && !e.rq.conn->dead) there.push_back(&e.rq);
    }
    for (const Request* r : there) f(*r);
  }
  // STATS asks, answered by the main loop
  lendpace::StatsAsks<ConnP>& stats_asks() { return stats_asks_; }
  // The CONFIG frames since the main loop last took one, as one (each field as the latest frame that sets it), once
  bool config_pending() {  // a CONFIG frame is waiting for the main loop
    std::lock_guard<std::mutex> l(cmu_);
    return cfg_new_;
  }
  bool take_config(fe::Config& c) {
    std::lock_guard<std::mutex> l(cmu_);
    if (!cfg_new_) return false;
    c = cfg_, cfg_new_ = false;
    return true;
  }
  // The E granted to lease (c, req) as the reader may read it (the server writes it on each grant, read end and close: its own lock)
  void set_granted_e(const ConnP& c, uint64_t req, uint64_t e) {
    std::lock_guard<std::mutex> l(lmu_);
    if (e) granted_e_[std::make_pair(c.get(), req)] = e;
    else granted_e_.erase(std::make_pair(c.get(), req));
  }
  uint64_t granted_e(const ConnP& c, uint64_t req) {
    std::lock_guard<std::mutex> l(lmu_);
    const auto it = granted_e_.find(std::make_pair(c.get(), req));
    return it == granted_e_.end() ? 0 : it->second;
  }
  // The kStage and kReconcile frames read since the last call, in order, each with its connection (the server's lease table answers
  // them: lease_table.h)
  struct LeaseEv {
    ConnP c;
    bool reconcile = false;
    fe::Stage st{};
    std::vector<uint64_t> reqs;
  };
  // the kStage frames read and not taken yet (lease_due_now looks at them: a growth the store can grant now pauses a decoding run);
  // stages_n_ lets it skip the copy when there are none
  std::vector<fe::Stage> stages_waiting(std::vector<ConnP>* conns) {
    std::vector<fe::Stage> v;
    if (stages_n_.load(std::memory_order_relaxed) == 0) return v;
    std::lock_guard<std::mutex> l(cmu_);
    for (const LeaseEv& e : stages_)
      if (!e.reconcile) v.push_back(e.st), conns->push_back(e.c);
    return v;
  }
  // the sessions the server holds (kHeld at each protocol-9 connect): the server publishes, the reader waits for the first list
  held::List& held_list() { return held_list_; }
  bool stages_waiting() const { return stages_n_.load(std::memory_order_relaxed) > 0; }
  std::vector<LeaseEv> take_stages() {
    std::lock_guard<std::mutex> l(cmu_);
    std::vector<LeaseEv> v;
    v.swap(stages_);
    stages_n_.store(0, std::memory_order_relaxed);
    return v;
  }

  // Queues a frame for c's writer. A connection whose queue passes bounds::kOutCap (its reader stopped) is dropped.
  void send(const ConnP& c, std::vector<char> f) {
    if (c->dead) return;
    if (!c->outq.add(f.size())) {
      std::printf("serve: front-end dropped: %zu MiB of frames waiting for it\n", c->outq.queued() >> 20);
      c->kill();
      return;
    }
    {
      std::lock_guard<std::mutex> l(wmu_);
      out_.emplace_back(c, std::move(f));
    }
    wcv_.notify_one();
  }
  static bool cancelled(const Request& r) {
    if (r.conn->dead || g_stop) return true;  // a stopping server ends the request in flight
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->reqs.cancelled(r.h.req_id);
  }
  // the server's stop ends r, not its client or its front-end going away
  static bool stopping(const Request& r) {
    if (!g_stop || r.conn->dead) return false;
    std::lock_guard<std::mutex> l(r.conn->mu);
    return !r.conn->reqs.cancelled(r.h.req_id);
  }
  // r's request is over: its id leaves the connection's live set and its cancel mark with it, and its pulled images' slots go (a kPixels
  // frame for it is dropped from here on)
  static void forget(const Request& r) {
    {
      std::lock_guard<std::mutex> l(r.conn->mu);
      r.conn->reqs.forget(r.h.req_id);
      r.conn->texts.forget(r.h.req_id);
    }
    if (r.pulling) r.conn->pulls.drop(r.h.req_id);
  }
  // the text that came for r since the last look
  aheadtext::TextP take_text(const Request& r, uint64_t* seen) {
    const uint64_t n = texts_n_.load(std::memory_order_acquire);
    if (n == *seen) return nullptr;
    *seen = n;
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->texts.take(r.h.req_id);
  }
  // Asks r's front-end for image i of r (kPull; r pulls, so its connection is of fe::kVersionPull). False: its connection is gone.
  bool pull_image(const Request& r, uint32_t i) {
    if (r.conn->dead) return false;
    std::vector<char> f = frames::pull_frame(r.conn->version, r.h.req_id, i);
    if (f.empty()) return false;
    send(r.conn, std::move(f));
    return true;
  }

 private:
  void push(Event&& e) {
    {
      std::lock_guard<std::mutex> l(mu_);
      ev_.push_back(std::move(e));
    }
    cv_.notify_one();
  }

  // A frame larger than --frame-stage-mib is not read into memory: a SUBMIT's request id is read, the rest of the frame's bytes are
  // skipped through a small buffer, and the request ends with DONE kTooLarge naming the limit; any other frame is skipped. The
  // socket stays up: the next frame is read as usual. false only when the skip cannot be read (the connection went).
  bool too_large(const ConnP& c, const fe::FrameHeader& h) {
    uint64_t req = 0;
    uint64_t left = h.size;
    const bool submit = h.type == fe::kSubmit && left >= sizeof req;
    fe::PixelsHeader px{};
    const bool image = h.type == fe::kPixels && frames::has_pull(c->version) && left >= sizeof px;  // a pulled image: its request's error
    if (submit) {
      if (!read_all(c->fd, &req, sizeof req)) return false;
      left -= sizeof req;
    } else if (image) {
      if (!read_all(c->fd, &px, sizeof px)) return false;
      left -= sizeof px;
    }
    std::vector<char> skip(64 << 10);
    while (left > 0) {
      const size_t n = (size_t)std::min<uint64_t>(left, skip.size());
      if (!read_all(c->fd, skip.data(), n)) return false;
      left -= n;
    }
    char why[160];
    std::snprintf(why, sizeof why, "the request is %llu MiB, over the %llu MiB the engine reads in one frame (--frame-stage-mib)",
                  (unsigned long long)(h.size >> 20), (unsigned long long)(frame_cap_ >> 20));
    std::printf("serve: %s frame of %llu bytes not read: %s\n", submit ? "request" : image ? "an image's" : "a", (unsigned long long)h.size, why);
    if (image && c->pulls.fail(px.req_id, std::string("image ") + std::to_string(uint64_t(px.image) + 1) + ": " + why)) wake();
    if (submit) {
      fe::DoneHeader d{};
      d.req_id = req;
      d.reason = fe::kTooLarge;
      d.error_len = (uint32_t)std::strlen(why);
      send(c, Frame(fe::kDone).add(&d).add(why, d.error_len).take());
    }
    return true;
  }

  // A SUBMIT the reader does not read (its head read): the rest skipped, the request ended with DONE kTooLarge naming the bound
  bool refuse_unread(const ConnP& c, const fe::FrameHeader& h, uint64_t req, bool whole_pixels) {
    uint64_t left = h.size - sizeof(fe::SubmitHeader);
    std::vector<char> skip(64 << 10);
    while (left > 0) {
      const size_t n = (size_t)std::min<uint64_t>(left, skip.size());
      if (!read_all(c->fd, skip.data(), n)) return false;
      left -= n;
    }
    char why[200];
    if (whole_pixels)
      std::snprintf(why, sizeof why, "the request's frame is %llu MiB, over what its image memory lease holds for it (%llu MiB of E, twice the frame)",
                    (unsigned long long)(h.size >> 20), (unsigned long long)(granted_e(c, req) >> 20));
    else
      std::snprintf(why, sizeof why, "the request's frame is %llu MiB, over the %llu MiB a request with no image memory lease may be",
                    (unsigned long long)(h.size >> 20), (unsigned long long)(lease_caps_.text_frame_max_bytes >> 20));
    std::printf("serve: request %llu not read: %s\n", (unsigned long long)req, why);
    fe::DoneHeader d{};
    d.req_id = req;
    d.reason = fe::kTooLarge;
    d.error_len = (uint32_t)std::strlen(why);
    send(c, Frame(fe::kDone).add(&d).add(why, d.error_len).take());
    return true;
  }

  // One frame from c: false when the connection is to be closed.
  bool frame(const ConnP& c) {
    fe::FrameHeader h;
    if (!read_all(c->fd, &h, sizeof h) || h.size > kMaxFrame) return false;
    if (frame_cap_ && h.size > frame_cap_) return too_large(c, h);
    // a frame's head is judged before any buffer of its size is taken: with leases (protocol 9)
    // the reader never waits for memory: a SUBMIT's head is read first, and a whole-frame pixel SUBMIT over half its lease's E, or any
    // other over the text bound, is refused with DONE and never read past it; a kPixels frame is read whole only when its image is asked
    // for and not here yet, at the length asked (else skipped through a small buffer)
    char head[sizeof(fe::SubmitHeader) > sizeof(fe::PixelsHeader) ? sizeof(fe::SubmitHeader) : sizeof(fe::PixelsHeader)];
    size_t got = 0;
    if (lease_caps_.text_frame_max_bytes && h.type == fe::kSubmit && h.size >= sizeof(fe::SubmitHeader)) {
      fe::SubmitHeader sh{};
      if (!read_all(c->fd, &sh, sizeof sh)) return false;
      std::memcpy(head, &sh, sizeof sh), got = sizeof sh;
      const bool pixels = (sh.flags & fe::kFlagPixels) != 0, pulling = (sh.flags & fe::kFlagPixelsPull) != 0;
      if (!lease::frame_readable(h.size, pixels, pulling, granted_e(c, sh.req_id), lease_caps_.text_frame_max_bytes))
        return refuse_unread(c, h, sh.req_id, pixels && !pulling);
    } else if (h.type == fe::kPixels && frames::has_pull(c->version) && h.size >= sizeof(fe::PixelsHeader)) {
      fe::PixelsHeader px{};
      if (!read_all(c->fd, &px, sizeof px)) return false;
      std::memcpy(head, &px, sizeof px), got = sizeof px;
      const size_t bytes = h.size - sizeof px;
      if (!frames::pixels_gone(c->version, px, bytes)) {
        const uint64_t want = c->pulls.expects(px.req_id, (uint32_t)px.image);
        if (want == 0 || bytes != want) {  // never asked, here already, or another length: its bytes are skipped, never held
          std::vector<char> sk(64 << 10);
          for (size_t left = bytes; left > 0;) {
            const size_t n = std::min(left, sk.size());
            if (!read_all(c->fd, sk.data(), n)) return false;
            left -= n;
          }
          if (want && c->pulls.fail(px.req_id, "image " + std::to_string((unsigned long long)px.image + 1) + "'s pixels came as " +
                                                   std::to_string(bytes) + " bytes, its grid takes " + std::to_string(want))) {
            std::printf("serve: req %llu: image %llu's pixels are not its grid's length (%zu bytes); the request ends in an error\n",
                        (unsigned long long)px.req_id, (unsigned long long)px.image + 1, bytes);
            wake();
          }
          return true;
        }
      }
    }
    std::vector<char> p;
    p.resize(h.size);
    if (got) std::memcpy(p.data(), head, got);
    if (p.size() > got && !read_all(c->fd, p.data() + got, p.size() - got)) return false;
    if (h.type == fe::kHello) {
      fe::HelloFe hi;
      if (p.size() < sizeof hi) return false;
      std::memcpy(&hi, p.data(), sizeof hi);
      if (!frames::version_ok(hi.version)) {
        std::fprintf(stderr, "serve: front-end speaks version %u, not %u to %u\n", hi.version, fe::kVersion, fe::kVersionKeys);
        return false;
      }
      if (const uint32_t was = c->version.exchange(hi.version); was != hi.version && frames::has_pull(was) && !frames::has_pull(hi.version)) {
        const int n = c->pulls.fail_all("the front-end connection's protocol version changed from " + std::to_string(was) + " to " +
                                        std::to_string(hi.version) + ": its pulled images cannot come");
        if (n > 0) {
          std::printf("serve: the front-end connection's version went from %u to %u: %d pulling requests end in an error\n", was, hi.version, n);
          wake();
        }
      }
      if (hi.version != fe::kVersion) {  // the engine's HELLO went out at the connect in fe::kVersion: this one answers the connection's
        std::vector<char> h2 = hello_;
        std::memcpy(h2.data() + sizeof(fe::FrameHeader), &hi.version, sizeof hi.version);
        send(c, std::move(h2));
      }
      // a front-end that pulls pixels learns what this engine takes right after the second HELLO (never inside it: a HELLO of version 7
      // with any more bytes is refused by a front-end of version 7)
      const bool drops = frames::wants_dropped(hi.version, hi);
      if (std::vector<char> caps = frames::caps_frame(hi.version, max_image_rows_, lease_caps_, drops); !caps.empty()) send(c, std::move(caps));
      // then the sessions this engine holds (protocol 9), before any SUBMIT of the connection is read: the front-end forgets the others.
      // Not before the first list. A kDropped connection hears of a drop exactly when its kHeld held the id.
      if (frames::has_lease(hi.version)) {
        const uint32_t ver = hi.version;
        if (!held_list_.answer([] { return g_stop.load(); }, drops ? std::shared_ptr<void>(c) : nullptr, [&](const std::vector<uint64_t>& ids) {
              if (std::vector<char> b = frames::held_frame(ver, ids); !b.empty()) send(c, std::move(b));
            }))
          return false;
      }
    } else if (h.type == fe::kSubmit) {
      Event e;
      Request& r = e.rq;
      fe::SubmitPrefix px;
      size_t base = 0;
      if (!frames::parse_submit_head(p.data(), p.size(), c->version, &r.h, &px, &base)) return false;  // malformed: the connection closes
      const bool pfx = r.h.flags & fe::kFlagPrefix;
      r.stop.resize(r.h.n_stop_ids);
      r.prompt.resize(r.h.n_prompt);
      const char* a = p.data() + sizeof r.h;
      if (pfx) {  // the suffix only: the epoch and the count of the history ids the prompt begins with
        a += sizeof px;
        r.epoch = px.epoch, r.n_prefix = px.n_prefix, r.built = false;
      }
      if (!r.stop.empty()) std::memcpy(r.stop.data(), a, r.stop.size() * 4);
      if (!r.prompt.empty()) std::memcpy(r.prompt.data(), a + r.stop.size() * 4, r.prompt.size() * 4);
      if (r.h.flags & fe::kFlagImages) {  // vision: n, the spans, their rows
        uint32_t ni = 0;
        std::memcpy(&ni, p.data() + base, 4);
        if (ni < 1 || ni > fe::kMaxFrameImages || p.size() < base + 4 + ni * sizeof(fe::ImageSpan)) return false;
        r.spans.resize(ni);
        std::memcpy(r.spans.data(), p.data() + base + 4, ni * sizeof(fe::ImageSpan));
        size_t rows = 0;
        for (const auto& s : r.spans) {
          if (s.rows < 3 || s.rows > fe::kMaxImageRows) return false;
          rows += s.rows;
        }
        const size_t off = base + 4 + ni * sizeof(fe::ImageSpan);
        if (p.size() != off + rows * fe::kImageDim * 2) return false;
        r.img.resize(rows * fe::kImageDim);
        std::memcpy(r.img.data(), p.data() + off, r.img.size() * 2);
        if (const refusal::Why w = refusal::rows_refused(r.img.data(), r.img.size()); w.stops()) r.refuse = w.text;  // refused at admit
      }
      if (r.h.flags & fe::kFlagPixels) {  // vision: the images as pixels (pixels.h)
        pixels::Result pr = pixels::parse(p.data(), p.size(), base, r.h.flags);
        if (pr.v == pixels::Verdict::kMalformed) return false;
        r.spans = std::move(pr.px.spans);
        if (pr.v == pixels::Verdict::kRefused) {
          r.refuse = std::move(pr.why);
        } else {
          r.pixel = true, r.pulling = (r.h.flags & fe::kFlagPixelsPull) != 0;
          r.px.grids = std::move(pr.px.grids), r.px.off = std::move(pr.px.off), r.px.keys = std::move(pr.px.keys);
          if (!r.pulling) r.pix = std::move(p);  // a pulled request's frame holds no pixels: nothing of it is kept
        }
      }
      r.conn = c;
      r.t_recv = now_s();
      {
        std::lock_guard<std::mutex> l(c->mu);
        c->reqs.submit(r.h.req_id);  // in flight from here: only a CANCEL for an id in this set counts
      }
      if (early_ && r.refuse.empty()) early_->ask(r.prompt, pfx && r.n_prefix > 0);
      push(std::move(e));
    } else if (h.type == fe::kPixels) {  // an image of a pulling request (pull.h): into its slot if it was asked for, else dropped
      fe::PixelsHeader x;
      size_t bytes = 0;
      if (!frames::parse_pixels_head(p.data(), p.size(), c->version, &x, &bytes)) return false;  // malformed: the connection closes
      if (frames::pixels_gone(c->version, x, bytes)) {  // the front-end let the image's bytes go: the request ends at once (a bug, logged)
        std::printf("serve: BUG: req %llu: the front-end has no bytes for image %llu (kPixelsGone): the request ends\n", (unsigned long long)x.req_id,
                    (unsigned long long)x.image + 1);
        if (c->pulls.fail(x.req_id, "the front-end let its images go before the request ended")) wake();  // its lease holds to its end
        return true;
      }
      const pull::Got g = c->pulls.arrive(x.req_id, x.image, std::move(p), sizeof x);
      if (g == pull::Got::kWrongLength)
        std::printf("serve: req %llu: image %llu's pixels are not its grid's length (%zu bytes); the request ends in an error\n",
                    (unsigned long long)x.req_id, (unsigned long long)x.image + 1, bytes);
      if (g != pull::Got::kDropped) wake();  // a read whose pixels were pending goes on (or ends) now
    } else if (h.type == fe::kStage) {  // a lease's whole size (protocol 9): the loop's book answers it (lease_tick)
      fe::Stage x{};
      if (!frames::parse_stage(p.data(), p.size(), c->version, &x)) return false;  // malformed, or not protocol 9: the connection closes
      if (lease_caps_.lease_max_bytes == 0) {  // no --leases: nothing is lent; answered here at once, never queued
        if (std::vector<char> b = frames::staged_frame(c->version, frames::staged_without_leases(x)); !b.empty()) send(c, std::move(b));
        return true;
      }
      {
        std::lock_guard<std::mutex> l(cmu_);
        stages_.push_back(LeaseEv{c, false, x, {}});
        stages_n_.fetch_add(1, std::memory_order_relaxed);
      }
      wake();
    } else if (h.type == fe::kReconcile) {  // the front-end's open leases (protocol 9): the table ends the others, in order
      std::vector<uint64_t> ids;
      if (!frames::parse_reconcile(p.data(), p.size(), c->version, &ids)) return false;  // malformed: the connection closes
      if (lease_caps_.lease_max_bytes == 0) {  // no --leases: the engine holds none
        if (std::vector<char> b = frames::reconciled_frame(c->version, {}); !b.empty()) send(c, std::move(b));
        return true;
      }
      {
        std::lock_guard<std::mutex> l(cmu_);
        stages_.push_back(LeaseEv{c, true, {}, std::move(ids)});
      }
      wake();
    } else if (h.type == fe::kAhead) {  // a text written ahead: the run of its reply takes it (step_hook)
      uint64_t id = 0;
      aheadtext::TextP t;
      std::string why;
      const aheadtext::Parsed got = aheadtext::parse(p.data(), p.size(), model::kVocab, &id, &t, &why);
      if (got == aheadtext::Parsed::kMalformed) return false;
      if (got == aheadtext::Parsed::kRefused) {
        std::printf("serve: req %llu: a text written ahead is dropped: %s\n", (unsigned long long)id, why.c_str());
        return true;
      }
      std::lock_guard<std::mutex> l(c->mu);
      if (!c->reqs.holds(id)) return true;  // ended, or never sent
      c->texts.put(id, std::move(t));
      texts_n_.fetch_add(1, std::memory_order_release);
    } else if (h.type == fe::kCancel) {
      fe::Cancel x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      std::lock_guard<std::mutex> l(c->mu);
      c->reqs.cancel(x.req_id);  // an id that is not in flight (ended, or never sent) is not marked: nothing to un-cancel later
      ++g_cancels;
    } else if (h.type == fe::kRelease) {
      fe::Release x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      Event e;
      e.release = true;
      e.session = x.session_id;
      push(std::move(e));
    } else if (h.type == fe::kConfig) {  // the main loop applies it (take_config)
      fe::Config x{};
      std::memcpy(&x, p.data(), std::min(p.size(), sizeof x));
      const size_t got = p.size() < 8 ? 0 : std::min<size_t>(x.n_fields, (p.size() - 8) / 8);
      int64_t* f = &x.on;
      for (size_t i = got; i < fe::kConfigFields; ++i) f[i] = -1;  // not sent: kept
      {
        std::lock_guard<std::mutex> l(cmu_);
        if (cfg_new_) settings::join(f, &cfg_.on, fe::kConfigFields);  // a frame the main loop has not taken yet
        cfg_ = x, cfg_new_ = true;
      }
      wake();
    } else if (h.type == fe::kStatsReq) {
      stats_asks_.add(c);  // the engine's thread answers
    }  // other types are skipped
    return true;
  }

  void reader() {
    ConnP cur;
    while (!stop_) {
      pollfd fds[2] = {{lfd_, POLLIN, 0}, {cur ? cur->fd : -1, POLLIN, 0}};
      if (poll(fds, 2, 200) <= 0) continue;
      if (fds[0].revents & POLLIN) {
        const int fd = accept4(lfd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd >= 0) {
          if (cur) cur->kill();  // the new front-end replaces the old one
          cur = std::make_shared<Conn>(fd);
          send(cur, hello_);
          std::printf("serve: front-end connected\n");
        }
        continue;
      }
      if (cur && fds[1].revents && !frame(cur)) {
        cur->kill();
        cur.reset();
        std::printf("serve: front-end disconnected\n");
      }
    }
    if (cur) cur->kill();
  }

  void writer() {
    for (;;) {
      std::pair<ConnP, std::vector<char>> f;
      {
        std::unique_lock<std::mutex> l(wmu_);
        wcv_.wait(l, [&] { return stop_ || !out_.empty(); });
        if (stop_) return;
        f = std::move(out_.front());
        out_.pop_front();
      }
      const size_t n = f.second.size();
      if (!f.first->dead && !write_all(f.first->fd, f.second.data(), n)) f.first->kill();
      f.first->outq.done(n);
    }
  }

  std::string path_;
  std::vector<char> hello_;
  uint64_t frame_cap_ = 0;  // bytes; a frame over it is skipped (too_large); 0: none
  uint64_t max_image_rows_ = 0;  // the image rows a request may take (--max-image-rows), said in kCaps
  int lfd_ = -1;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  bool woken_ = false;  // wake(): under mu_
  std::deque<Event> ev_;
  std::mutex wmu_;
  lendpace::StatsAsks<ConnP> stats_asks_;  // StatsReqs not answered yet
  std::mutex cmu_;
  fe::Config cfg_{};  // the CONFIG frames not taken yet, merged (take_config)
  bool cfg_new_ = false;
  std::vector<LeaseEv> stages_;  // under cmu_: the kStage and kReconcile frames not taken yet (take_stages), in order
  std::atomic<int> stages_n_{0};  // the kStage frames among them
  std::atomic<uint64_t> texts_n_{0};  // kAhead frames taken
  held::List held_list_;          // the front-end's ids of every session the server holds (held.h)
  frames::LeaseCaps lease_caps_{};                   // Caps' lease fields (protocol 9): all 0 with leases off
  earlyrows::Sender* const early_;                    // nullptr: none
  std::mutex lmu_;
  std::map<std::pair<const Conn*, uint64_t>, uint64_t> granted_e_;  // under lmu_: each lease's E granted (set_granted_e)
  std::condition_variable wcv_;
  std::deque<std::pair<ConnP, std::vector<char>>> out_;
  std::thread rd_, wr_;
};

// The YaRN factor a session's state is rotated with: 16, 32 or 64 (windows of 1,048,576, 2,097,152 and 4,194,304
// positions). A session keeps its factor; a request runs at the smallest factor whose window holds its prompt and
// matches only state of that factor (Server::find_at); a conversation that outgrows its window goes on in a new session
// (Server::acquire, Server::cross).
constexpr int kBaseFactor = 16;
constexpr int window_of(int factor) { return 65536 * factor; }
constexpr int factor_for(int64_t n) { return n < window_of(16) ? 16 : n < window_of(32) ? 32 : 64; }

struct Session {
  int h = 0;                   // the store's handle, the same on every rank
  int factor = kBaseFactor;    // its rotation factor (the store's Sess::factor says the same: state_factor)
  uint64_t owner = 0;          // 0: the front-end's session id is this entry's key; else the id this one answers to at
                               // `factor` while another entry holds the id (Server::alt_)
  int slot = -1;               // the slot whose working state is this session's (-1: none, the store's only)
  histvec::Tracked<int32_t> hist;  // the tokens whose state the session holds: positions [0, size); empty while ids_out. Every change of hist or img moves its version (hist_vec.h)
  // the images in hist (start, rows, hash), as the request that wrote them sent them. Every image position holds the same id
  // (kImageTokenId), so lcp() alone cannot tell two images of one size apart: lcp_img() stops at the first image not held here.
  // Kept across a planned stop (the marker's record). Empty means no image is known, and reuse then stops at the first image.
  histvec::Tracked<fe::ImageSpan> img;
  bool ids_out = false;        // the ids are in the disk tier's list-3 pieces, not in `hist`; Server::need_ids reads them back
  size_t ids_n = 0;            // their count while ids_out
  size_t len() const { return ids_out ? ids_n : hist.size(); }  // positions the history holds, wherever the ids are
  prefix::Epoch ep;            // the epoch of the history and the size the last DONE reported (prefix.h)
  uint64_t used = 0;           // LRU clock
  uint64_t ids_used = 0;       // the LRU clock when a request last read it (as its own or as a fork's base): which ids stay in memory
  int pe_snap = -1;            // the snapshot at its last prompt's end (when not a multiple of snap_every)
  keptend::Mark end_mark;      // its last prompt's
  // The snapshot a request that sends its last prompt again restarts from, when that prompt's length n is even (-1: none; resend.h):
  // it has n - 1 ids in common, an odd position, which no window snapshot gives (one keeps no carry). When the prompt ran every layer:
  // at its own restart point for a turn of fewer than 128 new positions (a prompt that edits those restarts there too), else at
  // n - 2; with CED else the encoder's snapshot at n - 128 (the decoder's rings hold only the replay's 128 positions).
  int pe_enc = -1;
  int fork_snap = winsnaps::kNone;  // its fork point (win_snaps.h), whether or not the store still holds the snapshot; not kept over a restart
  int lo = 0, clo = 0, w = 0;  // the live state's exact ranges (the comment at the top)
  int end_lo = 0, end_clo = 0, end_w = 0;  // the end snapshot's
  // CED: the decoder layers' rings hold valid positions from dec_lo on (kNever: none), the end
  // snapshot's from end_dec_lo on; window snapshots holding the encoder layers' rings only
  int dec_lo = 0, end_dec_lo = 0;
  std::vector<int> enc_snaps;
  double t_used = 0;  // unix time of its last request (kept sessions age out by it)
  double t_fin = 0;   // now_s() when its last request finished: a split's idle age counts from it (0: from the server's start)
  double bare_since = 0;  // since when a piece of it has no SSD copy (0: none); a new question does not move it while there is one
  uint64_t flushed = 0;  // the LRU clock at its last flush to the disk tier (flush_idle)
  // copy drafting with DSGB10_COPY_DELTA (pmirror.h): the number of the set (kCmdTokens) that last wrote this history into a slot's
  // mirrors, 0 for none. Not kept over a restart (the mirrors are not either).
  uint64_t tok_gen = 0;
};


constexpr int kReplay = resend::kReplay;  // CED's decoder replay
constexpr int kNever = 1 << 30;       // Session::dec_lo of rings that are valid nowhere

// the kinds of restart and the plan of one (restart_plan.h)
using restartplan::kCold;
using restartplan::kEnd;
using restartplan::kLive;
using restartplan::kRunUp;
using restartplan::kSnap;
using restartplan::Plan;
const char* const kHow[] = {"cold", "live", "end", "snapshot", "run-up"};
const char* how_of(const Plan& p) { return p.end ? "all of it kept" : kHow[p.how]; }

int lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return (int)i;
}

// The common prefix of a session's history and a prompt, stopped at the first image of the prompt that the session does not
// hold with the same start, rows and hash: a different image of the same size has the same ids, and its state must not be reused.
// ... as far as `p` positions of the prompt equal the history (lcp_img's loop over the images, for a prompt not built yet)
int lcp_img_to(const Session& s, int p, const std::vector<fe::ImageSpan>& spans) { return pull::covered_to(p, spans, s.img); }
int lcp_img(const Session& s, const std::vector<int32_t>& prompt, const std::vector<fe::ImageSpan>& spans) { return lcp_img_to(s, lcp(s.hist, prompt), spans); }

// A request's prompt as the counts that size a restore read it: its ids and its images. A base's history is compared with
// lcp_img there too, as the plan compares it, so a restore never prepares a fork point the plan will not use.
struct PromptRef {
  const std::vector<int32_t>* ids = nullptr;  // none: no prompt to compare (a restore counts the request's own need only)
  const std::vector<fe::ImageSpan>* spans = nullptr;
  lcpmemo::Memo* memo = nullptr;              // the request's: its common prefix with its session, kept across the passes of a wait
};
PromptRef ask_of(const Request& r) { return {&r.prompt, &r.spans, &r.lcp}; }

// A run's time split for the log: host ms from its start to the prompt's tokens and state operations
// issued (and their GPU time), the chunks' GPU time (Model::prefill_split; rows: steps of run_rows), host
// ms from the first token to the decode command, and from it to the first sample.
struct Turn {
  double ops_ms = 0, ops_gpu_ms = 0, rows_ms = 0, tail_ms = 0, dec1_ms = -1;
  model::PrefillSplit pf;  // the chunks' GPU time by part, summed
  int chunks = 0;
  int group = 0;  // prompts read by the same pass
  bool pending = false;  // the last chunk's split, read once the first token is out
  // the join clock (DSGB10_PF_STALL): the chunks' joins summed; jn_on says the switch is on
  bool jn_on = false;
  model::PrefillJoins jn;  // attention joins, MoE joins, the FFN all-gather's joins, and the pairs' own cost, summed over the chunks
  int jn_pairs = 0, jn_chunks = 0;
  void add_split(const model::Model& m) {
    model::PrefillSplit f;
    m.prefill_split(&f);
    pf.add(f);
    model::PrefillJoins j;
    int np = 0;
    if (m.prefill_joins(&j, &np)) {
      jn_on = true;
      jn.add(j);
      jn_pairs += np, ++jn_chunks;
    }
  }
};

// A request from its start to its DONE. Between its runs (decode with the others, or alone) it waits in
// the turns; its next token to feed is out.back(), at position prompt + out - 1 (fed again if its KV is
// there already: the same values). A request whose session lost its slot resumes from the store: the
// prompt and the tokens sent so far, one row.
struct Flight {
  Request rq;
  model::Sampling sp;        // the seed fixed at the start: each run samples what one run would
  std::vector<int32_t> out;  // the tokens sent
  int q = 0;                 // the first run's restart point (DONE's cached tokens), its plan and split
  Plan pl;
  Turn tu;
  double t_start = 0, t_first = 0, t_paused = 0;
  double paused_s = 0, resume_s = 0, dec_s = 0;  // waiting in turn, resuming (to each first token), decoding
  int slices = 0, decoded = 0, batched = 0;  // runs; tokens decoded, of them in batches
  int upto = 0;                              // positions its slot's reservation holds (growth: a horizon at a time)
  int lent_upto = 0;                         // an image read that lent room: the positions its line reserves now, below upto; 0: not lent
  int line_upto() const { return lent_upto > 0 ? lent_upto : upto; }
  DecodeEnd de;                      // the slices' drafts, summed
  double spec_tok = 1, spec_ms = 0;  // the drafts' rate (SpecRate) from slice to slice
  runstart::Kept kept;               // the rows its last run left for the next one's first step
  int kept_runs = 0;                 // runs that started from kept rows
  aheadtext::TextP text;             // written ahead for it, not placed on the device yet
  uint64_t text_seen = 0;            // Io::take_text's
  int texts_placed = 0, texts_dropped = 0;
  int whole_set = -1;                // whole_now's row set; -1: none
  bool run_up = false;               // its read begins before its first new row (Plan::from)
  bool done_sent = false;            // its DONE went out when it ended inside a batch (finish() sends no other)
  double t_done = 0;                 // ... and when (now_s): its DONE line's decode ends there, not at the run's end
  int fac = kBaseFactor;             // the factor its next run needs: its prompt's, then what its response has grown to
  bool cross = false;                // its decode reached the window of fac: cross() before its next run
  imghold::Hold img;                 // its image rows in the store: the key the ranks hold them under, and how many rows
  std::vector<char> enc;             // a pixel request: which spans' rows are written (the images encoded so far)
  static constexpr int kJobCopied = -2;
  std::vector<int> enc_job;          // beside decode: each image's job, by its first image (-1: none; kJobCopied at the first: copied out); its rows reach the store at kCmdVitCopy, before any read of them
  // Stored image results (model/img_results.h): each image is looked up, and if the result is not there or the load fails, it is never looked up again; its load is a job of the
  // worker (not an encode: it needs no pixels and no work area); its rows are to be stored when written (kCmdResArm sent)
  std::vector<char> res_miss, res_load, res_armed;
  bool img_found = false;            // a begin reached an image its count had not (pf_begin): an image request from then on
  int img_first = 0;                 // its rows hold its spans from this one on: a pulling read's, those its restart reaches (images()); else 0
  // a pulling read in pieces (or its images encoded ahead): its rows are taken image by image as they are encoded and given back behind
  // the read (img_grow, pf_piece's trim), not all at its begin. img_held: its rows numbered from img_first that its
  // numbers reach now; img_freed: its leading numbers given back
  bool img_grow = false;
  size_t img_held = 0, img_freed = 0;
  // its rows' allowance and the numbers of it its slot has reserved now (pull::rows_allowance): set at its begin, the
  // reserved count down by each take and up by each trim, 0 once its last image is taken
  int64_t img_allow = 0, img_resv = 0;
  std::string err;                   // the error its DONE carries when it ends in one
  bool sample_failed = false;        // a row of its came back with no token (refusal::sample_end): it ends kError, its conversation dropped
  bool parked = false;               // a standstill parked it on the SSD: its conversation is off its line and comes back when the pool can hold it
  double t_parked = 0;               // when (now_s); the oldest parked flight comes back first
  turns::Wait wt;                    // the turn rule's tie: whether the last run took it, and when its last wait ended
  double t_tok = 0;                  // when its last token went out (its first token comes from its prompt): the turn rule's order is the oldest first
  bool burst_member = false;
  double gap_max = 0;                // its longest time between two tokens in its response so far, ms (the closing line)
};

// b's drafts and steps added to a's (a request's decode slices)
void add(DecodeEnd& a, const DecodeEnd& b) {
  a.vsteps += b.vsteps, a.verified += b.verified, a.accepted += b.accepted;
  a.copy_proposals += b.copy_proposals, a.copy_scored += b.copy_scored, a.copy_first_right += b.copy_first_right;
  a.copy_rows_verified += b.copy_rows_verified, a.copy_rows_accepted += b.copy_rows_accepted;
  a.copy_rows_past_reject += b.copy_rows_past_reject;
  a.copy_long.merge(b.copy_long);
  a.text.merge(b.text);
  a.pat_steps += b.pat_steps, a.pat_rows += b.pat_rows, a.pat_held += b.pat_held;
  if (b.copy_rho256) a.copy_rho256 = b.copy_rho256;
  if (b.copy_chance[0] | b.copy_chance[1] | b.copy_chance[2] | b.copy_chance[3]) std::copy(b.copy_chance, b.copy_chance + 4, a.copy_chance);
  for (int r = 0; r <= model::ops::kDrafts; ++r) a.rows_hist[r] += b.rows_hist[r];
  for (int r = 0; r <= model::kMaxRows; ++r) a.gpu_ms[r] += b.gpu_ms[r], a.gpu_n[r] += b.gpu_n[r];
  if (b.gate_n) {
    a.gate_min = a.gate_n ? std::min(a.gate_min, b.gate_min) : b.gate_min;
    a.gate_max = a.gate_n ? std::max(a.gate_max, b.gate_max) : b.gate_max;
    a.gate_sum += b.gate_sum, a.gate_n += b.gate_n;
  }
}

class Server {
 public:
  struct JoinAsk {
    bool found = false, deferred = false;  // deferred: the commands go out as the request's first units, between the decoders' windows
    int h = -1, upto = 0, back = 0, exch = 0, disk = 0;
    uint64_t key = 0;
    double est_ms = 0;
  };
  Server(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o, Io& io, size_t budget)
      : m_(m), ring_(ring), wd_(wd), o_(o), keep_age_s_(o.keep_age_s), extend_(o.extend), io_(io), budget_(budget), slot_(m.slots(), 0), il_(o.interleave) {
    // A job of the encoder's worker that ends wakes the loop, so a read that waits for a stored image goes on.
    m_.vision_on_done([this] { io_.wake(); });
    lend_ride_set({[this](Cmd& c, memlimit::Fe& fe) { return ride_ask(c, fe); }, [this](const Cmd& c, int st) { ride_done(c, st); }, [this](const memlimit::Applied* all) { ride_gathered(all); }, [this] { return text_rides(); }});
    if (lcpmemo::check_on())  // a test switch, said at the start so that a run's log shows it was in force (lcp_memo.h)
      std::printf("serve: DSGB10_LCP_CHECK=1: every kept common prefix is computed again and compared; a difference stops the engine\n");
    // DSGB10_BURST_GAP and DSGB10_RUN_EDGE are described in docs/options.md; the start prints what runs.
    for (const char* name : {"DSGB10_BURST_GAP", "DSGB10_RUN_EDGE"})
      if (const char* e = std::getenv(name); e && *e && !il::control_taken(name, e))
        std::printf("serve: %s=%s is not a value it takes (DSGB10_BURST_GAP: 0, 1 or 2; DSGB10_RUN_EDGE: 0, 1, 2 or 3): the default runs\n", name, e);
    il::start_controls(il_, std::getenv("DSGB10_BURST_GAP"), std::getenv("DSGB10_RUN_EDGE"));
    step_prices_start(prices_, m_), prices_.log = false;
    if (il_.burst_gap == 1 || il_.burst_gap == 2)
      std::printf("serve: DSGB10_BURST_GAP=%d: prompts beside decoders share one budget a gap (the time spent since the decoders' last run counted), "
                  "the fewest rows first, the decoders' run the run's edge%s; no burst is read whole by itself\n", il_.burst_gap,
                  il_.burst_gap == 2 ? ", and while a burst is read only the sessions that decoded before it run (a member past --wait-bound-ms joins)" : "");
    else
      std::printf("serve: DSGB10_BURST_GAP=0: the burst rule before (a test control): prompts arriving together are read whole\n");
    if (il_.edge_measured || il_.window_counted)
      std::printf("serve: DSGB10_RUN_EDGE=%d:%s%s\n", (il_.edge_measured ? 1 : 0) | (il_.window_counted ? 2 : 0),
                  il_.edge_measured ? " the edge charged is what the next run's first step needs, by the price of its rows" : "",
                  il_.window_counted ? " the decoders' window between a reader's units is a count of steps, the run ending by itself (as paused)" : "");
    else
      std::printf("serve: DSGB10_RUN_EDGE=0: the edge charged is a full step, the decoders' window a time (a test control)\n");
    if (o.kv_split || o.imager) {  // the marks, in numbers: the room off keeps between requests (max(256 MiB, 1/16 of the pool)) is the high mark
      const size_t cap = m.state_ceiling(), room = std::max<size_t>(256ull << 20, cap / 16);
      const model::Model::PoolStats ps = m.pool_stats();
      init_split_marks(ps.number_bytes ? (int64_t)(room / ps.number_bytes) : 0);
      if (o.imager) {
        std::printf("serve: kv split %s: a conversation's blocks are written to each Spark's SSD as quarters by the idle engine (%d pieces per command), while others compute in a gap "
                    "when it waited too long or memory gets short (at most %d units), and for a consumer that is short (what it lacks, in its own "
                    "pause); nothing is written during a decoding run. They are then %s; a return takes them back when nobody used them, else reads the quarters "
                    "(--ssd-flush-s is the least time between two checkpoints while nothing runs; it starts no write of its own)\n",
                    o.kv_split_mode == 0 ? "off" : o.kv_split_mode == 1 ? "tiered" : "max", o.kv_split_budget, splitpace::kRestUnits,
                    o.kv_split_mode == 0 ? "evicted clean, writing nothing, when memory is wanted" : "marked free where they lie");
      } else
      std::printf("serve: kv split %s: demote at %.0f s idle with the spare numbers at the high mark of %lld, down to 0 s at the low mark of %lld "
                  "(under it the split conversations go to the SSD first), a pass at most %d ms with requests in flight, %d pieces per command\n",
                  o.kv_split_mode == 1 ? "tiered" : "max", o.kv_split_after_s, (long long)split_marks_.high, (long long)split_marks_.low,
                  o.kv_split_pass_ms, o.kv_split_budget);
    }
    engram_set_mib_ = engram_goal_mib_ = o.engram_mib;
    ssd_kept_ = ssd_recorded();
    {  // DSGB10_COPY_DELTA (pmirror.h): only rank 0 reads it; the other ranks follow the command
      const char* e = std::getenv(pmirror::kEnv);
      pm_mode_ = pmirror::mode_from(e);
      if (pm_mode_ < 0) die("%s=%s: 0, 1 or 2", pmirror::kEnv, e);
      pm_img_.resize(slot_.size());
      if (pm_mode_ > 0 && !model::copy::mode())
        std::printf("serve: %s=%d changes nothing: copy drafting is off, and a prompt's tokens go from 3 positions under its restart point as "
                    "ever\n", pmirror::kEnv, pm_mode_);
      else if (pm_mode_ == pmirror::kOn)
        std::printf("serve: %s=1: a request's prompt goes to the ranks from the first position their copy mirrors of its slot do not hold "
                    "(the whole prompt when the slot held another history, or a rank's record of it differs); each rank makes the mirror's "
                    "table from its own mirror as the whole prompt makes it\n", pmirror::kEnv);
      else if (pm_mode_ == pmirror::kAudit)
        std::printf("serve: %s=2 (the audit, a test setting): the prompt goes and is set as with 1; after a tail every rank reads its copy "
                    "mirror back (length, tokens, table hash), sets the whole prompt from 0 as 0 does and compares the two: one "
                    "pmirror-audit line per rank per tail\n", pmirror::kEnv);
    }
#ifdef DSGB10_TEST_FAULTS
    if (const char* g = std::getenv("DSGB10_LOAN_GATE")) {  // the same values as CONFIG test_loan_gate: 0 the build's rule, 1 not asked for, 2 the old gate
      test_loan_gate_ = std::max(0, std::min(2, std::atoi(g)));
      std::printf("serve: the prefill loan's gate is set to %lld at start (DSGB10_LOAN_GATE)\n", (long long)test_loan_gate_);
    }
#endif
    loan_mib_ = m.prefill_loan_mib(), loan_groups_ = m.prefill_loan_groups();
    if (const char* e = std::getenv("DSGB10_REST_UNITS")) {  // a test control: the budget of a copy in a gap (0: none)
      rest_units_budget_ = std::max(0, std::atoi(e));
      if (rest_units_budget_ > 0 && rest_units_budget_ < splitpace::kEndUnits) {  // if the budget is under an end marker's blocks, it is never written
        std::printf("serve: DSGB10_REST_UNITS %d raised to %d: the end marker of a conversation is %d blocks of the disk tier (two without the draft module's windows)\n",
                    rest_units_budget_, splitpace::kEndUnits, splitpace::kEndUnits);
        rest_units_budget_ = splitpace::kEndUnits;
      }
      std::printf("serve: a gap writes at most %d units of the conversations at rest (DSGB10_REST_UNITS)\n", rest_units_budget_);
    }
    if (const char* e = std::getenv("DSGB10_COPY_AGE_S")) {  // a test control
      copies_.age_s = std::max(0.0, std::atof(e));
      std::printf("serve: a piece waits at most %.0f s for its SSD copy (DSGB10_COPY_AGE_S)\n", copies_.age_s);
    }
    {  // the store's high mark in numbers, whatever the split's mode (init_split_marks sets the same value when a split or the imager is on)
      const model::Model::PoolStats ps0 = m.pool_stats();
      const size_t room0 = std::max<size_t>(256ull << 20, m.state_ceiling() / 16);
      loan_high_ = ps0.number_bytes ? (int64_t)(room0 / ps0.number_bytes) : 0;
    }
    loan_goal_ = loan_mib_ > 0 && m.tenant_group_count(model::lend::kTenantPrefill) > 0 ? 1 : -1;
#ifdef DSGB10_TEST_FAULTS
    if (test_loan_gate_ == 1) {}  // a test start with the loan not asked for: no failed ask is recorded (the policy then answers by its gate, not "the last ask failed")
    else
#endif
    if (rowsloan::start_backoff(loan_mib_ > 0, m.tenant_group_count(model::lend::kTenantPrefill)))
      loan_backoff_.fail((uint64_t)loan_mib_, now_s(), loan_gen_);  // a start that made no set does not ask again at once
    // a start that made less than was asked for (cut, or the hand-over failed) is not tried again at once
    if (m.engram_lend_enabled() && (int64_t)m.engram_lend_info().mib != engram_goal_mib_)
      engram_backoff_.fail((uint64_t)engram_goal_mib_, now_s(), engram_gen_);
  }

  // Requests let go after their session's last one ended first, then those that waited for a slot (when
  // one is there), then the front-end's frames, then a run of the requests decoding (run).
  // The front-end's ids of every session held (resident, split or on the disk tier; an alternate answers to its owner's id), to the
  // reader for kHeld at each connect: once the kept sessions are loaded, then whenever the list changes (checked every pass)
  // A rebuilt list without some ids tells the front-ends that asked (kDropped), only here between runs.
  void publish_held() {
    held::Notice note;
    io_.held_list().publish(sess_gen_, [&] {
      std::vector<uint64_t> ids;
      ids.reserve(sess_.size());
      for (const auto& [key, S] : sess_) ids.push_back(S.owner ? S.owner : key);
      return ids;
    }, &note, &reported_kept_);
    reported_kept_.clear();
    if (note.dropped.empty()) return;
    int told = 0;
    for (const std::shared_ptr<void>& t : note.to) {
      const ConnP c = std::static_pointer_cast<Conn>(t);
      if (std::vector<char> b = frames::dropped_frame(c->version.load(), note.dropped); !b.empty() && !c->dead) io_.send(c, std::move(b)), ++told;
    }
    if (g_log_detail || told)
      std::printf("serve: %zu held session(s) no longer held; %d front-end connection(s) told (kDropped)\n", note.dropped.size(), told);
  }
  uint64_t sess_gen_ = 1;  // bumped wherever a session is added to or removed from sess_ (publish_held builds its list again then)

  void loop() {
    while (!g_stop) {
      fe::Config cf;
      if (io_.take_config(cf)) apply_config(cf);
      lossy_apply(false);  // between two commands: a run paused for the waiting CONFIG (lend_pause_due) has ended
      img_lend_tick();  // before a tenant's change or an admission can take what a borrower gave up
      lease_tick();
      publish_held();
      beside_lines();
      lend_tick();
      split_tick();
      watch_tick();
      held_tick();
      tier_tick();
      if (pfq_.empty()) publish();  // a prompt being prefilled publishes between its chunks' launch and wait (pf_piece), not between two chunks
      sweep();
      vit_rotate_wait();
      waits_tick();
      orphan_sweep();
      img_lend_tick();
      if (!pfq_.empty()) {  // interleaved prefill: long prompts and decoders take turns
        il_pass();
        continue;
      }
      Event e;
      if (!ready_.empty()) {
        Request rq = std::move(ready_.front());
        ready_.pop_front();
        admit(std::move(rq));
      } else if (!wait_.empty() && start_wait_.may_try(now_s()) && !vit_gated(wait_.front()) && window_ready(wait_.front()) &&
                 pick_slot({}, need_clamped(wait_.front()), wait_.front().h.session_id, bkr(wait_.front()), ask_of(wait_.front())) >= 0) {
        Request rq = std::move(wait_.front());
        wait_.pop_front();
        admit(std::move(rq), true);
      } else if (!wait_.empty() && !vit_gated(wait_.front()) && flying_.empty() && pfq_.empty() && rot_.empty() && ready_.empty() && wait_.front().h.req_id != rescued_req_ &&
                 window_ready(wait_.front()) && !imager_work() && now_s() >= img_admit_at_) {
        rescued_req_ = wait_.front().h.req_id;  // once: a request that goes back to the queue (its window) is not tried again at once
        Request rq = std::move(wait_.front());  // nothing runs: what keeps it from a slot never goes by waiting (admit: rescue)
        wait_.pop_front();
        admit(std::move(rq), true);
      } else if (burst_step_due()) {  // the turn rule: the decoders would pass the bound waiting for the next prompt: one decode step first
        const double d0 = dec_end_;
        force_steps_ = 1;
        run();
        burst_.step_ran();  // the arrival's one step: it is taken next (turns::BurstStep), whatever the estimate says
        if (dec_end_ == d0) burst_blocked_ = now_s() + 0.05;  // it decoded nothing (the pool): the prompt goes on
      } else if (io_.pop(e, rot_.empty() ? idle_ms(250) : 0)) {
        const double t_p = now_s();
        if (!e.release) burst_.arrival_taken();  // the next arrival gets its own step
        if (e.release) {
          if (flying_.count(e.session)) later_.insert(e.session);
          else release(e.session);
        } else if (!e.rq.conn->dead) {  // a gone front-end's requests need no answer
          const size_t turns_before = rot_.size();
          admit(std::move(e.rq));
          const double ms = 1e3 * (now_s() - t_p);
          if (ms > 20 && pfq_.empty() && rot_.size() <= turns_before + 1) prompt_ms_ = 0.7 * prompt_ms_ + 0.3 * ms;  // learns a prompt's cost
        }
      } else if (!rot_.empty()) {
        const double t_run = now_s();
        run();
        owed_ms_ = splitpace::owed_left(owed_ms_, 1e3 * (now_s() - t_run), false);  // a run with no long prompt queued settles the debt too
      } else {
        resize_idle();
        lossy_apply(true);
        flush_idle();
        checkpoint();
        windows_idle();
        idle_check();
      }
    }
    // the stop ends what is paused or held (Io::stopping): "the server is stopping" for what sent no token, kCancelled for what did
    sweep();
    while (!pfq_.empty()) {  // their images are being made
      Long& L = *pfq_.front();
      if (L.begun) L.r.cancelled = true, pf_end(L.r);
      else end_queued(L, fe::kCancelled);
      pfq_.pop_front();
    }
    push_ = nullptr, brief_ = nullptr;
    for (std::deque<Request>* d : {&ready_, &held_, &wait_, &lease_wait_}) {
      for (const Request& rq : *d) done(rq, fe::kCancelled, 0, 0, now_s(), 0), Io::forget(rq);
      d->clear();
    }
    if (o_.leases) {  // the leases still open (staged, no request yet), the kStages read but not taken included, end with their terminal frame
      lease_stages();
      table_.stop();
      apply_lease_effects();
    }
    keep();
    m_.vision_drain(0);   // the images queued beside decode end on every rank before the stop (each rank's worker runs the same queue)
    bcast(ring_, Cmd{});  // stop the other ranks
  }

  // Nothing in flight: no line may be reserved numbers it does not hold (finish() zeroes each reservation). A reservation left
  // over means a path ended a flight without zeroing it; the line says so once per value.
  void idle_check() {
    if (!flying_.empty() || !rot_.empty() || !pfq_.empty()) return;
    std::vector<reclaim::SlotNums> v;
    for (int t = 0; t < (int)slot_.size(); ++t) v.push_back({m_.slot_committed(t), m_.slot_mapped(t), m_.slot_unheld_reservation(t)});  // the reservation: a split line's quarter slots are committed, not reserved
    const int64_t n = reclaim::idle_reserves(v);
    if (n != 0 && n != idle_reserved_) std::printf("serve: BUG: idle line holds a reservation (%lld numbers reserved, nothing in flight)\n", (long long)n);
    idle_reserved_ = n;
    // and no image rows: a number held with nothing in flight means a path ended a flight without freeing its rows
    if (imghold::tripwire(flying_.size() + rot_.size() + pfq_.size(), m_.image_numbers())) {
      std::printf("serve: BUG: %zu image numbers held with nothing in flight; freed\n", m_.image_numbers());
      state({{kStImgFree, 0, 0, 0}});
      enc_mark_.clear();
    }
    if (wait_.empty() && held_.empty() && ready_.empty()) img_ask_.clear();  // an ask whose request is gone
  }
  int64_t idle_reserved_ = 0;

  // The disk tier's blocks carry what this server knows (model/record.h): the token ids of a list-3 piece and the server's part of a marker's record. The store asks for
  // them on this thread, in the command that queues the image, and they are copied from memory then (never read from a file or waited for).
  void install_zone_sources() {
    m_.state_set_zone_sources([this](int h, int pos, int count, std::vector<uint8_t>* out) { return zone_ids(h, pos, count, out); },
                              [this](int h, uint32_t kind, int pos, int saved, size_t cap, std::vector<uint8_t>* out) { return zone_server(h, kind, pos, saved, cap, out); });
  }
  // The conversations the store gives back from the cache file (Model::state_take_kept) when it reused the file, each made of the server's part of its marker's record. The store's
  // sessions that no part names are dropped.
  void load_kept() {
    const double t0 = now_s();
    const bool gen = m_.state_reused();  // the conversations come from the disk tier's blocks; nothing else is read
    std::map<uint64_t, Session> kept;
    std::set<int> named;  // the store's sessions they name
    const std::vector<model::Model::KeptConv> back = gen ? m_.state_take_kept() : std::vector<model::Model::KeptConv>();
    const bool encoder_differs = gen && m_.state_encoder_stale();
    const uint64_t image_from_save = gen ? m_.state_image_from_save() : 0;
    size_t refused = 0, with_images = 0;
    for (const model::Model::KeptConv& c : back) {  // each conversation's marker carries rank 0's part of its record, which is what the server kept of it
      prefix::KeptRec k;
      keepfile::Reader r{c.part.data(), c.part.size()};
      if (c.part.empty() || !prefix::get_rec(r, &k, o_.max_ctx, 4096, (int32_t)fe::kMaxImages) || r.at != r.n) {
        ++refused;
        continue;
      }
      const uint64_t id = k.id;
      Session s;
      s.h = k.h, s.pe_snap = k.pe_snap;
      s.end_lo = k.end_lo, s.end_clo = k.end_clo, s.end_w = k.end_w, s.end_dec_lo = k.end_dec_lo;
      s.used = k.used, s.t_used = k.t_used, s.factor = k.factor, s.owner = k.owner;
      s.ep.value = k.epoch ? k.epoch : new_epoch(), s.ep.reported = k.reported;
      s.enc_snaps.assign(k.enc_snaps.begin(), k.enc_snaps.end());
      s.pe_enc = k.pe_enc >= 128 && k.pe_enc % 2 == 0 && k.pe_enc < k.ids_n ? k.pe_enc : -1;  // otherwise nothing is protected
      for (const prefix::KeptImg& m : k.img) s.img.push_back(fe::ImageSpan{m.start, m.rows, m.hash});
      const int nh = k.ids_n;
      if (!model::cachever::survives_encoder(encoder_differs, !k.img.empty(), c.newest_save, image_from_save)) {  // its images were made by another image encoder, so it goes (a text conversation stays)
        ++with_images;
        continue;
      }
      // the part must be the store's own session's: its handle, a factor the engine can hold and the store recorded; an entry that answers to another id is not that id's own
      bool ok = id && !kept.count(id) && s.h > 0 && s.h == c.h && nh > 0 && c.conv == (s.owner ? s.owner : id);  // the part belongs to the store's own conversation
      ok = ok && (s.factor == 16 || s.factor == 32 || s.factor == 64) && (s.factor == 16 || window_of(s.factor) / 2 < o_.max_ctx) && s.owner != id;
      const model::Model::StateInfo si = m_.state_info(s.h);
      ok = ok && si.on_disk && si.saved <= nh && si.end_pos <= nh && m_.state_factor(s.h) == s.factor;
      ok = ok && !named.count(s.h);
      s.lo = s.clo = s.w = s.dec_lo = 0;  // nothing is live
      if (ok) {
        s.ids_out = true, s.ids_n = (size_t)nh;  // the ids are in the pieces; they are read back, and checked, when a request uses the conversation
        ids_files_ += 1;
        named.insert(s.h);
        kept.emplace(id, std::move(s));
      } else {
        ++refused;
      }
    }
    // the store's sessions that no kept session names go
    std::vector<StateOp> v;
    int top = 0;
    size_t dropped = 0;  // the store's sessions that no kept conversation names
    for (const int h : m_.state_sessions()) {
      top = std::max(top, h);
      if (!named.count(h)) v.push_back({kStFree, h, 0, 0}), ++dropped;
    }
    // every kept session's conversation is told to the store (the front end's id, which is the owner's when the entry is an alternate), on every rank alike
    for (const auto& [id, s] : kept) {
      const uint64_t conv = s.owner ? s.owner : id;
      v.push_back({kStConv, s.h, (int32_t)(uint32_t)conv, (int32_t)(uint32_t)(conv >> 32)});
    }
    if (!v.empty()) state(v);
    next_h_ = std::max({next_h_, top + 1, (int)std::min<uint64_t>(m_.state_next_handle(), INT32_MAX)});
    for (auto& [id, s] : kept) clock_ = std::max(clock_, s.used);
    size_t positions = 0;
    for (const auto& [id, s] : kept) positions += s.len();
    ++sess_gen_;
    sess_.insert(std::make_move_iterator(kept.begin()), std::make_move_iterator(kept.end()));
    for (const auto& [id, x] : sess_)
      if (x.owner) alt_[{x.owner, x.factor}] = id;
    if (refused || with_images || dropped || !sess_.empty())
      std::printf("serve: kept sessions: %zu back (%zu positions, %.2f GiB on disk), %zu of the store's sessions dropped, %zu refused, %zu with images dropped (another image encoder), in %.1f ms\n", sess_.size(),
                  positions, m_.state_disk_bytes() / 1073741824.0, dropped, refused, with_images, 1e3 * (now_s() - t0));
  }


 private:
  // A new epoch for a history entry: random, never 0
  uint64_t new_epoch() {
    uint64_t e;
    do e = rng_();
    while (!e);
    return e;
  }
  // Every rank: c's state operations, then c (rank 0's part of c.op is the caller's). c carries the
  // sessions of the slots that a running request uses, which the store keeps (pinned) and whose images it keeps in the
  // disk tier's file; a conversation on an idle or paused line is cache like any other.
  // A split command (`split`) names live every session whose request is in flight, those on no line too: false, nothing sent, when
  // they do not all fit in the command's list.
  bool issue(Cmd& c, bool split = false) {
    if (!name_live(c, split)) return false;
    mirror_note(pm_, c);  // the copy mirrors' records (pmirror.h)
    bcast(ring_, c);
    wd_.started = now_s();  // the watchdog times it like a step
    apply_ops(m_, c);
    wd_.started = 0;
    return true;
  }
  bool name_live(Cmd& c, bool split) {
    for (size_t s = 0; s < slot_.size(); ++s) {
      const auto it = slot_[s] ? sess_.find(slot_[s]) : sess_.end();
      const bool live = split ? reclaim::split_names_live(flying_.count(slot_[s]) > 0, paused(slot_[s])) : reclaim::counts_as_live(flying_.count(slot_[s]) > 0, paused(slot_[s]));
      c.live[s] = it == sess_.end() || !live ? 0 : it->second.h;
    }
    if (split) {
      for (const auto& [k, x] : sess_) {
        if (!in_flight(k, x) || std::find(c.live, c.live + model::kMaxSlots, x.h) != c.live + model::kMaxSlots) continue;
        int* e = std::find(c.live, c.live + model::kMaxSlots, 0);
        if (e == c.live + model::kMaxSlots) return false;
        *e = x.h;
      }
    }
    return true;
  }
  // A request is in flight on this conversation: its own id or the id it answers to, admitted and not yet finished.
  bool in_flight(uint64_t key, const Session& x) const { return flying_.count(key) > 0 || (x.owner && flying_.count(x.owner) > 0); }
  // State operations on every rank, in commands of kMaxOps.
  void state(const std::vector<StateOp>& v) {
    for (size_t i = 0; i < v.size(); i += kMaxOps) {
      Cmd c{};
      c.op = kCmdState;
      c.n_ops = (int)std::min<size_t>(kMaxOps, v.size() - i);
      std::copy(v.begin() + i, v.begin() + i + c.n_ops, c.ops);
      issue(c);
    }
    digest("state");
  }
  // DSGB10_STORE_CHECK=1: the store's digest after a state, window or reservation command, one line each. Every rank prints
  // its own (cmd.cpp), and the four logs must show the same value on the same line: a rank-local input to a replicated
  // decision shows up as the first line that differs.
  void digest(const char* what) {
    static const bool on = std::getenv("DSGB10_STORE_CHECK") && std::atoi(std::getenv("DSGB10_STORE_CHECK")) == 1;
    if (on) std::printf("serve: store digest %llu %s: %016llx\n", (unsigned long long)++digest_n_, what, (unsigned long long)m_.store_digest());
  }
  uint64_t digest_n_ = 0;
  // A planned stop (SIGTERM): the sessions kept for the next start (load_kept; docs/engine.md). The slots'
  // A planned stop: the conversations on lines are saved (persist_slot), then every conversation is written out and the files are synced, and nothing is trimmed. A conversation in device
  // memory is spilled (imaged, then out of memory); one already out gets the images it still lacks (its window and end markers). Imaging takes the disk tier's free blocks, and the least
  // recently used conversations go for room when the file is full (forget_evicted), as at any time. Then every rank waits for its writes and syncs its file (kStSync).
  void keep() {
    if (!m_.state_disk_capacity()) return;
    const double t0 = now_s();
    for (int s = 0; s < (int)slot_.size(); ++s) persist_slot(s, true);
    std::vector<StateOp> v;
    int spilled = 0, at_rest = 0;
    for (const auto& [id, s] : sess_) {
      if (m_.state_info(s.h).on_disk) v.push_back({kStImage, s.h, INT32_MAX, 0}), ++at_rest;
      else v.push_back({kStSpill, s.h, 0, 0}), ++spilled;
    }
    state(v);
    forget_evicted();  // dropped from the file to make room
    state({{kStSync, -1, 0, 0}});
    heap::release();
    std::printf("serve: kept sessions: %zu for the next start (%d spilled now, %d already out and completed), written and synced in %.2f s\n", sess_.size(), spilled, at_rest, now_s() - t0);
  }

  // The session of store handle h for the zone's sources: it is looked up once for a pass of the store over one conversation, not once per piece (the handle and the set of sessions
  // as of the last lookup are remembered; sess_gen_ moves whenever a session is added or removed, and std::map keeps the others where they are)
  uint64_t zone_gen_ = 0;
  int zone_h_ = 0;
  Session* zone_s_ = nullptr;
  uint64_t zone_key_ = 0, zone_lookups_ = 0;
  Session* zone_session(int h) {
    if (zone_s_ && zone_gen_ == sess_gen_ && zone_h_ == h && zone_s_->h == h) return zone_s_;
    zone_s_ = session_of(h, &zone_key_), zone_gen_ = sess_gen_, zone_h_ = h;
    ++zone_lookups_;
    return zone_s_;
  }
  // [pos, pos + count) of the history, 4 bytes per id; not available when the ids are out in their file or the history is shorter
  bool zone_ids(int h, int pos, int count, std::vector<uint8_t>* out) {
    const Session* x = zone_session(h);
    if (!x || x->ids_out || pos < 0 || count <= 0 || (size_t)pos + (size_t)count > x->hist.size()) return false;
    out->resize((size_t)count * 4);
    std::memcpy(out->data(), x->hist.data() + pos, (size_t)count * 4);
    return true;
  }
  // The server's part of a marker's record (zone_part.h): what a marker's record keeps of a session as the conversation is at the marker (the ids are in the pieces now)
  bool zone_server(int h, uint32_t kind, int pos, int saved, size_t cap, std::vector<uint8_t>* out) {
    const Session* x = zone_session(h);
    if (!x) return false;
    zonepart::Input<fe::ImageSpan> in;
    in.key = zone_key_, in.owner = x->owner, in.used = x->used, in.epoch = x->ep.value, in.reported = x->ep.reported, in.t_used = x->t_used;
    in.h = x->h, in.factor = x->factor, in.pe_snap = x->pe_snap, in.pe_enc = x->pe_enc, in.end_lo = x->end_lo, in.end_clo = x->end_clo, in.end_w = x->end_w, in.end_dec_lo = x->end_dec_lo;
    in.len = x->len(), in.enc_snaps = &x->enc_snaps, in.img = &x->img.vec();
    return zonepart::build(in, kind == model::blockhead::kEnd, pos, saved, cap, out);
  }
  // While idle, the lines' conversations are saved as at a
  // planned stop, at most every --ssd-flush-s. No index is
  // written: a start reads the blocks (load_kept).
  void checkpoint() {
    if (!m_.state_disk_capacity()) return;
    const double t0 = now_s();
    if (t0 - ckpt_at_ < std::max(1, o_.ssd_flush_s) || m_.state_version() == ckpt_ver_) return;
    // a line's conversation as a planned stop keeps it, the line kept: its caches to its history's end and its end
    // bookmark (persist_ops), then every piece of it written (kStFlush), so a crash restarts it where the line stood
    std::vector<StateOp> fl;
    for (int s = 0; s < (int)slot_.size(); ++s)
      if (slot_[s] && !flying_.count(slot_[s]))
        if (Session* x = find(slot_[s])) {
          persist_slot(s, false);
          // with the imager the pieces are written by imaging, not kStFlush: the end bookmark persist_ops just made is imaged too
          // (split_note), so the next marker's record names it; without this, a crash restarts at the prompt's end (a marker names an end only
          // once it is imaged, store_core.cpp), losing the last reply's positions
          if (!o_.imager) fl.push_back({kStFlush, x->h, 0, 0});
          else split_note(x->h);
          x->flushed = x->used;
        }
    if (!fl.empty()) state(fl);
    ckpt_at_ = now_s(), ckpt_ver_ = m_.state_version();
  }

  // The disk tier's size the dashboard asked for (CONFIG ssd_gib), when no request is in flight or paused between turns:
  // a smaller size drops the conversations that need a piece past it (state_disk_resize; forget_evicted), and none of
  // them may be one a flight still uses. A size equal to the one in force (ssd_chosen_) changes nothing and still goes to every
  // rank, as the size in force itself: each drops its record of the size to grow back to (model/disk_want.h).
  void resize_idle() {
    if ((!ssd_pending_ && !ssd_chosen_) || !flying_.empty() || !rot_.empty() || !pfq_.empty()) return;
    const bool back = std::exchange(ssd_back_, false);
    const uint64_t cap = m_.state_disk_capacity();  // whole blocks: the size in force is the block-rounded one
    int64_t pend = ssd_pending_, chosen = ssd_chosen_;
    if (pend && lendpace::ssd_in_force(pend, cap)) chosen = pend, pend = 0;  // the size that waited is the size in force by now
    ssd_pending_ = 0, ssd_chosen_ = 0;
    const int32_t grains = lendpace::ssd_op_grains(pend, chosen, cap);
    state({{kStDiskSize, -1, grains, back ? -1 : 1}});  // 64 KiB grains, every rank alike
    ssd_kept_ = ssd_recorded();
    ssd_unkept_ = back ? ssd_kept_ != 0 : ssd_kept_ != (uint64_t)(uint32_t)grains << 16;
    if (!pend) return;
    forget_evicted();
    for (const auto& [k, x] : sess_) split_note(x.h);  // a smaller file drops the copies past its end
  }

  // The size chosen on the dashboard, as recorded beside this Spark's cache file (bytes; 0: none)
  uint64_t ssd_recorded() const { return m_.state_disk_path().empty() ? 0 : model::diskchoice::read(model::diskwant::base_of_spill(m_.state_disk_path())); }

  // The expert re-route the dashboard asked for (CONFIG lossy): one command, every rank alike (model::lossy_set), sent between
  // two commands, so no step mixes the two. Called at the top of the loop, right after the CONFIG is applied, where no command
  // runs on any rank: a decoding run paused for the waiting CONFIG (lend_pause_due) ended after its step, and its requests go on
  // in the next run with the new setting (lendpace::setting_now). `idle`: called from the idle branch.
  void lossy_apply(bool idle) {
    if (!lendpace::setting_now(lossy_want_ != model::lossy_on(), idle, !flying_.empty() || !rot_.empty() || !pfq_.empty())) return;
    Cmd c{};  // not state(): no digest line (the store does not change)
    c.op = kCmdState;
    c.n_ops = 1;
    c.ops[0] = StateOp{kStLossy, -1, lossy_want_ ? 1 : 0, 0};
    issue(c);
    std::printf("serve: the expert re-route is %s on every rank\n", model::lossy_on() ? "on (lossy)" : "off");
  }

  // While nothing runs: conversations idle for --ssd-flush-s get their pieces without an image written (once per use),
  // so an eviction or a planned stop writes nothing for them; conversations unused for --keep-days are dropped.
  // One command for all of them.
  void flush_idle() {
    ids_to_files();
    const double now = unix_now();
    std::vector<StateOp> v;
    int expired = 0;
    for (auto it = sess_.begin(); it != sess_.end() && v.size() < 64;) {
      Session& S = it->second;
      if (flying_.count(it->first)) {
        ++it;
        continue;
      }
      if (S.slot < 0 && keep_age_s_ > 0 && S.t_used > 0 && now - S.t_used > keep_age_s_) {  // a line's is kept
        v.push_back({kStFree, S.h, 0, 0});
        drop_ids(S);
        altmap::forget(alt_, S.owner, S.factor, it->first);
        ++sess_gen_;
        it = sess_.erase(it);
        ++expired;
        continue;
      }
      if (!o_.imager && o_.ssd_flush_s > 0 && S.flushed != S.used && now - S.t_used >= o_.ssd_flush_s) {  // the imager is the write-behind: nothing to flush
        v.push_back({kStFlush, S.h, 0, 0});
        S.flushed = S.used;
      }
      ++it;
    }
    if (v.empty()) return;
    state(v);
    if (expired) std::printf("serve: %d sessions unused for %.0f days dropped\n", expired, keep_age_s_ / 86400);
  }
  // Operations that move session x's working state (its slot's) into the store: its compressed caches as
  // far as its history goes, and its end snapshot. They act on its slot (the command's). `fork_restores_end`: a fork on x's line
  // restores x's end bookmark in the same command (resend::save_moves_end): the bookmark stays where it is. While a pass of x is paused between two layers
  // (paused_read), its slot's rings stand past E in the layers the pass has done and at E in the others: no bookmark is taken from them, and a fork goes on from the
  // older one or from a window snapshot, made from finished positions.
  void persist_ops(Session& x, std::vector<StateOp>& v, bool fork_restores_end = false) {
    const int E = (int)x.hist.size();
    const model::Model::StateInfo info = m_.state_info(x.h);
    if (info.saved < E) v.push_back({kStSave, x.h, info.saved, E});
    if (resend::save_moves_end(info.end_pos, E, fork_restores_end, pass_paused(&x) || !restartplan::ring_has(E, x.lo, x.w))) {
      v.push_back({kStSnapEnd, x.h, E, 0});
      x.end_lo = x.lo, x.end_clo = x.clo, x.end_w = x.w, x.end_dec_lo = x.dec_lo;
    }
  }
  // Slot s's session's state into the store, in a command of its own acting on s; `free`: the slot is let
  // go (its session then lives in the store only).
  void persist_slot(int s, bool free, const std::vector<int>& hold = {}) {
    Session* x = slot_[s] ? find(slot_[s]) : nullptr;
    if (free) {
      slot_[s] = 0;
      if (x) x->slot = -1;
    }
    std::vector<StateOp> v;
    if (x) persist_ops(*x, v);
    if (free) v.push_back({kStRelease, 0, s, 0});  // the slot's memory back to the pool, once its state is saved
    if (v.empty()) return;
    for (const int h : hold) v.push_back({kStPin, h, 0, 0});  // the store leaves these sessions alone while it makes room for this one's
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    c.n_ops = (int)v.size();
    std::copy(v.begin(), v.end(), c.ops);
    issue(c);
    if (x && (free || o_.imager)) split_note(x->h);  // its pieces, and its end bookmark, wait for their split or their copy
  }
  // The conversation `id` let go: its session at every factor (the primary and the alternates)
  void release(uint64_t id) {
    std::vector<uint64_t> keys{id};
    for (const int fa : {16, 32, 64}) {
      const auto a = alt_.find({id, fa});
      if (a == alt_.end()) continue;
      keys.push_back(a->second);
      alt_.erase(a);
    }
    for (const uint64_t k : keys) {
      const auto it = sess_.find(k);
      if (it == sess_.end() || (k != id && it->second.owner != id)) continue;
      std::vector<StateOp> v{{kStFree, it->second.h, 0, 0}};
      if (it->second.slot >= 0) v.push_back({kStRelease, 0, it->second.slot, 0}), slot_[it->second.slot] = 0;
      state(v);
      drop_ids(it->second);
      ++sess_gen_;
      sess_.erase(it);
    }
  }
  // `forks`: places prompts still wait to restart from (keep_forks)
  void thin(Session& s, const int32_t* forks, int n_forks) {
    if (!o_.snap_thin) return;
    const int E = (int)s.hist.size();
    auto gone = [&](int sn) {
      return sn != s.pe_snap && sn != s.pe_enc && std::find(forks, forks + n_forks, sn) == forks + n_forks && !winsnaps::wanted(sn, E, o_.snap_every, s.fork_snap);
    };
    std::vector<StateOp> v;
    for (const int sn : m_.state_info(s.h).snaps)
      if (gone(sn)) v.push_back({kStDropSnap, s.h, sn, 0});
    if (g_log_detail && !v.empty()) {
      std::printf("serve: bookmarks thinned at a turn's end, of %d positions:", E);
      for (const StateOp& o : v) std::printf(" %d", o.a);
      std::printf("\n");
    }
    s.enc_snaps.erase(std::remove_if(s.enc_snaps.begin(), s.enc_snaps.end(), gone), s.enc_snaps.end());
    if (!v.empty()) state(v);
  }
  // Sessions the store evicted to make room (an operation found its pool full) are gone here too.
  void forget_evicted() {
    std::vector<StateOp> v;
    for (const int h : m_.state_evicted())
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->second.h == h) {
          std::printf("serve: session %016llx evicted to make room\n", (unsigned long long)it->first);
          if (it->second.slot >= 0) v.push_back({kStRelease, 0, it->second.slot, 0}), slot_[it->second.slot] = 0;
          drop_ids(it->second);
          altmap::forget(alt_, it->second.owner, it->second.factor, it->first);
          ++sess_gen_;
          sess_.erase(it);
          break;
        }
    if (!v.empty()) state(v);  // a live session's slot memory goes back with it
  }
  // ---- the server's token ids past their cap (ids_mem.h; --ids-host-mib) ----
  // The bytes of the ids of every conversation in memory (the rest are only in the disk tier's pieces): what their buffers hold (idsmem::held_bytes).
  uint64_t ids_bytes() const {
    uint64_t b = 0;
    for (const auto& [id, s] : sess_) b += idsmem::held_bytes(s.hist);
    return b;
  }
  // The positions they hold, x 4 (STATS ids_host_bytes: the same measure in every build, so readings compare)
  uint64_t ids_positions_bytes() const {
    uint64_t b = 0;
    for (const auto& [id, s] : sess_) b += (uint64_t)s.hist.size() * idsmem::kIdBytes;
    return b;
  }
  // When the ids in memory pass the cap, the least recently used
  // idle conversations' ids are freed (idsmem::free_history), of
  // those wholly on the disk tier, on no line and in no flight;
  // a request's use reads them back (unspill). Called when idle
  // (no limit) and at every request's end: first what the
  // request brought in (end_need, end_files), then `budget`
  // bytes and `max_files` conversations; never `skip`, which
  // just ended.
  void ids_to_files(uint64_t budget = UINT64_MAX, uint64_t skip = 0, int max_files = INT_MAX, uint64_t need = 0, int need_files = 0) {
    const bool at_end = budget != UINT64_MAX;
    const uint64_t total = ids_bytes();
    if (total <= o_.ids_host_bytes) return;  // the common case at a request's end: one pass over the conversations, nothing more
    const double t0 = now_s();
    std::vector<idsmem::Cand> c;
    std::map<int, Session*> by_h;
    for (auto& [id, s] : sess_) {
      if (s.ids_out || s.slot >= 0 || flying_.count(id) || s.hist.empty() || (skip && (id == skip || s.owner == skip))) continue;
      if (!m_.state_ids_on_disk(s.h, s.hist.size())) continue;  // only a conversation that is wholly out of the store's memory and whose ids the disk tier's pieces hold
      c.push_back({s.h, std::max(s.used, s.ids_used), idsmem::held_bytes(s.hist) / idsmem::kIdBytes});
      by_h[s.h] = &s;
    }
    int n = 0;
    uint64_t moved = 0;
    for (const int h : idsmem::pick_out(std::move(c), total, o_.ids_host_bytes, budget, max_files, need, need_files)) {
      Session& s = *by_h.at(h);
      moved += idsmem::held_bytes(s.hist);
      histvec::ids_leave(s);
      ++ids_files_, ++n;
    }
    const double ms = 1e3 * (now_s() - t0);
    if (n && at_end && (g_log_detail || ms >= 5.0))
      std::printf("serve: the ids of %d conversations left memory at a request's end (%.1f MiB; they are in the disk tier's pieces) in %.1f ms; %.1f of %.1f MiB in memory\n", n, moved / 1048576.0, ms,
                  ids_bytes() / 1048576.0, o_.ids_host_bytes / 1048576.0);
  }
  // The ids of `x` are brought back in memory when they are out: read from its list-3 pieces (the disk tier's blocks), each piece's zone checked against the sum its head carries. Pieces that are not there as
  // written leave the history empty, so the conversation is freed and computed again from its prompt, and the line says so.
  bool need_ids(uint64_t key, Session& x) {
    if (!x.ids_out) return true;
    std::vector<int32_t> v;
    std::string why;
    if (m_.state_read_ids(x.h, x.ids_n, &v, &why)) {
      std::printf("serve: session %016llx: its ids read back from the disk tier's pieces (%zu positions)\n", (unsigned long long)key, v.size());
      histvec::ids_return(x, std::move(v));
      --ids_files_;
      return true;
    }
    std::printf("serve: session %016llx: its ids from the disk tier: %s; the conversation is freed\n", (unsigned long long)key, why.c_str());
    free_session(key);
    return false;
  }
  // A conversation freed whole by the ordinary path: its state in the store, its line (if any), its ids file, its entry.
  void free_session(uint64_t key) {
    const auto it = sess_.find(key);
    if (it == sess_.end()) return;
    std::vector<StateOp> v{{kStFree, it->second.h, 0, 0}};
    if (it->second.slot >= 0) v.push_back({kStRelease, 0, it->second.slot, 0}), slot_[it->second.slot] = 0;
    state(v);
    drop_ids(it->second);
    altmap::forget(alt_, it->second.owner, it->second.factor, key);
    ++sess_gen_;
    sess_.erase(it);
  }
  // The conversation is freed, so its ids are neither in memory nor in their file any more.
  void drop_ids(Session& x) {
    if (x.ids_out) --ids_files_;
    x.ids_out = false, x.ids_n = 0;
  }
  int64_t ids_files_ = 0;  // conversations whose ids are only in the disk tier's pieces now

  // Least recently used sessions out until the store fits the budget: spilled to the disk tier (one live
  // in a slot saved first, and the slot let go), or freed without one. Sessions in flight stay.
  void evict(uint64_t keep) {
    const bool disk = m_.state_disk_capacity() > 0;
    if ((o_.kv_split || o_.imager) && disk) return;  // a take evicts as the core does (clean pieces, writing nothing); no spill, which would wait for the image stream, on a request's path
    std::vector<StateOp> v;
    std::vector<uint64_t> out;
    size_t bytes = m_.state_bytes();
    while (bytes > budget_) {
      auto victim = sess_.end();
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->first != keep && !flying_.count(it->first) && std::find(out.begin(), out.end(), it->first) == out.end() &&
            (victim == sess_.end() || it->second.used < victim->second.used) &&
            !(disk && m_.state_info(it->second.h).on_disk))
          victim = it;
      if (victim == sess_.end()) break;
      const size_t b = m_.state_info(victim->second.h).bytes;
      std::printf("serve: %s session %016llx (%.1f MiB, %zu positions)\n", disk ? "spill" : "evict",
                  (unsigned long long)victim->first, b / 1048576.0, victim->second.len());
      bytes -= std::min(bytes, b);
      if (disk) {
        if (victim->second.slot >= 0) persist_slot(victim->second.slot, true);  // what it holds live goes with it
        v.push_back({kStSpill, victim->second.h, 0, 0});
        out.push_back(victim->first);
        continue;
      }
      v.push_back({kStFree, victim->second.h, 0, 0});
      if (victim->second.slot >= 0) v.push_back({kStRelease, 0, victim->second.slot, 0}), slot_[victim->second.slot] = 0;
      drop_ids(victim->second);
      altmap::forget(alt_, victim->second.owner, victim->second.factor, victim->first);
      ++sess_gen_;
      sess_.erase(victim);
    }
    if (!v.empty()) state(v);
    forget_evicted();  // dropped from the disk tier to make room
  }
  // A request's session (or a fork's base) that was spilled comes back to the store before its plan
  // sees it. The slots' sessions stay where they are (every command pins them).
  // The read-back has a budget (kStUnspill's count): the lists that must come back, then what the admission found spare for
  // bookmarks (pool_rules.h restore_budget), so that it leaves the numbers the request's reservation takes next (it is made
  // after this): a request admitted on its need finds it. `need` and `keep` are the request's, as mem_ok is asked.
  void unspill(const fe::SubmitHeader& h, int fac, int need, const std::set<uint64_t>& keep, const PromptRef& pr, bool join_now = true) {
    uint64_t id = h.session_id;
    Session* x = find_at(id, fac, &id);
    if (!x && h.base_session_id) id = h.base_session_id, x = find_at(id, fac, &id);
    if (!x) return;
    if (!need_ids(id, *x)) return;  // the ids of a conversation a request uses are in memory before its plan reads them (a lost file frees it)
    x->ids_used = clock_;  // read now: a fork's base keeps its ids in memory like a conversation that runs (its `used` is the store's, unchanged)
    const uint64_t base = bk(h, fac);
    if (!o_.imager) split_forget(x->h);  // a request names it: it is not split meanwhile
    if (m_.image_todo(x->h) == 0) none_bare(*x);
    const model::Model::StateInfo si = m_.state_info(x->h);
    join_incomplete_ = false;
    if (si.split && join_now) {  // its quarter slots come back first: whole numbers before anything reads or writes them
      const RestoreAsk ra = restore_ask(h.session_id, base, need, pr);
      const bool mine = ra.found && ra.src_id == id;
      int64_t budget = m_.state_info(x->h).slots;  // not the request's conversation (a stop's spill): every slot, a number each
      if (mine) {
        // the count of this join (a read-back's rule): the lists that must come back, then what the admission found spare for
        // bookmarks (its own bookmarks' numbers included), read once in the pass that makes the reservation; each command carries what is left, never 0 (0 is no limit)
        MemCache mc;
        const int s = x->slot >= 0 ? x->slot : pick_slot(keep, need, h.session_id, base, pr);
        int64_t have = 0, want = 0;
        mem_sums(s >= 0 ? s : 0, need, keep, h.session_id, base, &mc, &have, &want, pr);
        if (s < 0) have = want;
        budget = model::rules::join_budget(ra.split, ra.bookmarks, have, want);
        give_back((int)std::min<int64_t>(budget, (int64_t)ra.split + ra.bookmarks) + ra.on_disk, {}, h.session_id, base, -1, 0, "a conversation joined", false);
      }
      join_back(*x, mine ? ra.upto : INT_MAX, id, budget);
      join_incomplete_ = mine && lists_split(x->h, ra.upto) > 0;  // the request is not begun on a conversation still split below `upto`
    }
    if (!join_now) return;  // a deferred return's units read the SSD's lists too (join_unit); its bookmarks and the rest are this call's, from pf_begin
    if (!si.on_disk) return;
    const double t0 = now_s();
    int64_t cap = 0, room = (int64_t)m_.state_restore_chunks(x->h), asked = 0;  // 0: no limit; asked: the lists the count said can come back
    int upto = 0;           // > 0: the read-back is commands of at most J pieces below this position (--kv-split cache); 0: one command, as with --kv-split off
    bool nothing_below = false;  // a fork at position 0 reads nothing: its base's pieces all lie above it
    {
      MemCache mc;
      const int s = x->slot >= 0 ? x->slot : pick_slot(keep, need, h.session_id, base, pr);
      int64_t have = 0, want = 0;
      mem_sums(s >= 0 ? s : 0, need, keep, h.session_id, base, &mc, &have, &want, pr);
      const int back = mc.ask.on_disk;  // the lists below the need (a fork: below its fork point) that must come back
      asked = back;
      if (s < 0) have = want;           // no slot to count against: the lists only
      cap = model::rules::restore_budget(back, have, want);
      if (cap > 0) room = std::min(room, cap);
      if (o_.kv_split) {  // no command of a return handles more than J pieces: the request's own point, or all of it for a conversation no request names
        const bool mine = mc.ask.found && mc.ask.src_id == id;
        upto = mine ? mc.ask.upto : INT_MAX;
        if (upto <= 0) upto = 0, nothing_below = true;
      }
    }
    // room for what comes back: idle lines let their conversations go first (they stay in the pool, now evictable), as
    // room_for does for a request's own need, so that the read-back does not find the pool held by idle lines. What
    // running requests hold is left: the read-back takes what fits (and never what a running request was reserved)
    if (o_.imager && upto > 0 && m_.state_unspill_left(x->h, upto) == 0) return;  // nothing at or below the request's point is only on the SSD: the request asks once, not again for a tail it does not read
    if (!nothing_below) give_back(room, {}, h.session_id, base, -1, 0, "a conversation read back", false);  // a restart at 0 reads nothing: no room is asked for
    int d_in = 0, d_disk = 0;
    m_.state_list_numbers(x->h, INT_MAX, &d_in, &d_disk);
    const uint64_t sum_cuts0 = m_.state_sum_cuts();
    const double t_rb = now_s();
    int commands = 0;
    if (upto > 0) {  // units of at most J pieces; each carries what is left of the count (the numbers it may take), and the last one of a
                     // spent count says so (a < 0) so that the core cuts where the count ended, as one command did
      const uint64_t taken0 = m_.split_stats().unspill_taken;
      int64_t left = cap;
      for (; commands < 100000;) {
        const int todo = m_.state_unspill_left(x->h, upto);
        if (todo == 0) break;
        const int32_t a = cap > 0 ? (left > 0 ? (int32_t)std::min<int64_t>(left, 1 << 30) : -1) : 0;
        state({{kStUnspill, x->h, a, upto}});
        ++commands;
        m_.drain();
        left = cap - (int64_t)(m_.split_stats().unspill_taken - taken0);
        if (a < 0 || m_.state_unspill_left(x->h, upto) >= todo) break;  // the count ran out (and was cut), or nothing moved
      }
    } else if (!nothing_below) {
      state({{kStUnspill, x->h, (int32_t)cap, 0}});
      m_.drain();
      commands = 1;
    }
    {  // the count paid for these lists: a read-back that is refused is a count that disagrees with the core's (rules::spare)
      int a_in = 0, a_disk = 0;
      m_.state_list_numbers(x->h, INT_MAX, &a_in, &a_disk);
      jc_.learn_disk(1e3 * (now_s() - t_rb), std::max(0, a_in - d_in));  // the per-piece time of a read from the SSD, the lists that came back
      const int64_t want_back = std::min<int64_t>(asked, d_disk);
      if (model::rules::readback_refused(cap, want_back, std::max(0, a_in - d_in), m_.state_sum_cuts() != sum_cuts0))
        std::printf("serve: BUG: a read-back the count paid for was refused (budget %lld, %lld lists asked, %d back)\n", (long long)cap,
                    (long long)want_back, std::max(0, a_in - d_in));
    }
    if (commands > 1) std::printf("serve: session %016llx read back in %d commands of at most %d pieces\n", (unsigned long long)id, commands, o_.kv_join_pieces);
    const model::Model::StateInfo back = m_.state_info(x->h);  // what came back: the room decides how much
    std::printf("serve: session %016llx back from disk: %.1f MiB of %.1f MiB, %zu positions, restart point %d of %d, in %.1f ms%s\n",
                (unsigned long long)id, back.bytes / 1048576.0, si.disk_bytes / 1048576.0, x->len(), back.restart,
                si.restart, 1e3 * (now_s() - t0), cap > 0 ? (" (budget " + std::to_string(cap) + " numbers)").c_str() : "");
    forget_evicted();
  }

  // The earliest position a restart of s could start from (its snapshots, its end), for the log; -1:
  // none
  int first_restart(const Session& s) const {
    const model::Model::StateInfo info = m_.state_info(s.h);
    int r = info.end_pos;
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (r < 0 || q < r) r = q;
    }
    return r;
  }

  // The restart point for continuing session s (its state live or stored) after a common prefix of p,
  // for a prompt of n positions (restart_plan.h).
  Plan choose(const Session& s, bool live, int p, int n, bool other, bool end) const { return restartplan::choose(s, m_.state_info(s.h), live, p, n, o_.ced, other, end); }
  bool runs_up() const {  // DSGB10_RUN_UP=0: a changed conversation goes on from a bookmark or its start (a test control)
    static const bool on = [] {
      const char* e = std::getenv("DSGB10_RUN_UP");
      const bool v = !(e && *e && std::atoi(e) == 0);
      if (!v) std::printf("serve: DSGB10_RUN_UP=0: a changed conversation is read again from the bookmark before the change\n");
      return v;
    }();
    return on && o_.ced;
  }
  // The kept end of a prompt with p positions in common with s (-1: none)
  keptend::Table kept_;
  static_assert(keptend::kPrompts == model::Model::kPromptEnds);
  int kept_row(const Session& s, const std::vector<int32_t>& prompt, const std::vector<fe::ImageSpan>& spans, int p) const {
    const size_t n = prompt.size();
    if (p != (int)n - 1 || s.hist.size() < n || s.hist[n - 1] != prompt[n - 1] || (!spans.empty() && (size_t)spans.back().start + spans.back().rows >= n)) return -1;
    return kept_.row(s.end_mark, (int)n);
  }
  // the same, where flight f may start from it
  int kept_end(const Session& s, const Flight& f, bool resume, int p) const {
    return resume || (f.rq.h.flags & fe::kFlagPromptLp) || s.end_mark.ablit != f.sp.ablit ? -1 : kept_row(s, f.rq.prompt, f.rq.spans, p);
  }

  // The one way a sampled token reaches its client and the response (the prompt's first token, decode_one's and the batch's runs,
  // drafts and copy rows included: they all come here). A row with no token (refusal::sample_end) is not sent: the flight is marked
  // to end kError (its DONE text, its conversation dropped at finish) and false comes back; the caller stops the request.
  // more: the step's next row is this request's too
  [[nodiscard]] bool emit(Flight& f, const model::SampleOut& o, int row, bool more = false) {
    if (const refusal::Why w = refusal::sample_end(o.row[row].token, (int32_t)model::kVocab); w.stops()) {
      f.sample_failed = true, f.err = w.text;
      return false;
    }
    tokens(f.rq, o, row, more);
    f.out.push_back(o.row[row].token);
    return true;
  }
  // The TOKENS frame of row `row` (only emit() calls it; it sends no row without a token either)
  void tokens(const Request& rq, const model::SampleOut& o, int row, bool more) {
    if (refusal::sample_end(o.row[row].token, (int32_t)model::kVocab).stops()) return;
    const bool lp = rq.h.flags & fe::kFlagLogprobs;
    const int nt = lp ? std::min<int>({(int)rq.h.n_top_logprobs, model::ops::kTopLogprobs, o.n_top}) : 0;
    const fe::TokensHeader t{rq.h.req_id, 1, (lp ? fe::kTokLogprobs : 0u) | (nt ? fe::kTokTop : 0u) | (more ? fe::kTokMore : 0u)};
    const uint32_t id = (uint32_t)o.row[row].token;
    Frame f(fe::kTokens);
    f.add(&t).add(&id);
    if (lp) f.add(&o.row[row].logprob);
    note_token();
    for (int k = 0; k < nt; ++k) {
      const fe::TopLogprob x{(uint32_t)o.top_id[row][k], o.top_lp[row][k]};
      f.add(&x);
    }
    io_.send(rq.conn, f.take());
  }

  // A request that waits for memory says so (wait_note.h): a line when the wait begins, one when its reason changes and one every 30 s,
  // each with a kWait frame for a front-end that reads it. Nothing here ends the request or limits the wait.
  void wait_say(Request& rq, uint32_t kind, const std::string& text) {
    const double t = now_s();
    const waitnote::Said w = waitnote::note(rq.wait, kind, text, t);
    if (w == waitnote::Said::Nothing) return;
    const unsigned long long id = rq.h.req_id;
    const int secs = (int)(t - rq.wait.since);
    if (w == waitnote::Said::Began)
      std::printf("serve: req %llu WAITS for %s: %s\n", id, waitnote::kind_name(kind), text.c_str());
    else
      std::printf("serve: req %llu still waits (%d s) for %s: %s\n", id, secs, waitnote::kind_name(kind), text.c_str());
    send_wait(rq, kind, (uint32_t)secs, text);
  }
  // The wait is over (the request goes on, or ends): one line with how long it lasted, and the frame that clears the row
  void wait_end(const Request& rq, const char* how) {
    uint32_t kind = 0;
    double secs = 0;
    if (!waitnote::end(rq.wait, now_s(), &kind, &secs)) return;
    std::printf("serve: req %llu waited %d s for %s; %s\n", (unsigned long long)rq.h.req_id, (int)secs, waitnote::kind_name(kind), how);
    send_wait(rq, fe::kWaitNone, (uint32_t)secs, "");
  }
  void send_wait(const Request& rq, uint32_t kind, uint32_t secs, const std::string& text) {
    std::vector<char> b = frames::wait_frame(rq.conn->version, rq.h.req_id, kind, secs, text);
    if (!b.empty()) io_.send(rq.conn, std::move(b));
  }
  // Once a second: the requests that wait say it again when 30 s have passed since their last line
  double waits_at_ = 0;
  void waits_tick() {
    const double t = now_s();
    if (t - waits_at_ < 1) return;
    waits_at_ = t;
    for (Request& rq : wait_)
      if (rq.wait.waits()) wait_say(rq, rq.wait.kind, rq.wait.text);
    for (Flight& f : rot_)
      if (f.rq.wait.waits()) wait_say(f.rq, f.rq.wait.kind, f.rq.wait.text);
  }

  // `tail`: the history entry's epoch and size (a request that ran); none: no DoneTail in the frame
  void done(const Request& rq, uint32_t reason, uint32_t cached, uint32_t sent, double t_start, double t_first,
            std::string err = "", const fe::DoneTail* tail = nullptr) {
    // ended by the server's stop before it sent a token: its client may ask for it again (refusal.h stop_unavailable)
    if (refusal::stop_unavailable(reason, sent) && Io::stopping(rq)) reason = fe::kUnavailable, err = "the server is stopping", tail = nullptr;
    const double t_end = now_s();
    if (t_first <= 0) t_first = t_end;
    img_ask_.ended(rq.h.session_id, rq.h.req_id);
    wait_end(rq, reason == fe::kCancelled ? "it was cancelled" : "it ended");
    fe::DoneHeader d{};
    d.req_id = rq.h.req_id;
    d.reason = reason;
    d.prompt_tokens = (uint32_t)rq.len();
    d.cached_tokens = cached;
    d.completion_tokens = sent;
    d.queue_us = us(t_start - rq.t_recv);
    d.prefill_us = us(t_first - t_start);
    d.decode_us = us(t_end - t_first);
    d.error_len = (uint32_t)err.size();
    io_.send(rq.conn, frames::done_frame(rq.conn->version, d, tail, err));
    if (g_log_detail && (rq.lcp.computed || rq.lcp.kept))  // a request that asked for its common prefix while it was counted (restore_ask; lcp_memo.h)
      std::printf("serve: req %llu common prefix: computed %llu times, taken from the kept value %llu times\n", (unsigned long long)rq.h.req_id,
                  (unsigned long long)rq.lcp.computed, (unsigned long long)rq.lcp.kept);
    if (!err.empty()) std::printf("serve: request %llu: %s\n", (unsigned long long)rq.h.req_id, err.c_str());
    lease_close(rq.conn, rq.h.req_id);  // its lease ends with it, whatever the end (and with it what may encode)
  }

  // kFlagPrefix: the request's prompt built from the history entry its epoch names (prefix.h), once. False when it cannot be (DONE
  // kPrefixGone: nothing is done, and the front-end sends the whole prompt).
  bool build_prompt(Request& rq) {
    const prefix::Ask a{rq.h.session_id, rq.h.base_session_id, rq.epoch, rq.n_prefix};
    const int fac = factor_for((int64_t)rq.n_prefix + (int64_t)rq.prompt.size());
    std::vector<int32_t> whole;
    const prefix::Gone g = prefix::build<Session>(
        a, fac, rq.prompt, &whole, [&](uint64_t id, int f, uint64_t* key) { return find_at(id, f, key); },
        [&](uint64_t key, Session& x) { return need_ids(key, x); });
    if (g != prefix::Gone::kNone) {
      done(rq, fe::kPrefixGone, 0, 0, now_s(), 0, prefix::gone_text(g));
      Io::forget(rq);
      return false;
    }
    if (g_log_detail)
      std::printf("serve: req %llu: a prompt of %zu ids: %u of the history of %016llx and %zu of its own\n", (unsigned long long)rq.h.req_id,
                whole.size(), rq.n_prefix, (unsigned long long)(rq.h.base_session_id ? rq.h.base_session_id : rq.h.session_id), rq.prompt.size());
    rq.prompt = std::move(whole);
    rq.h.n_prompt = (uint32_t)rq.prompt.size();  // DONE and the log count the whole prompt
    rq.built = true;
    rq.alike_of = 0;  // other ids than were compared
    return true;
  }

  // Whether a pulling request's read reaches no image, told at its admission from the history the server holds (pull::reads_no_image): the session's, else its
  // base's, never while a request of the session is in flight (it rewrites the history), and a prompt not built yet covers its prefix. The restart is chosen at
  // the begin: one lower than this that reaches an image takes the work areas there (pf_begin).
  bool read_reaches_no_image(const Request& rq) {
    const int n = (int)rq.len();
    const bool in_flight = flying_.count(rq.h.session_id) > 0;
    const Session* src = nullptr;
    if (rq.pulling && !rq.spans.empty() && !in_flight && n >= 1) {
      const int fac = factor_for((int64_t)n);
      src = find_at(rq.h.session_id, fac);
      if (!src && rq.h.base_session_id) src = find_at(rq.h.base_session_id, fac);
    }
    static const std::vector<fe::ImageSpan> none;
    return pull::told_no_image(rq.pulling, rq.spans, in_flight, src != nullptr, rq.built, (int)rq.n_prefix, src ? (int)src->hist.size() : 0,
                               src && rq.built ? lcp(src->hist, rq.prompt) : 0, n, src ? src->img : none);
  }

  // A submit: held while its session is in flight (a session's requests run one at a time); waiting while
  // no slot can be had (every slot's session in flight, and no time-slicing); else started.
  uint64_t rescued_req_ = 0;  // the waiting request the idle engine last took off the queue
  // `front`: the request comes off the head of the waiting queue (nothing waits ahead of it).
  void admit(Request&& rq, bool front = false) {
    if (!rot_.empty()) silence_.begin(now_s());
    if (Io::cancelled(rq)) {  // its client left (or the server stops) while it queued: nothing is made for it
      done(rq, fe::kCancelled, 0, 0, now_s(), 0);
      return Io::forget(rq);
    }
    if ((rq.h.flags & fe::kFlagImages) && !rq.refuse.empty()) {  // rows sent as rows with a value that is not finite (refusal::rows_refused)
      const refusal::Why why = refusal::refused(fe::kRefused, rq.refuse);
      done(rq, why.reason, 0, 0, now_s(), 0, why.text);
      return Io::forget(rq);
    }
    if (rq.h.flags & fe::kFlagPixels) {  // pixels.h: a frame the engine will not run, or a request the encoder cannot take
      // with --leases the work areas are taken at first use: no areas yet is a wait (below), not a refusal
      const int vs = m_.vision_state();
      const refusal::Why why = refusal::pixel_refused(rq.refuse, o_.leases && vs == 2 ? 1 : vs, pixels::kNoEncoder);
      if (why.stops()) {
        done(rq, why.reason, 0, 0, now_s(), 0, why.text);
        return Io::forget(rq);
      }
    }
    if (!rq.spans.empty()) {  // the image rows a request may take: this engine's --max-image-rows (said in kCaps; the start check sized for it)
      uint64_t rows = 0;
      for (const fe::ImageSpan& sp : rq.spans) rows += sp.rows;
      if (rows > o_.max_image_rows) {
        const refusal::Why why = refusal::refused(fe::kRefused, "the request's images take " + std::to_string(rows) + " image rows, over the " +
                                                                    std::to_string(o_.max_image_rows) + " this engine takes (--max-image-rows)");
        done(rq, why.reason, 0, 0, now_s(), 0, why.text);
        return Io::forget(rq);
      }
    }
    // image memory lent per request (protocol 9): a pixel request runs only on its lease's final size,
    // held; it waits for it here, never in the reader. A front-end below protocol 9 gets its images refused.
    if (lease::images_refused(o_.leases, (rq.h.flags & fe::kFlagPixels) != 0, (rq.h.flags & fe::kFlagImages) != 0, frames::has_lease(rq.conn->version))) {
      const refusal::Why why = refusal::refused(fe::kRefused, (rq.h.flags & fe::kFlagImages)
                                                                  ? "this engine lends image memory per request: images must come as pixels, not as encoded rows"
                                                                  : "this engine lends image memory per request: the front-end must speak protocol 9");
      done(rq, why.reason, 0, 0, now_s(), 0, why.text);
      return Io::forget(rq);
    }
    if (o_.leases && (rq.h.flags & fe::kFlagPixels)) {
      const uint64_t ck = conn_key(rq.conn);
      lease_conns_[ck] = rq.conn;
      if (!table_.has(ck, rq.h.req_id)) lease_stages();  // its kStages, read before its SUBMIT, may not be taken yet
      rq.needs_areas = lease::needs_areas(rq.must_encode, read_reaches_no_image(rq));  // a read that reaches no image owes the encoder nothing: its work areas are not taken for it
      switch (table_.admit(ck, rq.h.req_id, rq.pulling, pull::kWindowBytes, m_.vision_state() == 1, rq.needs_areas)) {
        case lease::Admit::NoLease: {  // no lease (never staged, refused, ended): it ends now, never waits
          const refusal::Why why = refusal::refused(fe::kError, "no image memory lease for this request (protocol 9: its kStage must come first and be granted)");
          done(rq, why.reason, 0, 0, now_s(), 0, why.text);
          return Io::forget(rq);
        }
        case lease::Admit::ChargeBug: {  // its lease grew after the SUBMIT while it waited here (no pull slot to fail yet): it ends now
          const refusal::Why why = refusal::refused(fe::kError, "image memory asked for after the request began");
          done(rq, why.reason, 0, 0, now_s(), 0, why.text);
          return Io::forget(rq);
        }
        case lease::Admit::Wait:  // its lease, and the encoder's work areas (taken at first use: lease_tick)
          wait_say(rq, fe::kWaitLease, rq.needs_areas && m_.vision_state() != 1 ? "the image encoder's work areas are being taken" : "its image memory is being lent");
          return lease_wait_.push_back(std::move(rq));
        case lease::Admit::SmallE: {  // its pull slots are its E's: a charge bug
          const refusal::Why why = refusal::refused(fe::kError, "image memory asked for after the request began: its lease's E does not hold its read's window");
          done(rq, why.reason, 0, 0, now_s(), 0, why.text);
          return Io::forget(rq);
        }
        case lease::Admit::Go:  // it may encode until its read ends (or its end)
          break;
      }
    }
    if (flying_.count(rq.h.session_id)) return held_.push_back(std::move(rq));
    if (vit_gated(rq)) return wait_.push_back(std::move(rq));  // an image of another request is between its blocks: it waits for the last block
    if (!rq.built && !build_prompt(rq)) return;  // kFlagPrefix: the prompt, once, from the history as it is after the session's request in flight
    // a pulling request is counted for no image rows here: its rows are taken image by image as its read encodes them, each counted then
    // (img_grow), or at its begin for a whole read (pf_begin)
    if (!rq.pulling) note_image_ask(rq);
    const PromptRef rq_pref = ask_of(rq);
    const Session* cs = find_at(rq.h.session_id, factor_for((int64_t)rq.prompt.size()));  // its session at its factor
    const int need = need_clamped(rq);
    const uint64_t sid = rq.h.session_id;
    uint64_t base = bkr(rq);
    if (const int fac = factor_for((int64_t)rq.prompt.size()); fac > kBaseFactor && (int)rq.prompt.size() < ctx_limit()) {
      std::vector<int> own;  // the request's own conversation and its base: the window takes them last, not never
      if (cs) own.push_back(cs->h);
      if (const Session* b = base ? find(base) : nullptr) own.push_back(b->h);
      const int w = ensure_window(fac, own, {}, rq.h.req_id);
      if (w == kWinWait) {
        wait_say(rq, fe::kWaitWindow, win_why_);
        return wait_.push_back(std::move(rq));
      }
      if (w == kWinRefuse || w == kWinNoRoom) {
        const refusal::Why why = refusal::window_refused(w == kWinNoRoom, window_of(fac));
        done(rq, why.reason, 0, 0, now_s(), 0, why.text);
        return Io::forget(rq);
      }
      // making the window may have evicted conversations (no disk tier): cs points at one that is gone
      cs = find_at(rq.h.session_id, fac);
    }
    const auto blocked = [&] {
      return (!cs || cs->slot < 0 || !fits(cs->slot, need) || !mem_ok(cs->slot, need, {}, sid, base, nullptr, rq_pref)) && pick_slot({}, need, sid, base, rq_pref) < 0;
    };
    if (blocked()) {
      if (!(flying_.empty() && pfq_.empty() && rot_.empty() && (front || wait_.empty())) || imager_work()) {  // running requests hold the rest, or images are still to be made
                                                                                                          // that free what it needs (never answered "cannot hold" while they are): it waits
        const RestoreAsk ask = restore_ask(sid, base, need, rq_pref);
        std::printf("serve: req %llu waits for a slot: %d positions need %d numbers; its stored conversation holds %d in the pool "
                    "and needs %d back; %d free and unreserved, %lld more can be given back (the request's own conversation "
                    "excepted), of %d numbers in the pool\n",
                    (unsigned long long)rq.h.req_id, need, m_.slot_chunks_for(0, need), ask.in_pool, ask.on_disk, m_.slot_uncommitted(),
                    (long long)giveable({}, sid, base, false), m_.slot_chunks_total());
        wait_say(rq, fe::kWaitSlot, "no line can be had for " + std::to_string(need) + " positions: their numbers do not fit the pool now");
        return wait_.push_back(std::move(rq));
      }
      // Idle: waiting cannot free more memory.
      const int64_t rows = img_extra(sid);
      const uint64_t base_was = rq.h.base_session_id;
      const bool fits = rescue(rq, need, base, blocked, rows <= 0);
      imgroom::Act a = imgroom::Act::Go;
      if (!fits && rows > 0) {
        cs = find_at(sid, factor_for((int64_t)rq.prompt.size()));
        a = count_short(need, sid, base, rq_pref, cs ? cs->slot : -1);
      }
      const imgroom::Idle answer = imgroom::idle_answer(fits, rows, a);
      rq.h.base_session_id = imgroom::base_after(answer, base_was, rq.h.base_session_id);
      switch (answer) {
        case imgroom::Idle::Start: break;
        case imgroom::Idle::TooLong: return;
        case imgroom::Idle::Refuse: {
          const refusal::Why why = refusal::refused(fe::kUnavailable, "the store has no memory for this request's images now");
          done(rq, why.reason, 0, 0, now_s(), 0, why.text);
          return Io::forget(rq);
        }
        case imgroom::Idle::Again:
          rescued_req_ = 0, img_admit_at_ = now_s() + 1.0;
          wait_say(rq, fe::kWaitPool, "its images' rows need numbers the store is freeing");
          return wait_.push_front(std::move(rq));
      }
    }
    wait_end(rq, "it goes on");
    start(std::move(rq));
  }

  // A request that cannot be admitted in an idle engine: first
  // its own conversation's window bookmarks go, oldest first;
  // then a fork is read cold; what still does not fit is
  // answered with the numbers. false: answered.
  template <class Blocked>
  bool rescue(Request& rq, int need, uint64_t& base, Blocked&& blocked, bool answer = true) {
    const uint64_t sid = rq.h.session_id;
    const unsigned long long req = (unsigned long long)rq.h.req_id;
    if (Session* own = find_at(sid, factor_for((int64_t)rq.prompt.size()))) {
      int dropped = 0;
      // only bookmarks that hold numbers, oldest first, and only when all of them together would make it fit
      const std::vector<std::pair<int, int>> sn = m_.state_snap_numbers(own->h);
      int s0 = own->slot;
      for (int t = 0; s0 < 0 && t < (int)slot_.size(); ++t)
        if (fits(t, need)) s0 = t;
      std::vector<size_t> plan;
      if (s0 >= 0) {
        MemCache mc;
        int64_t have = 0, want = 0;
        mem_sums(s0, need, {}, sid, base, &mc, &have, &want, ask_of(rq));
        std::vector<int> held;
        for (const auto& p : sn) held.push_back(p.second);
        plan = model::rules::rescue_drops(have, want, held);
      }
      for (const size_t i : plan) {
        const int pos = sn[i].first;
        if (!blocked()) break;
        state({{kStDropSnap, own->h, pos, 0}});
        own->enc_snaps.erase(std::remove(own->enc_snaps.begin(), own->enc_snaps.end(), pos), own->enc_snaps.end());
        if (own->pe_snap == pos) own->pe_snap = -1;
        if (own->pe_enc == pos) own->pe_enc = -1;
        ++dropped;
      }
      if (dropped)
        std::printf("serve: req %llu: %d window bookmarks of its conversation dropped to fit the pool (%d numbers)\n", req, dropped,
                    m_.slot_chunks_total());
    }
    const bool cold = blocked() && base;
    if (cold) rq.h.base_session_id = 0, base = 0;
    const bool fits_now = !blocked();
    if (cold && (fits_now || answer)) std::printf("serve: req %llu: its base does not fit the pool beside it: the request is read cold\n", req);
    if (fits_now) return true;
    if (!answer) return false;
    char msg[200];
    std::snprintf(msg, sizeof msg, "the pool of %d numbers cannot hold this request: %d positions need %d numbers", m_.slot_chunks_total(), need,
                  m_.slot_chunks_for(0, need));
    std::printf("serve: req %llu: %s\n", req, msg);
    done(rq, fe::kTooLong, 0, 0, now_s(), 0, msg);
    Io::forget(rq);
    return false;
  }

  // A request checked, then its flight's first run.
  void start(Request&& rq) {
    Flight f;
    f.rq = std::move(rq);
    const fe::SubmitHeader& h = f.rq.h;
    f.t_start = now_s();
    const int n = (int)f.rq.prompt.size();
    f.fac = factor_for(n);  // the smallest factor whose window holds the prompt
    FacBusy busy_fac(fac_busy_);  // its window stays open while the request is set up (it is in no queue yet)
    busy_fac.add(f.fac);
    const refusal::Why why = refusal::check_start({f.rq.prompt, f.rq.spans, ctx_limit(), h.session_id, h.max_new_tokens, f.rq.stop.size(),
                                                   (size_t)kMaxStop, h.temperature, h.top_p, (int32_t)model::kVocab});
    if (why.stops() || Io::cancelled(f.rq)) {
      done(f.rq, why.stops() ? why.reason : fe::kCancelled, 0, 0, f.t_start, 0, why.text);
      return Io::forget(f.rq);
    }
    if (fe::ablit_slot(h.flags) > (uint32_t)m_.ablit_slots()) {  // a variant this engine did not load: never run it as stock
      char msg[160];
      std::snprintf(msg, sizeof msg, "this engine has no abliteration variant %u (it loaded %d)", fe::ablit_slot(h.flags), m_.ablit_slots());
      done(f.rq, fe::kRefused, 0, 0, f.t_start, 0, msg);
      return Io::forget(f.rq);
    }
    f.sp.temperature = refusal::temperature_floor(h.temperature);  // DeepSeek's max(T, 1e-5); 0 greedy
    f.sp.top_p = h.top_p;
    // the Gumbel-path bit rides in top_k (model.h gsample_top_k); the client's value never reaches the bit's own pattern
    f.sp.top_k = model::gsample_top_k(model::ops::client_top_k(h.top_k), h.temperature, h.top_p, (h.flags & fe::kFlagSeed) != 0);
    f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
    // a request that wants logprobs keeps the full head (the certified head gives the argmax, not the partition sum)
    if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
#ifdef DSGB10_DEV
    {  // DSGB10_FORCE_NTOP, development builds: top logprobs always
      static const int force_ntop = getenv("DSGB10_FORCE_NTOP") ? atoi(getenv("DSGB10_FORCE_NTOP")) : 0;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
    }
#endif
    f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
    f.sp.ablit = (float)fe::ablit_slot(h.flags);  // the runtime abliteration slot on this request (--ablit)
    for (const fe::ImageSpan& sp : f.rq.spans) f.img.rows += sp.rows;
    flying_.insert(h.session_id);
    JoinAsk ja;
    // with interleaving off only a pulling request's rows are counted: whether its read reaches an image not here (read_of)
    const int rows = il_.on ? rows_to_compute(f, false, &ja) : f.rq.pulling ? rows_to_compute(f) : 0;
    // a long prompt: read in pieces, between the decoders' windows; a pulling request wanted whole whose images are not here: its images
    // encoded ahead as units of their own, then its whole read (a whole read never waits for pixels)
    const pull::Read how = read_of(f, rows, !il_.on || (!ja.deferred && whole_now(f, rows) && !behind_base(f.rq, nullptr)));  // behind its base it is queued, however short
    if (how != pull::Read::kWhole) {
      auto L = std::make_unique<Long>();
      L->brief = il::brief_reader(il_, rows, image_read(f, rows), m_.vision_beside_sms() > 0);
      L->ahead = L->r.ahead = how == pull::Read::kAhead;
      L->f = std::move(f);
      L->rows = rows;
      L->ja = ja;
      L->joining = ja.deferred;
      note_read_allowance(*L);
      cb_grant_.moved(L->f.rq.h.req_id);  // it moved: out of wait_, a long prompt now (a run ended for its begin later is a new grant)
      enqueue_long(std::move(L));
      return;
    }
    read_now(std::move(f), rows);
  }
  // A request read whole now (go()), then decoding; one that waits for the pool goes back to the front of wait_
  void begin_whole(Flight&& f) {
    const bool beside = il_.burst_gap && !rot_.empty();
    const Begin b = go(f, false);
    if (b == Begin::Began && beside) budget_ran_ = true;
    if (b == Begin::Began) decodes_now(std::move(f));
    else if (b == Begin::Waits) back_to_wait(f);
  }
  // Its prompt is read: it decodes in the next run.
  void decodes_now(Flight&& f) {
    cb_grant_.moved(f.rq.h.req_id);
    wait_end(f.rq, "it goes on");  // it may have been told to wait
    f.t_paused = now_s();
    f.t_tok = f.t_first > 0 ? f.t_first : f.t_paused;
    f.wt = turns::Wait{false, f.t_tok};  // ties behind older waits
    f.burst_member = il_.burst_gap == 2 && !rot_.empty() && burst_on();
    enter_rot(std::move(f));
    stalled_ = false;
  }
  // Its begin waits for the pool: back to the front of its queue.
  void back_to_wait(Flight& f) {
    flying_.erase(f.rq.h.session_id);
    wait_say(f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
    wait_.push_front(std::move(f.rq));
    start_wait_.stuck(now_s());
  }

  // ---- short prompts read together (il::group_takes, Model::prefill_group) ----
  // Requests that wait when a prompt begins are read in its pass, where the limits and the gap allow.
  struct Long;
  struct Gather {
    std::vector<std::unique_ptr<Long>> x;     // in the order they came
    std::vector<std::unique_ptr<Long>> other;  // begun, not for this pass
    il::Group sum;
    std::set<uint64_t> sessions;
    bool open = true;
  };
  Gather* gather_ = nullptr;  // the group in the making
  il::GroupCost group_cost_;

  static bool groups_on() {  // DSGB10_PF_GROUP=0: one prompt a pass
    static const bool on = [] {
      const char* e = std::getenv("DSGB10_PF_GROUP");
      const bool v = !(e && *e && std::atoi(e) == 0);
      if (!v) std::printf("serve: DSGB10_PF_GROUP=0: prompts that wait at the same moment are read one after another\n");
      return v;
    }();
    return on;
  }
  // f's prompt from pos on, as il::group_takes asks for it
  il::GroupCand group_cand(const Flight& f, int pos, bool resume, const std::set<uint64_t>& in) const {
    const int n = (int)f.rq.prompt.size();
    const uint64_t base = f.rq.h.base_session_id;
    il::GroupCand c;
    c.rows = n - pos;
    c.text = !resume && !f.run_up && f.rq.spans.empty() && !f.rq.pixel && !f.rq.pulling && !(f.rq.h.flags & fe::kFlagPromptLp);
    c.stepped = stepped(n, c.rows);
    c.marked = n / o_.snap_every != pos / o_.snap_every;
    c.one_stage = !o_.ced && c.rows >= kReplay;
    c.factor = f.fac, c.ablit = f.sp.ablit;
    c.base_in = base && in.count(base) > 0;
    return c;
  }
  // The time the gap leaves a pass; infinite when nobody decodes.
  double group_room(const Flight& f, int more) const {
    if (rot_.empty()) return INFINITY;
    return il::room_ms(il_, std::max(run_edge_ms(f), edge_of(decoders_now() + more)), spent_ms());
  }
  bool group_takes(const il::Group& g, const il::GroupCand& c, const Flight& f) const {
    return groups_on() && il_.on && !paused_on(0) && il::group_takes(g, c, il_cost_, group_cost_, group_room(f, g.prompts + 1), model::Model::kGroupMax, m_.group_rows_cap());
  }

  void read_now(Flight&& f, int rows) {
    Gather own;
    Gather& g = gather_ ? *gather_ : own;
    const il::GroupCand c = group_cand(f, (int)f.rq.prompt.size() - rows, false, g.sessions);
    const bool kept = gather_ && rows == 1 && starts_kept(f);
    if (!kept && !group_takes(g.sum, c, f)) {
      if (!gather_) return begin_whole(std::move(f));
      flying_.erase(f.rq.h.session_id);  // admitted again after this pass
      ready_.push_front(std::move(f.rq));
      g.open = false;
      return;
    }
    auto x = std::make_unique<Long>();
    x->f = std::move(f), x->rows = rows, x->brief = true, x->r.whole = true;
    const Begin b = pf_begin(x->f, false, g.sessions, x->r);
    if (b == Begin::Waits) back_to_wait(x->f), g.open = false;
    if (b == Begin::Began && gather_ && x->r.end >= 0) return answer_kept(*x);
    if (b == Begin::Began) {
      x->begun = true;
      const il::GroupCand now = group_cand(x->f, x->r.pos, false, g.sessions);
      const bool in = x->r.end < 0 && now.text && ((!kept && now.rows == c.rows) || group_takes(g.sum, now, x->f));  // a kept end reads nothing
      g.sessions.insert(x->f.rq.h.session_id);
      if (in) g.sum.add(now);
      (in ? g.x : g.other).push_back(std::move(x));
    }
    if (gather_) return;
    gather_ = &g;
    while (!g_stop && g.open && !g.x.empty() && g.sum.prompts < model::Model::kGroupMax && !join_active() && !return_holds()) {
      if (burst_step_due()) break;  // the decoders come first
      if (!rot_.empty() && group_cost_.ms(il_cost_, g.sum.prompts, g.sum.rows, g.sum.last_rows) > group_room(g.x.front()->f, g.sum.prompts)) break;  // no time left in the gap
      Event e;
      if (!ready_.empty()) {
        Request rq = std::move(ready_.front());
        ready_.pop_front();
        admit(std::move(rq));
      } else if (!io_.submit_waiting() || !io_.pop(e, 0)) {
        break;
      } else if (e.release) {
        if (flying_.count(e.session)) later_.insert(e.session);
        else release(e.session);
      } else {
        burst_.arrival_taken();
        if (!e.rq.conn->dead) admit(std::move(e.rq));
      }
    }
    gather_ = nullptr;
    std::vector<Long*> in;
    for (const auto& y : g.x) in.push_back(y.get());
    if (in.empty()) {  // the first is read in any case
      for (const auto& y : g.other) in.push_back(y.get());
    } else {
      group_queued(in, g.sum, g.sessions);
      for (auto& y : g.other) seat(std::move(y));
    }
    read_group(in, g.sum);
  }
  // A prompt begun outside the queue becomes a reader of it.
  void seat(std::unique_ptr<Long> x) {
    x->r.whole = false, x->arrival = ++long_seq_;
    if (pfq_.empty() || !pfq_.front()->begun) return pfq_.push_front(std::move(x));
    Long* const q = x.get();
    enqueue_long(std::move(x));
    seat(q);
  }
  void seat(Long* q) {  // a place beside the front, if there is one
    if (pfq_.front().get() == q || push_ == q || brief_ == q) return;
    if (!push_) push_ = q;
    else if (!brief_) brief_ = q;
  }

  // Whether f's prompt has a kept end to start from.
  bool starts_kept(const Flight& f) {
    const Session* const own = find_at(f.rq.h.session_id, f.fac);
    const Session* const src = own || !f.rq.h.base_session_id ? own : find_at(f.rq.h.base_session_id, f.fac);
    if (!src) return false;
    const int n = (int)f.rq.prompt.size(), p = std::min(lcp_img(*src, f.rq.prompt, f.rq.spans), n - 1);
    return kept_end(*src, f, false, p) >= 0 && choose(*src, src->slot >= 0 && !pass_paused(src), p, n, !own, true).end;
  }
  // A begun prompt with a kept end: its first token, then it decodes.
  void answer_kept(Long& x) {
    pf_piece(x.r, 1, x.r.cap);
    if (pf_end(x.r)) decodes_now(std::move(x.f));
  }

  // Brief readers of the queue that fit g's pass, the fewest rows first.
  void group_queued(std::vector<Long*>& g, il::Group& sum, std::set<uint64_t> sessions) {
    std::set<uint64_t> in;
    for (const Long* x : g) in.insert(x->f.rq.h.session_id);
    for (const auto& y : pfq_)
      if (y->begun) sessions.insert(y->f.rq.h.session_id);
    std::vector<Long*> c;
    std::vector<il::BurstCand> v;
    for (const auto& y : pfq_) {
      if (!y->brief || y->resume || y->joining || y->ahead || y->r.end >= 0 || reads_images(*y) || y->r.mid_rows > 0 || std::find(g.begin(), g.end(), y.get()) != g.end()) continue;
      c.push_back(y.get()), v.push_back({y->begun ? rows_left(y->r) : y->rows, y->arrival, y->passed, true});
    }
    for (int i; (i = il::burst_pick(v)) >= 0;) {
      if (sum.prompts >= model::Model::kGroupMax) break;  // the pass is full
      Long& q = *c[(size_t)i];
      const int v_rows = std::exchange(v[(size_t)i].rows_left, 0);  // asked once
      const int pos = q.begun ? q.r.pos : (int)q.f.rq.prompt.size() - q.rows;
      const bool kept = !q.begun && q.rows == 1 && starts_kept(q.f);
      if (kept ? group_cost_.ms(il_cost_, sum.prompts, sum.rows, sum.last_rows) > group_room(q.f, sum.prompts) : !group_takes(sum, group_cand(q.f, pos, false, in), q.f)) continue;
      if (!q.begun) {
        const double t0 = now_s();
        if (base_reads(q) || !il::begin_fits(pick_slot(sessions, need_long(q), q.f.rq.h.session_id, bkf(q.f), ask_of(q.f.rq)) >= 0, q.jw, t0)) continue;
        q.f.t_start = t0;
        const Begin b = pf_begin(q.f, false, sessions, q.r);
        if (b == Begin::Ended) {
          drop_long(&q);
          continue;
        }
        if (b == Begin::Waits) {
          q.jw.stuck(t0), q.start_waited = true;
          wait_say(q.f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
          continue;
        }
        q.begun = true, q.start_waited = false, cb_grant_.moved(q.f.rq.h.req_id);
        burst_began(q);
        wait_end(q.f.rq, "it goes on");
        if (q.r.end >= 0) {
          answer_kept(q);
          drop_long(&q);
          continue;
        }
        sessions.insert(q.f.rq.h.session_id);
      }
      const il::GroupCand now = group_cand(q.f, q.r.pos, false, in);
      if ((kept || !now.text || now.rows != v_rows) && !group_takes(sum, now, q.f)) {  // it restarts elsewhere: read alone
        seat(&q);
        continue;
      }
      sum.add(now), g.push_back(&q);
      in.insert(q.f.rq.h.session_id);
    }
  }

  // Reads the prompts of g in one pass; then they decode.
  // unit: note_unit
  void read_group(std::vector<Long*>& g, il::Group sum, bool unit = false) {
    if (std::any_of(g.begin(), g.end(), [](const Long* x) { return Io::cancelled(x->f.rq); })) {  // its client has gone
      std::vector<Long*> stay;
      sum = {};
      for (Long* x : g) {
        if (Io::cancelled(x->f.rq)) {
          whole_rest(x->r);
          drop_long(x);
        } else {
          sum.add(group_cand(x->f, x->r.pos, false, {}));
          stay.push_back(x);
        }
      }
      g.swap(stay);
    }
    if (g.empty()) return;
    const bool beside = il_.burst_gap && !rot_.empty();
    std::vector<uint8_t> on(g.size(), 0);  // goes on to decode
    if (g.size() == 1) {
      on[0] = whole_rest(g[0]->r);
    } else {
      const double t0 = now_s(), est = group_cost_.ms(il_cost_, sum.prompts, sum.rows, sum.last_rows);
      std::vector<model::GroupPrompt> p(g.size());
      for (size_t k = 0; k < g.size(); ++k) {
        const Reader& r = g[k]->r;
        p[k].slot = r.s, p[k].a = r.pos, p[k].M = r.n - r.pos, p[k].ced = r.ced, p[k].sp = g[k]->f.sp;
      }
      Cmd c{};
      c.op = kCmdPrefillGroup;
      c.slot = p[0].slot, c.n = (int)p.size();
      const bool watch = memwatch::chunk_ride_due(mem_watch_on(), now_s(), watch_at_);
      c.flags = watch ? kPfWatch : 0;
      issue(c);
      wd_.started = now_s();
      bcast_payload(ring_, p.data(), p.size() * sizeof(p[0]), 0);
      if (watch) mem_watch_note(watch_over(), ids_bytes());
      const uint64_t n = run_group(m_, c, p);
      if (watch) {
        watch_at_ = now_s();
        watch_line("in a group's pass");
      }
      publish();
      const model::SampleOut first = m_.wait(n);
      const double ms = 1e3 * (now_s() - t0);
      pass_ran(g[0]->r, ms);
      for (const Long* x : g) part_read(x->f.rq.h.req_id);
      std::string ids;
      for (size_t k = 0; k < g.size(); ++k) {
        Reader& r = g[k]->r;
        r.first = first, r.first_row = (int)k, r.last_row = (int)k, r.sampled = sampled_ + (k == 0), sampled_ = r.sampled;
        r.tu->pending = true, ++r.tu->chunks, r.tu->group = (int)g.size();
        r.S->w = std::max(r.S->w, r.n);
        pf_read(r, r.n - r.pos);
        ids += " " + std::to_string(g[k]->f.rq.h.req_id);
      }
      for (size_t k = 0; unit && k < g.size(); ++k) note_unit(g[k]->f.rq.h.req_id, 1, ms), brief_reqs_.insert(g[k]->f.rq.h.req_id);
      for (size_t k = 0; k < g.size(); ++k) on[k] = pf_first(g[k]->r);  // first tokens go out before the pass's tail
      for (size_t k = 0; k < g.size(); ++k)
        if (on[k]) on[k] = pf_rest(g[k]->r);
      const bool all_on = std::find(on.begin(), on.end(), 0) == on.end();  // else a request's end lies in it
      const double taught = all_on ? 1e3 * (now_s() - t0) : ms;
      const bool replay = std::any_of(p.begin(), p.end(), [](const model::GroupPrompt& x) { return x.ced; });
      group_cost_.observe(il_cost_, sum.prompts, sum.rows, sum.last_rows, taught, replay);
      std::printf("serve: %zu prompts read by one pass: %d rows in %.1f ms (the plan %.0f), req%s; %s %.1f ms\n", g.size(), sum.rows, ms, est, ids.c_str(), replay ? "learned from" : "not learned from", taught);
    }
    if (beside) budget_ran_ = true;
    for (size_t k = 0; k < g.size(); ++k) {
      if (on[k]) decodes_now(std::move(g[k]->f));
      drop_long(g[k]);
    }
  }

  // The rows a request's prompt would compute: after the restart point its session (or base) offers now. A resume's
  // prompt is the request's and the tokens it sent.
  int rows_to_compute(Flight& f, bool resume = false, JoinAsk* ja = nullptr) {
    const fe::SubmitHeader& h = f.rq.h;
    std::vector<int32_t> cont;
    if (resume) cont = f.rq.prompt, cont.insert(cont.end(), f.out.begin(), f.out.end());
    const std::vector<int32_t>& prompt = resume ? cont : f.rq.prompt;
    const PromptRef pref{&prompt, &f.rq.spans, &f.rq.lcp};
    const int n = (int)prompt.size();
    forget_evicted();
    // a split conversation's return: back to back with the request's own work when it fits a decode step's gap (or nobody decodes),
    // else the request is read as a long prompt whose first units are the join commands; a pool that does not give its SSD lists now
    // leaves it units, which wait for the room while the decoders run (il::return_deferred)
    bool join_now = true;
    if (o_.kv_split && ja) {
      // the session's ids are read first (unspill below reads them in any case): with them out its history is empty and restore_ask cannot plan, so the units of a
      // kept session's deferred return would be bounded by the need, not by where its restart reads
      uint64_t idk = h.session_id;
      Session* xs = find_at(h.session_id, f.fac, &idk);
      if (!xs && h.base_session_id) idk = h.base_session_id, xs = find_at(h.base_session_id, f.fac, &idk);
      if (xs) need_ids(idk, *xs);
      const JoinAsk a = join_ask(h.session_id, f.fac, bk(h, f.fac), need_now(f), pref);
      if (a.found && il::return_asks(a.back, a.exch, a.disk) && il::join_in_units(a.est_ms, o_.kv_join_whole_ms, run_edge_ms(f), il_.gap_ms, decoders_now() > 0) &&
          il::return_deferred(a.disk, a.disk == 0 || il::return_fits(a.disk, return_room(h.session_id, bk(h, f.fac)))))
        *ja = a, ja->deferred = true, join_now = false;
      else if (a.found) *ja = a;
    }
    unspill(h, f.fac, need_now(f), {}, pref, join_now);
    if (o_.kv_split && ja && join_incomplete_) {  // the back-to-back join stopped for want of a number: the rest are units, whatever the estimate said
      *ja = join_ask(h.session_id, f.fac, bk(h, f.fac), need_now(f), pref);
      ja->deferred = true;
    }
    const Session* src = find_at(h.session_id, f.fac);
    const bool other = !src;
    if (!src && h.base_session_id) src = find_at(h.base_session_id, f.fac);
    if (!src) return n;
    const int p = std::min(lcp_img(*src, prompt, f.rq.spans), n - 1);
    const bool live = src->slot >= 0 && !pass_paused(src);
    Plan pl = choose(*src, live, p, n, other, kept_end(*src, f, resume, p) >= 0);
    if (runs_up() && !scored(f)) pl = restartplan::run_up(pl, live, m_.state_info(src->h).saved, p, n);
    f.run_up = pl.from >= 0;
    return std::max(1, n - pl.first());
  }

  size_t decoders_now() const { return il::decoders_beside(rot_.size(), pass_taken_); }
  // The flights in the turns that decode (il::decodes): not parked on the SSD, not waiting for the pool, a line or a window
  size_t decoding_now() const {
    size_t n = 0;
    for (const Flight& f : rot_) n += il::decodes(f.parked, f.rq.wait.waits());
    return n;
  }
  // A return waits for the pool and holds arrivals back (il::return_holds), so that nothing admitted takes the room its unit waits for
  bool return_holds() const {
    for (const auto& L : pfq_)
      if (il::return_holds(il::join_waits(L->joining, L->jw))) return true;
    return false;
  }
  // A credit to the decoders (il::credit): `add_ms` more owed, for their wait up to now
  void owe(double add_ms) { il::credit(owed_ms_, owed_upto_, add_ms, now_s()); }
  double step_ms() const {
    return turns::decoders_step_ms(std::min<size_t>(decoders_now(), model::ops::kMaxSess), last_step_ms_, last_step_n_);
  }

  // With pixels the run's edge, else one step
  double run_edge_ms(const Flight& f) const { return il::read_edge_ms(f.rq.pixel, step_ms(), edge_ms(step_ms())); }
  // The decoders' silence across the units of requests read in pieces beside them (il::Edge): the last TOKENS before a unit and the first
  // after it. `pend_`: the unit whose silence is open.
  il::Edge edge_;
  double edge_ms(double step_ms) const { return il_.edge_measured ? start_need(decoders_now()) : edge_.value(step_ms); }
  // What a read leaves a run of n replies, a row for each
  double start_need(size_t n) const { return runstart::read_leaves_ms(first_ms(n), edge_.ms + edge_.margin()); }
  // The replies' window beside a brief read: one step's time
  double least_window_ms() const { return il_.edge_measured ? next_first().ms : edge_.value(step_ms()); }
  il::Silence silence_;
  bool in_run_ = false;  // a decoding run is going on
  struct Pend {
    uint64_t req = 0;
    int kind = -1;  // 0 an encode unit, 1 a row piece; -1 none
  } pend_;
  struct UnitStat {
    int n[2] = {0, 0};
    double longest_ms[2] = {0, 0}, silence_ms[2] = {0, 0};
    double edge_sum = 0;
    int edge_n = 0;
  };
  std::map<uint64_t, UnitStat> unit_stats_;
  // A unit of request `req` of unit_ms ran beside decoders: its silence is read at the next token
  void note_unit(uint64_t req, int kind, double unit_ms) {
    if (rot_.empty() || !silence_.tok) return;
    unit_stats_[req].n[kind]++;
    unit_stats_[req].longest_ms[kind] = std::max(unit_stats_[req].longest_ms[kind], unit_ms);
    const double oldest = il::oldest_tok(decoders_runnable());
    silence_.read(now_s(), unit_ms, oldest);
    pend_ = {req, kind};
  }
  void note_token() {
    double sil = 0, reads = 0;
    if (silence_.token(now_s(), in_run_, il_.edge_measured, &sil, &reads)) {
      UnitStat& u = unit_stats_[pend_.req];
      u.silence_ms[pend_.kind] = std::max(u.silence_ms[pend_.kind], sil);
      u.edge_sum += std::max(0.0, sil - reads), u.edge_n++;
      edge_.observe(sil, reads + (il_.edge_measured ? start_ms_ : start_more_));
    }
  }
  // the log lines on reads beside replies
  il::BesideLog beside_;
  void part_read(uint64_t req) {
    if (il::BesideRead* const b = beside_.of(req)) ++b->parts;
  }
  void beside_lines() {
    if (beside_.v.empty()) return;
    beside_.close(
        [&](double to) { return std::any_of(rot_.begin(), rot_.end(), [&](const Flight& f) { return il::decodes(f.parked, f.rq.wait.waits()) && f.t_tok > 0 && f.t_tok < to; }); },
        [](const il::BesideRead& b) {
          std::printf("serve: req %llu beside replies: %d rows in %d parts, %d windows, %d from kept drafts, the longest silence %.0f ms\n", (unsigned long long)b.req, b.rows, b.parts, b.windows,
                      b.kept, b.longest_ms);
        });
  }
  // one line a request that was read in pieces beside decoders (at its end)
  void unit_line(uint64_t req) {
    const bool brief = brief_reqs_.erase(req) > 0;
    const auto it = unit_stats_.find(req);
    if (it == unit_stats_.end()) return;
    const UnitStat& u = it->second;
    if (g_log_detail && u.n[0] + u.n[1] > 0)
      std::printf("serve: req %llu read in pieces beside decoders%s: %d encode units (longest %.1f ms, longest silence across one %.1f ms), %d row pieces "
                  "(longest %.1f ms, longest silence across one %.1f ms), the run edge %.1f ms mean (now %.1f ms)\n", (unsigned long long)req,
                  brief ? ", a brief reader (the run's edge between its pieces)" : "", u.n[0],
                  u.longest_ms[0], u.silence_ms[0], u.n[1], u.longest_ms[1], u.silence_ms[1], u.edge_n ? u.edge_sum / u.edge_n : 0.0,
                  edge_ms(step_ms()));
    unit_stats_.erase(it);
  }
  // Whether a request with `rows` rows to compute counts as an image request (pull::image_read): images left from its restart on, or a
  // begin that found some below the restart it was counted from (Flight::img_found)
  bool image_read(const Flight& f, int rows, bool resume = false) const {
    return pull::image_read(f.rq.spans, f.img_found ? 0 : (int)(f.rq.prompt.size() + (resume ? f.out.size() : 0)) - rows);
  }
  // The device time of a request's whole read while sessions decode (0: nobody decodes), text or image (il::whole_read_ms, the gap rule):
  // its rows, plus the encode of the images its rows need (a pixel request: the unwritten ones whose spans end after the restart position)
  double whole_ms(const Flight& f, int rows, bool resume = false) const {
    if (decoders_now() == 0) return 0.0;
    double enc = 0;
    if (f.rq.pixel && image_read(f, rows, resume)) {
      const int q = (int)(f.rq.prompt.size() + (resume ? f.out.size() : 0)) - rows;
      enc = vitsched::encode_ms(vit_imgs(f), q, enc_cost_);
    }
    return il::whole_read_ms(cost_of(f), rows, true, image_read(f, rows, resume), enc + last_extra_ms(f, rows));
  }
  static bool scored(const Flight& f) { return (f.rq.h.flags & fe::kFlagPromptLp) != 0; }
  const il::Cost& cost_of(const Flight& f) const { return scored(f) ? score_cost_ : il_cost_; }
  double last_extra_ms(const Flight& f, int rows) const { return o_.ced && rows >= kReplay ? cost_of(f).last_extra_ms() : 0.0; }

  // Whether a request is read whole now (il::read_whole_now).
  // set: the row set of a read that has begun
  bool whole_now(Flight& f, int rows, bool resume = false, int set = -1) {
    f.whole_set = set >= 0 ? set : rows_set_of((f.rq.h.flags & fe::kFlagPromptLp) != 0, rows);
    if (turns::whole_on_standing(f.whole_set, paused_on(1) != nullptr)) f.whole_set = 0;
    if (goes_in_parts(f, rows, resume) || paused_on(f.whole_set)) return false;
    if (il_.burst_gap && !rot_.empty()) {
      const double sp = spent_ms(), edge = std::max(run_edge_ms(f), burst_edge_ms());
      if (il::read_whole(il_, rows, whole_ms(f, rows, resume), edge + sp)) return true;
      return il::short_turn_whole(budget_ran_, sp) && il::read_whole_now(il_, cost_of(f), rows, image_read(f, rows, resume), whole_ms(f, rows, resume), edge, step_ms(), false, last_extra_ms(f, rows));
    }
    const bool b = il::burst_for(resume, (int)ready_.size() + (io_.submit_waiting() ? 1 : 0), briefs_unbegun(), false);
    return il::read_whole_now(il_, cost_of(f), rows, image_read(f, rows, resume), whole_ms(f, rows, resume), run_edge_ms(f), step_ms(), b, last_extra_ms(f, rows));
  }
  // The gap's budget: time spent since the decoders' last run, the next run's edge, the runnable sessions.
  std::vector<il::Decoder> decoders_runnable() const {
    std::vector<il::Decoder> d;
    d.reserve(rot_.size());
    for (const Flight& f : rot_) d.push_back({f.t_tok, il::decodes(f.parked, f.rq.wait.waits()) && !(il_.burst_gap == 2 && f.burst_member)});
    return d;
  }
  double spent_ms() const {
    if (rot_.empty() || (il_.burst_gap == 2 && !decoding_established())) return 0.0;
    return il::spent_since_ms(now_s(), decoders_runnable());
  }
  double burst_edge_ms() const { return edge_of(decoders_now() + 1); }
  // The edge before a run of n replies
  double edge_of(size_t n) const { return il_.edge_measured ? start_need(n) : edge_.value(plan_step_ms(n)); }
  bool decoding_established() const {
    for (const Flight& f : rot_)
      if (!f.burst_member) return true;
    return false;
  }
  bool burst_on_beside(const Long& x) {
    for (const auto& y : pfq_)
      if (y.get() != &x && il::burst_reads(burst_reader_state(*y))) return true;
    return false;
  }
  bool burst_on() {
    for (const auto& x : pfq_)
      if (il::burst_reads(burst_reader_state(*x))) return true;
    return false;
  }
  il::BurstReader burst_reader_state(const Long& x) {
    il::BurstReader b;
    b.brief = x.brief, b.begun = x.begun || x.joining;
    if (!b.brief) return b;
    if (b.begun) {
      b.waits = x.begun ? x.r.pending >= 0 && (x.r.room || pull_waits(x)) : il::join_waits(x.joining, x.jw);
      return b;
    }
    bool beside = true;
    std::set<uint64_t> keep;
    for (const auto& y : pfq_)
      if (y->begun) keep.insert(y->f.rq.h.session_id), beside = beside && may_read_beside(*y, x);
    b.can_begin = beside && !x.start_waited && il::begin_fits(pick_slot(keep, need_long(x), x.f.rq.h.session_id, bkf(x.f), ask_of(x.f.rq)) >= 0, x.jw, now_s());
    return b;
  }
  // Places for the prompts waiting behind `rq`'s read
  void keep_forks(const forkplace::Piece& piece, uint64_t base, const Request& rq) {
    const std::initializer_list<const std::deque<Request>*> lines{&ready_, &held_, &wait_, &lease_wait_};
    forkplace::keep_waiting(piece, base, rq, pfq_, lines, [&](auto&& each) { io_.each_submit(each); });
  }
  // Whether `w` waits for its base, being read or queued among the long
  // prompts in front of `before` (null: all). Asked again at every pass.
  bool behind_base(const Request& w, const Long* before) {
    const uint64_t b = w.h.base_session_id;
    if (!b) return false;
    for (const auto& x : pfq_) {
      if (x.get() == before) return false;
      const Request& rq = x->f.rq;
      if (rq.h.session_id != b) continue;
      if (x->begun ? x->r.pending >= 0 && (x->r.room || pull_waits(*x)) : x->start_waited) return false;  // the base itself waits, for pixels, room or a line: nobody waits behind it
      return il::waits_for_base(forkplace::alike(rq, w), x->begun ? std::max(x->r.pos, x->r.up.first) : 0);
    }
    return false;
  }
  bool base_reads(Long& q) { return !q.begun && !q.joining && !q.resume && behind_base(q.f.rq, &q); }
  // The reader of the next piece under the gap's budget: the begun brief reader with the fewest rows left.
  Long& burst_reader(Long& def) {
    if (!il_.burst_gap || rot_.empty()) return def;
    std::vector<Long*> c;
    std::vector<il::BurstCand> v;
    for (Long* x : {brief_, push_, pfq_.empty() ? nullptr : pfq_.front().get()})
      if (x && x->begun && x->brief && !reads_images(*x) && !x->ahead && !x->joining && !pull_waits(*x) &&
          std::find(c.begin(), c.end(), x) == c.end())
        c.push_back(x), v.push_back({rows_left(x->r), x->arrival, x->passed, true});
    const int i = il::burst_pick(v);
    return i < 0 ? def : *c[(size_t)i];
  }
  void burst_began(const Long& x) {
    if (!il_.burst_gap) return;
    for (auto& y : pfq_)
      if (y.get() != &x && !y->begun && y->arrival < x.arrival) ++y->passed;
  }
  int briefs_unbegun() const {
    int n = 0;
    for (const auto& x : pfq_) n += il::counts_in_burst(x->brief, x->begun, x->joining, x->resume, x->start_waited, x->ahead);
    return n;
  }
  // A burst (il::burst): a brief reader that waits unbegun is read whole now, as an arrival read whole is (a resume's, a joining one or
  // one stuck waiting for the pool stays queued). At most one a pass, not during a join, not while the decoders are owed time
  // (il::brief_whole_pass); its rows are counted again first (its conversation may have let go of what it gave back when it was
  // queued) and it is read whole only if those rows still allow it; the read is owed to the decoders as an admission's is.
  void briefs_whole() {
    if (il_.burst_gap) return;  // the gap's budget reads a burst's prompts in its units, none whole by itself
    if (!il::burst((int)ready_.size() + (io_.submit_waiting() ? 1 : 0), briefs_unbegun(), true)) return;
    int read = 0;
    for (size_t i = 0; i < pfq_.size();) {
      Long& q = *pfq_[i];
      if (!il::counts_in_burst(q.brief, q.begun, q.joining, q.resume, q.start_waited, q.ahead) || &q == push_ || &q == brief_ || base_reads(q)) {
        ++i;
        continue;
      }
      if (!il::brief_whole_pass(join_active() || return_holds(), !rot_.empty(), owed_ms_, read)) return;  // a return waiting for the pool holds it as a join does
      const bool decoders = !rot_.empty();
      const double t0 = now_s();  // from the re-count on: it can read a conversation back (unspill), time the decoders wait
#ifndef PICO_BURST_UNGUARDED
      JoinAsk ja;
      const int rows = rows_to_compute(q.f, false, &ja);
      if (!q.join_settled) q.rows = rows;  // a settled join keeps the count its join was settled with
      if (ja.deferred || !whole_now(q.f, rows)) {
        const bool was_brief = q.brief;
        if (!q.join_settled) q.ja = ja, q.joining = ja.deferred;
        q.brief = il::brief_reader(il_, rows, image_read(q.f, rows), m_.vision_beside_sms() > 0);
        if (decoders) owe(il::window_ms(il_, 1e3 * (now_s() - t0)));  // what the re-count took
        if (was_brief && !q.brief) {
          std::unique_ptr<Long> L = std::move(pfq_[i]);
          pfq_.erase(pfq_.begin() + (std::ptrdiff_t)i);
          enqueue_long(std::move(L));
          continue;  // pfq_[i] is the next one now (a long prompt is placed after every brief reader: never at or before i)
        }
        ++i;
        continue;
      }
#endif
      Flight f = std::move(q.f);
      pfq_.erase(pfq_.begin() + (std::ptrdiff_t)i);
      pfq_left();
      f.t_start = now_s();  // its prefill starts here: its wait in the queue is queue time, as a reader's begin counts it
      {
        FacBusy busy_fac(fac_busy_);  // its window stays open while it is set up (it is in no queue now), as start() keeps it
        busy_fac.add(f.fac);
        begin_whole(std::move(f));
      }
      if (decoders) owe(il::window_ms(il_, 1e3 * (now_s() - t0)));  // the decoders' window for this whole read
      ++read;
    }
  }

  // One pass of the scheduler while long prompts exist (il::next): admit one request, begin the front long prompt,
  // read a piece of it, or give the decoders their window
  void il_pass() {
    briefs_whole();  // a burst: the brief readers waiting unbegun are read whole (the burst rule)
    if (pfq_.empty()) return;
    beside_sweep();  // every reader's done jobs out of the encoder's output slots, whichever reader runs
    // a front reader that waits for its next image's pixels or room computes nothing: the first queued prompt that can begin is begun as
    // the front in its place, and the waiting reader becomes the second reader, which reads first again once its pixels or room come
    // (il::front_yields: a prompt of any length is not held behind a read that waits). The prompt is begun here, beside
    // the waiting reader (its line kept), and moved to the front only once it began (il::yield_swaps): one that waits
    // stays queued and the waiting reader stays the front, so it reads, ends, times out and is cancelled as any front does.
    if (pfq_.size() > 1 && pfq_.front()->begun) {
      Long& W = *pfq_.front();
      const bool w_waits = il::front_waits(W.r.pending >= 0, W.r.room, pull_waits(W));  // pixels that came since its last unit: no yield
      for (size_t i = 1; i < pfq_.size() && i < 8; ++i) {
        Long& q = *pfq_[i];
        const bool beside = may_read_beside(W, q);
        const std::set<uint64_t> keep{W.f.rq.h.session_id};
        if (!il::front_yields(true, w_waits, push_ != nullptr, q.begun, q.joining, beside, !q.begun && !q.joining && beside &&
                              il::begin_fits(pick_slot(keep, need_long(q), q.f.rq.h.session_id, bkf(q.f), ask_of(q.f.rq)) >= 0, q.jw, now_s()) && !base_reads(q)))
          continue;
        const double t0 = now_s();
        if (!q.resume) q.f.t_start = t0;  // its prefill starts here: its wait in the queue is queue time, as BeginReader counts it
        Begin b = Begin::Waits;
#ifdef DSGB10_TEST_FAULTS
        // pull_serve_test yieldwait: the first N begins of a yielded prompt answer Waits, as a begin does where the count and the pool
        // disagree (the state il::yield_swaps guards, reached at will)
        static int yield_waits = [] { const char* w = std::getenv("DSGB10_YIELD_WAITS"); return w ? std::atoi(w) : 0; }();
        if (yield_waits > 0) --yield_waits;
        else
#endif
          b = pf_begin(q.f, q.resume, keep, q.r);
        if (b == Begin::Ended) {
          drop_long(&q);  // it ended at its start
        } else if (!il::yield_swaps(b == Begin::Began)) {
          q.jw.stuck(t0), q.start_waited = true;
          wait_say(q.f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
        } else {
          q.begun = true, q.start_waited = false, cb_grant_.moved(q.f.rq.h.req_id);
          burst_began(q);
          wait_end(q.f.rq, "it goes on");
          std::printf("serve: req %llu begins as the front reader while req %llu waits for %s\n", (unsigned long long)q.f.rq.h.req_id,
                      (unsigned long long)W.f.rq.h.req_id, W.r.lend_wait ? "the room its lent line needs" : W.r.room ? "the store's room" : W.r.twin_wait ? "the same image's encode" : "its pixels");
          std::unique_ptr<Long> x = std::move(pfq_[i]);
          pfq_.erase(pfq_.begin() + (std::ptrdiff_t)i);
          pfq_.push_front(std::move(x));
          push_ = pfq_[1].get();  // the waiting reader, behind the new front
        }
        if (!rot_.empty()) owe(il::window_ms(il_, 1e3 * (now_s() - il::credit_start(dec_end_, t0, owed_upto_))));  // as BeginReader
        break;
      }
    }
    if (!pfq_.front()->begun && !pfq_.front()->joining)  // it becomes the front
      for (size_t i = 1; i < pfq_.size(); ++i)
        if (Long* const q = pfq_[i].get(); q->begun && q != push_ && q != brief_) {
          std::rotate(pfq_.begin(), pfq_.begin() + (std::ptrdiff_t)i, pfq_.begin() + (std::ptrdiff_t)i + 1);
          break;
        }
    if (!pfq_.front()->begun && !pfq_.front()->joining) {  // nobody reads: the first queued prompt that can begin is the front (the gap rule, il::first_that_begins)
      std::vector<bool> fits;
      for (size_t i = 0; i < pfq_.size() && i < 8; ++i) {
        Long& q = *pfq_[i];
        const bool picked = !q.begun && !q.joining && pick_slot({}, need_long(q), q.f.rq.h.session_id, bkf(q.f), ask_of(q.f.rq)) >= 0;
        fits.push_back(!q.begun && !q.joining && il::begin_fits(picked, q.jw, now_s()) && !base_reads(q));
        // a queued prompt the pool cannot give a line now is not begun at all: it waits, and its client hears so, as for a request in wait_
        // (a begin that was tried and waits says it in BeginReader): for a line when none fits it now, else for the pool's numbers. It
        // counts as one whose start waited, so a burst does not read it whole behind the note's back
        if (il::queued_waits(q.begun, q.joining, picked)) {
          q.start_waited = true;
          if (line_free(need_long(q), q.f.rq.h.session_id, bkf(q.f))) wait_say(q.f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
          else wait_say(q.f.rq, fe::kWaitSlot, "no line can be had for its " + std::to_string(need_long(q)) + " positions now");
        }
      }
      int k = il::first_that_begins(fits);
      if (k < 0 && queued_short(*pfq_.front())) return;
      if (k >= 0 && il_.burst_gap && !rot_.empty()) {
        std::vector<il::BurstCand> v;
        std::vector<int> at;
        for (size_t i = 0; i < fits.size(); ++i)
          if (fits[i]) v.push_back({pfq_[i]->rows, pfq_[i]->arrival, pfq_[i]->passed, false}), at.push_back((int)i);
        if (const int b = il::burst_pick(v); b >= 0) k = at[(size_t)b];
      }
      if (k > 0) {
        std::unique_ptr<Long> x = std::move(pfq_[k]);
        pfq_.erase(pfq_.begin() + k);
        pfq_.push_front(std::move(x));
      }
    }
    Long& L = *pfq_.front();
    const il::Settings& st = il_;
    il::State s;
    s.decoders = !rot_.empty();
    s.owed_ms = owed_ms_;
    const bool answers = std::any_of(pfq_.begin(), pfq_.end(), [](const auto& q) { return reads_nothing(*q); });
    s.reader = L.begun || answers || il::join_reads(L.joining, L.jw.may_try(now_s()));  // a join in flight reads like a piece: a command, then the decoders'
                                                                              // window; one that waits for the pool is not read until its retry time
    s.queued = !L.begun && !L.joining;
    const bool picked = !L.begun && pick_slot({}, need_long(L), L.f.rq.h.session_id, bkf(L.f), ask_of(L.f.rq)) >= 0;
    s.reader_fits = !L.begun && il::begin_fits(picked, L.jw, now_s());
    pf_waits_ = splitpace::pf_start_waits(!L.begun && !L.joining, picked, L.start_waited) ||  // the front waits for the pool (read by the idle imager, the age and the rides):
                il::join_waits(L.joining, L.jw);                                              // its begin, or its return's next unit
    Long* cand = nullptr;  // the second reader's candidate: the first queued one of at most push_rows rows that fits; with a second reader
                           // that is not brief reading, a brief one as the third (the gap rule, il::third_reader)
    const bool budget_on = il_.burst_gap && !rot_.empty();
    const bool third = push_ && il::third_reader(push_->brief, brief_ != nullptr, budget_on);
    std::set<uint64_t> beside{L.f.rq.h.session_id};
    if (third) beside.insert(push_->f.rq.h.session_id);
    if (L.begun && (!push_ || third) && st.push_rows > 0) {
      std::vector<Long*> ok;
      std::vector<il::BurstCand> v;
      for (size_t i = 1; i < pfq_.size() && (budget_on || ok.empty()); ++i) {
        Long& q = *pfq_[i];
        if (!q.begun && q.rows <= st.push_rows && (!third || q.brief) && may_read_beside(L, q) &&
            (!third || may_read_beside(*push_, q)) &&
            il::begin_fits(pick_slot(beside, need_long(q), q.f.rq.h.session_id, bkf(q.f), ask_of(q.f.rq)) >= 0, q.jw, now_s()) && !base_reads(q))
          ok.push_back(&q), v.push_back({q.rows, q.arrival, q.passed, false});
      }
      if (!ok.empty()) {
        const int k = budget_on ? il::burst_pick(v) : 0;
        cand = ok[(size_t)std::max(0, k)];
      }
    }
    s.push_fits = cand != nullptr;
    // a reader whose next unit waits for pixels reads nothing (pull_waits): with every reader so, the pass goes to an arrival, a
    // second reader, the decoders or the loop's sleep, and nobody is owed anything for it. Counted before they are asked: an image
    // written in between ends the run given for them at once
    const int pixel_waits = pixel_waiters();
    s.pending = L.begun && pull_waits(L) && (!push_ || pull_waits(*push_)) && (!brief_ || pull_waits(*brief_));
    const bool waiting = !wait_.empty() && start_wait_.may_try(now_s()) && !vit_gated(wait_.front()) && window_ready(wait_.front()) &&
                         pick_slot({}, need_clamped(wait_.front()), wait_.front().h.session_id, bkr(wait_.front()), ask_of(wait_.front())) >= 0;
    // a join is a store change, and a return that waits for the pool waits for room an admission would take: nothing is admitted meanwhile
    s.arrivals = !join_active() && !return_holds() && !answers && (!ready_.empty() || waiting || io_.submit_waiting());
    s.admitted_last = il_admitted_;
    const double t0 = now_s();
    const il::Next nx = il::next(s);
    il_admitted_ = nx == il::Next::Admit;
    switch (nx) {
      case il::Next::Admit: {
        Event e;
        if (!ready_.empty()) {
          Request rq = std::move(ready_.front());
          ready_.pop_front();
          admit(std::move(rq));
        } else if (waiting) {
          Request rq = std::move(wait_.front());
          wait_.pop_front();
          admit(std::move(rq));
        } else if (io_.pop(e, 0)) {
          if (!e.release) burst_.arrival_taken();
          if (e.release) {
            if (flying_.count(e.session)) later_.insert(e.session);
            else release(e.session);
          } else if (!e.rq.conn->dead) {
            admit(std::move(e.rq));
          }
        }
        if (s.decoders && !il_.burst_gap) owe(il::window_ms(st, 1e3 * (now_s() - t0)));
        break;
      }
      case il::Next::BeginReader: {
        Long& X = L.begun ? *cand : L;  // the second reader or the front one
        if (!X.resume) X.f.t_start = t0;  // a first run's prefill starts here: its wait in the queue is queue time (DONE queue_us)
        // a prompt that waits stays queued, never dropped: it has no DONE yet, and it is asked again after its retry time
        if (L.begun) {  // the second reader, beside the front one (whose slot it may not take); or a brief third beside both
          // its client hears that it waits for the pool, and that it goes on, as for a request read whole (begin_whole)
          const Begin b = pf_begin(cand->f, cand->resume, beside, cand->r);
          if (b == Begin::Began) {
            cand->begun = true, cand->start_waited = false, (third ? brief_ : push_) = cand, cb_grant_.moved(cand->f.rq.h.req_id);
            burst_began(*cand);
            wait_end(cand->f.rq, "it goes on");
          } else if (b == Begin::Ended) {
            drop_long(cand);
          } else {
            cand->jw.stuck(t0), cand->start_waited = true;
            wait_say(cand->f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
          }
        } else {
          const Begin b = pf_begin(L.f, L.resume, {}, L.r);
          if (b == Begin::Began) {
            L.begun = true, L.start_waited = false, pf_waits_ = false, cb_grant_.moved(L.f.rq.h.req_id);
            burst_began(L);
            wait_end(L.f.rq, "it goes on");
          } else if (b == Begin::Ended) {
            drop_long(&L);  // it ended at its start
          } else {
            L.jw.stuck(t0), L.start_waited = true, pf_waits_ = true;
            wait_say(L.f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
          }
        }
        if (s.decoders) silence_.begin(t0);
        if (s.decoders && !(il_.burst_gap && X.brief)) owe(il::window_ms(st, 1e3 * (now_s() - il::credit_start(dec_end_, t0, owed_upto_))));
        else if (s.decoders) budget_ran_ = true;
        break;
      }
      case il::Next::Piece: {
        const bool joins = L.joining && !answers;
        if (joins && !rot_.empty() && il_.burst_gap) {
          const double sp = spent_ms();
          if (il::decoders_first(il_.burst_gap, false, budget_ran_, sp)) {
            owe(il::burst_window_ms(st, sp, least_window_ms(), step_ms()));
            break;
          }
        }
        if (joins) {  // the join's commands, each with a decoders' window
          if (!L.jw.may_try(t0)) {  // no number a moment ago: arrivals, releases and the other commands go on while it waits
            idle_wait();
            break;
          }
          const double waited = return_waited_ms(L, t0);
          const int r = join_unit(L.ja, L.f.rq.h.req_id, L.f.rq.h.session_id, bkf(L.f), waited);
          join_wait_lines(L, r, t0);
          if (r != 2) cb_grant_.moved(L.f.rq.h.req_id);  // it moved: a run ended for it is spent
          if (r == 0) L.joining = false, L.jw.live = false;  // every list below `upto` is whole: it begins as any queued prompt does, next pass
          else if (r == 3) {  // not units: the prompt begins as any queued one; its begin joins what is still slots and reads the rest in commands of at most J
            L.joining = false, L.jw.live = false, L.ja.deferred = false, L.join_settled = true;
            char why[96] = "";
            if (L.wait_said) std::snprintf(why, sizeof why, " after %.0f ms of waiting for the pool (the bound: %d ms)", waited, il::kReturnWaitGaps * st.gap_ms);
            L.wait_said = false;
            std::printf("serve: req %llu: the return of session %016llx is read at its begin%s: %d lists on the SSD, the pool gives %lld without a running request's line\n",
                        (unsigned long long)L.f.rq.h.req_id, (unsigned long long)L.f.rq.h.session_id, why, lists_disk(L.ja.h, L.ja.upto),
                        (long long)return_room(L.f.rq.h.session_id, bkf(L.f)));
            std::fflush(stdout);
            break;
          } else if (r == 1) L.jw.moved();
          else L.jw.stuck(t0);
          if (s.decoders && r != 2) owe(il::window_ms(st, 1e3 * (now_s() - t0)));
          break;
        }
        // a brief third reader first, then of the second reader and the front the one with fewer rows left; one whose pixels are pending reads nothing (pull_waits)
        const bool second = push_ && !pull_waits(*push_) && (pull_waits(L) || il::second_first(rows_left(push_->r), rows_left(L.r)));
        Long& Q = due_reader(burst_reader(brief_ && !pull_waits(*brief_) ? *brief_ : second ? *push_ : L));
        const bool dec = !rot_.empty();
        // another pass is paused on its set
        const auto taken = [&] { const Long* const p = paused_on(Q.r.rows_set); return p && p != &Q; };
        if (turns::leaves_second_set(Q.r.rows_set == 1 && taken() && !paused_on(0), Q.r.mid_rows, Q.r.n - Q.r.pos, o_.prefill_rows)) Q.r.rows_set = 0, Q.r.cap = m_.prefill_rows_cap(0);
        Long& P = taken() && !reads_nothing(Q) ? *paused_read() : Q;
        Reader& r = P.r;
        const bool sliced = r.mid_rows > 0 || (dec && slices(r));
        if (sliced && !r.mid_rows) r.part_ms = part_of(r);
        const bool budget = il_.burst_gap && dec && P.brief && !reads_images(P) && !P.ahead && !sliced;
        if (dec && il_.burst_gap) {
          const double sp = spent_ms();
          if (sliced && r.part_ms > 0 ? il::steps_before_part(budget_ran_, sp, r.part_ms) : il::decoders_first(il_.burst_gap, budget, budget_ran_, sp)) {
            owe(il::burst_window_ms(st, sp, least_window_ms(), step_ms()));
            break;
          }
        }
        if (P.ahead) {  // a whole read whose images are not all here (pull::read_of): phase 1, one encode unit a pass, then phase 2
          const int e = vit_step(r, r.n - r.pos);  // the unit the rest of the prompt reaches, sized as a read in pieces sizes it
          if (e == 2) break;                       // its pixels are not here: nothing ran, nothing is owed
          if (e < 0) {
            if (pf_end(r)) die("serve: BUG: req %llu ended in its images' units and went on", (unsigned long long)P.f.rq.h.req_id);
            drop_long(&P);
            break;
          }
          if (e == 1) {  // a unit ran beside decoders: their window, as after a piece (with interleaving off nothing is owed: a whole read)
            const double ms = 1e3 * (now_s() - t0);
            pass_ran(r, ms);
            if (dec && il_.on) owe(il::reader_window_ms(st, ms, false, edge_ms(step_ms()), step_ms()));
            break;
          }
          // every image is encoded: the rows are read whole
          P.ahead = false;
          if (il_.on && !whole_now(P.f, r.n - r.pos, P.resume, r.rows_set)) break;
          const bool went = whole_rest(r);
          if (dec && il_.on) owe(il::window_ms(st, 1e3 * (now_s() - t0)));  // the decoders' window for this whole read, as an admission's
          if (went) {  // it decodes from here, first in the next run
            P.f.t_paused = now_s();
            turns::reader_token(P.f.t_tok, P.f.gap_max, P.resume, P.f.t_first, P.f.t_paused);
            P.f.wt = turns::Wait{false, P.f.t_tok};
            enter_rot(std::move(P.f));
            stalled_ = false;
          }
          drop_long(&P);
          break;
        }
        il::Settings sr = st;  // the pieces are bounded by this request's capacity, not the standing one
        sr.prefill_rows = r.cap;
        double sz = il::sizing_step_ms(P.brief, step_ms(), edge_ms(step_ms()));
#ifdef DSGB10_TEST_FAULTS
        // DSGB10_PIECE_ONE_STEP=1, a test control: pieces sized with
        // one step
        static const bool one_step = [] {
          const char* e = std::getenv("DSGB10_PIECE_ONE_STEP");
          const bool on = e && std::atoi(e) != 0;
          if (on) std::printf("serve: DSGB10_PIECE_ONE_STEP=1: a long prompt's pieces are sized with one step, not the run's edge (a test control)\n");
          return on;
        }();
        if (one_step && !P.brief) sz = step_ms();
#endif
        const il::Cost& cost = cost_of(P.f);
        // no piece keeps the gap at this edge: logged when it begins and when it ends
        if (const bool fits = !dec || il::gap_state(piece_fits_, sr, cost, sz); fits != piece_fits_) {
          piece_fits_ = fits;
          if (fits) std::printf("serve: a long prompt's pieces keep the gap again (the decoders' wait beyond a piece %.0f ms)\n", sz);
          else
            std::printf("serve: no piece of a long prompt keeps the gap of %d ms beside decoders (the wait beyond a piece %.0f ms): pieces of %d rows, "
                        "the decoders wait about %.0f ms\n", sr.gap_ms, sz, il::piece_rows(sr, cost, sz, dec), cost.piece_ms(il::piece_rows(sr, cost, sz, dec)) + sz);
        }
        const double edge = sz;
        if (dec && !budget) sz += std::min(silence_.spent_ms(t0), spent_ms());  // an admission before it, in the same silence
        const auto next_more = [&] {  // what the next run's first step takes beyond a plain one
          const runstart::First s = next_first();
          return s.pass_ms + s.ms - first_ms(decoding_now());
        };
        if (dec && sliced) sz += next_more();
        const int last_fit = r.ced && dec ? il::last_piece_rows(sr, cost, sz, dec) : 0;
        // a piece that begins at `at`: this one, and the one after it, whose Engram lookups are made now
        const auto piece_at = [&](int at) {
          const auto img_of = [&](int rows) { return img_rows_in(P.f, at, rows); };
          return il::adjust_piece(il::piece_rows_img(sr, cost, sz, dec, img_of), at, r.n, r.ced, r.cap, last_fit);
        };
        int R = piece_at(r.pos);
        if (budget) {
          const double sp = spent_ms(), be = burst_edge_ms();
          if (il_.burst_gap == 2 && !decoding_established()) {
            double w = 0;
            oldest_req(now_s(), &w);
            if (w >= (double)o_.wait_bound_ms) {
              owe(il::burst_window_ms(st, w, least_window_ms(), step_ms()));
              break;
            }
          }
          const il::Unit u = il::burst_unit(sr, cost, r.pos, r.n, r.ced, be, sp, budget_ran_);
          if (u.rows == 0) {
            owe(il::burst_window_ms(st, sp, least_window_ms(), step_ms()));
            break;
          }
          R = u.rows;
          budget_ran_ = true;
        }
        // beside decoders a long text prompt keeps its full passes and pauses between layers
        int cut = 0;
        const int from = r.mid_from;
        if (sliced) {
          if (!r.mid_rows) R = il::adjust_piece(r.cap, r.pos, r.n, r.ced, r.cap);
          else R = r.mid_rows;
          // as many layers as the gap leaves; when the runs carry slices themselves a short one, the rest goes on between the decoders' steps
          const bool ends = r.pos + R >= r.n, parts = r.part_ms > 0;
          if (dec) cut = il::next_cut(slice_cost_, from > 0 ? paused_part(r) : new_part(R, ends), from, ends, parts ? il::part_room(r.part_ms, st.gap_ms - sz) : st.gap_ms - sz, wove_ && !parts);
          if (dec && parts) budget_ran_ = true;
        }
        if (dec && !sliced && image_pauses(r)) {  // the piece keeps its rows
          const bool ends = r.pos + R >= r.n;
          const il::Part whole = new_part(R, ends || !r.ced);
          r.part_ms = il::piece_part_ms(slice_cost_, whole, step_ms(), st.gap_ms);
          cut = il::next_cut(slice_cost_, whole, 0, ends, il::part_room(r.part_ms, st.gap_ms - sz - next_more()), false);
        }
        double others = 0;  // ms before the piece
        if (P.brief && !P.resume && r.end < 0 && (sliced ? !r.mid_rows : budget || !dec) && r.pos + R >= r.n) {  // brief readers of the queue join
          std::vector<Long*> g;
          il::Group sum;
          if (const il::GroupCand c = group_cand(P.f, r.pos, false, {}); group_takes(sum, c, P.f)) {
            sum.add(c), g.push_back(&P);
            group_queued(g, sum, {});
            if (g.size() > 1) {
              read_group(g, sum, true);
              break;
            }
            others = 1e3 * (now_s() - t0);
          }
        }
        const int img_in = img_rows_in(P.f, r.pos, R);
        const int before = r.pos;
        const int after = r.pos + R;
        const int next = after >= r.n ? 0 : sliced ? il::adjust_piece(r.cap, after, r.n, r.ced, r.cap) : piece_at(after);
        bool ok = pf_piece(r, R, next, cut);
        bool two = false;  // a pass ended and the next one began in this pause
        if (ok && &P == &Q && wove_ && sliced && dec && from > 0 && !r.mid_rows && r.pos > before && r.n - r.pos >= il::kSliceMinRows && !pull::image_read(P.f.rq.spans, r.pos) && spent_ms() + slice_cost_.start_ms + il::kSliceMs + edge <= st.gap_ms) {
          const int R1 = il::adjust_piece(r.cap, r.pos, r.n, r.ced, r.cap);
          r.part_ms = part_of(r);
          const int after1 = r.pos + R1;
          ok = pf_piece(r, R1, after1 >= r.n ? 0 : il::adjust_piece(r.cap, after1, r.n, r.ced, r.cap), il::slice_layers(slice_cost_, R1, il::kSliceMs)), two = true;
        }
        if (ok && r.pending >= 0) break;
        const double ms = 1e3 * (now_s() - t0) - others;
        const bool paused = r.mid_rows > 0;
        if (cut > 0 && !sliced && paused) budget_ran_ = true;
        if (sliced && ok && !two && !img_in && paused_part(r).all == il::kSliceLayers) il::observe_slice(slice_cost_, paused_part(r), from, paused ? r.mid_from : paused_part(r).total(), ms);
        if (!sliced && ok && r.pos > before && r.end < 0 && r.score == scored(P.f)) il::observe_piece(r.score ? score_cost_ : il_cost_, R, img_in, ms, r.ced && r.pos >= r.n);
        if (ok) pass_ran(r, ms);
        if (ok && (r.pos > before || paused)) note_unit(P.f.rq.h.req_id, 1, ms);  // every request read in pieces: the line's second half (a text prompt is the control)
        if (ok && P.brief) brief_reqs_.insert(P.f.rq.h.req_id);  // its line says so
        if (dec && !budget) owe(part_owed_ms_ = il::reader_window_ms(st, ms + others, P.brief, least_window_ms(), step_ms()));
        if (!ok || r.pos >= r.n) read_ends(P, budget);
        break;
      }
      case il::Next::Decode: {
        burst_ms_ = splitpace::run_window(pf_waits_, pf_reading(), owed_ms_, st.burst_max_ms);
        if (burst_ms_ == 0) owed_ms_ = 0;  // nothing is being read: nobody owes the decoders
        burst_end_ = 0;
        pull_run_ = s.pending && owed_ms_ <= 0 ? pixel_waits : 0;  // the decoders' turn while the reads' pixels are pending: it ends when one can
                                                                   // read (pause_wanted); a wait for the store's room is asked again after the window
        // DSGB10_RUN_EDGE bit 2: the window as a count of steps the run ends by itself
        window_steps_ = il_.window_counted && o_.turn_rule && !pull_run_ ? -1 : 0;
        weave_step_ms_ = step_ms();
        burst_held_ = il_.burst_gap == 2 && il::hold_members(burst_on(), s);
        weave_rate_ = 0;
        il::Part part;
        il::Slices in;  // of a prompt's last pass
        Long* const p = pull_run_ ? nullptr : paused_read();
        if (p) {
          const Reader& r = p->r;
          part = paused_part(r);
          weave_slot_ = r.s, weave_set_ = r.rows_set, weave_from_ = r.mid_from, weave_to_ = il::weave_end(part, r.pos + r.mid_rows >= r.n);
          weave_shut_ = weave_to_ == part.end() && part.end() < part.all;
          if (r.part_ms > 0 && part.end() >= part.all) {
            in = il::run_slices(slice_cost_, part, weave_from_, std::min(r.part_ms, st.gap_ms - edge_ms(weave_step_ms_)));
            weave_to_ = in.end;
            if (window_steps_ != 0) window_steps_ = 1;
          }
          if (shorter_waits(*p)) weave_to_ = std::min(weave_to_, weave_from_ + il::due_layers(slice_cost_, part.rows, r.due_ms));
          if (weave_to_ > weave_from_) weave_rate_ = il::weave_rate(slice_cost_, part.rows, st.share, weave_step_ms_, st.gap_ms, o_.spec ? turns::step_groups((int)decoders_now(), m_.spec_batch_rows()) : 1, weave_shut_);
          weave_rate_ = std::min(weave_rate_, in.rate);
        }
        const uint64_t kept = kept_starts_;
        const bool images = p && img_rows_in(p->f, p->r.pos, p->r.mid_rows) > 0;
        const double ran = dec_end_;
        const bool planned = window_steps_ > 0;
        run();
        if (dec_end_ != ran)
          for (const auto& q : pfq_)
            if (il::BesideRead* const b = q->begun ? beside_.of(q->f.rq.h.req_id) : nullptr) ++b->windows, b->kept += kept_starts_ != kept;
        if (weaving_ && !images && weave_to_ <= part.end()) il::observe_woven(slice_cost_, part.rows, woven_);
        if (weave_rate_ > 0) wove_ = weaving_;
        const int weaving_run = weaving_ ? weave_rate_ : 0;
        weave_rate_ = 0, weaving_ = false;
        if (p && std::any_of(pfq_.begin(), pfq_.end(), [&](const auto& q) { return q.get() == p; }) && p->r.mid_rows > 0) {
          Reader& r = p->r;
          const int at = m_.prefill_paused(r.rows_set);
          r.pauses += at != r.mid_from;
          if (il::BesideRead* const b = beside_.of(p->f.rq.h.req_id); b && weaving_run) {
            const int layers = (at > 0 ? at : weave_to_) - r.mid_from;
            b->parts += std::min(layers, il::weave_steps(weaving_run, layers));
          }
          if (weaving_run) pass_ran(r, il::span_ms(slice_cost_, part, r.mid_from, at > 0 ? at : weave_to_));
          if (at > 0) r.mid_from = at;
          else pf_ran(r, r.mid_rows, ~0ull, 0);  // it ended inside the run
        }
        burst_held_ = false;
        window_steps_ = 0;
        pull_run_ = 0;
        burst_ms_ = 0;
        owed_ms_ = splitpace::owed_left(owed_ms_, 1e3 * (now_s() - t0), true, planned && dec_end_ != ran ? std::min(weave_step_ms_, part_owed_ms_) : 0.0);
        break;
      }
      case il::Next::Idle:
        if (o_.imager) imager_tick(true);
        idle_wait();  // the front long prompt waits for a slot: wait for a request or a release
        break;
    }
  }

  // The loop's sleep on the io queue, at most `most` ms, until the nearest step the store has due.
  int idle_ms(int most) {
    lendpace::IdleDue d;
    d.again = std::exchange(lend_again_, false);
    d.changing = m_.tenant_active(), d.poll_at = engram_poll_at_;
    d.asks = o_.leases && (table_.book().waiting() > 0 || !lease_wait_.empty());
    d.limits_at = g_limiter ? limits_.next_at : 1e18;
    if (g_limiter && o_.leases) d.lower_at = limits_.lower_at(table_.open() > 0 || media_held() > 0, media_limit_mib_);
    d.media_at = std::max(media_next_, media_fence_), d.work_at = std::max(work_next_, work_fence_);
    return lendpace::idle_ms(d, now_s(), most);
  }
  bool lend_again_ = false;

  void idle_wait() {
    publish();  // a long prompt waits for a line: the loop's own publish is off while prompts are queued
    Event e;
    if (io_.pop(e, idle_ms(50))) {
      if (!e.release) burst_.arrival_taken();
      if (e.release) {
        if (flying_.count(e.session)) later_.insert(e.session);
        else release(e.session);
      } else if (!e.rq.conn->dead) {
        if (return_holds()) ready_.push_back(std::move(e.rq));  // a return waits for the pool: admitted when its wait ends (il::return_holds)
        else admit(std::move(e.rq));
      }
    }
  }

  // A CONFIG frame's settings: each field in its flag's range taken (main.cpp's checks), the others kept
  void apply_config(const fe::Config& c) {
    std::string refused;
    int64_t v = 0;
    const il::Settings& s = o_.interleave;  // the start's values
    il::Settings n = il_;
    if (settings::take("on", c.on, 0, 1, s.on, &v, &refused)) n.on = v == 1;
    if (settings::take("whole_rows", c.whole_rows, n.prefill_rows, o_.max_ctx, s.whole_rows, &v, &refused)) n.whole_rows = (int)v;
    if (settings::take("push_rows", c.push_rows, 0, o_.max_ctx, s.push_rows, &v, &refused)) n.push_rows = (int)v;
    if (settings::take("gap_ms", c.gap_ms, 100, 60000, s.gap_ms, &v, &refused)) n.gap_ms = (int)v;
    if (settings::take("share", c.share, 10, 90, s.share, &v, &refused)) n.share = (int)v;
    if (settings::take("burst_max_ms", c.burst_max_ms, 50, 60000, s.burst_max_ms, &v, &refused)) n.burst_max_ms = (int)v;
    if (!o_.ced && n.on) n.on = false, refused += std::string(refused.empty() ? "" : "; ") + "on 1: --exact reads every prompt whole";
    il_ = n;
    if (settings::take("keep_days", c.keep_days, 1, 3650, 0, &v, &refused)) {
      const double age = v ? v * 86400.0 : o_.keep_age_s;
      if (age != keep_age_s_) std::printf("serve: sessions unused for %g days are dropped\n", age / 86400);
      keep_age_s_ = age;
    }
    // the disk tier's size: when nothing runs (resize_idle); the size in force takes back a size still waiting
    const uint64_t tier = m_.state_disk_capacity();
    const int64_t gib = settings::ssd_asked(c.ssd_gib, std::max<int64_t>(1, o_.ssd_start_gib), ssd_kept_ || ssd_pending_ || ssd_chosen_, &ssd_back_);
    if (settings::take("ssd_gib", gib, 1, 131071, 0, &v, &refused) && !tier) refused += std::string(refused.empty() ? "" : "; ") + "ssd_gib " + std::to_string(gib) + ": this start has no disk tier";
    if (const int64_t sp = lendpace::ssd_pending_after(gib, tier, ssd_pending_); sp != ssd_pending_) {
      ssd_pending_ = sp;
      if (sp) std::printf("serve: the disk tier goes to %lld GiB when no request is in flight\n", (long long)sp);
      else std::printf("serve: the disk tier stays at %lld GiB: the size that waited is not applied\n", (long long)gib);
    }
    // the size in force asked for again is a size chosen: its record of a size to grow back to goes (resize_idle)
    ssd_chosen_ = lendpace::ssd_chosen_after(gib, tier, ssd_chosen_);
    if (settings::take("lossy", c.lossy, 0, 1, lossy_start_, &v, &refused) && (v == 1) != lossy_want_) {  // the expert re-route: between two commands (lossy_apply)
      lossy_want_ = v == 1;
      std::printf("serve: the expert re-route goes %s between two steps\n", lossy_want_ ? "on (lossy)" : "off");
    }
    if (settings::take("extend", c.extend, 0, 1, o_.extend, &v, &refused) && (v == 1) != extend_) {
      extend_ = v == 1;
      std::printf("serve: extend context %s: %s\n", extend_ ? "on" : "off",
                  extend_ ? "the factor per request, up to the context" : "the 1,048,576-token window only");
    }
    if (settings::take("engram_mib", c.engram_mib, 0, INT32_MAX, o_.engram_mib, &v, &refused)) {
      const int64_t emib = std::min<int64_t>(v, o_.engram_max_mib);  // at most the block's address space (int32 on the ring)
      if (!m_.engram_lend_enabled() && v != o_.engram_mib) refused += std::string(refused.empty() ? "" : "; ") + "engram_mib " + std::to_string(v) + ": this start's Engram cache has one size";
      else if (emib < v) refused += std::string(refused.empty() ? "" : "; ") + "engram_mib " + std::to_string(v) + " is over --engram-cache-max-mib: " + std::to_string(emib);
      if (m_.engram_lend_enabled() && emib != engram_set_mib_) {  // the Engram cache's size, MiB
        engram_set_mib_ = engram_goal_mib_ = emib;
        ++engram_gen_;  // a size that failed is tried again for a new setting
        engram_next_ = 0;
        busy_count_ = 0;
        std::printf("serve: the Engram cache goes to %lld MiB at the next run boundary\n", (long long)emib);
      }
    }
#ifdef DSGB10_TEST_FAULTS
    if (c.test_loan_gate >= 0 && c.test_loan_gate != test_loan_gate_) {  // the prefill loan's gate: the build's rule, never asked for, or the old reading
      test_loan_gate_ = c.test_loan_gate;
      loan_why_said_ = false, loan_check_ = 0;  // the policy says its reason again, at once
      std::printf("serve: the prefill loan's gate is set to %lld (0 the build's rule, 1 not asked for, 2 the old reading)\n", (long long)test_loan_gate_);
    }
    if (c.test_tenant_groups >= 0 && c.test_tenant_groups != tenant_set_groups_) {  // the dummy tenant 15, at a run boundary
      tenant_set_groups_ = c.test_tenant_groups;
      tenant_goal_mib_ = tenant_set_groups_ * (int64_t)(m_.group_bytes() >> 20);
      ++tenant_gen_;
      tenant_next_ = 0;
      std::printf("serve: tenant 15 goes to %lld groups at the next run boundary\n", (long long)tenant_set_groups_);
    }
#endif
    std::printf("serve: interleave settings: %s, whole %d rows, push %d rows, gap %d ms, share %d %%, window at most %d ms\n",
                il_.on ? "on" : "off", il_.whole_rows, il_.push_rows, il_.gap_ms, il_.share, il_.burst_max_ms);
    const std::string other = settings::other_than_start({{"on", il_.on, s.on}, {"whole_rows", il_.whole_rows, s.whole_rows}, {"push_rows", il_.push_rows, s.push_rows},
                                                          {"gap_ms", il_.gap_ms, s.gap_ms}, {"share", il_.share, s.share}, {"burst_max_ms", il_.burst_max_ms, s.burst_max_ms},
                                                          {"keep_days", (int64_t)(keep_age_s_ / 86400), (int64_t)(o_.keep_age_s / 86400)}, {"extend", extend_, o_.extend},
                                                          {"lossy", lossy_want_, lossy_start_}, {"engram_mib", engram_set_mib_, o_.engram_mib}});
    if (!other.empty()) std::printf("serve: settings from the dashboard in place of this start's own (in brackets): %s\n", other.c_str());
    if (!refused.empty()) std::printf("serve: settings not taken, the values in force stay: %s\n", refused.c_str());
  }

  cancel::Looked cancels_;
  // Whether a request outside the run has lost its client
  bool waiter_left() const {
    for (const std::deque<Request>* d : {&ready_, &held_, &wait_, &lease_wait_})
      if (std::any_of(d->begin(), d->end(), [](const Request& r) { return Io::cancelled(r); })) return true;
    return std::any_of(pfq_.begin(), pfq_.end(), [](const auto& x) { return Io::cancelled(x->f.rq); });
  }
  bool cancel_ends_run() { return cancels_.ends_run(g_cancels, [&] { return waiter_left(); }); }
  bool pause_wanted(bool batch, bool ends) {
    if (cancel_ends_run()) return true;
    if (pull_run_ && pull::pixel_run_over(pull_run_, pixel_waiters())) return true;  // a run given while the reads waited for pixels: one can read (or ends)
    splitpace::PauseIn o;
    o.batch = batch, o.pf = !pfq_.empty(), o.pf_busy = splitpace::pfq_busy(!pfq_.empty(), pf_reading(), pf_waits_), o.burst_over = burst_over();
    o.submit = io_.submit_waiting(), o.admissible = o.submit && !return_holds() ? admissible() : false, o.ends = ends, o.wait = !wait_.empty();
    o.queued_here = pass_queued_ && burst_ms_ <= 0;  // a run with no window whose own pass queued a long prompt (splitpace::pause_for_others)
    if (splitpace::pause_for_others(o)) return true;
#ifndef PICO_OLD_RULES
    if (o.pf && o.pf_busy) return false;
    if (ends && waits_beside()) return true;
    if (!o.wait && !(pf_waits_ && !pf_reading()) && !waits_beside()) return false;
    return can_begin_ask();
#else
    return false;
#endif
  }
  // pause_wanted for an arrival, asked while a step runs; first: the run's first.
  bool arrival_ends(bool first) {
    if (!io_.submit_waiting()) return false;
    if (weaving_) return true;
    if (first) return false;
    if (const double t = now_s(); t < arrival_ask_at_) return false;
    else arrival_ask_at_ = t + splitpace::kAskAgainS;
    splitpace::PauseIn o;
    o.pf = !pfq_.empty(), o.pf_busy = splitpace::pfq_busy(!pfq_.empty(), pf_reading(), pf_waits_);
    o.submit = true, o.admissible = !return_holds() && admissible();
    return splitpace::arrival_ends(o, first);
  }
  double arrival_ask_at_ = 0;
  // The waiter can begin now: the head of wait_ (its retry time reached, not image-gated, its window open) or the queue's front that waits, with admission's own count
  // (pick_slot: free, idle lines' reservations, clean pieces; no request in flight loses its line). Never larger than what the loop admits.
  bool can_begin_ask() {
    const double t = now_s();
    const splitpace::Ender::Answer a = cb_grant_.ask(t, [&] { return front_ready(t); }, [&] { return waiter_ready(); });
    for (const uint64_t id : a.missed)
      if (id) std::printf("serve: req %llu: a run was ended for its start and it waits again\n", (unsigned long long)id);
    if (a.go) std::printf("serve: req %llu can begin: the run is ended for it\n", (unsigned long long)a.go);
    return a.go != 0;
  }
  // The queue's front that can begin now, 0: none
  uint64_t front_ready(double t) {
    uint64_t id = 0;
    bool ok = false;
    if (!wait_.empty() && !return_holds()) {  // a return that waits for the pool comes first: wait_'s front is held back meanwhile
      const Request& r = wait_.front();
      id = r.h.req_id;
      ok = start_wait_.may_try(t) && !vit_gated(r) && window_ready(r) && pick_slot({}, need_clamped(r), r.h.session_id, bkr(r), ask_of(r)) >= 0;
    } else if (!pfq_.empty() && pf_waits_ && !pf_reading()) {
      Long& L = *pfq_.front();
      id = L.f.rq.h.req_id;
      // a return that waits for the pool: its next unit has its numbers, or its wait has passed the bound (its begin reads it)
      ok = L.joining ? L.jw.may_try(t) && (join_unit_fits(L, t) || il::return_wait_over(return_waited_ms(L, t), il_.gap_ms))
                     : il::begin_fits(pick_slot({}, need_long(L), L.f.rq.h.session_id, bkf(L.f), ask_of(L.f.rq)) >= 0, L.jw, t);
    }
    return ok ? id : 0;
  }
  int pull_run_ = 0;  // il_pass's run of the decoders while every reader waited, nothing owed: how many of them waited for pixels
  // The readers in the queue that wait for pixels now (pull_waits; not those that wait for the store's room only: r.room stays set while
  // a reader without room for a later image waits for one being encoded)
  int pixel_waiters() const {
    int n = 0;
    for (const auto& L : pfq_) n += (!L->r.room || L->r.enc_wait) && pull_waits(*L);
    return n;
  }
  splitpace::Ender cb_grant_;  // the waiters a run was last ended for (spent when they move)
  bool burst_over() {
    if (weaving_) return io_.submit_waiting();
    const bool pf = !pfq_.empty();
    const double t = now_s();
    if (pf && burst_ms_ > 0 && burst_end_ == 0) burst_end_ = t + burst_ms_ / 1e3;
    const double elapsed = burst_ms_ > 0 && burst_end_ > 0 ? burst_ms_ - 1e3 * (burst_end_ - t) : 0;
    // a run il_pass gave no window (the loop's run of rot_, a burst's step) ends at once for a queued prompt that can be read
    return splitpace::window_over(burst_ms_, elapsed, pf, splitpace::pfq_busy(pf, pf_reading(), pf_waits_));
  }

  // A prompt being prefilled: what go()'s setup leaves for its pieces and its end (pf_begin, pf_piece, pf_end)
  struct Reader {
    Flight* f = nullptr;
    bool resume = false, ced = false, cancelled = false;
    bool score = false;  // send the prompt's log-probabilities
    std::vector<int32_t> cont;  // a resume's prompt: the request's and the tokens sent so far
    Session* S = nullptr;
    int s = -1, n = 0, q = 0, pos = 0, first_row = 0;  // q: the first row it reads
    model::runup::Cut up;  // a run-up: the rows before up.first store nothing
    int end = -1;       // its kept end (kept_end.h)
    int last_row = -1;  // its place in the last pass's sampled rows
    uint64_t sampled = 0;  // its number (sampled_)
    double due_ms = 0;     // il::Reading::due_ms
    double t_first = 0;  // its first token's time
    model::SampleOut first{};
    Turn resumed;
    Turn* tu = nullptr;
    double t0 = 0;
    bool whole = false;  // go(): the prompt is prefilled in one run (the encode of its images is not cut to the gap)
    bool fail = false;   // the request ended in an error inside a piece (Flight::err says which)
    int pending = -1;    // a pulling read: the image whose pixels its next unit waits for (vit_step's 2: nothing ran); -1: none
    bool enc_wait = false;  // ... or the image being encoded beside decode that its next piece reads (vit_beside)
    bool slot_wait = false; // ... or an output slot of the encoder beside decode for its next image (vit_beside: none free)
    bool twin_wait = false;  // ... or the same image being encoded elsewhere (made_elsewhere)
    bool room = false;   // ... or the store's room for that image's rows (img_grow), asked again from room_retry on
    bool lend_wait = false;  // room is for its lent line's next piece (line_regrow), not for image rows
    bool lend_noted = false;  // the wait line_regrow said stands (Request::wait): it ends where a piece goes on
    double room_short_at = 0;  // line_regrow found the store short of room since then (0: not short)
    bool ahead = false;  // its images are encoded ahead, then it is read whole (Long::ahead): its begin reserves every row (pull::read_allowance)
    double room_retry = 0;
    struct Loan {
      uint64_t req;     // the borrower
      int64_t numbers;  // what the line gave up for it
    };
    std::vector<Loan> loans;  // the room this read's line lent while it waited for pixels, paid back when the borrower parks, ends or goes
    std::vector<std::pair<double, int>> piece_at;  // where the read stood after each of its last pieces (time, position): the lend gate's rate (reclaim::piece_rate)
    unsigned lend_said = 0;  // the reasons (1 << reclaim::LendVerdict) the gate refused a lend for, said once each
    // The set of row-sized prefill buffers the prompt is read on (Cmd::rows_set) and the rows a piece may have at most: chosen at the
    // prompt's begin, one value for every piece (its look-ahead lookups, its CED state and its snapshots belong to one set).
    int rows_set = 0, cap = 0;
    // a pass in slices of layers: the rows of the one that is paused (0: none), the layer it goes on from, its look-ahead; the read's pauses
    int mid_rows = 0, mid_from = 0, mid_next = 0, pauses = 0;
    int looked = 0, looked_at = -1;  // the rows the next piece's lookups were made for, and from where
    double part_ms = 0;  // il::part_ms; 0: not the last pass
    const std::vector<int32_t>& prompt() const { return resume ? cont : f->rq.prompt; }
  };

  // ---- vision: images encoded in the engine (vit_sched.h; model/vit_cmd.cu) ----
  std::vector<vitsched::Img> vit_imgs(const Flight& f) const {
    std::vector<vitsched::Img> im(f.rq.spans.size());
    for (size_t i = 0; i < im.size(); ++i)
      im[i] = {(int)f.rq.spans[i].start, (int)f.rq.spans[i].rows, (int)f.rq.px.grids[i].n_h * (int)f.rq.px.grids[i].n_w, i < f.enc.size() && f.enc[i] != 0};
    return im;
  }
  // Image i's pixels: in the request's frame, or a pulling request's slot (nullptr while they are not there: pull.h)
  const uint8_t* pixels_of(const Flight& f, int i) const {
    if (f.rq.pulling) return f.rq.conn->pulls.data(f.rq.h.req_id, (uint32_t)i);
    return reinterpret_cast<const uint8_t*>(f.rq.pix.data()) + f.rq.px.off[(size_t)i];
  }
  // Image i asked for (kPull) unless it has its slot.
  bool ask_image(Flight& f, int i) {
    if (!f.rq.conn->pulls.ask(f.rq.h.req_id, (uint32_t)i, pixels::bytes_of(f.rq.px.grids[(size_t)i]))) return true;
    return io_.pull_image(f.rq, (uint32_t)i);
  }
  // An ask that could not go ends the read (never ignored): cancelled when its connection is gone, else an error (its
  // version changed). Returns -1, vit_step's "the request ended".
  int ask_failed(Reader& r, int i) {
    Flight& f = *r.f;
    if (f.rq.conn->dead) {
      r.cancelled = true;
    } else {
      f.err = "image " + std::to_string(i + 1) + " could not be asked for: the front-end connection no longer speaks the pull frames (its version changed)";
      r.fail = true;
    }
    return -1;
  }
  // ---- stored image results (model/img_results.h, docs/vision.md): an image whose key the SSD cache holds is read back instead of asked for and encoded
  // with `DSGB10_IMAGE_RESULTS=0` (a test control), none is stored or read
  const bool res_on_ = [] {
    const char* e = std::getenv("DSGB10_IMAGE_RESULTS");
    return !(e && e[0] == '0');
  }();
  uint64_t res_loaded_total_ = 0, res_lookups_total_ = 0, res_bad_total_ = 0;  // STATS: images read back, images looked up, and images that read back wrong (encoded instead)
  // true when a request names its images by key (protocol 10) and the engine can keep and read them
  bool res_keyed(const Flight& f) const { return res_on_ && f.rq.pulling && !f.rq.px.keys.empty() && f.rq.px.keys.size() == f.rq.spans.size(); }
  model::imgres::Key res_key(const Flight& f, int i) const {
    const fe::ImageKey& k = f.rq.px.keys[(size_t)i];
    model::imgres::Key r;
    std::memcpy(r.sha.data(), k.sha, 32);
    r.nh = f.rq.px.grids[(size_t)i].n_h, r.nw = f.rq.px.grids[(size_t)i].n_w, r.low = (uint8_t)k.low, r.rows = f.rq.spans[(size_t)i].rows;
    return r;
  }
  void res_size(Flight& f) {
    const size_t n = f.rq.spans.size();
    if (f.res_miss.size() != n) f.res_miss.assign(n, 0), f.res_load.assign(n, 0), f.res_armed.assign(n, 0);
    if (f.enc_job.size() != f.enc.size()) f.enc_job.assign(f.enc.size(), -1);
  }
  // Image i is to be stored under its key when its rows are written. This is armed once, on every rank, before the command that encodes it (kCmdResArm)
  void res_arm(Flight& f, int i) {
    if (!res_keyed(f) || !m_.results_on()) return;
    res_size(f);
    if (f.res_armed[(size_t)i]) return;
    f.res_armed[(size_t)i] = 1;
    model::imgres::Key rk = res_key(f, i);
    Cmd c{};
    c.op = kCmdResArm;
    c.vit_key = f.img.key, c.vit_span = i - f.img_first;
    issue(c);
    bcast_payload(ring_, &rk, sizeof rk, 0);
    m_.result_arm(c.vit_key, c.vit_span, rk);
  }
  // Image i of a pulling read, about to be asked for: a stored one is read back as a worker job (no pixels, and the loop waits for nothing). Returns true if loaded,
  // false if not there or there is no room now, so it is asked for and encoded. A read whole (go()) reads nothing back: it cannot wait for a job.
  bool res_try_load(Reader& r, int i) {
    Flight& f = *r.f;
    if (r.whole || !res_keyed(f) || !m_.results_on() || i < f.img_first || i >= (int)f.enc.size()) return false;
    res_size(f);
    if (f.res_miss[(size_t)i] || f.enc[(size_t)i] != 0) return false;
    model::imgres::Key rk = res_key(f, i);
    ++res_lookups_total_;
    if (!m_.result_has(rk)) return f.res_miss[(size_t)i] = 1, false;
    if (m_.vision_out_free() == 0) return false;
    if (f.img_grow) {  // its rows are taken as an encode's are (img_grow); if none are free now, the image is asked for as pixels
      vitsched::Unit u;
      u.kind = vitsched::Unit::Encode, u.first = i, u.count = 1;
      if (img_grow(r, u)) return false;
      if (!m_.result_has(rk)) return f.res_miss[(size_t)i] = 1, false;  // taking the rows may have made room by dropping it (a victim), so look again
    }
    size_t row0 = 0;
    for (int k = f.img_first; k < i; ++k) row0 += f.rq.spans[(size_t)k].rows;
    Cmd c{};
    c.op = kCmdVitLoad;
    c.vit_key = f.img.key, c.vit_span = i - f.img_first, c.vit_row0 = (int32_t)row0, c.vit_nh = f.rq.px.grids[(size_t)i].n_h, c.vit_nw = f.rq.px.grids[(size_t)i].n_w, c.vit_beside = 1;
    issue(c);
    bcast_payload(ring_, &rk, sizeof rk, 0);
    m_.vision_load(c.vit_key, c.vit_span, (int)row0, rk);
    f.enc[(size_t)i] = 2, f.enc_job[(size_t)i] = i, f.res_load[(size_t)i] = 1;
    if (g_log_detail) std::printf("serve: req %llu image %d of %zu is stored: read back, not asked for\n", (unsigned long long)f.rq.h.req_id, i + 1, f.rq.spans.size());
    return true;
  }
  // results are kept under the images' keys
  bool twinned(const Flight& f) const { return res_keyed(f) && m_.results_on(); }
  // image i is being encoded elsewhere; running: not yet finished
  bool made_elsewhere(const Flight& f, int i, bool running = false) const {
    if (!twinned(f)) return false;
    std::vector<imgtwin::Made> now;
    for (const auto& L : pfq_) {
      const Flight& g = L->f;
      if (!L->begun) continue;
      for (int j = g.img_first; j < (int)g.res_armed.size() && j < (int)g.enc.size(); ++j) {
        if (!g.res_armed[(size_t)j]) continue;
        const bool queued = g.enc[(size_t)j] == 2 && !(j < (int)g.res_load.size() && g.res_load[(size_t)j]);
        const bool between = enc_mark_.active() && enc_mark_.req == g.rq.h.req_id && enc_mark_.image == j;
        if (!queued && !between) continue;
        if (queued) {
          const int st = m_.vision_span_state(g.img.key, j - g.img_first);
          if (st < 0 || (running && st != 0)) continue;  // a failed one holds nobody up
        }
        now.push_back({g.rq.h.req_id, j, res_key(g, j)});
      }
    }
    return imgtwin::made_elsewhere(now, res_key(f, i), f.rq.h.req_id, i);
  }
  bool result_now(const Flight& f, int i) const { return twinned(f) && m_.result_has(res_key(f, i)); }
  // reads back a result stored since the last lookup
  bool stored_now(Reader& r, int i) {
    Flight& f = *r.f;
    if (r.whole || !result_now(f, i) || (enc_mark_.active() && enc_mark_.req == f.rq.h.req_id && enc_mark_.image == i)) return false;
    res_size(f);
    f.res_miss[(size_t)i] = 0;
    return res_try_load(r, i);
  }
  // image i waits for the encode under way
  int twin_waits(Reader& r, int i) {
    r.pending = i, r.twin_wait = true;
    const Flight& f = *r.f;
    if (g_log_detail) std::printf("serve: req %llu image %d of %zu is being encoded: it waits for it\n", (unsigned long long)f.rq.h.req_id, i + 1, f.rq.spans.size());
    return 2;
  }
  // The piece [r.pos, r.pos + R) of a read in pieces with no decoders (no vit_beside) reaches an image whose load is still running: nothing runs, so the read waits
  // for the job (r.enc_wait; the worker's end wakes the loop), never the loop for the SSD. Returns 0 if there is no such image and 2 to wait.
  int res_wait(Reader& r, int R) {
    Flight& f = *r.f;
    if (r.whole || f.res_load.empty()) return 0;
    bool any = false;
    for (size_t i = 0; i < f.enc.size(); ++i) any = any || (f.enc[i] == 2 && f.res_load[i]);
    if (!any) return 0;
    std::vector<int> st0(f.enc.size()), ln0(f.enc.size());
    for (size_t i = 0; i < f.enc.size(); ++i) st0[i] = (int)f.rq.spans[i].start, ln0[i] = (int)f.rq.spans[i].rows;
    const pull::BesideWait w = pull::beside_wait(f.enc, st0, ln0, f.img_first, r.pos, R, -1);
    if (w.image < 0 || !w.queued) return 0;
    r.pending = w.image, r.enc_wait = true;
    return 2;
  }

  // The pulling window (pull::window): the next images the read from r.pos needs, asked for ahead of the pieces that reach them. 0, or -1
  // when an ask could not go (ask_failed). An image whose result is stored is read back (res_try_load) and not asked for.
  int pull_window(Reader& r) {
    Flight& f = *r.f;
    const uint64_t req = f.rq.h.req_id;
    const pull::Slots& sl = f.rq.conn->pulls;
    const std::vector<int> ask = pull::window(vit_imgs(f), r.pos, pull::kWindowBytes, [&](int k) { return sl.has(req, (uint32_t)k); },
                                              [&](int k) { return enc_mark_.active() && enc_mark_.req == req && enc_mark_.image == k; });
    for (const int i : ask) {
      if (!r.whole && made_elsewhere(f, i)) continue;
      if (res_try_load(r, i)) continue;
      if (!ask_image(f, i)) return ask_failed(r, i);
    }
    return 0;
  }
  // A unit whose first image i is not here (pull::ready_step): 2
  // while it is pending, else -1 with the request
  // ended: a frame of it that was not its grid's length or a changed version (r.fail, Flight::err), a cancel, a dead connection or the
  // stop (r.cancelled), or the image asked for --pull-timeout-s ago and still not here (r.fail).
  int pull_pending(Reader& r, int i) {
    Flight& f = *r.f;
    const uint64_t req = f.rq.h.req_id;
    pull::Slots& sl = f.rq.conn->pulls;
    if (!sl.has(req, (uint32_t)i) && !ask_image(f, i)) return ask_failed(r, i);  // without the window's rule the unit asks for its own
    const std::string err = sl.failed(req);
    switch (pull::ready_step(sl.ready(req, (uint32_t)i), !err.empty(), Io::cancelled(f.rq), sl.asked_ms(req, (uint32_t)i), 1e3 * o_.pull_timeout_s)) {
      case pull::Step::kEncode:  // it came since the unit was looked at: the next pass runs it
      case pull::Step::kPending:
        r.pending = i;
        return 2;
      case pull::Step::kFailed:
        f.err = err;
        r.fail = true;
        return -1;
      case pull::Step::kCancelled:
        r.cancelled = true;
        return -1;
      case pull::Step::kTimedOut: {
        char why[160];
        std::snprintf(why, sizeof why, "image %d's pixels did not arrive within %.0f s (--pull-timeout-s)", i + 1, o_.pull_timeout_s);
        std::printf("serve: req %llu: %s; the request ends in an error\n", (unsigned long long)req, why);
        f.err = why;
        r.fail = true;
        return -1;
      }
    }
    return -1;
  }
  // A pulling read's rows grow as its images are encoded, as a line grows by a chunk: before unit u, the rows through
  // the span of its last image are taken, counted first as any growth is (room_for: free and unreserved numbers, then what eviction of
  // conversations no running request uses gives; never a running request's own). A unit whose images do not all fit is cut to those that
  // do. 0: the unit may run; 2: not even its first image fits: the read waits for room (r.pending, r.room; nothing ran, nothing is owed),
  // asked again from r.room_retry on, never refused.
  int img_grow(Reader& r, vitsched::Unit& u) {
    Flight& f = *r.f;
    const uint64_t sid = f.rq.h.session_id, base = bk(f.rq.h, f.fac);
    const PromptRef pref{&r.prompt(), &f.rq.spans, &f.rq.lcp};
    static const std::set<uint64_t> none;
    for (int c = u.count; c >= 1; --c) {
      size_t want = 0;  // the flight's rows through the span of image u.first + c - 1, numbered from img_first
      for (int j = f.img_first; j <= u.first + c - 1; ++j) want += f.rq.spans[(size_t)j].rows;
      if (want <= f.img_held) return 0;  // held already (the image between its blocks)
      const int64_t add = (int64_t)model::imgrows::numbers_for(want) - (int64_t)model::imgrows::numbers_for(f.img_held);
      const int64_t ask = pull::grow_ask(add, f.img_resv);  // beyond what its slot has reserved for its rows
      if (ask > 0) {
        img_ask_.note(sid, f.rq.h.req_id, ask);
        if (!room_for(r.s, f.line_upto(), none, sid, base, pref, false)) {
          img_ask_.taken(sid);
          continue;
        }
      }
      // what stays reserved after the take: none once its last image is taken
      size_t rest = 0;
      for (size_t j = (size_t)f.img_first; j < f.rq.spans.size(); ++j) rest += f.rq.spans[j].rows;
      const int64_t resv = want >= rest ? 0 : pull::resv_after_take(f.img_resv, add);
      std::vector<StateOp> v;
      for (const int h : pins(sid, base)) v.push_back({kStPin, h, 0, 0});
      if (add > 0) v.push_back({kStReserve, (int32_t)add, r.s, f.line_upto()});  // the slot's reservation as its begin made it, and these numbers
      v.push_back({kStImgTake, f.img.key, (int32_t)want, r.s});            // (the take ends the slot's reservation for rows)
      if (resv > 0) v.push_back({kStReserve, (int32_t)resv, r.s, f.line_upto()});  // the allowance's rest, reserved again
      state(v);
      img_ask_.taken(sid);
      f.img_resv = resv;
      f.img_held = want;
      u.count = c;
      wait_end(f.rq, "its image rows have their room");
      return 0;
    }
    if (!r.loans.empty() && park_borrower(r)) return img_grow(r, u);  // a read that lent room asks for it back before it waits for room
    r.pending = u.first, r.room = true, r.room_retry = now_s() + 0.05;
    wait_say(f.rq, fe::kWaitPool, "the store has no room for image " + std::to_string(u.first + 1) + "'s rows yet: its read waits for it");
    if (g_log_detail && room_said_ != f.rq.h.req_id)
      std::printf("serve: req %llu: no room for image %d's rows now: its read waits for the store (%lld numbers free and unreserved)\n",
                  (unsigned long long)f.rq.h.req_id, u.first + 1, (long long)m_.slot_spare());
    room_said_ = f.rq.h.req_id;
    return 2;
  }
  uint64_t room_said_ = 0;  // the request whose wait for room was said last
  // A pulling read at `pos`: the numbers holding only rows of spans that end at or before it go back (kStImgTrim; img_rows.h trim). A
  // span's rows are read only by the pieces that reach its positions, so once the read is past a span nothing reads its rows again.
  void img_trim(Flight& f, int pos, int slot) {
    size_t below = 0;  // the flight's rows (numbered from img_first) of the spans wholly behind pos
    for (size_t j = (size_t)f.img_first; j < f.rq.spans.size() && (int64_t)f.rq.spans[j].start + f.rq.spans[j].rows <= pos; ++j) below += f.rq.spans[j].rows;
    const size_t whole = std::min(below, f.img_held) / model::imgrows::kPerNumber;
    if (whole <= f.img_freed) return;
    // the numbers given back refill its allowance's reservation, while images are left to take
    size_t rest = 0;
    for (size_t j = (size_t)f.img_first; j < f.rq.spans.size(); ++j) rest += f.rq.spans[j].rows;
    const int64_t resv = f.img_held >= rest ? 0 : pull::resv_after_trim(f.img_resv, (int64_t)(whole - f.img_freed), f.img_allow);
    std::vector<StateOp> v{{kStImgTrim, f.img.key, (int32_t)below, 0}};
    if (resv != f.img_resv) v.push_back({kStReserve, (int32_t)resv, slot, f.line_upto()});
    state(v);
    f.img_resv = resv;
    f.img_freed = whole;
  }

  // ---- the lend of an image read that waits for pixels (reclaim.h "The lend"; docs/vision.md "The known limit") ----
  // The begun read in pieces that waits for its next image's pixels (not for the encoder, an output slot or room): the one that may lend.
  Long* img_lend_reader() {
    for (auto& L : pfq_) {
      const Reader& r = L->r;
      if (L->begun && L->f.img_grow && !L->ahead && !r.whole && r.pending >= 0 && !r.room && !r.enc_wait && !r.slot_wait && !r.twin_wait && pull_waits(*L)) return L.get();
    }
    return nullptr;
  }
  // The numbers a reservation of `upto` positions holds on slot s beyond what the slot holds
  int64_t unheld_at(int s, int upto) const { return std::max(0, m_.slot_chunks_for(s, upto) - m_.slot_mapped(s)); }
  struct ImgLend {
    Long* L = nullptr;
    int was = 0, lowered = 0;  // the read's line reservation before the lend and at its floor (positions)
  };
  double img_lend_next_ = 0;  // a lend that found too little is not tried again before this
  double park_rate_ = 0, last_park_s_ = 0;  // bytes written a second by the parks (0: none timed yet), and the last park's time
  size_t last_park_bytes_ = 0;              // ... and what it wrote
  // What a lend needs of the tier (reclaim::lend_tier_need): this borrower's resident bytes, those of the borrowers every read lent to already, and the
  // bookmarks a park writes beside each (an end bookmark and the window bookmarks: the numbers the pool counts for them). A borrower is looked for in
  // the turns and in the lists the run's builder holds flights in (`fl`, `later`).
  int64_t img_lend_tier_need(Flight& b, std::vector<Flight>& fl, std::deque<Flight>& later) {
    const int64_t nb = (int64_t)std::max<size_t>(1, m_.pool_stats().number_bytes);
    int64_t mine = 0, others = 0, marks = 0;
    std::vector<uint64_t> seen{b.rq.h.req_id};
    auto add = [&](Flight& x, int64_t& into) {
      const Session* S = find_at(x.rq.h.session_id, x.fac);
      if (!S) return;
      const model::Model::StateInfo in = m_.state_info(S->h);
      into += (int64_t)in.bytes;
      marks += (int64_t)m_.state_bookmark_numbers((int)in.snaps.size() + 1) * nb;
    };
    add(b, mine);
    for (const auto& L : pfq_)
      for (const Reader::Loan& l : L->r.loans) {
        if (std::find(seen.begin(), seen.end(), l.req) != seen.end()) continue;
        seen.push_back(l.req);
        const auto borrower = [&](Flight& x) {
          if (x.rq.h.req_id == l.req && !x.parked) add(x, others);
        };
        for (Flight& x : rot_) borrower(x);
        for (Flight& x : fl) borrower(x);
        for (Flight& x : later) borrower(x);
      }
    return reclaim::lend_tier_need(mine, others, marks);
  }
  // A refusal: said once for a read and a reason (the arm that expects one reads it), and not asked again for half a second.
  bool img_lend_refused(Reader& r, const Flight& b, reclaim::LendVerdict why, double rate, int64_t runway, int64_t left, double park_s, int64_t tier_free, int64_t tier_need) {
    img_lend_next_ = now_s() + 0.5;
    if (!(r.lend_said & (1u << why))) {
      r.lend_said |= 1u << why;
      if (why == reclaim::kLendNoRate)
        std::printf("serve: req %llu does not lend to req %llu: no rate yet (fewer than %d pieces read)\n", (unsigned long long)r.f->rq.h.req_id, (unsigned long long)b.rq.h.req_id,
                    reclaim::kRatePieces);
      else
        std::printf("serve: req %llu does not lend to req %llu: %s (rate %.0f positions/s, runway %lld positions, %lld left, a park %.2f s, two parks %.2f s, tier free %lld B, needs %lld B)\n",
                    (unsigned long long)r.f->rq.h.req_id, (unsigned long long)b.rq.h.req_id, why == reclaim::kLendNoTier ? "the tier cannot hold it" : "the lend does not pay", rate,
                    (long long)runway, (long long)left, park_s, reclaim::kLendWorth * park_s, (long long)tier_free, (long long)tier_need);
    }
    return false;
  }
  // Request b (on line bs) waits to grow to `need` positions beside a read that waits for pixels: the read's reservation goes down to its floor and,
  // when b's growth then fits (the count and the room its own growth asks), the caller grants it and img_lend_settle gives back what b did not take. False:
  // the read's line is as it was.
  bool img_lend_open(ImgLend& t, Flight& b, int bs, int need, const std::set<uint64_t>& keep, const PromptRef& bpr, std::vector<Flight>& fl, std::deque<Flight>& later) {
#ifdef DSGB10_TEST_FAULTS
    static const bool off = [] {
      const char* e = std::getenv("DSGB10_NO_LEND");  // tests: the control without the lend
      return e && e[0] == '1';
    }();
    if (off) return false;
#endif
    Long* L = img_lend_reader();
    if (!L || now_s() < img_lend_next_) return false;
    Reader& r = L->r;
    Flight& rf = L->f;
    const int cur = rf.line_upto(), lo = reclaim::lend_floor(r.pos, r.cap, cur);
    if (lo >= cur) return false;
    // A refusal is not asked again for half a second, and each
    // reason is said once a read. The read keeps what the borrower
    // does not take and goes on at its last pieces' rate (no rate
    // yet: no lend); a park ends it. `take` is the spare only:
    // room_for has given back what eviction could.
    const double rate = reclaim::piece_rate(r.piece_at, r.t0, r.q, now_s());
    if (reclaim::lend_verdict(rate, 0, 0, 0, 0, 0) == reclaim::kLendNoRate)  // the verdict's first rule, before two host reads
      return img_lend_refused(r, b, reclaim::kLendNoRate, 0, 0, 0, 0, 0, 0);
    const Session* BS = find_at(b.rq.h.session_id, b.fac);
    const double bytes = BS ? (double)m_.state_info(BS->h).bytes : 0;  // resident: what a park writes, at most
    const model::Model::TierStats ts = m_.tier_stats();
    const int64_t tier_free = ts.disk_cap > ts.disk_used ? (int64_t)(ts.disk_cap - ts.disk_used) : 0;
    const int64_t tier_need = img_lend_tier_need(b, fl, later);
    const int64_t freed = unheld_at(r.s, cur) - unheld_at(r.s, lo);
    const int64_t take = std::max<int64_t>(0, unheld_at(bs, need) - m_.slot_unheld_reservation(bs) - std::max<int64_t>(0, m_.slot_spare()));
    const int kept = reclaim::lend_return(lo, cur, freed - take, [&](int p) { return unheld_at(r.s, p); });
    const int64_t runway = reclaim::lend_runway(kept, r.pos, r.cap), left = (int64_t)r.n - r.pos;
    const double park_s = reclaim::park_cost_s(bytes, park_rate_);
    const reclaim::LendVerdict why = reclaim::lend_verdict(rate, tier_free, tier_need, runway, left, park_s);
    if (why != reclaim::kLendYes) return img_lend_refused(r, b, why, rate, runway, left, park_s, tier_free, tier_need);
    const uint64_t sid = b.rq.h.session_id, base = bkf(b);
    state({{kStReserve, (int32_t)rf.img_resv, r.s, lo}});
    if (!(mem_ok(bs, need, keep, sid, base, nullptr, bpr) && room_for(bs, need, keep, sid, base, bpr))) {
      state({{kStReserve, (int32_t)rf.img_resv, r.s, cur}});  // b needs more than the read can lend
      std::printf("serve: req %llu does not lend to req %llu: the room it can give is not enough (mem_ok or room_for)\n",
                  (unsigned long long)rf.rq.h.req_id, (unsigned long long)b.rq.h.req_id);
      img_lend_next_ = now_s() + 0.5;
      return false;
    }
    t.L = L, t.was = cur, t.lowered = lo;
    return true;
  }
  // b's growth is granted: what of the lent room it did not take goes back to the read's line at once, so nothing else is let into it. What b took is
  // its loan, paid back when it parks, ends or goes.
  void img_lend_settle(const ImgLend& t, const Flight& b) {
    Reader& r = t.L->r;
    Flight& rf = t.L->f;
    auto unheld = [&](int p) { return unheld_at(r.s, p); };
    const int back = reclaim::lend_return(t.lowered, t.was, m_.slot_spare(), unheld);
    // what a step of the line's numbers leaves free after that goes to the read as image numbers: nothing is left for another request to take
    const int64_t left = back < t.was ? reclaim::lend_leftover(m_.slot_spare() - (unheld(back) - unheld(t.lowered))) : 0;
    if (back > t.lowered || left > 0) state({{kStReserve, (int32_t)(rf.img_resv + left), r.s, back}});
    rf.img_resv += left;
    rf.lent_upto = back < rf.upto ? back : 0;
    const int64_t lent = unheld(t.was) - unheld(back);
    if (lent > 0) r.loans.push_back({b.rq.h.req_id, lent});
    std::printf("serve: req %llu lends %lld numbers of its line's reservation to req %llu while it waits for image %d's pixels: %d positions reserved of %d\n",
                (unsigned long long)rf.rq.h.req_id, (long long)lent, (unsigned long long)b.rq.h.req_id, r.pending + 1, back, rf.upto);
  }
  // Whether a borrower still holds its line: in the turns, not parked, on a slot.
  bool borrower_live(uint64_t req) {
    for (const Flight& x : rot_) {
      if (x.rq.h.req_id != req) continue;
      const Session* S = find_at(x.rq.h.session_id, x.fac);
      return !x.parked && S && S->slot >= 0;
    }
    return false;
  }
  // A borrower's loan goes back to the read's line: its reservation is raised by what the borrower gave up, as far as the store has it free now. What
  // it cannot raise stays owed.
  void img_lend_repay(Reader& r, uint64_t req) {
    Flight& f = *r.f;
    int64_t owed = 0;
    for (size_t k = 0; k < r.loans.size();) {
      if (r.loans[k].req != req) ++k;
      else owed += r.loans[k].numbers, r.loans.erase(r.loans.begin() + (std::ptrdiff_t)k);
    }
    if (owed <= 0 || f.lent_upto <= 0) return;
    auto unheld = [&](int p) { return unheld_at(r.s, p); };
    const int to = reclaim::lend_return(f.lent_upto, f.upto, std::min<int64_t>(owed, std::max<int64_t>(0, m_.slot_spare())), unheld);
    const int64_t paid = unheld(to) - unheld(f.lent_upto);
    if (to > f.lent_upto) state({{kStReserve, (int32_t)f.img_resv, r.s, to}});
    f.lent_upto = to < f.upto ? to : 0;
    if (f.lent_upto == 0) r.loans.clear();
    else if (owed > paid) r.loans.push_back({req, owed - paid});
    if (paid > 0)
      std::printf("serve: req %llu: the loan to req %llu (%lld of %lld numbers) is back: its line reserves %d positions of %d\n", (unsigned long long)f.rq.h.req_id,
                  (unsigned long long)req, (long long)paid, (long long)owed, f.line_upto(), f.upto);
  }
  // Once a pass, before anything is let in: a borrower that parked, ended or went pays its loan back.
  void img_lend_tick() {
    for (auto& L : pfq_) {
      Reader& r = L->r;
      std::vector<uint64_t> gone;
      for (const Reader::Loan& l : r.loans)
        if (!borrower_live(l.req) && std::find(gone.begin(), gone.end(), l.req) == gone.end()) gone.push_back(l.req);
      for (const uint64_t id : gone) img_lend_repay(r, id);
    }
  }
  // A lending read's regrow found no room: the borrower that holds the most is parked on the SSD (park_flight, the standstill's way) and its loan goes
  // back at once. False: no borrower could be parked.
  bool park_borrower(Reader& r, const char* why = "the read that lent it room needs it back") {
    std::vector<int> held;
    std::vector<size_t> numbers, at;
    const size_t nb = std::max<size_t>(1, m_.pool_stats().number_bytes);
    for (size_t i = 0; i < rot_.size(); ++i) {
      const uint64_t id = rot_[i].rq.h.req_id;
      if (std::none_of(r.loans.begin(), r.loans.end(), [&](const Reader::Loan& l) { return l.req == id; }) || !borrower_live(id)) continue;
      const Session* S = find_at(rot_[i].rq.h.session_id, rot_[i].fac);
      const size_t bytes = S ? m_.state_info(S->h).bytes : 0;
      held.push_back((int)std::min<size_t>(bytes / nb, INT32_MAX)), numbers.push_back(bytes / nb), at.push_back(i);
    }
    while (!held.empty()) {
      const int pick = reclaim::park_pick(held, true, true);
      if (pick < 0) break;
      Flight& x = rot_[at[(size_t)pick]];
      const uint64_t id = x.rq.h.req_id;
      if (park_flight(x, numbers[(size_t)pick], why)) {
        img_lend_repay(r, id);
        img_lend_next_ = reclaim::lend_next_after_park(now_s(), img_lend_next_, last_park_s_);  // not a new lend before the park is paid for
        return true;
      }
      held.erase(held.begin() + pick), numbers.erase(numbers.begin() + pick), at.erase(at.begin() + pick);
    }
    return false;
  }
  // The image a lending read's wait for room is filed under (Reader::pending names one): the first at or past its position.
  int img_lend_marker(const Reader& r) const {
    const Flight& f = *r.f;
    for (size_t j = (size_t)f.img_first; j < f.rq.spans.size(); ++j)
      if ((int)(f.rq.spans[j].start + f.rq.spans[j].rows) > r.pos) return (int)j;
    return std::max(0, (int)f.rq.spans.size() - 1);
  }
  // The read is over: its line reserves the reply's horizon again (the last piece took only its rows). A borrower is parked for the room when the store
  // has none; with none to park the request goes on with what its line holds and asks to grow as a decoder does.
  void img_lend_whole(Reader& r) {
    Flight& f = *r.f;
    const uint64_t sid = f.rq.h.session_id, base = bk(f.rq.h, f.fac);
    static const std::set<uint64_t> none;
    const PromptRef pref{&r.prompt(), &f.rq.spans};
    std::printf("serve: req %llu: its read ended with its line lent (%d of %d positions reserved, %zu loans out)\n", (unsigned long long)f.rq.h.req_id, f.lent_upto, f.upto, r.loans.size());
    while (f.lent_upto > 0) {
      if (room_for(r.s, f.upto, none, sid, base, pref)) {
        state({{kStReserve, (int32_t)f.img_resv, r.s, f.upto}});
        f.lent_upto = 0;
      } else if (reclaim::lend_waits_for_tiers(lend_tier_groups_now(), 0)) {
        std::printf("serve: req %llu: no room for its reply's horizon yet and a tier can still give: it goes on with %d positions and asks to grow\n", (unsigned long long)f.rq.h.req_id, f.lent_upto);
        f.upto = f.lent_upto, f.lent_upto = 0;
      } else if (!park_borrower(r, "the read that lent it room has ended and needs the reply's horizon")) {
        std::printf("serve: req %llu: no room for its reply's horizon and no borrower to park: it goes on with %d positions and asks to grow\n", (unsigned long long)f.rq.h.req_id, f.lent_upto);
        f.upto = f.lent_upto, f.lent_upto = 0;
      }
    }
    r.loans.clear();
  }
  // The wait line_regrow said is over: the room came, or the loans were repaid and the line is whole.
  void lend_wait_end(Reader& r) {
    r.room_short_at = 0;
    if (!r.lend_noted) return;
    r.lend_noted = false;
    wait_end(r.f->rq, "its next piece has its room");
  }
  // Before a piece of R rows of a lending read: its line reserves that piece and one more (reclaim::regrow_upto), never past the prompt's end.
  // A regrow the store has no room for is paid by parking a borrower. False: no room now (nothing ran; r.room and r.lend_wait, asked again from
  // r.room_retry on).
  bool line_regrow(Reader& r, int R) {
    Flight& f = *r.f;
    const uint64_t sid = f.rq.h.session_id, base = bk(f.rq.h, f.fac);
    static const std::set<uint64_t> none;
    const PromptRef pref{&r.prompt(), &f.rq.spans};
    for (;;) {
      if (f.lent_upto <= 0) {
        lend_wait_end(r);
        return true;
      }
      const int to = reclaim::regrow_upto(r.pos, R, r.cap, r.n, f.upto);
      if (to <= f.lent_upto) {
        lend_wait_end(r);
        return true;
      }
      if (room_for(r.s, to, none, sid, base, pref)) {
        state({{kStReserve, (int32_t)f.img_resv, r.s, to}});
        if (g_log_detail)
          std::printf("serve: req %llu takes its line's reservation back to %d positions (of %d) for its piece at %d\n", (unsigned long long)f.rq.h.req_id,
                      to, f.upto, r.pos);
        f.lent_upto = to < f.upto ? to : 0;
        if (f.lent_upto == 0) r.loans.clear();
        lend_wait_end(r);
        return true;
      }
      // the tiers (the Engram cache, the prefill's second set) are given time first, as a decoder's extension gives them; then a borrower is parked
      if (r.room_short_at == 0) r.room_short_at = now_s();
      if (reclaim::lend_waits_for_tiers(lend_tier_groups_now(), now_s() - r.room_short_at) || !park_borrower(r)) break;
    }
    r.pending = img_lend_marker(r), r.room = true, r.lend_wait = true, r.lend_noted = true, r.room_retry = now_s() + 0.05;
    wait_say(f.rq, fe::kWaitPool, "the store has no room for its next piece yet (its line lent room while it waited for pixels): its read waits for it");
    return false;
  }

  // How a request whose scheduler wants it read whole (`whole`) or not is read (pull::read_of): whole, in pieces, or (a
  // pulling request whose read from the restart that leaves `rows` rows to compute reaches an image not here) its images encoded ahead,
  // then whole. Interleaving on or off: a whole read never waits for pixels.
  pull::Read read_of(const Flight& f, int rows, bool whole, bool resume = false) const {
    bool here = true;
    if (f.rq.pulling && whole) {
      const int q = (int)(f.rq.prompt.size() + (resume ? f.out.size() : 0)) - rows;
      const uint64_t req = f.rq.h.req_id;
      const pull::Slots& sl = f.rq.conn->pulls;
      here = pull::all_here(vit_imgs(f), q, [&](int k) { return sl.ready(req, (uint32_t)k); });
    }
    return pull::read_of(f.rq.pulling, whole, here);
  }
  // One range of blocks [b0, b1) of image i of the pixel request: the command, its time, the mark. 0: done; <0: the request ended in an
  // error (r.fail, Flight::err).
  int vit_encode(Reader& r, int i, int b0, int b1) {
    Flight& f = *r.f;
    const uint64_t req = f.rq.h.req_id;
    const pixels::Grid& pg = f.rq.px.grids[(size_t)i];
    const vit::Grid g = vit::make_grid(pg.n_h, pg.n_w);
    if (!enc_mark_.may_run(req, i, b0)) die("serve: BUG: request %llu image %d blocks [%d, %d) while image %d of request %llu is between its blocks (next %d)",
                                          (unsigned long long)req, i, b0, b1, enc_mark_.image, (unsigned long long)enc_mark_.req, enc_mark_.next);
    // the flight's rows hold its spans from Flight::img_first on (a pulling read's from its restart, images()): the image's place among them
    if (i < f.img_first) die("serve: BUG: request %llu image %d is before the first span its rows hold (%d)", (unsigned long long)req, i + 1, f.img_first + 1);
    size_t row0 = 0;
    for (int k = f.img_first; k < i; ++k) row0 += f.rq.spans[(size_t)k].rows;
    Cmd c{};
    c.op = kCmdVit;
    c.vit_key = f.img.key, c.vit_span = i - f.img_first, c.vit_row0 = (int32_t)row0, c.vit_nh = pg.n_h, c.vit_nw = pg.n_w, c.vit_b0 = b0, c.vit_b1 = b1;
    // a pulling request's first block reads its slot (vit_step found it here); a later block needs no pixels (they went with the first).
    // Checked before the command goes to the other ranks: a stop here leaves no rank inside an image command
    const uint8_t* px = f.rq.pulling && b0 > 0 ? nullptr : pixels_of(f, i);
    if (f.rq.pulling && b0 == 0 && !px) die("serve: BUG: request %llu image %d's first block with its pixels not here", (unsigned long long)req, i + 1);
    if (b0 == 0) res_arm(f, i);  // stored when its last block is written
    issue(c);
    const double t0 = now_s();
    wd_.started = t0;
    const int st = run_vit(m_, c, px);
    wd_.started = 0;
    if (f.rq.pulling && b0 == 0) f.rq.conn->pulls.consumed(req, (uint32_t)i);  // copied into the staging buffer: the slot's bytes go
    const double ms = 1e3 * (now_s() - t0);
    encode_us_total_ += (uint64_t)(1e3 * ms), encode_images_total_ += b1 >= vitsched::kBlocks;  // STATS: the encoder's own time
    enc_gap_us_ += (uint64_t)(1e3 * ms), encode_gap_max_us_ = std::max(encode_gap_max_us_, enc_gap_us_);  // since the last decode step
    enc_cost_.observe(ms, g.patches(), b1 - b0);
    if (st != model::Model::kVitOk) {
      enc_mark_.clear();
      f.err = "the image encoder's four ranks disagree on image " + std::to_string(i + 1) + " of this request (its merger's output)";
      r.fail = true;
      return -1;
    }
    enc_mark_.ran(req, i, b1);
    if (b1 >= vitsched::kBlocks) {
      f.enc[(size_t)i] = 1;
      if (f.rq.pulling) f.rq.conn->pulls.done(req, (uint32_t)i);
      if (g_log_detail)
        std::printf("serve: req %llu image %d of %zu encoded: %d patches, %d rows in %.1f ms (blocks [%d, %d) the last)\n", (unsigned long long)req, i + 1,
                  f.rq.spans.size(), g.patches(), g.rows(), ms, b0, b1);
    }
    return 0;
  }
  // Images [first, first + count) of the pixel request, whole, two in flight in one command (kCmdVitUnit, Model::vision_unit): the
  // unit's records go to the other ranks as the command's payload, rank 0 passes their pixels. 0: done; <0: the request ended in an
  // error (r.fail, Flight::err: the vote named the image).
  int vit_encode_unit(Reader& r, int first, int count) {
    static_assert(model::Model::kVitUnitMax == vitsched::kUnitMax, "a unit's images: the scheduler's cap is the command's");
    Flight& f = *r.f;
    const uint64_t req = f.rq.h.req_id;
    if (enc_mark_.active())
      die("serve: BUG: request %llu: an image unit while image %d of request %llu is between its blocks (next %d)", (unsigned long long)req,
          enc_mark_.image, (unsigned long long)enc_mark_.req, enc_mark_.next);
    if (count < 2 || count > model::Model::kVitUnitMax || first < f.img_first || first + count > (int)f.rq.spans.size())
      die("serve: BUG: request %llu: an image unit of images [%d, %d) (its rows hold spans from %d, %zu spans)", (unsigned long long)req, first + 1,
          first + count + 1, f.img_first + 1, f.rq.spans.size());
    std::vector<model::Model::VitUnitImage> u((size_t)count);
    std::vector<const uint8_t*> px((size_t)count);
    size_t row0 = 0;
    for (int k = f.img_first; k < first; ++k) row0 += f.rq.spans[(size_t)k].rows;
    double fit = 0;  // the images one after the other, by the cost
    int patches = 0;
    for (int k = 0; k < count; ++k) {
      const int i = first + k;
      const pixels::Grid& pg = f.rq.px.grids[(size_t)i];
      u[(size_t)k] = {i - f.img_first, (int32_t)row0, (int32_t)pg.n_h, (int32_t)pg.n_w};
      row0 += f.rq.spans[(size_t)i].rows;
      px[(size_t)k] = pixels_of(f, i);
      // checked before the command goes to the other ranks: a stop here leaves no rank inside an image command
      if (!px[(size_t)k]) die("serve: BUG: request %llu image %d's unit with its pixels not here", (unsigned long long)req, i + 1);
      fit += enc_cost_.image_ms(pg.n_h * pg.n_w), patches += pg.n_h * pg.n_w;
    }
    for (int k = 0; k < count; ++k) res_arm(f, first + k);  // stored when its rows are written
    Cmd c{};
    c.op = kCmdVitUnit;
    c.vit_key = f.img.key, c.n = count;
    issue(c);
    bcast_payload(ring_, u.data(), u.size() * sizeof(u[0]), 0);
    const double t0 = now_s();
    wd_.started = t0;
    int bad = -1;
    const int st = run_vit_unit(m_, c, u.data(), px.data(), &bad);
    wd_.started = 0;
    if (f.rq.pulling)
      for (int k = 0; k < count; ++k) f.rq.conn->pulls.consumed(req, (uint32_t)(first + k));  // copied into the staging buffers: the slots' bytes go
    const double ms = 1e3 * (now_s() - t0);
    encode_us_total_ += (uint64_t)(1e3 * ms), encode_images_total_ += (uint64_t)count;  // STATS: the encoder's own time
    enc_gap_us_ += (uint64_t)(1e3 * ms), encode_gap_max_us_ = std::max(encode_gap_max_us_, enc_gap_us_);  // since the last decode step
    enc_cost_.observe_unit(ms, fit);
    if (st != model::Model::kVitOk) {
      f.err = "the image encoder's four ranks disagree on image " + std::to_string(first + (bad >= 0 ? bad : 0) + 1) + " of this request (its merger's output)";
      r.fail = true;
      return -1;
    }
    for (int k = 0; k < count; ++k) {
      f.enc[(size_t)(first + k)] = 1;
      if (f.rq.pulling) f.rq.conn->pulls.done(req, (uint32_t)(first + k));
    }
    if (g_log_detail)
      std::printf("serve: req %llu: images %d-%d of %zu encoded as one overlapped unit: %d patches in %.1f ms (%.0f %% of them one after the other, kov %.2f)\n",
                  (unsigned long long)req, first + 1, first + count, f.rq.spans.size(), patches, ms, fit > 0 ? 100.0 * ms / fit : 0.0, enc_cost_.kov);
    return 0;
  }
  // The encode unit due before the rows piece [r.pos, r.pos + R)
  // of a pixel request: 0 none, 1 a unit ran, 2 it waits for its
  // first image's pixels, -1 the request ended. Its budget is
  // the gap less the run's edge while sessions decode, unless
  // the prompt is read in one run (go()). A pulling request asks
  // for the next images ahead (pull_window).
  int vit_step(Reader& r, int R) {
    Flight& f = *r.f;
    r.pending = -1, r.room = false, r.lend_wait = false, r.enc_wait = false, r.slot_wait = false, r.twin_wait = false;
    // every image this read reaches is written: nothing more is owed to the encoder, so its work areas go back to the store now (the
    // lease tick gives them back) and not at the reply's end. This comes before the guard below, which ends a request whose areas are not held.
    if (encode_finished(f, r.pos)) {
      if (o_.leases) table_.encode_done(conn_key(f.rq.conn), f.rq.h.req_id);
      return 0;
    }
    // an encode with the work areas not held ends the request, never a die on every rank
    if (m_.vision_state() != 1) {
      f.err = "the image encoder's work areas are not held: its images cannot be read";
      r.fail = true;
      return -1;
    }
    // the encoder beside decode: while sessions decode, a read in pieces queues its images whole on the
    // encoder's own SMs and reads its rows once they are written; the decoders never stop for it. Otherwise the images queued beside
    // decode end first and the encode runs in place, in units
    const bool beside = m_.vision_beside_sms() > 0 && il_.on && !rot_.empty() && !r.whole && !enc_mark_.active();
    if (beside_settle(f, !beside, r.whole) < 0) {  // a read whole waits for every job, including a stored image's load (it never queued one: res_try_load)
      r.fail = true;
      return -1;
    }
    if (beside) return vit_beside(r, R);
    if (const int w = res_wait(r, R)) return w;  // in place: a stored image's load is a job, waited for by the read, not by the loop
    double budget = std::numeric_limits<double>::max();
    if (!r.whole && il_.on && !rot_.empty()) budget = std::max(1.0, (double)il_.gap_ms - edge_ms(step_ms()));
#ifdef DSGB10_TEST_FAULTS
    if (const char* b = std::getenv("DSGB10_VIT_BUDGET_MS")) budget = std::atof(b);  // tests: the encode cut as finely as asked (0.001: a block at a time)
#endif
    vitsched::Unit u;
    if (f.rq.pulling) {
      if (pull_window(r) < 0) return -1;
      if (const int w = res_wait(r, R)) return w;  // the window just queued the load of an image this piece reaches, so the read waits for it
      const uint64_t req = f.rq.h.req_id;
      const pull::Slots& sl = f.rq.conn->pulls;
      const pull::Next nx = pull::pulled_unit(vit_imgs(f), r.pos, R, budget, enc_cost_, enc_mark_, req, [&](int k) { return sl.ready(req, (uint32_t)k); });
      if (!r.whole && (nx.pending || nx.u.kind == vitsched::Unit::Encode)) {
        if (made_elsewhere(f, nx.u.first)) return twin_waits(r, nx.u.first);
        if (stored_now(r, nx.u.first)) return 1;
      }
      if (nx.pending) return pull_pending(r, nx.u.first);
      u = nx.u;
      if (u.kind == vitsched::Unit::Encode && u.count > 1 && !r.whole && twinned(f))  // one encode for one image
        u.count = imgtwin::unit_upto(u.first, u.count, [&](int k) { return res_key(f, k); }, [&](int k) { return result_now(f, k) || made_elsewhere(f, k); });
      if (f.img_grow && u.kind == vitsched::Unit::Encode)
        if (const int e = img_grow(r, u)) return e;  // no room for its first image's rows: the read waits for room
    } else {
      u = vitsched::next_unit(vit_imgs(f), r.pos, R, budget, enc_cost_, enc_mark_, f.rq.h.req_id);
    }
    if (u.kind == vitsched::Unit::Rows) return 0;
    if (u.kind == vitsched::Unit::Hold)
      die("serve: BUG: request %llu would encode while image %d of request %llu is between its blocks", (unsigned long long)f.rq.h.req_id,
          enc_mark_.image, (unsigned long long)enc_mark_.req);
#ifdef DSGB10_TEST_FAULTS
    if (std::getenv("DSGB10_VIT_MIDTEST") && u.count >= 2 && !vit_midtest_done_) {  // a second image starts while the first is between its blocks: the engine stops
      vit_midtest_done_ = true;
      (void)vit_encode(r, u.first, 0, 1);
      Cmd c{};
      c.op = kCmdVit;
      c.vit_key = f.img.key, c.vit_span = u.first + 1 - f.img_first, c.vit_nh = f.rq.px.grids[(size_t)u.first + 1].n_h, c.vit_nw = f.rq.px.grids[(size_t)u.first + 1].n_w;
      c.vit_b0 = 0, c.vit_b1 = 1;
      issue(c);
      (void)run_vit(m_, c, pixels_of(f, u.first + 1));
    }
    if (f.rq.pulling)  // image_ab_test's control: a wait inside a unit on the main thread (what the engine must never do), which that test must see
      if (const char* w = std::getenv("DSGB10_PULL_STALL_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(w)));
#endif
    const double t_unit = now_s();
    if (u.count >= 2) {  // whole images, two in flight, in one command (vit_encode_unit)
      if (Io::cancelled(f.rq)) {  // a cancel is taken between commands, never inside one
        r.cancelled = true;
        return -1;
      }
      if (vit_encode_unit(r, u.first, u.count) < 0) return -1;
      if (f.rq.pulling && pull_window(r) < 0) return -1;  // refilled once the unit's images are encoded
      if (!r.whole) note_unit(f.rq.h.req_id, 0, 1e3 * (now_s() - t_unit));
      return 1;
    }
    for (int k = 0; k < u.count; ++k) {
      if (Io::cancelled(f.rq)) {  // a cancel is taken between commands, never inside one
        r.cancelled = true;
        return -1;
      }
      if (vit_encode(r, u.first + k, u.count == 1 ? u.b0 : 0, u.count == 1 ? u.b1 : vitsched::kBlocks) < 0) return -1;
      if (f.rq.pulling && pull_window(r) < 0) return -1;  // refilled as each image is encoded
    }
    if (!r.whole) note_unit(f.rq.h.req_id, 0, 1e3 * (now_s() - t_unit));
    return 1;
  }
  // Whether the pixel request's read has encoded every image it reaches: each span from the first its rows hold is written (enc 1) or lies
  // wholly behind the read position. An image queued beside decode (enc 2) or a stored one being read back is still owed. True when the
  // read reaches no image. False when the flight has no encode state otherwise (no pixels, or its rows were freed at its read's end).
  bool encode_finished(const Flight& f, int pos) const { return lease::encode_finished(f.rq.pixel, f.rq.spans, f.enc, f.img_first, pos); }
  // The image rows among a request's prompt positions [pos, pos + rows) (its spans: what a piece there reads as image rows)
  int img_rows_in(const Flight& f, int pos, int rows) const {
    int n = 0;
    for (const fe::ImageSpan& sp : f.rq.spans) {
      const int a = std::max(pos, (int)sp.start), b = std::min(pos + rows, (int)(sp.start + sp.rows));
      if (b > a) n += b - a;
    }
    return n;
  }
  // Flight f's images queued beside decode (Flight::enc 2) that the worker finished: written (enc 1; the slot is told) or failed (the
  // request ends in an error). `wait`: the ones still running are waited for (the encode is about to run in place, or the read whole),
  // after the done ones were copied out; the worker never waits for a copy (a job is queued only into a free slot: model/vit_slots.h), so
  // the drain ends. -1: one failed.
  int beside_settle(Flight& f, bool wait, bool with_loads = false) {
    if (beside_copy(f, false) < 0) return -1;
    bool any = false;
    for (size_t i = 0; i < f.enc.size(); ++i) any = any || (f.enc[i] == 2 && (with_loads || i >= f.res_load.size() || !f.res_load[i]));  // a stored image's load is not waited for (res_wait)
    if (!wait || !any) return 0;
    m_.vision_drain(f.img.key, !with_loads);
    return beside_copy(f, false);
  }
  // The stored images' loads whose request's flight was freed before the encoder's worker ended them: each holds its entry until the worker has
  // ended it, and then the command that releases the entry is issued here, on every rank in order (the same command as a job's copy out).
  void orphan_sweep() {
    for (const auto& ks : m_.vision_orphans()) {
      Cmd c{};
      c.op = kCmdVitCopy;
      c.vit_key = ks.first, c.vit_span = (int32_t)ks.second;
      issue(c);
      m_.vision_copy(c.vit_key, c.vit_span);
    }
  }
  // Every reader's done jobs copied out of their slots at every interleaved pass: a slot is free again only
  // once its job was copied, and a reader that waits (for its image, for a slot) runs no vit_step of its own. A failed job's slot is freed
  // too; its request ends at its own reader's next step.
  void beside_sweep() {
    for (const std::unique_ptr<Long>& L : pfq_)
      if (L->begun && !L->f.enc.empty() && beside_copy(L->f, true) < 0) die("serve: BUG: beside_copy failed in a sweep");
  }
  // beside_settle's copies: each done job's rows from its output slot into the store, every rank in order, ahead of any read of them,
  // once a job, at its first image (a unit's images end together). `sweep`: a failed image's job is copied out (nothing written; its slot
  // freed) but left for its reader, which ends the request; else -1 for it.
  int beside_copy(Flight& f, bool sweep) {
    const uint64_t req = f.rq.h.req_id;
    for (size_t i = 0; i < f.enc.size(); ++i) {
      if (f.enc[i] != 2) continue;
      double ms = 0;
      const int st = m_.vision_span_state(f.img.key, (int)i - f.img_first, &ms);
      if (st == 0) continue;
      if (i < f.enc_job.size() && f.enc_job[i] == (int)i) {
        Cmd c{};
        c.op = kCmdVitCopy;
        c.vit_key = f.img.key, c.vit_span = (int32_t)i - f.img_first;
        issue(c);
        m_.vision_copy(c.vit_key, c.vit_span);
        f.enc_job[i] = Flight::kJobCopied;
      }
      if (st == 2) {  // a stored image whose rows were not whole on every rank: its entry is gone (the copy released it), so the image is encoded and its pixels are asked for next
        std::printf("serve: req %llu image %zu of %zu: its stored result was not whole: encoded instead\n", (unsigned long long)req, i + 1, f.rq.spans.size());
        f.enc[i] = 0, f.res_miss[i] = 1, f.res_load[i] = 0, ++res_bad_total_;
        continue;
      }
      if (st < 0) {
        if (sweep) continue;
        f.err = "the image encoder's four ranks disagree on image " + std::to_string(i + 1) + " of this request (its merger's output)";
        return -1;
      }
      f.enc[i] = 1;
      if (i < f.res_load.size() && f.res_load[i]) {  // read back, not encoded, and counted separately
        ++res_loaded_total_;
        if (f.rq.pulling) f.rq.conn->pulls.done(req, (uint32_t)i);
        if (g_log_detail) std::printf("serve: req %llu image %zu of %zu read back from the SSD cache in %.1f ms\n", (unsigned long long)req, i + 1, f.rq.spans.size(), ms);
        continue;
      }
      encode_beside_us_total_ += (uint64_t)(1e3 * ms), ++encode_images_total_;  // STATS: beside decode, apart from the in-place time
      // ... and what the same image costs in place, by the encoder's cost model (learned from the in-place encodes: vitsched::EncCost)
      encode_equiv_us_total_ += (uint64_t)(1e3 * enc_cost_.image_ms((int)f.rq.px.grids[i].n_h * (int)f.rq.px.grids[i].n_w));
      if (f.rq.pulling) f.rq.conn->pulls.done(req, (uint32_t)i);
      if (g_log_detail)
        std::printf("serve: req %llu image %zu of %zu encoded beside decode in %.1f ms\n", (unsigned long long)req, i + 1, f.rq.spans.size(), ms);
    }
    return 0;
  }
  // The encode jobs of flight f in the encoder's output slots: queued and not copied out. A stored image's load is not counted: it holds its
  // slot for milliseconds, and a read at its share must have an encode of its own to wait for
  static int jobs_held(const Flight& f) {
    int n = 0;
    for (size_t i = 0; i < f.enc.size() && i < f.enc_job.size(); ++i)
      n += f.enc[i] == 2 && f.enc_job[i] == (int)i && !(i < f.res_load.size() && f.res_load[i]);
    return n;
  }
  // The read in pieces of a pixel request beside decoding sessions: every image from the read's place whose pixels are here is queued
  // whole for the encoder beside decode (kCmdVit with vit_beside: every rank goes on at once), in order, its rows taken first when they
  // grow image by image; then the piece [r.pos, r.pos + R) reads its rows only once every image it reaches is written. 0: the rows go
  // on; 2: nothing ran (r.pending: its image's pixels are not here, its rows have no room, it is being encoded: r.enc_wait, or it waits
  // for an output slot: r.slot_wait); -1:
  // the request ended.
  int vit_beside(Reader& r, int R) {
    Flight& f = *r.f;
    const uint64_t req = f.rq.h.req_id;
    if (f.rq.pulling && pull_window(r) < 0) return -1;
    // from the first image of its place not queued: the ones whose pixels are here, as one unit of up to pull::kBesideUnitMax (two in
    // flight) or one image, in order, their rows taken first when they grow; then the next, until an image is not here
    const int nimg = (int)f.enc.size();
    int no_slot = -1;  // the image whose job found no free output slot (the queue stops at it)
    for (int i = f.img_first; i < nimg;) {
      const fe::ImageSpan& sp = f.rq.spans[(size_t)i];
      if (f.enc[(size_t)i] != 0 || (int)(sp.start + sp.rows) <= r.pos) {  // written, queued, or behind the read
        ++i;
        continue;
      }
      if (made_elsewhere(f, i)) break;  // the ones after it wait too
      if (stored_now(r, i)) continue;
      vitsched::Unit u;
      u.kind = vitsched::Unit::Encode, u.first = i;
      u.count = pull::beside_unit(i, nimg, [&](int k) { return f.enc[(size_t)k] == 0 && pixels_of(f, k) != nullptr; });
      if (u.count < 1) break;  // its pixels are not here: the ones after it wait (the queue keeps their order)
      if (twinned(f)) u.count = imgtwin::unit_upto(i, u.count, [&](int k) { return res_key(f, k); }, [&](int k) { return result_now(f, k) || made_elsewhere(f, k); });
      // a job only into a free output slot, and only within this request's share of them while others read images too
      // (model/vit_slots.h may_queue): else the read waits for the last image it has queued (their copies free the slots) or, with none
      // of its own queued, for a slot (slot_wait); the done jobs are copied out at every pass (beside_sweep), so one comes
      if (!model::vitslots::may_queue(m_.vision_out_free(), jobs_held(f), image_readers())) {
        no_slot = i;
        break;
      }
      if (f.img_grow && img_grow(r, u)) break;  // no room for its first image's rows now: the read waits for it below (u.count: what fits)
      if (Io::cancelled(f.rq)) {
        r.cancelled = true;
        return -1;
      }
#ifdef DSGB10_TEST_FAULTS
      if (f.rq.pulling)  // the A/B's control beside decode too: a wait on the main thread as images are queued, which the tests must see
        if (const char* w = std::getenv("DSGB10_PULL_STALL_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(w)));
#endif
      size_t row0 = 0;
      for (int k = f.img_first; k < i; ++k) row0 += f.rq.spans[(size_t)k].rows;
      for (int k = 0; k < u.count; ++k) res_arm(f, i + k);  // stored when its job's rows are copied into the store
      if (u.count >= 2) {  // a unit (kCmdVitUnit beside decode): the records as the payload, as vit_encode_unit sends them
        std::vector<model::Model::VitUnitImage> im((size_t)u.count);
        std::vector<const uint8_t*> px((size_t)u.count);
        for (int k = 0; k < u.count; ++k) {
          const pixels::Grid& pg = f.rq.px.grids[(size_t)(i + k)];
          im[(size_t)k] = {i + k - f.img_first, (int32_t)row0, (int32_t)pg.n_h, (int32_t)pg.n_w};
          row0 += f.rq.spans[(size_t)(i + k)].rows;
          px[(size_t)k] = pixels_of(f, i + k);
        }
        Cmd c{};
        c.op = kCmdVitUnit;
        c.vit_key = f.img.key, c.n = u.count, c.vit_beside = 1;
        issue(c);
        bcast_payload(ring_, im.data(), im.size() * sizeof(im[0]), 0);
        int bad = -1;
        (void)run_vit_unit(m_, c, im.data(), px.data(), &bad);  // queued: their pixels are copied
      } else {
        const pixels::Grid& pg = f.rq.px.grids[(size_t)i];
        Cmd c{};
        c.op = kCmdVit;
        c.vit_key = f.img.key, c.vit_span = i - f.img_first, c.vit_row0 = (int32_t)row0, c.vit_nh = pg.n_h, c.vit_nw = pg.n_w;
        c.vit_b0 = 0, c.vit_b1 = vitsched::kBlocks, c.vit_beside = 1;
        issue(c);
        (void)run_vit(m_, c, pixels_of(f, i));  // queued: its pixels are copied
      }
      if (f.enc_job.size() != f.enc.size()) f.enc_job.assign(f.enc.size(), -1);
      for (int k = 0; k < u.count; ++k) {
        if (f.rq.pulling) f.rq.conn->pulls.consumed(req, (uint32_t)(i + k));
        f.enc[(size_t)(i + k)] = 2;
        f.enc_job[(size_t)(i + k)] = i;
      }
      i += u.count;
      if (f.rq.pulling && pull_window(r) < 0) return -1;  // the next ones asked for as these are queued
    }
    if (beside_settle(f, false) < 0) {
      r.fail = true;
      return -1;
    }
    // what the piece waits for (pull::beside_wait): an image not queued first, else the last queued one it reaches, so the decoders'
    // run given meanwhile (pull_run_) ends once the piece can be read, not at every image. An image that found no output slot waits
    // for the last image this read has queued, whose pass frees the slots, not for itself
    std::vector<int> st0(f.enc.size()), ln0(f.enc.size());
    for (size_t i = 0; i < f.enc.size(); ++i) st0[i] = (int)f.rq.spans[i].start, ln0[i] = (int)f.rq.spans[i].rows;
    const pull::BesideWait w = pull::beside_wait(f.enc, st0, ln0, f.img_first, r.pos, R, no_slot);
    if (w.image < 0) return 0;
    r.pending = w.image;
    if (w.queued) {
      r.enc_wait = true;
      return 2;
    }
    if (made_elsewhere(f, w.image)) return twin_waits(r, w.image);
    if (w.image == no_slot) {  // no output slot for its next job and none of its own queued: it waits for one (pull_waits)
      r.slot_wait = true;
      return 2;
    }
    if (r.room) return 2;                                      // img_grow found no room for its rows
    if (f.rq.pulling) return pull_pending(r, w.image);        // its pixels are not here yet
    die("serve: BUG: request %llu image %d is neither queued nor waiting for its pixels or its rows", (unsigned long long)req, w.image + 1);
  }
  uint64_t encode_beside_us_total_ = 0;  // STATS encode_beside_us_total: the worker's time for the images encoded beside decode
  uint64_t encode_equiv_us_total_ = 0;   // STATS encode_equiv_us_total: those images' in-place time by the cost model
  // A pixel request that may not start or resume now (vitsched::may_start): an image of another request is between its blocks.
  bool vit_gated(const Request& rq) const { return rq.pixel && !vitsched::may_start(enc_mark_, true, rq.h.req_id); }
  // The waiting queue's front is the next to start: a gated pixel request does not hold the ones behind it (a text request is never held by it).
  void vit_rotate_wait() {
    for (size_t i = 0; i < wait_.size() && vit_gated(wait_.front()); ++i) {
      wait_.push_back(std::move(wait_.front()));
      wait_.pop_front();
    }
  }
  // the encoder's two work areas run every unit of two or more whole images two in flight (vit_encode_unit): kov from the start
  vitsched::EncCost enc_cost_ = [] {
    vitsched::EncCost c;
    c.kov = vitsched::kOverlapStart;
    return c;
  }();
  uint64_t encode_us_total_ = 0, encode_images_total_ = 0;  // STATS encode_us_total, encode_images_total (vit_encode)
  uint64_t enc_gap_us_ = 0, encode_gap_max_us_ = 0;          // the encoder's own time since the last decode step (step_hook), and STATS's most
  vitsched::Mark enc_mark_;  // the one image between its blocks, across requests
#ifdef DSGB10_TEST_FAULTS
  bool vit_midtest_done_ = false;
#endif

  // Flight f's prompt run in a slot: the request's first (resume false), or the resume of a request whose
  // session lost its slot, which runs the prompt and the tokens sent so far (the session holds them: it
  // restarts at their last position, exact continuation, one row; `keep`: the sessions whose slots it may
  // not take). Either way it sends a token, the flight's next to feed, and leaves its session live in the
  // slot; false when that token (or a cancel) ended the request. The sampler's noise is a function of the
  // seed and the position, so a request run in pieces samples what a single run would. Here the pieces run
  // back to back: the whole-prompt path.
  // What pf_begin did: it began (the slot and the state are set), the request ended at its start (its DONE is sent), or it waits
  // (the pool cannot hold it yet: nothing of it is held, the caller keeps it and asks again).
  enum class Begin { Began, Ended, Waits };
  // go() gives the same answers: Began after the prompt is prefilled and its first token sent, Ended when that token (or a cancel) ended it.
  Begin go(Flight& f, bool resume, const std::set<uint64_t>& keep = {}) {
    Reader r;
    r.whole = true;  // pf_begin takes a pulling read's rows at once for a whole read (it cannot wait for room halfway)
    if (const Begin b = pf_begin(f, resume, keep, r); b != Begin::Began) return b;
    return whole_rest(r) ? Begin::Began : Begin::Ended;
  }
  // The rest of a begun read in one run, go()'s pieces and its end: from pf_begin (go()) or after a pulling read's images were encoded
  // ahead (il_pass), the same pieces either way. False when its first token (or a cancel, or an error) ended the request.
  bool whole_rest(Reader& r) {
    r.whole = true;
    if (const Long* p = paused_read(); p && &p->r != &r) {
      if (turns::whole_on_standing(r.rows_set, paused_on(1) != nullptr)) r.rows_set = 0, r.cap = m_.prefill_rows_cap(0);
      Long* const first = paused_on(r.rows_set);
      if (first) p = first;
      std::printf("serve: req %llu: read whole on the %s set, %s the paused pass of req %llu\n", (unsigned long long)r.f->rq.h.req_id, r.rows_set == 1 ? "lent" : "standing",
                  first ? "after" : "beside", (unsigned long long)p->f.rq.h.req_id);
      std::fflush(stdout);
      if (first) pf_piece(first->r, 0, 0);
      if (first && first->r.pos >= first->r.n) read_ends(*first, false);
    }
    const double t0 = now_s();
    while (r.pos < r.n) {
      if (!pf_piece(r, std::min(r.cap, r.n - r.pos), r.cap)) break;
      if (r.pending >= 0) {  // a pulling request is read whole only with every image it encodes here (read_of): never reached
        std::printf("serve: BUG: req %llu read whole met image %d with its pixels not here; the request ends\n", (unsigned long long)r.f->rq.h.req_id,
                    r.pending + 1);
        r.f->err = "the engine read the request whole before its images were here";
        r.fail = true;
        break;
      }
    }
    pass_ran(r, 1e3 * (now_s() - t0));
    return pf_end(r);
  }

  // The prompt's setup: the slot, where the state comes from, the restart point q, the state operations and the
  // prompt's tokens on every rank. Ended when the request ended here (a resume cancelled, or past the context); Waits when no slot
  // or not enough memory is there for it now (what the running requests are owed leaves less than admission counted).
  Begin pf_begin(Flight& f, bool resume, const std::set<uint64_t>& keep, Reader& r) {
    r.f = &f, r.resume = resume;
    const fe::SubmitHeader& h = f.rq.h;
    const double t0 = r.t0 = now_s();
    std::vector<int32_t>& cont = r.cont;
    if (resume) {
      if (Io::cancelled(f.rq)) return ended_at_start(f, fe::kCancelled);
      cont.reserve(f.rq.prompt.size() + f.out.size());
      cont.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      cont.insert(cont.end(), f.out.begin(), f.out.end());
      if ((int)cont.size() >= ctx_limit()) return ended_at_start(f, fe::kContext);
    }
    const std::vector<int32_t>& prompt = resume ? cont : f.rq.prompt;
    const PromptRef pref{&prompt, &f.rq.spans, &f.rq.lcp};
    const int n = (int)prompt.size();
    r.tu = resume ? &r.resumed : &f.tu;  // the log splits a request's first run
    Turn& tu = *r.tu;
    forget_evicted();
    const int fac = f.fac = std::max(f.fac, factor_for(n));  // a resume's state is read again at the factor its length needs
    if (fac > kBaseFactor && !m_.window_is_open(fac)) {  // admit() and the turns' loop open it first: never reached
      std::printf("serve: req %llu: the window of factor %d is not open; the request ends\n", (unsigned long long)h.req_id, fac);
      return ended_at_start(f, fe::kError);
    }
    unspill(h, fac, need_now(f), keep, pref);

    // ---- the slot, where the state comes from, and from which position on it is computed
    // Only a session of this request's factor can continue it (find_at/acquire): its own, else its base's. A request
    // whose session is at another factor makes a new one (the old stays under an alternate key for its siblings).
    Session* S = acquire(h.session_id, fac);
    Session* src = S;
    uint64_t src_id = h.session_id;
    if (!S && h.base_session_id) src = find_at(h.base_session_id, fac, &src_id);
    if (src && src->factor != fac) die("serve: req %llu: a state of factor %d would continue a run of factor %d", (unsigned long long)h.req_id, src->factor, fac);
    // A pulling request whose read reaches no image from the restart its history offers (lcp at or past every span's end) is counted for
    // no image rows from the first count of its room on (mem_ok below, room_for): its ask goes now. Should the restart chosen below be
    // lower and reach an image, the ask is made anew there and its room counted (img_go).
    if (f.rq.pulling && f.img.key == 0 && !pull::reaches_images(f.rq.spans, src ? std::min(lcp_img(*src, prompt, f.rq.spans), n - 1) : 0))
      img_ask_.taken(h.session_id);
    // the session's own slot. A fork takes its base's when no request of the base is in flight: the base's
    // state goes to the store, and the fork goes on from it in place. A base in flight keeps its slot; its
    // state goes to the store, and the fork starts from there in a slot of its own.
    // With the pool, a slot is taken only when mem_ok() says the pool can hold the request there, with the same
    // `keep` admit() and run() checked: a slot that cannot is left (the session's state to the store), and
    // pick_slot() gives one that can, so room_for() below finds the memory; where the count and the pool disagree the request waits.
    const int need = need_now(f);
    const uint64_t sid = h.session_id, base = bk(h, fac);
    int s = S ? S->slot : -1;
    if (s >= 0 && (!fits(s, need) || !mem_ok(s, need, keep, sid, base, nullptr, pref)))
      persist_slot(s, true, holds(sid, base)), s = -1;  // only another slot has the memory
    if (!S && src && src->slot >= 0) {
      if (!flying_.count(src_id) && fits(src->slot, need) && mem_ok(src->slot, need, keep, sid, base, nullptr, pref)) s = src->slot;
      else persist_slot(src->slot, false, holds(sid, base));
    }
    if (s < 0) s = pick_slot(keep, need, sid, base, pref);
    if (s < 0) return begin_waits(f, "no slot", -1, need, keep, sid, base, pref);
    const bool src_live = src && src->slot == s;
    // the session that holds slot s (unless it is the fork's own base) leaves the line first, in a command of its own:
    // its numbers then belong to a conversation no line holds, which room_for may evict for this request
    if (slot_[s] && slot_[s] != sid && !src_live) persist_slot(s, true, holds(sid, base));
    if (img_extra(sid) > 0) {
      if (Begin b; !rows_room(f, resume, "no room", s, need, keep, sid, base, pref, &b)) return b;
    } else if (!room_for(s, need, keep, sid, base, pref)) {
      return begin_waits(f, "no room", s, need, keep, sid, base, pref);
    }
    wait_logged_ = 0;
    int p = src ? std::min(lcp_img(*src, prompt, f.rq.spans), n - 1) : 0;
    const int parted = p;  // where the prompt leaves src's history, however much of src's state is there to restart from
    if (src && join_incomplete_) {  // the join stopped for want of a number: the restart is planned from what is whole, never past the first slot the store's guard would cut at
      p = model::rules::whole_below(p, [&](int u) { return lists_split(src->h, u); });
    }
    const int end = src ? kept_end(*src, f, resume, p) : -1;
    Plan pl = src ? choose(*src, src_live, p, n, src != S, end >= 0) : Plan{};
    pl = restartplan::whole_only(pl, src && join_incomplete_, [&] { return m_.state_info(src->h).slots; });  // a bookmark that may still be a quarter slot is not read
    if (src && runs_up() && !scored(f)) pl = restartplan::run_up(pl, src_live, m_.state_info(src->h).saved, p, n);
    f.run_up = pl.from >= 0;
    // From a kept end the state is at n, and one row counts as read (end_token)
    const int at = pl.q, q = std::min(at, n - 1), first = std::min(pl.first(), q);
    r.end = pl.end ? end : -1;
    // A pulling request takes its image rows only for a read that reaches an image (pull::reaches_images), and only the rows of the spans
    // that read reaches, from its first row on (pull::take_rows: a follow-up turn whose restart is past all but its newest
    // image takes that image's). A whole read asks for them here, as admission asks for a request's room: note_image_ask, then room_for,
    // then kStReserve and the take below; a read that reaches none takes none, and its ask goes.
    const bool img_go = !f.rq.spans.empty() && (!f.rq.pulling || f.img.key != 0 || pull::reaches_images(f.rq.spans, first));
    if (pull::holds_for_images(pull::reaches_images(f.rq.spans, first), !r.whole, !images_beside() && image_readers(&f) > 0, enc_mark_.active() && enc_mark_.req != h.req_id)) {
      f.img_found = true;
      return begin_waits(f, "another request's images are being read", s, need, keep, sid, base, pref);
    }
    if (o_.leases && f.rq.pixel) {
      const uint64_t ck = conn_key(f.rq.conn);
      if (!img_go) {
        table_.encode_done(ck, h.req_id);  // a read that reaches no image never encodes: its work areas are not kept for it
      } else if (lease::begin_asks_areas(f.rq.pulling, img_go, f.img.key != 0, table_.may_encode(ck, h.req_id))) {
        // its first read's encoding ended and its rows went back (release_read_images): this read encodes again what it reaches, so the
        // work areas are taken again through admit, as for a new request: it waits for them here, never encodes without them. A read admission told
        // it reaches no image is told so no more (must_encode): its ask for the areas stays while it waits
        f.rq.must_encode = true;
        switch (table_.admit(ck, h.req_id, true, pull::kWindowBytes, m_.vision_state() == 1)) {
          case lease::Admit::Go: break;
          case lease::Admit::Wait: return begin_waits(f, "no work areas for its images", s, need, keep, sid, base, pref);
          default: {  // its lease is held to its DONE, so none of these can come: the request ends with an error, never a crash
            f.err = "image memory asked for after the request began: its lease does not hold its read again";
            return ended_at_start(f, fe::kError);
          }
        }
      }
    }
    // A read in pieces (or one whose images are encoded ahead) takes none at its begin: its rows grow image by image as they are encoded
    // (img_grow) and go back behind it (pf_piece). A whole read (go()) takes them here, as it cannot wait for room halfway.
    f.img_allow = 0;
    if (f.rq.pulling && f.img.key == 0) {
      f.img_first = (int)pull::reached_from(f.rq.spans, first);
      f.img_grow = !r.whole;
      if (img_go && f.img_grow) {
        // its rows' allowance is reserved with its line, counted first as admission counts a request's room: a read
        // that waits for room later has rows to read or finds them in its own reservation, never held by decoders that wait to grow. A
        // read whose images are encoded ahead reserves every row: it reads none before all are written (it waits unbegun until they fit)
        size_t span_max = 0;
        for (size_t j = (size_t)f.img_first; j < f.rq.spans.size(); ++j) span_max = std::max<size_t>(span_max, f.rq.spans[j].rows);
        // the cap of the larger set either way: the set is chosen at the begin's end, after a fork's copy may have sent the lent set back
        // (the choice stays at the begin's end, a text read's too)
        const int cap = std::max(m_.prefill_rows_cap(0), m_.prefill_rows_cap(1));
        f.img_allow = pull::read_allowance(pull::take_rows(f.rq.spans, first), (size_t)cap, span_max, r.ahead);
        img_ask_.note(sid, h.req_id, f.img_allow);
        if (Begin b; !rows_room(f, resume, "no room for its image rows' allowance", s, need, keep, sid, base, pref, &b)) return b;
      } else if (!img_go || f.img_grow) {
        img_ask_.taken(sid);
      } else if (const int64_t want = (int64_t)model::imgrows::numbers_for(pull::take_rows(f.rq.spans, first)); img_extra(sid) != want) {
        const bool more = img_extra(sid) < want;
        note_image_ask(f.rq, first);
        if (Begin b; more && !rows_room(f, resume, "no room for its image rows", s, need, keep, sid, base, pref, &b)) return b;
      }
    }
    NVTX_RANGE("req %llu new %d ctx %d %s", (unsigned long long)h.req_id, n - q, n, kHow[pl.how]);
    if (!resume) {
      f.q = q, f.pl = pl;
      // where the state came from, for the log (counts only), and why a start is cold: no base named
      // (the front-end found no session to continue), a session or base this engine does not hold (lost
      // at a restart, or evicted), or a common prefix short of every restart point of the one it holds.
      // A request's first run only: a resume continues from the session's own end.
      char from[192];
      if (!src) {
        if (h.base_session_id)
          std::snprintf(from, sizeof from, "a fork of %016llx, which this engine does not hold",
                        (unsigned long long)h.base_session_id);
        else
          std::snprintf(from, sizeof from, "no base named, and this engine does not hold the session");
      } else {
        const int k = S ? std::snprintf(from, sizeof from, "its own history: common prefix %d ids", p)
                        : std::snprintf(from, sizeof from, "a fork of %016llx: common prefix %d ids",
                                        (unsigned long long)h.base_session_id, p);
        if (pl.how == kCold && k > 0 && k < (int)sizeof from) {
          const int r = first_restart(*src);
          if (r < 0) std::snprintf(from + k, sizeof from - k, ", and it has no restart point");
          else if (p < r) std::snprintf(from + k, sizeof from - k, ", under its first restart point %d", r);
          else std::snprintf(from + k, sizeof from - k, ", and no restart point up to it is usable");
        }
      }
      if (g_log_detail)
        std::printf("serve: req %llu factor %d (window %d): restart: %s; reused %d (%s)\n", (unsigned long long)h.req_id, fac,
                  window_of(fac), from, q, how_of(pl));
    }
    if (src && q > 0) {  // the cut at q copies the chunks the session shares with another (own_tail), a fork's partial piece
      // takes a number per list: those numbers must be there before the operations run (the model dies on a pool held by lines)
      const int64_t cow = (int64_t)m_.state_cow_numbers(src->h, S ? S->h : -1, at);
      // one count with the request's own reservation (room_for above): the copy's numbers must not come out of what the
      // reservation was admitted against
      if (cow > 0)
        give_back(room_n(s, need, keep, sid, base, pref) + cow, keep, sid, base, s, 0,
                  "a request and its copy at the restart point");
    }
    // the operations of this admission (admission_ops.h builds the list from what is decided here)
    admission::In ad;
    ad.slot = s, ad.need = need, ad.src_live = src_live, ad.fac = fac, ad.q = at, ad.how = pl.how, ad.snap = pl.snap, ad.upto = pl.upto, ad.end_row = r.end;
    static_assert(int(kCold) == int(admission::kHowCold) && int(kLive) == int(admission::kHowLive) && int(kEnd) == int(admission::kHowEnd) &&
                      int(kSnap) == int(admission::kHowSnap), "the admission's restart kinds are the server's");
    if (slot_[s] && slot_[s] != h.session_id) {  // the slot's session (a fork's base too) keeps its state in the store
      ad.slot_other = true;
      if (Session* y = find(slot_[s])) {
        // a fork's base on this line saves its turn after the reservation; the fork then takes its numbers by count
        // its end bookmark stays when the fork restores it (choose() planned with it where it is)
        persist_ops(*y, ad.persist, src_live && y == src && pl.how == kEnd);
        y->slot = -1;
      }
      // the line lets its conversation go (it keeps its numbers); a fork's base leaves at the attach below
      slot_[s] = 0;
    }
    // the request's prompt and a horizon of response are committed (growth), and the numbers its image rows will take
    ad.img_extra = (int32_t)img_extra(sid);
    f.upto = need;
    f.lent_upto = 0;
    f.img_resv = f.img_allow;
    if (f.img_allow > 0) img_ask_.taken(sid);  // reserved now: its later room counts ask only beyond it (img_grow)
    if (!S) {
      Session ns;
      ns.h = next_h_++;
      ns.factor = fac;
      ns.ep.value = new_epoch();
      ++sess_gen_;
      if (src) ns.bare_since = src->bare_since;
      S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
      ad.new_session = true;  // the store is told whose conversation it is (kStConv), using the front end's id, the key it is made under
      if (resume && g_log_detail)
        std::printf("serve: req %llu factor %d (window %d): a new session for its %d positions, read again (%s)\n",
                    (unsigned long long)h.req_id, fac, window_of(fac), n - q, kHow[pl.how]);
    }
    ad.s_h = S->h, ad.conv = h.session_id;
    ad.has_src = src != nullptr, ad.src_h = src ? src->h : 0, ad.src_is_s = src == S;
    // the slot holds S: its rows are S's chunk lists (the chunk pool, no copy); a restart brings back only what is below its point. The slot rotates with S's
    // factor from its first step, and the store tags S. With a base, either S's own state is cut to q, or a fork's base's [0, q) is copied into S's numbers (from a
    // base the slot held too); and a fork's snapshots are S's too
    int32_t fork_base = -1;
    std::vector<StateOp> v = admission::build(ad, &fork_base);
    if (fork_base >= 0) fork_base_ = fork_base;
    // the new live state's exact ranges
    if (pl.how == kCold) S->lo = S->clo = S->w = 0;
    else if (pl.how == kRunUp) S->lo = S->clo = S->w = at;  // the rings hold nothing until the read passes it
    else if (pl.how == kSnap) S->lo = pl.snap - 128, S->clo = r.end >= 0 ? at - 1 : at, S->w = at;
    else if (pl.how == kEnd) S->lo = src->end_lo, S->clo = src->end_clo, S->w = src->end_w;
    else S->lo = src->lo, S->clo = src->clo, S->w = src->w;
    slot_[s] = h.session_id;
    S->slot = s;
    S->used = ++clock_;
    S->t_used = unix_now();
    prefix::lose_below(&S->ep, (uint64_t)at, [&] { return new_epoch(); });  // the epoch's first site: the history is cut below what a DONE reported
    S->hist.assign(prompt.begin(), prompt.begin() + at);  // as the store
    S->img = f.rq.spans;  // the request's images: those below q are the base's too (lcp_img), the rest are written by this prefill
    if (r.end >= 0 && src != S) S->pe_snap = src->pe_snap, S->pe_enc = src->pe_enc, S->end_mark = src->end_mark;
    if (S->pe_snap > at) S->pe_snap = -1;  // dropped
    if (S->pe_enc > at) S->pe_enc = -1;
    if (S->end_mark.n > at) S->end_mark = {};
    S->fork_snap = src && src != S ? winsnaps::fork_point(parted, o_.snap_every) : winsnaps::fork_after(S->fork_snap, parted);
    if (pl.how == kRunUp && (src != S || S->fork_snap == winsnaps::kNone)) S->fork_snap = at;  // the next one from here restarts at it
    // CED: S's encoder-only snapshots up to q (a fork's are src's), where its decoder rings are valid
    if (src && src != S) S->enc_snaps = src->enc_snaps;
    S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [at](int x) { return x > at; }),
                       S->enc_snaps.end());
    S->dec_lo = !src || pl.how == kCold ? 0
                : pl.how == kSnap       ? std::max(0, at - 127)
                : pl.how == kEnd        ? src->end_dec_lo
                                        : src->dec_lo;
    // scored: every layer over every row
    const bool every = (h.flags & fe::kFlagPromptLp) != 0;
    r.score = every && !resume;
    if (r.score && q) die("serve: req %llu scores its prompt and starts at %d", (unsigned long long)h.req_id, q);
    const bool ced = o_.ced && n - q >= kReplay && !every;  // else an exact continuation
    if (ced) S->dec_lo = kNever;                  // until the replay has run

    // ---- the prompt's tokens (Engram hashes 3 positions back), with the state operations, in the slot
    {
      Cmd c{};
      c.op = kCmdTokens;
      c.slot = s;
      // copy drafting (model/copy.h) keeps the whole conversation's tokens in the slot's mirror on every rank, so a slot whose
      // session came from the store or another slot needs the whole prompt. With DSGB10_COPY_DELTA a slot whose mirrors are known to
      // hold the prompt's start gets the rest only (pmirror.h: the slot's record names the set that last wrote src's history)
      std::vector<pmirror::Span> img;
      for (const fe::ImageSpan& sp : f.rq.spans) img.push_back({(int32_t)sp.start, (int32_t)sp.rows});
      pmirror::Ask ask;
      ask.on = pm_mode_ > 0, ask.copy = model::copy::mode() != 0, ask.n = n, ask.q = first;
      ask.common = src ? parted : 0, ask.src_gen = src ? src->tok_gen : 0;
      ask.held = pm_.get(s), ask.held_img = &pm_img_[s], ask.img = &img;
      ask.cap = m_.mirror_cap(s);  // the slot's ring: a tail must leave it the whole prompt's last cap positions
      c.pos0 = pmirror::send_from(ask);
      c.n = n - c.pos0;
      if (ask.on && ask.copy) {
        c.mir_gen = ++pm_gen_;  // this set's number: every rank records it with the slot, and S keeps it below
        if (c.pos0 > 0) c.mir_base = ask.held.gen, c.mir_audit = pm_mode_ == pmirror::kAudit;
      }
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations for one command", v.size());
      c.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), c.ops);
      tu = Turn{};
      if (!resume && o_.profile_from_req && h.req_id == o_.profile_from_req && !g_prof) {
        c.flags |= model::kFlagProfile;  // the other ranks open it too (cmd.cpp follow)
        CUDA_CHECK(cudaProfilerStart());
        g_prof = true;
      }
      m_.mark(0);
      issue(c);
      m_.mark(1);
      if (fork_base_ >= 0) split_note(fork_base_), fork_base_ = -1;  // the fork's setup is done: its base, left alone above the fork point, is split again
      const double t_tok = now_s();
      // c.pos0; 0 when the command names a set (mir_base) and a rank's record of the slot differs: the whole prompt
      const TokensFirst tf = tokens_first(ring_, c, pm_, 0);
      std::vector<int32_t> t(prompt.begin() + tf.from, prompt.end());
      for (const fe::ImageSpan& sp : f.rq.spans)  // vision: image positions are dead to Engram (-1)
        for (int k = std::max<int>(sp.start, tf.from); k < (int)(sp.start + sp.rows); ++k) t[k - tf.from] = -1;
      bcast_payload(ring_, t.data(), t.size() * 4, 0);
      tokens_set(m_, c, tf, t.data(), pm_);
      double t_aud = 0;  // DSGB10_COPY_DELTA=2: the time line is the tail's path alone, the audit below is not in it
      if (tf.audit) {    // the whole prompt, as 0 sends it, for every rank's reference set (cmd.h tokens_audit)
        t_aud = now_s();
        std::vector<int32_t> whole(prompt.begin(), prompt.end());
        for (const fe::ImageSpan& sp : f.rq.spans)
          for (int k = std::max<int>(sp.start, 0); k < (int)(sp.start + sp.rows) && k < (int)whole.size(); ++k) whole[k] = -1;
        tokens_audit(ring_, m_, c, tf, whole.data(), h.req_id, pm_, 0);
      }
      pm_img_[s] = std::move(img);
      S->tok_gen = c.mir_gen;  // 0 without DSGB10_COPY_DELTA: no later request finds this history in a mirror
      if (g_log_detail && ask.copy)  // one line a set with any setting, so two settings' times are read from the same line
        std::printf("serve: req %llu pmirror: slot %d, prompt %d, restart %d: tokens sent from %d (%d ids) in %.3f ms%s\n",
                    (unsigned long long)h.req_id, s, n, q, tf.from, n - tf.from, 1e3 * ((tf.audit ? t_aud : now_s()) - t_tok),
                    c.mir_base && !tf.agreed ? "; a rank's record of the slot differed" : c.mir_audit ? "; the audit" : "");
      if (img_go) images(f, s, sid, base);
      tu.ops_ms = 1e3 * (now_s() - (resume ? t0 : f.t_start));
    }
    r.S = S, r.s = s, r.n = n, r.q = first, r.ced = ced, r.pos = first;
    r.up = pl.how == kRunUp ? model::runup::Cut{pl.from, at} : model::runup::Cut{};
    if (!r.whole && !rot_.empty()) beside_.v.push_back({h.req_id, t0, n - first});
    r.rows_set = r.whole && f.whole_set >= 0 && m_.prefill_rows_cap(f.whole_set) > 0 ? f.whole_set : rows_set_of(every, n - first, &r);
    f.whole_set = -1;
    loan_used_ = loan_used_ || r.rows_set == 1;
    r.cap = m_.prefill_rows_cap(r.rows_set);
    return Begin::Began;
  }
  Begin ended_at_start(Flight& f, uint32_t why) {
    finish(f, why);
    return Begin::Ended;
  }
  // pf_begin's third answer: the request stays as it was (a read-back and the line's detach are all it did), the count that let it
  // in disagrees with what the pool can give. One line a request; each retry is the caller's.
  Begin begin_waits(const Flight& f, const char* what, int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base,
                    PromptRef pr) {
    if (wait_logged_ != f.rq.h.req_id) {
      wait_logged_ = f.rq.h.req_id;
      int t = s;
      for (int u = 0; t < 0 && u < (int)slot_.size(); ++u)
        if (fits(u, need)) t = u;
      MemCache mc;
      int64_t have = 0, want = 0;
      mem_sums(t < 0 ? 0 : t, need, keep, sid, base, &mc, &have, &want, pr);
      std::printf("serve: req %llu waits at its start (%s): have %lld, want %lld numbers\n", (unsigned long long)f.rq.h.req_id, what,
                  (long long)have, (long long)want);
    }
    return Begin::Waits;
  }

  // The set of row-sized buffers a prompt that begins now is read on: the lent set when it is held whole on every rank and nobody has asked
  // it back, else the standing one. (Cmd::rows_set; the same value goes to every rank in the piece's command.)
  // `every`: every row through every layer; `r`: a queued one's.
  int rows_set_of(bool every, int rest, const Reader* r = nullptr) const {
    if (every) return 0;
    bool brief = true, first = true;  // read whole
    int there = 0;
    for (const auto& q : pfq_) {
      if (&q->r == r) brief = q->brief, first = push_ && q != pfq_.front();
      else if (q->begun && q->r.rows_set == 1 && q->r.n - q->r.q > o_.prefill_rows) there = std::max(there, rows_left(q->r));
    }
    return turns::begins_on_set(loan_goal_ == 1 && m_.prefill_rows_cap(1) > 0, rest, o_.prefill_rows, model::Model::pair_rows(), slices_on(), there, brief, first);
  }
  static bool slices_on() {  // DSGB10_PF_SLICE=0: pieces of few rows beside decoders, as without them
    static const bool on = [] {
      const char* e = std::getenv("DSGB10_PF_SLICE");
      const bool v = !(e && *e && std::atoi(e) == 0);
      if (!v) std::printf("serve: DSGB10_PF_SLICE=0: beside decoders a long prompt is read in pieces of few rows\n");
      return v;
    }();
    return on;
  }
  il::SliceCost slice_cost_;
  // il_pass's plan for the decoders' run it starts: the layers a step (0: none), the paused read's slot, the layers to go and the last one
  int weave_rate_ = 0, weave_slot_ = -1, weave_set_ = 0, weave_from_ = 0, weave_to_ = 0;
  double weave_step_ms_ = 0;  // the planned step
  double part_owed_ms_ = 0;   // what the last part owes
  bool weave_shut_ = false;  // il::Woven::shut
  bool weaving_ = false;  // the run in progress carries slices: it ends by its count, or for an arrival
  bool wove_ = true;      // the last run that was to carry some did: it had drafts and nobody waited for a turn
  // The paused read with the fewest rows left.
  Long* paused_read() const {
    Long* first = nullptr;
    for (const auto& q : pfq_)
      if (q->begun && q->r.mid_rows > 0 && (!first || rows_left(q->r) < rows_left(first->r))) first = q.get();
    return first;
  }
  Long* paused_on(int set) const {
    for (const auto& q : pfq_)
      if (q->begun && q->r.mid_rows > 0 && q->r.rows_set == set) return q.get();
    return nullptr;
  }
  bool pass_paused(const Session* S) const {
    return std::any_of(pfq_.begin(), pfq_.end(), [&](const auto& q) { return q->begun && q->r.mid_rows > 0 && q->r.S == S; });
  }
  il::Part paused_part(const Reader& r) const { return {m_.prefill_part_rows(r.rows_set), m_.prefill_part_base(r.rows_set), m_.prefill_layers(r.rows_set), m_.prefill_replay(r.rows_set)}; }
  static il::Part new_part(int rows, bool ends) { return {rows, 0, il::kSliceLayers, ends ? il::kReplayLayers : 0}; }
  il::Woven woven_;  // the run's silences
  int rows_left(const Reader& r) const { return il::rows_left(r.n, r.pos, r.mid_rows, m_.prefill_part_rows(r.rows_set), m_.prefill_part_base(r.rows_set), r.mid_from); }
  // Whether r's next pass may pause between layers.
  bool slices(const Reader& r) const {
    const int left = r.n - r.pos;
    return r.mid_rows > 0 || (r.end < 0 && !pull::image_read(r.f->rq.spans, r.pos) && ((r.ced && r.rows_set == 1 && slices_on() && left >= il::kSliceMinRows) || (left <= r.cap && rest_pauses(*r.f, left, r.resume))));
  }
  // Whether a rest of `rows` rows may, images or not.
  bool rest_pauses(const Flight& f, int rows, bool resume) const {
    return slices_on() && il_.on && il_.burst_gap && o_.ced && o_.spec && m_.spec() && (resume || !(f.rq.h.flags & fe::kFlagPromptLp)) &&
           !(resume ? rows <= o_.small_rows : stepped((int)f.rq.prompt.size(), rows));
  }
  // Whether r's next piece, with images left to read, may.
  bool image_pauses(const Reader& r) const { return r.mid_rows == 0 && r.end < 0 && pull::image_read(r.f->rq.spans, r.pos) && rest_pauses(*r.f, r.n - r.pos, r.resume); }
  // Reader::part_ms
  double part_of(const Reader& r) const {
    const int left = r.n - r.pos;
    return left <= r.cap && !pull::image_read(r.f->rq.spans, r.pos) && rest_pauses(*r.f, left, r.resume) ? il::part_ms(slice_cost_.read_ms(left), step_ms(), il_.gap_ms) : 0.0;
  }
  bool goes_in_parts(const Flight& f, int rows, bool resume) const {
    return decoders_now() > 0 && rest_pauses(f, rows, resume) && il::read_parts(slice_cost_.read_ms(rows), step_ms(), il_.gap_ms) > 1;
  }
  static bool reads_nothing(const Long& x) { return x.begun && x.r.end >= 0 && !x.ahead; }
  // il::next_read of the begun readers
  Long& due_reader(Long& first) const {
    const bool dues = il_.burst_gap && !rot_.empty();
    std::vector<Long*> c;
    std::vector<il::Reading> v;
    int at = -1;
    for (const auto& q : pfq_) {
      if (!q->begun || pull_waits(*q)) continue;
      if (q.get() == &first) at = (int)c.size();
      c.push_back(q.get()), v.push_back({rows_left(q->r), dues ? q->r.due_ms : 0.0, q->r.mid_rows > 0 && q->r.part_ms > 0, reads_nothing(*q)});
    }
    const int i = il::next_read(v, at);
    return i < 0 ? first : *c[(size_t)i];
  }
  static bool one_pass(const Reader& r) { return r.n - r.q <= r.cap; }
  // il::due_after for every reader
  void pass_ran(const Reader& r, double ms) {
    for (const auto& q : pfq_) {
      const bool own = &q->r == &r;
      if (q->begun && (own || (one_pass(r) && r.n - r.q < q->r.n - q->r.q))) q->r.due_ms = il::due_after(q->r.due_ms, own, ms);
    }
  }
  // Whether a shorter prompt waits beside p.
  bool shorter_waits(const Long& p) const {
    return std::any_of(pfq_.begin(), pfq_.end(), [&](const auto& q) {
      return q->begun && !q->r.mid_rows && q->r.rows_set != p.r.rows_set && one_pass(q->r) && !pull_waits(*q) && rows_left(q->r) < rows_left(p.r);
    });
  }
  void read_ends(Long& P, bool member) {
    if (pf_end(P.r)) {
      P.f.t_paused = now_s();
      turns::reader_token(P.f.t_tok, P.f.gap_max, P.resume, P.f.t_first, P.f.t_paused);
      P.f.wt = turns::Wait{false, P.f.t_tok};
      P.f.burst_member = il_.burst_gap == 2 && member && burst_on_beside(P);
      enter_rot(std::move(P.f));
      stalled_ = false;
    }
    drop_long(&P);
  }
  // The plan into a run's command; the run then ends with the step behind its last slice.
  void weave_into(Cmd& c) {
    if (weave_rate_ < 1 || !m_.prefill_paused(weave_set_)) return;
    c.weave_slot = weave_slot_, c.weave_set = weave_set_, c.weave_rate = weave_rate_, c.weave_to = weave_to_;
    c.turn_steps = il::weave_steps(weave_rate_, weave_to_ - weave_from_) + 1;
    c.ahead = 0;  // a step queued behind the next slice would keep an arrival waiting for both; the slice in front of a step hides the launch
    weaving_ = true, woven_ = {weave_rate_, weave_to_ - weave_from_, weave_step_ms_, weave_shut_};
  }

  // ---- the lent prefill row set (model/rows_lend.cu, rows_loan.h) ----
  // loan_goal_: 1 the set is wanted, 0 it is asked back, -1 not steered yet. A prompt being read on it holds it (loan_in_use).
  int loan_goal_ = -1;
  bool loan_forced_ = false;  // a consumer asked it back (give_back's tier 0): it goes whatever the marks say
  int64_t loan_mib_ = 0;  // the set's size, MiB (0: no second set)
  int loan_groups_ = 0;
  double loan_check_ = 0, loan_next_ = 0;
  model::lend::Backoff loan_backoff_;
  uint64_t loan_gen_ = 0;
  bool loan_enabled() const { return loan_mib_ > 0; }
  bool loan_held() const { return m_.tenant_group_count(model::lend::kTenantPrefill) > 0; }
  bool loan_in_use() const {
    for (const auto& q : pfq_)
      if (q->begun && q->r.rows_set == 1) return true;
    return false;
  }
  // One line on rank 0 whenever the loan's reason changes (the start, then every transition), so that a loan that is not held, or not
  // given back, says why: the free groups against the ones the policy needs, the readers it waits for.
  rowsloan::Why loan_why_ = rowsloan::Why::Off;
  rowsloan::Cool loan_cool_;     // the cool-off after a consumer took the set back
  rowsloan::AskPeak ask_peak_;   // the largest ask of give_back in the last ten minutes (what a take must leave)
  int64_t loan_high_ = 0;        // the store's high mark, numbers (max(256 MiB, 1/16 of the store)), in every mode
  bool loan_was_held_ = false;
  bool loan_used_ = false;
  bool loan_why_said_ = false, loan_busy_said_ = false;
  int loan_readers() const {
    int n = 0;
    for (const auto& q : pfq_) n += q->begun && q->r.rows_set == 1;
    return n;
  }
  void loan_say(const rowsloan::State& s, double t) {
    const rowsloan::Why w = rowsloan::why(s);
    if (loan_why_said_ && w == loan_why_) return;
    loan_why_said_ = true, loan_why_ = w;
    using W = rowsloan::Why;
    const long long ready = (long long)s.ready, set = (long long)s.set, keep = (long long)s.keep;
    switch (w) {
      case W::Off: return;
      case W::Changing: return;  // the change's own lines follow
      case W::Held: std::printf("serve: prefill rows: held (%d groups); it goes back last, when a consumer of the pool is still short after the cache, the idle lines, the windows nobody needs and the Engram cache\n", s.held); break;
      case W::HeldGoing: std::printf("serve: prefill rows: asked back by a consumer: waiting for %d prompt(s) reading on the second set\n", loan_readers()); break;
      case W::WaitBackoff: std::printf("serve: prefill rows: not held; the last ask failed and is not repeated yet\n"); break;
      case W::WaitCool: std::printf("serve: prefill rows: not held; a consumer took it back: not asked for another %.0f s (a cool-off of %.0f s)\n", loan_cool_.until - t, loan_cool_.len); break;
      case W::WaitRoom: std::printf("serve: prefill rows: not held; ready %lld numbers, %lld needed (the set's %lld plus %lld to leave): not asked\n", ready, set + keep, set, keep); break;
      case W::WaitCut: std::printf("serve: prefill rows: not held; ready %lld numbers of %lld needed, but the take's cut cannot be cleared (a quarter number in the pool's top %d groups): not asked\n", ready, set + keep, loan_groups_); break;
      case W::WaitRun: std::printf("serve: prefill rows: not held; ready %lld numbers of %lld needed (the set's %lld plus %lld to leave): asked for when no request is in flight\n", ready, set + keep, set, keep); break;
      case W::CanAsk: std::printf("serve: prefill rows: not held; ready %lld numbers, the set's %lld plus %lld to leave: asked for\n", ready, set, keep); break;
    }
    std::fflush(stdout);
  }
  // What a take of the set may count on: the spare numbers (free less every line's reservation) and what the stored conversations no line
  // holds give, copied to the SSD or not (Lender::take's own room: it detaches no line, and the store copies on the spot what has no copy)
  int64_t loan_ready() const { return m_.slot_spare() + (int64_t)m_.state_giveable_all_joint(pins(0, 0, nullptr, true), {}); }

  // Once a second at most: what the policy says now, and the goal it sets (rows_loan.h). The set is kept; only a consumer sends it back
  // (loan_give_way). The pool's questions are read only.
  void loan_policy(double t) {
    if (!loan_enabled() || t < loan_check_) return;
    loan_check_ = t + 1.0;
    m_.tenant_mark_idle(model::lend::kTenantPrefill, !loan_in_use());
    if (rowsloan::came_free(loan_held(), loan_used_, loan_in_use())) loan_used_ = false, room_changed();
    const bool held = loan_held();
    if (held && !loan_was_held_) loan_cool_.taken(t);
    if (!held) loan_forced_ = false;
    loan_was_held_ = held;
    if (m_.tenant_active()) return;
    rowsloan::State s;
    s.enabled = true, s.set = (int64_t)loan_groups_ * model::lend::kGroupNums;
    s.held = m_.tenant_group_count(model::lend::kTenantPrefill);
    s.in_use = loan_in_use();
    s.going_back = held && loan_goal_ == 0;
    s.run_in_flight = !flying_.empty() || !rot_.empty() || !pfq_.empty();
    s.ready = held ? 0 : loan_ready();
    s.keep = rowsloan::keep_of(loan_high_, ask_peak_.peak(t));
    s.cut_free = !held && m_.pool_top_free(loan_groups_);
#ifdef DSGB10_TEST_FAULTS
    if (test_loan_gate_ == 1) s.cut_free = false;  // the loan is not asked for
    else if (test_loan_gate_ == 2) s.cut_free = !held && m_.pool_top_clear(loan_groups_);  // the old gate: a taken number in the top refuses
#endif
    s.backoff = loan_backoff_.blocked((uint64_t)loan_mib_, t, loan_gen_);
    s.cooling = loan_cool_.cooling(t);
    loan_say(s, t);
    if (rowsloan::decide(s) == rowsloan::Act::Ask) {
      loan_goal_ = 1, loan_next_ = 0;
    } else if (!held) {
      loan_goal_ = 0;  // an ask whose conditions went is withdrawn
    } else if (loan_goal_ < 0) {
      loan_goal_ = 1;
    }
  }
  // A consumer (`who`) is short after the cache, the idle lines, the windows nobody needs and the Engram cache gave what they had
  // (rowsloan::give_order): the second set, held and unused, goes back, and is
  // not asked for again before the cool-off. True when its return is under way (the consumer waits for the groups and asks again).
  bool loan_give_way(double t, const char* who) {
    if (!loan_enabled() || !loan_held() || loan_in_use()) return false;
    if (m_.tenant_active()) return m_.tenant_change_id() == model::lend::kTenantPrefill;
    if (loan_backoff_.blocked(0, t, loan_gen_)) return false;
    if (loan_goal_ != 0) {
      loan_cool_.forced(t);
      std::printf("serve: %s needs the pool's memory (spare %lld numbers) and the cache, the idle lines, the unused windows and the Engram cache gave what they had: the prefill's second set of row buffers "
                  "goes back; not asked for again for %.0f s\n", who, (long long)m_.slot_spare(), loan_cool_.len);
      loan_goal_ = 0, loan_next_ = 0, loan_forced_ = true, loan_why_said_ = false;
    }
    return true;
  }

  // Whether a first run's prompt of n positions, R of them to read, is read by one decode step.
  // DSGB10_REUSE_EXACT=1: a reused prompt's short remainder (at most --small-rows positions after its restart point) takes the
  // prefill path, not one decode step. The step sums in another order than the prefill, so a request sent again would leave
  // a state that is not its cold prefill's, and its reply could differ at a near-tie. A whole prompt of at most --small-rows
  // positions (its cold run steps it too) and a time-sliced request's resume keep the step. 0 / unset: as without it.
  bool stepped(int n, int R) const {
    static const int reuse_exact = [] {
      const char* e = std::getenv("DSGB10_REUSE_EXACT");
      const int v = e && *e ? std::atoi(e) : 0;
      if (v < 0 || v > 1 || (e && *e && !(e[0] >= '0' && e[0] <= '1' && e[1] == 0))) die("DSGB10_REUSE_EXACT=%s: 0 or 1", e);
      if (v) std::printf("serve: DSGB10_REUSE_EXACT=1: a reused prompt's remainder of at most --small-rows positions takes the prefill path\n");
      return v;
    }();
    return R <= o_.small_rows && (reuse_exact < 1 || n <= o_.small_rows);
  }

  // Lets go of r's paused pass on every rank: the conversation ends where it began.
  void drop_pass(Reader& r) {
    Session* const S = r.S;
    const int at = m_.prefill_paused(r.rows_set), of = m_.prefill_layers(r.rows_set) + m_.prefill_replay(r.rows_set);
    Cmd c{};
    c.op = kCmdPrefill;
    c.slot = r.s;
    c.pos0 = r.pos, c.rows = r.mid_rows, c.rows_set = r.rows_set;
    c.handle = S->h;
    c.flags = kPfResume | kPfDrop;
    issue(c);
    wd_.started = now_s();
    run_prefill(m_, c);
    wd_.started = 0;
    S->w = std::max(S->w, r.pos + r.mid_rows);
    const int held = std::max(r.pos, r.up.first);
    S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [&](int sn) { return sn > r.pos; }), S->enc_snaps.end());
    state({{kStDrop, S->h, held, 0}});
    if (held > r.pos) state({{kStDropSnap, S->h, held, 0}});  // the pass took it
    std::printf("serve: req %llu: its client left: the pass of %d rows from %d on is let go of before layer %d of %d\n", (unsigned long long)r.f->rq.h.req_id, r.mid_rows, r.pos, at, of);
    r.mid_rows = r.mid_from = 0;
  }

  // One piece of the prompt: rows [pos, pos + R), the next piece's Engram look-ahead sized next_rows. False when
  // the request was cancelled before it (nothing run; a paused pass is let go of).
  // `cut`: the pass pauses before that encoder layer (0: it runs to its end). While one is paused (Reader::mid_rows) a call goes on with it, whatever R says.
  bool pf_piece(Reader& r, int R, int next_rows, int cut = 0) {
    const bool more = r.mid_rows > 0;
    if (more) R = r.mid_rows;
    Flight& f = *r.f;
    const fe::SubmitHeader& h = f.rq.h;
    const std::vector<int32_t>& prompt = r.prompt();
    Session* S = r.S;
    const int s = r.s, n = r.n;
    const bool ced = r.ced, resume = r.resume;
    int& pos = r.pos;
    model::SampleOut& first = r.first;
    int& first_row = r.first_row;
    Turn& tu = *r.tu;
    if (Io::cancelled(f.rq)) {
      if (more) drop_pass(r);
      r.cancelled = true;
      return false;
    }
    if (more) {
      Cmd c{};
      c.op = kCmdPrefill;
      c.slot = s;
      c.pos0 = pos, c.rows = R, c.rows_set = r.rows_set;
      c.handle = S->h;
      c.flags = kPfResume;
      c.next = r.mid_next, c.cut = cut;
      issue(c);
      part_read(h.req_id);
      const uint64_t k = run_prefill(m_, c);
      publish();
      return pf_ran(r, R, k, cut);
    }
#ifdef DSGB10_TEST_FAULTS
    if (r.end >= 0 && test_end_fault() && h.max_new_tokens == 7) {
      for (const double t = now_s(); !Io::cancelled(f.rq) && now_s() - t < 5;) usleep(1000);
      return r.cancelled = true, false;
    }
#endif
    if (r.end >= 0) return end_token(r);
    if (f.rq.pixel)  // vision: an image the piece reaches is encoded first, as a unit of its own (2: its pixels are pending, r.pending)
      if (const int e = vit_step(r, R)) return e > 0;
    if ((f.lent_upto > 0 || r.lend_noted) && !line_regrow(r, R)) return true;  // its lent line has no room for this piece yet: nothing ran (r.pending, r.room)
    // vision: a request read whole since this read's last piece set its own view of the images (images()) and cleared it: this flight's
    // spans go to every rank again before its rows are read
    if (f.img.key != 0 && view_key_ != f.img.key) images(f, s, 0, 0);
    const bool last = pos + R == n;
    if (R > r.cap) die("serve: a piece of %d rows on a set of %d (req %llu)", R, r.cap, (unsigned long long)h.req_id);
    Cmd c{};
    c.slot = s;
    c.pos0 = pos;
    c.rows = R;
    c.rows_set = r.rows_set;
    c.sp = f.sp;
    c.handle = S->h;
    if (const int q = r.up.first; r.up.from >= 0 && pos < q && q <= pos + R && q == S->fork_snap && q % o_.snap_every) c.snaps[c.n_snaps++] = q;
    // the fork point and waiting prompts' places go in first
    if (const int fp = S->fork_snap; fp > pos && fp <= pos + R && fp >= std::max(128, r.up.first) && fp % o_.snap_every == 0 && c.n_snaps < kMaxSnaps) c.snaps[c.n_snaps++] = fp;
    const int own = c.n_snaps;
    keep_forks({pos, pos + R, r.up.first, c.snaps, c.n_snaps, kMaxSnaps}, h.session_id, f.rq);
    if (g_log_detail && c.n_snaps > own) {
      std::printf("serve: req %llu: restart places for waiting prompts in the piece at %d of %d rows:", (unsigned long long)h.req_id, pos, R);
      for (int i = own; i < c.n_snaps; ++i) std::printf(" %d", c.snaps[i]);
      std::printf("\n");
    }
    for (int sn = (pos / o_.snap_every + 1) * o_.snap_every; sn <= pos + R; sn += o_.snap_every)
      if (sn >= std::max(128, r.up.first) && c.n_snaps < kMaxSnaps && std::find(c.snaps, c.snaps + c.n_snaps, sn) == c.snaps + c.n_snaps &&
          (!o_.snap_thin || winsnaps::wanted(sn, n, o_.snap_every, S->fork_snap)))
        c.snaps[c.n_snaps++] = sn;  // none that the prompt's end would thin at once
    std::sort(c.snaps, c.snaps + c.n_snaps);
    room_for_bookmarks(c.n_snaps, {}, h.session_id, bk(h, f.fac));
    wd_.started = now_s();
    bool img = false;  // vision: rows of an image span take the chunk path (the step path has no injection)
    for (const fe::ImageSpan& sp : f.rq.spans) img = img || (int)(sp.start + sp.rows) > pos;
    if ((resume ? R <= o_.small_rows : stepped(n, R)) && !ced && !img && !r.score) {
      c.op = kCmdRows;
      std::copy(prompt.begin() + pos, prompt.begin() + pos + R, c.tokens);
      issue(c);
      part_read(h.req_id);
      const uint64_t k = run_rows(m_, c);
      first = m_.wait(k);
      tu.rows_ms += m_.last_gpu_ms();
      first_row = R - 1;
      S->w = std::max(S->w, pos + R + (m_.spec() ? model::copy::verify_reach(dspark::draft_rows(), (model::copy::mode() & model::copy::kRows) != 0) : 0));  // its draft's block keys
    } else {
      c.op = kCmdPrefill;
      c.from = r.up.from, c.first = r.up.first;
      const bool watch = memwatch::chunk_ride_due(mem_watch_on(), now_s(), watch_at_);  // the memory watch rides this chunk
      c.flags = (last ? kPfSample : 0) | (ced ? kPfCed : 0) | (watch ? kPfWatch : 0) | (r.score ? kPfScore : 0) | (model::Model::prefill_apart_asked() ? kPfApart : 0) |
                (uint32_t)(model::Model::pair_rows() / 64) * kPfFrom;
      const int rest = n - pos - R;
      c.next = rest > o_.small_rows || (ced && rest > 0) ? std::min(next_rows, rest) : 0;
      for (int i = 0; i < c.n_snaps; ++i)
        if (ced && c.snaps[i] < n) S->enc_snaps.push_back(c.snaps[i]);  // the replay covers only one at n
      c.cut = cut;
      r.mid_next = c.next;
      const int had = r.looked_at == pos ? r.looked : 0;  // 0: none
      r.looked = c.next, r.looked_at = pos + R;
      uint64_t sent = 0, needed = 0;
      m_.take_embed_rows(&sent, &needed);  // what others' passes left in it
      issue(c);
      part_read(h.req_id);
      if (watch) mem_watch_note(watch_over(), ids_bytes());
      const uint64_t k = run_prefill(m_, c);
      m_.take_embed_rows(&sent, &needed);
      if (g_log_detail)
        std::printf("serve: req %llu piece at %d of %d rows: lookups were made for %d; embedding rows between ranks %llu for %llu\n", (unsigned long long)h.req_id, pos, R, had, (unsigned long long)sent, (unsigned long long)needed);
      if (watch) {  // every rank has read: rank 0's run_prefill returns after the all-gather
        watch_at_ = now_s();
        watch_line("in a prompt's chunk");
      }
      publish();  // the STATS frame is built while the device computes the chunk, not in the gap before the next one
      return pf_ran(r, R, k, cut);
    }
    return pf_read(r, R);
  }
#ifdef DSGB10_TEST_FAULTS
  // DSGB10_END_FAULT, by max_tokens. 6: the kept end's entry goes to another prompt; 7: the client leaves before the first token
  static bool test_end_fault() {
    static const bool on = std::getenv("DSGB10_END_FAULT") != nullptr;
    return on;
  }
#endif
  // The first token from the kept end in the slot
  bool end_token(Reader& r) {
#ifdef DSGB10_TEST_FAULTS
    if (test_end_fault() && r.f->rq.h.max_new_tokens == 6) {
      Cmd t{};
      t.op = kCmdState;
      t.slot = r.s;
      t.ops[t.n_ops++] = {kStEndKeep, r.S->h, r.end, r.n};
      issue(t);
    }
#endif
    Cmd c{};
    c.op = kCmdPromptEnd;
    c.slot = r.s, c.handle = r.S->h;
    c.pos0 = r.n, c.rows = 1, c.sp = r.f->sp;
    wd_.started = now_s();
    issue(c);
    r.first = m_.wait(m_.prompt_end_sample(c.pos0, c.sp)), r.first_row = 0;
    r.tu->rows_ms += m_.last_gpu_ms();
    return pf_read(r, 1);
  }
  // A prefill command ran (`k`: the step that sampled, ~0 without one): the pass paused, or it is read. Only a command with a cut can leave its pass paused:
  // another read's may be, while this one ran.
  bool pf_ran(Reader& r, int R, uint64_t k, int cut) {
    const bool last = r.pos + R == r.n;
    if (const int at = cut > 0 ? m_.prefill_paused(r.rows_set) : 0) {
      m_.drain();
      wd_.started = 0;
      r.mid_rows = R, r.mid_from = at, ++r.pauses;
      return true;
    }
    r.mid_rows = r.mid_from = 0;
    Turn& tu = *r.tu;
    if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0, r.last_row = 0, r.sampled = ++sampled_;
    if (r.score) {
      m_.drain();
      const model::PromptScores sc = m_.scores();
      const fe::PromptLp t{r.f->rq.h.req_id, (uint32_t)r.pos + 1, (uint32_t)sc.lp.size()};
      Frame f(fe::kPromptLp);
      f.add(&t);
      if (!sc.lp.empty()) f.add(sc.lp.data(), sc.lp.size()), f.add(sc.top.data(), sc.top.size()), f.add(sc.top_lp.data(), sc.top_lp.size());
      io_.send(r.f->rq.conn, f.take());
    }
    if (!last) m_.drain();  // every chunk but the last drains here; the last chunk's tail (the draft windows' seeding) drains after tok0 is out
    if (!last) tu.add_split(m_);
    else tu.pending = true;
    ++tu.chunks;
    r.S->w = std::max(r.S->w, r.pos + R);
    return pf_read(r, R);
  }
  // Rows [pos, pos + R) are read.
  bool pf_read(Reader& r, int R) {
    Flight& f = *r.f;
    const fe::SubmitHeader& h = f.rq.h;
    const std::vector<int32_t>& prompt = r.prompt();
    Session* S = r.S;
    const int s = r.s, n = r.n, q = r.q;
    const bool resume = r.resume;
    int& pos = r.pos;
    wd_.started = 0;
    if (r.end < 0) S->hist.append(prompt.begin() + std::max(pos, r.up.first), prompt.begin() + std::max(pos + R, r.up.first));
    pos += R;
    if (r.up.from >= 0 && pos >= r.up.first) S->lo = std::min(S->lo, r.up.first - resend::kRows);  // its windows are whole
    r.piece_at.push_back({now_s(), pos});
    if (g_log_detail) std::printf("serve: req %llu read to %d of %d, %.1f ms since its start\n", (unsigned long long)h.req_id, pos, n, 1e3 * (r.piece_at.back().first - f.t_start));
    if ((int)r.piece_at.size() > reclaim::kRatePieces) r.piece_at.erase(r.piece_at.begin());
    if (f.img_grow && f.img.key != 0) img_trim(f, pos, s);  // a pulling read's rows wholly behind it go back
    if (!resume) {  // the dashboard: this request's prompt tokens computed, of those it computes (after the reuse)
      const int kept = std::max(q, r.up.first);  // a run-up's rows are kept ones read again
      const fe::Progress pr{h.req_id, (uint32_t)std::max(pos - kept, 0), (uint32_t)(n - kept)};
      io_.send(f.rq.conn, Frame(fe::kProgress).add(&pr).take());
    }
    return true;
  }

  // The snapshot a first run's prompt of even length n leaves for the same prompt sent again (Session::pe_enc, resend.h's rule): a
  // snapshot of every layer at the run's restart point q or at n - 2, or the encoder's at n - 128. Taken from the working ring when
  // the session does not hold one there; the ring holds no valid decoder rows below n - 128 after a CED run, so that one is an
  // encoder snapshot (Session::enc_snaps). Read before pe_snap's command, which keeps the previous prompt's end snapshot when it is
  // this point (a short turn that restarted from it).
  resend::Point resend_point(const Flight& f, const Reader& r, const Session& S, int n) const {
    const std::vector<int> held = m_.state_info(S.h).snaps;
    const int q = f.q;
    const bool q_full = std::find(held.begin(), held.end(), q) != held.end() &&
                        std::find(S.enc_snaps.begin(), S.enc_snaps.end(), q) == S.enc_snaps.end();
    return resend::point(n, q, r.ced, o_.ced, S.lo, S.w, S.dec_lo, q_full);
  }
  // The point in place of the previous prompt's: one the session holds already (a multiple of snap_every the prefill took, the run's
  // restart point) is only kept. The previous one goes in the same command, as pe_snap's does, unless the session keeps it for
  // another reason (its fork point, a multiple of snap_every, the snapshot at this prompt's end).
  void pe_enc_snap(const Flight& f, Session* S, int s, const resend::Point& rp) {
    const int old = S->pe_enc;
    S->pe_enc = -1;
    if (old < 0 && rp.at < 0) return;
    const std::vector<int> held = m_.state_info(S->h).snaps;
    auto has = [&](int x) { return std::find(held.begin(), held.end(), x) != held.end(); };
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    if (old >= 0 && old != rp.at && old != S->pe_snap && old != S->fork_snap && old % o_.snap_every != 0 && has(old)) {
      c.ops[c.n_ops++] = {kStDropSnap, S->h, old, 0};
      S->enc_snaps.erase(std::remove(S->enc_snaps.begin(), S->enc_snaps.end(), old), S->enc_snaps.end());
    }
    if (rp.at >= 0) {
      if (!has(rp.at)) {
        c.ops[c.n_ops++] = {kStSnap, S->h, rp.at, 0};
        room_for_bookmarks(1, {}, f.rq.h.session_id, bk(f.rq.h, f.fac));
        if (rp.enc && std::find(S->enc_snaps.begin(), S->enc_snaps.end(), rp.at) == S->enc_snaps.end()) S->enc_snaps.push_back(rp.at);
      }
      S->pe_enc = rp.at;
    }
    if (c.n_ops) issue(c);
  }

  // The prompt's end: images cleared, the first token sent, the prompt-end snapshot. True when the request goes on
  // decoding; false when the token (or a cancel) ended it.
  bool pf_end(Reader& r) { return pf_first(r) && pf_rest(r); }
  // the pass up to the first token
  bool pf_first(Reader& r) {
    if (r.mid_rows > 0) pf_piece(r, 0, 0);  // a paused pass is finished first
    if (r.pauses > 0)
      std::printf("serve: req %llu: read with %d pauses between layers (a layer of 16,384 rows %.1f ms, inside a run %.1f, a pass's start %.0f, the prompt's end %.0f; "
                  "of 1,000 rows %.1f, inside a run %.1f, the start %.0f; the last pass in parts of %.0f)\n",
                  (unsigned long long)r.f->rq.h.req_id, r.pauses, slice_cost_.layer_ms, slice_cost_.woven_ms, slice_cost_.start_ms, slice_cost_.end_ms, slice_cost_.layer(1000),
                  slice_cost_.layer(1000, true), slice_cost_.few_start_ms, r.part_ms);
    Flight& f = *r.f;
    const bool resume = r.resume, ced = r.ced, cancelled = r.cancelled;
    const int s = r.s, n = r.n;
    Session* S = r.S;
    const double t0 = r.t0;
    if (!f.rq.spans.empty()) {  // vision: the spans are for this prompt's chunks only
      Cmd c{};
      c.op = kCmdImages;
      c.slot = s;
      c.n = 0;
      issue(c);
      m_.set_images(0, nullptr, nullptr, 0);  // the view only: the rows stay in the store until the request ends (a pulling one's: below)
      view_key_ = 0;
    }
    const double t_first = r.t_first = now_s();
    if (il::BesideRead* const b = beside_.of(f.rq.h.req_id)) b->to = t_first;
    if (resume) f.resume_s += t_first - t0;
    else f.t_first = t_first;
    if (ced && !cancelled) S->dec_lo = n - kReplay;
    if (cancelled || r.fail || Io::cancelled(f.rq)) {
      drain_tail();
      return ended(f, r.fail ? fe::kError : fe::kCancelled);
    }

    // ---- the token, the next to feed; then the last chunk's tail drains (pf_rest). A first row with no token ends the request kError (emit)
    if (!emit(f, r.first, r.first_row)) {
      drain_tail();
      return ended(f, fe::kError);
    }
    return true;
  }
  void drain_tail() {
    wd_.started = now_s();
    m_.drain();
    wd_.started = 0;
  }
  // ... and what follows it: the pass's tail, the snapshots at the prompt's end
  bool pf_rest(Reader& r) {
    Flight& f = *r.f;
    const fe::SubmitHeader& h = f.rq.h;
    const bool resume = r.resume;
    const int s = r.s, n = r.n;
    Session* S = r.S;
    Turn& tu = *r.tu;
    const int32_t tok0 = f.out.back();
    drain_tail();
    tu.ops_gpu_ms = m_.mark_ms(0, 1);
    if (tu.pending) tu.add_split(m_);  // the last chunk's
    tu.tail_ms = 1e3 * (now_s() - r.t_first);
    // a pulling request's image rows go at its read's end: its
    // decode never reads them; a later read pulls anew (pf_begin)
    if (f.rq.pulling) release_read_images(f);
    if (o_.leases && f.rq.pixel) table_.encode_done(conn_key(f.rq.conn), f.rq.h.req_id);  // the read is over: whatever flag is left goes
    // the window snapshot at the prompt's end (a first run's): a later request that keeps the prompt but
    // not what was generated after it (an agent dropping the reasoning, say) restarts there
    const resend::Point rp = resume ? resend::Point{} : resend_point(f, r, *S, n);
    if (!resume && r.end < 0 && n >= 128 && n % o_.snap_every != 0 && n != S->pe_snap) {
      Cmd c{};
      c.op = kCmdState;
      c.slot = s;
      if (S->pe_snap >= 0 && S->pe_snap != rp.at) c.ops[c.n_ops++] = {kStDropSnap, S->h, S->pe_snap, 0};
      c.ops[c.n_ops++] = {kStSnap, S->h, n, 0};
      S->pe_snap = n;
      room_for_bookmarks(1, {}, h.session_id, bk(h, f.fac));
      keep_end(r, &c, {n});
      issue(c);
    } else if (!resume) {
      Cmd c{};
      c.op = kCmdState;
      c.slot = s;
      if (keep_end(r, &c, m_.state_info(S->h).snaps)) issue(c);
    }
    if (!resume && r.end < 0) pe_enc_snap(f, S, s, rp);
    if (stop_id(f, tok0)) return ended(f, fe::kStop);
    if ((int)f.out.size() >= (int)h.max_new_tokens) return ended(f, fe::kLength);
    if (f.lent_upto > 0) img_lend_whole(r);  // after the first token: the park, if one is due, is not on the read's way
    return true;
  }

  // Keeps the prompt's end: adds the operation to c. False: nothing to keep
  bool keep_end(Reader& r, Cmd* c, const std::vector<int>& snaps) {
    if (r.end >= 0) return false;  // it is
    r.S->end_mark = {};
    if (!keptend::keeps(r.n, r.last_row, snaps, r.sampled == sampled_)) return false;
    r.S->end_mark = kept_.take(r.n, r.f->sp.ablit);
    c->ops[c->n_ops++] = {kStEndKeep, r.S->h, r.S->end_mark.row | r.last_row << 16, r.n};
    return true;
  }

  // Vision: the flight's spans to every rank for slot s's prefill chunks (kCmdImages), whatever runs between them. Its first
  // go takes the rows' numbers from the store (kStImgTake, the request's own conversation and its base pinned) and sends
  // the rows in pieces, straight from rank 0's copy, which is freed after the last; every later go (a resume included)
  // sends the spans only, and the ranks read the rows they hold. They are freed when the request ends (finish).
  void images(Flight& f, int s, uint64_t sid, uint64_t base) {
    const double t0 = now_s();
    Request& rq = f.rq;
    const imghold::Go g = imghold::on_go(f.img);
    // the spans the rows hold: every span, or a pulling read's from Flight::img_first on (the ones its restart reaches): the
    // ranks number them from 0 (the encoder's span, the prefill's view)
    const size_t k0 = (size_t)f.img_first, ns = rq.spans.size() - k0;
    size_t rows = 0;
    for (size_t i = k0; i < rq.spans.size(); ++i) rows += rq.spans[i].rows;
    Cmd c{};
    c.op = kCmdImages;
    c.slot = s;
    c.n = (int)ns;
    // a pulling read in pieces takes none now: its key is registered and its rows grow image by image (img_grow)
    const bool take = g.take && !f.img_grow;
    if (g.take) {
      f.img.key = next_img_++;
      if (take) {
        for (const int h : pins(sid, base)) c.ops[c.n_ops++] = {kStPin, h, 0, 0};
        c.ops[c.n_ops++] = {kStImgTake, f.img.key, (int32_t)rows, s};
      }
      f.img_held = take ? rows : 0, f.img_freed = 0;
      img_ask_.taken(sid);
    }
    const bool px = rq.pixel;  // pixels: the rows are written by the encoder, one image at a time (vit_step), not sent
    c.rows = g.fill && !px ? 1 : 0;
    c.pos0 = f.img.key;
    c.vit_reg = g.take && px ? 1 : 0;
    issue(c);
    if (g.take && px) m_.vision_register(f.img.key, c.n), f.enc.assign(rq.spans.size(), 0);
    if (take) digest("image take");
    std::vector<int32_t> lh(2 * ns);
    for (size_t i = 0; i < ns; ++i) lh[i] = (int32_t)rq.spans[k0 + i].start, lh[ns + i] = (int32_t)(rq.spans[k0 + i].start + rq.spans[k0 + i].rows);
    bcast_payload(ring_, lh.data(), lh.size() * 4, 0);
    if (g.fill && !px) {
      const size_t total = rq.img.size() / fe::kImageDim;
      for (size_t r0 = 0; r0 < total; r0 += model::Model::kImgStageRows) {
        const size_t n = std::min(model::Model::kImgStageRows, total - r0);
        uint16_t* piece = rq.img.data() + r0 * fe::kImageDim;
        bcast_payload(ring_, piece, n * fe::kImageDim * 2, 0);
        m_.image_fill(f.img.key, r0, n, piece);
      }
      std::vector<uint16_t>().swap(rq.img);  // rank 0 keeps no copy: the store has the rows
    }
    m_.set_images(c.n, lh.data(), lh.data() + c.n, f.img.key);
    view_key_ = f.img.key;
    if (g_log_detail)
      std::printf("serve: req %llu images: %d spans%s, %zu rows, %s in %.1f ms (%zu image numbers held)\n", (unsigned long long)rq.h.req_id, c.n,
                  k0 ? (" (from image " + std::to_string(k0 + 1) + ": its restart is past the others)").c_str() : "", rows,
                  g.fill ? (px ? (take ? "taken, to be encoded here" : "to be taken image by image as they are encoded") : "taken and sent to every rank") : "held", 1e3 * (now_s() - t0), m_.image_numbers());
  }
  // The flight whose spans the prefill's view holds (images(); 0: none, pf_end). A request read whole between the pieces of another
  // image request (an arrival admitted while that read's pixels are pending, or a long prompt's) sets its own view and clears it at its
  // end: the reader's next piece sets its view again (pf_piece), so a piece never meets another flight's spans or none.
  int view_key_ = 0;
  int next_img_ = 1;  // the keys the ranks hold flights' image rows under

  bool ended(Flight& f, uint32_t why) {
    finish(f, why);
    return false;
  }
  static bool stop_id(const Flight& f, int32_t t) { return std::count(f.rq.stop.begin(), f.rq.stop.end(), t) > 0; }

  // Growth (the chunk pool): a request reserves its prompt and a horizon of response (--grow-ahead positions, at most its
  // max_new); a response that reaches its horizon ends its run (a turn) and extends the reservation at its next run when
  // the pool can hold it, else waits like a paused one. The running responses' reservations are the margin new requests
  // are admitted against.
  // Positions a new request may reach before its first extension: its prompt and the horizon (--grow-ahead).
  int need_clamped(const Request& rq) const {
    return (int)std::min<int64_t>((int64_t)rq.prompt.size() + std::min<int64_t>(rq.h.max_new_tokens, o_.grow_ahead),
                                  cap_of(factor_for((int64_t)rq.prompt.size())));
  }
  // A flight's: from where it is (its prompt and what it generated) a horizon on, at most its prompt + max_new and its
  // factor's window.
  int need_now(const Flight& f) const {
    const int64_t at = (int64_t)f.rq.prompt.size() + (int64_t)f.out.size();
    const int64_t end = (int64_t)f.rq.prompt.size() + f.rq.h.max_new_tokens;
    return (int)std::min<int64_t>({at + o_.grow_ahead, end, cap_of(f.fac)});
  }
  bool fits(int s, int need) const { return need <= m_.slot_ctx(s); }
  // The sessions the store leaves alone for a request of session `sid` (forking from `base`): theirs, and those of the
  // slots in `keep` or in flight (all_live: of every slot, which is what Model::slot_reserve leaves alone), as handles.
  std::vector<int> pins(uint64_t sid, uint64_t base, const std::set<uint64_t>* keep = nullptr, bool all_live = false, bool paused_too = true) const {
    std::vector<int> v;
    for (const uint64_t id : {sid, base}) {
      const auto it = id ? sess_.find(id) : sess_.end();
      if (it != sess_.end()) v.push_back(it->second.h);
    }
    if (keep)
      for (const uint64_t id : slot_) {
        if (!id || (!all_live && idle_id(id, *keep, sid, base, paused_too))) continue;
        const auto it = sess_.find(id);
        if (it != sess_.end()) v.push_back(it->second.h);
      }
    return v;
  }
  // Numbers eviction can give back for this request (Model::state_giveable): those only conversations no line holds name,
  // the sessions in pins() excepted.
  int64_t giveable(const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, bool all_live) const {
    return (int64_t)m_.state_giveable(pins(sid, base, &keep, all_live));
  }
  // What persist_slot's commands name for the store to leave alone: the request's own session and its base
  std::vector<int> holds(uint64_t sid, uint64_t base) const { return pins(sid, base); }
  // A session paused between turns (time-slicing): in the turns' queue, not in the run being built. Its slot can be
  // taken: the session's state goes to the store, and it resumes in a slot of its own when its turn comes (go with
  // resume). Without turns (--slice 0) a paused request keeps its slot.
  bool paused(uint64_t id) const {
    if (o_.slice <= 0) return false;
    for (const Flight& f : rot_)
      if (f.rq.h.session_id == id) return true;
    return false;
  }
  // A session whose slot memory the request may take (room_for, mem_ok): not the request's own or its base, not in the
  // run (`keep`), and with no request in flight, or paused between turns. Counting paused ones keeps every admitted
  // request able to run: a flight that lost its slot finds one when its turn comes.
  // `paused_too` false: a paused request's line is not idle (a read-back unit's rule, reclaim::unit_may_detach).
  bool idle_id(uint64_t id, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, bool paused_too = true) const {
    if (id == sid || id == base || keep.count(id)) return false;
    // a request that is not running takes nothing from one that is, so the line of a paused request is not idle for any taker (PICO_OLD_RULES: it is, for a reservation)
    return paused_too ? reclaim::idle_for_taker(flying_.count(id) > 0, paused(id)) : reclaim::unit_may_detach(flying_.count(id) > 0, paused(id));
  }
  // A slot whose session no request uses and the request does not need: its memory can be given back (room_for)
  bool idle_slot(int t, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, bool paused_too = true) const {
    return idle_id(slot_[t], keep, sid, base, paused_too);
  }
  // What the request continues from, read at the moment of the count (never kept across passes: the base may be rewritten
  // meanwhile): its own conversation, else its fork's base. The lists that hold positions below `upto` (where the plan restarts from, Plan::upto, when pieces
  // are out and the prompt is known: the restart point, or the bookmark it restores, whichever is higher; else the request's need for its own conversation,
  // the fork point p = min(lcp_img(base, prompt), n - 1), as the plan computes it, for a base), those
  // in the pool and those only on the disk, the bookmarks' numbers on the disk, and the copies a fork makes at p. mem_ok's want
  // takes the lists in the pool off (they become the slot's) and leaves the bookmarks out (they come back into what is spare:
  // unspill's budget).
  struct RestoreAsk {
    bool found = false, fork = false;
    uint64_t src_id = 0;           // the key of the conversation counted
    int in_pool = 0, on_disk = 0;  // its lists in the pool below the need (a fork: its point), and its lists only on the disk tier below `upto`
    int split = 0;                 // its lists below `upto` that are quarter slots: each needs a whole number to come back into
    int upto = 0;                  // the position the count, a join and the read-back go to (the request's restart: Plan::upto; its need, or a fork's point, when there is no prompt to plan from)
    int64_t bookmarks = 0;         // its bookmarks' numbers on the disk
    int64_t cow = 0;               // a fork's copies at p
  };
  RestoreAsk restore_ask(uint64_t sid, uint64_t base, int need, PromptRef pr) const {
    RestoreAsk a;
    auto it = sid ? sess_.find(sid) : sess_.end();
    int upto = need, p = -1;
    // the common prefix with its history, asked on every pass of a request that waits for room: kept with the request while its session and its prompt stand (lcp_memo.h)
    // (a base whose ids are out of memory has an empty history: the bound n - 1 stands for the prefix, a count that is too big and never too small)
    const auto prefix_of = [&](const Session& x, uint64_t key) {
      const int n = (int)pr.ids->size();
      return lcpmemo::get_or_bound(pr.memo, x.ids_out, key, (uint64_t)x.h, histvec::version_of(x), pr.ids->size(), [&] { return std::min(lcp_img(x, *pr.ids, *pr.spans), n - 1); });
    };
    if (it == sess_.end() && base && base != sid) {
      it = sess_.find(base);
      if (it != sess_.end()) {
        a.fork = true;
        p = pr.ids && !pr.ids->empty() ? prefix_of(it->second, it->first) : 0;
        upto = std::max(0, p);
        a.cow = (int64_t)m_.state_cow_numbers(it->second.h, -1, p);
      }
    }
    if (it == sess_.end()) return a;
    a.found = true, a.src_id = it->first;
    // How far its pieces are read back: to where the request's restart reads them, not to its need (the pieces between the two are dropped by the command's own drop) or
    // a fork's point. The plan is made here, from the store's metadata (it is the same whether the pieces are in the pool or not); the plan the request gets after the
    // read-back is never above it (a cut only removes candidates). The lists in the pool stay counted to the need or the point: they become the line's numbers.
    int read = upto;
    if (pr.ids && !pr.ids->empty() && it->second.slot < 0 && !it->second.ids_out) {  // (its ids out: no history to compare yet, the count stays the need's)
      const model::Model::StateInfo si = m_.state_info(it->second.h);
      if (si.on_disk || si.split) {
        const int n = (int)pr.ids->size();
        if (p < 0) p = prefix_of(it->second, it->first);
        read = restartplan::read_upto(it->second, si, p, n, o_.ced, it->first != sid, kept_row(it->second, *pr.ids, *pr.spans, p) >= 0, runs_up());
      }
    }
    a.upto = read;
    m_.state_list_numbers(it->second.h, upto, &a.in_pool, &a.on_disk, &a.split);
    if (read != upto) {
      int counted = 0;
      m_.state_list_numbers(it->second.h, read, &counted, &a.on_disk, &a.split);
    }
    int all_in = 0, all_disk = 0;
    m_.state_list_numbers(it->second.h, INT_MAX, &all_in, &all_disk);
    a.bookmarks = (int64_t)m_.state_restore_chunks(it->second.h) - all_disk;
    return a;
  }
  // The credit slot s gives: the lists of the conversation the request continues that are in the pool. Not when that
  // conversation holds slot s: they are in the slot's commitment already (own).
  int64_t credit_of(int s, const RestoreAsk& a) const { return a.found && slot_[s] != a.src_id ? model::rules::list_credit(a.in_pool) : 0; }
  // The numbers slot s needs from the pool for the request (mem_ok): see pool_rules.h request_want.
  int64_t want_of(int s, int need, const RestoreAsk& a, int64_t img) const {
    return model::rules::request_want((int64_t)m_.slot_chunks_for(s, need), credit_of(s, a), a.on_disk + a.split, a.bookmarks, a.cow, img);
  }
  // What the reservation of slot s still needs from free and given-back numbers (room_for, the copy at the restart
  // point): the same count, read now, with the slot's own commitment taken off.
  int64_t room_n(int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, PromptRef pr) const {
    const RestoreAsk a = restore_ask(sid, base, need, pr);
    return model::rules::room_want((int64_t)m_.slot_chunks_for(s, need), credit_of(s, a), img_extra(sid)) - own(s, keep, sid, base);
  }
  // The numbers a request's image rows will take at its first go, counted in its want like a restore: admission and room_for
  // find them before the request is let in, and kStReserve reserves them until kStImgTake takes them.
  // The numbers a request's image rows will take, noted for admission and room_for (imghold::Asks): every span's rows, or a pulling read's
  // from its restart q on (pull::take_rows)
  void note_image_ask(const Request& rq, int q = 0) {
    if (rq.spans.empty()) return;
    size_t rows = 0;
    if (rq.pulling) rows = pull::take_rows(rq.spans, q);
    else
      for (const fe::ImageSpan& sp : rq.spans) rows += sp.rows;
    imghold::Hold h;
    h.rows = rows;
    img_ask_.note(rq.h.session_id, rq.h.req_id, imghold::admission_numbers(h));
  }
  int64_t img_extra(uint64_t sid) const { return img_ask_.extra(sid); }
  imghold::Asks img_ask_;  // session id -> numbers its admitted request's image rows will take (until taken or it ends)
  // What slot s's commitment gives a request that takes it: all of it, unless the slot's session stays (the request's base,
  // or one the run keeps). That session keeps its chunk numbers when the request's session takes the line (a line holds
  // no memory of its own; a fork's base is copied into new numbers), so only the reservation above them is the request's.
  int64_t own(int s, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base) const {
    const int64_t c = m_.slot_committed(s);
    return slot_[s] && slot_[s] != sid && !idle_id(slot_[s], keep, sid, base) ? c - m_.slot_mapped(s) : c;
  }
  // What one admission pass reads once (pick_slot asks mem_ok for many slots in turn; the state does not change inside it)
  struct MemCache {
    bool ex = false, gv = false;
    RestoreAsk ask;
    int64_t img = 0, giveable = 0;
  };
  // Whether the pool (Model::slot_*, Options::vmm) can hold `need` positions in slot s: s's own commitment is replaced
  // by the request's; what is uncommitted plus what can be given back (idle slots' memory and, with the store on the
  // pool, what the store holds under unused sessions: room_for, Model::slot_reserve) must cover it. The request's own
  // session and base on disk count as restored first (restore_ask, want_of). Without the pool: always.
  bool mem_ok(int s, int need, const std::set<uint64_t>& keep, uint64_t sid = 0, uint64_t base = 0, MemCache* mc = nullptr,
              PromptRef pr = {}) const {
    MemCache tmp;
    MemCache& c = mc ? *mc : tmp;
    if (!c.ex) c.ask = restore_ask(sid, base, need, pr), c.img = img_extra(sid), c.ex = true;
    const int64_t want = want_of(s, need, c.ask, c.img);
    int64_t have = m_.slot_spare() + own(s, keep, sid, base);
#ifdef PICO_OLD_RULES
    have = idle_sum_have(s, keep, sid, base, have, c, want);
#else
    if (!o_.kv_split) have = idle_sum_have(s, keep, sid, base, have, c, want);  // --kv-split off: the same sum, with the spare signed: smaller by what the reservations exceed the free numbers, equal elsewhere
    else if (have < want) have = pool_have_for(s, keep, sid, base, have);
#endif
    return model::rules::admissible(have, want);
  }
  // The sum without the split tiers (--kv-split off, and PICO_OLD_RULES): each idle line's commitment, then what eviction gives back for the conversations no
  // line holds; it stops adding once `want` is covered. A number two idle lines name is counted by each.
  int64_t idle_sum_have(int s, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, int64_t have, MemCache& c, int64_t want) const {
    for (int t = 0; t < (int)slot_.size() && have < want; ++t)
      if (t != s && idle_slot(t, keep, sid, base)) have += m_.slot_committed(t);
    if (have < want) {
      if (!c.gv) c.giveable = giveable(keep, sid, base, false), c.gv = true;
      have += c.giveable;
    }
    return have;
  }
  // What the pool can give the request in slot s, counted once (pool_rules.h pool_have): the free numbers beside the reservations (`have`),
  // the reservations of the idle lines the request may take (they end with the detach), and what eviction gives back for the conversations
  // of those lines counted as if no line held them, a number two of them name only once. The conversations of the lines are
  // `lines`; the request's own and its base are pinned out as always.
  // copied: without what has no copy yet
  int64_t pool_have_for(int s, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, int64_t have, bool paused_too = true, bool copied = false) const {
    int64_t reservations = 0;
    std::vector<int> lines;
    for (int t = 0; t < (int)slot_.size(); ++t)
      if (t != s && idle_slot(t, keep, sid, base, paused_too)) {
        reservations += m_.slot_unheld_reservation(t);
        const auto it = sess_.find(slot_[t]);
        if (it != sess_.end()) lines.push_back(it->second.h);
      }
    // the cache at rest counts whether it has its copy or not: what has none is copied in the consumer's own pause (give_back, rest_cache_copy)
    const std::vector<int> p = pins(sid, base, &keep, false, paused_too);
    return model::rules::pool_have(have, reservations, (int64_t)(copied ? m_.state_giveable_joint(p, lines) : m_.state_giveable_all_joint(p, lines)));
  }
  // What the pool gives a read-back unit: the sum admission makes (free and unreserved numbers, the reservations of the lines the unit may
  // detach, the store those lines' conversations free), less the lines of paused requests: a unit never takes a request's line.
  int64_t return_room(uint64_t sid, uint64_t base) const {
    return pool_have_for(-1, {}, sid, base, m_.slot_spare(), false);
  }
  // mem_ok's two sums whole (no early stop): what the pool can give the request in slot s, and what it needs
  void mem_sums(int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, MemCache* mc, int64_t* have_out,
                int64_t* want_out, PromptRef pr = {}) const {
    MemCache& c = *mc;
    if (!c.ex) c.ask = restore_ask(sid, base, need, pr), c.img = img_extra(sid), c.ex = true;
    const int64_t have = m_.slot_spare() + own(s, keep, sid, base);
#ifdef PICO_OLD_RULES
    *have_out = idle_sum_have(s, keep, sid, base, have, c, INT64_MAX);
#else
    *have_out = o_.kv_split ? pool_have_for(s, keep, sid, base, have) : idle_sum_have(s, keep, sid, base, have, c, INT64_MAX);
#endif
    *want_out = want_of(s, need, c.ask, c.img);
  }
  // Numbers for `snaps` window bookmarks a command takes (a prefill piece's, a decode run's, the prompt's end): the pool must
  // give them, or the request loses a restart point it would have had. Idle and paused lines let go first (give_back).
  void room_for_bookmarks(int snaps, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base) {
    if (snaps <= 0) return;
    give_back((int64_t)m_.state_bookmark_numbers(snaps), keep, sid, base, -1, (int64_t)m_.state_bookmark_numbers(1), "window bookmarks",
              false);
  }
  // Slot memory for a request of `need` positions in slot s: the least recently used sessions with no request in
  // flight leave their slots (their state saved to the store, their chunks back to the pool) until the pool can
  // commit it, counting what the store will give back at the reservation (giveable, with every slot's session left
  // alone: what Model::slot_reserve does). false when only running requests hold the rest (the caller waits)
  // `tiers`: false for an image request's rows; its tiers run from imgroom::short_step.
  bool room_for(int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, PromptRef pr = {}, bool tiers = true) {
    char why[48];
    std::snprintf(why, sizeof why, "a request of %d positions", need);
    return give_back(room_n(s, need, keep, sid, base, pr), keep, sid, base, s, 0, why, true, true, tiers);
  }
  // Whether the spare numbers and eviction cover `w`
  bool spare_covers(int64_t w, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base) const {
    const int64_t u = m_.slot_spare();
    return u >= w || u + giveable(keep, sid, base, true) >= w;
  }
  // Whether every request in flight holds what it was reserved beyond what is free and what eviction gives: the numbers
  // a consumer asks for (`n`, and best effort `margin` more) must come from free and unreserved numbers and from the
  // conversations no running request uses. Idle and paused lines let their conversations go, least recently used first (the
  // request's own session `sid` and its base excepted, and the sessions in `keep`: they are the request's), then they are
  // evictable store like the rest (Model::state_giveable); when that is not enough, a window no request needs is closed.
  // false: only running requests hold the rest. `skip_slot`: the
  // consumer's own line. `may_close`: a window is closed only
  // for a consumer that would wait or fail, not for a bookmark
  // or a read-back. `tiers`: false for an image take: free
  // numbers, idle lines and the cache at rest only.
  bool give_back(int64_t n, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, int skip_slot, int64_t margin,
                 const char* why, bool may_close = true, bool paused_too = true, bool tiers = true) {
    auto short_by = [&](int64_t w) { return !spare_covers(w, keep, sid, base); };
    ask_peak_.note(now_s(), n + margin);
    if (!short_by(n + margin)) return true;
    std::vector<reclaim::Line> lines;
    for (int t = 0; t < (int)slot_.size(); ++t) {
      if (!slot_[t]) continue;
      const auto it = sess_.find(slot_[t]);
      lines.push_back({t, slot_[t], it == sess_.end() ? 0 : it->second.used, (int64_t)m_.slot_committed(t),
                       idle_slot(t, keep, sid, base, paused_too)});
    }
    reclaim::detach_until(
        std::move(lines), skip_slot, [&] { return short_by(n + margin); },
        [&](int t) {
          std::printf("serve: slot %d (session %016llx) gives its %d chunks back to the pool for %s\n", t,
                      (unsigned long long)slot_[t], m_.slot_committed(t), why);
          persist_slot(t, true, holds(sid, base));
        });
    if (!short_by(n)) return true;
    // cache at rest that has no copy on the SSD yet: what the consumer still lacks of it is copied now, in this pause, and then taken by
    // bookkeeping. Again while the consumer is short and the last pass copied something, so nothing below is touched while uncopied cache at
    // rest is left to copy
    while (rest_cache_copy(n, keep, sid, base, why, may_close))
      if (!short_by(n)) return true;
    // the cache and the idle lines gave what they had. For a consumer that would otherwise wait or fail (never for a bookmark's room or a
    // read-back): a window no request needs is closed, then the Engram cache gives a group, and last the prefill's second set goes back
    // (rowsloan::give_order). A group or the set arrives at its change's poll: the answer is still no, and the consumer asks again
    if (!may_close || !tiers) return false;
    return rowsloan::tiers_give(true, [&] { return close_unused_window(); }, [&] { return engram_give_way(); },
                                [&] { return loan_give_way(now_s(), why); }, [&] { return short_by(n); }) == 1;
  }
  // The numbers a request in slot s still lacks after the usual reclaim.
  int64_t room_lack(int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, PromptRef pr) const {
    return room_n(s, need, keep, sid, base, pr) - m_.slot_spare() - giveable(keep, sid, base, true);
  }
  // The requests that hold memory, as img_room.h sees them.
  std::vector<imgroom::Flight> flight_views(bool areas) const {
    std::vector<imgroom::Flight> v;
    const auto line = [&](uint64_t sid) { return std::find(slot_.begin(), slot_.end(), sid) != slot_.end(); };
    const auto lease = [&](const Request& rq) { return o_.leases && table_.has(conn_key(rq.conn), rq.h.req_id); };
    for (const Flight& f : rot_) v.push_back(imgroom::view(f.rq.h.session_id, f.parked, f.rq.wait.kind, true, line(f.rq.h.session_id), lease(f.rq)));
    for (const auto& q : pfq_)
      if (q->begun) v.push_back(imgroom::view(q->f.rq.h.session_id, q->f.parked, q->f.rq.wait.kind, true, false, lease(q->f.rq)));
    const bool any = std::any_of(v.begin(), v.end(), imgroom::moves);
    const auto queued = [&](const Request& rq, bool waits) { if (lease(rq)) v.push_back(imgroom::queued_view(rq.h.session_id, waits, any)); };
    for (size_t i = 0; i < pfq_.size(); ++i)
      if (!pfq_[i]->begun) queued(pfq_[i]->f.rq, i >= 8 || pfq_[i]->f.rq.wait.waits());
    for (const Request& rq : ready_) queued(rq, false);
    for (const Request& rq : wait_) queued(rq, rq.wait.waits());
    for (const Request& rq : held_) queued(rq, true);
    if (!areas)
      for (const Request& rq : lease_wait_)
        if (table_.peek(conn_key(rq.conn), rq.h.req_id, rq.pulling, pull::kWindowBytes, true) != lease::Admit::Wait) queued(rq, false);
    return v;
  }

  // The groups the tiers can still give: the Engram cache above its floor and the prefill's second set (none that is blocked by a failed ask).
  // each part: the Engram cache's groups above its floor, the prefill's second set (a blocked ask counts none)
  void tier_parts(int* engram, int* set) {
    const bool eg = m_.engram_lend_enabled() && o_.engram_min_mib >= 0;
    *engram = imgroom::tier_groups(eg ? (int)m_.engram_lend_info().groups : 0, eg ? m_.engram_groups_for_mib(o_.engram_min_mib) : 0,
                                   eg && imgroom::give_blocked(engram_goal_mib_, (int64_t)m_.engram_lend_info().mib,
                                                               engram_backoff_.blocked((uint64_t)engram_goal_mib_, now_s(), engram_gen_)),
                                   0, true);
    *set = imgroom::tier_groups(0, 0, true, loan_held() ? loan_groups_ : 0, loan_backoff_.blocked(0, now_s(), loan_gen_));
  }
  int tier_groups_now() {
    int e, s;
    tier_parts(&e, &s);
    return e + s;
  }
  // ... for a lent line short of room: the second set is no tier while a prompt is read on it (reclaim::lend_tier_groups)
  int lend_tier_groups_now() {
    int e, s;
    tier_parts(&e, &s);
    return reclaim::lend_tier_groups(e, s, loan_in_use());
  }
  // What img_room.h is told about an image take that is short of `lack`.
  imgroom::State short_state(imgroom::Take take, bool groups, int64_t lack, uint64_t sid) {
    imgroom::State st;
    st.take = take, st.groups = groups, st.lack = lack;
    st.reclaim_s = reclaim_since_ > 0 ? now_s() - reclaim_since_ : 0;
    const int tg = tier_groups_now();
    st.tiers = groups ? tg : (int64_t)tg * model::lend::kGroupNums;
    st.sum = take == imgroom::Take::Lease && !media_one_ && lease_next(1).held_bytes() < lease_next().held_bytes();
    st.change = m_.tenant_active(), st.owed = m_.window_owed(), st.imager = imager_work();
    st.running = imgroom::others_running(flight_views(take == imgroom::Take::Areas), sid, groups);
    st.unsubmitted = table_.granted_unsubmitted(now_s());
    return st;
  }
  // Lets the tiers give way for an image take; true when one began giving or the row set is held.
  bool image_tiers(const char* who) {
    return rowsloan::tiers_give(false, [] { return false; }, [&] { return engram_give_way(); }, [&] { return loan_give_way(now_s(), who); },
                                [] { return true; }) != 0 || (loan_held() && loan_in_use());
  }
  // A request's image rows: reclaim without tiers, then imgroom::short_step.
  imgroom::Act rows_short(int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, PromptRef pr) {
    return imgroom::short_step(
        [&] { return room_for(s, need, keep, sid, base, pr, false) || (close_unused_window() && room_for(s, need, keep, sid, base, pr, false)); },
        [&] { return short_state(imgroom::Take::Rows, false, room_lack(s, need, keep, sid, base, pr), sid); },
        [&] { return image_tiers("an image request's rows"); });
  }
  // A grow of image staging or the work areas short of numbers or group room: imgroom::short_step decides.
  void image_short(bool media, bool groups, double t) {
    const int id = media ? model::lend::kTenantMedia : model::lend::kTenantWork;
    double& next = media ? media_next_ : work_next_;
    double& reclaim = media ? media_reclaim_at_ : work_reclaim_at_;
    const char* who = media ? "an image request's lease" : "the image encoder's work areas";
    const int have = m_.tenant_group_count(id);
    const int grow = media ? model::lend::media_step_groups((uint64_t)media_goal_mib_ << 20, have, m_.group_bytes(), INT_MAX)
                           : m_.tenant_step_groups(id, work_goal_mib_);
    const int64_t n = (int64_t)grow * model::lend::kGroupNums;
    const imgroom::Act a = imgroom::short_step(
        [&] { return !groups && (give_back(n, {}, 0, 0, -1, 0, who, true, true, false) || close_unused_window()); },
        [&] { return short_state(media ? imgroom::Take::Lease : imgroom::Take::Areas, groups,
                                 groups ? have + grow - m_.tenant_last_room(id) : n - m_.slot_spare() - giveable({}, 0, 0, true), 0); },
        [&] { return image_tiers(who); });
    if (a == imgroom::Act::Go) room_at_[id & 15] = 0, reclaim = 0;
    else if (a == imgroom::Act::FirstAlone) media_one_ = true, next = 0, reclaim = 0;
    else if (a == imgroom::Act::Refuse) next = image_refusal(media) ? 0 : lendpace::room_retry_at(t, false), reclaim = 0;
    else (groups ? next : reclaim) = lendpace::image_retry_at(t, groups, a == imgroom::Act::Tiers);
  }
  // Keeps an image request from a line: reclaim, then short_step on the count's own lack.
  imgroom::Act count_short(int need, uint64_t sid, uint64_t base, PromptRef pr, int own) {
    int s = own >= 0 && fits(own, need) ? own : -1;
    for (int t = 0; s < 0 && t < (int)slot_.size(); ++t)
      if (fits(t, need)) s = t;
    if (s < 0) return imgroom::Act::Refuse;
    return imgroom::short_step(
        [&] { return close_unused_window(); },
        [&] {
          MemCache mc;
          int64_t have = 0, want = 0;
          mem_sums(s, need, {}, sid, base, &mc, &have, &want, pr);
          return short_state(imgroom::Take::Rows, false, want - have, sid);
        },
        [&] { return image_tiers("an image request's rows"); });
  }
  // An image request's room at its begin, line and rows in one count; false: *out is the begin's answer.
  bool rows_room(Flight& f, bool resume, const char* what, int s, int need, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base,
                 PromptRef pr, Begin* out) {
    const imgroom::Act a = rows_short(s, need, keep, sid, base, pr);
    if (a == imgroom::Act::Go) return true;
    if (a == imgroom::Act::Refuse && !resume) {
      f.err = "the store has no memory for this request's images now (every conversation it could free is freed, and nothing in flight will free more)";
      std::printf("serve: req %llu: %s; refused\n", (unsigned long long)f.rq.h.req_id, f.err.c_str());
      finish(f, fe::kUnavailable, false);  // refused before it ran: its conversation is as it was
      *out = Begin::Ended;
    } else {
      *out = begin_waits(f, what, s, need, keep, sid, base, pr);
    }
    return false;
  }
  // An image tenant's grow answered busy: its cut cannot be cleared now; the idle line it named lets go.
  void image_stuck(bool media) {
    double& next = media ? media_next_ : work_next_;
    imgroom::State st = short_state(media ? imgroom::Take::Lease : imgroom::Take::Areas, false, 1, 0);
    st.tiers = 0;
    const imgroom::Act a = imgroom::decide(st);
    if (a == imgroom::Act::FirstAlone) media_one_ = true, next = 0;
    else if (a == imgroom::Act::Refuse) next = detach_busy_line() || image_refusal(media) ? 0 : lendpace::room_retry_at(now_s(), false);
  }
  bool detach_busy_line() {
    std::vector<bool> idle(slot_.size());
    for (int t = 0; t < (int)slot_.size(); ++t) idle[(size_t)t] = slot_[t] && idle_slot(t, {}, 0, 0);
    bool any = false;
    for (const int t : imgroom::lines_to_detach(idle, m_.busy_line())) persist_slot(t, true), any = true;
    return any;
  }
  // A queued request that the count keeps from ever beginning is refused (DONE kUnavailable, 503).
  bool queued_short(Long& L) {
    Flight& f = L.f;
    const uint64_t sid = f.rq.h.session_id, base = bkf(f);
    const int need = need_long(L);
    const PromptRef pr = ask_of(f.rq);
    if (!imgroom::judge_queued(L.resume, img_extra(sid), pick_slot({}, need, sid, base, pr) >= 0)) return false;
    const Session* cs = find_at(sid, f.fac);
    if (count_short(need, sid, base, pr, cs ? cs->slot : -1) != imgroom::Act::Refuse) return false;
    f.err = "the store has no memory for this request's images now (every conversation it could free is freed, and nothing in flight will free more)";
    std::printf("serve: req %llu: %s; refused\n", (unsigned long long)f.rq.h.req_id, f.err.c_str());
    end_queued(L, fe::kUnavailable);
    drop_long(&L);
    return true;
  }
  // When the store cannot give image memory and nothing will, ends the waiting asks with 503; true if any.
  bool image_refusal(bool media) {
    std::printf("serve: the store has no memory for %s now: the usual reclaim gave what it had, no tier can cover the lack and nothing in "
                "flight will free it; refused (503)\n", media ? "an image request's lease" : "the image encoder's work areas");
    if (media) {
      const bool ended = table_.refuse_oldest();
      apply_lease_effects();
      return ended;
    }
    for (auto it = lease_wait_.begin(); it != lease_wait_.end(); ++it) {
      if (!it->needs_areas || table_.peek(conn_key(it->conn), it->h.req_id, it->pulling, pull::kWindowBytes, true) == lease::Admit::Wait) continue;
      Request rq = std::move(*it);
      lease_wait_.erase(it);
      const refusal::Why why = refusal::refused(fe::kUnavailable, "the store has no memory for the image encoder's work areas now");
      done(rq, why.reason, 0, 0, now_s(), 0, why.text);
      Io::forget(rq);
      return true;
    }
    // a request that waits at its begin for the areas (a read told it reaches no image that proved to reach one: pf_begin asks again) is refused the same way, as one
    // that waits for them in lease_wait_ is: what it waits for cannot come. Not a read resumed (its reply has begun), which the begin's count never refuses either.
    for (auto it = wait_.begin(); it != wait_.end(); ++it) {
      if (!o_.leases || !table_.wants_areas(conn_key(it->conn), it->h.req_id)) continue;
      Request rq = std::move(*it);
      wait_.erase(it);
      const refusal::Why why = refusal::refused(fe::kUnavailable, "the store has no memory for the image encoder's work areas now");
      done(rq, why.reason, 0, 0, now_s(), 0, why.text);
      Io::forget(rq);
      return true;
    }
    for (auto& L : pfq_) {
      if (L->begun || L->resume || !o_.leases || !table_.wants_areas(conn_key(L->f.rq.conn), L->f.rq.h.req_id)) continue;
      Long* x = L.get();
      x->f.err = "the store has no memory for the image encoder's work areas now";
      std::printf("serve: req %llu: %s; refused\n", (unsigned long long)x->f.rq.h.req_id, x->f.err.c_str());
      end_queued(*x, fe::kUnavailable);
      drop_long(x);
      return true;
    }
    return false;
  }
  // A change in the store's group room happened: image grows that wait for it are asked again now.
  void room_changed() {
    const double t = now_s();
    if (lendpace::room_waits(t, media_next_)) media_next_ = 0;
    if (lendpace::room_waits(t, work_next_)) work_next_ = 0;
  }
  // The numbers the conversations at rest (on no line) hold with no copy on the SSD yet: what a copy in this pause makes takeable
  int64_t uncopied(const std::set<uint64_t>& keep, uint64_t sid, uint64_t base) const {
    const std::vector<int> p = pins(sid, base, &keep, true);
    return (int64_t)m_.state_giveable_all_joint(p, {}) - (int64_t)m_.state_giveable(p);
  }
  // The copy for a consumer that is short (reclaim::copy_need, kStClean): every rank images the least recently used cache at rest until that
  // many numbers can be given back, and waits for its own image stream inside the command; the requests in flight are named, and so are the
  // consumer's own conversation and its fork base (reclaim::copy_pins: they are not counted in its lack, so a copy of them gives it nothing).
  // `waits`: the consumer would otherwise wait or fail; a bookmark's room (best effort) has a batch copied instead, so that its pause does not
  // come before every run (reclaim::copy_batch). True when anything was copied. Counted for STATS.
  uint64_t take_copies_ = 0, take_copy_units_ = 0, take_copy_ns_ = 0, take_copy_max_ns_ = 0;
  bool rest_cache_copy(int64_t want, const std::set<uint64_t>& keep, uint64_t sid, uint64_t base, const char* why, bool waits = true) {
    if (!o_.imager) return false;
    const int64_t unc = uncopied(keep, sid, base);
    const int64_t need = reclaim::copy_batch(reclaim::copy_need(want, m_.slot_spare(), giveable(keep, sid, base, true), unc), unc, waits);
    if (need <= 0) return false;
    const double t0 = now_s();
    const uint64_t before = m_.images_made();
    Cmd c{};
    c.op = kCmdState;
    for (const int h : reclaim::copy_pins(holds(sid, base))) c.ops[c.n_ops++] = {kStPin, h, 0, 0};
    c.ops[c.n_ops++] = {kStClean, 0, (int32_t)std::min<int64_t>(need, 1 << 20), 0};
    if (!issue(c, true)) return false;
    digest("take copy");
    const uint64_t units = m_.images_made() - before;
    if (!units) return false;
    const uint64_t ns = (uint64_t)((now_s() - t0) * 1e9);
    ++take_copies_, take_copy_units_ += units, take_copy_ns_ += ns, take_copy_max_ns_ = std::max(take_copy_max_ns_, ns);
    std::printf("serve: %s lacks %lld numbers and the cache at rest that could give them has no copy on the SSD yet: %llu units written in %.2f ms\n", why, (long long)need,
                (unsigned long long)units, ns / 1e6);
    return true;
  }
  // A slot for a session that holds none, among those that hold `need` positions: a free one; else the least recently used one whose session no request uses (its state goes
  // to the store); else, with time-slicing, the slot of the paused request whose turn comes last. Never the
  // slot of a session in `keep`. -1: none. (sid, base: the request's session and its base, whose stored state the
  // store keeps.)
  // Whether a line of `need` positions is there for a newcomer (pick_slot's lines, the memory not asked): one free, or one whose session
  // no request is in flight on. False: a request waits for a line, not for the pool's numbers (a wait note says which)
  bool line_free(int need, uint64_t sid, uint64_t base) const {
    for (int s = 0; s < (int)slot_.size(); ++s)
      if (fits(s, need) && (!slot_[s] || slot_[s] == sid || slot_[s] == base ||
                            splitpace::slot_free_for_arrival(flying_.count(slot_[s]) > 0, run_ended_.count(slot_[s]) > 0)))
        return true;
    return false;
  }
  int pick_slot(const std::set<uint64_t>& keep, int need = 0, uint64_t sid = 0, uint64_t base = 0,
                PromptRef pr = {}) const {
    const int ns = (int)slot_.size();
    MemCache mc;
    for (int s = 0; s < ns; ++s)
      if (!slot_[s] && fits(s, need) && mem_ok(s, need, keep, sid, base, &mc, pr)) return s;
    int best = -1;
    uint64_t used = UINT64_MAX;
    for (int s = 0; s < ns; ++s) {
      if (!fits(s, need) || !splitpace::slot_free_for_arrival(flying_.count(slot_[s]) > 0, run_ended_.count(slot_[s]) > 0) || keep.count(slot_[s]) || !mem_ok(s, need, keep, sid, base, &mc, pr)) continue;
      const auto it = sess_.find(slot_[s]);
      const uint64_t u = it == sess_.end() ? 0 : it->second.used;
      if (u < used) best = s, used = u;
    }
    if (best >= 0 || o_.slice <= 0) return best;
#ifndef PICO_OLD_RULES
    return best;  // a newcomer never takes the slot of a paused request (turn-slicing among requests in flight is theirs; the extra one waits for an end)
#endif
    for (auto it = rot_.rbegin(); it != rot_.rend(); ++it) {
      const auto x = sess_.find(it->rq.h.session_id);
      if (x != sess_.end() && x->second.slot >= 0 && !keep.count(x->first) && fits(x->second.slot, need) &&
          mem_ok(x->second.slot, need, keep, sid, base, &mc, pr))
        return x->second.slot;
    }
    return -1;
  }
  // whether a submit that waits may pause the requests decoding: it can have a slot
#ifdef PICO_OLD_RULES
  bool admissible() const { return o_.slice > 0 || pick_slot({}) >= 0; }
#else
  bool admissible() const { return pick_slot({}) >= 0; }  // with no slot to be had a waiter takes nothing, so its arrival ends no run
#endif

  static constexpr uint32_t kPaused = ~0u, kTurn = ~0u - 1;  // a run's ends that are not the request's

  // The turn rule (turns.h; --slice N keeps the older rule). A request's place in the line is the time of its last token, then its id.
  static turns::GapKey gap_key(const Flight& f) { return turns::GapKey{f.t_tok, -f.wt.t_wait, f.rq.h.req_id}; }
  // A request enters the turns with its first token: behind
  // those longer without a token; without the turn rule at
  // the front.
  void enter_rot(Flight&& f) {
    if (o_.turn_rule) turns::insert_by_gap(rot_, std::move(f), gap_key);
    else rot_.push_front(std::move(f));
  }
  // The clock rule's margin (turns::Margin) and the turn it is waiting to measure: when the rule paused a run it kept the gap it forecast for the
  // request longest without a token (fc_ms_) and that request (fc_req_); that request's first token of the next run gives the gap that happened.
  turns::Margin margin_;
  double fc_ms_ = 0;
  uint64_t fc_req_ = 0;
  // The request in the turns longest without a token (0: none) and its wait, ms
  uint64_t oldest_req(double now, double* wait_ms) const {
    const turns::Oldest o = turns::oldest(rot_, now, [](const Flight& f) { return turns::Seat{f.t_tok, il::decodes(f.parked, f.rq.wait.waits()), f.rq.h.req_id}; });
    *wait_ms = o.ms;
    return o.id;
  }
  // One that waits for memory or a line and can have it now, by
  // run()'s questions; 0: none
  uint64_t waiter_ready() {
    const Flight* const w = reclaim::goes_on(
        rot_, ext_last_, pf_room_waits(),
        [&](const Flight& f) {
          const Session* const it = find_at(f.rq.h.session_id, f.fac);
          return reclaim::Waiter{!il::decodes(f.parked, f.rq.wait.waits()) && f.rq.wait.kind != fe::kWaitWindow, f.parked, it && it->slot >= 0 && fits(it->slot, need_now(f)), f.t_parked};
        },
        [&](const Flight& f, bool live) {
          const uint64_t sid = f.rq.h.session_id;
          const int need = need_now(f);
          return live ? mem_ok(find_at(sid, f.fac)->slot, need, {}, sid, bkf(f), nullptr, ask_of(f.rq)) : pick_slot({}, need, sid, bkf(f), ask_of(f.rq)) >= 0;
        });
    return w ? w->rq.h.req_id : 0;
  }
  // Whether one in the turns waits for memory or a line
  bool waits_beside() const {
    return std::any_of(rot_.begin(), rot_.end(), [](const Flight& f) { return !il::decodes(f.parked, f.rq.wait.waits()); });
  }
  // What a silence has beyond its reads and the first step
  std::string taught() const {
    char b[120];
    std::snprintf(b, sizeof b, "; first step planned as %.1f ms; learned beyond it %.1f + %.1f ms (%d times)", start_ms_, edge_.ms, edge_.margin(), edge_.taught);
    return b;
  }
  // The run's draft pass; its first step with it; what that has
  // beyond a row for each of n replies: ms
  double drafts_ms_ = 0, start_ms_ = 0, start_more_ = 0;
  void starts(int n, const runstart::First& s) { start_ms_ = drafts_ms_ + s.ms, start_more_ = start_ms_ - first_ms(n); }
  uint64_t kept_starts_ = 0;  // runs so far that started from kept rows
  // runstart::first_step of n replies
  template <class FlightAt, class End>
  runstart::First first_step(int n, FlightAt flight, End end, double silent = -1, int* each = nullptr) const {  // silent: first_drafts' figure; -1: measured here
    return runstart::first_step(
        n, step_most(n), [&](int k) { return kept_rows(flight(k), end(k), n); }, step_price(n), silent < 0 ? silent_ms(n, flight) : silent, il_.gap_ms, each);
  }
  int step_most(int n) const { return n > 1 ? std::min(m_.spec_batch_rows(), dspark::Draft::accept_room(n)) : m_.record_forms() ? runstart::kMost : runstart::kAlone; }
  // A step of n replies: ms by its rows
  auto step_price(int n) const {
    std::array<float, model::ops::kPriceBodies> p;
    if (n < 2 || !prices_.fill(n, p.data())) p.fill(0.f);
    for (size_t b = 0; b < p.size(); ++b) p[b] = (float)runstart::plan_price(p[b], prices_.set[b]);
    return [p, n, this](int r) -> double { return n > 1 ? p[model::ops::spec_body(r)] : runstart::alone_ms(o_.spec_row_ms, r); };
  }
  // A run's first step, a row for each of n replies: ms
  double first_ms(size_t n) const {
    const int k = (int)std::clamp<size_t>(n, 1, model::ops::kMaxSess);
    return runstart::first_ms(k, k, step_price(k));
  }
  // ms since the oldest last token of n replies
  template <class FlightAt>
  double silent_ms(int n, FlightAt flight) const {
    double oldest = 0;
    for (int k = 0; k < n; ++k)
      if (const double t = flight(k).t_tok; t > 0) oldest = oldest > 0 ? std::min(oldest, t) : t;
    return oldest > 0 ? 1e3 * (now_s() - oldest) : 0.0;
  }
  int kept_rows(const Flight& f, int end, int n) const {
    return runstart::rows_of(f.kept, (int)(f.rq.prompt.size() + f.out.size()) - 1, f.out.back(), end, n > 1 ? runstart::kMost : step_most(1), n == 1);
  }
  // The replies of a run without rows
  struct Fresh {
    std::vector<int> who;
    int others = 0;  // the others' rows
    double tok = 0;
  };
  // None when another reply has no usable rows
  template <class FlightAt, class End>
  Fresh fresh_of(int n, FlightAt flight, End end) const {
    Fresh x;
    for (int k = 0; k < n; ++k) {
      const Flight& f = flight(k);
      if (runstart::fresh(f.kept, (int)(f.rq.prompt.size() + f.out.size()) - 1, end(k))) {
        x.who.push_back(k);
        continue;
      }
      const int r = kept_rows(f, end(k), n);
      if (!r) return {};
      x.others += r, x.tok += f.spec_tok;
    }
    return x;
  }
  // The next run's first step.
  runstart::First next_first() const {
    std::vector<const Flight*> v;
    for (const Flight& f : rot_)
      if (il::decodes(f.parked, f.rq.wait.waits())) v.push_back(&f);
    const int n = (int)v.size();
    if (!runstart::may_start(0, true) || !o_.spec || !m_.spec() || n < 1 || n > model::ops::kMaxSess || turns::step_groups(n, m_.spec_batch_rows()) > 1) return {0, first_ms(n)};
    const auto at = [&](int k) -> const Flight& { return *v[(size_t)k]; };
    const auto end = [&](int k) {
      const Flight& f = at(k);
      const int64_t pos = (int64_t)(f.rq.prompt.size() + f.out.size()) - 1;
      return (int)std::min<int64_t>(cap_of(f.fac), pos + (n == 1) + std::min((int)f.rq.h.max_new_tokens - (int)f.out.size(), std::max(1, f.upto - (int)pos)));
    };
    const int m = m_.spec_batch_entries() > 1 ? (int)fresh_of(n, at, end).who.size() : 0;
    return runstart::planned(n, m, step_most(n), [&](int k) { return kept_rows(at(k), end(k), n); }, step_price(n), silent_ms(n, at), il_.gap_ms);
  }
  // A run of one as an entry
  static BatchEntry entry_of(const Cmd& c) {
    BatchEntry x;
    x.slot = c.slot, x.pos0 = c.pos0, x.token = c.tokens[0], x.max_new = c.max_new, x.limit = c.limit, x.sp = c.sp;
    x.spec_tok = c.spec_tok, x.spec_ms = c.spec_ms;
    return x;
  }
  // One draft pass for the replies of `run` without rows: the
  // silence it was made for, ms; -1: none
  double first_drafts(Flight* fl, const std::vector<BatchEntry>& e, const Cmd& run) {
    if (!runstart::may_start(0, burst_ms_ > 0)) return -1;
    const int n = (int)e.size();
    const auto at = [&](int k) -> const Flight& { return fl[k]; };
    const auto [who, others, tok] = fresh_of(n, at, [&](int k) { return n > 1 ? (int)std::min<int64_t>(e[k].limit, (int64_t)e[k].pos0 + e[k].max_new) : runstart::rows_end(e[k].limit, e[k].pos0, e[k].max_new); });
    const int m = (int)who.size();
    if (m < 1 || m_.spec_batch_entries() < 2) return -1;
    const double pass = runstart::pass_ms(m), silent = silent_ms(n, at) + pass;
    const double wait = oldest_wait_ms(now_s()) + pass, bound = rot_.empty() ? 0.0 : (double)o_.wait_bound_ms;  // those that wait for a turn
    const auto price = step_price(n);
    const int most = runstart::grown(others + m, n > 1 ? step_most(n) : runstart::kAlone, [&](int r) {
      return runstart::fits(n, r, price, silent, il_.gap_ms) && runstart::fits(n, r, price, wait, bound);
    });
    if (most <= others + m) return -1;
    Cmd c = run;
    c.op = kCmdDrafts, c.n = m, c.rows = most - others, c.pos0 = others, c.spec_tok = tok, c.flags = 0;
    std::vector<BatchEntry> x;
    for (const int k : who) x.push_back(e[k]), x.back().limit = std::min(e[k].limit, e[k].pos0 + (n > 1 ? runstart::kMost : runstart::kAlone)), x.back().max_new += n == 1;
    const double t0 = now_s();
    issue(c);
    bcast_payload(ring_, x.data(), x.size() * sizeof(BatchEntry), 0);
    mirror_note(pm_, x);
    const std::vector<runstart::Kept> got = run_drafts(m_, c, x, wd_);
    const double took = now_s() - t0;
    drafts_ms_ = 1e3 * took;
    int rows = 0;
    for (int j = 0; j < m; ++j) fl[who[j]].kept = got[j], rows += got[j].rows;
    for (int k = 0; k < n; ++k) fl[k].dec_s += took;
    if (g_log_detail) std::printf("serve: first drafts for %d of %d replies: %d rows in %.1f ms\n", m, n, rows, 1e3 * took);
    return silent;
  }
  // The run starts from kept rows, every request's or none
  runstart::First start_from_kept(std::vector<Flight>& fl, std::vector<BatchEntry>& e, Cmd& c) {
    const double silent = first_drafts(fl.data(), e, c);
    const auto end = [&](int k) { return (int)std::min<int64_t>(e[k].limit, (int64_t)e[k].pos0 + e[k].max_new); };
    const int n = (int)fl.size();
    std::vector<int> each((size_t)n);
    const runstart::First s = first_step(n, [&](int k) -> const Flight& { return fl[(size_t)k]; }, end, silent, each.data());
    for (int k = 0; k < n && s.rows; ++k) {
      e[k].rows = each[(size_t)k];
      std::copy(fl[k].kept.tok + 1, fl[k].kept.tok + e[k].rows, e[k].drafts);
      fl[k].kept_runs += e[k].rows > 1;
    }
    if (s.rows) c.flags |= kBatchKept, ++kept_starts_;
    return s;
  }
  // The window's steps; 0: no count
  int window_count(const runstart::First& s) const {
    return window_steps_ >= 0 ? window_steps_ : il::window_steps(burst_ms_, s.ms, weave_step_ms_, s.rows > 0);
  }
  // The time between the last two steps of the run that just ended (ms): the plan's step time (0: none yet)
  turns::StepLog<model::kMaxRows> step_log_;
  double last_step_ms_ = 0;
  StepPrices prices_;  // what a shared step costs by its size, from the steps themselves (step_prices.h)
  size_t last_step_n_ = 0;  // sessions in it
  double plan_step_ms(size_t n) const { return turns::decoders_step_ms(std::min<size_t>(std::max<size_t>(n, 1), model::ops::kMaxSess), last_step_ms_, last_step_n_); }
  // A step's prior, ms, with n sessions (turns.h)
  double step_model_ms(size_t n) const { return turns::step_prior_ms(std::min<size_t>(std::max<size_t>(n, 1), model::ops::kMaxSess)); }
  // DSGB10_SESS_MAX (test only, the comparison arm): at most this many entries in a run, as the engine ran with 16. Unset or 0: every line served.
  static int sess_max_control() {
    static const int v = [] {
      const char* e = getenv("DSGB10_SESS_MAX");
      return e ? atoi(e) : 0;
    }();
    return v;
  }
  // DSGB10_STEP_GROUPS (test only, a control): 1 or 2 forces the groups a run of more than 16 entries steps in; unset or 0: the cost table decides.
  static int step_groups_control() {
    static const int v = [] {
      const char* e = getenv("DSGB10_STEP_GROUPS");
      return e ? atoi(e) : 0;
    }();
    return v;
  }
  // The waiters that can sit in a run whose first request has factor fac: any factor (turns::yarn_mix), else the same one; a line
  // of their own, not waiting for the pool, not parked
  size_t can_sit(int fac) {
    size_t n = 0;
    for (const Flight& f : rot_) {
      if (!turns::same_run(fac, f.fac, turns::yarn_mix()) || f.parked || (f.rq.wait.waits() && f.rq.wait.kind == fe::kWaitPool)) continue;
      const Session* S = find_at(f.rq.h.session_id, f.fac);
      if (S && S->slot >= 0) ++n;
    }
    return n;
  }
  // A token of f went out at t: its longest gap and the time of its last
  void note_token(Flight& f, double t) {
    if (!beside_.v.empty()) beside_.token(f.t_tok, t);
    if (f.t_tok > 0) f.gap_max = std::max(f.gap_max, 1e3 * (t - f.t_tok));
    f.t_tok = t;
  }
  // The longest waiter's wait, ms
  double oldest_wait_ms(double now) const {
    double ms = 0;
    oldest_req(now, &ms);
    return ms;
  }
  // The steps of the turn of a run of n sessions, with the requests now in rot_ waiting: 0 when none waits (no turn)
  int turn_steps_now(size_t n, size_t cap, double now) const {
    const int groups = turns::waiting_groups(
        rot_, cap, [](const Flight& f) { return f.fac; }, turns::yarn_mix(), [](const Flight& f) { return il::decodes(f.parked, f.rq.wait.waits()); });
    return turns::turn_steps(turns::turn_ms((double)o_.wait_bound_ms, groups, first_ms(n), oldest_wait_ms(now)), plan_step_ms(n));
  }
  // Before the next arrival's prompt is processed: whether the request longest without a token would pass the bound waiting for it
  // (the last prompt's time and a run's start: turns::step_before_prompt). Its one step is one decode step for every decoder (a run's start has a row each)
  bool burst_step_due() {
    if (!o_.turn_rule || o_.wait_bound_ms <= 0 || rot_.empty() || !io_.submit_waiting()) return false;
    const double t = now_s();
    return t >= burst_blocked_ && burst_.due(oldest_wait_ms(t), prompt_ms_, first_ms(decoders_now()), (double)o_.wait_bound_ms);
  }
  turns::BurstStep burst_;       // one forced step an arrival: asked again after it, the rule would starve the arrival (turns.h)
  int force_steps_ = 0;          // a burst's decode step: the next run is one step (loop)
  double prompt_ms_ = 100.0;     // the time of the last prompt processed whole, ms
  double burst_blocked_ = 0;     // no forced step before this time (a forced run that decoded nothing)

  // A run: the requests at the front of the turns, as many as there are slots (at most a batch step's entries,
  // model::ops::kMaxSess, 32: every line served decodes in the run, no request waits a turn; with more slots the rest take turns, --slice), each with its session live
  // in its slot (one that lost its slot resumes first, in a slot taken from a request further back), decode
  // together (batch_loop, a row of each per step) or one alone (the speculative loop, with drafts). Each runs
  // to its end, or until a new request that can have a slot pauses them all (prefill first), or, while
  // requests wait for a slot, for a turn of o_.slice tokens. Then they wait again: the paused ones first, in
  // their order, those whose turn is over last. The turn rule (o_.turn_rule) takes the request longest without
  // a token first, ends a turn after the steps turns::turn_steps gives, and puts every request back in that order.
  void run() {
    copies_.this_gap = false;
    const int forced_steps = force_steps_;  // a burst's decode step (loop): asked for this run only
    force_steps_ = 0;
    pass_queued_ = false;  // set by this pass's enqueue of a resume in pieces; read by this run's pause_wanted only
    std::vector<Flight> fl;
    std::set<uint64_t> keep;
    std::deque<Flight> later;  // flights this run cannot take: they wait for the next one
    // a run holds what one batch step takes (kMaxSess entries) and what the slots hold, whichever is less; the others
    // wait in rot_ and, with time-slicing, take their turn when this run's turns end (each turn goes to the back)
    const size_t cap = turns::run_cap(slot_.size(), model::ops::kMaxSess, sess_max_control());
    FacBusy busy_facs(fac_busy_);  // the factors of the flights taken out of the turns: their windows stay while this run builds
    int ext_waits = 0;             // flights of this pass that wait for the pool to extend their reservation
    int holders = 0;               // flights of this pass with a live line (the standstill's test)
    std::set<uint64_t> ext_ids;    // the requests put back for an extension (the one with the longest response is the one ended)
    bool start_waits = false;      // a flight of this pass waits at its start for the pool
    int pool_waits = 0;            // flights this pass put back because memory could not be had (the imager's reason, as a request in wait_ is)
    if (o_.turn_rule) turns::order_by_gap(rot_, gap_key);  // the requests longest without a token first (ties: waited more recently, then id)
    const bool mix = turns::yarn_mix();  // a run of any factors (a step rotates each row by its own); 0: the factors take turns
    if (!mix) turns::lead_other_factor(rot_, last_fac_, [](const Flight& f) { return f.fac; });
    double park_oldest = 0;  // the parked flight that comes back first (the one parked longest ago)
    for (const Flight& x : rot_)
      if (x.parked && (park_oldest == 0 || x.t_parked < park_oldest)) park_oldest = x.t_parked;
    int members_held = 0;
    const bool burst_now = burst_held_;
    while (fl.size() < cap && !rot_.empty()) {
      Flight f = std::move(rot_.front());
      rot_.pop_front();
      if (f.burst_member) {
        if (!burst_now) f.burst_member = false;
        else if (!il::decode_now(il_.burst_gap, true, true, 1e3 * (now_s() - f.t_tok), (double)o_.wait_bound_ms)) {
          ++members_held;
          later.push_back(std::move(f));
          continue;
        }
      }
      busy_facs.add(f.fac);
      // without mix the run takes the flights of the first one's factor; the others wait in line for the next run (turns,
      // --slice, lead_other_factor make them alternate)
      if (!fl.empty() && !turns::same_run(fl[0].fac, f.fac, mix)) {
        later.push_back(std::move(f));
        continue;
      }
      if (f.fac > kBaseFactor) {  // a response that crossed: the window of its new factor first
        const Session* old = find(f.rq.h.session_id);
        const int w = ensure_window(f.fac, old ? std::vector<int>{old->h} : std::vector<int>{}, keep, f.rq.h.req_id);
        if (w == kWinWait) {
          ++pool_waits;
          wait_say(f.rq, fe::kWaitWindow, win_why_);
          later.push_back(std::move(f));
          std::this_thread::sleep_for(std::chrono::milliseconds(20));  // the others may be waiting for the same memory
          continue;
        }
        if (w == kWinRefuse || w == kWinNoRoom) {
          ended(f, fe::kContext);  // the response ends at its window, as without Extend context
          continue;
        }
      }
      const Session* it = find_at(f.rq.h.session_id, f.fac);  // its session at its factor (none after a crossing)
      const PromptRef f_pref = ask_of(f.rq);
      const int need = need_now(f);
      const bool live = it && it->slot >= 0 && fits(it->slot, need);
      if (live) ++holders;
      if (f.parked && !live) {  // parked on the SSD: back oldest first, when no holder waits to grow and the pool holds its whole need
        const bool holds = pick_slot(keep, need, f.rq.h.session_id, bkf(f), f_pref) >= 0;
        if (f.t_parked != park_oldest || !reclaim::park_may_resume(ext_last_, holds, pf_room_waits())) {
          ++pool_waits;
          wait_say(f.rq, fe::kWaitParked, "parked on the SSD so that others can finish");
          later.push_back(std::move(f));
          continue;
        }
        const double parked_s = now_s() - f.t_parked;
        std::printf("serve: req %llu goes on from the SSD at %zu tokens, %zu of them its reply (parked %.1f s)\n",
                    (unsigned long long)f.rq.h.req_id, f.rq.prompt.size() + f.out.size(), f.out.size(), parked_s);
        f.parked = false;
        ++park_return_total_;
        wait_end(f.rq, "it goes on from the SSD");
      }
      if (!live && pick_slot(keep, need, f.rq.h.session_id, bkf(f), f_pref) < 0) {
        ++pool_waits;
        wait_say(f.rq, fe::kWaitSlot, "no line can be had for it to go on");
        later.push_back(std::move(f));
        continue;
      }
      // a response within a quarter of --grow-ahead of the end of its reservation, in its own slot: the reservation goes a
      // horizon further when the pool can hold it; else it waits like a paused one (its slot's memory counts as idle
      // for the others: idle_id)
      if (live && f.upto < need && f.upto - (int)(f.rq.prompt.size() + f.out.size()) < o_.grow_ahead / 4) {
        const int s = it->slot;
        // the pool must hold it: first by the count (mem_ok), then in fact (the lines that count was based on let their
        // conversations go); a flight that waits is paused for the next pass, and an extender after it may detach its line
        bool room = mem_ok(s, need, keep, f.rq.h.session_id, bkf(f), nullptr, f_pref) && room_for(s, need, keep, f.rq.h.session_id, bkf(f), f_pref);
        const int left = f.upto - (int)(f.rq.prompt.size() + f.out.size());
        ImgLend lend;  // a read that waits for pixels lends what this growth needs (to this request alone, in this pass)
        if (!room && reclaim::ext_blocks(left)) room = img_lend_open(lend, f, s, need, keep, f_pref, fl, later);
        if (!room && reclaim::ext_blocks(left)) {  // (b): only when its reservation is used up; else it runs on with what it holds
          ++ext_waits, ++pool_waits;
          ext_ids.insert(f.rq.h.req_id);
          wait_say(f.rq, fe::kWaitPool, "its reservation cannot grow: the pool has no room for the next " + std::to_string(o_.grow_ahead) + " positions");
          later.push_back(std::move(f));
          continue;
        }
        if (room) {
          state({{kStReserve, 0, s, need}});
          std::printf("serve: req %llu grows: its reservation reaches %d positions (was %d)\n", (unsigned long long)f.rq.h.req_id,
                      need, f.upto);
          f.upto = need;
          if (lend.L) img_lend_settle(lend, f);
        }
      }
      if (!live && vit_gated(f.rq)) {  // a pixel request is not resumed while another's image is between its blocks: paused for this pass
        later.push_back(std::move(f));
        continue;
      }
      f.paused_s += now_s() - f.t_paused;
      // a resume with more rows to read than a prompt read whole: read in pieces like a long prompt, between windows.
      // Not `live` only after a crossing or a park: a paused flight keeps its line
      // (served rules; PICO_OLD_RULES lets pick_slot and give_back take it)
      JoinAsk ja;
      pass_taken_ = (int)fl.size();  // the decoders this pass already holds count beside the resume (its join and its read)
      const int rows = !live && il_.on ? rows_to_compute(f, true, &ja) : !live && f.rq.pulling ? rows_to_compute(f, true) : 0;
      const bool resume_whole = !live && (!il_.on || (!ja.deferred && whole_now(f, rows, true)));
      // a pulling request's read again wanted whole whose images are not here: encoded ahead, then whole
      const pull::Read how = live ? pull::Read::kWhole : read_of(f, rows, resume_whole, true);
      const size_t beside = decoders_now();
      pass_taken_ = 0;
      if (how != pull::Read::kWhole) {
        std::printf("serve: req %llu resumes %s: %d rows to read again, judged beside %zu decoders (%zu of them taken this pass)\n",
                    (unsigned long long)f.rq.h.req_id, how == pull::Read::kAhead ? "whole once its images are encoded ahead" : "in pieces", rows,
                    beside, fl.size());
        auto L = std::make_unique<Long>();
        L->brief = il::brief_reader(il_, rows, image_read(f, rows, true), m_.vision_beside_sms() > 0);
        L->ahead = L->r.ahead = how == pull::Read::kAhead;
        L->f = std::move(f);
        L->resume = true;
        L->rows = rows;
        L->ja = ja;
        L->joining = ja.deferred;
        note_read_allowance(*L);
        cb_grant_.moved(L->f.rq.h.req_id);
        enqueue_long(std::move(L));
        pass_queued_ = true;  // this run, if it has no window, ends after its first step for it (splitpace::PauseIn::queued_here)
        continue;
      }
      if (!live) {
        const Begin b = go(f, true, keep);
        if (b == Begin::Waits) {  // paused for the next pass, as a flight that waits for a slot
          f.t_paused = now_s();
          wait_say(f.rq, fe::kWaitPool, "its start needs numbers the pool cannot give yet");
          later.push_back(std::move(f));
          start_waits = true, ++pool_waits;
          continue;
        }
        if (b == Begin::Ended) continue;
        if (b == Begin::Began) turns::reader_token(f.t_tok, f.gap_max, true, f.t_first, now_s());  // the token go() sent, as the pieces path
      }
      keep.insert(f.rq.h.session_id);
      wait_end(f.rq, "it goes on");
      cb_grant_.moved(f.rq.h.req_id);
      fl.push_back(std::move(f));
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) rot_.push_front(std::move(*it));
    if (fl.empty() && members_held > 0) owed_ms_ = 0;
    ext_last_ = ext_waits;     // a parked flight comes back only after a pass in which no holder waited to grow
    pool_waits_ = pool_waits;  // read by the idle imager, its age and the rides (splitpace::rot_stalled, pool_waiter)
    stalled_ = splitpace::rot_stalled((int)fl.size(), pool_waits, pf_computing());
    // every flight of two passes in a row waited for an extension: nothing can end, pause or free what they wait for
    // (--slice 0, whose flights are never paused, cannot break it; the served setting can)
#ifdef PICO_OLD_RULES
    if (fl.empty() && ext_waits > 0 && (size_t)ext_waits == rot_.size() && ++ext_stall_ == 2)
      std::printf("serve: every flight waits for an extension (%d flights)\n", ext_waits);
    if (!fl.empty() || ext_waits == 0) ext_stall_ = 0;
    if (fl.empty() && start_waits && pfq_.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(20));  // nothing else flies: the pool is asked again shortly
#else
    (void)start_waits;
    {  // the standstill is a fact of the pass, not a count of passes; the line is the truth after 2 s; the loop rests whenever a pool wait took the whole pass
      const bool standstill = reclaim::ext_standstill((int)fl.size(), holders, ext_waits, imager_work(), join_active(), pf_computing());
      const double tn = now_s();
      if (!standstill) ext_since_ = 0, ext_noted_ = false;
      else {
        if (ext_since_ == 0) ext_since_ = tn;
        if (!ext_noted_ && tn - ext_since_ >= 2.0) {
          ext_noted_ = true;
          std::printf("serve: every flight waits for an extension (%d flights)\n", ext_waits);
        }
        if (reclaim::ext_end_due(tn - ext_since_, tn - ext_end_last_)) {  // one waiter is parked on the SSD: its conversation leaves the pool, nothing is ended
          std::vector<int> held;
          std::vector<size_t> at;
          std::vector<size_t> numbers;
          const size_t nb = std::max<size_t>(1, m_.pool_stats().number_bytes);
          for (size_t i = 0; i < rot_.size(); ++i) {
            if (!ext_ids.count(rot_[i].rq.h.req_id)) continue;
            const Session* S = find_at(rot_[i].rq.h.session_id, rot_[i].fac);
            const size_t bytes = S ? m_.state_info(S->h).bytes : 0;
            held.push_back((int)std::min<size_t>(bytes / nb, INT32_MAX)), numbers.push_back(bytes / nb), at.push_back(i);
          }
          for (;;) {
            const int pick = reclaim::park_pick(held, m_.tier_stats().disk_cap > 0, pf_room_waits());
            if (pick < 0) break;
            ext_end_last_ = tn;
            if (park_flight(rot_[at[(size_t)pick]], numbers[(size_t)pick])) {
              for (auto& L : pfq_)
                if (L->begun && L->r.room) L->r.room_retry = 0;  // a reader that waits for room asks again in the next pass, before the parked flight's numbers go elsewhere
              break;
            }
            held.erase(held.begin() + pick), numbers.erase(numbers.begin() + pick), at.erase(at.begin() + pick);  // not parked: the next pick
          }
        }
      }
      // nothing else flies: the pool is asked again shortly. A reader that waits for room computes nothing either (else the loop
      // would go from its Piece to this pass and back without a pause)
      if (fl.empty() && pool_waits > 0 && (pfq_.empty() || (pf_room_waits() && !pf_computing()))) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
#endif
    if (fl.empty()) {
      budget_ran_ = false;  // no session can run
      return;
    }
    last_fac_ = fl[0].fac;
    // requests wait for a slot: a turn each. The older rule: o_.slice tokens. The turn rule: a number of steps from the bound (a burst's
    // forced step: one), the same for every entry; none when nobody waits
    int tsteps = 0;
    if (o_.turn_rule) {
      const double tn = now_s();
      for (Flight& f : fl) turns::formed(f.wt, tn);  // the run's requests: a wait that ends now, unless the run before took them
      for (Flight& f : rot_) turns::left_out(f.wt);
      if (forced_steps > 0) tsteps = forced_steps;
      else if (o_.slice > 0 && !rot_.empty()) tsteps = turn_steps_now(fl.size(), cap, now_s());
    }
    const bool turns = o_.turn_rule ? tsteps > 0 : o_.slice > 0 && !rot_.empty();
    std::vector<uint32_t> why(fl.size());
    if (fl.size() == 1) why[0] = decode_one(fl[0], turns, tsteps);
    else decode_batch(fl, turns, tsteps, why);
    ride_over();
    pass_queued_ = false;
    std::vector<Flight> paused;
    for (size_t k = 0; k < fl.size(); ++k) {
      fl[k].t_paused = now_s();
      if (fl[k].cross) cross(fl[k]);
      if (o_.turn_rule && (why[k] == kPaused || why[k] == kTurn)) enter_rot(std::move(fl[k]));  // in order of the last token, whatever ended the run
      else if (why[k] == kPaused) paused.push_back(std::move(fl[k]));
      else if (why[k] == kTurn) rot_.push_back(std::move(fl[k]));
      else finish(fl[k], why[k]);
    }
    run_ended_.clear();  // every flight of the run is finished or back in rot_: the freed slots are assigned from here by the real passes
    for (auto it = paused.rbegin(); it != paused.rend(); ++it) rot_.push_front(std::move(*it));
    dec_end_ = now_s();
    budget_ran_ = false;  // the decoders ran
  }

  // A standstill parks flight f (in rot_, off its pass): its turn saved, then one command on every rank that images what has no image,
  // takes the end bookmark at the history's end, lets the line go and puts the conversation on the SSD (StoreCore::park). False: the
  // end bookmark could not be taken and nothing changed; the caller tries the next pick. The flight stays in the turns with `parked` set.
  bool park_flight(Flight& f, size_t numbers, const char* why = nullptr) {
    Session* S = find_at(f.rq.h.session_id, f.fac);
    if (!S || S->slot < 0 || slot_[S->slot] != f.rq.h.session_id) return false;
    const int s = S->slot, E = (int)S->hist.size();
    const model::Model::StateInfo info = m_.state_info(S->h);
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    if (info.saved < E) c.ops[c.n_ops++] = {kStSave, S->h, info.saved, E};
    c.ops[c.n_ops++] = {kStPark, S->h, s, E};
    const double t_park = now_s();
    issue(c);
    digest("park");
    const model::Model::StateInfo now = m_.state_info(S->h);
    if (!(now.on_disk && now.bytes == 0)) return false;  // the line is as it was
    last_park_s_ = now_s() - t_park;  // what a lend's park is judged by (reclaim::park_cost_s)
    // what the parked conversation's own images grew by
    const size_t written = now.disk_bytes > info.disk_bytes ? now.disk_bytes - info.disk_bytes : 0;
    if (const double rate = reclaim::park_rate_sample((double)written, last_park_s_); rate > 0) park_rate_ = park_rate_ > 0 ? 0.5 * (park_rate_ + rate) : rate;
    last_park_bytes_ = written;
    if (now.end_pos == E && info.end_pos != E) S->end_lo = S->lo, S->end_clo = S->clo, S->end_w = S->w, S->end_dec_lo = S->dec_lo;
    S->slot = -1;
    slot_[s] = 0;
    f.parked = true, f.t_parked = now_s();
    ++park_total_;
    wait_say(f.rq, fe::kWaitParked, "parked on the SSD so that others can finish");  // its row says it waits, parked; nothing ends it
    const char* cut = now.end_pos == E ? "" : " (its end bookmark did not fit: it goes on from an earlier restart point)";
    if (!why)
      std::printf("serve: req %llu parked at %zu tokens, %zu of them its reply: every request that holds memory waits to grow; its conversation (%zu numbers) is on the SSD%s\n",
                  (unsigned long long)f.rq.h.req_id, f.rq.prompt.size() + f.out.size(), f.out.size(), numbers, cut);
    else
      std::printf("serve: req %llu parked at %zu tokens, %zu of them its reply: %s; its conversation (%zu numbers) is on the SSD%s (the park took %.2f s and wrote %zu bytes)\n",
                  (unsigned long long)f.rq.h.req_id, f.rq.prompt.size() + f.out.size(), f.out.size(), why, numbers, cut, last_park_s_, last_park_bytes_);
    return true;
  }

  // Session S's history for a run that feeds the flight's next token at pos: the positions before it (one
  // more, the token's own, when a run before fed it: it goes in again, with the same KV).
  void rejoin(Session& S, int pos, uint64_t req) {
    if ((int)S.hist.size() < pos)
      die("serve: req %llu: its session holds %zu positions, its next token goes at %d", (unsigned long long)req,
          S.hist.size(), pos);
    prefix::lose_below(&S.ep, (uint64_t)pos, [&] { return new_epoch(); });  // the epoch's second site
    S.hist.resize(pos);
  }

  // DSGB10_STOP_GATE=0: the step queued behind a reply's stop token runs (a test control)
  static bool stop_gate() {
    static const bool on = [] {
      const char* e = std::getenv("DSGB10_STOP_GATE");
      return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
  }
  // Flight f's run alone, in its slot: the decode loop (speculative with drafts, unless --no-spec) from its
  // next token on. Its end (fe::k*), or kPaused / kTurn.
  uint32_t decode_one(Flight& f, bool turns, int tsteps) {
    const fe::SubmitHeader& h = f.rq.h;
    Session* S = find_at(h.session_id, f.fac);
    const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1, max_new = (int)h.max_new_tokens;
    const int left = max_new - (int)f.out.size();
    rejoin(*S, pos, h.req_id);
    Cmd c{};
    c.op = kCmdDecode;
    c.flags = (m_.step_gives_way() ? kYields | (stop_gate() ? kStopGate : 0u) : 0u) | (text_of_[S->slot] == h.req_id ? kTextStays : 0u);
    c.slot = S->slot;
    c.pos0 = pos;
    c.tokens[0] = f.out.back();
    c.sp = f.sp;
    // a turn; the horizon. A turn of the turn rule is tsteps steps: a step gives a token at least, so tsteps tokens at most hold it
    c.max_new = std::min(turns ? std::min(left, o_.turn_rule ? tsteps : o_.slice) : left, std::max(1, f.upto - pos));
    c.limit = std::min(m_.slot_ctx(S->slot), cap_of(f.fac));  // positions below the factor's window
    c.n_stop = (int)f.rq.stop.size();
    std::copy(f.rq.stop.begin(), f.rq.stop.end(), c.stop);
    c.ahead = 1;
    c.handle = S->h;
    c.snap_every = o_.snap_every;
    c.spec = o_.spec;
    c.spec_drafts = o_.spec_drafts;
    c.spec_thresh = o_.spec_thresh;
    std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
    c.spec_gate = o_.spec_gate;
    std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    drafts_ms_ = 0;
    runstart::First start{0, first_ms(1)};
    const double silent = c.spec && runstart::on() ? first_drafts(&f, {entry_of(c)}, c) : -1;
    if (c.spec && runstart::may_start(0, burst_ms_ > 0))
      start = first_step(1, [&](int) -> const Flight& { return f; }, [&](int) { return runstart::rows_end(c.limit, pos, c.max_new); }, silent);
    if (start.rows) c.rows = start.rows, std::copy(f.kept.tok, f.kept.tok + start.rows, c.tokens), ++kept_starts_, ++f.kept_runs;
    starts(1, start);
    if (o_.spec) c.turn_steps = window_count(start);
    if (o_.spec && !turns) weave_into(c);
    // the room for the bookmarks this run can cross (reclaim::run_reach), not for the whole reply's
    run_marks_ = reclaim::run_snaps(pos, reclaim::run_reach(c.max_new, 0, 1, o_.snap_every), o_.snap_every, dspark::draft_rows() + 2);
    room_for_bookmarks(run_marks_, {h.session_id}, h.session_id, bkf(f));
    const double t_dec = now_s();
    il::StepClock clock{t_dec};
    issue(c);
    std::vector<int32_t> samples;
    bool ctl = false, cancel = false, ended = false, pause = false;
    uint64_t word = 0;  // rank 0's control word: bit 0 stops the response, kCtlPause pauses the run at the end of what is launched
    pause_why_ = lendpace::Why::None;
    // an arrival or cancel ends the run with the queued step
    m_.set_wait_hook([&] {
      if (ctl) return true;
      if (!arrival_ends(samples.empty()) && !(weaving_ && cancel_ends_run())) return false;
      m_.set_ctl(word |= kCtlPause);
      return ctl = pause = true;
    });
    ride_.run(c.spec != 0, weaving_);
    in_run_ = true;
    lone_ = c.spec ? &f : nullptr, lone_slot_ = c.slot;
    const DecodeEnd e = decode_loop(m_, c, wd_, [&](int, const model::SampleOut& o, int row) {
      samples.push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      note_token(f, now_s());
      if (cancel || ended) return;
      if (Io::cancelled(f.rq)) {
        if (!ctl) m_.set_ctl(word |= 1);  // every rank stops after the step that reads it
        ctl = cancel = true;
        tell_end(f, fe::kCancelled);
        return;
      }
      if (!emit(f, o, row, row + 1 < o.rows)) {  // a row with no token: not sent; the run stops
        if (!ctl) m_.set_ctl(word |= 1);
        ctl = cancel = true;
        tell_end(f, fe::kError);
        return;
      }  // a paused request's last tokens are sent too: the session holds them
      if (const bool stop = stop_id(f, f.out.back()); stop || (int)f.out.size() >= max_new) {
        ended = true;
        tell_end(f, stop ? fe::kStop : fe::kLength);
        return;
      }
      // a new request: this one pauses for its prefill; while long prompts are prefilled, at its window's end instead
      if (!ctl && pause_wanted(false, false)) {
        m_.set_ctl(word |= kCtlPause);
        ctl = pause = true;
      }
    }, [&] {  // once a step: the STATS frame and the reasons that pause a run (step_hook)
      const double tn = now_s();
      const double L = clock.step(f.t_tok, tn);
      if (weaving_) woven_.step(L);
      if (std::exchange(ride_.rode, false)) clock.skip = true;
      if (step_hook(word, ctl)) ctl = pause = true;
    });
    lone_ = nullptr;
    m_.set_wait_hook({});
    if (word) m_.set_ctl(0);
    if (g_log_detail && c.turn_steps > 0)
      std::printf("serve: req %llu run of one: %d steps of %d counted, %s%s\n", (unsigned long long)h.req_id, e.vsteps + 1, c.turn_steps,
                  e.why == kEndPause && !e.paused ? "ended by the window's count" : "ended otherwise", taught().c_str());
    f.dec_s += now_s() - t_dec;
    f.decoded += e.sampled;
    f.spec_tok = e.spec_tok, f.spec_ms = e.spec_ms;
    f.kept = e.kept;
    in_run_ = false;
    {  // the next plan's step time
      double ms = 0;
      int steps = 0;
      for (int r = 0; r < model::copy::kSoloLong; ++r) ms += e.gpu_ms[r], steps += e.gpu_n[r];  // long copy steps do not count
      if (steps > 1) last_step_ms_ = ms / steps, last_step_n_ = 1;
      if (weaving_ && woven_.k <= e.vsteps) woven_.step(clock.step(f.t_tok, f.t_tok));  // the run's last step
      if (e.copy_long.rows) woven_.ms = 0;  // a long copy step does not count
    }
    add(f.de, e);
    ++f.slices;
    S->w = std::max(S->w, e.written);
    if (e.fed > 0) {  // the history: the token it started from, and the samples fed after it
      S->hist.push_back(c.tokens[0]);
      S->hist.append(samples.begin(), samples.begin() + std::max(0, e.fed - 1));
    }
    // a pause's last token may be a stop id (the control word ends the loop before it checks them)
    const uint32_t end = f.sample_failed                              ? fe::kError
                         : cancel || (e.why == kEndCancel && !pause) ? fe::kCancelled
                         : e.why == kEndStop || stop_id(f, f.out.back()) ? fe::kStop
                         : e.why == kEndContext                          ? window_end(f)
                         : (int)f.out.size() >= max_new                  ? fe::kLength
                         : pause || e.why == kEndPause                  ? kPaused
                                                                         : kTurn;
    if (end == kPaused) pause_note();
    return end;
  }
  // A decode that stopped at its limit: at its factor's window the response goes on at the next factor (cross(), before the
  // flight's next run) when it may generate more and the engine's context holds that window; else the context reason
  uint32_t window_end(Flight& f) {
    if ((int64_t)f.rq.prompt.size() + (int64_t)f.out.size() < cap_of(f.fac) || !crossable(f)) return fe::kContext;
    f.cross = true;
    return kTurn;
  }

  // The flights' run together, each in its own slot: a row of each per step (batch_loop), or with drafts
  // (spec_batch_loop) when the server has them and the batch is small enough for a draft each; with
  // drafts the last one left pauses, to go on alone. Each one's end (fe::k*), or kPaused / kTurn, in why.
  void decode_batch(std::vector<Flight>& fl, bool turns, int tsteps, std::vector<uint32_t>& why) {
    const int n = (int)fl.size();
    const bool drafts = o_.spec && m_.spec() && n <= m_.spec_batch_rows() / 2 && n <= m_.spec_batch_entries();
    std::vector<BatchEntry> e(n);
    std::vector<Session*> S(n);
    for (int k = 0; k < n; ++k) {
      const Flight& f = fl[k];
      S[k] = find_at(f.rq.h.session_id, f.fac);
      const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
      rejoin(*S[k], pos, f.rq.h.req_id);
      BatchEntry& x = e[k];
      x.slot = S[k]->slot, x.handle = S[k]->h, x.pos0 = pos, x.token = f.out.back();
      const int left = (int)f.rq.h.max_new_tokens - (int)f.out.size();
      // a turn; the horizon. The older rule: o_.slice tokens. The turn rule: with drafts the command's turn_steps counts the steps and an
      // entry's tokens are not capped; without drafts a step is a token, so tsteps tokens
      x.max_new = std::min(turns ? std::min(left, !o_.turn_rule ? o_.slice : drafts ? left : tsteps) : left, std::max(1, f.upto - pos));
      x.limit = std::min(m_.slot_ctx(S[k]->slot), cap_of(f.fac)), x.snap_every = o_.snap_every;
      x.n_stop = (int)f.rq.stop.size();
      std::copy(f.rq.stop.begin(), f.rq.stop.end(), x.stop);
      x.sp = f.sp;
      x.spec_tok = f.spec_tok, x.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    }
    Cmd c{};
    c.op = drafts ? kCmdSpecBatch : kCmdBatch;
    c.n = n;
    c.slot = e[0].slot;
    c.flags = o_.spec ? kBatchSolo : 0;
    if (drafts) c.flags |= kBatchKeep | kYields;  // a pause keeps the tokens of a queued step that runs
    // the groups the run's entries take the steps in (1: every entry in every step), from the cost table by the entries and the row limit; every
    // rank reads the answer from the command
    c.groups = !drafts ? 1 : step_groups_control() > 0 ? std::min(2, step_groups_control()) : turns::step_groups(n, m_.spec_batch_rows());
    // DSGB10_NO_AHEAD=1 (test only, a control): no step is queued behind the one running, so every pause meets a loop with nothing queued
    if (drafts && getenv("DSGB10_NO_AHEAD") && atoi(getenv("DSGB10_NO_AHEAD")) > 0) c.ahead = 0;
    if (o_.turn_rule && turns && drafts) c.turn_steps = tsteps;  // every rank stops launching after that many steps
    if (drafts) {
      c.spec = 1;
      c.spec_drafts = o_.spec_drafts;
      c.spec_thresh = o_.spec_thresh;
      std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
      c.spec_gate = o_.spec_gate;
      std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
      const int on = c.groups > 1 ? (n + 1) / 2 : n;  // the sessions of a step
      if (prices_.fill(on, c.price) && prices_.news(on)) prices_.print("serve: what a shared step costs, learned (ms by its rows)");
      c.trial_every = prices_.every(on);
    }
    drafts_ms_ = 0;
    runstart::First start{0, first_ms(n)};
    if (drafts && c.groups < 2 && runstart::may_start(c.turn_steps, burst_ms_ > 0)) start = start_from_kept(fl, e, c);
    starts(n, start);
    if (const int w = o_.turn_rule && drafts ? window_count(start) : 0; w > 0) {
      c.turn_steps = il::run_count(w, turns ? tsteps : 0);
      if (c.turn_steps == w) c.flags |= kBatchWindow;
    }
    if (o_.turn_rule && drafts && !turns) {
      weave_into(c);
      if (weaving_) c.flags |= kBatchWindow;
    }
    {  // the run's bookmarks (one at each multiple of snap_every it can cross before it ends: reclaim::run_reach) need their numbers before the command
      int snaps = 0;
      std::set<uint64_t> run_ids;
      for (int k = 0; k < n; ++k) {
        snaps += reclaim::run_snaps(e[k].pos0, reclaim::run_reach(e[k].max_new, c.turn_steps, drafts ? dspark::draft_rows() + 1 : 1, o_.snap_every), o_.snap_every,
                                    dspark::draft_rows() + 2);
        run_ids.insert(fl[k].rq.h.session_id);
      }
      room_for_bookmarks(snaps, run_ids, 0, 0);
      run_marks_ = snaps;
    }
    const double t_dec = now_s();
    issue(c);
    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);
    mirror_note(pm_, e);  // each entry's steps write its slot's copy mirror from its position on (pmirror.h)
    uint64_t ctl = 0;  // rank 0's control word (ctl_word.h): the entries' cancel bits are 32 + k, the pause and the rides are in the low half
    std::vector<std::vector<int32_t>> samples(n);
    pause_why_ = lendpace::Why::None;
    // ended: a request that ended in this run. Its DONE goes out at once, while the others go on: the front-end
    // completes a response only on DONE, and the run (whose end finishes the request's session) can last as long
    // as the longest of them. The session's next request waits for that end, as any request of a session in
    // flight does; its arrival pauses the run (below).
    std::vector<char> cancel(n, 0), ended(n, 0);
    // The turn rule: a step's tokens are stamped with one clock read a step (t_step, cleared by the step hook); a seat that frees while others
    // wait for a turn is refilled (the run is paused, to be formed again with the request longest without a token) when the time left of
    // the turn at the empty seats' loss is worth a run's start (turns::refill_pays)
    double t_step = 0, L_max = 0;
    il::StepClock clock;
    turns::RunSteps ran((size_t)n);
    int steps_done = 0;
    double worst_gap = 0;     // the longest gap any request had at its first token of this run, ms (and whose)
    uint64_t worst_req = 0;
    const auto refill_due = [&] {
      if (!o_.turn_rule || !turns || rot_.empty()) return false;
      int empty = 0;
      for (int j = 0; j < n; ++j) empty += ended[j] != 0;
      empty = (int)std::min<size_t>((size_t)empty, can_sit(fl[0].fac));  // only the seats a waiter can fill are lost to the run
      return turns::refill_pays(empty, std::max(0, tsteps - steps_done) * plan_step_ms((size_t)n));
    };
    const OnBatch cb = [&](int k, const model::SampleOut& o, int row) {
      Flight& f = fl[k];
      samples[k].push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel[k] || ended[k]) return;
      if (Io::cancelled(f.rq)) {  // its entry's bit: it ends after the step that reads it
        cancel[k] = 1;
        m_.set_ctl(ctl |= ctlw::entry_bit(k));
        // a cancel ends like a stop or a length end (the contract above: its DONE goes out at once while the others go on): the DONE now, no token after it, its slot counted as freed
        // for the pause check below. The run-end loop sends no second DONE (done_sent); why[k] is kCancelled by cancel[k]. PICO_OLD_RULES: the DONE waited for the run's end.
#ifndef PICO_OLD_RULES
        ended[k] = 1;
        tell_end(f, fe::kCancelled);
        if (!(ctl & kCtlPause) && pause_wanted(true, true)) m_.set_ctl(ctl |= kCtlPause);
#endif
        return;
      }
      const int32_t t = o.row[row].token;
      if (t_step == 0) t_step = now_s();
      const double t_prev = f.t_tok;
      note_token(f, t_step);
      if (o_.turn_rule && steps_done == 0 && t_prev > 0) {  // a request's first token of this run: the gap that happened
        const double gap = 1e3 * (t_step - t_prev);
        if (gap > worst_gap) worst_gap = gap, worst_req = f.rq.h.req_id;
        if (fc_req_ == f.rq.h.req_id && fc_ms_ > 0) margin_.add(fc_ms_, gap), fc_ms_ = 0, fc_req_ = 0;
      }
      if (!emit(f, o, row, drafts && row + 1 < o.sess_row0[k] + o.sess_rows[k])) {  // a row with no token: not sent; the entry ends kError
        cancel[k] = 1;
        m_.set_ctl(ctl |= ctlw::entry_bit(k));
#ifndef PICO_OLD_RULES
        ended[k] = 1;
        tell_end(f, fe::kError);
        if (!(ctl & kCtlPause) && pause_wanted(true, true)) m_.set_ctl(ctl |= kCtlPause);
#endif
        return;
      }  // a paused request's last tokens are sent too: the session holds them
      // a new request pauses the batch when it can have a slot, or
      // when this one's end frees one
      const bool stop = stop_id(f, t), ends = stop || (int)f.out.size() >= (int)f.rq.h.max_new_tokens;
      if (ends) {
        ended[k] = 1;
        tell_end(f, stop ? fe::kStop : fe::kLength);
      }
      if (!(ctl & kCtlPause) && (pause_wanted(true, ends) || (ends && refill_due())))
        m_.set_ctl(ctl |= kCtlPause);
    };
    const OnStep step = [&] {  // once a step: the STATS frame and the reasons that pause a run (step_hook)
      step_hook(ctl, (ctl & kCtlPause) != 0);
      // A turn ends by the clock (turns::clock_end_due): after every step, with L this run's last step time and F a run's first step, the
      // run is paused when the request longest without a token in the turns would pass the bound waiting for the step that follows. The
      // step count of the command is only the plan. Every rank follows the pause through the control word, as for an arrival.
      const double tn = now_s();
      if (steps_done == 0) clock.at = t_dec;
      const double L = clock.step(t_step, tn);
      if (std::exchange(ride_.rode, false)) clock.skip = true;
      L_max = std::max(L_max, L);
      if (weaving_) woven_.step(L);
      ran.step(L, (size_t)(n - std::count_if(ended.begin(), ended.end(), [](char x) { return x != 0; })));
      ++steps_done, t_step = 0;
      if (o_.turn_rule && turns && o_.wait_bound_ms > 0 && !(ctl & kCtlPause) && !rot_.empty()) {
        double age = 0;
        const uint64_t who = oldest_req(tn, &age);
        const double first = first_ms(rot_.size() + n);  // the next run's
        if (turns::clock_end_due(age, (double)o_.wait_bound_ms, L_max, first, margin_.get(L_max))) {
          m_.set_ctl(ctl |= kCtlPause);
          fc_ms_ = age + 3 * L_max + first, fc_req_ = who;  // the gap forecast for it; its first token of the next run says what it was
        }
      }
    };
    std::vector<BatchEnd> end(n);
    std::vector<DecodeEnd> dend;
    SpecBatchStats st;
    st.prices = &prices_;
    // an arrival or cancel ends the run with the queued step
    m_.set_wait_hook([&] {
      if (ctl & kCtlPause) return true;
      if (!arrival_ends(steps_done == 0) && !(weaving_ && cancel_ends_run())) return false;
      m_.set_ctl(ctl |= kCtlPause);
      return true;
    });
    ride_.run(drafts, weaving_);
    in_run_ = true;
    if (drafts) {
      dend = spec_batch_loop(m_, c, e, wd_, cb, &st, step);
      for (int k = 0; k < n; ++k) end[k].sampled = dend[k].sampled, end[k].fed = dend[k].fed, end[k].why = dend[k].why;
    } else {
      end = batch_loop(m_, c, e, wd_, cb, step);
    }
    m_.set_wait_hook({});
    if (ctl) m_.set_ctl(0);
    in_run_ = false;
    const double dt = now_s() - t_dec;
    if (o_.turn_rule && o_.wait_bound_ms > 0 && worst_gap > (double)o_.wait_bound_ms)  // no rule holds a step far longer than all before it (a ride, a watch)
      std::printf("serve: a turn passed the bound by %.0f ms (req %llu, %.0f ms without a token, bound %d ms)\n", worst_gap - o_.wait_bound_ms,
                  (unsigned long long)worst_req, worst_gap, o_.wait_bound_ms);
    if (weaving_) {  // the clock between two of its steps holds a long prompt's layers too: the device's time of the steps
      double ms = 0;
      int steps = 0;
      for (int r = 0; r <= model::kMaxRows; ++r) ms += st.gpu_ms[r], steps += (int)st.gpu_n[r];
      if (steps > 0 && ran.steps > 0) last_step_ms_ = ms / steps, last_step_n_ = ran.mean_n();
    } else if (steps_done > 1) {
      if (ran.n > 0) last_step_ms_ = ran.ms, last_step_n_ = ran.n;  // the next plan's step time
    }
    if (const std::string line = step_log_.add(now_s(), st.gpu_ms, st.gpu_n); !line.empty()) std::printf("serve: %s\n", line.c_str());
    std::string ends;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      const BatchEnd& x = end[k];
      f.dec_s += dt;
      f.decoded += x.sampled, f.batched += x.sampled;
      ++f.slices;
      if (drafts) {
        f.spec_tok = dend[k].spec_tok, f.spec_ms = dend[k].spec_ms;
        f.kept = dend[k].kept;
        add(f.de, dend[k]);
        S[k]->w = std::max(S[k]->w, dend[k].written);
      } else {
        S[k]->w = std::max(S[k]->w, e[k].pos0 + x.fed);
        f.kept = {};
      }
      if (x.fed > 0) {  // the history: the token it started from, and the samples fed after it
        S[k]->hist.push_back(e[k].token);
        S[k]->hist.append(samples[k].begin(), samples[k].begin() + std::max(0, x.fed - 1));
      }
      const int max_new = (int)f.rq.h.max_new_tokens;
      why[k] = f.sample_failed                                 ? fe::kError
               : cancel[k] || x.why == kEndCancel              ? fe::kCancelled
               : x.why == kEndStop || stop_id(f, f.out.back()) ? fe::kStop
               : x.why == kEndContext                          ? window_end(f)
               : (int)f.out.size() >= max_new                  ? fe::kLength
               : x.why == kEndPause                            ? kPaused
                                                               : kTurn;
      char b[64];
      std::snprintf(b, sizeof b, "%s%llu %d %s", k ? ", " : "", (unsigned long long)f.rq.h.req_id, x.sampled,
                    why[k] == kPaused ? "paused" : why[k] == kTurn ? "turn" : refusal::reason_name(why[k]));
      ends += b;
    }
    if (g_log_detail) {  // DSGB10_LOG_DETAIL: the run's line
      // the run for the log: its steps' median (g_t_wait: when each step's samples came); with drafts, the
      // tokens and rows per step, the drafts accepted of those verified, and the steps' GPU ms by rows
      std::vector<double> d;
      for (size_t i = 1; i < g_t_wait.size(); ++i) d.push_back(1e3 * (g_t_wait[i] - g_t_wait[i - 1]));
      std::sort(d.begin(), d.end());
      std::string dr;
      if (drafts) {
        int ver = 0, acc = 0, past = 0, cverified = 0;  // past, cverified: copied rows (observation only) of the sampled entries without a client seed
        for (int k = 0; k < n; ++k) {
          ver += dend[k].verified, acc += dend[k].accepted;
          const fe::SubmitHeader& hk = fl[k].rq.h;
          if (hk.temperature > 0 && !(hk.flags & fe::kFlagSeed)) past += dend[k].copy_rows_past_reject, cverified += dend[k].copy_rows_verified;
        }
        char b[240];
        std::snprintf(b, sizeof b,
                      "; drafts: %.2f tokens and %.2f rows per step, %d of %d drafts accepted, copied rows past the first reject %d of %d (sampled); GPU ms by rows:",
                      st.steps ? (double)st.emitted / st.steps : 0.0, st.steps ? (double)st.rows / st.steps : 0.0, acc, ver, past, cverified);
        dr = b;
        for (int r = 1; r <= model::kMaxRows; ++r)
          if (st.gpu_n[r]) {
            std::snprintf(b, sizeof b, " %d: %.2f (%d)", r, st.gpu_ms[r] / st.gpu_n[r], st.gpu_n[r]);
            dr += b;
          }
      }
      std::printf("serve: batch of %d: %zu steps in %.1f ms, %.2f ms a step (median); req, tokens, end: %s%s%s\n", n,
                  g_t_wait.size(), 1e3 * dt, d.empty() ? 0.0 : d[d.size() / 2], ends.c_str(), dr.c_str(), taught().c_str());
    }
    for (int k = 0; k < n; ++k)
      if (why[k] == kPaused) {
        pause_note();
        break;
      }
  }

  // Paused requests that their client cancelled, or that the server's stop ends, end now, not at their
  // turn; so do requests waiting for a slot.
  // the dashboard's STATS frame (docs/dashboard.md), sent from this thread when asked for
  void publish(double now = -1) {
    const double t = now < 0 ? now_s() : now;
    uint64_t wait_ms = 0, wait_why = 0;
    if (t - change_seen_ >= 0.5) change_seen_ = t, change_wait_state(t, &wait_ms, &wait_why);  // since when a change waits
    copies_sample(t);
    if (!io_.stats_asks().any()) return;
    const std::vector<ConnP> who = io_.stats_asks().take();
    const model::Model::TierStats ts = m_.tier_stats();
    const model::Model::PoolStats ps = m_.pool_stats();
    fe::StatsFrame sf{};
    sf.version = fe::kStatsVersion, sf.n_fields = fe::kStatsFields;
    sf.pool_numbers = ps.numbers, sf.pool_free = ps.free, sf.pool_held = ps.held, sf.pool_shared = ps.shared;
    sf.pool_reserved = ps.reserved, sf.number_bytes = ps.number_bytes;
    sf.image_numbers = ps.image_numbers;
    sf.pool_positions = ps.numbers * 16384 / 5;  // a conversation takes 5 numbers every 16,384 positions (3 half-rate sources, layer 20)
    sf.conv_on_lines = ps.on_lines, sf.conv_in_memory = ps.in_memory, sf.conv_on_disk = ps.on_disk, sf.conv_sharing = ps.sharing;
    sf.conv_written = ps.written, sf.conv_partly_written = ps.partly_written;
    {
      const model::Model::TierLoss tl = m_.tier_loss();
      sf.tier_cut_pieces_total = tl.cut_pieces, sf.tier_cut_bookmarks_total = tl.cut_bookmarks, sf.tier_freed_total = tl.freed_for_room;
      sf.tier_copies_given_total = tl.copies_for_room, sf.tier_none_freed_total = tl.freed_no_tier;
      sf.image_results_loaded_total = res_loaded_total_;
      sf.copy_wait_s = (uint64_t)rest_wait_now_;
    }
    sf.lines = (uint64_t)m_.slots();
    sf.disk_cap_bytes = ts.disk_cap, sf.disk_used_bytes = ts.disk_used;
    sf.spills_total = ts.spills, sf.spill_bytes_total = ts.spill_bytes;
    sf.spills_pending = 0;  // a spill's writes are queued at once and waited for by the next reader; not counted
    sf.restores_total = ts.restores, sf.restore_bytes_total = ts.restore_bytes, sf.restored_tokens_total = ts.restored_pos;
    sf.restore_wait_ns_total = ts.wait_ns, sf.restore_wait_max_ns = ts.wait_max_ns;
    sf.il_on = il_.on, sf.il_whole_rows = (uint64_t)il_.whole_rows, sf.il_push_rows = (uint64_t)il_.push_rows;
    sf.il_gap_ms = (uint64_t)il_.gap_ms, sf.il_share = (uint64_t)il_.share, sf.il_burst_max_ms = (uint64_t)il_.burst_max_ms;
    uint64_t reading = 0;
    for (const auto& L : pfq_) reading += L->begun;
    sf.il_reading = reading, sf.il_queued = (uint64_t)pfq_.size() - reading;
    sf.keep_days = (uint64_t)(keep_age_s_ / 86400);
    sf.extend = extend_ ? 1 : 0;
    sf.ssd_chosen_gib = (ssd_kept_ + (1ull << 29)) >> 30, sf.ssd_start_gib = (uint64_t)o_.ssd_start_gib, sf.ssd_unkept = ssd_unkept_;
    sf.lossy = model::lossy_on() ? 1 : 0, sf.lossy_want = lossy_want_ ? 1 : 0;
    change_wait_state(t, &sf.change_wait_ms, &sf.change_wait_why);
    sf.moved_numbers_total = m_.moved_numbers_total();
    sf.park_total = park_total_, sf.park_return_total = park_return_total_;
    {
      const model::Model::HeldKinds hk = m_.held_kinds();
      sf.held_running = hk.all[0], sf.held_idle = hk.all[1], sf.held_with_image = hk.all[2], sf.held_without_image = hk.all[3];
      sf.held_unwritten = hk.all[4], sf.held_bookmarks = hk.all[5], sf.held_image_rows = hk.all[6], sf.held_shared = hk.all[7];
    }
    sf.ctx_limit = (uint64_t)ctx_limit(), sf.ranks = (uint64_t)model::kRanks;
    if (m_.engram_lend_enabled()) {
      const model::Model::EngramLendInfo li = m_.engram_lend_info();
      sf.engram_cache_bytes = li.slots * engram::kRowBytes, sf.engram_groups = li.groups;
      sf.engram_pending_mib = li.running ? li.pending_mib : (int64_t)li.mib != engram_goal_mib_ ? (uint64_t)engram_goal_mib_ : 0;
      sf.engram_lookups = li.lookups, sf.engram_hits = li.hits;
      sf.engram_lend_ok_total = li.ok_total, sf.engram_lend_failed_total = li.failed_total;
      sf.engram_huge_pct = li.huge_pct, sf.engram_evictions = li.evictions;
    }
    sf.lent_owed_groups = (uint64_t)std::max(0, m_.window_owed());
    {
      const MemWatchView mw = mem_watch_view();
      sf.store_numbers = o_.store_numbers, sf.mem_avail_min_bytes = mw.min_bytes, sf.mem_avail_low_count = mw.low_count;
      sf.encode_us_total = encode_us_total_, sf.encode_images_total = encode_images_total_, sf.encode_gap_max_us = encode_gap_max_us_;
      sf.encode_beside_us_total = encode_beside_us_total_, sf.encode_equiv_us_total = encode_equiv_us_total_;
      sf.leases_open = table_.open(), sf.lease_bytes = table_.book().held_bytes(), sf.lease_asks_waiting = table_.book().waiting();
      sf.lease_groups = (uint64_t)m_.tenant_group_count(model::lend::kTenantMedia);
      sf.rest_copies_total = rest_copies_, sf.rest_copy_units_total = rest_units_, sf.rest_copy_us_total = rest_copy_ns_ / 1000, sf.rest_copy_max_us = rest_copy_max_ns_ / 1000;
      sf.take_copies_total = take_copies_, sf.take_copy_units_total = take_copy_units_, sf.take_copy_us_total = take_copy_ns_ / 1000, sf.take_copy_max_us = take_copy_max_ns_ / 1000;
      sf.ids_host_bytes = ids_positions_bytes(), sf.ids_held_bytes = ids_bytes(), sf.ids_file_sessions = (uint64_t)std::max<int64_t>(0, ids_files_);
      for (int r = 0; r < 4; ++r) sf.mem_avail_bytes[r] = mw.avail[r];
    }
    for (const model::Model::TenantRow& r : m_.tenant_rows()) {
      if (r.id < 8) sf.tenant_groups[r.id] = (uint64_t)r.groups;
      else sf.tenant_models_groups += (uint64_t)r.groups;
    }
    {
      const model::Model::SplitStats sp = m_.split_stats();
      sf.kv_split = o_.kv_split ? 1 : 0, sf.conv_split = sp.conv_split, sf.quarter_slots = sp.quarter_slots, sf.quarter_numbers = sp.quarter_numbers;
      sf.ghost_numbers = sp.ghost_numbers, sf.split_pieces_total = sp.split_pieces, sf.split_deferred_total = sp.split_deferred;
      sf.revives_total = sp.revives, sf.joins_total = sp.joins, sf.join_bytes_total = sp.join_bytes, sf.join_ns_total = sp.join_ns;
      sf.join_max_ns = sp.join_max_ns, sf.lend_busy_total = lend_busy_total_, sf.join_short_total = sp.join_short;
      sf.split_level = (uint64_t)split_level_.level, sf.split_pressure_pm = (uint64_t)(split_level_.pressure * 1000 + 0.5);
      sf.split_age_now_s = (uint64_t)(split_level_.age_s + 0.5), sf.split_demote_pps = demote_pps();
      sf.l2_numbers = sp.quarter_numbers, sf.l2_dropped_total = l2_dropped_total_;
      sf.clean_numbers = sp.clean_numbers, sf.image_pending = sp.image_pending, sf.split_rides_total = sp.rides;
      sf.returns_read_total = sp.returns_read, sf.image_waits_total = sp.image_waits, sf.split_reader_waits_total = reader_waits_total_;
    }
    if (model::copy::mode() & model::copy::kAdapt) {
      sf.copy_adapt = 1, sf.copy_proposals_total = copy_proposals_total_, sf.copy_scored_total = copy_scored_total_;
      sf.copy_first_right_total = copy_first_right_total_, sf.copy_rows_verified_total = copy_rows_verified_total_;
      sf.copy_rows_accepted_total = copy_rows_accepted_total_, sf.copy_failing_requests_total = copy_failing_total_;
      for (int b = 0; b < 4; ++b) sf.copy_chance_pm[b] = ((uint64_t)copy_chance_[b] * 1000 + 32767) / 65535;
    }
    const std::vector<char> frame = Frame(fe::kStats).add(&sf).take();
    for (const ConnP& c : who) io_.send(c, frame);
  }
  double change_seen_ = 0;

  // The memory watch (mem_watch.h): every memwatch::kEveryS seconds, between commands, one kStMemWatch on every rank. The lines the
  // server itself knows to be over their cap are named in its report.
  void watch_tick() {
    const double t = now_s();
    if (!memwatch::due(mem_watch_on(), t, watch_at_)) return;
    if (memwatch::defer_to_chunk(!pfq_.empty() && pfq_.front()->begun, t, watch_at_)) return;  // the prompt's chunks carry it (kPfWatch)
    watch_at_ = t;
    mem_watch_note(watch_over(), ids_bytes());
    Cmd c{};  // not state(): no digest line from the server either
    c.op = kCmdState;
    c.n_ops = 1;
    c.ops[0] = StateOp{kStMemWatch, -1, 0, 0};
    issue(c);
    watch_line("as a command between turns");
  }
  double watch_at_ = 0;
  // The held numbers by kind (Model::held_line), said in the log once a minute when they changed since the last time they were said (a busy
  // answer says them too). Between two commands, on the engine thread: one walk of the store.
  void held_tick() {
    const double t = now_s();
    if (t - held_at_ < 60) return;
    held_at_ = t;
    copies_line();
    sync_line();
    const std::string line = m_.held_line();
    if (line.empty() || line == held_said_) return;
    held_said_ = line;
    std::printf("serve: %s\n", line.c_str());
  }
  double held_at_ = 0;
  std::string held_said_;
  // Logs what the disk tier's lack cost, at most once a minute and only when the totals changed.
  void tier_tick() {
    const double t = now_s();
    if (!tiernote::due(t, tier_said_)) return;
    const model::Model::TierLoss tl = m_.tier_loss();
    const std::string line = tiernote::line(t, {tl.cut_pieces, tl.cut_bookmarks, tl.freed_for_room, tl.copies_for_room, tl.freed_no_tier}, &tier_said_);
    if (!line.empty()) std::printf("%s\n", line.c_str());
  }
  tiernote::Said tier_said_;
  // The SSD copies made in pauses and for short consumers, logged at most once a minute.
  uint64_t copies_said_ = 0, zone_said_ = 0;
  void copies_line() {
    zone_line();
    const uint64_t n = rest_copies_ + take_copies_;
    if (n == copies_said_) return;
    copies_said_ = n;
    std::printf("serve: SSD copies in pauses: %llu in gaps (%llu units, mean %.2f ms, longest %.2f ms); %llu for consumers that were short (%llu units, mean %.2f ms, "
                "longest %.2f ms)\n", (unsigned long long)rest_copies_, (unsigned long long)rest_units_, rest_copies_ ? rest_copy_ns_ / 1e6 / rest_copies_ : 0.0, rest_copy_max_ns_ / 1e6,
                (unsigned long long)take_copies_, (unsigned long long)take_copy_units_, take_copies_ ? take_copy_ns_ / 1e6 / take_copies_ : 0.0, take_copy_max_ns_ / 1e6);
  }
  // Once a second: the oldest piece at rest without an SSD copy, and whether the pool has little that can be taken at once.
  splitpace::CopyClock copies_;
  double rest_wait_now_ = 0, rest_wait_max_ = 0;
  void copies_sample(double t) {
    if (!o_.imager || rest_units_budget_ <= 0 || !copies_.sample_due(t)) return;
    double oldest = 0;
    for (const int h : split_pending_) {
      uint64_t key = 0;
      const Session* x = session_of(h, &key);
      if (!x || in_flight(key, *x) || x->bare_since <= 0 || (oldest > 0 && x->bare_since >= oldest)) continue;
      if (m_.image_todo(h) > 0) oldest = x->bare_since;
    }
    const int64_t mark = splitpace::copy_mark(m_.slot_chunks_total()), spare = m_.slot_spare();
    copies_.sample(t, oldest, oldest > 0 && spare < mark && pool_have_for(-1, {}, 0, 0, spare, true, true) < mark);
    rest_wait_now_ = oldest > 0 ? t - oldest : 0, rest_wait_max_ = std::max(rest_wait_max_, rest_wait_now_);
  }
  // The line for the file's syncs, printed once a minute when any was made since the last line: how many, their time (mean, longest), the bytes written before each (mean, most), how long the oldest
  // write that is not yet durable has waited, and how long the oldest piece waits for its copy (now, and the longest this minute)
  uint64_t sync_said_ = 0, sync_ns_said_ = 0, sync_bytes_said_ = 0, reserve_said_ = 0;
  // The disk tier's reserve is reported with the syncs' line: the takes, the conversations freed early to keep it and the blocks they gave, the takes that went into it, and the time of a take (mean, longest)
  void reserve_line() {
    const model::Model::ReserveCounts r = m_.reserve_counts();
    if (r.early_frees + r.into_reserve == reserve_said_) return;
    reserve_said_ = r.early_frees + r.into_reserve;
    std::printf("serve: SSD reserve: %llu takes, %llu conversations freed early to keep it (%llu blocks), %llu takes went into it; a take mean %.1f us, longest %.1f us\n", (unsigned long long)r.takes,
                (unsigned long long)r.early_frees, (unsigned long long)r.early_blocks, (unsigned long long)r.into_reserve, r.takes ? r.ns / 1e3 / (double)r.takes : 0.0, r.ns_max / 1e3);
  }
  void sync_line() {
    reserve_line();
    const model::Model::SyncStats z = m_.sync_stats();
    if (z.syncs == sync_said_) return;
    const uint64_t n = z.syncs - sync_said_;
    std::printf("serve: SSD syncs: %llu in the last minute (mean %.1f ms, longest %.1f ms since the start; mean %.1f MiB written before one, most %.1f MiB); the oldest write not yet durable has waited %.1f s; "
                "the oldest piece waiting for its copy: %.1f s now, %.1f s the longest this minute\n",
                (unsigned long long)n, (z.ns_sum - sync_ns_said_) / 1e6 / (double)n, z.ns_max / 1e6, (z.bytes_sum - sync_bytes_said_) / 1048576.0 / (double)n, z.bytes_max / 1048576.0,
                z.oldest_unsynced_s, rest_wait_now_, rest_wait_max_);
    sync_said_ = z.syncs, sync_ns_said_ = z.ns_sum, sync_bytes_said_ = z.bytes_sum, rest_wait_max_ = rest_wait_now_;
  }
  // The work of the disk tier's zones on this thread (the ids copied into list-3 pieces, the records of the markers), logged once a minute when any was done since the last line:
  // pieces and bytes copied, the pieces whose ids were not available (out in their file), markers with a record and without one, the record's bytes, the sessions looked up (once a
  // pass over a conversation), and the time, mean and longest, of the ids and of the records
  void zone_line() {
    const model::Model::ZoneCounts z = m_.zone_counts();
    const uint64_t n = z.piece_ids + z.ids_missing + z.markers;
    if (n == zone_said_) return;
    zone_said_ = n;
    std::printf("serve: SSD zones: ids in %llu pieces (%.1f MiB, %llu without: out in their file; mean %.1f us, longest %.1f us); records on %llu markers (%llu without a record: %llu from a piece with no "
                "image, %llu pieces too many, %llu other; %llu without the server's part; %.1f MiB, %.1f MiB of it the server's; %llu old window markers left out of a table; %llu tables made; "
                "mean %.1f us, longest %.1f us); %llu sessions looked up\n",
                (unsigned long long)z.piece_ids, z.id_bytes / 1048576.0, (unsigned long long)z.ids_missing, z.piece_ids ? z.ids_ns / 1e3 / z.piece_ids : 0.0, z.ids_max_ns / 1e3,
                (unsigned long long)z.records, (unsigned long long)z.no_record, (unsigned long long)z.no_record_piece, (unsigned long long)z.no_record_big, (unsigned long long)z.no_record_other,
                (unsigned long long)z.rec_no_server, z.record_bytes / 1048576.0, z.server_bytes / 1048576.0, (unsigned long long)z.marks_cut, (unsigned long long)z.tables,
                z.markers ? z.rec_ns / 1e3 / z.markers : 0.0, z.rec_max_ns / 1e3, (unsigned long long)zone_lookups_);
  }
  // DSGB10_STORE_CHECK=1: one line a reading that does not ride a decoding run, saying where it ran (tests/watch_rides_test.py prompt reads them)
  void watch_line(const char* where) {
    static const bool on = std::getenv("DSGB10_STORE_CHECK") && std::atoi(std::getenv("DSGB10_STORE_CHECK")) == 1;
    if (on) std::printf("serve: memory watch read %s\n", where);
  }
  // The lines the server itself knows to be over their cap, named in the watch's report.
  std::string watch_over() {
    std::string over;
    if (ids_bytes() > o_.ids_host_bytes) {
      char b[128];
      std::snprintf(b, sizeof b, "rank 0 server token ids %.2f GiB > %.2f GiB", ids_bytes() / 1073741824.0, o_.ids_host_bytes / 1073741824.0);
      over = b;
    }
    return over;
  }
  // The watch never rides a decoding run (mem_watch.h ride_due): it is read at the loop's top between runs (watch_tick) and on a prompt's chunk.

  void sweep() {
    // the requests that wait before they hold a slot (for one, for their session in flight, let go to run): a client that
    // left ends them now, whatever the others do
    cancel::sweep_queues(
        wait_, held_, ready_, [](const Request& r) { return Io::cancelled(r); },
        [&](const Request& r) {
          done(r, fe::kCancelled, 0, 0, now_s(), 0);
          Io::forget(r);
        });
    for (size_t i = 0; i < pfq_.size();) {
      Long& x = *pfq_[i];
      if (!Io::cancelled(x.f.rq) || pull_waits(x)) {  // an image being made ends first
        ++i;
        continue;
      }
      if (x.begun) {
        x.r.cancelled = true;
        read_ends(x, false);
        continue;
      }
      end_queued(x, fe::kCancelled);
      pfq_.erase(pfq_.begin() + (std::ptrdiff_t)i);
    }
    pfq_left();
    for (size_t i = 0; i < rot_.size();) {
      if (!Io::cancelled(rot_[i].rq)) {
        ++i;
        continue;
      }
      Flight f = std::move(rot_[i]);
      rot_.erase(rot_.begin() + (std::ptrdiff_t)i);
      f.paused_s += now_s() - f.t_paused;
      finish(f, fe::kCancelled);
    }
  }

  // The epoch and the size a DONE of flight f tells the front-end: its kept session's entry at its factor, `n_hist` (-1: what the
  // entry holds) recorded as reported. Epoch 0, size 0: the session is not kept (no kFlagKeep, released, or none made).
  fe::DoneTail report_of(const Flight& f, int64_t n_hist) {
    fe::DoneTail t{};
    if (!(f.rq.h.flags & fe::kFlagKeep) || later_.count(f.rq.h.session_id)) return t;
    Session* S = find_at(f.rq.h.session_id, f.fac);
    if (!S) return t;
    const uint64_t n = n_hist >= 0 ? (uint64_t)n_hist : (uint64_t)S->hist.size();
    prefix::reported_at(&S->ep, n);
    t.epoch = S->ep.value, t.n_hist = (uint32_t)n;
    reported_kept_.push_back(f.rq.h.session_id);
    return t;
  }
  std::vector<uint64_t> reported_kept_;
  // ends a reply inside a run: sends its DONE, frees its line
  void tell_end(Flight& f, uint32_t why) {
    run_ended_.insert(f.rq.h.session_id);
    f.done_sent = true, f.t_done = now_s();
    const fe::DoneTail tail = report_of(f, (int64_t)f.rq.prompt.size() + (int64_t)f.out.size() - 1);
    done(f.rq, why, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first, why == fe::kError ? f.err : "", &tail);
  }

  // A pulling request's read ended (pf_end): its image rows go back to the pool now, what it knew written with them (the next read encodes
  // again what it reaches), and its slots (a frame still coming for it is dropped).
  void release_read_images(Flight& f) {
    if (imghold::free_at_end(f.img)) {
      state({{kStImgFree, f.img.key, 0, 0}});
      f.img.key = 0;
    }
    f.img_held = f.img_freed = 0;
    f.img_allow = f.img_resv = 0;  // its last take ended the reservation already (img_grow); the slot's next reservation sets it anew
    f.enc.clear();
    f.rq.conn->pulls.drop(f.rq.h.req_id);
  }
  // A pulling request's slots go with it (and at Io::forget).
  void end_images(Flight& f) {
    if (imghold::free_at_end(f.img)) {
      state({{kStImgFree, f.img.key, 0, 0}});
      f.img.key = 0;
    }
    f.img_held = f.img_freed = 0;
    f.img_allow = f.img_resv = 0;  // the slot's reservation ends with the request (slot_unreserve)
    if (f.rq.pulling) f.rq.conn->pulls.drop(f.rq.h.req_id);
    enc_mark_.ended(f.rq.h.req_id);
    unit_line(f.rq.h.req_id);
    if (il::BesideRead* const b = beside_.of(f.rq.h.req_id)) b->to = now_s();
    if (pend_.req == f.rq.h.req_id) silence_.open = false;
  }

  // DONE, then the session kept (its snapshots thinned) or freed, and the store held to its budget; the
  // requests held for the session go on.
  // `ran` false: it ended in the queue or was refused at its begin: its conversation is as it was, so the DONE has no DoneTail (docs/protocol.md)
  void finish(Flight& f, uint32_t why, bool ran = true) {
    const fe::SubmitHeader& h = f.rq.h;
    if (!f.done_sent) {
      const fe::DoneTail tail = ran ? report_of(f, -1) : fe::DoneTail{};
      done(f.rq, why, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first, f.err, ran ? &tail : nullptr);
    }
    Io::forget(f.rq);
    end_images(f);
    const double t_end = now_s();
    std::replace(std::begin(text_of_), std::end(text_of_), h.req_id, (uint64_t)0);
    f.texts_dropped += f.text != nullptr;
    flying_.erase(h.session_id);
    const bool released = later_.erase(h.session_id) > 0;  // the front-end let it go meanwhile
    forget_evicted();
    // a failed sample's conversation is not kept (refusal::sample_end): released below like one the front-end let go
    Session* S = (h.flags & fe::kFlagKeep) && !released && !f.sample_failed ? find_at(h.session_id, f.fac) : nullptr;
    if (S && S->hist.size() < S->ep.reported) {  // a DONE told more than the history holds: its epoch is not true any more
      std::printf("serve: BUG: req %llu: the history holds %zu positions, its DONE reported %llu; the epoch changes\n", (unsigned long long)h.req_id,
                  S->hist.size(), (unsigned long long)S->ep.reported);
      prefix::lose_below(&S->ep, (uint64_t)S->hist.size(), [&] { return new_epoch(); });
    }
    if (S) {
      int32_t forks[kMaxSnaps];
      int32_t n_forks = 0;
      if (o_.snap_thin) keep_forks({0, INT_MAX, 0, forks, n_forks, kMaxSnaps}, h.session_id, f.rq);
      thin(*S, forks, n_forks);
    }
    win_retry_at_ = 0;
    if (S && S->slot >= 0 && !restartplan::ring_has((int)S->hist.size(), S->lo, S->w)) persist_slot(S->slot, true);  // the rings no longer hold the history's end
    if (S && S->slot >= 0) {  // the turn saved where its line holds it: its full chunks get their images (write-behind)
      const model::Model::StateInfo info0 = m_.state_info(S->h);
      const int saved = info0.saved, E = (int)S->hist.size();
      Cmd c{};
      c.op = kCmdState;
      c.slot = S->slot;
      if (saved < E) c.ops[c.n_ops++] = {kStSave, S->h, saved, E};
      // the line stays attached, but the request is over: its reservation was a reservation for it, and nothing else. It is released before
      // the end bookmark is taken, so the bookmark's take does not have to leave that dead reservation covered
      const bool unres = reclaim::unreserve_at_finish(), unres_first = unres && reclaim::unreserve_before_end_bookmark();
      if (unres_first) c.ops[c.n_ops++] = {kStUnreserve, 0, S->slot, 0};
      // With an SSD tier the end bookmark (the line's state after the last reply) is taken now, while the conversation rests on its line, so
      // its copy has it too (persist_ops' operation, the line kept). When the conversation later leaves memory, on a store however
      // full, its return starts at its full length and not at an earlier bookmark with the last reply read again.
      if (o_.imager && resend::save_moves_end(info0.end_pos, E, false)) {
        c.ops[c.n_ops++] = {kStSnapEnd, S->h, E, 0};
        S->end_lo = S->lo, S->end_clo = S->clo, S->end_w = S->w, S->end_dec_lo = S->dec_lo;
      }
      if (unres && !unres_first) c.ops[c.n_ops++] = {kStUnreserve, 0, S->slot, 0};
      if (c.n_ops > 0) {
        issue(c);
        if (unres) digest("unreserve");
      }
    }
    if (S) S->t_fin = now_s();  // its idle age counts from here
    if (S) split_note(S->h, f.t_start);  // its split and its copy are commands of their own, between runs (split_tick)
    const model::Model::StateInfo si = S ? m_.state_info(S->h) : model::Model::StateInfo{};
    const DecodeEnd* de = &f.de;
    if (de->copy_proposals > 0) {  // copy drafting's learner: what the request's proposals came to (rank 0's counts; every rank learns the same)
      copy_proposals_total_ += (uint64_t)de->copy_proposals, copy_scored_total_ += (uint64_t)de->copy_scored;
      copy_first_right_total_ += (uint64_t)de->copy_first_right, copy_rows_verified_total_ += (uint64_t)de->copy_rows_verified;
      copy_rows_accepted_total_ += (uint64_t)de->copy_rows_accepted;
      if (de->copy_scored >= 16 && 2 * de->copy_first_right < de->copy_scored) ++copy_failing_total_;
      std::copy(de->copy_chance, de->copy_chance + 4, copy_chance_);
    }
    if (de->vsteps) {  // every request that verified drafts: one line, read by the benches (bench/steps.py, editbench.py)
      char h67[48] = "";  // only with a longer block, so the default log line is as before
      if (dspark::draft_rows() > dspark::kDraftModel)
        std::snprintf(h67, sizeof h67, " 6..7: %d %d;", de->rows_hist[6], de->rows_hist[7]);
      char rec[96] = "";
      if (de->pat_steps) std::snprintf(rec, sizeof rec, " record drafts in %d steps, %d of %d held;", de->pat_steps, de->pat_held, de->pat_rows);
      char pr[224] = "";  // a sampled request without a client seed: the copied rows verified past a run's first reject, then the long steps'
      if (h.temperature > 0 && !(h.flags & fe::kFlagSeed)) {
        const int pn = std::snprintf(pr, sizeof pr, ", copied rows past the first reject %d of %d (sampled)", de->copy_rows_past_reject, de->copy_rows_verified);
        model::copy::long_line(pr + pn, sizeof pr - pn, de->copy_long, de->vsteps + de->verified);
      }
      std::printf("serve: req %llu drafts: %d verify steps, %.2f drafts verified and %.2f accepted per step, "
                  "steps verifying 0..5: %d %d %d %d %d %d;%s%s gate %.3f (%.3f-%.3f)%s; GPU ms by rows:",
                  (unsigned long long)h.req_id, de->vsteps, (double)de->verified / de->vsteps,
                  (double)de->accepted / de->vsteps, de->rows_hist[0], de->rows_hist[1], de->rows_hist[2],
                  de->rows_hist[3], de->rows_hist[4], de->rows_hist[5], h67, rec, de->gate_sum / std::max(1, de->gate_n),
                  de->gate_min, de->gate_max, pr);
      for (int r = 1; r < model::copy::kSoloLong; ++r)
        if (de->gpu_n[r]) std::printf(" %d: %.2f (%d)", r, de->gpu_ms[r] / de->gpu_n[r], de->gpu_n[r]);
      std::printf("\n");
    }
    if (f.texts_placed || f.texts_dropped)
      std::printf("serve: req %llu texts written ahead: %d placed, %d voided, %d used up, %d dropped; steps with their words, by rows (held of words) %s\n", (unsigned long long)h.req_id, f.texts_placed,
                  f.de.text.voided, f.de.text.used_up, f.texts_dropped, f.de.text.line().c_str());
    // the decode's time: from the first token to its DONE (sent inside the batch when it ended there), less the time paused and resuming
    const double t_dec = f.t_first > 0 ? std::max(0.0, (f.done_sent && f.t_done > 0 ? f.t_done : t_end) - f.t_first - f.paused_s - f.resume_s) : 0;
    char gp[48] = "";  // its longest time without a token (the turn rule's bound is held when it stays under it)
    if (f.gap_max > 0) std::snprintf(gp, sizeof gp, "; longest gap %.2f s", f.gap_max / 1e3);
    char sl[128] = "";  // (a request waits a moment in the turns between its first token and its decode)
    if (f.slices > 1 || f.paused_s >= 0.005 || f.batched || f.kept_runs)
      std::snprintf(sl, sizeof sl, "; %d slices, paused %.2f s, resumes %.1f ms, %d tokens in batches, %d runs from kept rows", f.slices,
                    f.paused_s, 1e3 * f.resume_s, f.batched, f.kept_runs);
    std::printf("serve: req %llu session %016llx: prompt %u, reused %d (%s), prefill %.1f ms (%.0f tok/s), %zu tokens "
                "in %.1f ms (%.1f tok/s), %s; store %.1f MiB; session %d positions, %.1f MiB, %zu window snapshots%s%s\n",
                (unsigned long long)h.req_id, (unsigned long long)h.session_id, h.n_prompt, f.q, how_of(f.pl),
                1e3 * (f.t_first > 0 ? f.t_first - f.t_start : 0.0),
                (h.n_prompt - f.q) / std::max(1e-9, f.t_first - f.t_start), f.out.size(), 1e3 * t_dec,
                f.decoded / std::max(1e-9, t_dec),
                refusal::reason_name(why),
                m_.state_bytes() / 1048576.0, S ? (int)S->hist.size() : 0, si.bytes / 1048576.0, si.snaps.size(), sl, gp);
    if (const uint64_t w = m_.whole_rows(); w != whole_said_) {  // of every request since the last such line
      std::printf("serve: %llu rows sampled from the whole vocabulary (%llu since the start): their top-p, top-k or top logprobs reached past the candidates\n",
                  (unsigned long long)(w - whole_said_), (unsigned long long)w);
      whole_said_ = w;
    }
    const Turn& u = f.tu;
    if (g_log_detail)
      std::printf("serve: req %llu turn: %sstate ops %.1f ms (GPU %.1f), %d chunks: layers 0-19 %.1f ms, replay %.1f ms, "
                "head %.1f ms, draft windows %.1f ms, rows %.1f ms; first token to decode %.1f ms, first decode step "
                "%.1f ms\n",
                (unsigned long long)h.req_id, u.group ? ("one pass of " + std::to_string(u.group) + " prompts: ").c_str() : "", u.ops_ms, u.ops_gpu_ms, u.chunks, u.pf.encoder, u.pf.ced, u.pf.head, u.pf.draft,
                u.rows_ms, u.tail_ms, u.dec1_ms);
    if (g_log_detail && u.jn_on)
      std::printf("serve: req %llu joins: %d chunks: attention %.1f ms, MoE %.1f ms, FFN gather %.1f ms (%d pairs), floor %.3f ms a pair\n",
                  (unsigned long long)h.req_id, u.jn_chunks, u.jn.attn, u.jn.moe, u.jn.ffn, u.jn_pairs,
                  u.jn.pair / std::max(1, u.jn_chunks));
    if (g_log_detail) {  // the chunk pool: the conversations no line holds, and what the lines hold and have reserved
      const model::Model::StoreChunks c = m_.state_chunks();
      int lines = 0;
      for (int t = 0; t < (int)slot_.size(); ++t) lines += m_.slot_committed(t);
      std::printf("serve: req %llu pool: %llu chunk numbers; stored sessions hold %llu (%.1f MiB), the lines %d with their "
                  "reservations, %d free and unreserved\n",
                  (unsigned long long)h.req_id, (unsigned long long)c.total, (unsigned long long)c.mapped,
                  c.live_bytes / 1048576.0, lines, m_.slot_uncommitted());
    }
    if (!S) release(h.session_id);
    for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
      if (it->h.session_id == h.session_id) ready_.push_back(std::move(*it)), it = held_.erase(it);
      else ++it;
    evict(h.session_id);
    if (idsmem::trim_due(false, true)) {  // the cap also holds under steady traffic: this request sends out what it brought in, in at most two files, plus one budget's worth
      const Session* own = find_at(h.session_id, f.fac);
      const Session* base = h.base_session_id ? find_at(h.base_session_id, f.fac) : nullptr;
      const uint64_t ob = own ? idsmem::held_bytes(own->hist) : 0, bb = base ? idsmem::held_bytes(base->hist) : 0;
      ids_to_files(idsmem::kEndBudget, h.session_id, idsmem::kEndFiles, idsmem::end_need(ob, bb), idsmem::end_files(ob, bb));
    }
  }

  Session* find(uint64_t id) {
    const auto it = sess_.find(id);
    return it == sess_.end() ? nullptr : &it->second;
  }

  // ---- the factor in every match key. A conversation's state is held at one factor under the front-end's session id
  // (the primary) and at other factors under keys of its own (alt_: (id, factor) -> key, `owner` set). Requests and fork
  // bases are looked up at the request's factor only, so a state of another factor is never reused; a request at
  // another factor starts a new session (cold) and leaves the old one intact for its siblings.
  // The session of conversation `id` at `factor`, primary or alternate; *key: the entry's key in sess_ (set when found).
  Session* find_at(uint64_t id, int factor, uint64_t* key = nullptr) {
    if (!id) return nullptr;
    const auto it = sess_.find(id);
    if (it != sess_.end() && it->second.owner == 0 && it->second.factor == factor) {  // a primary, never an alternate's key
      if (key) *key = id;
      return &it->second;
    }
    const auto a = alt_.find({id, factor});
    if (a == alt_.end()) return nullptr;
    const auto j = sess_.find(a->second);
    if (j == sess_.end() || j->second.owner != id || j->second.factor != factor) {  // evicted or freed meanwhile
      alt_.erase(a);
      return nullptr;
    }
    if (key) *key = a->second;
    return &j->second;
  }
  // The key a request's base is known by for the pins and holds (the base at the request's factor; its id when none)
  uint64_t bk(const fe::SubmitHeader& h, int factor) {
    uint64_t k = h.base_session_id;
    if (k) find_at(k, factor, &k);
    return k;
  }
  uint64_t bkr(const Request& rq) { return bk(rq.h, factor_for((int64_t)rq.prompt.size())); }
  uint64_t bkf(const Flight& f) { return bk(f.rq.h, f.fac); }
  // Positions a request at `factor` can hold: its window, and never more than the engine's context
  int cap_of(int factor) const { return std::min(window_of(factor), ctx_limit()); }
  // The context this server serves now: --max-ctx with Extend context on, else at most the base factor's window
  int ctx_limit() const { return extend_ ? o_.max_ctx : std::min(o_.max_ctx, window_of(kBaseFactor)); }

  // The primary of conversation id leaves the id: it becomes an alternate under a key of its own (the node moves, so
  // pointers to it stay valid), its slot's owner key follows. The id is then free for a session of another factor.
  void demote(uint64_t id, int to = 0) {
    auto node = sess_.extract(id);
    if (node.empty()) return;
    uint64_t k;
    do k = (1ull << 63) | ++alt_next_;
    while (sess_.count(k));
    Session& x = node.mapped();
    x.owner = id;
    if (x.slot >= 0) slot_[x.slot] = k;
    alt_[{id, x.factor}] = k;
    node.key() = k;
    ++sess_gen_;
    Session& y = sess_.insert(std::move(node)).position->second;
    // the conversation goes on at a larger factor (to): the copy it leaves is only for siblings under its window, so with
    // a disk tier it leaves the pool at once (every piece written, its numbers given back) and comes back if one asks
    if (y.factor < to && m_.state_disk_capacity() > 0 && y.len() > 0) {
      if (y.slot >= 0) persist_slot(y.slot, true);
      std::printf("serve: conversation %016llx goes on past its factor-%d window: that copy (%zu positions) to the disk tier\n",
                  (unsigned long long)id, y.factor, y.len());
      state({{kStSpill, y.h, 0, 0}});
      forget_evicted();
    }
  }
  // The session a request of conversation id runs in at `factor`, as its primary: the primary if it is at that factor,
  // else the alternate at it (the two trade places), else none (the primary of another factor becomes an alternate; the
  // caller makes the new one). Only for a request that is about to run: no other request of the id is in flight.
  Session* acquire(uint64_t id, int factor) {
    uint64_t k = 0;
    Session* x = find_at(id, factor, &k);
    if (x && k == id) return x;
    demote(id, factor);
    if (!x) return nullptr;
    auto node = sess_.extract(k);
    alt_.erase({id, factor});
    node.mapped().owner = 0;
    if (node.mapped().slot >= 0) slot_[node.mapped().slot] = id;
    node.key() = id;
    ++sess_gen_;
    return &sess_.insert(std::move(node)).position->second;
  }
  // ---- the windows of factors 32 and 64 (Model::window_open): made out of the pool when a request first needs one,
  // freed when none has for --window-idle-s. A command like any other: every rank makes or frees the same.
  enum { kWinReady, kWinWait, kWinRefuse, kWinNoRoom };
  static int win_level(int factor) { return factor == 32 ? 1 : 2; }
  // The factors of the requests the server has in its hands but in no queue (being started, or taken out of the turns for
  // the run being built): a bit per win_level. Their windows are not closed for want of memory.
  struct FacBusy {
    unsigned& m;
    const unsigned old;
    explicit FacBusy(unsigned& x) : m(x), old(x) {}
    void add(int factor) {
      if (factor > kBaseFactor) m |= 1u << win_level(factor);
    }
    ~FacBusy() { m = old; }
  };
  unsigned fac_busy_ = 0;
  double ext_since_ = 0, ext_end_last_ = 0;  // when the standstill began; when a request was last parked for it
  int ext_last_ = 0;                         // flights of the last pass that waited for an extension
  uint64_t park_total_ = 0, park_return_total_ = 0;  // requests parked on the SSD, and parked ones that went on from it (STATS)
  bool ext_noted_ = false;
  int ext_stall_ = 0;  // passes in a row in which every flight waited for an extension (run)
  // Whether a request of `factor` exists anywhere: its window is needed
  bool factor_in_use(int factor) const {
    if (fac_busy_ & (1u << win_level(factor))) return true;
    for (const Flight& f : rot_)
      if (f.fac == factor) return true;
    for (const auto& L : pfq_)
      if (L->f.fac == factor) return true;
    for (const std::deque<Request>* d : {&wait_, &held_, &ready_})
      for (const Request& r : *d)
        if (factor_for((int64_t)r.len()) == factor) return true;
    return false;
  }
  // The pool's tenants change size through one queue
  // (tenant_lend): a goal is asked at a run boundary (kCmdLend)
  // and the change finished when every rank's body has. The
  // Engram cache's goal is the setting, or lower while it gave
  // way; test tenant 15 has CONFIG's test_tenant_groups. A
  // refused size is asked again after five minutes or when the
  // setting changes, one with runners in the way in a second.
  // What the pool is owed is settled here too, whatever the
  // cache
  // does: while a change is in flight no window command and no settle runs (the window waits, ensure_window).
  // The tenant whose change the server would begin at time t (-1: none): the first in the queue's order (the Engram cache, the prefill loan,
  // tenant 15) whose size is not its goal, not backed off and, for a grow, with room (lendpace::next_change). A grow with no room is passed
  // over: the next tenant's change is looked at (the loan's give-back may be what makes the room), and no run is paused for it.
  int lend_begin_id(double t) {
    grow_short_ = false;
    short_media_ = short_work_ = false;
    if (!m_.engram_lend_enabled() && !m_.tenant_other_enabled()) return -1;
    const int64_t cur = m_.engram_lend_enabled() ? (int64_t)m_.engram_lend_info().mib : engram_goal_mib_;
    lendpace::Want w[5];
    w[0].id = model::lend::kTenantEngram;
    w[0].wanted = cur != engram_goal_mib_ && t >= engram_next_ && !engram_backoff_.blocked((uint64_t)engram_goal_mib_, t, engram_gen_);
    w[0].grow = engram_goal_mib_ > cur;
    loan_policy(t);
    w[1].id = model::lend::kTenantPrefill;
    // a take begins only with no request in flight (it never ends a decoding run: rows_loan.h); a return a consumer asked for begins at once
    w[1].wanted = loan_enabled() && loan_goal_ >= 0 && (loan_goal_ == 1) != loan_held() && (loan_goal_ == 1 || !loan_in_use()) && t >= loan_next_ &&
                  (loan_goal_ != 1 || (flying_.empty() && rot_.empty() && pfq_.empty())) &&
                  !loan_backoff_.blocked(loan_goal_ ? (uint64_t)loan_mib_ : 0, t, loan_gen_);
    w[1].grow = loan_goal_ == 1;
    w[2].id = 15;
    w[2].wanted = tenant_goal_mib_ >= 0 && tenant_size_mib(15) != tenant_goal_mib_ && t >= tenant_next_ &&
                  !tenant_backoff_.blocked((uint64_t)tenant_goal_mib_, t, tenant_gen_);
    w[2].grow = w[2].wanted && tenant_goal_mib_ > tenant_size_mib(15);
    // image staging (tenant 2): toward what the leases want (lease_tick); a grow without room is passed over and asked again in a second
    // (never backed off for minutes: requests wait on it)
    const int64_t media_cur = tenant_size_mib(model::lend::kTenantMedia);
    w[3].id = model::lend::kTenantMedia;
    w[3].wanted = o_.leases && media_goal_mib_ != media_cur && lendpace::image_may_ask(t, media_next_, media_fence_);
    w[3].grow = w[3].wanted && media_goal_mib_ > media_cur;
    const int64_t work_cur = tenant_size_mib(model::lend::kTenantWork);
    w[4].id = model::lend::kTenantWork;
    w[4].wanted = o_.leases && work_goal_mib_ >= 0 && work_goal_mib_ != work_cur && lendpace::image_may_ask(t, work_next_, work_fence_);
    w[4].grow = w[4].wanted && work_goal_mib_ > work_cur;
    const int64_t goals[5] = {engram_goal_mib_, loan_mib_, tenant_goal_mib_, media_goal_mib_, work_goal_mib_};
    for (int i = 0; i < 5; ++i)
      if (w[i].wanted && w[i].grow) {
        w[i].has_room = change_has_room(w[i].id, goals[i], t) ||
                        ((w[i].id == model::lend::kTenantMedia || w[i].id == model::lend::kTenantWork) && room_nums_[w[i].id & 15]);
        grow_short_ = grow_short_ || !w[i].has_room;
        if (!w[i].has_room && w[i].id == model::lend::kTenantMedia) short_media_ = true;
        if (!w[i].has_room && w[i].id == model::lend::kTenantWork) short_work_ = true;
      }
    if (grow_short_ && !grow_said_) {
      grow_said_ = true, grow_wait_t0_ = t;
      std::printf("serve: a change of the pool's memory waits for room in the pool: have %lld of %lld numbers; the imager is making it\n", (long long)room_have_, (long long)room_need_);
    } else if (!grow_short_ && grow_said_) {
      grow_said_ = false;
      std::printf("serve: the change's room is made (%.1f s); it is asked for now\n", t - grow_wait_t0_);
    }
    return lendpace::next_change(w, 5);
  }
  // Whether a grow of tenant `id` to `mib` MiB has room for its
  // next command: no quarter number sits in the cut, and the
  // pool has the numbers, counted as give_back counts them.
  bool change_has_room(int id, int64_t mib, double t) {
    if (t < room_at_[id & 15]) return room_ok_[id & 15];
    bool ok = true;
    const int g = m_.tenant_step_groups(id, mib);
    room_nums_[id & 15] = true;
    if (g > 0) {
      const model::Model::TakeRoom tr = m_.take_room(g);
      const int64_t have = pool_have_for(-1, {}, 0, 0, m_.slot_spare());
      ok = !tr.fixed && have >= tr.removed;
      room_have_ = have, room_need_ = tr.removed;
      room_nums_[id & 15] = have >= tr.removed;
    }
    room_at_[id & 15] = t + 0.25, room_ok_[id & 15] = ok;
    return ok;
  }
  // ---- the split (--kv-split cache; split_pace.h; docs/engine.md) ----
  // A conversation whose request ended is split by commands of its own between runs, and comes back by commands of its own before
  // anything reads or writes it. The list holds store handles: a conversation leaves it when a request names it, or when a command
  // split all it could.
  std::vector<int> split_pending_;
  double split_retry_ = 0;
  bool split_waits_ = false;       // the last split command left pieces whole for want of a number
  double split_start_ = now_s();   // the server's start
  splitpace::Marks split_marks_;   // the spare numbers' marks and the ages (init_split_marks)
  splitpace::Level split_level_;   // the last pass's level (STATS)
  uint64_t l2_dropped_total_ = 0;
  std::deque<std::pair<double, int>> demoted_;  // (time, pieces) of the commands of the last 10 s: the demotion rate (STATS)
  uint64_t lend_busy_total_ = 0;   // window and tenant changes that answered busy (STATS)
  int busy_count_ = 0;             // busy answers of a change in a row: the next ask waits lendpace::busy_delay(busy_count_)
  double room_at_[16] = {};        // change_has_room's answer by tenant, and until when it is kept
  bool room_ok_[16] = {};
  bool grow_short_ = false;        // the last lend_begin_id passed over a wanted grow for want of room (a waiter for the imager: splitpace::pool_waiter)
  bool short_media_ = false, short_work_ = false;
  double media_reclaim_at_ = 0, work_reclaim_at_ = 0;
  bool room_nums_[16] = {};
  double reclaim_since_ = 0;
  int media_fails_ = 0, work_fails_ = 0;
  double img_admit_at_ = 0;
  bool grow_said_ = false;         // the line "waits for room" was printed and its end not yet
  int64_t room_have_ = 0, room_need_ = 0;
  double grow_wait_t0_ = 0;
  double change_since_ = 0;        // when a wanted change was first not landed (STATS change_wait_ms; 0: none wanted)
  int64_t test_loan_gate_ = 0;     // a test build's CONFIG test_loan_gate (0 the build's rule, 1 the loan is not asked for, 2 the old gate)
  // copy drafting's learner (STATS): proposals made and scored, the first token right, rows verified and accepted, requests whose copies
  // failed, and the shared first-token chance by bucket (1/65535) as the last finished request's last step showed it
  uint64_t copy_proposals_total_ = 0, copy_scored_total_ = 0, copy_first_right_total_ = 0, copy_rows_verified_total_ = 0;
  uint64_t copy_rows_accepted_total_ = 0, copy_failing_total_ = 0;
  uint32_t copy_chance_[4] = {};
  bool join_incomplete_ = false;  // unspill's join left a list entry below `upto` a slot: the request waits as the units of its read
  int fork_base_ = -1;  // a fork's base, put back on the pending list when the fork's setup is done
  // copy drafting with DSGB10_COPY_DELTA (pmirror.h): rank 0's records of the slots' mirrors (every rank keeps the same from the
  // commands), the images of the prompt each slot's mirror was last set with, the sets' counter, the variable's mode
  pmirror::Book pm_;
  std::vector<std::vector<pmirror::Span>> pm_img_;
  uint64_t pm_gen_ = 0;
  int pm_mode_ = 0;
  il::JoinCost jc_;                // the per-piece times of a return: taken back, exchanged, read from the SSD (interleave.h)
  JoinAsk join_ask(uint64_t sid, int fac, uint64_t base, int need, const PromptRef& pr) {
    JoinAsk a;
    uint64_t id = sid;
    Session* x = find_at(sid, fac, &id);
    if (!x && base) id = base, x = find_at(base, fac, &id);
    if (!x) return a;
    const RestoreAsk ra = restore_ask(sid, base, need, pr);
    if (!ra.found || ra.src_id != id) return a;
    a.found = true, a.h = x->h, a.key = id, a.upto = ra.upto, a.disk = ra.on_disk;
    m_.state_join_plan(x->h, ra.upto, &a.back, &a.exch);
    if (o_.imager) a.disk = std::max(0, a.disk - a.back);  // the ghosts are in `back` (taken back), not read from the SSD
    a.est_ms = jc_.est_ms(a.back, a.exch, a.disk);  // the pieces on the SSD are in the estimate, and units of the return like the rest (join_unit)
    return a;
  }
  // a request's join is in flight: no other request is admitted, no tenant change, settle or split command runs until it ends
  bool join_active() const {
    for (const auto& L : pfq_)
      if (L->joining && L->jw.live) return true;  // true only from a unit that made progress to the next
    return false;
  }
  // Conversation h is being brought back in units: its pieces stay as they are until then
  bool joins(int h) const {
    for (const auto& L : pfq_)
      if (L->joining && L->ja.h == h) return true;
    return false;
  }
  // Every piece of x has its copy or one on its way: a later piece, or one whose copy fails, counts from now
  void none_bare(Session& x) { x.bare_since = m_.image_pending() == 0 ? 0 : now_s(); }
  // since: no later than the first of its new pieces
  void split_note(int h, double since = now_s()) {
    uint64_t key = 0;
    Session* x = h > 0 ? session_of(h, &key) : nullptr;
    if (x && in_flight(key, *x)) return;  // a request holds it: finish() notes it again
    if (x && x->bare_since <= 0 && m_.image_todo(h) > 0) x->bare_since = since;
    if (x) copies_.rests(x->bare_since);
    if (!(o_.kv_split || o_.imager) || h <= 0 || std::find(split_pending_.begin(), split_pending_.end(), h) != split_pending_.end()) return;
    split_pending_.push_back(h);
  }
  void split_forget(int h) {
    split_pending_.erase(std::remove(split_pending_.begin(), split_pending_.end(), h), split_pending_.end());
  }
  // The session with store handle h and its key; a handle that
  // is not positive is looked up by the walk.
  Session* session_of(int h, uint64_t* key) {
    if (h > 0) {
      if (h_gen_ != sess_gen_ || h_key_.size() != sess_.size()) {  // handles start at 1: every session is in the index
        h_key_.clear();
        for (const auto& [k, x] : sess_)
          if (x.h > 0) h_key_.emplace(x.h, k);
        h_gen_ = sess_gen_;
      }
      const auto it = h_key_.find(h);
      if (it != h_key_.end()) {
        const auto s = sess_.find(it->second);
        if (s != sess_.end() && s->second.h == h) return *key = s->first, &s->second;
      }
      return nullptr;
    }
    for (auto& [k, x] : sess_)
      if (x.h == h) return *key = k, &x;
    return nullptr;
  }
  std::unordered_map<int, uint64_t> h_key_;
  uint64_t h_gen_ = 0;
  // The marks: --kv-split-high (default the room `off` keeps between requests, in numbers) and --kv-split-low (default half of it).
  void init_split_marks(int64_t room_numbers) {
    split_marks_.high = o_.kv_split_high > 0 ? o_.kv_split_high : room_numbers;
    split_marks_.low = o_.kv_split_low > 0 ? std::min(o_.kv_split_low, split_marks_.high) : split_marks_.high / 2;
    split_marks_.after_s = o_.kv_split_after_s, split_marks_.pass_ms = o_.kv_split_pass_ms;
  }
  // The pass: at the top of the loop, between decoding runs and never inside one. While the pool's pressure and the candidate's idle age
  // say so (split_pace.h): the least recently used listed conversation no request uses is demoted by one command (at most
  // --kv-split-budget pieces), or, under the low mark, the least recently used conversation holding quarter slots is given back to the
  // SSD (the slots have their images: no write). It goes on until the rule says nothing, a deferral holds the list, or the pass's time is
  // used. A conversation a request runs on leaves the list: finish() puts it back.
  void split_tick() {
    if (o_.imager) return imager_tick();
    if (!o_.kv_split || join_active()) return;
    const splitpace::Mode mode = (splitpace::Mode)o_.kv_split_mode;
    const bool flights = !flying_.empty() || !rot_.empty() || !pfq_.empty();
    splitpace::Level lv = splitpace::level(mode, m_.slot_spare(), split_marks_, flights);
    split_level_ = lv;
    if (lv.level == 0 || (lv.level == 1 && split_pending_.empty())) return;
    const double t0 = now_s();
    while (true) {
      const int64_t spare = m_.slot_spare();
      lv = splitpace::level(mode, spare, split_marks_, flights);
      split_level_ = lv;
      if (lv.level == 0) return;
      // the candidate for a demotion: the list's least recently used conversation no request is in flight on
      std::vector<splitpace::Cand> cands;
      for (size_t i = 0; i < split_pending_.size();) {
        uint64_t key = 0;
        Session* x = session_of(split_pending_[i], &key);
        if (!x || in_flight(key, *x)) {
          split_pending_.erase(split_pending_.begin() + i);
          continue;
        }
        cands.push_back({x->h, x->used, false});
        ++i;
      }
      const int h = splitpace::pick(cands);
      uint64_t key = 0;
      Session* x = h >= 0 ? session_of(h, &key) : nullptr;
      const double idle = x ? now_s() - std::max(x->t_fin, split_start_) : -1;  // a conversation no request finished since the start counts from the start
      int h2 = -1;  // the level 2 victim: the least recently used conversation holding quarter slots that no request uses
      if (lv.level == 2) {
        uint64_t u2 = 0;
        for (auto& [k, y] : sess_)
          if (!in_flight(k, y) && (h2 < 0 || y.used < u2) && m_.state_info(y.h).slots > 0) h2 = y.h, u2 = y.used;
      }
      const double t = now_s();
      const bool hold = splitpace::held(split_waits_, split_waits_ && m_.split_can_open(), t, split_retry_);
      const splitpace::Act act = splitpace::next(lv, h2 >= 0, idle, hold);
      if (act == splitpace::Act::kNothing) return;
      if (act == splitpace::Act::kDropL2) {
        drop_l2(h2, spare);
      } else {
        const int budget = std::max(1, o_.kv_split_budget);
        const model::Model::SplitStats a = m_.split_stats();
        const bool could_open = m_.split_can_open();
        {  // a command of its own: every session a request is in flight on is named live, or nothing is sent now
          Cmd c{};
          c.op = kCmdState;
          c.n_ops = 1;
          c.ops[0] = {kStSplit, h, budget, 0};
          if (!issue(c, true)) {
            split_retry_ = t + 5;
            return;
          }
          digest("state");
        }
        const model::Model::SplitStats b = m_.split_stats();
        const int now_split = (int)(b.split_pieces - a.split_pieces), deferred = (int)(b.split_deferred - a.split_deferred);
        if (now_split > 0) note_demoted(t, now_split);
        if (now_split > 0 || deferred > 0)
          std::printf("serve: session %016llx split: %d pieces%s; %llu quarter slots in %llu numbers, %llu ghosts (level %d, pressure %.2f, idle %.0f s of %.0f s)\n",
                      (unsigned long long)key, now_split,
                      deferred ? (", " + std::to_string(deferred) + " left whole for want of a quarter number").c_str() : "",
                      (unsigned long long)b.quarter_slots, (unsigned long long)b.quarter_numbers, (unsigned long long)b.ghost_numbers, lv.level,
                      lv.pressure, idle, lv.age_s);
        const splitpace::Outcome o = splitpace::after(now_split, budget, deferred, t);
        if (o.done) split_pending_.erase(std::remove(split_pending_.begin(), split_pending_.end(), h), split_pending_.end());
        else split_retry_ = o.retry_at;
        // a command that deferred pieces waits for a number to open; one sent with a number open that split nothing waits the plain retry
        split_waits_ = deferred > 0 && !(could_open && now_split == 0);
      }
      if (!splitpace::go_on(1e3 * (now_s() - t0), lv.pass_ms)) return;
    }
  }
  // ---- the imager: conversations are imaged to each Spark's SSD as quarters and then marked, never in the way of a request.
  // Nothing between a prompt's chunks, at an admission, in finish() or in persist_slot: an idle command when nothing is in flight, queued,
  // waiting or arriving; inside a decoding run, rides (a bit of the step's control word, one host all-gather, the store's bookkeeping between two steps).
  // Work to do: a conversation with pieces that have no image, or image commands not settled yet (a settle marks).
  // A conversation is imaged once it has been idle for --kv-split-after-s (default 0, every mode); a request waiting for clean blocks
  // does not wait for the age.
  bool imager_aged(const Session& x) const {
    return splitpace::pool_waiter(!wait_.empty(), pool_waits_, pf_waits_, grow_short_) || o_.kv_split_after_s <= 0 || now_s() - std::max(x.t_fin, split_start_) >= o_.kv_split_after_s;
  }
  bool imager_work() {
    if (m_.image_pending() > 0) return true;
    for (const int h : split_pending_) {
      uint64_t key = 0;
      const Session* x = session_of(h, &key);
      if (x && !in_flight(key, *x) && imager_aged(*x) && m_.image_todo(h) > 0) return true;
    }
    return false;
  }
  // Whether copies are made to free numbers
  bool copy_room() const { return copies_.room || splitpace::pool_waiter(!wait_.empty(), pool_waits_, pf_waits_, grow_short_); }
  // The conversations at rest without a copy, in the order they are copied. aged: only those past the age. One leaves the list only
  // when it is gone, or when every piece it holds has its copy and none is on its way
  std::vector<splitpace::Bare> bare(bool aged) {
    std::vector<splitpace::Bare> v;
    const double t = now_s();
    for (size_t i = 0; i < split_pending_.size();) {
      uint64_t key = 0;
      Session* x = session_of(split_pending_[i], &key);
      const int units = x ? m_.image_todo(x->h) : 0;
      if (!x || (units == 0 && m_.image_pending() == 0)) {
        if (x && !in_flight(key, *x)) none_bare(*x);
        split_pending_.erase(split_pending_.begin() + i);
        continue;
      }
      ++i;
      if (units == 0 && !in_flight(key, *x)) none_bare(*x);
      if (units == 0 || in_flight(key, *x) || joins(x->h) || (aged ? !copies_.aged(x->bare_since, t) : !imager_aged(*x))) continue;
      v.push_back({x->h, units, x->bare_since, x->used, x->slot < 0});
    }
    const bool room = copy_room();
    std::sort(v.begin(), v.end(), [&](const splitpace::Bare& a, const splitpace::Bare& b) { return splitpace::copy_before(a, b, room); });
    return v;
  }
  // the sessions a request is in flight on, for a ride's `live` (false: they do not all fit in the list)
  bool imager_live(int32_t* live) const {
    int n = 0;
    for (const auto& [k, x] : sess_) {
      if (!in_flight(k, x)) continue;
      if (n >= model::kMaxSlots) return false;
      live[n++] = x.h;
    }
    return true;
  }
  // The idle pass: at the top of the loop, with nothing in flight, queued, waiting or arriving (splitpace::idle_ok, asked before each command),
  // ride commands back to back (--kv-split-budget pieces each) for at most 250 ms. Between a prompt's chunks, at an admission, in finish() and in
  // persist_slot it returns at once.
  // At the top of the loop while others compute: one rest_copy when a copy is due.
  void imager_tick(bool quiet = false) {
    if (rot_.empty()) stalled_ = false, pool_waits_ = 0;  // nothing in the rotation: no stall, no flight waits for the pool
    if (pfq_.empty()) pf_waits_ = false;
    {  // one line per request that waits at its start while nothing in flight can step; the stall line keeps its text and its own flag
      const bool aw = splitpace::all_wait(!rot_.empty(), stalled_, !pfq_.empty(), pf_computing(), pf_waits_);
      if (aw && pf_waits_ && !pfq_.empty() && !join_active() && pf_wait_noted_ != pfq_.front()->f.rq.h.req_id) {
        pf_wait_noted_ = pfq_.front()->f.rq.h.req_id;
        size_t convs = 0;
        for (const int h : split_pending_) convs += m_.image_todo(h) > 0;
        if (imager_work())
          std::printf("serve: req %llu waits at its start for the pool and nothing in flight can step (%zu paused, %zu waiting for a slot): the imager makes room (%llu image jobs queued, %zu conversations to image)\n",
                      (unsigned long long)pf_wait_noted_, rot_.size(), wait_.size(), (unsigned long long)m_.image_pending(), convs);
        else
          std::printf("serve: req %llu waits at its start for the pool and nothing in flight can step (%zu paused, %zu waiting for a slot): nothing can be imaged: it waits for a request to end\n",
                      (unsigned long long)pf_wait_noted_, rot_.size(), wait_.size());
      }
    }
    if (!stalled_) stall_noted_ = false;
    if (!quiet && o_.imager && copies_.gap(now_s(), !rot_.empty() && !stalled_)) rest_copy();
    if (join_active() || !imager_work()) {
      if (stalled_ && !stall_noted_ && !join_active()) {
        stall_noted_ = true;
        std::printf("serve: every request in flight waits for the pool (%zu paused, %zu waiting for a slot): nothing can be imaged: they wait for a request to end\n", rot_.size(), wait_.size());
      }
      return;
    }
    if (stalled_ && !stall_noted_) {
      stall_noted_ = true;
      size_t convs = 0;
      for (const int h : split_pending_) convs += m_.image_todo(h) > 0;
      std::printf("serve: every request in flight waits for the pool (%zu paused, %zu waiting for a slot): the imager makes room (%llu image jobs queued, %zu conversations to image)\n",
                  rot_.size(), wait_.size(), (unsigned long long)m_.image_pending(), convs);
    }
    const auto idle = [&] {
      if (quiet) {
        splitpace::Quiet q;
        q.flying = !flying_.empty(), q.queued = !pfq_.empty(), q.begun = pf_reading(), q.front_waits_pool = pf_waits_;
        q.encoding = pf_encoding(), q.reader_woke = pf_woke(), q.ready = !ready_.empty(), q.submit = io_.submit_waiting();
        return splitpace::quiet_write(q);
      }
      return splitpace::idle_ok(!flying_.empty(), !rot_.empty(), splitpace::pfq_busy(!pfq_.empty(), pf_reading(), pf_waits_), !ready_.empty(), !wait_.empty(), io_.submit_waiting(), true,
                                splitpace::all_wait(!rot_.empty(), stalled_, !pfq_.empty(), pf_computing(), pf_waits_));
    };
    if (pfq_.empty()) reader_wait_noted_ = false;
    if (splitpace::reader_wait(!rot_.empty(), pf_reading(), !wait_.empty(), true) && !reader_wait_noted_) {  // a prompt read alone: no decoder in the rotation (flying_ holds the prompt itself)
      reader_wait_noted_ = true;  // The rule: nothing between a prompt's chunks. The request waits for the reader's end, said once per reader
      ++reader_waits_total_;
      std::printf("serve: a request waits for unwritten quarters while a prompt is read alone (%llu image jobs queued, %zu conversations to image): it waits for the reader's end\n",
                  (unsigned long long)m_.image_pending(), split_pending_.size());
    }
    const double t0 = now_s();
    while (idle() && imager_work() && !splitpace::writer_yields(m_.tenant_active(), now_s() >= engram_poll_at_, lease_due_now())) {
      const std::vector<splitpace::Bare> todo = bare(false);
      const int h = todo.empty() ? -1 : todo.front().h;
      const model::Model::SplitStats a = m_.split_stats();
      Cmd c{};
      c.op = kCmdState;
      c.n_ops = 1;
      c.ops[0] = {kStRide, h, std::max(1, o_.kv_split_budget), 0};
      if (!imager_live(c.live)) return;
      bcast(ring_, c);
      wd_.started = now_s();  // a ride is watched as a step is: a rank that waits in it for a partner ends with the watchdog's line
      apply_ops(m_, c);
      wd_.started = 0;
      digest("ride");
      const model::Model::SplitStats b = m_.split_stats();
      const int imaged = (int)(b.imaged - a.imaged), marked = (int)(b.split_pieces - a.split_pieces);
      if (imaged > 0 || marked > 0 || h > 0) {
        if (marked > 0) note_demoted(now_s(), marked);
        uint64_t key = 0;
        if (h > 0) session_of(h, &key);
        // the counts are the settle's of the earlier commands; the conversation is the one this command queued
        char q[40] = "none";
        if (h > 0) std::snprintf(q, sizeof q, "%016llx", (unsigned long long)key);
        if (g_log_detail)
          std::printf("serve: split: settled: %d marked, %d imaged (idle); queued %s; %llu ghosts\n", marked, imaged, q, (unsigned long long)b.ghost_numbers);
      }
      if (1e3 * (now_s() - t0) >= (quiet ? 50 : 250)) return;
      if (h < 0 && b.image_pending == a.image_pending && imaged == 0 && marked == 0) {  // a settle that could settle nothing yet: the image streams are still at it
        if (m_.image_pending() == 0) return;
      }
    }
  }
  // Nothing is done for the store in a decoding run (ride_due):
  // a conversation is written when idle, in a gap, or on demand.
  int pool_waits_ = 0;        // flights the last pass of run() put back for the pool
  bool pf_waits_ = false;     // the front of pfq_ has not begun and waits for the pool (splitpace::pf_start_waits)
  uint64_t pf_wait_noted_ = 0;  // the request whose `waits at its start ... nothing in flight can step` line was printed last
  // some queued long prompt is being prefilled: begun, or its return's units are in flight (a command, then the decoders' window)
  // Whether a long prompt computes now (il::reads): a begun reader whose next unit does not wait for pixels or room, or a join whose unit
  // reads. The rules that ask whether anything can move (the standstill, the stalled rotation, the imager's "every request waits") ask it,
  // so a reader that waits does not keep a standstill from being declared
  bool pf_computing() const {
    for (const auto& L : pfq_)
      if (il::reads(L->begun, L->joining && !il::join_waits(L->joining, L->jw), L->begun && L->r.pending >= 0)) return true;
    return false;
  }
  // Whether a begun reader waits for the store's room for its next image's rows (img_grow): someone the standstill's park leaves room for,
  // and a reason for a parked flight to stay parked
  bool pf_room_waits() const {
    for (const auto& L : pfq_)
      if (L->begun && L->r.room && L->r.pending >= 0) return true;
    return false;
  }
  bool pf_reading() const {
    for (const auto& L : pfq_)
      if (L->begun || (L->joining && !il::join_waits(L->joining, L->jw))) return true;  // a join that waits for the pool reads nothing
    return false;
  }
  bool pf_encoding() const {
    for (const auto& L : pfq_)
      if (L->begun && L->r.pending >= 0 && (L->r.enc_wait || L->r.slot_wait)) return true;
    return false;
  }
  bool pf_woke() const {
    for (const auto& L : pfq_)
      if (L->begun && L->r.pending >= 0 && !L->r.enc_wait && !L->r.slot_wait && !pull_waits(*L)) return true;
    return false;
  }
  bool stalled_ = false;      // the rotation cannot move (splitpace::rot_stalled)
  bool stall_noted_ = false;
  uint64_t reader_waits_total_ = 0;
  bool reader_wait_noted_ = false;
  // The copy in a gap: one command, at most the budget's units; counted in STATS. DSGB10_REST_UNITS: docs/options.md.
  int rest_units_budget_ = splitpace::kRestUnits;
  int gap_units_ = splitpace::kRestUnits, beside_units_ = splitpace::kRestUnits;  // the next copy's units, by the last one's time
  uint64_t rest_copies_ = 0, rest_units_ = 0, rest_copy_ns_ = 0, rest_copy_max_ns_ = 0;
  void rest_copy() {
    int& next = m_.vision_busy() || pf_encoding() ? beside_units_ : gap_units_;
    const int budget = std::min(rest_units_budget_, next);
    const double t0 = now_s();
    Cmd c{};
    c.op = kCmdState;
    int left = budget;
    for (const splitpace::Bare& b : bare(!copies_.room)) {
      if (left <= 0 || c.n_ops >= kMaxOps) break;
      c.ops[c.n_ops++] = {kStImage, b.h, left, 0};
      left -= b.units + splitpace::kEndUnits - 1;  // a bookmark is one of b.units
    }
    if (c.n_ops == 0) return (void)(copies_.sampled = 0);
    const uint64_t before = m_.images_made();
    if (!issue(c, true)) return copies_.copied(now_s(), false);  // every request in flight, paused or not, is named live (more than a command can name: none now)
    digest("rest copy");
    const uint64_t units = m_.images_made() - before;
    copies_.copied(now_s(), units > 0);
    if (!units) return;
    const uint64_t ns = (uint64_t)((now_s() - t0) * 1e9);
    next = splitpace::gap_units(budget, (int)units, ns / 1e6);
    ++rest_copies_, rest_units_ += units, rest_copy_ns_ += ns, rest_copy_max_ns_ = std::max(rest_copy_max_ns_, ns);
    if (g_log_detail)
      std::printf("serve: a gap: %llu units of %d conversations at rest written in %.2f ms\n", (unsigned long long)units, c.n_ops, ns / 1e6);
  }
  // A conversation holding quarter slots goes to the SSD: what `evict` does for its victim (a line it holds goes first, then kStSpill).
  void drop_l2(int h, int64_t spare_before) {
    uint64_t key = 0;
    Session* x = session_of(h, &key);
    if (!x) return;
    if (x->slot >= 0) persist_slot(x->slot, true);
    state({{kStSpill, h, 0, 0}});
    split_forget(h);
    forget_evicted();
    ++l2_dropped_total_;
    const int64_t spare = m_.slot_spare();
    std::printf("serve: session %016llx dropped from L2: %lld numbers back (spare %lld, low %lld)\n", (unsigned long long)key,
                (long long)(spare - spare_before), (long long)spare, (long long)split_marks_.low);
  }
  void note_demoted(double t, int n) {
    demoted_.push_back({t, n});
    old_demoted(t);
  }
  void old_demoted(double t) {
    while (!demoted_.empty() && t - demoted_.front().first > 10) demoted_.pop_front();
  }
  // pieces demoted a second over the last 10 s
  uint64_t demote_pps() {
    old_demoted(now_s());
    int n = 0;
    for (const auto& d : demoted_) n += d.second;
    return (uint64_t)(n / 10);
  }
  // The lists of conversation h below `upto` that are still quarter slots (the bookmarks are pf_begin's own call)
  int lists_split(int h, int upto) const {
    int in = 0, disk = 0, sp = 0;
    m_.state_list_numbers(h, upto, &in, &disk, &sp);
    return sp;
  }
  // One unit of a deferred return: after `give_back` says the pieces' numbers are there (as admission counted them: the idle lines'
  // reservations are still reserved until it does), one join command carrying exactly the lists still split below `upto`. 0: every list
  // below `upto` is whole; 1: it made progress; 2: no number yet, or the SSD's pieces do not fit what the pool gives without a running
  // request's line while sessions decode (the request waits for the pool, nothing is cut, the decoders run: il::join_waits); 3: they do not
  // fit and nobody decodes, so they are not units (the request's begin reads them).
  int lists_disk(int h, int upto) const {
    int in = 0, disk = 0, sp = 0;
    m_.state_list_numbers(h, upto, &in, &disk, &sp);
    return disk;
  }
  // `waited_ms`: how long the return has waited for the pool (return_waited_ms); past il::return_wait_over a unit that finds no number
  // ends the units (3) and the request's begin reads the rest
  int join_unit(const JoinAsk& ja, uint64_t req_id, uint64_t sid, uint64_t base, double waited_ms) {
    const int rest = lists_split(ja.h, ja.upto);
    const int disk = lists_disk(ja.h, ja.upto);
    const il::ReturnUnit ru = il::return_unit(disk, rest, o_.kv_join_pieces);
    const bool short_now = join_fault_short(req_id, now_s());  // a test build's fault: the pool gives the return nothing for a while
    const bool over = il::return_wait_over(waited_ms, il_.gap_ms);
    if (ru.read > 0) {  // the pieces on the SSD first, at most J in a command: a read-back of lists below `upto` (the bookmarks are pf_begin's)
      if (short_now || !il::return_fits(il::return_need(disk, o_.kv_join_pieces), return_room(sid, base)))  // asked before every unit: this command's lists
        return il::short_return_waits(decoding_now() > 0) && !over ? 2 : 3;  // beside decoders it waits for the room, within the bound; else its begin reads them
      if (!give_back(ru.read, {}, sid, base, -1, 0, "a conversation read back", false, false)) return over ? 3 : 2;
      const double t0 = now_s();
      state({{kStUnspill, ja.h, (int32_t)ru.read, ja.upto}});  // the count: the lists this command brings, never 0 (0 is no limit)
      m_.drain();
      const int left = lists_disk(ja.h, ja.upto);
      jc_.learn_disk(1e3 * (now_s() - t0), std::max(0, disk - left));
      if (left == 0 && lists_split(ja.h, ja.upto) == 0) return 0;
      return left < disk ? 1 : 2;
    }
    if (rest == 0) {
      std::printf("serve: req %llu: the return of session %016llx to position %d is whole\n", (unsigned long long)req_id, (unsigned long long)ja.key, ja.upto);
      return 0;
    }
    if (short_now || !give_back(std::min(rest, o_.kv_join_pieces), {}, sid, base, -1, 0, "a conversation joined", false)) return over ? 3 : 2;
    const model::Model::SplitStats a = m_.split_stats();
    const double t0 = now_s();
    const int prev = m_.state_info(ja.h).slots;
    state({{kStJoin, ja.h, ja.upto, (int32_t)rest}});  // the count: what admission counted, never 0 (0 is no limit)
    const int cur = m_.state_info(ja.h).slots;
    const model::Model::SplitStats b = m_.split_stats();
    jc_.learn_join(1e3 * (now_s() - t0), (int)(b.revives - a.revives), (int)(b.exchanged - a.exchanged));
    if (lists_split(ja.h, ja.upto) == 0) return 0;
    return cur < prev ? 1 : 2;
  }
  // DSGB10_JOIN_SHORT_MS (test builds, DSGB10_TEST_FAULTS): for that many ms from a return's first unit the pool gives it nothing, as a
  // pool held by running requests does; the request named last is the one it holds (one return at a time). Other builds: never.
  bool join_fault_short(uint64_t req_id, double t) const {
#ifdef DSGB10_TEST_FAULTS
    static const double ms = std::getenv("DSGB10_JOIN_SHORT_MS") ? std::atof(std::getenv("DSGB10_JOIN_SHORT_MS")) : 0.0;
    if (ms <= 0) return false;
    if (join_fault_req_ != req_id) join_fault_req_ = req_id, join_fault_until_ = t + ms / 1e3;
    return t < join_fault_until_;
#else
    (void)req_id, (void)t;
    return false;
#endif
  }
#ifdef DSGB10_TEST_FAULTS
  mutable uint64_t join_fault_req_ = 0;
  mutable double join_fault_until_ = 0;
#endif
  // The conversation's pieces below `upto` that are quarter slots come back whole (kStJoin commands of at most --kv-join-pieces pieces,
  // each checked on the device and agreed by the four ranks), within `budget` numbers in all (restore_budget, read once: each command
  // carries what is left, and none is sent with nothing left: 0 on the wire is no limit; PICO_OLD_RULES sends 0). Before anything reads or
  // writes them: the core's own join inside an operation is a guard that cuts and says so. Returns the quarter slots it still names.
  int join_back(Session& x, int upto, uint64_t key, int64_t budget) {
    const model::Model::SplitStats a = m_.split_stats();
    const double t0 = now_s();
    int prev = m_.state_info(x.h).slots, commands = 0;
    int64_t left = budget;
    for (; commands < 100000 && prev > 0; ++commands) {
      const int64_t count = model::rules::join_command_count(left);
      if (count < 0) break;  // nothing left to take: no command (0 on the wire is no limit)
      state({{kStJoin, x.h, upto, (int32_t)std::min<int64_t>(count, 1 << 30)}});
      const int cur = m_.state_info(x.h).slots;
      left = budget - (int64_t)(m_.split_stats().join_taken - a.join_taken);
      if (cur >= prev) break;  // nothing below `upto`, or no number (join_short): the request is planned from what is whole
      prev = cur;
    }
    const model::Model::SplitStats b = m_.split_stats();
    if (b.joins > a.joins) {
      const double ms = 1e3 * (now_s() - t0);
      const uint64_t pieces = (b.revives - a.revives) + (b.exchanged - a.exchanged);
      jc_.learn_join(ms, (int)(b.revives - a.revives), (int)(b.exchanged - a.exchanged));
      std::printf("serve: session %016llx joined to position %d: %llu pieces back (%llu taken back from their ghosts, %llu exchanged) in %d commands, %.1f ms%s\n",
                  (unsigned long long)key, upto, (unsigned long long)pieces, (unsigned long long)(b.revives - a.revives),
                  (unsigned long long)(b.exchanged - a.exchanged), commands, ms, b.join_short > a.join_short ? "; stopped for want of a number" : "");
    }
    return m_.state_info(x.h).slots;
  }
  // A decoding run asks to pause after its step when a CONFIG is waiting or a tenant's change is due to begin or to be polled
  // (lend_pace.h): the batch of a few long responses is one run for minutes, and the change is a command between runs.
  bool lend_pause_due(double now = -1, lendpace::Why* why = nullptr) {
    lendpace::State st;
    const double t = now < 0 ? now_s() : now;
    st.config_waiting = io_.config_pending();
    st.change_active = m_.tenant_active();
    lease_goals(t);
    const int begin = st.change_active ? -1 : lend_begin_id(t);
    st.begin_wanted = begin >= 0;
    st.admission_due = admission_due();
    if (ride_.limits()) {
      st.limits_due = limits_due(t);
      st.lease_due = !st.change_active && ask_short();
    } else {
      st.lease_due = lease_due_now();
    }
    // the settle lend_tick would run: the same gate and interval (a pause that no tick answers would repeat)
    st.settle_due = (m_.engram_lend_enabled() || m_.tenant_other_enabled()) && m_.window_owed() > 0 && t - win_settled_ >= 5 && m_.window_may_run();
    st.watch_due = memwatch::due(mem_watch_on(), t, watch_at_);
    st.copy_due = copies_.ends_run(t);
    st.now = t, st.poll_at = engram_poll_at_;
    st.ride_asked = ride_.asked, st.answer_waits = ride_.waits();
    st.rides = lendpace::change_due(st) && !st.ride_asked && !st.answer_waits && lend_rides(st.change_active ? m_.tenant_change_id() : begin);
    ride_due_ = lendpace::ride_due(st);
    if (why) *why = lendpace::pause_why(st);
    return lendpace::pause_due(st);
  }
  // A decoding run's bookkeeping on rank 0, once a step: cmd.cpp calls it at the end of the loop's turn, after the next step was queued, so it
  // runs while the device computes that step and not in the token callback (which runs for every row). The STATS frame at its limit and the
  // reasons that pause the run (lend_pause_due); one clock read for both. No exchange between the ranks and nothing for the store or the
  // memory watch is done here.
  // `pausing`: a pause or cancel is already asked. True when it asked for the pause itself (a reason is kept for pause_note). The control word is read when a step's sample kernel runs,
  // so a bit set here, after the step was queued, is read by the step that is running or the next one.
  bool step_hook(uint64_t& word, bool pausing) {
    beside_lines();
    const double t = now_s();
    enc_gap_us_ = 0;  // a step ran: the encoder's time between two steps starts again (STATS encode_gap_max_us)
    publish(t);
    const bool asks = lease_notes() && !ride_.limits();
    if (pausing) return false;
    lendpace::Why why = asks ? lendpace::Why::Lease : lendpace::Why::None;
    if (!asks && !lend_pause_due(t, &why)) {
      if (ride_due_ || text_due()) ride_.asked = true, m_.set_ctl(word ^= kCtlLend);
      return false;
    }
    m_.set_ctl(word |= kCtlPause);
    pause_why_ = why;
    return true;
  }
  // ---- commands between two steps of a run (lend_ride.h) ----
  lendride::Rider ride_;
  bool ride_due_ = false;  // set by lend_pause_due
  int run_marks_ = 0;      // the bookmarks the run may take
  int64_t image_goal_mib(int id) const { return id == model::lend::kTenantMedia ? media_goal_mib_ : work_goal_mib_; }
  // Whether the next command of tenant `id`'s change rides.
  bool lend_rides(int id) const {
    if (!ride_.takes || !model::lend::image_tenant(id)) return false;
    lendride::Next n;
    n.takes = true, n.joining = join_active(), n.tenant = id, n.begin = !m_.tenant_active();
    if (n.begin) {
      n.grow = image_goal_mib(id) > tenant_size_mib(id), n.encoding = m_.vision_busy();
      if (n.grow) n.covered = spare_covers((int64_t)m_.tenant_step_groups(id, image_goal_mib(id)) * model::lend::kGroupNums + m_.state_bookmark_numbers(run_marks_), {}, 0, 0);
    }
    return lendride::rides(n);
  }
  // ---- a text written ahead for the reply that runs alone ----
  Flight* lone_ = nullptr;                          // it, inside its run
  int lone_slot_ = -1;
  uint64_t text_of_[model::kMaxSlots] = {};         // the request each slot's text on the device was placed for
  bool text_due() {
    if (!lone_ || weaving_ || ride_.asked || ride_.waits() || !m_.ahead_takes()) return false;
    if (aheadtext::TextP t = io_.take_text(lone_->rq, &lone_->text_seen)) lone_->texts_dropped += lone_->text != nullptr, lone_->text = std::move(t);
    return lone_->text != nullptr;
  }
  // The text goes with this ride
  aheadtext::TextP text_rides() {
    aheadtext::TextP t = std::exchange(lone_->text, nullptr);
    ride_.rode = true, lone_->texts_placed += !t->ids.empty();
    text_of_[lone_slot_] = lone_->rq.h.req_id;
    return t;
  }
  // The ride's command, the limits first. False: none any more
  bool ride_ask(Cmd& c, memlimit::Fe& fe) {
    const double t = now_s();
    if (o_.leases && ride_.limits() && limits_due(t)) {
      lease_book(t);
      limits_ask(t, c, fe);
      return ride_.begin(true, true, t);
    }
    if (lone_ && lone_->text) {
      c.op = kCmdAhead, c.tenant = lone_slot_, c.rows = (int32_t)lone_->text->ids.size(), c.pos0 = (int32_t)(lone_->rq.prompt.size() + lone_->text->at);
      return ride_.begin(true, true, t);
    }
    int id = m_.tenant_change_id();
    c.op = kCmdLend, c.rows = model::Model::kLendPoll;
    if (!m_.tenant_active()) {
      lease_goals(t);
      id = lend_begin_id(t);
      c.rows = model::Model::kLendBegin;
    }
    const bool rides = lend_rides(id), named = rides && name_live(c, reclaim::names_flights(true));
    if (named) {
      c.tenant = id;
      ride_.grow = image_goal_mib(id) > tenant_size_mib(id);
      if (c.rows == model::Model::kLendPoll) {
        engram_poll_at_ = t + 0.1;
      } else {
        c.pos0 = (int32_t)image_goal_mib(id);
        if (ride_.grow) ask_peak_.note(t, (int64_t)m_.tenant_step_groups(id, c.pos0) * model::lend::kGroupNums);  // noted as give_back notes its asks
      }
    }
    return ride_.begin(rides, named, t);
  }
  void ride_done(const Cmd& c, int st) {
    digest("tenant lend");
    if (ride_.end(c.tenant, st, now_s())) lend_answer(c.tenant, st, ride_.grow, now_s());
    reclaim_clock();
  }
  void ride_gathered(const memlimit::Applied* all) {
    ride_.gathered(now_s());
    limits_answer(ride_.at, all);
    lease_settle(ride_.at);
  }
  // A run is over: what its changes evicted is forgotten.
  void ride_over() {
    if (!ride_.over()) return;
    if (ride_.gathers) std::printf("serve: the media workers' memory limits gathered inside the run: %d times, the longest %.1f ms\n", ride_.gathers, ride_.gather_ms);
    if (ride_.rides) {
      std::printf("serve: the pool's memory for images changed inside the run: %d commands, the longest %.1f ms\n", ride_.rides, ride_.longest_ms);
      forget_evicted();
    }
    ride_.rides = ride_.gathers = 0;
  }
  // Why the run that just ended paused, when a tenant's change,
  // a setting or owed groups asked: one log line after the
  // run's.
  lendpace::Why pause_why_ = lendpace::Why::None;
  void pause_note() {
    if (pause_why_ == lendpace::Why::None) return;
    std::printf("serve: the run was paused for %s\n", lendpace::why_text(pause_why_));
    pause_why_ = lendpace::Why::None;
  }
  // STATS: a change that is wanted and has not landed: how long, and why. The tenants are those lend_begin_id looks at; none wanted: 0 and 0.
  void change_wait_state(double t, uint64_t* ms, uint64_t* why) {
    *ms = *why = 0;
    int id = -1;
    if (m_.tenant_active()) {
      id = m_.tenant_change_id();
    } else if (m_.engram_lend_enabled() && (int64_t)m_.engram_lend_info().mib != engram_goal_mib_) {
      id = model::lend::kTenantEngram;
    } else if (loan_enabled() && loan_goal_ >= 0 && (loan_goal_ == 1) != loan_held()) {
      id = model::lend::kTenantPrefill;
    } else if (tenant_goal_mib_ >= 0 && tenant_size_mib(15) != tenant_goal_mib_) {
      id = 15;
    }
    if (id < 0) {
      change_since_ = 0;
      return;
    }
    if (change_since_ == 0) change_since_ = t;
    const bool engram = id == model::lend::kTenantEngram, loan = id == model::lend::kTenantPrefill;
    int w = 1;  // under way, or about to begin
    if (!m_.tenant_active()) {
      const bool media = id == model::lend::kTenantMedia, areas = id == model::lend::kTenantWork;
      const model::lend::Backoff none;
      const model::lend::Backoff& bo = engram ? engram_backoff_ : loan ? loan_backoff_ : (media || areas) ? none : tenant_backoff_;
      const int64_t goal = engram ? engram_goal_mib_ : loan ? (loan_goal_ == 1 ? loan_mib_ : 0) : media ? media_goal_mib_ : areas ? work_goal_mib_ : tenant_goal_mib_;
      const uint64_t gen = engram ? engram_gen_ : loan ? loan_gen_ : tenant_gen_;
      if (bo.blocked((uint64_t)goal, t, gen)) w = 3;
      else if (busy_count_ > 0 && t < (engram ? engram_next_ : loan ? loan_next_ : media ? media_next_ : areas ? work_next_ : tenant_next_)) w = 4;
      else if (grow_short_) w = 2;
    }
    *ms = (uint64_t)std::max(0.0, (t - change_since_) * 1000.0);
    *why = (uint64_t)w | (uint64_t)(id & 255) << 8;
  }
  // Since when others wait for the store (0: none does).
  void reclaim_clock() {
    const bool at_work = m_.tenant_active() || m_.window_owed() > 0 || (o_.leases && table_.open() > 0 && copy_room() && imager_work());
    reclaim_since_ = at_work ? (reclaim_since_ > 0 ? reclaim_since_ : now_s()) : 0;
  }
  void lend_tick() {
    reclaim_clock();
    if (join_active()) return;  // a join in flight is a store change in the tenants' one queue: they wait at most its length
    if (!m_.engram_lend_enabled() && !m_.tenant_other_enabled()) return;
    const double t = now_s();
    if (ride_.waits()) {
      const lendride::Answer a = std::exchange(ride_.left, {});
      return lend_answer(a.tenant, a.status, a.grow, t);
    }
    if (m_.window_owed() > 0 && t - win_settled_ >= 5) settle_windows();
    Cmd c{};
    c.op = kCmdLend;
    int id = model::lend::kTenantEngram;
    if (m_.tenant_active()) {
      id = m_.tenant_change_id();
      if (t < engram_poll_at_) return;
      engram_poll_at_ = t + 0.1;
      c.rows = model::Model::kLendPoll;
    } else {
      id = lend_begin_id(t);
      if (id < 0 || !(short_media_ || short_work_)) ask_new_ = false;
      if (id < 0) {
        if (short_media_ && t >= media_reclaim_at_) image_short(true, false, t);
        if (short_work_ && t >= work_reclaim_at_) image_short(false, false, t);
        return;
      }
      c.rows = model::Model::kLendBegin;
      c.pos0 = (int32_t)(id == model::lend::kTenantEngram ? engram_goal_mib_ : id == model::lend::kTenantPrefill ? (loan_goal_ == 1 ? loan_mib_ : 0)
                         : id == model::lend::kTenantMedia ? media_goal_mib_ : id == model::lend::kTenantWork ? work_goal_mib_ : tenant_goal_mib_);
      // a grow takes its numbers from the pool's room: idle lines let their conversations go first (never a window or the Engram cache's own).
      // Image staging's grow does not: its room is counted first and a grow it does not cover waits
      if (const int g = id == model::lend::kTenantPrefill ? 0 : m_.tenant_step_groups(id, c.pos0);
          g > 0 && !give_back((int64_t)g * model::lend::kGroupNums, {}, 0, 0, -1, 0, model::lend::tenant_name(id), false)) {
        room_at_[id & 15] = t + 1.0, room_ok_[id & 15] = false, room_nums_[id & 15] = false;
        return;
      }
      if (g_log_detail)
        std::printf("serve: lend: %s's change to %d MiB asked (it holds %lld MiB)\n", model::lend::tenant_name(id), (int)c.pos0, (long long)tenant_size_mib(id));
    }
    c.tenant = id;
    const bool image_grow = model::lend::image_tenant(id) && image_goal_mib(id) > tenant_size_mib(id);
    wd_.started = now_s();
    if (!issue(c, reclaim::names_flights(true))) {  // more requests in flight than a command can name: asked again at the next pass
      wd_.started = 0;
      return;
    }
    const int st = run_lend(m_, c);
    wd_.started = 0;
    digest(id == model::lend::kTenantEngram ? "engram lend" : "tenant lend");
    forget_evicted();
    lend_answer(id, st, image_grow, t);
  }
  // What follows a change's answer `st`.
  void lend_answer(int id, int st, bool image_grow, double t) {
    const bool engram = id == model::lend::kTenantEngram, loan = id == model::lend::kTenantPrefill, media = id == model::lend::kTenantMedia;
    const bool areas = id == model::lend::kTenantWork;
    const int64_t goal = engram ? engram_goal_mib_ : loan ? (loan_goal_ == 1 ? loan_mib_ : 0) : media ? media_goal_mib_ : areas ? work_goal_mib_ : tenant_goal_mib_;
    double& next = engram ? engram_next_ : loan ? loan_next_ : media ? media_next_ : areas ? work_next_ : tenant_next_;
    model::lend::Backoff media_backoff;  // never backed off: asked again in a second
    model::lend::Backoff& backoff = engram ? engram_backoff_ : loan ? loan_backoff_ : (media || areas) ? media_backoff : tenant_backoff_;
    const uint64_t gen = engram ? engram_gen_ : loan ? loan_gen_ : tenant_gen_;
    using M = model::Model;
    if (loan && st != M::kLendBusy && st != M::kLendPending) loan_busy_said_ = false;
    if (st != M::kLendBusy) busy_count_ = 0;  // back to 1 s after any other answer
    if (loan && (st == M::kLendNoRoom || st == M::kLendSame))
      std::printf("serve: prefill rows: the change to %lld MiB was refused (%s); not asked again for 300 s\n", (long long)goal, st == M::kLendNoRoom ? "the pool cannot lend it" : "already that size");
    if (st == M::kLendDone || st == M::kLendFailed) {
      room_changed();
    }
    if (st == M::kLendPending) {
      engram_poll_at_ = now_s() + (media && !image_grow ? 0 : 0.05);
    } else if (st == M::kLendDone) {
      win_retry_at_ = 0;  // groups came back to the pool: a consumer that waited for them asks again at once
      lend_again_ = true;
      if (media) media_fails_ = 0, media_fence_ = 0;
      if (media && image_grow) limits_.next_at = 0;
      if (areas) work_fails_ = 0, work_fence_ = 0;
    } else if (st == M::kLendBusy) {
      ++lend_busy_total_;  // STATS: a tenant change answered busy
      ++busy_count_;
      const double delay = lendpace::busy_delay(busy_count_);
      std::printf("serve: the %s's change answered busy though room was counted (a quarter number sits in the cut, or the room went); asked again in %.0f s (%s)\n",
                  model::lend::tenant_name(id), delay, m_.busy_why().c_str());
      next = now_s() + delay;
      if (media || areas) image_stuck(media);
    } else if ((media || areas) && (st == M::kLendSame || st == M::kLendNoRoom || st == M::kLendFailed)) {
      if (st == M::kLendNoRoom) image_short(media, true, t);
      else {
        const bool failed = st == M::kLendFailed;
        int& f = media ? media_fails_ : work_fails_;
        f = lendpace::image_fails_after(f, failed, image_grow);
        next = lendpace::image_fail_retry_at(now_s(), failed, image_grow);
        double& fence = media ? media_fence_ : work_fence_;
        fence = failed && image_grow ? next : 0;
        if (lendpace::image_fails_over(f)) f = 0, fence = 0, next = image_refusal(media) ? 0 : lendpace::room_retry_at(now_s(), false);
      }
    } else if (st == M::kLendSame || st == M::kLendNoRoom || st == M::kLendFailed) {
      backoff.fail((uint64_t)goal, now_s(), gen);
      if (st == M::kLendFailed) win_retry_at_ = 0;  // its groups are back in the pool, or owed
      if (engram && st == M::kLendSame)
        std::printf("serve: the Engram cache stays at %llu MiB (the pool cannot lend more; %lld MiB asked for)\n", (unsigned long long)m_.engram_lend_info().mib,
                    (long long)engram_goal_mib_);
    }
  }
  // Tenant `id`'s size now, MiB (0 when it has none)
  int64_t tenant_size_mib(int id) const {
    for (const model::Model::TenantRow& r : m_.tenant_rows())
      if (r.id == id) return (int64_t)(r.size_bytes >> 20);
    return 0;
  }
  // A consumer is short, no line has anything left and no window can be closed: the Engram cache gives up one group, when its
  // floor (--engram-cache-min-mib) is below its size. The cache is smaller until the setting changes; what it gives arrives at
  // the change's poll, which wakes the consumer. With the floor at the set size (the default) the cache never gives way.
  // True when a group is given or already on its way (the consumer waits for it and asks again); false: nothing more to give (at its floor)
  bool engram_give_way() {
    // a tenant ahead of the Engram cache in the order of giving way (an idle work area, a test build's dummy block) gives its group first
    const int victim = m_.tenant_victim();
    if (victim == 15 && !m_.tenant_active() && tenant_goal_mib_ >= 0) {
      const int64_t cur = tenant_size_mib(15), gb = (int64_t)(m_.group_bytes() >> 20);
      if (cur >= gb) {
        std::printf("serve: a request needs the pool's memory: tenant 15 gives up a group, %lld -> %lld MiB\n", (long long)cur, (long long)(cur - gb));
        tenant_goal_mib_ = cur - gb;
        tenant_next_ = 0;
        tenant_backoff_ = model::lend::Backoff();
        return true;
      }
    }
    if (!m_.engram_lend_enabled() || o_.engram_min_mib < 0) return false;
    const model::Model::EngramLendInfo li = m_.engram_lend_info();
    if (li.running) return true;  // a change of it is in flight
    if (engram_goal_mib_ < (int64_t)li.mib)  // a give already asked for: on its way unless its last try failed and is not repeated yet (then the next tier gives)
      return !engram_backoff_.blocked((uint64_t)engram_goal_mib_, now_s(), engram_gen_);
    if (li.groups < 1 || (int64_t)li.mib <= o_.engram_min_mib) return false;
    const int64_t to = std::max<int64_t>(o_.engram_min_mib, (int64_t)m_.engram_mib_for_groups((int)li.groups - 1));
    if (to >= (int64_t)li.mib) return false;
    std::printf("serve: a request needs the pool's memory: the Engram cache gives up a group, %llu -> %lld MiB\n", (unsigned long long)li.mib, (long long)to);
    engram_goal_mib_ = to;
    engram_next_ = 0;
    engram_backoff_ = model::lend::Backoff();
    return true;
  }
  // The window to give back when a consumer is short and no line has anything left: the least recently used open one that
  // no request needs (a paused flight is in rot_, so its window is never closed under it). Closes it, settles what the
  // close could not give back at once, and says whether a window was closed (the caller asks the pool again).
  bool close_unused_window() {
    if (!m_.window_lazy() || !m_.window_may_run()) return false;
    std::vector<reclaim::Win> w;
    for (const int f : {32, 64}) w.push_back({f, m_.window_is_open(f), factor_in_use(f), win_used_[win_level(f)]});
    const int f = reclaim::window_to_close(w);
    if (!f) return false;
    Cmd c{};
    c.op = kCmdWindow, c.rows = f, c.pos0 = 1;
    wd_.started = now_s();
    issue(c);
    run_window(m_, c);
    wd_.started = 0;
    digest("window close");
    std::printf("serve: the window of factor %d freed for a request that needs the memory (%d groups of the pool's numbers still owed)\n", f,
                m_.window_owed());
    settle_windows();
    return true;
  }
  // What a closed window could not give back at once (a rank's device memory) is asked for again
  void settle_windows() {
    if (m_.window_owed() <= 0 || !m_.window_may_run()) return;
    win_settled_ = now_s();
    Cmd c{};
    c.op = kCmdWindow, c.rows = 0;
    wd_.started = now_s();
    issue(c);
    run_window(m_, c);
    wd_.started = 0;
    digest("window settle");
    room_changed();
  }
  // Whether a request that waits is worth trying again now: a window it needs was refused for a moment ago
  bool window_ready(const Request& rq) const {
    const int fac = factor_for((int64_t)rq.prompt.size());
    return fac <= kBaseFactor || m_.window_is_open(fac) || (m_.window_may_run() && now_s() >= win_retry_at_);
  }
  // Factor `fac`'s window open (made now when it is not). `own`: the handles of the request's own conversation and its base,
  // which the window takes last, like the rest of the cache; `keep`: the sessions of the run being built. The window is made
  // from a plan: Model::window_plan names the sessions that hold a number the window takes; those on idle or paused lines are
  // detached (they stay in the pool as stored conversations the model evicts piece by piece), then the pool gives back what is
  // still short (give_back), then one command makes the window. kWinWait: running requests hold what it needs (the log names
  // them, and no command goes out while they do) or a rank had too little device memory for a moment; finish() and cross()
  // end the wait. kWinNoRoom: the pool cannot hold one conversation of that window; kWinRefuse: the ranks failed three times in a row.
  int ensure_window(int fac, const std::vector<int>& own, const std::set<uint64_t>& keep, uint64_t req) {
    if (fac <= kBaseFactor) return kWinReady;
    if (m_.window_is_open(fac)) {
      win_used_[win_level(fac)] = now_s();
      return kWinReady;
    }
    if (!m_.window_may_run()) {  // a tenant's change is in flight: no window command runs until it ends (lend_tick wakes the wait)
      win_why_ = "a tenant's change of the pool is in flight; no window command runs until it ends";
      return kWinWait;
    }
    if (now_s() < win_retry_at_) return kWinWait;  // asked again later; win_why_ stays what the last try said
    FacBusy busy_fac(fac_busy_);  // the window being made is not one to close
    busy_fac.add(fac);
    int g = m_.window_groups_estimate(fac);
    for (int attempt = 0; attempt < 3; ++attempt) {
      const model::Model::WindowPlan plan = m_.window_plan(fac, g);
      std::vector<reclaim::Holder> holders;
      for (const model::Model::WindowHolder& hd : plan.holders) {
        uint64_t key = 0;
        const Session* x = by_handle(hd.handle, &key);
        if (x) holders.push_back({key, x->slot});  // a session on no line is the model's to evict
      }
      const reclaim::WindowActions act =
          reclaim::window_actions(holders, [&](uint64_t id) { return idle_id(id, keep, 0, 0); });
      if (!act.running.empty()) return window_wait(req, fac, act.running);  // no command while a running request holds it
      if (plan.image_numbers > 0 && reclaim::window_waits_for_rows()) {  // old rules only: image rows are moved with the rest, the window does not wait for them
        win_retry_at_ = now_s() + 1.0;
        win_why_ = std::to_string(plan.image_flights) + " image flights hold " + std::to_string((long long)plan.image_numbers) + " image numbers it needs";
        if (now_s() - win_note_ > 10) {
          win_note_ = now_s();
          std::printf("serve: req %llu waits for the window of factor %d: %d image flights hold %lld image numbers it needs\n",
                      (unsigned long long)req, fac, plan.image_flights, (long long)plan.image_numbers);
        }
        return kWinWait;
      }
      for (const int t : act.detach) {
        std::printf("serve: slot %d (session %016llx) gives its %d chunks back to the pool for the window of factor %d\n", t,
                    (unsigned long long)slot_[t], m_.slot_committed(t), fac);
        persist_slot(t, true);  // the own conversation and its base too: the window evicts them last (kStLast)
      }
      // what is still short after the holders left: free and unreserved numbers, stored conversations, idle lines' memory
      if (!give_back(plan.removed, keep, 0, 0, -1, (int64_t)m_.state_bookmark_numbers(1), "a window"))
        return window_wait(req, fac, running_holders(), "the pool could not give back the numbers it needs");
      Cmd c{};
      c.op = kCmdWindow;
      c.rows = fac;
      for (const int h : own)
        if (c.n_ops < kMaxOps) c.ops[c.n_ops++] = StateOp{kStLast, h, 0, 0};
      wd_.started = now_s();
      if (!issue(c, reclaim::names_flights(true))) {  // more requests in flight than a command can name: the window is asked for again in a second
        wd_.started = 0;
        win_retry_at_ = now_s() + 1.0;
        return kWinWait;
      }
      const int st = run_window(m_, c);
      wd_.started = 0;
      digest("window");
      forget_evicted();
      if (st == model::Model::kWindowOk) {
        win_fails_ = 0;
        win_used_[win_level(fac)] = now_s();
        return kWinReady;
      }
      if (st == model::Model::kWindowNoRoom) {
        std::printf("serve: req %llu needs the window of factor %d (%d positions), and the pool cannot hold one conversation of it\n",
                    (unsigned long long)req, fac, window_of(fac));
        return kWinNoRoom;
      }
      if (st == model::Model::kWindowBusy) {
        ++lend_busy_total_;
        // the exact count of groups (the ranks' largest) may exceed this rank's estimate: plan again with it
        const int exact = m_.window_busy_groups(fac);
        if (exact > g) {
          g = exact;
          continue;
        }
        const std::string why = m_.busy_why();
        if (waitnote::say(now_s(), 1, win_bug_said_, why != win_bug_text_)) {  // one line when it begins, when its reason changes and every 30 s, not once a second
          win_bug_said_ = now_s(), win_bug_text_ = why;
          std::printf("serve: BUG: the window of factor %d answered busy though its room was counted: req %llu, %d groups (%s)\n",
                      fac, (unsigned long long)req, g, why.c_str());
        }
        return window_wait(req, fac, {}, "the window's command answered busy though its room was counted: " + why);
      }
      if (st == model::Model::kWindowFailed && ++win_fails_ >= 3) {
        std::printf("serve: req %llu: the window of factor %d failed %d times in a row for want of device memory\n",
                    (unsigned long long)req, fac, win_fails_);
        win_fails_ = 0;
        return kWinRefuse;
      }
      win_retry_at_ = now_s() + 3.0;
      win_why_ = "a rank had too little device memory for it";
      if (now_s() - win_note_ > 10) {
        win_note_ = now_s();
        std::printf("serve: req %llu waits for the window of factor %d (a rank had too little device memory)\n",
                    (unsigned long long)req, fac);
      }
      return kWinWait;
    }
    return window_wait(req, fac, {}, "three tries to plan its room did not settle");
  }
  // A window that cannot be made now: no command goes out until the retry (a second on, or when a request ends or crosses:
  // finish(), cross()). `running`: the requests whose memory it waits for, in the log; `why` is said when none is named
  int window_wait(uint64_t req, int fac, const std::vector<uint64_t>& running, const std::string& why = "") {
    win_retry_at_ = now_s() + 1.0;
    std::string ids;
    for (const uint64_t id : running) {
      char b[24];
      std::snprintf(b, sizeof b, "%s%016llx", ids.empty() ? "" : ", ", (unsigned long long)id);
      ids += b;
    }
    win_why_ = running.empty() ? "no running request is named as holding the memory it needs: " + why : "running requests use the memory it needs: sessions " + ids;
    if (now_s() - win_note_ > 10) {
      win_note_ = now_s();
      std::printf("serve: req %llu waits for the window of factor %d (%s)\n", (unsigned long long)req, fac, win_why_.c_str());
    }
    return kWinWait;
  }
  // The sessions of the running requests whose lines hold or are reserved numbers (what a consumer that is short waits for)
  std::vector<uint64_t> running_holders() const {
    std::vector<uint64_t> v;
    for (int t = 0; t < (int)slot_.size(); ++t)
      if (slot_[t] && m_.slot_committed(t) > 0 && reclaim::running(flying_.count(slot_[t]) > 0, paused(slot_[t]))) v.push_back(slot_[t]);
    return v;
  }
  // The session with store handle h and its key in sess_; null when the server holds none
  const Session* by_handle(int h, uint64_t* key = nullptr) const {
    for (const auto& [k, x] : sess_)
      if (x.h == h) {
        if (key) *key = k;
        return &x;
      }
    return nullptr;
  }
  // The windows of factors nobody asked to free are kept: nothing is freed by time unless --window-idle-s turned it on
  // (never by default); what a close could not yet give back is asked for again every few seconds. A window a request of
  // its factor exists for is never freed by time. Closing for memory is give_back's (close_unused_window).
  void windows_idle() {
    if (!m_.window_lazy() || !flying_.empty() || !rot_.empty() || !pfq_.empty() || !m_.window_may_run()) return;
    const double t = now_s();
    for (const int f : {32, 64}) {
      if (!m_.window_is_open(f) || !reclaim::timer_may_close(o_.window_idle_s, t, win_used_[win_level(f)], factor_in_use(f))) continue;
      Cmd c{};
      c.op = kCmdWindow, c.rows = f, c.pos0 = 1;
      wd_.started = now_s();
      issue(c);
      run_window(m_, c);
      wd_.started = 0;
      digest("window close");
      std::printf("serve: the window of factor %d was idle %d s: freed (%d groups of the pool's numbers still owed)\n", f,
                  (int)(t - win_used_[win_level(f)]), m_.window_owed());
    }
    if (m_.window_owed() > 0 && t - win_settled_ >= 5) settle_windows();
  }

  // A flight whose response reached its window goes on at the next factor in a session of its own made cold by its resume
  // (the prompt and the response so far, read again at the new factor); the session it leaves holds the window's worth
  // of the conversation, unchanged, for its siblings, and gives up its slot at once.
  void cross(Flight& f) {
    const int to = factor_for((int64_t)f.rq.prompt.size() + (int64_t)f.out.size());
    std::printf("serve: req %llu crosses from factor %d to %d at %zu positions: its prompt and reply so far are read again at the new factor\n",
                (unsigned long long)f.rq.h.req_id, f.fac, to, f.rq.prompt.size() + f.out.size());
    const Session* old = find(f.rq.h.session_id);
    if (old && old->slot >= 0) persist_slot(old->slot, true);  // its state to the store, its slot's memory to the pool
    demote(f.rq.h.session_id, to);
    win_retry_at_ = 0;  // a window that waited for this request's memory asks again at once
    f.fac = to;
    f.cross = false;
    f.upto = 0;
  }
  // Whether a decode that hit its window ends here (the context reason) or goes on at the next factor
  bool crossable(const Flight& f) const {
    const int64_t at = (int64_t)f.rq.prompt.size() + (int64_t)f.out.size();
    return f.fac < 64 && at < ctx_limit() && window_of(f.fac) < ctx_limit() && (int)f.out.size() < (int)f.rq.h.max_new_tokens;
  }

  model::Model& m_;
  comm::Ring& ring_;
  Watchdog& wd_;
  const ServeOptions& o_;
  double keep_age_s_;  // --keep-days, changed live (CONFIG keep_days)
  bool extend_;  // --extend, changed live (CONFIG extend): a prompt is admitted, and a response crosses its window, under the setting of that moment
  int64_t ssd_pending_ = 0;  // a disk tier size the dashboard asked for (GiB), applied when nothing runs (resize_idle)
  int64_t ssd_chosen_ = 0;   // the size in force, asked for again (GiB): nothing to apply, its record goes when nothing runs (resize_idle)
  bool ssd_back_ = false;    // what waits is the start's size: the choice is taken back
  uint64_t ssd_kept_ = 0;    // the size chosen, as recorded (bytes; 0: none)
  bool ssd_unkept_ = false;  // the last size chosen could not be recorded on every rank
  uint64_t whole_said_ = 0;  // Model::whole_rows at the last line that reported it
  const bool lossy_start_ = model::lossy_on();
  bool lossy_want_ = model::lossy_on();  // the expert re-route the dashboard asked for (CONFIG lossy), applied between two commands (lossy_apply)
  double ckpt_at_ = 0;      // when the last checkpoint was written (checkpoint())
  uint64_t ckpt_ver_ = 0;   // the store's version it saw (Model::state_version)
  Io& io_;
  const size_t budget_;  // the store's bytes kept between requests (the rest: room for the next one)
  std::map<uint64_t, Session> sess_;
  std::map<std::pair<uint64_t, int>, uint64_t> alt_;  // (front-end session id, factor) -> the key of its alternate in sess_
  uint64_t alt_next_ = 0;
  std::vector<uint64_t> slot_;  // the session whose working state each slot holds (0: none)
  std::deque<Flight> rot_;      // requests between their first token and their end, in turn
  int last_fac_ = 0;            // the factor of the last run's rows (turns::lead_other_factor alternates them)
  // Interleaved prefill: long prompts, first in first out; the front is read once it holds a slot, a second one
  // (push_) may be read beside it, the rest hold nothing. A Long lives on the heap: its Reader points at its Flight.
  struct Long {
    Flight f;
    Reader r;
    bool begun = false;
    bool resume = false;  // a flight that lost its slot, re-reading its prompt and the tokens it sent
    int rows = 0;         // rows to compute when it was queued (the second reader: at most push_rows)
    bool brief = false;   // the gap rule: a text prompt of at most whole_rows rows, read in pieces only because sessions decode (il::brief_reader)
    bool ahead = false;   // a pulling request read whole in two phases (pull::read_of): its images encoded ahead, then the whole read
    JoinAsk ja;           // the return of its conversation (or base) that its first units are
    bool joining = false; // the join commands are not all done: the prompt is not begun until they are
    il::JoinWait jw;      // a unit that found no number waits (the request holds nothing up meanwhile)
    bool join_settled = false;  // join_unit said its return is read at its begin (3): a burst's re-count never makes it joining again
    bool start_waited = false;  // its begin answered Waits (a prompt waiting at its start waits for the pool as a request in wait_ does)
    double wait_t0 = 0;         // when its return began to wait for the pool (its first unit that found no number since one moved): the bound counts from here
    bool wait_said = false;     // the line of that wait was printed
    long long arrival = 0;
    int passed = 0;
  };
  // Whether a prompt counts as an image request (image_read): a queued one by its count, a begun one from where its read stands
  bool reads_images(const Long& x) const {
    return x.begun ? pull::image_read(x.f.rq.spans, x.r.pos) : image_read(x.f, x.rows, x.resume);
  }
  // The readers with images left to read, but for `f`'s
  int image_readers(const Flight* f = nullptr) const {
    int n = 0;
    for (const auto& y : pfq_) n += y && y->begun && &y->f != f && reads_images(*y);
    return n;
  }
  // Whether every image read in pieces is encoded beside decode, queued whole, its memory its own lease's: image requests are then read
  // beside each other (il::may_begin_beside). Not when a test cuts the encodes in place (DSGB10_VIT_BUDGET_MS): an image may be left
  // between its blocks there
  bool images_beside() const {
#ifdef DSGB10_TEST_FAULTS
    static const bool cut = std::getenv("DSGB10_VIT_BUDGET_MS") != nullptr;
    if (cut) return false;
#endif
    return o_.leases && il_.on && m_.vision_beside_sms() > 0;
  }
  bool may_read_beside(const Long& reader, const Long& q) const {
    return il::may_begin_beside(reads_images(reader), reads_images(q), q.joining, images_beside());
  }
  // How long L's return has waited for the pool (since its first unit that found no number after the last one that moved), ms
  static double return_waited_ms(const Long& L, double t) { return L.wait_said ? 1e3 * (t - L.wait_t0) : 0.0; }
  // Whether the next unit of L's return can have its numbers now, as join_unit asks them (the run is ended for it only then)
  bool join_unit_fits(const Long& L, double t) {
    if (join_fault_short(L.f.rq.h.req_id, t)) return false;
    return il::unit_fits(lists_disk(L.ja.h, L.ja.upto), lists_split(L.ja.h, L.ja.upto), o_.kv_join_pieces, return_room(L.f.rq.h.session_id, bkf(L.f)));
  }
  // The lines of a return that waits for the pool: when it starts to wait (once a wait), and when a unit moves again after one
  void join_wait_lines(Long& L, int r, double t) {
    if (r == 2 && !L.wait_said) {
      L.wait_t0 = t, L.wait_said = true;
      std::printf("serve: req %llu: the return of session %016llx waits for the pool: %d lists on the SSD and %d slots below %d, the pool gives %lld "
                  "without a running request's line; %zu sessions decoding\n", (unsigned long long)L.f.rq.h.req_id, (unsigned long long)L.ja.key,
                  lists_disk(L.ja.h, L.ja.upto), lists_split(L.ja.h, L.ja.upto), L.ja.upto, (long long)return_room(L.f.rq.h.session_id, bkf(L.f)), rot_.size());
      std::fflush(stdout);
    } else if (r != 2 && r != 3 && L.wait_said) {  // 3: the line of the begin that reads it says how long it waited
      L.wait_said = false;
      std::printf("serve: req %llu: the return of session %016llx goes on after %.0f ms of waiting for the pool\n", (unsigned long long)L.f.rq.h.req_id,
                  (unsigned long long)L.ja.key, 1e3 * (t - L.wait_t0));
      std::fflush(stdout);
    }
  }
  // The positions a queued long prompt needs a slot for: a first run's prompt and horizon, a resume's from where it is
  int need_long(const Long& L) const { return L.resume ? need_now(L.f) : need_clamped(L.f.rq); }
  // A pulling Long's rows' allowance noted when it is queued, from the restart its rows to compute leave: the counts
  // before its first begin (pick_slot in il_pass, first_that_begins, queued_waits, can_begin_ask) see what pf_begin will ask, so a
  // begin the count says fits does not wait for the allowance. pf_begin notes it again from the restart it chooses.
  void note_read_allowance(const Long& L) {
    const Flight& f = L.f;
    if (!f.rq.pulling || f.img.key != 0) return;
    const int q = (int)(f.rq.prompt.size() + (L.resume ? f.out.size() : 0)) - L.rows;
    if (!pull::reaches_images(f.rq.spans, q)) return;
    size_t span_max = 0;
    for (size_t j = pull::reached_from(f.rq.spans, q); j < f.rq.spans.size(); ++j) span_max = std::max<size_t>(span_max, f.rq.spans[j].rows);
    const int cap = std::max(m_.prefill_rows_cap(0), m_.prefill_rows_cap(1));
    img_ask_.note(f.rq.h.session_id, f.rq.h.req_id, pull::read_allowance(pull::take_rows(f.rq.spans, q), (size_t)cap, span_max, L.ahead));
  }
  // Whether a reader of a pulling request waits for pixels now: its last unit found its first image not here (Reader::pending) and it is
  // still not here, with nothing that ends the request (pull::ready_step's kPending). Such a reader reads nothing: il_pass gives the pass
  // to an arrival, a second reader, the decoders or the loop's sleep (il::State::pending), and owes nobody anything for it.
  bool pull_waits(const Long& X) const {
    if (!X.begun || X.r.pending < 0) return false;
    // an output slot for its next job: until one is free, or a job in a slot is done: then the decoders' run this decides ends and the
    // next pass copies it out (beside_sweep). A wait for a free slot alone would never end while the decoders run: no pass, no copy
    if (X.r.slot_wait) return pull::slot_waits(m_.vision_out_free(), m_.vision_out_due());
    if (X.r.enc_wait)  // its image is being encoded beside decode: it waits until the worker is done with it
      return m_.vision_span_state(X.f.img.key, X.r.pending - X.f.img_first) == 0;
    if (X.r.twin_wait) return !Io::cancelled(X.f.rq) && made_elsewhere(X.f, X.r.pending, true);
    if (X.r.room) return now_s() < X.r.room_retry;  // the store's room for its next image: asked again from then on (img_grow)
    const Request& rq = X.f.rq;
    const pull::Slots& sl = rq.conn->pulls;
    const uint32_t i = (uint32_t)X.r.pending;
    return pull::ready_step(sl.ready(rq.h.req_id, i), !sl.failed(rq.h.req_id).empty(), Io::cancelled(rq), sl.asked_ms(rq.h.req_id, i),
                            1e3 * o_.pull_timeout_s) == pull::Step::kPending;
  }
  uint64_t wait_logged_ = 0;  // the request whose "waits at its start" line was printed last (0 once a start succeeds)
  il::JoinWait start_wait_;   // a request that waited at its start is asked again after its retry time
  Long* push_ = nullptr;  // the second reader, a short long prompt read beside the front one (il::second_first)

  // A new long prompt into the queue: a brief reader before the first long prompt that has not begun (il::queue_at, the gap rule), else last
  void enqueue_long(std::unique_ptr<Long> L) {
    if (L->arrival == 0) L->arrival = ++long_seq_;
    std::vector<il::Queued> q;
    for (const auto& x : pfq_) q.push_back({x->begun || x->joining, x->brief});
    pfq_.insert(pfq_.begin() + (std::ptrdiff_t)il::queue_at(q, L->brief), std::move(L));
  }
  std::set<uint64_t> brief_reqs_;  // requests read as brief readers, for their "read in pieces" line (erased with it)
  long long long_seq_ = 0;
  // A long prompt left pfq_: an empty queue has no front that waits for the pool (splitpace::pf_waits_left; the imager's tick did it alone)
  void pfq_left() { pf_waits_ = splitpace::pf_waits_left(pf_waits_, pfq_.empty()); }
  // A long prompt out of the queue (ended, or read and decoding); the second reader that is now the front is the front
  void drop_long(Long* x) {
    for (auto it = pfq_.begin(); it != pfq_.end(); ++it)
      if (it->get() == x) {
        pfq_.erase(it);
        break;
      }
    pfq_left();
    if (push_ == x || (push_ && !pfq_.empty() && pfq_.front().get() == push_)) push_ = nullptr;
    if (brief_ == x || (brief_ && !pfq_.empty() && pfq_.front().get() == brief_)) brief_ = nullptr;
    if (!push_ && brief_) push_ = brief_, brief_ = nullptr;  // the third reader is now the second
  }
  Long* brief_ = nullptr;  // the gap rule: a brief reader begun beside the front and a second reader that is not brief; it reads first
  // A long prompt that ends in the queue, never read: a first run's time was all queue time (DONE queue_us)
  void end_queued(Long& L, uint32_t why) {
    if (!L.resume) L.f.t_start = now_s();
    finish(L.f, why, L.resume);  // a resume ran before it queued
  }
  std::deque<std::unique_ptr<Long>> pfq_;
  il::Settings il_;             // interleaved prefill's settings: the flags', then what CONFIG frames set (apply_config)
  bool piece_fits_ = true;
  bool budget_ran_ = false;
  bool burst_held_ = false;
  int window_steps_ = 0;  // set by il_pass; 0: none, -1: window_count's
  uint64_t sampled_ = 0;  // prompt passes that sampled
  il::Cost il_cost_;
  il::Cost score_cost_ = il::scored_cost();
  double owed_ms_ = 0;         // decode time owed to the decoders for the prompt work done while they waited
  double burst_ms_ = 0;        // the window of the decode run in progress (0: no window)
  double burst_end_ = 0;       // its end, set at the run's first step
  bool il_admitted_ = false;   // the scheduler's last unit was an admission (il::State::admitted_last)
  double dec_end_ = 0;         // when the last decode run ended: decoders owed for the time since (a long prompt's arrival)
  bool pass_queued_ = false;   // inside run(): its pass queued a resume in pieces (one run ends for it: PauseIn::queued_here)
  int pass_taken_ = 0;         // inside run(): the flights this pass already took, counted as decoders when a resume is judged
  double owed_upto_ = 0;       // the decoders' wait is owed to them up to here (every credit sets it): never counted twice
  std::deque<Request> held_, ready_, wait_;  // submits for a session in flight; those let go when it ended;
                                             // those waiting for a slot
  std::set<uint64_t> run_ended_;  // sessions of flights that ended inside the run in progress (DONE sent): their slots are free for an arrival's question; cleared when the run's flights are finished
  std::set<uint64_t> flying_, later_;  // the sessions in flight; RELEASEs of them, applied at their end
  double win_used_[3] = {};   // when each factor's window was last used (index: win_level)
  int64_t engram_set_mib_ = 0, engram_goal_mib_ = 0;  // the Engram cache's size: the setting, and what the server steers to (lower after it gave way)
  uint64_t engram_gen_ = 1;                          // changes with the setting: a failed size is tried again
  double engram_poll_at_ = 0, engram_next_ = 0;
  model::lend::Backoff engram_backoff_;
  // ---- image memory lent per request (protocol 9; lease_table.h) ----
  // The leases are one lease::Table: its events come from the reader's kStage/kReconcile frames, the admissions, the reads'
  // ends, the requests' ends, the dead connections and the clock; its effects (frames, the reader's E, a charge bug) are applied here only.
  static uint64_t conn_key(const ConnP& c) { return (uint64_t)(uintptr_t)c.get(); }
  void apply_lease_effects() {
    for (const lease::Effect& e : table_.take_effects()) {
      const auto it = lease_conns_.find(e.conn);
      if (it == lease_conns_.end()) continue;  // a dead connection's: nothing to send
      const ConnP& c = it->second;
      switch (e.kind) {
        case lease::Effect::kFrame:
          if (std::vector<char> b = frames::staged_frame(c->version, e.st); !b.empty()) io_.send(c, std::move(b));
          if (e.terminal && lease::refusal(e.why))
            std::printf("serve: req %llu: its image memory lease is refused (%s)\n", (unsigned long long)e.req,
                        e.why == lease::Why::Unavailable ? "the media workers' memory limits cannot be set: 503"
                        : e.why == lease::Why::NoMemory  ? "the store has no memory for it now: 503"
                        : e.why == lease::Why::OverTop   ? "over the range of pico-memlimit's config: 413"
                                                         : "over the largest lease: 413");
          break;
        case lease::Effect::kWaitNote:
          if (std::vector<char> b = frames::wait_frame(c->version, e.req, fe::kWaitLease, 0, "its image memory is being lent"); !b.empty())
            io_.send(c, std::move(b));
          break;
        case lease::Effect::kSetE:
          io_.set_granted_e(c, e.req, e.e);  // what the reader may read for it (0: nothing)
          break;
        case lease::Effect::kChargeBug:  // a kStage after its SUBMIT grew it: the request ends with an error (a reading one at its next unit)
          std::printf("serve: BUG: req %llu: image memory asked for after the request began (kStage after its SUBMIT)\n", (unsigned long long)e.req);
          if (c->pulls.fail(e.req, "image memory asked for after the request began")) io_.wake();  // else it waits for admission: ended there
          break;
        case lease::Effect::kReconciled:
          if (std::vector<char> b = frames::reconciled_frame(c->version, e.reqs); !b.empty()) io_.send(c, std::move(b));
          break;
      }
    }
  }
  // A request's end (done): its lease ends with it
  void lease_close(const ConnP& c, uint64_t req) {
    if (!o_.leases) return;
    table_.request_end(conn_key(c), req);
    apply_lease_effects();
  }

  // Whether a request waits for the encoder's work areas: one that needs them and whose lease is not held yet, or one that waits for the areas alone (the table's).
  bool areas_wanted() const {
    return std::any_of(lease_wait_.begin(), lease_wait_.end(), [](const Request& rq) { return rq.needs_areas; }) || table_.any_wants_areas();
  }
  // The leases once their first `n` waiting asks are granted.
  lease::Book lease_next(size_t n = ~size_t(0)) const { return table_.book().next(limits_.lendable(0), n); }
  // The leases' goals: tenant 2's size and the work areas'; set from lease_tick and the pause check.
  void lease_goals(double t) {
    (void)t;
    if (!o_.leases) return;
    const int64_t media_was = media_goal_mib_, work_was = work_goal_mib_;
    const uint64_t gb = m_.group_bytes(), have = media_held();
    if (table_.book().waiting() == 0) media_one_ = false;  // no ask waits: the sum is the goal again
    // (a request promoted to admission counts in any_wants_areas, so it keeps the work-areas failure count alive until it is admitted)
    media_fails_ = lendpace::image_fails_kept(media_fails_, table_.book().waiting() > 0), work_fails_ = lendpace::image_fails_kept(work_fails_, areas_wanted());
    // what the leases ask, as staged; with no room for the sum the goal falls to the first ask alone
    const lease::Book next = lease_next(media_one_ ? 1 : ~size_t(0));
    const uint64_t want_g = model::lend::media_plan(memlimit::tenant_want(next.held_size().paged() + table_.book().reserve_want(), next.fe_largest(), g_limiter != nullptr), 0, 0, 1 << 30, gb).groups * gb;
    const memlimit::MediaSteer steer = memlimit::media_steer(have, lease::media_hold(want_g, have), g_limiter != nullptr, limits_.hold);
    media_goal_mib_ = steer.goal_mib, media_limit_mib_ = steer.limit_mib;
    const int64_t area_mib = (int64_t)model::Model::vision_area_mib(), area_cur = tenant_size_mib(model::lend::kTenantWork);
    switch (lease::areas_goal(table_.any_may_encode(), areas_wanted(), m_.vision_state() == 1)) {
      case lease::Areas::Take: work_goal_mib_ = area_mib; break;
      case lease::Areas::GiveBack: work_goal_mib_ = 0; break;
      case lease::Areas::Keep: work_goal_mib_ = area_cur; break;
    }
    if (media_goal_mib_ < media_was || work_goal_mib_ < work_was) room_changed();
  }
  // Tenant 2's bytes, less a give-back in flight.
  uint64_t media_held() const { return (uint64_t)m_.tenant_staying(model::lend::kTenantMedia) * m_.group_bytes(); }
  auto ask_fits() const {
    return [this](const lease::Room& room) { return table_.book().grantable(room); };
  }
  // The borrowers' limits (memlimit_client.h, memlimit::Pace).
  bool limits_due(double t) {
    const uint64_t held = media_held();
    return g_limiter && limits_.due(t, table_.open() > 0 || held > 0, table_.book().waiting() > 0, media_limit_mib_, held, ask_fits());
  }
  // The gather's command and the leases' parts (node1_split)
  void limits_ask(double t, Cmd& c, memlimit::Fe& fe) {
    limits_.next_at = t + 1.0;
    lease_goals(t);  // the target counts the groups tenant 2 holds now
    c.op = kCmdLimits;
    c.pos0 = (int32_t)media_limit_mib_;
    const lease::Book &bk = table_.book(), next = lease_next(media_one_ ? 1 : ~size_t(0));
    fe = memlimit::Fe{next.fe_held(), bk.fe_held(), bk.held_bytes(), next.fe_largest(), next.held_bytes()};
    limits_target_ = {media_limit_mib_, next.fe_held()};
  }
  void limits_answer(double t, const memlimit::Applied* all) {
    if (!limits_.answer(all, 4, t, limits_target_, media_held(), ask_fits())) return;
    if (limits_.down)
      std::printf("serve: the media workers' memory limits cannot be set on rank %d (pico-memlimit answers no read, or refused a raise): "
                  "the image requests waiting for memory are refused until it answers\n", limits_.down_rank);
    else
      std::printf("serve: the media workers' memory limits can be set again on every rank\n");
  }
  // Whether lease_tick would grant a waiting ask now, or admit
  // or end a request in lease_wait_: a decoding run pauses for
  // it as for an arrival (lend_pause_due).
  bool lease_due_now() {
    if (!o_.leases) return false;
    const uint64_t held = media_held();
    {  // a kStage not taken yet that grows a lease a request waits on: the run pauses as for an arrival, and the loop takes it (lease_stages)
      std::vector<ConnP> conns;
      const std::vector<fe::Stage> v = io_.stages_waiting(&conns);
      for (size_t i = 0; i < v.size(); ++i)
        if (table_.stage_due(conn_key(conns[i]), v[i].req_id, lease::Size{v[i].f_bytes, v[i].e_bytes, v[i].w_bytes})) return true;
    }
    if (table_.book().grantable(limits_.lendable(held))) return true;
    // an ask waiting only for a raised limit: the side thread raised it already; its read-back comes with the next kCmdLimits, issued from
    // the loop once due: the run pauses for it then
    if (g_limiter && limits_.ask_due(now_s(), held, ask_fits())) return true;
    return admission_due();
  }
  // Whether a request in lease_wait_ may be admitted, or ends
  bool admission_due() {
    for (Request& rq : lease_wait_) {
      if (Io::cancelled(rq)) return true;
      const lease::Admit a = table_.peek(conn_key(rq.conn), rq.h.req_id, rq.pulling, pull::kWindowBytes, m_.vision_state() == 1, rq.needs_areas);
      if (a != lease::Admit::Wait) return true;  // !id ||: its lease went, a charge bug, or it may go: the loop answers it
    }
    return false;
  }
  // A new ask, short of room, not looked at yet
  bool ask_new_ = false;
  bool ask_short() {
    if (table_.book().waiting() == 0) ask_new_ = false;
    return ask_new_ && (short_media_ || short_work_) && !join_active();
  }
  // Once a pass: the kStage and kReconcile frames answered in order, the gone connections' leases ended, the clock's bound, the limits,
  // the asks the tenant now holds granted (the oldest lease first), the goals, and the requests whose lease is held admitted.
  // The kStage frames read so far: from lease_tick, and from an admission whose request has no lease yet (its connection's kStages before
  // its SUBMIT were read first: they are taken here before the request is judged)
  void lease_stages() {
    const double t = now_s();
    const bool waited = table_.book().waiting() > 0;
    for (Io::LeaseEv& ev : io_.take_stages()) {
      const uint64_t k = conn_key(ev.c);
      lease_conns_[k] = ev.c;
      if (ev.reconcile) table_.reconcile(k, ev.reqs, t);
      else table_.stage(k, ev.st.req_id, lease::Size{ev.st.f_bytes, ev.st.e_bytes, ev.st.w_bytes}, (ev.st.flags & fe::kStageFinal) != 0, t);
    }
    apply_lease_effects();
    ask_new_ = ask_new_ || (!waited && table_.book().waiting() > 0);
  }
  // No command.
  void lease_grant() {
    const lease::Room room = limits_.lendable(media_held());
    const uint64_t was = table_.book().held_bytes();
    table_.grant(room);
    if (const lease::Size s = table_.book().held_size(); s.sum() > was && store_check())
      std::printf("store-check: granted: the leases hold F + E %llu of %llu KiB, W %llu of %llu KiB, together %llu of %llu KiB\n", (unsigned long long)(s.f + s.e) >> 10,
                  (unsigned long long)room.fe >> 10, (unsigned long long)s.w >> 10, (unsigned long long)room.w >> 10, (unsigned long long)s.sum() >> 10, (unsigned long long)room.all >> 10);
    apply_lease_effects();
  }
  // The front-end's stages, read between two steps of a run:
  // asks that are held and covered are granted. No command.
  // True: an ask waits now where none did before
  bool lease_notes() {
    if (!o_.leases) return false;
    const bool waited = table_.book().waiting() > 0;
    if (io_.stages_waiting()) lease_stages();
    if (table_.book().waiting() > 0) lease_grant();
    return !waited && table_.book().waiting() > 0;
  }
  // Before the limits: frames, gone connections, the clock
  void lease_book(double t) {
    lease_stages();
    for (auto it = lease_conns_.begin(); it != lease_conns_.end();) {  // a gone front-end's leases end, no frame (their E goes)
      if (it->second->dead) {
        table_.conn_dead(it->first);
        apply_lease_effects();
        it = lease_conns_.erase(it);
      } else {
        ++it;
      }
    }
    table_.tick(t);  // a lease whose SUBMIT has not come in lease::kNoRequestS ends
    apply_lease_effects();
  }
  // After the limits: refusals, grants, goals
  void lease_settle(double t) {
    if (limits_.down) table_.unavailable(t, limits_.down_since);
    lease_grant();
    lease_goals(t);
  }
  void lease_tick() {
    if (!o_.leases) return;
    const double t = now_s();
    lease_book(t);
    if (limits_due(t)) {
      Cmd c{};
      memlimit::Fe fe;
      memlimit::Applied all[4];
      limits_ask(t, c, fe);
      if (issue(c)) run_limits(ring_, c, fe, all), limits_answer(t, all);
    }
    lease_settle(t);
    m_.tenant_mark_idle(model::lend::kTenantWork, lease::areas_idle(table_.any_may_encode(), areas_wanted()));
    for (size_t i = 0; i < lease_wait_.size();) {  // a request whose lease and areas are held now goes to be admitted, or to end
      Request& rq = lease_wait_[i];
      const lease::Admit a = table_.peek(conn_key(rq.conn), rq.h.req_id, rq.pulling, pull::kWindowBytes, m_.vision_state() == 1, rq.needs_areas);
      if (Io::cancelled(rq) || a != lease::Admit::Wait) {  // admitted, or ended at admission (no lease, a charge bug, E too small)
        if (a == lease::Admit::Go && rq.needs_areas) table_.promoted(conn_key(rq.conn), rq.h.req_id);  // the areas are kept for it until its admission
        ready_.push_back(std::move(rq));
        lease_wait_.erase(lease_wait_.begin() + (long)i);
      } else {
        wait_say(rq, fe::kWaitLease, "its image memory is being lent");
        ++i;
      }
    }
    m_.tenant_mark_idle(model::lend::kTenantMedia, table_.open() == 0);
  }
  memlimit::Pace limits_;
  std::pair<int64_t, uint64_t> limits_target_{-1, 0};  // the target of the gather under way
  lease::Table table_{o_.lease_max_bytes};    // every lease, one state machine (lease_table.h)
  std::map<uint64_t, ConnP> lease_conns_;      // the connections that staged: a key's ConnP for the table's effects; gone when dead
  std::deque<Request> lease_wait_;  // pixel requests whose lease is not held yet (admit)
  int64_t media_goal_mib_ = 0;      // tenant 2's size the server steers to (lend_tick)
  int64_t media_limit_mib_ = 0;     // the borrowers' limits' target (kCmdLimits): tenant 2's size wanted, at most what it holds
  bool media_one_ = false;          // the sum of the asks found no room: tenant 2 steers to the first waiting ask until none waits
  double media_next_ = 0;
  double media_fence_ = 0, work_fence_ = 0;  // a failed grow's retry time
  int64_t work_goal_mib_ = -1;      // tenant 3's size the server steers to with --leases (-1: not steered)
  double work_next_ = 0;
  int64_t tenant_goal_mib_ = -1, tenant_set_groups_ = -1;  // a test build's dummy tenant 15: the size the server steers to (-1: none), and CONFIG's groups
  uint64_t tenant_gen_ = 1;
  double tenant_next_ = 0;
  model::lend::Backoff tenant_backoff_;
  double win_retry_at_ = 0;   // a window refused for lack of memory is not asked for again before this
  double win_note_ = 0, win_settled_ = 0;
  std::string win_why_ = "its window cannot be made now";  // why the last window that had to wait could not be made, in words: the reason a request waiting for it says
  double win_bug_said_ = 0;   // the busy line's last time, and the reason it said (the same rule as a request's wait)
  std::string win_bug_text_;
  int win_fails_ = 0;
  int next_h_ = 1;
  uint64_t clock_ = 0;
  std::mt19937_64 rng_{std::random_device{}()};
};

}  // namespace

int serve(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o) {
  if (std::max(o.prefill_rows, o.prefill_rows_max) / o.snap_every > kMaxSnaps) refuse_start("serve: more than %d snapshots per prefill chunk (--snap-every)", kMaxSnaps);
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  fe::HelloEngine hi{};
  hi.version = fe::kVersion;
  hi.max_context = (uint32_t)o.max_ctx;
  hi.vocab_size = model::kVocab;
  hi.eos_id = 1;
  // between requests the conversations keep at most the pool less room for a long request (1/16 of it, at least 256
  // MiB); a request that needs more evicts the least recently used (state.cu store_evict_step)
  const size_t cap = m.state_ceiling(), room = std::max<size_t>(256ull << 20, cap / 16);
  const size_t budget = cap > room ? cap - room : 0;
  hi.max_sessions = (uint32_t)std::max<size_t>(1, budget / (64ull << 20));
  {  // the positions the engine can keep: the pool's and the disk tier's (a number's image there too), 5 numbers every 16,384
    const model::Model::PoolStats ps = m.pool_stats();
    const uint64_t numbers = ps.numbers + (ps.number_bytes ? m.tier_stats().disk_cap / ps.number_bytes : 0);
    hi.keep_positions = numbers * 16384 / 5;
  }
  hi.name_len = (uint32_t)o.name.size();
  frames::LeaseCaps lc;  // protocol 9's Caps fields (all 0 with leases off: a front-end of 9 then stages nothing)
  lc.ablit_slots = (uint32_t)m.ablit_slots(), lc.ablit_print = m.ablit_print();  // with or without leases: the front-end names only the variants loaded
  if (o.leases) {
    lc.lease_max_bytes = o.lease_max_bytes, lc.lease_unit_bytes = m.pool_stats().number_bytes, lc.pull_window_bytes = pull::kWindowBytes;
    lc.text_frame_max_bytes = lease::text_frame_max((uint64_t)o.max_ctx), lc.linger_ms = 0;
  }
  Io io(o.socket, Frame(fe::kHelloEngine).add(&hi).add(o.name.data(), o.name.size()).take(), o.frame_stage_bytes, o.max_image_rows, lc, o.early);
  std::printf("serve: listening on %s (context %d, session store %.2f GiB, kept between requests %.2f GiB)\n",
              o.socket.c_str(), o.max_ctx, m.state_capacity() / 1073741824.0, budget / 1073741824.0);
  Server s(m, ring, wd, o, io, budget);
  s.install_zone_sources();
  s.load_kept();
  s.publish_held();
  s.loop();
  if (g_prof) CUDA_CHECK(cudaProfilerStop());
  std::printf("serve: stopped\n");
  return 0;
}

}  // namespace srv
