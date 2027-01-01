// rank 0's side of texts written ahead (host only)
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/frontend_protocol.h"

namespace aheadtext {

struct Text {
  uint64_t check = 0;
  uint32_t at = 0, serial = 0;
  std::vector<int32_t> ids;  // none: the request's text goes
};
using TextP = std::shared_ptr<const Text>;

enum class Parsed { kMalformed, kRefused, kTaken };
// A frame's payload. kRefused: *why says it, the connection goes on.
inline Parsed parse(const char* p, size_t size, int vocab, uint64_t* req_id, TextP* out, std::string* why) {
  fe::AheadHeader h;
  if (size < sizeof h) return Parsed::kMalformed;
  std::memcpy(&h, p, sizeof h);
  if (size != sizeof h + (uint64_t)h.n * 4) return Parsed::kMalformed;
  *req_id = h.req_id;
  auto t = std::make_shared<Text>();
  t->check = h.check, t->at = h.at, t->serial = h.serial;
  if (h.n > fe::kMaxAhead) return *why = std::to_string(h.n) + " words", Parsed::kRefused;
  if (h.at > (1u << 23)) return *why = "its place " + std::to_string(h.at), Parsed::kRefused;
  t->ids.resize(h.n);
  if (h.n) std::memcpy(t->ids.data(), p + sizeof h, (size_t)h.n * 4);
  for (const int32_t v : t->ids)
    if (v < 0 || v >= vocab) return *why = "the id " + std::to_string((uint32_t)v), Parsed::kRefused;
  if (fe::ahead_check(h.at, h.n, reinterpret_cast<const uint32_t*>(t->ids.data())) != h.check) return *why = "its check value", Parsed::kRefused;
  *out = std::move(t);
  return Parsed::kTaken;
}

// The texts that came for a connection's requests in flight, the newest of each. The caller holds the connection's lock.
class Box {
 public:
  void put(uint64_t req, TextP t) { v_[req] = std::move(t); }
  TextP take(uint64_t req) {
    const auto it = v_.find(req);
    if (it == v_.end()) return nullptr;
    TextP t = std::move(it->second);
    v_.erase(it);
    return t;
  }
  void forget(uint64_t req) { v_.erase(req); }

 private:
  std::map<uint64_t, TextP> v_;
};

// What a reply's steps took from its texts, by the step's rows (up to 16, 32, 64, 128)
struct Steps {
  int steps[4] = {}, words[4] = {}, held[4] = {}, voided = 0, used_up = 0;
  // A step that was read: took, its words of the text; now, what it did to the text
  void add(int step_rows, int count, int took, bool is_void, bool is_done) {
    if (took > 0) {
      const int b = step_rows <= 16 ? 0 : step_rows <= 32 ? 1 : step_rows <= 64 ? 2 : 3;
      ++steps[b], words[b] += took, held[b] += count - 1 < took ? count - 1 : took;
    }
    voided += is_void, used_up += is_done;
  }
  void merge(const Steps& o) {
    for (int b = 0; b < 4; ++b) steps[b] += o.steps[b], words[b] += o.words[b], held[b] += o.held[b];
    voided += o.voided, used_up += o.used_up;
  }
  std::string line() const {
    std::string s;
    for (int b = 0; b < 4; ++b) s += (b ? ", " : "") + std::to_string(16 << b) + ": " + std::to_string(steps[b]) + " (" + std::to_string(held[b]) + " of " + std::to_string(words[b]) + ")";
    return s;
  }
};

}  // namespace aheadtext
