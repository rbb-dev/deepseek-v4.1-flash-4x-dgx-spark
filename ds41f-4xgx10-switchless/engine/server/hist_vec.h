// A session's token ids and its images (serve.cpp's Session::hist and Session::img; host only: no engine state; tested by tests/hist_vec_test.cpp). Both are read like a
// const vector and changed only through the calls below, and every one of them moves the version: a value computed from the data (lcp_memo.h) is stale once it has moved.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "server/ids_mem.h"

namespace histvec {

template <class T>
class Tracked {
 public:
  Tracked() = default;
  // A move takes the data. The version goes with it, and the source, now empty, moves its own.
  Tracked(Tracked&& o) noexcept : v_(std::move(o.v_)), ver_(o.ver_) { o.emptied(); }
  // The target's version passes both, so that it never names two contents.
  Tracked& operator=(Tracked&& o) noexcept {
    if (this == &o) return *this;
    v_ = std::move(o.v_), ver_ = std::max(ver_, o.ver_) + 1;
    o.emptied();
    return *this;
  }
  Tracked(const Tracked&) = delete;  // a copy assigned back would take the version with it
  Tracked& operator=(const Tracked&) = delete;

  // ---- reading
  const std::vector<T>& vec() const { return v_; }
  operator const std::vector<T>&() const { return v_; }
  size_t size() const { return v_.size(); }
  bool empty() const { return v_.empty(); }
  const T* data() const { return v_.data(); }
  const T& operator[](size_t i) const { return v_[i]; }
  auto begin() const { return v_.begin(); }
  auto end() const { return v_.end(); }
  uint64_t version() const { return ver_; }  // it only grows

  // ---- changing: each is the vector's own call (growth and capacity included: idsmem::held_bytes counts it), then the version
  void push_back(const T& x) { v_.push_back(x), ++ver_; }
  template <class It>
  void append(It first, It last) { v_.insert(v_.end(), first, last), ++ver_; }
  template <class It>
  void assign(It first, It last) { v_.assign(first, last), ++ver_; }
  Tracked& operator=(const std::vector<T>& x) { return v_ = x, ++ver_, *this; }
  Tracked& operator=(std::vector<T>&& x) { return v_ = std::move(x), ++ver_, *this; }
  void resize(size_t n) { v_.resize(n), ++ver_; }
  void release() { idsmem::free_history(&v_), ++ver_; }  // the buffer freed, its pages returned first (token ids only)

 private:
  void emptied() { v_.clear(), ++ver_; }
  std::vector<T> v_;
  uint64_t ver_ = 0;
};

// A session's ids leave memory (the disk tier's pieces hold them): their count is kept, the flag set and the buffer freed here and nowhere else, so that the session's
// length cannot disagree with the flag. S has `hist`, `ids_out` and `ids_n` as Session does.
template <class S>
inline void ids_leave(S& s) {
  s.ids_n = s.hist.size(), s.ids_out = true;
  s.hist.release();
}
// ... and come back: the history is what was read.
template <class S>
inline void ids_return(S& s, std::vector<int32_t>&& v) {
  s.hist = std::move(v);
  s.ids_out = false, s.ids_n = 0;
}

// The version of what a prompt is compared with. Both counts only grow, so their sum moves with a change of either and never names two contents.
template <class S>
inline uint64_t version_of(const S& s) { return s.hist.version() + s.img.version(); }

}  // namespace histvec
