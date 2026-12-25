// One call on a stack of its own that can pause in the middle and go on later, on the same thread.
// Adapted from ds41-fast (include/ds41_prefill_slice.hpp, MIT).
#pragma once

#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

namespace model {

class Coroutine {
 public:
  Coroutine() = default;
  Coroutine(const Coroutine&) = delete;
  Coroutine& operator=(const Coroutine&) = delete;
  ~Coroutine() {
    if (stack_) ::munmap(stack_, bytes_);
  }
  bool paused() const { return state_ == kPaused; }
  bool reserve() { return ensure_stack(); }  // the stack's addresses, ahead of the first call; its memory comes as it is touched
  // Runs `body` to its first pause() or its return; false: one is paused already, or there is no stack.
  bool start(std::function<void()> body) {
    if (state_ == kPaused || !ensure_stack() || ::getcontext(&in_) != 0) return false;
    body_ = std::move(body);
    in_.uc_stack.ss_sp = static_cast<char*>(stack_) + guard_;
    in_.uc_stack.ss_size = bytes_ - guard_;
    in_.uc_link = nullptr;
    const uint64_t self = (uint64_t) reinterpret_cast<uintptr_t>(this);
    ::makecontext(&in_, reinterpret_cast<void (*)()>(&Coroutine::entry), 2, (unsigned)(self >> 32), (unsigned)self);
    enter();
    return true;
  }
  bool resume() {
    if (state_ != kPaused) return false;
    enter();
    return true;
  }
  // Called by the body: back to whoever started or resumed it.
  void pause() {
    state_ = kPaused;
    ::swapcontext(&in_, &out_);
  }

 private:
  enum State { kIdle, kRunning, kPaused };
  static void entry(unsigned hi, unsigned lo) {
    auto* self = reinterpret_cast<Coroutine*>((uintptr_t)(((uint64_t)hi << 32) | lo));
    self->body_();
    self->state_ = kIdle;
    ::setcontext(&self->out_);
  }
  void enter() {
    state_ = kRunning;
    ::swapcontext(&out_, &in_);
    if (state_ == kIdle) body_ = nullptr;
  }
  bool ensure_stack() {
    if (stack_) return true;
    guard_ = (size_t)::sysconf(_SC_PAGESIZE);
    bytes_ = ((size_t)8 << 20) + guard_;  // committed as it is touched
    void* p = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    if (::mprotect(p, guard_, PROT_NONE) != 0) {
      ::munmap(p, bytes_);
      return false;
    }
    stack_ = p;
    return true;
  }
  ucontext_t out_{}, in_{};
  std::function<void()> body_;
  void* stack_ = nullptr;
  size_t bytes_ = 0, guard_ = 0;
  State state_ = kIdle;
};

}  // namespace model
