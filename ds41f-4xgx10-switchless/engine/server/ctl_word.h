// Rank 0's control word, 64 bits. Low half: bit 0 ends a
// single run, bit 31 is the pause (kCtlPause), bit 30 a ride
// (kLend). High half: bit 32 + k ends entry k of a batch run
// (its place in the run, never its slot).
// It is read when a step's sample kernel runs, goes round in
// the sampler's exchange and comes back in SampleOut::ctl and
// ::ctl_hi: every rank reads the same word in the same step.
// Host only (tests/ctl_word_test.cpp).
#pragma once

#include <cstdint>

namespace ctlw {

constexpr int kEntries = 32;     // entries with a cancel bit
constexpr int kEntryShift = 32;  // entry k's bit is 1 << (kEntryShift + k)
constexpr uint32_t kLend = 1u << 30;  // a toggle (lend_ride.h)
constexpr uint64_t kLowMask = 0x00000000FFFFFFFFull;
constexpr uint64_t kEntryMask = 0xFFFFFFFF00000000ull;

constexpr uint64_t entry_bit(int k) { return (k >= 0 && k < kEntries) ? 1ull << (kEntryShift + k) : 0ull; }
constexpr bool entry_set(uint64_t w, int k) { return (w & entry_bit(k)) != 0; }
constexpr uint32_t low(uint64_t w) { return (uint32_t)(w & kLowMask); }
constexpr uint32_t high(uint64_t w) { return (uint32_t)(w >> 32); }
constexpr uint64_t join(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32) | lo; }
// The word of a step's output (ops::SampleOut: ctl, ctl_hi).
template <class Out>
constexpr uint64_t of(const Out& o) {
  return join(o.ctl, o.ctl_hi);
}

}  // namespace ctlw
