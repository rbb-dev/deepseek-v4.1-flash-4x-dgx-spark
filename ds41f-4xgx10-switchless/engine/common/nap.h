#pragma once
// A wait for another agent's store (the GPU's, the NIC's, another thread's) with the core's clock stopped instead of a read in a loop:
// DSGB10_SPIN_NAP=1, set by the served defaults, off elsewhere. The word is loaded with the exclusive monitor armed on its line (LDAXR); if it still holds what the
// caller saw, WFET sleeps the core until a store to the line, an event, an interrupt or the deadline. The kernel does not deschedule the
// thread, so none of an idle state's wake-up time is paid. A nap may end at any time: the caller reads all its conditions again after it,
// and a condition the nap does not watch is seen at most kMaxUs late.
// A CPU without WFET (FEAT_WFxT), or any other architecture, reads in a loop as before.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__aarch64__)
#include <sys/auxv.h>
#endif

namespace nap {

inline constexpr unsigned kMaxUs = 50;

// the switch's text: set and not "0" (nor empty)
inline bool asked(const char* v) { return v && *v && std::strcmp(v, "0") != 0; }

// the virtual counter's ticks in `us` microseconds at `hz` ticks a second
inline constexpr uint64_t ticks_at(uint64_t hz, unsigned us) { return hz / 1000 * us / 1000; }

#if defined(__aarch64__)
inline uint64_t counter() {
  uint64_t v;
  asm volatile("mrs %0, cntvct_el0" : "=r"(v));
  return v;
}
inline uint64_t counter_hz() {
  uint64_t v;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(v));
  return v;
}
// HWCAP2_WFXT, and a counter that says its rate (a deadline of 0 ticks would be a spin)
inline bool available() { return (getauxval(AT_HWCAP2) & (1ul << 31)) != 0 && ticks_at(counter_hz(), kMaxUs) > 0; }
#else
inline bool available() { return false; }
#endif

inline bool on() {
  static const bool b = asked(std::getenv("DSGB10_SPIN_NAP")) && available();
  return b;
}

// One nap while *p holds `seen`, at most `us` microseconds. Nothing between the load and the WFET touches memory: a store there could
// clear the monitor. The monitor is cleared only on the path that did not wait.
template <class T>
inline void once(const T* p, T seen, unsigned us = kMaxUs) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8);
#if defined(__aarch64__)
  const uint64_t until = counter() + ticks_at(counter_hz(), us);
  T v;
  if constexpr (sizeof(T) == 8) {
    asm volatile(
        "ldaxr %x[v], [%[p]]\n cmp %x[v], %x[s]\n b.ne 1f\n"
        "msr s0_3_c1_c0_0, %x[t]\n b 2f\n"  // WFET, by its encoding: no -march needed
        "1: clrex\n 2:"
        : [v] "=&r"(v) : [p] "r"(p), [s] "r"(seen), [t] "r"(until) : "memory", "cc");
  } else {
    asm volatile(
        "ldaxr %w[v], [%[p]]\n cmp %w[v], %w[s]\n b.ne 1f\n"
        "msr s0_3_c1_c0_0, %x[t]\n b 2f\n"
        "1: clrex\n 2:"
        : [v] "=&r"(v) : [p] "r"(p), [s] "r"(seen), [t] "r"(until) : "memory", "cc");
  }
#else
  (void)p, (void)seen, (void)us;
#endif
}

// Ends the naps of every core, after the caller's store is visible: for a waiter that watches another word. The event stays pending on
// a core that is about to nap, so a store between its check and its nap is not missed.
inline void signal() {
#if defined(__aarch64__)
  asm volatile("dsb ishst\n sev" : : : "memory");
#endif
}

}  // namespace nap
