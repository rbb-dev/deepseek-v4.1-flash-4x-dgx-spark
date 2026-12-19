#pragma once
// The abliteration variants' fingerprint. Each --ablit file gets FNV-1a 64 over its bytes (read in the order the loader reads
// them, so the whole file), and the loaded set gets one 32-bit number from the slot count and the files' hashes in slot order.
// The engine sends it in CAPS (frontend_protocol.h ablit_print); the front end keeps the number its variant conversations were made
// under and forgets them when the engine's differs: a file replaced, a variant added or removed, or the slots in another order.
#include <cstddef>
#include <cstdint>

namespace ablit_print {

constexpr uint64_t kFnvBasis = 0xcbf29ce484222325ull;

// FNV-1a 64 of n bytes, continuing from `h` (the basis for a new hash)
inline uint64_t fnv1a64(const void* data, size_t n, uint64_t h = kFnvBasis) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
  return h;
}

// The set's fingerprint: 0 when no variant is loaded, never 0 otherwise
inline uint32_t set_print(const uint64_t* files, int n) {
  if (n <= 0) return 0;
  uint64_t h = fnv1a64(&n, sizeof n);
  for (int i = 0; i < n; ++i) h = fnv1a64(&files[i], sizeof files[i], h);
  const uint32_t v = (uint32_t)(h ^ (h >> 32));
  return v ? v : 1u;
}

}  // namespace ablit_print
