#pragma once
// one encode an image: what is encoding is listed at each look
#include <cstdint>
#include <vector>

#include "model/img_results.h"

namespace imgtwin {

// a queued job or an image between its blocks
struct Made {
  uint64_t req;
  int image;
  model::imgres::Key key;
};

// k is being encoded for another request, or for another image of this one
inline bool made_elsewhere(const std::vector<Made>& now, const model::imgres::Key& k, uint64_t req, int image) {
  for (const Made& m : now)
    if (!(m.req == req && m.image == image) && m.key == k) return true;
  return false;
}

// how many of [first, first + count) one encode takes: stops before a repeat or a busy one
template <class KeyOf, class Busy>
int unit_upto(int first, int count, KeyOf&& key_of, Busy&& busy) {
  for (int k = 0; k < count; ++k) {
    if (k && busy(first + k)) return k;
    for (int j = 0; j < k; ++j)
      if (key_of(first + j) == key_of(first + k)) return k;
  }
  return count;
}

}  // namespace imgtwin
