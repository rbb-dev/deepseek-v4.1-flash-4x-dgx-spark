// DSGB10_MOE_RSV_SM: its values (host only, no GPU; tested by model/tests/exact_rule_test.cpp). kernels/moe.cu reads it through this at its
// first call; server/main.cpp refuses a start whose value is outside it (model/exact_rule.h, env_error), so a mistyped value never runs as
// another one. The setting changes only how many blocks the MoE up kernels' persistent grid launches (they take their tasks from a queue or
// by a stride of the grid, and every output is made by one task whichever block takes it), so the bytes are the same and no collective
// depends on it: the four ranks need not agree.
//
//   DSGB10_MOE_RSV_SM   0 (or unset)  the up kernels launch every block that fits (MoeCfg::up_grid 0)
//                       1 to 8        they launch that many SMs' worth of blocks fewer, for the work beside them (the exchanges' copy kernels,
//                                     the weight prefetch); an explicit MoeCfg::up_grid is never changed
#pragma once

namespace dsk::moersv {

// Unset or empty means 0. Otherwise a single digit 0 to 8; -1 when the text is not a valid value.
inline int value(const char* e) {
  if (!e || !*e) return 0;
  if (e[1] == 0 && e[0] >= '0' && e[0] <= '8') return e[0] - '0';
  return -1;
}

}  // namespace dsk::moersv
