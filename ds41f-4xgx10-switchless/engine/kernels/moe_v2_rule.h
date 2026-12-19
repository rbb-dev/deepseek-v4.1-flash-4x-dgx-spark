// DSGB10_MOE_UP_V2 and DSGB10_MOE_DN_V2: their values (host only, no GPU; tested by model/tests/exact_rule_test.cpp). kernels/moe.cu reads
// them through this at its first call; server/main.cpp refuses a start whose value is outside it (model/exact_rule.h, env_error), so a
// mistyped value never runs as another one. Both settings give the same bits as the kernels they replace (the same MMAs on the same
// operands, summed in the same order), so the four ranks need not agree on them and no collective depends on them.
//
//   DSGB10_MOE_UP_V2   0 (or unset)  steps of 1 to 8 rows run k_moe_up (its scale-code build)
//                      1             they run k_moe_up_v2 where the weights carry the scale code
//   DSGB10_MOE_DN_V2   0 (or unset)  a step of 1 row runs k_moe_down (its scale-code build, 4 warps a block)
//                      1             it runs k_moe_down_v2 where the weights carry the scale code
// The same parser reads three more settings, of kernels of a third form (kernels/moe.cu moe_alt_state), each with the same two values and
// the same bits: DSGB10_MOE_DN54 (the down kernel of steps of 2 to 4 rows: k_moe_down_v2_54), DSGB10_MOE_UP_R16B (the up kernel of steps of
// 9 to 11 rows: k_moe_up_r16's OPT build) and DSGB10_MOE_FUSED16 (the up and down kernels of steps of 12 to 16 rows in one launch:
// k_moe_fused_r16), each only where the weights carry the scale code.
#pragma once

namespace dsk::moev2 {

// Unset or empty means 0. Otherwise 0 or 1; -1 when the text is not a valid value.
inline int flag(const char* e) {
  if (!e || !*e) return 0;
  if (e[1] == 0 && (e[0] == '0' || e[0] == '1')) return e[0] - '0';
  return -1;
}

}  // namespace dsk::moev2
