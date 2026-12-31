#pragma once
// The mHC boundary's rows a block and blocks fetched ahead,
// by the rows of the call
namespace dsk {
struct HcForm {
  int rows, ahead;
};
// two: two boundaries in one (sub0). y: the stream is written
constexpr HcForm hc_form(int rows, bool two, bool y) {
  constexpr HcForm few{16, 4}, many{32, 2};
  if (rows > 48 * 16 && rows < 2 * 48 * 16) return many;  // of 48 SMs some would hold two blocks of 16 rows, some one
  return two || y || rows <= 3584 ? few : many;
}
}  // namespace dsk
