// hc_form.h
#include "kernels/hc_form.h"
#include <cstdio>
int main() {
  struct Want {
    int rows;
    bool two, y;
    int form;  // rows a block hc_form should take
  };
  constexpr Want want[] = {
      {448, false, false, 16}, {768, false, false, 16}, {896, false, false, 32}, {1024, false, false, 32}, {1280, false, false, 32}, {1792, false, false, 16},
      {1933, false, false, 16}, {2048, false, false, 16}, {3072, false, false, 16}, {4095, false, false, 32}, {4096, false, false, 32}, {264, true, true, 16},
      {448, true, true, 16}, {640, true, true, 16}, {768, true, true, 16}, {896, true, true, 32}, {1024, true, true, 32}, {1280, true, true, 32},
      {1792, true, true, 16}, {1933, true, true, 16}, {2048, true, true, 16}, {3072, true, true, 16}, {4095, true, true, 16}, {4096, true, true, 16},
      {32, false, true, 16}, {128, false, true, 16}, {352, false, true, 16}, {500, false, true, 16}, {640, false, true, 16}, {832, false, true, 32},
      {896, false, true, 32}, {2048, false, true, 16}, {8192, false, true, 16}};
  int bad = 0, odd = 0;
  for (const Want& w : want) {
    const dsk::HcForm f = dsk::hc_form(w.rows, w.two, w.y);
    const bool ok = f.rows == w.form && f.ahead == (w.form == 16 ? 4 : 2);
    bad += !ok, std::printf("%s %d rows%s%s: %d a block, %d ahead\n", ok ? "ok  " : "FAIL", w.rows, w.two ? ", two in one" : "", w.y ? "" : ", not written", f.rows, f.ahead);
  }
  for (int rows = 1; rows <= 16384; ++rows)
    for (int k = 0; k < 4; ++k) {
      const dsk::HcForm f = dsk::hc_form(rows, k & 1, k & 2);
      odd += (f.rows != 16 && f.rows != 32) || f.ahead < 0 || f.ahead > 16;  // the forms two in one has
    }
  std::printf("%s every size has a form that exists (%d)\n", odd ? "FAIL" : "ok  ", odd);
  std::printf(bad + odd ? "hc_form_test FAILED\n" : "hc_form_test passed\n");
  return bad + odd != 0;
}
