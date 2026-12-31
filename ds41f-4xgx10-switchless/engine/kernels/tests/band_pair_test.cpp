// band_pair.h: two chunks in one band
// Control: -DPICO_BAND_ALONE places each chunk as if alone
#include "../band_pair.h"
#include <cstdio>
#include <string>
#include <vector>
static int bad = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) ++bad;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
int main() {
  const int sizes[][2] = {{4096, 4096}, {4096, 4095}, {4096, 4000}, {1792, 1792}, {1792, 1793}, {3584, 3000}, {2560, 1024}, {4096, 1025}, {64, 8}};
  for (const auto& s : sizes) {
    const int MA = s[0], MB = s[1];
    const dsk::BandPair p{MA, MB, MA / 4, ((MB + 3) / 4 + 7) & ~7};
    const int M = MA + MB, all = 4 * p.rows();
    std::vector<int> who(all, -1);
    int twice = 0, out = 0, other = 0, home = 0;
    for (int row = 0; row < M; ++row) {
      const int at = p.at(row);
      if (at < 0 || at >= all) { ++out; continue; }
      twice += who[at] >= 0, who[at] = row;
      const bool b = row >= MA;
      const int r = b ? row - MA : row, q = b ? p.QB : p.QA;
      other += at / p.rows() != r / q;                                    // the rank that owns it
      home += at % p.rows() != (b ? p.QA : 0) + r % q;                    // where that rank finds it again
    }
    const std::string name = std::to_string(MA) + " + " + std::to_string(MB) + " rows: ";
    check(!twice && !out, "red: " + name + "every row has a place of its own (" + std::to_string(twice) + " shared, " + std::to_string(out) + " outside)");
    check(!other && !home, "red: " + name + "each in its owner's part, chunk 0 first");
    std::vector<int> seen(M);
    int off = 0, big = 0;
    for (int j = 0; j < 4 * p.tiles(128); ++j) {
      const dsk::BandPair::Tile t = p.tile(j, 128);
      big += t.n > 128;
      for (int i = 0; i < t.n; ++i) ++seen[t.row + i], off += p.at(t.row + i) != t.at + i;
    }
    int once = 0;
    for (const int n : seen) once += n == 1;
    check(once == M && !off && !big, "red: " + name + "the shared expert's tiles hold every row once, at its place");
  }
  std::printf(bad ? "band_pair_test FAILED\n" : "band_pair_test passed\n");
  return bad != 0;
}
