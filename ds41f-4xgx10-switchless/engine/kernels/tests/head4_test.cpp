// The two 4-bit planes of the head (kernels/head4.h): every weight of random rows, of rows with zeros, with one large value and with very small ones, read back from
// the place and in the order the MMA takes it, on both planes; what the planes leave is exactly the encoder's rest; a level times a scale is a bf16 number; the
// bounds are above the rests they stand for. Host only.
#include <cstdio>
#include <random>
#include <vector>

#include "kernels/head4.h"

using namespace head4;

int main() {
  std::mt19937_64 g(5);
  std::normal_distribution<float> n(0.f, 0.02f);
  auto bf = [](float f) { return val((bits(f) + 0x8000) & 0xFFFF0000u); };
  int bad = 0;
  double left1 = 0, left2 = 0;
  constexpr int kRows = 400;
  for (int v = 0; v < kRows; ++v) {
    std::vector<float> w(kDim), r1(kDim), r2(kDim);
    for (float& x : w) x = bf(n(g) * (v % 7 == 3 ? 1e-4f : 1.f));
    if (v == 9) std::fill(w.begin(), w.begin() + 64, 0.f);
    if (v == 10) w[77] = 0.90234375f;
    std::vector<uint8_t> tile(kTileBytes), row(kRowBytes);
    const int c = v & 7;
    for (int b = 0; b < kBlocks; ++b) {
      const Block p1 = encode(&w[(size_t)b * 32], &r1[(size_t)b * 32]), p2 = encode(&r1[(size_t)b * 32], &r2[(size_t)b * 32]);
      const int s = b >> 3, j = (b >> 2) & 1, word = b & 3;
      for (int t = 0; t < 4; ++t) memcpy(&tile[(size_t)tile_nibbles(c, s, j, t) + 4 * word], &p1.word[t], 4), memcpy(&row[(size_t)row_nibbles(s, j, t) + 4 * word], &p2.word[t], 4);
      for (int q = 0; q < 2; ++q) tile[(size_t)tile_scales(c, s) + (b & 7) * 2 + q] = p1.scale[q], row[(size_t)row_scales(s) + (b & 7) * 2 + q] = p2.scale[q];
    }
    double W = 0, R1 = 0, R2 = 0;
    for (int k = 0; k < kDim; ++k) {
      W += (double)w[k] * w[k], R1 += (double)r1[k] * r1[k], R2 += (double)r2[k] * r2[k];
      int word, scale, pair, e;
      uint32_t q, u[4];
      row_place(k, word, scale, pair, e);
      memcpy(&q, &row[word], 4);
      bad += r1[k] - row_value(q, row[scale], pair, e) != r2[k];
      // the coarse plane as the MMA sees it: k16 step i of the half, pair b0 or b1
      const int i = (k & 127) >> 4, t = ((k & 15) >> 1) & 3, half = (k & 15) >> 3;
      memcpy(&q, &tile[(size_t)tile_nibbles(c, k >> 8, (k >> 7) & 1, t) + 4 * (i >> 1)], 4);
      unpack(q, u);
      const uint32_t p = u[2 * (i & 1) + half], code = tile[(size_t)tile_scales(c, k >> 8) + ((k & 255) >> 4)];
      const float level = val((k & 1 ? p >> 16 : p & 0xFFFF) << 16), s = scale_f(code);
      bad += w[k] - level * s != r1[k];
      bad += val(scale_x2(code) << 16) != s || val(scale_x2(code) & 0xFFFF0000u) != s || bf(level * s) != level * s;
    }
    const double nw = std::sqrt(W), n1 = std::sqrt(R1), n2 = std::sqrt(R2);
    left1 += n1 / nw, left2 += n2 / nw;
    bad += !(bound1(nw, n1) > n1) || !(bound2(nw, n1, n2) > n2);
  }
  std::printf("head4_test: %d rows, %d failures; of a row's norm the coarse plane leaves %.2f %%, both %.3f %%\n", kRows, bad, 100 * left1 / kRows, 100 * left2 / kRows);
  return bad != 0;
}
