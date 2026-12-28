// Two 4-bit planes of the vocabulary head and their error bounds (the certified head's coarse reads: model/head4.cu). Host and device share every function.
// The codec, the layout and the two-stage bound are ds41-fast's (knapcio, MIT: include/ds41_lmhead_g16.hpp), on this engine's tiles of the raw head.
//
//   w = A1 + A2 + r2      A1: the coarse plane, A2: a 4-bit plane of w - A1
//   |y - x.A1| <= |x| b1[v]              read for every vocabulary row v: 2,880 bytes a row
//   |y - x.A1 - x.A2| <= |x| b2[v]       for the rows the first bound leaves: 2,880 bytes a row
// y is the exact head kernel's fp32 logit.
//
// Sixteen weights in a row share a scale s and hold a sign and one of eight levels, value = +-level * s. The levels {1, 3, 5, 7, 9, 11, 14, 18} have at most four
// significant bits and so does s: level * s is a bf16 number, the MMA multiplies the decoded weight itself. On weights of a normal distribution the plane leaves
// 7.2 % of a row's norm (an evenly spaced 4-bit grid 8.1 %, e2m1 with one scale for 32 values 12.5 %).
//
// mma.m16n8k16 takes for lane l of a warp column l >> 2 and the k pairs {2t, 2t + 1}, {8 + 2t, 9 + 2t} (t = l & 3). The nibbles lie in that order: a lane loads its own
// operands with one 16-byte load for 128 columns, and nothing is staged.
//   coarse   tiles of 8 rows, 20 steps of 1,152 bytes (256 columns): [8 rows][16 scales], then 2 x 512 bytes of nibbles
//   fine     rows of 2,880 bytes: 320 scales, then 40 x 64 bytes of nibbles
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define H4_HD __host__ __device__ __forceinline__
#else
#define H4_HD inline
#endif

namespace head4 {

constexpr int kDim = 5120, kGroup = 16, kTileRows = 8, kSteps = kDim / 256;
constexpr int kStepBytes = 8 * 16 + 2 * 512, kTileBytes = kSteps * kStepBytes, kRowBytes = kDim / kGroup + kDim / 2;
constexpr int kBlocks = kDim / 32;  // the encoder's unit: 32 columns, a word for each of 4 lanes
static_assert(kTileBytes == kTileRows * kRowBytes);
constexpr size_t plane_bytes(int rows) { return (size_t)rows * kRowBytes; }  // of either plane, rows a multiple of 8

H4_HD uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
H4_HD float val(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
// prmt.b32: byte i of the result is byte sel[i] of {b, a} (no selector here asks for a sign)
H4_HD uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
  return __byte_perm(a, b, sel);
#else
  const uint64_t v = (uint64_t)b << 32 | a;
  uint32_t d = 0;
  for (int i = 0; i < 4; ++i) d |= (uint32_t)((v >> (8 * ((sel >> (4 * i)) & 7))) & 0xFF) << (8 * i);
  return d;
#endif
}

// ---- scales: code c is (8 + (c & 7)) 2^((c >> 3) - 35), 2^-32 to 0.9375
constexpr uint32_t kScaleBase = 0x2F80u;  // 2^-32 in bf16
H4_HD uint32_t scale_x2(uint32_t code) { return code * 0x00100010u + kScaleBase * 0x00010001u; }  // twice in a word, as bf16
H4_HD float scale_f(uint32_t code) { return val(((code << 4) + kScaleBase) << 16); }

// ---- levels
H4_HD float level_f(uint32_t i) { return (float)(i < 6 ? 2 * i + 1 : i == 6 ? 14 : 18); }
H4_HD uint32_t level_of(float a) {  // the nearest to a = |w| / s
  return (uint32_t)(a > 2.f) + (a > 4.f) + (a > 6.f) + (a > 8.f) + (a > 10.f) + (a > 12.5f) + (a > 16.f);
}

// ---- a word: 8 weights, 4 pairs p for the MMA. Element e of pair p: its level in bits 4 (2p + e) to + 2, its sign in bit 4p + 3 + 16e
H4_HD uint32_t pack(int pair, int e, uint32_t level, uint32_t neg) { return level << (4 * (2 * pair + e)) | neg << (4 * pair + 3 + 16 * e); }
H4_HD void unpack(uint32_t w, uint32_t (&p)[4]) {  // the pairs as two bf16 levels each
  constexpr uint32_t lo0 = 0xE0A04080u, lo1 = 0x90603010u, hi0 = 0x4040403Fu, hi1 = 0x41414141u;  // the levels' low and high bytes
  const uint32_t c = w & 0x77777777u, d = c >> 16;
  const uint32_t l0 = prmt(lo0, lo1, c), h0 = prmt(hi0, hi1, c), l1 = prmt(lo0, lo1, d), h1 = prmt(hi0, hi1, d);
  p[0] = prmt(l0, h0, 0x5140u) | ((w << 12) & 0x80008000u);
  p[1] = prmt(l0, h0, 0x7362u) | ((w << 8) & 0x80008000u);
  p[2] = prmt(l1, h1, 0x5140u) | ((w << 4) & 0x80008000u);
  p[3] = prmt(l1, h1, 0x7362u) | (w & 0x80008000u);
}

// ---- places: s the step of 256 columns, j its half, t = lane & 3, c = lane >> 2 (the tile's row). Word i >> 1 of a lane's 16 bytes holds the pairs b0, b1 of
// k16 step i in p = 2 (i & 1) and 2 (i & 1) + 1
H4_HD int tile_scales(int c, int s) { return s * kStepBytes + c * 16; }
H4_HD int tile_nibbles(int c, int s, int j, int t) { return s * kStepBytes + 128 + j * 512 + (c * 4 + t) * 16; }
H4_HD int row_scales(int s) { return s * 16; }
H4_HD int row_nibbles(int s, int j, int t) { return kDim / kGroup + (2 * s + j) * 64 + t * 16; }
// column k of a fine row: the byte offsets of its word and of its scale, its pair and element in the word
H4_HD void row_place(int k, int& word, int& scale, int& pair, int& e) {
  const int i = k & 15, g = (k >> 4) & 1;
  word = row_nibbles(k >> 8, (k >> 7) & 1, (i >> 1) & 3) + ((k >> 5) & 3) * 4, scale = k >> 4, pair = 2 * g + (i >> 3), e = i & 1;
}
H4_HD float row_value(uint32_t word, uint32_t scale, int pair, int e) {
  const float a = level_f((word >> (4 * (2 * pair + e))) & 7) * scale_f(scale);
  return (word >> (4 * pair + 3 + 16 * e)) & 1 ? -a : a;
}

// ---- x as the MMA's fragments: 2 words a lane and step for up to 8 rows (a0, a2), 4 (a0 to a3) for 16. The index of a pair of row m
H4_HD int frag(int words, int m, int step, int half, int t) { return (step * 32 + (m & 7) * 4 + t) * words + half * (words / 2) + (m >> 3); }

// ---- the encoder
struct Block {
  uint32_t word[4];  // of lane t, for these 32 columns
  uint8_t scale[2];  // a group each
};
// The least squares among the nine codes from the one that clips nothing down
H4_HD uint32_t encode_group(const float* w, float* rest, uint32_t* level, uint32_t* neg) {
  float top = 0.f;
  for (int i = 0; i < kGroup; ++i) top = fmaxf(top, fabsf(w[i]));
  const uint32_t need = bits(top * (1.f / 18.f));
  int c1 = (int)(need >> 20) - (int)(kScaleBase >> 4) + ((need & 0xFFFFF) != 0);
  c1 = c1 < 0 ? 0 : c1 > 255 ? 255 : c1;
  uint32_t best = (uint32_t)c1;
  float least = val(0x7F800000u);
  for (int c = c1; c >= 0 && c >= c1 - 8; --c) {
    const float s = scale_f((uint32_t)c), inv = 1.f / s;
    float err = 0.f;
    for (int i = 0; i < kGroup; ++i) {
      const float a = fabsf(w[i]) * inv, d = a - level_f(level_of(a));
      err += d * d;
    }
    err *= s * s;
    if (err < least) least = err, best = (uint32_t)c;
  }
  const float s = scale_f(best), inv = 1.f / s;
  for (int i = 0; i < kGroup; ++i) {
    level[i] = level_of(fabsf(w[i]) * inv), neg[i] = w[i] < 0.f;
    const float q = level_f(level[i]) * s;
    rest[i] = w[i] - (neg[i] ? -q : q);  // exact: both are multiples of a unit no smaller than 2^-24 of the larger
  }
  return best;
}
H4_HD Block encode(const float* w, float* rest) {  // 32 columns in a row; rest = w - decoded
  Block b{};
  for (int g = 0; g < 2; ++g) {
    uint32_t level[kGroup], neg[kGroup];
    b.scale[g] = (uint8_t)encode_group(w + g * kGroup, rest + g * kGroup, level, neg);
    for (int i = 0; i < kGroup; ++i) b.word[(i >> 1) & 3] |= pack(2 * g + (i >> 3), i & 1, level[i], neg[i]);
  }
  return b;
}

// ---- the bounds, from the norms of w, r1 = w - A1 and r2. Cauchy-Schwarz on what the plane leaves, and for each kernel's fp32 sums K 2^-21 of sum |a b| (as the
// certified head's FP8 form takes it, eight times the bound of a plain sum): |A1| <= |w| + |r1|, |A2| <= |r1| + |r2|
H4_HD float up(double b) { return nextafterf((float)b, INFINITY); }
H4_HD float bound1(double w, double r1) { return up(1.001 * (r1 + kDim * 0x1p-21 * (2 * w + r1))); }
H4_HD float bound2(double w, double r1, double r2) { return up(1.001 * (r2 + kDim * 0x1p-21 * (2 * w + 2 * r1 + r2))); }

}  // namespace head4
