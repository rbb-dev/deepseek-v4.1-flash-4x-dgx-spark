#pragma once
// The rows of two chunks in one band (down_band.cuh): by rank,
// chunk 0's, then chunk 1's
#if defined(__CUDACC__)
#define BAND_HD __host__ __device__ __forceinline__
#else
#define BAND_HD inline
#endif
namespace dsk {
// Rows a rank, of one group of rows: 8,192 in all.
constexpr int kBandGroup = 2048;
struct BandPair {
  int MA, MB, QA, QB;  // the chunks' rows; the rows of each a rank owns
  struct Tile {
    int row, at, n;  // its first row, that row's place, its rows (0 or less: none)
  };
  BAND_HD int rows() const { return QA + QB; }  // a rank's part of the band
  BAND_HD int at(int row) const {
#ifdef PICO_BAND_ALONE  // test only
    return row >= MA ? row - MA : row;
#else
    const bool b = row >= MA;
    const int r = b ? row - MA : row, q = b ? QB : QA, k = r / q;
    return k * rows() + (b ? QA : 0) + r - k * q;
#endif
  }
  // The shared expert's tiles of t rows: a rank's count; tile j
  BAND_HD int tiles(int t) const { return (QA + t - 1) / t + (QB + t - 1) / t; }
  BAND_HD Tile tile(int j, int t) const {
    const int na = (QA + t - 1) / t, per = tiles(t), k = j / per, i = j % per;
    const bool b = i >= na;
    const int i0 = (b ? i - na : i) * t, q = b ? QB : QA, first = k * q + i0, left = (b ? MB : MA) - first;
    const int most = t < q - i0 ? t : q - i0;
    return {(b ? MA : 0) + first, k * rows() + (b ? QA : 0) + i0, most < left ? most : left};
  }
};
}  // namespace dsk
