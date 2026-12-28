// model/own_rows.h: every rank's plan put together, against the whole: each rank gets exactly its rows and cells, bit for bit, and little more is sent.
#include "model/own_rows.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace own = model::own;
static int checks = 0, fails = 0;
static void check(bool ok, const char* what) {
  ++checks;
  if (!ok) ++fails, std::printf("FAIL %s\n", what);
}

int main() {
  std::mt19937 g(7);
  constexpr int kVocab = 1000;
  auto part_of = [](int t) { return t / (kVocab / 4); };
  for (const int M : {1, 3, 64, 1000, 4096})
    for (const int skew : {0, 1, 2}) {  // tokens spread; all of one rank; mostly of one
      const int Q = (M + 3) / 4;
      std::vector<int32_t> tok(M);
      for (auto& t : tok) t = skew == 1 ? (int)(g() % 250) : skew == 2 && g() % 8 ? 500 + (int)(g() % 250) : (int)(g() % kVocab);
      std::vector<std::vector<int32_t>> send(4, std::vector<int32_t>(4 * Q + 4, 12345)), from(4, std::vector<int32_t>(Q, -9));
      int most[4];
      for (int r = 0; r < 4; ++r) most[r] = own::token_rows(tok.data(), M, Q, r, kVocab, part_of, send[r].data(), from[r].data());
      bool same = true, right = true;
      for (int r = 0; r < 4; ++r) {
        same = same && most[r] == most[0] && most[r] <= Q;
        for (int t = 0; r * Q + t < std::min(M, (r + 1) * Q); ++t) {  // received: rank k's list for r at k most
          const int f = from[r][t], k = f / most[r], s = f % most[r];
          right = right && send[k][(size_t)r * most[k] + s] == tok[r * Q + t];
        }
      }
      check(same, "tokens: every rank exchanges the same number of rows, never more than a quarter of the pass");
      check(right, "tokens: every row of a rank comes from the list of the rank that holds it");
      bool once = true;
      for (int r = 0; r < 4; ++r)
        for (int d = 0; d < 4; ++d) {
          std::vector<int32_t> l(send[r].begin() + d * most[r], send[r].begin() + (d + 1) * most[r]);
          l.erase(std::remove(l.begin(), l.end(), -1), l.end());
          for (const int t : l) once = once && part_of(t) == r;
          std::sort(l.begin(), l.end());
          once = once && std::adjacent_find(l.begin(), l.end()) == l.end();
        }
      check(once, "tokens: a rank sends rows of its own shard, each once to a rank");
    }
  for (const int M : {1, 5, 64, 1000, 4096})
    for (const int skew : {0, 1})
      for (const int repeat : {0, 1}) {  // positions of a few kinds; all apart
        constexpr int kCols = 24, kRec = 264, kWidth = 2 * kCols;
        const int Q = (M + 3) / 4;
        // a position's cells: made from its kind; a cell's record: its number, over and over
        std::vector<uint32_t> ids((size_t)M * kWidth);
        for (int i = 0; i < M; ++i) {
          const uint32_t kind = repeat ? g() % (1 + M / 3) : (uint32_t)i;
          for (int c = 0; c < kWidth; ++c) ids[(size_t)i * kWidth + c] = kind * 48 + c;
        }
        const std::vector<uint32_t> whole = ids;
        std::vector<std::vector<int32_t>> row(4, std::vector<int32_t>(Q, -7));
        int first[4][5];
        std::vector<uint32_t> packed;
        bool same = true;
        for (int r = 0; r < 4; ++r) {
          ids = whole;
          own::distinct(ids.data(), M, kWidth, Q, r, row[r].data(), first[r]);
          ids.resize((size_t)first[r][4] * kWidth);
          if (r == 0) packed = ids;
          same = same && ids == packed && !std::memcmp(first[r], first[0], sizeof first[0]);
          ids.resize(whole.size());
        }
        check(same, "rows: every rank packs the same positions");
        const int U = first[0][4];
        bool right = true, apart = true;
        for (int i = 0; i < M; ++i) {
          const int d = i / Q, u = first[0][d] + row[d][i - d * Q];
          right = right && u < first[0][d + 1] && !std::memcmp(&packed[(size_t)u * kWidth], &whole[(size_t)i * kWidth], kWidth * 4);
        }
        for (int d = 0; d < 4; ++d) {
          std::vector<uint32_t> k;
          for (int u = first[0][d]; u < first[0][d + 1]; ++u) k.push_back(packed[(size_t)u * kWidth]);
          std::sort(k.begin(), k.end());
          apart = apart && std::adjacent_find(k.begin(), k.end()) == k.end();
        }
        check(right, "rows: every position finds its cells among the packed ones of its rank");
        check(apart, "rows: no two of a rank's are the same");
        check(repeat ? M < 64 || U < M : U == M, "rows: repeats go, others stay");

        std::vector<uint8_t> owner((size_t)U * kCols);
        std::vector<uint32_t> index(owner.size());
        uint32_t count[4] = {};
        for (size_t i = 0; i < owner.size(); ++i) owner[i] = skew ? (g() % 16 ? 2 : g() % 4) : g() % 4, index[i] = count[owner[i]]++;
        auto word = [&](size_t i, int b) { return packed[i / kCols * kWidth + i % kCols] * 2654435761u + b; };
        std::vector<std::vector<uint8_t>> mine(4);
        for (int k = 0; k < 4; ++k) mine[k].resize(((size_t)count[k] * kRec + 15) / 16 * 16 + 16, 0xEE);
        for (size_t i = 0; i < owner.size(); ++i)
          for (int b = 0; b < kRec; b += 4) {
            const uint32_t v = word(i, b);
            std::memcpy(&mine[owner[i]][(size_t)index[i] * kRec + b], &v, 4);
          }
        std::vector<own::Cells> c;
        std::vector<std::vector<uint32_t>> off(4, std::vector<uint32_t>((size_t)Q * kCols, 0xFFFFFFFFu));
        for (int r = 0; r < 4; ++r) c.push_back(own::cells(owner.data(), index.data(), first[0], kCols, kRec, r, off[r].data()));
        bool inside = true;
        right = true;
        size_t bytes = 0;
        for (int r = 0; r < 4; ++r) {
          inside = inside && c[r].bytes == c[0].bytes && c[r].bytes % 16 == 0;
          std::vector<uint8_t> got(4 * c[r].bytes);
          for (int k = 0; k < 4; ++k)
            for (size_t x = 0; x < c[r].bytes; x += 16) std::memcpy(&got[k * c[r].bytes + x], &mine[k][std::min(c[k].at[r] + x, c[k].end)], 16);
          bytes += got.size();
          const size_t b0 = (size_t)first[0][r] * kCols;
          for (size_t i = b0; i < (size_t)first[0][r + 1] * kCols; ++i)
            for (int b = 0; b < kRec; b += 4) {
              const uint32_t o = off[r][i - b0];
              uint32_t v = 0;
              if (o % 8 == 0 && o + b + 4 <= got.size()) std::memcpy(&v, &got[o + b], 4);
              right = right && o % 8 == 0 && v == word(i, b);
            }
        }
        check(inside, "cells: every rank exchanges the same bytes, on whole 16 bytes");
        check(right, "cells: every cell of a rank's rows, byte for byte, on 8 bytes");
        if (M >= 1000 && !skew) check(bytes < 1.15 * owner.size() * kRec, "cells: together the ranks receive the pass once, not four times");
      }
  std::printf("own_rows_test: %d checks, %d failed\n", checks, fails);
  return fails != 0;
}
