// The runtime abliteration's kernels (model/ablit.h) against a double-precision host reference: a file loads on every
// rank with that rank's G rows; rows_bf16 and shexp project exactly the rows whose session asks for it (others keep their
// bits); rows_bf16_lam and shexp_dots / shexp_apply_bf16 on the prefill path; v2 files (per-layer Q, row scale R, and bit 2, the full
// FFN output) side by side in one batch, alone and combined; a bit-2 file with a G section refused; a bit-2 file's fingerprint; bit 3
// (the edit through wo_b's input) in a mixed step, on whole sums and gathered, its refusals and its fingerprint.
// One GB10, no ring, no weights.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <csignal>
#include <sys/wait.h>
#include <unistd.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/check.h"
#include "model/ablit.h"

using namespace model;

namespace {

constexpr int kD = 5120, kI = 2304, kIR = 576, kL = kLayers;
int fails = 0;
void expect(bool ok, const char* what, double got, double want) {
  if (!ok && fails++ < 10) std::printf("FAIL %s: got %.6g want %.6g\n", what, got, want);
}

float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
uint16_t bits(float x) {
  __nv_bfloat16 b = __float2bfloat16_rn(x);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}
float from_bits(uint16_t u) {
  __nv_bfloat16 b;
  std::memcpy(&b, &u, 2);
  return __bfloat162float(b);
}
float e4m3(uint8_t v) {
  __nv_fp8_e4m3 x;
  x.__x = v;
  return float(x);
}

// a random orthonormal [kD][2] by Gram-Schmidt
std::vector<double> basis(std::mt19937& g) {
  std::normal_distribution<double> n;
  std::vector<double> q(2 * kD);
  for (auto& v : q) v = n(g);
  double a = 0;
  for (int i = 0; i < kD; ++i) a += q[2 * i] * q[2 * i];
  a = std::sqrt(a);
  for (int i = 0; i < kD; ++i) q[2 * i] /= a;
  double d = 0;
  for (int i = 0; i < kD; ++i) d += q[2 * i] * q[2 * i + 1];
  for (int i = 0; i < kD; ++i) q[2 * i + 1] -= d * q[2 * i];
  double b = 0;
  for (int i = 0; i < kD; ++i) b += q[2 * i + 1] * q[2 * i + 1];
  b = std::sqrt(b);
  for (int i = 0; i < kD; ++i) q[2 * i + 1] /= b;
  return q;
}

// load() in a child exits 1 with `says` in its message
bool refused(const std::string& path, const char* says) {
  const std::string err = path + ".err";
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    if (!std::freopen(err.c_str(), "w", stderr)) _exit(3);
    ablit::Pack p;
    ablit::load(p, path, 1);
    _exit(0);
  }
  int st = 0;
  pid_t got = 0;
  for (int i = 0; i < 300 && (got = waitpid(pid, &st, WNOHANG)) == 0; ++i) usleep(100000);
  if (got == 0) kill(pid, SIGKILL), waitpid(pid, &st, 0);
  char text[1024] = {};
  if (FILE* f = std::fopen(err.c_str(), "r")) {
    const size_t n = std::fread(text, 1, sizeof text - 1, f);
    text[n] = 0, std::fclose(f);
  }
  return got != 0 && WIFEXITED(st) && WEXITSTATUS(st) == 1 && std::strstr(text, says);
}

// Bit 3: y' = y - s Q (Z^T x), x wo_b's input
void input_vectors(std::mt19937& g, const std::string& v1, ops::StepIn in, ops::StepIn* in_d, const int* sess, int R, int L) {
  constexpr int kX = kRanks * kOPart;
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const std::vector<double> qb = basis(g);
  std::vector<float> q((size_t)kL * kD, 0.f), sc(2 * kL, 0.f), z((size_t)kL * kX, 0.f);
  sc[2 * L] = -1.5f;
  for (int i = 0; i < kD; ++i) q[(size_t)L * kD + i] = (float)qb[2 * i];
  for (int j = 0; j < kX; ++j) z[(size_t)L * kX + j] = 0.1f * u(g);
  // a file complete for its flags
  auto write = [&](const std::string& path, uint32_t flags, float shexp, int z_at = -1, bool cut = false) {
    std::vector<float> s2 = sc, z2 = z;
    s2[2 * L + 1] = shexp;
    if (z_at >= 0) z2[z_at] += 1.f;
    FILE* f = std::fopen(path.c_str(), "wb");
    const uint32_t h[6] = {2, (uint32_t)kL, (uint32_t)kD, (uint32_t)kI, 1, flags};
    const uint8_t sha[32] = {};
    std::fwrite("DSGB10AB", 1, 8, f), std::fwrite(h, 4, 6, f), std::fwrite(sha, 1, 32, f);
    const std::vector<float> rows((size_t)kL * kD, 1.f);
    std::fwrite(q.data() + (size_t)L * kD * !(flags & ablit::kFlagPerLayerQ), 4, flags & ablit::kFlagPerLayerQ ? q.size() : (size_t)kD, f);
    std::fwrite(s2.data(), 4, s2.size(), f);
    if (flags & ablit::kFlagRowScale) std::fwrite(rows.data(), 4, rows.size(), f);
    std::fwrite(z2.data(), 4, z2.size() - (cut ? 1 : 0), f);
    std::fclose(f);
  };
  const uint32_t flags = ablit::kFlagPerLayerQ | ablit::kFlagInput;
  const std::string path = "/tmp/ablit_test_input.bin", other = "/tmp/ablit_test_input_b.bin";
  write(path, flags, 0.f);
  write(other, flags, 0.f, L * kX + 5000);

  // slot 1: the v1 file, slot 2: the input vectors
  ablit::Pack P[kRanks], one;
  for (int r = 0; r < kRanks; ++r) ablit::load(P[r], v1, r), expect(ablit::load(P[r], path, r) == 2, "input vectors: slot 2", 2, 2);
  ablit::load(one, v1, 1);
  expect(P[1].slots[1].Z[L] && !P[1].slots[1].Z[L + 1] && !P[1].slots[1].G[L] && !P[1].slots[0].Z[L], "Z on the edited layer alone", 0, 0);

  // wo_b's input: [quarter][R][2048], scales [quarter][R][64]
  std::uniform_int_distribution<int> code(0, 255), ex(118, 128);
  std::vector<uint8_t> xq((size_t)kRanks * R * kOPart), xs((size_t)kRanks * R * (kOPart / 32));
  for (auto& v : xq) do v = (uint8_t)code(g); while ((v & 0x7f) == 0x7f);
  for (auto& v : xs) v = (uint8_t)ex(g);
  std::vector<double> dot((size_t)kRanks * R, 0.0);
  for (int k = 0; k < kRanks; ++k)
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < kOPart; ++j)
        dot[k * R + r] += (double)z[(size_t)L * kX + k * kOPart + j] * e4m3(xq[((size_t)k * R + r) * kOPart + j]) *
                          std::ldexp(1.0, xs[((size_t)k * R + r) * (kOPart / 32) + j / 32] - 127);
  uint8_t *xq_d, *xs_d;
  uint16_t* y_d;
  CUDA_CHECK(cudaMalloc(&xq_d, xq.size()));
  CUDA_CHECK(cudaMalloc(&xs_d, xs.size()));
  CUDA_CHECK(cudaMemcpy(xq_d, xq.data(), xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(xs_d, xs.data(), xs.size(), cudaMemcpyHostToDevice));
  std::vector<uint16_t> y((size_t)R * kD), a(y.size()), b(y.size());
  for (auto& v : y) v = bits(u(g) * 4.f);
  CUDA_CHECK(cudaMalloc(&y_d, y.size() * 2));
  auto put = [&] { CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice)); };
  auto get = [&](std::vector<uint16_t>& v) { CUDA_CHECK(cudaMemcpy(v.data(), y_d, v.size() * 2, cudaMemcpyDeviceToHost)); };
  auto near = [&](const char* what, int r, double c) {
    for (int i = 0; i < kD; ++i) {
      const double want = from_bits(y[r * kD + i]) - sc[2 * L] * qb[2 * i] * c;
      expect(std::fabs(from_bits(a[r * kD + i]) - want) <= 0.01 * std::fabs(want) + 1e-2, what, from_bits(a[r * kD + i]), want);
    }
  };

  // a step with slot 1, stock and slot 2
  in.samp[0].ablit = 1.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 2.f;
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));
  put();
  ablit::rows_bf16(y_d, R, kD, one, L, in_d, 0);
  get(b);
  for (int k = 0; k < kRanks; ++k) {
    put();
    ablit::rows_bf16(y_d, R, kD, P[k], L, in_d, 0, xq_d + (size_t)k * R * kOPart, xs_d + (size_t)k * R * (kOPart / 32));
    get(a);
    for (int r = 0; r < R; ++r) {
      const int sl = ablit::slot_of(in.samp[sess[r]].ablit);
      if (sl == 2) near("a step's row through its quarter of the input", r, dot[k * R + r]);
      else expect(!std::memcmp(&a[(size_t)r * kD], sl ? &b[(size_t)r * kD] : &y[(size_t)r * kD], kD * 2), "the other rows as without the input vectors", sl, sl);
    }
  }

  // whole sums
  ablit::Input4 x;
  for (int k = 0; k < kRanks; ++k) x.xq[k] = xq_d + (size_t)k * R * kOPart, x.xs[k] = xs_d + (size_t)k * R * (kOPart / 32);
  put();
  ablit::input_rows_bf16_lam(y_d, R, kD, x, P[1], L, 2.f, 0);
  get(a);
  double moved = 0;
  for (int r = 0; r < R; ++r) {
    double c = 0;
    for (int k = 0; k < kRanks; ++k) c += dot[k * R + r];
    moved = std::max(moved, std::fabs(c));
    near("whole sums through the four quarters", r, c);
  }
  expect(moved > 0.5, "the edit is large enough to be seen", moved, 0.5);
  // gathered: the same bits
  std::vector<float> all((size_t)kRanks * ((R + 1) & ~1) * ablit::kK);
  for (int k = 0; k < kRanks; ++k) {
    ablit::reserve(P[k], R);
    ablit::input_dots(P[k], L, R, xq_d + (size_t)k * R * kOPart, xs_d + (size_t)k * R * (kOPart / 32), 2.f, 0);
    CUDA_CHECK(cudaMemcpy(&all[(size_t)k * ((R + 1) & ~1) * ablit::kK], P[k].c_part, (size_t)((R + 1) & ~1) * ablit::kK * 4, cudaMemcpyDeviceToHost));
  }
  CUDA_CHECK(cudaMemcpy(P[1].c_all, all.data(), all.size() * 4, cudaMemcpyHostToDevice));
  put();
  ablit::input_apply_bf16(y_d + (size_t)2 * kD, R - 3, kD, 2, R, P[1], L, 2.f, 0);
  get(b);
  expect(!std::memcmp(&b[(size_t)2 * kD], &a[(size_t)2 * kD], (size_t)(R - 3) * kD * 2), "gathered dot products: the bits of the four quarters", 0, 0);
  expect(!std::memcmp(b.data(), y.data(), (size_t)2 * kD * 2) && !std::memcmp(&b[(size_t)(R - 1) * kD], &y[(size_t)(R - 1) * kD], kD * 2), "the rows outside keep their bits", 0, 0);
  // each path edits its own slots
  put();
  ablit::rows_bf16_lam(y_d, R, kD, P[1], L, 2.f, 0);
  ablit::input_rows_bf16_lam(y_d, R, kD, x, P[1], L, 1.f, 0);
  ablit::input_rows_bf16_lam(y_d, R, kD, x, P[1], L, 0.f, 0);
  ablit::input_rows_bf16_lam(y_d, R, kD, x, P[1], L + 1, 2.f, 0);
  get(b);
  expect(b == y, "each path edits its own slots", 0, 0);

  ablit::Pack c;
  ablit::load(c, other, 1);
  expect(c.slots[0].print != P[1].slots[1].print, "one input value changed: another print", 0, 0);
  const std::string bad = "/tmp/ablit_test_input_bad.bin";
  const char* alone = "bit 0 alone";
  expect((write(bad, flags | ablit::kFlagRowScale, 0.f), refused(bad, alone)), "bit 3 with a row scale is refused", 0, 1);
  expect((write(bad, flags | ablit::kFlagFfnAll, 0.f), refused(bad, alone)), "bit 3 with bit 2 is refused", 0, 1);
  expect((write(bad, ablit::kFlagInput, 0.f), refused(bad, alone)), "bit 3 without bit 0 is refused", 0, 1);
  expect((write(bad, flags, 0.5f), refused(bad, "edits wo_b alone")), "bit 3 with a shared-expert scale is refused", 0, 1);
  expect((write(bad, flags, 0.f, -1, true), refused(bad, "short file")), "a short file is refused", 0, 1);
}

// Bit 4: y' = y - s Q (S^T h), h the normed FFN input (e4m3 yq, ue8m0 ys per 32)
void steer_vectors(std::mt19937& g, const std::string& v1, ops::StepIn in, ops::StepIn* in_d, const int* sess, int R, int L) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const std::vector<double> qb = basis(g);
  std::vector<float> q((size_t)kL * kD, 0.f), sv((size_t)kL * kD, 0.f), sc(2 * kL, 0.f);
  sc[2 * L + 1] = -1.5f;
  for (int i = 0; i < kD; ++i) {
    q[(size_t)L * kD + i] = (float)qb[2 * i];
    sv[(size_t)L * kD + i] = 0.05f * u(g);
  }
  // a file complete for its flags
  auto write = [&](const std::string& path, uint32_t flags, float wob, int s_at = -1, bool cut = false) {
    std::vector<float> s2 = sc, sv2 = sv;
    s2[2 * L] = wob;
    if (s_at >= 0) sv2[s_at] += 1.f;
    FILE* f = std::fopen(path.c_str(), "wb");
    const uint32_t h[6] = {2, (uint32_t)kL, (uint32_t)kD, (uint32_t)kI, 1, flags};
    const uint8_t sha[32] = {};
    std::fwrite("DSGB10AB", 1, 8, f), std::fwrite(h, 4, 6, f), std::fwrite(sha, 1, 32, f);
    std::fwrite(q.data(), 4, q.size(), f);
    std::fwrite(s2.data(), 4, s2.size(), f);
    std::fwrite(sv2.data(), 4, sv2.size() - (cut ? 1 : 0), f);
    std::fclose(f);
  };
  const uint32_t flags = ablit::kFlagPerLayerQ | ablit::kFlagSteer;
  const std::string path = "/tmp/ablit_test_steer.bin", other = "/tmp/ablit_test_steer_b.bin";
  write(path, flags, 0.f);
  write(other, flags, 0.f, L * kD + 1234);

  // slot 1: the v1 file, slot 2: the steering file
  ablit::Pack P[kRanks];
  for (int r = 0; r < kRanks; ++r) ablit::load(P[r], v1, r), expect(ablit::load(P[r], path, r) == 2, "steering: slot 2", 2, 2);
  expect(P[0].slots[1].S[L] && !P[0].slots[1].S[L + 1] && !P[0].slots[1].Z[L] && !P[0].slots[1].G[L] && !P[0].slots[0].S[L],
         "S on the edited layer alone", 0, 0);
  expect(P[0].any_steer(L) && P[0].slot_steer(2, L) && !P[0].slot_steer(1, L) && !P[0].slot_shexp(2, L) &&
             !P[0].any_ffn_all(L) && !P[0].slot_ffn_all(2, L) && !P[0].any_input(L) && !P[0].slot_input(2, L),
         "a steering slot takes part in no other edit", 0, 0);

  // the quantised normed FFN input: e4m3 [R][5120] with a ue8m0 scale per 32
  std::uniform_int_distribution<int> code(0, 255), ex(118, 128);
  std::vector<uint8_t> yq((size_t)R * kD), ys((size_t)R * (kD / 32));
  for (auto& v : yq) {
    do v = (uint8_t)code(g); while ((v & 0x7f) == 0x7f);
  }
  for (auto& v : ys) v = (uint8_t)ex(g);
  std::vector<double> dot(R, 0.0);
  for (int r = 0; r < R; ++r)
    for (int j = 0; j < kD; ++j)
      dot[r] += (double)sv[(size_t)L * kD + j] * e4m3(yq[(size_t)r * kD + j]) * std::ldexp(1.0, ys[(size_t)r * (kD / 32) + j / 32] - 127);
  uint8_t *yq_d, *ys_d;
  CUDA_CHECK(cudaMalloc(&yq_d, yq.size()));
  CUDA_CHECK(cudaMalloc(&ys_d, ys.size()));
  CUDA_CHECK(cudaMemcpy(yq_d, yq.data(), yq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ys_d, ys.data(), ys.size(), cudaMemcpyHostToDevice));
  std::vector<float> ym((size_t)R * kD), ym2(ym.size());
  for (auto& v : ym) v = u(g) * 2.f;
  float* ym_d;
  CUDA_CHECK(cudaMalloc(&ym_d, ym.size() * 4));
  auto put = [&] { CUDA_CHECK(cudaMemcpy(ym_d, ym.data(), ym.size() * 4, cudaMemcpyHostToDevice)); };
  auto get = [&](std::vector<float>& v) { CUDA_CHECK(cudaMemcpy(v.data(), ym_d, v.size() * 4, cudaMemcpyDeviceToHost)); };

  // a step with slot 1, stock and slot 2
  in.samp[0].ablit = 1.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 2.f;
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));
  put();
  ablit::steer_f32(ym_d, R, kD, P[0], L, in_d, 0, yq_d, ys_d);
  get(ym2);
  double moved = 0;
  for (int r = 0; r < R; ++r) {
    const int sl = ablit::slot_of(in.samp[sess[r]].ablit);
    if (sl == 2) {
      moved = std::max(moved, std::fabs(dot[r]));
      for (int i = 0; i < kD; ++i) {
        const double want = ym[(size_t)r * kD + i] - sc[2 * L + 1] * qb[2 * i] * dot[r];
        expect(std::fabs(ym2[(size_t)r * kD + i] - want) <= 1e-4 * std::fabs(want) + 1e-4, "steer_f32: edited row", ym2[(size_t)r * kD + i], want);
      }
    } else {
      expect(!std::memcmp(&ym2[(size_t)r * kD], &ym[(size_t)r * kD], (size_t)kD * 4), "steer_f32: other rows keep their bits", sl, sl);
    }
  }
  expect(moved > 0.5, "the steering edit is large enough to be seen", moved, 0.5);

  // prefill: n rows of a chunk's bf16 sum from the h rows at yq / ys
  const int r0 = 2, n = 3;
  std::vector<uint16_t> yb((size_t)R * kD), yb2(yb.size());
  for (auto& v : yb) v = bits(u(g) * 4.f);
  uint16_t* yb_d;
  CUDA_CHECK(cudaMalloc(&yb_d, yb.size() * 2));
  CUDA_CHECK(cudaMemcpy(yb_d, yb.data(), yb.size() * 2, cudaMemcpyHostToDevice));
  ablit::steer_bf16_lam(yb_d, n, kD, yq_d + (size_t)r0 * kD, ys_d + (size_t)r0 * (kD / 32), P[0], L, 2.f, 0);
  CUDA_CHECK(cudaMemcpy(yb2.data(), yb_d, yb.size() * 2, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < kD; ++j) {
      const double want = bf((float)(from_bits(yb[(size_t)i * kD + j]) - sc[2 * L + 1] * qb[2 * j] * dot[r0 + i]));
      expect(std::fabs(from_bits(yb2[(size_t)i * kD + j]) - want) <= 0.01 * std::fabs(want) + 1e-2, "steer_bf16_lam: edited row",
             from_bits(yb2[(size_t)i * kD + j]), want);
    }
  }
  expect(!std::memcmp(&yb2[(size_t)n * kD], &yb[(size_t)n * kD], (size_t)(R - n) * kD * 2), "steer_bf16_lam: the rows past n keep their bits", 0, 0);
  CUDA_CHECK(cudaMemcpy(yb_d, yb.data(), yb.size() * 2, cudaMemcpyHostToDevice));
  ablit::steer_bf16_lam(yb_d, n, kD, yq_d + (size_t)r0 * kD, ys_d + (size_t)r0 * (kD / 32), P[0], L, 1.f, 0);
  CUDA_CHECK(cudaMemcpy(yb2.data(), yb_d, yb.size() * 2, cudaMemcpyDeviceToHost));
  expect(yb2 == yb, "steer_bf16_lam: slot 1 (no bit 4) is untouched", 0, 0);

  ablit::Pack c;
  ablit::load(c, other, 0);
  expect(c.any_steer(L) && !c.any_shexp(L) && !c.any_ffn_all(L) && !c.any_input(L), "a steer-only pack sets any_steer alone", 0, 0);
  expect(c.slots[0].print != P[0].slots[1].print, "one steering value changed: another print", 0, 0);
  const std::string bad = "/tmp/ablit_test_steer_bad.bin";
  const char* alone = "bit 0 alone";
  expect((write(bad, flags | ablit::kFlagFfnAll, 0.f), refused(bad, alone)), "bit 4 with bit 2 is refused", 0, 1);
  expect((write(bad, flags | ablit::kFlagInput, 0.f), refused(bad, alone)), "bit 4 with bit 3 is refused", 0, 1);
  expect((write(bad, ablit::kFlagSteer, 0.f), refused(bad, alone)), "bit 4 without bit 0 is refused", 0, 1);
  expect((write(bad, flags, 1.f), refused(bad, "FFN output alone")), "bit 4 with a wo_b scale is refused", 0, 1);
  expect((write(bad, flags, 0.f, -1, true), refused(bad, "short file")), "a short file is refused", 0, 1);
}

}  // namespace

int main() {
  std::mt19937 g(1234);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const std::vector<double> qd = basis(g);
  std::vector<float> q(qd.begin(), qd.end()), sc(2 * kL), G((size_t)kL * kI * 2);
  for (int L = 0; L < kL; ++L) sc[2 * L] = L < 32 ? 0.5f + 0.04f * L : 0.f, sc[2 * L + 1] = L >= 10 ? 0.1f + 0.05f * (L - 10) : 0.f;
  for (auto& v : G) v = u(g);
  const std::string path = "/tmp/ablit_test.bin";
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    const uint32_t h[6] = {1, (uint32_t)kL, (uint32_t)kD, (uint32_t)kI, 2, 0};
    std::fwrite("DSGB10AB", 1, 8, f);
    std::fwrite(h, 4, 6, f);
    const uint8_t sha[32] = {};
    std::fwrite(sha, 1, 32, f);
    std::fwrite(q.data(), 4, q.size(), f);
    std::fwrite(sc.data(), 4, sc.size(), f);
    std::fwrite(G.data(), 4, G.size(), f);
    std::fclose(f);
  }
  // every rank's slice (v1, slot 1)
  ablit::Pack P[4];
  for (int r = 0; r < 4; ++r) {
    expect(ablit::load(P[r], path, r) == 1, "load v1 returns slot 1", 1, 1);
    std::vector<float> got((size_t)kIR * 2);
    CUDA_CHECK(cudaMemcpy(got.data(), P[r].slots[0].G[20], got.size() * 4, cudaMemcpyDeviceToHost));
    for (int j = 0; j < kIR; ++j)
      expect(got[2 * j] == G[((size_t)20 * kI + r * kIR + j) * 2] && got[2 * j + 1] == G[((size_t)20 * kI + r * kIR + j) * 2 + 1],
             "G slice", got[2 * j], G[((size_t)20 * kI + r * kIR + j) * 2]);
    expect(P[r].slots[0].G[5] == nullptr, "no G where the shared expert is not edited", 0, 0);
  }
  ablit::Pack& p = P[1];

  // a step of R rows in three sessions: sessions 0 and 2 ask for the edit, session 1 does not
  const int R = 7, L = 20;
  ops::StepIn in{};
  const int sess[R] = {0, 0, 1, 1, 1, 2, 2};
  for (int r = 0; r < R; ++r) in.sess[r] = sess[r];
  in.samp[0].ablit = 1.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 1.f;
  ops::StepIn* in_d;
  CUDA_CHECK(cudaMalloc(&in_d, sizeof in));
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));

  // rows_bf16
  std::vector<uint16_t> y((size_t)R * kD);
  for (auto& v : y) v = bits(u(g) * 4.f);
  uint16_t* y_d;
  CUDA_CHECK(cudaMalloc(&y_d, y.size() * 2));
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  ablit::rows_bf16(y_d, R, kD, p, L, in_d, 0);
  std::vector<uint16_t> y2(y.size());
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    const bool on = in.samp[sess[r]].ablit != 0.f;
    double d0 = 0, d1 = 0;
    for (int i = 0; i < kD; ++i) d0 += qd[2 * i] * from_bits(y[r * kD + i]), d1 += qd[2 * i + 1] * from_bits(y[r * kD + i]);
    double resid0 = 0, resid1 = 0;
    for (int i = 0; i < kD; ++i) {
      const double x = from_bits(y[r * kD + i]);
      const double want = on ? x - sc[2 * L] * (qd[2 * i] * d0 + qd[2 * i + 1] * d1) : x;
      const double got = from_bits(y2[r * kD + i]);
      if (!on) expect(y2[r * kD + i] == y[r * kD + i], "rows_bf16: a row without the edit keeps its bits", got, want);
      else expect(std::fabs(got - want) <= 0.01 * std::fabs(want) + 1e-2, "rows_bf16: projected row", got, want);
      resid0 += qd[2 * i] * got, resid1 += qd[2 * i + 1] * got;
    }
    if (on) {  // the component along Q is (1 - s) of what it was
      expect(std::fabs(resid0 - (1 - sc[2 * L]) * d0) <= 0.05 * std::fabs(d0) + 0.05, "rows_bf16: residual along q0", resid0, (1 - sc[2 * L]) * d0);
      expect(std::fabs(resid1 - (1 - sc[2 * L]) * d1) <= 0.05 * std::fabs(d1) + 0.05, "rows_bf16: residual along q1", resid1, (1 - sc[2 * L]) * d1);
    }
  }

  // shexp: activations e4m3 [R][576] with a ue8m0 scale per 32, a fp32 partial
  std::vector<uint8_t> hq((size_t)R * kIR), hs((size_t)R * (kIR / 32));
  std::uniform_int_distribution<int> byte(0, 255), ex(120, 130);
  for (auto& v : hq) {
    do v = (uint8_t)byte(g); while ((v & 0x7f) == 0x7f);  // no NaN codes
  }
  for (auto& v : hs) v = (uint8_t)ex(g);
  std::vector<float> ym((size_t)R * kD);
  for (auto& v : ym) v = u(g) * 2.f;
  uint8_t *hq_d, *hs_d;
  float* ym_d;
  CUDA_CHECK(cudaMalloc(&hq_d, hq.size()));
  CUDA_CHECK(cudaMalloc(&hs_d, hs.size()));
  CUDA_CHECK(cudaMalloc(&ym_d, ym.size() * 4));
  CUDA_CHECK(cudaMemcpy(hq_d, hq.data(), hq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(hs_d, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ym_d, ym.data(), ym.size() * 4, cudaMemcpyHostToDevice));
  ablit::shexp(ym_d, R, kD, hq_d, kIR, hs_d, kIR / 32, p, L, in_d, 0);
  std::vector<float> ym2(ym.size());
  CUDA_CHECK(cudaMemcpy(ym2.data(), ym_d, ym.size() * 4, cudaMemcpyDeviceToHost));
  auto cdots = [&](int r, double& c0, double& c1) {
    c0 = c1 = 0;
    for (int j = 0; j < kIR; ++j) {
      const double h = e4m3(hq[r * kIR + j]) * std::ldexp(1.0, hs[r * (kIR / 32) + j / 32] - 127);
      c0 += G[((size_t)L * kI + 1 * kIR + j) * 2] * h, c1 += G[((size_t)L * kI + 1 * kIR + j) * 2 + 1] * h;
    }
  };
  for (int r = 0; r < R; ++r) {
    const bool on = in.samp[sess[r]].ablit != 0.f;
    double c0, c1;
    cdots(r, c0, c1);
    for (int i = 0; i < kD; ++i) {
      const double want = on ? ym[r * kD + i] - sc[2 * L + 1] * (qd[2 * i] * c0 + qd[2 * i + 1] * c1) : ym[r * kD + i];
      if (!on) expect(std::memcmp(&ym2[r * kD + i], &ym[r * kD + i], 4) == 0, "shexp: a row without the edit keeps its bits", ym2[r * kD + i], want);
      else expect(std::fabs(ym2[r * kD + i] - want) <= 1e-4 * std::fabs(want) + 1e-4, "shexp: projected row", ym2[r * kD + i], want);
    }
  }

  // prefill: one strength for the chunk's rows
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  ablit::rows_bf16_lam(y_d, R, kD, p, L, 0.f, 0);
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  expect(std::memcmp(y2.data(), y.data(), y.size() * 2) == 0, "rows_bf16_lam at 0 keeps every bit", 0, 0);
  // shexp_dots on the four ranks' slices of the same rows (each its own G), the gather by copies, the apply on rank 1
  ablit::reserve(p, R);
  const int Mp = (R + 1) & ~1;
  std::vector<float> call((size_t)4 * Mp * 2, 0.f);
  for (int r = 0; r < 4; ++r) {
    ablit::reserve(P[r], R);
    ablit::shexp_dots(P[r], L, R, hq_d, kIR, hs_d, kIR / 32, 0);
    CUDA_CHECK(cudaMemcpy(call.data() + (size_t)r * Mp * 2, P[r].c_part, (size_t)R * 2 * 4, cudaMemcpyDeviceToHost));
  }
  CUDA_CHECK(cudaMemcpy(p.c_all, call.data(), call.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  const int r0 = 2, n = 3;
  ablit::shexp_apply_bf16(y_d + (size_t)0, n, kD, r0, R, p, L, 1.f, 0);  // y's first n rows stand for rows r0..
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) {
    double c0 = 0, c1 = 0;
    for (int rk = 0; rk < 4; ++rk)
      for (int j = 0; j < kIR; ++j) {
        const double h = e4m3(hq[(r0 + i) * kIR + j]) * std::ldexp(1.0, hs[(r0 + i) * (kIR / 32) + j / 32] - 127);
        c0 += G[((size_t)L * kI + rk * kIR + j) * 2] * h, c1 += G[((size_t)L * kI + rk * kIR + j) * 2 + 1] * h;
      }
    for (int j = 0; j < kD; ++j) {
      const double want = bf((float)(from_bits(y[i * kD + j]) - sc[2 * L + 1] * (qd[2 * j] * c0 + qd[2 * j + 1] * c1)));
      expect(std::fabs(from_bits(y2[i * kD + j]) - want) <= 0.01 * std::fabs(want) + 1e-2, "shexp_apply_bf16", from_bits(y2[i * kD + j]), want);
    }
  }
  // v2 file: per-layer Q (k = 1) + per-row norm-restore R, loaded into slot 2 beside slot 1
  const std::vector<double> qd2 = basis(g);  // take col 0 for layer L, distinct from slot 1's qd
  std::vector<float> q2_all((size_t)kL * kD, 0.f), sc2(2 * kL, 0.f), g2((size_t)kL * kI, 0.f), r2_all((size_t)kL * kD, 1.f);
  sc2[2 * L] = 4.0f;  // wo_b only (shexp = 0)
  for (int i = 0; i < kD; ++i) {
    q2_all[(size_t)L * kD + i] = (float)qd2[2 * i];
    r2_all[(size_t)L * kD + i] = 0.9f + 0.2f * (float)(i % 17) / 16.f;  // far enough from 1 that the check sees R
  }
  const std::string path2 = "/tmp/ablit_test_v2.bin";
  {
    FILE* f = std::fopen(path2.c_str(), "wb");
    const uint32_t h[6] = {2, (uint32_t)kL, (uint32_t)kD, (uint32_t)kI, 1, ablit::kFlagPerLayerQ | ablit::kFlagRowScale};
    std::fwrite("DSGB10AB", 1, 8, f);
    std::fwrite(h, 4, 6, f);
    const uint8_t sha[32] = {};
    std::fwrite(sha, 1, 32, f);
    std::fwrite(q2_all.data(), 4, q2_all.size(), f);
    std::fwrite(sc2.data(), 4, sc2.size(), f);
    std::fwrite(g2.data(), 4, g2.size(), f);
    std::fwrite(r2_all.data(), 4, r2_all.size(), f);
    std::fclose(f);
  }
  expect(ablit::load(p, path2, 1) == 2, "load v2 returns slot 2", 2, 2);
  expect(p.slots[1].Q[L] != nullptr && p.slots[1].R[L] != nullptr && p.slots[1].G[L] == nullptr,
         "v2 slot 2 allocated Q[L] & R[L] only", 1, 1);
  expect(p.slots[1].Q[5] == nullptr && p.slots[1].R[5] == nullptr, "v2 slot 2 skips inactive layers", 0, 0);

  // Mixed batch: session 0 -> slot 1 (v1), session 1 -> stock (0), session 2 -> slot 2 (v2 per-layer Q + R)
  in.samp[0].ablit = 1.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 2.f;
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  ablit::rows_bf16(y_d, R, kD, p, L, in_d, 0);
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    const int sl = ablit::slot_of(in.samp[sess[r]].ablit);
    if (sl == 0) {
      for (int i = 0; i < kD; ++i)
        expect(y2[r * kD + i] == y[r * kD + i], "mixed batch: stock row keeps its bits", 0, 0);
    } else if (sl == 1) {
      double d0 = 0, d1 = 0;
      for (int i = 0; i < kD; ++i) d0 += qd[2 * i] * from_bits(y[r * kD + i]), d1 += qd[2 * i + 1] * from_bits(y[r * kD + i]);
      for (int i = 0; i < kD; ++i) {
        const double want = from_bits(y[r * kD + i]) - sc[2 * L] * (qd[2 * i] * d0 + qd[2 * i + 1] * d1);
        expect(std::fabs(from_bits(y2[r * kD + i]) - want) <= 0.01 * std::fabs(want) + 1e-2, "mixed batch: slot 1 v1",
               from_bits(y2[r * kD + i]), want);
      }
    } else {
      double d0 = 0;
      for (int i = 0; i < kD; ++i) d0 += qd2[2 * i] * from_bits(y[r * kD + i]);
      for (int i = 0; i < kD; ++i) {
        const double want = r2_all[(size_t)L * kD + i] * (from_bits(y[r * kD + i]) - sc2[2 * L] * qd2[2 * i] * d0);
        expect(std::fabs(from_bits(y2[r * kD + i]) - want) <= 0.01 * std::fabs(want) + 1e-2, "mixed batch: slot 2 v2",
               from_bits(y2[r * kD + i]), want);
      }
    }
  }
  // Prefill path for slot 2 (v2)
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  ablit::rows_bf16_lam(y_d, R, kD, p, L, 2.f, 0);
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  {
    double d0 = 0;
    for (int i = 0; i < kD; ++i) d0 += qd2[2 * i] * from_bits(y[i]);
    for (int i = 0; i < kD; ++i) {
      const double want = r2_all[(size_t)L * kD + i] * (from_bits(y[i]) - sc2[2 * L] * qd2[2 * i] * d0);
      expect(std::fabs(from_bits(y2[i]) - want) <= 0.01 * std::fabs(want) + 1e-2, "rows_bf16_lam: slot 2 v2",
             from_bits(y2[i]), want);
    }
  }

  // v2 file with kFlagFfnAll (full FFN output projection, no G) loaded into slot 3
  const std::vector<double> qd3 = basis(g);
  std::vector<float> q3(kD), sc3(2 * kL, 0.f);
  for (int i = 0; i < kD; ++i) q3[i] = (float)qd3[2 * i];
  sc3[2 * L] = 1.0f, sc3[2 * L + 1] = 1.0f;
  const std::string path3 = "/tmp/ablit_test_ffnall.bin";
  {
    FILE* f = std::fopen(path3.c_str(), "wb");
    const uint32_t h[6] = {2, (uint32_t)kL, (uint32_t)kD, (uint32_t)kI, 1, ablit::kFlagFfnAll};
    std::fwrite("DSGB10AB", 1, 8, f);
    std::fwrite(h, 4, 6, f);
    const uint8_t sha[32] = {};
    std::fwrite(sha, 1, 32, f);
    std::fwrite(q3.data(), 4, q3.size(), f);
    std::fwrite(sc3.data(), 4, sc3.size(), f);
    std::fclose(f);
  }
  expect(ablit::load(p, path3, 1) == 3, "load v2 ffn_all returns slot 3", 3, 3);
  expect(p.slots[2].ffn_all && p.slots[2].G[L] == nullptr && p.slot_ffn_all(3, L) && !p.slot_shexp(3, L),
         "slot 3 ffn_all flags & no G", 1, 1);

  // Mixed batch on ffn_rows_f32: session 0 -> slot 1 (shexp only, untouched), session 1 -> stock (0), session 2 -> slot 3 (ffn_all)
  in.samp[0].ablit = 1.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 3.f;
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ym_d, ym.data(), ym.size() * 4, cudaMemcpyHostToDevice));
  ablit::ffn_rows_f32(ym_d, R, kD, p, L, in_d, 0);
  CUDA_CHECK(cudaMemcpy(ym2.data(), ym_d, ym.size() * 4, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    const int sl = ablit::slot_of(in.samp[sess[r]].ablit);
    if (sl != 3) {
      for (int i = 0; i < kD; ++i)
        expect(std::memcmp(&ym2[r * kD + i], &ym[r * kD + i], 4) == 0, "ffn_rows_f32: non-ffn_all keeps bits", 0, 0);
    } else {
      double d0 = 0;
      for (int i = 0; i < kD; ++i) d0 += qd3[2 * i] * ym[r * kD + i];
      for (int i = 0; i < kD; ++i) {
        const double want = ym[r * kD + i] - sc3[2 * L + 1] * qd3[2 * i] * d0;
        expect(std::fabs(ym2[r * kD + i] - want) <= 1e-4 * std::fabs(want) + 1e-4, "ffn_rows_f32: slot 3 projected",
               ym2[r * kD + i], want);
      }
    }
  }
  // Prefill path ffn_rows_bf16_lam for slot 3
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  ablit::ffn_rows_bf16_lam(y_d, R, kD, p, L, 3.f, 0);
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  {
    double d0 = 0;
    for (int i = 0; i < kD; ++i) d0 += qd3[2 * i] * from_bits(y[i]);
    for (int i = 0; i < kD; ++i) {
      const double want = from_bits(y[i]) - sc3[2 * L + 1] * qd3[2 * i] * d0;
      expect(std::fabs(from_bits(y2[i]) - want) <= 0.01 * std::fabs(want) + 1e-2, "ffn_rows_bf16_lam: slot 3",
             from_bits(y2[i]), want);
    }
    // the check can see a projection: the row moved by more than its tolerance somewhere (a no-op would pass the loop above only
    // where the projection is below it)
    double moved = 0;
    for (int i = 0; i < kD; ++i) moved = std::max(moved, std::fabs((double)from_bits(y2[i]) - from_bits(y[i])) - (0.01 * std::fabs(from_bits(y[i])) + 1e-2));
    expect(moved > 0, "ffn_rows_bf16_lam: slot 3 moved past the tolerance (the check can fail)", moved, 0);
  }

  // shexp() in a batch with the bit-2 slot: slot 3's rows and stock keep their bits, slot 1 is projected through its G as before.
  // Slot 3 is given a real G buffer here (a bit-2 file has none, and k_shexp skips a null G anyway), so that only shexp()'s bit-2
  // exclusion (G = null, s = 0 for a full-FFN slot) keeps the shared-expert edit off its rows
  float* g3_dev;
  {
    std::vector<float> g3((size_t)kIR * ablit::kK);
    for (int j = 0; j < kIR; ++j)
      for (int c = 0; c < ablit::kK; ++c) g3[(size_t)j * ablit::kK + c] = G[((size_t)L * kI + 1 * kIR + j) * 2 + c];
    CUDA_CHECK(cudaMalloc(&g3_dev, g3.size() * 4));
    CUDA_CHECK(cudaMemcpy(g3_dev, g3.data(), g3.size() * 4, cudaMemcpyHostToDevice));
  }
  p.slots[2].G[L] = g3_dev;
  in.samp[0].ablit = 3.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 1.f;
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ym_d, ym.data(), ym.size() * 4, cudaMemcpyHostToDevice));
  ablit::shexp(ym_d, R, kD, hq_d, kIR, hs_d, kIR / 32, p, L, in_d, 0);
  CUDA_CHECK(cudaMemcpy(ym2.data(), ym_d, ym.size() * 4, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    const int sl = ablit::slot_of(in.samp[sess[r]].ablit);
    double c0, c1;
    cdots(r, c0, c1);
    for (int i = 0; i < kD; ++i) {
      if (sl != 1) expect(std::memcmp(&ym2[r * kD + i], &ym[r * kD + i], 4) == 0, "shexp with a bit-2 slot: its rows and stock keep their bits", ym2[r * kD + i], ym[r * kD + i]);
      else {
        const double want = ym[r * kD + i] - sc[2 * L + 1] * (qd[2 * i] * c0 + qd[2 * i + 1] * c1);
        expect(std::fabs(ym2[r * kD + i] - want) <= 1e-4 * std::fabs(want) + 1e-4, "shexp with a bit-2 slot: slot 1 projected", ym2[r * kD + i], want);
      }
    }
  }
  p.slots[2].G[L] = nullptr;  // as the loader left it
  CUDA_CHECK(cudaFree(g3_dev));

  // bit 2 with bits 0 and 1 (per-layer Q, row scale R, full FFN): Q, the scales, no G, then R; loaded into slot 4. wo_b's output gets
  // R * (y - s0 q q^T y); the summed expert output gets y - s1 q q^T y (no R)
  const std::vector<double> qd4 = basis(g);
  std::vector<float> q4_all((size_t)kL * kD, 0.f), sc4(2 * kL, 0.f), r4_all((size_t)kL * kD, 1.f);
  sc4[2 * L] = 2.0f, sc4[2 * L + 1] = 0.75f;
  for (int i = 0; i < kD; ++i) q4_all[(size_t)L * kD + i] = (float)qd4[2 * i], r4_all[(size_t)L * kD + i] = 0.9f + 0.2f * (float)(i % 13) / 12.f;  // R far enough from 1 that the check sees it
  const uint32_t flags4 = ablit::kFlagPerLayerQ | ablit::kFlagRowScale | ablit::kFlagFfnAll;
  auto write4 = [&](const std::string& path, bool with_g, float last_scale, uint8_t sha0 = 0) {
    FILE* f = std::fopen(path.c_str(), "wb");
    const uint32_t h[6] = {2, (uint32_t)kL, (uint32_t)kD, (uint32_t)kI, 1, flags4};
    std::fwrite("DSGB10AB", 1, 8, f);
    std::fwrite(h, 4, 6, f);
    uint8_t sha[32] = {};
    sha[0] = sha0;
    std::fwrite(sha, 1, 32, f);
    std::fwrite(q4_all.data(), 4, q4_all.size(), f);
    std::vector<float> s = sc4;
    s.back() = last_scale;
    std::fwrite(s.data(), 4, s.size(), f);
    if (with_g) {  // a G section a bit-2 file must not have
      const std::vector<float> gz((size_t)kL * kI, 0.f);
      std::fwrite(gz.data(), 4, gz.size(), f);
    }
    std::fwrite(r4_all.data(), 4, r4_all.size(), f);
    std::fclose(f);
  };
  const std::string path4 = "/tmp/ablit_test_bits012.bin";
  write4(path4, false, 0.f);
  expect(ablit::load(p, path4, 1) == 4, "load v2 bits 0+1+2 returns slot 4", 4, 4);
  expect(p.slots[3].ffn_all && p.slots[3].Q[L] && p.slots[3].R[L] && p.slots[3].G[L] == nullptr && p.slot_ffn_all(4, L),
         "slot 4: per-layer Q, R, full FFN, no G", 1, 1);
  in.samp[0].ablit = 4.f, in.samp[1].ablit = 0.f, in.samp[2].ablit = 3.f;
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof in, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(y_d, y.data(), y.size() * 2, cudaMemcpyHostToDevice));
  ablit::rows_bf16(y_d, R, kD, p, L, in_d, 0);
  CUDA_CHECK(cudaMemcpy(y2.data(), y_d, y.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ym_d, ym.data(), ym.size() * 4, cudaMemcpyHostToDevice));
  ablit::ffn_rows_f32(ym_d, R, kD, p, L, in_d, 0);
  CUDA_CHECK(cudaMemcpy(ym2.data(), ym_d, ym.size() * 4, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    const int sl = ablit::slot_of(in.samp[sess[r]].ablit);
    double d0 = 0, e0 = 0;
    for (int i = 0; i < kD; ++i) d0 += qd4[2 * i] * from_bits(y[r * kD + i]), e0 += qd4[2 * i] * ym[r * kD + i];
    double e3 = 0;
    for (int i = 0; i < kD; ++i) e3 += qd3[2 * i] * ym[r * kD + i];
    for (int i = 0; i < kD; ++i) {
      if (sl == 4) {
        const double want = r4_all[(size_t)L * kD + i] * (from_bits(y[r * kD + i]) - sc4[2 * L] * qd4[2 * i] * d0);
        expect(std::fabs(from_bits(y2[r * kD + i]) - want) <= 0.01 * std::fabs(want) + 1e-2, "slot 4 wo_b: R (y - s0 q q^T y)", from_bits(y2[r * kD + i]), want);
        const double wf = ym[r * kD + i] - sc4[2 * L + 1] * qd4[2 * i] * e0;
        expect(std::fabs(ym2[r * kD + i] - wf) <= 1e-4 * std::fabs(wf) + 1e-4, "slot 4 full FFN: y - s1 q q^T y, no R", ym2[r * kD + i], wf);
      } else if (sl == 0) {
        expect(y2[r * kD + i] == y[r * kD + i], "slot 4 batch: stock wo_b keeps its bits", 0, 0);
        expect(std::memcmp(&ym2[r * kD + i], &ym[r * kD + i], 4) == 0, "slot 4 batch: stock FFN keeps its bits", 0, 0);
      } else {  // slot 3: wo_b by s0 = 1 (shared Q), its full FFN by s1 = 1
        const double wf = ym[r * kD + i] - sc3[2 * L + 1] * qd3[2 * i] * e3;
        expect(std::fabs(ym2[r * kD + i] - wf) <= 1e-4 * std::fabs(wf) + 1e-4, "slot 4 batch: slot 3 full FFN unchanged by slot 4", ym2[r * kD + i], wf);
      }
    }
  }

  // a bit-2 file that carries a G section is refused (trailing bytes): load ends the process, so a child runs it (the refusal comes
  // before any GPU call)
  const std::string path5 = "/tmp/ablit_test_bit2_with_g.bin";
  write4(path5, true, 0.f);
  {
    std::fflush(nullptr);  // nothing buffered is written twice by the child
    const pid_t pid = fork();
    if (pid == 0) {
      if (!std::freopen("/dev/null", "w", stderr)) _exit(3);
      ablit::Pack q5;
      ablit::load(q5, path5, 1);
      _exit(0);  // loaded: wrong
    }
    int st = 0;  // waited for at most 30 s: a child that hangs (in its exit handlers, say) is killed and the check fails
    pid_t got = 0;
    for (int i = 0; i < 300 && (got = waitpid(pid, &st, WNOHANG)) == 0; ++i) usleep(100000);
    if (got == 0) {
      kill(pid, SIGKILL);
      waitpid(pid, &st, 0);
    }
    expect(WIFEXITED(st) && WEXITSTATUS(st) == 1, "a bit-2 file with G is refused (the loader exits 1)", WIFEXITED(st) ? WEXITSTATUS(st) : -1, 1);
  }

  // the fingerprint covers a bit-2 file whole: the same file twice gives one print; one scale changed gives another
  {
    const std::string pa = "/tmp/ablit_test_print_a.bin", pb = "/tmp/ablit_test_print_b.bin", pc = "/tmp/ablit_test_print_c.bin";
    write4(pa, false, 0.f);
    write4(pb, false, 0.5f);
    write4(pc, false, 0.f, 1);  // the header alone differs (one byte of its sha256 field)
    ablit::Pack a1, a2, b1, c1;
    ablit::load(a1, pa, 1), ablit::load(a2, pa, 1), ablit::load(b1, pb, 1), ablit::load(c1, pc, 1);
    expect(a1.slots[0].print != c1.slots[0].print, "the header alone changed: another print", 0, 0);
    expect(a1.slots[0].print == a2.slots[0].print && a1.slots[0].print != 0, "a bit-2 file's print is its own", 0, 0);
    expect(a1.slots[0].print != b1.slots[0].print, "one scale changed: another print", 0, 0);
    expect(a1.print() != b1.print(), "and another set print", 0, 0);
  }

  input_vectors(g, path, in, in_d, sess, R, L);
  steer_vectors(g, path, in, in_d, sess, R, L);

  CUDA_CHECK(cudaDeviceSynchronize());
  std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
  return fails ? 1 : 0;
}
