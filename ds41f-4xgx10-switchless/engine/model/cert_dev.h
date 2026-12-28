// The certified head's view of a step's rows, on the device (model.cu cert_head, cert4.cu).
#pragma once
#include "model/ops.h"
#include "model/samp_rule.h"

namespace model {
// A sampled row (Cert::samp: a temperature up to 1, no top-k or top-p) takes the Gumbel-max winner of l / T - log(-log(u)), u
// hashed from the session's seed, the row's position and the id (ops::sample, sample.cu). That score is monotone in l, so
// the logit bounds give bounds of it, each side with another 1e-3 of slack for the roundings. A greedy row keeps the
// logit bounds.
struct CertRow {
  bool samp;
  float invT;
  uint64_t base;
};
__device__ __forceinline__ uint64_t cert_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ CertRow cert_row(const ops::StepIn* in, int b) {
  const ops::StepSamp sp = in->samp[min(max(in->sess[b], 0), ops::kMaxSess - 1)];
  CertRow r;
  r.samp = sp.temperature > 0.f;
  r.invT = r.samp ? 1.f / sp.temperature : 1.f;
  r.base = cert_mix64(sp.seed) ^ ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull);
  return r;
}
__device__ __forceinline__ float cert_noise(uint64_t base, int id) {  // log(-log(u)), as the sampler takes it
  const uint64_t h = cert_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  return logf(-logf(ops::unit(h)));  // the sampler's uniform (samp_rule.h), strictly inside (0, 1)
}

}  // namespace model
