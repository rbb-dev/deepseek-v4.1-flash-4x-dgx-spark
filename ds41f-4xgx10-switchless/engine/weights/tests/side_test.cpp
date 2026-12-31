// dsw_side_test: w1 and w3 loaded side by side. Needs one GPU.
//   dsw_side_test [DIR]    synthetic files (not on tmpfs)
//
// 1. The loader: every piece at its place, every other tensor
//    untouched, the CRC check on
// 2. operator[] and find() die on a paired tensor
// 3. The drafter's binding reads every expert's own w1 and w3;
//    with the wrong stride the check must fail
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "dspark/dspark.h"
#include "weights/io.h"
#include "weights/loader.h"

using namespace dsw;

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

struct T {
  std::string name;
  uint64_t bytes;
  Layout layout = Layout::Natural;
};

// tensor i's bytes: a piece from a wrong place shows
std::vector<uint8_t> payload(int i, uint64_t bytes) {
  std::vector<uint8_t> v(bytes);
  for (uint64_t k = 0; k < bytes; k++) v[k] = uint8_t(k * 31 + i * 17 + (k >> 8) + (k >> 13) * 101 + (k >> 20) * 7);
  return v;
}

void make_file(const std::string& path, const std::vector<T>& ts) {
  const uint64_t data_off = align_up(kAlign + ts.size() * sizeof(TocEntry));  // as many pages of contents as needed
  std::vector<uint64_t> off;
  uint64_t at = data_off;
  for (const T& t : ts) off.push_back(at), at += align_up(t.bytes);
  std::vector<uint8_t> f(at, 0);
  Header h{};
  std::memcpy(h.magic, kMagic, 8);
  h.version = kVersion;
  h.header_bytes = sizeof(Header);
  h.rank = 0, h.world = 4;
  h.n_tensors = (uint32_t)ts.size();
  h.toc_entry_bytes = sizeof(TocEntry);
  h.toc_offset = kAlign;
  h.data_offset = data_off;
  h.data_bytes = at - data_off;
  h.file_bytes = at;
  h.alignment = kAlign;
  std::snprintf(h.model, sizeof h.model, "dsw_side_test");
  std::vector<TocEntry> e(ts.size());
  for (size_t i = 0; i < ts.size(); i++) {
    std::memset(&e[i], 0, sizeof(TocEntry));
    std::snprintf(e[i].name, sizeof e[i].name, "%s", ts[i].name.c_str());
    e[i].dtype = uint32_t(DType::F8_E4M3);
    e[i].layout = uint32_t(ts[i].layout);
    e[i].ndim = 1;
    e[i].shape[0] = ts[i].bytes;
    e[i].offset = off[i];
    e[i].bytes = ts[i].bytes;
    e[i].kind = uint32_t(SliceKind::Replicated);
    const std::vector<uint8_t> p = payload((int)i, ts[i].bytes);
    std::memcpy(&f[off[i]], p.data(), p.size());
    e[i].crc32c = crc32c(p.data(), p.size());
  }
  std::memcpy(&f[kAlign], e.data(), e.size() * sizeof(TocEntry));
  h.toc_crc32c = crc32c(e.data(), e.size() * sizeof(TocEntry));
  std::memcpy(&f[0], &h, sizeof h);
  FILE* out = std::fopen(path.c_str(), "wb");
  if (!out || std::fwrite(f.data(), 1, f.size(), out) != f.size() || std::fclose(out) != 0)
    die("%s: cannot write", path.c_str());
}

std::vector<uint8_t> dev_read(const void* p, size_t n) {
  std::vector<uint8_t> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
  return h;
}

// whether f ends the process
bool dies(const std::function<void()>& f) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    if (!std::freopen("/dev/null", "w", stderr)) _exit(3);
    f();
    _exit(0);
  }
  int st = 0;
  if (pid < 0 || waitpid(pid, &st, 0) != pid) die("dsw_side_test: fork");
  return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

LoadOptions beside(uint64_t piece) {
  LoadOptions lo;
  lo.threads = 3;
  lo.verify_crc = true;
  lo.beside = [piece](const DeviceTensor& t, std::string* partner, uint64_t* p) { return experts_beside(t, partner, p, piece); };
  return lo;
}

void loader_case(const std::string& dir) {
  constexpr uint64_t kPiece = 8192, kN = 7;
  const std::string path = dir + "/dsw_side_test.dsw";
  const std::vector<T> ts = {{"a.weight", 5000},
                             {"mtp.0.ffn.experts.w1.weight", kN * kPiece, Layout::L3},
                             {"b.weight", 9000},
                             {"layers.0.ffn.experts.w1.weight", kN * kPiece, Layout::L3},
                             {"layers.0.ffn.experts.w2.weight", kN * kPiece, Layout::L3},
                             {"mtp.0.ffn.experts.w3.weight", kN * kPiece, Layout::L3},
                             {"layers.0.ffn.experts.w3.weight", kN * kPiece, Layout::L3},
                             {"z.weight", 4096}};
  make_file(path, ts);
  for (const uint64_t chunk : {uint64_t(4096), kPiece, 3 * kPiece, uint64_t(64) << 20}) {  // 4096: less than a piece
    const std::string tag = "chunk " + std::to_string(chunk);
    WeightFile wf(path);
    LoadOptions lo = beside(kPiece);
    lo.chunk = chunk;
    wf.load(lo);  // dies on a CRC mismatch
    uint64_t want = 0;
    for (const T& t : ts) want += align_up(t.bytes);
    expect(wf.arena_bytes() == want, tag + ": the arena holds every tensor once");
    for (const char* who : {"mtp.0", "layers.0"}) {
      const std::string e = std::string(who) + ".ffn.experts.";
      const DeviceTensor &w1 = wf.paired(e + "w1.weight"), &w3 = wf.paired(e + "w3.weight");
      expect(side_step(w1, w3, kPiece) == 2 * kPiece, tag + ": " + who + " w1 and w3 are paired");
      const std::vector<uint8_t> got = dev_read(w1.data, 2 * kN * kPiece);
      uint64_t i1 = 0, i3 = 0;
      for (size_t i = 0; i < ts.size(); i++) {
        if (ts[i].name == e + "w1.weight") i1 = i;
        if (ts[i].name == e + "w3.weight") i3 = i;
      }
      const std::vector<uint8_t> p1 = payload((int)i1, kN * kPiece), p3 = payload((int)i3, kN * kPiece);
      int bad = 0;
      for (uint64_t x = 0; x < kN; x++)
        bad += std::memcmp(&got[2 * x * kPiece], &p1[x * kPiece], kPiece) != 0 ||
               std::memcmp(&got[(2 * x + 1) * kPiece], &p3[x * kPiece], kPiece) != 0;
      expect(bad == 0, tag + ": " + who + " every piece at its place (" + std::to_string(bad) + " of 7 wrong)");
    }
    bool whole = true;
    for (size_t i = 0; i < ts.size(); i++) {
      if (ts[i].name.find(".experts.w1.") != std::string::npos || ts[i].name.find(".experts.w3.") != std::string::npos) continue;
      whole = whole && dev_read(wf[ts[i].name].data, ts[i].bytes) == payload((int)i, ts[i].bytes);
    }
    expect(whole, tag + ": every other tensor byte for byte");
    expect(dies([&] { wf["mtp.0.ffn.experts.w1.weight"]; }) && dies([&] { wf.find("layers.0.ffn.experts.w3.weight"); }),
           tag + ": operator[] and find() die on a paired tensor");
    expect(!dies([&] { wf.paired("mtp.0.ffn.experts.w1.weight"); }) && !dies([&] { wf["a.weight"]; }),
           tag + ": paired() hands it out, operator[] the others");
  }
  unlink(path.c_str());
}

void drafter_case(const std::string& dir) {
  constexpr uint64_t kPiece = 576ull * 5120 / 2, kN = 128, up = kN * kPiece, up_s = kN * 576 * 160, dn_s = kN * 5120 * 18;
  const std::string path = dir + "/dsw_side_test_mtp.dsw", e = "mtp.0.ffn.experts.", sh = "mtp.0.ffn.shared_experts.";
  const std::vector<T> ts = {{e + "w1.weight", up, Layout::L3},   {e + "w1.scale", up_s, Layout::L3},
                             {e + "w3.weight", up, Layout::L3},   {e + "w3.scale", up_s, Layout::L3},
                             {e + "w2.weight", up, Layout::L3},   {e + "w2.scale", dn_s, Layout::L3},
                             {sh + "w1.weight", 576 * 5120},      {sh + "w1.scale", 18 * 160},
                             {sh + "w3.weight", 576 * 5120},      {sh + "w3.scale", 18 * 160},
                             {sh + "w2.weight", 576 * 5120},      {sh + "w2.scale", 160 * 18}};
  make_file(path, ts);
  WeightFile wf(path);
  wf.load(beside(kPiece));
  const dsk::MoeWeights m = dspark::experts_from({&wf}, 0);
  const uint8_t* base = static_cast<const uint8_t*>(wf.paired(e + "w1.weight").data);
  const std::vector<uint8_t> got = dev_read(base, 2 * up), p1 = payload(0, up), p3 = payload(2, up);
  auto wrong = [&](uint64_t step) {  // experts the kernels would not find with this stride
    int n = 0;
    for (uint64_t x = 0; x < kN; x++) {
      const uint64_t at1 = (uint64_t)(m.w1 - base) + x * step, at3 = (uint64_t)(m.w3 - base) + x * step;
      n += std::memcmp(&got[at1], &p1[x * kPiece], kPiece) != 0 || std::memcmp(&got[at3], &p3[x * kPiece], kPiece) != 0;
    }
    return n;
  };
  const int n = wrong(m.step13), planted = wrong(dsk::kExpertBytes13);
  expect(m.step13 == 2 * kPiece && n == 0, "drafter: every expert's w1 and w3 found with the binding's stride (" + std::to_string(n) + " of 128 wrong)");
  expect(planted != 0, "drafter: the binding without the step shows (" + std::to_string(planted) + " of 128 experts wrong)");
  unlink(path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string dir = argc > 1 ? argv[1] : ".";
  loader_case(dir);
  drafter_case(dir);
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
