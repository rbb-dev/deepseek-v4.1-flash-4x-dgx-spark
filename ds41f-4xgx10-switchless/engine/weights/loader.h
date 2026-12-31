// Loading a rank's weight file into one device arena: O_DIRECT reads by several threads into pinned
// staging buffers (two per thread, or one when there are no more reads than threads), each copied to the device while the
// next is read. Reads format versions 1 to 3; DeviceTensor::layout says how each tensor's bytes are arranged (dsw.h).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/die.h"
#include "weights/dsw.h"

namespace dsw {

struct DeviceTensor {
  std::string name;
  DType dtype = DType::F32;
  Layout layout = Layout::Natural;
  int ndim = 0;
  int64_t shape[4] = {0, 0, 0, 0};  // natural (logical) shape, whatever the layout
  uint64_t bytes = 0;
  uint64_t file_offset = 0;  // absolute, in the file
  uint64_t offset = 0;       // in the arena, once loaded
  uint32_t crc32c = 0;
  void* data = nullptr;  // device pointer, nullptr until loaded (or not selected)
  // beside a partner: each `piece` bytes stand `pitch` bytes
  // after the piece before (0: the tensor is whole)
  uint64_t piece = 0, pitch = 0;
};

struct LoadOptions {
  int threads = 4;               // concurrent O_DIRECT reads
  uint64_t chunk = 64ull << 20;  // bytes per read
  uint64_t limit = 0;            // stop once the arena would exceed this many bytes (tests); 0 = no limit
  bool verify_crc = false;       // afterwards copy every loaded tensor back and check its CRC
  // load only the tensors this accepts (in file order, packed into a smaller arena); empty = all
  std::function<bool(const DeviceTensor&)> select;
  // where a selected tensor goes: a caller-supplied device address with room for its `bytes` (the tensor is then
  // read straight there, takes no space in the arena, and its `data` is that address), or nullptr for the arena
  std::function<void*(const DeviceTensor&)> dest;
  bool verify_dest = false;      // afterwards check the CRC of the tensors that went to a `dest` (not the arena's)
  // two tensors of one size and layout, a piece of each in turn:
  // true for the first of a pair, with the partner's name and
  // the piece (a multiple of kAlign)
  std::function<bool(const DeviceTensor&, std::string* partner, uint64_t* piece)> beside;
  // afterwards tell the kernel the file's pages are not wanted (O_DIRECT reads leave none; this drops any that another
  // reader or writer of the file left in the page cache)
  bool drop_page_cache = false;
};

struct LoadStats {
  uint64_t bytes = 0;
  double seconds = 0, gbps = 0;      // streaming file -> device
  double verify_seconds = 0;         // when verify_crc
  // pinned host staging: the most held at once during the load (only as many workers as there are reads, each with a
  // second buffer only when it has a second read to overlap, each buffer as long as the longest read), and what is
  // still held when load() returns (0: every buffer is freed)
  uint64_t staging_peak = 0, staging_held = 0;
};

class WeightFile {
 public:
  // Reads and validates the header and TOC; with rank >= 0, also that the file is rank `rank` of `world`'s
  // (dsw::rank_mismatch), dying with the path and both ranks if not.
  explicit WeightFile(const std::string& path, int rank = -1, int world = 0);
  ~WeightFile();
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  LoadStats load(const LoadOptions& opt = {});  // allocates the arena and streams the data in

  // A paired tensor comes only from paired() and find_paired(),
  // whose callers take its stride; operator[] and find() die
  const DeviceTensor& operator[](const std::string& name) const;   // dies if missing, not loaded or side by side
  const DeviceTensor* find(const std::string& name) const;         // nullptr if missing; dies on one side by side
  const DeviceTensor& paired(const std::string& name) const;       // as operator[], one side by side too
  const DeviceTensor* find_paired(const std::string& name) const;  // as find(), one side by side too
  const std::vector<DeviceTensor>& tensors() const { return tensors_; }
  const Header& header() const { return header_; }
  void* arena() const { return arena_; }
  uint64_t arena_bytes() const { return arena_bytes_; }

 private:
  std::string path_;
  int fd_ = -1;
  Header header_{};
  std::vector<DeviceTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
  void* arena_ = nullptr;
  uint64_t arena_bytes_ = 0;
};

// The bytes from one piece to the next: `piece` where both are
// whole, their pitch where paired; dies on anything else
inline uint64_t side_step(const DeviceTensor& a, const DeviceTensor& b, uint64_t piece) {
  if (!a.pitch && !b.pitch) return piece;
  if (a.piece != piece || b.piece != piece || a.pitch != 2 * piece || b.pitch != a.pitch ||
      static_cast<const uint8_t*>(b.data) != static_cast<const uint8_t*>(a.data) + piece)
    die("weights: %s is not side by side with %s in pieces of %llu bytes", b.name.c_str(), a.name.c_str(), (unsigned long long)piece);
  return a.pitch;
}

// LoadOptions::beside for the experts: w1 and w3 (`piece`
// bytes each), the tiled ones only
inline bool experts_beside(const DeviceTensor& t, std::string* partner, uint64_t* piece, uint64_t bytes) {
  const size_t at = t.name.find(".ffn.experts.w1.weight");
  if (at == std::string::npos || t.layout != Layout::L3) return false;
  *partner = t.name.substr(0, at) + ".ffn.experts.w3.weight";
  *piece = bytes;
  return true;
}

}  // namespace dsw
