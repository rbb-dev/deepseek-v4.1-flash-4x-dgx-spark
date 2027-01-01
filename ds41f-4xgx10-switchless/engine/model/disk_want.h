// The size a cache file is to grow back to (host only; tested by tests/start_rule_test.cpp). After a cut for want
// of room, a loss and not a choice, the size the file had before it stands beside it, in
// `<base>.want` (base = `<dir>/rank<r>.<tag>`). A start with room grows the file back to it. The record is removed when a
// size is chosen: by the dashboard (the engine's resize while serving), by --disk-gib lowered, and when the files are made anew. It holds one decimal number and a newline;
// anything else reads as no record.
// The size chosen on the dashboard stands beside it, in `<base>.size`, in the same form (diskchoice, below): a start takes it in place of --disk-gib.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <string>

namespace model::diskwant {

// the base of a spill file's path: `<dir>/rank<r>.<tag>.spill` -> `<dir>/rank<r>.<tag>` (any other path as it is)
inline std::string base_of_spill(const std::string& spill_path) {
  const std::string suffix = ".spill";
  if (spill_path.size() > suffix.size() && spill_path.compare(spill_path.size() - suffix.size(), suffix.size(), suffix) == 0) return spill_path.substr(0, spill_path.size() - suffix.size());
  return spill_path;
}

// the size the file `path` records; 0 when there is none or it is damaged
inline uint64_t read_size(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return 0;
  char buf[64];
  const ssize_t n = ::read(fd, buf, sizeof buf - 1);
  close(fd);
  if (n < 2 || buf[n - 1] != '\n') return 0;
  uint64_t v = 0;
  for (ssize_t i = 0; i < n - 1; ++i) {
    if (buf[i] < '0' || buf[i] > '9') return 0;
    const uint64_t d = (uint64_t)(buf[i] - '0');
    if (v > (UINT64_MAX - d) / 10) return 0;  // overflow
    v = v * 10 + d;
  }
  return v;
}

// the record written whole (a new file, synced, then renamed over the old one); false when it could not be
inline bool write_size(const std::string& path, uint64_t bytes) {
  const std::string tmp = path + ".new";
  const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) return false;
  const std::string text = std::to_string(bytes) + "\n";
  bool ok = ::write(fd, text.data(), text.size()) == (ssize_t)text.size() && fsync(fd) == 0;
  ok = close(fd) == 0 && ok;
  if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
    unlink(tmp.c_str());
    return false;
  }
  return true;
}

// the record removed (none is no error)
inline void clear_size(const std::string& path) {
  unlink(path.c_str());
  unlink((path + ".new").c_str());
}

inline std::string path_of(const std::string& base) { return base + ".want"; }
inline uint64_t read(const std::string& base) { return read_size(path_of(base)); }
inline bool write(const std::string& base, uint64_t bytes) { return write_size(path_of(base), bytes); }
inline void clear(const std::string& base) { clear_size(path_of(base)); }

}  // namespace model::diskwant

// The size chosen on the dashboard.
namespace model::diskchoice {

inline std::string path_of(const std::string& base) { return base + ".size"; }
inline uint64_t read(const std::string& base) { return diskwant::read_size(path_of(base)); }
inline bool write(const std::string& base, uint64_t bytes) { return diskwant::write_size(path_of(base), bytes); }
inline void clear(const std::string& base) { diskwant::clear_size(path_of(base)); }

// One rank's part of a size chosen while serving: `bytes` > 0 is recorded, < 0 takes the recorded one back. `all_kept(ok)`: whether every rank could (the four ranks'
// answer). Then resize() and the record of the size to grow back to goes; if not, every rank has its old record and resize() is not called. False: not kept, nothing changed.
template <class AllKept, class Resize>
bool change(const std::string& base, int64_t bytes, AllKept&& all_kept, Resize&& resize) {
  const uint64_t was = read(base);
  bool ok = true;
  if (bytes > 0) ok = write(base, (uint64_t)bytes);
  else if (bytes < 0) clear(base), ok = read(base) == 0;
  if (!all_kept(ok)) {
    if (was) (void)write(base, was);
    else clear(base);
    return false;
  }
  resize();
  diskwant::clear(base);
  return true;
}

}  // namespace model::diskchoice
