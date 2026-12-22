// The size a cache file is to grow back to (host only; tested by tests/start_rule_test.cpp). A start whose smallest offer is below the kept files' size cuts them to
// the offer (model/start_rule.h); when the offer is the free space, that cut is a loss of room, not a choice, so each rank records beside its file, in
// `<base>.want` (base = `<dir>/rank<r>.<tag>`), the size the file had before the cut. A later start with room grows the file back to it. The record is removed when a
// size is chosen: by the dashboard (the engine's resize while serving), by --disk-gib lowered, and when the files are made anew. It holds one decimal number and a newline;
// anything else reads as no record.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <string>

namespace model::diskwant {

inline std::string path_of(const std::string& base) { return base + ".want"; }

// the base of a spill file's path: `<dir>/rank<r>.<tag>.spill` -> `<dir>/rank<r>.<tag>` (any other path as it is)
inline std::string base_of_spill(const std::string& spill_path) {
  const std::string suffix = ".spill";
  if (spill_path.size() > suffix.size() && spill_path.compare(spill_path.size() - suffix.size(), suffix.size(), suffix) == 0) return spill_path.substr(0, spill_path.size() - suffix.size());
  return spill_path;
}

// the recorded size; 0 when there is none or it is damaged
inline uint64_t read(const std::string& base) {
  const int fd = open(path_of(base).c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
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
inline bool write(const std::string& base, uint64_t bytes) {
  const std::string path = path_of(base), tmp = path + ".new";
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
inline void clear(const std::string& base) {
  unlink(path_of(base).c_str());
  unlink((path_of(base) + ".new").c_str());
}

}  // namespace model::diskwant
