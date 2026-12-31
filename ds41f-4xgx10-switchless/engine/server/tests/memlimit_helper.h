// A stand-in for pico-memlimit on a unix socket. Host only.
#pragma once
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

// "read" answers both limits; "set worker N", "set front N"
struct Helper {
  std::string path;
  int fd = -1;
  std::atomic<bool> stop{false};
  std::mutex mu;
  uint64_t worker = 128ull << 20, front = 840ull << 20;
  uint64_t front_anon = 0;
  uint64_t front_current = 0;
  uint64_t front_max = 3708ull << 20, worker_max = 8192ull << 20;  // its ranges' tops (deploy/pico-memlimit.rank0.json.example)
  uint64_t worker_anon = 0;
  std::atomic<bool> refuse_lower{false};
  std::atomic<int> set_ms{0}, read_ms{0};  // how long an answer takes
  std::atomic<bool> refuse_raise{false}, refuse_front_raise{false}, refuse_front_lower{false};
  int reads = 0;
  std::function<void()> gate;                      // before a line is set: returns when it may be
  std::function<void(uint64_t)> on_set, on_front;  // the worker's limit and the front's, each time one is set
  std::function<void()> on_read;                   // before a read is answered
  int past = 0;                                    // so many lines were past the ranges
  std::atomic<int> sets_left{-1};                  // so many of the worker's limits are set (-1: all)
  std::thread th;
  explicit Helper(std::string p, std::function<void()> g = {}, std::function<void(uint64_t)> set = {}, std::function<void(uint64_t)> set_front = {})
      : path(std::move(p)), gate(std::move(g)), on_set(std::move(set)), on_front(std::move(set_front)) {
    unlink(path.c_str());
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
    bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
    listen(fd, 8);
    th = std::thread([this] { loop(); });
  }
  ~Helper() {
    stop = true;
    shutdown(fd, SHUT_RDWR);
    close(fd);
    th.join();
    unlink(path.c_str());
  }
  void loop() {
    while (!stop) {
      const int c = accept(fd, nullptr, nullptr);
      if (c < 0) return;
      char b[256];
      const ssize_t n = read(c, b, sizeof b - 1);
      std::string line = n > 0 ? std::string(b, (size_t)n) : "", out;
      if (line.rfind("read", 0) == 0 && read_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(read_ms));
      if (line.rfind("read", 0) == 0 && on_read) on_read();
      const bool in_range = !past_range(line);
      if (line.rfind("set ", 0) == 0 && gate && in_range) gate();
      if (line.rfind("set worker", 0) == 0 && set_ms > 0 && in_range) std::this_thread::sleep_for(std::chrono::milliseconds(set_ms));
      {
        std::lock_guard<std::mutex> l(mu);
        unsigned long long v = 0;
        if (line.rfind("read", 0) == 0) {
          ++reads;
          out = "ok worker_id=w1 worker_limit=" + std::to_string(worker) + " worker_max=" + std::to_string(worker) +
                " worker_anon_shmem=" + std::to_string(worker_anon) + " front_high=" + std::to_string(front) +
                (front_current ? " front_current=" + std::to_string(front_current) : std::string()) +
                (front_anon ? " front_anon_shmem=" + std::to_string(front_anon) : std::string()) + "\n";
        } else if (std::sscanf(line.c_str(), "set worker %llu", &v) == 1) {
          past += v > worker_max;
          if (v > worker_max) out = "err out of range [134217728, " + std::to_string(worker_max) + "]\n";
          else if ((refuse_lower && v < worker) || (refuse_raise && v > worker) || sets_left == 0) out = "err refused\n";
          else worker = v, sets_left -= sets_left > 0, out = "ok worker " + std::to_string(v) + "\n";
          if (on_set) on_set(worker);
        } else if (std::sscanf(line.c_str(), "set front %llu", &v) == 1) {
          past += v > front_max;
          if (v > front_max) out = "err out of range [880803840, " + std::to_string(front_max) + "]\n";
          else if ((refuse_front_raise && v > front) || (refuse_front_lower && v < front)) out = "err systemctl set-property: refused\n";
          else front = v, out = "ok front " + std::to_string(v) + "\n";
          if (on_front) on_front(front);
        } else {
          out = "err what\n";
        }
      }
      (void)!write(c, out.data(), out.size());
      close(c);
    }
  }
  int over() {
    std::lock_guard<std::mutex> l(mu);
    return past;
  }
  bool past_range(const std::string& line) {
    std::lock_guard<std::mutex> l(mu);
    unsigned long long v = 0;
    return (std::sscanf(line.c_str(), "set worker %llu", &v) == 1 && v > worker_max) || (std::sscanf(line.c_str(), "set front %llu", &v) == 1 && v > front_max);
  }
  uint64_t w() {
    std::lock_guard<std::mutex> l(mu);
    return worker;
  }
  uint64_t f() {
    std::lock_guard<std::mutex> l(mu);
    return front;
  }
  int r() {
    std::lock_guard<std::mutex> l(mu);
    return reads;
  }
};
