// model/vit_drops.h: what the encoder beside decode keeps of the jobs whose flight was freed before the worker ended them. A dropped job's end is not
// recorded (no state of an image of a flight that is gone is left behind), a dropped stored image's load keeps its entry held until its worker has ended
// it and the engine's thread releases it, and a later job of the same flight and image is never taken for a dropped one. Host only.
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>

#include "../../model/vit_drops.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

// The encoder's bookkeeping as vit_cmd.cu does it, over the same book: the records of the worker's ends (bdone), the jobs by serial.
struct Sim {
  model::vitdrops::Book<int> book;  // the entry is a number here
  std::map<std::pair<int, int>, int> bdone;
  std::map<int, int> pinned;  // entry -> pins held on it
  uint64_t serial = 0;
  struct Job {
    uint64_t serial;
    int key, span, entry;
    bool load, ended, dropped;
  };
  std::map<uint64_t, Job> jobs;
  uint64_t queue(int key, int span, bool load, int entry = 0) {
    const uint64_t s = ++serial;
    jobs[s] = {s, key, span, entry, load, false, false};
    bdone.erase({key, span});
    if (load) ++pinned[entry];
    return s;
  }
  void worker_ends(uint64_t s) {  // the worker's end of a job: its record, unless its flight was dropped
    Job& j = jobs[s];
    j.ended = true;
    if (book.end(s)) bdone[{j.key, j.span}] = 1;
  }
  void drop(int key) {  // img_free: the jobs of the flight, then its records
    for (auto& kv : jobs) {
      Job& j = kv.second;
      if (j.key != key || j.dropped) continue;
      if (j.load) book.drop_load(j.serial, j.key, j.span, j.entry, j.ended);
      else if (!j.ended) book.drop_encode(j.serial);
      j.dropped = true;
    }
    for (auto it = bdone.begin(); it != bdone.end();) it = it->first.first == key ? bdone.erase(it) : std::next(it);
  }
  int sweep() {  // the engine's commands for every dropped load whose worker ended: its entry released
    int n = 0;
    for (const auto& ks : book.due()) {
      int e = 0;
      if (book.release(ks.first, ks.second, &e)) --pinned[e], ++n;
    }
    return n;
  }
};
}  // namespace

int main() {
  {
    Sim s;
    const uint64_t a = s.queue(7, 0, false), b = s.queue(7, 1, false);
    s.worker_ends(a);
    s.drop(7);  // a had ended, b had not
    s.worker_ends(b);
    check(s.bdone.empty(), "an encode dropped with its flight before its end leaves no record when the worker ends it");
    check(s.book.pending() == 0, "and nothing of it is left in the book");
  }
  {
    Sim s;
    const uint64_t a = s.queue(7, 0, false);
    s.worker_ends(a);
    check(s.bdone.count({7, 0}) == 1, "an encode of a flight that is still there records its end");
  }
  {
    Sim s;
    const uint64_t a = s.queue(7, 0, false);
    s.drop(7);
    const uint64_t b = s.queue(7, 0, false);  // the same flight number and image again, a new job
    s.worker_ends(a);
    check(s.bdone.empty(), "the dropped job's end is not recorded under the new job's name");
    s.worker_ends(b);
    check(s.bdone.count({7, 0}) == 1 && s.book.pending() == 0, "the new job of the same name records its end");
  }
  {
    Sim s;
    const uint64_t a = s.queue(3, 0, true, 42);
    s.drop(3);  // the load is still being read
    check(s.book.held(3, 0) && !s.book.ended(3, 0) && s.book.due().empty(), "a dropped load is held, not ended: nothing is due");
    check(s.sweep() == 0 && s.pinned[42] == 1, "its entry stays pinned while the worker may be reading it");
    s.worker_ends(a);
    check(s.bdone.empty(), "the load's end is not recorded either");
    check(s.book.ended(3, 0) && s.book.due().size() == 1, "its end makes its release due");
    check(s.sweep() == 1 && s.pinned[42] == 0, "the engine's command releases the entry once");
    check(s.sweep() == 0 && s.book.pending() == 0 && !s.book.held(3, 0), "and nothing is due after it");
  }
  {
    Sim s;
    const uint64_t a = s.queue(3, 0, true, 42);
    s.worker_ends(a);
    s.drop(3);  // the load had ended when its flight went
    check(s.book.ended(3, 0) && s.book.due().size() == 1, "a load that had ended when it was dropped is due at once");
    check(s.sweep() == 1 && s.pinned[42] == 0 && s.bdone.empty(), "released, with no record left");
  }
  {
    Sim s;
    s.queue(1, 0, true, 10), s.queue(2, 0, true, 11);
    s.drop(1);
    check(s.book.held(1, 0) && !s.book.held(2, 0), "another flight's load is not dropped with it");
  }
  std::printf("vit_drops_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
