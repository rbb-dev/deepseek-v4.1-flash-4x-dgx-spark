// What the image encoder beside decode keeps of the jobs whose flight was freed (img_free) before the worker ended them. The worker ends every job it
// was given, dropped or not, and records the end (the state of the image) only for a job whose flight is still there; a dropped job's end is forgotten,
// so no record of a flight that is gone is left behind. A stored image's load that lost its flight is held in this book with its entry (still pinned in
// the store: the worker may be reading its blocks) until the engine's thread releases it at a command, in the same order on every rank: rank 0 issues
// that command once its own worker has ended the job (the ranks' votes make that the end on every rank). Jobs are told apart by a serial number, not by
// (flight, image), so that a later job of the same name is never taken for a dropped one. A dropped load is looked up by (flight, image), which
// relies on flight keys never being reused (the server's keys only count up): were one reused, the release command of a dropped load would meet
// the new job's name. Host only; the caller holds the lock of the worker's queue.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace model::vitdrops {

template <class Entry>
class Book {
 public:
  // An encode whose worker has not ended it lost its flight: its end will not be recorded.
  void drop_encode(uint64_t serial) { skip_.insert(serial); }
  // A stored image's load lost its flight. `ended`: the worker has already ended it. Its entry stays held until release().
  void drop_load(uint64_t serial, int key, int span, const Entry& entry, bool ended) {
    Orphan o;
    o.key = key, o.span = span, o.entry = entry, o.ended = ended;
    orphans_[serial] = o;
  }
  // The worker has ended job `serial`: whether its end is to be recorded. False for a dropped job (a dropped load is marked ended).
  bool end(uint64_t serial) {
    if (skip_.erase(serial) != 0) return false;
    const auto it = orphans_.find(serial);
    if (it == orphans_.end()) return true;
    it->second.ended = true;
    return false;
  }
  // Whether (key, span) is a dropped load still held here, and whether its worker has ended it.
  bool held(int key, int span) const { return find(key, span) != orphans_.end(); }
  bool ended(int key, int span) const {
    const auto it = find(key, span);
    return it != orphans_.end() && it->second.ended;
  }
  // The dropped loads whose worker has ended them: (key, span), due for release.
  std::vector<std::pair<int, int>> due() const {
    std::vector<std::pair<int, int>> v;
    for (const auto& kv : orphans_)
      if (kv.second.ended) v.emplace_back(kv.second.key, kv.second.span);
    return v;
  }
  // Takes (key, span) out of the book and gives its entry; false when it is none.
  bool release(int key, int span, Entry* entry) {
    const auto it = find(key, span);
    if (it == orphans_.end()) return false;
    if (entry) *entry = it->second.entry;
    orphans_.erase(it);
    return true;
  }
  // Jobs dropped whose end has not come: nothing is left once every dropped job has ended and every dropped load is released.
  size_t pending() const { return skip_.size() + orphans_.size(); }

 private:
  struct Orphan {
    int key = 0, span = 0;
    Entry entry{};
    bool ended = false;
  };
  using Map = std::map<uint64_t, Orphan>;
  typename Map::const_iterator find(int key, int span) const {
    for (auto it = orphans_.begin(); it != orphans_.end(); ++it)
      if (it->second.key == key && it->second.span == span) return it;
    return orphans_.end();
  }
  typename Map::iterator find(int key, int span) {
    for (auto it = orphans_.begin(); it != orphans_.end(); ++it)
      if (it->second.key == key && it->second.span == span) return it;
    return orphans_.end();
  }
  std::set<uint64_t> skip_;
  Map orphans_;
};

}  // namespace model::vitdrops
