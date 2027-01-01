#pragma once
// prompts read together: their last rows, moved for the last experts
namespace model {

struct GroupTail {
  int from, to;
  constexpr int src(int last) const { return last / from; }  // the rank that had the row
  constexpr int dst(int k) const { return k / to; }          // the rank that finishes it
  // where row k arrives: a block of `to` rows from each rank, the row at its place among the new rank's
  constexpr int in_at(int k, int last) const { return src(last) * to + k % to; }
};

}  // namespace model
