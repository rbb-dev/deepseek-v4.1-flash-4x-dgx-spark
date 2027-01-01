// img_twin.h: an image another read is making is waited for; nothing of a read that is gone holds another up (host only)
#include "server/img_twin.h"

#include <cstdio>
#include <vector>

int main() {
  using imgtwin::Made;
  using model::imgres::Key;
  int bad = 0;
  const auto check = [&](bool ok, const char* what) { bad += !ok, std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); };
  const auto key = [](int sha, int nh = 39, int low = 0) {
    Key k;
    k.sha[0] = (uint8_t)sha, k.nh = (uint16_t)nh, k.nw = 39, k.low = (uint8_t)low, k.rows = 184;
    return k;
  };
  const std::vector<Made> one = {{7, 0, key(1)}};
  check(imgtwin::made_elsewhere(one, key(1), 8, 0), "another request's image being made: waited for");
  check(!imgtwin::made_elsewhere(one, key(1), 7, 0), "one's own job is not another's");
  check(imgtwin::made_elsewhere(one, key(1), 7, 3), "the same image again in one request: waited for");
  check(!imgtwin::made_elsewhere(one, key(2), 8, 0), "other bytes: encoded");
  check(!imgtwin::made_elsewhere(one, key(1, 40), 8, 0) && !imgtwin::made_elsewhere(one, key(1, 39, 1), 8, 0), "another grid or detail: encoded");
  check(!imgtwin::made_elsewhere({}, key(1), 8, 0), "the maker gone (ended, cancelled, failed): encoded here");
  const Key img[5] = {key(1), key(2), key(1), key(3), key(4)};
  const auto of = [&](int i) { return img[i]; };
  const auto free_ = [](int) { return false; };
  check(imgtwin::unit_upto(0, 2, of, free_) == 2, "two different images go together");
  check(imgtwin::unit_upto(0, 5, of, free_) == 2, "a unit ends before an image it holds already");
  check(imgtwin::unit_upto(1, 4, of, [](int i) { return i == 3; }) == 2, "and before one another read is making");
  std::printf("%d failed\n", bad);
  return bad != 0;
}
