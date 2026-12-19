// The abliteration variants' fingerprint (model/ablit_print.h), on the host, no GPU. The engine sends it in CAPS so that the front end
// forgets the conversations made under a variant that is no longer the one loaded at its place. Holds:
//  P1  fnv1a64 is FNV-1a 64: the empty input gives the offset basis, "a" gives 0xaf63dc4c8601ec8c, and two calls over the halves of a
//      buffer chained through the seed give the hash of the whole buffer
//  P2  one byte changed anywhere in a file changes its print
//  P3  set_print: no variant loaded gives 0; one or more never give 0
//  P4  set_print depends on the order of the slots: the same two files swapped give another print
//  P5  set_print depends on every file: the second file changed gives another print
// Command: ablit_print_test (exit 0 = all pass)
#include <cstdio>
#include <cstring>
#include <vector>

#include "model/ablit_print.h"

static int fails = 0;
static void check(bool ok, const char* what) {
  std::printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) ++fails;
}

int main() {
  check(ablit_print::fnv1a64("", 0) == 0xcbf29ce484222325ull, "P1 the empty input gives the offset basis");
  check(ablit_print::fnv1a64("a", 1) == 0xaf63dc4c8601ec8cull, "P1 \"a\" gives FNV-1a 64's published value");
  std::vector<unsigned char> buf(4096);
  for (size_t i = 0; i < buf.size(); ++i) buf[i] = (unsigned char)(i * 131 + 7);
  const uint64_t whole = ablit_print::fnv1a64(buf.data(), buf.size());
  check(ablit_print::fnv1a64(buf.data() + 1000, buf.size() - 1000, ablit_print::fnv1a64(buf.data(), 1000)) == whole,
        "P1 two calls chained through the seed give the whole buffer's hash");
  bool every_byte = true;
  for (size_t i = 0; i < buf.size(); i += 97) {
    std::vector<unsigned char> b2 = buf;
    b2[i] ^= 1;
    every_byte = every_byte && ablit_print::fnv1a64(b2.data(), b2.size()) != whole;
  }
  check(every_byte, "P2 one byte changed anywhere changes the file's print");
  const uint64_t f1 = ablit_print::fnv1a64("first file", 10), f2 = ablit_print::fnv1a64("second file", 11), f2b = ablit_print::fnv1a64("second filf", 11);
  check(ablit_print::set_print(nullptr, 0) == 0, "P3 no variant loaded gives 0");
  const uint64_t one[1] = {f1}, two[2] = {f1, f2}, swapped[2] = {f2, f1}, changed[2] = {f1, f2b};
  check(ablit_print::set_print(one, 1) != 0 && ablit_print::set_print(two, 2) != 0, "P3 one or more variants never give 0");
  check(ablit_print::set_print(two, 2) != ablit_print::set_print(swapped, 2), "P4 the slots' order changes the print");
  check(ablit_print::set_print(two, 2) != ablit_print::set_print(changed, 2), "P5 the second file changed changes the print");
  check(ablit_print::set_print(one, 1) != ablit_print::set_print(two, 2), "P5 a variant added changes the print");
  std::printf("ablit_print_test: %s\n", fails ? "FAIL" : "all passed");
  return fails ? 1 : 0;
}
