// node_stats.h rail_json: one rail's counters and the PCIe link of its function, from a device directory laid out as
// /sys/class/infiniband/<device> is (a fake one here), and NVML opened only while asked (host only).
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "server/node_stats.h"

extern "C" int stub_opened();
extern "C" int stub_closed();
extern "C" void stub_refuse(int init, int handle);

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
void put(const std::string& path, const char* text) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) std::exit(2);
  std::fputs(text, f);
  std::fclose(f);
}
bool has(const std::string& j, const std::string& part) { return j.find(part) != std::string::npos; }
// a device directory with its counters and, when width > 0, a PCIe function the device link points at
std::string device(const std::string& root, const char* name, const char* pci, int width, int max_width, const char* gts,
                   const char* max_gts) {
  const std::string ib = root + "/ib/" + name;
  for (const std::string& d : {root + "/ib", ib, ib + "/ports", ib + "/ports/1", ib + "/ports/1/counters", root + "/pci"})
    mkdir(d.c_str(), 0755);
  put(ib + "/ports/1/counters/port_rcv_data", "10\n");
  put(ib + "/ports/1/counters/port_xmit_data", "20\n");
  put(ib + "/ports/1/counters/port_rcv_errors", "0\n");
  put(ib + "/ports/1/counters/port_xmit_discards", "3\n");
  if (width > 0) {
    const std::string fn = root + "/pci/" + pci;
    mkdir(fn.c_str(), 0755);
    put(fn + "/current_link_width", (std::to_string(width) + "\n").c_str());
    put(fn + "/max_link_width", (std::to_string(max_width) + "\n").c_str());
    put(fn + "/current_link_speed", gts);
    put(fn + "/max_link_speed", max_gts);
    if (symlink(("../../pci/" + std::string(pci)).c_str(), (ib + "/device").c_str()) != 0) std::exit(2);
  }
  return ib;
}
int free_port() {
  const int s = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET, a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t n = sizeof a;
  if (bind(s, (sockaddr*)&a, sizeof a) != 0 || getsockname(s, (sockaddr*)&a, &n) != 0) std::exit(2);
  close(s);
  return ntohs(a.sin_port);
}
int knock(int port) {
  const int s = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET, a.sin_port = htons((uint16_t)port), a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(s, (sockaddr*)&a, sizeof a) != 0) std::exit(2);
  return s;
}
std::string ask(int port) {
  const int s = knock(port);
  std::string out;
  if (send(s, "GET\n", 4, 0) == 4) {
    char b[4096];
    for (ssize_t n; (n = recv(s, b, sizeof b, 0)) > 0;) out.append(b, (size_t)n);
  }
  close(s);
  return out;
}
}  // namespace

int main() {
  char tmpl[] = "/tmp/node_stats_test.XXXXXX";
  const std::string root = mkdtemp(tmpl);
  {  // a rail seen in service: the function trained x1 of x4 at full speed
    const std::string j = node_stats::rail_json(device(root, "mlx5_0", "0000:01:00.0", 1, 4, "32.0 GT/s PCIe\n", "32.0 GT/s PCIe\n"));
    std::printf("     %s\n", j.c_str());
    check(j.front() == '{' && j.back() == '}', "one JSON object");
    check(has(j, "\"rx_bytes\": 40, \"tx_bytes\": 80, \"errors\": 0, \"discards\": 3"), "the counters as before (words in bytes)");
    check(has(j, "\"pci\": \"0000:01:00.0\""), "the function's PCIe address");
    check(has(j, "\"pcie_width\": 1, \"pcie_max_width\": 4"), "a narrow link: lanes now 1, at most 4");
    check(has(j, "\"pcie_gts\": 32.0, \"pcie_max_gts\": 32.0"), "its speed now and at most, in GT/s");
  }
  {  // a healthy rail
    const std::string j = node_stats::rail_json(device(root, "mlx5_2", "0002:01:00.0", 4, 4, "32.0 GT/s PCIe\n", "32.0 GT/s PCIe\n"));
    check(has(j, "\"pcie_width\": 4, \"pcie_max_width\": 4") && has(j, "\"pcie_gts\": 32.0, \"pcie_max_gts\": 32.0"), "a full link: x4 of x4, 32.0 of 32.0 GT/s");
  }
  {  // a link that trained at a lower speed with every lane
    const std::string j = node_stats::rail_json(device(root, "mlx5_4", "0004:01:00.0", 4, 4, "16.0 GT/s PCIe\n", "32.0 GT/s PCIe\n"));
    check(has(j, "\"pcie_gts\": 16.0, \"pcie_max_gts\": 32.0"), "a slow link: 16.0 of 32.0 GT/s");
  }
  {  // a device with no function link (or no device at all): nulls, never a made-up number
    const std::string j = node_stats::rail_json(device(root, "mlx5_6", "", 0, 0, "", ""));
    check(has(j, "\"pci\": null, \"pcie_width\": null, \"pcie_max_width\": null, \"pcie_gts\": null, \"pcie_max_gts\": null"), "no function: the link's fields are null");
    const std::string k = node_stats::rail_json(root + "/ib/none");
    check(has(k, "\"rx_bytes\": null") && has(k, "\"pcie_width\": null"), "no device: every field null");
  }
  {  // NVML: nothing before a request, one opening while a page asks, closed after the rest, opened again by the next
    const int port = free_port();
    const std::string rails[2] = {"none0", "none1"};
    node_stats::start(0, "127.0.0.1", port, {}, rails, 400);
    usleep(100000);
    check(stub_opened() == 0, "a start opens nothing");
    for (int i = 0; i < 4; ++i) {
      const std::string j = ask(port);
      check(has(j, "\"temp_c\": 61, \"util_pct\": 97, \"clock_mhz\": 2190, \"clock_max_mhz\": 3003, \"power_w\": 48.5"), "request " + std::to_string(i + 1) + ": every value of the GPU");
      usleep(200000);
    }
    check(stub_opened() == 1 && stub_closed() == 0, "requests closer together than the rest: opened once, still open");
    usleep(700000);
    check(stub_closed() == 1, "nobody asks: closed after the rest");
    usleep(600000);
    check(stub_opened() == 1 && stub_closed() == 1, "and left closed");
    check(has(ask(port), "\"temp_c\": 61, \"util_pct\": 97"), "the next request has every value again");
    check(stub_opened() == 2 && stub_closed() == 1, "opened a second time");
    for (int i = 0; i < 6; ++i) {  // connections that ask nothing, closer together than the rest
      const int s = knock(port);
      usleep(100000);
      close(s);
    }
    check(stub_closed() == 2, "connections without a request do not keep it open");
    stub_refuse(1, 0);
    check(has(ask(port), "\"temp_c\": null, \"util_pct\": null") && stub_opened() == 2, "refused at the opening: nulls");
    stub_refuse(0, 1);
    check(has(ask(port), "\"temp_c\": null, \"util_pct\": null") && stub_opened() == 3 && stub_closed() == 3, "no device: nulls, and closed again");
    check(has(ask(port), "\"temp_c\": 61, \"util_pct\": 97") && stub_opened() == 4, "the next request has every value");
  }
  std::string rm = "rm -rf " + root;
  if (std::system(rm.c_str()) != 0) std::printf("     (left %s)\n", root.c_str());
  std::printf("%s\n", fails ? "node_stats_test FAILED" : "node_stats_test passed");
  return fails ? 1 : 0;
}
