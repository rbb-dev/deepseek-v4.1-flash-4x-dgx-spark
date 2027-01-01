// The wiring: the lines that make the engine use the functions its host
// tests prove (host only). tests/serve_wiring_mutations.sh puts the defect
// each row stands for into a copy of the tree: this test must fail.
// Command: wiring_test (exit 0 = all pass)
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "model/lend.h"

#ifndef ENGINE_SRC
#error "ENGINE_SRC: the engine's source directory"
#endif

namespace {
int fails = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

std::string read(const std::string& rel) {
  std::ifstream f(std::string(ENGINE_SRC) + "/" + rel);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

bool has(const std::string& s, const std::string& lit) { return s.find(lit) != std::string::npos; }

std::string region(const std::string& src, const std::string& from, const std::string& to) {
  const size_t a = src.find(from);
  if (a == std::string::npos) return "";
  const size_t b = src.find(to, a + from.size());
  return b == std::string::npos ? "" : src.substr(a, b - a);
}

std::string member(const std::string& src, const std::string& head) {
  const size_t a = src.find(head);
  if (a == std::string::npos) return "";
  const size_t b = src.find("\n  }\n", a);
  return b == std::string::npos ? "" : src.substr(a, b - a);
}

// True when the `'` at `i` is a C++14 digit separator (`1'000`, `0xFF'FF`) and not the start of a character literal: the token before it is a number (it
// starts with a digit), not a literal's prefix (`L'a'`, `u8'a'`) or nothing (`'a'`).
bool digit_separator(const std::string& s, size_t i) {
  size_t j = i;
  while (j > 0 && (std::isalnum((unsigned char)s[j - 1]) || s[j - 1] == '_' || s[j - 1] == '.' || s[j - 1] == '\'')) --j;
  return j < i && std::isdigit((unsigned char)s[j]);
}

// The index just past the `}` that closes the `{` at `open` (npos when it never closes); braces inside comments, strings and characters do not count.
size_t block_end(const std::string& s, size_t open) {
  if (open == std::string::npos) return std::string::npos;
  int depth = 0;
  for (size_t i = open; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
      i = s.find('\n', i);
      if (i == std::string::npos) return std::string::npos;
    } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
      i = s.find("*/", i + 2);
      if (i == std::string::npos) return std::string::npos;
      ++i;
    } else if (c == '"' || c == '\'') {
      if (c == '\'' && digit_separator(s, i)) continue;
      for (++i; i < s.size() && s[i] != c; ++i)
        if (s[i] == '\\') ++i;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}' && --depth == 0) {
      return i + 1;
    }
  }
  return std::string::npos;
}

std::vector<std::string> sources() {
  namespace fs = std::filesystem;
  std::vector<std::string> out;
  for (const char* d : {"model", "common", "comm", "vision", "server", "kernels", "attn", "engram", "dspark"}) {
    const fs::path root = fs::path(ENGINE_SRC) / d;
    if (!fs::exists(root)) continue;
    for (const auto& e : fs::recursive_directory_iterator(root)) {
      if (!e.is_regular_file()) continue;
      const std::string p = e.path().string();
      if (p.find("/tests/") != std::string::npos) continue;
      const std::string ext = e.path().extension().string();
      if (ext == ".cu" || ext == ".cpp" || ext == ".cuh" || ext == ".h") out.push_back(p.substr(std::string(ENGINE_SRC).size() + 1));
    }
  }
  return out;
}

// Every CMakeLists.txt and *.cmake file under the engine directory, relative to it, in order. A build tree inside it (the directory `build`, or any folder that
// holds a CMakeCache.txt) is not walked: its generated .cmake files name the definitions of every target.
std::vector<std::string> cmake_files() {
  namespace fs = std::filesystem;
  std::vector<std::string> out;
  const fs::path root(ENGINE_SRC);
  for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
    std::error_code ec;
    if (it->is_directory() && it.depth() == 0 && (it->path().filename() == "build" || fs::exists(it->path() / "CMakeCache.txt", ec))) {
      it.disable_recursion_pending();
      continue;
    }
    if (!it->is_regular_file()) continue;
    const std::string name = it->path().filename().string();
    if (name == "CMakeLists.txt" || it->path().extension() == ".cmake") out.push_back(it->path().lexically_relative(root).generic_string());
  }
  std::sort(out.begin(), out.end());
  return out;
}
}  // namespace

int main() {
  const std::string state = read("model/state.cu"), vit_area = read("model/vit_area.cu"), model = read("model/model.cu"), serve = read("server/serve.cpp");
  const std::string main_cpp = read("server/main.cpp"), vit_cmd = read("model/vit_cmd.cu");

  {
    std::string bad;
    static const std::regex re(R"(\b(cudaStreamCreate|cudaStreamCreateWithFlags|cuStreamCreate)\s*\()");
    for (const std::string& f : sources()) {
      const std::string s = read(f);
      const size_t n = std::distance(std::sregex_iterator(s.begin(), s.end(), re), std::sregex_iterator());
      if (n) bad += " " + f + " (" + std::to_string(n) + ")";
    }
    check(bad.empty(), "W1 no engine source makes a stream with flags only (every one names its priority):" + (bad.empty() ? std::string(" none") : bad));
  }
  {
    const std::string b = member(state, "  void prepare() {");
    check(has(b, "cudaStreamCreateWithPriority(&sg, cudaStreamNonBlocking, streamprio::stream_prios(") && has(b, ").imager)"),
          "W2 the store's image stream sg is made at streamprio's imager level");
  }
  {
    check(has(vit_area, "cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, streamprio::stream_prios(lo, hi).encoder)"),
          "W3 the in-place encoder's compute streams (vit.vs) are made at the encoder's level");
    check(has(model, "cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, sp.main)") && has(model, "cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, sp.side)") &&
              has(model, "cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.side)") && has(model, "cudaStreamCreateWithPriority(&sr, cudaStreamNonBlocking, sp.side)") && has(model, "cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, sp.side)"),
          "W3 the main stream is made at sp.main and the side streams (sa sb sr sc) at sp.side");
  }
  {
    const std::string line = region(model, "model: stream priorities:", ");\n");
    check(has(line, "sp.encoder") && has(line, "sp.main") && has(line, "sp.imager") && has(line, "sp.side,") && has(line, "sp.side_shares_main()"),
          "W4 the start line prints the encoder's, the main stream's, the store's image stream's and the side streams' levels, and says when the side streams share the main stream's");
  }
  {
    const std::string b = member(serve, "  void rest_copy(int h) {");
    check(!b.empty() && has(b, "const bool beside = h > 0 && (m_.vision_busy() || pf_encoding());") && has(b, "splitpace::end_units(beside, rest_units_budget_, end_units_)"),
          "W5 rest_copy: a copy at a request's end takes splitpace::end_units when the encoder works (m_.vision_busy() or pf_encoding())");
    check(has(b, "if (h > 0 && beside) end_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);"),
          "W5 rest_copy: the units the next copy beside the encoder may write follow the time of the last one (gap_units)");
    const size_t first = b.find("return;"), issue = b.find("issue(c, true)");
    check(first != std::string::npos && issue != std::string::npos && b.find("return;", first + 1) > issue && has(b.substr(0, first), "rest_units_budget_ <= 0"),
          "W5 rest_copy returns before it issues a command only for no imager or no budget: a copy beside the encoder is never skipped");
  }
  {
    const std::string b = member(serve, "  il::BurstReader burst_reader_state(const Long& x) {");
    check(has(b, "b.waits = x.begun ? x.r.pending >= 0 && (x.r.room || pull_waits(x)) : il::join_waits(x.joining, x.jw);"),
          "W6 burst_reader_state: a begun reader waits for its pixels, the encoder, an output slot or room (pull_waits), a join for the pool");
    check(has(b, "b.can_begin = beside && !x.start_waited && il::begin_fits(pick_slot("), "W6 burst_reader_state: an unbegun reader can begin when begin_fits(pick_slot(...)) and none waits");
    check(has(serve, "burst_held_ = il_.burst_gap == 2 && il::hold_members(burst_on(), s);") && has(serve, "const bool burst_now = burst_held_;") &&
              !has(serve, "burst_now = il_.burst_gap == 2 && burst_on()"),
          "W6 the pass decides the burst (hold_members) and the run obeys it (burst_now = burst_held_)");
    check(has(serve, "loan_used_ = loan_used_ || r.rows_set == 1;") && has(serve, "rowsloan::came_free(loan_held(), loan_used_, loan_in_use())"),
          "W6 the row set's use is recorded where a prompt takes it, and came_free reads it");
    check(has(serve, "const uint64_t base_was = rq.h.base_session_id;") && has(serve, "rq.h.base_session_id = imgroom::base_after(answer, base_was, rq.h.base_session_id);"),
          "W6 a fork asked again keeps its base (imgroom::base_after)");
    const std::string raise = region(serve, "  void limits_ask(double t, Cmd& c, memlimit::Fe& fe) {", "c.pos0 = (int32_t)media_limit_mib_;");
    check(has(member(serve, "  void lease_goals(double t) {"), "lease_next(media_one_ ? 1 : ~size_t(0))") && has(serve, "return table_.book().next(limits_.lendable(0), n);"),
          "W6 tenant 2's goal is for the asks the tops let be granted (Book::next in lease_test)");
    check(has(raise, "lease_goals(t);"), "W6 the limits' raise recomputes the goals before it reads the target (lease_goals(t) first)");
    check(has(serve, "return g_limiter && limits_.due(t, table_.open() > 0 || held > 0, table_.book().waiting() > 0, media_limit_mib_, held, ask_fits());") &&
              has(serve, "if (!limits_.answer(all, 4, t, limits_target_, media_held(), ask_fits())) return;") && has(serve, "limits_target_ = {media_limit_mib_, next.fe_held()};") &&
              has(serve, "fe = memlimit::Fe{next.fe_held(), bk.fe_held(), bk.held_bytes(), next.fe_largest(), next.held_bytes()};"),
          "W6 when the limits are gathered and what their answers say is memlimit::Pace's (behaviour in memlimit_test), for the target sent");
    const std::string idle = member(serve, "  int idle_ms(int most) {");
    check(has(idle, "if (g_limiter && o_.leases) d.lower_at = limits_.lower_at(table_.open() > 0 || media_held() > 0, media_limit_mib_);"), "W6 the loop's sleeps end for the limits' lower");
    check(has(idle, "lendpace::idle_ms(d, now_s(), most)") && has(serve, "rot_.empty() ? idle_ms(250) : 0") && has(serve, "io_.pop(e, idle_ms(50))"),
          "W6 the loop's two sleeps (250 ms, 50 ms at most) follow the store's steps (lendpace::idle_ms)");
    const std::string rest = member(serve, "  void rest_copy(int h) {");
    check(has(rest, "if (h <= 0) gap_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);") && has(rest, "std::min(rest_units_budget_, gap_units_)"),
          "W6 the gap copy's budget follows the last copy (gap_units) and is the budget used");
    check(has(serve, "while (idle() && imager_work() && !splitpace::writer_yields(m_.tenant_active(), now_s() >= engram_poll_at_, lease_due_now())) {"),
          "W6 the writer ends its pass for a due poll or grant (writer_yields)");
    const std::string goals = member(serve, "  void lease_goals(double t) {");
    const std::string ltick = member(serve, "  void lease_tick() {");
    check(has(ltick, "m_.tenant_mark_idle(model::lend::kTenantWork, lease::areas_idle(table_.any_may_encode(), areas_wanted()));"),
          "W6 the work-area tenant is idle only when no request may encode and none waits for the areas (lease::areas_idle, behaviour in lease_test): the same inputs as areas_goal's");
    check(has(goals, "media_fails_ = lendpace::image_fails_kept(media_fails_, table_.book().waiting() > 0), work_fails_ = lendpace::image_fails_kept(work_fails_, areas_wanted());") &&
              has(goals, "lease::areas_goal(table_.any_may_encode(), areas_wanted(), m_.vision_state() == 1)") && has(serve, "  bool areas_wanted() const {\n"),
          "W6 an image's or a work area's failures are kept only while an ask waits (image_fails_kept); a work area's also while a reader waits for areas (any_wants_areas)");
  }
  {  // W11: a pulling request whose read reaches no image asks for no work areas at its admission (behaviour in lease_table_test and pull_test)
    auto count_of = [](const std::string& s, const std::string& lit) {
      size_t n = 0;
      for (size_t at = s.find(lit); at != std::string::npos; at = s.find(lit, at + 1)) ++n;
      return n;
    };
    check(has(serve, "  bool needs_areas = true;"), "W11 serve.cpp: a request carries whether it asks for the encoder's work areas (needs_areas, true until admission says otherwise)");
    const std::string tell = member(serve, "  bool read_reaches_no_image(const Request& rq) {");
    check(has(tell, "const bool in_flight = flying_.count(rq.h.session_id) > 0;") && has(tell, "pull::told_no_image(") && has(tell, "find_at(rq.h.base_session_id, fac)") &&
              has(tell, "lcp(src->hist, rq.prompt)") && has(serve, "return pull::covered_to(p, spans, s.img);"),
          "W11 serve.cpp: whether a read reaches no image is told by pull::told_no_image (behaviour in pull_test) from the session's (else its base's) history, never while a request of the session is in flight; the begin's cover is the same covered_to");
    const std::string adm = region(serve, "    if (o_.leases && (rq.h.flags & fe::kFlagPixels)) {\n      const uint64_t ck = conn_key(rq.conn);", "case lease::Admit::SmallE:");
    check(has(adm, "rq.needs_areas = lease::needs_areas(rq.must_encode, read_reaches_no_image(rq));") && has(serve, "  bool must_encode = false;") && has(adm, "table_.admit(ck, rq.h.req_id, rq.pulling, pull::kWindowBytes, m_.vision_state() == 1, rq.needs_areas)") &&
              has(adm, "rq.needs_areas && m_.vision_state() != 1 ?"),
          "W11 serve.cpp: admission tells the table whether the request needs the areas (admit's last argument) and names the areas as its wait only when it does");
    check(count_of(serve, "table_.peek(conn_key(rq.conn), rq.h.req_id, rq.pulling, pull::kWindowBytes, m_.vision_state() == 1, rq.needs_areas)") == 2 && has(serve, "if (a == lease::Admit::Go && rq.needs_areas) table_.promoted("),
          "W11 serve.cpp: the loop's looks at a waiting request (lease_due_now, lease_tick) pass the same, and only a request that needs the areas has them kept for it (promoted)");
    check(has(serve, "std::any_of(lease_wait_.begin(), lease_wait_.end(), [](const Request& rq) { return rq.needs_areas; }) || table_.any_wants_areas();"),
          "W11 serve.cpp: a request waiting for its lease memory counts as waiting for the areas only when it needs them (areas_wanted)");
    check(has(serve, "if (!it->needs_areas || table_.peek("), "W11 serve.cpp: a request that needs no areas is never refused for want of them (image_refusal)");
    check(has(serve, "table_.admit(ck, h.req_id, true, pull::kWindowBytes, m_.vision_state() == 1)") && has(serve, "table_.encode_done(ck, h.req_id);  // a read that reaches no image never encodes") &&
              has(serve, "lease::begin_asks_areas(f.rq.pulling, img_go, f.img.key != 0, table_.may_encode(ck, h.req_id))") && has(serve, "f.rq.must_encode = true;"),
          "W11 serve.cpp: the begin asks for the areas for a read that reaches an image whose admission did not (lease::begin_asks_areas, the re-admit), and gives them back for one that reaches none");
    const std::string refusal = member(serve, "  bool image_refusal(bool media) {");
    check(has(refusal, "!table_.wants_areas(conn_key(it->conn), it->h.req_id)") && has(refusal, "L->begun || L->resume || !o_.leases || !table_.wants_areas(conn_key(L->f.rq.conn), L->f.rq.h.req_id)") &&
              has(refusal, "end_queued(*x, fe::kUnavailable);"),
          "W11 serve.cpp: a request that waits at its begin for the areas (a read told no image that reached one) is refused for want of them like one in lease_wait_ (wait_, an unbegun reader; not a resume)");
  }
  {
    const size_t a = main_cpp.find("m.vision_beside_start("), b = main_cpp.find("startvote::decide(", a == std::string::npos ? 0 : a);
    const std::string between = a == std::string::npos || b == std::string::npos ? "" : main_cpp.substr(a, b - a);
    size_t votes = 0;
    for (size_t at = between.find("allgather_host("); at != std::string::npos; at = between.find("allgather_host(", at + 1)) ++votes;
    check(!between.empty() && votes == 1 && has(between, "comm::kCallMain0 + 6"), "W7 main.cpp: between vision_beside_start and startvote::decide the one host all-gather is main's own (kCallMain0 + 6)");
    check(has(main_cpp, "const startvote::Verdict verdict = startvote::decide(all);"), "W7 main.cpp: the verdict is decided from the votes (startvote::decide(all))");
    const std::string off = region(main_cpp, "if (verdict != startvote::Verdict::Ok) {", "if (verdict == startvote::Verdict::GatherMismatch)");
    check(has(off, "m.vision_beside_off(ring);"), "W7 main.cpp: every rank calls vision_beside_off after a verdict that is not Ok");
    size_t calls = 0, vit_calls = 0, off_calls = 0;
    for (size_t at = vit_cmd.find("allgather_host("); at != std::string::npos; at = vit_cmd.find("allgather_host(", at + 1)) {
      ++calls;
      const std::string tail = vit_cmd.substr(at, 120);
      vit_calls += has(tail, "comm::kCallVit"), off_calls += has(tail, "comm::kCallMain0 + 7");
    }
    check(calls == 4 && vit_calls == 3 && off_calls == 1,
          "W7 vit_cmd.cu holds four host all-gathers: the image vote, the unit's vote and a stored image's load vote (kCallVit) and vision_beside_off's (kCallMain0 + 7), so no helper of the start holds a fifth (" +
              std::to_string(calls) + " found)");
  }
  {  // W11: the long copy steps' counter (model/copy_run.h LongRows) is fed, merged and printed
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp");
    check(has(cmd, "e.accepted += o.rows - 1;\n      e.copy_long.add(o.step_rows, o.rows);"), "W11 cmd.cpp: every verify step feeds the long-step counter");
    check(has(region(serve, "void add(DecodeEnd& a, const DecodeEnd& b) {", "\n}\n"), "a.copy_long.merge(b.copy_long);"),
          "W11 serve.cpp: a request's decode slices merge their long-step counts");
    check(has(region(serve, "if (h.temperature > 0 && !(h.flags & fe::kFlagSeed)) {", "std::printf(\"serve: req %llu drafts:"),
              "model::copy::long_line(pr + pn, sizeof pr - pn, de->copy_long, de->vsteps + de->verified);"),
          "W11 serve.cpp: a sampled unseeded request's drafts line prints the long steps against all its verify rows");
  }
  {  // W8
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp"), adm = read("server/admission_ops.h");
    check(has(adm, "if (in.new_session) v.push_back({kStConv, in.s_h,") && has(serve, "ad.new_session = true;") && has(serve, "ad.s_h = S->h, ad.conv = h.session_id;"),
          "W8 serve.cpp: a session made for a request is told its conversation (h.session_id, the key it is made under), with the attach");
    const std::string kept = region(serve, "// every kept session's conversation is told to the store", "if (!v.empty()) state(v);");
    check(has(kept, "const uint64_t conv = s.owner ? s.owner : id;") && has(kept, "kStConv, s.h,"), "W8 serve.cpp: each kept session is told its conversation (the owner when the entry is an alternate)");
    check(has(cmd, "case kStConv: m.state_set_conv(o.h,"), "W8 cmd.cpp: the operation reaches the store on every rank");
    check(has(serve, "s.install_zone_sources();\n  s.load_kept();"), "W8 serve.cpp: the zone's sources are given to the store before the kept sessions load");
    check(has(serve, "if (zone_s_ && zone_gen_ == sess_gen_ && zone_h_ == h && zone_s_->h == h) return zone_s_;"), "W8 serve.cpp: the session is looked up once a pass (cached by handle and by the set of sessions)");
    const std::string ids = member(serve, "bool zone_ids(int h, int pos, int count, std::vector<uint8_t>* out) {");
    check(has(ids, "x->ids_out") && has(ids, "std::memcpy(out->data(), x->hist.data() + pos") && !has(ids, "idsfile::read"), "W8 serve.cpp: the ids are copied from memory; a session whose ids are out in their file gives none, and no file is read");
    // the sessions are the server thread's alone: the front-end socket's threads (class Io) are the only threads serve.cpp starts, and they never touch the sessions
    const std::string io = region(serve, "class Io {", "struct Session {");
    std::string rest = serve;
    if (!io.empty()) rest.erase(serve.find(io), io.size());
    std::string io_code;  // the class without its comment lines
    {
      std::istringstream in(io);
      for (std::string line; std::getline(in, line);) {
        const size_t a = line.find_first_not_of(' ');
        if (a == std::string::npos || line.compare(a, 2, "//") != 0) io_code += line + "\n";
      }
    }
    check(!io.empty() && has(io, "std::thread([this] {") && !has(io_code, "sess_") && !has(io_code, "Session") && !has(io_code, "Server") && !has(rest, "std::thread(") && !has(rest, "std::async(") && !has(rest, "pthread_create("),
          "W8 serve.cpp: the only threads are the front-end socket's (class Io), which names no session and no server: the sessions are the server thread's alone, so the store's callbacks read them with no lock");
  }
  {  // W9
    // In the engine's build the store's paths for a disk tier without the imager cannot be reached (the host tests' build can: it defines STORE_CORE_TEST_RULES, which
    // takes the core's refusal out): the tier is opened in one place, under the condition that turns the imager on, and the core refuses a tier without it.
    // Every assignment to a field named imager is listed, whatever the receiver (`x.imager = v`, `p->imager = v`, `x.imager |= v`, `{.imager = v}`, and a default member initialiser):
    // the model's option (mo), the server's copy of it (so), the store's flag (g), two fields of other structs (p: the stream levels, st: the room's state) and the
    // defaults of the four structs that carry the flag (each off). A new one is a new way to have a tier without the imager. (A constructor's initialiser list or a setter
    // function is not found by this row.)
    static const std::regex set_re(R"(\b(\w+)\s*(?:\.|->)\s*imager\s*[-+|&^]?=[^=])");
    static const std::regex desig_re(R"([{,]\s*\.imager\s*=[^=])");
    static const std::regex init_re(R"((?:\b(?:bool|int|unsigned)\s+|,\s*)imager\s*=\s*(\w+))");
    // the calls that open the tier, with or without a space before the parenthesis (the model's `state_disk`, the core's `disk` through a pointer or a reference of any name)
    static const std::regex tier_re(R"(\bstate_disk\s*\()");
    static const std::regex core_re(R"((?:->|\.)\s*disk\s*\()");
    std::vector<std::string> setters;
    size_t tier_calls = 0, core_calls = 0;
    std::string tier_in, core_in;  // the files that hold the calls
    for (const std::string& f : sources()) {
      const std::string s = read(f);
      for (std::sregex_iterator it(s.begin(), s.end(), set_re), end; it != end; ++it) setters.push_back(f + ":" + (*it)[1].str());
      for (std::sregex_iterator it(s.begin(), s.end(), desig_re), end; it != end; ++it) setters.push_back(f + ":(init)");
      for (std::sregex_iterator it(s.begin(), s.end(), init_re), end; it != end; ++it) setters.push_back(f + ":(default " + (*it)[1].str() + ")");
      // Model::state_disk, whatever the receiver is called: every `state_disk(` but its definition (`Model::state_disk(`) and its declaration (`void state_disk(`)
      for (std::sregex_iterator it(s.begin(), s.end(), tier_re), end; it != end; ++it) {
        const size_t at = (size_t)it->position();
        const bool definition = at >= 2 && s.compare(at - 2, 2, "::") == 0, declaration = at >= 5 && s.compare(at - 5, 5, "void ") == 0;
        if (!definition && !declaration) ++tier_calls, tier_in += " " + f;
      }
      // StoreCore::disk, through a pointer or a reference of any name
      for (std::sregex_iterator it(s.begin(), s.end(), core_re), end; it != end; ++it) ++core_calls, core_in += " " + f;
    }
    std::sort(setters.begin(), setters.end());
    std::string all;
    for (const std::string& t : setters) all += (all.empty() ? "" : " ") + t;
    check(all == "common/stream_prio.h:p model/model.h:(default false) model/state.cu:g model/store_geom.h:(default false) server/img_room.h:(default false) server/main.cpp:mo server/main.cpp:so server/serve.cpp:st server/serve.h:(default false)",
          "W9 the imager option is set in one place (main.cpp) and the store's flag in one (state.cu), no other source sets an imager field: " + all);
    check(has(main_cpp, "mo.imager = a.mode == \"serve\" && a.disk_gib > 0;") && has(state, "g.imager = opt.imager,"),
          "W9 the option is on exactly when a serve has a disk tier (--disk-gib above 0), and the store's flag is the option");
    // the one call stands inside `if (disk)` (disk needs --disk-gib above 0), which stands inside the serve branch: by braces, not by the order of the lines
    const size_t branch = main_cpp.find("if (a.mode == \"serve\") {", main_cpp.find("uint64_t store_numbers = 0;"));
    const size_t branch_end = branch == std::string::npos ? std::string::npos : block_end(main_cpp, main_cpp.find('{', branch));
    const size_t is_tier = main_cpp.find("const bool disk = a.disk_gib > 0 && !in_git_tree(disk_dir);", branch);
    const size_t if_tier = main_cpp.find("if (disk) {", is_tier);
    const size_t tier_end = if_tier == std::string::npos ? std::string::npos : block_end(main_cpp, main_cpp.find('{', if_tier));
    const size_t call = main_cpp.find("m.state_disk(", if_tier);
    const bool nested = branch != std::string::npos && branch_end != std::string::npos && is_tier != std::string::npos && if_tier != std::string::npos &&
                        tier_end != std::string::npos && call != std::string::npos && is_tier < branch_end && if_tier < tier_end && call < tier_end && tier_end <= branch_end;
    check(tier_calls == 1 && core_calls == 1 && tier_in == " server/main.cpp" && core_in == " model/state.cu" && nested,
          "W9 the disk tier is opened by one call (main.cpp's `m.state_disk(`, inside `if (disk)` in the serve branch, where disk needs --disk-gib above 0) and the model's call is the core's only (" +
              std::to_string(tier_calls) + " and " + std::to_string(core_calls) + " found:" + tier_in + " ;" + core_in + (nested ? "" : "; not nested as it must be") + ")");
    const std::string core_disk = region(read("model/store_core.cpp"), "void StoreCore::disk(", "bytes = bytes / kPoolGrain * kPoolGrain;");
    std::vector<std::string> directives;  // the function's preprocessor lines up to its next statement
    {
      std::istringstream in(core_disk);
      for (std::string line; std::getline(in, line);)
        if (!line.empty() && line[0] == '#') directives.push_back(line);
    }
    check(has(core_disk, "#ifndef STORE_CORE_TEST_RULES\n  if (bytes && !g.imager) die(\"state: the disk tier is written by the imager only") &&
              directives == std::vector<std::string>{"#ifndef STORE_CORE_TEST_RULES", "#endif"},
          "W9 StoreCore::disk ends the engine for a tier without the imager unless STORE_CORE_TEST_RULES is defined, and has no other preprocessor line around it");
    // and no engine target defines it: each line of every CMakeLists.txt and .cmake file of the engine that names it is a comment or the definition of a host test
    // (a build script's -D is not seen: tests/blind_old.sh builds a host test that way)
    static const std::regex test_def_re(R"(^\s*(#|target_compile_definitions\(\w+_test PRIVATE ))");
    std::string defines;
    size_t host_tests = 0;
    for (const std::string& rel : cmake_files()) {
      std::istringstream in(read(rel));
      for (std::string line; std::getline(in, line);) {
        if (!has(line, "STORE_CORE_TEST_RULES")) continue;
        if (std::regex_search(line, test_def_re)) host_tests += line[line.find_first_not_of(' ')] != '#';
        else defines += std::string(" ") + rel + ": " + line;
      }
    }
    check(host_tests > 0 && defines.empty(), "W9 STORE_CORE_TEST_RULES is defined by host tests only, never by an engine target, in any CMake file of the engine (" + std::to_string(host_tests) + " host tests define it)" + (defines.empty() ? "" : ":" + defines));
  }
  {  // W10: the start's cut of the disk tier. Its sequence is one function (model/start_cut.h) that main.cpp calls and store_crash_test runs behaviourally (K rows); what is read here is
     // where main.cpp calls it, the order inside it, and that no refusal, abort or exit is in it
    const std::string cmd = read("server/cmd.cpp"), gather = read("comm/host_gather.h"), cut = read("model/start_cut.h");
    const auto in_order = [](const std::string& src, std::initializer_list<const char*> tokens) {
      size_t at = 0;
      for (const char* t : tokens) {
        const size_t f = src.find(t, at);
        if (f == std::string::npos) return false;
        at = f + 1;
      }
      return true;
    };
    size_t opens = 0, applies = 0;
    for (size_t f = main_cpp.find("m.results_open()"); f != std::string::npos; f = main_cpp.find("m.results_open()", f + 1)) ++opens;
    for (size_t f = main_cpp.find("model::startcut::apply("); f != std::string::npos; f = main_cpp.find("model::startcut::apply(", f + 1)) ++applies;
    check(in_order(main_cpp, {"m.state_disk(disk_base", "model::startcut::apply(", "m.results_open()"}) && opens == 1 && applies == 1,
          "W10 main.cpp: the disk tier is opened (state_disk), the start's cut is made by the one function (startcut::apply), and only then the results' file side (results_open)");
    check(has(main_cpp, "vote == model::startcut::kVotePlan ? comm::kCallMain0 + 8 : comm::kCallMain0 + 9"),
          "W10 main.cpp: the function's two votes are the host calls kCallMain0 + 8 (the plans) and + 9 (the cut)");
    check(in_order(cut, {"o.cut_plan(", "kVotePlan);", "model::diskwant::write(base", "o.resize((size_t)d.shrink_to)", "kVoteCut);", "o.resize((size_t)d.grow_to)"}),
          "W10 start_cut.h: the cut is planned, the four plans are compared (kVotePlan), the record is written, the cut is made, the four agree it did what was planned (kVoteCut), then the growth");
    size_t cuts = 0;
    for (size_t f = cut.find("o.resize((size_t)d.shrink_to)"); f != std::string::npos; f = cut.find("o.resize((size_t)d.shrink_to)", f + 1)) ++cuts;
    check(has(cut, "if (same) o.drain();"), "W10 start_cut.h: a cut's drops are told to nobody before the server lists the kept conversations (drain)");
    check(cuts == 1, "W10 start_cut.h: one place makes the cut (plans that differ are cut the same way: to the smallest offer or file)");
    const std::string tier = region(main_cpp, "bool keep_files = false;", "if (a.rank == 0) {  // what an earlier engine left beside the cache file");
    check(!tier.empty() && !has(tier, "refuse_start(") && !has(cut, "refuse_start(") && !has(cut, "abort(") && !has(cut, "exit(") && !has(cut, "die("),
          "W10 main.cpp, start_cut.h: nothing in the disk tier's start refuses, aborts or exits: a tier's trouble never keeps the engine from serving");
    check(has(cut, "if (!same) {\n    r.freed = o.sessions().size();\n    o.forget();\n") && has(cut, "votes[i][0] == votes[0][0] && votes[i][1] == votes[0][1]"),
          "W10 start_cut.h: plans that differ (the count or the digest) hand the server nothing kept (forget) and the start goes on");
    const std::string after_cut = region(cut, "kVoteCut);", "o.resize((size_t)d.grow_to)");
    check(has(after_cut, "goods[0] && goods[1] && goods[2] && goods[3]") && has(after_cut, "if (!all_good) {") && has(after_cut, "r.freed = o.sessions().size();\n      o.forget();"),
          "W10 start_cut.h: after the cut the four vote, and if any rank differs from its plan all hand the server nothing kept (no rank leaves alone)");
    check(has(cut, "} else if (d.clear_want) {") && has(cut, "if (d.grow_to && !d.shrink_to) {") && has(cut, "if (d.grow_full && o.capacity() + (1ull << 20) >= d.grow_to) model::diskwant::clear(base);"),
          "W10 start_cut.h: a size chosen removes the record, a growth never follows a cut, a growth that reached its size removes the record");
    check(has(main_cpp, "model::startrule::tier_opens(decision)"), "W10 main.cpp: a reused tier is opened whatever its size (tier_opens), not only when it is at least what a new tier is made of");
    check(has(main_cpp, "if (!m.state_disk_capacity() && !keep_files) {") && has(main_cpp, "keep_files = decision.keep;"),
          "W10 main.cpp: a start with no tier for want of room (every file fit and alike) does not delete the cache files");
    check(has(main_cpp, "if (!reuse) model::diskwant::clear(disk_base);"), "W10 main.cpp: files made anew leave no record of an older file's size");
    const std::string resize = region(cmd, "case kStDiskSize:", "case kStFactor:");
    check(has(resize, "m.state_disk_resize(") && has(resize, "diskwant::clear(") && !has(resize, "if (m.state_disk_resize("),
          "W10 cmd.cpp: a size chosen while serving (the dashboard's) removes the record of the size to grow back to, on every rank, whether or not the size changed");
    const std::string idle = member(serve, "  void resize_idle() {");
    check(has(serve, "    ssd_chosen_ = lendpace::ssd_chosen_after(c.ssd_gib, m_.state_disk_capacity(), ssd_chosen_);\n") && has(idle, "if ((!ssd_pending_ && !ssd_chosen_) ||") &&
              has(idle, "lendpace::ssd_op_grains(pend, chosen, cap)") && has(idle, "state({{kStDiskSize, -1, grains, 0}});"),
          "W10 serve.cpp: a CONFIG for the size in force waits as a size chosen (lendpace::ssd_chosen_after, behaviour in lend_pace_test) and is sent to every rank as the size in force itself (ssd_op_grains)");
    check(has(idle, "lendpace::ssd_in_force(pend, cap)") && !has(idle, "ssd_tier_bytes(pend) == cap"),
          "W10 serve.cpp: the size that waited is the size in force by now by the same rule as the CONFIG's (lendpace::ssd_in_force: the figure the dashboard shows), not by the exact block-rounded size");
    check(has(gather, "case 18:") && has(gather, "case 19:"), "W10 host_gather.h: the start's two votes (kCallMain0 + 8 and + 9) have their names among the start-up calls");
  }
  {
    const std::string serve = read("server/serve.cpp");
    check(!has(serve, "img.rows > 0, x") && !has(serve, "img.rows > 0, q") && !has(serve, "img.rows > 0, m_.") && !has(serve, "img.rows > 0, whole_ms") && !has(serve, "img.rows == 0 && !"),
          "W12 serve.cpp: no rule that orders reads asks whether the conversation holds an image");
    check(has(serve, "return pull::image_read(f.rq.spans, f.img_found ? 0 : (int)(f.rq.prompt.size() + (resume ? f.out.size() : 0)) - rows);") &&
              has(serve, "return x.begun ? pull::image_read(x.f.rq.spans, x.r.pos) : image_read(x.f, x.rows, x.resume);"),
          "W12 serve.cpp: a prompt is an image request while image rows are left from where it reads (pull::image_read, behaviour in pull_test)");
    const std::string begin = region(serve, "  Begin pf_begin(Flight& f, bool resume,", "if (!img_go) {");
    check(has(begin, "if (pull::holds_for_images(pull::reaches_images(f.rq.spans, q), !r.whole, !images_beside() && image_readers(&f) > 0, enc_mark_.active() && enc_mark_.req != h.req_id)) {\n      f.img_found = true;"),
          "W12 serve.cpp: a begin whose restart reaches an image waits for another request's images (pull::holds_for_images) and counts as an image request from then on");
    check(has(serve, "return il::may_begin_beside(reads_images(reader), reads_images(q), q.joining, images_beside());") && has(serve, "return o_.leases && il_.on && m_.vision_beside_sms() > 0;") &&
              has(serve, "beside = beside && may_read_beside(*y, x);") && has(serve, "const bool beside = may_read_beside(W, q);") && has(serve, "may_read_beside(L, q) &&") &&
              has(serve, "(!third || may_read_beside(*push_, q)) &&"),
          "W12 serve.cpp: image requests are read beside each other when images are encoded beside decode with leases (il::may_begin_beside, behaviour in interleave_test), at every place that begins a second reader");
    const std::string vb = region(serve, "  int vit_beside(Reader& r, int R) {", "if (f.img_grow && img_grow(r, u)) break;");
    check(has(vb, "if (!model::vitslots::may_queue(m_.vision_out_free(), jobs_held(f), image_readers())) {\n        no_slot = i;"),
          "W12 serve.cpp: an image request queues within its share of the encoder's output slots (model/vit_slots.h may_queue, behaviour in vit_slots_test)");
    check(has(serve, "const int pixel_waits = pixel_waiters();\n    s.pending = L.begun") && has(serve, "pull_run_ = s.pending && owed_ms_ <= 0 ? pixel_waits : 0;") &&
              has(serve, "for (const auto& L : pfq_) n += (!L->r.room || L->r.enc_wait) && pull_waits(*L);") &&
              has(serve, "if (pull_run_ && pull::pixel_run_over(pull_run_, pixel_waiters())) return true;"),
          "W12 serve.cpp: the decoders' run given while the reads wait for pixels ends when any of them can read (pull::pixel_run_over, behaviour in pull_test)");
    const std::string tier = region(serve, "  int64_t img_lend_tier_need(Flight& b,", "return reclaim::lend_tier_need(");
    check(has(tier, "for (const auto& L : pfq_)\n      for (const Reader::Loan& l : L->r.loans) {"),
          "W12 serve.cpp: a lend's room on the tier counts the borrowers of every read that lent, not of this one alone");
  }
  {  // W15: a paused chunk counts by its layers
    const std::string serve = read("server/serve.cpp");
    check(has(serve, "il::second_first(rows_left(push_->r), rows_left(L.r))"), "W15 serve.cpp: the second reader and the front one");
    check(has(serve, "v.push_back({rows_left(x->r), x->arrival") && has(serve, "y->begun ? rows_left(y->r) : y->rows"), "W15 serve.cpp: the readers of a burst");
    check(has(serve, "there = std::max(there, rows_left(q->r))"), "W15 serve.cpp: the set a reader begins on");
    check(has(serve, "p && &p->r != &r) {\n      if (turns::whole_on_standing(r.rows_set, paused_on(1) != nullptr)) r.rows_set = 0, r.cap = m_.prefill_rows_cap(0);"), "W15 serve.cpp: a whole read leaves the set of a paused pass");
    check(has(serve, "bool brief = true, first = true;") && has(serve, "first = push_ && q != pfq_.front();"), "W15 serve.cpp: who goes before the paused pass");
    check(has(serve, "il::next_cut(slice_cost_, from > 0 ? paused_part(r) : new_part(R, ends), from, ends,"), "W15 serve.cpp: a slice by the part in progress");
    check(has(serve, "spent_ms() + slice_cost_.start_ms + il::kSliceMs + edge <= st.gap_ms) {"), "W15 serve.cpp: a pass begun behind the end of another fits the gap too");
    check(has(serve, "weave_to_ = il::weave_end(part, r.pos + r.mid_rows >= r.n)") && has(serve, "weave_step_ms_ = step_ms();") && has(serve, "il::weave_rate(slice_cost_, part.rows, st.share, weave_step_ms_,") && has(serve, "m_.spec_batch_rows()) : 1, weave_shut_);"), "W15 serve.cpp: a run's slices by the part in progress");
    check(has(serve, "if (weaving_ && weave_to_ <= part.end()) il::observe_woven(slice_cost_, part.rows, woven_);") && has(serve, "weaving_ = true, woven_ = {weave_rate_, weave_to_ - weave_from_, weave_step_ms_, weave_shut_};"), "W15 serve.cpp: a layer's cost from the runs' silences");
    check(has(serve, "const double L = clock.step(f.t_tok, tn);\n      if (weaving_) woven_.step(L);") && has(serve, "if (weaving_) woven_.step(L);\n      ran.step(L,"), "W15 serve.cpp: every step of one reply's run and of a shared one tells its silence");
    check(has(serve, "silence_.read(now_s(), unit_ms, oldest);") && has(serve, "if (silence_.token(now_s(), in_run_, il_.edge_measured, &sil, &reads)) {") && has(serve, "if (!kept_run_) edge_.observe(sil, reads);") && has(serve, "void admit(Request&& rq, bool front = false) {\n    if (!rot_.empty()) silence_.begin(now_s());"), "W15 serve.cpp: the edge leaves out every read of its silence");
    check(has(serve, "in_run_ = true;\n    const DecodeEnd e = decode_loop(") && has(serve, "in_run_ = true;\n    if (drafts) {\n      dend = spec_batch_loop(") && has(serve, "if (dec && !budget) sz += std::min(silence_.spent_ms(t0), spent_ms());"), "W15 serve.cpp: only a run's token ends a silence, and a piece is sized for what is left of it");
    check(has(serve, "std::max(run_edge_ms(f), edge_of(decoders_now() + more)), spent_ms());") && has(serve, "il::longer_first(t[model::ops::spec_body(of((double)n))], t[model::ops::spec_body(of(first_n_))])") && has(serve, "first_measured(L, n);"), "W15 serve.cpp: more replies in the next run make its first step longer");
    check(has(serve, "publish(true, t);\n    const bool asks = lease_notes() && !ride_.limits();\n    if (pausing) return false;") && has(serve, "if (!asks && !lend_pause_due(t, &why)) {") && has(serve, "return !waited && table_.book().waiting() > 0;"), "W15 serve.cpp: the lease notes of an image request are taken between two steps, an ask they leave waiting ends the run");
    check(has(serve, "il::StepClock clock{t_dec};") && has(serve, "if (steps_done == 0) clock.at = t_dec;\n      const double L = clock.step(t_step, tn);"), "W15 serve.cpp: a silence ends when the tokens are read, not after the next launch");
    check(has(serve, "if (weaving_ && woven_.k <= e.vsteps) woven_.step(clock.step(f.t_tok, f.t_tok));") && has(serve, "weave_shut_ = weave_to_ == part.end() && part.end() < part.all;"), "W15 serve.cpp: the last step of a run counts");
  }
  {  // a prompt's last pass in parts
    const std::string serve = read("server/serve.cpp"), cu = read("model/prefill.cu"), group = read("model/prefill_group.cu"), cmd = read("server/cmd.cpp");
    const std::string whole = member(serve, "  bool whole_now(Flight& f"), rest = member(serve, "  bool whole_rest(Reader& r) {"), may = member(serve, "  bool last_pauses(const Flight& f"), ends = member(serve, "  void read_ends(Long& P, bool member) {");
    check(has(whole, "f.whole_set = set >= 0 ? set : rows_set_of((f.rq.h.flags & fe::kFlagPromptLp) != 0, rows);\n    if (turns::whole_on_standing(f.whole_set, paused_on(1) != nullptr)) f.whole_set = 0;\n    if (goes_in_parts(f, rows, resume) || paused_on(f.whole_set)) return false;"),
          "W22 serve.cpp: such a prompt is not read whole, nor is any whose row set has a paused pass");
    check(has(serve, "r.rows_set = r.whole && f.whole_set >= 0 && m_.prefill_rows_cap(f.whole_set) > 0 ? f.whole_set : rows_set_of(every, n - q, &r);") && !has(serve, "set_of(rows)"),
          "W22 serve.cpp: a read at once takes the row set it was judged for");
    check(has(serve, "const auto taken = [&] { const Long* const p = paused_on(Q.r.rows_set); return p && p != &Q; };\n        if (turns::leaves_second_set(Q.r.rows_set == 1 && taken() && !paused_on(0),") &&
              has(serve, "Long& P = taken() && !reads_nothing(Q) ? *paused_read() : Q;"),
          "W22 serve.cpp: no other pass on the row set of a paused one");
    check(has(serve, "if (q->begun && q->r.mid_rows > 0 && (!first || rows_left(q->r) < rows_left(first->r))) first = q.get();"), "W22 serve.cpp: of two paused passes the shorter one goes on");
    check(has(serve, "fork_restores_end, pass_paused(&x) ||") && has(serve, "src->slot >= 0 && !pass_paused(src)"), "W22 serve.cpp: no bookmark from a conversation whose pass is paused, on either set");
    check(has(rest, "if (turns::whole_on_standing(r.rows_set, paused_on(1) != nullptr))") && has(rest, "Long* const first = paused_on(r.rows_set);") && has(rest, "if (first) pf_piece(first->r, 0, 0);") && has(rest, "if (first && first->r.pos >= first->r.n) read_ends(*first, false);") &&
              rest.find("read_ends(*first, false);") < rest.find("while (r.pos < r.n) {"),
          "W22 serve.cpp: a read that cannot wait finishes the paused pass on its set and ends that read, before any pass of its own");
    check(has(serve, "keptend::keeps(r.n, r.last_row, snaps, r.sampled == sampled_)") && has(serve, "r.last_row = 0, r.sampled = ++sampled_;") && has(serve, "r.sampled = sampled_ + (k == 0), sampled_ = r.sampled;"),
          "W22 serve.cpp: a prompt's end is kept from the last sampling pass only");
    check(has(serve, "return groups_on() && il_.on && !paused_on(0) && il::group_takes("), "W22 serve.cpp: no group on the row set of a paused pass");
    check(has(serve, "Long& Q = due_reader(burst_reader(") && has(serve, "if (shorter_waits(*p)) weave_to_ = std::min(weave_to_, weave_from_ + il::due_layers(slice_cost_, part.rows, r.due_ms));") &&
              has(serve, "        if (ok) pass_ran(r, ms);\n") && has(serve, "if (weaving_run) pass_ran(r, il::span_ms(slice_cost_, part, r.mid_from, at > 0 ? at : weave_to_));") && has(rest, "pass_ran(r, 1e3 * (now_s() - t0));") &&
              has(serve, "      pass_ran(g[0]->r, ms);\n"),
          "W25 serve.cpp: a long prompt's pass has layers due for every short one's before it, and gets them");
    check(has(region(serve, "          if (e == 1) {", "            break;\n          }"), "            pass_ran(r, ms);\n"), "W25 serve.cpp: an image encoded ahead of its read counts for it");
    check(has(serve, "one_pass(r) && r.n - r.q < q->r.n - q->r.q") && has(serve, "q->r.rows_set != p.r.rows_set && one_pass(q->r)"), "W25 serve.cpp: between two long prompts the one with fewer rows left goes first as ever");
    check(has(serve, "[&](const auto& q) { return q.get() == p; }) && p->r.mid_rows > 0) {"), "W22 serve.cpp: a read that ended inside the run is not touched behind it");
    check(has(serve, "if (weave_rate_ < 1 || !m_.prefill_paused(weave_set_)) return;"), "W22 serve.cpp: a run planned before such a read carries nothing");
    check(has(may, "!image_read(f, rows, resume)") && has(may, "(resume || !(f.rq.h.flags & fe::kFlagPromptLp))") && has(may, "!(resume ? rows <= o_.small_rows : stepped((int)f.rq.prompt.size(), rows))") && has(may, "slices_on()"),
          "W22 serve.cpp: not images, a scored prompt or one a decode step reads");
    check(has(serve, "parts ? il::part_room(r.part_ms, st.gap_ms - sz) : st.gap_ms - sz, wove_ && !parts);") && has(serve, "std::min(r.part_ms, st.gap_ms - edge_ms(weave_step_ms_))"), "W22 serve.cpp: a part never passes the gap");
    check(has(serve, "sliced && r.part_ms > 0 ? il::steps_before_part(budget_ran_, sp, r.part_ms) : il::decoders_first(") && has(serve, "if (dec && parts) budget_ran_ = true;"), "W22 serve.cpp: a prompt that has just begun reads at once, one behind another's part after a step");
    check(has(serve, "const bool planned = window_steps_ > 0;") && has(serve, "owed_ms_ = splitpace::owed_left(owed_ms_, 1e3 * (now_s() - t0), true, planned && dec_end_ != ran ? weave_step_ms_ : 0.0);") &&
              has(read("server/split_pace.h"), "if (planned_ms > ran_ms) ran_ms = planned_ms;"),
          "W22 serve.cpp: that run pays the step it was planned as");
    check(has(serve, "weave_to_ = in.end;\n            if (window_steps_ != 0) window_steps_ = 1;") && has(serve, "weave_rate_ = std::min(weave_rate_, in.rate);"), "W22 serve.cpp: the run between two parts");
    check(has(serve, "if (drafts && c.groups < 2 && runstart::may_start(c.turn_steps, burst_ms_ > 0)) start = start_from_kept(fl, e, c);") && has(serve, "if (c.spec && runstart::may_start(0, burst_ms_ > 0))\n      start = first_step(1,"),
          "W23 serve.cpp: the replies' window beside a prompt starts from the rows they kept");
    check(has(serve, "window_steps_ >= 0 ? window_steps_ : il::window_steps(burst_ms_, first_ms_ + s.more_ms, weave_step_ms_, s.rows > 0);") && has(serve, "if (o_.spec) c.turn_steps = window_count(start);") &&
              has(serve, "if (const int w = o_.turn_rule && drafts ? window_count(start) : 0; w > 0) {") && has(serve, "if (dec && sliced) sz += next_first().more_ms;"), "W23 serve.cpp: and is planned with that step's price, as the part before it is");
    check(has(serve, "return runstart::first_step(\n") && serve.find("runstart::first_step(") == serve.rfind("runstart::first_step(") && !has(serve, "runstart::in_gap(") && !has(serve, "runstart::sum_of("), "W23 serve.cpp: the plan and the run have one decision");
    check(has(serve, "(sliced ? !r.mid_rows : budget || !dec) && r.pos + R >= r.n)"), "W22 serve.cpp: prompts that wait together are still read by one pass");
    check(has(ends, "if (pf_end(P.r)) {") && has(ends, "drop_long(&P);") && has(serve, "if (!ok || r.pos >= r.n) read_ends(P, budget);"), "W22 serve.cpp: a read's end");
    check(has(serve, "il::observe_slice(slice_cost_, paused_part(r), from, paused ? r.mid_from : paused_part(r).total(), ms);"), "W22 serve.cpp: every slice teaches its part's cost");
    const std::string replay = region(cu, "void Model::Impl::ced_replay(", "// ---- the prompt's log-probabilities"), pass = region(cu, "uint64_t Model::Impl::prefill(int a, int M,", "// A prompt's last row through the head");
    check(has(replay, "for (int L = 20; L < kLayers; ++L) {\n    if (L <= kSpecLayer0 && pause_at(L)) return;") && has(pass, "for (int L = 0; L < (two ? 0 : ced ? 20 : kLayers); ++L) {\n    if (L <= kSpecLayer0 && pause_at(L)) break;"),
          "W22 prefill.cu: the replay and a pass of every layer pause too, never where the draft windows' rows are made");
    check(has(pass, "ced_replay(a + M, at_end);\n      if (dropped()) return ~0ull;\n      next_slot();"), "W22 prefill.cu: the sample's slot is the one after the steps that ran in the replay");
    check(has(cu, "if (prefill_paused(rows_set)) die(") && has(cu, "if (rows_set < 0 || rows_set > 1 || prefill_paused(rows_set)) die(") && has(group, "if (prefill_paused(0)) die("), "W22 model: no pass on the row set of a paused one");
    check(has(read("model/prefill.h"), "  } slice[2];\n  Slice& own_slice() { return slice[rs == &rows ? 0 : 1]; }") && has(cu, "Prefill::Slice& s = p.own_slice();\n  if (s.cut <= 0 || s.cut != s.base + L) return false;"), "W22 model: a paused pass a row set");
    check(has(cmd, "const int slot = m.slot(), end = m.prefill_layers(c.weave_set) + m.prefill_replay(c.weave_set);"), "W22 cmd.cpp: the pass's end is behind the replay");
  }
  {  // two passes' second halves in one read
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp"), two = read("model/prefill_two.cu"), cu = read("kernels/prefill.cu"), band = read("kernels/down_band.cuh");
    check(has(serve, "(model::Model::prefill_apart_asked() ? kPfApart : 0) |") && has(cmd, "if (!(c.flags & kPfResume)) m.prefill_apart((c.flags & kPfApart) != 0),") &&
              has(two, "A.pair = !pf_apart && dsk::moe_band_pair(ch, A.rq, B.rq);") && two.find("prefill_pair()") == two.rfind("prefill_pair()"),
          "W32: rank 0's command says whether, for every rank");
    check(has(serve, "(uint32_t)(model::Model::pair_rows() / 64) * kPfFrom;") && has(cmd, "m.prefill_from((int)(c.flags / kPfFrom & 127) * 64);") && has(two, "A = first_half(M, pf_from, cap), B = M - A;") &&
              two.find("pair_rows()") == two.rfind("pair_rows()") && has(serve, "o_.prefill_rows, model::Model::pair_rows(), slices_on()"),
          "W32: and from how many rows on a piece goes as two");
    const std::string rule = region(two, "int Model::Impl::halves_first(int M, bool ced) {", "return A;");
    check(rule.find("!pair_at(M, pf_from)") < rule.find("halves_ready()") && has(rule, "halves_ready()"), "W32 prefill_two.cu: a piece of fewer rows never builds the halves' arrays");
    check(has(read("model/halves.h"), "kHalfRows = 1024, kPairLeast = 2 * kHalfRows + 64;") && has(cu, "from && (from < 2112 || from > 8128 || from % 64)"), "W32: never from fewer rows than can be cut");
    check(has(cu, "QA + QB <= kBandGroup && (size_t)4 * (QA + QB) * kBandCols * 4 <= ch.cap;"), "W32 prefill.cu: only what one group and the ring's buffer hold");
    check(has(two, "p.joint.ws, st, A.pair);") && has(cu, "if (pair) launch_pdl(k_moe_band_whole,") && has(cu, "c = pair ? 1 : which * 2 + half;"), "W32: the list of whole experts is made and used");
    check(has(two, "if (A.pair)\n    dsk::moe_band_down(ch, p.band, dsk::kBandPair,") && has(two, "A.pair ? dsk::kBandLast + h->which : h->which,") && has(cu, "band = last ? kBands - 1 : 0; band < (pair ? kBands - 1 : kBands);"),
          "W32: every band once, the last one a pass at a time");
    check(has(band, "if ((int)row >= QA) to = out2 +") && has(two, "dsk::prefill_comb_blocks(), B.rs->mid);"), "W32: each pass gets its own rows back");
  }
  {  // a scored prompt's price
    const std::string serve = read("server/serve.cpp"), whole = member(serve, "  double whole_ms(const Flight& f, int rows, bool resume = false) const {"), now = member(serve, "  bool whole_now(Flight& f, int rows, bool resume = false, int set = -1) {");
    check(has(serve, "return (f.rq.h.flags & fe::kFlagPromptLp) != 0; }") && has(serve, "return scored(f) ? score_cost_ : il_cost_; }") && has(serve, "il::Cost score_cost_ = il::scored_cost();"), "W26 serve.cpp: which price a prompt has");
    check(has(whole, "il::whole_read_ms(cost_of(f), rows,") && !has(whole, "il_cost_") && has(now, "il::read_whole_now(il_, cost_of(f), rows,") && !has(now, "il_cost_"), "W26 serve.cpp: whether it is read whole");
    const std::string piece = region(serve, "        const il::Cost& cost = cost_of(P.f);\n", "        const int img_in = img_rows_in(P.f, r.pos, R);");
    check(has(piece, "il::burst_unit(sr, cost, r.pos") && has(piece, "il::piece_rows_img(sr, cost, sz, dec, img_of)") && !has(piece, "il_cost_"), "W26 serve.cpp: how many rows a piece has");
    check(has(serve, "r.end < 0 && r.score == scored(P.f)) il::observe_piece(r.score ? score_cost_ : il_cost_, R,"), "W26 serve.cpp: a piece teaches its own price only");
  }
  {  // the log's record of a read
    const std::string serve = read("server/serve.cpp"), lines = member(serve, "  void beside_lines() {"), note = member(serve, "  void note_token(Flight& f, double t) {"), piece = member(serve, "  bool pf_piece(Reader& r, int R, int next_rows, int cut = 0) {"),
                      hook = member(serve, "  bool step_hook(uint64_t& word, bool pausing) {"), loop = member(serve, "  void loop() {"), ends = member(serve, "  void end_images(Flight& f) {");
    check(has(serve, "il::part_ms(slice_cost_.read_ms(left), step_ms(), il_.gap_ms)") && has(serve, "il::read_parts(slice_cost_.read_ms(rows), step_ms(), il_.gap_ms) > 1"), "W22 serve.cpp: the parts know the limit");
    check(has(note, "if (!beside_.v.empty()) beside_.token(f.t_tok, t);\n    if (f.t_tok > 0)"), "W24 serve.cpp: a silence is told from the reply's token before, and costs nothing with no record open");
    check(has(serve, "if (!r.whole && !rot_.empty()) beside_.v.push_back({h.req_id, t0, n - q});") && has(serve, "if (il::BesideRead* const b = beside_.of(f.rq.h.req_id)) b->to = t_first;"), "W24 serve.cpp: from the read's begin to its first token");
    check(has(lines, "il::decodes(f.parked, f.rq.wait.waits()) && f.t_tok > 0 && f.t_tok < to;") && has(hook, "beside_lines();") && has(loop, "beside_lines();"), "W24 serve.cpp: the line waits for the replies that still have a silence of it open, in the turns too");
    check(has(ends, "if (il::BesideRead* const b = beside_.of(f.rq.h.req_id)) b->to = now_s();"), "W24 serve.cpp: no record is left of a read that never gave a token");
    size_t parts = 0;
    for (size_t at = piece.find("part_read(h.req_id);"); at != std::string::npos; at = piece.find("part_read(h.req_id);", at + 1)) ++parts;
    check(parts == 3 && has(serve, "for (const Long* x : g) part_read(x->f.rq.h.req_id);"), "W24 serve.cpp: every command of a read is a part, a group's too");
    check(has(serve, "++b->windows, b->kept += kept_starts_ != kept;") && has(serve, "if (s.rows) c.flags |= kBatchKept, kept_run_ = true, ++kept_starts_;") && has(serve, "kept_run_ = true, ++kept_starts_, ++f.kept_runs;"), "W24 serve.cpp: the windows, and those from kept drafts");
  }
  {  // a large step's stream stays in the L2
    const std::string m = read("model/model.cu");
    check(has(m, "lw[L].hc_ld, exact::stream_keep(R));"), "W19 model.cu: the mixing projection's reads");
    check(has(m, "a_pre, mid, yraw, dumps ? sub : nullptr, st, keep);") && has(m, "a_pre, mid, yraw, sub, nullptr, st, keep);"), "W19 model.cu: the attention's two ends");
    check(has(m, "next_pm, x, yraw, dumps ? sub : nullptr, st, keep);") && has(m, "next_pm, x, yraw, sub, ymoe, st, keep);"), "W19 model.cu: the experts' two ends");
    check(has(region(m, "sc_live = false;\n  if (exact::stream_keep(R)) {", "if (exact::stream_keep(R)) join(sa);"), "attn::stream_release(U(x), U(mid), R, sa);"), "W19 model.cu: let go behind the last layer");
    const std::string o = read("model/ops.cu");
    check(has(o, "W(stream), s, false, keep);") && has(o, "W(yraw), nullptr, s, false, keep);"), "W19 ops.cu: the bulk form's two kernels");
  }
  {  // what is read before the wait stands behind a fence
    const std::string m = read("model/model.cu"), p = read("attn/prep.cu"), c = read("attn/compressor.cu");
    check(has(m, "    window();\n    CUDA_CHECK(cudaEventRecord(ev_keys, sb));\n") && has(m, "sb, real, 0, false);\n    if (keys_first) {\n      CUDA_CHECK(cudaEventRecord(ev_keys, sb));") && has(m, "\n  CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));"), "W29 model.cu: the first search and the attention");
    check(has(m, "if (r0) CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));"), "W29 model.cu: a large step's later searches");
    check(has(m, "    indexer(L, R, ctx);\n    join(sb);"), "W29 model.cu: the attention behind a search");
    check(has(p, "  kv_write_kernel<<<") && has(region(p, "void kv_write_kernel(", "\n}\n"), "  pdl_done();"), "W29 prep.cu: the window's writer");
    check(has(c, "  emit_kernel<<<") && has(region(c, "emit_kernel(const float* kv", "\n}\n"), "  pdl_done();"), "W29 compressor.cu: the entries' writer");
    check(has(c, "  carry_kernel<<<") && has(region(c, "void carry_kernel(", "\n}\n"), "  pdl_done();"), "W29 compressor.cu: the carry");
  }
  {  // the index scan's choice reaches all that follows it
    const std::string m = read("model/model.cu");
    check(has(m, "attn::ScanChoice choice{scan_whole, top, ps, R, pos_d, ik0.slot};") && has(m, "rank, kRanks, &choice);"), "W21 model.cu: the scan chooses over the step's rows");
    check(has(m, "comm::allgather_multi_unless(ch, seg, L == 20 ? 4 : 2, scan_whole, st);"), "W21 model.cu: the gather");
    check(has(m, "true, st, kRanks, scan_whole);"), "W21 model.cu: the merge");
  }
  {  // each projection asks the rule as itself
    const std::string m = read("model/model.cu");
    check(has(m, "exact::use_form(ce, exact::fp8_form(wide_rs_mode(), exact::kRsEngram, R));\n    dsk::gemv_fp8_rows(e_xq, e_xs, R, &es, 1, kEngramK, ce, st);"), "W28 model.cu: the Engram's");
    check(has(m, "exact::use_form(ca, exact::fp8_form(wide_rs_mode(), exact::kRsWqaWkv, R));\n    dsk::gemv_fp8_rows(yq, ys, R, seg, 2, kDim, ca, st);"), "W28 model.cu: wq_a + wkv");
    check(has(m, "exact::use_form(cq, exact::fp8_form(wide_rs_mode(), idx_src(L) ? exact::kRsWqbIx : exact::kRsWqb, R));\n    dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st);"), "W28 model.cu: wq_b");
    check(has(m, "exact::use_form(cb, exact::fp8_form(wide_rs_mode(), exact::kRsWob, R));\n    dsk::gemv_fp8_rows(oq, os, R, &bseg, 1, kOPart, cb, st);"), "W28 model.cu: wo_b");
    check(has(m, "cq.rs = rs_few() < 2 ? 0 : idx_src(L) ? 16 : 8;\n      dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st);"), "W28 model.cu: wq_b up to 16 rows");
    check(has(m, "} else if ((R == 1 || R > dsk::kLowRows) && unfused16()) {") && has(m, "y, yq, ys, st, R == 1 ? 32 * c8k.wn * c8k.wk : norm_nt(c8k, R));\n    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);"), "W28 model.cu: wq_a + wkv at one row and at 9 to 16, the norm's order the fused kernel's");
  }
  {  // W17: the start's sieve counts the memory the GPU can have at once
    const std::string m = read("server/main.cpp");
    check(has(m, "sieve::blocks(std::min({dev_free, meminfo(\"MemFree\"), mem_available()}), weights)"), "W17 main.cpp: free pages, not the page cache");
    check(has(m, "== cudaSuccess) return p;\n    cudaGetLastError();"), "W17 main.cpp: a block that cannot be had leaves no error behind");
    check(has(m, "ls.gbps);\n  spare.keep(sieve::kFirst);") && has(m, "    spare.keep(0);\n"), "W17 main.cpp: when the blocks go back");
  }
  {  // W16: the step time kept for the next plan
    const std::string serve = read("server/serve.cpp");
    check(has(serve, "if (steps > 1) last_step_ms_ = ms / steps, last_step_n_ = 1;") && has(serve, "r < model::copy::kSoloLong; ++r) ms += e.gpu_ms[r]"), "W16 serve.cpp: a run of one, long copies left out");
    check(has(serve, "ran.step(L, (size_t)(n - std::count_if(ended.begin(), ended.end()"), "W16 serve.cpp: who is left after a step");
    check(has(serve, "last_step_n_ = ran.mean_n();") && has(serve, "if (ran.n > 0) last_step_ms_ = ran.ms, last_step_n_ = ran.n;"), "W16 serve.cpp: a shared run");
    check(has(serve, "double plan_step_ms(size_t n) const { return turns::decoders_step_ms("), "W16 serve.cpp: a plan carries it to its own entries");
  }
  {  // W14: a scored prompt that is read again
    const std::string serve = read("server/serve.cpp");
    check(has(serve, "r.score = every && !resume;\n    if (r.score && q) die("), "W14 serve.cpp: only the first read of a prompt scores it");
    check(has(serve, "const bool ced = o_.ced && n - q >= kReplay && !every;"), "W14 serve.cpp: read again, it takes every layer as the first time");
    check(has(serve, "    if (r.score) {\n      m_.drain();\n      const model::PromptScores sc = m_.scores();"), "W14 serve.cpp: scores are sent for scored pieces only");
  }
  {  // W13: short prompts read together
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp");
    check(has(serve, "      return;\n    }\n    read_now(std::move(f), rows);\n  }"), "W13 serve.cpp: start() reads a whole prompt through read_now, where others that wait join it");
    const std::string now = region(serve, "  void read_now(Flight&& f, int rows) {", "  // A prompt begun outside the queue");
    check(has(now, "if (!gather_) return begin_whole(std::move(f));"), "W13 serve.cpp: a prompt that may not go with others is read as ever");
    check(has(now, "} else if (!io_.submit_waiting() || !io_.pop(e, 0)) {\n        break;"), "W13 serve.cpp: a group is what waits now: nothing is waited for");
    check(has(now, "ready_.push_front(std::move(f.rq));\n      g.open = false;"), "W13 serve.cpp: a request that may not join comes first after the group");
    check(has(serve, "il::group_takes(g, c, il_cost_, group_cost_, group_room(f, g.prompts + 1), model::Model::kGroupMax, m_.group_rows_cap());"),
          "W13 serve.cpp: a group keeps the gap and the model's limits (il::group_takes)");
    check(has(serve, "return il::room_ms(il_, std::max(run_edge_ms(f), edge_of(decoders_now() + more)), spent_ms());"),
          "W13 serve.cpp: a group's room");
    const std::string group = region(serve, "  void read_group(std::vector<Long*>& g", "\n  }\n");
    const size_t rest = group.find("if (on[k]) on[k] = pf_rest(g[k]->r);"), learn = group.find("const double taught = all_on ? 1e3 * (now_s() - t0) : ms;");
    check(rest != std::string::npos && learn != std::string::npos && rest < learn && group.find("group_cost_.observe(il_cost_, sum.prompts, sum.rows, sum.last_rows, taught, replay);", learn) == group.rfind("group_cost_.observe("), "W13 serve.cpp: a group's price is learned once its replies can go on");
    check(has(group, "const bool replay = std::any_of(p.begin(), p.end(), [](const model::GroupPrompt& x) { return x.ced; });"), "W13 serve.cpp: from a pass with a replay only");
    check(has(serve, "group_queued(g, sum, {});\n            if (g.size() > 1) {\n              read_group(g, sum, true);\n              break;"), "W13 serve.cpp: the queue's brief readers go together");
    check(has(cmd, "m.wait(run_group(m, c, g));\n      m.drain();"), "W13 cmd.cpp: every rank runs the group's pass");
  }
  // W18: the kept end of a prompt (kept_end.h)
  {
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp");
    const std::string end = member(serve, "  bool end_token(Reader& r) {"), begin = member(serve, "  Begin pf_begin(Flight& f"), rest = member(serve, "  bool pf_rest(Reader& r) {"), ask = member(serve, "  RestoreAsk restore_ask(uint64_t sid"),
                      count = member(serve, "  int rows_to_compute(const Flight& f");
    check(has(cmd, "case kStEndTake: m.prompt_end_take(o.a, o.b);") && has(end, "m_.prompt_end_sample(c.pos0, c.sp)"), "W18: the row is taken into the slot at the admission, and the token is drawn from the slot's");
    check(has(begin, "S->hist.assign(prompt.begin(), prompt.begin() + at);") && has(serve, "if (r.end < 0) S->hist.append("), "W18: the history is what the store holds from the begin on");
    check(has(begin, "src ? kept_end(*src, f, resume, p) : -1") && has(count, "kept_end(*src, f, resume, p) >= 0"), "W18: the count of rows and the begin ask by the same rule");
    check(has(ask, "restartplan::read_upto("), "W18: the read-back reaches either plan");
    check(has(serve, "if (!sliced && ok && r.pos > before && r.end < 0 && r.score == scored(P.f)) il::observe_piece("), "W18: a kept end teaches no piece cost");
    check(has(rest, "keep_end(r, &c, m_.state_info(S->h).snaps)"), "W18: an end is kept with its snapshot only");
    const std::string now = member(serve, "  void read_now(Flight&& f, int rows) {"), queued = member(serve, "  void group_queued(std::vector<Long*>& g"), due = member(serve, "  Long& due_reader(Long& first) const {");
    const auto order = [](const std::string& s, const std::string& a, const std::string& b) { return s.find(a) != std::string::npos && s.find(b, s.find(a)) != std::string::npos; };
    check(order(now, "const Begin b = pf_begin(x->f, false, g.sessions, x->r);", "if (b == Begin::Began && gather_ && x->r.end >= 0) return answer_kept(*x);") && order(now, "return answer_kept(*x);", "(in ? g.x : g.other).push_back(std::move(x));"),
          "W18: a kept end that meets a pass in the making is answered before it");
    check(order(queued, "const Begin b = pf_begin(q.f, false, sessions, q.r);", "        if (q.r.end >= 0) {\n          answer_kept(q);\n          drop_long(&q);\n          continue;\n        }\n") && order(queued, "answer_kept(q);", "sum.add(now), g.push_back(&q);"),
          "W18: and one of the queue");
    check(has(serve, "    pf_piece(x.r, 1, x.r.cap);\n    if (pf_end(x.r)) decodes_now(std::move(x.f));\n"), "W18: it decodes from there, and no paused pass is read for it");
    check(has(due, "q->r.mid_rows > 0 && q->r.part_ms > 0, reads_nothing(*q)});") && !has(due, "return first;\n    std::vector") && has(serve, "return x.begun && x.r.end >= 0 && !x.ahead;"), "W18: among the begun readers a kept end goes first");
    check(has(serve, "s.arrivals = !join_active() && !return_holds() && !answers && ("), "W18: nothing is admitted before it");
    check(has(serve, "s.reader = L.begun || answers || il::join_reads(") && has(serve, "const bool joins = L.joining && !answers;\n        if (joins && ") && has(serve, "        if (joins) {"), "W18: no conversation's return is joined before it");
    check(has(now, "const bool kept = gather_ && rows == 1 && starts_kept(f);\n    if (!kept && !group_takes(g.sum, c, f)) {") && has(now, "((!kept && now.rows == c.rows) || group_takes(g.sum, now, x->f))"), "W18: a pass that would not take the prompt holds no kept end");
    check(has(queued, "const bool kept = !q.begun && q.rows == 1 && starts_kept(q.f);") && has(queued, "if (kept ? group_cost_.ms(il_cost_, sum.prompts, sum.rows, sum.last_rows) > group_room(q.f, sum.prompts) : !group_takes(") && has(queued, "if ((kept || now.rows != v_rows) && !group_takes(sum, now, q.f)) {"), "W18: nor one of the queue, where the gap still has room");
    check(has(serve, "return kept_end(*src, f, false, p) >= 0 && choose(*src, src->slot >= 0 && !pass_paused(src), p, n, !own, true).end;"), "W18: asked by the begin's own rules");
    check(has(serve, "            others = 1e3 * (now_s() - t0);\n") && has(serve, "const double ms = 1e3 * (now_s() - t0) - others;") && has(serve, "reader_window_ms(st, ms + others, "), "W18: what is answered before a piece is not in the piece's time");
  }
  // a memory change inside a run (lend_ride.h)
  {
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp");
    const std::string one = region(cmd, "DecodeEnd spec_loop(", "\n}\n"), shared = region(cmd, "std::vector<DecodeEnd> spec_batch_loop(", "\n}\n"), ride = region(cmd, "void lend_ride_run(", "\n}\n");
    const auto before = [](const std::string& s, const std::string& a, const std::string& b) {
      const size_t x = s.find(a), y = s.find(b);
      return x != std::string::npos && y != std::string::npos && x < y && s.find(a, x + 1) == std::string::npos;
    };
    const auto once = [](const std::string& s, const std::string& a) { return s.find(a) != std::string::npos && s.find(a) == s.rfind(a); };
    check(once(one, "ride_lend(") && once(shared, "ride_lend("), "W20 cmd.cpp: each loop has one place for the change");
    check(before(one, "ride_lend(lend_seen, o.ctl, m, wd);", "if (i + 1 == launched && turns::solo_may_launch(launched, c.turn_steps, paused)) {\n      verify_next("), "W20 cmd.cpp: one reply's run: the change before the turn's launches");
    check(before(shared, "if (!q.empty() || (any && may_launch())) ride_lend(lend_seen, o.ctl, m, wd);", "if (q.empty() && any && may_launch()) {"), "W20 cmd.cpp: a shared run: the change before the turn's launches, and none behind the last step");
    check(before(ride, "if (m.step_waits()) die(", "allgather_host(") && before(ride, "lendride::differs(all, comm::kRanks); !bad.empty()) die(", "run_lend(m, c)") && before(ride, "run_lend(m, c)", "m.state_pin(run.used, run.live, run.last);"),
          "W20 cmd.cpp: no launched step waits for this thread, the ranks hold the same before anything changes, the run's pins come back");
    check(has(read("model/model.cu"), "bool Model::step_waits() const { return d_->late.on; }"), "W20 model.cu: a step that waits for its lookups");
    const std::string pause = member(serve, "  bool lend_pause_due("), hook = member(serve, "  bool step_hook("), rides = member(serve, "  bool lend_rides(int id) const {"), ask = member(serve, "  bool ride_ask(Cmd& c, memlimit::Fe& fe) {"),
                      done = member(serve, "  void ride_done("), over = member(serve, "  void ride_over() {"), tick = member(serve, "  void lend_tick() {");
    check(has(pause, "st.ride_asked = ride_.asked, st.answer_waits = ride_.waits();") && has(pause, "ride_due_ = lendpace::ride_due(st);") && has(hook, "if (ride_due_) ride_.asked = true, m_.set_ctl(word ^= kCtlLend);"),
          "W20 serve.cpp: a change that rides is asked for with the bit, once, and ends no run");
    check(has(rides, "n.covered = spare_covers((int64_t)m_.tenant_step_groups(id, image_goal_mib(id)) * model::lend::kGroupNums + m_.state_bookmark_numbers(run_marks_), {}, 0, 0);") && has(rides, "n.encoding = m_.vision_busy();") &&
              has(rides, "n.joining = join_active()") && has(rides, "return lendride::rides(n);"), "W20 serve.cpp: a grow rides when its numbers and the run's bookmarks are there without a command");
    check(has(serve, "auto short_by = [&](int64_t w) { return !spare_covers(w, keep, sid, base); };"), "W20 serve.cpp: give_back and the ride count the room by one rule");
    check(has(ask, "const bool rides = lend_rides(id), named = rides && name_live(c, reclaim::names_flights(true));") && has(ask, "return ride_.begin(rides, named, t);") && has(ask, "if (ride_.grow) ask_peak_.note("), "W20 serve.cpp: the command is judged again where it runs, names every request in flight and counts as an ask");
    check(has(done, "if (ride_.end(c.tenant, st, now_s())) lend_answer(") && has(tick, "return lend_answer(a.tenant, a.status, a.grow, t);"), "W20 serve.cpp: an answer that needs commands waits for the loop");
    check(has(done, "    reclaim_clock();") && has(tick, "    reclaim_clock();"), "W20 serve.cpp: the reclaim's clock follows a change that lands inside a run too");
    // the borrowers' limits: one set of rules in both places
    const std::string lease = member(serve, "  void lease_tick() {"), notes = member(serve, "  bool lease_notes() {"), stages = member(serve, "  void lease_stages() {"), settle = member(serve, "  void lease_settle(double t) {"),
                      gathered = member(serve, "  void ride_gathered(const memlimit::Applied* all) {"), client = read("server/memlimit_client.h");
    check(has(lease, "    lease_book(t);\n    if (limits_due(t)) {") && before(lease, "limits_ask(t, c, fe);", "if (issue(c)) run_limits(ring_, c, fe, all), limits_answer(t, all);") && before(lease, "limits_answer(t, all);", "    lease_settle(t);"),
          "W20 serve.cpp: a pass takes the leases' news, gathers the limits, then grants");
    check(has(ask, "if (o_.leases && ride_.limits() && limits_due(t)) {\n      lease_book(t);\n      limits_ask(t, c, fe);\n      return ride_.begin(true, true, t);") && has(gathered, "limits_answer(ride_.at, all);\n    lease_settle(ride_.at);"),
          "W20 serve.cpp: a gather inside a run does the same in the same order");
    check(before(settle, "if (limits_.down) table_.unavailable(t, limits_.down_since);", "lease_grant();") && before(settle, "lease_grant();", "lease_goals(t);"), "W20 serve.cpp: a down helper refuses what waits on it, then the grants, then the goals");
    check(has(pause, "if (ride_.limits()) {\n      st.limits_due = limits_due(t);\n      st.lease_due = !st.change_active && ask_short();\n    } else {\n      st.lease_due = lease_due_now();") && has(pause, "st.admission_due = admission_due();"),
          "W20 serve.cpp: where the gather rides, only an admission or an ask with no room ends the run for a lease");
    check(has(notes, "if (table_.book().waiting() > 0) lease_grant();") && has(stages, "ask_new_ = ask_new_ || (!waited && table_.book().waiting() > 0);") && has(tick, "if (id < 0 || !(short_media_ || short_work_)) ask_new_ = false;") && has(serve, "return ask_new_ && (short_media_ || short_work_) && !join_active();"),
          "W20 serve.cpp: an ask that waits is granted at any step it fits, and one that came is looked at by the loop once when it has no room");
    check(has(serve, "uint64_t media_held() const { return (uint64_t)m_.tenant_staying(model::lend::kTenantMedia) * m_.group_bytes(); }") && !has(serve, "tenant_group_count(model::lend::kTenantMedia) * "),
          "W20 serve.cpp: grants, limits and goals count the groups that stay with tenant 2");
    check(!has(region(client, "  void want(", "\n  }\n"), "call(") && !has(region(client, "  Applied applied_tenant() const {", "\n  }\n"), "call(") && has(region(cmd, "void run_limits(", "\n}\n"), "mine = g_limiter->applied_tenant();"),
          "W20 the engine's side of a gather never calls the helper");
    check(has(ride, "if (c.op == kCmdLimits) {\n    memlimit::Applied each[comm::kRanks];\n    run_limits(*g_ride.ring, c, fe, each);") && has(ride, "if (c.op != kCmdLend) die("), "W20 cmd.cpp: a ride carries a change's command or the limits' gather, nothing else");
    check(has(over, "forget_evicted();") && has(serve, "else decode_batch(fl, turns, tsteps, why);\n    ride_over();"), "W20 serve.cpp: what a ride evicted is forgotten when the run is over");
    check(has(serve, "ride_.run(c.spec != 0, weaving_);\n    in_run_ = true;") && has(serve, "ride_.run(drafts, weaving_);\n    in_run_ = true;"), "W20 serve.cpp: runs with drafts take rides, those that carry a prompt's layers none");
    check(serve.find("if (std::exchange(ride_.rode, false)) clock.skip = true;") != serve.rfind("if (std::exchange(ride_.rode, false)) clock.skip = true;"), "W20 serve.cpp: the step behind a change teaches no step time, in a run of one reply and of many");
  }
  // a run's first drafts (run_start.h)
  {
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp"), spec = read("model/spec.cu");
    const std::string one = member(serve, "  uint32_t decode_one(Flight& f"), ask = member(serve, "  double first_drafts(Flight* fl"),
                      start = member(serve, "  runstart::First start_from_kept(std::vector<Flight>& fl");
    const auto before = [](const std::string& s, const std::string& a, const std::string& b) {
      const size_t x = s.find(a), y = s.find(b);
      return x != std::string::npos && y != std::string::npos && x < y && s.find(a, x + 1) == std::string::npos;
    };
    check(before(one, "first_drafts(&f, {entry_of(c)}, c)", "start = first_step(1,"), "W27: a run of one gets drafts before it takes kept rows");
    check(before(start, "first_drafts(fl.data(), e, c)", "= first_step(n,"), "W27: a shared run too");
    check(has(ask, "if (burst_ms_ > 0) return -1;"), "W27: no pass in the window beside a prompt in pieces");
    check(has(ask, "if (!r) return -1;"), "W27: no pass for a run that starts with one row each");
    check(has(ask, "silent = silent_ms(n, [&](int k) -> const Flight& { return fl[k]; }) + pass;") && has(ask, "runstart::fits(n, r, price, first_ms_, silent, il_.gap_ms) &&") && has(ask, "price = step_price(n);") &&
              has(serve, "step_price(n), first_ms_, silent < 0 ? silent_ms(n, flight) : silent, il_.gap_ms);") && has(ask, "runstart::grown(others + m, step_most(n),"),
          "W27: the pass asks by the rule the run starts by, its own time in the silence");
    check(has(ask, "if (most <= others + m) return -1;") && has(ask, "c.rows = most - others,"), "W27: no pass without room for a draft, and the others keep their rows");
    check(has(ask, "wait = oldest_wait_ms(now_s()) + pass, bound = rot_.empty() ? 0.0 : (double)o_.wait_bound_ms;") && has(ask, "runstart::fits(n, r, price, first_ms_, wait, bound);"), "W27: those that wait for a turn count");
    // a reply that waits for memory or a line
    const std::string who = member(serve, "  uint64_t oldest_req(double now, double* wait_ms) const {"), wants = member(serve, "  bool pause_wanted(bool batch, bool ends) {");
    check(has(who, "turns::oldest(rot_, now, [](const Flight& f) { return turns::Seat{f.t_tok, il::decodes(f.parked, f.rq.wait.waits()), f.rq.h.req_id}; });") &&
              has(serve, "double oldest_wait_ms(double now) const {\n    double ms = 0;\n    oldest_req(now, &ms);\n    return ms;\n  }"),
          "W28: a turn's length, its clock, the burst rule and the draft pass count the same waiting replies");
    check(has(member(serve, "  int turn_steps_now(size_t n, size_t cap, double now) const {"), "turns::yarn_mix(), [](const Flight& f) { return il::decodes(f.parked, f.rq.wait.waits()); });"), "W28: nor do they make groups of their own");
    check(has(wants, "if (o.pf && o.pf_busy) return false;\n    if (ends && waits_beside()) return true;") && has(serve, "std::any_of(rot_.begin(), rot_.end(), [](const Flight& f) { return !il::decodes(f.parked, f.rq.wait.waits()); });"),
          "W28: a reply's end brings one that waits for memory or a line back");
    const std::string begins = member(serve, "  bool can_begin_ask() {"), can = member(serve, "  uint64_t waiter_ready() {");
    check(has(wants, "if (!o.wait && !(pf_waits_ && !pf_reading()) && !waits_beside()) return false;") && has(begins, "cb_grant_.ask(t, [&] { return front_ready(t); }, [&] { return waiter_ready(); });") && has(begins, "return a.go != 0;"),
          "W28: one whose memory came free with no reply's end is asked at the same pace as a queued one");
    check(has(can, "live ? mem_ok(find_at(sid, f.fac)->slot, need, {}, sid, bkf(f), nullptr, ask_of(f.rq)) : pick_slot({}, need, sid, bkf(f), ask_of(f.rq)) >= 0") &&
              has(can, "reclaim::goes_on(\n        rot_, ext_last_, pf_room_waits(),") &&
              has(can, "!il::decodes(f.parked, f.rq.wait.waits()) && f.rq.wait.kind != fe::kWaitWindow, f.parked, it && it->slot >= 0 && fits(it->slot, need_now(f)), f.t_parked"),
          "W28: by the questions a run's forming asks");
    check(has(serve, "      wait_end(f.rq, \"it goes on\");\n      cb_grant_.moved(f.rq.h.req_id);\n      fl.push_back(std::move(f));") && has(serve, "        cb_grant_.moved(L->f.rq.h.req_id);\n        enqueue_long(std::move(L));\n        pass_queued_ = true;"),
          "W28: a run ended for it is spent when it goes on, a read in pieces too");
    check(has(ask, "\n    return silent;") && has(start, "const double silent = first_drafts(fl.data(), e, c);") && has(start, "end, silent);") &&
              has(one, "const double silent = c.spec && runstart::on() ? first_drafts(&f, {entry_of(c)}, c) : -1;") && has(one, "pos + c.max_new); }, silent);"),
          "W27: behind a pass the run starts by the pass's own silence");
    check(has(ask, "c.pos0 = others, c.spec_tok = tok,") && has(cmd, "b.with_rows = c.pos0, b.with_tok = (float)c.spec_tok;"), "W27: the gate hears of the others in the step");
    check(has(ask, "bcast_payload(ring_, x.data(), x.size() * sizeof(BatchEntry), 0);\n    mirror_note(pm_, x);") && has(ask, "run_drafts(m_, c, x, wd_)") &&
              has(region(cmd, "} else if (c.op == kCmdDrafts) {", "} else if (c.op == kCmdPromptEnd)"), "mirror_note(mirrors, e);\n      run_drafts(m, c, e, wd);"),
          "W27: every rank runs the same pass for the same replies");
    check(has(ask, "fl[who[j]].kept = got[j]") && has(cmd, "kept[k].take(o.next_spos0[k], o.next_srows[k], o.next_stok[k], e[k].pos0, e[k].token, runstart::kMost);"), "W27: what the gate chose is kept as a run's");
    check(has(ask, "kept_run_ = true;") && has(serve, "if (!kept_run_) edge_.observe(sil, reads);"), "W27: the edge of a run does not learn from one behind a pass");
    const std::string pass = region(spec, "uint64_t Model::Impl::launch_drafts(", "\n}\n");
    check(has(pass, "spec_fill_batch(in, ops::kSpecGiven, b);"), "W27 spec.cu: a given step to the learners, its proposal is scored by the step that verifies it");
    check(has(pass, "idx[k] = k, anchor[k] = pos - 1;") && has(pass, "s.count = 1, s.pos0 = pos - 1, s.bonus = b.token[k];"), "W27 spec.cu: drafts from the token behind the anchor");
    check(has(pass, "spec_gate_entries(nullptr, b.with_rows, b.with_tok);") && has(spec, "spec_gate_entries(sp.depth);"), "W27 spec.cu: the rule of three, five or seven drafts learns from whole steps only");
    check(has(pass, "ops::step_in(in_h, in_ctr, fb, in_d, st);") && has(pass, "n_steps = n + 1;"), "W27 spec.cu: the pass counts as a step on the host and on the device");
  }
  {  // the fetches behind the last layer, each waited for
    const std::string spec = read("model/spec.cu"), mod = read("model/model.cu"), draft = read("dspark/dspark.cu");
    const auto parts = [](const std::string& s, const std::string& from, const std::string& first, const std::string& then) {  // each `from` .. the capture's end holds first, then `then`
      int n = 0;
      for (size_t i = s.find(from); i != std::string::npos; i = s.find(from, i + 1)) {
        const size_t e = s.find("cudaStreamEndCapture(", i), a = s.find(first, i), b = s.find(then, i);
        if (a == std::string::npos || b == std::string::npos || !(a < b && b < e)) return -1;
        ++n;
      }
      return n;
    };
    check(parts(spec, "    forward_rows(R, ctx, 0, nullptr, 0);", "ops::sample(", "    tail_join();\n") == 2, "W30: every body waits for its fetch behind the sampler");
    check(parts(spec, "  k_spec_next<<<1, 32, 0, st>>>(in_d, sp.ss,", "cudaGetLastError()", "  tail_join();\n") == 1, "W30: one session's choice of rows");
    const std::string gate = region(spec, "void Model::Impl::spec_gate_entries(", "\n}\n"), head = region(mod, "void Model::Impl::cert_head(", "\n}\n"), pass = region(draft, "void Draft::draft_batch(", "\n}\n"),
                      wide = region(draft, "void Draft::draft_batch_wide(", "\n}\n"), one = region(draft, "void Draft::draft(", "\n}\n");
    const auto order = [](const std::string& s, const std::string& a, const std::string& b) { return s.find(a) != std::string::npos && s.find(b, s.find(a)) != std::string::npos; };
    check(order(gate, "  next_fetch();\n", "k_spec_publish_batch<<<") && order(gate, "k_spec_publish_batch<<<", "\n  tail_join();"), "W30: the shared steps' choice of rows");
    const std::string early = "accept_fetch(kAcceptUs, {f.state, 1, 1});\n", late = "    accept_fetch(kSampleUs, R <= kAcceptRows ? dsk::L2pfWhen{f.state, 0, 0} : dsk::L2pfWhen{});";
    check(order(head, "cert4_scan(", "    if (R <= kAcceptRows) " + early) && order(head, early, "comm::argmax_rows("), "W30: the drafter's first projection behind the head's scan, in a step the certificate serves");
    check(order(head, "gemv_bf16x_norm_masked(", late) && head.find(late) < head.find("    return;\n"), "W30: behind the whole head in any other");
    check(has(spec, "  mh_on = true, accept_near = xl;\n") && has(mod, "  if (!accept_near) return;\n"), "W30: only in a part that holds the sampler");
    const std::string next = region(mod, "void Model::Impl::next_weights(", "\n}\n");
    check(has(next, "put(0, w.z_wqb.data, w.zn_wqb, {&in_d->rows, 1, dsk::kLowRows})") && has(next, "put(1, w.wqb, plain, {&in_d->rows, dsk::kLowRows + 1, kMaxRows})"), "W30: wq_b in the form the step's rows read");
    check(order(pass, "draft_batch_head(p, R, s);", "\n  comm_->prefetch_join(s);") && order(wide, "draft_batch_head(p, R, s);", "\n  comm_->prefetch_join(s);") && order(one, "  pf_next(s);\n", "\n  comm_->prefetch_join(s);"),
          "W30: every kind of pass waits for its fetches");
  }
  {  // a request whose client has left (cancel.h; the loops themselves run in lend_ride_test)
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp"), cu = read("model/prefill.cu"), two = read("model/prefill_two.cu");
    const std::string wants = member(serve, "  bool pause_wanted(bool batch, bool ends) {"), left = member(serve, "  bool waiter_left() const {"), sweep = member(serve, "  void sweep() {"), piece = member(serve, "  bool pf_piece(Reader& r, int R"),
                      drop = member(serve, "  void drop_pass(Reader& r) {"), halves = region(two, "void Model::Impl::two_encode(", "\n}\n"), pass = region(cu, "uint64_t Model::Impl::prefill(int a, int M,", "\n}\n"),
                      out = region(cu, "void Model::prefill_drop(int rows_set) {", "\n}\n"), at = region(cu, "bool Model::Impl::pause_at(int L) {", "\n}\n");
    const auto order = [](const std::string& s, std::initializer_list<const char*> parts) {
      size_t i = 0;
      for (const char* p : parts)
        if ((i = s.find(p, i)) == std::string::npos) return false;
      return true;
    };
    const auto count = [](const std::string& s, const std::string& a) {
      int n = 0;
      for (size_t i = s.find(a); i != std::string::npos; i = s.find(a, i + 1)) ++n;
      return n;
    };
    check(count(serve, "if (!io_.submit_waiting() && !cancel_ends_run()) return false;") == 2 && count(serve, "m_.set_wait_hook([&] {") == 2, "W33: with the step that runs then, when the run carries layers");
    check(has(serve, "bool cancel_ends_run() { return cancels_.ends_run(g_cancels, [&] { return waiter_left(); }); }") && order(wants, {"{\n    if (cancel_ends_run()) return true;\n", "pull_run_"}) && has(left, "{&ready_, &held_, &wait_, &lease_wait_}") && has(left, "pfq_.begin()"), "W33: a run ends for any request outside it");
    check(has(serve, "if (!dead.exchange(true)) ++g_cancels, shutdown(") && order(serve, {"c->reqs.cancel(x.req_id);", "\n      ++g_cancels;\n"}), "W33: a CANCEL and a closed connection are counted once they are marked");
    check(order(sweep, {"if (!Io::cancelled(x.f.rq) || pull_waits(x)) {", "if (x.begun) {\n        x.r.cancelled = true;\n        read_ends(x, false);\n        continue;", "end_queued(x, fe::kCancelled);"}), "W33: a prompt that has begun ends between two runs");
    check(order(piece, {"if (Io::cancelled(f.rq)) {\n      if (more) drop_pass(r);\n      r.cancelled = true;\n      return false;", "if (more) {"}), "W33: its paused pass is let go of, not read on");
    check(order(drop, {"c.flags = kPfResume | kPfDrop;", "issue(c);", "run_prefill(m_, c);", "S->w = std::max(S->w, r.pos + r.mid_rows);", "S->enc_snaps.erase(", "sn > r.pos", "state({{kStDrop, S->h, r.pos, 0}});", "r.mid_rows = r.mid_from = 0;"}),
          "W33: the conversation ends where the pass began, its rings count as written to the pass's end");
    check(has(serve, "pass_paused(&x) || !restartplan::ring_has(E, x.lo, x.w))"), "W33: no end bookmark is made of them");
    check(order(member(serve, "  void finish(Flight& f, uint32_t why, bool ran = true) {"), {"if (S && S->slot >= 0 && !restartplan::ring_has((int)S->hist.size(), S->lo, S->w)) persist_slot(S->slot, true);", "if (S && S->slot >= 0) {", "kStSnapEnd"}), "W33: the conversation leaves its line, whose memory past its end goes back");
    check(order(cmd, {"uint64_t run_prefill(model::Model& m, const Cmd& c) {\n  if (c.flags & kPfDrop) return m.prefill_drop(c.rows_set), ~0ull;", "m.prefill_resume("}), "W33: every rank lets go by the command");
    check(order(out, {"s.drop = true;", "prefill_resume(0, rows_set);", "s.drop = false;", "d_->drain();"}) && order(at, {"s.co.pause();", "p.rs = rs,", "if (s.drop) return true;", "comm_after();"}), "W33: the pass goes on to its way out, and its kernels are over before its rows are given back");
    check(order(halves, {"if ((dropped = pause_at(L))) break;", "comm_join();", "e_pos0[x.set] = -1;", "if (dropped) continue;", "half_use(x);", "ced_keep(", "rs->yq = own[k].yq", "p.joint = whole;", "p.rs = &p.big;"}), "W33: two halves put the row set's buffers back");
    check(order(pass, {"prefill(a, first, nullptr,", "if (sl.drop) return ~0ull;", "return prefill(a + first,", "p.ced_end = -1,", "if (dropped()) return ~0ull;", "ced_project(M)", "ced_replay(", "if (dropped()) return ~0ull;", "spec_prefill_accept("}), "W33: nothing of it is used, and no second part begins");
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
