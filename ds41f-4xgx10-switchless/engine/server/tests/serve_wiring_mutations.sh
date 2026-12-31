#!/bin/bash
# Each mutation puts a wiring defect into a copy of the
# tree: wiring_test must fail on it, and pass on the tree.
# Command: serve_wiring_mutations.sh [engine dir] (exit 0: the
# tree passes, every defect caught); needs g++, python3 TMPDIR holds the copy. JUDGES="wiring_test
# preload_test": the tests that must fail (any); default wiring_test.
set -u
E=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
exec python3 - "$E" "${JUDGES:-wiring_test}" <<'PY'
import os, queue, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

E, JUDGES = sys.argv[1], sys.argv[2].split()
T = tempfile.mkdtemp(prefix='wiring-mut-')
WORKERS = min(6, os.cpu_count() or 1)
failed = 0


def build(tree, out, test):
    """The test's program, reading `tree`'s sources when it runs. Returns (the program, the error)"""
    exe, src = os.path.join(out, test), os.path.join(tree, 'server', 'tests', test + '.cpp')
    if not os.path.exists(src):
        return None, 'no ' + test + '.cpp'
    c = subprocess.run(['g++', '-std=c++20', '-O1', '-I' + tree, '-DENGINE_SRC="%s"' % tree, src, '-o', exe, '-lpthread'], capture_output=True, text=True)
    return (None, 'build: ' + (c.stderr.strip().splitlines() or ['?'])[0][:120]) if c.returncode else (exe, '')


def run(exe):
    r = subprocess.run([exe], capture_output=True, text=True)
    return r.returncode, next((l for l in r.stdout.splitlines() if l.startswith('FAIL')), '')[5:95]


# a test that includes a header of the engine is built again for a defect in a header; one that only reads the sources is built once a copy
includes = {j: bool(re.search(r'^#include "', open(os.path.join(E, 'server', 'tests', j + '.cpp')).read(), re.M)) for j in JUDGES}
for j in JUDGES:
    exe, why = build(E, T, j)
    rc, why = run(exe) if exe else (None, why)
    if rc == 0:
        print('ok   the tree as it is passes %s' % j)
    else:
        print('FAIL the tree as it is does not pass %s (%s)' % (j, why)); failed = 1

# (name, file, old, new): `old` must occur exactly once; new '' deletes it
MUTS = [
    # W29: what is read before the wait
    ("the first search starts behind the projection alone", 'model/model.cu', '\n  CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));', '\n  if (!keys_first) join(sb);'),
    ("a large step's later searches start behind the first alone", 'model/model.cu', '    if (r0) CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));', '    '),
    ("the attention starts behind the search alone", 'model/model.cu', '    indexer(L, R, ctx);\n    join(sb);', '    indexer(L, R, ctx);\n    if (keys_first) join(sb);'),
    ("the window's writer ends without its fence", 'attn/prep.cu', '  }\n  pdl_done();\n', '  }\n'),
    ("the entries' writer ends without its fence", 'attn/compressor.cu', 'dbg_latent, dbg_base);\n  pdl_done();\n', 'dbg_latent, dbg_base);\n'),
    ("the carry ends without its fence", 'attn/compressor.cu', 'carry_at(carry, r));\n  pdl_done();\n', 'carry_at(carry, r));\n'),
    # W30: the fetches behind the last layer
    ("a body ends before its fetch", 'model/spec.cu', 'ops::row_budget(R));\n    tail_join();\n', 'ops::row_budget(R));\n'),
    ("the drafter's first projection is not fetched", 'model/model.cu', '    if (R <= kAcceptRows) accept_fetch(kAcceptUs, {f.state, 1, 1});\n', ''),
    ("it is fetched before a whole head", 'model/model.cu', 'accept_fetch(kAcceptUs, {f.state, 1, 1});', 'accept_fetch(kAcceptUs);'),
    ("it is not fetched behind a whole head", 'model/model.cu', '    accept_fetch(kSampleUs, R <= kAcceptRows ? dsk::L2pfWhen{f.state, 0, 0} : dsk::L2pfWhen{});', '    ;'),
    ("a part without the sampler waits for it", 'model/spec.cu', 'accept_near = xl;', 'accept_near = true;'),
    ("a small step fetches the plain wq_b", 'model/model.cu', 'put(0, w.z_wqb.data, w.zn_wqb, {&in_d->rows', 'put(0, w.wqb, plain, {&in_d->rows'),
    ("a small shared pass ends before its fetch", 'dspark/dspark.cu', '  draft_batch_head(p, R, s);\n  comm_->prefetch_join(s);\n}\n\n// The head', '  draft_batch_head(p, R, s);\n}\n\n// The head'),
    # W15: a paused chunk beside other readers
    ("a whole read takes the set a pass is paused in", 'server/serve.cpp', 'turns::whole_on_standing(r.rows_set, true)', 'turns::whole_on_standing(r.rows_set, false)'),
    ("a paused chunk counts as unread", 'server/serve.cpp', 'il::second_first(rows_left(push_->r), rows_left(L.r))', 'il::second_first(push_->r.n - push_->r.pos, L.r.n - L.r.pos)'),
    ("the third reader waits for the paused pass", 'server/serve.cpp', 'first = push_ && q != pfq_.front();', 'first = false;'),
    ("a pass is begun behind the end of another whatever was waited", 'server/serve.cpp', ' && spent_ms() + slice_cost_.start_ms + il::kSliceMs + sz <= st.gap_ms) {', ') {'),
    ("a slice priced by the whole chunk", 'server/serve.cpp', 'from > 0 ? paused_part() : il::Part{R}, from,', 'il::Part{R}, from,'),
    ("a run's slices go past the part's end", 'server/serve.cpp', 'weave_to_ = il::weave_end(part, r.pos + r.mid_rows >= r.n)', 'weave_to_ = m_.prefill_layers()'),
    ("a shared run does not tell its silences", 'server/serve.cpp', '      if (weaving_) woven_.step(L);\n', ''),
    ("a run of one tells the whole run's time at each step", 'server/serve.cpp', '      t_hook = tn;\n      if (step_hook(word, ctl))', '      if (step_hook(word, ctl))'),
    ("the Engram asks as wq_a + wkv", 'model/model.cu', 'exact::use_form(ce, exact::fp8_form(wide_rs_mode(), exact::kRsEngram, R));', 'exact::use_form(ce, exact::fp8_form(wide_rs_mode(), exact::kRsWqaWkv, R));'),
    ("wq_a + wkv asks as the Engram", 'model/model.cu', 'exact::use_form(ca, exact::fp8_form(wide_rs_mode(), exact::kRsWqaWkv, R));', 'exact::use_form(ca, exact::fp8_form(wide_rs_mode(), exact::kRsEngram, R));'),
    ("wq_b asks as one with the indexer's in every layer", 'model/model.cu', 'idx_src(L) ? exact::kRsWqbIx : exact::kRsWqb, R));', 'exact::kRsWqbIx, R));'),
    ("wo_b asks as wq_b", 'model/model.cu', 'exact::fp8_form(wide_rs_mode(), exact::kRsWob, R));', 'exact::fp8_form(wide_rs_mode(), exact::kRsWqb, R));'),
    ("the merge runs over a whole scan's picks", 'model/model.cu', 'true, st, kRanks, scan_whole);', 'true, st, kRanks);'),
    ("the gather of a whole scan is posted", 'model/model.cu', 'comm::allgather_multi_unless(ch, seg, L == 20 ? 4 : 2, scan_whole, st);', 'comm::allgather_multi(ch, seg, L == 20 ? 4 : 2, st);'),
    ("a group of rows chooses by itself", 'model/model.cu', 'choice{scan_whole, top, ps, R, pos_d, ik0.slot};', 'choice{scan_whole, top, ps};'),
    ("the mixing projection lets go of the stream", 'model/model.cu', 'lw[L].hc_ld, exact::stream_keep(R));', 'lw[L].hc_ld);'),
    ("nobody lets go of the stream", 'model/model.cu', '    attn::stream_release(U(x), U(mid), R, sa);\n', ''),
    ("the attention's end lets go of the stream", 'model/model.cu', 'a_pre, mid, yraw, dumps ? sub : nullptr, st, keep);', 'a_pre, mid, yraw, dumps ? sub : nullptr, st);'),
    ("the attention's bulk end lets go of the stream", 'model/model.cu', 'a_pre, mid, yraw, sub, nullptr, st, keep);', 'a_pre, mid, yraw, sub, nullptr, st);'),
    ("the experts' end lets go of the stream", 'model/model.cu', 'next_pm, x, yraw, dumps ? sub : nullptr, st, keep);', 'next_pm, x, yraw, dumps ? sub : nullptr, st);'),
    ("the experts' bulk end lets go of the stream", 'model/model.cu', 'next_pm, x, yraw, sub, ymoe, st, keep);', 'next_pm, x, yraw, sub, ymoe, st);'),
    ("the last step of a run of one tells nothing", 'server/serve.cpp', '      if (weaving_ && woven_.k <= e.vsteps) woven_.step(', '      if (false) woven_.step('),
    ("a run does not know that a part of the pass ends in it", 'server/serve.cpp', 'm_.spec_batch_rows()) : 1, weave_shut_);', 'm_.spec_batch_rows()) : 1);'),
    ("a run's step time is asked for when its replies have left the turns: 0 ms", 'server/serve.cpp', 'weave_to_ - weave_from_, weave_step_ms_, weave_shut_};', 'weave_to_ - weave_from_, step_ms(), weave_shut_};'),
    # W32: two passes' second halves in one read
    ("each rank reads the file for itself", 'model/prefill_two.cu', 'A.pair = !pf_apart && ', 'A.pair = dsk::prefill_pair() && '),
    ("a resumed pass changes its form", 'server/cmd.cpp', 'if (!(c.flags & kPfResume)) m.prefill_apart(', 'm.prefill_apart('),
    ("each rank reads the rows for itself", 'model/prefill_two.cu', 'first_half(M, pf_from, cap)', 'first_half(M, pair_rows(), cap)'),
    ("a short piece builds the halves' arrays", 'model/prefill_two.cu', ' || !pair_at(M, pf_from)', ''),
    ("the command does not carry them", 'server/cmd.cpp', ', m.prefill_from((int)(c.flags / kPfFrom & 127) * 64);', ';'),
    ("more rows than a group holds in one band", 'kernels/prefill.cu', 'QA + QB <= kBandGroup && (size_t)4', 'QA + QB <= 2 * kBandGroup && (size_t)4'),
    ("the last band runs twice", 'kernels/prefill.cu', 'band < (pair ? kBands - 1 : kBands);', 'band < kBands;'),
    ("both passes' rows go to the first", 'model/prefill_two.cu', 'dsk::prefill_comb_blocks(), B.rs->mid);', 'dsk::prefill_comb_blocks(), A.rs->mid);'),
    # W17: the start's sieve
    ("the sieve counts the page cache as free", 'server/main.cpp', 'std::min({dev_free, meminfo("MemFree"), mem_available()})', 'mem_available()'),
    ("the sieve is never given back", 'server/main.cpp', '    spare.keep(0);\n', ''),
    # W16: the step's time for the next plan
    ("a run's last step counted with all its entries", 'server/serve.cpp', 'if (ran.n > 0) last_step_ms_ = ran.ms, last_step_n_ = ran.n;', 'if (ran.n > 0) last_step_ms_ = ran.ms, last_step_n_ = (size_t)n;'),
    ("a plan takes the last step as it is", 'server/serve.cpp', 'double plan_step_ms(size_t n) const { return turns::decoders_step_ms(', 'double plan_step_ms(size_t n) const { return last_step_ms_ > 0 ? last_step_ms_ : turns::decoders_step_ms('),
    # W18: the kept end of a prompt
    ("a kept end's first token from the table, whoever has the entry by then", 'server/cmd.cpp', 'case kStEndTake: m.prompt_end_take(o.a, o.b); break;', 'case kStEndTake: break;'),
    ("the history one short of the store until a kept end's token", 'server/serve.cpp', 'S->hist.assign(prompt.begin(), prompt.begin() + at);', 'S->hist.assign(prompt.begin(), prompt.begin() + q);'),
    ("a kept end's last token twice in the history", 'server/serve.cpp', 'if (r.end < 0) S->hist.append(', 'S->hist.append('),
    ("the count of rows takes another variant's kept end", 'server/serve.cpp', 'p, n, other, kept_end(*src, f, resume, p) >= 0).q);', 'p, n, other, kept_row(*src, prompt, f.rq.spans, p) >= 0).q);'),
    ("the read-back stops at the kept end", 'server/serve.cpp', 'read = restartplan::read_upto(it->second, si, p, n, o_.ced, it->first != sid, kept_row(it->second, *pr.ids, *pr.spans, p) >= 0);', 'read = choose(it->second, false, p, n, it->first != sid, kept_row(it->second, *pr.ids, *pr.spans, p) >= 0).upto;'),
    ("a kept end teaches a piece's cost", 'server/serve.cpp', ' && r.pos > before && r.end < 0) il::observe_piece(', ' && r.pos > before) il::observe_piece('),
    ("an end kept without its snapshot", 'server/serve.cpp', 'if (keep_end(r, &c, m_.state_info(S->h).snaps)) issue(c);', 'if (keep_end(r, &c, {n})) issue(c);'),
    # W14: a scored prompt read again
    ("a parked scored prompt is scored again, and ends the engine", 'server/serve.cpp', 'r.score = every && !resume;', 'r.score = every;'),
    # W13: short prompts read together
    ("a whole prompt never meets the others that wait", 'server/serve.cpp', '    read_now(std::move(f), rows);\n', '    begin_whole(std::move(f));\n'),
    ("a group waits for prompts that have not come", 'server/serve.cpp', '!io_.submit_waiting() || !io_.pop(e, 0)', '!io_.pop(e, 20)'),
    ("a request that may not join goes behind the arrivals after it", 'server/serve.cpp', '      ready_.push_front(std::move(f.rq));\n      g.open = false;', '      ready_.push_back(std::move(f.rq));'),
    ("a group beside decoders does not ask what the gap leaves", 'server/serve.cpp', 'group_cost_, group_room(f, g.prompts + 1),', 'group_cost_, INFINITY,'),
    ("a group's room without the time already spent", 'server/serve.cpp', 'decoders_now() + more))), spent_ms());', 'decoders_now() + more))), 0.0);'),
    ("the queue's brief readers are read one by one", 'server/serve.cpp', '            group_queued(g, sum, {});\n', ''),
    ("the other ranks do not run the group's pass", 'server/cmd.cpp', '      m.wait(run_group(m, c, g));\n', ''),
    # W11: the long copy steps' counter
    ("a verify step does not feed the long-step counter", 'server/cmd.cpp', '      e.copy_long.add(o.step_rows, o.rows);\n', ''),
    ("a request's slices do not merge their long-step counts", 'server/serve.cpp', '  a.copy_long.merge(b.copy_long);\n', ''),
    ("the drafts line does not print the long steps", 'server/serve.cpp',
     '        model::copy::long_line(pr + pn, sizeof pr - pn, de->copy_long, de->vsteps + de->verified);\n', ''),
    ("the long steps' denominator leaves out the verify steps", 'server/serve.cpp', 'de->copy_long, de->vsteps + de->verified);', 'de->copy_long, de->verified);'),
    # S1: the streams and the copy at a request's end
    ("the store's image stream back at flags only", 'model/state.cu',
     'CUDA_CHECK(cudaStreamCreateWithPriority(&sg, cudaStreamNonBlocking, streamprio::stream_prios(lo, hi).imager));',
     'CUDA_CHECK(cudaStreamCreateWithFlags(&sg, cudaStreamNonBlocking));'),
    ("the store's image stream at the encoder's level (a tie with it)", 'model/state.cu', 'stream_prios(lo, hi).imager));', 'stream_prios(lo, hi).encoder));'),
    ("the in-place encoder's streams back at flags only", 'model/vit_area.cu',
     'CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, streamprio::stream_prios(lo, hi).encoder));',
     'CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));'),
    ("a side stream at the main stream's level", 'model/model.cu', 'cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.side)', 'cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.main)'),
    ("the start line without the image stream's level", 'model/model.cu', ', sp.imager, sp.side,', ', sp.side,'),
    ("the start line does not say the side streams share the main stream's level", 'model/model.cu',
     '''sp.side_shares_main() ? " (the main stream's level: their small kernels no longer go ahead of its queued GEMV CTAs)" : ""''', '""'),
    ("the copy at a request's end ignores the encoder", 'server/serve.cpp', 'const bool beside = h > 0 && (m_.vision_busy() || pf_encoding());', 'const bool beside = false;'),
    ("the copy at a request's end does not look at the encoder's worker", 'server/serve.cpp', 'h > 0 && (m_.vision_busy() || pf_encoding())', 'h > 0 && pf_encoding()'),
    ("the budget beside the encoder is not used", 'server/serve.cpp', 'splitpace::end_units(beside, rest_units_budget_, end_units_)', 'rest_units_budget_'),
    ("the copy beside the encoder never learns from its time", 'server/serve.cpp', '    if (h > 0 && beside) end_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);\n', ''),
    ("the copy at a request's end is skipped beside the encoder again", 'server/serve.cpp', '    const double t0 = now_s();\n    const uint64_t done0 = m_.split_stats().imaged;\n    // h <= 0:',
     '    if (beside) return;\n    const double t0 = now_s();\n    const uint64_t done0 = m_.split_stats().imaged;\n    // h <= 0:'),
    # S3: the SSD, burst and loan wiring
    ("burst_reader_state: a begun reader never waits", 'server/serve.cpp',
     'b.waits = x.begun ? x.r.pending >= 0 && (x.r.room || pull_waits(x)) : il::join_waits(x.joining, x.jw);', 'b.waits = false;'),
    ("burst_reader_state: an unbegun reader can always begin", 'server/serve.cpp', 'b.can_begin = beside && !x.start_waited && il::begin_fits(', 'b.can_begin = true; if (0) il::begin_fits('),
    ("the run decides the burst again (the spin and the 1.5 s freeze)", 'server/serve.cpp', 'const bool burst_now = burst_held_;', 'const bool burst_now = il_.burst_gap == 2 && burst_on();'),
    ("the pass holds members without asking the readers", 'server/serve.cpp', 'burst_held_ = il_.burst_gap == 2 && il::hold_members(burst_on(), s);', 'burst_held_ = il_.burst_gap == 2 && burst_on();'),
    ("the row set's use is not recorded (came_free never fires)", 'server/serve.cpp', '    loan_used_ = loan_used_ || r.rows_set == 1;\n', ''),
    ("a fork asked again loses its base", 'server/serve.cpp', 'rq.h.base_session_id = imgroom::base_after(answer, base_was, rq.h.base_session_id);', ''),
    ("the limits' raise goes out with a stale target", 'server/serve.cpp',
     'lease_goals(t);  // the target counts the groups tenant 2 holds now: one sent from before its grow would raise nothing', ''),
    ("the read-back back-off never counts its reads (the 20 Hz pauses)", 'server/serve.cpp', '        if (lags) ++cover_reads_;\n', ''),
    ("the read-back back-off is not asked", 'server/serve.cpp', 'limits_at_ = memlimit::limits_next_at(t, lags, cover_reads_);', 'limits_at_ = t + 1.0;'),
    ("the loop sleeps 250 ms again whatever the store's steps", 'server/serve.cpp', 'rot_.empty() ? idle_ms(250) : 0', 'rot_.empty() ? 250 : 0'),
    ("the idle wait sleeps 50 ms again", 'server/serve.cpp', 'io_.pop(e, idle_ms(50))', 'io_.pop(e, 50)'),
    ("the gap's budget ignores the last copy", 'server/serve.cpp', '    if (h <= 0) gap_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);\n', ''),
    ("the gap's budget is not used", 'server/serve.cpp', 'std::min(rest_units_budget_, gap_units_)', 'rest_units_budget_'),
    ("the writer never yields to a due poll or grant", 'server/serve.cpp',
     'while (idle() && imager_work() && !splitpace::writer_yields(m_.tenant_active(), now_s() >= engram_poll_at_, lease_due_now())) {', 'while (idle() && imager_work()) {'),
    ("failures outlive their asks", 'server/serve.cpp',
     '    media_fails_ = lendpace::image_fails_kept(media_fails_, table_.book().waiting() > 0), work_fails_ = lendpace::image_fails_kept(work_fails_, areas_wanted());\n', ''),
    ("the work tenant is idle while a request waits for the areas", 'server/serve.cpp', 'm_.tenant_mark_idle(model::lend::kTenantWork, lease::areas_idle(table_.any_may_encode(), areas_wanted()));',
     'm_.tenant_mark_idle(model::lend::kTenantWork, !table_.any_may_encode());'),
    ("admission does not tell the table a read needs no areas", 'server/serve.cpp', 'm_.vision_state() == 1, rq.needs_areas)) {', 'm_.vision_state() == 1)) {'),
    ("a read whose begin found an image is told none again at its next admission", 'server/serve.cpp', 'rq.needs_areas = lease::needs_areas(rq.must_encode, read_reaches_no_image(rq));', 'rq.needs_areas = !read_reaches_no_image(rq);'),
    ("a request that needs no areas has them kept when promoted", 'server/serve.cpp', 'if (a == lease::Admit::Go && rq.needs_areas) table_.promoted(', 'if (a == lease::Admit::Go) table_.promoted('),
    ("every request waiting for its lease counts as waiting for the areas", 'server/serve.cpp', '[](const Request& rq) { return rq.needs_areas; }) || table_.any_wants_areas();', '[](const Request& rq) { return true; }) || table_.any_wants_areas();'),
    ("a request that needs no areas is refused for want of them", 'server/serve.cpp', 'if (!it->needs_areas || table_.peek(', 'if (table_.peek('),
    ("a read is told to reach no image while its session's request is in flight", 'server/serve.cpp', 'const bool in_flight = flying_.count(rq.h.session_id) > 0;', 'const bool in_flight = false;'),
    ("a request waiting at its begin for the areas is not refused for want of them", 'server/serve.cpp', '!table_.wants_areas(conn_key(it->conn), it->h.req_id)', 'true'),
    ("an unbegun reader waiting at its begin for the areas is not refused for want of them", 'server/serve.cpp', 'L->begun || L->resume || !o_.leases ||', 'true ||'),
    ("the begin asks for the areas by its own rule", 'server/serve.cpp', 'lease::begin_asks_areas(f.rq.pulling, img_go, f.img.key != 0, table_.may_encode(ck, h.req_id))', 'f.rq.pulling && f.img.key == 0 && !table_.may_encode(ck, h.req_id)'),
    # the encoder's start vote
    ("a vote in a helper of the encoder's start", 'model/vit_cmd.cu', 'void Model::Impl::vit_drain(int key, bool encodes_only) {\n',
     'void Model::Impl::vit_drain(int key, bool encodes_only) {\n  { uint64_t m = 1, a4[4]; vit.bring->allgather_host(&m, a4, sizeof m, comm::kCallVit); }\n'),
    ("a second rendezvous in main's start vote", 'server/main.cpp', '      ring.allgather_host(&ok, all, sizeof ok, comm::kCallMain0 + 6);\n',
     '      ring.allgather_host(&ok, all, sizeof ok, comm::kCallMain0 + 6);\n      ring.allgather_host(&ok, all, sizeof ok, comm::kCallMain0 + 6);\n'),
    ("a rank that does not call the off vote after a verdict", 'server/main.cpp', '        m.vision_beside_off(ring);\n', ''),
    ("a session made for a request is not told its conversation", 'server/serve.cpp', '      ad.new_session = true;', '      ad.new_session = false;'),
    ("a kept session is told the key, not the owner's conversation", 'server/serve.cpp', 'const uint64_t conv = s.owner ? s.owner : id;', 'const uint64_t conv = id;'),
    ("the zone's sources are given after the kept sessions load", 'server/serve.cpp', '  s.install_zone_sources();\n  s.load_kept();', '  s.load_kept();\n  s.install_zone_sources();'),
    ("the session is looked up for every piece", 'server/serve.cpp', 'if (zone_s_ && zone_gen_ == sess_gen_ && zone_h_ == h && zone_s_->h == h) return zone_s_;', 'if (false) return zone_s_;'),
    ("the ids are read from their file", 'server/serve.cpp', 'if (!x || x->ids_out || pos < 0', 'if (!x || pos < 0'),
    ("a thread started outside the socket's class", 'server/serve.cpp', '  void sweep() {', '  void sweep_threaded() { std::thread([] {}).detach(); }\n  void sweep() {'),
    ("the verdict is not decided from the votes", 'server/main.cpp', 'const startvote::Verdict verdict = startvote::decide(all);', 'const startvote::Verdict verdict = startvote::Verdict::Ok;'),
    ("the cut's plans are not compared before the cut", 'server/main.cpp', 'comm::kCallMain0 + 8', 'comm::kCallMain0 + 7'),
    ("a start with no tier deletes fit files", 'server/main.cpp', 'if (!m.state_disk_capacity() && !keep_files) {', 'if (!m.state_disk_capacity()) {'),
    ("the dashboard's size leaves the old record", 'server/cmd.cpp', 'diskwant::clear(', 'diskwant::read('),
    ("a start's disk tier refuses on plans that differ", 'model/start_cut.h', "    r.freed = o.sessions().size();\n    o.forget();\n    o.log(\"rank %d: kept sessions: %zu conversations of this rank's own store were freed with them (the server frees only what rank 0 lists)\\n\", rank, r.freed);\n    r.forgot = true;\n    return r;\n  }\n  if (d.shrink_to) {", "    refuse_start(\"plans differ\");\n  }\n  if (d.shrink_to) {"),
    ("after the cut a rank that differs still hands the server its kept conversations", 'model/start_cut.h', "      o.forget();\n      o.log(", "      o.log("),
    ("only rank 0's word counts after the cut", 'model/start_cut.h', "const bool all_good = goods[0] && goods[1] && goods[2] && goods[3];", "const bool all_good = goods[0];"),
    ("plans that differ in which conversations (not how many) go through", 'model/start_cut.h', " && votes[i][1] == votes[0][1];", ";"),
    ("a growth follows a cut", 'model/start_cut.h', "if (d.grow_to && !d.shrink_to) {", "if (d.grow_to) {"),
    ("a cut's drops reach the server after it listed the kept conversations", 'model/start_cut.h', "if (same) o.drain();", "(void)same;"),
    ("the second vote after the cut is gone", 'server/main.cpp', 'comm::kCallMain0 + 9', 'comm::kCallMain0 + 7'),
    ("a reused tier under 1 GiB is not opened", 'server/main.cpp', 'model::startrule::tier_opens(decision)', 'decision.bytes >= model::startrule::kMinTier'),
    ("a CONFIG for the size in force is not kept as a size chosen", 'server/serve.cpp', "    ssd_chosen_ = lendpace::ssd_chosen_after(c.ssd_gib, m_.state_disk_capacity(), ssd_chosen_);\n", ""),
    ("a size chosen alone is not sent when the loop is idle", 'server/serve.cpp', "if ((!ssd_pending_ && !ssd_chosen_) ||", "if (!ssd_pending_ ||"),
    ("the size that waited is compared exactly with the tier's size", 'server/serve.cpp', "if (pend && lendpace::ssd_in_force(pend, cap)) chosen = pend", "if (pend && lendpace::ssd_tier_bytes(pend) == cap) chosen = pend"),
    ("the dashboard's size clears the record only when the tier changed", 'server/cmd.cpp', "      m.state_disk_resize((size_t)(uint32_t)o.a << 16);\n      if (!m.state_disk_path().empty()) model::diskwant::clear(", "      if (m.state_disk_resize((size_t)(uint32_t)o.a << 16) && !m.state_disk_path().empty()) model::diskwant::clear("),
    ("the results' file side opens before the cut", 'server/main.cpp', 'm.state_disk(disk_base, reuse ? kbytes : bytes, 512ull << 20, reuse, all[0][4]);', 'm.state_disk(disk_base, reuse ? kbytes : bytes, 512ull << 20, reuse, all[0][4]);\n        m.results_open();'),
    # the disk tier and the imager
    ("the imager is on whether or not there is a disk tier", 'server/main.cpp', 'mo.imager = a.mode == "serve" && a.disk_gib > 0;', 'mo.imager = a.mode == "serve";'),
    ("a second setting of the model's imager option", 'server/main.cpp', 'mo.imager = a.mode == "serve" && a.disk_gib > 0;',
     'mo.imager = a.mode == "serve" && a.disk_gib > 0; if (std::getenv("DSGB10_NO_IMAGER")) mo.imager = false;'),
    ("the store's imager flag is not the option", 'model/state.cu', 'g.imager = opt.imager, g.mark', 'g.imager = true, g.mark'),
    ("a second place opens the disk tier", 'server/main.cpp', 'if (all[0][6]) m.results_open();',
     'm.state_disk(disk_base, bytes, 512ull << 20, reuse, all[0][4]);\n      if (all[0][6]) m.results_open();'),
    ("a second place opens the disk tier through another name for the model", 'server/main.cpp', 'if (all[0][6]) m.results_open();',
     'auto& mdl = m;\n      mdl.state_disk(disk_base, bytes, 512ull << 20, reuse, all[0][4]);\n      if (all[0][6]) m.results_open();'),
    ("the tier's block is closed before the call: it opens whether or not there is a tier", 'server/main.cpp',
     '    if (disk) {\n      uint64_t own = 0;', '    if (disk) {}\n    {\n      uint64_t own = 0;'),
    ("a disk tier whatever --disk-gib says", 'server/main.cpp', 'const bool disk = a.disk_gib > 0 && !in_git_tree(disk_dir);', 'const bool disk = !in_git_tree(disk_dir);'),
    ("the core takes a disk tier without the imager", 'model/store_core.cpp',
     '  if (bytes && !g.imager) die("state: the disk tier is written by the imager only (every serve with a disk tier has it)");\n', ''),
    ("the core's refusal is in the host tests' build only", 'model/store_core.cpp', '#ifndef STORE_CORE_TEST_RULES\n  if (bytes && !g.imager) die(', '#ifdef STORE_CORE_TEST_RULES\n  if (bytes && !g.imager) die('),
    ("the core's refusal is commented out", 'model/store_core.cpp', '  if (bytes && !g.imager) die("state: the disk tier is written by the imager only', '  // if (bytes && !g.imager) die("state: the disk tier is written by the imager only'),
    ("the core's refusal is switched off", 'model/store_core.cpp', '#ifndef STORE_CORE_TEST_RULES\n  if (bytes && !g.imager) die(', '#if 0\n  if (bytes && !g.imager) die('),
    ("an engine target defines the host tests' rule switch", 'model/CMakeLists.txt', 'target_compile_definitions(spill_test PRIVATE STORE_CORE_TEST_RULES)',
     'target_compile_definitions(spill_test PRIVATE STORE_CORE_TEST_RULES)\ntarget_compile_definitions(dsmodel PRIVATE STORE_CORE_TEST_RULES)'),
    ("two later turns of image conversations are kept apart again", 'server/serve.cpp', 'beside = beside && may_read_beside(*y, x);', 'beside = beside && il::may_begin_beside(y->f.img.rows > 0, x.f.img.rows > 0);'),
    ("a begun read counts its images from its count, not from where it stands", 'server/serve.cpp', 'return x.begun ? pull::image_read(x.f.rq.spans, x.r.pos) : image_read(x.f, x.rows, x.resume);', 'return image_read(x.f, x.rows, x.resume);'),
    ("a begin that reaches an image beside another image read goes on", 'server/serve.cpp', 'if (pull::holds_for_images(pull::reaches_images(f.rq.spans, q), !r.whole,', 'if (false && pull::holds_for_images(pull::reaches_images(f.rq.spans, q), !r.whole,'),
    ("a begin that was held is not counted as an image request", 'server/serve.cpp', '      f.img_found = true;\n', ''),
    ("two image requests are read one after the other", 'server/serve.cpp', 'q.joining, images_beside());', 'q.joining);'),
    ("... at the front reader's yield", 'server/serve.cpp', 'const bool beside = may_read_beside(W, q);', 'const bool beside = il::may_begin_beside(reads_images(W), reads_images(q), q.joining);'),
    ("image requests are read together with no leases", 'server/serve.cpp', 'return o_.leases && il_.on && m_.vision_beside_sms() > 0;', 'return il_.on && m_.vision_beside_sms() > 0;'),
    ("an image request takes every output slot of the encoder", 'server/serve.cpp', 'if (!model::vitslots::may_queue(m_.vision_out_free(), jobs_held(f), image_readers())) {', 'if (m_.vision_out_free() == 0) {'),
    ("a reader that can read waits for the other reader's images", 'server/serve.cpp', 'pull::pixel_run_over(pull_run_, pixel_waiters())', 'pixel_waiters() == 0'),
    ("the run counts one waiting reader however many wait", 'server/serve.cpp', '? pixel_waits : 0;', '? pixel_waits > 0 : 0;'),
    ("the waiting readers are counted after they are asked", 'server/serve.cpp', '? pixel_waits : 0;', '? pixel_waiters() : 0;'),
    ("a reader that waits for an image and for room is not counted", 'server/serve.cpp', '(!L->r.room || L->r.enc_wait) && pull_waits(*L)', '!L->r.room && pull_waits(*L)'),
    ("a lend counts this read's borrowers alone", 'server/serve.cpp', "    for (const auto& L : pfq_)\n      for (const Reader::Loan& l : L->r.loans) {\n        if (std::find(seen", "    for (const auto& L : pfq_)\n      for (const Reader::Loan& l : pfq_.front()->r.loans) {\n        if (std::find(seen"),
    ("a disk tier of 1 GiB or less has no imager", 'server/main.cpp', 'mo.imager = a.mode == "serve" && a.disk_gib > 0;', 'mo.imager = a.mode == "serve" && a.disk_gib > 1;'),
    ("the store's imager flag is off whatever the option says", 'model/state.cu', 'g.imager = opt.imager, g.mark', 'g.imager = false, g.mark'),
    ("the store's imager flag is narrowed in place", 'server/main.cpp', 'mo.imager = a.mode == "serve" && a.disk_gib > 0;', 'mo.imager = a.mode == "serve" && a.disk_gib > 0; mo.imager &= a.disk_gib > 1;'),
    ("the imager's default is on in a struct that carries it", 'server/serve.h', '  bool imager = false;             // the disk tier is written in the background', '  bool imager = true;             // the disk tier is written in the background'),
    # the four blind spots of the rows above (a pointer's field, a space before the call's parenthesis, a build file the row did not read, a digit separator)
    ("an imager field set through a pointer", 'server/main.cpp', 'mo.imager = a.mode == "serve" && a.disk_gib > 0;',
     'mo.imager = a.mode == "serve" && a.disk_gib > 0; { auto* po = &mo; po->imager = true; }'),
    ("a second place opens the disk tier, written with a space before the parenthesis", 'server/main.cpp', 'if (all[0][6]) m.results_open();',
     'm.state_disk (disk_base, bytes, 512ull << 20, reuse, all[0][4]);\n      if (all[0][6]) m.results_open();'),
    ("an engine target defines the host tests' rule switch in the server's build file", 'server/CMakeLists.txt', 'target_link_libraries(dsgb10_rank PRIVATE dsmodel vit_device)',
     'target_link_libraries(dsgb10_rank PRIVATE dsmodel vit_device)\ntarget_compile_definitions(dsgb10_rank PRIVATE STORE_CORE_TEST_RULES)'),
    ("a digit separator in front of the end of the tier's block: it is closed before the call", 'server/main.cpp',
     '    if (disk) {\n      uint64_t own = 0;',
     "    if (disk) { const uint64_t kGrain = 4'096; }  // it's closed here\n    {\n      uint64_t own = 0;"),
]

copies = queue.Queue()


def copy_tree(i):
    out = os.path.join(T, str(i))
    tree = os.path.join(out, 'm')
    shutil.copytree(E, tree, ignore=shutil.ignore_patterns('build', '.git', '*.o'))
    copies.put((tree, out, {j: build(tree, out, j)[0] for j in JUDGES}))


def judge(mut):
    name, f, old, new = mut
    tree, out, exes = copies.get()
    path = os.path.join(tree, f)
    try:
        s = open(path).read()
        if s.count(old) != 1:
            return False, 'FAIL %s: the text to change occurs %d times in %s (the mutation is out of date)' % (name, s.count(old), f)
        open(path, 'w').write(s.replace(old, new, 1))
        for j in JUDGES:
            rebuilt = f.endswith('.h') and includes[j]
            exe, why = build(tree, out, j) if rebuilt else (exes[j], '')
            if exe is None:
                return False, 'FAIL %s: %s' % (name, why)
            rc, why = run(exe)
            if rebuilt:
                stale.add((tree, j))
            if rc != 0:
                return True, "ok   %s: caught by %s: '%s'" % (name, j, why)
        return False, 'FAIL %s: %s still pass with the defect' % (name, ' and '.join(JUDGES))
    finally:
        shutil.copyfile(os.path.join(E, f), path)
        for j in JUDGES:
            if (tree, j) in stale:
                stale.discard((tree, j))
                exes[j] = build(tree, out, j)[0]
        copies.put((tree, out, exes))


stale = set()
with ThreadPoolExecutor(WORKERS) as pool:
    list(pool.map(copy_tree, range(WORKERS)))
    for ok, line in pool.map(judge, MUTS):
        print(line)
        failed |= not ok

shutil.rmtree(T, ignore_errors=True)
sys.exit(int(failed))
PY
