#!/bin/bash
# Each mutation puts a wiring defect into a copy of the
# tree: one of the tests must fail on it, all pass on the tree
# Command: serve_wiring_mutations.sh [engine dir] (exit 0: the
# tree passes, every defect caught); needs g++, python3 TMPDIR holds the copy. JUDGES="wiring_test
# preload_test": the tests that must fail (any); default
# wiring_test memlimit_test lend_ride_test interleave_test
# run_start_test run_chain_test.
set -u
E=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
exec python3 - "$E" "${JUDGES:-wiring_test memlimit_test lend_ride_test interleave_test run_start_test run_chain_test}" <<'PY'
import os, queue, re, shutil, signal, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

E, JUDGES = sys.argv[1], sys.argv[2].split()
T = tempfile.mkdtemp(prefix='wiring-mut-')
WORKERS = min(6, os.cpu_count() or 1)
failed = 0


def flags(tree, test):
    """Before the include path and behind the sources: they run cmd.cpp's loops with stand-ins for the CUDA headers"""
    if test not in ("lend_ride_test", "run_chain_test"):
        return [], []
    return ['-I%s/server/tests/loop_stub' % tree], ['-no-pie', '-Wl,--unresolved-symbols=ignore-all']


def build(tree, out, test):
    """The test's program, reading `tree`'s sources when it runs. Returns (the program, the error)"""
    exe, src = os.path.join(out, test), os.path.join(tree, 'server', 'tests', test + '.cpp')
    if not os.path.exists(src):
        return None, 'no ' + test + '.cpp'
    first, last = flags(tree, test)
    c = subprocess.run(['g++', '-std=c++20', '-O1', *first, '-I' + tree, '-DENGINE_SRC="%s"' % tree, src, '-o', exe, '-lpthread', *last], capture_output=True, text=True)
    return (None, 'build: ' + (c.stderr.strip().splitlines() or ['?'])[0][:120]) if c.returncode else (exe, '')


def run(exe, most=300):
    """A defect can leave the ranks of a test waiting for each other: that is caught too"""
    p = subprocess.Popen([exe], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        out = p.communicate(timeout=most)[0]
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return -1, 'it does not end within %d s' % most
    return p.returncode, next((l for l in out.splitlines() if l.startswith('FAIL')), '')[5:95]


# a test that includes engine files is built again for each
# defect there; one that reads the sources only once a copy
includes = {j: re.findall(r'^#include "(.*)"', open(os.path.join(E, 'server', 'tests', j + '.cpp')).read(), re.M) for j in JUDGES}
for j in JUDGES:
    exe, why = build(E, T, j)
    rc, why = run(exe) if exe else (None, why)
    if rc == 0:
        print('ok   the tree as it is passes %s' % j)
    else:
        print('FAIL the tree as it is does not pass %s (%s)' % (j, why)); failed = 1

# (name, file, old, new): `old` must occur exactly once; new '' deletes it
MUTS = [
    # a run's end
    ("the last reply of a shared run leaves its queued step behind", 'server/cmd.cpp', "        paused = true;  // behind the step queued: its tokens are the entry's\n", "        end[k1].why = kEndPause, ending[k1] = 1, pend[k1] = 1;\n"),
    ("a last token is fed with the drafts behind it", 'server/cmd.cpp', '      m.launch_spec(1, H, &toks.back(), c.sp, cfg), ++launched;\n      at = H, rows_at = 1;\n', '      verify(H), ++launched;\n      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);\n'),
    ("the step that feeds a last token makes guesses", 'server/cmd.cpp', 'cfg.max_drafts = 0, cfg.yields = 0;', 'cfg.yields = 0;'),
    ("a reply alone keeps eight rows for a shared run", 'server/cmd.cpp', 'if (by_count) e.kept.take(o.next_pos0, o.next_rows,', 'if (by_count) e.kept.take(o.next_pos0, std::min<int>(o.next_rows, runstart::kAlone),'),
    ("a long copy leaves no rows", 'server/run_start.h', '    if (n < 1 || pos != end || t[0] != last) return;\n', '    if (n < 1 || n > kMost || pos != end || t[0] != last) return;\n'),
    ("a run of one starts with a size no step of its own has", 'server/run_start.h', '  if (alone && r > kAlone) r -= r % 2;\n', ''),
    ("the loop hands the device a size it has no form for", 'server/cmd.cpp', '&& model::pattern::body_rows(kept0) == kept0) ? kept0 : model::kMaxSessRows;', ') ? kept0 : model::kMaxSessRows;'),
    ("sets over the step's room are all lost", 'server/run_start.h', '    if (longest <= kAlone) return 0;\n', '    return 0;\n'),
    ("a set is cut into the drafter's own rows", 'server/run_start.h', '    if (longest <= kAlone) return 0;\n', ''),
    ("a run's end takes the whole set", 'server/run_start.h', 'std::max(kAlone, std::min(most, pos_end - pos))', 'most'),
    # the statistics
    # a run's first drafts
    ("a run of one never gets first drafts", 'server/serve.cpp', 'c.spec && runstart::on() ? first_drafts(&f, {entry_of(c)}, c) : -1;', '-1;'),
    ("a shared run never gets first drafts", 'server/serve.cpp', 'const double silent = first_drafts(fl.data(), e, c);', 'const double silent = -1;'),
    ("a newcomer without room takes the others' away", 'server/run_start.h', '  if (r <= sum) return kept;', '  if (r <= sum) return {};'),
    ("a newcomer's drafts get no room", 'server/run_start.h', 'return {r, first_ms(n, r, price), pass};', 'return {r, first_ms(n, n, price), pass};'),
    ("a draft pass is left out of the plan", 'server/run_start.h', 'return {r, first_ms(n, r, price), pass};', 'return {r, first_ms(n, r, price)};'),
    ("a draft pass for a run whose others bring none", 'server/serve.cpp', '      if (!r) return {};\n', ''),
    ("first drafts take the others' rows", 'server/serve.cpp', 'c.rows = most - others,', 'c.rows = most,'),
    ("the pass is not in the gap", 'server/serve.cpp', 'silent = silent_ms(n, at) + pass;', 'silent = silent_ms(n, at);'),
    ("the pass asks by a price of its own", 'server/serve.cpp', '    const auto price = step_price(n);\n', '    const auto price = [&](int r) -> double { return prices_.set[model::ops::spec_body(r)]; };\n'),
    ("a pass is made with no room for a draft", 'server/serve.cpp', '    if (most <= others + m) return -1;\n', ''),
    ("those that wait for a turn do not count", 'server/serve.cpp', ' && runstart::fits(n, r, price, wait, bound);', ';'),
    ("behind a pass the start reads the clock again", 'server/serve.cpp', 'silent < 0 ? silent_ms(n, flight) : silent, il_.gap_ms, each);', 'silent_ms(n, flight), il_.gap_ms, each);'),
    ("a shared run's start is not told the pass's silence", 'server/serve.cpp', 'return fl[(size_t)k]; }, end, silent, each.data());', 'return fl[(size_t)k]; }, end, -1, each.data());'),
    ("the gate does not hear of the others", 'server/cmd.cpp', ', b.with_rows = c.pos0, b.with_tok = (float)c.spec_tok;', ';'),
    ("the other ranks keep no record of the pass's tokens", 'server/cmd.cpp', '      mirror_note(mirrors, e);\n      run_drafts(', '      run_drafts('),
    ("first drafts are made and not kept", 'server/serve.cpp', 'fl[who[j]].kept = got[j], ', ''),
    ("every run's is", 'server/serve.cpp', 'reads + (il_.edge_measured ? start_ms_ : start_more_)', 'reads'),
    ("the learners take the pass for a verify step", 'model/spec.cu', '  in.step = (uint32_t)n;\n  spec_fill_batch(in, ops::kSpecGiven, b);\n  step_rope(in, [&](int r) { return slot_fac[b.slot[std::min(r, S - 1)]]; });', '  in.step = (uint32_t)n;\n  spec_fill_batch(in, ops::kSpecVerify, b);\n  step_rope(in, [&](int r) { return slot_fac[b.slot[std::min(r, S - 1)]]; });'),
    ("first drafts start one position late", 'model/spec.cu', 'idx[k] = k, anchor[k] = pos - 1;', 'idx[k] = k, anchor[k] = pos;'),
    ("the depth rule learns from first drafts", 'model/spec.cu', '  spec_gate_entries(nullptr, b.with_rows, b.with_tok);', '  spec_gate_entries(sp.depth, b.with_rows, b.with_tok);'),
    # what is read before the wait
    ("the first search starts behind the projection alone", 'model/model.cu', '\n  CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));', '\n  if (!keys_first) join(sb);'),
    ("a large step's later searches start behind the first alone", 'model/model.cu', '    if (r0) CUDA_CHECK(cudaStreamWaitEvent(st, ev_keys, 0));', '    '),
    ("the attention starts behind the search alone", 'model/model.cu', '    indexer(L, R, ctx);\n    join(sb);', '    indexer(L, R, ctx);\n    if (keys_first) join(sb);'),
    ("the window's writer ends without its fence", 'attn/prep.cu', '  }\n  pdl_done();\n', '  }\n'),
    ("the entries' writer ends without its fence", 'attn/compressor.cu', 'dbg_latent, dbg_base);\n  pdl_done();\n', 'dbg_latent, dbg_base);\n'),
    ("the carry ends without its fence", 'attn/compressor.cu', 'carry_at(carry, r));\n  pdl_done();\n', 'carry_at(carry, r));\n'),
    # a reply that waits for memory or a line
    ("those that wait for memory hold the others' clock", 'server/serve.cpp', 'return turns::Seat{f.t_tok, il::decodes(f.parked, f.rq.wait.waits()), f.rq.h.req_id};', 'return turns::Seat{f.t_tok, !f.parked, f.rq.h.req_id};'),
    ("the turn's length counts by a rule of its own", 'server/serve.cpp', '    double ms = 0;\n    oldest_req(now, &ms);\n    return ms;\n', '    double t = now;\n    for (const Flight& f : rot_)\n      if (f.t_tok > 0 && !f.parked) t = std::min(t, f.t_tok);\n    return 1e3 * (now - t);\n'),
    ("memory that comes free with no reply's end is not noticed", 'server/serve.cpp', ' && !waits_beside()) return false;', ') return false;'),
    ("one parked comes back before those that hold a line", 'server/serve.cpp', '        rot_, ext_last_, pf_room_waits(),\n', '        rot_, 0, false,\n'),
    ("those in the turns are not asked for", 'server/split_pace.h', '    if (!a.go) one(1, turn);\n', '    (void)turn;\n'),
    ("one grant for the queued one and the waiting one", 'server/split_pace.h', '      if (s.grant.miss(id)) s.grant.give(0), s.miss_until = now + 1.0, a.missed[k] = id;\n      else s.grant.give(id), a.go = id;', '      if (side[0].grant.miss(id)) side[0].grant.give(0), s.miss_until = now + 1.0, a.missed[k] = id;\n      else side[0].grant.give(id), a.go = id;'),
    ("a miss of one rests the other", 'server/split_pace.h', '      if (now < s.miss_until) return;', '      if (now < side[0].miss_until || now < side[1].miss_until) return;'),
    ("a waiter that moved keeps its grant", 'server/split_pace.h', '    for (Side& s : side) s.grant.moved(id);', '    side[0].grant.moved(id);'),
    ("the pool is asked for every parked one", 'server/reclaim.h', '    if (w.parked && !w.live && !(w.t_parked == oldest && park_may_resume(ext_waiters, true, reader_waits))) continue;\n    if (holds(f, w.live)) return &f;', '    const bool can = holds(f, w.live);\n    if (w.parked && !w.live && !(w.t_parked == oldest && park_may_resume(ext_waiters, true, reader_waits))) continue;\n    if (can) return &f;'),
    ("a parked one goes on before a holder that waits to grow", 'server/reclaim.h', '!(w.t_parked == oldest && park_may_resume(ext_waiters, true, reader_waits))', 'w.t_parked != oldest'),
    ("a resume in pieces keeps its grant", 'server/serve.cpp', '        cb_grant_.moved(L->f.rq.h.req_id);\n        enqueue_long(std::move(L));\n        pass_queued_', '        enqueue_long(std::move(L));\n        pass_queued_'),
    ("a run ended for it stays a miss", 'server/serve.cpp', '      cb_grant_.moved(f.rq.h.req_id);\n      fl.push_back(', '      fl.push_back('),
    ("those that wait for memory make groups", 'server/serve.cpp', 'turns::yarn_mix(), [](const Flight& f) { return il::decodes(f.parked, f.rq.wait.waits()); });', 'turns::yarn_mix());'),
    ("a reply's end does not bring them back", 'server/serve.cpp', '    if (ends && waits_beside()) return true;\n', ''),
    # the fetches behind the last layer
    ("a body ends before its fetch", 'model/spec.cu', 'ops::row_budget(R));\n    tail_join();\n', 'ops::row_budget(R));\n'),
    ("the drafter's first projection is not fetched", 'model/model.cu', '    if (R <= kAcceptRows) accept_fetch(kAcceptUs, {f.state, 1, 1});\n', ''),
    ("it is fetched before a whole head", 'model/model.cu', 'accept_fetch(kAcceptUs, {f.state, 1, 1});', 'accept_fetch(kAcceptUs);'),
    ("it is not fetched behind a whole head", 'model/model.cu', '    accept_fetch(kSampleUs, R <= kAcceptRows ? dsk::L2pfWhen{f.state, 0, 0} : dsk::L2pfWhen{});', '    ;'),
    ("a part without the sampler waits for it", 'model/spec.cu', 'accept_near = xl;', 'accept_near = true;'),
    ("a small step fetches the plain wq_b", 'model/model.cu', 'put(0, w.z_wqb.data, w.zn_wqb, {&in_d->rows', 'put(0, w.wqb, plain, {&in_d->rows'),
    ("a small shared pass ends before its fetch", 'dspark/dspark.cu', '  draft_batch_head(p, R, s);\n  comm_->prefetch_join(s);\n}\n\n// The head', '  draft_batch_head(p, R, s);\n}\n\n// The head'),
    # a text read from before its change
    ("the ranks are not told where it begins", 'server/cmd.cpp', 'c.rows_set, c.cut, {c.from, c.first});', 'c.rows_set, c.cut);'),
    ("a pass in parts forgets where it begins", 'model/prefill.cu', '  s.up = up;\n', ''),
    ("a pass that cannot run is not refused", 'model/prefill.cu', 'runup::refused(up, a, M, ced, sp != nullptr, kReplay)', 'runup::refused({}, a, M, ced, sp != nullptr, kReplay)'),
    ("the attention by rows looks before the first row read", 'model/row_attn.h', 'wide, u16(o), st, win_lo);', 'wide, u16(o), st);'),
    ("two passes at once look before it", 'model/prefill_two.cu', 'wide, runup::low(p.own_slice().up));', 'wide);'),
    ("the shared keys are placed by the old buffer", 'model/prefill_two.cu', 'const int back = h.a - h.base;', 'const int back = h.a - std::max(0, h.a - 127);'),
    ("the rows before the change store", 'model/prefill.cu', 'const runup::Cut up = win_lo >= 0 ? runup::Cut{win_lo, a + M} : p.own_slice().up;', 'const runup::Cut up = win_lo >= 0 ? runup::Cut{win_lo, a} : p.own_slice().up;'),
    ("a half with the change in it sends its own entries", 'model/prefill_two.cu', 'h[k].local = !h[k].skip && ', 'h[k].local = '),
    ("the test mode's pool holds the slots' lines alone", 'server/main.cpp', '    m.state_reserve((size_t)(m.prefill_loan_groups() + 1) * m.group_bytes());', '    m.state_reserve(0);'),
    # W15: a paused chunk beside other readers
    ("a whole read takes the set a pass is paused in", 'server/serve.cpp', 'turns::whole_on_standing(r.rows_set, paused_on(1) != nullptr)', 'turns::whole_on_standing(r.rows_set, false)'),
    ("a paused chunk counts as unread", 'server/serve.cpp', 'il::second_first(rows_left(push_->r), rows_left(L.r))', 'il::second_first(push_->r.n - push_->r.pos, L.r.n - L.r.pos)'),
    ("the third reader waits for the paused pass", 'server/serve.cpp', 'first = push_ && q != pfq_.front();', 'first = false;'),
    ("a pass is begun behind the end of another whatever was waited", 'server/serve.cpp', ' && spent_ms() + slice_cost_.start_ms + il::kSliceMs + edge <= st.gap_ms) {', ') {'),
    ("a slice priced by the whole chunk", 'server/serve.cpp', 'from > 0 ? paused_part(r) : new_part(R, ends), from,', 'new_part(R, ends), from,'),
    ("a run's slices go past the part's end", 'server/serve.cpp', 'weave_to_ = il::weave_end(part, r.pos + r.mid_rows >= r.n)', 'weave_to_ = m_.prefill_layers()'),
    ("a shared run does not tell its silences", 'server/serve.cpp', '      if (weaving_) woven_.step(L);\n      ran.step(L,', '      ran.step(L,'),
    ("a run of one tells the whole run's time at each step", 'server/serve.cpp', '      const double L = clock.step(f.t_tok, tn);\n', '      const double L = 1e3 * (tn - t_dec);\n'),
    ("a prompt's first token ends the silence", 'server/serve.cpp', 'silence_.token(now_s(), in_run_, ', 'silence_.token(now_s(), true, '),
    ("the edge counts an admission's read", 'server/serve.cpp', '    if (!rot_.empty()) silence_.begin(now_s());\n', ''),
    ("a piece is sized as if no time had been spent", 'server/serve.cpp', '        if (dec && !budget) sz += std::min(silence_.spent_ms(t0), spent_ms());', '        //'),
    ("the merge runs over a whole scan's picks", 'model/model.cu', 'true, st, kRanks, scan_whole);', 'true, st, kRanks);'),
    ("the gather of a whole scan is posted", 'model/model.cu', 'comm::allgather_multi_unless(ch, seg, L == 20 ? 4 : 2, scan_whole, st);', 'comm::allgather_multi(ch, seg, L == 20 ? 4 : 2, st);'),
    ("a group of rows chooses by itself", 'model/model.cu', 'choice{scan_whole, top, ps, R, pos_d, ik0.slot};', 'choice{scan_whole, top, ps};'),
    ("the Engram asks as wq_a + wkv", 'model/model.cu', 'exact::use_form(ce, exact::fp8_form(wide_rs_mode(), exact::kRsEngram, R));', 'exact::use_form(ce, exact::fp8_form(wide_rs_mode(), exact::kRsWqaWkv, R));'),
    ("wq_a + wkv asks as the Engram", 'model/model.cu', 'exact::use_form(ca, exact::fp8_form(wide_rs_mode(), exact::kRsWqaWkv, R));', 'exact::use_form(ca, exact::fp8_form(wide_rs_mode(), exact::kRsEngram, R));'),
    ("wq_b asks as one with the indexer's in every layer", 'model/model.cu', 'idx_src(L) ? exact::kRsWqbIx : exact::kRsWqb, R));', 'exact::kRsWqbIx, R));'),
    ("wo_b asks as wq_b", 'model/model.cu', 'exact::fp8_form(wide_rs_mode(), exact::kRsWob, R));', 'exact::fp8_form(wide_rs_mode(), exact::kRsWqb, R));'),
    ("the mixing projection lets go of the stream", 'model/model.cu', 'lw[L].hc_ld, exact::stream_keep(R));', 'lw[L].hc_ld);'),
    ("nobody lets go of the stream", 'model/model.cu', '    attn::stream_release(U(x), U(mid), R, sa);\n', ''),
    ("the attention's end lets go of the stream", 'model/model.cu', 'a_pre, mid, yraw, dumps ? sub : nullptr, st, keep);', 'a_pre, mid, yraw, dumps ? sub : nullptr, st);'),
    ("the attention's bulk end lets go of the stream", 'model/model.cu', 'a_pre, mid, yraw, sub, nullptr, st, keep);', 'a_pre, mid, yraw, sub, nullptr, st);'),
    ("the experts' end lets go of the stream", 'model/model.cu', 'next_pm, x, yraw, dumps ? sub : nullptr, st, keep);', 'next_pm, x, yraw, dumps ? sub : nullptr, st);'),
    ("the experts' bulk end lets go of the stream", 'model/model.cu', 'next_pm, x, yraw, sub, ymoe, st, keep);', 'next_pm, x, yraw, sub, ymoe, st);'),
    ("a first step is planned with a fixed time", 'server/run_start.h', '  return price(rows);\n', '  return 75.0;\n'),
    ("the learned price stands alone", 'server/run_start.h', 'return std::max(learned_ms, set_ms);', 'return learned_ms;'),
    ("a read leaves nothing for its own plan", 'server/run_start.h', 'return need_ms(first_ms) + std::max(kSpareMs, beyond_ms);', 'return need_ms(first_ms) + beyond_ms;'),
    ("there are no prices before the first shared run", 'server/serve.cpp', '    step_prices_start(prices_, m_), prices_.log = false;\n', ''),
    ("a first step needs its price and no more", 'server/run_start.h', 'return first_ms + kSpareMs;', 'return first_ms;'),
    ("a read leaves what lies beyond the step no room", 'server/serve.cpp', 'read_leaves_ms(first_ms(n), edge_.ms + edge_.margin())', 'read_leaves_ms(first_ms(n))'),
    ("the clock forgets those that wait", 'server/serve.cpp', 'first_ms(rot_.size() + n)', 'first_ms(n)'),
    ("a window of one step is two", 'server/interleave.h', '  if (kept && window_ms <= step_ms) return 1;\n', ''),
    ("a run's first step costs the same with any number of replies", 'server/serve.cpp', 'edge_of(decoders_now() + more)', 'edge_ms(plan_step_ms(decoders_now() + more))'),
    ("the lease notes wait for the run's end", 'server/serve.cpp', '    const bool asks = lease_notes() && !ride_.limits();\n', '    const bool asks = false;\n'),
    ("each lease note ends the run", 'server/serve.cpp', 'lease_notes() && !ride_.limits();', 'lease_notes();'),
    ("an ask the notes leave waiting waits for the run's end", 'server/serve.cpp', '    return !waited && table_.book().waiting() > 0;', '    return false;'),
    ("a shared run's silences end after the next launch", 'server/serve.cpp', 'clock.step(t_step, tn)', 'clock.step(tn, tn)'),
    ("the silences of a run of one end after the next launch", 'server/serve.cpp', 'clock.step(f.t_tok, tn)', 'clock.step(tn, tn)'),
    ("the last step of a run of one tells nothing", 'server/serve.cpp', '      if (weaving_ && woven_.k <= e.vsteps) woven_.step(', '      if (false) woven_.step('),
    ("a run does not know that a part of the pass ends in it", 'server/serve.cpp', 'm_.spec_batch_rows()) : 1, weave_shut_);', 'm_.spec_batch_rows()) : 1);'),
    ("a run's step time is asked for when its replies have left the turns: 0 ms", 'server/serve.cpp', 'weave_to_ - weave_from_, weave_step_ms_, weave_shut_};', 'weave_to_ - weave_from_, step_ms(), weave_shut_};'),
    # a prompt's last pass in parts
    ("a run draws a prompt's first token", 'server/cmd.cpp', 'end = m.prefill_layers(c.weave_set) + m.prefill_replay(c.weave_set);', 'end = m.prefill_layers(c.weave_set);'),
    ("a run's layers go one step late", 'server/cmd.cpp', 'il::weave_layers(c.weave_rate, launched)', 'il::weave_layers(c.weave_rate, launched - 1)'),
    ("a run's layers go on in the reply's session", 'server/cmd.cpp', '    m.use_slot(c.weave_slot);\n', ''),
    ("a run's layers go on on the other row set", 'server/cmd.cpp', 'm.prefill_resume(to >= end ? 0 : to, c.weave_set);', 'm.prefill_resume(to >= end ? 0 : to, 1 - c.weave_set);'),
    ("a run looks for its pass on the standing set only", 'server/cmd.cpp', 'model.prefill_paused(cmd.weave_set) : 0)', 'model.prefill_paused(0) : 0)'),
    ("a slice goes on with the pass of the other row set", 'server/cmd.cpp', 'm.prefill_resume(c.cut, c.rows_set)', 'm.prefill_resume(c.cut, 0)'),
    ("a shared run queues no layers", 'server/cmd.cpp', '    if (!given && launched_n > 0) weave.before(launched_n);\n', ''),
    ("a run of one queues no layers", 'server/cmd.cpp', 'weave.before(n), verify(bound, behind_yields ? kCtlPause : 0, behind_stops);', 'verify(bound, behind_yields ? kCtlPause : 0, behind_stops);'),
    ("a part has no bound but the gap's", 'server/interleave.h', 'return std::min(room_ms, (1.0 + kPartOver) * part_ms);', 'return room_ms;'),
    ("a run carries the pass to its last cut", 'server/interleave.h', 'if (s.end == from || longest < least) least = longest, s.end = end;', 'least = longest, s.end = end;'),
    ("a short prompt is read whole", 'server/serve.cpp', 'if (goes_in_parts(f, rows, resume) || paused_on(f.whole_set))', 'if (paused_on(f.whole_set))'),
    ("a whole read on the row set of a paused pass", 'server/serve.cpp', 'if (goes_in_parts(f, rows, resume) || paused_on(f.whole_set)) return false;', 'if (goes_in_parts(f, rows, resume)) return false;'),
    ("a scored prompt is judged for the lent set", 'server/serve.cpp', 'rows_set_of((f.rq.h.flags & fe::kFlagPromptLp) != 0, rows);', 'rows_set_of(false, rows);'),
    ("a read whose pass another finished ends later", 'server/serve.cpp', '      if (first && first->r.pos >= first->r.n) read_ends(*first, false);\n', ''),
    ("a kept end is made of whatever pass sampled last", 'server/serve.cpp', 'snaps, r.sampled == sampled_)', 'snaps)'),
    ("a pass that sampled is not counted", 'server/serve.cpp', 'r.last_row = 0, r.sampled = ++sampled_;', 'r.last_row = 0;'),
    ("a group on the row set of a paused pass", 'server/serve.cpp', 'il_.on && !paused_on(0) && il::group_takes(', 'il_.on && il::group_takes('),
    ("a read that ended inside a run is gone on with", 'server/serve.cpp', 'if (p && std::any_of(pfq_.begin(), pfq_.end(), [&](const auto& q) { return q.get() == p; }) && p->r.mid_rows > 0) {', 'if (p && p->r.mid_rows > 0) {'),
    ("a prompt leaves the lent set for one where a pass is paused", 'server/serve.cpp', 'Q.r.rows_set == 1 && taken() && !paused_on(0),', 'Q.r.rows_set == 1 && taken(),'),
    ("a pass begins on the row set of a paused one", 'server/serve.cpp', 'Long& P = taken() && !reads_nothing(Q) ? *paused_read() : Q;', 'Long& P = Q;'),
    ("the long one of two paused passes goes first", 'server/serve.cpp', 'rows_left(q->r) < rows_left(first->r)', 'rows_left(q->r) > rows_left(first->r)'),
    ("a bookmark is taken from a conversation whose pass is paused", 'server/serve.cpp', 'fork_restores_end, pass_paused(&x) ||', 'fork_restores_end,'),
    ("a read that cannot wait takes the paused pass's rows", 'server/serve.cpp', '      if (first) pf_piece(first->r, 0, 0);\n', ''),
    ("a run carries a pass that a resume has finished", 'server/serve.cpp', 'if (weave_rate_ < 1 || !m_.prefill_paused(weave_set_)) return;', 'if (weave_rate_ < 1) return;'),
    ("a scored prompt pauses", 'server/serve.cpp', ' && (resume || !(f.rq.h.flags & fe::kFlagPromptLp)) &&', ' &&'),
    ("prompts that come together are always parted", 'server/serve.cpp', '(sliced ? !r.mid_rows : budget || !dec)', '!sliced && (budget || !dec)'),
    ("the replay's rows for the draft windows are left half made", 'model/prefill.cu', '  for (int L = 20; L < kLayers; ++L) {\n    if (L <= kSpecLayer0 && pause_at(L)) return;\n', '  for (int L = 20; L < kLayers; ++L) {\n    if (pause_at(L)) return;\n'),
    ("the replay never pauses", 'model/prefill.cu', '  for (int L = 20; L < kLayers; ++L) {\n    if (L <= kSpecLayer0 && pause_at(L)) return;\n', '  for (int L = 20; L < kLayers; ++L) {\n'),
    ("the prompt's sample waits on a step's event", 'model/prefill.cu', '      if (dropped()) return ~0ull;\n      next_slot();\n', '      if (dropped()) return ~0ull;\n'),
    ("a chunk takes the row set of a paused one", 'model/prefill.cu', '  if (prefill_paused(rows_set)) die(', '  if (false) die('),
    ("both row sets share one paused pass", 'model/prefill.h', 'return slice[rs == &rows ? 0 : 1];', 'return slice[0];'),
    # a request whose client has left
    ("a run does not see a waiting client leave", 'server/serve.cpp', '    if (cancel_ends_run()) return true;\n', ''),
    ("a cancel ends one reply's run with layers one step late", 'server/serve.cpp', 'if (!arrival_ends(samples.empty()) && !(weaving_ && cancel_ends_run())) return false;', 'if (!arrival_ends(samples.empty())) return false;'),
    ("a cancel ends a shared run with layers one step late", 'server/serve.cpp', 'if (!arrival_ends(steps_done == 0) && !(weaving_ && cancel_ends_run())) return false;', 'if (!arrival_ends(steps_done == 0)) return false;'),
    ("a closed connection ends no run", 'server/serve.cpp', '++g_cancels, shutdown(', 'shutdown('),
    ("a prompt that has begun waits for its turn to end", 'server/serve.cpp', '      if (x.begun) {\n        x.r.cancelled = true;\n        read_ends(x, false);\n', '      if (x.begun) {\n        ++i;\n'),
    ("a paused pass is read to its end for nobody", 'server/serve.cpp', '      if (more) drop_pass(r);\n', ''),
    ("an end bookmark is made of a dropped pass's rings", 'server/serve.cpp', 'pass_paused(&x) || !restartplan::ring_has(E, x.lo, x.w))', 'pass_paused(&x))'),
    ("a dropped pass's memory stays with the line", 'server/serve.cpp', '    if (S && S->slot >= 0 && !restartplan::ring_has((int)S->hist.size(), S->lo, S->w)) persist_slot(S->slot, true);', '    '),
    ("the ranks read on what rank 0 dropped", 'server/cmd.cpp', '  if (c.flags & kPfDrop) return m.prefill_drop(c.rows_set), ~0ull;\n', ''),
    ("two halves that are dropped keep the row set's buffers", 'model/prefill_two.cu', 'if ((dropped = pause_at(L))) break;', 'if ((dropped = pause_at(L))) return;'),
    ("the second part of a dropped chunk begins", 'model/prefill.cu', '      if (sl.drop) return ~0ull;\n', ''),
    ("a dropped pass goes on to its replay", 'model/prefill.cu', '  if (dropped()) return ~0ull;\n  CUDA_CHECK', '  CUDA_CHECK'),
    ("its rows are given back under running kernels", 'model/prefill.cu', "again before layer %d\", s.layer);\n  d_->drain();\n", "again before layer %d\", s.layer);\n"),
    # the replies' drafts in the window beside a prompt
    ("the window throws the replies' drafts away", 'server/run_start.h', '  return on() && (window || steps != 1);', '  return on() && !window && steps != 1;'),
    ("a shared window throws them away", 'server/serve.cpp', 'runstart::may_start(c.turn_steps, burst_ms_ > 0)) start =', 'burst_ms_ <= 0 && runstart::may_start(c.turn_steps, false)) start ='),
    ("the window is planned without its first step's drafts", 'server/serve.cpp', 'il::window_steps(burst_ms_, s.ms, weave_step_ms_, s.rows > 0)', 'il::window_steps(burst_ms_, first_ms(1), weave_step_ms_)'),
    ("a part leaves no room for them", 'server/serve.cpp', 'return il_.edge_measured ? start_need(decoders_now()) :', 'return il_.edge_measured ? first_ms(decoders_now()) :'),
    ("the parts are chosen without the limit", 'server/serve.cpp', 'il::part_ms(slice_cost_.read_ms(left), step_ms(), il_.gap_ms)', 'il::part_ms(slice_cost_.read_ms(left), step_ms())'),
    # a long prompt beside short ones without end
    ("a long prompt never has its turn", 'server/serve.cpp', 'Long& Q = due_reader(burst_reader(brief_ && !pull_waits(*brief_) ? *brief_ : second ? *push_ : L));', 'Long& Q = burst_reader(brief_ && !pull_waits(*brief_) ? *brief_ : second ? *push_ : L);'),
    ("a short prompt's parts are not counted for it", 'server/serve.cpp', '        if (ok) pass_ran(r, ms);\n', ''),
    ("an image encoded ahead is not counted for it", 'server/serve.cpp', '            pass_ran(r, ms);\n            if (dec && il_.on)', '            if (dec && il_.on)'),
    ("a group's pass is not counted for it", 'server/serve.cpp', '      pass_ran(g[0]->r, ms);\n', ''),
    ("its run goes on while a short one waits", 'server/serve.cpp', '          if (shorter_waits(*p)) weave_to_ = std::min(weave_to_, weave_from_ + il::due_layers(slice_cost_, part.rows, r.due_ms));\n', ''),
    ("two long prompts take turns", 'server/serve.cpp', '(one_pass(r) && r.n - r.q < q->r.n - q->r.q)', 'r.n - r.q < q->r.n - q->r.q'),
    # the parts of a read
    ("a short step between two parts buys another", 'server/serve.cpp', 'true, planned && dec_end_ != ran ? std::min(weave_step_ms_, part_owed_ms_) : 0.0);', 'true);'),
    ("a window that ran nothing pays a step", 'server/serve.cpp', 'true, planned && dec_end_ != ran ? std::min(weave_step_ms_, part_owed_ms_) : 0.0);', 'true, planned ? weave_step_ms_ : 0.0);'),
    ("a long prompt's part pays a whole step", 'server/serve.cpp', 'std::min(weave_step_ms_, part_owed_ms_) : 0.0', 'weave_step_ms_ : 0.0'),
    ("the step between two parts pays what another read owes", 'server/split_pace.h', 'if (planned_ms > ran_ms) ran_ms = planned_ms;', 'if (planned_ms > 0) return 0;'),
    ("a silence counts twice the prompt's wait", 'server/interleave.h', 'return part + (k - 1) * step_ms + 2.0 * over;', 'return 2.0 * part + (k - 1) * step_ms + 2.0 * over;'),
    ("a silence over half the limit costs nothing more", 'server/interleave.h', 'return part + (k - 1) * step_ms + 2.0 * over;', 'return part + (k - 1) * step_ms;'),
    # two passes' second halves in one read
    ("each rank reads the file for itself", 'model/prefill_two.cu', 'A.pair = !pf_apart && ', 'A.pair = dsk::prefill_pair() && '),
    ("a resumed pass changes its form", 'server/cmd.cpp', 'if (!(c.flags & kPfResume)) m.prefill_apart(', 'm.prefill_apart('),
    ("each rank reads the rows for itself", 'model/prefill_two.cu', 'first_half(M, pf_from, cap)', 'first_half(M, pair_rows(), cap)'),
    ("a short piece builds the halves' arrays", 'model/prefill_two.cu', ' || !pair_at(M, pf_from)', ''),
    ("the command does not carry them", 'server/cmd.cpp', ', m.prefill_from((int)(c.flags / kPfFrom & 127) * 64);', ';'),
    ("more rows than a group holds in one band", 'kernels/prefill.cu', 'QA + QB <= kBandGroup && (size_t)4', 'QA + QB <= 2 * kBandGroup && (size_t)4'),
    ("the last band runs twice", 'kernels/prefill.cu', 'band < (pair ? kBands - 1 : kBands);', 'band < kBands;'),
    ("both passes' rows go to the first", 'model/prefill_two.cu', 'dsk::prefill_comb_blocks(), B.rs->mid);', 'dsk::prefill_comb_blocks(), A.rs->mid);'),
    # a queued step gives way to a pause
    ("no queued step gives way", 'server/turns.h', '  return launched >= 3;\n', '  return false && launched;\n'),
    ("a run is left with fewer than three steps", 'server/turns.h', '  return launched >= 3;\n', '  return launched >= 1;\n'),
    ("one reply's later steps do not give way", 'server/cmd.cpp', 'verify_next(o.next_pos0 + o.next_rows + kR, launched, true), ++launched;', 'verify_next(o.next_pos0 + o.next_rows + kR, launched), ++launched;'),
    ("its rows are looked up", 'server/cmd.cpp', '    if (gone) gave_way(m, wd, q.front().id), q.pop_front();\n    if (!q.empty() && q.front().late) late_rows(q.front());', '    if (!q.empty() && q.front().late) late_rows(q.front());\n    if (gone) gave_way(m, wd, q.front().id), q.pop_front();'),
    ("nobody says that none are", 'server/cmd.cpp', '  m.engram_none();\n', ''),
    ("a last token beside it is not fed", 'server/cmd.cpp', '    if (std::find(feeds.begin(), feeds.end(), 1) != feeds.end()) launch(true, false, feeds.data());\n', ''),
    ("a step of two groups gives way", 'server/cmd.cpp', 'ahead && keep_q && groups < 2 && (c.flags & kYields)', 'ahead && keep_q && (c.flags & kYields)'),
    ("the host counts a step that gave way", 'server/cmd.cpp', 'if (gone) gave_way(m, wd, first + i + 1), --launched;', 'if (gone) gave_way(m, wd, first + i + 1);'),
    ("the step that feeds a last token gives way too", 'server/cmd.cpp', 'cfg.max_drafts = 0, cfg.yields = 0;', 'cfg.max_drafts = 0;'),
    ("the device drafts behind it", 'model/spec.cu', 'd->rows = 0, d->spec = ops::kSpecGiven, d->max_drafts = 0, d->force = -1;', 'd->rows = 0;'),
    ("an entry of it stays on", 'model/spec.cu', '    for (int k = 0; k < ops::kMaxSess; ++k) d->sess_on[k] = 0;\n', ''),
    # an arrival inside a step
    ("one reply's run sees an arrival at a step's end", 'server/serve.cpp', '      if (!arrival_ends(samples.empty()) && !(weaving_ && cancel_ends_run())) return false;\n      m_.set_ctl(word |= kCtlPause);', '      if (!weaving_ || !arrival_ends(false)) return false;\n      m_.set_ctl(word |= kCtlPause);'),
    ("a shared run sees an arrival at a step's end", 'server/serve.cpp', '      if (!arrival_ends(steps_done == 0) && !(weaving_ && cancel_ends_run())) return false;\n      m_.set_ctl(ctl |= kCtlPause);', '      if (!weaving_ || !arrival_ends(false)) return false;\n      m_.set_ctl(ctl |= kCtlPause);'),
    ("an arrival without room ends a run", 'server/serve.cpp', 'o.submit = true, o.admissible = !return_holds() && admissible();', 'o.submit = o.admissible = true;'),
    ("an arrival ends a reader's window", 'server/split_pace.h', 'return !first && o.submit && o.admissible && !(o.pf && o.pf_busy);', 'return !first && o.submit && o.admissible;'),
    ("an arrival takes a step from every short run", 'server/split_pace.h', 'return !first && o.submit && o.admissible', 'return o.submit && o.admissible'),
    ("one reply's run does not know its first step", 'server/serve.cpp', '!arrival_ends(samples.empty())', '!arrival_ends(false)'),
    ("a shared run does not", 'server/serve.cpp', '!arrival_ends(steps_done == 0)', '!arrival_ends(false)'),
    # a scored prompt's price
    ("a scored prompt has another's price", 'server/serve.cpp', 'return scored(f) ? score_cost_ : il_cost_; }', 'return il_cost_; }'),
    ("a scored prompt is read whole at another's price", 'server/serve.cpp', 'il::whole_read_ms(cost_of(f), rows,', 'il::whole_read_ms(il_cost_, rows,'),
    ("its pieces are sized at another's price", 'server/serve.cpp', 'il::burst_unit(sr, cost, r.pos', 'il::burst_unit(sr, il_cost_, r.pos'),
    ("its pieces teach another prompt's price", 'server/serve.cpp', 'il::observe_piece(r.score ? score_cost_ : il_cost_, R,', 'il::observe_piece(il_cost_, R,'),
    ("a scored pass is priced as if it ran half the layers", 'server/interleave.h', 'c.fixed_ms = 182.0, c.per_row_ms = 0.243,', 'c.fixed_ms = 91.0, c.per_row_ms = 0.092,'),
    ("a scored piece is never under 1,024 rows", 'server/interleave.h', 'c.replay_ms = 0, c.halves = true;', 'c.replay_ms = 0;'),
    # what lay beside a prompt's read
    ("the log takes a silence from the token that ends it", 'server/serve.cpp', '    if (!beside_.v.empty()) beside_.token(f.t_tok, t);\n    if (f.t_tok > 0) f.gap_max = std::max(f.gap_max, 1e3 * (t - f.t_tok));\n    f.t_tok = t;\n', '    if (f.t_tok > 0) f.gap_max = std::max(f.gap_max, 1e3 * (t - f.t_tok));\n    f.t_tok = t;\n    if (!beside_.v.empty()) beside_.token(f.t_tok, t);\n'),
    ("a record of a read without a token stays", 'server/serve.cpp', '    if (il::BesideRead* const b = beside_.of(f.rq.h.req_id)) b->to = now_s();\n', ''),
    ("the line does not wait for a reply without a seat", 'server/serve.cpp', 'il::decodes(f.parked, f.rq.wait.waits()) && f.t_tok > 0 && f.t_tok < to;', 'false && f.t_tok < to;'),
    ("the line comes only between two runs", 'server/serve.cpp', '  bool step_hook(uint64_t& word, bool pausing) {\n    beside_lines();\n', '  bool step_hook(uint64_t& word, bool pausing) {\n'),
    ("a group's read has no parts", 'server/serve.cpp', '      for (const Long* x : g) part_read(x->f.rq.h.req_id);\n', ''),
    ("every window counts as one from kept drafts", 'server/serve.cpp', 'b->kept += kept_starts_ != kept;', '++b->kept;'),
    # a change of the pool's memory for images inside a run
    ("a change rides while a join is under way", 'server/lend_ride.h', 'if (!n.takes || n.joining || !model::lend', 'if (!n.takes || !model::lend'),
    ("the work areas' give-back rides whatever the encoder does", 'server/lend_ride.h', 'return n.grow ? n.covered : n.tenant != model::lend::kTenantWork || !n.encoding;', 'return n.grow ? n.covered : true;'),
    ("a ride that found nothing ends the run's rides", 'server/lend_ride.h', 'if (rides && !named) takes = false;', 'if (!rides || !named) takes = false;'),
    ("a ride that cannot name its requests is asked for at every step", 'server/lend_ride.h', '    if (rides && !named) takes = false;\n', ''),
    ("a change that lands inside a run leaves the reclaim's clock", 'server/serve.cpp', 'ride_.grow, now_s());\n    reclaim_clock();\n', 'ride_.grow, now_s());\n'),
    ("one reply's run never carries a change", 'server/cmd.cpp', '    ride_lend(lend_seen, o.ctl, m, wd);\n    if (i + 1 == launched', '    if (i + 1 == launched'),
    ("a shared run's change behind its last step", 'server/cmd.cpp', '    if (!q.empty() || (any && may_launch())) ride_lend(', '    ride_lend('),
    ("a shared run's change behind the turn's launches", 'server/cmd.cpp', '    if (c.ahead && q.size() == 1 && fits() && may_launch()) launch(false, true);\n    if (g_log_detail)', '    if (c.ahead && q.size() == 1 && fits() && may_launch()) launch(false, true);\n    ride_lend(lend_seen, o.ctl, m, wd);\n    if (g_log_detail)'),
    ("a change beside a step that waits for its lookups", 'server/cmd.cpp', '  if (m.step_waits()) die("lend ride: rank %d: a launched step waits for its tokens", m.rank());\n', ''),
    ("the ranks do not compare what they hold", 'server/cmd.cpp', '  if (const std::string bad = lendride::differs(all, comm::kRanks); !bad.empty()) die("lend ride: rank %d: %s", m.rank(), bad.c_str());\n', ''),
    ("the run's pins are gone after a change", 'server/cmd.cpp', "  m.state_pin(run.used, run.live, run.last);  // the run's own\n", ''),
    ("no step is ever told to wait", 'model/model.cu', 'bool Model::step_waits() const { return d_->late.on; }', 'bool Model::step_waits() const { return false; }'),
    ("a grow rides without the run's bookmarks' room", 'server/serve.cpp', ' * model::lend::kGroupNums + m_.state_bookmark_numbers(run_marks_), {}, 0, 0);', ' * model::lend::kGroupNums, {}, 0, 0);'),
    ("the work areas go back while the encoder works", 'server/serve.cpp', 'n.encoding = m_.vision_busy();', 'n.encoding = false;'),
    ("a change rides beside a join", 'server/serve.cpp', 'n.joining = join_active()', 'n.joining = false'),
    ("a busy answer is settled inside the run", 'server/serve.cpp', 'if (ride_.end(c.tenant, st, now_s())) lend_answer(', 'ride_.end(c.tenant, st, now_s()), lend_answer('),
    ("an answer left to the loop is lost", 'server/serve.cpp', '      return lend_answer(a.tenant, a.status, a.grow, t);\n', '      (void)a;\n'),
    ("a run that carries a prompt's layers takes changes", 'server/serve.cpp', 'ride_.run(drafts, weaving_);', 'ride_.run(drafts, false);'),
    ("what a change evicted stays in the server's list", 'server/serve.cpp', '    ride_over();\n    pass_queued_ = false;', '    pass_queued_ = false;'),
    ("the step behind a change teaches its time", 'server/serve.cpp', '      const double L = clock.step(t_step, tn);\n      if (std::exchange(ride_.rode, false)) clock.skip = true;\n', '      const double L = clock.step(t_step, tn);\n'),
    # the borrowers' limits inside a run
    ("a gather's answer covers what one rank's limit covers", 'server/memlimit.h', 'w = std::min(w, all[r].w), fe = std::min(fe, all[r].fe);', 'w = all[r].w, fe = std::min(fe, all[r].fe);'),
    ("a give-back does not wait for the limit still in force", 'server/memlimit.h', 'if (all[r].hold != ~0ull) hold = std::max(hold, all[r].hold);', 'hold = 0;'),
    ("a down helper still covers", 'server/memlimit.h', '    if (down) w = fe = 0;\n', ''),
    ("a down helper's limit holds groups back", 'server/memlimit.h', '      if (is_down(all[r].w)) {\n', '      if (all[r].hold != ~0ull) hold = std::max(hold, all[r].hold);\n      if (is_down(all[r].w)) {\n'),
    ("the tops of the helper's ranges do not count", 'server/lease.h', '&& s.f + s.e <= fe && ever(s);', '&& s.f + s.e <= fe;'),
    ("... and do not reach the leases", 'server/memlimit.h', 'return {held, w, fe, w_top, fe_top};', 'return {held, w, fe};'),
    ("a grant counts bytes where the limits are whole pages", 'server/lease.h', 'return s.paged() + kept <= all', 'return s.sum() + kept <= all'),
    ("the front-end's part takes a page of the workers'", 'server/memlimit.h', 'r.s = std::min(most, page_up(', 'r.s = std::min(tenant, page_up('),
    ("leases that hold a part block one another", 'server/lease.h', '    if (!o || o == &l) return true;\n', '    if (o || !o) return true;\n'),
    ("an ask over the tops waits for ever", 'server/lease_table.h', '      if (!lent.ever(book_.find(id)->asked)) lease_end(id, Why::OverTop);\n', '      (void)id;\n'),
    ("tenant 2 grows for asks the tops keep waiting", 'server/serve.cpp', 'const lease::Book next = lease_next(media_one_ ? 1 : ~size_t(0));\n    const uint64_t want_g', 'const lease::Book& next = table_.book();\n    const uint64_t want_g'),
    ("the leases' W has no line of its own", 'server/lease.h', '&& s.w <= w && s.f + s.e <= fe && ever(s);', '&& s.f + s.e <= fe && ever(s);'),
    ("the front-end's line does not count", 'server/lease.h', '&& s.w <= w && s.f + s.e <= fe && ever(s);', '&& s.w <= w && ever(s);'),
    ("the front-end's line has room for one ask at a time", 'server/memlimit.h', 'const bool every = want_all < tenant && tenant - want_all >= kPage;', 'const bool every = false;'),
    ("an idle engine's lower waits for the loop's tick", 'server/serve.cpp', '    if (g_limiter && o_.leases) d.lower_at = limits_.lower_at(', '    if (false) d.lower_at = limits_.lower_at('),
    ("a refused front line is waited for", 'server/memlimit_client.h', 'raise_refused_ = raise_refused_ || last == Line::RaiseRefused, ', ''),
    ("a lower waits for the next second", 'server/memlimit.h', '    if (size < target_.first) next_at = std::min(next_at, now);\n', ''),
    ("a lower is not read back", 'server/memlimit.h', 'limits_next_at(now, high, std::max(0, lowers_ - kLowerReads))', 'now + 1.0'),
    ("a lower that does not come is read back 20 times a second", 'server/memlimit.h', 'reads_ += lags, lowers_ += high;', 'reads_ += lags;'),
    ("an ask with no room for the work areas waits for the run's end", 'server/serve.cpp', 'return ask_new_ && (short_media_ || short_work_)', 'return ask_new_ && short_media_'),
    ("a raise waits for the next second", 'server/memlimit.h', '    if (raise_due(held, fits)) next_at = std::min(next_at, now);\n', ''),
    ("a grant counts the groups a give-back is about to take", 'model/tenant.h', 'return ch_.phase == 2 && ch_.id == id ? std::min(g, ch_.target_groups) : g;', 'return g;'),
    ("... in the server", 'server/serve.cpp', 'm_.tenant_staying(model::lend::kTenantMedia) * m_.group_bytes(); }', 'm_.tenant_group_count(model::lend::kTenantMedia) * m_.group_bytes(); }'),
    ("a gather inside a run is not asked for", 'server/lend_pace.h', '(s.limits_due || (s.rides && change_due(s)))', '(s.rides && change_due(s))'),
    ("the limits do not ride", 'server/lend_ride.h', '    return drafts;\n', '    return false;\n'),
    ("the ranks take the gather for a change", 'server/cmd.cpp', '  if (c.op == kCmdLimits) {\n    memlimit::Applied each', '  if (false) {\n    memlimit::Applied each'),
    ("a gather inside a run grants on the last one's answer", 'server/serve.cpp', '    limits_answer(ride_.at, all);\n    lease_settle(ride_.at);\n', '    lease_settle(ride_.at);\n    limits_answer(ride_.at, all);\n'),
    ("the gather's target is older than the leases' news", 'server/serve.cpp', '      lease_book(t);\n      limits_ask(t, c, fe);\n      return', '      limits_ask(t, c, fe);\n      lease_book(t);\n      return'),
    ("an ask with no room waits for the run's end", 'server/serve.cpp', 'st.lease_due = !st.change_active && ask_short();', 'st.lease_due = false;'),
    ("an ask that the loop has not looked at is forgotten", 'server/serve.cpp', 'if (id < 0 || !(short_media_ || short_work_)) ask_new_ = false;', 'ask_new_ = false;'),
    ("an ask is granted only when a note comes", 'server/serve.cpp', '    if (table_.book().waiting() > 0) lease_grant();\n', ''),
    ("the engine asks the helper itself", 'server/memlimit_client.h', '    std::lock_guard<std::mutex> l(mu_);\n    Applied a;\n', '    (void)call(read_line());\n    std::lock_guard<std::mutex> l(mu_);\n    Applied a;\n'),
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
    ("a kept end waits for the others' pass", 'server/serve.cpp', '    if (b == Begin::Began && gather_ && x->r.end >= 0) return answer_kept(*x);\n', ''),
    ("a queued kept end waits for the others' pass", 'server/serve.cpp', '          answer_kept(q);\n          drop_long(&q);\n', '          seat(&q);\n'),
    ("a begun kept end waits for its turn", 'server/interleave.h', '    if (v[(size_t)i].kept) return i;\n', '    (void)i;\n'),
    ("the readers' order does not know a kept end", 'server/serve.cpp', 'q->r.part_ms > 0, reads_nothing(*q)});', 'q->r.part_ms > 0});'),
    ("a kept end waits for a paused pass", 'server/serve.cpp', 'Long& P = taken() && !reads_nothing(Q) ?', 'Long& P = taken() ?'),
    ("an arrival is read before a begun kept end", 'server/serve.cpp', '!return_holds() && !answers && (', '!return_holds() && ('),
    ("a kept end waits where the pass would not take it", 'server/serve.cpp', 'if (!kept && !group_takes(g.sum, c, f)) {', 'if (!group_takes(g.sum, c, f)) {'),
    ("a kept end waits for a join", 'server/serve.cpp', 'const bool joins = L.joining && !answers;', 'const bool joins = L.joining;'),
    ("what is answered before a piece teaches the piece's cost", 'server/serve.cpp', 'const double ms = 1e3 * (now_s() - t0) - others;', 'const double ms = 1e3 * (now_s() - t0);'),
    ("a kept end teaches a piece's cost", 'server/serve.cpp', ' && r.pos > before && r.end < 0 && r.score', ' && r.pos > before && r.score'),
    ("an end kept without its snapshot", 'server/serve.cpp', 'if (keep_end(r, &c, m_.state_info(S->h).snaps)) issue(c);', 'if (keep_end(r, &c, {n})) issue(c);'),
    # W14: a scored prompt read again
    ("a parked scored prompt is scored again, and ends the engine", 'server/serve.cpp', 'r.score = every && !resume;', 'r.score = every;'),
    # W13: short prompts read together
    ("a group's price leaves out what follows its pass", 'server/serve.cpp', 'const double taught = all_on ? 1e3 * (now_s() - t0) : ms;', 'const double taught = ms;'),
    ("a pass without a replay teaches the price of one", 'server/interleave.h', '    if (!replay) return;\n', ''),
    ("every pass counts as one with a replay", 'server/serve.cpp', 'return x.ced; });', 'return true; });'),
    ("follow-ups are priced with a whole replay", 'server/interleave.h', 'const double part = last_rows < kReplay ? ', 'const double part = last_rows < 0 ? '),
    ("a pass of few rows costs nearly nothing", 'server/interleave.h', 'kFewShare = 0.3;', 'kFewShare = 0.0;'),
    ("a group's price is a mean", 'server/interleave.h', 'k = x > k ? std::min(x, kRise * k) : 0.8 * k + 0.2 * x;', 'k = 0.8 * k + 0.2 * x;'),
    ("a group's price stays up", 'server/interleave.h', 'k = x > k ? std::min(x, kRise * k) : 0.8 * k + 0.2 * x;', 'k = x > k ? std::min(x, kRise * k) : k;'),
    ("one stall turns a group's price", 'server/interleave.h', 'k = x > k ? std::min(x, kRise * k) :', 'k = x > k ? x :'),
    ("a whole prompt never meets the others that wait", 'server/serve.cpp', '    read_now(std::move(f), rows);\n', '    begin_whole(std::move(f));\n'),
    ("a group waits for prompts that have not come", 'server/serve.cpp', '!io_.submit_waiting() || !io_.pop(e, 0)', '!io_.pop(e, 20)'),
    ("a request that may not join goes behind the arrivals after it", 'server/serve.cpp', '      ready_.push_front(std::move(f.rq));\n      g.open = false;', '      ready_.push_back(std::move(f.rq));'),
    ("a group beside decoders does not ask what the gap leaves", 'server/serve.cpp', 'group_cost_, group_room(f, g.prompts + 1),', 'group_cost_, INFINITY,'),
    ("a group's room without the time already spent", 'server/serve.cpp', 'decoders_now() + more)), spent_ms());', 'decoders_now() + more)), 0.0);'),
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
    # S3: the SSD, burst and loan wiring
    ("burst_reader_state: a begun reader never waits", 'server/serve.cpp',
     'b.waits = x.begun ? x.r.pending >= 0 && (x.r.room || pull_waits(x)) : il::join_waits(x.joining, x.jw);', 'b.waits = false;'),
    ("burst_reader_state: an unbegun reader can always begin", 'server/serve.cpp', 'b.can_begin = beside && !x.start_waited && il::begin_fits(', 'b.can_begin = true; if (0) il::begin_fits('),
    ("the run decides the burst again (the spin and the 1.5 s freeze)", 'server/serve.cpp', 'const bool burst_now = burst_held_;', 'const bool burst_now = il_.burst_gap == 2 && burst_on();'),
    ("the pass holds members without asking the readers", 'server/serve.cpp', 'burst_held_ = il_.burst_gap == 2 && il::hold_members(burst_on(), s);', 'burst_held_ = il_.burst_gap == 2 && burst_on();'),
    ("the row set's use is not recorded (came_free never fires)", 'server/serve.cpp', '    loan_used_ = loan_used_ || r.rows_set == 1;\n', ''),
    ("a fork asked again loses its base", 'server/serve.cpp', 'rq.h.base_session_id = imgroom::base_after(answer, base_was, rq.h.base_session_id);', ''),
    ("the limits' raise goes out with a stale target", 'server/serve.cpp',
     'lease_goals(t);  // the target counts the groups tenant 2 holds now', ''),
    ("the read-back back-off never counts its reads (20 Hz)", 'server/memlimit.h', 'reads_ += lags, ', ''),
    ("the read-back back-off is not asked", 'server/memlimit.h', 'std::min(limits_next_at(now, lags, reads_), ', 'std::min(now + 1.0, '),
    ("the loop sleeps 250 ms again whatever the store's steps", 'server/serve.cpp', 'rot_.empty() ? idle_ms(250) : 0', 'rot_.empty() ? 250 : 0'),
    ("the idle wait sleeps 50 ms again", 'server/serve.cpp', 'io_.pop(e, idle_ms(50))', 'io_.pop(e, 50)'),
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
    ("a start's disk tier refuses on plans that differ", 'model/start_cut.h', "    r.freed = o.sessions().size();\n    o.forget();\n    o.log(\"rank %d: kept sessions: %zu conversations of this rank's own store were freed with them (the server frees only what rank 0 lists)\\n\", rank, r.freed);\n    r.forgot = true;\n    return r;\n  }\n  if (d.shrink_to) {", "    refuse_start(\"plans differ\");\n  }\n  if (d.shrink_to) {"),
    ("after the cut a rank that differs still hands the server its kept conversations", 'model/start_cut.h', "      o.forget();\n      o.log(", "      o.log("),
    ("only rank 0's word counts after the cut", 'model/start_cut.h', "const bool all_good = goods[0] && goods[1] && goods[2] && goods[3];", "const bool all_good = goods[0];"),
    ("plans that differ in which conversations (not how many) go through", 'model/start_cut.h', " && votes[i][1] == votes[0][1];", ";"),
    ("a growth follows a cut", 'model/start_cut.h', "if (d.grow_to && !d.shrink_to) {", "if (d.grow_to) {"),
    ("a cut's drops reach the server after it listed the kept conversations", 'model/start_cut.h', "if (same) o.drain();", "(void)same;"),
    ("the second vote after the cut is gone", 'server/main.cpp', 'comm::kCallMain0 + 9', 'comm::kCallMain0 + 7'),
    ("a reused tier under 1 GiB is not opened", 'server/main.cpp', 'model::startrule::tier_opens(decision)', 'decision.bytes >= model::startrule::kMinTier'),
    ("a size chosen alone is not sent when the loop is idle", 'server/serve.cpp', "if ((!ssd_pending_ && !ssd_chosen_) ||", "if (!ssd_pending_ ||"),
    ("the size that waited is compared exactly with the tier's size", 'server/serve.cpp', "if (pend && lendpace::ssd_in_force(pend, cap)) chosen = pend", "if (pend && lendpace::ssd_tier_bytes(pend) == cap) chosen = pend"),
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
    ("the shared expert is not asked ahead", 'model/model.cu', 'dsk::l2pf_shared({m.sh_w1, m.sh_s1, m.sh_w3, m.sh_s3}, {nw, ns, nw, ns}, R, sc);', ';'),
    ("its scales' size is taken for its weights'", 'model/model.cu', '{nw, ns, nw, ns}, R, sc);', '{ns, ns, ns, ns}, R, sc);'),
    ("it is asked when window 4 is skipped", 'model/model.cu', ' && !(R >= k.lo && R <= k.hi && (k.wins & 16))) {', ') {'),
    # a queued fork restarts where it parts from the prompt being read
    ("a fork's restart point may be odd", 'server/interleave.h', 'const int at = std::min(shared, n - resend::kReplay) & ~1;', 'const int at = std::min(shared, n - resend::kReplay);'),
    ("a fork's restart point leaves nothing to replay", 'server/interleave.h', 'const int at = std::min(shared, n - resend::kReplay) & ~1;', 'const int at = shared & ~1;'),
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
            rebuilt = includes[j] and (f.endswith('.h') or '../' + os.path.basename(f) in includes[j])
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
