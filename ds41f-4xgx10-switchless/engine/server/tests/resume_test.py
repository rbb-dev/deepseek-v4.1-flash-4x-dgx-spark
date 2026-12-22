#!/usr/bin/env python3
"""Resumes: more sessions decode than a run holds, taking turns. Two rows; through rank 0's socket.

Turns row (the default): --sessions N decode together beside --slots 2 and a small pool (--pool-tokens small, --disk-gib 0).
Checks that every session's response equals the same session decoding alone (greedy). A paused request keeps its line (a
newcomer never takes it) and the store never evicts a conversation a line holds, so these resumes go on from their own lines and
read nothing again.

  resume_test.py --socket S --tokens T.npy [--ctx 40000] [--new 400] [--sessions 3] [--stride 50000]      exit 0 when every response is bit-equal

--want-no-reads (with --log-cmd) judges that claim from rank 0's log: each request's end line says `resumes 0.0 ms` and the log gained
no `resumes in pieces` line. The context is under the window, so only a crossing or a park return makes a resume read it again
(docs/interleave.md); a request back from a park is not judged. Void (exit 2): an end line missing after 10 s; no request took turns. RED: -DPICO_OLD_RULES (pick_slot takes a
paused request's slot; recorded on the older rules: night2-1119, night3-1120, `resumes 21.6 / 22.4 ms`).

  resume_test.py --socket S --tokens T.npy --want-no-reads --log-cmd 'cat RANK0_LOG'

Pressed pool (--late 1 --want-pool-wait; engine --slots 3 and a --pool-tokens that holds two sessions, not three): the last session is
submitted at session 0's first token and finds no room (log: `req N waits for a slot:`); no paused flight may lose its line to it.
Void when it never waited: the pool did not press.

Reader row (the pressed pool with turns): a request waits for a slot only at its admission, and only while begun requests hold the pool;
requests take turns only when a begun READER's pieces pause the decoders (the gap rule), never because more decode than --slots. So the
row needs a long reader and a late request that comes after the reader has begun: --reader K gives session K a prompt of --reader-ctx
tokens (a reply of --reader-new) and --late-after-progress K sends the late sessions at session K's first PROGRESS frame (its first
piece is read: it holds its line) instead of session 0's first token. Numbers (engine/server/tests/path_proof.py, the engine's own
arithmetic; resume_test_selftest.py checks them): --pool-tokens 229000 = 70 numbers (69 takeable). Two decoders of 20,000 + 2,000 hold 14
each: a line of 10 and the two bookmarks of their prompt's end, 2 each. The reader of 120,000 + 100 finds 41 and takes 40; the late
request of 10 finds 1 and waits for the pool with a fourth line free, until a decoder's end gives 14 back. No window bookmarks
(--snap-every 1048576): at 4,096 each decoder would hold 8 numbers more and the reader would never begin beside them. The reader's
read (~11 s) pauses the decoders; --interleave-gap-ms 1500 makes each silence about 1 s (a piece is at most 8,192 rows), over the 0.5 s cut.

  engine: MAXCTX=131072 --slots 4 --big-slots 0 --snap-every 1048576 --pool-tokens 229000 --interleave-gap-ms 1500 --setenv DSGB10_LOG_DETAIL=1
  resume_test.py --socket S --tokens T.npy --ctx 20000 --new 2000 --sessions 4 --reader 2 --reader-ctx 120000 --reader-new 100 --late 1 \\
      --late-after-progress 2 --want-no-reads --want-pool-wait --log-cmd 'cat RANK0_LOG'

Crossing row (the brief-reader resume, judged after another flight of its pass): a resume reads its context again only after its
reply crosses its window (the whole conversation, read again at the next factor) or after a park on the SSD; the crossing is the one
that happens on demand. The lead session (--lead-ctx, from the tokens' start, factor 16) is read alone; at its first token the other
session is submitted: --sessions 2, its prompt --ctx 1048832 tokens (at least 1,048,576: factor 32 from its start). The lead's reply
crosses to factor 32 at 1,048,576 - --lead-ctx tokens; the row needs the other session decoding by then (its ~1M prompt is read in
pieces beside the lead first), so --lead-ctx leaves room for that read. What run() does with it then (serve.cpp run()):
  - the run in which the lead crosses is the lead's alone: its rows are factor 16, the other's 32 (a step's rows share one factor),
    so the other was set aside to the front of the turns and the lead goes back behind it (the turn rule: it has just had a token);
  - the next pass: order_by_gap puts the other first (longest without a token); lead_other_factor (the last run's factor 16) leads
    with the first flight of another factor, the other again; the pass takes the other (factor 32, its line: live), then the lead
    (factor 32 now, no session at it: a resume), with the turns empty. The resume is judged last in its pass, beside one decoder
    the pass already took (il::decoders_beside), none in the turns.
With --interleave-whole-rows at or above the crossing's rows, the gap rule reads that resume in pieces as a brief reader: rank 0's
log gains "resumes in pieces: R rows to read again, judged beside D decoders (K of them taken this pass)" with R <= --whole-rows.
Judged: at least --want-pieces such lines, at least --want-taken of them with K >= 1 (0: not judged), at least one "crosses from
factor" line during the run, and every session ends with its whole reply (length or stop). Together-vs-alone is not judged in this
row (sessions decoded in a batch differ from their runs alone in the last bits). Void (exit 2): no crossing line; the other session's
first token after the lead's reply reached the crossing (its resume was judged with nobody decoding); lines of the brief reader with
no K >= 1 (the resume was judged first in its pass).

  engine: --max-ctx 2097152 --interleave-whole-rows 2097152 --slots 3 --log RANK0_LOG
  resume_test.py --socket S --tokens T.npy --lead-ctx 1040384 --lead-new 9000 --ctx 1048832 --new 12000 --sessions 2 --stride 0 \\
      --whole-rows 2097152 --want-pieces 1 --want-taken 1 --log-cmd 'cat RANK0_LOG'

RED: the same build with -DPICO_DECODERS_V1 (the turns only: the resume judged last in its pass is judged as if nobody decoded and
read whole: 0 lines, exit 1), or -DPICO_OLD_RULES (before the gap rule a resume of at most --interleave-whole-rows rows is read whole:
0 lines, exit 1), or the engine started with --no-interleave (0 lines). The same row with the default --interleave-whole-rows prints
the line with R over --whole-rows (a long prompt's resume, not a brief reader): exit 1, as it must be. The tokens file holds at least
--stride + --ctx and --lead-ctx tokens.
"""
import argparse
import re
import shlex
import struct
import subprocess
import sys
import time

from serve_test import DONE, PROGRESS, REASONS, TOKENS, Engine, load_npy_i32

SLICES = re.compile(r'; (\d+) slices, paused ([0-9.]+) s, resumes ([0-9.]+) ms')  # the end line's turns part (serve.cpp, printed when a request took turns)
GAP = re.compile(r'; longest gap ([0-9.]+) s')  # the end line's longest time without a token (the engine's own clock)
PIECES = re.compile(r'resumes in pieces: (\d+) rows(?: to read again, judged beside (\d+) decoders \((\d+) of them taken this pass\))?')
WINDOW_16 = 1048576  # the window of factor 16: the lead's reply crosses when its prompt and reply reach it


class LateTrigger:
    """When the late sessions are sent. With `after` (--late-after-progress): at session `after`'s first PROGRESS frame, which a request sends
    after each piece it reads, so it has begun and holds its line; if its first token comes with no PROGRESS seen, then. Without: at session
    0's first token. Each method answers why the late sessions go now ('progress', 'token'), once, else None."""

    def __init__(self, late, after=-1):
        self.late, self.after, self.sent = late, after, False

    def _go(self, why):
        if not self.late or self.sent:
            return None
        self.sent = True
        return why

    def tokens(self, i):
        return self._go('token') if i == max(0, self.after) else None

    def progress(self, i):
        return self._go('progress') if self.after >= 0 and i == self.after else None


def layout(a):
    """(start, ctx, new) of each session: its prompt is the tokens' [start, start + ctx). The crossing row's lead and the reader are the longer ones."""
    rows = [(i * a.stride, a.ctx, a.new) for i in range(a.sessions)]
    if a.lead_ctx > 0:
        rows[0] = (0, a.lead_ctx, a.lead_new)
    if a.reader >= 0:
        rows[a.reader] = (a.reader * a.stride, a.reader_ctx, a.reader_new)
    return rows


def pauses(ts):
    """the gaps in a session's token times that are pauses: over 0.5 s and 10 times the median gap"""
    gaps = [b - x for x, b in zip(ts, ts[1:])]
    if not gaps:
        return []
    cut = max(0.5, 10 * sorted(gaps)[len(gaps) // 2])
    return [(x, b) for x, b in zip(ts, ts[1:]) if b - x > cut]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--ctx', type=int, default=40000)
    ap.add_argument('--new', type=int, default=400)
    ap.add_argument('--sessions', type=int, default=3, help='sessions decoding together (the crossing row: the lead and the others)')
    ap.add_argument('--stride', type=int, default=50000, help='where each session\'s prompt starts in the tokens, apart')
    ap.add_argument('--lead-ctx', type=int, default=0, help='the crossing row: the lead session\'s prompt (0: the turns row)')
    ap.add_argument('--lead-new', type=int, default=600, help='the crossing row: the lead\'s reply (past its window)')
    ap.add_argument('--whole-rows', type=int, default=0, help='count only "resumes in pieces" lines of at most these rows '
                    '(the engine\'s --interleave-whole-rows: the brief readers); 0: every line')
    ap.add_argument('--log-cmd', default='', help="a command printing rank 0's log (for --want-pieces)")
    ap.add_argument('--want-pieces', type=int, default=0, help='"resumes in pieces" lines the run must add to the log (0: not judged)')
    ap.add_argument('--want-taken', type=int, default=0, help='the crossing row: of those lines, at least this many judged after another '
                    'flight of their pass (0: not judged)')
    ap.add_argument('--want-no-reads', action='store_true', help='the turns row: judge from the log (--log-cmd) that no request read its context again')
    ap.add_argument('--late', type=int, default=0, help='the turns row: the last N sessions are submitted at session 0\'s first token')
    ap.add_argument('--want-pool-wait', action='store_true', help='with --want-no-reads: void unless a request waited for a slot (the pool pressed)')
    ap.add_argument('--reader', type=int, default=-1, help='the reader row: session K\'s prompt is --reader-ctx tokens and its reply --reader-new (-1: none)')
    ap.add_argument('--reader-ctx', type=int, default=120000, help='the reader row: the reader\'s prompt (long: read in pieces beside the decoders)')
    ap.add_argument('--reader-new', type=int, default=100, help='the reader row: the reader\'s reply (short: its line is soon free)')
    ap.add_argument('--late-after-progress', type=int, default=-1, help='the reader row: the late sessions are submitted at session K\'s first PROGRESS '
                    'frame, not at session 0\'s first token (-1: the latter)')
    a = ap.parse_args(argv)
    if (a.want_no_reads or a.want_pool_wait) and (not a.log_cmd or a.lead_ctx > 0 or not a.want_no_reads):
        raise SystemExit('resume_test: --want-no-reads (and --want-pool-wait with it) judge the turns row from the log: they need --log-cmd and no --lead-ctx')
    if a.late and (a.lead_ctx > 0 or not 0 < a.late < a.sessions):
        raise SystemExit('resume_test: --late is for the turns row, 0 < N < --sessions')
    early = a.sessions - a.late
    if a.reader >= 0 and (a.lead_ctx > 0 or not 0 <= a.reader < early or a.reader_ctx < 1 or a.reader_new < 1):
        raise SystemExit('resume_test: --reader K is for the turns row: one of the sessions sent at the start (0 <= K < --sessions - --late), with --reader-ctx and --reader-new at least 1')
    if a.late_after_progress >= 0 and (not a.late or a.late_after_progress >= early):
        raise SystemExit('resume_test: --late-after-progress K needs --late, and K one of the sessions sent at the start (0 <= K < --sessions - --late)')
    return a


def main(argv=None):
    a = parse_args(argv)

    def log_counts():
        if not a.log_cmd:
            return None
        text = subprocess.run(shlex.split(a.log_cmd), capture_output=True, text=True).stdout
        lines = [(int(m.group(1)), int(m.group(3) or 0)) for m in PIECES.finditer(text)]
        brief = [k for r, k in lines if not a.whole_rows or r <= a.whole_rows]
        return len(brief), len(lines), text.count('crosses from factor'), sum(1 for k in brief if k >= 1)
    c0 = log_counts()
    log0 = subprocess.run(shlex.split(a.log_cmd), capture_output=True, text=True).stdout if a.want_no_reads else ''
    T = list(load_npy_i32(a.tokens))
    e = Engine(a.socket)
    S = 0x7265736d00000000 | (int(time.time() * 1000) & 0xffffffff) << 8
    N = a.sessions
    lead = a.lead_ctx > 0
    if lead and N < 2:
        raise SystemExit('resume_test: the crossing row needs the lead and at least one other session (--sessions 2 or more)')
    lay = layout(a)
    need = max(start + ctx for start, ctx, _ in lay)
    if need > len(T):
        raise SystemExit('resume_test: the prompts need %d tokens; the file has %d' % (need, len(T)))
    prompts = [T[start:start + ctx] for start, ctx, _ in lay]
    news = [new for _, _, new in lay]
    alone = None if lead else [e.run(S + 10 + i, p, max_new=news[i], n_top=2, keep=False, stop=()) for i, p in enumerate(prompts)]
    reqs = {}

    def submit(i):
        reqs[e.submit(S + 1 + i, prompts[i], max_new=news[i], n_top=2, keep=False, stop=())[0]] = i
    t_run = time.time()
    for i in ([0] if lead else range(N - a.late)):
        submit(i)
    trig = LateTrigger(a.late, a.late_after_progress)
    out = {i: {'ids': [], 'lp': [], 'top': [], 'reason': None, 'first': None, 'times': []} for i in range(N)}
    late_at = None  # when the late sessions were submitted

    def send_late(why):  # the late sessions arrive beside the decoders (and the reader)
        nonlocal late_at
        late_at = time.time()
        for i in range(N - a.late, N):
            submit(i)
        print('late: session(s) %s submitted %.1f s after the start: %s' % (
            ', '.join(str(i) for i in range(N - a.late, N)), late_at - t_run, why))
    crossing_at = None  # the crossing row: when the lead's reply reached its window (its next token goes on at factor 32)
    done = set()
    while len(done) < N:
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            o = out[reqs[r]]
            if o['first'] is None:
                o['first'] = time.time()
            o['times'].append(time.time())
            o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
            if lead and reqs[r] == 0 and crossing_at is None and a.lead_ctx + len(o['ids']) >= WINDOW_16:
                crossing_at = time.time()
            off = 16 + 4 * n
            if fl & 1:
                o['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
                off += 4 * n
            if fl & 2:
                pairs = struct.unpack('<' + 'If' * (n * 2), p[off:off + 16 * n])
                for i in range(n):
                    o['top'].append(list(zip(pairs[4 * i::2][:2], pairs[4 * i + 1::2][:2])))
            if lead and len(reqs) == 1:  # the lead's first token: the others join it and decode beside it
                for i in range(1, N):
                    submit(i)
            if trig.tokens(reqs[r]):  # session 0's first token (or, with --late-after-progress, its session's first token with no PROGRESS before it)
                send_late('session %d\'s first token%s' % (reqs[r], ' (no PROGRESS frame came before it: the reader was not read in pieces)' if a.late_after_progress >= 0 else ''))
        elif t == PROGRESS:
            r, did, total = struct.unpack('<QII', p[:16])
            if r in reqs and trig.progress(reqs[r]):  # the reader's first piece is read: it has begun and holds its line
                send_late('session %d\'s first PROGRESS frame (%d of %d rows)' % (reqs[r], did, total))
        elif t == DONE:
            r, reason = struct.unpack('<QI', p[:12])
            done.add(r)
            out[reqs[r]]['reason'] = REASONS[reason]
            print('session %d: %s, %d tokens' % (reqs[r], REASONS[reason], len(out[reqs[r]]['ids'])))
        else:
            raise RuntimeError('frame %#x' % t)
    ok = True
    for i in range(N):
        if lead:
            whole = out[i]['reason'] in ('length', 'stop') and (out[i]['reason'] == 'stop' or len(out[i]['ids']) == news[i])
            print('session %d: %s, %d of %d tokens' % (i, 'WHOLE REPLY' if whole else 'CUT SHORT', len(out[i]['ids']), news[i]))
            ok = ok and whole
            continue
        eq = out[i]['ids'] == alone[i]['ids'] and out[i]['lp'] == alone[i]['lp'] and out[i]['top'] == alone[i]['top']
        n = 0
        while n < min(len(out[i]['ids']), len(alone[i]['ids'])) and out[i]['ids'][n] == alone[i]['ids'][n]:
            n += 1
        print('session %d together vs alone: %s (tokens equal %d/%d)' % (i, 'BIT-EQUAL' if eq else 'DIFFER', n, len(alone[i]['ids'])))
        ok = ok and eq
    if not ok and not lead:  # a DIFFER is the verdict, before any VOID
        print('resume_test: FAIL')
        sys.exit(1)
    if a.late and late_at is not None:  # the run's timeline, so that a VOID can be read: when each session first spoke, its longest silence and when
        def silence(ts):
            g = max(((b - x, x) for x, b in zip(ts, ts[1:])), default=None)
            return 'none' if g is None else '%.1f s (at %.1f s)' % (g[0], g[1] - t_run)
        print('timeline (s after the start): %s' % '; '.join('session %d first token %s, longest silence %s' % (
            i, 'none' if out[i]['first'] is None else '%.1f s' % (out[i]['first'] - t_run), silence(out[i]['times'])) for i in range(N)))
    if a.want_pieces or lead:
        c1 = log_counts()
        if c0 is None or c1 is None:
            print('resume_test: VOID (no --log-cmd: the log is the only witness of a resume read in pieces)')
            sys.exit(2)
        got, every, crossed, taken = c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]
        print('"resumes in pieces" lines during the run: %d of at most %s rows, %d in all (want at least %d), %d judged after another flight '
              'of their pass (want at least %d); crossings %d' % (got, a.whole_rows or 'any', every, a.want_pieces, taken, a.want_taken, crossed))
        if lead and crossed < 1:
            print('resume_test: VOID (the lead did not cross its window: --max-ctx past 1,048,576, and --lead-ctx within --lead-new of it)')
            sys.exit(2)
        if a.want_taken:
            others = [out[i]['first'] for i in range(1, N)]
            if crossing_at is None or any(t is None or t > crossing_at for t in others):
                print('resume_test: VOID (another session was not decoding when the lead crossed: a larger --lead-new and a smaller --lead-ctx '
                      'leave its prompt the time to be read)')
                sys.exit(2)
            if got >= a.want_pieces and taken < a.want_taken:
                print('resume_test: VOID (the resume was judged first in its pass, not after another flight: see the row\'s premise)')
                sys.exit(2)
        ok = ok and got >= a.want_pieces
    if a.want_no_reads:
        def read_ends():  # the log since the start; each request's last end line (None: it has no turns part; False: no line)
            text = subprocess.run(shlex.split(a.log_cmd), capture_output=True, text=True).stdout
            if len(text) < len(log0):
                print('resume_test: VOID (the log is shorter than at the start)')
                sys.exit(2)
            new = text[len(log0):]
            lines = new.splitlines()
            ends, last = {}, {}
            for rid in reqs:
                mine = [ln for ln in lines if ln.startswith('serve: req %d session ' % rid)]
                ends[rid] = SLICES.search(mine[-1]) if mine else False
                last[rid] = mine[-1] if mine else ''
            return new, ends, last
        deadline = time.time() + 10  # the end line follows its DONE (the state operations come between)
        new, ends, last = read_ends()
        while any(m is False for m in ends.values()) and time.time() < deadline:
            time.sleep(0.5)
            new, ends, last = read_ends()
        missing = [rid for rid, m in ends.items() if m is False]
        if missing:
            print('resume_test: VOID (no end line in the log for req %s after 10 s: --log-cmd must print rank 0\'s log of this run)' % ', '.join(str(r) for r in missing))
            sys.exit(2)
        turned = [rid for rid, m in ends.items() if m and (int(m.group(1)) > 1 or float(m.group(2)) >= 0.005)]
        parked = [rid for rid in reqs if re.search(r'^serve: req %d goes on from the SSD' % rid, new, re.M)]  # a park return reads: not judged
        reads = {rid: float(m.group(3)) for rid, m in ends.items() if m and float(m.group(3)) > 0 and rid not in parked}
        pieces = len(PIECES.findall(new))
        waited = [rid for rid, i in reqs.items() if (not a.late or i >= N - a.late) and re.search(r'^serve: req %d waits for a slot:' % rid, new, re.M)]  # with --late: the late ones
        print('no read again: %d of %d requests took turns, %d waited for a slot, %d came back from a park; end lines with resumes above 0.0 ms: %s; '
              '"resumes in pieces" lines: %d' % (len(turned), len(reqs), len(waited), len(parked), ', '.join('req %d %.1f ms' % kv for kv in sorted(reads.items())) or 'none', pieces))
        if a.late:  # the engine's own longest time without a token, a request each: the check of the timeline above
            print('longest gap by the engine: %s' % (', '.join('session %d %s s' % (reqs[rid], g.group(1)) for rid, ln in sorted(last.items()) for g in [GAP.search(ln)] if g) or 'not in the end lines'))
        if not turned:
            print('resume_test: VOID (no request took turns: more sessions than --slots, and a --new long enough, decide something)')
            sys.exit(2)
        if a.want_pool_wait and not waited:
            print('resume_test: VOID (no late request waited for a slot: the pool did not press; lower --pool-tokens)')
            sys.exit(2)
        ok = ok and not reads and pieces == 0
        if ok and a.want_pool_wait:  # a read again is a FAIL whatever the overlap; a PASS needs a pause (a gap in a session's tokens) inside a late session's wait
            late = [i for i in range(N - a.late, N) if late_at is not None and out[i]['first'] is not None]
            over = [(i, j) for i in late for j in range(N - a.late)
                    if any(x < out[i]['first'] and b > late_at for x, b in pauses(out[j]['times']))]
            print('pool wait: %s; a paused session during a late session\'s wait: %s' % (
                '; '.join(m.group(0) for m in re.finditer(r'free and unreserved, -?\d+ more can be given back.*?of \d+ numbers in the pool', new)) or 'no numbers',
                ', '.join('session %d paused while %d waited' % (j, i) for i, j in over) or 'none'))
            if not over:
                print('resume_test: VOID (no session was paused while a late one waited: the old rules\' line theft is not exercised)')
                sys.exit(2)
    print('resume_test: %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
