#!/usr/bin/env python3
"""Host self-test of resume_test.py's reader row (no GPU, no sockets): its arguments, the late session's trigger, and the whole verdict
against a fake rank 0 that plays frames from a script on a fake clock.
  args      --reader K, --reader-ctx, --reader-new, --late-after-progress K: defaults, and what is refused
  layout    each session's (start, ctx, new): the reader's prompt is longer, the crossing row's lead is unchanged
  trigger   the late sessions go at the named session's first PROGRESS frame; never at another session's PROGRESS or first token;
            the old trigger (session 0's first token) stays when the option is not given; a reader that sends no PROGRESS ends the wait
            at its first token instead of hanging the run
  numbers   the window row's arithmetic from the engine's own functions (path_proof.py), the decoders' bookmarks counted
  verdict   PASS needs a wait AND a pause of an early session inside it; each missing one is VOID (exit 2); a read again fails
"""
import contextlib
import io
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_proof as pp  # noqa: E402
import resume_test as rt  # noqa: E402
import serve_test as st  # noqa: E402

fails = 0
BASE = ['--socket', 'x', '--tokens', 'y']
# the window row's arguments (docs of resume_test.py, the reader row)
WINDOW = BASE + ['--ctx', '20000', '--new', '2000', '--sessions', '4', '--reader', '2', '--reader-ctx', '120000', '--reader-new', '100',
                 '--late', '1', '--late-after-progress', '2', '--want-no-reads', '--want-pool-wait', '--log-cmd', 'cat log']


def report(case, ok, what):
    global fails
    print('%s %s: %s' % ('PASS' if ok else 'FAIL', case, what))
    fails += not ok


def refused(argv):
    """the message of the SystemExit the arguments raise (None: they were taken)"""
    try:
        rt.parse_args(argv)
    except SystemExit as x:
        return str(x.code) if x.code not in (None, 0) else 'exit %s' % x.code
    return None


def case_args():
    a = rt.parse_args(BASE)
    report('args', (a.reader, a.late_after_progress, a.reader_ctx, a.reader_new) == (-1, -1, 120000, 100),
           'defaults: no reader, no progress trigger, reader 120000 + 100 (%s)' % ((a.reader, a.late_after_progress, a.reader_ctx, a.reader_new),))
    a = rt.parse_args(WINDOW)
    report('args', (a.reader, a.late_after_progress, a.late, a.sessions) == (2, 2, 1, 4), 'the window row\'s arguments are taken')
    cases = [('a reader among the late sessions', ['--sessions', '4', '--late', '1', '--reader', '3']),
             ('a reader past the sessions', ['--sessions', '4', '--reader', '4']),
             ('a reader with the crossing row', ['--sessions', '2', '--lead-ctx', '1000', '--reader', '1']),
             ('--late-after-progress without --late', ['--sessions', '4', '--late-after-progress', '2']),
             ('--late-after-progress on a late session', ['--sessions', '4', '--late', '1', '--late-after-progress', '3']),
             ('--late-after-progress past the sessions', ['--sessions', '4', '--late', '1', '--late-after-progress', '7']),
             ('an empty reader', ['--sessions', '4', '--reader', '2', '--reader-ctx', '0']),
             ('a reader with no reply', ['--sessions', '4', '--reader', '2', '--reader-new', '0'])]
    for what, extra in cases:
        m = refused(BASE + extra)
        report('args', m is not None and 'resume_test' in m, '%s is refused (%s)' % (what, (m or 'taken')[:70]))


def case_layout():
    lay = rt.layout(rt.parse_args(WINDOW))
    report('layout', lay == [(0, 20000, 2000), (50000, 20000, 2000), (100000, 120000, 100), (150000, 20000, 2000)],
           'window row: S0 and S1 decode 20,000 + 2,000, S2 reads 120,000 + 100, S3 is late like S0 (%s)' % lay)
    report('layout', max(s + c for s, c, _ in lay) == 220000, 'the tokens needed: %d (synth400k has 400,000)' % max(s + c for s, c, _ in lay))
    lay = rt.layout(rt.parse_args(BASE + ['--lead-ctx', '1040384', '--lead-new', '9000', '--ctx', '1048832', '--new', '12000', '--sessions', '2',
                                          '--stride', '0']))
    report('layout', lay == [(0, 1040384, 9000), (0, 1048832, 12000)], 'the crossing row is as it was (%s)' % lay)
    lay = rt.layout(rt.parse_args(BASE))
    report('layout', lay == [(0, 40000, 400), (50000, 40000, 400), (100000, 40000, 400)], 'the turns row is as it was (%s)' % lay)


def case_trigger():
    t = rt.LateTrigger(1, 2)
    got = [t.tokens(0), t.progress(0), t.progress(1), t.progress(2), t.progress(2), t.tokens(2)]
    report('trigger', got == [None, None, None, 'progress', None, None], 'after 2: only session 2\'s first PROGRESS sends it, once (%s)' % got)
    t = rt.LateTrigger(1, 2)
    got = [t.tokens(0), t.tokens(1), t.tokens(2), t.progress(2)]
    report('trigger', got == [None, None, 'token', None], 'after 2, no PROGRESS came: its first token sends it, once (%s)' % got)
    t = rt.LateTrigger(1, -1)
    got = [t.progress(0), t.progress(2), t.tokens(1), t.tokens(0), t.tokens(0)]
    report('trigger', got == [None, None, None, 'token', None], 'no option: session 0\'s first token, as before (%s)' % got)
    t = rt.LateTrigger(0, 2)
    report('trigger', [t.progress(2), t.tokens(0)] == [None, None], 'no late session: nothing is sent')


def case_numbers():
    a = rt.parse_args(WINDOW)
    pool = pp.pool_numbers(229000)
    line = [pp.reservation(c + min(n, 131072)) for _, c, n in rt.layout(a)]
    marks = 2 * 2  # a decoder's two bookmarks at its prompt's end, two numbers each; none at the windows (--snap-every 1048576)
    report('numbers', pool == 70 and line == [10, 10, 40, 10], 'pool %d numbers, lines %s' % (pool, line))
    for usable in (pool - 1, pool):  # number 0 is the guard (chunks.h); the log may count it
        free = usable - 2 * (10 + marks)
        report('numbers', free >= line[2], 'of %d: the reader finds %d beside two decoders and their bookmarks, and takes %d' % (usable, free, line[2]))
        report('numbers', free - line[2] < line[3] <= free - line[2] + 10 + marks, 'the late one finds %d of its %d; a decoder\'s end gives it %d' % (
            free - line[2], line[3], free - line[2] + 10 + marks))
    windows = len(pp.snaps_kept(22000, 4096)) * 2
    report('numbers', pp.pool_numbers(206000) - 1 - 2 * (10 + marks + windows) < line[2], 'control: with window bookmarks every 4,096 and 206,000 tokens the reader finds %d of its %d' % (
        pp.pool_numbers(206000) - 1 - 2 * (10 + marks + windows), line[2]))
    report('numbers', pp.reservation(131072) <= pool, 'the pool holds one whole line (%d <= %d)' % (pp.reservation(131072), pool))


# ---- the fake rank 0 --------------------------------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 5000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def reply(i, n):
    ids = [1000 * (i + 1) + j for j in range(n)]
    lp = [-0.25 * (j % 7 + 1) for j in range(n)]
    top = [[(ids[j], lp[j]), (ids[j] + 1, lp[j] - 1.0)] for j in range(n)]
    return dict(ids=ids, lp=lp, top=top)


class Fake:
    """Engine(path) as main() uses it. submit() notes the time; run() answers each session's reply alone; frame() plays the script (t, kind,
    session index, a, b) on the clock; a late session's events may come only after its submit."""

    def __init__(self, clock, script, news, log_path, wait_line, end_lines):
        self.clock, self.script, self.news, self.log = clock, list(script), news, log_path
        self.wait_line, self.end_lines, self.waiter = wait_line, end_lines, len(news) - 1  # the session whose submit the wait line names
        self.next_id, self.t0, self.rid_of, self.idx_of = 1, None, {}, {}
        self.sent = []  # (index, time since the start, events played)
        self.played = 0
        self.sent_tok = {}

    def idx(self, session, base):
        return (session & 0xff) - base

    def run(self, session, prompt, max_new=0, **kw):
        return reply(self.idx(session, 10), max_new)

    def submit(self, session, prompt, max_new=0, **kw):
        i = self.idx(session, 1)
        if self.t0 is None:
            self.t0 = self.clock.t
        rid = self.next_id
        self.next_id += 1
        self.rid_of[i], self.idx_of[rid] = rid, i
        self.sent.append((i, round(self.clock.t - self.t0, 3), self.played))
        if i == self.waiter and self.wait_line:
            self.append(self.wait_line % rid)
        return rid, kw.get('n_top', 0)

    def append(self, line):
        with open(self.log, 'a') as f:
            f.write(line + '\n')

    def frame(self):
        t, kind, i, x, y = self.script.pop(0)
        assert i in self.rid_of, 'script event %s for session %d before its submit' % (kind, i)
        self.clock.t = self.t0 + t
        self.played += 1
        rid = self.rid_of[i]
        if kind == 'progress':
            return st.PROGRESS, struct.pack('<QII', rid, x, y)
        if kind == 'tokens':
            j = self.sent_tok.get(i, 0)
            self.sent_tok[i] = j + 1
            r = reply(i, self.news[i])
            p = struct.pack('<QII', rid, 1, 3) + struct.pack('<I', r['ids'][j]) + struct.pack('<f', r['lp'][j])
            return st.TOKENS, p + struct.pack('<IfIf', r['top'][j][0][0], r['top'][j][0][1], r['top'][j][1][0], r['top'][j][1][1])
        self.append(self.end_lines[i] % rid)
        return st.DONE, struct.pack('<QI', rid, 1) + bytes(20)


def stream(i, times):
    return [(t, 'tokens', i, 0, 0) for t in times]


def script_5th(pause=True):
    """the reader row: S0 and S1 decode, S2 reads (PROGRESS at 1.5 s, 2.0 s, 2.5 s), S3 is sent at the first of them, S0 and S1 are silent for
    1.85 s inside S3's wait (pause=False: no silence), S2 ends at 3.3 s, S3 decodes after it"""
    quiet = [1.0, 1.05, 1.10, 1.15, 3.0, 3.05, 3.10, 3.15, 3.20, 3.25, 3.30, 3.35] if pause else [1.0 + 0.2 * k for k in range(12)]
    ev = stream(0, quiet) + stream(1, [t + 0.02 for t in quiet])
    ev += [(1.5, 'progress', 2, 1000, 3000), (2.0, 'progress', 2, 2000, 3000), (2.5, 'progress', 2, 3000, 3000)]
    ev += stream(2, [3.0 + 0.05 * k for k in range(6)]) + [(3.4, 'done', 2, 0, 0)]
    ev += stream(3, [3.5 + 0.05 * k for k in range(12)]) + [(4.3, 'done', 3, 0, 0), (5.0, 'done', 0, 0, 0), (5.0, 'done', 1, 0, 0)]
    return sorted(ev, key=lambda e: e[0])


def script_early():
    """the reader row with the silence of S0 and S1 before the reader's first PROGRESS, none after it"""
    early = [0.2, 0.25] + [1.2 + 0.2 * k for k in range(10)]
    return sorted([e for e in script_5th() if e[2] not in (0, 1) or e[1] != 'tokens'] + stream(0, early) + stream(1, [t + 0.02 for t in early]), key=lambda e: e[0])


WAIT = ('serve: req %d waits for a slot: 2012 positions need 10 numbers; its stored conversation holds 0 in the pool and needs 0 back; '
        '2 free and unreserved, 0 more can be given back (the request\'s own conversation excepted), of 62 numbers in the pool')
END = 'serve: req %%d session 00000000%d: prompt 2000, reused 0 (cold), prefill 1.0 ms (1 tok/s), 12 tokens in 1.0 ms (1.0 tok/s), length; store 1.0 MiB; ' \
      'session 12 positions, 1.0 MiB, 4 window snapshots; %s'
TURNS = '3 slices, paused 2.40 s, resumes %s ms, 0 tokens in batches; longest gap 1.85 s'


def ends(resumes='0.0'):
    return [END % (i, TURNS % resumes) for i in range(4)]


def play(extra, script, wait=WAIT, end_lines=None, news=(12, 12, 6, 12), waiter=3):
    """main() of the reader row against the fake: (exit code, output, the fake)"""
    clock = Clock()
    d = tempfile.mkdtemp()
    log = os.path.join(d, 'rank0.log')
    open(log, 'w').write('serve: old line\n')
    fake = Fake(clock, script, list(news), log, wait, end_lines or ends())
    fake.waiter = waiter
    rt.time, rt.Engine, rt.load_npy_i32 = clock, lambda path: fake, lambda fn: list(range(20000))
    argv = BASE + ['--ctx', '1000', '--new', '12', '--stride', '1000', '--sessions', '4', '--reader', '2', '--reader-ctx', '3000', '--reader-new', '6',
                   '--late', '1', '--want-no-reads', '--log-cmd', 'cat ' + log] + extra
    out = io.StringIO()
    code = None
    with contextlib.redirect_stdout(out):
        try:
            rt.main(argv)
        except SystemExit as x:
            code = x.code
    return code, out.getvalue(), fake


def case_verdict():
    code, out, fake = play(['--late-after-progress', '2', '--want-pool-wait'], script_5th())
    report('verdict', code == 0 and 'resume_test: PASS' in out, 'a wait and a pause inside it: PASS (exit %s)' % code)
    late = [s for s in fake.sent if s[0] == 3]
    report('trigger', len(fake.sent) == 4 and late and late[0][1] == 1.5, 'the late session was sent once, at session 2\'s first PROGRESS (%s)' % fake.sent)
    report('verdict', 'late' in out and 'PROGRESS' in out, 'the output says where the late session went (%s)' % [l for l in out.splitlines() if l.startswith('late')][:1])
    code, out, fake = play(['--late-after-progress', '2', '--want-pool-wait'], script_5th(pause=False))
    report('verdict', code == 2 and 'no session was paused' in out, 'a wait with no pause inside it: VOID (exit %s)' % code)
    code, out, fake = play(['--late-after-progress', '2', '--want-pool-wait'], script_5th(), wait=None)
    report('verdict', code == 2 and 'no late request waited' in out, 'a pause with no wait: VOID (exit %s)' % code)
    code, out, fake = play(['--late-after-progress', '2', '--want-pool-wait'], script_5th(), waiter=2)
    report('verdict', code == 2 and 'no late request waited' in out, 'the reader waited, not the late one: VOID (exit %s)' % code)
    code, out, fake = play(['--late-after-progress', '2', '--want-pool-wait'], script_early())
    report('verdict', code == 2 and 'no session was paused' in out, 'a pause that ended before the late one was sent: VOID (exit %s)' % code)
    code, out, fake = play(['--late-after-progress', '2', '--want-pool-wait'], script_5th(), end_lines=ends('21.6'))
    report('verdict', code == 1 and 'FAIL' in out, 'a resume that read again: FAIL (exit %s)' % code)


def case_other_triggers():
    # session 0's first token comes at 1.0 s and session 0's PROGRESS at 0.5 s: neither sends the late one when the option names session 2
    sc = script_5th() + [(0.5, 'progress', 0, 2000, 2000)]
    code, out, fake = play(['--late-after-progress', '2'], sorted(sc, key=lambda e: e[0]))
    report('trigger', [s for s in fake.sent if s[0] == 3][0][1] == 1.5, 'session 0\'s PROGRESS and first token did not send it (%s)' % fake.sent)
    # the old trigger: session 0's first token, at 1.0 s
    sc = [e for e in script_5th() if e[1] != 'progress']
    code, out, fake = play([], sc)
    report('trigger', [s for s in fake.sent if s[0] == 3][0][1] == 1.0, 'without the option the late session goes at session 0\'s first token (%s)' % fake.sent)
    # a reader that sends no PROGRESS: its first token sends it (the run ends; the verdict says no wait)
    code, out, fake = play(['--late-after-progress', '2'], sc, wait=None)
    report('trigger', [s for s in fake.sent if s[0] == 3][0][1] == 3.0 and 'no PROGRESS' in out, 'no PROGRESS frame: sent at the reader\'s first token, and said so (%s)' % fake.sent)


for case in (case_args, case_layout, case_trigger, case_numbers, case_verdict, case_other_triggers):
    try:
        case()
    except Exception as x:  # a case that cannot run is a failure, with its name
        report(case.__name__, False, 'raised %s: %s' % (type(x).__name__, x))
print('resume_test_selftest: %s' % ('FAIL' if fails else 'PASS'))
sys.exit(1 if fails else 0)
