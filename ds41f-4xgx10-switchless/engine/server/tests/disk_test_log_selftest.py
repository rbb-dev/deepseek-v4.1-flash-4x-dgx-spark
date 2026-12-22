#!/usr/bin/env python3
"""disk_test.py's log judge (Proof.before and Proof.admission) on made-up engine logs, and its turns in order on a made-up engine (no
engine, no GPU): what it must pass, what it must stop as "did not reach the path" (exit 2 of disk_test) and what it must FAIL (exit 1).

  disk_test_log_selftest.py

Exit 0 when every case gives what it must. The lines are the engine's own (serve.cpp Server::unspill, store_core.cpp unspill), in the
order a recorded run wrote them for the diverge turn: the first read-back command's state: line,
the serve: line, and the admission command's state: line after it. The flow cases run `run()` for one conversation against an engine
that answers each turn from the history it holds and writes those lines: two fillers (the first kept) before every turn of the
spilling arm, one on the other arms; the regenerate, diverge and fork turns checked for what their admission read.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disk_test  # noqa: E402
from disk_test import Proof  # noqa: E402
from path_proof import Log, NotReached  # noqa: E402

SID = 0x5d150004e2000001


def state(mib, pieces=2):
    return ('state: session 2 back from disk: %.1f MiB in 6.2 ms (1.38 GB/s; 0.0 ms waiting for writes; %d pieces checked, '
            'aff5b0492218fd0d); restart point 20412 of the 20412 it had' % (mib, pieces))


def serve(point=20412):
    return ('serve: session %016x back from disk: 30.6 MiB of 13.5 MiB, 20412 positions, restart point %d of 20412, in 0.3 ms (budget 70 numbers)'
            % (SID, point))


def serve_line(sid, n):
    """The read-back line of a conversation whose history holds n positions, nothing lost."""
    return ('serve: session %016x back from disk: 30.6 MiB of 13.5 MiB, %d positions, restart point %d of %d, in 0.3 ms (budget 70 numbers)'
            % (sid, n, n, n))


def judge(lines):
    """('passed', admission_ok) or ('not reached', message) for one turn whose log holds `lines` since the last turn."""
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        path = f.name
    try:
        log = Log(path)
        p = Proof(log)
        p.mark, p.hist[SID] = 0, 20412
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        try:
            p.before('diverge 8000 back', SID, False)
        except NotReached as x:
            return 'not reached', str(x)
        return 'passed', p.admission('diverge 8000 back')
    finally:
        os.unlink(path)


class FakeEngine:
    """Answers a turn from the longest common prefix with the history of the request's session (or its base); before a request of the
    conversation after a filler it writes the engine's read-back lines to the log."""
    max_ctx = 70000

    def __init__(self, log_path, admit_mib=0.0, first_read=12.3):
        self.path, self.admit_mib, self.first_read = log_path, admit_mib, first_read
        self.hist, self.runs, self.kept, self.released = {}, [], set(), []

    def say(self, line):
        with open(self.path, 'a') as f:
            f.write(line + '\n')

    def release(self, session):
        self.released.append(session)

    def run(self, session, prompt, max_new=32, n_top=None, keep=True, base=0, **kw):
        src = self.hist.get(session) or (self.hist.get(base) if base else None)
        lcp = 0
        while src and lcp < min(len(src), len(prompt)) and src[lcp] == prompt[lcp]:
            lcp += 1
        cached = min(lcp, len(prompt) - 1) if src else 0
        sid_a = disk_test_a(self.runs)
        if src is not None and (session == sid_a or base == sid_a):  # the conversation's own turn or its fork
            self.say(state(self.first_read, 7))
            self.say(serve_line(sid_a, len(self.hist[sid_a])))
            if self.admit_mib and cached < len(self.hist[sid_a]):
                self.say(state(self.admit_mib))
        ids = [(hash(tuple(prompt)) + i) % 100000 for i in range(max_new)]
        if keep:
            self.hist[session] = list(prompt) + ids
        self.runs.append((session, len(prompt), keep, cached))
        return {'ids': ids, 'lp': [-0.5] * max_new, 'top': [[(i, -0.5)] for i in ids], 'cached': cached, 'error': '', 'reason': 'length',
                'prompt': len(prompt), 'prefill_us': 1000, 'completion': max_new, 'decode_us': 1000}


def disk_test_a(runs):
    return 0x5d15000000000000 + (20000 << 20) + 1  # run(): S + 1 for n = 20000


def flow(admit_mib=0.0, first_read=12.3, pair=True):
    """run() for n = 20000 on the fake engine: (the checks' list, the engine)."""
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        path = f.name
    try:
        e = FakeEngine(path, admit_mib, first_read)
        proof = Proof(Log(path)) if pair else None
        T = list(range(400000))
        res, rec = disk_test.run(e, T, 20000, proof)
        return res, rec, e
    finally:
        os.unlink(path)


def main():
    out = open(os.devnull, 'w')
    real, sys.stdout = sys.stdout, out  # the judge prints its lines; the cases print their own
    cases = [
        # a recorded run: nothing read before the request, the 8.6 MiB read inside the admission command after it
        ('the recorded diverge turn (0.0 MiB, serve:, 8.6 MiB)', [state(0.0, 0), serve(), state(8.6)], ('not reached', None)),
        # a pair of fillers took the conversation: the read-back reads, the admission command after it reads nothing
        ('read before the request, nothing after it', [state(12.3, 7), serve()], ('passed', True)),
        # the same read-back on an engine whose attach still reads the tail above the restart point
        ('read before the request, the tail read after it', [state(12.3, 7), serve(), state(8.6)], ('passed', False)),
        # a read-back of several commands: the last one may revive ghosts only
        ('two commands, the last reads nothing', [state(20.0, 9), state(0.0, 0), serve()], ('passed', True)),
        # a restart point that fell: a piece was cut
        ('a restart point lost', [state(12.3, 7), serve(point=8192)], ('not reached', None)),
    ]
    bad = []
    for name, lines, want in cases:
        got = judge(lines)
        ok = got[0] == want[0] and (want[1] is None or got[1] == want[1])
        if not ok:
            bad.append('%s: wanted %s, got %s' % (name, want, got))
        print('%s %s -> %s' % ('ok  ' if ok else 'FAIL', name, got), file=real)
    for name, kw, want in (
            ('the flow of one conversation, admission reads nothing', {}, 'pass'),
            ('the flow when the admission reads the tail (8.6 MiB)', {'admit_mib': 8.6}, 'fail'),
            ('the flow when the fillers take nothing (0.0 MiB read)', {'first_read': 0.0}, 'not reached')):
        try:
            res, rec, e = flow(**kw)
            got = 'pass' if all(res) else 'fail'
        except NotReached:
            got, e = 'not reached', None
        ok = got == want
        if ok and want == 'pass':  # two fillers before every turn (12 requests, the first of each pair kept), 6 turns recorded, 2 checks against cold, 3 of the admission
            fill = [r for r in e.runs if disk_test_a(None) - 1 + 0x80000 < r[0] <= disk_test_a(None) - 1 + 0x80000 + 100]
            ok = len(fill) == 12 and len(rec) == 6 and len(res) == 2 + 3 and len(e.released) >= 12
            if not ok:
                got = 'pass, but %d fillers, %d recorded, %d checks, %d released' % (len(fill), len(rec), len(res), len(e.released))
        if not ok:
            bad.append('%s: wanted %s, got %s' % (name, want, got))
        print('%s %s -> %s' % ('ok  ' if ok else 'FAIL', name, got), file=real)
    sys.stdout = real
    print('disk_test_log_selftest: %s' % ('every case judged as it must' if not bad else '; '.join(bad)))
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
