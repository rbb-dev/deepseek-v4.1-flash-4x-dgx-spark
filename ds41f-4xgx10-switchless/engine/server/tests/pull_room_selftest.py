#!/usr/bin/env python3
"""Host self-test of pull_store_test.py's lend case (no GPU, no sockets): the sizes it picks, its verdict on what an arm saw, and the whole case against a
small model of rank 0 (a store that counts numbers, an image read, decoders that stop at the end of their reservation, the lend, the park).
  sizes    a borrower's first growth asks for four numbers; a filler asks for none; fillers leave at most four; the recipe's pool holds the case
  verdict  what passes and what fails, arm by arm
  model    t_lend from its first frame to its verdict: the lend arm passes, and each defect of the engine it is there for fails it
Exit code: the number of failed lines."""
import contextlib
import io
import os
import struct
import sys
import tempfile
from collections import deque
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_proof as pp  # noqa: E402
import pull_store_test as pst  # noqa: E402
import serve_test as st  # noqa: E402

fails = 0
GROW = 1024


def report(ok, what):
    global fails
    print('%s %s' % ('ok  ' if ok else 'FAIL', what))
    fails += not ok


# ---- the sizes
N = pst.numbers_e
report(all(N(x) == pp.reservation(x) for x in range(1, 200000, 61)), 'numbers_e counts as path_proof.reservation does')
p = pst.borrower_prompt(GROW)
report(N(p + GROW) == 5 and N(p + GROW + GROW * 3 // 4) == 5 + pst.LEND_ASK, 'a borrower of %d tokens holds 5 numbers and its first growth asks for %d more' % (p, pst.LEND_ASK))
sizes = {f: pst.filler_prompt(f, GROW) for f in range(1, 90)}
report(all(sizes[f] is None for f in range(1, 5)) and all(sizes[f] for f in range(5, 90)), 'a filler fits from 5 free numbers on')
report(all(N(q + GROW) <= f and N(q + GROW + 7000) == N(q + GROW) for f, q in sizes.items() if q), 'a filler\'s line fits and stays as it is for 7,000 tokens')
for marks in (0, 2, 4):  # the numbers a filler's bookmarks take beside its line, when there is room for them
    left = []
    for free in range(5, 90):
        k = 0
        while free > pst.LEND_ASK and k < 12:
            free -= N(sizes[free] + GROW)
            free, k = free - marks if free >= marks else free, k + 1
        left.append((free, k))
    report(all(f <= pst.LEND_ASK and k <= 6 for f, k in left), 'fillers with %d numbers of bookmarks leave at most %d free, at most 6 of them (%d left, %d fillers at the most)'
           % (marks, pst.LEND_ASK, max(f for f, _ in left), max(k for _, k in left)))
rows, kv = 600 * pst.rows_of(39, 39), pp.pool_numbers(1500000) - 64
giant = 64 + 192 + N(rows + 120) + -(-(8192 + 8 * 184) // pst.PER_NUMBER)  # a piece is 8,192 rows in this store
report(rows + 120 < 131072, 'the image prompt (%d positions) is inside the recipe\'s context' % (rows + 120))
report(kv >= N(131072) + -(-rows // pst.PER_NUMBER), 'the recipe\'s store (%d numbers) is above the start floor' % kv)
report(kv - giant - 3 * 9 >= 5, 'it holds the image prompt (%d), three borrowers (27) and a filler (%d left)' % (giant, kv - giant - 27))


# ---- the verdict
def seen(**kw):
    b = dict(tokens=1700, after=1800, waited=False)
    o = dict(grow=GROW, free=3, giant_first=True, giant_s=300.0, borrowers=[dict(b), dict(b), dict(b)], lent=[0, 1, 2], refused=[], parks=1, filler_gap_s=0.6, arrival=False)
    o.update(kw)
    return o


def stopped(n, waited=True):
    return [dict(tokens=1024, after=1500, waited=waited) if i < n else dict(tokens=1700, after=1800, waited=False) for i in range(3)]


def verdict(o, control=False, ref=None):
    """'pass', 'fail' or 'not reached': the first line that is not ok decides, as need() and check() do"""
    v = [(prem, ok) for prem, ok, _ in pst.judge_lend(o, control, ref)]
    bad = [prem for prem, ok in v if not ok]
    return 'pass' if not bad else 'not reached' if True in bad and False not in bad[:bad.index(True)] else 'fail'


ctl = seen(borrowers=stopped(3), lent=[], parks=0)
for want, what, o, kw in (
        ('pass', 'lend: three loans, one park', seen(), {}),
        ('pass', 'lend: one loan, the others grew from what was free', seen(lent=[2]), {}),
        ('fail', 'lend: borrowers stopped, no loan', seen(borrowers=stopped(3), lent=[], parks=0), {}),
        ('not reached', 'lend: nobody ran out of room', seen(lent=[], parks=0), {}),
        ('fail', 'lend: a borrower the log names got no token past its reservation', seen(borrowers=stopped(1)), {}),
        ('fail', 'lend: more parks than loans', seen(lent=[0], parks=2), {}),
        ('fail', 'lend: a parked borrower never came back', seen(borrowers=[dict(tokens=1700, after=1700, waited=False)] * 3), {}),
        ('fail', 'lend: a new request took the room', seen(arrival=True), {}),
        ('pass', 'lend: no new request was sent', seen(arrival=None), {}),
        ('fail', 'lend: the read never ended', seen(giant_first=False), {}),
        ('pass', 'lend against the control', seen(), dict(ref=ctl)),
        ('fail', 'lend: the read far slower than the control\'s', seen(giant_s=330.0), dict(ref=ctl)),
        ('fail', 'lend: the others silent for far longer than the control\'s', seen(filler_gap_s=9.0), dict(ref=ctl)),
        ('pass', 'control: three stopped', ctl, dict(control=True)),
        ('pass', 'control: two stopped, one grew from what was free', seen(borrowers=stopped(2), lent=[], parks=0), dict(control=True)),
        ('not reached', 'control: only one stopped', seen(borrowers=stopped(1), lent=[], parks=0), dict(control=True)),
        ('not reached', 'control: stopped, but not told to wait', seen(borrowers=stopped(3, waited=False), lent=[], parks=0), dict(control=True)),
        ('fail', 'control: a loan', seen(borrowers=stopped(2), lent=[2], parks=0), dict(control=True))):
    got = verdict(o, **kw)
    report(got == want, '%s: %s (%s)' % (what, want, got))


# ---- the case against a model of rank 0
class Clock:
    t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Model:
    """What t_lend uses of a Conn. A tick is 0.5 s: the image read goes on 184 rows, every decoder with room gets 10 tokens. The images are answered 30 ahead of
    the read; with the last one answered the read's reservation ends and the encoder's work areas go back (BACK numbers), before its first token.
    `fault` names one defect."""
    BACK = 200

    def __init__(self, clock, log, kv, lend=True, fault=''):
        self.clock, self.path, self.kv, self.lend, self.fault = clock, log, kv, lend, fault
        self.next_id, self.images, self.log, self.pulls, self.q, self.req, self.answer = 1, {}, [], [], deque(), {}, None
        self.g, self.answered = None, 0

    def used(self):
        n = sum(r['held'] for r in self.req.values() if not r['done'])
        if self.g and not self.g['done']:
            n += 316 - self.g['lent'] - (self.BACK if self.answered >= 600 else 0)
        return n

    def stats(self):
        self.clock.sleep(0.6)
        return dict(pool_free=self.kv - self.used() + 7, pool_reserved=7)

    def put(self, t, p):
        self.q.append((t, p))

    def say(self, line):
        with open(self.path, 'a') as f:
            f.write(line + '\n')

    def send(self, t, p):
        rid = struct.unpack('<Q', p[:8])[0]
        if t == st.SUBMIT:  # pixel_submit's: the image prompt
            self.g = dict(rid=rid, pos=0, n=110520, lent=0, done=False, loans=[])
        elif t == st.CANCEL:
            r = self.g if self.g and self.g['rid'] == rid else self.req[rid]
            if not r['done']:
                r['done'] = True
                self.put(st.DONE, struct.pack('<QIIIIQQQII', rid, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    def submit(self, session, prompt, max_new=0, **kw):
        rid = self.next_id
        self.next_id += 1
        self.req[rid] = dict(n=len(prompt), out=0, upto=0, held=0, done=False, told=False, parked=False, new=max_new)
        return rid, 0

    def wait(self, rid, kind):
        self.put(pst.WAIT, struct.pack('<QII', rid, kind, 0))

    def grow(self, rid, r):
        need = r['n'] + r['out'] + min(GROW, r['new'])
        ask = N(need) - r['held']
        free = self.kv - self.used()
        g = self.g
        if ask > free and r['held'] and self.lend and g and not g['done'] and self.fault != 'no loan':
            g['lent'] += ask - free
            g['loans'].append(rid)
            self.say("serve: req %d lends %d numbers of its line's reservation to req %d while it waits for image 9's pixels: 1 positions reserved of 2" % (g['rid'], ask - free, rid))
            free = ask if self.fault != 'loan without room' else free
        if ask > free and not (self.fault == 'new request let in' and r['new'] == 8 and g['loans']):
            if not r['told']:
                self.wait(rid, 2 if r['held'] else 1)
            r['told'] = True
            return
        r['told'], r['upto'], r['held'] = False, need, N(need)

    def frame(self):
        while not self.q:
            self.clock.t += 0.5
            g = self.g
            if g and not g['done']:
                g['pos'] += 184
                self.answered = min(600, g['pos'] // 184 + 30)
                self.put(st.PROGRESS, struct.pack('<QII', g['rid'], g['pos'], g['n']))
                if g['loans'] and g['pos'] > 100000 and self.req[g['loans'][0]]['held']:  # it needs the room back: the first borrower is parked
                    r = self.req[g['loans'][0]]
                    g['lent'], r['held'], r['parked'] = 0, 0, True
                    self.say('serve: req %d parked at 1 tokens, 1 of them its reply: the read that lent it room needs it back; its conversation' % g['loans'][0])
                    self.wait(g['loans'][0], 4)
                if g['pos'] >= g['n']:
                    self.put(st.TOKENS, struct.pack('<QII', g['rid'], 1, 0) + struct.pack('<I', 5))
                    self.put(st.DONE, struct.pack('<QIIIIQQQII', g['rid'], 0, 0, 0, 0, 0, 0, 0, 0, 0))
                    g['done'] = True
            for rid, r in self.req.items():
                if r['done'] or (r['parked'] and (not g['done'] or self.fault == 'parked for good')):
                    continue
                if r['n'] + r['out'] >= r['upto']:
                    self.grow(rid, r)
                k = min(10, r['upto'] - r['n'] - r['out'])
                if k > 0:
                    r['out'] += k
                    self.put(st.TOKENS, struct.pack('<QII', rid, k, 0) + struct.pack('<%dI' % k, *range(k)))
        x = self.q.popleft()
        self.log.append((self.clock.t,) + x)
        return x


def play(kv=394, lend=True, fault='', control=False, against=None, record=None):
    """t_lend against the model: ('pass' | 'fail' | 'not reached', its output)"""
    log = os.path.join(tempfile.mkdtemp(), 'rank0.log')
    open(log, 'w').write("serve: req 1 lends 9 numbers of its line's reservation to req 2 while an earlier run's line\n")
    clock = Clock()
    pst.time, pst.late_pixels, pst.fails = clock, lambda e, s: None, 0
    pst.watch.clear()
    a = SimpleNamespace(engine_log=log, many=600, pixel_delay_s=6.0, grow_ahead=GROW, deadline_s=1500, control=control, against=against, record=record)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            pst.t_lend(a, Model(clock, log, kv, lend, fault), list(range(400000)), (39, 39, b'\0' * (588 * 39 * 39)))
            got = 'pass' if pst.fails == 0 else 'fail'
        except pst.NotReached:
            got = 'not reached' if pst.fails == 0 else 'fail'
    return got, out.getvalue()


ctl_file = os.path.join(tempfile.mkdtemp(), 'ctl.json')
for want, what, kw in (('pass', 'the control arm', dict(lend=False, control=True, record=ctl_file)), ('pass', 'the lend arm, against it', dict(against=ctl_file)),
                       ('fail', 'an engine that does not lend', dict(fault='no loan')), ('fail', 'a loan that gives no room', dict(fault='loan without room')),
                       ('fail', 'the lent room goes to a new request', dict(fault='new request let in')), ('fail', 'a parked borrower stays parked', dict(fault='parked for good')),
                       ('fail', 'the control arm on an engine that lends', dict(control=True)), ('not reached', 'a store the fillers cannot fill', dict(kv=1200))):
    got, text = play(**kw)
    report(got == want, 'model, %s: %s (%s)' % (what, want, got))
    if got != want:
        print(text)
print('pull_room_selftest: %s' % ('FAIL' if fails else 'PASS'))
sys.exit(fails)
