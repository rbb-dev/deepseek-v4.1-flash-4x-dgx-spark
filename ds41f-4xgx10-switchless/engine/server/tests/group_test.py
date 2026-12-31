#!/usr/bin/env python3
"""Short prompts read by one pass (Model::prefill_group), through rank 0's socket: each must give what it gives alone, bit for bit. No other request may run.

  python3 engine/server/tests/group_test.py --socket S            2, 4, 8 and 16 prompts, --reps times
  ... --one-by-one                                                an engine started with DSGB10_PF_GROUP=0: no group may show

1. every prompt alone and cold, then from the cache
2. N at once behind a longer prompt
3. N at once with nothing ahead
4. N at once beside two decoding sessions
5. short turns of one base conversation at once
6. one of N is cancelled while it waits
7. one prompt, then seven at once while it is read, and while it decodes
Controls: a changed prompt must differ, and a prompt sent again must come from the cache."""
import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slice_test import TOKENS, Mux, ttft  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402

S0 = 0x67726f7500000000 + (int(time.time()) % 100000) * 1000  # 'grou', new ids in every run
TOGETHER_S = 0.09  # first tokens of one pass come within this
KEPT_US = 20000  # a kept prompt end runs no row: start to first token
# Where a prompt sent again restarts: server/resend.h
LENS = [150, 300, 149, 30, 380, 142, 151, 28, 256, 153, 127, 128, 147, 12, 150, 95]


def from_cache(n):
    return n >= 256 if n % 2 == 0 else n >= 129

fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def equal(rec, ref):
    return rec['ids'] == ref['ids'] and rec['lp'] == ref['lp'] and rec['top'] == ref['top']


class Client(Mux):
    """Mux that keeps the top log-probabilities and gives every request its own session"""

    def __init__(self, path):
        super().__init__(path)
        self.n = 0

    def frame(self):
        t, p = super().frame()
        if t == TOKENS:
            r, n, _ = struct.unpack('<QII', p[:16])
            self.recs[r]['top'] += p[16 + 8 * n:]
        return t, p

    def go(self, name, prompt, session=None, **kw):
        if session is None:
            self.n += 1
            session = S0 + self.n
        rid = self.start(name, session, prompt, **kw)
        self.recs[rid].update(top=b'', session=session, prompt=prompt, kw=kw)
        return rid

    def alone(self, name, prompt, **kw):
        r = self.go(name, prompt, **kw)
        self.pump(lambda: self.finished(r))
        return self.recs[r]


def compare(e, rids, refs, what):
    bad = [e.recs[r]['name'] for r, f in zip(rids, refs) if not equal(e.recs[r], f)]
    check(not bad, '%s: every reply is the one it gives alone%s' % (what, '' if not bad else ': not ' + ', '.join(bad)))


def again(e, rids, refs, what, one_by_one=None, ahead=None):
    """The requests sent once more, one after another or (ahead) all at once."""
    def kw(r):
        return {k: v for k, v in e.recs[r]['kw'].items() if k != 'base'}
    got = []
    for r in rids:
        x = e.recs[r]
        got.append(e.go(x['name'], x['prompt'], base=x['session'], **kw(r)))
        e.pump(lambda: e.finished(got[-1]))
    compare(e, got, refs, '%s, sent again one by one' % what)
    cached = [e.recs[r]['done']['cached'] for r in got]
    print('  of %s tokens cached %s' % ([len(e.recs[r]['prompt']) for r in rids], cached))
    check(all(c > 0 for r, c in zip(rids, cached) if from_cache(len(e.recs[r]['prompt']))), 'CONTROL: the prompts that leave a restart point come from the cache')
    if ahead is None:
        return
    r0 = e.go('ahead', **ahead)
    got = [e.go(e.recs[r]['name'], e.recs[r]['prompt'], session=e.recs[r]['session'], **kw(r)) for r in rids]
    e.pump(lambda: e.finished(r0, *got))
    compare(e, got, refs, '%s, sent again all at once' % what)
    check(any(all_kept(e.recs[r]) for r in got), 'CONTROL: a prompt sent again is answered from its kept end')
    one_pass(e, got, one_by_one)


def all_kept(rec):
    """Whether the prompt was answered from its kept end: every token but the last counts as cached. A restart is even, so of an odd length one row may have run"""
    n, d = len(rec['prompt']), rec['done']
    return n >= 128 and d['cached'] == n - 1 and (n % 2 == 0 or d['prefill_us'] < KEPT_US)


def one_pass(e, rids, one_by_one):
    kept = [r for r in rids if all_kept(e.recs[r])]
    rids = [r for r in rids if r not in kept]
    if kept:
        ms = [e.recs[r]['done']['prefill_us'] / 1e3 for r in kept]
        check(1e3 * max(ms) < KEPT_US, '%d with a kept end: each at once (%s ms)' % (len(kept), ' '.join('%.1f' % x for x in ms)))
    if len(rids) < 2:
        return print('  %d read: none to come together with' % len(rids))
    s = spread(e, rids)
    if one_by_one:
        check(s > TOGETHER_S, 'read one after another: the first tokens %.0f ms apart' % (1e3 * s))
    else:
        check(s < TOGETHER_S, 'read by one pass: the first tokens within %.0f ms' % (1e3 * s))


def spread(e, rids):
    t = [e.recs[r]['t_tok'][0] for r in rids]
    return max(t) - min(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'))
    ap.add_argument('--n', default='2,4,8,16')
    ap.add_argument('--new', type=int, default=48)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--one-by-one', action='store_true')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    ns = [int(x) for x in a.n.split(',')]
    e = Client(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))

    def text(i, n):
        at = (i * 7919) % (len(T) - 5000)
        return T[at:at + n]

    P = [('%d (%d tokens)' % (i, LENS[i % len(LENS)]),
          dict(prompt=text(i + 1, LENS[i % len(LENS)]), max_new=a.new, n_top=5, **({} if i % 2 == 0 else dict(temp=0.7, seed=100 + i)))) for i in range(max(ns))]
    long = dict(prompt=text(90, 3000), max_new=1, n_top=0)

    print('1. each alone: cold twice, then from the cache')
    refs = [e.alone(n, **k) for n, k in P]
    cold = [e.alone(n, **k) for n, k in P]
    check(not any(r['done']['cached'] for r in refs + cold), 'CONTROL: the store holds none of these sessions yet')
    check(all(equal(x, y) for x, y in zip(refs, cold)), 'a prompt read cold twice gives the same reply twice')
    warm = [e.alone(n, base=r['session'], **k) for (n, k), r in zip(P, refs)]
    check(all(equal(x, y) for x, y in zip(refs, warm)), 'and from the cache the same once more')
    cached = [r['done']['cached'] for r in warm]
    check(all(c > 0 for r, c in zip(warm, cached) if from_cache(len(r['prompt']))), 'CONTROL: what leaves a restart point comes from the cache: %s' % cached)
    one = sorted(ttft(r) for r in refs)[len(refs) // 2]
    print('  first token alone: median %.3f s' % one)

    changed = dict(P[0][1])
    changed['prompt'] = [changed['prompt'][0] + 1] + list(changed['prompt'][1:])
    check(not equal(e.alone('changed', **changed), refs[0]), 'CONTROL: one token changed gives another reply')

    for rep in range(a.reps):
        for n in ns:
            print('2. %d at once behind a longer prompt (run %d)' % (n, rep + 1))
            r0 = e.go('ahead', **long)
            rids = [e.go(P[i][0], **P[i][1]) for i in range(n)]
            e.pump(lambda: e.finished(r0, *rids))
            compare(e, rids, refs, '%d together' % n)
            one_pass(e, rids, a.one_by_one)
            print('  first token after the longer prompt\'s: %s ms' % ' '.join('%.0f' % (1e3 * (e.recs[r]['t_tok'][0] - e.recs[r0]['t_tok'][0])) for r in rids))
            again(e, rids, refs, '%d together' % n, a.one_by_one, long)
            print('3. %d at once with nothing ahead' % n)
            rids = [e.go(P[i][0], **P[i][1]) for i in range(n)]
            e.pump(lambda: e.finished(*rids))
            compare(e, rids, refs, '%d at once' % n)
            print('  first tokens after %s ms' % ' '.join('%.0f' % (1e3 * ttft(e.recs[r])) for r in rids))
            print('4. %d at once beside two that decode' % n)
            dec = [e.go('decoder %d' % k, prompt=text(70 + k, 400), max_new=700, n_top=0) for k in range(2)]
            e.pump(lambda: all(e.ntok(r) >= 20 for r in dec))
            rids = [e.go(P[i][0], **P[i][1]) for i in range(n)]
            e.pump(lambda: e.finished(*dec, *rids))
            compare(e, rids, refs, '%d beside decoders' % n)
            gaps = [max(y - x for x, y in zip(e.recs[r]['t_tok'], e.recs[r]['t_tok'][1:])) for r in dec]
            print('  the decoders\' longest wait %.0f ms; first tokens after %s ms' % (1e3 * max(gaps), ' '.join('%.0f' % (1e3 * ttft(e.recs[r])) for r in rids)))

    n = min(8, max(ns))
    print('5. %d short turns of one base at once' % n)

    def turns(at_once):
        base = e.go('base', prompt=text(50, 600), max_new=1, n_top=0)
        sid = S0 + e.n
        e.pump(lambda: e.finished(base))
        out = []
        for i in range(n):
            kw = dict(prompt=text(50, 600) + text(200 + i, 20 + 25 * i), max_new=a.new, n_top=5, base=sid)
            if at_once:
                out.append(e.go('turn %d' % i, **kw))
            else:
                e.alone('turn %d' % i, **kw)
                out.append(max(e.recs))
        e.pump(lambda: e.finished(*out))
        return out

    ref5 = turns(False)
    again(e, ref5, [e.recs[r] for r in ref5], 'turns read alone')
    got5 = turns(True)
    compare(e, got5, [e.recs[r] for r in ref5], 'turns of one base')
    cached = [(e.recs[x]['done']['cached'], e.recs[y]['done']['cached']) for x, y in zip(ref5, got5)]
    check(all(x == y for x, y in cached), 'and reuse the same tokens (alone, together): %s' % cached)
    again(e, got5, [e.recs[r] for r in ref5], 'turns of one base', a.one_by_one, long)

    print('6. one of %d is cancelled while it waits' % n)
    r0 = e.go('ahead', **long)
    rids = [e.go(P[i][0], **P[i][1]) for i in range(n)]
    e.cancel(rids[1])
    e.pump(lambda: e.finished(r0, *rids))
    check(e.recs[rids[1]]['done']['reason'] == 'cancelled', 'it ends cancelled (%s)' % e.recs[rids[1]]['done']['reason'])
    left = [i for i in range(n) if i != 1]
    compare(e, [rids[i] for i in left], [refs[i] for i in left], 'the others')

    k = min(8, max(ns))
    for when, tokens in (('is read', 0), ('decodes', 12)):
        print('7. one, then %d at once while it %s' % (k - 1, when))
        r0 = e.go(P[0][0], **dict(P[0][1], max_new=400))
        if tokens:
            e.pump(lambda: e.ntok(r0) >= tokens)
        else:
            time.sleep(0.05)
        rids = [e.go(P[i][0], **P[i][1]) for i in range(1, k)]
        e.pump(lambda: e.finished(r0, *rids))
        compare(e, rids, refs[1:], 'the %d' % (k - 1))
        one_pass(e, rids, a.one_by_one)
        x = e.recs[r0]['t_tok']
        print('  its longest wait %.0f ms; their first tokens after %s ms' % (1e3 * max(q - p for p, q in zip(x, x[1:])), ' '.join('%.0f' % (1e3 * ttft(e.recs[r])) for r in rids)))

    print('group_test: %s' % ('%d FAILED' % fails if fails else 'all passed'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
