#!/usr/bin/env python3
"""Clients that leave while their prompt is read beside a reply: the pass is let go of between two layers on every rank, and whatever is read next is as alone, bit for bit.

  python3 engine/server/tests/drop_pass_test.py --socket S --tokens TOKENS.npy [--points 6] [--unit U]

For every length the read is cancelled at --points moments. Each time another prompt of that length takes the same buffers, then the cancelled prompt comes again
on its session. The reply beside them goes on. Then with the smallest gap, which cuts a read finest, the client leaves behind the first, the second, ... step of that reply until the
prompt is read before: that meets every pause, those in the replay (layers 20 to 39) too. A follow-up of 100 tokens goes on from its line afterwards. The run fails if one of the kinds
of pass was never let go of (the journal of --unit)."""
import argparse
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cancel_test import config  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

LENS = [300, 2600, 6000, 14000, 30000, 70000]
FINE = 100  # the smallest --interleave-gap-ms
BACK = re.compile(r'state: session \d+ lets go of its line: (\d+) numbers nothing was written to back in the pool')
DROP = re.compile(r'serve: req (\d+): its client left: the pass of (\d+) rows from (\d+) on is let go of before layer (\d+) of (\d+)')
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what), flush=True)
    fails += not cond


def journal(unit, since):
    return subprocess.run(['journalctl', '--user', '-u', unit, '--since', '@%d' % since, '-o', 'cat', '--no-pager'], capture_output=True, text=True).stdout


def equal(x, ref):
    return x['ids'] == ref['ids'] and x['lp'] == ref['lp']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--points', type=int, default=6)
    ap.add_argument('--limit-ms', type=float, default=600)
    ap.add_argument('--gap-ms', type=int, default=600, help="the server's --interleave-gap-ms, set again at the end")
    ap.add_argument('--unit', default='pico-engine')
    a = ap.parse_args(argv)
    T = list(load_npy_i32(a.tokens))
    while len(T) < 2 * max(LENS) + 4000:
        T += T[7:]
    e = Mux(a.socket)
    s0 = 0x64726f7000000000 + (int(time.time()) << 8) % (1 << 32)  # session ids of this run
    sess = iter(range(s0, s0 + (1 << 20)))
    since = int(time.time())

    def go(name, p, session=None, max_new=8, **kw):
        return e.start(name, session or next(sess), p, max_new=max_new, n_top=1, **kw)

    def done(*r):
        e.pump(lambda: e.finished(*r))
        return [e.recs[x] for x in r]

    ours = {n: [1000] + T[:n - 1] for n in LENS}
    others = {n: [1001] + T[max(LENS):max(LENS) + n - 1] for n in LENS}
    refs = {n: done(go('ours', ours[n]))[0] for n in LENS}
    refs2 = {n: done(go('another', others[n]))[0] for n in LENS}
    write = T[2 * max(LENS):2 * max(LENS) + 1500]
    alone = done(go('the reply', write, max_new=1500))[0]
    writers = [go('the reply', write, max_new=20000)]

    def writing():
        if e.finished(writers[-1]):
            writers.append(go('the reply', write, max_new=20000))
        n = e.ntok(writers[-1])
        e.pump(lambda: e.ntok(writers[-1]) >= n + 8 or e.finished(writers[-1]))

    gone = {}

    def drops():
        found = [tuple(map(int, m.groups())) for m in DROP.finditer(journal(a.unit, since))]
        return [d for d in found if d[0] in gone]

    def leave(n, p, s, wait):  # p is cancelled `wait` s after it came: ms until it ends
        r = go('ours', p, s, keep=True)
        at = e.recs[r]['t_submit'] + wait
        e.pump(lambda: time.time() >= at)
        t = time.time()
        e.cancel(r)
        gone[r] = n
        return 1e3 * (done(r)[0]['done']['t'] - t)

    took_of = {}
    for n in LENS:
        writing()
        whole = done(go('ours', ours[n]))[0]
        took = took_of[n] = whole['t_tok'][0] - whole['t_submit']
        late, bad, cached = [], [], []
        for k in range(a.points):
            writing()
            s = next(sess)
            late.append(leave(n, ours[n], s, took * (k + 0.5) / a.points))
            new = done(go('another', others[n]))[0]
            again = done(go('ours', ours[n], s))[0]
            cached.append(again['done']['cached'])
            bad += [w for w, y, ref in (('another prompt', new, refs2[n]), ('the same again', again, refs[n])) if not equal(y, ref)]
        print('%d tokens, read in %.2f s beside the reply: ended %s ms after the client left; again with %s from the cache' % (n, took, ' '.join('%.0f' % x for x in late), ' '.join(map(str, cached))))
        check(equal(whole, refs[n]) and not bad, 'every reply is the one it gives alone' + (': not ' + ', '.join(bad) if bad else ''))
        check(max(late) <= a.limit_ms, 'within %.0f ms' % a.limit_ms)

    def in_replay():
        return any(of == 40 and at >= 20 and rows > 128 for _, rows, _, at, of in drops())

    n, bad, tries = min(LENS), 0, 0
    while not in_replay() and tries < 24:  # a prompt's replay is short: clients leave later and later until one meets it
        writing()
        s = next(sess)
        leave(n, ours[n], s, took_of[n] * (0.5 + 0.5 * tries / 24))
        bad += not equal(done(go('ours', ours[n], s))[0], refs[n])
        tries += 1
    check(not bad, '%d tokens, left %d more times towards the end of its read: every reply is the one it gives undisturbed' % (n, tries))

    def steps(t0):  # of the reply beside them since t0
        t = [x for x in e.recs[writers[-1]]['t_tok'] if x > t0]
        return sum(b - a > 0.004 for a, b in zip([0] + t, t))

    def behind(n, p, s, k):  # p's client leaves behind the k-th step: whether p was still being read
        r = go('ours', p, s, keep=True)
        e.pump(lambda: steps(e.recs[r]['t_submit']) >= k or e.ntok(r) > 0)
        reads = e.ntok(r) == 0
        e.cancel(r)
        gone[r] = n
        done(r)
        return reads

    def turn(s):  # a conversation, and its follow-up of 100 tokens
        x = done(go('a turn', ours[2600], s, keep=True))[0]
        return ours[2600] + x['ids'] + others[300][:100]

    s = next(sess)
    follow = turn(s)
    ref = done(go('its follow-up', follow, s))[0]
    config(e, gap_ms=FINE)
    try:
        for n in (300, 2600, 100):
            bad, k, at, reads = 0, 0, set(), True
            while reads and k < 60:
                k += 1
                writing()
                s = next(sess)
                p = turn(s) if n == 100 else ours[n]
                reads = behind(n, p, s, k)
                m = max(n, 300)
                new, again = done(go('another', others[m]))[0], done(go('ours', p, s))[0]
                at.add(again['done']['cached'])
                bad += not equal(new, refs2[m]) or not equal(again, ref if n == 100 else refs[n]) or (n == 100 and p != follow)
            check(not bad and not reads, '%s, left behind each of %d steps: every reply is the one it gives undisturbed (again from position %s)' % (
                'a follow-up of 100 tokens' if n == 100 else '%d tokens' % n, k, ' '.join(map(str, sorted(at)))))
    finally:
        config(e, gap_ms=a.gap_ms)
    e.cancel(writers[-1])
    done(writers[-1])
    check(all(e.recs[w]['ids'][:len(alone['ids'])] == alone['ids'][:e.ntok(w)] for w in writers), 'the reply beside them is the one it is alone')
    log, all_drops = journal(a.unit, since), drops()
    for n in [100] + LENS:
        mine = ['%d of %d (%d rows)' % (at, of, rows) for r, rows, _, at, of in all_drops if gone[r] == n]
        print('  %d tokens: let go of before layer %s' % (n, ', '.join(mine) or '- (none)'))
    check(any(rows > 8192 and of == 20 for _, rows, _, _, of in all_drops), 'CONTROL: a pass that is not the last one, of more than 8,192 rows')
    check(any(of == 40 and at < 20 and rows > 128 for _, rows, _, at, of in all_drops), 'CONTROL: a prompt\'s last pass, before its replay')
    check(in_replay(), 'CONTROL: one in its replay')
    check(any(rows <= 128 for _, rows, *_ in all_drops), 'CONTROL: a pass of at most 128 rows')
    big, back = [d for d in all_drops if d[1] > 8192], [n for n in (int(m.group(1)) for m in BACK.finditer(log)) if n >= 5]
    check(len(back) >= len(big), 'the memory of each of %d passes of more than 8,192 rows went back to the pool (%s numbers)' % (len(big), ' '.join(map(str, back))))
    print('drop_pass_test: %d passes let go of in %d reads: %s' % (len(all_drops), len(gone), '%d FAILED' % fails if fails else 'passed'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
