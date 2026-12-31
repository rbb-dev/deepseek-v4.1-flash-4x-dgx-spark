#!/usr/bin/env python3
"""Prompts of 8K to 15K tokens read in pieces beside running replies, on the four Sparks through rank 0's socket.

Replies run without an end; one prompt after the other arrives: several of 8K to 9K, whose layers all fit between two steps, then one of
12K to 15K, whose layers do not. No reply may be silent longer than the gap. An engine that takes a step's time after the next launch
fails this (il::StepClock): the small prompts' layers look cheap, and the larger one gets as many at once.
The tokens: ids of real text.

  python3 engine/server/tests/medium_prompt_test.py --socket S [--replies 5] [--prompts 36] [--out F]
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x6d65646975000000  # 'mediu'
ROWS = [8300, 8700, 8500, 8900, 8400, 15342, 8600, 8300, 8800, 8500, 8700, 13249]
AFTER = [0.35, 0.5, 0.65, 0.8]  # s from a prompt to the short request beside it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'))
    ap.add_argument('--gap-ms', type=float, default=600, help="the server's --interleave-gap-ms")
    ap.add_argument('--replies', type=int, default=5)
    ap.add_argument('--prompts', type=int, default=36)
    ap.add_argument('--short', action='store_true', help='a short request beside each prompt: it ends the run that reads it')
    ap.add_argument('--out')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    if len(T) < 200_000:
        sys.exit('%s: %d ids, 200,000 are needed' % (a.tokens, len(T)))
    e = Mux(a.socket)
    base = S0 + (int(time.time()) % 100000) * 1000

    def text(at, n):
        at %= len(T) - n
        return [int(t) for t in T[at:at + n]]

    run = [e.start('r%d' % i, base + i, text(3000 * i, 2000 + 300 * i), max_new=20000, n_top=0) for i in range(a.replies)]
    e.pump(lambda: all(e.ntok(r) >= 40 for r in run))
    seen = []
    for k in range(a.prompts):
        n = ROWS[k % len(ROWS)]
        x = e.start('p%d' % k, base + 500 + k, text(k * 17, 7) + text(60_000 + k * 7919, n - 7), max_new=4, n_top=0)
        due, short = time.time() + AFTER[k % len(AFTER)], []

        def tick():
            if a.short and not short and time.time() >= due:
                short.append(e.start('s%d' % k, base + 5000 + k, text(k * 29 + 3, 5) + text(30_000 + k * 611, 55), max_new=40, n_top=0))
            return e.finished(x)

        e.pump(tick)
        more = e.ntok(run[0]) + 25
        e.pump(lambda: e.ntok(run[0]) >= more or e.finished(*run))
        r = e.recs[x]
        t0, t1 = r['t_submit'], r['t_tok'][0]
        gap = max(1e3 * (v - u) for q in run for u, v in zip(e.recs[q]['t_tok'], e.recs[q]['t_tok'][1:]) if v > t0 and u < t1 + 0.2)
        seen.append((n, 1e3 * (t1 - t0), gap))
        print('  %5d tokens: first token after %5.0f ms, the longest silence of a reply %4.0f ms%s' % (*seen[-1], '  OVER' if gap > a.gap_ms else ''), flush=True)
    for r in run:
        e.cancel(r)
    e.pump(lambda: e.finished(*run))
    over = [s for s in seen if s[2] > a.gap_ms]
    for n in sorted(set(ROWS)):
        w = [s for s in seen if s[0] == n]
        if w:
            print('%5d tokens: first token %5.0f ms (median of %d), silence %4.0f, longest %4.0f' % (n, statistics.median(s[1] for s in w), len(w), statistics.median(s[2] for s in w), max(s[2] for s in w)))
    if a.out:
        json.dump(seen, open(a.out, 'w'))
    print('medium_prompt_test %s: %d of %d prompts kept a reply silent for more than %.0f ms' % ('FAILED' if over else 'passed', len(over), len(seen), a.gap_ms))
    return 1 if over else 0


if __name__ == '__main__':
    sys.exit(main())
