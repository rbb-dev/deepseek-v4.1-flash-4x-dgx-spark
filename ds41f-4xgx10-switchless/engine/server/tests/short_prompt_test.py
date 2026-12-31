#!/usr/bin/env python3
"""Short prompts read in parts between the steps of running replies, on the four Sparks through rank 0's socket. No other request may run.

  python3 engine/server/tests/short_prompt_test.py --socket S [--replies 4] [--rounds 2] [--want-ms 300] [--out F]

Every prompt's reply and every running reply must be, token for token and to the last bit of its log-probabilities, what it is alone:
1. one prompt after the other, each size
2. a second prompt while the first one's pass is paused
3. several at once
4. a prompt cancelled while its pass is paused, then the same one again
5. the next turn of its conversation, a few rows behind a stored prompt
6. a short one while a long one is read
7. a prompt with its log-probabilities asked for, which cannot pause, close behind another, at --gap-ms and at 300 ms; then the other one sent again.
   Every log-probability of the prompt, its likeliest token and that one's too
8. short ones without a break while a long one is read: how much later the long one's first token comes
9. every reply ends while a pass is paused
No reply may be silent longer than --gap-ms; --want-ms is only reported."""
import argparse
import json
import os
import statistics
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x73686f7274000000  # 'short'
CONFIG, SCORE = 0x06, 512  # kFlagPromptLp
SIZES = [40, 100, 127, 128, 129, 300, 511, 800, 1200, 1801, 2600, 2623, 2624, 3584, 4200, 5500, 8192, 9000, 12000]

ap = argparse.ArgumentParser()
ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'))
ap.add_argument('--replies', type=int, default=4)
ap.add_argument('--rounds', type=int, default=2)
ap.add_argument('--gap-ms', type=float, default=600, help="the server's --interleave-gap-ms")
ap.add_argument('--want-ms', type=float, default=300)
ap.add_argument('--out')
a = ap.parse_args()
T = load_npy_i32(a.tokens)
if len(T) < 200_000:
    sys.exit('%s: %d ids, 200,000 are needed' % (a.tokens, len(T)))
e = Mux(a.socket)
base = S0 + (int(time.time()) % 100000) * 10000
fails = sid = 0
seen = []


def check(ok, what):
    global fails
    print('  %s: %s' % ('ok' if ok else 'FAIL', what), flush=True)
    fails += not ok


def session():
    global sid
    sid += 1
    return base + sid


def text(k, n):
    at = 60_000 + k * 7919 % 100_000
    return [1000 + k] + [int(t) for t in T[at:at + n - 1]]


def start(p, s=None, new=24, **kw):
    return e.start('p', s or session(), p, max_new=new, n_top=0, **kw)


def same(x, ref):
    n = min(len(x['ids']), len(ref['ids']))
    return n > 0 and len(x['lp']) >= n and x['ids'][:n] == ref['ids'][:n] and x['lp'][:n] == ref['lp'][:n]


def scores(rec, prompt):
    out, at = [b''] * 3, 1
    for a0, n, p in rec.get('prompt_lp', []):
        if a0 != at or len(p) != 12 * n:
            return None
        out, at = [x + p[4 * n * i:4 * n * (i + 1)] for i, x in enumerate(out)], at + n
    return out if at == len(prompt) else None


def limit(ms):
    e.send(CONFIG, struct.pack('<II17q', 3, 17, *([-1] * 3 + [int(ms)] + [-1] * 13)))


def alone(p, new=24, s=None):
    r = start(p, s, new)
    e.pump(lambda: e.finished(r))
    return e.recs[r]


def silence(run, t0, t1):
    return max((1e3 * (v - u) for q in run for u, v in zip(e.recs[q]['t_tok'], e.recs[q]['t_tok'][1:]) if v > t0 and u < t1 + 0.2), default=0)


prompts = {n: text(i, n) for i, n in enumerate(SIZES)}
first = {n: alone(p) for n, p in prompts.items()}
turn = {n: prompts[n] + first[n]['ids'][:8] + text(500 + n, 60)[1:] for n in (300, 2600)}
next_turn = {}
for n in turn:  # behind its first turn, as below
    s = session()
    alone(prompts[n], 8, s)
    next_turn[n] = alone(turn[n], s=s)
LONG = 60000
prompts[LONG] = text(900, LONG)
first[LONG] = alone(prompts[LONG])
twice = text(950, 1500)
s = session()
again = [alone(twice, s=s), alone(twice, s=s)]  # the second takes its first token from the end kept
scored = text(960, 4000)
score = start(scored, new=4, keep=False, more=SCORE)
e.pump(lambda: e.finished(score))
own_scores = scores(e.recs[score], scored)
check(own_scores is not None, 'a scored prompt alone: %d log-probabilities in %d frames' % (len(scored) - 1, len(e.recs[score].get('prompt_lp', []))))
own = [[1500 + i] + [int(t) for t in T[3000 * i:3000 * i + 1200 + 100 * i]] for i in range(a.replies)]
refs = [alone(p, 1500) for p in own]

for rnd in range(a.rounds):
    run = [start(p, new=20000) for p in own]
    e.pump(lambda: all(e.ntok(r) >= 40 for r in run))
    print('round %d: %d replies' % (rnd + 1, a.replies), flush=True)

    def judge(rs, ns, what, refs_of=first):
        e.pump(lambda: e.finished(*rs))
        for r, n in zip(rs, ns):
            x = e.recs[r]
            gap = silence(run, x['t_submit'], x['t_tok'][0]) if x['t_tok'] else 0
            seen.append((what, n, 1e3 * (x['t_tok'][0] - x['t_submit']) if x['t_tok'] else 0, gap))
            check(same(x, refs_of[n]) and gap <= a.gap_ms, '%s, %d tokens: as alone, first token after %.0f ms, the longest silence %.0f ms' % (what, n, *seen[-1][2:]))

    for n in SIZES:
        judge([start(prompts[n])], [n], 'one')
    for n, m, wait in ((2600, 300, 0.12), (4200, 1200, 0.2), (1200, 5500, 0.1), (300, 9000, 0.08), (12000, 300, 0.3)):
        r, t = start(prompts[n]), time.time() + wait
        e.pump(lambda: time.time() >= t)
        judge([r, start(prompts[m])], [n, m], 'a second one %.0f ms later' % (1e3 * wait))
    for ns in ((300, 800), (100, 300, 511, 128), (2600, 4200)):
        judge([start(prompts[n]) for n in ns], ns, '%d at once' % len(ns))
    for n, wait in ((2600, 0.1), (4200, 0.25), (9000, 0.3)):
        r, t = start(prompts[n]), time.time() + wait
        e.pump(lambda: time.time() >= t)
        e.cancel(r)
        e.pump(lambda: e.finished(r))
        judge([start(prompts[n])], [n], 'again after a cancel')
    for n in turn:
        s = session()
        judge([start(prompts[n], s, 8)], [n], 'a first turn')
        judge([start(turn[n], s)], [n], 'the next turn', next_turn)
    for n, wait in ((300, 0.4), (2600, 0.9), (100, 1.3), (4200, 0.7), (1200, 1.1)):
        r, t = start(prompts[LONG]), time.time() + wait
        e.pump(lambda: time.time() >= t)
        judge([start(prompts[n]), r], [n, LONG], 'beside a long one, %.1f s in' % wait)
    for gap_ms, wait in [(a.gap_ms, w) for w in (0.06, 0.12, 0.2, 0.3, 0.4)] + [(300, w) for w in (0.12, 0.3)]:
        limit(gap_ms)
        s = session()
        r, t = start(twice, s), time.time() + wait
        e.pump(lambda: time.time() >= t)
        b = start(scored, new=4, keep=False, more=SCORE)
        e.pump(lambda: e.finished(r, b))
        c = start(twice, s)
        e.pump(lambda: e.finished(c))
        x = [e.recs[q] for q in (r, b, c)]
        gap = max(silence(run, y['t_submit'], y['t_tok'][0]) for y in x)
        seen.append(('scored', 4000, 1e3 * (x[1]['t_tok'][0] - x[1]['t_submit']), gap))
        got, frames = scores(x[1], scored), len(x[1].get('prompt_lp', []))
        other = ['all'] if got is None or own_scores is None else [w for w, u, v in zip(('lp', 'top', 'top_lp'), got, own_scores) if u != v]
        check(same(x[0], again[0]) and same(x[2], again[1]) and same(x[1], e.recs[score]) and not other and frames > 1 and gap <= a.gap_ms,
              'limit %.0f ms, a scored prompt %.0f ms behind another, which is sent again: as alone, its log-probabilities in %d frames%s, the longest silence %.0f ms' %
              (gap_ms, 1e3 * wait, frames, ' (other than alone: %s)' % ', '.join(other) if other else '', gap))
    limit(a.gap_ms)
    r, n = start(prompts[LONG]), 0
    while not e.finished(r) and not e.recs[r]['t_tok'] and n < 200:
        q, n = start(prompts[SIZES[n % 9 + 3]], new=1), n + 1
        t = time.time() + 0.15
        e.pump(lambda: time.time() >= t)
    e.pump(lambda: e.finished(r, q))
    long_ms = [1e3 * (y['t_tok'][0] - y['t_submit']) for y in (e.recs[r], first[LONG])]
    check(same(e.recs[r], first[LONG]) and n < 200, 'a long prompt beside %d short ones without a break: as alone, first token after %.1f s (alone %.1f)' % (n, long_ms[0] / 1e3, long_ms[1] / 1e3))
    for k, r in enumerate(run):
        check(same(e.recs[r], refs[k]), 'reply %d, %d tokens beside them: as alone' % (k, e.ntok(r)))
    r, t = start(prompts[4200]), time.time() + 0.2
    e.pump(lambda: time.time() >= t)
    for q in run:
        e.cancel(q)
    e.pump(lambda: e.finished(*run, r))
    check(same(e.recs[r], first[4200]), 'the replies end while a pass is paused: as alone')

print('%8s %18s %18s' % ('tokens', 'first token, ms', 'silence, ms'))
for n in SIZES:
    w = [x for x in seen if x[0] == 'one' and x[1] == n]
    print('%8d %18.0f %18.0f' % (n, statistics.median(x[2] for x in w), max(x[3] for x in w)))
over = sum(x[3] > a.want_ms for x in seen)
print('%d of %d silences over %.0f ms, the longest %.0f' % (over, len(seen), a.want_ms, max(x[3] for x in seen)))
if a.out:
    json.dump(seen, open(a.out, 'w'))
print('short_prompt_test %s' % ('FAILED: %d' % fails if fails else 'passed'))
sys.exit(1 if fails else 0)
