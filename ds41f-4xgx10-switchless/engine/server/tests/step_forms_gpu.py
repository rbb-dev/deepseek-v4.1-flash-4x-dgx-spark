#!/usr/bin/env python3
"""Whether a reply depends on the steps it is written in, on the four Sparks through rank 0's socket.

Long replies that copy are written alone, then several together, with and without short prompts arriving. Every token and
log-probability must be the one written alone.
The tokens: ids of real text.

  python3 engine/server/tests/step_forms_gpu.py --socket S [--tokens FILE] [--rounds N] [--groups 1,2,3,4,5,6,7,8] [--plain] [--out F]

--plain: the replies written together ask for no log-probabilities, and a text of period 88 is written alone both ways.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x666f726d00000000  # 'form'


def first(x, y):
    return next((k for k, (u, v) in enumerate(zip(x, y)) if u != v), None if len(x) == len(y) else min(len(x), len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'), help='ids of real text, 100,000 or more')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--new', type=int, default=900, help='tokens of a reply')
    ap.add_argument('--texts', type=int, default=8)
    ap.add_argument('--groups', default='1,2,3,4,5,6,7,8', help='replies written together')
    ap.add_argument('--plain', action='store_true', help='no log-probabilities for the replies written together')
    ap.add_argument('--out', help='the replies that differ, and those written alone')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    serial, bad, kept, plain = [0], 0, [], set()

    def session():
        serial[0] += 1
        return S0 + (int(time.time()) % 100000) * 1000 + serial[0]

    def text(at, n):
        at %= len(T) - n
        return [int(t) for t in T[at:at + n]]

    def ask(name, prompt, new, lp=True):
        r = e.start(name, session(), prompt, max_new=new, n_top=0 if lp else None)
        if not lp:
            plain.add(r)
        return r

    def judge(r, want, what):
        nonlocal bad
        x = e.recs[r]
        d, lp = first(x['ids'], want['ids']), None if r in plain else first(x['lp'], want['lp'])
        if d is None and lp is None:
            return True
        bad += 1
        print('  FAIL: %s: the log-probability differs from token %s on, the token from %s on' % (what, lp, d), flush=True)
        kept.append(dict(what=what, reply=dict(ids=x['ids'], lp=x['lp'], t=x['t_tok']), alone=dict(ids=want['ids'], lp=want['lp'])))
        return False

    groups = [int(x) for x in a.groups.split(',')]
    n = max(a.texts, max(groups))
    texts = [text(560_000 + 7000 * i, 700) * 4 for i in range(n)] + [text(200_000 + 9000 * i, 2800) for i in range(n)]
    gaps = random.Random(7)
    alone = []
    for i, p in enumerate(texts):
        r = ask('alone%d' % i, p, a.new)
        e.pump(lambda: e.finished(r))
        alone.append(e.recs[r])
    again = ask('again', texts[0], a.new)
    e.pump(lambda: e.finished(again))
    judge(again, alone[0], 'text 0 alone, a second time')
    if a.plain:  # long copy steps of about 89 rows, one reply
        p, both = text(300_000, 88) * 30, []
        for lp in (True, False):
            r = ask('period%d' % lp, p, a.new, lp=lp)
            e.pump(lambda: e.finished(r))
            both.append(r)
        if judge(both[1], e.recs[both[0]], 'a text of period 88, no log-probabilities'):
            print('  ok: a text of period 88 alone, as with log-probabilities', flush=True)
    k = 0
    for rnd in range(a.rounds):
        for s in groups:
            for every in (0.3, 0):
                who = [(rnd + j) % n + (n if rnd % 2 and j >= 2 else 0) for j in range(s)]
                ids = [ask('r%d' % j, texts[w], a.new, lp=j % 2 == 0 and not a.plain) for j, w in enumerate(who)]
                e.pump(lambda: all(e.ntok(r) >= 8 for r in ids))
                extra, t_next = [], time.time()

                def tick():
                    nonlocal k, t_next
                    if every and time.time() >= t_next and not e.finished(*ids):
                        extra.append(ask('x%d' % k, text(31 * k, 5) + text(50_000 + 73 * k, 55), 6, lp=not a.plain))
                        k, t_next = k + 1, time.time() + gaps.uniform(0.05, 2 * every)
                    return e.finished(*ids)

                e.pump(tick)
                if extra:
                    e.pump(lambda: e.finished(*extra))
                good = sum([judge(r, alone[w], 'round %d, %d together, %d arrivals, text %d' % (rnd + 1, s, len(extra), w)) for r, w in zip(ids, who)])
                print('  %s: round %d, %d together, %d arrivals: %d as written alone' % ('ok' if good == s else 'FAIL', rnd + 1, s, len(extra), good), flush=True)
    if a.out:
        json.dump(kept, open(a.out, 'w'))
    print('step_forms_gpu %s: %d replies differ' % ('FAILED' if bad else 'passed', bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
