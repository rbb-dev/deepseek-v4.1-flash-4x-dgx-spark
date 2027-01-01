#!/usr/bin/env python3
"""Runs that start from the rows their replies kept (server/run_start.h), on the four Sparks through rank 0's socket.

Every reply is written alone and then beside short requests that keep ending the run: tokens and log-probabilities must be equal,
some runs must start from kept rows, and no reply may be silent longer than the gap. --control: on a start with
DSGB10_KEEP_ROWS=0, no such run. --groups: on a start with DSGB10_STEP_GROUPS=2, shared runs keep no rows. A reply's first step
after its prompt is checked too.
The tokens: ids of real text.

  python3 engine/server/tests/run_start_gpu.py --socket S --log LOG [--control | --groups] [--out F] [--against F]"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x72756e7300000000  # 'runs'
KEPT = re.compile(r'serve: req (\d+) session .*?(\d+) slices, [^\n]*?(?:(\d+) runs from kept rows|$)', re.M)
BESIDE = re.compile(r'serve: req (\d+) beside replies: \d+ rows in \d+ parts, (\d+) windows, (\d+) from kept drafts')
DRAFTED = re.compile(r'serve: req (\d+) read to (\d+) of \2,(?:(?!serve: batch of).)*?serve: first drafts for \d+ of \d+ replies(?:(?!serve: batch of).)*?serve: req \1 beside replies:', re.S)
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what), flush=True)
    fails += not cond


def kept_of(text):
    """request -> (its runs, those that started from kept rows)"""
    return {int(m[1]): (int(m[2]), int(m[3] or 0)) for m in KEPT.finditer(text)}


def silence(rec):
    t = rec['t_tok']
    return max((b - a for a, b in zip(t, t[1:])), default=0.0)


def first_difference(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a['ids'], b['ids'])) if x != y), None)
    if n is None and len(a['ids']) != len(b['ids']):
        n = min(len(a['ids']), len(b['ids']))
    return n


# name, replies, tokens, sampling, log-probabilities, seconds
# between arrivals, an arrival's prompt, positions so far (<
# 0: a text four times over, which the reply goes on copying)
CASES = [
    ('one reply', 1, 900, {}, 0, 0.7, 60, 200),
    ('one reply, sampled, log-probabilities', 1, 900, dict(temp=1.0, seed=11), 5, 0.7, 60, 200),
    ('one reply that copies', 1, 900, {}, 0, 0.3, 60, -700),
    ('two replies', 2, 700, {}, 0, 0.8, 200, 3000),
    ('four replies, sampled, log-probabilities', 4, 500, dict(temp=0.8, seed=5), 5, 0.9, 400, 3000),
    ('three replies that copy', 3, 700, {}, 0, 0.5, 60, -600),
    ('eight replies', 8, 400, {}, 0, 1.0, 900, 1500),
    ('eighteen replies', 18, 250, {}, 0, 1.2, 60, 300),
    ('thirty-five replies on 32 lines', 35, 120, {}, 0, 2.0, 60, 100),
    ('four replies beside a long prompt', 4, 600, {}, 0, 0.0, 40000, 1500),
]


FIRST = 'first steps'
LENGTHS = (40, 130, 300, 600, 900, 2100, 5000)  # prompts whose first steps are looked at
SHORT = 1000  # those whose replies must have drafts beside others


def first_steps(e, a, session, text, res, old):
    """The first step of a reply: how many verify drafts, and that no token or log-probability knows of it"""
    def ended(at, ids):
        time.sleep(1.5)
        with open(a.log, 'rb') as f:
            f.seek(at)
            k = kept_of(f.read().decode(errors='replace'))
        runs = [k.get(r, (1, 0)) for r in ids]  # replies of one run
        return sum(n == 1 and m == 1 for n, m in runs), sum(n == 1 for n, _ in runs)

    def said(got, seen, where):
        what = '%s: the first step of %d of %d replies verified drafts' % (where, got, seen)
        check(got == 0 if a.control else seen > 0 and 3 * got >= 2 * seen, what)

    def one(prompt, **kw):
        r = e.start('first', session(), prompt, **kw)
        e.pump(lambda: e.finished(r))
        return r

    def second_ms(ids):
        v = sorted(1e3 * (e.recs[r]['t_tok'][1] - e.recs[r]['t_tok'][0]) for r in ids)
        return v[len(v) // 2]

    others = [dict(prompt=text(3_000_000 + 7000 * i, 1200 + 3 * i), max_new=500, n_top=0) for i in range(7)]
    want = [e.recs[one(**o)] for o in others]
    for what, samp in (('greedy', {}), ('sampled', dict(temp=0.9, seed=23))):
        name = '%s, %s' % (FIRST, what)
        print(name, flush=True)
        kw = dict(n_top=5, **samp)
        prompts = [text(1_000_000 + 9000 * i, n) for i, n in enumerate(LENGTHS)]
        at = os.path.getsize(a.log)
        ids = [one(p, max_new=48, **kw) for p in prompts]
        alone = [e.recs[r] for r in ids]
        got, seen = ended(at, ids)
        said(got, seen, 'alone')
        print('  first to second token %.1f ms (median)' % second_ms(ids))

        def cut(x, y, n, how):
            check(x['ids'] == y['ids'][:n] and x['lp'] == y['lp'][:n], '%s: the first %d tokens and their log-probabilities' % (how, n))

        for y, p in list(zip(alone, prompts))[:3]:
            for n in (1, 2, 3, 4, 6):  # with 1 and 2 no draft fits
                cut(e.recs[one(p, max_new=n, **kw)], y, n, 'at most %d' % n)
            for k in (0, 1, 2):
                n = y['ids'].index(y['ids'][k]) + 1
                cut(e.recs[one(p, max_new=48, stop=(y['ids'][k],), **kw)], y, n, 'a stop at token %d' % n)

        run = [e.start('beside%d' % i, session(), **o) for i, o in enumerate(others)]
        e.pump(lambda: all(e.ntok(r) >= 8 for r in run))
        at = os.path.getsize(a.log)
        ids = []
        for i, (y, p) in enumerate(zip(alone, prompts)):
            if i == 2:
                cut(e.recs[one(p, max_new=48, stop=(y['ids'][0],), **kw)], y, 1, 'beside others, a stop at the first token')
            ids.append(one(p, max_new=48, **kw))
        beside = not e.finished(*run)
        e.pump(lambda: e.finished(*run))
        got, seen = ended(at, [r for r, n in zip(ids, LENGTHS) if n < SHORT])
        check(beside, 'the seven wrote on beside every one of them')
        for i, (r, y) in enumerate(zip(ids, alone)):
            x = e.recs[r]
            check(x['ids'] == y['ids'] and x['lp'] == y['lp'], 'beside seven others reply %d is the one written alone (%s)' % (i, first_difference(x, y)))
        check(all(e.recs[r]['ids'] == y['ids'] for r, y in zip(run, want)), 'and the seven wrote what each writes alone')
        if not a.groups:
            said(got, seen, 'beside seven others')
        worst = 1e3 * max(silence(e.recs[r]) for r in run)
        check(worst <= a.gap_ms, 'no reply was silent for more than %.0f ms (%.0f)' % (a.gap_ms, worst))
        print('  first to second token %.1f ms (median)' % second_ms(ids))
        res[name] = dict(tokens=[x['ids'] for x in alone], lp=[x['lp'] for x in alone])
        if name in old:
            check(old[name] == json.loads(json.dumps(res[name])), "the control's replies and log-probabilities are the same")


def while_read(e, a, session, text):
    """Replies whose first token comes while a longer prompt is read: the next window starts from drafts, theirs too"""
    print('%s, while another prompt is read' % FIRST, flush=True)
    others = [dict(prompt=text(3_000_000 + 7000 * i, 1200 + 3 * i), max_new=500, n_top=0) for i in range(3)]
    short = [dict(prompt=text(1_000_000 + 9000 * i, n), max_new=48, n_top=5) for i, n in enumerate((300, 900, 1500, 300, 900, 1500))]

    def one(**kw):
        r = e.start('alone', session(), **kw)
        e.pump(lambda: e.finished(r))
        return e.recs[r]

    want, alone = [one(**o) for o in others], [one(**o) for o in short]
    run = [e.start('beside%d' % i, session(), **o) for i, o in enumerate(others)]
    e.pump(lambda: all(e.ntok(r) >= 8 for r in run))
    at, ids, met = os.path.getsize(a.log), [], []
    for i, o in enumerate(short):
        long = e.start('long%d' % i, session(), text(5_000_000 + 31_000 * i, 12_000), max_new=3, n_top=0)
        time.sleep(0.05)
        r = e.start('short%d' % i, session(), **o)
        e.pump(lambda: e.finished(r, long))
        ids.append(r)
        if e.recs[r]['t_tok'][1] < e.recs[long]['t_tok'][0]:  # a window in between
            met.append((long, r))
    beside = not e.finished(*run)
    e.pump(lambda: e.finished(*run))
    time.sleep(1.5)
    with open(a.log, 'rb') as f:
        f.seek(at)
        tail = f.read().decode(errors='replace')
    said = {int(m[1]): (int(m[2]), int(m[3])) for m in BESIDE.finditer(tail)}
    drafted = {int(m[1]) for m in DRAFTED.finditer(tail)}
    check(beside, 'the three wrote on beside every one of them')
    check(len(met) >= 3, '%d of %d replies wrote while the longer prompt was read' % (len(met), len(ids)))
    whole = sum(said.get(r, (1, 0))[0] == said.get(r, (1, 0))[1] for r, _ in met)
    check(whole == 0 if a.control else 3 * whole >= 2 * len(met), 'beside %d of those prompts every window started from drafts' % whole)
    first = sum(r in drafted for _, r in met)
    if not a.control:
        check(3 * first >= 2 * len(met), '%d of those replies checked drafts in their first step' % first)
    check(all(e.recs[r]['ids'] == y['ids'] and e.recs[r]['lp'] == y['lp'] for r, y in zip(ids, alone)), 'the replies are the ones written alone')
    check(all(e.recs[r]['ids'] == y['ids'] for r, y in zip(run, want)), 'and so are the three beside them')
    worst = 1e3 * max(silence(e.recs[r]) for r in run)
    check(worst <= a.gap_ms, 'no reply was silent for more than %.0f ms (%.0f)' % (a.gap_ms, worst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'), help='ids of real text, 100,000 or more')
    ap.add_argument('--log', required=True, help="rank 0's log of this start")
    ap.add_argument('--gap-ms', type=float, default=600, help="the server's --interleave-gap-ms")
    ap.add_argument('--control', action='store_true', help='the start had DSGB10_KEEP_ROWS=0')
    ap.add_argument('--groups', action='store_true', help='the start had DSGB10_STEP_GROUPS=2')
    ap.add_argument('--only', help='the cases whose name holds this text')
    ap.add_argument('--out')
    ap.add_argument('--against', help="the control's --out")
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    if len(T) < 100_000:
        sys.exit('%s: %d ids, 100,000 are needed' % (a.tokens, len(T)))
    e = Mux(a.socket)
    old = json.load(open(a.against)) if a.against else {}
    res, serial = {}, [0]

    def session():
        serial[0] += 1
        return S0 + (int(time.time()) % 100000) * 1000 + serial[0]

    def text(at, n):
        at %= len(T) - n
        ids = [int(t) for t in T[at:at + n]]
        assert len(ids) == n
        return ids

    if not a.only or a.only in FIRST:
        first_steps(e, a, session, text, res, old)
        if not a.groups:
            while_read(e, a, session, text)
    for c, (name, n, new, samp, top, every, arrival, before) in enumerate(CASES):
        if a.only and a.only not in name:
            continue
        print(name, flush=True)
        at0 = [(c * 40 + i) * 7000 for i in range(n)]
        texts = [text(p, before + 3 * i) if before > 0 else text(p, -before) * 4 for i, p in enumerate(at0)]
        alone = []
        for i in range(n):
            r = e.start('alone%d' % i, session(), texts[i], max_new=new, n_top=top, **samp)
            e.pump(lambda: e.finished(r))
            alone.append(e.recs[r])
        at = os.path.getsize(a.log)
        ids = [e.start('r%d' % i, session(), texts[i], max_new=new, n_top=top, **samp) for i in range(n)]
        e.pump(lambda: all(e.ntok(r) >= 8 for r in ids))
        extra, t_next, k = [], time.time(), 0

        def tick():
            nonlocal t_next, k
            if time.time() >= t_next and not e.finished(*ids) and (every > 0 or k < 1):
                p = 50_000 + c * 9000 + k * (arrival + 13)
                extra.append(e.start('x%d' % k, session(), text(k * 31 + c, 5) + text(p, arrival - 5), max_new=6, n_top=0))
                k, t_next = k + 1, time.time() + (every or 1e9)
            return e.finished(*ids)

        e.pump(tick)
        e.pump(lambda: e.finished(*extra))
        time.sleep(1.5)
        with open(a.log, 'rb') as f:
            f.seek(at)
            kept = kept_of(f.read().decode(errors='replace'))
        recs = [e.recs[r] for r in ids]
        for i, (x, y) in enumerate(zip(recs, alone)):
            d = first_difference(x, y)
            if d is not None or x['lp'] != y['lp']:
                check(False, 'reply %d differs from the one written alone: token %s, log-probabilities %s' % (i, d, 'equal' if x['lp'] == y['lp'] else 'differ'))
        check(all(x['ids'] == y['ids'] and x['lp'] == y['lp'] for x, y in zip(recs, alone)), '%d replies equal the ones written alone, %d arrivals' % (n, len(extra)))
        runs = sum(kept.get(r, (0, 0))[0] for r in ids)
        from_kept = sum(kept.get(r, (0, 0))[1] for r in ids)
        check(all(r in kept for r in ids), 'the engine closed every reply with its runs')
        check(len(extra) > 0 and runs > n, 'the arrivals ended runs: %d runs of %d replies' % (runs, n))
        if a.control:
            check(from_kept == 0, 'no run started from kept rows (%d)' % from_kept)
        elif a.groups:
            print('  %d of %d runs started from kept rows' % (from_kept, runs))
        elif before < 0:
            check(from_kept > 0, 'copying: %d of %d runs started from kept rows' % (from_kept, runs))
        elif every > 0 and n <= 32:
            check(from_kept >= (runs - n) / 3, '%d of %d runs started from kept rows' % (from_kept, runs))
        worst = 1e3 * max(silence(x) for x in recs)
        rate = sum(len(x['ids']) for x in recs) / (max(x['t_tok'][-1] for x in recs) - min(x['t_tok'][0] for x in recs))
        first = 1e3 * max((e.recs[x]['t_tok'][0] - e.recs[x]['t_submit'] for x in extra), default=0)
        res[name] = dict(silence_ms=worst, rate=rate, first_ms=first, kept=from_kept, runs=runs, tokens=[x['ids'] for x in recs])
        print('  longest silence %.0f ms, %.1f tok/s together, an arrival\'s first token at most %.0f ms' % (worst, rate, first))
        if n <= 32:  # more take turns: turns_gap_test.py
            check(worst <= a.gap_ms, 'no reply was silent for more than %.0f ms (%.0f)' % (a.gap_ms, worst))
        if name in old:
            o = old[name]
            print('  against the control: silence %+.0f ms, speed %+.1f %%, first token %+.0f ms' % (worst - o['silence_ms'], 100 * (rate / o['rate'] - 1), first - o['first_ms']))
            check(o['tokens'] == res[name]['tokens'], "the control's replies are the same")
            if every == 0:
                check(first <= 1.05 * o['first_ms'], 'the long prompt was read as fast as in the control (%.0f ms, %.0f)' % (first, o['first_ms']))
            else:
                check(rate >= 0.96 * o['rate'], 'the replies were not slower than in the control')
    if a.out:
        json.dump(res, open(a.out, 'w'))
    print('run_start_gpu %s' % ('FAILED' if fails else 'passed'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
