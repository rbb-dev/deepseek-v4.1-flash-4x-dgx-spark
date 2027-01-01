#!/usr/bin/env python3
"""Texts written ahead (model/ahead.h), on the four Sparks through rank 0's socket: a reply written beside a text is token for token,
and in its log-probabilities, the one written without. With --log the closing lines must show large steps that took from a text.

  python3 engine/server/tests/ahead_gpu.py --socket S --tokens T.npy [--log LOG]"""
import argparse
import os
import re
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x6168656164000000  # 'ahead'
AHEAD = 0x0A
LINE = re.compile(r'serve: req \d+ texts written ahead: (\d+) placed, (\d+) voided.*?16: (\d+) \((\d+) of (\d+)\), 32: (\d+) \((\d+) of (\d+)\), 64: (\d+) \((\d+) of (\d+)\), 128: (\d+) \((\d+) of (\d+)\)')
fails = 0


def check(ok, what):
    global fails
    print('  %s: %s' % ('ok' if ok else 'FAIL', what), flush=True)
    fails += not ok


def fnv(at, ids):
    h = 14695981039346656037
    for b in struct.pack('<II%dI' % len(ids), at, len(ids), *ids):
        h = (h ^ b) * 1099511628211 & 0xffffffffffffffff
    return h


def send(e, rid, at, ids, serial, flip=0):
    e.send(AHEAD, struct.pack('<QQIIII', rid, fnv(at, ids) ^ flip, at, len(ids), serial, 0) + struct.pack('<%dI' % len(ids), *ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--log')
    a = ap.parse_args()
    T = [int(x) for x in load_npy_i32(a.tokens)]
    e, n = Mux(a.socket), 0
    log0 = os.path.getsize(a.log) if a.log else 0

    def reply(prompt, most, texts=(), others=(), stop_at=None, **kw):
        """texts: (after so many tokens, place, ids, flip) in order; others: (after so many tokens, prompt) of short requests beside it"""
        nonlocal n
        n += 1
        rid = e.start('reply', S0 + n, prompt, max_new=most, n_top=2, keep=False, **kw)
        todo, more = list(texts), list(others)
        while not e.finished(rid):
            e.pump(lambda: e.finished(rid) or (todo and e.ntok(rid) >= todo[0][0]) or (more and e.ntok(rid) >= more[0][0]) or (stop_at and e.ntok(rid) >= stop_at))
            if stop_at and e.ntok(rid) >= stop_at:
                e.cancel(rid)
                stop_at = None
            if todo and e.ntok(rid) >= todo[0][0]:
                _, at, ids, flip = todo.pop(0)
                send(e, rid, at, ids, len(texts) - len(todo), flip)
            if more and e.ntok(rid) >= more[0][0]:
                n += 1
                e.start('beside', S0 + n, more.pop(0)[1], max_new=4, keep=False)
        e.pump(lambda: all(r['done'] for r in e.recs.values()))
        r = e.recs[rid]
        return r, (len(r['ids']) - 1) / max(1e-9, r['t_tok'][-1] - r['t_tok'][0]) if len(r['ids']) > 1 else 0

    M = 700
    for k, (name, kw) in enumerate((('greedy', {}), ('greedy, another text', {}), ('sampled', dict(temp=0.8, top_p=0.95, seed=7)))):
        prompt = T[40000 * k:40000 * k + 900 + k]
        ref, v0 = reply(prompt, M, **kw)
        w = ref['ids']
        bad = lambda at, q, m: w[at:q] + [5] * (at + m - q)  # right up to token q
        cases = [
            ('the whole rest', [(8, 5, w[5:], 0)], ()),
            ('a place already behind it', [(60, 2, w[2:500], 0)], ()),
            ('wrong from its first word', [(8, 6, [5] * 600, 0)], ()),
            ('wrong in the first step', [(8, 6, bad(6, 30, 600), 0)], ()),
            ('wrong in a step of 32', [(8, 6, bad(6, 70, 600), 0)], ()),
            ('wrong in a step of 128', [(8, 6, bad(6, 230, 600), 0)], ()),
            ('three texts, one after the other', [(8, 6, bad(6, 90, 300), 0), (130, 120, w[120:300], 0), (200, 190, w[190:], 0)], ()),
            ('replaced while in use', [(8, 6, w[6:400], 0), (200, 190, w[190:], 0)], ()),
            ('taken back', [(8, 6, w[6:], 0), (90, 0, [], 0)], ()),
            ('a wrong check value', [(8, 6, w[6:], 1)], ()),
            ('requests beside it', [(8, 6, w[6:], 0)], [(40, T[90000:90060]), (150, T[91000:91800]), (420, T[92000:92040])]),
        ]
        print('%s: %d tokens, %.0f tokens/s without a text' % (name, len(w), v0))
        for what, texts, others in cases:
            r, v = reply(prompt, M, texts, others, **kw)
            check(r['ids'] == w and r['lp'] == ref['lp'] and not r['done']['error'], '%s: %d tokens, %.0f tokens/s' % (what, len(r['ids']), v))
        r, _ = reply(prompt, M, [(8, 6, w[6:], 0)], stop_at=150, **kw)
        m = len(r['ids'])
        check(r['ids'] == w[:m] and m < M, 'cancelled inside it: %d tokens' % m)
        r, _ = reply(prompt, M, **kw)
        check(r['ids'] == w and r['lp'] == ref['lp'], 'and then without a text again')
    if a.log:
        time.sleep(1)
        with open(a.log, errors='replace') as f:
            f.seek(log0)
            got = [[int(x) for x in m.groups()] for m in LINE.finditer(f.read())]
        s = [sum(x) for x in zip(*got)] if got else [0] * 14
        check(len(got) >= 27 and all(s[i] for i in (2, 5, 8, 11)), '%d replies with texts: %d placed, %d voided; steps of up to 16 rows %d, 32 %d, 64 %d, 128 %d' % (len(got), s[0], s[1], s[2], s[5], s[8], s[11]))
    print('ahead_gpu: %s' % ('%d FAILED' % fails if fails else 'all checks pass'))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
