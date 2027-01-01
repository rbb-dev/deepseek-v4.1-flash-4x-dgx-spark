#!/usr/bin/env python3
"""A conversation changed far back (server/restart_plan.h run_up), on the four Sparks through rank 0's socket: every reply, token
for token and with its log-probabilities, is the one of the same prompt read cold.

  python3 engine/server/tests/run_up_gpu.py --socket S --tokens T.npy
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pixel_client import pixel_submit, rows_of  # noqa: E402
from serve_test import bits, load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402
from snap_test import bound  # noqa: E402

S0 = 0x72756e7570000000  # 'runup'
UP, KEEP = 2560, 128
fails = ups = 0


def check(ok, what):
    global fails
    print('  %s: %s' % ('ok' if ok else 'FAIL', what), flush=True)
    fails += not ok


def main():
    global ups
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    a = ap.parse_args()
    T = [int(x) for x in load_npy_i32(a.tokens)]
    e, ids = Mux(a.socket), iter(range(1, 1 << 20))
    sid = lambda: S0 + next(ids)
    other = lambda p, n, k=0: [T[p] % 100000 + 1 + k] + T[210000 + 97 * k + p % 7000:][:n - 1]  # n ids that part from T at p
    run = lambda s, prompt, n=24, **kw: e.run(s, prompt, max_new=n, n_top=2, stop=(), **kw)

    def cold(prompt, n=24):
        o = run(sid(), prompt, n, keep=False)
        assert o['cached'] == 0
        return o

    def same(what, o, c, p, n, near):
        """near: the bookmark at or before p"""
        global ups
        q = min(p, n - KEEP) // 2 * 2
        want = q if q - UP > near else None
        ups += want is not None
        check(not o['error'] and bits(what, o, c) and (want is None or o['cached'] == want), '%s: %d of %d kept%s' % (
            what, o['cached'], n, '' if want is None else ' [%d]' % want))

    N = 200000
    A = sid()
    run(A, T[:N], 1)
    near = lambda p, n=N: bound(p, n, 1024)
    print('forks of a conversation of %d' % N)
    for p, new in [(50000, x) for x in (1, 2, 64, 127, 128, 129, 130, 300, 1023, 1024, 3600, 4200, 20000)] + [(50001, 300), (50001, 127), (49999, 4200)] + [
            (p, 300) for p in (2561, 2562, 2563, 2600, 8191, 8192, 8193, 12289, 16383, 16385, 24575, 24577, 90113, 131071)]:
        prompt = T[:p] + other(p, new)
        same('at %d, %d new' % (p, new), run(sid(), prompt, base=A), cold(prompt), p, len(prompt), near(p))

    print('the next one from the same place, and the turn after')
    p = 50000
    F = sid()
    first = T[:p] + other(p, 400, 1)
    run(F, first, 1, base=A)
    again = T[:p] + other(p, 500, 2)
    o = run(sid(), again, base=F)
    check(bits('from the bookmark it left', o, cold(again)) and o['cached'] == p, 'a second fork there reads nothing twice (%d kept)' % o['cached'])
    more = first + T[190000:190300]
    o = run(F, more)
    check(bits('its next turn', o, cold(more)) and o['cached'] >= len(first) - 2, 'the turn after a run-up (%d kept)' % o['cached'])

    print('one conversation, changed further and further back')
    G = sid()
    hist = T[:150000]
    run(G, hist, 1)
    for p, new in ((60001, 300), (40000, 4200), (20000, 130), (9001, 1200), (2562, 200)):
        hist = T[:p] + other(p, new, 3)
        o, c = run(G, hist, 1), cold(hist, 1)
        check(bits('back to %d' % p, o, c), '%d new, %d kept' % (new, o['cached']))

    print('off its line, and with the base writing')
    for i in range(40):
        run(sid(), T[3000 * i:3000 * i + 200], 1)
    prompt = T[:70001] + other(70001, 700)
    same('from the store', run(sid(), prompt, base=A), cold(prompt), 70001, len(prompt), near(70001))
    c = cold(prompt, 1)
    rb = e.start('base', A, T[:N] + T[180000:180100], max_new=300)
    e.pump(lambda: e.ntok(rb) >= 20)
    rf = e.start('fork', sid(), prompt, base=A, max_new=1, n_top=2)
    e.pump(lambda: e.finished(rb, rf))
    check(e.recs[rf]['ids'] == c['ids'] and e.recs[rf]['lp'] == c['lp'], 'a fork while its base writes: its first token')

    print('beside four replies, cancelled and sent again')
    dec = [e.start('reply', sid(), T[30000 + 3000 * i:31000 + 3000 * i], max_new=6000) for i in range(4)]
    e.pump(lambda: all(e.ntok(r) >= 8 for r in dec))
    H = sid()
    w = e.start('whole', H, T[:120000], max_new=1)
    e.pump(lambda: e.finished(w))
    for k, (p, new, wait) in enumerate(((45001, 20000, .01), (45001, 20000, .12), (30000, 20000, .3), (30000, 300, .02), (18001, 9000, .2))):
        prompt = T[:p] + other(p, new, 5 + k)
        r = e.start('cancelled', H, prompt, max_new=1)
        t = time.time() + wait
        e.pump(lambda: time.time() >= t)
        e.cancel(r)
        e.pump(lambda: e.finished(r))
        r = e.start('again', H, prompt, max_new=1, n_top=2)
        e.pump(lambda: e.finished(r))
        prompt_cold = e.start('cold', sid(), prompt, max_new=1, n_top=2, keep=False)
        e.pump(lambda: e.finished(prompt_cold))
        x, y = e.recs[r], e.recs[prompt_cold]
        check(x['ids'] == y['ids'] and x['lp'] == y['lp'], 'at %d, %d new, cancelled after %.2f s: then its first token (%d kept)' % (p, new, wait, x['done']['cached']))
    for r in dec:
        e.cancel(r)
    e.pump(lambda: e.finished(*dec))

    print('with an image before, inside and after the rows read again')
    rnd = random.Random(7)
    im = (39, 39, bytes(rnd.getrandbits(8) for _ in range(588 * 39 * 39)))
    R, head = rows_of(39, 39), 20000
    for what, at in (('before', head + R + 9000), ('inside', head + R + 1000), ('at its border', head + R + UP), ('right behind', head + R + 1)):
        tail = at - head - R
        pix = lambda s, t, n, keep=True: e.collect(pixel_submit(e, s, T[:head], [im], max_new=n, top=2, tail=t, stops=(), keep=keep))
        I = sid()
        pix(I, T[40000:130000], 1)
        new = T[40000:40000 + tail] + other(40000 + tail, 300, 7)
        o, c = pix(I, new, 8), pix(sid(), new, 8, False)
        check(c['cached'] == 0 and bits('image ' + what, o, c), 'an image %s: %d of %d kept' % (what, o['cached'], o['prompt']))
    check(ups >= 20, '%d restarts were run-ups' % ups)
    print('run_up_gpu: %s' % ('%d FAILED' % fails if fails else 'all checks pass'))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
