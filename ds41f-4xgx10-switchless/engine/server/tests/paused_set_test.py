#!/usr/bin/env python3
"""A long prompt's pass is paused, the only reply ends, and at that step a prompt comes that is read whole: it must not take the paused pass's buffers.

  python3 engine/server/tests/paused_set_test.py --socket S --tokens TOKENS.npy [--trials 16] [--unit U]

Every reply must be the one the prompt gives alone. The run fails if no trial hits the moment (read from the journal of --unit)."""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import CANCEL, load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

LONG, WHOLE = 40000, 30000  # the other one is read whole and has more rows than the long one has left

ap = argparse.ArgumentParser()
ap.add_argument('--socket', required=True)
ap.add_argument('--tokens', required=True)
ap.add_argument('--trials', type=int, default=16)
ap.add_argument('--unit', default='pico-engine')
a = ap.parse_args()
T = list(load_npy_i32(a.tokens))
while len(T) < LONG + WHOLE + 400:
    T += T[7:]
e = Mux(a.socket)
S0 = 0x7061757300000000 + (int(time.time()) << 8) % (1 << 32)  # session ids of this run
sess = iter(range(S0, S0 + 1 << 20))


def prompt(k, n, at):  # cold every time
    return [1000 + k] + T[at:at + n - 1]


def alone(p):
    r = e.start('alone', next(sess), p, max_new=4)
    e.pump(lambda: e.finished(r))
    return e.recs[r]['ids']


held = 0


def beside(req, since):  # whether `req` was read beside a paused pass
    j = subprocess.run(['journalctl', '--user', '-u', a.unit, '--since', '@%d' % since, '-o', 'cat', '--no-pager'], capture_output=True, text=True).stdout
    return 'serve: req %d: read whole on the standing set, beside the paused pass' % req in j


for k in range(a.trials):
    L, W = prompt(2 * k, LONG, 0), prompt(2 * k + 1, WHOLE, LONG)
    reply = e.start('reply', next(sess), prompt(5000 + k, 40, 300), max_new=2000)
    e.pump(lambda: e.ntok(reply) >= 12)
    lng = e.start('long', next(sess), L, max_new=4)
    t0, wait = time.time(), 0.3 + 0.06 * k
    n = [0]

    def due():
        if time.time() - t0 < wait:
            n[0] = e.ntok(reply)
            return False
        return e.ntok(reply) > n[0]  # a step of the reply has just ended

    e.pump(due)
    out = []
    e.s, sock = type('Hold', (), {'sendall': lambda self, b: out.append(b), 'recv': lambda self, m: sock.recv(m)})(), e.s
    new = e.start('new', next(sess), W, max_new=4)
    e.cancel(reply)
    e.s = sock
    sock.sendall(b''.join(out))
    e.pump(lambda: e.finished(reply, lng, new), timeout=90)
    r, x = e.recs[new], e.recs[lng]
    first = beside(new, int(t0))
    held += first
    same = r['ids'] == alone(W) and x['ids'] == alone(L)
    print('trial %2d: the new prompt %.2f s after the long one: first words after %.2f and %.2f s, %s; %s' %
          (k + 1, wait, r['t_tok'][0] - r['t_submit'], x['t_tok'][0] - x['t_submit'], 'beside the paused pass' if first else 'not beside it',
           'both as alone' if same else 'NOT AS ALONE'), flush=True)
    if not same:
        sys.exit(1)
print('paused_set_test: %d trials, the moment met in %d: %s' % (a.trials, held, 'passed' if held else 'FAILED (never met)'))
sys.exit(0 if held else 1)
