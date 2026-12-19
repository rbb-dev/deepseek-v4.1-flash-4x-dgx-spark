#!/usr/bin/env python3
"""The log-probabilities a request gets are the model's own distribution (temperature 1), whatever temperature chose the tokens.
Through rank 0's socket, one session at a time, on the same prompt:

  * the top alternatives of the first generated token of a request at temperature 0.2 and of one at temperature 0.7 carry the same
    log-probabilities, within TOL, as the ones of a request at temperature 1 (and of a greedy request): the first token's
    distribution depends on the prompt alone;
  * the log-probability of the first token a request at temperature 0.2 sampled equals what the temperature-1 request lists for that id;
  * the tokens of a seeded request at temperature 0.2 are the same on a second run (the sampled tokens are not touched by what is
    reported).

  python3 engine/server/tests/logprob_temperature_test.py [--socket /tmp/dsgb10-engine.sock] [--tokens tokens.npy]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine, load_npy_i32  # noqa: E402

S0 = 0x6c70746d00000000  # 'lptm'
TOL = 1e-3
N_TOP = 3

fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'))
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Engine(a.socket)
    prompt = T[0:1000]
    runs = {}
    for k, temp in enumerate((1.0, 0.0, 0.2, 0.7)):
        runs[temp] = e.run(S0 + k, prompt, max_new=4, temp=temp, seed=4242, n_top=N_TOP, keep=False)
        check(runs[temp]['reason'] in ('length', 'stop') and runs[temp]['top'], 'temperature %g: the request ran and listed its top %d' % (temp, N_TOP))
    ref = runs[1.0]['top'][0]
    print('  temperature 1 lists %s' % ref)
    check([i for i, _ in ref] == [i for i, _ in runs[0.0]['top'][0]], 'the greedy request lists the same ids as temperature 1')
    for temp in (0.0, 0.2, 0.7):
        top = runs[temp]['top'][0]
        worst = max(abs(x[1] - y[1]) for x, y in zip(top, ref))
        check([i for i, _ in top] == [i for i, _ in ref] and worst < TOL,
              'temperature %g lists the log-probabilities of temperature 1 (largest difference %.4g, tolerance %g): %s' % (temp, worst, TOL, top))
    lp = dict(ref)
    first = runs[0.2]['ids'][0]
    if first in lp:
        d = abs(runs[0.2]['lp'][0] - lp[first])
        check(d < TOL, 'the first token sampled at temperature 0.2 (id %d) reports %.4f, the model\'s own %.4f' % (first, runs[0.2]['lp'][0], lp[first]))
    else:
        check(False, 'the first token sampled at temperature 0.2 (id %d) is among the top %d of temperature 1' % (first, N_TOP))
    again = e.run(S0 + 9, prompt, max_new=4, temp=0.2, seed=4242, n_top=N_TOP, keep=False)
    check(again['ids'] == runs[0.2]['ids'], 'the same seed at temperature 0.2 gives the same tokens again: %s' % (again['ids'],))
    print('logprob_temperature_test: %s' % ('all pass' if not fails else '%d failed' % fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
