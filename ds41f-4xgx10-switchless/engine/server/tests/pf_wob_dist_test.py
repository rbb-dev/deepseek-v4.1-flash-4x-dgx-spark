#!/usr/bin/env python3
"""DSGB10_PF_WOB_DIST reaches the prefill's setting: rank 0's start line says how many rows a pass may have and still take the
distributed wo_b (model/prefill.cu prints it only when the setting is on), so the line is what a start with the value 0 lacks and
what a start with another value spells with its own number. Run it once on each start:

  engine-test.sh BIN "--disk-tag wobdist --setenv DSGB10_PF_WOB_DIST=0"   pf_wob_dist_test.py --log LOG --expect 0
  engine-test.sh BIN "--disk-tag wobdist --setenv DSGB10_PF_WOB_DIST=64"  pf_wob_dist_test.py --log LOG --expect 64
  engine-test.sh BIN "--disk-tag wobdist"                                  pf_wob_dist_test.py --log LOG --expect 128   (unset: the default)
  engine-test.sh BIN "--disk-tag wobdist --setenv DSGB10_PF_WOB_DIST=128"  pf_wob_dist_test.py --log LOG --expect 128

LOG is rank 0's engine log, ~/dsgb10/logs/engine-pf_wob_dist_test.log under engine-test.sh. A mutation test: it passes the engine as
built and fails a prefill that ignores the setting (it cannot be RED on main). The engine must also answer a request: the setting never
changes a reply, so a start that took it is a start that runs. Exit 0 pass, 1 a check failed, 2 the premise was not reached (no start
lines in the log, or the engine did not answer).
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x776f626400000000  # 'wobd'
LINE = re.compile(r'rank (\d+): wo_b by every rank\'s own slice on all rows.*\(DSGB10_PF_WOB_DIST\): passes of up to (\d+) rows')
START = re.compile(r'^rank 0: ', re.M)
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    if not cond:
        fails += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'))
    ap.add_argument('--log', default=os.path.expanduser('~/dsgb10/logs/engine-pf_wob_dist_test.log'))
    ap.add_argument('--expect', type=int, required=True, help='the setting the engine started with: 0 (off), or 1 to 128')
    a = ap.parse_args()
    if not 0 <= a.expect <= 128:
        sys.exit('--expect: 0 to 128')
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    rid = e.start('wobdist', S0 + 1, T[:300], max_new=8, n_top=0)
    e.pump(lambda: e.finished(rid))
    rec = e.recs[rid]
    if rec['done']['reason'] == 'error' or len(rec['ids']) != 8:
        print('pf_wob_dist_test: NOT REACHED: the engine did not answer a request (%s)' % rec['done']['error'])
        sys.exit(2)
    text = open(a.log, errors='replace').read()
    if not START.search(text):
        print('pf_wob_dist_test: NOT REACHED: %s has no start line of rank 0 (is it the log of this start?)' % a.log)
        sys.exit(2)
    lines = [(int(m.group(1)), int(m.group(2))) for m in LINE.finditer(text)]
    mine = [n for r, n in lines if r == 0]
    if a.expect == 0:
        check(not mine, 'the setting 0: rank 0 prints no distributed wo_b line (%s)' % lines)
    else:
        check(mine == [a.expect], 'the setting %d: rank 0 prints "passes of up to %d rows" once (%s)' % (a.expect, a.expect, lines))
    print('reply ids %s' % list(rec['ids']))
    print('PASS' if fails == 0 else 'FAIL: %d check(s)' % fails)
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
