#!/usr/bin/env python3
"""serve.cpp's restart bookkeeping, read as source (no engine, no GPU): the places a host test cannot reach, each pinned by what it must say.

  restart_sites_selftest.py [serve.cpp]

Exit 0 when every rule holds. The rules, each one a defect once found there or a decision taken:
  1. Server::unspill asks the pool for room (give_back) only for a read that will happen: not for a restart at 0 (nothing_below).
  2. rows_to_compute reads a session's ids before join_ask bounds its deferred units by the plan: with the ids out the history is empty and the plan would be the need's.
  3. restore_ask's fork branch takes the bound n - 1 for a base whose ids are out (lcpmemo::get_or_bound), never the 0 of an empty history.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'serve.cpp')
src = open(SERVE, encoding='utf-8').read()
lines = src.split('\n')
bad = []


def line_of(i):
    return 'serve.cpp:%d: %s' % (i + 1, lines[i].strip()[:110])


# ---- 1. unspill: no room asked for a read that does not happen --------------------------------------------------------------------------------
for i, l in enumerate(lines):
    if 'give_back(room' in l and '"a conversation read back"' in l:
        if 'nothing_below' not in l:
            bad.append('1. unspill asks the pool for room though a restart at 0 reads nothing: %s' % line_of(i))

# ---- 2. rows_to_compute reads the ids before it asks for the join ----------------------------------------------------------------------------
m = re.search(r'int rows_to_compute\((?:.|\n)*?\n  \}\n', src)
if not m:
    bad.append('2. rows_to_compute not found')
else:
    body = m.group(0)
    first_ask = body.find('join_ask(')
    ids = body.find('need_ids(')
    if first_ask < 0 or ids < 0 or ids > first_ask:
        bad.append('2. rows_to_compute does not read the session\'s ids before its first join_ask (the plan needs the history)')

# ---- 3. the fork branch's bound for ids out ---------------------------------------------------------------------------------------------------
m = re.search(r'RestoreAsk restore_ask\((?:.|\n)*?\n  \}\n', src)
if not m or 'get_or_bound(' not in m.group(0):
    bad.append('3. restore_ask does not take lcpmemo::get_or_bound for a base whose ids are out')

if bad:
    for b in bad:
        print('FAIL ' + b)
    print('restart_sites_selftest: %d rules broken' % len(bad))
    sys.exit(1)
print('restart_sites_selftest: all 3 rules hold')
