#!/usr/bin/env python3
"""No instruction reads a uniform register that nothing in its kernel writes (ptxas 13.0 did this to cp.async.L2::cache_hint).

  sass_ur_check.py OBJECT_OR_SASS... [--cuobjdump PATH]   exit 0 clean, 1 an unwritten register is read, 2 no kernel found
"""
import argparse
import re
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument('paths', nargs='+')
ap.add_argument('--cuobjdump', default='/usr/local/cuda/bin/cuobjdump')
a = ap.parse_args()


def kernels(obj):
    out, cur = {}, None
    text = open(obj, errors='replace').read() if obj.endswith('.sass') else subprocess.run(
        [a.cuobjdump, '-sass', obj], capture_output=True, text=True, check=True).stdout
    for line in text.splitlines():
        m = re.search(r'Function : (\S+)', line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        g = re.match(r'\s*/\*[0-9a-f]{4,}\*/\s+(.*?);', line)
        if cur and g:
            out[cur].append(g.group(1).strip())
    return out


def unwritten(ins):
    written, used = set(), {}
    for x in ins:
        p = re.sub(r'^@!?U?P\w+\s+', '', x).split(None, 1)
        if len(p) < 2:
            continue
        op, ops = p[0], [o.strip() for o in p[1].split(',')]
        k = 0
        while k < len(ops) and re.fullmatch(r'!?U?P(\d|T)', ops[k]):  # predicate results come first
            k += 1
        m = re.fullmatch(r'UR(\d+)', ops[k] if k < len(ops) else '')
        dst = None
        if m and not op.startswith(('ST', 'RED', 'BRA', 'LDGSTS', 'LDSTS', 'UBLKCP', 'SU')):
            width = 4 if '.128' in op else 2 if ('.64' in op or '.WIDE' in op) else 1
            written.update(int(m.group(1)) + i for i in range(width))
            dst = k
        for i, o in enumerate(ops):
            if i != dst:
                for u in re.findall(r'\bUR(\d+)\b', o):
                    used.setdefault(int(u), x)
    return {u: x for u, x in used.items() if u not in written}


seen = bad = 0
for path in a.paths:
    for name, ins in kernels(path).items():
        seen += 1
        u = unwritten(ins)
        if u:
            bad += 1
            print('UNWRITTEN %s: UR%s, e.g. %s' % (name, sorted(u)[:4], next(iter(u.values()))))
print('sass_ur_check: %d kernels, %d read an unwritten uniform register' % (seen, bad))
sys.exit(2 if not seen else 1 if bad else 0)
