#!/usr/bin/env python3
"""What a kernel does ahead of its PDL wait, and what stands in front of its start sign, in the machine code.

  sass_early_check.py OBJECT_OR_SASS... [--cuobjdump PATH]   exit 0 clean, 1 a kernel breaks its rule, 2 none of RULES found
"""
import argparse
import re
import subprocess
import sys

LOAD = 'loads'    # its first loads stand before its wait
FENCE = 'fence'   # a fence in front of each start sign, no access between
AFTER = 'after'   # and the sign stands behind the kernel's own wait
RULES = [  # kernel, what it has to do
    (r'k_gemv_fp8_r16I', LOAD),
    (r'k_gemv_fp8_rgI', LOAD),
    (r'k_gemv_fp8_rsI', LOAD),
    (r'k_gemv_fp8_rpI', LOAD),
    (r'k_gemv_fp8z_parI', LOAD),
    (r'attn_kernelE', LOAD),
    (r'attn_row_kernelI', LOAD),
    (r'index_dense_kernelI', LOAD),
    (r'k_moe_upI', FENCE + AFTER),
    (r'k_moe_up_v2I', FENCE + AFTER),
    (r'k_moe_up_r16I', FENCE + AFTER),
    (r'k_moe_up_rgI', FENCE + AFTER),
    (r'k_moe_scatter', FENCE + AFTER),
    (r'k_moe_sortpos', FENCE + AFTER),
    (r'k_moe_up_wsI', LOAD + FENCE),
    (r'k_moe_down_pI', LOAD),
    (r'k_gemm_fp8I', LOAD),
    (r'k_gemm_fp8_sum4', LOAD),
    (r'k_gemm16I', LOAD),
    (r'kv_write_kernelE', FENCE),
    (r'emit_kernelE', FENCE),
    (r'carry_kernelE', FENCE),
]

ap = argparse.ArgumentParser()
ap.add_argument('paths', nargs='+')
ap.add_argument('--cuobjdump', default='/usr/local/cuda/bin/cuobjdump')
a = ap.parse_args()


def fenced(ops, i):
    for o in reversed(ops[:i]):
        if re.match(r'MEMBAR\S*\.(GPU|SYS)', o):
            return True
        if re.match(r'(LDG|ST|STG|ATOM|RED|LDGSTS)(\.|$)', o):
            return False
    return False


seen = bad = 0
for path in a.paths:
    text = open(path, errors='replace').read() if path.endswith('.sass') else subprocess.run(
        [a.cuobjdump, '-sass', path], capture_output=True, text=True, check=True).stdout
    for part in text.split('Function : ')[1:]:
        name = part.split(None, 1)[0]
        what = next((w for r, w in RULES if re.search(r'\d' + r, name)), None)
        if not what:
            continue
        ops = [m.group(1) for m in re.finditer(r'/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)', part)]
        wait = max((i for i, o in enumerate(ops) if o == 'ACQBULK'), default=len(ops))  # of several places the last
        signs = [i for i, o in enumerate(ops) if o == 'PREEXIT']
        seen += 1
        why = None
        if not signs:
            why = 'never lets the next kernel start early'
        elif AFTER in what and signs[0] < wait:
            why = 'lets the next kernel start before its own wait'
        elif FENCE in what and not all(fenced(ops, i) for i in signs):
            why = 'no fence in front of its start sign'
        elif LOAD in what and not any(re.match(r'LDG(STS)?\..*\b128\b', o) for o in ops[:wait]):
            why = 'waits before its first load'
        if why:
            bad += 1
            print('LATE     %s: %s' % (name, why))
print('sass_early_check: %d kernels, %d late' % (seen, bad))
sys.exit(2 if not seen else 1 if bad else 0)
