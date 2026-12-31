#!/usr/bin/env python3
"""No kernel reads before its PDL wait what its PDL predecessor may still be writing.

A kernel launched with PDL starts while the kernel before it runs; `griddepcontrol.wait` (`pdl_wait()`, ACQBULK in the SASS)
is where that kernel's output becomes safe to read. ptxas moves an ld.global.nc (`__ldg`, a `const __restrict__` read) above
the wait when it likes, whatever the source order; the slice-serial GEMV read its tile's scales there and now and then got the
previous call's. So this check reads the SASS (`cuobjdump -sass`) and, for every kernel with a wait, follows each global load
scheduled before it (but the weights' streaming loads, `.NA`) back to the kernel parameters its address comes from. A load that
reaches a parameter holding the predecessor's output fails, unless the kernel's family is on ALLOW with the reason.

Which parameters hold a predecessor's output: the kernels here take them first, at c[0x0][0x380] and 0x388 (the activations
or the tile: x, xq / xs, NormIn's x, G16Args' x, at / sc); FAMILIES names other offsets where a family differs. Parameters
start at 0x380 on this target. The register slice is by name (a .64 / .WIDE / LDC.64 result writes the next register too, an
LDCU.128 the next three); predicates are not followed.

The image encoder's kernels (vision/vit_kernels.cu) are in FAMILIES; the GEMM's A tile is read by cp.async
(LDGSTS), which --ldgsts scans as loads (tools/sass_pdl_vit_check.sh runs it on the real build).

  sass_pdl_check.py OBJECT_OR_SASS [--cuobjdump PATH] [-v] [--ldgsts]   exit 0 clean, 1 early read, 2 no wait
"""
import argparse
import re
import subprocess
import sys

PRODUCED = {'0x380', '0x388'}  # parameters that hold the predecessor's output, unless FAMILIES says otherwise
# name regex -> its own set (moe.cu's Params: xq 0x380, xs 0x388, idx 0x390, wts 0x398, M, MoeWeights w at 0x3a8 (12 pointers,
# 3 ScaleCodes: to 0x438), hq 0x438, hs 0x440). The up kernels read the norm's xq / xs and the router's idx / wts; the down kernels
# read the up kernel's hq / hs. The down kernels' early reads of idx / wts are not counted: the router finished before the up
# kernel let the down grid start (kernels/moe.cu build_union_w), and they read them with coherent loads.
FAMILIES = {
    r'k_moe_up_ws': {'0x380', '0x388', '0x460', '0x468'},  # prefill.cu's MoePArgs: hq 0x478, hs 0x480; tiles and ntiles are ready (ld_tile)
    r'k_moe_down_pI': {'0x460', '0x468', '0x470', '0x478', '0x480', '0x490'},
    r'k_moe_up': {'0x380', '0x388', '0x390', '0x398'},
    r'k_moe_down': {'0x438', '0x440'},
    r'k_gemm(16|_fp8)': {'0x380', '0x388'},
    r'k_gemm': {'0x380', '0x3d0'},
    r'k_attn': {'0x380', '0x390', '0x3a0'},
    r'k_rmsnorm': {'0x380'},
    r'hc_post_kernel': {'0x380', '0x390', '0x398'},  # res 0x388: an earlier sublayer's
    r'router3_kernel': {'0x380'},  # 0x388: the gate's bias
    r'k_cert4_scan': {'0x3f0'},  # Cert4 a, then x
    r'k_engram_combine': {'0x388'},  # x 0x380: the stream before the layer
    r'\d(attn_row|attn)_kernel': {'0x380'},  # AttnArgs: q 0x380, pos 0x388 is the step's input
}
EITHER = r'k_moe_(up_ws|down_p)I|11attn_kernelE'  # they wait at one of several places; the last one counts
BEHIND = r'15attn_row_kernelI'  # its loads of q are part of the wait
ALLOW = {}  # name regex -> why its early reads of those parameters are safe (none today)
# The experts' second kernels that take the experts over from the first one while it runs (moe.cu hand_wait: templates with HAND, FX 512): what orders their
# reads of hq / hs is not the PDL wait, which only ends their look at a count that does not come, but the fence behind each count seen (__threadfence: a MEMBAR and
# the CCTL.IVALL that drops the L1's lines). name regex -> the fences before the first such read: the list of experts, then the first expert's count.
HANDED = {
    r'10k_moe_downILi\d+ELi\d+ELb1ELb1E': 2,
    r'14k_moe_down_t16ILi\d+ELi\d+ELb1E': 2,
    r'13k_moe_down_raILb1ELi3ELi0ELi(5[2-9]\d|[6-9]\d\d)E': 2,
}

ap = argparse.ArgumentParser()
ap.add_argument('path')
ap.add_argument('--cuobjdump', default='/usr/local/cuda/bin/cuobjdump')
ap.add_argument('-v', action='store_true')
ap.add_argument('--ldgsts', action='store_true', help='also scan LDGSTS (cp.async global -> shared) as loads')
a = ap.parse_args()
text = open(a.path, errors='replace').read() if a.path.endswith('.sass') else subprocess.run(
    [a.cuobjdump, '-sass', a.path], capture_output=True, text=True, check=True).stdout

kernels, cur = {}, None
for line in text.splitlines():
    m = re.search(r'Function : (\S+)', line)
    if m:
        cur = m.group(1)
        kernels[cur] = []
    elif cur and re.search(r'/\*[0-9a-f]{4,}\*/', line):  # five digits past 0xfff0
        kernels[cur].append(line.split(';')[0].split('*/', 1)[-1].strip())

REG = re.compile(r'\b(U?R\d+)\b')


def dests(ins):
    body = re.sub(r'^@!?U?P\w+\s+', '', ins)
    parts = body.split(None, 1)
    if len(parts) < 2:
        return set(), ''
    op, rest = parts
    if op.startswith(('ST', 'RED', 'ATOM', 'BRA', 'BAR', 'EXIT', 'ISETP', 'FSETP', 'PLOP3', 'BSSY', 'BSYNC')):
        return set(), rest
    first = rest.split(',')[0].strip()
    m = re.match(r'(U?R)(\d+)', first)
    if not m:
        return set(), rest
    w = 4 if ('LDCU.128' in op or 'LDC.128' in op) else 2 if ('.64' in op or '.WIDE' in op) else 1
    return {'%s%d' % (m.group(1), int(m.group(2)) + k) for k in range(w)}, rest[len(rest.split(',')[0]):]


def params_of(ins, idx):
    # the address, not desc[..]; an LDGSTS ends with its zero-fill predicate
    m = re.search(r'(?:desc\[U?R\d+\])?\[(U?R)(\d+)(?:\.64)?[^\]]*\]\s*(?:,\s*!?U?P\w+)?\s*$', ins[idx].split(',', 1)[-1])
    if not m:
        return set()
    regs = {'%s%d' % (m.group(1), int(m.group(2)) + k) for k in range(2)}
    found = set()
    for j in range(idx - 1, -1, -1):
        d, srcs = dests(ins[j])
        if d & regs:
            regs = (regs - d) | set(REG.findall(srcs))
            found |= set(re.findall(r'c\[0x0\]\[(0x[0-9a-f]+)\]', srcs))
            # an LDCU.128 / LDC.64 of 0x380 reads 0x380 .. 0x38f / 0x387: count the offsets it covers
            m2 = re.search(r'LDCU?\.(64|128)', ins[j])
            if m2:
                for o in re.findall(r'c\[0x0\]\[(0x[0-9a-f]+)\]', srcs):
                    found |= {hex(int(o, 16) + 8 * k) for k in range(int(m2.group(1)) // 64)}
    return found


checked = bad = handed = 0
for name, ins in kernels.items():
    waits = [i for i, x in enumerate(ins) if 'ACQBULK' in x]
    if not waits:
        continue
    w = waits[-1 if re.search(EITHER, name) else 0]
    checked += 1
    fences = next((n for p, n in HANDED.items() if re.search(p, name)), 0)
    if fences:
        inv = [i for i, x in enumerate(ins) if 'CCTL.IVALL' in x and any('MEMBAR' in y for y in ins[max(0, i - 12):i])]
        w = inv[fences - 1] if len(inv) >= fences else len(ins)  # no such fence: every read of them is early
        handed += 1
    produced = next((s for p, s in FAMILIES.items() if re.search(p, name)), PRODUCED)
    hits = []
    behind = len(waits) > 1 and re.search(BEHIND, name)
    waited = False
    for i in range(len(ins) if behind else w):
        if behind and re.search(r'ACQBULK|\bBRA|\bBRX|\bJMP|\bCALL|\bRET', ins[i]):
            waited = 'ACQBULK' in ins[i]
        is_load = re.search(r'\bLDG\.', ins[i]) or (a.ldgsts and re.search(r'\bLDGSTS\.', ins[i]))
        if is_load and '.NA.' not in ins[i] and not (behind and waited):
            p = params_of(ins, i) & produced
            if p:
                hits.append('%s <- %s' % (ins[i].split()[1] if ins[i].startswith('@') else ins[i].split()[0], ','.join(sorted(p))))
    if not hits:
        continue
    why = next((r for p, r in ALLOW.items() if re.search(p, name)), None)
    if why:
        if a.v:
            print('allowed  %s: %d (%s)' % (name, len(hits), why))
        continue
    bad += 1
    print('EARLY    %s: reads the predecessor\'s output before its wait: %s' % (name, ' | '.join(hits[:3])))
print('sass_pdl_check: %d kernels with a PDL wait (%d of them take over expert by expert); %d read their predecessor\'s output before it' % (checked, handed, bad))
sys.exit(2 if checked == 0 else 1 if bad else 0)
