#!/usr/bin/env python3
"""The tables of docs/benchmarks.md from tools/bench/readme-bench.sh runs: one column a run folder, one row a measurement (the median of the
measured runs; the warm runs are not counted: RUN_DIR/warm is never read, the edit sessions' records of the measured pass are
RUN_DIR/edit, the warm pass's are RUN_DIR/warm/edit). Writes SUMMARY.md in the first folder's parent and prints it. The long
prompts beside decoders are named by the size the bench asked for (nominal: 3.6 characters a token, the tokens are not counted).
The long-context test's rows (readme-bench.sh's longctx) come from RUN_DIR/longctx.json, or for an earlier run from the text
RUN_DIR/longctx.txt (the cold read and TG lines of longctx_tg.py); with the json they say how much of the cold prompt the engine had cached.
The cold prompts come from RUN_DIR/prompts.json (longctx_bench.py --out), or from readme-bench.sh's prefill test.
  tools/bench/summary.py RUN_DIR [RUN_DIR ...]"""
import json, os, re, statistics, sys

RUNS = sys.argv[1:]


def rd(run, name):
    p = os.path.join(run, name)
    return open(p).read() if os.path.exists(p) else ''


def med(xs):
    return statistics.median(xs) if xs else None


def f1(x):
    return '-' if x is None else f'{x:,.1f}'


def longctx(d):
    """[(target, prompt tokens, cold read s, PP tokens/s, cached tokens or None, TG chat, TG code, replies a kind, average or median)] of the run's long-context test."""
    p = os.path.join(d, 'longctx.json')
    if os.path.exists(p):
        out = []
        for x in json.load(open(p)):
            tg = [[y['tg'] for y in x['requests'][k] if y.get('tg')] for k in ('chat', 'code')]
            tg = [statistics.mean(v) for v in tg] + ['average'] if all(tg) else [x.get('tg_chat_median'), x.get('tg_code_median'), 'median']
            out.append((x['target'], x['cold'].get('prompt_tokens'), x['cold'].get('ttft_s'), x.get('prefill_tok_s'), x['cold'].get('cached'), tg[0], tg[1], len(x['requests']['chat']), tg[2]))
        return out
    text, rows = rd(d, 'longctx.txt'), {}
    for m in re.finditer(r'^([\d,]+): prompt ([\d,]+) tokens, cold read ([\d.]+) s \(([\d,]+) tokens/s\)', text, re.M):
        rows[int(m.group(1).replace(',', ''))] = [int(m.group(2).replace(',', '')), float(m.group(3)), float(m.group(4).replace(',', ''))]
    out = []
    for m in re.finditer(r'^([\d,]+): TG after it, chat ([\d.]+) / code ([\d.]+) tok/s \(medians of (\d+)\)', text, re.M):
        t = int(m.group(1).replace(',', ''))
        if t in rows:
            out.append((t, rows[t][0], rows[t][1], rows[t][2], None, float(m.group(2)), float(m.group(3)), int(m.group(4)), 'median'))
    return out


def run_rows(d):
    r = {}
    c1 = rd(d, 'c1.txt')
    for kind in ('chat', 'code'):  # the average of all replies
        m = re.search(kind + r' 1 user: median [\d.]+ tok/s\s+\[([^\]]+)\]', c1); r[kind] = statistics.mean(float(x) for x in m.group(1).split(',')) if m else None
    for key, name in [(k + str(u), n + str(u)) for u in (4, 8, 16, 32) for k, n in (('h', 'chat'), ('d', 'distinct'), ('c', 'copies'))]:
        texts = [rd(d, f'{name}-{i}.txt') for i in (1, 2, 3)]
        r[key + '_tg'] = med([float(m.group(1)) for t in texts for m in [re.search(r'users: TG ([\d.]+) tok/s while all', t)] if m])
        r[key] = med([float(m.group(1)) for t in texts for m in [re.search(r'users: ([\d.]+) tok/s total', t)] if m])
    r['lc'] = longctx(d)
    r['prefill'] = [(int(t), float(s), float(rate)) for _, t, s, rate in
                    re.findall(r'prefill ~(\w+): prompt_tokens=(\d+) cached=0 total=([\d.]+)s -> (\d+) tok/s', rd(d, 'prefill.txt'))]
    if os.path.exists(os.path.join(d, 'prompts.json')):  # the cold prompts of longctx_bench.py
        r['prefill'] = [(x['prompt_tokens'], x['ttft_s'], x['prefill_tok_s']) for x in json.load(open(os.path.join(d, 'prompts.json')))]
    try:
        r['il'] = json.load(open(os.path.join(d, 'interleave.json')))
    except Exception:
        r['il'] = []
    il16 = []
    for i in (1, 2, 3):
        m = re.search(r'long 200K: first token ([\d.]+) s;.*?while answering ([\d.]+) s.*?first token median ([\d.]+) s', rd(d, f'interleave16-{i}.txt'))
        if m: il16.append([float(x) for x in m.groups()])
    r['il16'] = [med([x[k] for x in il16]) for k in range(3)] if il16 else None
    ed, passed = {}, {}
    turns, tasks = os.path.join(d, 'edit', 'turns.jsonl'), os.path.join(d, 'edit', 'tasks.jsonl')
    if os.path.exists(turns):
        for line in open(turns):
            t = json.loads(line)
            e = ed.setdefault(t['thinking'], {'tok': 0, 's': 0.0, 'ttft': [], 'n': 0})
            e['tok'] += t.get('completion_tokens') or 0; e['s'] += t.get('t_end') or 0.0; e['n'] += 1
            if t.get('t_first') is not None: e['ttft'].append(t['t_first'])
    if os.path.exists(tasks):
        for line in open(tasks):
            t = json.loads(line); p = passed.setdefault(t['thinking'], [0, 0]); p[1] += 1; p[0] += bool(t.get('passed'))
    r['edit'] = {k: (v['tok'] / v['s'] if v['s'] else None, med(v['ttft']), v['n'], passed.get(k)) for k, v in ed.items()}
    return r


def main():
    if not RUNS:
        sys.exit(__doc__)
    R = {os.path.basename(os.path.normpath(d)): run_rows(d) for d in RUNS}
    cols = list(R)
    L = ['| measurement | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]

    def row(label, fn):
        cells = [fn(R[c]) for c in cols]
        if any(c != '-' for c in cells):  # a row no run measured is left out
            L.append(f'| {label} | ' + ' | '.join(cells) + ' |')

    row('one user, chat: TG (average of 27, tok/s)', lambda r: f1(r['chat']))
    row('one user, code: TG (average of 27, tok/s)', lambda r: f1(r['code']))
    for key, label in [(k + str(u), f'{u} users, {n}') for u in (4, 8, 16, 32) for k, n in (('h', 'chat'), ('d', 'code'), ('c', 'copies'))]:
        row(f'{label}: TG while all users decode (median of 3, tok/s)', lambda r, key=key: f1(r[key + '_tg']))
        row(f'{label}: all tokens over the whole run (median of 3, tok/s)', lambda r, key=key: f1(r[key]))
    for i in range(max((len(r['prefill']) for r in R.values()), default=0)):
        row(f'one cold prompt (PP) {i + 1} (tokens: time, tok/s)',
            lambda r, i=i: f"{r['prefill'][i][0]:,}: {r['prefill'][i][1]:.1f} s, {r['prefill'][i][2]:,.0f}" if i < len(r['prefill']) else '-')
    for k in sorted({x['long_k'] for r in R.values() for x in r['il']}):
        def il(r, k=k):
            x = next((y for y in r['il'] if y['long_k'] == k), None)
            if x is None: return '-'
            live = [g for g in x.get('decoders_longest_silence_answering_s') or [] if g is not None]
            return (f"first token {x['long_ttft_s']:.1f} s; the decoders' longest silence while answering {max(live, default=0):.2f} s; "
                    f"short prompts' first token {x['short_ttft_median_s']} s median, {x['short_ttft_max_s']} s slowest")
        row(f'a cold prompt of {k:g}K tokens (nominal) arriving beside 4 decoders', il)
    row('a cold prompt of 200K tokens (nominal) arriving beside 16 decoders (median of 3)',
        lambda r: '-' if not r['il16'] else (f"first token {r['il16'][0]:.1f} s; the decoders' longest silence while answering "
                                            f"{r['il16'][1]:.2f} s; short prompts' first token {r['il16'][2]:.2f} s median"))
    for target in sorted({x[0] for r in R.values() for x in r['lc']}):
        def lc(r, target=target):
            x = next((y for y in r['lc'] if y[0] == target), None)
            if x is None: return '-'
            _, pt, s, pp, cached, chat, code, n, how = x
            read = f"cold read {s:.1f} s ({pp:,.0f} tokens/s" + ('' if cached is None else f", {cached:,} of {pt:,} tokens cached") + ')'
            return f"{read}; TG after it, chat {chat:.1f} / code {code:.1f} tok/s ({how} of {n})"
        row(f'long context: a cold prompt of {target:,} tokens, then the one-user prompts', lc)
    for mode in sorted({m for r in R.values() for m in r['edit']}):
        def er(r, mode=mode):
            e = r['edit'].get(mode)
            if not e or e[0] is None: return '-'
            return f"{e[0]:.1f} tok/s, first token {e[1]:.2f} s median, {e[2]} turns, tasks passed {e[3][0]}/{e[3][1]}" if e[3] else f"{e[0]:.1f} tok/s"
        row(f'agent edit sessions, thinking {mode}', er)
    text = '\n'.join(L) + '\n'
    open(os.path.join(os.path.dirname(os.path.normpath(RUNS[0])), 'SUMMARY.md'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
