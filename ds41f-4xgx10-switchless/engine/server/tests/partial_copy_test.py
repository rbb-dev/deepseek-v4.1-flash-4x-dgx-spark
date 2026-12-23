#!/usr/bin/env python3
"""A copy whose long steps are accepted only in part gives the reply, bit for bit, that short steps give.

A lone request that repeats text verifies up to 63 copied tokens a step (DSGB10_COPY_ROWS=64). Here the model copies a file and renames one variable that
stands in every 9th function or so, so the copied draft is wrong in the middle of a long step again and again: the step's first rows are kept, the rest
thrown away, and the cache must hold exactly what short steps leave. Each job: the copy, then second turns that read what the first one left: over the whole
reply, and over the reply less its last lines, which goes on from a bookmark made during the copy and reads every position before it. A turn that goes on at an odd position after a long step goes back one position and reads
it again (restart_plan.h from_ring), and the prompt's kernels round otherwise than the reply's: turns that went on at different positions are named, not
compared; the turn over the cut reply must be. Run it on
an engine started with DSGB10_COPY_ROWS=8 (short steps) and on one with 64, each on a cache of its own, then compare.

  partial_copy_test.py --url http://127.0.0.1:8000/v1 --key-file ~/dsgb10/api-key --out A.json
  partial_copy_test.py --compare SHORT.json LONG.json
Premise, printed by the run: the engine's own line for each copy (`req N drafts:` in rank 0's journal) must say more than 8 drafts verified a step and
clearly fewer accepted. Exit: 0 equal, 1 a difference."""
import argparse, json, os, random, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url"), ap.add_argument("--key-file"), ap.add_argument("--out"), ap.add_argument("--compare", nargs=2)
ap.add_argument("--model", default="deepseek-v4.1-flash-1214"), ap.add_argument("--functions", type=int, default=150)
a = ap.parse_args()
if a.compare:
    x, y = (json.load(open(f)) for f in a.compare); bad = 0
    for k in x:
        same = 0
        for part in ("reply", "whole", "cut"):
            p, q = x[k][part], y[k][part]
            if part != "reply":
                u, v = x[k]["cached"][part], y[k]["cached"][part]
                if u != v: print("     %-22s %-5s went on at position %d and %d: not compared" % (k, part, u, v)); continue
                same += part == "cut"
            d = abs(len(p) - len(q)) + sum(u != v for u, v in zip(p, q)); bad += d > 0
            print("%s %-22s %-5s %5d tokens, %d tokens or log-probabilities differ" % ("FAIL" if d else "PASS", k, part, len(q), d))
        if not same: bad += 1; print("FAIL %s: the turn over the cut reply did not go on at the same position" % k)
        print("     %d renames in the reply; %.0f tokens a second in short steps, %.0f in long ones" % (y[k]["renames"], x[k]["rate"], y[k]["rate"]))
    print("%s: %d of %d parts differ or were not reached" % ("FAIL" if bad or not x or x.keys() != y.keys() else "PASS", bad, 3 * len(x)))
    sys.exit(1 if bad or not x or x.keys() != y.keys() else 0)
key = open(os.path.expanduser(a.key_file)).read().strip()

def ask(messages, n, extra):
    body = dict({"model": a.model, "messages": messages, "max_tokens": n, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "logprobs": True, "chat_template_kwargs": {"thinking": False}}, **extra)
    req = urllib.request.Request(a.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    rows, text, times, cached = [], [], [], 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data:") or b"[DONE]" in line: continue
            d = json.loads(line[5:]); cached = ((d.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", cached)
            for c in d.get("choices", []):
                t = (c.get("delta") or {}).get("content") or ""
                if t: text.append(t), times.append(time.time())
                rows += [(x["token"], x["logprob"]) for x in ((c.get("logprobs") or {}).get("content") or [])]
    return rows, "".join(text), len(rows) / max(1e-6, times[-1] - times[0]) if times else 0, cached

out, names = {}, ["items", "index", "cache", "price", "count", "limit", "state"]
for seed, extra in ((1, {}), (2, {}), (3, {}), (4, {"temperature": 1.0, "top_p": 0.95, "seed": 7}), (5, {"temperature": 1.0, "top_p": 0.95, "seed": 8})):
    rng = random.Random(seed); src = []
    for i in range(a.functions):
        x, y, z = rng.sample(names, 3)
        if rng.randrange(9) == 0: y = "total"
        src.append("def %s_%d(%s, %s):\n    return %s * %d + %s" % (x, i, y, z, y, rng.randrange(2, 99), z))
    first = "Copy this file exactly, with one change: rename the parameter total to amount wherever it stands. Output only the file.\n\n" + "\n".join(src)
    reply, text, rate, _ = ask([{"role": "user", "content": first}], 24 * a.functions + 200, extra)
    k = "text %d %s" % (seed, "sampled" if extra else "greedy"); out[k] = {"reply": reply, "rate": rate, "renames": text.count("amount"), "cached": {}}
    keep = text.rstrip().rsplit("\n", 6)[0]
    for part, said in (("whole", text), ("cut", keep)):  # each goes on from what the copy left
        out[k][part], _, _, out[k]["cached"][part] = ask([{"role": "user", "content": first}, {"role": "assistant", "content": said}, {"role": "user", "content": "Which three functions are defined last? Say what each returns."}], 160, extra)
    print("%s: %d tokens at %.0f a second, %d renames, second turns went on at %s" % (k, len(reply), rate, out[k]["renames"], out[k]["cached"]), flush=True)
json.dump(out, open(a.out, "w"))
