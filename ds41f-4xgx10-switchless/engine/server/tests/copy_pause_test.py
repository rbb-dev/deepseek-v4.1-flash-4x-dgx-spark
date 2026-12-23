#!/usr/bin/env python3
"""A reply that copies a long text is the same when other requests arrive in the middle of it: tokens and log-probabilities, bit for bit.

A lone request that repeats text runs in long copy steps (DSGB10_COPY_ROWS, up to 64 rows); an arrival pauses it. Each round runs the job with
short requests arriving every 0.25 to 0.8 s, then the same job alone: the lone reply is computed afresh over the busy one's, so nothing in the
cache can hide a wrong entry. Compared: the reply, and a second turn of the conversation (what the first one left in its cache).
The control: the job alone twice, which must be equal. The lone reply must run at --min-rate tokens a second (long copy steps give about 600, without
them it stays under 200), and in every round a request must arrive between the reply's first and last token: else nothing was tested. An engine that cuts a paused run inside a step fails (the compressor's carry of the
restart position holds a later row); with DSGB10_COPY_ROWS=8 that engine passes.

  python3 copy_pause_test.py --url http://127.0.0.1:8000/v1 --key-file ~/dsgb10/api-key [--model NAME] [--rounds 6] [--functions 330]
Exit: 0 pass, 1 a difference, 100 a premise not reached. Needs the front-end, DSGB10_COPY_ROWS above 8, and nothing else decoding."""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--functions", type=int, default=330, help="the copied file's functions, about 17 tokens each")
    ap.add_argument("--min-rate", type=float, default=300.0, help="the lone reply's least tokens a second")
    a = ap.parse_args()
    key = open(os.path.expanduser(a.key_file)).read().strip()

    def ask(messages, n, logprobs):
        body = {"model": a.model, "messages": messages, "max_tokens": n, "temperature": 0, "stream": True, "chat_template_kwargs": {"thinking": False}}
        if logprobs:
            body["logprobs"] = True
        req = urllib.request.Request(a.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        rows, text, times = [], [], []
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                for c in json.loads(line[5:]).get("choices", []):
                    text.append((c.get("delta") or {}).get("content") or "")
                    if text[-1]:
                        times.append(time.time())
                    rows += [(x["token"], x["logprob"]) for x in ((c.get("logprobs") or {}).get("content") or [])]
        return rows, "".join(text), (times[0], times[-1]) if times else (0.0, 0.0)

    rng, names = random.Random(7), ["total", "items", "index", "cache", "price", "count", "limit", "state"]
    src = "\n".join("def %s_%d(%s, %s):\n    return %s * %d + %s" % (x, i, y, z, y, rng.randrange(2, 99), z) for i in range(a.functions) for x, y, z in [rng.sample(names, 3)])

    def job(tag, busy):
        first = "Job %s.\nRepeat this file exactly, with one change: rename the function %s to renamed. Output only the file.\n\n%s" % (tag, src.split("(")[0][4:], src)
        stop, came, errors = threading.Event(), [], []

        def others():
            g = random.Random(tag)
            time.sleep(0.6)
            while not stop.is_set():
                sent = time.time()
                try:
                    ask([{"role": "user", "content": "%d: name one %s." % (g.randrange(10**9), g.choice(["fruit", "river", "metal", "bird"]))}], 4, False)
                except Exception as e:
                    errors.append(repr(e))
                    return
                came.append((sent, time.time()))
                time.sleep(g.uniform(0.25, 0.8))

        th = threading.Thread(target=others)
        if busy:
            th.start()
        try:
            reply, text, (begin, end) = ask([{"role": "user", "content": first}], 24 * a.functions + 200, True)
        finally:
            stop.set()
            if busy:
                th.join()
        if errors:
            sys.exit("FAIL: a short request failed: " + errors[0])
        turn, _, _ = ask([{"role": "user", "content": first}, {"role": "assistant", "content": text}, {"role": "user", "content": "Which three functions are defined last? Say what each returns."}], 160, True)
        return reply, turn, sum(begin < s and t < end for s, t in came), len(reply) / max(1e-6, end - begin)

    def differ(x, y):
        return abs(len(x) - len(y)) + sum(p != q for p, q in zip(x, y))

    r1, t1, _, rate = job("control", False)
    r2, t2, _, _ = job("control", False)
    if not r1 or differ(r1, r2) or differ(t1, t2):
        print("NOT REACHED: two lone runs differ in %d and %d tokens or log-probabilities" % (differ(r1, r2), differ(t1, t2)))
        return 100
    print("control: the job alone twice, %d tokens at %.0f tokens a second and %d of a second turn, equal" % (len(r1), rate, len(t1)))
    if rate < a.min_rate:
        print("NOT REACHED: the lone reply ran at %.0f tokens a second, not in long copy steps" % rate)
        return 100
    bad = missed = 0
    for i in range(a.rounds):
        rb, tb, n, _ = job("round %d" % i, True)
        ra, ta, _, _ = job("round %d" % i, False)
        d, e = differ(ra, rb), differ(ta, tb)
        print("%s round %d: %d tokens, %d requests arrived during the copy: %d differ from the lone reply, %d in the second turn" % ("FAIL" if d or e else "PASS", i, len(rb), n, d, e), flush=True)
        bad, missed = bad + bool(d or e), missed + (n == 0)
    if missed and not bad:
        print("NOT REACHED: no request arrived during the copy in %d rounds" % missed)
        return 100
    print("%s: %d of %d rounds differ" % ("FAIL" if bad else "PASS", bad, a.rounds))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
