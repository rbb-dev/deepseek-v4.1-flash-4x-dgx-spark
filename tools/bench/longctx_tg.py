#!/usr/bin/env python3
"""Long contexts with a comparable TG (the README's long-context table): for each target size, the cold read of longctx_bench.py (the same tiled
Python source, sized with the model's tokenizer; its time to first token and rate are the PP column), then the README's one-user
requests on top of that context: tools/bench/bench.py's CHAT prompts (with its BENCH_LONG suffix) and CODE prompts, each as a
follow-up turn of the same conversation (the source and the cold read's reply reused from the cache), temperature 0, thinking off,
replies up to 2,048 tokens. TG per request = (completion tokens - 1) / (last token - first token); the medians per kind are the TG
column, the same work as the README's one-user row on an empty context.

  longctx_tg.py --url http://HOST:8000/v1 --key-file F --model M --tokenizer tokenizer.json
                [--tokens 1000000,2050000,4150000] [--runs 9] [--out J]

BENCH_SEED (the environment) picks the document and the tag of each size, and the tag of each follow-up: give every pass a different
one (readme-bench.sh does: the warm pass and the measured pass), or the second pass reads the first one's prompt from the cache and
its cold read is no cold read. Unset, it is 0: the same documents every run. Needs the Python package `tokenizers` (0.x or 1.x)."""
import argparse, ast, json, os, random, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from longctx_bench import HEAD, TAIL, load_tokenizer, post, source_text, text_through  # noqa: E402

BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.py")
LONG = " Answer in about 1,500 words."  # bench.py's BENCH_LONG suffix (chat only, as the README run)


def bench_prompts(path):
    """bench.py's CHAT and CODE lists, read without running it (it reads sys.argv at import)."""
    out = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", "") in ("CHAT", "CODE"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out["CHAT"], out["CODE"]


def stream(a, messages, max_tokens):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False}}
    import urllib.request
    req = urllib.request.Request(a.url.rstrip('/') + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + a.key})
    t0 = time.time(); first = last = None; usage = None; text = []
    with urllib.request.urlopen(req, timeout=7200) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            ch = d.get("choices") or []
            piece = (ch[0].get("delta") or {}).get("content") if ch else None
            if piece:
                now = time.time(); first = first or now; last = now; text.append(piece)
    ct = (usage or {}).get("completion_tokens"); pt = (usage or {}).get("prompt_tokens")
    tg = (ct - 1) / (last - first) if ct and first and last and last > first else None
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": (first - t0) if first else None, "tg": tg,
            "cached": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")}, "".join(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", default="1000000,2050000,4150000")
    ap.add_argument("--runs", type=int, default=9)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.key = open(a.key_file).read().strip()
    tok = load_tokenizer(a.tokenizer)
    chat, code = bench_prompts(BENCH)
    # readme-bench.sh gives the warm run and the measured run different BENCH_SEEDs: the document and the tag follow it, so the
    # measured run reads another slice of the source of the same size, cold (with one seed nearly all of it was read from the cache)
    run_seed = int(os.environ.get("BENCH_SEED", "0") or 0)
    rng = random.Random(a.seed * 1000003 + run_seed)
    probe = "Reply with one word: ok"
    r = json.load(post(a, probe, 1, False))
    overhead = r["usage"]["prompt_tokens"] - len(tok.encode(probe, add_special_tokens=False).ids)
    print(f"template tokens around the content: {overhead}", flush=True)
    res = []
    for target in [int(x) for x in a.tokens.split(",")]:
        tag = "[%08x] " % rng.getrandbits(32)
        fixed = len(tok.encode(tag + HEAD, add_special_tokens=False).ids) + len(tok.encode(TAIL, add_special_tokens=False).ids)
        want = target - overhead - fixed
        doc = source_text(int(want * 4.6), seed=target * 1000003 + run_seed)
        enc = tok.encode(doc, add_special_tokens=False)
        if len(enc.ids) < want:
            sys.exit(f"{target}: the text gives {len(enc.ids)} tokens, {want} wanted")
        doc = text_through(tok, doc, enc, want)
        content = tag + HEAD + doc + TAIL
        cold, reply = stream(a, [{"role": "user", "content": content}], 256)
        pp = cold["prompt_tokens"] / cold["ttft_s"] if cold["prompt_tokens"] and cold["ttft_s"] else None
        print(f"{target:,}: prompt {cold['prompt_tokens']:,} tokens, cold read {cold['ttft_s']:.1f} s ({pp:,.0f} tokens/s)", flush=True)
        base = [{"role": "user", "content": content}, {"role": "assistant", "content": reply}]
        rows = {"chat": [], "code": []}
        for kind, prompts in (("chat", chat), ("code", code)):
            for i in range(a.runs):
                p = f"[{rng.random():.8f}] " + prompts[i % 3] + (LONG if kind == "chat" else "")  # bench.py c1: the first 3 of each list
                row, _ = stream(a, base + [{"role": "user", "content": p}], a.max_tokens)
                rows[kind].append(row)
                print(f"  {kind} {i + 1}: {row['completion_tokens']} tokens at {row['tg']:.1f} tok/s, first token "
                      f"{row['ttft_s']:.2f} s, cached {row['cached']}", flush=True)
        med = {k: statistics.median([x["tg"] for x in v if x["tg"]]) for k, v in rows.items()}
        res.append({"target": target, "cold": cold, "prefill_tok_s": pp, "tg_chat_median": med["chat"],
                    "tg_code_median": med["code"], "requests": rows})
        print(f"{target:,}: TG after it, chat {med['chat']:.1f} / code {med['code']:.1f} tok/s (medians of {a.runs})", flush=True)
        time.sleep(10)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
