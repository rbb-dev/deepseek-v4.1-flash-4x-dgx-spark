#!/usr/bin/env python3
"""Long-context reads through the front-end's OpenAI API, one at a time: a cold prompt of exactly --tokens prompt tokens
(tiled Python source with a random tag first, sized with the model's own tokenizer), then a greedy reply of --new
tokens, thinking off. Reports per prompt: the cold read's time to first token and rate, and the decode rate after it
((completion tokens - 1) over the time from the first to the last token). The template's own tokens are measured first
with one short request, so a prompt lands on its target and stays inside its window.

  longctx_bench.py --url http://HOST:8000/v1 --key-file F --model M --tokenizer tokenizer.json
                   [--tokens 1000000,2050000,4150000] [--new 256] [--out J]"""
import argparse, glob, json, random, sys, time, urllib.request
from tokenizers import Tokenizer

HEAD = "Here is a source dump:\n"
TAIL = "\n\nDescribe what each of the first ten files above does, file by file, in detail."


def load_tokenizer(path):
    """Tokenizer.from_file with the calls of 0.x on tokenizers 1.x too (1.0: the Tokenizer is the editable spec; compile() encodes)."""
    tok = Tokenizer.from_file(path)
    tok = tok if hasattr(tok, "encode") else tok.compile()
    return tok


def text_through(tok, text, enc, n):
    """`text` up to the end of token n of `enc` (tok.encode(text)). 1.x's Encoding has no offsets, so the first n ids are decoded: a
    character the token cuts decodes as one U+FFFD, so the cut is as long as the decoded head, as the offsets take it (the text's own
    U+FFFD stay). Needs a decoder that gives back the text it was given (a byte-level BPE does); the 0.x path is unchanged."""
    if hasattr(enc, "offsets"):
        return text[:enc.offsets[n - 1][1]]
    head = tok.decode(enc.ids[:n], skip_special_tokens=False)
    if not (text.startswith(head) or (head.endswith("\ufffd") and text.startswith(head[:-1]))):
        sys.exit("the tokenizer's decode does not give back the text it encoded: cannot cut the document at a token (tokenizers 1.x has no offsets)")
    return text[:len(head)]


def post(a, content, max_tokens, stream):
    body = {"model": a.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.0, "chat_template_kwargs": {"thinking": False}}
    if stream:  # the question asks for a long answer, so --new tokens of real output are decoded (no ignore_eos: text
        # forced past the end repeats itself and drafts far faster than an answer)
        body.update(stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(a.url.rstrip('/') + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + a.key})
    return urllib.request.urlopen(req, timeout=3600)


def source_text(n_chars, seed):
    files = sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))
    random.Random(seed).shuffle(files)
    out, tot = [], 0
    while tot < n_chars:
        for f in files:
            try:
                t = open(f, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            out.append(f"# file: {f}\n{t}\n")
            tot += len(out[-1])
            if tot >= n_chars:
                break
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", default="1000000,2050000,4150000")
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.key = open(a.key_file).read().strip()
    tok = load_tokenizer(a.tokenizer)
    # the template's tokens: a short request's prompt_tokens less its content's own tokens
    probe = "Reply with one word: ok"
    r = json.load(post(a, probe, 1, False))
    overhead = r["usage"]["prompt_tokens"] - len(tok.encode(probe, add_special_tokens=False).ids)
    print(f"template tokens around the content: {overhead}", flush=True)
    res = []
    for target in [int(x) for x in a.tokens.split(",")]:
        tag = "[%08x] " % random.getrandbits(32)
        fixed = len(tok.encode(tag + HEAD, add_special_tokens=False).ids) + len(tok.encode(TAIL, add_special_tokens=False).ids)
        want = target - overhead - fixed
        doc = source_text(int(want * 4.6), seed=target)
        enc = tok.encode(doc, add_special_tokens=False)
        if len(enc.ids) < want:
            sys.exit(f"{target}: the text gives {len(enc.ids)} tokens, {want} wanted")
        doc = text_through(tok, doc, enc, want)
        content = tag + HEAD + doc + TAIL
        t0 = time.time(); t_first = t_last = None; usage = None; chunks = 0
        with post(a, content, a.new, True) as resp:
            for line in resp:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                ch = d.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    now = time.time(); chunks += 1
                    t_first = t_first or now; t_last = now
        pt = (usage or {}).get("prompt_tokens"); ct = (usage or {}).get("completion_tokens")
        ttft = t_first - t0 if t_first else None
        dec = (ct - 1) / (t_last - t_first) if ct and t_last and t_last > t_first else None
        row = {"target": target, "prompt_tokens": pt, "completion_tokens": ct, "ttft_s": ttft,
               "prefill_tok_s": pt / ttft if pt and ttft else None, "decode_tok_s": dec, "chunks": chunks}
        res.append(row)
        print(f"{target:,}: prompt {pt:,} tokens, cold read {ttft:.1f} s ({row['prefill_tok_s']:,.0f} tokens/s), "
              f"then {ct} tokens at {dec:.1f} tokens/s" if pt and ttft and dec else f"{target:,}: {row}", flush=True)
        time.sleep(10)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
