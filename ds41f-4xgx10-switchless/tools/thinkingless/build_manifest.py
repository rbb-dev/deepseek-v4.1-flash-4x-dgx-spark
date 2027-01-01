#!/usr/bin/env python3
"""The bucket manifest of a steering calibration (docs/thinkingless.md).

  build_manifest.py traces.jsonl manifest.json

Each line of traces.jsonl is one trace: `{"prompt_ids": [...], "reasoning_ids": [...], "content_ids": [...]}`, the token ids
of the templated prompt (ending at `<think>`), the reasoning and the suffix (`</think>` + answer + EOS). The manifest keeps
each trace's lengths and disjoint bucket ranges, so the solver (solve_wsp.py) needs nothing else:

  bucket 0  prompt           [0, P)
  bucket 1  early reasoning  the first 30% of the reasoning tokens
  bucket 2  mid reasoning    between early and late (held out of the silent set)
  bucket 3  late reasoning   the last 20% of the reasoning tokens before the closing tokens (the query)
  bucket 4  close            the last 16 reasoning tokens (the residual shift's direction)
  bucket 5  answer           the suffix (`</think>`, answer content, EOS)

These follow the closed-form Weight-Space Programming (WSP) layout: a direction silent on buckets 0, 1 and 5 (prompt, early
reasoning, answer) whose projection separates late reasoning from early reasoning (AlphaEdit, Fang et al. arXiv:2410.02355;
AlphaSteer, Sheng et al. arXiv:2506.07022; the WSP framework, MIT CSAIL).
"""
import json
import sys

EARLY, LATE, CLOSE = 0.30, 0.20, 16


def buckets(p, r, c):
    early_end = p + max(1, int(EARLY * r))
    close_start = max(early_end, p + r - CLOSE)
    late_start = max(early_end, min(close_start, p + int((1.0 - LATE) * r)))
    return {
        "prompt": [0, p],
        "early": [p, early_end],
        "mid": [early_end, late_start],
        "late": [late_start, close_start],
        "close": [close_start, p + r],
        "answer": [p + r, p + r + c],
    }


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: build_manifest.py traces.jsonl manifest.json")
    src, dst = sys.argv[1], sys.argv[2]
    traces = []
    with open(src) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line)
                p, r, c = len(t["prompt_ids"]), len(t["reasoning_ids"]), len(t["content_ids"])
            except (ValueError, KeyError, TypeError) as e:
                sys.exit(f"{src}:{i}: {e}")
            if r < 1 or c < 1:
                sys.exit(f"{src}:{i}: a trace needs reasoning and content tokens")
            traces.append({"n": p + r + c, "prompt": p, "reasoning": r, "content": c, "buckets": buckets(p, r, c)})
    if not traces:
        sys.exit(f"{src}: no traces")
    with open(dst, "w") as f:
        json.dump({"traces": traces}, f, indent=1)
    print(f"wrote {dst}: {len(traces)} traces, {sum(t['n'] for t in traces)} tokens")


if __name__ == "__main__":
    main()
