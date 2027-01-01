# Benchmarks

| | |
|:--|:--|
| Hardware | Four Dell Pro Max GB10, one switch, GPU clock limited to 2,200 MHz, fan profiles Performance and Medium |
| Model | DeepSeek-V4.1-Flash-1214, native FP8/MXFP4 weights |
| Settings | Defaults with `--pool-free-gib 3` (31.7M tokens of KV cache; the default `6.3` holds 27.5M), Loop Repair off and an SSD cache of 48 GiB |
| Client | [`bench.py`](../tools/bench/bench.py), [`longctx_bench.py`](../tools/bench/longctx_bench.py), [`longctx_tg.py`](../tools/bench/longctx_tg.py), [`interleave_bench.py`](../tools/bench/interleave_bench.py) |

| Test | Default | Speed profile |
|---|---|---|
| One user, TG (t/s) | chat 95.3, code 168.9 | the same |
| 4 users, TG total | chat 176.0, code 302.0, copies 316.6 | 196.6, 352.1, 365.1 |
| 8 users, TG total | chat 232.3, code 390.4, copies 429.8 | 269.9, 468.5, 515.7 |
| 16 users, TG total | chat 314.0, code 488.4, copies 562.0 | 374.0, 585.3, 675.8 |
| 32 users, TG total | chat 420.6, code 631.0, copies 726.3 | 502.1, 762.0, 853.5 |
| A new prompt of 191K tokens beside 4 users (median of 3) | first token 16.2 s; longest pause for the others 0.51 s; short prompts' first token 0.28 s median | |
| A new prompt of 856K tokens beside 4 users | first token 75.2 s | |
| A new prompt of 209K tokens beside 16 users (median of 3) | first token 22.9 s; longest pause for the others 0.57 s; short prompts' first token 0.24 s median | |
| Agent edit sessions | 146.9 t/s thinking high (36 of 36 tasks passed), 156.8 thinking off (36 of 36) | |

| Prompt length | 32K | 128K | 256K | 512K | 1M | 2.05M | 4M |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Throughput (tokens/s) | 16,793 | 17,160 | 17,025 | 16,566 | 15,668 | 14,096 | 11,868 |
| Time to first token (s) | 1.9 | 7.5 | 15.0 | 30.9 | 63.8 | 145.4 | 337.0 |

| One user, tokens/s | Short prompt | 1M | 2.05M | 4M |
|:--|--:|--:|--:|--:|
| Chat | 95.3 | 92.1 | 94.4 | 90.0 |
| Code | 168.9 | 165.0 | 157.4 | 152.4 |

- **TG** is Token Generation: all tokens generated while every user is generating. **PP** is Prompt Processing: one prompt that is not in the cache, alone.
- **Chat** and **code** are different prompts for every user, with replies of 1-2K tokens. **Copies** is 3 code prompts repeated across users.
- 32K to 512K: every prompt is read twice, without the conversation cache, and the second read counts. The first read of a new text also loads its Engram rows from the SSDs, 0.1 to 0.2 s. 1M and longer: one read.
- One user: average of 27 chat and 27 code requests. Long prompts beside 4 and 16 users: median of 3 runs, with prompts of 179K to 252K tokens. Other rows: one run. Each test is warmed up once.
- **Prompt lengths:** 1M, 2.05M and 4M come from the long-context run.
- **Speed profile:** an optional approximate mode, off by default ([details](how-it-works.md#exact-replies)).
- **Long contexts:** one conversation. A new prompt of Python source, then 3 chat and 3 code requests in the same conversation; the values are the averages.
- Results vary by 4-5 % between two boots.

The outputs of every run are in [`tools/bench/readme-run`](../tools/bench/readme-run/SUMMARY.md). [`readme-bench.sh`](../tools/bench/readme-bench.sh) runs the same tests on your systems
(the long contexts need the Python package `tokenizers` and `PICO_TOKENIZER`), and `tools/bench/summary.py RUN/exact RUN/speed-profile` builds the table.
