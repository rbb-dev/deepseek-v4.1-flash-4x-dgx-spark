# Benchmarks

| | |
|:--|:--|
| Hardware | Four Dell Pro Max GB10, one switch, GPU clock limited to 2,200 MHz, fan profiles Performance and Medium |
| Model | DeepSeek-V4.1-Flash-1214, native FP8/MXFP4 weights |
| Settings | Defaults with `--pool-free-gib 3` (32.3M tokens of KV cache; the default `6.3` holds 28.5M) |
| Client | [`bench.py`](../tools/bench/bench.py), [`longctx_bench.py`](../tools/bench/longctx_bench.py), [`longctx_tg.py`](../tools/bench/longctx_tg.py), [`interleave_bench.py`](../tools/bench/interleave_bench.py) |

| Test | Default | Speed profile |
|---|---|---|
| One user, TG (t/s) | chat 94.3, code 167.3 | the same |
| 4 users, TG total | chat 175.4, code 294.0, copies 308.4 | 192.8, 344.5, 351.5 |
| 8 users, TG total | chat 226.2, code 378.8, copies 408.6 | 260.9, 451.8, 489.2 |
| 16 users, TG total | chat 303.5, code 468.7, copies 536.1 | 353.3, 567.4, 637.4 |
| 32 users, TG total | chat 402.7, code 591.1, copies 669.7 | 468.5, 700.4, 778.0 |
| A new prompt of about 180K tokens beside 4 users (median of 3) | first token 16.5 s; longest pause for the others 0.52 s; short prompts' first token 0.27 s median | |
| A new prompt of about 850K tokens beside 4 users | first token 70.8 s | |
| The 180K prompt beside 16 users (median of 3) | first token 19.6 s; longest pause for the others 0.59 s; short prompts' first token 0.43 s median | |
| Agent edit sessions | 146.9 t/s thinking high (36 of 36 tasks passed), 156.8 thinking off (36 of 36) | |

| Prompt length | 32K | 128K | 256K | 512K | 1M | 2.05M | 4M |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Throughput (tokens/s) | 16,793 | 16,933 | 16,840 | 16,421 | 15,523 | 13,948 | 11,868 |
| Time to first token (s) | 1.9 | 7.6 | 15.2 | 31.2 | 64.4 | 147.0 | 337.0 |

| One user, tokens/s | Short prompt | 1M | 2.05M | 4M |
|:--|--:|--:|--:|--:|
| Chat | 94.3 | 92.4 | 94.9 | 90.0 |
| Code | 167.3 | 165.9 | 157.4 | 152.4 |

- **TG** is Token Generation: all tokens generated while every user is generating. **PP** is Prompt Processing: one prompt that is not in the cache, alone.
- **Chat** and **code** are different prompts for every user, with replies of 1-2K tokens. **Copies** is 3 code prompts repeated across users.
- 32K to 512K: every prompt is read twice, without the conversation cache, and the second read counts. The first read of a new text also loads its Engram rows from the SSDs, 0.1 to 0.2 s. 1M and longer: one read.
- One user: average of 27 chat and 27 code requests. The 180K prompt beside 4 and 16 users: median of 3 runs. Other rows: one run. Each test is warmed up once.
- **Prompt lengths:** 1M, 2.05M and 4M come from the long-context run.
- **Speed profile:** an optional approximate mode, off by default ([details](how-it-works.md#exact-replies)).
- **Long contexts:** one conversation. A new prompt of Python source, then 3 chat and 3 code requests in the same conversation; the values are the averages.
- Results vary by 4-5 % between two boots.

The outputs of every run are in [`tools/bench/readme-run`](../tools/bench/readme-run/SUMMARY.md). [`readme-bench.sh`](../tools/bench/readme-bench.sh) runs the same tests on your systems
(the long contexts need the Python package `tokenizers` and `PICO_TOKENIZER`), and `tools/bench/summary.py RUN/exact RUN/speed-profile` builds the table.
