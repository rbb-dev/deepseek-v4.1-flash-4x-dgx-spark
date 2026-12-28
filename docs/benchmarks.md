# Benchmarks

| | |
|:--|:--|
| Hardware | Four Dell Pro Max GB10, one switch, GPU clock limited to 2,200 MHz, fan profiles Performance and Medium |
| Model | DeepSeek-V4.1-Flash-1214, native FP8/MXFP4 weights |
| Settings | Defaults with `--pool-free-gib 3` (32.5M tokens of KV cache; the default `6.3` holds 28.5M) |
| Client | [`bench.py`](../tools/bench/bench.py), [`longctx_bench.py`](../tools/bench/longctx_bench.py), [`longctx_tg.py`](../tools/bench/longctx_tg.py), [`interleave_bench.py`](../tools/bench/interleave_bench.py) |

| Test | Default | Speed profile |
|---|---|---|
| One user, TG (t/s) | chat 94.1, code 164.4 | the same |
| 4 users, TG total | chat 173.7, code 287.0, copies 300.9 | 192.7, 331.8, 349.8 |
| 8 users, TG total | chat 226.4, code 371.2, copies 398.2 | 258.8, 448.9, 480.1 |
| 16 users, TG total | chat 301.7, code 466.3, copies 518.5 | 352.6, 557.3, 615.3 |
| 32 users, TG total | chat 396.2, code 592.3, copies 652.2 | 463.4, 695.4, 765.6 |
| A new prompt of about 180K tokens beside 4 users | first token 21.6 s; longest pause for the others 0.33 s; short prompts' first token 0.21 s median | |
| A new prompt of about 850K tokens beside 4 users | first token 90.4 s | |
| The 180K prompt beside 16 users (median of 3) | first token 22.9 s; longest pause for the others 0.48 s; short prompts' first token 0.31 s median | |
| Agent edit sessions | 146.9 t/s thinking high (36 of 36 tasks passed), 156.8 thinking off (36 of 36) | |

| Prompt length | 32K | 128K | 256K | 512K | 1M | 2.05M | 4M |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Throughput (tokens/s) | 16,373 | 16,751 | 16,577 | 16,123 | 15,367 | 13,837 | 11,796 |
| Time to first token (s) | 2.0 | 7.6 | 15.4 | 31.8 | 65.1 | 148.2 | 339.1 |

| One user, tokens/s | Short prompt | 1M | 2.05M | 4.15M |
|:--|--:|--:|--:|--:|
| Chat | 94.1 | 95.6 | 91.9 | 89.1 |
| Code | 164.4 | 158.6 | 156.7 | 151.8 |

- **TG** is Token Generation: all tokens generated while every user is generating. **PP** is Prompt Processing: one prompt that is not in the cache, alone.
- **Chat** and **code** are different prompts for every user, with replies of 1-2K tokens. **Copies** is 3 code prompts repeated across users.
- One user: average of 27 chat and 27 code requests. Several users, and the 180K prompt beside 16 users: median of 3 runs. Other rows: one run. Each test is warmed up once.
- **Prompt lengths:** 2.05M comes from the long-context run. In that run the GPU clock was lowered while the 4.15M prompt was read, so its reading time is not used here.
- **Speed profile:** an optional approximate mode, off by default ([details](how-it-works.md#exact-replies)).
- **Long contexts:** one conversation. A new prompt of Python source, then 9 chat and 9 code requests in the same conversation; the values are the averages.
- Results vary by 4-5 % between two boots.

The outputs of every run are in [`tools/bench/readme-run`](../tools/bench/readme-run/SUMMARY.md). [`readme-bench.sh`](../tools/bench/readme-bench.sh) runs the same tests on your systems
(the long contexts need the Python package `tokenizers` and `PICO_TOKENIZER`), and `tools/bench/summary.py RUN/exact RUN/speed-profile` builds the table.
