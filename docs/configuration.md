# Configuration

The engine's and the front-end's settings, their defaults, and the ones you are likely to change. Every option is in [options.md](options.md).

The served settings are the engine's defaults in `--mode serve` (`engine/server/served.h`) and the front-end's defaults
(`frontend/src/served.rs`). The settings file,
`~/dsgb10/pico.env` (from [`deploy/pico.env.example`](../deploy/pico.env.example)), holds only file paths and addresses. Every rank gets the same `ENGINE_ARGS`.

- A setting the start names keeps its own value. `--setenv NAME=VALUE` sets an engine environment variable on every rank.
- A setting turns off with its off value: `--no-draft-head4`, `--no-draft-markov8`, `--kv-split off`, `--pscan off`,
  `--engram-vram off`, or `0` for a variable (an empty value for `DSGB10_PF_TUNE`).
- Other modes (golden checks, benchmarks) take none of the serve defaults unless the start says `--served`. Then they take every
  variable, and the flags that change the step graphs (`--engram-vram`, `--engram-cache-mib`, `--pscan`, `--draft-head4`,
  `--draft-markov8`).
- Settings that must match across Sparks are checked at start; a mismatch stops the start and names each rank's value.
- In `pico.env` write full paths: systemd does not expand `~`. The engine expands a leading `~/` in `--weights` itself.

## The served engine line

The same configuration written out (the units add `--mode serve`, `--socket` and `--disk-tag service`):

```
--max-ctx 4194304 --slots 32 --pool-free-gib 6.3 \
  --engram-vram on --engram-cache-mib 2032 --disk-gib 512 --front-mib 840 --media-mib 2048 --pscan all --kv-split tiered \
  --prefill-rows-max 16384 --leases --memlimit-socket ~/dsgb10/run/pico-memlimit.sock \
  --draft-head4 --draft-markov8 --ablit /home/<user>/dsgb10/ablit/ablit.bin --ablit /home/<user>/dsgb10/ablit/derisked.bin --ablit /home/<user>/dsgb10/ablit/thinkingless.bin --vision-weights /home/<user>/dsgb10/vision/vision.rank{rank}.dsw \
  --weights ~/dsgb10/weights/rank{rank}.dsw \
  --setenv DSGB10_COPY=1 --setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=4 \
  --setenv DSGB10_WIDE=128 --setenv DSGB10_WIDE_S=3 --setenv DSGB10_WIDE_COST=15.5,3.33,57,1.1 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=4 --setenv DSGB10_DRAFT_SEE=5 --setenv DSGB10_PATTERN=1 --setenv DSGB10_DOWN_NCH=4 \
  --setenv DSGB10_CF_MLP=/home/<user>/dsgb10/bin/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_BATCH_CF=1 --setenv DSGB10_TRUST=3 \
  --setenv DSGB10_BATCH_TRIM=1 --setenv DSGB10_BATCH_TRIM_COST=19,2.9 --setenv DSGB10_CERT=1 --setenv DSGB10_RING_DIRECT=2 \
  --setenv DSGB10_RING_RSBAL=1 --setenv DSGB10_PF_TUNE=hc,small,down,sf \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 --setenv DSGB10_HEADG=2 --setenv DSGB10_COPY_ROWS=128 --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_WIDE_EXACT_SH=1 \
  --setenv DSGB10_WIDE_EXACT_RS=2 --setenv DSGB10_PACK8=1 --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 \
  --setenv DSK_MOE_DOWN=1 --setenv DSK_DOWN16=1 --setenv DSK_DOWN128=7 \
  --setenv DSGB10_MOVE_CHECK=1 --setenv DSGB10_PF_DP=1 --setenv DSGB10_DRAFT_HEAD4_BATCH=160 --setenv DSGB10_ACCEPT_ALL=1 \
  --setenv DSGB10_PF_OVL_FFN=1 --setenv DSGB10_PF_PLACED=1 --setenv DSGB10_PF_DEEPSELECT=1 --setenv DSGB10_PF_DOWN_CS=1 \
  --setenv DSGB10_SPIN_NAP=1 --setenv DSK_DOWN_F2=1 --setenv DSK_DOWN_F3=1
```

`--weights`, `--ablit`, `--vision-weights` and `DSGB10_CF_MLP` name files, so they have no default. Without `DSGB10_CF_MLP`
the confidence network is not loaded and `DSGB10_BATCH_CF` has nothing to read.

## Settings you are likely to change

| Setting | Served | What it does |
|---|---|---|
| `--max-ctx N` | 4194304 | The largest window. 1M, 2M and 4M open on demand. `1048576` for a 1M-only engine. |
| `--slots N` | 32 | Lines (session slots). Up to 64; served and tested at 32. Every line can grow to the whole context. |
| `--pool-free-gib G` | 6.3 | Memory left to the host on every Spark, with every component outside the store at its cap. A larger G gives a smaller store: 3 gives 32.3M positions and leaves about 5.5 GiB available at idle; 6.3 gives 28.5M and leaves about 8.8 GiB. |
| `--front-mib N` | 840 | The front-end's memory cap. Give the engine and `dsfront serve` the same value; an engine start with `--pool-free-gib` refuses 0. |
| `--disk-gib G` | 512 | The SSD tier's maximum size. Each Spark offers its free space minus 32 GiB; a cache file it already has keeps its size on a full disk. 0 means no tier. |
| `--engram-vram on\|off\|require` | on | Put the Engram cache in the display reservation. The engine's user must own `/dev/dri/card0` and no screen may be connected. |
| `--engram-cache-mib N` | 2032 | The Engram row cache's size at start. Changes live from the dashboard. |
| `--prefill-rows-max N` | 16384 | Long prompts are processed 16,384 rows per pass on a second set of buffers lent by the store. 0 means 8,192 rows only. |
| `--ablit FILE`, `--vision-weights FILE` | files | The abliteration variants' files (one `--ablit` per variant, slots 1 to 4 in order) and the image encoder's file. Leave them out to serve without those features. |
| `DSGB10_RING_DIRECT=2` | 2 | On one switch every rank writes to every other directly. Set it to 0 on a cabled ring. |
| `GPU_CLOCK` (`pico.env`) | 2200 | GPU clock limit in MHz, set at every start: 2400, 2200, 2000 or 1800. Give it one of these four values. |
| `--thinking` / `--no-thinking` (front-end) | on | Thinking for a request that does not say. The default effort is `high`. |
| `--max-tokens N` (front-end) | 1048576 | The output limit of a request that names none, and the most any request gets. |
| `--temperature T`, `--top-p P` (front-end) | 1.0, 1.0 | Sampling defaults, subject to DeepSeek's rules ([API](api.md#api)). |

## The served defaults

Every other served default, grouped by what it does. Each turns off with its off value; settings marked "every Spark" must match.

| Area | Setting | What it does |
|---|---|---|
| Memory | `--media-mib 2048`, `--media-idle-mib 128` | The image process's memory limit outside the store; with leases, the media worker holds 128 MiB between requests and each request's share is lent to it. |
| | `--leases`, `--memlimit-socket ~/dsgb10/run/pico-memlimit.sock` | Image memory lent per request, and each Spark's `pico-memlimit` helper that moves the media worker's memory limit with it. Images need both. |
| | `DSGB10_MOVE_CHECK=1` | When the store moves chunks, each moved pair is summed on the device; a mismatch stops the rank. Costs time only inside a move. |
| | `DSGB10_SPIN_NAP=1` | The three threads that wait for the GPU, the ring and the drive stop their core's clock while they wait: less heat for the same work. |
| Cache | `--kv-split tiered` | The split cache's mode ([SSD tier](how-it-works.md#the-ssd-tier-and-crash-recovery)). |
| | `--pscan all` | The decode index scan split by positions over the four ranks, in every window. |
| Drafting | `--draft-head4`, `--draft-markov8` | The drafter's head in 4-bit, its Markov head in FP8. |
| | `DSGB10_COPY=1` | Copy drafting. |
| | `DSGB10_BUDGET=1` | A session may draft into the rows other sessions leave free. |
| | `DSGB10_DRAFT1=4` | A step of 4 or more sessions makes all their drafts in one pass. |
| | `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=4` | A request decoding alone verifies up to 7 draft-head drafts a step; the long block runs only after a step that accepted at least 4. |
| | `DSGB10_ACCEPT_ALL=1` | The sessions of a shared step hand their new rows to the drafter in one call. |
| | `DSGB10_DRAFT_HEAD4_BATCH=160` | A batch draft pass of up to 160 rows reads the 4-bit head once for all its sessions. Only drafts change, never a reply. |
| | `DSGB10_HEAD4_C1=1` | Keeps the FP8 copy of the draft head beside the 4-bit one; the certified head needs it. |
| | `DSGB10_CF_ALPHA=1.0`, `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, `DSGB10_BATCH_TRIM_COST=19,2.9` | The confidence network's threshold, and the draft count for several sessions with its step cost (19 + 2.9 ms per row). |
| | `DSGB10_TRUST=3` | Dynamic Drafting: the confidence is put right by how often checked drafts held ([how](batching.md#dynamic-drafting)). Every Spark. |
| | `DSGB10_COPY_ROWS=128` | A request decoding alone that repeats text may verify up to 127 copy drafts in one exact step. Every Spark. |
| Batching | `DSGB10_WIDE=128`, `DSGB10_WIDE_S=3`, `DSGB10_WIDE_COST=15.5,3.33,57,1.1` | Steps of 17 to 128 rows run through the prefill GEMMs, from 3 sessions up, when the cost model says the drafts pay for it. Every Spark. |
| | `DSGB10_WIDE_SH=1`, `DSGB10_WIDE_AR=2`, `DSGB10_HEADG=2` | Wide steps: the shared expert on a side stream, the all-reduce as reduce-scatter and all-gather (gather in bf16), the head reading rows normalised once. Same bits. Every Spark. |
| Exactness | `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_WIDE_EXACT_SH=1`, `DSGB10_WIDE_EXACT_RS=2`, `DSK_MOE_DOWN=1` | Every row of a shared step is computed with the arithmetic of a 1-8-row step ([Exact replies](how-it-works.md#exact-replies)). Every Spark. |
| | `DSGB10_REUSE_EXACT=1` | A reused prompt's short remainder takes the prefill path, so a regenerate equals the first reply bit for bit. |
| | `DSGB10_CERT=1` | The certified LM head: a coarse read of the whole head, the exact head only where the winner can lie; sampled rows too. |
| Kernels | `DSK_DOWN16=1`, `DSK_DOWN128=7`, `DSGB10_DOWN_NCH=4`, `DSK_DOWN_F2=1`, `DSK_DOWN_F3=1` | Faster forms of the experts' down kernel for 9-16 rows, for 97-128 rows, its weight-copy form, and its order of work from 17 rows on. Same bits. |
| | `DSGB10_PF_DP=1` | In PP passes of 1,024 tokens or more, each Spark computes attention for its quarter of the tokens with every head, so less crosses the network. Same bits. Holds 1,081 MiB more weights per Spark, taken from the store. |
| | `DSGB10_PF_TUNE=hc,small,down,sf` | Prefill kernel shapes per row count; the dense 8-bit multiplications get their scales ahead of each stage where that is faster, and the Engram's runs in slabs that fit the cache. |
| | `DSGB10_PF_OVL_FFN=1`, `DSGB10_PF_DEEPSELECT=1`, `DSGB10_PF_DOWN_CS=1` | In prompt passes of 1,024 rows or more the FFN's all-gather overlaps the shared expert; a long prompt's indexer picks its top 512 without writing the scores; the down kernel reads the coded scales. Same bits. |
| Ring | `DSGB10_RING_RSBAL=1` | The prefill reduce-scatter spreads each neighbour's share evenly over the card's two PCIe functions. |

Every option, including test controls, kernel variants and diagnostics, is in [`docs/options.md`](options.md).

## The front-end

```
dsfront serve --listen 127.0.0.1:18890 --api-key-file KEYFILE --engine-socket /path/engine.sock --table-file TABLE \
  --tokenizer CHECKPOINT/tokenizer.json --media-addr 127.0.0.1:18951,RANK1:18951,RANK2:18951,RANK3:18951 \
  --node-stats RANK0:9760,RANK1:9760,RANK2:9760,RANK3:9760 --dashboard-host NAME --fan-tool PATH
```

| Option | What it does |
|---|---|
| `--listen ADDR:PORT` | Where it listens (127.0.0.1:18890 by default; repeat for more). `0.0.0.0` is refused. The units listen on loopback and `LAN_ADDR`, port `PORT` (8000). |
| `--api-key-file PATH` | `/v1` and the dashboard require this key. Without it, requests are not authenticated. |
| `--tokenizer PATH` | The checkpoint's `tokenizer.json` (`~/dsgb10/model/tokenizer.json`, where the setup links it). |
| `--engine-socket PATH` | Rank 0's socket. |
| `--table-file PATH` | The session table, kept across restarts. `--table-save-s` (30) and `--table-days` (3650) need it. |
| `--media-addr ADDR:PORT,...` | The media workers, rank 0's first. Without it, image requests are refused. |
| `--node-stats ADDR:PORT,...` | Each rank's node sampler (port 9760), for the dashboard's node health table. |
| `--fan-tool PATH` | The fan and clock tool behind the dashboard's COOLING AND CLOCK box. |
| `--hold-s N` | How long a request waits while the engine restarts (900 s), then a 503 with `Retry-After: 60`. |
| `--model-name NAME` | The served name (`deepseek-v4.1-flash-1214`). |
| `--ablit-alias SUFFIX` | Serve `NAME-SUFFIX` on the next abliteration slot; repeat it per variant, in the engine's `--ablit` order (served: `ablit`, `derisked`, `thinkingless`). Without it, `NAME-ablit` on slot 1; `--no-ablit-alias` serves `NAME` only. |
| `--loop-repair off`, `--no-loop-guard` | Turn off Loop Repair, or the loop guard itself. |
| `--no-prefix` | Send every prompt whole (turns off [token ids kept once](how-it-works.md#token-ids-kept-once)). |
