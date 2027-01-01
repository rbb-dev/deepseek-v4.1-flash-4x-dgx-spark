# Options

Every option of the engine (`dsgb10_rank`), the front-end (`dsfront`), the deployment files and the build. [Configuration](configuration.md) covers the served settings; this page is the full reference.
Paths are relative to `ds41f-4xgx10-switchless/` unless they start with `deploy/` or `docs/`.

## How defaults work

- **Two sets of defaults.** Every engine option has a bare default, set by the parser (`engine/server/main.cpp`, `struct Args`).
  `--mode serve` replaces some of them with the served values (`engine/server/served.h`): a serve start that names none of them
  runs the measured configuration. The tables below give both: **Served** is the value of a `--mode serve` start, **Bare** the
  value of every other mode.
- **A named setting wins.** A flag on the command line, or a variable in the start's environment or given with `--setenv`, keeps
  its own value. A served default never repeats a flag the start names.
- **Off values.** A served switch turns off with its off form: `--no-draft-head4`, `--no-draft-markov8`, `--no-leases`,
  `--memlimit-socket off`, `--kv-split off`, `--pscan off`, `--engram-vram off`, or `0` for a variable (an empty
  value for `DSGB10_PF_TUNE`: `0` stops the start).
- **Exceptions to the served flags.** `--pool-free-gib` is not added when the start names `--pool-tokens`; `--prefill-rows-max`
  is not added when it names `--prefill-rows`; `--draft-head4` is not added beside `--draft-bf16`.
- **Test modes.** The golden checks and benchmarks take none of the served values unless the start says `--served`. Then they
  take every served variable and the flags that change the step graphs: `--engram-vram`, `--engram-cache-mib`, `--pscan`,
  `--draft-head4`, `--draft-markov8`. Rank 0's start line lists what `--served` added.
- **Bad values.** Many settings are range-checked and stop the start with a line naming the option, but not all. A numeric engine
  flag is read only up to the first character that does not belong to a number (`x` reads as 0, `16k` as 16; `dsfront` refuses
  such a value); `--disk-gib` read as 0
  deletes the tag's cache files. Some values are clamped (`--ssd-reserve-pct` to 0..25) or fall back to the default with a line
  (`DSGB10_BURST_GAP`).
- **Settings that must match.** Every rank reads its own environment. The engine compares the settings that decide a step's rows,
  drafts and exchanges across the four ranks at start and stops, naming each rank's value, when they differ
  (`engine/model/exact_rule.h` `kAgreeEnv`, and the copy, wide-step, sampling and ring checks). The tables mark them **every rank**.
- **File paths.** In `--weights`, `--vision-weights`, `--draft-weights`, `--hashmap`, `--shard1`, `--shard14`, `--disk-dir` and
  the fleet file's paths, a leading `~/` is the home directory and `{rank}` is the rank, so one argument names each rank's own
  file. `--fleet` and `--memlimit-socket` expand only `~/`.

## Engine: serving options

### Files and the fleet

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--fleet FILE` | `fleet.conf` beside the binary | the same | The fleet file: the ring's devices and addresses, each rank's hostname, and default paths for the rank's files. |
| `--rank R` | from the hostname | the same | This box's rank, 0 to 3. Without it the rank is found by hostname in the fleet file. |
| `--weights FILE` | the fleet file's `RANK<r>_WEIGHTS` | the same | This rank's weight file (format version 3). |
| `--vision-weights FILE` | none | none | This rank's quarter of the image encoder (`dsw_convert --vision`). Without it the engine answers "this engine has no image encoder". |
| `--ablit FILE` | none | none | A runtime abliteration variant; repeat it for up to four (slots 1 to 4 in order), each served under its `dsfront --ablit-alias` name. Every rank reads the same files. |
| `--hashmap FILE`, `--shard1 FILE`, `--shard14 FILE` | from the fleet file | the same | The Engram hash map and this rank's two Engram shards. |
| `--draft-weights FILE` | none | none | The drafter's tensors from another rank file instead of `--weights`. |
| `--socket PATH` | `/tmp/dsgb10-engine.sock` (the units pass `~/dsgb10/run/engine.sock`) | the same | Rank 0's socket for the front-end. |
| `--mode MODE` | `serve` | `prefill` | `serve`, or one of the test modes below. |
| `--served` | | | A test mode takes the served settings ([How defaults work](#how-defaults-work)). |
| `--setenv NAME=VALUE` | | | Sets an environment variable on every rank before anything else. It wins over a served value. |

### Context and lines

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--max-ctx N` | 4194304 | 65536 | The largest window. 1M, 2M and 4M open on demand. |
| `--extend on\|off` | on | on | Allow growth past 1,048,576 positions. When off, longer prompts are refused and an output that reaches 1M ends with reason `context`. Live from the dashboard. |
| `--slots N` | 32 | 1 | Lines (session slots). 1 to 64. |
| `--slot S` | | 0 | The slot a golden mode runs in. |
| `--window-idle-s S` | 0 | 0 | Free a 2M or 4M window after S seconds with no request of its factor. 0 means only when the store needs the room. |
| `--snap-every N` | 1024 | 1024 | Positions between window bookmarks. |
| `--snap-all` | off | off | Keep every window bookmark (no thinning with distance from the end). |
| `--small-rows N` | 8 | 8 | A turn of at most N new positions runs as one decode step (0 to 8). |
| `--pscan off\|ext\|all` | all | off | The decode index scan split by positions over the four ranks: `ext` in the 2M and 4M windows, `all` in every window. A step of more than 16 rows scans whole. |

### The memory store

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--pool-free-gib G` | 6.3 | unset | Memory left to the host on every Spark at start, with every line outside the store at its cap ([store.md](store.md#the-sizing-rule)). |
| `--pool-tokens N` | unset | unset | Size the store to hold N positions instead (N x 5 / 16,384 chunks). |
| `--pool-pick smaller\|larger` | smaller | smaller | With both of the above, which store to take. |
| `--pool-slack-gib G` | 0.75 | 0.75 | The kernel's own growth, a line outside the store that nothing enforces. |
| `--front-mib N` | 840 | 0 | The front-end process's cap (rank 0). Give `dsfront serve` the same value. A `--pool-free-gib` start refuses 0. |
| `--front-now-mib N` | 0 | 0 | What the front-end holds at the read. 0 means the whole cap comes off the store. |
| `--media-mib N` | 2048 | 2048 | The media worker's line outside the store when nothing lends it memory. |
| `--media-idle-mib N` | 128 | 128 | With `--leases` and the helper: the media worker's line between image requests; each request's share is lent. |
| `--frame-stage-mib N` | 400 | 400 | The largest request frame. A larger frame is answered `too-large` unread. The reserved line is twice the largest text frame (4 bytes a position of `--max-ctx`, plus 64 KiB) with `--leases` and the image encoder, else twice this plus the pulled images' slots. |
| `--ids-host-mib N` | 1024 | 1024 | Token ids kept in memory on rank 0. Past it, the ids of idle conversations that are on the SSD leave memory; they are read back from the SSD pieces, each checked, before the conversation is used. |
| `--grow-ahead N` | 131072 | 131072 | Positions of output a request reserves past where it is (at least 64; at most its `max_tokens`). |
| `--copy-mib N` | 512 | 512 | Copy drafting's memory on every rank, counted by the store's sizing. |
| `--lend-null-mib N` | 0 | 0 | The measured spread of available memory, the tolerance of the hand-over proof when above 256 MiB (tests). |

### Images

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--leases`, `--no-leases` | on | off | Image memory lent from the store per request (protocol 9). Images need it. |
| `--memlimit-socket PATH\|off` | `~/dsgb10/run/pico-memlimit.sock` | none | This Spark's `pico-memlimit` helper, which raises the media worker's memory limit with each lease and lowers it after. Images need it. |
| `--lease-max-mib N` | 1434 | 1434 | The largest lease. A request that needs more is answered 413. |
| `--max-image-rows N` | 614400 | 614400 | The image rows of one request (600 images of 1,024 rows). |
| `--pull-timeout-s S` | 120 | 120 | A request whose asked image has not arrived for this long ends with an error. |
| `--vit-beside-sms N` | 8 | 8 | The SMs of the encoder's green context beside decode (the driver's granule is 8): its gathers, and its compute too with `DSGB10_VIT_COMPUTE=green`. 0 encodes in place, which a start with images refuses. |

A serve start with `--vision-weights` is refused (exit 78) without `--leases`, without the helper, with `--vit-beside-sms 0` or a
value that leaves decode too few SMs, with `--kv-split off` or `max`, with `--exact`, with `DSGB10_WIDE` other than 128, or on a
build other than 128 rows (`engine/server/lease.h`, `images_mode_ok` and `images_untested`).

### SSD tier, kept sessions and the split cache

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--disk-gib G` | 512 | 32 | The SSD tier's maximum size. Each rank offers its free space minus 32 GiB, never less than its cache file already holds; all take the smallest. 0 means no tier, and a start with no tier **deletes** its tag's cache files. A start with a lower `--disk-gib` than the existing cache files' size (and every file is fit) reuses them and cuts the tier to it: only the conversations with a piece past the cut are dropped (an offer under 1 GiB is no tier for that start, and fit files are left alone); the dashboard changes the size live. |
| `--disk-dir DIR` | the fleet file's `RANK<r>_SPILL` | the same | The tier's directory. |
| `--disk-tag T` | none (the units pass `service`) | none | Names the files `rank<r>.T.spill`, so runs of another tag never touch them. At most 32 of a-z, 0-9, `_`, `-`. |
| `--keep-gib G` | none | none | Accepted and ignored; a start that is given it says so. The cache file is always kept whole, and a planned stop (SIGTERM) writes every conversation to it and syncs it. |
| `--keep-days D` | 3650 | 3650 | Drop a conversation unused this long, while nothing runs (a start does not look at age). A full file drops the oldest first in any case. Live from the dashboard. |
| `--ssd-flush-s S` | 30 | 30 | While nothing runs and the store's images changed, the conversations on idle lines are saved to the store, and so written to the SSD, at most this often (at least 1 s). |
| `--ssd-sync-ms N` | 5000 | 5000 | The cache file is synced by a thread of its own every N ms when anything was written since the last sync. 0 means the file is never synced by this thread (a planned stop still syncs it), and `--ssd-sync-mib` does nothing. What was written and synced survives a crash. |
| `--ssd-sync-mib N` | 1024 | 1024 | The file is also synced as soon as N MiB were written since the last sync; at most half the free-block reserve, so a small file syncs more often. 0 means no bound by size. |
| `--ssd-reserve-pct P` | 5 | 5 | The tier keeps P percent (0 to 25) of its blocks free (at least 2,048 blocks, at most a quarter of the file): a take that would leave fewer first drops the least recently used conversation, so a freed block is written over only after a reserve of newer writes. Rank 0's value is every rank's. 0 means none. |
| `--cache-wipe` | off | off | One start with a new, empty cache file on all four ranks (a new file set); the start says so in one line. Remove it after that start, or every start empties the cache. Needed once after another checkpoint: the cache does not look at the weights. A changed abliteration file needs none ([ablit.md](ablit.md#when-a-variant-changes)). |
| `--kv-split off\|tiered\|max` | tiered | off | `tiered` and `max` mark a conversation that is on no line and has no request in flight, so its pieces already on the SSD become free chunks with intact bytes. `off` marks nothing. `cache` is read as `max`. |
| `--kv-split-budget P` | 16 | 16 | Blocks one idle imaging command writes (at least 3: the end marker of a conversation is 3 blocks of the disk tier, 2 without the draft module's windows; a lower value is raised and the start says so). |
| `--kv-split-after-s S` | 0 | 0 | The idle age before the idle engine images a conversation. |
| `--kv-split-high N`, `--kv-split-low N` | the larger of 256 MiB and 1/16 of the store; half of it | the same | Pace the split on an engine without the SSD tier. With the tier they set nothing. |
| `--kv-split-pass-ms N` | 50 | 50 | The longest a pass of split commands runs with requests in flight, at the highest pressure; down to a fifth as pressure falls; 250 ms with nothing in flight. |
| `--kv-join-pieces J` | 64 | 64 | Pieces one return command brings back. |
| `--kv-join-whole-ms M` | 250 | 250 | A return estimated at most M ms goes back to back; a longer one interleaves with the decoders. |

### Prompts and turns

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--prefill-rows N` | 8192 | 4096 | Rows a prefill pass takes on the standing buffers. |
| `--prefill-rows-max N` | 16384 | 0 | Rows a pass takes on the second set of buffers the store lends: a multiple of 64, at most 16384. 0, or equal to `--prefill-rows`: no second set. Serve only. |
| `--interleave`, `--no-interleave` | on | on | Process long prompts in pieces between decode steps. When off, every prompt whole. |
| `--interleave-whole-rows N` | 32768 | 32768 | With nobody decoding, a prompt of at most N rows to compute is processed whole. |
| `--interleave-gap-ms N` | 600 | 600 | The longest a decoder waits between steps; the piece size follows from it (at least 100). |
| `--interleave-rows N` | 0 | 0 | A fixed piece size instead (0 means from the gap). |
| `--interleave-share P` | 10 | 10 | The decoders' share of the time, per cent (10 to 90). |
| `--interleave-burst-max-ms N` | 1000 | 1000 | One decode window at most (at least 50). |
| `--interleave-push-rows N` | 131072 | 131072 | A queued prompt of at most N rows starts beside the one being processed. 0 means none. |
| `--wait-bound-ms N` | 2000 | 2000 | The longest a request goes without a token while others decode (0 means no turns; otherwise at least 100). |
| `--slice N` | unset | unset | A test control: turns of a fixed N tokens. |
| `--exact` | off | off | Every prompt processed whole and in place, for bit-level checks. Not with images. |
| `--ced` | on unless `--exact` (serve does not read the flag) | off | CED prefill for turns of at least 128 new positions. |

The switch, the share, the gap and the two row limits change live from the dashboard; `--interleave-rows` is set at the start.

### Drafting

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--spec`, `--no-spec` | on | off | DSpark drafts. They change the speed, never the tokens. |
| `--draft-fp8`, `--draft-bf16` | FP8 | bf16 | The drafter's head GEMV on an FP8 copy of the vocabulary head. |
| `--draft-head4`, `--no-draft-head4` | on | off | That head as MXFP4. Not with `--draft-bf16`. |
| `--draft-markov8`, `--no-draft-markov8` | on | off | The drafter's Markov head as FP8. |
| `--spec-drafts N` | the draft pass's rows (`DSGB10_DRAFT_MAX`) | the same | The most drafts a step verifies. |
| `--spec-cost C1,dC,Cdraft` | 16.06,2.77,2.73 | the same | The one-session gate's prices in ms: a one-row step, each further row, the draft pass. |
| `--spec-thresh T` | from `--spec-cost` | the same | A fixed survival threshold instead. |
| `--spec-gate thresh\|ratio\|marginal` | thresh | thresh | The one-session gate's rule. |
| `--spec-row-ms a,b,c,d,e,f` | 21.10 to 38.70 | the same | The ms of a step verifying 0 to 5 drafts, for the `ratio` and `marginal` gates. |
| `--head-raw` | off | off | The vocabulary head's GEMVs on the bf16 head as loaded, not its exact coding (same bits). |
| `--no-l2pf` | off | off | No L2 weight prefetch in the decode step's idle windows (same bits). |

### Engram row cache

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--engram-cache-mib N` | 2032 | 4096 | The row cache's size at start. Live from the dashboard. |
| `--engram-cache-max-mib N` | 16384 | 16384 | The most it can grow to. |
| `--engram-cache-min-mib N` | the start size | the start size | The floor it gives way down to when the store is short. |
| `--engram-vram off\|on\|require` | on | off | Put the cache's first slots in the GB10's display reservation. `on` falls back to ordinary memory with a start line; `require` stops. The engine's user must own the card and no screen may be connected. |
| `--engram-vram-card PATH` | `/dev/dri/card0` | the same | The DRM device. |
| `--engram-vram-mib N` | 2032 | 2032 | The most it asks the card for. |
| `--engram-vram-sysfs DIR` | `/sys` | `/sys` | Where the card's display outputs are read (tests point it at a fake tree). |
| `--no-engram` | off | off | Run without the Engram tables. |

### Other

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--node-stats-port N` | 9760 | 9760 | The dashboard's node sampler on this rank's first link address. 0 means none. |
| `--step-timeout S` | 120 | 120 | Seconds a step may take before the rank stops. |
| `--threads N` | 4 | 4 | Host threads. |
| `--ring-cap BYTES` | 16777216 | 16777216 | The ring's collective buffer per rank. Under 16 MiB long prompts are read a pass at a time, not two together. |
| `--profile-from-req N` | 0 | 0 | Request N's first command opens nsys's capture range on every rank. |

Do not trace an engine that is serving users: nsys's graph-node trace (`--cuda-graph-trace=node`) can end an engine with 8 or more
users generating with a GPU memory fault (Xid 31).

Retired flags (`--slot-gib`, `--session-gib`, `--session-margin-gib`, `--no-vmm`) stop the start with a line naming
`--pool-free-gib` and `--pool-tokens`.
`--big-slots 0` is accepted and does nothing; another value stops the start.

## Engine: test modes

`--mode prefill|tf|generate|bench|decode|batch|spectf` run the engine against golden data or synthetic inputs. Their options:

| Option | Mode | What it does |
|---|---|---|
| `--golden DIR` | all | The golden data. |
| `--chunk N`, `--inject`, `--inject-sub`, `--per-position` | prefill | Chunk size (1 to 8 rows); each layer fed the golden input; logits at every position. |
| `--prompt N`, `--k N`, `--limit N` | tf, spectf | Prompt length, rows per step (1 to 8), end position. |
| `--gen N`, `--temp T`, `--top-p P`, `--top-k K`, `--seed S`, `--loop` | generate, decode | Tokens to generate and sampling; `--loop` runs generation through the decode loop. |
| `--ctx N`, `--ctxs a,b`, `--steps N`, `--ks a,b`, `--bench-stride S`, `--bench-groups G,...` | bench, decode | Contexts, steps and rows per step for step-time measurement. |
| `--batch LIST`, `--batch-tf`, `--batch-rows G` | batch | Sessions decoding together, optionally teacher-forced. |
| `--big`, `--ahead N`, `--onset N`, `--graph-sweep`, `--no-graphs` | several | The prefill path for long prompts; queued steps; graph controls. |
| `--layers N`, `--first L`, `--quiet` | all | A subset of layers; less output. |
| `--profile`, `--profile-at N` | decode, big prefill | nsys capture range. |
| `--wave-probe MASK`, `--wave-probe-at POS` | big prefill | Time a layer's FFN beside a second attention (outputs are not the model's). |
| `--tree-probe FILE`, `--tree-sib N`, `--seq-list FILE`, `--route-file FILE`, `--props FILE`, `--route-every N`, `--chain-every N` | spectf, generate | Experiments on draft trees and prompt-lookup drafts. |
| `--bgraph-bodies N`, `--bgraph-noif`, `--bgraph-check` | batch | Diagnostics of the batch step graph. |

## Engine: environment settings

### Served settings

| Variable | Served | Unset | What it does |
|---|---|---|---|
| `DSGB10_COPY` | 1 | off | Copy drafting. Every rank. |
| `DSGB10_BUDGET` | 1 | off | A session may draft into the rows other sessions leave free. Every rank. |
| `DSGB10_DRAFT1` | 4 | off | A batch step of this many sessions or more makes all their drafts in one pass. Every rank. |
| `DSGB10_DRAFT_MAX` | 7 | 5 | Block rows of a one-session draft pass (5 to 7). Every rank. |
| `DSGB10_DRAFT_SEE` | 5 | 7 | With `DRAFT_MAX` above 5: the block's first places that look at each other alone. At 5 the first five drafts are those of the block the drafter was trained on. Every rank. |
| `DSGB10_PATTERN` | 1 | off | Record drafts: in tables, lists and JSON the last records tell how the next one goes on ([batching.md](batching.md#record-drafts)). Needs `DRAFT_MAX=7` and `COPY_ROWS` above 8. No reply changes. Every rank. |
| `DSGB10_DRAFT_DYN` | 4 | off | With `DRAFT_MAX` above 5: the long block runs only after a step that accepted at least this many drafts. Every rank. |
| `DSGB10_HEAD4_C1` | 1 | off | Keeps the FP8 copy of the draft head beside the 4-bit one. Every rank. |
| `DSGB10_CF_MLP` | none (`pico.env` names the file) | none | The confidence network (`tools/stack4/cfmlp_cml.bin`). Without it the batch confidence setting does nothing. A start whose file is missing or of the wrong size stops. Compared by content across ranks. |
| `DSGB10_CF_ALPHA` | 1.0 | 1.0 | Scales the one-session gate's threshold. Every rank. |
| `DSGB10_BATCH_CF` | 1 | off | The confidence network's survival in batch steps. Every rank. |
| `DSGB10_BATCH_TRIM`, `DSGB10_BATCH_TRIM_COST` | 1; 19,2.9 | off; 24,2.2 | Trim batch drafts within 16 rows by expected tokens per ms, at a step cost of a + b x rows ms. |
| `DSGB10_COPY_ROWS` | 128 | 8 | A request decoding alone that repeats text may verify up to 31 (`32`), 63 (`64`) or 127 (`128`) copy drafts in one exact step. 8, 32, 64 or 128. Every rank. |
| `DSGB10_WIDE` | 128 | off (16 rows) | Steps of 17 to N rows run through the prefill GEMMs. At most the build's row limit. Every rank. |
| `DSGB10_WIDE_S` | 3 | 6 | The fewest sessions a step needs to take the wide rows. Every rank. |
| `DSGB10_WIDE_COST` | 15.5,3.33,57,1.1 | 26,2.1,56,1.6 | The set step costs in ms: a + b per row up to 16 rows, c + d per row above. Shared steps of more than 16 rows start from them until the engine has learned its own (`DSGB10_STEP_LEARN`). |
| `DSGB10_STEP_LEARN` | on | on | Dynamic Drafting: the engine learns what a shared step costs by its size and number of sessions, by trying neighbouring sizes ([batching.md](batching.md#dynamic-drafting)). `0`: the set costs stay. Read by rank 0. No reply changes. |
| `DSGB10_TRUST` | 3 | off | Dynamic Drafting: how far the drafter's confidence can be trusted, learned from the drafts that were checked: 1 in shared steps, 2 in the steps of a request alone, 3 both, 0 off ([batching.md](batching.md#dynamic-drafting)). No reply changes. Every rank. |
| `DSGB10_WIDE_SH` | 1 | off | Wide steps run the shared expert on the side stream. Same bits. |
| `DSGB10_WIDE_AR` | 2 | 0 | Wide steps all-reduce as reduce-scatter + all-gather; 2 gathers the FFN's sums in bf16. Same bits. Every rank. |
| `DSGB10_HEADG` | 2 | 1 | 1: a wide step's head in one read of its weights; 2: on rows normalised once; 0: 16-row groups. Same bits. |
| `DSGB10_NORM_EXACT` | 1 | 0 | A row's RMSNorm sums in the fused kernels' order in steps of 9 rows or more. Every rank. |
| `DSGB10_WIDE_EXACT` | 95 | 0 | Bit set of the families of a wide step computed with the 1-8-row arithmetic: 1 wq_a, wkv and wq_b; 2 wo_a and wo_b; 4 the gate; 8 the MoE; 16 the Engram GEMV; 64 through the row-group kernels. Every rank. |
| `DSGB10_WIDE_EXACT_MT` | 2 | 1 | wo_b's row-group kernel: tiles of 8 weight rows per warp. Same bits. |
| `DSGB10_WIDE_EXACT_SH` | 1 | follows `DSGB10_WIDE_SH` | With bits 8 and 64: the shared expert on the side stream. Same bits. |
| `DSGB10_WIDE_EXACT_RS` | 2 | 0 | With bit 64: the kernels of the exact FP8 GEMVs. `0` the row-group kernel, `1` the slice-serial one, `2` chooses per site and step size. Same bits. |
| `DSK_MOE_DOWN` | 1 | 0 | With bits 8 and 64: the exact MoE down projection with one tile per warp and bulk copies. Same bits. |
| `DSGB10_DOWN_NCH` | 4 | 3 | The exact down kernel's form, each with one bulk copy of a unit's weights: 3 as it is, 4 with the up kernel's operand forms, 1 with those forms and the code words by plain loads. Same bits. |
| `DSK_DOWN_F2`, `DSK_DOWN_F3` | 1 | 0 | On that form 4: the shared expert's half-units are computed first, beside the first copies, and added at the end; a unit's raw scale groups past its first four are loaded with them. Same bits. |
| `DSK_DOWN16` | 1 | 0 | Steps of 9 to 16 rows: the experts' down kernel with one warp per tile (`3`: another form). Same bits. |
| `DSK_DOWN128` | 7 | 4 | Steps of 97 to 128 rows: warps per block of the exact down kernel. Same bits. |
| `DSGB10_REUSE_EXACT` | 1 | off | A reused prompt's remainder of at most `--small-rows` positions takes the prefill path, so a regenerate equals the first reply bit for bit. |
| `DSGB10_CERT` | 1 | off | The certified LM head. Every rank. |
| `DSGB10_PACK8` | 1 | off | A second copy of the large 8-bit weights of the attention (`wq_b`, the indexer's, `wo_b`), packed without loss to about 84 %, for the steps of up to 8 rows, which are bound by the memory: the kernel unpacks what it multiplies with. The start checks every byte. Same tokens. Holds 741 MB more per Spark, taken from the store. |
| `DSGB10_GSAMPLE` | 1 | 0 | Sampled requests draw through the Gumbel-max sampler ([batching.md](batching.md#sampled-requests-the-gumbel-path-and-coupled-drafts)), but for seeded ones with a top-p or top-k, which keep their text. 2: those too. Every rank. |
| `DSGB10_GCOUPLE` | 0.8 | off | With `DSGB10_GSAMPLE`: the drafter picks its guesses with the request's own noise, so more of them hold; its scores are sharpened by this factor (`Td,Td2,..`: a number a depth). Replies are the same. Every rank. |
| `DSGB10_CERT4` | 1 | on with `DSGB10_CERT` | The certified head's coarse reads from two 4-bit planes (93 MB each a Spark) in place of the drafter's 8-bit copy of the head (170 MB, not kept with the served `DSGB10_DRAFT_HEAD4_BATCH=160`; kept beside the planes when that is smaller or the drafter has no 4-bit head): the first plane bounds every logit, its 8 best rows are refined with the second for the threshold, the rows left are refined, and the exact head runs where a winner can lie. For the steps of one session and for shared steps of up to 64 rows; a step with a request that asks a top-p, a top-k, top logprobs or a temperature above 1 reads the whole head. `2`: one session's steps only; `0`: the 8-bit form. Same tokens. Alike on every Spark. |
| `DSGB10_PF_DP` | 1 | off | PP passes of `DSGB10_PF_DP_ROWS` tokens or more (1,024) split attention by tokens over the ranks. Same bits. Holds 1,081 MiB more weights per rank, taken from the store. |
| `DSGB10_PF_TUNE` | hc,small,down,sf | none | Prefill kernel shapes per row count: the hyper-connection split for passes of up to 344 rows per rank, small-row passes, the column-group down kernel from 4,096 rows, and `sf`: the dense 8-bit multiplications' default tile with its scales copied ahead of each stage at the sizes where that is faster (`sf=2`: at every size), and the Engram's multiplication in slabs of rows that stay in the L2 (the same bits). Also `rs=N` (8) and `comb=N` (8), the blocks of the exchange kernels, and `hcr=R` and `hcp=P`, the rows a block of the whole hyper-connection kernel and how many blocks of columns ahead it fetches (without them by the rows of each call). `@FILE` reads the text from a file again whenever it changes. Same bits. `two=0`: pieces of 2,624 rows or more run as one pass at a time, not as two together; read once, at the start, and the same on every rank. `pair=0`: the two halves of a piece of up to 8,192 rows read the experts' second matrix one after the other, not in one read; `from=R` (2624): the rows from which a piece runs as two halves, 2,112 to 8,128 in steps of 64. For these two rank 0's setting decides for every rank, at each piece. |
| `DSGB10_PF_SLICE` | 1 | 1 | Beside decoding sessions a text prompt keeps its full passes, which pause between layers ([interleave.md](interleave.md)). 0: none pauses; a short prompt is read whole, a longer one in pieces of few rows. Read by rank 0. Same bits. |
| `DSGB10_RING_DIRECT` | 2 | 0 | 1: on one switch every rank writes to every other directly; 2: also merged. Set 0 on a cabled ring; the served settings put 2 in force when it is missing. |
| `DSGB10_RING_RSBAL` | 1 | 0 | The prefill reduce-scatter spreads each neighbour's share over the card's two PCIe functions. Every rank. |
| `DSGB10_MOVE_CHECK` | 1 | off | Each pair of chunks the store moves is summed on the device; a mismatch stops the rank. Costs time only inside a move. |
| `DSGB10_SPIN_NAP` | 1 | off | The three threads that read a word in a loop while the engine works (the ring proxy, the Engram reader, the wait for a step) stop their core's clock instead until the word changes, at most 50 µs at a time. Needs a CPU with WFET, as the Spark's; relays, ring statistics and a ring under repair keep the loop. Each rank reads its own: set it on every rank (`--setenv`). |
| `DSGB10_PF_OVL_FFN` | 1 | off | In a prefill pass of 1,024 rows or more the FFN's and the routes' all-gathers run on the comm stream while the gate, the router and the shared expert compute. Same bits. Every rank (a difference is refused at the start). |
| `DSGB10_PF_PLACED` | 1 | off | The inputs of a PP pass's experts, and the window keys of two passes that run together, live in a landing zone the network card of every Spark writes straight into: no copy into a send buffer and none out of a receive buffer. The zone is ordinary memory on huge pages, which the GPU's cache serves. Same bits. Takes 250 MB a Spark at `--prefill-rows 8192` and `--prefill-rows-max 16384`. Every Spark. |
| `DSGB10_PF_DEEPSELECT` | 1 | off | The indexer's top 512 of a long prompt (a scan of 4,096 compressed positions or more, about 8K tokens) without writing the scores: waves of position blocks, keeping only those that can still reach the top 512. Same positions and keys for every row, bit for bit. Not for layer 20 (its pool) and not for scans of more than 16,777,216 positions. The ranks need not agree. A value other than 0 and 1 stops the start. |
| `DSGB10_PF_DOWN_CS` | 1 | off | The prefill down kernel reads the coded scales (same bits). |
| `DSGB10_DRAFT_HEAD4_BATCH` | 160 | off | With `--draft-head4`: a batch draft pass of several sessions and at most N rows (N up to 160: 5 rows per session, 32 sessions) reads the 4-bit head once, as one GEMM, in place of the FP8 copy that batches read otherwise. The FP8 copy stays loaded (`DSGB10_HEAD4_C1`, the certified head). Only drafts change, never a reply. Set on every rank for a clean measurement; a value outside 0 to 160 stops the start. |
| `DSGB10_ACCEPT_ALL` | 1 | 0 | A shared step's sessions hand their new rows to the drafter in one call at the start of its draft pass, not one after the other. Same bytes. |

### Other settings

| Variable | Default | What it does |
|---|---|---|
| `DSGB10_OEA=K0,KP,MINROWS` | off | The speed profile (`4,12,9`; not recommended): in a step of MINROWS rows or more holding two or more requests, each row keeps its top K0 experts and takes the rest from those the step already reads among its top KP. Replies then depend on who shares a step. The dashboard's SPEED PROFILE switch turns it on and off between two steps. Every rank. |
| `DSGB10_WIDE_OEA=K0,KP` | `DSGB10_OEA`'s | The re-route's pair for wide steps. Every rank. |
| `DSGB10_RELAX=G`, `DSGB10_RELAX_P=P`, `DSGB10_RELAX_THRESH=T` | off | Lossy relaxed accepts for greedy one-session steps (a logit gap, a probability floor, a fixed survival threshold). Either of the first two turns the copy learner off and needs `DSGB10_CERT=0`: with the served certified head the start stops. Every rank. |
| `DSGB10_GCOUPLE_CF=A,B` | off | With shared dice (`DSGB10_GCOUPLE`): the old drafter's confidence `x` becomes `A x + B` (its logit). Every rank. |
| `DSGB10_ATTN_FOLD=0\|1` | 1 | A drafter's attention over more than 10 blocks of keys in one sweep a row; 0: the kernel that takes a block each and adds them up. Every rank. |
| `DSK_ATTN_P32=0`, `DSK_DOWN7_FROM=N`, `DSK_FP8Z_FORM=1\|2`, `DSK_FP8Z_AHEAD=2\|3\|4` | 1; 96; 2; 3 | For measuring and the tests: the prompt attention 64 keys at a time, the rows from which the down kernel takes 7 warps a block, the packed weights' kernel and how many blocks it keeps on their way. The same bits. |
| `DSGB10_PF_ROUTE_DUMP=DIR` | off | Rank 0 writes the experts every row of a prompt pass is sent to, a file a layer. It waits for the GPU each time: never for timing. |
| `DSGB10_COPY_ADAPT=0\|1` | on with copy drafting | The copy learner. 0 means the table alone decides. With a relaxed accept it is off; naming 1 beside one stops the start. |
| `DSGB10_COPY_TABLE=FILE` | the built-in table | A copy survival table: 4 lines of 7 numbers in (0, 1]. The same path on every rank. |
| `DSGB10_COPY_MIN=N` | 8 | The shortest match copy drafting uses. |
| `DSGB10_COPY_ENTER=N` | 32 | With `DSGB10_COPY_ROWS`: the match length (8 to 72) before the first long copy step. |
| `DSGB10_COPY_SHARE=0\|1` | 1 | `0`: in shared steps a session that repeats text it holds verifies at most 7 copied tokens a step. By default (with `DSGB10_COPY_ROWS` above 8 and `DSGB10_ACCEPT_ALL=1`) up to two sessions of a step verify up to 15 each once a copy has held for `DSGB10_COPY_ENTER` tokens. Never changes a reply. Every rank. |
| `DSGB10_COPY_DELTA=1\|2` | off | A request's prompt goes to the ranks from the first position their copy may not hold. `2` audits it against the whole prompt. Rank 0's environment is enough. |
| `DSGB10_CF_TAIL=A,B` | 1,0 | The confidence of draft rows past 5: the head's logit scaled A c + B. Every rank. |
| `DSGB10_BATCH_CAL=a1,b1,...,a5,b5` | none | A per-depth calibration of the batch draft survival. Every rank. |
| `DSGB10_WIDE_PRICE=a,b,c,d` | off | Measured prices of the 112- and 128-row bodies against 96 rows, at 24 and at 32 sessions. |
| `DSGB10_WIDE_SMIN=S` | 0 | The trim of wide-step drafts drops drafts below this survival. |
| `DSGB10_NARROW_MOE=N` | 0 | Steps of N to 16 rows through the router and the wide experts' kernels (same bits). It bypasses `DSK_DOWN16`'s kernel; the two do not stack. |
| `DSGB10_GATE_SEP=1[,LO,HI]` | off | In steps of LO to HI rows (2 to 4), an empty kernel between the router gate and the MoE. Same bits. |
| `DSGB10_PF_DP_ROWS=N` | 1024 | The fewest tokens a PP pass needs for `DSGB10_PF_DP`. |
| `DSGB10_PF_WOB_DIST=N` | 128 | In a prefill pass of at most N rows (1 to 128; 0 means off) each rank multiplies every row of its wo_a output by its own 10.5 MB slice of wo_b, and the bf16 partials travel in one all-to-all, in place of reading all four ranks' wo_a outputs (42 MB). Same bytes. Applies to the attention by heads only. Every rank must have the same effective value (unset, empty and `128` are one value); a value outside 0 to 128 stops the start. |
| `DSGB10_PF_DWS=N` | 4096 | The prefill down kernel with a mover warp from N rows (0 means never). Not used when `DSGB10_PF_TUNE` has `down`. |
| `DSGB10_DRAFT1_GEMM=0` | on | In the one-pass batch draft, wq_b, wo_a and wo_b as GEMV calls too. |
| `DSGB10_DRAFT_FP4=BITS` | 0 | The draft model's own dense weights also as 4-bit, made at the start from its FP8 ones: a sum of 1 (shared experts), 2 (wo_b), 4 (wo_a) and 8 (wq_b), 0 to 15. A batch pass of 2 or 3 sessions reads the 4-bit copies. A pass of one session, a pass of 4 sessions or more and the certified head read the FP8 weights, which stay: the start prints what the copies cost (about 55 MiB per Spark with all four). The shared experts' copy is read by the 9..16-row MoE kernels (not with `DSK_SEL16=1`). Drafts from 4-bit weights are accepted a little less often. Only drafts change, never a reply. Set on every rank for a clean measurement; a value outside 0 to 15 stops the start. |
| `DSGB10_RING_ACK_TIMEOUT=N` | 14 | The queue pairs' acknowledgement timeout exponent (1 to 31): a try waits 4.096 µs x 2^N (14: 67 ms, about 0.47 s for all seven tries). A link down longer than that with traffic in flight stops the engine. |
| `DSGB10_RDMA_TC=N` | 0 | The traffic class of every queue pair's RoCE packets (0 to 255; a ring repair's rebuilt ones too): the switch can then give the ring its lossless class by its DSCP. 106 is DSCP 26 with ECT(0). 0 keeps the packets unmarked. Each rank reads its own: set it on every rank (`--setenv`). A value outside 0 to 255 stops the start. |
| `DSGB10_RING_REPAIR=1`, `DSGB10_RING_REPAIR_S=S`, `DSGB10_RING_REPAIR_QUIET_MS=N` | off; 90; 1000 | When a queue pair fails, the four ranks rebuild every queue pair and resend instead of stopping. Needs the direct ring and the ring statistics off. Every rank. |
| `DSGB10_LOG_DETAIL=1` | off in serve | A serving engine also prints per-request detail (how far a prompt is read after each piece, with the time), the per-step timeline and the spill and split lines. Every other mode prints them. The line with a request's verify steps and drafts is printed for every request that verified drafts, with or without it. |
| `DSGB10_STORE_CHECK=1` | off | Print the store's digest after each window, state and reservation command; the four ranks' lines must agree. Rank 0 also prints what the image leases hold of their limits at each grant. |
| `DSGB10_LCP_CHECK=1` | off | A test switch. A request that waits for room keeps its common prefix with its conversation instead of comparing the two again; with this, rank 0 also compares them every time and stops the engine if the kept value differs. The start prints a line when it is on. Rank 0's environment is enough. |
| `DSGB10_SIEVE=0` | on | Do not hold spare memory while the weights are read. |
| `DSGB10_NO_GATHER_ALIAS=1`, `DSGB10_ALIAS_CHECK=1` | off | Keep separate copies of gathered weights, or check every slot's checksum in place. |
| `DSGB10_VMM_POISON=1` | off | Freed chunks are filled, so a stale read shows. |
| `DSGB10_CERT_SAMPLED=0` | on | With `DSGB10_CERT=1`, sampled rows keep the full head. Every rank. |
| `DSGB10_CERT_BSCALE=S` | 1 | Widen the certified head's error bound (at least 1). |
| `DSGB10_L2PF_SKIP=LO-HI[:WINDOWS]` | unset | A measuring control: the L2 weight prefetch off in steps of LO to HI rows, in the windows listed (1 the FFN's all-reduce, 2 the attention's all-gather, 3 the attention, 4 its all-reduce). Same bits. |
| `DSK_PRE2=<mask>` | 3 | Decode GEMVs that fetch their second weight batch before the dependency wait: 1 wq_a + wkv, 2 the router gate. |
| `DSGB10_L2PF_S`, `DSGB10_L2PF_T`, `DSGB10_L2PF_W` = `TARGETS,W1,W2,W3,W4` | by step size | Measuring controls: which weights the L2 prefetch takes and how long each of its four windows lasts (µs), for steps of 2 to 8 rows, of 9 to 16, and of more. Same bits. |
| `DSK_HIDE2=<mask>` | 10 | Weight loads behind the collectives: 2 wq_b on two MMA tiles per warp at 2 to 8 rows (only with `DSGB10_RS_FEW` below 3), 8 an L2 prefetch behind the draft pass's collectives. |
| `DSK_AMOE=0` | on | At one row, the MoE down kernel and the FFN's closing all-reduce keep their 8-row launches. |
| `DSK_MOE_UPF=0..3` | 3 | How the exact MoE's up kernel gives its MMAs their operands (3: the whole-word e2m1 expansion). Same bits. |
| `DSGB10_MOE_UP_V2=1` | off | A second form of the decode experts' up kernel for steps of 1 to 8 rows (`k_moe_up_v2`). Only where the weights carry the scale code. Same bits. The ranks need not agree. A value other than 0 or 1 stops the start. |
| `DSGB10_MOE_DN_V2=1` | off | A second form of the decode experts' down kernel for a step of 1 row (`k_moe_down_v2`). Only where the weights carry the scale code. Same bits. The ranks need not agree. A value other than 0 or 1 stops the start. |
| `DSGB10_MOE_RSV_SM=N` | off | The MoE up kernels' persistent grid launches N SMs' worth of blocks fewer than fit (1 to 8; 0 means off), leaving room for the exchanges' copy kernels and the weight prefetch. Up kernels of steps of 1 to 16 rows, except `DSGB10_MOE_UP_R16B`'s form at 9 to 11 rows and where `MoeCfg::up_grid` is set. Same bits. The ranks need not agree. A value outside 0 to 8 stops the start. |
| `DSGB10_MOE_DN54=1` | off | A third form of the decode experts' down kernel for steps of 2 to 4 rows (`k_moe_down_v2_54`). Only with the engine's down kernel and where the weights carry the scale code. Same bits. The ranks need not agree. A value other than 0 or 1 stops the start. |
| `DSGB10_MOE_UP_R16B=1` | off | A third form of the decode experts' up kernel for steps of 9 to 11 rows (`k_moe_up_r16`). Only with the engine's up kernel (not `DSK_SEL16=1`'s) and where the weights carry the scale code. Same bits. The ranks need not agree. A value other than 0 or 1 stops the start. |
| `DSGB10_MOE_FUSED16=1` | off | A test control: the decode experts' up and down kernels of steps of 12 to 16 rows as one persistent launch (`k_moe_fused_r16`). Only where the weights carry all three scale codes and the engine's own kernels would run. Its blocks wait on each other, so a kernel running beside it (the image encoder, a prefill pass) delays the step. Same bits. The ranks need not agree. A value other than 0 or 1 stops the start. |
| `DSK_SEL16=1` | off | Another form of an expert kernel, with the served form's bits. |
| `DSK_RS_PASS=3\|4` | 3 | Groups a pass of the slice-serial FP8 kernel walks at 7 and 8 groups. The Engram's projection always takes 3. |
| `DSK_PERSIST=N` | 1 | Calls of at most N rows take the persistent GEMV kernel. |
| `DSK_CARVEOUT=N` | off | The L1 carveout preference for the decode kernels. |

### Test controls

Each runs a comparison arm on one binary; none is for serving.

| Variable | What it does |
|---|---|
| `DSGB10_YARN_MIX=0` | One YaRN factor per run, the factors taking turns. |
| `DSGB10_SESS_MAX=N` | At most N entries in a run (the comparison with 16-entry steps). |
| `DSGB10_STEP_GROUPS=1\|2` | Force the groups a run of more than 16 entries steps in. |
| `DSGB10_NO_AHEAD=1` | No step queued behind the running one. |
| `DSGB10_RUN_UP=0` | A conversation changed far back is read again from the last bookmark before the change, or from its start, instead of from 2,560 tokens before it. |
| `DSGB10_KEEP_ROWS=0` | A decode run starts with one row a reply instead of the drafts it already had, and a reply gets none before its first step. |
| `DSGB10_EARLY_ROWS=0` | A prompt's Engram rows are read from the SSD when its turn comes, not from its arrival on. |
| `DSGB10_STOP_GATE=0` | The step queued behind a reply that ended alone by a stop token runs, though that token is fed already. |
| `DSGB10_PIECE_ONE_STEP=1` | Size a long prompt's pieces with one step. |
| `DSGB10_BURST_GAP=0\|1\|2` | `1` is the default. Prompts that wait beside decoding sessions share one budget per gap instead of the burst rule's whole reads: one that fits what is left is read whole, one that does not as far as a piece fits, the fewest rows first. `2` also keeps a burst's members out of the decode runs until their wait reaches `--wait-bound-ms`, which pauses their replies for up to that long. |
| `DSGB10_PF_GROUP=0` | Prompts that wait at the same moment are read one after another, not by one pass. |
| `DSGB10_RUN_EDGE=0\|1\|2\|3` | `3` (both bits) is the default, `0` neither. Bit 1: a unit of prompt work is charged what the decoders' next first step needs, by the learned price of its rows, instead of a full step. Bit 2: the decoders' window between a reader's units is a count of steps the run ends itself, instead of milliseconds ended by the pause word. |
| `DSGB10_REST_UNITS=N` | The budget of a copy to the SSD in a gap (default 32 units; `0`: none). |
| `DSGB10_COPY_AGE_S=N` | How long a cache piece may wait for its copy on the SSD while others compute (default 300 s; `0`: the next gap). |
| `DSGB10_IMAGE_SCRATCH=1` | Make a piece's image through device scratch. |
| `DSGB10_MOE_HAND=0` | The experts' second kernel waits for the end of the first one and makes its own list of the experts, and each block of the first one works out every row's picks. By default the second starts on an expert when the first is done with it, reads the first one's list, and the first one's blocks share the routing. Same bits. |
| `DSGB10_ATTN_ROW=N` | Steps of N rows and more compute a row's attention in one block of the kernel, without partial sums in memory (default 9; `0`: never). Same bits. |
| `DSGB10_RS_FEW=0\|1\|2\|3` | Steps of up to 16 rows: the attention's output projection (`1`), and the query projection too, from 9 rows on (`2`) or from 2 (`3`, the default), on the slice-serial kernel. Same bits. |
| `DSGB10_ROUNDS2=F,A,B` | Steps of F rows and more add up the experts' partial sums over the four systems in two rounds (a quarter of the columns each, then the quarters back) instead of one, steps of A to B rows the attention's (default 8,16,32; `0` for F or A: never). A step whose sums do not fit `--ring-cap` takes the other way. Same bits. Every rank. |
| `DSGB10_DRAFT_PF=A,B,C` | A shared draft pass over 4 sessions and more: how long its weights are fetched into the L2 cache ahead, in µs, before a block, under its attention and before its experts (default 90,60,55; `0,0,0`: not at all). Same drafts. |
| `DSGB10_DRAFT_SHORT=0` | A shared step's draft pass always makes five drafts a session. By default a pass for 4 to 16 sessions makes three while the fourth and fifth bring fewer tokens than their time costs; `A,B` sets that time, A + B n ms for n sessions (0.35,0.07). Only drafts change, never a reply. Every rank. |
| `DSGB10_DRAFT_LONG=0` | A shared step's draft pass never makes seven drafts a session. By default a pass for up to eight sessions makes seven, as a single session's does, while the sixth and seventh bring more tokens than their time costs; `A,B` sets that time, A + B n ms for n sessions (0.35,0.07), `A,B,N` also the most sessions (8; at most 16). Needs `DSGB10_DRAFT_MAX=7`. Only drafts change, never a reply. Every rank. |
| `DSGB10_MOE_QUEUE=0` | The experts of 2 to 16-row steps by fixed shares instead of the task queue. Same bits. |
| `DSGB10_MIX_SPLIT=0` | The FFN's mixes by a collective of their own instead of posted by the projection. |
| `DSGB10_FUSED16=1` | Use the fused prologues of 1-row and 9 to 16-row steps. Same bits. |
| `DSGB10_R16_EXACT=N` | The 9 to 16-row families as two groups of 8 rows. Every rank. |
| `DSGB10_WIDE_EXACT_GQ=0\|2\|4 (+16)` | The exact row-group MoE's groups of 16 row slots per pass; +16 reads the raw scales. |
| `DSGB10_TF_SOLO=1`, `DSGB10_TF_SESSROWS` | Teacher-forced batch-mode controls. Never set in serve. |
| `DSGB10_STEP_TRIAL=N`, `DSGB10_STEP_PRICES=S:R=ms,..`, `DSGB10_STEP_LOG=1`, `DSGB10_BATCH_TURN=N` | Tests of the learned step costs: two trials in every N steps; fixed costs by sessions and rows; every step of the batch mode printed; the batch mode in runs of N steps, as the server's turns. A speed test of the batch mode runs trials unless `DSGB10_STEP_LEARN=0`. |
| `DSGB10_PF_STALL=1` | The prefill's join clock ([ring.md](ring.md)). |
| `DSGB10_VIT_GATHER=today` | The image encoder's gathers as one chunk with the ring's own piece. Every rank (a difference is refused at the start). |
| `DSGB10_VIT_COMPUTE=green` | The image encoder's compute beside decode runs in its green context. The default, `primary`, runs it on every SM. |

### Diagnostics and dumps

`DSGB10_COMM_STATS=S` (ring statistics every S seconds while there is traffic), `DSGB10_STORE_TRACE=DIR` (a trace of every store
operation, replayable on any machine), `DSGB10_ROUTE_DUMP`, `DSGB10_FEAT_DUMP=DIR` with `DSGB10_FEAT_RANK`, `DSGB10_TF_DUMP=FILE`,
`DSGB10_CF_DBG`, `DSGB10_HEAP_CAP_MIB=N` (the process heap's cap in MiB, 1,024 by default, for a run under
compute-sanitizer or nsys).

### Development builds only (`-DDSGB10_DEV=ON`)

`DSGB10_STEP_LOG=FILE` (the step log), `DSGB10_MH_DUMP` with `DSGB10_MH_RANK` (the hidden-state dump), `DSGB10_CERT_CHECK` and
`DSGB10_CERT_FORCE` (the certified head checked against the full head; `FORCE` with `DSGB10_CERT4=0` only), `DSGB10_CERT_LOG`, `DSGB10_FORCE_NTOP`. A serving build
carries none of their code.

### Fault-injection builds only (`-DDSGB10_TEST_FAULTS=ON`)

`DSGB10_LEND_FAIL`, `DSGB10_PFLOAN_FAIL`, `DSGB10_LOAN_GATE`, `DSGB10_VIT_FAIL`, `DSGB10_VIT_FREEZE`, `DSGB10_VIT_POISON`,
`DSGB10_VIT_DUMP`, `DSGB10_VIT_MIDTEST`, `DSGB10_VIT_BUDGET_MS`, `DSGB10_IMAGE_SLOW`, `DSGB10_PULL_STALL_MS`, `DSGB10_YIELD_WAITS`,
`DSGB10_JOIN_SHORT`, `DSGB10_JOIN_SHORT_MS`, `DSGB10_ALLOC_TOP`, `DSGB10_ALLOC_OUTSIDE`, `DSGB10_VACATE_BUSY`, `DSGB10_MOVE_FAULT`,
`DSGB10_ENGRAM_BREAK`, `DSGB10_IMAGES_ANY_MODE`, `DSGB10_NO_LEND`, `DSGB10_END_FAULT`. Each is read only by the tests that use it. `DSGB10_LEND_FAIL=rank:R,step:B|C|back|win
[,skip:N][,tenant:T][,count:C]` fails that rank's step of tenant T's changes at its occurrences N+1 to N+C (once by default;
`engine/model/lend_fault.h`). `DSGB10_NO_LEND=1` (rank 0) stops an image read that waits for pixels from lending its line (ds41f-4xgx10-switchless/docs/vision.md "The known limit"): the
control arm of `pull_store_test.py lend`.

## Build options

| CMake option | Default | What it does |
|---|---|---|
| `DSK_WIDE_ROWS` | 128 | The widest step's rows: 64, 96 or 128. Images run only on the 128-row build. The four ranks refuse to start if their builds differ. |
| `DSGB10_SPARSE_LB1` | OFF | Compiles the decode sparse attention's `attn_kernel` with `__launch_bounds__(128, 1)` instead of `(128)`, in a build directory of its own. Same bits. |
| `DSGB10_DEV` | OFF | Development instruments (above). |
| `DSGB10_TEST_FAULTS` | OFF | Fault injection (above). |
| `DSGB10_NVTX` | OFF | NVTX ranges per turn, chunk, layer and part, for nsys. |

The test `fork_test.py` also builds with `-DDSGB10_POOL_NOCOW` (no copy on write), which it must fail.

## Front-end: `dsfront serve`

The served values are the defaults (`frontend/src/served.rs`).

| Option | Default | What it does |
|---|---|---|
| `--listen ADDR:PORT` | 127.0.0.1:18890 | Where it listens. Repeat for more. `0.0.0.0` and `::` are refused. |
| `--api-key-file PATH` | none | `/v1` and the dashboard require this key (the file's content, trimmed). Without it requests are not authenticated, with a warning. |
| `--engine-socket PATH` | `/tmp/dsgb10-engine.sock` | Rank 0's socket. |
| `--tokenizer PATH` | `~/dsgb10/model/tokenizer.json` | The checkpoint's `tokenizer.json`. A file that cannot be read stops the start. |
| `--model-name NAME` | `deepseek-v4.1-flash-1214` | The served name. With the default name, `deepseek-v4.1-flash-1017` and `-1017-ablit` are accepted too. |
| `--ablit-alias SUFFIX` | `ablit` | Serve `NAME-SUFFIX` on the next abliteration slot (repeatable, up to 4, in the engine's `--ablit` order). A name whose slot the engine did not load is refused, never run as `NAME`. |
| `--no-ablit-alias` | | Serve `NAME` only. |
| `--thinking`, `--no-thinking` | thinking on | Thinking for a request that does not say. The later of the two wins. |
| `--temperature T`, `--top-p P` | 1.0, 1.0 | Sampling defaults for a request that names none (temperature 0 to 2; top_p above 0 and at most 1). DeepSeek's rules for top_p apply: thinking on, at least 0.95; thinking off, 1.0. |
| `--max-tokens N` | 1048576 | Default and cap for `max_tokens`. |
| `--front-mib N` | 840 | The memory the process may hold, read every 10 s. The same number as the engine's. 0 means not watched. |
| `--front-table-mib N` | 0 | The session table's cap. 0 derives it from `--front-mib` (the cap divided by 1.1, minus 107 MiB); with both 0, no limit. |
| `--table-file PATH` | none | The session table, saved while serving and at a stop, read back at start (hashes and counts, never text). |
| `--table-save-s S` | 30 | How often a changed table is saved. Needs `--table-file`. |
| `--table-days N` | 3650 | How long an unused session is kept. The engine's `--keep-days` decides before that. Needs `--table-file`. |
| `--hold-s N` | 900 | While the engine is down, a request waits this long, then is answered 503 with `Retry-After: 60`. |
| `--admin-socket PATH` | none | Commands from `service.sh`: status, hold, release. For tests, `drafts off\|ahead`: whether tables are written ahead (`ahead` is the default: [protocol.md](protocol.md#a-table-written-ahead)). |
| `--no-loop-guard` | | Do not stop repetition loops. |
| `--loop-repair on\|off` | on | End a looping reasoning and let the model answer. The dashboard's switch changes it live and keeps the choice, as every setting chosen there ([dashboard.md](dashboard.md#settings-kept-over-restarts)). |
| `--no-prefix` | | Every request carries its whole prompt (protocol version 4). |
| `--tokenize-threads N` | 8 | Tokenizer threads. |
| `--dump-dir DIR` | none | Write each request, prompt and ids, and the output's ids, for debugging. |
| `--media-addr ADDR:PORT,...` | none | The media workers, rank 0's first. Without it image requests are refused. |
| `--max-image-rows N` | 40000 | Image rows of one request sent whole (an engine of protocol version 7). |
| `--max-image-rows-in-flight N` | 80000 | Those whole requests together (at least `--max-image-rows`). |
| `--max-body-mb N` | 48 | The body limit (1 to 4096). A declared length over it is answered 413 before it is read. |
| `--body-idle-s N` | 30 | A request head that is not whole within this long closes the connection, and so does an idle keep-alive connection that long after its last answer (clients' own pools expire earlier, such as httpx's 5 s, and open a new connection); a request body that sends nothing this long ends the request (408 on the generation routes, 400 where the body is read before the handler runs). |
| `--slow-client-s N` | 60 | A streaming client that leaves its stream unread this long while events wait for it: the stream ends and the request is cancelled on the engine; a write to any client that makes no progress for this long closes its connection. |
| `--body-min-kib-s N` | 16 | A body slower than this over `--body-idle-s` ends the request the same way. |
| `--node-stats ADDR:PORT,...` | none | Each rank's node sampler, for the dashboard's node health table. |
| `--dashboard-host NAME` | none | A host name the dashboard answers to, besides its own addresses and localhost. Repeat for more. |
| `--fan-tool PATH` | none | The tool behind the COOLING AND CLOCK box (`dgx-fan-fleet`). Without it the box is absent. |

The front-end serves at most its open-file limit less 512 client connections at once (at least 64); further clients wait to be
accepted.

`--effort` and `--encoding` are ignored with a warning.

Other `dsfront` commands: `admin --socket PATH WORDS` (one command to a running front-end), `mock-engine` (a stand-in engine for
tests: `--socket`, `--delay-ms` 5, `--prefill-tps` 20000, `--max-context` 1048576, `--mock-version` the newest protocol version
it speaks, by default the front-end's newest, `VERSION_NEWEST` in `frontend/src/protocol.rs`), `mock-node-stats --port P
--rank R`, `tokcheck`, `enccheck [--encoding E]`, `tokenize`, `tokbench`. Every command that tokenises takes `--tokenizer PATH`.

## Deployment settings

`deploy/setup.conf` (`CHECKPOINT`, `CABLING`, `SPARK0` to `SPARK3`, `RING_NET`, `NETWORK`, `GPU_CLOCK`, `EXTRA_LISTEN`,
`BUILD_JOBS`) is described in `deploy/setup.conf.example`. The fleet file starts from `deploy/fleet.conf.example`; its keys are
described in the engine README's [fleet file step](../ds41f-4xgx10-switchless/README.md#how-to-use).

### `~/dsgb10/pico.env` (from `deploy/pico.env.example`)

| Key | Example | What it does |
|---|---|---|
| `ENGINE_ARGS` | the file paths | The engine's arguments on every rank, after the units' `--mode serve --socket ... --disk-tag service`. |
| `MIN_AVAIL_GIB` | 100 | Free memory each Spark needs after the cache drop, or the start stops. |
| `GPU_CLOCK` | 2200 | GPU clock limit set at every start: 2400, 2200, 2000 or 1800. |
| `PORT`, `LAN_ADDR` | 8000 | The front-end listens on loopback and `LAN_ADDR`, both on `PORT`. |
| `HOLD_S` | 900 | The front-end's `--hold-s`. |
| `SSH_WAIT_S` | 600 | How long, in seconds, a start waits for all the workers together to answer ssh before it stops. Unset: 600. |
| `FRONT_ARGS` | tokenizer, node stats, media workers, fan tool | More front-end arguments. |
| `MODEL_SNAPSHOT` | `~/dsgb10/model` | The checkpoint folder; the media worker mounts its `inference/config.json`. |
| `MEDIA_IMAGE` | `pico-media:<12 hex>` | The media worker's image. `setup.sh` tags it with its files' hash. |
| `MEDIA_IDLE_MIB`, `MEDIA_DECODES`, `MEDIA_PIXEL_DECODES`, `MEDIA_FETCHES`, `MEDIA_FETCHES_PER_REQUEST`, `MEDIA_CPUS`, `MEDIA_MAX_SIDE` | 128, 3, 2, 16, 2, 1-4, 8192 | The media worker's limits (defaults in `deploy/pico-media.service`). |
| `GPU_CLOCK_TOOL`, `GPU_CLOCK_STATE` | `~/dsgb10/bin/gpu-clock`, `~/dsgb10/run/gpu-clock-state` | The clock tool and its state file. Without the tool the start helper calls `nvidia-smi -lgc` itself and records nothing. |
| `DGX_FAN_NODES`, `DGX_FAN_CLOCK_TOOL`, `DGX_FAN_CLOCK_STATE` | the other Sparks; the same tool and file | The fan tool's targets and clock settings. |

Each Spark's `~/dsgb10/media.env` holds `MEDIA_HOST` and `MEDIA_ALLOW` (where its worker listens and whom it answers); on ranks
1-3, which have no `pico.env`, also `MEDIA_IMAGE` and `MODEL_SNAPSHOT`.

### `engine/server/service.sh`

| Variable | Default | What it does |
|---|---|---|
| `DSGB10_ENGINE_ARGS` | none | The engine's arguments after `--mode serve --socket ...`. None runs the served configuration. |
| `DSGB10_FRONT_ARGS` | none | More front-end arguments. |
| `DSGB10_KEY_FILE` | `~/dsgb10-data/dev-api-key` | The API key file (mode 600). The start fails without it. |
| `DSGB10_ADDR`, `DSGB10_PORT` | 127.0.0.1, 18893 | The front-end's addresses (never 0.0.0.0) and port. |
| `DSGB10_IMAGE_RESULTS` | on | `0` means no image's rows are stored in the SSD cache or read back from it, nothing is opened or started for them and a start recovers none (rank 0's value is every rank's; a test control; ds41f-4xgx10-switchless/docs/vision.md "Stored image results"). |
| `DSGB10_HOLD_S` | 600 | The front-end's `--hold-s`. |
| `DSGB10_YIELD_IDLE_S` | 600 | Lend the ring to a waiting test job after this long without a request. |
| `MIN_AVAIL_GIB` | 100 | MemAvailable each Spark needs after the cache drop, or the start stops. |
| `DSGB10_BIN`, `DSGB10_FRONT_BIN` | the build's binaries | Copied at start, so a later build does not change a running service. |
| `FLEET` | `fleet/homelab.conf` | The fleet file. |

The script's header lists every setting.
