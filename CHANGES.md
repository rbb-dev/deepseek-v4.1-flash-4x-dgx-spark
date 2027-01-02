# Changes in this repository

This repository builds on [pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) by Pico (Patrick Moorhead), from its
commit `7c123ad`, which builds on [dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu. This file lists what this repository
adds to it. [`CHANGES-pico.md`](CHANGES-pico.md) is pico-dgx-ds4's change list as of `7c123ad`. Its later work, up to `922dddb`,
is ported one change at a time or left out (two further L2 prefetch plans and the `prediction` request field). Ending a reply as soon
as it is complete, its `DSGB10_END_EARLY`, is always on here.

The code is in `ds41f-4xgx10-switchless/`. [`docs/`](docs/README.md) explains how each change works, and the
[README](README.md) has the current speeds and how they are measured.

**The numbers here** are each change's own before and after, on four GB10 Sparks with a 2,200 MHz GPU clock, serving
DeepSeek-V4.1-Flash-1017 or 1214 (the same architecture and size). Two boots of one build differ by up to about 5 %, so smaller
differences are given as equal unless they were read from the engine's own step times. PP is Prompt Processing and TG is Token
Generation, in tokens per second (t/s). "Bit-equal" means identical outputs, log-probabilities included.

Contents: [The memory store](#the-memory-store) · [Context to 4M](#context-to-4m) ·
[The conversation cache](#the-conversation-cache) · [Prompts](#prompts) · [Weights and kernels](#weights-and-kernels) ·
[Shared steps](#shared-steps) · [Drafting](#drafting) · [Images and video](#images-and-video) ·
[The dashboard](#the-dashboard) · [Serving and operating](#serving-and-operating) · [Fixes](#fixes)

## The memory store

[`docs/store.md`](docs/store.md)

**One memory store.** All memory left after the weights and the host's share becomes one store of equal chunks on every Spark. It
holds conversation caches, restart points and image rows. Moving a conversation between a running line and the store copies
nothing, and a fork shares its base's chunks.
- Setting: `--pool-free-gib` (6.3 GiB left to the host on every Spark).
- Measured: 22.77 GiB on every Spark (8,384 chunks), 27.5 million cached positions. TG is equal to fixed memory per line, and outputs are bit-equal.

**Memory lent to the rest of the engine.** The store lends 178 MiB groups to the 2M and 4M windows, the Engram cache, the image
encoder and the large prompt buffers. A loan can change while requests run: chunks in the way are moved, never taken from a running
request. A loan that fails on one Spark is undone on all four.
- Measured: growing the Engram cache on a full store with seven replies running moved up to 291 chunks; every reply ended normally.

**Cache gives way, running requests do not.** Free chunks go first, then the least recently used conversations, then idle lines. A
request reserves its prompt and a stretch of output, not its whole window, and waits when there is no room.
- Setting: `--grow-ahead` (131,072 tokens).

**Parking on the SSD when memory runs out.** When every growing request has been stuck for 2 seconds, the one holding the most memory
moves to the SSD and the others go on. It continues where it stopped once there is room.
- Measured: replies parked in the middle, one of them for 270 s, are bit-equal to the same replies run alone.

**Up to 64 conversations live at once.** A line holds only its window state, 5.8 MiB on every Spark; its cache is in the store, so any
line can grow to the whole context.
- Setting: `--slots` (32; at most 64).

**Memory checked at every start.** The engine counts every other user of memory at its limit, sizes the store from the rest and prints
the account. It refuses to start when one conversation of the full window would not fit.
- Settings: `--front-mib` (840), `--media-mib` (2,048), `--frame-stage-mib` (400).

**The front-end keeps its memory when the engine stops.** Its limit is no longer set below what it holds, which throttled it while the
engine was down.

**The Engram cache, resized while serving.** It uses store memory, and the dashboard changes its size between runs.
- Setting: `--engram-cache-mib` (2,032; also 4,096 and 6,912).
- Measured: a resize takes 1.2 s on an idle engine. PP and TG are equal at every size, and outputs are bit-equal.

**The Engram cache in display memory.** A GB10 sets aside about 2 GiB for a display. With no screen connected, the cache uses it and
costs the store one 178 MiB group.
- Setting: `--engram-vram on` (refused when a screen is connected).

**Token ids kept once, in the engine.** The front-end sends only the new part of a prompt and keeps a small table of where earlier
prompts ended, with no text and no ids. Ids past a cap leave memory and are read back from the SSD cache.
- Setting: front-end `--no-prefix` turns it off.
- Measured: the saved index of 97 conversations of 200K tokens is 10 KB; it was 77.6 MB.

**Bounded host memory.** The Engram token history, the heap and each front-end connection's queue have limits. The front-end's session
table takes 8.7 bytes per token; it was 22.8.

**Store rules that run without a GPU.** The store's logic is one class with host tests. Recordings from the Sparks replay against it on
any machine, and `DSGB10_STORE_CHECK=1` compares the four ranks after every command.

**Unused memory returned sooner.** A line that lets its conversation go gives back the chunks it had mapped but never written. The
dashboard and the log show what holds the store's chunks, by kind.

## Context to 4M

[`docs/engine.md`](docs/engine.md), [How it works](docs/how-it-works.md#context-to-4m)

**Contexts that grow to 4M on their own.** Each request runs in the smallest window that holds it: 1M, 2M or 4M, with the matching YaRN
factor. A conversation that outgrows its window is read again once at the next size and gives the same output as a cold start.
- Settings: `--max-ctx` (4,194,304), `--extend on|off`, and ALLOW 4M CONTEXT on the dashboard.
- Measured, a cold prompt and then the one-user prompts as follow-ups; the files are in
  [`tools/bench/readme-run`](tools/bench/readme-run/exact/longctx.txt):

| Cold prompt | Prompt Processing | TG after it, chat / code |
|---|---|---|
| 1M tokens | 70.0 s (14,282 t/s) | 86.9 / 156.4 t/s |
| 2.05M tokens | 156.5 s (13,100 t/s) | 84.8 / 155.1 t/s |
| 4.15M tokens | 372.5 s (11,142 t/s) | 84.0 / 147.6 t/s |

**Larger windows only when needed.** The 2M and 4M windows are made from store memory when a request first needs them and given back when
memory is short.
- Measured: a 1.57M-token request opened the 2M window in 0.43 s.

**Window sizes share decode steps.** One step holds requests of all three sizes; they used to take turns.
- Setting: `DSGB10_YARN_MIX=0` restores turns.
- Measured: one request of each size together, 82 / 77 / 75 t/s; taking turns, 44 / 45 / 44. Bit-equal.

## The conversation cache

The SSD tier and keeping conversations across a planned stop are pico-dgx-ds4's. [`docs/split.md`](docs/split.md)

**The SSD tier, piece by piece.** Each piece of a conversation is written once, in the background. Evicting a piece that is already on the
SSD needs no write.
- Settings: `--disk-gib` (512), `--keep-days` (3,650). Both can be changed on the dashboard, and a size chosen there is kept over restarts as every other setting is. When updating an installation whose cache was made larger on the dashboard, put that size into `--disk-gib` first, or the start cuts it.
- Measured: 117 MiB of a 60K-token conversation read back in 26 ms, bit-equal.

**A quarter on each SSD, and the split cache.** Each Spark writes its own quarter of every piece. An idle conversation's pieces are marked
free where they lie, so a conversation that returns in time costs nothing. Otherwise the four quarters are read and exchanged.
- Setting: `--kv-split off|tiered|max` (tiered).
- Measured: 64 pieces read back from the four SSDs in 29 ms.

**A full SSD tier says what it drops.** Conversations and cache entries dropped for lack of space are counted, logged at most once a
minute, and shown on the dashboard's SSD CACHE tile.

**Crash checkpoints.** An idle engine saves its idle conversations, so a crash comes back to the last checkpoint.
- Setting: `--ssd-flush-s` (30; the least time between two checkpoints).

**The SSD copy waits for a rest.** New pieces of a conversation are written when nothing computes, when memory gets short, or after 5 minutes at
the latest between two runs of steps. [`docs/split.md`](docs/split.md#how-the-imager-runs)
- Setting: `DSGB10_COPY_AGE_S` (300).

**A change far back is read from just before it.** When a client changes something far back in a long conversation, reading starts 2,560 tokens
before the change instead of at the last restart point. [`docs/engine.md`](docs/engine.md)
- Setting: `DSGB10_RUN_UP=0` turns it off.

**Conversations kept across a planned restart.** This is on in the served settings. A restart, a crash and a new build keep them. The cache
does not look at the weights: after another checkpoint, start once with `--cache-wipe`. A changed abliteration variant file is noticed by
itself, and only the variant conversations are forgotten. A build that raises one of the cache's version numbers drops what that number
covers (for the image encoder, the conversations with images).
- Setting: `--cache-wipe`. `--keep-gib` is accepted and ignored; the cache file is always kept whole.
- Measured: the next turn of a 64K-token conversation after a restart, first token in 0.23 s; 6.55 s cold.

**The front-end is told which conversations the engine drops.** The engine sends a `DROPPED` frame (protocol 9) when it evicts a
conversation while serving, so the front-end no longer tries to continue one that is gone. [`docs/protocol.md`](docs/protocol.md)

**A request sent again gets the same reply.** The last few positions of a repeated prompt take the prefill path, as they did the first
time. Based on pico-dgx-ds4's `a40eeb8` by Pico.
- Setting: `DSGB10_REUSE_EXACT=0` turns it off.
- Measured: bit-equal to the first send; the first token comes 10 to 20 ms later.

**The same prompt sent again reads nothing.** The engine keeps the end of the 256 latest prompts: the last row before the output head and
one position of the attention carry, beside the restart point there. The first token is drawn anew, with the request's own sampling.
[`docs/engine.md`](docs/engine.md#bookmarks-forks-and-growth)
- Measured: bit-equal to the first send, also after the conversation went to the SSD.

**New conversations reuse a shared beginning.** A conversation that branched off another keeps a restart point at the branch. A sub-agent with
the same system prompt and tools starts from there.
- Measured: a 40,000-token prompt sharing 13,500 tokens, beside 4 decoding users: first token in 2.6 s instead of 9.3 s.

**A repeated conversation goes on in its own cache.** A retry or an agent run again continues its own session, not a copy of the first one.

## Prompts

[`docs/interleave.md`](docs/interleave.md), [`docs/ring.md`](docs/ring.md)

**Interleaved prefill.** A long prompt is read in pieces between the decoding users' steps. A short prompt that arrives meanwhile goes
first.
- Settings: `--interleave-gap-ms` (600; the longest a decoding user should wait), `--interleave-share` (10; the share of the time they keep), `--no-interleave`. All can be
  changed on the dashboard.
- Measured: beside a cold 200K-token prompt, one user keeps 79.3 t/s with a longest pause of 0.60 s; without it the user stops for 20.2 s.

**Pieces sized to the gap.** A piece is sized from the decode step time measured at the current number of users, and a prompt's last piece
includes the decoder's replay. A lone prompt that would not fit the gap is read in at least two pieces.
- Setting: `--interleave-whole-rows` (32,768).
- Measured: 27K new tokens beside 4 sessions: the sessions' longest wait 0.66 s instead of 2.43 s.

**Prompts that arrive together share one gap.** They were read back to back, so decoding sessions waited up to 2.95 s for eight prompts of 8K
to 30K tokens. Waiting prompts now share one `--interleave-gap-ms` budget, shortest first.
- Settings: `DSGB10_BURST_GAP` (`1`; `0` is the earlier rule, `2` also holds the new replies for up to `--wait-bound-ms`) and
  `DSGB10_RUN_EDGE` (`3`; `0` is the earlier rule).
- Measured with two or three prompts of 1.4K and 7.3K tokens arriving beside 4 decoding sessions, 44 prompts per run: with `2`, 14 replies
  paused for more than a second (longest 2.24 s); with `1`, none (longest 0.59 s). TG at 4 to 32 users is equal.

**16,384 rows per prefill pass.** Prefill passes of that size use a second set of buffers, made from free store memory and given back first when memory is short.
- Setting: `--prefill-rows-max` (16,384; `0` turns it off).
- Measured: PP 9 to 10 % faster from 28K to 1M tokens, 7.2 % at 4.15M. Bit-equal.

**The attention's arithmetic as in DeepSeek's code.** Its reference code rounds the attention's output to FP8 in front of the output projection
(`inference/model.py`, `act_quant(o, ...)`, added after this engine was begun). Prompts, generation and the drafter now do the same. Prompts also
add up the attention's weights before they are rounded, as generation did. Prompts multiply in FP8 from the rounding on, and half as many bytes are
written. Replies change in their last digits, so the SSD cache starts anew once.
- Measured on four Sparks with SparkModelBench: cold prompts of 8K to 256K tokens 4 to 6 % faster.

**Long prompts' attention split by tokens.** On the encoder's 20 layers each Spark computes a quarter of the tokens with all heads, so the
heads' outputs need no exchange. It takes 1,081 MiB on every Spark. The design and the setting's name are bonellisystems'
(DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark, commit `dcf7804`).
- Settings: `DSGB10_PF_DP=0` turns it off; `DSGB10_PF_DP_ROWS` (1,024: the shortest pass it applies to).
- Measured: 119K tokens, 10,893 to 11,461 t/s; 464K tokens, 10,788 to 11,346. Bit-equal.

**pico-dgx-ds4's balanced reduce-scatter and prefill tuning, switched on.** `DSGB10_RING_RSBAL=1` and `DSGB10_PF_TUNE=hc,small,down`, both by
Pico (`f2bafa4`, `a40eeb8`). The served `DSGB10_PF_TUNE` also has `sf`, below.
- Measured: the tuning makes 16 users 4.0 % faster, and the reduce-scatter of a long prompt 2.3 % shorter.

**Less prompt data sent to the Sparks.** With copy drafting on, rank 0 can send a prompt from where the other Sparks' copy of the
conversation stops. Based on pico-dgx-ds4's `0580fe6` by Pico.
- Setting: `DSGB10_COPY_DELTA=1` (off by default; `2` also checks the result on every rank).

**Timing the prompt exchanges.** `DSGB10_PF_STALL=1` logs how long each prompt waits for the network. Off by default.

**The FFN's exchange under the shared expert.** In a prompt pass of 1,024 rows or more the FFN's all-gather travels on the comm stream
under the gate, the router and the shared expert. Adapted from tu95/tu95-dgx-ds4.1.
- Setting: `DSGB10_PF_OVL_FFN` (`1`; `0` turns it off; every rank).
- Measured: a 117K-token prompt 1.2 % faster. Bit-equal.

**wo_b of a short prompt pass by every rank's own slice.** In a prefill pass of up to 128 rows (a short prompt, the replay of the last
128 positions) each rank can multiply every row by its own slice of wo_b and send the partials, instead of receiving every rank's wo_a
output and reading all four slices. Same partials, same sum order: the bytes are the served form's. Adapted from tu95/tu95-dgx-ds4.1.
- Setting: `DSGB10_PF_WOB_DIST=N` (the most rows of a pass, 1 to 128, every rank; 128 by default, 0 off). Measured on four Sparks: a conversation's turns of 1 to 128 new rows prefill 4.1 ms faster (median of 77 turns, 76 faster), replies equal.

**A launch bound for the decode sparse attention, as a build option.** `attn_kernel` can be compiled with `__launch_bounds__(128, 1)`
(one block an SM is enough), as tu95/tu95-dgx-ds4.1 does. It changes the register budget, never a sum. Build option only, so two builds can
be compared.
- Setting: the CMake option `DSGB10_SPARSE_LB1` (`OFF` by default). Measured on four Sparks: no change in the step's time, so it stays off.

**Scales ahead of each stage.** The dense 8-bit multiplications of a prompt pass loaded every scale from global memory just before they used it, and
waited. The default tile now copies one side's scales into shared memory beside the stage's data and loads the other side's two stages ahead.
It is used only at the sizes where it is faster.
- Setting: `sf` in `DSGB10_PF_TUNE` (in the served settings; `sf=2` uses it at every size).
- Measured on one GPU: the shared expert's first multiplication and the query and key projections 10 to 13 % shorter at 4,096 rows and more, the
  output projection 2 to 4 %. Bit-equal.

**The Engram's multiplication in slabs that fit the cache.** Its weights are six times the size of the GPU's L2 cache, and a prompt pass read them from
memory again for every 128 rows. The same tiles now run in slabs of 1,536 rows, whose activations stay in the cache.
- Setting: part of `sf` in `DSGB10_PF_TUNE`.
- Measured on one GPU: 4,096 rows 23.3 to 7.5 ms, twice in every pass; three times faster from 512 rows up. Bit-equal.

**More Engram reads at once.** A new prompt's first pass waits for its Engram rows from the drive, 2 to 6 % of the time to its first token. 192
reads are kept in flight instead of 128.
- Measured on one drive: 549,000 to 635,000 reads a second.

**DeepSelect.** A long prompt's indexer keeps each row's top 512 without writing the scores: blocks of positions are scored in waves
and dropped once they can no longer reach the top 512. Adapted from tu95/tu95-dgx-ds4.1.
- Setting: `DSGB10_PF_DEEPSELECT` (`1`, from scans of 4,096 positions, about 8K tokens; `0` turns it off).
- Measured: a 1.16M-token prompt 4.0 % faster, one of 29K tokens 1.3 %. Bit-equal.

**The down kernel reads the coded scales.** A prompt pass's expert down kernel reads w2's scales from their 1-bit code.
- Setting: `DSGB10_PF_DOWN_CS` (`1`; `0` turns it off).
- Measured: PP +0.3 % on a 131K-token prompt. Bit-equal.

**Two passes of a prompt at a time.** A piece of 2,624 rows or more runs as two passes through the 20 encoder layers together: while one
calculates, the other's data travels between the Sparks, and the experts' weights are read from memory once for both. The experts' sums are
added in the L2 cache, a band of 512 columns at a time, straight into the network's buffer. The method is ds41-fast's (knapcio, MIT).
- Setting: `two=0` in `DSGB10_PF_TUNE` turns it off.
- Measured: 29K tokens at 13,950 t/s instead of 11,476, 119K at 15,291 instead of 12,118, 251K at 15,409 instead of 12,073 (with the change below). With 5,100 new tokens in a conversation the first token
  comes 8 % sooner than in one pass, with 7,700 14 %. Bit-equal.

**Long prompts' attention with 64 heads in one block.** A row's 64 heads were spread over four blocks that each loaded the same keys. One block
now keeps the keys for all of them.
- Measured on one GPU: 4,096 rows 9.1 to 7.3 ms a layer. Bit-equal.

**A pass receives only what its own rows need.** Every Spark calculates a quarter of a pass's rows, but received the Engram rows of all of them, and
the embedding of every token as often as it occurs. Each now receives its own quarter, a token's embedding once, and both passes' Engram rows in one
exchange that runs while the experts of the layer before calculate.
- Measured (with the two changes below): 119K tokens at 16,790 t/s instead of 16,483, 29K at 15,710 instead of 15,298. The buffer is 104 MB smaller on every
  Spark. Bit-equal.

**Engram rows that repeat are read once.** A row follows from the last four tokens, and in source code 22 to 32 % of a pass's rows repeat (6 % in
prose). Each is now looked up, sent and multiplied once. The three kernels that added the rows to the stream are one, which reads each number once.
- Measured on one GPU: the kernels 4.1 to 2.4 ms a pass. Bit-equal.

**The Engram cache is read by the small cores.** Its rows lie in the display's reserved memory, which one fast core reads at 440 ns a row, against 35 ns
from ordinary memory. Four helper threads on the small cores copy a prompt's rows, and the index is loaded ahead of its use.
- Measured on one Spark: 98,304 cached rows in 4.5 ms instead of 44.3.

**Short prompts.** A pass that runs alone sends its experts' sums in uneven parts, the last one small, because nothing hides its trip. Its inputs are
written straight into place at the other Sparks, and its output projections run in two launches instead of nine.
- Measured: 1,400 to 3,100 new tokens in a conversation, first token 3.3 to 3.8 % sooner. Bit-equal.

**The last layer computes the one row that is read** ([ced.md](ds41f-4xgx10-switchless/docs/ced.md)). Bit-equal.

**Straight into place at the other Sparks.** The inputs of a prompt pass's experts, and the window keys of two passes together, went through a send
and a receive buffer. Each Spark's network card now writes them into the arrays the next kernels read.
- Setting: `DSGB10_PF_PLACED` (`1`; `0` turns it off).
- Measured: cold prompts of 29K to 251K tokens 0.5 to 1.1 % faster, for 173 MB more a Spark. Bit-equal.

**Prompt attention 32 keys at a time.** The kernel weighted its keys in blocks of 64. With 32 the tensor cores' work overlaps better; a row in which that
could change a digit is done again the old way.
- Measured on one GPU: 7.30 to 6.81 ms a layer. Bit-equal.

**Long prompts pause between layers.** Beside decoding sessions a prompt was cut into small pieces, and nearly every expert's weights were read
for each. A prompt with 8,192 rows or more to process now keeps its full passes; the pass stops between two layers, the sessions decode, and it
goes on. The method is ds41-fast's.
- Setting: `DSGB10_PF_SLICE=0` turns it off.
- Measured: a 131K-token document beside 4 decoding sessions is read at 7,952 t/s instead of 4,998, beside 8 sessions at 7,807 instead of 4,501.

**Long prompts beside running replies are read sooner.** The replies keep 10 % of the time, and as many layers go between two of their steps as the longest
wait leaves.
- Settings: `--interleave-share` (10), `--interleave-gap-ms` (600).

**Of two long prompts, the one with less left goes first.** They were read in turns, so both first tokens came late.
- Measured with 4 documents of 100K tokens at once: first tokens after 6.9, 13.6, 20.5 and 28.0 s instead of 9.7, 18.3, 27.8 and 35.3 s.

**A prompt's Engram rows from its arrival on.** A prompt that waits behind another has the rows of its first 32,768 new tokens read from the drive
meanwhile. [`engram.md`](ds41f-4xgx10-switchless/docs/engram.md)
- Setting: `DSGB10_EARLY_ROWS=0` turns it off.

**Requests that start together on the same text read it once.** Agents often start in groups with the same long beginning. The first request reads
it, the others wait for that part and go on from the cache. The idea is ds41-fast's single-flight prefix sharing.
- Measured: 5 requests at once on the same 42K tokens, first tokens after 3.2 to 5.5 s instead of 4.9 to 20.3 s. Every reply is the same as when asked alone.

**A step's Engram rows are read before a prompt's.** A prompt pass asks the drive for tens of thousands of rows. The few hundred of a decode step
no longer wait behind them.

## Weights and kernels

All of these are bit-equal. [`docs/kernel-trims.md`](docs/kernel-trims.md), [`docs/batching.md`](docs/batching.md)

**Less memory for the weights.** Weights load straight into place (0.75 GiB more for the store on every Spark), the embedding table is split four
ways (0.98 GiB), and the rotary tables exist for the 1M window only (saving 0.5 and 1 GiB for the larger ones).

**Index scan split four ways.** Each Spark scans a quarter of a conversation's index keys.
- Setting: `--pscan off|ext|all` (all).
- Measured at 1M tokens: the step is 3 % shorter at 2 rows and equal at 6.

**Prefill MoE kernels.** One warp moves data while four compute, and each weight word is expanded at once.
- Measured: the up kernel 7.2 % shorter at 8,192 rows; the faster expansion adds 0.35 % to PP.

**Decode MoE kernels.** Weights are expanded and handed to the tensor cores with fewer instructions. In steps of 2 to 16 rows, blocks take
tasks from a queue, so one late block no longer delays the step. Steps of 9 to 16 rows use a down kernel with one warp per tile.
- Settings: `DSGB10_MOE_QUEUE=0`, `DSK_DOWN16=0` and `DSK_MOE_UPF=0..2` restore the earlier forms.
- Measured: the queue saves 0.35 to 1.28 ms per step at 9 to 16 rows, the down kernel about 1.1 ms.

**The down kernel's order of work, from 17 rows on.** The shared expert's part is computed first, while the first routed weights arrive, and a
weight unit's raw scale groups are loaded in one batch.
- Settings: `DSK_DOWN_F2=1` and `DSK_DOWN_F3=1` (both in the served settings).
- Measured on four Sparks: steps of 17 to 128 rows 0.1 to 0.5 ms shorter (0.2 %). Bit-equal.

**Second forms of two decode MoE kernels.** The up kernel of steps of 1 to 8 rows and the down kernel of a step of 1 row can run in the
form tu95-dgx-ds4.1 gives them: the scale code comes to the lanes by shuffles from one load a warp, and the down kernel's units go
through two buffers of three steps, which fits more blocks to an SM. Both give the served kernels' bits, byte for byte.
- Settings: `DSGB10_MOE_UP_V2=1` and `DSGB10_MOE_DN_V2=1`, each off by default (docs/options.md). Measured on four Sparks where each acts: within 0.1 ms of the served kernels, so both stay off.

**SMs left free beside the MoE up kernels.** The up kernels of the decode experts can launch their persistent grid short by a few SMs'
worth of blocks, so that the exchanges' copy kernels and the weight prefetch beside them find room. Only where blocks run changes. Adapted from
tu95/tu95-dgx-ds4.1, which leaves one SM free by default; here it is off.
- Setting: `DSGB10_MOE_RSV_SM=N` (off by default; 1 to 8). Measured on four Sparks: no change in the step's time, so it stays off.

**Third forms of the decode MoE kernels at 2 to 16 rows.** Three more kernels from tu95-dgx-ds4.1, each in the served kernel's place only where
the weights carry the scale code, each with the served kernels' bits, byte for byte (the same MMAs on the same operands in the same order, the
same bf16 outputs, the same fold, no float atomics). The down kernel of steps of 2 to 4 rows loads a unit's nine steps as five and four, with
eight warps a block. The up kernel of steps of 9 to 11 rows takes its scale-code words by shuffles, as the second form does at 1 to 8 rows.
At 12 to 16 rows the up and the down kernel run as one persistent launch: the down stage of an expert starts when its up tasks are done, and
the router's union is built once.
- Settings: `DSGB10_MOE_DN54=1`, `DSGB10_MOE_UP_R16B=1` and `DSGB10_MOE_FUSED16=1`, each off by default (docs/options.md). Measured on four
  Sparks where each acts: the down and up kernels within 0.1 ms of the served ones, the fused launch 0.1 to 0.8 ms slower, so all three
  stay off. The fused launch needs every block of its grid resident, so its grid is the SMs less one; it is the only one of the three that
  adds workspace (102 counter words before moe_up's two).

**Weights fetched during exchanges.** Attention keys, matrix-vector weights and the draft pass's weights are requested while the previous
kernel or exchange is still running. The single-row part is based on an experiment in pico-dgx-ds4's docs by Pico.
- Settings: `DSK_AMOE=0` and `DSK_HIDE2=0` turn two of the parts off.
- Measured: decode attention 10 to 27 % shorter on one Spark; a one-user step 0.7 to 0.9 % shorter; 0.13 to 0.15 ms less at 2 and 6 rows.

**The certified head for sampled requests.** pico-dgx-ds4's certified LM head also serves sampled requests without top-k, top-p or
log-probabilities.
- Measured: a one-user step 0.7 % shorter; 43,041 rows checked against the full head with no difference.

**The output head from two 4-bit planes.** The certified head finds the few words that can win with a coarse read of the whole head, then reads those
exactly. The coarse read takes 4 bits a weight instead of 8, and steps of up to 96 rows use it too. After ds41-fast.
- Setting: `DSGB10_CERT4` (on with `DSGB10_CERT`).
- Measured: 1 user 1.3 to 1.9 % faster, 2 to 8 users 0.2 to 1.2 %, more users 0.5 to 1.0 %. Bit-equal.

**The attention's largest weights packed.** Its two largest 8-bit matrices are held a second time, packed without loss to 84 % of their bytes, and the
kernels of steps of up to 8 rows unpack them as they read. After Aldrise's kernel.
- Setting: `DSGB10_PACK8` (`1`; `0` turns it off, 0.74 GB less a Spark).
- Measured: 1 user's steps 3.4 to 5.9 % shorter, steps of 2 to 8 rows by 0.1 to 0.8 ms. Bit-equal.

**Switches for measuring.** `DSGB10_GATE_SEP=1` ends the router gate before the MoE starts in steps of 2 to 4 rows (based on pico-dgx-ds4's
`1fcae63` by Pico). `DSGB10_MIX_SPLIT=0` restores the earlier mix exchange. `DSGB10_L2PF_SKIP=LO-HI` skips the L2 prefetch in steps of those
sizes; the idea is bonellisystems' (commit `8fdcb2b`).

## Shared steps

[`docs/batching.md`](docs/batching.md)

**The same reply alone and beside others.** A step shared by several requests added values in another order than a small one, so a greedy or
seeded reply could depend on who else was decoding. Each row now computes exactly what it computes alone, at no cost in speed. Based on
pico-dgx-ds4's `0580fe6` by Pico.
- Settings: `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_WIDE_EXACT_SH=1`, `DSGB10_WIDE_EXACT_RS=1`,
  `DSK_MOE_DOWN=1` (all served; `0` turns each off), `DSGB10_DOWN_NCH` (4) and `DSK_MOE_UPF` (3).
- Measured: 16 sessions alone and together, three repeats, every log-probability equal. A 64-row step takes 145 ms; the plain kernels take
  148.5 ms.

**Up to 32 sessions and 128 rows per step.** Every decoding user fits in one step.
- Settings: `DSGB10_WIDE` (128), `DSK_WIDE_ROWS` (build limit, 128), `DSK_DOWN128` (7). The four ranks compare them at the start.
- Measured: 32 users, 378.1 to 443.7 t/s with 96 rows; with 128 rows, code gets 6 to 8 % more.

**Wide steps.** The shared expert runs beside the router, the all-reduce sends less, and the head normalises each row once. Based on
pico-dgx-ds4's `a40eeb8` and `f2bafa4` by Pico.
- Settings: `DSGB10_WIDE_SH`, `DSGB10_WIDE_AR`, `DSGB10_HEADG`.
- Measured: 16 users 6.0 % faster, 32 users 4.9 %.

**An arriving request ends the run at once.** The step queued behind the one in progress gives way, so the new prompt is read sooner. No step runs behind
the last token of a reply either. [`docs/batching.md`](docs/batching.md#a-request-that-arrives-while-others-decode)

**Turns with a bound.** When more requests decode than a step holds, the one waiting longest goes first and no one waits past the bound.
- Setting: `--wait-bound-ms` (2,000; `0` turns it off).
- Measured: 24 users, 322 to 357 t/s, and the longest pause 5.73 to 2.16 s.

**Measured step prices.** The choice between narrow and wide steps uses measured step times.
- Settings: `DSGB10_WIDE_S=3`, `DSGB10_WIDE_COST=15.5,3.33,57,1.1`, `--spec-cost 16.06,2.77,2.73`.
- Measured: 4 / 5 / 6 users 7.0 / 16.8 / 4.4 % faster.

**The speed profile, a faster mode switched while serving.** pico-dgx-ds4's batch-aware MoE re-route (`DSGB10_OEA`) can be turned on and off with the
dashboard's SPEED PROFILE switch. Replies then depend on who shares the step. Off by default.
- Measured: code at 16 users 438.8 to 511.1 t/s, at 32 users 539.3 to 623.6.

**The experts' two kernels hand over expert by expert.** The second kernel waited for the end of the first and made its own list of the experts in
the step. It now starts on an expert as soon as the first kernel is done with it, reads that kernel's list, and the first kernel's blocks share
the routing. The hand-over is ds41-fast's idea.
- Setting: `DSGB10_MOE_HAND=0` turns it off.

**A row's attention in one block.** From 9 rows on, one block of the kernel computes a row's whole sparse attention; it was cut into blocks whose
partial sums went through memory.
- Setting: `DSGB10_ATTN_ROW` (9; `0`: never).
- Measured on one GPU: 48 rows 132 to 57 us a layer, 128 rows 493 to 167 us.

**Weights fetched ahead by the step's size.** Steps of 9 rows and more also fetch the query projection, and up to 16 rows the shared expert's first
matrices, while an exchange leaves the memory idle. Naming the shared expert's matrices in the plan is from pico-dgx-ds4's `a40eeb8`.
Steps of 9 to 32 rows ask for 64 KB at a time.

**Sums over the network in two rounds.** From 8 rows on, the experts' partial sums travel in quarters and come back added up, in the kernel that also
applies them; from 16 to 32 rows the attention's too.
- Setting: `DSGB10_ROUNDS2` (`8,16,32`).
- Measured back to back: 16 rows 60 to 42 us, 40 rows 132 to 73 us.

**The compressed entries first.** In the four layers with an index of their own, the scan needs the step's new entries. They are now written before
the window's rows and in one call, and the tables they need are fetched ahead.

- Measured together, on recorded replies continued by the engine: 8 chat users 191.3 to 208.2 t/s, 8 code users 313.5 to 331.4, 4 chat users 147.0 to 154.4, 16 mixed 262.9 to 282.8. Every token is the same as before.

## Drafting

The model checks every drafted token before it counts, so the output is the model's own. [`docs/batching.md`](docs/batching.md)

**Copy drafting.** When a conversation's last 8 tokens appeared earlier in it, the tokens that followed are offered as drafts. How many are
checked is learned from which were accepted. The index covers the latest 2M tokens of a conversation of any length.
- Settings: `DSGB10_COPY=1`; `DSGB10_COPY_ADAPT=0` turns the learning off.

**Long copy steps.** A request that decodes alone checks 31, 63 or 127 copied tokens in one step while its reply repeats earlier text. Based on
pico-dgx-ds4's `0580fe6` by Pico.
- Settings: `DSGB10_COPY_ROWS` (128; `8` turns long steps off), `DSGB10_COPY_ENTER`.
- Measured: with up to 63, rewriting 1K, 4K and 8K-token passages takes 47, 41 and 37 % less time. With up to 127, one user whose code is written out
  again goes from 491.7 to 601.9 t/s. Bit-equal.
- A request that arrives during a long copy pauses it at the end of the steps already launched, and all their tokens are kept. Cut inside a step, the
  reply went on from an overwritten carry of the compressor and its log-probabilities differed from its run alone. Found through
  aidendle94/deep-pico, which drains a paused run too.

**Drafting for several users.** In shared steps, pico-dgx-ds4's confidence network ranks the drafts by expected accepted tokens per
millisecond.
- Settings: `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, `DSGB10_DRAFT1=4` (one draft pass for steps of 4 or more sessions).

**Up to 7 drafts for one user.** The draft module is trained for 5; it runs longer only after a step that accepted at least 4. Based on
pico-dgx-ds4's `a40eeb8` by Pico.
- Settings: `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=4`, `DSGB10_CF_TAIL`.
- Measured: code at one user 3.7 % faster, chat equal.

**A prompt's Engram rows, spread over the table.** The first pass of a cold prompt waits for some 98,000 reads. They now start at once instead of
after all lookups, and go out in an order that keeps the reads in flight spread over the whole table.
- Measured: the rows of 16,384 cold positions in 234 to 236 ms, before 245 to 254; cold prompts of 8.5K tokens 4 % faster, of 29K 3 to 6 %, of 119K 2 %. Bit-equal.

**Longer copies in shared steps.** A request that repeats text it holds could check 63 copied tokens a step alone, but only 7 beside others. Up to two
such requests of a shared step now take 15 each, and give way first when rows are short.
- Setting: `DSGB10_COPY_SHARE` (`1`; `0`: at most 7).
- Measured: 4 users who rewrite their text at once, 325.0 to 415.2 t/s; one beside 3 chat users, 163.0 to 172.6 in all; others equal. Bit-equal.

**Record drafts.** In tables, lists and JSON the last records tell how the next one goes on; up to eight such drafts follow the
drafter's own ([batching.md](docs/batching.md#record-drafts)). The idea: SmallTide and Cohorra's ds41-fast.
- Settings: `DSGB10_PATTERN` (`1`).

**Tables written ahead.** When a reply turns data that stands in the prompt, a tool result or its own reasoning into records, the front-end writes the
records still to come, and the engine checks them in long steps. The reply is the same with and without them.
[`docs/protocol.md`](docs/protocol.md#a-table-written-ahead)

**Seven drafts for up to eight users.** A shared draft pass over up to eight sessions also makes seven drafts instead of five while the last two pay for
their time, and one over 4 to 16 sessions makes three while the fourth and fifth do not. Choosing the length by what drafts brought lately is
ds41-fast's idea.
- Settings: `DSGB10_DRAFT_LONG`, `DSGB10_DRAFT_SHORT` (`0` turns either off).
- Measured: 2 code users 204.6 to 211.6 t/s, 4 code users 250.8 to 259.8, 8 code users 331.4 to 345.1; chat is equal.

**Dynamic Drafting: the engine sets the number of drafts by what it sees.** Which drafts a step of several users checks depended on a list of step times measured
once on one machine. The engine now tries neighbouring step sizes while serving, learns what they cost, and learns from every checked draft how often drafts of a
given confidence hold. [`docs/batching.md`](docs/batching.md#dynamic-drafting)
- Settings: `DSGB10_STEP_LEARN` (on), `DSGB10_TRUST` (`3`: shared steps and a request alone); `0` turns either off. No reply changes.

**A reply does not depend on the conversation before it.** Every prompt with thinking begins with the same 28 tokens. When another conversation with a prompt
of fewer than 128 tokens had left them in the cache, a prompt of 128 to 155 tokens went on from that conversation's state and could get other words than alone. Such a prompt now
reads its last 128 tokens as it does alone.

**The shared draft pass waits less.** Its exchanges go in quarters, a row's attention runs in one block, its weights are fetched ahead, and the
sessions hand their accepted rows over in one packed call (after ajclark's `accept_wide`).
- Settings: `DSGB10_ACCEPT_ALL` (`1`), `DSGB10_DRAFT_PF`.

**Drafts chosen with the sampler's noise.** For sampled requests without a seed: more of the drafts hold. The replies' distribution is the same.
- Settings: `DSGB10_GSAMPLE` (`1`), `DSGB10_GCOUPLE` (`0.8`); `0` turns either off.
- Measured, prose at temperature 1 with thinking: 1 user 90.5 to 98.0 t/s, 2 users 126.6 to 131.9, 4 users 179.1 to 187.6, 8 users 240.8 to 256.2, 16 users 307.7 to 317.8.

**Batch draft passes read less.** A draft pass of several sessions reads the 4-bit head once for all of them. The kernels are bonellisystems' (shan-krish/pico-dgx-ds4, `ae83a334`, `7ab9b68`).
- Settings: `DSGB10_DRAFT_HEAD4_BATCH` (160; `0` turns it off); `DSGB10_DRAFT_FP4`
  (off: 4-bit copies of the drafter's dense weights).
- Measured: TG +0.3 to +1.0 % at 16 to 32 users. Only drafts change.

## Images and video

[`docs/vision.md`](docs/vision.md), [`docs/media.md`](docs/media.md)

**Transparent images and 16-bit grey.** Transparent parts are laid on a near-white ground (`#FDFDFD`) and 16-bit grey is divided by 257, as DeepSeek's
`deepseek-recipe-image` does. Before, transparent parts showed the colour stored under them, often black, so that black writing vanished, and
16-bit grey came out nearly white. All other images are unchanged.

**The image encoder inside the engine, split four ways.** Each Spark holds a quarter of the vision tower and encodes its share of every
image. pico-dgx-ds4's separate encoder container, its program and its options (`--vision`, `--vision-addr`, and the engine's `--encoder-mib`, `--encoder-now-mib`) are gone; a start
without `--vision-weights` no longer sets 1,260 MiB aside for it.
- Setting: `--vision-weights` (made by `dsw_convert --vision`).

| With 8 users decoding | Separate encoder | Inside the engine |
|---|---|---|
| One image, first token | 0.737 s | 0.443 s |
| 32 video frames, first token | 12.56 s | 10.20 s |
| Users' longest pause during the 32 frames | 2.01 s | 0.58 s |
| Users' longest pause during one image | 0.33 s | 0.51 s |

**A faster image encoder.** Its kernels do less work per image, its exchanges overlap with compute, and beside decoding it uses the whole GPU
at a lower priority than the users' steps.
- Measured: a 1024x1024 image 148 to 102 ms; 600 images beside decoding users 105 to 63 s. Bit-equal.

**Images decoded by a media worker.** A small worker without a model or a GPU fetches and decodes images and clips. The front-end sends the
pixels to the engine, which checks them.
- Settings: front-end `--media-addr`, engine `--media-mib` (2,048), worker `--linger-bytes` and `--linger-s`.

**Image conversations reuse their cache.** Images are matched by content and position, so a later turn processes only its new tokens.
- Measured: the second turn answered in 0.25 s, the first in 1.40 s.

**Encoded images are kept on the SSD.** An image seen before, in any conversation and after a restart, is read back from the SSD cache
instead of being encoded again.
- Setting: `DSGB10_IMAGE_RESULTS=0` turns it off.

**Worker memory matched to what decoding takes.** A WebP reserves 16 bytes per pixel and twice its file size, because Pillow keeps two canvases
and two copies of the file. A one-image request reserves for one image. Two large images that do not fit together are checked in turn.

**One bad image no longer stops every media worker.** An image that crashed its worker was retried on all the others. It is now tried on one
more worker, then refused with a 400 for 10 minutes. Other images that were on the same worker are retried separately.

**Early error replies reach the client.** A 413, or a media call refused early, could be lost because the connection was reset while the client
was still sending. Both ends now read the rest first, up to 64 MiB or 5 s.

**Encoding no longer delays other requests' ends.**
- Measured: copies at a request's end that took over 20 ms, 12 of 384 before and 0 of 274 after.

**A prompt with images is read in parts.** Beside running replies it pauses between layers as a text prompt does.
[`docs/interleave.md`](docs/interleave.md)

**An image sent again is checked once.** A conversation sends its images with every turn; an unchanged one makes no second call to the media worker.
[`vision.md`](ds41f-4xgx10-switchless/docs/vision.md)

**Image prompts are read side by side.** A prompt with images waited until every image prompt before it had been read. It is now scheduled
as a text prompt of its length is, and a later turn that brings no new image is a text turn. The encoding itself still comes first.
- Measured beside 4 decoding users: a prompt of 6,000 tokens with 8 images that arrives 1 s after one of 60,000 with 200: first token 25.0 s
  before and 5.1 s after; 1.1 s for the same prompts in text, which need no encoding. First tokens and their log-probabilities are bit-equal to the prompts read alone.
- Measured: a later turn of an image conversation has its first token after 1.07 s, as a text turn of its length has, and costs the decoding
  users 501 tokens, a text turn 488.

**An image by URL is asked of its origin again each turn.** The front-end remembers what the origin said and the plan it made, and the media
worker asks with If-None-Match and If-Modified-Since: a 304, or the same bytes, reuses the plan with no download, no decode and no new look;
other bytes are read as new; an origin that cannot give the file (out of reach, or a 500, 502, 503, 504) gives the stored plan unless its
Cache-Control forbids stale; 404, 410 and the other client errors are the errors they were; no-store, private and Vary: * keep nothing.
A conversation whose URL has since gone no longer fails while the origin is only out of reach. The origin has 5 s to answer.
- Measured with three images by URL, one of them from a slow origin: a later turn takes 0.5 to 1.1 s; one took 20 s before. An origin that
  does not answer the re-check costs its 5 s once in 30 s (by design, not measured).

## The dashboard

`/dashboard` on the front-end. [`docs/dashboard.md`](docs/dashboard.md)

**A live status page.** Decode and prefill speeds, ten tiles, charts, one row per request with its progress, and one row per Spark with
memory, temperatures, SSD wear, links and fans. Many settings can be changed from it. It has a light and a dark look, and loads nothing from
other sites.

**Tokens in, tokens out, longest pause.** TOKENS IN shows the prompt tokens and the share that was cached, TOKENS OUT the generated tokens and
the requests. LONGEST PAUSE shows the longest time between two tokens of one reply in the last 15 minutes.

**Settings kept over restarts.** What is chosen on the dashboard stays chosen after a restart. BACK TO INSTALLATION VALUES gives it up.
[`docs/dashboard.md`](docs/dashboard.md#settings-kept-over-restarts)

**Sign-in.** Every data route needs the front-end's API key.

**Smoother charts, and a prefill speed that counts.** PREFILL counts the time in which prompts are read, once for passes that overlap, and the charts'
points are spread over the time the work took.

**COOLING AND CLOCK.** One fan profile and one GPU clock limit for all Sparks. It needs the external tool `dgx-fan-fleet`
(`--fan-tool`).

**A warning for a degraded PCIe link.** A network link running with fewer lanes or a lower speed than it supports shows a red banner. One link
at x1 instead of x4 cost 16 users about 8 % of TG without any error.

## Serving and operating

**DeepSeek-V4.1-Flash-1214.** The served checkpoint is 1214, with mrfakename's abliteration for it, and prompts are encoded as its reference
encoder does. The 1017 model names are still accepted. The architecture is unchanged, but every per-rank file is cut again from the new
weights: [setup.md, 5.8](docs/setup.md#5-the-files-each-spark-needs), [ablit.md](docs/ablit.md).
- `setup.sh` stops at files cut from another checkpoint instead of reusing them.
- Disk space for the cut (550 GiB on rank 0, 150 GiB on the others) is required only on Sparks that need new files; an upgrade that keeps
  them needs 20 GiB.

**Anthropic's Messages API and OpenAI's Responses API.** `/v1/messages`, `/v1/messages/count_tokens` and `/v1/responses` beside
`/v1/chat/completions`. DeepSeek's deepseek-recipe (MIT) converts the requests and writes the replies' events.
[Configuration](docs/configuration.md#the-front-end)

**Parallel tool calls.** A reply can hold several tool calls, and a request can return their results in consecutive messages, on all three
routes. `parallel_tool_calls: false` and `disable_parallel_tool_use: true` limit a reply to one call.

**Tool calls streamed as they are written.** The call's name is sent as soon as it is known, then its arguments in fragments. A call that is cut
off ends with `finish_reason: length`, so clients do not run it. The design is from
[zhuacloud/pico-dgx-ds4](https://github.com/zhuacloud/pico-dgx-ds4).

**Sampling.** The temperature is the request's, with thinking on too. top_p follows DeepSeek's rules: at least 0.95 with thinking on, 1.0 with thinking off.
Values out of range are refused with a 400.
[DeepSeek's thinking mode guide](https://api-docs.deepseek.com/guides/thinking_mode), [Configuration](docs/configuration.md#the-front-end)
- Settings: `--temperature`, `--top-p` (1.0).

**Log-probabilities.** `/v1/chat/completions` and `/v1/responses` return log-probabilities when a request asks for them. The values are
the model's own, at temperature 1, whatever temperature the request names. [Configuration](docs/configuration.md#the-front-end)

**Loop Repair.** When the reasoning falls into a repetition loop, the engine ends the reasoning and writes the answer instead of ending the reply.
The idea is xCreate's (Inferencer's "Thinking Detection"). [API](docs/api.md#loop-repair)
- Setting: front-end `--loop-repair on|off` (on), also on the dashboard.
- Measured: 100 of 100 replies that had looped were answered at the first attempt; letting them go on, 35.

**Continuing a reply's reasoning.** On `/v1/chat/completions`, a last assistant message with `"prefix": true` and only `reasoning_content` is
continued, as in DeepSeek's prefix completion. `"close_reasoning": true` ends the reasoning and returns the answer.

**Runtime abliteration as a second model name.** `NAME-ablit` is served beside `NAME` from the same weights. The edit, by mrfakename, is applied
only to requests that ask for it, and both names share steps. [`docs/ablit.md`](docs/ablit.md)
- Settings: engine `--ablit FILE`; front-end `--no-ablit-alias` serves the plain name only.
- Measured: the plain name's outputs are unchanged, and the speed is the same.

**Several abliteration variants, built at setup.** Up to four variants are served side by side, each as its own name: `NAME-ablit`
(mrfakename's edit) and `NAME-derisked` (the second version of Blackfrost AI's DERISKED model, one output direction and one input vector on
`wo_b` of layers 14 to 37, read from its weights: [`deploy/ablit/`](deploy/ablit/README.md)). Both edits are files of this repository. `deploy/ablit.conf` pins each source by
sha256, and setup builds the files and checks their sha256. A name whose variant the engine did not load is
refused as a model this server does not have (404; 503 only while no engine is connected) and is not listed in /v1/models, and the
engine refuses a variant it did not load: neither ever runs as the stock model. The four ranks refuse to start when their variant files
differ. The
dashboard's SERVED AS tile lists every variant by its slot, `1: ablit  2: derisked`, marking one the engine did not load. A variant file can also
remove its direction from each layer's whole expert output, routed and shared experts summed (format v2 bit 2), the
form edits such as SEAL's less-thinking direction are made in; `make_ablit.py --direction` writes such a file from one direction
(an edit that also changes the embeddings or Engram's value rows is reproduced only in wo_b's and the experts' outputs). The
multi-variant engine and its file format are by Christopher A. Williamson
([PR #4](https://github.com/rbb-dev/deepseek-v4.1-flash-4x-dgx-spark/pull/4) of this repository). [`docs/ablit.md`](docs/ablit.md)
- Settings: engine `--ablit FILE` once per variant; front-end `--ablit-alias SUFFIX` in the same order.
- Measured: the stock outputs are bit-equal with one or two variants loaded, beside variant requests in the same steps, and stock
  decode is within the noise (16 streams 114.2 against 111.5 ms a step, 32 streams 158.1 against 159.2).
- A changed set of variants (a file replaced, one added or removed, another order) makes the front end forget the variant
  conversations made under the old set; the stock model's stay ([ablit.md](docs/ablit.md#when-a-variant-changes)).

**Requests that wait say why.** The log and the dashboard name what a request waits for, and for how long. No wait has a time limit.

**The served settings are the defaults.** The engine and the front-end started without settings run the measured configuration.
`deploy/pico.env.example` holds only one machine's files and addresses. `--served` gives the test modes the same settings.

**A served installation in `deploy/`.** A settings file, systemd units, and `pico-ctl.sh`, which checks free memory and sets the GPU clock limit
before a start. The front-end waits for its network addresses at boot. [`docs/setup.md`](docs/setup.md),
[`docs/operations.md`](docs/operations.md)

**A faster build.** Setup builds on every core and only the programs an installation uses.
- Setting: `BUILD_JOBS` in `deploy/setup.conf`.

**A bad setting stops the start with a message.** A bad argument, setting or file, or one that differs between the Sparks, made the engine abort
and restart in a loop. It now prints the reason and exits 78, which `pico-engine.service` does not restart.

**Less heat from the threads that wait.** Three threads of every engine read a word in a loop until it changes: the ring's proxy, the Engram
reader and the wait for a step. With `DSGB10_SPIN_NAP=1` each stops its core's clock until the word changes (WFET, at most 50 µs at a time).
- Setting: `DSGB10_SPIN_NAP` (`1` in the served settings; it needs a CPU with WFET, as the GB10's cores are).
- Measured over the README's decode tests, 50 minutes without it and 39 with it: the median of each Spark's hottest zone falls from 85 to 93 °C
  to 67 to 71 °C. The step time and TG are equal, and so are the replies.

**A quiet log.** One line per request, plus errors and rare events, and one line saying who ended each reply.
- Settings: `DSGB10_LOG_DETAIL=1` for the details; the build option `DSGB10_DEV` for pico-dgx-ds4's measurement tools.

**The network setup.** The switch's configuration (RoCE with flow control on one priority) and each Spark's. [`NETWORK.md`](NETWORK.md)
- Measured: three Sparks sending to one at line rate, no drops and no retransmissions.

**Repeatable benchmarks.** `tools/bench/bench.py` sends the same prompts for the same `BENCH_SEED` and measures TG only while every user is
generating. `BENCH_LONG=1` asks for longer replies, and `BENCH_DUMP=FILE` records each reply's hash.

**The weights stand on whole memory.** The start drops the page cache, compacts the free memory and holds spare memory while the weights are read (the idea:
evanwtf's local-llm).
- Settings: `DSGB10_SIEVE=0` turns the last part off. The compaction needs one more sudo line ([setup.md](docs/setup.md)).

**No background compaction beside the engine.** `vm.compaction_proactiveness` is 0 on every Spark while the engine runs, and its own value comes back afterwards
([operations.md](docs/operations.md#background-compaction)).

## Fixes

Fixes to code this repository builds on.

| Problem | Now |
|---|---|
| `bench/multistream.py` sent identical greedy copies of each text: arriving together they decoded in lockstep as identical rows that read the same experts, and measured about a third less work a step than as many distinct users (96 rows: 141 against 200 ms on 1214) | Each stream's text is its own; `--copies` sends them identical as before |
| The engine stopped when an image request took memory during a long prompt | Both are answered |
| A short reply in a shared step was returned only when the long ones ended (12.1 s) | It ends at once (0.35 s) |
| A queued or non-streaming request ran to its end after its client had left | It ends at once |
| A prompt cancelled between pieces could give another conversation a wrong output | Look-ahead is used only by its own conversation |
| A full store dropped restart points, so agents started again from nothing | Every restart point is kept |
| Cancelling a request on a high line could pause the whole batch | It affects only its own request |
| A `NAME-ablit` request ran without the edit when it shared steps with another drafting session | It gets the edit in every step |
| Sampling without top-k and top-p picked an arbitrary token in about 0.8 % of places, because the noise could round to 1.0. Found by ofan ([PR #3](https://github.com/Picom-code/pico-dgx-ds4/pull/3), whose fix is used) and ajclark ([PR #40](https://github.com/Picom-code/pico-dgx-ds4/pull/40)) | The noise stays below 1; all other values are unchanged |
| A rank refused to start when the kernel numbered its RoCE v2 entry differently. Found by SvangenStudios ([PR #10](https://github.com/Picom-code/pico-dgx-ds4/pull/10)) | The entry is found by its address |
| A conversation could be released while a fork still needed it, and the fork read its whole prompt again. Found by sayyidfareed ([PR #29](https://github.com/Picom-code/pico-dgx-ds4/pull/29)) | It is kept until the fork's request ends |
| A repeated prompt of even length was read again from the start | It restarts at most 128 positions before its end |
| After a planned restart, an image conversation was reused only up to its first image | It is reused past its images |
| A turn whose conversation the engine had lost was read cold, though another conversation held most of it | It continues from the other one |
| Of two settings sent at once, the first was lost | Both are applied |
| The encoder's work areas (534 MiB on each Spark) stayed taken until the reply of every request that had images ended, and while one was parked on the SSD (13.5 s for an encode of under 1 s) | They go back to the store when the last image of every request is encoded, and are taken again only for a read that encodes again |
| Requests the engine can never run were answered 500, which clients retry | 400 on every route, and 503 with `Retry-After` while the engine stops ([protocol.md](docs/protocol.md#a-request-the-engine-will-not-run)) |
| A fork from an older end bookmark restored the wrong state. Found by ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | It restores that bookmark's state, bit-equal |
| An Engram read could wait forever when io_uring returned EAGAIN or EBUSY. Found by ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | Entries left in the ring are submitted again |
| In relay mode, a proxy could read a size before it had arrived. Found by Rikka-Sei ([`df76db3`](https://github.com/Picom-code/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) | It waits for a check word written after the size |
| A temperature near zero gave arbitrary tokens and NaN log-probabilities. Found by Rikka-Sei ([`df76db3`](https://github.com/Picom-code/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) and ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | Temperatures above 0 sample at 1e-5 or more, as in [DeepSeek's reference sampler](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py) |
| A row without a finite logit sent a meaningless token. Found by Rikka-Sei ([`df76db3`](https://github.com/Picom-code/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) and ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | The request ends with an error |
| One infinite or NaN value in image rows spoiled the rest of the conversation | The request is refused with a 400 |
