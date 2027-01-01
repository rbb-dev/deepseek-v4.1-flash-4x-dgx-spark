# How it works

The design of the engine: memory, long contexts, caching, images, long prompts, batching, drafting and exact replies. Speeds are in
[Benchmarks](benchmarks.md).

| Term | Meaning |
|:--|:--|
| Line | One session slot (`--slots`). It holds a conversation's state on the GPU between turns. |
| Store | The memory the engine takes at start for conversations: one pool of equal chunks. |
| Chunk | 2.78 MiB of the store. The engine's log calls chunks `numbers`. |
| PP, TG | Prompt Processing (prefill) and Token Generation (decode). |

## The memory store

The CPU and the GPU of a GB10 share one memory. The engine takes everything that is not weights into one store: equal chunks of 2.78 MiB,
created once at start, the same number on every Spark.

- **Contents.** The compressed KV and index keys of every conversation, restart points, and the image rows of running requests. Groups of
  64 chunks (178 MiB) are lent to the larger context windows, the Engram row cache, the image encoder and the second set of prefill buffers.
- **Size.** At start each Spark reads its free memory and subtracts `--pool-free-gib` and the cap of every component outside the store. The
  Spark with the least memory decides the size for all four. The start prints the table, and refuses when the store cannot hold one
  conversation of the full window.
- **No fragmentation.** All chunks have the same size, so any free chunk serves any request. No memory is allocated while serving.
- **Same on every rank.** Rank 0 decides each change and the other ranks apply it in the same order.
- **Shared beginnings.** A conversation that starts from another one shares its chunks and copies only the one where they part.

Reference: [store.md](store.md), [engine.md](engine.md#sessions-and-the-store).

## Requests that wait for memory

- A running request never loses memory. A request that needs memory only running requests hold waits, and the dashboard shows WAITING with
  the reason. Waiting has no time limit.
- Cached conversations give way first, least recently used first. One that is already on the SSDs frees its chunks at once.
- A request reserves its prompt and `--grow-ahead` (131,072) positions of output, and extends the reservation when it gets there.
- When every request waits to grow and nothing can be freed for 2 seconds, the engine moves the largest waiting one to the SSDs. It comes
  back when there is room, and its output is unchanged.
- An image request can lend the room for prompt it has not read yet to a request that waits.
- When a client disconnects, its request ends.

## Context to 4M

The model uses YaRN rotary scaling. A cache is valid for one scaling factor only.

| Window | Factor |
|:--|--:|
| 1,048,576 | 16 |
| 2,097,152 | 32 |
| 4,194,304 | 64 |

- A request runs in the smallest window that holds it. Requests in different windows share the same decoding steps.
- A conversation that outgrows its window is processed again from the start in the next one, also in the middle of a reply. The result equals
  a cold start.
- The 2M and 4M windows are created when a request first needs them, from memory the store lends, and given back when something else needs it.
- `--extend off`, or ALLOW 4M CONTEXT on the dashboard, limits requests to 1M.

Reference: [engine.md](engine.md#context-past-1m-a-yarn-factor-per-request).

## The SSD tier and crash recovery

Each Spark writes a quarter of every conversation to a file on its own NVMe drive. The file is at most `--disk-gib` and leaves 32 GiB of the
drive free when it is made or grows.

- **Writing** happens when nothing computes, when memory gets short, or after 5 minutes at the latest, never between two decoding steps. Every block has a checksum.
- **Eviction.** A conversation nobody is using, and that is on the SSDs, can be overwritten in memory. If nothing has overwritten it, it returns
  without a read. Otherwise all four Sparks read their quarters at once.
- **Restarts.** A planned stop writes every conversation. After a restart, a crash or an upgrade the engine finds them again. After a crash
  up to 5 minutes of new text are read again.
- **What removes conversations:** a full file (oldest first), `--keep-days` (ten years), `--cache-wipe`, and an upgrade that changes the cache
  format.
- **Another checkpoint:** start once with `--cache-wipe`. The engine does not notice that the weights have changed.

Reference: [split.md](split.md), [engine.md](engine.md#the-disk-tier-piece-by-piece).

## Images and video

```
client --image_url / base64 / file_data / video_url--> dsfront --lease (kStage)--> engine rank 0 --> ranks 1-3
dsfront <--grant (kStaged)-- engine          media worker (every Spark, container, no model, no GPU)
engine --asks each image as its Prompt Processing nears it--> dsfront --> media worker --pixels--> engine
engine: encoder beside the decoders (every SM, lowest priority) --> rows, a quarter in each Spark's store
```

- **The media worker** decodes images and video in a container of its own, without a GPU.
- **The encoder** runs in the engine, split over the four Sparks, at the lowest GPU priority. Decoding never waits for it.
- **Memory** for images is lent from the store before the request is read, and returned when it ends. The encoder's work area (472 MiB per
  Spark) exists only while images are encoded.
- **Images are read one by one** as the prompt reaches them. One that does not arrive within `--pull-timeout-s` (120) ends the request with an error.
- **Later turns** with the same images process only the new text.
- **Requirements.** Images need `--vision-weights` on the engine and `--media-addr` on the front-end. The start refuses settings that do not work with
  images: no `--leases` or memory helper, `--kv-split off` or `max`, `--exact`, or `DSGB10_WIDE` other than 128.

Reference: [vision.md](vision.md), [media.md](media.md), [protocol.md](protocol.md).

## Long prompts

**Alongside other users.** A long prompt is processed in passes that pause, so the other requests keep generating.

- A text prompt runs in passes of up to 32,768 rows. A pass stops between two of the model's layers, the other requests
  take a step, and the pass continues. A short prompt is one pass, in a few parts.
- Prompts with images, and long ones while the second set of buffers is not there, run in pieces. A piece and one decoding step fit into
  `--interleave-gap-ms` (600).
- `--interleave-share` (10) is the share of the time, in percent, that the generating requests keep.
- At most two long prompts run at once. A prompt of up to `--interleave-push-rows` (131,072) does not wait behind a longer one.
- The switch, the share, the gap and both row limits can be changed on the dashboard.

**Two passes at a time.** While one pass computes, the data of the other travels between the Sparks, and both read the experts' weights once.

**16,384 rows per pass.** A second set of buffers, about 4 GiB per Spark lent by the store, doubles the size of a pass. It is given back when a
request would otherwise wait for memory.

Neither changes the output. Reference: [interleave.md](interleave.md).

## Batching and drafting

**Batching.** A step holds up to 32 sessions and 128 rows: one row for each session and one for each draft it checks. No request waits longer than
`--wait-bound-ms` (2,000) for its next token while others decode.

**Drafting.** The engine guesses several tokens and checks them in one step.

- **Draft heads.** The model's own DSpark drafter, up to 7 drafts in a step. A small network estimates how likely each draft is to be accepted.
- **Copy drafting.** When the last 8 tokens already occur in the conversation, the tokens that followed them are used as drafts: up to 7, and up to
  127 for a single request that keeps matching.
- **Dynamic Drafting.** The engine measures how long its steps take and how often drafts are accepted, and chooses the number of drafts from that.
- **Several users.** The drafts with the most expected tokens per millisecond go first.

Every draft is checked by the model. Greedy output is the same with and without drafts, and sampled output keeps the model's distribution.

Reference: [batching.md](batching.md).

## Exact replies

A greedy request, or a sampled one with a seed, gets the same reply bit for bit however it is served:

| Case | How |
|---|---|
| Beside other requests | Every row of a shared step is computed with the arithmetic of a small step. |
| Sent again | The end of the prompt is kept: nothing is read, and the first token is drawn anew. Otherwise the rest of a reused prompt takes the same path as a new one (`DSGB10_REUSE_EXACT=1`). |
| After a conversation that begins the same way | Its last 128 tokens are read as they would be alone. |
| A long prompt beside other users | The passes and pieces give the result of one pass. |
| Growing into a larger window | The conversation is processed again, not converted. |
| Back from the SSDs, after a restart or a crash | The cache is stored as it was computed. |
| With drafts | Drafts are checked with the same kernels. |

A conversation that goes on uses its own cache. When the whole conversation is processed again from the start, the next reply can differ in wording:
tokens the engine generated and tokens it read differ in the last bits.

**The speed profile** (`DSGB10_OEA=4,12,9`, off by default, not recommended). The model sends each token to 6 experts. With the profile on, a
row in a step shared by several requests keeps its best 4 and takes the other 2 from the experts the step reads anyway. The step is shorter, and a
reply depends on who shares it. A request alone is not changed. The dashboard switches it while serving. A conversation written with it on keeps
that state. Details: [batching.md](batching.md#the-speed-profile).

## Token ids kept once

The engine keeps the token ids of each conversation. The front-end keeps only cut points (byte offset, id count and a hash) and sends the text after
the last one. If the engine no longer has the conversation, the front-end sends the whole prompt. `--ids-host-mib` (1,024) limits the ids in memory.
The rest are read back from the SSDs.

## The Engram row cache

The model's two Engram tables are read from each Spark's NVMe drive. A cache in memory keeps recently used rows. Its size can be changed on the
dashboard: 2,032, 4,096 or 6,912 MiB.

**The display reservation.** The firmware of a GB10 reserves about 2 GiB of memory for a display. With `--engram-vram on` a Spark without a
screen uses it for the first 2,032 MiB of this cache. If one Spark cannot, all four keep the cache in ordinary memory and print why. `require` stops the
start instead.

Reference: [engine.md](engine.md#the-engram-row-cache-in-the-display-reservation).

## Weights and kernels

The weights are the checkpoint's own FP8 and MXFP4 data, cut into one file per rank (format version 3) and not re-quantized. The embedding is cut
by vocabulary over the four ranks. Kernel changes are checked bit for bit against a reference kernel: [kernel-trims.md](kernel-trims.md).

## Runtime abliteration

An abliteration edits two weights of each layer, `W' = W - s Q Q^T W`. The engine keeps the original weights and applies the edit to their output,
`y' = y - s Q (Q^T y)` (or, for an edit `W' = W + q z^T`, `y' = y + q (z . x)` with the matrix's input x), only for requests that ask for the variant's name (`-ablit`, `-derisked`). Both kinds of request run in the same batch.

Reference: [ablit.md](ablit.md).
