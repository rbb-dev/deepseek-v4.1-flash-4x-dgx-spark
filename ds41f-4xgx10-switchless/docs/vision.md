# Vision input (image_url / image parts)

> This is pico-dgx-ds4's page, with sections added here. Its Design, Running it, Video input and Not done parts describe
> pico-dgx-ds4's container encoder (100 images per request), which is not part of this repository: here the engine encodes
> images (600 per request); the body limit is 48 MiB, `input_image` is accepted and image turns reuse their
> cached prefix: [this repository's vision.md](../../docs/vision.md).

DeepSeek-V4.1-Flash (1017, 1214) ships a vision tower (`vision.*`, `aligner.*`, `image_start/newline/end`, 259 tensors,
~0.4B parameters) and per-layer image routing biases (`ffn.gate.bias_vl`). This build serves it with no change to
the text path: text requests run the same code, the same kernels and the same memory as before.

## Design

```
client --image_url/base64--> dsfront --records--> vision encoder (tools/vision, torch, 127.0.0.1:18950, ~1 GB GPU)
                                  <--span rows (bf16 [rows][5120])--
dsfront: placeholder <｜deepseek_image｜> -> rows x 129264, SUBMIT flag 8 + spans + rows --> rank 0 --kCmdImages--> ranks 1-3
engine prefill chunk: embed, then inject the span rows (4 hc copies); span rows route with bias_vl; Engram dead on spans
decode: untouched (no flag, no branch, same graphs)
```

- **Encoder** (`tools/vision/vision_encoder.py`) imports the checkpoint's own `inference/vision.py` and
  `inference/image_processor.py` (mounted read-only), so preprocessing (min 544x544 pixels, gray padding,
  (x/255-0.5)/0.5, patch 14, 2D RoPE, 3x3 aligner, <= 1024 tokens per image) and the span layout
  `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]` are the publisher's. It returns every row of
  the span, delimiters included (the learned vectors). One shim: the reference calls
  `scaled_dot_product_attention` on 3D strided views, which only PyTorch's MATH backend accepts (42 ms per layer at
  3.8k patches on GB10); the shim passes contiguous 4D views and gets the flash kernel (0.65 ms), same values to
  bf16 rounding. http(s) URLs are fetched with a size cap and only from public addresses (no SSRF into the LAN).
- **dsfront**: with `--vision-addr HOST:PORT`, `image_url` and `image` parts are accepted (without it they are
  refused as before). The chat encoding already wrote one placeholder per image (encoding.py's rules). An image
  request gets a session of its own that is not kept and never enters the text session table, so text prefix reuse
  is unaffected (and image turns are not prefix-cached; v1).
- **Protocol**: `SubmitFlags::kFlagImages = 8`; after `prompt[]`: `u32 n`, `ImageSpan {u32 start, u32 rows,
  u64 hash}[n]`, then the rows. A text SUBMIT is byte-identical to before.
- **Engine**: rank 0 checks that every span covers image ids only, broadcasts the spans and rows (`kCmdImages`,
  ~25-45 ms for 200-450 rows), and marks span positions -1 in the Engram history. The prefill chunk embeds as
  before, then overwrites the span rows; the MoE router reruns `router_topk` with `bias_vl` on span rows only
  (model.py `Gate`); Engram's value contribution is zeroed on span rows and their n-grams are dead
  (model.py `token_mask`), via the existing `live` rule in `hash_positions` (a negative id is dead). Span rows always
  take the chunk path (the small-rows step path has no injection). After the prompt, the spans are cleared.
  Every new line of engine code is behind `!img_span.empty()` or the flag.

The vision files are cut from the served checkpoint's own vision tensors and `bias_vl` by `dsw_convert --vision`, and `dsw_verify --vision` compares every byte. (The measurements below were made on 1017, whose tensors were byte-identical to stock; 1214's have not been compared with 1017's.)

## Measured (2026-11-07, 4x GB10, same scripts as the 05f572f gates)

Text, test build vs the live 05f572f gate runs:

| bench | 05f572f | + vision | |
|---|---|---|---|
| chat c1 (9-run median) | 79.7 | 81.9 | noise |
| code c1 (9-run median) | 138.4 | 144.4 | noise |
| abbench chat / code c1 | 78.1 / 133.8 | 77.8 / 139.7 | noise |
| code c4 / c8 / c16 (copies) | 222.1 / 330.4 / 438.4 | 238.0 / 333.7 / 438.0 | |
| 16 distinct users | 367 | 380.4 | |
| agent load (8 x 80-300K) | 259.9 | 265.9 | |
| prefill 32K | 10.0k tok/s | 10.04k tok/s | |
| needle 948K | 3/3, 9.56k tok/s | 3/3, 9.70k tok/s | |
| qeval c4 / c16 | 71 / 71 of 75 | 71 / 72 of 75 | |
| session store, slots | 12 GiB, 16 (4 at 1M) | 12 GiB, 16 (4 at 1M) | |

Images (15 checks, temperature 0, through the OpenAI API): 10 known-answer images (OCR sign, receipt, red circle
count, squares/triangles count, bar chart, table, code screenshot, flag colours, arithmetic, position), two images in
one request, an image after 28K tokens of text with a fact in the middle, an http URL, a broken image (400), and a
text request afterwards: 15/15 on the test port and 15/15 through the public gateway.

| | per image |
|---|---|
| encoder (warm) | 100-160 ms for 200-450 tokens; ~0.4-0.55 s for the first image after a start |
| TTFT added vs the same question without the image | 0.17-0.34 s (median ~0.26 s) test port; 0.18-0.47 s public |
| rows per image here | 214-460 tokens (max 1024) |

Concurrency, 8 distinct text users decoding 512 tokens, one request fired 4 s in (2 runs each):

| | text per-user tok/s | during that request's prefill | after it |
|---|---|---|---|
| no extra request | 43.1 / 43.0 | - | - |
| + image request (455 tokens) | 40.9 / 40.9 | 20.2 / 16.2 | 43.05 / 43.05 |
| + text request of the same length (control) | 41.1 / 41.1 | 22.0 / 20.8 | 42.1 / 42.1 |

An image costs the text users what a text prompt of the same token count costs, only while it prefills.

## Memory

Encoder on rank 0's box: 0.95 GiB of GPU memory (bf16 weights + activations), ~0.4 GiB host RSS. Rank 0's free
device memory at ready 11.15 -> 10.31 GiB; the session store reservation (12 GiB on every rank, the smallest offer
across ranks) and the slot layout are unchanged. Workers are untouched.

### Two images in flight (the encoder's two work areas)

The encoder is split over the four ranks: each rank computes a quarter of every large matrix, and the ranks all-gather the
finished tensors after each phase (130 gathers an image). The gathers are bandwidth-bound, so the engine runs two images at
once: while one image's gathers are on the ring, the other image computes.

- **Units.** A unit of two or more whole images is one command (`kCmdVitUnit`, `Model::vision_unit`, `vision/vit_overlap.h`).
  - Each image computes on its own stream in its own work area, and every gather is on one ring stream.
  - The turn order is computed from the images alone, so it is the same on every rank: lead 2, 8 gather blocks of 1,024 threads,
    both measured best (on the ring, with 1 MiB ring pieces: 93.3 ms an image at 74 x 74 against 99.7 with the ring's own piece).
  - Every image's rows are byte-equal to the image encoded alone.
  - A unit is sized at `kov` (0.80 at the start, then measured) of its images' times one after the other. It holds at most 64
    images and runs at most 600 ms, so a cancel, taken between commands, waits at most that long.
  - A range of blocks of one large image (beside decoders, when the image alone exceeds the room) is still its own command.
- **Measured (four GB10s, real weights):** two images take 21-27 % less time than one after the other (27.2 % at 5,625 patches
  a pair, 24.3 % at 8,649, 21.9 % at 9,189), 8.8 % for a large + small pair.
- **Memory.** The work area (the store's tenant 3, borrowed from the KV store's groups at the start and held) holds two areas
  of the largest image, 195.8 MiB each, and the unit's vote sums: three groups of about 178 MiB on each rank (two before). The
  start floor counts them.
- **The vote.** The four ranks vote once per unit on every image's merger-1 output (the last tensor every rank holds whole).

### Row chunks, ring pieces, the launch window, the compute beside decode (measured on four GB10s, not yet in a release)

- **A lone image runs in two row chunks** (from 1,024 patches; `vit::gather_defaults`, `vision/vit_chunk.h`): the chunk 1's compute overlaps the chunk 0's gathers, bit-identical to the unchunked image, 258 gathers instead of 130,
  and a lone whole image (in place and beside decode) is a *unit of one* image (its gathers use 8 blocks, as a unit's do, where the one-stream path used 16 in place). A unit of two or more images stays unchunked (the second image already hides the first's gathers). The ring's all-gathers take **1 MiB pieces**
  (`comm::allgather_multi(..., chunk_bytes)`), so the copy-out of one piece hides behind the next one's wire. Measured, ms of wall, one image: 74 x 74 122.8 -> 102.1 (-17 %), 93 x 93 205.0 -> 165.3 (-19 %), 39 x 39 34.7 -> 31.9 (-8 %).
  `DSGB10_VIT_GATHER=today` (every rank alike: the start votes it) puts one chunk and the ring's own piece back.
- **The launch window.** Beside decode the worker queues the step of gather p only after gather p - 8 (p - 16 in two chunks) has landed: the host never queues more than two blocks of launches ahead of the GPU, so decode's launches do not wait behind a
  long queue; in place there is no window.
- **The encoder's compute is in the primary context at the least priority on every SM; its gathers are in the 8-SM green context** (at most 8 blocks, one a SM). Decode's main stream is one priority level above the encoder's
  (`common/stream_prio.h`): it was the default priority, equal to the encoder's, before the stream priorities were set. `DSGB10_VIT_COMPUTE=green` puts the compute back in the green context. The store's image stream (the SSD copies' quarters and sums) is at the main stream's level, not the encoder's: the engine thread waits for it with the decoders stopped. The in-place encoder's compute streams stay at the encoder's level (nothing decodes while they run). The start line prints every level (`model: stream priorities: ...`). A single image beside decode gathers on the green stream through events.
- **Not yet priced:** `server/vit_sched.h` `EncCost` prices an image at its unchunked in-place time (the safe side: units are sized by it, and a chunked lone image is faster); pricing the budget rows at the measured chunk factor waits for the engine run.

### Pulled images in the store (protocol version 8)

A request whose pixels are pulled (`kFlagPixelsPull`) asks the front-end for each image when its read is about to encode
it. It asks ahead as many images as fit in two of the largest image's pixel bytes (10.8 MB a read: two of the largest
images, twelve of 39 x 39 patches, and never more than 16 images), so one encode unit beside decoders can take as many small images as its time budget
allows, and the decoders pay one switch for them, not one every two images. Each rank stores its own quarter (1,280 of the 5,120 columns) of every image row, 819 rows to a store number, and a
prompt piece that reads image rows exchanges the quarters it needs. The rows are taken image by image as they are encoded,
not all at the request's begin, and the numbers wholly behind the read go back as it moves on.

- **A read in pieces** reserves, with its line, an allowance for its rows: the rows one piece can reach (the piece's cap
  and the image across each of its two edges) plus one number. Takes come out of that reservation first, and numbers given
  back behind the read refill it. So a read that waits for the store's room always has rows to read, or finds the next
  image's room in its own reservation. It never waits for room against decoders that wait to grow, with or without a disk
  tier and with any number of decoders.
- **A read whose images are encoded ahead and then read whole** (interleaving off, `--exact`, or a short prompt the gap
  rule wants whole while its images are not all here) reads nothing before every image is written. So it reserves every
  row with its line at its begin, and waits unbegun until that fits. The start floor holds one largest such request alone
  (one `--max-ctx` line plus numbers_for(`--max-image-rows`)). Under steady load that wait has no bound, as for a long text
  prompt's line.
- **Nothing is sized or kept for images.** The start check has no image term: it refuses a store that cannot hold one
  conversation of `--max-ctx`, the Engram cache's groups and the largest window (and the encoder's work areas the start takes
  without `--leases`). Every tenant of the store (the prefill's second row set, a window, the Engram cache, image staging, the
  work areas) leaves one conversation and nothing more, the Engram cache starts at its setting, and a lease is lent what it
  asks, never room for growth that may not come. An image request takes its memory as any request does: its rows from free
  numbers, then from what the store frees for text (conversations at rest, copied to the SSD first when they have no copy
  there, idle lines); its lease and work areas from the store's free groups. When those are short rank 0 decides
  (`engine/server/img_room.h`): while the store's reclaim is still at work (a split quarter being cleared, a tier's change
  under way) it waits; when the Engram cache above its floor and the row set can cover the lack they give way (the row set is
  never sent back for a request it would not make fit); when another request runs, or another image request holds a granted
  lease, it waits for them, as a text request does; else it is refused, 503 (its lease's ask refused, or DONE `unavailable`).
- **The known limit**: the store is full and requests that decode wait for room to grow while a reader waits for its next
  image's pixels. The room they need is the reader's line reservation for the prompt positions it has not read yet. A text
  prompt of the same length holds the same reservation, but only for its compute time.
  - **With a disk tier that has room for the borrower, the reader lends, when it pays.** A request that waits to grow beside it gets, in that pass, the room it needs from the
    reader's reservation and from nothing else: the reader keeps its position and two pieces, what the request does not take goes back to the
    reader at once, and the few numbers a step of the line leaves over are held as the reader's image numbers, so no admission, join or window is
    let into the lent room. The request decodes through the pixel wait. The lend is made only when the borrower decodes for at least two parks'
    time: the read must be able to go on, at the rate of its last four intervals (five pieces), for that long before it needs the room back (and have
    that long to run), and a park is priced at most the conversation's resident bytes at the rate parks have written (the parked conversation's own
    new image bytes over the command; a park that wrote under 64 MiB or took under 50 ms gives no rate; 1 GB/s until one is timed, at least 1 s: an
    estimate). A short read lends nothing. A refused lend is not asked again for half a second, and the engine says why once for a read (no rate yet,
    the tier, the lend does not pay) with its numbers. The tier must have free room for the borrower's bytes, those of the borrowers the read lent to
    already and the bookmarks a park writes (a count, not a promise: a park that finds no room fails and the wait is bounded as below).
    Before the piece that needs the room, the reader asks for it back (never past the prompt's end: the last piece takes its rows only); when the
    store has none, a borrower is parked on the SSD (at most once for its loan) and the loan goes back; while a tier (the Engram cache's group, the
    prefill's second set when no prompt is read on it) can still give, the read waits for it up to two seconds first, as a decoder's extension does. The same goes for a read that waits for
    room for its image rows (that park is not priced by the gate: after a lend any image take beyond the allowance asks for it), and at the read's end
    for the reply's horizon, after the first token. A borrower that ends or goes pays its loan back
    as it leaves. A parked borrower comes back when the pool holds it and no reader waits for room. The wait is bounded by one park for each
    borrower or, when none can be parked, by the store's own standstill rule.
  - A reader whose unread reservation is less than the request needs lends nothing, nor does one with no disk tier, one read
    whole, or one whose images are encoded ahead. Then, with a disk tier and two or more requests waiting to grow, the standstill
    parks one on the SSD after 2 s and the others go on. With one request waiting, or with no disk tier, nothing moves until the
    pixels come or `--pull-timeout-s` ends the image request: the stall is bounded by the pixel wait. Parking a single waiter
    would free room nobody needs.
  - In the same store with no disk tier, a text prompt ends in the long-standing standstill of decoders that wait for each
    other, so this is no worse in the end.

### Stored image results (protocol version 10)

The rows the encoder makes of an image depend only on the image, its detail setting and the encoder, so the engine keeps them in the SSD cache file (whole 768 KiB blocks, each Spark its
quarter of every row) under the SHA-256 of the image's bytes, the detail and the grid, and reads them back for the same image from any conversation or user: no pixels are asked for, no
decode, no encode. They are found at a start by the scan of the file's heads, are as old as their last read until the next start (a read moves the age in memory only) and as old as their write after it, and go with the oldest conversations when the file is full. A read is checked on every
Spark (head, key, sum of the data) and decided by one vote; any no drops the entry and the image is encoded as before. `DSGB10_IMAGE_RESULTS=0` (rank 0's setting, which every rank takes at the start) turns it off: nothing is stored or read, no file side or thread is made, and a start recovers none.

### An image sent in the request is checked once

A conversation sends its images again with every turn. The front-end remembers each check that passed, under the SHA-256 of the record as
sent (the image's bytes, its detail, every field), the side limit in force and whether it ran under a memory lease. The same record again
makes no worker call: its rows, grid, hash and pixel charge are the remembered ones. A failed check is not remembered, an image by URL is
asked of its origin as below. All checks are forgotten when pixels do not match one, when
a worker starts to refuse connections, and when an image ends two workers. At most 16,384 checks are kept, the least
recently used going first; nothing survives a restart of the front-end.

### Images by URL are asked of their origin again each turn

A conversation that holds an image by URL carries the URL in every later turn. The front-end neither trusts what it read the first
time nor downloads the image again: each turn it asks the origin whether the image is still the one it read, with HTTP's conditional
request (RFC 9111 4.3). That is all it takes from HTTP caching: it is not a cache of the image (no bytes are kept), and it does not
read freshness (`max-age`, `Expires`, `immutable`, `Pragma`): it asks every turn, whatever the origin says of how long the image
stays fresh. What an origin says against keeping is honoured, as RFC 9111 says it for a shared cache (one front-end serves every user).

For each URL image it has read, the front-end remembers what the origin said (the ETag and the Last-Modified it sent, and what its
`Cache-Control` and `Vary` let a shared cache keep), the SHA-256 of the content, and the plan made from it (rows, grid, size and the
image's key for the stored results above), with the plan rules of the media worker that made it. The next turn's call to the media worker
carries these as `revalidate`; the worker sends the request with `If-None-Match` (from the ETag) and `If-Modified-Since` (from the
Last-Modified), whichever the origin gave, and the origin's answer decides:

| the origin | what happens |
|---|---|
| answers 304, or answers 200 with bytes whose SHA-256 is the remembered one | the remembered plan is used: nothing is decoded, no first look is made, no bytes come back, and the engine finds the image's rows under the same key. The validators of the answer replace the remembered ones, and so does what its `Cache-Control` now says (a 304 that says nothing of it leaves the remembered word) |
| answers 304 naming another ETag than the one asked about | no answer for this image (RFC 9111 4.3.4): the worker asks again without validators and the content's hash decides, as for a 200 |
| answers 200 with other bytes | the image is read as a new one (checked, planned, its bytes kept for its pixels), and what the origin now says is remembered |
| cannot be reached (the name does not resolve, there is no connection), is silent, cuts the connection, runs out of the download's time, or answers 500, 502, 503 or 504 | the remembered plan is used, and kept (RFC 9111 4.3.3 and 4.2.4: a cache that cannot reach its origin, or gets a server error, may serve what it has). The log says so. Not when the origin said `no-cache`, `must-revalidate`, `proxy-revalidate` or `s-maxage` (RFC 9111 4.2.4: no stale response then): the image is an error, `cannot read the image: ...` as it was before this was built, and the plan is kept for the turn after |
| answers 404, 410, 401, 403, any other 4xx (408 and 429 too), or 501 or 505 | the error, as for an image never read (`cannot read the image: HTTP Error 404: Not Found`, answered 400), and the remembered plan is dropped, so the next turn reads the image whole. A 401 or 403 is a withdrawn permission and never falls back |

What an origin may say against keeping, by RFC 9111 5.2.2 and 4.1: `no-store`, `private` (without a field list: the front-end is a
shared cache) and `Vary: *` (no later request can select the response): nothing is remembered of the image, so every turn reads it plainly
as before this was built (a 304 that says one of these drops what was remembered, after this turn is served). `no-cache` (without a
field list), `must-revalidate`, `proxy-revalidate` and `s-maxage`: remembered and asked every turn, never used stale. A field list
(`private="x"`, `no-cache="x"`) speaks of header fields, and nothing of the headers is kept. A `Vary` that names headers changes nothing:
the worker's request is the same every time (`User-Agent`, `Accept-Encoding: identity`, `Host`), so what it stored is always the response
it would select. The engine's own store of the image's rows is keyed by the bytes' hash, not by the URL, and does not read these
directives: an image of a `no-store` origin is still found there by its content.

Only http(s) URLs are asked again. Data URLs and bytes sent in the request are never revalidated, nor are the whole-request calls of an
engine of protocol 7 (their pixels are needed every turn), nor are the URLs of video clips (a clip is read
again every turn). An image at `detail: low` and the same URL at the original detail are two images, each remembered on its own. A worker
that does not know `revalidate` is simply asked as before: nothing is remembered of what it reads, and a plan made by a worker of other
plan rules (`PLAN_RULES` in `media_worker.py`) is never used: the call that carries other rules is a plain read.

What is remembered is shared by every user of the front-end, keyed by the URL (and detail), and bounded: at most 4,096 images and 16 MiB
of their text (URL, validators, hash; a plan is a few hundred bytes), the least recently used going first, one table for all users, and
nothing survives a restart of the front-end. A user who names a URL another user read is asked the origin the same way, and gets the
remembered plan if it answers 304 or the same bytes, which the origin itself vouched for to this request; when the origin cannot be
reached he also gets it, unless the origin said `private`, `no-store` or the directives above: so a URL that is a capability (a signed
address) is a capability for as long as the origin answers; during an outage whoever holds the URL gets the stored plan, and the engine's
rows under it. That is how it is built.

An outage costs one attempt an image a turn, whatever the number of workers (an unreachable origin is not asked again through another
worker), one that does not begin its answer about the media worker's re-check bound (`--revalidate-timeout-s`, 5 s, to connect and
begin its answer) an image a turn, then the stored plan is used (one that begins and then sends its body slowly has the download's
time), and a host found out of reach, or one of whose images did not finish in time or answered 500, 502, 503 or 504, is not asked about
its stored images again for 30 s (they use their plans at once, so an image of it that changed in that time is served from its old plan
until its pixels are pulled and found other; at most 256 hosts are remembered so).

The image's bytes are not kept. When the engine asks for the pixels of an image whose remembered plan was used (its stored rows are
gone), the call names the URL and the file it wants (the SHA-256 and size the plan was made from). The worker gives its PIXELS slot
back, reads the file on a download slot within the call's deadline, the client's presence and the lease claim's size, checks it against
what was planned before decoding anything (another file is the answer `changed`: the request is told that the image changed while it
ran, and the plan is dropped; a file past the lease claim but within the planned size is `over_lease`), checks the file's real pixel charge
against the claim, and takes the PIXELS slot again for the decode. An origin out of reach at that moment is an error for that image. The
read waits for a download slot behind other requests' downloads (up to 60 s each), so such a pull is not as fast as an inline one, and an
origin that does not answer costs the call's time on each worker it is sent to.

Two things the conditional request cannot do. It is answered by the nearest cache on the way (a CDN) from its own copy, which is HTTP
working as designed, not validation at the origin itself. And an origin that gives a Last-Modified and no ETag answers 304 for a file
replaced by an older one (RFC 9110 13.1.3: not modified when its date is not later than the one asked about). A user who knows a URL can
tell whether someone read it before from the speed of the answer (no bytes come when it is unchanged).

The protocol is described at the top of `tools/vision/media_worker.py`; its tests are `tools/vision/test_media_worker_revalidate.py` and
`test_media_worker_url_pixels.py` and, in the front-end, `vision::tests` (`a_url_image_is_asked_again_and_unchanged_gives_its_stored_plan`
and those after it) and `server_pixels_test` (`lend_a_url_image_is_asked_of_its_origin_again_each_turn` and the `lend_..origin..` tests).

## Running it

Each chat-completions request accepts up to **100 images across all messages**, including prior
turns. Image URLs and base64 data URLs are supported. The JSON body limit is 64 MiB unless
`dsfront serve --max-body-mb N` raises it (a larger body is answered 413); image tokens
and text must together fit the context window. Images are encoded sequentially. The encoder and
engine frame limits include room for all 100 images' embedding rows. Large image batches take
longer than single-image requests; the encoder timeout scales with image count to allow URL fetches.

Memory follows image **tokens**, not the number of images. Every image token is one embedding row of
10 KiB (bf16 x 5120) in the encoder's reply, again in the front-end and again in rank 0's request, on
the box that also holds rank 0's weights. A 768 x 768 image is about 380 rows; the largest any
gets is 994. Measured on 4 Sparks with the engine up: 100 images of 383 rows (38,300 rows) took about
2 GB on rank 0's box; 40 full-size images (39,760 rows) took its free memory from 11.6 to 8.4 GiB, and
100 full-size ones (99,400 rows) would have exhausted it. So the rows of all the images of one request
are capped as well: **40,000 by default**, `dsfront serve --max-image-rows N` (up to 110,000, which is
what the frame limits have room for) and the encoder's `--max-rows N`; the lower of the two applies.
A request over the cap is answered 400 (`at most 40000 image tokens per request ...`) from the
encoder's reply header, before the front-end reads or allocates any row and before anything reaches
the engine; an encoder with `--max-rows` also stops at the image that crosses it, before the ViT runs on that image (its rows are known from its size). Raise both
flags together, and only with the memory to spare: budget 50 to 80 MiB of rank 0's box per 1,000 rows
of one request (the two measurements above, taken before the front-end's copies of the rows were
halved; expect less), times the image requests in flight.

Image requests in flight are limited together as well: `--max-image-rows-in-flight N` (80,000: two
requests at the default cap; not below `--max-image-rows`). A request with images takes its share
before anything is done for it: first the most its images can take (1,100 rows each, at most the
request cap), then, once the encoder has answered, what they do take; it gives the share back when it
ends, however it ends. A request that does not fit is answered at once with 429, `Retry-After: 5` and
a message that says how much is held; it is not queued, because a queued request is its body held in
memory while it waits (inline images are megabytes), and OpenAI-style clients retry a 429 after
`Retry-After` by themselves. A clip's frames count like images (they are image parts by then; the
decoding before that is one clip at a time in the encoder). Text requests are never counted, delayed or refused by this limit. What it
does not bound: the bodies of requests while they are being received and parsed, which is what
`--max-body-mb` is for.

What a request costs in the front-end itself, as peak resident memory over idle (mock engine and a
stand-in encoder, no GPU):

| request | before | now |
|---|---|---|
| rows: 100 images of 383 rows (374 MiB of rows), peak | 1,496 MiB (4.0x) | 748 MiB (2.0x) |
| rows: resident after the request | 375 MiB | 1 MiB |
| body: 60 MiB with 20 inline images, peak | 716 MiB (12x) | 444 MiB (7.4x) |
| body: while the encoder works | 476 MiB (7.9x) | 295 MiB (4.9x) |

The rows are read from the encoder into the SUBMIT's image part directly and exist once more only
while the frame is written. A body of inline images is still copied while its request is prepared
(the bytes, the parsed JSON, the converted messages, the image records, the encoder's request), which
is why the body limit stays at 64 MiB unless `--max-body-mb` raises it. Images given by URL cost the
front-end nothing of this: the encoder fetches them.

The encoder's request limits have CPU tests that need only torch (no model, no GPU):
`python3 -m unittest discover -s tools/vision -p test_encoder_limits.py -v`.

```
docker run -d --name dsgx10-vision --restart unless-stopped --gpus all --net=host --memory=6g -e VISION_PRELOAD=1 \
  -v $MODEL:/model:ro -v $PWD/tools/vision:/app:ro --entrypoint python3 <image with torch + PIL + safetensors> \
  /app/vision_encoder.py --host 127.0.0.1 --port 18950 --max-images 100
dsfront serve ... --vision-addr 127.0.0.1:18950
```

If the encoder is down, image requests answer 503 and text requests are unaffected. Tests: `tools/vision/imgtest.py`
(correctness + TTFT), `tools/vision/conc_img.py` (8 users + one image / text control).

For a running vision-enabled endpoint, the 100-image smoke test generates numbered OCR cards
locally (Pillow and a TrueType font required), checks the first and last image of the full batch,
verifies that 101 images and broken image bytes return 400, and checks text afterwards:

```bash
python3 tools/vision/smoke_100.py http://127.0.0.1:PORT/v1/chat/completions --key-file ~/api-key --output vision-100.json
```

Omit `--key-file` for an unauthenticated test server; `--font PATH` selects another font.

## Video input

Chat-completions requests also accept `video_url` content parts. Public HTTP(S) URLs and base64
data URLs work, for example:

```json
{"messages": [{"role": "user", "content": [
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,...", "max_frames": 32}},
  {"type": "text", "text": "Describe what happens in this clip, in order."}
]}]}
```

The encoder needs PyAV (`av`) as well as the image dependencies. It samples up to 32 frames per clip
by default, uniformly from the start through the end; `max_frames` accepts integers from 1 to 100.
For several clips, the available frame budget is divided between them. Video frames and still
images together share the 100-image limit across all messages. Each frame is resized to fit within
768x768 pixels and is inserted as an image with its timestamp and the clip duration, preserving
its place in the conversation. Frame extraction runs in a separate process with a 60-second timeout.
Clips are limited to 128 MiB (`--max-video-bytes`). A clip sent inline as base64 must also fit the
HTTP JSON limit, 64 MiB unless `dsfront serve --max-body-mb N` raises it (about 47 MiB of video at
the default); larger clips go by URL. Nested media protocols are disabled,
and video URLs use the same public-address-only fetch rules as images.

Video frames are images to everything after the decoder, so they count against the cap on a
request's image tokens (`--max-image-rows`, 40,000 by default; see above) together with its still
images. A frame is at most 768x768, about 380 tokens, so a clip alone stays under the default cap
even at 100 frames (the 32-frame default is 7,000 to 12,000 tokens); a clip next to many large images
may not, and is then answered 400 like any request over the cap.

This is visual video analysis through the existing vision tower. Audio tracks are ignored. Streaming
and non-streaming chat requests both work; video decoding happens before generation starts.

A clip that cannot be used is answered 400 in plain words: `cannot read the video: not a readable
video` for anything the decoder cannot open (corrupt or truncated files, playlists, other formats),
`the clip has no video stream`, `video url must be a data: URL or http(s)`, `video URL host H is not
a public address`, `could not fetch the video from its URL`. The decoder's and the libraries' own
error text goes to the encoder's log, not to the client.

CPU-only decoder tests (PyAV and Pillow required; `test_video_errors.py` also needs torch, CPU only):

```bash
python3 -m unittest discover -s tools/vision -p test_video_frames.py -v
python3 -m unittest discover -s tools/vision -p test_video_errors.py -v
```

For a running endpoint, test a local clip with streaming and non-streaming requests, bad inputs,
the shared frame budget, then ordinary image and text requests:

```bash
python3 tools/vision/smoke_video.py http://127.0.0.1:PORT/v1/chat/completions clip.mp4 --key-file ~/api-key --output video-results.json
```

With a clip showing known codes in successive scenes, add `--expected 1111 2222 3333` to assert
their order. The live smoke script needs Pillow; generating or decoding clips on the client is not required.

## Not done (v1)

- No prefix reuse for image turns (each image request prefills its whole prompt).
- Images are encoded one at a time on one GPU; no batching across requests.
- `input_image` (Responses API) and audio parts are refused.

