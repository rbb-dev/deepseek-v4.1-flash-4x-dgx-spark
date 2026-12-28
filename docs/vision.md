# Images and video

A chat request can carry images (`image_url` and `image` parts) and video clips (`video_url` parts). The model's own vision encoder
runs inside the engine: its weights are cut four ways and held in the device memory of all four Sparks, and the four GPUs encode every
image together over the ring. A media worker, with no model and no GPU, opens the files and hands the front-end their pixels. The way image
rows enter the prompt, and video as timestamped frames (pull requests by MiaAI-Lab), come from pico-dgx-ds4 by Pico.

[media.md](media.md) describes the media worker in depth, [Images and video](how-it-works.md#images-and-video) is the
user's view, and [setup.md](setup.md) (section 5.2, and [section 8](setup.md#8-the-media-worker)) sets it up. The full rules for stored image results and URL re-checks are in
[ds41f-4xgx10-switchless/docs/vision.md](../ds41f-4xgx10-switchless/docs/vision.md). Paths below are relative to
`ds41f-4xgx10-switchless/` unless they start with `deploy/` or `docs/`.

Contents: [The model's vision part](#the-models-vision-part), [Where each part runs](#where-each-part-runs),
[The path of one image](#the-path-of-one-image), [The path of a clip](#the-path-of-a-clip),
[The engine's encoder](#the-engines-encoder), [Options](#options), [Limits and refusals](#limits-and-refusals),
[The pixels frame](#the-pixels-frame), [Tests](#tests).

```
client --image_url / base64 / video_url--> dsfront (rank 0's Spark)
dsfront --the image and clip records--> media workers (one on each Spark: containers with no model and no GPU)
        <--per image: its rows, hash and grid--
dsfront --one request frame: prompt ids, spans, grids (flags 32 + 128), no pixels--> engine rank 0
rank 0 --PULL image k, as its read nears it--> dsfront --PIXELS call--> a media worker --> dsfront --padded pixels--> rank 0 --> ranks 1-3
engine, all four ranks: the tower split four ways, gathers over the ring --> the image's rows in each rank's store chunks
prefill: the rows at their span, the image routing bias, no Engram on span rows --> the first token; decoding is untouched
```

## The model's vision part

DeepSeek-V4.1-Flash ships, beside the text model:

- a **vision tower** (`vision.*`): a patch embedding of 14 x 14-pixel patches, 32 transformer blocks of width 1,024 (16 attention
  heads of 64, a SwiGLU MLP 2,816 wide), 2-D rotary positions and a final norm;
- an **aligner** (`aligner.*`): it joins each 3 x 3 group of neighbouring patches into one row of the language model's width,
  5,120, through two matrices with a GELU between them;
- three learned rows, `image_start`, `image_newline` and `image_end`;
- a routing bias for image rows in every MoE layer (`ffn.gate.bias_vl`).

The encoder is 266 tensors and about 485 million parameters, 0.97 GB in bf16 (counted from the shapes in
`engine/vision/vit_weights.h`). An image padded to `n_h x n_w` patches becomes a **span** of
`ceil(n_h / 3) x (ceil(n_w / 3) + 1) + 2` rows in the prompt: the start row, each row of aligner tokens followed by a newline
row, the end row. A 768 x 768 image is 55 x 55 patches and 382 rows; an image is at most 1,024 rows and 9,216 patches. Every
position of a span carries the same token id (the image placeholder); the prefill puts the span's rows in place of that token's
embedding.

## Where each part runs

| Part | Where | What it does and holds |
|---|---|---|
| front-end (`dsfront`) | rank 0's Spark, CPU | the API, the chat encoding and the image limits; the session table, with each image's place, rows and hash; a request's records and downloads while it is in flight, within its lease's F under `--leases` |
| media worker (`pico-media`) | every Spark, a container (on 127.0.0.1 on rank 0's Spark, on the fabric on the others), CPU only | fetches, decodes and pads images, samples clips into frames; its lanes shared fairly between requests; its memory from its idle line (128 MiB) up, lent per image request under `--leases` ([media.md](media.md#the-memory-lend)) |
| engine, rank 0 | rank 0's Spark | asks the front-end for each image's pixels as its read nears it; decides which image is encoded when; copies the pixels to the GPU through a 6 MiB pinned buffer |
| engine, every rank | all four Sparks, GPU | its quarter of the tower (232.80 MiB of device memory); the encoder's work area (472 MiB of the store, with `--leases` taken when a read reaches an image and given back as soon as the last image of every request is encoded); its share of every encode; the request's image rows in its own store chunks; the prefill that reads them |

## The path of one image

A client sends a chat request with one 768 x 768 image (an `image_url` part with a data URL or a public http(s) address):

1. **The front-end takes the request** (`frontend/src/server.rs`, `start_images`). It checks the body (48 MiB) and counts the images
   (at most 600 per request, DeepSeek's limit, earlier turns and clips' frames included; 100 with an engine of protocol version 7).
   There is no cap of rows in flight: the engine's admission decides when a request
   runs. The chat encoding writes one placeholder where the image goes. The image is planned on a media worker, and the engine pulls
   its pixels when its read nears it ([protocol.md](protocol.md#a-request-whose-images-are-pulled)); only an engine of protocol
   version 7 gets every image's pixels in the request's frame.
2. **The media worker plans the image.** The front-end sends the image's record to the least busy worker (a PLAN call). The
   worker fetches it (public addresses only, 32 MiB at most), hashes the file (the first 8 bytes of its SHA-256), reads the size
   from the header (8,192 pixels a side at most, 4,096 in a request of 15 or more images), checks that the file decodes, plans the
   grid as the checkpoint's `image_processor.py` does, and answers the rows, the hash and the grid, with no pixels yet: 55 x 55
   patches, 382 rows.
3. **The front-end builds the prompt and picks the session.** It writes the placeholder 382 times, puts the encoder's kind into the
   image's hash, and asks its session table for a conversation to continue. A session is a candidate only when every image inside
   the text it shares with the prompt has the same place, rows and hash on both sides (`frontend/src/session.rs`, `images_agree`):
   the engine matches token ids only, and every image position has the same id. A changed image rules the session out.
4. **One frame to the engine.** The request goes to rank 0 as one frame: the prompt ids and each image's span (start, rows, hash),
   grid and key, with no pixels.
5. **Rank 0 checks and admits it.** Before it keeps anything, rank 0 checks the frame: the rows match the grid, at most 1,024 rows
   and 9,216 patches per image, the byte count exact. It admits the request on what its conversation needs; room for its
   image rows is reserved when its read begins.
6. **The engine asks for the pixels** as its read nears the image (`PULL`). The front-end has a worker decode the file to RGB and
   pad it with grey (a PIXELS call) and sends rank 0 the bytes (1.78 MB here). Every rank takes the rows' chunks from the store when
   it encodes the image.
7. **The four ranks encode the image**, before the first piece of the prompt that reaches its span. Rank 0 copies the pixels
   through its pinned buffer into its block of the work area's pixel slot, and one all-gather gives every rank the image. Each
   rank turns the bytes into the tower's input on its GPU (a 256-entry table, `(v / 255 - 0.5) / 0.5` in bf16), embeds the
   patches, runs its quarter of the 32 blocks with four all-gathers per block (in each of two row chunks for an image of this
   size), then its quarter of the aligner, which each rank
   writes into its own chunks: its 1,280 columns of every span row (the four ranks hold one copy of the span between them; a
   prompt piece that reaches the span hands each rank the four quarters of its own rows, an all-to-all). The four ranks compare
   a sum of the merger's output, the last tensor gathered whole on every rank; a difference ends the request with an error and
   frees its rows.
8. **The prompt is processed.** At the span's positions the rows replace the placeholder's embedding, the MoE router adds
   `bias_vl` on those rows, and Engram adds nothing on them. With users decoding, the image is encoded beside their steps and the
   prompt's pieces take turns with them ([The engine's encoder](#the-engines-encoder)).
9. **The first token** is sampled at the end of the prompt, as for text, and decoding runs as for text. The rows' chunks go back as
   the read passes them, at the latest when the read ends.

**The next turn.** A chat client sends the whole conversation again, the image included. The front-end continues the kept
session, the engine starts after the image's span, and the image is not encoded again. Such a turn takes no room for the image's rows. If the session was evicted and the prompt is
processed again from the start, the image's rows are read back from the stored results, or the image is pulled and encoded again if
they are gone.

**Stored image results.** With the SSD tier on, the engine keeps each image's encoded rows in the SSD cache file, under the SHA-256
of the image's bytes, the detail and the grid, and reads them back for the same image from any conversation or user: no pixels, no
encode. `DSGB10_IMAGE_RESULTS=0` turns it off.

**An image by URL, each turn.** The conversation carries the URL again, and the front-end asks the origin again whether the image is
still the one it read, with HTTP's conditional request (RFC 9111 4.3). It remembers each URL image's ETag, Last-Modified, what the
origin's `Cache-Control` and `Vary` let a shared cache keep, and content hash, with the plan it made (no bytes; at most 4,096 images and
16 MiB of text, the least recently used going first), and the media worker sends `If-None-Match` and `If-Modified-Since` from them. A
304, or a 200 with the same bytes, gives the remembered plan with no download, no first look and no bytes back, and the engine finds the
image's rows under the same key; a 304 that names another ETag than the one asked about is no answer, and the worker asks again. A 200
with other bytes is read as a new image. An origin that cannot give the file (no name, no connection, no answer in time, a cut
connection, a 500, 502, 503 or 504) gives the remembered plan, which is kept, unless the origin said `no-cache`, `must-revalidate`,
`proxy-revalidate` or `s-maxage`: then the image is an error. A 404, 410, 401, 403 or any other client error is answered as an error
(`cannot read the image: HTTP Error 404: Not Found`, answered 400) and drops the remembered plan. `no-store`, `private` and
`Vary: *` keep nothing of the image. The front-end does not read freshness (`max-age`, `Expires`): it asks every turn. A host found
out of reach is not asked about its stored images again for 30 s, and an outage costs one attempt an image a turn, whatever the number of
workers; an origin that does not begin its answer costs about the worker's re-check bound (`--revalidate-timeout-s`, 5 s: connecting
and beginning its answer) an image a turn, then the stored plan is used (one that begins and then sends its body slowly has the
download's time). Data URLs and uploaded bytes are never asked again, nor are whole-request calls and video URLs; an image at `detail: low` and
the same URL at the original detail are two images. What is remembered is shared by all users (the URL is the key). If the engine later
asks for the pixels of an image whose remembered plan was used, the call names the file it wants and the worker reads the URL outside its
PIXELS lane and checks the file before decoding it; another file is an image that changed while the request ran, and the plan it was asked from is dropped (one a later turn stored since stays). The rule in full is in
the engine directory's `docs/vision.md`; the calls are in [media.md](media.md#the-media-worker).

## The path of a clip

1. A `video_url` part carries a public http(s) address or a base64 data URL, and optionally `max_frames` (1 to 100, 32 by default).
2. The front-end sends the clip's record to the media worker with the frame budget: at most 100, and no more than the 600-image
   limit leaves beside the request's other images, shared between its clips (`frontend/src/video.rs`).
3. The worker writes the clip to a file on its 192 MiB in-memory disk (at most 128 MiB per clip), and a child process with a 60 s
   limit opens it with PyAV, seeks to up to `max_frames` (32 by default) evenly spaced times from the start through the end, decodes the frame at each,
   shrinks it to fit 768 x 768 and stores it as a JPEG. It answers the clip's duration and each frame with its time
   (`tools/vision/video_frames.py`). Audio is ignored.
4. The front-end puts text and images in the clip's place: `[Video 1: duration D seconds]`, then for each frame
   `[Video 1, frame j at T seconds]` and the frame as an image part, then `[End of video 1]`.
5. From here the frames are images. They go to the media worker again as images, count against the 600 images and the engine's
   row cap, and follow the image path above: 32 frames of 768 x 768 are 12,224 rows and 54 MiB of pixels.
6. In the engine the frames are encoded in prompt order, each before the first piece of the prompt that reaches it. Beside
   decoding users they are queued to the encoder beside decode, and the rows are processed in pieces with the users' steps between
   them; with nobody decoding the encode runs back to back.

## The engine's encoder

- **Weights.** `--vision-weights FILE` names each rank's quarter of the tower (`{rank}` in the path is the rank), cut by
  `dsw_convert --vision` and checked against the checkpoint byte for byte by `dsw_verify --vision`. Rank r holds heads 4r to 4r+3 of q, k
  and v and a quarter of the outputs of `wo`, of the MLP's gate, up and down matrices and of both aligner matrices; the patch embedding,
  the final norm and the three learned rows are whole on every rank. At the start each rank checks
  that its file holds the 266 tensors of its quarter, and the four ranks compare a digest of their files before any byte is read:
  a file of another rank, another cut or another checkpoint ends the start on every rank. The weights load before the store is
  sized, so the memory left to the host accounts for them; each rank prints the tensors, the bytes on the device (232.80 MiB) and
  what the load cost. Without the option the engine runs as a text engine and answers a pixel request "this engine has no image
  encoder".
- **The work area** is a tenant of the store ([store.md](store.md)): device memory, 472 MiB on every rank: two image areas (each
  the largest image's buffers, the four-block pixel slot and the scratch of the sums) and the 16 output slots the encoder beside the
  decoders writes into. It is taken when a read reaches an image (a follow-up turn whose restart is past every image asks for none) and given back as soon as the last image of every request is encoded, never while an admitted
  request may encode; an image request waits for it as it waits for its lease. It is taken whole or not at all, on all four ranks
  together. Each rank's start line gives its size: "vision work area: ... taken when a read reaches an image (--leases)".
- **The tower on the ring.** One encode command runs a range of blocks of one image on every rank (`engine/model/vit_cmd.cu`):
  rank 0's pixels through its 6 MiB pinned buffer into the pixel slot, the pixel gather, then each rank's part of every phase and
  one in-place all-gather after it (the ring's `allgather_multi`, [ring.md](ring.md)): 1 for the pixels, 4 per block and 2 for the
  aligner, 131 for a whole image in one row chunk (a lone image of 1,024 patches or more runs in two, with twice the gathers per
  block). At the last block each rank writes the span into its store chunks in runs that do not cross a
  chunk's edge. Every output value is computed whole on one rank, so the four-rank run gives the same bytes as the kernels run unsplit on
  one GPU.
- **Two images at once.** Each image area is one image's from its first block to its last: two images encode at once, and no
  third starts until one ends. A request that ends between two ranges of blocks (done, cancelled, its client gone, an error) clears the mark, and the
  next image starts at block 0. While an image of another request is between its blocks a pixel request waits in the queue for
  that image's last block, never for the other request's whole prompt; a text request is never held.
- **Which images, and when.** An image is encoded before the first piece of the prompt that reaches its span, in prompt order.
  Images whose spans end before the position the read starts from are not encoded; a resume that starts further back encodes
  the ones it then needs. A prefill that reached an unwritten span would stop the engine (an assertion of this rule).
- **The sum check.** At an image's last block each rank sums its span's bytes, and the four sums are compared in one host
  all-gather; a difference ends the request with an error and frees its rows. It proves the four ranks hold the same rows.
- **Beside the decoding users** (`engine/server/serve.cpp`, `engine/model/vit_cmd.cu`). While users decode, a request's images are
  queued whole to an encoder that runs beside decode, and the decoders do not stop for it: its compute runs on every SM at the least
  priority, its gathers in a green context of 8 SMs (`--vit-beside-sms`; a start with images refuses 0). With nobody decoding, the
  images are encoded in place, back to back.
- **Whole or in pieces** (`engine/server/vit_sched.h`, `engine/server/interleave.h`). With users decoding, an image request is
  read in one run only when its encode, its rows and the end of a decode run together fit the gap (`--interleave-gap-ms`, 600);
  else its rows are processed in pieces. An image's time is modelled as
  `k x blocks / 32 x (4.24 + 0.021823 n + 8.192e-7 n^2)` ms for n patches, fitted to five measured sizes, with `k` following
  the measured encodes. The end of a decode run is measured as well: a paused run ends with a step whose tokens are not sent, and the
  next run's first tokens come one step after it starts, so the users wait for a piece plus about two steps; the engine keeps a
  moving average of that extra (at least one decode step) and subtracts it from the gap. With `DSGB10_LOG_DETAIL=1` rank 0 prints one
  line for each request processed in pieces: its encode units and row pieces, the longest of each and the longest pause across one.

Test builds (`-DDSGB10_TEST_FAULTS=ON`) read five settings on this path, which the served build does not:
`DSGB10_VIT_FAIL=rank:R,at:alloc|vote` refuses rank R's work area or makes its sum differ; `DSGB10_VIT_DUMP=DIR` has every rank
write an encoded image's span rows to `DIR/rank<R>-key<K>-span<S>.bin`; `DSGB10_VIT_POISON=1` fills the work area with NaN before
every range that carries nothing over; `DSGB10_VIT_BUDGET_MS=x` sets an encode unit's budget (0.001: a block at a time);
`DSGB10_VIT_MIDTEST=1` starts a second image while the first is between its blocks, which must stop the engine.

## Options

| Where | Option | Default | |
|---|---|---|---|
| engine | `--vision-weights FILE` | unset | each rank's quarter of the tower; without it the engine serves text and answers a pixel request with an error |
| engine | `--vit-beside-sms N` | 8 | the SMs of the green context that holds the gathers of the encoder beside decode; 0 encodes in place, which a start with images refuses |
| engine | `--media-mib N` | 2,048 | the media worker's line outside the store only when nothing lends it memory; with `--leases` and the helper (served) its line is `--media-idle-mib` (128) and the rest is lent with each lease |
| engine | `--leases` | on in `--mode serve` (`--no-leases`: off, and images are refused) | image memory lent per request (protocol 9): [media.md](media.md#the-memory-lend); `--lease-max-mib` (1,434) the largest lease, `--memlimit-socket PATH` each Spark's memory-limit helper (`~/dsgb10/run/pico-memlimit.sock` in `--mode serve`; `off`: none, and a start with images is then refused, exit 78), `--media-idle-mib` (128) the worker's idle line |
| engine | `--max-image-rows N` | 614,400 | the image rows one request may take (600 images of 1,024); nothing is sized or kept for it (a request the store cannot give its memory is refused, 503); said to the front-end in `CAPS`; over it a request is refused |
| engine | `--frame-stage-mib N` | 400 | the largest request frame the engine reads |
| engine | `--interleave-gap-ms N` | 600 | the longest a decoding user should wait between steps; it decides whether a prompt is read whole, and row pieces are sized from it |
| front-end | `--media-addr HOST:PORT[,...]` | unset | the media workers (one per Spark: each image's calls go to the least busy); without it image and clip requests are refused |
| front-end | `--max-image-rows N` | 40,000 | the rows (image tokens) of all one request's images sent whole (an engine of version 7), 1 to 110,000; the media worker's own `--max-rows` has the same default, and the lower applies |
| front-end | `--max-body-mb N` | 48 | the JSON body (DeepSeek's 48 MiB), 1 to 4,096 |
| media worker | `--max-images`, `--decodes`, `--pixel-decodes`, `--fetches`, `--max-rows`, `--max-bytes`, `--max-request-bytes`, `--max-side`, `--fetch-timeout-s`, `--revalidate-timeout-s`, `--max-video-bytes`, `--video-timeout-s`, `--allow` | 600, 3, 2, 16, 40,000, 32 MiB, 72 MiB, 8,192, 60 s, 5 s, 128 MiB, 60 s, any | [media.md](media.md) |

As served (`deploy/pico.env.example`): the engine gets `--vision-weights /home/<user>/dsgb10/vision/vision.rank{rank}.dsw`, and
`--leases` and `--memlimit-socket ~/dsgb10/run/pico-memlimit.sock` by default; the front-end gets `--media-addr` with the four workers
(rank 0's `127.0.0.1:18951` first, each other Spark's rail A address); `deploy/pico-media.service`
runs a worker on every Spark with `--max-images 600`, host networking, no GPU, a read-only root and its idle line (128 MiB) with no
swap, raised per image request by that Spark's `pico-memlimit` (`deploy/pico-memlimit.service`, on every Spark). The vision files need no GPU to make ([setup.md](setup.md), section 5.2).

## Limits and refusals

A request takes up to **600 images across all its messages** (DeepSeek's limit; 100 on an engine of protocol version 7), earlier
turns included; a clip's frames count as images. DeepSeek's other limits apply as DeepSeek documents them
(api-docs.deepseek.com/guides/vision): JPEG, PNG, GIF and WebP, told from the content; 8,192 pixels per side, 4,096 at 15 images or more;
32 MiB per image and 64 MiB of images per request; a URL of at most 8,192 characters, downloaded within 60 s; a body of at most 48 MiB;
`detail: low` downscales an image to fit 512 x 512 first. Image rows and text must fit the context window together. Memory follows rows (image tokens), not the number of images: about 382 rows for a
768 x 768 image and 1,024 at most. Text requests are never counted, delayed or refused by these limits.

An image request that cannot run is answered with an error and never reaches the engine: 400 for a bad image, too many images,
rows over the cap, an image over DeepSeek's limits (32 MiB, the sides; inline images are checked before a stream opens), an image that
ended two media workers (refused for 10 minutes: [media.md](media.md#the-front-end)), an image in an
assistant message, or a `file_id` (the Files API is not served); 408 for a body that sends nothing for `--body-idle-s` (30), or that
sends under `--body-min-kib-s` (16 KiB/s) over one, not counting the wait for a lease's grant (the lease, if any, closes);
413 for a body over its limit (48 MiB; a declared length over it before a byte is read; the answer is read by a client that goes on
sending, since the connection is then closed by lingering: [media.md](media.md#the-front-end)), a whole request's pixels past
the engine's 400 MiB frame, or a request whose images need more memory than the largest lease; 503 when no media worker answers, or when the engine cannot lend a request's image memory now (text requests are
unaffected). A whole request (an engine of version 7) over `--max-image-rows-in-flight` waits for room, first come first served. `input_image` parts (the Responses
API, in messages and in `function_call_output` / `custom_tool_call_output` items) are images; audio parts are refused.

A clip that cannot be used is answered 400: `cannot read the video: not a readable video`, `the clip has no video stream`,
`video url must be a data: URL or http(s)`, `video URL host H is not a public address`, `could not fetch the video from its URL`.
The decoder's own error text goes to the media worker's log. A clip sent inline must fit the JSON body (48 MiB: about 35 MiB of
video); a larger one goes by URL, up to 128 MiB.

## The pixels frame

A request carries its images as rows (flag 8, `kFlagImages`: a client that encodes them itself, on an engine without the vision weights) or as pixels (flag 32, `kFlagPixels`), never
both. A request whose images are pulled (flags 32 + 128) carries up to 600 spans and grids and no pixels
([protocol.md](protocol.md#a-request-whose-images-are-pulled)); the layout here is a request sent whole. After the prompt ids: `u32 n` (1 to 100); `n` spans (`u32 start`, `u32 rows`, `u64 hash`); `n` grids `u16 n_h, u16 n_w`
(patches; the array padded to 8 bytes); then each image's `588 x n_h x n_w` bytes of u8 (the media worker's padded image), each
padded to 8 bytes. The frame holds exactly these bytes. A span's rows are `ceil(n_h / 3) x (ceil(n_w / 3) + 1) + 2`, at most
1,024, and a grid is at most 9,216 patches. The flag is accepted on a connection of any protocol version, with or without the
prefix flag, and changes no response frame ([protocol.md](protocol.md)).

A frame whose bytes cannot be accounted for (both flags, `n` out of range, a byte count that is not exactly the layout's) is
malformed and closes the connection. A well-formed frame the engine will not run (a grid of 0 patches or more than 9,216, rows
that do not match the grid, rows over 1,024, an engine without the encoder or its work area) is answered DONE with an error and
the connection lives. The layout and its checks are `engine/server/pixels.h`; `engine/server/tests/pixel_client.py` sends one.

## Tests

Without a GPU (the engine's host tests need the CUDA toolkit to build, [tests.md](tests.md#how-to-run-them)):

- `engine/vision/tests`: `vit_host_test` (the weights' quarters, grids and host references), `vision_dsw_roundtrip` (the vision
  files cut, written and read back), `vit_gather_test` (the chunked host gather).
- `engine/model/tests/img_rows_test.cpp`, `engine/server/tests/img_hold_test.cpp` (the rows in the store's chunks: taken once,
  read by every pass, freed on every way a request ends), `vit_sched_test.cpp` (which unit is next, one image at a time, the mark
  cleared by every way a request ends), `interleave_test.cpp` (a timeline of encode units, row pieces and decode runs),
  `pixels_test.cpp` (the pixels frame), `pool_rules_test.cpp` (the image process's line).
- `frontend`: `server_pixels_test.rs` (the router against the mock engine and a stand-in media worker), the tests in `vision.rs`, `video.rs`, and `session.rs` (`a_saved_table_keeps_its_images`).
- `tools/vision`, CPU only: `test_media_worker.py` (the ported grid over a sweep of sizes; the pixels through the engine's table
  equal to the reference's patches; the reference side needs PyTorch on the CPU), `test_media_worker_fetch.py` (an http(s) name
  resolved once and its address checked), `test_encoder_limits.py` (the request limits), `test_video_frames.py` (PyAV and
  Pillow), `test_video_errors.py` (the refusals in plain words; its decoder tests need PyAV), `test_vision_exactness.py` (the
  exactness tools; PyTorch on the CPU for the dump tool). Each runs as:

```bash
python3 -m unittest discover -s tools/vision -p test_media_worker.py -v
```

On one GPU, the engine stopped: `engine/vision/tests` `vit_test` (every kernel and the tower: the four-rank run stepped on one GPU
against the unsplit run in bytes on four grids, each rank's phase machine, and ten deliberately wrong builds that must give other
bytes), `bench_vit` (the kernels' times), `vit_npy_test` and `vit_teacher` with `tools/vision/dump_ref.py`, `vit_compare.py`,
`null_control.py` and `f0-gpu-run.sh` (each operation against the checkpoint's own code).

On the four Sparks: `vit_ring_test` (started by `engine/comm/run4-vit.sh`, the engine stopped: each rank's span rows over the real
fabric equal to the unsplit run's, and each image's time); `engine/vision/tests/vision_weights_gpu.py` (the vision files on four
Sparks: the set check and what the load costs); `engine/server/tests/vit_engine_test.py` on a test build (rows in bytes, ranges of
blocks, two requests, a request held behind another's image, cancels, the sum check, a resume, the work area at the start, the clip
beside decoding users) and `image_store_test.py` (the rows in the store: outputs, first token, nothing left behind, cancels,
resumes); `tools/vision/media_highwater.sh` (the media worker's peak memory under its cap, on a Spark that is not serving).

Against a running endpoint (the API key; for images and clips the media worker and `--media-addr`):

```bash
python3 tools/vision/smoke_100.py http://127.0.0.1:PORT/v1/chat/completions --key-file KEYFILE --output vision-100.json
python3 tools/vision/smoke_video.py http://127.0.0.1:PORT/v1/chat/completions clip.mp4 --key-file KEYFILE --output video.json
```

`smoke_100.py` makes numbered cards locally (Pillow and a TrueType font; `--font PATH` picks another), checks the first and last
image of a full batch, checks that 101 images and broken image bytes are answered 400, and checks text afterwards. Its 101-image step expects
the 100-image limit of protocol version 7 and fails on an engine that takes 600 images. `smoke_video.py`
tests streaming and non-streaming requests, bad inputs and the shared frame budget; with a clip that shows known codes in turn,
`--expected 1111 2222 3333` checks their order. `imgtest.py` (known-answer images and the time to first token an image adds),
`conc_img.py` (eight users decoding and one image or text request) and `engine/server/tests/image_overlap.py` (two image prompts
processed in pieces at once, each output equal to its own alone) are the others.
