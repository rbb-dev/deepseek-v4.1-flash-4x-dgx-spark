# The runtime abliteration

A published abliteration edits two weights of each layer, `attn.wo_b` and `ffn.shared_experts.w2`, as
`W' = W - s Q Q^T W`, where Q is an orthonormal basis of a few directions and s is a strength per layer and weight. The engine applies the
same edit to those weights' outputs, `y' = y - s Q (Q^T y)`, on the rows of the requests that ask for it. An edit that also depends on the
matrix's input, `W' = W + q z^T`, is applied as `y' = y + q (z . x)`, x the input. The weights
stay the checkpoint's: one set of rank files serves the model as published and its abliterated variant, in the same
batch, and each request picks one.

## Serving it

Start every rank with `--ablit FILE`, once per variant (up to 4; the first is slot 1, the next slot 2, and so on). The setup of [setup.md](setup.md) builds the files into `~/dsgb10/ablit/` on rank 0 and names them in `pico.env` (below); the start helper copies them to the workers at every start.
`dsfront` serves `--model-name NAME` as published (slot 0) and one name per slot, `NAME-SUFFIX`, from its repeatable `--ablit-alias SUFFIX`
flags in the same order (without any, one alias `ablit` for slot 1; `--no-ablit-alias` serves `NAME` only). The served setup passes
`--ablit-alias ablit --ablit-alias derisked --ablit-alias thinkingless`: `NAME-ablit` runs slot 1, `NAME-derisked` slot 2 and
`NAME-thinkingless` slot 3, beside `NAME` in the same batch.
`GET /v1/models` lists `NAME` and every alias whose slot the engine loaded, a request picks one with its `model` field (names match exactly), and the response's
`model` is the name the request asked for; any other `model` runs as `NAME`. On the default `NAME`, `deepseek-v4.1-flash-1214`,
the names `deepseek-v4.1-flash-1017` and `deepseek-v4.1-flash-1017-ablit` are still accepted (the plain path and slot 1, the response
under the name sent), so existing clients keep working; `/v1/models` does not list them, and a front-end started with its own `--model-name` has no such names. Conversations on different slots never share
a session, since a session is keyed by its slot index (`0..=15`) in both memory and saved tables.
A name whose slot the engine did not load is refused and never answered by the model as published: with 404 once the engine has
said how many variants it loaded (the engine refuses such a request too). While no engine is connected (a restart) the request waits
in the front end's hold like any other and is checked when the engine is back.

## The variants and how setup builds them

`deploy/ablit.conf` lists the variants, and `deploy/setup.sh` (its `settings` step) builds each one on rank 0: from its publisher's file at a pinned
revision and the checkpoint's own weights, or from a file of this repository. Three are listed, in slot order:

| Slot, name suffix | Source file | What it edits |
|---|---|---|
| 1, `ablit` | `abliteration-edit.npz` in mrfakename/DeepSeek-V4.1-Flash-1214-abliterated, revision `3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7` (MIT), sha256 `a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4` | A rank-2 subspace with strength 1.6 on `wo_b` and on the shared expert of every layer 0-39: 80 sites |
| 2, `derisked` | [`deploy/ablit/derisked-v2.npz`](../deploy/ablit/README.md) of this repository, read from Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8, revision `492de51351f7e1c579df7a09a947a4c27e98e1e3` (MIT), sha256 `36ec8c17a4ed56d981a0f766c0e961bc495758246f75be5268f31816b59116c4` | One output direction and one input vector per layer on `wo_b` of layers 14-37: 24 sites |
| 3, `thinkingless` | [`deploy/ablit/thinkingless-L20-31.npz`](../deploy/ablit/README.md) of this repository, solved on stock 1214 ([thinkingless.md](thinkingless.md)), sha256 `2b13704ddaaa52b9317d9cb70777e59f8ac4a067f041eabd715ab521494119e2` | One output direction and one input direction per layer on the FFN output of layers 20-31: 12 sites |

The built files are `~/dsgb10/ablit/ablit.bin` (version 1, 778,624 bytes, sha256 `79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361`),
`~/dsgb10/ablit/derisked.bin` (version 2, 2,130,304 bytes, sha256 `e17a7b2e0569496007778cacfc3e4979fea5a114194556a46444cde61032a5e4`) and
`~/dsgb10/ablit/thinkingless.bin` (version 2, 1,638,784 bytes, sha256 `3e326921735558a118a6bfd95f19bb7b1de74c48ce4f670b0fb5c1ccf7fb5c2e`). They are made for the
checkpoint DeepSeek-V4.1-Flash-1214 at revision `1589ebaa`: the first holds `G = W2^T Q` from that checkpoint's shared experts, the second what the publisher changed in
its `wo_b`, so a file made for another checkpoint is silently wrong; the third is a rank-1 steering file on the FFN output of layers 20-31. Setup builds the first two only for the checkpoint this release serves.

The source of `derisked` is the second version of Blackfrost AI's DERISKED model. Its publisher gives the finished weights, and
[`deploy/ablit/`](../deploy/ablit/README.md) holds their change in a small form, with how it was made and how to check it.

### The list

`deploy/ablit.conf` has one line per variant, in slot order, with eight fields separated by spaces:

| Field | Meaning |
|---|---|
| suffix | The model name suffix: `NAME-suffix` is served. Lower-case letters and digits, each used once. |
| source repository, revision, file | Where the publisher's file is: `https://huggingface.co/REPOSITORY/resolve/REVISION/FILE`, or for `github:REPOSITORY` `https://raw.githubusercontent.com/REPOSITORY/REVISION/FILE`. The revision is the full 40-digit commit. `-` and `-` for a file of this repository. |
| source sha256 | The source file must have it; a different file stops the setup. |
| kind | `edit`: a published low-rank edit (`Q`, strengths) in an `.npz`. `bank`: a bank of one direction per layer in an `.npz`. `update`: one output direction and one input vector of `wo_b` per layer, in an `.npz`. `direction`: one residual-stream direction (`.npy` or `.npz`, 5120 floats), applied with bit 2. `steer`: a steering file, one output direction and one input direction per layer in an `.npz`, applied with bit 4 ([thinkingless.md](thinkingless.md)). |
| parameters | `-` for an edit, an update or a steer file. For a bank, `alpha=A,layers=LO-HI,norm-restore=row`. For a direction, `alpha=A,layers=LO-HI`. |
| built sha256 | The file built from the source must have it; a different file is removed and stops the setup. |

At most 4 lines, the engine's slot count. Setup does the following for each line:

1. If `~/dsgb10/ablit/SUFFIX.bin` exists with the built sha256, it is kept and nothing is downloaded.
2. Otherwise the source file is downloaded once, on one connection, into `~/dsgb10/ablit/source/SUFFIX/` (kept when it is already there with the right sha256), and checked. A file of this repository is
   checked where it is.
3. `tools/ablit/make_ablit.py` builds the file from the source and, for an edit or a bank, the local checkpoint (a few minutes); an update, a direction and a steer file read no checkpoint. The result is checked.
4. `pico.env` gets one `--ablit FILE` per line in `ENGINE_ARGS` and one `--ablit-alias SUFFIX` per line in `FRONT_ARGS`, from the same list in the same order, so slot
   `n` and alias `n` always agree. The start helper copies `~/dsgb10/ablit/*.bin` to the workers.

Setup's last step asks every alias a question and checks that the answer carries the name that was asked.

### When a variant changes

A conversation made under a variant holds the state that variant's edit produced, and the SSD cache keeps conversations across
restarts and new builds. So the engine hashes every `--ablit` file as it loads it and sends one fingerprint of the loaded set
(the files and their order) in `CAPS`; its start prints it (`model: abliteration variants 3, fingerprint ...`). The front end's
session table keeps the fingerprint its variant conversations were made under, in a small file beside the saved table
(`<table>.variants`). At every engine connect, another fingerprint, or a table that has none,
makes the table forget its variant conversations; the stock model's stay. A replaced file, a variant added or removed, or the
lines of `deploy/ablit.conf` in another order therefore start each variant's conversations afresh, and never continue one under
an edit it was not made with.

An engine that does not know a file's flags refuses to start. Going back to an earlier release therefore includes its `deploy/setup.sh settings`,
which builds that release's files.

### Adding a variant

1. Find the publisher's file and pin it: the repository, the full commit of the revision, and the sha256 of the file.
2. Choose its kind. An edit needs `Q` and `scales` arrays as in mrfakename's file; a bank needs `direction__boundary__ffn_input` (`[40][5120]`, one direction per layer; the tool normalises each) and, optionally,
   the matching `valid_mask__...`. A direction is one `[5120]` vector (SEAL's `direction_r.npy`, for one) applied to every writer
   of the chosen layers, and makes a bit-2 file; setup's `deploy/ablit.conf` builds edits, banks and updates only, so a direction's file is
   listed in `deploy/ablit.conf` with kind `direction`, or built by hand (below). An update needs `layers`, `wo_b_output_direction` (`[n][5120]`) and
   `wo_b_input_vector` (`[n][8192]`), for an edit `W' = W + q z^T` of `wo_b`; a steering file needs `layers`, `ffn_output_direction` (`[n][5120]`),
   `ffn_input_direction` (`[n][5120]`) and optionally `scales` (`[n]`), for `y' = y + alpha q (z^T h)` on the FFN output (`--steer`,
   [thinkingless.md](thinkingless.md)). An edit and an update are read from `.npz` only; a bank from `.npz` or `.safetensors`;
   a direction from `.npy`, `.npz` or `.safetensors`; an `.npz` or `.npy` is never unpickled.
3. Build it once by hand (below), and note the built file's sha256. A bank's build reads `wo_b` of the edited layers from the checkpoint: from the Hub it is about 1 GB, over one connection.
4. Add the line to `deploy/ablit.conf`, after the existing ones (the slot order is the file's order, and an existing alias keeps its slot only if the lines before it do not change).
5. Tell `docs/setup.md` and this page the new file's sha256: `deploy/test_deploy.py` checks that both name it.

To build a file by hand, outside setup, run in `ds41f-4xgx10-switchless/` with a Python that has numpy (setup's is
`~/dsgb10/ablit/python/bin/python`):

```bash
python3 tools/ablit/make_ablit.py --edit abliteration-edit.npz --ckpt ~/dsgb10/model --out ablit.bin
python3 tools/ablit/make_ablit.py --bank bank.npz --alpha 4.0 --layers 14-39 --norm-restore row --ckpt ~/dsgb10/model --out bank.bin
python3 tools/ablit/make_ablit.py --update ../deploy/ablit/derisked-v2.npz --out derisked.bin   # bits 0 and 3, no checkpoint
python3 tools/ablit/make_ablit.py --steer thinkingless.npz --out thinkingless.bin   # bits 0 and 4, no checkpoint (docs/thinkingless.md)
python3 tools/ablit/make_ablit.py --direction direction_r.npy --alpha 1.0 --layers 0-39 --out lessthink.bin   # bit 2: one direction on wo_b and the summed expert output, no checkpoint
# or straight from the Hub, reading only the tensors it needs (the 40 shared-expert w2 tensors, about 470 MB, or the 26 wo_b tensors and their scales, about 1 GB):
python3 tools/ablit/make_ablit.py --edit abliteration-edit.npz \
    --hf deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 --out ablit.bin
```

A steering file (`--steer`, bit 4: one output direction and one input direction per layer on the FFN input, [thinkingless.md](thinkingless.md))
is built by hand the same way, or listed in `deploy/ablit.conf` with kind `steer` once its source is pinned in this directory.

A direction file removes the direction from `wo_b`'s output and from each layer's summed expert output (routed and shared). A
published edit that also changes other weights (CBNCBN's 1214 lessthink edit also edits the token embeddings and Engram's value rows) is
reproduced only in those two places.

The tool prints the size and the sha256 of what it wrote. A bank's projection is Blackfrost's own (`project_residual_write` with `norm_restore_mode="row"`): for each edited layer,
`W` is `wo_b` dequantised in float32 (FP8 E4M3 values times their UE8M0 block scales), `d` the layer's direction normalised in float32, the edited weight `W - alpha d (d^T W)`, and every row
scaled by the ratio of its norm before and after (norms in float64). The engine applies `y' = R * (y - alpha d (d^T y))` to the output of `wo_b`, the same map, so the file holds `d`,
`alpha` and `R` per layer (version 2, flags 3; every other layer's scales are 0). The row factors are summed in a fixed order, not by a BLAS call, so the file's sha256 is the same on every machine.
`tools/ablit/tests/` checks the runtime form against Blackfrost's code (vendored there, with its notice), the file field by field against what `model/ablit.cu` reads, and the source formats.

## File format (`DSGB10AB` v1 and v2)

Header (64 bytes, little-endian): magic `DSGB10AB`, six `u32` words `(version, layers, dim, inter, k, flags)`, and the 32-byte sha256 of the source edit.

- **v1** (`flags == 0`): shared `Q f32 [dim][k]`, `scales f32 [layers][2]`, `G f32 [layers][inter][k]`.
- **v2** (`flags` bitmask: `1` = per-layer `Q`, `2` = per-layer row-scale `R`, `4` = full FFN output projection, `8` = input vectors `Z`, `16` = steering vectors `S`):
  - `Q`: `f32 [layers][dim][k]` when bit 0 is set, else shared `f32 [dim][k]`.
  - `scales`: `f32 [layers][2]`.
  - `G`: `f32 [layers][inter][k]` when bits 2, 3 and 4 are **clear** (omitted when one is set).
  - `R` (when bit 1 is set): `f32 [layers][dim]`, static per-row L2 norm-restoration factor `‖W_stock[i]‖₂ / ‖W_proj[i]‖₂` applied to `wo_b`'s output (`y'_i = R[L][i] * (y_i - s Q_L[i] (Q_L^T y))`). Because `diag(R_L) (I - s Q_L Q_L^T)` is linear, it commutes with TP=4 all-reduce and runs in the same single `k_rows` kernel without FP8 weight requantization.
  - Full FFN output projection (bit 2, `kFlagFfnAll`): `scales[L][1]` projects `Q` out of the combined FFN output (`ymoe` in decode/wide, `sub` in prefill — covering both shared and all routed experts simultaneously) directly via `k_rows`, with no `G` matrix or prefill all-gather.

  - Input vectors (bit 3, `kFlagInput`, with bit 0 alone): `Z f32 [layers][8192][k]`, last in the file; `scales[L][1]` is 0. `wo_b`'s edit is
    `y' = y - s Q (Z^T x)`, x being `wo_b`'s input, the map of `W' = W - s Q Z^T`.
  - Steering vectors (bit 4, `kFlagSteer`, with bit 0 alone): `S f32 [layers][5120][k]`, last in the file; `scales[L][0]` must be 0 and
    `scales[L][1]` is the strength. The edit is added to the FFN output, from the normed FFN input `h` in its quantised form (e4m3 with a
    ue8m0 scale per 32, the tensor the MoE reads): `y' = y - s Q (S^T h)`. Decode adds it to rank 0's fp32 partial before the all-reduce;
    prefill to each rank's own rows' bf16 sum. See [thinkingless.md](thinkingless.md).

## What the engine does

- wo_b is row-parallel: each rank's partial sum is full length before the all-reduce, so each rank projects its own
  partial (model.cu `attention`) and the sum is the projected sum.
- The shared expert's output is added inside the MoE kernels to the routed experts' sum, so it is projected through its
  input: `Q^T (W2 h) = G^T h`, where h is the shared expert's activations as the MoE kernels left them (`moe_routed`'s workspace,
  `moe_prefill_shared` for the wide steps and prefill). The kernels reading h and correcting the MoE's partial run
  after the MoE (model/ablit.cu); the MoE kernels are unchanged.
- With input vectors, each rank takes the dot product of its quarter of `wo_b`'s input (its 2,048 of the 8,192 columns) with its quarter of `Z`. In
  decode it edits its own partial with it, in the same launch. In prefill the four quarters' dot products are added in rank order and the edit goes
  on the whole sum, the same bits whichever form the pass takes; where a rank holds only its own quarter (passes of up to 128 rows) they are all-gathered.
- Prefill (a chunk is one session's): attention's sums are projected on each rank's own rows; the shared expert's dot
  products of every row are all-gathered (8 bytes per row) and each rank corrects its rows. CED's replay goes through the
  same code.
- Steering files (bit 4) read the quantised FFN input (`yq`, `ys`, both already sent to the MoE kernels) and add `-s Q (S^T h)` to the
  rows of their slot: decode before the all-reduce on rank 0, prefill on the bf16 sum as bit 2 does. A row's edit depends only on that
  row's own input, so a shared step's steps are the row's own arithmetic.
- For the full FFN output (bit 2): decode edits each rank's fp32 expert partial before the all-reduce, prefill edits the bf16 sum after it. The
  edit is the same linear map, but the roundings differ, so an edited row's bits differ between the two paths (a stock row's do not: it is never
  touched). The two call sites are separate (`model.cu` and `prefill.cu`), and `ablit_ffn_test.py` checks both.
- A row's variant slot is its session's `Sampling::ablit` (`0` = stock, `1..4` = loaded `--ablit` slot, encoded in `kFlagAblit` + bits 16..19 of `SubmitFlags`).
  One kernel launch per active layer reads the slot table and serves mixed batches of stock and all loaded variants in the same captured graph; a
  row at slot 0 keeps its bits. Prefill skips the edit's launches when the chunk's session is at slot 0.
- Without `--ablit` nothing is launched.

Cost: with `--ablit` on, one launch per active site, layer and step, however many slots are loaded (up to 4); an edited row
reads its 5,120 values once more.

## Tests

`model/tests/ablit_test` (one GB10): v1 per-rank G slices; v2 per-layer Q + per-row R loading; simultaneous mixed batches of stock (slot 0), v1 (slot 1), and v2 (slot 2) against a double-precision reference; rows at slot 0 bit for bit; prefill paths for both v1 and v2; bit 2 (full FFN output) in decode and prefill, in a shared-expert batch where only its exclusion keeps the edit off its rows, and combined with bits 0 and 1 in slot 4; a bit-2 file with a G section refused; a bit-2 file's fingerprint, which changes with its header or any value; input vectors (bit 3) in a mixed step on every rank's quarter, on whole sums, and gathered with the same bits, their refusals and their fingerprint. `tools/ablit/tests` (host, no GPU): make_ablit's files read back as the engine reads them, `--direction` and `--update` included. `tools/ablit/check_update.py` checks an update's file against the published model it was read from.
