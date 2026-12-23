# The runtime abliteration

A published abliteration edits two weights of each layer, `attn.wo_b` and `ffn.shared_experts.w2`, as
`W' = W - s Q Q^T W`, where Q is an orthonormal basis of a few directions and s is a strength per layer and weight. The engine applies the
same edit to those weights' outputs, `y' = y - s Q (Q^T y)`, on the rows of the requests that ask for it. The weights
stay the checkpoint's: one set of rank files serves the model as published and its abliterated variant, in the same
batch, and each request picks one.

## Serving it

Start every rank with `--ablit FILE`, once per variant (up to 4; the first is slot 1, the next slot 2, and so on). The setup of [setup.md](setup.md) builds the files into `~/dsgb10/ablit/` on rank 0 and names them in `pico.env` (below); the start helper copies them to the workers at every start.
`dsfront` serves `--model-name NAME` as published (slot 0) and one name per slot, `NAME-SUFFIX`, from its repeatable `--ablit-alias SUFFIX`
flags in the same order (without any, one alias `ablit` for slot 1; `--no-ablit-alias` serves `NAME` only). The served setup passes
`--ablit-alias ablit --ablit-alias derisked`: `NAME-ablit` runs slot 1 and `NAME-derisked` slot 2, beside `NAME` in the same batch.
`GET /v1/models` lists `NAME` and every alias whose slot the engine loaded, a request picks one with its `model` field (names match exactly), and the response's
`model` is the name the request asked for; any other `model` runs as `NAME`. On the default `NAME`, `deepseek-v4.1-flash-1214`,
the names `deepseek-v4.1-flash-1017` and `deepseek-v4.1-flash-1017-ablit` are still accepted (the plain path and slot 1, the response
under the name sent), so existing clients keep working; `/v1/models` does not list them, and a front-end started with its own `--model-name` has no such names. Conversations on different slots never share
a session, since a session is keyed by its slot index (`0..=15`) in both memory and saved tables.
A name whose slot the engine did not load is refused and never answered by the model as published: with 404 once the engine has
said how many variants it loaded (the engine refuses such a request too). While no engine is connected (a restart) the request waits
in the front end's hold like any other and is checked when the engine is back.

## The variants and how setup builds them

This repository holds no abliteration file. `deploy/ablit.conf` lists the variants, and `deploy/setup.sh` (its `settings` step) builds each one on
rank 0 from its publisher's file at a pinned revision and from the checkpoint's own weights. Two are listed, in slot order:

| Slot, name suffix | Publisher's file | What it edits |
|---|---|---|
| 1, `ablit` | `abliteration-edit.npz` in mrfakename/DeepSeek-V4.1-Flash-1214-abliterated, revision `3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7` (MIT), sha256 `a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4` | A rank-2 subspace with strength 1.6 on `wo_b` and on the shared expert of every layer 0-39: 80 sites |
| 2, `derisked` | `DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz` in Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8, revision `aa4197369d1c97db667bf5ae2f0cdd40b8489311` (MIT), sha256 `c10b578ca02590ba08a7296769053cc9663fb04a863c39eb863b2f2cab5168fd` | One direction per layer on `wo_b` of layers 14-39, strength 4.0, with each row's norm restored: 26 sites |

The built files are `~/dsgb10/ablit/ablit.bin` (version 1, 778,624 bytes, sha256 `79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361`) and
`~/dsgb10/ablit/derisked.bin` (version 2, 2,007,424 bytes, sha256 `ed4d41cece5a37fe0a2ca548053be47a14843e31ddc5fa1c0c4db1e2ea4a7666`). Both are made for the
checkpoint DeepSeek-V4.1-Flash-1214 at revision `1589ebaa`: the first holds `G = W2^T Q` from that checkpoint's shared experts, the second the row factors
from its `wo_b`, so a file made for another checkpoint is silently wrong. Setup builds only from the checkpoint this release serves. The `derisked` directions were made on
Blackfrost's base revision `8108c1f4`, whose `wo_b` weights are the same files (same Git LFS sha256) as in `1589ebaa`.

### The list

`deploy/ablit.conf` has one line per variant, in slot order, with eight fields separated by spaces:

| Field | Meaning |
|---|---|
| suffix | The model name suffix: `NAME-suffix` is served. Lower-case letters and digits, each used once. |
| source repository, revision, file | Where the publisher's file is: `https://huggingface.co/REPOSITORY/resolve/REVISION/FILE`. The revision is the full 40-digit commit. |
| source sha256 | The publisher's file must have it; a different file stops the setup. |
| kind | `edit`: a published low-rank edit (`Q`, strengths) in an `.npz`. `bank`: a bank of one direction per layer in an `.npz`. |
| parameters | `-` for an edit. For a bank, `alpha=A,layers=LO-HI,norm-restore=row`. |
| built sha256 | The file built from the source and the checkpoint must have it; a different file is removed and stops the setup. |

At most 4 lines, the engine's slot count. Setup does the following for each line:

1. If `~/dsgb10/ablit/SUFFIX.bin` exists with the built sha256, it is kept and nothing is downloaded.
2. Otherwise the source file is downloaded once, on one connection, into `~/dsgb10/ablit/source/SUFFIX/` (kept when it is already there with the right sha256), and checked.
3. `tools/ablit/make_ablit.py` builds the file from the source and the local checkpoint (a few minutes), and the result is checked.
4. `pico.env` gets one `--ablit FILE` per line in `ENGINE_ARGS` and one `--ablit-alias SUFFIX` per line in `FRONT_ARGS`, from the same list in the same order, so slot
   `n` and alias `n` always agree. The start helper copies `~/dsgb10/ablit/*.bin` to the workers.

Setup's last step asks every alias a question and checks that the answer carries the name that was asked.

### When a variant changes

A conversation made under a variant holds the state that variant's edit produced, and the SSD cache keeps conversations across
restarts and new builds. So the engine hashes every `--ablit` file as it loads it and sends one fingerprint of the loaded set
(the files and their order) in `CAPS`; its start prints it (`model: abliteration variants 2, fingerprint ...`). The front end's
session table keeps the fingerprint its variant conversations were made under, in a small file beside the saved table
(`<table>.variants`). At every engine connect, another fingerprint, or a table that has none (one saved by an earlier build),
makes the table forget its variant conversations; the stock model's stay. A replaced file, a variant added or removed, or the
lines of `deploy/ablit.conf` in another order therefore start each variant's conversations afresh, and never continue one under
an edit it was not made with.

### Adding a variant

1. Find the publisher's file and pin it: the repository, the full commit of the revision, and the sha256 of the file.
2. Choose its kind. An edit needs `Q` and `scales` arrays as in mrfakename's file; a bank needs `direction__boundary__ffn_input` (`[40][5120]`, one direction per layer; the tool normalises each) and, optionally,
   the matching `valid_mask__...`. A direction is one `[5120]` vector (SEAL's `direction_r.npy`, for one) applied to every writer
   of the chosen layers, and makes a bit-2 file; setup's `deploy/ablit.conf` builds edits and banks only, so a direction's file is
   built by hand (below) and installed beside the others. An edit is read from `.npz` only; a bank from `.npz` or `.safetensors`;
   a direction from `.npy`, `.npz` or `.safetensors`; an `.npz` or `.npy` is never unpickled.
3. Build it once by hand (below), and note the built file's sha256. A bank's build reads `wo_b` of the edited layers from the checkpoint: from the Hub it is about 1 GB, over one connection.
4. Add the line to `deploy/ablit.conf`, after the existing ones (the slot order is the file's order, and an existing alias keeps its slot only if the lines before it do not change).
5. Tell `docs/setup.md` and this page the new file's sha256: `deploy/test_deploy.py` checks that both name it.

To build a file by hand, outside setup, run in `ds41f-4xgx10-switchless/` with a Python that has numpy (setup's is
`~/dsgb10/ablit/python/bin/python`):

```bash
python3 tools/ablit/make_ablit.py --edit abliteration-edit.npz --ckpt ~/dsgb10/model --out ablit.bin
python3 tools/ablit/make_ablit.py --bank bank.npz --alpha 4.0 --layers 14-39 --norm-restore row --ckpt ~/dsgb10/model --out derisked.bin
python3 tools/ablit/make_ablit.py --direction direction_r.npy --alpha 1.0 --layers 0-39 --out lessthink.bin   # bit 2: one direction on wo_b and the summed expert output, no checkpoint
# or straight from the Hub, reading only the tensors it needs (the 40 shared-expert w2 tensors, about 470 MB, or the 26 wo_b tensors and their scales, about 1 GB):
python3 tools/ablit/make_ablit.py --edit abliteration-edit.npz \
    --hf deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 --out ablit.bin
```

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
- **v2** (`flags` bitmask: `1` = per-layer `Q`, `2` = per-layer row-scale `R`, `4` = full FFN output projection):
  - `Q`: `f32 [layers][dim][k]` when bit 0 is set, else shared `f32 [dim][k]`.
  - `scales`: `f32 [layers][2]`.
  - `G`: `f32 [layers][inter][k]` when bit 2 is **clear** (omitted when bit 2 is set).
  - `R` (when bit 1 is set): `f32 [layers][dim]`, static per-row L2 norm-restoration factor `‖W_stock[i]‖₂ / ‖W_proj[i]‖₂` applied to `wo_b`'s output (`y'_i = R[L][i] * (y_i - s Q_L[i] (Q_L^T y))`). Because `diag(R_L) (I - s Q_L Q_L^T)` is linear, it commutes with TP=4 all-reduce and runs in the same single `k_rows` kernel without FP8 weight requantization.
  - Full FFN output projection (bit 2, `kFlagFfnAll`): `scales[L][1]` projects `Q` out of the combined FFN output (`ymoe` in decode/wide, `sub` in prefill — covering both shared and all routed experts simultaneously) directly via `k_rows`, with no `G` matrix or prefill all-gather.

## What the engine does

- wo_b is row-parallel: each rank's partial sum is full length before the all-reduce, so each rank projects its own
  partial (model.cu `attention`) and the sum is the projected sum.
- The shared expert's output is added inside the MoE kernels to the routed experts' sum, so it is projected through its
  input: `Q^T (W2 h) = G^T h`, where h is the shared expert's activations as the MoE kernels left them (`moe_routed`'s workspace,
  `moe_prefill_shared` for the wide steps and prefill). The kernels reading h and correcting the MoE's partial run
  after the MoE (model/ablit.cu); the MoE kernels are unchanged.
- Prefill (a chunk is one session's): attention's sums are projected on each rank's own rows; the shared expert's dot
  products of every row are all-gathered (8 bytes per row) and each rank corrects its rows. CED's replay goes through the
  same code.
- For the full FFN output (bit 2): decode edits each rank's fp32 expert partial before the all-reduce, prefill edits the bf16 sum after it. The
  edit is the same linear map, but the roundings differ, so an edited row's bits differ between the two paths (a stock row's do not: it is never
  touched). The two call sites are separate (`model.cu` and `prefill.cu`), and `ablit_ffn_test.py` checks both. The other edits' call sites
  were not compared.
- A row's variant slot is its session's `Sampling::ablit` (`0` = stock, `1..4` = loaded `--ablit` slot, encoded in `kFlagAblit` + bits 16..19 of `SubmitFlags`).
  One kernel launch per active layer reads the slot table and serves mixed batches of stock and all loaded variants in the same captured graph; a
  row at slot 0 keeps its bits. Prefill skips the edit's launches when the chunk's session is at slot 0.
- Without `--ablit` nothing is launched.

Cost (estimated, not timed on its own): with `--ablit` on, one launch per active site and layer and step regardless of
how many slots are loaded (up to 4), each a few microseconds; an edited row reads its 5,120 values once more.

## Tests

`model/tests/ablit_test` (one GB10): v1 per-rank G slices; v2 per-layer Q + per-row R loading; simultaneous mixed batches of stock (slot 0), v1 (slot 1), and v2 (slot 2) against a double-precision reference; rows at slot 0 bit for bit; prefill paths for both v1 and v2; bit 2 (full FFN output) in decode and prefill, in a shared-expert batch where only its exclusion keeps the edit off its rows, and combined with bits 0 and 1 in slot 4; a bit-2 file with a G section refused; a bit-2 file's fingerprint, which changes with its header or any value. `tools/ablit/tests` (host, no GPU): make_ablit's files read back as the engine reads them, `--direction` included.
