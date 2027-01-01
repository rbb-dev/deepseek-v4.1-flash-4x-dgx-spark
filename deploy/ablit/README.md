# The source files of the abliteration variants

The files of this directory are the source files of the variants `deploy/ablit.conf` lists, built by `deploy/setup.sh` into
`~/dsgb10/ablit/<suffix>.bin` ([docs/ablit.md](../../docs/ablit.md)).

## derisked-v2.npz

What the second version of Blackfrost AI's
[DeepSeek-V4.1-Flash-1214-DERISKED-FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) changes in the original
model. `deploy/setup.sh` builds the `-derisked` variant from it ([docs/ablit.md](../../docs/ablit.md)).

**Credits.** The edit is Blackfrost AI's work (Curvature-Weighted Domain Weight Modification; [blackfrostai.com](https://blackfrostai.com)), published
under the MIT License on DeepSeek's DeepSeek-V4.1-Flash-1214, also MIT. This file only writes their published change down in a small form. Their license
file is [LICENSE-derisked-v2](LICENSE-derisked-v2).

## Contents

sha256 `36ec8c17a4ed56d981a0f766c0e961bc495758246f75be5268f31816b59116c4`

| Array | Shape | |
|---|---|---|
| `layers` | [24] | 14 to 37 |
| `wo_b_output_direction` | [24][5120], float64 | q, of length 1 |
| `wo_b_input_vector` | [24][8192], float64 | z |

In each of these layers `attn.wo_b` becomes `W + q z^T`. Nothing else in the model changes.

## How it was made

From two public models only: `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaad349c28fa53ee02584ff0b48c1728522` and
`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` at `492de51351f7e1c579df7a09a947a4c27e98e1e3`.

1. Both models were compared tensor by tensor. Only `attn.wo_b` (weights and block scales) of layers 14 to 37 differs.
2. In each layer the difference is one direction on the output times one vector on the input, rounded to FP8 with the sum. The strongest
   component of the difference gives a first q and z.
3. Every stored byte says in which interval the sum lay before it was rounded. q and z were corrected until the sum lay inside the interval of
   every byte and every block scale.

## Checking it

The original model plus this file, rounded as the publisher rounds, gives the publisher's bytes in all 24 layers. To repeat it (numpy, about
2 GB from the Hub for all layers):

```bash
cd ds41f-4xgx10-switchless
python3 tools/ablit/check_update.py ../deploy/ablit/derisked-v2.npz --layers 14-37 \
    --stock deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 \
    --edited Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351f7e1c579df7a09a947a4c27e98e1e3
```

The engine applies `q (z . x)` to the matrix's output at run time, without the publisher's rounding of the sum.


## thinkingless-L20-31.npz

A rank-1 zero-training steering file (`kind steer`, v2 bit 4: [docs/thinkingless.md](../../docs/thinkingless.md)) that trims late
overthinking in `DeepSeek-V4.1-Flash-1214` while staying silent on prompts, early reasoning and final answers. `deploy/setup.sh` builds
the `-thinkingless` variant from it.

sha256 `2b13704ddaaa52b9317d9cb70777e59f8ac4a067f041eabd715ab521494119e2`

| Array | Shape | |
|---|---|---|
| `layers` | [12] | 20 to 31 (leaves layers 36-39 untouched for DSpark's target layers 37-39) |
| `ffn_output_direction` | [12][5120], float32 | unit closing direction `q` per layer |
| `ffn_input_direction` | [12][5120], float32 | null-space ridge query `k` per layer |
| `scales` | [12], float32 | per-layer strength `alpha` (5.91 to 9.51) |

**Credits.** Method, bucket layout, and closed-form WSP formulation adapted from [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/main/THINKINGLESS.md) (Apache-2.0, `@maybegrim`), building on AlphaEdit (arXiv:2410.02355), AlphaSteer (arXiv:2506.07022), and MIT CSAIL WSP.

**How it was made.** Solved on four DGX Sparks from the official `DeepSeek-V4.1-Flash-1214` checkpoint (50 disjoint calibration traces,
121,534 tokens across coding, maths, debugging, systems analysis and physics, captured under `--exact` with `DSGB10_STEER_CAPTURE` and
solved with `tools/thinkingless/solve_wsp.py`, out-of-sample selectivity `val_sel` 6.0-8.6x and `val_cls` 8.1-10.7x across L20-31).

**Measured (32 held-out tasks, `T=0`, `c=8`, 4x GB10):** `-50.5%` reasoning tokens (34,278 to 16,965), `2.01x` faster end-to-end
(180.9 s to 90.0 s), 27/28 core + 4/4 controls (no-think, JSON, tool call, no-tool), DSpark draft acceptance `81.55% -> 82.11%`. An
orthogonal random control of the same norm on the same layers made reasoning `+57.9%` longer (54,143 tokens, `0.85x`, 26/28).
