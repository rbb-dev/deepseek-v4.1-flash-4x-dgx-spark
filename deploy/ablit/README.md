# The edits behind the abliteration variants

`deploy/setup.sh` builds the `-ablit` and `-derisked` variants from the two files here ([docs/ablit.md](../../docs/ablit.md)).

## abliteration-edit.npz

The edit of mrfakename's
[DeepSeek-V4.1-Flash-1214-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated), the publisher's own file, unchanged, from
revision `3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7`.

**Credits.** The edit is mrfakename's work, made with [Lucid](https://github.com/fakerybakery/lucid) and published under the MIT License on DeepSeek's
DeepSeek-V4.1-Flash-1214, also MIT. Their license file is [LICENSE-abliteration-edit](LICENSE-abliteration-edit).

sha256 `a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4`

| Array | Shape | |
|---|---|---|
| `Q` | [5120][2], float32 | the basis of the removed subspace |
| `scales` | [40][2], float32 | the strength per layer, for `attn.wo_b` and `ffn.shared_experts.w2` |

In every layer 0 to 39 both matrices become `W - s Q Q^T W`.

## derisked-v2.npz

What the second version of Blackfrost AI's
[DeepSeek-V4.1-Flash-1214-DERISKED-FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) changes in the original
model.

**Credits.** The edit is Blackfrost AI's work (Curvature-Weighted Domain Weight Modification; [blackfrostai.com](https://blackfrostai.com)), published
under the MIT License on DeepSeek's DeepSeek-V4.1-Flash-1214, also MIT. This file only writes their published change down in a small form. Their license
file is [LICENSE-derisked-v2](LICENSE-derisked-v2).

### Contents

sha256 `36ec8c17a4ed56d981a0f766c0e961bc495758246f75be5268f31816b59116c4`

| Array | Shape | |
|---|---|---|
| `layers` | [24] | 14 to 37 |
| `wo_b_output_direction` | [24][5120], float64 | q, of length 1 |
| `wo_b_input_vector` | [24][8192], float64 | z |

In each of these layers `attn.wo_b` becomes `W + q z^T`. Nothing else in the model changes.

### How it was made

From two public models only: `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaad349c28fa53ee02584ff0b48c1728522` and
`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` at `492de51351f7e1c579df7a09a947a4c27e98e1e3`.

1. Both models were compared tensor by tensor. Only `attn.wo_b` (weights and block scales) of layers 14 to 37 differs.
2. In each layer the difference is one direction on the output times one vector on the input, rounded to FP8 with the sum. The strongest
   component of the difference gives a first q and z.
3. Every stored byte says in which interval the sum lay before it was rounded. q and z were corrected until the sum lay inside the interval of
   every byte and every block scale.

### Checking it

The original model plus this file, rounded as the publisher rounds, gives the publisher's bytes in all 24 layers. To repeat it (numpy, about
2 GB from the Hub for all layers):

```bash
cd ds41f-4xgx10-switchless
python3 tools/ablit/check_update.py ../deploy/ablit/derisked-v2.npz --layers 14-37 \
    --stock deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 \
    --edited Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351f7e1c579df7a09a947a4c27e98e1e3
```

The engine applies `q (z . x)` to the matrix's output at run time, without the publisher's rounding of the sum.
