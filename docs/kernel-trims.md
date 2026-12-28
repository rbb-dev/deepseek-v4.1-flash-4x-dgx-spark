# Kernel changes

Seven changes to the prefill and decode kernels: the prefill MoE up kernel as producer and consumers, the down kernels, the down
kernel with a mover warp, decode attention key prefetch, the decode GEMVs' second weight batch, the certified head for
sampled rows, and the MoE kernels' whole-word weight expansion. None changes an operand, an accumulation order or a rounding, so every output is bit for bit the reference
kernel's, except the certified head, which keeps every token but not every logit (section 5).

"Reference kernels" below are pico-dgx-ds4's, without these changes.

## 1. Prefill MoE down and fused down: loop interchange, uniform `mt`

`engine/kernels/prefill.cu`: the `compute` lambda of `k_moe_down_p` and the unrolled step loop of `k_moe_down_g`.

How it works. For each 32-k block (`u`, `blk`) the four weight operand pairs and their scale bytes are expanded once
(12 registers), then each m16 tile loads its activation quad once (four 32-bit shared loads straight into the quad
registers) and issues its four MMAs; the tile loop exits through a `break` on `mi >= mt`, uniform per CTA. One
activation quad (4 registers) is live at a time; with the weight pairs outermost, four quads (16 registers) would stay
live across them, and the compiler would rebuild the quad before every MMA (four `MOV`) and re-derive `mi < mt` after
it (`PLOP3`).

Why it is exact. An accumulator `acc[mi][j]` receives exactly one MMA per (`u`, `blk`) step, in step order, with the
same A fragment (the same shared-memory bytes), the same expanded B pair, the same A and B scale bytes. The
accumulators are independent of each other, so changing the order in which they are issued changes no value. The
shared-memory addresses are the ones the two `uint2` loads read (`+0`, `+4`, and the same at row `r + 8`).

## 2. Decode attention: the next block's keys are fetched during this block's math

`engine/attn/sparse_attn.cu`, `attn_kernel`.

How it works. `fetch(bk)` holds the loop's gather (positions, then every key's codes and scale), and the loop is
software-pipelined: the first live block is fetched before the loop; each iteration waits at the barrier, writes
`kvalid` from the saved positions, dequantises the fetched codes into `ks` (arithmetic untouched), then calls `fetch`
for the next live block, whose loads are in flight during the scores, softmax and PV. The skip test for window blocks
past the row's window is in `skipped` / `first_live`, the same predicate as the reference's, so the same blocks run in
the same order. The codes of a compressed block (8 bytes per lane) are held in `.x`, `.y` of the same `uint4` array as a
window block's 16 bytes.

Why it is exact. Only the time at which loads are issued moves. The bytes read are the same (`win.kv`, `win.sc`,
`ckv.kv`, `ckv.sc`, `a.topk`; all read-only inside the kernel and complete before `pdl_wait`), the dequantisation
code is the same statements on them, and the QK, max, sum and PV code is not touched, so keys, scores, maxima, sums,
the 64-key block order and the split order are the reference kernel's. `kvalid` is written after the top barrier, so
the previous block's reads of it are done; `my_kp` is only overwritten after `kvalid` has taken it.

Registers: 247 (one CTA per SM by shared memory, about 86 KB), `LOCAL = 0`.

## 3. Prefill MoE up kernel: one warp moves the data, the others compute (`k_moe_up_ws`)

`engine/kernels/prefill.cu`: `k_moe_up_ws<C, KU, S, H, CS>`, the default up kernel of passes under 4,096 rows
(`kUpPipeRows`). Passes of 4,096 rows or more run `k_moe_up_pipe`; `PrefillTuning::upk` 0 runs `k_moe_up_p`. `engine/kernels/tests/bench_kernels.cu`: the `upws` mode.

What it does. A CTA is C consumer warps and one producer warp. The producer moves each chunk of 128 k (the tile's
activation rows and their scales, the consumers' w1 / w3 rows and scale words, or under the 1-bit scale code the
code words) global -> shared into a ring of 2 stages with `cp.async`, and an `mbarrier` per stage counts the copies
(`cp.async.mbarrier.arrive.noinc`); the consumers wait on the stage, compute it, and release it on a second
`mbarrier`. There is no block-wide barrier in the k loop and no weight held in registers ahead of use. Each consumer
warp computes the same n16 group of w1 and w3 that a warp of `k_moe_up_p` computes, with the same MMAs in the same
order into each accumulator and the same epilogue: the outputs are the same bits. A chunk whose 4 m16 tiles all have
rows (most tiles of a long chunk) runs a copy of the loop without a branch between the MMAs, so the next unit's loads
and unpacking interleave with this one's MMAs; a waiting thread sleeps in the barrier (`try_wait` with a suspend hint).

The default shape is 4 consumer warps and 2 stages of 128 k, 2 CTAs per SM.

Exactness. `bench_kernels upws` runs the whole MoE with each shape and compares `y` with `k_moe_up_p`'s bit for bit (uniform and
skewed routes, raw and coded scales, M = 1 to 8,192): identical in all 144 cases. `serve_test --exact` on the engine gives the
same lines and logprobs. A run fails when `y` is flat.

The MMAs take whole scale words: PTX's byte selectors (`{byte-id, thread-id}`) pick the 32-k unit's byte, which
ptxas places in a uniform register.

## 4. Decode GEMVs: the second weight batch before the wait (`DSK_PRE2`)

`engine/kernels/gemv_fp8.cu`, `gemv16.cu` (a template flag `PRE` on `k_gemv_fp8` and `k_gemv16`), `dsk.h`
(`pre2_mask()`). The technique follows a note in pico-dgx-ds4's [engine.md](../ds41f-4xgx10-switchless/docs/engine.md#what-remains-for-15-ms-at-k--1); the kernels
and measurements here are this repository's.

Why. A classic decode GEMV streams its weights through two register buffers: the first batch is requested before the
kernel waits on the one before it (PDL), the next ones after the wait, one buffer ahead of the math. The normed GEMVs
start right after a collective, while DRAM is idle, and each warp has more than one batch to load: wq_a + wkv 10
64-byte steps per warp (3 batches), the router gate 20 (5). From two rows on they run the classic kernels (at one row a
persistent kernel fills a ring before the wait already).

What it does. With `PRE`, the second buffer is requested before the wait too; the loop then skips that one load. The
same loads, the same MMAs in the same order: the outputs are the same bits. Up to 8 rows wq_a + wkv (FP8) and the router
gate (bf16) launch it (wq_b has 2-3 steps per warp and already loads them all before the wait). Only the kernels that take
it without a register spill have it: `cuobjdump --dump-resource-usage` gives the three `PRE` kernels 117-127 registers
and no stack, and leaves every other GEMV kernel's registers and stack as they are. wo_a, whose CTAs run beside the
attention kernel, keeps one batch before the wait. `DSK_PRE2=<mask>`: 1 the FP8 GEMVs, 2 the gate; default 3, 0 none.

Exactness. `engine/server/tests/bit_probe.py` (8 prompts of 2,048 tokens, greedy with drafts, 200 tokens each) gets the same
ids, logprobs and top two with it on and off.

## 5. The certified head for sampled rows

`engine/model/model.cu` (`k_cert_lo`, `k_cert_mask`, `k_cert_check`), `spec.cu` (`k_spec_in`), `impl.h`. The
certified LM head (pico-dgx-ds4's, [stack4.md](../ds41f-4xgx10-switchless/docs/stack4.md), lever 3, `DSGB10_CERT=1`) reads the drafter's FP8 copy of the head for a
coarse logit of every vocabulary row, bounds each row's error rigorously, and runs the exact head kernel only on the
row groups whose upper bound reaches the best lower bound over the ranks: the argmax, and so the token, is the full
head's. This section extends it to sampled rows, which otherwise read the whole head.

What it does. A row sampled at a temperature T up to 1 with no top-k, top-p or top logprobs takes the Gumbel-max
winner of `l / T - log(-log(u))`, `u` hashed from the session's seed, the row's position and the id (`ops::sample`).
That score is monotone in `l`, so the logit bounds give bounds of the score: `k_cert_lo` takes the best lower bound of
the score, `k_cert_mask` keeps a group when a row's upper score bound reaches it (each with another 1e-3 of slack for
the roundings of the division and the noise, which the cert kernels compute with the sampler's hash). The winner always
survives, and its logit comes from the same exact kernel, so the token is the one the full head gives. `k_spec_in`
takes the certified bodies for such rows; `DSGB10_CERT_SAMPLED=0` keeps the full head for them. Above T = 1 the
scores flatten and more of the head survives, so those rows keep the full head.

Exactness. `DSGB10_CERT_CHECK=1` (a development build, `-DDSGB10_DEV=ON`; pico-dgx-ds4's check mode, extended: for a sampled row it compares the scores' winners)
runs the full head beside the certified one on every rank: 27 chat and 27 code requests sampled at T = 1.0 and 18
greedy ones, every row checked on each of the four ranks, 0 mismatches.

## 6. Prefill MoE down kernel with a mover warp (`k_moe_down_ws`)

`engine/kernels/prefill.cu`: `k_moe_down_ws` is selected from 4,096 rows when `DSGB10_PF_TUNE` has no `down` item; `DSGB10_PF_DWS=0`
selects the previous down kernel. The served `DSGB10_PF_TUNE=hc,small,down,sf` has that item (`k_moe_down_g`), so this kernel
does not run as served. One warp moves the next tile into shared memory while the others compute, as in section 3.
`engine/kernels/tests/bench_feed.cu` times it, and `bench_feed --check` compares its output bit for bit with the previous down kernel's.

## 7. The MoE kernels expand each weight word at once (`e2m1x8_split`)

`engine/kernels/common.cuh`: `e2m1x8_split`, used by `engine/kernels/moe.cu` (the decode `k_moe_up` and `k_moe_down` up to 8
rows, the 16-row ones, and the exact shared steps' `k_moe_up_rg`, `DSK_MOE_UPF`) and by `engine/kernels/prefill.cu`
(`k_moe_up_ws`, `k_moe_up_p`, `k_moe_down_p`, `k_moe_down_g`; the mover-warp `k_moe_down_ws` of section 6 keeps its own copy of
the same expansion).

What it does. The tensor cores' e4m3 x e2m1 MMA takes each 4-bit weight in a byte of its own (bits 5:2); the weights are stored
two to a byte, so each 32-bit word of eight weights is expanded into two operand registers before its MMAs. `e2m1x8_split` does this for the whole word with two masked shifts and two byte permutes. `k_moe_down` and
the exact up kernel also hand their scale words to the MMA whole, the byte picked by the instruction's selector
(`mma_e4m3_e2m1_sel`), and read a step's two activation scale bytes as one 16-bit word; `k_moe_up` keeps the shift and mask for
its scales, because the other form makes that kernel spill. The operand registers are the same, so no operand, accumulation order or rounding changes.

Exactness. `test_kernels "" upx`: the split against the two halves on every 32-bit word, with a control that must differ;
`test_kernels "" rg`: each up-kernel form against form 0 and against the 8-row calls, bit for bit; `TK_ONEROW=1 test_kernels "" rg`:
the single request's MoE hashed at 1 to 8 rows, raw and coded scales, with a control; the greedy golden through the prefill
path. `kernels/tests/mma_pad_probe` shows which padding bits of the e2m1 byte the MMA reads: on GB10 bits 1:0 change the product and
bits 7:6 do not.

## Commands to reproduce (on a Spark, engine stopped)

From `ds41f-4xgx10-switchless/` on a Spark, under the ring lock the docs use (`engine/server/ring.sh`) for anything that
needs the ring. Check `nvidia-smi` first (the GPU is shared).

Build (flags are the repo's: `-O3 -lineinfo`, sm_121a, CUDA 13.0):

    cmake -S engine -B engine/build && cmake --build engine/build -j4
    cmake -S engine -B engine/build-attn -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build-attn -j 16

Registers and spills (`LOCAL` must be 0):

    cuobjdump -res-usage engine/build/server/dsgb10_rank | c++filt | grep -A1 -E "k_moe_up_p|k_moe_down_p|k_moe_down_g|k_moe_up<|k_moe_down<|k_moe_up_r16|k_moe_down_r16|attn_kernel"

SASS counts. Dump once, split per function, count instructions, `MOV`, `PLOP3`, `QMMA`, `HMMA`, `LDS`:

    cuobjdump -sass engine/build/server/dsgb10_rank > rank.sass
    awk '/Function :/{f=$3} /^[ \t]+\/\*[0-9a-f]+\*\//{n[f]++; if($0~/ MOV /)m[f]++; if($0~/PLOP3/)p[f]++; if($0~/QMMA/)q[f]++; if($0~/HMMA/)h[f]++}
         END{for(f in n) printf "%s\t%d\tMOV %d\tPLOP3 %d\tQMMA %d\tHMMA %d\n", f, n[f], m[f], p[f], q[f], h[f]}' rank.sass \
      | while IFS=$'\t' read f rest; do printf '%s\t%s\n' "$(echo "$f" | c++filt)" "$rest"; done \
      | grep -E "k_moe_up_p|k_moe_down_p|k_moe_down_g|k_moe_up<1, 4, 4, 0, 1>|k_moe_down<4, 1|k_moe_down<16, 4|k_moe_down_r16|attn_kernel" | sort

(Instruction lines of `cuobjdump -sass` start with `/*0000*/`; the awk counts those. `QMMA` lines count each MMA; the per-MMA
figure is instructions in the loop divided by MMAs: take total over MMAs only as a rough check and compare totals
of the same function in the two builds.) For the reference column take the same dump from a build of the reference
kernels in a separate clean directory.
What to compare: the totals and `MOV` of `k_moe_down_p` and `k_moe_down_g`, and `attn_kernel`
(more loads, `LOCAL = 0`).

Exactness (all bit for bit):

    engine/build/kernels/test_kernels                       # all
    engine/build/kernels/test_kernels "" p_moe              # the prefill MoE variants against the reference, bit for bit (section 1)
    engine/build/kernels/test_kernels "" prefill            # p_fp8, p_16, p_moe
    engine/build/kernels/test_kernels "" moe                # decode MoE (section 7)
    engine/build/kernels/test_kernels "" rows16moe          # the _r16 builds against 8-row calls
    engine/build/kernels/test_kernels "" mcode              # coded against raw scales
    engine/build-attn/attn/slot_tests                       # sparse_attn, several sessions in shuffled slots, vs each alone
    engine/build-attn/attn/attn_tests DATA/l20
    engine/build-attn/attn/attn_tests DATA/long32k    # long decode, compressed blocks
    engine/build-attn/attn/fused_tests                      # index_dense and fused kernels (not touched; run for the sparse_attn calls)

(`DATA` is where the test data was written; it is generated as `engine/attn/README.md` shows, `engine/attn/tests/gen.sh gen_attn.py ...`; `filter` names
and `l2`/`l20`/`long32k` case names are the README's.) Then the engine's golden hashes, from `golden/README.md` ("Checking a build"),
on the built `dsgb10_rank`: `golden/refhash.sh` (the eight runs: tf, k1, nol2pf, fp8, bf16, temp, ced16, ced28). The hashes listed there were made on another checkpoint; on this one run
`EXPECT=0 golden/refhash.sh -- --weights PATH`, which checks the hashes that must be equal. ced16 and ced28 exercise prefill MoE and the attention kernel.

Kernel timing (run the reference build once first, to learn this Spark's run-to-run spread on each bench):

    # sections 1 and 3: prefill MoE down and up at 8192 rows
    PF_M="8192" PF_ROUNDS=11 engine/build/kernels/bench_kernels prefill
    # decode MoE kernel GB/s (section 7) and the scale code
    engine/build/kernels/bench_kernels moe
    engine/build/kernels/bench_kernels mscale
    # decode step at one and six rows
    engine/build/kernels/bench_chain --rows 1 --rounds 30
    engine/build/kernels/bench_chain --rows 6 --rounds 30
    # section 2: attention class at 1k, 16k, 128k and 250k context
    engine/build-attn/attn/bench_attn --detail 1024 16384 131072 262144

(`bench_chain` takes `--rows R --rounds N`; 30 rounds, medians. `bench_kernels` benches rotate
more than 256 MB of weights so nothing is cached. If a path above differs in the build tree, the README's list in
`engine/kernels/README.md` "Build, test, bench" is authoritative.)

Optional, engine stopped: `ncu` metrics `smsp__issue_active.avg.pct_of_peak_sustained_active`,
`smsp__warps_eligible.avg.per_cycle_active`, `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` on
`k_moe_up_p` and `attn_kernel`.

