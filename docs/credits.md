# Credits

The work this project builds on, and what comes from where. Licences and files: [NOTICE](../NOTICE).

- **[dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu** (MIT): the engine, its kernels, the RoCE ring and the drafter.
- **[pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) by Pico (Patrick Moorhead)**: multi-user serving, the 1M
  context, the wide step, the disk tier and kept sessions, the confidence network, the certified head, the balanced
  reduce-scatter (`DSGB10_RING_RSBAL`), the prefill tuning (`DSGB10_PF_TUNE`), the reuse rule (`DSGB10_REUSE_EXACT`), the MoE
  re-route behind the speed profile (`DSGB10_OEA`) and the prompt-mirror rule behind `DSGB10_COPY_DELTA`, on top of dsgx10. See
  [`README-pico.md`](../README-pico.md) for both and the ideas they drew on (DeepSeek's DSpark, Carryover Drafting, certhead,
  CSV-Decode, FR-Spec, TVP).
- **Pull requests #4 to #6 to pico-dgx-ds4 by [MiaAI-Lab](https://github.com/MiaAI-Lab)** (merged upstream): thinking options
  (`reasoning_effort` validated, `thinking: {"type": ...}` read, `--thinking` for a default of on), up to 100 images in one chat
  request, and video input through timestamped frame sampling.
- **bonellisystems**: the MXFP4 kernels of the head, the draft model and the shared expert (all
  from shan-krish/pico-dgx-ds4); the design of the prompt attention split by tokens (`DSGB10_PF_DP`) and the idea behind the L2
  prefetch control (`DSGB10_L2PF_SKIP`).
- **[SmallTide](https://github.com/raspy135/SmallTide) by raspy135** and **[cohorra-ds41-fast](https://github.com/Cohorra/cohorra-ds41-fast) by Cohorra** (MIT): the idea of drafting from the pattern of the last records.
- **[ds41-fast](https://github.com/knapcio/ds41-fast) by knapcio** (MIT): the way a prompt's passes run: two at a time with one read of the
  experts, their sums by bands of columns in the L2 cache, and passes that pause between layers for the sessions that decode;
  [`NOTICE`](../NOTICE) lists the files.
- **[tu95-dgx-ds4.1](https://github.com/tu95/tu95-dgx-ds4.1)** (MIT): the DeepSelect kernels, the all-gather under the shared
  expert and other kernel forms; [`NOTICE`](../NOTICE) lists each.
- **[deep-pico](https://github.com/aidendle94/deep-pico) by aidendle94** (MIT): the idea of the sampler's last block exchanging a whole row when the
  candidates do not reach the cut.
- **[local-llm](https://github.com/evanwtf/local-llm) by evanwtf**: the idea to hold spare memory while the weights are read (`docs/connectx-slowdown.md` there).
- **xCreate**: the idea behind Loop Repair, from the Inferencer app's "Thinking Detection", "to stop thinking loops and gracefully
  continue the response" (Inferencer 2.2.2).
- **The coding agent pi** (MIT): its system prompt, tool definitions and tool texts in the agentic edit bench; `NOTICE` lists
  this and the other third-party material.
- **DeepSeek**: DeepSeek-V4.1-Flash and its DSpark drafter; reference code and chat encoding under MIT (see [`NOTICE`](../NOTICE)).
- **[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) by DeepSeek** (MIT): the request conversion, prompt rendering
  and reply events of all three APIs; vendored with its encoding crate in `frontend/vendor/`.
- **[DeepSeek-V4.1-Flash-1214-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated)** by mrfakename
  (MIT): the published abliteration edit (`abliteration-edit.npz`) that `tools/ablit/make_ablit.py` turns into `~/dsgb10/ablit/ablit.bin` at setup.
- **[ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/main/THINKINGLESS.md)** by wojo and `@maybegrim` (Apache-2.0): the zero-training Weight-Space Programming "Thinkingless" steering design, bucket layout, and closed-form null-space ridge solver behind `-thinkingless` (`docs/thinkingless.md`).
- **[DeepSeek-V4.1-Flash-1214-DERISKED-FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)** by Blackfrost Research
  (MIT): the edit behind the `-derisked` name, whose change to the original weights [`deploy/ablit/derisked-v2.npz`](../deploy/ablit/README.md) holds; and the direction banks and the projection method that `make_ablit.py --bank` follows.
- **[dgx-spark-fan-control](https://github.com/christopherowen/dgx-spark-fan-control)** by christopherowen: the fan driver and
  daemon that apply the dashboard's fan profiles on each Spark (outside this repository); `dgx-fan-fleet` is from
  [rbb-dev/dgx-spark-fan-control](https://github.com/rbb-dev/dgx-spark-fan-control), built on it.
