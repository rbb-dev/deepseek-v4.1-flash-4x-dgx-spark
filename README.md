<h1 align="center">DeepSeek-V4.1-Flash-1214 on four DGX Sparks</h1>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
    <img src="assets/header-light.svg" width="100%" alt="Context up to 4M tokens, 31.7M tokens of KV cache, prompts at 17,160 tokens/s, and Token Generation for 1, 4, 8, 16 and 32 users">
  </picture>
</p>

<sub>* <b>Speed profile:</b> an optional mode inherited from the upstream project and kept for legacy reasons. With several concurrent requests it uses a faster, approximate calculation, so a reply can vary with the other requests being served. It is off by default and not recommended. <a href="docs/how-it-works.md#exact-replies">Details</a></sub><br>
<sub>† <b>KV cache:</b> with <code>--pool-free-gib 3</code>. The default holds 27.5M tokens.</sub>

<p align="center">
  <a href="#performance">Performance</a> · <a href="#features">Features</a> · <a href="#quick-start">Quick start</a> · <a href="docs/README.md">Documentation</a> · <a href="#credits">Credits</a>
</p>

A multi-user inference server for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on four
NVIDIA DGX Sparks. Native FP8/MXFP4 weights, OpenAI and Anthropic compatible APIs, image and video input, and up to 4M tokens of
context.

## Performance

Four Dell Pro Max GB10, tokens/s. [How it was measured](docs/benchmarks.md)

### Prompt Processing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prompt-processing-dark.svg">
  <img src="assets/prompt-processing-light.svg" width="100%" alt="Prompt Processing: 32K tokens at 16,793 tokens/s, first token after 1.9 s; 128K tokens at 17,160 tokens/s, first token after 7.5 s; 256K tokens at 17,025 tokens/s, first token after 15.0 s; 512K tokens at 16,566 tokens/s, first token after 30.9 s; 1M tokens at 15,668 tokens/s, first token after 63.8 s; 2.05M tokens at 14,096 tokens/s, first token after 145.4 s; 4M tokens at 11,868 tokens/s, first token after 337.0 s">
</picture>

### Token Generation after a long prompt

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/long-context-dark.svg">
  <img src="assets/long-context-light.svg" width="100%" alt="Token Generation of one user after a long prompt, tokens/s: Short prompt: chat 95.3, code 168.9; 1M: chat 92.1, code 165.0; 2.05M: chat 94.4, code 157.4; 4M: chat 90.0, code 152.4">
</picture>

### Long prompts alongside other users

| Long prompt beside | Prompt | First token | Longest pause for the others |
|:--|--:|--:|--:|
| 4 users | 191K | 16.2 s | 0.51 s |
| 16 users | 209K | 22.9 s | 0.57 s |

## Features

- **OpenAI and Anthropic APIs.** Chat Completions, Responses and Messages on one port, with reasoning, tool calls and log-probabilities.
- **Up to 4M tokens of context.** Windows of 1M, 2M and 4M tokens open on demand.
- **32 concurrent sessions.** Continuous batching with a bounded wait for every request.
- **Dynamic Drafting.** Speculative decoding that measures its own step times and draft acceptance while serving, and adjusts to the
  workload.
- **Persistent prompt cache.** Conversations are kept in memory and on SSD, and survive restarts, crashes and upgrades.
- **Reproducible output.** A greedy or seeded request returns the same tokens alone or in a batch.
- **Images and video.** Up to 600 images per request, encoded on the same four systems.
- **Loop Repair.** Detects a reasoning loop and continues with an answer.
- **Runtime abliteration.** Optional model variants, served from the same weights.
- **Dashboard.** Live throughput, cache, system health, engine settings, fans and GPU clock.

![The dashboard with eleven sessions running](assets/dashboard.gif)

## Requirements

| | |
|:--|:--|
| **Systems** | 4 × NVIDIA GB10 (DGX Spark, Dell Pro Max GB10 or similar) |
| **Network** | 200 GbE switch with RoCE v2 and priority flow control, one port per system ([configuration](NETWORK.md)) |
| **Storage** | First system: 510 GB for the checkpoint and 590 GB of free space during setup. Every system: 130 GB for the weights and up to 512 GiB for the cache |
| **Software** | DGX OS 7 or Ubuntu 24.04, NVIDIA driver 580, CUDA 13.0, Docker |
| **Access** | SSH from the first system to the others, passwordless `sudo` |

The complete list is in the [setup guide](docs/setup.md#1-what-you-need).

## Quick start

Run these commands on the first system, after setting up the [network](NETWORK.md).

1. Download the checkpoint:

   ```bash
   python3 -m venv ~/hf-cli && ~/hf-cli/bin/pip install -U huggingface_hub
   ~/hf-cli/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522
   ```

2. Clone the repository and enter your host names and addresses:

   ```bash
   git clone https://github.com/rbb-dev/deepseek-v4.1-flash-4x-dgx-spark.git
   cd deepseek-v4.1-flash-4x-dgx-spark
   cp deploy/setup.conf.example deploy/setup.conf
   ```

3. Install. The script checks all four systems, builds the engine, prepares the weights and starts the services, in about 25 minutes:

   ```bash
   deploy/setup.sh
   ```

4. Send a request:

   ```bash
   curl http://localhost:8000/v1/chat/completions \
     -H "Authorization: Bearer $(cat ~/dsgb10/api-key)" \
     -H "Content-Type: application/json" \
     -d '{"model": "deepseek-v4.1-flash-1214", "messages": [{"role": "user", "content": "Hello"}]}'
   ```

The dashboard is at `http://<first system>:8000/dashboard`. For upgrades, see [Operations](docs/operations.md#upgrade).

**Let the engine start first.** The engine claims its memory once, at startup, and runs fastest when that memory is contiguous. Anything that runs before it can fragment the memory, which slows the engine down and can leave less room for the KV cache. For full speed:

- Reboot all four nodes after the installation. The engine then starts automatically.
- Start other services only once the engine is up, on every node. On the first node, a systemd user service can wait for it with `After=pico-engine.service` ([details](docs/operations.md#other-services-on-the-nodes)).
- Reserve enough memory for those services with `--pool-free-gib` in `~/dsgb10/pico.env`. It sets how much memory the engine leaves free on each node: 6.3 GiB by default, 3 GiB in our benchmarks. A higher value means a smaller KV cache.

## Documentation

| | |
|:--|:--|
| [Setup](docs/setup.md) | Installation step by step |
| [Network](NETWORK.md) | Switch and RoCE configuration, with tests |
| [Configuration](docs/configuration.md) | Settings and defaults |
| [API](docs/api.md) | Endpoints, sampling, images, errors, limitations |
| [Operations](docs/operations.md) | Start, stop, upgrade, logs |
| [How it works](docs/how-it-works.md) | Memory, batching, speculative decoding, long prompts, caching |
| [Benchmarks](docs/benchmarks.md) | Methodology, raw results, how to reproduce them |

[All documents](docs/README.md) · [Changes](CHANGES.md) · [Contributing](CONTRIBUTING.md)

## Credits

This project builds on [dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu and
[pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) by Pico (Patrick Moorhead). It includes work from
[ds41-fast](https://github.com/knapcio/ds41-fast), [tu95-dgx-ds4.1](https://github.com/tu95/tu95-dgx-ds4.1),
[MiaAI-Lab](https://github.com/MiaAI-Lab), bonellisystems, [deep-pico](https://github.com/aidendle94/deep-pico) and
[DeepSeek](https://github.com/deepseek-ai/deepseek-recipe). [Full credits](docs/credits.md)

## License

[MIT](LICENSE). Third-party material is listed in [NOTICE](NOTICE).
