# Documentation

**Install and run**

| | |
|:--|:--|
| [setup.md](setup.md) | Installation step by step, first checks, troubleshooting |
| [NETWORK.md](../NETWORK.md) | Switch and RoCE configuration, with tests |
| [configuration.md](configuration.md) | The settings most people change, and the served defaults |
| [options.md](options.md) | Every option of the engine and the front-end |
| [operations.md](operations.md) | Start, stop, upgrade, rollback, logs, fans and GPU clock |
| [dashboard.md](dashboard.md) | The dashboard and its routes |

**Use**

| | |
|:--|:--|
| [api.md](api.md) | Endpoints, sampling, images, errors, limitations |
| [ablit.md](ablit.md) | The `-ablit`, `-derisked` and `-thinkingless` model names, and steering files |
| [thinkingless.md](thinkingless.md) | Steering a variant to think less: capture, solve, serve |
| [benchmarks.md](benchmarks.md) | Results, and how to reproduce them |

**How it works**

| | |
|:--|:--|
| [how-it-works.md](how-it-works.md) | The whole engine on one page |
| [store.md](store.md) | The memory store and its size |
| [split.md](split.md) | Conversations on the SSDs |
| [engine.md](engine.md) | Sessions, the disk tier, contexts past 1M, the Engram cache, file formats |
| [interleave.md](interleave.md) | Long prompts alongside other users |
| [batching.md](batching.md) | Shared steps, drafting, exact replies, the speed profile |
| [vision.md](vision.md), [media.md](media.md) | Images and video: the path of an image, the media worker, the encoder |
| [protocol.md](protocol.md) | The frames between the front-end and the engine |
| [kernel-trims.md](kernel-trims.md), [ring.md](ring.md), [layout.md](layout.md) | Kernels, the RoCE ring, the weight files |
| [tests.md](tests.md) | Every test and how to run it |

Changes: [CHANGES.md](../CHANGES.md). The work this project builds on: [credits.md](credits.md).

## Repository layout

| Path | Contents |
|---|---|
| `ds41f-4xgx10-switchless/engine/` | The engine (C++/CUDA): `server/`, `model/`, `kernels/`, `comm/` (the RoCE ring), `vision/`, `engram/`, `weights/`. |
| `ds41f-4xgx10-switchless/frontend/` | `dsfront` (Rust): the APIs, the dashboard, the session table. |
| `ds41f-4xgx10-switchless/tools/` | The media worker (`vision/`), the abliteration file (`ablit/`), the confidence network (`stack4/`), `gpu-clock`, bench helpers. |
| `deploy/` | `setup.sh`, the settings and fleet file examples, the systemd units, `pico-ctl.sh`, `pico-memlimit`, `fabric-xfer`. |
| `docs/` | These documents. |
| `network/`, `NETWORK.md` | The switch and Spark network configuration. |
| `tools/bench/` | The benchmark client and the runs behind [Benchmarks](benchmarks.md). |
| `assets/` | The README's header, charts and dashboard recording. |
| `altar1-4xgx10-switchless/` | pico-dgx-ds4's separate engine for AikidoSec/altar-1. Not used here: nothing in this repository builds, installs or serves it. |

The engine's folder keeps its upstream name; it runs with a switch or as a cabled ring. Engine and front-end paths in these documents are relative
to it. Its own `docs/` folder and [`README-pico.md`](../README-pico.md) are pico-dgx-ds4's and describe that engine.
