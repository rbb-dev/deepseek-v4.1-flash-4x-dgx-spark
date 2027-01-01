# deploy/

The files of a served installation: four Sparks on one switch, systemd user units, one settings file. Put each in the place
named on its first lines; [`docs/setup.md`](../docs/setup.md) gives the order and
[`docs/operations.md`](../docs/operations.md) says how to run it.

- `pico.env.example` is `~/dsgb10/pico.env` on rank 0: the paths and addresses of an installation and the settings that differ
  from the served defaults. Every other engine setting is a served default built into the engine ([`engine/server/served.h`](../ds41f-4xgx10-switchless/engine/server/served.h); the README lists them).
- `fleet.conf.example` is the fleet file (`~/dsgb10/bin/fleet.conf`): addresses, RDMA devices, and where each Spark keeps its files.
- `pico-engine.service` runs rank 0 and, through `pico-ctl.sh`, ranks 1-3 on the workers.
- `pico-front.service` runs `dsfront`, the API and the dashboard; it stays up while the engine restarts.
- `pico-media.service` runs the media worker in a container (images and clips), on every Spark.
- `pico-memlimit.service` runs the memory-limit helper (`pico-memlimit/`) on every Spark: it moves the media worker's and the
  front-end's memory limits with the image memory the engine lends. `pico-engine.service` pulls it in with `Wants=`.
- `pico-ctl.sh` is the helper the units call: `prepare`, `ready`, `reap`, `install SRC_TREE`, `status`; `cache` lists each Spark's SSD cache file of every tag (`prepare` prints it before the ranks start) and `drop-tag TAG` removes a finished temporary tag's files on all four Sparks; `tag-files TAG` says whether a tag has files on any Spark.
- `setup.sh` takes four Sparks from the downloaded checkpoint to the served, checked engine, from the facts in `setup.conf`
  (copy `setup.conf.example`; the filled-in copy is not committed). [Quick start](../README.md#quick-start).
- `ablit.conf` lists the abliteration variants setup builds; `ablit/` holds the source files of `-derisked` and `-thinkingless`, with their credits.
- `fabric-xfer/` sends the workers their files over RDMA on both rails, each file read once on rank 0 and every chunk
  checked on arrival (C, libibverbs; its README says how). `setup.sh` builds it and sends the weight files and Engram shards with it.
- `pico-front.service` waits for the addresses it listens on (`ExecStartPre`: [`tools/wait-addr`](../ds41f-4xgx10-switchless/tools/wait-addr),
  at most 120 s): a user unit's `After=network-online.target` orders nothing, so at boot it could start before the LAN or WireGuard
  address was assigned. `pico-ctl.sh install` puts the tool in `~/dsgb10/bin`.
- The GPU clock tool is [`ds41f-4xgx10-switchless/tools/gpu-clock`](../ds41f-4xgx10-switchless/tools/gpu-clock); `pico-ctl.sh install` puts it in `~/dsgb10/bin` and stops if it is missing.

Replace every `<placeholder>` (a user name, an address, a host name) before the first start. `pico-ctl.sh install` copies the
binaries, the clock tool, the helper and the four units into `~/dsgb10/bin` and `~/.config/systemd/user` and starts nothing; the
workers' helper and units come from `deploy/setup.sh install`. The engine encodes
images itself ([`docs/vision.md`](../docs/vision.md)). `engine/server/service.sh` (no systemd) is the other way to run the same engine; use one, never both.
