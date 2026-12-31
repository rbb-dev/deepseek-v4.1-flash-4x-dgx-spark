# Operating it

For an installation made with [setup.md](setup.md). The units and settings are in [`deploy/`](../deploy/README.md). Commands run on rank 0 as the
login that owns `~/dsgb10`.

## Start, stop, restart, status

Four user units: `pico-engine` (rank 0, and ranks 1-3 on the workers through `pico-ctl.sh`), `pico-front` (`dsfront`: the API and the
dashboard), and on every Spark `pico-media` (the media worker) and `pico-memlimit` (the helper that moves the media worker's and the
front-end's memory limits with the image memory the engine lends; `pico-engine` pulls it in with `Wants=`).

| To | Command | What happens |
|---|---|---|
| start everything | `systemctl --user start pico-memlimit pico-media pico-engine pico-front` | `prepare` sets the GPU clock (`tools/gpu-clock`, in the `ds41f-4xgx10-switchless` folder), copies the engine, `fleet.conf`, `cfmlp_cml.bin` and every abliteration file (`~/dsgb10/ablit/*.bin`) to the workers, drops the page cache of every model file and then every Spark's clean cache, has the kernel compact the free memory and switches its [background compaction](#background-compaction) off, checks `MIN_AVAIL_GIB`, starts ranks 1-3; rank 0 loads; `ready` waits for its socket |
| stop the engine | `systemctl --user stop pico-engine` | rank 0 ends the request in flight, writes every conversation to the SSD cache, syncs the files and stops ranks 1-3; `reap` ends what is left on the workers. `pico-front` stays up and holds new requests for `HOLD_S`, then answers 503 with `Retry-After` |
| restart the engine | `systemctl --user restart pico-engine` | a stop and a start; the conversations come back from the SSD cache |
| restart the front-end alone | `systemctl --user restart pico-front` | the engine is untouched; the session table (`run/front.table`) keeps the conversations |
| status | `~/dsgb10/bin/pico-ctl.sh status`, `curl -s http://127.0.0.1:8000/health` | the units' state; `/health` answers `ok` (503 while the engine is not connected), with or without the key |
| stop everything | `systemctl --user stop pico-front pico-engine pico-media pico-memlimit` | The workers' `pico-media` and `pico-memlimit` keep running; stop them on each worker the same way. |

A start takes a few minutes (`journalctl --user -u pico-engine -f`). `pico-engine` restarts itself with a growing delay (10 s, up to
an hour) when rank 0 dies; the delay clears after a start that served. A failed start prints the reason in the journal (the
table below). To keep the units across a reboot: `systemctl --user enable ...` and `sudo loginctl enable-linger <user>` ([setup.md](setup.md#1-what-you-need)).

**Without systemd.** `engine/server/service.sh start | stop | status | restart | forget` runs the same engine under a supervisor
process, with its settings in the environment (the script's header lists them), and the logs in `~/dsgb10/service/logs`. Use one
way on a set of Sparks.

## Other services on the nodes

The engine takes its memory at startup, on all four nodes at the same time. Services that start before it can fragment that memory. Start them after the engine:

- **On the first node**, a systemd user service waits for the engine with `After=pico-engine.service` in its `[Unit]` section. The unit counts as started once the
  engine accepts connections.
- **On the other nodes** there is no engine unit to wait for: the first node starts the engine there. Start services on them from the first node, once the engine is up.
- **Docker containers with a restart policy** and system services start at boot, before the engine. Start them from a user service on the first node instead.

`--pool-free-gib` in `ENGINE_ARGS` of `~/dsgb10/pico.env` is the memory the engine leaves free on each node. Raise it by what the other services need.

## Background compaction

Linux compacts free memory in the background (`kcompactd0`, `vm.compaction_proactiveness`). Beside the engine this takes a CPU core and slows the steps, so
`pico-ctl.sh prepare` sets it to 0 on every Spark, and `reap` puts each Spark's own value back when the engine stops. The value is kept in
`~/dsgb10/run/compaction.was`; one you set while the engine runs stays. It needs the sudo line of [setup.md](setup.md); without it the start goes on and logs
a refusal.

Background: Oracle's [Linux Memory Compaction](https://blogs.oracle.com/linux/linux-memory-compaction-part-1).

## The ring lend

Development jobs that need all four Sparks (`engine/server/run4.sh`, `ring.sh`, tests, benchmarks) take the ring lock
(`RING_LOCK` in the fleet file). With `service.sh`, the service lends the ring to a waiting job once no request has come for
`DSGB10_YIELD_IDLE_S` (600 s) and takes it back when the job ends; a request that arrives during a lend stops the job unless it ran with
`PREEMPT=0` (pico-dgx-ds4's [engine.md, Borrowing the ring](../ds41f-4xgx10-switchless/docs/engine.md#borrowing-the-ring)). **Under the systemd units nothing lends:** stop
`pico-engine` (the units hold no lock), run the job, and start it again. Never run a job while the engine serves:
`engine/server/run4.sh` first stops every `dsgb10_rank` on all four Sparks, the serving one included. It also writes its own binary
and fleet file over those in `~/dsgb10/bin/`, so before the job run `cp ~/dsgb10/bin/dsgb10_rank ~/dsgb10/dsgb10_rank.serving`, and
after it, before the engine starts again, `cp ~/dsgb10/dsgb10_rank.serving ~/dsgb10/bin/dsgb10_rank && cp ~/dsgb10/fleet.conf ~/dsgb10/bin/fleet.conf` (the next start
copies both to the workers).

## Upgrade

1. On rank 0 in the repository: update the sources, rebuild (`cmake --build engine/build -j4`; `(cd frontend && cargo build --release -j4)`:
   4 jobs beside the running engine, whose memory a build with many jobs would take). `deploy/setup.sh` refuses while the engine runs.
2. Put the rebuilt binaries and rank 0's units in place: `../deploy/pico-ctl.sh install "$PWD"` (from `ds41f-4xgx10-switchless`). It enables and starts nothing.
3. What ran is kept for a rollback by that install: when the engine or the front-end binary changes, it copies the running
   `dsgb10_rank`, `dsfront` and `pico.env` to `.prev` first. Installing the same build again keeps those copies.
   An install that was cut off (a full disk, a kill) is run again: the `.prev` copies stay those of what ran before it.
4. A front-end change alone: `systemctl --user restart pico-front`. An engine or settings change: `systemctl --user restart pico-engine`
   (the front-end holds requests meanwhile). The first start copies the rebuilt engine to the workers.
5. Check the start lines, `/health`, one request, and `MemAvailable` on every Spark (more than `--pool-free-gib` at an idle
   engine: [store.md](store.md#what-stays-free)).

**An upgrade with `deploy/setup.sh`** (the engine and the front-end stopped first: `systemctl --user stop pico-front pico-engine`;
setup refuses otherwise) does steps 1-4 itself (its install step keeps the `.prev` copies) and restarts the media workers on the new image.
Its install step also rewrites `~/dsgb10/fleet.conf` and `bin/fleet.conf` from `deploy/fleet.conf.example` and `setup.conf`, keeping no
copy: save your own edits to the fleet file first. Its settings step writes `pico.env`
from the served defaults and keeps the previous file as `~/dsgb10/pico.env.before-setup` (it prints that line): your own changes
(an engine argument such as `--pool-free-gib 3`, an added `--listen`) are not carried over. Put them back after setup
ends, then restart the engine:

```bash
diff <(grep -v '^#' ~/dsgb10/pico.env.before-setup) <(grep -v '^#' ~/dsgb10/pico.env)   # what setup changed
# edit ~/dsgb10/pico.env: your settings back; keep setup's new values (MEDIA_IMAGE, new defaults)
systemctl --user restart pico-engine
```

What an upgrade changes for stored data:

- **The SSD cache survives an upgrade.** New files are made only when a version number in the file's header was raised (the cache format or the
  model's results; a raised image-encoder number drops only conversations with images), when the drafts are switched on or off (`--no-spec`), or
  with `--cache-wipe`. When a start has less room than the files need, it cuts them and drops only the conversations past the cut; a later
  start with room grows them back. `pico-ctl.sh cache` shows what every tag's files take on each Spark and what the next start will do, and
  `pico-ctl.sh drop-tag TAG` removes a finished temporary tag's files. After another checkpoint, start once with `--cache-wipe` in `ENGINE_ARGS` and
  remove it afterwards: the cache does not look at the weights. A changed abliteration file needs none ([ablit.md](ablit.md#when-a-variant-changes)).
- **Rank files have a version.** An engine refuses a file of another version; cut the files again with `dsw_convert` ([setup.md, 5.1](setup.md#5-the-files-each-spark-needs)),
  and the vision files with `dsw_convert --vision`. Engram shards and the hash map change only when the checkpoint does.
- **The workers' files.** `pico-ctl.sh install` puts only rank 0's files in place. A release that changes the media worker
  (`tools/vision`), the memory-limit helper (`deploy/pico-memlimit`) or a worker's unit needs them on every Spark: stop the
  front-end and the engine, then `deploy/setup.sh install media units start` (the helper and units to the workers, the worker image
  built and sent to every Spark under the `MEDIA_IMAGE` that `pico.env` names, each worker's `media.env` pointed at it, the units
  reloaded and enabled, every worker and helper restarted, the engine started). For a changed worker, put another tag in
  `MEDIA_IMAGE` first.
- **An added or changed engine argument** goes in `ENGINE_ARGS` in `pico.env`, a `DSGB10_*` setting as `--setenv NAME=VALUE` there (a
  line of its own reaches rank 0 only). Change a copy table (`copy-T.txt`) on every Spark at the same path before the restart; the
  files of `ablit/` change on rank 0 only.

## Rollback

`pico.env.prev` is the settings file of the last install that changed a binary: after an edit of `pico.env` alone, keep your own
copy of the file before it. Restoring the three kept copies (step 3 of the upgrade) rolls back:

```bash
systemctl --user stop pico-front pico-engine
cp ~/dsgb10/bin/dsgb10_rank.prev ~/dsgb10/bin/dsgb10_rank
cp ~/dsgb10/bin/dsfront.prev ~/dsgb10/bin/dsfront
cp ~/dsgb10/pico.env.prev ~/dsgb10/pico.env
systemctl --user start pico-engine pico-front
```

`prepare` copies rank 0's engine binary to the workers at every start, so rank 0's copy is the only one to restore. The SSD cache
files stay as they are: an older engine reads them unless a newer one raised a version number in their header, in which case it makes
new files. Rank files of another version need the engine that reads that version, or cutting again. The units, scripts, memory-limit
helper and media worker are not kept: if a release changed them, check out the older sources and run the upgrade from them.

## Logs

| Where | What |
|---|---|
| `journalctl --user -u pico-engine` | rank 0's output: the start tables, `chunk pool:`, `memory:` lines, `serve:` lines, `ready after N s` |
| `journalctl --user -u pico-front` | the front-end: requests refused or held, fan and clock changes |
| `~/dsgb10/logs/rank.<r>.log` (ranks 1-3, on each worker) | that rank's output; each start moves the last log to `rank.<r>.<end time>.log` and keeps the last 20 |
| `docker logs pico-media` | the media worker |
| `journalctl --user -u pico-memlimit` (every Spark) | the memory-limit helper: its start line, and errors that stop it |
| `~/dsgb10/service/logs` | only with `service.sh`: `service.log`, `rank.0.log`, `front.log`, rotated |

A crashed rank's log is the one to read first: rank 0 reports `socket read: peer closed` when a worker died.

## What a log line means

| Line (or answer) | Meaning | What to do |
|---|---|---|
| `ready after N s`, `serve: listening on ...` | the engine serves | nothing |
| `rank N: the store's kernels ran once` | that rank warmed its kernels at the start | a missing line on a rank means that rank did not finish its start; read its log |
| `memory: ...` (rank 0, at each new low) | a Spark's available memory went below `--pool-free-gib` while serving | find what else uses memory on that Spark; raise `--pool-free-gib` to keep more free. A low under 2 GiB is the warning to act on |
| `memory: heap by rank A B C D MiB (rank 0's less its token ids, I MiB in memory); available ... GiB` (rank 0, every 10 minutes on a `--pool-free-gib` start) | each rank's heap in use and the token ids in memory, whether or not a reading is low | compare two of them an hour apart: a heap that keeps growing under steady work is the line to report; the ids stay at or under `--ids-host-mib` plus what the running requests hold |
| `the start is refused: ... more than its cap` | one of the engine's own memory lines already holds more than its cap | raise the cap (`--front-mib`, `--media-mib`, `--ids-host-mib`) or stop what holds it |
| `the start is refused: the store of N numbers cannot hold one conversation of --max-ctx ...` | not enough memory for the window, the Engram cache and the largest window together (no image term) | lower `--max-ctx`, `--engram-cache-mib` or `--slots`, or free memory |
| `serve: every flight waits for an extension` | every request that holds memory waits to grow and nothing can be freed | the engine parks one request on the SSD (`serve: req N parked at T tokens, R of them its reply: ...`, T its prompt and reply so far, R its reply), the others go on, and the parked one goes on when there is room (`serve: req N goes on from the SSD at T tokens, R of them its reply (parked S s)`, the same two counts); with no SSD tier, or with a single waiting request while no image read waits for room, nothing is parked and the requests wait; a store that small needs more `--pool-free-gib` headroom or fewer lines |
| `state: session H lets go of its line: N numbers nothing was written to back in the pool` (rank 0) | a line let its conversation go and gave back the chunks it had mapped ahead of what was written | nothing |
| `serve: held numbers by kind: ...` (rank 0, once a minute when they changed; the same text ends every busy answer, `...; held numbers by kind: ...`) | where the pool's held chunks are: on lines of requests in flight, on idle lines, stored with an image and without, mapped ahead and unwritten, in bookmarks, in image rows, shared; then the same for the chunks at or above the lend zone; `N that nothing names` only when some are (an open quarter number, or a fault) | nothing; it says what a busy answer or a full pool is made of |
| `serve: req N WAITS for <kind>: <reason>`, `serve: req N still waits (S s) for <kind>: <reason>` (`<kind>` is `window`, `pool`, `slot` or `parked`) | a request waits for memory: for a window, the pool, a line, or parked on the SSD; said when it begins, when the reason changes and every 30 s | nothing; the request goes on when there is room (`serve: req N waited S s for <kind>; it goes on`) and no wait ends it. A wait that lasts: read the reason, and the held chunks by kind |
| `serve: BUG: a read-back the count paid for was refused` | a bookkeeping disagreement in the store | the engine carries on; keep the log and report it |
| `kept sessions: none, new cache files`, with `rank N: kept sessions: none reused (<reason>)` on the rank that refused its file | the start made new SSD cache files: a version number in a header was raised, a file was damaged or missing, the four files are not of one file set (the log names the identities), or `--cache-wipe` was given (that start says so on every rank) | expected after an upgrade that raised a version or after `--cache-wipe`; otherwise read the reason |
| `rank N: kept sessions: the cache file (A GiB) is reused and the tier is cut from X to B GiB, ...: D of K kept conversations had a piece past the cut and are dropped, S stay` | `--disk-gib` was below the kept file's size, or the four files differed in size: the files are reused and cut, on every rank alike | nothing; for a larger cache raise `--disk-gib` or the size on the dashboard |
| `rank N: kept sessions: the smallest offer is X GiB ..., under 1 GiB: no disk tier this start; every rank's cache file is fit and is left as it is` | the cache files are under 1 GiB and the disk has no room for more: no tier now, the files are kept | free space on the Spark named by `pico-ctl.sh cache`; the next start with room uses them |
| `kept sessions: ERROR: the four ranks would keep different conversations at the cut of the cache files` (every rank), or `...after the cut the ranks found other conversations than they planned` | the store is not the same on every rank (a bug); in the first case nothing was recorded and the tiers were cut only to the shortest file or the smallest offer, in the second the cut that was made stays | no kept conversation is handed to the server this start and the engine serves; keep the four logs and report it. The cache files are not deleted (the first case leaves them as cut to the offer): the next start scans them again |
| `PREFIX_GONE` (a DONE reason, engine to front-end) | the engine restarted or does not hold the prefix | the front-end sends the whole prompt once; nothing to do |
| `DONE too-large` / HTTP 413 | a request frame over `--frame-stage-mib` (400), or a request whose images need more memory than the largest lease (`--lease-max-mib`) or than the ranges in `pico-memlimit`'s config (the engine's journal says which) | send a smaller request or raise the cap (and `--pool-free-gib` follows) |
| `the start is refused: images need --leases, the memory helper ...` | the start has `--vision-weights` with `--no-leases` or `--memlimit-socket off` | images need both (defaults of `--mode serve`); `systemctl --user status pico-memlimit` on each Spark |
| HTTP 503 "the engine could not lend this request's image memory" | the engine refused an image request's lease: a media worker's memory limit, or the front-end's line on rank 0's Spark, could not be set (its Spark's `pico-memlimit` is down or refused the value) | `systemctl --user status pico-memlimit` on each Spark; the engine's journal names the rank (`serve: the media workers' memory limits cannot be set on rank N ...`) |
| `this engine has no image encoder` | the engine started without `--vision-weights` | add the setting and restart |
| `store: work area A -> B groups failed: ...` (rank 0) | a rank could not make the image encoder's work areas. With `--leases` (served) they are asked for again after 3 s; at the third failure in a row the waiting image request is answered 503 | free memory on the Sparks (the line does not name the rank) |
| `engram row cache: display reservation not used (...)` | `--engram-vram on` could not open `/dev/dri/card0` (owner, or a screen is connected) | fix the owner, or use `--engram-vram off`; the cache runs in ordinary memory |
| `copy: DSGB10_COPY_TABLE=... cannot read it on this rank` | `copy-T.txt` is missing on that Spark | put it at the same path on every Spark |
| `copy drafting settings differ between the ranks` | a Spark has other `DSGB10_COPY*` settings, or another table file, than the others | set the same on every Spark (the engine stops at its start and names each rank's values) |
| `DSGB10_COPY_ADAPT cannot run with DSGB10_RELAX` | `DSGB10_COPY_ADAPT=1` is set by name beside a relaxed accept | unset `DSGB10_RELAX` (and `DSGB10_RELAX_P`), or `DSGB10_COPY_ADAPT` (with a relaxed accept the learner is off by itself) |
| `spec: DSGB10_CF_MLP=...: N words, not M` | the confidence network file is not the shipped `cfmlp_cml.bin` | reinstall it from `tools/stack4/` |
| `ablit: <path>: <reason>` | the abliteration file is unreadable or not made for this checkpoint | remake it with `tools/ablit/make_ablit.py` |
| `comm: cannot read the fleet file ...`, `comm: this host, X, is no RANK<r>_HOSTNAME`, `comm: on <dev>, ...'s GID ...` | the fleet file is missing, a hostname differs, or a rail's GID does not match the file's address | fix the fleet file ([setup.md, 2](setup.md#2-the-network)) |
| `pico-ctl: MemFree under N GiB after the cache drop on <spark>` | another process holds memory on that Spark | stop it; `pgrep -x dsgb10_rank` for a stray rank |
| HTTP 503 with `Retry-After` | the engine was down longer than `HOLD_S` | wait; check the engine's journal |
| HTTP 401 | no key, or a different key | send `Authorization: Bearer <key>` |
| a response ends with `length` far below the request's `max_tokens` | the context limit was reached | raise `--max-ctx` or shorten the prompt |
| `serve: req N parked at T tokens, R of them its reply: ... (its end bookmark did not fit: it goes on from an earlier restart point)` | the parked conversation's end bookmark could not be kept | nothing; the request goes on from an earlier restart point and computes the positions after it again |

## Fans and the GPU clock

**The clock.** Every start sets `GPU_CLOCK` (2,200 MHz in the example) on all four Sparks through `tools/gpu-clock` (in the `ds41f-4xgx10-switchless` folder; `GPU_CLOCK_TOOL`):
`gpu-clock LIMIT [ssh-target ...]` locks this Spark and each target to 2,400, 2,200, 2,000 or 1,800 MHz (`unlocked` releases the lock and needs sudo for `nvidia-smi -rgc`, which the lines in [setup.md, section 7](setup.md#7-sudo-the-services-and-the-ring-check) do not allow; the dashboard does not offer it), asks a
target still booting again every 5 s for up to 60 s (`GPU_CLOCK_WAIT`, `GPU_CLOCK_RETRY_S`), and every Spark records its own
`{"limit","at","ok","error"}` in `GPU_CLOCK_STATE` (the same path on each; the dashboard reads all four). The dashboard's COOLING AND CLOCK box runs the same tool through `dgx-fan-fleet`
and changes the limit live until the next start, which applies `pico.env`'s value again; `dgx-fan-fleet clock set 2000` does the same from a
shell that has the variables shown below. A reboot clears a lock. Check on every Spark with `nvidia-smi --query-gpu=clocks.sm --format=csv` while it works. The sudo lines the
tool and the helper need are in [setup.md, section 7](setup.md#7-sudo-the-services-and-the-ring-check).

**The fans.** One profile applies to the fans of all four Sparks: `stock` (the machine's own controller alone), `medium`, `performance` (the
dashboard's default), `max`, or `hold-4500`, `hold-6300`, `hold-9000` (a held floor that rises with heat). No profile cools less than stock.
The dgx-spark-fan-control project's service on each Spark reads a profile name from `/var/lib/dgx-fan-control/profile` every two seconds;
`dgx-fan-fleet` on rank 0 writes that file on each Spark over ssh:

In a shell, first export what `pico.env` gives the front-end; without `DGX_FAN_NODES` the tool acts on this Spark only:

```bash
export DGX_FAN_NODES="<rank1-lan-address> <rank2-lan-address> <rank3-lan-address>"
export DGX_FAN_CLOCK_TOOL=~/dsgb10/bin/gpu-clock DGX_FAN_CLOCK_STATE=~/dsgb10/run/gpu-clock-state GPU_CLOCK_STATE=~/dsgb10/run/gpu-clock-state   # for `clock set` and the clock in `status`
dgx-fan-fleet status                        # each Spark's profile, state, both fans' RPM, hottest zone
dgx-fan-fleet set performance               # all four
dgx-fan-fleet check performance             # exit 0 only if every Spark runs it, with fresh readings (for scripts)
dgx-fan-fleet pin max --why "timed run"     # refuse every change until unpin; the dashboard refuses too
dgx-fan-fleet unpin
```

The fan tool is [rbb-dev/dgx-spark-fan-control](https://github.com/rbb-dev/dgx-spark-fan-control), built on dgx-spark-fan-control by
christopherowen (its daemon sets the fans on each Spark); its `docs/installation.md` and `docs/fleet.md` cover the install and the tool's
contract. If the front-end, the tool or ssh fails, every fan stays as it was; if a Spark's fan service stops
(`sudo systemctl disable --now dgx-fan-control`), the Spark's own controller takes over. Without `--fan-tool` the dashboard has no COOLING AND
CLOCK box. The dashboard's side (the routes, what the box shows) is in [dashboard.md](dashboard.md#the-fans).

## Removal

1. Rank 0: `systemctl --user disable --now pico-front pico-engine`.
2. Every Spark: `systemctl --user disable --now pico-media pico-memlimit`, `rm ~/.config/systemd/user/pico-*.service`,
   `systemctl --user daemon-reload`, `docker rm -f pico-media`, and `docker image rm` every `pico-media` tag
   (`docker image ls pico-media` lists them).
3. Every Spark: `rm -rf ~/dsgb10` (weights, API key, kept conversations; a checkpoint downloaded into `~/dsgb10/model` goes with it)
   and `sudo rm /etc/sudoers.d/pico-dgx`.
4. The network: [NETWORK.md, section 8](../NETWORK.md#8-rolling-it-back), then on every Spark
   `sudo rm /etc/systemd/system/roce-pfc.service /etc/netplan/51-cx7-roce-static.yaml && sudo systemctl daemon-reload && sudo netplan apply`.
