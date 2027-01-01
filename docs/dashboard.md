# The dashboard

`dsfront serve` serves a status page at `/dashboard` on its own listen addresses. The ENGINE strip across the top holds ten
tiles, for all the engine's Sparks together: FIRST TOKEN, TOKENS IN, TOKENS OUT, CACHE HITS, CONTEXT CACHE, CONVERSATIONS, LONGEST PAUSE,
MAX CONTEXT, SSD CACHE and ENGRAM CACHE ([below](#the-tiles-and-the-cache-chart)); LINES (the requests
in flight) sits beside the DECODE and PREFILL charts of the last 15 minutes and the CACHE chart; NODE HEALTH is a table, one row a Spark;
ENGINE SETTINGS (interleaved prefill's settings, [interleave.md](interleave.md), the SSD tier's size and
expiry and the Engram cache's size, which it can change) sits beside COOLING AND CLOCK (present with `--fan-tool`): the fan profile and GPU clock limit of the Sparks, which it
can change ([below](#the-fans)). The header shows the decode and prefill rates, the SPEED PROFILE * switch (* the switch shows "Lossy output" while it is on: the batch-aware MoE re-route,
not recommended: faster with several users, a reply then depends on who shares its steps; it applies after the step that is running, a reply in
flight going on in the new mode, and "Applying" shows under it until then, [batching.md](batching.md#the-speed-profile)), beside it the
ALLOW 4M CONTEXT switch (its label names the window the engine started with, so it may read ALLOW 2M CONTEXT; `status.engine.max_context`: whether a conversation may
grow past 1,048,576 tokens; MAX CONTEXT shows the window that follows), then the LOOP REPAIR switch (a loop in the reasoning is answered
instead of ending the reply, [API](api.md#loop-repair)), the ENGINE tile (whether the engine is connected, and for how long)
and the served models (SERVED AS): `{name}` on its first line, and on its second every abliteration variant by its engine slot and
suffix, `1: ablit  2: derisked` (from the front end's `--ablit-alias` list, up to 4, checked against the count the engine loaded: a
variant it did not load reads `(not loaded)` and its requests are refused; with an engine that does not send its count, `/v1/models` lists only the first). A request names a variant as `{name}-{suffix}`; the line's
tip names each one in full ([protocol.md](protocol.md#the-ablit-flag)).

**Two looks.** LIGHT (the default) and DARK. The LIGHT / DARK buttons beside SIGN OUT switch at once; the browser keeps the choice (localStorage).
In LIGHT, temperatures are amber from 80 °C and red from 90 °C. LIGHT's fonts (Newsreader 500 and 600, by The Newsreader Project Authors, and
IBM Plex Mono 400, 500 and 600, by IBM Corp.; Latin subsets, SIL Open Font License 1.1, in `frontend/src/fonts/` with their licenses) are
served by dsfront at `/dashboard/fonts/NAME.woff2`, with only the Host check, like the page: the page asks no other site for anything.

**Sign-in.** The routes below take the front-end's API key (`--api-key-file`), as `/v1` does: `Authorization: Bearer
KEY`, compared in constant time; without it they answer 401. The page itself loads without the key and asks for it
once; the browser keeps it (localStorage) until SIGN OUT in the header, with no time limit, and sends it with every
call. A key that stops working (401) brings the sign-in back. A front-end without `--api-key-file` leaves the routes
open. The routes answer only requests whose `Host` is `localhost`, one of the listen addresses or a name given with
`--dashboard-host` (a proxy's), so a page that points a name of its own at this address gets 403.

The page polls the status and the requests every second, the series every 5 s and the memory ledger every 30 s.
While nothing has asked for a dashboard route in the last 10 s the front-end asks the engine for `STATS`
every 10 s only (the CACHE chart's history) and polls no sampler.

## Routes (`/dashboard/api/v1/...`, JSON, no caching)

| route | answer |
|---|---|
| `GET status` | `{at_ms, model_name, ablit: {variants: [{slot, suffix, name, loaded}]}, engine: {connected, connected_s, name, uptime_s, max_context}, health, sessions, interleave, node_health, engram, memory, cache, loop_repair: {loop_repair, repaired, still_looped, cleaned}}` |
| `GET requests` | `{in_flight: [{id, state, prompt_tokens, generated_tokens, key_label, age_s, kv_tokens, computed, to_compute, cached_tokens, prefill_tokens_per_second, first_token_s, endpoint, priority, ablit, wait}], recent: [{ttft_s, prompt_tokens, cached_tokens, ablit}]}` |
| `GET series?name=decode_tps\|prefill_tps&seconds=900&step=10` | `{points, peaks, step_s, last_ms}`; with `step=1` `secs` in place of `peaks` |
| `GET series?name=cache&seconds=1800&step=10` | the CACHE chart's buckets: `{points, step_s, last_ms, before}`, a point per bucket holding the prompt tokens that arrived in it split into memory, SSD and computed, the SSD pieces read and the time requests waited, and `before` the buckets ahead of the first point, so the first running rate has its whole window |
| `GET ledger` | `{ranks: [{rank, device_bytes}], entries: [{rank, feature_id: weights\|store\|work, device_bytes}]}` |
| `GET settings` | `{on, whole_rows, push_rows, gap_ms, share, burst_max_ms, reading, queued, ssd_gib, ssd_choices, keep_days, extend, engram_mib, lossy, lossy_pending, own, ssd_start_gib, ssd_unkept}`: the settings the engine runs and its long prompts being processed and waiting (from `STATS`); null before the first `STATS` or from an engine without interleaved prefill |
| `POST settings` | `{"reset": true}` (every setting back to the installation's value), or a JSON object of the settings to change, e.g. `{"share": 60}`: `on` (true or false), `share` (10 to 90), `gap_ms` (100 to 60,000), `burst_max_ms` (50 to 60,000), `whole_rows` (8,192 to the context; the engine also ignores one below its `--prefill-rows`), `push_rows` (0 to the context), `ssd_gib` (1 to 131,071; applied when no request is in flight; the tier can grow past its start size, on every Spark alike, as far as each Spark's free space less 32 GiB allows; without an SSD tier it does nothing), `keep_days` (1 to 3,650), `extend` (true or false: whether a conversation may grow past 1,048,576 tokens, read again at 1M and 2M), `engram_mib` (0 to 131,072: the Engram row cache's size in MiB, the display reservation's included; the engine clamps it to its `--engram-cache-max-mib`, applies it at a run boundary and cuts a size the pool cannot lend; the page offers 2,032, 4,096 and 6,912), `lossy` (true or false: the speed profile, not recommended, applied after the step that is running; `GET settings`' `lossy_pending` is true until then, [batching.md](batching.md#the-speed-profile)). `loop_repair` (true or false) is the front-end's own switch (the header's LOOP REPAIR): it sends nothing to the engine, works with no engine, and is kept across restarts in `front-settings.json` beside `--table-file`. Anything else, an empty object, or a value out of range is refused with 400 and nothing is sent; a change of an engine setting with no engine connected is 503 and changes nothing; else one `CONFIG` frame goes to the engine (none for `loop_repair` alone) and the answer is `{sent: ...}`; `GET settings` shows a change of an engine setting within a second (`ssd_gib` once it has been applied), and `GET status` shows `loop_repair`. The body goes as `Content-Type: application/json`; any other type is 415, so a page on another site cannot send a change |
| `GET fans` | `{at_ms, tool, profiles: [{id, label, group}], wanted, mixed, clocks, clock, clock_mixed, pinned, nodes: [{rank, host, ok, stale, fallback, profile, requested, profile_error, state, floor_rpm, hottest_c, rpm: [fan1, fan2], guard, gpu_clock: {limit, at, ok, error} \| null, age_s, error}]}`: what each Spark's fan daemon reports, through the fan tool. `wanted` is the profile all four Sparks are asked for (null when they differ), `mixed` is true when the daemons run different profiles, `clocks` are the GPU clock limits on offer, `clock` is the limit all reachable Sparks recorded (null when they differ; `clock_mixed` says so), `pinned` is the reason a timing window holds the fans (null when free). A node is `stale` when its reading is older than 10 s or came from the kernel because the daemon is not answering. Without `--fan-tool`: `{tool: false, profiles: [], nodes: []}`. 502 when the tool fails |
| `POST fans` | exactly one key: `{"profile": "<id>"}` with an id of `profiles` (`stock`, `medium`, `performance` (the page's default), `max`, `hold-4500`, `hold-6300`, `hold-9000`), or `{"gpu_clock": "<MHz>"}` with a string of `clocks` (`2400`, `2200`, `2000`, `1800`; never `unlocked`, a number, or any other value); two keys, any other key or a name outside the lists is 400 with the lists. 200 `{sent: {profile} or {gpu_clock}, nodes: [{rank, ok, error}]}` when at least one Spark took it (a Spark that did not is named), 409 when the fans are pinned (the reason in the message), 502 when no Spark took it or the tool failed, 503 without `--fan-tool`. The key and the Host check are the same as every route's, the JSON content type as for `POST settings` |

### Settings kept over restarts

What is chosen on the dashboard stays chosen when the engine or the front-end restarts; everything else is as `pico.env` gives it, also
after a change of `pico.env`. A chosen value carries the word "yours"; BACK TO INSTALLATION VALUES gives all of them up. `own` in
`GET settings` holds the chosen values, which the engine may not run (out of its range: its log says so).

- The choices stand in a file beside the session table, named after it (`front.table`: `front-settings.json`). A front-end with
  another table has none of them. A choice that cannot be written is not in force.
- The SSD cache's size is the engine's: `rank<r>.<tag>.size` beside each Spark's cache file ([engine.md](engine.md#start-up)).
- The fan profile is kept by the fans' own daemon. The GPU clock limit is set anew at every start.

- `status.health`: `{max_batch_size` (HELLO `max_sessions`: an advisory count, not the lines; the page draws one
  row per line, `status.sessions.lines`)`, live: {connections, waiting, decode_tokens_per_second,
  prefill_tokens_per_second, generated_tokens, prompt_pass: {computed, total, seconds} | null, pause: {window_s, replies, longest_s, median_s} | null}, spill: {state: on|off|unknown},
  prompt_cache: {spill: [{stored_bytes, cap_bytes, points, writes_committed, written_bytes, writes_pending}],
  restores_begun, disk_hits, restored_tokens, restore_waits, restore_wait_ns, restore_wait_max_ns}}`.
  `connections` is the requests in flight, `waiting` those that have not started decoding. `generated_tokens` is every token id
  received since the front-end started (thinking included; a running request's as they arrive). The decode rate is the token ids
  received over the last 3 s. The prefill rate is the prompt tokens of the finished passes, all prompts together, over the time
  those passes took, for the passes that ended within 3 s of the newest one (pauses while others write included). It holds between two reports, and is 0
  when no prompt is being read. `prompt_pass` is the
  oldest request that has reported prefill progress (`seconds` since it was submitted). `prompt_cache` is
  null, and `spill.state` `unknown`, until the first `STATS` arrives.
- `status.sessions` (null until the first `STATS`): the chunk pool every conversation's caches live in, and the
  conversations. `lines` = `lines`, `usable_window` = `STATS` `ctx_limit` (the longest context a request may use at that
  moment: it follows `extend`; HELLO `max_context` from an engine that does not send it), `ranks` = `STATS` `ranks`;
  `pool: {numbers, free, held, shared, reserved, number_bytes, positions}` = `STATS`' `pool_*` and `number_bytes`;
  `conversations: {on_lines, in_memory, on_disk, written, partly_written, sharing, split}` = `STATS`' `conv_*` (a stored conversation with some
  pieces only on the SSD and some chunks held counts in neither `in_memory` nor `on_disk`; `written` and `partly_written` count SSD copies,
  wherever the conversation is, so `written` includes every `on_disk` one); `held: {running, idle, with_image, without_image, unwritten, bookmarks,
  image_rows, shared}` = `STATS`' `held_*` (the CONTEXT CACHE tile's tip names them while any is above 0); `split: {on, ...}` is the split cache's state and counters. The ENGINE strip's tiles are described [below](#the-tiles-and-the-cache-chart). The header shows `live`'s decode
  and prefill rates; the charts draw their history. NODE HEALTH's memory split counts the whole pool as its KV part (the
  ledger's `store` is only the store's share of it).
- SSD tier from `STATS`: `stored_bytes` = `disk_used_bytes`, `cap_bytes` = `disk_cap_bytes`, `points` =
  `conv_on_disk`, `writes_committed` = `spills_total`, `written_bytes` = `spill_bytes_total`,
  `writes_pending` = `spills_pending`, `restores_begun` = `disk_hits` = `restore_waits` = `restores_total`,
  `restored_tokens` = `restored_tokens_total`, `restore_wait_ns` = `restore_wait_ns_total`,
  `restore_wait_max_ns` as sent. `losses: {cut_pieces, cut_bookmarks, freed_for_room, copies_for_room, freed_no_tier}` =
  `STATS`' `tier_cut_pieces_total`, `tier_cut_bookmarks_total`, `tier_freed_total`, `tier_copies_given_total`, `tier_none_freed_total`: what a
  full or missing tier cost since the engine started (zeros when nothing). The SSD CACHE tile's tip names each kind that happened and its
  qualifier adds "· N lost", the pieces cut and the conversations freed (copies given up are in the tip only: the conversation stayed in
  memory); with any, the qualifier is in the warning colour. `spill.state` is `on` when `disk_cap_bytes > 0`.
- A request's `state` is `queued` until the first `PROGRESS`, `prefill` until the first token, then
  `decode`; it is `waiting` while the engine says it waits for memory (`WAIT`), and then `wait` is `{kind, reason, seconds}` (else null;
  `kind` is `window`, `pool`, `slot`, `parked` or `lease` (image memory), `seconds` whole seconds): LINES shows WAITING with the seconds, and the reason in the
  row's tip. `computed` and `to_compute` are its last `PROGRESS` (0 before one); `cached_tokens` is
  `prompt_tokens - to_compute` once a `PROGRESS` came, all of `prompt_tokens` when it decodes without one (the whole
  prompt reused), null while it is queued. LINES shows each request's own state, progress and prefill rate
  (its own tokens over its own time, so two long prompts read in turn each show about half of the total). `key_label` is the request's `user` field, or without one `metadata.user_id` (32 printable characters at most), else `api`.
  `kv_tokens` is the prompt plus output while decoding, the tokens computed so far while prefilling, 0
  while queued. `endpoint` is `/v1/chat/completions`, `priority` `normal`. `recent` holds the last 200 requests
  that did not end in an error, newest first; `ttft_s = (queue_us + prefill_us) / 1e6` from `DONE`.
- Series: the last 15 minutes. `decode_tps` and `prefill_tps` keep a point a second; `step` is any number of whole seconds. With `step=1`
  the answer has `points` and `secs` (the weight of each point; for PREFILL its seconds of reading), with a longer step `points` (the
  means) and `peaks`. `cache` keeps buckets of 10 s, and its `step` is rounded down to a multiple of 10. A point with no reading is null:
  nothing is recorded while no engine is connected. `last_ms` is the end of the newest point.
- `status.interleave`: the same object as `GET settings`, with `ssd_gib` (the disk tier's current size), `keep_days`, `extend` (true or false), `engram_mib` (the Engram cache's size now), `lossy` (the speed profile asked for) and `lossy_pending` (true while it waits to be applied) (the ENGINE SETTINGS box, and the header's two switches read it with the status).
- `status.engram` (null from an engine that sends no Engram fields): `{cache_bytes, size_mib, groups, pending_mib (the size a change under way goes to, 0 none), lookups, hits, hit_rate_1m (hits over lookups in the last 60 s of STATS, null without lookups), evictions, lend_ok, lend_failed, owed_groups, huge_pct, wait_s, wait_why, wait_marker}` (the last three for a size change that waits: the seconds, the reason's code, and whether the tile shows the wait); `status.sessions.pool.image_numbers` is the chunks the running requests' images hold. The ENGRAM CACHE tile of the ENGINE strip reads them.
- `status.node_health`: `{ranks: [sample + {rank, age_ms, at_ms}], zone_names}`, one entry per `--node-stats`
  address in order; a rank whose sampler has not answered is `{rank, age_ms: null, at_ms: null}`. `age_ms` is the
  time since that sample arrived; `at_ms` is its arrival as Unix milliseconds, the same on every poll, so the page
  counts a sample once and takes the rails' rates between two samples' own times. `ledger` comes from each sample's
  `memory`.

## The tiles and the CACHE chart

The ENGINE strip is ten tiles, each showing one figure (a value with its unit, a short qualifier, the detail in the tile's tip), for all the
engine's Sparks together (`ranks`):

| Tile | Shows |
|---|---|
| FIRST TOKEN | the median time to first token of the `recent` requests (the last 50 since the front-end started) and the slowest; they start over when the front-end restarts |
| TOKENS IN | every prompt token of every request since the front-end started, and under it the share of them that was cached (found in memory or read back from the SSDs; `status.cache.since_start`: `prompt_tokens` and `cached_tokens`); starts again from 0 when the front-end restarts |
| TOKENS OUT | every token generated since the front-end started, thinking included, a running request's counted as they arrive, and under it the requests (`status.cache.since_start.prompts`); shown with K, M, B and T (`status.health.live.generated_tokens`) |
| CACHE HITS | of the prompt tokens that arrived in the last 15 minutes, the share found in memory and the share read back from the SSDs (`status.cache`) |
| CONTEXT CACHE | the chunks taken of the whole store (held by anything: conversations and their bookmarks, the images of running requests, the lines' own chunks, the split cache's pieces), and the tokens they hold of the tokens the pool holds, now; the tip also names what the store lent out and to whom (the long-context windows, the Engram cache, image staging, the encoder's work areas, the prefill's second set of row buffers; `status.memory`, the engine's tenant table) |
| CONVERSATIONS | conversations whose cache is in the pool now (running, or waiting for their next turn), and how many requests run now; the tip adds how many are saved on the SSDs, how many are on the SSDs only and how many are partly saved |
| LONGEST PAUSE | over the replies that ended in the last 15 minutes, the longest time between two tokens of one reply, and under it the median of each reply's longest pause (`status.health.live.pause`: `replies`, `longest_s`, `median_s`; null when none ended). It is measured in the front-end where the engine's token frames arrive: each frame's arrival is compared with the one before it; the wait for the first token is not a pause, and a reply of one frame has none |
| MAX CONTEXT | the longest context one request may use now; it follows the header's ALLOW 4M CONTEXT switch |
| SSD CACHE | the space saved conversations take on the SSDs, of the size the cache may use; the conversations whose whole cache is there, also after a restart; the bytes written since the engine started are in the tip, because they wear the drive |
| ENGRAM CACHE | the Engram row cache's size on each Spark, the groups it borrows from the store (CONTEXT CACHE's tip names what the store lends), its hit rate over the last minute and the rows looked up since the engine started (`status.engram`) |

The **CACHE chart** beside DECODE and PREFILL draws, from `series?name=cache`: three **running rates** on the left scale, in per
cent (the share of prompt tokens already in memory, the share read back from the SSDs, the share of Engram rows found). A rate
is a ratio of sums over the last 15 minutes of requests ending at its point, never a mean of buckets' shares, and a bucket with
no request carries the value before it, so a quiet engine's lines hold still. The **context cache's fill** is a level, drawn
stepped and dashed in its own colour on the same scale: per cent of the store taken, the CONTEXT CACHE tile's figure. Faint
bars on the right scale are each bucket's prompt tokens split into memory, SSD and computed. The right ends of the memory and
SSD lines are the CACHE HITS tile's two figures.

DECODE and PREFILL draw one point a second, joined by straight lines. DECODE's point is the
rate over the 3 s before it, 0 when nothing was generated. PREFILL's is the pace prompts were read at over up to 3 s of reading; where no prompt was read the line has a
gap. A shaded stretch is a time without an engine. The three charts share one time axis.

On the three charts a hover box shows the point's values and stays inside its plot: to the right of the hairline when it fits,
else to its left. CACHE shows the three rates,
the fill with its bytes, when the last request was, the bucket's prompt tokens, and what was read from the SSDs and how long
requests waited. Tests: `frontend/tools/dashboard_smoke.py` and the front-end's cargo tests.

## The node sampler

`--node-stats HOST:PORT,HOST:PORT,...` names each rank's sampler in rank order. While the dashboard is
watched the front-end connects to each every 2 s, sends `GET\n` and reads one JSON line (at most 1 MiB, 1.5 s
in all); the sampler closes the connection. The default port for the engine's sampler is 9760. The line:

```
{"rank": 0, "mem_available_bytes": N, "mem_total_bytes": N, "zones_c": [C, ...], "zone_names": ["...", ...],
 "gpu": {"temp_c": C, "util_pct": P, "clock_mhz": N, "clock_max_mhz": N, "reasons": ["..."], "power_w": W},
 "load1": X, "cpus": N, "cpu_busy_pct": P,
 "nvme": {"temp_c": C, "wear_pct": P, "root_free_bytes": N, "root_total_bytes": N, "available_spare_pct": P,
          "spare_threshold_pct": P, "media_errors": N, "critical_warning": N, "data_units_written": N,
          "data_unit_bytes": N, "power_on_hours": N, "unsafe_shutdowns": N},
 "rails": [{"rx_bytes": N, "tx_bytes": N, "errors": N, "discards": N, "pci": "0000:01:00.0",
            "pcie_width": N, "pcie_max_width": N, "pcie_gts": X, "pcie_max_gts": X}, {...}],
 "memory": {"device_bytes": N, "weights_bytes": N, "work_bytes": N, "kv_bytes": N}}
```

`rails` are the two RoCE port functions in order (the page shows bits per second from the change in the
byte counters between samples). Each carries the PCIe link of its function from `/sys/class/infiniband/<device>/device`:
its address, its lanes now and at most (`current_link_width`, `max_link_width`) and its speed now and at most in GT/s
(`current_link_speed`, `max_link_speed`). A value the host does not give may be null or 0. `dsfront mock-node-stats
--port P --rank R` serves a moving sample for tests (`DSFRONT_MOCK_NARROW_LINK=1`: rank 0's rail A at x1 of x4).

**A degraded PCIe link on a network rail.** At a boot, a ConnectX-7 card's PCIe link sometimes comes up with fewer lanes or a lower speed
than it supports. The card then cannot keep up with the traffic it receives: it sends
pause frames to hold the senders back, every decode step waits on it, and generation gets slower while prompt reading barely
changes. No error counter moves. When a rail of any Spark reports fewer lanes or a lower speed than its maximum, the page shows
a flashing red banner under the header, one line per degraded link (`⚠ Spark 1 rail A: PCIe link degraded (x1 of x4). Reboot
Spark 1.`), and that rail's cell in NODE HEALTH flashes red. A reboot of that Spark retrains the link; it cannot be retrained
from software on these systems.

## The fans

`--fan-tool PATH` names the tool the COOLING AND CLOCK box runs: `dgx-fan-fleet` (from [rbb-dev/dgx-spark-fan-control](https://github.com/rbb-dev/dgx-spark-fan-control), built on dgx-spark-fan-control by christopherowen, whose daemon sets the fans on each Spark; its `docs/fleet.md`), or any executable with the same two
commands. dsfront runs it directly, with no shell, no input and fixed arguments: `PATH status --json` (at most every 4 s
however many pages are open, and only while the dashboard is watched) and `PATH set --json PROFILE` (only for a profile
of the fixed list above) and `PATH clock set --json LIMIT` (only a limit of the list above); the request is checked before the tool is started. Each call is bounded in time and output size.
`status --json` prints `{pinned, mixed, profile, nodes: [{rank, host, ok, stale, age_s, error, status}]}`, one `status`
per Spark as that Spark's daemon wrote it (`{v, at, profile, requested, profile_error, state, floor_rpm, hottest_c,
filtered_c, rpm, zero_rpm_guard, driver}`; `fallback: true` when the Spark's daemon was not answering and the tool read the
kernel itself). `set --json` prints `{profile, pinned, nodes: [{rank, ok, error}]}` and exits 0 (every Spark took it), 1
(some did not) or 3 (pinned: nothing was written); `clock set --json` prints `{gpu_clock, pinned, nodes: [{rank, ok, error}]}` with the same exit codes. Each Spark's
`gpu_clock` in the status is the record the clock tool keeps there (`DGX_FAN_CLOCK_STATE`). The clock limit lasts until the next start (the start helper in `deploy/` sets it again from `GPU_CLOCK`) and a reboot clears it; the page says so. Installing the tool, the settings and the profiles are in [operations.md](operations.md#fans-and-the-gpu-clock); the clock tool the Sparks need is `ds41f-4xgx10-switchless/tools/gpu-clock` ([setup.md](setup.md#9-fans-and-the-gpu-clock)).

The page and this front-end never touch a fan, a sensor or ssh: the tool writes one profile name into a small file on each
Spark and each Spark's own daemon sets the fans from it. A front-end, a tool or an ssh that is down leaves every fan as
it was. `frontend/tools/fake_fan_tool.py` is the stand-in the smoke test runs. Each change is one line in the journal
(`fan: profile=... ok=N/N peer=...` or `fan: gpu_clock=... ok=N/N peer=...`; the API has one shared key, so the peer address is the identity there is). The page shows a COOLING AND CLOCK box
(a profile list and a GPU clock limit list for all four Sparks at once, what is in force, a warning when the Sparks differ or one does not answer,
and the pin's reason) and FANS columns in NODE HEALTH's table (each fan's RPM; the temperatures stay under TEMP.). Without `--fan-tool` both are absent.

## The engine's side

- `PROGRESS`: rank 0 sends one after each prefill chunk of a request's first run: the prompt tokens it has computed
  and those it computes in all (after the session's reuse).
- `STATS`: rank 0's main loop, the only thread that touches the model, answers a `StatsReq` with a frame after the step that runs
  (fields: [protocol.md](protocol.md#the-dashboards-frames)). Without one it makes none.
- The node sampler (server/node_stats.h): every rank in serve mode listens on its first link address (the fleet's
  `RANK<r>_STATS_IP`, else its `NEXT_IP0`), port `--node-stats-port` (9760; 0 means none), asleep in `accept` until asked, on the small cores. It reads
  `/proc/meminfo`, `/proc/loadavg`, `/proc/stat`, the thermal zones, NVML (by `dlopen`; closed again when nobody has asked for
  10 s), the NVMe's SMART page (the
  hwmon temperature when the ioctl is refused, as it is without root), `statvfs("/")` and the rails' InfiniBand
  counters (the fleet's `NEXT_DEV0` / `NEXT_DEV1`). `memory`: the device's total, the rank's weight file, the session
  store, and the rest of what was in use when serving began. For four ranks:
  `--node-stats ADDR0:9760,ADDR1:9760,ADDR2:9760,ADDR3:9760` on the front-end.

## Tests without an engine

`frontend/tools/dashboard_smoke.py` starts `dsfront mock-engine` (at the newest protocol version, `VERSION_NEWEST`, which it reads from
the source tree the binary was built from), four `mock-node-stats` and `dsfront serve`, and checks that the front-end settled on that
version (`serve.log`), that STATS are asked from the start (one status read 2.5 s after the connection, before the page), every route,
the page, the two model names, `status.ablit` (the variants list), a request's states (its prompt is
sized in the given tokenizer's tokens to span several of the mock's prefill chunks, whichever tokenizer it is, and the run says how many),
STATS only every 10 s while nobody watches, the FANS routes through `frontend/tools/fake_fan_tool.py` (the key, every profile set and read back, the
refusals, a pin, a Spark down, no tool, no engine), and the stream's timing with and without the page polling.
