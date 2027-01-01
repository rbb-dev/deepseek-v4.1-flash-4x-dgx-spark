# Tests

Every test of this engine: what it proves and how to run it (`altar1-4xgx10-switchless/` keeps its own). Paths are relative to `ds41f-4xgx10-switchless/` unless they start
with `deploy/` or `tools/bench/`. Each test's own header says more, including its arguments.

## How to run them

| Kind | Needs | How |
|---|---|---|
| **Host** | an ARM64 Linux machine with the CUDA 13 toolkit and libibverbs (a Spark, or one like it); no GPU | Built with the engine (`cmake -S engine -B engine/build && cmake --build engine/build -j4`); run `engine/build/<directory>/<name>`. Exit 0 on pass. |
| **One GPU** | one GB10 | Built the same way. "Engine stopped" means the test needs the GPU's memory: stop `pico-engine` first. "Beside an engine" tests use small allocations only. |
| **On request** | as stated | Not built by default: `cmake --build engine/build --target NAME`. |
| **Four Sparks, engine stopped** | all four Sparks, the engine stopped | Run through `engine/comm/run4.sh` (every rank runs the same command) or as the test's header says. |
| **Engine socket** | the four Sparks with the engine running | `engine/server/tests/engine-test.sh BIN "ENGINE ARGS" NAME.py [args]` stops the front-end, starts the installed units with the test binary and settings on the one kept test cache (`--disk-tag test --disk-gib 48`) and runs the test against rank 0's socket. It restores nothing; its header says how to serve again and which arguments it refuses. A test that needs a cold cache runs with `COLD_CACHE=1` and a temporary `--disk-tag NAME` (or `TEST_DISK_TAG`; `TEST_DISK_GIB=N` sets the size, `0` means no tier): run the printed `~/dsgb10/bin/pico-ctl.sh drop-tag NAME` as soon as it ends. By hand: `python3 engine/server/tests/NAME.py --socket <rank 0's socket> --tokens <tokens.npy>`. The token file is an int32 `.npy` of about 400K ids, `~/dsgb10/testdata/tokens.npy` by default. |
| **Front-end HTTP** | a running front-end | Against `dsfront serve` with the engine, or with `dsfront mock-engine` where the test says so. |
| **Source scans** | Python, no GPU | `engine/server/tests/selftests.sh`: the fourteen scans and self-tests below, seconds; exit 0 all pass. |
| **CPU unit tests** | Python, no GPU | `python3 -m unittest discover -s tools/vision -p 'test_*.py' -v` (some need Pillow, PyAV, numpy or torch on the CPU, as each header says). |
| **Front-end unit tests** | Rust toolchain and Node.js | `(cd frontend && cargo test --release)`. The dashboard's JavaScript checks run the page's functions in `node`: on a host without it they fail, naming the missing program. `DSFRONT_SKIP_NODE_TESTS=1` skips them (each prints a skip line) on a host that has no Node. |

Exit codes of the engine-socket tests: 0 every check passed; 1 (or the number of failed lines, where the header says so) a check
failed; 2 (or 100, printed `NOT REACHED`) the run did not reach the path the test is for, which is no verdict about the engine. A
test that reaches nothing proves nothing, so the tests check their own premise first (`path_proof.py`, `notreached.py`).

Many tests carry a control: a deliberately wrong rule, build or input that must fail. Builds with `-DPICO_OLD_RULES` (and the other
`-DPICO_OLD_*` switches named below) are such controls: the cases marked red must fail there.

## Engine: host tests

### Server (`engine/server/tests`, `engine/build/server/`)

| Test | Proves |
|---|---|
| `admission_ops_test` | A request's admission state operations for every combination the server decides. |
| `lcp_memo_test` | A request's common prefix with its session is computed once across the passes of a wait, and again when the session's history or the prompt changes; with `DSGB10_LCP_CHECK=1` a kept value is compared with the computed one, and a difference ends the process. |
| `hist_vec_test` | A session's token ids and images are changed only through calls that move their version (no write, `clear` or `swap` compiles; capacity grows as a plain vector's), and the ids leave memory and come back in one call each. |
| `head4_test` | The head's two 4-bit planes: every weight read back from its place, exact rests, bounds above the rests they stand for. |
| `run_up_test` | A changed text read from before the change: which rows, window keys and stored entries are true, layer by layer; one row fewer than needed fails. |
| `own_rows_test` | Every rank's plan for a prompt's token rows and Engram cells, put together: each rank gets exactly its rows, and little more is sent. |
| `restart_plan_test` | The restart a request takes from a conversation it continues: the line's state, the end bookmark or a window snapshot, never past the common prefix, the read reaching what is restored; a join that stopped short reads no stored bookmark; after a long pass that was let go of, never the line's own window; the same prompt sent again with its end kept reads nothing, and never without the snapshot there. |
| `arg_refusal_test` | A bad argument refuses the start (the message, then exit 78, which the unit does not restart), never a crash. |
| `start_vote_test` | The start-up vote of the encoder beside decode: a rank that cannot start ends the start in a refusal on every rank, never a hang (with controls that show a hang is seen). |
| `stream_prio_test` | The engine's stream priorities: the main stream one level above the encoder, the side streams highest, the store's image stream at the main stream's level; a tie is refused. |
| `engine_test_copies_test.py` | `engine-test.sh` takes the serving installation's kept copies only while they are the serving ones, starts every test on the kept test cache and refuses the serving tag; `COLD_CACHE=1` prints the command that removes its tag. Run `python3 -m unittest engine_test_copies_test -v` in `engine/server/tests`. |
| `admit_test` | The admission count for a request whose conversation is partly on the SSD tier, and the read-back's budget. |
| `ablit_print_test` | The abliteration variants' fingerprint: FNV-1a 64's published values, a file hashed in parts as whole, every byte counts, and the set's print changes with a file, a slot or their order. |
| `alloc_seal_test` | Allocation scopes before and after the sizing read; an outside allocation is printed once per site. |
| `bounds_test` | The output queue's cap and the prompts' byte budget. |
| `byte_account_test` | The byte account once the engine is ready: the meminfo and status texts, the parts that count each byte in use once (GPU, processes, kernel, held), a GB10 sample, and the remainder (CUDA's in-use figure minus the system's) with its bound. |
| `cancel_test` | A client that left: every queue is swept for its request, and a run ends for a request outside it. |
| `ctl_word_test` | Rank 0's 64-bit control word: an entry's cancel bit at 32 + k, the low half unchanged. |
| `drift_test` | What keeps rank 0's host memory from growing with the conversations served under steady traffic. Controls: `-DPICO_OLD_DRIFT`, `-DPICO_OLD_ENDWORK`. |
| `heap_test` | Free heap pages are given back. |
| `nap_test` | A wait with the core's clock stopped (`DSGB10_SPIN_NAP`) ends at a store to its word, at a signal and at its deadline. |
| `held_test` | The held sessions' list at connect and the HELD-follows flag. |
| `img_hold_test` | A request's image rows: taken once, held across resumes, freed at every end. |
| `img_twin_test` | An image another read is making is waited for; a read that is gone holds no other one up. |
| `interleave_test` | Interleaved prefill's decisions against a table of cases; for whom a run ends beside requests that wait. |
| `fork_places_test` | A prompt's read keeps the restart place of every prompt waiting behind it, wherever that one waits. |
| `run_start_test` | A run's first step: which rows fit the gap, and what stays for the prompt beside it. |
| `coroutine_test` | The call a prompt pass pauses in: it keeps its locals, goes on where it stopped and can run again; two at a time do not mix. |
| `join_wait_test` | A split conversation's return into a short pool waits beside the decoders, never in their way. |
| `lease_table_test` | The image leases as one state machine: a randomized run over every event with the table's invariants after each (a lease ends exactly once; a grant never takes past what the store lends), and the rules for the work areas. |
| `lease_test` | Image memory lent per request (protocol 9), in turn under the tops of the helper's ranges, and the predicate that says a read has encoded every image (`encode_finished`: its boundaries and what leaves the work areas owed). |
| `lend_ride_test` | A change of the pool's memory for images, and the media workers' limits, inside a decoding run: the engine's own loops on four processes over a stand-in device, with image requests of different sizes beside the replies, one after another and overlapping, and a short prompt's layers between the steps; a client that leaves at any of them. |
| `run_chain_test` | The decode loops (`spec_loop`, `spec_batch_loop`, `run_drafts`) run after run over a stand-in device, with a prompt's layers between the steps, long copies and bookmarks: whatever pauses, kept rows and drafts, every reply is its own text, no run starts on a compressor's row that a thrown-away step has overwritten (such a start is logged), and a step whose rows or next position are not where the host has them is logged. Its controls: a start one position behind, a draft taken without its check, kept rows that do not arrive, a next step one position short. Not in it: the server's code around a run and the GPU programs. |
| `lend_pace_test` | What pauses a decoding run (the memory watch does not). |
| `limiter_test` | The memory-limit client against a stand-in helper: limits raised for what is lent, the order in which the two lines on rank 0's Spark move, set back when the engine stops. |
| `mem_watch_test` | When a memory reading is a new low worth a log line. |
| `memlimit_test` | The helper's lines, the borrowers' limits and when they are gathered. |
| `node_stats_test` | A rail's counters and its PCIe link width and speed, from a fake sysfs tree; NVML opened by a request and closed when nobody asks, with a stand-in library. |
| `pixels_test` | A request frame carrying pixels: the layout and the two kinds of wrong frame. |
| `pmaudit_test` | The `DSGB10_COPY_DELTA=2` audit, with faults of the tail's path; red cases fail against the earlier audit (`-DPICO_PMAUDIT_V1`). |
| `pmirror_test` | The prompt's tokens under `DSGB10_COPY_DELTA`: what rank 0 sends, the ranks' records, a record out of step. |
| `pool_rules_test` | The chunk pool's rules. |
| `sieve_test` | The start's sieve (`common/sieve.h`) against a model of the kernel's free memory. |
| `preload_test` | The encoder beside decode loads every kernel it launches before anything decodes; and, read from the sources, the wiring of the dropped-flight book, the promoted request, `encode_finished` and `agree_env_hash` (each deletion is held by `preload_mutations.sh`). |
| `prefix_test` | A request that carries only its suffix: the prompt built from the server's history, the epoch rule, the conversation's record in a marker. |
| `publish_bench` | What publishing STATS from the decode loops costs on the host (prints ns). |
| `pull_test` | Pulled images: the slot table, the window, the arrived prefix, the bounded wait. |
| `reclaim_test` | Which lines give way, the window plan's actions, the window close, the live set; the lend of an image read that waits for pixels (a walk of the read, decoders that wait to grow and arrivals). |
| `refusal_test` | The reason a request is not run, and what each protocol version reads. |
| `resend_point_test` | The restart a window snapshot gives, and what a prompt of even length leaves for itself sent again. |
| `resv_test` | The admission arithmetic with and without a finished request's reservation. |
| `ride_wire_test` | The imager's decision is one decision on four ranks; readings that must be equal are. |
| `rows_loan_test` | When the second prefill row set is asked for and given back. |
| `served_test` | The flags and variables a `--mode serve` start takes by default, against the served list, and what `--served` gives the test modes. |
| `split_pace_test` | When a split command is due and what it leaves pending. |
| `start_refusal_test` | A refused start exits with its message, never aborts. |
| `turns_test` | Which waiting request leads the next run. |
| `hc_form_test` | The hyper-connection kernel's rows a block and fetch distance by the rows of a call: the faster of its two measured forms, blocks of 16 and of 32 rows, at each size. |
| `halves_test` | Which pieces of a prompt run as two halves and where they are cut. |
| `band_pair_test` | Two passes in one band of the experts' second half: every row has a place of its own in its owner's part, the shared expert's tiles too. |
| `trace_record_test` | `engine/model/tests/traces/record.sh` on stubs for `ssh`, `scp`, `systemctl` and `engine-test.sh`: what each recording starts, compares, keeps and refuses, that its temporary disk tag is removed, and that `finish` places a recording only when the core followed it. |
| `vit_sched_test` | What an image costs on the four ranks; the next unit of a pixel request. |
| `vit_slots_test` | The encoder's output slots beside decode: a randomized run of the engine and the worker. |
| `vit_drops_test` | The encoder beside decode and a flight freed before its jobs end: a dropped job leaves no record, a dropped stored image's load is released only after its worker ended it, a later job of the same name is not taken for it. |
| `wait_note_test` | What a request that waits for memory says, and when; the protocol versions that get the frame. |
| `wiring_test` | Reads the sources and checks that the engine is wired to use what the other host tests prove: named stream priorities, the burst, loan, limits and writer wiring in `serve.cpp`, the encoder's start vote, the order of the disk tier's start, and a disk tier only with the imager on. `serve_wiring_mutations.sh` puts each defect into a copy of the tree and requires this test to fail on it. |
| `win_snaps_test` | Which window snapshots a session keeps, and its fork point. |
| `zone_part_test` | The server's part of a marker's record describes the conversation as it was at the marker, and reads back whole. |

The committed store traces are recorded on the Sparks by `engine/model/tests/traces/record.sh BIN [NAME...]` (rank 0, the engine stopped): one engine start for each trace on a temporary disk tag of its own (a tier of at most 48 GiB, removed on all four Sparks right after the recording; a recording starts on an empty file, so the kept test cache is not used), the test that made the trace, the four ranks' files compared with `store_trace_check.py same`, rank 0's file made neutral and gzipped, its sha256 line written. `record.sh finish STORE_CORE_TEST DIR` then follows each recording with the core (`--rewrite`), adds the layout-free digest (`--blind`), places the file and its MANIFEST line, and runs `store_core_test` whole. `trace_record_test.sh` runs the script on stubs.

The source-reading rows of `preload_test` and `wiring_test` are held by `preload_mutations.sh` and `serve_wiring_mutations.sh`: each puts a defect into a copy of the tree and requires the test to fail on it (run both after any change to those rows).

Source scans and self-tests of the GPU tests' own judgement (Python, no GPU, seconds). Each reads engine sources or the GPU test beside it:

- `hot_path_selftest.py`: what stands on a request's path in `serve.cpp`, `cmd.cpp`, `cmd.h`.
- `lease_pump_selftest.py`, `lease_stage_selftest.py`, `pull_conn_selftest.py`, `pull_room_selftest.py` (`pull_store_test`'s lend case),
  `resume_test_selftest.py`, `split_wait_selftest.py`.
- `s2t_selftest.py`: the Engram hand-over and image store tests' checks against simulated engines.
- `split_return_selftest.py`: the split test's judgement of a return from the SSD, and the writer's rules.
- `disk_test_log_selftest.py`: `disk_test`'s reading of rank 0's log.
- `image_link_flow_selftest.py`: `image_link_test`'s steps against a model of the store.
- `restart_sites_selftest.py`: `serve.cpp`'s restart bookkeeping read as source.
- `pmirror_ab_log_test.py`, `engram_lend_judge_test.py`.

`engine/server/tests/selftests.sh` runs all of them (and any new `*_selftest.py`) and exits 1 if one fails. Run it after any change to
`serve.cpp`, `cmd.cpp`, `cmd.h`, `split_pace.h`, `model/img_rows.h`, `split_test.py` or `image_store_test.py`.

### Model, store and memory (`engine/model/tests`, `engine/build/model/`)

| Test | Proves |
|---|---|
| `ced_kept_test` | A replay takes only the kept rows of its own conversation. |
| `group_tail_test` | The last rows of prompts read together reach their places on all four ranks. |
| `image_ends_test` | The end events of image commands: a steady load, nothing done, a slow rank. |
| `img_results_test` | Stored image results without a GPU: the key and its zone, the table's victims, pins and drops, an entry written and read back equal, and every kind of damage refused with its own verdict, never read as rows. |
| `img_results_store_test` | Stored image results in the store over the fake device: file space from the tier's blocks, one eviction clock with the conversations (a held entry never goes), a smaller file, a start's scan, and a kill and start through a real file. |
| `block_pool_test` | The disk tier's blocks: the block freed longest ago is taken first, a retired block waits for its count and joins the queue in the order it was retired, a pool opened with some blocks already in use, growing and shrinking. |
| `chunks_test` | Lowest free chunk first, all-or-none multi-takes, counts, and an order-free digest, against a reference over a million random operations; four simulated ranks replaying one stream agree; one that skips an operation does not. |
| `copy_adapt_test` | Copy drafting's learner against its cases and a simulated stream. |
| `copy_match_test` | Copy drafting's matcher against a plain reference. |
| `pattern_test` | Record drafts (`model/pattern.h`) on constructed tables, with a wrong-rule control (`-DPICO_PATTERN_ANY`). |
| `pattern_kernel_test` | The same rule in the engine's two kernels against the host, a step at a time (GPU, a few MiB). |
| `copy_run_test` | Long copy steps (`DSGB10_COPY_ROWS`, `_ENTER`, the 7-draft block's rule) on planted streams, each rule with a wrong-rule control. |
| `embed_shard_test` | The embedding's vocabulary cut and its exchange against the replicated row, all 129,280 ids. |
| `exact_rule_test` | The exact shared steps' settings: their ranges and refusals, and which settings the four ranks must agree on (`DSGB10_PF_WOB_DIST` by its effective value, the others by text). |
| `four_rank_test` | Four store cores in step over four fake devices whose collectives meet at a barrier. |
| `img_rows_test` | A request's image rows as store chunks: geometry, runs, the ledger against the allocator, the reservation. |
| `l2pf_skip_test` | `DSGB10_L2PF_SKIP`'s parser. |
| `lend_test` | The lent groups' ledger, the hand-over proof, the Engram cache's sizes and resize plan, over the real allocator on a fake driver. |
| `quarter_map_test` | A piece's quarters: ownership maps and layout against an oracle, the sums, and a marker's slice cut into blocks, read back, exchanged and joined (every byte once, every rank, with and without the draft module). |
| `block_head_test` | A block's head and zone (`block_head.h`): its words against an independent oracle, every refusal, a torn page, a marker's blocks, the zone the writer thread makes (a reused slot reads zero in pages 2 to 14, a half-new zone is refused). |
| `prefill_profile_test` | The prefill's timing structs (`prefill_profile.h`): field order and count as the model fills them and the log prints them, and their sums. |
| `file_header_test` | The file's header (two copies in block 0: torn in A, in B, in both, an update torn between them, another block size) and the start's scan of every block's head, with real files: the words against an oracle, a file of any size, holes, torn heads, 1 to 100 reads at once. |
| `spill_test` | The disk tier's file writer with real files and its real thread, on a stand-in for the CUDA runtime (no GPU): the zone is made after the stream's event and before the write, in a reused slot, in merged writes, from the copy path and the staging path alike; a cut of the file waits for a stored result's write on the cut bytes. |
| `record_test` | The bytes of a marker's record (`record.h`): every field comes back, every count that does not add up to the zone's length is refused, the most a record holds fits the pages. |
| `row_attn_rule_test` | The prompt attention split by tokens (`DSGB10_PF_DP`): which layers and passes, the bytes. |
| `samp_rule_test` | The sampler's shared rules (the Gumbel path, the certified head's row test, the noise, the draw of a top-p or top-k row from the whole vocabulary against a full sort), each with a wrong-rule control. |
| `scan_compare_test` | The start's rebuild of conversations from a file's blocks: a file made block by block as the store writes it; each defect put in alone must stop the marker it touches from being whole, and the older marker is then taken. |
| `scan_recover_test` | The four ranks' files and the transport between them: a conversation is chosen alike on all four, the newest marker whole in every file; no call carries more than 65,536 bytes; a rank whose file lacks a piece makes every rank take the older marker. |
| `spec_batch_test` | The batch speculative step's layout and verdicts against a host reference. |
| `start_rule_test` | The start's rule for the disk tier's files (`model/start_rule.h`, `model/disk_want.h`): when they are reused, how far they are cut and grown back, when there is no tier, the record beside the file, and the same decision from the four ranks' answers in any order. |
| `store_core_test` | The store's bookkeeping over a fake device, and the replay of traces recorded on the Sparks with the invariants and a digest of the state checked after every record. `--rewrite`, `--blind` and `--cut` put the set on a new layout (the traces' MANIFEST says how). `STORE_CORE_ROWS=<part of a row's name>` runs only those rows. |
| `store_crash_test` | The disk tier under a crash: four cores over four fake files, cut or torn at every event, and the start after it (`model/start_cut.h`), crashed again too. What comes back is as written, a conversation only when it is whole in every rank's file, and no write lands on a block a whole conversation holds. Rows K and K2 to K8 cut and grow the files. |
| `store_trace_test` | The store trace's format: written, read back, compared, refused. |
| `tenant_test` | The tenants' table and the three steps of a tenant's change: the invariant, every tenant's room, what each take leaves, an image request refused when no memory can be had, a body failing on one rank, the order tenants give way in. |
| `tier_note_test` | What the disk tier's lack cost, said in the log: only when the totals changed, at most once a minute, with the kinds that happened and the count new since the last line. |
| `tokwin_test` | Engram hashes from the trimmed token window against the full history, and memory over 32 units of 2M-token prompts. |
| `vmm_test` | The VMM chunk pool against a fake backend. |

### Communication, weights, vision, Engram and tools

| Test | Proves |
|---|---|
| `comm/ag_chunk_test` | The ring piece of a multi-buffer all-gather (rounded, bounded, pieces that add up) and the thin all-gather's registers beside the encoder's kernels. |
| `vision/vit_chunk_test` | The encoder's row-chunk pipeline: plan, schedule, layout, byte ranges and its paper model. |
| `engine/comm/tests/ag_shape_check.sh` | The all-gather kernels' registers and SASS (compiled for sm_121a, read with cuobjdump): the wide kernel unchanged from its base, the thin one within its register limit. Needs nvcc. |
| `engine/comm/tests/ag_shape_check_test.sh` | `ag_shape_check.sh` fails when it cannot check the wide kernel's SASS (no stored md5 and no base commit). |
| `engine/tools/sass_pdl_vit_check.sh` | Every image-encoder kernel with a `griddepcontrol.wait` reads none of its predecessor's output before the wait; two controls with the wait moved must be reported. Needs nvcc and cuobjdump. |
| `comm/argmax_row_test` | The argmax rows' layout, winner rule and carried row against the whole table. |
| `comm/flag_order_test` | A relay never takes a flag's new sequence number with the slot's old size and op. |
| `comm/gid_pick_test` | Which GID entry a link uses for its fleet address. |
| `comm/host_gather_test` | The host all-gather's framing on four threads. |
| `comm/qp_retry_test` | How long the queue pairs outlast a link that is down. |
| `comm/ring_repair_test` | The repair of a failed queue pair on four simulated ranks; six broken variants must each fail. |
| `comm/tests/race_model.py`, `seg_model.py` | Model checks of the ring kernels' send-buffer reuse and the segment arithmetic, by enumeration. |
| `weights/dsw_rank_test` | The loader refuses another rank's file, and a load in reads of 0 bytes. |
| `engine/weights/tests/verify_test.py DSW_VERIFY` | `dsw_verify` refuses a file whose table gives a tensor another name, type, shape or cut than its source's, with every byte and checksum right. |
| `weights/dsw_embed_plan_test` | The plan cuts the embedding and the Markov embedding by vocabulary rows. |
| `vision/vision_dsw_roundtrip` | The vision weight files against the checkpoint, the file check and the digest. |
| `vision/vit_host_test` | Slices, grids, the copy kernels' host references, a checkpoint round trip. |
| `vision/vit_npy_test` | The exactness harness's `.npy` reader and writer against numpy's bytes. |
| `vision/vit_gather_test` | The chunked host all-gather against a fake that refuses what the ring refuses. |
| `engram/engram_rowcache_test` | The row cache split over the display reservation and ordinary memory equals an all-ordinary cache; the reservation's fallbacks (uses `/dev/dri/card0` when it opens). |
| `engram/engram_block_test` | The growable block under the row cache. |
| `engram/engram_break_test` | A test break serves a changed value, never a NaN. |
| `engram/engram_uring_resubmit_test` | Requests an io_uring call left in the ring go with the next call. |
| `engram/engram_store_test` | Every record of requests of 1 to 16,384 positions over two small tables, steps behind prompts, with a full, a small and no cache; a prompt's last reads are rounded up once; rows wanted soon beside all of it, and a prompt that finds them; requests let go. |
| `kernels/l2pf_plan_test` | The L2 prefetch's plan on known inputs. |
| `alloc_audit` (target), `alloc_audit_test` | Every allocation site in the sources against `engine/alloc_sites.txt`; the build target fails when they differ. |
| `sass_pdl_check` (target), `sass_pdl_check_test` | No kernel reads its PDL predecessor's output before its wait. The target checks the built kernels (needs `cuobjdump`); the test runs the checker on SASS excerpts. |
| `sass_early_check`, `sass_ur_check` (targets) | What a kernel loads before its wait and the fence in front of its start sign; no uniform register is read that nothing writes. Both read the built kernels (need `cuobjdump`). |
| `store_trace_check_test` | The trace checker's `same` on a real failed give-back. |
| `copy_replay` (`engine/build/copy_replay` with no arguments) | The copy-drafting replay tool's self-test: planted repeats with known answers, a stream without repeats, the span finder, the matcher against a plain reference. |

## Engine: one GPU

| Test | Proves | Notes |
|---|---|---|
| `vision/vit_bits_test` | The encoder's GEMM and attention against a second implementation (`tests/vit_legacy.cuh`), byte for byte, at every shape the tower runs; controls with another summation order must differ. | Engine stopped |
| `attn/attn_tests` | The attention-side kernels against reference data (`gen_attn.py`). | |
| `attn/fused_tests` | The fused decode path against the separate kernels, bit for bit. | |
| `attn/slot_tests` | Steps of 2-4 sessions in shuffled slots against each session alone, bit for bit. | |
| `attn/attn_row_test` | A row's sparse attention in one block against the blocks with partial sums, bit for bit: window and picks, windows given by their bounds, no picks; a control must differ. `time` prints both forms' times. | |
| `attn/sel_tests` | The decode selection against a host top-k at 256K, 1M, 2M and 4M keys. | |
| `attn/rope_factor_test` | The rotary tables per YaRN factor; the computed rotation equals the table. | |
| `attn/rope_alias_test` | The drafter's rotary table can alias the model's. | |
| `attn/attn_pair_test` | The attention's two splits a block against one: the same bits, and a layer's time. | On request |
| `attn/mma_fp4_probe` | The block-scaled FP4 MMA's operand layout against a CPU reference. | |
| `kernels/test_kernels [data dir] [only]` | The decode and prefill kernels against reference data (`gen_ref.py`, `gen_ref_prefill.py`). `only` picks one mode, among them `moev2` and `moealt` (the other forms of the decode MoE kernels against the served ones, byte for byte), `moersv`, `moeenv` (the `DSGB10_MOE_*` switches as read from the environment), `wobdist`, `rg`, `upx`, `rows16`, `headrg`, `nmoe`; `TK_ONEROW=1` with `rg` times and hashes one request's MoE. | |
| `kernels/rope_kernels_test` | Every YaRN-rotating kernel gives the same bits from the table and the computed rotation. | |
| `kernels/test_pattn` | The prefill attention side against the decode kernels and reference cases. | |
| `kernels/fp8z_test` | The packed 8-bit weights: every byte back, the products bit for bit those of the plain ones; one wrong bit must be seen. | On request, engine stopped |
| `kernels/test_moedown` | The exact down kernel's forms: bits, controls that must differ, timing. | On request |
| `kernels/moe_late_test` | The prompts' and drafts' expert kernels behind routes that are written late, on a workspace that holds other routes' lists: the same bits as without the delay; a late list must show. | On request; no reference data |
| `kernels/moe_dirty_test` | The large steps' expert pair behind modified lines in the L2: its bits and its time. | On request; no reference data |
| `kernels/rows_live_test` | The FP8 product over live rows only against the one over all rows; dead chunks are not read. | On request |
| `kernels/head_rows_test` | The output head with several rows a pass against one, bit for bit; a control must differ. | On request |
| `kernels/copy_pieces_test` | Many pieces copied by one kernel against a copy each, with timing. | On request |
| `kernels/test_kernels_red`, `test_kernels_red128` | The red runs of the 96- and 128-row gates (the kernels refuse rows past their build). | On request, in the 64- and 96-row build directories |
| `kernels/mma_pad_probe` | Which padding bits of the e2m1 byte the MMA reads (bits 1:0 change the product, 7:6 do not). | Not run by the build |
| `kernels/probe_ctx` | Two context probes: an event orders the kernels of a green-context stream and a primary-context stream both ways, and a kernel launched on a green stream stays on its SMs. | |
| `model/ablit_test` | The runtime abliteration's kernels against a host reference. | |
| `model/copy_kernel_test` | Copy drafting on the device against the host reference, bit for bit. | Beside an engine |
| `model/copy_gate_test` | The copy learner inside the two gate kernels against the host reference, and its cost. | Not run by the build |
| `model/quarter_test` | The quartering kernels against the oracle's bytes and sums. | Beside an engine |
| `model/cert4_test` | The certified head on two 4-bit planes gives the full head's winner and its logit, bit for bit, at 1 to 64 rows, greedy and sampled; bounds a hundred times too small must lose winners. | On request, engine stopped |
| `model/engram_rows_test` | A prompt's Engram rows in one kernel against the decode step's two, bit for bit, and the time of both. | Engine stopped |
| `model/vmm_probe` | A graph captured over a reserved range replays after more is mapped; maps and unmaps beside a replaying graph. | Engine stopped |
| `model/vmm_giveback` | A window's memory leaves the pool and comes back; a graph over the arrays replays after. | Engine stopped |
| `model/embed_shard_dev_test` | The embedding lookup's kernels for all 129,280 ids against the replicated row. | Engine stopped |
| `model/group_rows_test` | A prompt's rows inside a pass of several prompts and in a pass of their own, every kernel of the pass, bit for bit, with controls. | On request, engine stopped |
| `model/row_attn_test` | Attention by rows and by heads from the same inputs, bit for bit, with three controls; which window keys a row looks at. | On request, engine stopped |
| `dspark/dspark_tests` | The DSpark drafter at TP=4 against the reference, four ranks emulated on one GPU. | |
| `dspark/lite_tests` | The draft pass's cheaper formats reproduce their simulations bit for bit; a pass's word chain picks what each reply's own chain picks, its confidence network gives one thread's bits (`--only chain` needs no file). | |
| `vision/vit_test` | Every encoder kernel and the tower, split against unsplit, in bytes; wrong builds must differ. | |
| `vision/vit_teacher` | Each encoder operation on the reference's own tensors, judged by `tools/vision/vit_compare.py`. | |
| `vision/vit_load_test` | The encoder's and the ring's kernels load eagerly. | |
| `weights/dsw_dest_test` | A tensor read straight into a caller's device buffer. | |
| `weights/dsw_side_test` | The experts' two matrices loaded side by side give the same bytes at their new places. | On request |
| `weights/dsw_stage_test` | What the loader holds on the host while it loads, and that it is all freed. | |
| `weights/dsw_kcheck` | A weight file holds what the kernels read, against the kernel tests' reference data. | |

Benchmarks (timings, no pass or fail): `attn/bench_attn`, `attn/bench_step`, `attn/bench_index`, `kernels/bench_kernels` (`upws`
compares the up kernel's shapes after checking the whole MoE bit for bit), `kernels/bench_pattn`, `kernels/bench_chain`,
`kernels/bench_wcomp`, `kernels/bench_feed` (on request), `kernels/wq_time` (the projections of few rows, cold and from the L2; on request), `dspark/bench_dspark`, `vision/bench_vit`. Profile helpers:
`kernels/tests/chainprof.py`, `sass_down.sh`, `wide_res_check.py`, `wide_sass_compare.sh`, `probe_router_sum.py`. Readers of the
engine's dumps and traces: `engine/tools/route_rows.py` (a `DSGB10_ROUTE_DUMP` file), `engine/tools/store_trace_check.py` (`same`:
the four ranks' store traces of one run agree; `coverage`: the entry and answer kinds they hold).

## Engine: four Sparks, engine stopped

| Test | Proves |
|---|---|
| `comm/ring_test` (through `engine/comm/run4.sh`) | The ring collectives across the four boxes: correctness, payload integrity, latency. Each rank prints `passed`. `DSGB10_RING_DIRECT` selects the direct mode. |
| `model/coll_tests` | The fused collectives against the separate kernels they replace (`posted`: the FFN's posted mixes, bit for bit, at 1 to 16 rows); `sample`: the sampler's candidates and draws against the rule on the host; and their timing. |
| `model/coll_tests` `rounds` | The sums in two rounds against one round on the real ring, fp32 and bf16, bit for bit on every rank, and their timing. |
| `vision/vit_ring_test` (through `engine/comm/run4-vit.sh`), `vit_ring_test_probe` | The split encoder over the ring against the unsplit run. |
| `vision/tests/vision_weights_gpu.py` | The vision weight files' checks that need the four Sparks (reads logs of the commands it lists). |

## Engine: through rank 0's socket

### Requests and sessions

| Test | Proves |
|---|---|
| `serve_test.py` | Cold prefill, an exact continuation, a divergence rebuilt from a snapshot, a fork, a resumed session, a regenerate, seeded sampling with log-probabilities, cancel, release; every reuse equal to a cold run. `--ced` is the correctness check of [setup](setup.md#10-first-start-and-checks) (without it the server must run `--exact`); `--reuse-exact` checks that a regenerate equals the first reply. |
| `logprob_temperature_test.py` | A request's log-probabilities are the model's own distribution (temperature 1): the same reply at two temperatures reports the same values; greedy rows report what they did. |
| `batch_test.py` | Requests decoding together each give what they give alone, bit for bit (greedy and seeded); a cancel reaches its own request with any number of lines. |
| `step_forms_gpu.py` | Long replies that copy, one to eight together, with and without short prompts that keep arriving: whatever steps they take and however often their runs end, each is the one written alone, bit for bit. |
| `turn_end_gpu.py` | The turn behind a reply that ended while more of its rows were computed (a stop token in copied text, a client that left, a turn that goes back into the reply), alone, beside others and read back from the store, equals the turn behind a reply of that length. |
| `group_test.py` | Short prompts read by one pass each give what they give alone, bit for bit. |
| `short_prompt_test.py` | Prompts of 40 to 12,000 tokens read in parts between the steps of running replies: every reply is the one it gives alone, so are a prompt's own log-probabilities, and no reply is silent longer than the gap (an engine without its front-end). |
| `paused_set_test.py` | A prompt read whole beside a paused pass gives the reply it gives alone (an engine without its front-end). |
| `slice_test.py` | Overlapping requests under turns give what they give alone; cancels of paused requests. |
| `resume_test.py` | More sessions than a run holds take turns, each equal to its run alone; a paused request keeps its line. |
| `lines_test.py` | 32 sessions live at once; second turns resume from their slots with nothing through the store; `--decode` (24 by default) sessions decoding together all get their tokens. |
| `room_test.py` | A request whose own line cannot get its memory moves to one that can. |
| `resend_test.py`, `fork_end_test.py` | A regenerate, an edit and a fork restart where they should, bit for bit. |
| `fork_test.py` | Forks share their base's chunks; next turns are bit-equal after the base is rolled back and freed. A build with `-DDSGB10_POOL_NOCOW` must fail it. |
| `ahead_gpu.py` | Replies beside texts written ahead for them, right, half right and wrong: every one is the reply written without. |
| `run_up_gpu.py` | A conversation changed far back, as a fork, in place, off its line, with an image, cancelled and sent again: every reply is the one of a cold read. |
| `fork_point_test.py` | A conversation that began as a fork keeps a restart point where it left its base. |
| `snap_test.py` | Window snapshots thinned with distance from a session's end; forks at many distances equal cold runs. |
| `growth_test.py` | A request reserves a horizon, not its whole window: six 1M-token outputs decode together on a small pool. |
| `prefix_test.py` | A request carrying only its suffix; the epoch and count decide whether the engine's copy is the client's. |
| `frame_cap_test.py` | A frame over `--frame-stage-mib` is skipped unread and answered `too_large`; the connection goes on. |
| `stats_test.py` | The dashboard's frames: the pool's counts after requests, forks and releases. |
| `held_kinds_test.py` | The held chunks by kind in STATS and the log agree and add up. |
| `release_unwritten_test.py` | A line that lets its conversation go gives back the chunks nothing was written to. |
| `wait_say_test.py` | A request that waits for memory says so and is never ended for it (fault build). |
| `ablit_batch_test.py` | The abliteration in every step kind; a request for it beside another gives what it gives alone. |
| `pf_wob_dist_test.py` | `DSGB10_PF_WOB_DIST` reaches the prefill: rank 0's start line shows the setting's row limit and is absent at 0; run once per start (0, 64, unset, 128), the commands in its header. |
| `ablit_ffn_test.py` | The full-FFN abliteration (file flag 4) reaches both its call sites: the prefill's first token and the decode's tokens. Make the file with `--make FILE` and run with `NOABLIT=1` and that file as the only `--ablit`. Exit 3 is no verdict. |
| `bit_probe.py` | Two builds or settings compared bit for bit on the decode path: every token's id, log-probability and top two. |
| `row_attn_bits.py` | `DSGB10_PF_DP` on and off, bit for bit, `--variant N` under a variant too, in `bit_probe.py`'s format. |
| `pmirror_ab.py` | `DSGB10_COPY_DELTA` at 0, 1 and 2: replies bit for bit, and the time of each request's token set. |
| `ring_copy_gpu.py` | Copy drafting past the copy mirror's cap (a 2.2M-position conversation). |
| `seeded_sha_check.py` | A seeded bench run's replies against a reference run's, by hash. |
| `copy_pause_test.py` | A lone reply in long copy steps, paused by arriving requests, has the tokens and log-probabilities of its run alone; through the front-end, with nothing else decoding. |
| `partial_copy_test.py` | Long copy steps accepted only in part give the reply that short steps give, and leave the cache they leave: a run with `DSGB10_COPY_ROWS=8` and one with 64, compared bit for bit; through the front-end, with nothing else decoding. |

### Memory, store and SSD tier

| Test | Proves |
|---|---|
| `free_at_start_test.py` | Every Spark keeps `--pool-free-gib` available under load, read independently of the engine over ssh. |
| `promise_test.py` | The same under a load that drives every line outside the store. |
| `pool_soak.py` | Conversations made, forked and revisited until the positions read add up to many times the pool, with poisoned chunks; every revisit bit-equal. |
| `squeeze_test.py` | A squeezed store keeps every restored session's restart point. |
| `disk_test.py` | The SSD tier: the same requests on a store-only and a spilling server, bit for bit. |
| `disk_full_test.py` | A full tier gives up the least recently used conversation's images. |
| `ssd_test.py` | Images written once, the last piece evicted first, read back bit-equal, kept after a read-back. |
| `image_link_test.py` | A chunk's link to its SSD image is cut whenever its content changes. |
| `fork_cut_test.py`, `fork_tail_test.py` | A fork's read-back of its base is bounded by its budget and its fork point. |
| `split_test.py` | The split cache: the imager, the return, the wait, the reader. Some rows end as not reached; the header names them. |
| `kept_test.py` | Sessions survive a planned stop: two phases around a restart, compared bit for bit. |
| `kept_factor_test.py` | Kept sessions keep their YaRN factor. |
| `kept_image_test.py` | A conversation with an image kept over a planned stop. |
| `engram_lend_test.py` | The Engram cache handed over from the pool really moves memory, read over ssh on every Spark. `resize` judges MemAvailable by recorded drift bands, prints every `/proc/meminfo` field that moved and, with `--log` (rank 0's engine log), fails on the engine's shrink-proof line; the header says how to recalibrate. |
| `engram_lend_judge_test.py` | That judge against recorded readings and leak fixtures, and `resize` against a simulated engine. Python, host only: run by `selftests.sh`. |
| `engram_vram_test.py` | The Engram cache in the display reservation: placement and bit equality against `off`. |
| `tenant_test.py` | A dummy device tenant takes groups and gives them back while sessions decode; every rank decides alike. |
| `prefill_loan_test.py` | The second prefill row set: `chunks`, `asked`, `fault`, `digests`, `top`. `pressure`, `room` and `cycle` do not reach the give-back. |
| `watch_rides_test.py` | The memory watch. Run the `prompt` arm; `count` and `sixty` end as not reached. |
| `lookahead_test.py` | Engram look-ahead lookups left by a cancelled prompt are never taken by another conversation. |

### Context past 1M

| Test | Proves |
|---|---|
| `factor_test.py` | A request past 1M at factor 32; a crossing equals a cold start bit for bit; a crossing in mid-output; extend off refuses past 1M. |
| `lazy_window_test.py` | A 4M start's pool equals a 1M start's; a window opens, closes back exactly and reopens. |
| `yarn_mix_test.py` | Rows of different factors in one step each give what they give alone. |
| `needles_boundary.py` | Needle retrieval across the 1M and 2M boundaries. |

### Long prompts

| Test | Proves |
|---|---|
| `medium_prompt_test.py` | Prompts of 8K to 15K tokens read in pieces beside running replies: no reply is silent longer than the gap. |
| `overlap_test.py` | A decoding session's longest gap while a long prompt is processed; both outputs equal their runs alone. |
| `stream_test.py` | A long prompt finishes under a stream of short prompts; no decoder waits past the gap. |
| `cancel_test.py` | Cancels of the processed and the waiting prompt, each ended within 0.6 s; the session again keeps its rows. |
| `drop_pass_test.py` | Clients that leave while their prompt is read: the pass is let go of between two layers, and every prompt read afterwards gives the reply it gives alone. |
| `push_test.py` | A shorter long prompt processed beside a longer one gets its first token first; outputs equal their runs alone. |
| `queue_test.py` | A queued prompt's wait counts as queue time. |
| `config_test.py` | The live settings: a CONFIG frame changes what the next STATS shows. |
| `brief_queue_test.py` | A brief reader never waits behind a long prompt not begun, nor behind a second reader. |
| `turns_gap_test.py` | Every request's longest gap between tokens stays inside the wait bound at 24 and 32 users. |
| `image_overlap.py` (through the front-end) | Two image prompts processed together equal their runs alone. |

### Images

| Test | Proves |
|---|---|
| `image_twin_test.py` | Requests that arrive together with the same new images encode each image once and reply as alone; through the front-end. |
| `vit_engine_test.py` | The encoder in the engine: rows read back from every rank, the scheduler's units beside decoding sessions, the work area. |
| `image_store_test.py` | A request's image rows are store chunks: taken once, read by every later piece, given back at every end. |
| `image_park_test.py` | An image conversation parked on the SSD in the middle of its reply comes back and ends with the reply it gives alone, log-probabilities included. |
| `pull_store_test.py` | A pulling request's image rows in the store; `followbusy` (`--leases`): a follow-up turn beside a decoder takes no work areas; `lend`: a read that waits for pixels lends its line's unused room to decoders that wait to grow, against a control arm (`--control`; `--record`, `--against`). |
| `pull_serve_test.py` | Pulled images: bit equality beside decoders, a frozen encoder that must not stall the decoders, the 600-image reference, a decoder cancelled mid-read. |
| `lease_serve_test.py` | Image memory lent per request on an engine with `--leases`; the `areas` arm shows the work areas back before the request's DONE, with its lease open. |
| `recall_test.py` | An image conversation's next turn reuses its cache, for 1, 10 and 600 images. |
| `image_ab_test.py` | An image request costs the other users what a text request of the same length costs, on whole decode steps; the image user's own speed. |
| `image_pair_test.py` | Two image conversations are read side by side, as text of the same length is; their later turns encode nothing and cost the others what text turns do; first tokens as when read alone. |
| `quarter_gate.sh` | Every rank writes only its quarter of each image row. |

### Scripts run by hand on the Sparks

`gsample_gates.sh` (the Gumbel sampler's gates), `long_copy_gpu.sh` (long copy steps), `sessions_gpu.sh` (every session in the
step), `wide_test.sh` (the wide-step switches give the same bits), `start_refused.sh` (a refused start exits 78 with its reason),
`gsample_replay.py` (the sampler's distribution replayed on the host), `s2_row.py` (the judge of a run with the store check on),
`yield_test.sh` (lending the ring, end to end against the mock engine). Each header says what it needs and proves. `engine-test.sh` is the runner the engine-socket tests name.

Load and soak drivers: `churn_test.py` (an agent-like load through the front-end), `soak.py` (agentic sessions with forks,
regenerates, cancels and disconnects through the front-end), `revisit.py` (revisiting long sessions), `frontend_e2e.py` (the
smoke test's model-dependent checks against the real engine).

Shared helpers, not tests: `lease_client.py`, `pixel_client.py`, `move_lib.py`, `path_proof.py`, `notreached.py`, `fill_pool.py`,
`long_copy_prompts.py`.

## Front-end

| Test | Proves | Needs |
|---|---|---|
| `cargo test` | The front-end's unit and integration tests: the session table, prefix reuse, the chat encoding against goldens, the deepseek-recipe routes (`messages_render_as_chat_does`), tool streams, cancels, pixels, Loop Repair. | Rust |
| `frontend/tools/smoke_test.py` | The OpenAI surface against `dsfront mock-engine`: models, auth, streaming, reasoning, tool calls, prefix reuse. | Mock engine |
| `frontend/tools/dashboard_smoke.py` | The dashboard's routes and the `-ablit` name, with four mock node samplers and `fake_fan_tool.py`, at the newest protocol version. | Mock engine |
| `frontend/tools/tile_total_check.mjs` (`node tools/tile_total_check.mjs` in `frontend/`) | The CONTEXT CACHE tile's total is the whole store and does not move when a tenant takes or returns memory. | Node.js |
| `frontend/tools/lossy_live_check.py` | The SPEED PROFILE switch while requests run. | Running engine, no users |
| `frontend/tools/fe_bench.py` | Front-end overhead: streamed throughput and time to first event, cold and warm. | Mock engine |

`ref/encoding-1017/test_encoding.py` (`python3 -m pytest ref/encoding-1017/test_encoding.py`): the reference encoder of the 1017 chat template, kept
beside the goldens it generated, against its own cases. `ref/encoding/test_encoding.py` does the same for the first V4.1 chat
template.

Generators of the front-end's reference data: `gen_encoding_cases.py`, `gen_tokenizer_cases.py`, `gen_unicode_tables.py`,
`make_test_tokenizer.py`, `check_against_sglang.py`.

## Media worker and vision tools (`tools/vision`)

| Test | Proves |
|---|---|
| `test_media_worker.py` | The worker's grid and padded pixels against the checkpoint's reference code. |
| `test_media_worker_pull.py` | PLAN and PIXELS calls and DeepSeek's limits. |
| `test_media_worker_requests.py` | Limits, fairness between requests, pulled pixels, downloads. |
| `test_media_worker_fetch.py` | URL fetches resolve once and refuse a rebinding name. |
| `test_media_worker_revalidate.py` | A URL image read before is asked of its origin again with its validators: 304 and the same bytes are unchanged, other bytes are new, an origin out of reach or a 500, 502, 503, 504 is unreachable or disconnected, an error answer stays an error, a 304 of another ETag is asked again, Cache-Control and Vary say what may be kept, the plan rules. |
| `test_media_worker_url_pixels.py` | The PIXELS call of a URL image whose bytes the front-end does not hold: the PIXELS lane is free while the file is read, the read ends at the call's deadline and when the client goes, a file over the lease claim or another than the planned one is refused before any decode. |
| `test_media_worker_lend.py` | The worker's side of the memory lend: the per-call charge, the lease each call names. |
| `test_encoder_limits.py` | The worker's request limits. |
| `test_video_frames.py`, `test_video_errors.py` | Video sampling, and what a client is told when a video or image is refused. |
| `test_vision_exactness.py` | The exactness tools (`make_test_images.py`, `dump_ref.py`, `vit_compare.py`). |

Against a running endpoint: `imgtest.py` (image correctness and the time an image adds), `smoke_100.py`, `smoke_video.py`,
`image_reuse_test.py` (a different image of the same size is never answered from another's state), `images_vs_text_ab.py` (an
image request costs other users no more than a text request), `conc_img.py`. Measurement: `media_highwater.sh`,
`media_highwater_8k.sh` (the worker's memory peaks), `pull_timing_600.sh` (a 600-image request beside other users, against the mock
engine), `null_control.py`, `f0-gpu-run.sh` (the encoder's exactness run). Their clients and helpers: `media_highwater_8k_client.py`,
`media_worker_highwater.py`, `media_worker_highwater_wrapper.py`, `pull_timing_client.py`, `dump_ref.py`, `vit_compare.py`,
`make_test_images.py`. The worker itself is `media_worker.py` with `video_frames.py`.

## Deployment

`deploy/test_deploy.py` (`python3 -m unittest test_deploy -v` in `deploy/`): what `setup.sh` and `pico-ctl.sh` put in place (the
units, the memory-limit helper and the media worker on every Spark, the network unit, the rollback copies), how they wait and stop, what
`pico-ctl.sh cache` lists of each Spark's SSD cache files by tag and what `drop-tag` removes and refuses,
and that the settings and docs agree with the code (the served defaults, the flags, the units, this index). No systemd, docker or
Spark is touched.

`tools/test-gpu-clock.sh`, `tools/test-unit-limits.sh` and `tools/test-wait-addr.sh` (`bash tools/<name>`, host only): the clock tool
with ssh, sudo and nvidia-smi stood in, the open-file limit of the engine's and the front-end's units, and the front-end's wait for
its listen addresses.

`deploy/pico-memlimit/test_pico_memlimit.py` (`python3 -m unittest test_pico_memlimit -v` in `deploy/pico-memlimit/`): the memory-limit helper
against a fake Docker Engine API, cgroup folder and systemctl.

`deploy/fabric-xfer`: `make test` builds and runs `tests/test_core` (checksums, SHA and HMAC, memory and sysfs reads, the control channel, the
address allow-list), `tests/test_engine` (the real sender and receiver over an in-process loopback in place of RDMA) and
`tests/test_wrapper.sh` (the wrapper's arguments, with ssh, ip and the binary replaced by recorders); no RDMA needed.

`tools/ablit/tests/test_make_ablit.py` (`python3 -m unittest discover -s tools/ablit/tests`): `make_ablit.py`'s files read back as the
engine reads them (edit, bank, direction and update kinds), against Blackfrost's vendored projection code, and its source checks. Host only; numpy.

## Benchmarks

- `tools/bench/bench.py`: the speed client. `c1 N` (one user, N chat and N code requests), `chat N`, `distinct N`, `copies N`
  (N users). `BENCH_SEED=N` sends the same prompts in every run; `BENCH_DUMP=FILE` records each reply's hash, first token, longest
  gap and end; `BENCH_LONG=1` asks each chat prompt for about 1,500 words; `BENCH_MAX_TOKENS=N` caps a reply. With several users it
  reports TG between the last user's first token and the first user's last.
- `tools/bench/readme-bench.sh`: the tests of [benchmarks.md](benchmarks.md) on your Sparks, the long contexts included (`longctx_tg.py`);
  `tools/bench/summary.py` builds the table from its runs. The long-context test needs the Python package `tokenizers` (0.23.3 and 1.0.0
  tested; 1.0.0 needs Python 3.11) and the model's tokenizer file (`PICO_TOKENIZER`, `~/dsgb10/model/tokenizer.json`); the script checks
  both before the first test.
- `tools/bench/test_readme_bench.py` (`python3 -m unittest test_readme_bench -v` in `tools/bench/`): `readme-bench.sh` and `summary.py` against
  stand-in clients and a fake server: the warm and measured passes, the long-context prompts and sizes, the tokenizer checks. One case needs
  the host's `/usr/lib/python3*` sources and is skipped without them. Host only; no engine.
- `tools/bench/test_tokenizers_compat.py` (`python3 -m unittest test_tokenizers_compat -v` in `tools/bench/`; needs `tokenizers`, skipped
  without it; run it under each version you support): the Python tools' `tokenizers` calls give the same ids and strings on 0.23.3 and
  1.0.0. Host only; no engine.
- `tools/gate/bench_seeded.py` (fixed prefix and seed per request), `bench_maxtok.py` (the cap as `BENCH_MAX_TOKENS`),
  `compare_dumps.py` (two runs' reply hashes).
- `engine/kernels/tests/abserve.sh`, `abload.py`, `abcmp.py`: an engine A/B through rank 0's socket.
- `bench/test_editbench_log.py`: editbench's report reads rank 0's drafts line in every served form.
