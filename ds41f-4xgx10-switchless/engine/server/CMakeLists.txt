add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp node_stats.cpp ../common/alloc_wrap.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel vit_device)
# The allocation seal (common/alloc_seal.h): a counting function in front of every call of tools/alloc_audit.py's list made by the
# engine's objects, on this target only (common/alloc_wrap.cpp)
foreach(sym cudaMalloc cudaMallocHost cudaHostAlloc cudaGraphInstantiate cuMemCreate cuMemAddressReserve mmap posix_memalign ibv_reg_mr)
  target_link_options(dsgb10_rank PRIVATE "LINKER:--wrap=${sym}")
endforeach()

# common/alloc_seal.h: before and after the sizing read, the scopes, outside calls printed once a site (host only)
add_executable(alloc_seal_test tests/alloc_seal_test.cpp)
target_include_directories(alloc_seal_test PRIVATE ${CMAKE_SOURCE_DIR})

# interleave.h decisions against a table of cases (host only)
add_executable(interleave_test tests/interleave_test.cpp)

# fork_places.h: the restart places a read keeps for the prompts waiting behind it (host only)
add_executable(fork_places_test tests/fork_places_test.cpp)
target_include_directories(fork_places_test PRIVATE ${CMAKE_SOURCE_DIR})

# interleave.h: a split conversation's return into a short pool waits beside the decoders, never in their way (host only)
add_executable(join_wait_test tests/join_wait_test.cpp)

# split_pace.h: when a split command is due and what it leaves on the pending list (host only)
add_executable(split_pace_test tests/split_pace_test.cpp)

# turns.h: which waiting request leads the next run (host only)
add_executable(turns_test tests/turns_test.cpp)

# kernels/band_pair.h: two chunks in one band (host only)
add_executable(band_pair_test ../kernels/tests/band_pair_test.cpp)

# kernels/hc_form.h: the mixing kernel's form (host only)
add_executable(hc_form_test ../kernels/tests/hc_form_test.cpp)

# model/halves.h: which pieces run as two halves (host only)
add_executable(halves_test ../model/tests/halves_test.cpp)

# model/group_tail.h: where prompts read together finish their last rows (host only)
add_executable(group_tail_test ../model/tests/group_tail_test.cpp)

# model/ced_kept.h: whose the decoder replay's saved rows are (host only)
add_executable(ced_kept_test ../model/tests/ced_kept_test.cpp)

# img_twin.h: one image, one encode (host only)
add_executable(img_twin_test tests/img_twin_test.cpp)

# run_start.h: a run's first rows and their gap (host only)
add_executable(run_start_test tests/run_start_test.cpp)
target_include_directories(run_start_test PRIVATE ${CMAKE_SOURCE_DIR})

# ctl_word.h: rank 0's 64-bit control word, an entry's cancel bit at 32 + k, the low half as it was (host only)
add_executable(ctl_word_test tests/ctl_word_test.cpp)

# reclaim.h: which lines give way, the window plan's actions, the window close, the live set (host only)
add_executable(reclaim_test tests/reclaim_test.cpp)

# cancel.h: a client that left, the queues swept for it (host only)
add_executable(cancel_test tests/cancel_test.cpp)

# the admission arithmetic with and without a finished request's reservation (host only)
add_executable(resv_test tests/resv_test.cpp)

# the admission count for a request whose conversation is partly in the disk tier, and the read-back's budget (host only)
add_executable(admit_test tests/admit_test.cpp)
target_include_directories(admit_test PRIVATE ${CMAKE_SOURCE_DIR})

# the encoder beside decode loads every kernel it launches before anything decodes: the load lists against the sources (host only)
add_executable(sieve_test tests/sieve_test.cpp)
add_executable(preload_test tests/preload_test.cpp)
target_compile_definitions(preload_test PRIVATE ENGINE_SRC="${CMAKE_SOURCE_DIR}")
target_include_directories(preload_test PRIVATE ${CMAKE_SOURCE_DIR})

# the encoder beside decode's start-up vote (server/start_vote.h):
# one rendezvous after every rank-local decision (host only)
add_executable(start_vote_test tests/start_vote_test.cpp)
target_include_directories(start_vote_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(start_vote_test PRIVATE pthread)

# common/stream_prio.h (host only): the main stream one level above the encoder's
add_executable(stream_prio_test tests/stream_prio_test.cpp)
target_include_directories(stream_prio_test PRIVATE ${CMAKE_SOURCE_DIR})

# the wiring: the lines that make the engine use the functions its host tests prove (host only)
add_executable(wiring_test tests/wiring_test.cpp)
target_compile_definitions(wiring_test PRIVATE ENGINE_SRC="${CMAKE_SOURCE_DIR}")
target_include_directories(wiring_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/memlimit.h: the helper's lines and the borrowers' limits (host only)
add_executable(memlimit_test tests/memlimit_test.cpp)

# server/memlimit_client.h's Limiter against a stand-in helper: limits raised for what is lent, and set back to the idle lines when
# the engine stops (host only)
add_executable(limiter_test tests/limiter_test.cpp)

# server/admission_ops.h: the state operations of a request's admission, every combination against the inline list of before (host only)
add_executable(admission_ops_test tests/admission_ops_test.cpp)
target_include_directories(admission_ops_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/lcp_memo.h: a request's common prefix with its session, kept across the passes of a wait (host only)
add_executable(lcp_memo_test tests/lcp_memo_test.cpp)
target_include_directories(lcp_memo_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/hist_vec.h: a session's token ids and images, changed only through calls that move a version (host only)
add_executable(hist_vec_test tests/hist_vec_test.cpp)
target_include_directories(hist_vec_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/restart_plan.h: the restart a request takes from a conversation it continues (host only)
add_executable(restart_plan_test tests/restart_plan_test.cpp)
target_include_directories(restart_plan_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/zone_part.h: the server's part of a marker's record, as the conversation is at the marker (host only)
add_executable(zone_part_test tests/zone_part_test.cpp)
target_include_directories(zone_part_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/held.h: the held sessions' list for kHeld at the connect (the reader's wait, no HELD on a stop, a rebuild only on a change) and
# CAPS's HELD-follows flag (host only)
add_executable(held_test tests/held_test.cpp)
target_include_directories(held_test PRIVATE ${CMAKE_SOURCE_DIR})
target_include_directories(limiter_test PRIVATE ${CMAKE_SOURCE_DIR})

# server/lease.h and frames.h's protocol 9: image memory lent per request (host only)
add_executable(lease_test tests/lease_test.cpp)

# server/lease_table.h: the leases as one state machine, a randomized run over every event asserting the table's invariants after each
# (a lease ends exactly once, the tables agree, a grant never takes past what tenant 2 lends; host only)
add_executable(lease_table_test tests/lease_table_test.cpp)

# model/vit_slots.h: the encoder's output slots beside decode, a job queued only into a free slot; a randomized run of the engine and the
# worker (host only)
add_executable(vit_slots_test tests/vit_slots_test.cpp)

# model/vit_drops.h: what the encoder beside decode keeps of jobs whose flight was freed first: a dropped job's end is not recorded, a dropped
# stored image's load is released only once its worker has ended it (host only)
add_executable(vit_drops_test tests/vit_drops_test.cpp)

# common/die.h refuse_start: a refused start exits normally with its message, never abort (host only)
add_executable(start_refusal_test tests/start_refusal_test.cpp)
target_include_directories(start_refusal_test PRIVATE ${CMAKE_SOURCE_DIR})
# a bad argument or setting refuses the start (exit 78), never aborts (main.cpp parse, read from the source)
add_executable(arg_refusal_test tests/arg_refusal_test.cpp)
target_compile_definitions(arg_refusal_test PRIVATE ENGINE_SRC="${CMAKE_SOURCE_DIR}")
target_include_directories(arg_refusal_test PRIVATE ${CMAKE_SOURCE_DIR})

# model/pool_rules.h: the chunk pool's rules (host only)
add_executable(pool_rules_test tests/pool_rules_test.cpp)

# bounds.h: the output queue's cap and the prompts' byte budget (host only)
add_executable(bounds_test tests/bounds_test.cpp)

# node_stats.h against a fake sysfs (host only)
add_executable(node_stats_test tests/node_stats_test.cpp node_stats.cpp)
target_include_directories(node_stats_test PRIVATE ${CMAKE_SOURCE_DIR})
# a stand-in for NVML, in a directory of its own
add_library(nvml_stub SHARED tests/nvml_stub.cpp)
set_target_properties(nvml_stub PROPERTIES OUTPUT_NAME nvidia-ml SOVERSION 1 LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/nvml_stub)
target_link_libraries(node_stats_test PRIVATE nvml_stub ${CMAKE_DL_LIBS} pthread)

# served.h: the flags and DSGB10_* settings a `--mode serve` start takes by default, against the served list (host only)
add_executable(served_test tests/served_test.cpp)
target_compile_definitions(served_test PRIVATE SERVED_ENGINE_DIR="${CMAKE_SOURCE_DIR}" SERVED_MAIN_CPP="${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")

# common/heap.h: giving the free pages of the heap back (host only)
add_executable(heap_test tests/heap_test.cpp)

# common/nap.h: a wait that stops the core's clock ends at a store, a signal and its deadline (host only; the naps need a CPU with WFET)
add_executable(nap_test tests/nap_test.cpp)

# img_hold.h: a flight's image rows in the store, taken once, held across resumes, freed at every end (host only)
add_executable(img_hold_test tests/img_hold_test.cpp ../model/chunks.cpp)
target_include_directories(img_hold_test PRIVATE ${CMAKE_SOURCE_DIR})

# ids_mem.h, alt_map.h, mem_watch.h: what keeps rank 0's host memory from growing with the conversations served while requests never stop (host only)
add_executable(drift_test tests/drift_test.cpp)

# common/byte_account.h: the byte account at ready: meminfo and status texts, the remainder, its bound (host only)
add_executable(byte_account_test tests/byte_account_test.cpp)
target_include_directories(byte_account_test PRIVATE ${CMAKE_SOURCE_DIR})

# host time of a STATS frame
add_executable(publish_bench tests/publish_bench.cpp)
target_include_directories(publish_bench PRIVATE ${CMAKE_SOURCE_DIR})

# mem_watch.h: the reservation's watch: when a reading is a new low worth a line (host only)
add_executable(mem_watch_test tests/mem_watch_test.cpp)

# rows_loan.h: when the lent prefill row set is asked for and given back (host only)
add_executable(rows_loan_test tests/rows_loan_test.cpp)

# lend_pace.h: what pauses a decoding run (the memory watch does not: it rides the run) (host only)
add_executable(lend_pace_test tests/lend_pace_test.cpp)

# prefix.h: a request that carries only its suffix: the prompt built from the server's history, the epoch rule, the kept index's record (host only)
add_executable(prefix_test tests/prefix_test.cpp)

# pixels.h: a SUBMIT carrying pixels: the layout, the two kinds of wrong frame (host only)
add_executable(pixels_test tests/pixels_test.cpp)

# vit_sched.h: what an image costs on the four ranks, the next unit of a pixel request (encode piece or rows), the one-image mark (host only)
add_executable(vit_sched_test tests/vit_sched_test.cpp)

# pull.h: a pixel request whose images are pulled: the slot table, the window, the arrived prefix, the bounded wait (host only)
add_executable(pull_test tests/pull_test.cpp)
find_package(Threads REQUIRED)
target_link_libraries(pull_test PRIVATE Threads::Threads)
target_link_libraries(limiter_test PRIVATE Threads::Threads)
target_link_libraries(held_test PRIVATE Threads::Threads)
target_include_directories(pull_test PRIVATE ${CMAKE_SOURCE_DIR})

# ride_wire.h: the imager's ride on the wire: one decision on four ranks, readings that must be equal (host only)
add_executable(ride_wire_test tests/ride_wire_test.cpp)

# lend_ride.h: a memory change inside a decoding run:
# cmd.cpp's loops on four processes over a stand-in device
# (host only)
add_executable(lend_ride_test tests/lend_ride_test.cpp)
target_include_directories(lend_ride_test BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/loop_stub ${CMAKE_SOURCE_DIR})
target_link_options(lend_ride_test PRIVATE -no-pie "LINKER:--unresolved-symbols=ignore-all")
target_link_libraries(lend_ride_test PRIVATE Threads::Threads)

# the run loops' replies over a stand-in device (host only)
add_executable(run_chain_test tests/run_chain_test.cpp)
target_include_directories(run_chain_test BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/loop_stub ${CMAKE_SOURCE_DIR})
target_link_options(run_chain_test PRIVATE -no-pie "LINKER:--unresolved-symbols=ignore-all")
target_link_libraries(run_chain_test PRIVATE Threads::Threads)

# win_snaps.h: which window snapshots a session keeps, its fork point (host only)
add_executable(win_snaps_test tests/win_snaps_test.cpp)

# resend.h: the restart a window snapshot gives, and the snapshot a prompt of even length leaves for itself sent again (host only)
add_executable(resend_point_test tests/resend_point_test.cpp)

# pmirror.h: the prompt's tokens under copy drafting with DSGB10_PMIRROR: what rank 0 sends, the ranks' records, a record out of step (host only)
add_executable(pmirror_test tests/pmirror_test.cpp)

# pmirror.h's audit (DSGB10_COPY_DELTA=2): the tail's path then every rank's length, mirror and table against the whole prompt's set from
# 0, on host copy units run as copy.cu runs them, with faults of the tail's path; -DPICO_PMAUDIT_V1 (8aa2c0d's audit) fails the RED cases
add_executable(pmaudit_test tests/pmaudit_test.cpp)
target_include_directories(pmaudit_test PRIVATE ${CMAKE_SOURCE_DIR})

# tier_note.h: the disk tier's loss line, at most once a minute (host only)
add_executable(tier_note_test tests/tier_note_test.cpp)

# wait_note.h: what a request that waits for memory says and when; frames.h's kWait frame and the versions that get it (host only)
add_executable(wait_note_test tests/wait_note_test.cpp)

# refusal.h: the DONE reason of a request the engine will not run; frames.h's done_reason and the versions that read it (host only)
add_executable(refusal_test tests/refusal_test.cpp)
