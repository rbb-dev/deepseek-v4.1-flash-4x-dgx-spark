# Interleaved prefill

A prompt processed whole stops every session that is decoding for as long as the processing takes. With interleaved prefill a long prompt is processed in pieces, and the
sessions that decode get a window between the pieces. Nobody waits longer than a set gap between tokens, the
decoders get a set share of the time, and every prompt's tokens and log-probabilities are the ones it gets when processed alone.

The code: [`interleave.h`](../ds41f-4xgx10-switchless/engine/server/interleave.h) (the decisions, pure functions, tested by
`tests/interleave_test.cpp` without a GPU) and [`serve.cpp`](../ds41f-4xgx10-switchless/engine/server/serve.cpp) (`il_pass`, the reader:
`pf_begin`, `pf_piece`, `pf_end`).

## What is processed in pieces

- **Rows to compute, not prompt length.** What counts is a prompt's rows to compute (its length minus what its
  session or base gives back, the SSD tier included). A 650K-token turn of a conversation whose first 640K are cached
  computes 10K rows.
- **Beside decoding sessions, a prompt's last pass goes in parts.** It pauses between layers and goes on in front of the decoders' next steps,
  whatever its size ([below](#the-last-pass-in-parts)), so even a short prompt does not stop the replies for its whole processing.
- **The gap is the bound.** A prompt that cannot pause between layers (log-probabilities asked for, an engine without drafts) is processed whole only when its processing plus the run's edge (the decoders' measured silence beyond a unit) fits
  `--interleave-gap-ms` (600). Anything
  larger is processed in pieces, so nobody decoding waits longer than the gap for any prompt. A prompt whose log-probabilities are asked for runs every
  layer over every row, and the output head; its pieces are planned with that price and are smaller, 128 to 1,024 rows where others have several thousand.
- **Brief readers.** A text prompt that would have been processed whole with nobody decoding (at most
  `--interleave-whole-rows`) but is cut because sessions decode is a brief reader: its pieces are sized with the run's edge
  like its whole read (so it is at least two pieces, each within the gap), after each piece the decoders get the run's edge
  or the share's window, whichever is shorter, never under one step, and it joins the queue before any long prompt that
  has not begun (a 1M prompt waiting for memory never holds it up).
- **The gap's budget for a burst (on by default, `DSGB10_BURST_GAP=1`; `--setenv DSGB10_BURST_GAP=2` or `=0` are test controls; the start line says which runs).** Every prompt that waits beside decoding sessions shares one budget per gap: the gap minus the edge of the run that follows
  and the time already spent on prompts, counted as the silence of the session longest without a token among those that can run (one
  parked on the SSD or waiting for the pool is not counted; a prompt read whole joins with its first token). A prompt that fits what is left is read whole, back to
  back with the others; one that does not is read as far as a piece fits, its
  last piece with its replay; when nothing more fits, the decoders run for the run's edge and the budget is whole again. The prompt with
  the fewest rows left is read first (ties: the earlier arrival), and one that 8 later prompts were read before keeps its place from
  then on (a pass is counted whenever a prompt begins before one that arrived earlier, a long prompt's too, so the fewest-first begin
  starves none); the prompts begin the same way, three at a time. A long prompt's piece or an image's unit after the budget's units in the
  same gap, or a returning conversation's join unit, waits for the decoders' run first (only when a unit of the budget, a whole admission
  or a begin ran since the decoders' last run; right after a run it reads at once). A value other than 0, 1 or 2 is named at the start, and the default runs. So the decoders' silence stays within the gap in a burst too, and short prompts come first. `=1`, the default, keeps every session in the runs. `=2`:
  while a burst is read, only the sessions that decoded before it run (a member of the burst joins them once its wait reaches
  `--wait-bound-ms`), so the decode runs stay narrow, but a member's own reply pauses after its first token for up to that bound. A prompt that only waits (for an image's pixels, the image encoder or
  memory) is not a burst: nobody is held for it. `=0`: a burst is read whole.
- **Short prompts that wait together are read together** (`model/prefill_group.cu`), each with exactly the bits it gets alone: at most 16 prompts and 2,400
  rows a pass, text only. Beside decoding sessions the pass keeps the gap. Nobody waits for a request that has not come. Such a pass does not pause: one
  prompt after another in parts would make the last of them wait half as long again or more, and read the weights once for each.
- **The run's edge (on by default, both bits, `DSGB10_RUN_EDGE=3`; `--setenv DSGB10_RUN_EDGE=1`, `=2` or `=0` are test controls; the start line says which runs).** Bit 1 charges what the next run's first step needs:
  the learned price of its rows, never under the set one (`runstart::first_ms`, one row a reply; beside a pass read in parts the rows the replies kept), and 80 ms.
  What silences had beyond their reads and that step is learned too, with the largest overrun of the last eight, and is charged
  where it passes half of those 80. It is measured against the session longest silent among the sessions the next run can take (one parked, waiting
  for the pool or held out of the runs is not counted). Bit 2 makes the decoders' window between a reader's units a count of steps
  (the first step and the steps that fit the rest of the window) that the run ends by itself: at least two, or one when its first step takes the drafts
  the replies kept from their last run. The window is planned with that step's own price, and a run takes the drafts only where the gap still holds. The run's end is labelled
  paused; with the turn rule, which the count needs, a pause and a turn's end both put the sessions back by their gap. The pause word
  still ends a run for an arrival. A run of one session is counted too: it launches no step past the count and ends with every token
  of its last step sent (as does one the pause word ends: nothing more is launched, and every token of the steps already launched is kept).
  Runs without drafts and a run waiting for an image's pixels are not counted. Nothing is added between two decode steps. `=0`:
  sets neither bit. A value other than 0 to 3 is named at the start, and the default runs.
- **Nobody decoding: `--interleave-whole-rows` (32,768).** A prompt with at most that many rows to compute is processed
  whole; above it, it is a long prompt.
- **Nobody decoding: the same speed.** A long prompt with no session decoding is processed in pieces of up to 32,768 rows
  (two passes of 16,384 together) while the prefill's lent set of buffers is held (8,192 rows otherwise; see [How it works](how-it-works.md#long-prompts)), back to
  back; a session decoding with no long prompt waiting is unaffected.
- **A queued prompt holds nothing.** Long prompts wait in a queue, first come first served, with no slot and no
  memory; the front one begins when a slot can take it. A cancel ends a queued prompt at once.
- **A cancel lets go of a pass between two layers.** It ends the decode run at its next step; then every rank drops the paused pass, whose rows are not used.
  The conversation keeps what was read before that pass, as far as its last bookmark. A prompt read with nobody decoding has no pauses: its pass is read to the end.
- **A second reader.** A queued prompt with at most `--interleave-push-rows` (131,072) rows to compute starts beside
  the one being processed, so a 60K prompt does not wait behind a 1M one: of the two, the one with fewer rows left is read first. A second
  text prompt of at most 32,768 rows is read on the standing set of buffers, a longer one on the lent set, where its passes run between the first one's.
  So at most two long prompts are read at once; a brief reader may start beside them as a third. The GPU runs one pass at a time
  and a pass keeps it busy, so a third long prompt would not be read faster, only delay every prompt in flight, and each reader
  holds a line while it is read.
- **Resumes.** A paused request keeps its line (a newcomer never takes it, and the store never evicts a conversation a line
  holds), so a resume in turns goes on from its line and reads nothing again. A context is read again only when the request's
  reply crosses its window (the whole conversation, at the next factor) or it comes back from a park on the SSD (from its end
  bookmark: a few rows, unless that bookmark did not fit). Such a resume is judged as a prompt is, never as part of a burst: whole
  when the rules above allow, else in pieces like a new long prompt (a split conversation's join goes in units by its own rule).
  A crossing's rows pass 1,048,576, so with the default `--interleave-whole-rows` its resume is a long prompt; with
  `--interleave-whole-rows` at or above them it is a brief reader. `resume_test.py` checks that resumes in turns are exact and,
  with `--want-no-reads`, that none of them read a context again (each end line says `resumes 0.0 ms`); its
  crossing row (`--lead-ctx`, engine at `--max-ctx 2097152 --interleave-whole-rows 2097152`) drives a crossing beside other
  sessions and judges that its resume was read in pieces as a brief reader (rank 0's log: `resumes in pieces: R rows`).
- **Images.** Each conversation's images (their spans and rows) are kept with its slot and switched in with it, so the
  pieces of two image prompts processed in turns each see their own images only.
  A piece waits until its images are encoded, then pauses between layers as a text prompt's last pass does ([the last pass in parts](#the-last-pass-in-parts));
  its rows stay those of the piece. So an image prompt longer than a part is not processed whole beside decoders.
  The pieces behind a prompt's last image are read as a text prompt's are.

## Full passes that pause between layers

A pass of few rows is slow for its size: the weights of nearly every expert are read for it all the same. So beside decoding sessions a text
prompt keeps its full passes and pauses *between two layers* (`DSGB10_PF_SLICE=0` turns this off: pieces, as below): a long one's passes on the
lent set of buffers (8,192 rows or more left, up to 32,768 a pass), and the last pass of any prompt, on whichever set it is read.

- **The pass is a call that pauses.** `Model::prefill_slice` runs the pass on a stack of its own (`model/coroutine.h`); before the layer the
  command names it returns to the command loop, and `Model::prefill_resume` goes on from that line. Its rows stay in its set, where no
  other pass runs while it is paused. Each of the two sets can hold a paused pass: a short prompt that arrives while a long one's stands on the lent set
  goes in parts on the standing one, before it. A prompt whose set is taken waits for that pass's end.
- **A long prompt keeps its turn.** The one with the fewest rows left goes first, but a longer one has half a millisecond of its layers due for every
  millisecond a short prompt's pass took before it, and gets them before the next short one begins. So short prompts without a break take at most
  twice its own time from it, and the steps between.
- **Its layers run inside the decoders' own run.** The run's command carries a rate, layers per step (`Cmd::weave_rate`, from the share, the
  measured time of a step on the device and of a layer; learned while the prompt is read, and never more layers at a time than the gap leaves): before step k the pass is brought to rate x k layers past where the run found it, queued
  ahead of the step. The count of steps decides, never a clock, so every rank queues the same layers before the same step. The run ends with
  the step behind the pass's last layer; the next pass, or the prompt's end with its first token, starts between two runs.
- **An arrival ends the run at the step in progress.** No step is queued behind the next layers, and rank 0 looks for arrivals while it waits.
- **When a run cannot carry layers** (no drafts, or requests waiting for a turn), the pass pauses for a whole run instead, after as many
  layers as the gap leaves.
- **The lookups of a step go first.** A pass asks the Engram table for tens of thousands of rows; a step's few hundred are read before
  them (`engram/store.cpp`).

### The last pass in parts

Each further part makes the replies' silence shorter and the prompt wait one step more, and that step costs the replies a little too. So the pass goes in as
many parts as make the silence + the prompt's delay smallest: k parts where k (k - 1) is at most the read's time over a step's. The part of a silence above half
of `--interleave-gap-ms` counts twice more, so a long read or long steps give more parts, and a tighter limit never makes a silence longer. A read of a few
milliseconds stays whole; a prompt of up to some 2,000 rows goes in two parts, one of 5,000 in three or four. There is nothing to set, and
`--interleave-gap-ms` bounds each part.

- **The first part is read at once**, then a run carries the parts in the middle in front of its steps, and the last part, with the prompt's first
  token, is read behind that run. With two parts the run is one step. Those runs start from the drafts the replies kept
  (`DSGB10_KEEP_ROWS=0` turns that off).
- **What a layer costs** is planned from its rows and a fixed part, the weights: a line up to 5,120 rows, another to 8,192, from there on by the
  rows alone. Each is corrected by the slices the engine times, and inside a run by its silences.
- **The replay pauses too** (layers 20 to 39 over the last 128 rows), but not between its last three layers: they fill the rows of the
  draft module's windows, which every pass shares. A prompt of fewer than 128 rows has no replay; its pass runs all 40 layers and pauses in the same places.
- **What ends a run ends it here too**: an arrival, a cancel of another request, a reply's end or a change of the pool's memory for images. The pass goes on
  afterwards. When no reply is left the rest is read at once.
- **The log** has one line for each prompt read beside replies, as soon as every reply has gone on behind it: `serve: req N beside replies: R rows in P parts, W windows, K from kept
  drafts, the longest silence S ms`. W are the decode runs between its begin and its first token, K those that started from the replies' kept drafts, S is the
  longest time any reply went without a token during the read.

The bits are those of the prompt read alone. The method is ds41-fast's (MIT), which stops its decoders' loop at every slice.

## How the time is shared

The scheduler (`il::next`) chooses one thing a pass: admit an arrival, begin a reader, process a piece, or decode.

- **The piece size follows the gap.** A piece of R rows takes k x (76 ms + 0.092 ms x R) on the device (measured,
  with k a running correction from the pieces the engine times). The piece is the largest multiple of 1,024 rows
  whose time plus the run's edge (at least one decode step) fits `--interleave-gap-ms` (600): about 5,120 rows with one
  session decoding, 4,096 with 16. The decode step is measured: the last run's step time, carried to the number of decoding sessions along the medians
  measured at 2 to 32 users (`turns::decoders_step_ms`; 143 ms at 16 decoders and 153.2 at 32 until a run is measured; 25.77 ms
  for one). `--interleave-rows N` fixes it instead. When not even 1,024 rows fit (slow decode steps: the decoders' wait beyond the
  piece past about 430 ms), no piece keeps the gap: the engine logs "no piece of a long prompt keeps the gap" when that begins and
  "pieces keep the gap again" when a piece fits with 5 % of the gap to spare (so an edge near the threshold does not repeat the line), and reads 1,024 rows, so the prompt keeps its pace and the decoders wait the piece and that
  edge.
- **The last piece carries the replay.** A prompt's last piece also runs the decoder's replay over its last 128 rows and the head, in
  the same command: about 89 ms beyond its rows (measured with nobody decoding; learned from the last pieces read beside decoders).
  Beside decoders the piece that would end the prompt is cut so that the last piece and its replay fit the gap (its rows are free:
  the last piece always ended where the prompt does). Where no last piece fits with its replay (a wait beyond the piece of about
  424 ms and more), it is cut to the least it may hold, 128 rows, so the decoders' silence grows with that wait and never jumps; it is
  left whole when the part before the cut would be under 128 rows. A prompt read in one piece is judged with the replay counted; where
  no piece fits, only a prompt too short to cut (under 256 rows) is read in one piece.
- **The window follows the share.** After a piece of T ms the decoders get T x share / (100 - share) ms of decode
  (`--interleave-share`, 10 %: 0.11 x T), at most `--interleave-burst-max-ms` (1,000). The window's end is set at its
  first step, and a decode run ends at the step that crosses it.
- **Arrivals and pieces alternate.** While a prompt is processed, a new request is admitted between two pieces, never two in
  a row, so a stream of short prompts cannot starve the long one; a short prompt waits for at most one piece and one
  window, then its own processing.
- **A CED prompt's pieces** (prefill in the Causal Encoder-Decoder mode, [ced.md](../ds41f-4xgx10-switchless/docs/ced.md)) never leave 1 to 127 rows for the last one (the window's replay needs 128 or none), and the
  first piece of a prompt that restarts off a 1,024 boundary ends on one.

## Settings

| Flag (engine) | Default | Live | |
|---|---|---|---|
| `--interleave` / `--no-interleave` | on | yes | when off, every prompt is processed whole; `--exact` turns it off |
| `--interleave-whole-rows N` | 32,768 | yes | with nobody decoding, processed whole up to this many rows to compute (at least `--prefill-rows`); beside decoding sessions the gap decides, and a prompt under it is a brief reader |
| `--interleave-push-rows N` | 131,072 | yes | a second reader up to this many rows to compute; 0 means none |
| `--interleave-gap-ms N` | 600 | yes | the longest silence of a decoding session (at least 100) |
| `--interleave-share N` | 10 | yes | % of the time decoders get while a prompt is processed (10 to 90) |
| `--interleave-burst-max-ms N` | 1,000 | yes | one decode window at most (at least 50) |
| `--interleave-rows N` | 0 | no | a fixed piece size (0 means from the gap) |

Live settings go to the engine in a `CONFIG` frame ([protocol.md](protocol.md#the-dashboards-frames)); the dashboard's ENGINE SETTINGS box sets
them (SPLIT LONG PROMPTS, TIME FOR OTHERS, MAX PAUSE FOR OTHERS, JUMP THE QUEUE UP TO, NO SPLIT UP TO; [dashboard.md](dashboard.md)). They are kept over restarts ([dashboard.md](dashboard.md#settings-kept-over-restarts)).
A value out of its flag's range is refused by the front-end and ignored by the engine.

## What the request's DONE says

`queue_us` runs from the SUBMIT to the start of the prompt's processing, so a long prompt's wait in the queue is queue
time; `prefill_us` runs from the start of its processing to its first token, its pieces and the decode windows between them.
A prompt cancelled while queued has all its time as queue time.

## Cost

A long prompt shares the device with the decoding sessions, so it takes longer than alone. `--interleave-share` moves time
between the two. A decoding session gets the same bits alone and in a batch
([exact shared steps](batching.md#exact-shared-steps)). Current figures: [Benchmarks](benchmarks.md).
