#!/usr/bin/env python3
"""A pulling request's image rows in the store (protocol version 8, kFlagPixelsPull), through rank 0's socket without the front-end.
Each subcommand exits 0 on pass, 1 on a failure, 2 when the run did not reach the path it tests.

The engine's start floor holds one conversation of --max-ctx and one request of --max-image-rows together (main.cpp), so a store is
never so small that one text request keeps an image request out: the cases that need a full store fill it with several requests or
kept conversations, on an engine started with a small --max-ctx and a pool just above that floor, and read STATS to see that the
store is full before they go on (NOT REACHED with the numbers when it is not).

  wait      A pulling request the store cannot give room now WAITS (kWait) and starts once running requests that hold the room end: text
            runners, each sized from STATS, are added until the room left (free and unreserved, and idle lines' and stored conversations,
            which give way; not the runners' bookmarks, which do not) is under what the giant needs to
            go on (its own conversation and its first image's rows: its rows grow image by image and go back behind its read), the
            giant is sent, and the runners are cancelled once it waits. Then kept conversations are added until the store cannot hold them
            beside the room the engine keeps between requests (STATS conv_on_disk > 0: they went to the SSD tier for it), and a second giant
            runs beside them; none of them is lost (conv_on_disk does not fall). Kept conversations never leave less free than a giant needs
            to go on: that room (max(256 MiB, 1/16 of the pool), serve.cpp Server()) is above any giant's (e.g. 24 kept, 0 in
            memory, 23 on the SSD, 15 free against a giant's 4). Neither giant is refused; STATS image_numbers is 0 after both. The count
            cannot see every number the engine gives (a lent prefill set gives way first): a giant that begins without waiting is cancelled
            and one more runner (--runner / 2 tokens) is added before the next, up to --runners-max. When a premise is NOT REACHED rank 0's
            engine log is kept beside the test's output (--engine-log) and the giants' and runners' lines are printed (notreached.py).
  readagain A pulling request's rows are freed at its read's end (STATS image_numbers 0 at its first token), and when it loses its state
            and is read again it pulls its images again (a second kPull of image 1); its reply equals its alone run, ids and logprobs. The
            one way a request in flight loses its state on this engine is the crossing: its prompt ends --before positions short of the
            1,048,576-position window and its reply goes past it, so it goes on at the next factor in a session of its own, read again
            from position 0 (serve.cpp cross()). A full store cannot do it: a line with a request in flight is never another request's
            (reclaim::idle_for_taker), so no request loses its line to pool pressure. About four reads of 1M positions (its alone run
            and itself, each read twice): some 20 minutes.
  followup  A kept conversation's second turn whose restart is past every image (the first turn's images, its reply, a question) takes
            no image rows (STATS image_numbers stays 0), sends no kPull and evicts nothing (conversations in memory and on the SSD).
  newest    A kept conversation's second turn with one new image, its restart past every image of the first turn, takes
            the rows of that image only: STATS image_numbers while its read waits for that image (held back by the test, a text
            decoder running beside so the engine publishes) is at most that image's numbers (0: rows are taken when the image
            is encoded), never the conversation's (--images 40 of 184 rows: 10 numbers against 1, a rank's quarters); it asks for that
            image only.
  standstill A --many image pulling request (each pixel --pixel-delay-s late, so it is mid-read)
            and text decoders that fill the store with short horizons (--grow-ahead 1024; --runners-max of them, 1 for the one-decoder
            arm): the giant must read on to its first token within --deadline-s and never wait for the store's room once the decoders
            run (its rows' allowance), with or without a disk tier (STATS disk_cap_bytes names the arm). The defect it guards against: its
            next image's rows and the decoders' extensions wait for each other until a cancel (with several decoders and a disk tier a park
            breaks it; with one decoder or no disk tier nothing does). Premise, the same on every build: a decoder heard that its reservation
            cannot grow (kWait pool) while the giant was still reading (NOT REACHED when the store never ran out). STATS park_total is
            printed, not judged.
  followbusy A kept conversation's second turn whose restart is past every image (as followup), read in pieces beside a text decoder, with the encoder's
            work areas given back before it (--leases: the served engine's way; the connection is protocol 9, each request stages its lease): it ends with no
            error (the incident of a follow-up read ended for "the image encoder's work areas are not held" when a lease tick fell between its begin and its first
            piece), sends no kPull, and takes none of the encoder's work areas (the engine's log has no "work area 0 -> N groups" line from its SUBMIT on).
  lend      An image read in pieces (--many images, each pixel --pixel-delay-s late) that waits for pixels lends its line's unread
            reservation to the one request that waits to grow, and to nothing else, when the lend pays for the park that ends it. The
            store is full: one decoder with a reply longer than --grow-ahead (--lend-dec-new) and decoders that fill the rest
            (--filler-new, at most --grow-ahead: they never ask to grow), the giant left its line and its rows' allowance. The decoder
            decodes some 3/4 of --grow-ahead tokens (about 98,000 with the default 131,072: tens of minutes) until it hears that its
            reservation cannot grow (kWait pool), then the giant is sent. Arrivals (--arrival-s) of four numbers more than the store has
            spare ask to be let in all through the read. With a disk tier (the lend arm): the decoder gets tokens while the giant waits
            for pixels, the giant reads on to its first token, the decoder is parked at most once (STATS park_total), no arrival is let in
            before the park or the giant's first token, and rank 0's log (--engine-log, which must be readable, read from where it ended
            when the test began) has the lend line. The control arm (the engine started with DSGB10_NO_LEND=1 in a fault-injection
            build, or with no disk tier) shows today's wait: no token for the decoder; --control says which it is. --record FILE appends
            the arm's result (the giant's own time, its begin to its first token, the decoder's tokens and longest gap meanwhile);
            --against FILE (the control's) checks them: the giant's time within --noise and --park-s for the one park, the decoder's
            tokens and longest gap and the fillers' (decoders that decode all through, the control's too: what a park costs the others)
            no worse than the control's, the decoder's reply and the giant's equal to the control's (greedy). The window goes on --after-s
            past the giant's first token, so a park for the reply's horizon counts. --giant-new gives the giant a real max_new (with a smaller
            --grow-ahead on engine and test, say 16384 for both): its read's end then runs as in service, the horizon regrown, the decoder's
            resume; the case reads the decoder on to --dec-after tokens past where it stood.
            --short is the short-read arm: a giant a few numbers (--short-margin, 1 by default) above what the decoder's extension and the read's own
            warm-up take (five pieces of --short-piece rows, 3,072 beside decoders, then a floor of two pieces of --short-cap, counted in the engine's own
            steps of 1 or 3 numbers); give --pixel-delay-s 0.3 or so. It passes on one thing: the engine's refusal line "does not lend to req D: the lend
            does not pay" with its numbers (the runway at the rate of the read's last pieces, under two parks), then no park and no token. A lend made, a
            refusal for no rate yet or for the tier, or no refusal at all is NOT REACHED with the engine's numbers: the giant is sized again. --against
            is needed. With --giant-new at least --grow-ahead the lend arm is the end-of-read arm: the giant's reply horizon holds the lent room, so its
            read ends with the line still lent, and the log must show that (`its read ended with its line lent`) and the decoder parked after the first
            token for the reply's horizon; else NOT REACHED. Premise, the same on every build: the decoder heard that
            its reservation cannot grow before the giant was sent (NOT REACHED when the store never ran out).
  overcap   A request whose images take more rows than the engine's --max-image-rows (kCaps says it) ends DONE refused, and the
            connection serves the next request.

The images are the media worker's padded u8 images (588 * H * W bytes, FILE:HxW as pixel_client.py takes them; the reference run's
noise_544 is 39 x 39 patches, 184 rows). Engine settings (MAXCTX=N engine-test.sh BIN "SETTINGS" pull_store_test.py ...), each with the
vision weights. The image encoder's work area (two areas for two images in flight: three groups, 192 numbers, 534 MiB on rank 0) is
taken from the pool AFTER the start floor
is checked, and the Engram cache takes every whole group the pool can lend beyond one --max-ctx conversation (and by default never gives
it back), so a pool sized for the KV store alone leaves the encoder no work area or a KV store of some 64 numbers whatever its size
(every image request 'unavailable', a twin's turn 2 refused). The start floor counts the work areas, so the
Engram cache gets min(its size, max_total_groups(pool, whole + the image term) - 3) groups: with --engram-cache-mib 1 one group where
that room is 1 or more, none where it is 0. So every pool below is the KV store wanted + the work area's 192 + 64 for each Engram group
(wait, standstill: 1; the one-decoder arm: 0); every image case first needs STATS tenant_groups_3 > 0, and STATS pool_numbers is
the KV store. KV stores just above the floor (one --max-ctx line of 131,072 positions, 42 numbers, and the --max-image-rows request;
5 numbers per 16,384 positions):
  (every arm with a --disk-tag below is a cold-cache test: COLD_CACHE=1 and TEST_DISK_GIB set to its --disk-gib (64, or 0 for no tier), the tag a temporary one,
  whose files go at once afterwards with the command engine-test.sh prints)
  wait:      MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1114112 --engram-cache-mib 1 --max-image-rows 8000 --disk-gib 64 --keep-gib 0
             --disk-tag pullst" (KV 84 numbers against a floor of 42 + 10; the giant 40 images of 184 rows, 9 numbers of a rank's quarters
             and its prompt's 3)
  readagain, followup, newest: the served settings (--max-ctx 4194304 with extend on: STATS extend 1; a store of thousands of numbers,
             the SSD tier)
  standstill: MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1677722 --engram-cache-mib 1 --max-image-rows 110400 --grow-ahead 1024
             --kv-split off --disk-gib 64 --keep-gib 0 --disk-tag pullst" (KV 256 numbers; the giant's 600 images, 2 s late each);
             the no-disk arm: the same with --disk-gib 0 (engine-test.sh needs a --disk-tag: "--disk-gib 0 --keep-gib 0 --disk-tag pullst");
             the one-decoder arm read in pieces: the test's --decoders-first --runners-max 1 --runner 125000
             --runner-new 6000 --many 347 (63,848 rows, above whole_rows) on MAXCTX=131072 "--slots 4 --big-slots 0 --pool-tokens 1048576
             --engram-cache-mib 1 --max-image-rows 63848 --grow-ahead 1024 --kv-split off --disk-gib 64 --keep-gib 0 --disk-tag pullst"
             (a store of 320 numbers, the start floor's least for the three-group work area (two images in flight) beside one
             conversation and 78 numbers of image rows (rules::tenant_floor_numbers): KV 128, the Engram cache none; the decoder's window
             bookmarks take what one decoder of 41 and the giant's 78 leave, 9)
  lend:      MAXCTX=262144 "--slots 8 --big-slots 0 --pool-tokens P --engram-cache-mib 1 --max-image-rows R --kv-split off" (no --disk-tag, --disk-gib or
             --keep-gib: engine-test.sh adds the one kept test cache itself and refuses a tag in ARGS; the no-disk arm needs COLD_CACHE=1 and a
             temporary tag) with the default --grow-ahead, the test's --many 600 --pixel-delay-s 1.5 --runners-max 8 and an
             image of 61x61 or more (464 rows; the giant's line must hold more than the decoder's extension: 30 numbers at the default,
             the test checks): R = 600 x the image's rows, P = the start floor (one line of 262,144 positions, 84 numbers, and R / 819
             numbers of image rows, the work area's 192 and the Engram cache's 64) and room for the decoder (41), the fillers and the giant
             (ESTIMATED, not run: the test prints the numbers it finds and says NOT REACHED when the store is not full, as it must be, or the
             giant does not begin). Both lend arms' starts (the control's too) carry DSGB10_STORE_CHECK=1: its digest lines after each lend,
             repay and park are the only cross-rank check of those commands (compare the four ranks' logs). Run `standstill` before `lend`
             on the build: the lend can fire there too. The control arm: the same start with DSGB10_NO_LEND=1, then --control; a smoke arm at
             --grow-ahead 16384 (engine and test), and the short-read arm with it, take minutes, not an hour; the smoke arm does not lend
             the default's 98,000 positions.
  overcap:   "--max-image-rows 1000"

  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 wait
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 --images 4 readagain
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 followup
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 newest
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 overcap
  followbusy (the served settings, --leases, vision weights; a text decoder beside it): MAXCTX=... engine-test.sh BIN "SETTINGS" pull_store_test.py --socket S --tokens T.npy \\
             --image noise_544.u8:39x39 --leases --engine-log LOG followbusy
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_61.u8:61x61 --many 600 --pixel-delay-s 1.5 --control --record ctl.json lend
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_61.u8:61x61 --many 600 --pixel-delay-s 1.5 --record lend.json --against ctl.json lend
  (the short-read arm, at --grow-ahead 16384: the same two lines with --short --pixel-delay-s 0.3 --grow-ahead 16384 and, for the control, --control)
"""
import argparse
import os
import re
import struct
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_test  # noqa: E402
from serve_test import DONE, TOKENS, load_npy_i32  # noqa: E402
from pixel_client import PIXELS, PullEngine, enable_leases, pixel_submit, rows_of  # noqa: E402
from stats_test import NAMES, STATS, STATS_REQ  # noqa: E402
import notreached  # noqa: E402

# the DONE reasons of a connection of version 7 and newer (frontend_protocol.h DoneReason)
if len(serve_test.REASONS) == 7:
    serve_test.REASONS += ['refused', 'too_long', 'unavailable']
WAIT = 0x86
PER_NUMBER = 819  # image rows a store number holds on a rank: its quarter of each (img_rows.h)
S0 = 0x70756c6c73740000  # 'pullst'
fails = 0
watch = []  # the requests whose engine lines are printed when a premise is NOT REACHED (notreached.keep)


class NotReached(Exception):
    pass


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def need(cond, what):
    print('  %s: %s' % ('ok' if cond else 'NOT REACHED', what))
    sys.stdout.flush()
    if not cond:
        raise NotReached(what)


class Conn(PullEngine):
    """One connection (version 8, or 9 for an engine with --leases): kPulls answered as PullEngine answers them; STATS asked on it, the
    frames that come before its answer kept for the next frame() calls; every frame seen is logged with its time (`log`: (t, type, payload))."""

    def __init__(self, path, version=8):
        self.q, self.log = deque(), []
        super().__init__(path, version)

    def frame(self):
        if self.q:
            return self.q.popleft()
        t, p = PullEngine.frame(self)
        self.log.append((time.time(), t, p))
        return t, p

    def stats(self):
        time.sleep(0.6)  # the engine publishes at most twice a second
        self.send(STATS_REQ, struct.pack('<II', 0, 0))
        while True:
            t, p = PullEngine.frame(self)
            self.log.append((time.time(), t, p))
            if t == STATS:
                n = struct.unpack('<II', p[:8])[1]
                return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
            self.q.append((t, p))

    def pulls_of(self, rid):
        return [k for r, k in self.pulls if r == rid]


def run_many(e, reqs, on_tokens=None, until=None, until_first=False):
    """Collects several requests at once: {rid: {'ids', 'lp', 'reason', 'error', 't_first', 't_done', 'waits'}}, until each ended, or
    `until(out)` is true, or (until_first) each has its first token. A request's results carry over from an earlier call on the same
    connection (e.res)."""
    res = e.__dict__.setdefault('res', {})
    for r in reqs:
        res.setdefault(r[0], {'ids': [], 'lp': [], 'reason': None, 'error': '', 't_first': None, 't_done': None, 'waits': []})
    out = {r[0]: res[r[0]] for r in reqs}
    while any(o['reason'] is None for o in out.values()):
        if until is not None and until(out):
            break
        if until_first and all(o['t_first'] is not None or o['reason'] is not None for o in out.values()):
            break
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if r in res:  # any request this connection collects, in this call or not
                o = res[r]
                o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                if fl & 1:
                    o['lp'] += struct.unpack('<%df' % n, p[16 + 4 * n:16 + 8 * n])
                o.setdefault('tok_t', []).append(time.time())
                if o['t_first'] is None:
                    o['t_first'] = time.time()
                    if on_tokens:
                        on_tokens(r)
        elif t == WAIT:
            r, kind, secs = struct.unpack('<QII', p[:16])
            if r in res:
                res[r]['waits'].append(kind)
                res[r].setdefault('wait_t', []).append(time.time())
        elif t == DONE:
            r, reason, _, _, _, _, _, _, el, _ = struct.unpack('<QIIIIQQQII', p[:56])
            if r in res:
                res[r]['reason'] = serve_test.REASONS[reason] if reason < len(serve_test.REASONS) else str(reason)
                res[r]['error'] = p[len(p) - el:].decode(errors='replace')
                res[r]['t_done'] = time.time()
    return out


def encoder_ready(e):
    """The image encoder has its work area (STATS tenant_groups_3, the store's tenant 3): the start floor does not count it, so an engine
    started with a small --pool-tokens (or one the Engram cache fills) serves with no encoder and every image request ends 'unavailable'
    (a giant then 'begins without waiting' and the wait case sees nothing)."""
    st = e.stats()
    # the work area is taken when a read reaches an image (0 at idle): the pool must be able to give its 192 numbers
    need(st['tenant_groups_3'] > 0 or st['pool_numbers'] >= 192 + 64, 'the image encoder can have its work area (STATS tenant_groups_3 %d, KV store %d '
         'numbers): the pool needs the work area\'s 192 numbers and an Engram cache that leaves room (--engram-cache-mib 1)' % (st['tenant_groups_3'], st['pool_numbers']))


def numbers(positions):
    """The store's numbers for a conversation of so many positions (5 every 16,384)"""
    return -(-positions * 5 // 16384)


RATE_PIECES = 5  # reclaim::kRatePieces: the stamps the gate's rate needs
LEND_WORTH, PARK_MIN_S = 2.0, 1.0  # reclaim::kLendWorth, kParkMinS


def numbers_e(positions):
    """The store's numbers for `positions` as the engine counts them (Model::numbers_for + slot_chunks_for: four kv sources, three of them at
    half the positions, 8,192 entries a chunk, the lookahead and the slack): steps of 1 or 3 numbers, not the smooth 5 / 16,384"""
    u = max(0, positions) - 1 + 4096 + 64
    return 3 * -(-(u // 2 + 1 + 64) // 8192) + -(-(u + 1 + 64) // 8192)


def t_wait(a, e, T, img):
    giant = [img] * a.images
    rows = a.images * rows_of(img[0], img[1])
    # what the giant needs at the least to go on: its own conversation's numbers and its first image's rows. Its rows are taken image by
    # image as they are encoded and go back behind its read, so the store must lack even that for it to wait
    g_need = numbers(100 + rows + 20 + 16) + 1
    # what a new request's line can be given: free and unreserved numbers, and the conversations of idle lines and stored ones (evicted
    # to the SSD tier). Not the running requests' window bookmarks: they do not give way to a new line (with numbers in bookmarks and
    # none free and unreserved, every further runner waits for an earlier one to end)
    room = lambda st: st['pool_free'] - st['pool_reserved'] + st['held_idle'] + st['held_with_image'] + st['held_without_image']
    s0 = e.stats()
    print('  store: %d numbers, room %d; the giant: %d images, %d rows (%d numbers in all; it needs %d to go on)'
          % (s0['pool_numbers'], room(s0), a.images, rows, -(-rows // PER_NUMBER) + g_need - 1, g_need))
    # (a) running requests hold the room: text runners, each sized to what is left, are added until the giant cannot go on; the giant is
    # sent and waits; the runners go
    runners, free = [], room(s0)
    while free >= g_need and len(runners) < a.runners_max:
        i = len(runners)
        size = max(1000, min(a.runner, (free - g_need + 1) * 16384 // 5 - a.runner_new - 64))  # its prompt and horizon: about the room left less g_need
        r = e.submit(S0 + 1 + i, T[a.runner * i:a.runner * i + size], max_new=a.runner_new, keep=False, stop=())
        runners.append(r)
        o = run_many(e, [r], until_first=True)
        need(o[r[0]]['t_first'] is not None, 'runner %d decodes' % (i + 1))
        st = e.stats()
        free = room(st)
        print('  %d runners decoding (the last of %d tokens): room %d numbers (%d free, %d reserved, %d bookmarks, %d idle lines, %d stored)'
              % (len(runners), size, free, st['pool_free'], st['pool_reserved'], st['held_bookmarks'], st['held_idle'],
                 st['held_with_image'] + st['held_without_image']))
    need(free < g_need, 'the runners hold the room: %d under the %d the giant needs to go on' % (free, g_need))
    # the count above cannot see every number the engine can give (a lent prefill set gives way first, give_back's tier 0; and the
    # giant's begin also asks its rows' allowance): the giant is sent, and when it begins without waiting it is cancelled, one more
    # runner is added and a new giant is sent, until one waits (a giant can begin at a counted room of 0)
    for attempt in range(a.runners_max + 1):
        gq = pixel_submit(e, S0 + 20 + attempt, T[200000:200100], giant, max_new=16, top=1, tail=T[300000:300020], pull=True)
        watch.append(gq[0])
        got = run_many(e, runners + [gq], until=lambda o: o[gq[0]]['waits'] or o[gq[0]]['reason'] is not None or o[gq[0]]['t_first'] is not None)
        g = got[gq[0]]
        if g['waits']:
            break
        st = e.stats()
        print('  giant %d began without waiting (%s; first token %s): room %d by the count (%d free, %d reserved, %d bookmarks); one more runner'
              % (attempt + 1, g['reason'] or 'running', 'yes' if g['t_first'] else 'no', room(st), st['pool_free'], st['pool_reserved'], st['held_bookmarks']))
        if g['reason'] is None:
            e.send(serve_test.CANCEL, struct.pack('<Q', gq[0]))
            run_many(e, [gq])
        e.release(S0 + 20 + attempt)
        if len(runners) >= a.runners_max:
            break
        i = len(runners)
        r = e.submit(S0 + 1 + i, T[a.runner * i:a.runner * i + a.runner // 2], max_new=a.runner_new, keep=False, stop=())
        runners.append(r)
        watch.append(r[0])
        run_many(e, [r], until=lambda o: o[r[0]]['t_first'] is not None or o[r[0]]['waits'] or o[r[0]]['reason'] is not None)
    need(bool(got[gq[0]]['waits']), 'a giant waits (kWait kinds %s; %d giants sent, %d runners)' % (got[gq[0]]['waits'], attempt + 1, len(runners)))
    for r in runners:
        e.send(serve_test.CANCEL, struct.pack('<Q', r[0]))
    out = run_many(e, runners + [gq])
    g = out[gq[0]]
    first_end = min(out[r[0]]['t_done'] for r in runners)
    check(g['reason'] in ('stop', 'length'), 'the giant was not refused: it ran (%s %s)' % (g['reason'], g['error']))
    check(g['t_first'] is not None and g['t_first'] >= first_end, 'it started once a runner had ended (its first token %.1f s after)' % ((g['t_first'] or 0) - first_end))
    check(e.stats()['image_numbers'] == 0, 'image_numbers 0 after it')
    # (b) kept conversations beside a giant: the engine keeps a room free between requests (max(256 MiB, 1/16 of the pool), serve.cpp
    # Server()) and sends idle conversations to the SSD tier to keep it, so kept conversations never leave less free than a giant needs to
    # go on (e.g. 24 kept, 0 in memory, 23 on the SSD, 15 free against a giant's 4). The premise is what that room costs them: they are added
    # until the store cannot hold them beside it (some on the SSD tier), then a giant runs beside them and none of them is lost
    kept, s1 = 0, e.stats()
    unres = lambda st: st['pool_free'] - st['pool_reserved']
    while s1['conv_on_disk'] < 2 and kept < a.kept_max:
        k = e.run(S0 + 40 + kept, T[10000 * kept:10000 * kept + a.kept_tokens], max_new=4, keep=True)
        check(k['reason'] in ('stop', 'length'), 'kept conversation %d' % (kept + 1))
        kept += 1
        s1 = e.stats()
    print('  %d kept conversations: %d numbers free and unreserved, %d in memory, %d on the SSD (spills %d)'
          % (kept, unres(s1), s1['conv_in_memory'], s1['conv_on_disk'], s1['spills_total']))
    need(s1['conv_on_disk'] >= 1, 'the store cannot hold the kept conversations beside the room it keeps: %d of %d on the SSD tier'
         % (s1['conv_on_disk'], kept))
    g2 = run_many(e, [pixel_submit(e, S0 + 39, T[200000:200100], giant, max_new=16, top=1, tail=T[300000:300020], pull=True)])
    g2 = list(g2.values())[0]
    s2 = e.stats()
    check(g2['reason'] in ('stop', 'length'), 'the giant beside kept conversations ran (%s %s)' % (g2['reason'], g2['error']))
    check(s2['conv_in_memory'] + s2['conv_on_disk'] >= s1['conv_in_memory'] + s1['conv_on_disk'],
          'no kept conversation was lost to it (in memory %d -> %d, on the SSD %d -> %d)'
          % (s1['conv_in_memory'], s2['conv_in_memory'], s1['conv_on_disk'], s2['conv_on_disk']))
    check(s2['image_numbers'] == 0, 'image_numbers 0 after it')


def t_readagain(a, e, T, img):
    # The one way a flight loses its state and is read again on this engine: its response reaches its window and it goes on at the next
    # factor in a session of its own, made cold (serve.cpp cross(): its prompt and reply so far read again at the new factor). Pool pressure
    # cannot do it: a line with a request in flight is never idle for another request (reclaim::idle_for_taker), so no flight loses its line.
    st = e.stats()
    need(st['extend'] == 1 and st['ctx_limit'] > a.window, 'the engine runs past the %d-position window (extend %d, context %d)' % (a.window, st['extend'], st['ctx_limit']))
    imgs = [img] * a.images
    tail = list(T[5000:5020])
    n_img = a.images * rows_of(img[0], img[1])
    long_text = [T[i % len(T)] for i in range(a.window - a.before - n_img - len(tail))]  # the prompt ends a.before positions before the window
    def one(session):
        req = pixel_submit(e, session, long_text, imgs, max_new=a.before + a.past, top=1, tail=tail, pull=True)
        seen = {}

        def first(r):
            if r == req[0]:
                seen['numbers'] = e.stats()['image_numbers']  # while it decodes: its rows went at its read's end
        o = run_many(e, [req], on_tokens=first)[req[0]]
        return req, o, seen.get('numbers')
    req0, alone, _ = one(S0 + 50)
    need(alone['reason'] in ('stop', 'length') and len(alone['ids']) > a.before, 'the request alone ran past the window (%s, %d tokens)' % (alone['reason'], len(alone['ids'])))
    need(e.pulls_of(req0[0]).count(0) >= 2, 'alone, it crossed and was read again: image 1 pulled again (%s)' % e.pulls_of(req0[0])[:8])
    e.release(S0 + 50)
    req, o, numbers_then = one(S0 + 51)
    pulls = e.pulls_of(req[0])
    check(numbers_then == 0, 'image_numbers %s at its first token (its rows freed at its read\'s end)' % numbers_then)
    check(pulls.count(0) >= 2 and sorted(set(pulls)) == list(range(a.images)), 'read again at the next factor, it pulled its images again (%s)' % pulls)
    check(o['ids'] == alone['ids'] and o['lp'] == alone['lp'], 'its reply equals its alone run, ids and logprobs (%d tokens)' % len(alone['ids']))
    check(e.stats()['image_numbers'] == 0, 'all ended: image_numbers 0')
    e.release(S0 + 51)


def t_followup(a, e, T, img):
    imgs = [img] * a.images
    text, tail = T[7000:7100], T[9000:9020]
    one = run_many(e, [pixel_submit(e, S0 + 30, text, imgs, max_new=32, top=1, tail=tail, pull=True)])
    one = list(one.values())[0]
    need(one['reason'] in ('stop', 'length') and one['ids'], 'turn 1 ran (%d tokens)' % len(one['ids']))
    s0 = e.stats()
    # turn 2: the same prompt, the reply, and a question; the same spans (the images where they were)
    rid = e.next_id
    req = pixel_submit(e, S0 + 30, text, imgs, max_new=16, top=1, tail=list(tail) + list(one['ids']) + list(T[11000:11030]), pull=True)
    assert req[0] == rid
    samples = []

    def first(r):
        samples.append(e.stats()['image_numbers'])
    two = run_many(e, [req], on_tokens=first)
    two = list(two.values())[0]
    s1 = e.stats()
    check(two['reason'] in ('stop', 'length'), 'turn 2 ran (%s %s)' % (two['reason'], two['error']))
    check(e.pulls_of(rid) == [], 'turn 2 sent no kPull (its restart is past every image): %s' % e.pulls_of(rid))
    check(samples == [0] and s1['image_numbers'] == 0, 'turn 2 took no image rows (image_numbers %s at its first token, %d after)' % (samples, s1['image_numbers']))
    # spills_total counts every write to the SSD tier, the store's write-behind copies included (store_core.cpp slot_image /
    # chunk images / bookmarks), so it rises without any eviction: an eviction shows as a conversation leaving memory or going to disk
    check(s1['conv_in_memory'] >= s0['conv_in_memory'] and s1['conv_on_disk'] <= s0['conv_on_disk'],
          'turn 2 evicted nothing (in memory %d -> %d, on the SSD %d -> %d; SSD writes %d -> %d, write-behind included)'
          % (s0['conv_in_memory'], s1['conv_in_memory'], s0['conv_on_disk'], s1['conv_on_disk'], s0['spills_total'], s1['spills_total']))
    e.release(S0 + 30)


def t_followbusy(a, e, T, img):
    imgs = [img] * a.images
    text, tail = T[7000:7100], T[9000:9020]
    one = run_many(e, [pixel_submit(e, S0 + 90, text, imgs, max_new=32, top=1, tail=tail, pull=True)])
    one = list(one.values())[0]
    need(one['reason'] in ('stop', 'length') and one['ids'], 'turn 1 ran (%d tokens)' % len(one['ids']))
    # the encoder's work areas go back once turn 1's last image is encoded: turn 2 finds them out (the incident's premise)
    t_gone = time.time() + a.areas_wait_s
    while e.stats()['tenant_groups_3'] != 0 and time.time() < t_gone:
        pass
    need(e.stats()['tenant_groups_3'] == 0, 'the encoder\'s work areas were given back before turn 2 (STATS tenant_groups_3 0)')
    # a text decoder beside it, so that turn 2 is read in pieces and a lease tick falls between its begin and its first piece
    dec = e.submit(S0 + 91, T[60000:66000], max_new=a.dec_new, keep=False, stop=())
    run_many(e, [dec], until_first=True)
    try:
        with open(a.engine_log, errors='replace') as f:
            f.seek(0, 2)
            log0 = f.tell()
    except OSError as x:
        need(False, 'rank 0\'s engine log is readable (%s)' % x)
    # turn 2: the same prompt, the reply, and a long question; the same spans (the images where they were)
    rid = e.next_id
    req = pixel_submit(e, S0 + 90, text, imgs, max_new=16, top=1, tail=list(tail) + list(one['ids']) + list(T[11000:11000 + a.new_text]), pull=True)
    assert req[0] == rid
    watch.append(rid)
    out = run_many(e, [req, dec], until=lambda o: o[rid]['reason'] is not None)
    two = out[rid]
    e.send(serve_test.CANCEL, struct.pack('<Q', dec[0]))
    run_many(e, [dec])
    check(two['reason'] in ('stop', 'length') and not two['error'], 'turn 2 ran, no error (%s %s)' % (two['reason'], two['error']))
    check(e.pulls_of(rid) == [], 'turn 2 sent no kPull (its restart is past every image): %s' % e.pulls_of(rid))
    with open(a.engine_log, errors='replace') as f:
        f.seek(log0)
        lines = f.read().splitlines()
    takes = [ln for ln in lines if re.search(r'work area 0 -> [1-9]\d* groups', ln)]
    check(not takes, 'turn 2 took none of the encoder\'s work areas (a read that reaches no image owes the encoder nothing): %d take line(s) %s' % (len(takes), takes[:2]))
    e.release(S0 + 90)


def t_newest(a, e, T, img):
    imgs = [img] * a.images
    text, tail = T[7000:7100], T[9000:9020]
    one = run_many(e, [pixel_submit(e, S0 + 60, text, imgs, max_new=32, top=1, tail=tail, pull=True)])
    one = list(one.values())[0]
    need(one['reason'] in ('stop', 'length') and one['ids'], 'turn 1 ran (%d tokens)' % len(one['ids']))
    # a text decoder beside it: the engine publishes STATS from its decode steps while turn 2's read waits for its new image
    dec = e.submit(S0 + 61, T[60000:66000], max_new=a.dec_new, keep=False, stop=())
    run_many(e, [dec], until_first=True)
    # turn 2: the same prompt, the reply, a question and one new image; the old images where they were
    gaps = [[] for _ in range(a.images)] + [list(tail) + list(one['ids']) + list(T[11000:11030])]
    rid = e.next_id
    e.answer = lambda r, k, b: None if (r == rid and k == a.images) else b  # the new image is held back until STATS was read
    req = pixel_submit(e, S0 + 60, text, imgs + [img], max_new=16, top=1, gaps=gaps, tail=T[12000:12020], pull=True)
    assert req[0] == rid
    run_many(e, [req, dec], until=lambda o: a.images in e.pulls_of(rid) or o[rid]['reason'] is not None)
    need(e.pulls_of(rid) == [a.images], 'turn 2 asked for its new image only (its restart past every older image): %s' % e.pulls_of(rid))
    held = [e.stats()['image_numbers'] for _ in range(2)]
    e.answer = None
    e.send(PIXELS, struct.pack('<QII', rid, a.images, 0) + img[2])
    e.send(serve_test.CANCEL, struct.pack('<Q', dec[0]))
    out = run_many(e, [req, dec])
    want = -(-rows_of(img[0], img[1]) // PER_NUMBER)
    allr = -(-(a.images + 1) * rows_of(img[0], img[1]) // PER_NUMBER)
    check(out[rid]['reason'] in ('stop', 'length'), 'turn 2 ran (%s %s)' % (out[rid]['reason'], out[rid]['error']))
    # its rows are taken when the image is encoded: while it waits for the pixels it holds none, at most that image's
    check(held and max(held) <= want, 'while its read waited for the new image it held at most that image\'s %d numbers (STATS image_numbers %s), '
          'never the conversation\'s %d' % (want, held, allr))
    check(e.stats()['image_numbers'] == 0, 'image_numbers 0 after it')
    e.release(S0 + 60)


def t_standstill(a, e, T, img):
    """A pulling reader and decoders that wait to grow in a full store do not wait for each other for
    ever, whatever the count of decoders and whether a disk tier exists: the giant reads on to its first token and never waits for room."""
    import threading
    giant = [img] * a.many
    rows = a.many * rows_of(img[0], img[1])
    # the giant first, its pixels a little late, so that it is begun and mid-read when the store runs out
    late = []
    def answer_late(r, k, b):
        late.append((time.time() + a.pixel_delay_s, r, k, b))
        return None
    def sender():
        while True:
            time.sleep(0.02)
            due = [x for x in list(late) if x[0] <= time.time()]
            for x in due:
                late.remove(x)
                e.send(PIXELS, struct.pack('<QII', x[1], x[2], 0) + x[3])
    lock, send0 = threading.Lock(), e.send

    def send_locked(t, p):  # the sender thread and this one write to one socket: whole frames, one at a time
        with lock:
            send0(t, p)
    e.send = send_locked
    threading.Thread(target=sender, daemon=True).start()
    e.answer = answer_late
    unres = lambda st: st['pool_free'] - st['pool_reserved']
    decs = []

    def add_decoders(leave):
        # decoders that fill what is left but `leave` numbers; their horizons are short (--grow-ahead 1024), so they keep asking for extensions.
        # Each is sized with a margin (the engine's need is its prompt, the horizon and its draft rows: more than the count here) and one that
        # waits for its line is cancelled and sent again smaller, so no decoder waits out the giant's read unadmitted (a decoder one number
        # too big waits for a slot until the giant has its first token, and the store never runs out beside it)
        free = unres(e.stats())
        shrink, tries = 0, 0
        while free > leave + 2 and len(decs) < a.runners_max and tries < 8:
            tries += 1
            size = max(1000, min(a.runner, (free - leave - 4 - shrink) * 16384 // 5 - 1024 - 64))
            sid = S0 + 71 + tries
            d = e.submit(sid, T[a.runner * len(decs):a.runner * len(decs) + size], max_new=a.runner_new, keep=False, stop=())
            o = run_many(e, [d], until=lambda o: o[d[0]]['t_first'] is not None or o[d[0]]['waits'] or o[d[0]]['reason'] is not None)[d[0]]
            if o['t_first'] is None:  # it waits for its line (or ended): not one of the decoders; a smaller one next
                e.send(serve_test.CANCEL, struct.pack('<Q', d[0]))
                run_many(e, [d])
                shrink += 3
                print('  a decoder of %d tokens waited for its line (%s): sent again %d numbers smaller' % (size, o['waits'] or o['reason'], shrink))
                free = unres(e.stats())
                continue
            decs.append(d)
            watch.append(d[0])
            free = unres(e.stats())
            print('  %d decoders (the last of %d tokens): %d numbers free and unreserved' % (len(decs), size, free))
    if a.decoders_first:
        # the decoders first, leaving the giant its line and its rows' allowance (estimated: --giant-room); beside a
        # decoder the gap rule reads the giant in pieces (and above whole_rows rows it is read in pieces anyway)
        room = a.giant_room or (numbers(100 + rows + 20 + 1024) + -(-min(rows, 16384 + 2 * rows_of(img[0], img[1])) // PER_NUMBER) + 2)
        add_decoders(room)
    gq = pixel_submit(e, S0 + 70, T[:100], giant, max_new=8, top=1, tail=T[500:520], pull=True)
    watch.append(gq[0])
    run_many(e, [gq] + decs, until=lambda o: len(e.pulls_of(gq[0])) >= 4 or o[gq[0]]['reason'] is not None)
    need(len(e.pulls_of(gq[0])) >= 4, 'the giant (%d images, %d rows) is begun and reading' % (a.many, rows))
    t_dec = time.time()  # from here a wait for the store's room is one in the middle of its read
    s0 = e.stats()
    arm = '%s, %s%s' % ('a disk tier' if s0['disk_cap_bytes'] > 0 else 'no disk tier', 'one decoder' if a.runners_max == 1 else 'up to %d decoders' % a.runners_max,
                        ', decoders first' if a.decoders_first else '')
    if not a.decoders_first:
        add_decoders(0)
    t0 = time.time()
    out = run_many(e, [gq] + decs, until=lambda o: o[gq[0]]['t_first'] is not None or o[gq[0]]['reason'] is not None or time.time() - t0 > a.deadline_s)
    g = out[gq[0]]
    t_end = g['t_first'] or time.time()
    s1 = e.stats()
    # the premise, the same on every build: a decoder was told its reservation cannot grow while the giant was still reading
    grow_waits = sum(1 for d in decs for k, t in zip(out[d[0]]['waits'], out[d[0]].get('wait_t', [])) if k == 2 and t_dec <= t <= t_end)
    room_waits = sum(1 for k, t in zip(g['waits'], g.get('wait_t', [])) if k == 2 and t_dec <= t <= t_end)
    print('  %s: the giant: %s after %.0f s (deadline %.0f s); decoders told they cannot grow %d times, the giant told it waits for room %d times;'
          ' parked by a standstill %d -> %d, went on %d -> %d'
          % (arm, 'first token' if g['t_first'] else 'nothing', time.time() - t0, a.deadline_s, grow_waits, room_waits, s0['park_total'], s1['park_total'],
             s0['park_return_total'], s1['park_return_total']))
    check(g['t_first'] is not None, 'the giant read on to its first token beside decoders that wait for their extensions (no lock; %s)' % arm)
    check(room_waits == 0, 'once the decoders ran, the giant never waited for the store\'s room (its rows\' allowance)')
    for d in decs:
        e.send(serve_test.CANCEL, struct.pack('<Q', d[0]))
    if g['t_first'] is None:
        e.send(serve_test.CANCEL, struct.pack('<Q', gq[0]))
    e.answer = None
    run_many(e, [gq] + decs)
    need(grow_waits > 0, 'the store ran out while the giant read: a decoder heard that its reservation cannot grow (%d times)' % grow_waits)


def t_lend(a, e, T, img):
    """An image read that waits for pixels lends its line to the request that waits to grow, and to nothing else (the module's lend entry)."""
    import hashlib
    import json
    import threading
    per = rows_of(img[0], img[1])
    ga = a.grow_ahead
    ext_n = numbers(ga - ga // 4 + 1)  # the numbers the decoder asks for at its reservation's end
    warm_n = numbers_e(RATE_PIECES * a.short_piece + 2 * a.short_cap)  # five pieces read for a rate, then the line's floor of two pieces
    want_n = ext_n + warm_n + a.short_margin
    lo_p, hi_p = 0, 4_000_000  # the shortest prompt the engine counts want_n numbers for
    while lo_p < hi_p:
        mid_p = (lo_p + hi_p) // 2
        lo_p, hi_p = (mid_p + 1, hi_p) if numbers_e(mid_p) < want_n else (lo_p, mid_p)
    many = -(-lo_p // per) if a.short else a.many
    giant = [img] * many
    rows = many * per
    if a.short:
        need(numbers_e(rows + 120) > ext_n + warm_n, 'the short giant (%d images, %d numbers by the engine\'s count) could lend to the decoder (extension %d numbers, %d for the read to warm up)'
             % (many, numbers_e(rows + 120), ext_n, warm_n))
    else:
        need(numbers(rows + 120) >= ext_n + 12, 'the giant\'s line (%d numbers) holds more than the decoder\'s extension (%d numbers) and a margin: a larger image or --many'
             % (numbers(rows + 120), ext_n))
    need(not a.short or a.control or a.against, 'the short arm is judged against its control: --against FILE')
    try:  # the engine's log is the direct witness of a lend, so it must be there; only what it gets from now on counts (it may hold earlier runs)
        log0 = os.path.getsize(a.engine_log)
    except OSError:
        log0 = None
    need(log0 is not None, 'rank 0\'s engine log is readable (--engine-log %s)' % a.engine_log)
    fnew = a.filler_new or ga  # their reply fills the horizon: they ask for no extension and outlast the decoder's wait by a quarter of it
    need(fnew <= ga < a.lend_dec_new, 'the fillers\' replies (%d) fit the horizon (--grow-ahead %d) and the decoder\'s (%d) is longer' % (fnew, ga, a.lend_dec_new))
    late = []

    def answer_late(r, k, b):
        late.append((time.time() + a.pixel_delay_s, r, k, b))
        return None

    def sender():
        while True:
            time.sleep(0.02)
            for x in [x for x in list(late) if x[0] <= time.time()]:
                late.remove(x)
                e.send(PIXELS, struct.pack('<QII', x[1], x[2], 0) + x[3])
    lock, send0 = threading.Lock(), e.send

    def send_locked(t, p):  # the sender thread and this one write to one socket: whole frames, one at a time
        with lock:
            send0(t, p)
    e.send = send_locked
    threading.Thread(target=sender, daemon=True).start()
    e.answer = answer_late
    s0 = e.stats()
    disk = s0['disk_cap_bytes'] > 0
    unres = lambda st: st['pool_free'] - st['pool_reserved']
    room = a.giant_room or (numbers(100 + rows + 20 + 8) + -(-min(rows, 16384 + 2 * per) // PER_NUMBER) + 2)
    # the decoder first (a short prompt, a reply longer than the horizon), then fillers that leave the giant its line and its allowance
    d = e.submit(S0 + 90, T[:a.dec_prompt], max_new=a.lend_dec_new, keep=False, stop=())
    watch.append(d[0])
    need(run_many(e, [d], until_first=True)[d[0]]['t_first'] is not None, 'the decoder decodes')
    fillers = []
    free, shrink, tries = unres(e.stats()), 0, 0
    while free > room + 2 and len(fillers) < a.runners_max and tries < 12:
        tries += 1
        size = max(1000, min(a.runner, (free - room - 4 - shrink) * 16384 // 5 - fnew - 64))
        f = e.submit(S0 + 100 + tries, T[a.runner * len(fillers):a.runner * len(fillers) + size], max_new=fnew, keep=False, stop=())
        o = run_many(e, [f], until=lambda o: o[f[0]]['t_first'] is not None or o[f[0]]['waits'] or o[f[0]]['reason'] is not None)[f[0]]
        if o['t_first'] is None:  # it waits for its line: sent again smaller
            e.send(serve_test.CANCEL, struct.pack('<Q', f[0]))
            run_many(e, [f])
            shrink += 3
            continue
        fillers.append(f)
        watch.append(f[0])
        free = unres(e.stats())
        print('  %d fillers (the last of %d tokens): %d numbers free and unreserved (the giant needs about %d)' % (len(fillers), size, free, room))
    free = unres(e.stats())
    need(free < room + ext_n, 'the store is full beside the decoder: %d numbers free and unreserved, under the giant\'s %d and the decoder\'s extension %d' % (free, room, ext_n))
    # the decoder decodes until its reservation cannot grow (the reply is longer than the horizon: after some 3/4 of it)
    need(fillers, 'fillers hold the rest of the store beside the decoder (none was made: the store is full already)')
    reqs = [d] + fillers
    t_dec, last = time.time(), time.time()

    def decoder_waits(o):
        nonlocal last
        if time.time() - last > 60:
            last = time.time()
            print('  the decoder: %d tokens, %.0f s' % (len(o[d[0]]['ids']), last - t_dec))
            sys.stdout.flush()
        return 2 in o[d[0]]['waits'] or any(o[r[0]]['reason'] is not None for r in reqs) or time.time() - t_dec > a.dec_wait_s
    out = run_many(e, reqs, until=decoder_waits)
    need(all(out[r[0]]['reason'] is None for r in reqs), 'the decoder and the fillers still run (%s)' % [out[r[0]]['reason'] for r in reqs])
    need(2 in out[d[0]]['waits'], 'the decoder heard that its reservation cannot grow after %d tokens (kWait pool)' % len(out[d[0]]['ids']))
    # the giant, read in pieces beside it; arrivals of one number more than the store has spare
    gq = pixel_submit(e, S0 + 70, T[:100], giant, max_new=a.giant_new, top=1, tail=T[500:520], pull=True)
    watch.append(gq[0])
    run_many(e, [gq] + reqs, until=lambda o: len(e.pulls_of(gq[0])) >= 4 or o[gq[0]]['reason'] is not None)
    need(len(e.pulls_of(gq[0])) >= 4, 'the giant (%d images, %d rows) is begun and reading beside the decoder' % (many, rows))
    t_begun = time.time()
    n0 = len(e.res[d[0]]['ids'])
    st = e.stats()
    p0, free0 = st['park_total'], unres(st)
    arr_tokens = max(1000, (free0 + 4) * 16384 // 5)  # four numbers over the spare: a step of the line's numbers is one to three
    arrivals, t_park, t_stat, next_arr, k = [], None, t_begun, t_begun + a.arrival_s, 0

    def stop(o):
        now = time.time()
        return o[gq[0]]['t_first'] is not None or o[gq[0]]['reason'] is not None or now > t_begun + a.deadline_s or now >= next_arr or now - t_stat >= 5
    while True:
        out = run_many(e, [gq] + reqs + arrivals, until=stop)
        g, now = out[gq[0]], time.time()
        if g['t_first'] is not None or g['reason'] is not None or now > t_begun + a.deadline_s:
            break
        if now - t_stat >= 5:
            t_stat = now
            if t_park is None and e.stats()['park_total'] > p0:
                t_park = time.time()
        if now >= next_arr:
            next_arr, k = now + a.arrival_s, k + 1
            arrivals.append(e.submit(S0 + 300 + k, T[:arr_tokens], max_new=8, keep=False, stop=()))
            watch.append(arrivals[-1][0])
    t_end = g['t_first'] or time.time()
    p_read = e.stats()['park_total']  # parks during the read, to the first token (the log's counts below are exact; this one is read 0.6 s after it)
    need(all(out[r[0]]['reason'] is None for r in reqs), 'the decoder and the fillers still run: the store stayed full during the read (%s)' % [out[r[0]]['reason'] for r in reqs])
    toks = len(out[d[0]]['ids']) - n0  # until the giant's first token
    # the window goes on after the first token (--after-s): the park for the reply's horizon comes there. Then the giant's reply ends and the decoder goes on
    # to n0 + --dec-after tokens: greedy replies, so what it says must be what the control's says
    t_win = t_end + a.after_s
    out = run_many(e, [gq] + reqs + arrivals, until=lambda o: time.time() >= t_win)
    fillers_alive = all(out[r[0]]['reason'] is None for r in fillers)  # at the window's end, where the measurement ends
    n_target, t_dead = n0 + a.dec_after, time.time() + a.dec_resume_s
    out = run_many(e, [gq] + reqs + arrivals, until=lambda o: (o[gq[0]]['reason'] is not None and len(o[d[0]]['ids']) >= n_target) or time.time() > t_dead)
    need(out[gq[0]]['reason'] is not None, 'the giant\'s reply ended (DONE) within --dec-resume-s')
    need(len(out[d[0]]['ids']) >= n_target, 'the decoder went on to %d tokens once the giant\'s room was free (it has %d)' % (n_target, len(out[d[0]]['ids'])))
    need(fillers_alive, 'the fillers still decode at the end of the window (a filler that ended makes a gap in one arm only)')

    def gap_in(o):  # the longest time without a token frame while the giant reads and for --after-s after its first token
        ts = [t for t in o.get('tok_t', []) if t_begun <= t <= t_win]
        return max(b - a_ for a_, b in zip([t_begun] + ts, ts + [t_win]))
    gap_s = gap_in(out[d[0]])
    f_gap = max(gap_in(out[r[0]]) for r in fillers)  # the fillers decode all through: what a park costs the others shows here, in the control too
    f_toks = sum(sum(1 for t in out[r[0]].get('tok_t', []) if t_begun <= t <= t_win) for r in fillers)
    ids_d, ids_g = out[d[0]]['ids'], out[gq[0]]['ids']
    d_hashes = [hashlib.sha256(struct.pack('<%dI' % k, *ids_d[:k])).hexdigest() for k in range(2048, n_target + 1, 2048)]
    g_sha = hashlib.sha256(struct.pack('<%dI' % len(ids_g), *ids_g)).hexdigest()
    st = e.stats()
    p1 = st['park_total']
    let_in = [x[0] for x in arrivals if out[x[0]]['t_first'] is not None and out[x[0]]['t_first'] < min(t_park or t_end, t_end)]
    giant_s = t_end - t_begun
    try:
        with open(a.engine_log, errors='replace') as f:
            f.seek(log0)
            lines = f.read().splitlines()
    except OSError as x:
        need(False, 'rank 0\'s engine log is still readable (%s)' % x)
    lends = sum(1 for ln in lines if ' lends ' in ln and 'to req %d while' % d[0] in ln)
    refused = [m for m in (re.search(r'does not lend to req %d: (.*?)(?: \(rate ([\d.]+) positions/s, runway (-?\d+) positions, (-?\d+) left, a park ([\d.]+) s, two parks ([\d.]+) s,'
                                    r' tier free (\d+) B, needs (\d+) B\))?$' % d[0], ln) for ln in lines) if m]
    parks_mid = sum(1 for ln in lines if 'req %d parked' % d[0] in ln and 'the read that lent it room needs it back' in ln)
    parks_end = sum(1 for ln in lines if 'req %d parked' % d[0] in ln and 'needs the reply\'s horizon' in ln)
    ended_lent = sum(1 for ln in lines if ('serve: req %d: its read ended with its line lent' % gq[0]) in ln)
    arm = 'control' if a.control else 'lend'
    arm = ('short ' if a.short else '') + arm
    print('  %s, %s: the giant: %s after %.1f s; the decoder %d tokens meanwhile, its longest gap %.1f s, the fillers\' %d frames and longest gap %.1f s; parks %d -> %d%s; '
          '%d arrivals sent, %d let in before the park or the giant\'s first token; lend lines in the log: %d'
          % ('a disk tier' if disk else 'no disk tier', arm, 'first token' if g['t_first'] else 'nothing', giant_s, toks, gap_s, f_toks, f_gap, p0, p1,
             ' (first seen %.0f s after the begin)' % (t_park - t_begun) if t_park else '', len(arrivals), len(let_in), lends))
    check(g['t_first'] is not None, 'the giant read on to its first token (no lock)')
    if a.control or not disk:
        check(toks == 0 and lends == 0, 'the control: the decoder at its reservation\'s end gets no token while the giant reads (%d) and the log has no lend line (%d)' % (toks, lends))
    elif a.short:
        # The arm passes on one thing: the engine's own refusal, for the reason it expects: the lend does not pay (its numbers: the runway at the rate of
        # the read's last pieces against two parks). A lend made, a refusal for no rate yet or for the tier, or no refusal line at all is NOT REACHED
        # with the engine's numbers printed: the giant must be sized again (--short-margin, --short-piece, --short-cap).
        why = ['%s%s' % (m.group(1), ' (runway %s positions at %s positions/s, two parks %s s)' % (m.group(3), m.group(2), m.group(6)) if m.group(2) else '') for m in refused]
        need(lends == 0, 'the engine did not lend in the short arm: %d lend lines (the gate said the lend pays: a shorter giant)' % lends)
        pays = [m for m in refused if m.group(1) == 'the lend does not pay']
        need(bool(pays), 'the engine refused the short read because the lend does not pay (it said: %s)' % (why or 'nothing'))
        m = pays[-1]
        rate_, runway_, left_, two_ = max(float(m.group(2)), 1e-9), int(m.group(3)), int(m.group(4)), float(m.group(6))
        check(min(runway_, left_) / rate_ < two_, 'the engine\'s own numbers: %d positions of runway at %.0f positions/s is %.1f s, under two parks (%.1f s)' % (min(runway_, left_), rate_, min(runway_, left_) / rate_, two_))
        check(p_read == p0 and toks == 0, 'the short read took no park and gave the decoder no token (%d parks to the first token, %d tokens)' % (p_read - p0, toks))
    else:
        check(toks > 0, 'the decoder got tokens while the giant waited for pixels (%d)' % toks)
        check(lends >= 1, 'rank 0\'s log says the giant lent room to the decoder (%d lend lines since the test began)' % lends)
        if refused:
            print('  the gate refused %d times first or between: %s' % (len(refused), sorted(set(m.group(1) for m in refused))))
        if a.giant_new >= ga:
            # the end-of-read arm: the giant's reply horizon (--giant-new, at least --grow-ahead) holds the lent room, so the read ends with its line still
            # lent and the horizon's park comes after the first token; anything else is NOT REACHED
            need(ended_lent >= 1, 'the giant\'s read ended with its line lent (%d lines): the lend must be made from its reply horizon (--giant-new >= --grow-ahead)' % ended_lent)
            need(parks_end == 1, 'the decoder was parked after the giant\'s first token for the reply\'s horizon (%d such park lines in the log)' % parks_end)
            check(parks_mid == 0, 'no park during the read (%d park lines for the room back)' % parks_mid)  # the log decides: STATS lags a park
        else:
            check(parks_end == 0, 'no park after the first token in this arm (%d)' % parks_end)
    gw = list(zip(out[gq[0]]['waits'], out[gq[0]].get('wait_t', [])))
    pool_at = [t for k, t in gw if k == 2 and t < t_end]
    if pool_at and not (a.control or not disk):  # the giant heard that its lent line waits for room: that wait ends where its piece goes on, not at its reply
        none_at = [t for k, t in gw if k == 0 and t > pool_at[0]]
        check(bool(none_at) and min(none_at) <= t_end + 0.05, 'the giant\'s wait for its line\'s room (heard at %.1f s) ended by its first token (%s)' % (pool_at[0] - t_begun, 'at %.1f s' % (min(none_at) - t_begun) if none_at else 'never'))
    check(p_read - p0 <= 1 and parks_mid + parks_end <= 1, 'the decoder was parked at most once (%d to the first token, %d park lines in the log, %d to the window\'s end)' % (p_read - p0, parks_mid + parks_end, p1 - p0))
    check(not let_in, 'no arrival was let in before the park or the giant\'s first token: %s' % let_in)
    if a.record:
        with open(a.record, 'a') as f:
            f.write(json.dumps({'arm': arm, 'giant_s': giant_s, 'decoder_tokens': toks, 'gap_s': gap_s, 'filler_frames': f_toks, 'filler_gap_s': f_gap, 'parks': p1 - p0, 'many': many,
                                'delay_s': a.pixel_delay_s, 'giant_new': a.giant_new, 'd_hashes': d_hashes, 'g_sha': g_sha}) + '\n')
    if a.against:
        with open(a.against) as f:
            ref = [json.loads(ln) for ln in f if ln.strip()]
        ref = [x for x in ref if x['arm'] == ('short control' if a.short else 'control') and x['many'] == many and x['delay_s'] == a.pixel_delay_s and x.get('giant_new', 8) == a.giant_new and 'd_hashes' in x]
        need(bool(ref), '%s holds a control arm of the same size, --short, --pixel-delay-s and --giant-new' % a.against)
        c, c_toks, c_gap = ref[-1]['giant_s'], ref[-1]['decoder_tokens'], ref[-1]['gap_s']
        park = 0 if a.short else a.park_s
        check(giant_s <= c * (1 + a.noise) + park,
              'the giant\'s own time %.1f s against the control\'s %.1f s: within %.0f %% and %.0f s for the park' % (giant_s, c, 100 * a.noise, park))
        check(toks >= c_toks * (1 - a.noise), 'the decoder\'s tokens %d against the control\'s %d: not fewer' % (toks, c_toks))
        check(gap_s <= c_gap * (1 + a.noise) + park, 'the decoder\'s longest gap %.1f s against the control\'s %.1f s: within %.0f %% and %.0f s for the park' % (gap_s, c_gap, 100 * a.noise, park))
        # the others: decoders that decode all through (the control's too) are what a park costs; the lend must not make them worse than the control's
        c_ff, c_fg = ref[-1]['filler_frames'], ref[-1]['filler_gap_s']
        print('  the fillers\' token frames %d (the control\'s %d): printed only, a decoding borrower slows them by a stream in the batch' % (f_toks, c_ff))
        check(f_gap <= c_fg * (1 + a.noise) + park, 'the fillers\' longest gap %.1f s against the control\'s %.1f s: within %.0f %% and %.0f s for the park' % (f_gap, c_fg, 100 * a.noise, park))
        m = min(len(d_hashes), len(ref[-1]['d_hashes']))
        check(m > 0 and d_hashes[:m] == ref[-1]['d_hashes'][:m], 'the decoder\'s reply equals the control\'s over its first %d tokens (checked every 2,048)' % (2048 * m))
        check(g_sha == ref[-1]['g_sha'], 'the giant\'s reply equals the control\'s (%d tokens)' % len(ids_g))
    for r in reqs + arrivals:
        e.send(serve_test.CANCEL, struct.pack('<Q', r[0]))
    if g['t_first'] is None:
        e.send(serve_test.CANCEL, struct.pack('<Q', gq[0]))
    e.answer = None
    run_many(e, [gq] + reqs + arrivals)


def t_overcap(a, e, T, img):
    cap = e.caps[2]
    need(cap < 1_000_000 and cap < 614400, 'the engine says a cap under the default in kCaps (%d): started with --max-image-rows' % cap)
    per = rows_of(img[0], img[1])
    n = cap // per + 1
    req = pixel_submit(e, S0 + 40, T[:100], [img] * n, max_new=8, tail=T[200:220], pull=True)
    o = run_many(e, [req])[req[0]]
    check(o['reason'] == 'refused' and '--max-image-rows' in o['error'], '%d images of %d rows (%d > %d): %s %r' % (n, per, n * per, cap, o['reason'], o['error']))
    check(e.pulls_of(req[0]) == [], 'no image of it was asked for')
    t = e.run(S0 + 41, T[:300], max_new=8, keep=False)
    check(t['reason'] in ('stop', 'length'), 'the connection serves the next request (%s)' % t['reason'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', required=True, help='FILE:HxW (the first one is the image used)')
    ap.add_argument('--images', type=int, default=40)
    ap.add_argument('--runner', type=int, default=40000, help='wait: each text runner\'s prompt tokens')
    ap.add_argument('--runner-new', type=int, default=6000, help='wait: each runner\'s max_new (they are cancelled once the giant waits)')
    ap.add_argument('--runners-max', type=int, default=6, help='wait: at most this many runners')
    ap.add_argument('--kept-max', type=int, default=24, help='wait: at most this many kept conversations')
    ap.add_argument('--kept-tokens', type=int, default=15000)
    ap.add_argument('--window', type=int, default=1048576, help='readagain: the window of the prompt\'s factor')
    ap.add_argument('--before', type=int, default=64, help='readagain: the prompt ends this many positions before the window')
    ap.add_argument('--past', type=int, default=32, help='readagain: tokens generated past the window')
    ap.add_argument('--dec-new', type=int, default=4000, help='newest: the decoder\'s max_new (cancelled at the end)')
    ap.add_argument('--many', type=int, default=600, help='standstill: the giant\'s images')
    ap.add_argument('--pixel-delay-s', type=float, default=2.0, help='standstill: each image this late (the giant stays mid-read: with the byte window 12 '
                    'small images come at once, so 600 of them take 50 delays; the decoders need some 1,024 tokens to reach their reservation\'s end)')
    ap.add_argument('--deadline-s', type=float, default=1500)
    ap.add_argument('--leases', action='store_true', help='followbusy: protocol 9 (the engine runs --leases): each request stages its lease first')
    ap.add_argument('--new-text', type=int, default=5000, help='followbusy: the new text tokens of turn 2 (it is read in pieces beside the decoder)')
    ap.add_argument('--areas-wait-s', type=float, default=90, help='followbusy: how long the work areas may take to go back after turn 1')
    ap.add_argument('--decoders-first', action='store_true', help='standstill: the decoders before the giant, leaving it --giant-room numbers')
    ap.add_argument('--giant-room', type=int, default=0, help='standstill --decoders-first: the numbers left for the giant (0: its line and allowance, estimated)')
    ap.add_argument('--grow-ahead', type=int, default=131072, help='lend: the engine\'s --grow-ahead (arithmetic only: the decoder\'s extension)')
    ap.add_argument('--dec-prompt', type=int, default=2000, help='lend: the decoder\'s prompt tokens')
    ap.add_argument('--lend-dec-new', type=int, default=200000, help='lend: the decoder\'s max_new (past --grow-ahead; cancelled at the end)')
    ap.add_argument('--filler-new', type=int, default=0, help='lend: each filler\'s max_new (0: --grow-ahead; at most that: it never asks to grow; cancelled at the end)')
    ap.add_argument('--dec-wait-s', type=float, default=10800, help='lend: how long the decoder may take to reach the end of its reservation')
    ap.add_argument('--arrival-s', type=float, default=3.0, help='lend: a new request that needs one number more than the store has spare, this often')
    ap.add_argument('--control', action='store_true', help='lend: the control arm (no lend: DSGB10_NO_LEND=1): the decoder must get no token')
    ap.add_argument('--record', help='lend: append this arm\'s result (a JSON line) to FILE')
    ap.add_argument('--against', help='lend: the control\'s FILE: the giant\'s own time is checked against it')
    ap.add_argument('--short', action='store_true', help='lend: the short-read arm (a giant just above the decoder\'s extension; the engine must not lend)')
    ap.add_argument('--giant-new', type=int, default=8, help='lend: the giant\'s max_new (a horizon\'s worth, with a smaller --grow-ahead, takes the end-of-read branches: the horizon regrow, a park after the first token)')
    ap.add_argument('--after-s', type=float, default=15.0, help='lend: how long the window goes on after the giant\'s first token (a park for its reply\'s horizon comes there)')
    ap.add_argument('--dec-after', type=int, default=4096, help='lend: the decoder is read on to this many tokens past where it stood when the giant began (replies compared with the control\'s)')
    ap.add_argument('--dec-resume-s', type=float, default=1800, help='lend: how long the giant\'s reply and the decoder\'s going on may take')
    ap.add_argument('--short-piece', type=int, default=3072, help='lend --short: the rows a piece has beside decoders (the engine\'s gap rule: about 3,072); five of them are read before the gate has a rate')
    ap.add_argument('--short-cap', type=int, default=8192, help='lend --short: the largest piece (the line\'s floor is two of them past the read)')
    ap.add_argument('--short-margin', type=int, default=1, help='lend --short: the giant\'s line beyond the decoder\'s extension, in numbers')
    ap.add_argument('--noise', type=float, default=0.05, help='lend --against: the rig\'s noise floor')
    ap.add_argument('--park-s', type=float, default=5.0, help='lend --against: seconds allowed for the one park')
    ap.add_argument('--engine-log', default=notreached.default_log('pull_store_test'), help='rank 0\'s engine log, kept when NOT REACHED (lend: read for the lend line)')
    ap.add_argument('case', choices=['wait', 'readagain', 'followup', 'followbusy', 'newest', 'standstill', 'lend', 'overcap'])
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    f, hw = a.image.rsplit(':', 1)
    h, w = (int(x) for x in hw.split('x'))
    img = (h, w, open(f, 'rb').read())
    e = Conn(a.socket, 9 if a.leases else 8)
    if a.leases:
        enable_leases(e)
    try:
        if a.case not in ('overcap', 'followbusy'):  # followbusy runs with leases: the work areas are taken at first use and given back, not held from the start
            encoder_ready(e)
        {'wait': t_wait, 'readagain': t_readagain, 'followup': t_followup, 'followbusy': t_followbusy, 'newest': t_newest, 'standstill': t_standstill,
         'lend': t_lend, 'overcap': t_overcap}[a.case](a, e, T, img)
    except NotReached as x:
        notreached.keep('pull_store_test', a.engine_log, watch)
        print('pull_store_test %s: NOT REACHED (%s)' % (a.case, x))
        sys.exit(2 if fails == 0 else 1)
    print('pull_store_test %s: %s' % (a.case, 'PASS' if fails == 0 else '%d FAILED' % fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
