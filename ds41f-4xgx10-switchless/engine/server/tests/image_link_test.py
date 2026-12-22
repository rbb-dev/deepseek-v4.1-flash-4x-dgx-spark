#!/usr/bin/env python3
"""A chunk number's link to its disk image must be cut whenever the number's content changes (docs/engine.md, Serving:
"A copy goes stale only where the conversation writes again"). The number's image (Store::ndisk) is adopted by the next
holder that writes an image of the number, so a link left behind on a number that was written in place gives that holder
the old content: it reads back different from what it computed, with a valid checksum.

With a disk tier the server spills nothing at a request's end (the imager writes every piece in the background; serve.cpp
Server::evict returns, so no "serve: spill session" line exists on any start with --disk-gib > 0). A stored conversation's pieces
stay in the pool, imaged, until a take needs their numbers; the take hands out the plain free numbers first and then evicts the
least recently used idle conversation's pieces, the last piece first (its end bookmark, its window bookmarks from the latest,
its lists from the latest position down: store_core.cpp evict_piece). A conversation on a line is not evicted. A number two
conversations name (a fork's shared beginning) is freed only when the last of them gives its entry up, so a conversation that shares
numbers with one on a line cannot be evicted down to them: they stay with both.

The sequence, through rank 0's socket (serve_test.py's client), on a pool of 77 numbers, two lines:
  1. A, a long conversation: its full pieces get images at the turn's save.
  2. B, a fork of A at a piece edge: B shares A's pieces wholly below the restart point q (15 lists) and A's window bookmarks
     below it (10 bookmarks, 20 numbers, shared by count).
  3. A kept small filler takes the free line, and fillers that are not kept, each longer than the last, take B's line (the least
     recently used idle one) and then the pool: A, the least recently used, gives its pieces up from its end, and when it has none
     left its shared pieces too, their numbers still named by B: STATS conv_on_disk >= 1 (A has no number in the pool) and
     pool_shared == 0 (B alone names what they shared). The fillers stop with the first that does it, so B is cut at its tail
     at most (its end bookmark first) and keeps its lists.
  4. B again, from a prompt that leaves A's text inside the last shared piece of the first three kv sources: B restarts
     inside that piece and writes it in place (the number is no longer shared).
  5. Two small fillers that are kept: the first takes the free line, the second the least recently used idle one, which is B's.
     Fillers that are not kept, each longer than the last, then take the pool until B too has no number in it
     (conv_on_disk >= 2: A and B), and B's next turn is read back from the disk, compared bit for bit with the same prompt
     prefilled cold in a fresh session. The prompt's restart point is past the piece, so the read-back entries are used.
With --log the run proves each step from rank 0's log and the server's own counts (STATS: shared numbers, conversations on the
disk tier, images written, read-backs); a step that did not happen ends the run with exit 2 ("did not reach the path") and the
counts after every filler, never 0. Exit 0: every step ran and the turn is bit-equal to cold. Exit 1: it ran and the turn differs
(or a piece failed its checksum).

The arithmetic (the engine's constants, path_proof.py; --snap-every is the engine's default 1,024 here). ESTIMATED from those formulas and the
recorded run's STATS (35 numbers shared), not yet measured on this path; the run prints STATS after every filler:
  --pool-tokens 250000: 77 numbers, 76 takeable; the guard is the 77th.
  A, 60,000 positions: lists 20, 20 window bookmarks (1,024 apart for the last 8,192 positions, then 2,048, 4,096, 8,192 apart:
     keep_snap) = 40 numbers, the end bookmark 3: 63 numbers. B, a fork at 49,152: 35 numbers named with A (15 lists, 10 bookmarks),
     its own 4 lists, its prompt's bookmark 2 and its end bookmark 3: 9. 72 of 76 are held, 4 are free.
  A filler of n positions holds, at its end, reservation(n + 2) lists + 2 numbers a kept window bookmark + 3 for the end bookmark:
     9 numbers at 1,024 positions (the small ones), 26 at 10,240, 36 at 18,432, 49 at 34,816, 58 at 51,200, 65 at 63,488. The
     ladder's fillers are 4,096 positions longer each, up to the longest that fits beside a kept small one.
  Step 3: the small filler's 9 numbers are the 4 free and 5 of A's last pieces; each filler of the ladder then needs more than what
     is plain free beside what A, B and the small filler hold, and takes A's pieces (23 numbers only A names, then its shared pieces,
     which free nothing while B names them) and B's end bookmark, 3 numbers, before B's lists.
  Step 5: B (about 60 numbers after step 4) is the least recently used conversation; the two kept small fillers hold 18; a filler
     that needs more than is plain free takes B's pieces down to what its own need leaves, and the next longer one takes the rest.
Token file: the fillers' text lies past A's and B's (OFF 100,000, a new start SPACE 3,000 after the last, the longest filler last). The run needs
  OFF + SPACE * (2 * the ladder's length + 4) + the longest filler's positions ids: 100,000 + 3,000 * 34 + 61,440 = 263,440 for the ladder of 15
  fillers of this pool (the old test needed 170,000). synth400k.npy (400,000) holds it; a default tokens.npy that does not ends the run at its
  start with exit 2, "the token file holds the fillers".
Engine settings (engine-test.sh takes them as one string; the context is lowered to what the fillers need; a 1 GiB tier of its own:
a cold cache, COLD_CACHE=1 with a temporary --disk-tag, whose files go at once afterwards with the command the script prints):
  COLD_CACHE=1 MAXCTX=200000 engine-test.sh BIN "--slots 2 --big-slots 0 --pool-tokens 250000 --disk-gib 1 --disk-tag imglink" image_link_test.py \\
      --log ~/dsgb10/logs/engine-image_link_test.log [--n 60000 --q 49152]
- --slots 2: B's fork takes A's line (serve.cpp pf_begin: a base no request uses goes to the store and the fork goes on in its place), so after step 2
  A is stored and off its line, B is on it and the other line is free. A filler takes a free line first, else the least recently used idle one.
  Step 3's kept filler takes the free line, its first long one B's (the least recently used idle line), the next ones the line that one freed
  (they are not kept). Step 5's first kept filler takes the free line, the second B's.
- --pool-tokens 250000 (77 numbers, under 256 MiB): the pool holds A, B and a filler of 60 numbers or so, not much more.
- --disk-gib 1 (the smallest tier): images of A, B and the fillers fit with room to spare (the fillers' go with their sessions).

  python3 engine/server/tests/image_link_test.py --socket S --tokens T.npy --log engine.log [--n 60000] [--q 49152]
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_proof import END_NUMBERS, PIECE, SNAP_NUMBERS, Log, NotReached, back_re, need, reservation, snaps_kept  # noqa: E402
from serve_test import Engine, load_npy_i32, show  # noqa: E402
from stats_test import stats  # noqa: E402

S0 = 0x696d676c696e6b00  # 'imglink'
EVERY = 1024        # --snap-every's default: this test starts none
NEW = 2             # a filler's reply
SMALL = 1024        # the small fillers' prompt: 9 numbers
STEP = 4096         # each filler of a ladder is this much longer than the last
OFF = 100000        # the fillers' text starts here in the token file (A's and B's prompts lie under 76,000)
SPACE = 3000        # the start of each filler's text from the last's


def sid(k):
    return S0 + k


def turn(e, name, session, prompt, **kw):
    o = e.run(session, prompt, max_new=24, n_top=2, **kw)
    show(name, o)
    if o['error']:
        raise NotReached('%s: the engine answered with an error: %s' % (name, o['error']))
    return o


def filler_numbers(n):
    """Numbers a filler of n positions (NEW new) holds at its end: its lists' reservation, its kept window bookmarks, its end bookmark."""
    return reservation(n + NEW) + SNAP_NUMBERS * len(snaps_kept(n + NEW, EVERY, n)) + END_NUMBERS


def lengths_that_fit(take, held, max_ctx):
    """The ladder: prompts of STEP, 2 STEP, ... positions, as many as fit beside `held` numbers that a filler cannot take (a kept
    filler on a line), with two to spare."""
    out = []
    n = STEP
    while n + NEW + 100 <= max_ctx and filler_numbers(n) <= take - held - 2:
        out.append(n)
        n += STEP
    return out


def filler(e, k, T, n, keep):
    """A request of n positions in a session of its own: it takes a line (a free one, else the least recently used idle one) and
    numbers (the plain free ones, then the least recently used idle conversation's pieces). Kept (keep=True), its session holds the
    line and its numbers afterwards; not kept, both are free again."""
    off = OFF + SPACE * k
    return turn(e, 'filler %d (%d positions, %d numbers)' % (k, n, filler_numbers(n)), sid(100 + k), T[off:off + n], keep=keep)


def line_of(s):
    return ('%d conversations on lines, %d in memory, %d on the disk tier, %d numbers shared by %d conversations, %d free of %d, %d ghosts'
            % (s['conv_on_lines'], s['conv_in_memory'], s['conv_on_disk'], s['pool_shared'], s['conv_sharing'], s['pool_free'],
               s['pool_numbers'], s['ghost_numbers']))


def climb(e, k, T, lengths, done, what):
    """Fillers that are not kept, each longer than the last, until done(STATS): each one takes the pool from the conversations that no
    line holds. Returns the next filler number and the STATS that satisfied `done`; ends the run (exit 2) with the counts after every
    filler when none does."""
    for n in lengths:
        filler(e, k, T, n, False)
        k += 1
        s = stats(e)[2]
        print('  stats: ' + line_of(s))
        if done(s):
            return k, s
    raise NotReached('%s: none of the fillers of %d to %d positions did it: %s' % (what, lengths[0], lengths[-1], line_of(s)))


def run(a):
    T = [int(x) for x in load_npy_i32(a.tokens)]
    assert len(T) >= 110000 + a.n, 'the token file is too short'
    e = Engine(a.socket)
    log = Log(a.log)
    A, B = sid(1), sid(2)
    print('engine: %s, context %d' % (e.name, e.max_ctx))

    s = stats(e)[2]
    need(s['lines'] == 2, 'the engine runs with 2 lines (%d)' % s['lines'])
    need(s['disk_cap_bytes'] > 0, 'the engine has a disk tier (%.2f GiB)' % (s['disk_cap_bytes'] / 2**30))
    need(s['pool_free'] * 16384 // 5 < 300000, 'the pool is small (%d positions): A, B and a long filler hardly fit' % s['pool_positions'])
    take = s['pool_numbers'] - 1  # one number is the guard
    small = filler_numbers(SMALL)
    lengths = lengths_that_fit(take, small, e.max_ctx)
    need(len(lengths) >= 8 and filler_numbers(lengths[-1]) >= take - small - 12,
         'the ladder of fillers (%d of %d to %d positions, up to %d numbers) reaches the pool beside a kept small one (%d numbers) of %d takeable'
         % (len(lengths), lengths[0] if lengths else 0, lengths[-1] if lengths else 0, filler_numbers(lengths[-1]) if lengths else 0, small, take))
    last = 2 * len(lengths) + 4  # the most fillers the run starts
    need(len(T) >= OFF + SPACE * last + lengths[-1], 'the token file holds the fillers (%d of %d)' % (OFF + SPACE * last + lengths[-1], len(T)))
    spills0 = s['spills_total']

    print('1. A: %d positions' % a.n)
    turn(e, 'A cold %d' % a.n, A, T[:a.n])
    s = stats(e)[2]
    # full pieces below the saved length: three half-rate sources and one full-rate source (its pieces hold half as many positions)
    full = 3 * (a.n // PIECE) + a.n // (PIECE // 2)
    need(s['spills_total'] - spills0 >= full,
         "A's full pieces have images: %d images written (at least %d)" % (s['spills_total'] - spills0, full))

    print('2. B, a fork of A at %d' % a.q)
    p1 = T[:a.q] + T[a.n + 1000:a.n + 1300]
    turn(e, 'B fork at %d' % a.q, B, p1, base=A)
    m = log.wait_for(r'state: session \d+ forks \d+ at (\d+): (\d+) numbers shared', 'the fork')
    to, shared = int(m.group(1)), int(m.group(2))
    j = to // PIECE
    need(j >= 1 and shared > 0, 'B restarted at %d and shares %d numbers with A (%d whole pieces of sources 0-2)' % (to, shared, j))
    s = stats(e)[2]
    need(s['pool_shared'] > 0 and s['conv_sharing'] == 2, '%d numbers shared by %d conversations' % (s['pool_shared'], s['conv_sharing']))
    print('  stats: ' + line_of(s))

    print('3. a small kept filler takes the free line, fillers that are not kept take B\'s line and the pool until A is out of it')
    k = 1
    filler(e, k, T, SMALL, True)  # the free line: B's fork took A's, A is stored off its line, and is the least recently used conversation
    kept_a = sid(100 + k)
    k += 1
    k, s = climb(e, k, T, lengths, lambda s: s['conv_on_disk'] >= 1 and s['pool_shared'] == 0, 'A is not out of the pool')
    need(s['conv_on_disk'] >= 1, 'A has no number in the pool: %d conversation(s) only on the disk tier' % s['conv_on_disk'])
    need(s['pool_shared'] == 0, 'A is out of the pool while B holds its numbers: nothing is shared any more (%d)' % s['pool_shared'])
    e.release(kept_a)

    print('4. B again, rewound inside the last shared piece')
    pos = (j - 1) * PIECE + 8000  # inside piece j-1 of sources 0-2 (and inside source 3's pieces 2j-2 and 2j-1): all shared
    keep_to = j * PIECE + 1200  # long enough that the piece is complete and gets its image at the save
    p2 = T[:pos] + T[a.n + 2000:a.n + 2000 + keep_to - pos]
    b2 = turn(e, 'B rewound to %d' % pos, B, p2)
    need(b2['cached'] <= pos < to, 'B restarted at %d, inside the shared piece (common prefix %d, fork point %d)' % (b2['cached'], pos, to))

    print('5. B off its line, fillers until B is out of the pool too, then its next turn from the disk')
    restores0 = stats(e)[2]['restores_total']
    filler(e, k, T, SMALL, True)  # the free line
    k += 1
    filler(e, k, T, SMALL, True)  # no line is free: the least recently used idle one is B's
    k += 1
    kept = [sid(100 + k - 1), sid(100 + k - 2)]
    k, s = climb(e, k, T, [n for n in lengths if filler_numbers(n) >= 20], lambda s: s['conv_on_disk'] >= 2,
                 'B is not out of the pool (A and B on the disk tier)')
    need(s['conv_on_disk'] >= 2, 'A and B have no number in the pool: %d conversations only on the disk tier' % s['conv_on_disk'])
    p3 = p2 + T[a.n + 9000:a.n + 9400]  # B's prompt again, and 400 new positions: the restart is at the prompt's end
    b3 = turn(e, 'B from disk', B, p3)
    log.wait_for(back_re(B), 'the read-back of B')
    need(not re.search(r'state: session \d+: ERROR', log.text()), 'every piece read back matched its checksum')
    need(stats(e)[2]['restores_total'] > restores0, 'the server counted the read-back')
    need(b3['cached'] > j * PIECE, 'B restarted at %d, past the piece (%d): its entries came from the disk' % (b3['cached'], j * PIECE))
    need(not re.search(r'dropped from the disk tier|evicted to make room', log.text()), 'no conversation was dropped for room')

    print('verdict: the same prompt prefilled cold in a fresh session')
    c = turn(e, 'same prompt cold', sid(50), p3, keep=False)
    for x in kept:
        e.release(x)
    for x in (A, B):
        e.release(x)
    d = next((i for i, (p, q) in enumerate(zip(b3['ids'], c['ids'])) if p != q), None)
    ok = b3['ids'] == c['ids'] and b3['lp'] == c['lp'] and b3['top'] == c['top']
    print('  %s: B after the read-back vs cold: %d tokens%s' % (
        'EQUAL' if ok else 'DIFFER', len(b3['ids']), '' if ok else ', first token difference at %s (lp %s vs %s)' % (
            d, b3['lp'][:1], c['lp'][:1])))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'))
    ap.add_argument('--n', type=int, default=60000, help="A's prompt")
    ap.add_argument('--q', type=int, default=49152, help="B's fork point: a multiple of 16,384 (a piece edge of every source)")
    ap.add_argument('--log', required=True, help="rank 0's log from the engine's start (engine-test.sh keeps it)")
    a = ap.parse_args()
    try:
        rc = run(a)
    except NotReached as x:
        print('image_link_test: the test did not reach the path: %s' % x)
        return 2
    print('image_link_test: %s' % ('passed' if rc == 0 else 'FAILED'))
    return rc


if __name__ == '__main__':
    sys.exit(main())
