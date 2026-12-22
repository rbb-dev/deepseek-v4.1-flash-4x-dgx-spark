#!/usr/bin/env python3
"""Image conversations beside each other, and their later turns: each is scheduled as text of the same length is. Against a running engine
through rank 0's socket (dsfront stopped), with --decoders text requests decoding throughout.

Cases (--cases), each as text (A) and with images (B), every arm twice: once to warm, then measured:
  pair   a large prompt (--n tokens, B: --k images), and --lead-s later a small one (--n2, B: --k2 images). The small one is read beside
         the large one: its first token comes before the large one's. A control that must fail: an engine that reads image requests one
         after the other.
  turn   a conversation (--n2, B: --k2 images) is read and answered; then --turns more turns of --turn-n text tokens each, the images in
         the history. A later turn encodes nothing (STATS encode_images_total) and costs the decoders what a text one does.
  turnpair  the large prompt of `pair`, and --lead-s later a later turn of the small conversation: the turn is read beside it.
Read on the client's clock: each subject's time to its first token, the decoders' tokens lost while the subjects are read (their rate alone,
the mean of before and after, over whole decode steps: image_ab_test), the longest silence of a decoder. B is granted the encoder's in-place
time (STATS encode_us_total + encode_equiv_us_total) in the decoders' lost tokens, and in the small prompt's first token the encoder's own
time beside decode for its images and the ones queued before them, at most the encoder's kOutSlots jobs of two images (model/vit_slots.h).
The images carry no key, so none is taken from the stored results: every arm encodes its own.
The replies of `pair`: the first token of both prompts and its log-probabilities are bit for bit those of the prompt read with nothing beside it
(later tokens come from steps shared with the decoders, whose last bits depend on the batch). The text arm is the control: where its own first
tokens differ the replies are not judged. Every image differs from its neighbours and from the other prompt's, so rows written in another
image's place show.

  python3 image_pair_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 --leases [--cases pair,turn,turnpair]
Exit: 0 pass, 1 a failure, 100 a premise not reached.
"""
import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_ab_test as ab  # noqa: E402
import pull_serve_test as pst  # noqa: E402
from pixel_client import enable_leases, pixel_submit, rows_of  # noqa: E402
from serve_test import CANCEL, load_npy_i32  # noqa: E402

S = 0x6970000000000000 | (int(time.time()) & 0xffffff) << 24  # this test's sessions, fresh in every run: the test cache is kept, and an earlier run's conversation of the same number would be reused
VARIANTS = 5  # different images a prompt cycles through: jobs of two never hold the same pair twice in a row
QUEUED = 32  # images the encoder's queue holds at most when the small prompt comes: 16 jobs of two
seq = [0]


def prompt(T, img, n, k, at):
    """(lead, gaps, tail) of a prompt of n tokens with k images (k 0: text), its text taken from T at `at`"""
    text = n - k * rows_of(img[0], img[1]) - 20
    pst.need(text >= 100, '%d tokens hold %d images of %d rows' % (n, k, rows_of(img[0], img[1])))
    each = max(0, text // max(1, k) - 1) if k else 0
    gaps = [list(T[300000 + 200 * i:300000 + 200 * i + min(each, 200)]) for i in range(k)]
    return list(T[at:at + text - sum(len(g) for g in gaps)]), gaps, list(T[-20:])


def variants(h, w, data):
    """2 * VARIANTS images of one size, no two alike: the large prompt's, then the small one's"""
    return [(h, w, data.translate(bytes(b ^ v for b in range(256)))) for v in range(2 * VARIANTS)]


def send(e, session, imgs, p, k, more=(), max_new=4):  # with log-probabilities
    lead, gaps, tail = p
    if k:
        return pixel_submit(e, session, lead, [imgs[i % len(imgs)] for i in range(k)], max_new=max_new, gaps=gaps, tail=tail + list(more), pull=True, stops=(), top=1)
    return e.submit(session, lead + tail + list(more), max_new=max_new, keep=True, stop=(), n_top=1)


def first_token(o):
    return o['ids'][:1], o['lp'][:1]


def alone(a, e, T, img, kind):
    """the first tokens (id, log-probabilities) of pair's large and small prompt, each read with nothing beside it"""
    seq[0] += 1
    out = []
    for j, (n, k, at) in enumerate(((a.n, a.k, 200000), (a.n2, a.k2, 270000))):
        k = k if kind == 'B' else 0
        o = pst.one(e, send(e, S + seq[0] * 32 + j, (img[:VARIANTS], img[VARIANTS:])[j], prompt(T, img[0], n, k, at), k))
        pst.need(pst.ended(o), 'alone %s: ended %s %s' % (kind, o['reason'], o['error'][:60]))
        out.append(first_token(o))
    return out


def arm(a, e, T, img, case, kind, ref=None):
    seq[0] += 1
    base = S + seq[0] * 32
    k, k2 = (a.k, a.k2) if kind == 'B' else (0, 0)
    dec = [e.submit(base + i, T[20000 + 4000 * i:20000 + 4000 * i + 2000], max_new=a.dec_new, keep=False, stop=()) for i in range(a.decoders)]
    ids = [d[0] for d in dec]
    pst.gather(e, dec, until=lambda o: all(o[r]['t_first'] for r in ids), deadline_s=300)
    small, hist = prompt(T, img[0], a.n2, k2, 270000), []
    if case != 'pair':  # the conversation's first turn, answered and at rest
        first = send(e, base + 9, img[VARIANTS:], small, k2)
        o = pst.one(e, first)
        pst.need(pst.ended(o), '%s %s: the conversation\'s first turn ended %s %s' % (case, kind, o['reason'], o['error'][:60]))
        hist = list(o['ids'])
    s0 = pst.stats(e)
    tb = time.time()
    pst.gather(e, dec, until=lambda o: time.time() - tb >= a.base_s, deadline_s=a.base_s + 5)
    t0 = time.time()
    subj, large = [], None
    if case != 'turn':
        large = send(e, base + 8, img[:VARIANTS], prompt(T, img[0], a.n, k, 200000), k)
        pst.gather(e, dec, until=lambda o: time.time() - t0 >= a.lead_s, deadline_s=a.lead_s + 5)
        pst.need(e.out.get(large[0], {}).get('t_first') is None, '%s %s: the large prompt is still being read when the small one arrives' % (case, kind))
    ttft = []
    for i in range(a.turns if case == 'turn' else 1):
        more = list(hist)
        if case != 'pair':
            more += list(T[280000 + a.turn_n * i:280000 + a.turn_n * (i + 1)])
        ts = time.time()
        r = send(e, base + 9, img[VARIANTS:], small, k2, more)
        o = pst.one(e, r)
        pst.need(pst.ended(o), '%s %s: the subject ended %s %s' % (case, kind, o['reason'], o['error'][:60]))
        ttft.append(o['t_first'] - ts)
        subj.append(o)
        hist = more + list(o['ids'])
    t_small = subj[-1]['t_first']
    ol = pst.one(e, large) if large else None
    pst.need(ol is None or pst.ended(ol), '%s %s: the large prompt ended %s %s' % (case, kind, ol and ol['reason'], ol and ol['error'][:60]))
    same = [first_token(o) == r for o, r in zip((ol, subj[0]), ref)] if ref else []
    t1 = max(t_small, ol['t_first'] if ol else 0)
    ta = time.time()
    pst.gather(e, dec, until=lambda o: time.time() - ta >= a.after_s, deadline_s=a.after_s + 5)
    F = ab.frames_of(e, ids)
    before, after = ab.whole_step_rate(ab.steps_in(F, tb, t0)), ab.whole_step_rate(ab.steps_in(F, ta, time.time()))
    pst.need(before and after, '%s %s: the decoders ran before and after' % (case, kind))
    alone = (before + after) / 2
    lost = alone * (t1 - t0) - ab.window_tokens(ab.steps_in(F, t0 - 1.0, t1 + 1.0), t0, t1)
    _, gaps = ab.window_stats(e, ids, t0, t1)
    for d in dec:
        e.send(CANCEL, struct.pack('<Q', d[0]))
    pst.gather(e, dec, deadline_s=300)
    s1 = pst.stats(e)
    enc = sum(s1[n] - s0[n] for n in ('encode_us_total', 'encode_equiv_us_total')) / 1e6
    images = s1['encode_images_total'] - s0['encode_images_total']
    want = {'pair': k + k2, 'turn': 0, 'turnpair': k}[case]
    if case != 'turn':
        pst.need(images >= want, '%s %s: the engine encoded the arm\'s %d images (%d)' % (case, kind, want, images))
        pst.need(kind == 'B' or t_small < ol['t_first'], '%s: as text, the small prompt\'s first token comes before the large one\'s' % case)
    own = (s1['encode_beside_us_total'] - s0['encode_beside_us_total']) / 1e6 * min(1.0, (k2 + QUEUED) / max(1, images)) if case == 'pair' else 0.0
    r = {'ttft': sum(ttft) / len(ttft), 'first': t_small < ol['t_first'] if ol else True, 'large': ol['t_first'] - t0 if ol else 0.0, 'lost': lost, 'alone': alone,
         'gap': max(gaps, default=0.0), 'enc': enc, 'own': own, 'images': images, 'again': images - want, 'same': same, 'cached': min(o.get('cached', 0) for o in subj)}
    print('  %-8s %s small first token %.2f s (%d subjects, at least %d tokens reused), large %.2f s, small first: %s; decoders alone %.1f tok/s, lost %.0f tok, '
          'longest silence %.0f ms; encoder %.2f s in place, %.2f s beside for the small prompt, %d images' % (case, kind, r['ttft'], len(subj), r['cached'], r['large'], r['first'], alone, lost, 1e3 * r['gap'], enc, own, images))
    sys.stdout.flush()
    return r


def verdicts(case, A, B, tol):
    """[(pass, what)] of one case: B with images against A, the same lengths as text"""
    out = []
    if case != 'turn':
        out.append((B['first'], '%s: the small prompt\'s first token comes before the large one\'s, as with text' % case))
    out.append((B['ttft'] <= A['ttft'] * (1 + tol) + B['own'] + 0.3, '%s: its first token after %.2f s, text %.2f s, the encoder %.2f s' % (case, B['ttft'], A['ttft'], B['own'])))
    if case == 'pair':
        if A['same'] == [True, True]:
            out.append((B['same'] == [True, True], 'pair: the first tokens are those of the prompts read alone, bit for bit (large, small: %s)' % B['same']))
        else:
            print('  pair: the first tokens are not judged: the text prompts\' own differ from those read alone (large, small: %s)' % A['same'])
    out.append((B['again'] == 0, '%s: no image is encoded a second time, by a later turn or by the read beside it (%d)' % (case, B['again'])))
    allow = max(0.0, A['lost']) * (1 + tol) + B['alone'] * (B['enc'] + 0.2)
    out.append((B['lost'] <= allow, '%s: the decoders lost %.0f tokens, text %.0f, allowed %.0f' % (case, B['lost'], A['lost'], allow)))
    out.append((B['gap'] <= A['gap'] * (1 + tol) + 0.1, '%s: the longest silence %.0f ms, text %.0f ms' % (case, 1e3 * B['gap'], 1e3 * A['gap'])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', required=True, help='FILE:HxW')
    ap.add_argument('--cases', default='pair,turn,turnpair')
    ap.add_argument('--n', type=int, default=60000)
    ap.add_argument('--k', type=int, default=200)
    ap.add_argument('--n2', type=int, default=6000)
    ap.add_argument('--k2', type=int, default=8)
    ap.add_argument('--turns', type=int, default=3)
    ap.add_argument('--turn-n', type=int, default=6000)
    ap.add_argument('--decoders', type=int, default=4)
    ap.add_argument('--dec-new', type=int, default=8000)
    ap.add_argument('--lead-s', type=float, default=1.0)
    ap.add_argument('--base-s', type=float, default=4.0)
    ap.add_argument('--after-s', type=float, default=3.0)
    ap.add_argument('--tol', type=float, default=0.15)
    ap.add_argument('--leases', action='store_true')
    a = ap.parse_args()
    # the verdicts' own controls, on numbers: one after the other fails, beside each other passes; a later turn that encodes, or that costs
    # the decoders a second more than text, fails
    A = {'ttft': 1.5, 'first': True, 'lost': 150.0, 'alone': 200.0, 'gap': 0.6, 'enc': 0.0, 'own': 0.0, 'images': 0, 'again': 0, 'same': [True, True]}
    ok = lambda case, **kw: all(v for v, _ in verdicts(case, A, dict(A, **kw), a.tol))
    pst.need(ok('pair', enc=9.0, own=5.0, ttft=6.0, lost=1500.0) and not ok('pair', enc=9.0, own=5.0, ttft=6.0, lost=1500.0, first=False) and not ok('pair', enc=9.0, own=5.0, ttft=9.9, lost=1500.0) and ok('turn') and not ok('turn', again=8) and not ok('turnpair', again=8) and not ok('pair', same=[True, False]) and
             not ok('turn', lost=400.0) and not ok('turnpair', ttft=9.0), 'the verdicts tell a serial read, a re-encode and a slower turn from an equal one')
    T = load_npy_i32(a.tokens)
    pst.need(len(T) >= 345000, 'the token file holds the arms\' texts (%d tokens)' % len(T))
    f, hw = a.image.rsplit(':', 1)
    h, w = (int(x) for x in hw.split('x'))
    img = variants(h, w, open(f, 'rb').read())
    pst.need(len({x[2] for x in img}) == 2 * VARIANTS, 'no two of the images are alike')
    e = pst.Front(a.socket, 9 if a.leases else 8)
    if a.leases:
        enable_leases(e)
    e.kept = []
    fails = 0
    try:
        for case in a.cases.split(','):
            res = {}
            for kind in 'AB':
                ref = alone(a, e, T, img, kind) if case == 'pair' else None
                arm(a, e, T, img, case, kind)
                res[kind] = arm(a, e, T, img, case, kind, ref)
            for good, what in verdicts(case, res['A'], res['B'], a.tol):
                print('%s %s' % ('PASS' if good else 'FAIL', what))
                fails += not good
    except pst.NotReached as x:
        print('image_pair_test: NOT REACHED (%s)' % x)
        sys.exit(100)
    print('image_pair_test: %s' % ('PASS' if not fails else '%d FAILED' % fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
