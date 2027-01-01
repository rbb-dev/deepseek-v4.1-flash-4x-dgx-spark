#!/usr/bin/env python3
"""A conversation goes on behind a reply that ended while more rows of it were computed: on the four Sparks through rank 0's socket.

A reply ends at a stop token, or its client leaves, and a second turn follows. The same second turn follows a twin asked for that
many tokens: every token and log-probability must be equal.
The tokens: ids of real text.

  python3 engine/server/tests/turn_end_gpu.py --socket S [--tokens FILE] [--ends N] [--lines N]"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

S0 = 0x7475726e00000000  # 'turn'
LEN = 2800
fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what), flush=True)
    fails += not cond


def first(x, y):
    return next((k for k, (u, v) in enumerate(zip(x, y)) if u != v), None if len(x) == len(y) else min(len(x), len(y)))


def ends_in(prompt, reply, want):
    """Reply lengths that a stop token ends: the token is new to the reply, the nine up to it stand in the prompt (copied). As many odd
    ends of the conversation as even ones, spread over the reply"""
    grams = {tuple(prompt[i:i + 9]) for i in range(len(prompt) - 8)}
    seen, hits = set(), ([], [])
    for k, t in enumerate(reply):
        if t not in seen and k >= 40 and tuple(reply[k - 8:k + 1]) in grams:
            hits[(len(prompt) + k + 1) % 2].append(k + 1)
        seen.add(t)
    return sorted({h[k * (len(h) - 1) // max(1, want // 2 - 1)] for h in hits if h for k in range(want // 2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default=os.path.expanduser('~/dsgb10/testdata/tokens.npy'), help='ids of real text, 700,000 or fewer are reused')
    ap.add_argument('--ends', type=int, default=8, help='endings of each kind')
    ap.add_argument('--texts', type=int, default=4)
    ap.add_argument('--lines', type=int, default=32, help="the server's --slots: so many others take every line")
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    serial = [0]

    def session():
        serial[0] += 1
        return S0 + (int(time.time()) % 100000) * 1000 + serial[0]

    def text(at, n):
        at %= len(T) - n
        return [int(t) for t in T[at:at + n]]

    def ask(s, prompt, max_new, base=0, **kw):
        return e.start('r', s, prompt, max_new=max_new, base=base, n_top=0, **kw)

    def wait(*ids):
        e.pump(lambda: e.finished(*ids))
        return [e.recs[r] for r in ids]

    texts = [text(560_000 + 7000 * i, LEN // 4) * 4 for i in range(a.texts)]
    late = []  # ms from a reply's last token to its end, alone

    def last_to_end(x):
        late.append(1e3 * (x['done']['t'] - x['t_tok'][-1]))
        return x

    full = [last_to_end(wait(ask(session(), p, 900))[0])['ids'] for p in texts]
    twins, alike, back, apart, stepped = {}, [0], [0], [0], [0]

    def twin(i, at, said, turn):
        """The second turn behind a reply of text i that was asked for `at` tokens"""
        key = (i, at, said, tuple(turn[:4]))
        if key not in twins:
            s = session()
            wait(ask(s, texts[i], at))
            twins[key] = wait(ask(s, texts[i] + full[i][:said] + turn, 40))[0]
        return twins[key]

    def second(i, s, said, what):
        """Text i's conversation in session s goes on behind `said` tokens of its reply"""
        turn = text(31_000 + 97 * said, 45)
        x = wait(ask(s, texts[i] + full[i][:said] + turn, 40))[0]
        at = x['done']['cached'] - LEN
        if not 1 <= at <= said:  # from a bookmark inside the prompt: no reply ends there
            apart[0] += 1
            return
        y = twin(i, at, said, turn)
        if y['done']['cached'] != x['done']['cached']:
            apart[0] += 1
            return
        back[0] += at < said
        stepped[0] += what.startswith('a stop token') and at == said - 1 and (LEN + said) % 2
        d = first(x['ids'], y['ids']), first(x['lp'], y['lp'])
        alike[0] += d == (None, None)
        if d != (None, None):
            check(False, '%s, %d tokens said (the conversation ends at %s %d), going on at %d: token %s, log-probability %s differ' % (
                what, said, 'odd' if (LEN + said) % 2 else 'even', LEN + said, LEN + at, d[0], d[1]))

    def group(name, runs, away):
        print('%s%s' % (name, ', read back from the store' if away else ''), flush=True)
        was = alike[0], back[0], apart[0]
        ended = [r() for r in runs]
        if away:
            wait(*[ask(session(), text(90_000 + 211 * k, 60), 4) for k in range(a.lines + 8)])
        for i, s, said in ended:
            second(i, s, said, name)
        n, b, o = alike[0] - was[0], back[0] - was[1], apart[0] - was[2]
        check(n + o == len(ended), '%d of %d second turns as behind a reply of that length, %d of them from an earlier place, %d not compared' % (n, len(ended), b, o))
        check(n > 0, 'CONTROL: some were compared')

    def stopped(i, said, others):
        def run():
            s = session()
            more = [ask(session(), texts[(i + 1 + k) % a.texts], said + 60) for k in range(others)]
            x = wait(ask(s, texts[i], 900, stop=(full[i][said - 1],)))[0]
            wait(*more)
            if not others:
                last_to_end(x)
            if x['ids'] != full[i][:said]:
                check(False, 'CONTROL: text %d: the stop token ends the reply at %d tokens' % (i, said))
            return i, s, said
        return run

    def left(i, at):
        def run():
            s = session()
            r = ask(s, texts[i], 900)
            e.pump(lambda: e.ntok(r) >= at)
            e.cancel(r)
            x = wait(r)[0]
            said = len(x['ids'])
            if x['ids'] != full[i][:said]:
                check(False, 'CONTROL: the client that left has read %d tokens of the reply' % said)
            return i, s, said - ((said - at) % 2 if said > 2 else 0)
        return run

    def returned(i, said):
        def run():
            s = session()
            wait(ask(s, texts[i], 900))
            return i, s, said
        return run

    stops = [(i, k) for i in range(a.texts) for k in ends_in(texts[i], full[i], max(2, a.ends // a.texts * 2))]
    print('stop tokens inside copied text: %s' % ' '.join('%d:%d' % x for x in stops))
    for away in (False, True):
        group('a stop token, alone', [stopped(i, k, 0) for i, k in stops], away)
        group('a stop token beside two replies', [stopped(i, k, 2) for i, k in stops], away)
        group('a client that leaves', [left(k % a.texts, 300 + 67 * k) for k in range(a.ends)], away)
        group('a turn that goes back into the reply', [returned(k % a.texts, 900 - d) for k, d in enumerate((1, 2, 5, 16, 17, 33, 60, 101)[:a.ends])], away)
    late.sort()
    check(late[len(late) // 2] < 8, 'a reply alone: its end comes %.1f ms behind its last token (median of %d, the longest %.1f)' % (late[len(late) // 2], len(late), late[-1]))
    check(stepped[0] > 0, 'CONTROL: %d turns behind an odd end went on one place earlier: rows behind it had taken the place of the last one' % stepped[0])
    print('turn_end_gpu %s' % ('FAILED' if fails else 'passed'))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
