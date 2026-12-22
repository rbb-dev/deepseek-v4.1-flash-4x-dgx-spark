#!/usr/bin/env python3
"""image_link_test.py's flow on a made-up engine (no engine, no GPU): its five steps in their order, its STATS conditions read where it
reads them, and what it does when a condition is never met.

  image_link_flow_selftest.py

The made-up engine is a model of the store's rules the test relies on (store_core.cpp), not a copy of it: two lines; a request takes the
free line, else the least recently used idle one; its numbers come from the plain free ones, then from the least recently used session
that no line holds, its last pieces first (the numbers only it names, then those it shares with the other of A and B); a number is free
only when every session that names it gave it up; a session that is not kept goes when its request ends. STATS are read from that model.
The sizes are the ones the test's header estimates (A 63 numbers, 35 of them shared with B, which has 9 of its own). Exit 0 when the flow
passes on the model and ends with exit 2 and the counts when no filler can take anything.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_link_test as T  # noqa: E402

POOL = 77  # numbers; 76 takeable
A, B = T.sid(1), T.sid(2)
SHARED = 35


class Model:
    def __init__(self, unlimited=False):
        self.s = {}      # session -> {'own': numbers only it names, 'sh': numbers it names with the other of A and B, 'line', 'used'}
        self.t = 0
        self.restores = 0
        self.unlimited = unlimited  # a pool with room for everything: no request takes anything from a session

    def held(self):
        return max((x['sh'] for x in self.s.values()), default=0) + sum(x['own'] for x in self.s.values())

    def free(self):
        return POOL - 1 - self.held()

    def take_line(self, sid):
        x = self.s[sid]
        if not x['line']:
            if sum(1 for y in self.s.values() if y['line']) >= 2:  # no free line: the least recently used idle one
                self.s[min((y['used'], k) for k, y in self.s.items() if y['line'] and k != sid)[1]]['line'] = False
            x['line'] = True
        x['used'] = self.t

    def evict_one(self, skip):
        cand = [(x['used'], k) for k, x in self.s.items() if k != skip and not x['line'] and (x['own'] or x['sh'])]
        if not cand:
            return False
        x = self.s[min(cand)[1]]
        x['own' if x['own'] else 'sh'] -= 1
        return True

    def request(self, sid, numbers, keep, sh=0):
        """`sid` ends up holding `numbers` (sh of them shared)."""
        self.t += 1
        self.s.setdefault(sid, {'own': 0, 'sh': 0, 'line': False, 'used': self.t})
        self.take_line(sid)
        x = self.s[sid]
        x['sh'] = max(x['sh'], sh)
        while not self.unlimited and self.free() < numbers - x['own'] - x['sh']:
            if not self.evict_one(sid):
                raise RuntimeError('the model: no piece left to give (%d needed, %d free)' % (numbers - x['own'] - x['sh'], self.free()))
        x['own'] = numbers - x['sh']
        if not keep:
            del self.s[sid]

    def stats(self):
        both = [self.s[k]['sh'] for k in (A, B) if k in self.s]
        shared = min(both) if len(both) == 2 else 0
        out = sum(1 for x in self.s.values() if not x['line'] and not x['own'] and not x['sh'])
        return {'lines': 2, 'disk_cap_bytes': 1 << 30, 'pool_free': self.free(), 'pool_numbers': POOL, 'pool_positions': POOL * 16384 // 5,
                'pool_shared': shared, 'conv_sharing': 2 if shared else 0, 'conv_on_lines': sum(1 for x in self.s.values() if x['line']),
                'conv_in_memory': sum(1 for x in self.s.values() if not x['line'] and (x['own'] or x['sh'])), 'conv_on_disk': out,
                'ghost_numbers': 0, 'spills_total': 42 if A in self.s else 0, 'restores_total': self.restores}


class FakeEngine:
    max_ctx = 200000
    name = 'model'
    model = None
    log_path = None

    def __init__(self, path):
        pass

    def release(self, session):
        self.model.s.pop(session, None)

    def run(self, session, prompt, max_new=32, n_top=None, keep=True, base=0, **kw):
        m, n, cached = self.model, len(prompt), 0
        if session == A:
            m.request(A, 63, True, sh=SHARED)
        elif session == B and base == A:
            m.s[A]['line'] = False  # a fork takes its base's line when no request of the base is in flight (serve.cpp pf_begin): the base goes to the store
            m.request(B, 44, True, sh=SHARED)
            cached = 49152
            self.say('state: session 2 forks 1 at 49152: 15 numbers shared')
        elif session == B:
            m.request(B, 60, True, sh=m.s[B]['sh'])
            cached = 40704 if n < 50400 else 50352
            if n >= 50400:  # the last turn: the read-back
                self.say('serve: session %016x back from disk: 70.0 MiB of 40.0 MiB, 50776 positions, restart point 50352 of 50352, in 9.0 ms' % B)
                m.restores += 1
        elif session != T.sid(50):
            m.request(session, T.filler_numbers(n), keep)
        return {'ids': [1, 2, 3], 'lp': [-0.1, -0.2, -0.3], 'top': [[(1, -0.1)]] * 3, 'cached': cached, 'error': '', 'reason': 'length',
                'prompt': n, 'prefill_us': 1000, 'completion': 3, 'decode_us': 3000}

    def say(self, line):
        with open(self.log_path, 'a') as f:
            f.write(line + '\n')


def one(unlimited=False):
    m = Model(unlimited)
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        path = f.name
    FakeEngine.model, FakeEngine.log_path = m, path
    T.Engine, T.stats, T.load_npy_i32 = FakeEngine, lambda e: (0, 0, m.stats()), lambda p: list(range(400000))
    a = type('A', (), {'socket': 's', 'tokens': 't', 'n': 60000, 'q': 49152, 'log': path})
    real, sys.stdout = sys.stdout, open(os.devnull, 'w')
    try:
        return T.run(a), ''
    except T.NotReached as x:
        return 2, str(x)
    finally:
        sys.stdout = real
        os.unlink(path)


def main():
    bad = []
    rc, why = one()
    print('%s the flow on the model: exit %d %s' % ('ok  ' if rc == 0 else 'FAIL', rc, why))
    if rc != 0:
        bad.append('the flow did not pass on the model')
    rc, why = one(unlimited=True)  # no filler takes anything: A never leaves the pool
    print('%s a pool no filler can take from: exit %d %s' % ('ok  ' if rc == 2 else 'FAIL', rc, why[:240]))
    if rc != 2 or 'none of the fillers' not in why:
        bad.append('an unreachable step 3 must end with exit 2 and the counts')
    print('image_link_flow_selftest: %s' % ('both flows ended as they must' if not bad else '; '.join(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
