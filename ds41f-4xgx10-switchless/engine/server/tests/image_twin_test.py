#!/usr/bin/env python3
"""One image, one encode, through dsfront's HTTP API: requests that arrive together with the same new images encode each image once and
reply as alone.

Cases (--cases):
  two, three  that many requests at once with the same --images new images, each behind its own text
  repeat      one request that holds one new image twice
  cancel      as two and three, and the first request's client leaves before its first token

Needs: the engine with the disk tier and DSGB10_LOG_DETAIL=1, dsfront up on --base, no other requests, rank 0's log at --log. Run on
rank 0's machine, where ~/dsgb10/api-key is (never printed). The images are made up.

  python3 engine/server/tests/image_twin_test.py --log engine.log [--base http://127.0.0.1:8000] [--key-file ~/dsgb10/api-key]
Exit: 0 pass, 1 a failure, 2 a premise not reached."""
import argparse
import base64
import http.client
import json
import os
import random
import re
import socket
import struct
import sys
import threading
import time
import urllib.parse
import zlib

ENCODED = re.compile(r'serve: req \d+:? images? (\d+)(?:-(\d+))? of \d+ encoded')
WAITS = re.compile(r'serve: req \d+ image \d+ of \d+ is being encoded: it waits for it')
fails = 0


class NotReached(Exception):
    pass


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what), flush=True)
    if not cond:
        fails += 1


def need(cond, what):
    if not cond:
        raise NotReached(what)


def png(side, seed, note):
    """A made-up image: 8 x 8 blocks of random colour from `seed`. `note` changes the file's bytes, not its pixels."""
    rnd, rows = random.Random(seed), []
    for _ in range((side + 7) // 8):
        row = b''.join(rnd.randbytes(3) * 8 for _ in range((side + 7) // 8))[:side * 3]
        rows += [b'\0' + row] * 8
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', side, side, 8, 2, 0, 0, 0)) + chunk(b'tEXt', b'Comment\0' + note)
            + chunk(b'IDAT', zlib.compress(b''.join(rows[:side]), 6)) + chunk(b'IEND', b''))


class Api:
    def __init__(self, base, key):
        u = urllib.parse.urlsplit(base)
        self.host, self.port, self.key = u.hostname, u.port or 80, key

    def open(self, method, path, body=None, timeout=600):
        """(connection, its socket, response)"""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        head = {'content-type': 'application/json'}
        if self.key:
            head['authorization'] = 'Bearer ' + self.key
        conn.request(method, path, None if body is None else json.dumps(body), head)
        sock = conn.sock
        return conn, sock, conn.getresponse()

    def call(self, method, path, body=None, timeout=600):
        conn, _, r = self.open(method, path, body, timeout)
        data = r.read()
        conn.close()
        need(r.status == 200, '%s %s answers %d: %s' % (method, path, r.status, data[:200]))
        return json.loads(data)

    def loaded(self):
        """images read back from the store so far (the statistics come while they are watched)"""
        self.call('GET', '/dashboard/api/v1/status', timeout=20)
        time.sleep(3.0)
        m = self.call('GET', '/dashboard/api/v1/status', timeout=20).get('memory')
        need(m and 'images_from_cache' in m, 'the status says no images_from_cache')
        return m['images_from_cache']


class Stream(threading.Thread):
    """A streamed chat request: its events are counted; leave() closes the connection, which cancels it."""

    def __init__(self, api, body):
        super().__init__(daemon=True)
        self.api, self.body, self.tokens, self.ended, self.error, self.sock = api, dict(body, stream=True), 0, False, None, None
        self.t0, self.t_first, self.left = time.time(), None, False
        self.start()

    def run(self):
        try:
            conn, self.sock, r = self.api.open('POST', '/v1/chat/completions', self.body)
            if r.status != 200:
                self.error = '%d %s' % (r.status, r.read()[:200])
                return
            for line in r:
                if line.startswith(b'data: ') and not line.startswith(b'data: [DONE]'):
                    d = (json.loads(line[6:]).get('choices') or [{}])[0].get('delta') or {}
                    if d.get('content') or d.get('reasoning_content') or d.get('reasoning'):
                        self.tokens += 1
                        self.t_first = self.t_first or time.time()
            self.ended = True
        except (OSError, http.client.HTTPException, ValueError) as x:
            if not self.left:
                self.error = repr(x)

    def leave(self):
        self.left = True
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Log:
    def __init__(self, path):
        self.path, self.off = path, os.path.getsize(path)

    def since(self):
        """the whole lines written since the last call"""
        time.sleep(0.5)
        with open(self.path, 'rb') as f:
            f.seek(self.off)
            data = f.read()
        cut = data.rfind(b'\n') + 1
        self.off += cut
        return data[:cut].decode('utf-8', 'replace').splitlines()


def encodes(lines):
    n = 0
    for ln in lines:
        m = ENCODED.search(ln)
        if m:
            n += int(m.group(2) or m.group(1)) - int(m.group(1)) + 1
    return n


def body(text, images):
    parts = [{'type': 'text', 'text': text}]
    parts += [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(b).decode()}} for b in images]
    return {'model': 'model', 'max_tokens': 8, 'temperature': 0, 'logprobs': True, 'top_logprobs': 1, 'messages': [{'role': 'user', 'content': parts}]}


def reply(j):
    """what is compared: the text of the reply and its first token's log-probability"""
    c = j['choices'][0]
    lp = c.get('logprobs') or {}
    first = next((lp[k][0] for k in ('content', 'reasoning_content', 'reasoning') if lp.get(k)), None)
    need(first is not None, 'the reply carries no log-probabilities')
    m = c['message']
    return m.get('content'), m.get('reasoning_content') or m.get('reasoning'), first['token'], first['logprob']


def ask(api, text, images):
    return reply(api.call('POST', '/v1/chat/completions', body(text, images)))


def together(api, texts, images):
    """every request sent at the same moment: {index: reply or the error}"""
    out, go = {}, threading.Barrier(len(texts))

    def one(i, b):
        go.wait()
        try:
            conn, _, r = api.open('POST', '/v1/chat/completions', b)
            data = r.read()
            conn.close()
            out[i] = reply(json.loads(data)) if r.status == 200 else '%d %s' % (r.status, data[:200])
        except (OSError, http.client.HTTPException, ValueError, NotReached) as x:
            out[i] = repr(x)

    th = [threading.Thread(target=one, args=(i, body(t, images)), daemon=True) for i, t in enumerate(texts)]
    for t in th:
        t.start()
    for t in th:
        t.join(900)
    return out


def decoder(api):
    """a long reply streaming beside the case"""
    d = Stream(api, {'model': 'model', 'max_tokens': 8000, 'temperature': 0,
                     'messages': [{'role': 'user', 'content': 'Count from 1 to 5000, one number per line, and do not stop early.'}]})
    end = time.time() + 120
    while d.tokens < 10 and time.time() < end and d.is_alive():
        time.sleep(0.05)
    need(d.tokens >= 10 and d.is_alive(), 'no decoder is streaming (%d events, %s)' % (d.tokens, d.error))
    return d


def images_of(a, seed, note):
    return [png(a.side, seed + i, note) for i in range(a.images)]


def texts_of(case, run, n):
    return ['Request %d of %s, run %d. Look at what follows and name one colour in it.' % (i + 1, case, run) for i in range(n)]


def as_alone(api, texts, images, got, who):
    for i in who:
        ref = ask(api, texts[i], images)
        check(got.get(i) == ref, 'request %d replies as alone%s' % (i + 1, '' if got.get(i) == ref else ': together %r, alone %r' % (got.get(i), ref)))


def t_many(a, api, log, case, n, run, seed):
    texts, shown, other = texts_of(case, run, n), images_of(a, seed, b't'), images_of(a, seed, b'r')
    dec = decoder(api)
    try:
        c0 = api.loaded()
        log.since()
        got = together(api, texts, shown)
        lines = log.since()
        c1 = api.loaded()
        check(all(isinstance(got.get(i), tuple) for i in range(n)), '%d requests with the same %d new images all reply (%s)' % (n, a.images, [got.get(i) for i in range(n) if not isinstance(got.get(i), tuple)]))
        check(encodes(lines) == a.images, '%d encodes for %d images (%d found)' % (a.images, a.images, encodes(lines)))
        check(c1 - c0 == (n - 1) * a.images, '%d read back (%d)' % ((n - 1) * a.images, c1 - c0))
        if encodes(lines) == a.images:
            need(any(WAITS.search(x) for x in lines), 'no request met an encode under way: they did not overlap, so this proves nothing')
        need(dec.is_alive() and not dec.ended, 'the decoder ended before the requests did')
        as_alone(api, texts, other, got, range(n))
    finally:
        dec.leave()


def t_repeat(a, api, log, run, seed):
    text, shown, other = texts_of('repeat', run, 1), [png(a.side, seed, b't')] * 2, [png(a.side, seed, b'r')] * 2
    dec = decoder(api)
    try:
        c0 = api.loaded()
        log.since()
        got = {0: ask(api, text[0], shown)}
        lines = log.since()
        c1 = api.loaded()
        check(encodes(lines) == 1, 'one image held twice is encoded once (%d)' % encodes(lines))
        check(c1 - c0 == 1, 'and read back once (%d)' % (c1 - c0))
        as_alone(api, text, other, got, [0])
    finally:
        dec.leave()


def t_cancel(a, api, log, n, run, seed):
    case = 'cancel of %d' % n
    texts, shown, other = texts_of(case, run, n), images_of(a, seed, b't'), images_of(a, seed, b'r')
    dec = decoder(api)
    try:
        # how long a request with new images takes to its first token beside the decoder
        probe = Stream(api, body(texts_of('probe', run, 1)[0], images_of(a, seed + 500, b'p')))
        probe.join(600)
        need(probe.ended and probe.t_first is not None, 'the probe request gave no token (%s)' % probe.error)
        half = (probe.t_first - probe.t0) / 2
        log.since()
        first = Stream(api, body(texts[0], shown))
        time.sleep(0.03)
        got = {}
        rest = threading.Thread(target=lambda: got.update({i + 1: r for i, r in together(api, texts[1:], shown).items()}), daemon=True)
        rest.start()
        time.sleep(max(0.0, first.t0 + half - time.time()))
        need(first.t_first is None, 'the first request had its first token before it left (after %.2f s)' % half)
        first.leave()
        rest.join(900)
        lines = log.since()
        check(all(isinstance(got.get(i), tuple) for i in range(1, n)), 'the first leaves after %.2f s, the other %d still reply (%s)' % (half, n - 1, [got.get(i) for i in range(1, n) if not isinstance(got.get(i), tuple)]))
        e = encodes(lines)
        check(a.images <= e <= 2 * a.images, 'no image is encoded more than twice (%d encodes for %d images)' % (e, a.images))
        print('    (%d encodes: %s)' % (e, 'the first one\'s results were stored' if e == a.images else 'the others encoded what the first one left'))
        need(any(WAITS.search(x) for x in lines), 'no request waited for another\'s encode')
        need(dec.is_alive() and not dec.ended, 'the decoder ended before the requests did')
        as_alone(api, texts, other, got, range(1, n))
    finally:
        dec.leave()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:8000')
    ap.add_argument('--key-file', default=os.path.expanduser('~/dsgb10/api-key'))
    ap.add_argument('--log', required=True)
    ap.add_argument('--cases', default='two,three,repeat,cancel')
    ap.add_argument('--images', type=int, default=4, help='new images each request carries')
    ap.add_argument('--side', type=int, default=1344, help='their side in pixels')
    a = ap.parse_args()
    api = Api(a.base, open(a.key_file).read().strip() if os.path.exists(a.key_file) else '')
    log = Log(a.log)
    run = int(time.time())
    seed = run * 1000
    try:
        # premise: a stored result is read back at all, and the log has a line for an encode
        p, t = png(a.side, seed, b'x'), texts_of('premise', run, 2)
        c0 = api.loaded()
        ask(api, t[0], [p])
        need(encodes(log.since()) == 1, 'the log has no line for an encode: start the engine with DSGB10_LOG_DETAIL=1')
        c1 = api.loaded()
        ask(api, t[1], [p])
        need(api.loaded() - c1 == 1, 'the same image sent again is not read back (before it: %d): are stored results on?' % (c1 - c0))
        for case in a.cases.split(','):
            seed += 1000
            print('case %s' % case, flush=True)
            if case in ('two', 'three'):
                t_many(a, api, log, case, 2 if case == 'two' else 3, run, seed)
            elif case == 'repeat':
                t_repeat(a, api, log, run, seed)
            elif case == 'cancel':
                t_cancel(a, api, log, 2, run, seed)
                t_cancel(a, api, log, 3, run, seed + 700)
            else:
                need(False, 'no case %s' % case)
    except NotReached as x:
        print('NOT REACHED image_twin_test: %s' % x)
        return 1 if fails else 2
    print('%s image_twin_test (%d failed)' % ('FAIL' if fails else 'PASS', fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
