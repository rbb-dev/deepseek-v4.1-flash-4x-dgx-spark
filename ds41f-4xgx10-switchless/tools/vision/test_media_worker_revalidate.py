"""CPU tests of how the media worker asks a URL image's origin again when the front-end says it has read the image before
(RFC 9111's conditional request); no model, no GPU, no network beyond loopback.

    python3 -m unittest discover -s tools/vision -p test_media_worker_revalidate.py -v

A PLAN or fetch-only call may carry "revalidate": {"sha", "etag"?, "last_modified"?}, what the front-end stored of the image's last
read. The worker sends If-None-Match and If-Modified-Since from it and answers one of three things:
  304, or a 200 whose bytes hash to the stored "sha"   {"ok": true, "unchanged": true, "origin": {...}}, nothing decoded, no bytes;
  a 200 with other bytes                              the usual reply (a plan with the bytes, or the fetched bytes), read as new;
  the origin cannot be reached                         code "unreachable" (as before) or, once connected but silent or cut, code
                                                       "disconnected" (a revalidation only): the front-end keeps its stored plan.
An HTTP error answer (404, 410, any 4xx) is the error it always was; a 500, 502, 503 or 504 of a revalidation is answered "disconnected"
with the same words (RFC 9111 4.3.3: the origin cannot give it now). Every reply for a URL image says its "origin": the content's
SHA-256, the response's ETag and Last-Modified, what its Cache-Control and Vary let a shared cache keep ("keep": "plan", "no_stale" or
"none"; a 304 that says nothing of them leaves "keep" out) and the worker's plan rules ("rules"), which the front-end stores for the
next turn and sends back; a call whose rules are another's is a plain read. A 304 that names another ETag than the one asked about is
no answer for it (RFC 9111 4.3.4): the worker asks again without validators and the hash decides.
"""
import email.utils
import hashlib
import http
import http.client
import http.server
import json
import socket
import struct
import threading
import time
import unittest

from test_media_worker_pull import Served, encoded, record, worker

STAMP = "Sat, 01 Jan 2028 00:00:00 GMT"
EARLIER = "Fri, 31 Dec 2027 00:00:00 GMT"


def ask(port, body, raw=b""):
    """One call; its first frame: (JSON, bytes)."""
    with socket.create_connection(("127.0.0.1", port)) as s:
        j = json.dumps(body).encode()
        s.sendall(struct.pack("<I", len(j)) + j + raw)
        f = s.makefile("rb")
        (n,) = struct.unpack("<I", f.read(4))
        h = json.loads(f.read(n))
        (m,) = struct.unpack("<Q", f.read(8))
        return h, f.read(m)


class Origin:
    """A host with one image at /a.png (and /r, which redirects to it): its bytes, ETag and Last-Modified are the test's to change. It
    answers 304 to a request whose If-None-Match is its ETag, or with no If-None-Match whose If-Modified-Since is not earlier than its
    Last-Modified (RFC 9110 13.1.2 and 13.1.3), a fixed error status when `status` is set, and keeps the validators of every request it
    got. `cache_control` and `vary` are sent with a 200, `cc304` with a 304; `etag304` is what a 304 names (default: its ETag); `drip`
    sends a 200's body in 20 pieces over that many seconds, `aborted` is set when a write of it failed (the reader went), `sent` counts the
    body bytes written and `vary304` is a Vary sent with a 304. `delay` holds every answer that many seconds, its status line included (cut
    short, with no answer, when the test ends); `stall` stops a 200's body that many seconds after the fraction `stall_at` of it (0.0: the
    headers, then nothing), then sends the rest."""

    def __init__(self, test, body, etag='"v1"', stamp=STAMP, cache_control=None, vary=None, drip=0.0, delay=0.0, stall=0.0, stall_at=0.5):
        self.body, self.etag, self.stamp, self.status = body, etag, stamp, None
        self.cache_control, self.cc304, self.vary, self.etag304, self.drip, self.vary304 = cache_control, None, vary, None, drip, None
        self.asked = []  # (If-None-Match, If-Modified-Since) of each request, in order
        self.paths = []
        self.downloads = 0  # the 200s sent
        self.sent = 0  # body bytes written
        self.aborted = threading.Event()
        self.delay, self.over, self.stall, self.stall_at = delay, threading.Event(), stall, stall_at
        outer = self

        def not_modified(tag, since):
            if tag is not None:
                return tag == outer.etag
            if since is not None and outer.stamp:
                try:
                    return email.utils.parsedate_to_datetime(outer.stamp) <= email.utils.parsedate_to_datetime(since)
                except (TypeError, ValueError):
                    return False
            return False

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                tag, since = self.headers.get("If-None-Match"), self.headers.get("If-Modified-Since")
                outer.asked.append((tag, since))
                outer.paths.append(self.path)
                if outer.delay and outer.over.wait(outer.delay):
                    return  # the test is over
                if self.path == "/r":
                    self.send_response(302)
                    self.send_header("Location", "/a.png")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.status is not None:
                    self.send_error(outer.status)
                    return
                if not_modified(tag, since):
                    self.send_response(304)
                    if outer.etag304 or outer.etag:
                        self.send_header("ETag", outer.etag304 or outer.etag)
                    if outer.cc304:
                        self.send_header("Cache-Control", outer.cc304)
                    if outer.vary304:
                        self.send_header("Vary", outer.vary304)
                    self.end_headers()
                    return
                outer.downloads += 1
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(outer.body)))
                if outer.etag:
                    self.send_header("ETag", outer.etag)
                if outer.stamp:
                    self.send_header("Last-Modified", outer.stamp)
                for line in ([outer.cache_control] if isinstance(outer.cache_control, str) else outer.cache_control or []):
                    self.send_header("Cache-Control", line)
                if outer.vary:
                    self.send_header("Vary", outer.vary)
                self.end_headers()
                body = outer.body
                if outer.stall:
                    cut = int(len(body) * outer.stall_at)
                    self.wfile.write(body[:cut])
                    self.wfile.flush()
                    outer.sent += cut
                    if outer.over.wait(outer.stall):
                        return
                    self.wfile.write(body[cut:])
                    outer.sent += len(body) - cut
                    return
                if not outer.drip:
                    self.wfile.write(body)
                    outer.sent += len(body)
                    return
                step = max(1, len(body) // 20)
                for at in range(0, len(body), step):
                    try:
                        self.wfile.write(body[at:at + step])
                        self.wfile.flush()
                        outer.sent += len(body[at:at + step])
                    except OSError:
                        outer.aborted.set()
                        return
                    time.sleep(outer.drip / 20)

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        test.addCleanup(srv.server_close)
        test.addCleanup(srv.shutdown)
        test.addCleanup(self.over.set)
        self.url = "http://127.0.0.1:%d/a.png" % srv.server_address[1]
        self.redirect = "http://127.0.0.1:%d/r" % srv.server_address[1]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class RevalidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "1")
        cls.mw._public = lambda host, kind="image": host  # these hosts are local: the public-address rule is not what is tested

    def setUp(self):
        self.verified = []  # the size of every file the worker's PLAN check was run on: a decode
        real = self.mw.verify

        def counted(raw, *a, **k):
            self.verified.append(len(raw))
            return real(raw, *a, **k)

        self.mw.verify = counted
        self.addCleanup(setattr, self.mw, "verify", real)
        self.srv = Served(self.mw)
        self.addCleanup(self.srv.close)
        self.raw = encoded(64, 64, "PNG", seed=1)
        self.other = encoded(64, 64, "PNG", seed=2)

    def plan(self, url, revalidate=None):
        body = {"plan": {"url": url}, "max_side": 8192, "timeout_ms": 20000}
        if revalidate is not None:
            body["revalidate"] = revalidate
        return ask(self.srv.port, body)

    def stored(self, **kw):
        """What the front-end stored of the image `self.raw` at `v1`: what it sends back as "revalidate", and what a 304 that says nothing
        of Cache-Control answers as the origin (the worker's plan rules included)."""
        return dict({"sha": sha(self.raw), "etag": '"v1"', "last_modified": STAMP, "rules": self.mw.PLAN_RULES}, **kw)

    def said(self, **kw):
        """What the worker says of an origin after a 200 that carries no Cache-Control: `stored` and "keep": "plan"."""
        return dict(self.stored(), keep="plan", **kw)

    def test_a_first_read_says_the_origins_validators_and_the_content_hash(self):
        origin = Origin(self, self.raw)
        h, data = self.plan(origin.url)
        self.assertTrue(h["ok"], h)
        self.assertEqual(data, self.raw, "a URL image's bytes come back with its plan, as before")
        self.assertEqual(h["origin"], self.said())
        self.assertEqual(h["image"]["sha"], sha(self.raw))
        self.assertEqual(origin.asked, [(None, None)], "nothing stored: a plain request")

    def test_a_304_is_unchanged_and_nothing_is_decoded_or_sent(self):
        origin = Origin(self, self.raw)
        self.plan(origin.url)
        self.assertEqual(self.verified, [len(self.raw)])
        h, data = self.plan(origin.url, self.stored())
        self.assertEqual(h, {"ok": True, "unchanged": True, "origin": self.stored()})
        self.assertEqual(data, b"", "no bytes: the front-end has the plan")
        self.assertEqual(origin.asked[-1], ('"v1"', STAMP), "both validators go with the request (RFC 9111 4.3.1)")
        self.assertEqual(self.verified, [len(self.raw)], "the file was not checked again")

    def test_the_validators_that_exist_are_the_ones_sent(self):
        origin = Origin(self, self.raw)
        rules = self.mw.PLAN_RULES
        h, _ = self.plan(origin.url, {"sha": sha(self.raw), "etag": '"v1"', "rules": rules})
        self.assertEqual(origin.asked[-1], ('"v1"', None))
        self.assertTrue(h.get("unchanged"), h)
        h, _ = self.plan(origin.url, {"sha": sha(self.raw), "last_modified": STAMP, "rules": rules})
        self.assertEqual(origin.asked[-1], (None, STAMP))
        self.assertTrue(h.get("unchanged"), h)
        h, _ = self.plan(origin.url, {"sha": sha(self.raw), "rules": rules})
        self.assertEqual(origin.asked[-1], (None, None), "no validator stored: an unconditional request, the hash decides")
        self.assertTrue(h.get("unchanged"), h)
        self.assertEqual(self.verified, [], "no decode in any of the three")

    def test_a_304_without_a_last_modified_keeps_the_stored_one(self):
        origin = Origin(self, self.raw, etag='"v1"', stamp=None)
        h, _ = self.plan(origin.url, self.stored())
        self.assertTrue(h.get("unchanged"), h)
        self.assertEqual(h["origin"], self.stored(), "the 304's ETag, and the stored Last-Modified (RFC 9111 4.3.4: the 304's fields update the stored ones)")

    def test_a_200_with_the_stored_content_is_unchanged_too(self):
        origin = Origin(self, self.raw, etag='"v2"', stamp=EARLIER)  # another ETag: the server sends the file again
        h, data = self.plan(origin.url, self.stored())
        self.assertEqual(h, {"ok": True, "unchanged": True, "origin": self.said(etag='"v2"', last_modified=EARLIER)})
        self.assertEqual(data, b"")
        self.assertEqual(self.verified, [], "the same bytes as stored: no decode")

    def test_a_200_with_new_content_is_read_as_new(self):
        origin = Origin(self, self.other, etag='"v2"', stamp=EARLIER)
        h, data = self.plan(origin.url, self.stored())
        self.assertTrue(h["ok"] and "unchanged" not in h, h)
        self.assertEqual((data, h["image"]["sha"]), (self.other, sha(self.other)))
        self.assertEqual(h["origin"], self.said(sha=sha(self.other), etag='"v2"', last_modified=EARLIER))
        self.assertEqual(self.verified, [len(self.other)])

    def test_the_fetch_only_call_revalidates_too(self):
        origin = Origin(self, self.raw)
        h, data = ask(self.srv.port, {"fetch": {"url": origin.url}, "timeout_ms": 20000})
        self.assertEqual((h["ok"], h["bytes"], data, h["origin"]), (True, len(self.raw), self.raw, self.said()))
        h, data = ask(self.srv.port, {"fetch": {"url": origin.url}, "timeout_ms": 20000, "revalidate": self.stored()})
        self.assertEqual((h, data), ({"ok": True, "unchanged": True, "origin": self.stored()}, b""))
        origin.body, origin.etag = self.other, '"v2"'
        h, data = ask(self.srv.port, {"fetch": {"url": origin.url}, "timeout_ms": 20000, "revalidate": self.stored()})
        self.assertEqual((h["ok"], h["bytes"], data, h["origin"]["sha"]), (True, len(self.other), self.other, sha(self.other)))
        self.assertEqual(self.verified, [], "a fetch-only call decodes nothing")

    def test_an_error_answer_is_the_same_error_whatever_is_stored(self):
        origin = Origin(self, self.raw)
        for status in (404, 410, 401, 403, 429, 501):
            origin.status = status
            plain, _ = self.plan(origin.url)
            asked = len(origin.asked)
            again, _ = self.plan(origin.url, self.stored())
            self.assertEqual(origin.asked[asked], ('"v1"', STAMP), "the request was conditional")
            self.assertFalse(again["ok"], again)
            self.assertEqual(again, plain, "the same error frame as without the stored validators (%d), code and all" % status)
            self.assertNotIn("code", again)
            self.assertIn("HTTP Error %d" % status, again["error"])

    def test_a_host_that_cannot_be_connected_is_unreachable_as_before(self):
        real = self.mw._public

        def no_name(host, kind="image"):
            raise socket.gaierror(-2, "Name or service not known")

        self.mw._public = no_name  # a name that does not resolve: this worker did not reach the host
        self.addCleanup(setattr, self.mw, "_public", real)
        h, _ = self.plan("http://no-such-host.test/a.png", self.stored())
        self.assertEqual((h["ok"], h.get("code")), (False, "unreachable"), h)

    def test_a_silent_host_is_disconnected_for_a_revalidation_only(self):
        # the connection is made (the listener's backlog takes it) and nothing comes: the worker's 1 s download limit ends it
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        self.addCleanup(listener.close)
        url = "http://127.0.0.1:%d/a.png" % listener.getsockname()[1]
        h, _ = self.plan(url, self.stored())
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        h, _ = self.plan(url)
        self.assertFalse(h["ok"])
        self.assertNotIn("code", h, "a plain read that times out is final, as before")

    def test_a_host_that_cuts_the_connection_is_disconnected_for_a_revalidation_only(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        self.addCleanup(listener.close)

        def cut():
            while True:
                try:
                    c, _ = listener.accept()
                except OSError:
                    return
                c.recv(4096)
                c.close()

        threading.Thread(target=cut, daemon=True).start()
        url = "http://127.0.0.1:%d/a.png" % listener.getsockname()[1]
        h, _ = self.plan(url, self.stored())
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        h, _ = self.plan(url)
        self.assertFalse(h["ok"])
        self.assertNotIn("code", h)

    def test_an_inline_image_is_untouched_by_the_key(self):
        h, data = ask(self.srv.port, {"plan": record(self.raw), "max_side": 8192, "revalidate": self.stored()})
        self.assertTrue(h["ok"] and "unchanged" not in h and "origin" not in h, h)
        self.assertEqual((data, h["image"]["sha"]), (b"", sha(self.raw)))

    def test_a_validator_is_a_clean_header_value_or_not_sent(self):
        origin = Origin(self, self.raw)
        h, _ = self.plan(origin.url, self.stored(etag='"v1"\r\nX-Injected: 1'))
        self.assertEqual(origin.asked[-1], (None, STAMP), "the unclean ETag is dropped, the Last-Modified goes")
        self.assertTrue(h.get("unchanged"), h)
        h, _ = self.plan(origin.url, self.stored(etag="x" * 600, last_modified="é"))
        self.assertEqual(origin.asked[-1], (None, None), "too long, or not visible ASCII: not sent")
        self.assertTrue(h.get("unchanged"), h)
        for bad in (None, 7, "", "zz" * 32, "A" * 63, "A" * 64):
            h, _ = self.plan(origin.url, {"sha": bad, "etag": '"v1"'})
            self.assertEqual(origin.asked[-1], (None, None), "a stored hash that is no SHA-256 is a plain request: %r" % (bad,))
            self.assertTrue(h["ok"] and "unchanged" not in h, h)

    def test_a_redirect_carries_the_validators_to_its_target(self):
        origin = Origin(self, self.raw)
        h, _ = self.plan(origin.redirect, self.stored())
        self.assertEqual(origin.paths[-2:], ["/r", "/a.png"])
        self.assertEqual(origin.asked[-1], ('"v1"', STAMP), "the target was asked with the validators")
        self.assertTrue(h.get("unchanged"), h)

    def test_fetch_gives_its_sentinel_and_the_validators_directly(self):
        origin = Origin(self, self.raw)
        seen = {}
        got = self.mw.fetch({"url": origin.url}, have=self.stored(), origin=seen)
        self.assertIs(got, self.mw.UNCHANGED)
        self.assertEqual(seen, {"etag": '"v1"', "last_modified": STAMP})
        seen = {}
        got = self.mw.fetch({"url": origin.url}, origin=seen)
        self.assertEqual((bytes(got), seen), (self.raw, {"etag": '"v1"', "last_modified": STAMP, "keep": "plan"}))

    def test_a_304_nobody_asked_for_is_an_error_as_before(self):
        origin = Origin(self, self.raw)
        origin.status = 304  # a host that answers 304 to anything
        for have in (None, {"sha": sha(self.raw)}):  # no validator was sent: there is nothing the 304 could mean
            with self.assertRaises(Exception) as cm:
                self.mw.fetch({"url": origin.url}, have=have) if have else self.mw.fetch({"url": origin.url})
            self.assertEqual(getattr(cm.exception, "code", None), 304, cm.exception)

    # a 304 that names another entity than the one asked about (RFC 9111 4.3.4)

    def test_a_304_that_names_another_entity_is_asked_again_and_the_hash_decides(self):
        origin = Origin(self, self.raw)
        origin.etag304 = '"zzz"'  # answers 304 to If-None-Match "v1" but names "zzz": a proxy with per-node ETags
        h, data = self.plan(origin.url, self.stored())
        self.assertEqual(origin.asked, [('"v1"', STAMP), (None, None)], "asked once more, without validators")
        self.assertEqual(h, {"ok": True, "unchanged": True, "origin": self.said()}, "the same bytes: unchanged by their hash")
        self.assertEqual((data, origin.downloads, self.verified), (b"", 1, []))
        origin.body = self.other
        h, data = self.plan(origin.url, self.stored())
        self.assertTrue(h["ok"] and "unchanged" not in h, h)
        self.assertEqual((data, h["image"]["sha"]), (self.other, sha(self.other)), "other bytes: read as new")

    def test_a_304_with_the_same_entity_in_weak_form_is_unchanged(self):
        origin = Origin(self, self.raw)
        origin.etag304 = 'W/"v1"'
        h, _ = self.plan(origin.url, self.stored())
        self.assertEqual(origin.asked, [('"v1"', STAMP)], "one request: a weak comparison matches")
        self.assertTrue(h.get("unchanged"), h)

    # a weak ETag and a Last-Modified-only origin

    def test_a_weak_etag_goes_back_as_it_came(self):
        origin = Origin(self, self.raw, etag='W/"w1"')
        h, _ = self.plan(origin.url)
        self.assertEqual(h["origin"]["etag"], 'W/"w1"')
        h, _ = self.plan(origin.url, self.stored(etag='W/"w1"'))
        self.assertEqual(origin.asked[-1][0], 'W/"w1"')
        self.assertTrue(h.get("unchanged"), h)

    def test_an_origin_with_only_a_last_modified_cannot_tell_a_file_replaced_by_an_older_one(self):
        # RFC 9110 13.1.3: not modified when the date is not later than the one sent. Said here so that it is known, not to bless it
        origin = Origin(self, self.raw, etag=None, stamp=STAMP)
        origin.body, origin.stamp = self.other, EARLIER
        h, data = self.plan(origin.url, {"sha": sha(self.raw), "last_modified": STAMP, "rules": self.mw.PLAN_RULES})
        self.assertTrue(h.get("unchanged"), h)
        self.assertEqual((data, origin.downloads), (b"", 0), "the origin said 304: nothing was read")

    # 5xx (RFC 9111 4.3.3: the origin cannot give it now)

    def test_a_5xx_of_a_revalidation_is_disconnected_with_the_same_words(self):
        origin = Origin(self, self.raw)
        for status in (500, 502, 503, 504):
            origin.status = status
            plain, _ = self.plan(origin.url)
            again, _ = self.plan(origin.url, self.stored())
            self.assertEqual((again["ok"], again.get("code")), (False, "disconnected"), again)
            self.assertEqual(again["error"], plain["error"], "the words of the error it was")
            self.assertIn("HTTP Error %d" % status, again["error"])
            self.assertNotIn("code", plain, "a plain read of a 5xx is the final error it was")
        self.assertEqual(origin.asked[-1], ('"v1"', STAMP))

    # the plan rules of the worker that made a stored plan

    def test_a_stored_plan_of_other_rules_is_a_plain_read(self):
        origin = Origin(self, self.raw)
        for rules in (None, self.mw.PLAN_RULES + 1):
            body = self.stored()
            body.pop("rules")
            if rules is not None:
                body["rules"] = rules
            h, data = self.plan(origin.url, body)
            self.assertEqual(origin.asked[-1], (None, None), "a plain request: %r" % (rules,))
            self.assertTrue(h["ok"] and "unchanged" not in h and data == self.raw, h)
            self.assertEqual(h["origin"]["rules"], self.mw.PLAN_RULES)

    # what the origin lets a shared cache keep (RFC 9111 5.2.2, 4.1)

    def test_the_origins_cache_control_is_said_as_one_word(self):
        origin = Origin(self, self.raw)
        for cc, vary, word in (("no-store", None, "none"), ("private", None, "none"), ("no-cache", None, "no_stale"),
                               ("max-age=60, must-revalidate", None, "no_stale"), ("s-maxage=30", None, "no_stale"),
                               ("public, max-age=60", None, "plan"), (None, "*", "none"), (None, "Accept-Encoding", "plan")):
            origin.cache_control, origin.vary = cc, vary
            h, _ = self.plan(origin.url)
            self.assertEqual(h["origin"]["keep"], word, (cc, vary))

    def test_a_304_changes_what_is_kept_only_when_it_says_something(self):
        origin = Origin(self, self.raw)
        h, _ = self.plan(origin.url, self.stored())
        self.assertNotIn("keep", h["origin"], "a 304 with no Cache-Control: the front-end keeps what it stored")
        origin.cc304 = "no-cache"
        h, _ = self.plan(origin.url, self.stored())
        self.assertEqual(h["origin"]["keep"], "no_stale")
        origin.cc304 = "no-store"
        h, _ = self.plan(origin.url, self.stored())
        self.assertEqual((h.get("unchanged"), h["origin"]["keep"]), (True, "none"))

    def test_a_304_that_names_only_vary_keeps_the_stored_word(self):
        origin = Origin(self, self.raw)
        origin.vary304 = "Accept-Encoding"
        h, _ = self.plan(origin.url, self.stored())
        self.assertTrue(h.get("unchanged"), h)
        self.assertNotIn("keep", h["origin"], "no Cache-Control in it: the stored word stands")

    def test_the_200_of_the_same_bytes_says_its_own_cache_control(self):
        origin = Origin(self, self.raw, etag='"v2"', cache_control="no-store")
        h, _ = self.plan(origin.url, self.stored())
        self.assertEqual((h.get("unchanged"), h["origin"]["keep"]), (True, "none"))

    def test_plan_call_takes_the_plain_hash_it_is_given(self):
        calls, real = [], self.mw.digest_full
        self.mw.digest_full = lambda *a, **k: calls.append(a) or real(*a, **k)
        self.addCleanup(setattr, self.mw, "digest_full", real)
        hdr, data = self.mw.plan_call({"plan": {"url": "http://example.invalid/a.png"}}, self.raw, plain_sha=sha(self.raw))
        self.assertEqual((hdr["sha"], calls, bytes(data)), (sha(self.raw), [], bytes(self.raw)), "the hash was not made twice")
        hdr, _ = self.mw.plan_call({"plan": {"url": "http://example.invalid/a.png", "detail": "low"}}, self.raw, plain_sha=sha(self.raw))
        self.assertEqual((hdr["sha"], len(calls)), (sha(self.raw + b"\0detail=low"), 1), "at detail low the mark makes another hash")


class RecheckBoundTests(unittest.TestCase):
    """A revalidation's own bound (--revalidate-timeout-s): its origin has that long to be connected to and to begin its answer (the
    status line and headers), whatever the download's time (--fetch-timeout-s) is; past it the call is answered "disconnected" and the
    front-end uses its stored plan. The body that follows has the download's time. Here: download limit 4 s, re-check bound 1 s."""

    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "4", "--revalidate-timeout-s", "1")
        cls.mw._public = lambda host, kind="image": host

    def setUp(self):
        self.srv = Served(self.mw)
        self.addCleanup(self.srv.close)
        self.raw = encoded(64, 64, "PNG", seed=1)
        self.other = encoded(64, 64, "PNG", seed=2)
        self.revalidate = {"sha": sha(self.raw), "etag": '"v1"', "last_modified": STAMP, "rules": self.mw.PLAN_RULES}

    def timed(self, body):
        t0 = time.monotonic()
        h, data = ask(self.srv.port, body)
        return h, data, time.monotonic() - t0

    def plan(self, url, **extra):
        return self.timed(dict({"plan": {"url": url}, "max_side": 8192, "timeout_ms": 20000}, **extra))

    def waited_the_bound(self, took):
        self.assertGreaterEqual(took, 0.9, "the bound was the wait")
        self.assertLess(took, 2.5, "waited %.1f s: the download's 4 s, not the re-check's 1 s" % took)

    def test_an_origin_slower_than_the_bound_costs_the_bound_and_the_stored_plan_stands(self):
        origin = Origin(self, self.raw, delay=8)
        h, _, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)
        self.assertIn("origin did not begin its answer within 1 s", h["error"])
        self.assertEqual(origin.asked, [('"v1"', STAMP)], "the origin was asked, once")

    def test_the_same_origin_is_read_in_full_by_a_plain_read(self):
        origin = Origin(self, self.raw, delay=2)  # slower than the bound, quicker than the download's time
        h, _, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)
        h, data, took = self.plan(origin.url)
        self.assertTrue(h["ok"], h)
        self.assertEqual(data, self.raw)
        self.assertGreaterEqual(took, 1.9, "a plain read waits for the origin: the bound is the re-check's only")

    def test_a_host_that_connects_and_says_nothing_costs_the_bound(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        self.addCleanup(listener.close)
        h, _, took = self.plan("http://127.0.0.1:%d/a.png" % listener.getsockname()[1], revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)

    def test_the_fetch_only_call_has_the_bound_too(self):
        origin = Origin(self, self.raw, delay=8)
        h, _, took = self.timed({"fetch": {"url": origin.url}, "timeout_ms": 20000, "revalidate": self.revalidate})
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)

    def test_a_body_slower_than_the_bound_is_not_cut_by_it(self):
        # the origin answers at once (it does not know the validators: a 200) and sends the file over 2 s: the bound was for the answer
        origin = Origin(self, self.raw, drip=2)
        h, data, took = self.plan(origin.url, revalidate=dict(self.revalidate, etag='"v0"'))
        self.assertEqual(h, {"ok": True, "unchanged": True, "origin": dict(self.revalidate, etag='"v1"', keep="plan")})
        self.assertEqual(data, b"")
        self.assertGreaterEqual(took, 1.5, "the body took its 2 s")
        origin = Origin(self, self.other, etag='"v2"', drip=2)  # the file changed: read as new, its body as slow
        h, data, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertTrue(h["ok"] and "unchanged" not in h, h)
        self.assertEqual(data, self.other)

    def test_a_body_that_pauses_past_the_bound_is_read_in_full(self):
        # the answer began in time: the body has the download's time and the usual per-read limit (4 s here), not the bound's 1 s
        for at in (0.5, 0.0):  # half the body, then nothing for 2.5 s / the headers, then nothing for 2.5 s
            origin = Origin(self, self.raw, stall=2.5, stall_at=at)
            h, data, took = self.plan(origin.url, revalidate=dict(self.revalidate, etag='"v0"'))
            self.assertEqual((h["ok"], h.get("unchanged"), data), (True, True, b""), (at, h))
            self.assertGreaterEqual(took, 2.4, "the body took its pause")
            origin = Origin(self, self.other, etag='"v2"', stall=2.5, stall_at=at)  # the file changed: read as new, its body as slow
            h, data, took = self.plan(origin.url, revalidate=self.revalidate)
            self.assertTrue(h["ok"] and "unchanged" not in h, (at, h))
            self.assertEqual(data, self.other)

    def test_a_body_that_pauses_past_the_download_limit_is_cut_by_it(self):
        origin = Origin(self, self.raw, stall=8)  # past the 4 s: the download's own limit, as for a plain read
        h, _, took = self.plan(origin.url, revalidate=dict(self.revalidate, etag='"v0"'))
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.assertGreaterEqual(took, 3.5)
        self.assertLess(took, 5.5)

    def test_the_names_lookup_is_inside_the_bound(self):
        origin = Origin(self, self.raw)
        release = threading.Event()
        real = self.mw._public
        self.addCleanup(setattr, self.mw, "_public", real)
        self.addCleanup(release.set)
        self.mw._public = lambda host, kind="image": (release.wait(3), host)[1]  # a resolver that takes 3 s
        h, _, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)
        self.assertEqual(origin.asked, [], "the origin was never reached")

    def test_a_redirects_hops_share_the_one_bound(self):
        origin = Origin(self, self.raw, delay=0.7)  # each hop answers in 0.7 s, under the bound; the two together are over it
        h, _, took = self.plan(origin.redirect, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)
        self.assertEqual(origin.paths, ["/r", "/a.png"], "the second hop was asked and cut")

    def test_a_silent_tls_host_costs_the_bound(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        self.addCleanup(listener.close)
        h, _, took = self.plan("https://127.0.0.1:%d/a.png" % listener.getsockname()[1], revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)

    def test_a_304_of_another_entity_does_not_restart_the_bound(self):
        # 304 naming another ETag after 0.8 s: the worker asks again, and the answer to that comes 0.8 s later; both are under the bound,
        # the two together over it: the call has its one bound, not one for each request
        origin = Origin(self, self.raw, delay=0.8)
        origin.etag304 = '"other"'
        h, _, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.assertLess(took, 1.8, "waited %.1f s: a second bound" % took)
        self.assertEqual(origin.asked, [('"v1"', STAMP), (None, None)], "asked again without validators, then cut")

    def test_the_connect_is_given_the_bound_not_the_downloads_time(self):
        # a host that drops the SYN, made deterministic: a connect to port 9 sleeps the time it is given (at most 6 s) and times out
        asked = []
        real = socket.create_connection

        def black_hole(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
            if address[1] != 9:
                return real(address, timeout, source_address)
            asked.append(timeout)
            time.sleep(min(timeout, 6))
            raise TimeoutError("timed out")

        socket.create_connection = black_hole
        self.addCleanup(setattr, socket, "create_connection", real)
        h, _, took = self.plan("http://127.0.0.1:9/a.png", revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.waited_the_bound(took)  # the download's 4 s (urllib's 20 s) is what a connect not given the bound would wait
        self.assertEqual(len(asked), 1)
        self.assertTrue(0 < asked[0] <= 1.0, "the connect was given %.2f s: the bound's 1 s, not the download's" % asked[0])

    def test_a_304_of_another_entity_after_the_bound_is_not_asked_again(self):
        # the watch's tick is what usually ends a call at its bound, so it is stopped here: the call's own check of the bound's end is what
        # sees that the 304 (after 1.3 s, naming another ETag) came late, and the origin is not asked again
        self.addCleanup(setattr, self.mw.Watch, "_run", self.mw.Watch._run)
        self.mw.Watch._run = lambda watch: None
        origin = Origin(self, self.raw, delay=1.3)
        origin.etag304 = '"other"'
        h, _, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.assertIn("origin did not begin its answer within 1 s", h["error"])
        self.assertGreaterEqual(took, 1.2)
        self.assertLess(took, 2.0, "waited %.1f s: the origin was asked again (it would answer after 1.3 s more)" % took)
        self.assertEqual(origin.asked, [('"v1"', STAMP)], "asked once")

    def test_a_quick_answer_is_what_it_was(self):
        origin = Origin(self, self.raw)
        h, data, took = self.plan(origin.url, revalidate=self.revalidate)
        self.assertEqual((h["ok"], h.get("unchanged"), data), (True, True, b""))
        self.assertLess(took, 1.0)


class RecheckBoundFlagTests(unittest.TestCase):
    def silent(self, mw):
        srv = Served(mw)
        self.addCleanup(srv.close)
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        self.addCleanup(listener.close)
        t0 = time.monotonic()
        h, _ = ask(srv.port, {"plan": {"url": "http://127.0.0.1:%d/a.png" % listener.getsockname()[1]}, "max_side": 8192, "timeout_ms": 20000,
                              "revalidate": {"sha": sha(b"x"), "etag": '"v1"', "rules": mw.PLAN_RULES}})
        return h, time.monotonic() - t0

    def test_the_default_is_five_seconds_and_a_bound_over_the_downloads_time_is_the_downloads(self):
        self.assertEqual(worker().a.revalidate_timeout_s, 5)
        for bound in ("30", "inf"):  # inf: no bound of its own
            mw = worker("--fetch-timeout-s", "1", "--revalidate-timeout-s", bound)
            mw._public = lambda host, kind="image": host
            h, took = self.silent(mw)
            self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), (bound, h))
            self.assertLess(took, 2.5, "the download's 1 s, not the re-check's " + bound)
            self.assertIn("took longer than 1 s to download", h["error"], "the download's words, as without the bound")

    def test_a_bound_under_a_second_is_refused(self):
        for bad in ("0", "-1", "-0", "0.5", "0.001", "1e-9", "nan"):
            with self.assertRaises(SystemExit, msg=bad) as e:
                worker("--revalidate-timeout-s", bad)
            self.assertIn("--revalidate-timeout-s", str(e.exception.code), "refused by the worker's own check, saying which flag")
        self.assertEqual(worker("--revalidate-timeout-s", "1").a.revalidate_timeout_s, 1)

    def test_a_304_of_another_entity_does_not_restart_the_downloads_clock(self):
        # no bound of its own here (the flag is over the 2 s limit): 304 after 1.5 s naming another ETag, the new request answered in 1.5 s
        # more; the 2 s of the download are for the call, not for each request: cut at 2.0 s, where a clock of its own for the second
        # request would end it at 3.0 s
        mw = worker("--fetch-timeout-s", "2", "--revalidate-timeout-s", "30")
        mw._public = lambda host, kind="image": host
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(64, 64, "PNG", seed=1)
        origin = Origin(self, raw, delay=1.5)
        origin.etag304 = '"other"'
        t0 = time.monotonic()
        h, _ = ask(srv.port, {"plan": {"url": origin.url}, "max_side": 8192, "timeout_ms": 20000,
                              "revalidate": {"sha": sha(raw), "etag": '"v1"', "last_modified": STAMP, "rules": mw.PLAN_RULES}})
        took = time.monotonic() - t0
        self.assertEqual((h["ok"], h.get("code")), (False, "disconnected"), h)
        self.assertLess(took, 2.6, "waited %.1f s: a second 2 s" % took)
        self.assertGreaterEqual(took, 1.9, "the second request was asked, and cut at the call's 2 s")
        self.assertIn("took longer than 2 s to download", h["error"])


class CacheKeepTests(unittest.TestCase):
    """What `cache_keep` makes of a response's Cache-Control and Vary: "none" (nothing of the response may be kept: no-store, an unqualified
    private, Vary: *), "no_stale" (kept, but never used without the origin's word: an unqualified no-cache, must-revalidate,
    proxy-revalidate, s-maxage), else "plan". Directive names are case-insensitive, a quoted value may hold commas, and the strongest
    answer of all the lines wins."""

    @classmethod
    def setUpClass(cls):
        cls.mw = worker()

    def keep(self, cache_control=(), vary=(), said_nothing="plan"):
        m = http.client.HTTPMessage()
        for line in ([cache_control] if isinstance(cache_control, str) else cache_control):
            m.add_header("Cache-Control", line)
        for line in ([vary] if isinstance(vary, str) else vary):
            m.add_header("Vary", line)
        return self.mw.cache_keep(m, said_nothing)

    def test_a_304_with_no_directive_says_nothing(self):
        for cache_control, vary, want in (((), "Accept-Encoding", None), ("", (), None), (" , ", (), None), ((), "*", "none"),
                                          ("max-age=60", (), "plan"), ("no-cache", "Accept-Encoding", "no_stale"), ("no-store", (), "none")):
            self.assertEqual(self.keep(cache_control, vary, said_nothing=None), want, (cache_control, vary))
        self.assertEqual(self.keep(" , ", "Accept-Encoding"), "plan", "a 200 with neither: plan")

    def test_the_table(self):
        for cache_control, vary, want in (
            ((), (), "plan"),
            ("public, max-age=60", (), "plan"),
            ("max-age=0", (), "plan"),
            ("immutable, max-age=31536000", (), "plan"),
            ("no-store", (), "none"),
            ("NO-STORE", (), "none"),
            ("max-age=60, No-Store", (), "none"),
            ("private", (), "none"),
            ('private="X-A, X-B"', (), "plan"),
            ("no-cache", (), "no_stale"),
            ('no-cache="Set-Cookie"', (), "plan"),
            ("must-revalidate", (), "no_stale"),
            ("proxy-revalidate", (), "no_stale"),
            ("s-maxage=30", (), "no_stale"),
            ("max-age=60, must-revalidate", (), "no_stale"),
            ("no-cache, private", (), "none"),
            ('no-cache="a, no-store", max-age=5', (), "plan"),
            ('private="a\\"b, c", must-revalidate', (), "no_stale"),
            (["max-age=1", "no-store"], (), "none"),
            (["max-age=1", "must-revalidate"], (), "no_stale"),
            ((), "*", "none"),
            ((), "Accept-Encoding", "plan"),
            ((), "Accept-Encoding, *", "none"),
            ((), ["Accept-Encoding", "*"], "none"),
            ("must-revalidate", "*", "none"),
            ("", (), "plan"),
        ):
            self.assertEqual(self.keep(cache_control, vary), want, (cache_control, vary))

    def test_no_header_at_all_is_not_a_word(self):
        self.assertIsNone(self.mw.cache_keep(http.client.HTTPMessage(), said_nothing=None), "a 304 with neither header says nothing")
        m = http.client.HTTPMessage()
        m.add_header("ETag", '"x"')
        self.assertIsNone(self.mw.cache_keep(m, said_nothing=None))
        m.add_header("Cache-Control", "no-cache")
        self.assertEqual(self.mw.cache_keep(m, said_nothing=None), "no_stale")


if __name__ == "__main__":
    unittest.main()
