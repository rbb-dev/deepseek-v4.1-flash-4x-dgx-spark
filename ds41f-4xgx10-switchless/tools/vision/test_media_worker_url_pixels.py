"""CPU tests of a PIXELS call for an image by URL whose bytes the front-end does not hold (it used the plan stored from an earlier turn,
because the origin said "unchanged" or could not be reached); no model, no GPU, no network beyond loopback.

    python3 -m unittest discover -s tools/vision -p test_media_worker_url_pixels.py -v

Such a call names the record (the URL) and "want": {"sha": the content's SHA-256, "bytes": its size}. The worker must not hold the PIXELS
lane while the origin sends the file (the engine's pulls wait on that lane): it gives its PIXELS slot back, takes a download slot, reads
the file within the call's deadline, the client's presence and the lease claim's size, checks the file against "want" before decoding
anything (another file is code "changed"), checks the real pixel charge against the claim (over_lease), and only then takes the PIXELS
slot again to decode. A call that names no "want" is held to the same time and size limits.
"""
import socket
import struct
import json
import threading
import time
import unittest

from test_media_worker_pull import Served, encoded, record, worker
from test_media_worker_revalidate import Origin, sha


def frame(port, body, raw=b"", timeout=20):
    """One call; its first frame (JSON, bytes), or None when the worker closed the connection without an answer."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        j = json.dumps(body).encode()
        s.sendall(struct.pack("<I", len(j)) + j + raw)
        f = s.makefile("rb")
        head = f.read(4)
        if len(head) < 4:
            return None
        (n,) = struct.unpack("<I", head)
        h = json.loads(f.read(n))
        (m,) = struct.unpack("<Q", f.read(8))
        return h, f.read(m)


class UrlPixelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "4", "--pixel-decodes", "1")
        cls.mw._public = lambda host, kind="image": host  # these hosts are local: the public-address rule is not what is tested

    def setUp(self):
        self.srv = Served(self.mw)
        self.addCleanup(self.srv.close)
        self.raw = encoded(64, 64, "PNG", seed=1)
        self.other = encoded(64, 64, "PNG", seed=2)
        self.decoded = []  # the size of every file the PIXELS decode was run on
        real = self.mw.plan

        def counted(raw, *a, **k):
            self.decoded.append(len(raw))
            return real(raw, *a, **k)

        self.mw.plan = counted
        self.addCleanup(setattr, self.mw, "plan", real)

    def want(self, raw=None):
        raw = self.raw if raw is None else raw
        return {"sha": sha(raw), "bytes": len(raw)}

    def pixels(self, url, req=1, want=True, **extra):
        body = {"req": req, "pixels": {"url": url}, "max_side": 8192, "timeout_ms": 20000}
        if want:
            body["want"] = self.want() if want is True else want
        body.update(extra)
        return frame(self.srv.port, body)

    def settled(self):
        """Both lanes are free (a call's slots are given back when it ends, a moment after its answer)."""
        t0 = time.monotonic()
        while (self.mw._pixel.used or self.mw._fetch.used) and time.monotonic() - t0 < 3:
            time.sleep(0.02)
        return self.mw._pixel.used, self.mw._fetch.used

    def test_the_pixels_of_a_url_are_the_pixels_of_its_bytes(self):
        origin = Origin(self, self.raw)
        inline = frame(self.srv.port, {"req": 9, "pixels": record(self.raw), "max_side": 8192})
        for want in (True, False):
            h, data = self.pixels(origin.url, want=want)
            self.assertTrue(h["ok"], h)
            for k in ("rows", "hash", "grid", "bytes"):
                self.assertEqual(h["image"][k], inline[0]["image"][k], k)
            self.assertEqual(data, inline[1])
        self.assertEqual(origin.asked, [(None, None), (None, None)], "a plain read of the file: no validator, the hash is the check")
        self.assertEqual(self.settled(), (0, 0))

    def test_the_pixels_lane_is_free_while_the_origin_sends_the_file(self):
        origin = Origin(self, self.raw, drip=3.0)
        slow = []
        t = threading.Thread(target=lambda: slow.append(self.pixels(origin.url, req=1)))
        t.start()
        time.sleep(0.6)  # the slow call is in its download
        t0 = time.monotonic()
        h, _ = frame(self.srv.port, {"req": 2, "pixels": record(self.other), "max_side": 8192})
        took = time.monotonic() - t0
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 1.5, "another request's pull was served while the origin dripped (the one PIXELS slot was free)")
        t.join(15)
        self.assertTrue(slow and slow[0][0]["ok"], slow)
        self.assertEqual(self.settled(), (0, 0))

    def test_the_download_ends_at_the_calls_deadline(self):
        origin = Origin(self, self.raw, drip=3.0)
        t0 = time.monotonic()
        got = self.pixels(origin.url, timeout_ms=700)
        self.assertIsNone(got, "past its time the call is dropped: nothing is answered")
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(origin.aborted.wait(2.5), "the download was cut, not read to its end")
        self.assertEqual(self.settled(), (0, 0), "the call's slots went back")
        self.assertEqual(self.decoded, [])

    def test_a_client_that_goes_stops_the_download(self):
        origin = Origin(self, self.raw, drip=8.0)
        s = socket.create_connection(("127.0.0.1", self.srv.port))
        j = json.dumps({"req": 1, "pixels": {"url": origin.url}, "want": self.want(), "max_side": 8192, "timeout_ms": 20000}).encode()
        s.sendall(struct.pack("<I", len(j)) + j)
        time.sleep(0.6)
        s.close()
        self.assertTrue(origin.aborted.wait(2.5), "the worker went on reading for a client that had gone")
        self.assertEqual(self.settled(), (0, 0))
        self.assertEqual(self.decoded, [])

    def test_a_file_bigger_than_the_lease_claim_is_over_lease_and_never_decoded(self):
        big = encoded(300, 200, "PNG", seed=3)
        origin = Origin(self, big)
        claim = 50_000
        self.assertGreater(len(big), claim)
        h, data = self.pixels(origin.url, want=False, lease={"id": 1, "w": 1 << 40}, charge=claim)
        self.assertEqual((h["ok"], h.get("code")), (False, "over_lease"), h)
        self.assertGreater(h["charge"], claim)
        self.assertEqual((data, self.decoded), (b"", []), "nothing was decoded")
        self.assertEqual(self.settled(), (0, 0))
        self.assertEqual(self.mw.lease_charged(1), 0, "the claim was given back")

    def test_the_claim_bounds_the_download(self):
        big = encoded(1000, 1000, "PNG", seed=5)  # noise: about 3 MB, sent in 20 pieces over 3 s
        origin = Origin(self, big, drip=3.0)
        claim = 50_000
        self.assertGreater(len(big), 20 * claim)
        t0 = time.monotonic()
        h, _ = self.pixels(origin.url, want=False, lease={"id": 3, "w": 1 << 40}, charge=claim)
        self.assertEqual((h["ok"], h.get("code")), (False, "over_lease"), h)
        self.assertLess(time.monotonic() - t0, 2.0, "stopped at the claim, not at the end of the file")
        self.assertTrue(origin.aborted.wait(2.5))
        self.assertLess(origin.sent, len(big) // 2, "the origin sent %d of %d bytes: the worker went on reading past the claim" % (origin.sent, len(big)))
        self.assertEqual((self.decoded, self.settled()), ([], (0, 0)))

    def test_a_claim_under_the_planned_size_is_over_lease_not_changed(self):
        big = encoded(300, 200, "PNG", seed=3)
        origin = Origin(self, big)
        h, _ = self.pixels(origin.url, want=self.want(big), lease={"id": 4, "w": 1 << 40}, charge=50_000)
        self.assertEqual((h["ok"], h.get("code")), (False, "over_lease"), "the file is the planned one: the claim is short, not the image changed: %r" % (h,))

    def test_a_claim_under_the_files_real_charge_is_over_lease_with_the_real_charge(self):
        origin = Origin(self, self.raw)
        need = self.mw.charge_of(self.mw.charge_fields(self.raw))["pixel"]
        claim = len(self.raw) + 10_000  # holds the bytes, not the decode
        self.assertLess(claim, need)
        h, _ = self.pixels(origin.url, lease={"id": 2, "w": 1 << 40}, charge=claim)
        self.assertEqual((h["ok"], h.get("code"), h.get("charge")), (False, "over_lease", need), h)
        self.assertEqual(self.decoded, [])
        h, _ = self.pixels(origin.url, lease={"id": 2, "w": 1 << 40}, charge=need)
        self.assertTrue(h["ok"], "a claim that holds the real charge is served: %r" % (h,))
        self.assertEqual(self.settled(), (0, 0))

    def test_another_file_than_the_one_planned_is_changed_and_never_decoded(self):
        origin = Origin(self, self.other)
        h, _ = self.pixels(origin.url, want=self.want(self.raw))
        self.assertEqual((h["ok"], h.get("code")), (False, "changed"), h)
        self.assertIn("not the one that was planned", h["error"])
        self.assertEqual(self.decoded, [], "the check is before the decode")
        # other bytes: the hash says so; a larger file: the length does, before the whole file is read
        grown = Origin(self, encoded(300, 200, "PNG", seed=4), drip=8.0)
        t0 = time.monotonic()
        h, _ = self.pixels(grown.url, want=self.want(self.raw))
        self.assertEqual((h["ok"], h.get("code")), (False, "changed"), h)
        self.assertLess(time.monotonic() - t0, 2.5, "a file larger than the planned one stops the download at the planned size")
        self.assertTrue(grown.aborted.wait(2.5))
        self.assertEqual((self.decoded, self.settled()), ([], (0, 0)))

    def test_an_origin_that_cannot_be_reached_at_the_pull_is_unreachable(self):
        real = self.mw._public

        def no_name(host, kind="image"):
            raise socket.gaierror(-2, "Name or service not known")

        self.mw._public = no_name
        self.addCleanup(setattr, self.mw, "_public", real)
        h, _ = self.pixels("http://no-such-host.test/a.png")
        self.assertEqual((h["ok"], h.get("code")), (False, "unreachable"), h)
        self.assertEqual(self.settled(), (0, 0))

    def test_a_want_that_is_no_want_is_not_one(self):
        origin = Origin(self, self.raw)
        for bad in ({"sha": "zz" * 32, "bytes": len(self.raw)}, {"sha": sha(self.raw)}, {"sha": sha(self.raw), "bytes": -1}, "x", 5):
            h, _ = self.pixels(origin.url, want=bad)
            self.assertTrue(h["ok"], (bad, h))


class PlannedSizeIsTheLimitTests(unittest.TestCase):
    """A planned size that is --max-bytes itself: a longer file is still `changed`, not the plain size error."""

    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "4", "--max-bytes", "100000")
        cls.mw._public = lambda host, kind="image": host

    def test_a_file_over_a_planned_size_that_is_the_limit_is_changed(self):
        srv = Served(self.mw)
        self.addCleanup(srv.close)
        body = bytes(range(256)) * 600  # 153,600 bytes
        origin = Origin(self, body)
        want = {"sha": sha(body[:100000]), "bytes": 100000}
        h, _ = frame(srv.port, {"req": 1, "pixels": {"url": origin.url}, "want": want, "max_side": 8192, "timeout_ms": 20000})
        self.assertEqual((h["ok"], h.get("code")), (False, "changed"), h)


if __name__ == "__main__":
    unittest.main()
