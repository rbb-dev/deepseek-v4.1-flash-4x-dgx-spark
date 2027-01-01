"""Tests for the thinkingless steering solver (tools/thinkingless): a synthetic capture whose late rows share a direction and
whose closing FFN outputs move along another; the solver must recover both and write a steering npz."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
TOOL = os.path.join(os.path.dirname(HERE), "solve_wsp.py")
DIM = 5120


def e4m3_code(x):
    """Quantise one float to the nearest e4m3 code (enough for a test: round by brute search on the decode table)."""
    t = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if b >> 7 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        t[b] = s * m / 8.0 * 2.0 ** -6 if e == 0 else (np.nan if e == 15 and m == 7 else s * (1 + m / 8.0) * 2.0 ** (e - 7))
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(t)
    idx = np.zeros(x.shape, dtype=np.uint8)
    for i in np.ndindex(x.shape):
        idx[i] = np.nanargmin(np.where(ok, np.abs(t - x[i]), np.inf))
    return idx, t


def write_capture(path, layer, rank, pos0, h, out):
    hq, table = e4m3_code(np.clip(h, -400, 400))
    hs = np.full((h.shape[0], DIM // 32), 127, dtype=np.uint8)
    o = np.asarray(out, dtype=np.float32)
    ob = (o.view(np.uint32) >> 16).astype(np.uint16)
    with open(path, "wb") as f:
        f.write(b"DSGBCAP1")
        f.write(struct.pack("<6i", layer, rank, pos0, h.shape[0], DIM, 0))
        f.write(hq.tobytes())
        f.write(hs.tobytes())
        f.write(ob.tobytes())


class Solver(unittest.TestCase):
    def test_recovers_the_late_and_closing_directions(self):
        rng = np.random.default_rng(5)
        P, R, C = 6, 200, 8
        N = P + R + C
        late_dir = rng.standard_normal(DIM)
        late_dir /= np.linalg.norm(late_dir)
        close_dir = rng.standard_normal(DIM)
        close_dir /= np.linalg.norm(close_dir)
        early_end = P + int(0.30 * R)
        late_start = P + R - int(0.20 * R)
        close_start = P + R - 16
        with tempfile.TemporaryDirectory() as d:
            cap = os.path.join(d, "cap")
            os.makedirs(cap)
            # trace: buckets by position; h = noise + 3*late_dir on late rows, out = noise + 2*close_dir on close rows
            H = rng.standard_normal((N, DIM)) * 0.05
            O = rng.standard_normal((N, DIM)) * 0.02
            for p in range(late_start, P + R):
                H[p] += 1.0 * late_dir
            for p in range(close_start, P + R):
                O[p] += 1.0 * close_dir
            # one chunk of one trace: rank 0 owns rows [0, N) (the test solver only needs rows within the manifest)
            for L in (20, 21):
                write_capture(os.path.join(cap, f"c0000000.L{L:02d}.r{0}.bin"), L, 0, 0, H, O)
            man = {"traces": [{"n": N, "prompt": P, "reasoning": R, "content": C,
                               "buckets": {"prompt": [0, P], "early": [P, early_end], "mid": [early_end, late_start],
                                           "late": [late_start, close_start], "close": [close_start, P + R],
                                           "answer": [P + R, N]}}]}
            mpath = os.path.join(d, "manifest.json")
            with open(mpath, "w") as f:
                json.dump(man, f)
            npz = os.path.join(d, "steer.npz")
            r = subprocess.run([sys.executable, TOOL, "--capture", cap, "--manifest", mpath, "--out", npz, "--layers", "20-21"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            z = np.load(npz, allow_pickle=False)
            self.assertEqual(z["layers"].tolist(), [20, 21])
            for i in range(2):
                k = z["ffn_input_direction"][i]
                q = z["ffn_output_direction"][i]
                self.assertGreater(abs(float(k @ late_dir)), 0.4)
                self.assertGreater(abs(float(q @ close_dir)), 0.6)
                self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=5)
            self.assertTrue((z["scales"] > 0).all() and np.isfinite(z["scales"]).all())

    def test_a_missing_bucket_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            rng = np.random.default_rng(6)
            mpath = os.path.join(d, "manifest.json")
            man = {"traces": [{"n": 14, "prompt": 5, "reasoning": 3, "content": 5,
                               "buckets": {"prompt": [0, 5], "early": [5, 5], "mid": [5, 7], "late": [7, 8],
                                           "close": [7, 8], "answer": [8, 14]}}]}
            with open(mpath, "w") as f:
                json.dump(man, f)
            cap = os.path.join(d, "cap")
            os.makedirs(cap)
            write_capture(os.path.join(cap, "c0000000.L20.r0.bin"), 20, 0, 0, rng.standard_normal((14, DIM)) * 0.01,
                          rng.standard_normal((14, DIM)) * 0.01)
            r = subprocess.run([sys.executable, TOOL, "--capture", cap, "--manifest", mpath, "--out", os.path.join(d, "x.npz"),
                                "--layers", "20-20"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
