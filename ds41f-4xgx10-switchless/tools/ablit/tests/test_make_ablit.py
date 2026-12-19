"""Tests for make_ablit.py's direction-bank mode (version 2 files) and its source checks.

Run from anywhere:  python3 -m unittest discover -s tools/ablit/tests

dwm.py beside this file is Blackfrost's own projection code, vendored unchanged (see NOTICE-blackfrost).
The network test (v1 file from the Hub) runs only with ABLIT_NET_TESTS=1.
"""
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import dwm  # noqa: E402
import make_ablit as M  # noqa: E402

TOOL = os.path.join(os.path.dirname(HERE), "make_ablit.py")


class RuntimeFormMatchesPublishedProjection(unittest.TestCase):
    def test_runtime_form_equals_edited_weight(self):
        rng = np.random.default_rng(7)
        for rows, cols, alpha in ((48, 80, 4.0), (64, 33, 1.5), (16, 16, 4.0)):
            W = rng.standard_normal((rows, cols)).astype(np.float32)
            v = rng.standard_normal(rows).astype(np.float32) * 3.0  # not a unit vector: both sides normalise
            x = rng.standard_normal((cols, 5)).astype(np.float32)
            published = dwm.project_residual_write(W, v, alpha, norm_restore=True, norm_restore_mode="row")
            d = M.unit_direction(v)
            r = M.project_row_scale(W, d, alpha)
            y = W @ x
            runtime = r[:, None] * (y - np.float32(alpha) * d[:, None] * (d @ y)[None, :])
            np.testing.assert_allclose(runtime, published @ x, rtol=2e-4, atol=2e-4)
            self.assertEqual(r.dtype, np.float32)

    def test_edited_rows_have_the_original_norms(self):
        rng = np.random.default_rng(3)
        W = rng.standard_normal((40, 50)).astype(np.float32)
        d = M.unit_direction(rng.standard_normal(40))
        r = M.project_row_scale(W, d, 4.0)
        edited = (W - np.float32(4.0) * d[:, None] * (d @ W)[None, :]) * r[:, None]
        np.testing.assert_allclose(np.linalg.norm(edited, axis=1), np.linalg.norm(W, axis=1), rtol=1e-5)


def read_like_ablit_cu(path, layers=40, dim=5120, inter=2304, kmax=4):
    """The checks and reads of ablit.cu's load(), in the same order."""
    data = open(path, "rb").read()
    assert data[:8] == b"DSGB10AB"
    version, nl, d, it, k, flags = struct.unpack("<6I", data[8:32])
    assert version in (1, 2) and (nl, d, it) == (layers, dim, inter) and 1 <= k <= kmax
    if version == 1:
        assert flags == 0
    else:
        assert flags & ~3 == 0
    per_layer_q = version == 2 and flags & 1
    has_r = version == 2 and flags & 2
    pos = 64

    def take(count):
        nonlocal pos
        a = np.frombuffer(data, dtype="<f4", count=count, offset=pos)
        pos += 4 * count
        return a

    q = take((layers if per_layer_q else 1) * dim * k).reshape(-1, dim, k)
    sc = take(layers * 2).reshape(layers, 2)
    g = take(layers * inter * k).reshape(layers, inter, k)
    r = take(layers * dim).reshape(layers, dim) if has_r else None
    assert pos == len(data), "trailing bytes"
    return dict(version=version, k=k, flags=flags, sha=data[32:64], q=q, sc=sc, g=g, r=r)


class SameBytesOnAnyMachine(unittest.TestCase):
    def test_the_row_factors_do_not_depend_on_the_blas_threads(self):
        # the built file's sha256 is pinned in deploy/ablit.conf, so the factors must not follow a BLAS call's order of additions
        code = ("import hashlib, sys, numpy as np; sys.path.insert(0, %r); import make_ablit as M; rng = np.random.default_rng(5);"
                "W = rng.standard_normal((5120, 700)).astype(np.float32); d = M.unit_direction(rng.standard_normal(5120));"
                "print(hashlib.sha256(M.project_row_scale(W, d, 4.0).tobytes() + d.tobytes()).hexdigest())") % os.path.dirname(HERE)
        seen = set()
        for threads in ("1", "3", "8"):
            env = dict(os.environ, OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
            seen.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
        self.assertEqual(len(seen), 1, seen)


class FileLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rng = np.random.default_rng(11)
        self.bank = self.rng.standard_normal((40, 5120)).astype(np.float32)
        self.bank_path = os.path.join(self.tmp.name, "bank.npz")
        np.savez(self.bank_path, **{M.BANK_KEY: self.bank, "valid_mask__boundary__ffn_input": np.ones(40, dtype=bool)})
        self.W = {L: self.rng.standard_normal((5120, 24)).astype(np.float32) for L in (14, 15, 16)}
        self._orig = M.wo_b_dequant
        M.wo_b_dequant = lambda src, L: self.W[L]
        self.addCleanup(setattr, M, "wo_b_dequant", self._orig)
        self._local = M.Local
        M.Local = lambda root: object()
        self.addCleanup(setattr, M, "Local", self._local)

    def run_bank(self, layers="14-16", alpha=4.0, bank_path=None):
        out = os.path.join(self.tmp.name, "out.bin")
        a = type("A", (), dict(bank=bank_path or self.bank_path, alpha=alpha, layers=layers, norm_restore="row",
                               bank_key=M.BANK_KEY, ckpt="x", hf=None, out=out))()
        M.main_bank(a, object())
        return out

    def test_v2_file_reads_back_field_by_field(self):
        out = self.run_bank()
        f = read_like_ablit_cu(out)
        self.assertEqual((f["version"], f["k"], f["flags"]), (2, 1, 3))
        self.assertEqual(f["sha"], hashlib.sha256(open(self.bank_path, "rb").read()).digest())
        self.assertEqual(f["q"].shape, (40, 5120, 1))
        self.assertEqual(os.path.getsize(out), 64 + 4 * (40 * 5120 + 80 + 40 * 2304 + 40 * 5120))
        for L in range(40):
            edited = L in (14, 15, 16)
            self.assertEqual(f["sc"][L].tolist(), [4.0, 0.0] if edited else [0.0, 0.0])
            self.assertEqual(bool(f["q"][L].any()), edited)
            self.assertEqual(bool(f["r"][L].any()), edited)
        d = M.unit_direction(self.bank[15])
        np.testing.assert_array_equal(f["q"][15, :, 0], d)
        np.testing.assert_allclose(np.linalg.norm(f["q"][15, :, 0].astype(np.float64)), 1.0, atol=1e-6)
        np.testing.assert_array_equal(f["r"][15], M.project_row_scale(self.W[15], d, 4.0))
        self.assertFalse(f["g"].any())

    def test_a_layer_the_bank_marks_invalid_is_refused(self):
        path = os.path.join(self.tmp.name, "bad.npz")
        mask = np.ones(40, dtype=bool)
        mask[15] = False
        np.savez(path, **{M.BANK_KEY: self.bank, "valid_mask__boundary__ffn_input": mask})
        with self.assertRaises(SystemExit):
            self.run_bank(bank_path=path)

    def test_layers_are_checked(self):
        for spec in ("14-40", "20-10", "-3"):
            with self.assertRaises(SystemExit):
                M.parse_layers(spec)
        self.assertEqual(M.parse_layers("14-39"), list(range(14, 40)))


class SourceFormats(unittest.TestCase):
    def test_pickled_npz_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "x.npz")
            np.savez(p, a=np.array([{"x": 1}], dtype=object))  # stored as a pickle
            with self.assertRaises(ValueError):
                M.load_arrays(p)

    def test_other_formats_are_refused(self):
        for name in ("x.pt", "x.pkl", "x.bin", "x.npy"):
            with self.assertRaises(SystemExit):
                M.load_arrays(name)

    def test_safetensors_is_read(self):
        import json
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "x.safetensors")
            a = np.arange(6, dtype=np.float32).reshape(2, 3)
            head = json.dumps({"a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}).encode()
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(head)) + head + a.tobytes())
            np.testing.assert_array_equal(M.load_arrays(p)["a"], a)

    def test_edit_mode_refuses_a_non_npz_edit(self):
        r = subprocess.run([sys.executable, TOOL, "--edit", "x.pkl", "--ckpt", "/nonexistent", "--out", "/dev/null"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("only .npz", r.stderr)


@unittest.skipUnless(os.environ.get("ABLIT_NET_TESTS") == "1", "set ABLIT_NET_TESTS=1 and ABLIT_EDIT=path to the edit")
class V1FromTheHub(unittest.TestCase):
    def test_v1_file_for_the_published_edit(self):
        with tempfile.TemporaryDirectory() as t:
            out = os.path.join(t, "ablit.bin")
            subprocess.run([sys.executable, TOOL, "--edit", os.environ["ABLIT_EDIT"], "--hf",
                            "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522", "--out", out],
                           check=True, capture_output=True)
            self.assertEqual(hashlib.sha256(open(out, "rb").read()).hexdigest(),
                             "79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361")


if __name__ == "__main__":
    unittest.main()
