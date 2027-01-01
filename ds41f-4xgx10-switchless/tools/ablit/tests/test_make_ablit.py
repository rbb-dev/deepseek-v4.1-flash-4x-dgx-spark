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
        assert flags & ~31 == 0
        if flags & 8:
            assert flags == 9
        if flags & 16:
            assert flags == 17
    per_layer_q = version == 2 and flags & 1
    has_r = version == 2 and flags & 2
    ffn_all = version == 2 and flags & 4
    pos = 64

    def take(count):
        nonlocal pos
        a = np.frombuffer(data, dtype="<f4", count=count, offset=pos)
        pos += 4 * count
        return a

    q = take((layers if per_layer_q else 1) * dim * k).reshape(-1, dim, k)
    sc = take(layers * 2).reshape(layers, 2)
    g = None if ffn_all or flags & 24 else take(layers * inter * k).reshape(layers, inter, k)
    r = take(layers * dim).reshape(layers, dim) if has_r else None
    z = take(layers * (8192 if flags & 8 else dim) * k).reshape(layers, 8192 if flags & 8 else dim, k) if flags & 24 else None
    assert pos == len(data), "trailing bytes"
    return dict(version=version, k=k, flags=flags, sha=data[32:64], q=q, sc=sc, g=g, r=r, z=z)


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


class DirectionFile(unittest.TestCase):
    """--direction: one residual direction on every writer of the chosen layers, a version 2 file with bit 2 (no G, no R)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.r = np.random.default_rng(5).standard_normal(5120).astype(np.float32) * 7.0  # not a unit vector
        self.path = os.path.join(self.tmp.name, "direction_r.npy")
        np.save(self.path, self.r)

    def run_tool(self, *args):
        return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)

    def test_a_bit2_file_reads_back_field_by_field(self):
        out = os.path.join(self.tmp.name, "lessthink.bin")
        p = self.run_tool("--direction", self.path, "--alpha", "0.7", "--layers", "10-29", "--out", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        f = read_like_ablit_cu(out)
        self.assertEqual((f["version"], f["k"], f["flags"]), (2, 1, 4))
        self.assertEqual(f["sha"], hashlib.sha256(open(self.path, "rb").read()).digest())
        self.assertEqual(os.path.getsize(out), 64 + 4 * (5120 + 80), "Q and the scales only: no G, no R")
        self.assertIsNone(f["g"])
        self.assertIsNone(f["r"])
        np.testing.assert_array_equal(f["q"][0, :, 0], M.unit_direction(self.r))
        for L in range(40):
            np.testing.assert_array_equal(f["sc"][L], np.float32([0.7, 0.7]) if 10 <= L <= 29 else np.float32([0.0, 0.0]), err_msg=str(L))

    def test_the_file_applied_as_the_engine_does_equals_editing_every_writer(self):
        # the engine applies y' = y - s d (d^T y) with the file's Q and scales to a writer's output; that must equal the published
        # edit W' = W - r^ r^T W (r^ = r / |r|, worked out here in float64 from the raw direction) for alpha 1
        out = os.path.join(self.tmp.name, "lessthink.bin")
        p = self.run_tool("--direction", self.path, "--alpha", "1.0", "--layers", "0-39", "--out", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        f = read_like_ablit_cu(out)
        d, s = f["q"][0, :, 0].astype(np.float64), float(f["sc"][20, 1])
        r = self.r.astype(np.float64) / np.linalg.norm(self.r.astype(np.float64))
        rng = np.random.default_rng(9)
        for W in (rng.standard_normal((5120, 64)), rng.standard_normal((5120, 24))):
            x = rng.standard_normal((W.shape[1], 3))
            y = W @ x
            np.testing.assert_allclose(y - s * np.outer(d, d @ y), (W - np.outer(r, r @ W)) @ x, rtol=1e-5, atol=1e-5)

    def refused(self, args, says):
        out = os.path.join(self.tmp.name, "x.bin")
        if os.path.exists(out):
            os.remove(out)
        p = self.run_tool(*args, "--out", out)
        self.assertNotEqual(p.returncode, 0, args)
        self.assertIn(says, p.stderr + p.stdout, args)
        self.assertFalse(os.path.exists(out), f"{args}: a refused run wrote a file")

    def test_bad_input_is_refused(self):
        bad = os.path.join(self.tmp.name, "bad.npy")
        for arr, says in ((np.zeros(5120, dtype=np.float32), "not one finite non-zero vector"), (np.ones(100, dtype=np.float32), "has shape"),
                          (np.full(5120, np.nan, dtype=np.float32), "not one finite non-zero vector")):
            np.save(bad, arr)
            self.refused(("--direction", bad, "--alpha", "1.0", "--layers", "0-39"), says)
        for alpha in ("0", "-1", "nan", "inf"):
            self.refused(("--direction", self.path, "--alpha", alpha, "--layers", "0-39"), "--alpha: a positive number")
        for alpha in ("1e39", "1e-50"):
            self.refused(("--direction", self.path, "--alpha", alpha, "--layers", "0-39"), "outside the file's float32 scales")
        self.refused(("--direction", self.path, "--layers", "0-39"), "needs --alpha and --layers")
        self.refused(("--direction", self.path, "--alpha", "1.0"), "needs --alpha and --layers")
        self.refused(("--direction", self.path, "--alpha", "1.0", "--layers", "0-40"), "--layers 0-40")
        self.refused(("--direction", self.path, "--alpha", "1.0", "--layers", "0-39", "--hf", "x@y"), "reads no checkpoint")
        other = os.path.join(self.tmp.name, "d.txt")
        open(other, "w").write("x")
        self.refused(("--direction", other, "--alpha", "1.0", "--layers", "0-39"), ".npy, .npz or .safetensors only")

    def test_edit_and_bank_still_need_a_checkpoint(self):
        self.refused(("--edit", "e.npz"), "need --ckpt or --hf")
        self.refused(("--bank", "b.npz", "--alpha", "4.0", "--layers", "14-39", "--norm-restore", "row"), "need --ckpt or --hf")


class UpdateFile(unittest.TestCase):
    """--update: one output direction and one input vector of wo_b per layer, a version 2 file with bits 0 and 3."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        rng = np.random.default_rng(3)
        self.good = dict(layers=np.array([14, 30, 15]), wo_b_output_direction=rng.standard_normal((3, 5120)), wo_b_input_vector=rng.standard_normal((3, 8192)))
        self.out = os.path.join(self.tmp.name, "out.bin")

    def run_tool(self, arrays, *more):
        path = os.path.join(self.tmp.name, "up.npz")
        np.savez(path, **arrays)
        return path, subprocess.run([sys.executable, TOOL, "--update", path, "--out", self.out, *more], capture_output=True, text=True)

    def test_it_reads_back_and_applied_as_the_engine_does_is_the_edited_weight(self):
        path, p = self.run_tool(self.good)
        self.assertEqual(p.returncode, 0, p.stderr)
        f = read_like_ablit_cu(self.out)
        self.assertEqual((f["version"], f["k"], f["flags"]), (2, 1, 9))
        self.assertEqual(f["sha"], hashlib.sha256(open(path, "rb").read()).digest())
        rng = np.random.default_rng(4)
        for L in range(40):
            if L not in (14, 15, 30):
                self.assertFalse(f["q"][L].any() or f["z"][L].any() or f["sc"][L].any(), L)
                continue
            i = self.good["layers"].tolist().index(L)
            q, z = self.good["wo_b_output_direction"][i], self.good["wo_b_input_vector"][i]
            W, x = rng.standard_normal((5120, 8192)), rng.standard_normal(8192)
            s, Q, Z = float(f["sc"][L, 0]), f["q"][L, :, 0].astype(np.float64), f["z"][L, :, 0].astype(np.float64)
            self.assertEqual(f["sc"][L, 1], 0.0)
            np.testing.assert_allclose(W @ x - s * Q * (Z @ x), (W + np.outer(q, z)) @ x, rtol=1e-5, atol=1e-3)

    def test_bad_input_is_refused(self):
        g = self.good
        nan, zero = g["wo_b_input_vector"].copy(), g["wo_b_output_direction"].copy()
        nan[1, 7], zero[2] = np.nan, 0.0
        for change, says in ((dict(layers=np.array([14, 14, 15])), "different numbers"), (dict(layers=np.array([14, 40, 15])), "different numbers"),
                             (dict(layers=np.array([14.0, 30.0, 15.0])), "different numbers"), (dict(layers=np.array([14, 30])), "expected"),
                             (dict(wo_b_input_vector=nan), "not finite"), (dict(wo_b_output_direction=zero), "is zero"), (dict(more=np.ones(1)), "arrays")):
            _, p = self.run_tool({**g, **change})
            self.assertNotEqual(p.returncode, 0, says)
            self.assertIn(says, p.stderr + p.stdout)
            self.assertFalse(os.path.exists(self.out))
        for more in (("--alpha", "1"), ("--ckpt", "x"), ("--layers", "1-2")):
            self.assertIn("--update reads no checkpoint", self.run_tool(g, *more)[1].stderr)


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



class SteerFiles(unittest.TestCase):
    def write_npz(self, path, layers, q, z, scales=None):
        arrays = {"layers": np.asarray(layers, dtype=np.int64),
                  "ffn_output_direction": np.asarray(q, dtype=np.float32),
                  "ffn_input_direction": np.asarray(z, dtype=np.float32)}
        if scales is not None:
            arrays["scales"] = np.asarray(scales, dtype=np.float32)
        np.savez(path, **arrays)

    def run_tool(self, *args):
        return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)

    def test_a_steer_file_reads_back_field_by_field(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "steer.npz")
            out = os.path.join(d, "steer.bin")
            rng = np.random.default_rng(11)
            layers = [20, 22, 31]
            q = rng.standard_normal((3, 5120)).astype(np.float32)
            z = rng.standard_normal((3, 5120)).astype(np.float32)
            self.write_npz(src, layers, q, z, [1.0, 0.5, 2.0])
            r = self.run_tool("--steer", src, "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            f = read_like_ablit_cu(out)
            self.assertEqual((f["version"], f["flags"], f["k"]), (2, 17, 1))
            self.assertIsNone(f["g"])
            self.assertIsNone(f["r"])
            self.assertEqual(f["sha"], hashlib.sha256(open(src, "rb").read()).digest())
            np.testing.assert_array_equal(f["q"][20, :, 0], q[0])
            np.testing.assert_array_equal(f["q"][22, :, 0], q[1])
            np.testing.assert_array_equal(f["q"][31, :, 0], q[2])
            np.testing.assert_array_equal(f["z"][20, :, 0], z[0])
            np.testing.assert_array_equal(f["z"][31, :, 0], z[2])
            np.testing.assert_array_equal(f["sc"][:, 0], np.zeros(40))
            # the engine applies y - s Q (S^T h): scales hold -alpha on the edited layers
            np.testing.assert_array_equal(f["sc"][layers, 1], -np.array([1.0, 0.5, 2.0], dtype=np.float32))
            other = [i for i in range(40) if i not in layers]
            self.assertTrue((f["sc"][other] == 0).all() and (f["q"][other] == 0).all() and (f["z"][other] == 0).all())

    def test_scales_default_to_one_and_bad_input_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "steer.npz")
            out = os.path.join(d, "steer.bin")
            rng = np.random.default_rng(12)
            q = rng.standard_normal((2, 5120)).astype(np.float32)
            z = rng.standard_normal((2, 5120)).astype(np.float32)
            self.write_npz(src, [21, 23], q, z)
            r = self.run_tool("--steer", src, "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            f = read_like_ablit_cu(out)
            np.testing.assert_array_equal(f["sc"][[21, 23], 1], -np.ones(2))
            # a repeated layer, a wrong shape and an unknown array are refused
            for bad, says in (
                (dict(layers=[5, 5], ffn_output_direction=q, ffn_input_direction=z), "layers must be different"),
                (dict(layers=[5, 6], ffn_output_direction=q, ffn_input_direction=z[:, :4000]), "expected"),
                (dict(layers=[5], ffn_output_direction=q[:1], ffn_input_direction=z[:1], scales=[0.0]), "scale is zero"),
            ):
                np.savez(src, **{k: np.asarray(v) for k, v in bad.items()})
                r = self.run_tool("--steer", src, "--out", out + ".bad")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(says, r.stderr)
            # --steer refuses a checkpoint or --layers
            self.write_npz(src, [21], q[:1], z[:1])
            self.assertNotEqual(self.run_tool("--steer", src, "--layers", "0-3", "--out", out).returncode, 0)



if __name__ == "__main__":
    unittest.main()
