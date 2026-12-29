#!/usr/bin/env python3
"""Checks an update file (deploy/ablit/derisked-v2.npz) against the published model it was read from:

  check_update.py UPDATE.npz --stock REPO@REV --edited REPO@REV [--layers 14,20-22]

It reads `attn.wo_b` of both models from the Hub (about 84 MB a layer), rounds stock + q z^T to FP8 and compares every byte.
Exit 0: all equal. The rounding is the publisher's (fp8_codec.py, MIT, Copyright (c) 2026 Blackfrost AI).
"""
import argparse
import sys

import numpy as np

import make_ablit as M

T = M.E4M3.astype(np.float32)
CODES = np.flatnonzero(np.isfinite(T)).astype(np.uint8)
CODES = CODES[np.argsort(T[CODES], kind="stable")]
VALUES = T[CODES]


def wo_b(src, L):
    w, shape, _ = M.tensor(src, f"layers.{L}.attn.wo_b.weight")
    s, blocks, _ = M.tensor(src, f"layers.{L}.attn.wo_b.scale")
    if shape != [M.DIM, M.WO_B_COLS] or blocks != [M.DIM // 32, M.WO_B_COLS // 32]:
        sys.exit(f"layer {L}: unexpected shapes {shape} {blocks}")
    return w.reshape(shape), s.reshape(blocks)


def rounded(w, s, q, z):
    """FP8 bytes and scales of the 32 rows w (one row of blocks, scales s) plus q z^T."""
    v = ((T[w] * np.repeat(M.E8M0[s].astype(np.float32), 32)).astype(np.float64) + np.outer(q, z)).astype(np.float32)
    top = np.abs(v).reshape(32, -1, 32).max(axis=(0, 2)).astype(np.float64)
    need = np.where(top > 0, np.ceil(np.log2(np.where(top > 0, top, 1) / 448.0)) + 127, 0).astype(np.int64)
    s2 = np.maximum(s, need).astype(np.uint8)
    x = v / np.repeat(M.E8M0[s2].astype(np.float32), 32)
    at = np.searchsorted(VALUES, x, side="left")
    lo, hi = np.clip(at - 1, 0, len(VALUES) - 1), np.clip(at, 0, len(VALUES) - 1)
    dl, dh = np.abs(x - VALUES[lo]), np.abs(x - VALUES[hi])
    return np.where(np.abs(x - T[w]) == np.minimum(dl, dh), w, CODES[np.where(dh < dl, hi, lo)]), s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("update")
    ap.add_argument("--stock", required=True)
    ap.add_argument("--edited", required=True)
    ap.add_argument("--layers")
    a = ap.parse_args()
    f = np.load(a.update, allow_pickle=False)
    have = f["layers"].tolist()
    want = [L for part in a.layers.split(",") for L in M.parse_layers(part)] if a.layers else have
    if not set(want) <= set(have):
        sys.exit(f"--layers: the file has {have}")
    stock, edited, bad = M.Hub(a.stock), M.Hub(a.edited), 0
    for L in want:
        i = have.index(L)
        (w, s), (w1, s1) = wo_b(stock, L), wo_b(edited, L)
        nw = ns = 0
        for b in range(s.shape[0]):
            r = slice(32 * b, 32 * b + 32)
            w2, s2 = rounded(w[r], s[b], f["wo_b_output_direction"][i][r], f["wo_b_input_vector"][i])
            nw, ns = nw + int((w2 != w1[r]).sum()), ns + int((s2 != s1[b]).sum())
        bad += nw + ns
        print(f"layer {L}: {nw} of {w.size} weight bytes and {ns} of {s.size} scale bytes differ (the edit changed {(w != w1).mean():.1%} of them)", flush=True)
    print("all equal" if not bad else f"{bad} bytes differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
