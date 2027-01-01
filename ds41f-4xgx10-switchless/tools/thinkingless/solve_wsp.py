#!/usr/bin/env python3
"""Solve a rank-1 steering ("thinkingless") vector per layer from captured activations (docs/thinkingless.md).

  solve_wsp.py --capture DIR --manifest manifest.json --out thinkingless.npz [--layers 20-31] [--scale 1.5]

The capture is the engine's DSGB10_STEER_CAPTURE dump (DSGBCAP1 files, one per layer, prefill chunk, pass and rank): the normed
FFN input h in the quantised form the MoE reads (e4m3 codes and a ue8m0 scale per 32) and the layer's FFN output sum (bf16) of
that rank's rows. The manifest (build_manifest.py) gives each trace's length and where its prompt, early / mid / late reasoning,
closing tokens and answer rows lie. Traces are driven one at a time, each from position 0, so capture writes sort by sequence
into chunks and chunks starting at position 0 begin a trace.

Per layer, over the rows of all traces (even positions train, odd validate):
  Sigma0  the silent-set covariance of h over buckets 0, 1 and 5 (prompt, early reasoning, answer)
  d_mu    mean(h over late) - mean(h over early)
  d_r     mean(out over close) - mean(out over early), the direction the FFN output moves as the reply closes
and k = unit((Sigma0 + lambda I)^-1 d_mu) oriented so k . mean(h over late) > 0, with lambda chosen by the held-out selectivity
(0.5 * mean_late + 0.5 * mean_close) / rms_silent, and q = unit(d_r). The natural per-layer scale is
alpha_L = scale * |d_r| / max(mean_close, mean_late, 1e-4), in the units of one layer's FFN output `sub` (default
`--scale 1.5`: the wsp reference's fast operating point; keep it in the 0.5-1.5 safe range, past ~2.5 late reasoning can
collapse, and in long agentic tool loops it shows as closure fixation and malformed DSML tool calls). The npz holds q as ffn_output_direction, k as ffn_input_direction and alpha_L as
scales: make_ablit.py --steer writes the DSGB10AB v2 file (flags 17), and the engine applies y' = y + alpha_L q (k^T h) to the FFN
output of requests that name the variant.

It prints per-layer diagnostics: val_sel / val_cls (out-of-sample selectivity on late / closing rows over silent RMS), cos_ans
(alignment of q with the answer's FFN-output shift; keep layers with |cos_ans| < 0.10), the ridge chosen, |d_r| and alpha_L.
"""
import argparse
import glob
import json
import os
import re
import struct
import sys

import numpy as np

DIM = 5120
MAGIC = b"DSGBCAP1"
NAME = re.compile(r"c(\d+)\.L(\d+)\.r(\d+)\.bin$")
BUCKETS = ("prompt", "early", "mid", "late", "close", "answer")


def e4m3_table():
    t = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if b >> 7 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0:
            t[b] = s * m / 8.0 * 2.0 ** -6
        elif e == 15 and m == 7:
            t[b] = np.nan
        else:
            t[b] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3 = e4m3_table()


def read_header(path):
    with open(path, "rb") as f:
        data = f.read(32)
    if data[:8] != MAGIC:
        sys.exit(f"{path}: not a steering capture file (magic)")
    layer, rank, pos0, n, dim, _ = struct.unpack("<6i", data[8:32])
    if dim != DIM or n < 0 or pos0 < 0 or layer < 0:
        sys.exit(f"{path}: bad header (layer {layer}, rank {rank}, pos0 {pos0}, n {n}, dim {dim})")
    return layer, rank, pos0, n


def read_rows(path):
    layer, rank, pos0, n = read_header(path)
    with open(path, "rb") as f:
        data = f.read()
    q1 = 32 + n * DIM
    s1 = q1 + n * (DIM // 32)
    o1 = s1 + n * DIM * 2
    if o1 != len(data):
        sys.exit(f"{path}: {len(data)} bytes, expected {o1}")
    if n == 0:
        return layer, pos0, np.zeros((0, DIM)), np.zeros((0, DIM), dtype=np.float64)
    hq = np.frombuffer(data, dtype=np.uint8, count=n * DIM, offset=32).reshape(n, DIM)
    hs = np.frombuffer(data, dtype=np.uint8, count=n * (DIM // 32), offset=q1).reshape(n, DIM // 32)
    h = (E4M3[hq].reshape(n, DIM // 32, 32) * (2.0 ** (hs.astype(np.float64) - 127.0))[:, :, None]).reshape(n, DIM)
    out = np.frombuffer(data, dtype="<u2", count=n * DIM, offset=s1).reshape(n, DIM).astype(np.uint32) << 16
    return layer, pos0, h, out.view(np.float32).astype(np.float64)


def chunk_files(files):
    """Split capture files into prefill chunks: per rank, in write order, a new chunk starts where the layer drops back (a
    single pass writes layers ascending; a chunk run as two passes writes each layer of both passes in turn, still ascending).
    Returns a list of chunks, each a list of file paths (all ranks and layers of that chunk)."""
    by_rank = {}
    for seq, layer, rank, path in files:
        by_rank.setdefault(rank, []).append((seq, layer, path))
    chunks_by_rank = {}
    for rank, items in by_rank.items():
        items.sort()
        chunks, cur = [], []
        for it in items:
            if cur and it[1] < cur[-1][1]:
                chunks.append(cur)
                cur = []
            cur.append(it)
        if cur:
            chunks.append(cur)
        chunks_by_rank[rank] = chunks
    counts = {len(v) for v in chunks_by_rank.values()}
    if len(counts) != 1:
        sys.exit(f"the ranks wrote different numbers of chunks ({ {r: len(v) for r, v in chunks_by_rank.items()} }); "
                 "every rank must write every chunk's layers (run the capture on a build with the bit-4 steering support)")
    n = counts.pop()
    return [[path for r in chunks_by_rank for (_, _, path) in chunks_by_rank[r][c]] for c in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="20-31")
    ap.add_argument("--scale", type=float, default=1.5, help="global multiplier on |d_r| / denom per layer (0.5-1.5 safe range; 1.5 fast)")
    ap.add_argument("--alpha-mode", choices=["natural", "unit"], default="natural")
    ap.add_argument("--ridge", default="0.003,0.01,0.03,0.1,0.3", help="candidate ridges, in units of mean(Sigma0)'s diagonal")
    a = ap.parse_args()
    lo, _, hi = a.layers.partition("-")
    layers = list(range(int(lo), int(hi or lo) + 1))
    with open(a.manifest) as f:
        traces = json.load(f)["traces"]

    files = []
    for path in glob.glob(os.path.join(a.capture, "*.bin")):
        m = NAME.search(os.path.basename(path))
        if not m:
            continue
        layer, _, _, _ = read_header(path)
        files.append((int(m.group(1)), layer, int(m.group(3)), path))
    if not files:
        sys.exit(f"{a.capture}: no capture files")

    # chunks -> traces: a chunk whose first row is position 0 starts a trace
    chunks = chunk_files(files)
    chunk_trace, t = [], -1
    for c, paths in enumerate(chunks):
        pos0 = min(read_header(p)[2] for p in paths)
        if pos0 == 0:
            t += 1
        elif t < 0:
            sys.exit("the first captured chunk does not start at position 0")
        if t >= len(traces):
            sys.exit(f"chunk {c}: more captured traces than the manifest's {len(traces)}")
        chunk_trace.append(t)
    if t + 1 != len(traces):
        sys.exit(f"the capture holds {t + 1} traces, the manifest {len(traces)}")
    file_trace = {p: chunk_trace[c] for c, paths in enumerate(chunks) for p in paths}

    n_sel = len(layers)
    Q = np.zeros((n_sel, DIM), dtype=np.float64)
    K = np.zeros((n_sel, DIM), dtype=np.float64)
    A = np.zeros(n_sel, dtype=np.float64)
    print(f"{'L':>3} {'rows':>7} {'val_sel':>8} {'val_cls':>8} {'m_late':>8} {'m_cls':>8} {'m_sil':>8} {'cos_ans':>8} {'ridge':>7} {'v_norm':>7} {'alpha':>8}")
    for li, L in enumerate(layers):
        cov_tr = np.zeros((DIM, DIM), dtype=np.float64)
        cov_va = np.zeros((DIM, DIM), dtype=np.float64)
        sum_h, sum_o, cnt = {}, {}, {}
        rows = 0
        for seq, layer, rank, path in sorted(files):
            if layer != L:
                continue
            t = file_trace[path]
            tr = traces[t]
            _, pos0, h, out = read_rows(path)
            if h.shape[0] == 0:
                continue
            pos = pos0 + np.arange(h.shape[0])
            if pos[-1] >= tr["n"]:
                sys.exit(f"{path}: positions {pos[0]}..{pos[-1]} outside trace {t} ({tr['n']} rows)")
            inb = {b: (tr["buckets"][b][0] <= pos) & (pos < tr["buckets"][b][1]) for b in BUCKETS}
            rows += h.shape[0]
            for split, mask in (("train", (pos % 2) == 0), ("val", (pos % 2) == 1)):
                for b in BUCKETS:
                    m = mask & inb[b]
                    if not m.any():
                        continue
                    key = (b, split)
                    cnt[key] = cnt.get(key, 0) + int(m.sum())
                    sum_h[key] = sum_h.get(key, np.zeros(DIM)) + h[m].sum(axis=0)
                    sum_o[key] = sum_o.get(key, np.zeros(DIM)) + out[m].sum(axis=0)
                silent = mask & (inb["prompt"] | inb["early"] | inb["answer"])
                if silent.any():
                    x = h[silent].astype(np.float32)
                    (cov_tr if split == "train" else cov_va).__iadd__(np.dot(x.T, x).astype(np.float64))

        def mean(d, b, split):
            k = (b, split)
            if k not in cnt or cnt[k] == 0:
                sys.exit(f"layer {L}: bucket {b} has no {split} rows")
            return d[k] / cnt[k]

        n_silent = sum(cnt.get((b, "train"), 0) for b in ("prompt", "early", "answer"))
        n_silent_val = sum(cnt.get((b, "val"), 0) for b in ("prompt", "early", "answer"))
        if n_silent == 0 or n_silent_val == 0 or float(np.trace(cov_tr)) == 0.0:
            sys.exit(f"layer {L}: no silent rows")
        S0 = 0.5 * (cov_tr + cov_tr.T) / n_silent
        Sv = 0.5 * (cov_va + cov_va.T) / n_silent_val
        tr_mean = max(float(np.trace(S0)) / DIM, 1e-12)
        mu_late_tr, mu_early_tr = mean(sum_h, "late", "train"), mean(sum_h, "early", "train")
        mu_late_va, mu_close_va = mean(sum_h, "late", "val"), mean(sum_h, "close", "val")
        d_mu = mu_late_tr - mu_early_tr
        d_r = mean(sum_o, "close", "train") - mean(sum_o, "early", "train")
        d_ans = mean(sum_o, "answer", "train") - mean(sum_o, "early", "train")
        best = None
        for gamma in [float(x) for x in a.ridge.split(",")]:
            mat = S0.copy()
            mat.flat[:: DIM + 1] += gamma * tr_mean
            try:
                k = np.linalg.solve(mat, d_mu)
            except np.linalg.LinAlgError:
                continue
            nk = float(np.linalg.norm(k))
            if not np.isfinite(nk) or nk <= 1e-12:
                continue
            k /= nk
            if float(k @ mu_late_tr) < 0.0:
                k = -k
            rms_sil = float(np.sqrt(max(float(k @ Sv @ k), 1e-12)))
            m_late = float(k @ mu_late_va)
            m_cls = float(k @ mu_close_va)
            val_sel = m_late / rms_sil
            val_cls = m_cls / rms_sil
            score = 0.5 * val_sel + 0.5 * val_cls
            if best is None or score > best[0]:
                best = (score, val_sel, val_cls, m_late, m_cls, rms_sil, gamma, k)
        if best is None:
            sys.exit(f"layer {L}: no finite ridge solution")
        _, val_sel, val_cls, m_late, m_cls, rms_sil, gamma, k = best
        v_norm = float(np.linalg.norm(d_r))
        q = d_r / max(v_norm, 1e-30)
        cos_ans = float(np.dot(q, d_ans) / max(float(np.linalg.norm(d_ans)), 1e-30))
        denom = max(m_cls, m_late, 1e-4)
        alpha = a.scale * (v_norm / denom) if a.alpha_mode == "natural" else a.scale
        K[li], Q[li], A[li] = k, q, alpha
        print(f"{L:3d} {rows:7d} {val_sel:8.3f} {val_cls:8.3f} {m_late:8.4f} {m_cls:8.4f} {rms_sil:8.4f} {cos_ans:8.3f} {gamma:7.4f} {v_norm:7.2f} {alpha:8.3f}")
    np.savez(a.out, layers=np.array(layers, dtype=np.int64), ffn_output_direction=Q.astype(np.float32),
             ffn_input_direction=K.astype(np.float32), scales=A.astype(np.float32))
    print(f"wrote {a.out}: {n_sel} layers; build the file with tools/ablit/make_ablit.py --steer {a.out} --out thinkingless.bin")


if __name__ == "__main__":
    main()
