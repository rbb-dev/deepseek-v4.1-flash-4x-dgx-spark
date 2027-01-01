#!/usr/bin/env python3
"""The runtime abliteration file (--ablit) from a published low-rank edit (mrfakename's abliteration-edit.npz) and the checkpoint.

  make_ablit.py --edit abliteration-edit.npz --ckpt DIR --out ablit.bin
  make_ablit.py --edit abliteration-edit.npz --hf deepseek-ai/DeepSeek-V4.1-Flash-1017@REV --out ablit.bin

File, little-endian: 64-byte header (magic DSGB10AB, u32 version 1, layers 40, dim 5120, inter 2304, k, 0, the edit's sha256),
Q f32 [dim][k], scales f32 [layers][2], G f32 [layers][inter][k] with G = W2^T Q from the FP8 W2 and its scales.

A direction bank (one unit direction per layer) makes a version 2 file instead:

  make_ablit.py --bank bank.npz --alpha 4.0 --layers 14-39 --norm-restore row --hf REPO@REV --out derisked.bin

Header: version 2, k 1, flags 3 (per-layer Q and per-row scale R), the bank's sha256. Q f32 [layers][dim][1] (the normalised
direction of each edited layer, zero elsewhere), scales f32 [layers][2] (alpha, 0 on the edited layers, zero elsewhere),
G f32 [layers][inter][1] (all zero: no shared-expert edit), R f32 [layers][dim]. For each edited layer L, with W the
dequantised FP8 `attn.wo_b` [dim][8192] and d the direction, the published method edits W to W - alpha d (d^T W) and restores
every row's norm; the engine applies y' = R * (y - alpha d (d^T y)) to wo_b's output, which is the same map, with
R[i] = ||W[i]|| / ||W_edited[i]||.

One residual-stream direction applied to every writer of the chosen layers (the form of SEAL's overthinking direction,
W' = W - r r^T W on wo_b and every expert's w2) makes a version 2 file with bit 2, and needs no checkpoint:

  make_ablit.py --direction direction_r.npy --alpha 1.0 --layers 0-39 --out lessthink.bin

Header: version 2, k 1, flags 4 (the full FFN output), the direction file's sha256. Q f32 [dim][1] (the direction made a unit
vector), scales f32 [layers][2] (alpha on wo_b's output and on the layer's summed expert output, routed and shared, on the chosen
layers; zero elsewhere); no G (bit 2 leaves it out) and no R. The engine applies y' = y - alpha d (d^T y) to both outputs, the same
map as editing every writer. An edit that also changes other weights (the embeddings, Engram's value rows) is only reproduced in
the parts this file can carry.

An update of wo_b alone, W' = W + q z^T in each edited layer, q on its output and z on its input (deploy/ablit/derisked-v2.npz),
makes a version 2 file with bits 0 and 3, and needs no checkpoint:

  make_ablit.py --update derisked-v2.npz --out derisked.bin

Header: version 2, k 1, flags 9 (per-layer Q, the input vectors), the update file's sha256. Q f32 [layers][dim][1] (q), scales
f32 [layers][2] (-1, 0 on the edited layers, zero elsewhere), Z f32 [layers][8192][1] (z). The engine applies
y' = y - s Q (Z^T x), x being wo_b's input: W' x.

A steering file (the rank-1 form of zero-training steering, docs/thinkingless.md), one output direction and one input direction per
layer, added to the FFN output from the normed FFN input, makes a version 2 file with bits 0 and 4, and needs no checkpoint:

  make_ablit.py --steer thinkingless.npz --out thinkingless.bin

The .npz holds `layers` [n], `ffn_output_direction` [n][5120] (q), `ffn_input_direction` [n][5120] (z) and optionally `scales`
[n] (alpha, default 1; -alpha is stored). Header: version 2, k 1, flags 17 (per-layer Q, the steering vectors), the .npz's sha256.
Q f32 [layers][dim][1] (q), scales f32 [layers][2] (0, -alpha on the edited layers, zero elsewhere), S f32 [layers][dim][1] (z,
last). The engine applies y' = y - s Q (S^T h) to the FFN output, h being the normed FFN input (its quantised form, the tensor the
MoE reads): for s = -alpha, y' = y + alpha q (z^T h).
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request

import numpy as np

DIM, INTER, LAYERS = 5120, 2304, 40
MAGIC = b"DSGB10AB"


def e4m3_table():
    t = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if b >> 7 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0:
            v = m / 8.0 * 2.0 ** -6
        elif e == 0xF and m == 7:
            v = np.nan
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        t[b] = s * v
    return t


E4M3 = e4m3_table()
E8M0 = np.array([np.nan if b == 255 else 2.0 ** (b - 127) for b in range(256)], dtype=np.float64)


class Local:
    def __init__(self, root):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.heads = {}

    def header(self, shard):
        if shard not in self.heads:
            with open(os.path.join(self.root, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.heads[shard] = (json.loads(f.read(n)), 8 + n)
        return self.heads[shard]

    def read(self, shard, start, length):
        with open(os.path.join(self.root, shard), "rb") as f:
            f.seek(start)
            return f.read(length)


class Hub(Local):
    def __init__(self, spec):
        repo, rev = spec.split("@", 1)
        self.base = f"https://huggingface.co/{repo}/resolve/{rev}/"
        self.map = json.loads(self.get("model.safetensors.index.json"))["weight_map"]
        self.heads = {}

    def get(self, name, rng=None):
        req = urllib.request.Request(self.base + name, headers={"Range": "bytes=%d-%d" % rng} if rng else {})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return r.read()
            except OSError as e:  # a dropped connection or a 5xx: read the same range again
                if attempt == 3:
                    raise
                print(f"read of {name} failed ({e}); trying again", file=sys.stderr, flush=True)

    def header(self, shard):
        if shard not in self.heads:
            n = struct.unpack("<Q", self.get(shard, (0, 7)))[0]
            self.heads[shard] = (json.loads(self.get(shard, (8, 8 + n - 1))), 8 + n)
        return self.heads[shard]

    def read(self, shard, start, length):
        return self.get(shard, (start, start + length - 1))


def tensor(src, name):
    shard = src.map[name]
    head, base = src.header(shard)
    meta = head[name]
    a, b = meta["data_offsets"]
    return np.frombuffer(src.read(shard, base + a, b - a), dtype=np.uint8), meta["shape"], meta["dtype"]


def w2_dequant(src, L):
    w, ws, wd = tensor(src, f"layers.{L}.ffn.shared_experts.w2.weight")
    s, ss, sd = tensor(src, f"layers.{L}.ffn.shared_experts.w2.scale")
    if wd != "F8_E4M3" or sd != "F8_E8M0" or ws != [DIM, INTER] or len(ss) != 2 or DIM % ss[0] or INTER % ss[1]:
        sys.exit(f"layer {L}: unexpected w2 {wd} {ws} / scale {sd} {ss}")
    br, bc = DIM // ss[0], INTER // ss[1]  # the scale blocks: the shape ratio
    W = E4M3[w].reshape(DIM, INTER)
    S = np.repeat(np.repeat(E8M0[s].reshape(ss), br, axis=0), bc, axis=1)
    return W * S


WO_B_COLS = 8192
BANK_KEY = "direction__boundary__ffn_input"


def wo_b_dequant(src, L):
    """attn.wo_b of layer L as float32 [DIM][8192]: FP8 E4M3 values times their UE8M0 block scales."""
    w, ws, wd = tensor(src, f"layers.{L}.attn.wo_b.weight")
    s, ss, sd = tensor(src, f"layers.{L}.attn.wo_b.scale")
    if wd != "F8_E4M3" or sd != "F8_E8M0" or ws != [DIM, WO_B_COLS] or len(ss) != 2 or DIM % ss[0] or WO_B_COLS % ss[1]:
        sys.exit(f"layer {L}: unexpected wo_b {wd} {ws} / scale {sd} {ss}")
    br, bc = DIM // ss[0], WO_B_COLS // ss[1]
    W = E4M3[w].astype(np.float32).reshape(DIM, WO_B_COLS)
    S = np.repeat(np.repeat(E8M0[s].astype(np.float32).reshape(ss), br, axis=0), bc, axis=1)
    return W * S


def column_sums(d, W, chunk=256):
    """d^T W in float64 with a fixed order of additions (rows in order, a chunk at a time), not a BLAS call whose order
    follows the machine: the file's sha256 is pinned, so it must not depend on the CPU or the number of threads."""
    out = np.zeros(W.shape[1], dtype=np.float64)
    for i in range(0, W.shape[0], chunk):
        out += (d[i:i + chunk, None].astype(np.float64) * W[i:i + chunk].astype(np.float64)).sum(axis=0)
    return out


def project_row_scale(W, d, alpha):
    """The published projection on W [dim][n] (float32) and the per-row norm restore, as the row factors R [dim] (float32).

    The factors are the ratio of the rows' norms before and after W - alpha d (d^T W), norms in float64.
    """
    edited = W - np.float32(alpha) * d[:, None] * column_sums(d, W).astype(np.float32)[None, :]
    before = np.sqrt(np.sum(W.astype(np.float64) ** 2, axis=1))
    after = np.sqrt(np.sum(edited.astype(np.float64) ** 2, axis=1))
    if np.any(after == 0.0):
        sys.exit("norm restore: an edited row is all zero")
    return (before / after).astype(np.float32)


def unit_direction(v):
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.sqrt(np.sum(v.astype(np.float64) ** 2))) if v.ndim == 1 else 0.0
    if v.ndim != 1 or not np.isfinite(v).all() or norm <= 1e-8:
        sys.exit("a direction is not one finite non-zero vector")
    return v / np.float32(norm)


SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16}


def load_arrays(path):
    """The arrays of a .npz (never unpickled) or .safetensors file; any other format is refused."""
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    if path.endswith(".safetensors"):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
            out = {}
            for name, meta in head.items():
                if name == "__metadata__":
                    continue
                if meta["dtype"] not in SAFETENSORS_DTYPES:
                    sys.exit(f"{path}: tensor {name} has dtype {meta['dtype']}; only F32 and F16 are read")
                a, b = meta["data_offsets"]
                f.seek(8 + n + a)
                out[name] = np.frombuffer(f.read(b - a), dtype=SAFETENSORS_DTYPES[meta["dtype"]]).reshape(meta["shape"])
        return out
    sys.exit(f"{path}: only .npz and .safetensors files are read")


def parse_layers(spec):
    lo, _, hi = spec.partition("-")
    try:
        lo, hi = int(lo), int(hi or lo)
    except ValueError:
        sys.exit(f"--layers {spec}: expected LO-HI inside 0-{LAYERS - 1}")
    if not 0 <= lo <= hi < LAYERS:
        sys.exit(f"--layers {spec}: expected LO-HI inside 0-{LAYERS - 1}")
    return list(range(lo, hi + 1))


def load_direction(path):
    """One residual-stream direction [dim] from a .npy (never unpickled), or the only array of a .npz / .safetensors file."""
    if path.endswith(".npy"):
        v = np.load(path, allow_pickle=False)
    elif path.endswith((".npz", ".safetensors")):
        arrays = load_arrays(path)
        if len(arrays) != 1:
            sys.exit(f"{path}: expected one array, it has {sorted(arrays)}")
        v = next(iter(arrays.values()))
    else:
        sys.exit(f"{path}: a direction is read from .npy, .npz or .safetensors only")
    v = np.asarray(v)
    if v.shape != (DIM,):
        sys.exit(f"{path}: a direction has shape {(DIM,)}, this one {v.shape}")
    return unit_direction(v)


def main_direction(a):
    d = load_direction(a.direction)
    layers = parse_layers(a.layers)
    if not np.isfinite(a.alpha) or a.alpha <= 0:
        sys.exit("--alpha: a positive number")
    if a.alpha > float(np.finfo(np.float32).max) or float(np.float32(a.alpha)) == 0.0:
        sys.exit("--alpha: outside the file's float32 scales (too large, or so small it is zero)")
    Q = d.reshape(DIM, 1).astype(np.float32)
    scales = np.zeros((LAYERS, 2), dtype=np.float32)
    for L in layers:
        scales[L, 0] = a.alpha  # wo_b's output
        scales[L, 1] = a.alpha  # the summed expert output (bit 2)
    head = MAGIC + struct.pack("<6I", 2, LAYERS, DIM, INTER, 1, 4) + hashlib.sha256(open(a.direction, "rb").read()).digest()
    write_v2(a.out, head, [Q.tobytes(), scales.tobytes()])


def main_update(a):
    if not a.update.endswith(".npz"):
        sys.exit(f"{a.update}: only .npz files are read")
    f = np.load(a.update, allow_pickle=False)
    names = ("layers", "wo_b_output_direction", "wo_b_input_vector")
    if sorted(f.files) != sorted(names):
        sys.exit(f"update: arrays {sorted(f.files)}, expected {sorted(names)}")
    layers, q, z = (f[n] for n in names)
    n = len(layers) if layers.ndim == 1 else 0
    if not n or layers.dtype.kind not in "iu" or len(set(layers.tolist())) != n or layers.min() < 0 or layers.max() >= LAYERS:
        sys.exit(f"update: layers must be different numbers from 0 to {LAYERS - 1}")
    if q.shape != (n, DIM) or z.shape != (n, WO_B_COLS):
        sys.exit(f"update: output directions {q.shape}, input vectors {z.shape}, expected {(n, DIM)} and {(n, WO_B_COLS)}")
    Q = np.zeros((LAYERS, DIM, 1), dtype=np.float32)
    Z = np.zeros((LAYERS, WO_B_COLS, 1), dtype=np.float32)
    scales = np.zeros((LAYERS, 2), dtype=np.float32)
    Q[layers, :, 0], Z[layers, :, 0], scales[layers, 0] = q, z, -1.0
    if not (np.isfinite(Q).all() and np.isfinite(Z).all()):
        sys.exit("update: a value is not finite in float32")
    if not (np.abs(q).max(axis=1) > 0).all() or not (np.abs(z).max(axis=1) > 0).all():
        sys.exit("update: a layer's direction or input vector is zero")
    head = MAGIC + struct.pack("<6I", 2, LAYERS, DIM, INTER, 1, 9) + hashlib.sha256(open(a.update, "rb").read()).digest()
    write_v2(a.out, head, [Q.tobytes(), scales.tobytes(), Z.tobytes()])


def main_steer(a):
    if not a.steer.endswith(".npz"):
        sys.exit(f"{a.steer}: only .npz files are read")
    f = np.load(a.steer, allow_pickle=False)
    names = ("layers", "ffn_output_direction", "ffn_input_direction")
    have = sorted(f.files)
    want = sorted(list(names) + (["scales"] if "scales" in f.files else []))
    if have != want:
        sys.exit(f"steer: arrays {have}, expected {sorted(names)} (and optionally scales)")
    layers, q, z = (f[n] for n in names)
    n = len(layers) if layers.ndim == 1 else 0
    if not n or layers.dtype.kind not in "iu" or len(set(layers.tolist())) != n or layers.min() < 0 or layers.max() >= LAYERS:
        sys.exit(f"steer: layers must be different numbers from 0 to {LAYERS - 1}")
    if q.shape != (n, DIM) or z.shape != (n, DIM):
        sys.exit(f"steer: output directions {q.shape}, input directions {z.shape}, expected {(n, DIM)} and {(n, DIM)}")
    scale = f["scales"] if "scales" in f.files else np.ones(n, dtype=np.float64)
    if scale.shape != (n,):
        sys.exit(f"steer: scales has shape {scale.shape}, expected {(n,)}")
    if not (np.isfinite(q).all() and np.isfinite(z).all() and np.isfinite(scale).all()):
        sys.exit("steer: a value is not finite")
    if not (np.abs(scale) > 0).all():
        sys.exit("steer: a layer's scale is zero")
    if not (np.abs(q).max(axis=1) > 0).all() or not (np.abs(z).max(axis=1) > 0).all():
        sys.exit("steer: a layer's direction or input direction is zero")
    Q = np.zeros((LAYERS, DIM, 1), dtype=np.float32)
    S = np.zeros((LAYERS, DIM, 1), dtype=np.float32)
    scales = np.zeros((LAYERS, 2), dtype=np.float32)
    Q[layers, :, 0], S[layers, :, 0], scales[layers, 1] = q, z, -scale
    if not (np.isfinite(Q).all() and np.isfinite(S).all() and np.isfinite(scales).all()):
        sys.exit("steer: a value is not finite in float32")
    head = MAGIC + struct.pack("<6I", 2, LAYERS, DIM, INTER, 1, 17) + hashlib.sha256(open(a.steer, "rb").read()).digest()
    write_v2(a.out, head, [Q.tobytes(), scales.tobytes(), S.tobytes()])


def write_v2(path, head, parts):
    assert len(head) == 64
    with open(path + ".tmp", "wb") as f:
        f.write(head)
        for part in parts:
            f.write(part)
    os.replace(path + ".tmp", path)
    print(f"wrote {path}: {os.path.getsize(path)} bytes, sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")


def main_bank(a, src):
    arrays = load_arrays(a.bank)
    if a.norm_restore != "row":
        sys.exit("--norm-restore: only 'row' is supported")
    if a.bank_key not in arrays:
        sys.exit(f"bank: no array {a.bank_key}; it has {sorted(arrays)}")
    bank = arrays[a.bank_key]
    if bank.shape != (LAYERS, DIM):
        sys.exit(f"bank: {a.bank_key} has shape {bank.shape}, expected {(LAYERS, DIM)}")
    layers = parse_layers(a.layers)
    mask = arrays.get(a.bank_key.replace("direction__", "valid_mask__", 1))
    if mask is not None and not all(bool(mask[L]) for L in layers):
        sys.exit("bank: its valid_mask marks a requested layer as not valid")
    Q = np.zeros((LAYERS, DIM, 1), dtype=np.float32)
    scales = np.zeros((LAYERS, 2), dtype=np.float32)
    R = np.zeros((LAYERS, DIM), dtype=np.float32)
    for L in layers:
        d = unit_direction(bank[L])
        R[L] = project_row_scale(wo_b_dequant(src, L), d, a.alpha)
        Q[L, :, 0] = d
        scales[L, 0] = a.alpha
        print(f"layer {L:2d}: alpha {a.alpha:g}  R min {R[L].min():.4f} max {R[L].max():.4f}", flush=True)
    head = MAGIC + struct.pack("<6I", 2, LAYERS, DIM, INTER, 1, 3) + hashlib.sha256(open(a.bank, "rb").read()).digest()
    write_v2(a.out, head, [Q.tobytes(), scales.tobytes(), np.zeros((LAYERS, INTER, 1), dtype=np.float32).tobytes(), R.tobytes()])


def main():
    ap = argparse.ArgumentParser()
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--edit")
    m.add_argument("--bank")
    m.add_argument("--direction")
    m.add_argument("--update")
    m.add_argument("--steer")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ckpt")
    g.add_argument("--hf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--layers")
    ap.add_argument("--norm-restore")
    ap.add_argument("--bank-key", default=BANK_KEY)
    a = ap.parse_args()

    if a.direction:
        if a.alpha is None or not a.layers:
            sys.exit("--direction needs --alpha and --layers")
        if a.ckpt or a.hf or a.norm_restore:
            sys.exit("--direction reads no checkpoint and takes no --norm-restore")
        return main_direction(a)
    if a.update:
        if a.ckpt or a.hf or a.norm_restore or a.alpha is not None or a.layers:
            sys.exit("--update reads no checkpoint and takes no --alpha, --layers or --norm-restore")
        return main_update(a)
    if a.steer:
        if a.ckpt or a.hf or a.norm_restore or a.alpha is not None or a.layers:
            sys.exit("--steer reads no checkpoint and takes no --alpha, --layers or --norm-restore")
        return main_steer(a)
    if not (a.ckpt or a.hf):
        sys.exit("--edit and --bank need --ckpt or --hf")
    if a.bank:
        if a.alpha is None or not a.layers or not a.norm_restore:
            sys.exit("--bank needs --alpha, --layers and --norm-restore")
        return main_bank(a, Local(a.ckpt) if a.ckpt else Hub(a.hf))
    if a.alpha is not None or a.layers or a.norm_restore:
        sys.exit("--alpha, --layers and --norm-restore belong to --bank")
    if not a.edit.endswith(".npz"):
        sys.exit(f"{a.edit}: only .npz files are read")

    raw = open(a.edit, "rb").read()
    z = np.load(a.edit, allow_pickle=False)
    Q = z["Q"].astype(np.float64)
    scales = z["scales"].astype(np.float32)
    k = Q.shape[1]
    if Q.shape != (DIM, k) or scales.shape != (LAYERS, 2):
        sys.exit(f"edit: Q {Q.shape}, scales {scales.shape}")
    err = np.abs(Q.T @ Q - np.eye(k)).max()
    if err > 1e-5:
        sys.exit(f"edit: Q is not orthonormal (max |Q^T Q - I| = {err:.2e})")

    src = Local(a.ckpt) if a.ckpt else Hub(a.hf)
    G = np.zeros((LAYERS, INTER, k), dtype=np.float32)
    for L in range(LAYERS):
        if scales[L, 1] == 0.0:
            continue  # the shared expert is not edited in this layer: G stays zero, the engine skips it
        W = w2_dequant(src, L)
        G[L] = (W.T @ Q).astype(np.float32)
        print(f"layer {L:2d}: shexp s {scales[L, 1]:.4f}  |G| {np.linalg.norm(G[L]):.4f}", flush=True)

    head = MAGIC + struct.pack("<6I", 1, LAYERS, DIM, INTER, k, 0) + hashlib.sha256(raw).digest()
    assert len(head) == 64
    with open(a.out + ".tmp", "wb") as f:
        f.write(head)
        f.write(Q.astype(np.float32).tobytes())
        f.write(scales.tobytes())
        f.write(G.tobytes())
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out)} bytes, sha256 {hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
