#!/usr/bin/env python3
"""dsw_verify against small files it must accept and refuse: a synthetic checkpoint and rank 1's file of it, then the same file with one thing wrong in
its table of contents and every checksum right. The bytes of the tensors are the checkpoint's in every case, so only the check of what the table SAYS
about them can tell.

  verify_test.py DSW_VERIFY [DIR]     DIR (default .): not on tmpfs, the files are read with O_DIRECT

Host only: no GPU. Exit 0 when every check passes."""
import json, os, shutil, struct, subprocess, sys, tempfile

ALIGN, WORLD, RANK = 4096, 4, 1
F32, BF16, E4M3, E8M0, E2M1X2 = 1, 2, 3, 4, 5
REPLICATED, ROWS, COLS, ROWSSEG = 1, 2, 3, 4
SIZE = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}

TABLE = []
for i in range(256):
    c = i
    for _ in range(8):
        c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
    TABLE.append(c)


def crc32c(b):
    c = 0xFFFFFFFF
    for x in b:
        c = c >> 8 ^ TABLE[(c ^ x) & 255]
    return c ^ 0xFFFFFFFF


def pad(b):
    return b + bytes(-len(b) % ALIGN)


def entry(name, source, dtype, shape, data, kind, src_shape, nstack=0, nseg=0):
    return dict(name=name, source=source, dtype=dtype, shape=list(shape), data=data, kind=kind, src=list(src_shape), nstack=nstack, nseg=nseg)


def checkpoint(d):
    """the shard in folder d, and rank 1's entries as dsw_convert describes them"""
    src = {"embed.weight": ("BF16", (8, 6)), "layers.0.attn_norm.weight": ("BF16", (12,)), "layers.0.attn.wo.weight": ("F8_E4M3", (6, 8)),
           "layers.0.attn.wqkv.weight": ("F8_E4M3", (16, 3)), "layers.0.ffn.gate.weight": ("F32", (2, 5))}
    for e in range(2):
        src["layers.0.ffn.experts.%d.w1.weight" % e] = ("I8", (4, 6))
        src["layers.0.ffn.experts.%d.w1.scale" % e] = ("F8_E8M0", (4, 2))
    head, blob, data = {}, b"", {}
    for k, (name, (dt, shape)) in enumerate(src.items()):
        n = SIZE[dt]
        for x in shape:
            n *= x
        data[name] = bytes((37 * i + 11 * k) % 251 for i in range(n))
        head[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [len(blob), len(blob) + n]}
        blob += data[name]
    text = json.dumps(head).encode()
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + blob)
    rows = lambda name, rb, a, b: data[name][a * rb:b * rb]
    wo, qkv = data["layers.0.attn.wo.weight"], data["layers.0.attn.wqkv.weight"]
    ex = lambda t: b"".join(data["layers.0.ffn.experts.%d.w1.%s" % (e, t)] for e in range(2))
    return [entry("embed.weight", "embed.weight", BF16, (2, 6), rows("embed.weight", 12, 2, 4), ROWS, (8, 6)),
            entry("layers.0.attn_norm.weight", "layers.0.attn_norm.weight", BF16, (12,), data["layers.0.attn_norm.weight"], REPLICATED, (12,)),
            entry("layers.0.attn.wo.weight", "layers.0.attn.wo.weight", E4M3, (6, 2), b"".join(wo[8 * r + 2:8 * r + 4] for r in range(6)), COLS, (6, 8)),
            entry("layers.0.attn.wqkv.weight", "layers.0.attn.wqkv.weight", E4M3, (4, 3), qkv[6:12] + qkv[30:36], ROWSSEG, (16, 3), nseg=2),
            entry("layers.0.ffn.gate.weight", "layers.0.ffn.gate.weight", F32, (2, 5), data["layers.0.ffn.gate.weight"], REPLICATED, (2, 5)),
            entry("layers.0.ffn.experts.w1.weight", "layers.0.ffn.experts.{e}.w1.weight", E2M1X2, (2, 4, 6), ex("weight"), REPLICATED, (4, 6), nstack=2),
            entry("layers.0.ffn.experts.w1.scale", "layers.0.ffn.experts.{e}.w1.scale", E8M0, (2, 4, 2), ex("scale"), REPLICATED, (4, 2), nstack=2)], data


def write(path, entries, version=3):
    toc_off, body, recs = ALIGN, b"", b""
    data_off = toc_off + len(pad(bytes(512 * len(entries))))
    for e in entries:
        recs += struct.pack("<128s128s96sII4QQQIIIIII4Q", e["name"].encode(), e["source"].encode(), b"", e["dtype"], len(e["shape"]),
                            *(e["shape"] + [0] * 4)[:4], data_off + len(body), len(e["data"]), e["kind"], e["nstack"], e["nseg"], crc32c(e["data"]),
                            len(e["src"]), 0, *(e["src"] + [0] * 4)[:4]).ljust(512, b"\0")
        body += pad(e["data"])
    size = data_off + len(body)
    head = struct.pack("<8sIIIIIIQQQQII", b"DSGB10W1", version, 4096, RANK, WORLD, len(entries), 512, toc_off, data_off, len(body), size, ALIGN, crc32c(recs))
    with open(path, "wb") as f:
        f.write(pad(head) + pad(recs) + body)


def main():
    binary, base = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "."
    d = tempfile.mkdtemp(prefix="dsw_verify_test.", dir=base)
    fails = 0
    try:
        good, data = checkpoint(d)
        path = os.path.join(d, "rank1.dsw")

        def case(what, ok, change=None, want="", version=3):
            nonlocal fails
            entries = [dict(e, shape=list(e["shape"])) for e in good]
            if change:
                change({e["name"]: e for e in entries})
            write(path, entries, version)
            p = subprocess.run([binary, "--ckpt", d, "--file", path, "--threads", "2"], capture_output=True, text=True, timeout=60)
            out = p.stdout + p.stderr
            right = (p.returncode == 0) == ok and want in out
            fails += not right
            print("%s %s%s" % ("ok  " if right else "FAIL", what, "" if right else ": exit %d\n%s" % (p.returncode, out)))

        def to(tensor, /, **kw):
            return lambda t: t[tensor].update(kw)

        case("the file as the converter describes it is accepted", True)
        case("a table with rows and columns exchanged is refused", False, to("layers.0.ffn.gate.weight", shape=[5, 2]), "shape")
        case("a cut tensor with the wrong shape is refused", False, to("layers.0.attn.wo.weight", shape=[2, 6]), "shape")
        case("a segmented tensor with the wrong shape is refused", False, to("layers.0.attn.wqkv.weight", shape=[2, 6]), "shape")
        case("a stack with the wrong shape is refused", False, to("layers.0.ffn.experts.w1.weight", shape=[4, 2, 6]), "shape")
        case("another type of the same size is refused", False, to("layers.0.attn.wo.weight", dtype=E8M0), "type")
        case("another name than its source's is refused", False, to("layers.0.attn.wo.weight", name="layers.1.attn.wo.weight"), "name")
        whole = to("embed.weight", shape=[8, 6], data=data["embed.weight"], kind=REPLICATED)
        case("a version 3 file with the embedding whole is refused", False, whole, "whole")
        case("a version 2 file holds it whole", True, whole, version=2)
    finally:
        shutil.rmtree(d, True)
    print("verify_test: %s" % ("%d FAILED" % fails if fails else "all passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
