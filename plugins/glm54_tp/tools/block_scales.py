#!/usr/bin/env python3
"""Writes the expert banks' scales as llama.cpp's Q4_K stores them, for a pack `from_gguf.py` made from the same files.

usage: block_scales.py <folder of the .gguf files> <out folder> [--ranks 2]
       block_scales.py --add <pack folder>     lists <pack folder>/model-q4k.safetensors in the pack's index
       block_scales.py --check <pack folder> [--layers 3,40]    against the pack's own scales

A Q4_K block of 256 weights is 128 bytes of integers and 16 of scales: a scale and an offset in half precision, and six
bits of each for every 32 weights. MLX's affine form spells the same out in 32 bytes. `<bank>.q4k` `[experts, out,
in / 64]` holds those 16 bytes as four words a block; the integers stay in `<bank>.weight`.
"""
import argparse, concurrent.futures as cf, json, os, struct
import numpy as np
from from_gguf import Q4_K, Source, header, rename, to_bf16

FILE = "model-q4k.safetensors"
BANKS = (".mlp.switch_mlp.gate_proj", ".mlp.switch_mlp.up_proj", ".mlp.switch_mlp.down_proj")


def unpacked(h):
    """The BF16 scales and offsets of blocks `[..., 16]` of bytes, as `from_gguf.q4_k` writes them."""
    d = h[..., :4].copy().view(np.float16).astype(np.float32)
    k, m, x = h[..., 4:8], h[..., 8:12], h[..., 12:16]
    s = np.concatenate([k & 63, (x & 15) | ((k >> 2) & 48)], -1) * d[..., :1]
    z = np.concatenate([m & 63, (x >> 4) | ((m >> 2) & 48)], -1) * -d[..., 1:]
    return to_bf16(s), to_bf16(z)


def write(source, out, ranks):
    src = Source(source)
    banks = []
    for n, (f, off, sh, t) in src.tensors.items():
        if not n.endswith("_exps.weight"): continue
        if t != Q4_K or sh[0] % (256 * ranks) or sh[1] % ranks: raise ValueError(f"{n}: no Q4_K bank that {ranks} ranks can share")
        _, base, _ = rename(n)
        banks.append((base + ".q4k", [sh[2], sh[1], sh[0] // 64], f, off))
    banks.sort()
    tensors = [(n, "U32", s) for n, s, _, _ in banks]
    _, whole, size = header(tensors, 0, 1, 0)
    files = []
    for r in range(ranks):
        entries, h, payload = header(tensors, r, ranks, len(whole) + size)
        folder = os.path.join(out, f"rank{r}") if ranks > 1 else out
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, FILE)
        fd = os.open(path + ".part", os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
        os.write(fd, h)
        files.append((path, fd, len(h), payload, entries))

    def some(name, shape, f, off, lo, count):
        experts, rows, words = shape
        blocks = words // 4
        fd = os.open(f, os.O_RDONLY)
        size = rows * blocks * 144
        b = bytearray(size * count)
        got = os.preadv(fd, [b], off + lo * size)
        if got != len(b): raise OSError(f"{name}: read {got} of {len(b)} bytes")
        os.close(fd)
        h = np.frombuffer(b, np.uint8).reshape(count, rows, blocks, 144)[..., :16]
        for r, (_, out_fd, base, _, entries) in enumerate(files):
            y = h[:, :, r * blocks // ranks:(r + 1) * blocks // ranks] if ".down_proj" in name else h[:, r * rows // ranks:(r + 1) * rows // ranks]
            y = np.ascontiguousarray(y)
            a, z = entries[name]["data_offsets"]
            at = a + lo * (y.size // count)
            put = os.pwrite(out_fd, y.data, base + at)
            if at + y.size > z or put != y.size: raise OSError(f"{name}: wrote {put} of {y.size} bytes")

    with cf.ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(some, n, s, f, off, lo, min(8, s[0] - lo)) for n, s, f, off in banks for lo in range(0, s[0], 8)]
        for i, j in enumerate(jobs):
            j.result()
            if i % 1024 == 0: print(f"{i} of {len(jobs)} parts", flush=True)
    for path, fd, base, payload, _ in files:
        os.fsync(fd)
        os.close(fd)
        if os.path.getsize(path + ".part") != base + payload: raise OSError(f"{path}: wrong size")
        os.rename(path + ".part", path)
        print(f"{path}: {len(banks)} banks, {payload / 1e9:.2f} GB", flush=True)


def opened(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def add(pack):
    path = os.path.join(pack, "model.safetensors.index.json")
    index = json.load(open(path))
    head, _ = opened(os.path.join(pack, FILE))
    head.pop("__metadata__")
    index["weight_map"].update({n: FILE for n in head})
    with open(path + ".part", "w") as f:
        json.dump(index, f, indent=0)
        f.flush()
        os.fsync(f.fileno())
    os.rename(path + ".part", path)
    print(f"{len(head)} banks listed")


def check(pack, layers):
    """Every scale and offset the blocks stand for must be the pack's own, bit for bit."""
    head, at = opened(os.path.join(pack, FILE))
    index = json.load(open(os.path.join(pack, "model.safetensors.index.json")))["weight_map"]
    blocks = np.memmap(os.path.join(pack, FILE), np.uint8, "r")
    names = [n for n in head if n != "__metadata__" and (not layers or int(n.split("layers.")[1].split(".")[0]) in layers)]

    def one(name):
        shape, (a, z) = head[name]["shape"], head[name]["data_offsets"]
        shard = os.path.join(pack, index[name[:-3] + "scales"])
        h2, at2 = opened(shard)
        own = np.memmap(shard, np.uint8, "r")
        parts = []
        for leaf in ("scales", "biases"):
            e = h2[name[:-3] + leaf]
            parts.append(own[at2 + e["data_offsets"][0]:at2 + e["data_offsets"][1]].view(np.uint16).reshape(e["shape"]))
        h = blocks[at + a:at + z].reshape(shape[0], shape[1], shape[2] // 4, 16)
        off = 0
        for lo in range(0, shape[0], 16):
            for y, x in zip(unpacked(h[lo:lo + 16]), parts):
                off += int((y.reshape(y.shape[0], y.shape[1], -1) != x[lo:lo + 16]).sum())
        return off, parts[0].size * 2

    with cf.ThreadPoolExecutor(8) as pool: seen = list(pool.map(one, names))
    wrong = sum(o for o, _ in seen)
    print(f"{len(names)} banks: {wrong} of {sum(n for _, n in seen)} values differ")
    banks = {n[:-6] + "q4k" for n in index if ".switch_mlp." in n and n.endswith(".scales") and index[n] != "model-draft.safetensors"}
    missing = [] if layers else sorted(banks - set(names))
    if missing: print(f"no blocks for {len(missing)} banks, such as {missing[0]}")
    if wrong or missing: raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ranks", type=int, default=1)
    ap.add_argument("--add", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--layers", type=lambda s: {int(x) for x in s.split(",")}, default=set())
    o = ap.parse_args()
    if o.add: add(o.paths[0])
    elif o.check: check(o.paths[0], o.layers)
    else: write(o.paths[0], o.paths[1], o.ranks)


if __name__ == "__main__": main()
