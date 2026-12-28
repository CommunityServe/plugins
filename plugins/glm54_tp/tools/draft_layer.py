#!/usr/bin/env python3
"""Makes GLM-5.4's draft layer (layer 78 of the release's MXFP8 weights) a shard of the pack `from_gguf.py` writes.

usage: draft_layer.py <safetensors with layer 78> <out folder> [--ranks 2] [--name-as 78]

Writes <out>/rank<r>/model-draft.safetensors. Experts are quantized to 4 bits, other projections to 8, both at group 32
with BF16 scales, as the pack's other layers. `--add <pack folder>` lists a written shard in that folder's index.
`--name-as` is for a pack of a few layers (`bench_pack.py`), whose draft layer comes after those.
"""
import argparse, concurrent.futures as cf, json, os, re, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from from_gguf import P, SIZE, cut_axis, header, to_bf16

LAYER = 78
HEADS, NOPE, VALUE, LATENT = 64, 192, 256, 512
E4M3 = np.array([(-1 if i >> 7 else 1) * ((1 + (i & 7) / 8) * 2.0 ** (((i >> 3) & 15) - 7) if (i >> 3) & 15 else (i & 7) / 8 * 2.0 ** -6)
                 for i in range(256)], np.float32)
KEEP_F32 = ("k_norm.weight", "k_norm.bias", "weights_proj.weight", "mlp.gate.weight", "e_score_correction_bias")


class File:
    def __init__(s, path):
        s.fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(s.fd, 8, 0))[0]
        s.head, s.base = json.loads(os.pread(s.fd, n, 8)), 8 + n

    def raw(s, name):
        a, b = s.head[name]["data_offsets"]
        out = bytearray()
        while a + len(out) < b: out += os.pread(s.fd, min(b - a - len(out), 1 << 30), s.base + a + len(out))
        return out

    def read(s, name):
        """The tensor's values in F32."""
        e = s.head[name]
        x = s.raw(name)
        if e["dtype"] == "F32": y = np.frombuffer(x, np.float32)
        elif e["dtype"] == "BF16": y = (np.frombuffer(x, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            # A power of two for every 32 weights.
            assert e["dtype"] == "F8_E4M3", name
            power = np.frombuffer(s.raw(name + "_scale_inv"), np.uint8).astype(np.int32) - 127
            y = (E4M3[np.frombuffer(x, np.uint8)].reshape(-1, 32) * np.ldexp(np.float32(1), power)[:, None]).ravel()
        assert np.isfinite(y).all(), name
        return y.reshape(e["shape"])


def quantize(x, bits):
    """MLX's affine integers, scales and offsets of `x` `[..., in]` at group 32, and how far they are from `x`."""
    w = x.reshape(-1, 32)
    top = (1 << bits) - 1
    lo, hi = w.min(1, keepdims=True), w.max(1, keepdims=True)
    s, b = np.maximum((hi - lo) / top, 1e-12), lo
    best = None
    for turn in range(4 if bits == 4 else 1):
        # What is stored is what the error is measured with.
        s, b = ((to_bf16(v).astype(np.uint32) << 16).view(np.float32) for v in (s, b))
        q = np.clip(np.rint((w - b) / s), 0, top).astype(np.float32)
        off = np.square(q * s + b - w).sum(1, keepdims=True)
        if best is None: best = [q, s, b, off]
        else:
            better = off < best[3]
            best = [np.where(better, n, o) for n, o in zip((q, s, b, off), best)]
        # The scale and offset that fit these integers best.
        mq, mw = q.mean(1, keepdims=True), w.mean(1, keepdims=True)
        var = np.square(q - mq).sum(1, keepdims=True)
        fit = np.divide(((q - mq) * (w - mw)).sum(1, keepdims=True), var, out=s.copy(), where=var > 0)
        s = np.where(fit > 0, fit, s)
        b = mw - s * mq
    q, s, b, off = best
    q = q.astype(np.uint8)
    packed = q[:, 0::2] | (q[:, 1::2] << 4) if bits == 4 else q
    shape = list(x.shape)
    group = shape[:-1] + [shape[-1] // 32]
    return packed.reshape(shape[:-1] + [-1]), to_bf16(s).reshape(group), to_bf16(b).reshape(group), float(np.sqrt(off.sum() / np.square(w).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--ranks", type=int, default=1)
    ap.add_argument("--name-as", type=int, default=LAYER)
    ap.add_argument("--add", action="store_true", help="<source> is a written shard; list it in the index of the pack folder <out>")
    o = ap.parse_args()
    if o.add:
        names = [k for k in File(o.source).head if k != "__metadata__"]
        path = os.path.join(o.out, "model.safetensors.index.json")
        d = json.load(open(path))
        d["weight_map"].update({k: os.path.basename(o.source) for k in names})
        json.dump(d, open(path + ".part", "w"), indent=0)
        os.rename(path + ".part", path)
        return print(f"{len(names)} tensors listed in {path}")

    f = File(o.source)
    old, new = f"model.language_model.layers.{LAYER}.", f"{P}layers.{o.name_as}."
    experts = 1 + max(int(m[1]) for k in f.head if (m := re.search(r"mlp\.experts\.(\d+)\.", k)))
    # Each stored tensor: name, dtype, shape; and the work that fills them.
    tensors, work = [], []

    def add(name, shape, bits, parts):
        """`parts`: (row of the bank or None, function giving the values)."""
        base = name.rsplit(".", 1)[0]
        if bits: tensors.extend([(base + ".weight", "U32", shape[:-1] + [shape[-1] * bits // 32]), (base + ".scales", "BF16", shape[:-1] + [shape[-1] // 32]),
                                 (base + ".biases", "BF16", shape[:-1] + [shape[-1] // 32])])
        else: tensors.append((name, "F32" if name.endswith(KEEP_F32) else "BF16", shape))
        work.extend((name, bits, row, get) for row, get in parts)

    for k in f.head:
        if k == "__metadata__" or k.endswith("_scale_inv") or ".experts." in k: continue
        name, shape = new + k[len(old):], f.head[k]["shape"]
        if k.endswith("kv_b_proj.weight"):
            both = f.read(k).reshape(HEADS, NOPE + VALUE, LATENT)
            add(new + "self_attn.k_proj.weight", [HEADS, NOPE, LATENT], 0, [(None, lambda x=both[:, :NOPE]: x)])
            add(new + "self_attn.v_proj.weight", [HEADS, VALUE, LATENT], 8, [(None, lambda x=both[:, NOPE:]: x)])
        else: add(name, shape, 8 if f.head[k]["dtype"] == "F8_E4M3" or k.endswith("eh_proj.weight") else 0, [(None, lambda k=k: f.read(k))])
    for part in ("gate_proj", "up_proj", "down_proj"):
        one = f"{old}mlp.experts.{{}}.{part}.weight"
        add(f"{new}mlp.switch_mlp.{part}.weight", [experts] + f.head[one.format(0)]["shape"], 4, [(i, lambda k=one.format(i): f.read(k)) for i in range(experts)])

    _, head, size = header(tensors, 0, 1, 0)
    outs = []
    for r in range(o.ranks):
        folder = os.path.join(o.out, f"rank{r}") if o.ranks > 1 else o.out
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "model-draft.safetensors")
        entries, h, payload = header(tensors, r, o.ranks, len(head) + size)
        fd = os.open(path + ".part", os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
        os.write(fd, h)
        os.ftruncate(fd, len(h) + payload)
        outs.append((path, fd, len(h), entries))
    kinds = {n: (dt, sh) for n, dt, sh in tensors}

    def one(name, bits, row, get):
        x, off = get(), 0.0
        if bits:
            *ys, off = quantize(np.ascontiguousarray(x), bits)
            base = name.rsplit(".", 1)[0]
            ys = zip((base + ".weight", base + ".scales", base + ".biases"), ys)
        else: ys = [(name, np.ascontiguousarray(x, np.float32) if name.endswith(KEEP_F32) else to_bf16(x))]
        for n, y in ys:
            dt, shape = kinds[n]
            ax = cut_axis(n, shape) if o.ranks > 1 else None
            y = np.ascontiguousarray(y)
            y = y.view(np.uint8).reshape(y.shape[:-1] + (-1,))
            for r, (_, fd, base_at, entries) in enumerate(outs):
                z = y
                if ax is not None:
                    a = ax - (row is not None)
                    w = y.shape[a] // o.ranks
                    z = y[(slice(None),) * a + (slice(r * w, (r + 1) * w),)]
                z = np.ascontiguousarray(z)
                lo, hi = entries[n]["data_offsets"]
                at = lo + (row or 0) * z.size
                assert at + z.size <= hi and (row is not None or z.size == hi - lo), n
                data = memoryview(z.reshape(-1))
                while data:
                    k = os.pwrite(fd, data, base_at + at)
                    data, at = data[k:], at + k
        return name, bits, off

    worst = {}
    with cf.ThreadPoolExecutor(10) as pool:
        for d in cf.as_completed([pool.submit(one, *w) for w in work]):
            name, bits, off = d.result()
            if bits: worst.setdefault(bits, []).append((off, name))
    for path, fd, _, _ in outs:
        os.fsync(fd)
        os.close(fd)
        os.rename(path + ".part", path)
        print(path, os.path.getsize(path) / 1e9, "GB")
    for bits, xs in sorted(worst.items()):
        print(f"{bits} bits: {len(xs)} matrices, off by {100 * sum(x for x, _ in xs) / len(xs):.2f}% on average, {100 * max(xs)[0]:.2f}% at worst ({max(xs)[1]})")


if __name__ == "__main__": main()
