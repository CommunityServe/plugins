#!/usr/bin/env python3
"""Rewrites a GLM-5.4 GGUF (llama.cpp's Q4_K_M) as the MLX pack this plugin reads, without quantizing again.

usage: from_gguf.py <folder of .gguf files, or host:folder read over ssh> <the release's config.json> <out folder> [--ranks 2]

Q4_K and Q8_0 keep a scale and an offset for every 32 weights, which is MLX's affine format at group 32: the stored
integers are repacked and the scales rounded to BF16. Three kinds change their form:
  - attn_k_b lies the other way round (llama.cpp multiplies by its transpose), so it is written plain, in BF16.
  - token_embd (Q6_K has a scale for every 16 weights) is written plain, in BF16.
  - norms are written in BF16, as released; routers, their bias and the token selector's score weights stay in F32.
A layer is a shard, written under a temporary name and renamed when whole, so a stopped run goes on where it was.
"""
import argparse, concurrent.futures as cf, json, os, re, shlex, struct, subprocess, sys
import numpy as np

INDEX = r'''
import glob,json,struct,sys,os
fm={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"};out={};meta={}
for f in sorted(glob.glob(os.path.join(os.path.expanduser(sys.argv[1]),"*.gguf"))):
    F=open(f,"rb");r=lambda c:struct.unpack("<"+c,F.read(struct.calcsize("<"+c)))[0];st=lambda:F.read(r("Q")).decode("utf8","replace");al=32
    def val(t):
        if t==8:return st()
        if t==9:
            e=r("I");n=r("Q");v=[st() if e==8 else r(fm[e]) for _ in range(n)];return v if n<300 else None
        return r(fm[t])
    assert F.read(4)==b"GGUF";r("I");nt=r("Q");nk=r("Q")
    for _ in range(nk):
        k=st();v=val(r("I"));meta.setdefault(k,v)
        if k=="general.alignment":al=v
    T=[(st(),[r("Q") for _ in range(r("I"))],r("I"),r("Q")) for _ in range(nt)]
    base=(F.tell()+al-1)//al*al
    for n,sh,t,o in T:out[n]=[f,base+o,sh,t]
print(json.dumps({"tensors":out,"meta":meta}))
'''
F32, Q8_0, Q4_K, Q6_K, BF16 = 0, 8, 12, 14, 30
BLOCK = {F32: (1, 4), BF16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), Q6_K: (256, 210)}
P = "language_model.model."
NAMES = {
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q_a": "self_attn.q_a_proj",
    "attn_q_a_norm": "self_attn.q_a_layernorm", "attn_q_b": "self_attn.q_b_proj", "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
    "attn_kv_a_norm": "self_attn.kv_a_layernorm", "attn_k_b": "self_attn.k_proj", "attn_v_b": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "indexer.attn_q_b": "self_attn.indexer.wq_b", "indexer.attn_k": "self_attn.indexer.wk",
    "indexer.k_norm": "self_attn.indexer.k_norm", "indexer.proj": "self_attn.indexer.weights_proj", "ffn_gate_inp": "mlp.gate",
    **{f"ffn_{k}": f"mlp.{k}_proj" for k in ("gate", "up", "down")},
    **{f"ffn_{k}_shexp": f"mlp.shared_experts.{k}_proj" for k in ("gate", "up", "down")},
    **{f"ffn_{k}_exps": f"mlp.switch_mlp.{k}_proj" for k in ("gate", "up", "down")},
}
KEEP_F32 = ("k_norm", "indexer.proj", "ffn_gate_inp", "exp_probs_b")


def rename(n):
    """(shard, name without the leaf, leaf) of a GGUF tensor."""
    if n == "token_embd.weight": return "rest", P + "embed_tokens", "weight"
    if n == "output.weight": return "rest", "language_model.lm_head", "weight"
    if n == "output_norm.weight": return "rest", P + "norm", "weight"
    if m := re.fullmatch(r"loop_gate_(\d+)\.(weight|bias)", n): return "rest", f"{P}loop_damp_gates.{m[1]}", m[2]
    m = re.fullmatch(r"blk\.(\d+)\.(.+)\.(weight|bias)", n)
    layer = f"{P}layers.{m[1]}."
    if m[2] == "exp_probs_b": return int(m[1]), layer + "mlp.gate", "e_score_correction_bias"
    return int(m[1]), layer + NAMES[m[2]], m[3]


def to_bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def q4_k(b):
    """Blocks of 256 weights to MLX's packed integers, scales and offsets, in the same order."""
    r = np.frombuffer(b, np.uint8).reshape(-1, 144)
    d = r[:, :4].copy().view(np.float16).astype(np.float32)
    k, m, x = r[:, 4:8], r[:, 8:12], r[:, 12:16]
    s = np.concatenate([k & 63, (x & 15) | ((k >> 2) & 48)], 1) * d[:, :1]
    z = np.concatenate([m & 63, (x >> 4) | ((m >> 2) & 48)], 1) * -d[:, 1:]
    # 64 weights are 32 bytes: the first 32 in the low halves, the next 32 in the high ones. MLX puts neighbours in a byte.
    p = r[:, 16:].copy().view(np.uint16).reshape(-1, 4, 16)
    q = np.empty((len(r), 4, 2, 16), np.uint8)
    q[:, :, 0] = (p & 0x0F) | ((p >> 4) & 0xF0)
    q[:, :, 1] = ((p >> 4) & 0x0F) | ((p >> 8) & 0xF0)
    return q, to_bf16(s), to_bf16(z)


def q8_0(b):
    r = np.frombuffer(b, np.uint8).reshape(-1, 34)
    s = r[:, :2].copy().view(np.float16).astype(np.float32)
    return r[:, 2:] ^ 0x80, to_bf16(s), to_bf16(-128 * s)


def plain(b, t):
    """The values of a tensor as F32."""
    if t == F32: return np.frombuffer(b, np.float32)
    if t == BF16: return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
    if t == Q8_0:
        r = np.frombuffer(b, np.uint8).reshape(-1, 34)
        return (r[:, 2:].view(np.int8) * r[:, :2].copy().view(np.float16).astype(np.float32)).ravel()
    assert t == Q6_K
    r = np.frombuffer(b, np.uint8).reshape(-1, 210)
    low, high = r[:, :128].reshape(-1, 2, 64), r[:, 128:192].reshape(-1, 2, 32)
    q = np.concatenate([((low[:, :, 32 * (i & 1):32 * (i & 1) + 32] >> 0) & 15 if i < 2 else low[:, :, 32 * (i & 1):32 * (i & 1) + 32] >> 4)
                        | (((high >> (2 * i)) & 3) << 4) for i in range(4)], 2).reshape(-1, 16, 16).astype(np.int16) - 32
    s = r[:, 192:208].view(np.int8) * r[:, 208:].copy().view(np.float16).astype(np.float32)
    return (q * s[..., None]).astype(np.float32).ravel()


class Source:
    def __init__(s, where):
        s.host, s.dir = where.split(":", 1) if ":" in where else (None, where)
        d = json.loads(s.run(["python3", "-c", INDEX, s.dir]))
        s.tensors, s.meta = d["tensors"], d["meta"]

    def cmd(s, a):
        return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", s.host, " ".join(map(shlex.quote, a))] if s.host else a

    def run(s, a):
        return subprocess.run(s.cmd(a), capture_output=True, check=True).stdout

    def stream(s, spans):
        """The bytes of each (file, offset, length), one after another through one connection."""
        code = ("import sys\nfor f,o,n in %r:\n F=open(f,'rb',0);F.seek(o)\n while n:\n  b=F.read(min(n,1<<23));assert b;sys.stdout.buffer.write(b);n-=len(b)" % (spans,))
        return subprocess.Popen(s.cmd(["python3", "-c", code]), stdout=subprocess.PIPE, bufsize=1 << 24)


def layout(n, sh, t):
    """What the pack stores for a GGUF tensor: [(name, dtype, shape)], in the order `convert` gives them."""
    _, base, leaf = rename(n)
    shape = sh[::-1]
    if t in (Q4_K, Q8_0) and "attn_k_b" not in n:
        bits = 4 if t == Q4_K else 8
        g = shape[:-1] + [shape[-1] // 32]
        return [(base + ".weight", "U32", shape[:-1] + [shape[-1] * bits // 32]), (base + ".scales", "BF16", g), (base + ".biases", "BF16", g)]
    if "attn_k_b" in n: shape = [shape[0], shape[2], shape[1]]
    keep = any(k in n for k in KEEP_F32) or re.fullmatch(r"loop_gate_\d+\.bias", n)
    return [(f"{base}.{leaf}", "F32" if keep else "BF16", shape)]


def convert(n, sh, t, b):
    if t in (Q4_K, Q8_0) and "attn_k_b" not in n: return (q4_k if t == Q4_K else q8_0)(b)
    x = plain(b, t)
    if "attn_k_b" in n: x = x.reshape(sh[::-1]).transpose(0, 2, 1)
    return (np.ascontiguousarray(x) if layout(n, sh, t)[0][1] == "F32" else to_bf16(x),)


def cut_axis(name, shape):
    """The axis the ranks share of a pack tensor, as `cutOf` in src/load.zig has it; None when each holds it whole."""
    stem, leaf = name.rsplit(".", 1)
    if leaf not in ("weight", "scales", "biases", "q4k"): return None
    if stem.endswith((".self_attn.k_proj", ".self_attn.v_proj")): return 0
    if stem.endswith(("lm_head", ".self_attn.q_b_proj", ".gate_proj", ".up_proj")): return len(shape) - 2
    return len(shape) - 1 if stem.endswith((".self_attn.o_proj", ".down_proj")) else None


SIZE = {"U32": 4, "F32": 4, "BF16": 2}


def header(tensors, rank, ranks, whole):
    """(entries, header bytes, payload bytes) of a shard holding rank `rank`'s part of `tensors`."""
    entries, at, cut = {}, 0, []
    for name, dt, shape in tensors:
        ax = cut_axis(name, shape) if ranks > 1 else None
        if ax is not None:
            assert shape[ax] % ranks == 0, name
            shape = shape[:ax] + [shape[ax] // ranks] + shape[ax + 1:]
            cut.append(name)
        size = int(np.prod(shape)) * SIZE[dt]
        entries[name] = {"dtype": dt, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    meta = {"format": "mlx"}
    # The marks of `mlx-serve dist-cut`: two Macs compare the size the file would have whole.
    if cut: meta.update({"mlx_serve.tensor_part": f"{rank}/{ranks}", "mlx_serve.tensor_cut": ",".join(cut), "mlx_serve.tensor_whole": str(whole)})
    head = json.dumps({"__metadata__": meta, **entries}).encode()
    head += b" " * (-len(head) % 8)
    return entries, struct.pack("<Q", len(head)) + head, at


def write_shard(src, names, paths, pool):
    """Writes one shard for every rank: `paths` has a file for each, or one for the whole pack."""
    ranks = len(paths)
    tensors = [x for n in names for x in layout(n, *src.tensors[n][2:])]
    _, head, size = header(tensors, 0, 1, 0)
    outs = []
    for r, path in enumerate(paths):
        entries, h, payload = header(tensors, r, ranks, len(head) + size)
        fd = os.open(path + ".part", os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
        os.write(fd, h)
        outs.append((entries, fd, len(h), payload))
    spans, work = [], []
    for n in names:
        f, off, sh, t = src.tensors[n]
        per, size = BLOCK[t]
        whole = int(np.prod(sh)) // per * size
        # Pieces are whole rows, or whole matrices of a bank; what changes its form goes in one.
        rows = 1 if t in (F32, BF16, Q6_K) or "attn_k_b" in n else sh[-1]
        step = max(1, (64 << 20) // (whole // rows))
        spans.append((f, off, whole))
        work += [(n, sh, t, lo, min(step, rows - lo), rows, whole // rows) for lo in range(0, rows, step)]

    def one(n, sh, t, lo, count, rows, b):
        for (name, dt, shape), x in zip(layout(n, sh, t), convert(n, sh, t, b)):
            ax = cut_axis(name, shape) if ranks > 1 else None
            x = x.reshape(-1).view(np.uint8)
            if rows > 1 or ax is not None: x = x.reshape([count if rows > 1 else shape[0]] + shape[1:-1] + [shape[-1] * SIZE[dt]])
            first = lo if rows > 1 else 0
            for r, (entries, fd, base, _) in enumerate(outs):
                y, at = x, first
                if ax == 0:
                    part = shape[0] // ranks
                    y = x[max(0, r * part - first): max(0, (r + 1) * part - first)]
                    at = max(0, first - r * part)
                elif ax is not None:
                    part = x.shape[ax] // ranks
                    y = x[(slice(None),) * ax + (slice(r * part, (r + 1) * part),)]
                if not y.size: continue
                a, z = entries[name]["data_offsets"]
                pos = base + a + (at * (y.size // y.shape[0]) if y.ndim > 1 else 0)
                assert pos + y.size <= base + z, name
                data = memoryview(np.ascontiguousarray(y).reshape(-1))
                while data:
                    k = os.pwrite(fd, data, pos)
                    data, pos = data[k:], pos + k

    p = src.stream(spans)
    pending = set()
    for n, sh, t, lo, count, rows, unit in work:
        b = p.stdout.read(count * unit)
        if len(b) != count * unit: raise EOFError(f"{n}: the source ended early")
        pending.add(pool.submit(one, n, sh, t, lo, count, rows, b))
        if len(pending) >= 6:
            done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for d in done: d.result()
    for d in pending: d.result()
    if p.wait() != 0: raise RuntimeError("the source failed")
    for path, (_, fd, base, payload) in zip(paths, outs):
        os.fsync(fd)
        os.close(fd)
        assert os.path.getsize(path + ".part") == base + payload
        os.rename(path + ".part", path)
    return sum(o[3] for o in outs)


def main():
    ap = argparse.ArgumentParser()
    for x in ("source", "config", "out"): ap.add_argument(x)
    ap.add_argument("--ranks", type=int, default=1, help="write a part for each of this many Macs, in <out>/rank0, <out>/rank1, ...")
    ap.add_argument("--only", help="only these layers, e.g. rest,0,1")
    o = ap.parse_args()
    src = Source(o.source)
    only = [int(x) if x != "rest" else x for x in o.only.split(",")] if o.only else None
    outs = [o.out] if o.ranks == 1 else [os.path.join(o.out, f"rank{r}") for r in range(o.ranks)]
    shards = {}
    for n in src.tensors: shards.setdefault(rename(n)[0], []).append(n)
    order = ["rest"] + sorted(k for k in shards if k != "rest")
    file = {k: f"model-{i + 1:05d}-of-{len(order):05d}.safetensors" for i, k in enumerate(order)}
    owner, total, quant = {}, 0, {"group_size": 32, "bits": 4, "mode": "affine"}
    for k in order:
        for n in shards[k]:
            _, _, sh, t = src.tensors[n]
            parts = layout(n, sh, t)
            for name, dt, shape in parts:
                owner[name] = file[k]
                total += int(np.prod(shape)) * SIZE[dt] // (o.ranks if o.ranks > 1 and cut_axis(name, shape) is not None else 1)
            if t == Q8_0 and len(parts) == 3: quant[parts[0][0][: -len(".weight")]] = {"group_size": 32, "bits": 8}
    config = json.load(open(o.config))
    for d in (config, config.get("text_config", {})): d.pop("quantization_config", None)
    config["quantization"] = quant
    for out in outs:
        os.makedirs(out, exist_ok=True)
        json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=1)
        json.dump({"metadata": {"total_size": total}, "weight_map": owner}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=0)
    print(f"{len(owner)} tensors, {total / 1e9:.1f} GB in {len(order)} shards" + (f" for each of {o.ranks} Macs" if o.ranks > 1 else ""), flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        for k in order:
            paths = [os.path.join(out, file[k]) for out in outs]
            if (only and k not in only) or all(map(os.path.exists, paths)): continue
            print(f"{file[k]} {write_shard(src, shards[k], paths, pool) / 1e9:.2f} GB", flush=True)
    if all(os.path.exists(os.path.join(out, f)) for out in outs for f in file.values()): print("COMPLETE", flush=True)


if __name__ == "__main__": main()
