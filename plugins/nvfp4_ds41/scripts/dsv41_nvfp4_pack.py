#!/usr/bin/env python3
"""A DeepSeek-V4.1-Flash checkpoint as a pack the nvfp4_ds41 runner reads, exact: NVIDIA's
DeepSeek-V4.1-Flash-1017-NVFP4, or DeepSeek's own deepseek-ai/DeepSeek-V4.1-Flash-1214 (below; its -1017, the
same format, untested).

Every converted tensor keeps the checkpoint's bytes; only the safetensors headers change, plus one side shard of row scales:

- The fp8 linears (attention, shared experts, the indexer's wq_b, Engram's wkv): F8_E4M3 `.weight` [out, in] with an
  F8_E8M0 `.scale` grid of one scale per 32x32 block. MLX's mxfp8 at group 32 reads the same codes as U32 words
  [out, in/4] beside one e8m0 scale per row and 32 columns: each block's scale repeated over its 32 rows
  (`<base>.scales` U8 [out, in/32], written to `model-mxfp8-scales.safetensors`). The block grid stays in its shard,
  renamed `<base>.block_scale`, so the shard's bytes are untouched.
- The DSpark (mtp.*) routed experts: I8 e2m1 pairs [out, in/2] with an F8_E8M0 `.scale` [out, in/32] are MLX's mxfp4
  at group 32 as stored: the codes as U32 [out, in/8], the scale renamed `.scales` (U8).
- The NVFP4 routed experts (U8 codes, F8_E4M3 `weight_scale` per 16, F32 `weight_scale_2`, `input_scale`) and the
  Engram tables (U8 e2m1 rows, F8_E8M0 `scale` per 32) keep their names; only their 8-bit float dtypes are relabelled
  U8 (the same bytes), which every safetensors reader loads.

DeepSeek's own checkpoints (deepseek-ai/DeepSeek-V4.1-Flash-1214; -1017 untested: `quantization_config` `quant_method` fp8,
`scale_fmt` ue8m0, `expert_dtype` fp4, no ModelOpt `producer`) ship MXFP4 routed experts (I8 e2m1 pairs beside an
F8_E8M0 `.scale` per 32: the rule above) and fp8 Engram tables: `layers.<l>.engram.embed.weight` F8_E4M3
[rows, head_dim] beside `.scale` F8_E8M0 [rows, head_dim/32], both in one shard. Those tables keep their dtypes, and
config.json is written (not linked): the source's plus `omlx_deepseek_v41.engram_tables`, one entry a table, keyed
`language_model.layers.<l>.engram.embed` (the runner's `weights.load.dsv41_text_prefix`), naming the shard as both
`weight_file` and `scale_file`. The runner reads that entry first (`engram.zig` `openRawTable`): mxfp8 records read
in place, billed in their shard. NVIDIA's pack converts exactly as before.

Each shard is an APFS clone of the source's (`cp -c`: no data copied) whose header is rewritten in place at the same
length (padded with spaces), so every tensor keeps its offsets; a shard with no change is a symlink. The index is
written new. Runs on the box that holds the pack, never on a laptop:

    python3 -I dsv41_nvfp4_pack.py SRC_DIR DST_DIR [--experts-mxfp4]      # convert, then check
                                                                          # (--experts-mxfp4: NVIDIA's only)
    python3 -I dsv41_nvfp4_pack.py SRC_DIR DST_DIR --check [--experts-mxfp4]  # check an existing DST only

DST must be on SRC's APFS volume: a rewritten shard is a clone, and across volumes `cp -c` would copy it whole (the
converter refuses; `--copy-across-volumes` accepts the full copies). The claim's marker, the side shard of row scales,
is written under a temporary name and takes its own name only once the check has passed, so a DST whose conversion or
check failed is never served; a run into an existing DST takes the old marker away first.

The converter also writes DSpark's draft vocabulary, this directory's dsv41_draft_vocab.txt, as DST/draft-vocab.txt
(the plugin reads it from the pack; dsv41_draft_vocab.py builds it from a corpus, not from the checkpoint).

The check re-reads DST and proves each converted tensor against SRC (codes byte for byte, every row scale against its
block). It runs after every conversion; `--check` runs it alone and converts nothing.

By default the NVFP4 routed experts stay MLX nvfp4 at group 16 in place (headers only, like the rest): the
codes as U32 [out, in/8], `weight_scale` renamed `<base>.scales` (U8 e4m3 bytes, [out, in/16]). ModelOpt's per-expert
global (`weight_scale_2`, F32, one an expert and projection) leaves the shard header and joins one side shard
(`model-expert-scales.safetensors`) as BF16 [E] a layer and projection, named as the SDK block reads them
(`sdk/quant/nvfp4/modelopt_pack.zig`) under DeepSeek's tree: w1's `layers.L.ffn.experts.gate_proj.expert_scale`
(before the SiLU), w3's `layers.L.ffn.experts.up_proj.expert_scale` (before the swiglu clamp) and w2's
`layers.L.ffn.experts.expert_scale` (on the routing weight). A global that is not finite and positive, or that BF16
does not hold exactly, stops the conversion by name. `input_scale` (activations; MLX's nvfp4 reads bf16 inputs) leaves
the header. Removed tensors stay as unnamed bytes in the clone. The check proves the codes and scales kept their
bytes and every side global equals its source.

`--experts-mxfp4` (numpy) writes the NVFP4 routed experts as MLX mxfp4 at group 32 instead. NVFP4 is in general the
more accurate format (16-value groups and e4m3 scales capture spiky weights); this pack's mxfp4 form is
value-identical to NVIDIA's NVFP4 only because its scales are powers of two: in every 32-group, each 16-half that holds
a nonzero code has e4m3 scale x `weight_scale_2` = the same power of two 2^k, so the codes stay as stored
(U32 [out, in/8]) and `<base>.scales` is k + 127 (e8m0, U8 [out, in/32]). A group that breaks this stops the
conversion by name. A shard that holds experts is written whole rather than cloned: `weight_scale`, `weight_scale_2`
and `input_scale` leave it and the e8m0 scales join it, so its size is what the load holds. The check then
dequantizes every expert both ways and requires every value equal, and compares every other tensor of those shards
byte for byte.
"""

import json
import os
import random
import shutil
import struct
import subprocess
import sys

SIDE = "model-mxfp8-scales.safetensors"
# The side shard until the check passes: the plugin claims a pack by SIDE, so an unchecked DST holds no SIDE.
SIDE_PARTIAL = SIDE + ".partial"
FLAGS = ("--experts-mxfp4", "--check", "--copy-across-volumes")
# DSpark's draft vocabulary: the shipped list beside this script, written into the pack under the name the plugin reads.
DRAFT_VOCAB_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsv41_draft_vocab.txt")
DRAFT_VOCAB = "draft-vocab.txt"
EXPERT_SIDE = "model-expert-scales.safetensors"
# ModelOpt's per-projection global -> the side tensor's name under `layers.L.ffn.experts.` (DeepSeek clamps its SwiGLU:
# the up scale stays apart, the down scale alone rides the routing weight).
GLOBAL_NAMES = {"w1": "gate_proj.expert_scale", "w3": "up_proj.expert_scale", "w2": "expert_scale"}
EXPERT_RE = __import__("re").compile(r"^(layers\.\d+\.ffn\.experts\.\d+\.w[123])\.(weight|weight_scale|weight_scale_2|input_scale)$")
BLOCK = 32
# DeepSeek's own fp8 Engram table: `.weight` F8_E4M3 [rows, head_dim] and `.scale` F8_E8M0 [rows, head_dim/32].
ENGRAM_RE = __import__("re").compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
# The runner's text prefix (`weights.load.dsv41_text_prefix`): `openRawTable` keys a table's entry with it.
TEXT_PREFIX = "language_model."
DTYPE_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "U8": 1, "I8": 1, "U32": 4, "F32": 4, "BF16": 2, "F16": 2, "I32": 4, "I64": 8}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return n, h


def nbytes(t):
    n = DTYPE_BYTES[t["dtype"]]
    for d in t["shape"]:
        n *= d
    return n


def nvfp4_expert(t, k):
    """The expert base `k` names (its codes or a scale) when the shard holds an NVFP4 expert there, else None."""
    m = EXPERT_RE.match(k)
    return m.group(1) if m and m.group(1) + ".weight_scale_2" in t else None


def deepseek_own(cfg):
    """Whether config.json `cfg` is DeepSeek's own fp8 + MXFP4 release (not NVIDIA's ModelOpt export)."""
    qc = cfg.get("quantization_config") if isinstance(cfg, dict) else None
    return (isinstance(qc, dict) and qc.get("quant_method") == "fp8" and qc.get("scale_fmt") == "ue8m0"
            and qc.get("expert_dtype") == "fp4" and "producer" not in qc)


def engram_tables(h, name):
    """DeepSeek's own fp8 Engram tables in shard `name` (header `h`): {layer: (rows, head_dim)}. A table whose weight
    and scale are not both here, or not F8_E4M3 [rows, D] beside F8_E8M0 [rows, D/32], stops by name."""
    parts = {}
    for k, v in h.items():
        m = ENGRAM_RE.match(k)
        if m:
            parts.setdefault(int(m.group(1)), {})[m.group(2)] = v
    out = {}
    for layer, p in sorted(parts.items()):
        if set(p) != {"weight", "scale"}:
            raise SystemExit(f"layers.{layer}.engram.embed: weight and scale not both in {name} (the runner reads one shard a table)")
        w, s = p["weight"], p["scale"]
        if w["dtype"] != "F8_E4M3" or len(w["shape"]) != 2 or w["shape"][1] % BLOCK:
            raise SystemExit(f"layers.{layer}.engram.embed.weight: not F8_E4M3 [rows, a multiple of 32]: {w}")
        rows, dim = w["shape"]
        if s["dtype"] != "F8_E8M0" or s["shape"] != [rows, dim // BLOCK]:
            raise SystemExit(f"layers.{layer}.engram.embed.scale: not F8_E8M0 [{rows}, {dim // BLOCK}]: {s}")
        out[layer] = (rows, dim)
    return out


def engram_config(cfg, tables):
    """config.json for DeepSeek's own pack: `cfg` plus `omlx_deepseek_v41.engram_tables`, one entry a table in
    `tables` ({layer: shard}), in the form `openRawTable` reads."""
    if "omlx_deepseek_v41" in cfg:
        raise SystemExit("config.json: already has omlx_deepseek_v41; this converter writes it")
    entries = {}
    for layer, shard in sorted(tables.items()):
        base = f"layers.{layer}.engram.embed"
        entries[TEXT_PREFIX + base] = {"weight_file": shard, "weight_key": base + ".weight", "scale_file": shard,
                                       "scale_key": base + ".scale", "bias_key": None, "bits": None, "group_size": None}
    return dict(cfg, omlx_deepseek_v41={"version": 1, "engram_tables": entries})


def check_engram_layers(cfg, found):
    """`found` ({layer: (rows, head_dim)}) against the config's Engram layers, rows and head_dim."""
    tc = cfg.get("text_config", cfg)
    if not isinstance(tc, dict):
        raise SystemExit("config.json: text_config is not an object")

    def ints(key, default):
        v = tc.get(key, default)
        if v is None:
            return None
        if not isinstance(v, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in v):
            raise SystemExit(f"config.json: {key} is not a list of non-negative integers: {v!r}")
        return v

    ids = ints("engram_layer_ids", [])
    if len(set(ids)) != len(ids):
        raise SystemExit(f"config.json: engram_layer_ids names a layer twice: {ids}")
    rows_want = ints("engram_num_embeddings", None) or None
    if rows_want is not None and len(rows_want) != len(ids):
        raise SystemExit(f"config.json: engram_num_embeddings has {len(rows_want)} entries for {len(ids)} Engram layers")
    dim_want = tc.get("engram_head_dim")
    if dim_want is not None and (not isinstance(dim_want, int) or isinstance(dim_want, bool) or dim_want <= 0):
        raise SystemExit(f"config.json: engram_head_dim is not a positive integer: {dim_want!r}")
    if sorted(found) != sorted(ids):
        raise SystemExit(f"Engram tables for layers {sorted(found)}, config.json names {ids}")
    for i, layer in enumerate(ids):
        rows, dim = found[layer]
        want = rows_want[i] if rows_want is not None else None
        if (want is not None and rows != want) or (dim_want is not None and dim != dim_want):
            raise SystemExit(f"layers.{layer}.engram.embed: [{rows}, {dim}], config.json says [{want}, {dim_want}]")


def plan_shard(h, mx=False, nv=False, own=False):
    """The shard's new header, the side scales it owes ([(base, out, in, block-scale tensor)]) and, with `mx` or `nv`,
    its NVFP4 experts ([(base, out, in)]). With `own` (DeepSeek's own checkpoint) the fp8 Engram tables keep their
    dtypes."""
    meta = h.get("__metadata__")
    t = {k: v for k, v in h.items() if k != "__metadata__"}
    new = {}
    side = []
    experts = []
    changed = False
    for k, v in t.items():
        v = dict(v)
        if nv and nvfp4_expert(t, k):
            base = nvfp4_expert(t, k)
            if k.endswith(".weight"):
                out, half = v["shape"]
                if v["dtype"] != "U8" or half % 8:
                    raise SystemExit(f"{k}: NVFP4 codes other than U8 pairs in whole 16-groups")
                v["dtype"], v["shape"] = "U32", [out, half // 4]
                new[k] = v
                experts.append((base, out, half * 2))
            elif k.endswith(".weight_scale"):
                out, half = t[base + ".weight"]["shape"]
                if v["dtype"] != "F8_E4M3" or v["shape"] != [out, half * 2 // 16]:
                    raise SystemExit(f"{k}: an NVFP4 scale other than one e4m3 per 16 along the row: {v}")
                v["dtype"] = "U8"
                new[base + ".scales"] = v
            elif k.endswith(".weight_scale_2") and (v["dtype"] != "F32" or v["shape"] not in ([], [1])):
                raise SystemExit(f"{k}: a global scale other than one F32: {v}")
            # weight_scale_2 joins the side shard; input_scale (the activations') is not read.
            changed = True
            continue
        if mx and nvfp4_expert(t, k):
            if k.endswith(".weight"):
                out, half = v["shape"]
                if v["dtype"] != "U8" or half % 16:
                    raise SystemExit(f"{k}: NVFP4 codes other than U8 pairs in whole 32-groups")
                v["dtype"], v["shape"] = "U32", [out, half // 4]
                new[k] = v
                experts.append((k[: -len(".weight")], out, half * 2))
            changed = True
            continue
        if k.endswith(".scale") and k[: -len(".scale")] + ".weight" in t and ".engram.embed." not in k:
            base = k[: -len(".scale")]
            w = t[base + ".weight"]
            if w["dtype"] == "F8_E4M3":
                out, inn = w["shape"]
                if v["dtype"] != "F8_E8M0" or v["shape"] != [-(-out // BLOCK), -(-inn // BLOCK)] or inn % BLOCK:
                    raise SystemExit(f"{k}: an fp8 scale grid other than one e8m0 per 32x32 block: {v}")
                v["dtype"] = "U8"
                new[base + ".block_scale"] = v
                side.append((base, out, inn, base + ".block_scale"))
                changed = True
                continue
            if w["dtype"] in ("I8", "U8"):
                out, half = w["shape"]
                if v["dtype"] != "F8_E8M0" or v["shape"] != [out, half * 2 // BLOCK] or (half * 2) % BLOCK:
                    raise SystemExit(f"{k}: an fp4 scale other than one e8m0 per 32 along the row: {v}")
                v["dtype"] = "U8"
                new[base + ".scales"] = v
                changed = True
                continue
            raise SystemExit(f"{k}: a scale beside a {w['dtype']} weight this converter does not read")
        if k.endswith(".weight") and k[: -len(".weight")] + ".scale" in t and ".engram.embed." not in k:
            out, cols = v["shape"]
            if v["dtype"] == "F8_E4M3":
                if cols % 4:
                    raise SystemExit(f"{k}: fp8 columns not a multiple of 4")
                v["dtype"], v["shape"] = "U32", [out, cols // 4]
            elif v["dtype"] in ("I8", "U8"):
                if cols % 4:
                    raise SystemExit(f"{k}: fp4 bytes not a multiple of 4")
                v["dtype"], v["shape"] = "U32", [out, cols // 4]
            changed = True
            new[k] = v
            continue
        if own and ENGRAM_RE.match(k):
            # DeepSeek's fp8 Engram table: read as stored (`openRawTable` wants F8_E4M3 and F8_E8M0).
            new[k] = v
            continue
        if v["dtype"] in ("F8_E4M3", "F8_E8M0"):
            # NVFP4 expert scales, Engram scales: the same bytes as U8.
            v["dtype"] = "U8"
            changed = True
        new[k] = v
    if meta is not None:
        new["__metadata__"] = meta
    return new, side, changed, experts


def write_header_in_place(path, n, header):
    raw = json.dumps(header, separators=(",", ":")).encode()
    if len(raw) > n:
        raise SystemExit(f"{path}: the new header ({len(raw)} B) is longer than the old ({n} B)")
    raw += b" " * (n - len(raw))
    with open(path, "r+b") as f:
        f.seek(8)
        f.write(raw)


def expand(grid, out, inn):
    """One e8m0 per 32x32 block -> one per row and 32 columns."""
    gc = -(-inn // BLOCK)
    rows = [grid[(r // BLOCK) * gc : (r // BLOCK + 1) * gc] for r in range(out)]
    return b"".join(rows)


def read_tensor(path, n, t):
    """A tensor's bytes, read past the page cache (F_NOCACHE): the experts are hundreds of GB read once."""
    a, b = t["data_offsets"]
    fd = os.open(path, os.O_RDONLY)
    try:
        if sys.platform == "darwin":
            __import__("fcntl").fcntl(fd, 48, 1)
        out = bytearray(b - a)
        mv = memoryview(out)
        got = 0
        while got < len(out):
            k = os.preadv(fd, [mv[got : got + (1 << 30)]], 8 + n + a + got)
            if k <= 0:
                raise SystemExit(f"{path}: short read")
            got += k
        return bytes(out)
    finally:
        os.close(fd)



def same_bytes(pa, na, ta, pb, nb, tb, chunk=256 << 20):
    """Whether tensor `ta` of `pa` and `tb` of `pb` hold the same bytes, compared `chunk` at a time past the page cache:
    a sampled tensor can be an Engram table of 100 GB, more than a whole read should hold in memory."""
    (a0, a1), (b0, b1) = ta["data_offsets"], tb["data_offsets"]
    if a1 - a0 != b1 - b0:
        return False
    fa, fb = os.open(pa, os.O_RDONLY), os.open(pb, os.O_RDONLY)
    try:
        if sys.platform == "darwin":
            __import__("fcntl").fcntl(fa, 48, 1)
            __import__("fcntl").fcntl(fb, 48, 1)
        ba, bb = bytearray(min(chunk, a1 - a0)), bytearray(min(chunk, a1 - a0))
        pos = 0
        while pos < a1 - a0:
            k = min(len(ba), a1 - a0 - pos)
            for fd, buf, at in ((fa, ba, 8 + na + a0 + pos), (fb, bb, 8 + nb + b0 + pos)):
                got = 0
                while got < k:
                    r = os.preadv(fd, [memoryview(buf)[got:k]], at + got)
                    if r <= 0:
                        raise SystemExit(f"{pa if fd == fa else pb}: short read")
                    got += r
            if memoryview(ba)[:k] != memoryview(bb)[:k]:
                return False
            pos += k
        return True
    finally:
        os.close(fa)
        os.close(fb)


E2M1_ZERO = (0, 8)


def mx_scales(job):
    """One NVFP4 expert's mxfp4 scales: k + 127 per 32-group, where every used 16-half's e4m3 scale x global is 2^k."""
    import numpy as np

    path, n, base, codes_t, scale_t, s2_t, out, inn = job
    c = np.frombuffer(read_tensor(path, n, codes_t), np.uint8).reshape(out, inn // 32, 16)
    s = np.frombuffer(read_tensor(path, n, scale_t), np.uint8).reshape(out, inn // 32, 2)
    s2 = np.frombuffer(read_tensor(path, n, s2_t), np.float32)[0]
    S = E4M3[s] * np.float64(s2)
    m, e = np.frexp(S)
    pow2 = m == 0.5
    # a half is used when any of its 16 codes is nonzero (0 and 8 are +-0)
    nz = ((c & 7) != 0) | ((c >> 4 & 7) != 0)
    used = nz.reshape(out, inn // 32, 2, 8).any(-1)
    k = e - 1
    bad = used & ~pow2
    both = used[..., 0] & used[..., 1]
    bad_pair = both & (k[..., 0] != k[..., 1])
    if bad.any() or bad_pair.any():
        raise SystemExit(f"{base}: {int(bad.sum())} halves off a power of two, {int(bad_pair.sum())} pairs at two scales: not mxfp4")
    kk = np.where(used[..., 0], k[..., 0], np.where(used[..., 1], k[..., 1], np.where(pow2[..., 0], k[..., 0], 0)))
    if (kk < -127).any() or (kk > 127).any():
        raise SystemExit(f"{base}: a scale outside e8m0")
    return base, (kk + 127).astype(np.uint8).tobytes()


def e4m3_lut():
    import numpy as np

    out = np.zeros(256)
    for b in range(256):
        e, mt = (b >> 3) & 15, b & 7
        v = np.nan if (e == 15 and mt == 7) else (mt / 8 * 2.0**-6 if e == 0 else (1 + mt / 8) * 2.0 ** (e - 7))
        out[b] = -v if b & 0x80 else v
    return out


E4M3 = None


def mx_init():
    global E4M3
    E4M3 = e4m3_lut()


def write_side(path, tensors, dtype="U8"):
    hdr = {}
    off = 0
    for k, data, shape in tensors:
        hdr[k] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    hdr["__metadata__"] = {"format": "pt"}
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, data, _ in tensors:
            f.write(data)
    return off


def write_compact(sp, n, dp, new, extra):
    """`dp` as a new shard: `new`'s tensors (their data_offsets still the source's) copied from `sp` in order, then
    `extra` [(key, bytes, shape)] U8. Returns the data bytes."""
    hdr = {}
    off = 0
    order = []
    for k, v in new.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        hdr[k] = dict(v, data_offsets=[off, off + b - a])
        order.append((a, b))
        off += b - a
    for k, data, shape in extra:
        hdr[k] = {"dtype": "U8", "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    if "__metadata__" in new:
        hdr["__metadata__"] = new["__metadata__"]
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    nocache = (lambda fd: __import__("fcntl").fcntl(fd, 48, 1)) if sys.platform == "darwin" else (lambda fd: None)
    out = os.open(dp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    src = os.open(sp, os.O_RDONLY)
    try:
        nocache(out)
        nocache(src)
        os.write(out, struct.pack("<Q", len(raw)) + raw)
        buf = bytearray(64 << 20)
        for a, b in order:
            pos, end = 8 + n + a, 8 + n + b
            while pos < end:
                k = os.preadv(src, [memoryview(buf)[: min(len(buf), end - pos)]], pos)
                if k <= 0:
                    raise SystemExit(f"{sp}: short read")
                w = 0
                while w < k:
                    w += os.write(out, memoryview(buf)[w:k])
                pos += k
        for _, data, _ in extra:
            w = 0
            while w < len(data):
                w += os.write(out, memoryview(data)[w:])
    finally:
        os.close(src)
        os.close(out)
    return off


def bf16_bits(v):
    """`v`'s BF16 bits when BF16 holds it exactly, else None."""
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    return None if u & 0xFFFF else u >> 16


def read_global(path, n, t):
    return struct.unpack("<f", read_tensor(path, n, t)[:4])[0]


def global_tensors(found):
    """The side shard's tensors from {(layer, proj): {expert: global}}: BF16 [E] each, every expert present, every global
    finite, positive and exact in BF16."""
    out = []
    for (layer, proj), g in sorted(found.items()):
        name = f"{layer}.ffn.experts.{GLOBAL_NAMES[proj]}"
        if sorted(g) != list(range(len(g))):
            raise SystemExit(f"{name}: experts {sorted(set(range(max(g) + 1)) - set(g))} have no global")
        data = bytearray()
        for e in range(len(g)):
            v = g[e]
            if not (v == v and 0 < v < float("inf")):
                raise SystemExit(f"{layer}.ffn.experts.{e}.{proj}.weight_scale_2: {v} is not a finite positive scale")
            b = bf16_bits(v)
            if b is None:
                raise SystemExit(f"{layer}.ffn.experts.{e}.{proj}.weight_scale_2: {v!r} is not exact in BF16")
            data += struct.pack("<H", b)
        out.append((name, bytes(data), [len(g)]))
    return out


def own_engram(src, shards):
    """DeepSeek's own pack's config.json: the source's plus the Engram tables' entry, each table checked against the
    config ({layer: shard} from the shard headers)."""
    cfg = json.load(open(os.path.join(src, "config.json")))
    found, where = {}, {}
    for name in shards:
        for layer, geo in engram_tables(read_header(os.path.join(src, name))[1], name).items():
            if layer in found:
                raise SystemExit(f"layers.{layer}.engram.embed: in {where[layer]} and {name}")
            found[layer], where[layer] = geo, name
    check_engram_layers(cfg, found)
    return engram_config(cfg, where)


def volume_of(path):
    """The device id of the volume that holds `path`."""
    return os.stat(path).st_dev


def nearest_dir(path):
    """`path`, or its nearest existing parent."""
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return p


def fsync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def convert(src, dst, mx=False, nv=False, own=False, across=False):
    # DST replaces its own entries (each shard name is removed, then cloned or linked from SRC): DST at SRC, or inside
    # it, would delete the source's shards.
    rs, rd = os.path.realpath(src), os.path.realpath(dst)
    if rd == rs or rd.startswith(rs + os.sep):
        raise SystemExit(f"{dst}: is {src} or inside it; the converter writes DST entry by entry and would delete the "
                         "source's shards. Pick a DST outside SRC")
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    shards = sorted(set(idx["weight_map"].values()))
    for name in shards:
        if not os.path.exists(os.path.join(src, name)):
            raise SystemExit(f"{name}: missing in {src}")
    # A rewritten shard is an APFS clone of its source (through any link): across volumes `cp -c` copies it whole.
    dvol = volume_of(nearest_dir(dst))
    if not across:
        for name in shards:
            if volume_of(os.path.join(src, name)) != dvol:
                raise SystemExit(f"{dst}: not on the volume of {os.path.join(src, name)}; a rewritten shard is an APFS clone "
                                 "of its source, and across volumes `cp -c` copies it whole (hundreds of GB). Put DST on "
                                 "SRC's volume, or pass --copy-across-volumes to accept the full copies")
    os.makedirs(dst, exist_ok=True)
    # The claim's marker goes first: until the check passes, DST is not a pack the plugin serves.
    for p in (os.path.join(dst, SIDE), os.path.join(dst, SIDE_PARTIAL)):
        if os.path.lexists(p):
            os.remove(p)
    own_cfg = own_engram(src, shards) if own else None
    weight_map = {}
    side_tensors = []  # (key, bytes, shape)
    found = {}  # (layer, proj) -> {expert: global}, with `nv`
    total = 0
    for name in shards:
        sp = os.path.join(src, name)
        dp = os.path.join(dst, name)
        n, h = read_header(sp)
        new, side, changed, experts = plan_shard(h, mx, nv, own)
        if os.path.lexists(dp):
            os.remove(dp)
        for base, out, inn, bk in side:
            grid = read_tensor(sp, n, h[base + ".scale"])
            side_tensors.append((base + ".scales", expand(grid, out, inn), [out, inn // BLOCK]))
        for base, _, _ in experts if nv else ():
            layer, e, proj = base.rsplit(".", 4)[0], int(base.split(".")[-2]), base.split(".")[-1]
            found.setdefault((layer, proj), {})[e] = read_global(sp, n, h[base + ".weight_scale_2"])
        if experts and mx:
            # Written whole: the NVFP4 scales leave the shard and the mxfp4 scales join it, so it bills what it holds.
            from multiprocessing import Pool

            jobs = [(sp, n, b, h[b + ".weight"], h[b + ".weight_scale"], h[b + ".weight_scale_2"], o, i) for b, o, i in experts]
            with Pool(24, initializer=mx_init) as pool:
                got = dict(pool.map(mx_scales, jobs, chunksize=8))
            extra = [(b + ".scales", got[b], [o, i // BLOCK]) for b, o, i in experts]
            total += write_compact(sp, n, dp, new, extra)
            for k in new:
                if k != "__metadata__":
                    weight_map[k] = name
            for k, _, _ in extra:
                weight_map[k] = name
            print(f"{name}: written whole, {len(side)} fp8 scale grids, {len(experts)} NVFP4 experts as mxfp4", flush=True)
            continue
        if changed:
            subprocess.run(["cp", "-c", sp, dp], check=True)
            write_header_in_place(dp, n, new)
        else:
            os.symlink(sp, dp)
        for k, v in new.items():
            if k == "__metadata__":
                continue
            weight_map[k] = name
            total += nbytes(v)
        print(f"{name}: {'header rewritten' if changed else 'linked'}, {len(side)} fp8 scale grids", flush=True)
    # The side shard: every fp8 linear's row scales.
    off = sum(len(d) for _, d, _ in side_tensors)
    for k, data, shape in side_tensors:
        weight_map[k] = SIDE
        total += len(data)
    write_side(os.path.join(dst, SIDE_PARTIAL), side_tensors)
    print(f"{SIDE}: {len(side_tensors)} row-scale tensors, {off} B (as {SIDE_PARTIAL} until the check passes)", flush=True)
    if nv:
        globals_ = global_tensors(found)
        write_side(os.path.join(dst, EXPERT_SIDE), globals_, "BF16")
        for k, data, _ in globals_:
            weight_map[k] = EXPERT_SIDE
            total += len(data)
        print(f"{EXPERT_SIDE}: {len(globals_)} per-expert global tensors over {len(found) // 3} layers", flush=True)
    meta = dict(idx.get("metadata", {}))
    meta["total_size"] = total
    meta["converted_by"] = "mlx-serve scripts/dsv41_nvfp4_pack.py"
    json.dump({"metadata": meta, "weight_map": dict(sorted(weight_map.items()))}, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
    dv = os.path.join(dst, DRAFT_VOCAB)
    if os.path.lexists(dv):
        os.remove(dv)
    shutil.copyfile(DRAFT_VOCAB_SRC, dv)
    print(f"{DRAFT_VOCAB}: DSpark's draft vocabulary, {len(open(dv).read().split())} ids", flush=True)
    if own:
        cp = os.path.join(dst, "config.json")
        if os.path.lexists(cp):
            os.remove(cp)
        with open(cp, "w") as f:
            json.dump(own_cfg, f, indent=2)
            f.write("\n")
        print(f"config.json: written, {len(own_cfg['omlx_deepseek_v41']['engram_tables'])} fp8 Engram tables named", flush=True)
    # Everything else (config, tokenizer, the reference code) as links.
    for e in os.listdir(src):
        if e in shards or e == "model.safetensors.index.json" or e.startswith(".") or (own and e == "config.json"):
            continue
        dp = os.path.join(dst, e)
        if not os.path.lexists(dp):
            os.symlink(os.path.join(src, e), dp)


def mx_same(job):
    """Every value of one expert: NVIDIA's e2m1 x e4m3 x global against the mxfp4 e2m1 x 2^(scale - 127)."""
    import numpy as np

    sp, on, dp, dn, xp, xn, base, codes_t, dcodes_t, scale_t, s2_t, mx_t, out, inn = job
    c = np.frombuffer(read_tensor(sp, on, codes_t), np.uint8).reshape(out, inn // 32, 16)
    if read_tensor(dp, dn, dcodes_t) != c.tobytes():
        return base, "codes differ"
    s = np.frombuffer(read_tensor(sp, on, scale_t), np.uint8).reshape(out, inn // 32, 2)
    s2 = np.float64(np.frombuffer(read_tensor(sp, on, s2_t), np.float32)[0])
    x = np.frombuffer(read_tensor(xp, xn, mx_t), np.uint8).reshape(out, inn // 32)
    e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    v = e2m1[np.stack([c & 15, c >> 4], -1).reshape(out, inn // 32, 32)]
    nv = v * np.repeat(E4M3[s] * s2, 16, axis=-1)
    mv = v * np.ldexp(1.0, x.astype(np.int64) - 127)[..., None]
    bad = int((nv != mv).sum())
    return base, f"{bad} values differ" if bad else None


def check(src, dst, mx=False, nv=False, own=False, side=SIDE):
    """DST against SRC; `side`: the file that holds the side shard (SIDE_PARTIAL straight after a conversion)."""
    idx = json.load(open(os.path.join(dst, "model.safetensors.index.json")))
    sidx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    if not os.path.isfile(os.path.join(dst, side)):
        if os.path.lexists(os.path.join(dst, SIDE_PARTIAL)):
            raise SystemExit(f"{dst}: holds {SIDE_PARTIAL} and no {SIDE}: its conversion did not finish or its check "
                             "failed. Convert again")
        raise SystemExit(f"{dst}: no {side}; not a pack this converter wrote")
    sn, sh = read_header(os.path.join(dst, side))
    rng = random.Random(1234)
    n_fp8 = n_fp4 = n_relabel = 0
    mx_jobs = []
    sides = {}
    n_nv = 0
    found = {}
    n_engram = 0
    if own:
        # config.json written, not linked: the source's plus exactly the Engram entry the shards call for.
        cp = os.path.join(dst, "config.json")
        if os.path.islink(cp) or not os.path.isfile(cp):
            raise SystemExit(f"{cp}: not a written file")
        want = own_engram(src, sorted(set(sidx["weight_map"].values())))
        if json.load(open(cp)) != want:
            raise SystemExit(f"{cp}: not the source config plus its Engram tables' entry")
    if nv:
        gn, gh = read_header(os.path.join(dst, EXPERT_SIDE))
    for name in sorted(set(sidx["weight_map"].values())):
        on, oh = read_header(os.path.join(src, name))
        nn, nh = read_header(os.path.join(dst, name))
        compact = mx and any(nvfp4_expert(oh, k) for k in oh)
        if on != nn and not compact:
            raise SystemExit(f"{name}: header length moved")
        for k, v in oh.items():
            if k == "__metadata__":
                continue
            if nv and nvfp4_expert(oh, k):
                base = nvfp4_expert(oh, k)
                if k.endswith(".weight") or k.endswith(".weight_scale"):
                    nk = k if k.endswith(".weight") else base + ".scales"
                    want = "U32" if k.endswith(".weight") else "U8"
                    if nk not in nh or nh[nk]["data_offsets"] != v["data_offsets"] or nh[nk]["dtype"] != want or nbytes(nh[nk]) != nbytes(v):
                        raise SystemExit(f"{k}: not kept in place as {nk} ({want})")
                    if idx["weight_map"].get(nk) != name:
                        raise SystemExit(f"{nk}: the index does not name {name}")
                    n_nv += k.endswith(".weight")
                    continue
                if k in nh or k in idx["weight_map"]:
                    raise SystemExit(f"{k}: still named")
                if k.endswith(".weight_scale_2"):
                    layer, e, proj = base.rsplit(".", 4)[0], int(base.split(".")[-2]), base.split(".")[-1]
                    found.setdefault((layer, proj), {})[e] = read_global(os.path.join(src, name), on, v)
                continue
            if mx and nvfp4_expert(oh, k):
                if not k.endswith(".weight"):
                    if k in nh or k in idx["weight_map"]:
                        raise SystemExit(f"{k}: still named")
                    continue
                base = k[: -len(".weight")]
                if nbytes(nh[k]) != nbytes(v) or nh[k]["dtype"] != "U32":
                    raise SystemExit(f"{k}: codes resized")
                xp = os.path.join(dst, idx["weight_map"][base + ".scales"])
                if xp not in sides:
                    sides[xp] = read_header(xp)
                xn, xh = sides[xp]
                out, half = v["shape"]
                if xh[base + ".scales"]["shape"] != [out, half * 2 // BLOCK]:
                    raise SystemExit(f"{base}.scales: shape")
                mx_jobs.append((os.path.join(src, name), on, os.path.join(dst, name), nn, xp, xn, base, v, nh[k],
                                oh[base + ".weight_scale"], oh[base + ".weight_scale_2"], xh[base + ".scales"], out, half * 2))
                continue
            if compact:
                nk = k
                if k.endswith(".scale") and k[:-6] + ".weight" in oh and ".engram.embed." not in k:
                    nk = k[:-6] + (".block_scale" if oh[k[:-6] + ".weight"]["dtype"] == "F8_E4M3" else ".scales")
                if nk not in nh or nbytes(nh[nk]) != nbytes(v) or read_tensor(os.path.join(src, name), on, v) != read_tensor(os.path.join(dst, name), nn, nh[nk]):
                    raise SystemExit(f"{k}: not copied whole into the compact shard")
                if idx["weight_map"].get(nk) != name:
                    raise SystemExit(f"{nk}: the index does not name {name}")
                n_fp8 += nk.endswith(".block_scale")
                continue
            if k.endswith(".scale") and ".engram.embed." not in k and k[:-6] + ".weight" in oh:
                base = k[:-6]
                if oh[base + ".weight"]["dtype"] == "F8_E4M3":
                    nt = nh[base + ".block_scale"]
                    if nt["data_offsets"] != v["data_offsets"]:
                        raise SystemExit(f"{k}: block grid moved")
                    out, inn = oh[base + ".weight"]["shape"]
                    grid = read_tensor(os.path.join(src, name), on, v)
                    rows = read_tensor(os.path.join(dst, side), sn, sh[base + ".scales"])
                    gc = -(-inn // BLOCK)
                    if sh[base + ".scales"]["shape"] != [out, inn // BLOCK] or len(rows) != out * gc:
                        raise SystemExit(f"{base}.scales: shape")
                    for r in range(out):
                        if rows[r * gc : (r + 1) * gc] != grid[(r // BLOCK) * gc : (r // BLOCK + 1) * gc]:
                            raise SystemExit(f"{base}.scales: row {r} is not its block's scale")
                    n_fp8 += 1
                else:
                    nt = nh[base + ".scales"]
                    if nt["data_offsets"] != v["data_offsets"] or nt["dtype"] != "U8":
                        raise SystemExit(f"{k}: fp4 scale moved")
                    n_fp4 += 1
                continue
            nt = nh[k]
            if nt["data_offsets"] != v["data_offsets"] or nbytes(nt) != nbytes(v):
                raise SystemExit(f"{k}: moved or resized")
            if nt["dtype"] != v["dtype"]:
                if own and ENGRAM_RE.match(k):
                    raise SystemExit(f"{k}: relabelled {nt['dtype']}; DeepSeek's fp8 Engram table keeps {v['dtype']}")
                n_relabel += 1
            n_engram += bool(own and k.endswith(".engram.embed.weight"))
            if idx["weight_map"].get(k) != name:
                raise SystemExit(f"{k}: the index does not name {name}")
        # A sample of tensors byte for byte (clones share the blocks; this proves the header kept every offset). A shard
        # linked to its source is the same file: nothing to compare.
        linked = os.path.realpath(os.path.join(dst, name)) == os.path.realpath(os.path.join(src, name))
        keys = [] if compact or linked else [k for k in oh if k != "__metadata__" and not k.endswith(".scale") and k in nh]
        for k in rng.sample(keys, min(4, len(keys))):
            if not same_bytes(os.path.join(src, name), on, oh[k], os.path.join(dst, name), nn, nh[k]):
                raise SystemExit(f"{k}: bytes differ")
    if mx_jobs:
        from multiprocessing import Pool

        with Pool(24, initializer=mx_init) as pool:
            bad = [r for r in pool.imap_unordered(mx_same, mx_jobs, chunksize=8) if r[1]]
        if bad:
            raise SystemExit(f"{len(bad)} experts differ, first {bad[0]}")
    if nv:
        for name, data, shape in global_tensors(found):
            t = gh.get(name)
            if t is None or t["dtype"] != "BF16" or t["shape"] != shape or read_tensor(os.path.join(dst, EXPERT_SIDE), gn, t) != data:
                raise SystemExit(f"{name}: the side global differs from the experts' weight_scale_2")
            if idx["weight_map"].get(name) != EXPERT_SIDE:
                raise SystemExit(f"{name}: the index does not name {EXPERT_SIDE}")
        print(f"check: {n_nv} NVFP4 projections kept as MLX nvfp4 in place, {len(found)} global vectors equal their sources")
    dv = os.path.join(dst, DRAFT_VOCAB)
    if not os.path.isfile(dv) or not all(t.isdigit() for t in open(dv).read().split()):
        raise SystemExit(f"{DRAFT_VOCAB}: missing in {dst} or not decimal token ids")
    same = open(dv, "rb").read() == open(DRAFT_VOCAB_SRC, "rb").read()
    print(f"check: {DRAFT_VOCAB} present, {'the shipped list' if same else 'not the shipped list (a rebuilt one?)'}")
    print(f"check: {n_fp8} fp8 grids expanded exactly, {n_fp4} fp4 scales renamed, {n_relabel} tensors relabelled, "
          f"{len(mx_jobs)} NVFP4 experts equal as mxfp4 value for value, offsets all kept")
    if own:
        print(f"check: {n_engram} fp8 Engram tables kept as F8_E4M3 + F8_E8M0 in place, config.json names each (omlx_deepseek_v41.engram_tables)")


def main(argv):
    flags = [a for a in argv if a.startswith("--")]
    for f in flags:
        if f not in FLAGS:
            raise SystemExit(f"{f}: not a flag of this converter ({', '.join(FLAGS)})")
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    mx = "--experts-mxfp4" in flags
    # DeepSeek's own checkpoint (no NVFP4 experts, no globals): its fp8 Engram tables stay as stored.
    own = deepseek_own(json.load(open(os.path.join(args[0], "config.json"))))
    if own and mx:
        raise SystemExit("--experts-mxfp4: DeepSeek's own checkpoint ships its routed experts as MXFP4 already")
    nv = not mx and not own
    if mx:
        mx_init()
    if "--check" in flags:
        check(args[0], args[1], mx, nv, own)
        return
    convert(args[0], args[1], mx, nv, own, "--copy-across-volumes" in flags)
    check(args[0], args[1], mx, nv, own, SIDE_PARTIAL)
    # On disk before the marker takes its name: what the check read, then the name, then the folder entry.
    for e in (SIDE_PARTIAL, "model.safetensors.index.json", "config.json", EXPERT_SIDE):
        p = os.path.join(args[1], e)
        if os.path.isfile(p) and not os.path.islink(p):
            fsync_path(p)
    os.replace(os.path.join(args[1], SIDE_PARTIAL), os.path.join(args[1], SIDE))
    fsync_path(args[1])
    print(f"{SIDE}: in place (the check passed): {args[1]} is a pack nvfp4_ds41 claims")


if __name__ == "__main__":
    main(sys.argv[1:])
