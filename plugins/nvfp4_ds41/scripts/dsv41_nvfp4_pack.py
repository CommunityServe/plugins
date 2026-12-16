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
`weight_file` and `scale_file`. The runner reads that entry first (`src/engram_tables.zig` `resolve`, its oMLX arm): mxfp8 records read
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

`--engram-mxfp4` (numpy; LOSSY) makes a converted DeepSeek pack (above: DeepSeek's own checkpoint, fp8 Engram tables
named in config.json) into a sibling whose two Engram tables are MXFP4, in NVIDIA's 1017 layout
(nvidia/DeepSeek-V4.1-Flash-1017-NVFP4): `layers.<l>.engram.embed.weight` U8 e2m1 pairs [rows, head_dim/2], low
nibble first, beside `.scale` F8_E8M0 [rows, head_dim/32], first in their shard. Half the bytes (1214: 202.8 GB of
fp8 tables become 104.5 GB), so the tables fit in memory beside the weights:

    python3 -I dsv41_nvfp4_pack.py MX_DIR DST_DIR --engram-mxfp4            # convert, then check
    python3 -I dsv41_nvfp4_pack.py MX_DIR DST_DIR --engram-mxfp4 --check    # check an existing DST only

Each 32-group is quantized from its fp8 values, decoded exactly (e4m3 x 2^(e8m0 - 127)), the way MLX's own mxfp4
quantizer (`mx.quantize(..., mode="mxfp4")`, the library the runner dequantizes with) does: the shared scale is
2^ceil(log2(amax / 6)), the smallest power of two that keeps the group's largest magnitude within e2m1's 6 (so no
value clips; the OCP MX rule floor(log2 amax) - 2 clips magnitudes in (6, 8) x 2^X), and each value rounds to the
nearest e2m1 magnitude, ties to even, keeping its sign bit. An all-zero group takes scale byte 0. A scale under e8m0's
smallest (2^-127) holds at it (the values round toward zero); one past its largest (2^127), an fp8 NaN code or a NaN
scale stops the conversion by name. DST is new: every other entry of MX_DIR is an APFS clone (or the same link), the two
table shards are written whole (their other tensors copied byte for byte), the index keeps its names with the new
total_size, and config.json is MX_DIR's without `omlx_deepseek_v41`, so the runner opens the tables
as NVIDIA's (`src/engram_tables.zig` `resolve`, its MXFP4 arm). Reads and writes go in pieces of at most `MAX_IO` (1 GiB). The check
proves every other entry against MX_DIR, every table byte against a second quantization of its rows, and a sample of
rows against the per-value rule. MX_DIR must hold its marker (its own check passed); DST gets a clone of it last, only
after DST's check has passed, so a DST whose conversion or check failed is never served.

`--engram-hint4xl` (numpy; LOSSY) is the same with HINT4XL rows in place of MXFP4: one tensor a table,
`layers.<l>.engram.embed.hint4xl` U8 [rows, 148], L4G16M8-B256F with no rotation (the row format of qwen4_hint8's
n-gram table at 256 values; the runner reads it through `src/engram_tables.zig` `resolve` and decodes it with
`src/engram_hint4xl.zig`): 128 bytes of 4-bit codes (even values in the low nibble), one byte a 16-group naming its
row of TurboNAX's 256-row table g16-m8-v1, an f32 scale; value = bf16_rne(s x TABLE[row][code]). The rows are
quantized by TurboNAX's RTN (563e843, vendored below): nearest level, the best table row per group, the least-squares
scale, its start-scale search. 1214's two tables: 768,022,850 rows x 148 B = 113,667,381,800 B. The index names the
new tensor in place of `.weight` and `.scale`. The check proves the same as for MXFP4, and decodes a sample of rows
against their fp8 values (each row's relative error under 0.02).

    python3 -I dsv41_nvfp4_pack.py MX_DIR DST_DIR --engram-hint4xl [--check] [--gpu=<TurboNAX tools/quantize>]

With --gpu (MLX on Apple silicon) the rows are rounded by TurboNAX's own Metal rounder (formats/gpu_lut.py
`pack_lut_b256f_gpu`, as quantize_hint4l.py --gpu runs it): the same search, summed in f32, a chunk of rows a call;
the shard metadata names the rounder, and `--check` of such a pack takes --gpu too.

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
FLAGS = ("--experts-mxfp4", "--check", "--copy-across-volumes", "--engram-mxfp4", "--engram-hint4xl")  # and --gpu=<dir> with --engram-hint4xl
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
# The runner's text prefix (`weights.load.dsv41_text_prefix`): `engram_tables.resolve` keys a table's entry with it.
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
    `tables` ({layer: shard}), in the form `engram_tables.resolve` reads."""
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
            # DeepSeek's fp8 Engram table: read as stored (`engram_tables.resolve` wants F8_E4M3 and F8_E8M0).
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


def publish(dst, side_src=None):
    """The marker last, in every mode, once that mode's check has passed: `side_src` (a table mode: the source pack's
    marker) cloned in as SIDE_PARTIAL; every regular file of DST on disk, then SIDE_PARTIAL; SIDE_PARTIAL renamed SIDE;
    the folder on disk. DST is a pack nvfp4_ds41 claims only from the rename on."""
    part = os.path.join(dst, SIDE_PARTIAL)
    if side_src is not None:
        subprocess.run(["cp", "-c", side_src, part], check=True)
    for e in sorted(os.listdir(dst)):
        p = os.path.join(dst, e)
        if e != SIDE_PARTIAL and os.path.isfile(p) and not os.path.islink(p):
            fsync_path(p)
    fsync_path(part)
    os.replace(part, os.path.join(dst, SIDE))
    fsync_path(dst)
    print(f"{SIDE}: in place (the check passed): {dst} is a pack nvfp4_ds41 claims", flush=True)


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


# --- Engram tables as MXFP4 (`--engram-mxfp4`) ---

# No single read or write passes this (macOS refuses one syscall past 2 GiB).
MAX_IO = 1 << 30
# Worker processes for the table modes: the box's cores, at most 32.
WORKERS = min(32, os.cpu_count() or 8)
# Rows a worker quantizes at once: 256 MiB of fp8 codes at head_dim 256.
MX4_CHUNK_ROWS = 1 << 20
MX4_META = {"engram_embed_quant": "MXFP4", "engram_embed_block_size": "32", "engram_embed_scale_dtype": "ue8m0",
            "engram_embed_rule": "from fp8: scale 2^ceil(log2(amax/6)), e2m1 round half to even (MLX mxfp4)"}
E2M1_MAG = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def e4m3_exact(b):
    """e4m3 byte `b` as an exact Fraction; None for NaN (0x7F, 0xFF)."""
    from fractions import Fraction

    e, m = (b >> 3) & 15, b & 7
    if e == 15 and m == 7:
        return None
    v = Fraction(m, 8) * Fraction(1, 64) if e == 0 else (1 + Fraction(m, 8)) * Fraction(2) ** (e - 7)
    return -v if b & 0x80 else v


def mx4_exponent(amax):
    """The group exponent for magnitude `amax` > 0 (exact): the smallest k with 6 * 2^k >= amax, i.e. ceil(log2(amax/6))."""
    from fractions import Fraction

    k = 0
    while 6 * Fraction(2) ** k < amax:
        k += 1
    while 6 * Fraction(2) ** (k - 1) >= amax:
        k -= 1
    return k


def e2m1_rne(a):
    """The e2m1 magnitude code (0..7) nearest to `a` >= 0 (exact), ties to the even code, past 6 held at 6."""
    from fractions import Fraction

    best = 0
    for c in range(1, 8):
        da, db = abs(a - Fraction(E2M1_MAG[c])), abs(a - Fraction(E2M1_MAG[best]))
        if da < db or (da == db and c % 2 == 0):
            best = c
    return best


# k over an e4m3 magnitude byte (0x01..0x7E); d = fp8 scale - new scale spans [D_MIN, D_MAX]: k is in [-11, 7], and
# a scale held at 2^-127 leaves d = the fp8 scale byte < 11.
D_MIN, D_MAX = -7, 11
_MX4 = None


def mx4_tables():
    """(K [128]: k per magnitude byte, 0 for byte 0; Q [D_MAX - D_MIN + 1, 128]: the e2m1 code of magnitude byte x
    2^d), built from the exact per-value rule."""
    global _MX4
    if _MX4 is None:
        import numpy as np
        from fractions import Fraction

        K = np.zeros(128, np.int32)
        Q = np.zeros((D_MAX - D_MIN + 1, 128), np.uint8)
        for b in range(1, 127):
            K[b] = mx4_exponent(e4m3_exact(b))
        for d in range(D_MIN, D_MAX + 1):
            for b in range(127):
                Q[d - D_MIN, b] = e2m1_rne(e4m3_exact(b) * Fraction(2) ** d)
        _MX4 = (K, Q)
    return _MX4


def engram_mxfp4(codes, scales):
    """fp8 Engram rows (`codes` uint8 [n, D] e4m3, `scales` uint8 [n, D/32] e8m0) as MXFP4: (uint8 [n, D/2] e2m1
    pairs, low nibble first; uint8 [n, D/32] e8m0), and the number of groups whose scale held at 2^-127."""
    import numpy as np

    K, Q = mx4_tables()
    n, dim = codes.shape
    g = codes.reshape(n, dim // 32, 32)
    mag = g & 0x7F
    if (mag == 0x7F).any():
        r = int(np.argwhere((mag == 0x7F).any(-1))[0][0])
        raise SystemExit(f"row {r}: an fp8 NaN code; no MXFP4 value stands for it")
    if (scales == 255).any():
        r = int(np.argwhere(scales == 255)[0][0])
        raise SystemExit(f"row {r}: an fp8 NaN scale (e8m0 0xFF)")
    amax = mag.max(-1)
    s = scales.astype(np.int32)
    b = np.where(amax == 0, 0, s + K[amax])
    if (b > 254).any():
        r = int(np.argwhere(b > 254)[0][0])
        raise SystemExit(f"row {r}: the MXFP4 scale passes e8m0's largest, 2^127")
    held = int(((b < 0) & (amax > 0)).sum())
    b = np.maximum(b, 0)
    d = np.where(amax == 0, 0, s - b)
    if (d < D_MIN).any() or (d > D_MAX).any():
        raise SystemExit(f"a group exponent step outside [{D_MIN}, {D_MAX}]; the e4m3 range allows none")
    c = Q[(d - D_MIN)[..., None], mag] | ((g & 0x80) >> 4)
    c = c.reshape(n, dim)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8), b.astype(np.uint8), held


def pread_all(fd, n, at, limit=MAX_IO):
    """`n` bytes of `fd` from `at`, read in pieces of at most `limit`."""
    out = bytearray(n)
    mv = memoryview(out)
    got = 0
    while got < n:
        k = os.preadv(fd, [mv[got : got + min(limit, n - got)]], at + got)
        if k <= 0:
            raise SystemExit(f"short read at {at + got}")
        got += k
    return out


def pwrite_all(fd, data, at, limit=MAX_IO):
    """`data` written to `fd` at `at`, in pieces of at most `limit`."""
    mv = memoryview(data)
    put = 0
    while put < len(mv):
        k = os.pwrite(fd, mv[put : put + min(limit, len(mv) - put)], at + put)
        if k <= 0:
            raise SystemExit(f"short write at {at + put}")
        put += k


def _nocache(fd):
    if sys.platform == "darwin":
        __import__("fcntl").fcntl(fd, 48, 1)


# --- HINT4XL rows (`--engram-hint4xl`) ---
# Vendored from TurboNAX (davidtai/turbonax) origin/quantize/standard-recipe 563e843, unchanged in what it computes:
# tools/quantize/quantize_ple_ngram.py (`_assign`, `_start_scale`, `_scale_search`, `RTN_ALPHAS`: nearest level, the best
# table row per 16-group, the least-squares scale, its start-scale search), formats/block_lut.py
# (`nearest_level_tables`, `_get_sym_pos_tables`), formats/block_lm16.py (`LM16_SIGMA_SCALE`), formats/common.py
# (`bf16_round`); the 256-row table src/hint4l/lut_g16_m8_v1.npy (g16-m8-v1, tools/quantize/hint_spec.py), its bytes
# below. HINT4XL was chosen by comparing these table formats' KLD on the release.

H4XL_ROW = 148  # 128 bytes of codes, 16 selectors, an f32 scale (src/engram_hint4xl.zig)
H4XL_LUT_SHA256 = "5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc"
H4XL_LUT_HEX = "ecf1f4f7f9fbfdff01030507090c0f14ebf0f4f6f9fbfdff010305070a0c1015ebf0f3f6f9fbfdff010305070a0d1015eaf0f3f6f9fbfdff010305070a0d1016eaeff3f6f8fbfdff010305080a0d1116eaeff3f6f8fbfdff010305080a0d1116e9eff2f6f8fbfdff010305080a0e1117e9eef2f5f8fafdff010306080b0e1217e8eef2f5f8fafdff010306080b0e1218e8eef2f5f8fafdff010306080b0e1218e7eff2f5f8fafdff010306080a0f1319e7edf1f5f7fafcff010406090b0f1319e7edf1f4f7fafcff010406090c0f1319e6ecf1f4f7f9fcff010406090c0f141ae6ecf1f4f7fafcff010406090c0f141ae6ecf0f3f6fafdff020407080b11141ce5ecf0f4f7fafcff010406090c10141be6ebf0f2f6fafcfe0103070a0e10151be3ebf1f3f6f9fdff0105070a0d0f151ce5ebeff3f6f9fcff0104070a0d11151de3eaeff3f6f9fcff0104070a0d11161de3eaeff3f6f9fcff0104070a0d11161de2eaeff2f6f9fcff0104070a0e12161ee2e9eef1f6f9fcff0104070a0e12181ee2e8edf2f6f9fcff0104070a0e12171cdfe9eef2f5f9fcff0104070b0e12171fe1e8eef2f5f9fcff0104080b0e12191fe0e8edf1f5f8fcff0104080b0f131820e0e8edf0f5f8fbfe0205080b0f131820e0e6edf1f5f8fbfe0205080b0f131b20dfe7edf1f5f8fbfe0105080b0f121922dfe7ecf1f5f8fbfe0205080b0f141921dee6ecf1f4f8fbfe0205080c0f141a22dee6ecf0f4f8fbfe0205080c10141a22dde6edf0f4f8fbfe0205080c0f131a25dde6ebf0f4f8fbfe0205080c10161a23dde2ebf0f4f7fbfe0205090c10151b23dce5ebf0f4f7fbfe0205090c10151b27dce5ebeff4f7fbfe0205090c11151b24dbe4eaeff3f7fbfe0205090d11161c25dbe4eaeff3f7fbfe0205090d11161c25dbe4eaeff3f7fbfe0205090d11161c25dae3eaeff3f7fbfe0205090d11161d26dae3e8eef3f7fbfe0205090d12171d24d7e4e9eef3f7fafe0206090d12171d27dce2e9eef2f7fafe0206090e12171e27d8e2e9eef2f6fafe02060a0e12171e28d8e2e7eef2f6fafe02060a0e12191e28d9e0e8edf2f6fafe02060a0e13182027d7e1e8edf2f6fafe02060a0e13181f2dd4e1e8edf2f6fafe02060a0e13181f27d6e0e5edf2f6fafe02060a0e1319202ad6e0e7edf1f6fafe02060a0f1319202ad7e0e7ecf1f6fafe02060a0f14192029d4e1e7ecf1f6fafe02060a0f1419202cd7dee6ecf1f6fafe02060a0f141a222bd4dfe6ecf1f5fafe02060b0f141a212cd4dfe6ecf1f5fafe02060b0f141a212cd3dee6ecf1f5fafe02060b0f141a2231d3dee5ebf0f5fafe02060b10151b222dd3dee5ebf0f5fafe02060b10151b222dd2dde5ebf0f5f9fe02070b10151b262ed2dae5ebf0f5f9fe02070b10151b232ed1dee4ebf0f5f9fe02070b10151c222fd2dce4eaf0f5f9fe02070b10171c242bcadce4eaf0f5f9fe02070b10161c2431d0dce4eaeff4f9fe02070c11161c2230d1dae2eaeff4f9fe02070c11161e262ed0dbe3ebeff4f9fe02070c11151d2535d3dbe3e8eff4f9fe02070c11181d2531cedae4e9eff4f9fe02070c11171c2632cedae0e9eff4f9fe02070c111720262fcedae2e9eff4f9fe02070c11171e2632cdd8e2e9eef4f9fe02070c12161e2a33cfd7e2e7eef4f9fe02070c12191e2731ccdadfe8eef4f9fe02070c12181f2634ccdbe1e8eef3f9fe02070d12181f2534cbd8e1e8eef3f9fe02070d12181f2c35cbd8e1e8eef3f8fe02080d12181f2835c9d8dfe7eef3f8fd03080d1219212831ccd4e0e7edf3f8fd03080d1419202934cad7e0e7edf3f8fd03080d1319202936c8d9e0e7edf3f8fd03080d1319202738ced6dde7edf3f8fd03080d1319232a35c9d6dfe7edf3f8fd03080d1319212a37c3d7dfe6edf3f8fd03080d131a21293bcad3dfe6edf2f8fd03080e131a212d36c7d6dce6ecf2f8fd03080e141a222939c7d5dee6ecf2f8fd03080e141a222b39c6d4dfe7ecf2f8fd03080e1419212c40c6d4dfe4ecf2f8fd03080e141c212c3ac9d4dce5ecf2f8fd03080e141b252c38c5d1dde5edf2f8fd03080e131b23323bc5d3dde5ecf2f8fd03080e141b232d3bbdd3dde5ebf2f8fd03080e151b232a3dc4d4dbe3ebf2f7fd03090e151d252c3cc7d0dce4ebf1f7fd03090f151c243039c1d5dee4ebf1f7fd03090f151c232e43c3cddce4ebf1f7fd03090f151c242c3dc2d1d9e5ebf1f7fd03090f151b252f3ec3d1dbe1ebf1f7fd03090f151f252f39c0d3dbe3eaf1f7fd03090f171d252d40c2cedce3eaf1f7fd03090f161d24323ec6d0d8e3eaf1f7fd03090f161d28303bb9d1dae4eaf1f7fd03090f161c262f45c2cadae1eaf1f7fd03090f161f26333ebdcfdbe2eaf0f7fd030910161e253143bfd0d8e2eaf0f7fd030910161e29303fbeced9e2e7f0f7fd030910191e273242beced9e4e9f0f7fd030910171e273242beced9dfe9f0f7fd030910171e273242b9cdd8e1e9f0f8fd030810172128333dc4cdd8e1e9f0f5fd030b10171f283340b8cfd9e1e9f0f6fd030a10171f27314bbccdd8e1e9f0f6fd030a10171f283344c1ccd6e1e8f0f6fd030a10181f2a3741bbced7dee8eef6fd030a111821293245bbccd7e0e8eff6fd030a111820293445bac7d9e0e8eff6fd030a111820273746bfcbd4e0e8eff6fd030a1118202c353fb4cdd6e1e8eff6fd030a11181f2a334abfc9d6dee9eff6fd030a1117222a3944bbcad6dde5eff6fd030a111b212a3644b8ccd3dfe6eff6fd030a1119212d3448bcc7d3dfe7eff6fd030a1119212d3944b1c9d5dfe7eff6fd030a1119202b3753b7cbd5dce7eef6fd030a1219222b354eb8c6d5dce7eef6fd030a1219222b3c48bbc9d5e1e8f0f7fb0009101c242a384fadcad1dee7edf4fb040a141b222c394ab1cad6e0e7eff5ff040a1319252e3646b5c2d1dde8eff7ff060c121a212c3846b9c4d0dbe8eff6fc050b1218242f3a49b4c4d6dfe5eef8fe050b101c232a354cb8c4d4e0e7edf6fc01081319242c384ab2c8d2dce7f0f5fd040c121b232e3f4ab3c6d1dae2ecf5fb030e151a202f374cb2c8cfdde4ebf7fe040e141e272f394cb2c3d4dee4ecf2fa030e161c252e374db8c4d0dae5ebf8ff040b151b242d3b50acbfd3dbe6ecf5fb030c121c262e394fb6c7d2dbe2edf4fd060c151c24313e52b6c1d0dee4ebf6fe060d1319272e3e52b4bfd4dce4eff7fc020b121a232d414facc1cfdae3f0f8ff060b111a22333b50adc6cedbe7eef7ff060e141d272f4055aec1d2dce2e9f2fc020c141f272e4053aec3cfdbe2edf7ff040b151c28303c4ab1bdcedde6eef4fa060d161c24323c53a6c0ccdde5ecf3fd030c121b262e404da8c4d1dce6eef5fc070f151f28344251b1c4ced7e1e9f3f9020a141b29304352adbccddae0eaf1fa0109141c27364351b0c3ced9e1edf2fa060d131a25344059b2c2cbd6e4ebf5fb0209131e24343f54acc4cedbe2e9f6fe060f141b28343e56a6c0cfd6e2ecf3fd070e162027323c58a6c3cddae0e9f3f9040d161c2633425bb1bdcbd6e5ecf6fd040a151d29303d5aaac0cdd7e1eaf5fc030a151c26324857aabacbdae4ecf5fb020913202b314251acbacdd5e4eef5fb050c172028354454a1bdcadbe4ebf2fd040a161e2536435aaabecbd6e2e8f1fc070f171d27314859a0c0cedae1e9f4fa010d151e26374261a8c0cdd8dfedf4fb030c131d2c37455ba1bec9d7dfe9f2fb040a152129353f55acbcc7d9e3e9f0fd030f161e2b323f5eafbec7d4e0ebf6fe050e151c2a3346619fb8c8d4e1ebf6fd070f171e2a3a4755a8bdc8d3deeaf1f9010c151f2a38435aa6b6cfd9e1ecf3ff050b131f2c344657a3b5cdd6e2e8f1fa041017202d35415daab8c7d5e2e9f5fc050e16202e36495fa1bec8d3dee7f2f90410192229344860a6b5ccd5e0eaf3ff060c181f2a384c59a2b7cbd5e2ebf3fe060f1a222d394367a3bbccd7dee8f2fa010f191f2a3c495fa7b7cbd7e0e7f2fb020a15242c3a486398b4c9d6dfeaf4fd061016202a3742609cbbc9d3dfeaf1fa010e172129354a69a3b2c8d7e1e9f2fa020f17212f3b4e5ba4b7c6d3dcecf3fa080e142129394d5ba3bac6d1dce7f0fe050c19212f3b4e6092b6c5d5dee9f4fc020e17232e3d48589bb7c5d2dcebf5fb040d1424303a445e9abcc8d2dde9f0fd08101a232f374d5ca3bac3d4dee8f4fc070f16232c3944619cb2c6d2dce8f2fe050d1721313a46649fb8c3d5e0e7f1f904111822313d47589ab8c3d1dee8eff9070d16242e3e4864a0b8c6d2dfe7f3fb040c18222e3c506f9faec0d4deeaf2fb030b16242f3a4a669ab2c1d3e0e7f1fb030e1b242c3a476da1b2c7d0dbe6f1f8060d1b252e3d505f9bb0c0d0e1eaf1fb07111621303d4f6899b6c0d0dbe5f4fb020e16202e3d496799acc5cedce5f3fb081218202b3b4d64a0b2c4ced9e7eff9020d1b262f3b4e6895b1c6cfdce9f2fa06111827333e4b5e89b2c5d1dbe9f3f9021017272e394d6797acc6d2ddeaf4fe06101b25323f4d6890b8c6d1dee6f0fb030c18262e3f516599b2c6d2d9e6f0f8030c19222e3d576990b4becddbeaf3fc04101723303c4d729caebeccd8e7effc060e1723334252629bb4c0cbdae8f1f8080f1922323f4c6d99a9bdcddee8f3fd08101b26303d54709cabc4d1dee7effc040e1a272f434e6b91aabfd2dbe7eff908111a2335404a6f90aebdcddce5f0f8030d1b232e3c566395aec0ccdae8f4fe060d17263240526992a3c4d2dce6f3fd040c1c27324557718da8bfced8e5f0fd070e18233043506d95adc1d2dde5eff8070f1724303c4e778eb5c0cedae6f2fb06101c2835424e7097adbecadae6f2fb030e1b273645556a95b5c0cfd8e4eef9070f1c263145516689a6c2d0dbe8f1f8020e19243445507995a3beccdae3f0fb05131e26353f4c6c9bacbeced9e5f1f908111c2b3746586993b0bacbdce7eef805131b253443587394adbdc9d7e2eef9070f1d26363f596f8ca7bcd0dbe3eef8020f1d2a3640526d88b5c1cbd7e8f1fe050f18293442567295a9b9ccdbe7f1f904111e293740567b8badb9c7d6e7f2f9040d1d2732475a698cb0bbccdbe2f0fe08111e28354759748dafbcc7dbe6effa06121d2b324a587281a8b9cfd8e7f1fa04131d273744547781aabdcad6e3ecfb050e1925384550758eacbacdd8e2eff9040f1a2636495f6f91a2b7cedae2edf709121a2a354559748ba0bcc9dae5f2fa07101f2b3a475b7086a7b7c6d7e7eef808101c2531445b7887abb5cdd7e7f1f90811202a3549577691a5bdc6d6e0f1fa040e1f273a465371899fb6d0dae4f1fa07121c263742557f8aa9b6cad9e2f2fa050e1e273b44507789a9b6c5d5e1f1fd05101c2834415c7b88a7b6c9d7e4ecf707101a2b394c5a7f90a6bdc8d4e0ecfd050e1a263749597f8aa7b6c8d7e1eef704131c2d3a436a7f90a0bdc7d5e3edf708111f28344b5d7f81a7beccdae5f1fd09141d2a343f617781b1bfcdd8e2f0fa03101f2a3b4c5a7f81a0bac5d4e1effc0914212e3d4a567481a8b6c3d5e5f1f805121e2e3849567881a7b3c8d4dfecf8050f202b3c45697c8b9abfc9d8e2eefc0515212c3b4a5f7f859ab9cbd6e1f0fc07111e2c3752647a81a5b9c4d5e2f0fa070f1b29344e5e7681a2b0c9d6e5edfd07142029364f5f7f81a4b1c8d1e3edfa05101a2c3e4a5e76819cb1cadae5eff908101c2a3a46657f89a2b3c3d1e1eff909131e2b3b45657f"
LM16_SIGMA_SCALE = 2.7326 / 127.0
H4XL_RTN_ALPHAS = (0.90, 1.00, 1.10)
H4XL_META = {"engram_embed_quant": "HINT4XL", "engram_embed_format": "L4G16M8-B256F", "engram_embed_lut": "g16-m8-v1",
             "engram_embed_lut_sha256": H4XL_LUT_SHA256, "engram_embed_rotation": "none",
             "engram_embed_rule": "from fp8: TurboNAX 563e843 quantize_ple_ngram RTN (nearest level, best table row per 16, least-squares scale, start-scale search 0.90/1.00/1.10)"}
_H4XL = None


def h4xl_tables():
    """The table (int8 [256, 16]) and what `_h4_assign` reads of it, as TurboNAX's `Fmt` builds them."""
    global _H4XL
    if _H4XL is None:
        import hashlib
        import numpy as np

        raw = bytes.fromhex(H4XL_LUT_HEX)
        if hashlib.sha256(raw).hexdigest() != H4XL_LUT_SHA256:
            raise SystemExit("the HINT4XL table's bytes are not g16-m8-v1")
        lut = np.frombuffer(raw, np.int8).reshape(256, 16)
        l8 = lut.astype(np.int16)
        sym = bool(np.all(l8[:, 8:] > 0) and np.all(l8[:, :8] == -l8[:, 15:7:-1]) and np.all(np.diff(l8[:, 8:], axis=1) > 0))
        t = {"lut": lut, "sym": sym}
        if sym:
            x_rep = np.arange(256, dtype=np.float32) * np.float32(0.5) + np.float32(0.25)
            pos_cb = lut[:, 8:].astype(np.float32)
            t["pos_idx"] = np.argmin(np.abs(x_rep[None, :, None] - pos_cb[:, None, :]), axis=-1).astype(np.uint8)
            t["pos_q"] = np.take_along_axis(pos_cb, t["pos_idx"], axis=1).astype(np.float32)
        centers = -128.0 + 0.5 * np.arange(512) + 0.25
        lut_f = lut.astype(np.float64)
        t["near_idx"] = np.argmin(np.abs(centers[None, :, None] - lut_f[:, None, :]), axis=-1).astype(np.uint8)
        t["near_q32"] = np.take_along_axis(lut_f, t["near_idx"].astype(np.intp), axis=1).astype(np.float32)
        _H4XL = t
    return _H4XL


def _h4_assign(b, h, scale, t):
    """quantize_ple_ngram `_assign`, also returning each value's code: (q f32 [R, G, 16], sel u8 [R, G], s [R, 1, 1],
    codes u8 [R, G, 16])."""
    import numpy as np

    bn = b / scale
    best_e = np.full(b.shape[:2], np.inf, dtype=np.float32)
    best_m = np.zeros(b.shape[:2], dtype=np.uint8)
    if t["sym"]:
        a = np.abs(bn)
        key = np.clip(np.ceil(a * np.float32(2.0)) - np.float32(1.0), 0, 255).astype(np.uint8)
        for m in range(t["lut"].shape[0]):
            d = a - t["pos_q"][m][key]
            e = np.einsum("rgk,rgk->rg", d * h, d)
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_m = np.where(better, np.uint8(m), best_m)
        qpos = t["pos_q"][best_m[:, :, None], key]
        q = np.where(bn <= 0, -qpos, qpos).astype(np.float32)
        pidx = t["pos_idx"][best_m[:, :, None], key]
        codes = np.where(bn <= 0, np.uint8(7) - pidx, np.uint8(8) + pidx).astype(np.uint8)
    else:
        kbin = np.clip(np.floor((bn + np.float32(128.0)) * np.float32(2.0)), 0, 511).astype(np.intp)
        for m in range(t["lut"].shape[0]):
            d = bn - t["near_q32"][m][kbin]
            e = np.einsum("rgk,rgk->rg", d * h, d)
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_m = np.where(better, np.uint8(m), best_m)
        q = t["near_q32"][best_m[:, :, None].astype(np.intp), kbin]
        codes = t["near_idx"][best_m[:, :, None].astype(np.intp), kbin]
    num = np.sum(h * b * q, axis=(1, 2), dtype=np.float64)
    den = np.maximum(np.sum(h * q * q, axis=(1, 2), dtype=np.float64), 1e-20)
    s = np.maximum(num / den, 1e-20).astype(np.float32).reshape(-1, 1, 1)
    return q, best_m, s, codes


def _h4_start_scale(b):
    import numpy as np

    rms = np.sqrt(np.mean(b * b, axis=2))
    return (np.maximum(np.max(rms, axis=1), np.float32(1e-20)) * np.float32(LM16_SIGMA_SCALE)).reshape(-1, 1, 1)


def _h4_scale_search(b, h, alphas, t):
    """quantize_ple_ngram `_scale_search`: two assign passes per start multiple, each row's least h-weighted error."""
    import numpy as np

    s0 = _h4_start_scale(b)
    best = None
    for alpha in alphas:
        q, m, s, c = _h4_assign(b, h, s0 * np.float32(alpha), t)
        q, m, s, c = _h4_assign(b, h, s, t)
        err = np.sum(h * (b - q * s) ** 2, axis=(1, 2), dtype=np.float64)
        if best is None:
            best = [q, m, s, err, c]
        else:
            w = err < best[3]
            best[0] = np.where(w[:, None, None], q, best[0])
            best[1] = np.where(w[:, None], m, best[1])
            best[2] = np.where(w[:, None, None], s, best[2])
            best[3] = np.where(w, err, best[3])
            best[4] = np.where(w[:, None, None], c, best[4])
    return best[0], best[1], best[2], best[4]


def fp8_rows(codes, scales):
    """fp8 Engram rows decoded exactly (f64), as f32 (the HINT4XL quantizer's input, as in the comparison)."""
    import numpy as np

    n, dim = codes.shape
    if ((codes & 0x7F) == 0x7F).any():
        raise SystemExit(f"row {int(np.argwhere(((codes & 0x7F) == 0x7F).any(-1))[0][0])}: an fp8 NaN code")
    if (scales == 255).any():
        raise SystemExit(f"row {int(np.argwhere(scales == 255)[0][0])}: an fp8 NaN scale (e8m0 0xFF)")
    lut = np.array([float(e4m3_exact(b)) if (b & 0x7F) != 0x7F else 0.0 for b in range(256)])
    x = (lut[codes].reshape(n, dim // 32, 32) * np.ldexp(1.0, scales.astype(np.int64) - 127)[..., None]).reshape(n, dim)
    return x.astype(np.float32)


def engram_hint4xl(codes, scales):
    """fp8 Engram rows (`codes` uint8 [n, 256] e4m3, `scales` uint8 [n, 8] e8m0) as HINT4XL rows, uint8 [n, 148]."""
    import numpy as np

    n, dim = codes.shape
    if dim != 256:
        raise SystemExit(f"HINT4XL rows are 256 values; this table's are {dim}")
    t = h4xl_tables()
    b = fp8_rows(codes, scales).reshape(n, 16, 16)
    _q, m, s, c = _h4_scale_search(b, np.ones((1, 16, 16), np.float32), H4XL_RTN_ALPHAS, t)
    c = c.reshape(n, 256).astype(np.uint8)
    out = np.empty((n, H4XL_ROW), np.uint8)
    out[:, :128] = c[:, 0::2] | (c[:, 1::2] << 4)
    out[:, 128:144] = m.astype(np.uint8)
    out[:, 144:148] = np.asarray(s.reshape(n), dtype="<f4").view(np.uint8).reshape(n, 4)
    return out


def hint4xl_decode(rows):
    """HINT4XL rows (uint8 [n, 148]) -> bf16 bits uint16 [n, 256]: bf16_rne(f32(s) * f32(TABLE[sel][code]))."""
    import numpy as np

    lut = h4xl_tables()["lut"]
    n = rows.shape[0]
    idx = np.empty((n, 256), np.intp)
    idx[:, 0::2] = rows[:, :128] & 15
    idx[:, 1::2] = rows[:, :128] >> 4
    sel = np.repeat(rows[:, 128:144].astype(np.intp), 16, axis=1)
    s = np.ascontiguousarray(rows[:, 144:148]).view("<f4").reshape(n).astype(np.float32)
    v = (s[:, None] * lut[sel, idx].astype(np.float32)).astype(np.float32)
    u = v.view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


# `--gpu=<TurboNAX tools/quantize>`: the HINT4XL rows rounded on the GPU by TurboNAX's own Metal rounder
# (formats/gpu_lut.py `pack_lut_b256f_gpu`, the one quantize_hint4l.py runs with --gpu): the same rule (nearest level,
# the best table row per 16-group, the least-squares scale, the start-scale search 0.90/1.00/1.10, two passes),
# summed in f32 on the GPU where the CPU rounder sums in f64. Rows are 256-value blocks, so a chunk of table rows is
# one call. Set by `use_gpu`; None: the CPU rounder above.
_GPU = None


def use_gpu(tnx_quantize):
    """TurboNAX's gpu_lut from the checkout's tools/quantize `tnx_quantize`; returns its sha256."""
    global _GPU
    import hashlib

    sys.path.insert(0, tnx_quantize)
    from formats import gpu_lut

    gpu_lut._require_gpu()
    _GPU = gpu_lut
    return hashlib.sha256(open(gpu_lut.__file__, "rb").read()).hexdigest()


_E4M3_F32 = None


def fp8_rows32(codes, scales):
    """`fp8_rows` in f32 throughout: each value one f32 product of an e4m3 value and a power of two, so it is the
    exact product rounded once, as `fp8_rows`' f64 product cast to f32 is."""
    global _E4M3_F32
    import numpy as np

    if _E4M3_F32 is None:
        _E4M3_F32 = np.array([float(e4m3_exact(b)) if (b & 0x7F) != 0x7F else 0.0 for b in range(256)], np.float32)
    n, dim = codes.shape
    if ((codes & 0x7F) == 0x7F).any():
        raise SystemExit(f"row {int(np.argwhere(((codes & 0x7F) == 0x7F).any(-1))[0][0])}: an fp8 NaN code")
    if (scales == 255).any():
        raise SystemExit(f"row {int(np.argwhere(scales == 255)[0][0])}: an fp8 NaN scale (e8m0 0xFF)")
    e = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127).astype(np.float32)
    return (_E4M3_F32[codes].reshape(n, dim // 32, 32) * e[..., None]).reshape(n, dim)


def engram_hint4xl_gpu(codes, scales):
    """`engram_hint4xl` rounded on the GPU (`use_gpu`): uint8 [n, 148]."""
    import numpy as np

    n, dim = codes.shape
    if dim != 256:
        raise SystemExit(f"HINT4XL rows are 256 values; this table's are {dim}")
    x = fp8_rows32(codes, scales)
    c, m, s, _q = _GPU.pack_lut_b256f_gpu(x, group_size=16, lut=h4xl_tables()["lut"], passes=2, alphas=H4XL_RTN_ALPHAS,
                                          outer_blk=256)
    out = np.empty((n, H4XL_ROW), np.uint8)
    out[:, :128] = c
    out[:, 128:144] = m.T
    out[:, 144:148] = np.ascontiguousarray(s.reshape(n), dtype="<f4").view(np.uint8).reshape(n, 4)
    return out


# --- the table formats this section writes ---

class TableFmt:
    """One output format of the fp8 Engram tables: its tensors, its encoder and its shard metadata."""

    def __init__(self, key, label, tensors, encode, meta, flag, chunk_rows, recheck_every):
        self.key, self.label, self.tensors, self.encode, self.meta, self.flag = key, label, tensors, encode, meta, flag
        # Rows a worker encodes at once (its memory), and which chunks the check quantizes again: every one, or every
        # `recheck_every`-th from a seeded start plus each table's first and last (HINT4XL's 256-row search costs
        # about 35 s a million rows on 24 workers; the whole table again would double a seven-hour conversion).
        self.chunk_rows, self.recheck_every = chunk_rows, recheck_every


def _mx4_tensors(wk, sk, rows, dim):
    if dim % 64:
        raise SystemExit(f"{wk}: head_dim {dim} is not whole e2m1 pairs of 32-groups")
    return [(wk, "U8", [rows, dim // 2]), (sk, "F8_E8M0", [rows, dim // 32])]


def _mx4_encode(codes, scales):
    w, s, held = engram_mxfp4(codes, scales)
    return [w, s], held


def _h4xl_tensors(wk, sk, rows, dim):
    if dim != 256:
        raise SystemExit(f"{wk}: HINT4XL rows are 256 values, this table's are {dim}")
    return [(wk[: -len("weight")] + "hint4xl", "U8", [rows, H4XL_ROW])]


def _h4xl_encode(codes, scales):
    return [engram_hint4xl_gpu(codes, scales) if _GPU is not None else engram_hint4xl(codes, scales)], 0


FORMATS = {
    "mxfp4": TableFmt("mxfp4", "MXFP4", _mx4_tensors, _mx4_encode, MX4_META, "--engram-mxfp4", MX4_CHUNK_ROWS, 1),
    "hint4xl": TableFmt("hint4xl", "HINT4XL", _h4xl_tensors, _h4xl_encode, H4XL_META, "--engram-hint4xl", 1 << 17, 32),
}


def _chunk_read(job):
    """A job's fp8 rows: (codes uint8 [n, D], scales uint8 [n, D/32])."""
    import numpy as np

    key, sp, s_w, s_s, dp, outs, dim, r0, r1, write, limit = job
    g = dim // 32
    n = r1 - r0
    fs = os.open(sp, os.O_RDONLY)
    try:
        _nocache(fs)
        codes = np.frombuffer(pread_all(fs, n * dim, s_w + r0 * dim, limit), np.uint8).reshape(n, dim)
        scales = np.frombuffer(pread_all(fs, n * g, s_s + r0 * g, limit), np.uint8).reshape(n, g)
    finally:
        os.close(fs)
    return codes, scales


def _chunk_put(job, arrs, held):
    """A job's encoded rows written (`write`) or compared with what the new shard holds: (r0, held, rows that differ)."""
    import numpy as np

    key, sp, s_w, s_s, dp, outs, dim, r0, r1, write, limit = job
    n = r1 - r0
    fd = os.open(dp, os.O_WRONLY if write else os.O_RDONLY)
    try:
        _nocache(fd)
        bad = np.zeros(n, bool)
        for a, (at, per) in zip(arrs, outs):
            if write:
                pwrite_all(fd, np.ascontiguousarray(a).tobytes(), at + r0 * per, limit)
            else:
                have = np.frombuffer(pread_all(fd, n * per, at + r0 * per, limit), np.uint8).reshape(n, per)
                bad |= (have != np.ascontiguousarray(a).view(np.uint8).reshape(n, per)).any(-1)
        return r0, held, int(bad.sum())
    finally:
        os.close(fd)


def table_chunk(job):
    """Rows [r0, r1) of one table: read from the fp8 shard, encoded, and written (`write`) or compared with what the
    new shard holds. Returns (r0, groups held at 2^-127, rows that differ)."""
    codes, scales = _chunk_read(job)
    arrs, held = FORMATS[job[0]].encode(codes, scales)
    return _chunk_put(job, arrs, held)


def own_tables(mx):
    """The converted pack `mx`'s fp8 Engram tables from its config.json entry: [(layer, shard, weight key, scale key)]."""
    cfg = json.load(open(os.path.join(mx, "config.json")))
    ent = cfg.get("omlx_deepseek_v41", {}).get("engram_tables") if isinstance(cfg.get("omlx_deepseek_v41"), dict) else None
    if not isinstance(ent, dict) or not ent:
        raise SystemExit(f"{mx}/config.json: no omlx_deepseek_v41.engram_tables (not a converted DeepSeek pack with fp8 tables)")
    out = []
    for name, e in sorted(ent.items()):
        m = ENGRAM_RE.match(e.get("weight_key", ""))
        if (not name.startswith(TEXT_PREFIX) or not m or e.get("bits") is not None or e.get("scale_file") != e.get("weight_file")
                or e.get("scale_key") != e["weight_key"][: -len("weight")] + "scale"):
            raise SystemExit(f"{name}: not an fp8 table entry this converter wrote: {e}")
        out.append((int(m.group(1)), e["weight_file"], e["weight_key"], e["scale_key"]))
    return out


def table_shard_plan(h, layer, wk, sk, fmt):
    """The new shard's header from the fp8 shard's `h`: `fmt`'s table tensors first, then every other tensor in its
    order; [(key, source tensor)] of those to copy; (rows, dim)."""
    found = engram_tables({k: v for k, v in h.items() if k in (wk, sk)}, f"layer {layer}'s shard")
    rows, dim = found[layer]
    hdr = {}
    off = 0
    for k, dt, shape in fmt.tensors(wk, sk, rows, dim):
        size = shape[0] * shape[1]
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}
        off += size
    rest = sorted(((k, v) for k, v in h.items() if k not in (wk, sk, "__metadata__")), key=lambda kv: kv[1]["data_offsets"][0])
    for k, v in rest:
        a, b = v["data_offsets"]
        if (off - a) % 8:
            raise SystemExit(f"{k}: would move by {off - a} B, off its 8-byte alignment ({rows} table rows)")
        hdr[k] = dict(v, data_offsets=[off, off + b - a])
        off += b - a
    hdr["__metadata__"] = dict(h.get("__metadata__") or {"format": "pt"}, **fmt.meta)
    if fmt.key == "hint4xl":
        hdr["__metadata__"]["engram_embed_rounder"] = (
            "TurboNAX formats/gpu_lut.py pack_lut_b256f_gpu (f32 sums)" if _GPU is not None else "CPU (f64 sums)")
    return hdr, rest, rows, dim


def header_bytes(hdr):
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    return raw + b" " * (-len(raw) % 8)


def table_config(mx):
    cfg = json.load(open(os.path.join(mx, "config.json")))
    return {k: v for k, v in cfg.items() if k != "omlx_deepseek_v41"}


def table_weight_map(wm, tables, fmt):
    """The index's weight_map with each fp8 table's names replaced by `fmt`'s."""
    out = dict(wm)
    for layer, shard, wk, sk in tables:
        names = [k for k, _, _ in fmt.tensors(wk, sk, 2, 256)]
        for k in (wk, sk):
            out.pop(k, None)
        for k in names:
            out[k] = shard
    return dict(sorted(out.items()))


def _table_jobs(mx, dst, tables, fmt, write, chunk_rows, limit):
    jobs = []
    for layer, shard, wk, sk in tables:
        sp, dp = os.path.join(mx, shard), os.path.join(dst, shard)
        sn, sh = read_header(sp)
        dn, dh = read_header(dp)
        rows, dim = sh[wk]["shape"]
        sw, ss = 8 + sn + sh[wk]["data_offsets"][0], 8 + sn + sh[sk]["data_offsets"][0]
        outs = [(8 + dn + dh[k]["data_offsets"][0], shape[1]) for k, _, shape in fmt.tensors(wk, sk, rows, dim)]
        for r0 in range(0, rows, chunk_rows):
            jobs.append((fmt.key, sp, sw, ss, dp, outs, dim, r0, min(rows, r0 + chunk_rows), write, limit))
    return jobs


def _run(jobs, workers):
    if jobs and jobs[0][0] == "hint4xl" and _GPU is not None:
        return _run_gpu(jobs)
    workers = min(workers, len(jobs))
    if workers <= 1:
        return [table_chunk(j) for j in jobs]
    from multiprocessing import Pool

    with Pool(workers) as pool:
        return list(pool.imap_unordered(table_chunk, jobs, chunksize=1))


def _run_gpu(jobs, ahead=8):
    """`jobs` with their rows encoded on the GPU (`--gpu`) in this process, in order: up to `ahead` chunks read and
    written on threads around the encode."""
    from concurrent.futures import ThreadPoolExecutor

    out = []
    with ThreadPoolExecutor(8) as io:
        reads = {i: io.submit(_chunk_read, jobs[i]) for i in range(min(ahead, len(jobs)))}
        puts = []
        for i, job in enumerate(jobs):
            codes, scales = reads.pop(i).result()
            if i + ahead < len(jobs):
                reads[i + ahead] = io.submit(_chunk_read, jobs[i + ahead])
            arrs, held = FORMATS[job[0]].encode(codes, scales)
            puts.append(io.submit(_chunk_put, job, arrs, held))
            while len(puts) > ahead:
                out.append(puts.pop(0).result())
        out.extend(p.result() for p in puts)
    return out


def convert_engram(mx, dst, fmt, workers=WORKERS, chunk_rows=None, limit=MAX_IO, across=False):
    chunk_rows = chunk_rows or fmt.chunk_rows
    tables = own_tables(mx)
    if not os.path.isfile(os.path.join(mx, SIDE)) or os.path.lexists(os.path.join(mx, SIDE_PARTIAL)):
        raise SystemExit(f"{mx}: no {SIDE}, or a {SIDE_PARTIAL} beside it: not a pack whose check passed. Convert it again")
    if os.path.lexists(dst):
        raise SystemExit(f"{dst}: exists; {fmt.flag} writes a new pack folder")
    idx = json.load(open(os.path.join(mx, "model.safetensors.index.json")))
    shards = {t[1] for t in tables}
    if len(shards) != len(tables):
        raise SystemExit("two Engram tables in one shard; this converter writes one table a shard")
    plans = {}
    for layer, shard, wk, sk in tables:
        n, h = read_header(os.path.join(mx, shard))
        plans[shard] = (n, h, wk, sk) + table_shard_plan(h, layer, wk, sk, fmt)
    # Every other regular file of MX_DIR is an APFS clone (the marker too, by `publish`): across volumes `cp -c` copies
    # it whole, as in the base mode.
    if not across:
        dvol = volume_of(nearest_dir(dst))
        for e in sorted(os.listdir(mx)):
            sp = os.path.join(mx, e)
            if e.startswith(".") or e in shards or os.path.islink(sp) or not os.path.isfile(sp):
                continue
            if volume_of(sp) != dvol:
                raise SystemExit(f"{dst}: not on the volume of {sp}; every other file of {mx} is an APFS clone, and across "
                                 "volumes `cp -c` copies it whole (hundreds of GB). Put DST on MX_DIR's volume, or pass "
                                 "--copy-across-volumes to accept the full copies")
    os.makedirs(dst)
    # Every other entry: an APFS clone, or the same link. The marker comes last, after the check (`run_table_mode`).
    for e in sorted(os.listdir(mx)):
        if e.startswith(".") or e in shards or e in ("config.json", "model.safetensors.index.json", SIDE, SIDE_PARTIAL):
            continue
        sp, dp = os.path.join(mx, e), os.path.join(dst, e)
        if os.path.islink(sp):
            t = os.readlink(sp)
            os.symlink(t if os.path.isabs(t) else os.path.join(mx, t), dp)
        elif os.path.isfile(sp):
            subprocess.run(["cp", "-c", sp, dp], check=True)
        else:
            raise SystemExit(f"{sp}: a directory; this converter clones files and links only")
    total = idx.get("metadata", {}).get("total_size", 0)
    for shard, (n, h, wk, sk, hdr, rest, rows, dim) in plans.items():
        sp, dp = os.path.join(mx, shard), os.path.join(dst, shard)
        raw = header_bytes(hdr)
        size = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
        fd = os.open(dp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            pwrite_all(fd, struct.pack("<Q", len(raw)) + raw, 0, limit)
            os.ftruncate(fd, 8 + len(raw) + size)
            src = os.open(sp, os.O_RDONLY)
            try:
                _nocache(src)
                _nocache(fd)
                for k, v in rest:
                    a, b = v["data_offsets"]
                    at = hdr[k]["data_offsets"][0]
                    for p in range(0, b - a, 64 << 20):
                        q = min(b - a, p + (64 << 20))
                        pwrite_all(fd, pread_all(src, q - p, 8 + n + a + p, limit), 8 + len(raw) + at + p, limit)
            finally:
                os.close(src)
        finally:
            os.close(fd)
        total += sum(nbytes(hdr[k]) for k, _, _ in fmt.tensors(wk, sk, rows, dim)) - nbytes(h[wk]) - nbytes(h[sk])
        print(f"{shard}: header and {len(rest)} other tensors written ({rows} rows of {dim})", flush=True)
    held = 0
    for _, h_, _ in _run(_table_jobs(mx, dst, tables, fmt, True, chunk_rows, limit), workers):
        held += h_
    print(f"Engram tables: {len(tables)} written as {fmt.label}, {held} groups held at scale 2^-127", flush=True)
    meta = dict(idx.get("metadata", {}), total_size=total, engram_tables=f"{fmt.key} (dsv41_nvfp4_pack.py {fmt.flag})")
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": meta, "weight_map": table_weight_map(idx["weight_map"], tables, fmt)}, f, indent=2)
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(table_config(mx), f, indent=2)
        f.write("\n")
    print(f"config.json: written, without omlx_deepseek_v41 (the tables open as {fmt.label})", flush=True)


def check_engram(mx, dst, fmt, workers=WORKERS, chunk_rows=None, limit=MAX_IO, sample=1024, recheck_every=None):
    chunk_rows = chunk_rows or fmt.chunk_rows
    recheck_every = recheck_every or fmt.recheck_every
    import hashlib
    from fractions import Fraction

    tables = own_tables(mx)
    shards = {t[1] for t in tables}
    cp = os.path.join(dst, "config.json")
    if os.path.islink(cp) or not os.path.isfile(cp) or json.load(open(cp)) != table_config(mx):
        raise SystemExit(f"{cp}: not {mx}'s config.json without omlx_deepseek_v41")
    sidx = json.load(open(os.path.join(mx, "model.safetensors.index.json")))
    didx = json.load(open(os.path.join(dst, "model.safetensors.index.json")))
    if didx["weight_map"] != table_weight_map(sidx["weight_map"], tables, fmt):
        raise SystemExit("the index's weight_map is not the source's with the tables' names replaced")
    # The marker is not compared: a new DST has none until `publish`, and a finished one holds MX_DIR's.
    ea = sorted(e for e in os.listdir(mx) if not e.startswith(".") and e not in (SIDE, SIDE_PARTIAL))
    eb = sorted(e for e in os.listdir(dst) if not e.startswith(".") and e not in (SIDE, SIDE_PARTIAL))
    if ea != eb:
        raise SystemExit(f"entries differ: only new {sorted(set(eb) - set(ea))}, only source {sorted(set(ea) - set(eb))}")

    def sha(p):
        hh = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""):
                hh.update(c)
        return hh.hexdigest()

    n_link = n_clone = 0
    for e in ea:
        if e in shards or e in ("config.json", "model.safetensors.index.json"):
            continue
        sp, dp = os.path.join(mx, e), os.path.join(dst, e)
        if os.path.islink(sp):
            t = os.readlink(sp)
            if not os.path.islink(dp) or os.readlink(dp) != (t if os.path.isabs(t) else os.path.join(mx, t)):
                raise SystemExit(f"{e}: not the source's link")
            n_link += 1
            continue
        if os.path.islink(dp) or os.path.getsize(sp) != os.path.getsize(dp):
            raise SystemExit(f"{e}: not a copy of the source's file")
        if e.endswith(".safetensors") and os.path.getsize(sp) > MAX_IO:
            (na, ha), (nb, hb) = read_header(sp), read_header(dp)
            if na != nb or ha != hb:
                raise SystemExit(f"{e}: header differs")
            keys = [k for k in ha if k != "__metadata__"]
            for k in random.Random(1234).sample(keys, min(4, len(keys))):
                if not same_bytes(sp, na, ha[k], dp, nb, hb[k]):
                    raise SystemExit(f"{e}: {k} bytes differ")
        elif sha(sp) != sha(dp):
            raise SystemExit(f"{e}: sha256 differs")
        n_clone += 1
    total = sidx.get("metadata", {}).get("total_size", 0)
    for layer, shard, wk, sk in tables:
        sp, dp = os.path.join(mx, shard), os.path.join(dst, shard)
        sn, sh = read_header(sp)
        dn, dh = read_header(dp)
        want, rest, rows, dim = table_shard_plan(sh, layer, wk, sk, fmt)
        if dh != want:
            raise SystemExit(f"{shard}: header is not the {fmt.label} plan")
        if (8 + dn) % 8:
            raise SystemExit(f"{shard}: data does not start 8-byte aligned")
        if os.path.getsize(dp) != 8 + dn + max(v["data_offsets"][1] for k, v in dh.items() if k != "__metadata__"):
            raise SystemExit(f"{shard}: size is not its header's")
        for k, v in rest:
            if not same_bytes(sp, sn, v, dp, dn, dh[k]):
                raise SystemExit(f"{shard}: {k} bytes differ from the source's")
        names = [k for k, _, _ in fmt.tensors(wk, sk, rows, dim)]
        total += sum(nbytes(dh[k]) for k in names) - nbytes(sh[wk]) - nbytes(sh[sk])
        rng = random.Random(4321 + layer)
        g = dim // 32
        picks = sorted({0, rows - 1, *(rng.randrange(rows) for _ in range(sample))})
        fs, fd = os.open(sp, os.O_RDONLY), os.open(dp, os.O_RDONLY)
        try:
            if fmt.key == "mxfp4":
                # A sample of rows (the first, the last, random ones) against the per-value rule, value by value.
                for r in picks:
                    c = pread_all(fs, dim, 8 + sn + sh[wk]["data_offsets"][0] + r * dim)
                    s = pread_all(fs, g, 8 + sn + sh[sk]["data_offsets"][0] + r * g)
                    w = pread_all(fd, dim // 2, 8 + dn + dh[wk]["data_offsets"][0] + r * (dim // 2))
                    t = pread_all(fd, g, 8 + dn + dh[sk]["data_offsets"][0] + r * g)
                    for j in range(g):
                        vals = [e4m3_exact(x) for x in c[32 * j : 32 * j + 32]]
                        amax = max(abs(v) for v in vals)
                        bj = 0 if amax == 0 else max(0, s[j] + mx4_exponent(amax))
                        if t[j] != bj:
                            raise SystemExit(f"{wk} row {r} group {j}: scale byte {t[j]}, the rule gives {bj}")
                        for i, (x, v) in enumerate(zip(c[32 * j : 32 * j + 32], vals)):
                            code = e2m1_rne(abs(v) * Fraction(2) ** (s[j] - bj)) | ((x & 0x80) >> 4)
                            got = (w[16 * j + i // 2] >> (4 * (i % 2))) & 15
                            if got != code:
                                raise SystemExit(f"{wk} row {r} group {j} value {i}: code {got}, the rule gives {code}")
                what = "per value"
            else:
                # A sample of rows decoded against their fp8 values: each row's relative error under 0.02 (the
                # comparison's largest over two million rows was 0.0075).
                import numpy as np

                hk = names[0]
                worst = 0.0
                for r in picks:
                    c = np.frombuffer(pread_all(fs, dim, 8 + sn + sh[wk]["data_offsets"][0] + r * dim), np.uint8).reshape(1, dim)
                    s = np.frombuffer(pread_all(fs, g, 8 + sn + sh[sk]["data_offsets"][0] + r * g), np.uint8).reshape(1, g)
                    row = np.frombuffer(pread_all(fd, H4XL_ROW, 8 + dn + dh[hk]["data_offsets"][0] + r * H4XL_ROW), np.uint8).reshape(1, H4XL_ROW)
                    x = fp8_rows(c, s).astype(np.float64)
                    v = (hint4xl_decode(row).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                    sx = float((x * x).sum())
                    rel = float(((v - x) ** 2).sum()) / sx if sx > 0 else 0.0
                    worst = max(worst, rel)
                    if rel >= 0.02:
                        raise SystemExit(f"{hk} row {r}: relative error {rel:.4f}")
                what = f"decoded, worst relative error {worst:.4f}"
        finally:
            os.close(fs)
            os.close(fd)
        print(f"check: {shard}: header, {len(rest)} other tensors and {len(picks)} sampled rows ({what}) right", flush=True)
    if didx.get("metadata", {}).get("total_size") != total:
        raise SystemExit(f"index total_size {didx.get('metadata', {}).get('total_size')}, the tensors sum to {total}")
    jobs = _table_jobs(mx, dst, tables, fmt, False, chunk_rows, limit)
    n_jobs = len(jobs)
    if recheck_every > 1:
        first = {}
        for i, j in enumerate(jobs):
            first.setdefault(j[1], []).append(i)
        start = random.Random(2468).randrange(recheck_every)
        keep = {i for idx in first.values() for i in (idx[0], idx[-1])} | set(range(start, len(jobs), recheck_every))
        jobs = [jobs[i] for i in sorted(keep)]
    rows_checked = sum(j[8] - j[7] for j in jobs)
    bad = held = 0
    for _, h_, b_ in _run(jobs, workers):
        bad += b_
        held += h_
    if bad:
        raise SystemExit(f"{bad} table rows differ from a second quantization of their fp8 rows")
    every = "every table row" if len(jobs) == n_jobs else f"{rows_checked} table rows ({len(jobs)} chunks: each table's first and last, every {recheck_every}th)"
    print(f"check: {every} equals a second quantization of its fp8 row ({held} groups held at 2^-127); "
          f"{n_clone} entries cloned, {n_link} links kept; config.json and the index right")


def run_table_mode(mx, dst, fmt, workers=WORKERS, across=False):
    """A table mode as the CLI runs it: convert, check, then the marker (MX_DIR's) placed last by `publish`."""
    convert_engram(mx, dst, fmt, workers=workers, across=across)
    check_engram(mx, dst, fmt, workers=workers)
    publish(dst, side_src=os.path.join(mx, SIDE))


def convert_engram_mxfp4(mx, dst, **kw):
    return convert_engram(mx, dst, FORMATS["mxfp4"], **kw)


def check_engram_mxfp4(mx, dst, **kw):
    return check_engram(mx, dst, FORMATS["mxfp4"], **kw)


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
        if f not in FLAGS and not f.startswith("--gpu="):
            raise SystemExit(f"{f}: not a flag of this converter ({', '.join(FLAGS)})")
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    table_modes = [f for f in FORMATS.values() if f.flag in flags]
    gpu = [f[len("--gpu="):] for f in flags if f.startswith("--gpu=")]
    if table_modes:
        if len(table_modes) > 1 or "--experts-mxfp4" in flags:
            raise SystemExit("--engram-mxfp4 and --engram-hint4xl convert an already converted pack: one of them, alone")
        if gpu:
            if table_modes[0].key != "hint4xl":
                raise SystemExit("--gpu rounds HINT4XL rows; --engram-mxfp4 has no GPU path")
            print(f"HINT4XL rows rounded on the GPU: TurboNAX {gpu[0]}/formats/gpu_lut.py sha256 {use_gpu(gpu[0])}", flush=True)
        if "--check" not in flags:
            run_table_mode(args[0], args[1], table_modes[0], across="--copy-across-volumes" in flags)
            return
        if not os.path.isfile(os.path.join(args[1], SIDE)):
            raise SystemExit(f"{args[1]}: no {SIDE}: its conversion did not finish or its check failed. Convert again")
        check_engram(args[0], args[1], table_modes[0])
        return
    if gpu:
        raise SystemExit("--gpu=<TurboNAX tools/quantize>: only with --engram-hint4xl")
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
    publish(args[1])


if __name__ == "__main__":
    main(sys.argv[1:])
