#!/usr/bin/env python3
"""Stream-convert HF Qwen4-35B-A3B BF16 safetensors into uniform HINT8 (I8-H256-B256F / I8-H256-RF)."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
import numpy as np

MASK64 = (1 << 64) - 1
INV16 = np.float32(1.0 / 16.0)
SCALE_FLOOR = np.float32(1e-20)
MAX_I8 = np.float32(127.0)

# Exact NAX-eligible linear suffixes (quantized in HINT8; everything else stays raw).
ELIGIBLE_2D_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
    ".attn_hyper_connection.input_mix_weight_down.weight",
    ".attn_hyper_connection.input_mix_weight_up.weight",
    ".mlp_hyper_connection.input_mix_weight_down.weight",
    ".mlp_hyper_connection.input_mix_weight_up.weight",
    ".hyper_connection_mixer.input_mix_weight_down.weight",
    ".hyper_connection_mixer.input_mix_weight_up.weight",
    ".ple.key_proj.weight",
    ".ple.value_proj.weight",
    ".fc_embedding.weight",
    ".fc_hidden.weight",
    "lm_head.weight",
)

ELIGIBLE_MOE_SUFFIXES = (
    ".mlp.experts.gate_up_proj",
    ".mlp.experts.down_proj",
)

_SIGN_CACHE: dict[int, np.ndarray] = {}


def splitmix64(k: int) -> int:
    z = (k + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def signs_for_k(k: int) -> np.ndarray:
    if k not in _SIGN_CACHE:
        s = np.empty(k, dtype=np.float32)
        for i in range(k):
            s[i] = 1.0 if (splitmix64(i) & 1) == 0 else -1.0
        _SIGN_CACHE[k] = s
    return _SIGN_CACHE[k]


def rotate_h256(w_f32: np.ndarray) -> np.ndarray:
    """Bit-identical IEEE f32 radix-2 FWHT (H=256) matching turbonax w8a8_block_f64.rotateRow."""
    rows, k = w_f32.shape
    assert k % 256 == 0, f"K={k} must be divisible by 256"
    nb = k // 256
    v = (w_f32 * signs_for_k(k)).reshape(rows, nb, 256)
    for stage in range(8):
        bit = 1 << stage
        pairs = 256 // (2 * bit)
        vr = v.reshape(rows, nb, pairs, 2, bit)
        p = vr[..., 0, :]
        r = vr[..., 1, :]
        v = np.stack((p + r, p - r), axis=-2).reshape(rows, nb, 256)
    return v * INV16


def quantize_hint8_2d(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (q [N, K] int8, scales f32): scales is [N] for K==256 (RF) else [K//256, N] (B256F)."""
    n, k = w_f32.shape
    rot = rotate_h256(w_f32)  # [N, K//256, 256]
    amax = np.max(np.abs(rot), axis=-1)
    s = np.maximum(amax / MAX_I8, SCALE_FLOOR).astype(np.float32)
    inv = (np.float32(1.0) / s).astype(np.float32)
    q = np.clip(np.rint(rot * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(n, k)
    if k == 256:
        return q, np.ascontiguousarray(s.reshape(n), dtype=np.float32)
    return q, np.ascontiguousarray(s.T, dtype=np.float32)


def quantize_hint8_moe(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (q [E, N, K] int8, scales [E, N, K//256] f32) matching qwen4_hint8_moe.metal."""
    e, n, k = w_f32.shape
    rot = rotate_h256(w_f32.reshape(e * n, k))  # [E*N, K//256, 256]
    amax = np.max(np.abs(rot), axis=-1)
    s = np.maximum(amax / MAX_I8, SCALE_FLOOR).astype(np.float32)
    inv = (np.float32(1.0) / s).astype(np.float32)
    q = np.clip(np.rint(rot * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(e, n, k)
    return q, np.ascontiguousarray(s.reshape(e, n, k // 256), dtype=np.float32)


def is_eligible(name: str) -> str | None:
    if ".visual." in name or name.startswith("visual."):
        return None
    for suf in ELIGIBLE_2D_SUFFIXES:
        if name == suf or name.endswith(suf):
            return "2d"
    for suf in ELIGIBLE_MOE_SUFFIXES:
        if name.endswith(suf):
            return "moe"
    return None


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def write_safetensors(path: Path, entries: list[tuple[str, str, list[int], bytes | memoryview]]):
    hdr = {}
    offset = 0
    for name, dtype, shape, buf in entries:
        nbytes = len(buf)
        hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, buf in entries:
            f.write(buf)


def bf16_bytes_to_f32(raw: bytes | memoryview, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def run_oracle() -> int:
    rng = np.random.default_rng(2026)
    for rows, k in [(16, 2048), (8, 512), (4, 256)]:
        x_u16 = ((rng.normal(0, 0.25, (rows, k)).astype(np.float32).view(np.uint32) >> 16)).astype(np.uint16)
        x_f32 = (x_u16.astype(np.uint32) << 16).view(np.float32)
        q, sc = quantize_hint8_2d(x_f32)
        assert q.dtype == np.int8 and sc.dtype == np.float32
        assert q.shape == (rows, k)
        if k == 256:
            assert sc.shape == (rows,)
            recon = (q.astype(np.float32) * sc[:, None]).reshape(rows, 1, 256)
        else:
            assert sc.shape == (k // 256, rows)
            recon = (q.astype(np.float32).reshape(rows, k // 256, 256) * sc.T[:, :, None])
        rot = rotate_h256(x_f32)
        max_err = float(np.max(np.abs(rot - recon)))
        max_allow = float(np.max(sc)) * 0.5001
        assert max_err <= max_allow, f"quant bound violated: {max_err} > {max_allow}"
    print("[oracle] HINT8 Python quantizer passed self-consistency checks.")
    return 0


def convert(src_dir: Path, dst_dir: Path):
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx_path = src_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    wm: dict[str, str] = idx["weight_map"]

    by_file: dict[str, list[str]] = {}
    for k, fname in wm.items():
        by_file.setdefault(fname, []).append(k)

    new_wm: dict[str, str] = {}
    quantized_count = 0
    total_src_bytes = 0
    total_dst_bytes = 0

    shards = sorted(by_file.keys())
    for s_idx, fname in enumerate(shards, 1):
        src_file = src_dir / fname
        dst_file = dst_dir / fname
        keys = by_file[fname]
        is_pure_ple = all(".ngram_embedding.shard_" in k for k in keys)
        if is_pure_ple:
            if dst_file.exists():
                dst_file.unlink()
            os.link(src_file, dst_file)
            for k in keys:
                new_wm[k] = fname
            sz = src_file.stat().st_size
            total_src_bytes += sz
            total_dst_bytes += sz
            print(f"[{s_idx}/{len(shards)}] hardlinked pure-PLE shard {fname} ({sz / 1e9:.2f} GB)", flush=True)
            continue

        hdr, base = read_safetensors_header(src_file)
        total_src_bytes += src_file.stat().st_size
        out_entries: list[tuple[str, str, list[int], bytes | memoryview]] = []
        with src_file.open("rb") as fp:
            mm = np.memmap(fp, dtype=np.uint8, mode="r")
            for k in sorted(keys):
                meta = hdr[k]
                dt = meta["dtype"]
                sh = meta["shape"]
                o0, o1 = meta["data_offsets"]
                raw = memoryview(mm)[base + o0 : base + o1]
                kind = is_eligible(k)
                if kind is None:
                    out_entries.append((k, dt, sh, raw))
                    new_wm[k] = fname
                    continue

                if dt != "BF16":
                    raise RuntimeError(f"Expected BF16 for {k}, got {dt}")
                f32 = bf16_bytes_to_f32(raw, sh)
                if kind == "2d":
                    assert k.endswith(".weight")
                    base_name = k[: -len(".weight")]
                    q, sc = quantize_hint8_2d(f32)
                    w_key = f"{base_name}.weight"
                    s_key = f"{base_name}.scales"
                else:
                    q, sc = quantize_hint8_moe(f32)
                    w_key = f"{k}.weight"
                    s_key = f"{k}.scales"
                out_entries.append((w_key, "I8", list(q.shape), q.tobytes()))
                out_entries.append((s_key, "F32", list(sc.shape), sc.tobytes()))
                new_wm[w_key] = fname
                new_wm[s_key] = fname
                quantized_count += 1
            del mm

        write_safetensors(dst_file, out_entries)
        dsz = dst_file.stat().st_size
        total_dst_bytes += dsz
        print(f"[{s_idx}/{len(shards)}] converted {fname} -> {dsz / 1e9:.2f} GB (quantized={quantized_count})", flush=True)

    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "hint8"}, "weight_map": new_wm}, indent=2) + "\n"
    )

    cfg = json.loads((src_dir / "config.json").read_text())
    cfg["hint8_quant"] = {
        "format": "hint8",
        "block_size": 256,
        "hadamard": 256,
        "quantized_tensors": quantized_count,
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for name in (
        "generation_config.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "configuration.json",
        "tiktoken.model",
        "tokenizer-compat",
    ):
        sp = src_dir / name
        dp = dst_dir / name
        if sp.is_dir():
            if dp.exists():
                shutil.rmtree(dp)
            shutil.copytree(sp, dp)
        elif sp.exists():
            shutil.copy2(sp, dp)

    for link_name, target in (
        ("tokenizer.json", "tokenizer-compat/tokenizer.json"),
        ("chat_template.jinja", "tokenizer-compat/chat_template.jinja"),
    ):
        lp = dst_dir / link_name
        if lp.is_symlink() or lp.exists():
            lp.unlink()
        if (dst_dir / target).exists():
            os.symlink(target, lp)

    elapsed = time.time() - t0
    print(
        f"[convert] done in {elapsed:.1f}s: quantized={quantized_count} tensors, "
        f"src={total_src_bytes / 1e9:.2f} GB -> dst={total_dst_bytes / 1e9:.2f} GB",
        flush=True,
    )


def dump_oracle(out_path: Path) -> int:
    rng = np.random.default_rng(2026)
    entries = []
    for tag, (rows, k) in [("b256f", (64, 2048)), ("rf", (64, 256))]:
        x_u16 = ((rng.normal(0, 0.25, (rows, k)).astype(np.float32).view(np.uint32) >> 16)).astype(np.uint16)
        x_f32 = (x_u16.astype(np.uint32) << 16).view(np.float32)
        q, sc = quantize_hint8_2d(x_f32)
        entries.append((f"{tag}.x", "BF16", [rows, k], x_u16.tobytes()))
        entries.append((f"{tag}.q", "I8", list(q.shape), q.tobytes()))
        entries.append((f"{tag}.s", "F32", list(sc.shape), sc.tobytes()))
    write_safetensors(out_path, entries)
    print(f"[oracle] wrote {out_path}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--dst", type=Path)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--dump-oracle", type=Path)
    args = ap.parse_args()
    rc = 0
    if args.oracle:
        rc |= run_oracle()
    if args.dump_oracle:
        rc |= dump_oracle(args.dump_oracle)
    if args.oracle or args.dump_oracle:
        return rc
    if not args.src or not args.dst:
        ap.error("--src and --dst are required unless --oracle is passed")
    convert(args.src, args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
