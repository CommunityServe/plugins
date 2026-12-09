#!/usr/bin/env python3
"""Roofline for Breeze TTS 2 frame generation on this Mac.

One 80 ms frame is 1 backbone decode step, 15 depth-decoder steps and small heads. The script reads the
packs' safetensors headers and measures the bandwidth on this GPU. It prints:

  1. every pack's tensors grouped by component (stored bytes, parameters, mode, dense-bf16 bytes)
  2. the weight-read bandwidth of each stored weight format (dense bf16, affine, mxfp8, mxfp4)
  3. the weight-traffic floor for ms per frame and RTF, per runtime weight choice
  4. each `--frame-ms` measurement as a multiple of its pack's floor

The script needs only the stdlib and mlx. It uses no network and reads no tensor data, only the safetensors
headers. GB = 1e9 bytes. The GPU is shared, so every bandwidth variant is timed in interleaved rounds and
reported as a median and a range, with the load average. The floor uses each format's 1-row rate from its
fastest round. Other apps' GPU work only slows a round, so the fastest round is the closest to the GPU's own
rate. The same floor at the median round's rate is shown as "loaded".

  roofline.py                       # the four local packs, 30 interleaved rounds
  roofline.py --pack NAME=DIR ...   # other packs instead of the default four
  roofline.py --rounds 15 --inner 4
  roofline.py --frame-ms "8-bit"=80.7      # a measured frame time beside its floor
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import struct
import subprocess
import time
from collections import OrderedDict, defaultdict

FRAME_MS = 80.0
DEPTH_STEPS = 15
GB = 1e9
MODELS = os.path.expanduser("~/.mlx-serve/models")
DEFAULT_PACKS = (
    ("dense bf16", "mlx-community/Breeze-TTS-2-mlx"),
    ("8-bit", "mlx-community/Breeze-TTS-2-mlx-8bit"),
    ("4-bit", "mlx-community/Breeze-TTS-2-mlx-4bit"),
    ("Gust mixed", "Shoof/Gust-Breeze-TTS-2-MLX-Realtime"),
)
DENSE = "dense bf16"
AFFINE8, AFFINE4, MXFP8, MXFP4 = ("affine", 64, 8), ("affine", 64, 4), ("mxfp8", 32, 8), ("mxfp4", 32, 4)
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "U8": 1, "U16": 2, "U32": 4, "U64": 8,
               "I8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1}
COMPONENTS = (
    "text_encoder layers",
    "text_encoder embeddings",
    "backbone_model layers",
    "backbone embeddings",
    "depth_decoder.model.layers",
    "depth_decoder embed/projector/codebooks head",
    "lm_head",
    "other",
)
PARTS = ("backbone step", "depth steps", "heads")


def fmt_label(fmt) -> str:
    if fmt == DENSE:
        return DENSE
    mode, group, bits = fmt
    return f"{mode} {bits}-bit g{group}"


def component_of(name: str) -> str:
    if name.startswith("text_encoder.layers."):
        return "text_encoder layers"
    if name.startswith("text_encoder.embed_tokens."):
        return "text_encoder embeddings"
    if name.startswith("backbone_model.layers."):
        return "backbone_model layers"
    if name.startswith("backbone_model.embed_tokens."):
        return "backbone embeddings"
    if name.startswith("depth_decoder.model.layers."):
        return "depth_decoder.model.layers"
    if name.startswith(("depth_decoder.model.embed_tokens.", "depth_decoder.model.inputs_embeds_projector.",
                        "depth_decoder.codebooks_head.")):
        return "depth_decoder embed/projector/codebooks head"
    if name.startswith("lm_head."):
        return "lm_head"
    return "other"


def reads_per_frame(name: str) -> tuple[int, int]:
    """Return (full reads per frame, single-row reads per frame). A prefill-only tensor gets (0, 0).
    """
    if name.startswith("backbone_model.layers."):
        return 1, 0
    if name.startswith("backbone_model.embed_tokens."):
        return 0, 1
    if name.startswith("backbone_model.norm."):
        return 1, 0
    if name.startswith("lm_head."):
        return 1, 0
    if name.startswith("depth_decoder.model.layers."):
        return DEPTH_STEPS, 0
    if name.startswith("depth_decoder.model.embed_tokens."):
        return 0, DEPTH_STEPS
    if name.startswith(("depth_decoder.model.inputs_embeds_projector.", "depth_decoder.model.norm.")):
        return DEPTH_STEPS, 0
    if name.startswith("depth_decoder.codebooks_head."):
        return 1, 0
    return 0, 0


def part_of(name: str) -> str:
    if name.startswith("backbone_model."):
        return "backbone step"
    if name.startswith("depth_decoder.model.layers."):
        return "depth steps"
    return "heads"


class Record:
    __slots__ = ("name", "shape", "nbytes", "params", "fmt", "rows", "dense_bytes")

    def __init__(self, name, shape, nbytes, params, fmt, dense_bytes=None):
        self.name, self.shape, self.nbytes, self.params, self.fmt = name, shape, nbytes, params, fmt
        self.rows = shape[0] if len(shape) >= 2 else 0
        self.dense_bytes = params * 2 if dense_bytes is None else dense_bytes

    def row_bytes(self) -> int:
        return self.nbytes // self.rows if self.rows else self.nbytes


def read_pack(path: str) -> tuple[dict, dict]:
    with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    tensors = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(file, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(length))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            begin, end = tensor["data_offsets"]
            tensors[name] = (tensor["dtype"], tuple(tensor["shape"]), end - begin)
    quant = config.get("quantization") or config.get("quantization_config") or {}
    return quant, tensors


def build_records(quant: dict, tensors: dict, pack: str) -> OrderedDict:
    group, bits, mode = quant.get("group_size"), quant.get("bits"), quant.get("mode")
    records, consumed = OrderedDict(), set()

    def add(name, nbytes, params, fmt, dense_bytes=None):
        records[name] = Record(name, tensors[name][1], nbytes, params, fmt, dense_bytes)

    for name in tensors:
        if not name.endswith(".weight"):
            continue
        stem = name[: -len(".weight")]
        scales = tensors.get(stem + ".scales")
        if scales is None:
            continue
        if not (group and bits and mode):
            print(f"skipped {pack}: {name} is quantized but config.json declares no quantization")
            continue
        biases = tensors.get(stem + ".biases")
        rows, groups = scales[1]
        if biases is not None and biases[1] != scales[1]:
            print(f"skipped {pack}: {stem} biases {biases[1]} differ from scales {scales[1]}")
            continue
        packed_in = tensors[name][1][1] * 32 // bits
        if packed_in != groups * group:
            print(f"skipped {pack}: {name} packs {packed_in} values per row and its scales describe "
                  f"{groups} x {group}, so its parameter count is unchecked")
        stored = tensors[name][2] + scales[2] + (biases[2] if biases is not None else 0)
        add(name, stored, rows * groups * group, (mode, group, bits))
        consumed.update((name, stem + ".scales", stem + ".biases"))
    for name, (dtype, shape, nbytes) in tensors.items():
        if name in consumed:
            continue
        params = 1
        for dim in shape:
            params *= dim
        add(name, nbytes, params, DENSE, dense_bytes=nbytes if dtype == "BF16" else None)
    return records


def hypothetical_bytes(fmt, params: int, shape: tuple, row: bool = False) -> int:
    if fmt == DENSE:
        return (shape[1] if row else params) * 2
    mode, group, bits = fmt
    per_group = 1 if mode.startswith("mxfp") else 4
    values = shape[1] if row else params
    return values * bits // 8 + values // group * per_group


def frame_parts(records, fmt_of=None, bytes_of=None) -> dict:
    parts = {part: defaultdict(int) for part in PARTS}
    for record in records.values():
        full, row = reads_per_frame(record.name)
        if not (full or row):
            continue
        fmt = record.fmt if fmt_of is None else fmt_of(record)
        if bytes_of is None:
            nbytes = full * record.nbytes + row * record.row_bytes()
        elif row:
            nbytes = full * bytes_of(record, False) + row * bytes_of(record, True)
        else:
            nbytes = full * bytes_of(record, False)
        parts[part_of(record.name)][fmt] += nbytes
    return parts


def part_bytes(part: dict) -> int:
    return sum(part.values())


def parts_bytes(parts: dict) -> int:
    return sum(part_bytes(part) for part in parts.values())


def by_format(parts: dict) -> dict:
    merged = defaultdict(int)
    for part in parts.values():
        for fmt, nbytes in part.items():
            merged[fmt] += nbytes
    return dict(merged)


def load_average() -> str:
    out = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    return out[out.find("load averages:"):] if "load averages:" in out else out


def print_component_table(packs: dict) -> None:
    print("\n== 1. Components per pack (from safetensors headers; GB = 1e9 bytes)")
    for name, records in packs.items():
        comp = {key: [] for key in COMPONENTS}
        for record in records.values():
            comp[component_of(record.name)].append(record)
        print(f"\n-- {name}: {len(records)} weights")
        print(f"{'component':<46} {'weights':>7} {'stored GB':>10} {'params':>14} {'mode':<22} "
              f"{'dense-bf16 GB':>13}")
        total = [0, 0, 0]
        for key in COMPONENTS:
            group = comp[key]
            stored = sum(r.nbytes for r in group)
            params = sum(r.params for r in group)
            dense = sum(r.dense_bytes for r in group)
            fmts = sorted({r.fmt for r in group if r.fmt != DENSE})
            mode = " + ".join(fmt_label(f) for f in fmts) + (" + bf16" if fmts and any(
                r.fmt == DENSE and r.nbytes for r in group) else "")
            mode = mode or "dense bf16"
            total = [total[0] + len(group), total[1] + stored, total[2] + params]
            print(f"{key:<46} {len(group):>7} {stored / GB:>10.3f} {params:>14,} {mode:<22} "
                  f"{dense / GB:>13.3f}")
        dense_all = sum(r.dense_bytes for r in records.values())
        print(f"{'total':<46} {total[0]:>7} {total[1] / GB:>10.3f} {total[2]:>14,} {'':<22} "
              f"{dense_all / GB:>13.3f}")


def bench_bandwidth(rounds: int, inner: int) -> dict:
    """Weight-read GB/s per format at 1 row. Each entry sits under the key the roofline uses for its format."""
    import mlx.core as mx

    rows_out, cols, depth = 4096, 8192, 8192
    weight = mx.random.normal((cols, depth)).astype(mx.bfloat16)
    activations = mx.random.normal((32, depth)).astype(mx.bfloat16)
    big = mx.random.normal((rows_out, depth)).astype(mx.bfloat16)
    variants = OrderedDict()

    def dense_call(count):
        return lambda: activations[:count] @ weight.T

    traffic = lambda count: 2 * count * (depth + cols)
    variants["dense bf16, 4096 rows (compute-bound)"] = (
        lambda: big @ weight.T, weight.nbytes, traffic(rows_out), None)
    for count in (8, 2, 1):
        variants[f"dense bf16, {count} row{'s' if count > 1 else ''}"] = (
            dense_call(count), weight.nbytes, traffic(count), DENSE if count == 1 else None)
    for fmt in (AFFINE8, AFFINE4, MXFP8, MXFP4):
        mode, group, bits = fmt
        try:
            quantized = mx.quantize(weight, group_size=group, bits=bits, mode=mode)
            packed, scales = quantized[0], quantized[1]
            biases = quantized[2] if len(quantized) == 3 else None
            first = mx.quantized_matmul(activations[:1], packed, scales, biases, transpose=True,
                                        group_size=group, bits=bits, mode=mode)
            mx.eval(packed, scales, first)
        except Exception as error:
            print(f"not supported here: mx.quantized_matmul mode={mode} group={group} bits={bits}: "
                  f"{type(error).__name__}: {error}")
            continue
        stored = packed.nbytes + scales.nbytes + (biases.nbytes if biases is not None else 0)
        for count in (32, 2, 1):
            def call(count=count, packed=packed, scales=scales, biases=biases, fmt=fmt):
                mode, group, bits = fmt
                return mx.quantized_matmul(activations[:count], packed, scales, biases,
                                           transpose=True, group_size=group, bits=bits, mode=mode)
            variants[f"{fmt_label(fmt)}, {count} rows"] = (
                call, stored, traffic(count), fmt if count == 1 else None)

    print("\n== 2. Weight-read bandwidth on this GPU (x[rows, 8192] @ W[8192, 8192]^T, bf16 x)")
    print(f"   {mx.device_info()['device_name']}; {rounds} interleaved rounds x {inner} calls, "
          f"median and range over rounds; {load_average()}")
    print(f"{'variant':<44} {'weight GB':>9} {'ms/call':>9} {'range ms':>17} {'GB/s weights':>12} "
          f"{'GB/s range':>15}")
    times = defaultdict(list)
    for variant in variants.values():
        mx.eval(variant[0]())
    mx.synchronize()
    start = time.perf_counter()
    for _ in range(inner):
        pending = dense_call(1)()
    build_us = (time.perf_counter() - start) / inner * 1e6
    del pending
    for _ in range(rounds):
        for name, (call, *_rest) in variants.items():
            mx.synchronize()
            start = time.perf_counter()
            for _ in range(inner):
                mx.async_eval(call())
            mx.synchronize()
            times[name].append((time.perf_counter() - start) / inner * 1e3)
    single_row = {}
    for name, (_call, weight_bytes, other_bytes, key) in variants.items():
        samples = times[name]
        median, low, high = statistics.median(samples), min(samples), max(samples)
        rate, rate_low, rate_high = (weight_bytes / GB / (seconds / 1e3) for seconds in (median, high, low))
        note = ""
        if name.startswith("dense bf16, 4096"):
            note = f"   [{2 * rows_out * cols * depth / median / 1e9:.1f} TFLOP/s; all bytes {((weight_bytes + other_bytes) / GB) / (median / 1e3):.0f} GB/s]"
        elif key is not None:
            single_row[key] = (rate, rate_high)
            note = "   [roofline: median, fastest round]"
        print(f"{name:<44} {weight_bytes / GB:>9.3f} {median:>9.3f} {low:>8.3f}..{high:<8.3f} "
              f"{rate:>12.0f} {rate_low:>7.0f}..{rate_high:<7.0f}{note}")
    print(f"   graph building per call on the CPU: {build_us:.0f} us (overlapped); "
          f"{load_average()}")
    del variants, weight, activations, big
    mx.clear_cache()
    return single_row


def floor_ms(by_fmt: dict, bandwidth: dict, which: int = 0) -> float | None:
    """Return the ms to read the frame's weight bytes at each format's row bandwidth.

    The result is None when a format has no measured bandwidth.
    """
    total = 0.0
    for fmt, nbytes in by_fmt.items():
        rate = bandwidth.get(fmt)
        if not rate:
            return None
        total += nbytes / GB / rate[which] * 1e3
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", action="append", metavar="NAME=DIR",
                        help="a pack directory (repeatable); default: the four local Breeze packs")
    parser.add_argument("--rounds", type=int, default=30, help="interleaved timing rounds (default 30)")
    parser.add_argument("--inner", type=int, default=4, help="calls per timing (default 4)")
    parser.add_argument("--frame-ms", action="append", metavar="PACK=MS", default=[],
                        help="a measured ms per frame of a pack, as bench.py reports it (repeatable)")
    args = parser.parse_args()
    packs = OrderedDict()
    if args.pack:
        packs.update(item.split("=", 1) for item in args.pack)
    else:
        packs.update((name, os.path.join(MODELS, path)) for name, path in DEFAULT_PACKS)

    print(f"roofline.py: one frame = {FRAME_MS:.0f} ms, {DEPTH_STEPS} depth steps; {load_average()}")
    loaded = OrderedDict()
    for name, path in packs.items():
        if not os.path.isdir(path):
            print(f"skipped {name}: pack directory missing: {path}")
            continue
        quant, tensors = read_pack(path)
        loaded[name] = build_records(quant, tensors, name)
        declared = fmt_label((quant.get("mode"), quant.get("group_size"), quant.get("bits"))) \
            if quant else "none"
        print(f"pack {name}: {path}; config.json quantization: {declared}")
    print_component_table(loaded)

    bandwidth = bench_bandwidth(args.rounds, args.inner)
    for fmt in (AFFINE8, AFFINE4, MXFP8, MXFP4):
        if fmt not in bandwidth:
            print(f"not supported here: {fmt_label(fmt)} has no bandwidth, so a floor that needs it is missing")

    choices = OrderedDict((name, (records, None, None)) for name, records in loaded.items())
    if "dense bf16" in loaded:
        for fmt in (AFFINE8, AFFINE4):
            choices[f"hypothetical: {fmt_label(fmt)}"] = (
                loaded["dense bf16"], lambda record, fmt=fmt: fmt if len(record.shape) == 2 else DENSE,
                lambda record, row, fmt=fmt: hypothetical_bytes(fmt, record.params, record.shape, row))
    parts_by_choice = OrderedDict(
        (name, frame_parts(records, fmt_of, bytes_of)) for name, (records, fmt_of, bytes_of) in choices.items())
    print(f"\n== 3. Weight roofline per frame (1 backbone step + {DEPTH_STEPS} depth steps + heads; "
          f"single-row bandwidth; RTF = floor / {FRAME_MS:.0f} ms)")
    print("   floor ms: each format's 1-row rate from its fastest round, a lower bound (other apps' GPU "
          "work only slows a round); loaded ms: the same bytes at the median round's rate")

    def show(value, digits=2, width=9):
        return f"{value:.{digits}f}".rjust(width) if value is not None else "-"

    print(f"{'runtime weight choice':<58} {'backbone GB':>11} {'15 depth GB':>11} {'heads GB':>9} "
          f"{'total GB':>9} {'floor ms':>9} {'loaded ms':>10} {'floor RTF':>9}")
    floors = OrderedDict()
    for name, parts in parts_by_choice.items():
        backbone, depth, heads = (part_bytes(parts[part]) / GB for part in PARTS)
        floor, loaded = floor_ms(by_format(parts), bandwidth, 1), floor_ms(by_format(parts), bandwidth)
        floors[name] = (floor, loaded)
        print(f"{name:<58} {backbone:>11.3f} {depth:>11.3f} {heads:>9.3f} {backbone + depth + heads:>9.3f} "
              f"{show(floor)} {show(loaded, width=10)} {show(floor / FRAME_MS if floor else None, 3)}")
    for name, parts in parts_by_choice.items():
        terms = []
        for fmt, nbytes in sorted(by_format(parts).items(), key=lambda item: -item[1]):
            rate = bandwidth.get(fmt)
            terms.append(f"{nbytes / GB:.3f} GB {fmt_label(fmt)} / {rate[1]:.0f} GB/s = "
                         f"{nbytes / GB / rate[1] * 1e3:.2f} ms" if rate else
                         f"{nbytes / GB:.3f} GB {fmt_label(fmt)}: no bandwidth")
        print(f"   {name}: " + "; ".join(terms))

    if args.frame_ms:
        print("\n== 4. Measured frame times as a multiple of their own pack's floor")
    for item in args.frame_ms:
        pack, _, ms = item.rpartition("=")
        measured = float(ms)
        floor, loaded = floors.get(pack, (None, None))
        if floor is None:
            print(f"{pack}: {measured:.1f} ms per frame; no floor"
                  f"{', pack missing' if pack not in parts_by_choice else ', a format has no bandwidth'}")
            continue
        print(f"{pack}: {measured:.1f} ms per frame = {measured / floor:.1f} x its floor "
              f"({floor:.2f} ms; {measured / loaded:.1f} x with the median round's bandwidth, "
              f"{loaded:.2f} ms)")
    print(f"\n{load_average()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
