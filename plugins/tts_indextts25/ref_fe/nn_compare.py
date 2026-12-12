#!/usr/bin/env python3
"""Compare the Zig parity test's outputs with the upstream's and with the MLX port's.

    nn_compare.py [--all] [zig_out_dir] <oracles>  (run with the venv python: numpy)

Every file is raw little-endian float32 without an npy header (`np.fromfile`). The results table compares the
test's three outputs with the upstream torch pipeline's own stage outputs (`<oracles>/stage/<name>.bin`):
`w2v_bert.out`, `campplus.out`, and `w2v_bert.masked.out`, the same featurizer output run with the last 7 mask
frames as padding, on every frame. Then, per model, come the stages `dump_ref.py` recorded from the MLX port (every
stage with `--all`, otherwise the ones that are not bit for bit the reference's), and a verdict. Exit status 1
when an acceptance fails, when the Zig test and `dump_ref.py` did not record the same set of stages, or when a
file is missing or of another shape.

The port's stage walk of the padded run (the stages `w2v_masked.*`) is compared on its frames before the padding
only. The plugin follows the transformers order in the convolution module (layer norm, then `masked_fill`); the
port zeroed the padding first. So the padding frames differ there, and no other frame does.

  zig_out_dir  the harness's `PARITY_OUT`  (default zig-out/parity/nn)
  <oracles>    the dir `zig build nn-parity -Dparity-dir=` takes: `stage/` and `nn_py/`

Acceptance against a torch stage output: cosine >= 0.9999 over the whole output and max_abs <= 1% of its largest
value; for the masked run, max_abs over its padding frames. A float16 implementation of float32 math differs by a
few ulps of the largest activation. The measured difference is 0.6% of the range for w2v and 0.3% for campplus.
With the port's order (padding zeroed before the layer norm), the padding frames differ from torch by 62% of the
range. Acceptance against the MLX port's recorded stages: w2v cosine >= 0.99999 and max_abs <= 1e-2, campplus
max_abs <= 1e-4 (bit for bit in practice).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

W2V = {"cos": 0.99999, "max_abs": 1e-2}
CAMPPLUS = {"max_abs": 1e-4}
TORCH = {"cos": 0.9999, "max_abs_rel": 1e-2}
# The parity test's file and its model. The torch stage output is `<name>.bin` in `<oracles>/stage`, and its
# shape is in that dir's `shapes.json`.
RESULTS = (
    ("w2v_bert.out", "w2v"),
    ("w2v_bert.masked.out", "w2v"),
    ("campplus.out", "campplus"),
)

# `dump_ref.py`'s MASKED and `nn_parity.zig`'s masked_frames: the padding frames at the end of the masked run's mask.
MASKED = 7


def valid_rows(got: np.ndarray, want: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`[1, T, C]` cut to its frames before the padding."""
    return got[:, : got.shape[1] - MASKED], want[:, : want.shape[1] - MASKED]


def raw(path: Path, shape: list[int]) -> np.ndarray:
    a = np.fromfile(path, dtype=np.float32)
    want = int(np.prod(shape)) if shape else 0
    if a.size != want:
        raise SystemExit(f"{path}: {a.size} float32, expected {want} for {shape}")
    return a.reshape(shape)


def compare(got: np.ndarray, want: np.ndarray, limit: dict) -> dict:
    g = got.astype(np.float64).ravel()
    w = want.astype(np.float64).ravel()
    denom = float(np.linalg.norm(g) * np.linalg.norm(w))
    cos = float(np.dot(g, w) / denom) if denom else 1.0
    max_abs = float(np.abs(g - w).max()) if g.size else 0.0
    same = got.tobytes() == want.tobytes()
    bound = limit.get("max_abs", limit.get("max_abs_rel", 0.0) * float(np.abs(w).max()))
    ok = max_abs <= bound and cos >= limit.get("cos", -1.0)
    return {"max_abs": max_abs, "cos": cos, "same": same, "ok": ok}


def row(name: str, shape: list[int], r: dict) -> str:
    verdict = "ok" if r["ok"] else "FAIL"
    bits = "identical" if r["same"] else "differs"
    return f"{name:52} {str(shape):22} max_abs {r['max_abs']:.3e}  cos {r['cos']:.9f}  bits {bits:9} {verdict}"


def main(argv: list[str]) -> int:
    show_all = "--all" in argv
    args = [a for a in argv if a != "--all"]
    if len(args) == 1:
        args = ["zig-out/parity/nn", *args]
    if len(args) != 2:
        print(__doc__)
        return 2
    zig, oracles = (Path(a) for a in args)
    stage, ref = oracles / "stage", oracles / "nn_py"
    failures = 0

    meta = json.loads((ref / "stages.json").read_text())
    stage_shapes = json.loads((stage / "shapes.json").read_text())
    print("results (Zig run(): against the upstream torch stage outputs; `.masked.` runs with its last 7 mask frames as padding):")
    for name, model in RESULTS:
        shape = stage_shapes[name]["shape"]
        got, want = raw(zig / f"{name}.npy", shape), raw(stage / f"{name}.bin", shape)
        r = compare(got, want, TORCH)
        if name.endswith(".masked.out"):
            # `max_abs` on the padding frames, which the masked run exists to judge. The frames before them have
            # the float16 noise of any clip. One element in 145 408 is 1.75% of the range from torch's.
            pad = compare(got[:, -MASKED:], want[:, -MASKED:], TORCH)
            r = {**r, "max_abs": pad["max_abs"], "ok": r["cos"] >= TORCH["cos"] and pad["ok"]}
            model = f"{model}, max_abs on the padding frames"
        failures += not r["ok"]
        print("  " + row(f"{name}  [{model}]", shape, r))

    zig_stages = sorted(p.name[: -len(".npy")] for p in (zig / "stages").glob("*.npy"))
    ref_stages = sorted(meta)
    if zig_stages != ref_stages:
        only_zig = sorted(set(zig_stages) - set(ref_stages))
        only_ref = sorted(set(ref_stages) - set(zig_stages))
        for n in only_zig:
            print(f"FAIL no reference stage for the harness's `{n}`")
        for n in only_ref:
            print(f"FAIL the harness did not record `{n}`")
        failures += len(only_zig) + len(only_ref)

    print("\nstages (the stage-traced walk against dump_ref.py):")
    worst: dict[str, dict] = {}
    differing = 0
    for name in ref_stages:
        if name not in zig_stages:
            continue
        limit = CAMPPLUS if name.startswith("campplus") else W2V
        shape = meta[name]["shape"]
        got, want = raw(zig / "stages" / f"{name}.npy", shape), raw(ref / f"{name}.npy", shape)
        if name.startswith("w2v_masked."):
            got, want = valid_rows(got, want)
        r = compare(got, want, limit)
        failures += not r["ok"]
        differing += not r["same"]
        if show_all or not r["same"]:
            print("  " + row(name, got.shape, r))
        m = worst.setdefault(name.split(".")[0], {"n": 0, "same": 0, "max_abs": 0.0, "cos": 1.0, "fail": 0})
        m["n"] += 1
        m["same"] += r["same"]
        m["max_abs"] = max(m["max_abs"], r["max_abs"])
        m["cos"] = min(m["cos"], r["cos"])
        m["fail"] += not r["ok"]
    if not show_all:
        print(f"  ({differing} of {len(ref_stages)} stages differ from the reference bit for bit; --all lists every one)")
    for model, m in sorted(worst.items()):
        print(
            f"  {model:11} {m['n']:3} stages, {m['same']:3} bit for bit identical, "
            f"worst max_abs {m['max_abs']:.3e}, lowest cos {m['cos']:.9f}, {m['fail']} past the limits"
        )

    print(f"\n{'PASS' if failures == 0 else 'FAIL'}: {failures} failed comparison(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
