#!/usr/bin/env python3
"""Compare the Zig DSP parity program's raw outputs with the Python-MLX oracle.

    dsp_compare.py <oracles> [--got DIR] [--checkout DIR]

One line per output: `max_abs`, the cosine over every element, whether the bytes are identical, and the verdict
against its tolerance (cos >= 0.999999 always; `max_abs` 2e-4 for the featurizer and fbank, 1e-5 for the mel and
resample; the mask exact). Exit code 1 when any line fails.

`--checkout DIR` adds a second table. It holds the parity program's float32 constants against the reference
package's own (`windextts_mlx` in a baicai-1145/WIndexTTS checkout), built the way the reference builds them,
bitwise.
"""

from __future__ import annotations

import argparse
import math
import sys
import types
from pathlib import Path

import numpy as np

# name, dtype, max_abs tolerance
OUTPUTS = [
    ("featurizer.out", "<f4", 2e-4),
    ("featurizer.mask", "<i4", 0.0),
    ("fbank.out", "<f4", 2e-4),
    ("mel.out", "<f4", 1e-5),
    ("resample.out16", "<f4", 1e-5),
    ("resample.out22", "<f4", 1e-5),
]
# name in the got dir, shape
CONSTANTS = [
    ("fbank.window", (400,)),
    ("fbank.banks", (80, 257)),
    ("mel.hann", (1024,)),
    ("resample.kernel16", (1, 1, 41)),
    ("resample.kernel22", (147, 1, 348)),
]
COS_MIN = 0.999999


def load(path: Path, dtype: str) -> np.ndarray:
    arr = np.fromfile(path, dtype=dtype)
    if arr.size == 0 and path.stat().st_size != 0:
        raise SystemExit(f"{path} does not read as {dtype}")
    return arr


def reference_constants(checkout: Path) -> dict[str, np.ndarray]:
    """The reference's constants, as `frontend.py` builds them on the GPU stream."""
    name = "windextts_mlx"
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(checkout / name)]
    sys.modules.setdefault(name, pkg)
    from windextts_mlx import frontend, ops

    fbank = frontend.KaldiFbank(num_mel_bins=80, sample_frequency=16000)
    mel = frontend.MelSpectrogram()
    k16 = frontend.Resample(48000, 16000)
    k22 = frontend.Resample(48000, 22050)
    out = {
        "fbank.window": fbank.window,
        "fbank.banks": fbank.banks,
        "mel.hann": mel.hann,
        "resample.kernel16": k16.kernel,
        "resample.kernel22": k22.kernel,
    }
    import mlx.core as mx

    mx.eval(*out.values())
    return {k: np.asarray(v) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("oracles", help="the dir `zig build dsp-parity -Dparity-dir=` takes: stage/ and stage_py/")
    ap.add_argument("--got", default="zig-out/parity/dsp", help="the harness's output dir")
    ap.add_argument("--checkout", help="a WIndexTTS checkout: also compare the float32 constants, bitwise")
    a = ap.parse_args()
    got_dir, ref_dir, stage_dir = Path(a.got), Path(a.oracles) / "stage_py", Path(a.oracles) / "stage"
    import json

    shapes = {k: v["shape"] for k, v in json.loads((stage_dir / "shapes.json").read_text()).items()}
    output_shapes = {
        "featurizer.out": shapes["featurizer.out"],
        "featurizer.mask": shapes["featurizer.mask"],
        "fbank.out": shapes["fbank.out"],
        "mel.out": shapes["mel.out"],
        "resample.out16": shapes["resample.out16"],
        "resample.out22": shapes["resample.out22"],
    }

    failed = 0
    print(f"{'output':18} {'shape':>16} {'max_abs':>11} {'cos':>12} {'bitwise':>8}  verdict")
    for name, dtype, tol in OUTPUTS:
        got, ref = load(got_dir / name, dtype), load(ref_dir / f"{name}.npy", dtype)
        if got.shape != ref.shape:
            print(f"{name:18} SHAPE MISMATCH got {got.shape} want {ref.shape}")
            failed += 1
            continue
        same = got.tobytes() == ref.tobytes()
        g, r = got.astype(np.float64), ref.astype(np.float64)
        max_abs = float(np.abs(g - r).max()) if g.size else 0.0
        cos = float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r))) if g.size else 1.0
        ok = (max_abs <= tol) and (cos >= COS_MIN or g.size == 0)
        if dtype == "<i4":
            ok = same
        verdict = "ok" if ok else f"FAIL (max_abs <= {tol:g}, cos >= {COS_MIN})"
        print(f"{name:18} {str(output_shapes[name]):>16} {max_abs:11.3e} {cos:12.9f} {'yes' if same else 'NO':>8}  {verdict}")
        failed += not ok

    if a.checkout:
        print()
        print("constants (float32, bitwise against the reference package)")
        ref = reference_constants(Path(a.checkout))
        for name, shape in CONSTANTS:
            got = load(got_dir / name, "<f4").reshape(shape)
            want = ref[name].reshape(shape)
            same = got.tobytes() == want.tobytes()
            diff = int(np.sum(got != want))
            print(f"{name:18} {str(shape):>16}  bitwise {'identical' if same else f'DIFFERS in {diff} of {got.size}'}  max_abs {np.abs(got.astype(np.float64) - want.astype(np.float64)).max():.3e}")
            failed += not same

    print()
    print("PASS" if failed == 0 else f"FAIL ({failed})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
