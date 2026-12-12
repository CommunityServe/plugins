#!/usr/bin/env python3
"""Vendor `ref_dsp.zig`'s tables: three arrays of a WIndexTTS checkout, byte for byte, as raw little-endian files.

    tables/gen.py [--checkout DIR] [--out DIR]

`windextts/data/seamless_frontend.npz` gives `mel_filters` [257, 80] float64 and `window` [400] float64 (the
featurizer's); `windextts/data/mel_basis_hifigan.npz` gives `basis` [80, 513] float32 (the log-mel's). Each file
is one array's C-order bytes in little-endian, named after its key. `ref_dsp.zig` embeds them with `@embedFile`
and never recomputes them. Prints each file's SHA-256; NOTICE carries the same digests.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

DEFAULT_CHECKOUT = Path.home() / "workspace/indextts-fe-ref/WIndexTTS"

# key, dtype, shape, source file, output file
TABLES = [
    ("mel_filters", "<f8", (257, 80), "windextts/data/seamless_frontend.npz", "mel_filters.f64"),
    ("window", "<f8", (400,), "windextts/data/seamless_frontend.npz", "window.f64"),
    ("basis", "<f4", (80, 513), "windextts/data/mel_basis_hifigan.npz", "mel_basis.f32"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", default=str(DEFAULT_CHECKOUT), help="a baicai-1145/WIndexTTS checkout")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent), help="where to write the raw files")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, dtype, shape, source, name in TABLES:
        arr = np.load(Path(a.checkout) / source)[key]
        if arr.shape != shape or arr.dtype.str != dtype:
            raise SystemExit(f"{source}:{key} is {arr.dtype}{arr.shape}, want {dtype}{shape}")
        le = np.ascontiguousarray(arr, dtype=dtype)
        if not np.array_equal(le, arr):
            raise SystemExit(f"{source}:{key} changed under the little-endian cast")
        path = out / name
        le.tofile(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{name:20} {key} {arr.dtype}{arr.shape} {path.stat().st_size:>7} bytes sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
