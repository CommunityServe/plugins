#!/usr/bin/env python3
"""Vendor `bigvgan.zig`'s two Metal kernels from an indextts-mlx checkout, byte for byte.

    kernels/gen.py --checkout DIR [--check]

`mlx_indextts/models/alias_free_metal.py` holds `_UP_SOURCE` (ratio-2 12-tap interpolation and Snakeβ) and
`_DOWN_SOURCE` (the matching decimation) as raw string literals. Each file here is one literal's text with its
first blank line dropped; `bigvgan.zig` embeds it with `@embedFile`. Prints each file's SHA-256, and NOTICE
carries the same digests. `--check` exits 1 when a committed file differs from the checkout's.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from pathlib import Path

SOURCE = "mlx_indextts/models/alias_free_metal.py"
# literal, output file
KERNELS = [("_UP_SOURCE", "alias_free_up_snake.metal"), ("_DOWN_SOURCE", "alias_free_down.metal")]


def literals(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.parse(text).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        if node.targets[0].id in dict(KERNELS):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True, help="a realAllenSong/indextts-mlx checkout")
    ap.add_argument("--check", action="store_true", help="verify the committed files instead of rewriting them")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    src = Path(a.checkout) / SOURCE
    raw = src.read_bytes()
    lits = literals(raw.decode("utf-8"))
    print(f"{SOURCE} sha256 {hashlib.sha256(raw).hexdigest()}")
    stale = 0
    for name, out_name in KERNELS:
        text = lits.get(name)
        if text is None:
            raise SystemExit(f"{src}: no {name} literal")
        if text.startswith("\n"):
            text = text[1:]
        data = text.encode("utf-8")
        path = here / out_name
        if a.check:
            same = path.is_file() and path.read_bytes() == data
            print(("ok     " if same else "STALE  ") + out_name)
            stale += 0 if same else 1
        else:
            path.write_bytes(data)
        print(f"{out_name:26} {name:12} {len(data):>5} bytes sha256 {hashlib.sha256(data).hexdigest()}")
    if stale:
        print(f"kernels/gen.py: {stale} file(s) differ from {src}; rerun without --check", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
