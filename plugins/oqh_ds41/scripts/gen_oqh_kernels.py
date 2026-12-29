"""Generate the oqh_ds41 plugin's Metal kernel sources from the oMLX checkout.

Vendored: the EXPAND/UNROTATE/UNROTATE_SMALL kernel bodies are copied verbatim
from omlx/custom_kernels/trellis/gemm.py (Apache-2.0); each code's header and
CENTRE literal come from codes.py generators in the same package (weight
values follow FITQ FORMAT.md sections 6-7, CC BY 4.0). Re-run after syncing
the oMLX checkout; plugin NOTICE records provenance.

Usage: OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_kernels.py [--out <dir>]
"""
import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OMLX_CHECKOUT = Path(os.environ.get("OQH_OMLX", ROOT / ".omlx")).resolve()
OMLX = OMLX_CHECKOUT / "omlx" / "custom_kernels" / "trellis"
OUT = ROOT / "src"


def load_codes():
    spec = importlib.util.spec_from_file_location("trellis_codes", OMLX / "codes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extract(path, name):
    text = path.read_text()
    m = re.search(rf'^{name} = r"""(.*?)^"""', text, re.M | re.S)
    if not m:
        raise SystemExit(f"cannot extract {name} from {path}")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if not (OMLX / "codes.py").is_file():
        raise SystemExit(f"oMLX trellis package not found under {OMLX}; set OQH_OMLX to the oMLX checkout root")
    codes = load_codes()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    gemm_py = OMLX / "gemm.py"
    expand = extract(gemm_py, "EXPAND")
    unrotate = extract(gemm_py, "UNROTATE")
    unrotate_small = extract(gemm_py, "UNROTATE_SMALL")
    files = {
        "unrotate.metal": unrotate,
        "unrotate_small.metal": unrotate_small,
        "helpers.metal": codes.HELPERS,
    }
    for code in codes.SPEC:
        header = codes.HELPERS + codes.group_to_threadgroup(code, 72, halves=False)
        files[f"expand_header_{code}.metal"] = header
        centre = codes.threadgroup_centre(code, halves=False)
        src = expand.replace("- CENTRE)", f"- {centre!r}f)")
        if src == expand or "CENTRE" in src:
            raise SystemExit(f"CENTRE substitution failed for {code}")
        files[f"expand_{code}.metal"] = src
    for name, text in sorted(files.items()):
        (out / name).write_text(text)
        print(f"wrote {name} ({len(text)} bytes)")
    print("codes:", {c: codes.SPEC[c]["W"] for c in codes.SPEC})
    return 0


if __name__ == "__main__":
    sys.exit(main())
