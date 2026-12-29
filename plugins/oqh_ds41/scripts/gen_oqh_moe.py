"""Generate Phase B trellis MoE decode kernel sources into the oqh_ds41 plugin src/.

Composes each kernel exactly as oMLX moe._decode_kernel does for mode gu/dn_sum
with shared_code == code (no shared expert) and activation ("silu", 10.0), from
the local omlx checkout's module strings (Apache-2.0; see plugin NOTICE).
Files are wired into plugin.zig only after standalone validation passes.

Usage: OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_moe.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OMLX_ROOT = Path(os.environ.get("OQH_OMLX", ROOT / ".omlx")).resolve()
if not (OMLX_ROOT / "omlx" / "custom_kernels" / "trellis" / "codes.py").is_file():
    raise SystemExit(f"oMLX trellis package not found under {OMLX_ROOT}; set OQH_OMLX to the oMLX checkout root")
sys.path.insert(0, str(OMLX_ROOT))
from omlx.custom_kernels.trellis import codes, moe  # noqa: E402

OUT = ROOT / "src"
ACT = ("silu", 10.0)


def body(mode, code, small):
    text = moe._decode_body(mode, False, small)
    text = text.replace("CENTRE_S", codes.centre_literal(code))
    text = text.replace("CENTRE", codes.centre_literal(code))
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for code in codes.SPEC:
        header = codes.HELPERS + moe._activation(ACT) + codes.group_fma(code, 1)
        (OUT / f"moe_header_{code}.metal").write_text(header)
        n += 1
        for mode, tag in (("gu", "gu"), ("dn_sum", "dn")):
            for small in (True, False):
                suffix = f"{tag}_{code}" + ("_s" if small else "")
                (OUT / f"moe_{suffix}.metal").write_text(body(mode, code, small))
                n += 1
    print(f"wrote {n} files to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
