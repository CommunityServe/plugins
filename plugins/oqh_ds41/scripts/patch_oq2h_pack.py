"""Add the oqh_ds41 claim marker to a downloaded oQh trellis v2 pack.

Sets config.json quantization_config = {"quant_method": "oqh_trellis_ds41",
"format_version": 2} (refusing to overwrite a different existing block).
Idempotent. The pack's own omlx_oqh.version == 2 marker is required.

Usage:
  python3 scripts/patch_oq2h_pack.py --pack <pack dir>
"""
import argparse
import json
import sys
from pathlib import Path

MARKER = {"quant_method": "oqh_trellis_ds41", "format_version": 2}


def patch(pack):
    pack = Path(pack)
    cfg_path = pack / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if (cfg.get("omlx_oqh") or {}).get("version") != 2:
        raise SystemExit(f"{pack}: not an oQh v2 pack (omlx_oqh.version != 2)")
    existing = cfg.get("quantization_config")
    if existing and existing != MARKER:
        raise SystemExit(f"{pack}: quantization_config already set to {existing!r}; refusing")
    if existing == MARKER:
        print(f"{pack}: already patched")
        return
    cfg["quantization_config"] = MARKER
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"{pack}: quantization_config <- {MARKER}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    a = ap.parse_args()
    patch(a.pack)
    return 0


if __name__ == "__main__":
    sys.exit(main())
