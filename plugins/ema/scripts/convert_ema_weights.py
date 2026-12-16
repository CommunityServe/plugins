#!/usr/bin/env python3
"""Repackage canberkkkkkk/ema-lightning (ema.pt + decoder.pt) as the pack this plugin loads.

    python3 -I scripts/convert_ema_weights.py ema.pt decoder.pt <models dir>/<org>/ema-lightning

Writes:
    config.json          {"model_type": "ema_lightning", the acoustic cfg flattened, "times", "vocab", "decoder": {...}}
    model.safetensors    the acoustic model's EMA weights, torch key names unchanged
    decoder.safetensors  the HiFi-GAN decoder with weight norm folded as `load_decoder` does (`weight_g`/`weight_v` -> `weight`)

f32 only: at 8.6M parameters a quantized pack buys nothing.
"""
import json
import os
import struct
import sys

import torch

ACOUSTIC_KEYS = ("d", "n_layers", "n_heads", "latent_dim", "text_conv", "text_attn", "align_heads", "pos_scale",
                 "lookback", "lookahead", "dur_hidden", "letter_pos", "shared_ada", "ff_mult")
DECODER_KEYS = ("latent_dim", "ch", "rates", "kernels", "rb_kernels", "rb_dilations")


def fold_weight_norm(sd):
    out = dict(sd)
    for key in [k for k in sd if k.endswith("weight_g")]:
        g, v = out.pop(key), out.pop(key[:-1] + "v")
        out[key[:-2]] = g * v / v.norm(dim=tuple(range(1, v.dim())), keepdim=True)
    return out


def save_file(sd, path):
    """safetensors by hand (F32 only), so the reference venv needs nothing beyond torch."""
    header, blobs, off = {}, [], 0
    for k in sorted(sd):
        b = sd[k].detach().float().contiguous().numpy().astype("<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(sd[k].shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: convert_ema_weights.py <ema.pt> <decoder.pt> <out_dir>")
    ema_path, dec_path, out = sys.argv[1:]
    ck = torch.load(ema_path, map_location="cpu", weights_only=True)
    dk = torch.load(dec_path, map_location="cpu", weights_only=True)
    cfg, dcfg = ck["cfg"], dk.get("cfg", {})
    if cfg.get("text_attn", 0) != 0:
        sys.exit("this converter serves text_attn = 0 checkpoints only")
    if not cfg.get("shared_ada", False):
        sys.exit("this converter serves shared_ada checkpoints only")

    config = {"model_type": "ema_lightning"}
    config.update({k: cfg[k] for k in ACOUSTIC_KEYS if k in cfg})
    config["times"] = [float(t) for t in cfg["distilled"]["times"]]
    config["vocab"] = list(ck["vocab"])
    config["decoder"] = {k: dcfg[k] for k in DECODER_KEYS if k in dcfg}
    config["decoder"]["sample_rate"] = int(dcfg.get("sr", 48000))

    os.makedirs(out, exist_ok=True)
    save_file(ck["ema"], os.path.join(out, "model.safetensors"))
    save_file(fold_weight_norm(dk["G"]), os.path.join(out, "decoder.safetensors"))
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)
    print(f"wrote {out}: {len(ck['ema'])} acoustic tensors, decoder {len(dk['G'])} -> folded")


if __name__ == "__main__":
    main()
