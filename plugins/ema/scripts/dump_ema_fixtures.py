#!/usr/bin/env python3
"""Dump reference EMA Lightning intermediates for the `EMA_FIXTURES` parity oracles in `ema.zig`.

USER-RUN with the reference package's venv (torch + ema-lightning), fp32 on CPU:

    <venv>/bin/python -I scripts/dump_ema_fixtures.py ema.pt decoder.pt <out_dir>

    EMA_TEST_MODEL=<pack from scripts/convert_ema_weights.py> EMA_FIXTURES=<out_dir> \\
        zig build test-mlx -Dmlx-lib=<folder with libmlx.dylib and libmlxc.dylib>

One sentence already in the model's alphabet (so the frontend is out of the comparison) runs through the reference
`Engine`: plan, think, then ONE decoder pass over the whole piece (the reference's unpadded path; its window cuts
are a streaming choice). The noise is torch's and cannot be reproduced, so it is dumped and the oracle feeds it.

Files (little-endian): ids/cw/wstart/counts/fw (i32), h/dur/fp/cond/noise/latents/audio (f32), meta.json (shapes).
"""
import json
import os
import sys

import numpy as np
import torch

from ema_lightning.chunker import chunk
from ema_lightning.decoder import Decoder
from ema_lightning.engine import Engine
from ema_lightning.model import Acoustic

TEXT = "merhaba, bugün hava çok güzel."
SEED = 0
SPEED = 1.0


def load(ema_path, dec_path):
    ck = torch.load(ema_path, map_location="cpu", weights_only=True)
    model = Acoustic(ck["cfg"], ck["vocab"], bool(ck["cfg"].get("shared_ada", True)))
    model.load_state_dict(ck["ema"])
    dk = torch.load(dec_path, map_location="cpu", weights_only=True)
    sd = dict(dk["G"])
    for key in [k for k in sd if k.endswith("weight_g")]:
        g, v = sd.pop(key), sd.pop(key[:-1] + "v")
        sd[key[:-2]] = g * v / v.norm(dim=tuple(range(1, v.dim())), keepdim=True)
    keys = ("latent_dim", "ch", "rates", "kernels", "rb_kernels", "rb_dilations")
    decoder = Decoder(**{k: dk["cfg"][k] for k in keys if k in dk["cfg"]})
    decoder.load_state_dict(sd)
    return model.float().eval().requires_grad_(False), decoder.float().eval().requires_grad_(False)


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: dump_ema_fixtures.py <ema.pt> <decoder.pt> <out_dir>")
    torch.set_grad_enabled(False)
    model, decoder = load(sys.argv[1], sys.argv[2])
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    engine = Engine(model, decoder, "cpu")

    ((text, pause),) = chunk(TEXT, SPEED)
    piece = engine.piece(text, pause, (SEED * 1_000_003 + 0) % 2**63)
    engine.plan([piece], SPEED)
    noise = engine.noise(piece)
    engine.think([piece])

    # The aligner's cond, recomputed as `sound_stage` does on the unpadded piece.
    dur, mask = piece.dur[None], torch.ones(1, piece.letters, dtype=torch.bool)
    cw, wstart = piece.cw[None], piece.wstart[None]
    c = dur.clamp(min=1e-4) * mask
    done = c.cumsum(-1)
    before = done - c
    total = torch.zeros_like(c).scatter_add_(1, cw, c).gather(1, cw)
    cp = ((done - before.gather(1, wstart) - 0.5 * c) / total.clamp(min=1e-8)).clamp(0.0, 1.0) * mask
    cond = model.aligner(piece.h[None], cw, cp, piece.fw[None], piece.fp[None], mask, cw.shape[1])[0]

    audio = decoder(piece.latents[None].transpose(1, 2), None)[0]
    counts = torch.bincount(piece.fw, minlength=int(piece.cw[-1]) + 1)

    arrays = {
        "ids": (piece.ids, np.int32), "cw": (piece.cw, np.int32), "wstart": (piece.wstart, np.int32),
        "counts": (counts, np.int32), "fw": (piece.fw, np.int32),
        "h": (piece.h, np.float32), "dur": (piece.dur, np.float32), "fp": (piece.fp, np.float32),
        "cond": (cond, np.float32), "noise": (noise, np.float32), "latents": (piece.latents, np.float32),
        "audio": (audio, np.float32),
    }
    meta = {"text": text, "seed": SEED, "speed": SPEED, "shapes": {}}
    for name, (t, dt) in arrays.items():
        a = t.detach().cpu().numpy().astype(dt)
        a.tofile(os.path.join(out, name + ".bin"))
        meta["shapes"][name] = list(a.shape)
        print(f"  {name}: {a.shape} {dt.__name__}")
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
