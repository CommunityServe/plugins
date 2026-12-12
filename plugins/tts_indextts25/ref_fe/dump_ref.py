#!/usr/bin/env python3
"""Dump every recorded intermediate of the reference W2V-BERT and CAMPPlus as an oracle for the Zig port.

    dump_ref.py --ref <dir> --weights <dir> <out_dir> <stage_dir>     (venv python: mlx 0.32.5)

`--ref` holds the reference converter (`indextts_fe.py`) and its WIndexTTS checkout. `--weights` holds
`w2v_bert.safetensors` and `campplus.safetensors`.

The script writes `<out_dir>/<stage>.npy` (raw little-endian, no header) and `<out_dir>/stages.json`
(`stage -> shape, dtype`). The reference modules run untouched. The script wraps each class's `__call__` so that
its output is recorded under the attribute path of the module that produced it. Inputs are `<stage_dir>/<name>.bin`
with the shapes in the `shapes.json` beside them. Stages:

  w2v.<path>          feature projection, then per encoder layer i in 0..16 (17, since `return_layer == i + 1`): `encoder_layers.i`, its `ffn1`,
                      `self_attn`, `conv_module`, `ffn2`; `w2v.in` (the f16 cast `Frontend.extract_spk_cond` makes), `w2v.out`, `w2v.attn_mask`
  w2v_masked.<path>   the same stages (no attention mask) for a mask whose last MASKED frames are padding
  campplus.<path>     head, every xvector stage and every block layer, transit, BN (`*.nonlinear.batchnorm`), `campplus.out`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

REF: Path  # set by main(): the reference converter's folder, with its WIndexTTS checkout
WEIGHTS: Path  # set by main(): w2v_bert.safetensors and campplus.safetensors
STAGE: Path  # set by main(): the upstream pipeline's stage inputs and their shapes.json
W2V_LAYER = 17
MASKED = 7

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ref", required=True, help="the folder holding indextts_fe.py and the WIndexTTS checkout")
p.add_argument("--weights", required=True, help="the folder holding w2v_bert.safetensors and campplus.safetensors")
p.add_argument("out_dir", help="where to write the stages")
p.add_argument("stage_dir", help="the upstream pipeline's stage inputs and their shapes.json")
a = p.parse_args()
REF, WEIGHTS = a.ref, a.weights
sys.path.insert(0, str(REF))
import indextts_fe as fe  # noqa: E402

REC: dict[str, mx.array] = {}
NAMES: dict[int, str] = {}

def name_modules(root: nn.Module, prefix: str) -> None:
    def walk(m: object, path: str) -> None:
        NAMES[id(m)] = path
        items = list(dict.items(m)) if isinstance(m, dict) else list(vars(m).items())
        for k, v in items:
            if isinstance(v, nn.Module):
                walk(v, f"{path}.{k}")
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, nn.Module) for x in v):
                for i, x in enumerate(v):
                    walk(x, f"{path}.{k}.{i}")

    walk(root, prefix)


def record(*classes: type, suffix: str = "") -> None:
    for cls in classes:
        orig = cls.__call__

        def wrapped(self, *a, _orig=orig, _s=suffix, **kw):
            out = _orig(self, *a, **kw)
            REC[f"{NAMES[id(self)]}{_s}"] = out
            return out

        cls.__call__ = wrapped


def load(name: str) -> tuple[np.ndarray, list[int]]:
    shapes = json.loads((STAGE / "shapes.json").read_text())
    meta = shapes[name]
    return np.fromfile(STAGE / f"{name}.bin", dtype=np.float32).reshape(meta["shape"]), meta["shape"]


def flush(out_dir: Path) -> None:
    mx.eval(*REC.values())
    meta = {}
    for k, v in REC.items():
        np.asarray(v, dtype=np.float32).tofile(out_dir / f"{k}.npy")
        meta[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
    (out_dir / "stages.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    for k in sorted(meta):
        print(f"{k:58} {meta[k]['dtype']:8} {meta[k]['shape']}")


def main() -> int:
    global STAGE
    out_dir, STAGE = a.out_dir, a.stage_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fe.use_checkout(REF / "WIndexTTS")
    from windextts_mlx.models import campplus, w2v2_bert

    w2v = w2v2_bert.Wav2Vec2BertConformer()
    n_w2v = fe.load_into(w2v, fe.load_safetensors(WEIGHTS / "w2v_bert.safetensors"))
    cam = campplus.CAMPPlus(feat_dim=80, embedding_size=192)
    n_cam = fe.load_into(cam, fe.load_safetensors(WEIGHTS / "campplus.safetensors"))
    print(f"weights: w2v {n_w2v} tensors, campplus {n_cam}; projection weight {w2v.feature_projection.projection.weight.dtype}")

    name_modules(w2v, "w2v")
    name_modules(cam, "campplus")
    record(w2v2_bert._FP, w2v2_bert.Wav2Vec2BertFeedForward, w2v2_bert.Wav2Vec2BertSelfAttention,
           w2v2_bert.Wav2Vec2BertConvolutionModule, w2v2_bert.Wav2Vec2BertEncoderLayer)
    record(campplus.FCM, campplus.BasicResBlock, campplus.CAMLayer, campplus.CAMDenseTDNNLayer,
           campplus.TDNNLayer, campplus.TransitLayer, campplus.DenseLayer, campplus.StatsPool, campplus.Seq)
    record(campplus.BN1d, suffix=".batchnorm")

    feat, feat_shape = load("w2v_bert.feat")
    mask = np.fromfile(STAGE / "w2v_bert.mask.bin", dtype=np.int32).reshape(json.loads((STAGE / "shapes.json").read_text())["w2v_bert.mask"]["shape"])
    assert feat_shape == [1, 149, 160] and mask.shape == (1, 149), (feat_shape, mask.shape)

    wb = w2v.feature_projection.projection.weight.dtype
    REC["w2v.in"] = mx.array(feat).astype(wb)
    h = w2v(REC["w2v.in"], mx.array(mask), return_layer=W2V_LAYER)
    REC["w2v.out"] = h
    plain = dict(REC)

    attention_mask = mx.array(mask)
    REC["w2v.attn_mask"] = mx.broadcast_to(
        mx.where(attention_mask[:, None, None, :], 0.0, mx.finfo(h.dtype).min), (h.shape[0], 1, h.shape[1], h.shape[1])
    )

    masked = mask.copy()
    masked[0, -MASKED:] = 0
    REC["w2v_masked.in"] = mx.array(feat).astype(wb)
    REC["w2v_masked.out"] = w2v(REC["w2v_masked.in"], mx.array(masked), return_layer=W2V_LAYER)
    # The masked run ran the same modules, so it replaced the all-ones run's records; `plain` holds those.
    for k in [k for k in REC if k.startswith("w2v.") and k not in ("w2v.in", "w2v.out", "w2v.attn_mask")]:
        REC[f"w2v_masked.{k[len('w2v.'):]}"] = REC[k]
    REC.update(plain)

    fbank, fbank_shape = load("campplus.fbank")
    assert fbank_shape == [298, 80], fbank_shape
    f = mx.array(fbank)[None]
    REC["campplus.in"] = f - f.mean(1, keepdims=True)
    REC["campplus.out"] = cam(REC["campplus.in"])

    flush(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
