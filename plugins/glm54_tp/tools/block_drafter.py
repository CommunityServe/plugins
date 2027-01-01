#!/usr/bin/env python3
"""Makes a published DFlash 2 drafter for GLM-5.4 (RedHatAI/GLM-5.4-DFlash2) a shard of the pack.

usage: block_drafter.py <folder with the drafter's config.json and model.safetensors> <out folder> [--bits 4]

Writes model-dflash.safetensors and model-dflash.json. The projections are quantized at group 64, with BF16 scales. Norms,
the convolutions' fixed kernels and the selector stay as published. Each rank holds the whole drafter, so both Macs get
the same file. `draft_layer.py --add <written shard> <pack folder>` lists it in the pack's index. Needs mlx.
"""
import argparse, os, shutil
import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=4, choices=(4, 8, 16))
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    out = {}
    for k, x in mx.load(os.path.join(o.source, "model.safetensors")).items():
        base, leaf = k.rsplit(".", 1)
        if o.bits < 16 and leaf == "weight" and x.ndim == 2 and not base.startswith("candidate_selector"):
            w, s, b = mx.quantize(x.astype(mx.float32), group_size=64, bits=o.bits)
            out |= {f"dflash.{base}.weight": w, f"dflash.{base}.scales": s.astype(mx.bfloat16), f"dflash.{base}.biases": b.astype(mx.bfloat16)}
        else: out["dflash." + k] = x.astype(mx.bfloat16)
        mx.eval(list(out.values()))
    path = os.path.join(o.out, "model-dflash.safetensors")
    # MLX adds the ending itself where a name lacks it.
    mx.save_safetensors(path + ".part.safetensors", out, metadata={"format": "mlx"})
    os.rename(path + ".part.safetensors", path)
    shutil.copyfile(os.path.join(o.source, "config.json"), os.path.join(o.out, "model-dflash.json"))
    print(path, os.path.getsize(path) / 1e9, "GB,", len(out), "tensors")


if __name__ == "__main__": main()
