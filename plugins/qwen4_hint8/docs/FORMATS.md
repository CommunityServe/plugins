# HINT8 and HINT4L in `qwen4_hint8`

This page says which HINT8 and HINT4L forms the `qwen4_hint8` plugin loads, how a pack stores them, and how the
plugin claims a pack. The format itself (the names, the rotation, the quantizer, the fold, the HINT4L tables and the
M8 table's provenance) is defined once, in the HINT8 and HINT4L standard, which is not in this repository. Where this
page and the code disagree, the code wins.

## Summary

The plugin serves Qwen4-35B-A3B in three forms: raw BF16, HINT8 for every quantized linear, and a HINT8 trunk with
HINT4L-G16-M8 routed experts. HINT8 is `I8-H256-B256F` when K > 256 and `I8-H256-RF` when K = 256. HINT4L-G16-M8
(`L4G16M8-H256-B256F`, 4.625 bits per weight) is the canonical expert format. The loader also accepts the HINT4L-G16
and HINT4L-G32 expert variants. It loads HINT4L only for stacked experts.

## 1. What the loader accepts

| Form | Where | Loaded | Source |
|---|---|---|---|
| HINT8 (`I8-H256-B256F`, `I8-H256-RF` at K = 256) | Any linear and stacked experts | Yes | `src/load.zig` `loadLinear`; `src/hint8_moe.zig` |
| HINT4L-G16-M8 (`hint4l-g16-m8`), canonical | Stacked experts | Yes (U8 selectors) | `src/hint8_moe.zig` `validateHint4lExperts` |
| HINT4L-G16 (`hint4l-g16`) | Stacked experts | Yes (U64 selectors) | same |
| HINT4L-G32 (`hint4l-g32`) | Stacked experts | Yes (U32 selectors) | same |
| HINT4L-G8, HINT4L-G16B | Any | No: G8 selectors fail the shape check, and no `.biases` tensor is read | same |
| `hint4l-g16-m6` | Any | No: its U8 selectors would decode through the 256-row M8 table, which is the wrong table | same |
| Any HINT4L form | Single matrix (trunk) | No: `loadLinear` reads only I8 as quantized and casts any other dtype to bf16 | `src/load.zig` `loadLinear` |
| Raw BF16 | Anywhere | Yes | `src/load.zig` |

The loader reads the format from the dtype of `.weight` (I8 is HINT8, U8 is HINT4L) and the HINT4L variant from the
selector dtype (U8 is G16-M8, U64 is G16, U32 is G32). Every HINT4L expert tensor's dtype and shape is checked, and 256
must divide K.

## 2. Tensors on disk

| Format | Tensors | Dtype and shape |
|---|---|---|
| Raw BF16 | `.weight`, or the unsuffixed stacked tensor `experts.{gate_up,down}_proj` | BF16 [N, K] or [E, N, K] |
| HINT8, single matrix | `.weight`, `.scales` | I8 [N, K]; F32 [N] when K = 256 (`RF`), else F32 [K/256, N] block-major |
| HINT8, stacked experts | `.weight`, `.scales` | I8 [E, N, K]; F32 [E, N, K/256] |
| HINT4L-G16-M8, stacked experts | `.weight`, `.mscales`, `.scales` | U8 [E, N, K/2]; U8 [E, N, K/16]; F32 [E, N, K/256] |
| HINT4L-G16, stacked experts | `.weight`, `.mscales`, `.scales` | U8 [E, N, K/2]; U64 [E, N, K/256]; F32 [E, N, K/256] |
| HINT4L-G32, stacked experts | `.weight`, `.mscales`, `.scales` | U8 [E, N, K/2]; U32 [E, N, K/256]; F32 [E, N, K/256] |

A single matrix stores its scales block-major, [K/256, N], the layout TurboNAX's `gemmI8Block` reads. Stacked experts
store scales and selectors row-contiguous per expert, [E, N, …], so one expert row stays together for the MoE gather
kernels. For Qwen4-35B-A3B, the stacked experts are `mlp.experts.gate_up_proj` (N = 2 × intermediate, K = hidden) and
`mlp.experts.down_proj` (N = hidden, K = intermediate). The loader converts non-F32 single-matrix HINT8 scales to F32.

The bit packing of the 4-bit codes and selectors, and the shapes of the variants the plugin does not load, are in the
standard's Section 7.

## 3. `config.json` markers and the claim

The HINT8 converter (`scripts/convert_qwen4_hint8.py`) writes this block:

```json
"hint8_quant": { "format": "hint8", "block_size": 256, "hadamard": 256, "quantized_tensors": <count> }
```

The HINT4L quantizer (TurboNAX `tools/quantize/quantize_hint4l.py`) writes this block. `counts` holds the converted tensor counts; the other
fields record quantizer arguments:

```json
"hint4l_quant": {
  "trunk_format": "hint8", "expert_format": "hint4l-g16-m8", "emit_as_hint8": false,
  "hadamard": 256, "block_size": 256, "passes": 2, "alphas": [0.9, 1.0, 1.1],
  "bf16_scales": false, "gpu": true, "counts": { ... }
}
```

The plugin claims a pack of `model_type` `qwen4_moe` or `qwen4_moe_text` "by marker" when either block is present, so
it takes the pack before mlx-serve's built-in `qwen4_exp` (which claims "by type"). Without either block it claims "by
type", and a built-in that claims the pack wins that tie (README "What it serves"). It requires `format` = "hint8" in
`hint8_quant`, and `block_size` = 256 and `hadamard` = 256 in both blocks; any other value is a named error
(`config.zig`). It does not read `expert_format` or `trunk_format`: the tensors decide the format (Section 1).

## 4. Activations

In prefill, HINT8 linears and HINT4L experts share one set of `I8-H256-B256F` activations: the plugin rotates and
quantizes the input once. In decode (16 rows or fewer), the GEMVs multiply the weights by bf16 rotated activations
(f32 with `MLX_SERVE_QWEN4_XROT_F32=1`), so HINT4L decode runs W4A16 by default. `MLX_SERVE_QWEN4_W8A8_MOE=1` switches
the routed experts' decode to int8 activations (`src/hint8_moe.zig`).

## 5. The Qwen4-35B-A3B packs

The HINT4L quantizer sends each tensor to a class by its name (`quantize_hint4l.py`, `TRUNK_2D_SUFFIXES` and
`classify_tensor`). In the canonical `Qwen4-35B-A3B-HINT4L-M8` pack:

| Tensor family | Format |
|---|---|
| Attention (`q/k/v/o_proj`, `indexer.index_qk_proj`, `indexer.wk`) | HINT8 |
| GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`) | HINT8; `in_proj_a` and `in_proj_b` stay BF16 (not in `TRUNK_2D_SUFFIXES`) |
| Hyper-connections (`input_mix_weight_down/up`) | HINT8 |
| Shared expert (`gate/up/down`), PLE (`key/value_proj`, `fc_embedding`, `fc_hidden`) | HINT8 |
| `lm_head` | HINT8 |
| Routed experts (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) | HINT4L-G16-M8 |
| Norms, router (`mlp.gate`), embeddings, `ngram_embedding`, biases | Raw BF16 (skipped by `classify_tensor`) |
| The `mtp.*` head | Raw BF16 in the canonical pack; `classify_tensor` has no rule for `mtp.` names, so a run must exclude them |
