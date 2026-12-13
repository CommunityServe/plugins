# HINT8 and HINT4 in `qwen4_hint8`

This page says which HINT8 and HINT4 forms the `qwen4_hint8` plugin loads, how a pack stores them, and how the
plugin claims a pack. The format itself (the names, the rotation, the quantizer, the fold, the HINT4 tables and the
M8 table's provenance) is defined once, in the HINT8 and HINT4 standard, which is not in this repository. Where this
page and the code disagree, the code wins.

## Summary

Two packs ship with this version (section 5). Qwen4-35B-A3B-HINT4L (the HINT4L pack), the default and smaller pack,
has a HINT8 trunk and HINT4L routed experts. Qwen4-35B-A3B-HINT8 (the HINT8 pack), the larger and more accurate
pack, is uniform HINT8: every quantized tensor is HINT8, and the other tensors stay as the release stores them. HINT8 is
`I8-H256-B256F` when K > 256 and `I8-H256-RF` when K = 256. The loader also accepts raw BF16 (the release, which is the
reference), and the HINT4XL (`L4G16M8-H256-B256F`, 4.625 bits per weight) and HINT4M (`L4G32-H256-B256F`, 4.250 bits
per weight) expert formats. No pack in those other forms ships with this version. The loader reads HINT4 only for
stacked experts.

## 1. What the loader accepts

| Form | Where | Loaded | Source |
|---|---|---|---|
| HINT8 (`I8-H256-B256F`, `I8-H256-RF` at K = 256), the trunk format of both shipped packs and the HINT8 pack's expert format | Any linear and stacked experts | Yes | `src/load.zig` `loadLinear`; `src/hint8_moe.zig` |
| HINT4L (`hint4l-g16`), the HINT4L pack's expert format | Stacked experts | Yes (U64 selectors) | `src/hint8_moe.zig` `validateHint4lExperts` |
| HINT4XL (`hint4l-g16-m8`) | Stacked experts | Yes (U8 selectors) | same |
| HINT4M (`hint4l-g32`) | Stacked experts | Yes (U32 selectors) | same |
| L4G8 | Any | No: its selectors fail the shape check | same |
| L4G16B | Any | No: the `hint4l_quant` marker refuses it (`UnsupportedHint4lFormat`), because the shape check accepts its U64 selectors and no `.biases` tensor is read | `config.zig` `checkHint4lFormat` |
| `hint4l-g16-m6` | Any | No: the marker refuses it, because the shape check accepts its U8 selectors, which would decode through the 256-row M8 table | `config.zig` `checkHint4lFormat` |
| Any HINT4 form | Single matrix (trunk) | No: `loadLinear` reads only I8 as quantized and casts any other dtype to bf16 | `src/load.zig` `loadLinear` |
| Raw BF16 | Anywhere | Yes | `src/load.zig` |

The loader reads the format from the dtype of `.weight` (I8 is HINT8, U8 is HINT4) and the HINT4 format from the
selector dtype (U8 is HINT4XL, U64 is HINT4L, U32 is HINT4M). Every HINT4 expert tensor's dtype and shape is checked,
and 256 must divide K.

## 2. Tensors on disk

| Format | Tensors | Dtype and shape |
|---|---|---|
| Raw BF16 | `.weight`, or the unsuffixed stacked tensor `experts.{gate_up,down}_proj` | BF16 [N, K] or [E, N, K] |
| HINT8, single matrix | `.weight`, `.scales` | I8 [N, K]; F32 [N] when K = 256 (`RF`), else F32 [K/256, N] block-major |
| HINT8, stacked experts | `.weight`, `.scales` | I8 [E, N, K]; F32 [E, N, K/256] |
| HINT4XL, stacked experts | `.weight`, `.mscales`, `.scales` | U8 [E, N, K/2]; U8 [E, N, K/16]; F32 [E, N, K/256] |
| HINT4L, stacked experts | `.weight`, `.mscales`, `.scales` | U8 [E, N, K/2]; U64 [E, N, K/256]; F32 [E, N, K/256] |
| HINT4M, stacked experts | `.weight`, `.mscales`, `.scales` | U8 [E, N, K/2]; U32 [E, N, K/256]; F32 [E, N, K/256] |
| PLE n-gram table, BF16 | `…ngram_embedding.shard_<i>.weight` | BF16 [rows, 128] |
| PLE n-gram table, HINT4L (L4G16-B128F) | `…ngram_embedding.shard_<i>.weight` | U8 [rows, 72] |
| PLE n-gram table, HINT4XL (L4G16M8-B128F) | `…ngram_embedding.shard_<i>.weight` | U8 [rows, 76] |

An L4G16-B128F row holds 128 values in 72 bytes, with no rotation. Bytes 0–63 are the 4-bit codes (value k in byte k/2,
even k in the low nibble). Bytes 64–67 are a little-endian u32 whose nibble g selects the `HINT4_LUT_G16` row for
values 16g to 16g+15. Bytes 68–71 are the f32 scale s. Value k = bf16_rne(s × LUT[row][code]). An L4G16M8-B128F row
(76 bytes) has the same codes, then one byte per group at 64 + g naming a row of the 256-row `HINT4_LUT_G16_M8` (the
HINT4XL experts' table), then the f32 scale at bytes 72–75. The plugin decodes each row to BF16 as it gathers it, so the
PLE projection reads the same BF16 embedding as from a BF16 table.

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

`quantized_tensors` counts the source tensors that the converter quantized. In the HINT8 pack it is 523.

The HINT4 quantizer (TurboNAX `tools/quantize`, QUANTIZER.md) writes this block. This is the HINT4L pack's block,
shortened. `counts` holds the converted tensor counts, and the other fields record the quantizer's arguments:

```json
"hint4l_quant": {
  "trunk_format": "hint8", "expert_format": "hint4l-g16", "emit_as_hint8": false,
  "hadamard": 256, "block_size": 256, "passes": 2, "alphas": [0.9, 1.0, 1.1],
  "bf16_scales": false, "gpu": true, "rounding": "gptq", "counts": { ... }, ...
}
```

The plugin claims a pack of `model_type` `qwen4_moe` or `qwen4_moe_text` "by marker" when either block is present, so
it takes the pack before mlx-serve's built-in `qwen4_exp` (which claims "by type"). Without either block it does not
claim the pack, unless `MLX_SERVE_QWEN4_CLAIM=all` is set; then it claims it by marker (README "What it serves"). It
requires `format` = "hint8" in `hint8_quant`, and, in both blocks, `block_size` = 256 and `hadamard` = 256 where
present (a missing field counts as 256); any other value is a named error (`config.zig`). The tensors decide the
decoder (Section 1). Unless `emit_as_hint8` is true, the plugin also refuses an `expert_format` other than
`hint4l-g16`, `hint4l-g16-m8`, `hint4l-g32`, `hint8` or `raw`, and a `trunk_format` other than `hint8` or `raw`, with
`UnsupportedHint4lFormat`.

A pack whose n-gram table is HINT4L carries this block (TurboNAX `tools/quantize/quantize_ple_ngram.py`, which rounds
each row by GPTQ on the PLE projection's Gram matrix; other fields record the rounding):

```json
"ple_ngram_quant": { "format": "L4G16-B128F", "row_width": 128, "row_bytes": 72, "lut": "HINT4_LUT_G16",
  "rotation": "none", "lut_sha256": "3f7de03b…", "rounding": "gptq", ... }
```

A HINT4XL table's block has `"format": "L4G16M8-B128F"`, `"row_bytes": 76`, `"lut": "HINT4_LUT_G16_M8"` and that table's
sha256 (5cce5a5b…). The plugin requires each format's own values, the sha256 of the table it decodes with, and
`ple_embed_dim` = 128 × the n-gram heads.

A pack whose table ships in its own repo leaves the shard tensors out and adds a block naming it:

```json
"ple_ngram_table": { "repo": "OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL", "dir": "Qwen4-35B-A3B-NGRAM-HINT4XL",
  "sha256": "<sha256 of the table's ple_ngram_table.json>" }
```

The table directory holds the shard tensors (with their own `model.safetensors.index.json`) and `ple_ngram_table.json`,
whose `format` object is the `ple_ngram_quant` marker of its rows. The plugin looks for the directory in
`MLX_SERVE_QWEN4_NGRAM_TABLE`, then in the pack, then next to the pack under `dir`. A table outside the pack must match
the pack's `ple_ngram_quant` format and, when the pack names one, its `sha256`; otherwise the load stops by name. Anything else is refused with `UnsupportedPleNgramFormat`. Without the block, the table must
be BF16.

## 4. Activations

In prefill, HINT8 linears and HINT4 experts share one set of `I8-H256-B256F` activations: the plugin rotates and
quantizes the input once. In decode (16 rows or fewer), the GEMVs multiply the weights by bf16 rotated activations
(f32 with `MLX_SERVE_QWEN4_XROT_F32=1`), so HINT4 decode runs W4A16 by default. `MLX_SERVE_QWEN4_W8A8_MOE=1` switches
the routed experts' decode to int8 activations (`src/hint8_moe.zig`).

## 5. The shipped packs

Two packs ship with this version. Qwen4-35B-A3B-HINT4L is the default pack and the smaller one (63.4 GB on disk).
Qwen4-35B-A3B-HINT8 is the larger pack and the more accurate one (78.8 GB on disk). The tool that made each pack chose
each tensor's format by the tensor's name. The tables below come from each pack's safetensors headers.

### 5.1 Qwen4-35B-A3B-HINT4L

The HINT4L pack stores these formats. Its `config.json` has a `hint4l_quant` block (section 3) with a `hint8_rounding`
record: GPTQ rounded the 425 HINT8 trunk tensors, and the 16 HINT8 tensors of the MTP head stay round-to-nearest. An
earlier build of the HINT4L pack has the same tensors and formats with a round-to-nearest trunk.

| Tensor family | Format |
|---|---|
| Attention (`q/k/v/o_proj`, `indexer.index_qk_proj`) | HINT8 |
| GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`) | HINT8; `in_proj_a` and `in_proj_b` stay BF16 |
| Hyper-connections (`input_mix_weight_down/up`) | HINT8 |
| Shared expert (`gate/up/down_proj`), PLE (`key/value_proj`), `lm_head` | HINT8 |
| Routed experts (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) | HINT4L (`.weight` U8, `.mscales` U64, `.scales` F32) |
| The `mtp.*` head | `fc_embedding`, `fc_hidden`, attention and shared expert in HINT8; routed experts in HINT4L; router and gates in BF16 |
| Norms, routers (`mlp.gate`, `shared_expert_gate`), `block_inject_weight`, convolutions, embeddings, `ngram_embedding`, the vision tower | Raw BF16 |

### 5.2 Qwen4-35B-A3B-HINT8

The HINT8 pack stores these formats. Its `config.json` has this `hint8_quant` block and no `hint4l_quant` block:

```json
"hint8_quant": { "format": "hint8", "block_size": 256, "hadamard": 256, "quantized_tensors": 523 }
```

| Tensor family | Format |
|---|---|
| Attention (`q/k/v/o_proj`, `indexer.index_qk_proj`) | HINT8 |
| GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`) | HINT8; `in_proj_a` and `in_proj_b` stay BF16 |
| Hyper-connections (`input_mix_weight_down/up`) | HINT8 |
| Shared expert (`gate/up/down_proj`), PLE (`key/value_proj`), `lm_head` | HINT8 |
| Routed experts (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) | HINT8, stacked: `gate_up_proj` I8 [256, 1024, 2048] with F32 [256, 1024, 8] scales, `down_proj` I8 [256, 2048, 512] with F32 [256, 2048, 2] scales (E = 256 experts) |
| The `mtp.*` head | `fc_embedding`, `fc_hidden`, hyper-connections, attention, shared expert and routed experts in HINT8; router and gates in BF16 |
| Norms, routers (`mlp.gate`, `shared_expert_gate`), `block_inject_weight`, GDN `A_log` and `dt_bias`, convolutions, embeddings, `ngram_embedding`, the vision tower | Raw BF16 |
| PLE index tensors (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) | I64, as in the release |

The hyper-connection rows cover each layer's attention and MLP hyper-connections and `hyper_connection_mixer`. The
`input_mix_weight_up` projections have K = 256, so they are `I8-H256-RF` with F32 [N] scales. Every other HINT8 single
matrix is `I8-H256-B256F`. Of the 523 quantized tensors, 505 are outside the `mtp.*` head (425 single matrices and 80
stacked expert tensors), and 18 are in it.

## 6. The DFlash2 drafter pack

The served drafter is a separate pack, Qwen4-35B-A3B-Dflash2, that `MLX_SERVE_QWEN4_DFLASH2_PATH` names. It holds one
`model.safetensors` of BF16 tensors (a 5-layer sliding-window drafter, hidden size 2048, block size 8, which reads the
trunk's hidden states at layers 19, 23, 27, 31 and 35) and a `config.json` with a `dflash_config` block. The plugin
quantizes `fc` and the layers' linears to 4 bits at load (`MLX_SERVE_QWEN4_DFLASH2_BITS=4`) and reads it through the kit's weight reader
(`src/dflash2.zig`). The drafter changes only which tokens are proposed; the trunk verifies every token, so the output
is the trunk's.
