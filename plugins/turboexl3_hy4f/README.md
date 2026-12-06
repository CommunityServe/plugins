# turboexl3_hy4f

turboexl3_hy4f 0.1.0, by its maintainers (davidtai). Tested on Apple M5 Max, 128 GB.

## Summary

turboexl3_hy4f is a quant plugin for mlx-serve. It serves the EXL3 packs of Hy4-flash, exllamav3 quants of
tencent/Hy4-flash: OpensourceWTF/Hy4-flash-exl3 (codebook mcg) and turboderp/Hy4-flash-exl3 sc_2.00bpw repacked to the
same layout (codebook mul1). The model plugin `hy4f` runs the forward pass. This plugin loads the EXL3 weights
and runs their math on turboexl3's Metal kernels. The routed experts stay in GPU memory; nothing streams. You must
install the two plugins together.

## What it claims

The plugin claims a pack (by marker) when `config.json` has `model_type` `hy_v4_flash` and its
`quantization_config` has `quant_method` `exl3` and `codebook` `mcg` or `mul1`. It declines every other pack. A claimed
pack with a missing or out-of-range `text_config` field is refused by name (`Hy4ConfigField`, `Hy4SwigluLimit`).

The codebook is the pack's, read once at load. Every linear must carry that codebook's marker (`<base>.mcg` or
`<base>.mul1`, as exllamav3 stores it). A linear with the other codebook's marker is refused by name
(`Exl3CodebookMarkerMismatch`), and so is a linear with no marker (`Exl3CodebookUnsupported`). Every call decodes with
the pack's codebook.

## What runs where

| Part | Who runs it |
|---|---|
| iHC, attention, the indexer, Engram, norms, the router, the shared expert's activation, sampling | the `hy4f` model plugin |
| Every EXL3 linear: self_attn q_a, q_b, kv_a_proj_with_mqa, linear_gate, o_proj; layer 0's mlp; mlp routed_expert_down_proj, routed_expert_up_proj, shared_experts; lm_head | this plugin (`load_tensor`, `matmul`: turboexl3's `linear`) |
| The routed experts of layers 1-41, resident | this plugin (`load_bank`, `swiglu`: turboexl3's `moeSwiglu` at `silu_out`) |

`matmul` returns the stored output width. kv_a_proj_with_mqa is stored at 640 outputs (exllamav3 pads 576 to a multiple
of 128); the model plugin keeps the first 576.

The routed SwiGLU is exllamav3's: `min(silu(g), L) * clamp(u, -L, L)` with `L` = `text_config.swiglu_limit` (10). The
call must pass it as `Swiglu.limit_out`; a clamp before the SiLU (`Swiglu.limit`) is refused by name.

`load_bank` stacks `model.layers.L.mlp.experts.E.{gate,up,down}_proj.{trellis,suh,svh}` for E = 0 up to the router's
expert count (`model.layers.L.mlp.gate.weight` rows). Each layer's gate, up and down must have one rate turboexl3 admits (an even trellis width n from 16 to 128: K1 to K8, whole or fractional such as K2.5); different
layers may differ. Once stacked, each expert's own arrays are released from the source, so the experts are resident
once and the plugin's bill is the stored bytes.

## Configuration

At open the plugin sets turboexl3's configuration for Hy4-flash: the routed decode GEMVs at 4 output tiles a
threadgroup from two rows (form 9) with a 32-bit tile index, the dense chain at 2 output tiles from 5 rows with its lean
chunks on the matrix units, the routed prompt GEMMs' 32-bit offsets, and pg2's tabled tiles at the trunk shapes. On MUL1
packs the routed decode GEMVs and the routed prompt GEMMs read the MUL1 byte sums as subnormal halves (the same bytes).
Its diagnosis switches turn those off: `TURBOEXL3_HY4F_DEC_T1S=0` (decode) and `TURBOEXL3_HY4F_PF_T1S=0` (prompt rows;
`1` is the t 2^-10 variant, also the same bytes).

## Lossy option: int8 prefill (not exact, off by default)

`TURBOEXL3_HY4F_PF_INT8` (an option, read at load; `0` or unset, the default: the exact prefill) puts turboexl3's int8
GEMMs on for the routed experts' gate, up and down at prompt rows. Each activation goes in as int8, the products are
int8 matrix-unit sums, and each GEMM's epilogue rebuilds the weight. On a MUL1 pack (turboderp/Hy4-flash-exl3) the
deferred map's byte sum t is the int8 q = round((t - 510) / 4), rebuilt at the centered 509.5 (turboexl3's
`Config.pf_int8_c2` 1019). On an MCG pack the codeword's weight w is the int8 rint(w x 127 / 3.94921875) at that one scale.

| Value | What runs on int8 at prompt rows |
|---|---|
| `1` | the routed experts' gate, up and down GEMMs, a scale for each 128-wide activation block |
| `2` | the routed experts, one scale for each row |

Any other value refuses the load by name (`Hy4fPfInt8Switch`). Trunk linears, decode and verify rows stay exact. Where it is on, its GEMMs take the place of the byte-sum GEMMs (`TURBOEXL3_HY4F_PF_T1S`) at prompt rows. A line
at load names the level; turboexl3 logs an engage line where the int8 path first runs. turboexl3's
`src/models/hy4f/hy4f_int8_test.zig` holds each scheme to the exact chain at Hy4's routed geometry under both codebooks,
with a red check that must miss the bar.

## Tests

`zig build test`: the claim and validation (MLX-free), at both codebooks. `zig build gpu-test -Dmlx-lib=<dir>`: the table
over a synthetic pack against turboexl3's reference, at both codebooks. The conformance fixture (`mlx-serve plugin
check`) is the sc_2.00bpw pack's config (mul1). `zig build t3-test -Dmlx-lib=<dir>` (TURBOEXL3_GPU=1): turboexl3's suite, its Hy4
geometry tests in `src/models/hy4f/hy4f_test.zig`.
