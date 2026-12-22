# exl3_ds41r

Resident-only EXL3 (mul1) service for DeepSeek-V4.1-Flash packs on mlx-serve's own
`deepseek_v41` model: the trunk's trellis linears, the LM head, the DSpark stages and the
routed expert banks run from the pack's shards on turboexl3's Metal kernels. No
`experts.bin` streaming bank — a pack that carries one is refused by name
(`MLX_SERVE_EXL3_DS41_FUSED=0` etc. below do not change that).

Serves standard exllamav3 packs resident, e.g.
`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (199 GiB core) beside Engram tables
held however the core keeps them (streamed LRU or resident GPU buffers, core-side choice).

## Prefill on non-NAX GPUs

turboexl3 refuses routed prefill rows above its decode width off-NAX (its prefill chain is
built on MLX's NAX tiles). This plugin answers in three tiers, by row count:

- **≤16 rows**: turboexl3's decode form, as shipped.
- **≤1024 rows**: the same decode form in 16-row token chunks (`moeChunked`).
- **above**: sorted by expert, batched prepare, then either the fused trellis GEMM
  (`src/fused_gemm.metal`, default on: one launch per expert segment decodes each W tile
  into shared memory per K block and FMA's against the prepared activations — the exact
  EXL3 numerics, no dequantized round trip) or, with `MLX_SERVE_EXL3_DS41_FUSED=0`, the
  grouped fallback (per-expert `t3.linear` through its dequantize+matmul path).

Measured on an M3 Ultra with the 1214 pack (30k-token cold prompt): fused ~1,200–1,500
tok/s prefill, grouped ~600 tok/s. Decode is turboexl3's either way (~50 tok/s).

## Environment

| Variable | Effect |
|---|---|
| `MLX_SERVE_EXL3_DS41_FUSED=0` | Disable the fused trellis GEMM (grouped fallback instead) |

## Companion core change

Resident ext decode needs mlx-serve's `routed()` to dispatch ext experts to
`routedOutside` (one line in `deepseek_v41.zig`); without it the decode fallbacks call the
dense gather path on empty banks. The Engram GPU-resident arm and auto-sized LRU are also
core-side (`engram_gpu.zig` there).

Derived from `turboexl3_ds41` (see NOTICE); the streamed-bank lane is removed here.
