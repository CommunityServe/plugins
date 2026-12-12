# Amazon Ergo (`ergo`)

Out-of-tree `mlx-serve` model plugin for `ErgoForCausalLM` (`Amazon-FMR/Ergo`).

## Architecture

```
tok_embeddings (F32 [V, H]) -> residual (FP32)
  for each layer i in span_start..span_end:
    x = rms_norm(residual, attention_norm, eps=1e-12) -> BF16
    q, k, v = split(wqkv(x)) -> FP32 q_norm / k_norm -> BF16
    if (i + 1) % global_attention_every_n_layers == 0:
      global NoPE (+ optional sqrt(global_attention_scale) on Q/K)
    else:
      SWA-512 + interleaved GPT-J RoPE (FP64 angles -> FP32 cos/sin tables, applied in FP32)
    h = rms_norm(float32(wo(attn)), post_attention_norm, eps=1e-12)
    residual = b * h + r * residual   # spherical gates: b = sigmoid(w), r = sqrt(1+b)*exp(-0.5*softplus(w))

    x = rms_norm(residual, ffn_norm, eps=1e-12) -> BF16
    if i < num_dense_blocks:
      ffn = down(relu(up(x))^2)
    else:
      router: FP32 matmul(x, gate_kernel) -> sigmoid -> top-k on (scores + router_bias)
              -> gather unbiased scores -> sum-norm * routed_scaling_factor
      routed: OCP MXFP4 (U8 -> U32 + UE8M0 g32) or ergoq-1 EXL3 (mul1 K2-K6, tile_major ONE_ROW_COOP + fused ReLU^2 bridge)
              -> per-expert FP32 RMSNorm -> weighted sum
      shared: ReLU^2 up/down (BF16 or EXL3) -> FP32 RMSNorm -> add to routed sum
      (under --dist tensor EXL3: EP reduces local full-width experts before all_sum -> [2*bs, H], 4.5x smaller RDMA)
    h = rms_norm(float32(ffn), post_ffn_norm, eps=1e-12)
    residual = b * h + r * residual

  final = rms_norm(residual, norm, eps=1e-12) -> round to BF16 -> pre-cast FP32 or EXL3 output head -> FP32 logits
```

## What it serves and what it refuses

- **Serves:** `model_type == "ergo"` with either `quant_method == "mxfp4"` (BF16 dense/attention/shared + OCP MXFP4 routed experts + pre-cast FP32 LM head) or `quant_method == "exl3"` (`codebook == "mul1"`, `layout == "ergoq-1"`, K2-K6 trellis weights across attention/dense/shared/routed/head), `sigmoid_topk` routing, N-rank pipeline splits (`--dist pipeline`, `WeightHooks.keep_key`), N-rank tensor/expert parallelism (`--dist tensor`, `DistHooks.supports_tensor`, disk-backed `tok_embeddings` + rank-0 LM head for 2x256 GB fit), and `Amazon-FMR/Ergo-dspark` sidecar speculation (`SpecHooks.trunk_weight` with compact 4-bit affine draft embed/head on EXL3 rank 0).
- **Refuses by name:** foreign `quant_method` other than `mxfp4`/`exl3`, non-`mul1` EXL3 codebook, non-`ergoq-1` EXL3 layout, non-128-aligned EXL3 dimensions, quantized `output.weight` on MXFP4, `moe_latent_size != 0`, non-`sigmoid_topk` routing, `tie_word_embeddings == true`, `moe_expert_output_rms_norm == false`, `shared_intermediate_size == 0`, out-of-range layer spans, uneven TP splits, and direct `table.forward` on partial ranks.

- **Treats the pack as untrusted:** `config.json` sizes have upper bounds (`untrusted.zig`) and a malformed `quantization_config`, boolean, float or `bos_token_id` is refused by name; every loaded tensor's shape is checked against the config before a kernel indexes it; the disk-backed `tok_embeddings` opens only a plain shard name inside the pack's folder (`disk_embed.zig`: `O_NOFOLLOW`, regular files only, offsets checked against the file's size).

## Measured numbers

Hardware: Apple M5 Ultra Mac Studios (256 GB unified memory each, macOS 27.2.1), Thunderbolt 5 JACCL RDMA mesh, `MLX_ENABLE_TF32=0`, `iogpu.wired_limit_mb=0`.

| Workload | Decode | Prefill | Notes |
|---|---:|---:|---|
| `HawkBearPig/Ergo-EXL3-3.23bpw` (424.9 GiB, **TP2/EP2 plain**, 2x256 GB) | `25.3-25.5 tok/s` | `460.5` (2K) / `519.7 tok/s` (4K) | `39.3 ms/tok` (`+17%` decode vs `21.8` unboosted; `+65%` 4K prefill vs `314.2` TP2 sharded); `pressure=1`, `33.7 / 22.7 GiB` free |
| `HawkBearPig/Ergo-EXL3-3.23bpw` + `Ergo-dspark` (**TP2/EP2**, `block_size=9`) | `29.3 tok/s` thinking (`w8 = 43.1 tok/s`) | `176.8-184.0 tok/s` (short) | `w8 = 23.18 ms/tok` active drafting (`3.5-4.0` acc/rnd); `pressure=1`, `30.0 / 22.7 GiB` free |
| `HawkBearPig/Ergo-EXL3-3.23bpw` (424.9 GiB, TP4 plain) | `29.8-30.0 tok/s` | `214-341 tok/s` | `33.55 ms/tok` (`+60%` vs MXFP4 TP4); `104.9 GiB` R1-R3, `114.6 GiB` R0 |
| `HawkBearPig/Ergo-EXL3-3.23bpw` + `Ergo-dspark` (TP4, `block_size=9`) | `34.1 tok/s` thinking | `246.5 tok/s` | Active DSpark `w8 = 26.87 ms/tok` (`37.2 tok/s`); `166/166` exact match on `fib(n)` (`29.9 tok/s`) |
| `Amazon-FMR/Ergo` (583.1 GiB MXFP4, TP4 plain, BF16 `all_sum`) | `18.7 tok/s` | `183-325 tok/s` | `53.5 ms/tok`; `148.5 GiB` R1-R3, `152.7 GiB` R0 |
| `Amazon-FMR/Ergo` + `Ergo-dspark` (TP4, `block_size=9`) | `39.4 tok/s` code / `21.0` thinking | - | `2.18x` on `fib(n)` (`4.18` acc/rnd, `166/166` exact); `163.2 GiB` R0 |
| `Amazon-FMR/Ergo` (583.1 GiB, PP3 `--dist-split 20`, 28 tok, warm) | `8.2 tok/s` | `50.2 tok/s` | `195.9 / 204.7 / 204.8 GiB` wired across 3 ranks (`21 / 22 / 22` shards opened) |
| Synthetic 4-layer EXL3 K2-K6 (TP2 vs SOLO) | `16/16` exact | `16/16` exact (148 tok NAX) | `tok0_lp_diff = 0.0011` (decode) / `0.0054` (148-tok prefill) |

## Build and test

```bash
scripts/build.sh ergo                                       # from the repo root: the MLX-free tests (config, dist, disk_embed, untrusted), then ReleaseFast
../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir>     # in this folder, on a Metal device
```

Run `gpu-test` with the repo's pinned Zig (`scripts/setup.sh` stages it at `.zig-toolchain/`), never a system Zig.
`<dir>` is the `lib/mlx/lib` of an mlx-serve checkout at `MLX_SERVE_REF` after its `scripts/build-mlx.sh`: the kit's
`testHost` reads the stage's stamp (`lib/mlx/.version`) and stops unless it equals the kit's MLX pin (`mlx.version`).
`gpu-test` covers EP2 against SOLO, DSpark bs=9, batched B>1 and NAX `projectRows` at 9..16 rows (skipped without NAX).
It links the server's MLX and installs the `Host` table's shims, as the server does.

## Install

```bash
scripts/install.sh ergo
```

Multi-Mac tensor/expert parallelism (`--dist tensor`) and `ergoq-1` EXL3 `.suh`/`.svh` F16 preservation require an `mlx-serve` build with `ddalcu/mlx-serve#1459`.
