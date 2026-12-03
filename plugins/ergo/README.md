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
      routed: OCP MXFP4 (U8 -> U32 + UE8M0 g32) ReLU^2 -> per-expert FP32 RMSNorm -> weighted sum
      shared: ReLU^2 up/down ([in, out]) -> FP32 RMSNorm -> add to routed sum
    h = rms_norm(float32(ffn), post_ffn_norm, eps=1e-12)
    residual = b * h + r * residual

  final = rms_norm(residual, norm, eps=1e-12) -> round to BF16 -> FP32 matmul(pre-cast output.weight) -> FP32 logits
```

## What it serves and what it refuses

- **Serves:** `model_type == "ergo"` with BF16 dense/attention/shared projections, `quantization_config.quant_method == "mxfp4"` OCP MXFP4 routed experts, `sigmoid_topk` routing, and optional `abi.LayerSpan` pipeline splits (`ModelTable.dist`, `WeightHooks.keep_key`).
- **Pre-cast LM head:** `output.weight` (`BF16 [262144, 8192]`) is cast once to resident FP32 at load (freeing the BF16 copy and billing `+V * H * 2` bytes via `WeightHooks.resident_bytes`). Quantized `output.weight` is refused by name.
- **Refuses by name:** non-`mxfp4` foreign `quant_method`, `moe_latent_size != 0`, non-`sigmoid_topk` routing, `tie_word_embeddings == true`, `moe_expert_output_rms_norm == false`, `shared_intermediate_size == 0`, out-of-range layer spans, and direct `table.forward` on partial ranks.

## Measured numbers

Hardware: 3x Apple M5 Ultra Mac Studios (256 GB unified memory each, macOS 27.2.1), Thunderbolt 5 JACCL RDMA mesh, `Amazon-FMR/Ergo` (`583.1 GiB`, 65 shards), `--dist pipeline --dist-size 3 --dist-split 20`.

| Workload | Decode | Prefill | Notes |
|---|---:|---:|---|
| Real `Amazon-FMR/Ergo` (583.1 GiB, PP3, 28 tok, cold) | `7.5 tok/s` | `28.1 tok/s` | R0 `[0,20)` 195.9 GiB wired / 33.8 GiB free; W1 `[20,42)` 204.7 GiB / 46.6 GiB; W2 `[42,64)` 204.8 GiB / 41.8 GiB |
| Real `Amazon-FMR/Ergo` (583.1 GiB, PP3, 28 tok, warm) | `8.2 tok/s` | `50.2 tok/s` | Second request verifying clean offset-0 reset; per-rank shard skipping opens `21 / 22 / 22` of 65 shards |
| Synthetic 12-layer 3-shard Ergo (PP3 vs SOLO, 317 tok, `--prefill-chunk 64`, 5 chunks) | `32/32` exact | `0.000e+00` max logprob diff | Both token and top-5 logprob diff `0.000e+00` across SWA-8 rollover and global NoPE layers `3, 7, 11` |

Not measured on the real 583.1 GiB pack at the final commit: the 583.1 GiB bring-up ran prior to the FP32 RoPE table fix (`f64 -> f32`); multi-chunk prefill (`>1` chunk) and logit parity were verified on the live 3-Mac TB5 RDMA synthetic 12-layer pack instead. Pipeline parallelism is sequential across ranks (~1x single-Mac memory bandwidth); fast decode requires tensor parallelism (planned next).

## Install

```bash
scripts/install.sh ergo
```

Multi-Mac serving of `Amazon-FMR/Ergo` requires an `mlx-serve` build with generic `ModelTable.dist` N-rank pipeline support (`--dist pipeline --dist-size 3 --dist-split 20`).
