# Amazon Ergo 1.1T

External plugin serving Amazon Ergo (1.1T MoE, 54.8B active/token) MLX packs:
64 layers, layer 0 dense, 63 MoE layers with 256 relu2 routed experts (top-8,
served packs use top-6 — see below) plus an always-on shared expert, per-expert
output RMSNorm, hybrid attention (48 sliding layers @512 with interleaved RoPE,
16 full NoPE layers), learned per-layer residual gates, and a 262144-word
untied head.

The pack format is this project's own MLX affine conversion of Amazon-FMR's
MXFP4 checkpoint (imatrix-guided mixed precision; the reference serving pack
`Ergo-1.1T-MLX-iQ458` is 461 GB, routed experts uniform 3-bit/g128, attention
4-bit, lm_head/embedding 8-bit, config top_k=6). Stock mlx-lm cannot load
Ergo; this plugin is the loader.

## Performance (measured, M3 Ultra 512 GB, macOS, this plugin)

- Decode: 20.0 tok/s single stream (top_k=6); prefill 227 tok/s (2,551-token prompt);
  4 concurrent decode requests: correct outputs, batched decode engaged.
- DSpark sidecar (`Ergo-dspark`, block 8): binds and drafts, but acceptance on the
  3-bit target measures 0.75-1.38 accepted/round (engine gate 1.80) across
  temperature/block-size/tap variants, so it auto-disables. Retest pending on the
  GPTQ pack. Without the sidecar symlink/--drafter, plain decode is unaffected.
- Not measured: >32k-context decode with KV quantization (slower at 32k here:
  15.6 vs 18.3 tok/s at 8-bit KV), ANE prefill (qwen3_5-family only).

## Notes

- Weights are held resident; the pack plus runtime needs ~476 GB, so callers
  should budget accordingly (the server's wired-limit preflight will refuse
  undersized machines).
- Chat-mode thinking channel is fragile at 3-bit (occasional repetition loops
  after turn end); completions are stable. Repetition penalties help.
