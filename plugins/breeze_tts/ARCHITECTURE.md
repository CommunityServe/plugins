# Breeze TTS 2 Plugin Architecture

`breeze_tts` serves Breeze-TTS-2 on `/v1/audio/speech` inside `mlx-serve`. All inference runs on Apple Silicon GPUs via MLX C (`libmlxc`), supporting dense BF16 packs as well as 4/8-bit quantized packs (`mxfp4`, `mxfp8`, `affine`).

## Four-Stage Inference Pipeline

1. **T5Gemma2 Text Encoder (`Te` / `teCond`)**
   - Tokenizes prompt segments (`<bos>`, optional speaker slot `S0..S9`, optional `<ins_bos>...<ins_eos>` instruction, and text) and gathers host embeddings scaled by $\sqrt{d_{\text{te}}}$.
   - Runs hybrid sliding-window / full-attention encoder layers with zero-centered RMSNorm (`1 + w`) and GELU-tanh MLP, then projects into the backbone hidden dimension (`text_encoder_proj`).
   - For zero-shot voice cloning (`ref_audio` + `ref_text`), a lazily loaded Mimi encoder (`vendored/mimi_codec.zig`) encodes reference audio into 16-codebook frames spliced between `ref_text` and target text.

2. **Qwen3 Backbone (`b_layers`, 28 layers, 12.5 Hz)**
   - Prefills the text/reference sequence via `qwenForward`, then decodes one frame embedding per step via `qwenStep` to emit codebook-0 (`lm_head_t`, `2052` rows including `cb_eos = 2051`).
   - Uses QK-Norm + RoPE; single-batch scalar decode (`B == 1`) dispatches the kit's `fusedQkNormRope` kernel, while `B == 2` CFG decode uses the composed `qkNorm` + per-row RoPE path.

3. **Depth Decoder (`d_layers`, 12 layers, codebooks 1..15)**
   - For each frame, takes `[d_proj(backbone_hidden), d_proj(embed(cb0))]` as a 2-token prefill (`qwenForward16`) and steps through `cb = 2..15` (`qwenStep` at position `cb`), predicting each codebook via `heads_t[cb - 1]`.

4. **Sliced Mimi Codec (`vendored/mimi_codec.zig` / `decodeRange`)**
   - Converts completed `[frames, 16]` codebook tables into 24 kHz mono PCM in streaming chunks (`chunk_frames = 12` by default) that are prefix-exact with a full-utterance causal decode.
   - Temporarily caps the Metal buffer cache (`decode_cache_limit_bytes`) only inside `decodeWave()` where the upsampling wave stack allocates large transient buffers.

## Performance Architecture (v0.1.2)

### Pre-Allocated `KvBuffer`
- Both backbone (`bkv`) and depth (`dkv`) caches use `KvBuffer` (`[B, kh, cap, hd]` in `bfloat16`) updated in-place via `mlx_slice_update` and sliced to `[0..len)` via `viewK`/`viewV` for SDPA.
- Backbone caches grow in 256-token chunks (`KvBuffer.backbone_chunk = 256`).
- Depth caches allocate a fixed `cap = 16` (`KvBuffer.depth_cap = 16`) and reset logical length with `kvClear()` between frames, eliminating per-frame allocations and the legacy 4-frame `mlx_clear_cache()` stall.

### 2-Sync/Frame Device Loop & GPU Sampler
- `audio_table_dev`, `cb_offsets_dev`, `d_proj_t`, `lm_head_t`, and `heads_t[0..14]` stay resident on GPU in `bfloat16`/`int32`.
- `sampleGpu` runs entirely on device: optional B=2 CFG blend (`uncond + cfg_scale * (cond - uncond)`), deduplicated `cb0` repetition penalty (`mlx_take_axis` / `mlx_put_along_axis`), reserved codebook masking (`[max_code..cbv) -> -inf`), temperature scaling, `top_k` (`mlx_topk_axis`), `top_p` (descending sort + exclusive `mlx_cumsum_axis` nucleus mask), and draw (`mlx_argmax_axis` when `temperature <= 0`, otherwise `mlx_random_categorical` with split `mlx_random_key(seed)`).
- Each frame synchronizes with the host only twice:
  1. **Sync #1 (`cb0`)**: Read back the scalar `int32` token from `tok_arrs[0]` to check `cb_eos`.
  2. **Sync #2 (`cb15`)**: Chain `cb1..15` with `mlx_async_eval(tok_arrs[cb])`, concatenate all 16 tokens, launch `frameEmbedDev` asynchronously for the next backbone step, and perform one host readback of the 16-element `frame_toks` vector.

### B=2 Batched CFG (`BatchedCfgGeometry`)
When `instruction` is provided and `cfg_scale != 1.0`:
- **Depth decoder (`B = 2`)**: Conditional and unconditional hidden states are stacked on axis 0 (`[2, 1, b_hidden]`), projected once through `d_proj_t`, paired with broadcasted shared codebook embeddings, and run through a single `B = 2` `dkv` cache.
- **Backbone decode (`B = 2`)**:
  - Conditional (`L_c`) and unconditional (`L_u`, shorter because `<ins_bos>...<ins_eos>` is omitted) prompts are prefilled separately at `frame_i == 0`.
  - `stackBackboneKvForCfg` left-pads the unconditional KV cache by `pad = L_c - L_u` zeros on the sequence axis and stacks both into a single `[2, kh, cap, hd]` buffer.
  - `buildCfgMaskBuf` builds a `[2, 1, 1, total]` `bfloat16` additive mask (`0` everywhere on row 0; `-inf` on row 1 positions `0..pad`), sliced to `[2, 1, 1, L_c + step + 1]` at each decode step.
  - **Per-row RoPE invariant**: Row 0 was prefilled at `0..L_c-1` and row 1 at `0..L_u-1`, so decode step `t` (`frame_i - 1`) applies RoPE via `ropeApplyPos` with `.per_batch = .{ L_c + t, L_u + t }`, preventing unconditional positions from shifting by `pad`.

### Lockstep `Probe` Host Fallback
When `StreamSpec.probe != null` (used by `live parity vs oracle`), `synthesizeStream` routes through the serial `B = 1` host `FrameSampler` with f32 head/projector evaluation (`headRow`, `projectedRowF32`) so lockstep KL parity against the BF16 oracle stays below `0.001` nats.

## Contributor Guide

From the plugin-src checkout root:

```bash
cd plugins/breeze_tts

# 1. Fast MLX-free unit tests (runs in CI / scripts/build.sh)
../../.zig-toolchain/zig build mlx-free-test

# 2. Build ReleaseFast dylib
../../.zig-toolchain/zig build -Doptimize=ReleaseFast

# 3. Build and run live GPU tests (requires MLX-Serve.app frameworks + BF16 pack)
../../.zig-toolchain/zig build live-test-bin -Doptimize=ReleaseFast
BREEZE_MODEL=<path to the Breeze-TTS-2-mlx-bf16 pack> \
  ./zig-out/bin/live-test

# 4. End-to-end HTTP benchmark against mlx-audio
python3 bench/bench_tts.py all
```
