# ideogram46

Text-to-image media plugin for Ideogram 4.6 dev MLX packs (`Ideogram46Pipeline`, e.g. `Ideogram-4.6-dev-fp8`).
Claims packs by `ideogram46` model type or by the `Ideogram46Pipeline` marker in `model_index.json`.

The plugin runs the Qwen3-VL text encoder (13 activation taps), the 34-layer adaLN DiT and the Flux2 VAE decoder
in-process: fp8 weights are dequantized at load, the DiT block linears are quantized to MLX affine int8 (group 64,
matching the reference MLX transformer's `bits=8` path), the Qwen BPE tokenizer + caption JSON / chat wrapper match
the reference pipeline, and the 12-step `V4_6_TURBO_12` logit-normal sampler decodes to an RGB8 PNG. Text-to-image is
served through `POST /v1/images/generations` with `prompt`, `width`, `height` and `seed`.

## Measured

Apple M3 Ultra, 512 GB unified memory, `mlx-serve` 26.12.4, `Ideogram-4.6-dev-fp8` pack.

| Model | Hardware | 512² | 1024² |
|---|---|---|---|
| Ideogram 4.6 dev (`V4_6_TURBO_12`, 12 steps) | Apple M3 Ultra | ~14 s/request | ~52 s/request |

- Model load: ~16 s, 29.6 GB RSS; peak RSS during 1024² generation 30.2 GB (flat across requests).
- 12 denoise steps, one DiT pass per step (CFG-free); DiT activations and TE/VAE run in bf16.
- Reference comparison (M3 Ultra, warm): 512² ~13–14 s, 1024² ~52 s.

## Not supported

- Reference-image edits / img2img (`caps.edit = false`; the pipeline edit path is not ported).
- `guidance_scale` / `negative_prompt` (the preset is CFG-free).
- LoRA adapters.
- Prompts longer than 2048 tokens and sides above 2048 px (refused by name).
- Unicode NFC normalization before tokenization (byte-level BPE + Qwen2 pretokenizer are implemented; decomposed
  combining sequences may tokenize differently from the HF tokenizer).
