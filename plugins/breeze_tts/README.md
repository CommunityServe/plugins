# breeze_tts

Breeze-TTS-2 (`model_type: breeze_tts`) as a media plugin: `/v1/audio/speech` with instruction voice
design (`instruction` / OpenAI's `instructions`), speaker slots `S0`..`S9` (`voice`), and zero-shot
voice cloning (`ref_audio` — a base64 reference WAV with its `ref_text` transcript). Audio leaves as
24 kHz mono WAV. It claims `mlx-community/Breeze-TTS-2-mlx` (non-commercial weights) and any pack
whose config declares `model_type: breeze_tts` with the Mimi codec landed
(`audio_tokenizer/model.safetensors`). The frame loop runs the published 16-codebook, 12.5 Hz layout;
every width, rope theta and eps comes from the pack's `config.json`, and a geometry the engine does
not implement is refused by name at claim and parse time, never silently slower.

## Measured

| Model | Hardware | Result |
|---|---|---|
| Breeze-TTS-2-mlx | M4 Pro, 48 GB, macOS 26.2, mlx-serve 26.11.4 | 3.12 s of speech in 8.3 s cold load + first request (RTF ~1.7); 1.44 s in 2.4 s, 2.40 s in 4.5 s warm (RTF ~1.9) |

The encoder parity oracle (`fixtures/mimi_clip.wav` + `mimi_codes.bin`, the first frames of a real
utterance tokenized by the reference PyTorch tokenizer) runs in `zig build engine-test` with
`MLX_SERVE_MIMI_ENCODE` set; the live synthesis test runs with `MLX_SERVE_BREEZE_MODEL` set.

## Not supported

- Any geometry outside the published one (codebook count other than 16, a `layer_types` ladder the
  text encoder cannot lay out) — refused by name at parse.
- Streaming response formats, `speed`, and `language`: host-consumed or refused by name, never
  ignored.
- GGUF packs (the pack is safetensors), batched voices, and word-level timestamps.

## Building and testing

```
scripts/build.sh breeze_tts        # from the repo root: zig-out/lib/libbreeze_tts.dylib + MLX-free tests
scripts/check.sh breeze_tts        # conformance suite against a real mlx-serve
zig build engine-test -Dmlx-lib=<dir with libmlxc.dylib>   # the engine's tests, incl. the two live ones
```

`src/` holds the SDK files the kit does not export (weights loader, tokenizer reader, media-job
helpers, the Mimi codec), vendored from mlx-serve v26.11.3 — NOTICE names every one and its edits.
