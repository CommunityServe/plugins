# `breeze_tts`

`breeze_tts` is a media plugin for `mlx-serve` that serves Breeze-TTS-2 (`model_type: breeze_tts`).
`/v1/audio/speech` has instruction-based voice design (`instruction` / `instructions`), Classifier-Free Guidance
(`cfg_scale`), sampling controls (`temperature`, `top_k`, `top_p`, `repetition_penalty`), speaker slots (`voice`:
`"S0"`..`"S9"`) and zero-shot voice cloning (base64 reference WAV in `ref_audio` plus its transcript in `ref_text`).
The output is 24 kHz mono WAV.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the four-stage pipeline, `KvBuffer`, 2-sync/frame GPU sampler, and `B=2` batched CFG design.

### Request parameters

| Field | Type / range | Default | Notes |
|---|---|---|---|
| `input` (or `text`) | non-empty string | required | Text to synthesize. |
| `voice` | `"S0"`..`"S9"` | omitted | Optional speaker slot (case-insensitive). |
| `instruction` (or `instructions`) | string | omitted | Voice/style direction wrapped in `<ins_bos>...<ins_eos>`. |
| `ref_audio` / `ref_text` | base64 WAV + string | omitted | Zero-shot voice cloning (16 or 24 kHz mono/stereo PCM WAV). |
| `cfg_scale` | float `0..10` | `1.0` | Classifier-Free Guidance scale. Active when `instruction` is non-empty and `cfg_scale != 1.0`, blending conditional and unconditional logits (`uncond + cfg_scale * (cond - uncond)`) across both the Qwen3 backbone (`cb0`) and depth decoder (`cb1..15`). |
| `temperature` | float `0..2` | `0.9` | Sampling temperature (`0` = greedy argmax). |
| `top_k` | integer `>= 0` | `50` | Top-k logit threshold (`0` disables top-k). |
| `top_p` | float `(0, 1]` | `1.0` | Nucleus probability cutoff (`1.0` disables top-p). |
| `repetition_penalty` | float `(0, 5]` | `1.1` | Applied to codebook-0 (`cb0`) token history. |
| `seed` | integer `>= 0` | `42` | Deterministic RNG seed. |
| `max_frames` | integer `>= 1` | pack cap | Lowers the per-request frame ceiling (12.5 frames/s). |

The plugin claims the pack by `model_type`, so quantized packs serve with no extra step: BF16, 8-bit and 4-bit
`mlx-community` packs (mxfp8 or mxfp4), and the mixed affine-8-bit `Shoof/Gust-Breeze-TTS-2-MLX-Realtime` pack. In a
quantized pack the backbone's and the depth decoder's linears run quantized. The 4-bit pack keeps its own mxfp4
tensors as stored, and the plugin requantizes the 8-bit and Gust packs' to affine 8-bit in groups of 64 at load.
Everything else decodes to bf16 at load. The Mimi codec (`audio_tokenizer/`) stays dense in every pack. The codec
and the quantized-pack decode are vendored copies of mlx-serve's SDK (`vendored/`), refreshed by `vendored/sync.sh`.
The codec decodes a segment in slices, through the one edit this plugin makes to the vendored copy. The codebook
sums and the transformer run once over every frame of the segment (`decodeFront`). The wave stack (`decodeWave`)
runs on at most 32 frames at a time, with the 16 frames before them. The stack is causal, and its left context
is under 10 frames, so the samples equal those of one decode of the whole segment within 1.1e-5. `zig build
live-test` checks that on three table lengths. Each wave decode runs under a 512 MiB limit on the buffer cache.

A pack's `config.json` must state the codec's codebook size as a positive integer, in `codec_config.codebook_size`
or in `codebook_size`. One that states neither is refused by name. A pack's `generation_config.json` caps the
frames of one response at its `max_new_tokens` when that is a positive integer, and the cap is 1500 frames
otherwise. Either cap counts the whole request, every segment of it: a later segment gets only what the earlier
ones left, and the request ends when the cap is spent. The request's `max_frames` can lower that cap. Two more
faults in `config.json` are refused by name: a `text_encoder_config.layer_types` shorter than the text encoder's
stack, or naming a layer by anything but `full_attention` or `sliding_attention`; and a `codec_config.codebook_size`
that leaves the audio vocabulary no pad row before its end-of-sequence row.

As of MLX-Serve 26.12.1 the app's model list shows a downloaded `breeze_tts` pack as served. Its Voice pane lists
no speech model an outside plugin serves, and the model search marks the repository "Not supported". The route is
`/v1/audio/speech`.

## Measured

### v0.1.2 on Apple M5 Max (`Breeze-TTS-2-mlx-bf16`, `ref_audio` + `instruction`)

Measured via `bench/bench_tts.py all` (`temperature=0.9`, `top_k=50`, `top_p=1.0`, `repetition_penalty=1.1`, `seed=11`, English voice-direction prompts with a 24 kHz reference WAV):

| Engine / Case | Wall Time | Audio | RTF | vs. v0.1.1 | RMS / Peak |
|---|---:|---:|---:|---:|---:|
| `breeze_tts` v0.1.1 — cold `short_cfg4` (`cfg=4.0`) | 7.33 s | 6.48 s | 1.131 | baseline | -19.3 dBFS / 0.662 |
| `breeze_tts` v0.1.2 — cold `short_cfg4` (`cfg=4.0`) | 4.51 s | 5.92 s | 0.762 | **1.48x faster** (-32.6% RTF) | -17.8 dBFS / 0.705 |
| `breeze_tts` v0.1.1 — warm `short_cfg4` (`cfg=4.0`) | 6.41 s | 6.48 s | 0.989 | baseline | -19.3 dBFS / 0.662 |
| `breeze_tts` v0.1.2 — warm `short_cfg4` (`cfg=4.0`) | 3.50 s | 5.92 s | 0.592 | **1.67x faster** (-40.1% RTF) | -17.8 dBFS / 0.705 |
| `breeze_tts` v0.1.1 — warm `medium_cfg4` (`cfg=4.0`) | 17.19 s | 17.68 s | 0.973 | baseline | -21.6 dBFS / 0.610 |
| `breeze_tts` v0.1.2 — warm `medium_cfg4` (`cfg=4.0`) | 8.90 s | 15.52 s | 0.573 | **1.70x faster** (-41.1% RTF) | -18.5 dBFS / 0.918 |
| `breeze_tts` v0.1.1 — warm `short_cfg1` (`cfg=1.0`) | 3.79 s | 7.20 s | 0.527 | baseline | -20.7 dBFS / 0.652 |
| `breeze_tts` v0.1.2 — warm `short_cfg1` (`cfg=1.0`) | 2.94 s | 6.40 s | 0.460 | **1.15x faster** (-12.7% RTF) | -16.7 dBFS / 0.872 |
| `mlx-audio` CLI — `short_cfg4` / `medium_cfg4` | 5.45 s / 10.70 s | 7.04 s / 16.48 s | 0.774 / 0.649 | — | -22.9 / -18.0 dBFS |
| `mlx-audio` warm in-process (+1.06 s load) — `short_cfg4` / `medium_cfg4` / `short_cfg1` | 3.41 s / 8.68 s / 2.69 s | 5.92 s / 15.44 s / 6.32 s | 0.577 / 0.562 / 0.425 | — | -17.3 / -18.9 / -20.5 dBFS |

**Determinism note:** With a fixed `seed`, v0.1.2's on-device `mlx_random_key` + `mlx_random_categorical` sampler produces identical outputs across cold and warm runs (e.g. `short_cfg4`: `5.92 s`, `-17.8 dBFS`, `0.705` peak on both). Because v0.1.2 samples on GPU in `bfloat16` rather than CPU `float32`, free-running token streams differ from v0.1.1 and `mlx-audio` while preserving full voice-direction fidelity; lockstep `Probe` mode keeps the host `float32` path for `<0.001` nats KL parity.

### Earlier M1 Max Baseline

Hardware: Apple M1 Max (64 GB), macOS 26.6.1. Software: MLX-Serve 26.12.2 with MLX 0.33.0. `bench/bench.py` on a
throwaway server: `voice: "S0"`, `seed: 42`, five fixed requests, 5 runs each per engine, the two engines
interleaved and one server at a time. The machine was never idle. A second mlx-serve on it held a 0.6 GB embedding
model. The one-minute load average was 2.6–6.1 at the runs of the first table and 2.5–9.6 at the others. A load
spike slows a run several-fold, which the max shows. The brackets give the min and max of the 5 runs. RTF is wall
time over audio seconds. The first table compares this engine with `breeze_tts` (PR #63) on the bf16 pack
`Breeze-TTS-2-mlx`:

    python3 bench/bench.py --a <breeze_tts dylib> --b <breeze_tts dylib> --pack bf16 --blocks 5

| Request | Wall time, this engine and `breeze_tts` | ms per 80 ms frame, this engine and `breeze_tts` | RTF, this engine and `breeze_tts` | Frames, this engine and `breeze_tts` |
|---|---|---|---|---|
| zh_short | 4.9 s and 12.7 s | 93 [91–96] and 318 [313–320] | 1.16 and 3.97 | 53 and 40 |
| zh_long | 13.0 s and 46.4 s | 91 [91–92] and 322 [321–324] | 1.14 and 4.02 | 142 and 144 |
| en_short | 3.4 s and 9.4 s | 90 [89–92] and 315 [313–318] | 1.12 and 3.93 | 38 and 30 |
| en_long | 12.1 s and 38.1 s | 91 [90–95] and 320 [318–321] | 1.13 and 4.00 | 134 and 119 |
| zh_clone | 4.0 s and 15.3 s | 97 [93–98] and 318 [315–320] | 1.21 and 3.98 | 41 and 48 |

`breeze_tts` takes 3.3–3.5 times as long per frame. Its first request after load took 13.2 s against 5.3 s. It
reported 10,430 MiB of `bytes_resident` against 8,080 MiB, and the idle footprint after warm-up was 8,440 MiB
against 7,214 MiB. During a request this engine's server footprint peaked at 8,878–9,762 MiB by the median of
each request (8,276–10,240 MiB over single runs), against 9,383–13,310 MiB for `breeze_tts`. The OS counts the
footprint in 1 GiB steps.

The same five requests on the quantized packs took the following per frame. Each range spans the five requests'
medians of five runs:

| Pack | ms per 80 ms frame | RTF |
|---|---:|---:|
| Breeze-TTS-2-mlx-8bit | 68.4–75.4 | 0.86–0.94 |
| Breeze-TTS-2-mlx-4bit | 73.1–76.9 | 0.91–0.96 |
| Gust-Breeze-TTS-2-MLX-Realtime | 69.5–79.0 | 0.87–0.99 |

The depth decoder's step for codebook `cb` sits at position `cb`, as the full pass and `breeze_tts` do. With
`breeze_tts` in lockstep on this engine's code stream (bf16, four parity cases), the mean KL between the two
engines' depth-decoder sampler logits is 0.00030–0.00037 nats at `cb` and 0.011–0.017 at `cb - 1`. The backbone's
mean KL is 0.00005–0.00006 nats either way. `zig build live-test` checks that a depth step equals the last row of
a full pass at the same position.

`bench/parity.py` compares the other packs with the bf16 pack's recording, in lockstep on its code stream
(`compare --cross-pack`). The sampler-logit KL mean is 0.0005–0.0009 nats in the backbone and 0.0047–0.0053 in the
depth decoder on the 8-bit pack, 0.013–0.027 and 0.082–0.113 on the 4-bit pack, and 0.0001 and 0.0008–0.0010 on
Gust. Free-running, the token streams part at frame 0 or 1. Qwen3-ASR-0.6B-8bit transcribes the three zh outputs
with CER 0 on the four packs. It hears `Breeze` in `en_short` as `Brie` on bf16 and 8-bit and as `Prie` on 4-bit
(WER 0.167), and as `breeze` on Gust.

This GPU reads mxfp4 at about 105 GB/s against 173 for affine 8-bit (`bench/roofline.py`), so the 4-bit pack's
halved weight bytes are about 5 ms of a 75 ms frame.

Load bill (`bill_load`, which `/v1/models` reports as `bytes_resident`): 8,080 MiB (bf16), 6,311 MiB (8-bit),
5,393 MiB (4-bit) and 6,516 MiB (Gust). The idle footprint after warm-up was 7,214 MiB on bf16, 5,793 MiB on
8-bit, 5,029 MiB on 4-bit and 5,783 MiB on Gust, each the median of 5 server starts. The first request after load
took 5.3 s on bf16, 4.0 s on 8-bit, 4.1 s on 4-bit and 3.2 s on Gust.

The reported bill undercounts the quantized load peaks. Over 3 server starts each, the server footprint,
sampled to model-ready, peaked at 12,288 MiB on 8-bit, 6,765 MiB on 4-bit and 7,767 MiB on Gust, against
bills of 6,311 MiB, 5,393 MiB and 6,516 MiB. The gap is largest on 8-bit, where the loader decodes weights
before requantizing them.

A request holds one wave decode at most. A decode emits 32 frames and reads 16 frames before them.
`mlx_get_peak_memory` read 3,040 MiB live in a decode of these 48 frames, for a request of any length.
Each decode runs with the buffer cache limited to 512 MiB, and the cache stayed under 690 MiB.
Before the split, a decode of 750 frames held 10,284 MiB live and left 30,007 MiB in the cache.
A decode of 1500 frames held 20,132 MiB and left 43,081 MiB. `bill_request` is 5,088 MiB for a one-frame
request, 5,212 MiB at a 750-frame cap and 5,337 MiB at 1500 frames.

| Pack | Weight files | Audio of `zh_short` at seed 42 |
|---|---|---|
| Breeze-TTS-2-mlx (bf16) | 7.08 GiB | 4.24 s @ 24 kHz |
| Breeze-TTS-2-mlx-8bit | 4.26 GiB | 4.32 s @ 24 kHz |
| Breeze-TTS-2-mlx-4bit | 2.81 GiB | 4.32 s @ 24 kHz |
| Gust-Breeze-TTS-2-MLX-Realtime | 6.78 GiB | 3.12 s @ 24 kHz |

Each pack gave the same frame count on each of its 5 runs. On the bf16 pack, `zh_short` gave byte-identical WAVs
across two server starts, and its SSE `complete` event held the same bytes. The bf16 code stream of this build
equals a 7 December recording of this engine token for token. Its wave stack runs on slices, so its samples
differ from those of the build before the split by 1 least-significant bit in 0.14% of them, over the five
requests. Not measured: the other speaker slots, an idle machine.

## Credits

`config.zig`, `plugin.zig` and `engine.zig` derive from `src/plugins/breeze_tts` in mlx-serve, by Steven Nunez
(https://github.com/ddalcu/mlx-serve/pull/1029 and https://github.com/ddalcu/mlx-serve/pull/1172, MIT). The text
encoder, the sentence splitter, the frame estimator, the sampler and the attention stack are shared with it.

The frame loop follows Gust, https://github.com/Shoofio/gust-breeze-tts-2-mlx-server (Apache-2.0): the order of
a frame's steps, the first codebook's sampling at 0.9 with top-k 50 and a repetition penalty of 1.1, the affine
8-bit path in groups of 64, and the sentence and clause split. The per-frame path is this plugin's
implementation of that design. No Gust file is vendored.

The Mimi codec and the quantized-pack decode are vendored copies of mlx-serve's SDK (MIT), and `NOTICE` lists
each copied file with its source commit and hash. The Breeze-TTS-2 weights are under the BreezeBlue Research and
Non-Commercial License, and the Mimi codec weights under CC-BY-4.0. The plugin ships no weights.

## Not supported

- Streaming chunk delivery. The response is one WAV. `"stream": true` answers with SSE `progress` events and one
  `complete` event holding the whole WAV as base64. A progress event is
  `{"type":"progress","stage":"breeze","step":<frames finished>,"total":0}`. The model decides where the
  speech stops, so there is no total.
- Voice conversion and speech editing. The plugin only generates speech from text.
