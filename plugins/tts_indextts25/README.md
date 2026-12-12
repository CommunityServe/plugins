# `tts_indextts25`

`tts_indextts25` is a media plugin for `mlx-serve` that serves IndexTTS 2.5. `/v1/audio/speech` has zero-shot
voice cloning from a base64 reference speaker (an IndexTTS-2.5 speaker cache or a WAV). The output is 22.05 kHz
mono WAV.

The plugin claims the pack by its `model_manifest.json` (`model_family` `IndexTTS`, `model_version` `2.5`, a GPT
quantized as the loader reads it), and by type when its `config.json` carries `"model_type": "indextts25"` (the
published pack ships none). MLX-Serve's model list shows a downloaded pack as served only with that key, so add it
to the pack's `config.json`. As of MLX-Serve 26.12.1 the app's Voice pane lists no speech model an outside plugin
serves and the model search marks the repository "Not supported". The route is `/v1/audio/speech`.

The chain is the reference model's: its tokenizer and text front end (`tokenizer_v25.py`, `text_frontend_v25.py`:
tiktoken byte-BPE and the budget split) with the basic subset of the v25 normalizer and no WeTextProcessing
(digits pass through, as they do in the reference's fallback), the GPT autoregressive mel-code model (stop
token and repetition penalty as in `gpt_v25.py`), the emotion/conditioning encoder stack, the CFM Euler
diffusion over the length-regulated latents with classifier-free guidance, and the BigVGAN vocoder. The plugin
parses config MLX-free and refuses by name anything the engine does not implement.

## Reference audio

`ref_audio` is required on every request, as base64: an IndexTTS-2.5 speaker cache (`.npz`), or a WAV.
`emotion_ref_audio` takes the same two forms. A cache is read as it is. A WAV becomes the same cache in-process
through the reference front end (`ref_fe.zig` over `ref_fe/`: the SeamlessM4T featurizer, w2v-bert-2.0's layer 17,
CAMPPlus, the HiFi-GAN log-mel and the pack's own length regulator, baicai-1145/WIndexTTS's MLX port op for op),
so both forms give one speaker.

A cache carries the reference form: its `metadata_json.npy` states `cache_schema_version` 1 and a `tensors`
table with each tensor's shape and `float32` dtype, as `speaker_cache_v25.py` `save_speaker_cache` writes it.
One without them is refused by name, and the server log names the member.

The front end needs three optional pack files, absent from the published pack. Without them a WAV is refused by name
(`'ref_audio' is raw audio; this pack has no frontend weights (w2v_bert.safetensors, campplus.safetensors,
stats.npz): send a speaker cache (.npz) or add them to the pack`). A cache keeps working. To add them:

    hf download Avdpro/MLX-IndexTTS-2.5 w2v_bert.safetensors campplus.safetensors stats.npz --local-dir <pack dir>

The two `.safetensors` add 1 175 045 131 bytes to `bill_load`, which counts every `.safetensors` in the pack
directory and comes to 2 890 276 094 with them and 1 715 230 963 without. They load on the first WAV reference at
a measured 806 MiB resident. A WAV decodes as 16- and 24-bit PCM or 32-bit float at 8 000 to 384 000 Hz, every
whole-kilohertz rate. A rate nearly coprime with 16 000 or 22 050 Hz is refused by name. Any channel count decodes,
mixed to mono by the channels' mean. A WAV keeps its first 15 s at its own rate. Under 0.5 s is refused by name.

## Getting a reference

The pack ships no audio, so the reference is your own recording of the speaker. A file outside the formats
above converts with macOS's `afconvert`:

    afconvert -f WAVE -d LEI16@16000 -c 1 in.m4a ref.wav

Send it as base64 on one line. The decoder is the standard one, which takes no whitespace, so wrapped base64 is
refused by name (`'ref_audio' is not valid base64`). macOS `base64` wraps every 76 characters unless you pass `-b 0`.
GNU coreutils takes `-w0` for the same.

    jq -Rs --arg r "$(base64 -b 0 -i ref.wav)" \
      '{model:"vanch007/mlx-indextts2-2.5-8bit", input:"今天天气真好，我们一起去散步吧。", ref_audio:$r}' > req.json
    curl -s -H 'Content-Type: application/json' --data-binary @req.json \
      localhost:11234/v1/audio/speech -o out.wav

## Request fields

Anything else is refused by name, and so is a present field of the wrong JSON type.

| Field | Default | Refused by name when |
|---|---|---|
| `input` (or `text`) | required | empty or whitespace only |
| `ref_audio` | required | not a speaker cache (`.npz`) or a WAV, as base64; a cache built from another pack revision; a cache without the reference form |
| `emotion_ref_audio` | none | given with `emotion` or a Qwen trigger: emotion sources are exclusive |
| `language` | `auto` | not `zh`, `en` or `auto`; text in another script |
| `emotion` | the reference speaker's own | not a category name, `"{name:weight}"`, 8 numbers in the order happy, angry, sad, afraid, disgusted, melancholic, surprised, calm, or `"auto-qwen"` |
| `auto_emotion` | false | not true or false; true when the pack has no `qwen_emotion/` model |
| `use_emo_text` | false | not true or false; true without a non-empty `emo_text` |
| `emo_text` | none | empty or whitespace only |
| `emo_alpha` | 0.6 | not a number |
| `use_random` | false | not true or false |
| `temperature`, `top_p` | 0.8, 0.8 | not a number |
| `top_k` | 30 | not a whole number |
| `repetition_penalty` | 10.0 | not a number |
| `diffusion_steps` | 16 | 0, not a whole number, or past 1000 |
| `cfg_rate` | 0.7 | not a number |
| `duration_factor` | 1.0 | 0 or less, past 8, not a number |
| `max_mel_tokens` | 1500 (the pack's ceiling is 1815) | 0 or not a whole number |
| `max_text_tokens_per_segment` | 120 (the pack's ceiling is 600) | 0 or not a whole number |
| `interval_silence` | 0: segments join with a 50 ms crossfade | past 10000 ms or not a whole number |
| `text_normalization` | true | not true or false |
| `seed` | 42 | not a whole number |
| `speed` | 1.0 | any other value |
| `response_format` | `wav` | any other value |

### Text-to-emotion

The pack's Qwen model runs when `auto_emotion` or `use_emo_text` is true, `emo_text` is present, or `emotion` is
`"auto-qwen"` (case-insensitive). It classifies `emo_text` when present, otherwise `input` (or `text`). The Qwen model
classifies Simplified Chinese and English best.

The Qwen model needs `qwen_emotion/config.json`, `model.safetensors` and `tokenizer.json` in the pack. A pack
without all three refuses a Qwen request by name. A rendered prompt over 1024 tokens is refused, never truncated.
The Qwen model loads on the first Qwen request and stays resident.

There are three emotion sources: `emotion_ref_audio`, a manual `emotion`, and Qwen. Use at most one. A request
that names two is refused with both field names. `emo_alpha` is not a source. It scales Qwen weights and manual
weights in the same way.

One segment may draw at most 4096 mel frames, or 47 s. Past that the request is refused by name with the two fields
that lower the count (`duration_factor`, `max_text_tokens_per_segment`). Segments drew 17.5 to 19.7 frames a text
token in the measured runs (19 to 84 tokens), so a default one (120) draws about 2300 at `duration_factor` 1. A
larger factor needs a smaller `max_text_tokens_per_segment`: 68 tokens at 3 draw 4024.

## Measured

Hardware: Apple M1 Max, 64 GiB (macOS 26). The runs used a ReleaseFast build, `vanch007/mlx-indextts2-2.5-8bit`, 16
diffusion steps, cfg 0.7, seed 42, a speaker cache built in-process from a 12.9 s WAV and Chinese text. Wall is the
median of three requests in one process (`zig build synth`), from the run of two with the lower host load. Its load
averages were 3.5 to 7.0 from other apps. The other ran under bursts of other apps' load and was slower.

| Text | Audio | Wall | MLX peak, the 1.6 GiB of weights included |
|---|---|---|---|
| 14 characters | 3.87 s | 3.18 s | 2.5 GiB |
| 65 characters | 15.57 s | 8.25 s | 3.5 GiB |
| 81 characters | 17.53 s | 9.38 s | 3.7 GiB |
| 318 characters, 3 segments | 57.43 s | 31.4 s | 4.3 GiB |
| 65 characters at `duration_factor` 3: 4024 frames in one segment | 46.72 s | 16.9 s | 7.0 GiB |

The reference (`indextts-mlx` at the commit NOTICE names, its defaults, the same 12.9 s reference and seed) answers
the first two texts with 5.03 s and 14.41 s of audio at a root mean square (rms) of 0.13 and 0.18. This plugin
answers 3.87 s and 15.57 s at 0.15 and 0.17. The two sample independently, so the lengths differ.

Each request is billed what it can hold above the weights (`config.billRequest`, each term measured on the same
machine). The vocoder's transient is the largest: 1.36 MiB a drawn frame, 1823 MiB at 1341 frames and 5470 MiB at
4024. The DiT's, four blocks per eval, is 1328 MiB at 2449 frames of prompt and segment and 2004 MiB at 5132. A
request that leaves `max_mel_tokens` at 1500 bills 7.7 GiB, since 1500 codes can draw 5160 frames, cut at the
cap. 300 codes bill 2.7 GiB and 150 bill 2.2 GiB.

Qwen measurements used an M1 Max with 64 GiB, macOS 26.6.1 and one ReleaseFast run each. `zig build emo` ran 30
sentences with 74- or 75-token prompts: mean 537 ms, longest 593 ms. All 30 token encodings, raw outputs and
weights matched mlx-lm 0.32.2 on the same pack. mlx-lm took 313 ms mean on PyPI MLX 0.32.5. The plugin ran on the
app's MLX 0.33.0, so the two times are not one like-for-like comparison. The cause of the gap was not profiled.
A 1024-token prompt with 128 generated tokens took 1244 ms and reached an 888 MiB MLX peak, against 630 MiB for the
short prompts. The weights are 604 MiB and are already in `bill_load`. A Qwen request adds a 320 MiB transient to
`bill_request`.

One `zig build synth` invocation with the Simplified Chinese acceptance text and two requests on the same engine took
637 ms for the first Qwen step after a 71 ms load, and 540 ms for the second step. The first call therefore took 708
ms including load. Host load averages were 6.90, 7.80 and 7.02 from other apps. These are single runs, not a latency
benchmark.

| Check | Result |
|---|---|
| Diffusion mel at the same stage | within the reference's range ([-11.72, 0.06] vs python [-11.85, 0.25]) |
| In-process cache from a WAV vs the reference converter's (`zig build gpu-parity`) | bitwise identical, all four tensors, four clips (22 050 Hz mono, 44 100 Hz stereo) |
| Front end against the upstream torch pipeline's own stage outputs (`ref_fe/nn_compare.py <oracles>`) | w2v-BERT layer 17: cosine 0.999997, max_abs 9.6e-2 on values up to 15.2; CAMP++: cosine 0.999996, max_abs 8.3e-3 on values up to 2.75; the DSP stages at most 2.9e-4 (fbank). Bit for bit with the MLX port of record on its 529 traced stages |
| Front end, one WAV reference (15 s, Debug build) | ~0.8 s; transient memory 705 MiB at 16 kHz to 728 MiB at 384 kHz over the resident state, billed as 768 MiB (`zig build fe-bill`) |
| The same texts through Debug and ReleaseFast builds | the same WAV bytes |

## Half-precision overflows

The model runs f16 except where a sum overflows it. The GPT's layer norms and the length regulator's group
norms take their mean and variance in f32 here. Where the reference stays finite, the two agree to the rounding of
the mean and the variance.

- **The GPT's layer norms.** The residual stream is f16. A norm that sums its squares in f16 overflows past a
  variance of 51 (the sum is inf and the norm returns its bias), which this plugin's norm did until it took its
  statistics in f32. With the reference's own codes teacher-forced, the unfused norm with f32 statistics gave
  logits within 0.033 of the same quantized model evaluated in f32 (dequantized `QuantizedLinear`) on every row
  over 233 and 288 steps. The choice was the same on all but one of the 521. With f16 statistics 99 of the first
  233 rows were off by up to 21.4 and a third of the choices differed. The norm is now the fused kernel, which
  takes its statistics in f32 as well. In a greedy teacher-forcing run over 22 sentences, the fused kernel's
  logits differ from the unfused norm's by 2.8e-3 on average and 0.055 at most over 3793 steps. Its choice
  differs on 11 of them.
- **The length regulator's group norm.** The reference's `x.mean` and `x.var` are f16 sums over C·L values. On a
  long segment they overflow to inf, the regulator's output is the same at every frame, and the CFM draws a faint
  stationary noise. The reference itself answers 65 characters with a peak of 0.23 and an rms of 0.08 at its
  default segment length, and 81 characters with a peak of 0.08 and an rms of 0.02. It answers normally with the
  statistics in f32. This plugin answers the same text with an rms of 0.22.

## GPU steps

The front end's GPU steps link MLX and take inputs that are not in the repository, so `scripts/build.sh` does not
run them (each exits non-zero on a host leak or on MLX memory left allocated):

    zig build gpu-parity -Dparity-dir=<oracles> -Dpack=<pack dir>   # every reference cache rebuilt in-process, tensor by tensor
    zig build fe-cache   -Dpack=<pack dir> -Dwav=<ref.wav> -Dout=<cache.npz> [-Dexpect=<cache.npz>]
    zig build fe-bill    -Dpack=<pack dir>                           # the transient memory billRequest bills
    zig build dsp-parity -Dparity-dir=<oracles>                      # the DSP stages against the upstream stage io
    zig build nn-parity  -Dparity-dir=<oracles> -Dfe-weights=<dir>   # the W2V-BERT and CAMPPlus stage walk
    zig build synth      -Dpack=<pack dir> -Dwav=<cache.npz | ref.wav> [-Dout=<out.wav>] [-Darg=key=value ...]
    # one request in-process: segments, audio seconds, wall time, peak and rms, MLX's peak memory

`<oracles>` holds reference caches built by the reference converter (WIndexTTS's MLX port at the commit NOTICE
names, and each `.npz` carries its WAV's `source_audio_sha256`) beside those WAVs, `stage/` (the upstream pipeline's
stage inputs and torch outputs), `stage_py/` (the python-mlx DSP stage outputs) and `nn_py/` (the stages
`ref_fe/dump_ref.py` records from the MLX port). After a step, `ref_fe/dsp_compare.py <oracles>` and
`ref_fe/nn_compare.py <oracles>` compare what it wrote: the DSP outputs with the python-mlx ones (bit for bit),
`w2v_bert.out` and `campplus.out` with the upstream torch outputs (cosine at least 0.9999, `max_abs` at most 1% of
the output's range), and the masked NN walk with the MLX port (bit for bit).

## Not supported

- Streaming chunk delivery. The response is one WAV.
- The reference's other spellings of `emotion` (a comma list, a JSON object, Chinese category names) are refused by
  name. Send one name, `"{name:weight}"` or the 8 numbers.
- `speed` other than 1.0.
- Traditional Chinese text and digits in `input`. Convert both before sending, Traditional to Simplified (OpenCC
  `t2s`) and numbers as words (WeTextProcessing). Sent as is and read back by Qwen3-ASR at seeds 42 and 7, a
  65-character sentence lost 6 to 7 words in Traditional and none in Simplified. `今天天氣真好` came back as
  `今天天真好`. `会议定于2026年12月18日` did not come back as a date, nor `$1,259.99` as a price. With the
  numbers written out, the last two came back word for word.
