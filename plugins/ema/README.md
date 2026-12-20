# ema

Turkish text-to-speech for [mlx-serve](https://github.com/ddalcu/mlx-serve) on Apple Silicon:
[EMA Lightning](https://github.com/canberk7/ema-lightning) as an outside media plugin. Packs with
`"model_type": "ema_lightning"` are served on OpenAI's `/v1/audio/speech` as 48 kHz mono 16-bit WAV, in the
model's one voice. 8.6M parameters, f32. Numbers, times, dates and amounts are read aloud in Turkish (the
frontend matches normalizer-tr). The model weights are not redistributed here; make a pack with
`scripts/convert_ema_weights.py`.

> **Türkçe:** mlx-serve için EMA Lightning Türkçe seslendirme eklentisi. Paketi dönüştür, eklentiyi kendi
> mlx-serve sürümünün kitiyle derle, `scripts/install.sh ema` ile kur, uygulamada eklentileri aç ve sunucuyu
> yeniden başlat.

## Measured

| Pack | Hardware | Audio s per wall s | Note |
|---|---|---|---|
| canberkkkkkk/ema-lightning (f32) | Apple M3 Ultra, 96 GB | 86–107 | warm, idle machine; 5.64 s sentence, same bytes every run |

Prefill and decode tok/s do not apply to a TTS plugin: the text frontend is CPU-side and the model speaks one
sentence piece per pass. What is measured here: audio seconds per wall-clock second, and WAV bytes equal to the
previous build for the same body and seed.

## Not supported

- Voice cloning (`ref_audio`, `warm_only`) and any voice but the model's one: refused by name (HTTP 400).
- `response_format` other than `wav`: refused by name.
- Input longer than 4096 characters, or with nothing speakable: refused by name.
- `speed` outside 0.25 to 4, or a negative `seed`: refused by name.
- bf16 or quantized packs: f32 only (8.6M parameters, nothing to save).

## After an mlx-serve update

Rebuild against the new version's kit and reinstall: `scripts/build.sh ema`, then `scripts/install.sh ema`
(`--home <dir>` to test under a throwaway HOME first). A plugin built against another MLX pin is refused at
load (`[plugins] refused ...`), never run.