# sheetsage2

Native MLX audio-to-ABC music transcription plugin for `mlx-serve`, implementing [m-a-p/SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (6-layer BART decoder with a 31,678-token grammar-constrained vocabulary) and [m-a-p/MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) (ConvNeXt subsampling stem + 24-layer RoPE Conformer with rank-64 attention LoRA merge).

## Pack layout

Download both checkpoints side by side (or place `MERT-v2-FullSong` in `SheetSage2/mert2/`):

```text
<models-root>/m-a-p/SheetSage2/
<models-root>/m-a-p/MERT-v2-FullSong/
```

The plugin claims `model_type: "sheetsage2"` (`m-a-p/SheetSage2`) and leaves `m-a-p/MERT-v2-FullSong` (`model_type: "mert2"`) unclaimed.

> **Weight license notice:** Both `m-a-p/SheetSage2` and `m-a-p/MERT-v2-FullSong` weights are licensed **CC BY-NC 4.0** (non-commercial). See [NOTICE](NOTICE).

## Usage

Served on `POST /v1/decisions` (`modality = .decision`):

```bash
B64=$(base64 < song.wav | tr -d '\n')
curl -s http://127.0.0.1:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"m-a-p/SheetSage2\",\"audio\":\"$B64\",\"melody_only\":false}"
```

Returns `{"abc":"X:1\n..."}`, which can be passed directly to ACE-Music `task: "cover"` (`POST /v1/audio/music-generations`).

Request fields:
- `audio` (required): base64-encoded WAV (16/24-bit PCM or 32-bit float, max 64 MiB / 600 s; resampled to 24 kHz mono).
- `melody_only` (optional, default `false`): emit single-voice lead melody instead of two-voice lead + accompaniment.

## Measured

| Model | Hardware | Audio length | Resident RAM | Wall time |
|---|---|---|---|---|
| `m-a-p/SheetSage2` + `m-a-p/MERT-v2-FullSong` | Apple M5 Max (64 GB) | 8.0 s (24 kHz mono WAV) | 1.53 GB | 4.40 s |

Longer multi-window songs (300 s window / 200 s overlap) were not benchmarked in this pass.

## Not supported

- Non-WAV containers (MP3/FLAC/M4A must be converted to WAV before sending).
- Audio longer than 600 seconds or payloads larger than 64 MiB.
- Commercial use of the upstream CC BY-NC 4.0 checkpoints.
