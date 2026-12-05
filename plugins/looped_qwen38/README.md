# `looped_qwen38`

Recurrent-depth **Looped Qwen3.8-27B** (`v3` / `v3.1`) model plugin for `mlx-serve`, supporting:

- **Recurrent core passes (`T = 1..4`)** over frozen layers `24..39` with `WorkspaceEntry`, `CrossPassMixer`, and pass/remainder-gated BF16 LoRA (plus rank-16 coda LoRA on layers `40..51`).
- **`LoopCD-Hidden`** contrastive latent extrapolation (`arXiv:2610.02185` Eq. 2, RMS-matched; default `ω = 0.15` at `T >= 3`) configurable via `~/.mlx-serve/model-settings.json` (`"loopcd"`), plugin options, or `config.json`.
- **Calibrated 1-layer BF16 MTP speculative drafting** (`model-mtp.safetensors`).
- **Base weight reuse**: works on top of 4-bit, 6-bit, 8-bit, BF16, and Prism Bonsai 2-bit Hadamard `Qwen3.8-27B` packs. Standard un-looped `qwen3_5` / `prism_hadamard_qwen35` packs are untouched (`.by_marker` claims only when `loop_adapter.safetensors` or `"looped_qwen"` is present).

## Install

- **MLX-Serve.app**: open **Models → Plugins**, select **Looped Qwen 3.8 - 27B**, click **Install**, and restart the server.
- **CLI**:
  ```bash
  scripts/install.sh looped_qwen38
  ```

## Prepare a zero-copy pack

The loop adapter (`~240 MB`) and calibrated BF16 MTP head (`~810 MB`) live at [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) and overlay onto any existing local `Qwen3.8-27B` pack in `~/.mlx-serve/models/` with zero base-weight duplication:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/scripts/export_mlx_serve_pack.py -o /tmp/export_mlx_serve_pack.py
python3 /tmp/export_mlx_serve_pack.py --base-model auto --out ~/.mlx-serve/models/Looped-Qwen3.8-27B
```

Then select `Looped-Qwen3.8-27B` in **MLX-Serve.app** or serve it with:

```bash
mlx-serve serve --model ~/.mlx-serve/models/Looped-Qwen3.8-27B
```

## Tuning passes & LoopCD

1. **Per-model (`~/.mlx-serve/model-settings.json`)** — overrides pack defaults and plugin options for one model:
   ```json
   {
     "/Users/you/.mlx-serve/models/Looped-Qwen3.8-27B": {
       "loopcd": { "mode": "hidden", "omega": 0.15, "ref_pass": 2 }
     }
   }
   ```
   `"loopcd"` accepts `"off"`, `"hidden"`, or `{"mode": "off"|"hidden", "omega": <float >= 0>, "ref_pass": <1..T-1>, "rms_match": <bool>}`. Invalid values or out-of-range `ref_pass` refuse the load by name.

2. **Plugin options (Models → Plugins UI or env vars)**:
   - `LOOPED_QWEN38_NUM_PASSES`: override `T` (`1..4`)
   - `LOOPED_QWEN38_CD_OMEGA`: override LoopCD-Hidden weight `ω`
   - `LOOPED_QWEN38_CD_REF`: `prev` (`m_{T-2}`) or `first` (`m_0`)

## Measured

- **Conformance suite (`mlx-serve plugin check`):** verified on Apple Silicon (M5 Max, macOS, `mlx-serve 26.11.4`, MLX `0.32.5`) on the built-in 4-layer `T=2` + LoRA + LoopCD (`ω=0.15`) + sidecar BF16 MTP fixture.
- **Full 27B decode/prefill throughput:** upstream reports `36.7 tok/s` decode on Apple M5 Max with calibrated BF16 MTP (`3.57` accepted draft tokens/step, vs. `37.1 tok/s` stock); live 27B throughput on this CommunityServe build has not yet been independently re-measured here (prefill tok/s not measured).

## Credits

Upstream architecture, weights, and original `mlx-serve` plugin by Jason Titus ([`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen), [blog post](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)).
