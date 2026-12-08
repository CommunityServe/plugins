# Making Qwen4-35B-A3B packs for `qwen4_hint8`

This page says which tool makes each pack that `qwen4_hint8` loads. [FORMATS.md](FORMATS.md) says what the plugin
loads. The formats themselves are defined in the HINT8 and HINT4L standard, which is not in this repository.

The HINT4L quantizer is TurboNAX's `tools/quantize`. It ships in a later TurboNAX pull request, and the TurboNAX
revision this plugin builds against does not contain it. This page documents the tool; the plugin neither builds nor
runs it.

| Pack | Tool | Where |
|---|---|---|
| Qwen4-35B-A3B-HINT4L-GPTQ-RP, the shipped pack (HINT8 trunk, HINT4L-G16 experts) | `yaqa_sketch.py` with GPTQ rounding | TurboNAX `tools/quantize/`, in the later pull request |
| HINT8 trunk with HINT4L-G16-M8 experts (a format the plugin loads; no pack ships) | `quantize_hint4l.py` | the same |
| Uniform HINT8 (a format the plugin loads; no pack ships) | `convert_qwen4_hint8.py` | this folder, `scripts/` |

## 1. The shipped pack

TurboNAX `tools/quantize/yaqa_sketch.py`, at TurboNAX commit `4655a34e`, made Qwen4-35B-A3B-HINT4L-GPTQ-RP from the
BF16 release. The pack's `config.json` records the settings in its `hint4l_quant` block (FORMATS.md section 3).

- The trunk is HINT8, with the scale rule `s = max(a / 127, f32(1e-20))`.
- The routed experts are HINT4L-G16, rounded with GPTQ.
- The calibration set is 2,048 RedPajama sequences of 2,048 tokens.

## 2. `scripts/convert_qwen4_hint8.py` (uniform HINT8)

The script reads the BF16 Qwen4-35B-A3B safetensors one shard at a time. It writes every quantizable projection as
HINT8: `I8-H256-B256F` when K is above 256, `I8-H256-RF` when K is 256. It keeps the vision tower, norms, router gates,
convolutions, embeddings, the PLE n-gram shards and the `mtp.*` head in BF16. It runs on the CPU with NumPy.

| Flag | Default | Description |
|---|---:|---|
| `--src PATH` | required | The BF16 Qwen4-35B-A3B safetensors folder. |
| `--dst PATH` | required | The output folder. Its `config.json` gets the `hint8_quant` block. |
| `--oracle` | off | Runs the script's own HINT8 quantization check and exits. |
| `--dump-oracle FILE` | none | Writes synthetic `.x` (BF16), `.q` (I8) and `.s` (F32) tensors for the plugin's GPU oracle test (`QWEN4_ORACLE_FILE`). |

## 3. `quantize_hint4l.py` (HINT8 trunk, HINT4L-G16-M8 experts)

The tool's `README.md` in `tools/quantize/` documents every flag. A HINT4L-G16-M8 pack takes these settings:

```bash
python3 quantize_hint4l.py \
  --src /path/to/Qwen4-35B-A3B-BF16 \
  --dst /path/to/Qwen4-35B-A3B-HINT4L-M8 \
  --trunk-format hint8 \
  --expert-format hint4l-g16-m8 \
  --lut-npy /path/to/lut_g16_m8_v1.npy \
  --exclude '^mtp\.' \
  --gpu \
  --verify
```

- `--expert-format hint4l-g16-m8` is needed because the tool's default is `hint4l-g16`.
- `--lut-npy` names the file that holds the M8 table.
- `--exclude '^mtp\.'` keeps the MTP head in BF16. Without it, the tool quantizes the MTP head by the same name rules
  as the trunk, as in the shipped pack.
- The plugin does not load HINT4L trunk projections, `hint4l-g8`, `hint4l-g16b` or `hint4l-g16-m6` experts
  (FORMATS.md section 1).

The tool also takes an existing HINT8 pack as `--src`. It then reads the int8 rows in the rotated space, so the
weights are not rotated twice.

## 4. Hessians for GPTQ

`quantize_hint4l.py --hessians` takes rotated Hessians. The plugin writes them while it serves a calibration text,
when `MLX_SERVE_QWEN4_COLLECT_HESSIANS=<dir>` is set (`src/hessian.zig`).
