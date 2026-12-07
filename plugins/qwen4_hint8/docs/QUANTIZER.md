# Making Qwen4-35B-A3B packs for `qwen4_hint8`

This page says which tool makes each pack that `qwen4_hint8` serves. [FORMATS.md](FORMATS.md) says what the plugin
loads. The formats themselves are defined in the HINT8 and HINT4L standard, which is not in this repository.

| Pack | Tool | Where |
|---|---|---|
| Uniform HINT8 | `convert_qwen4_hint8.py` | this folder, `scripts/` |
| HINT8 trunk, HINT4L-G16-M8 experts | `quantize_hint4l.py` | TurboNAX, `tools/quantize/` |

<!-- PENDING: TurboNAX `tools/quantize/` must be in the TurboNAX revision that build.zig.zon pins, or this row points
at a script a reader cannot get. -->

## 1. `scripts/convert_qwen4_hint8.py` (uniform HINT8)

The script reads the BF16 Qwen4-35B-A3B safetensors one shard at a time. It writes every quantizable projection as
HINT8: `I8-H256-B256F` when K is above 256, `I8-H256-RF` when K is 256. It keeps the vision tower, norms, router gates,
convolutions, embeddings, the PLE n-gram shards and the `mtp.*` head in BF16. It runs on the CPU with NumPy.

| Flag | Default | Description |
|---|---:|---|
| `--src PATH` | required | The BF16 Qwen4-35B-A3B safetensors folder. |
| `--dst PATH` | required | The output folder. Its `config.json` gets the `hint8_quant` block. |
| `--oracle` | off | Runs the script's own HINT8 quantization check and exits. |
| `--dump-oracle FILE` | none | Writes synthetic `.x` (BF16), `.q` (I8) and `.s` (F32) tensors for the plugin's GPU oracle test (`QWEN4_ORACLE_FILE`). |

## 2. `quantize_hint4l.py` (HINT8 trunk, HINT4L experts)

TurboNAX's `tools/quantize/README.md` documents every flag. For the pack this plugin serves, run it with these
settings:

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
- `--lut-npy` names the M8 table. The file `lut_g16_m8_v1.npy` is beside TurboNAX's `src/hint4l/lut.zig`, which records
  its provenance.
- `--exclude '^mtp\.'` keeps the MTP head in BF16. The tool has no rule for `mtp.` names.
- The plugin does not load HINT4L trunk projections, `hint4l-g8`, `hint4l-g16b` or `hint4l-g16-m6` experts
  (FORMATS.md section 1).

The tool also takes an existing HINT8 pack as `--src`. It then reads the int8 rows in the rotated space, so the
weights are not rotated twice.

## 3. Hessians for GPTQ

`quantize_hint4l.py --hessians` takes rotated Hessians. The plugin writes them while it serves a calibration text,
when `MLX_SERVE_QWEN4_COLLECT_HESSIANS=<dir>` is set (`src/hessian.zig`).
