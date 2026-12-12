# Making Qwen4-35B-A3B packs for `qwen4_hint8`

This page says which tool makes each pack that `qwen4_hint8` loads. [FORMATS.md](FORMATS.md) says what the plugin
loads. The formats themselves are defined in the HINT8 and HINT4 standard, which is not in this repository.

The HINT4 quantizer is TurboNAX's `tools/quantize`, on TurboNAX main. The older TurboNAX revision this plugin builds
against does not contain it. This page documents the tools; the plugin neither builds nor runs them.

| Pack | Tool | Where |
|---|---|---|
| Qwen4-35B-A3B-HINT4L, a shipped pack and the default (GPTQ-rounded HINT8 trunk, HINT4L experts) | the round-to-nearest build (section 1), then `splice_trunk.py` | TurboNAX `tools/quantize/` |
| The round-to-nearest build of Qwen4-35B-A3B-HINT4L, the earlier default (round-to-nearest HINT8 trunk) | `yaqa_sketch.py` with GPTQ rounding | TurboNAX commit `4655a34e` (not on TurboNAX main) |
| Qwen4-35B-A3B-HINT8, a shipped pack (uniform HINT8) | `convert_qwen4_hint8.py` | this folder, `scripts/` |
| HINT8 trunk with HINT4XL experts (a format the plugin loads; no pack ships) | `quantize_hint4l.py` | TurboNAX `tools/quantize/` |

## 1. The HINT4L pack

TurboNAX `tools/quantize/yaqa_sketch.py`, at TurboNAX commit `4655a34e`, made the round-to-nearest build of
Qwen4-35B-A3B-HINT4L from the BF16 release. The pack's `config.json` records the settings in its `hint4l_quant` block
(FORMATS.md section 3).

- The trunk is HINT8, with the scale rule `s = max(a / 127, f32(1e-20))`.
- The routed experts are HINT4L, rounded with GPTQ.
- The calibration set is 2,048 RedPajama sequences of 2,048 tokens.

The shipped HINT4L pack is the round-to-nearest build with its trunk re-rounded. TurboNAX
`tools/quantize/splice_trunk.py` rounds each of the 425 HINT8 trunk tensors with GPTQ onto int8 under the unchanged
round-to-nearest scales, using H1 statistics that `collect_h1.py` gathers on the same RedPajama set. The 16 HINT8
tensors of the MTP head, which have no H1, keep their round-to-nearest codes, and every other tensor is the
round-to-nearest build's byte for byte. The `hint8_rounding` record in `config.json` lists this.

## 2. `scripts/convert_qwen4_hint8.py` (the HINT8 pack)

`scripts/convert_qwen4_hint8.py` made Qwen4-35B-A3B-HINT8 from the BF16 release (FORMATS.md section 5.2 lists what the
pack stores).

The script reads the BF16 Qwen4-35B-A3B safetensors one shard at a time. It writes each projection on its list of
names as HINT8: `I8-H256-B256F` when K is above 256, `I8-H256-RF` when K is 256. The routed experts become stacked
HINT8. The name rules also match the `mtp.*` head, so the script quantizes the head's projections and routed experts
too. The scale rule is `s = max(a / 127, f32(1e-20))`, where `a` is the largest absolute value in a block of 256
rotated weights. The script rounds each code to the nearest integer, ties to
even, and clips it to ±127. It keeps every other tensor as the release stores it: the vision tower, norms, router
gates, GDN `in_proj_a` and `in_proj_b`, convolutions and embeddings. It hard-links each shard file that holds only PLE
n-gram tensors, so `--dst` must be on the same file system as `--src`. It runs on the CPU with NumPy.

| Flag | Default | Description |
|---|---:|---|
| `--src PATH` | required | The BF16 Qwen4-35B-A3B safetensors folder. |
| `--dst PATH` | required | The output folder. Its `config.json` gets the `hint8_quant` block. |
| `--oracle` | off | Runs the script's own HINT8 quantization check and exits. |
| `--dump-oracle FILE` | none | Writes synthetic `.x` (BF16), `.q` (I8) and `.s` (F32) tensors for the plugin's GPU oracle test (`QWEN4_ORACLE_FILE`). |

## 3. `quantize_hint4l.py` (HINT8 trunk, HINT4XL experts)

The tool's `README.md` in `tools/quantize/` documents every flag. A HINT4XL pack takes these settings:

```bash
python3 quantize_hint4l.py \
  --src /path/to/Qwen4-35B-A3B-BF16 \
  --dst /path/to/Qwen4-35B-A3B-HINT4XL \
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
  as the trunk, as in the HINT4L pack.
- The plugin does not load HINT4 trunk projections, `hint4l-g8`, `hint4l-g16b` or `hint4l-g16-m6` experts
  (FORMATS.md section 1).

The tool also takes an existing HINT8 pack as `--src`. It then reads the int8 rows in the rotated space, so the
weights are not rotated twice.

## 4. Hessians for GPTQ

`quantize_hint4l.py --hessians` takes rotated Hessians. The plugin writes them while it serves a calibration text,
when `MLX_SERVE_QWEN4_COLLECT_HESSIANS=<dir>` is set (`src/hessian.zig`).
