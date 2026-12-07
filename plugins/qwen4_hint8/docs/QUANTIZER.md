# Quantizer & Benchmarking Tooling Guide

2026-12-05. This guide covers the offline quantizers that make HINT8 and HINT4L-M8 safetensors packs, and the `llm-test-infra` roofline profiler. The formats are defined in the HINT8 and HINT4L standard (`int8-paper/draft/hint8-hint4l-standard.md`, local); [FORMATS.md](FORMATS.md) says which forms this plugin loads.

---

## 1. Overview of Quantizer Scripts

| Script | Purpose | Target Formats | GPU Acceleration |
|---|---|---|---|
| `quantize_hint4l.py` *(in `hint4-proto/`)* | Streaming hybrid **HINT8 trunk + HINT4L MoE experts** converter (RTN & optional GPTQ+CD) | Trunk: `hint8` / `hint4l-*` / `raw`<br>Experts: `hint4l-g16-m8` (canonical), `hint4l-g16`, `hint4l-g32`, `hint4l-g8`, `hint4l-g16b`, `hint4l-g16-m6`, `hint8`, `raw`. This plugin loads only `hint8`, `raw`, and `hint4l-g16-m8` / `hint4l-g16` / `hint4l-g32` experts. | Yes (`--gpu` via MLX Metal kernels in `formats/gpu_lut.py`) |
| `scripts/convert_qwen4_hint8.py` *(in `plugins/qwen4_hint8/`)* | Streaming uniform **HINT8** converter for `Qwen4-35B-A3B` | `I8-H256-B256F` (`K > 256`) & `I8-H256-RF` (`K == 256`) | CPU NumPy (`rotate_h256`) |

For the canonical pack, run `quantize_hint4l.py` with `--trunk-format hint8 --expert-format hint4l-g16-m8 --gpu` and `--lut-npy` set to the M8 table file. That file is `lut_g16_m8_v1.npy` beside TurboNAX's `src/hint4l/lut.zig` (branch `hint-kernels`), which records its provenance; it holds the same values as `HINT4_LUT_G16_M8` in TurboNAX's `src/hint4l/lut.metal`. The prototype's `metal/hint4_lut.metal` and `formats/block_lut.py` hold no M8 table. `classify_tensor` has no rule for `mtp.` names, so pass `--exclude` for the `mtp.*` head to keep it BF16, as the canonical pack has it.

---

## 2. `quantize_hint4l.py` Reference

### 2.1 Prerequisites
- Python 3.10+ with `numpy`
- Optional for `--gpu`: Apple Silicon with `mlx` installed (`mx.metal.is_available() == True`), providing Metal-accelerated FWHT `H256`, scale search, GPTQ LDLQ Cholesky/coordinate-descent, and nibble packing.

### 2.2 Complete CLI Flags (`quantize_hint4l.py`)

| Flag | Default | Description |
|---|---:|---|
| `--src PATH` | *required* | Source Safetensors directory (or single `.safetensors` file). Supports raw `BF16`/`F16`/`F32` **and** existing `HINT8` (`I8` + `F32`) checkpoints without double-H256 rotation. |
| `--dst PATH` | — | Output directory for quantized shards, updated `model.safetensors.index.json`, `config.json` (`hint4l_quant` block), and copied tokenizer/processor files. |
| `--trunk-format FMT` | `hint8` | Trunk 2D linear format: `hint8`, `hint4l-g8`, `hint4l-g16b`, `hint4l-g16`, `hint4l-g32`, `raw`. This plugin loads no 2D HINT4L: it casts a non-I8 linear to bf16. |
| `--expert-format FMT` | `hint4l-g16` | MoE expert format (3D stacked & 2D per-expert): `hint4l-g16-m8`, `hint4l-g16`, `hint4l-g32`, `hint4l-g8`, `hint4l-g16b`, `hint4l-g16-m6`, `hint8`, `raw`. The default is not the canonical `hint4l-g16-m8`. `hint4l-g16-m6` is not a conforming format: its U8 selectors look like M8 selectors, and this plugin would decode them through the 256-row M8 table. |
| `--lut-npy PATH` | `None` | Required for `hint4l-g16-m8` / `hint4l-g16-m6`: the `[256, 16]` int8 table `.npy`. For M8 use `lut_g16_m8_v1.npy` (TurboNAX `hint-kernels`, `src/hint4l/`, file sha256 `ebb4b052…0b97`). |
| `--gpu` | `False` | Run H256 FWHT, HINT8, and HINT4L / GPTQ quantization on Metal GPU via `formats/gpu_lut.py`. Forces `--workers 1` to avoid GPU contention. |
| `--fast` | `False` | Fast 1-pass RTN instead of default 3-alpha + 2-pass quality RTN (`passes=1, alphas=(1.0,)`). |
| `--hessians PATH` | `None` | Optional `.npz` file or directory of `[K/256, 256, 256]`, `[K, K]`, or `[E, K/256, 256, 256]` Hessians to enable GPTQ error propagation. *(Explicitly guards `mtp.*` prefixes so trunk layer `0` Hessians never match `mtp.layers.0`.)* |
| `--gptq-damp FLOAT` | `0.01` | Diagonal Cholesky damping fraction for GPTQ. |
| `--cd-iters INT` | `2` | Post-GPTQ coordinate-descent refinement iterations inside each block. |
| `--no-actorder` | `False` | Disable descending-diagonal activation column ordering inside GPTQ. |
| `--mixed-hint8-layers SPEC` | `""` | Comma/range layer indices (e.g. `0-3,38-39`) where MoE experts remain `HINT8` instead of `HINT4L`. |
| `--bf16-scales` | `False` | Round outer `B256F` `float32` scales to nearest BF16 (stored as `F32` on disk for parity). |
| `--emit-as-hint8` | `False` | Emit unpacked `I8` + `F32` tensors matching HINT8 schema on disk for zero-kernel proxy KLD evaluation. |
| `--include-vision` | `False` | Include `.visual.` / `.vision` tensors (skipped by default). |
| `--include REGEX` | `None` | Repeatable regex forcing matching `2D`/`3D` (`256 \| K`) tensors to quantize. |
| `--exclude REGEX` | `None` | Repeatable regex forcing matching tensors to stay raw. |
| `--chunk-rows INT` | `1024` | Row chunk size bounding worker peak RAM during SQNR/round-trip verification. |
| `--workers INT` | `1` | Parallel shard worker processes (CPU mode only; `--gpu` forces `1`). |
| `--dry-run` | `False` | Parse shard headers, verify classification, and print byte/bpw conversion plan without writing files. |
| `--verify` | `False` | Assert bit-exact `unpack_lut_to_int8` round-trip (`np.array_equal(q_enc, q_dec)`) and compute per-tensor SQNR (`dB`), `RelL2`, and `WorstRowL2`. |
| `--oracle` | `False` | Run the self-contained oracle: 12 cases (safetensors round trips, GPTQ, HINT8 to HINT4L, and GPU parity, which it skips without Metal). |

### 2.3 How Double-Rotation Is Prevented (`HINT8 → HINT4L` Re-Quantization)
When `--src` is an already-quantized `HINT8` checkpoint, quantized tensors have dtype `I8` paired with `.scales` (`F32`) in the same shard. `quantize_hint4l.py` detects `dt == "I8"` and reconstructs `rot_f32` directly in H256-rotated space via `hint8_raw_to_rot_f32` instead of re-applying `H256`, making `BF16 → HINT8 → HINT4L` mathematically clean and much faster when iterating on expert formats.

### 2.4 Special Handling of Pure-PLE Shards
If every tensor in a Safetensors shard matches `.ngram_embedding.shard_`, `quantize_hint4l.py` hard-links the shard directly into `--dst` via `os.link` rather than rewriting ~41 GiB of BF16 embeddings.

---

## 3. Common Quantization Recipes

### 3.1 Canonical Hybrid `Qwen4-35B-A3B-HINT4L-M8` (GPU-Accelerated)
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

### 3.2 Dry-Run Plan Check + 12-Test Quantizer Self-Oracle
```bash
# Inspect classification & projected sizes without writing
python3 quantize_hint4l.py \
  --src /path/to/Qwen4-35B-A3B-BF16 \
  --expert-format hint4l-g16-m8 \
  --lut-npy /path/to/lut_g16_m8_v1.npy \
  --dry-run

# Verify CPU, GPTQ, Full-K+CD, HINT8->HINT4L, and Metal GPU parity
python3 quantize_hint4l.py --oracle
```

---

## 4. `scripts/convert_qwen4_hint8.py` Reference (Uniform HINT8)

Converts raw BF16 Qwen4-35B-A3B Safetensors to uniform **HINT8** (`I8-H256-B256F` + `I8-H256-RF`) while preserving vision (`*.visual.*`), norms, router gates, convs, embeddings, PLE shard tables, and `mtp.*` in BF16.

| Flag | Default | Description |
|---|---:|---|
| `--src PATH` | *required* | Source BF16 Qwen4-35B-A3B Safetensors directory |
| `--dst PATH` | *required* | Destination HINT8 output directory (writes `hint8_quant` in `config.json`) |
| `--oracle` | `False` | Run standalone Python HINT8 quantization sanity test |
| `--dump-oracle FILE` | `None` | Emit synthetic `.x` (BF16), `.q` (I8), `.s` (F32) oracle tensors for Zig Test 4 (`QWEN4_ORACLE_FILE=...`) |

---

## 5. Performance & Utilization Profiling (`llm-test-infra/tools/roofline_profiler.py`)

`llm-test-infra/tools/roofline_profiler.py` measures and compares the three roofline pillars across live `mlx-serve` runs and plugin microbenchmarks:

1. **Utilization (Scheduling)**: `ioreg` (`Device Utilization %`, `Renderer Utilization %`, `Tiler Utilization %`), GPU bubble (`100 - Device Util %`), process CPU% (`ps`), host encode share (`encode_ms / wall_ms`), and `[mtp_prof]` non-eval overhead.
2. **FLOPs (GEMM Quality)**: End-to-end effective prefill `TFLOP/s` (`%NAX peak` / `%BF16 peak`), live `[qwen4-roofline]` prefill rates, and ranked `QWEN4_ROOFLINE=1` GEMM bottlenecks with ms headroom at 200 TOP/s.
3. **Memory Bandwidth (GEMV Quality)**: Live effective decode DRAM `GB/s` (`%BW peak`) and Cold-DRAM `M=1`/`M=3` kernel bandwidth bottlenecks with ms headroom at 85% DRAM peak.

```bash
# 1. Monitor a live run1.sh benchmark (records telemetry.tsv + telemetry_summary.json)
python3 ~/llm-test-infra/current/tools/roofline_profiler.py monitor \
  --out "$RUN_DIR" --log "$RUN_DIR/serve.log" --mark "$RUN_DIR/first-token" \
  --interval 0.1 --cmd "..."

# 2. Analyze microbench + live run into 3-pillar Markdown & JSON scorecard
python3 ~/llm-test-infra/current/tools/roofline_profiler.py analyze \
  --microbench ~/qwen4-work/roofl_main_base.log \
  --run-dir "$RUN_DIR" \
  --model-profile qwen4-35b-a3b-hint4l-m8 \
  --json baseline_roofline.json --md baseline_roofline.md

# 3. Compare baseline vs optimization candidate
python3 ~/llm-test-infra/current/tools/roofline_profiler.py compare \
  baseline_roofline.json cand_roofline.json
```
