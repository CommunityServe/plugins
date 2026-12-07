# qwen4_hint8

Standalone CommunityServe model plugin for **Qwen4-35B-A3B** (`qwen4_moe`, `qwen4_moe_text`), serving:
- Raw **BF16** checkpoints (`Qwen/Qwen4-35B-A3B`) as the exact reference arm,
- Uniform **HINT8** (`I8-H256-B256F` for `K > 256`; `I8-H256-RF` for `K == 256`) checkpoints (`Qwen4-35B-A3B-HINT8`), and
- Canonical hybrid **HINT8 trunk + HINT4L-M8 MoE experts** (`hint4l-g16-m8`, `4.625 bpw` on experts, BF16 `mtp.*` head) checkpoints (`Qwen4-35B-A3B-HINT4L-M8`).

When `config.json` includes a `"hint4l_quant"` or `"hint8_quant"` marker block, `qwen4_hint8` claims the checkpoint with `Claim.by_marker`, so it takes the pack before `mlx-serve`'s built-in `qwen4_exp` plugin. HINT4L loads only for stacked routed experts, in the `hint4l-g16-m8`, `hint4l-g16` and `hint4l-g32` variants. HINT4L decode runs W4A16 (bf16 rotated activations) by default; `MLX_SERVE_QWEN4_W8A8_MOE=1` switches routed-expert decode to int8 activations.

## Documentation

- The HINT8 and HINT4L standard (`int8-paper/draft/hint8-hint4l-standard.md`, local): the names, the rotation, the quantizer, the fold, the HINT4L tables and the M8 table's provenance.
- [docs/FORMATS.md](docs/FORMATS.md): the forms this plugin loads, the tensors on disk, the `config.json` markers and the claim.
- [docs/QUANTIZER.md](docs/QUANTIZER.md): the CLI of `quantize_hint4l.py` and `scripts/convert_qwen4_hint8.py`, and `llm-test-infra/tools/roofline_profiler.py`.

## Build

```bash
zig build -Doptimize=ReleaseFast -Dmlx-serve-kit=/path/to/mlx-serve-plugin-kit -Dturbonax=/path/to/turbonax
zig build mlx-free-test -Dmlx-serve-kit=/path/to/mlx-serve-plugin-kit -Dturbonax=/path/to/turbonax
zig build gpu-test -Doptimize=ReleaseFast -Dmlx-serve-kit=/path/to/mlx-serve-plugin-kit -Dturbonax=/path/to/turbonax -Dmlx-lib=/path/to/mlx-lib
```

## Runtime Environment Variables

- `MLX_SERVE_QWEN4_NGRAM_RESIDENT`: controls whether the 41 GiB embedded BF16 PLE n-gram table (`shard_0..127`) is loaded once into RAM at startup (`pread` with `F_NOCACHE` across 32 threads) or read from disk per lookup via mmap:
  - `auto` / `1` / unset (default): reads the table into an anonymous memory mapping once at load if `gpu_bytes + table_bytes <= 7/8` of physical RAM.
  - `wired`: same as `auto`, then `mlock`s the in-memory table.
  - `0` / `off`: keeps lookups on file-backed mmap without allocating the 41 GiB in-memory copy.
- `MLX_SERVE_QWEN4_ROOFLINE=1`: emits live per-forward `[qwen4-roofline]` timing, CPU%, TFLOP/s, GB/s, and subsystem breakdown (`hc`, `gdn`, `attn`, `moe`, `ple`, `lm`) to the server log.
- `QWEN4_MTP_PROFILE=1`: emits live speculative decoding phase timings (`[mtp_prof]`).
- `QWEN4_ROOFLINE=1` (with `gpu-test`): runs Test 22 (`roofline by phase and kernel`) printing prefill (`S=8192`) and Cold-DRAM (`M=1, M=3`) roofline tables.
