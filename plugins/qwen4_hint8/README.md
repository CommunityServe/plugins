# qwen4_hint8

This README describes plugin version 0.1.0. The plugin is in development. Its settings section, its preset table and
its benchmark table are not final yet.

## Summary

`qwen4_hint8` is a CommunityServe model plugin for Qwen4-35B-A3B (`model_type` `qwen4_moe` or `qwen4_moe_text`). It
builds only against the public mlx-serve plugin kit and [TurboNAX](https://github.com/davidtai/turbonax). It runs the
model's forward with its own code: the GatedDeltaNet and gated-attention layers, the hyper-connection residual
streams, the per-layer embedding (PLE) with its n-gram table, the routed and shared experts, and speculative decoding
with a DFlash2 block drafter (the served drafter, from its own pack) or the in-checkpoint MTP head.

Two packs ship with this version. Both have a HINT8 trunk, where every quantized projection is Hadamard-rotated
int8 with f32 scales.

- Qwen4-35B-A3B-HINT4L (the HINT4L pack, 63.4 GB on disk) is the default pack and the smaller one. Use it
  unless you need the HINT8 pack's accuracy. Its routed experts are HINT4L, which stores 4-bit codes and, for each
  group of 16 weights, a 4-bit selector that picks one of 16 int8 tables. GPTQ rounded the experts and the 425 HINT8
  trunk projections on a RedPajama calibration set. It replaces an earlier build of the HINT4L pack, which differs
  only in its round-to-nearest trunk; the plugin serves both the same way.
- Qwen4-35B-A3B-HINT8 (the HINT8 pack, 78.8 GB on disk) is uniform HINT8: every quantized tensor is HINT8, and the other
  tensors stay as the release stores them. Its routed experts, in the trunk and in the MTP head, are HINT8 too. It is
  the larger pack and the more accurate one.

No setting selects the model pack: the plugin serves the pack that the host loads. The BF16 release is the reference
for both packs. The plugin can also load a HINT8-trunk pack with HINT4XL or HINT4M experts, but no pack in those
formats ships with this version. On an M5-class GPU the HINT8 and HINT4 projections run on the matrix units (NAX)
through TurboNAX. Both shipped packs, and every HINT8 or HINT4 pack, are lossy against the BF16 release.

## What it serves

| item | value |
|---|---|
| `model_type` | `qwen4_moe` and `qwen4_moe_text` (`config.zig` `model_types`) |
| claim | "by marker" when `config.json` has a `hint8_quant` or `hint4l_quant` block; an unmarked pack only with `MLX_SERVE_QWEN4_CLAIM=all` in the process environment (`config.zig` `claimsFn`) |
| shipped packs | Qwen4-35B-A3B-HINT4L, the default: GPTQ-rounded HINT8 trunk, HINT4L routed experts. Qwen4-35B-A3B-HINT8: uniform HINT8 (`scripts/convert_qwen4_hint8.py`). Both in `docs/FORMATS.md` section 5 |
| reference | the BF16 release with its 128 embedded PLE n-gram shards, claimed only with `MLX_SERVE_QWEN4_CLAIM=all` in the process environment (the host claims before the env file loads) |
| other formats it loads | HINT8-trunk packs with HINT4XL or HINT4M experts (`docs/FORMATS.md` section 1) |
| drafters | the served drafter: a DFlash2 block drafter from its own pack, Qwen4-35B-A3B-Dflash2, quantized to 4 bits at load (`MLX_SERVE_QWEN4_DFLASH2_PATH`, `src/dflash2.zig`, `docs/FORMATS.md` section 6); without that pack, the pack's `mtp.*` head (`src/mtp.zig`) |
| inputs | text |
| hardware | the HINT8 and HINT4 kernels need an M5-class GPU with NAX |

mlx-serve's built-in `qwen4_exp` runner claims `qwen4_moe` "by type" at this repository's kit pin, so a host with that
built-in serves the BF16 release itself. The plugin serves every HINT8 and HINT4 pack. With `MLX_SERVE_QWEN4_CLAIM=all`
it claims the BF16 release too, by marker, which ranks above the built-in. A KLD reference run uses this setting, so
that the plugin computes the reference logits.

## How it works

- **Projections.** A HINT8 projection with more than 16 rows runs TurboNAX's int8 NAX GEMM on int8 rotated activations.
  With 16 rows or fewer it runs a GEMV on bf16 rotated activations (`src/hint8_linear.zig`). A BF16 projection runs
  MLX's matmul.
- **Experts.** The router is the kit's top-k kernel. The routed experts run TurboNAX's grouped int8 MoE kernels for
  HINT8 and HINT4 banks, and MLX's `gather_mm` for BF16 banks. HINT4 decode multiplies 4-bit weights by bf16 rotated
  activations by default (`src/hint8_moe.zig`). With the served settings, the HINT4 experts are converted to int8 at
  load and serve as HINT8. The down projection's weighted scatter adds in int32 fixed point, so its sum does not depend
  on the order the GPU adds in (`TNX_MOE_S2_DET_I32=2`).
- **PLE n-gram table.** The table has 160,003,584 rows of 128 values in 128 shards: 41 GB of BF16 rows in the
  release, or 11.5 GB of HINT4L rows (L4G16-B128F, 72 bytes a row) or 12.2 GB of HINT4XL rows (L4G16M8-B128F, 76 bytes)
  in a pack with the `ple_ngram_quant` marker. The plugin holds it in memory or reads rows from the files, and decodes
  quantized rows to BF16 as it gathers them
  (`src/ple_table.zig`, `src/load.zig`; the format is in docs/FORMATS.md).
- **Attention.** Full-attention layers use gated GQA with QK-norm, partial RoPE and the QSA sparse indexer
  (`src/attn.zig`). GatedDeltaNet layers use the kit's recurrence and TurboNAX's chunked kernels (`src/gdn.zig`).
- **Prompt passes.** The plugin sizes its own prompt passes (`src/passes.zig`, the engine's `ModelTable.passes`): with
  `--prefill-chunk 18432`, a prompt of up to 18,432 tokens prefills in one pass.
- **Drafting.** With `MLX_SERVE_QWEN4_DFLASH2_PATH` set, the DFlash2 drafter drafts a tree of up to 8 tokens a round
  from the trunk's hidden states, and the trunk verifies it; acceptance is exact. Without it, the MTP head drafts, and
  the host's `--mtp-depth`, `--mtp-min-depth` and `--mtp-max-depth` set the depth.

The pack formats, the tensors on disk and the `config.json` markers are in [docs/FORMATS.md](docs/FORMATS.md). The
quantizers that write the packs are in [docs/QUANTIZER.md](docs/QUANTIZER.md).

## Settings

<!-- PENDING: this section is rewritten when the settings registry and the presets land (one simple preset plus every
flag; every value engages with a load-line entry or refuses the load by name). Until then it lists only the settings a
user needs. -->

Settings are environment variables. At load the plugin reads its defaults from `qwen4_hint8.env`
(`$MLX_SERVE_QWEN4_ENV_FILE`, then `~/.mlx-serve/qwen4_hint8.env`, then `./qwen4_hint8.env`); a variable already set in
the process wins. That file is the measured configuration, and it turns on lossy int8 paths. Every kernel it serves is
deterministic: the same request gives the same bytes on every run. Its server flags are in `MLX_SERVE_FLAGS`
(`--ctx-size 32768 --wired-margin-gib 2 --no-pld --prefix-cache-entries 0 --prefill-chunk 18432`). The settings a user
needs:

- `MLX_SERVE_QWEN4_NGRAM_TABLE=<dir>` loads the PLE n-gram table from that directory. Without it, the plugin reads the
  table from the pack when the pack holds it, or else from the directory the pack's `ple_ngram_table` block names, next
  to the pack (for example `Qwen4-35B-A3B-NGRAM-HINT4XL/` beside `Qwen4-35B-A3B-HINT4L/`; one table serves every pack). A
  table outside the pack must be the format and digest the pack names; a pack whose table is missing stops the load and
  names the repo to download (`src/ple_table.zig` resolveTableDir, checkTableDir).
- `MLX_SERVE_QWEN4_NGRAM_RESIDENT` chooses where the PLE n-gram table lives. Unset or empty, it takes the table's
  default: a BF16 table (about 38 GiB) stays on disk (`off`), and a HINT4L or HINT4XL table (about 10.7 or 11.3 GiB)
  is held in memory (`auto`).
  - `0` or `off` keeps the table on disk, with no copy in memory. Rows are read from the
    shard files with `pread` through an LRU cache of `MLX_SERVE_QWEN4_NGRAM_CACHE_MB` megabytes (default 256, at most
    4096) on `MLX_SERVE_QWEN4_NGRAM_IO_THREADS` threads (default 32). `MLX_SERVE_QWEN4_NGRAM_OFFLOAD_FAST=0` reads
    through `mmap` instead, and `MLX_SERVE_QWEN4_NGRAM_NOCACHE=1` turns the cache off.
  - `1` or `auto` reads the table into memory once at load, if the GPU bytes plus the table fit in 7/8 of physical
    RAM. If they do not fit, the table stays on disk.
  - `wired` does the same as `1`, then locks the copy with `mlock`.
  - Any other value stops the load with `InvalidNgramResidentSetting`.

  The load log names the mode and its source, for example `mode resident (default for a table in HINT4L L4G16-B128F)`.
  Every mode returns the same rows,
  so the output does not change.
- `MLX_SERVE_QWEN4_W8A8_MOE=1` runs the routed experts' decode on int8 activations instead of bf16.
- `MLX_SERVE_QWEN4_DFLASH2_PATH=<dir>` loads the DFlash2 drafter pack from `<dir>` (Qwen4-35B-A3B-Dflash2). The served
  configuration sets it; the env file sets the drafter's other settings (4-bit weights, a tree 8 wide).
- `MLX_SERVE_QWEN4_COLLECT_HESSIANS=<dir>` makes the server write rotated Hessians for the quantizer
  (`src/hessian.zig`). It is a calibration tool, not a serving setting.

## Build and test

Build and test on a Mac with the pinned toolchain. `scripts/setup.sh` fetches the pinned Zig and kit.

```sh
scripts/build.sh qwen4_hint8      # mlx-free-test, then a ReleaseFast dylib
```

`build.zig.zon` pins TurboNAX by URL and hash. To build against a local TurboNAX checkout instead:

```sh
cd plugins/qwen4_hint8
../../.zig-toolchain/zig build -Doptimize=ReleaseFast -Dturbonax=<turbonax checkout>
../../.zig-toolchain/zig build mlx-free-test -Dturbonax=<turbonax checkout>
../../.zig-toolchain/zig build gpu-test -Dturbonax=<turbonax checkout> -Dmlx-lib=<dir with libmlx.dylib and libmlxc.dylib>
```

| step | what it runs |
|---|---|
| `zig build` | the ReleaseFast dylib `zig-out/lib/libqwen4_hint8.dylib` |
| `zig build test` | the MLX-free tests in `config.zig` |
| `zig build mlx-free-test` | `test`, then the plugin's tests whose names start with `qwen4_hint8:` (the `test_step` of `plugin.json`) |
| `zig build gpu-test -Dmlx-lib=<dir>` | the GPU tests whose names start with `gpu-q4h8:`; `-Dgpu-filter=<text>` runs a subset |
| `zig build gpu-test-build -Dmlx-lib=<dir>` | compiles the GPU tests without running them |

`-Dmlx-serve-kit=<dir>` builds against a staged kit instead of `../../.kit/kit`.

## Benchmarks

Not measured for this version. This section will give decode and prefill tok/s for each pack and preset, each with
its machine and commit.

## Open items

| item | what closes it |
|---|---|
| The settings are about 150 environment variables read in many places, with defaults in code. No preset exists, and a value outside a switch's set is not refused. | The settings registry with one simple preset and every flag. |
| The bill names only the SSM checkpoint bytes, and the resident-bytes hook subtracts a fixed 44 GiB. The in-memory PLE table, the drafters and the per-slot state are not billed. | A bill that is the sum of what the load allocates. |
| No speed or accuracy number is recorded for this version. | A measured table in "Benchmarks". |

## License

MIT. See the repository's [LICENSE](../../LICENSE) and [NOTICE](NOTICE).
