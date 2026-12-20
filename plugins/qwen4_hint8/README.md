# qwen4_hint8

This README describes plugin version 0.2.0. The plugin is in development. Its settings section and single-stream
benchmark table are not final yet.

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
  in a pack with the `ple_ngram_quant` marker. The plugin reads the whole table into memory at load and decodes
  quantized rows to BF16 as it gathers them
  (`src/ple_table.zig`, `src/load.zig`; the format is in docs/FORMATS.md).
- **Attention.** Full-attention layers use gated GQA with QK-norm, partial RoPE and the QSA sparse indexer
  (`src/attn.zig`). GatedDeltaNet layers use the kit's recurrence and TurboNAX's chunked kernels (`src/gdn.zig`).
- **Quicksilver Zero-MLX backend.** Build with `-Dquicksilver=true` to link Quicksilver Metal 4 (`build.zig.zon` pins
  `quicksilver-ai/quicksilver` commit `2457a019b944f6d68e11fabbb315d1018d088482`). Set `MLX_SERVE_QWEN4_ZERO_MLX=1`
  (or `QWEN4_ZERO_MLX=1`) to run compute, weights, and KV caches on Quicksilver with zero `libmlx` compute calls
  (`src/sdk_mlx_wrap.zig` converts tensors at the host plugin boundary only). Without that flag, the plugin runs on
  Stock MLX.
- **High-concurrency stability.** Version 0.2.0 supports 32 or more concurrent sessions with client aborts. It
  validates all slots up front, chunks batches over 256 rows (`src/serve.zig`), and keys persistent state by
  plugin-owned IDs instead of transient host handles. Host `abi.Handle` cache pointers are valid only for a single ABI
  call (`mlx-serve` `7d2b38fa0` allocates `cache_ops.Slot` on the stack in `driver.zig:2326`). `W1PersistGdnPool`
  (`src/gdn.zig`) keys live and parked rows by `slot_id`. `PersistentGroupGdnState` (`src/mtp.zig`) keys rows by
  `*SlotState` and parks detached slots in `SlotState.parked_gdn` (`src/model.zig`), which flushes into the live cache
  handle on the slot's next call. `SoloLazyGdnState` keys by `model_ptr`. Custom Metal kernels that mutate inputs in
  place declare explicit `@qs_write_inputs` tags, and `src/quicksilver_bridge.zig` delegates write-input mask
  computation to Quicksilver.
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

Settings are environment variables. At load, `src/env_file.zig` reads defaults from `qwen4_hint4l.env` for HINT4 packs
or `qwen4_hint8.env` for HINT8 packs. It checks `$MLX_SERVE_QWEN4_ENV_FILE`, `~/.mlx-serve/`, the current directory,
and embedded defaults; a variable already set in the process wins. Those env files hold the measured configuration, and
they turn on lossy int8 paths. Every kernel it serves is deterministic: the same request gives the same bytes on every
run. Its server flags are in `MLX_SERVE_FLAGS` (`--ctx-size 32768 --wired-margin-gib 2 --no-pld --prefix-cache-entries 0
--prefill-chunk 18432`). The settings a user needs:

- `MLX_SERVE_QWEN4_NGRAM_TABLE=<dir>` loads the PLE n-gram table from that directory. Without it, the plugin reads the
  table from the pack when the pack holds it, or else from the directory the pack's `ple_ngram_table` block names, next
  to the pack (for example `Qwen4-35B-A3B-NGRAM-HINT4XL/` beside `Qwen4-35B-A3B-HINT4L/`; one table serves every pack). A
  table outside the pack must be the format and digest the pack names; a pack whose table is missing stops the load and
  names the repo to download (`src/ple_table.zig` resolveTableDir, checkTableDir).
- The PLE n-gram table is always held in memory: the plugin reads it once at load (a BF16 table is about 38 GiB, a
  HINT4L or HINT4XL table about 10.7 or 11.3 GiB). The on-disk reader and its cache are retired. If the weights plus
  the table do not fit in 7/8 of physical RAM, the load stops, names the table's size and points to the 4-bit table
  repo `OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL`. The memory planner always counts the whole table.
- `MLX_SERVE_QWEN4_NGRAM_RESIDENT` sets how the table is held:
  - unset, empty, `1` or `auto`: in memory;
  - `wired`: in memory, then locked with `mlock`;
  - `0` or `off` asked for the retired on-disk reader: the load stops with `NgramOffloadRetired`;
  - any other value stops the load with `InvalidNgramResidentSetting`.

  The load log names the mode and its source, for example `mode resident (default)`. Both modes return the same rows,
  so the output does not change.
- `MLX_SERVE_QWEN4_ZERO_MLX=1` (or `QWEN4_ZERO_MLX=1`) runs the plugin on the Quicksilver Metal 4 backend when built
  with `-Dquicksilver=true`. The default (`0`) runs Stock MLX.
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

`build.zig.zon` pins both TurboNAX and Quicksilver by URL and hash. Unlike `nvfp4_ds41`, `qwen4_hint8` imports
Quicksilver as a Zig package dependency. For offline builds against a local Quicksilver checkout, pass
`--fork=<cwd-relative path>` together with `-Dquicksilver=true` (do not pass a directory path to `-Dquicksilver`):

```sh
cd plugins/qwen4_hint8
../../.zig-toolchain/zig build -Doptimize=ReleaseFast -Dquicksilver=true
../../.zig-toolchain/zig build mlx-free-test -Dquicksilver=true
../../.zig-toolchain/zig build -Doptimize=ReleaseFast --fork=<relative quicksilver path> -Dquicksilver=true
../../.zig-toolchain/zig build -Doptimize=ReleaseFast -Dturbonax=<turbonax checkout>
../../.zig-toolchain/zig build mlx-free-test -Dturbonax=<turbonax checkout>
../../.zig-toolchain/zig build gpu-test -Dturbonax=<turbonax checkout> -Dmlx-lib=<dir with libmlx.dylib and libmlxc.dylib>
```

| step | what it runs |
|---|---|
| `zig build -Doptimize=ReleaseFast` | the ReleaseFast dylib `zig-out/lib/libqwen4_hint8.dylib` (`zig build` alone builds `Debug`) |
| `zig build -Doptimize=ReleaseFast -Dquicksilver=true` | the ReleaseFast dylib linked against pinned `quicksilver@2457a019` |
| `zig build test` | the MLX-free tests in `config.zig` |
| `zig build mlx-free-test` | `test`, then the plugin's tests whose names start with `qwen4_hint8:` (the `test_step` of `plugin.json`) |
| `zig build gpu-test -Dmlx-lib=<dir>` | the GPU tests whose names start with `gpu-q4h8:`; `-Dgpu-filter=<text>` runs a subset |
| `zig build gpu-test-build -Dmlx-lib=<dir>` | compiles the GPU tests without running them |

`-Dmlx-serve-kit=<dir>` builds against a staged kit instead of `../../.kit/kit`.

## Benchmarks

### High-concurrency stability (0.2.0)

We measured `qwen4_hint8 0.2.0` (commit `ad7ef92d`) on 2026-12-20 on an M5 Ultra 512 GB Mac Studio. The server ran
`Qwen4-35B-A3B-HINT4L` with `Qwen4-35B-A3B-Dflash2` via `load_env.sh` (`qwen4_hint4l.env`) and
`--ctx-size 65536 --max-concurrent 64`. Subsequent release commits updated only `plugins.json` and this README. All
four Zig build and test gates (`Stock MLX` and `Quicksilver Zero-MLX`, `mlx-free-test` and `ReleaseFast`) passed on the
same machine.

| Mode | Workload | Completed | Errors | Aggregate tok/s | Peak footprint |
|---|---|---|---|---|---|
| Stock MLX (`MLX_SERVE_QWEN4_ZERO_MLX=0`) | `B=24` greedy | 24/24 | 0 | 532.6 | 63.0 GB |
| Stock MLX (`MLX_SERVE_QWEN4_ZERO_MLX=0`) | `B=32` card | 32/32 | 0 | 553.0 | 64.0 GB |
| Stock MLX (`MLX_SERVE_QWEN4_ZERO_MLX=0`) | `chaos32` (8 client aborts) | 24/32 (8 aborts) | 0 | 135.5 | 63.0 GB |
| Stock MLX (`MLX_SERVE_QWEN4_ZERO_MLX=0`) | 32-Bee 4-turn room (prefix cache on) | 122/128 (6 aborts) | 0 | 470.3 | 63.0 GB |
| Quicksilver Zero-MLX (`MLX_SERVE_QWEN4_ZERO_MLX=1`) | `B=16` greedy | 16/16 | 0 | 188.6 | 55.0 GB |
| Quicksilver Zero-MLX (`MLX_SERVE_QWEN4_ZERO_MLX=1`) | `B=24` greedy | 24/24 | 0 | 193.8 | 56.0 GB |
| Quicksilver Zero-MLX (`MLX_SERVE_QWEN4_ZERO_MLX=1`) | `B=32` greedy | 32/32 | 0 | 190.7 | 56.0 GB |
| Quicksilver Zero-MLX (`MLX_SERVE_QWEN4_ZERO_MLX=1`) | `B=32` card | 32/32 | 0 | 168.6 | 56.0 GB |
| Quicksilver Zero-MLX (`MLX_SERVE_QWEN4_ZERO_MLX=1`) | `chaos32` (8 client aborts) | 24/32 (8 aborts) | 0 | 146.7 | 59.0 GB |
| Quicksilver Zero-MLX (`MLX_SERVE_QWEN4_ZERO_MLX=1`) | 32-Bee 4-turn room (prefix cache on) | 122/128 (6 aborts) | 0 | 157.9 | 61.0 GB |

After the stress suite, both modes repeated two back-to-back greedy decode runs bit for bit with zero error or crash
lines in the server logs. Stock MLX produced sha `1f21ae3eb8e7` at 152.5 and 201.8 tok/s (run 1 and run 2). Zero-MLX
produced sha `ebee1636536d` at 180.0 and 237.2 tok/s, with run 2 hitting the warmed prefix cache. Quicksilver Zero-MLX
batched decode currently trails Stock MLX (`168.6` vs `553.0` tok/s at `B=32` card). High-batch Qwen4 Zero-MLX
scheduling and command-buffer batching are not yet tuned to Stock MLX parity. Single-stream 16K standard-cell numbers
for `0.2.0` are not yet tabulated here.

## Open items

| item | what closes it |
|---|---|
| The settings are about 150 environment variables read in many places, with defaults in code. No preset exists, and a value outside a switch's set is not refused. | The settings registry with one simple preset and every flag. |
| The bill names only the SSM checkpoint bytes, and the resident-bytes hook subtracts a fixed 44 GiB. The in-memory PLE table, the drafters and the per-slot state are not billed. | A bill that is the sum of what the load allocates. |
| Quicksilver Zero-MLX batched decode (`168.6` tok/s at `B=32` card) trails Stock MLX (`553.0` tok/s). | Profile and tune Qwen4 Zero-MLX batched decode command-buffer scheduling and kernel dispatch overhead. |
| Single-stream standard-cell speed and KLD numbers for `0.2.0` are not yet recorded in this README. | A measured single-stream table in "Benchmarks". |

## License

MIT. See the repository's [LICENSE](../../LICENSE) and [NOTICE](NOTICE).
