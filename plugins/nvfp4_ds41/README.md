# nvfp4_ds41

DeepSeek-V4.1-Flash on NVIDIA's `DeepSeek-V4.1-Flash-1017-NVFP4` checkpoint, as an outside model plugin for mlx-serve.
It runs the tuned runner of mlx-serve pull request 1256 (its levers, NVFP4 and MXFP4 expert kernels, DSpark), copied
into `src/ds41/` by `scripts/sync-ds41.sh` and built against the plugin kit. M5-class Macs (NAX); the full NVFP4 pack
needs a Mac with 512 GiB.

## The pack

Convert NVIDIA's checkpoint on the Mac that serves it (header-only: the weight codes keep NVIDIA's bytes, two side
shards hold the scales, and the converter checks the result):

    python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR DST_DIR                  # NVFP4 routed experts (default)
    python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR DST_DIR --experts-mxfp4  # the MXFP4 view of the same values

It also writes DSpark's draft vocabulary, `DST_DIR/draft-vocab.txt` (`scripts/dsv41_draft_vocab.txt`). Keep SRC_DIR:
unchanged shards are symlinks to it.

## Which packs it claims

A marker claim (`config.zig`): `model_type` deepseek_v41, ModelOpt's `quantization_config` (`quant_method`
modelopt) and the converter's side shard `model-mxfp8-scales.safetensors`. mlx-serve hands a pack to an outside plugin
only when its claim ranks above every built-in's; the in-tree deepseek_v41 claims by `model_type`, so it keeps every
other V4.1 pack: NVIDIA's checkpoint as published, mlx-community's packs, sushi's STQ packs (`sushi_ds41`) and the EXL3
repacks (`turboexl3_ds41`). `/v1/models` shows `"plugin": "nvfp4_ds41"` for a pack it serves.

## Options

The runner's switches are this plugin's options, `NVFP4_DS41_<NAME>` (mlx-serve's in-tree runner reads
`MLX_SERVE_DSV41_<NAME>`; the names never collide). The manifest declares each one, so the app's plugin page lists
them; a shell variable works the same.

- `NVFP4_DS41_PRECISION`: `lossless` (default) or `lossy`. Lossy adds the LOSSY switches (PF_INT8=4, the f16
  attention core without NAX). The in-tree runner's third lossy pick, typical acceptance for sampled DSpark rounds,
  is the engine's here: pass `--mtp-typical 0.3 --mtp-typical-eps 0.09` to have it.
- `NVFP4_DS41_STACK_<PREFILL|ATTENTION|DECODE|SPEC|MEMORY>=0`: one stack's default-on switches take their `=0` path.
- Every switch, its class (EXACT, REORDER, TF32, DRAFT-ONLY, REQUANT, LOSSY), default and evidence:
  [src/ds41/LEVERS.md](src/ds41/LEVERS.md), rendered from `src/ds41/levers.zig` (a test holds the two together).

## What differs from the in-tree runner of PR 1256

The model code is the same commit (`src/ds41/DS41_COMMIT`). What an outside plugin cannot reach:

- **DSpark** runs behind the engine's served-drafter seam (`src/drafter.zig`, `abi.NativeDrafter`): the engine's
  round ladder picks each round's width and its copies of the context; greedy rounds keep the runner's exact argmax
  accept; sampled rounds are accepted by the engine (exact rule; `DRAFT_SAMPLE` draws the drafts as in-tree). Not
  here: the runner's confidence and policy2 width policies, group rounds (one request's round at a time) and
  `DRAFT_VOCAB_PROMPT` (the seam hands no prompt ids; the pack's `draft-vocab.txt` serves alone). LEVERS.md's engine
  rows `MLX_SERVE_DSPARK_POLICY2` and `_MODELED` are the in-tree engine path's; nothing here reads them.
- **Prompt passes**: the engine's DeepSeek pass planner (`PF_PASS_SIZE`'s near-equal memory-sized passes,
  `PF_PASS_CEIL`) is in-tree only. The engine cuts the prompt by its default chunking (`--prefill-chunk`).
- **Tensor parallel and the two-Mac pair**: engine-private, not served.
- **`PF_KEEP_WIDE`** needs mlx-serve's patched MLX (`patches/mlx-metal-wide-reserve.patch`); without it the switch
  declines by name and the pass allocates as before.

## Build and test

From the repository root, with a kit staged from the mlx-serve branch this plugin needs (`kit_note` in plugin.json):

    scripts/setup.sh
    MLX_SERVE_KIT=<mlx-serve checkout>/zig-out/kit/mlx-serve-plugin-kit-<version> scripts/build.sh nvfp4_ds41
    scripts/check.sh nvfp4_ds41 --model <converted pack>
    scripts/install.sh nvfp4_ds41 --home ~/tmp/h

From `plugins/nvfp4_ds41`:

    ../../.zig-toolchain/zig build mlx-free-test                              # the claim and the lever table
    ../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir holding libmlxc.dylib> # every copied test, on Metal
    ../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir> -Dgpu-filter=<text>    # the tests whose names hold it
    ../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir> -Dslow-tests           # the wide tests at 384 experts

Not copied (they need mlx-serve's engine harness): `proof_test.zig`, `streamed_test.zig`, `ablation_test.zig` and
their tapes, and the engine's served DSpark and pass-plan tests. The served behaviour is checked on the real pack:
plugin on against `--no-plugins` (the in-tree runner of the same mlx-serve), greedy text compared.

Refresh the copy: `scripts/sync-ds41.sh <mlx-serve checkout> <rev>`; `scripts/sync-ds41.sh --check <checkout> <rev>`
says whether a commit changes anything the copy reads.

## Measured

Not measured as an outside plugin yet. PR 1256 measured the in-tree runner on an M5 Ultra with 512 GiB, NVFP4 pack,
16K standard cell, greedy with DSpark: 98.80 tok/s decode, 5,551 tok/s prefill (p01); those numbers are the in-tree
runner's, with its pass planner and DSpark policy, not this plugin's.
