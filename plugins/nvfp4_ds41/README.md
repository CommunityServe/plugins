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

DeepSeek's own checkpoints (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `-1214`: fp8 trunk, MXFP4 routed experts, fp8
Engram tables) convert with the same command and no flag. Their Engram tables keep DeepSeek's fp8 bytes and dtypes,
and the converter writes `config.json` (the source's plus an `omlx_deepseek_v41.engram_tables` entry per table) so
the runner reads them in place.

## Which packs it claims

A marker claim (`config.zig`): `model_type` deepseek_v41, ModelOpt's `quantization_config` (NVIDIA's own names
`producer.name` modelopt beside `quant_method` fp8; `quant_method` modelopt also counts) or DeepSeek's own
(`quant_method` fp8, `scale_fmt` ue8m0, `expert_dtype` fp4, no `producer`), and the converter's side shard
`model-mxfp8-scales.safetensors`. mlx-serve hands a pack to an outside plugin
only when its claim ranks above every built-in's; the in-tree deepseek_v41 claims by `model_type`, so it keeps every
other V4.1 pack: NVIDIA's checkpoint as published, mlx-community's packs, sushi's STQ packs (`sushi_ds41`) and the EXL3
repacks (`turboexl3_ds41`). `/v1/models` shows `"plugin": "nvfp4_ds41"` for a pack it serves. Installed, the plugin is
the default for every pack it serves: mlx-serve hands a pack to the outside plugin whose claim ranks above the
built-ins', and a marker claim outranks the in-tree runner's type claim. The runner reads the converted layout only,
so NVIDIA's and DeepSeek's checkpoints as published stay with the in-tree runner until they are converted.

## Options

The runner's switches are this plugin's options, `NVFP4_DS41_<NAME>` (mlx-serve's in-tree runner reads
`MLX_SERVE_DSV41_<NAME>`; the names never collide). The manifest declares each one, so the app's plugin page lists
them; a shell variable works the same.

- `NVFP4_DS41_PRECISION`: `lossless` (default) or `lossy`. Lossy adds the LOSSY switches (PF_INT8=4, the f16
  attention core without NAX) and typical acceptance for sampled DSpark rounds (delta 0.3, eps 0.09): the plugin
  names the pair (`NativeDrafter.default_typical`) and the engine applies it where the request, the model's settings
  and the launch set no acceptance of their own; drafts copied from the context keep the exact rule.
- `NVFP4_DS41_STACK_<PREFILL|ATTENTION|DECODE|SPEC|MEMORY>=0`: one stack's default-on switches take their `=0` path.
- Every switch, its class (EXACT, REORDER, TF32, DRAFT-ONLY, REQUANT, LOSSY), default and evidence:
  [src/ds41/LEVERS.md](src/ds41/LEVERS.md), rendered from `src/ds41/levers.zig` (a test holds the two together).
- `MLX_SERVE_DIAG=dsv41-phase=<dir>` (diag, off by default): GPU time per forward phase, a synchronize at each, per
  prompt chunk, plain step, DSpark round and batch, as rows and per-request summaries in `<dir>`; the bare token logs
  each request's summary. `src/phase_prof.zig` (ported from mlx-serve's `diag-dsv41-phase` branch) says what each
  phase holds. It slows the server; with it off no call site runs.

## What differs from the in-tree runner of PR 1256

The model code is the same commit (`src/ds41/DS41_COMMIT`). PR 1256's engine drove it through private links; here
every part runs through the plugin ABI:

- **DSpark** runs behind the engine's served-drafter seam (`src/drafter.zig`, `abi.NativeDrafter`). The engine's round
  ladder picks plain, copy or drafted rounds and hands its copies of the context; greedy rounds keep the runner's
  exact argmax accept; sampled rounds are accepted by the engine (`DRAFT_SAMPLE` draws the drafts as in-tree).
  Several slots' rounds verify as one batch (`verify_group`, `finish_group`: one stage pass for every drafting slot,
  one `extendBatched` verify), as PR 1256's group rounds. Each slot's width is PR 1256's default round policy
  (`MLX_SERVE_DSPARK_POLICY2`, modeled: `src/policy2.zig`, copied by the sync script) over the confidence head, its
  backoff verifying `t1` alone; the `=0` arms of `MLX_SERVE_DSPARK_POLICY2` and `_MODELED` (the older confidence
  policy, the timed costs) are not served. A group prices each slot's width alone, not the group's rows together. A
  request's prompt ids join the draft vocabulary at its first solo round (`DRAFT_VOCAB_PROMPT`).
- **Prompt passes**: `PF_PASS_SIZE`'s near-equal memory-sized passes and `PF_PASS_CEIL`'s cap are this plugin's
  (`src/passes.zig`, `abi.PassHooks`): the engine asks for the widest pass at load and the cut per prompt, and bills
  each pass with this plugin's prompt bill.
- **`EXACT=solo`**: PR 1256's scheduler read the runner to decode each request alone. Here the plugin declares it:
  under `NVFP4_DS41_EXACT=solo` the pack declares no batched decode and the drafter no group rounds, on every GPU
  (in-tree, only without NAX). With company a DSpark slot yields to plain decode, which still runs one request at a
  time; PR 1256 kept it drafting.
- **Tensor parallel and the two-Mac pair**: engine-private (`cluster/distributed.zig` drives the in-tree runner's
  worker protocol), not served; a converted pack runs on one Mac.
- **`PF_KEEP_WIDE`** is on by default (`NVFP4_DS41_PF_KEEP_WIDE=0` turns it off), as in-tree. Its reserve needs the
  MLX patch `patches/mlx-metal-wide-reserve.patch` in mlx-serve's patch list; on an MLX without it the switch declines
  by name and the pass allocates as before. Armed at the first prompt pass, at the pinned pass width.
- **`NVFP4_DS41_ENGRAM_RESIDENT=wired`** mlocks the held Engram tables' host pages. It is not GPU residency: mlx-serve's
  MLX keeps the tables' no-copy buffers in its wired residency set whatever this setting is, and the server's `[wired]`
  line reports the wired and tracked bytes.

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
their tapes, and the engine's served DSpark tests. The pass-plan tests run against `src/passes.zig` (gpu-test: the
prompt bill reads the device). The served behaviour is checked on the real pack:
plugin on against `--no-plugins` (the in-tree runner of the same mlx-serve), greedy text compared.

Refresh the copy: `scripts/sync-ds41.sh <mlx-serve checkout> <rev>`; `scripts/sync-ds41.sh --check <checkout> <rev>`
says whether a commit changes anything the copy reads.

What the plugin carries beside the runner, because mlx-serve's main does not (NOTICE): the fp4 / fp8 decode its kernels
read (`src/fp/`, synced with the runner) and the NAX gathers and GEMMs only DeepSeek-V4.1 calls (`src/nax/`: the staged
and routed gathers with NVFP4's per-expert scales, the 32-column GEMM, the router's MLX-order GEMM; copied once, not
synced). Main's own NAX kernels it calls through the kit (`blocks.linear.verify_qmm_nax`, `blocks.dit.w8a8`).

## Measured

Not measured as an outside plugin yet. PR 1256 measured the in-tree runner on an M5 Ultra with 512 GiB, NVFP4 pack,
16K standard cell, greedy with DSpark: 98.80 tok/s decode, 5,551 tok/s prefill (p01); those numbers are the in-tree
runner's, not this plugin's.
