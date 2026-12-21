# ds41_hint8

DeepSeek-V4.1-Flash with HINT8 TurboNAX and Quicksilver Metal 4 Zero-MLX as an outside model plugin for mlx-serve
(HINT8-E4-N4, DeepSeek's 1214 checkpoint, and NVIDIA's 1017 NVFP4 checkpoint, converted header-only). It runs the tuned
runner of mlx-serve pull request 1256 (its levers, HINT8-RF trunk, HINT4XL Engram tables, MXFP4 and NVFP4 expert
kernels, DSpark), copied into `src/ds41/` by `scripts/sync-ds41.sh` and built against the plugin kit. M5-class Macs
(NAX) with 512 GiB.

| Checkpoint | Revision | Routed experts | Engram tables | Measured as this plugin |
|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` (DeepSeek's own) | `1589ebaad349c28fa53ee02584ff0b48c1728522` | MXFP4 | fp8, 202.8 GB, read from the drive | yes, below |
| `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` (ModelOpt) | | NVFP4, or the MXFP4 view | fp4 (e2m1) | CommunityServe PR 62 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (DeepSeek's own) | | MXFP4 | fp8 | no: 1214's format, so it converts and is claimed the same way; not served here |

## DeepSeek-V4.1-Flash-1214

1. Download DeepSeek's checkpoint (85 files, 475 GiB; 48 safetensors shards) at the revision measured here:

       hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
         --local-dir ~/models/DeepSeek-V4.1-Flash-1214

2. Convert it on the Mac that serves it (header-only, about 4 minutes; DST is APFS clones of the shards and links to
   them, so it needs about 1 GB of new disk, and SRC must stay). DST must be on the same APFS volume as SRC (the
   converter refuses another volume by name; `--copy-across-volumes` accepts full copies of the rewritten shards,
   hundreds of GB), and outside SRC. From `plugins/ds41_hint8`:

       python3 -I scripts/dsv41_nvfp4_pack.py ~/models/DeepSeek-V4.1-Flash-1214 ~/models/DeepSeek-V4.1-Flash-1214-MX

   The converter checks its result and ends with `check:` lines and `model-mxfp8-scales.safetensors: in place (the
   check passed)`; a check that fails stops it with an error and leaves no `model-mxfp8-scales.safetensors`, so the
   plugin does not claim that DST. A pack whose Engram tables this build does not read (for example one converted by
   nvfp4_ds41 0.1.0 from DeepSeek's checkpoint) is refused when the server loads it; the log names the layer and why:
   convert it again. The trunk's
   fp8 linears gain MXFP8 row scales in a side shard (`model-mxfp8-scales.safetensors`, also the claim's marker), the
   routed experts are read as MLX mxfp4 as stored, and the two fp8 Engram tables keep DeepSeek's bytes and dtypes:
   `config.json` is written (DeepSeek's plus an `omlx_deepseek_v41.engram_tables` entry per table) so the runner reads
   them in place. It also writes DSpark's draft vocabulary, `draft-vocab.txt`.

3. Install the plugin, turn plugins on and serve the converted pack (from the repository root):

       scripts/install.sh ds41_hint8
       mlx-serve --model ~/models/DeepSeek-V4.1-Flash-1214-MX --serve --ctx-size 32768 --warmup-full

   with `~/.mlx-serve/plugins.json` holding `"enabled": true` ([docs/using-plugins.md](../../docs/using-plugins.md)); the
   measured runs below used these flags plus `--host 127.0.0.1 --port 11391`.
   The log says `[plugin] ds41_hint8 serves deepseek_v41 (40 layers)` and
   `deepseek_v41: weight path ssd (auto: the Engram tables are read from disk per lookup)`.

Memory: 1214's two fp8 Engram tables (384,006,168 and 384,016,682 rows of 256 fp8 codes and 8 scales: 202.8 GB) do not
fit in memory beside the rest of the pack (307.8 GB) on a 512 GiB Mac, so the load leaves them on the drive and reads
the rows each prompt and token use (`Engram tables (202.8 GB) read from disk per lookup`), and the weight path is ssd:
the resident-only fusions (`FUSE_MXFP8_QMM`, `FUSE_DOWN_SCALE`) stay off. The served process peaks at about 325 GB
(footprint) in the measured cell below.

## The NVIDIA NVFP4 pack

Convert NVIDIA's checkpoint the same way (header-only: the weight codes keep NVIDIA's bytes, side shards hold the
scales, and the converter checks the result):

    python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR DST_DIR                  # NVFP4 routed experts (default)
    python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR DST_DIR --experts-mxfp4  # the MXFP4 view of the same values

`--experts-mxfp4` is NVIDIA's only: DeepSeek's checkpoints ship MXFP4 experts already, and the converter refuses the
flag for them. Keep SRC_DIR: unchanged shards are symlinks to it.

## Which packs it claims

A marker claim (`config.zig`): `model_type` deepseek_v41, ModelOpt's `quantization_config` (NVIDIA's own names
`producer.name` modelopt beside `quant_method` fp8; `quant_method` modelopt also counts) or DeepSeek's own
(`quant_method` fp8, `scale_fmt` ue8m0, `expert_dtype` fp4, no `producer`), and the converter's side shard
`model-mxfp8-scales.safetensors`. mlx-serve hands a pack to an outside plugin
only when its claim ranks above every built-in's; the in-tree deepseek_v41 claims by `model_type`, so it keeps every
other V4.1 pack: NVIDIA's checkpoint as published, mlx-community's packs, sushi's STQ packs (`sushi_ds41`) and the EXL3
repacks (`turboexl3_ds41`). `/v1/models` shows `"plugin": "ds41_hint8"` for a pack it serves. Installed, the plugin is
the default for every pack it serves: mlx-serve hands a pack to the outside plugin whose claim ranks above the
built-ins', and a marker claim outranks the in-tree runner's type claim. The runner reads the converted layout only,
so NVIDIA's and DeepSeek's checkpoints as published stay with the in-tree runner until they are converted.

## Options

The runner's switches are this plugin's options, `DS41_HINT8_<NAME>` (mlx-serve's in-tree runner reads
`MLX_SERVE_DSV41_<NAME>`; the names never collide). Legacy `NVFP4_DS41_<NAME>` environment variables from earlier
releases remain supported as fallback aliases (`DS41_HINT8_<NAME>` takes precedence when both are set). The
manifest declares each option, so the app's plugin page lists them; a shell variable works the same.

- `DS41_HINT8_PRECISION`: `lossless` (default) or `lossy`. Lossy adds the LOSSY switches (PF_INT8=5, the f16
  attention core without NAX) and typical acceptance for sampled DSpark rounds (delta 0.3, eps 0.09): the plugin
  names the pair (`NativeDrafter.default_typical`) and the engine applies it where the request, the model's settings
  and the launch set no acceptance of their own; drafts copied from the context keep the exact rule.
- `DS41_HINT8_STACK_<PREFILL|ATTENTION|DECODE|SPEC|MEMORY>=0`: one stack's default-on switches take their `=0` path.
- A pack that stores level 5's HINT8-RF trunk (config.json's `hint8_trunk`, `hint8/trunk.safetensors`; written by the
  converter mode in `src/hint8_pack.zig`) serves level 5 and its bf16 LM head with no switch set; `DS41_HINT8_PF_INT8`,
  `DS41_HINT8_HEAD8` or `DS41_HINT8_PRECISION` set chooses instead. That trunk passed the KLD rule (at most 0.0010 more
  mean KLD than the f32-attention control, at the 95% bound). Its Engram tables are whatever its source pack holds (the
  converter clones them): from a `--engram-hint4xl` pack, HINT4XL tables, held where they fit. The HINT4XL tables do not
  pass that KLD rule; they are served as an accepted exception. The load logs one `ds41_hint8: composition:` line
  naming the trunk, head, Engram tables, routed experts and fusions it serves.
- Pack names: the native layout is the converter's output (fp8 trunk and n-gram tables, MXFP4 experts as shipped);
  FP8-E4-N4 is the native layout with `--engram-hint4xl` (HINT4XL n-gram tables); HINT8-E4-N4, the pack this plugin
  ships, is FP8-E4-N4 with the stored HINT8-RF trunk (`src/hint8_pack.zig`): HINT8 trunk, MXFP4 experts, HINT4XL
  n-gram tables, the bf16 head.
- Every switch, its class (EXACT, REORDER, TF32, DRAFT-ONLY, REQUANT, LOSSY), default and evidence:
  [src/ds41/LEVERS.md](src/ds41/LEVERS.md), rendered from `src/ds41/levers.zig` (a test holds the two together).

- `MLX_SERVE_DIAG=dsv41-phase=<dir>` (diag, off by default): GPU time per forward phase, a synchronize at each, per
  prompt chunk, plain step, DSpark round and batch, as rows and per-request summaries in `<dir>`; the bare token logs
  each request's summary. `src/phase_prof.zig` (ported from mlx-serve's `diag-dsv41-phase` branch) says what each
  phase holds. It slows the server; with it off no call site runs.

### Quicksilver Zero-MLX (`DS41_HINT8_ZERO_MLX=1`)

#### Build and runtime defaults

Build with `-Dquicksilver=true` to link Quicksilver Metal 4 (`build.zig.zon` pins `quicksilver-ai/quicksilver` commit
`3ed6e516dc8b7f76fd3b4bec83326b4524bce0cf`, tagged `pin/ds41-0.4.0`). Pass `-Dquicksilver=<local-dir>` to build
offline against a local checkout. Start the server with `DS41_HINT8_ZERO_MLX=1` to run compute, weight loading, and KV
caches on Metal 4 with zero `libmlx` compute calls (`src/sdk_mlx_wrap.zig` converts tensors at the host plugin boundary
only).

When `DS41_HINT8_ZERO_MLX=1` is active, `src/sdk_mlx_wrap.zig` sets `QUICKSILVER_MATH_ORDER=mlx` and
`TNX_QUANT_FAST=1` if those variables are unset or empty. Explicit non-empty user values always win. Setting only
`DS41_HINT8_ZERO_MLX=1` runs the measured release setup.

#### Lossy int8 defaults and `DS41_HINT8_PRECISION=lossless`

Unlike Stock MLX (`DS41_HINT8_ZERO_MLX=0`), Zero-MLX enables six lossy int8 paths by default:

1. `DS41_HINT8_HINT8_HEAD` quantizes the dense BF16 LM head to `I8-H256-B256F` plus a `Q2-G64` rerank draft head and releases the BF16 head.
2. `DS41_HINT8_PF_WOA_HINT8` converts wide-layer grouped `wo_a` MXFP8 weights to `I8-H256-RF` on HINT8 trunk packs.
3. `DS41_HINT8_PF_ENGRAM_HINT8` converts Engram `wkv` MXFP8 weights to `I8-H256-RF` on HINT8 trunk packs.
4. `DS41_HINT8_FLASH_I8` (`1` default, `2` two-scale nope+rope) runs INT8 NAX Flash Attention on wide prompt spans.
5. `DS41_HINT8_PF_IDX_I8` runs the INT8 NAX indexer scorer on wide prompt spans.
6. `DS41_HINT8_PF_MOE_I8` (`3` default: gate+up and down) quantizes routed MXFP4 MoE prefill activations to symmetric 256-block INT8.

Setting `DS41_HINT8_PRECISION=lossless` explicitly or any non-zero `DS41_HINT8_EXACT` (`1` or `solo`) disables all six
lossy int8 defaults via `zeroMlxLossyDefaultsAllowed()` in `src/sdk_mlx_wrap.zig`. Under
`DS41_HINT8_PRECISION=lossless`, Zero-MLX keeps its six lossless batched-decode and DSpark accelerators on
(`BATCH_ZERO_MLX`, `BATCH_ROPE`, `BATCH_COMP_IDX`, `BATCH_DSPARK_FUSED`, `DSPARK_ATTN`, `BATCH_MXFP8_NAX`) plus
`ENGRAM_GPU_DECODE`.

On a `HINT8-E4-N4` (`hint8_trunk`) pack, explicit `DS41_HINT8_PRECISION=lossless` also follows the upstream
`levers.zig` rule. It switches `PF_INT8=5` to `0` (native MXFP8) and enables `HEAD8=1` (8-bit affine LM head) unless
you also pass `DS41_HINT8_HEAD8=0`:

```sh
# Disable all six Zero-MLX lossy int8 paths (uses MXFP8 trunk and 8-bit HEAD8 on HINT8-E4-N4):
DS41_HINT8_ZERO_MLX=1 DS41_HINT8_PRECISION=lossless mlx-serve --model <pack> --serve

# Same, while keeping the pack's dense BF16 LM head:
DS41_HINT8_ZERO_MLX=1 DS41_HINT8_PRECISION=lossless DS41_HINT8_HEAD8=0 mlx-serve --model <pack> --serve
```

Individual switches can still be overridden with `0`, `1`, `2` (`DS41_HINT8_FLASH_I8`), or `0..3`
(`DS41_HINT8_PF_MOE_I8`).

#### High-concurrency behavior

`forwardBatched` in `src/ds41/plugin.zig` validates all token IDs, duplicate slots, ablation settings, live slot state,
and positions up front. It splits batches larger than 16 slots into chunks of at most 16 slots and concatenates the
logits. `src/drafter.zig` tracks drafter entries by `(model, slot, gen)` and clears them on `released` and `unloaded`.
In-place `_into` Metal kernels declare explicit `@qs_write_inputs` tags, and all three router kernels clamp
out-of-range sentinel indices to `[0, E)`.

#### Selection-text KLD (preliminary)

Measured on M5 Ultra 512 GB against the `DeepSeek-V4.1-Flash-1214` FP8 reference (`ppl_base = 5.6466`) on selection
text `sel-rp.txt` (sha256 `725d0a6e4ba957c7`, 35 full 8,192-token chunks = 286,685 positions) using the non-standard
`yaqa-base` uint16 route (2026-12-19 runs):

| Arm | Pack and active lossy int8 paths | Mean KLD | Same top-p | PPL ratio |
|---|---|---|---|---|
| Stock MLX `T-RF` | `1214-MX` with HINT8-RF trunk and native FP8 Engram tables (BF16 head, `wo_a`, flash, indexer) | `0.009535 ± 0.000070` | 96.06% | 1.0001 |
| Zero-MLX `00_ctrl` | `HINT8-E4-N4` (HINT4XL Engram) + `HINT8_HEAD`, `PF_WOA_HINT8`, `PF_ENGRAM_HINT8`, `PF_MOE_I8=3` (flash and indexer BF16) | `0.012261 ± 0.000094` | 95.39% | 1.0011 |
| Zero-MLX `04_both1` | `HINT8-E4-N4` (HINT4XL Engram) + all six Zero-MLX int8 defaults (`FLASH_I8=1`, `PF_IDX_I8=1`) | `0.012714 ± 0.000084` | 95.30% | 1.0002 |
| Zero-MLX `05_both2` | Same as `04_both1` with `DS41_HINT8_FLASH_I8=2` | `0.012558 ± 0.000093` | 95.37% | 1.0004 |

`T-RF` ran on `1214-MX` with native FP8 Engram tables, while the Zero-MLX rows ran on `HINT8-E4-N4` with HINT4XL
Engram tables. Therefore, the jump from `0.009535` to `0.012261` includes both HINT4XL Engram tables and the four
Zero-MLX int8 paths. A separate evaluation run is measuring official held-out `optq-wikitext2` KLD for `0.4.0` with
only `DS41_HINT8_ZERO_MLX=1` set and with `DS41_HINT8_PRECISION=lossless`.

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
  under `DS41_HINT8_EXACT=solo` the pack declares no batched decode and the drafter no group rounds, on every GPU
  (in-tree, only without NAX). With company a DSpark slot yields to plain decode, which still runs one request at a
  time; PR 1256 kept it drafting.
- **Tensor parallel and the two-Mac pair**: engine-private (`cluster/distributed.zig` drives the in-tree runner's
  worker protocol), not served; a converted pack runs on one Mac.
- **`PF_KEEP_WIDE`** is on by default (`DS41_HINT8_PF_KEEP_WIDE=0` turns it off), as in-tree. Its reserve needs the
  MLX patch `patches/mlx-metal-wide-reserve.patch` in mlx-serve's patch list; on an MLX without it the switch declines
  by name and the pass allocates as before. Armed at the first prompt pass, at the pinned pass width.
- **`DS41_HINT8_ENGRAM_RESIDENT=wired`** mlocks the held Engram tables' host pages. It is not GPU residency: mlx-serve's
  MLX keeps the tables' no-copy buffers in its wired residency set whatever this setting is, and the server's `[wired]`
  line reports the wired and tracked bytes.

## Build and test

From the repository root, on the kit the repository pins (`MLX_SERVE_REF`; `kit_note` in plugin.json). If
`scripts/setup.sh` says the kit release is not at that commit, point `MLX_SERVE_KIT` at a kit staged from it (AGENTS.md):

    scripts/setup.sh
    scripts/build.sh ds41_hint8
    scripts/check.sh ds41_hint8 --model <converted pack>
    scripts/install.sh ds41_hint8 --home ~/tmp/h

From `plugins/ds41_hint8`:

    ../../.zig-toolchain/zig build mlx-free-test                                     # the claim, the lever table, the converter
    ../../.zig-toolchain/zig build -Doptimize=ReleaseFast -Dquicksilver=true         # ReleaseFast with pinned quicksilver@3ed6e516
    ../../.zig-toolchain/zig build mlx-free-test -Dquicksilver=true                  # MLX-free tests with pinned quicksilver@3ed6e516
    ../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir holding libmlxc.dylib>    # every copied test, on Metal
    ../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir> -Dgpu-filter=<text>      # the tests whose names hold it
    ../../.zig-toolchain/zig build gpu-test -Dmlx-lib=<dir> -Dslow-tests             # the wide tests at 384 experts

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

**DeepSeek-V4.1-Flash-1214** (1214-MX, converted as above), M5 Ultra with 512 GB (Mac Studio, macOS 27.2.1, wired
limit 512,000 MB), mlx-serve 7fbc9abe (the kit this repository pins), nvfp4_ds41 0.2.0 with its defaults (lossless, the
ssd weight path), DSpark on as served, `--ctx-size 32768 --warmup-full`. The 16K standard cell: three coding prompts of about 17,600
tokens (p01, p14, p21), 1,024 tokens out each, greedy (temperature 0), seed 1234, A B B A A B on a fresh server per run,
fans at max and a 40 C cool gate before each run. A is this plugin's earlier build of the same runner (the 1214
baseline), B is 0.2.0 (ca18667d, before its final converter and claim fixes, which do not touch the runner); both
decode the same text on every prompt. Means are of the rows shown.

| Run | Arm | Prompt | Prefill tok/s | Decode tok/s | TTFT s | Wall s | DSpark acceptance | Tok/round | Peak GB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A | p01 | 4,580.4 | 94.90 | 3.86 | 14.65 | 0.82 | 2.61 | 325.4 |
| 2 | B | p01 | 4,582.7 | 94.90 | 3.86 | 14.65 | 0.82 | 2.61 | 325.4 |
| 3 | B | p14 | 4,576.0 | 95.20 | 3.85 | 14.62 | 0.69 | 2.56 | 325.4 |
| 4 | A | p14 | 4,578.3 | 95.10 | 3.85 | 14.62 | 0.69 | 2.56 | 325.5 |
| 5 | A | p21 | 4,538.8 | 92.00 | 3.88 | 15.01 | 0.81 | 2.42 | 325.4 |
| 6 | B | p21 | 4,527.1 | 92.10 | 3.89 | 15.02 | 0.81 | 2.42 | 325.4 |
| mean | A | | 4,565.8 | 94.00 | 3.86 | 14.76 | 0.77 | 2.53 | 325.4 |
| mean | B | | 4,561.9 | 94.07 | 3.87 | 14.76 | 0.77 | 2.53 | 325.4 |

Peak GB is the server process's peak footprint; the box's physical memory in use peaked at 368.4 GB. Not measured:
sampled decoding (the card settings), two or more concurrent requests, `DS41_HINT8_PRECISION=lossy`, contexts past
32K, and DeepSeek's own 1017 release.

**NVIDIA's DeepSeek-V4.1-Flash-1017-NVFP4** (MXFP4 view): measured as this plugin in CommunityServe PR 62 on the same
M5 Ultra, the same cell: prefill 4,570 tok/s, decode 102.2 tok/s, greedy (PR 62 lists every run).

### High-concurrency verification (0.4.0)

Measured on 2026-12-20 on an M5 Ultra 512 GB Mac Studio with `DeepSeek-V4.1-Flash-1214-HINT8-E4-N4`, `--ctx-size 32768
--max-concurrent 64`, `nvfp4_ds41 0.4.0` built with `-Dquicksilver=true` (pinned `quicksilver@3ed6e516`, dylib sha256
`aba639e5...`). The Zero-MLX run set only `DS41_HINT8_ZERO_MLX=1` with all other plugin and runtime variables unset.

Concurrent throughput (batched workloads):

| Mode | Workload | Completed | Errors | Aggregate tok/s | Peak footprint |
|---|---|---|---|---|---|
| `DS41_HINT8_ZERO_MLX=1` only | `B=24` greedy | 24/24 | 0 | 181.9 | 413.0 GB |
| `DS41_HINT8_ZERO_MLX=1` only | `B=32` greedy | 32/32 | 0 | 196.8 | 414.0 GB |
| `DS41_HINT8_ZERO_MLX=1` only | `B=32` card | 32/32 | 0 | 185.7 | 414.0 GB |
| `DS41_HINT8_ZERO_MLX=1` only | `chaos32` (8 client aborts) | 24/32 (8 aborts) | 0 | 96.5 | 415.0 GB |
| `DS41_HINT8_ZERO_MLX=1` only | 32-Bee 4-turn room (prefix cache on) | 122/128 (6 aborts) | 0 | 153.5 | 417.0 GB |
| `DS41_HINT8_ZERO_MLX=0` (commit `4e9c2769`) | `B=24` greedy | 24/24 | 0 | 120.3 | 409.0 GB |
| `DS41_HINT8_ZERO_MLX=0` (commit `4e9c2769`) | `B=32` card | 32/32 | 0 | 124.1 | 409.0 GB |

Single-request smoke and determinism checks (`p01`, 17,639 prompt tokens):

| Mode | Check | Completed | Errors | Wall time (s) | Output sha256 prefix |
|---|---|---|---|---|---|
| `DS41_HINT8_ZERO_MLX=1` only | `p01` cold / cached repeat (128 tok out) | 2/2 | 0 | 9.05 / 1.17 | `ecd80009a34c` (identical) |
| `DS41_HINT8_ZERO_MLX=1 DS41_HINT8_PRECISION=lossless` | `p01` smoke (64 tok out, all 6 int8 paths off) | 1/1 | 0 | 12.43 | `cf96c1962245` |

After the 32-Bee swarm, two back-to-back greedy decode runs on `DS41_HINT8_ZERO_MLX=1` repeated bit for bit
(`abc5afd759e9`). Run 1 and run 2 decoded at 96.0 and 90.1 tok/s with zero error or warning lines in the server logs.
The `DS41_HINT8_PRECISION=lossless` smoke log confirmed that none of the six lossy int8 defaults engaged.
