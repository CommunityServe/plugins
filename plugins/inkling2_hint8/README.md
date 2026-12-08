# inkling2_hint8

This README describes plugin version 0.2.0. The plugin is in development, and its benchmark table is not filled in
yet.

## Summary

`inkling2_hint8` is a CommunityServe model plugin for Thinking Machines' Inkling 2 Mini (`model_type` `inkling2_loop`).
It builds only against the public mlx-serve plugin kit and [TurboNAX](https://github.com/davidtai/turbonax). It runs the
model's looped forward with its own Metal kernels. On M5-class GPUs, five parts can run in int8 on the matrix units
(NAX). They are the trunk projections, the routed experts, the LM head, the DFlash2 drafter and prompt attention. The projection
paths use TurboNAX's `HINT8` formats: Hadamard-rotated int8 with f32 scales. Prompt attention uses its own int8 scheme
(`src/inkling2/relnax_q8.zig`). Each int8 path has its own setting. Several requests can share a step; the rows that serve them are off by default
(see "Concurrency").

The int8 paths are inexact: their output differs from the bf16 forward. With no setting, the plugin serves the `exact`
preset (every int8 path off). `INKLING2_HINT8_PRESET=int8` serves the int8 paths listed under "Presets".

## What it serves

| item | value |
|---|---|
| `model_type` | `inkling2_loop` packs whose `config.json` carries the HINT8 standard's `hint8-rf` marker (`hint8_quant`, `format` "hint8-rf") only. Release and MLX packs are not claimed: inkling2_fast and mlx-serve's built-in `inkling2` keep them, so the two plugins never claim one pack. `INKLING2_HINT8_CLAIM=all` claims every `inkling2_loop` pack (a test box's control on the release pack, never installed beside inkling2_fast). |
| packs | Inkling 2 Mini in mlx-lm's layout (`models/inkling2`), oMLX's oQ packs, or the release layout (`src/inkling2/engine.zig`) |
| inputs | text and images (`src/inkling2/vision.zig`, `src/inkling2/media.zig`) |
| drafters | the DFlash2 block drafter in the pack's `drafter/` folder (`dflash2.zig`), and the bundled `mtp.safetensors` drafter (`draft.zig`) |
| hardware | the int8 paths need an M5-class GPU with NAX. Each path checks for NAX and declines without it. |

The plugin does not claim `model_type` `inkling2`; mlx-serve's built-in engine keeps those packs.

A HINT8 pack serves the int8 preset. The lossless path for Inkling 2 Mini is the release pack on inkling2_fast or mlx-serve's built-in; this plugin's exact preset stays in the code as the control its tests and A/Bs run on the release pack (`CLAIM=all`).

## Serving

- **Several requests at once.** Serve with `--prefill-decode-share 0`. On a Mac with NAX, mlx-serve then prefills a
  prompt that arrives beside running decoders at its own chunk width, with no decode tick between its chunks, and
  admits a burst of prompts before it ticks decode. Those are the host's defaults under that flag; the plugin needs
  no setting for them. Without the flag the host keeps its stock interleaved schedule.
- **Warm-up.** On a kit with the warm-key hook (`ModelTable.warm_key`), the plugin returns a hash of the settings that
  choose its kernels or arithmetic paths (every order, lossy or nondeterministic row, and every exact lever; not the
  diagnostic, timing or scheduling rows), and 0 at the defaults. The host runs the load's warm requests again when
  the key changes. On an older kit the table has no such field and the host warms by its own rule.

## How it works

Inkling 2 Mini has 24 layers of weights and runs 48 layer visits per token: the middle 12 layers run three times. Each
pass keeps its own KV cache and conv windows. The stream between layers is depth attention over saved blocks, so the
plugin runs its own loop and does not use a kit base.

| file | role |
|---|---|
| `config.zig` | the MLX-free claim and parse, the `HINT8` switches (`Hint8Settings`), and the memory bill of the int8 copies |
| `plugin.zig` | the plugin root and the dylib table |
| `src/inkling2/engine.zig` | load, prefill, decode, speculative rounds, and the command-buffer and flush settings |
| `src/inkling2/layers.zig` | the layer forward as an op chain; the reference for the fused kernels |
| `src/inkling2/kernels.zig`, `kernels/*.metal` | the fused Metal kernels of a visit (prep, attention, router, experts, sums) |
| `src/inkling2/hint8_trunk.zig` | the `cached` int8 trunk: q, k, v and o on `I8-H256-RF` copies made at load |
| `src/inkling2/pf_int8.zig` | the PF_INT8 accelerator for prompt chunks (level 1: trunk; level 2: trunk and experts) |
| `src/inkling2/experts_i8.zig` | the int8 routed experts (`INKLING2_HINT8_MOE=pf2`) |
| `src/inkling2/relnax_q8.zig` | the int8 prompt attention (`INKLING2_HINT8_RELNAX_Q8`) |
| `src/inkling2/dflash2.zig`, `src/inkling2/draft.zig` | the DFlash2 and MTP block drafters |
| `src/inkling2/vision.zig`, `vision_kernels.zig`, `media.zig` | the image tower, its fused kernels, and image preparation |
| `src/inkling2/fit_key.zig` | the key of the recorded launch set (`INKLING2_HINT8_PIPELINES_AT_LOAD`) |
| `src/hint8.zig`, `src/hint8_types.zig` | `HINT8` weight and activation helpers over TurboNAX, and the mode enums |
| `src/inkling2/engine.zig` `writeHint8Pack` | the hint8-rf pack writer's plan: the tensors it converts (by the load's own conversions) and the source tensors each replaces; TurboNAX's writer (`turbonax.pack.writer`) writes the files, and TurboNAX's reader (`turbonax.pack.rf`) reads a pack's marker and tensors at load |
| `src/compat/` | helpers adapted from mlx-serve's SDK (loading, KV, sliding ring, rounds) |
| `src/gpu_tests.zig` | the GPU tests (`gpu-h8:`) |

### Row counts and kernels

With `INKLING2_HINT8_TRUNK=cached`, a trunk projection picks its kernel by its row count M:

| M | kernel | operands |
|---|---|---|
| 1 to `NARROW_MIN_M` - 1 (1 to 8 by default) | TurboNAX `gemvHint8` | rotated bf16 activation, int8 weight |
| `NARROW_MIN_M` to `NARROW_MAX_M` (9 to 32 by default; `NARROW_MAX_M=64` widens it) | TurboNAX `quantizeActSmallM` + `gemmI8Narrow` | int8 × int8 |
| past `NARROW_MAX_M` (33 and more by default) | the kit's W8A8 activation quantizer + TurboNAX `gemmI8` (the kit's W8A8 GEMM when TurboNAX refuses the call) | int8 × int8 |

`INKLING2_HINT8_NARROW_MIN_M=0` sends M 1 to 16 to `gemvHint8` and turns the narrow GEMM off.

## Settings

`src/settings.zig` is the one owner of every setting. It holds one table of every input: its name, kind, accepted
values, default and reader. Nothing else in the plugin reads the environment, argv or `settings_json`.

- **Presets.** `INKLING2_HINT8_PRESET=exact` (the default) turns every int8 path off. It has no precision-down step,
  and it is order-class against the builtin inkling2 at `e8470383`: 117 of the plugin's 144 kernels are its own
  sources (29 of them changed copies of the builtin's files), and their precision is not audited.
  `INKLING2_HINT8_PRESET=int8` serves `src/presets/int8.env` (see "Presets" below). Every other variable stays
  settable and overrides its preset value.
- **One channel, one order.** The host writes the plugin options into the environment, so options and variables are
  one channel. The order is: the defaults, the preset, then every `INKLING2_HINT8_*` variable.
- **One grammar per kind.** A bool is `0`, `1`, `on`, `off`, `true` or `false`. A choice is one of its names. A number
  is a decimal in its range or set, or a name the row gives it (`auto`). A path is `0`, `off`, `false`, `no` or an
  absolute path. Nothing is trimmed, clamped or defaulted.
- **Refused by name, at parse:** an `INKLING2_HINT8_*` name the table does not have; a name the plugin read before
  (renamed, see below); a value outside its row's set; a value that needs another (`settings.rules`), for example
  `DFLASH=cached` with `DFLASH_BITS` set. A preset value whose rule fails serves as inert, and the load line says why.
- **Checked at load.** The load compares what each component served (trunk, experts, head, drafter, vision, `TRUNK_Q8`,
  `MARKOV_Q8`, the expert scratch, the widened layers it built) with the settings. A value set in the environment that
  does not serve refuses the load and names the reason; so does a set lever whose static gate cannot hold on this load.
  The host's `"accel": false` turns every int8 copy off and says so.
- **One plan, every byte.** The parse reads each layer's expert-bank format from the pack's safetensors headers. The
  load plan (`src/inkling2/load_plan.zig`) lists what each layer builds (experts kept, widened or converted to int8,
  trunk packed or int8), the prompt-chunk scratch (its layers, row floors and lifetime), every copy, and the bytes of
  each. The bill is the shards plus that list plus the largest transient. The load builds the list, refuses a bank of
  another format, and refuses when it built more than the plan priced; a build after the load (the lazy head, the
  vision copies, the scratch) is checked against its item when it is built.
- **Per-call levers** (row thresholds, verify widths, sampled requests) declare their gate in the table. The dispatch
  site takes the lever's handle (`settings.take`), which evaluates the gate on the running forward's facts; the load
  line prints the gate. Each kernel launch records the rows it serves, and a site that cannot serve names its refusal.
  The unload line names, for each requested lever, whether it was never eligible, eligible and never served, served,
  or refused and why.
- **One load at a time.** A second concurrent load is refused by name, so the records, the expert scratch and the
  caches have one owner. `settings_json` keys (`accel`, `loopcd`) are per model; a wrong type or malformed JSON refuses.

- **Precision classes.** Every row has a class against the builtin inkling2 (`settings.classes`, each with a one-line
  reason): `lossy` (precision-down: int8 or 4-bit weights or activations, bf16 or f16 where the builtin keeps f32, a
  lower-bit drafter), `order` (the same precision in another kernel or schedule: f32 summation order may differ) or
  `exact` (no arithmetic change). A value that carries a class is marked `[lossy]` or `[order]`, and the line lists
  them all, then the claim against the builtin. The `exact` preset has no lossy value; its order-class kernels (the vec4 streams and prep, the SIMD prep
  norms, the NAX message gate, the folded prompt tail) are listed as `order`. `GATE_FP16` (the f16 attention output
  gate) is off in `exact` and on in `int8`.

The load prints one line: `[inkling2_hint8] settings preset=... digest=...: served: ... set: ... lossy: ... order:
...`, then the MLX variables it observed. The table in `src/settings.zig` lists every setting with its accepted values and help.

### Presets

What the `int8` preset serves, per component. Every row is `lossy` against the builtin; the load line lists each value
with its class.

| component | settings | what serves |
|---|---|---|
| trunk q, k, v, o | `TRUNK=cached`, `NORM_ROT=1`, `QKV_MULTI3=1`, `GEMV_NSG2=1` | `I8-H256-RF` weights made at load. Prompt chunks and calls of 9 rows or more take int8 activations (W8A8). Calls of 1 to 8 rows (decode) take rotated bf16 activations into TurboNAX `gemvHint8` (W8A16). |
| LM head | `LM_HEAD=cached` | `I8-H256-RF` weights; decode rows on `gemvHint8` (W8A16), wider calls W8A8. |
| routed experts | `MOE=pf2`, `WIDEN_NONCORE=7`, `MOE_SCRATCH_SCOPE=core`, `PRECONV=ready` | `I8-H256-RF` gate_up and `I8-H64-RF` down copies made at load for the non-core layers stored in 8 bits and for seven NVFP4 non-core layers. The loop core keeps NVFP4 and converts to an int8 scratch for prompt chunks. Prompt chunks take int8 activations (W8A8); the down's input is re-scaled to `I8-H64-RF` in half precision (`MOE_B64_V2=5`). Decode takes bf16 rotated activations on the int8 copies (W8A16) and NVFP4 elsewhere. |
| prompt attention | `RELNAX_Q8=31`, `PREP_Q8=2`, `RELNAX_GRID=7` | Q·K in int8 on prompt chunks of 256 rows or more (`src/inkling2/relnax_q8.zig`). |
| DFlash2 drafter | `DFLASH_BITS=4` | 4-bit affine projections. Drafts are proposals; the target verifies every token. |
| f32 steps in 16 bits | `BLK_BF16`, `GATE_IO_BF16`, `GATE_NAX_BF16`, `ROUTER_BF16`, `GATE_FP16` | bf16 or f16 where the builtin keeps f32. |

The remaining lines of `src/presets/int8.env` set scheduling and kernel choices of class `exact` or `order`. One of
them turns a path off: `MOE_FEW_FUSED_SUM=0`. The deterministic 8-lane down sum (`MOE_FEW_FUSED_SUM=1`, with
`MOE_FEW_OPT=42`) stays in the code as an opt-in. Its standard-cell A/B against the int8 preset changed the greedy text
and lowered greedy decode by 12.7% (220.95 to 192.84 tok/s), and an order-class value that does both is not part of a
preset.

### Renamed settings

The plugin's settings that used the host's names moved under `INKLING2_HINT8_`. The old name refuses the load and names
the new one.

| old name | new name |
|---|---|
| `MLX_SERVE_INKLING2_FUSED` | `INKLING2_HINT8_FUSED` |
| `MLX_SERVE_INKLING2_MARKOV_Q8` | `INKLING2_HINT8_MARKOV_Q8` |
| `MLX_SERVE_INKLING2_PF_INT8` | `INKLING2_HINT8_PF_INT8` (one name now) |
| `MLX_SERVE_INKLING2_PIPELINES_AT_LOAD` | `INKLING2_HINT8_PIPELINES_AT_LOAD` |
| `MLX_SERVE_INKLING2_PROMPT_TAIL` | `INKLING2_HINT8_PROMPT_TAIL` |
| `MLX_SERVE_INKLING2_TREE` | `INKLING2_HINT8_TREE` |
| `MLX_SERVE_INKLING2_TRUNK_Q8` | `INKLING2_HINT8_TRUNK_Q8` |
| `INKLING2_STEP_GROUP_SPLIT` | `INKLING2_HINT8_STEP_GROUP_SPLIT` |

### Removed values

Values with no path are refused: `TRUNK=otf|otf_rf`, `DFLASH=otf|otf_rf|pf1`, `LM_HEAD=pf1`, `VISION=pf1`,
`MOE_TILE=128`, `MOE_B64_V2=1|2`, `RELNAX_Q8` past 24 except 31, 54 and 62, and the switches with no reader (`TRUNK_MIN_M`,
`DFLASH_MIN_M`, `ATTN`, `STEP_RQ`, `RELCOMB_RQ`, `MOE_CONC_DOWN_1PASS` and the other removed switches, listed in
`settings.removed`).

### Kernel contract

- **One int8 quantizer.** Every kernel that writes an int8 row of the `HINT8` format includes TurboNAX's reference
  quantizer (`turbonax.RQ_HEADER`, `w8a8/rq.metal`) as an int8 tail of its row family, or names the GPU test that binds
  it to `turbonax.quantizeI8` bit for bit (`kernels.Int8Rows`). Bound by a test: the gated o-projection input (with
  and without the inline sigmoid; `I8-H256-RF`), the gate_up epilogue (`I8-H64-B64F`, on the SwiGLU rows a test
  build of the kernel also writes), the int8 attention's Q, K and V (`I8-H128-RF` and `I8-R0-RF`; K and V with a
  scale a block of keys, tested on rows whose scale is their block's) and the prep's int8 Q (`I8-R0-RF`). The three
  B64-to-RF rescales stay listed in `kernels.int8_exceptions`: a code times its block's scale over the row's, rounded
  again, can land one code from a fresh quantize. A launch with an int8 output on a kernel that declares none of these
  is refused by name. The load-time weight converters (the expert banks' NVFP4, MXFP8 and affine 8-bit weights, and
  the trunk's 8-bit weights, to their HINT8 formats) are TurboNAX's (`turbonax.hint8_convert`), so they have no
  descriptor here. TurboNAX's test `gpu-nax: hint8_convert: ...` holds their codes and scales, bit for bit, to the
  retrofit reference: the HINT8 standard's dequantize of the source row, then the formats' quantizer. This plugin's
  test `gpu-h8: hint8-rf pack: one real layer ...` runs the same check on a real layer.
- **No float atomics in exact or order rows.** A kernel that runs an atomic operation on an output declares
  `atomic_outputs` (and `atomic_int` when the outputs are integer counts); a kernel with float atomic outputs needs
  every owner row to be `nondeterministic`, which the build checks over every kernel's declaration. No preset serves a
  `nondeterministic` row (an MLX-free settings test), and the repeat tests hold the presets' logits bit for bit run to
  run. No check reads a kernel's source text.
- **State kept across forwards** lives in the load's slot store (`load_plan.SlotStore`), keyed by the slot and a
  sequence epoch that the engine moves on a decode or verify, a prompt at position 0 and a prefix adoption.

## Concurrency

Every row below is off by default, so no preset serves any of them; the standard concurrency A/B decides which join a
preset. An order-class row that wins the standard concurrency cell may join the exact preset, and so the int8 preset.
A lossy row whose numerics depend on how many requests share a step (`MOE_CONC_NAX`, `MOE_CONC_I8`, `DFLASH_BATCH`,
`STEP_GATE_NO_BOTH`) is the int8 preset's only: the settings refuse it in the exact preset, so the exact preset's
output never depends on load. "Slots" are the step's active requests. Rows gated to two slots or more cannot open for one request; the rest
are also off at one request by their row thresholds, and tests hold that.

| row | kind, values | class | what it serves | gate |
|---|---|---|---|---|
| `RELSPLIT_OPT` 5 and 6 | lever, 0, 1, 2, 5 or 6 | order | 5 and 6: the 8-lane reads at 5..8 lanes (GQA-packed or tuned) | NAX; each mode refuses by name a read its kernel cannot take, and 1 serves it (below 5 lanes, 5 and 6 are 1) |
| `SPLIT_KPS_SLIDE_CONC`, `SPLIT_KPS_GLOBAL_CONC` | lever, keys a split | order | keys a split on sliding / global layers in a launch of 4 lanes or more | 4 slots or more; NAX |
| `COMMIT_FUSE_CONC` | lever, bool | exact | the fused commit for 2..8 slots | 2..8 slots; `COMMIT_FUSE` taken |
| `MOE_CONC_NAX` | lever, bool | lossy | a concurrent step's experts by the narrow bf16 NAX MoE on the pack's experts, on layers `MOE_CONC_I8` does not take | step, 2..8 slots, rows over all slots >= `MOE_CONC_MIN_S`; int8 preset only |
| `MOE_CONC_I8` | lever, off/bm64/bm16/bm32/core16 | lossy | the same steps by the int8 RF GEMMs with int8 activations | as `MOE_CONC_NAX`; int8 preset only |
| `MOE_CONC_MIN_S` | load, 4..128 (48) | lossy | the fewest step rows, summed over slots, the concurrent MoE takes | read by the gates above |
| `MOE_NARROW_V2` | lever, 0..6 | order | the narrow NAX MoE's tile | `MOE_CONC_NAX` taken |
| `FEW_TAIL_INV` | lever, bool | exact | a concurrent verify's sum, conv and window in one launch over sorted pairs (read back through INV) | step, 2..8 slots, verify |
| `TOPK_ROUTE_SORT` | lever, bool | exact | top-k, pair sort and expert tiles in one launch | as `MOE_CONC_NAX` |
| `ROUTE_SORT_BLOCKS` | fixed, 0..64 | exact | the route sort's threadgroups for 1024 pairs or fewer | none (a test holds the bits) |
| `STEP_NORM_ROW` | lever, 0/32/48/64 | order | one threadgroup a row for the norm at a step of that many rows | step of 32 rows or more |
| `STEP_ROUTER_NAX` | lever, 0 or 16..128 | order | a step's router scores by TurboNAX's bf16 GEMM (`tune.router_small_m`) | step, 2 slots or more |
| `STEP_GATE_NO_BOTH` | lever, 0/32/48/64 | lossy | `GATE_NO_BOTH`'s bf16 gate at steps | step of 32 rows or more; the gate rows set; int8 preset only |
| `PREP_VERIFY_WIDE` | lever, bool | order | the strided verify prep at 17..128 step rows | `PREP_VERIFY_STRIDED` set |
| `TOPK_GROUP_V3_WIDE` | lever, bool | order | the v3 group top-k at a step of 17..64 rows, up to 512 picks | `TOPK_GROUP_V3` set |
| `PRE_DRAFT_CONC` | lever, bool | exact | the group pre-draft for 2..8 greedy slots | 2..8 greedy slots |
| `TREE_WIDTH_B4`, `TREE_WIDTH_B8` | knob, 0 or 4..16 | order | verify rows a lane of a greedy round of 3..4 / 5..8 lanes, within 64 rows a round | none (a knob) |
| `DFLASH_BATCH` | lever, bool | lossy | a draft of 2..8 lanes: the int8 drafter's GEMM configs by rows, keys a split by lanes, one rotary launch | 2..8 lanes; int8 preset only |
| `DFLASH_BATCH_NARROW_MIN_M` | plan, auto or 0..32 | lossy | the fewest rows a batched draft's narrow GEMM takes | read by the drafter's route |
| `DFLASH_TREE_SIMD`, `DFLASH_TOP16_FAST` | lever, bool | order | the draft tree by one SIMD group a lane (top-k <= 32); the top-k shard kernel with candidates in registers | a drafting round |
| `NARROW_MAX_M` | plan, 32 or 64 | lossy | the most rows an int8 projection routes to the narrow GEMM (64: rows 33..64 leave the W8A8 GEMM) | the plan's route |
| `NARROW_MULTI3` | lever, bool | exact | q, k and v in one narrow int8 GEMM | 9..64 rows; `TRUNK=cached` |
| `RELNAX_Q8` 54, 62 | lever | lossy | mode 22 with the interior-tile loops (62: with PAIR_K) | as `RELNAX_Q8` |
| `RELNAX_KCACHE` | plan, bool | exact | a global layer's int8 keys kept across one slot's prompt chunks, in the slot store (not dropped for a slot cancelled and continued at its old end position without an adoption: see "Open items") | `RELNAX_Q8`'s pre-quantized modes |
| `MOE_DOWN_MODE` | lever, auto or rf_* | exact | the int8 RF down's tile (int32 sums and one epilogue: a test holds every tile's bits) | int8 experts |
| `PREFILL_CONC_RF` | load, bool | lossy | prompt chunks of 1024 rows and more read the int8 expert scratch (not 2048) | `MOE=pf2` with a scratch scope |
| `PREFILL_EVAL_1024` | knob, 0..48 | order | the eval cadence of a prompt run of at most 1024 rows when `EVAL_EVERY` is auto (2 at most under the expert scratch) | none (a knob) |
| `SLIDE_SUB_CAP` | lever, up to 32768 | order | the sliding ring's sub-chunk cap, now up to 32768 | as before |

Not ported, each for its reason:

- `STEP_RQ` (the int8 trunk's rows written by the norm at step widths): it would move step rows from the narrow GEMM to
  the W8A8 GEMM and needs the norm's int8 tail at step widths; the earlier form fed separate twin kernels.
- `RELCOMB_RQ` (o's int8 rows from the split combine): its kernel carried its own rotation and quantizer; making it an
  int8 tail of the combine needs a row-family site of its own.
- `MOE_CONC_DOWN_1PASS`: it chose between this tree's RF down and a B64 down this tree does not have.
- The concurrent experts' int8 copy written by the step rows: the same codes as the W8A8 quantize `MOE_CONC_I8` runs.
- The plain attention path for sliding layers past the window start (`relsplit_nax_opt.metal`), and a rewritten body
  of `few_tail.metal`: both change one request's arithmetic, so the old code stays.

## Build and test

Build and test on a box with the pinned toolchain, not on a laptop. `scripts/setup.sh` fetches the pinned Zig and kit.

```sh
scripts/build.sh inkling2_hint8      # mlx-free-test, then a ReleaseFast dylib
```

`build.zig.zon` pins TurboNAX at `48f8e17` (its `pr/hint8-gemv-conc` PR head), which has the HINT8 decode and narrow kernels, the hint8-rf pack's reader
and writer, and the retrofit converters that this plugin calls. To build against a
local TurboNAX checkout instead:

```sh
cd plugins/inkling2_hint8
../../.zig-toolchain/zig build -Doptimize=ReleaseFast -Dturbonax=<turbonax checkout>
../../.zig-toolchain/zig build mlx-free-test -Dturbonax=<turbonax checkout>
../../.zig-toolchain/zig build gpu-test -Dturbonax=<turbonax checkout> -Dmlx-lib=<dir with libmlx.dylib and libmlxc.dylib>
```

| step | what it runs |
|---|---|
| `zig build` | the ReleaseFast dylib `zig-out/lib/libinkling2_hint8.dylib` |
| `zig build test` | `config.zig`'s MLX-free tests |
| `zig build mlx-free-test` | `test`, then the plugin-rooted tests whose names start with `mlx-free:` (the `test_step` of `plugin.json`) |
| `zig build mlx-free-test-build` | compiles the plugin-rooted MLX-free tests without running them |
| `zig build check` | analyses the dylib root and the GPU tests without emitting binaries |
| `zig build gpu-test -Dmlx-lib=<dir>` | the 129 GPU tests named `gpu-h8: ...` (84 in `src/gpu_tests.zig`, the rest beside the code they test); `-Dgpu-filter=<text>` runs a subset |
| `zig build gpu-test-build -Dmlx-lib=<dir>` | compiles the GPU tests without running them |
| `zig build pack-hint8 -Dmlx-lib=<dir>` | writes the hint8-rf pack of the release at `INKLING2_PACK` into the new folder `INKLING2_PACK_OUT` (`INKLING2_PACK_SOURCE` names the source in the marker) |

`-Dmlx-serve-kit=<dir>` builds against a staged kit instead of `../../.kit/kit`.

## Benchmarks

Not measured yet. This section will give the `exact` and `int8` presets' speeds, each with its machine and commit.

## Open items

| item | what closes it |
|---|---|
| No speed number is recorded for this version. | A measured table in "Benchmarks". |
| The concurrency rows have not served on a GPU in this tree; their bit tests and one-request identity tests have not run. | One gate run, then the standard concurrency A/B per row. |
| The 8-lane split reads (`RELSPLIT_OPT` 5 and 6) refuse a lane whose KV view is not evaluated, so they serve only where the host hands evaluated views. | The served line's refusals on a concurrency run. |
| The slot store drops a slot's kept keys on a decode or verify, a prompt at position 0 and a prefix adoption. A cancelled request whose slot continues at its old end position with no adoption would read a stale entry. | A host cancel event, or a check that the host never continues a cancelled slot that way. |
| The int8 binding tests (gated o-input, gate_up epilogue, the int8 attention's Q, K and V, the prep's Q) have not run on a GPU. | One gate run. |
| The hint8-rf pack tests (a fixture written by TurboNAX's writer and read back, and one real layer of each kind with TurboNAX's retrofit check) have not run on a GPU, and no pack has been written from the release. | A gate run with `INKLING2_PACK` set, then `zig build pack-hint8` and the N=1 cell (pack against the release at the int8 preset). |
| The three B64-to-RF rescales stay int8 exceptions (one code from a fresh quantize). | Declared lossy; no change planned. |

## License

MIT. See the repository's [LICENSE](../../LICENSE) and [NOTICE](NOTICE).
