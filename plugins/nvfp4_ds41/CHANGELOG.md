# nvfp4_ds41 changelog: DeepSeek-V4.1-Flash 1017 to 1214 HINT8

Date: 2026-12-20. Source: CommunityServe/plugins `main` at a62cc40c (the merge of #135), compared with the first
release of the plugin, 0.1.0 at b3151759 (the merge of #62). "We" are the plugin's maintainers. We measured
everything in this file on one machine model, a Mac Studio M5 Ultra with 512 GiB of memory, through mlx-serve. The
plugin needs an M5-class Mac of that size. The terms list at the end explains the plugin's own words.

## Summary

The `nvfp4_ds41` plugin runs DeepSeek-V4.1-Flash inside mlx-serve. Version 0.1.0 served the 1017 model from NVIDIA's
NVFP4 checkpoint. Five changes merged since then. Three of them add features: 0.2.0 reads DeepSeek's official 1214
checkpoint, 0.3.0 adds the HINT8-E4-N4 pack, with int8 trunk projections in 20 layers and compact Engram tables, and #135 adds Zero-MLX. Zero-MLX
is a runtime that runs the model without the MLX library. It is off by default and needs a build with `-Dquicksilver`.
Without that build, the plugin ignores the Zero-MLX variable and logs no error.

On the release sweep, the release stack (the HINT8-E4-N4 pack on Zero-MLX) prefills 46.2% faster than the 1017 control
(1017 NVFP4 on in-tree mlx-serve, not 0.1.0) at 16K prompt tokens and decodes 7.4% faster. The release
runs set two non-default dependency variables, described in "What changes output". At 1M tokens the gains are 53.1% and 22.2%. These gains mix a
new model, a new weight format and a new runtime, so they are not the gain from one change. Without Zero-MLX, the
plugin runs the stock MLX path. On the standard cell that path measured 6,375 tok/s prefill and 96.6 tok/s decode on
the same pack. No sweep measured it.

Zero-MLX changes the output: by default it uses int8 for the LM head and for parts of attention. Six bugs in code
from earlier releases are fixed. One of them is a converter defect that deleted the source checkpoint's shards. The
open items include the version number, the missing README section, an unrecorded Quicksilver commit and no quality
measurement of the Zero-MLX defaults.

## Releases in this range

| Change | Merged (UTC) | `plugin.json` version | What it does |
|---|---|---|---|
| #62 | 2026-12-07 | 0.1.0 | Serves DeepSeek-V4.1-Flash-1017 from NVIDIA's NVFP4 checkpoint (the starting point) |
| #87 | 2026-12-10 | 0.1.0 | Build only: states the type of one integer in the drafter for Zig 0.17 |
| #120 | 2026-12-14 | 0.1.0 | Build only: builds every plugin with Zig 0.17.1 |
| #126 | 2026-12-15 | 0.2.0 | Serves DeepSeek's official 1214 checkpoint after a header-only conversion |
| #129 | 2026-12-16 | 0.3.0 | Serves the HINT8-E4-N4 pack of 1214 |
| #135 | 2026-12-20 | 0.3.0 (not changed) | Adds the Zero-MLX runtime and its kernels |

## Speed against the 1017 control

No run measured the 0.1.0 plugin itself. The control is 1017 NVFP4 on mlx-serve 7343ce1e, swept on 2026-11-26. That
build is an in-tree build of an earlier commit of the runner that 0.1.0 copied. The release stack is the HINT8-E4-N4
pack on Zero-MLX: plugin head efa40e98, which has the same plugin files as a62cc40c, on mlx-serve 7fbc9abe.

Both lines come from the 1K-to-1M context sweep. Each value is the mean of two greedy runs (seeds 1234 and 4321).
DSpark speculative decoding was on, as served. The two models write different text, so the decode figures compare
different text.

| Prompt tokens | 1017 prefill (tok/s) | 1214 prefill (tok/s) | Change | 1017 decode (tok/s) | 1214 decode (tok/s) | Change |
|---|---|---|---|---|---|---|
| 1K | 2,571 | 2,253 | −12.4% | 133.7 | 139.7 | +4.5% |
| 16K | 5,566 | 8,140 | +46.2% | 130.3 | 140.0 | +7.4% |
| 64K | 5,717 | 8,549 | +49.5% | 131.0 | 137.6 | +5.0% |
| 1M | 4,059 | 6,217 | +53.1% | 111.9 | 136.8 | +22.2% |

At 16K the time to first token (TTFT) fell from 2.96 s to 2.02 s. The server's peak memory fell from 460.8 GB to
442.9 GB (GB = 10^9 bytes). At 1M the TTFT fell from 254.6 s to 166.1 s.

The release runs also set two non-default environment variables that the plugin's dependencies read. "What changes
output" explains them.

## Zero-MLX against the stock MLX path

This is the closest comparison: the same HINT8-E4-N4 pack and the same plugin build, with Zero-MLX off (A)
and on (B). The run used the standard cell on 2026-12-20: prompts p01, p14 and p21, about 17,600 tokens each, 1,024
tokens out, greedy, order A B B A A B. B also set the two dependency variables and A did not. TurboNAX also runs A's int8 trunk. Means of the three prompts:

| Path | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Peak (GB) |
|---|---|---|---|---|
| Stock MLX path (A) | 6,375 | 96.6 | 2.77 | 445.7 |
| Zero-MLX (B) | 8,235 | 100.9 | 2.15 | 443.8 |

The two paths wrote different text on every prompt, so the decode figures compare different text. The decode here is
lower than the sweep's 16K decode because the prompts differ. On the sweep prompt, DSpark accepts about 4.8 tokens per
round. On these prompts it accepts about 2.8.

Warm multi-stream decode on Zero-MLX, total tok/s over all streams: 97.0 at 1 stream, 121.9 at 2, 179.9 at 4, 225.4
at 8 and 291.6 at 16.

## Quality

The HINT8-E4-N4 pack is lossy against the native 1214 checkpoint. #129 measured it on the stock MLX path, with a bf16
LM head and no int8 attention. There, the mean KL divergence was 0.011725, the top-1 token matched on 95.802% of token positions,
and the perplexity ratio was 1.00165, over 35 windows of 8,191 tokens. These figures do not describe the Zero-MLX
defaults, which add more int8 steps (see the next section). No run measured the quality of the Zero-MLX defaults.

EvalPlus 0.3.1 on the release stack (greedy) scored 162 of 164 on HumanEval, 154 of 164 on HumanEval+, 370 of 378 on
MBPP and 319 of 378 on MBPP+. We did not run EvalPlus on the 1017 control.

## What changes output

To serve Zero-MLX without its int8 steps, leave the five variables below unset and set `NVFP4_DS41_EXACT=1`. The
HINT8-E4-N4 pack itself stays lossy. Decode can be slower at any stream count, and no run measured this setup. The rest
of this section gives the details.

Zero-MLX turns on with `NVFP4_DS41_ZERO_MLX=1` or `=true`, or with the alias `DS41_ZERO_MLX=1`. An explicit
`NVFP4_DS41_ZERO_MLX=0` wins over the alias. With Zero-MLX on, these lossy steps are on by default:

| Variable | What it does | Applies to |
|---|---|---|
| `NVFP4_DS41_HINT8_HEAD` | Converts the bf16 LM head to int8 at load and frees the bf16 copy | Every pack on Zero-MLX |
| `NVFP4_DS41_PF_WOA_HINT8` | Converts the attention output weights (`wo_a`) to int8 at load | Zero-MLX at `PF_INT8=5` |
| `NVFP4_DS41_PF_ENGRAM_HINT8` | Converts the Engram projection weights to int8 at load | Zero-MLX at `PF_INT8=5` |
| `NVFP4_DS41_FLASH_I8` | Int8 flash attention during prefill | Every pack on Zero-MLX |
| `NVFP4_DS41_PF_IDX_I8` | Int8 indexer during prefill | Every pack on Zero-MLX |

How to turn them off:

- Set one variable to `0` to turn that step off. Only the value `1` turns a step on (`FLASH_I8` also accepts `2`),
  so for these five variables `true` turns the step off.
- A step you set to `1` stays on even with `NVFP4_DS41_EXACT=1`, and it can run with Zero-MLX off too.
- `NVFP4_DS41_EXACT=1` turns off every step you did not set. For `HINT8_HEAD`, `PF_WOA_HINT8` and `PF_ENGRAM_HINT8`, only the value `1` works. Any other value except `0`, such as
  `solo`, still turns off `FLASH_I8` and `PF_IDX_I8`. It also
  turns off batched decode and the DSpark decode attention kernel. It also runs each draft check on the plain decode
  kernels and allows fewer drafts in some verify rounds. Multi-stream serving is slower.
- Do not use `NVFP4_DS41_PRECISION` to remove the Zero-MLX int8 steps on a HINT8-E4-N4 pack. Any value of it
  overrides the pack's own choice of `PF_INT8=5` and its bf16 head. `lossless` drops the HINT8 trunk, which also turns
  off the two `wo_a` and Engram steps, and it turns off the int8 attention. It does not stop the int8 LM head. To keep
  the trunk and turn off the int8 attention, set `NVFP4_DS41_FLASH_I8=0 NVFP4_DS41_PF_IDX_I8=0`.

#135 first added the int8 flash attention and the int8 indexer as opt-in. A late commit in #135 (329ad801) made them
default on, so the speed figures in the #135 description predate this change. The #135 commits describe the other
Zero-MLX defaults, such as batched decode (`NVFP4_DS41_BATCH_*`) and `NVFP4_DS41_DSPARK_ATTN`, as exact. We did not
check that claim.

Other output changes:

- The release runs set two variables that the plugin's dependencies read. Neither value is the default.
  `QUICKSILVER_MATH_ORDER=mlx` makes Quicksilver add numbers in MLX's order in place of its default `fast_lossless`
  order. Both orders give repeatable output, but they can round differently, so the text can differ.
  `TNX_QUANT_FAST=1` makes TurboNAX use its fast int8 quantize kernel for prompts of 512 rows or more.
- If you set `NVFP4_DS41_PRECISION=lossy`: since 0.3.0 it selects `PF_INT8=5` (HINT8-RF). Before, it selected
  `PF_INT8=4`, the rotated int8 GEMM from mlx-serve. On Zero-MLX, `PF_INT8=3` and `4` do nothing: the load runs without the int8 trunk and logs `inert`. Use 5 or 0.
- #135 also edits kernels that a build without `-Dquicksilver` runs:
  - the Engram kernel's vector path;
  - the top-k probe sizes;
  - the `wo_a` arrival counter;
  - the NaN guards in the bug fix table.

  The first #135 commit says these builds are unchanged. No run compares the stock MLX path's output before and after
  #135.

## Upgrade from 0.1.0

Steps 1 to 3 keep 1017 serving. Steps 4 to 8 move to the 1214 HINT8-E4-N4 pack. Step 8 applies to both.

1. Update mlx-serve to 26.12.3 or later. 0.1.0 required 26.11.3.
2. Build the plugin with Zig 0.17.1.
3. Use your 1017 NVFP4 pack unchanged. `plugin.json` still lists it. No run in this range measured it.
4. Convert DeepSeek's 1214 checkpoint: `python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR MX_DIR`. Each destination must
   be on the source's APFS volume, unless you pass `--copy-across-volumes`. Convert again any DeepSeek-format pack
   that an earlier converter made, because the plugin now refuses a pack whose Engram tables it cannot read.
5. Convert the Engram tables: `python3 -I scripts/dsv41_nvfp4_pack.py MX_DIR E4_DIR --engram-hint4xl`.
6. Write the HINT8 trunk into a new pack. This step loads the model on the GPU and takes absolute paths only.
   `src/hint8_pack.zig` gives the two commands: a
   `zig build gpu-test-build -Dmlx-lib=<MLX dir> -Dgpu-filter="dsv41 hint8 pack: write"`, then
   `DSV41_HINT8_PACK=E4_DIR DSV41_HINT8_PACK_OUT=<new pack> zig-out/bin/gpu-test`.
7. For Zero-MLX, build the plugin with `-Dquicksilver=<Quicksilver checkout>` and serve with
   `NVFP4_DS41_ZERO_MLX=1`. No Quicksilver commit is pinned (see the open items). Decide on the two dependency
   variables and on the lossy steps above.
8. Check the server log. At load, expect `[plugin] nvfp4_ds41 serves deepseek_v41` and the line
   `[dsv41] settings: precision=lossy (the pack's hint8_trunk marker: PF_INT8=5)`. "lossy" there is expected. On Zero-MLX, also expect `NVFP4_DS41_HINT8_HEAD=1: lm head converted` at load and
   `NVFP4_DS41_FLASH_I8=1 engaged` after the first request.

## New features

- 0.2.0 (#126): the converter reads DeepSeek's official checkpoint and keeps its two fp8 Engram tables as stored. The
  plugin claims the converted pack. A phase profiler, `MLX_SERVE_DIAG=dsv41-phase=<dir>`, records GPU time per
  forward phase. It is off by default.
- 0.3.0 (#129): the HINT8-E4-N4 pack. The trunk projections of the 20 CED encoder layers use HINT8-RF int8 weights
  stored in the pack. The Engram tables use HINT4XL rows held in memory. The LM head is bf16 on the stock MLX path. A
  pack whose `config.json` carries the `hint8_trunk` marker serves this form with no environment variable.
- 0.3.0 (#129): the converter steps that make the pack, an `--engram-mxfp4` table mode, and an in-process KL
  divergence test (`DSV41_KLD`).
- 0.3.0 (#129): two load log lines. One names the parts the server loaded: trunk, head, tables, experts, fusions,
  attention, activations, DSpark stages and pass plan. The other names the marker's level.
- #135: Zero-MLX. It loads the weights natively and runs the served path with no MLX allocations or dispatches. It
  adds:
  - an int8-activation MoE prefill kernel and fused int8 quantize steps;
  - GPU Engram decode and a DSpark decode attention kernel;
  - batched decode for 2 to 16 streams, and one GPU sync per draft verify round;
  - the variables in "What changes output";
  - `NVFP4_DS41_POLICY_BASE` and `NVFP4_DS41_POLICY_ROW`, which override its draft-round cost prior.

## Bug fixes

Each fix below is for code that shipped in an earlier release.

| Fix | Affects you if | In | Since |
|---|---|---|---|
| The converter deleted the source checkpoint's shards when the destination was the source folder. It now stops by name when the destination is the source folder or inside it. | You converted into the source folder. | #126 (69c70283) | 0.1.0 |
| The converter wrote the claim marker before its check. A failed conversion left a pack that the plugin served. The converter now writes the marker last, after the check passes. | A conversion of yours failed its check. | #126 (96c165cf) | 0.1.0 |
| The converter's check of the MXFP4 view (`--experts-mxfp4`) failed when a non-expert shard sorted first. The cause was that `check()` reassigned its `nv` parameter. | You converted with `--experts-mxfp4`. | #126 (8f918203) | 0.1.0 |
| The converter ignored flags it did not know. It now stops by name. | You passed a mistyped flag. | #126 (96c165cf) | 0.1.0 |
| On 0.2.0, the plugin did not claim a DeepSeek-format pack whose config named no Engram tables, so mlx-serve's in-tree runner served it. The plugin now refuses by name any pack whose Engram tables it cannot read. | You served such a pack on 0.2.0. Under 0.1.0 it failed to load. | #129 (7546ccf9) | 0.2.0 |
| The SwiGLU clamp could turn a NaN into the clamp limit, which hid the NaN. This was in the routed-expert activation kernels and in the HINT8 shared-expert activation. A bit-level check in the kernels now passes a NaN through. Finite inputs give the same output. | You cannot see this from outside. Upgrade to get the fix. | #135 (329ad801, 36c47c19, efa40e98) | 0.1.0 (routed experts), 0.3.0 (shared expert) |

## Known issues and open items

| For | Item | What it needs |
|---|---|---|
| Users | No run measured KL divergence or perplexity for the Zero-MLX defaults. Their output differs from the stock MLX path. | A KL divergence run of the served Zero-MLX defaults against the stock MLX path. |
| Users | Every release run set `QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1`. A user who sets only `NVFP4_DS41_ZERO_MLX=1` gets the dependency defaults, which no run measured. | Make the plugin select these values, or document them as part of the served setup. |
| Users | At 1K tokens, the release stack's prefill is 12.4% slower than the 1017 control. | A profile of the short-prompt path. |
| Users | In #129, a cold server's first request without warm-up and without a seed did not repeat its text. The warm, seeded path repeats exactly. The sources show no re-test after #135. | A test of the cold first request on the current head. |
| Maintainers | `plugin.json` still says 0.3.0 after #135, and `build.zig.zon` says 0.1.0. A user cannot tell a Zero-MLX build from 0.3.0 by its version. | A version bump, for example to 0.4.0, and a regenerated `plugins.json`. |
| Maintainers | The plugin README does not mention Zero-MLX, `-Dquicksilver` or the variables in "What changes output". | A README section on how to build and serve Zero-MLX, with its defaults. |
| Maintainers | `build.zig` pins no Quicksilver commit. The release runs used a Quicksilver 0.1.0 source tree whose commit is not recorded. | A pinned Quicksilver commit in the build and the README. |

PR #136 (open on 2026-12-20, 0.4.0) proposes fixes for the version, README and Quicksilver pin rows, makes the plugin
set `QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1` under Zero-MLX, and makes `PRECISION=lossless` turn off the
lossy Zero-MLX defaults. This file describes `main` at a62cc40c, before #136.

<details><summary>Developer and build changes</summary>

- #87 gave the draft round's token count in `drafter.zig` a stated `usize` type, because a `@min` with a constant
  bound returns a narrow integer on Zig 0.17. The PR states that behaviour is byte-identical.
- #126 made the converter's check of a DeepSeek-format pack stop by name when its config has Engram fields of the
  wrong type. It also made the claim refuse a DeepSeek-format pack without its table entry (34a6d3c2). Both fix code
  that #126 itself added. #129 then moved the second refusal to the served parse.
- #120 raised the minimum Zig version of every plugin to 0.17.1.
- #129 pinned TurboNAX at 25b193e5, made CI install numpy for the converter tests, and fixed `sync_ds41.py` so that
  the edits patch applies to a fresh copy and to an earlier sync.
- #129 moved the init guard test to `src/load.zig`, because the suite never compiled it in its old file.
- #135 fixed the `scripts/lint.sh` failure and 5 P0, 9 P1 and 5 P2 findings from two audits of its own new code
  before the merge. Commit efa40e98 lists them.

</details>

## Terms

| Term | Meaning |
|---|---|
| Lossy | The output can differ from the reference checkpoint's output. |
| Prefill, decode | Prefill reads the prompt. Decode writes the answer. Both are in tokens per second (tok/s). |
| TTFT | Time to first token: the time from the request to the first answer token. |
| LM head | The last layer, which turns the model's state into scores for every token. |
| KL divergence | A measure of how far one model's token scores are from a reference's. Lower is closer. |
| Pack | A converted checkpoint folder that mlx-serve loads. |
| DeepSeek-format pack | A pack converted from DeepSeek's own checkpoint, not from NVIDIA's. |
| HINT8-E4-N4 pack | The 1214 form this release serves: HINT8-RF trunk, MXFP4 routed experts as DeepSeek ships them, HINT4XL Engram tables. |
| Release stack | The HINT8-E4-N4 pack on Zero-MLX, as measured for this release. |
| Claim | The plugin's decision to serve a pack. A pack it does not claim goes to mlx-serve's in-tree runner. |
| Trunk | The model's weights outside the routed experts: attention, shared expert and projections. |
| CED encoder layers | The PR's name for the 20 layers whose trunk projections the HINT8-E4-N4 pack stores as int8. |
| Engram tables | DeepSeek-V4.1's large n-gram lookup tables. In the native 1214 checkpoint they stay on the drive. |
| HINT8-RF, HINT4XL | Our int8 weight format for the trunk, and our compact row format for the Engram tables. |
| `PF_INT8` level | The plugin's int8 prefill setting. Level 5 is HINT8-RF; 0 is off. |
| DSpark | The model's built-in speculative decoding: a draft proposes tokens and the model checks them in one round. |
| Standard cell | Our fixed speed test: three coding prompts of about 17,600 tokens, 1,024 tokens out. |
| Zero-MLX | A runtime that runs the model without the MLX library, through the Quicksilver Metal runtime. |
| Stock MLX path | The same plugin with Zero-MLX off, running on MLX. |
| Quicksilver, TurboNAX, kit | Quicksilver is a Metal runtime. TurboNAX is our int8 kernel library. The kit is the mlx-serve code that plugins build against. |
| NAX | The matrix units of M5-class Apple GPUs. |

<details><summary>Sources</summary>

- PR bodies and commits: CommunityServe/plugins #62, #87, #120, #126, #129 and #135.
- Code at a62cc40c, under `plugins/nvfp4_ds41/`:
  - Zero-MLX defaults: `src/ds41/deepseek_v41.zig` (`envZeroMlxDefault`), `src/ds41/prompt/flash_attn.zig`,
    `src/ds41/prompt/idx_nax.zig`;
  - `PRECISION` and the pack's level: `src/ds41/levers.zig` (`chosen`), `src/ds41/prompt/pf_int8.zig` (`levelOf`);
  - the HINT8 pack commands: `src/hint8_pack.zig`;
  - the Zero-MLX option: `plugin.zig`.
- `plugin.json` at b3151759, 47673960, 5feb856a and a62cc40c.
- Dependency variables: Quicksilver `docs/ARCHITECTURE.md` (math order) and TurboNAX 25b193e5 `src/root.zig`
  (`TNX_QUANT_FAST`).
- Release runs: the efa40e98 acceptance summary on #135
  (https://github.com/CommunityServe/plugins/pull/135#issuecomment-7886905306): the 1K to 1M sweep, the standard
  cell, EvalPlus and the multi-stream runs. The 1017 control is the mlx-serve 7343ce1e final sweep, windows
  `ds41swNVL-on-{A,P2,B,C,D,E}`.

</details>
