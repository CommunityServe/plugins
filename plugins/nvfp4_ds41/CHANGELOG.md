# nvfp4_ds41 changelog: DeepSeek-V4.1-Flash 1017 to 1214 HINT8

Date: 2026-12-20. Source: CommunityServe/plugins `main` at 53be3815, the merge of #136 (version 0.4.0). The baseline
is the plugin's first release, 0.1.0 at b3151759 (the merge of #62). "We" are the plugin's maintainers. Each figure
names who measured it and on which build. All runs used one machine model, a Mac Studio M5 Ultra with 512 GiB of
memory, through mlx-serve. The plugin needs an M5-class Mac of that size. The terms list at the end explains the
plugin's own words.

## Summary

The `nvfp4_ds41` plugin runs DeepSeek-V4.1-Flash inside mlx-serve. Version 0.1.0 served the 1017 model from NVIDIA's
NVFP4 checkpoint. The next table lists the changes merged since then. One of them, #135, adds Zero-MLX, a runtime
that runs the model without the MLX library. Zero-MLX is off by default and needs a build with `-Dquicksilver`.

The release stack is the 1214 HINT8-E4-N4 pack on Zero-MLX, measured on the #135 build with its default int8 steps. No
sweep or standard cell used 0.4.0 itself. The #135 build ran on a Quicksilver commit that is not recorded, and 0.4.0
pins 3ed6e516. For a 0.1.0 user, the standard cell is the closer comparison, because #62 measured 0.1.0 itself on the
same prompts. There, the release stack prefilled 8,235 tok/s against 0.1.0's 4,570 tok/s. Its TTFT fell from 3.86 s to
2.15 s, and its peak memory rose from 427.1 GB to 443.8 GB. Decode was level, at 100.9 against 102.2 tok/s, on different
text.

The release sweep compares against a 1017 control on in-tree mlx-serve. Its 16K prefill reads 21.8% higher than 0.1.0's
standard cell, on a different prompt, so the sweep's gains are smaller. Prefill was 46.2% faster at 16K prompt tokens
and 53.1% faster at 1M, but 12.4% slower at 1K. Decode was 7.4% higher at 16K, but on different text, so this does not
show a decode speed-up. All these gains mix a new model, a new weight format and a new runtime.

The HINT8-E4-N4 pack is lossy on either path, because its trunk and Engram tables are quantized. Zero-MLX adds six int8
steps by default. In 0.4.0, `NVFP4_DS41_PRECISION=lossless` turns those six off, but its output is still not lossless.
The bug fixes section lists 12 fixes to code from earlier releases, 6 of them in 0.4.0. On held-out text, the Zero-MLX
defaults measured a mean KL divergence of 0.019082 against the native layout, and the stock MLX path 0.017491. Both
ran on builds with unmerged changes.

This list says who should upgrade, and to what.

- Every user should take 0.4.0 for its fixes. The fixes for more than 16 streams and for the drafter apply to 1017
  packs too.
- For the prefill gain, serve the 1214 HINT8-E4-N4 pack on Zero-MLX, if its lossy output is acceptable to you.
- For reference output on 1214, serve the native layout on the stock MLX path with `NVFP4_DS41_HEAD8=0`. It costs
  prefill: #126 measured about 4,560 tok/s there, with `HEAD8` on, against the release stack's 8,235 tok/s. It peaked
  at about 325 GB, because it reads the Engram tables from the drive.

## Releases in this range

| Change | Merged (UTC) | `plugin.json` version | What it does |
|---|---|---|---|
| #62 | 2026-12-07 | 0.1.0 | Serves DeepSeek-V4.1-Flash-1017 from NVIDIA's NVFP4 checkpoint (the starting point) |
| #126 | 2026-12-15 | 0.2.0 | Serves DeepSeek's official 1214 checkpoint after a header-only conversion |
| #129 | 2026-12-16 | 0.3.0 | Serves the HINT8-E4-N4 pack of 1214 |
| #135 | 2026-12-20 12:43 | 0.3.0 (not changed) | Adds the Zero-MLX runtime and its kernels |
| #136 | 2026-12-20 19:48 | 0.4.0 | Fixes failures under many concurrent requests, pins Quicksilver, sets two Zero-MLX dependency variables, widens `PRECISION=lossless` |

<details><summary>Two build-only changes</summary>

| Change | Merged (UTC) | `plugin.json` version | What it does |
|---|---|---|---|
| #87 | 2026-12-10 | 0.1.0 | Build only: states the type of one integer in the drafter for Zig 0.17 |
| #120 | 2026-12-14 | 0.1.0 | Build only: builds every plugin with Zig 0.17.1 |

</details>

## Speed against the 1017 control

Every figure that we measured predates 0.4.0. No sweep measured 0.1.0. The control is 1017 NVFP4, with NVFP4 routed
experts, on in-tree mlx-serve 7343ce1e, swept on 2026-11-26. It is an in-tree build of an earlier commit of the runner
that 0.1.0 copied.

This control is not 0.1.0. At 16K it prefilled 5,566 tok/s, 21.8% more than 0.1.0's 4,570 tok/s on the standard
cell, and it peaked 33.7 GB higher. The workloads differ too: one 16K sweep prompt against three coding prompts of
about 17,600 tokens. 0.1.0 also ran the MXFP4 view, and the control ran NVFP4 experts. The sources do not say which
difference gives the faster prefill. So the sweep's gains are smaller than the gains over 0.1.0 on the standard cell.

Both stacks' figures come from the 1K-to-1M context sweep. Each value is the mean of two greedy runs, with DSpark on,
as served. The two models write different text. DSpark's decode speed depends on how many drafted tokens the model
accepts, so the decode figures compare different work. The Sources block says how the changes are rounded.

| Prompt tokens | 1017 prefill (tok/s) | Release stack prefill (tok/s) | Change | 1017 decode (tok/s) | Release stack decode (tok/s) | Change |
|---|---|---|---|---|---|---|
| 1K | 2,571 | 2,253 | −12.4% | 133.7 | 139.7 | +4.5% |
| 16K | 5,566 | 8,140 | +46.2% | 130.3 | 140.0 | +7.4% |
| 64K | 5,717 | 8,549 | +49.5% | 131.0 | 137.6 | +5.0% |
| 1M | 4,059 | 6,217 | +53.1% | 111.9 | 136.8 | +22.2% |

At 16K the time to first token (TTFT) fell from 2.96 s to 2.02 s. The server's peak memory fell from 460.8 GB to
442.9 GB (GB = 10^9 bytes). At 1M the TTFT fell from 254.6 s to 166.1 s, and the peak fell from 475.4 GB to 457.9 GB.

## Zero-MLX against the stock MLX path, and 0.1.0

The first two rows are the closest comparison: the same HINT8-E4-N4 pack and the same plugin build, with Zero-MLX off
(A) and on (B). The run used the standard cell on 2026-12-20, greedy, in the order A B B A A B. B also set the two
dependency variables and A did not. TurboNAX runs the int8 trunk on both paths, so part of B's gain can come from
`TNX_QUANT_FAST`. No sweep measured the stock MLX path. The last row is 0.1.0 on the 1017 pack, which #62 measured on
the same three prompts.

| Path | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Peak (GB) |
|---|---|---|---|---|
| Stock MLX path (A) | 6,375 | 96.6 | 2.77 | 445.7 |
| Zero-MLX (B) | 8,235 | 100.9 | 2.15 | 443.8 |
| 0.1.0 (#62's head 93625e98), 1017 pack in the MXFP4 view | 4,570 | 102.2 | 3.86 | 427.1 |

All three rows decoded different text, so 0.1.0's higher decode does not show that it is faster. #62 measured the
last row on 93625e98, a head before its merge. Later heads read within about 0.5% on the same text (Sources).

<details><summary>Why this decode is lower than the sweep's</summary>

The decode here is lower than the sweep's 16K decode because the prompts differ. On the sweep prompt, DSpark accepts
about 4.8 tokens per round. On these prompts it accepts about 2.8.

</details>

<details><summary>Multi-stream decode on the #135 build</summary>

Warm multi-stream decode on Zero-MLX, total tok/s over all streams: 97.0 at 1 stream, 121.9 at 2, 179.9 at 4, 225.4
at 8 and 291.6 at 16.

</details>

<details><summary>Many concurrent requests on 0.4.0, reported in #136</summary>

The #136 README reports a check of 0.4.0 under many concurrent requests. We did not run it. It used the HINT8-E4-N4
pack on an M5 Ultra with 512 GiB, with `--ctx-size 32768` and `--max-concurrent 64`. The Zero-MLX runs set only
`NVFP4_DS41_ZERO_MLX=1`. The stock MLX runs used 4e9c2769, an earlier commit of #136.

| Path | Workload | Completed | Errors | Total (tok/s) |
|---|---|---|---|---|
| Zero-MLX | 24 streams, greedy | 24 of 24 | 0 | 181.9 |
| Zero-MLX | 32 streams, greedy | 32 of 32 | 0 | 196.8 |
| Zero-MLX | 32 streams, card settings | 32 of 32 | 0 | 185.7 |
| Zero-MLX | 32 streams, 8 aborted by the client | 24 of 32 | 0 | 96.5 |
| Zero-MLX | 32 clients, 4 turns each, prefix cache on | 122 of 128, 6 aborted | 0 | 153.5 |
| Stock MLX | 24 streams, greedy | 24 of 24 | 0 | 120.3 |
| Stock MLX | 32 streams, card settings | 32 of 32 | 0 | 124.1 |

The README does not give the prompt or output lengths, so these totals do not compare with the multi-stream figures.

</details>

## Quality

The maintainers measured held-out KL divergence on 2026-12-20, on an M5 Ultra with 512 GiB. The text is the OPTQ
Wikitext-2 test text, which no calibration or selection used: 35 windows of 8,192 tokens, 286,685 positions, over the
full vocabulary. The reference is the native layout on the stock MLX path with `NVFP4_DS41_HEAD8=0`, at a perplexity
of 2.66415. Both rows ran the HINT8-E4-N4 pack on one build.

| Path | Mean KL divergence (95% interval) | Same top-1 | Perplexity ratio | Max KL divergence | 99th percentile |
|---|---|---|---|---|---|
| Zero-MLX defaults: only `NVFP4_DS41_ZERO_MLX=1`, all six int8 steps on | 0.019082 (0.0176 to 0.0205) | 95.677% | 1.002719 | 9.94 | 0.238 |
| Stock MLX path, same pack and build | 0.017491 (0.0161 to 0.0188) | 95.976% | 1.005014 | 10.24 | 0.223 |

On the same pack, the Zero-MLX defaults add about 0.0016 mean KL divergence over the stock path. They also add 0.3
points of top-1 disagreement, but they give a lower perplexity ratio. The two 95% intervals overlap.

These figures have two limits:

- The plugin was main at f86bc9d1, whose `nvfp4_ds41` files equal 0.4.0's, plus one unmerged change. The mlx-serve
  host had four unmerged commits that return per-row prompt logits. Neither change ships, so you cannot repeat this
  measurement with released builds.
- The harness marks both rows "not standard". The only reason is its reference check, which looks for a
  `[nvfp4_ds41] settings` line, but the plugin prints `[dsv41] settings`.

A fresh-process repeat of the reference gave the same output on 35 of 35 windows. No speed figure came from this
build.

No quality test in the sources ran on both 1017 and 1214.

<details><summary>Selection-text KL divergence, not comparable with the held-out figures</summary>

These figures use selection text, a different text from the held-out figures above, so they do not compare with them.
#129's method and build differ from the README's, so #129's row is not like-for-like with the others. Both report a
reference perplexity of 5.6466, so they probably use the same native-layout reference.

| Source | Setup and reference | Text | Mean KL divergence | Same top-1 | Perplexity ratio |
|---|---|---|---|---|---|
| #129 | Stock MLX path, bf16 LM head, no int8 attention, against the native layout with a bf16 head | 35 windows of 8,191 tokens | 0.011725 (95% interval 0.010955 to 0.012549) | 95.802% | 1.00165 |
| #136 README, preliminary | Zero-MLX with all six int8 steps, against the 1214 fp8 reference | 35 chunks of 8,192 tokens of the same text | 0.012714 ± 0.000084 | 95.30% | 1.0002 |
| #136 README, same method | Zero-MLX with flash attention and the indexer in bf16 | As above | 0.012261 ± 0.000094 | 95.39% | 1.0011 |
| #136 README, same method | Stock MLX path, the HINT8 trunk alone on the native fp8 tables | As above | 0.009535 ± 0.000070 | 96.06% | 1.0001 |

The #136 README does not name the build of its runs.

</details>

EvalPlus 0.3.1 on the release stack, greedy, gave these scores. We did not run EvalPlus on the 1017 control.

| HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---|---|
| 162 of 164 | 154 of 164 | 370 of 378 | 319 of 378 |

## What changes output

This table lists every step in 0.4.0 that can change the output of the HINT8-E4-N4 pack, and how to turn it off.
The first nine rows lose precision, so they are lossy. The last two are dependency settings that the plugin sets under
Zero-MLX.

| Step | On by default | How to turn it off |
|---|---|---|
| HINT8 trunk (`PF_INT8=5`) | Yes, on a pack with the `hint8_trunk` marker | `NVFP4_DS41_PF_INT8=0` or `NVFP4_DS41_PRECISION=lossless` |
| HINT4XL Engram tables | Yes, they are stored in the pack | No switch: serve a pack with the fp8 tables, such as the native layout |
| `NVFP4_DS41_HEAD8`, the 8-bit LM head | No, unless `NVFP4_DS41_PRECISION` is set to either value. Yes on other packs, also in 0.1.0. On Zero-MLX, `HINT8_HEAD` replaces it while that step is on | `NVFP4_DS41_HEAD8=0` |
| `NVFP4_DS41_HINT8_HEAD`, int8 LM head | Yes, on Zero-MLX | Its variable set to `0` |
| `NVFP4_DS41_PF_WOA_HINT8`, int8 attention output weights | Yes, on Zero-MLX with the HINT8 trunk | Its variable set to `0` |
| `NVFP4_DS41_PF_ENGRAM_HINT8`, int8 Engram projections | Yes, on Zero-MLX with the HINT8 trunk | Its variable set to `0` |
| `NVFP4_DS41_FLASH_I8`, int8 flash attention in prefill | Yes, on Zero-MLX | Its variable set to `0` |
| `NVFP4_DS41_PF_IDX_I8`, int8 indexer in prefill | Yes, on Zero-MLX | Its variable set to `0` |
| `NVFP4_DS41_PF_MOE_I8`, int8 routed-expert activations in prefill | Yes, on Zero-MLX with MXFP4 routed experts | Its variable set to `0` |
| Quicksilver math order `mlx` | Yes, on Zero-MLX. It matches MLX's sums; another order can round differently and change the text | `QUICKSILVER_MATH_ORDER=fast_lossless` |
| TurboNAX fast int8 quantize (`TNX_QUANT_FAST=1`) | Yes, on Zero-MLX. No run measured its effect on output | `TNX_QUANT_FAST=0` gives the standard kernel |

`NVFP4_DS41_PRECISION=lossless` or `NVFP4_DS41_EXACT=1` also turns off all six int8 steps. A dependency value that you
set wins.

Only a number turns an int8 step on, so `true` turns it off. "How each switch works" gives the values.

`PRECISION=lossless` turns off the six int8 steps and the HINT8 trunk, and it keeps Zero-MLX's batched decode. It also
turns on `HEAD8` and keeps the HINT4XL tables, so its output is not lossless. `EXACT` keeps the HINT8 trunk and the
bf16 head. It turns off Zero-MLX's batched decode, so multi-stream serving is slower. These three launch lines show
the choices:

- `NVFP4_DS41_ZERO_MLX=1 mlx-serve --model <pack> --serve` runs the release defaults.
- `NVFP4_DS41_ZERO_MLX=1 NVFP4_DS41_PRECISION=lossless mlx-serve --model <pack> --serve` runs `lossless`.
- `NVFP4_DS41_ZERO_MLX=1 NVFP4_DS41_PRECISION=lossless NVFP4_DS41_HEAD8=0 mlx-serve --model <pack> --serve` also keeps
  the bf16 head, as the README shows. Then the HINT4XL tables are the last lossy step in the table above.

For reference output, serve the native layout with Zero-MLX off and `NVFP4_DS41_HEAD8=0`. That is #129's reference.

<details><summary>Speed of the native layout</summary>

#126 measured 0.2.0 on the native layout on the standard cell at 4,562 tok/s prefill and 94.1 tok/s decode, with a
peak of 325.4 GB. The PR names no environment setting, so the run used 0.2.0's defaults, which turn `HEAD8` on for this
pack. No run measured the `HEAD8=0` setup.

</details>

"The two dependency variables in detail" gives the values of the last two rows.

<details><summary>The six int8 steps in detail</summary>

The last column shows what `PRECISION=lossless` did before 0.4.0.

| Variable | What it does | Applies to | `PRECISION=lossless` before 0.4.0 |
|---|---|---|---|
| `NVFP4_DS41_HINT8_HEAD` | Converts the bf16 LM head to int8 at load and frees the bf16 copy | Every pack on Zero-MLX | Left it on |
| `NVFP4_DS41_PF_WOA_HINT8` | Converts the attention output weights (`wo_a`) to int8 at load | Zero-MLX at `PF_INT8=5` | Turned it off, because it drops the HINT8 trunk |
| `NVFP4_DS41_PF_ENGRAM_HINT8` | Converts the Engram projection weights to int8 at load | Zero-MLX at `PF_INT8=5` | Turned it off, because it drops the HINT8 trunk |
| `NVFP4_DS41_FLASH_I8` | Int8 flash attention during prefill | Every pack on Zero-MLX | Turned it off |
| `NVFP4_DS41_PF_IDX_I8` | Int8 indexer during prefill | Every pack on Zero-MLX | Turned it off |
| `NVFP4_DS41_PF_MOE_I8` | Quantizes the routed-expert activations to int8 during prefill (`1`: gate and up, `2`: down, `3`: both) | Zero-MLX with MXFP4 routed experts | Left it on |

</details>

<details><summary>How each switch works</summary>

- `NVFP4_DS41_ZERO_MLX` accepts `1` or `true`. Zero-MLX also turns on with the alias `DS41_ZERO_MLX=1`. An explicit
  `NVFP4_DS41_ZERO_MLX=0` wins over the alias.
- `HINT8_HEAD`, `PF_WOA_HINT8`, `PF_ENGRAM_HINT8` and `PF_IDX_I8` turn on only with `1`. Any other value turns
  them off.
- `FLASH_I8` turns on with `1` or `2`. Any other value turns it off.
- `PF_MOE_I8` reads an integer as bits: bit 1 runs gate and up on int8, and bit 2 runs down. Its default is `3`, both.
  A value that is not an integer, such as `true`, turns it off.
- An int8 step that you turn on with its own variable stays on even with `PRECISION=lossless` or `EXACT`. It can run
  with Zero-MLX off too. `PF_WOA_HINT8` also needs `PF_INT8=5`, which `PRECISION=lossless` turns off unless you set it.
- `NVFP4_DS41_PRECISION` takes `lossless` or `lossy`. Any other value refuses the load, which logs
  `deepseek_v41: NVFP4_DS41_PRECISION is '<value>'; it takes lossless or lossy`.
- `NVFP4_DS41_PRECISION=lossless` turns off every int8 step that you did not set. Only the exact value `lossless` does
  this. The value `lossy`, or no value, leaves the steps on. `lossless` keeps batched decode and the DSpark decode
  attention kernel.
- Any value of `NVFP4_DS41_PRECISION` overrides the HINT8-E4-N4 pack's own choice of `PF_INT8=5` and its bf16 head.
  Both `lossless` and `lossy` turn on `HEAD8`. With `lossless`, the trunk runs without int8 (`PF_INT8=0`). The lever
  table classes `HEAD8` as a requantization whose KL divergence was within one standard error.
- `NVFP4_DS41_EXACT` with any value other than `0`, such as `1` or `solo`, turns off every int8 step that you did not
  set. Before 0.4.0, only the value `1` turned off `HINT8_HEAD`, `PF_WOA_HINT8`, `PF_ENGRAM_HINT8` and `PF_MOE_I8`.
- Such an `EXACT` value also turns off batched decode and the DSpark decode attention kernel. Before 0.4.0, only the
  value `1` turned these off.
- Such an `EXACT` value also runs each verify on the plain decode kernels, and it allows fewer drafts in some verify
  rounds.
- #135 first added the int8 flash attention and the int8 indexer as opt-in. A late commit in #135 (329ad801) made
  them default on, so the speed figures in the #135 description predate this change.

</details>

<details><summary>The two dependency variables in detail</summary>

- Quicksilver reads `QUICKSILVER_MATH_ORDER`: `mlx` sums in MLX's order, for parity with MLX, and `fast_lossless` or
  `fast` in Quicksilver's own fixed order, its default. Quicksilver's code describes both as repeatable, but they can
  round differently.
- TurboNAX reads `TNX_QUANT_FAST`: `1` or `true` selects its fast int8 quantize kernel, `2` a second variant, and any
  other value, such as `0`, the standard kernel. The fast kernel runs for prompts of 512 rows or more. No source says
  whether it changes the output.
- The plugin sets each variable only when it is unset or empty. It sets them in the server process the first time it
  finds Zero-MLX on, also under `PRECISION=lossless` or `EXACT`. It logs no line for this. A build without
  `-Dquicksilver` sets neither.

</details>

## Upgrade from 0.1.0

If you serve 0.1.0, these changes affect you before you start:

- The plugin now refuses a pack whose Engram tables it cannot read. The README names packs that 0.1.0's converter
  made from DeepSeek's own checkpoint. Convert any such pack again. A 1017 pack from NVIDIA's checkpoint keeps the
  table formats that 0.1.0 read.
- `NVFP4_DS41_PRECISION=lossy` now selects `PF_INT8=5` (HINT8-RF). In 0.1.0 it selected `PF_INT8=4`, the rotated int8
  GEMM from mlx-serve. On Zero-MLX, `PF_INT8=3` and `4` do nothing: the load runs without the int8 trunk and logs
  `inert`. Use 5 or 0.
- #135 edits kernels that the stock MLX path runs. No run compares that path's output before and after #135.

To upgrade:

1. Check out CommunityServe/plugins `main` at 53be3815 or later.
2. From the repository root, run `scripts/setup.sh`. It installs the pinned Zig and the kit, which the build and the
   trunk conversion use. 0.1.0 predates Zig 0.17.1, which #120 made the minimum.
3. Update mlx-serve to 26.12.3 or later. 0.1.0 required 26.11.3.
4. Choose the pack. The plugin still claims 1017 packs, with NVFP4 experts or the MXFP4 view, but no run in the
   sources since #62 served one. For 1214, convert DeepSeek's checkpoint into a HINT8-E4-N4 pack. The first block
   below gives the commands and the disk space.
5. Build and install the plugin. `scripts/install.sh nvfp4_ds41` builds without Quicksilver, and that build ignores
   `NVFP4_DS41_ZERO_MLX=1` with no error. For Zero-MLX, run these from `plugins/nvfp4_ds41`:
   - `../../.zig-toolchain/zig build -Doptimize=ReleaseFast -Dquicksilver=true`, which fetches Quicksilver 3ed6e516,
     the commit that `build.zig.zon` pins;
   - `mlx-serve plugin install zig-out/lib/libnvfp4_ds41.dylib`.
6. On a new install only, turn plugins on in the app's Settings > Server. Then restart the server.
7. Serve the HINT8-E4-N4 pack with one of the launch lines in "What changes output".
8. Check the server log. At load, expect `[plugin] nvfp4_ds41 serves deepseek_v41`. On Zero-MLX, also expect
   `Loaded N weights from M file(s) [Zero-MLX]`. Without it, the server did not run Zero-MLX, for example because the
   build has no Quicksilver. The second block below lists the other lines.

To return to 0.1.0, check out b3151759 and build it with that commit's `scripts/setup.sh` and `scripts/install.sh`.
Its `plugin.json` asks for mlx-serve 26.11.3 or later and lists only 1017 packs.

<details><summary>Convert the 1214 checkpoint: commands and disk</summary>

The plugin README gives the `hf download` command. The checkpoint is 85 files and 475 GiB, at revision
1589ebaad349c28fa53ee02584ff0b48c1728522. Run the converter from `plugins/nvfp4_ds41`. Keep all three packs and the
source on one APFS volume. The three steps need about 117 GB of new disk in all.

1. Convert the checkpoint: `python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR MX_DIR`. The README gives about 4 minutes
   and about 1 GB. MX_DIR is the native layout. Keep SRC_DIR, because each unchanged shard in MX_DIR is a symlink
   into it. Each rewritten shard is an APFS clone. On another volume, `--copy-across-volumes` writes full copies of
   hundreds of GB.
2. Convert the Engram tables: `python3 -I scripts/dsv41_nvfp4_pack.py MX_DIR E4_DIR --engram-hint4xl`. This step
   needs numpy. The two HINT4XL tables take 113,667,381,800 bytes, about 114 GB. With `--gpu=<TurboNAX tools/quantize>`,
   TurboNAX's Metal rounder rounds the rows. No source gives the time of this step.
3. Stop the server first, because this step loads the whole model on the GPU, and the repository's rules say never to
   load two large packs at once. Then write the HINT8 trunk into a new pack, with absolute paths only.
   `src/hint8_pack.zig` gives the two commands:
   - `../../.zig-toolchain/zig build gpu-test-build -Dmlx-lib=<MLX dir> -Dgpu-filter="dsv41 hint8 pack: write"`,
     where the MLX dir is the folder that holds the server's `libmlxc.dylib`;
   - `DSV41_HINT8_PACK=E4_DIR DSV41_HINT8_PACK_OUT=<new pack> zig-out/bin/gpu-test`.

   The new pack clones the source's files and adds a side shard of about 2.57 GB. No source gives the time of this
   step. `<new pack>` is the HINT8-E4-N4 pack that you serve.

A conversion whose check fails leaves no claim marker, so the plugin does not serve it: convert that pack again.
`-Dquicksilver=<Quicksilver checkout>` builds offline against a local checkout, and `false` or `0` builds without
Quicksilver.

</details>

<details><summary>Log lines to check</summary>

- At load, on a HINT8-E4-N4 pack: `[dsv41] settings: precision=lossy (the pack's hint8_trunk marker: PF_INT8=5)`.
  "lossy" there is expected.
- On Zero-MLX, these lines appear at load: `NVFP4_DS41_HINT8_HEAD=1: lm head converted`,
  `NVFP4_DS41_PF_WOA_HINT8=1: converted` and `NVFP4_DS41_PF_ENGRAM_HINT8=1: converted`.
- These lines appear when a prompt first runs those steps: `NVFP4_DS41_FLASH_I8=1 engaged`,
  `NVFP4_DS41_PF_IDX_I8=1 engaged`, `NVFP4_DS41_PF_MOE_I8 engaged for gate+up` and
  `NVFP4_DS41_PF_MOE_I8 engaged for down`.
- With `PRECISION=lossless`: `[dsv41] settings: precision=lossless` and `deepseek_v41: lm head requantized to 8-bit`,
  and none of the int8 lines.

</details>

<details><summary>If you serve main at a62cc40c (labelled 0.3.0)</summary>

- Settings shows version 0.4.0. `plugin.json`, `build.zig.zon` and `plugins.json` also say 0.4.0.
- You can remove `QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1` from your launch, because the plugin sets them.
- With `PRECISION=lossless` on Zero-MLX, the int8 LM head and `PF_MOE_I8` now turn off too, so the output changes.
- With `NVFP4_DS41_EXACT` at a value other than `0` or `1`, such as `solo`, four more int8 steps now turn off:
  `HINT8_HEAD`, `PF_WOA_HINT8`, `PF_ENGRAM_HINT8` and `PF_MOE_I8`. Batched decode also turns off.

</details>

<details><summary>New features by release</summary>

- 0.2.0 (#126): the converter reads DeepSeek's official checkpoint and keeps its two fp8 Engram tables as stored. The
  plugin claims the converted pack. A phase profiler, `MLX_SERVE_DIAG=dsv41-phase=<dir>`, records GPU time per forward
  phase. It is off by default.
- 0.3.0 (#129): the HINT8-E4-N4 pack. The trunk projections of 20 layers (the PR calls them CED encoder layers) use
  HINT8-RF int8 weights stored in the pack. The Engram tables use HINT4XL rows held in memory. The LM head is bf16 on
  the stock MLX path. A pack whose `config.json` carries the `hint8_trunk` marker serves this form with no environment
  variable.
- 0.3.0 (#129): the converter steps that make the pack, an `--engram-mxfp4` table mode, and an in-process KL
  divergence test (`DSV41_KLD`).
- 0.3.0 (#129): two load log lines. One names the parts the server loaded: trunk, head, tables, experts, fusions,
  attention, activations, DSpark stages and pass plan. The other names the marker's level.
- #135: Zero-MLX. It loads the weights natively and runs the served path with no MLX allocations or dispatches. It
  adds:
  - an int8-activation MoE prefill kernel and fused int8 quantize steps;
  - GPU Engram decode and a DSpark decode attention kernel;
  - batched decode on Zero-MLX for 2 to 16 streams, and one GPU sync per verify round (the stock path has batched up
    to 16 streams since 0.1.0);
  - the variables in "What changes output";
  - `NVFP4_DS41_POLICY_BASE` and `NVFP4_DS41_POLICY_ROW`, which override its draft-round cost prior.
- 0.4.0 (#136): the pinned Quicksilver build, the dependency defaults under Zero-MLX, and the wider
  `PRECISION=lossless`. The README gains a Zero-MLX section.

</details>

## Bug fixes

This section lists 12 fixes, each for code that shipped in an earlier release. To a 0.1.0 user, all 12 are new. The
table gives the 6 in #136 (0.4.0). The block below it gives the 6 from 0.2.0, 0.3.0 and #135. #135 changed no version,
so its code first ships under a version number in 0.4.0. #136 names four failure classes and a fix for each, and it
reports a symptom only for the first. Its classes map onto its six rows. They are batches of more than 16 streams (one
row), the drafter's state (three rows), the write-input tags and the router.

| Fix | Affects you if | Fixed in | Bug present since |
|---|---|---|---|
| The plugin refused every decode batch of more than 16 streams. #136 reports that those requests failed with `PluginForwardFailed` or `GenerationFailed`. The plugin now checks every slot first, then runs the batch in parts of at most 16 streams. | You served more than 16 requests at once. | #136 (4e9c2769) | 0.1.0 |
| The drafter kept a request's open verify after the engine released the request's slot. A later finish or clean-up could then act on another request's state. Each open verify now records its model, slot and state generation. Releasing the slot closes the verify, and a finish refuses a changed state. A finish that the drafter refuses now also closes the verify. Unloading a model drops its drafter entries. | You served concurrent requests, and a request ended or was aborted during a draft round. DSpark is on as served. | #136 (4e9c2769) | 0.1.0 |
| A draft queued behind the last verify stayed queued when its request's slot was released and when a batched decode step started. The plugin now drops it at both points. Each drop of a queued draft now also waits for its Engram work first. A batched step also frees the prompt's scratch buffers first. | You served concurrent requests. DSpark and its queued draft (`NVFP4_DS41_SPEC_SYNC`) are on by default. | #136 (4e9c2769) | 0.1.0 |
| A failed batched decode step left its tokens in each request's token history, which the Engram lookups read. The plugin now trims the history back to the request's state. | A batched decode step of yours failed. | #136 (4e9c2769) | 0.1.0 |
| When every router score of a row was NaN, two router kernels (`route.metal`, `pf_route_rows.metal`) could pick expert 2,147,483,647, which is past the expert table. No run recorded what followed. They and a third router kernel now clamp the pick to a valid expert. Finite scores give the same picks. | A row's router scores were all NaN. | #136 (4e9c2769) | 0.1.0 |
| Two kinds of Zero-MLX kernel write into one of their inputs, but their tags told Quicksilver that they write no input. Quicksilver's hazard tracking, which orders reads and writes of a buffer, reads these tags. The `hc_expand_norm` kernel and the derived attention kernels now name the input they write. | You ran Zero-MLX on `main` at a62cc40c (labelled 0.3.0). | #136 (4e9c2769) | #135 |

<details><summary>The 6 fixes from before 0.4.0</summary>

| Fix | Affects you if | Fixed in | Bug present since |
|---|---|---|---|
| The converter deleted the source checkpoint's shards when the destination was the source folder. It now stops by name when the destination is the source folder or inside it. | You converted into the source folder. | #126 (69c70283) | 0.1.0 |
| The converter wrote the claim marker before its check. A failed conversion left a pack that the plugin served. The converter now writes the marker last, after the check passes. | A conversion of yours failed its check. Convert that pack again. | #126 (96c165cf) | 0.1.0 |
| The converter's check of the MXFP4 view (`--experts-mxfp4`) failed when a non-expert shard sorted first. The cause was that `check()` reassigned its `nv` parameter. | You converted with `--experts-mxfp4`. The conversion failed its check, but the marker bug above left a pack that the plugin served. Convert that pack again. | #126 (8f918203) | 0.1.0 |
| The converter ignored flags it did not know. It now stops by name. | You passed a mistyped flag. | #126 (96c165cf) | 0.1.0 |
| On 0.2.0, the plugin did not claim a DeepSeek-format pack whose config named no Engram tables, so mlx-serve's in-tree runner served it. The plugin now refuses by name any pack whose Engram tables it cannot read. | You served such a pack on 0.2.0. Under 0.1.0 it failed to load. | #129 (7546ccf9) | 0.2.0 |
| The SwiGLU clamp could turn a NaN into the clamp limit, which hid the NaN. This was in the routed-expert activation kernels and in the HINT8 shared-expert activation. A bit-level check in the kernels now passes a NaN through. Finite inputs give the same output. | An expert activation of yours produced a NaN. | #135 (329ad801, 36c47c19, efa40e98) | 0.1.0 (routed experts), 0.3.0 (shared expert) |

</details>

## Known issues and open items

| For | Item | What it needs |
|---|---|---|
| Users | On 0.4.0 with Zero-MLX and `MLX_SERVE_DSV4_DSPARK=0`, the server reports ready with about 327 GB wired instead of 445 GB. Full GPU wiring happened only when DSpark's warm-up prompt touched the Engram tables and post-eval weights. With DSpark off, the first 16K prompt wired the remaining ~120 GB during prefill and dropped prefill from about 8,200 tok/s to 1,552–5,172 tok/s. | Register every weight buffer at creation in Quicksilver, wire all post-eval weights before ready regardless of spec settings, and pin the fixed Quicksilver commit. |
| Users | The held-out KL divergence ran on unmerged host and plugin changes, so users cannot repeat it on released builds. The harness's standard check looks for a log line name that the plugin does not print. | The host and plugin changes merged, and a harness check that reads `[dsv41] settings`. |
| Users | No run measured the speed or quality of `PRECISION=lossless` or `EXACT` on Zero-MLX. The #136 README has only a one-request smoke test of `PRECISION=lossless`. | A standard cell and a held-out KL divergence run of each. |
| Users | No sweep or standard cell ran on 0.4.0. The release figures come from the #135 build, on a Quicksilver tree whose commit is not recorded. 0.4.0 pins 3ed6e516. | A standard cell and a sweep of 0.4.0 on the pinned commit. |
| Users | At 1K tokens, the release stack's prefill is 12.4% slower than the 1017 control. | A profile of the short-prompt path. |

<details><summary>Smaller open items</summary>

| For | Item | What it needs |
|---|---|---|
| Users | No run since #62 measured the 1017 pack on this plugin, and no run measured the 1017 pack on Zero-MLX. | A standard cell of the 1017 pack on 0.4.0, with Zero-MLX off and on. |
| Users | In #129, a cold server's first request without warm-up and without a seed did not repeat its text. The warm, seeded path repeats exactly. The sources show no re-test under those conditions after #135. | A test of the cold first request on the current head. |
| Maintainers | #135 edits kernels that the stock MLX path runs, and no run compares that path's output before and after #135. | A greedy text comparison of the stock MLX path before and after #135. |
| Maintainers | The code describes the other Zero-MLX defaults, such as batched decode (`NVFP4_DS41_BATCH_*`), `NVFP4_DS41_DSPARK_ATTN` and `NVFP4_DS41_ENGRAM_GPU_DECODE`, as exact. We did not check that claim. `PRECISION=lossless` leaves them on. | A byte comparison of each default against its `=0` path. |
| Maintainers | #136 filed two Quicksilver issues about its write-input tags, quicksilver-ai/quicksilver issues 812 and 813. Both were open on 2026-12-20. | Fixes upstream, then a check that the plugin's tags still hold. |

</details>

<details><summary>Open items from #135 that 0.4.0 resolves</summary>

| Item after #135 | How 0.4.0 resolves it |
|---|---|
| `plugin.json` said 0.3.0 and `build.zig.zon` said 0.1.0. | `plugin.json`, `build.zig.zon`, `plugin.zig` and `plugins.json` say 0.4.0. |
| The README did not mention Zero-MLX. | The README has a Zero-MLX section: the build, the dependency defaults, the six int8 steps and `PRECISION=lossless`. |
| `build.zig` pinned no Quicksilver commit. | `build.zig.zon` pins Quicksilver 3ed6e516 with its hash, and `-Dquicksilver=true` fetches it. |
| Every release run set `QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1`, and the plugin did not. | The plugin sets both under Zero-MLX when they are unset or empty. |
| `PRECISION=lossless` did not turn off the int8 LM head. | It turns off all six int8 steps. |

</details>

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
- #136 added checks that back up the fixes above, and we do not count them as separate fixes. A decode batch that
  names one slot twice is refused. A batched draft refuses a last token past the vocabulary. `finishVerifyWith` and
  the Zero-MLX `finishVerifyGroup` skip a state that has no open verify.
- #136 moved the six int8 steps behind one function, `zeroMlxLossyDefaultsAllowed()` in `src/sdk_mlx_wrap.zig`. The
  plugin now ignores spaces around the values of `HINT8_HEAD`, `PF_WOA_HINT8`, `PF_ENGRAM_HINT8` and `PF_MOE_I8`, as
  it already did for `FLASH_I8` and `PF_IDX_I8`.
- #136 makes `-Dquicksilver` accept `true` or `1` (the pinned fetch), a directory, or `false` or `0` (no
  Quicksilver). It regenerated `plugins.json`. The #136 description reports that five build and test gates passed,
  three of them without Quicksilver and two with the pinned fetch.

</details>

## Terms

| Term | Meaning |
|---|---|
| 1017, 1214 | Two releases of DeepSeek-V4.1-Flash, named by the suffix of their Hugging Face repositories. |
| Lossy | The output can differ from the reference checkpoint's output. |
| Prefill, decode | Prefill reads the prompt. Decode writes the answer. Both are in tokens per second (tok/s). |
| TTFT | Time to first token: the time from the request to the first answer token. |
| LM head | The last layer, which turns the model's state into scores for every token. |
| KL divergence | A measure of how far one model's token scores are from a reference's. Lower is closer. |
| Same top-1 | The share of token positions where the model's highest-scored token is the reference's. |
| Perplexity ratio | The model's perplexity on the text divided by the reference's. 1 means equal. |
| Selection text, held-out text | Selection text is the text used to choose the quantization formats. Held-out text is text that was not used for that choice, so only it gives a fair quality result. |
| Pack | A converted checkpoint folder that mlx-serve loads. |
| Native layout | The converter's first output from DeepSeek's 1214 checkpoint (MX_DIR): DeepSeek's weights as stored, with the fp8 Engram tables. |
| Side shard | An extra weights file that the converter writes beside the checkpoint's shards, such as `model-mxfp8-scales.safetensors` or `hint8/trunk.safetensors`. |
| Header-only conversion | A conversion that keeps the checkpoint's weight bytes and rewrites only headers, configs and side files. |
| DeepSeek-format pack | A pack converted from DeepSeek's own checkpoint, not from NVIDIA's. |
| Routed experts | The mixture-of-experts weights that the router picks per token, as opposed to the shared expert. |
| MXFP4 view | A conversion of NVIDIA's NVFP4 routed experts into MLX's mxfp4 format at group 32 (`--experts-mxfp4`). |
| HINT8-E4-N4 pack | The 1214 form this release serves: HINT8-RF trunk, MXFP4 routed experts as DeepSeek ships them, HINT4XL Engram tables. |
| Release stack | The HINT8-E4-N4 pack on Zero-MLX, as measured for this release. |
| Release sweep | The 1K-to-1M prompt-length sweep that we ran on the release stack and on the 1017 control. |
| In-tree runner | The DeepSeek runner built into mlx-serve itself, not loaded as a plugin. |
| Claim | The plugin's decision to serve a pack. A pack it does not claim goes to mlx-serve's in-tree runner. |
| Trunk | The model's weights outside the routed experts: attention, shared expert and projections. |
| Engram tables | DeepSeek-V4.1's large n-gram lookup tables. In the native 1214 checkpoint they stay on the drive. |
| HINT8-RF, HINT4XL | Our int8 weight format for the trunk, and our compact row format for the Engram tables. |
| `PF_INT8` level | The plugin's int8 prefill setting. Level 5 is HINT8-RF; 0 is off. |
| `HEAD8` | The plugin's 8-bit requantization of the LM head. |
| Lever table | The plugin's list of its switches, their classes and defaults (`src/ds41/levers.zig`). |
| DSpark | The model's built-in speculative decoding: a draft proposes tokens and the model checks them in one round. |
| Drafter | The plugin's code that runs DSpark's draft and verify rounds (`src/drafter.zig`). |
| Verify | The step of a DSpark round in which the model checks the drafted tokens. |
| `NVFP4_DS41_EXACT` | An opt-in mode for greedy DSpark text that equals plain decode's text. It turns off Zero-MLX's batched decode. With `solo`, the scheduler also batches none of a request's decode. |
| Batched decode | One decode step that serves several streams at once. |
| Prefix cache | The server's store of earlier prompts' state, which a later request with the same start reuses. |
| SwiGLU | The activation function of the experts. |
| Slot, stream | A slot is the engine's place for one request's decode state. A stream is one request that decodes at the same time as others. |
| Standard cell | Our fixed speed test: three coding prompts of about 17,600 tokens, 1,024 tokens out. |
| Card settings | Sampled decoding with the sampling settings of the model card. |
| Zero-MLX | A runtime that runs the model without the MLX library, through the Quicksilver Metal runtime. |
| Stock MLX path | The same plugin with Zero-MLX off, running on MLX. |
| Quicksilver, TurboNAX, kit | Quicksilver is a Metal runtime. TurboNAX is our int8 kernel library. The kit is the mlx-serve code that plugins build against. |
| NAX | The matrix units of M5-class Apple GPUs. |

<details><summary>Sources</summary>

- The 1017 control's mlx-serve 7343ce1e is an in-tree build of an earlier commit of the runner that 0.1.0 copied.
- The release stack's builds: plugin head efa40e98, which has the same plugin files as a62cc40c, on mlx-serve
  7fbc9abe.
- #62's later heads, checked on the same cell with the same text as 93625e98, read 4,545 to 4,594 tok/s prefill and
  102.2 to 102.3 tok/s decode.
- Held-out KL divergence: measured by the maintainers on 2026-12-20 with the yaqa-base method (llm-test-infra
  e40af6f) on the OPTQ Wikitext-2 test text (sha256 696cca6b…), n_ctx 8,192. Plugin: CommunityServe/plugins main
  f86bc9d1 plus the `Caps.prompt_all_rows` declaration from commit 2c2607dc, built with `-Dquicksilver=true`
  (Quicksilver 3ed6e516). Host: mlx-serve main dc0c9b4a3 plus four unmerged commits. Reference perplexity 2.66415.
  Per-window standard errors: 0.000735 (Zero-MLX defaults) and 0.000689 (stock MLX path); the intervals are 1.96
  standard errors. Perplexities: 2.671394 and 2.677509. The load logs gave these compositions: "trunk exact level 0 |
  head bf16 | 0 HINT4XL" (reference), "HINT8-RF level 5 | head 8-bit | 2 HINT4XL" (Zero-MLX defaults, with the
  `[Zero-MLX]` line), and "HINT8-RF level 5 | head bf16 | 2 HINT4XL" (stock MLX path). The reference's fresh-process
  repeat (`kld_run.sh base-repeat`, 2026-12-21 01:46 UTC, record sha256 9063c947…) matched the base on 35 of 35
  windows.
- PR bodies and commits: CommunityServe/plugins #62, #87, #120, #126, #129, #135 and #136. #62 gives the 0.1.0
  standard cell (93625e98, plugin arm, greedy means). #129 gives its KL divergence and its selection text (sel-rp).
- The #136 README gives the preliminary Zero-MLX KL divergence (arm `04_both1`) and the many-request table. Its KL
  divergence used selection text `sel-rp`, 35 chunks of 8,192 tokens, the `yaqa-base` uint16 route, and the 1214 fp8
  reference with a perplexity of 5.6466. Its column "Same top-p" is the same measure as "Same top-1" here. #129 used
  `sel-rp` too, through the server, against the native layout with `HEAD8=0`.
- #126 gives 0.2.0's standard cell on the native layout (arm B, ca18667d). #62 compared 0.1.0 with the in-tree
  runner at b21e35d8f, a later commit than the control's 7343ce1e. The #136
  description gives many-request totals that differ from the README's by about 2.5% at most, and neither says why.
  This file uses the README's.
- Peak memory is the server's peak footprint from `/usr/bin/time`, in GB of 10^9 bytes. The #135 acceptance comment
  labels the same figures GiB.
- Each change in the sweep table comes from the unrounded means, so a change recomputed from the rounded values can
  differ by 0.1 point.
- The 1M peaks: 457.9 from the #135 acceptance comment, and 475.4 from the control's two 1M runs (475.4 and 475.3).
  The control's 1M means from the same runs are 4,059.4 tok/s prefill and 111.9 tok/s decode.
- The #135 acceptance comment gives the 1K and 16K release-stack decode as 139.6 and 139.9 tok/s. The sweep table
  here gives the sweep files' two-seed means, rounded half up. At 16K that mean is 139.95 tok/s.
- Code at 53be3815, under `plugins/nvfp4_ds41/`:
  - Zero-MLX defaults: `src/sdk_mlx_wrap.zig` (`zeroMlxEnabled`, `applyZeroMlxRuntimeDefaultsLocked`, `exactNonZero`,
    `zeroMlxLossyDefaultsAllowed`, the `[Zero-MLX]` load line), `src/ds41/deepseek_v41.zig` (`envZeroMlxDefault`,
    `envZeroMlxLossyDefault`, `head8Wanted`, `exactFrom`), `src/ds41/prompt/flash_attn.zig`,
    `src/ds41/prompt/idx_nax.zig`, `src/nax/gather/gather_i8_mxfp4.zig` (`mode`);
  - `PRECISION`, `HEAD8` and the pack's level: `src/ds41/levers.zig` (`chosen`, the `HEAD8` row),
    `src/ds41/prompt/pf_int8.zig` (`levelOf`, `head8Of`);
  - the #136 fixes: `src/ds41/plugin.zig` (`forwardBatched`, `releaseSlot`), `src/drafter.zig`,
    `src/ds41/deepseek_v41.zig` (`extendBatchedUnder`, `draftBatchedUnder`, `dropNext`), the kernels `route.metal`,
    `pf_route_rows.metal` and `dec_ffn_in_post.metal`, `src/ds41/prompt/hc_fuse.zig` and `attn_twins.zig`;
  - the build: `build.zig`, `build.zig.zon`, `plugin.zig`; the README's 1214 and Zero-MLX sections;
  - the conversion: `scripts/dsv41_nvfp4_pack.py` (docstring), `src/hint8_pack.zig`.
- The repository at 53be3815: `scripts/install.sh`, `scripts/build.sh` and `AGENTS.md` (rule 11).
- The #135 code at a62cc40c and earlier releases, for the "Bug present since" column and the "before 0.4.0" behaviour.
- `plugin.json` at b3151759, 47673960, 5feb856a, a62cc40c and 53be3815. Merge times from the merge commits.
- Dependency variables: Quicksilver 3ed6e516 `src/types.zig` (`MathOrder`, `getMathOrder`, `setMathOrder`) and
  `docs/ARCHITECTURE.md`, and TurboNAX 25b193e5 `src/root.zig` (`quantFastMode`).
- Quicksilver issues 812 and 813: their state on GitHub on 2026-12-20.
- Release runs: the efa40e98 acceptance summary on #135
  (https://github.com/CommunityServe/plugins/pull/135#issuecomment-7886905306): the 1K to 1M sweep, the standard
  cell, EvalPlus and the multi-stream runs. The 1017 control is the mlx-serve 7343ce1e final sweep, windows
  `ds41swNVL-on-{A,P2,B,C,D,E}`.

</details>
