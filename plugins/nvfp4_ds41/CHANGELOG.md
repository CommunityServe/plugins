# nvfp4_ds41 changelog: DeepSeek-V4.1-Flash 1017 to 1214 HINT8

Date: 2026-12-20. Source: CommunityServe/plugins `main` at 53be3815 (the merge of #136, version 0.4.0), compared with
the first release of the plugin, 0.1.0 at b3151759 (the merge of #62). "We" are the plugin's maintainers. We measured
everything in this file on one machine model, a Mac Studio M5 Ultra with 512 GiB of memory, through mlx-serve. The
plugin needs an M5-class Mac of that size. The terms list at the end explains the plugin's own words.

## Summary

The `nvfp4_ds41` plugin runs DeepSeek-V4.1-Flash inside mlx-serve. Version 0.1.0 served the 1017 model from NVIDIA's
NVFP4 checkpoint. The next table lists the six changes merged since then. One of them, #135, adds Zero-MLX, a runtime
that runs the model without the MLX library. Zero-MLX is off by default and needs a build with `-Dquicksilver`.
Without that build, the plugin ignores the Zero-MLX variable and logs no error.

On the #135 build's release sweep, the release stack (the HINT8-E4-N4 pack on Zero-MLX) prefills 46.2% faster than the 1017 control
(1017 NVFP4 on in-tree mlx-serve, not 0.1.0) at 16K prompt tokens and decodes 7.4% faster. At 1M tokens the gains are 53.1% and 22.2%. These gains mix a
new model, a new weight format and a new runtime, so they are not the gain from one change.

Zero-MLX changes the output: by default it uses int8 for the LM head, for parts of attention, for the Engram
projections and for the routed-expert prefill activations. In 0.4.0, `NVFP4_DS41_PRECISION=lossless` turns off all six
of these int8 steps. The bug fix table lists 12 fixes to code from earlier releases, 6 of them in 0.4.0. The main open
item is quality: the KL divergence of the Zero-MLX defaults is not yet measured.

## Releases in this range

| Change | Merged (UTC) | `plugin.json` version | What it does |
|---|---|---|---|
| #62 | 2026-12-07 | 0.1.0 | Serves DeepSeek-V4.1-Flash-1017 from NVIDIA's NVFP4 checkpoint (the starting point) |
| #87 | 2026-12-10 | 0.1.0 | Build only: states the type of one integer in the drafter for Zig 0.17 |
| #120 | 2026-12-14 | 0.1.0 | Build only: builds every plugin with Zig 0.17.1 |
| #126 | 2026-12-15 | 0.2.0 | Serves DeepSeek's official 1214 checkpoint after a header-only conversion |
| #129 | 2026-12-16 | 0.3.0 | Serves the HINT8-E4-N4 pack of 1214 |
| #135 | 2026-12-20 | 0.3.0 (not changed) | Adds the Zero-MLX runtime and its kernels |
| #136 | 2026-12-20 | 0.4.0 | Fixes failures under many concurrent requests, pins Quicksilver, sets two Zero-MLX dependency variables, widens `PRECISION=lossless` |

## Speed against the 1017 control

Every figure that we measured in this file comes from the #135 build and predates 0.4.0.

No run measured the 0.1.0 plugin itself. The control is 1017 NVFP4 on mlx-serve 7343ce1e, swept on 2026-11-26. That
build is an in-tree build of an earlier commit of the runner that 0.1.0 copied. The release stack is the HINT8-E4-N4
pack on Zero-MLX: plugin head efa40e98, which has the same plugin files as a62cc40c, on mlx-serve 7fbc9abe.

Both lines come from the 1K-to-1M context sweep. Each value is the mean of two greedy runs (seeds 1234 and 4321).
DSpark speculative decoding was on, as served. The two models write different text, so the decode figures compare
different text. The release runs set two dependency variables by hand, which 0.4.0 now sets itself (see "What changes
output").

| Prompt tokens | 1017 prefill (tok/s) | 1214 prefill (tok/s) | Change | 1017 decode (tok/s) | 1214 decode (tok/s) | Change |
|---|---|---|---|---|---|---|
| 1K | 2,571 | 2,253 | −12.4% | 133.7 | 139.7 | +4.5% |
| 16K | 5,566 | 8,140 | +46.2% | 130.3 | 140.0 | +7.4% |
| 64K | 5,717 | 8,549 | +49.5% | 131.0 | 137.6 | +5.0% |
| 1M | 4,059 | 6,217 | +53.1% | 111.9 | 136.8 | +22.2% |

At 16K the time to first token (TTFT) fell from 2.96 s to 2.02 s. The server's peak memory fell from 460.8 GB to
442.9 GB (GB = 10^9 bytes). At 1M the TTFT fell from 254.6 s to 166.1 s.

## Zero-MLX against the stock MLX path

This is the closest comparison: the same HINT8-E4-N4 pack and the same plugin build, with Zero-MLX off (A)
and on (B). The run used the standard cell on 2026-12-20: prompts p01, p14 and p21, about 17,600 tokens each, 1,024
tokens out, greedy, order A B B A A B. B also set the two dependency variables and A did not. TurboNAX also runs A's int8 trunk. No sweep measured the stock MLX path. Means of the three prompts:

| Path | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Peak (GB) |
|---|---|---|---|---|
| Stock MLX path (A) | 6,375 | 96.6 | 2.77 | 445.7 |
| Zero-MLX (B) | 8,235 | 100.9 | 2.15 | 443.8 |

The two paths wrote different text on every prompt, so the decode figures compare different text.

<details><summary>Why this decode is lower than the sweep's, multi-stream decode, and many concurrent requests on 0.4.0 as reported in #136</summary>

The decode here is lower than the sweep's 16K decode because the prompts differ. On the sweep prompt, DSpark accepts
about 4.8 tokens per round. On these prompts it accepts about 2.8.

Warm multi-stream decode on Zero-MLX, total tok/s over all streams: 97.0 at 1 stream, 121.9 at 2, 179.9 at 4, 225.4
at 8 and 291.6 at 16.

The #136 README reports a check of 0.4.0 under many concurrent requests. We did not run it. It used the HINT8-E4-N4
pack on an M5 Ultra with 512 GB, with `--ctx-size 32768` and `--max-concurrent 64`. The Zero-MLX runs set only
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

The README does not give the prompt or output lengths, so these totals do not compare with the multi-stream figures
above. The #136 description gives totals that differ from the README's by about 2.5% at most, and neither says why.

</details>

## Quality

The HINT8-E4-N4 pack is lossy against the native 1214 checkpoint. #129 measured it on the stock MLX path, with a bf16
LM head and no int8 attention. There, the mean KL divergence was 0.011725, the top-1 token matched on 95.802% of token positions,
and the perplexity ratio was 1.00165, over 35 windows of 8,191 tokens. These figures do not describe the Zero-MLX
defaults, which add more int8 steps (see the next section).

The KL divergence of the Zero-MLX defaults on held-out text is not yet measured. The #136 README says that a run is
measuring it for 0.4.0, with only `NVFP4_DS41_ZERO_MLX=1` set and with `NVFP4_DS41_PRECISION=lossless`. The README
also gives a preliminary KL divergence on its selection text. That text is not held out, so we do not use it as a
quality result.

EvalPlus 0.3.1 on the release stack (greedy) scored 162 of 164 on HumanEval, 154 of 164 on HumanEval+, 370 of 378 on
MBPP and 319 of 378 on MBPP+. We did not run EvalPlus on the 1017 control.

## What changes output

In 0.4.0, `NVFP4_DS41_PRECISION=lossless` or `NVFP4_DS41_EXACT=1` serves Zero-MLX without its six int8 steps. Both
keep the pack's HINT4XL Engram tables, which are lossy, and `EXACT` also keeps the pack's HINT8 int8 trunk. No run
measured the quality of either setup. The only recorded run of either is a one-request smoke test of
`PRECISION=lossless` in the #136 README.

With Zero-MLX on, these six lossy steps are on by default. In 0.4.0, `PRECISION=lossless` and any value of
`NVFP4_DS41_EXACT` other than `0` each turn off all six. Set one variable to `0` to turn only that step off. The last
column shows what `PRECISION=lossless` did before 0.4.0.

| Variable | What it does | Applies to | `PRECISION=lossless` before 0.4.0 |
|---|---|---|---|
| `NVFP4_DS41_HINT8_HEAD` | Converts the bf16 LM head to int8 at load and frees the bf16 copy | Every pack on Zero-MLX | Left it on |
| `NVFP4_DS41_PF_WOA_HINT8` | Converts the attention output weights (`wo_a`) to int8 at load | Zero-MLX at `PF_INT8=5` | Turned it off, because it drops the HINT8 trunk |
| `NVFP4_DS41_PF_ENGRAM_HINT8` | Converts the Engram projection weights to int8 at load | Zero-MLX at `PF_INT8=5` | Turned it off, because it drops the HINT8 trunk |
| `NVFP4_DS41_FLASH_I8` | Int8 flash attention during prefill | Every pack on Zero-MLX | Turned it off |
| `NVFP4_DS41_PF_IDX_I8` | Int8 indexer during prefill | Every pack on Zero-MLX | Turned it off |
| `NVFP4_DS41_PF_MOE_I8` | Quantizes the routed-expert activations to int8 during prefill (`3`: gate, up and down) | Zero-MLX with MXFP4 routed experts | Left it on |

Under Zero-MLX, 0.4.0 also sets `QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1`, two variables that the plugin's
dependencies read. It sets each one only when it is unset or empty, so a value that you set wins. Neither value is the
dependency's default, and the math order can change the text.

<details><summary>How each switch works</summary>

- Zero-MLX turns on with `NVFP4_DS41_ZERO_MLX=1` or `=true`, or with the alias `DS41_ZERO_MLX=1`. An explicit
  `NVFP4_DS41_ZERO_MLX=0` wins over the alias.
- Only `1` turns a step on. `FLASH_I8` also accepts `2`, and `PF_MOE_I8` accepts `1` to `3`. So for these six
  variables, `true` turns the step off.
- A step that you turn on with its own variable stays on even with `PRECISION=lossless` or `EXACT`. It can run with
  Zero-MLX off too. `PF_WOA_HINT8` also needs `PF_INT8=5`, which `PRECISION=lossless` turns off unless you set it.
- `NVFP4_DS41_PRECISION=lossless` turns off every step you did not set. Only the exact value `lossless` does this;
  `lossy` or no value leaves the steps on. It keeps batched decode and the DSpark decode attention kernel.
- Any value of `NVFP4_DS41_PRECISION` overrides the HINT8-E4-N4 pack's own choice of `PF_INT8=5` and its bf16 head. With
  `lossless`, the trunk runs without int8 (`PF_INT8=0`), and `HEAD8` requantizes the LM head to 8 bits. The lever table
  classes `HEAD8` as a requantization whose KL divergence was within one standard error. Set `NVFP4_DS41_HEAD8=0` to
  keep the bf16 head.
- `NVFP4_DS41_EXACT` with any value other than `0`, such as `1` or `solo`, turns off every step you did not set. Before
  0.4.0, only the value `1` turned off `HINT8_HEAD`, `PF_WOA_HINT8`, `PF_ENGRAM_HINT8` and `PF_MOE_I8`. It also turns
  off batched decode and the DSpark decode attention kernel, which before 0.4.0 also needed the value `1`.
  Any such value also runs each draft check on the plain decode kernels and allows fewer drafts in some verify
  rounds. Multi-stream serving is slower.
- #135 first added the int8 flash attention and the int8 indexer as opt-in. A late commit in #135 (329ad801) made
  them default on, so the speed figures in the #135 description predate this change.
- The code describes the other Zero-MLX defaults, such as batched decode (`NVFP4_DS41_BATCH_*`),
  `NVFP4_DS41_DSPARK_ATTN` and `NVFP4_DS41_ENGRAM_GPU_DECODE`, as exact. We did not check that claim.
  `PRECISION=lossless` leaves them on.

</details>

<details><summary>Other output changes</summary>

- `QUICKSILVER_MATH_ORDER=mlx` makes Quicksilver add numbers in MLX's order in place of its default `fast_lossless`
  order. Both orders give repeatable output, but they can round differently, so the text can differ.
- `TNX_QUANT_FAST=1` makes TurboNAX use its fast int8 quantize kernel for prompts of 512 rows or more.
- The plugin sets these two variables in the server process the first time it finds Zero-MLX on, also under
  `PRECISION=lossless` or `EXACT`. It logs no line for this. A build without `-Dquicksilver` sets neither.
- If you set `NVFP4_DS41_PRECISION=lossy`: since 0.3.0 it selects `PF_INT8=5` (HINT8-RF). Before, it selected
  `PF_INT8=4`, the rotated int8 GEMM from mlx-serve. On Zero-MLX, `PF_INT8=3` and `4` do nothing: the load runs without the int8 trunk and logs `inert`. Use 5 or 0.
- #135 also edits kernels that a build without `-Dquicksilver` runs:
  - the Engram kernel's vector path;
  - the top-k probe sizes;
  - the `wo_a` arrival counter;
  - the NaN guards in the bug fix table.

  The first #135 commit says these builds are unchanged. No run compares the stock MLX path's output before and after
  #135.

</details>

## Upgrade from 0.1.0

1. Update mlx-serve to 26.12.3 or later. 0.1.0 required 26.11.3.
2. Build the plugin with Zig 0.17.1. For Zero-MLX, add `-Dquicksilver=true`, which fetches Quicksilver 3ed6e516, the
   commit that `build.zig.zon` pins.
3. To keep 1017 serving, use your 1017 NVFP4 pack unchanged. `plugin.json` still lists it. No run in this range
   measured it.
4. To move to 1214, convert DeepSeek's checkpoint into a HINT8-E4-N4 pack. The first block below gives the commands.
5. For Zero-MLX, serve with `NVFP4_DS41_ZERO_MLX=1`, and decide on the lossy steps in "What changes output".
6. Check the server log. At load, expect `[plugin] nvfp4_ds41 serves deepseek_v41`. The second block below lists the
   other lines.

<details><summary>Convert the 1214 checkpoint, and other build options</summary>

1. Convert DeepSeek's 1214 checkpoint: `python3 -I scripts/dsv41_nvfp4_pack.py SRC_DIR MX_DIR`. Each destination must
   be on the source's APFS volume, unless you pass `--copy-across-volumes`. Convert again any DeepSeek-format pack
   that an earlier converter made, because the plugin now refuses a pack whose Engram tables it cannot read.
2. Convert the Engram tables: `python3 -I scripts/dsv41_nvfp4_pack.py MX_DIR E4_DIR --engram-hint4xl`.
3. Write the HINT8 trunk into a new pack. This step loads the model on the GPU and takes absolute paths only.
   `src/hint8_pack.zig` gives the two commands: a
   `zig build gpu-test-build -Dmlx-lib=<MLX dir> -Dgpu-filter="dsv41 hint8 pack: write"`, then
   `DSV41_HINT8_PACK=E4_DIR DSV41_HINT8_PACK_OUT=<new pack> zig-out/bin/gpu-test`.

`-Dquicksilver=<Quicksilver checkout>` builds offline against a local checkout, and `false` or `0` builds without
Quicksilver.

</details>

<details><summary>Log lines to check</summary>

- At load, on a HINT8-E4-N4 pack: `[dsv41] settings: precision=lossy (the pack's hint8_trunk marker: PF_INT8=5)`.
  "lossy" there is expected.
- On Zero-MLX, `NVFP4_DS41_HINT8_HEAD=1: lm head converted` at load, and `NVFP4_DS41_FLASH_I8=1 engaged` after the
  first request. `NVFP4_DS41_PF_IDX_I8=1 engaged` and `NVFP4_DS41_PF_MOE_I8 engaged for gate+up` appear when a prompt
  first runs those steps.
- With `PRECISION=lossless`: `[dsv41] settings: precision=lossless` and `deepseek_v41: lm head requantized to 8-bit`,
  and none of the int8 lines.

</details>

<details><summary>If you already serve the #135 build</summary>

- Settings shows version 0.4.0. `plugin.json`, `build.zig.zon` and `plugins.json` also say 0.4.0.
- You can remove `QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1` from your launch, because the plugin sets them.
- With `PRECISION=lossless` on Zero-MLX, the int8 LM head and `PF_MOE_I8` now turn off too, so the output changes.
- With `NVFP4_DS41_EXACT` at a value other than `0` or `1`, such as `solo`, all six int8 steps and batched decode now
  turn off.

</details>

## New features

- 0.2.0 (#126): the converter reads DeepSeek's official checkpoint and keeps its two fp8 Engram tables as stored. The
  plugin claims the converted pack.
- 0.3.0 (#129): the HINT8-E4-N4 pack. The trunk projections of the 20 CED encoder layers use HINT8-RF int8 weights
  stored in the pack. The Engram tables use HINT4XL rows held in memory. The LM head is bf16 on the stock MLX path.
- #135: Zero-MLX. It loads the weights natively and runs the served path with no MLX allocations or dispatches.
- 0.4.0 (#136): the pinned Quicksilver build, the dependency defaults under Zero-MLX, and the wider
  `PRECISION=lossless`. The README gains a Zero-MLX section.

<details><summary>More about the 0.2.0, 0.3.0 and #135 features</summary>

- 0.2.0 (#126): a phase profiler, `MLX_SERVE_DIAG=dsv41-phase=<dir>`, records GPU time per forward phase. It is off
  by default.
- 0.3.0 (#129): a pack whose `config.json` carries the `hint8_trunk` marker serves the HINT8-E4-N4 form with no
  environment variable.
- 0.3.0 (#129): the converter steps that make the pack, an `--engram-mxfp4` table mode, and an in-process KL
  divergence test (`DSV41_KLD`).
- 0.3.0 (#129): two load log lines. One names the parts the server loaded: trunk, head, tables, experts, fusions,
  attention, activations, DSpark stages and pass plan. The other names the marker's level.
- #135 adds to Zero-MLX:
  - an int8-activation MoE prefill kernel and fused int8 quantize steps;
  - GPU Engram decode and a DSpark decode attention kernel;
  - batched decode for 2 to 16 streams, and one GPU sync per draft verify round;
  - the variables in "What changes output";
  - `NVFP4_DS41_POLICY_BASE` and `NVFP4_DS41_POLICY_ROW`, which override its draft-round cost prior.

</details>

## Bug fixes

The table lists 12 fixes, each for code that shipped in an earlier release: 6 from before 0.4.0 and 6 from 0.4.0
(#136). #135 counts as a release here, because it merged to `main` without a version change.

| Fix | Affects you if | In | Since |
|---|---|---|---|
| The converter deleted the source checkpoint's shards when the destination was the source folder. It now stops by name when the destination is the source folder or inside it. | You converted into the source folder. | #126 (69c70283) | 0.1.0 |
| The converter wrote the claim marker before its check. A failed conversion left a pack that the plugin served. The converter now writes the marker last, after the check passes. | A conversion of yours failed its check. | #126 (96c165cf) | 0.1.0 |
| The converter's check of the MXFP4 view (`--experts-mxfp4`) failed when a non-expert shard sorted first. The cause was that `check()` reassigned its `nv` parameter. | You converted with `--experts-mxfp4`. | #126 (8f918203) | 0.1.0 |
| The converter ignored flags it did not know. It now stops by name. | You passed a mistyped flag. | #126 (96c165cf) | 0.1.0 |
| On 0.2.0, the plugin did not claim a DeepSeek-format pack whose config named no Engram tables, so mlx-serve's in-tree runner served it. The plugin now refuses by name any pack whose Engram tables it cannot read. | You served such a pack on 0.2.0. Under 0.1.0 it failed to load. | #129 (7546ccf9) | 0.2.0 |
| The SwiGLU clamp could turn a NaN into the clamp limit, which hid the NaN. This was in the routed-expert activation kernels and in the HINT8 shared-expert activation. A bit-level check in the kernels now passes a NaN through. Finite inputs give the same output. | You cannot see this from outside. Upgrade to get the fix. | #135 (329ad801, 36c47c19, efa40e98) | 0.1.0 (routed experts), 0.3.0 (shared expert) |
| The plugin refused every decode batch of more than 16 streams. #136 reports that those requests failed with `PluginForwardFailed` or `GenerationFailed`. The plugin now checks every slot first, then runs the batch in parts of at most 16 streams. | You served more than 16 requests at once. | #136 (4e9c2769) | 0.1.0 |
| The drafter kept a request's open verify after the engine released the request's slot. A later finish or clean-up could then act on another request's state. Each open verify now records its model, slot and state generation. Releasing the slot closes the verify, and a finish refuses a changed state. A finish that the drafter refuses now also closes the verify. Unloading a model drops its drafter entries. | You served concurrent requests with DSpark, and a request ended or was aborted during a draft round. | #136 (4e9c2769) | 0.1.0 |
| A draft queued behind the last verify stayed queued when its request's slot was released and when a batched decode step started. The plugin now drops it at both points. Each drop of a queued draft now also waits for its Engram work first. A batched step also frees the prompt's scratch buffers first. | You served concurrent requests with DSpark. The queued draft (`NVFP4_DS41_SPEC_SYNC`) is on by default. | #136 (4e9c2769) | 0.1.0 |
| A failed batched decode step left its tokens in each request's token history, which the Engram lookups read. The plugin now trims the history back to the request's state. | A batched decode step of yours failed. | #136 (4e9c2769) | 0.1.0 |
| When every router score of a row was NaN, two router kernels (`route.metal`, `pf_route_rows.metal`) could pick expert 2,147,483,647, which is past the expert table. They and a third router kernel now clamp the pick to a valid expert. Finite scores give the same picks. | You cannot see this from outside. Upgrade to get the fix. | #136 (4e9c2769) | 0.1.0 |
| Two kinds of Zero-MLX kernel write into one of their inputs, but their tags told Quicksilver that they write no input. Quicksilver's hazard tracking, which orders reads and writes of a buffer, reads these tags. The hc expand kernel and the derived attention kernels now name the input they write. | You ran Zero-MLX on the #135 build. | #136 (4e9c2769) | #135 |

## Known issues and open items

| For | Item | What it needs |
|---|---|---|
| Users | The KL divergence of the Zero-MLX defaults, and of `PRECISION=lossless` on Zero-MLX, is not yet measured. Their output differs from the stock MLX path. | The held-out KL divergence run that the #136 README says is running. |
| Users | No sweep or standard cell ran on 0.4.0. The release figures come from the #135 build, on a Quicksilver tree whose commit is not recorded. 0.4.0 pins 3ed6e516. | A standard cell and a sweep of 0.4.0 on the pinned commit. |
| Users | At 1K tokens, the release stack's prefill is 12.4% slower than the 1017 control. | A profile of the short-prompt path. |

<details><summary>A smaller open item</summary>

| For | Item | What it needs |
|---|---|---|
| Users | In #129, a cold server's first request without warm-up and without a seed did not repeat its text. The warm, seeded path repeats exactly. The sources show no re-test under those conditions after #135. | A test of the cold first request on the current head. |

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
| `HEAD8` | The plugin's 8-bit requantization of the LM head. |
| DSpark | The model's built-in speculative decoding: a draft proposes tokens and the model checks them in one round. |
| Verify | The step of a DSpark round in which the model checks the drafted tokens. |
| Slot, stream | A slot is the engine's place for one request's decode state. A stream is one request that decodes at the same time as others. |
| Standard cell | Our fixed speed test: three coding prompts of about 17,600 tokens, 1,024 tokens out. |
| Card settings | Sampled decoding with the sampling settings of the model card. |
| Zero-MLX | A runtime that runs the model without the MLX library, through the Quicksilver Metal runtime. |
| Stock MLX path | The same plugin with Zero-MLX off, running on MLX. |
| Quicksilver, TurboNAX, kit | Quicksilver is a Metal runtime. TurboNAX is our int8 kernel library. The kit is the mlx-serve code that plugins build against. |
| NAX | The matrix units of M5-class Apple GPUs. |

<details><summary>Sources</summary>

- PR bodies and commits: CommunityServe/plugins #62, #87, #120, #126, #129, #135 and #136.
- Code at 53be3815, under `plugins/nvfp4_ds41/`:
  - Zero-MLX defaults: `src/sdk_mlx_wrap.zig` (`zeroMlxEnabled`, `applyZeroMlxRuntimeDefaultsLocked`, `exactNonZero`,
    `zeroMlxLossyDefaultsAllowed`), `src/ds41/deepseek_v41.zig` (`envZeroMlxDefault`, `envZeroMlxLossyDefault`),
    `src/ds41/prompt/flash_attn.zig`, `src/ds41/prompt/idx_nax.zig`, `src/nax/gather/gather_i8_mxfp4.zig` (`mode`);
  - `PRECISION`, `HEAD8` and the pack's level: `src/ds41/levers.zig` (`chosen`, the `HEAD8` row),
    `src/ds41/prompt/pf_int8.zig` (`levelOf`, `head8Of`);
  - the #136 fixes: `src/ds41/plugin.zig` (`forwardBatched`, `releaseSlot`), `src/drafter.zig`,
    `src/ds41/deepseek_v41.zig` (`extendBatchedUnder`, `draftBatchedUnder`, `dropNext`), the kernels `route.metal`,
    `pf_route_rows.metal` and `dec_ffn_in_post.metal`, `src/ds41/prompt/hc_fuse.zig` and `attn_twins.zig`;
  - the build: `build.zig`, `build.zig.zon`, `plugin.zig`; the README's Zero-MLX section;
  - the HINT8 pack commands: `src/hint8_pack.zig`.
- The #135 code at a62cc40c and earlier releases, for the "Since" column and the "before 0.4.0" behaviour.
- `plugin.json` at b3151759, 47673960, 5feb856a, a62cc40c and 53be3815.
- Dependency variables: Quicksilver 3ed6e516 `src/types.zig` and `docs/ARCHITECTURE.md` (math order), and TurboNAX
  25b193e5 `src/root.zig` (`TNX_QUANT_FAST`).
- Release runs: the efa40e98 acceptance summary on #135
  (https://github.com/CommunityServe/plugins/pull/135#issuecomment-7886905306): the 1K to 1M sweep, the standard
  cell, EvalPlus and the multi-stream runs. The 1017 control is the mlx-serve 7343ce1e final sweep, windows
  `ds41swNVL-on-{A,P2,B,C,D,E}`.

</details>
