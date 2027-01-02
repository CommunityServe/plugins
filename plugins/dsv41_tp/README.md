# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin for [mlx-serve](https://github.com/ddalcu/mlx-serve). Each Mac
holds half of every attention head, expert and Engram table. Both run the same forward on the same tokens and join
their halves through the server's `--dist tensor` route.

Every weight that chooses a token is read as the pack stores it: the experts (4 bits, MXFP4), the trunk (FP8) and the vocabulary head (BF16). Two settings
give up exactness for speed, the [expert vote](#settings) and the 8-bit head. Both are off by default.

This folder is a copy of the one in the [plugin's own repository](https://github.com/thoro/mlx-serve-plugins), but for this README, `MLX_SERVE_REF` and the server
named in `plugin.json`. What changed in each version is in [CHANGELOG.md](CHANGELOG.md); its numbers are from our fork's server.

## What it serves

- Text, for up to 32 requests in one decode step. More live requests run as several steps.
- Images, where the pack has the vision tower.
- Drafts with the pack's DSpark stages, for up to 32 requests in one round, or 64 with [`DSV41TP_GROUP`](#settings), greedy or sampled. The model checks every
  draft. A request that sets both top-k and top-p lets the server draw its tokens.
- A prompt cache in memory.
- Layered ablation profiles whose one site is the attention output. Such a request drafts outside the groups, and its
  DSpark stages draft without the profile.

It does not serve steering, streamed experts, layer capture, a prompt cache on disk, one Mac, or more than two.

The plugin claims a `deepseek_v41` pack only when `mlx-serve-dsv41_tp.json` lies beside its `config.json`. An empty
`{}` is enough. Every other pack stays with the server. A marked pack fails its load, with the reason, on one Mac, on
a group that is not two ranks, on a GPU without matrix units, on two Macs that would run different kernels, and where a
rank's Engram tables are missing or cut for the other rank.

## What it needs

- Two Macs with an M5 or later, joined over Thunderbolt 5. Both need the same chip and number of GPU cores, because
  each runs parts of the model whole and the two results must be equal to the last bit.
- macOS 27 or later on both, or an older one on both. From macOS 27 on, wide rounds also run the attention output
  projections and the drafter's int8 copy of the vocabulary head on the matrix units.
- Memory: after loading, each Mac holds 167 GB. Contexts and the prompt cache come on top: 199 GB at most in the runs [below](#speed), with up to 32 GB of kept chats.
- Disk: the pack [DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless](https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless) has 512 GB of files.
- The same server and the same build of this plugin on both Macs, and the pack on each, whole or cut for its rank by
  `mlx-serve dist-cut`.
- mlx-serve 27.1.1 on both.

Our fork's server has some hooks that 27.1.1 does not have. The plugin serves without them, and one line in the log names them at load:

| Not in 27.1.1 | What it means there |
|---|---|
| `NativeDrafter.plain_rounds`, `plain_sampled`, `plain_group` | Steps without drafts are slower, [see below](#plain-steps-and-rounds) |
| `ModelTable.forward_company` | The others do not write while a prompt is read |
| `AuxHooks.begin_prompt_at` | A prompt is saved only up to its second to last token, [see below](#prompt-cache-vocabulary-head-and-memory) |
| `kit.shared_rows`, `AuxHooks.held_bytes` | Every kept state of a chat has a copy of its rows, 3.4 MB per 1,000 tokens |
| `kit.blocks.fence_inside`, with its MLX patch | MLX's own launches ring and wait for the link |

mlx-serve 27.1.1 does not run ablation on a pair: such a request fails with status 500, and the pair goes on.

## Install

`scripts/setup.sh` stages the kit of mlx-serve 27.1.1. Load the library only into that release: under the same interface version another server can
number the plugin's abilities in another order and misread them without an error. For another server build its kit with `zig build kit` at its
commit, name that folder in `MLX_SERVE_KIT`, and use a fresh checkout of this repository.

```sh
scripts/build.sh dsv41_tp
scripts/check.sh dsv41_tp
scripts/install.sh dsv41_tp
```

Do this on both Macs. Then set `"enabled": true` in `~/.mlx-serve/plugins.json` (one switch for all outside plugins), put
`mlx-serve-dsv41_tp.json` beside each pack's `config.json`, and start the pair with `--dist tensor`.

## Speed

mlx-serve 27.1.1 and version 0.7.2, on two M5 Ultra with 80 GPU cores and 256 GB each, joined over Thunderbolt. 2 January 2027, one load,
without the expert vote. Tokens a second of all requests together, greedy:

| | No drafts | New code | Copied code | Prose |
|---|---:|---:|---:|---:|
| One user, mean of 6 prompts (range) | 84.1, one prompt | 195.7 (182.7 to 213.6) | 307.7 (260.9 to 330.2) | 106.1 (100.5 to 110.9) |
| 32 users, while all write | | 1,038 | | 733 |

32 agents, each with a chat of its own and about 3,000 new tokens a turn, for 240 seconds:

| Tokens a second | Tokens a round and agent | One round | Answers a minute | First word: median / 90 % below | Whole answer, median | Time in which a prompt is read |
|---:|---:|---:|---:|---:|---:|---:|
| 558 | 3.03 | 117 ms | 27.4 | 1.3 s / 7.7 s | 27.9 s | 27 % |

One user and nothing else running, time to the first token, median of 5:

| New tokens | 500 | 1,000 | 2,000 | 3,000 | 4,200 | 6,200 |
|---|---:|---:|---:|---:|---:|---:|
| Behind a kept chat of 33,000 tokens | 181 ms | 248 ms | 346 ms | 440 ms | 550 ms | 724 ms |
| A new prompt | 188 ms | 242 ms | 344 ms | 446 ms | 554 ms | 718 ms |

Not measured: 0.7.3, more than 32 requests on this server, other chips.

## Settings

Set them in the environment of both processes, with the same value. A load with two different values is refused.

| Setting | Default | What it does |
|---|---|---|
| `DSV41TP_EXPERT_VOTE` | off | Lossy. Trades quality for speed when many requests run together, see below |
| `DSV41TP_HEAD_8BIT` | off | Lossy. `1` takes the tokens from a copy of the vocabulary head rounded to 8 bits. The log says so |
| `DSV41TP_RIDE_ROUNDS` | `1` | While a prompt is read, the others write after each pass of 32,768 tokens, and during the last one. `0` turns it off. No effect on 27.1.1, which lacks `forward_company` |
| `DSV41TP_GROUP` | `32` | The most requests that write in one round, 32 to 192. mlx-serve 27.1.1 puts at most 64 into one |

**The expert vote:** rounds of 33 rows and more read fewer experts, and a reply then depends on the requests it shares a round with. A row is one token of
one request, a draft included.

| Value | Effect |
|---|---|
| `3` | Each row keeps its 3 strongest experts. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. |
| `3,1,65` | The same up to 64 rows. From 65 rows each row keeps only its strongest expert, and a weaker pick that only two rows share moves too. |

The first two numbers can be 1 to 5, the third 33 to 128. Any other value turns the vote off, and each rank then logs
`DSV41TP_EXPERT_VOTE=<value> cannot be used: the vote is off` at load. The price of `3,1,65`, with many requests together (exact McNemar test, measured
with 0.6.3):

| Tests | Questions | Right without the vote | With `3,1,65` | p |
|---|---:|---:|---:|---:|
| General: AIME, MATH-500, MMLU-Pro, IFEval | 1,263 | 1,141 | 1,122 | 0.020 |
| Writing a file again with type hints | 438 | 302 | 290 | 0.088 |
| Code: HumanEval+, CanItEdit | 246 | 210 | 211 | 1.000 |
| All | 1,947 | 1,653 | 1,623 (68 lost, 38 won) | 0.005 |

The server's own options work as usual, except for `--prefill-chunk`. It has no effect, because the plugin cuts a prompt
itself, in chunks of 32,768 tokens. `--max-concurrent` sets how many requests are live. `--no-mtp` leaves the drafter
out, and so does `"mtp": false` in the model's settings on both Macs.

## Prompt cache, vocabulary head and memory

Each rank keeps its half of a prompt's state: attention windows, compressed rows, index keys, Engram history and
drafter windows. The server pairs the two halves, bounds their memory and frees them. A prompt is saved up to its
second to last token, because the last one runs again for fresh logits. The same prompt, or a longer one with the same
start, continues from there. A longer prompt that continues is cut into other chunks than the same prompt read cold, so
it rounds differently and its reply can differ. A saved prompt cannot be cut shorter, so prompts that share only a start
gain from the cache when the server saves that start on its own. Images and ablation are part of the match.

A server that names the place (`begin_prompt_at`) has the prompt saved a few tokens before its end. A request that adds a message to an unanswered prompt then
continues from it too. On 27.1.1 such a request starts from an earlier saved state or from the first token.

Every kept state has a copy of the chat's compressed rows and index keys. Where the kit has `shared_rows`, the states hold them once.

The model's tokens come from the vocabulary head as the pack stores it. The drafter reads an int8 copy, 331 MB on each Mac. It only proposes tokens, and the
whole model judges them.

One user's plain steps without sampling look at the head in 4 bits first, another 166 MB. Every column that could still be the best is then scored from the
pack's head, so the token is the one the whole head gives. Such steps need `plain_rounds`. The load makes this copy where an eighth of the memory stays
available beside it. If only one Mac has room, neither uses it, and one line in both logs says so.

Rank zero reads the vision tower from the pack for each image and frees it afterwards.

## Plain steps and rounds

Where the server asks the drafter for plain steps (`plain_rounds`), the first four layers of the next step start on the GPU before the host has read the
token. With `plain_sampled` a request with a temperature gets the same. With `plain_group` up to 32 requests that decode plain side by side get it too:
the GPU picks each one's token and a step waits for the GPU once. What was begun is used when the next step has the same requests, in the same order, with
the tokens the GPU picked. Else it is thrown away, and after several in a row the plugin begins more seldom.

These need nothing newer from the server:

- One request's drafts start behind the round that comes before them: the GPU counts the drafts that stay.
- One request's rounds of 2 to 6 rows, and plain steps of 2 to 4 requests, run launches made for few rows. They round otherwise than wider ones.
- The last rows of a prompt run in the pass before them.
- From 8 requests on, the attention's index work goes a kind of launch at a time for all of them, not request by request. The words are the same.
- A prompt's pass of 1,809 to 3,839 rows runs each Mac's rows in two pieces, and the next layer starts on the first. The words are the same.

Where the server's MLX lets a kernel look at the link itself, the launches that make a part of a sum tell the CPU so themselves, and those that read a sum
wait for it themselves. This needs `MLX_METAL_FAST_SYNCH=1` in the environment of both servers. Such a launch gives up after some seconds: the
server then ends its requests with an error and exits.

mlx-serve 27.1.1 has neither. It hands out a plain step as a forward, and the host reads each token before the next step begins.

## How it is split

A layer makes two sums between the Macs, one after its attention and one after its experts. An Engram layer adds a
gather of the table rows the other Mac holds, and the end of a step gathers each rank's half of the vocabulary scores.
A greedy round gathers each row's best score and token instead, and a sampled one a few drawn tokens and their masses.
A step over many requests makes the same exchanges as a step of one, with a row for each request.

A round verifies up to 384 rows, or 256 where the server draws the tokens. Past 128 a greedy one takes only drafts likely
enough to pay for their row. When its drafts do not fit, the ones most likely to hold stay. Both Macs decide this from the same gathered numbers, and keep the same tokens.

The same batch gives the same bits again. Another batch shape rounds differently, so a request's tokens can differ
between a run alone and a run in company.

## Build and test

```sh
zig build test                       # the claim and the round rules, without MLX
zig build gpu-test -Dmlx-lib=<dir>   # every test; <dir> is lib/mlx/lib of the mlx-serve checkout
zig build fixture -- <new folder>    # a tiny marked pack, to try a real pair with
```

`gpu-test` also runs on a machine without a GPU, on MLX's CPU backend. The tests of the Metal kernels and of a whole
pair need an M5 or later and skip elsewhere.

## Layout

| Path | What it is |
|---|---|
| `plugin.zig`, `config.zig` | The plugin's table, the claim, the refusals, the load check of the two ranks, the rounds |
| `src/deepseek_v41/deepseek_v41.zig` | The model |
| `src/deepseek_v41/batch.zig`, `src/deepseek_v41/decode/` | Steps and rounds over several requests, and their kernels |
| `src/deepseek_v41/prompt/` | How a prompt is cut into chunks, and the kernels of a chunk |
| `src/deepseek_v41/dspark.zig`, `round.zig`, `sampled.zig`, `drawn.zig`, `draw_fused.zig` | The drafter, what a round verifies and keeps, sampled draws |
| `src/deepseek_v41/engram.zig`, `engram_parts.zig`, `table_back.zig`, `src/engram_table.zig` | The Engram tables, the exchange of their rows, and the projection in halves |
| `src/deepseek_v41/start.zig`, `late_rows.zig` | What starts before the host has read a token, and the table rows of a token still being picked |
| `src/deepseek_v41/gap.zig`, `narrow.zig`, `few.zig`, `group_index.zig` | One request's drafts begun early, the launches of few rows, the index work of many requests |
| `src/deepseek_v41/prefix.zig`, `media.zig`, `ablation.zig`, `expert_vote.zig` | Prompt cache, images, ablation, the expert vote |
| `src/pair_test.zig`, `batch_test.zig`, `draft_test.zig` | Both ranks in one process: logits, repeats, draft rounds |
| `src/lone_test.zig` | The kernels of a row alone against those that more rows take |
| `src/ahead_test.zig` | Steps whose first layers were begun ahead against steps that begin layer 0 alone |
| `src/together_test.zig`, `gap_test.zig` | Several requests' plain steps, and one request's drafts begun early, against those that begin nothing |
| `src/rows_test.zig` | The launches of few rows against those of a row alone |
| `src/deepseek_v41/trial.zig`, `round_gaps.zig`, `pass_trace.zig` | Our measuring tools. They do nothing unless `MLXTP_TRIAL=1` or a name in `MLX_SERVE_DIAG` asks for them |

Most of `src/` started as a copy of mlx-serve's own DeepSeek-V4.1. A copied file names its source and commit in a
`copied_from` line, where `(trimmed)` means that code this plugin never runs was cut. See `NOTICE` for the license.
