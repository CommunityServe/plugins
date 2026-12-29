# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin for [mlx-serve](https://github.com/ddalcu/mlx-serve). Each Mac
holds half of every attention head, expert and Engram table. Both run the same forward on the same tokens and join
their halves through the server's `--dist tensor` route.

## What it serves

- Text, for up to 32 requests in one decode step. More live requests run as several steps.
- Images, where the pack has the vision tower.
- Drafts with the pack's DSpark stages, for 1 to 32 requests in one round, greedy or sampled. The model checks every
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
  projections and an int8 copy of the vocabulary head on the matrix units.
- The same server and the same build of this plugin on both Macs, and the pack on each, whole or cut for its rank by
  `mlx-serve dist-cut`.
- An mlx-serve whose plugin ABI has the features below. The plugin builds without those that are not required, and
  leaves out what they carry.

| In the server's plugin ABI | Without it |
|---|---|
| `Caps.tensor_batched`, `ModelTable.passes`, and prompt cache hooks that run on both ranks | Required |
| `Caps.tensor_media` | Text only |
| A plugin's own drafter on every rank, [#2111](https://github.com/ddalcu/mlx-serve/pull/2111) | One token a step, no drafts |
| `NativeDrafter.plain_rounds`, not on main yet | One request's plain steps are slower, [see below](#plain-steps-and-rounds) |
| `NativeDrafter.plain_sampled`, not on main yet | The same for a request with a temperature |
| `NativeDrafter.plain_group`, not on main yet | The same for several requests at once |
| `kit.blocks.fence_inside` in the kit, with the MLX patch `mlx-metal-fence-inside` in the server, not on main yet | MLX's own launches ring and wait for the link |
| `Ablation.rows`, `Ablation.reads` and `Ablation.sites`, all three | No ablation. mlx-serve main has the three but does not run ablation on a pair yet: such a request fails, the pair goes on |

## Install

This repository's shared kit (26.12.6) is older than the ABI this plugin needs, so `scripts/setup.sh` alone is not enough yet. Build the
server and its kit from one commit, and use a fresh checkout of this repository for the plugin. Load the plugin only into that server:
under the same interface version another one can number the plugin's abilities in another order and misread them without an error.

```sh
# In an mlx-serve checkout with MLX staged, at the commit of the server that will load the plugin:
zig build kit -Doptimize=ReleaseFast
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*)"

# In a fresh checkout of this repository:
scripts/build.sh dsv41_tp
scripts/check.sh dsv41_tp
scripts/install.sh dsv41_tp
```

Do this on both Macs. Then set `"enabled": true` in `~/.mlx-serve/plugins.json`, put
`mlx-serve-dsv41_tp.json` beside each pack's `config.json`, and start the pair with `--dist tensor`.

## Speed

Two M5 Ultra with 80 GPU cores and 256 GB each, joined over Thunderbolt. Tokens a second of all requests together.

### On our fork's server

Release [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229), with `JACCL_KEEP_AWAKE=10` set on both Macs. It keeps the link awake and is off by default; without it expect less. Replies of 400 tokens.

| Requests at once | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| New code, greedy | 194 | 262 | 361 | 546 | 769 | 1,015 |
| Prose, greedy | 104 | 149 | 214 | 318 | 472 | 677 |
| Prose, greedy, no drafts | 105 | – | – | – | 392 | – |

These count the time while all of them write.

| Prompt tokens | 500 | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| Seconds to the first token, one request | 0.233 | 0.996 | 3.60 | 12.7 |

### On the official server

ddalcu/mlx-serve `ed5aaa328`, this plugin built with its kit, against the same source on our server. **One load a server.** The rows for one request are means over 5 prompts, each other row is one measurement. 300 tokens a reply, `JACCL_KEEP_AWAKE` not set. The rows for 4 and 16 count from the first token of the first reply to the end of the last.

| Requests at once | Our server | Official server | Slower by |
|---|---:|---:|---:|
| 1, new code, greedy, drafts | 187.5 | 183.6 | 2.1 % |
| 1, new code, greedy, no drafts | 102.9 | 88.1 | 14.4 % |
| 1, prose, temperature 0.9, drafts | 109.1 | 105.7 | 3.2 % |
| 1, prose, temperature 0.9, no drafts | 100.4 | 86.2 | 14.1 % |
| 4, new code, greedy, drafts | 333.6 | 314.3 | 5.8 % |
| 4, prose, greedy, drafts | 199.3 | 187.5 | 5.9 % |
| 4, greedy, no drafts | 204.2 | 189.2 | 7.3 % |
| 16, new code, greedy, drafts | 576.2 | 554.7 | 3.7 % |
| 16, prose, greedy, drafts | 402.7 | 369.6 | 8.2 % |

Peak memory in these runs: 162.8 GB a Mac on our server, 161.9 GB on main.

What it goes without on main:

- One request's next plain step does not begin before the host has read the token.
- Launches do not wait for the link themselves; MLX does it with launches of its own.
- One request's greedy token comes from the whole vocabulary head, not from its short form.
- A request with an ablation profile is answered with status 500. The other requests go on.
- A chat's next turn reads the last answer again: 1,293 of 1,511 prompt tokens came from the cache, 1,494 on our server.

All 12 greedy replies without drafts had the same words on both servers.

Not measured: other chips.

## The one setting

`DSV41TP_EXPERT_VOTE` trades quality for speed when many requests run together. It is off by default. It is lossy:
rounds of 33 rows and more read fewer experts, and a reply then depends on the requests it shares a round with. A row
is one token of one request, a draft included.

| Value | Effect |
|---|---|
| `3` | Each row keeps its 3 strongest experts. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. |
| `3,1,65` | The same up to 64 rows. From 65 rows each row keeps only its strongest expert, and a weaker pick that only two rows share moves too. |

With `3,1,65` 1,623 of 1,947 test questions were answered right, without the vote 1,653: 68 were lost and 38 won (exact McNemar test, p 0.005).
Many requests ran together, so most tokens came from rounds with more than 64 rows. Measured with 0.6.3.

The first two numbers can be 1 to 5, the third 33 to 128. Any other value turns the vote off, and each rank then logs
`DSV41TP_EXPERT_VOTE=<value> cannot be used: the vote is off` at load. Set it in the environment of both processes: a
load with two different values is refused.

The server's own options work as usual, except for `--prefill-chunk`. It has no effect, because the plugin cuts a prompt
itself, in chunks of 32,768 tokens. `--max-concurrent` sets how many requests are live. `--no-mtp` leaves the drafter
out, and so does `"mtp": false` in the model's settings on both Macs.

## Prompt cache, vocabulary head and memory

Each rank keeps its half of a prompt's state: attention windows, compressed rows, index keys, Engram history and
drafter windows. The server pairs the two halves, bounds their memory and frees them. A prompt is saved up to its
second to last token, because the last one runs again for fresh logits. A server that names the place (`begin_prompt_at`)
has it saved four tokens before the end, so that a request which adds a message to an unanswered prompt continues from it
too. The same prompt, or a longer one with the same start, continues from there. A longer prompt that continues is cut into other chunks than the same prompt read cold, so
it rounds differently and its reply can differ. A saved prompt cannot be cut shorter, so prompts that share only a start
gain from the cache when the server saves that start on its own. Images and ablation are part of the match.

A vocabulary head that the pack stores dense is always converted to 8 bit at load, and no setting keeps it dense. On
macOS 27 and later, greedy rounds of 33 rows and more read an int8 copy instead. It takes about 1 GB more on each Mac:
its own codes, and the pack's weights, which score the picks again.

One user's plain greedy steps read a third form, the upper four bits of the 8-bit codes: 166 MB on each Mac, counted with the weights. The load makes it
where an eighth of the memory stays available beside it. Without it every token comes from the whole head. If only one Mac has room, neither uses it, and
one line in both logs says so.

Rank zero reads the vision tower from the pack for each image and frees it afterwards.

## Plain steps and rounds

Where the server asks the drafter for plain steps (`plain_rounds`), the first four layers of the next step start on the GPU before the host has read the
token. With `plain_sampled` a request with a temperature gets the same. With `plain_group` up to 32 requests that decode plain side by side get it too:
the GPU picks each one's token and a step waits for the GPU once. What was begun is used when the next step has the same requests, in the same order, with
the tokens the GPU picked. Else it is thrown away, and after several in a row the plugin begins more seldom.

These need nothing newer from the server:

- One request's drafts start behind the round that comes before them: the GPU counts the drafts that stay. The drafter runs on the launches that several
  requests' drafts take, so it can draft other tokens than 0.6.12.
- One request's rounds of 2 to 6 rows, and plain steps of 2 to 4 requests, run launches made for few rows. They round otherwise than wider ones.
- From 8 requests on, the attention's index work goes a kind of launch at a time for all of them, not request by request. The words are the same.

Where the server's MLX lets a kernel look at the link itself, the launches that make a part of a sum tell the CPU so themselves, and those that read a sum
wait for it themselves. This needs `MLX_METAL_FAST_SYNCH=1` in the environment of both servers. Such a launch gives up after some seconds: the
server then ends its requests with an error and exits.

The log says at load when the library was built for a server without `plain_rounds`. It serves there, plain steps are slower.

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
| `src/deepseek_v41/dspark.zig`, `round.zig`, `sampled.zig` | The drafter, what a round verifies and keeps, sampled draws |
| `src/deepseek_v41/engram.zig`, `engram_parts.zig`, `src/engram_table.zig` | The Engram tables, the exchange of their rows, and the projection in halves |
| `src/deepseek_v41/start.zig`, `late_rows.zig` | What starts before the host has read a token, and the table rows of a token still being picked |
| `src/deepseek_v41/gap.zig`, `narrow.zig`, `group_index.zig` | One request's drafts begun early, the launches of few rows, the index work of many requests |
| `src/deepseek_v41/prefix.zig`, `media.zig`, `ablation.zig`, `expert_vote.zig` | Prompt cache, images, ablation, the setting |
| `src/pair_test.zig`, `batch_test.zig`, `draft_test.zig` | Both ranks in one process: logits, repeats, draft rounds |
| `src/lone_test.zig` | The kernels of a row alone against those that more rows take |
| `src/ahead_test.zig` | Steps whose first layers were begun ahead against steps that begin layer 0 alone |
| `src/together_test.zig`, `gap_test.zig` | Several requests' plain steps, and one request's drafts begun early, against those that begin nothing |
| `src/rows_test.zig` | The launches of few rows against those of a row alone |

Most of `src/` started as a copy of mlx-serve's own DeepSeek-V4.1. A copied file names its source and commit in a
`copied_from` line, where `(trimmed)` means that code this plugin never runs was cut. See `NOTICE` for the license.
