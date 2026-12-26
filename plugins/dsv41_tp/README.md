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
| A plugin's own drafter on every rank (`Caps.tensor_drafts` with `Caps.tensor_batched`), not on mlx-serve main yet | One token a step, no drafts |
| `Ablation.rows`, `Ablation.reads` and `Ablation.sites`, all three | No ablation |

## Install

This repository's shared kit (26.12.3) is older than the ABI this plugin needs, so `scripts/setup.sh` alone is not enough yet. Build the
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

DeepSeek-V4.1-Flash-1214 (`ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless`) on two M5 Ultra with 256 GB each (80 GPU cores), macOS 27.2.1.
Greedy, 300 tokens an answer. Output tokens a second of the whole wave, prompts included:

| Requests at once | Without drafts | With drafts |
|---|---:|---:|
| 1 | 76.7 | 167.3 |
| 4 | 163.9 | 253.0 |
| 16 | 284.5 | 526.8 |

A prompt of 100,041 tokens, nothing cached: the first token after 9.9 s, 10,156 tokens a second. One request.

This is version 0.6.1, one load, on the fork release [`mac-20261226`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261226), which has
all of the features above, with `DSV41TP_EXPERT_VOTE=3,1,65` (off by default, lossy, see below). Not measured: the plugin without that setting on
this server, mlx-serve main, more than 16 requests at once, other chips.

## The one setting

`DSV41TP_EXPERT_VOTE` trades quality for speed when many requests run together. It is off by default. It is lossy:
rounds of 33 rows and more read fewer experts, and a reply then depends on the requests it shares a round with. A row
is one token of one request, a draft included.

| Value | Effect |
|---|---|
| `3` | Each row keeps its 3 strongest experts. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. |
| `3,1,65` | The same up to 64 rows. From 65 rows each row keeps only its strongest expert, and a weaker pick that only two rows share moves too. |

The first two numbers can be 1 to 5, the third 33 to 128. Any other value turns the vote off, and each rank then logs
`DSV41TP_EXPERT_VOTE=<value> cannot be used: the vote is off` at load. Set it in the environment of both processes: a
load with two different values is refused.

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

A vocabulary head that the pack stores dense is always converted to 8 bit at load, and no setting keeps it dense. On
macOS 27 and later, greedy rounds of 33 rows and more read an int8 copy instead. It takes about 1 GB more on each Mac:
its own codes, and the pack's weights, which score the picks again.

Rank zero reads the vision tower from the pack for each image and frees it afterwards.

## How it is split

A layer makes two sums between the Macs, one after its attention and one after its experts. An Engram layer adds a
gather of the table rows the other Mac holds, and the end of a step gathers each rank's half of the vocabulary scores.
A greedy round gathers each row's best score and token instead, and a sampled one a few drawn tokens and their masses.
A step over many requests makes the same exchanges as a step of one, with a row for each request.

A round verifies up to 128 rows, or 256 where the server draws the tokens. When its drafts do not fit, the ones most
likely to hold stay. Both Macs decide this from the same gathered numbers, and keep the same tokens.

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
| `src/deepseek_v41/engram.zig`, `src/engram_table.zig` | The Engram tables and the exchange of their rows |
| `src/deepseek_v41/prefix.zig`, `media.zig`, `ablation.zig`, `expert_vote.zig` | Prompt cache, images, ablation, the setting |
| `src/pair_test.zig`, `batch_test.zig`, `draft_test.zig` | Both ranks in one process: logits, repeats, draft rounds |

Most of `src/` started as a copy of mlx-serve's own DeepSeek-V4.1. A copied file names its source and commit in a
`copied_from` line, where `(trimmed)` means that code this plugin never runs was cut. See `NOTICE` for the license.
