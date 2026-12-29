# glm53_tp

GLM-5.3-Flash's FP8 release on two Macs, as an outside model plugin. Each Mac holds half of every attention head, dense
layer, expert and vocabulary row. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load: two sums a layer, and one gather for the logits.

The weights stay as released: E4M3 codes with one F32 scale per 128 x 128 block. Activations are scaled at run time, per
row and 128 columns. The plugin brings its own Metal kernels for that. On an M5 with macOS 27 or later a prompt's rows
read the codes directly on the matrix units, elsewhere through a GEMM that widens them. Up to 16 rows, a token or a
drafted block, run as a GEMV.

The plugin claims a `glm5_next` pack only when the pack holds the sidecar `mlx-serve-glm53_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name:

- on one Mac, or on a group that is not two ranks;
- without a physical Apple GPU;
- with any other weight layout than `quant_method` fp8, `fmt` e4m3, `activation_scheme` dynamic and
  `weight_block_size` [128, 128].

**Served:** text, for several requests at once, with drafts and the prompt cache. **Not served:** images, streamed
experts, layer capture. The plugin has no settings of its own; for more than 16 requests at once start the first Mac with
`--max-concurrent 32`.

## What it does

- **Prompts.** A prompt goes in passes of up to 8,192 rows, fewer with `--prefill-chunk` or where memory is short. A pass
  of 2,048 rows or more goes through every sublayer as two spans, so one span's kernels run while the other's sum is on
  the wire. A shorter one goes whole: two spans would read nearly every expert twice. Where the server's
  tensor groups allow it (see below), the last pass takes a prompt's end along and files the state the next turn starts from
  on its way. The sums of a call with more than one row travel in BF16. Only a pass's last row gets logits.
- **Drafts.** Both ranks load the pack's draft layer (the one past the trunk). A round guesses up to three tokens with
  it, or takes the copy of the context the host found, up to 15 tokens, and reads them behind the committed token as
  one block. For a request alone, every row of the block gets the bits plain decode gives it, and so does its greedy
  reply. It reads as many guesses as are worth their rows: by how far each leads the next likeliest token, what such
  leads were worth in its rounds before, and what a round of each width costs on these Macs, timed at load. After a
  greedy round the first guess of the next one is made while the host settles this one. A sampled request gets the
  block's logits and the law its guesses were drawn from, and the host accepts.
- **Prompt cache.** A rank's state lives in the host's caches: a latent and an index row a token in the sparse
  attention layers, a recurrent state in the others. The host keeps both on each rank and restores them on the next
  turn. The draft layer's rows and the trunk's last output live there too, so a restored prompt drafts at once.
- **Several requests.** A token for each of up to 32 requests runs as the rows of one forward, with the launches and the
  sums of a drafted block. The attention and the recurrent state stay each request's own, and a request gets the bits it
  has alone. Up to 32 requests draft together: the draft layer guesses for all of them at once, and their blocks, each
  of its own length, run as one forward of up to 16 rows a request and 256 in all. Guesses and copies compete for the rows: the plugin adds those
  likeliest to stay, by what each request's rounds have kept, while they give more tokens a millisecond. Four requests
  or more draft only where that beats their plain round by 15 %, and otherwise try one guess each every 31 rounds. A
  round of up to 16 rows keeps every request's bits, and up to three requests never get a wider one. A wider round runs
  on a prompt's kernels and sums, which round differently: where two tokens are nearly equal, a reply can take the other
  one and go on from there. On 16 texts of 32 rows each, 13 of the 512 rows (2.5 %) had another first choice in such a
  round than alone, and 10 when they were read as a prompt. Over a whole reply that adds up: of 16 greedy replies of 300
  tokens, given at once, 12 code edits and no prose stayed the reply given alone.

## What it needs

- The same server and the same build of this plugin on both Macs, and an mlx-serve with the features below.
- Two Macs with 256 GB, joined over Thunderbolt. A rank holds about 161 GB of weights.
  Use the same chip and the same macOS on both: two unlike Macs can round the same row differently, and no error says so.

| In the server or its kit | Without it |
|---|---|
| `Caps.tensor_batched`, a plugin's own drafter on every rank ([#2111](https://github.com/ddalcu/mlx-serve/pull/2111)), `DistHooks.rank_bytes` ([#2109](https://github.com/ddalcu/mlx-serve/pull/2109)) | Required |
| Tensor groups that keep a prompt whose end the last pass takes along (`tensor_folds_prompt_tail`), on mlx-serve main | One short pass more for every prompt |

## Speed

FP8 release on two M5 Ultra with 256 GB each, macOS 27.2.1, measured on 26 December with version 0.3.1 on the fork release
[`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227), whose tensor groups take a prompt's end along. Not measured: this version, mlx-serve main,
other chips.

Tokens a second of all users together, while all of them write. Drafts on, greedy, thinking off, 200 tokens a reply,
middle of two waves (three with one user):

| Users | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| New code | 86.9 | 108 | 126 | 148 | 227 |
| Copy task: a file again with type hints | 122 | 160 | 185 | 301 | 291 |
| Stories | 63.1 | 84.9 | 120 | 150 | 177 |

One user, a new prompt with nothing cached, `--prefill-chunk 16384`:

| Prompt | 500 | 8K | 32K | 64K | 128K | 256K | 512K |
|---|---:|---:|---:|---:|---:|---:|---:|
| First token, s | 0.276 | 1.81 | 7.34 | 15.0 | 31.1 | 67.4 | 156.6 |

## Limits

**Copied code can have broken words.** When GLM writes a file from the prompt again, it now and then gets a word wrong, for example `PPE` for `PEP`. Read
copied code before you use it. With 8 to 32 users 56 of 108 such replies had at least one broken place, 3.3 in 1,000 words (0.4.0). It happens
with one user and without drafts too. The cause is not known yet.

## The pack

Either the whole release on both Macs (328 GB each, cut while it loads), or on each Mac the pack of its own rank
(166 GB) in the format of [#1793](https://github.com/ddalcu/mlx-serve/pull/1793). Every tensor keeps its name; a cut
one keeps the first half on rank 0:

| Tensors | Cut |
|---|---|
| `lm_head`; KDA `q/k/v_proj`, `f_b/g_b/b_proj`; sparse attention `q_b_proj`, `kv_b_proj` | rows |
| `q/k/v_conv1d`, `A_log`, `dt_bias` | first axis |
| every `self_attn.o_proj` | columns |
| `gate_proj`, `up_proj` of dense layers, experts and shared experts | rows |
| their `down_proj` | columns |
| everything else | whole on both |

An FP8 weight and its `weight_scale_inv` are cut on the same axis. Main's `dist-cut` does not know this layout.

## Install and test

This repository's shared kit (26.12.6) is older than the ABI this plugin needs, so `scripts/setup.sh` alone is not enough yet. Build the
server and its kit from one commit, and use a fresh checkout of this repository for the plugin. Load the plugin only into that server:
under the same interface version another one can number the plugin's abilities in another order and misread them without an error.
mlx-serve main and the fork's releases up to `mac-20261227` also call `rank_bytes` with its arguments in different orders. Neither server
notices: a library built for the other one can crash it when the model loads.

```sh
# In an mlx-serve checkout with MLX staged, at the commit of the server that will load the plugin:
zig build kit -Doptimize=ReleaseFast
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*)"

# In a fresh checkout of this repository:
scripts/build.sh glm53_tp
scripts/check.sh glm53_tp
scripts/install.sh glm53_tp
```

`zig build gpu-test -Dmlx-lib=<mlx-serve>/lib/mlx/lib` in the plugin's folder runs every test. The kernel, split and pair tests
need a Mac's GPU and skip elsewhere.

Install on both Macs, set `"enabled": true` in `~/.mlx-serve/plugins.json`, and put
`mlx-serve-glm53_tp.json` beside `config.json` in each Mac's pack. Then start the pair with `--dist tensor`.

## Layout

| Path | What it is |
|---|---|
| `config.zig`, `plugin.zig` | The claim, the parse, the refusals, the calls of the host |
| `src/load.zig` | A rank's half of the pack, its experts stacked into banks |
| `src/trunk.zig` | Those weights bound into the kit's KDA-hybrid trunk (copied, trimmed). The kit's own loader can also stream experts, which a plugin cannot link in its tests |
| `src/rank.zig` | A rank's half of each sublayer, and the sums that join the halves |
| `src/drafts.zig` | A draft round: guess, read, keep, rewind |
| `src/budget.zig` | The rows of a group's round: which drafts it reads, and how many |
| `src/glm/` | The layer loop, hyper-connections, sparse attention, KDA layers, routing and draft layer of mlx-serve's `glm5_next` (copied, trimmed), with their kernels and contracts |
| `src/fp8/` | The FP8 kernels with their host reference and kernel contract (copied), and the two-rank split held to it |
| `src/fixture.zig`, `src/pair_test.zig` | A tiny FP8 pack, and both ranks over it in one process against the whole model |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it. Most come from commits of our fork that are not on mlx-serve main: the FP8 GEMM and its reference at `467a3883e`, the pair's
kernels and schedule at `b41c29277`.
