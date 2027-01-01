# hy41_tp

Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`) for [mlx-serve](https://github.com/ddalcu/mlx-serve), split by tensor over
two Macs (`--dist tensor`). Text only. The release's own drafter, DFly2.1, is on by default.

The plugin claims a `hy_v4_flash` pack only when the pack holds the file `mlx-serve-hy41_tp.json`, which `tools/finish.py` writes (an empty `{}` is
enough). Every other pack of that type, EXL3 packs among them, stays with [`hy4f`](../hy4f), which runs them on one Mac.

**The usual pack is rounded.** It holds the experts in 4 bits, which is lossy: 9.1 % rms error against the BF16 release. The other matrices have 8 bits, and
the Engram tables are exact. A [pack without loss](#pack-without-loss) takes twice the memory and writes at about half the speed for one user.

What changed in each version, with its measurements, is in the [changelog](https://github.com/thoro/mlx-serve-plugins/blob/pair-20270101a/plugins/hy41_tp/CHANGELOG.md) of the plugin's own repository.

## What it needs

- Two Macs joined over Thunderbolt 5 with RDMA, which needs macOS 26.2 or later. It ran on two M5 Ultra with 256 GB each. No other Mac was tried.
- Memory: a rank holds 80 GB of weights, and copies that make it faster take 2 GB more. With 1 to 32 usual chats the peak was 95.8 GB on a Mac, with 32 agents and
  up to 32 GB of kept chats 149.7 GB (0.4.1 on the fork release below).
- Disk: the release is 441 GB, both packs together are 162 GB. Each Mac needs only its own pack, 81 GB.
- mlx-serve 27.1.1 and the same build of this plugin on both Macs.

Our fork's server has some hooks that 27.1.1 does not have. The plugin serves without them, and one line in the log names them at load:

| Not in 27.1.1 | What it means there |
|---|---|
| `NativeDrafter.plain_rounds`, `plain_sampled` | One user's steps without drafts are slower, [see below](#one-requests-plain-steps) |
| `kit.blocks.fence_inside`, with its MLX patch | MLX's own launches ring and wait for the link |
| `PassHooks.keeps_pool` | The server empties its buffer pool between two passes of a prompt |

The server keeps each prompt on both Macs, normally all of it but its last token, and not the answer. The next turn of a chat goes on from there: it reads
the last answer and the new message. A request that leaves the saved prompt earlier goes on from where the two part, if that is within about the last 2,048
tokens of the saved one, because the sliding layers keep a ring of the last rows.

## Make the two packs

The weights are not part of this plugin. You download them from Tencent, under
Tencent's licence (below). `tools/cut.py` needs Python 3 with NumPy, `tools/finish.py` only Python 3.

```sh
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff --local-dir Hy4.1-flash
python3 tools/cut.py Hy4.1-flash packs --jobs 2 --keep-gb 200
python3 tools/finish.py Hy4.1-flash packs/rank0
python3 tools/finish.py Hy4.1-flash packs/rank1
```

- `cut.py` reads every shard back from the disk and compares it with the original. Start it again after a break: finished shards are skipped.
  It leaves 20 GB of the disk free (`--free-gb`) and waits when there is less.
- `--experts 5`, `6` or `8` stores the experts with more bits. None of the three ran on Macs.
- Our packs were cut on Linux, with 2 jobs in 8 GB of memory. Nobody has run the two scripts on macOS yet.

Copy `packs/rank0` to the first Mac and `packs/rank1` to the second, under **the same folder name**, here `~/models/Hy4.1-flash-tp2`.
`shasum -a 256 -c SHA256SUMS` in that folder checks the copy. Do not edit `config.json`: the server pairs only Macs whose copies are the same.

### Pack without loss

The experts take 12 bits a number without loss, all other matrices stay BF16. The Engram tables are the same files as in the 4-bit pack.

```sh
python3 tools/cut.py Hy4.1-flash lossless --experts lossless --no-engram --jobs 2 --keep-gb 400
python3 tools/finish.py Hy4.1-flash lossless/rank0 --engram packs/rank0
python3 tools/finish.py Hy4.1-flash lossless/rank1 --engram packs/rank1
```

- `--no-engram` leaves the Engram tables out, and `--engram` links them from the finished 4-bit packs on the same disk (hard links).
  Without a 4-bit pack leave both options away: the pack then gets tables of its own.
- `--keep-gb` must be larger than both packs together. At a smaller number `cut.py` stops there and waits for shards to be carried away.
- Copy and start it like the 4-bit pack, under a folder name of its own. Both Macs need the same kind.

| On each Mac | Without loss | 4 bits |
|---|---:|---:|
| Disk | 155 GB, 123 GB of it beside a 4-bit pack | 81 GB |
| Weights in memory | 155 GB | 80 GB |
| Peak with 32 short chats | 180 to 185 GB | 89.7 GB |
| One user without drafts, tokens a second | 62 | 118 |
| One user, new code / copied code / prose | 115 / 240 / 62 | 189 / 420 / 116 |
| 32 users while all write, new code / prose | 876 / 564 | 1,307 / 866 |

Our fork's server, 30 and 31 December, versions between 0.3.18 and 0.4.0. At 1,014 places of two texts the pack without loss chose the original's best token
97.5 % of the time, the 4-bit pack 94.1 %.

## Install and start

`scripts/setup.sh` stages the kit of mlx-serve 27.1.1. Load the library only into that release: under the same interface version another server can
number the plugin's abilities in another order and misread them without an error. For another server build its kit with `zig build kit` at its
commit, name that folder in `MLX_SERVE_KIT`, and use a fresh checkout of this repository.

```sh
scripts/build.sh hy41_tp
scripts/check.sh hy41_tp
scripts/install.sh hy41_tp
```

Install on both Macs and set `"enabled": true` in `~/.mlx-serve/plugins.json` (one switch for all outside plugins). RDMA has to be on (`rdma_ctl enable` in Recovery), and each Thunderbolt port needs
an IPv4 address. In the commands, replace `IP` with the first Mac's address on that link and `rdma_en3` with the port that `ibv_devinfo` shows; two cables
are written `rdma_en3+rdma_en4`, in the same order on both Macs.

First Mac (rank 0, the one that answers requests):

```sh
./mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/Hy4.1-flash-tp2 \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 131072 --max-concurrent 32 --prefix-cache-mem 10GB --prefill-decode-share 0
```

`--prefill-decode-share 0` lets a prompt that arrives beside running answers go in passes of 2,048 tokens, 1,024 without it. With 4 users the first token came
after 1,264 ms on average, 1,824 without it. The cost: a running answer paused for up to 528 ms, 346 without it, and was 20 % slower beside prompts. Leave the flag
out if steady output matters more. One user alone sees no difference. Measured with 0.2.0 on two M5 Ultra and our fork's server, one load each.

Second Mac (rank 1), once the first one is listening:

```sh
./mlx-serve worker --coordinator IP:7100 --device rdma_en3 --model-dir ~/models
```

The worker ends when the first Mac is not listening; start it again then. Load the model and ask:

```sh
curl http://127.0.0.1:11234/v1/load-model -H 'Content-Type: application/json' -d "{\"model\": \"$HOME/models/Hy4.1-flash-tp2\"}"
curl http://127.0.0.1:11234/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Hy4.1-flash-tp2", "messages": [{"role": "user", "content": "What is the capital of Austria?"}]}'
```

Both logs say `hy41_tp: kernels on; drafter on`. `--no-mtp` on the first Mac turns the drafter off.

## Speed

Two M5 Ultra with 80 GPU cores and 256 GB each, joined over Thunderbolt. Tokens a second of all requests together.

### On our fork's server

Version 0.4.1 on the release [`mac-20270101a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20270101a), 31 December and 1 January, one load for each table.
That server has the hooks that 27.1.1 lacks, so expect less on 27.1.1. Two loads of one version differ by up to 3 % in the work done and 9 % in tokens written.

Usual chats: temperature 1.0, thinking on, short questions, up to 800 tokens an answer, pauses between answers included:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 122 | 180 | 280 | 414 | 673 | 1,049 |
| New code | 143 | 220 | 328 | 492 | 797 | 1,140 |

| Greedy | No drafts | New code | Copied code | Prose |
|---|---:|---:|---:|---:|
| One user | 118.1 | 191.7 | 462.7 | 115.7 |
| 32 users, while all write | | 1,547 | | 999 |

One user and nothing else running, time to the first token:

| New tokens | 500 | 1,000 | 2,000 | 3,000 | 4,200 | 6,200 |
|---|---:|---:|---:|---:|---:|---:|
| Behind a kept chat of 33,000 tokens | 150 ms | 228 ms | 369 ms | 513 ms | 690 ms | 966 ms |
| A new prompt | 132 ms | 202 ms | 335 ms | 477 ms | 654 ms | 944 ms |

### On the official server

**Version 0.3.13**, 29 December: ddalcu/mlx-serve `ed5aaa328`, a commit of main between 26.12.6 and 27.1.1, against our fork's server of that day, the plugin built for each. One load a server. The rows for one request are means over 6 prompts, each other row is one measurement. 300 tokens a reply, `JACCL_KEEP_AWAKE` not set. The rows for 4 and 16 count from the first token of the first reply to the end of the last.

| Requests at once | Our server | Official server | Slower by |
|---|---:|---:|---:|
| 1, new code, greedy, drafts | 183.0 | 175.4 | 3.4 % |
| 1, new code, greedy, no drafts | 119.0 | 101.8 | 14.5 % |
| 1, prose, temperature 0.9, drafts | 111.4 | 99.8 | 10.4 % |
| 1, prose, temperature 0.9, no drafts | 115.6 | 101.0 | 12.6 % |
| 4, new code, greedy, drafts | 294.7 | 275.1 | 6.6 % |
| 4, prose, greedy, drafts | 245.6 | 232.1 | 5.5 % |
| 4, greedy, no drafts | 246.9 | 236.8 | 4.1 % |
| 16, new code, greedy, drafts | 645.4 | 566.4 | 12.2 % |
| 16, prose, greedy, drafts | 471.9 | 448.5 | 5.0 % |

Peak memory in these runs: 127.8 GB a Mac on both servers.

The official server reads a prompt's last token in a pass of its own, our server in the pass before it. The two round differently, so the same prompt can get
other words: none of 12 greedy replies without drafts was the same on both servers. That this one difference explains all 12 is read from the code, not measured.

Not measured: 0.4.1 on mlx-serve 27.1.1, other chips.

## The one setting

`HY41TP_ONE_EXPERTS=0` on both Macs holds the experts twice, in two layouts: 41.8 GB more on each, only where that fits beside two contexts of 1,048,576 tokens
and 20 GB of kept prompts. Words stay the same. Two different values end the load with `HY41TP_ONE_EXPERTS_Mismatch`.

## Limits

- **Text only.** A request with an image is refused with a 400.
- **Two ranks only.** The converter makes packs for two, and no other number was run.
- A greedy reply with drafts can differ from one without: where two tokens score almost the same, rounding decides.
- The same prompt sent twice can be answered in other words: where the prompt is kept already, its last token is read alone, which rounds otherwise.
- There is no prompt cache on disk.

## Licence

The code is under the MIT licence of this repository; `NOTICE` names the parts that come from others.

The weights are under the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE). `finish.py` puts that licence
and a note of the changes into each pack.

## How it works

The drafter guesses up to 7 tokens a round, for one request or for several together. A group of requests whose drafts do not pay goes 32 rounds
without the drafter, then tries again; each time that fails at once it waits twice as long, up to 128 rounds.

In a greedy draft round the two ranks exchange each row's likeliest token and its score, and so they do in a greedy plain step where the server knows
`plain_rounds`. A round of requests with a temperature and no `top_p`, `top_k` or `min_p` draws on the Macs and exchanges small summaries. Every other step
exchanges all logits of its rows, 242 KB a row from each rank, and the server picks the token.

How caches are read, matrices multiplied, experts picked and streams mixed follows the number of rows in a round. Another number of rows can round
otherwise. From 12 users on each Mac drafts for half of them. With long chats each Mac searches the index for half of the rows.

A prompt of one user goes in passes of up to 8,192 rows where memory allows it; `--prefill-chunk` sets a smaller width.

## One request's plain steps

Where the server asks the drafter for plain steps (`plain_rounds`), the first four layers of the next step start on the GPU before the host has read the
token. With `plain_sampled` a request with a temperature gets the same. The replies stay the same, and only a request that runs alone gains.

Where the server's MLX lets a kernel look at the link itself, the launches that make a part of a sum tell the CPU so themselves, and those that read a sum
wait for it themselves. This needs `MLX_METAL_FAST_SYNCH=1` in the environment of both servers. Such a launch gives up after some seconds: the
server then ends its requests with an error and exits.

mlx-serve 27.1.1 has neither. It hands out a plain step as a forward, and the host reads each token before the next step begins.

## How the pack stores its tensors

`config.json`, the tokenizer files and the tensor names are the release's. Three things differ in how tensors are stored:

| Tensors | Stored as |
|---|---|
| Matrices of attention, the dense layer, the shared expert, the latent projections, Engram's key and value projections, the head | MLX affine, 8 bits, groups of 64. Without loss: BF16 |
| Experts | MLX affine, 4, 5, 6 or 8 bits, groups of 64. Without loss: 12 bits a number |
| The drafter's matrices (`model.dfly_layers`) | the same, but `kv_b_proj` with 8 bits |
| Engram tables (`...multi_head_embedding.embedding`) | `.weight`: one FP8 (E4M3) byte a number. `.scales`: one BF16 number a row. The model rounds its table this way itself, so nothing is lost |

An affine matrix is three tensors: `.weight` (U32 codes), `.scales` and `.biases` (BF16), also for the experts, whose names in the
release have no `.weight`. The number of bits is read from the shapes. A matrix may also stay a float under the release's name.
Embedding, norms, router, hyper-connections, sinks and the indexer stay as released. A marked pack with a `quantization_config` is refused.

A pack can hold one rank's part (`mlx-serve`'s tensor cut metadata). `cutOf` and `partOf` in `config.zig` say what that is: half of the
heads, inner widths and vocabulary, half of the gate and half of the up rows of each expert, and of the Engram tables the rows of the
hash heads for two tokens (rank 0) or for three (rank 1). Both ranks hold the drafter whole, but for `logit_correction.out_proj`, whose
rows are the vocabulary.

## Files

| File | Holds |
|---|---|
| `config.zig` | claim, config, cache layout, the cut for two ranks |
| `plugin.zig` | the table the server calls |
| `src/trunk.zig` | the forward over all layers, load |
| `src/start.zig` | the first layers of the next plain step, begun behind the one before |
| `src/drawn.zig`, `src/chances.zig` | rounds of requests with a temperature, drawn on the two Macs |
| `src/read_once.zig`, `src/latent_sum.zig` | the experts of a prompt's two halves read once, and the sums of latent rows |
| `src/gap.zig` | what a draft round starts before the host has read the one before, with counts |
| `src/forms.zig` | what a round or a step of a few rows does otherwise than the plainest way |
| `src/rows.zig` | whose token each row of a forward is, its place, its rotary angles |
| `src/weights.zig` | reads the pack, cut to one rank |
| `src/streams.zig` | the four residual streams |
| `src/attention.zig`, `src/indexer.zig` | latent attention, and which token groups an indexed layer reads |
| `src/experts.zig` | router, experts, shared expert, dense layer |
| `src/engram.zig` | n-gram hashes, tables and what they add to the streams |
| `src/drafter.zig` | the drafter's forward |
| `src/rounds.zig`, `src/budget.zig` | draft rounds as the server asks for them, and how many guesses the target reads |
| `src/bill.zig` | memory for the server's admission |
| `src/fast/` | Metal kernels. A call outside a kernel's shapes takes the plain path |
| `src/declined.zig` | logs why a call took the plain path |
| `tools/cut.py`, `tools/finish.py` | make the two packs from the release |
| `src/fixture.zig` | the packs the tests build: a tiny one, and one of the release's widths |

## Tests

`MLX_ENABLE_INT8_QMM=0 zig build gpu-test -Dmlx-lib=<dir>` in the plugin's folder runs every test against the server's MLX; the server sets that
variable itself. The kernel tests need a Mac's GPU and skip elsewhere.
