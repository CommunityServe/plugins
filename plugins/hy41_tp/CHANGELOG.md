# Changes of hy41_tp

Newest first. "This version" and "now" mean the version in the chapter's heading. Numbers come from the version or the trial build named beside them, on two M5 Ultra
with 256 GB each. Many of the settings named here are gone: the [README](README.md) has those the plugin still reads.
Which release holds which version: [the table of releases](https://github.com/thoro/mlx-serve-plugins#which-release-fits-which).

## Changes from 0.4.2 to 0.4.3

The same code on our server, built for `mac-20270103a`. That server keeps its working memory for a minute after the last answer, so the next prompt starts sooner:
[the page of the release](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20270103a) has the times.

**The same source builds for the official mlx-serve v27.1.1 too.** What that server's kit lacks is asked for when the library is compiled, and one line of the log names it at load. The library of this release is for our server.

## Changes from 0.4.1 to 0.4.2

Rounds of two to eight users are faster. Whole loads of both versions side by side: [the page of the release](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20270102a).

| Change | 2 users | 4 users | 8 users | Words |
|---|---|---|---|---|
| A round without drafts begins the first four layers of the next one | -0.64 ms of 11.8 | -0.73 ms of 14.5 | -0.92 ms of 20.2 | same |
| An Engram layer of up to 32 rows takes one launch | -0.3 and -0.4 ms of 15.7 and 21.0 | -0.3 and -0.5 ms of 15.7 and 28.7 | nothing sure with prose, -0.2 ms of 38.6 | same |
| Drafts are weighed by round times measured on the pair and by how often the drafter was right | +5.6 % and +1.5 % tokens a second | +3.7 % and +3.8 % tokens a second | as before | other drafts |

Two M5 Ultra, 1 January 2027, load types-164634-a-1. Where a cell has two numbers, the first is prose and the second new code. The +1.5 % is inside the noise.

## Changes from 0.4.0 to 0.4.1

Rounds are faster for small groups, and so is reading long prompts. A row is one token, including a draft that the model checks.

We now choose how to read the cache, multiply weights, pick experts and mix streams according to the number of rows in a round.
For 2 to 4 users, we estimate that a round of up to 8 rows takes 2 to 3 % less time. With 4 users at 17 to 20 rows, the saving is about 9 %.
With 8 users at 17 to 27 rows, it is about 3 to 5 %. We calculated these estimates by adding the time saved by each change measured separately
in the same run on two M5 Ultra Macs (31 December, types-083442-a-1).

At 41 to 64 rows, reading small matrices in BF16 blocks saved 0.27 to 0.31 ms per round of 44 to 48 ms in types-172025-a-1 and 0.53 to 0.55 ms in types-083442-a-1.

### Rounds of 9 to 16 rows

| Change | 2 users, ms a round | 4 users, ms a round | Words |
|---|---|---|---|
| Several 8-bit products now split each sum into more parts and work on all the rows together | -1.94 (-2.09 to -1.81) | -1.62 (-1.75 to -1.46) | Adding the parts in another order in F32 can change the last bit when rounded to BF16 |
| One launch picks the experts and their weights for all the rows | -0.63 (-0.78 to -0.53) | -0.56 (-0.67 to -0.41) | same words |
| Each layer computes the streams a second time instead of reading them back from memory | -1.13 (-1.29 to -0.97) | -1.36 (-1.51 to -1.18) | same words |

Two M5 Ultra, 31 December, load types-064152-a-1, writing new code. The estimates use 262 rounds with two users and 389 with four.
We measured the effect of each change separately within the same load. Parentheses give the 95 % ranges. A minus sign means time saved.

### Reading prompts

A load now chooses passes of up to 8,192 rows where the memory allows it, twice as many as 0.4.0. One user who sends 6,000 new tokens or more gets the first
token about 4 % earlier (31 December, [table of 0.4.0](#prompt-passes-of-at-most-4096-rows)). The larger limit leaves passes of up to 4,200 new tokens unchanged. Beside users who are being
answered passes stay at 2,048 rows. `--prefill-chunk 4096` brings the old width back.

With mac-20270101a a kept chat holds only the rows of its sliding layers that it needs. Before, it held the whole buffer of the pass that wrote it. With 32 agents
most kept chats took 92 MB in place of 183, so more of them fit into `--prefix-cache-mem`. In four minutes with 32 GB the server dropped 10 and 12 of them for
room, 21 with 0.4.0 (loads types-223930-a-1, types-232806-a-1 and types-041857-a-1).

| Change | 500 new tokens, ms | 900 new tokens, ms | Words |
|---|---|---|---|
| Each Mac searches the index for half the rows when the prompt runs in one piece | -3.7 behind 100,000 kept tokens, 0.0 behind 33,000 | -5.1 behind 100,000 kept tokens, -1.3 behind 33,000 | same words |

The Macs share the search from 9 rows and 300,000 scores on. Each row makes one score for every four tokens before it.
Passes in two halves already shared the search.

With 33,200 tokens already cached, we measured each change separately on two M5 Ultra Macs at 191, 255 and 383 new tokens (31 December, types-172025-a-1).
- Sorting one user's expert requests at 129 to 384 rows with one copy of the 4-bit weights saved 1.3, 3.8 and 8.2 ms per prompt, respectively.
- Mixing the eight gates in pairs at 128 to 384 rows saved 2.1, 2.2 and 2.6 ms per prompt, respectively.

## Changes from 0.3.18 to 0.4.0

Faster rounds for many users, faster reading of prompts, and [a second kind of pack, without loss](#a-pack-without-loss). The forms that 0.3.18 could switch
off one by one are always on now. One setting is left, `HY41TP_ONE_EXPERTS`. Both Macs must have
the same build: two different ones end the load with `HY41TP_PluginBuild_Mismatch`.

A row is one token that a pass computes. "Same words" means that the change rounds nothing otherwise.

### Rounds of many users

| Change | Acts | Effect on a round, 95 % range | Words |
|---|---|---|---|
| Products with 3,072 and more outputs use MLX's own kernel | 28 to 128 rows | -3.20 ms (-3.56 to -2.84) ¹ | rounds otherwise |
| Each Mac drafts for half of the users. Before, both drafted for all | 12 users and more | -3.02 ms (-3.43 to -2.62) ¹ | the model checks every draft as before; the drafts themselves may round otherwise (a guess, not tested) |
| Five small matrices a layer are kept as BF16 numbers too, made from the pack's 8-bit codes | 65 to 128 rows | -1.35 ms (-1.86 to -0.90) ¹ | rounds otherwise |
| Attention's keys: four threads copy a row's query, each a part of it | 2 rows and more | -0.70 ms (-1.17 to -0.21) ¹ | same words |
| Attention's keys from BF16 numbers, made from the codes. It takes the place of the line above | 28 rows and more | another -0.76 ms (-1.01 to -0.52) ² | rounds otherwise |
| Long chats: each Mac searches the index for half of the rows | rounds of several users with 300,000 scores or more; a row makes one score for every four tokens before it, so 128 rows reach that behind 9,400 tokens each | -1.18 ms (-1.44 to -0.94) ² | same words |
| Attention's gate runs beside the reading of the caches. Before, it ran in front of it | several users with 32 rows and more; with 3 to 15 rows it cost up to 0.7 ms | -1.68 ms (-1.87 to -1.50) ³ | same words |
| Attention's first products run side by side. Before, each stood behind the other, though none needs another's result | 2 users and more | -1.38 ms (-1.57 to -1.19) ³ | same words |
| Long chats: while the other Mac's half of the index search is on its way, this one works on the gate and on the keys' side of the queries | rounds that share the index search, see above | -1.19 ms (-1.38 to -1.01) ³ | same words |
| The index rows that the next round needs from the caches are copied while the drafter still runs | 5 users and more, with a temperature | -0.75 ms (-0.92 to -0.57) ³ | same words |
| So are the last two tokens of each chat, by which the Engram tables are searched | as above | -0.36 ms (-0.54 to -0.18) ³ | same words |

Two M5 Ultra with 256 GB each, 28 to 32 agents, about 128 rows a round, each change switched in turn within one load.
¹ 30 December, 83.8 ms from one round's begin to the next. ² 31 December, another load, 76.4 ms inside a round.
³ 31 December, a third load with the changes above, 72.3 ms inside a round; the five together -5.34 ms (-5.70 to -4.94).
A switch that changed nothing read -0.30 ms (-0.72 to +0.06) in the first load, +0.14 (-0.09 to +0.35) in the second and +0.02 (-0.15 to +0.19) in the third.

### Reading prompts

| Change | Acts | Words |
|---|---|---|
| **Keys:** attention's keys from BF16 numbers, as above | 28 rows and more | rounds otherwise |
| **Early sum:** the first half of a pass sends its sum over the link before the second half's product with the shared expert | passes in two halves, from 960 rows on | same words |
| **Latent sum:** the Macs add the experts' results before their last product. Up to 0.3.18 they added them behind it. Half the bytes cross the link | passes that run in one piece, from 385 rows on; a lone prompt has them up to 959 | rounds otherwise |
| **In place:** new streams are written over the old ones | 385 rows and more | same words |

Time to the first token in ms, one user behind 33,200 kept tokens, and what each change took off it (least to most of 2 or 3 pairs):

| New tokens | All four off | Keys | Early sum | Latent sum | In place | A switch that changed nothing |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 153 | -1.6 (-2.7 to -0.4) | – | -3.7 (-3.9 to -3.5) | 0.0 (-2.9 to +2.9) | -1.4 (-1.9 to -0.9) |
| 640 | 177 | -0.2 (-2.7 to +3.0) | – | -0.7 (-10.5 to -0.4) | -0.4 (-0.7 to +5.2) | +3.4 (-0.9 to +6.5) |
| 900 | 224 | -3.3 (-4.1 to -2.6) | – | -6.7 (-7.2 to -6.2) | -1.4 (-3.0 to +0.3) | -0.1 (-0.4 to +0.2) |
| 2,000 | 379 | -9.7 (-11.5 to -7.8) | -2.8 (-3.6 to -2.0) | – | -6.0 (-6.1 to +2.5) | -1.4 (-1.5 to -1.4) |
| 4,200 | 769 | -30.3 (-36.2 to -18.6) | -12.3 (-12.3 to -8.6) | – | -17.0 (-23.6 to -10.6) | -7.9 (-11.1 to +5.7) |
| 6,200 | 1,104 | -20.6 (-26.8 to -14.3) | -10.8 (-15.5 to -6.1) | – | -21.2 (-23.7 to -18.7) | +0.2 (-1.5 to +1.8) |
| 16,000 | 2,811 | -77.1 (-80.5 to -73.7) | -38.9 (-40.0 to -37.7) | – | -38.4 (-49.1 to -14.8) | -1.4 (-2.8 to +4.5) |

One load, 31 December, two M5 Ultra with 256 GB each, passes of 2,048 rows. "–": the change does not act at this length. The gains were measured one at a time; nobody has measured their sum.

Also new for prompts, all with the same words and not part of this table: the experts unpack their codes two at a time, one launch serves the experts of passes up to
8,703 rows, the sort of a pass's rows by expert takes one scan, the stream mix is unrolled, and an Engram table joins the streams of several rows in one launch.

### Where 0.4.0 rounds otherwise than 0.3.18

A reply can have other words than with 0.3.18 where two tokens score almost the same. There are four places:

- **From 28 to 128 rows** MLX multiplies the matrices with 3,072 and more outputs. Up to 0.3.18 a kernel of the server did.
- **From 65 to 128 rows** five small matrices are used as BF16 numbers. These are made from the pack's 8-bit codes and rounded to BF16. They are attention's query and cache matrices, the one
  that makes the experts' latent rows, and the shared expert's gate and up.
- **From 28 rows on** attention's keys come from BF16 numbers made in the same way.
- **From 385 rows on, in passes that run in one piece,** the experts' results are added before their last product.

One user who writes alone has at most 8 rows a round, so there only the reading of the prompt rounds otherwise.

### Memory

| More on each Mac than 0.3.18 | GB |
|---|---:|
| The five small matrices as BF16 | 1.2 |
| Attention's keys as BF16 | 0.23 |
| The shared expert whole, for the latent sum | 0.6 |

Sizes are calculated from the pack. The load counts them before it reads the weights. Beside the weights it keeps room for two chats of 1,048,576 tokens, one pass and 20 GB of kept prompts.
Where that does not fit, the 0.6 GB go first and short prompts are read as in 0.3.18. The 4-bit copy of the head goes next. If one Mac has no room for the 0.6 GB, neither uses them. The first two lines are always held.

### Prompt passes of at most 4,096 rows

A load chooses the width of its prompt passes by the free memory, and takes at most 4,096 rows. `--prefill-chunk` names another width; it holds up to 8,192 rows.

The server of 0.3.18 could halve that width by mistake. It asks for the width twice. Before the weights it named the `--ctx-size` of the launch, behind them the model's longest chat, 1,048,576 tokens.
A pass for so long a chat needs more memory. With `--ctx-size 262144` and 80 GB of kept prompts the log said 4,096 rows first and 2,048 behind the weights. The server of this version names `--ctx-size` both times.

One user, nobody writes, one load, 31 December, two M5 Ultra with 256 GB each, 32 GB of prompt store. Milliseconds to the first token:

| Passes of at most | 3,000 new behind 33,200 kept | 4,200 new | 6,200 new | 16,000 new | 36,200 new, nothing kept | 49,200 new, nothing kept |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 rows | 546 | 715 | 1,049 | 2,668 | 5,877 | 7,977 |
| **4,096 rows, the plugin's own choice** | **492** | **674** | **1,001** | **2,520** | **5,550** | **7,529** |
| 8,192 rows, only with `--prefill-chunk 8192` | 499 | 672 | 961 | 2,417 | 5,370 | 7,259 |

One to three prompts a cell behind a kept chat, three or four without one. With `--prefill-decode-share 0` a request that arrives meanwhile waits for the whole prompt, at every width. Beside users who are being answered, passes stay at 2,048 rows.

### A pack without loss

`tools/cut.py --experts lossless` makes a pack with the release's own numbers. [The README](README.md#pack-without-loss) says how to make and start it.

| Part | Stored as |
|---|---|
| Experts | 12 bits a number: sign and mantissa in one byte, the exponent in half a byte. The numbers whose exponent does not fit stand in a list: 47 to 327 in 10,000 in layers 1 to 3, 2.6 and less in all others |
| All other matrices, the head and the drafter | BF16, as in the release |
| Engram tables | FP8 rows with a scale, the same files as in the 4-bit pack. The release's own code rounds each row this way before it uses it |

The load holds the experts once, in 12 bits. The kernels read them so and make the BF16 numbers inside each launch. Both Macs need the same kind of pack; two kinds end the load with `HY41_PACK_KIND_Mismatch`.

**How near it is to the original.** 1,014 places of two texts, each asked as a prompt of its own. The original ran in F32 with the code of Hugging Face:

| | Without loss | 4 bits |
|---|---:|---:|
| Same best token as the original | 97.5 % | 94.1 % |
| Distance from the original's chances, mean of 190 places (KL, nats) | 0.015 | 0.057 |
| The same, median | 0.0024 | 0.0136 |

The pack without loss is nearer at 169 of the 190 places. Its rest comes from rounding in the arithmetic: the Macs compute in BF16 where the original ran in F32.

**What it costs in speed.** Two M5 Ultra with 256 GB each, 31 December, trial builds between 0.3.18 and 0.4.0, 20 GB of kept prompts, one load a column:

| Tokens a second | Without loss | 4 bits |
|---|---:|---:|
| One user, plain | 62.3 | 118.2 |
| One user, new code / copied code / prose, mean of six answers | 115 / 240 / 62 | 189 / 420 / 116 ³ |
| 32 users while all write, new code / prose | 876 / 564 | 1,307 / 866 ³ |

| Time to the first token, ms | 500 | 1,000 | 2,000 | 3,000 | 4,200 | 6,200 |
|---|---:|---:|---:|---:|---:|---:|
| Behind 33,000 kept tokens, without loss | 229 | 318 | 489 | 660 | 855 | 1,301 |
| Behind 33,000 kept tokens, 4 bits | 163 | 258 | 415 | 578 | 785 | 1,161 |
| New prompt, without loss | 206 | 294 | 455 | 620 | 829 | 1,249 |
| New prompt, 4 bits | 148 | 229 | 383 | 561 | 760 | 1,132 |

³ Version 0.3.18, its release load of 30 December.
Times are the median of 5. The six answers of one user come from another load of the pack without loss. In that load the first token came 2 to 5 % sooner at five of the six lengths behind kept tokens,
and 1,244 ms at 4,200, because one launch did not yet serve so long a pass. Agents were not run with this pack. The keys, the early sum, the writing in place, the shared index search and a quicker choice of one user's next token came later and are not timed on it.
The latent sum is not used here: it would take 1.1 GB on each Mac.

**What it costs in memory.** 155.17 GB on each Mac's disk. In memory the weights take 154.8 GB, and the load counts 88.6 GB for two chats of 1,048,576 tokens, a pass and 20 GB of kept prompts, together 243.3 of the 257.7 GB
that the GPU may hold. With 32 short chats and one kept chat of 33,000 tokens the peak was 180 GB in one load and 185 GB in another.

## Changes from 0.3.17 to 0.3.18

Changes for long chats and for reading. Words stay the same, but passes of 960 to 1,535 rows run in halves now and round as two passes do. Two M5 Ultra with 256 GB each, each change switched in turn within one load. The first three with 32 agents (95 % range), the others with one user, 2 to 4 pairs a size (least to most):

| Change | Effect |
|---|---|
| The host works out which rows of a long chat a round's drafts read, where the GPU took six small launches a request and layer (`HY41TP_HOST_PLACES=0`) | -1.8 ms of a round of 89 (-2.3 to -1.5) |
| Both halves of a prompt pass read the experts in one launch (`HY41TP_READ_ONCE=0`) | -16.7 ms of a pass of 412 with 1,536 to 2,560 rows (-19.2 to -14.1) |
| Prompts read the experts' 64-input copy (`HY41TP_PROMPT_BLOCKS=0`) | -11.9 ms of the same pass (-14.4 to -9.5), -9.4 of 235 with 385 to 1,535 rows (-12.1 to -6.9) |
| Behind 32,768 tokens and more each Mac searches the index for half the rows (`HY41TP_INDEX_SHARE=0`) | first token of 4,000 new tokens behind 100,000: -31 ms of 793 (-36 to -29); behind 33,200 -11 of 780 for 4,200, -6 of 411 for 2,000 |
| The experts are held once, not twice (`HY41TP_ONE_EXPERTS=0`) | 42 GB less on each Mac; speed [below](#less-memory-the-experts-held-once) |
| Halves from 960 rows on, not 1,536 (with `HY41TP_READ_ONCE`) | -9 ms of 229 for 1,000 new tokens (-9 to -4), -10 of 289 for 1,200 behind 33,200 (-12 to -8) |

Groups of five or more requests also use the following changes by default.
The [switches for larger groups](#rounds-of-five-or-more-requests) work independently.

| Form | What changes | Effect on words |
|---|---|---|
| `mix_unroll` | The stream mix reads pairs of columns and unrolls its inner loop. | Same words |
| `two_parts` | From 17 requests on, the GPU runs each stage of the attention calls side by side. | Same words on its own |
| `few_splits` | From 28 rows on, fewer groups of threads share each attention sum. | Rounding can change |
| `short_path` | More threads share the work of writing the KV rows and combining attention sums. | Same words |
| `wide_router` | The matrix units read the router weights in BF16 and accumulate in F32. | Rounding can change |
| `drafter_behind` | When every request samples, the drafter draws the next drafts while the server hands out this round's tokens. | The words for a seed can change. Each draw keeps the model's probabilities. |
| `step_prices` | From 9 requests on, draft counts and rests use the cost of each tile and the length of the chats. Draft chances follow how often guesses stay. `HY41TP_STEP_PRICES=0` on either Mac restores the old rule on both. | The words for a seed can change. Measured gains in tokens per second of round time (95% intervals) for prose and new code respectively were +14.8% (11.6 to 18.6) and +2.2% (−0.8 to 5.8) at 16 requests, +7.4% (1.9 to 12.2) and +3.2% (0.7 to 5.6) at 28. With 32 agents the change was +0.2% (−2.6 to 3.3). |

### Prompt passes

A pass of 960 rows and more runs in two halves, and up to 2,560 rows both read the experts in one launch. `HY41TP_READ_ONCE=0` on either Mac gives each half
its own launch again, on both, and passes are cut from 1,536 rows on only; the log then says so. Each half keeps its attention, router and last expert product. If a kernel declines, the
halves launch their experts apart, with the same order of sums on the link.

The sorted experts of a prompt read the weights in the same 64-input blocks as the rounds. Where a load holds the experts twice, `HY41TP_PROMPT_BLOCKS=0` goes
back to the other copy; each Mac decides for itself. Words stay the same with both.

Behind a long chat the two Macs share the search of the index. `HY41TP_INDEX_SHARE=0` on either Mac turns that off on both.
The pass must be split in two and begin with at least 32,768 tokens in the cache. In each part, the first rank picks groups
for the first half of the rows and the second rank for the rest. They exchange the selected group IDs before reading attention.
Both ranks keep every cache row. The last layer reads a single query as usual. Writing rounds and unsplit passes stay local.

### Less memory: the experts held once

A load holds the 4-bit experts once, as 64-input blocks. Earlier versions held them as rows too, 41.8 GB more on each Mac.
`HY41TP_ONE_EXPERTS=0` on both Macs brings the second copy back, where it fits beside two contexts of 1M tokens and 20 GB of kept prompts. Words stay the same.
If the two Macs differ, the load ends with `HY41TP_ONE_EXPERTS_Mismatch`.

Two M5 Ultra with 256 GB each, up to 32 short chats, one load each: the peak went from 131.9 to 89.7 GB. A round took 0.23 ms longer of 15.2 for two users who
write prose (95 % range 0.08 to 0.40) and 0.39 ms longer of 18.1 for four (0.16 to 0.61). One user, new code for two and four, and eight users showed no clear difference.
That was with the readers of the last version. The new ones for one to eight rows read the blocks in runs of 16 output rows: for four users 0.43 ms less a step, worked out from
times of the kernels alone.

### The settings of 0.3.18

One request's greedy plain step waits for the GPU once, and the first four layers of the next step run behind it. The replies stay the same.

| `HY41TP_START` | |
|---|---|
| unset, or `4` | on |
| `0` | off; the log says so at load |
| anything else | off; the log says at load that the value is unknown |

It needs a server that knows `NativeDrafter.plain_rounds`. A library built for any other never does it, and says so when it loads. An older server that loads
this library does not say that it is older. So the log of the first Mac has one line when 32 steps of one row have come as forwards and the server has not
asked for `plain_rounds` until then. A newer server does not ask for requests with penalties, a grammar or log-probabilities: if only such came, the line means nothing.

It works only if both Macs have it on, otherwise neither does it. With it each request ends with a `[start]` line in both logs at the level `debug`: the
plain steps, and how many of them were begun early, taken and thrown away. Another request's prompt between two plain steps throws the begun layers away.

A request with a temperature takes the same steps where the server knows `NativeDrafter.plain_sampled`: the server's sampler picks from the whole row, and
the replies for a seed stay the same. The Macs exchange the row and the token, where a greedy step exchanges 8 bytes or 16. `HY41TP_SAMPLED=0` switches that off;
it is read when the model loads, on the Mac that takes the requests.

#### Steps and rounds of a few rows

`HY41TP_ROWS_ROUTER`, `HY41TP_ROWS_PRODUCTS`, `HY41TP_ROWS_HANDOVER`, `HY41TP_ROWS_WAIT`, `HY41TP_ROWS_TWICE`, `HY41TP_ROWS_EXPERTS` and `HY41TP_DRAFT_PICKS` are on unless they are set to anything but `1`. All
switches of this kind are read when the model loads, and a form runs if both Macs have it on. The log says at load which ones are off. At the level
`debug` each request ends with a `[rows]` line that counts the passes of 2 to 8 rows and what they launched.

#### The wait between two draft rounds

One to four requests with drafts. The GPU no longer waits while the server reads the drafts or the picks:

| Off with | |
|---|---|
| `HY41TP_ROUND_START=0` | the next round starts, and runs layer 0, before its drafts are read. The rows are picked while layer 0 runs |
| `HY41TP_DRAFT_BEHIND=0` | the drafter runs behind the trunk. The GPU counts the accepted drafts itself |

The first works with a temperature too, the second does not: there the server draws the tokens and says which drafts stay. With five or more requests in a
round neither does anything. A round of fewer than 8 rows computes layer 0 with all 8 and rounds there as 8 rows do, so its words can differ from those
with the first one off. The second changes no word.

A form runs if both Macs have it on. The log says at load which ones are off. At the level `debug` each request ends with a `[gap]` line in both logs, and the load
with the sum:

- `begun`, `taken`, `thrown`: rounds whose layer 0 was handed over early, and what became of it. `ahead`: how many of them before the drafts were ready.
- `cut`, `rows`: rounds that went on with fewer rows after layer 0, and how many rows that dropped.
- `drafted`, `read`, `unread`, `left`: drafter passes begun behind the trunk, those used, those let go, and rounds that had to draft the old way.

#### Rounds of five or more requests

Both Macs read these variables at load. Unset or `1` enables a form. Set it to `0` on either Mac to turn it off on both.

| Off with | When it runs |
|---|---|
| `HY41TP_HOST_PLACES=0` | Rounds with drafts where a chat is over 2,048 tokens and the host has already read the picks; groups of one to four mostly draft before that |
| `HY41TP_MIX_UNROLL=0` | Stream mix from 17 rows on, with 3,072 columns and 4 or 16 slices |
| `HY41TP_TWO_PARTS=0` | More than 16 requests when all parts can use the attention kernels |
| `HY41TP_FEW_SPLITS=0` | At least 28 rows read together, for attention calls with several requests and up to 128 rows each |
| `HY41TP_SHORT_PATH=0` | KV rows at 17 to 384 rows, and attention output at 9 to 128 rows with several requests and 1, 2, 4 or 16 splits |
| `HY41TP_WIDE_ROUTER=0` | 33 to 384 rows with BF16 router weights and inputs |
| `HY41TP_DRAFTER_BEHIND=0` | 5 to 32 requests with a temperature, with `HY41TP_DRAWN` active and the drafter working |

The server can read a prompt between rounds. Each request keeps only its own drafts until it moves on or releases its slot.
With `MLX_SERVE_DIAG=round-gaps`, both ranks log a `[hy-round]` line per sampled group. Its `ahead` count gives the number of requests using drafts drawn at the previous round's end.

## Changes from 0.3.16 to 0.3.17

**Requests with a temperature are drafted from the drafter's own chances, no longer with its best word.** `HY41TP_DRAWN=0` on one Mac turns it off on both.
Two M5 Ultra with 256 GB each, 30 December, temperature 1.0 with thinking, no filter, old and new form in turn within one load, tok/s of all writers:

| | Before | Now | Gain, 95 % range |
|---|---|---|---|
| 28 users, new code | 626 | 811 | +29.5 % (27.9 to 31.1) |
| 28 users, prose | 641 | 697 | +8.8 % (6.1 to 11.4) |
| 1 user, new code | 119 | 129 | +8.5 % (4.3 to 13.5) |
| 1 user, prose | 116 | 116 | +0.5 % (-0.9 to +2.6) |

- A switch that changed nothing read +0.6 % with 28 users and +0.7 % (-1.0 to +2.4) with one. Groups of 2 to 19 users and other temperatures were not measured.
- One user's figures cover the whole reply, also its stretches without drafts: 58 % of the time on code, 80 % on prose.
- It needs a temperature and no `top_p`, `top_k` or `min_p`. One request with a filter sends its whole group the way of 0.3.16. Greedy requests are as before.
- Every word keeps the model's own chances: the plugin checks a draft against them, replaces a refused one from the difference and draws the word behind the
  last draft from the model. **The words for a seed change** against 0.3.16.
- For one to four such users the first layer starts before the drafts are read and the drafter behind the trunk, as for greedy requests.

The drafter now draws and checks drafts in fewer Metal launches, which can change the words for a seed.
Set `HY41TP_DRAW_FUSED=0` on either Mac to use the previous draw on both.

| Users | 1, new code | 1, prose | 4 | 16 | 28 |
|---|---|---|---|---|---|
| A round, ms | 19.9 | 20.3 | 34.8 | 60.5 | 65.4 |
| Fewer launches, ms | -1.17 | -1.28 | -1.38 | -1.91 | -1.02 |
| A switch that changed nothing, ms | 0.00 | +0.04 | 0.00 | -0.10 | -0.15 |

Measured on two M5 Ultra on 30 December: 19,572 rounds in one load, temperature 1.0 with thinking, compared between rounds of equal rows. The tokens a second
of this run moved by +0.7 to +2.9 %, less than its noise.

## 0.3.16

The same code as 0.3.15, built for the server [`mac-20261230a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230a). Use it only with that server.

## 0.3.15

The same code as 0.3.14, built for the server [`mac-20261229d`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229d). Use it only with that server.

## 0.3.14

The same code as 0.3.13, built for the server [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c). Use it only with that server.

## Changes from 0.3.12 to 0.3.13

Draft rounds of 1 to 4 users and steps of 2 to 8 rows take less time. Two M5 Ultra with 256 GB each, 28 December, new code and prose, greedy, measured in trial
builds with a switch for each part, not in this version. µs a round or step saved, in brackets the standard error where it was worked out:

| Part | Off with | 1 user, drafts | 4 users, no drafts | Words |
|---|---|---|---|---|
| A round's first layer starts before its drafts are read | `HY41TP_ROUND_START=0` | 356 | – | rounds of fewer than 8 rows can differ |
| The drafter runs behind the trunk | `HY41TP_DRAFT_BEHIND=0` | 270 | – | same |
| The router, its pick and the weights in one launch | `HY41TP_ROWS_ROUTER=0` | not measured alone | 668 | same |
| Every 8-bit product of 2 to 8 rows by one vector kernel | `HY41TP_ROWS_PRODUCTS=0` | 1,507 (151) | 396 | another rounding |
| The new streams are made twice, not read back | `HY41TP_ROWS_TWICE=0` | 605 (37), 682 (42) | 483 | same |
| A block's drafts are picked in fewer launches | `HY41TP_DRAFT_PICKS=0` | 277 (15), 259 (16) | – | same |
| The launch that reads the Macs' sum waits for it itself | `HY41TP_ROWS_WAIT=0` | 230 (15), 231 (8) | 196 | same |
| The GPU gets the first layer and every fourth, not each | `HY41TP_ROWS_HANDOVER=0` | 70 (13), 59 (19) | 57 | same |

- Two numbers in a cell are two windows. A switch that changed nothing read -18 (19) and +34 (9) in them, and 0 with 4 users (95 % range: -44 to +44).
- The first two parts together saved 626 µs a round with one user, and 823 with two users on code. Three and four users were not measured with them.
- What all parts give together is not measured. In the trial builds each group ran without the other.
- **One part of no measured use:** the experts of 5 rows of one request on the vector units (`HY41TP_ROWS_EXPERTS=0`), -35 µs a round of 5 rows with a standard error of
  143. Another rounding.
- **Words can change.** With `HY41TP_ROWS_PRODUCTS` a product of 2 to 8 rows gives each row the number it gets alone. In 0.3.12 it took MLX's kernel for few rows (2 to 5)
  or the matrix unit (6 to 8). Where two tokens score almost the same, the other one can win. The error against exact sums is at most 5 % above the
  matrix unit's. One user's plain steps and passes of more than 8 rows keep their numbers.
- **A request with a temperature** takes one user's plain steps with one wait too, and the next step's first layers behind it (`HY41TP_SAMPLED=0`). Such a step
  took 8.61 ms, worked out from whole replies of a trial build. The replies for a seed stay the same.

Which requests take what by default:

| | 1 user, greedy | 1 user, temperature | 2 to 4 users | 8 and more |
|---|---|---|---|---|
| `HY41TP_ROUND_START` | yes | yes | yes | no: 5 users and more are not measured |
| `HY41TP_DRAWN` | – | yes, without a filter | with a temperature and without a filter | the same |
| `HY41TP_DRAFT_BEHIND` | yes, but for the few rounds where a text passes 2,048 tokens | with `HY41TP_DRAWN`; else no, the server says which drafts stay | the same | no |
| `HY41TP_DRAFT_PICKS` | yes | yes | no: it serves one block of drafts | no |
| `HY41TP_ROWS_…` | rounds of 2 to 8 rows | rounds of 2 to 8 rows | rounds and plain steps of 2 to 8 rows in all | plain steps of 8 users; no more rows |

A round is counted by the rows that go on behind layer 0. No two parts exclude each other: a test runs all of them in one round.

## Changes from 0.3.11 to 0.3.12

Small faults, found by reading. No speed was measured.

- One Mac alone: if the next plain step broke off inside its layers, the picks of the layers that ran stayed behind, and the next request could draft from
  them. Its words were right, since the model checks every draft, but fewer drafts were kept. Two Macs end the link there.
- The load makes one row's kernel for the experts' second product in every form the pack has. Before, it stopped at the first expert layer, and with
  a pack whose layers differ a reply waited for Metal's compiler.
- The log says at load if `HY41TP_START` is `0` or has an unknown value, and once if the server sends plain steps without asking for `plain_rounds`.

## Changes from 0.3.10 to 0.3.11

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved, in brackets the 95 % range:

| Part | Chat of about 62 tokens | About 4,000 tokens | Words |
|---|---|---|---|
| The query's product where a layer begins with five rows, by 256 threads a group in place of 64 | 50 (35 to 65) | 42 (23 to 62) | same |

It was measured in a trial build with a switch, not in this version. More than one row in a step does not take it.

A reader's findings in 0.3.9:

- A head whose scales or biases are F32 loads. Before, the load ended with `WeightLayout` where the memory had room for the head's second copy.
- With `HY41TP_START=0` on one Mac only, each plain step began a whole pass of the drafter that nobody read. Now none does.
- The load makes the greedy pick's kernels too. The server's warm requests do not run again for a new build of this plugin.
- One Mac alone keeps a token whose next step cannot begin. Two Macs still end that request.
- `HY41TP_START=1` and `2` are gone. `0` is off, unset and `4` are on, anything else is off.
- `MLX_SERVE_REF` names a server with `NativeDrafter.plain_rounds`. A library built without it says so at load.

## Changes from 0.3.9 to 0.3.10

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Chat of about 62 tokens, 300 written | About 4,000 tokens, 300 written | Words |
|---|---|---|---|
| The experts' second product, a kernel with its sizes as constants | 31 (8 to 55) | 36 (17 to 55) | same |
| Attention's last launch, a kernel for each number of splits from 1 to 7 | 35 (26 to 44) | not used there | same |
| Past 2,048 tokens: an indexed layer's index row is made beside the launches in front of its picks | not used there | 49 (40 to 57) | same |

In brackets the 95 % range. It was measured in a trial build with one switch for each part, not in this version.

The load makes these kernels, so no reply waits for Metal's compiler, and logs how many and how long it took. Where one cannot be made the load says so, and
one user's steps take the kernel they took in 0.3.9. The last layer of a prompt goes on with one row and has the first part too.

Several users in one step, rounds with drafts and prompts otherwise have more than one row and none of the three parts: they take what they took in 0.3.9.

## Changes from 0.3.8 to 0.3.9

One user's steps without drafts in a chat of up to 448 tokens, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Saved | 95 % range | Words |
|---|---|---|---|
| Attention's last launch for reads of 1 to 448 tokens too, which took an older and slower one | 207 | 196 to 218 | same in 136 of 136 replies |

With the three parts of 0.3.8 a step takes 8.256 ms where it took 8.541 without all four, 121.1 tok/s for one user. It was measured in a trial build with prompts of
about 62 tokens and 300 written, not in this version. Behind more than 448 tokens a step takes what it took in 0.3.8.

The bound of the head's second copy now has room for numbers so small that the GPU takes them for zero. No text's rows come near that.

No reply should change against 0.3.6, for the reasons given below for 0.3.8.

## Changes from 0.3.7 to 0.3.8

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Short chat | Behind 1,900 tokens | Words |
|---|---|---|---|
| The token from a second copy of the head with the upper four bits of its codes: only the columns that can still win are scored in full | 62.9 (50.1 to 75.7) | 61.9 (50.8 to 72.9) | same |
| Attention's last launch asks for the sums it joins before it knows their weights, from 449 tokens on | – | 61.0 (40.9 to 81.2) | same |
| An indexed layer's index row beside the reads of the cache, no longer in front of them, up to 2,048 tokens | 23.1 (4.6 to 41.6) | 11.3 (2.5 to 20.1) | same |
| All three | 86.3: 8.546 → 8.460 ms | 137.5: 8.649 → 8.512 ms | same in 256 of 256 replies |

In brackets the 95 % range. It was measured in a trial build that already had the router of 0.3.7, not in this version.

- **The head's second copy** takes 93 MB on each Mac and is part of what the server counts as weights. The load makes it and says how long that took. Where it does not
  fit, the load says `no_room` and every token comes from the whole head as before. Steps of more than one row, sampled replies and Macs without the matrix unit
  use the whole head too.
- **No reply should change against 0.3.6.** The parts of 0.3.7 and 0.3.8 choose and add the same numbers in the same order. The kernel tests compare every word
  with the launches they take the place of, and 256 of 256 replies in the trial build were the same with the parts on and off. A column of the head is
  left out only where a bound that holds for every row says that it cannot win. One exception, not seen in any reply: a router's key that is no number (0.3.7).

## Changes from 0.3.6 to 0.3.7

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Saved | 95 % range | Words |
|---|---|---|---|
| The router's 16 experts by two rankings, not in 16 rounds, and their weights in a launch beside the experts' first products | 82 | 68 to 96 | same |

It was measured in a trial build, not in this version. A router's key that is no number now counts as the lowest; that came after the measurement.

## Changes from 0.3.5 to 0.3.6

One user's steps without drafts are faster once more. Two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved by each part:

| Part | Saved | 95 % range | Words |
|---|---|---|---|
| What an Engram table adds to the streams, made of its products in one launch | 240 | 219 to 262 | same |
| The hashes of a token and the rows they read of all Engram tables in one launch | 66 | 48 to 83 | same |
| The two products of a layer that go to the link tell the CPU themselves that they are done, without a launch of MLX's behind each | 31 in a short chat, 84 behind 1,815 tokens | | same |
| The launches that read the ranks' sum wait for it themselves, without a launch of MLX's in front of each; a layer's first two products are in one launch with the streams' mix, so that one launch reads the sum | 218 in a short chat, 216 behind 1,815 tokens | 200 to 237 in the short chat | same |

Each was measured in a trial build, not in this version, and they need not add up.

The last two need a server whose MLX has the patch `mlx-metal-fence-inside`, a library built with that server's kit, and `MLX_METAL_FAST_SYNCH=1` when the server
starts. `mac-20261228` does not have the patch: MLX's launches run there as before. The load says in the log whether MLX has it, and the end of each reply of
32 plain steps says how many sums crossed so: `inside the launches: of O sums in S steps N rung for, M waited for`, once with a warning where under half did.
Behind it stands the longest wait of a launch since the last such line, whichever request it was for.
A launch that waits some seconds for a sum gives up: then the server sends nothing more over the link, ends its requests with an error and exits.

## Changes from 0.3.4 to 0.3.5

One user's steps without drafts are faster again. Two M5 Ultra with 256 GB each, 27 December, greedy, µs a step saved by each part:

| Part | Saved | Words |
|---|---|---|
| The router of 512 experts in 64 groups of threads | 272 | same |
| The first two products of a layer's attention run beside the launch that makes their input, from the five rows it is a sum of | 154 to 199 | **other rounding** |
| A sublayer's streams are made twice and not read back | 176 | same |
| Attention's last product in a shorter kernel for reads of 449 to 2,048 tokens | 133 for those of more than 512 | same |
| Four layers of the next step begin before the server has read the token, where 0.3.4 began one | 122, on a server that sends a step's message past the queue of the link | same |
| The logits straight from BF16 scales, the Engram rows of both tables in one launch, an indexed layer's query norm inside the product behind it, the pick in one launch on each side of the link | 55, 45, 42, 25 | same |
| An Engram layer's products beside earlier launches | 14, inside the noise | same |

Each was measured in a trial build, not in this version, and they need not add up. The launches also come in another order, with fewer waits between them.
Beside the same step in F32 the five rows' error is 0.59 to 0.93 of the one before. A greedy reply can differ from one of 0.3.4.

Both Macs need the same version: the order of the link's calls changed.

## Changes from 0.3.3 to 0.3.4

One user's steps without drafts are faster. Two M5 Ultra with 256 GB each, 27 December, milliseconds a step, each change switched on and off within one load:

| Change | ms a step | 95 % range | Words |
|---|---|---|---|
| The router, its picks and their weights in one launch, from BF16 weights | -0.42 | -0.44 to -0.40 | same |
| Attention's two products beside the reads on the vector units | -0.32 | -0.37 to -0.28 | **other rounding** |
| A step's layers go to the GPU four at a time | -0.20 | -0.24 to -0.17 | same |
| A window layer's query norm inside the product behind it | -0.05 | -0.06 to -0.05 | same |

- The next plain step begins before the server has read the token of the one before: 13.03 -> 12.56 ms a step, one load each. This needs a server that knows
  `NativeDrafter.plain_rounds`, which `mac-20261228` does not. `HY41TP_START=0` switches it off.
- A greedy reply can differ from one of 0.3.3, one with drafts too: a round that reads one row, and the last layer of a prompt, take the kernels of one row.
- The routers are held in F32 and in BF16: 129 MB more a Mac.

## Changes from 0.3.0 to 0.3.3

For the server [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228). Use it only with that server.

- A draft round of many requests reads up to 384 tokens, 192 before.
- The search for the older tokens that a long conversation attends to takes less time.
- Pieces of 193 to 384 tokens, of a prompt too, go through the experts' kernels for small steps, so replies can differ from those of 0.3.0.
- A prompt's last token is read in the pass before it and no longer alone, and the server no longer copies a kept conversation for the next turn. Both are
  always on. Milliseconds to the first token of a new message, drafts off, the middle of 5 sends, one load each.
  Before is a build without both, on the server `mac-20261227`, 26 December; now is 0.3.3 on `mac-20261228`, 27 December:

  | New tokens | nothing kept, before | now | 8K kept, before | now | 131K kept, before | now |
  |---|---|---|---|---|---|---|
  | about 500 | 174 | 154 | 189 | 164 | 263 | 194 |
  | about 1,000 | 265 | 242 | 289 | 254 | 366 | 286 |

- A pack is claimed by its marker file `mlx-serve-hy41_tp.json`. A pack made before 0.3.2 needs an empty `{}` under that name in its folder on both Macs.

### Speed, 1 to 32 users, 0.3.0 → 0.3.3

<!-- numbers-hy41 -->

While all users write, tok/s of all together, 0.3.0 → 0.3.3:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 → 171 | 243 → 247 | 353 → 366 | 534 → 550 | 782 → 828 | 1,185 → 1,213 |
| code_edit | 360 → 359 | 552 → 560 | 776 → 814 | 1,183 → 1,185 | 1,641† → 1,751† | 1,560† → 2,247† |
| prose | 78.0 → 81.3 | 137 → 137 | 224 → 224 | 305 → 307 | 496 → 498 | 744 → 759 |
| prose, no drafts | 76.3 → 76.2 | – | – | – | 490 → 491 | – |

Whole waves, prompts included, tok/s of all together, 0.3.0 → 0.3.3:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 → 171 | 228 → 224 | 307 → 326 | 465 → 478 | 642 → 682 | 921 → 997 |
| code_edit | 360 → 359 | 431 → 442 | 510 → 539 | 596 → 630 | 688 → 733 | 699 → 791 |
| prose | 78.0 → 81.3 | 135 → 135 | 215 → 218 | 291 → 296 | 459 → 470 | 662 → 696 |
| prose, no drafts | 76.3 → 76.2 | – | – | – | 454 → 466 | – |

- Greedy, drafts on where nothing else is said. Tokens a reply: 400; 1,200 where † stands, in a run of its own.
- The fastest wave of a point lay up to 40 % (before) and 34 % (now) above its slowest. Read smaller differences as none.

<!-- /numbers-hy41 -->

<!-- long-hy41 -->

Seconds to the first token, one user, 0.3.0 → 0.3.3:

| | 500 | 8K | 32K | 128K |
|---|---|---|---|---|
| A new prompt of this length | 0.173 → 0.153 | 1.54 → 1.51 | 5.98 → 5.94 | 25.6 → 24.9 |
| 500 new tokens behind a kept chat of this length | – | 0.176 → 0.153 | 0.187 → 0.153 | 0.254 → 0.164 |

<!-- /long-hy41 -->

Prompts of 256K and 512K tokens were last measured for [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227).

### Memory, measured with 0.3.3 and older versions

- Peak of a version that held the experts twice, context 1,048,576, on the server of `mac-20261228`: two conversations of 998,368 tokens each, answered at the
  same time, took 156.7 GB on the first Mac and 156.6 GB on the second. The least free memory was 34 % and 28 %, nothing was swapped out and no request was refused.
  With 0.3.0 on the server of `mac-20261226` the same took 190.6 GB and 173.6 GB.
- Peak without it (builds before 0.3.0): 87 GB with a prompt of 131,000 tokens, 129.5 GB with one of 1,040,000 tokens. Three hours of serving with a context
  of 1,048,576, 32 requests at once and a prompt cache of 32 GB peaked at 126.8 GB.

## Changes from 0.2.0 to 0.3.0

- 4-bit experts are held a second time in the order in which the matrix unit reads them, where the memory allows it (above).
- The kernels for 8-bit matrices are compiled at load. Before, the first rounds of several users waited for them.

Tokens a second of all requests together, two M5 Ultra with 256 GB each, context 262,144, one load each on 26 December:

| | First to last token, 0.2.0 | 0.3.0 | While all run, 0.2.0 | 0.3.0 |
|---|---|---|---|---|
| Write a piece of code again, 1 request | 297.1 | 311.2 | 297.1 | 311.2 |
| the same, 4 at once | 480.7 | 500.2 | 723.1 | 769.7 |
| the same, 16 at once | 652.6 | 694.9 | 1,503.9 | 1,699.4 |
| Prose, 1 request | 76.4 | 79.6 | 76.4 | 79.6 |
| the same, 4 at once | 215.0 | 216.7 | 223.4 | 224.4 |
| the same, 16 at once | 432.1 | 458.0 | 467.9 | 496.8 |
| Prose without drafts, 1 request | 76.4 | 76.4 | 76.4 | 76.4 |
| the same, 4 at once | 215.9 | 216.0 | 222.0 | 222.2 |
| the same, 16 at once | 429.1 | 454.7 | 463.6 | 489.8 |

- One prose request with drafts kept 1.65 tokens a round, 1.53 with 0.2.0, so the two did different work.
- Greedy replies can differ from those of 0.2.0: 27 of 32 code replies were the same with 16 at once, none of the prose with drafts.
- Four prompts of 7,402 to 7,951 tokens had their first token after 1,437 to 1,547 ms, 1,442 to 1,556 with 0.2.0: no difference.
- The peak in this run was 129.5 GB on one Mac and 129.2 GB on the other, 87.8 and 87.5 GB with 0.2.0.

One conversation that grew to 998,368 tokens, context 1,048,576, with 0.3.0:

| Tokens in the conversation | New tokens read | Tokens a second |
|---|---|---|
| 498,740 | 498,740 | 3,677 |
| 748,502 | 249,763 | 2,081 |
| 998,368 | 249,867 | 1,567 |

## Changes in 0.2.0

- A new prompt is read faster: its passes go through in two halves, so that one half computes while the other's sums cross the link.
- A draft round of many requests reads up to 192 tokens, 128 before.
- A group whose drafts do not pay waits twice as long after each try that fails, up to 128 rounds.

Milliseconds to the first token, two M5 Ultra with 256 GB each, one load each on 26 December:

| New tokens of a prompt | 0.1.0 | 0.2.0 |
|---|---|---|
| 8K | 1,693 | 1,475 |
| 32K | 6,551 | 5,823 |
| 128K | 27,556 | 24,457 |
| 2,000 more in a conversation | 487 | 459 |

16 requests at once that write code again: 603 and 655 tokens a second.

### `--prefill-decode-share 0`

`--prefill-decode-share 0` lets a prompt that arrives beside running answers go in passes of 2,048 tokens, 1,024 without it. With 4 users the first token came
after 1,264 ms on average, 1,824 without it. The cost: a running answer paused for up to 528 ms, 346 without it, and was 20 % slower beside prompts. Leave the flag
out if steady output matters more. One user alone sees no difference. Measured with 0.2.0 on two M5 Ultra, one load each.

## 0.1.0

This table is from 0.1.0. Two M5 Ultra with 256 GB each, experts at 4 bits, drafter on, greedy, up to 400 tokens a reply, one run each. Tokens a second of all requests together, from
the first token to the last:

| Requests at once | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| Write a piece of code again with type hints | 405 | 487 | 573 | 624 |
| Prose | - | 210 | - | - |

- The code task repeats much of its prompt, which suits drafts. Prose gains little from them.
- A prompt of 58,845 tokens was read in 12.4 s.
- An earlier build read new prompts of 8,056 / 32,507 / 131,209 / 524,700 / 1,039,904 tokens at 4,730 / 4,802 / 4,552 / 3,286 / 2,205 tokens a second.
- 15 minutes of mixed requests from up to 40 clients: 666 replies, none failed.
