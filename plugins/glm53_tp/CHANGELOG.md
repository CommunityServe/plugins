# Changes of glm53_tp

Newest first. Which release holds which version: [the table of releases](https://github.com/thoro/mlx-serve-plugins#which-release-fits-which).

## 0.4.1 to 0.4.10

The code of 0.4.0, each built for another server. The tables of the README were measured with 0.4.0. One thing changed, in 0.4.1:

- The number of drafts a round checks follows what earlier rounds kept. Those counts are now filed by the result of the round before; until now they were filed by the round's own result. The rule comes from the server's plugin kit.

## 0.4.0

**32 users at once.** Start rank 0 with `--max-concurrent 32`; Mac 2 needs no flag. With 16, as before, requests 17 to 32
wait until an answer has ended. More than 32 is not measured.

Whole waves, prompts included, 0.4.0 against 0.3.1:

| Users | Seconds a wave, 0.3.1 (two loads) | 0.4.0 | Gain |
|---|---|---|---|
| 8 | 18.9 / 19.4 | 17.9 | +6.9 % |
| 16 | 34.9 / 35.1 | 30.5 | +14.8 % |
| 32 | 65.2 / 66.0 | 46.5 | +41.1 % |

0.3.1 ran with 16 places, 0.4.0 with 32. Every user has a Python file of about 5,000 characters written again with one name
changed; 450 tokens a reply, greedy, thinking off, three waves of each width, one load, 27 December 2026. Both ran
on the server `mac-20261227`. The tables of the README are from the server 0.4.0 was built for, with other prompts.

**Memory.** With 32 places and a context of 200,000 the server's peak was 174.8 GB on Mac 1 and 174.7 GB on Mac 2, and at
least 27 % and 26 % of each Mac's 256 GB stayed free. That is with these prompts of 1,100 to 1,800 tokens and
`--prefix-cache-mem 10GB`. 32 long chats at once need more, and that is not measured.

**Words.** One user got the same reply as with 0.3.1 in 8 of 8 cases. With 8 to 32 users, 85 of 168 replies had the words
of one load of 0.3.1 and 82 those of another; those two loads agree with each other in 80.

- In a round of more than 64 rows, the projections that MLX multiplies are cut into pieces of 17 to 64 rows, so a row's part
  there does not depend on how many others are read with it.
- A round of more than 16 rows keeps one recurrent state a request and layer instead of one a row.

## 0.3.1

The code of 0.3.0 with one change.

It keeps 8 GB of freed buffers for the next step, where that server gives a pair up to 16. `MLX_SERVE_CACHE_LIMIT` in the environment of both Macs sets another limit.

## Changes in 0.3.0, since 0.2.0

- Up to 16 requests draft together. Before, four or more wrote without drafts. In a round of more than 16 rows a greedy reply can part from the
  one the request gets alone, where two tokens are nearly equal; one to three requests keep it word for word.
- A prompt's last rows are read in the same pass as the rows before them, and a pass of fewer than 2,048 rows goes whole. Both make a
  conversation's next turn start sooner. They round differently, so a greedy reply can take the other of two nearly equal tokens here too.
