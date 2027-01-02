# Changes of nemochonk_tp

Newest first. Which release holds which version: [the table of releases](https://github.com/thoro/mlx-serve-plugins#which-release-fits-which).

## 0.2.4 to 0.2.13

The model's code of 0.2.3, each built for another server. The tables of the README were measured with 0.2.3. One thing changed, in 0.2.4:

- The library names its version, and the two Macs compare it when the model loads. Before, two different versions of this plugin could pair without an error.

## Changes from 0.2.1 to 0.2.3

- Decode steps no longer overlap. The server has no such switch any more, so `MLX_SERVE_TP_STEP_OVERLAP` does nothing.
- With `--no-vision` the memory of the image tower is not counted.

## 0.2.1

The code of 0.2.0 with one change.

It keeps 8 GB of freed buffers for the next step, where that server gives a pair up to 16. `MLX_SERVE_CACHE_LIMIT` in the environment of both Macs sets another limit.

## Changes in 0.2.0, since 0.1.0

- A prompt pass of fewer than 1,536 rows is no longer halved. Each half read nearly every expert's weights again.
- A pass with an odd number of rows keeps the faster attention kernel. Before, all its rows ran on the older one, about 0.09 ms a row more
  on two M5 Ultra.
