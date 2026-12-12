# `startlux`

Typed decisions from **StartLux-Decision Instant** packs on mlx-serve's `POST /v1/decisions` (and `/v1/systemone`):
`choice`, `noul` (yes/no, also `bool`) and `score` questions about a state, answered with calibrated probabilities.

The plugin holds no model code. The pack's trunk is mlx-serve's own `qwen3_5`, which the plugin gets through
`Host.model_claimant` and runs with `Forward.bidirectional`: the full-attention layers read the prompt both ways, as
the Instant packs were trained, while the Gated DeltaNet layers stay causal. The prompt, the read-out from the letters
A to Z, the knock-out of choice lists over 26 options, the extra "None of the above" option and the confidences are a
port of the reference package (`startlux_decide`, Apache-2.0).

## Packs

- StartLux-Decision v1.1 **Instant** MLX packs (`decision_config.json` with `"prompt_attention": "bidirectional"`),
  e.g. `StartLux-Decision-v1.1-9B-Instant-MLX-8bit`. The weights are CC BY-NC 4.0.
- Torchcast Decision packs (`prompt_format` in `decision_config.json`) are refused by name: the `torchcast` plugin
  serves them.
- Not served: AutoThink packs (causal, they think; they stay chat models), images in the state (refused by name),
  `return_details` / `return_thought` (refused by name).

## Request

As the reference server: `state` (text or any JSON), `questions` (`{key: {type, instructions, criteria}}`), and the
controls `allow_none`, `none_check` (on by default: choice answers carry `none_probability`), `think_mode` (`never`
only). The answer is `{"answers", "usage", "model"}`.

## Needs

mlx-serve with `Host.model_claimant` and `Forward.bidirectional` (newer than 26.11.4). An older server refuses the load
by name.

## Measured

M4 Max, 128 GB, `StartLux-Decision-v1.1-9B-Instant-MLX-8bit`: one forward per question, no decode. A customer mail of
about 300 tokens with five questions takes 1.2 to 1.7 s (about 0.27 s a question, roughly 1,500 prompt tokens per
second). Not measured: prompts past 2,000 tokens.

On ten German customer mails (35 labelled answers) the 27B Instant pack got 34 right (4 to 7 s a mail), the 9B
Instant pack 33, Kev-4B 30.

## Checked

- `zig build test`: the prompt text, option lines, JSON state rendering, read-out, knock-out and refusals, MLX-free.
- `tests/oracle.py` against the reference on its own MLX engine (`fixtures/cases.json`, written by
  `tests/dump_fixtures.py`): token counts exact, probabilities within 0.01 (worst 0.00998 on the 9B pack), each
  confidence within 0.025 (derived from the probabilities, it doubles their difference on two options).
