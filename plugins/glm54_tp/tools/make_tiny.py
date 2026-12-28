"""Writes the tiny GLM-5.4 pack the tests run and the official implementation's answers over it.

The pack has the tensor names and the 4-bit affine layout (group 64) of the MLX conversions of GLM-5.4. The answers come
from transformers' `glm_loop` model (huggingface/transformers PR 52355) in F32, holding the same weights dequantized, so
the tests compare against the published model code rather than against a second copy of our own reading of it.

    python make_tiny.py ../src/fixtures 4 <published>     (torch, transformers with glm_loop, mlx, numpy, safetensors)

<published> is a folder with two files of vllm-project/speculators at f21059e, whose layers answer for the block drafter:
models/dflash/model_definitions.py as dflash_model_definitions.py, and models/dflash2's as dflash2_model_definitions.py.
Without it the block drafter's files are left as they are.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors.numpy import save_file
from transformers.models.glm_loop.configuration_glm_loop import GlmLoopTextConfig
from transformers.models.glm_loop.modeling_glm_loop import GlmLoopForCausalLM

H, V, HEADS, NOPE, ROPE, VHEAD = 128, 320, 4, 48, 16, 32
QLORA, LATENT, DENSE, EXPERT, EXPERTS, PICKED = 64, 64, 256, 128, 8, 3
IHEADS, IDIM = 16, 32  # with few heads a key can score exactly zero in all of them, and zeros tie
PRELUDE, LOOP, CODA = 2, 3, 2
LAYERS = PRELUDE + LOOP + CODA
# The loop's first layer and the coda's first layer both read a selection made in an earlier region.
KINDS = ["full", "full", "shared", "full", "shared", "shared", "full"]
PROMPT, DECODED = 40, 8

text = dict(
    model_type="glm_loop_text", vocab_size=V, hidden_size=H, intermediate_size=DENSE, moe_intermediate_size=EXPERT,
    num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=HEADS, n_shared_experts=1,
    n_routed_experts=EXPERTS, num_experts_per_tok=PICKED, routed_scaling_factor=2.5, kv_lora_rank=LATENT,
    q_lora_rank=QLORA, qk_rope_head_dim=ROPE, qk_nope_head_dim=NOPE, v_head_dim=VHEAD, n_group=1, topk_group=1,
    norm_topk_prob=True, hidden_act="silu", max_position_embeddings=4096, rms_norm_eps=1e-5, first_k_dense_replace=1,
    index_topk=8, index_head_dim=IDIM, index_n_heads=IHEADS, indexer_types=KINDS, loop_prelude_layers=PRELUDE,
    loop_layers=LOOP, loop_cycles=2, loop_coda_layers=CODA, loop_swa_window=4, num_nextn_predict_layers=0,
    moe_router_dtype="float32", scoring_func="sigmoid", topk_method="noaux_tc", rope_interleave=True,
    indexer_rope_interleave=True, attention_bias=False, tie_word_embeddings=False, pad_token_id=0, eos_token_id=[256],
    rope_parameters=dict(rope_type="default", rope_theta=8000000, partial_rotary_factor=1.0, mrope_section=[2, 3, 3]),
)

# Rounding decides a selection whose last pick nearly ties the next, so the two implementations could rightly differ on
# it. `margin` finds the closest call of a run; a seed whose closest call is nearer than 1e-4 makes no test.
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rng = np.random.default_rng(SEED)
pack, whole = {}, {}
margin = [np.inf]
plain_topk = torch.Tensor.topk


def topk(x, k, *a, **kw):
    if k < x.shape[-1]:
        best = plain_topk(x, k + 1, dim=-1).values
        gap = (best[..., k - 1] - best[..., k])[best[..., k] > -1e30]
        if gap.numel():
            margin[0] = min(margin[0], gap.min().item())
    return plain_topk(x, k, *a, **kw)


torch.Tensor.topk = topk


def dense(name, value):
    pack[name] = whole[name] = np.ascontiguousarray(value, dtype=np.float32)


def random(shape, std):
    return rng.normal(0, std, shape).astype(np.float32)


def quant(name, shape, std=None):
    """A 4-bit tensor in the pack; its dequantized values for the reference."""
    std = std or shape[-1] ** -0.5
    q, s, b = mx.quantize(mx.array(random(shape, std)), group_size=64, bits=4)
    for leaf, x in (("weight", q), ("scales", s), ("biases", b)):
        pack[f"{name}.{leaf}"] = np.array(x)
    whole[f"{name}.weight"] = np.array(mx.dequantize(q, s, b, group_size=64, bits=4))


M = "language_model.model."
dense(M + "embed_tokens.weight", random((V, H), 1.0))
dense("language_model.lm_head.weight", random((V, H), 0.2))
dense(M + "norm.weight", 1 + random((H,), 0.2))
for c in range(2):
    dense(f"{M}loop_damp_gates.{c}.weight", random((1, H), 0.05))
    dense(f"{M}loop_damp_gates.{c}.bias", random((1,), 0.5))
def layer(i, selects, routed):
    L = f"{M}layers.{i}."
    dense(L + "input_layernorm.weight", 1 + random((H,), 0.2))
    dense(L + "post_attention_layernorm.weight", 1 + random((H,), 0.2))
    A = L + "self_attn."
    quant(A + "q_a_proj", (QLORA, H))
    dense(A + "q_a_layernorm.weight", 1 + random((QLORA,), 0.2))
    quant(A + "q_b_proj", (HEADS * (NOPE + ROPE), QLORA), 0.2)
    quant(A + "kv_a_proj_with_mqa", (LATENT + ROPE, H))
    dense(A + "kv_a_layernorm.weight", 1 + random((LATENT,), 0.2))
    quant(A + "k_proj", (HEADS, NOPE, LATENT), 0.2)
    quant(A + "v_proj", (HEADS, VHEAD, LATENT))
    quant(A + "o_proj", (H, HEADS * VHEAD))
    if selects:
        quant(A + "indexer.wq_b", (IHEADS * IDIM, QLORA))
        quant(A + "indexer.wk", (IDIM, H))
        dense(A + "indexer.k_norm.weight", 1 + random((IDIM,), 0.2))
        dense(A + "indexer.k_norm.bias", random((IDIM,), 0.2))
        dense(A + "indexer.weights_proj.weight", random((IHEADS, H), 0.1))
    F = L + "mlp."
    if not routed:
        sites, width = [F], DENSE
    else:
        sites, width = [F + "shared_experts."], EXPERT
        dense(F + "gate.weight", random((EXPERTS, H), 0.1))
        dense(F + "gate.e_score_correction_bias", random((EXPERTS,), 0.1))
        quant(F + "switch_mlp.gate_proj", (EXPERTS, EXPERT, H))
        quant(F + "switch_mlp.up_proj", (EXPERTS, EXPERT, H))
        quant(F + "switch_mlp.down_proj", (EXPERTS, H, EXPERT))
    for p in sites:
        quant(p + "gate_proj", (width, H))
        quant(p + "up_proj", (width, H))
        quant(p + "down_proj", (H, width))


for i in range(LAYERS):
    layer(i, KINDS[i] == "full", i >= text["first_k_dense_replace"])

state = {}
for name, x in whole.items():
    name = name.removeprefix("language_model.")
    if ".switch_mlp." in name or name.endswith((".k_proj.weight", ".v_proj.weight")):
        continue
    state[name] = torch.from_numpy(x.copy())
for i in range(LAYERS):
    A = f"{M}layers.{i}.self_attn."
    k, v = whole[A + "k_proj.weight"], whole[A + "v_proj.weight"]
    state[f"model.layers.{i}.self_attn.kv_b_proj.weight"] = torch.from_numpy(np.concatenate([k, v], 1).reshape(-1, LATENT))
    if i >= text["first_k_dense_replace"]:
        F = f"{M}layers.{i}.mlp.switch_mlp."
        g, u = whole[F + "gate_proj.weight"], whole[F + "up_proj.weight"]
        state[f"model.layers.{i}.mlp.experts.gate_up_proj"] = torch.from_numpy(np.concatenate([g, u], 1))
        state[f"model.layers.{i}.mlp.experts.down_proj"] = torch.from_numpy(whole[F + "down_proj.weight"].copy())


def reference(dtype):
    cfg = GlmLoopTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"  # the grouped product has no F64
    m = GlmLoopForCausalLM(cfg).eval()
    print("load:", m.load_state_dict(state, strict=True))
    return m.to(dtype)


ids = torch.from_numpy(rng.integers(0, 256, (1, PROMPT + DECODED)))
with torch.no_grad():
    m = reference(torch.float32)
    prompt = m(input_ids=ids[:, :PROMPT], use_cache=True)
    # The installed release names the cache argument `cache`, its older spelling `past_key_values`.
    cache = getattr(prompt, "cache", None) or prompt.past_key_values
    rows = [prompt.logits[0]]
    for t in range(PROMPT, PROMPT + DECODED):
        rows.append(m(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True).logits[0])
    stepped = torch.cat(rows).numpy()
    at_once = m(input_ids=ids, use_cache=False).logits[0].numpy()
    fine = reference(torch.float64)(input_ids=ids, use_cache=False).logits[0].numpy()

print("logits std", stepped.std(), "distinct argmax", len(set(stepped.argmax(-1))))
print("reference, decode by step against one pass:", np.abs(stepped - at_once).max())
print("reference, F32 against F64:", np.abs(at_once - fine).max())
print("seed", SEED, "closest selection", margin[0])
if margin[0] < 1e-4:
    sys.exit(f"seed {SEED}: a selection is decided by {margin[0]:.1e}; try another")
out = Path(sys.argv[1])
save_file({k: v for k, v in sorted(pack.items())}, out / "tiny.safetensors")
save_file({"ids": ids[0].numpy().astype(np.uint32), "logits": stepped.astype(np.float32)}, out / "answers.safetensors")
config = dict(architectures=["GlmLoopForConditionalGeneration"], model_type="glm_loop", tie_word_embeddings=False,
              eos_token_id=[256], text_config=text, quantization=dict(group_size=64, bits=4, mode="affine"))
(out / "config.json").write_text(json.dumps(config, indent=1) + "\n")

# The draft layer. transformers leaves it out, but its block is a trunk layer: the official layer class runs it here, over
# the pairs (output p, token p + 1) as TensorFold and vLLM form them.
trunk_names = set(pack)
rng = np.random.default_rng(SEED + 1000)
layer(LAYERS, True, True)
L = f"{M}layers.{LAYERS}."
for n in ("enorm", "hnorm", "shared_head.norm"):
    dense(f"{L}{n}.weight", 1 + random((H,), 0.2))
quant(L + "eh_proj", (H, 2 * H))
own = {k: whole[k] for k in pack if k not in trunk_names and k in whole} | {k: v for k, v in whole.items() if k.startswith(L)}


def drafting(dtype):
    """The draft layer's logits after every pair of `ids`, and after three guesses in a row that follow the last one.

    A guess after another reads the tokens the first one picked (`index_share_for_mtp_iteration`) and the guesses before
    it. So its output comes from a layer that takes picks (`shared`) with the same weights.
    """
    m = reference(dtype)
    d = m.model.layers[3]  # any routed layer that selects: the weights are replaced
    get = lambda n: torch.from_numpy(own[L + n + ".weight"].copy())
    st = {k[len(L):]: torch.from_numpy(v.copy()) for k, v in own.items() if ".switch_mlp." not in k and not k.endswith((".k_proj.weight", ".v_proj.weight"))}
    st = {k: v for k, v in st.items() if k.startswith(("self_attn.", "mlp.", "input_layernorm", "post_attention"))}
    st["self_attn.kv_b_proj.weight"] = torch.cat([get("self_attn.k_proj"), get("self_attn.v_proj")], 1).reshape(-1, LATENT)
    st["mlp.experts.gate_up_proj"] = torch.cat([get("mlp.switch_mlp.gate_proj"), get("mlp.switch_mlp.up_proj")], 1)
    st["mlp.experts.down_proj"] = get("mlp.switch_mlp.down_proj")
    out = m.model(input_ids=ids, use_cache=False).last_hidden_state
    trunk_norm = m.model.norm
    print("draft layer load:", d.load_state_dict(st, strict=True))
    d.to(dtype)
    given = m.model.layers[4]
    given.load_state_dict({k: v for k, v in d.state_dict().items() if ".indexer." not in k}, strict=True)
    rms = lambda x, n: get(n).to(dtype) * x / torch.sqrt((x * x).mean(-1, keepdim=True) + text["rms_norm_eps"])

    first = None

    def run(tokens, before):
        nonlocal first
        x = torch.cat([rms(m.model.embed_tokens(tokens), "enorm"), rms(before, "hnorm")], -1) @ get("eh_proj").to(dtype).T
        n = x.shape[1]
        at = torch.arange(1, n + 1)[None]
        mask = torch.triu(torch.full((n, n), torch.finfo(dtype).min, dtype=dtype), 1)[None, None]
        kw = dict(position_ids=at, position_embeddings=m.model.rotary_emb(x, at), loop_cache_idx=3)
        real = ids.shape[1] - 1
        if n == real:
            y, first, _ = d(x, attention_mask=mask, prev_topk_indices=None, **kw)
        else:
            picks = first[..., -1:, :].expand(*first.shape[:-2], n, -1)
            newest = torch.arange(real, n).expand(*picks.shape[:-1], -1).to(picks.dtype)
            y, _, _ = given(x, attention_mask=mask, prev_topk_indices=torch.cat([picks, newest], -1), **kw)
        return rms(y, "shared_head.norm")

    tokens, before = ids[:, 1:], out[:, :-1]
    y = run(tokens, before)
    said = [m.lm_head(y)[0]]
    for t in guesses:
        tokens, before = torch.cat([tokens, torch.tensor([[t]])], 1), torch.cat([before, y[:, -1:]], 1)
        y = run(tokens, before)
        said.append(m.lm_head(y)[0, -1:])
    return torch.cat(said).numpy()


guesses = [int(x) for x in rng.integers(0, 256, 3)]
margin[0] = np.inf
with torch.no_grad():
    single, fine = drafting(torch.float32), drafting(torch.float64)
print("draft layer: logits std", single.std(), "distinct argmax", len(set(single.argmax(-1))), "F32 against F64:", np.abs(single - fine).max(), "closest selection", margin[0])
if margin[0] < 1e-4:
    sys.exit(f"seed {SEED}: a selection of the draft layer is decided by {margin[0]:.1e}; try another")
save_file({k: v for k, v in sorted(pack.items()) if k not in trunk_names}, out / "draft.safetensors")
save_file({"guesses": np.array(guesses, np.uint32), "logits": single.astype(np.float32)}, out / "draft_answers.safetensors")

# The block drafter: the published layers, convolutions and selector over the trunk's rows, one block at a time.
if len(sys.argv) > 3:
    import types

    here = Path(sys.argv[3])
    for name in ("speculators", "speculators.models", "speculators.models.attention", "speculators.models.dflash"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["speculators.models.attention"].ALL_ATTENTION_FUNCTIONS = {}

    def published(name, file):
        m = sys.modules[name] = types.ModuleType(name)
        exec(compile((here / file).read_text(), file, "exec"), m.__dict__)
        return m

    published("speculators.models.dflash.model_definitions", "dflash_model_definitions.py")
    parts = published("dflash2", "dflash2_model_definitions.py")
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3RMSNorm, Qwen3RotaryEmbedding

    TAPS, BLOCK, GROUP, RANK, TOP, BLANK, WINDOW = [2, 5, 8, 9, 10], 4, 16, 16, 8, 300, 12
    inner = dict(model_type="qwen3", hidden_size=H, intermediate_size=DENSE, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
                 head_dim=16, hidden_act="silu", rms_norm_eps=1e-5, attention_bias=False, sliding_window=WINDOW, use_sliding_window=True,
                 layer_types=["sliding_attention"] * 2, rope_parameters=dict(rope_type="default", rope_theta=8000000.0))
    rng = np.random.default_rng(SEED + 2000)
    pack.clear()
    whole.clear()
    quant("fc", (H, len(TAPS) * H))
    dense("hidden_norm.weight", 1 + random((H,), 0.2))
    dense("norm.weight", 1 + random((H,), 0.2))
    quant("candidate_selector.hidden_projection", (RANK, H), 0.2)
    dense("candidate_selector.predecessor_codebook", random((V, RANK), 0.5))
    dense("candidate_selector.successor_codebook", random((V, RANK), 0.5))
    for i in range(2):
        L = f"layers.{i}."
        dense(L + "input_layernorm.weight", 1 + random((H,), 0.2))
        dense(L + "post_attention_layernorm.weight", 1 + random((H,), 0.2))
        quant(L + "self_attn.q_proj", (128, H))
        quant(L + "self_attn.k_proj", (32, H))
        quant(L + "self_attn.v_proj", (32, H))
        quant(L + "self_attn.o_proj", (H, 128))
        dense(L + "self_attn.q_norm.weight", 1 + random((16,), 0.2))
        dense(L + "self_attn.k_norm.weight", 1 + random((16,), 0.2))
        quant(L + "mlp.gate_proj", (DENSE, H))
        quant(L + "mlp.up_proj", (DENSE, H))
        quant(L + "mlp.down_proj", (H, DENSE))
        for c in ("attention_conv", "mlp_conv"):
            dense(L + c + ".base_kernel", random((2, 2, H), 0.3) + np.array([1, 0], np.float32)[None, :, None])
            quant(L + c + ".kernel_projection", (4 * H // GROUP, H), 0.05)

    def blocks(dtype):
        """For each number of tokens before the block: the logits of its guesses, the likeliest chain, and its scores."""
        m = reference(dtype)
        rows = []
        for x in m.model.layers:
            x.register_forward_pre_hook(lambda _, a, k: rows.append(a[0] if a else k["hidden_states"]), with_kwargs=True)
        last = m.model.norm.register_forward_pre_hook(lambda _, a: rows.append(a[0]))
        m(input_ids=ids, use_cache=False)
        assert len(rows) == 11  # the rows before the first visit, and after each of the ten
        cfg = Qwen3Config(**inner)
        cfg._attn_implementation = "eager"
        get = lambda n: torch.from_numpy(whole[n].copy()).to(dtype)
        layers = [parts.Qwen3DFlash2DecoderLayer(cfg, i, block_size=BLOCK, conv_kernel_size=2, conv_group_size=GROUP) for i in range(2)]
        for i, l in enumerate(layers):
            print("block layer load:", l.load_state_dict({k[len(f"layers.{i}."):]: get(k) for k in whole if k.startswith(f"layers.{i}.")}, strict=True))
            l.to(dtype).eval()
        pick = parts.CandidateSelector(vocab_size=V, hidden_size=H, rank=RANK, top_k=TOP)
        pick.load_state_dict({k.split(".", 1)[1]: get(k) for k in whole if k.startswith("candidate_selector.")}, strict=True)
        pick.to(dtype)
        norms = {}
        for n in ("hidden_norm", "norm"):
            norms[n] = Qwen3RMSNorm(H, eps=1e-5).to(dtype)
            norms[n].weight.data = get(n + ".weight")
        turn = Qwen3RotaryEmbedding(cfg)
        said = []
        for at in ATS:
            seen = norms["hidden_norm"](torch.cat([rows[t][:, :at] for t in TAPS], -1) @ get("fc.weight").T)
            x = m.model.embed_tokens(torch.tensor([[ids[0, at].item()] + [BLANK] * (BLOCK - 1)]))
            q, kv = torch.arange(at, at + BLOCK)[:, None], torch.arange(at + BLOCK)[None]
            reads = (kv >= at) | (kv > q - WINDOW)
            mask = torch.zeros(reads.shape, dtype=dtype).masked_fill(~reads, torch.finfo(dtype).min)[None, None]
            place = turn(x, torch.arange(at + BLOCK)[None])
            for l in layers:
                x = l(hidden_states=x, target_hidden=seen, attention_mask=mask, position_embeddings=tuple(y.to(dtype) for y in place))
            h = norms["norm"](x)[:, 1:]
            y = m.lm_head(h)
            before, chain, scores = ids[:, at], [], []
            for i in range(BLOCK - 1):
                c, s = pick.select(y[:, i : i + 1], h[:, i : i + 1], before[None])
                best = s[0, 0].argmax()
                two = plain_topk(s[0, 0], 2).values
                margin[0] = min(margin[0], (two[0] - two[1]).item())
                before = c[0, 0, best][None]
                chain.append(before.item())
                scores.append(s[0, 0].max().item())
            said.append((y[0].numpy(), chain, scores))
        return [np.array([x[i] for x in said]) for i in range(3)]

    ATS = [1, 5, 11, 12, 30, PROMPT]
    margin[0] = np.inf
    with torch.no_grad():
        single, fine = blocks(torch.float32), blocks(torch.float64)
    print("block drafter: logits std", single[0].std(), "F32 against F64:", np.abs(single[0] - fine[0]).max(), np.abs(single[2] - fine[2]).max(), "closest choice", margin[0], single[1].tolist())
    assert (single[1] == fine[1]).all()
    save_file({"dflash." + k: v for k, v in sorted(pack.items())}, out / "block.safetensors")
    save_file({"at": np.array(ATS, np.uint32), "logits": single[0].astype(np.float32), "ids": single[1].astype(np.uint32), "scores": single[2].astype(np.float32)}, out / "block_answers.safetensors")
    about = dict(speculators_model_type="dflash2", aux_hidden_state_layer_ids=TAPS, block_size=BLOCK, conv_group_size=GROUP, conv_kernel_size=2, draft_vocab_size=V,
                 mask_token_id=BLANK, sample_from_anchor=False, selector_rank=RANK, selector_top_k=TOP, sliding_window_non_causal=True, transformer_layer_config=inner)
    (out / "block.json").write_text(json.dumps(about, indent=1) + "\n")
