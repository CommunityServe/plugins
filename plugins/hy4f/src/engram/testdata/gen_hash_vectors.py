"""Hy4-flash Engram hash test vectors (python3 gen_hash_vectors.py <pack dir>).
Hash = HYV4FlashEngramLayer.draw_hash_multipliers + hash_ngrams + build_ngram_tokens (transformers reference), and
exllamav3's NGramEmbedding._shift_right_ignore_eos variant (pad's compressed id ends a segment). numpy only; reads the
pack's lookup_table (I32 [120818], one small tensor) from the shard its index names. Prints JSON.
Made with numpy 2.0.2 and Python 3.9 against the Hy4-flash EXL3 2.25bpw pack;
hash_vectors.json = its output through jq -c '{cvs, pad_id, pad_c, seed, mults, mults_extra, vectors, moduli}'."""
import json, struct, sys
import numpy as np

pack = sys.argv[1]
idx = json.load(open(f"{pack}/model.safetensors.index.json"))["weight_map"]
cfg = json.load(open(f"{pack}/config.json"))["text_config"]
name = "model.layers.1.engram_layer.lookup_table"
with open(f"{pack}/{idx[name]}", "rb") as f:
    hl = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hl))
    info = hdr[name]
    assert info["dtype"] == "I32", info
    a, b = info["data_offsets"]
    f.seek(8 + hl + a)
    table = np.frombuffer(f.read(b - a), dtype=np.int32).astype(np.int64)
same = True
for L in (11, 21, 31):
    n2 = f"model.layers.{L}.engram_layer.lookup_table"
    with open(f"{pack}/{idx[n2]}", "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        h2 = json.loads(f.read(hl))[n2]
        f.seek(8 + hl + h2["data_offsets"][0])
        t2 = np.frombuffer(f.read(h2["data_offsets"][1] - h2["data_offsets"][0]), dtype=np.int32).astype(np.int64)
    same = same and bool((t2 == table).all())
pad_id = cfg["engram_pad_id"]
cvs = int(table.max()) + 1
pad_c = int(table[pad_id])
seed = cfg["engram_seed"]
N = cfg["engram_max_ngram_size"]
H = cfg["engram_n_head_per_ngram"]

def mults(seed, layer_id, n, cvs):
    half_bound = max(1, np.iinfo(np.int64).max // cvs // 2)
    g = np.random.default_rng(seed + 10007 * layer_id)
    d = g.integers(0, half_bound, size=n, dtype=np.int64)
    return [int(x) for x in (d * 2 + 1)]

def rows(layer_id, comp, exl3):
    """comp: compressed ids of one sequence from its start; returns [len][16] global rows."""
    m = np.array(mults(seed, layer_id, N, cvs), dtype=np.int64)
    sizes = [s for o in cfg["engram_layer_head_vocab_sizes"][str(layer_id)] for s in o]
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    comp = np.array(comp, dtype=np.int64)
    T = len(comp)
    shifted = []
    for s in range(N):
        out = np.full(T, pad_c, dtype=np.int64)
        for i in range(T):
            if i - s < 0:
                continue
            if exl3 and s > 0 and any(comp[j] == pad_c for j in range(i - s, i)):
                continue
            out[i] = comp[i - s]
        shifted.append(out)
    res = []
    for i in range(T):
        r = []
        for n in range(2, N + 1):
            mix = shifted[0][i] * m[0]
            for o in range(1, n):
                mix = np.bitwise_xor(mix, shifted[o][i] * m[o])
            for h in range(H):
                c = (n - 2) * H + h
                r.append(int(mix % sizes[c] + offs[c]))
        res.append(r)
    return res

# token map facts
ids = np.arange(len(table))
collide = [int(t) for t in ids[(table == pad_c) & (ids != pad_id)][:20]]
out = {
    "lookup_table_len": int(len(table)), "lookup_tables_identical": same, "cvs": cvs, "pad_id": pad_id, "pad_c": pad_c,
    "ids_sharing_pad_c": collide, "n_ids_sharing_pad_c": int(((table == pad_c) & (ids != pad_id)).sum()),
    "table_samples": {str(t): int(table[t]) for t in (0, 1, 2, 100, 1000, 120000, 120002, 120025, 120120, 120124, 120817)},
    "seed": seed,
    "mults": {str(L): mults(seed, L, N, cvs) for L in cfg["engram_layer_ids"]},
    # independent draws to pin the generator outside Hy4's own numbers
    "mults_extra": {"seed0_layer1_cvs129280": mults(0, 1, 3, 129280), "seed7_layer3_cvs1000": mults(7, 3, 4, 1000)},
}
seqs = {
    "plain": [5, 17, 3, 3, 120000 % cvs, 42, 7],
    "pad_mid": [11, 22, pad_c, 33, 44, 55],
    "big": [cvs - 1, 0, cvs - 2, 1, 65535, 99999 % cvs],
}
out["moduli"] = {str(L): [s for o in cfg["engram_layer_head_vocab_sizes"][str(L)] for s in o] for L in (2, 32)}
out["vectors"] = {k: {"comp": v, **{f"{e}_{L}": rows(L, v, e == "exl3") for e in ("hf", "exl3") for L in (2, 32)}} for k, v in seqs.items()}
print(json.dumps(out))
