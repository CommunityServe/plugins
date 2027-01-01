"""Makes a pack folder of a few real layers for src/bench.zig: links to the pack's files and a config.json of its own.

usage: bench_pack.py PACK OUT PRELUDE LOOP CODA
"""
import json, os, sys

pack, out = os.path.abspath(sys.argv[1]), sys.argv[2]
prelude, loop, coda = map(int, sys.argv[3:6])
os.makedirs(out, exist_ok=True)
c = json.load(open(pack + "/config.json"))
t = c.get("text_config", c)
n = prelude + loop + coda
t.update(num_hidden_layers=n, loop_prelude_layers=prelude, loop_layers=loop, loop_coda_layers=coda)
json.dump(c, open(out + "/config.json", "w"))
for f in os.listdir(pack):
    if f.endswith(".safetensors") and not os.path.lexists(f"{out}/{f}"):
        os.symlink(f"{pack}/{f}", f"{out}/{f}")
print(n, "layers,", n + loop * (t["loop_cycles"] - 1), "visits; selecting:", [i for i, k in enumerate(t["indexer_types"][:n]) if k == "full"])
