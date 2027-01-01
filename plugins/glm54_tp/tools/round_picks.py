#!/usr/bin/env python3
"""The experts real text picked, out of a recording build's files, for `GLM54_BENCH_EXPERTS`: round_picks.py OUT FILE..."""
import json, struct, sys

out, files = sys.argv[1], sys.argv[2:]
parts = []
for f in files:
    with open(f, "rb") as b:
        n = struct.unpack("<Q", b.read(8))[0]
        head = json.loads(b.read(n))
        rows = {}
        for k in sorted(x for x in head if x.startswith("picks")):
            lo, hi = head[k]["data_offsets"]
            b.seek(8 + n + lo)
            rows[k] = b.read(hi - lo)
        parts.append(rows)
names = [k for k in parts[0] if all(k in p for p in parts)]
whole = [b"".join(p[k] for p in parts) for k in names]
assert len({len(x) for x in whole}) == 1, "visits of different lengths"
with open(out, "wb") as o:
    o.write(struct.pack("<II", len(names), len(whole[0]) // 8))
    for x in whole:
        o.write(x)
print(len(names), "visits,", len(whole[0]) // 8, "tokens")
