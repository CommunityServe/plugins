"""finish.py SOURCE RANK_FOLDER: completes one rank pack whose shards are all there (standard library only, runs on any machine).

Checks every shard against its .sha256 and against the source's index (SOURCE needs only its small files, not the weights), then writes
model.safetensors.index.json, config.json, mlx-serve-hy41_tp.json (the file by which the plugin claims the pack), NOTICE and SHA256SUMS and copies the tokenizer files and the licence. Runs after the shards have been sent, on the machine that has them with their .sha256."""
import hashlib, json, os, shutil, sys

src, out = sys.argv[1:3]; index = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']; where, total, sums, seen = {}, 0, [], {}
for name in sorted(set(index.values())):
    p, h = f'{out}/{name}', hashlib.sha256(); want = open(p + '.sha256').read().split()[0]
    with open(p, 'rb') as f:
        while b := f.read(1 << 24): h.update(b)
        assert h.hexdigest() == want, f'{name}: sha256 differs'
        f.seek(0); head = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    meta = head.pop('__metadata__'); [seen.setdefault(k, set()).add(meta[f'hy41_pack.{k}']) for k in ('expert_bits', 'drafter_bits') if f'hy41_pack.{k}' in meta]; seen.setdefault('rank', set()).update(x[:1] for x in [meta.get('mlx_serve.tensor_part')] if x)
    total += sum(t['data_offsets'][1] - t['data_offsets'][0] for t in head.values()); where |= {t: name for t in head}; sums.append(f'{want}  {name}\n')
missing = [n for n in index if n not in where and n.removesuffix('.weight') + '.weight' not in where]
assert not missing and all(len(v) == 1 for v in seen.values()), (missing[:5], seen)
(bits,), (drafter,), (rank,) = seen['expert_bits'], seen['drafter_bits'], seen['rank']
config = json.load(open(f'{src}/config.json')) | {'quantization': {'group_size': 64, 'bits': 8, 'mode': 'affine'}, 'hy41_pack': {'expert_bits': int(bits), 'drafter_bits': int(drafter), 'ranks': 2}}  # no rank here: the server pairs only Macs whose config.json is the same, byte for byte
def write(name, text):
    with open(f'{out}/{name}', 'w') as f: f.write(text)
    sums.append(f'{hashlib.sha256(text.encode()).hexdigest()}  {name}\n')
write('config.json', json.dumps(config, indent=2) + '\n')
write('mlx-serve-hy41_tp.json', '{}\n')
write('model.safetensors.index.json', json.dumps({'metadata': {'total_size': total}, 'weight_map': dict(sorted(where.items()))}, indent=1) + '\n')
write('NOTICE', f'''This is a modified copy of the weights of tencent/Hy4.1-flash, under the licence in the file LICENSE.
Changes: projections quantized to 8 bits, routed experts to {bits} bits and the draft layers to {drafter} bits, their kv_b_proj to 8 (affine, groups of 64; scales and biases as mx.quantize makes them, but each code
is the nearest one for the scale and bias stored in BF16, so the codes differ from mx.quantize), n-gram memory tables stored as FP8 rows with one
scale a row, and the tensors split over two machines; this is part {rank} of 2. All other tensors are unchanged.
''')
for f in ('LICENSE', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'processor_config.json'):
    if os.path.exists(f'{src}/{f}'): shutil.copyfile(f'{src}/{f}', f'{out}/{f}'); sums.append(f"{hashlib.sha256(open(f'{src}/{f}', 'rb').read()).hexdigest()}  {f}\n")
with open(f'{out}/SHA256SUMS', 'w') as f: f.writelines(sums)
print(f'rank {rank}: {len(set(where.values()))} shards, {len(where)} tensors, {total / 1e9:.2f} GB, experts {bits}-bit, drafter {drafter}-bit')
