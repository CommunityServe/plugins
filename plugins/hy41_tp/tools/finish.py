"""finish.py SOURCE RANK_FOLDER [--engram OTHER]: completes one rank pack whose shards are all there (standard library only, runs on any machine).

--engram OTHER: the shards of nothing but Engram tables are the same in every pack. Those missing here become hard links to the ones in OTHER, the same rank's folder of
another pack on the same disk; deleting one pack then leaves the other whole.

Checks every shard against its .sha256 and against the source's index (SOURCE needs only its small files, not the weights), then writes
model.safetensors.index.json, config.json, mlx-serve-hy41_tp.json (the file by which the plugin claims the pack), NOTICE and SHA256SUMS and copies the tokenizer files and the licence. Runs after the shards have been sent, on the machine that has them with their .sha256."""
import argparse, hashlib, json, os, shutil

a = argparse.ArgumentParser(); a.add_argument('source'); a.add_argument('out'); a.add_argument('--engram'); a = a.parse_args()
def head_of(f): f.seek(0); return json.loads(f.read(int.from_bytes(f.read(8), 'little')))
def tables(names): return all('.engram_layer.multi_head_embedding.embedding.' in n for n in names)
src, out = a.source, a.out; index = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']; where, total, sums, seen = {}, 0, [], {}
if a.engram:
    for name in sorted({f for n, f in index.items() if tables([n])}):
        if os.path.exists(f'{out}/{name}'): continue
        with open(f'{a.engram}/{name}', 'rb') as f: assert tables(set(head_of(f)) - {'__metadata__'}), f'{name} holds more than Engram tables'
        [os.link(f'{a.engram}/{name}{end}', f'{out}/{name}{end}') for end in ('.sha256', '') if not os.path.exists(f'{out}/{name}{end}')]
for name in sorted(set(index.values())):
    p, h = f'{out}/{name}', hashlib.sha256(); want = open(p + '.sha256').read().split()[0]
    with open(p, 'rb') as f:
        while b := f.read(1 << 24): h.update(b)
        assert h.hexdigest() == want, f'{name}: sha256 differs'
        head = head_of(f)
    meta = head.pop('__metadata__'); [seen.setdefault(k, set()).add(meta.get(f'hy41_pack.{k}', 'affine')) for k in ('kind', 'expert_bits', 'drafter_bits') if (f'hy41_pack.{k}' in meta or k == 'kind') and not tables(head)]; seen.setdefault('rank', set()).update(x[:1] for x in [meta.get('mlx_serve.tensor_part')] if x)
    total += sum(t['data_offsets'][1] - t['data_offsets'][0] for t in head.values()); where |= {t: name for t in head}; sums.append(f'{want}  {name}\n')
missing = [n for n in index if n not in where and n.removesuffix('.weight') + '.weight' not in where and n + '.sign_mant' not in where]
assert not missing and all(len(v) == 1 for v in seen.values()), (missing[:5], seen)
(kind,), (bits,), (drafter,), (rank,) = seen['kind'], seen['expert_bits'], seen['drafter_bits'], seen['rank']; affine = kind == 'affine'
said = {'quantization': {'group_size': 64, 'bits': 8, 'mode': 'affine'}, 'hy41_pack': {'expert_bits': int(bits), 'drafter_bits': int(drafter), 'ranks': 2}} if affine else {'hy41_pack': {'kind': kind, 'expert_bits': int(bits), 'matrix_bits': 16, 'drafter_bits': int(drafter), 'ranks': 2}}
config = json.load(open(f'{src}/config.json')) | said  # no rank here: the server pairs only Macs whose config.json is the same, byte for byte
def write(name, text):
    with open(f'{out}/{name}', 'w') as f: f.write(text)
    sums.append(f'{hashlib.sha256(text.encode()).hexdigest()}  {name}\n')
write('config.json', json.dumps(config, indent=2) + '\n')
write('mlx-serve-hy41_tp.json', '{}\n')
write('model.safetensors.index.json', json.dumps({'metadata': {'total_size': total}, 'weight_map': dict(sorted(where.items()))}, indent=1) + '\n')
write('NOTICE', '''This is a modified copy of the weights of tencent/Hy4.1-flash, under the licence in the file LICENSE.
Changes: ''' + (f'''projections quantized to 8 bits, routed experts to {bits} bits and the draft layers to {drafter} bits, their kv_b_proj to 8 (affine, groups of 64; scales and biases as mx.quantize makes them, but each code
is the nearest one for the scale and bias stored in BF16, so the codes differ from mx.quantize)''' if affine else f'''routed experts stored in {bits} bits a number without loss (sign and mantissa, the exponent less a base, a list of the numbers outside)''') + f''', n-gram memory tables stored as FP8 rows with one
scale a row, and the tensors split over two machines; this is part {rank} of 2. All other tensors are unchanged.
''')
for f in ('LICENSE', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'processor_config.json'):
    if os.path.exists(f'{src}/{f}'): shutil.copyfile(f'{src}/{f}', f'{out}/{f}'); sums.append(f"{hashlib.sha256(open(f'{src}/{f}', 'rb').read()).hexdigest()}  {f}\n")
with open(f'{out}/SHA256SUMS', 'w') as f: f.writelines(sums)
print(f'rank {rank}: {len(set(where.values()))} shards, {len(where)} tensors, {total / 1e9:.2f} GB, {kind}, experts {bits}-bit, drafter {drafter}-bit')
