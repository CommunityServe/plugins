"""test_lossless.py FOLDER: tests `cut.py --experts lossless` and `finish.py --engram` on small made-up shards in FOLDER, which it empties first. Needs numpy."""
import json, os, shutil, struct, subprocess, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.dont_write_bytecode = True
import cut

d = sys.argv[1]; shutil.rmtree(d, ignore_errors=True); os.makedirs(f'{d}/src'); rng = np.random.default_rng(1)
def numbers(shape, outside=0.0):
    """BF16 numbers like the release's; `outside`: the share that lies far below the others."""
    x = rng.normal(0, .01, shape).astype('<f4'); far = rng.random(shape) < outside; return cut.narrow(np.where(far, x * np.float32(2.0**-14), x))
def save(name, tensors, to='src'):
    head, at, body = {}, 0, b''
    for k, (dtype, x) in tensors.items(): b = x.tobytes(); head[k] = dict(dtype=dtype, shape=list(x.shape), data_offsets=[at, at + len(b)]); at += len(b); body += b
    j = json.dumps(head).encode(); open(f'{d}/{to}/{name}', 'wb').write(len(j).to_bytes(8, 'little') + j + body)
def load(p):
    with open(p, 'rb') as f: h, _ = cut.header(f); raw = f.read()
    return {k: np.frombuffer(raw, cut.WORD[v['dtype']], offset=v['data_offsets'][0], count=int(np.prod(v['shape']))).reshape(v['shape']) for k, v in h.items()}
def run(tool, *a): return subprocess.run([sys.executable, f'{here}/{tool}', *map(str, a)], capture_output=True, text=True)
def ok(r): assert r.returncode == 0, r.stdout + r.stderr; return r.stdout

L = 'model.layers.{}.mlp.{}'; gate = L.format(1, 'experts.gate_up_proj'); down = L.format(1, 'experts.down_proj'); E, K, N = 12, 256, 64
odd = numbers((E, 2 * N, K), .002); odd[0, 0, :8] = [0, 0x8000, 1, 0x7f80, 0xff80, 0x7fc1, 0x7f7f, 0x8080]; odd[-1, -1, -1] = 0; odd[3] = 0  # zeros, a subnormal, infinities, no number, the largest; the last number; an expert of zeros
even = cut.narrow((1 + rng.random((E, K, 2 * N))).astype('<f4'))  # one exponent: no outliers at all
table = 'model.layers.1.engram_layer.multi_head_embedding.embedding.weight'
shards = {'model-00001-of-00003.safetensors': {table: ('BF16', numbers((40, 96)))},
          'model-00002-of-00003.safetensors': {gate: ('BF16', odd), 'model.layers.1.self_attn.learnable_sink_param': ('F32', rng.normal(size=8).astype('<f4').view('<u4')), 'model.layers.1.self_attn.o_proj.weight': ('BF16', numbers((64, 256)))},
          'model-00003-of-00003.safetensors': {down: ('BF16', even), 'lm_head.weight': ('BF16', numbers((64, 128))), 'model.norm.weight': ('BF16', numbers((128,))), 'model.dfly_layers.0.mlp.up_proj.weight': ('BF16', numbers((64, 128)))}}
for k, v in shards.items(): save(k, v)
json.dump({'weight_map': {n: f for f, v in shards.items() for n in v}}, open(f'{d}/src/model.safetensors.index.json', 'w'))
json.dump({'text_config': {'engram_layer_head_vocab_sizes': {'2': [[10, 12], [8, 10]]}}}, open(f'{d}/src/config.json', 'w'))
names = sorted(shards); raw = {n: x for v in shards.values() for n, (_, x) in v.items()}

def decoded(p, name, r):
    """A bank's numbers one at a time, by FORMAT's words and not by cut.py's code. Also: the list says exactly where the outliers are."""
    s, e, (base,), places, them = (p[f'{name}.{k}'] for k in ('sign_mant', 'exps', 'base', 'places', 'escapes')); out, seen = np.zeros(s.size, '<u2'), []
    assert e.shape == (*s.shape[:-1], s.shape[-1] // 2) and places[-1] == s.size and len(places) == len(them); s, e = s.ravel().tolist(), e.ravel().tolist()
    for i, b in enumerate(s):
        c = e[i // 2] >> 4 if i % 2 else e[i // 2] & 15
        if c == 15: seen.append(i)
        else: out[i] = b // 128 * 32768 + (int(base) + c) * 128 + b % 128
    assert seen == places[:-1].tolist(); out[seen] = them[:-1]; return out, len(seen)

print(ok(run('cut.py', f'{d}/src', f'{d}/out', '--experts', 'lossless', '--jobs', 2)).strip()); found = {}
got = [{k: x for f in names for k, x in load(f'{d}/out/rank{r}/{f}').items()} for r in (0, 1)]
for r in (0, 1):
    whole = raw[gate].reshape(E, 2, 2, N // 2, K)[:, :, r].reshape(E, N, K); x, n = decoded(got[r], gate, r); assert np.array_equal(x, whole.ravel()); found[f'gate and up, rank {r}'] = n
    x, n = decoded(got[r], down, r); assert np.array_equal(x, raw[down][..., r * N:(r + 1) * N].ravel()) and n == 0; found[f'down, rank {r}'] = n
    for n, part in (('model.layers.1.self_attn.o_proj.weight', np.s_[:, r * 128:(r + 1) * 128]), ('lm_head.weight', np.s_[r * 32:(r + 1) * 32]), ('model.layers.1.self_attn.learnable_sink_param', np.s_[r * 4:(r + 1) * 4]), ('model.norm.weight', np.s_[:]), ('model.dfly_layers.0.mlp.up_proj.weight', np.s_[:])):
        assert np.array_equal(got[r][n], raw[n][part]), n
    assert not [k for k in got[r] if k.endswith(('.scales', '.biases')) and k != table.replace('weight', 'scales')]
assert min(found['gate and up, rank 0'], found['gate and up, rank 1']) > N * K / 4; print('every number of both ranks, decoded one by one, is the original\'s; outliers:', found)

# The header names the cut and the kind; every array lies on its own alignment.
for r in (0, 1):
    for f in names[1:]:
        with open(f'{d}/out/rank{r}/{f}', 'rb') as s: n = int.from_bytes(s.read(8), 'little'); h = json.loads(s.read(n))
        m = h.pop('__metadata__'); assert m['hy41_pack.kind'] == 'lossless' and m['hy41_pack.expert_bits'] == '12' and m['mlx_serve.tensor_part'] == f'{r}/2' and all((8 + n + t['data_offsets'][0]) % {'U8': 1, 'BF16': 2}.get(t['dtype'], 4) == 0 for t in h.values())
        assert {k for k in h if '.experts.' in k} <= set(m['mlx_serve.tensor_cut'].split(','))

four = f'{d}/four'; shutil.copytree(f'{d}/src', f'{d}/plain'); save(names[1], shards[names[1]] | {gate: ('BF16', numbers(odd.shape))}, 'plain')  # 4 bits cannot hold infinities
ok(run('cut.py', f'{d}/plain', four, '--jobs', 2))
for r in (0, 1): assert all(open(f'{d}/out/rank{r}/{names[0]}{e}', 'rb').read() == open(f'{four}/rank{r}/{names[0]}{e}', 'rb').read() for e in ('', '.sha256'))
print('the Engram shard is the 4-bit pack\'s, byte for byte')

# Without the tables, then linked from the other pack.
o = f'{d}/linked'; ok(run('cut.py', f'{d}/src', o, '--experts', 'lossless', '--no-engram')); assert not os.path.exists(f'{o}/rank0/{names[0]}'); r = run('finish.py', f'{d}/src', f'{o}/rank0'); assert r.returncode
said = []
for r in (0, 1):
    ok(run('finish.py', f'{d}/src', f'{four}/rank{r}')); print(ok(run('finish.py', f'{d}/src', f'{o}/rank{r}', '--engram', f'{four}/rank{r}')).strip()); said.append(open(f'{o}/rank{r}/config.json').read())
    assert os.path.samefile(f'{o}/rank{r}/{names[0]}', f'{four}/rank{r}/{names[0]}') and os.stat(f'{o}/rank{r}/{names[1]}').st_nlink == 1
config, old = json.loads(said[0]), json.load(open(f'{four}/rank0/config.json')); assert said[0] == said[1] and 'quantization' not in config
assert config['hy41_pack'] == {'kind': 'lossless', 'expert_bits': 12, 'matrix_bits': 16, 'drafter_bits': 16, 'ranks': 2} and old['hy41_pack'] == {'expert_bits': 4, 'drafter_bits': 8, 'ranks': 2} and old['quantization']['bits'] == 8
shutil.rmtree(four); ok(run('finish.py', f'{d}/src', f'{o}/rank0')); print('linked tables; the 4-bit pack\'s config as before; with the 4-bit pack deleted the lossless one is whole')

# Breaks: a lost shard is made again with the same bytes, the others are left alone; also when the finished ones have been sent.
o = f'{d}/out'; paths = [f'{o}/rank{r}/{f}' for r in (0, 1) for f in names]; before = {p: (open(p, 'rb').read(), os.stat(p).st_mtime_ns) for p in paths}
os.remove(paths[1]); s = ok(run('cut.py', f'{d}/src', o, '--experts', 'lossless')); assert s.count('done before') == 2, s; assert all(open(p, 'rb').read() == v[0] for p, v in before.items()) and sum(os.stat(p).st_mtime_ns != v[1] for p, v in before.items()) == 2
for p in paths: open(p + '.sent', 'w').close(); os.remove(p)
assert ok(run('cut.py', f'{d}/src', o, '--experts', 'lossless')).count('done before') == 3
for w in ((), ('--experts', 8)): r = run('cut.py', f'{d}/src', o, *w); assert r.returncode and 'is for other widths' in r.stderr
r = run('cut.py', f'{d}/src', f'{d}/no', '--experts', 'lossless', '--drafter', 4); assert r.returncode and 'no --drafter' in r.stderr; print('a lost shard is made again, sent ones count as done, another kind in the same folder is refused')

# Planted mistakes: the read-back has to stop the shard at each.
real, scan = cut.stored, cut.Tensor.scan
def number(t, u):
    v = real(t, u)
    if t.bits == 12: v[0] = v[0].copy(); v[0][1, 1, 1] ^= 1
    return v
def code(t, u):
    v = real(t, u)
    if t.bits == 12: v[1] = v[1].copy(); v[1][1, 1, 1] ^= 1
    return v
def beside(t, u):
    v = real(t, u); at = np.flatnonzero(t.codes[u] == cut.OUTLIER) if t.bits == 12 else []
    if len(at): v[0] = v[0].copy(); v[0].reshape(-1)[at[0]] ^= 128
    return v
def scanned(change):
    def f(t, file): scan(t, file); change(t)
    return f
def place(t): p, v = t.lists[1]; p = p.copy(); p[0] += 1; t.lists[1] = (p, v)
def escape(t): p, v = t.lists[0]; v = v.copy(); v[0] ^= 1; t.lists[0] = (p, v)
def fewer(t): p, v = t.lists[1]; t.lists[1] = (p[1:], v[1:]); t.outliers = cut.Each(t.outliers.rank0, len(p) - 1)
def base(t): t.base += 1
for what, s, c in (('a wrong mantissa', number, None), ('a wrong exponent', code, None), ('a wrong sign beside an outlier', beside, None), ('a wrong place', real, place), ('a wrong number in the list', real, escape), ('an outlier missing in the list', real, fewer), ('another base', real, base)):
    cut.stored = s; cut.Tensor.scan = scanned(c) if c else scan; o = f'{d}/bad'; shutil.rmtree(o, ignore_errors=True); [os.makedirs(f'{o}/rank{r}') for r in (0, 1)]
    try: cut.cut_shard(f'{d}/src', o, names[1], cut.LOSSLESS)
    except AssertionError as e: print(f'{what} stops the shard: {e}'); assert not os.path.exists(f'{o}/rank0/{names[1]}')
    else: raise SystemExit(f'{what} was not found')
print('all passed')
