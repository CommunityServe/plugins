"""cut.py SOURCE OUT [--experts 4|5|6|8|lossless] [--drafter 8|6|5|4] [--no-engram] [--jobs N] [--shards 1,5-9] [--keep-gb 20] [--free-gb 20]

Makes the two rank packs of Hy4.1-flash from the BF16 original: OUT/rank0 and OUT/rank1. Every source shard found in SOURCE becomes one shard
of the same name in each pack, so shards can be cut in any order and on several machines. SOURCE is only read.

A shard is written front to back as NAME.tmp, read back from the disk, compared with the source (sha256 of the bytes, then every number),
renamed, and gets NAME.sha256 beside it. A second run skips the shards that have all this.

Rounding: scales and biases are those of MLX's `mx.quantize`, stored in BF16. The codes differ from `mx.quantize` on purpose: it picks them for the
float32 scales and rounds those to BF16 afterwards; here each code is the nearest one for the scale and bias that are stored.

--experts lossless: every number of the pack is the original's. The experts take 12 bits: sign and mantissa in a byte, and in half a byte the exponent less the
tensor's base; numbers outside those 15 exponents stand in a list with their places (`arrays`). All other matrices and the drafter stay BF16. The Engram tables are exact in
every pack, and their shards come out as the same bytes as with --experts 4: --no-engram leaves them out, and `finish.py` links them from a pack that is there.

Another program may carry finished shards away: once the other side has checked one, it writes NAME.sent and then deletes NAME (never NAME.sha256). Such a shard
counts as done. No new shard is started while OUT holds more than --keep-gb of shards not sent, those being cut counted in; so without such a program give
--keep-gb the size of both packs. A shard is started only if --free-gb stay free on the disk when it and those being cut are written; the largest that fits goes first. `finish.py` completes a pack where all its shards are."""
import argparse, collections, hashlib, json, os, re, shutil, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
os.environ['OPENBLAS_NUM_THREADS'] = '1'  # the shards are what runs in parallel
import numpy as np

GROUP, CHUNK = 64, 8 << 20
np.seterr(all='ignore')

# ── What becomes of a tensor ──
# Both ranks hold the drafter (dfly_layers) whole; only its product over the vocabulary is shared, as the head is.

L = r'^model\.layers\.\d+\.'
EXPERTS = re.compile(L + r'mlp\.experts\.(gate_up_proj|down_proj)$')
ENGRAM = re.compile(L + r'engram_layer\.multi_head_embedding\.embedding\.weight$')
EIGHT = re.compile(r'^(lm_head|model\.(dfly_)?layers\..*\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|linear_gate|o_proj|gate_proj|up_proj|down_proj|'
                   r'routed_expert_down_proj|routed_expert_up_proj|value_proj|key_projs\.\d+|eh_proj|out_proj))\.weight$')
ROWS = re.compile(r'^(lm_head|model\.dfly_layers\.logit_correction\.out_proj)\.weight$|' + L + r'(self_attn\.(learnable_sink_param|(q_b_proj|kv_b_proj|linear_gate)\.weight)|mlp\.(shared_experts\.)?(gate_proj|up_proj)\.weight)$')
DRAFTER = re.compile(r'^model\.dfly_layers\.(?!.*\.kv_b_proj\.)')  # `kv_b_proj` stays at 8 bits: the attention kernels read no other codes there
COLS = re.compile(L + r'(self_attn\.o_proj\.weight|mlp\.(shared_experts\.)?down_proj\.weight|mlp\.experts\.down_proj)$')

Width = collections.namedtuple('Width', 'experts drafter', defaults=(8,))  # bits; every other matrix has 8, in the lossless pack 16
LOSSLESS, OUTLIER = Width(12, 16), 15  # the code of a number whose exponent is not one of the 15 behind the base
Each = collections.namedtuple('Each', 'rank0 rank1')  # the lengths of a list that is not the same for both ranks

class Tensor:
    """One source tensor: `bits` 4 to 8 = MLX affine, 12 = without loss, 'fp8' = FP8 rows, None = as it is; `cut` 'rows', 'cols', 'pairs' (gate rows and up rows apart) or None."""
    def __init__(self, name, head, base, config, width):
        self.name, self.dtype, self.shape = name, head['dtype'], head['shape']
        self.at, self.size = base + head['data_offsets'][0], head['data_offsets'][1] - head['data_offsets'][0]
        self.bits = width.experts if EXPERTS.match(name) else (None if width == LOSSLESS else width.drafter if DRAFTER.match(name) else 8) if EIGHT.match(name) else 'fp8' if ENGRAM.match(name) else None
        self.cut = 'pairs' if name.endswith('.experts.gate_up_proj') else 'rows' if ROWS.match(name) or self.bits == 'fp8' else 'cols' if COLS.match(name) else None
        n = self.shape[0]; self.edge = n // 2
        if self.bits == 'fp8':  # rank 0 holds the rows of the first half of the hash heads
            sizes = sum(config['engram_layer_head_vocab_sizes'][str(int(name.split('.')[2]) + 1)], []); self.edge = sum(sizes[:len(sizes) // 2])
            assert sum(sizes) == n, name
        elif self.bits: assert self.dtype == 'BF16' and self.shape[-1] % (GROUP * (2 if self.cut == 'cols' else 1)) == 0, name
        if self.cut == 'cols': assert self.shape[-1] % 2 == 0, name
        if self.cut in ('rows', 'pairs'): assert self.shape[-2 if self.cut == 'pairs' else 0] % (4 if self.cut == 'pairs' else 2) == 0, name
    def arrays(self):
        """(name, dtype, uncut shape) of what the pack stores, the large array first."""
        *lead, w = self.shape; stem = self.name.removesuffix('.weight')
        if self.bits is None: return [(self.name, self.dtype, self.shape)]
        if self.bits == 'fp8': return [(stem + '.weight', 'U8', self.shape), (stem + '.scales', 'BF16', [*lead, 1])]
        if self.bits == 12:  # `outliers`: how many each rank has, and an end mark
            return [(stem + '.sign_mant', 'U8', self.shape), (stem + '.exps', 'U8', [*lead, w // 2]), (stem + '.base', 'I32', Each(1, 1)), (stem + '.places', 'U32', self.outliers), (stem + '.escapes', 'BF16', self.outliers)]
        return [(stem + '.weight', 'U32', [*lead, w * self.bits // 32])] + [(f'{stem}.{k}', 'BF16', [*lead, w // GROUP]) for k in ('scales', 'biases')]
    def part_shape(self, shape, rank):
        if isinstance(shape, Each): return [shape[rank]]
        s = list(shape)
        if self.cut == 'rows': s[0] = self.edge if rank == 0 else s[0] - self.edge
        elif self.cut == 'pairs': s[-2] //= 2
        elif self.cut == 'cols': s[-1] //= 2
        return s
    def part(self, x, first, rank):
        """The rank's part of `x`, rows `first`.. of a whole array."""
        if self.cut == 'rows': k = max(0, min(len(x), self.edge - first)); return x[k:] if rank else x[:k]
        if self.cut == 'pairs': e, r, w = x.shape; return x.reshape(e, 2, 2, r // 4, w)[:, :, rank].reshape(e, r // 2, w)
        if self.cut == 'cols': w = x.shape[-1] // 2; return x[..., rank * w:(rank + 1) * w]
        return x
    def join(self, a, b):
        """The inverse of `part` for the same rows of both ranks."""
        if self.cut == 'rows': return np.concatenate([a, b])
        if self.cut == 'pairs': e, r, w = a.shape; return np.stack([a.reshape(e, 2, r // 2, w), b.reshape(e, 2, r // 2, w)], 2).reshape(e, 2 * r, w)
        if self.cut == 'cols': return np.concatenate([a, b], -1)
        assert a.tobytes() == b.tobytes(), self.name; return a
    def chunks(self, file):
        """(first row, raw rows) of the source, about CHUNK bytes at a time."""
        n = self.shape[0]; row = self.size // n; step = max(1, CHUNK // row)
        for i in range(0, n, step):
            k = min(step, n - i); file.seek(self.at + i * row); b = file.read(k * row); assert len(b) == k * row, 'short read'
            yield i, np.frombuffer(b, WORD[self.dtype]).reshape(k, *self.shape[1:])

    def scan(self, file):
        """Bits 12: finds the base, the 15 exponents that most numbers have, and each rank's outliers: their places in its part in rising order, and their numbers."""
        h = sum(np.bincount(u.ravel(), minlength=65536) for _, u in self.chunks(file)).reshape(2, 256, 128).sum((0, 2)); c = np.concatenate([[0], np.cumsum(h)]); self.base = int((c[OUTLIER:] - c[:-OUTLIER])[:240].argmax())  # code 15 is a finite exponent too: the kernels rely on it
        e = (np.arange(65536) >> 7 & 255) - self.base; self.codes = np.where((e < 0) | (e >= OUTLIER), OUTLIER, e).astype('u1'); found = ([], [])
        for first, u in self.chunks(file):
            for r in (0, 1): x = self.part(u, first, r).reshape(-1); at = np.flatnonzero(self.codes[x] == OUTLIER); found[r].append((at + first * (x.size // len(u)), x[at])); size = x.size // len(u) * self.shape[0]
        # The end mark: a place behind the last number. No list is empty then.
        self.lists = [(np.concatenate([p for p, _ in f] + [[size]]).astype('<u4'), np.concatenate([v for _, v in f] + [[0]]).astype('<u2')) for f in found]; self.outliers = Each(*(len(p) for p, _ in self.lists))

WORD = {'BF16': '<u2', 'F32': '<u4', 'I32': '<u4', 'U32': '<u4', 'U8': 'u1'}

# ── Numbers ──

def wide(u): return (u.astype('<u4') << 16).view('<f4')
def narrow(f): u = f.astype('<f4', copy=False).view('<u4'); return ((u + 0x7fff + (u >> 16 & 1)) >> 16).astype('<u2')  # nearest even

def affine(x, bits):
    """Codes [.., w] as bytes, scales and biases [.., w / 64] in BF16: those of MLX's `quantize`, the codes nearest for them."""
    v = x.reshape(*x.shape[:-1], -1, GROUP); lo, hi, n = v.min(-1), v.max(-1), np.float32(2**bits - 1)
    neg = np.abs(lo) > np.abs(hi); s = np.maximum((hi - lo) / n, np.float32(1e-7)); s = np.where(neg, s, -s); e = np.where(neg, lo, hi)
    q = np.rint(e / s); on = q != 0; s = narrow(np.where(on, e / np.where(on, q, 1), s)); b = narrow(np.where(on, e, np.float32(0)))
    return np.clip(np.rint((v - wide(b)[..., None]) / wide(s)[..., None]), 0, n).astype('u1').reshape(x.shape), s, b
def pack(c, bits):
    """Codes as MLX's words: one stream of bits, the first code in the lowest."""
    if bits == 8: return c.view('<u4')
    if bits == 4: return (c[..., 0::2] | c[..., 1::2] << 4).view('<u4')
    w = sum(c[..., k::8].astype('<u8') << np.uint64(k * bits) for k in range(8))
    return np.ascontiguousarray(w[..., None].view('u1')[..., :bits]).reshape(*c.shape[:-1], -1).view('<u4')
def unpack(w, bits):
    b = np.ascontiguousarray(w).view('u1'); b = b.reshape(*w.shape[:-1], -1, bits); v = np.zeros((*b.shape[:-1], 8), 'u1'); v[..., :bits] = b
    v = v.view('<u8'); return np.concatenate([(v >> np.uint64(k * bits) & np.uint64(2**bits - 1)).astype('u1') for k in range(8)], -1).reshape(*w.shape[:-1], -1)

FP8 = np.array([(-1 if c & 128 else 1) * ((c & 7) / 8 * 2**-6 if c & 120 == 0 else (1 + (c & 7) / 8) * 2.0**((c >> 3 & 15) - 7)) for c in range(256)], '<f4')
def fp8_codes():
    """The FP8 E4M3 code of every BF16 number: clamped to 448, nearest, a tie to the even code; zero is always code 0."""
    x = np.minimum(np.abs(np.nan_to_num(wide(np.arange(65536, dtype='<u2')))), 448); g = FP8[:127]
    i = np.searchsorted(g, x).clip(1, 126); lo, hi = x - g[i - 1], g[i] - x
    c = np.where((lo < hi) | ((lo == hi) & (i % 2 == 1)), i - 1, i); return np.where((np.arange(65536) >> 15 == 1) & (c > 0), c | 128, c).astype('u1')
CODES = fp8_codes()
def fp8(u):
    """HF's `_fp8_round_trip` on BF16 rows, kept as code and BF16 scale."""
    x = wide(u); s = narrow(np.maximum(np.abs(x).max(-1, keepdims=True), wide(narrow(np.float32([1e-12])))) / np.float32(448)); return CODES[narrow(x / wide(s))], s
def fp8_again(u):
    """The same result as BF16 numbers, by rounding the bits instead of looking codes up."""
    x = wide(u); s = wide(narrow(np.abs(x).max(-1, keepdims=True).clip(1e-12) / np.float32(448))); y = wide(narrow(x / s)); m = np.minimum(np.abs(y), np.float32(448))
    b = m.view('<u4'); big = ((b + 0x7ffff + (b >> 20 & 1)) >> 20 << 20).view('<f4'); q = np.where(m < 2.0**-6, np.rint(m * 512) / np.float32(512), big)
    return narrow(np.where(q == 0, 0, np.copysign(q, y)) * s)

SIGN_MANT = (np.arange(65536) >> 8 & 128 | np.arange(65536) & 127).astype('u1')  # of every BF16 number

def stored(t, u):
    """The arrays of `Tensor.arrays` for the raw rows `u`."""
    if t.bits is None: return [u]
    if t.bits == 'fp8': return list(fp8(u))
    if t.bits == 12: c = t.codes[u]; return [SIGN_MANT[u], c[..., 0::2] | c[..., 1::2] << 4]
    c, s, b = affine(wide(u), t.bits); return [pack(c, t.bits), s, b]

# ── One shard ──

def header(file):
    n = int.from_bytes(file.read(8), 'little'); h = json.loads(file.read(n)); h.pop('__metadata__', None); return h, 8 + n
def forget(file):
    """Drops the file from the page cache, so that the check reads the disk. Linux only; elsewhere the check may read memory."""
    if hasattr(os, 'posix_fadvise'): os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
class Output:
    """One output shard, written front to back."""
    def __init__(self, path): self.path, self.sum = path, hashlib.sha256(); self.file = open(path + '.tmp', 'wb')
    def write(self, b): self.file.write(b); self.sum.update(b)
    def close(self): self.file.flush(); os.fsync(self.file.fileno()); forget(self.file); self.file.close(); return self.sum.hexdigest()
    def commit(self, digest):
        for old in ('.sent', '.sha256'):
            if os.path.exists(self.path + old): os.remove(self.path + old)
        os.rename(self.path + '.tmp', self.path)
        with open(self.path + '.sha256.tmp', 'w') as f: f.write(f'{digest}  {os.path.basename(self.path)}\n')
        os.rename(self.path + '.sha256.tmp', self.path + '.sha256')

def rank_header(order, rank, width):
    """The output's first bytes, and name -> (offset in the file, dtype, shape)."""
    h, at, whole, cut = {}, 0, 0, []
    size = lambda dtype, shape: int(np.prod(shape, dtype=np.int64)) * np.dtype(WORD[dtype]).itemsize
    for t, (name, dtype, shape) in order:
        s = t.part_shape(shape, rank); n = size(dtype, s); h[name] = dict(dtype=dtype, shape=s, data_offsets=[at, at + n]); at += n; whole += size(dtype, [sum(shape)] if isinstance(shape, Each) else shape)
        if t.cut: cut.append(name)
    meta = {'format': 'mlx', 'hy41_pack.expert_bits': str(width.experts)} | ({'hy41_pack.kind': 'lossless'} if width == LOSSLESS else {})
    if any(DRAFTER.match(t.name) for t, _ in order): meta['hy41_pack.drafter_bits'] = str(width.drafter)
    if cut: meta |= {'mlx_serve.tensor_part': f'{rank}/2', 'mlx_serve.tensor_cut': ','.join(cut), 'mlx_serve.tensor_whole': ''}
    def text(): j = json.dumps({'__metadata__': meta, **h}, separators=(',', ':')).encode(); return j + b' ' * (-len(j) % 8)
    if cut: meta['mlx_serve.tensor_whole'] = str(whole + 8 + len(text()))
    j = text(); base = 8 + len(j)
    return len(j).to_bytes(8, 'little') + j, {k: (base + v['data_offsets'][0], v['dtype'], v['shape']) for k, v in h.items()}, base + at

def tables(heads): return all(ENGRAM.match(k) for k in heads)  # a shard of nothing but Engram tables
def plan(source, out, name, width, src, count):
    """The shard's tensors, its arrays in the order of the file, both headers and both paths. `count` gives a tensor of 12 bits its `outliers`."""
    with open(f'{source}/config.json') as f: config = json.load(f)['text_config']
    heads, base = header(src)
    if width == LOSSLESS and tables(heads): width = Width(4)  # the same file in both packs
    ts = [Tensor(k, v, base, config, width) for k, v in sorted(heads.items(), key=lambda e: e[1]['data_offsets'])]
    assert base + max(v['data_offsets'][1] for v in heads.values()) == os.fstat(src.fileno()).st_size, f'{name}: the source is not complete'
    [count(t) for t in ts if t.bits == 12]
    # Four-byte words first, then bytes (rows of whole words), then BF16: every array lies on its own alignment without gaps.
    rank_of = {'U32': 0, 'F32': 0, 'I32': 0, 'U8': 1, 'BF16': 2}
    order = sorted(((t, a) for t in ts for a in t.arrays()), key=lambda e: rank_of[e[1][1]]); return ts, order, [rank_header(order, r, width) for r in (0, 1)], [f'{out}/rank{r}/{name}' for r in (0, 1)]
def cut_shard(source, out, name, width):
    with open(f'{source}/{name}', 'rb') as src:
        ts, order, parts, outs = plan(source, out, name, width, src, lambda t: t.scan(src)); lossless = [t for t in ts if t.bits == 12]
        if lossless: replace(f'{out}/{name}.outliers', json.dumps({t.name: t.outliers for t in lossless}))
        o = [Output(p) for p in outs]; [w.write(p[0]) for w, p in zip(o, parts)]; small = {}
        for t in lossless: small |= {f'{t.name}.base': [[np.int32(t.base).tobytes()]] * 2, f'{t.name}.places': [[p.tobytes()] for p, _ in t.lists], f'{t.name}.escapes': [[v.tobytes()] for _, v in t.lists]}
        for t, (n, _, _) in order:
            if n in small:
                for r in (0, 1): [o[r].write(x) for x in small[n][r]]
                del small[n]; continue
            for first, u in t.chunks(src):
                for i, (x, (m, _, _)) in enumerate(zip(stored(t, u), t.arrays())):
                    for r in (0, 1):
                        b = np.ascontiguousarray(t.part(x, first, r)).tobytes()
                        o[r].write(b) if i == 0 else small.setdefault(m, ([], []))[r].append(b)
        sums = [w.close() for w in o]; report = check(src, ts, [p + '.tmp' for p in outs], sums, parts); [w.commit(d) for w, d in zip(o, sums)]
    return f'{name}: {sum(t.size for t in ts) / 1e9:.2f} GB -> 2 x {parts[0][2] / 1e9:.2f} GB; ' + report

def replace(path, text):
    with open(path + '.tmp', 'w') as f: f.write(text)
    os.rename(path + '.tmp', path)
def done(path, head, size):
    """Checked before, and either still here or sent. The file is looked at first: a sender writes .sent before it deletes."""
    if not os.path.exists(path + '.sha256'): return False
    try:
        with open(path, 'rb') as f:
            if os.fstat(f.fileno()).st_size == size and f.read(len(head)) == head: return True
    except FileNotFoundError: pass
    return os.path.exists(path + '.sent')
def still_to_write(source, out, name, width):
    """The bytes of both outputs, 0 if they were made before. Before the first cut of a lossless shard nobody has counted its outliers: 1 in 200 is more than any bank of the release has."""
    try:
        with open(f'{out}/{name}.outliers') as f: counted = json.load(f)
    except FileNotFoundError: counted = None
    def count(t): t.outliers = Each(*(counted[t.name] if counted else [t.size // 800] * 2)); guessed.append(not counted)
    guessed = []
    with open(f'{source}/{name}', 'rb') as src: _, _, parts, outs = plan(source, out, name, width, src, count)
    return 0 if not any(guessed) and all(done(p, *q[::2]) for p, q in zip(outs, parts)) else sum(q[2] for q in parts)
def unsent(out):
    """Bytes of the finished shards in OUT that no one has carried away yet."""
    n = 0
    for r in (0, 1):
        for e in os.scandir(f'{out}/rank{r}'):
            if e.name.endswith('.safetensors') and not os.path.exists(e.path + '.sent'):
                try: n += os.path.getsize(e.path)
                except FileNotFoundError: pass  # sent just now
    return n

def check(src, ts, paths, sums, parts):
    """Reads both outputs back: the bytes are the written ones, and both halves joined and decoded give the source's numbers. Returns the errors."""
    for p, d in zip(paths, sums):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            while b := f.read(CHUNK): h.update(b)
        assert h.hexdigest() == d, f'{p}: the disk gives back other bytes'
    files = [open(p, 'rb') for p in paths]
    def rows(r, t, name, first, count):
        at, dtype, shape = parts[r][1][name]
        if t and t.cut == 'rows': first, count = (min(first, t.edge), max(0, min(first + count, t.edge) - first)) if r == 0 else (max(0, first - t.edge), max(0, first + count - max(first, t.edge)))
        n = int(np.prod(shape[1:], dtype=np.int64)) * np.dtype(WORD[dtype]).itemsize; files[r].seek(at + first * n)
        return np.frombuffer(files[r].read(count * n), WORD[dtype]).reshape(count, *shape[1:])
    def exact(r, t, first, count, lists):
        """BF16 numbers of the experts `first`.. of a rank's part, from nothing but the file. Every place with the outliers' code has to be in the list, and no other."""
        s, e = (rows(r, t, f'{t.name}.{k}', first, count) for k in ('sign_mant', 'exps')); base, places, escapes = lists; s = s.astype('<u2'); c = np.stack([e & 15, e >> 4], -1).reshape(s.shape); x = (s & 128) << 8 | (c + base).astype('<u2') << 7 | s & 127
        n = x.size // max(1, count); a, b = np.searchsorted(places, [first * n, (first + count) * n]); assert np.array_equal(places[a:b] - first * n, np.flatnonzero(c == OUTLIER)), f'{t.name}: the list of outliers has other places than the codes'
        v = x.reshape(-1); at = places[a:b] - first * n; assert np.array_equal(v[at] & 0x807f, escapes[a:b] & 0x807f), f'{t.name}: an outlier has another sign or mantissa beside its code than in the list'
        v[at] = escapes[a:b]; return x
    def lists(r, t):
        b, p, v = (rows(r, None, f'{t.name}.{k}', 0, 1 if k == 'base' else t.outliers[r]) for k in ('base', 'places', 'escapes')); assert p[-1] == int(np.prod(t.part_shape(t.shape, r), dtype=np.int64)) and v[-1] == 0, f'{t.name}: no end mark'; return int(b[0]), p.astype('i8'), v
    worst, outliers = {}, []
    for t in ts:
        err = ref = 0.0
        if t.bits == 12:
            side = [lists(r, t) for r in (0, 1)]; assert side[0][0] == side[1][0], t.name
            for first, u in t.chunks(src): assert t.join(*(exact(r, t, first, len(u), side[r]) for r in (0, 1))).tobytes() == u.tobytes(), f'{t.name}: a number differs from the original'
            outliers.append(f'{t.name} base {side[0][0]}, {1e4 * (sum(t.outliers) - 2) / (t.size // 2):.2f} outliers in 10,000'); continue
        for first, u in t.chunks(src):
            got = [t.join(rows(0, t, n, first, len(u)), rows(1, t, n, first, len(u))) for n, _, _ in t.arrays()]
            if t.bits is None: assert got[0].tobytes() == u.tobytes(), t.name; continue
            if t.bits == 'fp8': assert np.array_equal(narrow(FP8[got[0]] * wide(got[1])), fp8_again(u)), t.name; continue
            x = wide(u); s, b = (np.repeat(wide(g), GROUP, -1) for g in got[1:]); d = unpack(got[0], t.bits) * s + b - x
            assert np.all(np.abs(d) <= 2 * np.abs(s) + 1e-30), f'{t.name}: a number is more than two steps off'
            err += float(np.vdot(d, d)); ref += float(np.vdot(x, x))
        if ref: worst[t.bits] = max(worst.get(t.bits, (0, '')), ((err / ref)**.5, t.name))
    [f.close() for f in files]
    return 'read back, ' + (', '.join(f'largest {k}-bit error {100 * v:.2f} % rms ({n})' for k, (v, n) in worst.items()) or 'equal to the source') + ''.join(f'; {x}' for x in outliers)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('out'); p.add_argument('--experts', choices=('4', '5', '6', '8', 'lossless'), default='4'); p.add_argument('--drafter', type=int, choices=(4, 5, 6, 8)); p.add_argument('--no-engram', action='store_true')
    p.add_argument('--jobs', type=int, default=4); p.add_argument('--shards'); p.add_argument('--keep-gb', type=float, default=20); p.add_argument('--free-gb', type=float, default=20); a = p.parse_args()
    if a.experts == 'lossless' and a.drafter: p.error('the lossless pack holds the drafter as it is: no --drafter')
    width = LOSSLESS if a.experts == 'lossless' else Width(int(a.experts), a.drafter or 8)
    source, out = os.path.realpath(a.source), os.path.realpath(a.out)
    assert os.path.commonpath([source, out]) != source, 'OUT must lie outside SOURCE'
    names = [f for f in sorted(os.listdir(source)) if f.endswith('.safetensors')]
    if a.shards:
        want = set(); [want.update(range(int(x.split('-')[0]), int(x.split('-')[-1]) + 1)) for x in a.shards.split(',')]; names = [f for f in names if int(f.split('-')[1]) in want]
    if a.no_engram:
        def heads(f):
            with open(f'{source}/{f}', 'rb') as s: return header(s)[0]
        names = [f for f in names if not tables(heads(f))]
    for r in (0, 1): os.makedirs(f'{out}/rank{r}', exist_ok=True)
    try:  # a sent shard cannot be looked at any more, so the folder itself says what it is for
        with open(f'{out}/widths', 'x') as f: f.write(str(width))
    except FileExistsError:
        with open(f'{out}/widths') as f: old = f.read(); assert old == str(width), f'{out} is for other widths: {old}'
    size = {f: still_to_write(source, out, f, width) for f in names}; todo = sorted((f for f in names if size[f]), key=lambda f: -size[f])
    [print(f'{f}: done before') for f in names if not size[f]]
    with ProcessPoolExecutor(a.jobs) as pool:
        running, waiting = {}, False
        while todo or running:
            cutting = sum(size[f] for f in running.values()); held, free = unsent(out) + cutting, shutil.disk_usage(out).free - cutting; fits = [f for f in todo if free - size[f] >= a.free_gb * 1e9]; full = held > a.keep_gb * 1e9 or not fits
            if todo and full != waiting and len(running) < a.jobs: waiting = full; print(f'{"waiting" if full else "going on"}: {held / 1e9:.2f} GB not sent or being cut (limit {a.keep_gb:g}), {free / 1e9:.0f} GB free (at least {a.free_gb:g}), {len(todo)} shards to go', flush=True)
            if todo and not full and len(running) < a.jobs: f = fits[0]; todo.remove(f); running[pool.submit(cut_shard, source, out, f, width)] = f; continue
            if running:
                for j in wait(running, timeout=2, return_when=FIRST_COMPLETED)[0]: running.pop(j); print(j.result(), flush=True)
            else: time.sleep(2)
    print(f'{len(names)} shards done')
