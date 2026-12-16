#!/usr/bin/env python3
"""Copies mlx-serve's DeepSeek-V4.1 runner (src/plugins/deepseek_v41 at a commit) into this plugin and rewrites it to
build against the plugin kit. Every edit to the copy is made here, so a sync is repeatable:

    scripts/sync-ds41.sh <mlx-serve checkout> <rev>          # copy and rewrite, write src/ds41/DS41_COMMIT
    scripts/sync-ds41.sh --check <mlx-serve checkout> <rev>  # exit 0 when <rev> changes nothing the slice reads

What it copies:
- src/plugins/deepseek_v41/** -> src/ds41/ (same layout), less the in-tree harness tests (DROPPED) and the docs;
- from the other in-tree plugins it imports: deepseek_v4's config, contract_kit and fixture -> src/v4/ (tests cut),
  the DSpark round types of deepseek_v4.zig and the token helpers of its plugin.zig -> src/v4/ (CUTS), glm5_next's
  hyper-connection expand -> src/glm5/glm5_next.zig (CUTS) and vision.zig -> src/glm5/ (tests cut), qwen4_exp's
  ple_table.zig -> src/qwen4/ (tests cut); the Metal texts they embed -> src/glm5/kernels/, src/kernels_common/;
- the engine's DSpark round policy, spec/dflash/policy2.zig, its declarations without the tests -> src/policy2.zig
  (CUTS; its round types from the kit's `spec.rounds`), the width cut src/drafter.zig runs;
- the fp4 / fp8 decode the runner's kernels read, which mlx-serve's main does not carry (#1255's family stays with the
  plugins that use it): sdk/quant/fp4.zig whole, with its tests -> src/fp/fp4.zig (CORE), mxfp8_qmv.zig's `HEADER` ->
  src/fp/mxfp8_qmv.zig (CUTS), and their Metal texts -> src/kernels_common/, src/kernels_qmm/;
- the pack converter and its draft vocabulary -> scripts/, the long-context KLD tool -> tests/;
- the test fixtures the copied tests embed -> fixtures/, and the levers' rendered tables from the in-tree README ->
  src/ds41/LEVERS.md (the levers test embeds it in place of README.md);
- src/env.zig's accessors and the variables the copy reads -> src/env.zig (the levers renamed, below).
The rewrites:
- an import of a core file becomes the kit's export of it (`KIT`), of src/env.zig the plugin's src/env.zig, of
  sdk/testing/world.zig the plugin's src/testing/world.zig, of mlx/kernels.zig's `source` the plugin's
  src/kernel_text.zig (which embeds the copied texts); `@import("turbonax")` becomes this plugin's src/nax/root.zig
  (the NAX gathers and GEMMs main lacks, copied once; not synced here);
- `ENGRAM_RESIDENT=wired` is labelled host-only (EDITS): it mlocks host pages; GPU residency is mlx-serve's;
- `MLX_SERVE_DSV41_<X>` becomes `NVFP4_DS41_<X>`, so the levers are this plugin's options and never the in-tree
  runner's variables (the engine's own, `MLX_SERVE_DSPARK_POLICY2` and the rest, keep their names); the `Shared`
  state names likewise;
- imports of the dropped tests are removed;
- last, scripts/ds41_edits.patch: the plugin's hand edits of the copy (the runner's own state as plain vars, its GPU
  internals through the process's Host table, the copied test-world leak pair dropped), applied with no fuzz; a sync
  whose copy it no longer fits stops.
"""
import os, posixpath, re, subprocess, sys

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = 'src/plugins/deepseek_v41/'
DROPPED = {'proof_test.zig', 'streamed_test.zig', 'ablation_test.zig', 'README.md', 'AGENTS.md', 'CLAUDE.md'}
DROPPED_DIRS = ('fixtures/',)
# Whole files from other in-tree plugins, tests cut: source -> plugin path.
WHOLE = {
    'src/plugins/deepseek_v4/config.zig': 'src/v4/config.zig',
    'src/plugins/deepseek_v4/contract_kit.zig': 'src/v4/contract_kit.zig',
    'src/plugins/deepseek_v4/fixture.zig': 'src/v4/fixture.zig',
    'src/plugins/glm5_next/vision.zig': 'src/glm5/vision.zig',
    'src/plugins/qwen4_exp/ple_table.zig': 'src/qwen4/ple_table.zig',
}
# Core files mlx-serve's main does not carry, copied whole with their tests: source -> plugin path.
CORE = {
    'src/sdk/quant/fp4.zig': 'src/fp/fp4.zig',
}
# Top-level declarations cut from a large file, with the header the cut needs.
CUTS = {
    'src/plugins/deepseek_v4/deepseek_v4.zig': ('src/v4/deepseek_v4.zig',
        'const std = @import("std");\nconst log = @import("../../sdk/util/log.zig");\n',
        ['DsparkDraft', 'DsparkPhases', 'DsparkProfile', 'DsparkRound']),
    'src/plugins/deepseek_v4/plugin.zig': ('src/v4/plugin.zig',
        'const std = @import("std");\nconst abi = @import("../../abi/plugin.zig");\nconst mlx = @import("../../mlx/ffi.zig");\nconst gpa = std.heap.c_allocator;\n',
        ['deviceToken', 'Ids', 'hostToken']),
    'src/plugins/glm5_next/glm5_next.zig': ('src/glm5/glm5_next.zig',
        'const std = @import("std");\nconst kernelSource = @import("../../mlx/kernels.zig").source;\nconst mlx = @import("../../mlx/ffi.zig");\nconst Scope = @import("../../mlx/scope.zig").Scope;\n',
        ['HC', 'Collapsed', 'EXPAND_SOURCE', 'expand_kernel', 'expand', 'expandOps']),
    # The DSpark round policy (#1256's engine default, MLX_SERVE_DSPARK_POLICY2 modeled): src/drafter.zig's width cut.
    # Its engine import, the shared round types, is the kit's `spec.rounds`.
    'src/engines/mlx/spec/dflash/policy2.zig': ('src/policy2.zig',
        'const std = @import("std");\nconst policy = @import("mlx_serve").spec.rounds;\n',
        ['MAX_ROWS', 'MAX_DRAFTS', 'Costs', 'Choice', 'BASE', 'ROW', 'priorMs', 'RoundCost', 'Rate', 'ROW_TIE',
         'chooseRows', 'Calibration', 'Drafting', 'Policy', 'sigmoid']),
    # The mxfp8 reads the runner's MoE and Engram headers start from (main's lack the shared fp4 / fp8 decode).
    'src/sdk/blocks/qmm/mxfp8_qmv.zig': ('src/fp/mxfp8_qmv.zig',
        'const kernelSource = @import("../../../mlx/kernels.zig").source;\n',
        ['HEADER']),
}
TEXTS = {  # Metal texts the copies embed outside src/plugins/deepseek_v41/kernels: source -> plugin path.
    'src/plugins/glm5_next/kernels/expand.metal': 'src/glm5/kernels/expand.metal',
    'src/kernels/common/mpp_tensor.metal': 'src/kernels_common/mpp_tensor.metal',
    'src/kernels/common/mpp_tensor_ops.metal': 'src/kernels_common/mpp_tensor_ops.metal',
    'src/kernels/common/fp4_scale.metal': 'src/kernels_common/fp4_scale.metal',
    'src/kernels/qmm/mxfp8_qmv_header.metal': 'src/kernels_qmm/mxfp8_qmv_header.metal',
}
# The pack converter, its draft vocabulary and the long-context KLD tool, shipped with the plugin (levers renamed).
SHIPPED = {
    'scripts/dsv41_nvfp4_pack.py': 'scripts/dsv41_nvfp4_pack.py',
    'scripts/dsv41_draft_vocab.py': 'scripts/dsv41_draft_vocab.py',
    'scripts/dsv41_draft_vocab.txt': 'scripts/dsv41_draft_vocab.txt',
    'tests/dsv41_long_kld.py': 'tests/dsv41_long_kld.py',
    'tests/dsv41_long_kld_prep.py': 'tests/dsv41_long_kld_prep.py',
    'tests/dsv41_long_kld_fetch.sh': 'tests/dsv41_long_kld_fetch.sh',
    'tests/dsv41_long_kld_code_spec.json': 'tests/dsv41_long_kld_code_spec.json',
}
# Test fixtures the copied tests embed, at the same path from their files (`../../fixtures/` from src/ds41/).
FIXTURES = {
    'src/fixtures/dsv41_engram_token_map.bin': 'fixtures/dsv41_engram_token_map.bin',
    'src/fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json': 'fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json',
}
GGUF_FIXTURES = ('src/sdk/quant/gguf/fixtures/', 'fixtures/gguf/')
# Path edits beyond imports: the GGUF fixture blocks' folder, and the levers' rendered tables (README.md in mlx-serve,
# the blocks alone here: src/ds41/LEVERS.md).
EDITS = [('@embedFile("../../sdk/quant/gguf/fixtures/"', '@embedFile("../../fixtures/gguf/"'),
         # native.zig's `Layout` is layout.zig's; the kit names layout.zig (native.zig reaches a module it does not ship).
         ('@import("mlx_serve").quant.native.Layout', '@import("mlx_serve").quant.layout.Layout'),
         ('@embedFile("README.md")', '@embedFile("LEVERS.md")'),
         # ENGRAM_RESIDENT=wired mlocks the tables' host pages; it is not GPU residency. mlx-serve's MLX keeps every
         # no-copy buffer (the held tables' too) in its wired residency set for its life, whatever this setting says.
         ("wired: auto, then mlock'd; 0: read from disk per lookup",
          "wired: auto, then their host pages mlock'd (host only, not GPU residency: mlx-serve's MLX keeps the held tables' no-copy buffers in its wired residency set either way); 0: read from disk per lookup"),
         ("/// mlocks them, 0 or `off` reads them from disk per lookup.",
          "/// mlocks their host pages (host only: the GPU's residency of the tables is mlx-serve's MLX residency set), 0 or\n/// `off` reads them from disk per lookup."),
         ("with `wire`, mlock'd. Exact: the same bytes, only where they are read from. Frees what it took on failure.",
          "with `wire`, its host pages mlock'd (host only, not GPU residency). Exact: the same bytes, only where\n"
          "    /// they are read from. Frees what it took on failure."),
         ('if (set == .wired) ", wired" else ""', 'if (set == .wired) ", host pages mlock\'d" else ""'),
         # The reserve test starts from an empty MLX cache: the gpu-test's earlier tests leave tens of GB there, and a
         # cached buffer within two pages of the narrow array served it before the reserve could.
         ("    disarm();\n    defer disarm();\n    const s = mlx.gpuStream();\n    var active0: usize = 0;\n",
          "    disarm();\n    defer disarm();\n    try mlx.check(mlx.mlx_clear_cache());\n    const s = mlx.gpuStream();\n    var active0: usize = 0;\n")]

def edit(text):
    for a, b in EDITS:
        text = text.replace(a, b)
    return text
LEVERS_BLOCK = re.compile(r'<!-- levers:([a-z]+) -->.*?<!-- /levers:\1 -->\n', re.S)
# Where a vendored file of another in-tree plugin lives here, for imports of it.
VENDORED = {**{k: v for k, v in WHOLE.items()}, **CORE, **{k: v[0] for k, v in CUTS.items()},
            'src/env.zig': 'src/env.zig', 'src/sdk/testing/world.zig': 'src/testing/world.zig'}
KIT = {
    'src/abi/plugin.zig': 'abi.plugin', 'src/abi/quant.zig': 'abi.quant', 'src/abi/common.zig': 'abi.common',
    'src/abi/host.zig': 'abi.host',
    'src/mlx/ffi.zig': 'mlx', 'src/mlx/ops.zig': 'mlx_ops', 'src/mlx/array.zig': 'mlx_array',
    'src/mlx/device.zig': 'mlx_device', 'src/mlx/kernels.zig': 'mlx_kernels', 'src/mlx/state.zig': 'mlx_state',
    'src/mlx/scope.zig': 'mlx_scope',
    'src/sdk/util/log.zig': 'log', 'src/sdk/util/system.zig': 'system', 'src/sdk/util/shared.zig': 'util.shared',
    'src/sdk/util/io_util.zig': 'util.io_util', 'src/sdk/util/crt.zig': 'util.crt', 'src/sdk/util/err_name.zig': 'util.err_name',
    'src/sdk/root.zig': 'sdk', 'src/sdk/plugin.zig': 'sdk.plugin', 'src/sdk/testing/fixture.zig': 'sdk.fixture',
    'src/sdk/config/generation.zig': 'generation',
    'src/sdk/weights/streamed.zig': 'streamed', 'src/sdk/weights/resident.zig': 'weights.resident',
    'src/sdk/weights/load.zig': 'weights.load', 'src/sdk/weights/shard.zig': 'weights.shard',
    'src/sdk/quant/outside_model.zig': 'outside_model', 'src/sdk/quant/params.zig': 'quant.params',
    'src/sdk/quant/native.zig': 'quant.native', 'src/sdk/quant/layout.zig': 'quant.layout',
    'src/sdk/quant/outside.zig': 'quant.outside',
    'src/sdk/quant/gguf/root.zig': 'quant.gguf.root', 'src/sdk/quant/gguf/kernels.zig': 'quant.gguf.kernels',
    'src/sdk/quant/gguf/quants.zig': 'quant.gguf.quants', 'src/sdk/quant/gguf/claim.zig': 'quant.gguf.claim',
    'src/sdk/quant/gguf/contract.zig': 'quant.gguf.contract', 'src/sdk/quant/gguf/arch/deepseek41.zig': 'quant.gguf.deepseek41',
    'src/sdk/bill/prefill.zig': 'bill.prefill', 'src/sdk/bases/run.zig': 'bases.run',
    'src/sdk/testing/kernel_contract/root.zig': 'testing.kernel_contract', 'src/sdk/testing/pack_config.zig': 'testing.pack_config',
    'src/sdk/tokenizer/tokenizer.zig': 'tokenizer', 'src/sdk/spec/mtp_acceptance.zig': 'spec.mtp_acceptance',
    'src/sdk/vision/qwen_vision.zig': 'vision.qwen_vision',
    'src/sdk/blocks/embedding.zig': 'blocks.embedding',
}
BLOCK = re.compile(r'^src/sdk/blocks/([a-z_0-9]+)/([a-z_0-9]+)\.zig$')
IMPORT = re.compile(r'@import\("([^"]+\.zig)"\)(\.source\b)?')
RENAMES = [('MLX_SERVE_DSV41_', 'NVFP4_DS41_')]
SHARED = re.compile(r'(Shared(?:ThreadLocal)?\([^,]+,\s*")dsv41_')
NAX = 'src/nax/root.zig'
PATCH = 'scripts/ds41_edits.patch'
DROP_LINE = re.compile(r'^\s*_ = @import\("(proof_test|streamed_test|ablation_test)\.zig"\);\s*\n', re.M)

def git(repo, *a):
    return subprocess.run(['git', '-C', repo, *a], capture_output=True, check=True).stdout

def show(repo, rev, path):
    return git(repo, 'show', f'{rev}:{path}')

def ds_files(repo, rev):
    names = git(repo, 'ls-tree', '-r', '--name-only', rev, DS).decode().split()
    out = []
    for n in names:
        rel = n[len(DS):]
        if rel in DROPPED or rel.startswith(DROPPED_DIRS):
            continue
        out.append(n)
    return out

def strip_tests(text):
    out, skip = [], False
    for line in text.splitlines(keepends=True):
        if not skip and re.match(r'^test\b.*\{\s*$', line):
            skip = True
            continue
        if skip:
            if line.rstrip('\n') == '}':
                skip = False
            continue
        out.append(line)
    return ''.join(out)

DECL = re.compile(r'^(?:pub )?(?:const|var|fn|inline fn) ([A-Za-z_][A-Za-z_0-9]*)\b')

def cut(text, names):
    lines = text.splitlines(keepends=True)
    out = []
    for want in names:
        for i, line in enumerate(lines):
            m = DECL.match(line)
            if m and m.group(1) == want:
                break
        else:
            sys.exit(f'sync-ds41: {want} is gone from its file: redo the cut')
        start = i
        while start > 0 and lines[start - 1].lstrip().startswith('///'):
            start -= 1
        end = i
        if not line.rstrip().endswith(';'):
            end = i + 1
            while lines[end].rstrip('\n') not in ('}', '};'):
                end += 1
        out.append(''.join(lines[start:end + 1]) + '\n')
    return ''.join(out)

def kit_expr(core):
    if core in KIT:
        return '@import("mlx_serve").' + KIT[core]
    m = BLOCK.match(core)
    if m:
        return f'@import("mlx_serve").blocks.{m.group(1)}.{m.group(2)}'
    return None

def rewrite(text, src_path, dst_path, misses):
    """`src_path`: the file's path in mlx-serve; `dst_path`: its path in this plugin (both from their roots)."""
    def sub(m):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(src_path), m.group(1)))
        tail = m.group(2) or ''
        if target.startswith(DS):
            here = 'src/ds41/' + target[len(DS):]
        elif target == 'src/mlx/kernels.zig' and tail:
            here = 'src/kernel_text.zig'
        elif target in VENDORED:
            here = VENDORED[target]
        else:
            e = kit_expr(target)
            if e is None:
                misses.add(f'{src_path}: {target}')
                return m.group(0)
            return e + tail
        rel = posixpath.relpath(here, posixpath.dirname(dst_path))
        return f'@import("{rel}"){tail}'
    text = IMPORT.sub(sub, text)
    text = text.replace('@import("turbonax")', '@import("%s")' % posixpath.relpath(NAX, posixpath.dirname(dst_path)))
    text = DROP_LINE.sub('', text)
    return edit(text)

def rename(text):
    for a, b in RENAMES:
        text = text.replace(a, b)
    return SHARED.sub(r'\1nvfp4_ds41_', text)

ENV_VAR = re.compile(r'^\s*pub const ([A-Z][A-Z0-9_]*): Var = .*;\s*$')

def env_file(repo, rev, corpus):
    """src/env.zig's accessors (the test world's and flip proof's cut) with only the variables the copy names."""
    src = edit(show(repo, rev, 'src/env.zig').decode())
    head, rest = src.split('pub const vars = struct {\n', 1)
    body, _tests = rest.split('\n};\n', 1)
    w0 = head.index('// ── the test world')
    w1 = head.index('const c = struct {')
    head = head[:w0] + head[w1:]
    keep = []
    for line in body.splitlines():
        m = ENV_VAR.match(line)
        if not m:
            continue
        name = rename(m.group(1))
        if name.startswith('NVFP4_DS41_') or re.search(r'\b' + name + r'\b', corpus) or name == 'MLX_SERVE_DIAG':
            keep.append(rename(line))
    head = head.replace('src/env.zig', "this plugin's src/env.zig")
    note = ('//! This plugin\'s copy of mlx-serve\'s src/env.zig (scripts/sync_ds41.py): its accessors, and only the variables\n'
            '//! the copied runner reads. The runner\'s levers are `NVFP4_DS41_<NAME>` here (mlx-serve\'s in-tree runner\n'
            '//! reads `MLX_SERVE_DSV41_<NAME>`).\n')
    return note + head + 'pub const vars = struct {\n' + '\n'.join(keep) + '\n};\n'

def slice_paths(repo, rev):
    return ds_files(repo, rev) + list(WHOLE) + list(CORE) + list(CUTS) + list(TEXTS) + list(SHIPPED) + list(FIXTURES) + [GGUF_FIXTURES[0], DS + 'README.md', 'src/env.zig']

def write(path, data):
    full = os.path.join(PLUGIN, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'wb') as f:
        f.write(data)

def created_by_patch():
    """The paths scripts/ds41_edits.patch creates: a file whose first hunk starts at line 0 of an empty file."""
    out, cur = [], None
    with open(os.path.join(PLUGIN, PATCH), encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('+++ b/'):
                cur = line[len('+++ b/'):].split('\t')[0].rstrip('\n')
            elif cur is not None and line.startswith('@@ -0,0 '):
                out.append(cur)
                cur = None
            elif line.startswith('@@'):
                cur = None
    return out

def sync(repo, rev):
    sha = git(repo, 'rev-parse', rev).decode().strip()
    misses = set()
    corpus = []
    ds = ds_files(repo, sha)
    for n in ds:
        dst = 'src/ds41/' + n[len(DS):]
        data = show(repo, sha, n)
        if n.endswith('.zig'):
            data = rename(rewrite(data.decode(), n, dst, misses)).encode()
        elif n.endswith(('.txt', '.metal')):
            data = rename(edit(data.decode())).encode()
        corpus.append(data.decode(errors='replace'))
        write(dst, data)
    for n, dst in WHOLE.items():
        t = strip_tests(show(repo, sha, n).decode())
        t = rename(rewrite(t, n, dst, misses))
        corpus.append(t)
        write(dst, t.encode())
    for n, dst in CORE.items():
        t = rename(rewrite(show(repo, sha, n).decode(), n, dst, misses))
        corpus.append(t)
        write(dst, t.encode())
    for n, (dst, header, names) in CUTS.items():
        t = f'//! Cut from mlx-serve {n} by scripts/sync_ds41.py: only what the runner names.\n\n' + header + '\n' + cut(show(repo, sha, n).decode(), names)
        t = rename(rewrite(t, n, dst, misses))
        corpus.append(t)
        write(dst, t.encode())
    for n, dst in TEXTS.items():
        write(dst, show(repo, sha, n))
    for n, dst in SHIPPED.items():
        data = show(repo, sha, n)
        write(dst, data if n.endswith('.txt') else rename(data.decode()).encode())
        if n.endswith(('.py', '.sh')):
            os.chmod(os.path.join(PLUGIN, dst), 0o755)
    for n, dst in FIXTURES.items():
        write(dst, show(repo, sha, n))
    for n in git(repo, 'ls-tree', '-r', '--name-only', sha, GGUF_FIXTURES[0]).decode().split():
        write(GGUF_FIXTURES[1] + n[len(GGUF_FIXTURES[0]):], show(repo, sha, n))
    readme = rename(edit(show(repo, sha, DS + 'README.md').decode()))
    blocks = [m.group(0) for m in LEVERS_BLOCK.finditer(readme)]
    write('src/ds41/LEVERS.md', ('# nvfp4_ds41 switches\n\nRendered from src/ds41/levers.zig (its test holds each block to the table); copied from mlx-serve\'s\n'
                                 'src/plugins/deepseek_v41/README.md by scripts/sync_ds41.py, the levers renamed `NVFP4_DS41_<NAME>`.\n\n'
                                 + '\n'.join(blocks)).encode())
    write('src/env.zig', env_file(repo, sha, '\n'.join(corpus)).encode())
    # The files the patch creates (the plugin's own files in the copy) come from the patch alone: a copy left from an
    # earlier sync goes first, so the patch applies to a tree that has them and to one that does not.
    for p in created_by_patch():
        if os.path.lexists(os.path.join(PLUGIN, p)):
            os.remove(os.path.join(PLUGIN, p))
    if subprocess.run(['patch', '-p1', '-s', '-N', '-F', '0', '-i', PATCH], cwd=PLUGIN).returncode != 0:
        sys.exit(f'sync-ds41: {PATCH} does not apply to the copy at {sha[:9]}: redo the edits')
    write('src/ds41/DS41_COMMIT', (sha + '\n').encode())
    if misses:
        sys.exit('sync-ds41: imports with no kit export:\n  ' + '\n  '.join(sorted(misses)))
    print(f'sync-ds41: {len(ds)} runner files at {sha[:9]}')

def check(repo, rev):
    pin = open(os.path.join(PLUGIN, 'src/ds41/DS41_COMMIT')).read().strip()
    changed = git(repo, 'diff', '--name-only', pin, rev, '--', *slice_paths(repo, rev)).decode().split()
    if not changed:
        print(f'pin holds: {rev} changes nothing the slice reads since {pin[:9]}')
        return 0
    print(f'sync due: {rev} changes the slice since {pin[:9]}:')
    for c in changed:
        print('  ' + c)
    return 1

if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == '--check':
        sys.exit(check(a[1], a[2]))
    if len(a) != 2:
        sys.exit(__doc__)
    sync(a[0], a[1])
