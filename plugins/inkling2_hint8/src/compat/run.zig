const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = kit.abi.plugin;
const block = @import("block.zig");
const row_exact = @import("row_exact.zig");
const prefillHeadDimFused = kit.blocks.attention.attn256.prefillHeadDimFused;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;

pub const PREFILL_EVAL_MIN_SEQ: c_int = 32;
pub const EVAL_EVERY_N_LAYERS: u32 = 48;
pub const PREFILL_EVAL_CADENCE_DEFAULT: u32 = 4;
pub const PREFILL_EVAL_TRANSIENT_BUDGET: u64 = 2 << 30;
pub const TAIL_MERGE_MAX: usize = 512;
pub const MAX_BATCH_ROWS = 32;

fn spliceRows(h: mlx.mlx_array, token_ids: mlx.mlx_array, vision_emb: mlx.mlx_array, placeholder_ids: []const u32, row_offset: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const h_shape = mlx.getShape(h);
    var mask_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_2d);
    const ids_shape = mlx.getShape(token_ids);
    try mlx.check(mlx.mlx_zeros(&mask_2d, ids_shape.ptr, ids_shape.len, .bool_, s));
    for (placeholder_ids) |extra_id| {
        if (extra_id == 0) continue;
        const extra_arr = mlx.mlx_array_new_int(@intCast(extra_id));
        defer _ = mlx.mlx_array_free(extra_arr);
        var extra_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(extra_mask);
        try mlx.check(mlx.mlx_equal(&extra_mask, token_ids, extra_arr, s));
        var combined = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(combined);
        try mlx.check(mlx.mlx_logical_or(&combined, mask_2d, extra_mask, s));
        _ = mlx.mlx_array_free(mask_2d);
        mask_2d = combined;
        combined = .{};
    }

    const total_rows = h_shape[0] * h_shape[1];
    const flat_rows_shape = [_]c_int{total_rows};
    var mask_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_flat);
    try mlx.check(mlx.mlx_reshape(&mask_flat, mask_2d, &flat_rows_shape, 1, s));

    var mask_int = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_int);
    try mlx.check(mlx.mlx_astype(&mask_int, mask_flat, .int32, s));

    var cumsum_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cumsum_arr);
    try mlx.check(mlx.mlx_cumsum_axis(&cumsum_arr, mask_int, 0, false, true, mlx.mlx_optional_dtype.none(), s));

    const ve_shape = mlx.getShape(vision_emb);
    const source_rows = ve_shape[0] * ve_shape[1];
    const source_2d_shape = [_]c_int{ source_rows, h_shape[2] };
    var source_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(source_2d);
    try mlx.check(mlx.mlx_reshape(&source_2d, vision_emb, &source_2d_shape, 2, s));

    const off_mod: i64 = @intCast(row_offset % @as(usize, @intCast(source_rows)));
    const off_i = mlx.mlx_array_new_int(@intCast(off_mod - 1));
    defer _ = mlx.mlx_array_free(off_i);
    var indices = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(indices);
    try mlx.check(mlx.mlx_add(&indices, cumsum_arr, off_i, s));

    const source_rows_arr = mlx.mlx_array_new_int(source_rows);
    defer _ = mlx.mlx_array_free(source_rows_arr);
    var indices_mod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(indices_mod);
    try mlx.check(mlx.mlx_remainder(&indices_mod, indices, source_rows_arr, s));

    var aligned_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aligned_2d);
    try mlx.check(mlx.mlx_take_axis(&aligned_2d, source_2d, indices_mod, 0, s));

    var aligned_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aligned_bf);
    try mlx.check(mlx.mlx_astype(&aligned_bf, aligned_2d, mlx.mlx_array_dtype(h), s));

    var aligned_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aligned_3d);
    try mlx.check(mlx.mlx_reshape(&aligned_3d, aligned_bf, h_shape.ptr, 3, s));

    const expand_shape = [_]c_int{ h_shape[0], h_shape[1], 1 };
    var mask_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_3d);
    try mlx.check(mlx.mlx_reshape(&mask_3d, mask_2d, &expand_shape, 3, s));

    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_where(&result, mask_3d, aligned_3d, h, s));
    return result;
}

pub const Run = struct {
    mode: abi.Mode,
    rows: c_int,
    slots: c_int = 1,
    positions: []const u32,
    caches: []const abi.Handle = &.{},
    cache_ops: ?*const abi.CacheOps = null,
    logits: abi.Logits = .last_row,
    want_hidden: bool = false,
    capture_layers: []const u32 = &.{},
    captured: []Array = &.{},
    mask: Array = .{},
    mask_add: Array = .{},
    eval_every: u32 = 0,
    capture_spec: bool = false,
    row_exact: row_exact.Lane = .off,
    mrope: ?[2]Array = null,
    tree: ?block.Tree = null,
    pipeline_every: u32 = 0,
    media: Array = .{},
    media_offset: u32 = 0,
    placeholders: abi.PlaceholderIds = .{},
    embeds: Array = .{},
    offload: ?*const abi.Offload = null,
    prompt_checkpoints: []const u64 = &.{},

    pub fn ctx(r: *const Run, g: *Graph, shared: *const block.Shared) Ctx {
        return .{
            .g = g,
            .mode = r.mode,
            .rows = r.rows,
            .slots = r.slots,
            .positions = r.positions,
            .caches = r.caches,
            .cache_ops = r.cache_ops,
            .shared = shared,
            .mask = r.mask,
            .mask_add = r.mask_add,
            .capture_spec = r.capture_spec,
            .mrope = r.mrope,
            .row_exact = r.row_exact,
            .offload = r.offload,
            .tree = r.tree,
        };
    }

    pub fn splice(r: *const Run, g: *Graph, h: Array, ids: Array) !Array {
        const p = r.placeholders;
        if (r.media.ctx == null or r.rows <= 1 or p.image | p.audio | p.video | p.speech == 0) return h;
        var own = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_array_set(&own, h));
        return g.adopt(try spliceRows(own, ids, r.media, &.{ p.image, p.audio, p.video, p.speech }, r.media_offset, g.s));
    }

    pub fn input(r: *const Run, g: *Graph, embedded: Array, ids: Array) !Array {
        if (r.embeds.ctx == null) return r.splice(g, embedded, ids);
        var own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&own, r.embeds));
        return g.adopt(own);
    }

    pub fn capture(r: *const Run, g: *Graph, layer: u32, h: Array) !void {
        for (r.capture_layers, 0..) |id, k| if (id == layer) {
            r.captured[k] = try g.keep(h);
        };
    }

    pub fn cadence(r: *const Run, layer: usize, n: usize, h: Array) !void {
        if (r.eval_every == 0 and r.pipeline_every > 0 and (layer + 1) % r.pipeline_every == 0 and layer + 1 < n) {
            const v = mlx.mlx_vector_array_new_value(h);
            defer _ = mlx.mlx_vector_array_free(v);
            return mlx.check(mlx.mlx_async_eval(v));
        }
        if (r.eval_every == 0 or ((layer + 1) % r.eval_every != 0 and layer + 1 != n)) return;
        const vec = mlx.mlx_vector_array_new_value(h);
        defer _ = mlx.mlx_vector_array_free(vec);
        if (r.cache_ops) |co| for (r.caches) |cache| for (0..n) |l| {
            const st = co.state(cache, @intCast(l), .conv);
            if (st.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = st.ctx });
        };
        try mlx.check(mlx.mlx_eval(vec));
    }

    pub fn finish(r: *const Run, g: *Graph, c: *Ctx, final: Array, comptime Head: type, head: *const Head.Weights) !Out {
        var out: Out = .{};
        if (r.want_hidden) out.hidden = final;
        if (r.logits == .none) return out;
        const logits = try Head.forward(head, c, final);
        const sh = ops.shape(logits);
        out.logits = switch (r.logits) {
            .last_row => try g.reshape(try g.sliceAxis(logits, 1, sh[1] - 1, sh[1]), &.{ sh[0], sh[2] }),
            .all_rows => try g.reshape(logits, &.{ sh[0] * sh[1], sh[2] }),
            .none => unreachable,
        };
        return out;
    }
};

pub const Out = struct {
    logits: Array = .{},
    hidden: Array = .{},
};

pub fn Model(comptime Base: type) type {
    return struct {
        weights: Base.Weights,
        shared: block.Shared,
        a: std.mem.Allocator,
        s: ops.Stream,
        placeholders: abi.PlaceholderIds = .{},
        row_exact: row_exact.Lane = .off,

        pub fn of(m: *anyopaque) *@This() {
            return @ptrCast(@alignCast(m));
        }
    };
}

fn failed(e: anyerror) abi.Verdict {
    return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
}

pub fn declares(comptime Base: type, mode: abi.Mode) bool {
    return abi.declaresMode(.{ .batches_decode = Base.batches_decode }, mode);
}

pub fn tableForward(comptime Base: type, m: *Model(Base), f: *const abi.Forward, out: *abi.ForwardOut) abi.Verdict {
    if (!declares(Base, f.mode)) return abi.Verdict.refuse(.unsupported, "forward mode not declared");
    const slots: usize = if (f.mode == .batched_rows) f.caches.len else if (f.cache_ops == null) @max(1, f.positions.len) else 1;
    const n_ids: usize = if (f.ids.ctx != null) idCount(f.ids) else f.tokens.len;
    if (f.rows == 0 or n_ids != slots * f.rows or f.positions.len < slots) return abi.Verdict.refuse(.failed, "tokens, rows and positions disagree");
    if (f.mode == .decode and f.rows != 1) return abi.Verdict.refuse(.failed, "a decode step is one row");
    if (f.tree.table.ctx != null and f.mode != .verify) return abi.Verdict.refuse(.failed, "a draft tree is a solo verify");
    run(Base, m, f, out, slots) catch |e| return failed(e);
    return .ok;
}

fn idCount(ids: abi.Array) usize {
    var n: usize = 1;
    for (ops.shape(.{ .ctx = ids.ctx })) |d| n *= @intCast(d);
    return n;
}

fn tokenIds(g: *Graph, a: std.mem.Allocator, f: *const abi.Forward, slots: usize) !Array {
    const sh = [_]c_int{ @intCast(slots), @intCast(f.rows) };
    if (f.ids.ctx != null) return g.reshape(.{ .ctx = f.ids.ctx }, &sh);
    const tokens = f.tokens.slice();
    const buf = try a.alloc(i32, tokens.len);
    defer a.free(buf);
    for (tokens, buf) |t, *i| i.* = @intCast(t);
    return g.fromSlice(i32, buf, &sh);
}

fn mropeHalf(g: *Graph, x: Array, i: c_int) !Array {
    return g.reshape(try g.sliceAxis(x, 0, i, i + 1), ops.shape(x)[1..]);
}

fn run(comptime Base: type, m: *Model(Base), f: *const abi.Forward, out: *abi.ForwardOut, slots: usize) !void {
    var g = Graph.init(m.a, m.s);
    defer g.deinit();
    const ids = try tokenIds(&g, m.a, f, slots);
    const caps = f.capture_layers.slice();
    const captured = try m.a.alloc(Array, caps.len);
    defer m.a.free(captured);
    @memset(captured, .{});
    const r: Run = .{
        .mode = f.mode,
        .rows = @intCast(f.rows),
        .slots = @intCast(slots),
        .positions = f.positions.slice()[0..slots],
        .caches = f.caches.slice(),
        .cache_ops = f.cache_ops,
        .logits = f.logits,
        .want_hidden = f.want_hidden,
        .capture_layers = caps,
        .captured = captured,
        .eval_every = if (f.rows > 1) f.eval_every else 0,
        .capture_spec = f.mode == .verify or (f.mode == .batched_rows and f.rows > 1),
        .mrope = if (f.mrope.ctx != null) .{ try mropeHalf(&g, .{ .ctx = f.mrope.ctx }, 0), try mropeHalf(&g, .{ .ctx = f.mrope.ctx }, 1) } else null,
        .media = .{ .ctx = f.media.ctx },
        .mask = if (f.key_mask.ctx != null) try g.reshape(.{ .ctx = f.key_mask.ctx }, &.{ @intCast(slots), 1, 1, @intCast(f.rows) }) else .{},
        .mask_add = .{ .ctx = f.mask_add.ctx },
        .media_offset = f.media_offset,
        .placeholders = m.placeholders,
        .embeds = .{ .ctx = f.embeds.ctx },
        .row_exact = if (f.row_exact) m.row_exact else .off,
        .offload = f.offload,
        .tree = if (f.tree.table.ctx == null) null else .{
            .table = .{ .ctx = f.tree.table.ctx },
            .attn = .{ .depth = .{ .ctx = f.tree.depth.ctx }, .path = .{ .ctx = f.tree.path.ctx }, .max_depth = f.tree.max_depth },
        },
        .pipeline_every = f.pipeline_every,
        .prompt_checkpoints = if (f.size >= @offsetOf(abi.Forward, "ssm_checkpoints") + @sizeOf(@FieldType(abi.Forward, "ssm_checkpoints"))) f.ssm_checkpoints.slice() else &.{},
    };
    const res = try Base.forward(&m.weights, &m.shared, &g, ids, r);
    if (caps.len > 0) {
        const dst = out.captured orelse return error.NoCaptureBuffer;
        for (captured, 0..) |x, k| dst[k] = if (x.ctx != null) .{ .ctx = g.escape(x).ctx } else .{};
    }
    out.logits = if (res.logits.ctx != null) .{ .ctx = g.escape(res.logits).ctx } else .{};
    out.hidden = if (res.hidden.ctx != null) .{ .ctx = g.escape(res.hidden).ctx } else .{};
}

pub fn prefillEvalCadence(
    default_cadence: u32,
    score_head_dim: u32,
    head_dim: u32,
    n_heads: u32,
    kv_heads: u32,
    chunk_len: u64,
    total_kv: u64,
    kv_dequant: bool,
) u32 {
    const scores: u64 = if (score_head_dim > 0 and !prefillHeadDimFused(score_head_dim)) @as(u64, n_heads) * chunk_len * total_kv * 2 else 0;
    const dequant: u64 = if (kv_dequant) 2 * total_kv * @as(u64, kv_heads) * @as(u64, head_dim) * 2 else 0;
    return if (scores + dequant > PREFILL_EVAL_TRANSIENT_BUDGET) 1 else default_cadence;
}
