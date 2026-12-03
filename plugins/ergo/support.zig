//! Self-contained kit glue for `plugins/ergo` over `mlx_serve` (`KIT_VERSION >= 26.11.3`):
//! dense/quantized `Linear`, `CacheOps` sliding views, band/decode masks, SDPA dispatch, and `Reader`/`Owned`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const sdpa = kit.blocks.attention.sdpa;
const attn256 = kit.blocks.attention.attn256;
const qmatmulBits = kit.blocks.linear.qmatmul.qmatmulBits;
const DenseKVView = kit.blocks.attention.kv_view.DenseKVView;

pub const Run = kit.bases.run.Run;
pub const Ctx = @typeInfo(@TypeOf(Run.ctx)).@"fn".return_type.?;
pub const Shared = @typeInfo(@FieldType(Ctx, "shared")).pointer.child;
pub const Memo = @typeInfo(@typeInfo(@FieldType(Ctx, "memo")).optional.child).pointer.child;
pub const Bank = kit.bases.blocks.moe.Bank;
pub const QuantMode = @TypeOf((@as(Bank, undefined)).qp.mode);

const Array = ops.Array;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;

/// Rows past the window kept by a sliding ring cache (`window + 2048`).
pub fn slidingRingRows(window: u32) u32 {
    return if (window > 0) window + 2048 else 0;
}

/// Dense (`w` stored pre-transposed `[in, out]`, or raw `[out, in]` for tables) or quantized linear projection.
pub const Linear = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        return g.adopt(try qmatmulBits(x, l.w, l.s, l.b, l.bits, l.group_size, l.mode, g.s));
    }
};

/// Gathers `ids` (`[n]`) from a dense `[V, H]` embedding table into `out_dt`.
pub fn gatherRows(parent: *Graph, table: *const Linear, ids: Array, out_dt: ops.Dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const rows = try t.take(table.w, ids, 0);
    return parent.keep(if (ops.dtype(rows) == out_dt) rows else try t.astype(rows, out_dt));
}

pub fn trunkWeight(l: *const Linear, out: *quant_abi.Weight) void {
    out.* = .{
        .w = .{ .ctx = l.w.ctx },
        .scales = .{ .ctx = l.s.ctx },
        .biases = .{ .ctx = l.b.ctx },
        .bits = @intCast(l.bits),
        .group_size = l.group_size,
    };
}

/// Sliding view helper matching `sdk/bases/blocks/sliding.zig`.
pub const sliding = struct {
    pub const View = struct {
        span: u32,
        kv_len: c_int,
        band_in_kernel: bool,
    };

    pub fn view(window: u32, head_dim: c_int, total_kv: c_int, q_len: c_int) View {
        const band = attn256.fused256Enabled() and head_dim == 256 and q_len >= attn256.FUSED256_MIN_Q_LEN;
        const span: u32 = if (window == 0 or q_len <= 0 or (band and q_len > 1)) 0 else window + @as(u32, @intCast(q_len)) - 1;
        const kv_len: c_int = if (span > 0) @min(total_kv, @as(c_int, @intCast(span))) else total_kv;
        return .{ .span = span, .kv_len = kv_len, .band_in_kernel = band };
    }

    fn negInf(g: *Graph) !Array {
        return g.scalar(-std.math.inf(f32), .bfloat16);
    }

    pub fn causalMask(parent: *Graph, q_len: c_int, kv_len: c_int) !Array {
        var t = parent.scope();
        defer t.deinit();
        const g = &t;
        const ones = try g.full(&.{ q_len, kv_len }, try g.scalar(1, .bfloat16), .bfloat16);
        const upper = try g.astype(try g.call(mlx.mlx_triu, .{ ones, kv_len - q_len + 1 }), .bool_);
        const mask = try g.where(upper, try negInf(g), try g.scalar(0, .bfloat16));
        return parent.keep(try g.reshape(mask, &.{ 1, 1, q_len, kv_len }));
    }

    pub fn bandMask(parent: *Graph, q_len: c_int, kv_len: c_int, window: c_int) !Array {
        var t = parent.scope();
        defer t.deinit();
        const g = &t;
        const causal = try causalMask(g, q_len, kv_len);
        const off = kv_len - q_len;
        const rows = try g.reshape(try g.arange(@floatFromInt(off), @floatFromInt(off + q_len), 1, .int32), &.{ q_len, 1 });
        const cols = try g.reshape(try g.arange(0, @floatFromInt(kv_len), 1, .int32), &.{ 1, kv_len });
        const too_far = try g.call(mlx.mlx_greater_equal, .{ try g.sub(rows, cols), try g.adopt(mlx.mlx_array_new_int(window)) });
        const band = try g.where(too_far, try negInf(g), try g.scalar(0, .bfloat16));
        return parent.keep(try g.add(causal, try g.reshape(band, &.{ 1, 1, q_len, kv_len })));
    }

    pub fn decodeMask(parent: *Graph, kv_len: c_int, window: c_int) !Array {
        var t = parent.scope();
        defer t.deinit();
        const g = &t;
        const pos = try g.arange(0, @floatFromInt(kv_len), 1, .int32);
        const too_old = try g.less(pos, try g.adopt(mlx.mlx_array_new_int(kv_len - window)));
        const mask = try g.where(too_old, try negInf(g), try g.scalar(0, .bfloat16));
        return parent.keep(try g.reshape(mask, &.{ 1, 1, 1, kv_len }));
    }

    pub fn bandOnce(c: *const Ctx, q_len: c_int, kv_len: c_int, window: c_int) !Array {
        const key: Memo.Key = .{ .what = .band, .n = .{ q_len, kv_len, window, 0, 0, 0, 0 } };
        if (c.recall(key)) |m| return m;
        return c.remember(key, try bandMask(c.g, q_len, kv_len, window));
    }

    pub fn decodeOnce(c: *const Ctx, kv_len: c_int, window: c_int) !Array {
        const key: Memo.Key = .{ .what = .decode_mask, .n = .{ kv_len, window, 0, 0, 0, 0, 0 } };
        if (c.recall(key)) |m| return m;
        return c.remember(key, try decodeMask(c.g, kv_len, window));
    }
};

/// CacheOps wrapper matching `sdk/bases/kv.zig`.
pub const kv = struct {
    fn ok(v: abi.Verdict) !void {
        if (!v.isOk()) return error.CacheOpFailed;
    }

    pub fn appendSliding(c: *const Ctx, cache: abi.Handle, k: Array, v: Array, keep: u32, window: u32, ring: u32) !abi.KvView {
        const o = try c.cacheOps();
        const s: abi.Stream = .{ .ctx = c.stream().ctx };
        var out: abi.KvView = .{};
        if (ring > 0)
            try ok(o.append_ring(cache, c.layer, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, keep, window, ring, s, &out))
        else
            try ok(o.append(cache, c.layer, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, keep, s, &out));
        return out;
    }

    pub fn release(c: *const Ctx, v: *abi.KvView) void {
        if (c.cache_ops) |o| o.release(v);
    }

    pub fn dense(v: abi.KvView) DenseKVView {
        return .{
            .k = .{ .ctx = v.k.ctx },
            .v = .{ .ctx = v.v.ctx },
            .owned = false,
            .k_triple_q = .{ .ctx = v.k_q.ctx },
            .k_triple_scales = .{ .ctx = v.k_scales.ctx },
            .k_triple_biases = .{ .ctx = v.k_biases.ctx },
            .v_triple_q = .{ .ctx = v.v_q.ctx },
            .v_triple_scales = .{ .ctx = v.v_scales.ctx },
            .v_triple_biases = .{ .ctx = v.v_biases.ctx },
            .has_quant_triple = v.bits != 0,
            .bits = v.bits,
            .group_size = v.group_size,
            .kv_cap = @intCast(v.capacity),
        };
    }
};

pub fn ownOpt(g: *Graph, a: ?Array) !?Array {
    return if (a) |x| try g.adopt(x) else null;
}

pub fn sdpaRaw(g: *Graph, q: Array, k: Array, v: Array, scale: f32, mode: [:0]const u8, mask: Array, force_fused: bool) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k, v, scale, mode.ptr, mask, .{ .ctx = null }, force_fused, g.s));
    return g.adopt(out);
}

/// Elementwise all-sum across a tensor-parallel group (`abi.DistOps.all_sum`).
pub fn allSum(g: *Graph, d: abi.DistOps, x: Array) !Array {
    var out: abi.Array = .{};
    const v = d.all_sum(d.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
    return g.adopt(.{ .ctx = out.ctx });
}

/// Concatenates every rank's `x` on axis 0 in rank order (`abi.DistOps.all_gather`).
pub fn allGather(g: *Graph, d: abi.DistOps, x: Array) !Array {
    var out: abi.Array = .{};
    const v = d.all_gather(d.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
    return g.adopt(.{ .ctx = out.ctx });
}

/// Owned handle list freed together at model unload.
pub const Owned = struct {
    list: std.ArrayList(Array) = .empty,

    pub fn own(o: *Owned, a: Array) !void {
        if (a.ctx != null) try o.list.append(gpa, a);
    }

    pub fn linear(o: *Owned, l: Linear) !void {
        for ([_]Array{ l.w, l.s, l.b }) |a| try o.own(a);
    }

    pub fn deinit(o: *Owned) void {
        for (o.list.items) |a| _ = mlx.mlx_array_free(a);
        o.list.deinit(gpa);
    }
};

/// Minimal weight reader for Ergo's dense BF16/F32 tensors (`wqkv`, `wo`, `up`, `down`, norms, embed, head).
pub const Reader = struct {
    src: *const quant_abi.Source,
    s: mlx.mlx_stream,

    pub fn open(ctx: *const abi.LoadCtx) !Reader {
        const src = ctx.weights orelse return error.NoWeightSource;
        return .{ .src = src, .s = .{ .ctx = ctx.stream.ctx } };
    }

    pub fn has(r: *const Reader, full: []const u8) bool {
        return r.src.tensor(full).ctx != null;
    }

    pub fn share(r: *const Reader, full: []const u8) !Array {
        const orig = r.src.tensor(full);
        const a: Array = .{ .ctx = orig.ctx };
        if (a.ctx == null) return a;
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_array_set(&h, a));
        _ = r.src.releaseTensor(orig);
        return h;
    }

    pub fn need(r: *const Reader, full: []const u8) !Array {
        const a = try r.share(full);
        if (a.ctx == null) return error.MissingWeight;
        return a;
    }

    /// Loads `<base>.weight` as a pre-transposed `[in, out]` dense `Linear` (`x @ w`), or quantized affine/mxfp4 if scales exist.
    pub fn proj(r: *const Reader, base: []const u8, in_dim: u32) !Linear {
        var nb: [256]u8 = undefined;
        const w_key = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const raw = try r.need(w_key);
        const s_key = try std.fmt.bufPrint(&nb, "{s}.scales", .{base});
        if (r.has(s_key)) {
            errdefer _ = mlx.mlx_array_free(raw);
            const sc = try r.need(s_key);
            errdefer _ = mlx.mlx_array_free(sc);
            const b_key = try std.fmt.bufPrint(&nb, "{s}.biases", .{base});
            const bi = try r.share(b_key);
            const wsh = ops.shape(raw);
            const ssh = ops.shape(sc);
            if (wsh.len != 2 or ssh.len != 2 or ssh[1] <= 0) return error.InvalidQuantShape;
            const gs: u32 = @divExact(in_dim, @as(u32, @intCast(ssh[1])));
            const bits: u32 = @divExact(@as(u32, @intCast(wsh[1])) * 32, in_dim);
            const mode: QuantMode = if (bi.ctx != null) .affine else .mxfp4;
            return .{ .w = raw, .s = sc, .b = bi, .bits = bits, .group_size = gs, .mode = mode };
        }
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const wt = try g.transpose(raw, &.{ 1, 0 });
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }

    /// Loads `<base>.weight` kept in `[out, in]` layout (embedding or LM head).
    pub fn table(r: *const Reader, base: []const u8) !Linear {
        var nb: [256]u8 = undefined;
        const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const w = try r.need(key);
        return .{ .w = w };
    }

    /// Loads dense `<base>.weight` sliced along output rows `[out_start..out_end)`, pre-transposed to `[in, out_local]`.
    pub fn projRowSlice(r: *const Reader, base: []const u8, out_start: c_int, out_end: c_int) !Linear {
        var nb: [256]u8 = undefined;
        const w_key = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const raw = try r.need(w_key);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const sliced = try g.sliceAxis(raw, 0, out_start, out_end);
        const wt = try g.contiguous(try g.transpose(sliced, &.{ 1, 0 }));
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }

    /// Loads dense `<base>.weight` sliced along input columns `[in_start..in_end)`, pre-transposed to `[in_local, out]`.
    pub fn projColSlice(r: *const Reader, base: []const u8, in_start: c_int, in_end: c_int) !Linear {
        var nb: [256]u8 = undefined;
        const w_key = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const raw = try r.need(w_key);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const sliced = try g.sliceAxis(raw, 1, in_start, in_end);
        const wt = try g.contiguous(try g.transpose(sliced, &.{ 1, 0 }));
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }

    /// Loads fused dense `wqkv.weight` sliced into `[Q_local | K_local | V_local]` along axis 0, pre-transposed.
    pub fn projQkvSlice(r: *const Reader, base: []const u8, q_s: c_int, q_e: c_int, k_s: c_int, k_e: c_int, v_s: c_int, v_e: c_int) !Linear {
        var nb: [256]u8 = undefined;
        const w_key = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const raw = try r.need(w_key);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const q_part = try g.sliceAxis(raw, 0, q_s, q_e);
        const k_part = try g.sliceAxis(raw, 0, k_s, k_e);
        const v_part = try g.sliceAxis(raw, 0, v_s, v_e);
        const joined = try g.concat(&.{ q_part, k_part, v_part }, 0);
        const wt = try g.contiguous(try g.transpose(joined, &.{ 1, 0 }));
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }
};
