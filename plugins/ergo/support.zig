//! Self-contained kit glue for `plugins/ergo` over `mlx_serve` (`KIT_VERSION >= 26.11.3`):
//! dense/quantized `Linear`, `CacheOps` sliding views, band/decode masks, SDPA dispatch, and `Reader`/`Owned`.

const std = @import("std");
const kit = @import("mlx_serve");
const sushi_exl3 = @import("sushi_exl3");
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
const untrusted = @import("untrusted.zig");
const quantGeometry = untrusted.quantGeometry;

/// Rows past the window kept by a sliding ring cache (`window + 2048`).
pub fn slidingRingRows(window: u32) u32 {
    return if (window > 0) window + 2048 else 0;
}

/// Dense (`w` stored pre-transposed `[in, out]`, or raw `[out, in]` for tables), affine/mxfp4 quantized, or EXL3 linear.
pub const Linear = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,
    exl3: ?sushi_exl3.Proj = null,

    pub fn isLoaded(l: *const Linear) bool {
        return l.w.ctx != null or l.exl3 != null;
    }

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.exl3) |proj| {
            const sh = ops.shape(x);
            if (sh.len < 2 or sh.len > 8) return error.InvalidExl3InputShape;
            const in_dim = sh[sh.len - 1];
            const out_dim = ops.shape(proj.svh)[1];
            if (sh.len == 2) {
                return g.adopt(try sushi_exl3.linear.linear(g.s, x, proj, .mul1));
            }
            var t = g.scope();
            defer t.deinit();
            var rows: c_int = 1;
            for (sh[0 .. sh.len - 1]) |d| rows *= d;
            const x2 = try t.reshape(x, &.{ rows, in_dim });
            const y2 = try t.adopt(try sushi_exl3.linear.linear(t.s, x2, proj, .mul1));
            var out_sh: [8]c_int = undefined;
            for (sh[0 .. sh.len - 1], 0..) |d, i| out_sh[i] = d;
            out_sh[sh.len - 1] = out_dim;
            return g.keep(try t.reshape(y2, out_sh[0..sh.len]));
        }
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

var tp_sum_checked = false;
var tp_sum_disabled = false;
var fused_glue_checked = false;
var fused_glue_on = true;
var exl3_one_row_checked = false;
var exl3_one_row_on = true;

pub fn exl3OneRowEnabled() bool {
    if (!exl3_one_row_checked) {
        exl3_one_row_checked = true;
        if (std.c.getenv("ERGO_EXL3_ONE_ROW")) |v| {
            const s = std.mem.span(v);
            exl3_one_row_on = !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
        }
    }
    return exl3_one_row_on;
}
var prof_checked = false;
var prof_target: u32 = 0;

extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;

pub fn nowNs() u64 {
    return clock_gettime_nsec_np(8); // CLOCK_UPTIME_RAW on macOS
}

pub const Prof = struct {
    pub const Stage = enum(usize) {
        embed = 0,
        prenorm,
        wqkv,
        qkv_prep,
        kv_sdpa,
        wo,
        attn_allsum,
        attn_res,
        router,
        routed_prep,
        routed_up,
        routed_brg,
        routed_dn,
        routed_fin,
        shared_up,
        shared_dn,
        moe_allsum,
        moe_epil,
        ffn_res,
        lm_head,
        count,
    };

    pub const names = [_][]const u8{
        "embed",
        "prenorm",
        "wqkv",
        "qkv_prep",
        "kv_sdpa",
        "wo",
        "attn_allsum",
        "attn_res",
        "router",
        "routed_prep",
        "routed_up",
        "routed_brg",
        "routed_dn",
        "routed_fin",
        "shared_up",
        "shared_dn",
        "moe_allsum",
        "moe_epil",
        "ffn_res",
        "lm_head",
    };

    pub var active: bool = false;
    pub var decode_step: u32 = 0;
    pub var ns: [@intFromEnum(Stage.count)]u64 = @splat(0);
    pub var calls: [@intFromEnum(Stage.count)]u32 = @splat(0);
    pub var t_mark: u64 = 0;

    pub fn targetStep() u32 {
        if (!prof_checked) {
            prof_checked = true;
            if (std.c.getenv("ERGO_PROFILE_STEP")) |v| {
                const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
                prof_target = std.fmt.parseInt(u32, s, 10) catch 0;
            }
        }
        return prof_target;
    }

    pub fn beginStep(rows: c_int) void {
        const tgt = targetStep();
        if (tgt == 0 or rows != 1) {
            active = false;
            return;
        }
        decode_step += 1;
        if (decode_step == tgt) {
            active = true;
            @memset(&ns, 0);
            @memset(&calls, 0);
            t_mark = nowNs();
        } else {
            active = false;
        }
    }

    pub fn mark(stage: Stage, arr: Array) void {
        if (!active) return;
        if (arr.ctx != null) _ = mlx.mlx_array_eval(arr);
        const now = nowNs();
        const idx = @intFromEnum(stage);
        ns[idx] += now -| t_mark;
        calls[idx] += 1;
        t_mark = now;
    }

    pub fn markPair(stage: Stage, a: Array, b: Array) void {
        if (!active) return;
        const arrs = [_]Array{ a, b };
        ops.evalMany(&arrs) catch {};
        const now = nowNs();
        const idx = @intFromEnum(stage);
        ns[idx] += now -| t_mark;
        calls[idx] += 1;
        t_mark = now;
    }

    pub fn endStep() void {
        if (!active) return;
        active = false;
        var total_ns: u64 = 0;
        for (ns) |v| total_ns += v;
        kit.log.info("[ergo-prof] decode step {d} synced stage breakdown (total={d:.2} ms):\n", .{
            decode_step,
            @as(f64, @floatFromInt(total_ns)) / 1e6,
        });
        for (0..@intFromEnum(Stage.count)) |i| {
            if (calls[i] == 0) continue;
            const ms = @as(f64, @floatFromInt(ns[i])) / 1e6;
            const pct = if (total_ns > 0) 100.0 * @as(f64, @floatFromInt(ns[i])) / @as(f64, @floatFromInt(total_ns)) else 0.0;
            kit.log.info("  {s:<12} {d:>6.2} ms ({d:>5.1}%, {d} calls, {d:.1} us/call)\n", .{
                names[i],
                ms,
                pct,
                calls[i],
                @as(f64, @floatFromInt(ns[i])) / (1e3 * @as(f64, @floatFromInt(calls[i]))),
            });
        }
    }
};

pub fn fusedGlueEnabled() bool {
    if (!fused_glue_checked) {
        fused_glue_checked = true;
        if (std.c.getenv("ERGO_FUSED_GLUE")) |v| {
            const s = std.mem.span(v);
            fused_glue_on = !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
        }
    }
    return fused_glue_on;
}

fn tpSumOff() bool {
    if (!tp_sum_checked) {
        tp_sum_checked = true;
        if (std.c.getenv("ERGO_TP_SUM")) |v| {
            const s = std.mem.span(v);
            tp_sum_disabled = std.ascii.eqlIgnoreCase(s, "off") or std.mem.eql(u8, s, "0");
        }
    }
    return tp_sum_disabled;
}

/// Elementwise all-sum across a tensor-parallel group (`abi.DistOps.all_sum`).
/// `ERGO_TP_SUM=off` skips the collective (timing-only comm isolation, output wrong).
pub fn allSum(g: *Graph, d: abi.DistOps, x: Array) !Array {
    if (tpSumOff()) return x;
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

    pub fn takeExl3Proj(o: *Owned, tr: Array, su: Array, sv: Array) !sushi_exl3.Proj {
        var owned_n: usize = 0;
        const arrs = [3]Array{ tr, su, sv };
        errdefer for (arrs[owned_n..]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        for (arrs) |a| {
            try o.own(a);
            owned_n += 1;
        }
        return .{ .trellis = tr, .suh = su, .svh = sv };
    }

    pub fn linear(o: *Owned, l: Linear) !void {
        for ([_]Array{ l.w, l.s, l.b }) |a| try o.own(a);
        if (l.exl3) |p| {
            for ([_]Array{ p.trellis, p.suh, p.svh }) |a| try o.own(a);
        }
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

    /// `<base>.weight` of exactly `[rows, cols]` and a floating dtype; the handle is freed when it is not.
    fn denseRaw(r: *const Reader, key: []const u8, rows: u32, cols: u32) !Array {
        const raw = try r.need(key);
        errdefer _ = mlx.mlx_array_free(raw);
        const sh = ops.shape(raw);
        if (sh.len != 2 or sh[0] != @as(c_int, @intCast(rows)) or sh[1] != @as(c_int, @intCast(cols))) return error.InvalidTensorShape;
        switch (ops.dtype(raw)) {
            .bfloat16, .float16, .float32 => {},
            else => return error.InvalidTensorDtype,
        }
        return raw;
    }

    /// A slice `[start, end)` of an axis of `len` rows.
    fn expectRange(start: c_int, end: c_int, len: u32) !void {
        if (start < 0 or end <= start or end > @as(c_int, @intCast(len))) return error.InvalidSlice;
    }

    /// Loads `<base>.weight` (`[out, in]`) as a pre-transposed `[in, out]` dense `Linear` (`x @ w`), or quantized
    /// affine/mxfp4 if scales exist. Every shape is checked against `in_dim` and `out_dim` before it is used.
    pub fn proj(r: *const Reader, base: []const u8, in_dim: u32, out_dim: u32) !Linear {
        var wb: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        var bb: [256]u8 = undefined;
        const w_key = try std.fmt.bufPrint(&wb, "{s}.weight", .{base});
        const s_key = try std.fmt.bufPrint(&sb, "{s}.scales", .{base});
        if (r.has(s_key)) {
            const raw = try r.need(w_key);
            errdefer _ = mlx.mlx_array_free(raw);
            const sc = try r.need(s_key);
            errdefer _ = mlx.mlx_array_free(sc);
            const bi = try r.share(try std.fmt.bufPrint(&bb, "{s}.biases", .{base}));
            errdefer if (bi.ctx != null) {
                _ = mlx.mlx_array_free(bi);
            };
            const q = try quantGeometry(ops.shape(raw), ops.shape(sc), if (bi.ctx != null) ops.shape(bi) else null, in_dim, out_dim);
            const mode: QuantMode = if (bi.ctx != null) .affine else .mxfp4;
            return .{ .w = raw, .s = sc, .b = bi, .bits = q.bits, .group_size = q.group_size, .mode = mode };
        }
        const raw = try r.denseRaw(w_key, out_dim, in_dim);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const wt = try g.transpose(raw, &.{ 1, 0 });
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }

    /// Loads `<base>.weight` kept in `[out, in]` layout (embedding or LM head), of exactly `[rows, cols]`.
    pub fn table(r: *const Reader, base: []const u8, rows: u32, cols: u32) !Linear {
        var nb: [256]u8 = undefined;
        const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        return .{ .w = try r.denseRaw(key, rows, cols) };
    }

    /// Loads dense `<base>.weight` (`[out_dim, in_dim]`) sliced along output rows `[out_start..out_end)`, pre-transposed to `[in, out_local]`.
    pub fn projRowSlice(r: *const Reader, base: []const u8, in_dim: u32, out_dim: u32, out_start: c_int, out_end: c_int) !Linear {
        try expectRange(out_start, out_end, out_dim);
        var nb: [256]u8 = undefined;
        const raw = try r.denseRaw(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), out_dim, in_dim);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const sliced = try g.sliceAxis(raw, 0, out_start, out_end);
        const wt = try g.contiguous(try g.transpose(sliced, &.{ 1, 0 }));
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }

    /// Loads dense `<base>.weight` (`[out_dim, in_dim]`) sliced along input columns `[in_start..in_end)`, pre-transposed to `[in_local, out]`.
    pub fn projColSlice(r: *const Reader, base: []const u8, in_dim: u32, out_dim: u32, in_start: c_int, in_end: c_int) !Linear {
        try expectRange(in_start, in_end, in_dim);
        var nb: [256]u8 = undefined;
        const raw = try r.denseRaw(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), out_dim, in_dim);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const sliced = try g.sliceAxis(raw, 1, in_start, in_end);
        const wt = try g.contiguous(try g.transpose(sliced, &.{ 1, 0 }));
        try ops.eval(wt);
        return .{ .w = g.escape(wt) };
    }

    /// Loads fused dense `wqkv.weight` (`[out_dim, in_dim]`) sliced into `[Q_local | K_local | V_local]` along axis 0, pre-transposed.
    pub fn projQkvSlice(r: *const Reader, base: []const u8, in_dim: u32, out_dim: u32, q_s: c_int, q_e: c_int, k_s: c_int, k_e: c_int, v_s: c_int, v_e: c_int) !Linear {
        try expectRange(q_s, q_e, out_dim);
        try expectRange(k_s, k_e, out_dim);
        try expectRange(v_s, v_e, out_dim);
        var nb: [256]u8 = undefined;
        const raw = try r.denseRaw(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), out_dim, in_dim);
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

    fn viewExl3Trellis(g: *Graph, raw: Array, in_dim: u32, out_dim: u32) !Array {
        if (in_dim == 0 or out_dim == 0 or in_dim % 128 != 0 or out_dim % 128 != 0) return error.InvalidExl3Shape;
        const sh = ops.shape(raw);
        if (sh.len != 3 or sh[0] != @as(c_int, @intCast(in_dim / 16)) or sh[1] != @as(c_int, @intCast(out_dim / 16)) or sh[2] <= 0)
            return error.InvalidExl3Shape;
        if (sushi_exl3.format.kFromPackedDim(@intCast(sh[2])) == null) return error.InvalidExl3Rate;
        return switch (ops.dtype(raw)) {
            .uint16 => g.contiguous(raw),
            .int16 => g.call(mlx.mlx_view, .{ try g.contiguous(raw), mlx.mlx_dtype.uint16 }),
            else => error.InvalidExl3Dtype,
        };
    }

    fn exl3VecF16(g: *Graph, raw: Array, dim: u32) !Array {
        const sh = ops.shape(raw);
        if (sh.len != 1 or sh[0] != @as(c_int, @intCast(dim))) return error.InvalidExl3Shape;
        return switch (ops.dtype(raw)) {
            .float16 => raw,
            .bfloat16, .float32 => g.astype(raw, .float16),
            else => error.InvalidExl3Dtype,
        };
    }

    /// Loads an unsharded EXL3 projection `<base>.{trellis,suh,svh}` into 1-bank `[1, in/16, out/16, n]`.
    pub fn projExl3(r: *const Reader, o: *Owned, base: []const u8, in_dim: u32, out_dim: u32) !Linear {
        var nb: [256]u8 = undefined;
        const raw_tr = try r.need(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}));
        defer _ = mlx.mlx_array_free(raw_tr);
        const raw_su = try r.need(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}));
        defer _ = mlx.mlx_array_free(raw_su);
        const raw_sv = try r.need(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}));
        defer _ = mlx.mlx_array_free(raw_sv);

        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const su_f16 = try exl3VecF16(&g, raw_su, in_dim);
        const sv_f16 = try exl3VecF16(&g, raw_sv, out_dim);
        const tr_u16 = try viewExl3Trellis(&g, raw_tr, in_dim, out_dim);
        const tr = try g.expandDims(tr_u16, 0);
        const su = try g.expandDims(try g.contiguous(su_f16), 0);
        const sv = try g.expandDims(try g.contiguous(sv_f16), 0);
        try ops.evalMany(&.{ tr, su, sv });
        return .{ .exl3 = try o.takeExl3Proj(g.escape(tr), g.escape(su), g.escape(sv)) };
    }

    /// Loads column-sharded EXL3 `<base>.{trellis,suh,svh}` sliced along output `[out_start..out_end)` (128-aligned).
    pub fn projExl3OutSlice(r: *const Reader, o: *Owned, base: []const u8, in_dim: u32, out_dim: u32, out_start: c_int, out_end: c_int) !Linear {
        if (out_start < 0 or out_end <= out_start or out_end > @as(c_int, @intCast(out_dim)) or
            @rem(out_start, 128) != 0 or @rem(out_end, 128) != 0)
            return error.InvalidExl3Slice;
        var nb: [256]u8 = undefined;
        const raw_tr = try r.need(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}));
        defer _ = mlx.mlx_array_free(raw_tr);
        const raw_su = try r.need(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}));
        defer _ = mlx.mlx_array_free(raw_su);
        const raw_sv = try r.need(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}));
        defer _ = mlx.mlx_array_free(raw_sv);

        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const su_f16 = try exl3VecF16(&g, raw_su, in_dim);
        const sv_f16 = try exl3VecF16(&g, raw_sv, out_dim);
        const tr_u16 = try viewExl3Trellis(&g, raw_tr, in_dim, out_dim);
        const tr_s = try g.sliceAxis(tr_u16, 1, @divExact(out_start, 16), @divExact(out_end, 16));
        const tr = try g.expandDims(try g.contiguous(tr_s), 0);
        const su = try g.expandDims(try g.contiguous(su_f16), 0);
        const sv = try g.expandDims(try g.contiguous(try g.sliceAxis(sv_f16, 0, out_start, out_end)), 0);
        try ops.evalMany(&.{ tr, su, sv });
        return .{ .exl3 = try o.takeExl3Proj(g.escape(tr), g.escape(su), g.escape(sv)) };
    }

    /// Loads row-sharded EXL3 `<base>.{trellis,suh,svh}` sliced along input `[in_start..in_end)` (128-aligned).
    pub fn projExl3InSlice(r: *const Reader, o: *Owned, base: []const u8, in_dim: u32, out_dim: u32, in_start: c_int, in_end: c_int) !Linear {
        if (in_start < 0 or in_end <= in_start or in_end > @as(c_int, @intCast(in_dim)) or
            @rem(in_start, 128) != 0 or @rem(in_end, 128) != 0)
            return error.InvalidExl3Slice;
        var nb: [256]u8 = undefined;
        const raw_tr = try r.need(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}));
        defer _ = mlx.mlx_array_free(raw_tr);
        const raw_su = try r.need(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}));
        defer _ = mlx.mlx_array_free(raw_su);
        const raw_sv = try r.need(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}));
        defer _ = mlx.mlx_array_free(raw_sv);

        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const su_f16 = try exl3VecF16(&g, raw_su, in_dim);
        const sv_f16 = try exl3VecF16(&g, raw_sv, out_dim);
        const tr_u16 = try viewExl3Trellis(&g, raw_tr, in_dim, out_dim);
        const tr_s = try g.sliceAxis(tr_u16, 0, @divExact(in_start, 16), @divExact(in_end, 16));
        const tr = try g.expandDims(try g.contiguous(tr_s), 0);
        const su = try g.expandDims(try g.contiguous(try g.sliceAxis(su_f16, 0, in_start, in_end)), 0);
        const sv = try g.expandDims(try g.contiguous(sv_f16), 0);
        try ops.evalMany(&.{ tr, su, sv });
        return .{ .exl3 = try o.takeExl3Proj(g.escape(tr), g.escape(su), g.escape(sv)) };
    }

    /// Loads fused EXL3 `wqkv.{trellis,suh,svh}` sliced into `[Q_local | K_local | V_local]` along output (all 128-aligned).
    pub fn projExl3QkvSlice(
        r: *const Reader,
        o: *Owned,
        base: []const u8,
        in_dim: u32,
        out_dim: u32,
        q_s: c_int,
        q_e: c_int,
        k_s: c_int,
        k_e: c_int,
        v_s: c_int,
        v_e: c_int,
    ) !Linear {
        const out_c: c_int = @intCast(out_dim);
        if (q_s < 0 or q_e <= q_s or q_e > out_c or
            k_s < 0 or k_e <= k_s or k_e > out_c or
            v_s < 0 or v_e <= v_s or v_e > out_c or
            @rem(q_s, 128) != 0 or @rem(q_e, 128) != 0 or
            @rem(k_s, 128) != 0 or @rem(k_e, 128) != 0 or
            @rem(v_s, 128) != 0 or @rem(v_e, 128) != 0)
            return error.InvalidExl3Slice;
        var nb: [256]u8 = undefined;
        const raw_tr = try r.need(try std.fmt.bufPrint(&nb, "{s}.trellis", .{base}));
        defer _ = mlx.mlx_array_free(raw_tr);
        const raw_su = try r.need(try std.fmt.bufPrint(&nb, "{s}.suh", .{base}));
        defer _ = mlx.mlx_array_free(raw_su);
        const raw_sv = try r.need(try std.fmt.bufPrint(&nb, "{s}.svh", .{base}));
        defer _ = mlx.mlx_array_free(raw_sv);

        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const su_f16 = try exl3VecF16(&g, raw_su, in_dim);
        const sv_f16 = try exl3VecF16(&g, raw_sv, out_dim);
        const tr_u16 = try viewExl3Trellis(&g, raw_tr, in_dim, out_dim);
        const tr_q = try g.sliceAxis(tr_u16, 1, @divExact(q_s, 16), @divExact(q_e, 16));
        const tr_k = try g.sliceAxis(tr_u16, 1, @divExact(k_s, 16), @divExact(k_e, 16));
        const tr_v = try g.sliceAxis(tr_u16, 1, @divExact(v_s, 16), @divExact(v_e, 16));
        const tr = try g.expandDims(try g.contiguous(try g.concat(&.{ tr_q, tr_k, tr_v }, 1)), 0);
        const su = try g.expandDims(try g.contiguous(su_f16), 0);
        const sv_q = try g.sliceAxis(sv_f16, 0, q_s, q_e);
        const sv_k = try g.sliceAxis(sv_f16, 0, k_s, k_e);
        const sv_v = try g.sliceAxis(sv_f16, 0, v_s, v_e);
        const sv = try g.expandDims(try g.contiguous(try g.concat(&.{ sv_q, sv_k, sv_v }, 0)), 0);
        try ops.evalMany(&.{ tr, su, sv });
        return .{ .exl3 = try o.takeExl3Proj(g.escape(tr), g.escape(su), g.escape(sv)) };
    }
};
