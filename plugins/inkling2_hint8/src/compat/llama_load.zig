const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const transposeBf16Weight = kit.mlx_array.transposeBf16Weight;
const fuseRowGroup = kit.blocks.linear.fused_rows.fuseRowGroup;
const bases = @import("bases.zig");
const quant_params = @import("quant_params.zig");
const hint8_rf = @import("turbonax").pack.rf;
const log = kit.log;

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
const Linear = bases.blocks.linear.Linear;
const Joined = bases.blocks.linear.Joined;
const Bank = bases.blocks.moe.Bank;

pub const Owned = struct {
    list: std.ArrayList(Array) = .empty,

    pub fn own(o: *Owned, a: Array) !void {
        if (a.ctx != null) try o.list.append(gpa, a);
    }

    pub fn linear(o: *Owned, l: Linear) !void {
        try o.list.ensureUnusedCapacity(gpa, 4);
        for ([_]Array{ l.w, l.s, l.b, l.bias }) |a| if (a.ctx != null) {
            o.list.appendAssumeCapacity(a);
        };
    }

    pub fn release(o: *Owned) void {
        for (o.list.items) |a| _ = mlx.mlx_array_free(a);
        o.list.deinit(gpa);
    }
};

pub fn parseModelQuant(block_json: []const u8) quant_params.QuantParams {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, block_json, .{}) catch return .{ .bits = 0, .group_size = 0, .mode = .affine };
    defer doc.deinit();
    if (doc.value != .object) return .{ .bits = 0, .group_size = 0, .mode = .affine };
    const obj = doc.value.object;
    const bits: u32 = if (obj.get("bits")) |v| (if (v == .integer) std.math.cast(u32, v.integer) orelse 0 else 0) else 0;
    const gs: u32 = if (obj.get("group_size")) |v| (if (v == .integer) std.math.cast(u32, v.integer) orelse 64 else 64) else 64;
    var mode: quant_params.QuantMode = .affine;
    if (obj.get("mode")) |m| if (m == .string) {
        mode = quant_params.quantModeFromString(m.string) orelse .affine;
    };
    return .{ .bits = bits, .group_size = gs, .mode = mode };
}

pub const Reader = struct {
    src: *const quant_abi.Source,
    model_qp: quant_params.QuantParams,
    block_json: []const u8,
    prefix: []const u8,
    s: mlx.mlx_stream,
    /// A `hint8-rf` pack's marker (null: not one): its HINT8-RF tensors are read as they are (`rfTensor`).
    rf: ?*const hint8_rf.Marker = null,

    pub fn open(ctx: *const abi.LoadCtx, block_json: []const u8, prefixes: []const []const u8, probe: []const u8) !Reader {
        const src = ctx.weights orelse return error.NoWeightSource;
        return .{
            .src = src,
            .model_qp = parseModelQuant(block_json),
            .block_json = block_json,
            .prefix = probePrefix(src, prefixes, probe) orelse return error.MissingWeight,
            .s = .{ .ctx = ctx.stream.ctx },
        };
    }

    pub fn close(r: *Reader) void {
        _ = r;
    }

    pub fn name(r: *const Reader, buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}." ++ fmt, .{r.prefix} ++ args);
    }

    pub fn has(r: *const Reader, full: []const u8) bool {
        return r.src.tensor(full).ctx != null;
    }

    pub fn share(r: *const Reader, full: []const u8) !Array {
        const a: Array = .{ .ctx = r.src.tensor(full).ctx };
        if (a.ctx == null) return a;
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_array_set(&h, a));
        return h;
    }

    pub fn need(r: *const Reader, full: []const u8) !Array {
        const a = try r.share(full);
        if (a.ctx == null) return error.MissingWeight;
        return a;
    }

    fn tensorPart(r: *const Reader, base: []const u8, leaf: []const u8) !Array {
        var nb: [320]u8 = undefined;
        const full = try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf });
        return r.share(full);
    }

    pub fn proj(r: *Reader, base: []const u8, in_dim: u32) !Linear {
        const w = try r.tensorPart(base, "weight");
        if (w.ctx == null) return error.MissingWeight;
        errdefer _ = mlx.mlx_array_free(w);
        if (mlx.getShape(w).len < 2) return error.NotAProjection;
        const sc = try r.tensorPart(base, "scales");
        errdefer if (sc.ctx != null) {
            _ = mlx.mlx_array_free(sc);
        };
        if (sc.ctx == null) {
            const wt = try transposeBf16Weight(w, r.s);
            _ = mlx.mlx_array_free(w);
            return .{ .w = wt };
        }
        const bi = try r.tensorPart(base, "biases");
        errdefer if (bi.ctx != null) {
            _ = mlx.mlx_array_free(bi);
        };
        const qp = quant_params.computeQuantParams(r.model_qp, w, sc, if (in_dim > 0) in_dim else null);
        return .{ .w = w, .s = sc, .b = bi, .bits = qp.bits, .group_size = qp.group_size, .mode = qp.mode };
    }

    pub fn bank(r: *Reader, base: []const u8, in_dim: u32) !Bank {
        const l = try r.proj(base, in_dim);
        if (l.s.ctx == null) {
            if (std.mem.eql(u8, r.block_json, "{}")) return .{ .w = l.w, .qp = .{ .bits = 0, .group_size = 64 } };
            _ = mlx.mlx_array_free(l.w);
            return error.DenseExpertBankUnsupported;
        }
        return .{ .w = l.w, .s = l.s, .b = l.b, .qp = .{ .bits = l.bits, .group_size = l.group_size, .mode = l.mode } };
    }

    /// `rfTensorOf` on this reader's source and marker.
    pub fn rfTensor(r: *const Reader, base: []const u8, kind: hint8_rf.Kind, want_h: u32) !?RfTensor {
        return rfTensorOf(r.src, r.rf, base, kind, want_h);
    }

    pub fn tableAt(r: *Reader, base: []const u8, in_dim: u32) !Linear {
        // A pack's HINT8-RF projection: its codes and row scales, read as they are (the trunk and the head, h 256).
        if (try r.rfTensor(base, .linear, 256)) |t| return .{ .w = t.w, .s = t.s, .pack_rf = true };
        var nb: [256]u8 = undefined;
        const w = r.src.tensor(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        if (w.ctx == null) return error.MissingWeight;
        switch (mlx.mlx_array_dtype(.{ .ctx = w.ctx })) {
            .bfloat16, .float16, .float32 => return .{ .w = try r.need(nb[0 .. base.len + 7]) },
            else => {},
        }
        if (r.src.tensor(try std.fmt.bufPrint(&nb, "{s}.scales", .{base})).ctx == null) return error.MissingWeight;
        return r.proj(base, in_dim);
    }
};

/// A HINT8-RF tensor's codes and scales (the caller owns both).
pub const RfTensor = struct { w: Array, s: Array };

fn factsOf(a: Array, shape_buf: *[4]i64) hint8_rf.Facts {
    const sh = mlx.getShape(a);
    const n: usize = @min(sh.len, shape_buf.len);
    for (sh[0..n], shape_buf[0..n]) |d, *o| o.* = d;
    const dt = mlx.mlx_array_dtype(a);
    return .{ .int8 = dt == .int8, .float32 = dt == .float32, .shape = shape_buf[0..n] };
}

pub const RfRefused = error{Hint8RfTensorRefused};

/// `base` as a pack's HINT8-RF tensor of `kind` at h `want_h`, or null when it is not one (no `hint8-rf` marker, no
/// `.weight`, or a `.weight` that is not I8: the source's form, read by its own reader). The standard's rules 22-24 are
/// checked here, once; a tensor that breaks one, or whose marker h differs from `want_h`, refuses the load by name.
pub fn rfTensorOf(src: *const quant_abi.Source, marker: ?*const hint8_rf.Marker, base: []const u8, kind: hint8_rf.Kind, want_h: u32) !?RfTensor {
    const m = marker orelse return null;
    var nw: [320]u8 = undefined;
    var ns: [320]u8 = undefined;
    var nbi: [320]u8 = undefined;
    const wname = try std.fmt.bufPrint(&nw, "{s}.weight", .{base});
    const sname = try std.fmt.bufPrint(&ns, "{s}.scales", .{base});
    const bname = try std.fmt.bufPrint(&nbi, "{s}.biases", .{base});
    const wa: Array = .{ .ctx = src.tensor(wname).ctx };
    if (wa.ctx == null) return null;
    const sa: Array = .{ .ctx = src.tensor(sname).ctx };
    var wb: [4]i64 = undefined;
    var sb: [4]i64 = undefined;
    const sf: ?hint8_rf.Facts = if (sa.ctx != null) factsOf(sa, &sb) else null;
    const h = m.hFor(base);
    switch (hint8_rf.check(factsOf(wa, &wb), sf, src.tensor(bname).ctx != null, h)) {
        .source => return null,
        .refused => |why| {
            log.err("[inkling2_hint8] {s}: {s}\n", .{ base, why });
            return error.Hint8RfTensorRefused;
        },
        .rf => |k| {
            if (k != kind) {
                log.err("[inkling2_hint8] {s}: a hint8-rf {s} where the model reads a {s}\n", .{ base, @tagName(k), @tagName(kind) });
                return error.Hint8RfTensorRefused;
            }
            if (h != want_h) {
                log.err("[inkling2_hint8] {s}: the marker gives h {d}; the model's int8 path reads it at h {d}\n", .{ base, h, want_h });
                return error.Hint8RfTensorRefused;
            }
        },
    }
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_array_set(&w, wa));
    var s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(s);
    try mlx.check(mlx.mlx_array_set(&s, sa));
    return .{ .w = w, .s = s };
}

pub fn arr(a: abi.Array) Array {
    return .{ .ctx = a.ctx };
}

pub fn join(o: *Owned, parts: []const *Linear, s: mlx.mlx_stream) !Joined {
    var triples: [4][3]*Array = undefined;
    var originals: [4][3]Array = undefined;
    for (parts, 0..) |p, i| {
        triples[i] = .{ &p.w, &p.s, &p.b };
        originals[i] = .{ p.w, p.s, p.b };
    }
    const fused = (try fuseRowGroup(triples[0..parts.len], s)) orelse return .{};
    for (originals[0..parts.len]) |orig| for (orig) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    errdefer for ([_]Array{ fused.w, fused.s, fused.b }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    try o.linear(.{ .w = fused.w, .s = fused.s, .b = fused.b });
    const q = parts[0];
    return .{ .lin = .{ .w = fused.w, .s = fused.s, .b = fused.b, .bits = q.bits, .group_size = q.group_size, .mode = q.mode }, .widths = fused.widths };
}

pub fn probePrefix(src: *const quant_abi.Source, prefixes: []const []const u8, probe: []const u8) ?[]const u8 {
    for (prefixes) |p| {
        var nb: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&nb, "{s}.{s}", .{ p, probe }) catch continue;
        if (src.tensor(key).ctx != null) return p;
    }
    return null;
}

pub fn headOf(r: *Reader, o: *Owned, embed: Linear, hidden: u32, tied: bool) !Linear {
    var nb: [160]u8 = undefined;
    const nested = if (std.mem.eql(u8, r.prefix, "language_model.model")) "language_model" else r.prefix;
    for ([_][]const u8{ try std.fmt.bufPrint(&nb, "{s}.lm_head", .{nested}), "lm_head" }) |base| {
        var kb: [176]u8 = undefined;
        if (r.src.tensor(try std.fmt.bufPrint(&kb, "{s}.weight", .{base})).ctx == null) continue;
        const head = try r.tableAt(base, hidden);
        errdefer for ([_]Array{ head.w, head.s, head.b, head.bias }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        try o.linear(head);
        return head;
    }
    if (!tied) return error.MissingWeight;
    return embed;
}

pub fn bf16Scalar(o: *Owned, v: f32, s: mlx.mlx_stream) !Array {
    const f = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    try o.own(out);
    return out;
}
