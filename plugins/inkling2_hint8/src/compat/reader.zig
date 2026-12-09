const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const fuseRowGroup = kit.blocks.linear.fused_rows.fuseRowGroup;
const linear = @import("linear.zig");
const moe = kit.bases.blocks.moe;
const row_exact = @import("row_exact.zig");
const weights_mod = @import("weights.zig");
const llama_load = @import("llama_load.zig");

const Array = mlx.mlx_array;
const Linear = linear.Linear;
const gpa = std.heap.c_allocator;

pub const Owned = struct {
    list: std.ArrayList(Array) = .empty,
    outside_rows: bool = false,

    pub fn own(o: *Owned, a: Array) !void {
        if (a.ctx != null) try o.list.append(gpa, a);
    }

    pub fn linear(o: *Owned, l: Linear) !void {
        if (!row_exact.fits(&l)) o.outside_rows = true;
        try o.gather(l);
    }

    pub fn gather(o: *Owned, l: Linear) !void {
        try o.list.ensureUnusedCapacity(gpa, 4);
        for ([_]Array{ l.w, l.s, l.b, l.bias }) |a| if (a.ctx != null) {
            o.list.appendAssumeCapacity(a);
        };
    }

    pub fn deinit(o: *Owned) void {
        for (o.list.items) |a| _ = mlx.mlx_array_free(a);
        o.list.deinit(gpa);
    }
};

pub const Reader = struct {
    inner: llama_load.Reader,
    s: ops.Stream,

    pub fn open(ctx: *const abi.LoadCtx, block_json: []const u8, prefix: []const u8) !Reader {
        const src = ctx.weights orelse return error.NoWeightSource;
        return .{
            .inner = .{
                .src = src,
                .model_qp = llama_load.parseModelQuant(block_json),
                .block_json = block_json,
                .prefix = prefix,
                .s = .{ .ctx = ctx.stream.ctx },
            },
            .s = .{ .ctx = ctx.stream.ctx },
        };
    }

    pub fn close(r: *Reader) void {
        _ = r;
    }

    pub fn name(r: *const Reader, buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
        if (r.inner.prefix.len == 0) return std.fmt.bufPrint(buf, fmt, args);
        return std.fmt.bufPrint(buf, "{s}." ++ fmt, .{r.inner.prefix} ++ args);
    }

    pub fn has(r: *const Reader, full: []const u8) bool {
        return r.inner.has(full);
    }

    pub fn share(r: *const Reader, full: []const u8) !Array {
        return r.inner.share(full);
    }

    pub fn need(r: *const Reader, full: []const u8) !Array {
        return r.inner.need(full);
    }

    pub fn proj(r: *Reader, base: []const u8, in_dim: u32) !Linear {
        return r.inner.proj(base, in_dim);
    }

    pub fn table(r: *Reader, base: []const u8, in_dim: u32) !Linear {
        return r.inner.tableAt(base, in_dim);
    }
};

pub fn join(o: *Owned, parts: []const *Linear, s: mlx.mlx_stream) !linear.Joined {
    var triples: [4][3]*Array = undefined;
    var originals: [4][3]Array = undefined;
    for (parts, 0..) |p, i| {
        triples[i] = .{ &p.w, &p.s, &p.b };
        originals[i] = .{ p.w, p.s, p.b };
    }
    const fused = (try fuseRowGroup(triples[0..parts.len], s)) orelse return .{};
    for (originals[0..parts.len]) |set| for (set) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    errdefer for ([_]Array{ fused.w, fused.s, fused.b }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    try o.linear(.{ .w = fused.w, .s = fused.s, .b = fused.b });
    const q = parts[0];
    return .{ .lin = .{ .w = fused.w, .s = fused.s, .b = fused.b, .bits = q.bits, .group_size = q.group_size, .mode = q.mode }, .widths = fused.widths };
}

pub fn headWeights(ctx: *const abi.LoadCtx, sidecars: []const []const u8, marker: []const u8, prefix: []const u8) !weights_mod.Weights {
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = ctx.model_dir.slice();
    for (sidecars) |rel| {
        if (!ctx.dir.exists(ctx.dir.ctx, abi.Str.of(rel))) continue;
        var w = try weights_mod.loadWeightsSingleFile(gpa, try std.fmt.bufPrint(&path, "{s}/{s}", .{ dir, rel }));
        if (w.get(marker) != null) return w;
        w.deinit();
    }
    const index = "model.safetensors.index.json";
    if (!ctx.dir.exists(ctx.dir.ctx, abi.Str.of(index))) return weights_mod.loadWeightsSingleFile(gpa, try std.fmt.bufPrint(&path, "{s}/model.safetensors", .{dir}));
    const cap: usize = @intCast(ctx.dir.file_bytes(ctx.dir.ctx, abi.Str.of(index)));
    const buf = try gpa.alloc(u8, cap);
    defer gpa.free(buf);
    var len: usize = 0;
    if (!ctx.dir.read(ctx.dir.ctx, abi.Str.of(index), buf.ptr, cap, &len).isOk()) return error.IndexUnreadable;
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, buf[0..len], .{});
    defer parsed.deinit();
    const map = (if (parsed.value == .object) parsed.value.object.get("weight_map") else null) orelse return error.IndexUnreadable;
    if (map != .object) return error.IndexUnreadable;
    var weights = weights_mod.Weights.init(gpa);
    errdefer weights.deinit();
    var seen: std.ArrayList([]const u8) = .empty;
    defer seen.deinit(gpa);
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    var it = map.object.iterator();
    outer: while (it.next()) |e| {
        if (!std.mem.startsWith(u8, e.key_ptr.*, prefix) or e.value_ptr.* != .string) continue;
        const shard = e.value_ptr.string;
        for (seen.items) |x| if (std.mem.eql(u8, x, shard)) continue :outer;
        try seen.append(gpa, shard);
        const p = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, shard }, 0);
        defer gpa.free(p);
        try weights_mod.loadSafetensorsFile(gpa, &weights, p, s, .{});
    }
    return weights;
}

pub fn bank(l: Linear, q: abi.Quant) moe.Bank {
    if (l.s.ctx != null) return .{ .w = l.w, .s = l.s, .b = l.b, .qp = .{ .bits = l.bits, .group_size = l.group_size, .mode = l.mode } };
    return .{ .w = l.w, .qp = .{ .bits = q.bits, .group_size = if (q.group_size > 0) q.group_size else 64, .mode = switch (q.mode) {
        .nvfp4 => .nvfp4,
        .mxfp4 => .mxfp4,
        .mxfp8 => .mxfp8,
        else => .affine,
    } } };
}
