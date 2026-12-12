//! Projections as the pack stores them: dense BF16/F32 tensors, or MXFP4/MXFP8 weight + E8M0 scales read
//! through mlx_quantized_matmul. The pack keeps mlx-lm's `[out, in]` order (multilinears `[groups, out, in]`).

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const A = c.mlx_array;

pub const Mode = enum { dense, mxfp4, mxfp8, affine };

const gpa = std.heap.c_allocator;

/// Appends a Linear's arrays to a compiled closure's input list, in `takeInput` order.
pub fn pushInputs(list: *std.ArrayList(A), l: Linear) !void {
    try list.append(gpa, l.w);
    if (l.mode != .dense) try list.append(gpa, l.scales);
    if (l.mode == .affine) try list.append(gpa, l.biases);
}

/// Rebuilds a Linear whose arrays come from closure inputs (template `t` keeps mode/bits/group).
pub fn takeInput(t: *const Linear, args: []const A, cur: *usize) Linear {
    var l = t.*;
    l.w = args[cur.*];
    l.scales = .{ .ctx = null };
    l.biases = .{ .ctx = null };
    cur.* += 1;
    if (l.mode != .dense) {
        l.scales = args[cur.*];
        cur.* += 1;
    }
    if (l.mode == .affine) {
        l.biases = args[cur.*];
        cur.* += 1;
    }
    return l;
}

pub fn modeString(m: Mode) [*c]const u8 {
    return switch (m) {
        .mxfp4 => "mxfp4",
        .mxfp8 => "mxfp8",
        .affine => "affine",
        .dense => unreachable,
    };
}

pub const Linear = struct {
    w: A,
    scales: A = .{ .ctx = null },
    biases: A = .{ .ctx = null },
    bits: u32 = 0,
    group: u32 = 32,
    mode: Mode = .dense,

    pub fn call(self: *const Linear, g: *ops.Graph, x: A) !A {
        switch (self.mode) {
            .dense => {
                const axes = [_]c_int{ 1, 0 };
                return g.matmul(x, try g.op(c.mlx_transpose_axes, .{ self.w, &axes, axes.len }));
            },
            .mxfp4, .mxfp8, .affine => return g.op(c.mlx_quantized_matmul, .{
                x,      self.w, self.scales, self.biases, true,
                c.mlx_optional_int{ .value = @intCast(self.group), .has_value = true },
                c.mlx_optional_int{ .value = @intCast(self.bits), .has_value = true },
                modeString(self.mode),
            }),
        }
    }
};

/// A dense bf16 copy of a quantized projection, for the small per-head banks where one batched
/// matmul beats a loop of quantized matmuls every step. Dense weights pass through.
fn dequantize(g: *ops.Graph, w: A, scales: A, biases: A, bits: u32, group: u32, mode: Mode) !A {
    const r = try g.op(c.mlx_dequantize, .{
        w, scales, biases,
        c.mlx_optional_int{ .value = @intCast(group), .has_value = true },
        c.mlx_optional_int{ .value = @intCast(bits), .has_value = true },
        modeString(mode),
        A{ .ctx = null },
        c.mlx_optional_dtype{ .value = c.MLX_BFLOAT16, .has_value = true },
    });
    // Kept past the load graph: the model owns it for the process's life.
    var kept = c.mlx_array_new();
    _ = c.mlx_array_set(&kept, r);
    g.force(r);
    return kept;
}

pub fn denseMulti(m: MultiLinear, g: *ops.Graph) !MultiLinear {
    if (m.mode == .dense) return m;
    return .{ .w = try dequantize(g, m.w, m.scales, m.biases, m.bits, m.group, m.mode), .groups = m.groups };
}

/// `groups` independent `[out, in]` projections (the VHA `wo_a` mixer and the per-expert banks).
pub const MultiLinear = struct {
    w: A,
    scales: A = .{ .ctx = null },
    biases: A = .{ .ctx = null },
    bits: u32 = 0,
    group: u32 = 32,
    mode: Mode = .dense,
    groups: u32,

    /// `x @ w` (no transpose), the MLA kv up-projections: a single kv head broadcasts over the heads.
    pub fn callNoTranspose(self: *const MultiLinear, g: *ops.Graph, x: A) !A {
        return switch (self.mode) {
            .dense => g.matmul(x, self.w),
            else => error.Unsupported,
        };
    }

    /// `x`: `[B, groups, L, in]` -> `[B, groups, L, out]`.
    pub fn call(self: *const MultiLinear, g: *ops.Graph, x: A) !A {
        switch (self.mode) {
            .dense => {
                const axes = [_]c_int{ 0, 2, 1 };
                return g.matmul(x, try g.op(c.mlx_transpose_axes, .{ self.w, &axes, axes.len }));
            },
            .mxfp4, .mxfp8, .affine => {
                const ws = ops.shape(self.w);
                const ss = ops.shape(self.scales);
                const bs = if (self.biases.ctx != null) ops.shape(self.biases) else ss;
                const xs = ops.shape(x);
                const b: c_int = xs[0];
                const l: c_int = xs[2];
                const in_dim: c_int = xs[3];
                const out_dim: c_int = ws[1];
                const results = try std.heap.c_allocator.alloc(A, self.groups);
                defer std.heap.c_allocator.free(results);
                for (0..self.groups) |gi| {
                    const gi_i: c_int = @intCast(gi);
                    const wg = try g.slice(self.w, &.{ gi_i, 0, 0 }, &.{ gi_i + 1, out_dim, ws[2] }, &.{ 1, 1, 1 });
                    const sg = try g.slice(self.scales, &.{ gi_i, 0, 0 }, &.{ gi_i + 1, out_dim, ss[2] }, &.{ 1, 1, 1 });
                    const xg = try g.slice(x, &.{ 0, gi_i, 0, 0 }, &.{ b, gi_i + 1, l, in_dim }, &.{ 1, 1, 1, 1 });
                    results[gi] = try g.op(c.mlx_quantized_matmul, .{
                        try g.op(c.mlx_squeeze_axis, .{ xg, 1 }),
                        try g.op(c.mlx_squeeze_axis, .{ wg, 0 }),
                        try g.op(c.mlx_squeeze_axis, .{ sg, 0 }),
                        if (self.biases.ctx != null)
                            try g.op(c.mlx_squeeze_axis, .{ try g.slice(self.biases, &.{ gi_i, 0, 0 }, &.{ gi_i + 1, bs[1], bs[2] }, &.{ 1, 1, 1 }), 0 })
                        else
                            A{ .ctx = null },
                        true,
                        c.mlx_optional_int{ .value = @intCast(self.group), .has_value = true },
                        c.mlx_optional_int{ .value = @intCast(self.bits), .has_value = true },
                        modeString(self.mode),
                    });
                }
                const vec = c.mlx_vector_array_new_data(results.ptr, results.len);
                defer _ = c.mlx_vector_array_free(vec);
                return g.op(c.mlx_stack_axis, .{ vec, 1 });
            },
        }
    }
};

/// A new reference on a pack tensor (the source is valid during load only).
fn take(t: anytype) A {
    var r = c.mlx_array_new();
    if (t.ctx == null) return r;
    if (c.mlx_array_set(&r, .{ .ctx = t.ctx }) != 0) return c.mlx_array_new();
    return r;
}

/// A projection from a pack tensor: `name` plus, when present, its `.scales` sibling decides the format.
pub fn fromSource(src: anytype, name: []const u8, buf: []u8) Linear {
    var l: Linear = .{ .w = take(src.tensor(name)) };
    // The pack names a quantized tensor's scales beside it: `wq_a.weight` -> `wq_a.scales`.
    const stem = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - ".weight".len] else name;
    const sc_name = std.fmt.bufPrint(buf, "{s}.scales", .{stem}) catch return l;
    const sc = src.tensor(sc_name);
    if (sc.ctx != null) {
        l.scales = take(sc);
        const bi_name = std.fmt.bufPrint(buf, "{s}.biases", .{stem}) catch return l;
        const bi = src.tensor(bi_name);
        const is_expert = std.mem.indexOf(u8, name, ".switch_mlp.") != null;
        if (bi.ctx != null) {
            // Affine (our own packs): group 64, experts 4-bit and the rest 8-bit.
            l.biases = take(bi);
            l.mode = .affine;
            l.bits = if (is_expert) 4 else 8;
            l.group = 64;
        } else {
            l.mode = if (is_expert) .mxfp4 else .mxfp8;
            l.bits = if (l.mode == .mxfp4) 4 else 8;
        }
    }
    return l;
}
