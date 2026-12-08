//! The helpers the two frontend models share: the weight handles a model owns, the safetensors key a `path` builds,
//! and the small Scope ops and predicates both use.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const log = @import("mlx_serve").log;
const Weights = @import("mlx_serve").weights.load.Weights;

const A = mlx.mlx_array;

/// What every reference `load` takes from `Weights`: a +1 on the map's handle, `capacity` at most. The layer
/// structs alias these handles; `deinit` frees them from here and nowhere else.
pub fn Owned(comptime capacity: usize) type {
    return struct {
        items: [capacity]A = undefined,
        len: usize = 0,

        const Self = @This();

        /// The float16 tensor at `path` (`.{ "encoder_layers", i, "ffn1", "weight" }`), refused by key and shape.
        pub fn take(self: *Self, w: *const Weights, path: anytype, shape: []const c_int) !A {
            var kb: [128]u8 = undefined;
            const name = key(&kb, path);
            const src = w.get(name) orelse {
                log.err("[indextts] MISSING WEIGHT: {s}\n", .{name});
                return error.MissingRefFeWeight;
            };
            const got = mlx.getShape(src);
            const dt = mlx.mlx_array_dtype(src);
            if (dt != .float16 or !std.mem.eql(c_int, got, shape)) {
                var b1: [64]u8 = undefined;
                var b2: [64]u8 = undefined;
                log.err("[indextts] {s} is {s} {s}, expected float16 {s}\n", .{ name, @tagName(dt), fmtShape(&b1, got), fmtShape(&b2, shape) });
                return error.BadRefFeWeight;
            }
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&h, src));
            self.items[self.len] = h;
            self.len += 1;
            return h;
        }

        /// Every handle is materialized once, so no weight stays a lazy file read after the load.
        pub fn evalAll(self: *const Self) !void {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (self.items[0..self.len]) |h| try mlx.check(mlx.mlx_vector_array_append_value(vec, h));
            try mlx.check(mlx.mlx_eval(vec));
        }

        pub fn deinit(self: *Self) void {
            for (self.items[0..self.len]) |h| _ = mlx.mlx_array_free(h);
            self.len = 0;
        }
    };
}

/// `x[:, None]` at `axis`.
pub fn expand(sc: *Scope, x: A, axis: c_int) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_expand_dims(&o, x, axis, sc.s), &o);
}

pub fn isFloat(dt: mlx.mlx_dtype) bool {
    return switch (dt) {
        .float16, .float32, .bfloat16, .float64 => true,
        else => false,
    };
}

/// `[1024, 160]` in `buf`.
pub fn fmtShape(buf: []u8, shape: []const c_int) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.writeByte('[') catch return buf[0..0];
    for (shape, 0..) |d, i| {
        if (i > 0) w.writeAll(", ") catch return w.buffered();
        w.print("{d}", .{d}) catch return w.buffered();
    }
    w.writeByte(']') catch {};
    return w.buffered();
}

/// The safetensors key of a `path`. Its leaves are joined with dots, and a nested tuple is a prefix that another
/// argument completes.
pub fn key(buf: []u8, path: anytype) []const u8 {
    var k = Key{ .w = .fixed(buf) };
    k.walk(path);
    return k.w.buffered();
}

/// A number the checkpoint attaches to the previous leaf with no dot. For example, `glued(1)` after `"block"`
/// reads `block1`.
pub fn glued(n: usize) Glued {
    return .{ .n = n };
}

pub const Glued = struct { n: usize };

const Key = struct {
    w: std.Io.Writer,
    leaves: usize = 0,

    fn walk(k: *Key, path: anytype) void {
        inline for (path) |part| {
            if (@TypeOf(part) == Glued) {
                k.w.print("{d}", .{part.n}) catch return;
            } else if (@typeInfo(@TypeOf(part)) == .@"struct") {
                k.walk(part);
            } else {
                if (k.leaves > 0) k.w.writeByte('.') catch return;
                k.leaves += 1;
                if (@typeInfo(@TypeOf(part)) == .int or @typeInfo(@TypeOf(part)) == .comptime_int) {
                    k.w.print("{d}", .{part}) catch {};
                } else {
                    k.w.writeAll(part) catch {};
                }
            }
        }
    }
};
