//! Helpers the numeric components share: the weight handles a component owns, the pack reads that refuse by
//! name, and the small Scope ops the kit's Scope lacks.

const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const Weights = @import("mlx_serve").weights.load.Weights;

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = mlx_scope.Scope;

/// A null handle, for an array that a failed load never reached.
pub const none = Array{ .ctx = null };

pub fn freeArr(a: Array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

pub const Lin = struct { w: Array = none, b: Array = none };

/// The array handles one component owns, freed together, and the component's name that its refusals log under.
///
/// `w` is the pack's resident Weights map. Engine.load runs `defer w.deinit()` right after the component loads,
/// and that frees every array in the map. Anything a load retains beyond the call must be an owned copy made by
/// `copy` or mlx_array_set, never the `w.get` handle itself.
pub const Owned = struct {
    tag: []const u8,
    alloc: std.mem.Allocator,
    arrs: std.ArrayList(Array) = .empty,

    /// Takes over `handle`, which was made outside the pack map. It is freed here if the list cannot grow.
    pub fn take(self: *Owned, handle: Array) !void {
        self.arrs.append(self.alloc, handle) catch |e| {
            freeArr(handle);
            return e;
        };
    }

    /// A new owned handle on `arr`.
    pub fn copy(self: *Owned, arr: Array) !Array {
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, arr));
        try self.take(out);
        return out;
    }

    pub fn deinit(self: *Owned) void {
        for (self.arrs.items) |a| freeArr(a);
        self.arrs.deinit(self.alloc);
        self.arrs = .empty;
    }

    pub fn refuseShape(self: *const Owned, key_str: []const u8, sh: []const c_int) error{UnsupportedIndexttsGeometry} {
        log.err("[indextts] {s}: tensor {s} has shape [", .{ self.tag, key_str });
        for (sh, 0..) |d, i| log.err("{s}{d}", .{ if (i > 0) ", " else "", d });
        log.err("], refusing\n", .{});
        return error.UnsupportedIndexttsGeometry;
    }

    /// `arr` has exactly `want`, or the shape refusal naming `key_str`.
    pub fn check(self: *const Owned, arr: Array, key_str: []const u8, want: []const u64) !void {
        const sh = mlx.getShape(arr);
        if (sh.len != want.len) return self.refuseShape(key_str, sh);
        for (sh, want) |got, wv| {
            if (got < 0 or @as(u64, @intCast(got)) != wv) return self.refuseShape(key_str, sh);
        }
    }

    /// An owned copy of the pack tensor `key_str`, or the missing-weight refusal by name.
    pub fn own(self: *Owned, w: *const Weights, key_str: []const u8) !Array {
        const arr = w.get(key_str) orelse {
            log.err("[indextts] {s}: MISSING WEIGHT {s}\n", .{ self.tag, key_str });
            return error.MissingIndexttsWeight;
        };
        return self.copy(arr);
    }

    /// f16 pack tensor retained as an owned f32 copy.
    pub fn ownF32(self: *Owned, w: *const Weights, key_str: []const u8, s: S) !Array {
        const arr = w.get(key_str) orelse {
            log.err("[indextts] {s}: MISSING WEIGHT {s}\n", .{ self.tag, key_str });
            return error.MissingIndexttsWeight;
        };
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&out, arr, .float32, s));
        try self.take(out);
        return out;
    }

    /// `own`, then the shape gate by name.
    pub fn ownShaped(self: *Owned, w: *const Weights, key_str: []const u8, want: []const u64) !Array {
        const out = try self.own(w, key_str);
        try self.check(out, key_str, want);
        return out;
    }

    /// `ownF32`, then the shape gate by name.
    pub fn ownF32Shaped(self: *Owned, w: *const Weights, key_str: []const u8, want: []const u64, s: S) !Array {
        const out = try self.ownF32(w, key_str, s);
        try self.check(out, key_str, want);
        return out;
    }

    /// Returns `base.weight` and `base.bias`. Both load first and both pass the shape gate after, in that order,
    /// so a missing tensor is the missing-weight refusal even when its partner is mis-shaped.
    pub fn lin(self: *Owned, w: *const Weights, base: []const u8, want_w: []const u64, want_b: []const u64) !Lin {
        var kb: [192]u8 = undefined;
        const kw = key(&kb, "{s}.weight", .{base});
        const kbias = key(kb[kw.len..], "{s}.bias", .{base});
        const out = Lin{ .w = try self.own(w, kw), .b = try self.own(w, kbias) };
        try self.check(out.w, kw, want_w);
        try self.check(out.b, kbias, want_b);
        return out;
    }
};

/// The missing-weight refusal for the GPT-side loaders, which name no component.
pub fn missing(key_str: []const u8) error{MissingIndexttsWeight} {
    log.err("[indextts] MISSING WEIGHT: {s}\n", .{key_str});
    return error.MissingIndexttsWeight;
}

pub fn key(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// mlx_expand_dims as a free helper. Scope has no expandDims, and ops.zig keeps one on Graph.
pub fn expandDims(sc: *Scope, x: Array, axis: c_int) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_expand_dims(&o, x, axis, sc.s), &o);
}

/// Channels-last conv1d with an explicit group count and dilation 1. Scope.conv1d fixes groups at 1.
pub fn conv1dGroups(sc: *Scope, x: Array, w: Array, stride: c_int, padding: c_int, groups: c_int) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_conv1d(&o, x, w, stride, padding, 1, groups, sc.s), &o);
}

pub fn ones(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_ones(&o, shape.ptr, shape.len, dt, sc.s), &o);
}

pub fn where(sc: *Scope, cond: Array, x: Array, y: Array) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_where(&o, cond, x, y, sc.s), &o);
}

pub fn sqrt(sc: *Scope, x: Array) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_sqrt(&o, x, sc.s), &o);
}

fn meanAxis(sc: *Scope, x: Array, axis: c_int) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_mean_axis(&o, x, axis, true, sc.s), &o);
}

/// LayerNorm with the statistics in f32, as `mx.fast.layer_norm` accumulates them. The variance is biased and
/// taken over the last axis, and eps sits inside the sqrt. An f16 `mean` is an f16 sum. Over a wide row the sum of
/// squares overflows to inf, `1 / sqrt(inf)` is 0 and the layer returns its bias alone. The weights are promoted
/// across the dtype boundary, and a narrow `x` gets its result back in its own dtype.
pub fn layerNorm(sc: *Scope, x: Array, w: Array, b: Array, eps: f32) !Array {
    const dt = mlx.mlx_array_dtype(x);
    const wide = if (dt == .float32) x else try sc.astype(x, .float32);
    const mean = try meanAxis(sc, wide, -1);
    const centered = try sc.sub(wide, mean);
    var vr = try sc.mul(centered, centered);
    vr = try meanAxis(sc, vr, -1);
    var inv = try sc.addS(vr, eps);
    inv = try sqrt(sc, inv);
    inv = try sc.div(try sc.scalarLike(inv, 1.0), inv);
    var y = try sc.mul(centered, inv);
    y = try sc.mul(y, w);
    const out = try sc.add(y, b);
    return if (dt == .float32) out else sc.astype(out, dt);
}

/// Logs `[indextts] <what>: <error name>` and returns `err`, for a failure the caller cannot name better.
pub fn fail(comptime what: []const u8, args: anytype, err: anyerror) anyerror {
    log.err("[indextts] " ++ what ++ ": {s}\n", args ++ .{@errorName(err)});
    return err;
}
