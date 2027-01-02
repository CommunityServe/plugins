//! copied_from: mlx-serve src/plugins/deepseek_v4/contract_kit.zig at 18091d328, with three helpers of the gdn and deepseek_v41 contracts.
//! The DeepSeek family's kernel-contract test type: one generic `Case(D)` per kernel, where `D` declares the launch's
//! geometry, the inputs a gate asks for (`fill`), the output count and the float64 formula (`compute`, which with an
//! accumulator set also simulates gate 4's sums). Optional `D.check` states a rule of its own (quantizers, top-k).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kc = @import("mlx_serve").testing.kernel_contract;

pub const spec = kc.spec;
pub const metal = kc.metal;
pub const gates = kc.gates;
pub const Shape = spec.Shape;
pub const Fill = spec.Fill;
pub const Accum = spec.Accum;
pub const Order = spec.Order;
const host = kc.host;
const Val = host.Val;
const U = host.U;

pub const nan = std.math.nan(f64);
pub const inf = std.math.inf(f64);

/// One input as the kernel binds it: dtype, shape and its values (already rounded to the dtype).
pub const In = struct { dt: mlx.mlx_dtype, dims: [4]c_int = @splat(0), nd: usize, v: []f64 };

/// How a `compute` sums: float64 (`acc` null) or gate 4's simulated accumulator in an order.
pub const Sum = struct {
    acc: ?Accum = null,
    order: Order = .sequential,

    /// `t`'s terms summed as asked.
    pub fn of(s: Sum, t: []const f64) f64 {
        if (s.acc) |a| return spec.sumIn(a, s.order, t);
        var r: f64 = 0;
        for (t) |v| r += v;
        return r;
    }
};

pub fn Case(comptime D: type) type {
    return struct {
        const Self = @This();

        rig: metal.Rig,
        launch: *const metal.Launch,
        p: D.Params,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        ins: [metal.max_buffers]In = undefined,
        n_in: usize = 0,
        args: [metal.max_buffers]mlx.mlx_array = undefined,
        /// A stated rule's finding, returned by `check`.
        msg: [256]u8 = undefined,
        /// The outputs `D.output` gathers after each run, for a kernel whose result lands in a bound input.
        own: std.ArrayList(u8) = .empty,

        pub fn init(a: std.mem.Allocator, launch: *const metal.Launch, p: D.Params) Self {
            return .{ .rig = metal.Rig.init(a), .launch = launch, .p = p, .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.own.deinit(self.arena.child_allocator);
            self.rig.deinit();
            self.arena.deinit();
        }

        pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
            return D.geometry(self.p, shape);
        }

        /// A new input of `dims` as `dt`, its values to fill (zeroed); bound in the order added.
        pub fn add(self: *Self, dt: mlx.mlx_dtype, dims: []const usize) ![]f64 {
            var n: usize = 1;
            var x = In{ .dt = dt, .nd = dims.len, .v = &.{} };
            if (self.n_in == self.ins.len) return error.TooManyInputs;
            if (dims.len > x.dims.len) return error.InputPastFourDims;
            for (dims, 0..) |d, i| {
                n *= d;
                x.dims[i] = @intCast(d);
            }
            x.v = try self.arena.allocator().alloc(f64, n);
            @memset(x.v, 0);
            self.ins[self.n_in] = x;
            self.n_in += 1;
            return x.v;
        }

        /// Input `i`'s values.
        pub fn in(self: *const Self, i: usize) []f64 {
            return self.ins[i].v;
        }

        pub fn scratch(self: *const Self) std.mem.Allocator {
            return self.arena.child_allocator;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: Fill, seed: u64) !bool {
            if (D.geometry(self.p, shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            self.n_in = 0;
            var prng = std.Random.DefaultPrng.init(seed);
            try D.fill(self, fill, prng.random());
            self.rig.reset();
            for (self.ins[0..self.n_in], 0..) |x, i| {
                for (x.v) |*v| v.* = kc.host.rt(x.dt, v.*);
                self.args[i] = try self.rig.input(x.dt, x.dims[0..x.nd], x.v);
            }
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, D.geometry(self.p, self.shape).?, self.args[0..self.n_in]);
            if (comptime @hasDecl(D, "output")) {
                self.own.clearRetainingCapacity();
                try D.output(self, &self.own);
            }
        }

        /// What the gates read as the last run's outputs.
        pub fn outBytes(self: *Self) []const u8 {
            return if (comptime @hasDecl(D, "output")) self.own.items else self.rig.outputBytes();
        }

        pub fn count(self: *const Self) usize {
            return D.count(self.p, self.shape);
        }

        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            @memset(mag, 0);
            try D.compute(self, want, mag, .{});
        }

        pub fn simulate(self: *const Self, acc: Accum, order: Order, out: []f64) !void {
            const mag = try self.scratch().alloc(f64, out.len);
            defer self.scratch().free(mag);
            try D.compute(self, out, mag, .{ .acc = acc, .order = order });
        }

        pub fn replaced(self: *Self) ![]const u8 {
            if (comptime @hasDecl(D, "replaced")) return D.replaced(self) else unreachable;
        }

        pub fn check(self: *Self, at: spec.Gate) !?[]const u8 {
            if (comptime @hasDecl(D, "check")) return D.check(self, at) else unreachable;
        }

        /// The last run's outputs read as `e`, into `out`.
        pub fn outputs(self: *Self, e: spec.Elem, out: []f64) void {
            for (out, 0..) |*o, i| o.* = spec.read(e, self.outBytes(), i);
        }
    };
}

/// Registers `D` at `p`: the harness's hooks, with `check` only where `D` states a rule for these params.
pub fn add(set: *kc.Set, comptime D: type, launch: *const metal.Launch, p: D.Params, s: spec.Spec) !void {
    const T = Case(D);
    const V = struct {
        const full = blk: {
            var v = gates.hooks(T);
            if (!@hasDecl(D, "replaced")) v.replaced = null;
            if (@hasDecl(D, "output")) v.output = struct {
                fn f(ctx: *anyopaque) anyerror![]const u8 {
                    return @as(*T, @ptrCast(@alignCast(ctx))).outBytes();
                }
            }.f;
            break :blk v;
        };
        const plain = blk: {
            var v = full;
            v.check = null;
            break :blk v;
        };
        fn free(a: std.mem.Allocator, ctx: *anyopaque) void {
            const c: *T = @ptrCast(@alignCast(ctx));
            c.deinit();
            a.destroy(c);
        }
    };
    const checks = @hasDecl(D, "check") and (!@hasDecl(D, "checks") or D.checks(p));
    const c = try set.a.create(T);
    errdefer set.a.destroy(c);
    c.* = .init(set.a, launch, p);
    try set.frees.ensureUnusedCapacity(set.a, 1);
    try set.kernels.append(set.a, .{ .spec = s, .ctx = c, .vt = if (checks) &V.full else &V.plain });
    set.frees.appendAssumeCapacity(V.free);
}

/// Uniform values in [lo, hi).
pub fn uniform(rng: std.Random, out: []f64, lo: f64, hi: f64) void {
    for (out) |*v| v.* = lo + (hi - lo) * rng.float(f64);
}

/// Places NaN, +Inf and -Inf in `v` (a [rows, k] row-major input): row 0 a NaN, row 1 +Inf, row 2 -Inf, row 3 both
/// infinities; rows past 3 stay finite.
pub fn plantRows(v: []f64, rows: usize, k: usize) void {
    const at = [_][2]usize{ .{ 0, k / 3 }, .{ 1, k / 2 }, .{ 2, k - 1 }, .{ 3, 0 }, .{ 3, k - 1 } };
    const put = [_]f64{ nan, inf, -inf, inf, -inf };
    for (at, put) |p, val| if (p[0] < rows) {
        v[p[0] * k + p[1]] = val;
    };
}

/// IEEE max that propagates NaN (MLX's `maximum`), unlike Metal's `fmax`.
pub fn maxN(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return nan;
    return @max(a, b);
}

pub fn minN(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return nan;
    return @min(a, b);
}

/// Compares the last run's outputs to `want` with per-output allowances `allow` (`got == want` passes, classes must
/// match); null when every output passes, else a description in `buf`.
pub fn within(buf: []u8, got: []const f64, want: []const f64, allow: []const f64) ?[]const u8 {
    for (got, want, allow, 0..) |g, w, l, i| {
        if (spec.classOf(g) != spec.classOf(w)) return std.fmt.bufPrint(buf, "output {d} is {e} where float64 gives {e}", .{ i, g, w }) catch "class differs";
        if (g == w or spec.classOf(w) != .finite) continue;
        if (!(@abs(g - w) <= l)) return std.fmt.bufPrint(buf, "output {d} is {e} where float64 gives {e} (allowed {e})", .{ i, g, w, l }) catch "outside";
    }
    return null;
}

// ── tests ──

test "deepseek kernel kit: a float64 sum and a simulated one" {
    const t = [_]f64{ 1, 0x1p-30, -1 };
    try std.testing.expectEqual(@as(f64, 0x1p-30), (Sum{}).of(&t));
    try std.testing.expectEqual(@as(f64, 0), (Sum{ .acc = .f32 }).of(&t));
}

test "deepseek kernel kit: an input past Metal's 31 buffers is refused, never written past the case" {
    const D = struct {
        pub const Params = struct {};
        pub fn geometry(_: Params, _: Shape) ?metal.Geometry {
            return .{ .grid = .{ 1, 1, 1 }, .tg = .{ 1, 1, 1 } };
        }
        pub fn fill(c: anytype, _: Fill, _: std.Random) !void {
            for (0..32) |_| _ = try c.add(.float32, &.{1});
        }
    };
    const l = metal.Launch{ .name = "wide", .inputs = &.{}, .outputs = &.{}, .source = "", .tg_bytes = 0 };
    var c = Case(D).init(std.testing.allocator, &l, .{});
    defer c.deinit();
    try std.testing.expectError(error.TooManyInputs, c.prepare(.{ .rows = 1, .n = 1, .k = 1 }, .random, 0));
}

/// One step of the delta rule on a state row: decay, kv = state . k, delta = (v - kv) * beta, state += k * delta,
/// out = state . q. Sums in `acc` (null: float64) in `order`; `depth` the device's longest summation chain.
pub fn step(st: []Val, k: []const Val, q: []const Val, v: Val, g: []const Val, beta: Val, depth: f64, acc: ?spec.Accum, order: spec.Order, terms: []f64) Val {
    var e: f64 = 0;
    var m: f64 = 0;
    for (st, k, terms, 0..) |*s, kk, *t, i| {
        const gg = g[if (g.len == 1) 0 else i];
        const d = s.v * gg.v;
        const old = s.*;
        s.* = .{ .v = d, .e = @abs(gg.v) * old.e + @abs(old.v) * gg.e + U * @abs(d) };
        t.* = s.v * kk.v;
        e += @abs(kk.v) * s.e + @abs(s.v) * kk.e;
        m += @abs(t.*);
    }
    const kv = Val{ .v = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms), .e = e + spec.gamma(depth, U) * m };
    const diff = v.v - kv.v;
    const delta = Val{ .v = diff * beta.v, .e = (v.e + kv.e + U * (@abs(v.v) + @abs(kv.v))) * @abs(beta.v) + @abs(diff) * beta.e + U * @abs(diff * beta.v) };
    e = 0;
    m = 0;
    for (st, k, q, terms) |*s, kk, qq, *t| {
        const added = kk.v * delta.v;
        const nv = s.v + added;
        const old = s.*;
        s.* = .{ .v = nv, .e = old.e + @abs(kk.v) * delta.e + @abs(delta.v) * kk.e + spec.gamma(2, U) * (@abs(old.v) + @abs(added)) };
        t.* = s.v * qq.v;
        e += @abs(qq.v) * s.e + @abs(s.v) * qq.e;
        m += @abs(t.*);
    }
    return .{ .v = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms), .e = e + spec.gamma(depth, U) * m };
}

/// rsqrt(sum(x^2) * inv_n + eps) as the kernels take it (inv_n 1 / n: an RMS norm, 1: an l2 norm): 4 squares a lane,
/// then the simd tree (depth 9); a power-of-two inv_n is exact; precise rsqrt.
pub fn rmsInv(xs: []const Val, inv_n: f64, eps: f64, acc: ?spec.Accum, order: spec.Order, terms: []f64) Val {
    var e: f64 = 0;
    var m: f64 = 0;
    for (xs, terms[0..xs.len]) |x, *t| {
        t.* = x.v * x.v;
        e += 2 * @abs(x.v) * x.e + x.e * x.e;
        m += t.*;
    }
    const ss = if (acc) |ac| spec.sumIn(ac, order, terms[0..xs.len]) else host.sum(terms[0..xs.len]);
    const ms = Val{ .v = ss * inv_n + eps, .e = (e + spec.gamma(9, U) * m) * inv_n + U * @abs(ss * inv_n + eps) };
    const inv = 1 / @sqrt(ms.v);
    return .{ .v = inv, .e = inv * (0.51 * ms.e / ms.v + 4 * U) };
}

/// Mirrored-integer stress rows (gate 4): the first half's terms positive, the second half the same terms negated on a
/// shuffle of its positions, x's halves one apart on 8 entries; entry 8 is the pair (xmax, wmax). Partial sums grow
/// past fp16's range and bf16's resolution; the total is a small integer; fp32 holds every partial sum exactly in
/// any order while k/2 * xmax * wmax stays below 2^24.
pub fn stressDot(rng: std.Random, x: []f64, w: []f64, rows: usize, k: usize, xmax: i32, wmax: i32, scratch: std.mem.Allocator) !void {
    const h = k / 2;
    const perm = try scratch.alloc(usize, h);
    defer scratch.free(perm);
    for (perm, 0..) |*q, i| q.* = i;
    rng.shuffle(usize, perm);
    @memset(x, 0);
    for (0..h) |i| {
        x[i] = if (i == 8) @floatFromInt(xmax) else @floatFromInt(rng.intRangeAtMost(i32, 1, xmax));
        x[h + perm[i]] = x[i] + @as(f64, if (i < 8) 1 else 0);
    }
    @memset(w, 0);
    for (0..rows) |r| for (0..h) |i| {
        const c: f64 = if (i == 8) @floatFromInt(wmax) else @floatFromInt(rng.intRangeAtMost(i32, 1, if (i < 8) @min(wmax, 3) else wmax));
        w[r * k + i] = c;
        w[r * k + h + perm[i]] = -c;
    };
}
