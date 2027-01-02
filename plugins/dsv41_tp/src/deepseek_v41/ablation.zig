//! A request's directional ablation (`abi.Forward.ablation`), on the attention outputs: layer `l` writes `y - s (y . q) r`
//! under row `l + 1` of the profile's write rows `r` and read rows `q`. Only a layered profile whose one site is
//! attention is served; it is the edit a changed `wo_b` would make. The table is armed on the slot's state, because its
//! draft rounds run between the host's forwards, and a snapshot keeps it. The DSpark stages lie past the profile's rows
//! and draft plain.
//!
//! A state's rows go on under the ablation they were computed under. The rows of a `shared` one count as plain, as the
//! host's prefix cache counts them.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const dsv41 = @import("deepseek_v41.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

const supported = @import("../../config.zig").host_ablation;

/// The host's ceiling for a request's strength (`abi.Ablation.strengths`).
const max_strength: f32 = 30;

pub const Error = error{ AblationTable, AblationSites, AblationKey, AblationVariant };

/// A slot's table on its state, `[rows, dim]` f32 each.
pub const Arm = struct {
    write: A,
    read: A,
    rows: usize,
    strength: f32,
    key: u64,
    shared: bool,

    pub fn deinit(a: Arm) void {
        _ = mlx.mlx_array_free(a.write);
        _ = mlx.mlx_array_free(a.read);
    }

    /// A snapshot's own handles, or those of a state restored from one.
    pub fn retain(a: Arm) !Arm {
        var out = a;
        out.write = mlx.mlx_array_new();
        out.read = mlx.mlx_array_new();
        errdefer out.deinit();
        try mlx.check(mlx.mlx_array_set(&out.write, a.write));
        try mlx.check(mlx.mlx_array_set(&out.read, a.read));
        return out;
    }
};

/// Slot `k`'s ablation as a forward hands it.
const Ask = struct { table: A, reads: A, k: usize, rows: usize, strength: f32, key: u64, shared: bool };

fn asked(f: *const abi.Forward, k: usize) Error!?Ask {
    const a = f.ablation orelse return null;
    if (comptime !supported) return error.AblationTable else {
        if (a.size < @offsetOf(abi.Ablation, "sites") + @sizeOf(@TypeOf(a.sites))) return error.AblationTable;
        const n = f.slots.len;
        if (k >= n or a.strengths.len != n or a.keys.len != n) return error.AblationTable;
        const strength = a.strengths.slice()[k];
        if (strength == 0) return null;
        if (!(strength > 0 and strength <= max_strength)) return error.AblationTable;
        // One table row for every write, or a write this plugin does not ablate, must not pass for the profile.
        if (a.rows.len != n or a.sites.len != n or a.rows.slice()[k] == 0) return error.AblationSites;
        if (a.sites.slice()[k] != abi.ablation_site_attn) return error.AblationSites;
        if (a.keys.slice()[k] == 0) return error.AblationKey;
        return .{ .table = .{ .ctx = a.directions.ctx }, .reads = .{ .ctx = a.reads.ctx }, .k = k, .rows = a.rows.slice()[k], .strength = strength, .key = a.keys.slice()[k], .shared = joins(a, k) };
    }
}

/// Whether slot `k` shares the plain requests' cache; a host without the field isolates every ablation.
fn joins(a: *const abi.Ablation, k: usize) bool {
    if (comptime !@hasField(abi.Ablation, "shared")) return false else {
        if (a.size < @offsetOf(abi.Ablation, "shared") + @sizeOf(@TypeOf(a.shared))) return false;
        return k < a.shared.len and a.shared.slice()[k] != 0;
    }
}

/// What the rows computed under `a` count as: its key, or 0 where they count as plain.
fn variant(a: anytype) u64 {
    const x = a orelse return 0;
    return if (x.shared) 0 else x.key;
}

/// Every slot's ablation in `f` checked against the model, before any state moves or either rank enters a collective.
pub fn check(f: *const abi.Forward, dim: usize, layers: usize) Error!void {
    for (0..f.slots.len) |k| {
        const a = try asked(f, k) orelse continue;
        if (a.rows > layers + 1) return error.AblationTable;
        for ([_]A{ a.table, a.reads }) |t| {
            if (t.ctx == null or mlx.mlx_array_dtype(t) != .float32) return error.AblationTable;
            const sh = mlx.getShape(t);
            if (sh.len != 3 or sh[0] != @as(c_int, @intCast(f.slots.len)) or sh[1] < @as(c_int, @intCast(a.rows)) or sh[2] != @as(c_int, @intCast(dim)))
                return error.AblationTable;
        }
    }
}

/// Whether slot `k` of `f` may run on `st`: rows go on as the variant they were computed as, never as another.
pub fn continues(st: *const dsv41.State, f: *const abi.Forward, k: usize) bool {
    const want = asked(f, k) catch return false;
    return st.n == 0 or variant(st.ablation) == variant(want);
}

/// Arms slot `k`'s ablation on its state, which holds no rows or continues them (`continues`).
pub fn arm(m: *const dsv41.Dsv41Model, st: *dsv41.State, f: *const abi.Forward, k: usize) !void {
    if (!continues(st, f, k)) return error.AblationVariant;
    const want = try asked(f, k);
    if (st.ablation) |a| {
        if (want) |w| if (w.key == a.key and w.shared == a.shared) return;
        a.deinit();
    }
    st.ablation = null;
    const w = want orelse return;
    var sc = Scope.init(st.gpa, m.s);
    defer sc.deinit();
    const write = try tableRows(&sc, w.table, w.k, w.rows);
    const read = try tableRows(&sc, w.reads, w.k, w.rows);
    st.ablation = .{ .write = sc.out(write), .read = sc.out(read), .rows = w.rows, .strength = w.strength, .key = w.key, .shared = w.shared };
}

fn tableRows(sc: *Scope, t: A, k: usize, rows: usize) !A {
    const one = try sc.slice(try sc.slice(t, 0, k, k + 1), 1, 0, rows);
    return sc.reshape(one, &.{ @intCast(rows), mlx.getShape(t)[2] });
}

/// The ablations of the pass being built (`Dsv41Model.ablation`), one part a profile; empty for a plain pass.
pub const Pass = struct {
    parts: []Part = &.{},

    /// The state's own handles, and the strength of every row of the pass `[rows, 1]` f32 (one value for all: `[1]`).
    const Part = struct { arm: *const Arm, strength: A };

    /// Every row runs on `st`, whatever number of them a chunk holds.
    pub fn one(gpa: std.mem.Allocator, st: *const dsv41.State) !Pass {
        const a = if (st.ablation) |*a| a else return .{};
        const parts = try gpa.alloc(Part, 1);
        parts[0] = .{ .arm = a, .strength = mlx.mlx_array_new_float(a.strength) };
        return .{ .parts = parts };
    }

    /// Row `k` runs on `states[k]`. A plain request's rows take strength 0, which leaves their words as they are.
    pub fn rows(gpa: std.mem.Allocator, states: []const *dsv41.State) !Pass {
        var parts: std.ArrayList(Part) = .empty;
        errdefer {
            for (parts.items) |x| _ = mlx.mlx_array_free(x.strength);
            parts.deinit(gpa);
        }
        for (states, 0..) |st, k| {
            const a = if (st.ablation) |*a| a else continue;
            for (parts.items) |p| {
                if (p.arm.key == a.key) break;
            } else {
                const s = try gpa.alloc(f32, states.len);
                defer gpa.free(s);
                @memset(s[0..k], 0);
                for (s[k..], states[k..]) |*v, other| v.* = if (other.ablation) |o| if (o.key == a.key) o.strength else 0 else 0;
                try parts.append(gpa, .{ .arm = a, .strength = mlx.mlx_array_new_data(s.ptr, &.{ @intCast(states.len), 1 }, 2, .float32) });
            }
        }
        return .{ .parts = try parts.toOwnedSlice(gpa) };
    }

    /// The pass is built: the next one starts plain.
    pub fn close(p: *Pass, gpa: std.mem.Allocator) void {
        for (p.parts) |x| _ = mlx.mlx_array_free(x.strength);
        gpa.free(p.parts);
        p.* = .{};
    }
};

/// Layer `li`'s summed attention output `y` `[rows, dim]` under the pass's ablations, in f32 and back in `y`'s dtype.
pub fn attn(sc: *Scope, m: *const dsv41.Dsv41Model, li: usize, y: A) !A {
    var out = y;
    for (m.ablation.parts) |p| {
        if (li + 1 >= p.arm.rows) continue;
        const read = try sc.transpose(try sc.slice(p.arm.read, 0, li + 1, li + 2), &.{ 1, 0 });
        const wide = try sc.astype(out, .float32);
        const share = try sc.mul(try sc.matmul(wide, read), p.strength);
        const less = try sc.sub(wide, try sc.mul(share, try sc.slice(p.arm.write, 0, li + 1, li + 2)));
        out = try sc.astype(less, mlx.mlx_array_dtype(y));
    }
    return out;
}

// ── tests ──

const testing = std.testing;

/// One host forward over `n` slots of a two-wide model, each with a two-layer attention profile of its own strength.
const Case = struct {
    const dim = 2;
    const depth = 3;
    strengths: [2]f32 = .{ 1, 0.5 },
    keys: [2]u64 = .{ 7, 9 },
    rows: [2]u32 = @splat(depth),
    sites: [2]u8 = @splat(abi.ablation_site_attn),
    joined: [2]u8 = @splat(0),
    slots: [2]u32 = .{ 1, 2 },
    abl: abi.Ablation = .{},

    fn forward(c: *Case, sc: *Scope, n: usize) !abi.Forward {
        // Row l + 1: write 2 along the first axis for layer 0, 1 along the second for layer 1; read along both.
        const write: [2][6]f32 = @splat(.{ 0, 0, 2, 0, 0, 1 });
        const read: [2][6]f32 = @splat(.{ 0, 0, 0.6, 0.8, 0.8, 0.6 });
        const sh = [_]c_int{ @intCast(n), depth, dim };
        const w = try sc.keep(mlx.mlx_array_new_data(&write, &sh, 3, .float32));
        const r = try sc.keep(mlx.mlx_array_new_data(&read, &sh, 3, .float32));
        c.abl = .{
            .directions = .{ .ctx = w.ctx },
            .reads = .{ .ctx = r.ctx },
            .strengths = .of(c.strengths[0..n]),
            .keys = .of(c.keys[0..n]),
            .rows = .of(c.rows[0..n]),
            .sites = .of(c.sites[0..n]),
            .shared = .of(c.joined[0..n]),
        };
        return .{ .mode = .decode, .rows = 1, .tokens = .{}, .slots = .of(c.slots[0..n]), .ablation = &c.abl };
    }
};

fn dense(sc: *Scope, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_contiguous(&o, x, false, sc.s), &o);
}

fn bare(s: mlx.mlx_stream) dsv41.Dsv41Model {
    var m: dsv41.Dsv41Model = undefined;
    m.s = s;
    m.ablation = .{};
    return m;
}

test "dsv41_tp ablation: a table the plugin does not run is refused by name, before any state" {
    if (comptime !supported) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    var c: Case = .{};
    var f = try c.forward(&sc, 2);
    try check(&f, Case.dim, 2);
    try testing.expectError(error.AblationTable, check(&f, Case.dim, 1));
    try testing.expectError(error.AblationTable, check(&f, Case.dim + 1, 2));
    const Bad = struct { field: enum { strength, sites, rows, key }, want: Error };
    for ([_]Bad{ .{ .field = .strength, .want = error.AblationTable }, .{ .field = .sites, .want = error.AblationSites }, .{ .field = .rows, .want = error.AblationSites }, .{ .field = .key, .want = error.AblationKey } }) |bad| {
        var d: Case = .{};
        switch (bad.field) {
            .strength => d.strengths[1] = 31,
            .sites => d.sites[1] = 0,
            .rows => d.rows[1] = 0,
            .key => d.keys[1] = 0,
        }
        f = try d.forward(&sc, 2);
        try testing.expectError(bad.want, check(&f, Case.dim, 2));
        // A plain slot's entries are not read.
        d.strengths[1] = 0;
        f = try d.forward(&sc, 2);
        try check(&f, Case.dim, 2);
    }
}

test "dsv41_tp ablation: rows go on under the ablation they were computed under, and a shared one's count as plain" {
    if (comptime !supported) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const m = bare(s);
    const plain: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .{}, .slots = .of(&.{1}) };
    var c: Case = .{};
    const alone = try c.forward(&sc, 1);
    var j: Case = .{ .joined = @splat(1) };
    const joined = try j.forward(&sc, 1);
    var st: dsv41.State = .{ .gpa = testing.allocator, .layers = try testing.allocator.alloc(@typeInfo(@FieldType(dsv41.State, "layers")).pointer.child, 0) };
    defer st.deinit();
    // Without rows any request may take the state; the last one's ablation holds.
    for ([_]*const abi.Forward{ &alone, &plain, &joined, &alone }) |f| try arm(&m, &st, f, 0);
    try testing.expectEqual(@as(u64, 7), st.ablation.?.key);
    st.n = 5;
    try arm(&m, &st, &alone, 0);
    try testing.expectError(error.AblationVariant, arm(&m, &st, &plain, 0));
    try testing.expectError(error.AblationVariant, arm(&m, &st, &joined, 0));
    try testing.expect(st.ablation.?.key == 7 and !st.ablation.?.shared);
    st.n = 0;
    try arm(&m, &st, &plain, 0);
    st.n = 5;
    try testing.expectError(error.AblationVariant, arm(&m, &st, &alone, 0));
    try arm(&m, &st, &joined, 0);
    try testing.expect(st.ablation.?.shared);
    try arm(&m, &st, &plain, 0);
    try testing.expect(st.ablation == null);
}

test "dsv41_tp ablation: a layer's output loses its share along the read row, each row at its own request's strength" {
    if (comptime !supported) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    var m = bare(s);
    var c: Case = .{};
    const f = try c.forward(&sc, 2);
    var states: [3]dsv41.State = undefined;
    for (&states, 0..) |*st, k| {
        st.* = .{ .gpa = testing.allocator, .layers = try testing.allocator.alloc(@typeInfo(@FieldType(dsv41.State, "layers")).pointer.child, 0) };
        if (k < 2) try arm(&m, st, &f, k);
    }
    defer for (&states) |*st| st.deinit();
    const y = [_]f32{ 1, 2, 1, 2, 1, 2, 3, -1 };
    const ya = try sc.keep(mlx.mlx_array_new_data(&y, &.{ 4, 2 }, 2, .float32));
    // Rows of the strength-1 request, of the half-strength one (twice) and of a plain one.
    m.ablation = try .rows(testing.allocator, &.{ &states[0], &states[1], &states[1], &states[2] });
    try testing.expectEqual(@as(usize, 2), m.ablation.parts.len);
    const first = try dense(&sc, try attn(&sc, &m, 0, ya));
    const second = try dense(&sc, try attn(&sc, &m, 1, ya));
    const past = try attn(&sc, &m, 2, ya);
    m.ablation.close(testing.allocator);
    try testing.expectEqual(@as(usize, 0), m.ablation.parts.len);
    try dsv41.evalAll(&.{ first, second, past });
    // Layer 0 reads 0.6 + 1.6 = 2.2 and writes 2 along the first axis; layer 1 reads 0.8 + 1.2 = 2 along the second.
    const want = [2][8]f32{ .{ 1 - 4.4, 2, 1 - 2.2, 2, 1 - 2.2, 2, 3, -1 }, .{ 1, 0, 1, 1, 1, 1, 3, -1 } };
    for (want, [_]A{ first, second }) |w, got| for (w, mlx.mlx_array_data_float32(got).?[0..8]) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
    try testing.expectEqual(ya.ctx, past.ctx);
    // One request's pass is its rows' pass, and a half-precision output stays one.
    m.ablation = try .one(testing.allocator, &states[1]);
    defer m.ablation.close(testing.allocator);
    const solo = try dense(&sc, try attn(&sc, &m, 0, ya));
    const half = try attn(&sc, &m, 0, try sc.astype(ya, .bfloat16));
    try dsv41.evalAll(&.{solo});
    try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(first).?[2..6], mlx.mlx_array_data_float32(solo).?[0..4]);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(half));
}
