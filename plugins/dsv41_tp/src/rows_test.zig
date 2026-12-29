//! The launches of 2 to 6 rows (narrow.zig), each against the separate launches of its rows, a row at a time, at the release's widths: the same raw words,
//! or, where they round apart from today's, no further from float64. Each with planted faults that must show. On a Mac's GPU only.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const batch = @import("deepseek_v41/batch.zig");
const narrow = @import("deepseek_v41/narrow.zig");
const inside = @import("deepseek_v41/inside.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const lone = @import("lone_test.zig");
const batch_test = @import("batch_test.zig");
const Rig = batch_test.Rig;
const digest = @import("draft_test.zig").digest;
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const gpa = std.heap.c_allocator;
const d = 5120;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn cut(sc: *Scope, sp: *const dsv41.Split, i: usize) !dsv41.Split {
    return .{ .pre = try sc.slice(sp.pre, 0, i, i + 1), .post = try sc.slice(sp.post, 0, i, i + 1), .comb = try sc.slice(sp.comb, 0, i, i + 1) };
}

/// The rows' launches joined.
fn joined(sc: *Scope, comptime n: usize, rows: []const [n]A) ![n]A {
    var out: [n]A = undefined;
    for (&out, 0..) |*o, j| {
        var xs: [narrow.most]A = undefined;
        for (rows, xs[0..rows.len]) |r, *x| x.* = r[j];
        o.* = try sc.concat(xs[0..rows.len], 0);
    }
    return out;
}

/// Stream, router and picks of 2 to 6 rows in one launch, against each row's own (`FFN_PRE_LONE_SOURCE`) and the text of all shapes. Every other round has
/// no gate, so the biases alone order the experts, with many equal keys. Planted: a row that reads its neighbour's logits, part of the experts'
/// sum or picks' place, and one that arrives at another row's counter.
pub fn router(comptime P: type, comptime pack: anytype) !void {
    inside.waits_off = true;
    defer inside.waits_off = false;
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(false);
    const right = b.m.dec.ffn_pre_rows;
    const S = dsv41.FFN_PRE_ROWS_SOURCE;
    const faults = .{
        .{ "logits + size_t(l) * E + e, metal", "logits + size_t(l > 0 ? l - 1 : l) * E + e, metal" },
        .{ "float(y[size_t(l) * D + d])", "float(y[size_t(l > 0 ? l - 1 : l) * D + d])" },
        .{ "    idx[l * TOPK + e] = pick;", "    idx[l * TOPK + e] = l == 1 ? pick ^ 1u : pick;" },
        .{ "cp[j] = cpre[l * HC + j]", "cp[j] = cpre[j]" },
    };
    var wrong: [faults.len]mlx.mlx_fast_metal_kernel = undefined;
    inline for (faults, &wrong) |f, *k| k.* = try dsv41.buildKernel("dsv41tp_dec_ffn_pre_rows_fault", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, comptime dsv41.patched(S, f[0], f[1]), "");
    defer for (wrong) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    var seen: [faults.len]usize = @splat(0);
    var launches: usize = 0;
    for (0..4) |round| for (narrow.least..narrow.most + 1) |n| {
        errdefer std.debug.print("rows: the router of {d} rows, round {d}\n", .{ n, round });
        var sc = b.scope();
        defer sc.deinit();
        var f = try lone.front(&b, &sc, 384);
        f.x = try b.bf(&sc, &.{ ci(n), 4, d });
        f.y = try b.bf(&sc, &.{ ci(n), d });
        f.sa = try dsv41.hcSplitWide(&sc, &b.m, try b.f32s(&sc, &.{ ci(n), 24 }), try dsv41.hcEps(&sc, &b.m));
        if (round % 2 == 1) {
            f.ly.gate_w = try sc.zeros(&.{ 384, d }, .bfloat16);
            var bias: [384]f32 = undefined;
            for (&bias) |*v| v.* = @as(f32, @floatFromInt(b.rnd.random().uintLessThan(u32, 9))) / 4;
            f.ly.gate_bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, 384 }, 2, .float32));
        }
        var each: [narrow.most][7]A = undefined;
        for (each[0..n], 0..) |*o, i| {
            sc.lone = true;
            defer sc.lone = false;
            const sp = try cut(&sc, &f.sa, i);
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, try sc.slice(f.x, 0, i, i + 1), try sc.slice(f.y, 0, i, i + 1), &sp, o));
        }
        const want = try joined(&sc, 7, each[0..n]);
        var got: [7]A = undefined;
        for ([_]mlx.mlx_fast_metal_kernel{ b.m.dec.ffn_pre, right }) |k| {
            b.m.dec.ffn_pre_rows = k;
            defer b.m.dec.ffn_pre_rows = right;
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
            try lone.expectSame(&want, &got);
        }
        // Launches side by side count on words of their own.
        var many: [12][7]A = undefined;
        for (&many) |*o| try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, o));
        try dsv41.evalAll(@as(*[12 * 7]A, @ptrCast(&many)));
        for (&many) |*o| try lone.expectSame(&want, o);
        launches += 1;
        for (wrong, &seen) |k, *s| {
            b.m.dec.ffn_pre_rows = k;
            defer b.m.dec.ffn_pre_rows = right;
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
            s.* += @intFromBool(try lone.differs(&want, &got) != null);
        }
    };
    std.debug.print("rows: the router's faults seen in {any} of {d} launches\n", .{ seen, launches });
    for (seen) |s| try testing.expect(s > 0);
}

fn queries(sc: *Scope, m: *const dsv41.Dsv41Model, l: *const dsv41.Layer, x: [4]A) ![6]A {
    const w = try dkern.wq_b.run(sc, m, m.dec.wq_b, l, x[0], x[1], x[2], x[3]) orelse return error.Declined;
    return .{ w.q, w.q_idx orelse w.q, w.kv_row, w.sa.pre, w.sa.post, w.sa.comb };
}

/// wq_b of 2 to 6 rows with the setting on, which deals the first of them to twice the threadgroups, on a layer without and one with an indexer, against its rows alone. The rows stand at places of
/// their own, as several users' do. A weight with a turned sign and rows at other places must show.
pub fn query(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(false);
    const m = &b.m;
    m.cfg.num_attention_heads = 32;
    for (narrow.least..narrow.most + 1) |n| for (m.layers[0..2]) |*from| {
        errdefer std.debug.print("rows: wq_b of {d} rows\n", .{n});
        var sc = b.scope();
        defer sc.deinit();
        var ly = from.*;
        ly.wq_b = try b.fp8(&sc, &.{16384}, 1280);
        var at: [2][narrow.most]i32 = undefined;
        for (0..n) |i| {
            at[0][i] = @intCast(4000 + 977 * (i / 2) + i % 2);
            at[1][i] = @intCast(4000 + i);
        }
        var in = [_]A{ try b.bf(&sc, &.{ ci(n), 1280 }), try b.bf(&sc, &.{ ci(n), 512 }), try b.f32s(&sc, &.{ ci(n), 24 }), try sc.ints(at[0][0..n], &.{ci(n)}) };
        var each: [narrow.most][6]A = undefined;
        narrow.set(false);
        for (each[0..n], 0..) |*o, i| {
            var row: [4]A = undefined;
            for (in, &row) |x, *y| y.* = try sc.slice(x, 0, i, i + 1);
            sc.lone = true;
            defer sc.lone = false;
            o.* = try queries(&sc, m, &ly, row);
        }
        const want = try joined(&sc, 6, each[0..n]);
        try lone.expectSame(&want, &try queries(&sc, m, &ly, in));
        narrow.set(true);
        try lone.expectSame(&want, &try queries(&sc, m, &ly, in));
        if (n > 2) {
            in[3] = try sc.ints(at[1][0..n], &.{ci(n)});
            try lone.expectOther(&want, &try queries(&sc, m, &ly, in));
            in[3] = try sc.ints(at[0][0..n], &.{ci(n)});
        }
        ly.wq_b.w = try lone.flipped(&sc, ly.wq_b.w);
        try lone.expectOther(&want, &try queries(&sc, m, &ly, in));
    };
}

/// `l`'s product with the bf16 rows `x` in float64 on the CPU.
fn exact(sc: *Scope, l: *const dsv41.Lin, x: A) ![]f64 {
    const w = try l.dense(sc, .float32);
    const xf = try sc.astype(x, .float32);
    try dsv41.evalAll(&.{ w, xf });
    const n: usize = @intCast(mlx.getShape(w)[0]);
    const k: usize = @intCast(mlx.getShape(w)[1]);
    const rows: usize = @intCast(mlx.getShape(x)[0]);
    const wv = mlx.mlx_array_data_float32(w).?;
    const xv = mlx.mlx_array_data_float32(xf).?;
    const y = try gpa.alloc(f64, rows * n);
    for (0..rows) |r| for (0..n) |o| {
        var s: f64 = 0;
        for (wv[o * k ..][0..k], xv[r * k ..][0..k]) |a, c| s += @as(f64, a) * c;
        y[r * n + o] = s;
    };
    return y;
}

/// The root of the mean square of `y`'s distance from `want`, over `want`'s own.
fn apart(sc: *Scope, want: []const f64, y: A) !f64 {
    const f = try sc.astype(y, .float32);
    try dsv41.evalAll(&.{f});
    try testing.expectEqual(want.len, mlx.mlx_array_size(f));
    var e: f64 = 0;
    var all: f64 = 0;
    for (want, mlx.mlx_array_data_float32(f).?[0..want.len]) |a, c| {
        e += (a - c) * (a - c);
        all += a * a;
    }
    return @sqrt(e / all);
}

/// wo_b of 2 to 6 rows on vectors: the words of the kit's one-row kernel, a row at a time, and no further from float64 than what serves those rows
/// today. Two halves of an input block traded, and a row in place of another, must show.
pub fn output(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(false);
    const k = dkern.wo_b_rows;
    const faults = .{ .{ "xs[i / 4][i % 4]", "xs[1 - i / 4][i % 4]" }, .{ "(size_t)m * K + k);", "(size_t)(m > 0 ? m - 1 : m) * K + k);" } };
    var wrong: [faults.len]mlx.mlx_fast_metal_kernel = undefined;
    inline for (faults, &wrong) |f, *w| w.* = try dsv41.buildKernel("dsv41tp_dec_wo_b_rows_fault", &k.INS, &.{"y"}, comptime dsv41.patched(k.SOURCE, f[0], f[1]), kit.blocks.qmm.mxfp8_qmv.HEADER);
    defer for (wrong) |w| {
        _ = mlx.mlx_fast_metal_kernel_free(w);
    };
    for (narrow.least..narrow.most + 1) |n| {
        errdefer std.debug.print("rows: wo_b of {d} rows\n", .{n});
        var sc = b.scope();
        defer sc.deinit();
        const l = try b.fp8(&sc, &.{d}, 4096);
        const x = try b.bf(&sc, &.{ ci(n), 4096 });
        var each: [narrow.most][1]A = undefined;
        for (each[0..n], 0..) |*o, i| o[0] = try sc.keep(try kit.blocks.qmm.mxfp8_qmv.linear(try sc.slice(x, 0, i, i + 1), l.w, l.s, sc.s) orelse return error.Declined);
        const want = try joined(&sc, 1, each[0..n]);
        const got = try k.apply(&sc, b.m.dec.wo_b_rows, &l, x) orelse return error.Declined;
        try lone.expectSame(&want, &.{got});
        for (wrong) |w| try lone.expectOther(&want, &.{(try k.apply(&sc, w, &l, x)).?});
        const truth = try exact(&sc, &l, x);
        defer gpa.free(truth);
        const ours = try apart(&sc, truth, got);
        const today = try apart(&sc, truth, if (n < 4) try batch.rowWords(&sc, &b.m, &l, x) else try l.apply(&sc, x));
        std.debug.print("rows: wo_b of {d} rows, error against float64 {e:.3}, today's {e:.3}\n", .{ n, ours, today });
        try testing.expect(ours <= 1.1 * today);
    }
    var sc = b.scope();
    defer sc.deinit();
    const l = try b.fp8(&sc, &.{d}, 4096);
    for ([_]c_int{ 1, 9 }) |n| try testing.expectEqual(null, try k.apply(&sc, b.m.dec.wo_b_rows, &l, try b.bf(&sc, &.{ n, 4096 })));
    const odd = try b.fp8(&sc, &.{d + 4}, 4096);
    try testing.expectEqual(null, try k.apply(&sc, b.m.dec.wo_b_rows, &odd, try b.bf(&sc, &.{ 2, 4096 })));
}

/// The fused input and query launches over rows of several users: each row the words of its lone step's, whichever rows are beside it, on a layer of
/// each kind.
pub fn users(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(false);
    const m = b.rig.m.mdl;
    const hc: c_int = @intCast(m.cfg.dsv4_hc_mult);
    for (m.layers[0..m.n_layers]) |*ly| for (narrow.least..narrow.most + 1) |n| {
        errdefer std.debug.print("rows: {d} users' projections\n", .{n});
        var sc = b.scope();
        defer sc.deinit();
        const x = try b.bf(&sc, &.{ ci(n), hc, @intCast(m.cfg.hidden_size) });
        const pre = try b.f32s(&sc, &.{ ci(n), hc });
        var at: [narrow.most]usize = undefined;
        for (at[0..n], 0..) |*p, i| p.* = 3 + 97 * i;
        narrow.set(true);
        const got = try projections(&sc, m, ly, at[0..n], x, pre);
        narrow.set(false);
        var each: [narrow.most][8]A = undefined;
        for (each[0..n], 0..) |*o, i| o.* = try projections(&sc, m, ly, at[i..][0..1], try sc.slice(x, 0, i, i + 1), try sc.slice(pre, 0, i, i + 1));
        const want = try joined(&sc, 8, each[0..n]);
        try lone.expectSame(&want, &got);
        // Planted: the last two users' places traded.
        std.mem.swap(usize, &at[n - 1], &at[n - 2]);
        try lone.expectOther(&want, &try projections(&sc, m, ly, at[0..n], x, pre));
    };
}

fn projections(sc: *Scope, m: *dsv41.Dsv41Model, ly: *const dsv41.Layer, at: []const usize, x: A, pre: A) ![8]A {
    var sa: dsv41.Split = undefined;
    var parts: [4]dsv41.FusedRows = undefined;
    const got = try batch.fusedProjections(sc, m, ly, at, null, x, pre, &sa, &parts) orelse return error.Declined;
    var out: [8]A = undefined;
    inline for (.{ "q", "kv", "comp", "iw", "iq" }, 0..) |f, j| {
        var xs: [4]A = undefined;
        for (got, xs[0..got.len]) |p, *y| {
            const v = @field(p, f);
            y.* = if (@TypeOf(v) == A) v else v orelse p.kv;
        }
        out[j] = try sc.concat(xs[0..got.len], 0);
    }
    out[5..8].* = .{ sa.pre, sa.post, sa.comb };
    return out;
}

/// The kernels of the launches, each with a fault: rows behind the first that read its mix, in the projections and in the router, and halves of an
/// input block traded.
pub const Faulty = struct {
    pub const Which = enum { projections, router, output };
    projections: mlx.mlx_fast_metal_kernel,
    router: mlx.mlx_fast_metal_kernel,
    output: mlx.mlx_fast_metal_kernel,

    pub fn build() !Faulty {
        return .{
            .projections = try dsv41.buildKernel("dsv41tp_dec_wq_b_model_fault", &dkern.wq_b.INS, &dkern.wq_b.OUTS, comptime dsv41.patched(dkern.wq_b.SOURCE, "zr = z + l * MIX;", "zr = z;"), dkern.wq_b.HEADER),
            .router = try dsv41.buildKernel("dsv41tp_dec_ffn_pre_model_fault", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, comptime dsv41.patched(dsv41.FFN_PRE_SOURCE, "cp[j] = cpre[l * HC + j]", "cp[j] = cpre[j]"), ""),
            .output = try dsv41.buildKernel("dsv41tp_dec_wo_b_rows_model_fault", &dkern.wo_b_rows.INS, &.{"y"}, comptime dsv41.patched(dkern.wo_b_rows.SOURCE, "xs[i / 4][i % 4]", "xs[1 - i / 4][i % 4]"), kit.blocks.qmm.mxfp8_qmv.HEADER),
        };
    }

    pub fn deinit(f: Faulty) void {
        for ([_]mlx.mlx_fast_metal_kernel{ f.projections, f.router, f.output }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    pub fn plant(f: Faulty, dec: *dsv41.Dec, which: Which) void {
        switch (which) {
            .projections => dec.wq_b = f.projections,
            .router => {
                dec.ffn_pre = f.router;
                dec.ffn_pre_rows = f.router;
            },
            .output => dec.wo_b_rows = f.output,
        }
    }

    /// `run` with each fault in place shows it exactly where its launch serves `rows` rows of `slots` requests: so the launch ran there, and
    /// nowhere else. The fixture's widths take the text of all shapes, a lone row too, so no lone step may run inside `run`.
    fn check(f: Faulty, mdl: *dsv41.Dsv41Model, rows: usize, slots: usize, want: u64, context: anytype) !void {
        const right = mdl.dec;
        defer mdl.dec = right;
        // One user's rounds had the fused projections before, at every count.
        for (std.enums.values(Which), [_]bool{ slots == 1 or narrow.users(rows, slots), narrow.router(rows, slots), narrow.output(rows, slots) }) |which, runs| {
            errdefer std.debug.print("rows: a fault in the {t} of {d} rows of {d}\n", .{ which, rows, slots });
            mdl.dec = right;
            f.plant(&mdl.dec, which);
            try testing.expectEqual(runs, want != try context.run());
        }
    }
};

fn hashed(rows: []const f32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(rows));
}

/// The most rows of a verify.
const widest = dsv41.RING_SLACK;

/// One user's verify of 2 to 8 rows through the whole model. Where wo_b keeps its kernel, logits and state are what they are with the setting
/// off; the kept row's are the same whatever drafts come behind it. A fault in either kernel shows at the row counts it serves and at no other.
pub fn verifies(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    defer narrow.set(false);
    const faulty: Faulty = try .build();
    defer faulty.deinit();
    narrow.set(true);
    try dsv41.warmRows(rig.m.mdl);
    // Prompts with and without compressed rows, of both parities.
    for ([_]usize{ 0, 3, 13, 14 }) |k| for (narrow.least..widest + 1) |n| {
        errdefer std.debug.print("rows: a verify of {d} rows behind prompt {d}\n", .{ n, k });
        narrow.set(false);
        const before = try Verify(P).of(&rig, k, n, n);
        narrow.set(true);
        const one = try Verify(P).of(&rig, k, n, n);
        const two = try Verify(P).of(&rig, k, n, 1);
        if (!narrow.output(n, 1)) {
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(before.logits), std.mem.sliceAsBytes(one.logits));
            try testing.expectEqual(before.state, one.state);
        }
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one.logits[0..rig.vocab]), std.mem.sliceAsBytes(two.logits[0..rig.vocab]));
        try testing.expectEqual(one.first, two.first);
        const Again = struct {
            rig: *Rig(P),
            k: usize,
            n: usize,
            fn run(c: @This()) !u64 {
                return hashed((try Verify(P).of(c.rig, c.k, c.n, c.n)).logits);
            }
        };
        try faulty.check(rig.m.mdl, n, 1, hashed(one.logits), Again{ .rig = &rig, .k = k, .n = n });
    };
}

/// A verify of `n` rows behind prompt `k`, its drafts other ones from row `same` on: every row's logits, the state with all rows kept, and with the
/// first alone.
fn Verify(comptime P: type) type {
    return struct {
        logits: []const f32,
        state: u64,
        first: u64,

        fn of(rig: *Rig(P), k: usize, n: usize, same: usize) !@This() {
            var states: [2]u64 = undefined;
            var logits: []const f32 = undefined;
            for (&states, [_]usize{ n - 1, 0 }) |*state, kept| {
                // The prompt's last row is a step of one row, which no fault may touch.
                const dec = rig.m.mdl.dec;
                rig.m.mdl.dec = rig.right;
                _ = try rig.prompt(2, k);
                defer rig.release(2);
                rig.m.mdl.dec = dec;
                const pos: u32 = @intCast(rig.m.slots.get(2).?.n);
                var ids: [widest]u32 = undefined;
                for (ids[0..n], 0..) |*id, i| id.* = @intCast((k * 13 + i * 41 + 3 + @as(usize, if (i < same) 0 else 9)) % 256);
                const f: kit.abi.plugin.Forward = .{ .mode = .verify, .rows = 1, .tokens = .of(ids[0..1]), .slots = .of(&.{2}), .positions = .of((&pos)[0..1]), .accept_cap = @intCast(n - 1), .draft_ids = .of(ids[1..n]) };
                var out: kit.abi.plugin.ForwardOut = .{};
                try testing.expect(P.drafter.verify.?(rig.m, &f, &out).isOk());
                try testing.expectEqual(n, out.round.n);
                logits = try rig.rowsOf(out.logits, n);
                var end: kit.abi.plugin.ForwardOut = .{};
                try testing.expect(P.drafter.finish.?(rig.m, @intCast(kept), &end).isOk());
                state.* = try digest(rig.m.mdl, rig.m.slots.get(2).?);
            }
            return .{ .logits = logits, .state = states[0], .first = states[1] };
        }
    };
}

/// Plain steps of 2 to 9 users with the setting on: a request's rows are the same whatever requests are beside it, a fault in a launch shows where the
/// forms serve and nowhere else, and there every step is what it is with the setting off. Then requests that end, join and step alone between two
/// steps, on new slots and on ones used before.
pub fn steps(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 1, false);
    defer rig.close();
    defer narrow.set(false);
    const faulty: Faulty = try .build();
    defer faulty.deinit();
    try rig.runAlone();
    for (2..10) |n| {
        errdefer std.debug.print("rows: a plain step of {d} users\n", .{n});
        narrow.set(false);
        const before = try rig.places(n, 0, 0);
        narrow.set(true);
        const now = try rig.places(n, 0, 0);
        if (!narrow.users(n, n)) for (before, now) |a, c| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(c));
        try rig.company(n);
        const Again = struct {
            rig: *Rig(P),
            n: usize,
            fn run(c: @This()) !u64 {
                return hashed((try c.rig.placesOn(c.n, 0, 0, c.rig.m.mdl.dec))[0]);
            }
        };
        try faulty.check(rig.m.mdl, n, n, hashed(now[0]), Again{ .rig = &rig, .n = n });
    }
    rig.recording = true;
    try rig.churn(false);
    rig.replay = 0;
    try rig.churn(true);
    try testing.expectEqual(rig.recorded.items.len, rig.replay.?);
    rig.apart.print("rows");
}

/// Draft rounds of 2 to 4 users with the setting on, of 2 to 16 rows in all and of unlike rows a request: what a request gets is the same whatever
/// requests are beside it and whatever drafts come after, its state follows the drafts the host keeps, and both are what they are with it off.
pub fn rounds(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    defer narrow.set(false);
    narrow.set(true);
    try rig.runAlone();
    for (2..5) |n| {
        try batch_test.group(P, &rig, n);
        var runs: [2]batch_test.GroupRun = @splat(.{});
        for (&runs, [_]bool{ false, true }) |*r, on| {
            narrow.set(on);
            try r.run(P, &rig, n, 0, 0, batch_test.GroupRun.copied);
        }
        for (0..n) |i| try runs[0].expectSame(&runs[1], rig.vocab, i, batch_test.GroupRun.copied);
    }
    rig.apart.print("rows, draft rounds");
}
