//! A row's bytes depend on its own request, its place and the batch's shape, never on the requests around it. So the same
//! places are run with other requests around the kept ones, which also shows a repeat. A batch rounds apart from a lone
//! step: that distance is printed, not judged. This fixture supplies the other rank's part element by element.
//! pair_test.zig runs both ranks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const few_rows = @import("deepseek_v41/prompt/few_rows.zig");
const batch = @import("deepseek_v41/batch.zig");
const attn = @import("deepseek_v41/decode/attn.zig");
const wo_a = @import("deepseek_v41/decode/wo_a.zig");
const digest = @import("draft_test.zig").digest;
const testing = std.testing;

const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

/// Where a row of logits comes from, all zero-based.
pub const Row = struct {
    arm: []const u8,
    width: usize,
    step: usize,
    row: usize,

    /// The same bytes, or both picks and the largest difference.
    pub fn check(r: Row, want: []const f32, got: []const f32) !void {
        if (std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) return;
        var delta: f32 = 0;
        for (want, got) |a, b| delta = @max(delta, @abs(a - b));
        std.debug.print("{s}: width {d}, step {d}, row {d}: other bytes, picks {d} and {d}, up to {d} apart\n", .{
            r.arm, r.width, r.step, r.row, std.mem.findMax(f32, want), std.mem.findMax(f32, got), delta,
        });
        return error.OtherBytes;
    }
};

/// How far a wide step's rows lie from the lone steps'. A figure and no check: random weights carry one rounded product
/// into another expert or index pick, and nothing bounds what that moves.
pub const Apart = struct {
    rows: usize = 0,
    /// Rows with another winner, and the most nats one of those trails the lone winner by.
    moved: usize = 0,
    nats: f32 = 0,
    /// The largest difference of a row, as a share of the lone row's spread: about 1.4 for two unrelated rows.
    worst: f64 = 0,

    pub fn add(self: *Apart, lone: []const f32, got: []const f32) !void {
        const n: f64 = @floatFromInt(lone.len);
        var sum: f64 = 0;
        for (lone, got) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteLogit;
            sum += a;
        }
        var spread: f64 = 0;
        var diff: f64 = 0;
        for (lone, got) |a, b| {
            spread += (a - sum / n) * (a - sum / n);
            diff += @as(f64, a - b) * (a - b);
        }
        const trails = std.mem.max(f32, lone) - lone[std.mem.findMax(f32, got)];
        self.rows += 1;
        self.moved += @intFromBool(trails > 0);
        self.nats = @max(self.nats, trails);
        self.worst = @max(self.worst, @sqrt(diff / spread));
    }

    pub fn print(self: Apart, what: []const u8) void {
        std.debug.print("APART {s}: {d} of {d} rows pick another token than their lone step, by up to {d:.3} nats; worst difference {d:.4} of a row's spread\n", .{ what, self.moved, self.rows, self.nats, self.worst });
    }
};

test "dsv41_tp batch: the printed distance counts moved picks and scales by the lone row's spread" {
    var a: Apart = .{};
    try a.add(&.{ 1, 3, 1, 3 }, &.{ 1, 3, 1, 3 });
    try testing.expectEqual(Apart{ .rows = 1 }, a);
    try a.add(&.{ 1, 3, 1, 2 }, &.{ 1, 3, 1, 4 });
    try testing.expectEqual(1, a.moved);
    try testing.expectEqual(1, a.nats);
    try testing.expectApproxEqAbs(@sqrt(4.0 / 2.75), a.worst, 1e-9);
    try testing.expectError(error.NonFiniteLogit, a.add(&.{ 1, 2 }, &.{ 1, std.math.nan(f32) }));
}

/// The other rank holds half of what this one does in a sum, and the same rows in a gather.
const Peer = struct {
    /// Sums run since the last look.
    var sums: usize = 0;

    fn ops(rank: u32) abi.DistOps {
        return .{ .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        sums += 1;
        const a: A = .{ .ctx = x.ctx };
        const half = mlx.mlx_array_new_float(0.5);
        defer _ = mlx.mlx_array_free(half);
        var other = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(other);
        var o = mlx.mlx_array_new();
        if (mlx.mlx_multiply(&other, a, half, mlx.gpuStream()) != 0 or mlx.mlx_astype(&other, other, mlx.mlx_array_dtype(a), mlx.gpuStream()) != 0 or
            mlx.mlx_add(&o, a, other, mlx.gpuStream()) != 0) return .refuse(.failed, "sum");
        out.* = .{ .ctx = o.ctx };
        return .ok;
    }

    fn gather(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const a: A = .{ .ctx = x.ctx };
        const both = mlx.mlx_vector_array_new_data(&[_]A{ a, a }, 2);
        defer _ = mlx.mlx_vector_array_free(both);
        var o = mlx.mlx_array_new();
        if (mlx.mlx_concatenate_axis(&o, both, 0, mlx.gpuStream()) != 0) return .refuse(.failed, "gather");
        out.* = .{ .ctx = o.ctx };
        return .ok;
    }
};

/// The requests' prompt lengths: both parities of the ratio-2 pool, under and past the window, one past the widest
/// decode-width call (its prompt takes the wide path).
const lens = [16]usize{ 1, 2, 16, 40, 7, 9, 3, 12, 5, 8, 15, 4, 13, 6, 11, 10 };
/// Steps every request is followed for past its prompt.
const steps = 8;

fn promptToken(k: usize, i: usize) u32 {
    return @intCast((k * 31 + i * 17 + 5) % 256);
}

fn stepToken(k: usize, t: usize) u32 {
    return @intCast((k * 13 + t * 41 + 3) % 256);
}

pub fn Rig(comptime P: type) type {
    return struct {
        const Self = @This();
        arena: std.heap.ArenaAllocator,
        td: testing.TmpDir,
        parsed: abi.Parsed = .{},
        m: *P.Model,
        /// The kernels the load built.
        right: dsv41.Dec,
        vocab: usize,
        /// `alone[k][t]`: request k's logits on its own, after its prompt (t 0) and after its t-th step.
        alone: [lens.len][steps + 1][]const f32 = undefined,
        apart: Apart = .{},
        // All calls of a fixed schedule, including the singletons between batches.
        recorded: std.ArrayList([]const f32) = .empty,
        replay: ?usize = null,
        recording: bool = false,

        /// A pack loaded as rank `rank`, its drafter with `drafts` (whatever the kit's host runs).
        pub fn open(self: *Self, comptime pack: anytype, rank: u32, drafts: bool) !void {
            self.recorded = .empty;
            self.replay = null;
            self.recording = false;
            self.apart = .{};
            self.arena = .init(gpa);
            errdefer self.arena.deinit();
            const files: []const kit.sdk.fixture.File = try pack(self.arena.allocator(), 7);
            self.td = testing.tmpDir(.{});
            errdefer self.td.cleanup();
            for (files) |f| try self.td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
            var path: [std.fs.max_path_bytes]u8 = undefined;
            const dir = path[0..try self.td.dir.realPath(testing.io, &path)];
            const mem: kit.sdk.fixture.MemDir = .{ .files = files };
            const pd = mem.packDir();
            self.parsed = .{};
            try testing.expect(P.config.parse(&pd, .of(files[0].bytes), .{}, null, false, &self.parsed).isOk());
            errdefer P.config.freeParsed(&self.parsed);
            self.parsed.spec.native_stages = if (drafts) P.config.of(&self.parsed).dsparkStages() else 0;
            P.dist.* = Peer.ops(rank);
            const ctx: abi.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &self.parsed };
            self.m = try P.load(&ctx, mlx.gpuStream(), rank);
            self.right = self.m.mdl.dec;
            self.vocab = self.m.mdl.vocab;
        }

        pub fn close(self: *Self) void {
            P.unload(self.m);
            P.config.freeParsed(&self.parsed);
            self.td.cleanup();
            self.arena.deinit();
        }

        /// The host's forward: `ids` at `slots`' `positions`, `[slots, vocab]` f32 in the arena. A decode step sums twice a
        /// layer for up to 32 slots together, as it does for one.
        pub fn call(self: *Self, mode: abi.Mode, slots: []const u32, positions: []const u32, ids: []const u32) ![]const f32 {
            const f: abi.Forward = .{ .mode = mode, .rows = @intCast(if (mode == .batched_rows) 1 else ids.len), .tokens = .of(ids), .slots = .of(slots), .positions = .of(positions) };
            var out: abi.ForwardOut = .{};
            Peer.sums = 0;
            const v = P.table.forward(self.m, &f, &out);
            if (!v.isOk()) {
                std.debug.print("forward: {s}\n", .{v.why.slice()});
                return error.Forward;
            }
            if (mode != .prefill) try testing.expectEqual(2 * self.m.mdl.n_layers * (std.math.divCeil(usize, slots.len, self.m.mdl.batch.stepSlots()) catch unreachable), Peer.sums);
            return self.observe(try self.rowsOf(out.logits, slots.len));
        }

        /// `n` rows of logits, freed here and copied into the arena.
        pub fn rowsOf(self: *Self, logits: abi.Array, n: usize) ![]const f32 {
            const a: A = .{ .ctx = logits.ctx };
            defer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_array_eval(a));
            try testing.expectEqualSlices(c_int, &.{ @intCast(n), @intCast(self.vocab) }, mlx.getShape(a));
            return self.arena.allocator().dupe(f32, (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0 .. n * self.vocab]);
        }

        fn observe(self: *Self, logits: []const f32) ![]const f32 {
            if (self.replay) |*i| {
                try testing.expect(i.* < self.recorded.items.len);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(self.recorded.items[i.*]), std.mem.sliceAsBytes(logits));
                i.* += 1;
            } else if (self.recording) try self.recorded.append(self.arena.allocator(), logits);
            return logits;
        }

        /// Request `k`'s prompt in a fresh `slot`.
        pub fn prompt(self: *Self, slot: u32, k: usize) ![]const f32 {
            var ids: [64]u32 = undefined;
            for (ids[0..lens[k]], 0..) |*t, i| t.* = promptToken(k, i);
            return self.call(.prefill, &.{slot}, &.{0}, ids[0..lens[k]]);
        }

        pub fn release(self: *Self, slot: u32) void {
            P.table.release_slot.?(self.m, slot);
        }

        fn reference(self: *Self, k: usize, count: usize) !void {
            const mine = &self.alone[k];
            mine[0] = try self.prompt(1, k);
            defer self.release(1);
            for (mine[1..][0..count], 0..) |*o, t| o.* = try self.call(.decode, &.{1}, &.{@intCast(lens[k] + t)}, &.{stepToken(k, t)});
        }

        /// Every request on its own, one after another.
        pub fn runAlone(self: *Self) !void {
            for (0..lens.len) |k| try self.reference(k, steps);
        }

        /// A live request: its slot, which of the sixteen it is, the steps it has taken.
        const Live = struct { slot: u32, k: usize, t: usize = 0 };

        fn start(self: *Self, slot: u32, k: usize) !Live {
            const got = try self.prompt(slot, k);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(self.alone[k][0]), std.mem.sliceAsBytes(got));
            return .{ .slot = slot, .k = k };
        }

        /// One batched step of `live`, taken from `first` on and round: row i is `live[(first + i) % live.len]`'s.
        fn together(self: *Self, live: []Live, first: usize) ![]const f32 {
            var slots: [35]u32 = undefined;
            var positions: [35]u32 = undefined;
            var ids: [35]u32 = undefined;
            const n = live.len;
            for (0..n) |i| {
                const r = &live[(first + i) % n];
                slots[i] = r.slot;
                positions[i] = @intCast(lens[r.k] + r.t);
                ids[i] = stepToken(r.k, r.t);
            }
            const got = try self.call(.batched_rows, slots[0..n], positions[0..n], ids[0..n]);
            for (0..n) |i| {
                const r = &live[(first + i) % n];
                r.t += 1;
                const lone = self.alone[r.k][r.t];
                const row = got[i * self.vocab ..][0..self.vocab];
                // A batch of one is the lone step.
                if (n == 1) try (Row{ .arm = "batch of one", .width = 1, .step = r.t - 1, .row = 0 }).check(lone, row);
                try self.apart.add(lone, row);
            }
            return got;
        }

        /// Many `wo_a` launches with nothing between them to order them give each the bytes it gives alone. Nothing where the
        /// kernel declines the pack.
        pub fn overlaps(self: *Self) !void {
            const mdl = self.m.mdl;
            const ly = &mdl.layers[0];
            const n = 48;
            var sc = dsv41.Scope.init(gpa, mdl.s);
            defer sc.deinit();
            const h: usize = mdl.cfg.num_attention_heads;
            const vals = try self.arena.allocator().alloc(f32, h * mdl.cfg.head_dim);
            var launched: [2][n]A = undefined;
            for (&launched, [_]bool{ true, false }) |*ys, alone| {
                var rnd: std.Random.DefaultPrng = .init(3);
                for (ys, 0..) |*y, i| {
                    for (vals) |*v| v.* = 2 * rnd.random().float(f32) - 1;
                    const acc = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 1, @intCast(h), 1, @intCast(mdl.cfg.head_dim) }, 4, .float32));
                    const one = try sc.ones(&.{ 1, @intCast(h), 1 }, .float32);
                    y.* = try wo_a.apply(&sc, mdl, ly, mdl.dec.wo_a, dsv41.ropeFor(mdl, 0).inv, try sc.ints(&.{ @intCast(i), 1, 0, 8, 24, 0 }, &.{6}), acc, one, one) orelse return;
                    if (alone) try dsv41.evalAll(ys[i .. i + 1]);
                }
                try dsv41.evalAll(ys);
            }
            for (launched[0], launched[1], 0..) |a, b, i| {
                const size = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
                if (std.mem.eql(u8, mlx.mlx_array_data_uint8(a).?[0..size], mlx.mlx_array_data_uint8(b).?[0..size])) continue;
                std.debug.print("wo_a launch {d} of {d}: other bytes beside the others than alone\n", .{ i, n });
                return error.LaunchesShareState;
            }
        }

        /// A short prompt runs as two forwards, the second built before the first has finished on the GPU: the same bytes every
        /// time.
        pub fn repeats(self: *Self, times: usize) !void {
            for (0..times) |_| for (lens, 0..) |n, k| if (n > 2 and n <= 9) {
                _ = try self.start(1, k);
            };
            self.release(1);
        }

        /// Three steps of `n` requests, their order turning from step to step. Place i's is request i where `i & bit` is
        /// `side`, and another one elsewhere.
        pub fn places(self: *Self, n: usize, bit: usize, side: usize) ![3][]const f32 {
            return self.placesOn(n, bit, side, self.m.mdl.dec);
        }

        /// `places` whose steps run on the kernels `dec`, and its prompts on the load's.
        pub fn placesOn(self: *Self, n: usize, bit: usize, side: usize, dec: dsv41.Dec) ![3][]const f32 {
            var live: [35]Live = undefined;
            self.m.mdl.dec = self.right;
            for (live[0..n], 0..) |*r, i| r.* = try self.start(@intCast(100 + i), (if (i & bit == side) i else i + 5) % lens.len);
            self.m.mdl.dec = dec;
            var out: [3][]const f32 = undefined;
            for (&out, 0..) |*o, t| o.* = try self.together(live[0..n], t);
            for (live[0..n]) |r| self.release(r.slot);
            try testing.expectEqual(0, self.m.slots.count());
            return out;
        }

        /// A request's rows keep their bytes whatever requests are beside it. Any two places differ in a bit of their
        /// numbers, so one of the runs keeps the first and changes the second: a row that reads another's shows there.
        pub fn company(self: *Self, n: usize) !void {
            const want = try self.places(n, 0, 0);
            var bit: usize = 1;
            while (bit < n) : (bit *= 2) for ([_]usize{ 0, bit }) |side| {
                for (want, try self.places(n, bit, side), 0..) |a, b, t| for (0..n) |i| {
                    if ((t + i) % n & bit != side) continue;
                    const at: Row = .{ .arm = "other company", .width = n, .step = t, .row = i };
                    try at.check(a[i * self.vocab ..][0..self.vocab], b[i * self.vocab ..][0..self.vocab]);
                };
            };
        }

        /// A request ends in the middle of a batch, another takes its slot id (with `reuse`) or a new one while the rest go
        /// on, and one steps alone between two batches.
        pub fn churn(self: *Self, reuse: bool) !void {
            var live: [4]Live = undefined;
            for (&live, [_]usize{ 4, 1, 3, 2 }, 0..) |*r, k, i| r.* = try self.start(@intCast(10 + i), k);
            for (0..2) |t| _ = try self.together(&live, t);
            self.release(live[1].slot);
            try testing.expectEqual(3, self.m.slots.count());
            var rest = [_]Live{ live[0], live[2], live[3] };
            _ = try self.together(&rest, 0);
            live = .{ rest[0], try self.start(if (reuse) 11 else 20, 5), rest[1], rest[2] };
            _ = try self.together(&live, 2);
            const one = &live[2];
            _ = try self.call(.decode, &.{one.slot}, &.{@intCast(lens[one.k] + one.t)}, &.{stepToken(one.k, one.t)});
            one.t += 1;
            _ = try self.together(&live, 1);
            // A prompt on a live slot id starts it over (the host's warmup slot does this).
            if (!reuse) self.release(10);
            live[0] = try self.start(if (reuse) 10 else 21, 6);
            _ = try self.together(&live, 3);
            for (live) |r| self.release(r.slot);
            try testing.expectEqual(0, self.m.slots.count());
        }
    };
}

const widths = [_]usize{ 2, 3, 8, 9, 16 };

/// All E4M3 codes are one. The two powers of two on each output row
/// distinguish the two 32-column groups of its packed weight.
fn unitWeights(sc: *dsv41.Scope, scales: []const [2]u8, group_count: usize) !dsv41.Lin {
    const n: c_int = @intCast(scales.len);
    const codes = try sc.broadcast(try sc.u(0x38383838), &.{ n, 16 });
    const s = try sc.keep(mlx.mlx_array_new_data(scales.ptr, &[_]c_int{ n, 2 }, 2, .uint8));
    const g: c_int = @intCast(group_count);
    return .{
        .w = if (group_count == 1) codes else try sc.reshape(codes, &.{ g, -1, 16 }),
        .s = if (group_count == 1) s else try sc.reshape(s, &.{ g, -1, 2 }),
        .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 },
    };
}

test "dsv41_tp batch: packed query, window and output projections keep their rows and group scales" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var m: dsv41.Dsv41Model = undefined;
    m.s = s;
    m.act = .bfloat16;
    m.cfg.head_dim = 32;
    m.cfg.rms_norm_eps = 0;
    var layers: [1]dsv41.Layer = undefined;
    m.layers = &layers;
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.regions = &regions;
    const ly = &layers[0];
    const a = [2]u8{ 127, 128 }; // 1, 2
    const b = [2]u8{ 128, 129 }; // 2, 4
    const scales = @as([64][2]u8, @splat(a)) ++ @as([64][2]u8, @splat(b));
    ly.q_kv = try unitWeights(&sc, scales[0..96], 1);
    ly.q_norm = try sc.ones(&.{64}, m.act);
    ly.wq_b = try unitWeights(&sc, &scales, 1);
    ly.wo_a = try unitWeights(&sc, scales[32..96], 2);
    ly.wo_b = try unitWeights(&sc, &.{ a, b }, 1);

    // The first input selects the first scale, the second negates the second scale.
    var x: [2][64]f32 = @splat(@splat(0));
    x[0][0] = 1;
    x[1][32] = -1;
    const h = try sc.astype(try sc.keep(mlx.mlx_array_new_data(&x, &[_]c_int{ 2, 64 }, 2, .float32)), m.act);
    var q: [3]A = undefined;
    try dsv41.runRegion(&sc, &m, 0, .q_rows, &.{h}, &q);
    // Use the unrotated queries as heads of known values. Each row has
    // two groups of 64 channels, 96 and 192 after the latent RMS norm.
    var out: [1]A = undefined;
    try dsv41.runRegion(&sc, &m, 0, .attn_out, &.{q[0]}, &out);
    const y = try sc.astype(out[0], .float32);
    try dsv41.evalAll(&.{y});
    const first = 32 * (96 * 96 + 2 * 192 * 192);
    try testing.expectEqualSlices(f32, &.{ first, 2 * first, -first, -2 * first }, mlx.mlx_array_data_float32(y).?[0..4]);
    for ([_]f32{ 2, -4 }, 0..) |value, k| {
        const kv = try sc.astype(try sc.slice(q[1], 0, k, k + 1), .float32);
        try dsv41.evalAll(&.{kv});
        try testing.expectEqualSlices(f32, &@as([32]f32, @splat(value)), mlx.mlx_array_data_float32(kv).?[0..32]);
    }
}

test "dsv41_tp batch: an affine head applies scales and biases before dropping vocabulary padding" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var m: dsv41.Dsv41Model = undefined;
    m.cfg.rms_norm_eps = 0;
    m.norm = try sc.ones(&.{64}, .bfloat16);
    m.head_part = .{
        .lo = 4,
        .hi = 7,
        .rows = 4,
        .size = 2,
        .lin = .{
            .w = try sc.broadcast(try sc.u(0x01010101), &.{ 3, 16 }),
            .s = try sc.astype(try sc.ints(&.{ 2, 3, 4 }, &.{ 3, 1 }), .bfloat16),
            .b = try sc.astype(try sc.ints(&.{ -1, -1, 1 }, &.{ 3, 1 }), .bfloat16),
            .qp = .{ .bits = 8, .group_size = 64, .mode = .affine },
        },
    };
    // The rank's two inputs normalize to +1 and -1 in every channel.
    const x = try sc.broadcast(try sc.astype(try sc.ints(&.{ 2, -3 }, &.{ 2, 1 }), .bfloat16), &.{ 2, 64 });
    const part = try dsv41.headOf(&sc, &m, x);
    const peer = try sc.astype(try sc.reshape(try sc.arange(0, 8), &.{ 2, 4 }), .bfloat16);
    const y = try sc.astype(try dsv41.vocabJoin(&sc, try sc.concat(&.{ peer, part }, 0), 2, 7), .float32);
    try dsv41.evalAll(&.{y});
    try testing.expectEqualSlices(c_int, &.{ 2, 7 }, mlx.getShape(y));
    for ([_][7]f32{ .{ 0, 1, 2, 3, 64, 128, 320 }, .{ 4, 5, 6, 7, -64, -128, -320 } }, 0..) |want, i| {
        const row = try sc.slice(y, 0, i, i + 1);
        try dsv41.evalAll(&.{row});
        try testing.expectEqualSlices(f32, &want, mlx.mlx_array_data_float32(row).?[0..7]);
    }
}

fn randomArray(sc: *dsv41.Scope, rnd: std.Random, shape: []const c_int, dt: mlx.mlx_dtype) !A {
    var len: usize = 1;
    for (shape) |d| len *= @intCast(d);
    const vals = try gpa.alloc(f32, len);
    defer gpa.free(vals);
    for (vals) |*v| v.* = 2 * rnd.float(f32) - 1;
    return sc.astype(try sc.keep(mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float32)), dt);
}

/// Both launches have been evaluated. Compare the raw words, including f32 mixes and route weights.
fn expectRow(stage: []const u8, got: A, n: usize, i: usize, lone: A) !void {
    try testing.expectEqual(1, mlx.getShape(lone)[0]);
    try expectRows(stage, got, n, i, lone);
}

fn expectRows(stage: []const u8, got: A, n: usize, i: usize, ref: A) !void {
    const count: usize = @intCast(mlx.getShape(ref)[0]);
    try testing.expect(count != 0 and i + count <= n);
    try testing.expectEqual(mlx.mlx_array_dtype(ref), mlx.mlx_array_dtype(got));
    try testing.expectEqual(@as(c_int, @intCast(n)), mlx.getShape(got)[0]);
    try testing.expectEqualSlices(c_int, mlx.getShape(ref)[1..], mlx.getShape(got)[1..]);
    const size = mlx.mlx_array_size(ref) * mlx.mlx_array_itemsize(ref);
    const want = mlx.mlx_array_data_uint8(ref).?[0..size];
    const have = mlx.mlx_array_data_uint8(got).?[i * (size / count) ..][0..size];
    if (!std.mem.eql(u8, want, have)) {
        std.debug.print("{s} rows {d}..{d} of {d} differ from their reference launch\n", .{ stage, i, i + count, n });
        return error.NotItsOwnRow;
    }
}

const projected = [_][]const u8{ "h", "qa", "kv", "iw", "comp", "z", "q", "q_idx", "kv_row", "pre", "post", "comb" };

fn projectionOutputs(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, x: A, pre: A, pos: A) ![projected.len]A {
    const dkern = @import("deepseek_v41/decode/decode.zig");
    const ly = &m.layers[1]; // ratio two, including the indexer and f32 compressor.
    const a = try dkern.in_proj.run(sc, &m.dec.in_proj, m, ly, x, pre, true) orelse return error.DeclinedInput;
    const w = try dkern.wq_b.run(sc, m, m.dec.wq_b, ly, a.qa, a.kv, a.z, pos) orelse return error.DeclinedQuery;
    return .{ a.h, a.qa, a.kv, a.iw.?, a.comp.?, a.z, w.q, w.q_idx.?, w.kv_row, w.sa.pre, w.sa.post, w.sa.comb };
}

/// Compare all twelve arrays to the former near-equal cuts. Each slot's
/// positions restart independently, including in the partial tile.
fn checkWideProjections(m: *const dsv41.Dsv41Model) !void {
    var rnd: std.Random.DefaultPrng = .init(127);
    for ([_]usize{ 7, 12, 16, 68 }) |n| {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const rows: c_int = @intCast(n);
        const hc: c_int = @intCast(m.cfg.dsv4_hc_mult);
        const x = try randomArray(&sc, rnd.random(), &.{ rows, hc, @intCast(m.cfg.hidden_size) }, m.act);
        const pre = try randomArray(&sc, rnd.random(), &.{ rows, hc }, .float32);
        var offsets: [68]i32 = undefined;
        for (offsets[0..n], 0..) |*p, i| p.* = @intCast(3 + 97 * (i / 5) + i % 5);
        const pos = try sc.ints(offsets[0..n], &.{rows});
        const got = try projectionOutputs(&sc, m, x, pre, pos);
        try dsv41.evalAll(&got);
        const cuts = (n + 5) / 6;
        for (0..cuts) |j| {
            const lo = j * n / cuts;
            const hi = (j + 1) * n / cuts;
            const ref = try projectionOutputs(&sc, m, try sc.slice(x, 0, lo, hi), try sc.slice(pre, 0, lo, hi), try sc.slice(pos, 0, lo, hi));
            try dsv41.evalAll(&ref);
            for (got, ref, projected) |a, b, name| try expectRows(name, a, n, lo, b);
        }
    }
}

/// Keep the same few-row products on both sides. Only position handling and the
/// compressor and indexer use one-row calls on the reference side.
fn checkPositions(m: *dsv41.Dsv41Model) !void {
    var rnd: std.Random.DefaultPrng = .init(17);
    const n = lens.len;
    for (m.layers, 0..) |*ly, li| {
        if (ly.comp == null or ly.idx == null) continue;
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const h = try randomArray(&sc, rnd.random(), &.{ n, @intCast(m.cfg.hidden_size) }, m.act);
        var q: [3]A = undefined;
        try dsv41.runRegion(&sc, m, li, .q_rows, &.{h}, &q);
        var rows: [n]dsv41.FusedRows = undefined;
        _ = try batch.projectBlock(&sc, m, li, &lens, .{ .h = h, .q = q[0], .kv = q[1], .qr = q[2] }, &rows, false);
        const idx = &ly.idx.?;
        const cw = &ly.comp.?.wkv;
        for (rows, lens, 0..) |got, pos, k| {
            const x = try sc.slice(h, 0, k, k + 1);
            const offset = try sc.i(@intCast(pos));
            const pj = try dsv41.ropeProj(&sc, m, ly, dsv41.ropeFor(m, li).fwd, .{
                .q = try sc.slice(q[0], 0, k, k + 1),
                .kv = try sc.slice(q[1], 0, k, k + 1),
                .qr = try sc.slice(q[2], 0, k, k + 1),
            }, offset);
            const comp = if (ly.ratio == 1) try cw.apply(&sc, x) else try dsv41.denseF32x(&sc, m, cw, try sc.astype(x, .float32));
            const iw = try idx.weights_proj.apply(&sc, x);
            const z = try sc.reshape(try idx.wq_b.apply(&sc, pj.qr), &.{ 1, @intCast(m.cfg.dsv4_index_n_heads), @intCast(m.cfg.dsv4_index_head_dim) });
            const iq = try dsv41.ropeQat(&sc, m, z, m.rope_yarn.fwd, offset, 1, .fp4_ue8m0, .float32);
            const have = [_]A{ got.q, got.kv, got.comp.?, got.iw.?, got.iq.? };
            const want = [_]A{ pj.q, pj.kv, comp, iw, iq };
            try dsv41.evalAll(&(have ++ want));
            for (have, want, [_][]const u8{ "q", "kv", "comp", "iw", "iq" }) |a, b, name|
                try expectRow(name, a, 1, 0, b);
        }
    }
}

fn checkFfnPre(m: *const dsv41.Dsv41Model) !void {
    var rnd: std.Random.DefaultPrng = .init(7);
    const d: c_int = @intCast(m.cfg.hidden_size);
    const hc: c_int = @intCast(m.cfg.dsv4_hc_mult);
    for (widths ++ [_]usize{ 17, 47, 64, 69 }) |n| {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const rows: c_int = @intCast(n);
        const x = try randomArray(&sc, rnd.random(), &.{ rows, hc, d }, m.act);
        const ao = try randomArray(&sc, rnd.random(), &.{ rows, d }, m.act);
        const z = try randomArray(&sc, rnd.random(), &.{ rows, (2 + hc) * hc }, .float32);
        const sa = try dsv41.hcSplitWide(&sc, m, z, try dsv41.hcEps(&sc, m));
        const got = try batch.ffnIn(&sc, m, 0, x, ao, &sa, 2);
        try dsv41.evalAll(&got);
        for (0..n) |i| {
            const sp: dsv41.Split = .{
                .pre = try sc.slice(sa.pre, 0, i, i + 1),
                .post = try sc.slice(sa.post, 0, i, i + 1),
                .comb = try sc.slice(sa.comb, 0, i, i + 1),
            };
            var lone: [7]A = undefined;
            try testing.expect(try dsv41.ffnPreOne(&sc, m, &m.layers[0], try sc.slice(x, 0, i, i + 1), try sc.slice(ao, 0, i, i + 1), &sp, &lone));
            try dsv41.evalAll(&lone);
            for (got, lone, [_][]const u8{ "stream", "pre", "post", "comb", "norm", "routes", "weights" }) |a, b, name|
                try expectRow(name, a, n, i, b);
        }
    }
}

/// Include old and just-appended compressed rows, a deliberately out-of-range future
/// pick and different positions within the same launch. The release fixture normally
/// has four picks, so it only exercises the fallback on layers that use them.
fn checkAttentionUsers(m: *const dsv41.Dsv41Model) !void {
    const kern = m.batch.users orelse return error.MissingUsersAttention;
    const lens_ = [_]usize{ 1, 5, 6, 3, 4, 6, 2, 5 };
    const total = 32;
    const cap = m.cfg.sliding_window + dsv41.RING_SLACK;
    const h: c_int = @intCast(m.cfg.num_attention_heads);
    const scale = dsv41.attnScale(m);
    var rnd: std.Random.DefaultPrng = .init(21);
    for ([_]usize{ 0, 4, 512 }) |k| {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const q = try randomArray(&sc, rnd.random(), &.{ total, h, 512 }, .bfloat16);
        var reads: [total]dsv41.FusedReads = undefined;
        var users: [attn.USERS]attn.User = undefined;
        var lo: usize = 0;
        for (&users, lens_, 0..) |*u, count, i| {
            const ring = try randomArray(&sc, rnd.random(), &.{ @intCast(cap), 512 }, .bfloat16);
            const comp = try randomArray(&sc, rnd.random(), &.{ 12, 512 }, .bfloat16);
            const block = reads[lo..][0..count];
            u.* = .{ .win = .{ .buf = ring, .cap = cap, .width = 512 }, .p0 = (i + 1) * cap - 2, .reads = block };
            for (block, 0..) |*rd, r| {
                rd.* = .{ .fresh = null };
                if (k == 0) continue;
                rd.comp = try sc.slice(comp, 0, 0, 6 + r);
                var picks: [512]i32 = @splat(-1);
                picks[0] = @intCast(r);
                picks[1] = @intCast(5 + r);
                picks[2] = @intCast(6 + r);
                rd.topk = try sc.ints(picks[0..k], &.{ 1, @intCast(k) });
            }
            lo += count;
        }
        const result = try attn.usersPartials(&sc, kern, m, q, &users, scale, total);
        if (k == 4) {
            try testing.expect(result == null);
            continue;
        }
        const got = result orelse return error.UsersDeclined;
        try dsv41.evalAll(&.{ got.acc, got.m, got.l });
        var row: usize = 0;
        for (users) |u| for (u.reads, 0..) |rd, r| {
            const lone = try attn.partials(&sc, m.dec.attn, m, try sc.slice(q, 0, row, row + 1), u.win, rd.comp, rd.topk, u.p0 + r, scale) orelse return error.AttentionDeclined;
            try dsv41.evalAll(&.{ lone.acc, lone.m, lone.l });
            inline for (.{ "acc", "m", "l" }) |f| try expectRow(f, @field(got, f), total, row, @field(lone, f));
            row += 1;
        };
    }
}

fn checkWoA(m: *const dsv41.Dsv41Model) !void {
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(11);
    const h: c_int = @intCast(m.cfg.num_attention_heads);
    const inv = dsv41.ropeFor(m, 0).inv;
    var at: [16]usize = undefined;
    var parts: [16]attn.Partials = undefined;
    var lone: [16]A = undefined;
    for (&at, &parts, &lone, 0..) |*pos, *p, *y, i| {
        pos.* = (997 * i + 41) % 4096;
        p.* = .{
            .acc = try randomArray(&sc, rnd.random(), &.{ 1, h, 3, 512 }, .float32),
            .m = try randomArray(&sc, rnd.random(), &.{ 1, h, 3 }, .float32),
            .l = try sc.ones(&.{ 1, h, 3 }, .float32),
            .splits = 3,
        };
        const meta = try sc.ints(&.{ @intCast(pos.*), 1, 0, 8, 24, 0 }, &.{6});
        y.* = try wo_a.apply(&sc, m, &m.layers[0], m.dec.wo_a, inv, meta, p.acc, p.m, p.l) orelse return error.LoneWoADeclined;
        try dsv41.evalAll(lone[i .. i + 1]);
    }
    // The words of each row's own launch, but where the codes in blocks serve (2 to 8 rows): that form rounds the heads first and sums in another order.
    // Include odd runs past three, where the vector loop takes a final unpaired row.
    var plain = m.layers[0];
    try testing.expect(m.dec.wo_a_few != null and plain.wo_a.blocks.ctx != null);
    plain.wo_a.blocks = .{ .ctx = null };
    for ([_]*const dsv41.Layer{ &plain, &m.layers[0] }) |ly| for (2..17) |n| {
        const got = try batch.joinedWoA(&sc, m, ly, m.batch.wo_a.?, at[0..n], null, parts[0..n]) orelse return error.BatchWoADeclined;
        try dsv41.evalAll(&.{got});
        if (ly == &plain or !wo_a.servesFew(n)) {
            for (lone[0..n], 0..) |y, i| try expectRow("wo_a", got, n, i, y);
            continue;
        }
        const diff = try @import("deepseek_v41/decode/moe_nax.zig").compare(&sc, try sc.concat(lone[0..n], 0), got, n, @intCast(mlx.getShape(got)[1]));
        errdefer std.debug.print("wo_a of {d} rows from codes in blocks beside each row's own launch: {any}\n", .{ n, diff });
        try testing.expect(diff.equal < 1 and diff.worst < 0.01 and diff.control > 0.5);
        // There, too, a row's words do not depend on the rows beside it.
        var bit: usize = 1;
        while (bit < n) : (bit *= 2) for ([_]usize{ 0, bit }) |side| {
            var places = at;
            var mixed = parts;
            for (places[0..n], mixed[0..n], at[8..][0..n], parts[8..][0..n], 0..) |*o, *p, pos, other, i| if (i & bit != side) {
                o.*, p.* = .{ pos, other };
            };
            const beside = try batch.joinedWoA(&sc, m, ly, m.batch.wo_a.?, places[0..n], null, mixed[0..n]) orelse return error.BatchWoADeclined;
            for (0..n) |i| if (i & bit == side) {
                const row = try sc.slice(beside, 0, i, i + 1);
                try dsv41.evalAll(&.{row});
                try expectRow("wo_a in blocks", got, n, i, row);
            };
        };
    };

    // The compiled fallback separates the merge from wo_a. Include a single request
    // with a different split count between two longer runs.
    parts[5].splits = 1;
    inline for (.{ "acc", "m", "l" }) |field|
        @field(parts[5], field) = try sc.slice(@field(parts[5], field), 2, 0, 1);
    var runs: [16]A = undefined;
    const merged = try batch.mergeHeads(&sc, m, 0, &at, &parts, &runs);
    // Two blocks a launch, and one for a block whose neighbor has other splits.
    try testing.expectEqual(9, merged.len);
    const heads = try sc.concat(merged, 0);
    for (parts, at, &lone) |p, pos, *o| {
        const meta = try sc.ints(&.{ @intCast(pos), 1, 0, 8, 24, 0 }, &.{6});
        o.* = try dsv41.attnMergeOn(&sc, m, m.attn_merge_kernel, &m.layers[0], .{ p.acc, p.m, p.l }, p.splits, meta, inv);
    }
    try dsv41.evalAll(&(lone ++ [_]A{heads}));
    for (lone, 0..) |y, i| try expectRow("inverse RoPE", heads, lone.len, i, y);
}

/// The twin launches, which a Mac's matrix units leave to narrow rows. Compare both sides of the second-plan boundary,
/// including a partial four-row gate group.
/// All rows share expert zero; their other experts rotate and change slot order.
fn checkMoeTwin(m: *dsv41.Dsv41Model) !void {
    const nax = m.batch.moe_nax;
    m.batch.moe_nax = null;
    defer m.batch.moe_nax = nax;
    const cap = dsv41.tp_moe_cap;
    const ly = &m.layers[0];
    const k = 2;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(59);
    const x = try randomArray(&sc, rnd.random(), &.{ cap, @intCast(m.cfg.hidden_size) }, m.act);
    var routes: [cap][k]u32 = undefined;
    for (&routes, 0..) |*r, i| {
        r[i % 2] = 0;
        r[1 - i % 2] = @intCast(1 + i % 3);
    }
    const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ cap, k }, 2, .uint32));
    const weights = try randomArray(&sc, rnd.random(), &.{ cap, k }, .float32);
    var gate: [cap]A = undefined;
    var experts: [cap]A = undefined;
    for (&gate, &experts, 0..) |*g, *e, i| {
        const h = try sc.slice(x, 0, i, i + 1);
        g.* = try dsv41.gateRows(&sc, m, ly, h);
        e.* = try dsv41.moeFused(&sc, m, ly, h, try sc.slice(idx, 0, i, i + 1), try sc.slice(weights, 0, i, i + 1)) orelse return error.LoneMoeDeclined;
    }
    try dsv41.evalAll(&gate);
    try dsv41.evalAll(&experts);
    for ([_]usize{ 5, 15, 16, 33, 59, 64 }) |n| {
        const h = try sc.slice(x, 0, 0, n);
        const logits = try dsv41.gateRows(&sc, m, ly, h);
        const y = try dsv41.moeFused(&sc, m, ly, h, try sc.slice(idx, 0, 0, n), try sc.slice(weights, 0, 0, n)) orelse return error.MoeTwinDeclined;
        try dsv41.evalAll(&.{ logits, y });
        for (0..n) |i| {
            try expectRow("gate", logits, n, i, gate[i]);
            try expectRow("moe_twin", y, n, i, experts[i]);
        }
    }
}

/// A prompt's piece of few rows has the words of the same rows in a step on supported shapes, and any other piece the words of the prompt's
/// launches. The two differ by rounding only.
fn checkPromptEnd(m: *dsv41.Dsv41Model) !void {
    defer few_rows.set(true);
    const cap = few_rows.most + 8;
    const ly = &m.layers[0];
    const k = 2;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(61);
    const x = try randomArray(&sc, rnd.random(), &.{ cap, @intCast(m.cfg.hidden_size) }, m.act);
    var routes: [cap][k]u32 = undefined;
    for (&routes, 0..) |*r, i| {
        r[i % 2] = 0;
        r[1 - i % 2] = @intCast(1 + i % 3);
    }
    const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ cap, k }, 2, .uint32));
    const weights = try randomArray(&sc, rnd.random(), &.{ cap, k }, .float32);
    for ([_]usize{ 16, 17, 32, 33, 128, few_rows.most, few_rows.most + 1 }) |n| {
        const h = try sc.slice(x, 0, 0, n);
        const ids = try sc.slice(idx, 0, 0, n);
        const wts = try sc.slice(weights, 0, 0, n);
        const step = try dsv41.moeFused(&sc, m, ly, h, ids, wts) orelse return error.StepExpertsDeclined;
        const prompt = try dsv41.moePartial(&sc, m, ly, h, ids, wts);
        for ([_]bool{ false, true }) |on| {
            few_rows.set(on);
            const got = try dsv41.promptExperts(&sc, m, ly, h, ids, wts);
            try dsv41.evalAll(&.{ step, prompt, got });
            try expectRows("prompt end", got, n, 0, if (on and n > 16 and n <= few_rows.alone_most) step else prompt);
        }
        const diff = try @import("deepseek_v41/decode/moe_nax.zig").compare(&sc, step, prompt, n, @intCast(m.cfg.hidden_size));
        try testing.expect(diff.control > 0.5);
        try testing.expect(diff.worst < 0.01);
    }
}

/// Check both width boundaries against the round launch and the prompt gathers.
fn checkPromptNax(m: *dsv41.Dsv41Model) !void {
    const nax = @import("deepseek_v41/decode/moe_nax.zig");
    defer few_rows.set(true);
    const cap = few_rows.alone_most + 1;
    const ly = &m.layers[0];
    const k = 2;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(62);
    const x = try randomArray(&sc, rnd.random(), &.{ cap, @intCast(m.cfg.hidden_size) }, m.act);
    var routes: [cap][k]u32 = undefined;
    for (&routes, 0..) |*r, i| {
        r[i % 2] = 0;
        r[1 - i % 2] = @intCast(1 + i % 3);
    }
    const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ cap, k }, 2, .uint32));
    const weights = try randomArray(&sc, rnd.random(), &.{ cap, k }, .float32);
    for ([_]usize{ 192, 193, 224, 256, 320, 383, 384, cap }) |n| {
        var s = dsv41.Scope.init(gpa, m.s);
        defer s.deinit();
        const h = try s.slice(x, 0, 0, n);
        const ids = try s.slice(idx, 0, 0, n);
        const wts = try s.slice(weights, 0, 0, n);
        const prompt = try dsv41.moePartial(&s, m, ly, h, ids, wts);
        const step = if (n <= few_rows.alone_most)
            try dsv41.moeFused(&s, m, ly, h, ids, wts) orelse return error.StepExpertsDeclined
        else
            prompt;
        few_rows.set(true);
        const got = try dsv41.promptExperts(&s, m, ly, h, ids, wts);
        try dsv41.evalAll(&.{ step, prompt, got });
        try testing.expectEqual(@as(u32, @intFromBool(n <= few_rows.alone_most)), few_rows.ran);
        try expectRows("prompt nax", got, n, 0, if (n <= few_rows.alone_most) step else prompt);
        if (n <= few_rows.alone_most) {
            const diff = try nax.compare(&s, step, prompt, n, @intCast(m.cfg.hidden_size));
            try testing.expect(diff.control > 0.5 and diff.worst < 0.01);
        }
    }
}

/// `checkPromptEnd`, then a whole prompt of 40 rows on the reference gathers and on the step launches: every layer's experts take the launches it names.
pub fn promptEnd(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, false);
    defer rig.close();
    try checkPromptEnd(rig.m.mdl);
    try checkPromptNax(rig.m.mdl);
    defer few_rows.set(true);
    const wide = std.mem.indexOfScalar(usize, &lens, 40).?;
    var out: [2][]const f32 = undefined;
    for (&out, [_]bool{ false, true }) |*o, on| {
        few_rows.set(on);
        o.* = try rig.prompt(1, wide);
        rig.release(1);
        try testing.expectEqual(if (on) rig.m.mdl.n_layers else 0, few_rows.ran);
    }
    // No limit on how far the logits move: rounding of this size in the prompt's own launches moves this small model's further.
    try testing.expect(!std.mem.eql(f32, out[0], out[1]));
    for (out[1]) |x| try testing.expect(std.math.isFinite(x));
}

fn checkQmvTwin(m: *const dsv41.Dsv41Model) !void {
    const twin = m.batch.twin orelse return error.QmvTwinDisabled;
    const l = &m.layers[0].wo_b;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(13);
    const x = try randomArray(&sc, rnd.random(), &.{ 68, 4 * mlx.getShape(l.w)[1] }, m.act);
    var lone: [68]A = undefined;
    for (&lone, 0..) |*y, i| y.* = try l.apply(&sc, try sc.slice(x, 0, i, i + 1));
    try dsv41.evalAll(&lone);
    for (widths ++ [_]usize{ 17, 47, 64, 68 }) |n| {
        const got = try sc.keep(try twin.linear(sc.s, try sc.slice(x, 0, 0, n), l.w, l.s) orelse return error.QmvTwinDeclined);
        try dsv41.evalAll(&.{got});
        for (lone[0..n], 0..) |y, i| try expectRow("qmv_twin", got, n, i, y);
    }
}

pub fn run(comptime P: type, comptime pack: anytype, rank: u32) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, rank, false);
    defer rig.close();
    try checkPositions(rig.m.mdl);
    if (comptime pack == @import("deepseek_v4/fixture.zig").v41ReleaseFiles) {
        try checkWideProjections(rig.m.mdl);
        try checkFfnPre(rig.m.mdl);
        try checkMoeTwin(rig.m.mdl);
        try checkAttentionUsers(rig.m.mdl);
        try checkWoA(rig.m.mdl);
        try checkQmvTwin(rig.m.mdl);
    }
    try rig.overlaps();
    try rig.runAlone();
    try rig.repeats(10);
    for (1..18) |n| try rig.company(n);
    for ([_]usize{ 31, 32, 35 }) |n| try rig.company(n);
    // A slot id another request had, or still has, gives the bytes of a new one.
    rig.recording = true;
    try rig.churn(false);
    rig.replay = 0;
    try rig.churn(true);
    try testing.expectEqual(rig.recorded.items.len, rig.replay.?);
    rig.apart.print("batch");
}

/// Compare every committed window row against individual token writes across different starting offsets. The group shares
/// its products, so a value may land one code apart, an eighth of it in the windows' FP8. The rejected rows must never reach
/// the ring.
fn checkGroupCommit(m: *dsv41.Dsv41Model) !void {
    const ds = @import("deepseek_v41/dspark.zig");
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(72);
    const accepted = [_]u32{ 0, 3, 5, 2, 8 };
    var slots: [accepted.len]dsv41.State = undefined;
    var ptrs: [accepted.len]*dsv41.State = undefined;
    var refs: [accepted.len]dsv41.State = undefined;
    var made: usize = 0;
    defer for (slots[0..made], refs[0..made]) |*s, *r| {
        s.deinit();
        r.deinit();
    };
    for (&slots, &refs, &ptrs, accepted, 0..) |*st, *ref, *ptr, a, i| {
        st.* = try dsv41.initState(m, gpa);
        ref.* = try dsv41.initState(m, gpa);
        made += 1;
        ptr.* = st;
        const rows = a + 2;
        const n0 = st.ds[0].cap - 1 + i * 31;
        const main = try randomArray(&sc, rnd.random(), &.{ @intCast(rows), @intCast(m.dspark.?.targets.len * m.cfg.hidden_size) }, m.act);
        st.verify = .{ .n0 = n0, .rows = rows, .main = sc.out(main), .pend = &.{} };
        for (0..a + 1) |k| try ds.commitMain(&sc, m, ref, try sc.slice(main, 0, k, k + 1), n0 + k);
    }
    try ds.commitGroup(m, gpa, &ptrs, &accepted);
    for (&slots, &refs, accepted) |*s, *r, a| {
        try testing.expect(s.verify.?.main.ctx == null);
        const lo = s.verify.?.n0;
        for (s.ds, r.ds) |*got, *want| {
            const x = try got.read(&sc, lo, lo + a + 1);
            const y = try want.read(&sc, lo, lo + a + 1);
            const width: usize = @intCast(mlx.getShape(y)[1]);
            const diff = try @import("deepseek_v41/decode/moe_nax.zig").compare(&sc, y, x, a + 1, width);
            try testing.expect(diff.worst < 0.125);
        }
    }
}

/// Three rounds of a group: a verify of its own drafts and one of the host's copies, both settled by the host, and a greedy
/// round.
pub const GroupRun = struct {
    const most = lens.len;
    pub const copied = 3;
    rounds: [3][most]abi.Round = @splat(@splat(.{})),
    logits: [2][most][]const f32 = undefined,
    states: [2][most]u64 = undefined,

    /// The drafts of the copied round the host keeps.
    fn keeps(place: usize) u32 {
        return @intCast(place % (copied + 1));
    }

    /// `n` requests, placed as `Rig.places` does, their copies wrong from draft `from` on. A place's rows and what the host
    /// keeps of them are the same in every run, so each run has the same launches.
    pub fn run(self: *GroupRun, comptime P: type, rig: *Rig(P), n: usize, bit: usize, side: usize, from: usize) !void {
        const nd = P.drafter;
        const mdl = rig.m.mdl;
        var who: [most]usize = undefined;
        var slots: [most]u32 = undefined;
        var pos: [most]u32 = undefined;
        // Drafts the last run submitted for its next round.
        rig.m.ahead.clear();
        for (who[0..n], slots[0..n], pos[0..n], 0..) |*k, *slot, *at, i| {
            k.* = (if (i & bit == side) i else i + 5) % lens.len;
            slot.* = @intCast(100 - i);
            at.* = @intCast(lens[k.*]);
            _ = try rig.start(slot.*, k.*);
        }
        defer for (slots[0..n]) |slot| rig.release(slot);
        for (&self.rounds, 0..) |*rounds, t| {
            var ids: [most]u32 = undefined;
            var copies: [most][copied]u32 = undefined;
            var fs: [most]abi.Forward = undefined;
            var outs: [most]abi.ForwardOut = @splat(.{});
            var keep: [most]u32 = @splat(0);
            for (fs[0..n], 0..) |*f, i| {
                ids[i] = stepToken(who[i], t);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .slots = .of(slots[i..][0..1]),
                    .tokens = .of(ids[i..][0..1]),
                    .positions = .of(pos[i..][0..1]),
                    // One without drafts in the first round must be able to draft in the last.
                    .accept_cap = if (t == 0) @intCast(i % 4) else copied,
                    .settles_round = true,
                };
                if (t != 1) continue;
                for (&copies[i], 0..) |*id, k| id.* = (stepToken(who[i], t + 1 + k) + @as(u32, if (k < from) 0 else 9)) % 256;
                f.draft_ids = .of(&copies[i]);
                keep[i] = keeps(i);
            }
            if (t < 2) {
                Peer.sums = 0;
                try testing.expect(nd.verify_group.?(rig.m, &fs, &outs, @intCast(n)).isOk());
                for (outs[0..n], self.logits[t][0..n]) |o, *rows| rows.* = try rig.rowsOf(o.logits, o.round.n);
                try testing.expectEqual(2 * (mdl.n_layers + if (t == 0) mdl.dspark.?.stages.len else 0), Peer.sums);
                try testing.expect(nd.finish_group.?(rig.m, &slots, &keep, &outs, @intCast(n)).isOk());
                for (outs[0..n], fs[0..n], 0..) |o, f, i| {
                    try testing.expectEqual(f.accept_cap + 1, o.round.n);
                    try testing.expectEqual(ids[i], o.round.tokens[0]);
                    pos[i] += 1 + keep[i];
                    try testing.expectEqual(pos[i], o.round.position);
                    self.states[t][i] = try digest(mdl, rig.m.slots.get(slots[i]).?);
                    // The first round keeps no draft, so the second one's first row follows the lone steps' prefix too.
                    try rig.apart.add(rig.alone[who[i]][t + 1], self.logits[t][i][0..rig.vocab]);
                }
            } else try testing.expect(nd.step_group.?(rig.m, &fs, &outs, @intCast(n)).isOk());
            for (rounds[0..n], outs[0..n]) |*r, o| r.* = o.round;
        }
    }

    /// Place `i`'s drafts, rows and states in both runs, the second one's copies wrong from draft `from` on: the rows up to
    /// there agree, and so does all that follows where the host kept none of the wrong ones.
    pub fn expectSame(want: *const GroupRun, got: *const GroupRun, vocab: usize, i: usize, from: usize) !void {
        errdefer std.debug.print("group: place {d}, copies wrong from draft {d}\n", .{ i, from });
        try testing.expectEqualDeep(want.rounds[0][i], got.rounds[0][i]);
        try testing.expectEqual(want.states[0][i], got.states[0][i]);
        for (want.logits, got.logits, [_]usize{ want.rounds[0][i].n, from + 1 }, 0..) |a, b, rows, t| for (0..rows) |k| {
            const at: Row = .{ .arm = "group", .width = want.rounds[t][i].n, .step = t, .row = k };
            try at.check(a[i][k * vocab ..][0..vocab], b[i][k * vocab ..][0..vocab]);
        };
        if (keeps(i) > from) return;
        try testing.expectEqual(want.states[1][i], got.states[1][i]);
        try testing.expectEqualDeep(want.rounds[2][i], got.rounds[2][i]);
    }
};

/// What a request gets of a group of `n` is the same whatever requests are beside it and whatever drafts come after.
pub fn group(comptime P: type, rig: *Rig(P), n: usize) !void {
    var want: GroupRun = .{};
    try want.run(P, rig, n, 0, 0, GroupRun.copied);
    var bit: usize = 1;
    while (bit < n) : (bit *= 2) for ([_]usize{ 0, bit }) |side| {
        var got: GroupRun = .{};
        try got.run(P, rig, n, bit, side, GroupRun.copied);
        for (0..n) |i| if (i & bit == side) try want.expectSame(&got, rig.vocab, i, GroupRun.copied);
    };
    for (0..GroupRun.copied) |from| {
        var got: GroupRun = .{};
        try got.run(P, rig, n, 0, 0, from);
        for (0..n) |i| try want.expectSame(&got, rig.vocab, i, from);
    }
}

pub fn groups(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    try checkGroupCommit(rig.m.mdl);
    try rig.runAlone();
    for ([_]usize{ 6, 16 }) |n| try group(P, &rig, n);
    // The rounds above took their index picks a request at a time, not a row at a time.
    try testing.expect(rig.m.mdl.batch.picks_logged);
    rig.apart.print("group");
}
