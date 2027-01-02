//! The pair in one process: both ranks' models over the tiny fixture pack, their collectives met without a wire.

const std = @import("std");
const builtin = @import("builtin");
const ablation = @import("deepseek_v41/ablation.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const last_rows = @import("deepseek_v41/prompt/last_rows.zig");
const ride_rounds = @import("deepseek_v41/prompt/ride_rounds.zig");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const crt = kit.util.crt;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const digest = @import("draft_test.zig").digest;
const engram_parts = @import("deepseek_v41/engram_parts.zig");
const batch = @import("deepseek_v41/batch.zig");
const prompt_forms = @import("deepseek_v41/prompt/forms.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const inside = @import("deepseek_v41/inside.zig");
const inside_test = @import("inside_test.zig");
const Apart = @import("batch_test.zig").Apart;
const row_steps = @import("deepseek_v41/row_steps.zig");
const round_forms = @import("deepseek_v41/round_forms.zig");
const gaps = @import("deepseek_v41/round_gaps.zig");
const drawn = @import("deepseek_v41/drawn.zig");
const most_slots = @import("deepseek_v41/round.zig").max_slots;
const moe_nax = @import("deepseek_v41/decode/moe_nax.zig");
const testing = std.testing;

const A = mlx.mlx_array;

/// Two ranks on one thread: a collective meets the other rank's part from its latest run of the same program, and each
/// pass reruns both ranks' whole program until no part changes (a part depends only on those before it, so a pass fixes
/// at least one more). A part not there yet stands as zeros, or as this rank's own with `echo`, which the ranks' check of
/// a prompt takes. Sums add in rank order on both ranks.
pub const Group = struct {
    var rank: usize = 0;
    var echo: bool = false;
    var priming_residuals = false;
    var cpu: ?mlx.mlx_stream = null;
    /// The collectives run on `cpu` when MLX evaluates the step, as the server's link does: their arrays cross.
    var crosses: bool = false;
    /// The ranks' heads share their floors (`Pair.share`).
    var floors: bool = false;
    var parts: [2]std.ArrayList(A) = @splat(.empty);
    var prev: [2]std.ArrayList(A) = @splat(.empty);
    /// Each rank's collectives in this run, in their order: `S` a sum, `G` a gather.
    pub var calls: [2]std.ArrayList(u8) = @splat(.empty);

    fn ops(r: u32) abi.DistOps {
        return .{ .rank = r, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    pub fn begin(r: usize) void {
        rank = r;
        // What the other rank left unread must not run in this one's steps.
        for (parts[1 - r].items) |x| _ = mlx.mlx_array_eval(x);
        calls[r].clearRetainingCapacity();
        clear(&prev[r]);
        std.mem.swap(std.ArrayList(A), &prev[r], &parts[r]);
    }

    fn leave() void {
        for (&parts, &prev) |*a, *b| for ([_]*std.ArrayList(A){ a, b }) |l| {
            clear(l);
            l.deinit(testing.allocator);
            l.* = .empty;
        };
        floors = false;
        for (&calls) |*c| {
            c.deinit(testing.allocator);
            c.* = .empty;
        }
    }

    fn clear(l: *std.ArrayList(A)) void {
        for (l.items) |a| _ = mlx.mlx_array_free(a);
        l.clearRetainingCapacity();
    }

    /// Both ranks' parts of this collective, this rank's kept for the other's next run.
    fn meet(x: A) ![2]A {
        if (!crosses) try mlx.check(mlx.mlx_array_eval(x));
        var kept = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&kept, x));
        try parts[rank].append(testing.allocator, kept);
        const k = parts[rank].items.len - 1;
        if (Live.stream != null) try Live.pass(k);
        const there = parts[1 - rank].items;
        var both = [2]A{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        try mlx.check(mlx.mlx_array_set(&both[rank], x));
        const other = &both[1 - rank];
        if (k < there.len and mlx.mlx_array_dtype(there[k]) == mlx.mlx_array_dtype(x) and std.mem.eql(c_int, mlx.getShape(there[k]), mlx.getShape(x)))
            try mlx.check(mlx.mlx_array_set(other, there[k]))
        else if (Live.stream != null)
            return error.RanksPart
        else if (echo or mlx.mlx_array_dtype(x) == .int32)
            // The words two ranks compare (`checkRanksAgree`) before the other one ran: zeros would be another prompt.
            try mlx.check(mlx.mlx_array_set(other, x))
        else {
            const sh = mlx.getShape(x);
            try mlx.check(mlx.mlx_zeros(other, sh.ptr, sh.len, mlx.mlx_array_dtype(x), Live.stream orelse cpu orelse mlx.gpuStream()));
        }
        return both;
    }

    fn combine(x: A, comptime gathers: bool) !A {
        try calls[rank].append(testing.allocator, if (gathers) 'G' else 'S');
        const both = try meet(x);
        defer for (both) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        if (gathers) {
            const vec = mlx.mlx_vector_array_new_data(&both, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, Live.stream orelse cpu orelse mlx.gpuStream()));
        } else try mlx.check(mlx.mlx_add(&o, both[0], both[1], Live.stream orelse cpu orelse mlx.gpuStream()));
        if (!crosses) try mlx.check(mlx.mlx_array_eval(o));
        // A missing peer can leave both residuals zero, or a wholly masked
        // rank with 0/0 for its target scale. Use a provisional word only in
        // the replay result, never in the saved sends. Repeat unaided below.
        if (priming_residuals and mlx.getShape(x).len == 2 and mlx.getShape(x)[1] == 2) {
            const n = mlx.mlx_array_size(x);
            const data = mlx.mlx_array_data_float32(o).?[0 .. 2 * n];
            var provisional: [4 * 32]f32 = undefined;
            @memcpy(provisional[0..data.len], data);
            var changed = false;
            var i: usize = 0;
            while (i < n) : (i += 2) if (!(data[i] + data[n + i] > 0)) {
                provisional[i] = 1;
                provisional[n + i] = 0;
                changed = true;
            };
            if (changed) {
                const shape = mlx.getShape(o);
                const alt = mlx.mlx_array_new_data(&provisional, shape.ptr, 2, .float32);
                _ = mlx.mlx_array_free(o);
                o = alt;
            }
        }
        return o;
    }

    /// Both ranks at once (`Pair.live`), on two threads that take turns at each collective: one runs at a time, as a plugin's globals are one process's.
    const Live = struct {
        threadlocal var own: usize = 0;
        threadlocal var stream: ?mlx.mlx_stream = null;
        var holder: std.atomic.Value(usize) = .init(0);
        /// This rank has ended, whole or not.
        var over: [2]std.atomic.Value(bool) = @splat(.init(false));
        var failed: [2]?anyerror = @splat(null);

        /// The longest turn of a rank, its launches' compiling included. Behind it stands a launch that never ends.
        const longest_ms = 45_000;

        fn wait() void {
            const start = crt.monotonicMs();
            while (holder.load(.acquire) != own) {
                if (crt.monotonicMs() - start > longest_ms) stands();
                std.Thread.yield() catch {};
            }
            rank = own;
        }

        /// Ends the process, for nothing else ends a launch: names the collective the other rank is at or before. The gathers behind the last sum count a
        /// draft's words.
        fn stands() noreturn {
            const theirs = calls[1 - own].items;
            const at = parts[1 - own].items.len;
            std.debug.panic("rank {d} has held its turn for {d} s: {s} collective {d}, its last ones {s}", .{
                1 - own, longest_ms / 1000, if (theirs.len > at) "it evaluates its part of" else "it is before", at, theirs[theirs.len -| 24..],
            });
        }

        /// Until the other rank is at its collective `k` too.
        fn pass(k: usize) !void {
            if (!over[1 - own].load(.acquire)) {
                holder.store(1 - own, .release);
                wait();
            }
            if (parts[1 - own].items.len <= k) return error.RanksPart;
        }

        fn thread(comptime P: type, program: anytype, r: usize, m: *P.Model, where: mlx.mlx_device_type) void {
            own = r;
            wait();
            const dev = mlx.mlx_device_new_type(where, 0);
            defer _ = mlx.mlx_device_free(dev);
            // MLX's streams belong to the thread that made them.
            stream = mlx.mlx_stream_new_device(dev);
            m.s = stream.?;
            m.mdl.s = stream.?;
            program.run(r, m) catch |e| {
                failed[r] = e;
            };
            // Nothing of this thread's stream may run on behind it.
            _ = mlx.mlx_synchronize(stream.?);
            over[r].store(true, .release);
            holder.store(1 - r, .release);
        }
    };

    fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        out.* = .{ .ctx = (combine(.{ .ctx = x.ctx }, false) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }

    fn gather(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        out.* = .{ .ctx = (combine(.{ .ctx = x.ctx }, true) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }

    /// Of two ranks' bests that share their floors only the higher is the same in every run: the other depends on when the floor came.
    fn settled() !bool {
        for (parts, prev) |now, was| if (now.items.len != was.items.len) return false;
        for (parts, prev) |now, was| for (now.items, was.items, 0..) |a, b, k| {
            if (try same(a, b)) continue;
            if (!floors) return false;
            const higher = try best(parts, k) orelse return false;
            if (!std.meta.eql(higher, try best(prev, k) orelse return false)) return false;
        };
        return true;
    }

    /// The words of the higher of the ranks' two bests, the first rank's of equal ones, and that rank. Null: collective `k` is not of such bests.
    fn best(of: [2]std.ArrayList(A), k: usize) !?[3]u32 {
        var words: [2][2]f32 = undefined;
        for (&words, of) |*w, l| {
            if (k >= l.items.len) return null;
            const x = l.items[k];
            if (mlx.mlx_array_dtype(x) != .float32 or !std.mem.eql(c_int, mlx.getShape(x), &.{ 1, 2 })) return null;
            try mlx.check(mlx.mlx_array_eval(x));
            w.* = (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..2].*;
        }
        const r: u32 = @intFromBool(words[1][0] > words[0][0]);
        return .{ @bitCast(words[r][0]), @bitCast(words[r][1]), r };
    }
};

pub fn same(a: A, b: A) !bool {
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b) or !std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    for ([_]A{ a, b }) |x| try mlx.check(mlx.mlx_array_eval(x));
    const n = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    return std.mem.eql(u8, (mlx.mlx_array_data_uint8(a) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint8(b) orelse return error.NoData)[0..n]);
}

/// Both ranks' models over one pack.
pub fn Pair(comptime P: type) type {
    return struct {
        const Self = @This();
        arena: std.heap.ArenaAllocator,
        td: testing.TmpDir,
        parsed: abi.Parsed = .{},
        ranks: [2]*P.Model = undefined,

        pub fn open(self: *Self, comptime pack: anytype, with_drafter: bool) !void {
            // `Group` runs a call as the graph is built.
            P.early.eager_link = true;
            self.* = .{ .arena = .init(testing.allocator), .td = testing.tmpDir(.{}) };
            errdefer self.arena.deinit();
            errdefer self.td.cleanup();
            const files: []const kit.sdk.fixture.File = try pack(self.arena.allocator(), 7);
            for (files) |f| if (std.fs.path.dirname(f.name)) |sub| try self.td.dir.createDirPath(testing.io, sub);
            for (files) |f| try self.td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
            var path: [std.fs.max_path_bytes]u8 = undefined;
            const dir = path[0..try self.td.dir.realPath(testing.io, &path)];
            const mem: kit.sdk.fixture.MemDir = .{ .files = files };
            const pd = mem.packDir();
            try testing.expect(P.config.parse(&pd, .of(files[0].bytes), .{}, null, false, &self.parsed).isOk());
            errdefer P.config.freeParsed(&self.parsed);
            self.parsed.spec.native_stages = if (with_drafter) P.config.of(&self.parsed).dsparkStages() else 0;
            var made: usize = 0;
            errdefer for (self.ranks[0..made]) |m| P.unload(m);
            for (&self.ranks, 0..) |*m, r| {
                P.dist.* = Group.ops(@intCast(r));
                const ctx: abi.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &self.parsed };
                m.* = try P.load(&ctx, mlx.gpuStream(), @intCast(r));
                m.*.mdl.span = 32;
                made += 1;
            }
        }

        pub fn close(self: *Self) void {
            P.early.eager_link = false;
            for (self.ranks) |m| P.unload(m);
            Group.leave();
            P.config.freeParsed(&self.parsed);
            self.td.cleanup();
            self.arena.deinit();
        }

        /// The head's copy in 4 bits, also where a full Mac left it out or a test let go of it. Beside the pack's own weights a load keeps no more of the
        /// 8-bit codes than their scales and biases, so the codes are made again as the load made them.
        pub fn copyHead(m: *P.Model) !void {
            const part = &m.mdl.head_part;
            if (part.upper != null) return;
            var sc = dsv41.Scope.init(testing.allocator, m.mdl.s);
            defer sc.deinit();
            const own: ?A = if (part.own) |o| o.w else null;
            var lin = part.lin;
            if (lin.w.ctx == null) {
                var made = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(made);
                try mlx.check(mlx.mlx_quantize(&made, own orelse return error.Declined, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, sc.s));
                var o = mlx.mlx_array_new();
                lin.w = try sc.res(mlx.mlx_vector_array_get(&o, made, 0), &o);
            }
            part.upper = try dkern.head4.Upper.of(m.mdl, &lin, own) orelse return error.Declined;
        }

        /// The ranks' word behind their loads, that their heads share their floors.
        pub fn share(self: *Self) !void {
            for (self.ranks, 0..) |m, r| {
                P.dist.* = Group.ops(@intCast(r));
                try copyHead(m);
                var out: abi.Verdict = .ok;
                try P.share(m, &out);
                try testing.expect(out.isOk());
                if (!m.mdl.head_part.shares) return error.MlxWithoutThePatch;
            }
            Group.floors = true;
        }

        /// Behind the loads rank `rank` says `word` and the other what it can. Twice: the first rank meets the other's word in the second pass.
        pub fn shareUnlike(self: *Self, rank: usize, word: P.Floors) !void {
            for (0..2) |_| for (self.ranks, 0..) |m, r| {
                Group.begin(r);
                P.dist.* = Group.ops(@intCast(r));
                var out: abi.Verdict = .ok;
                try P.shareAs(m, if (r == rank) word else .shared, &out);
                try testing.expect(out.isOk());
            };
        }

        /// Runs `program` once, both ranks together (`Group.Live`), on `where`. `settle` runs one as often as it has collectives, too long for many rounds.
        pub fn live(self: *Self, program: anytype, where: mlx.mlx_device_type) !void {
            const Live = Group.Live;
            // What a load left to this thread's stream no other thread can run.
            for (self.ranks) |m| for (m.mdl.owned.items) |x| try mlx.check(mlx.mlx_array_eval(x));
            const was = self.ranks[0].s;
            defer for (self.ranks) |m| {
                m.s = was;
                m.mdl.s = was;
            };
            for (0..2) |r| Group.begin(r);
            Live.holder.store(0, .release);
            Live.failed = @splat(null);
            for (&Live.over) |*o| o.store(false, .release);
            var threads: [2]std.Thread = undefined;
            for (&threads, self.ranks, 0..) |*t, m, r| t.* = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, Live.thread, .{ P, program, r, m, where });
            for (threads) |t| t.join();
            for (Live.failed, 0..) |e, r| if (e) |x| if (x != error.RanksPart) {
                std.debug.print("rank {d} failed with {t}\n", .{ r, x });
                return x;
            };
            for (Live.failed) |e| if (e) |x| return x;
            try testing.expectEqual(Group.parts[0].items.len, Group.parts[1].items.len);
        }

        /// Runs `program` (`run(rank, model)`) on both ranks until no collective's part changes.
        pub fn settle(self: *Self, program: anytype) !void {
            var passes: usize = 2;
            var pass: usize = 0;
            while (pass < passes) : (pass += 1) {
                for (self.ranks, 0..) |m, r| {
                    Group.begin(r);
                    try program.run(r, m);
                }
                if (pass > 0 and try Group.settled()) break;
                passes = @max(passes, Group.parts[0].items.len + 2);
            }
            try testing.expect(try Group.settled());
            try testing.expectEqual(Group.parts[0].items.len, Group.parts[1].items.len);
        }
    };
}

/// Both ranks must agree byte for byte, and a batched row must keep its bytes beside another request.
pub fn run(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, false);
    defer pair.close();
    try checkWidths(P, &pair);
    var prompt: [97]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
    // A prompt of three narrow spans (so its wide layers split their rows) and two steps after it; a second request alone;
    // then that request again in two more slots, two steps beside the first one's, in either order, and two beside the lone one's.
    var logits: [2][12]A = @splat(@splat(.{ .ctx = null }));
    defer for (logits) |row| for (row) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    const Program = struct {
        prompt: []const u32,
        logits: *[2][12]A,

        fn run(p: @This(), r: usize, m: *P.Model) !void {
            for (&p.logits[r], 0..) |*o, step| {
                if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
                const n: u32 = @intCast(p.prompt.len);
                o.* = try switch (step) {
                    0 => P.forward(m, 1, p.prompt, 0, .last_row, null),
                    1, 2 => P.forward(m, 1, &.{@intCast(step)}, n + step - 1, .last_row, null),
                    3, 6, 9 => P.forward(m, @intCast(step), p.prompt[2..7], 0, .last_row, null),
                    4, 5 => P.forward(m, 3, &.{@intCast(step)}, 5 + step - 4, .last_row, null),
                    7 => P.together(m, &.{ 6, 1 }, &.{ 4, 3 }, .last_row),
                    8 => P.together(m, &.{ 1, 6 }, &.{ 4, 5 }, .last_row),
                    10 => P.together(m, &.{ 9, 3 }, &.{ 4, 6 }, .last_row),
                    else => P.together(m, &.{ 3, 9 }, &.{ 7, 5 }, .last_row),
                };
                try mlx.check(mlx.mlx_array_eval(o.*));
            }
        }
    };
    try pair.settle(Program{ .prompt = &prompt, .logits = &logits });
    for (logits[0], logits[1]) |a, b| try testing.expect(try same(a, b));
    var apart: Apart = .{};
    for ([_]usize{ 4, 5 }, [_][2]usize{ .{ 7, 10 }, .{ 8, 11 } }, [_]usize{ 0, 1 }) |alone, batched, at| {
        const width: usize = @intCast(mlx.getShape(logits[0][alone])[1]);
        const lone = mlx.mlx_array_data_float32(logits[0][alone]).?[0..width];
        var rows: [2][]const f32 = undefined;
        for (&rows, batched) |*row, k| row.* = mlx.mlx_array_data_float32(logits[0][k]).?[at * width ..][0..width];
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(rows[0]), std.mem.sliceAsBytes(rows[1]));
        try apart.add(lone, rows[0]);
    }
    apart.print("pair");
}

/// Settle each width separately so replay only has to converge over one step's collectives.
fn checkWidths(comptime P: type, pair: *Pair(P)) !void {
    const Program = struct {
        n: usize,
        logits: [2]A = @splat(.{ .ctx = null }),

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            var slots: [16]u32 = undefined;
            var ids: [16]u32 = undefined;
            for (0..p.n) |i| {
                slots[i] = @intCast(100 + i);
                ids[i] = @intCast(i * 13 + 3);
                _ = try P.start(m, slots[i]);
            }
            defer for (slots[0..p.n]) |slot| P.table.release_slot.?(m, slot);
            const y = try P.together(m, slots[0..p.n], ids[0..p.n], .last_row);
            if (p.logits[r].ctx != null) _ = mlx.mlx_array_free(p.logits[r]);
            p.logits[r] = y;
        }
    };
    for (2..17) |n| {
        var p: Program = .{ .n = n };
        defer for (p.logits) |y| {
            if (y.ctx != null) _ = mlx.mlx_array_free(y);
        };
        try pair.settle(&p);
        try testing.expectEqual(@as(c_int, @intCast(n)), mlx.getShape(p.logits[0])[0]);
        try testing.expect(try same(p.logits[0], p.logits[1]));
    }
}

fn bestToken(logits: A) !u32 {
    return (try bestTokens(logits))[0];
}

/// Each row's first best token; zeros past the last row.
fn bestTokens(logits: A) ![4]u32 {
    defer _ = mlx.mlx_array_free(logits);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_argmax_axis(&ids, logits, -1, false, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(ids));
    var out: [4]u32 = @splat(0);
    const n = mlx.mlx_array_size(ids);
    @memcpy(out[0..n], (mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n]);
    return out;
}

/// One request by draft rounds on both ranks: the drafter's own blocks and a copy of the host's that goes wrong. Every rank
/// ends every round on the same tokens and its own state, whether the drafts were submitted ahead or not, and whatever
/// the drafts are that a round refuses.
pub fn drafts(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const Program = struct {
        const steps = 9;
        prompt: [97]u32,
        /// The run whose rounds this one repeats split, with other drafts past the kept ones.
        was: ?*const @This() = null,
        plain: [2][steps]u32 = undefined,
        /// The drafting request's state after each round.
        left: [2][5]u64 = undefined,
        rounds: [2][5]abi.Round = undefined,
        ids: [2][5][3]u32 = undefined,
        /// A split round's picks, a row each.
        best: [2][5][4]u32 = undefined,
        /// Whether a round finds the drafts the one before it submitted. A copied round has none after it.
        ahead: bool = false,

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            const n: u32 = p.prompt.len;
            m.ahead.clear();
            const mine = &p.plain[r];
            mine[0] = try bestToken(try P.forward(m, 1, &p.prompt, 0, .last_row, null));
            for (1..steps) |t| mine[t] = try bestToken(try P.forward(m, 1, mine[t - 1 ..][0..1], n + t - 1, .last_row, null));
            var t1 = try bestToken(try P.forward(m, 2, &p.prompt, 0, .last_row, null));
            var pos = n;
            for (&p.rounds[r], 0..) |*o, k| {
                // Tokens of the plain steps where there are any, then one that is not.
                const t = pos - n;
                const copy: []const u32 = if (k == 1 and t + 2 < steps) &.{ mine[t + 1], (mine[t + 2] + 1) % 256 } else &.{};
                var f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{t1}), .slots = .of(&.{2}), .positions = .of(&.{pos}), .accept_cap = 3, .draft_ids = .of(copy) };
                var out: abi.ForwardOut = .{};
                if (p.was) |was| {
                    o.* = was.rounds[r][k];
                    var ids = was.ids[r][k];
                    for (ids[o.accepted..]) |*id| id.* = (id.* + 9) % 256;
                    f.mode = .verify;
                    f.draft_ids = .of(ids[0 .. o.rows - 1]);
                    try testing.expect(P.drafter.verify.?(m, &f, &out).isOk());
                    p.best[r][k] = try bestTokens(.{ .ctx = out.logits.ctx });
                    try testing.expectEqual(o.rows, out.round.n);
                    try testing.expect(P.drafter.finish.?(m, o.accepted, &out).isOk());
                    try testing.expectEqual(o.position, out.round.position);
                } else {
                    const v = P.drafter.step(m, &f, &out);
                    if (!v.isOk()) {
                        std.debug.print("rank {d}: {s}\n", .{ r, v.why.slice() });
                        return error.Round;
                    }
                    o.* = out.round;
                    p.ids[r][k] = P.last_block.ids[0..3].*;
                    try testing.expectEqual(@as(usize, if (k != 1) 1 else 0), m.ahead.n);
                }
                if (!p.ahead) m.ahead.clear();
                p.left[r][k] = try digest(m.mdl, m.slots.get(2).?);
                t1 = o.next_token;
                pos = @intCast(o.position);
            }
        }
    };
    var p: Program = .{ .prompt = undefined };
    for (&p.prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
    try pair.settle(&p);
    try testing.expectEqualSlices(u32, &p.plain[0], &p.plain[1]);
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(testing.allocator);
    for (p.rounds[0], p.rounds[1]) |a, b| {
        try testing.expectEqual(a, b);
        try tokens.appendSlice(testing.allocator, a.tokens[0..a.n]);
        std.debug.print("PAIR DRAFTS {d} of {d} kept\n", .{ a.accepted, a.rows - 1 });
    }
    const followed = @min(tokens.items.len, p.plain[0].len);
    std.debug.print("PAIR DRAFTS the first {d} of {d} tokens are the plain steps'\n", .{ std.mem.findDiff(u32, tokens.items[0..followed], p.plain[0][0..followed]) orelse followed, followed });
    var early: Program = .{ .prompt = p.prompt, .ahead = true };
    try pair.settle(&early);
    try testing.expectEqualDeep(p.rounds, early.rounds);
    try testing.expectEqual(p.left, early.left);
    if (comptime P.early.hooked) try startSteps(P, &pair, &p.prompt);
    var split: Program = .{ .prompt = p.prompt, .was = &p };
    try pair.settle(&split);
    try testing.expectEqual(p.left, split.left);
    for (p.rounds, split.best) |rounds, bests| for (rounds, bests) |o, best| {
        try testing.expectEqualSlices(u32, o.tokens[1..o.n], best[0..o.accepted]);
        try testing.expectEqual(o.next_token, best[o.accepted]);
    };
    // Plain steps together, then a round: the drafter's windows are written late, on both ranks alike.
    const Late = struct {
        prompt: []const u32,
        rounds: [2][2]abi.Round = undefined,
        left: [2][2]u64 = undefined,

        fn run(o: *@This(), r: usize, m: *P.Model) !void {
            m.ahead.clear();
            defer m.ahead.clear();
            const slots = [_]u32{ 1, 2 };
            var at: [2]u32 = .{ 5, 9 };
            for (slots, at) |slot, n| _ = mlx.mlx_array_free(try P.forward(m, slot, o.prompt[0..n], 0, .last_row, null));
            for (0..3) |t| _ = mlx.mlx_array_free(try P.together(m, &slots, o.prompt[20 + 2 * t ..][0..2], .last_row));
            var fs: [2]abi.Forward = undefined;
            for (&fs, &at, 0..) |*f, *n, i| {
                n.* += 3;
                f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(o.prompt[30 + i ..][0..1]), .slots = .of(slots[i..][0..1]), .positions = .of(at[i..][0..1]), .accept_cap = 3, .settles_round = true };
            }
            var outs: [2]abi.ForwardOut = @splat(.{});
            try testing.expect(P.drafter.step_group.?(m, &fs, &outs, 2).isOk());
            for (outs, slots, 0..) |out, slot, i| {
                o.rounds[r][i] = out.round;
                o.left[r][i] = try digest(m.mdl, m.slots.get(slot).?);
            }
        }
    };
    var late: Late = .{ .prompt = &p.prompt };
    try pair.settle(&late);
    try testing.expectEqualDeep(late.rounds[0], late.rounds[1]);
    for (late.rounds[0]) |o| try testing.expectEqual(4, o.rows);
}

/// Plain steps as rounds, layer 0 of each submitted behind the one before: the tokens and the state of the plain steps, also
/// where the early layer is for another token than the one that comes, or another request runs in between.
fn startSteps(comptime P: type, pair: *Pair(P), prompt: []const u32) !void {
    const Program = struct {
        const steps = 12;
        prompt: []const u32,
        on: bool,
        ids: [2][steps]u32 = undefined,
        left: [2][steps]u64 = undefined,
        count: [2]P.early.Tally.Count = undefined,

        fn run(o: *@This(), r: usize, m: *P.Model) !void {
            P.early.set(o.on);
            defer P.early.set(true);
            const n: u32 = @intCast(o.prompt.len);
            for ([_]u32{ 1, 2 }) |slot| _ = mlx.mlx_array_free(try P.forward(m, slot, o.prompt, 0, .last_row, null));
            var id: u32 = 5;
            for (0..steps) |t| {
                // The token the step before did not pick.
                if (t == 4) id = (id + 9) % 96;
                if (t == 7) _ = mlx.mlx_array_free(try P.forward(m, 2, &.{3}, n, .last_row, null));
                const pos: u32 = n + @as(u32, @intCast(t));
                const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{1}), .positions = .of(&.{pos}), .accept_cap = 0 };
                var out: abi.ForwardOut = .{};
                if (!o.on) {
                    const logits = try P.forward(m, 1, &.{id}, pos, .last_row, null);
                    defer _ = mlx.mlx_array_free(logits);
                    var best = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(best);
                    try mlx.check(mlx.mlx_argmax_axis(&best, logits, -1, false, mlx.gpuStream()));
                    try mlx.check(mlx.mlx_array_eval(best));
                    id = (mlx.mlx_array_data_uint32(best) orelse return error.NoData)[0];
                } else {
                    try testing.expect(P.drafter.step(m, &f, &out).isOk());
                    try testing.expectEqual(pos + 1, out.round.position);
                    id = out.round.next_token;
                }
                o.ids[r][t] = id;
                o.left[r][t] = try digest(m.mdl, m.slots.get(1).?);
            }
            o.count[r] = m.slots.get(1).?.tally.step;
        }
    };
    var want: Program = .{ .prompt = prompt, .on = false };
    try pair.settle(&want);
    var got: Program = .{ .prompt = prompt, .on = true };
    try pair.settle(&got);
    try testing.expectEqual(want.ids, got.ids);
    try testing.expectEqual(want.left, got.left);
    // Not the first step, not the changed token; the other request is a plain forward and lets the early layer go.
    for (want.count, got.count) |off, on| {
        try testing.expectEqualDeep(P.early.Tally.Count{}, off);
        try testing.expectEqualDeep(P.early.Tally.Count{ .ran = Program.steps, .begun = Program.steps, .taken = Program.steps - 3 }, on);
    }
}

/// A round of one row, as a server without `plain_rounds` asks for a reply's last token: its picks and its state are a plain step's. It writes its row
/// into the drafter's windows at once, where that step lets the row wait, so the states are compared with every row written. They are equal in exact
/// arithmetic, and within `near` on the chip, whose products of one and of several rows round apart. A round for another token must show in every window.
pub fn oneRow(comptime P: type, comptime pack: anytype) !void {
    if (comptime !answered) {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    }
    // Rounding moves a part by up to 0.20 (eight seeds of `Arithmetic.rounded`), a round for another token moves every window by 0.50 or more.
    const near = 0.3;
    const how: Arithmetic = if (answered) .exact else .metal;
    how.begin();
    defer Arithmetic.end();
    how.form(0);
    defer if (comptime answered) answers.forget();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    P.early.set(false);
    defer P.early.set(true);
    const Program = struct {
        /// The small pack's window.
        const steps = 8;
        picks: [2][3][steps]u32 = undefined,

        /// Slot 1 goes on by forwards, 2 by rounds, 3 by rounds of which the last is for another token. A forward ends each.
        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            var prompt: [97]u32 = undefined;
            for (&prompt, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            m.ahead.clear();
            for (&p.picks[r], [_]u32{ 1, 2, 3 }) |*mine, slot| {
                _ = mlx.mlx_array_free(try P.forward(m, slot, &prompt, 0, .last_row, null));
                for (mine, 0..) |*best, t| {
                    // Slot 1's picks, once another token.
                    var id = if (t == 0) 5 else p.picks[r][0][t - 1];
                    if (t == 4 or (slot == 3 and t == steps - 2)) id = (id + 9) % 96;
                    const pos: u32 = @intCast(prompt.len + t);
                    if (slot == 1 or t == steps - 1) {
                        best.* = try bestToken(try P.forward(m, slot, &.{id}, pos, .last_row, null));
                        continue;
                    }
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{slot}), .positions = .of(&.{pos}), .accept_cap = 0 };
                    var out: abi.ForwardOut = .{};
                    try testing.expect(P.drafter.step(m, &f, &out).isOk());
                    try testing.expectEqual(pos + 1, out.round.position);
                    best.* = out.round.next_token;
                }
            }
        }
    };
    var p: Program = .{};
    try pair.settle(&p);
    try testing.expectEqual(p.picks[0], p.picks[1]);
    try testing.expectEqual(p.picks[0][0], p.picks[0][1]);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for (pair.ranks) |m| {
        var parts: [3]std.ArrayList(Part) = @splat(.empty);
        for (&parts, [_]u32{ 1, 2, 3 }, [_]usize{ Program.steps, 1, 1 }) |*to, slot, late| {
            const st = m.slots.get(slot).?;
            try testing.expectEqual(late, st.late.items.len);
            try testing.expectEqualSlices(u32, if (slot == 3) st.hist.items else m.slots.get(1).?.hist.items, st.hist.items);
            try dspark.catchUp(m.mdl, std.heap.c_allocator, &.{st});
            try stateParts(arena.allocator(), to, "left", m.mdl, st);
        }
        const far = try furthestRide(parts[0].items, parts[1].items);
        var wrong: f64 = std.math.inf(f64);
        for (parts[0].items, parts[2].items) |x, y| {
            if (std.mem.indexOf(u8, x.name, "window") != null or std.mem.indexOf(u8, x.name, "drafter") != null) wrong = @min(wrong, try gapOf(x.x, y.x));
        }
        std.debug.print("ONE ROW: a round leaves a part at most {d:.7} from a plain step's, one for another token every window at least {d:.3}\n", .{ far, wrong });
        try testing.expect(far <= if (how == .exact) 0 else near);
        if (wrong <= near) return error.FaultNotSeen;
    }
    if (comptime answered) try testing.expectEqual(0, answers.strangers);
}

/// Whether a lone row's steps split and start as wider ones do.
pub fn widerLaunches(on: bool) void {
    dsv41.hc_splits.last = on;
    dsv41.lone_start.off = on;
}

/// What ran of a lone row's own order and start since `forgetLone`.
pub fn loneRan() [4]usize {
    return dsv41.hc_splits.moved ++ dsv41.lone_start.ran;
}

pub fn forgetLone() void {
    dsv41.hc_splits.moved = @splat(0);
    dsv41.lone_start.ran = @splat(0);
}

/// Three plain steps of one request behind a short prompt.
fn PlainSteps(comptime P: type) type {
    return struct {
        const steps = 3;
        const prompt = [_]u32{ 11, 48, 85, 26, 63, 4, 41 };
        /// Greedy steps as the host's rounds without drafts, the first layers of each submitted early.
        early: bool = false,
        /// The launches of wider steps, which the steps are compared with.
        wider: bool = false,
        /// The steps' collectives run on the CPU's stream, where the arrays of both ranks' sums cross. What crossed inside the launches.
        crosses: bool = false,
        crossed: [2][2]u64 = @splat(@splat(0)),
        logits: [2][steps]A = @splat(@splat(.{ .ctx = null })),
        ids: [2][steps]u32 = @splat(@splat(0)),
        left: [2][steps]u64 = undefined,
        sums: usize = 0,
        gathers: usize = 0,

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            widerLaunches(p.wider);
            defer widerLaunches(false);
            _ = mlx.mlx_array_free(try P.forward(m, 1, &prompt, 0, .last_row, null));
            defer P.table.release_slot.?(m, 1);
            P.early.set(p.early);
            defer P.early.set(true);
            if (p.crosses) {
                Group.cpu = mlx.mlx_default_cpu_stream_new();
                Group.crosses = true;
                P.early.eager_link = false;
            }
            defer if (p.crosses) {
                P.early.eager_link = true;
                Group.crosses = false;
                _ = mlx.mlx_stream_free(Group.cpu.?);
                Group.cpu = null;
            };
            const was = inside.counts() orelse .{ 0, 0 };
            defer if (inside.counts()) |now| {
                p.crossed[r] = .{ now[0] - was[0], now[1] - was[1] };
            };
            const before = Group.calls[r].items.len;
            var id: u32 = 5;
            for (&p.logits[r], &p.ids[r], &p.left[r], 0..) |*o, *next, *left, t| {
                const pos: u32 = @intCast(prompt.len + t);
                if (p.early) {
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{1}), .positions = .of(&.{pos}), .accept_cap = 0 };
                    var out: abi.ForwardOut = .{};
                    try testing.expect(P.drafter.step(m, &f, &out).isOk());
                    id = out.round.next_token;
                } else {
                    const y = try P.forward(m, 1, &.{id}, pos, .last_row, null);
                    dsv41.hold(o, y);
                    _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_array_eval(o.*));
                    id = (id * 7 + 3) % 96;
                }
                next.* = id;
                left.* = try digest(m.mdl, m.slots.get(1).?);
            }
            const mine = Group.calls[r].items[before..];
            p.sums = std.mem.countScalar(u8, mine, 'S');
            p.gathers = mine.len - p.sums;
        }

        fn free(p: *@This()) void {
            for (&p.logits) |*row| for (row) |*y| dsv41.hold(y, .{ .ctx = null });
        }

        fn alike(p: *const @This(), o: *const @This()) !bool {
            if (!p.early) for (p.logits, o.logits) |a, b| for (a, b) |x, y| if (!try same(x, y)) return false;
            return std.meta.eql(p.ids, o.ids) and std.meta.eql(p.left, o.left);
        }
    };
}

/// A lone row's steps with both hc splits out of the way of the link's sums and with the short start: the logits, state and link calls of
/// steps launched as wider ones, also where the steps begin early. Steps of two rows keep their launches.
pub fn loneSteps(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    for ([_]bool{ false, true }) |early| {
        // Without `plain_rounds` no step begins early, and the last token's round runs the batch's launches.
        if (early and !P.early.hooked) continue;
        forgetLone();
        var want: PlainSteps(P) = .{ .early = early, .wider = true };
        defer want.free();
        try pair.settle(&want);
        for (loneRan()) |n| try testing.expectEqual(0, n);
        var got: PlainSteps(P) = .{ .early = early };
        defer got.free();
        try pair.settle(&got);
        // Only a step begun early takes its token on the GPU.
        for (loneRan(), 0..) |n, i| try testing.expectEqual(early or i < 3, n > 0);
        try testing.expect(try got.alike(&want));
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
        try testing.expectEqual(want.sums, got.sums);
        try testing.expectEqual(want.gathers, got.gathers);
    }
    const Two = struct {
        fn run(_: *@This(), _: usize, m: *P.Model) !void {
            for ([_]u32{ 1, 2 }) |s| _ = try P.start(m, s);
            defer for ([_]u32{ 1, 2 }) |s| P.table.release_slot.?(m, s);
            const y = try P.together(m, &.{ 1, 2 }, &.{ 4, 6 }, .last_row);
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_array_eval(y));
        }
    };
    forgetLone();
    var two: Two = .{};
    try pair.settle(&two);
    for (loneRan()) |n| try testing.expectEqual(0, n);
}

/// The layers whose launches leave the wait for their sums to MLX (`Scope.patient`), in `cold` steps that begin at layer 0 and `taken` ones that go
/// on behind `begun` layers: those up to the last table's, unless the rows come late.
pub fn patient(mdl: *const dsv41.Dsv41Model, cold: usize, taken: usize, begun: usize) usize {
    const e = mdl.engrams;
    if (e.len == 0) return 0;
    const last = e[e.len - 1].layer;
    return cold * last + if (e[0].layer < begun) 0 else taken * (last - begun);
}

/// A lone row's steps over a link on the CPU's stream, on the launches that ring and wait themselves: the logits, state and link calls of
/// MLX's launches. Every sum is rung for so on both ranks, and waited for but in the layers of `patient`. So are the floors of the head's halves, one a
/// greedy step, on either way.
pub fn crossing(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    try inside_test.needFastFences();
    if (inside.counts() == null) return error.MlxWithoutThePatch;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    try pair.share();
    defer inside_test.Way.both.set();
    for ([_]bool{ false, true }) |early| {
        (inside_test.Way{}).set();
        var want: PlainSteps(P) = .{ .early = early, .crosses = true };
        defer want.free();
        try pair.settle(&want);
        inside_test.Way.both.set();
        var got: PlainSteps(P) = .{ .early = early, .crosses = true };
        defer got.free();
        try pair.settle(&got);
        try testing.expect(try got.alike(&want));
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
        try testing.expectEqual(want.sums, got.sums);
        try testing.expectEqual(want.gathers, got.gathers);
        // Three steps, and the layers of a fourth that nobody takes.
        const mdl = pair.ranks[0].mdl;
        const steps = PlainSteps(P).steps;
        const begun = if (early) dsv41.aheadLayers(mdl) else 0;
        const sums: u64 = 2 * (steps * mdl.n_layers + begun);
        const cold: usize = if (early) 1 else steps;
        const waited = sums - 2 * patient(mdl, cold, steps - cold, begun);
        for (want.crossed, got.crossed) |w, g| {
            const floors: u64 = if (early) steps else 0;
            try testing.expectEqual([2]u64{ floors, floors }, w);
            try testing.expectEqual([2]u64{ waited + floors, sums + floors }, g);
        }
    }
}

/// A row alone on a pack with the release's Engram projections, each rank half of them and four layers handed over at once: the
/// logits and state of a pair that projects them whole and hands over each layer, with a gather a table more and the same sums,
/// also where the steps begin early. A rank that takes the other's half must show.
pub fn engramSteps(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const Program = PlainSteps(P);
    var halves: [2][2]dsv41.Lin = undefined;
    for (pair.ranks, &halves) |m, *mine| {
        try testing.expectEqual(4, m.mdl.stride);
        m.mdl.stride = 1;
        try testing.expectEqual(2, m.mdl.engrams.len);
        for (m.mdl.engrams, mine) |*e, *h| {
            h.* = e.half orelse return error.NotHalved;
            e.half = null;
        }
    }
    var want: Program = .{};
    defer want.free();
    try pair.settle(&want);
    var want_early: Program = .{ .early = true };
    try pair.settle(&want_early);
    for (pair.ranks, halves) |m, mine| {
        m.mdl.stride = 4;
        for (m.mdl.engrams, mine) |*e, h| e.half = h;
    }
    var got: Program = .{};
    defer got.free();
    try pair.settle(&got);
    try testing.expect(try got.alike(&want));
    try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    try testing.expectEqual(want.sums, got.sums);
    try testing.expectEqual(want.gathers + 2 * Program.steps, got.gathers);
    var early: Program = .{ .early = true };
    try pair.settle(&early);
    try testing.expect(try early.alike(&want_early));
    try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    // Where steps begin early, the last one begins the first table's layer once more.
    try testing.expect(dsv41.aheadLayers(pair.ranks[0].mdl) > pair.ranks[0].mdl.engrams[0].layer);
    try testing.expectEqual(want_early.gathers + 2 * Program.steps + @intFromBool(P.early.hooked), early.gathers);
    for ([_]usize{ 2, 3, 5, 8, 9 }) |rows| try fewRows(P, &pair, halves, rows);
    const e = &pair.ranks[1].mdl.engrams[1];
    e.half = halves[0][1];
    defer e.half = halves[1][1];
    var bad: Program = .{};
    defer bad.free();
    try pair.settle(&bad);
    if (try bad.alike(&want)) return error.FaultNotSeen;
}

/// Steps of `rows` requests and rounds of one request's `rows` rows, by pairs that halve the Engram projections, that hand over
/// four layers at once, and that do neither:
/// the same logits and states, a gather a table more up to eight rows and none past them, in one order on both ranks. The
/// steps start from empty states, so that a replay has few collectives to settle.
fn fewRows(comptime P: type, pair: *Pair(P), halves: [2][2]dsv41.Lin, rows: usize) !void {
    const Program = struct {
        rows: usize,
        /// Rounds of one request, else steps of many.
        rounds: bool,
        logits: [2][2]A = @splat(@splat(.{ .ctx = null })),
        left: [2][2][9]u64 = @splat(@splat(@splat(0))),
        sums: usize = 0,
        gathers: usize = 0,

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            m.ahead.clear();
            defer m.ahead.clear();
            var ids: [16]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            const slots = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
            const n = if (p.rounds) 1 else p.rows;
            if (p.rounds) _ = mlx.mlx_array_free(try P.forward(m, 1, ids[0..1], 0, .last_row, null)) else for (slots[0..n]) |s| {
                _ = try P.start(m, s);
            }
            defer for (slots[0..n]) |s| P.table.release_slot.?(m, s);
            const before = Group.calls[r].items.len;
            for (&p.logits[r], &p.left[r], 0..) |*o, *left, t| {
                const y = if (p.rounds) try p.round(m, ids[1 + t ..]) else try P.together(m, slots[0..n], ids[t..][0..n], .last_row);
                dsv41.hold(o, y);
                _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_array_eval(o.*));
                for (slots[0..n], left[0..n]) |s, *l| l.* = try digest(m.mdl, m.slots.get(s).?);
            }
            const mine = Group.calls[r].items[before..];
            p.sums = std.mem.countScalar(u8, mine, 'S');
            p.gathers = mine.len - p.sums;
        }

        /// A verify of `ids`' first rows, half of the drafts kept: its logits.
        fn round(p: *const @This(), m: *P.Model, ids: []const u32) !A {
            const pos: u32 = @intCast(m.slots.get(1).?.n);
            const f: abi.Forward = .{ .mode = .verify, .rows = 1, .tokens = .of(ids[0..1]), .slots = .of(&.{1}), .positions = .of(&.{pos}), .accept_cap = 15, .draft_ids = .of(ids[1..p.rows]) };
            var out: abi.ForwardOut = .{};
            const v = P.drafter.verify.?(m, &f, &out);
            if (!v.isOk()) {
                std.debug.print("verify: {s}\n", .{v.why.slice()});
                return error.Round;
            }
            const y: A = .{ .ctx = out.logits.ctx };
            try testing.expectEqual(p.rows, out.round.n);
            try testing.expect(P.drafter.finish.?(m, @intCast(p.rows / 2), &out).isOk());
            return y;
        }

        fn free(p: *@This()) void {
            for (&p.logits) |*row| for (row) |*y| dsv41.hold(y, .{ .ctx = null });
        }

        fn alike(p: *const @This(), o: *const @This()) !bool {
            for (p.logits, o.logits) |a, b| for (a, b) |x, y| if (!try same(x, y)) return false;
            return std.meta.eql(p.left, o.left);
        }
    };
    const put = struct {
        fn put(ranks: [2]*P.Model, stride: usize, all: ?[2][2]dsv41.Lin) void {
            for (ranks) |m| m.mdl.stride = stride;
            for (ranks, 0..) |m, r| for (m.mdl.engrams, 0..) |*e, k| {
                e.half = if (all) |h| h[r][k] else null;
            };
        }
    }.put;
    defer put(pair.ranks, 4, halves);
    const halved = rows <= engram_parts.max_rows;
    for ([_]bool{ false, true }) |rounds| {
        errdefer std.debug.print("{d} rows, rounds={}\n", .{ rows, rounds });
        // Whole and each layer; halves; four layers; both; rank 1 with rank 0's half.
        var runs: [5]Program = @splat(.{ .rows = rows, .rounds = rounds });
        defer for (&runs) |*p| p.free();
        for (&runs, [_]usize{ 1, 1, 4, 4, 4 }, [_]?[2][2]dsv41.Lin{ null, halves, null, halves, .{ halves[0], halves[0] } }) |*p, stride, h| {
            put(pair.ranks, stride, h);
            try pair.settle(p);
            try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
        }
        for (runs[1..4], [_]bool{ true, false, true }) |*p, more| {
            try testing.expect(try p.alike(&runs[0]));
            try testing.expectEqual(runs[0].sums, p.sums);
            // Two tables, two steps or rounds.
            try testing.expectEqual(runs[0].gathers + @as(usize, if (more and halved) 4 else 0), p.gathers);
        }
        // A round's request took its first token alone, in halves at any width of the round.
        try testing.expectEqual(!halved and !rounds, try runs[4].alike(&runs[0]));
    }
}

/// The halves of one row and of several on a CPU pair without a model: stand-in layers with the model's two sums each, tables at layers 1 and 6. They
/// give the whole product's words, leave the stream alone and call the link in the declared order, the same on both ranks.
/// A half taken twice shows.
pub fn engramLink() !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    cpuHooks(s);
    defer endCpu();
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(1227);
    const a = try engram_parts.sample(&sc, rnd.random(), 160, 256);
    const b = try engram_parts.sample(&sc, rnd.random(), 160, 256);
    // Other values in each row, so that two rows or halves that change places show.
    var xs: [2][9]A = undefined;
    var ys: [2][9]A = undefined;
    for ([_]*const engram_parts.Sample{ &a, &b }, &xs, &ys) |e, *x, *y| for (x, y, 0..) |*row, *all, i| {
        row.* = try sc.astype(try sc.mul(e.x, try sc.f(1.0 + 0.25 * @as(f32, @floatFromInt(i)))), .bfloat16);
        all.* = try e.l.apply(&sc, row.*);
    };
    var engrams: [2][2]dsv41.EngramLayer = undefined;
    for (&engrams, 0..) |*es, r| for (es, [_]usize{ 1, 6 }, [_]dsv41.Lin{ a.l, b.l }) |*e, li, l| {
        e.layer = li;
        e.wkv = l;
        e.half = (try engram_parts.mine(&sc, &l, r, 2)).?;
        try dsv41.evalAll(&.{ e.half.?.w, e.half.?.s });
    };
    const Run = struct {
        kv: [2]A = @splat(.{ .ctx = null }),
        x: A = .{ .ctx = null },

        fn free(o: *@This()) void {
            for ([_]*A{ &o.kv[0], &o.kv[1], &o.x }) |y| dsv41.hold(y, .{ .ctx = null });
        }

        fn run(o: *@This(), m: *const dsv41.Dsv41Model, rows: [2]A, by: enum { whole, lone, batch }) !void {
            var in = dsv41.Scope.init(testing.allocator, m.s);
            defer in.deinit();
            in.lone = by == .lone;
            var x = try in.ones(&.{ 1, 32 }, .float32);
            for (0..8) |li| {
                for (m.engrams, rows, &o.kv) |*e, row, *kv| if (e.layer == li) {
                    dsv41.hold(kv, try if (by == .batch) batch.engramRows(&in, m, e, row, x) else dsv41.engramWkv(&in, e, row, x));
                    // The gate reads the projection.
                    x = (try in.beside(kv.*, x))[1];
                };
                for (0..2) |_| {
                    const mine = try in.mul(x, try in.f(if (m.tp.rank == 0) 0.375 else 0.625));
                    x = try in.astype(try dsv41.tpDecodeSum(&in, m, mine), .float32);
                    x = try in.mul(x, try in.f(1.0625));
                }
            }
            dsv41.hold(&o.x, x);
        }
    };
    var models: [2]dsv41.Dsv41Model = undefined;
    for (&models, 0..) |*m, r| {
        m.s = s;
        m.act = .bfloat16;
        m.tp = .{ .rank = @intCast(r), .size = 2 };
        m.batch = .{};
    }
    var plain: Run = .{};
    defer plain.free();
    const none = "SSSSSSSSSSSSSSSS";
    const one = "SSGSSSSSSSSSSGSSSS";
    for ([_]struct { by: @typeInfo(@TypeOf(Run.run)).@"fn".param_types[3].?, rows: usize = 1, wrong: bool = false, order: []const u8 }{
        .{ .by = .whole, .order = none },
        .{ .by = .lone, .order = one },
        .{ .by = .lone, .wrong = true, .order = one },
        .{ .by = .batch, .order = one },
        .{ .by = .batch, .rows = 2, .order = one },
        .{ .by = .batch, .rows = 3, .order = one },
        .{ .by = .batch, .rows = 5, .order = one },
        .{ .by = .batch, .rows = 8, .order = one },
        .{ .by = .batch, .rows = 5, .wrong = true, .order = one },
        .{ .by = .batch, .rows = 9, .order = none },
    }) |c| {
        const rows = [2]A{ try sc.concat(xs[0][0..c.rows], 0), try sc.concat(xs[1][0..c.rows], 0) };
        const want = [2]A{ try sc.concat(ys[0][0..c.rows], 0), try sc.concat(ys[1][0..c.rows], 0) };
        for (&models, 0..) |*m, r| m.engrams = &engrams[if (c.wrong) 0 else r];
        var got: [2]Run = .{ .{}, .{} };
        defer for (&got) |*g| g.free();
        for (0..Group.parts[0].items.len + 40) |pass| {
            for (&got, &models, 0..) |*g, *m, r| {
                Group.begin(r);
                try g.run(m, rows, c.by);
                try dsv41.evalAll(&.{ g.x, g.kv[0], g.kv[1] });
            }
            if (pass > 0 and try Group.settled()) break;
        }
        try testing.expect(try Group.settled());
        for (Group.calls) |calls| try testing.expectEqualStrings(c.order, calls.items);
        if (plain.x.ctx == null) dsv41.hold(&plain.x, got[0].x);
        for (got) |g| {
            try testing.expect(try same(plain.x, g.x));
            try testing.expectEqual(!c.wrong, try same(want[0], g.kv[0]) and try same(want[1], g.kv[1]));
        }
        // The same graphs over a link that runs when MLX evaluates it: each call waits for the one before by data.
        const eager = dsv41.clusterHooks().*;
        defer dsv41.clusterHooks().* = eager;
        dsv41.clusterHooks().* = .{ .tp_sum = LazyLink.sum, .tp_gather = LazyLink.gather };
        for (&models) |*m| {
            LazyLink.open(s);
            defer LazyLink.close();
            var g: Run = .{};
            defer g.free();
            try g.run(m, rows, c.by);
            try LazyLink.chained(c.order.len);
        }
    }
}

/// A link that is a lazy node on a stream of its own.
const LazyLink = struct {
    var link: mlx.mlx_stream = undefined;
    var ends: std.ArrayList([2]A) = .empty;

    fn open(s: mlx.mlx_stream) void {
        link = s;
    }

    fn close() void {
        for (ends.items) |e| for (e) |x| {
            _ = mlx.mlx_array_free(x);
        };
        ends.deinit(testing.allocator);
        ends = .empty;
    }

    fn keep(x: A, o: A) !A {
        var e = [2]A{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        for (&e, [_]A{ x, o }) |*h, y| _ = mlx.mlx_array_set(h, y);
        try ends.append(testing.allocator, e);
        return o;
    }

    fn sum(x: A) !A {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&o, x, x, link));
        return keep(x, o);
    }

    fn gather(x: A) !A {
        const two = mlx.mlx_vector_array_new_data(&.{ x, x }, 2);
        defer _ = mlx.mlx_vector_array_free(two);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&o, two, 0, link));
        return keep(x, o);
    }

    fn there(x: A) !bool {
        var y = false;
        try mlx.check(mlx._mlx_array_is_available(&y, x));
        return y;
    }

    /// Making a call's input made the result of the call before it, and no later one.
    fn chained(n: usize) !void {
        try testing.expectEqual(n, ends.items.len);
        for (ends.items, 0..) |e, k| {
            try mlx.check(mlx.mlx_array_eval(e[0]));
            if (k > 0) try testing.expect(try there(ends.items[k - 1][1]));
            try testing.expect(!try there(e[1]));
        }
    }
};

/// A CPU pair with identity embeddings and trunk heads. The Markov head strongly prefers
/// (previous id + 1) % 8. This crosses the shard boundary in both directions. No Metal layers
/// run, but the draft head, collectives, batched verify, history and settle are the plugin's own.
pub fn cpuGroups(comptime P: type) !void {
    return cpuFixture(P, .basic);
}

pub fn cpuFixture(comptime P: type, comptime fixture: enum { basic, mixed, chat, solo }) !void {
    const nd = P.drafter;
    try testing.expect(nd.verify_group != null and nd.finish_group != null and nd.step_group != null);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    Group.cpu = s;
    defer Group.cpu = null;
    defer Group.leave();
    dsv41.clusterHooks().tp_gather = struct {
        fn gather(x: A) !A {
            return Group.combine(x, true);
        }
    }.gather;
    defer dsv41.clusterHooks().* = .{};

    var identity: [8][8]f32 = @splat(@splat(0));
    var markov = identity;
    var map: [8]u32 = undefined;
    for (0..8) |i| {
        identity[i][i] = 1;
        markov[(i + 1) % 8][i] = 8;
        map[i] = @intCast(i);
    }
    const embed = try sc.keep(mlx.mlx_array_new_data(&identity, &[_]c_int{ 8, 8 }, 2, .float32));
    const bias = try sc.keep(mlx.mlx_array_new_data(&markov, &[_]c_int{ 8, 8 }, 2, .float32));
    var models: [2]P.Model = undefined;
    var trunks: [2]dsv41.Dsv41Model = undefined;
    var pair: Pair(P) = undefined;
    for (&models, &trunks, &pair.ranks, 0..) |*m, *mdl, *rank, r| {
        const lo = 4 * r;
        mdl.s = s;
        mdl.cfg = .{ .vocab_size = 8, .hidden_size = 8, .dsv4_hc_mult = 4 };
        mdl.act = .float32;
        mdl.vocab = 8;
        mdl.tp = .{ .rank = @intCast(r), .size = 2 };
        mdl.n_layers = 0;
        mdl.span = dsv41.SPAN;
        mdl.ced_split = null;
        mdl.chunk = null;
        mdl.rider = null;
        mdl.batch = .{};
        mdl.engrams = &.{};
        mdl.hash = .{ .n_layers = 0, .max_ngram = 2, .heads = 1, .pad = 0 };
        mdl.token_map = &map;
        mdl.embed = .{ .w = embed };
        mdl.norm = try sc.ones(&.{8}, .float32);
        mdl.head_part = .{ .lin = .{ .w = try sc.slice(embed, 0, lo, lo + 4) }, .lo = lo, .hi = lo + 4, .rows = 4, .size = 2 };
        mdl.dspark = .{
            .stages = &.{},
            .targets = &.{},
            .block = if (fixture == .chat or fixture == .solo) 5 else 3,
            .heads = .{
                .main_proj = undefined,
                .main_norm = undefined,
                .norm = mdl.norm,
                .embed = embed,
                .head = try sc.slice(bias, 0, lo, lo + 4),
                // Different local confidences. Both ranks must learn from rank zero's.
                .conf = if (r == 0) try sc.zeros(&.{ 1, 16 }, .float32) else try sc.ones(&.{ 1, 16 }, .float32),
            },
        };
        m.* = .{ .cfg = mdl.cfg, .weights = undefined, .mdl = mdl, .s = s };
        rank.* = m;
    }
    defer for (&models) |*m| {
        while (m.slots.count() > 0) {
            var it = m.slots.keyIterator();
            P.table.release_slot.?(m, it.next().?.*);
        }
        m.slots.deinit(std.heap.c_allocator);
    };
    try testing.expectEqual(16, nd.group_width.?(&models[0]));
    const blocked = [_]bool{ true, true, true, false, true, true, true, true };
    const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_));
    if (fixture != .basic) {
        gaps.enableForTest(true);
        defer gaps.enableForTest(false);
        drawn.set(true);
        defer drawn.set(true);
        if (fixture == .solo) return soloDraws(P, &pair, mask);
        if (fixture == .chat) return maskedGroups(P, &pair, mask);
        return drawnGroups(P, &pair, mask);
    }

    const Program = struct {
        const slots = [_]u32{ 91, 4, 17 };
        const starts = [_]u32{ 5, 2, 9 };
        const tokens = [_]u32{ 2, 6, 5 };
        const accepted = [_]u32{ 1, 0, 2 };
        n: u32,
        verified: [2][3]abi.Round = undefined,
        picks: [2][3][4]u32 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            var fs: [3]abi.Forward = undefined;
            var outs: [3]abi.ForwardOut = @splat(.{});
            const n = p.n;
            for (fs[0..n], 0..) |*f, i| {
                const st = try P.start(m, slots[i]);
                st.n = starts[i];
                try st.hist.appendNTimes(st.gpa, 0, st.n);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = .of(tokens[i..][0..1]),
                    .slots = .of(slots[i..][0..1]),
                    .positions = .of(starts[i..][0..1]),
                    .accept_cap = if (i == 1) 2 else 3,
                    .settles_round = true,
                };
            }
            if (n == 3) {
                // Compact the two live drafter slots around a copy that ends at a stop id.
                fs[1].draft_ids = .of(&.{ 7, 3, 5 });
                fs[1].stop_ids = .of(&.{3});
            }
            try testing.expect(nd.verify_group.?(m, &fs, &outs, n).isOk());
            defer freeLogits(outs[0..n]);
            for (outs[0..n], 0..) |o, i| {
                p.verified[rank][i] = o.round;
                const logits: A = .{ .ctx = o.logits.ctx };
                try testing.expectEqualSlices(c_int, &.{ @intCast(o.round.n), 8 }, mlx.getShape(logits));
                var picks = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(picks);
                try mlx.check(mlx.mlx_argmax_axis(&picks, logits, -1, false, m.s));
                try mlx.check(mlx.mlx_array_eval(picks));
                @memcpy(p.picks[rank][i][0..o.round.n], mlx.mlx_array_data_uint32(picks).?[0..o.round.n]);
            }
            // Three shared Markov gathers and exactly one trunk gather.
            try testing.expectEqual(4, Group.parts[rank].items.len);
            try testing.expectEqualSlices(c_int, &.{ 2, 3 }, mlx.getShape(Group.parts[rank].items[0]));
            try testing.expectEqualSlices(c_int, &.{ if (n == 2) 7 else 10, 4 }, mlx.getShape(Group.parts[rank].items[3]));
            try testing.expect(!nd.finish_group.?(m, &.{ 4, 91, 17 }, &accepted, &outs, n).isOk());
            try testing.expect(!nd.finish_group.?(m, &slots, &.{ 1, 4, 2 }, &outs, n).isOk());
            try testing.expect(m.slots.get(slots[0]).?.verify != null);
            try testing.expect(nd.finish_group.?(m, &slots, &accepted, &outs, n).isOk());
            for (outs[0..n], 0..) |o, i| {
                const st = m.slots.get(slots[i]).?;
                try testing.expect(st.verify == null);
                try testing.expectEqual(starts[i] + 1 + accepted[i], o.round.position);
                try testing.expectEqual(o.round.position, st.n);
                try testing.expectEqual(st.n, st.hist.items.len);
                try testing.expectEqualSlices(u32, o.round.tokens[0 .. 1 + accepted[i]], st.hist.items[starts[i]..]);
            }
            try testing.expect(!nd.finish_group.?(m, &slots, &accepted, &outs, n).isOk());
        }
    };
    for ([_]u32{ 2, 3 }) |n| {
        var p: Program = .{ .n = n };
        try pair.settle(&p);
        const want = [_][]const u32{ &.{ 2, 3, 4, 5 }, if (n == 2) &.{ 6, 7, 0 } else &.{ 6, 7 }, &.{ 5, 6, 7, 0 } };
        for (0..n) |i| {
            const a = p.verified[0][i];
            try testing.expectEqualDeep(a, p.verified[1][i]);
            try testing.expectEqualSlices(u32, want[i], a.tokens[0..a.n]);
            try testing.expectEqual(a.n, a.rows);
            for (p.picks) |rank| try testing.expectEqualSlices(u32, want[i], rank[i][0..a.n]);
            const slot = Program.slots[i];
            try testing.expectEqualDeep(models[0].slots.get(slot).?.calib, models[1].slots.get(slot).?.calib);
        }
    }
    try greedyGroups(P, &pair, mask);
    try groupEdges(P, &models[0], mask);
    try @import("gap_test.zig").cpuRounds(P, &pair);
    try aheadRounds(P, &pair, mask);
    try startRounds(P, &pair, mask);
    try drawnSteps(P, &pair);
    try @import("together_test.zig").cpu(P, &pair, mask);
    try sampledGroups(P, &pair, mask);
    try stepRows(P, &pair, mask);
    try timesLast(P, &pair, mask);
    try hostedRounds(P, &pair, mask);
    try timeCrosses();
    try checkPrefixes(P, &pair, true, null);
    try checkPictures(P, &pair);
}

/// The trunk repeats the current token unless the mask forces 3. Check both shards, staggered
/// blocks and the exact positions each rank commits, with just two words per verified row.
fn greedyGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        n: u32,
        mask: abi.Array,
        rounds: [2][most_slots]abi.Round = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            var slots: [most_slots]u32 = undefined;
            var fs: [most_slots]abi.Forward = undefined;
            var outs: [most_slots]abi.ForwardOut = @splat(.{});
            // What the matrix-unit experts allow.
            m.mdl.batch.group_slots = @max(16, p.n);
            m.mdl.batch.round_rows = if (p.n > 16) 384 else 64;
            defer m.mdl.batch.group_slots = 16;
            defer m.mdl.batch.round_rows = 64;
            for (fs[0..p.n], 0..) |*f, i| {
                slots[i] = @intCast(100 + i);
                const st = try P.start(m, slots[i]);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
                // Copies that held once: untried ones do not pay for a row past 128.
                if (p.n > 16) st.copies.observe(16, 5, 5);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = if (i == 0) .of(&.{2}) else .of(&.{6}),
                    .slots = .of(slots[i..][0..1]),
                    .positions = .of(&.{1}),
                    .accept_cap = if (i == 2) 0 else 5,
                    .draft_ids = switch (i) {
                        0, 2 => .{},
                        1 => .of(&.{ 6, 6, 4, 6 }),
                        3 => .of(&.{ 3, 6, 3 }),
                        else => .of(&.{ 6, 6, 6, 6, 6, 6 }),
                    },
                    .stop_ids = if (i == 1) .of(&.{4}) else .{},
                    .suppress_mask = p.mask,
                    .settles_round = true,
                };
            }
            try testing.expectEqual(@max(16, p.n), P.drafter.group_width.?(m));
            try testing.expect(P.drafter.step_group.?(m, &fs, &outs, p.n).isOk());
            try testing.expectEqual(0, m.n_open);
            for (outs[0..p.n], 0..) |o, i| {
                try testing.expect(o.logits.ctx == null and o.draft_probs.ctx == null);
                p.rounds[rank][i] = o.round;
                const st = m.slots.get(slots[i]).?;
                try testing.expect(st.verify == null);
                try testing.expectEqual(o.round.position, st.n);
                try testing.expectEqualSlices(u32, o.round.tokens[0..o.round.n], st.hist.items[1..]);
            }
        }
    };
    for ([_]u32{ 2, 10, 16, 32, 33, 48, 64, 65, 96, 128, 192 }) |n| for ([_]bool{ false, true }) |masked| {
        errdefer std.debug.print("greedy group: {d} requests, masked {}\n", .{ n, masked });
        var p: Program = .{ .n = n, .mask = .{ .ctx = if (masked) mask.ctx else null } };
        try pair.settle(&p);
        var rows: c_int = 0;
        for (p.rounds[0][0..n], p.rounds[1][0..n], 0..) |a, b, i| {
            try testing.expectEqualDeep(a, b);
            // The 10-slot case fits without a cut. With 16 slots the
            // staged 0.5-confidence prefix loses to all copies. Slots 1
            // and 3 take five drafts, then 43 go to the last 12 slots.
            // Past 16 slots the rows are shared: `rows` below checks their sum, this each block's own end.
            const most: u32 = switch (i) {
                0, 3 => 4,
                1 => 3,
                2 => 1,
                else => 6,
            };
            const width: u32 = if (n > 16) shared: {
                try testing.expect(a.rows >= 1 and a.rows <= most);
                break :shared a.rows;
            } else switch (i) {
                0 => if (n == 16) 1 else 4,
                1 => 3,
                2 => 1,
                3 => 4,
                else => if (n < 16) 6 else if (i < 11) 5 else 4,
            };
            const want: u32 = switch (i) {
                0, 3 => @intFromBool(masked and width > 1),
                2 => 0,
                else => if (masked) 0 else width - 1,
            };
            try testing.expectEqual(width, a.rows);
            rows += @intCast(width);
            try testing.expectEqual(want, a.accepted);
            try testing.expectEqual(1 + want, a.n);
            try testing.expectEqual(1 + a.n, a.position);
            try testing.expectEqual(if (i == 0) @as(u32, 2) else 6, a.tokens[0]);
            try testing.expectEqual(if (masked) @as(u32, 3) else a.tokens[0], a.next_token);
            for (a.tokens[1..a.n]) |id| try testing.expectEqual(a.next_token, id);
        }
        if (n == 16) try testing.expectEqual(64, rows);
        if (n > 16) try testing.expect(rows > 128 and rows <= 384);
        for (Group.parts) |parts| {
            // Three gathers of drafts, the trunk's, and three of the next round's drafts. The stages draft less for more than 128 requests.
            const width: usize = @min(3, 384 / n);
            try testing.expectEqual(2 * width + 1, parts.items.len);
            try testing.expectEqualSlices(c_int, &.{ rows, 2 }, mlx.getShape(parts.items[width]));
        }
    };
}

/// A round of `slots`: each brings six copied drafts, or with `copies` off three stage drafts. A request without a state starts at one token.
fn manyRound(comptime P: type, m: *P.Model, mask: abi.Array, slots: []const u32, copies: bool, outs: []abi.ForwardOut) !void {
    m.mdl.batch.group_slots = @max(32, slots.len);
    m.mdl.batch.round_rows = moe_nax.max_rows;
    defer m.mdl.batch.group_slots = 16;
    defer m.mdl.batch.round_rows = 64;
    var at: [most_slots]u32 = undefined;
    var fs: [most_slots]abi.Forward = undefined;
    for (fs[0..slots.len], at[0..slots.len], slots, 0..) |*f, *n, *slot, i| {
        const st = m.slots.get(slot.*) orelse fresh: {
            const new = try P.start(m, slot.*);
            new.n = 1;
            try new.hist.append(new.gpa, 7);
            new.copies.observe(16, 5, 5);
            break :fresh new;
        };
        n.* = @intCast(st.n);
        f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{6}), .slots = .of(slot[0..1]), .positions = .of(n[0..1]), .accept_cap = 6, .draft_ids = .of(&.{ 6, 6, 6, 6, 6, 6 }), .suppress_mask = mask, .settles_round = true };
        if (copies) continue;
        // Three stage drafts of an even chance each, of which the lone request's prices leave one.
        f.draft_ids = .{};
        f.round_ms = .of(&.{ 10, 11, 20, 40 });
        // One request may not draft, so that 16 of them do not end on a step by themselves.
        if (i == 0) f.accept_cap = 0;
    }
    try testing.expect(P.drafter.step_group.?(m, &fs, outs.ptr, @intCast(slots.len)).isOk());
    for (outs[0..slots.len], slots) |o, slot| try testing.expectEqual(o.round.position, m.slots.get(slot).?.n);
}

const many_slots = blk: {
    var s: [most_slots]u32 = undefined;
    for (&s, 0..) |*x, i| x.* = 500 + i;
    break :blk s;
};

/// Both ranks must change width together, only when they know the price and the rule serves this many requests.
fn stepRows(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        n: u32,
        mask: abi.Array,
        price: row_steps.Price,
        copies: bool,
        rows: [2]u32 = @splat(0),
        rounds: [2][most_slots]abi.Round = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            const price = &m.mdl.batch.price;
            price.* = p.price;
            defer price.* = .{};
            for (many_slots) |s| m.drop(s);
            var outs: [most_slots]abi.ForwardOut = @splat(.{});
            try manyRound(P, m, p.mask, many_slots[0..p.n], p.copies, &outs);
            p.rows[rank] = 0;
            for (outs[0..p.n], p.rounds[rank][0..p.n]) |o, *r| {
                r.* = o.round;
                p.rows[rank] += o.round.rows;
            }
            // The round's time waits for the next exchange. A round that made its drafts itself took longer and does not count.
            const least: u32 = if (round_forms.on(.low_steps)) 13 else 17;
            try testing.expectEqual(p.copies and p.n >= least, price.last != null);
            if (price.last) |l| try testing.expect(l.slots == p.n and l.rows == p.rows[rank] and price.word > 0);
        }
    };
    defer round_forms.use(round_forms.all);
    // At 13 to 16 the extra stage drafts fit the same step. Copies at 16 already end there.
    // With no timing history the unpriced policy is the reference.
    var wrong: usize = 0;
    for ([_]struct { u32, bool, bool, u32 }{
        .{ 28, true, true, 192 },  .{ 28, true, false, 196 },
        .{ 16, true, true, 112 },  .{ 16, true, false, 112 },
        .{ 17, true, true, 112 },  .{ 17, true, false, 119 },
        .{ 28, false, true, 64 },  .{ 28, false, false, 55 },
        .{ 16, false, true, 31 },  .{ 16, false, false, 31 },
        .{ 15, false, true, 29 },  .{ 13, false, true, 25 },
        .{ 13, false, false, 25 }, .{ 12, false, true, 23 },
        .{ 48, true, true, 336 },  .{ 48, true, false, 336 },
        .{ 48, false, true, 96 },  .{ 48, false, false, 95 },
        .{ 64, true, true, 384 },  .{ 64, true, false, 384 },
        .{ 64, false, true, 128 }, .{ 64, false, false, 127 },
        // With this price (127 ms at 128 rows, 0.53 ms a row) an even chance pays there: 0.5 x 127 > 0.53 x 112 words. By the constants it ended at 128.
        .{ 96, true, true, 384 },  .{ 96, false, true, 192 },
        .{ 96, false, false, 128 },
        .{ 192, true, true, 384 }, .{ 192, false, true, 192 },
    }) |c| {
        const n, const copies, const known, const old = c;
        for ([_]bool{ true, false }) |low| {
            if (!low and (n < 13 or n >= 17)) continue;
            round_forms.use(if (low) round_forms.all else round_forms.all & ~round_forms.bit(.low_steps));
            const rows = if (low and n >= 13 and n < 17 and known and !copies) 32 else old;
            var p: Program = .{ .n = n, .mask = .{ .ctx = mask.ctx }, .copies = copies, .price = if (known) row_steps.stairs(110, 0.03, 8) else .{} };
            errdefer std.debug.print("{d} requests, copies {}, known {}, low {}: {any} rows\n", .{ n, copies, known, low, p.rows });
            try pair.settle(&p);
            for (p.rounds[0][0..n], p.rounds[1][0..n]) |a, b| try testing.expectEqualDeep(a, b);
            if (p.rows[0] == rows and p.rows[1] == rows) continue;
            std.debug.print("{d} requests, copies {}, known {}, low {}: {any} rows, not {d}\n", .{ n, copies, known, low, p.rows, rows });
            wrong += 1;
        }
    }
    try testing.expectEqual(0, wrong);
    // By hand: a copied draft is kept with 0.964, 52 ms and half a ms a row. Before the price tells, the constants take all drafts up to 384 rows; the
    // price takes those of a place while 0.5 x words / ms stays under 0.964, 0.929, 0.895. Up to 32 requests it only moves the end to a step.
    for ([_]struct { u32, u32, u32 }{ .{ 28, 196, 192 }, .{ 32, 224, 224 }, .{ 48, 336, 144 }, .{ 64, 384, 192 }, .{ 96, 384, 192 }, .{ 192, 384, 384 } }) |c| {
        for ([_]row_steps.Price{ .{}, row_steps.stairs(52, 0.5, 0) }, [_]u32{ c[1], c[2] }) |price, rows| {
            var p: Program = .{ .n = c[0], .mask = .{ .ctx = mask.ctx }, .copies = true, .price = price };
            errdefer std.debug.print("{d} requests, price of {d} rounds: {any} rows, not {d}\n", .{ c[0], price.seen, p.rows, rows });
            try pair.settle(&p);
            for (p.rounds[0][0..p.n], p.rounds[1][0..p.n]) |a, b| try testing.expectEqualDeep(a, b);
            try testing.expectEqual([2]u32{ rows, rows }, p.rows);
        }
    }
}

/// Rounds of many with what comes between them: three requests are cancelled, which the host carries out behind the round they are in, then few write, then
/// many again. Each time is learned once, with its own round's requests and rows, and both ranks end with the price that rank 0's clock gives.
fn timesLast(comptime P: type, pair: *Pair(P), mask: A) !void {
    // Not sure of its steps, so the rounds keep the rule's widths.
    var known = row_steps.stairs(110, 0.03, 8);
    known.doubt = (row_steps.Price{}).doubt;
    const Program = struct {
        mask: abi.Array,
        known: row_steps.Price,
        prices: [2]row_steps.Price = undefined,
        rows: [2][4]usize = undefined,

        /// What the first table's exchange does in front of a round (`EngramFlight`): the trunk here has no layers. Each rank has a clock of its own.
        fn exchange(price: *row_steps.Price, rank: usize) !void {
            price.word = @intCast(11800 + 900 * rank);
            var packet: [8]u8 = @splat(0);
            price.tell(&packet);
            const mine = mlx.mlx_array_new_data(&packet, &.{8}, 1, .uint8);
            defer _ = mlx.mlx_array_free(mine);
            const all = try Group.combine(mine, true);
            defer _ = mlx.mlx_array_free(all);
            try mlx.check(mlx.mlx_array_eval(all));
            price.told(mlx.mlx_array_data_uint8(all).?[0..16]);
        }

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            const price = &m.mdl.batch.price;
            price.* = p.known;
            defer price.* = .{};
            for (many_slots) |s| m.drop(s);
            for ([_][]const u32{ many_slots[0..28], many_slots[3..28], many_slots[3..11], many_slots[3..31] }, &p.rows[rank]) |slots, *rows| {
                if (row_steps.serves(slots.len)) try exchange(price, rank);
                var outs: [32]abi.ForwardOut = @splat(.{});
                try manyRound(P, m, p.mask, slots, true, &outs);
                rows.* = 0;
                for (outs[0..slots.len]) |o| rows.* += o.round.rows;
                // Behind the few the time of the 25 still waits.
                const waits = price.last orelse return error.NotTimed;
                try testing.expectEqual(if (slots.len == 8) 25 else slots.len, waits.slots);
                if (slots.len == 28) for (many_slots[0..3]) |s| P.table.release_slot.?(m, s);
            }
            try exchange(price, rank);
            p.prices[rank] = price.*;
        }
    };
    var p: Program = .{ .mask = .{ .ctx = mask.ctx }, .known = known };
    try pair.settle(&p);
    try testing.expectEqual(p.rows[0], p.rows[1]);
    for ([_]usize{ 28, 25, 28 }, [_]usize{ 0, 1, 3 }) |n, i| known.learn(n, p.rows[0][i], 118);
    for (p.prices) |price| {
        try testing.expect(price.last == null and price.seen == known.seen);
        try testing.expect(std.meta.eql(price.at, known.at) and std.meta.eql(price.doubt, known.doubt));
    }
}

/// The price of a round belongs to the loaded model: the same pack loaded again has none.
pub fn loadsAgain(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    for (0..2) |_| {
        var pair: Pair(P) = undefined;
        try pair.open(pack, true);
        defer pair.close();
        for (pair.ranks) |m| {
            const price = &m.mdl.batch.price;
            try testing.expect(price.seen == 0 and price.last == null);
            price.* = row_steps.stairs(110, 0.03, 8);
            price.ran(28, 97, 118 * std.time.ns_per_ms);
        }
    }
}

/// The first table's exchange, as a round of many requests runs it, hands the time of the round before to the price; one without a price does not.
fn timeCrosses() !void {
    const engram = @import("deepseek_v41/engram.zig");
    const hooks = dsv41.clusterHooks().*;
    defer dsv41.clusterHooks().* = hooks;
    dsv41.clusterHooks().tp_gather = struct {
        fn twice(x: A) anyerror!A {
            const both = mlx.mlx_vector_array_new_data(&[_]A{ x, x }, 2);
            defer _ = mlx.mlx_vector_array_free(both);
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            var o = mlx.mlx_array_new();
            if (mlx.mlx_concatenate_axis(&o, both, 0, s) != 0) return error.Gather;
            return o;
        }
    }.twice;
    var table = try engram.openTest(null, .{ .rank = 0, .size = 2 });
    defer table.close();
    var price: row_steps.Price = .{};
    for ([_]bool{ false, true }) |timed| {
        const pf = try engram.Prefetch.start(testing.allocator, &.{&table}, &.{.{ .at = 0, .len = 1, .ids = &.{ 0, 1 } }}, 2, 4);
        defer pf.finish();
        var flight: dsv41.EngramFlight = .{ .layers = &.{}, .price = if (timed) &price else null };
        defer flight.deinit();
        price.ran(28, 97, 118 * std.time.ns_per_ms);
        try flight.receive(pf, 0, 0);
        try testing.expect(try pf.received(0, 0));
        try testing.expectEqual(@intFromBool(timed), price.seen);
        try testing.expectEqual(timed, price.last == null);
    }
    try testing.expectEqual(118, price.at[0]);
}

/// Whole rounds of sampled requests beside a greedy one: both ranks commit the same tokens, the kept drafts and the next
/// token follow the request's law, and the greedy one keeps its argmax. The trunk favours the word it reads.
fn sampledGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const sampled = @import("deepseek_v41/sampled.zig");
    const n = 16;
    const Program = struct {
        law: sampled.Law,
        mask: abi.Array,
        repeat: u64,
        rounds: [2][n]abi.Round = undefined,
        alone: [2]abi.Round = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            var slots: [n]u32 = undefined;
            var fs: [n]abi.Forward = undefined;
            var outs: [n]abi.ForwardOut = @splat(.{});
            for (&fs, &slots, 0..) |*f, *slot, i| {
                slot.* = @intCast(300 + i);
                const st = try P.start(m, slot.*);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
                f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{6}), .slots = .of(slots[i..][0..1]), .positions = .of(&.{1}), .accept_cap = 2, .draft_ids = .of(&.{ 6, 6 }), .suppress_mask = p.mask, .settles_round = true };
                if (i == 0) continue;
                f.draft_temperature = p.law.temperature;
                f.top_p = p.law.top_p;
                f.top_k = p.law.top_k;
                f.min_p = p.law.min_p;
                f.draft_seed = p.repeat * n + i;
            }
            try testing.expect(P.drafter.step_group.?(m, &fs, &outs, n).isOk());
            for (outs, 0..) |o, i| {
                p.rounds[rank][i] = o.round;
                try testing.expectEqual(o.round.position, m.slots.get(slots[i]).?.n);
            }
            try testing.expect(m.mdl.batch.draws.rows.ctx == null);
            // Alone, the last request draws what it drew in the group.
            const st = try P.start(m, slots[n - 1]);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
            var alone: abi.ForwardOut = .{};
            try testing.expect(P.drafter.step_group.?(m, fs[n - 1 ..].ptr, @ptrCast(&alone), 1).isOk());
            p.alone[rank] = alone.round;
        }
    };
    // The trunk's normed rows: sqrt(8) at the word it reads, 0 elsewhere.
    var scores: [8]f32 = @splat(0);
    scores[6] = @sqrt(8.0);
    const blocked = mlx.mlx_array_data_bool(mask).?[0..8];
    for ([_]sampled.Law{ .{ .temperature = 1.5 }, .{ .temperature = 1.5, .top_p = 0.7 }, .{ .temperature = 1.5, .top_k = 3 }, .{ .temperature = 3, .min_p = 0.5 }, .{ .temperature = 1.5, .top_p = 0.2 } }) |law| for ([_]bool{ false, true }) |masked| {
        var first: [8]u32 = @splat(0);
        var kept: [3]u32 = @splat(0);
        for (0..15) |k| {
            var p: Program = .{ .law = law, .mask = .{ .ctx = if (masked) mask.ctx else null }, .repeat = k };
            try pair.settle(&p);
            for (p.alone) |a| try testing.expectEqualDeep(p.rounds[0][n - 1], a);
            for (p.rounds[0], p.rounds[1], 0..) |a, b, i| {
                try testing.expectEqualDeep(a, b);
                if (i == 0) {
                    try testing.expectEqual(if (masked) @as(u32, 0) else 2, a.accepted);
                    try testing.expectEqual(if (masked) @as(u32, 3) else 6, a.next_token);
                    continue;
                }
                first[if (a.accepted > 0) 6 else a.next_token] += 1;
                kept[a.accepted] += 1;
            }
        }
        var p: [8]f64 = undefined;
        sampled.lawOver(&scores, if (masked) blocked else &@as([8]bool, @splat(false)), law, &p);
        try testing.expect(try sampled.excess(&first, &p) < 4);
        const q = p[6];
        try testing.expect(try sampled.excess(&kept, &.{ 1 - q, q * (1 - q), q * q }) < 4);
    };
}

/// Five rounds of a group that changes: one leaves, one joins, one is copied for, one ends. Each close submits the next
/// drafts. A round that takes them ends as one that drafts itself, and drafts only the slots nothing was submitted for.
fn aheadRounds(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        const Round = struct { slots: []const u32, copied: ?u32 = null };
        const plan = [_]Round{
            .{ .slots = &.{ 200, 201, 202, 203 } },
            .{ .slots = &.{ 200, 201, 202, 203 } },
            .{ .slots = &.{ 203, 200, 204, 202 } },
            .{ .slots = &.{ 200, 202, 203, 204 }, .copied = 202 },
            .{ .slots = &.{202} },
        };
        mask: abi.Array,
        ahead: bool,
        rounds: [2][plan.len][4]abi.Round = @splat(@splat(@splat(.{}))),
        /// How many slots each draft launch of a rank took, in order; 0: a trunk exchange.
        launches: [2]std.ArrayList(u32) = @splat(.empty),

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            var next: [5]u32 = .{ 0, 1, 2, 4, 5 };
            var at: [5]u32 = @splat(1);
            for (0..5) |i| {
                const st = try P.start(m, @intCast(200 + i));
                st.n = 1;
                try st.hist.append(st.gpa, 7);
            }
            for (plan, 0..) |r, k| {
                var fs: [4]abi.Forward = undefined;
                var outs: [4]abi.ForwardOut = @splat(.{});
                for (r.slots, fs[0..r.slots.len]) |*slot, *f| f.* = .{
                    .mode = if (r.slots.len == 1) .decode else .verify,
                    .rows = 1,
                    .tokens = .of(next[slot.* - 200 ..][0..1]),
                    .slots = .of(slot[0..1]),
                    .positions = .of(at[slot.* - 200 ..][0..1]),
                    .accept_cap = 5,
                    .draft_ids = if (r.copied == slot.*) .of(&.{ 6, 6 }) else .{},
                    // The mask makes 3 every slot's next token: with it as a stop id the slot ends here.
                    .stop_ids = if (k == 3 and slot.* != 202) .of(&.{3}) else .{},
                    .suppress_mask = p.mask,
                    .settles_round = true,
                };
                const v = if (r.slots.len == 1) P.drafter.step(m, &fs[0], &outs[0]) else P.drafter.step_group.?(m, &fs, &outs, @intCast(r.slots.len));
                try testing.expect(v.isOk());
                if (!p.ahead) m.ahead.clear();
                for (r.slots, outs[0..r.slots.len], 0..) |slot, o, i| {
                    p.rounds[rank][k][i] = o.round;
                    next[slot - 200] = o.round.next_token;
                    at[slot - 200] = @intCast(o.round.position);
                }
            }
            p.launches[rank].clearRetainingCapacity();
            for (Group.parts[rank].items) |x| {
                const sh = mlx.getShape(x);
                try p.launches[rank].append(testing.allocator, if (sh[1] == 3) @intCast(sh[0]) else 0);
            }
        }
    };
    var runs = [_]Program{ .{ .mask = .{ .ctx = mask.ctx }, .ahead = false }, .{ .mask = .{ .ctx = mask.ctx }, .ahead = true } };
    defer for (&runs) |*p| for (&p.launches) |*l| l.deinit(testing.allocator);
    for (&runs) |*p| {
        try pair.settle(p);
        try testing.expectEqualDeep(p.rounds[0], p.rounds[1]);
        try testing.expectEqualSlices(u32, p.launches[0].items, p.launches[1].items);
    }
    try testing.expectEqualDeep(runs[0].rounds, runs[1].rounds);
    // Three gathers a launch, one a trunk pass.
    try testing.expectEqualSlices(u32, &.{ 4, 4, 4, 0, 4, 4, 4, 4, 4, 4, 0, 4, 4, 4, 4, 4, 4, 0, 4, 4, 4, 3, 3, 3, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1 }, runs[0].launches[0].items);
    try testing.expectEqualSlices(u32, &.{ 4, 4, 4, 0, 4, 4, 4, 0, 4, 4, 4, 1, 1, 1, 0, 4, 4, 4, 0, 1, 1, 1, 0, 1, 1, 1 }, runs[1].launches[0].items);
}

/// A lone request by every kind of round, with `start` on and off: the same tokens at the same positions, and
/// the ranks' link calls in one order. What is submitted early and not taken (a copy, another request, an end) changes nothing.
fn startRounds(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        const Kind = enum { draft, plain, copy, other, end };
        const plan = [_]Kind{ .draft, .draft, .plain, .plain, .draft, .copy, .draft, .other, .plain, .other, .plain, .draft, .end };
        mask: abi.Array,
        on: bool,
        rounds: [2][plan.len]abi.Round = undefined,
        /// The rows of each link call in order: 0 for a trunk's pick, else a draft position's requests.
        calls: [2]std.ArrayList(u32) = @splat(.empty),
        tally: [2]P.early.Tally = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            P.early.set(p.on);
            defer P.early.set(true);
            defer m.ahead.clear();
            var next: [2]u32 = .{ 2, 5 };
            var at: [2]u32 = .{ 1, 1 };
            for (0..2) |i| {
                const st = try P.start(m, @intCast(300 + i));
                st.n = 1;
                try st.hist.append(st.gpa, 7);
            }
            for (plan, &p.rounds[rank]) |kind, *o| {
                const i: usize = if (kind == .other) 1 else 0;
                const slot: u32 = @intCast(300 + i);
                var out: abi.ForwardOut = .{};
                const f: abi.Forward = .{
                    .mode = .decode,
                    .rows = 1,
                    .tokens = .of(next[i..][0..1]),
                    .slots = .of(&.{slot}),
                    .positions = .of(at[i..][0..1]),
                    .accept_cap = if (kind == .plain) 0 else 5,
                    .draft_ids = if (kind == .copy) .of(&.{ 3, 3 }) else .{},
                    .stop_ids = if (kind == .end) .of(&.{ 0, 1, 2, 3, 4, 5, 6, 7 }) else .{},
                    .suppress_mask = p.mask,
                };
                try testing.expect(P.drafter.step(m, &f, &out).isOk());
                o.* = out.round;
                next[i] = o.next_token;
                at[i] = @intCast(o.position);
            }
            p.tally[rank] = m.slots.get(300).?.tally;
            try testing.expectEqual(0, m.ahead.n);
            try testing.expectEqual(@as(?*anyopaque, null), m.ahead.picked.ctx);
            p.calls[rank].clearRetainingCapacity();
            for (Group.parts[rank].items) |x| {
                const sh = mlx.getShape(x);
                try p.calls[rank].append(testing.allocator, if (sh[1] == 3) @intCast(sh[0]) else 0);
            }
        }
    };
    var want: Program = .{ .mask = .{ .ctx = mask.ctx }, .on = false };
    defer for (&want.calls) |*l| l.deinit(testing.allocator);
    try pair.settle(&want);
    var kept: u32 = 0;
    for (want.rounds[0]) |o| kept += o.accepted;
    try testing.expect(kept > 0);
    var got: Program = .{ .mask = .{ .ctx = mask.ctx }, .on = true };
    defer for (&got.calls) |*l| l.deinit(testing.allocator);
    try pair.settle(&got);
    for (got.calls) |c| try testing.expectEqualSlices(u32, want.calls[0].items, c.items);
    try testing.expectEqualDeep(want.rounds, got.rounds);
    // Four of this request's calls are plain. No layer here to begin.
    for (got.tally) |t| try testing.expectEqualDeep(P.early.Tally.Count{ .ran = if (P.early.hooked) 4 else 0 }, t.step);
}

/// A sampler like the server's: its mask, a temperature, a key of its own for each draw. As the server's on rank 1 it only
/// names the least likely token.
pub const Dice = struct {
    mask: A = .{ .ctx = null },
    temperature: f32 = 0.7,
    s: mlx.mlx_stream,
    rank: usize,
    draws: u64 = 0,
    /// The draw of the step that runs, as the server's sampler keeps it where a step runs again; null: every call draws anew.
    at: ?u64 = null,

    /// The draw from `logits`, by whoever asks.
    pub fn throw(d: *Dice, logits: A) !A {
        var sc = dsv41.Scope.init(testing.allocator, d.s);
        defer sc.deinit();
        const row = try sc.reshape(logits, &.{ 1, -1 });
        const kept = if (d.mask.ctx == null) row else try sc.where(d.mask, try sc.f(-std.math.inf(f32)), row);
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, 7 + d.draws));
        d.draws += 1;
        var id = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_categorical(&id, try sc.mul(kept, try sc.f(1 / d.temperature)), -1, try sc.keep(key), d.s));
        return id;
    }

    /// The serial path's token: `throw`, waited for.
    pub fn read(d: *Dice, logits: A) !u32 {
        const id = try d.throw(logits);
        defer _ = mlx.mlx_array_free(id);
        try mlx.check(mlx.mlx_array_eval(id));
        return (mlx.mlx_array_data_uint32(id) orelse return error.NoData)[0];
    }

    fn least(d: *Dice, logits: A) !A {
        var sc = dsv41.Scope.init(testing.allocator, d.s);
        defer sc.deinit();
        var id = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_argmax_axis(&id, try sc.mul(logits, try sc.f(-1)), -1, false, d.s));
        return id;
    }

    pub fn pick(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
        const d: *Dice = @ptrCast(@alignCast(ctx));
        const x: A = .{ .ctx = logits.ctx };
        if (mlx.arrayIsAvailable(x)) return .refuse(.failed, "the step waited for its logits");
        if (d.at) |n| d.draws = n;
        const got = (if (d.rank == 0) d.throw(x) else d.least(x)) catch |e| return .named(.failed, @errorName(e));
        id.* = .{ .ctx = got.ctx };
        return .ok;
    }
};

/// A sampled request's plain steps: both ranks go on from rank 0's draw and say what forwards and the same draws say. A step
/// gathers the row and the token. A host without plain-step support must refuse the call.
fn drawnSteps(comptime P: type, pair: *Pair(P)) !void {
    if (comptime !P.early.samples) return;
    const Program = struct {
        const n = 24;
        mask: A,
        serial: bool,
        ids: [2][n]u32 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(true);
            const st = try P.start(m, 400);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
            // The row is one token's; warm enough that the others come too.
            var dice: Dice = .{ .mask = p.mask, .temperature = 4, .s = m.s, .rank = if (p.serial) 0 else rank };
            const sampler: abi.Sampler = .{ .ctx = &dice, .pick = &Dice.pick };
            var id: u32 = 2;
            for (&p.ids[rank], 1..) |*o, at| {
                if (p.serial) {
                    const row = try dsv41.extendLast(m.mdl, std.heap.c_allocator, st, &.{id}, .{});
                    defer _ = mlx.mlx_array_free(row);
                    id = try dice.read(row);
                } else {
                    const pos: u32 = @intCast(at);
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{400}), .positions = .of(&.{pos}), .accept_cap = 0, .suppress_mask = .{ .ctx = p.mask.ctx }, .sampler = &sampler };
                    var out: abi.ForwardOut = .{};
                    P.early.set(false);
                    try testing.expect(!P.drafter.step(m, &f, &out).isOk());
                    P.early.set(true);
                    try testing.expect(P.drafter.step(m, &f, &out).isOk());
                    try testing.expectEqual(pos + 1, out.round.position);
                    id = out.round.next_token;
                }
                o.* = id;
            }
            if (p.serial) return;
            try testing.expectEqual(n, dice.draws + if (rank == 0) @as(u64, 0) else n);
            const parts = Group.parts[rank].items;
            try testing.expectEqual(2 * n, parts.len);
            for (0..n) |k| {
                try testing.expectEqualSlices(c_int, &.{ 1, 4 }, mlx.getShape(parts[2 * k]));
                try testing.expectEqualSlices(c_int, &.{1}, mlx.getShape(parts[2 * k + 1]));
            }
        }
    };
    const blocked = [_]bool{ false, false, false, false, false, true, false, false };
    const own = mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_);
    defer _ = mlx.mlx_array_free(own);
    var want: Program = .{ .mask = own, .serial = true };
    try pair.settle(&want);
    var got: Program = .{ .mask = own, .serial = false };
    try pair.settle(&got);
    try testing.expectEqualDeep(want.ids, got.ids);
    var seen: [8]bool = @splat(false);
    for (want.ids[0]) |id| seen[id] = true;
    try testing.expect(!seen[5] and std.mem.countScalar(bool, &seen, true) > 3);
}

fn freeLogits(outs: []const abi.ForwardOut) void {
    for (outs) |o| _ = mlx.mlx_array_free(.{ .ctx = o.logits.ctx });
}

/// Exercise the largest tensor group, the one-row policy case, and cancellation between halves.
fn groupEdges(comptime P: type, m: *P.Model, mask: A) !void {
    const nd = P.drafter;
    const ids: [15]u32 = @splat(6);
    var slots: [16]u32 = undefined;
    var fs: [16]abi.Forward = undefined;
    var outs: [16]abi.ForwardOut = @splat(.{});
    for (&fs, &slots, 0..) |*f, *slot, i| {
        slot.* = @intCast(100 + i);
        const st = try P.start(m, slot.*);
        st.n = 1;
        try st.hist.append(st.gpa, 4);
        f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{3}), .slots = .of(slots[i..][0..1]), .positions = .of(&.{1}), .accept_cap = 15, .draft_ids = .of(&ids) };
    }
    try testing.expect(!nd.verify_group.?(m, &fs, &outs, 0).isOk());
    try testing.expect(!nd.verify_group.?(m, &fs, &outs, 17).isOk());
    try testing.expect(!nd.verify_group.?(m, &.{ fs[0], fs[0] }, &outs, 2).isOk());
    Group.begin(0);
    // A last lane with a law the round does not draw, or a malformed one, must decline before any state, output or collective moves.
    const step = nd.step_group.?;
    for ([_]u32{ 0, 1, 17 }) |n| try testing.expectEqual(.unsupported, step(m, &fs, &outs, n).code);
    const last = fs[15];
    inline for (.{ "draft_seed", "top_k", "top_p", "min_p" }, .{ 42, 3, 0.9, 0.1 }) |field, value| {
        @field(fs[15], field) = value;
        try testing.expectEqual(.unsupported, step(m, &fs, &outs, 16).code);
        fs[15] = last;
    }
    fs[15].draft_temperature = 0.7;
    fs[15].top_k = 3;
    fs[15].top_p = 0.9;
    try testing.expectEqual(.unsupported, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    fs[15].suppress_mask = .{ .ctx = mask.ctx };
    try testing.expectEqual(.unsupported, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    for (&fs) |*f| f.suppress_mask = .{ .ctx = m.mdl.norm.ctx };
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    for (&fs) |*f| f.suppress_mask = .{};
    fs[15].draft_ids = .of(&.{ 1, 8 });
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    fs[15].positions = .of(&.{2});
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    fs[15] = fs[0];
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    try testing.expectEqual(0, Group.parts[0].items.len);
    try testing.expectEqual(0, m.n_open);
    for (slots, outs) |slot, out| {
        const st = m.slots.get(slot).?;
        try testing.expect(st.verify == null);
        try testing.expectEqual(1, st.n);
        try testing.expectEqual(0, out.round.n);
    }
    fs[15].draft_temperature = 0.7;
    try testing.expect(nd.verify_group.?(m, &fs, &outs, 16).isOk());
    fs[15] = last;
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    try testing.expectEqual(16, m.n_open);
    freeLogits(&outs);
    // No gather of drafts, the trunk's alone.
    const sent = &Group.parts[0];
    try testing.expectEqual(1, sent.items.len);
    try testing.expectEqualSlices(c_int, &.{ 256, 4 }, mlx.getShape(sent.items[0]));
    fs[0].accept_cap = 0;
    try testing.expect(nd.verify_group.?(m, &fs, &outs, 2).isOk());
    freeLogits(outs[0..2]);
    try testing.expectEqual(1, outs[0].round.n);
    try testing.expectEqualSlices(c_int, &.{ 17, 4 }, mlx.getShape(sent.items[1]));
    P.table.release_slot.?(m, slots[1]);
    for (slots, 0..) |slot, i| if (i != 1) {
        const st = m.slots.get(slot).?;
        try testing.expect(st.verify == null);
        try testing.expectEqual(1, st.n);
        try testing.expectEqualSlices(u32, &.{4}, st.hist.items);
    };

    // The two solo APIs share one sampling sequence, independent of the group.
    fs[0].accept_cap = 2;
    try testing.expect(nd.verify.?(m, &fs[0], &outs[0]).isOk());
    freeLogits(outs[0..1]);
    try testing.expect(nd.finish.?(m, 1, &outs[0]).isOk());
    try testing.expectEqualSlices(c_int, &.{ 3, 4 }, mlx.getShape(sent.items[2]));
    try testing.expectEqual(3, outs[0].round.position);
    fs[2].mode = .decode;
    try testing.expect(nd.step(m, &fs[2], &outs[2]).isOk());
    try testing.expectEqual(4, sent.items.len);
}

/// Two rounds with real stages and Engram. The slot order changes after a partial accept, a
/// complete rejection and a full accept. The second round reads the histories and windows left
/// by the first. Compare every verified row on both ranks and each rank's state on a replay.
pub fn groups(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const Trace = struct {
        rounds: [2][3]abi.Round = undefined,
        logits: [2][3]A = @splat(@splat(.{ .ctx = null })),
        states: [2][3]u64 = undefined,

        fn clear(self: *@This()) void {
            for (&self.logits) |*xs| for (xs) |*x| dsv41.hold(x, .{ .ctx = null });
        }

        fn compare(a: *const @This(), b: *const @This()) !void {
            try testing.expectEqualDeep(a.rounds, b.rounds);
            for (a.logits, b.logits) |xs, ys| for (xs, ys) |x, y| try testing.expect(try same(x, y));
        }
    };
    const Program = struct {
        traces: [2]Trace = @splat(.{}),

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            const trace = &p.traces[rank];
            trace.clear();
            const prompt = [_]u32{ 3, 5, 7, 23, 11, 41, 5, 9, 8, 2, 3 };
            const slots = [_]u32{ 91, 4, 17 };
            var pos = [_]u32{ 5, 11, 8 };
            for (slots, pos) |slot, n| _ = mlx.mlx_array_free(try P.forward(m, slot, prompt[0..n], 0, .last_row, null));
            for (0..2) |t| {
                const order = if (t == 0) [3]usize{ 0, 1, 2 } else [3]usize{ 2, 0, 1 };
                const keep = [_]u32{ 1, 0, 2 };
                var ordered: [3]u32 = undefined;
                var fs: [3]abi.Forward = undefined;
                var outs: [3]abi.ForwardOut = @splat(.{});
                for (order, 0..) |i, k| {
                    ordered[k] = slots[i];
                    fs[k] = .{
                        .mode = .verify,
                        .rows = 1,
                        .slots = .of(slots[i..][0..1]),
                        .tokens = .of(prompt[t * 3 + i ..][0..1]),
                        .positions = .of(pos[i..][0..1]),
                        .accept_cap = 2,
                        .settles_round = true,
                    };
                }
                try testing.expect(P.drafter.verify_group.?(m, &fs, &outs, 3).isOk());
                for (outs, 0..) |o, k| {
                    trace.logits[t][k] = .{ .ctx = o.logits.ctx };
                    trace.rounds[t][k] = o.round;
                }
                try dsv41.evalAll(&trace.logits[t]);
                try testing.expect(P.drafter.finish_group.?(m, &ordered, &keep, &outs, 3).isOk());
                for (order, 0..) |i, k| {
                    pos[i] += 1 + keep[k];
                    try testing.expectEqual(pos[i], outs[k].round.position);
                    trace.states[t][k] = try digest(m.mdl, m.slots.get(slots[i]).?);
                }
            }
        }
    };
    var runs: [2]Program = @splat(.{});
    defer for (&runs) |*p| for (&p.traces) |*tr| tr.clear();
    for (&runs) |*p| {
        try pair.settle(p);
        try p.traces[0].compare(&p.traces[1]);
    }
    for (&runs[0].traces, &runs[1].traces) |*a, *b| {
        try a.compare(b);
        try testing.expectEqualDeep(a.states, b.states);
    }
}

/// Match the two ranks' complete logits and each rank's own state digest after
/// the final row, both for the first prompt and after extending its saved boundary.
/// `rides`: a cold prompt's last rows ride in the pass before them. One restored right before them has no such pass, so they take narrower launches
/// there and round apart: `near` is the most the two may differ by then, null for not at all.
fn checkPrefixes(comptime P: type, pair: *Pair(P), rides: bool, near: ?f64) !void {
    defer last_rows.set(true);
    const Program = struct {
        /// The last two pairs are saved where the host asks, before the prompt's last four ids.
        const kept = if (@hasField(abi.AuxHooks, "begin_prompt_at")) 10 else 6;
        logits: [2][kept]A = @splat(@splat(.{ .ctx = null })),
        states: [2][kept]u64 = undefined,
        rides: bool,
        /// Where they round apart: what each state holds, and the logits.
        parts: ?*[2][kept][]const Part,
        arena: std.heap.ArenaAllocator = .init(testing.allocator),
        rode: u32 = 0,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            last_rows.set(p.rides);
            const h = P.table.cache.aux.?;
            var tokens: [29]u32 = undefined;
            for (&tokens, 0..) |*id, i| id.* = @intCast((3 * i + 1) % 8);
            // It repeats all but the last three ids of the prompt of 29, whose own end nothing goes on from.
            var fork: [34]u32 = undefined;
            for (&fork, 0..) |*id, i| id.* = if (i < 26) tokens[i] else @intCast((5 * i + 2) % 8);
            var saved: [kept / 2]abi.Handle = @splat(null);
            defer for (saved) |s| h.free(m, s);
            // The first open group ends at 23. The extended prompt closes it and ends at 28; another has a body of one token,
            // which runs as a plain step does.
            for (([_]usize{ 24, 24, 29, 29, 25, 25, 29, 29, 34, 34 })[0..kept], ([_]usize{ 0, 23, 23, 28, 23, 24, 0, 25, 25, 30 })[0..kept], 0..) |len, pos, k| {
                const ids: []const u32 = if (len > tokens.len) &fork else tokens[0..len];
                const slot: u32 = @intCast(100 + k);
                defer P.table.release_slot.?(m, slot);
                if (pos != 0) try testing.expect(h.restore_at(m, slot, saved[if (k % 2 == 1) k / 2 else if (k > 6) 3 else 0], pos).isOk());
                const at = if (k < 6) len - 1 else len - 4;
                try testing.expect((if (k < 6) h.begin_prompt(m, slot, .of(ids), .{}, pos, k % 2 == 0) else if (kept > 6) h.begin_prompt_at.?(m, slot, .of(ids), .{}, pos, at) else unreachable).isOk());
                const out = &p.logits[rank][k];
                if (out.ctx != null) _ = mlx.mlx_array_free(out.*);
                out.* = try P.forward(m, slot, ids[pos..], pos, .last_row, null);
                try mlx.check(mlx.mlx_array_eval(out.*));
                p.states[rank][k] = try digest(m.mdl, m.slots.get(slot).?);
                if (k % 2 == 0) {
                    const snap = &saved[k / 2];
                    try testing.expect(h.snapshot(m, slot, snap).isOk() and snap.* != null);
                    var info: abi.AuxSnapshotInfo = .{};
                    try testing.expect(h.describe(m, snap.*, &info).isOk());
                    try testing.expectEqualSlices(u32, ids[0..at], info.ids.slice());
                }
                if (p.parts) |parts| {
                    const a = p.arena.allocator();
                    var to: std.ArrayList(Part) = .empty;
                    var sc = dsv41.Scope.init(testing.allocator, m.s);
                    defer sc.deinit();
                    try dspark.catchUp(m.mdl, std.heap.c_allocator, &.{m.slots.get(slot).?});
                    try stateParts(a, &to, "left", m.mdl, m.slots.get(slot).?);
                    try addRidePart(a, &to, &sc, "logits", out.*);
                    parts[rank][k] = to.items;
                }
            }
            p.rode = last_rows.ran[1];
        }
    };
    var parts: [2][Program.kept][]const Part = undefined;
    var p: Program = .{ .rides = rides, .parts = if (near == null) null else &parts };
    defer p.arena.deinit();
    defer for (p.logits) |row| for (row) |o| if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try pair.settle(&p);
    try testing.expectEqual(rides, p.rode > 0);
    for (p.logits[0], p.logits[1]) |a, b| try testing.expect(try same(a, b));
    if (near) |limit| {
        for (parts[0], parts[1]) |left, right| for (left, right) |x, y| try testing.expectEqualSlices(f32, x.x, y.x);
        var most: f64 = 0;
        for (0..Program.kept / 2) |i| {
            const cold, const restored = parts[0][2 * i ..][0..2].*;
            const far = try furthestRide(cold, restored);
            std.debug.print("PREFIX {d}: restored at most {d:.7} from cold, the logits {d:.7}\n", .{ i, far, try gapOf(cold[cold.len - 1].x, restored[restored.len - 1].x) });
            most = @max(most, far);
        }
        return testing.expect(most <= limit);
    }
    for (p.logits, p.states) |logits, states| for (0..Program.kept / 2) |i| {
        try testing.expect(try same(logits[2 * i], logits[2 * i + 1]));
        try testing.expectEqual(states[2 * i], states[2 * i + 1]);
    };
}

/// A round of 28 inside a prompt's only chunk, the two apart, and a prompt whose company has ended: on a trunk without layers all three leave the same words,
/// states, saved prompt and drafts on both ranks. The chunk runs once each time, and a round with it inside is no price.
fn hostedRounds(comptime P: type, pair: *Pair(P), mask: A) !void {
    if (comptime !@hasField(abi.AuxHooks, "begin_prompt_at")) return;
    const Program = struct {
        const Self = @This();
        const Form = enum { apart, inside, legacy, short_table, nobody };
        const writers = many_slots[0..28];
        form: Form,
        mask: abi.Array,
        logits: [2]A = @splat(.{ .ctx = null }),
        states: [2][2]u64 = undefined,
        rounds: [2][writers.len]abi.Round = undefined,

        const Host = struct {
            m: *P.Model,
            p: *Self,
            rank: usize,
            calls: usize = 0,

            fn round(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
                const h: *@This() = @ptrCast(@alignCast(ctx.?));
                h.calls += 1;
                if (h.p.form == .inside) h.write() catch |e| return .named(.failed, @errorName(e));
                return .ok;
            }
            fn write(h: *@This()) !void {
                var outs: [32]abi.ForwardOut = @splat(.{});
                try manyRound(P, h.m, h.p.mask, writers, true, &outs);
                for (outs[0..writers.len], &h.p.rounds[h.rank]) |o, *r| r.* = o.round;
            }
        };

        fn run(p: *Self, rank: usize, m: *P.Model) !void {
            const h = P.table.cache.aux.?;
            defer m.ahead.clear();
            const price = &m.mdl.batch.price;
            price.* = row_steps.stairs(110, 0.03, 8);
            defer price.* = .{};
            for (many_slots) |s| m.drop(s);
            ride_rounds.set(p.form != .apart);
            var ids: [300]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((3 * i + 1) % 8);
            const slot, const again = .{ 300, 301 };
            defer for ([_]u32{ slot, again }) |of| P.table.release_slot.?(m, of);
            try testing.expect(h.begin_prompt_at.?(m, slot, .of(&ids), .{}, 0, 296).isOk());
            var host: Host = .{ .m = m, .p = p, .rank = rank };
            const company: ride_rounds.Company = .{ .ctx = &host, .decoding = writers.len, .round = &Host.round };
            dsv41.hold(&p.logits[rank], .{ .ctx = null });
            P.dist.* = Group.ops(@intCast(rank));
            const request: abi.Forward = .{ .mode = .prefill, .prefill = true, .rows = ids.len, .tokens = .of(&ids), .slots = .of(&.{slot}), .positions = .of(&.{0}) };
            var out: abi.ForwardOut = .{};
            // An old host calls forward directly. A new one must ignore even a non-null hook beyond the advertised size.
            var table = P.table;
            const offered = ride_rounds.available and p.form != .legacy and p.form != .short_table;
            const v = blk: {
                if (comptime ride_rounds.available) {
                    if (p.form == .short_table) table.size = @offsetOf(abi.ModelTable, "forward_company");
                    const hook = table.forwardCompanyOf();
                    try testing.expectEqual(p.form != .short_table, hook != null);
                    if (p.form != .legacy) if (hook) |call| break :blk call(m, &request, &company, &out);
                }
                break :blk table.forward(m, &request, &out);
            };
            try testing.expect(v.isOk());
            p.logits[rank] = .{ .ctx = out.logits.ctx };
            try mlx.check(mlx.mlx_array_eval(p.logits[rank]));
            const rode = offered and p.form == .inside;
            try testing.expectEqual(@intFromBool(rode or (offered and p.form == .nobody)), host.calls);
            try testing.expectEqual(@intFromBool(rode), ride_rounds.ran[0]);
            try testing.expect(m.mdl.chunk == null and m.mdl.rider == null);
            if (!rode) try host.write();
            try testing.expectEqual(rode, price.last == null);
            p.states[rank][0] = try digest(m.mdl, m.slots.get(slot).?);
            var saved: abi.Handle = null;
            defer h.free(m, saved);
            try testing.expect(h.snapshot(m, slot, &saved).isOk() and saved != null);
            var info: abi.AuxSnapshotInfo = .{};
            try testing.expect(h.describe(m, saved, &info).isOk());
            try testing.expectEqualSlices(u32, ids[0..296], info.ids.slice());
            try testing.expect(h.restore_at(m, again, saved, 296).isOk());
            p.states[rank][1] = try digest(m.mdl, m.slots.get(again).?);
        }
    };
    defer ride_rounds.set(true);
    {
        var ps: [std.enums.values(Program.Form).len]Program = undefined;
        for (&ps, std.enums.values(Program.Form)) |*p, form| p.* = .{ .form = form, .mask = .{ .ctx = mask.ctx } };
        defer for (&ps) |*p| for (&p.logits) |*x| dsv41.hold(x, .{ .ctx = null });
        for (&ps) |*p| {
            errdefer std.debug.print("hosted rounds: {t}\n", .{p.form});
            try pair.settle(p);
            for (p.logits) |x| try testing.expect(try same(ps[0].logits[0], x));
            for (p.states) |x| try testing.expectEqual(ps[0].states[0], x);
            for (p.rounds) |x| try testing.expectEqualDeep(ps[0].rounds[0], x);
        }
    }
    // A round that is lost takes the prompt with it: its chunk does not run.
    const lost: ride_rounds.Company = .{ .ctx = null, .decoding = 28, .round = &struct {
        fn round(_: ?*anyopaque) callconv(.c) abi.Verdict {
            return .refuse(.failed, "lost");
        }
    }.round };
    const m = pair.ranks[0];
    defer P.table.release_slot.?(m, 300);
    try testing.expectError(error.Dsv41CompanyLost, P.hosting(m, 300, &@as([300]u32, @splat(5)), 0, &lost));
    try testing.expect(m.mdl.chunk == null);
}

/// A piece of a request's state.
const Part = struct { name: []const u8, x: []const f32 };

/// What `st` holds, behind `head` in the parts' names.
fn stateParts(a: std.mem.Allocator, to: *std.ArrayList(Part), head: []const u8, mdl: *const dsv41.Dsv41Model, st: *const dsv41.State) !void {
    var sc = dsv41.Scope.init(testing.allocator, mdl.s);
    defer sc.deinit();
    const lo = st.n - @min(st.n, mdl.cfg.sliding_window);
    for (st.layers, 0..) |*ls, li| {
        try addRidePart(a, to, &sc, try std.fmt.allocPrint(a, "{s} window {d}", .{ head, li }), try ls.win.read(&sc, lo, st.n));
        for ([_]?dsv41.Rows{ ls.comp, ls.idx_k }, [_][]const u8{ "groups", "keys" }) |x, what| if (x) |r| if (r.used > 0)
            try addRidePart(a, to, &sc, try std.fmt.allocPrint(a, "{s} {s} {d}", .{ head, what, li }), try sc.slice(r.array(), 0, 0, r.used));
        for ([_]A{ ls.pend_kv, ls.pend_gate }) |x| if (x.ctx != null) try addRidePart(a, to, &sc, try std.fmt.allocPrint(a, "{s} open group {d}", .{ head, li }), x);
    }
    for (st.ds, 0..) |r, k| try addRidePart(a, to, &sc, try std.fmt.allocPrint(a, "{s} drafter {d}", .{ head, k }), try r.read(&sc, lo, st.n));
}

fn addRidePart(a: std.mem.Allocator, to: *std.ArrayList(Part), sc: *dsv41.Scope, name: []const u8, x: A) !void {
    var own = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(own);
    try mlx.check(mlx.mlx_contiguous(&own, try sc.astype(x, .float32), false, sc.s));
    try mlx.check(mlx.mlx_array_eval(own));
    try to.append(a, .{ .name = name, .x = try a.dupe(f32, (mlx.mlx_array_data_float32(own) orelse return error.NoData)[0..mlx.mlx_array_size(own)]) });
}

/// The tokens a round committed, ahead of the parts of its request's state.
fn addCommitted(a: std.mem.Allocator, to: *std.ArrayList(Part), r: *const abi.Round) !void {
    const x = try a.alloc(f32, r.n);
    for (x, r.tokens[0..r.n]) |*v, id| v.* = @floatFromInt(id);
    try to.append(a, .{ .name = committed, .x = x });
}
const committed = "writers' committed";

/// The parts of request `k`: 0 the prompt's, then the writers', each behind its committed tokens. Empty past the last.
fn requestOf(parts: []const Part, k: usize) []const Part {
    var from: usize = 0;
    var n: usize = 0;
    for (parts, 0..) |x, i| if (std.mem.eql(u8, x.name, committed)) {
        if (n == k) return parts[from..i];
        n += 1;
        from = i;
    };
    return if (n == k) parts[from..] else &.{};
}

/// Both forms' parts without the requests that committed other tokens: a draft at a near tie may stay or go, and what is behind it differs rightly.
fn alikeParts(a: std.mem.Allocator, forms: *const [2][]const Part) ![2][]const Part {
    var left: [2]std.ArrayList(Part) = @splat(.empty);
    var k: usize = 0;
    while (requestOf(forms[0], k).len > 0) : (k += 1) {
        const x = requestOf(forms[0], k);
        const y = requestOf(forms[1], k);
        if (k > 0 and !std.mem.eql(f32, x[0].x, y[0].x)) continue;
        try left[0].appendSlice(a, x);
        try left[1].appendSlice(a, y);
    }
    return .{ left[0].items, left[1].items };
}

/// How far `b` lies from `a`, as a share of `a`.
fn gapOf(a: []const f32, b: []const f32) !f64 {
    try testing.expectEqual(a.len, b.len);
    var size: f64 = 0;
    var diff: f64 = 0;
    for (a, b) |x, y| {
        size += @as(f64, x) * x;
        diff += @as(f64, x - y) * (x - y);
    }
    try testing.expect(std.math.isFinite(diff));
    return @sqrt(diff / @max(size, 1e-30));
}

/// The furthest a part of `got` lies from the same part of `want`.
fn furthestRide(want: []const Part, got: []const Part) !f64 {
    try testing.expectEqual(want.len, got.len);
    var far: f64 = 0;
    for (want, got) |a, b| far = @max(far, try gapOf(a.x, b.x));
    return far;
}

/// The CPU's answers to the kernels (Linux test programs only).
pub const answers = if (builtin.os.tag == .linux) @import("cpu_metal.zig") else struct {};
/// Whether the tests on these answers run: a debug build would take many minutes (`-Doptimize=ReleaseFast`).
pub const answered = builtin.os.tag == .linux and builtin.mode != .debug;

/// Who answers the kernels.
pub const Arithmetic = union(enum) {
    /// The chip, bf16 activations.
    metal,
    /// The CPU in f64, f32 activations: a row's numbers do not depend on the rows beside it.
    exact,
    /// The same with activations rounded to bf16, each form with errors of its own from this seed: a chip's rounding, for a look at the test itself.
    rounded: u64,
    /// The CPU in f64 with the chip's bf16 activations, for the experts' combine, which takes no others. What it has no answer to gives zeros.
    halves,

    pub fn begin(how: Arithmetic) void {
        dsv41.load_act = if (how == .metal or how == .halves) .bfloat16 else .float32;
        if (comptime builtin.os.tag == .linux) {
            answers.strangers = 0;
            answers.combined = 0;
        }
    }

    pub fn end() void {
        dsv41.load_act = .bfloat16;
    }

    /// From here on the launches are form `f`'s.
    pub fn form(how: Arithmetic, f: usize) void {
        if (comptime builtin.os.tag == .linux) answers.jitter = if (how == .rounded) .{ .seed = how.rounded *% 8 +% f, .size = 1e-4 } else null;
    }
};

/// A part's size and 32 sums of its numbers under signs drawn by their places: two parts' distance comes out of their marks to about an eighth.
const Mark = extern struct {
    size: f32 align(1),
    sums: [32]f16 align(1),

    fn of(x: []const f32) Mark {
        var sums: [32]f64 = @splat(0);
        var size: f64 = 0;
        for (x, 0..) |v, i| {
            var z = (@as(u64, i) +% 1) *% 0x9e3779b97f4a7c15;
            for ([_]u64{ 0xbf58476d1ce4e5b9, 0x94d049bb133111eb }) |by| z = (z ^ (z >> 29)) *% by;
            z ^= z >> 32;
            size += @as(f64, v) * v;
            for (&sums, 0..) |*s, k| s.* += if (z >> @intCast(k) & 1 == 1) v else -v;
        }
        var m: Mark = .{ .size = @floatCast(@sqrt(size)), .sums = undefined };
        for (&m.sums, sums) |*to, s| to.* = @floatCast(s / @max(@sqrt(size * sums.len), 1e-30));
        return m;
    }

    /// Ahead of a writer's marks: how many they are, and its committed tokens.
    fn head(parts: []const Part) Mark {
        var m: Mark = .{ .size = @floatFromInt(parts.len - 1), .sums = @splat(0) };
        for (parts[0].x, 0..) |v, i| m.sums[i] = @floatCast(v + 1);
        return m;
    }

    /// `m`'s distance from here, as a share of this size.
    fn far(want: Mark, m: Mark) f64 {
        var sum: f64 = 0;
        for (want.sums, m.sums) |a, b| {
            const d = @as(f64, a) - @as(f64, b) * m.size / @max(want.size, 1e-30);
            sum += d * d;
        }
        return @sqrt(sum);
    }
};

/// The yardstick between two forms of a pass whose launches differ. Their numbers round apart, and an expert or a group picked at a near tie then moves
/// a row far, so their distance from each other says little. What counts is how far each lies from the same prompts in exact arithmetic, whose states
/// a file holds as marks behind the pack's digest.
const Truth = struct {
    path: []const u8,
    known: []const u8,
    arena: std.heap.ArenaAllocator,
    seen: std.ArrayList(u8) = .empty,
    /// The squares of a part's distances over the prompts, and how many: a form.
    far: [3]std.StringHashMapUnmanaged([2]f64) = @splat(.empty),
    /// The requests that did not commit the exact run's tokens in every form.
    left_out: usize = 0,
    /// One prompt alone is one draw of the rounding, and some part of its state then lies up to 1.57 times as far off (ten seeds of
    /// `rideMergeRounded`, 1.72 on the chip). So its parts are held to `limit` together, up to 1.14 there and 1.19 on the chip, and each to `one_part`.
    one_prompt: bool = false,

    const one_part = 2.5;
    const together = "prompt's state";

    /// How much further than today's a form may leave a part. Rounding alone comes to 1.36 (ten seeds of `lastRowsRounded` over both packs), a replay that
    /// is too short to 1.8 and more (5.3 on the Engram pack).
    const limit = 1.5;
    /// The logits are one row a prompt, and one flip in the last layer moves them by as much as they are. Today's count as this far off, and where they are
    /// further (the release pack: about 1) they tell nothing.
    const logits_off = 0.6;

    fn open(comptime pack: anytype, comptime path: []const u8) !Truth {
        var t: Truth = .{ .path = path, .known = @embedFile(path), .arena = .init(testing.allocator) };
        errdefer t.arena.deinit();
        var h: std.hash.Wyhash = .init(0);
        for (try pack(t.arena.allocator(), 7)) |f| {
            h.update(f.name);
            h.update(f.bytes);
        }
        const digest_ = h.final();
        _ = t.arena.reset(.free_all);
        try t.seen.appendSlice(t.arena.allocator(), std.mem.asBytes(&digest_));
        return t;
    }

    fn close(t: *Truth) void {
        t.arena.deinit();
    }

    /// The next prompt's states by the exact run.
    fn add(t: *Truth, parts: []const Part) !void {
        const a = t.arena.allocator();
        var k: usize = 0;
        while (requestOf(parts, k).len > 0) : (k += 1) {
            const own = requestOf(parts, k);
            if (k > 0) try t.seen.appendSlice(a, std.mem.asBytes(&Mark.head(own)));
            for (own[@intFromBool(k > 0)..]) |x| try t.seen.appendSlice(a, std.mem.asBytes(&Mark.of(x.x)));
        }
    }

    /// Behind the exact run: the file holds these states, or gets them where TRUTH names a folder.
    fn settle(t: *Truth) !void {
        if (comptime builtin.os.tag == .linux) try testing.expectEqual(0, answers.strangers);
        if (std.c.getenv("TRUTH")) |to| {
            const path = try std.fmt.allocPrint(t.arena.allocator(), "{s}/{s}", .{ std.mem.span(to), std.fs.path.basename(t.path) });
            return std.Io.Dir.cwd().writeFile(testing.io, .{ .sub_path = path, .data = t.seen.items });
        }
        errdefer std.debug.print("{s} holds other states: TRUTH=FOLDER writes these\n", .{t.path});
        try testing.expectEqual(t.known.len, t.seen.items.len);
        try testing.expectEqualSlices(u8, t.known[0..8], t.seen.items[0..8]);
        for (std.mem.bytesAsSlice(Mark, t.known[8..]), std.mem.bytesAsSlice(Mark, t.seen.items[8..])) |a, b| try testing.expect(a.far(b) < 0.002);
    }

    /// The next prompt's states as each form left them.
    fn measure(t: *Truth, forms: []const []const Part) !void {
        if (!std.mem.eql(u8, t.known[0..8], t.seen.items[0..8])) return error.TruthOfOtherPrompts;
        var k: usize = 0;
        while (requestOf(forms[0], k).len > 0) : (k += 1) {
            var on = true;
            var n = requestOf(forms[0], k).len;
            if (k > 0) {
                const head = (try t.next(1))[0];
                n = @intFromFloat(head.size);
                for (forms) |parts| on = on and std.meta.eql(head.sums, Mark.head(requestOf(parts, k)).sums);
                t.left_out += @intFromBool(!on);
            }
            const want = try t.next(n);
            if (on) for (forms, t.far[0..forms.len]) |parts, *sums| {
                const own = requestOf(parts, k)[@intFromBool(k > 0)..];
                try testing.expectEqual(n, own.len);
                for (own, want) |x, w| {
                    const d = w.far(.of(x.x));
                    const of_state = t.one_prompt and k == 0 and !std.mem.eql(u8, x.name, "logits");
                    const names = [_][]const u8{ x.name, together };
                    for (names[0..if (of_state) 2 else 1]) |name| {
                        const e = try sums.getOrPut(t.arena.allocator(), name);
                        if (!e.found_existing) {
                            e.key_ptr.* = try t.arena.allocator().dupe(u8, name);
                            e.value_ptr.* = .{ 0, 0 };
                        }
                        e.value_ptr.* = .{ e.value_ptr[0] + d * d, e.value_ptr[1] + 1 };
                    }
                }
            };
        }
    }

    /// The file's next `n` marks.
    fn next(t: *Truth, n: usize) ![]align(1) const Mark {
        const from = t.seen.items.len;
        const to = from + n * @sizeOf(Mark);
        if (t.known.len < to) return error.TruthOfOtherPrompts;
        try t.seen.appendSlice(t.arena.allocator(), t.known[from..to]);
        return std.mem.bytesAsSlice(Mark, t.known[from..to]);
    }

    /// The most that form `f` leaves a part further from the truth than form 0 does, over all prompts. The logits by `logits_off`.
    fn most(t: *const Truth, f: usize) f64 {
        var times: f64 = 0;
        var it = t.far[f].iterator();
        while (it.next()) |v| {
            const sum, const n = t.far[0].get(v.key_ptr.*).?;
            var own = @sqrt(sum / n);
            if (std.mem.eql(u8, v.key_ptr.*, "logits")) {
                if (own > logits_off) continue;
                own = logits_off;
            }
            const alone = t.one_prompt and std.mem.startsWith(u8, v.key_ptr.*, "prompt's ") and !std.mem.eql(u8, v.key_ptr.*, together);
            times = @max(times, @sqrt(v.value_ptr[0] / n) / @max(own, 1e-6) * @as(f64, if (alone) limit / one_part else 1));
        }
        return times;
    }

    /// Form 1 lies no further from the truth than today's form 0. `names`: the forms'.
    fn verdict(t: *const Truth, names: []const []const u8) !void {
        try t.tell(names);
        try testing.expect(t.most(1) <= limit);
    }

    fn tell(t: *const Truth, names: []const []const u8) !void {
        const a = testing.allocator;
        const parts = try a.alloc([]const u8, t.far[0].count());
        defer a.free(parts);
        var it = t.far[0].keyIterator();
        for (parts) |*x| x.* = it.next().?.*;
        std.mem.sort([]const u8, parts, {}, struct {
            fn less(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.less);
        std.debug.print("from the exact states, over all prompts:\n", .{});
        for (parts) |x| {
            std.debug.print("  {s}:", .{x});
            for (names, t.far[0..names.len]) |n, sums| if (sums.get(x)) |v| std.debug.print(" {s} {d:.4}", .{ n, @sqrt(v[0] / v[1]) });
            std.debug.print("\n", .{});
        }
        for (names[1..], 1..) |n, f| std.debug.print("AGAINST THE TRUTH: {s} leaves a part at most {d:.2} times as far off as {s}, limit {d:.1}\n", .{ n, t.most(f), names[0], limit });
    }
};

/// Where two forms first part: a window's row further than a tenth from the other form's. For the log.
fn partsAt(want: []const Part, got: []const Part, window: usize) !void {
    for (want, got) |x, y| {
        if (std.mem.indexOf(u8, x.name, "window") == null) continue;
        const wide = x.x.len / window;
        for (0..x.x.len / wide) |r| {
            const d = try gapOf(x.x[r * wide ..][0..wide], y.x[r * wide ..][0..wide]);
            if (d > 0.1) return std.debug.print("  first row far apart: {s}, row {d} of {d}, {d:.3}\n", .{ x.name, r, x.x.len / wide, d });
        }
    }
}

/// Two loads of a pack with a dense head: by default a rank keeps its rows as they are and scores from them, and with the setting it scores from the 8-bit
/// codes of the same rows.
pub fn headOfPack(comptime P: type, comptime pack: anytype) !void {
    const how: Arithmetic = if (builtin.os.tag == .linux) .exact else .metal;
    if (how == .metal and (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable())) return error.SkipZigTest;
    how.begin();
    defer Arithmetic.end();
    defer if (comptime builtin.os.tag == .linux) answers.forget();
    defer dkern.head16.set(false);
    dkern.head16.set(false);
    var own: Pair(P) = undefined;
    try own.open(pack, true);
    defer own.close();
    dkern.head16.set(true);
    var eight: Pair(P) = undefined;
    try eight.open(pack, true);
    defer eight.close();
    for (own.ranks, eight.ranks, 0..) |a, b, rank| {
        const part, const rounded = .{ &a.mdl.head_part, &b.mdl.head_part };
        errdefer std.debug.print("head: rank {d}, own weights {} and with the setting {}\n", .{ rank, part.own != null, rounded.own != null });
        try testing.expect(part.own != null and rounded.own == null);
        var sc = dsv41.Scope.init(testing.allocator, a.mdl.s);
        defer sc.deinit();
        const w = part.own.?.w;
        // The codes that a load makes of these rows are the ones that the other load reads.
        var made = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(made);
        try mlx.check(mlx.mlx_quantize(&made, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, sc.s));
        for ([_]A{ rounded.lin.w, rounded.lin.s, rounded.lin.b }, 0..) |x, i| {
            var o = mlx.mlx_array_new();
            errdefer std.debug.print("head: the codes' part {d}\n", .{i});
            try testing.expect(try same(x, try sc.res(mlx.mlx_vector_array_get(&o, made, i), &o)));
        }
        // Slices of whole rows only, whose numbers lie one behind the other.
        try testing.expectEqual(part.rows, part.hi - part.lo);
        const x = try sc.astype(try sc.slice(w, 0, 0, 3), .bfloat16);
        const y = try sc.matmul(try sc.astype(x, .float32), try sc.t2(try sc.astype(w, .float32)));
        const ours = try sc.astype(try dsv41.vocabPart(&sc, part, x), .float32);
        const theirs = try dsv41.vocabPart(&sc, rounded, x);
        // A chip's kernels hand on f32 sums; without them MLX's product ends in BF16. The codes are further off than the first, not than the second.
        try testing.expect(try close(y, ours, if (how == .metal) 1e-4 else 0.01));
        if (how == .metal) try testing.expect(!try close(y, try sc.astype(theirs, .float32), 1e-4));
        try testing.expect(try same(theirs, try rounded.lin.apply(&sc, x)));
    }
}

/// Whether no number of `b` is further from `a` than `part` of `a`'s largest.
fn close(a: A, b: A, part: f32) !bool {
    try dsv41.evalAll(&.{ a, b });
    const n = mlx.mlx_array_size(a);
    var most: f32 = 0;
    var off: f32 = 0;
    for ((mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..n], (mlx.mlx_array_data_float32(b) orelse return error.NoData)[0..n]) |p, q| {
        most = @max(most, @abs(p));
        off = @max(off, @abs(p - q));
    }
    if (off > part * most) std.debug.print("off by {e} of {e}\n", .{ off, most });
    return off <= part * most;
}

/// Four histories from the first Engram ride, restored four times to exercise grouped launches without doing sixteen prefills.
pub fn rideMerge(comptime P: type, comptime pack: anytype) !void {
    if (comptime !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    try testing.expect(try rideMergeAs(P, pack, if (builtin.os.tag == .linux) .exact else .metal, false) <= Truth.limit);
}

/// `rideMerge` itself without a chip, its rounding drawn from `seed`: that passes, and the round inside a prompt whose last token is another does not.
pub fn rideMergeRounded(comptime P: type, comptime pack: anytype, seed: u64) !void {
    if (comptime !answered or !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    try testing.expect(try rideMergeAs(P, pack, .{ .rounded = seed }, false) <= Truth.limit);
    try testing.expect(try rideMergeAs(P, pack, .{ .rounded = seed }, true) > Truth.limit);
}

/// How much further from the truth the merged round leaves a part. `wrong`: its prompt's last token is another.
fn rideMergeAs(comptime P: type, comptime pack: anytype, how: Arithmetic, wrong: bool) !f64 {
    if (how == .metal and (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable())) return error.SkipZigTest;
    how.begin();
    how.form(0);
    defer Arithmetic.end();
    defer if (comptime builtin.os.tag == .linux) answers.forget();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    const saved = round_forms.current();
    defer round_forms.use(saved);
    round_forms.use(round_forms.all);
    const least = ride_rounds.least_rows;
    ride_rounds.least_rows = 8;
    defer ride_rounds.least_rows = least;
    defer ride_rounds.set(true);
    const h = P.table.cache.aux.?;
    const starts = [_]u32{ 5, 11, 8, 30 };
    const tokens = [_]u32{ 3, 41, 9, 2 };
    const slots = many_slots[0..16];
    const widths = [_]usize{ slots.len, 5 };
    const ids = comptime blk: {
        var xs: [40]u32 = undefined;
        for (&xs, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
        break :blk xs;
    };
    const Prefixes = struct {
        snapshots: [2][4]abi.Handle = @splat(@splat(null)),

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            for (starts, &p.snapshots[rank], 0..) |n, *snap, i| {
                const slot = slots[i];
                defer m.drop(slot);
                _ = mlx.mlx_array_free(try P.forward(m, slot, ids[i..][0..n], 0, .last_row, null));
                try testing.expect(h.begin_prompt_at.?(m, slot, .of(ids[i..][0 .. n + 1]), .{}, n, n).isOk());
                if (snap.* != null) h.free(m, snap.*);
                try testing.expect(h.snapshot(m, slot, snap).isOk() and snap.* != null);
            }
        }
    };
    var seeds: Prefixes = .{};
    defer for (seeds.snapshots, pair.ranks) |row, m| for (row) |snap| {
        if (snap != null) h.free(m, snap);
    };
    for (pair.ranks) |m| {
        try testing.expect(m.mdl.n_layers == 8 and m.mdl.batch.kv_row != null);
        m.mdl.ced_min_skip = m.mdl.cfg.sliding_window;
    }
    try pair.settle(&seeds);
    try sameCalls();
    const Program = struct {
        seeds: *const Prefixes,
        prompt: [21]u32 = ids[0..21].*,
        ride: bool,
        rounds: [2][2][slots.len]abi.Round = @splat(@splat(@splat(.{}))),
        arena: std.heap.ArenaAllocator = .init(testing.allocator),
        capture: bool = false,
        parts: [2][4][]const Part = undefined,

        const Host = struct {
            m: *P.Model,
            rounds: *[2][slots.len]abi.Round,
            calls: usize = 0,

            fn round(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
                const host: *@This() = @ptrCast(@alignCast(ctx.?));
                host.calls += 1;
                return host.write(0);
            }

            fn write(host: *@This(), comptime turn: usize) abi.Verdict {
                const n = widths[turn];
                // Two copies force three rows even on a refusal. The next round takes the stage drafts already in flight.
                const copies = [4][2]u32{ .{ 7, 7 }, .{ 31, 31 }, .{ 5, 7 }, .{ 5, 7 } };
                var fs: [slots.len]abi.Forward = undefined;
                var out: [slots.len]abi.ForwardOut = @splat(.{});
                var at: [slots.len]u32 = undefined;
                var next: [slots.len]u32 = undefined;
                for (fs[0..n], 0..) |*f, i| {
                    at[i] = if (turn == 0) starts[i % 4] else @intCast(host.rounds[0][i].position);
                    next[i] = if (turn == 0) tokens[i % 4] else host.rounds[0][i].next_token;
                    f.* = .{
                        .mode = .verify,
                        .rows = 1,
                        .slots = .of(slots[i..][0..1]),
                        .tokens = .of(next[i..][0..1]),
                        .positions = .of(at[i..][0..1]),
                        .accept_cap = if (turn == 0) 2 else 3,
                        .draft_ids = if (turn == 0) .of(&copies[i % 4]) else .{},
                        .settles_round = true,
                    };
                }
                const v = P.drafter.step_group.?(host.m, &fs, &out, n);
                for (out[0..n], host.rounds[turn][0..n]) |o, *r| r.* = o.round;
                return v;
            }
        };

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            const prompt = 200;
            defer m.drop(prompt);
            defer for (slots) |slot| m.drop(slot);
            defer m.ahead.clear();
            ride_rounds.set(p.ride);
            for (slots, 0..) |slot, i| try testing.expect(h.restore_at(m, slot, p.seeds.snapshots[rank][i % 4], starts[i % 4]).isOk());
            try testing.expect(h.begin_prompt_at.?(m, prompt, .of(&p.prompt), .{}, 0, 17).isOk());
            var host: Host = .{ .m = m, .rounds = &p.rounds[rank] };
            const company: ride_rounds.Company = .{ .ctx = &host, .decoding = slots.len, .round = &Host.round };
            const price = &m.mdl.batch.price;
            price.* = .{};
            price.ran(15, 41, 87000000);
            const pending = price.*;
            const out = try P.hosting(m, prompt, &p.prompt, 0, &company);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            try testing.expectEqual(@intFromBool(p.ride), host.calls);
            try testing.expect(m.mdl.chunk == null and m.mdl.rider == null);
            if (p.ride) {
                try testing.expectEqualDeep(pending, price.*);
                try testing.expectEqual([2]u32{ 1, 48 }, ride_rounds.ran);
            } else {
                try testing.expect(host.write(0).isOk());
                try testing.expect(price.last != null and price.last.?.rows == 48);
            }
            for (host.rounds[0]) |r| try testing.expectEqual(3, r.rows);
            try testing.expectEqual(slots.len, m.ahead.n);
            if (p.capture) {
                const a = p.arena.allocator();
                var sc = dsv41.Scope.init(a, m.s);
                defer sc.deinit();
                try dspark.catchUp(m.mdl, std.heap.c_allocator, &.{m.slots.get(prompt).?});
                for (&p.parts[rank], 0..) |*part, k| {
                    var to: std.ArrayList(Part) = .empty;
                    try addRidePart(a, &to, &sc, "logits", out);
                    try stateParts(a, &to, "prompt's", m.mdl, m.slots.get(prompt).?);
                    for (slots[k * 4 ..][0..4], host.rounds[0][k * 4 ..][0..4]) |slot, *r| {
                        try addCommitted(a, &to, r);
                        try stateParts(a, &to, "writers'", m.mdl, m.slots.get(slot).?);
                    }
                    part.* = to.items;
                }
            }
            // Five slots keep the forms on, with enough rows for the wide mix on the release shape.
            const before = price.*;
            try testing.expect(host.write(1).isOk());
            for (host.rounds[1][0..widths[1]]) |r| try testing.expectEqual(4, r.rows);
            try testing.expectEqualDeep(before, price.*);
            try testing.expectEqual(@intFromBool(p.ride), ride_rounds.ran[0]);
        }
    };
    var ps = [_]Program{ .{ .seeds = &seeds, .ride = false }, .{ .seeds = &seeds, .ride = true } };
    defer for (&ps) |*p| p.arena.deinit();
    for (&ps, 0..) |*p, f| {
        Group.leave();
        how.form(f);
        if (wrong and p.ride) p.prompt[p.prompt.len - 1] ^= 1;
        try pair.settle(p);
        // Only the settled pass needs to copy the windows back to the host.
        p.capture = true;
        for (pair.ranks, 0..) |m, rank| {
            Group.begin(rank);
            try p.run(rank, m);
        }
        try testing.expect(try Group.settled());
        try sameCalls();
        try testing.expectEqualDeep(p.rounds[0], p.rounds[1]);
        for (p.parts[0], p.parts[1]) |left, right| for (left, right) |x, y| try testing.expectEqualSlices(f32, x.x, y.x);
    }
    for (ps[0].rounds[0], ps[1].rounds[0], widths) |apart, hosted, n| {
        var alike: usize = 0;
        for (apart[0..n], hosted[0..n]) |a, b| alike += @intFromBool(std.meta.eql(a, b));
        std.debug.print("RIDE MERGE {d} of {d} rounds identical\n", .{ alike, n });
        try testing.expect(if (how == .exact) alike == n else 4 * alike >= n);
    }
    var truth = try Truth.open(pack, "fixtures/ride_rounds_engram.bin");
    defer truth.close();
    truth.one_prompt = true;
    var most: f64 = 0;
    for (ps[0].parts[0], ps[1].parts[0]) |apart, hosted| {
        // Each quartet reuses the first prompt and the same four exact histories.
        truth.seen.shrinkRetainingCapacity(8);
        try truth.measure(&.{ apart, hosted });
        if (how == .exact) most = @max(most, try furthestRide(apart, hosted));
    }
    if (comptime builtin.os.tag == .linux) try testing.expectEqual(0, answers.strangers);
    if (how != .exact) {
        try truth.tell(&.{ "apart", "hosted" });
        return truth.most(1);
    }
    std.debug.print("RIDE MERGE at most {d:.7} apart, {d} writers excluded from reference\n", .{ most, truth.left_out });
    try testing.expectEqual(0, truth.left_out);
    try testing.expect(most < 0.005);
    return truth.most(1);
}

/// A round of others inside a prompt's last chunk, against the same round behind the prompt: the prompt's logits and state, every writer's round and
/// state. The experts' launches differ, so `Truth` judges.
pub fn rideRounds(comptime P: type, comptime pack: anytype, comptime truth: []const u8) !void {
    if (comptime !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    try rideRoundsAs(P, pack, truth, .metal);
}

/// The same in exact arithmetic, where both forms must leave the same numbers. `slow`: only to write the states.
pub fn rideRoundsExact(comptime P: type, comptime pack: anytype, comptime truth: []const u8, slow: bool) !void {
    if (comptime !answered or !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    if (slow and std.c.getenv("TRUTH") == null) return error.SkipZigTest;
    try rideRoundsAs(P, pack, truth, .exact);
}

/// `rideRounds` itself without a chip, its rounding drawn from `seed`.
pub fn rideRoundsRounded(comptime P: type, comptime pack: anytype, comptime truth: []const u8, seed: u64) !void {
    if (comptime !answered or !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    try rideRoundsAs(P, pack, truth, .{ .rounded = seed });
}

/// A prompt from `pos` on, its last rows starting at `at`. A server without `begin_prompt_at` cuts every prompt ahead of its last id.
fn beginPrompt(comptime P: type, m: *P.Model, slot: u32, ids: []const u32, pos: usize, at: usize) abi.Verdict {
    const h = P.table.cache.aux.?;
    if (comptime @hasField(abi.AuxHooks, "begin_prompt_at")) return h.begin_prompt_at.?(m, slot, .of(ids), .{}, pos, at);
    return h.begin_prompt(m, slot, .of(ids), .{}, pos, true);
}

/// A prompt and a round of `writers` in each `Form`: the passes apart, the round inside the prompt's last chunk, and there with its next attention
/// in the wait for the prompt's sum (`ride_rounds.goesAhead`).
fn Riding(comptime P: type, comptime writers: usize) type {
    return struct {
        const Self = @This();
        const Form = enum { apart, inside };
        const forms = std.enums.values(Form).len;
        len: usize,
        from: usize = 0,
        /// The request ablates every layer's attention.
        ablated: bool = false,
        /// Which ids the writers have.
        text: usize,
        rides: bool,
        /// The form of this run: each settles by itself.
        form: Form = .apart,
        how: Arithmetic,
        arena: std.heap.ArenaAllocator,
        logits: [2][forms]A = @splat(@splat(.{ .ctx = null })),
        parts: [2][forms]std.ArrayList(Part) = @splat(@splat(.empty)),
        rounds: [2][forms][writers]abi.Round = undefined,
        ran: [forms]u32 = undefined,

        const Host = struct {
            m: *P.Model,
            outs: *[writers]abi.Round,
            calls: usize = 0,

            fn round(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
                const h: *@This() = @ptrCast(@alignCast(ctx.?));
                h.calls += 1;
                var fs: [writers]abi.Forward = undefined;
                var outs: [writers]abi.ForwardOut = @splat(.{});
                for (&fs, 0..) |*f, i| f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .slots = .of(slots[i..][0..1]),
                    .tokens = .of(tokens[i..][0..1]),
                    .positions = .of(starts[i..][0..1]),
                    .accept_cap = 2,
                    // Two copies force three rows a writer, enough for the forms of a wide round.
                    .draft_ids = if (writers > 4) .of(&[2]u32{ 7, 7 }) else .{},
                    .settles_round = true,
                };
                const v = P.drafter.step_group.?(h.m, &fs, &outs, writers);
                for (&outs, h.outs) |*o, *r| r.* = o.round;
                return v;
            }
        };
        const slots: [writers]u32 = @as([8]u32, .{ 91, 4, 17, 60, 33, 72, 12, 45 })[0..writers].*;
        const starts: [writers]u32 = @as([8]u32, .{ 5, 11, 8, 30, 14, 7, 21, 9 })[0..writers].*;
        const tokens: [writers]u32 = @as([8]u32, .{ 3, 41, 9, 2, 17, 28, 5, 63 })[0..writers].*;

        fn deinit(p: *Self) void {
            for (&p.logits) |*row| for (row) |*x| dsv41.hold(x, .{ .ctx = null });
            p.arena.deinit();
        }

        fn run(p: *Self, rank: usize, m: *P.Model) !void {
            var ids: [4400]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            last_rows.set(p.rides);
            const f: usize = @backingInt(p.form);
            p.how.form(f);
            ride_rounds.set(p.form != .apart);
            for (slots, starts, 0..) |slot, n, i| _ = mlx.mlx_array_free(try P.forward(m, slot, ids[i + 7 * p.text ..][0..n], 0, .last_row, null));
            defer for (slots) |slot| P.table.release_slot.?(m, slot);
            const slot: u32 = 200;
            defer P.table.release_slot.?(m, slot);
            if (p.from > 0) _ = mlx.mlx_array_free(try P.forward(m, slot, ids[0..p.from], 0, .last_row, null));
            try testing.expect(beginPrompt(P, m, slot, ids[0 .. p.from + p.len], p.from, p.from + p.len - 4).isOk());
            if (p.ablated) m.slots.get(slot).?.ablation = try unitArm(m.mdl);
            var host: Host = .{ .m = m, .outs = &p.rounds[rank][f] };
            const company: ride_rounds.Company = .{ .ctx = &host, .decoding = writers, .round = &Host.round };
            const out = &p.logits[rank][f];
            dsv41.hold(out, .{ .ctx = null });
            out.* = try P.hosting(m, slot, ids[p.from..][0..p.len], p.from, &company);
            try mlx.check(mlx.mlx_array_eval(out.*));
            try testing.expectEqual(@intFromBool(p.form != .apart), host.calls);
            if (p.form == .apart) try testing.expect(Host.round(&host).isOk());
            p.ran[f] = ride_rounds.ran[0];
            const to = &p.parts[rank][f];
            to.clearRetainingCapacity();
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            try addRidePart(p.arena.allocator(), to, &sc, "logits", out.*);
            for ([_]u32{slot} ++ slots, 0..) |of, i| {
                const st = m.slots.get(of).?;
                try dspark.catchUp(m.mdl, std.heap.c_allocator, &.{st});
                if (i > 0) try addCommitted(p.arena.allocator(), to, &p.rounds[rank][f][i - 1]);
                try stateParts(p.arena.allocator(), to, if (of == slot) "prompt's" else "writers'", m.mdl, st);
            }
        }
    };
}

fn rideRoundsAs(comptime P: type, comptime pack: anytype, comptime truth: []const u8, how: Arithmetic) !void {
    how.begin();
    defer Arithmetic.end();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    const window = pair.ranks[0].mdl.cfg.sliding_window;
    for (pair.ranks) |m| m.mdl.ced_min_skip = window;
    const was = .{ ride_rounds.least_writers, ride_rounds.least_rows };
    ride_rounds.least_writers = 3;
    ride_rounds.least_rows = 8;
    defer {
        ride_rounds.least_writers = was[0];
        ride_rounds.least_rows = was[1];
    }
    defer ride_rounds.set(true);
    defer last_rows.set(true);
    const writers = 4;
    const Program = Riding(P, writers);
    var t: Truth = try .open(pack, truth);
    defer t.close();
    var alike: usize = 0;
    var rounds: usize = 0;
    var most: f64 = 0;
    // One span and several, the last rows in the chunk and behind it. A chunk of `region_rows` and fewer takes no round.
    for ([_]bool{ false, true }) |rides| for ([_]usize{ 21, 25, 58, 97, 130 }, 0..) |len, text| {
        var p: Program = .{ .len = len, .text = text, .rides = rides, .how = how, .arena = .init(testing.allocator) };
        defer p.deinit();
        errdefer std.debug.print("ride rounds: {d} ids, rides {}\n", .{ len, rides });
        defer if (comptime builtin.os.tag == .linux) answers.forget();
        for ([_]Program.Form{ .apart, .inside }, 0..) |form, f| {
            p.form = form;
            try pair.settle(&p);
            try testing.expect(try same(p.logits[0][f], p.logits[1][f]));
            for (p.parts[0][f].items, p.parts[1][f].items) |a, b| try testing.expectEqualSlices(f32, a.x, b.x);
            try testing.expectEqualDeep(p.rounds[0][f], p.rounds[1][f]);
        }
        try testing.expectEqualSlices(u32, &.{ 0, 1 }, p.ran[0..2]);
        for (p.rounds[0][0], p.rounds[0][1]) |a, b| alike += @intFromBool(std.meta.eql(a, b));
        rounds += writers;
        const parts = try alikeParts(p.arena.allocator(), &.{ p.parts[0][0].items, p.parts[0][1].items });
        const near = try furthestRide(parts[0], parts[1]);
        most = @max(most, near);
        std.debug.print("RIDE ROUNDS {d} ids, rides {}: the two forms at most {d:.7} apart\n", .{ len, rides, near });
        if (how == .exact) {
            // The last rows leave the same behind the chunk and in it.
            if (!rides) try t.add(p.parts[0][0].items);
            continue;
        }
        try partsAt(parts[0], parts[1], window);
        if (rides and t.seen.items.len == t.known.len) t.seen.shrinkRetainingCapacity(8);
        try t.measure(&.{ p.parts[0][0].items, p.parts[0][1].items });
    };
    if (how == .exact) {
        // As in `lastRowsAs`.
        try testing.expect(most < 0.005 and alike == rounds);
        return t.settle();
    }
    std.debug.print("RIDE ROUNDS: {d} of {d} rounds the same in both forms, {d} left out of the measure\n", .{ alike, rounds, t.left_out });
    try t.verdict(&.{ "apart", "inside" });
    // A near tie of two tokens may go either way: drawn rounding leaves half of the release pack's rounds the same, a broken one hardly any.
    try testing.expect(4 * alike >= rounds);
}

/// What a pass with pictures leaves, on both ranks.
fn Seen(comptime P: type, comptime token: u32) type {
    return struct {
        len: usize,
        arena: std.heap.ArenaAllocator,
        parts: [2]std.ArrayList(Part) = @splat(.empty),

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            var ids: [4400]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            // Inside a span, over the cut of the first Mac's pieces and over the cut of both Macs' rows.
            const shown = [_][2]usize{ .{ 3, 9 }, .{ 506, 518 }, .{ 1020, 1030 } };
            for (shown) |x| @memset(ids[x[0]..x[1]], token);
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            var of: [28]i32 = undefined;
            for (&of, 0..) |*x, i| x.* = @intCast(40 + i * 11 % 50);
            const media = try sc.astype(try m.mdl.embed.rows(&sc, try sc.ints(&of, &.{of.len}), m.mdl.act), .float32);
            const slot = 2;
            defer P.table.release_slot.?(m, slot);
            try testing.expect(P.table.cache.aux.?.begin_prompt(m, slot, .of(ids[0..p.len]), .{}, 0, true).isOk());
            const y = try P.seen(m, slot, ids[0..p.len], 0, media);
            defer _ = mlx.mlx_array_free(y);
            const a = p.arena.allocator();
            try addRidePart(a, &p.parts[rank], &sc, "logits", y);
            try stateParts(a, &p.parts[rank], "prompt's", m.mdl, m.slots.get(slot).?);
        }
    };
}

/// How often a pass of `len` rows runs each half of `forms.Form.pieces`, both ranks: the experts' input in every encoder layer, and their sum ahead of each
/// layer that reads the stream as it is, unless a round rides in the pass.
fn piecesOf(mdl: *const dsv41.Dsv41Model, len: usize, ridden: bool) [2]usize {
    if (!prompt_forms.of(len).pieces) return .{ 0, 0 };
    var plain: usize = 0;
    for (1..mdl.ced_split.?) |li| {
        for (mdl.engrams) |e| {
            if (e.layer == li) break;
        } else plain += 1;
    }
    return .{ 2 * mdl.ced_split.?, if (ridden) 0 else 2 * plain };
}

fn piecesRan(want: [2]usize) !void {
    try testing.expectEqual(want, [2]usize{ prompt_forms.ran.inputs, prompt_forms.ran.sums });
}

/// How many layers rank `r`'s last run sent in the order that `forms.Form.pieces` gains from: a piece of the experts' input (packed words, one axis)
/// between the sums of two spans, and both pieces of the experts' sum, the shorter first, ahead of the next layer's first two packs.
fn piecesAhead(r: usize, hidden: usize) [2]usize {
    const sent = Group.parts[r].items;
    var n = [2]usize{ 0, 0 };
    for (1..sent.len -| 3) |i| {
        const spans = [2]usize{ rowsOf(sent[i - 1], hidden), rowsOf(sent[i + 1], hidden) };
        if (isPack(sent[i]) and spans[0] == dsv41.SPAN and spans[1] == dsv41.SPAN) n[0] += 1;
        const first = rowsOf(sent[i], hidden);
        if (first > dsv41.SPAN and rowsOf(sent[i + 1], hidden) >= first and isPack(sent[i + 2]) and isPack(sent[i + 3])) n[1] += 1;
    }
    return n;
}

/// The rows of a sum of whole rows; 0 for anything else.
fn rowsOf(x: A, hidden: usize) usize {
    const sh = mlx.getShape(x);
    return if (sh.len == 2 and sh[1] == @as(c_int, @intCast(hidden))) @intCast(sh[0]) else 0;
}

fn isPack(x: A) bool {
    return mlx.getShape(x).len == 1;
}

/// Every pass's rows in one piece, or in two where the table says so.
fn inPieces(on: bool) void {
    prompt_forms.whole = !on;
    prompt_forms.ran = .{};
}

/// A pass whose form has each Mac's rows in two pieces, against the same pass in one piece: the logits and all that the prompt and four writers' round
/// leave, alone and with the round inside. What a piece computes in other launches rounds alike to about 1e-6 in exact arithmetic. Planted at 2,048 rows,
/// where both Macs have as many: the two Macs' heads, or shared rows, of the first piece in each other's place. On the chip (`.metal`) no word moves.
/// An ablation changes a layer's attention sum whole, so such a request's rows stay in one piece. On a server that lets no round into a prompt's pass
/// every length runs alone.
pub fn rowPieces(comptime P: type, comptime pack: anytype, how: Arithmetic, lengths: []const Lengths) !void {
    if (how == .metal) {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    } else if (comptime !answered) return error.SkipZigTest;
    const where: mlx.mlx_device_type = if (how == .metal) .gpu else .cpu;
    how.begin();
    defer Arithmetic.end();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    for (pair.ranks) |m| {
        m.mdl.ced_min_skip = m.mdl.cfg.sliding_window;
        m.mdl.span = dsv41.SPAN;
    }
    const was = ride_rounds.least_writers;
    ride_rounds.least_writers = 3;
    defer ride_rounds.least_writers = was;
    defer ride_rounds.set(true);
    defer last_rows.set(true);
    defer inPieces(true);
    defer prompt_forms.swapped = .none;
    const Program = Riding(P, 4);
    for (lengths, 0..) |x, text| for ([_]Program.Form{ .apart, .inside }, [_]bool{ x.apart or !ride_rounds.available, x.inside and ride_rounds.available }) |form, runs| {
        if (!runs) continue;
        defer if (comptime builtin.os.tag == .linux) answers.forget();
        const f: usize = @backingInt(form);
        var base: Program = .{ .len = x.len, .from = x.from, .ablated = x.ablated, .text = text, .rides = true, .how = how, .form = form, .arena = .init(testing.allocator) };
        defer base.deinit();
        inPieces(false);
        try pair.live(&base, where);
        try piecesRan(.{ 0, 0 });
        const exchanges = Group.calls[0].items.len;
        for (std.enums.values(@TypeOf(prompt_forms.swapped))) |planted| {
            // The CPU has no answer to the attention's launch over halves, so heads show nothing there.
            if (planted != .none and (x.len != 2048 or planted == .heads and how == .halves)) continue;
            errdefer std.debug.print("row pieces: {d} rows, {t}, planted {t}\n", .{ x.len, form, planted });
            var p: Program = .{ .len = x.len, .from = x.from, .ablated = x.ablated, .text = text, .rides = true, .how = how, .form = form, .arena = .init(testing.allocator) };
            defer p.deinit();
            inPieces(true);
            prompt_forms.swapped = planted;
            defer prompt_forms.swapped = .none;
            try pair.live(&p, where);
            try sameCalls();
            const want = if (x.ablated) [2]usize{ 0, 0 } else piecesOf(pair.ranks[0].mdl, x.len, form == .inside);
            try piecesRan(want);
            try testing.expectEqual(x.len >= 1793 and x.len < 3840 and !x.ablated, want[0] > 0);
            // The halves of a cut pass overlap, so there a pack stands between two sums anyway.
            if (want[0] > 0) for (0..2) |r| try testing.expectEqual([2]usize{ want[0] / 2, want[1] / 2 }, piecesAhead(r, pair.ranks[r].mdl.cfg.hidden_size));
            // A layer's input to the experts crosses in two, and so do its sum and the heads' rows of the layer behind it.
            try testing.expectEqual(exchanges + want[0] / 2 + want[1], Group.calls[0].items.len);
            try testing.expect(form == .apart or p.ran[f] > 0);
            try testing.expect(try same(p.logits[0][f], p.logits[1][f]));
            for (p.parts[0][f].items, p.parts[1][f].items) |a, b| try testing.expectEqualSlices(f32, a.x, b.x);
            const far = try furthestRide(base.parts[0][f].items, p.parts[0][f].items);
            std.debug.print("ROW PIECES {d} rows, {t}, planted {t}: {e:.1} from one piece\n", .{ x.len, form, planted, far });
            const limit: f64 = switch (how) {
                .exact => 1e-4,
                .metal => 0,
                else => 1.0 / 256.0,
            };
            try testing.expect(if (planted == .none) far <= limit else far > 1e-2);
        }
    };
    if (comptime builtin.os.tag == .linux) {
        if (how == .halves) try testing.expect(answers.combined > 0) else try testing.expectEqual(0, answers.strangers);
    }
}

/// A pass's rows, and whether it runs alone, with a round inside, or both.
pub const Lengths = struct { len: usize, from: usize = 0, apart: bool = false, inside: bool = false, ablated: bool = false };

/// `rowPieces` of a pass with pictures, two of them over a cut: its router takes other biases for their rows.
pub fn rowPiecesSeen(comptime P: type, comptime pack: anytype, comptime token: u32, lengths: []const usize) !void {
    if (comptime !answered) return error.SkipZigTest;
    const how: Arithmetic = .exact;
    how.begin();
    defer Arithmetic.end();
    var pair: Pair(P) = undefined;
    try pair.open(pack, false);
    defer pair.close();
    how.begin();
    for (pair.ranks) |m| {
        m.mdl.ced_min_skip = m.mdl.cfg.sliding_window;
        m.mdl.span = dsv41.SPAN;
    }
    defer inPieces(true);
    for (lengths) |len| {
        defer answers.forget();
        var runs: [2]Seen(P, token) = undefined;
        for (&runs) |*p| p.* = .{ .len = len, .arena = .init(testing.allocator) };
        defer for (&runs) |*p| p.arena.deinit();
        for (&runs, [_]bool{ false, true }) |*p, on| {
            inPieces(on);
            try pair.live(p, .cpu);
            try sameCalls();
            try piecesRan(piecesOf(pair.ranks[0].mdl, len, false));
            for (p.parts[0].items, p.parts[1].items) |x, y| try testing.expectEqualSlices(f32, x.x, y.x);
        }
        const far = try furthestRide(runs[0].parts[0].items, runs[1].parts[0].items);
        std.debug.print("ROW PIECES {d} rows with pictures: {e:.1} from one piece\n", .{ len, far });
        try testing.expect(far < 1e-4);
    }
}

/// A prompt read with each form of its last rows, on both ranks.
fn LastRows(comptime P: type) type {
    return struct {
        const Form = enum { own_pass, riding, short_replay };
        const forms = std.enums.values(Form).len;
        len: usize,
        behind: usize,
        /// The rows of a kept start the prompt goes on from.
        from: usize,
        /// The form of this run: each settles by itself.
        form: Form = .own_pass,
        how: Arithmetic,
        arena: std.heap.ArenaAllocator,
        logits: [2][forms]A = @splat(@splat(.{ .ctx = null })),
        /// What the state kept and then the state left hold, and the logits.
        parts: [2][forms]std.ArrayList(Part) = @splat(@splat(.empty)),
        rode: [forms]u32 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            const h = P.table.cache.aux.?;
            var ids: [160]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            const at = p.len - p.behind;
            var start: abi.Handle = null;
            defer h.free(m, start);
            last_rows.set(false);
            // The kept start is every form's.
            p.how.form(7);
            if (p.from > 0) {
                try testing.expect(h.begin_prompt_at.?(m, 1, .of(ids[0 .. p.from + 1]), .{}, 0, p.from).isOk());
                _ = mlx.mlx_array_free(try P.forward(m, 1, ids[0 .. p.from + 1], 0, .last_row, null));
                try testing.expect(h.snapshot(m, 1, &start).isOk() and start != null);
                P.table.release_slot.?(m, 1);
            }
            const f: usize = @backingInt(p.form);
            p.how.form(f);
            last_rows.set(p.form != .own_pass);
            last_rows.short_replay = p.form == .short_replay;
            defer last_rows.short_replay = false;
            const slot: u32 = @intCast(10 + f);
            defer P.table.release_slot.?(m, slot);
            if (p.from > 0) try testing.expect(h.restore_at(m, slot, start, p.from).isOk());
            try testing.expect(h.begin_prompt_at.?(m, slot, .of(ids[0..p.len]), .{}, p.from, at).isOk());
            const out = &p.logits[rank][f];
            dsv41.hold(out, .{ .ctx = null });
            out.* = try P.forward(m, slot, ids[p.from..p.len], p.from, .last_row, null);
            try mlx.check(mlx.mlx_array_eval(out.*));
            p.rode[f] = last_rows.ran[1];
            var kept: abi.Handle = null;
            defer h.free(m, kept);
            try testing.expect(h.snapshot(m, slot, &kept).isOk() and kept != null);
            try testing.expect(h.restore_at(m, slot + 10, kept, at).isOk());
            defer P.table.release_slot.?(m, slot + 10);
            const to = &p.parts[rank][f];
            to.clearRetainingCapacity();
            try stateParts(p.arena.allocator(), to, "kept", m.mdl, m.slots.get(slot + 10).?);
            const live = m.slots.get(slot).?;
            try testing.expectEqual(p.len, live.n);
            try dspark.catchUp(m.mdl, std.heap.c_allocator, &.{live});
            try stateParts(p.arena.allocator(), to, "left", m.mdl, live);
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            try addRidePart(p.arena.allocator(), to, &sc, "logits", out.*);
        }
    };
}

/// Length, last rows, rows of a kept start. One span, several, with and without a replay, both parities of the open groups, and few rows as a step
/// runs them.
const last_rows_cases = [_][3]usize{ .{ 12, 4, 0 }, .{ 25, 4, 0 }, .{ 58, 4, 0 }, .{ 97, 1, 0 }, .{ 97, 4, 0 }, .{ 130, 5, 0 }, .{ 60, 4, 31 }, .{ 129, 4, 32 } };

/// A prompt whose last rows ride in the pass before them, against the same prompt with a pass of its own for them, fresh and behind a kept state: the
/// state kept and the state left. `Truth` judges, and a replay without the riding rows, which leaves the decoder's oldest window rows out, must fail it.
pub fn lastRows(comptime P: type, comptime pack: anytype, comptime truth: []const u8) !void {
    if (comptime !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    try lastRowsAs(P, pack, truth, .metal);
}

/// The same in exact arithmetic, where both forms must leave the same numbers: what `lastRows` finds between them is rounding. `slow`: only to write
/// the states.
pub fn lastRowsExact(comptime P: type, comptime pack: anytype, comptime truth: []const u8, slow: bool) !void {
    if (comptime !answered or !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    if (slow and std.c.getenv("TRUTH") == null) return error.SkipZigTest;
    try lastRowsAs(P, pack, truth, .exact);
}

/// `lastRows` itself without a chip, its rounding drawn from `seed`.
pub fn lastRowsRounded(comptime P: type, comptime pack: anytype, comptime truth: []const u8, seed: u64) !void {
    if (comptime !answered or !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    try lastRowsAs(P, pack, truth, .{ .rounded = seed });
}

fn lastRowsAs(comptime P: type, comptime pack: anytype, comptime truth: []const u8, how: Arithmetic) !void {
    how.begin();
    defer Arithmetic.end();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    // The load's own launches do not count.
    how.begin();
    const window = pair.ranks[0].mdl.cfg.sliding_window;
    for (pair.ranks) |m| m.mdl.ced_min_skip = window;
    defer last_rows.set(true);
    defer last_rows.short_replay = false;
    const Program = LastRows(P);
    var t: Truth = try .open(pack, truth);
    defer t.close();
    var least: f64 = 1;
    var most: f64 = 0;
    for (last_rows_cases) |c| {
        var p: Program = .{ .len = c[0], .behind = c[1], .from = c[2], .how = how, .arena = .init(testing.allocator) };
        defer p.arena.deinit();
        defer for (&p.logits) |*row| for (row) |*x| dsv41.hold(x, .{ .ctx = null });
        errdefer std.debug.print("last rows: {any}\n", .{c});
        defer if (comptime builtin.os.tag == .linux) answers.forget();
        for (std.enums.values(Program.Form), 0..) |form, f| {
            p.form = form;
            try pair.settle(&p);
            try testing.expect(try same(p.logits[0][f], p.logits[1][f]));
            for (p.parts[0][f].items, p.parts[1][f].items) |x, y| try testing.expectEqualSlices(f32, x.x, y.x);
        }
        try testing.expectEqualSlices(u32, &.{ 0, @intCast(c[1]), @intCast(c[1]) }, &p.rode);
        const near = try furthestRide(p.parts[0][0].items, p.parts[0][1].items);
        const fault = try furthestRide(p.parts[0][0].items, p.parts[0][2].items);
        most = @max(most, near);
        // Without a replay the fault changes nothing.
        if (c[0] - c[1] - c[2] >= 2 * window) least = @min(least, fault);
        std.debug.print("LAST ROWS {any}: riding at most {d:.7} from the own pass, a short replay {d:.4}\n", .{ c, near, fault });
        if (how == .exact) {
            try t.add(p.parts[0][0].items);
            continue;
        }
        try partsAt(p.parts[0][0].items, p.parts[0][1].items, window);
        try t.measure(&.{ p.parts[0][0].items, p.parts[0][1].items, p.parts[0][2].items });
    }
    if (how == .exact) {
        // A number on the edge between two of a window's 8-bit codes may still take either: a few of 4,096.
        try testing.expect(most < 0.005 and least > 0.1);
        return t.settle();
    }
    try t.verdict(&.{ "own pass", "riding", "short replay" });
    try testing.expect(t.most(2) > Truth.limit);
}

pub fn prefixes(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    // The same launches leave the same words. Where the last rows ride, `prefixesExact` holds both to the same numbers and `lastRows` the chip to the
    // exact ones: over 96 prompts of 20 to 200 ids the state left by a riding prompt lay 0.999 times as far off as by a pass of its own (95 %
    // 0.986 to 1.013), while one prompt's logits may turn with an expert's pick. So only the ranks and what is kept are compared here.
    try checkPrefixes(P, &pair, false, null);
    try checkPrefixes(P, &pair, true, std.math.inf(f64));
}

/// Cold against restored in exact arithmetic, the cold prompt's last rows riding: they leave the same numbers.
pub fn prefixesExact(comptime P: type, comptime pack: anytype) !void {
    if (comptime !answered) return error.SkipZigTest;
    const how: Arithmetic = .exact;
    how.begin();
    defer Arithmetic.end();
    how.form(0);
    defer answers.forget();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    // The load's own launches do not count.
    how.begin();
    try checkPrefixes(P, &pair, true, 0.005);
    try testing.expectEqual(0, answers.strangers);
}

/// A row of length 1 for each of `rows`, always the same ones.
fn unitRows(rows: usize, hidden: usize) ![]f32 {
    const out = try testing.allocator.alloc(f32, rows * hidden);
    var rng = std.Random.DefaultPrng.init(41);
    for (0..rows) |l| {
        const row = out[l * hidden ..][0..hidden];
        var norm: f32 = 0;
        for (row) |*x| {
            x.* = rng.random().floatNorm(f32);
            norm += x.* * x.*;
        }
        for (row) |*x| x.* /= @sqrt(norm);
    }
    return out;
}

/// An ablation of every layer's attention, as `ablation.arm` leaves a request's on its state.
fn unitArm(mdl: *const dsv41.Dsv41Model) !ablation.Arm {
    const rows = mdl.n_layers + 1;
    const words = try unitRows(rows, mdl.cfg.hidden_size);
    defer testing.allocator.free(words);
    const table = mlx.mlx_array_new_data(words.ptr, &.{ @intCast(rows), @intCast(mdl.cfg.hidden_size) }, 2, .float32);
    defer _ = mlx.mlx_array_free(table);
    const arm: ablation.Arm = .{ .write = table, .read = table, .rows = rows, .strength = 8, .key = 5, .shared = false };
    return arm.retain();
}

/// Every path a request's rows take ablates alike on both ranks: a prompt in one span and in several, a step alone and beside
/// another request, draft rounds and a restored prefix. A profile that writes nothing leaves the plain words, and a row
/// beside an ablated one keeps its bytes. How far the paths round apart is printed.
pub fn ablations(comptime P: type, comptime pack: anytype) !void {
    if (comptime !P.config.host_ablation) return error.SkipZigTest else {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
        var pair: Pair(P) = undefined;
        try pair.open(pack, true);
        defer pair.close();
        const cfg = P.config.of(&pair.parsed);
        const rows: usize = cfg.num_hidden_layers + 1;
        const size = rows * cfg.hidden_size;
        const write = try unitRows(rows, cfg.hidden_size);
        defer testing.allocator.free(write);
        const none = try testing.allocator.alloc(f32, size);
        defer testing.allocator.free(none);
        @memset(none, 0);
        const Program = struct {
            const Run = enum { plain, nothing, plain_whole, whole, spans, alone, plain_step, beside, beside_written, beside_plain, restored };
            const kept = std.enums.values(Run).len;
            write: []const f32,
            none: []const f32,
            rows: u32,
            prompt: [97]u32 = undefined,
            logits: [2][kept]A = @splat(@splat(.{ .ctx = null })),
            steps: [2][6]u32 = undefined,
            drafted: [2][6]u32 = undefined,
            /// The state after the draft rounds, and after the same rounds without the ablation.
            left: [2][2]u64 = undefined,

            /// One host forward over `slots`, `tables[k]` its slot k's write rows (read rows too), null for a plain one.
            fn forward(p: *const @This(), m: *P.Model, slots: []const u32, ids: []const u32, pos: []const u32, tables: []const ?[]const f32) !A {
                var ask: Ask = undefined;
                const abl = try ask.of(p, tables);
                defer ask.deinit();
                const f: abi.Forward = .{ .mode = if (slots.len > 1) .batched_rows else if (pos[0] == 0) .prefill else .decode, .logits = .last_row, .rows = @intCast(ids.len / slots.len), .tokens = .of(ids), .slots = .of(slots), .positions = .of(pos), .ablation = abl };
                var out: abi.ForwardOut = .{};
                const v = P.table.forward(m, &f, &out);
                if (!v.isOk()) return error.Forward;
                return .{ .ctx = out.logits.ctx };
            }

            const Ask = struct {
                w: A,
                q: A,
                strengths: [2]f32 = @splat(0),
                keys: [2]u64 = @splat(0),
                counts: [2]u32 = @splat(0),
                sites: [2]u8 = @splat(0),
                abl: abi.Ablation = .{},

                fn of(a: *Ask, p: *const Prog, tables: []const ?[]const f32) !*const abi.Ablation {
                    a.* = .{ .w = undefined, .q = undefined };
                    const words = try testing.allocator.alloc(f32, tables.len * p.write.len);
                    defer testing.allocator.free(words);
                    @memset(words, 0);
                    for (tables, 0..) |t, k| if (t) |x| @memcpy(words[k * x.len ..][0..x.len], x);
                    const sh = [_]c_int{ @intCast(tables.len), @intCast(p.rows), @intCast(p.write.len / p.rows) };
                    a.w = mlx.mlx_array_new_data(words.ptr, &sh, 3, .float32);
                    for (0..tables.len) |k| @memcpy(words[k * p.write.len ..][0..p.write.len], p.write);
                    a.q = mlx.mlx_array_new_data(words.ptr, &sh, 3, .float32);
                    for (tables, 0..) |t, k| if (t) |x| {
                        a.strengths[k] = 8;
                        a.keys[k] = if (x.ptr == p.none.ptr) 3 else 5;
                        a.counts[k] = p.rows;
                        a.sites[k] = abi.ablation_site_attn;
                    };
                    const n = tables.len;
                    a.abl = .{ .directions = .{ .ctx = a.w.ctx }, .reads = .{ .ctx = a.q.ctx }, .strengths = .of(a.strengths[0..n]), .keys = .of(a.keys[0..n]), .rows = .of(a.counts[0..n]), .sites = .of(a.sites[0..n]) };
                    return &a.abl;
                }

                fn deinit(a: *Ask) void {
                    _ = mlx.mlx_array_free(a.w);
                    _ = mlx.mlx_array_free(a.q);
                }
            };
            const Prog = @This();

            fn keep(p: *@This(), r: usize, which: Run, x: A) !void {
                const o = &p.logits[r][@backingInt(which)];
                if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
                o.* = x;
                try mlx.check(mlx.mlx_array_eval(x));
            }

            fn best(x: A) !u32 {
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_array_eval(x));
                const v = (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
                return @intCast(std.mem.indexOfMax(f32, v));
            }

            /// One step of two fresh requests over the prompt, each under its own table.
            fn shared(p: *const @This(), m: *P.Model, ids: [2]u32, tables: [2]?[]const f32) !A {
                const slots = [_]u32{ 5, 6 };
                defer for (slots) |slot| P.table.release_slot.?(m, slot);
                for (slots, tables) |slot, t| _ = try best(try p.forward(m, &.{slot}, &p.prompt, &.{0}, &.{t}));
                return p.forward(m, &slots, &ids, &@as([2]u32, @splat(p.prompt.len)), &tables);
            }

            /// The request's greedy tokens by draft rounds that ablate by `strength`, and the state they leave.
            fn rounds(p: *const @This(), m: *P.Model, strength: f32, got: *[6]u32) !u64 {
                m.ahead.clear();
                got[0] = try best(try p.forward(m, &.{6}, &p.prompt, &.{0}, &.{p.write}));
                const st = m.slots.get(6).?;
                st.ablation.?.strength = strength;
                var at: usize = 1;
                var next = got[0];
                var pos: u32 = p.prompt.len;
                // As many rounds whatever they keep: `Pair.settle` matches the ranks' collectives by their order.
                for (1..got.len) |_| {
                    var ask: Ask = undefined;
                    const abl = try ask.of(p, &.{p.write});
                    defer ask.deinit();
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{next}), .slots = .of(&.{6}), .positions = .of(&.{pos}), .accept_cap = 3, .ablation = abl };
                    var out: abi.ForwardOut = .{};
                    if (!P.drafter.step(m, &f, &out).isOk()) return error.Round;
                    next = out.round.next_token;
                    pos = @intCast(out.round.position);
                    // A round's tokens start with the one it was given; the next token follows them.
                    for (out.round.tokens[1..out.round.n]) |id| if (at < got.len) {
                        got[at] = id;
                        at += 1;
                    };
                    if (at < got.len) {
                        got[at] = next;
                        at += 1;
                    }
                }
                const left = try digest(m.mdl, st);
                P.table.release_slot.?(m, 6);
                return left;
            }

            fn run(p: *@This(), r: usize, m: *P.Model) !void {
                const n: u32 = p.prompt.len;
                const spans = m.mdl.span;
                defer m.mdl.span = spans;
                m.ahead.clear();
                const release = P.table.release_slot.?;
                for (1..7) |slot| release(m, @intCast(slot));
                try p.keep(r, .plain, try p.forward(m, &.{1}, &p.prompt, &.{0}, &.{null}));
                try p.keep(r, .nothing, try p.forward(m, &.{2}, &p.prompt, &.{0}, &.{p.none}));
                try p.keep(r, .spans, try p.forward(m, &.{3}, &p.prompt, &.{0}, &.{p.write}));
                m.mdl.span = 4 * spans;
                try p.keep(r, .whole, try p.forward(m, &.{4}, &p.prompt, &.{0}, &.{p.write}));
                try p.keep(r, .plain_whole, try p.forward(m, &.{5}, &p.prompt, &.{0}, &.{null}));
                release(m, 5);
                m.mdl.span = spans;
                try p.keep(r, .alone, try p.forward(m, &.{3}, &.{9}, &.{n}, &.{p.write}));
                try p.keep(r, .plain_step, try p.forward(m, &.{1}, &.{9}, &.{n}, &.{null}));
                try p.keep(r, .beside, try p.shared(m, .{ 9, 9 }, .{ p.write, p.none }));
                try p.keep(r, .beside_written, try p.shared(m, .{ 9, 11 }, .{ p.write, p.write }));
                try p.keep(r, .beside_plain, try p.shared(m, .{ 9, 9 }, .{ null, p.none }));

                // The request's greedy tokens by steps, then by draft rounds from the same prompt.
                const ids = &p.steps[r];
                ids[0] = try best(try p.forward(m, &.{5}, &p.prompt, &.{0}, &.{p.write}));
                for (1..ids.len) |t| ids[t] = try best(try p.forward(m, &.{5}, ids[t - 1 ..][0..1], &.{n + @as(u32, @intCast(t)) - 1}, &.{p.write}));
                p.left[r][0] = try p.rounds(m, 8, &p.drafted[r]);
                var without: [6]u32 = undefined;
                p.left[r][1] = try p.rounds(m, 0, &without);

                // A restored prefix goes on under its own ablation, and under no other.
                const h = P.table.cache.aux.?;
                release(m, 4);
                try testing.expect(h.begin_prompt(m, 4, .of(&p.prompt), .{}, 0, true).isOk());
                _ = try best(try p.forward(m, &.{4}, &p.prompt, &.{0}, &.{p.write}));
                var snap: abi.Handle = null;
                try testing.expect(h.snapshot(m, 4, &snap).isOk() and snap != null);
                defer h.free(m, snap);
                try testing.expect(h.restore_at(m, 6, snap, n - 1).isOk());
                try testing.expectError(error.Forward, p.forward(m, &.{6}, p.prompt[n - 1 ..], &.{n - 1}, &.{null}));
                try testing.expect(h.begin_prompt(m, 6, .of(&p.prompt), .{}, n - 1, false).isOk());
                try p.keep(r, .restored, try p.forward(m, &.{6}, p.prompt[n - 1 ..], &.{n - 1}, &.{p.write}));
            }
        };
        var p: Program = .{ .write = write, .none = none, .rows = @intCast(rows) };
        for (&p.prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
        defer for (p.logits) |row| for (row) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        try pair.settle(&p);
        for (p.logits[0], p.logits[1]) |a, b| try testing.expect(try same(a, b));
        try testing.expectEqual(p.steps[0], p.steps[1]);
        try testing.expectEqual(p.drafted[0], p.drafted[1]);
        for (p.left) |left| try testing.expect(left[0] != left[1]);
        const got = struct {
            p: *const Program,
            fn row(g: @This(), which: Program.Run, k: usize) []const f32 {
                const x = g.p.logits[0][@backingInt(which)];
                const width: usize = @intCast(mlx.getShape(x)[1]);
                return mlx.mlx_array_data_float32(x).?[k * width ..][0..width];
            }
            fn gap(a: []const f32, b: []const f32) f32 {
                var most: f32 = 0;
                for (a, b) |x, y| most = @max(most, @abs(x - y));
                return most;
            }
        }{ .p = &p };
        try testing.expectEqualSlices(f32, got.row(.plain, 0), got.row(.nothing, 0));
        try testing.expectEqualSlices(f32, got.row(.spans, 0), got.row(.restored, 0));
        try testing.expectEqualSlices(f32, got.row(.beside_written, 0), got.row(.beside, 0));
        try testing.expectEqualSlices(f32, got.row(.beside_plain, 1), got.row(.beside, 1));
        // The ablation reaches each path: the same launch without it gives other words.
        try testing.expect(@TypeOf(got).gap(got.row(.plain_whole, 0), got.row(.whole, 0)) > 0);
        try testing.expect(@TypeOf(got).gap(got.row(.beside_plain, 0), got.row(.beside, 0)) > 0);
        const moved = @TypeOf(got).gap(got.row(.plain, 0), got.row(.spans, 0));
        const stepped = @TypeOf(got).gap(got.row(.plain_step, 0), got.row(.alone, 0));
        try testing.expect(moved > 0 and stepped > 0);
        const cuts = [_]f32{
            @TypeOf(got).gap(got.row(.spans, 0), got.row(.whole, 0)) / moved,
            @TypeOf(got).gap(got.row(.alone, 0), got.row(.beside, 0)) / stepped,
            @TypeOf(got).gap(got.row(.plain_step, 0), got.row(.beside, 1)) / stepped,
        };
        std.debug.print("PAIR ABLATION moved {d:.3} and {d:.3}; paths apart by {d:.4}, {d:.4} and {d:.4} of it; the first {d} of {d} drafted tokens are the plain steps'\n", .{ moved, stepped, cuts[0], cuts[1], cuts[2], std.mem.findDiff(u32, &p.steps[0], &p.drafted[0]) orelse p.steps[0].len, p.steps[0].len });
    }
}
/// A picture position's row in the tests: one hot at `(3 * i + 1) % 8`.
fn pictureRows(a: std.mem.Allocator, n: usize, hidden: usize, scale: f32) ![]f32 {
    const out = try a.alloc(f32, n * hidden);
    @memset(out, 0);
    for (0..n) |i| out[i * hidden + (3 * i + 1) % 8] = scale;
    return out;
}

fn mediaOf(rows: []const f32, hidden: usize) A {
    return mlx.mlx_array_new_data(rows.ptr, &[_]c_int{ 1, @intCast(rows.len / hidden), @intCast(hidden) }, 3, .float32);
}

/// Pictures through the host's table on the pair without layers, whose logits name the row a position holds: prompts cut
/// into chunks inside a picture, a boundary saved and resumed, and the key it is saved under.
fn checkPictures(comptime P: type, pair: *Pair(P)) !void {
    const a = testing.allocator;
    const token = 7;
    const DEAD = @import("deepseek_v41/engram.zig").Hash.DEAD;
    for (pair.ranks) |m| {
        m.mdl.cfg.dsv41_vision = true;
        m.mdl.cfg.image_token_id = token;
    }
    defer for (pair.ranks) |m| {
        m.mdl.cfg.dsv41_vision = false;
    };
    Group.echo = true;
    defer Group.echo = false;
    const Program = struct {
        /// The first prompt, then the longer one that starts with it. Its pictures cross the first chunk's end and the
        /// first prompt's end.
        ids: []const u32,
        first: usize,
        rows: []const f32,
        /// The last id's pick of the first prompt, of its resume, and of the longer prompt; what the all-rows step picks.
        picks: [2][3]u32 = undefined,
        every: [2][20]u32 = undefined,
        keys: [2][2]u64 = undefined,

        fn step(m: *P.Model, slot: u32, ids: []const u32, pos: usize, rows: []const f32, want: abi.Logits, out: []u32) !void {
            const media = mediaOf(rows, 8);
            defer _ = mlx.mlx_array_free(media);
            const f: abi.Forward = .{ .mode = .prefill, .logits = want, .rows = @intCast(ids.len), .tokens = .of(ids), .slots = .of(&.{slot}), .positions = .of(&.{@intCast(pos)}), .prefill = true, .media = .{ .ctx = if (rows.len == 0) null else media.ctx } };
            var o: abi.ForwardOut = .{};
            try testing.expect(P.table.forward(m, &f, &o).isOk());
            const logits: A = .{ .ctx = o.logits.ctx };
            defer _ = mlx.mlx_array_free(logits);
            var best = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(best);
            try mlx.check(mlx.mlx_argmax_axis(&best, logits, -1, false, m.s));
            try mlx.check(mlx.mlx_array_eval(best));
            try testing.expectEqual(out.len, mlx.mlx_array_size(best));
            @memcpy(out, mlx.mlx_array_data_uint32(best).?[0..out.len]);
        }

        fn capture(m: *P.Model, slot: u32, key: *u64) !abi.Handle {
            const h = P.table.cache.aux.?;
            var snap: abi.Handle = null;
            try testing.expect(h.snapshot(m, slot, &snap).isOk() and snap != null);
            var info: abi.AuxSnapshotInfo = .{};
            try testing.expect(h.describe(m, snap, &info).isOk());
            key.* = info.prefix_key;
            return snap;
        }

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            const h = P.table.cache.aux.?;
            P.dist.* = Group.ops(@intCast(r));
            defer for ([_]u32{ 1, 2, 3, 4 }) |slot| P.table.release_slot.?(m, slot);
            // Rank zero alone is shown the request's pictures.
            const request = mediaOf(p.rows, 8);
            defer _ = mlx.mlx_array_free(request);
            const shown: abi.Array = .{ .ctx = if (r == 0) request.ctx else null };
            const one = p.ids[0..p.first];
            const n_one = m.mdl.imageRows(one);
            try testing.expect(h.begin_prompt(m, 1, .of(one), shown, 0, true).isOk());
            try step(m, 1, one, 0, p.rows[0 .. n_one * 8], .last_row, p.picks[r][0..1]);
            for (m.slots.get(1).?.hist.items, one) |got, id| try testing.expectEqual(if (id == token) DEAD else id, got);
            const snap = try capture(m, 1, &p.keys[r][0]);
            defer h.free(m, snap);

            // An exact hit runs its last id alone, with that position's row.
            const at = one.len - 1;
            const last = p.rows[(n_one - 1) * 8 ..];
            try testing.expect(h.restore_at(m, 2, snap, at).isOk());
            try testing.expect(h.begin_prompt(m, 2, .of(one), shown, at, false).isOk());
            try step(m, 2, one[at..], at, last[0..8], .last_row, p.picks[r][1..2]);
            // The longer prompt goes on inside the picture, and its boundary holds both prompts' rows.
            try testing.expect(h.restore_at(m, 3, snap, at).isOk());
            try testing.expect(h.begin_prompt(m, 3, .of(p.ids), shown, at, true).isOk());
            try step(m, 3, p.ids[at..], at, last, .last_row, p.picks[r][2..3]);
            const longer = try capture(m, 3, &p.keys[r][1]);
            defer h.free(m, longer);

            try step(m, 4, p.ids[p.first - 15 ..][0..20], 0, last[0 .. 8 * 4], .all_rows, &p.every[r]);
        }
    };
    const first = 60000;
    var ids: [first + 40]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 3 % 7);
    // Five of its rows are the first chunk's, which no other five repeat.
    @memset(ids[32763..32783], token);
    @memset(ids[first - 1 .. first + 3], token);
    const rows = try pictureRows(a, 24, 8, 2);
    defer a.free(rows);
    var p: Program = .{ .ids = &ids, .first = first, .rows = rows };
    try pair.settle(&p);
    const hot = struct {
        fn hot(i: usize) u32 {
            return @intCast((3 * i + 1) % 8);
        }
    }.hot;
    var every: [20]u32 = undefined;
    for (&every, ids[first - 15 ..][0..20], 0..) |*w, id, i| w.* = if (id == token) hot(20 + i - 14) else id;
    // The all-rows step brings the same rows from its own start.
    for (p.picks, p.every, p.keys) |picks, got, keys| {
        try testing.expectEqual([3]u32{ hot(20), hot(20), ids[ids.len - 1] }, picks);
        try testing.expectEqual(every, got);
        try testing.expectEqual(p.keys[0], keys);
    }

    // The host finds a boundary by the key of the request it is about to serve, on rank zero.
    const m = pair.ranks[0];
    const h = P.table.cache.aux.?;
    const Key = struct {
        fn of(model: *P.Model, prefix: []const u32, shown: ?[]const f32) !u64 {
            const media = mediaOf(shown orelse &@as([8]f32, @splat(0)), 8);
            defer _ = mlx.mlx_array_free(media);
            var out: u64 = 0;
            try testing.expect(P.table.cache.aux.?.prefix_key(model, .of(prefix), .{ .ctx = if (shown == null) null else media.ctx }, &out).isOk());
            return out;
        }
    };
    const boundary = ids[0 .. first - 1];
    try testing.expectEqual(p.keys[0][0], try Key.of(m, boundary, rows));
    try testing.expectEqual(p.keys[0][1], try Key.of(m, ids[0 .. ids.len - 1], rows));
    // The same ids with another picture, one value of it, or none.
    const other = try a.dupe(f32, rows);
    defer a.free(other);
    other[19 * 8] += 0.5;
    try testing.expect(p.keys[0][0] != try Key.of(m, boundary, other));
    try testing.expect(p.keys[0][0] != try Key.of(m, boundary, null));
    // A picture past the boundary does not count, and one too short for it has no key.
    @memcpy(other, rows);
    other[20 * 8] += 0.5;
    try testing.expectEqual(p.keys[0][0], try Key.of(m, boundary, other));
    const short = mediaOf(rows[0 .. 8 * 8], 8);
    defer _ = mlx.mlx_array_free(short);
    var out: u64 = 0;
    try testing.expect(!h.prefix_key(m, .of(boundary), .{ .ctx = short.ctx }, &out).isOk());

    // One rank with another picture fails the prompt before its layers run.
    Group.begin(1);
    Group.begin(0);
    P.dist.* = Group.ops(0);
    try P.agree(&.{token}, &.{5}, .last_row);
    for ([_]u64{ 5, 6 }) |key| {
        Group.begin(1);
        if (key == 5) try P.agree(&.{token}, &.{key}, .last_row) else try testing.expectError(error.Dsv41TpRanksDisagree, P.agree(&.{token}, &.{key}, .last_row));
    }

    // Only a prompt step brings pictures, and exactly its own positions' rows.
    const st = try P.start(m, 9);
    defer P.table.release_slot.?(m, 9);
    const ok: abi.Forward = .{ .mode = .prefill, .rows = 8, .tokens = .of(&@as([8]u32, @splat(token))), .slots = .of(&.{9}), .positions = .of(&.{0}), .prefill = true, .media = .{ .ctx = short.ctx } };
    var cases: [4]struct { f: abi.Forward, why: []const u8 } = @splat(.{ .f = ok, .why = "its own picture positions" });
    cases[0].f.tokens = .of(&.{ token, token, token, 1, token, token, token, token });
    cases[1].f.media_offset = 1;
    cases[2].f.prefill = false;
    cases[2].why = "prompt step only";
    cases[3].f.tokens = .of(&@as([8]u32, @splat(1)));
    cases[3].why = "no picture position";
    for (cases) |c| {
        var o: abi.ForwardOut = .{};
        const v = P.table.forward(m, &c.f, &o);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), c.why) != null);
        try testing.expect(m.at(9, 0) == st);
    }
}

/// Pictures over the fixture pack, whose layers route and write Engram rows. Every prompt's two ranks must agree byte for
/// byte. Where the pack has no Engram table and the image bias is the text one, a picture whose rows are the embeddings
/// of words must give those words' logits byte for byte, however wide the prompt.
pub fn pictures(comptime P: type, comptime pack: anytype, comptime tables: bool) !void {
    if (!P.config.host_images) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const token = @import("deepseek_v4/fixture.zig").v41_image_token;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer last_rows.set(true);
    const a = testing.allocator;
    // One span, three spans, a ragged end, two lengths every rank runs whole (`split_rows`), a prompt whose first half is read ahead of
    // the rest, and half layers.
    const lengths = [_]usize{ 24, 97, 120, 700, 1601, 6001, 8192 };
    const Program = struct {
        ids: []const u32,
        /// Each picture position's row is `scale` times the embedding of a word of its own.
        scale: f32,
        as_text: bool = false,
        resume_at: bool = false,
        /// Whether the last id rides in the pass before it. A resumed prompt's has none.
        rides: bool = true,
        logits: [2]A = @splat(.{ .ctx = null }),

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            last_rows.set(p.rides);
            defer P.table.release_slot.?(m, 1);
            defer P.table.release_slot.?(m, 2);
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            const words = try testing.allocator.dupe(u32, p.ids);
            defer testing.allocator.free(words);
            var shown: [14]i32 = undefined;
            var n: usize = 0;
            for (words) |*id| if (id.* == token) {
                shown[n] = @intCast(40 + n * 11 % 50);
                if (p.as_text) id.* = @intCast(shown[n]);
                n += 1;
            };
            const rows = try sc.astype(try m.mdl.embed.rows(&sc, try sc.ints(&shown, &.{shown.len}), m.mdl.act), .float32);
            const media = try sc.mul(rows, try sc.f(p.scale));
            const h = P.table.cache.aux.?;
            var at: usize = 0;
            var snap: abi.Handle = null;
            defer h.free(m, snap);
            if (p.resume_at) {
                try testing.expect(h.begin_prompt(m, 1, .of(words), .{}, 0, true).isOk());
                const y = try pictureStep(P, m, 1, words, 0, if (p.as_text) null else media);
                _ = mlx.mlx_array_free(y);
                try testing.expect(h.snapshot(m, 1, &snap).isOk() and snap != null);
                at = words.len - 1;
                // It is saved under the rows its layers took, in their order.
                var info: abi.AuxSnapshotInfo = .{};
                var key: u64 = 0;
                try testing.expect(h.describe(m, snap, &info).isOk());
                try testing.expect(h.prefix_key(m, .of(words[0..at]), .{ .ctx = media.ctx }, &key).isOk());
                try testing.expectEqual(key, info.prefix_key);
                try testing.expect(h.restore_at(m, 2, snap, at).isOk());
                try testing.expect(h.begin_prompt(m, 2, .of(words), .{}, at, false).isOk());
            }
            const y = try pictureStep(P, m, 2, words[at..], at, if (p.as_text or at != 0) null else media);
            if (p.logits[r].ctx != null) _ = mlx.mlx_array_free(p.logits[r]);
            p.logits[r] = y;
            try mlx.check(mlx.mlx_array_eval(y));
        }
    };
    for (lengths) |n| {
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
        // Two pictures: inside a span, and over a span's end into the replayed tail.
        @memset(ids[3..9], token);
        @memset(ids[n - 14 .. n - 6], token);
        var runs: [6]Program = @splat(.{ .ids = ids, .scale = 1 });
        runs[1].resume_at = true;
        runs[2].scale = -1;
        runs[3].as_text = true;
        runs[4].rides = false;
        runs[5].rides = false;
        runs[5].resume_at = true;
        defer for (runs) |p| for (p.logits) |y| if (y.ctx != null) {
            _ = mlx.mlx_array_free(y);
        };
        for (&runs) |*p| {
            try pair.settle(p);
            try testing.expect(try same(p.logits[0], p.logits[1]));
        }
        try testing.expect(try same(runs[4].logits[0], runs[5].logits[0]));
        try testing.expect(!try same(runs[0].logits[0], runs[2].logits[0]));
        try testing.expect(!try same(runs[0].logits[0], runs[3].logits[0]));
        // At decode width a text prompt takes kernels a picture does not.
        if (tables or n <= 32) continue;
        var kept: [2][8]A = undefined;
        for (pair.ranks, &kept) |m, *k| for (m.mdl.layers, k) |*ly, *b| {
            b.* = ly.gate_bias_vl;
            ly.gate_bias_vl = ly.gate_bias;
        };
        defer for (pair.ranks, kept) |m, k| for (m.mdl.layers, k) |*ly, b| {
            ly.gate_bias_vl = b;
        };
        var plain: Program = .{ .ids = ids, .scale = 1 };
        defer for (plain.logits) |y| if (y.ctx != null) {
            _ = mlx.mlx_array_free(y);
        };
        try pair.settle(&plain);
        try testing.expect(try same(plain.logits[0], runs[3].logits[0]));
    }
}

fn pictureStep(comptime P: type, m: *P.Model, slot: u32, ids: []const u32, pos: usize, media: ?A) !A {
    return P.seen(m, slot, ids, pos, media orelse return P.forward(m, slot, ids, pos, .last_row, null));
}

fn cpuHooks(s: mlx.mlx_stream) void {
    Group.cpu = s;
    dsv41.clusterHooks().* = .{
        .tp_sum = struct {
            fn call(x: A) !A {
                return Group.combine(x, false);
            }
        }.call,
        .tp_gather = struct {
            fn call(x: A) !A {
                return Group.combine(x, true);
            }
        }.call,
    };
}

fn endCpu() void {
    dsv41.clusterHooks().* = .{};
    Group.leave();
    Group.cpu = null;
}

fn sameCalls() !void {
    try testing.expectEqualSlices(u8, Group.calls[0].items, Group.calls[1].items);
    try testing.expect(Group.calls[0].items.len != 0);
    for (Group.parts[0].items, Group.parts[1].items) |x, y| {
        try testing.expectEqual(mlx.mlx_array_dtype(x), mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, mlx.getShape(x), mlx.getShape(y));
    }
}

/// Both rank programs exercise the real prompt exchanges. Also run a
/// final checked pass after convergence so a terminal output gets tested.
pub fn cpuExchange(s: mlx.mlx_stream, program: anytype) !void {
    cpuHooks(s);
    defer endCpu();
    var check = false;
    for (0..10) |_| {
        for (0..2) |r| {
            Group.begin(r);
            try program.run(@as(u32, @intCast(r)), check);
        }
        try sameCalls();
        if (check) return testing.expect(try Group.settled());
        check = try Group.settled();
    }
    return error.NoConvergence;
}

/// NAX fixture. Compare both final logits and everything the next step
/// can observe. The release fixture has a smaller K than the real router.
pub fn promptExchange(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const forms = @import("deepseek_v41/prompt/forms.zig");
    defer forms.force(null);
    var pair: Pair(P) = undefined;
    try pair.open(pack, false);
    defer pair.close();
    for (pair.ranks) |m| {
        m.mdl.span = dsv41.SPAN;
        try testing.expectEqual(3, m.mdl.ced_split.?);
        try testing.expect(m.mdl.layers[3].comp != null);
    }
    const Program = struct {
        prompt: []const u32,
        logits: [2]A = @splat(.{ .ctx = null }),
        states: [2]u64 = undefined,
        baseline: [3]usize = undefined,

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            P.dist.* = Group.ops(@intCast(r));
            const st = try P.start(m, 1);
            defer P.table.release_slot.?(m, 1);
            const y = try dsv41.extendLast(m.mdl, std.heap.c_allocator, st, p.prompt, .{});
            if (p.logits[r].ctx != null) _ = mlx.mlx_array_free(p.logits[r]);
            p.logits[r] = y;
            try mlx.check(mlx.mlx_array_eval(y));
            p.states[r] = try digest(m.mdl, st);
        }

        fn free(p: *@This()) void {
            for (p.logits) |y| if (y.ctx != null) {
                _ = mlx.mlx_array_free(y);
            };
        }

        fn compare(p: *@This(), models: *Pair(P), form: forms.Form) !void {
            Group.leave();
            forms.force(form);
            errdefer std.debug.print("prompt exchange: {d} rows, {any}\n", .{ p.prompt.len, form });
            var other: @This() = .{ .prompt = p.prompt };
            defer other.free();
            try models.settle(&other);
            try sameCalls();
            try testing.expect(!std.meta.eql(p.baseline, bytes()));
            for (p.logits, other.logits) |a, b| try testing.expect(try same(a, b));
            try testing.expectEqualSlices(u64, &p.states, &other.states);
        }

        fn bytes() [3]usize {
            var n = [3]usize{ 0, 0, 0 };
            for (Group.calls[0].items, Group.parts[0].items) |op, x| {
                n[0] += 1;
                n[if (op == 'S') @as(usize, 1) else 2] += mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
            }
            return n;
        }
    };
    var ids: [4096]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((37 * i + i / 17) % 251);
    for ([_]usize{ 2048, 4096 }) |n| {
        Group.leave();
        forms.force(.{});
        var base: Program = .{ .prompt = ids[0..n] };
        defer base.free();
        try pair.settle(&base);
        try sameCalls();
        base.baseline = Program.bytes();
        try base.compare(&pair, .{ .cut = true });
        try base.compare(&pair, .{ .cut = true, .scatter = true });
        try base.compare(&pair, .{ .scatter = true });
        try base.compare(&pair, .{ .ced = true });
        try base.compare(&pair, .{ .scatter = true, .ced = true });
    }
}

/// `x` as numbers, behind what `to` holds.
fn addPart(a: std.mem.Allocator, to: *std.ArrayList([]const f32), sc: *dsv41.Scope, x: A) !void {
    var own = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(own);
    try mlx.check(mlx.mlx_contiguous(&own, try sc.astype(x, .float32), false, sc.s));
    try mlx.check(mlx.mlx_array_eval(own));
    try to.append(a, try a.dupe(f32, (mlx.mlx_array_data_float32(own) orelse return error.NoData)[0..mlx.mlx_array_size(own)]));
}

/// What a later step can read of `st`, a slice a part.
fn addState(a: std.mem.Allocator, to: *std.ArrayList([]const f32), mdl: *const dsv41.Dsv41Model, st: *const dsv41.State) !void {
    var sc = dsv41.Scope.init(testing.allocator, mdl.s);
    defer sc.deinit();
    const lo = st.n - @min(st.n, mdl.cfg.sliding_window);
    for (st.layers) |*ls| {
        try addPart(a, to, &sc, try ls.win.read(&sc, lo, st.n));
        for ([_]?dsv41.Rows{ ls.comp, ls.idx_k }) |x| if (x) |r| if (r.used > 0) try addPart(a, to, &sc, try sc.slice(r.array(), 0, 0, r.used));
        for ([_]A{ ls.pend_kv, ls.pend_gate }) |x| if (x.ctx != null) try addPart(a, to, &sc, x);
    }
    for (st.ds) |r| try addPart(a, to, &sc, try r.read(&sc, lo, st.n));
}

/// How far `b` lies from `a`, as a share of `a`.
fn share(a: []const f32, b: []const f32) !f64 {
    try testing.expectEqual(a.len, b.len);
    var size: f64 = 0;
    var diff: f64 = 0;
    for (a, b) |x, y| {
        size += @as(f64, x) * x;
        diff += @as(f64, x - y) * (x - y);
    }
    try testing.expect(std.math.isFinite(diff));
    return @sqrt(diff / @max(size, 1e-30));
}

/// A prompt pass, or two, and what it leaves: the logits, then the state's parts.
fn SharedPass(comptime P: type) type {
    return struct {
        const Self = @This();
        ids: []const u32,
        /// The rows of a first pass; 0: one pass.
        first: usize,
        arena: std.heap.ArenaAllocator,
        parts: [2]std.ArrayList([]const f32) = @splat(.empty),

        fn init(ids: []const u32, first: usize) Self {
            return .{ .ids = ids, .first = first, .arena = .init(testing.allocator) };
        }

        fn run(p: *Self, rank: usize, m: *P.Model) !void {
            P.dist.* = Group.ops(@intCast(rank));
            const st = try P.start(m, 1);
            defer P.table.release_slot.?(m, 1);
            if (p.first > 0) try dsv41.extendPrompt(m.mdl, std.heap.c_allocator, st, p.ids[0..p.first], p.ids.len - p.first, .{});
            const y = try dsv41.extendLast(m.mdl, std.heap.c_allocator, st, p.ids[p.first..], .{});
            defer _ = mlx.mlx_array_free(y);
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            const a = p.arena.allocator();
            p.parts[rank].clearRetainingCapacity();
            try addPart(a, &p.parts[rank], &sc, y);
            try addState(a, &p.parts[rank], m.mdl, st);
        }

        /// The logits' distance from `base`'s, the middle and the furthest part's.
        fn off(p: *const Self, base: *const Self) ![3]f64 {
            var d: [512]f64 = undefined;
            const want = base.parts[0].items;
            try testing.expectEqual(want.len, p.parts[0].items.len);
            for (d[0..want.len], want, p.parts[0].items) |*x, a, b| x.* = try share(a, b);
            const logits = d[0];
            std.mem.sort(f64, d[0..want.len], {}, std.sort.asc(f64));
            return .{ logits, d[want.len / 2], d[want.len - 1] };
        }
    };
}

pub const SharedCalls = struct {
    sums: usize,
    gathers: usize,

    fn current() SharedCalls {
        const ops = Group.calls[0].items;
        const sums = std.mem.countScalar(u8, ops, 'S');
        return .{ .sums = sums, .gathers = ops.len - sums };
    }

    pub fn expectActive(actual: SharedCalls, plain: SharedCalls, n: usize, cut: bool) !void {
        errdefer std.debug.print("shared pass {d}, cut {}: plain {any}, forced {any}\n", .{ n, cut, plain, actual });
        const tail = n % dsv41.SPAN;
        if (tail == 0 or tail > dsv41.region_rows) {
            try testing.expect(actual.sums + actual.gathers > plain.sums + plain.gathers);
            return;
        }

        // v41ReleaseFiles has three encoder layers. Here the plain pass sums each
        // span and one MoE per layer. Scatter replaces all of them with gathers,
        // sometimes fewer in total. The decoder and head are common to both.
        const spans = n / dsv41.SPAN + 1;
        try testing.expectEqual(plain.sums, actual.sums + 3 * (spans + 1));
        // A shared piece covers two spans. A cut at floor(spans/2) has pieces
        // of up to four spans in each half, rounded up separately.
        const a = spans / 2;
        const pieces = if (cut) (a + 3) / 4 + (spans - a + 3) / 4 else (spans + 1) / 2;
        const parts: usize = if (cut) 2 else 1;
        // Per part: QKV, MoE input, routes and expert output in every layer,
        // plus one source, index and CED gather. Replay offsets the plain index gather.
        try testing.expectEqual(plain.gathers + 3 * (pieces + 4 * parts) + 3 * parts, actual.gathers);
    }
};

/// A short pass whose rows the two Macs share, against the same pass whole on both: the logits and all that a later step reads.
/// The owner's products run in other kernels, so the parts are compared by their distance. A random model has near ties, and one that falls the
/// other way moves the logits of its text by up to a half and the middle part by a few hundredths, also between two forms of today.
/// So several random texts are read. A form's nearest text must lie within what the same rows in two passes do, and at least one step of bf16: a
/// fault shows in every text, a tie in some. And no text's middle part may lie further than a tie moves it. Planted: the two Macs' query
/// heads, and their rows of the shared expert, in each other's place, which must show in every text.
pub fn sharedRows(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const table = @import("deepseek_v41/prompt/forms.zig");
    defer table.force(null);
    defer table.swapped = .none;
    var pair: Pair(P) = undefined;
    try pair.open(pack, false);
    defer pair.close();
    for (pair.ranks) |m| m.mdl.span = dsv41.SPAN;
    const Program = SharedPass(P);
    const Form = struct {
        name: []const u8,
        form: table.Form = .{},
        swapped: @TypeOf(table.swapped) = .none,

        /// `shared` up to the rows where `table` cuts, the cut from the first rows on that it acts at.
        fn skips(f: @This(), n: usize) bool {
            return f.swapped != .none and n != 1024 or f.form.cut and n < 2048 or f.form.share and n >= 3840;
        }
    };
    const shared: table.Form = .{ .share = true, .scatter = true, .ced = true };
    const forms = [_]Form{
        .{ .name = "two passes" },
        .{ .name = "shared", .form = shared },
        // Its halves have other rows than the whole pass, so off a span's end they round otherwise.
        .{ .name = "cut", .form = .{ .cut = true, .scatter = true } },
        .{ .name = "PLANTED heads", .form = shared, .swapped = .heads },
        .{ .name = "PLANTED shared expert", .form = shared, .swapped = .act },
    };
    const texts = 5;
    // The furthest a tie may move the middle part. Seen: 0.035 on the text of twins. The planted faults: 0.73 and 1.32.
    const tie = 0.1;
    var bad = false;
    var limit: [2]f64 = @splat(4.0 / 256.0);
    for ([_]usize{ 460, 1024, 1100, 1996, 2305, 2497, 2832, 2996, 3501, 3841, 3857, 4112, 4189 }) |n| {
        var d: [forms.len][texts][2]f64 = undefined;
        for (0..texts) |t| {
            var ids: [4189]u32 = undefined;
            var rnd = std.Random.DefaultPrng.init(t);
            for (&ids) |*id| id.* = rnd.random().uintLessThan(u32, 251);
            Group.leave();
            table.force(.{});
            var base: Program = .init(ids[0..n], 0);
            defer base.arena.deinit();
            try pair.settle(&base);
            const whole = SharedCalls.current();
            for (forms, 0..) |f, i| {
                // Of 1,024 rows both Macs have as many, so each one's rows fit in the other's place.
                if (f.skips(n)) continue;
                Group.leave();
                table.force(f.form);
                table.swapped = f.swapped;
                defer table.swapped = .none;
                // The second pass replays a window of its own rows.
                var p: Program = .init(ids[0..n], if (i == 0) @max(dsv41.SPAN, n / 2 / dsv41.SPAN * dsv41.SPAN) else 0);
                defer p.arena.deinit();
                try pair.settle(&p);
                try sameCalls();
                for (p.parts[0].items, p.parts[1].items) |a, b| try testing.expectEqualSlices(f32, a, b);
                d[i][t] = (try p.off(&base))[0..2].*;
                if (i > 0) try SharedCalls.current().expectActive(whole, n, f.form.cut);
            }
        }
        var furthest: f64 = tie;
        for (forms, 0..) |f, i| {
            if (f.skips(n)) continue;
            var least: [2]f64 = @splat(std.math.inf(f64));
            var most: [2]f64 = @splat(0);
            std.debug.print("SHARED {d} rows, {s}, from the whole pass, logits / middle part a text:", .{ n, f.name });
            for (d[i]) |x| {
                std.debug.print(" {e:.1}/{e:.1}", .{ x[0], x[1] });
                for (&least, &most, x) |*lo, *hi, v| {
                    lo.* = @min(lo.*, v);
                    hi.* = @max(hi.*, v);
                }
            }
            std.debug.print("\n", .{});
            // Two passes are today's form: they set the limits and are not judged. With the whole pass's
            // very words they measure no rounding, and the limits of the row count before stay.
            if (i == 0) {
                if (most[0] > 0) for (&limit, least) |*l, x| {
                    l.* = 4 * @max(x, 1.0 / 256.0);
                };
                furthest = @max(tie, most[1]);
                continue;
            }
            const right = if (f.swapped == .none)
                least[0] <= limit[0] and least[1] <= limit[1] and most[1] <= furthest
            else
                least[0] > limit[0] and least[1] > @max(limit[1], furthest);
            if (!right) {
                std.debug.print("  {s}: the limits are {e:.2} and {e:.2} for the nearest text, {d} for a middle part\n", .{ if (f.swapped != .none) "the planted fault does not show" else "too far off", limit[0], limit[1], furthest });
                bad = true;
            }
        }
    }
    try testing.expect(!bad);
}

/// Fill missing packets for the first passes only. Check both ranks again
/// without provisional residuals, including every collective's order and shape.
fn replayDrawn(pair: anytype, program: anytype) !void {
    // An earlier mask's empty half can meet the new mask's other empty
    // half and give a spurious NaN. Start each replay with a fresh peer.
    Group.leave();
    {
        Group.priming_residuals = true;
        defer Group.priming_residuals = false;
        try pair.settle(program);
    }
    try pair.settle(program);
    try testing.expectEqualDeep(program.trace[0], program.trace[1]);
    try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    for (Group.parts[0].items, Group.parts[1].items) |a, b| try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
}

/// Use the published table and round counters. The model mask
/// leaves only word 3 on rank zero. Rank one's entire target half is empty,
/// even when it owns the proposal. Stops constrain the drafts separately.
fn maskedGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const nd = P.table.spec.?.native_drafter.?;
    const sizes = [_]u32{ 28, 27, 26 };
    const Trace = struct {
        loads: [sizes.len]gaps.Load = undefined,
        rounds: [sizes.len][28]abi.Round = @splat(@splat(.{})),
    };
    const Host = struct {
        m: *P.Model,
        fs: []const abi.Forward,
        outs: []abi.ForwardOut,

        fn round(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
            const h: *@This() = @ptrCast(@alignCast(ctx.?));
            return P.table.spec.?.native_drafter.?.step_group.?(h.m, h.fs.ptr, h.outs.ptr, @intCast(h.fs.len));
        }
    };
    const Program = struct {
        mask: A,
        ride: bool = false,
        trace: [2]Trace = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            m.mdl.batch.group_slots = 32;
            m.mdl.batch.round_rows = 384;
            m.mdl.batch.price = .{};
            const tr = &p.trace[rank];
            tr.* = .{};
            var slots: [28]u32 = undefined;
            var tokens: [28]u32 = undefined;
            var pos: [28]u32 = @splat(1);
            for (&slots, &tokens, 0..) |*slot, *token, i| {
                slot.* = @intCast(700 + i);
                token.* = if (i % 2 == 0) 2 else 6;
                const st = try P.start(m, slot.*);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
            }
            for (sizes, 0..) |n, turn| {
                var fs: [28]abi.Forward = undefined;
                var outs: [28]abi.ForwardOut = @splat(.{});
                for (fs[0..n], 0..) |*f, i| f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .settles_round = true,
                    .slots = .of(slots[i..][0..1]),
                    .positions = .of(pos[i..][0..1]),
                    .tokens = .of(tokens[i..][0..1]),
                    .accept_cap = if (i == 1) 0 else 5,
                    .draft_ids = if (i == 0 and turn == 0) .of(&.{ 3, 3 }) else .{},
                    .stop_ids = .of(&.{5}),
                    .draft_temperature = 1,
                    .draft_seed = 2000 + 32 * turn + i,
                    .suppress_mask = .{ .ctx = p.mask.ctx },
                };
                if (p.ride and turn == 1) {
                    // The middle round has to take the previous proposals and leave its own through the prompt's end.
                    ride_rounds.set(true);
                    var host: Host = .{ .m = m, .fs = fs[0..n], .outs = outs[0..n] };
                    const company: ride_rounds.Company = .{ .ctx = &host, .decoding = n, .round = &Host.round };
                    const ids: [300]u32 = @splat(6);
                    defer m.drop(900);
                    const logits = try P.hosting(m, 900, &ids, 0, &company);
                    defer _ = mlx.mlx_array_free(logits);
                    try mlx.check(mlx.mlx_array_eval(logits));
                    try testing.expectEqual(1, ride_rounds.ran[0]);
                } else try testing.expect(nd.step_group.?(m, &fs, &outs, n).isOk());
                tr.loads[turn] = gaps.load;
                for (outs[0..n], 0..) |out, i| {
                    tr.rounds[turn][i] = out.round;
                    tokens[i] = out.round.next_token;
                    pos[i] = @intCast(out.round.position);
                }
            }
        }
    };
    var p: Program = .{ .mask = mask };
    try replayDrawn(pair, &p);
    const apart = p.trace[0];
    p.ride = true;
    try replayDrawn(pair, &p);
    try testing.expectEqualDeep(apart, p.trace[0]);
    for (p.trace[0].loads, p.trace[0].rounds, sizes, 0..) |load, rows, n, turn| {
        try testing.expect(load.offered > 0);
        try testing.expectEqual(n, load.slots);
        const copies: usize = @intFromBool(turn == 0);
        try testing.expectEqual(copies, load.why.get(.copy));
        try testing.expectEqual(1, load.why.get(.cap));
        try testing.expectEqual(1 + copies, load.old);
        try testing.expectEqual(if (turn == 0) @as(usize, 0) else n - 1, load.reused);
        var offers: usize = 0;
        var kept: usize = 0;
        var refused: usize = 0;
        for (rows[0..n], 0..) |r, i| {
            try testing.expectEqual(3, r.next_token);
            for (r.tokens[1..r.n]) |id| try testing.expectEqual(3, id);
            if (i == 1 or i < copies) continue;
            offers += r.rows - 1;
            kept += r.accepted;
            refused += @intFromBool(r.accepted + 1 < r.rows);
        }
        try testing.expectEqual(offers, load.offered);
        try testing.expectEqual(kept, load.kept);
        try testing.expectEqual(refused, load.refused);
        try testing.expect(load.refused > 0);
        std.debug.print("drawn chat slots={d} reused={d} drawn_offered={d} drawn_kept={d} drawn_refused={d} old_slots={d}\n", .{ n, load.reused, load.offered, load.kept, load.refused, load.old });
    }
}

fn drawnGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Block = @import("deepseek_v41/round.zig").Block;
    const writers = 7;
    const Trace = struct {
        rounds: [3][writers]abi.Round = undefined,
        blocks: [3][writers]Block = undefined,
        drawing: [3][writers]bool = undefined,
    };
    const Program = struct {
        on: bool,
        masked: enum { all, one, mixed, none } = .none,
        mask: A,
        other: A = .{ .ctx = null },
        trace: [2]Trace = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            drawn.set(p.on);
            defer m.ahead.clear();
            const tr = &p.trace[rank];
            tr.* = .{};
            var tokens = [_]u32{ 6, 1, 3, 5, 0, 2, 7, 4 };
            var pos: [8]u32 = @splat(1);
            var slots: [8]u32 = undefined;
            for (&slots, 0..) |*slot, i| slot.* = @intCast(600 + i);
            for (0..3) |turn| {
                // A request ends after the first round, a new one joins,
                // the other six reorder and reuse their own proposals.
                if (turn == 1) m.drop(slots[6]);
                const new: []const u32 = switch (turn) {
                    0 => slots[0..writers],
                    1 => slots[writers..],
                    else => slots[0..0],
                };
                for (new) |slot| {
                    const st = try P.start(m, slot);
                    st.n = 1;
                    try st.hist.append(st.gpa, 7);
                }
                const order = if (turn == 0) [writers]usize{ 0, 1, 2, 3, 4, 5, 6 } else [writers]usize{ 7, 1, 2, 3, 5, 4, 0 };
                var fs: [writers]abi.Forward = undefined;
                var outs: [writers]abi.ForwardOut = @splat(.{});
                for (&fs, order) |*f, i| {
                    f.* = .{
                        .mode = .verify,
                        .rows = 1,
                        .settles_round = true,
                        .accept_cap = 3,
                        .tokens = .of(tokens[i..][0..1]),
                        .positions = .of(pos[i..][0..1]),
                        .slots = .of(slots[i..][0..1]),
                        .draft_temperature = if (i == 1) 0 else 2.5,
                        .draft_seed = if (i == 1) 0 else 1000 + 32 * turn + i,
                        .draft_ids = if (i == 2) .of(&.{ 3, 3 }) else .{},
                        .top_k = if (i == 3 and turn == 0) 2 else 0,
                        .top_p = if (i == 3 and turn == 1) 0.75 else 1,
                        .min_p = if (i == 3 and turn == 2) 0.5 else 0,
                        .suppress_mask = .{ .ctx = switch (p.masked) {
                            .none => null,
                            .all => p.mask.ctx,
                            .one => if (i == 5) p.mask.ctx else null,
                            .mixed => if (i == 5) p.other.ctx else p.mask.ctx,
                        } },
                        .stop_ids = if (i == 4) .of(&.{6}) else .{},
                    };
                }
                const res = P.drafter.step_group.?(m, &fs, &outs, writers);
                if (!res.isOk()) {
                    std.debug.print("drawn pair failed {s}\n", .{res.why.slice()});
                    return error.RoundFailed;
                }
                const why = gaps.load.why;
                try testing.expectEqual(1, why.get(.filter));
                try testing.expectEqual(1, why.get(.copy));
                try testing.expectEqual(@as(usize, @intFromBool(p.masked == .one or p.masked == .mixed)), why.get(.mask));
                try testing.expectEqual(if (p.on) @as(usize, 1) else 5, why.get(.greedy));
                try testing.expectEqual(gaps.load.old, why.get(.filter) + why.get(.copy) + why.get(.mask) + why.get(.greedy) + why.get(.missed));
                for (outs, order, 0..) |o, i, j| {
                    const r = &m.open[j];
                    tr.rounds[turn][j] = o.round;
                    tr.blocks[turn][j] = r.block;
                    tr.drawing[turn][j] = r.drawing;
                    try testing.expectEqual(r.st.n, o.round.position);
                    if (i == 4) try testing.expect(std.mem.indexOfScalar(u32, r.block.ids[0..r.block.n], 6) == null);
                    if (!Group.priming_residuals and fs[j].suppress_mask.ctx != null) {
                        const allowed: u32 = if (fs[j].suppress_mask.ctx == p.mask.ctx) 3 else 7;
                        try testing.expectEqual(allowed, o.round.next_token);
                        for (o.round.tokens[1..o.round.n]) |id| try testing.expectEqual(allowed, id);
                    }
                    tokens[i] = o.round.next_token;
                    pos[i] = @intCast(o.round.position);
                }
            }
            const st = m.slots.get(slots[0]).?;
            const cp = m.slots.get(slots[2]).?;
            const base: kit.spec.rounds.Calibration = .{ .head = true };
            try testing.expectEqual(p.on, !std.meta.eql(base, st.draw_calib));
            try testing.expectEqual(!p.on, !std.meta.eql(base, st.calib));
            try testing.expect(!std.meta.eql(kit.spec.rounds.CopyStats{}, cp.copies));
        }

        fn check(p: *@This(), link: *Pair(P)) !void {
            try replayDrawn(link, p);
            for (p.trace[0].drawing, 0..) |turn, k| for (turn, 0..) |t, j| {
                const different = (p.masked == .one or p.masked == .mixed) and j == (if (k == 0) @as(usize, 5) else 4);
                try testing.expectEqual(!different and p.on and (j == 0 or j >= 4), t);
            };
        }
    };
    var control: Program = .{ .on = false, .mask = mask };
    try control.check(pair);
    const count = Group.parts[0].items.len;
    const blocked = [_]bool{ true, true, true, true, true, true, true, false };
    const other = mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_);
    defer _ = mlx.mlx_array_free(other);
    var candidate: Program = .{ .on = true, .mask = mask, .other = other };
    try candidate.check(pair);
    for (candidate.trace[0].rounds, control.trace[0].rounds, 0..) |a, b, k| {
        for (a, b, 0..) |out, ref, j| {
            if (j >= 1 and j <= 3) try testing.expectEqualDeep(ref, out);
            if (j != 4 and j != 5) try testing.expectEqual(ref.rows, out.rows);
            try testing.expectEqualDeep(control.trace[0].blocks[k][j].sure, candidate.trace[0].blocks[k][j].sure);
        }
    }
    var residual: usize = 0;
    for (Group.parts[0].items) |x| if (mlx.getShape(x)[1] == 2) {
        residual += 1;
    };
    try testing.expect(residual > 0 and residual <= 3);
    try testing.expectEqual(count + residual, Group.parts[0].items.len);
    const first = candidate.trace[0];
    try candidate.check(pair);
    try testing.expectEqualDeep(first, candidate.trace[0]);
    candidate.masked = .one;
    try candidate.check(pair);
    candidate.masked = .mixed;
    try candidate.check(pair);
    candidate.masked = .all;
    try candidate.check(pair);
}

/// The server calls step_group with one slot even for a sampled round of one
/// row. The real five-position head gives rows 2-6, long copies give 7-8.
fn soloDraws(comptime P: type, pair: *Pair(P), mask: A) !void {
    const gap = @import("deepseek_v41/gap.zig");
    const nd = P.table.spec.?.native_drafter.?;
    const caps = [_]u32{ 1, 2, 3, 4, 5, 0, 6, 7, 5, 5, 5, 5, 0, 5, 5, 0, 5 };
    const Trace = struct {
        rounds: [caps.len]abi.Round = undefined,
        loads: [caps.len]gaps.Load = undefined,
        free: [caps.len]bool = undefined,
        ahead: [caps.len]usize = undefined,
        ids: [caps.len]@import("deepseek_v41/round.zig").Block = undefined,
    };
    const Program = struct {
        mask: A,
        filter: enum { top_k, top_p, min_p } = .top_k,
        trace: [2]Trace = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            gap.set(.{ .freed = true });
            defer gap.set(gap.shipped);
            defer m.ahead.clear();
            const st = try P.start(m, 820);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
            var token: u32 = 2;
            var pos: u32 = 1;
            const tr = &p.trace[rank];
            for (caps, 0..) |cap, i| {
                // A pending late read must decline an otherwise reusable
                // solo lane. This fixture has no Engram tables to fetch.
                if (i == 11) m.first.begun.late = try .open(testing.allocator, &.{}, dsv41.lateSource(m.mdl, st), mlx.mlx_array_new_int(@intCast(token)));
                const f: abi.Forward = .{
                    .mode = .verify,
                    .rows = 1,
                    .settles_round = true,
                    .slots = .of(&.{820}),
                    .positions = .of(&.{pos}),
                    .tokens = .of(&.{token}),
                    .accept_cap = cap,
                    .draft_ids = if (i == 6 or i == 7) .of(&.{ 3, 3, 3, 3, 3, 3, 3 }) else .{},
                    // Behind word 3, stop 6 cuts the greedy width to two even on a reused lane.
                    .stop_ids = if (i == 13 or i == 14) .of(&.{6}) else if (i == caps.len - 1) .of(&.{3}) else .{},
                    .top_k = if (i == 8 and p.filter == .top_k) 2 else 0,
                    .top_p = if (i == 8 and p.filter == .top_p) 0.8 else 1,
                    .min_p = if (i == 8 and p.filter == .min_p) 0.1 else 0,
                    .draft_temperature = 1,
                    .draft_seed = 2000 + i,
                    .suppress_mask = .{ .ctx = p.mask.ctx },
                };
                var out: abi.ForwardOut = .{};
                try testing.expect(nd.step_group.?(m, @ptrCast(&f), @ptrCast(&out), 1).isOk());
                tr.rounds[i] = out.round;
                tr.loads[i] = gaps.load;
                tr.free[i] = m.ahead.sent;
                tr.ahead[i] = m.ahead.proposals.n;
                tr.ids[i] = m.open[0].block;
                token = out.round.next_token;
                pos += out.round.n;
                try testing.expectEqual(pos, st.n);
                try testing.expectEqual(pos, out.round.position);
                if (m.ahead.n != 0) {
                    try testing.expectEqual(pos, m.ahead.lanes[0].pos);
                    try testing.expectEqual(token, m.ahead.lanes[0].first);
                }
                if (i == caps.len - 1 and token == 3) try testing.expectEqual(0, m.ahead.n);
            }
            try testing.expectEqual(0, gap.counts().drafts.wrong);
        }
    };
    var p: Program = .{ .mask = mask };
    drawn.set(false);
    try replayDrawn(pair, &p);
    const control = p.trace[0];
    try testing.expect(control.free[0]);
    for (control.loads) |l| try testing.expectEqual(0, l.offered);
    drawn.set(true);
    try replayDrawn(pair, &p);
    const got = p.trace[0];
    for (caps, got.rounds, got.loads, 0..) |cap, r, l, i| {
        const width = if (i == 13 or i == 14) 2 else cap;
        try testing.expectEqual(width + 1, r.rows);
        try testing.expectEqual(3, r.next_token);
        for (r.tokens[1..r.n]) |id| try testing.expectEqual(3, id);
        try testing.expectEqualDeep(control.ids[i].sure, got.ids[i].sure);
        const sampled = width > 0 and (i < 5 or i >= 10);
        try testing.expectEqual(if (sampled) width else 0, l.offered);
        // Rounds 6 and 7 are copies: nothing starts behind them.
        try testing.expectEqual(@intFromBool(i == 4 or (i >= 8 and i <= 10)), l.early);
        try testing.expectEqual(l.early == 1, got.free[i]);
        if (sampled) {
            try testing.expectEqual(r.accepted, l.kept);
            try testing.expectEqual(@intFromBool(r.accepted < width), l.refused);
        }
    }
    try testing.expectEqual(1, got.loads[0].kept);
    try testing.expectEqual(1, got.loads[1].refused);
    try testing.expectEqual(1, got.loads[1].reused);
    try testing.expectEqual(1, got.loads[8].why.get(.filter));
    for (got.ahead[6..9]) |n| try testing.expectEqual(0, n);
    try testing.expectEqual(1, got.loads[9].why.get(.missed));
    try testing.expectEqual(1, got.ahead[9]);
    try testing.expectEqual(1, got.loads[10].reused);
    try testing.expectEqual(1, got.loads[14].reused);
    try testing.expectEqual(0, got.ahead[caps.len - 1]);
    try replayDrawn(pair, &p);
    try testing.expectEqualDeep(got, p.trace[0]);
    inline for (.{ .top_p, .min_p }) |filter| {
        p.filter = filter;
        try replayDrawn(pair, &p);
        try testing.expect(p.trace[0].free[8] and p.trace[0].ahead[8] == 0);
    }
    p.filter = .top_k;
    p.mask = .{ .ctx = null };
    try replayDrawn(pair, &p);
    const first = p.trace[0];
    try replayDrawn(pair, &p);
    try testing.expectEqualDeep(first, p.trace[0]);
}

/// An uncut wide pass, as at 900 new rows. Both ranks repeat it behind the same
/// cut. The CPU answers the small pack's Metal kernels in Linux release tests.
pub fn passHead(comptime P: type, comptime pack: anytype) !void {
    if (comptime !@hasField(abi.AuxHooks, "begin_prompt_at")) return error.SkipZigTest;
    const trial = @import("deepseek_v41/trial.zig");
    if (comptime !answered) {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    }
    const how: Arithmetic = if (answered) .exact else .metal;
    how.begin();
    defer Arithmetic.end();
    how.form(0);
    defer if (comptime answered) answers.forget();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    defer _ = trial.begin(null);
    const Program = struct {
        logits: [2]A = @splat(.{}),
        state: [2]u64 = undefined,
        marks: [2]@import("deepseek_v41/pass_trace.zig").Head = @splat(.{}),

        fn agree(_: trial.Words) !void {}

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            const h = P.table.cache.aux.?;
            var ids: [111]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            const from = 23;
            try testing.expect(h.begin_prompt_at.?(m, 1, .of(ids[0 .. from + 1]), .{}, 0, from).isOk());
            _ = mlx.mlx_array_free(try P.forward(m, 1, ids[0 .. from + 1], 0, .last_row, null));
            var kept: abi.Handle = null;
            defer h.free(m, kept);
            try testing.expect(h.snapshot(m, 1, &kept).isOk() and kept != null);
            P.table.release_slot.?(m, 1);
            try testing.expect(h.restore_at(m, 2, kept, from).isOk());
            defer P.table.release_slot.?(m, 2);
            try testing.expect(h.begin_prompt_at.?(m, 2, .of(&ids), .{}, from, ids.len - 4).isOk());
            const st = m.slots.get(2).?;
            p.marks[rank] = .{};
            st.pass_marks = &p.marks[rank];
            defer st.pass_marks = null;
            dsv41.hold(&p.logits[rank], .{});
            p.logits[rank] = try P.forward(m, 2, ids[from..], from, .last_row, null);
            try mlx.check(mlx.mlx_array_eval(p.logits[rank]));
            p.state[rank] = try digest(m.mdl, st);
        }

        fn free(p: *@This()) void {
            for (&p.logits) |*x| dsv41.hold(x, .{});
        }
    };
    var want: Program = .{};
    defer want.free();
    try pair.settle(&want);
    try sameCalls();
    const order = try testing.allocator.dupe(u8, Group.calls[0].items);
    defer testing.allocator.free(order);
    {
        _ = trial.begin("1");
        try trial.begins(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, 1 }, 0, Program.agree);
        var got: Program = .{};
        defer got.free();
        try pair.settle(&got);
        try sameCalls();
        try testing.expectEqualStrings(order, Group.calls[0].items);
        for (0..2) |r| {
            try testing.expect(try same(want.logits[r], got.logits[r]));
            try testing.expectEqual(want.state[r], got.state[r]);
            const stamps = got.marks[r].data;
            for (stamps) |us| try testing.expect(us > 0);
            try testing.expect(stamps[0] <= stamps[1] and stamps[1] <= stamps[3] and stamps[2] <= stamps[3]);
        }
    }
    if (comptime answered) try testing.expectEqual(0, answers.strangers);
}

/// A prompt of three short passes and another slot taking one token at a time.
/// The shortened offer ends before per_pass even though its backing storage says true.
pub fn passWriters(comptime P: type, comptime pack: anytype) !void {
    if (comptime !@hasDecl(ride_rounds.Company, "perPass")) return error.SkipZigTest;
    if (comptime !answered) {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    }
    const how: Arithmetic = if (answered) .exact else .metal;
    how.begin();
    defer Arithmetic.end();
    how.form(0);
    defer if (comptime answered) answers.forget();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    dsv41.test_chunk = 32;
    defer dsv41.test_chunk = 0;
    last_rows.set(false);
    defer last_rows.set(true);
    ride_rounds.set(true);
    ride_rounds.least_writers = 1;
    defer ride_rounds.least_writers = 8;
    const Program = struct {
        const Self = @This();
        form: enum { apart, legacy, passes },
        logits: [2][4]A = @splat(@splat(.{})),
        states: [2][2]u64 = undefined,

        const Host = struct {
            m: *P.Model,
            p: *Self,
            rank: usize,
            calls: usize = 0,

            fn round(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
                const h: *@This() = @ptrCast(@alignCast(ctx.?));
                h.write(true) catch |e| return .named(.failed, @errorName(e));
                return .ok;
            }

            fn write(h: *@This(), hosted: bool) !void {
                try testing.expect(h.calls < 3);
                if (hosted) {
                    const last = h.p.form == .legacy or h.calls == 2;
                    try testing.expectEqual(last, h.m.mdl.chunk != null);
                    try testing.expectEqual(if (last) @as(usize, 64) else (h.calls + 1) * 32, h.m.slots.get(2).?.n);
                }
                const x = try P.forward(h.m, 1, &.{5}, 4 + h.calls, .last_row, null);
                h.p.logits[h.rank][h.calls] = x;
                try mlx.check(mlx.mlx_array_eval(x));
                h.calls += 1;
            }
        };

        fn run(p: *Self, rank: usize, m: *P.Model) !void {
            var ids: [97]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            defer for ([_]u32{ 1, 2 }) |slot| P.table.release_slot.?(m, slot);
            for (&p.logits[rank]) |*x| dsv41.hold(x, .{});
            _ = mlx.mlx_array_free(try P.forward(m, 1, ids[0..4], 0, .last_row, null));
            var host: Host = .{ .m = m, .p = p, .rank = rank };
            var company: ride_rounds.Company = .{ .ctx = &host, .decoding = 1, .round = &Host.round, .per_pass = true };
            if (p.form == .legacy) company.size = @offsetOf(ride_rounds.Company, "per_pass");
            p.logits[rank][3] = try P.hosting(m, 2, &ids, 0, if (p.form == .apart) null else &company);
            try mlx.check(mlx.mlx_array_eval(p.logits[rank][3]));
            try testing.expectEqual(@as(usize, switch (p.form) {
                .apart => 0,
                .legacy => 1,
                .passes => 3,
            }), host.calls);
            try testing.expect(m.mdl.chunk == null and m.mdl.rider == null);
            while (host.calls < 3) try host.write(false);
            for ([_]u32{ 1, 2 }, &p.states[rank]) |slot, *state| state.* = try digest(m.mdl, m.slots.get(slot).?);
        }
    };
    var ps = [_]Program{ .{ .form = .apart }, .{ .form = .legacy }, .{ .form = .passes } };
    defer for (&ps) |*p| for (&p.logits) |*xs| for (xs) |*x| dsv41.hold(x, .{});
    for (&ps) |*p| {
        errdefer std.debug.print("pass writers {t}\n", .{p.form});
        try pair.settle(p);
        try sameCalls();
        for (0..2) |r| {
            for (ps[0].logits[r], p.logits[r]) |want, got| try testing.expect(try same(want, got));
            try testing.expectEqual(ps[0].states[r], p.states[r]);
        }
    }
    if (comptime answered) try testing.expectEqual(0, answers.strangers);
}

/// Both ranks start the outer prompt on a restored prefix. The guest and writer run
/// apart first, then in the gaps. A cancelled outer leaves both other slots usable.
pub fn passGuests(comptime P: type, comptime pack: anytype) !void {
    if (comptime !@hasDecl(ride_rounds.Company, "betweenOf")) return error.SkipZigTest;
    if (comptime !answered) {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    }
    const how: Arithmetic = if (answered) .exact else .metal;
    how.begin();
    defer Arithmetic.end();
    how.form(0);
    defer if (comptime answered) answers.forget();
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    dsv41.test_chunk = 32;
    defer dsv41.test_chunk = 0;
    last_rows.set(false);
    defer last_rows.set(true);
    ride_rounds.set(true);
    const Program = struct {
        const Self = @This();
        const Form = enum { apart, short, guest, writing, held, cancel };
        const from = 7;
        const h = P.table.cache.aux.?;
        const small = [_]u32{ 1, 3, 5, 2, 6, 4, 7 };
        const start = [_]u32{ 3, 3, 2, 4 };
        form: Form,
        logits: [2][4]A = @splat(@splat(.{})),
        states: [2][3][2]u64 = undefined,

        const Host = struct {
            m: *P.Model,
            p: *Self,
            rank: usize,
            calls: usize = 0,
            steps: usize = 0,

            fn between(ctx: ?*anyopaque, writers: bool) callconv(.c) abi.Verdict {
                const b: *@This() = @ptrCast(@alignCast(ctx.?));
                b.visit(writers) catch |e| return .named(.failed, @errorName(e));
                return .ok;
            }

            fn visit(b: *@This(), writers: bool) !void {
                b.calls += 1;
                try testing.expect(b.calls <= 2 and b.m.between and b.m.mdl.chunk == null);
                try testing.expectEqual(from + 32 * b.calls, b.m.slots.get(1).?.n);
                try testing.expectEqual(b.p.form == .writing or b.p.form == .cancel, writers);
                if (writers) try b.write();
                if (b.p.form == .held and b.calls == 1) {
                    try testing.expect(h.begin_prompt_at.?(b.m, 2, .of(&small), .{}, 0, small.len - 1).isOk());
                    P.table.release_slot.?(b.m, 2);
                } else if (b.calls == 1 or b.p.form == .held) try b.read();
                if (b.p.form == .cancel) return error.Cancelled;
            }

            fn round(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
                const b: *@This() = @ptrCast(@alignCast(ctx.?));
                b.write() catch |e| return .named(.failed, @errorName(e));
                return .ok;
            }

            fn write(b: *@This()) !void {
                try testing.expect(b.steps < 2);
                const x = try P.forward(b.m, 3, &.{5}, start.len + b.steps, .last_row, null);
                b.p.logits[b.rank][2 + b.steps] = x;
                try mlx.check(mlx.mlx_array_eval(x));
                b.steps += 1;
            }

            fn read(b: *@This()) !void {
                try testing.expect(b.p.logits[b.rank][1].ctx == null);
                try testing.expect(h.begin_prompt_at.?(b.m, 2, .of(&small), .{}, 0, small.len - 1).isOk());
                const x = try P.forward(b.m, 2, &small, 0, .last_row, null);
                b.p.logits[b.rank][1] = x;
                try mlx.check(mlx.mlx_array_eval(x));
            }
        };

        fn check(m: *P.Model, slot: u32, ids: []const u32) ![2]u64 {
            var snap: abi.Handle = null;
            defer h.free(m, snap);
            try testing.expect(h.snapshot(m, slot, &snap).isOk() and snap != null);
            var info: abi.AuxSnapshotInfo = .{};
            try testing.expect(h.describe(m, snap, &info).isOk());
            try testing.expectEqualSlices(u32, ids, info.ids.slice());
            try testing.expect(h.restore_at(m, 4, snap, ids.len).isOk());
            defer P.table.release_slot.?(m, 4);
            return .{ try digest(m.mdl, m.slots.get(slot).?), try digest(m.mdl, m.slots.get(4).?) };
        }

        fn run(p: *Self, rank: usize, m: *P.Model) !void {
            var ids: [from + 97]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
            for (&p.logits[rank]) |*x| dsv41.hold(x, .{});
            defer for ([_]u32{ 1, 2, 3, 4 }) |slot| P.table.release_slot.?(m, slot);
            try testing.expect(h.begin_prompt_at.?(m, 3, .of(&start), .{}, 0, start.len - 1).isOk());
            _ = mlx.mlx_array_free(try P.forward(m, 3, &start, 0, .last_row, null));
            try testing.expect(h.begin_prompt_at.?(m, 4, .of(ids[0 .. from + 1]), .{}, 0, from).isOk());
            _ = mlx.mlx_array_free(try P.forward(m, 4, ids[0 .. from + 1], 0, .last_row, null));
            var kept: abi.Handle = null;
            defer h.free(m, kept);
            try testing.expect(h.snapshot(m, 4, &kept).isOk() and kept != null);
            P.table.release_slot.?(m, 4);
            try testing.expect(h.restore_at(m, 1, kept, from).isOk());
            try testing.expect(h.begin_prompt_at.?(m, 1, .of(&ids), .{}, from, ids.len - 1).isOk());
            var b: Host = .{ .m = m, .p = p, .rank = rank };
            const writing = p.form == .writing or p.form == .short or p.form == .cancel;
            var company: ride_rounds.Company = .{ .ctx = &b, .decoding = @intFromBool(writing), .round = &Host.round, .per_pass = true, .between = &Host.between };
            if (p.form == .short) company.size = @offsetOf(ride_rounds.Company, "between");
            const f: abi.Forward = .{ .mode = .prefill, .prefill = true, .rows = ids.len - from, .tokens = .of(ids[from..]), .slots = .of(&.{1}), .positions = .of(&.{from}) };
            var out: abi.ForwardOut = .{};
            const v = if (p.form == .apart) P.table.forward(m, &f, &out) else P.table.forward_company.?(m, &f, &company, &out);
            p.logits[rank][0] = .{ .ctx = out.logits.ctx };
            const apart = p.form == .apart or p.form == .short;
            const cancelled = p.form == .cancel;
            try testing.expect(!m.between and m.mdl.chunk == null and m.n_open == 0);
            try testing.expectEqual(@as(usize, if (apart) 0 else if (cancelled) 1 else 2), b.calls);
            try testing.expectEqual(@as(usize, if (!writing) 0 else if (cancelled) 1 else 2), b.steps);
            if (cancelled) {
                try testing.expect(!v.isOk() and std.mem.eql(u8, v.why.slice(), "Cancelled") and !m.slots.contains(1));
            } else {
                try testing.expect(v.isOk());
                try mlx.check(mlx.mlx_array_eval(p.logits[rank][0]));
                p.states[rank][0] = try check(m, 1, ids[0 .. ids.len - 1]);
            }
            if (apart) try b.read();
            while (b.steps < 2) try b.write();
            p.states[rank][1] = try check(m, 2, small[0 .. small.len - 1]);
            p.states[rank][2] = try check(m, 3, start[0 .. start.len - 1]);
        }
    };
    var ps: [std.enums.values(Program.Form).len]Program = undefined;
    for (&ps, std.enums.values(Program.Form)) |*p, form| p.* = .{ .form = form };
    defer for (&ps) |*p| for (&p.logits) |*xs| for (xs) |*x| dsv41.hold(x, .{});
    for (&ps) |*p| {
        errdefer std.debug.print("pass guests {t}\n", .{p.form});
        try pair.settle(p);
        try sameCalls();
        const first = @intFromBool(p.form == .cancel);
        for (0..2) |r| {
            for (ps[0].logits[r][first..], p.logits[r][first..]) |want, got| try testing.expect(try same(want, got));
            for (ps[0].states[r][first..], p.states[r][first..]) |want, got| try testing.expectEqual(want, got);
        }
    }
    if (comptime answered) try testing.expectEqual(0, answers.strangers);
}
