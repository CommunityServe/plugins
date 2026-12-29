//! The pair in one process: both ranks' models over the tiny fixture pack, their collectives met without a wire.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const digest = @import("draft_test.zig").digest;
const engram_parts = @import("deepseek_v41/engram_parts.zig");
const batch = @import("deepseek_v41/batch.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const inside = @import("deepseek_v41/inside.zig");
const inside_test = @import("inside_test.zig");
const Apart = @import("batch_test.zig").Apart;
const testing = std.testing;

const A = mlx.mlx_array;

/// Two ranks on one thread: a collective meets the other rank's part from its latest run of the same program, and each
/// pass reruns both ranks' whole program until no part changes (a part depends only on those before it, so a pass fixes
/// at least one more). A part not there yet stands as zeros, or as this rank's own with `echo`, which the ranks' check of
/// a prompt takes. Sums add in rank order on both ranks.
pub const Group = struct {
    var rank: usize = 0;
    var echo: bool = false;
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
        const there = parts[1 - rank].items;
        var both = [2]A{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        try mlx.check(mlx.mlx_array_set(&both[rank], x));
        const other = &both[1 - rank];
        if (k < there.len and mlx.mlx_array_dtype(there[k]) == mlx.mlx_array_dtype(x) and std.mem.eql(c_int, mlx.getShape(there[k]), mlx.getShape(x)))
            try mlx.check(mlx.mlx_array_set(other, there[k]))
        else if (echo or mlx.mlx_array_dtype(x) == .int32)
            // The words two ranks compare (`checkRanksAgree`) before the other one ran: zeros would be another prompt.
            try mlx.check(mlx.mlx_array_set(other, x))
        else {
            const sh = mlx.getShape(x);
            try mlx.check(mlx.mlx_zeros(other, sh.ptr, sh.len, mlx.mlx_array_dtype(x), cpu orelse mlx.gpuStream()));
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
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, cpu orelse mlx.gpuStream()));
        } else try mlx.check(mlx.mlx_add(&o, both[0], both[1], cpu orelse mlx.gpuStream()));
        if (!crosses) try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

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

fn same(a: A, b: A) !bool {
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

        /// The head's copy in 4 bits, also where a full Mac left it out.
        pub fn copyHead(m: *P.Model) !void {
            const part = &m.mdl.head_part;
            if (part.upper == null) part.upper = try dkern.head4.Upper.of(m.mdl, &part.lin) orelse return error.Declined;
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
            mine[0] = try pick(try P.forward(m, 1, &p.prompt, 0, .last_row, null));
            for (1..steps) |t| mine[t] = try pick(try P.forward(m, 1, mine[t - 1 ..][0..1], n + t - 1, .last_row, null));
            var t1 = try pick(try P.forward(m, 2, &p.prompt, 0, .last_row, null));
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
                    p.best[r][k] = try picks(.{ .ctx = out.logits.ctx });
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

        fn pick(logits: A) !u32 {
            return (try picks(logits))[0];
        }

        /// Each row's first best token; zeros past the last row.
        fn picks(logits: A) ![4]u32 {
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
    try startSteps(P, &pair, &p.prompt);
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
            defer P.early.set(false);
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
            defer P.early.set(false);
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
    // The last step begins the first table's layer once more.
    try testing.expect(dsv41.aheadLayers(pair.ranks[0].mdl) > pair.ranks[0].mdl.engrams[0].layer);
    try testing.expectEqual(want_early.gathers + 2 * Program.steps + 1, early.gathers);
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
    Group.cpu = s;
    defer Group.cpu = null;
    defer Group.leave();
    defer dsv41.clusterHooks().* = .{};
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
            .block = 3,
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
    const blocked = [_]bool{ true, true, true, false, true, true, true, true };
    const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_));
    try greedyGroups(P, &pair, mask);
    try groupEdges(P, &models[0], mask);
    try @import("gap_test.zig").cpuRounds(P, &pair);
    try aheadRounds(P, &pair, mask);
    try startRounds(P, &pair, mask);
    try drawnSteps(P, &pair);
    try @import("together_test.zig").cpu(P, &pair, mask);
    try sampledGroups(P, &pair, mask);
    try checkPrefixes(P, &pair);
    try checkPictures(P, &pair);
}

/// The trunk repeats the current token unless the mask forces 3. Check both shards, staggered
/// blocks and the exact positions each rank commits, with just two words per verified row.
fn greedyGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        n: u32,
        mask: abi.Array,
        rounds: [2][32]abi.Round = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            defer m.ahead.clear();
            var slots: [32]u32 = undefined;
            var fs: [32]abi.Forward = undefined;
            var outs: [32]abi.ForwardOut = @splat(.{});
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
    for ([_]u32{ 2, 10, 16, 32 }) |n| for ([_]bool{ false, true }) |masked| {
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
            // Three gathers of drafts, the trunk's, and three of the next round's drafts.
            try testing.expectEqual(7, parts.items.len);
            try testing.expectEqualSlices(c_int, &.{ rows, 2 }, mlx.getShape(parts.items[3]));
        }
    };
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
            defer P.early.set(false);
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
    for (got.tally) |t| try testing.expectEqualDeep(P.early.Tally.Count{ .ran = 4 }, t.step);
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
/// gathers the row and the token. With the setting off the call is refused, never answered greedily.
fn drawnSteps(comptime P: type, pair: *Pair(P)) !void {
    if (comptime !P.early.samples) return;
    const Program = struct {
        const n = 24;
        mask: A,
        serial: bool,
        ids: [2][n]u32 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(false);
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
fn checkPrefixes(comptime P: type, pair: *Pair(P)) !void {
    const Program = struct {
        /// Pairs four and five are saved where the host asks, before the prompt's last four ids. The last goes on from
        /// there with nothing to save, as a request does that asks something beside a conversation.
        const kept = if (@hasField(abi.AuxHooks, "begin_prompt_at")) 12 else 6;
        logits: [2][kept]A = @splat(@splat(.{ .ctx = null })),
        states: [2][kept]u64 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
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
            for (([_]usize{ 24, 24, 29, 29, 25, 25, 29, 29, 34, 34, 34, 34 })[0..kept], ([_]usize{ 0, 23, 23, 28, 23, 24, 0, 25, 25, 30, 25, 25 })[0..kept], 0..) |len, pos, k| {
                const ids: []const u32 = if (len > tokens.len) &fork else tokens[0..len];
                const slot: u32 = @intCast(100 + k);
                defer P.table.release_slot.?(m, slot);
                if (pos != 0) try testing.expect(h.restore_at(m, slot, saved[if (k % 2 == 1 and k < 10) k / 2 else if (k > 6) 3 else 0], pos).isOk());
                const asked = k >= 6 and k < 10;
                const at = if (asked) len - 4 else len - 1;
                try testing.expect((if (!asked) h.begin_prompt(m, slot, .of(ids), .{}, pos, k % 2 == 0) else if (kept > 6) h.begin_prompt_at.?(m, slot, .of(ids), .{}, pos, at) else unreachable).isOk());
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
            }
        }
    };
    var p: Program = .{};
    defer for (p.logits) |row| for (row) |o| if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try pair.settle(&p);
    for (p.logits[0], p.logits[1]) |a, b| try testing.expect(try same(a, b));
    for (p.logits, p.states) |logits, states| for (0..Program.kept / 2) |i| {
        try testing.expect(try same(logits[2 * i], logits[2 * i + 1]));
        try testing.expectEqual(states[2 * i], states[2 * i + 1]);
    };
}

pub fn prefixes(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    try checkPrefixes(P, &pair);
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
        const write = try testing.allocator.alloc(f32, size);
        defer testing.allocator.free(write);
        const none = try testing.allocator.alloc(f32, size);
        defer testing.allocator.free(none);
        @memset(none, 0);
        var rng = std.Random.DefaultPrng.init(41);
        for (0..rows) |l| {
            const row = write[l * cfg.hidden_size ..][0..cfg.hidden_size];
            var norm: f32 = 0;
            for (row) |*x| {
                x.* = rng.random().floatNorm(f32);
                norm += x.* * x.*;
            }
            for (row) |*x| x.* /= @sqrt(norm);
        }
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
        logits: [2]A = @splat(.{ .ctx = null }),

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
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
        var runs: [4]Program = @splat(.{ .ids = ids, .scale = 1 });
        runs[1].resume_at = true;
        runs[2].scale = -1;
        runs[3].as_text = true;
        defer for (runs) |p| for (p.logits) |y| if (y.ctx != null) {
            _ = mlx.mlx_array_free(y);
        };
        for (&runs) |*p| {
            try pair.settle(p);
            try testing.expect(try same(p.logits[0], p.logits[1]));
        }
        try testing.expect(try same(runs[0].logits[0], runs[1].logits[0]));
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
