//! The one entry for an in-process load of a pack this plugin claims: a test or tool that loads a real pack opens it
//! here, and nowhere else. `open` calls the plugin's own table (plugin.zig `table`), the functions the server calls:
//! its claim, its parse (the runner's, the served drafter's block, the hint8_trunk marker with its shard check) and its
//! load (the pair and row_qmv checks, then the runner's: configureLoad, the weights, `init` with the served options,
//! and the steps after it). It holds no decision of its own; it gives the load what the server gives a pack with no
//! model settings: config.json as stored, the model settings the arm names (default none), the GPU stream, the
//! process's host table, and no weights map (the plugin reads the pack itself, `loadPack`).
//!
//! An arm differs from the served load only by its `Arm`: the model settings the server would pass (`{"mtp":false}`)
//! and `levers`, the plugin options the server reads from its environment. `open` sets the levers for the load's
//! lifetime, through the same variables the server reads, and `close` puts back what was there; no caller sets a lever
//! around a load by hand.
//!
//! One model at a time: a load sets process-wide state (flash attention, the lever bits, the Engram LRU size,
//! `fuse.ps().mxfp8_qmm`, the keep_wide reserve, the phase profile) that its unload clears and the next load rewrites,
//! as the server runs one model per process. A second `open` while one is live is refused by name.
//!
//! A real pack's `dsv41.init` refuses a caller that is not this load (`InitOpts.load`, set only by the runner's
//! `loadModel`), so a hand-assembled load of a claimed pack fails by name at its first call.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const owner = @import("../plugin.zig");
const runner = @import("ds41/plugin.zig");
const dsv41 = @import("ds41/deepseek_v41.zig");
const env = @import("env.zig");
const lev = @import("ds41/levers.zig");
const comp = @import("composition.zig");
const flash_attn = @import("ds41/prompt/flash_attn.zig");
const scratch_attn = @import("ds41/prompt/scratch_attn.zig");
const engram_decode = @import("ds41/decode/engram_decode.zig");
const FsPackDir = @import("pack_dir.zig").FsPackDir;

/// One of the plugin's options (a lever row of src/ds41/levers.zig, `PRECISION` or a stack switch `STACK_<STACK>`) at
/// a value for one load; null leaves its variable unset. Made only by `of`, which refuses any other name at compile
/// time.
pub const Lever = struct {
    variable: [:0]const u8,
    legacy: [:0]const u8,
    value: ?[:0]const u8,

    pub fn of(comptime name: @EnumLiteral(), value: ?[:0]const u8) Lever {
        return .{
            .variable = comptime variableOf(@tagName(name)),
            .legacy = comptime std.fmt.comptimePrint("{s}{s}", .{ env.legacy_prefix, @tagName(name) }),
            .value = value,
        };
    }
};

fn variableOf(comptime name: []const u8) [:0]const u8 {
    @setEvalBranchQuota(200_000);
    const v = std.fmt.comptimePrint("{s}{s}", .{ lev.prefix, name });
    const row = for (lev.rows) |r| {
        if (std.mem.eql(u8, r.name, name)) break true;
    } else false;
    if (!(row or std.mem.eql(u8, name, "PRECISION") or std.mem.startsWith(u8, name, "STACK_")) or !@hasDecl(env.vars, v))
        @compileError("load: " ++ v ++ " is not one of the plugin's options");
    return v;
}

/// How an in-process load differs from the served one: the model settings (`LoadCtx.settings_json`, the parse's too;
/// "" = none, as a server with no model settings) and the levers set for its lifetime.
pub const Arm = struct {
    settings_json: []const u8 = "",
    levers: []const Lever = &.{},
};

pub const Error = error{ Dsv41SecondLiveLoad, Dsv41ConfigUnreadable, Dsv41PackNotClaimed, Dsv41ParseRefused, Dsv41LoadRefused, Dsv41LeverNotSet };

var live = false;

/// A lever's variable as it was before the load (null: unset).
const Saved = struct { variable: [:0]const u8, old: ?[:0]u8, legacy: [:0]const u8, old_legacy: ?[:0]u8 };

/// Sets `levers` (later entries win), returning what to put back.
fn apply(gpa: std.mem.Allocator, levers: []const Lever) ![]Saved {
    const saved = try gpa.alloc(Saved, levers.len);
    var n: usize = 0;
    errdefer {
        restore(gpa, saved[0..n]);
        gpa.free(saved);
    }
    for (levers) |l| {
        const old: ?[:0]u8 = if (env.byName(l.variable.ptr)) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null;
        errdefer if (old) |o| gpa.free(o);
        const old_legacy: ?[:0]u8 = if (l.legacy.len > 0) (if (env.byName(l.legacy.ptr)) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null) else null;
        saved[n] = .{ .variable = l.variable, .old = old, .legacy = l.legacy, .old_legacy = old_legacy };
        n += 1;
        if (l.value) |v| {
            if (!env.setForeign(l.variable.ptr, v.ptr)) return error.Dsv41LeverNotSet;
        } else {
            env.unsetForeign(l.variable.ptr);
            if (l.legacy.len > 0) env.unsetForeign(l.legacy.ptr);
        }
    }
    lev.refresh();
    return saved;
}

/// Puts back what `apply` changed, last first, and frees it.
fn restore(gpa: std.mem.Allocator, saved: []const Saved) void {
    var i = saved.len;
    while (i > 0) {
        i -= 1;
        if (saved[i].old) |o| {
            _ = env.setForeign(saved[i].variable.ptr, o.ptr);
            gpa.free(o);
        } else env.unsetForeign(saved[i].variable.ptr);
        if (saved[i].legacy.len > 0) {
            if (saved[i].old_legacy) |o| {
                _ = env.setForeign(saved[i].legacy.ptr, o.ptr);
                gpa.free(o);
            } else env.unsetForeign(saved[i].legacy.ptr);
        }
    }
    lev.refresh();
}

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    fs: FsPackDir,
    dir: abi.PackDir,
    model_dir: [:0]u8,
    settings: [:0]u8,
    saved: []Saved,
    parsed: abi.Parsed,
    stream: mlx.mlx_stream,
    mp: *anyopaque,

    /// The model the load built (`runner.moduleOf`).
    pub fn model(self: *const Loaded) *dsv41.Dsv41Model {
        return runner.moduleOf(self.mp);
    }

    /// The composition the load serves (the record the served load logs).
    pub fn composition(self: *const Loaded) comp.Composition {
        return comp.of(self.model());
    }

    /// The plugin's unload and the parse's free, as the server does at a model's close; then the process state the
    /// load's `configureLoad` set back at its defaults (flash attention off, the ring regions, the Engram LRU size), so
    /// a fixture test after a real-pack test in the same process runs as it would alone; then the levers put back.
    pub fn close(self: *Loaded) void {
        const gpa = self.gpa;
        _ = mlx.mlx_synchronize(self.stream);
        owner.table.unload(self.mp);
        owner.table.free_parsed(&self.parsed);
        flash_attn.ps().* = .{};
        scratch_attn.ps().ring_regions = true;
        engram_decode.ps().lru_mb = engram_decode.default_mb;
        _ = mlx.mlx_stream_free(self.stream);
        self.fs.close();
        restore(gpa, self.saved);
        gpa.free(self.saved);
        gpa.free(self.settings);
        gpa.free(self.model_dir);
        gpa.destroy(self);
        live = false;
    }
};

/// The pack at `dir` (an absolute path) loaded as the server loads it, with `arm`'s settings and levers. Every refusal
/// is an error by name with its reason printed; none skips.
pub fn open(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, arm: Arm) !*Loaded {
    if (live) {
        std.debug.print("[dsv41-load] REFUSED: {s}: another model of this process is still open (one load at a time)\n", .{dir});
        return error.Dsv41SecondLiveLoad;
    }
    const self = try gpa.create(Loaded);
    errdefer gpa.destroy(self);
    self.gpa = gpa;
    self.fs = try FsPackDir.open(io, dir);
    errdefer self.fs.close();
    self.dir = self.fs.packDir();
    self.model_dir = try gpa.dupeSentinel(u8, dir, 0);
    errdefer gpa.free(self.model_dir);
    self.settings = try gpa.dupeSentinel(u8, arm.settings_json, 0);
    errdefer gpa.free(self.settings);

    const buf = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(buf);
    var why: abi.Verdict = .{};
    const cj = self.dir.readFile("config.json", buf, &why) orelse {
        std.debug.print("[dsv41-load] REFUSED: {s}/config.json does not read ({s})\n", .{ dir, why.why.slice() });
        return error.Dsv41ConfigUnreadable;
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const mt = try kit.sdk.plugin.modelTypeOf(arena.allocator(), cj);
    if (owner.table.claims(.of(mt), .of(cj), &self.dir) == .no) {
        std.debug.print("[dsv41-load] REFUSED: {s}: ds41_hint8 does not claim this pack (model_type '{s}')\n", .{ dir, mt });
        return error.Dsv41PackNotClaimed;
    }

    self.saved = try apply(gpa, arm.levers);
    errdefer {
        restore(gpa, self.saved);
        gpa.free(self.saved);
    }
    self.parsed = .{};
    const pv = owner.table.parse(&self.dir, .of(cj), .of(self.settings), null, false, &self.parsed);
    if (!pv.isOk()) {
        std.debug.print("[dsv41-load] REFUSED: {s}: the plugin's parse refused the pack ({t}: {s})\n", .{ dir, pv.code, pv.why.slice() });
        return error.Dsv41ParseRefused;
    }
    errdefer owner.table.free_parsed(&self.parsed);
    self.stream = mlx.gpuStream();
    errdefer _ = mlx.mlx_stream_free(self.stream);
    const host: ?*const kit.abi.host.Host = if (kit.host.Host.process()) |h| h.t else |_| null;
    var lv: abi.Verdict = .{};
    self.mp = owner.table.load(&.{
        .model_dir = .of(self.model_dir),
        .dir = &self.dir,
        .parsed = &self.parsed,
        .settings_json = .of(self.settings),
        .stream = .{ .ctx = self.stream.ctx },
        .stream_kind = .of(mlx.streamIsGpu(self.stream)),
        .host = host,
    }, &lv) orelse {
        std.debug.print("[dsv41-load] REFUSED: {s}: the plugin's load refused the pack ({t}: {s})\n", .{ dir, lv.code, lv.why.slice() });
        return error.Dsv41LoadRefused;
    };
    live = true;
    return self;
}

// ── tests ──

const testing = std.testing;

test "ds41_hint8 load: an arm's levers are set for the load and what was there is put back, set or unset, last one winning" {
    const pf = Lever.of(.PF_INT8, "5");
    try testing.expectEqualStrings("DS41_HINT8_PF_INT8", pf.variable);
    // The state before: PF_INT8 unset, HEAD8 at 1.
    const was_pf = env.override(.DS41_HINT8_PF_INT8, null);
    defer was_pf.restore();
    const was_h8 = env.override(.DS41_HINT8_HEAD8, "1");
    defer was_h8.restore();
    const was_pr = env.override(.DS41_HINT8_PRECISION, null);
    defer was_pr.restore();
    const saved = try apply(testing.allocator, &.{ pf, Lever.of(.HEAD8, "0"), Lever.of(.HEAD8, null), Lever.of(.PRECISION, "lossless") });
    try testing.expectEqualStrings("5", env.span(.DS41_HINT8_PF_INT8).?);
    try testing.expect(env.get(.DS41_HINT8_HEAD8) == null);
    try testing.expectEqualStrings("lossless", env.span(.DS41_HINT8_PRECISION).?);
    restore(testing.allocator, saved);
    testing.allocator.free(saved);
    try testing.expect(env.get(.DS41_HINT8_PF_INT8) == null);
    try testing.expectEqualStrings("1", env.span(.DS41_HINT8_HEAD8).?);
    try testing.expect(env.get(.DS41_HINT8_PRECISION) == null);
}

test "dsv41 init: a converted pack (the side shard beside config.json) is refused by name outside the plugin's load, before it reads a weight; a pack the plugin does not claim still loads by hand" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const cfg: @import("ds41/config.zig").Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    var w = @import("mlx_serve").weights.resident.Weights.init(gpa);
    defer w.deinit();
    // No side shard (a fixture's or the Tiny oracle's pack): init goes on, to the first weight its empty map lacks.
    if (dsv41.init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir })) |m| {
        m.deinit();
        return error.TestUnexpectedResult;
    } else |e| try std.testing.expect(e != error.Dsv41PackOutsideTheLoad);
    // The converter's side shard beside it: a pack the plugin claims, refused by name.
    try tmp.dir.writeFile(io, .{ .sub_path = @import("../config.zig").marker_file, .data = "" });
    try std.testing.expectError(error.Dsv41PackOutsideTheLoad, dsv41.init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir }));
}
