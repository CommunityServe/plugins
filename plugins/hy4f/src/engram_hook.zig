//! The runner's glue to the Engram module (`engram/root.zig`): its open at load, a forward's read-ahead of its rows
//! (`begin`, from the slot's ids and its id history), the update of the streams at an Engram layer (`apply`, before the
//! layer's attention hyper-connection) and the forward's end (`end`, which also writes the slot's new history).
//! The id history is the slot's last two ids, kept in the engine's cache as layer 0's `.conv` state, f32 `[1, 3]`:
//! the count of ids so far (capped at 2), then the two ids, the newest last; none before the slot's first forward.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
pub const engram = @import("engram/root.zig");

/// The history's state slot: layer 0's `.conv` (the cache declares one recurrent entry per layer when the pack has
/// Engram layers).
pub const history_layer: u32 = 0;

/// One slot's forward through the Engram: the module and its batch of rows.
pub const Fwd = struct { e: *engram.Engram, b: *engram.Batch };

/// `streams` `[1, S, 4, H]` f32 at decoder layer `l` with Engram's update added; unchanged without a forward batch.
pub fn apply(fwd: ?Fwd, g: *ops.Graph, l: u32, streams: ops.Array) !ops.Array {
    const f = fwd orelse return streams;
    if (!f.e.isEngramLayer(l)) return error.Hy4fEngramLayerMismatch;
    return f.e.apply(g, f.b, l, streams);
}

/// The read-ahead (`Config.engram_ahead`): the prompt the engine is prefilling, from `CacheHooks.resume_prompt` (called before the
/// prompt's first chunk with the whole prompt), so each chunk's forward reads the next chunk's rows ahead
/// (`readAhead`). Held between the hook and the prompt's last chunk; a forward that is not one of its chunks drops it.
pub const Ahead = struct {
    ids: ?[]u32 = null,

    /// Keeps a copy of `prompt` (none where it cannot be copied: no read-ahead, nothing else changes).
    pub fn set(a: *Ahead, prompt: []const u32) void {
        a.clear();
        a.ids = std.heap.c_allocator.dupe(u32, prompt) catch null;
    }

    pub fn clear(a: *Ahead) void {
        if (a.ids) |p| std.heap.c_allocator.free(p);
        a.ids = null;
    }
};

/// The read-ahead (`Config.engram_ahead`): after a forward of `ids` at `pos` queued its own reads (`cur`), the rows of the kept prompt's
/// next `ids.len` tokens (fewer at its end), the prompt's ids before them their history, read into the store's LRU
/// (`Store.readAhead`). A forward that is not the kept prompt's (another request, a verify, decode) drops it, and so
/// does its last chunk. A read-ahead that cannot start costs nothing but itself: the next forward reads its own rows.
pub fn readAhead(a: *Ahead, e: *engram.Engram, cur: *const engram.Batch, ids: []const u32, pos: u32) void {
    const p = a.ids orelse return;
    const end = @as(usize, pos) + ids.len;
    if (end >= p.len or !std.mem.eql(u32, p[pos..end], ids)) return a.clear();
    const next = p[end..@min(p.len, end + ids.len)];
    if (e.store.readAhead(&.{.{ .ids = next, .history = p[0..end] }}, cur)) |_| {} else |err| {
        kit.log.warn("hy4f: the Engram read-ahead: the next chunk's rows are not read ahead ({s}); the chunk reads them itself\n", .{@errorName(err)});
    }
}

/// The slot's id history (up to 2 ids, oldest first) from its cache state into `buf`; empty at position 0. A slot
/// past position 0 with no history (a cache that lost its state) is refused by name.
pub fn history(cops: *const abi.CacheOps, cache: abi.Handle, pos: u32, buf: *[2]u32) ![]const u32 {
    const st = cops.state(cache, history_layer, .conv);
    if (st.ctx == null) {
        if (pos != 0) return error.Hy4fEngramHistoryMissing;
        return buf[0..0];
    }
    if (pos == 0) return buf[0..0];
    const a: mlx.mlx_array = .{ .ctx = st.ctx };
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_astype(&c, a, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(c));
    if (mlx.mlx_array_size(c) != 3) return error.Hy4fEngramHistoryShape;
    const d = (mlx.mlx_array_data_float32(c) orelse return error.Hy4fEngramHistoryShape)[0..3];
    const n: usize = @intFromFloat(@min(@max(d[0], 0), 2));
    for (0..n) |i| buf[i] = @intFromFloat(d[3 - n + i]);
    return buf[0..n];
}

/// Writes the slot's history after a forward of `ids` that followed `prev`.
pub fn setHistory(cops: *const abi.CacheOps, cache: abi.Handle, prev: []const u32, ids: []const u32) !void {
    var all: [4]u32 = undefined;
    var n: usize = 0;
    for (prev) |x| {
        all[n] = x;
        n += 1;
    }
    const tail_n: usize = @min(ids.len, 2);
    for (ids[ids.len - tail_n ..]) |x| {
        all[n] = x;
        n += 1;
    }
    const keep: usize = @min(n, 2);
    var row: [3]f32 = .{ @floatFromInt(keep), 0, 0 };
    for (0..keep) |i| row[3 - keep + i] = @floatFromInt(all[n - keep + i]);
    const shape = [_]c_int{ 1, 3 };
    const arr = mlx.mlx_array_new_data(&row, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(arr);
    if (!cops.set_state(cache, history_layer, .conv, .{ .ctx = arr.ctx }).isOk()) return error.CacheStateRefused;
}

/// The store's keep-warm read (`store.Options.warm_us` = `store.warm_idle_us`), on by default, so a decode's Engram rows
/// do not wait for the SSD to wake after an idle round (store.zig's module doc); `HY4F_ENGRAM_WARM=0` turns it off (a
/// diagnosis). The tests set `warm_test` (the idle in us, 0: off) instead of the variable; null: the variable decides.
pub var warm_test: ?u32 = null;

fn warmUs() u32 {
    if (warm_test) |us| return us;
    const v = std.c.getenv("HY4F_ENGRAM_WARM") orelse return engram.store.warm_idle_us;
    return if (std.mem.eql(u8, std.mem.span(v), "0")) 0 else engram.store.warm_idle_us;
}

/// The Engram of the pack at `ctx`, or null when its config has no Engram layers. `opts`: the update's kernels
/// (`layer.Engram.open`); `ahead`: the next chunk's read-ahead (`Config.engram_ahead`), which `adopt` (the read-ahead
/// built on the helper thread) needs, left off without it; the keep-warm read unless `HY4F_ENGRAM_WARM=0` (`warmUs`).
pub fn open(ctx: *const abi.LoadCtx, s: ops.Stream, opts: engram.Opts, ahead: bool, adopt: bool) !?*engram.Engram {
    const gpa = std.heap.c_allocator;
    const buf = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(buf);
    var why: abi.Verdict = .ok;
    const json = ctx.dir.readFile("config.json", buf, &why) orelse return error.Hy4fConfigUnreadable;
    const cfg = (try engram.Config.parse(gpa, json)) orelse return null;
    const src = ctx.weights orelse return error.UnsupportedWeightSource;
    const warm = warmUs();
    const pool: engram.store.Options = .{ .adopt = adopt and ahead, .warm_us = warm };
    const e = try engram.Engram.open(gpa, ctx.model_dir.slice(), &cfg, src, s, opts, pool);
    if (warm > 0) {
        if (e.store.warm != null)
            kit.log.info("hy4f: the Engram keep-warm read engaged: one table row read off the SSD when no read has ended for {d} us, while a forward began in the last {d} ms (into its own buffer: no row the forward reads moves; HY4F_ENGRAM_WARM=0 turns it off)\n", .{ warm, pool.warm_active_ms })
        else
            kit.log.warn("hy4f: the Engram keep-warm thread did not start: the Engram reads as with HY4F_ENGRAM_WARM=0\n", .{});
    } else kit.log.info("hy4f: the Engram keep-warm read off (HY4F_ENGRAM_WARM=0)\n", .{});
    return e;
}
