//! Runs the tiny ERNIE model from `$ERNIE_ORACLE_DIR/tiny_out/` through this plugin's forward and compares each
//! layer and the logits with the LeanZero reference's dump. Built and run by `parity.sh` (opt-in: it links the
//! host's MLX, so it is not part of `zig build test`).
//! The tiny fixture is all F32, so its safetensors are read directly (no lazy `Load` primitive).

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const model_mod = @import("model.zig");
const config_mod = @import("config.zig");
const state = @import("state.zig");
const dsa = @import("dsa.zig");
const dspark_mod = @import("dspark.zig");
const attn = @import("attn.zig");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;

const gpa = std.heap.c_allocator;

const Store = struct {
    data: []const u8,
    header: std.json.ObjectMap,
};

const MapSrc = struct {
    st: *const Store,
    pub fn tensor(self: MapSrc, name: []const u8) c.mlx_array {
        const v = self.st.header.get(name) orelse return c.mlx_array_new();
        const obj = v.object;
        const offs = obj.get("data_offsets").?.array;
        const start: usize = @intCast(offs.items[0].integer);
        const stop: usize = @intCast(offs.items[1].integer);
        const shp = obj.get("shape").?.array;
        var dims: [8]c_int = undefined;
        for (shp.items, 0..) |it, i| dims[i] = @intCast(it.integer);
        const ptr = self.st.data.ptr + start;
        _ = stop;
        return c.mlx_array_new_data(ptr, &dims, @intCast(shp.items.len), c.MLX_FLOAT32);
    }
};

/// The oracle root: `$ERNIE_ORACLE_DIR` or the author's tree (see parity.sh).
fn oracleDir() []const u8 {
    if (std.c.getenv("ERNIE_ORACLE_DIR")) |d| return std.mem.span(d);
    return "/Users/teejer/Documents/ai/inference/model/amazonErgo/oracle";
}

fn zpath(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn check(rc: c_int) void {
    if (rc != 0) @panic("mlx call failed");
}

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn fread(ptr: [*]u8, size: usize, n: usize, f: *anyopaque) usize;
extern "c" fn fseek(f: *anyopaque, off: c_long, whence: c_int) c_int;
extern "c" fn ftell(f: *anyopaque) c_long;
extern "c" fn fclose(f: *anyopaque) c_int;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, n: usize, f: *anyopaque) usize;

fn dumpF32(a: c.mlx_array, path: []const u8) !void {
    var arr = a;
    const vec = c.mlx_vector_array_new_data(&arr, 1);
    _ = c.mlx_eval(vec);
    _ = c.mlx_vector_array_free(vec);
    const p = c.mlx_array_data_float32(a);
    var len: usize = 1;
    for (c.mlx_array_shape(a)[0..@intCast(c.mlx_array_ndim(a))]) |d| len *= @intCast(d);
    const z = try gpa.allocSentinel(u8, path.len, 0);
    defer gpa.free(z);
    @memcpy(z, path);
    const f = fopen(z.ptr, "wb") orelse return error.OpenFailed;
    defer _ = fclose(f);
    _ = fwrite(@ptrCast(p), 4, len, f);
}

fn readFile(path: []const u8) ![]u8 {
    const z = try gpa.allocSentinel(u8, path.len, 0);
    defer gpa.free(z);
    @memcpy(z, path);
    const f = fopen(z.ptr, "rb") orelse return error.OpenFailed;
    defer _ = fclose(f);
    _ = fseek(f, 0, 2);
    const len: usize = @intCast(ftell(f));
    _ = fseek(f, 0, 0);
    const buf = try gpa.alloc(u8, len);
    if (fread(buf.ptr, 1, len, f) != len) return error.ReadFailed;
    return buf;
}

/// A graph-owned array as an independent handle (the graph frees its own at deinit).
fn keep(a: c.mlx_array) c.mlx_array {
    var r = c.mlx_array_new();
    _ = c.mlx_array_set(&r, a);
    return r;
}

fn maxDiff(g: *ops.Graph, a: c.mlx_array, b: c.mlx_array) !f32 {
    const diff = try g.op(c.mlx_subtract, .{ a, b });
    const maxdiff = try g.op(c.mlx_max, .{ try g.op(c.mlx_abs, .{diff}), false });
    var md: f32 = 0;
    check(c.mlx_array_item_float32(&md, maxdiff));
    return md;
}

pub fn main() !void {
    var dev = c.mlx_device_new();
    check(c.mlx_get_default_device(&dev));
    var stream = c.mlx_stream_new();
    check(c.mlx_get_default_stream(&stream, dev));

    var dirbuf: [512]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, "{s}/tiny_out", .{oracleDir()});
    var pbuf: [256]u8 = undefined;
    const cfg_text = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/config.json", .{dir}));
    defer gpa.free(cfg_text);
    var parsed: abi.Parsed = .{};
    const memdir: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_text }} };
    const v = config_mod.parse(&memdir.packDir(), abi.Str.of(cfg_text), .{}, null, true, &parsed);
    if (!v.isOk()) {
        std.debug.print("parse refused: {s}\n", .{v.why.slice()});
        return error.ParseRefused;
    }
    defer config_mod.freeParsed(&parsed);

    const wbytes = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/weights.safetensors", .{dir}));
    defer gpa.free(wbytes);
    const hlen = std.mem.readInt(u64, wbytes[0..8], .little);
    const hjson = try std.json.parseFromSlice(std.json.Value, gpa, wbytes[8 .. 8 + hlen], .{});
    defer hjson.deinit();
    const store: Store = .{ .data = wbytes[8 + hlen ..], .header = hjson.value.object };

    var m = try model_mod.load(config_mod.of(&parsed).*, MapSrc{ .st = &store }, stream);

    var g: ops.Graph = .init(stream);
    defer g.deinit();

    const idbytes = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/ids.bin", .{dir}));
    defer gpa.free(idbytes);
    const ids = c.mlx_array_new_data(idbytes.ptr, &[_]c_int{ 1, @intCast(idbytes.len / 4) }, 2, c.MLX_INT32);

    for (0..m.layers.len) |i| {
        const out = try m.run(&g, ids, 0, @intCast(i), null, true, null, null);
        var namebuf: [256]u8 = undefined;
        const gname = try std.fmt.bufPrint(&namebuf, "{s}/layer{d}.bin", .{ dir, i });
        const gb = try readFile(gname);
        defer gpa.free(gb);
        const nd = c.mlx_array_ndim(out);
        const want = c.mlx_array_new_data(gb.ptr, c.mlx_array_shape(out), @intCast(nd), c.MLX_FLOAT32);
        const ld = try maxDiff(&g, out, want);
        std.debug.print("layer{d} max abs diff: {e}\n", .{ i, ld });
        if (ld > 1e-3) return error.Mismatch;
    }

    const out = try m.forward(&g, ids, 0);
    const golden = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/logits.bin", .{dir}));
    defer gpa.free(golden);
    const want = c.mlx_array_new_data(golden.ptr, &[_]c_int{ 1, 6, @intCast(golden.len / 4 / 6) }, 3, c.MLX_FLOAT32);
    const md = try maxDiff(&g, out, want);
    std.debug.print("logits max abs diff: {e}\n", .{md});
    if (md > 1e-3) return error.Mismatch;

    try cacheFixture(stream);
    try batchFixture(stream);
    try dsparkFixture(stream);
    try qnormFixture(stream, &m);
    std.debug.print("parity OK\n", .{});
}

/// The cache path against the reference's own cached run: two prompt chunks then two one-token steps,
/// each step's last-row logits compared with `oracle/tiny_cache_out/steps.bin`.
fn cacheFixture(stream: c.mlx_stream) !void {
    dsa.sparse_prefill_min_ctx = 0;
    var dirbuf: [512]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, "{s}/tiny_cache_out", .{oracleDir()});
    var pbuf: [256]u8 = undefined;
    const cfg_text = readFile(try std.fmt.bufPrint(&pbuf, "{s}/config.json", .{dir})) catch return;
    defer gpa.free(cfg_text);
    var parsed: abi.Parsed = .{};
    const memdir: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_text }} };
    const v = config_mod.parse(&memdir.packDir(), abi.Str.of(cfg_text), .{}, null, true, &parsed);
    if (!v.isOk()) {
        std.debug.print("cache fixture refused: {s}\n", .{v.why.slice()});
        return error.ParseRefused;
    }
    defer config_mod.freeParsed(&parsed);

    const wbytes = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/weights.safetensors", .{dir}));
    defer gpa.free(wbytes);
    const hlen = std.mem.readInt(u64, wbytes[0..8], .little);
    const hjson = try std.json.parseFromSlice(std.json.Value, gpa, wbytes[8 .. 8 + hlen], .{});
    defer hjson.deinit();
    const store: Store = .{ .data = wbytes[8 + hlen ..], .header = hjson.value.object };
    var m = try model_mod.load(config_mod.of(&parsed).*, MapSrc{ .st = &store }, stream);

    var st = try state.State.init(@intCast(m.layers.len));
    defer st.deinit();

    const prompt = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/prompt.bin", .{dir}));
    defer gpa.free(prompt);
    const dec = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/decode.bin", .{dir}));
    defer gpa.free(dec);
    const steps = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/steps.bin", .{dir}));
    defer gpa.free(steps);

    const total: c_int = @intCast(prompt.len / 4);
    const nsteps: c_int = @intCast(steps.len / 4 / 64);
    const ids = c.mlx_array_new_data(prompt.ptr, &[_]c_int{ 1, total }, 2, c.MLX_INT32);
    const decode_ids = c.mlx_array_new_data(dec.ptr, &[_]c_int{ 1, @intCast(dec.len / 4) }, 2, c.MLX_INT32);
    var step: c_int = 0;
    while (step < nsteps) : (step += 1) {
        var g = ops.Graph.init(stream);
        defer g.deinit();
        // Steps 0 and 1 are the prompt chunks (4 then 6 rows at 0 and 4, the second past window + top-k
        // so it takes the sparse block path); the rest are single tokens.
        const start: c_int = if (step == 0) 0 else if (step == 1) 4 else total + (step - 2);
        const n: c_int = if (step == 0) 4 else if (step == 1) 6 else 1;
        const src = if (step < 2) ids else decode_ids;
        const src_col: c_int = if (step < 2) start else step - 2;
        const input = try g.slice(src, &.{ 0, src_col }, &.{ 1, src_col + n }, &.{ 1, 1 });
        const logits = try m.run(&g, input, start, null, &st, true, null, null);
        st.pos = @intCast(start + n);
        st.valid = true;
        const ls = ops.shape(logits);
        const last = try g.slice(logits, &.{ 0, ls[1] - 1, 0 }, &.{ 1, ls[1], ls[2] }, &.{ 1, 1, 1 });
        const want = c.mlx_array_new_data(steps.ptr + @as(usize, @intCast(step)) * 64 * 4, &[_]c_int{ 1, 1, 64 }, 3, c.MLX_FLOAT32);
        const md = try maxDiff(&g, last, want);
        std.debug.print("cache step {d} (pos {d}, rows {d}) max abs diff: {e}\n", .{ step, start, n, md });
        if (md > 1e-3) return error.CacheMismatch;
        st.evalAll(&.{last});
    }
    _ = c.mlx_array_free(ids);
    _ = c.mlx_array_free(decode_ids);
}


/// The batched trunk against serial steps: two slots at different positions, each state advancing
/// exactly as a solo run's would, and each row's logits equal to its solo logits.
fn batchFixture(stream: c.mlx_stream) !void {
    var dirbuf: [512]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, "{s}/tiny_cache_out", .{oracleDir()});
    var pbuf: [256]u8 = undefined;
    const cfg_text = readFile(try std.fmt.bufPrint(&pbuf, "{s}/config.json", .{dir})) catch return;
    defer gpa.free(cfg_text);
    var parsed: abi.Parsed = .{};
    const memdir: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_text }} };
    const v = config_mod.parse(&memdir.packDir(), abi.Str.of(cfg_text), .{}, null, true, &parsed);
    if (!v.isOk()) {
        std.debug.print("batch fixture refused: {s}\n", .{v.why.slice()});
        return error.ParseRefused;
    }
    defer config_mod.freeParsed(&parsed);

    const wbytes = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/weights.safetensors", .{dir}));
    defer gpa.free(wbytes);
    const hlen = std.mem.readInt(u64, wbytes[0..8], .little);
    const hjson = try std.json.parseFromSlice(std.json.Value, gpa, wbytes[8 .. 8 + hlen], .{});
    defer hjson.deinit();
    const store: Store = .{ .data = wbytes[8 + hlen ..], .header = hjson.value.object };
    var m = try model_mod.load(config_mod.of(&parsed).*, MapSrc{ .st = &store }, stream);

    const prompt = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/prompt.bin", .{dir}));
    defer gpa.free(prompt);
    const total: c_int = @intCast(prompt.len / 4);
    const ids = c.mlx_array_new_data(prompt.ptr, &[_]c_int{ 1, total }, 2, c.MLX_INT32);
    defer _ = c.mlx_array_free(ids);

    // Two pairs of states warmed identically: one pair for the solo steps, one for the batched
    // trunk. Slot 1 holds the first 4 rows, slot 2 the whole prompt.
    const Pair = [2]state.State;
    var solo = Pair{ try state.State.init(@intCast(m.layers.len)), try state.State.init(@intCast(m.layers.len)) };
    defer for (&solo) |*st| st.deinit();
    var bat = Pair{ try state.State.init(@intCast(m.layers.len)), try state.State.init(@intCast(m.layers.len)) };
    defer for (&bat) |*st| st.deinit();
    for (&[_]*Pair{ &solo, &bat }) |pair| {
        var g = ops.Graph.init(stream);
        defer g.deinit();
        const p4 = try g.slice(ids, &.{ 0, 0 }, &.{ 1, 4 }, &.{ 1, 1 });
        _ = try m.run(&g, p4, 0, null, &pair[0], true, null, null);
        pair[0].pos = 4;
        pair[0].valid = true;
        _ = try m.run(&g, ids, 0, null, &pair[1], true, null, null);
        pair[1].pos = @intCast(total);
        pair[1].valid = true;
        pair[0].evalAll(&.{});
        pair[1].evalAll(&.{});
    }

    // Ticks: both slots decode their next token, solo for the reference and batched together.
    var t1: u32 = 5;
    var t2: u32 = 7;
    var tick: usize = 0;
    while (tick < 2) : (tick += 1) {
        const pos1: c_int = @intCast(solo[0].pos);
        const pos2: c_int = @intCast(solo[1].pos);
        var ref1: c.mlx_array = state.empty;
        var ref2: c.mlx_array = state.empty;
        {
            var g = ops.Graph.init(stream);
            defer g.deinit();
            const a1 = try g.fromU32(&.{t1}, &.{ 1, 1 });
            ref1 = keep(try m.run(&g, a1, pos1, null, &solo[0], true, null, null));
            const a2 = try g.fromU32(&.{t2}, &.{ 1, 1 });
            ref2 = keep(try m.run(&g, a2, pos2, null, &solo[1], true, null, null));
            solo[0].pos = @intCast(pos1 + 1);
            solo[1].pos = @intCast(pos2 + 1);
            // One eval for both states and both reference logits.
            var list: std.ArrayList(c.mlx_array) = .empty;
            defer list.deinit(gpa);
            solo[0].collectArrays(&list);
            solo[1].collectArrays(&list);
            list.append(gpa, ref1) catch {};
            list.append(gpa, ref2) catch {};
            ops.Graph.forceAll(list.items);
        }
        defer {
            _ = c.mlx_array_free(ref1);
            _ = c.mlx_array_free(ref2);
        }
        {
            var g = ops.Graph.init(stream);
            defer g.deinit();
            const both = try g.fromU32(&.{ t1, t2 }, &.{ 2, 1 });
            var sts = [_]?*state.State{ &bat[0], &bat[1] };
            const offs = [_]u32{ @intCast(pos1), @intCast(pos2) };
            const logits = try m.runBatch(&g, both, .{ .rows = 1, .offsets = &offs, .states = &sts }, true, null, null);
            const row0 = try g.slice(logits, &.{ 0, 0, 0 }, &.{ 1, 1, 64 }, &.{ 1, 1, 1 });
            const row1 = try g.slice(logits, &.{ 0, 1, 0 }, &.{ 1, 2, 64 }, &.{ 1, 1, 1 });
            const d1 = try maxDiff(&g, row0, ref1);
            const d2 = try maxDiff(&g, row1, ref2);
            std.debug.print("batch tick {d} slot logits max abs diff: {e} {e}\n", .{ tick, d1, d2 });
            if (d1 > 1e-5 or d2 > 1e-5) return error.BatchMismatch;
            bat[0].pos = @intCast(pos1 + 1);
            bat[1].pos = @intCast(pos2 + 1);
            bat[0].evalAll(&.{});
            bat[1].evalAll(&.{});
        }
        t1 = (t1 * 7 + 3) % 64;
        t2 = (t2 * 5 + 1) % 64;
    }
    // A verify-shaped block: two rows per slot, each slot under its own causal mask at its own
    // offset, compared row for row with serial runs of the same rows.
    {
        const pos1: c_int = @intCast(solo[0].pos);
        const pos2: c_int = @intCast(solo[1].pos);
        const rows: c_int = 2;
        const toks = [_]u32{ 11, 12, 13, 14 }; // slot-major [2, 2]
        var refs: [2]c.mlx_array = undefined;
        {
            var g = ops.Graph.init(stream);
            defer g.deinit();
            const a1 = try g.fromU32(toks[0..2], &.{ 1, 2 });
            refs[0] = keep(try m.run(&g, a1, pos1, null, &solo[0], true, null, null));
            const a2 = try g.fromU32(toks[2..4], &.{ 1, 2 });
            refs[1] = keep(try m.run(&g, a2, pos2, null, &solo[1], true, null, null));
            solo[0].pos = @intCast(pos1 + rows);
            solo[1].pos = @intCast(pos2 + rows);
            var list: std.ArrayList(c.mlx_array) = .empty;
            defer list.deinit(gpa);
            solo[0].collectArrays(&list);
            solo[1].collectArrays(&list);
            list.append(gpa, refs[0]) catch {};
            list.append(gpa, refs[1]) catch {};
            ops.Graph.forceAll(list.items);
        }
        defer for (refs) |a| {
            _ = c.mlx_array_free(a);
        };
        {
            var g = ops.Graph.init(stream);
            defer g.deinit();
            const both = try g.fromU32(&toks, &.{ 2, 2 });
            var sts = [_]?*state.State{ &bat[0], &bat[1] };
            const offs = [_]u32{ @intCast(pos1), @intCast(pos2) };
            const logits = try m.runBatch(&g, both, .{ .rows = rows, .offsets = &offs, .states = &sts }, true, null, null);
            const row0 = try g.slice(logits, &.{ 0, 0, 0 }, &.{ 1, 2, 64 }, &.{ 1, 1, 1 });
            const row1 = try g.slice(logits, &.{ 0, 2, 0 }, &.{ 1, 4, 64 }, &.{ 1, 1, 1 });
            const d1 = try maxDiff(&g, row0, refs[0]);
            const d2 = try maxDiff(&g, row1, refs[1]);
            std.debug.print("batch verify block max abs diff: {e} {e}\n", .{ d1, d2 });
            if (d1 > 1e-5 or d2 > 1e-5) return error.BatchMismatch;
            bat[0].pos = @intCast(pos1 + rows);
            bat[1].pos = @intCast(pos2 + rows);
            bat[0].evalAll(&.{});
            bat[1].evalAll(&.{});
        }
    }
}

/// The DSpark draft head against the toy oracle: taps, context keys, block logits and the Markov-
/// chained slot logits.
fn dsparkFixture(stream: c.mlx_stream) !void {
    var dirbuf: [512]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, "{s}/tiny_dspark_out", .{oracleDir()});
    var pbuf: [256]u8 = undefined;
    const cfg_text = readFile(try std.fmt.bufPrint(&pbuf, "{s}/config.json", .{dir})) catch return;
    defer gpa.free(cfg_text);
    var parsed: abi.Parsed = .{};
    const memdir: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_text }} };
    const v = config_mod.parse(&memdir.packDir(), abi.Str.of(cfg_text), .{}, null, true, &parsed);
    if (!v.isOk()) {
        std.debug.print("dspark fixture refused: {s}\n", .{v.why.slice()});
        return error.ParseRefused;
    }
    defer config_mod.freeParsed(&parsed);

    const wbytes = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/weights.safetensors", .{dir}));
    defer gpa.free(wbytes);
    const hlen = std.mem.readInt(u64, wbytes[0..8], .little);
    const hjson = try std.json.parseFromSlice(std.json.Value, gpa, wbytes[8 .. 8 + hlen], .{});
    defer hjson.deinit();
    const store: Store = .{ .data = wbytes[8 + hlen ..], .header = hjson.value.object };
    var m = try model_mod.load(config_mod.of(&parsed).*, MapSrc{ .st = &store }, stream);

    var g = ops.Graph.init(stream);
    defer g.deinit();
    const prompt = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/prompt.bin", .{dir}));
    defer gpa.free(prompt);
    const ids = c.mlx_array_new_data(prompt.ptr, &[_]c_int{ 1, @intCast(prompt.len / 4) }, 2, c.MLX_INT32);
    defer _ = c.mlx_array_free(ids);

    var taps: c.mlx_array = state.empty;
    _ = try m.run(&g, ids, 0, null, null, true, null, &taps);
    const want_taps = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/taps.bin", .{dir}));
    defer gpa.free(want_taps);
    const wt = c.mlx_array_new_data(want_taps.ptr, &[_]c_int{ 1, 6, 64 }, 3, c.MLX_FLOAT32);
    std.debug.print("dspark taps max abs diff: {e}\n", .{try maxDiff(&g, taps, wt)});
    const tl = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/trunk_logits.bin", .{dir}));
    defer gpa.free(tl);
    const wtl = c.mlx_array_new_data(tl.ptr, &[_]c_int{ 1, 6, 64 }, 3, c.MLX_FLOAT32);
    std.debug.print("dspark trunk logits max abs diff: {e}\n", .{try maxDiff(&g, try m.forward(&g, ids, 0), wtl)});
    const tlnc = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/trunk_logits_nc.bin", .{dir}));
    defer gpa.free(tlnc);
    const wtlnc = c.mlx_array_new_data(tlnc.ptr, &[_]c_int{ 1, 6, 64 }, 3, c.MLX_FLOAT32);
    std.debug.print("dspark trunk logits (no cache) max abs diff: {e}\n", .{try maxDiff(&g, try m.forward(&g, ids, 0), wtlnc)});
    const tapsnc = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/taps_nc.bin", .{dir}));
    defer gpa.free(tapsnc);
    const wtnc = c.mlx_array_new_data(tapsnc.ptr, &[_]c_int{ 1, 6, 64 }, 3, c.MLX_FLOAT32);
    var taps2: c.mlx_array = state.empty;
    _ = try m.run(&g, ids, 0, null, null, true, null, &taps2);
    std.debug.print("dspark taps (no cache) max abs diff: {e}\n", .{try maxDiff(&g, taps2, wtnc)});
    const h0b = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/h0.bin", .{dir}));
    defer gpa.free(h0b);
    const wh0 = c.mlx_array_new_data(h0b.ptr, &[_]c_int{ 1, 6, 2, 32 }, 4, c.MLX_FLOAT32);
    const our_h0 = try m.run(&g, ids, 0, 0, null, true, null, null);
    std.debug.print("raw layer0 max abs diff: {e}\n", .{try maxDiff(&g, our_h0, wh0)});
    try dumpF32(our_h0, "/private/tmp/our_h0.bin");
    for (0..2) |li| {
        const hl = try m.run(&g, ids, 0, @intCast(li), null, true, null, null);
        const mean = try g.meanAxis(hl, 2, false);
        const want_slice = try g.slice(wt, &.{ 0, 0, @intCast(li * 32) }, &.{ 1, 6, @intCast(li * 32 + 32) }, &.{ 1, 1, 1 });
        std.debug.print("tap layer {d} max abs diff: {e}\n", .{ li, try maxDiff(&g, mean, want_slice) });
    }

    if (m.dspark == null) {
        std.debug.print("dspark: not loaded (trunk compared only)\n", .{});
        return;
    }
    const d = &m.dspark.?;
    var ctx = try d.initContext(gpa);
    defer ctx.deinit();
    try d.observe(&g, &ctx, taps, 0, null);
    for (ctx.keys, 0..) |k, si| {
        const want = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/ctx{d}.bin", .{ dir, si }));
        defer gpa.free(want);
        const ks = ops.shape(k);
        var dims: [4]c_int = .{ 1, 1, ks[2], ks[3] };
        const w = c.mlx_array_new_data(want.ptr, &dims, 4, c.MLX_FLOAT32);
        std.debug.print("dspark context {d} max abs diff: {e}\n", .{ si, try maxDiff(&g, k, w) });
    }

    const next: u32 = 25;
    const block = try d.block(&g, &ctx, next, m.embed, m.lm_head_t16); // [3, vocab]
    const want_block = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/block_logits.bin", .{dir}));
    defer gpa.free(want_block);
    const wb = c.mlx_array_new_data(want_block.ptr, &[_]c_int{ 3, 64 }, 2, c.MLX_FLOAT32);
    std.debug.print("dspark block logits max abs diff: {e}\n", .{try maxDiff(&g, block, wb)});

    // Markov chain: each slot's bias comes from the token picked at the previous one.
    const want_slots = try readFile(try std.fmt.bufPrint(&pbuf, "{s}/slot_logits.bin", .{dir}));
    defer gpa.free(want_slots);
    const num = 64;
    var slots: [3]c.mlx_array = undefined;
    var tok: u32 = next;
    for (0..3) |i| {
        const row = try g.slice(block, &.{ @intCast(i), 0 }, &.{ @intCast(i + 1), num }, &.{ 1, 1 });
        const z = try d.markov(&g, try g.fromU32(&.{tok}, &.{1}), row);
        slots[i] = z;
        var arr = z;
        const vec = c.mlx_vector_array_new_data(&arr, 1);
        _ = c.mlx_eval(vec);
        _ = c.mlx_vector_array_free(vec);
        const data = c.mlx_array_data_float32(z);
        var best: f32 = data[0];
        var bi: u32 = 0;
        for (0..num) |j| {
            if (data[j] > best) {
                best = data[j];
                bi = @intCast(j);
            }
        }
        tok = bi;
    }
    const joined = try g.concatenateAxis(&.{ slots[0], slots[1], slots[2] }, 0);
    const ws = c.mlx_array_new_data(want_slots.ptr, &[_]c_int{ 3, 64 }, 2, c.MLX_FLOAT32);
    std.debug.print("dspark slot logits max abs diff: {e}\n", .{try maxDiff(&g, joined, ws)});
}

/// The HCA latent must feed the RMSNorm-ed q latent to `wq_b` (the reference's order). The oracle
/// fixtures carry an all-ones `q_norm`, which cannot tell the two orders apart (the post-`wq_b`
/// RMSNorm absorbs the scalar), so this check installs a varying `q_norm` and compares directly.
fn qnormFixture(stream: c.mlx_stream, m: *model_mod.Model) !void {
    var g = ops.Graph.init(stream);
    defer g.deinit();
    if (m.layers[0].attention != .hca) return error.NoHca;
    const hca: *attn.Hca = &m.layers[0].attention.hca;
    const ql: c_int = @intCast(ops.shape(hca.q_norm)[0]);
    const idx = try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(ql)), 1.0, c.MLX_FLOAT32 });
    const w = try g.add(try g.mul(idx, try g.scalar(0.01)), try g.scalar(0.5));
    hca.q_norm = w;
    const ids = try g.fromU32(&.{ 3, 17 }, &.{ 1, 2 });
    const x = try g.takeAxis(m.embed, ids, 0);
    const lat = try hca.latent(&g, x);
    const qr = try g.fastRmsNorm(try hca.wq_a.call(&g, x), w, hca.eps);
    const want_q = try hca.wq_b.call(&g, qr);
    const d = try maxDiff(&g, lat.q, want_q);
    std.debug.print("qnorm latent max abs diff: {e}\n", .{d});
    if (d > 1e-5) return error.QnormMismatch;
}
