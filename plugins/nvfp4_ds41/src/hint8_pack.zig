//! The converter's HINT8 mode: a converted DeepSeek-V4.1 pack (scripts/dsv41_nvfp4_pack.py's, e.g. 1214-MX) made into
//! a pack that stores `NVFP4_DS41_PF_INT8=5`'s HINT8-RF trunk (src/hint8_marker.zig). The stored bytes are the ones
//! level 5 makes at load: the source pack is loaded at level 5 (`pf_int8.trunkLoad` -> `hint8Of`, the one convert)
//! and its table written as the side shard.
//!
//!     zig build gpu-test-build -Dmlx-lib=<the server's MLX dir> -Dgpu-filter="dsv41 hint8 pack: write"
//!     DSV41_HINT8_PACK=<source pack dir> DSV41_HINT8_PACK_OUT=<new pack dir> zig-out/bin/gpu-test
//!
//! The new pack: every entry of the source but config.json cloned (APFS clonefile: no data is copied, so the pack
//! costs the side shard alone, about 2.57 GB for the 1214 release), `hint8/trunk.safetensors`, then config.json with
//! the marker added as its last member (the pack is whole only once config.json is written). A source that already
//! stores the trunk, an existing output, or a load whose level-5 plan builds nothing is refused by name.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const env = @import("env.zig");
const dsv41 = @import("ds41/deepseek_v41.zig");
const pfint8 = @import("ds41/prompt/pf_int8.zig");
const marker = @import("hint8_marker.zig");
const lev = @import("ds41/levers.zig");
const kld = @import("kld_test.zig");

const A = mlx.mlx_array;

/// macOS's clonefile(2): a copy-on-write clone of a file or a whole directory tree (APFS).
extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: u32) c_int;

pub const Error = error{ Hint8PackNotLevel5, Hint8PackExists, Hint8PackSourceStores, Hint8PackClone, Hint8PackSave };

/// Model `m`'s level-5 table as the side shard under `out_dir` (`hint8/trunk.safetensors`, with the marker's facts as
/// its metadata); `out_dir` exists. The model's plan must be level 5's and built.
pub fn writeShard(gpa: std.mem.Allocator, io: std.Io, m: *const dsv41.Dsv41Model, out_dir: []const u8) !void {
    return writeShardPlanted(gpa, io, m, out_dir, .{});
}

/// A test's planted shard (src/hint8_pack_test.zig): other metadata, a tensor dropped or added, or the first weight's
/// codes zeroed. `.{}` is the true shard.
pub const Plant = struct {
    format: [*:0]const u8 = marker.format,
    sites: [*:0]const u8 = marker.sites_joined,
    /// The metadata's layer count (null: the plan's).
    layers: ?usize = null,
    convert: [*:0]const u8 = marker.convert,
    /// Leave out the `drop`-th stored weight's codes.
    drop: ?usize = null,
    /// Add a tensor no weight takes.
    extra: bool = false,
    /// Store the first weight's codes as zeros (the right shape, not this build's bytes).
    zero_first: bool = false,
};

pub fn writeShardPlanted(gpa: std.mem.Allocator, io: std.Io, m: *const dsv41.Dsv41Model, out_dir: []const u8, p: Plant) !void {
    const t = &m.trunk8;
    if (!t.plan.hint8() or !t.plan.on() or t.count() == 0) {
        std.debug.print("[dsv41-hint8-pack] REFUSED: the load's level-5 plan built nothing ({s})\n", .{t.plan.inert orelse "the plan is not level 5's"});
        return error.Hint8PackNotLevel5;
    }
    var d = try std.Io.Dir.openDirAbsolute(io, out_dir, .{});
    defer d.close(io);
    try d.createDirPath(io, std.fs.path.dirname(marker.file).?);
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    var kb: [96]u8 = undefined;
    var n: usize = 0;
    for (t.w, 0..) |w, i| if (w) |x| {
        defer n += 1;
        const h = x.hint8;
        const li = i / pfint8.N_SLOTS;
        const si = i % pfint8.N_SLOTS;
        var q = h.q;
        if (p.zero_first and n == 0) {
            const sh = mlx.getShape(h.q);
            try mlx.check(mlx.mlx_zeros(&zeros, sh.ptr, sh.len, .int8, mlx.gpuStream()));
            q = zeros;
        }
        if (p.drop == null or p.drop.? != n) try mlx.check(mlx.mlx_map_string_to_array_insert(map, (try marker.key(&kb, li, si, "weight")).ptr, q));
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, (try marker.key(&kb, li, si, "scales")).ptr, h.s));
        if (p.extra and n == 0) try mlx.check(mlx.mlx_map_string_to_array_insert(map, (try marker.key(&kb, li + t.plan.layers, si, "scales")).ptr, h.s));
    };
    var lb: [16:0]u8 = undefined;
    const layers = try std.fmt.bufPrintSentinel(&lb, "{d}", .{p.layers orelse t.plan.layers}, 0);
    try mlx.check(mlx.mlx_map_string_to_string_insert(meta, "format", p.format));
    try mlx.check(mlx.mlx_map_string_to_string_insert(meta, "sites", p.sites));
    try mlx.check(mlx.mlx_map_string_to_string_insert(meta, "layers", layers.ptr));
    try mlx.check(mlx.mlx_map_string_to_string_insert(meta, "convert", p.convert));
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/" ++ marker.file, .{out_dir}, 0);
    defer gpa.free(path);
    if (mlx.mlx_save_safetensors(path, map, meta) != 0) return error.Hint8PackSave;
}

/// The new pack `out` from the source pack `src` and model `m` (`src` loaded at level 5): every entry of `src` but
/// config.json cloned, the side shard, then config.json with the marker.
pub fn writePack(gpa: std.mem.Allocator, io: std.Io, src: []const u8, out: []const u8, m: *const dsv41.Dsv41Model) !void {
    var sd = try std.Io.Dir.openDirAbsolute(io, src, .{ .iterate = true });
    defer sd.close(io);
    const cfg_text = try sd.readFileAlloc(io, "config.json", gpa, .limited(4 << 20));
    defer gpa.free(cfg_text);
    if ((try marker.of(cfg_text)) != null) {
        std.debug.print("[dsv41-hint8-pack] REFUSED: {s} already stores the HINT8 trunk\n", .{src});
        return error.Hint8PackSourceStores;
    }
    if (std.Io.Dir.accessAbsolute(io, out, .{})) |_| {
        std.debug.print("[dsv41-hint8-pack] REFUSED: {s} exists\n", .{out});
        return error.Hint8PackExists;
    } else |_| {}
    try std.Io.Dir.cwd().createDirPath(io, out);
    var it = sd.iterate();
    var cloned: usize = 0;
    while (try it.next(io)) |e| {
        if (std.mem.eql(u8, e.name, "config.json")) continue;
        const a = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ src, e.name }, 0);
        defer gpa.free(a);
        const b = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ out, e.name }, 0);
        defer gpa.free(b);
        if (clonefile(a, b, 0) != 0) {
            std.debug.print("[dsv41-hint8-pack] REFUSED: clonefile {s} -> {s} failed (the output must be on the source's APFS volume)\n", .{ a, b });
            return error.Hint8PackClone;
        }
        cloned += 1;
    }
    try writeShard(gpa, io, m, out);
    const marked = try marker.withMarker(gpa, cfg_text, @intCast(m.trunk8.plan.layers));
    defer gpa.free(marked);
    var od = try std.Io.Dir.openDirAbsolute(io, out, .{});
    defer od.close(io);
    try od.writeFile(io, .{ .sub_path = "config.json", .data = marked });
    std.debug.print("[dsv41-hint8-pack] {s}: {d} entries of {s} cloned, " ++ marker.file ++ " ({d} " ++ marker.format ++ " weights over {d} wide layers, {d} bytes), config.json marked\n", .{ out, cloned, src, m.trunk8.count(), m.trunk8.plan.layers, m.trunk8.bytes() });
}

fn getenv(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

test "dsv41 hint8 pack: write a converted pack's level-5 HINT8-RF trunk as a new pack beside it (DSV41_HINT8_PACK, DSV41_HINT8_PACK_OUT)" {
    const src = getenv("DSV41_HINT8_PACK") orelse return error.SkipZigTest;
    const out = getenv("DSV41_HINT8_PACK_OUT") orelse return error.Hint8PackNoOut;
    if (!device.naxAvailable()) return error.Hint8PackNeedsNax;
    const gpa = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    // The bytes level 5 makes at load: the source loaded at level 5, as the served load does (`init` with its pack).
    const lv = env.override(.NVFP4_DS41_PF_INT8, "5");
    defer lv.restore();
    const cfg = try dsv41.testConfig(io, src);
    var w = try dsv41.loadPack(io, gpa, src, false);
    defer w.deinit();
    const m = try dsv41.init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = src });
    defer m.deinit();
    try writePack(gpa, io, src, out, m);
}

/// One load's proof figures: the sha256 of each table weight's codes and scales (as f32), and of the window's logits.
const Proof = struct { level: u32, weights: usize, table: [32]u8, logits: [32]u8 };

fn sha(h: *std.crypto.hash.sha2.Sha256, a: A) !void {
    const v = try dsv41.hostF32(a);
    defer std.testing.allocator.free(v);
    h.update(std.mem.sliceAsBytes(v));
}

/// Pack `dir` loaded as the served load reads it (its marker applied as the plugin's parse does), its first-window
/// logits and its table's digests.
fn proofOf(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ids: []const u32) !Proof {
    var cfg = try dsv41.testConfig(io, dir);
    const cpath = try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir});
    defer gpa.free(cpath);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, cpath, gpa, .limited(4 << 20));
    defer gpa.free(text);
    marker.applyTo(&cfg, try marker.of(text));
    var w = try dsv41.loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try dsv41.init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir });
    defer m.deinit();
    var p: Proof = .{ .level = m.trunk8.plan.level, .weights = m.trunk8.count(), .table = undefined, .logits = undefined };
    var ht = std.crypto.hash.sha2.Sha256.init(.{});
    for (m.trunk8.w) |x| if (x) |y| if (y == .hint8) {
        try sha(&ht, y.hint8.q);
        try sha(&ht, y.hint8.s);
    };
    ht.final(&p.table);
    try dsv41.reset(m, gpa);
    const out = try dsv41.extendAllResumable(m, gpa, ids);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    var hl = std.crypto.hash.sha2.Sha256.init(.{});
    try sha(&hl, out);
    hl.final(&p.logits);
    _ = mlx.mlx_clear_cache();
    return p;
}

test "dsv41 hint8 pack: on a real pack, the written pack's stored trunk serves level 5 with no environment and the source's converted trunk's logits bit for bit (DSV41_HINT8_PROOF)" {
    // DSV41_HINT8_PROOF = the source pack, DSV41_HINT8_PROOF_PACK = the pack written from it, DSV41_KLD_WINDOWS = a
    // windows file (its first window).
    const src = getenv("DSV41_HINT8_PROOF") orelse return error.SkipZigTest;
    const hp = getenv("DSV41_HINT8_PROOF_PACK") orelse return error.Hint8ProofNoPack;
    const wpath = getenv("DSV41_KLD_WINDOWS") orelse return error.Hint8ProofNoWindows;
    if (!device.naxAvailable()) return error.Hint8PackNeedsNax;
    const gpa = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, wpath, gpa, .limited(256 << 20));
    defer gpa.free(raw);
    var wins = try kld.readWindows(gpa, raw);
    defer wins.deinit(gpa);
    const ids = wins.ids[0];
    // The source at level 5 by its variable (converted at load), then the written pack with no level, precision or
    // prefill stack switch set (level 5 by its marker, read as stored).
    const conv = blk: {
        const lv = env.override(.NVFP4_DS41_PF_INT8, "5");
        defer lv.restore();
        break :blk try proofOf(gpa, io, src, ids);
    };
    const pf = env.override(.NVFP4_DS41_PF_INT8, null);
    defer pf.restore();
    const pr = env.override(.NVFP4_DS41_PRECISION, null);
    defer pr.restore();
    const sp = env.override(.NVFP4_DS41_STACK_PREFILL, null);
    defer sp.restore();
    lev.refresh();
    defer lev.refresh();
    const stored = try proofOf(gpa, io, hp, ids);
    const h = [4][64]u8{ std.fmt.bytesToHex(conv.table, .lower), std.fmt.bytesToHex(conv.logits, .lower), std.fmt.bytesToHex(stored.table, .lower), std.fmt.bytesToHex(stored.logits, .lower) };
    std.debug.print("[dsv41-hint8-proof] window 0 ({d} ids): converted level {d}, {d} weights, table {s}, logits {s}; stored level {d}, {d} weights, table {s}, logits {s}; table {s}, logits {s}\n", .{ ids.len, conv.level, conv.weights, h[0][0..16], h[1][0..16], stored.level, stored.weights, h[2][0..16], h[3][0..16], if (std.mem.eql(u8, &conv.table, &stored.table)) "SAME" else "DIFFER", if (std.mem.eql(u8, &conv.logits, &stored.logits)) "SAME" else "DIFFER" });
    try std.testing.expectEqual(pfint8.HINT8_LEVEL, conv.level);
    try std.testing.expectEqual(pfint8.HINT8_LEVEL, stored.level);
    try std.testing.expectEqual(conv.weights, stored.weights);
    try std.testing.expectEqualSlices(u8, &conv.table, &stored.table);
    try std.testing.expectEqualSlices(u8, &conv.logits, &stored.logits);
}
