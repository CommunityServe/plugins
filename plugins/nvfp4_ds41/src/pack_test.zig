//! The converter (scripts/dsv41_nvfp4_pack.py) against the runner's Engram reader: a tiny checkpoint in DeepSeek's own
//! layout (deepseek-ai/DeepSeek-V4.1-Flash-1214: an F8_E4M3 table beside an F8_E8M0 scale per 32, in one shard with
//! its fp8 `wkv`), converted by the script as a user runs it, opens through the reader's oMLX arm as mxfp8 rows read in place
//! and billed in their shard. Below, the converter's table modes and older packs through the plugin's claim, its served parse
//! and the reader. The base mode needs only python3's stdlib, the table modes numpy (python3 is the first on PATH); all
//! of it runs MLX-free.

const std = @import("std");
const build_options = @import("build_options");
const engram = @import("ds41/engram.zig");
const fuse = @import("ds41/fuse.zig");
const hint4xl = @import("engram_hint4xl.zig");
const abi = @import("mlx_serve").abi.plugin;
const plugin_config = @import("../config.zig");
const engram_tables = @import("engram_tables.zig");
const hint8_marker = @import("hint8_marker.zig");

const shard = "model-00001-of-00001.safetensors";
const rows = 4;
const dim = 64;

/// The source shard: the table's codes, its scales, then `layers.1.engram.wkv` (fp8 [32, 64] and its 32x32 grid).
const header = blk: {
    const raw = "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,64],\"data_offsets\":[0,256]}," ++
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[4,2],\"data_offsets\":[256,264]}," ++
        "\"layers.1.engram.wkv.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[32,64],\"data_offsets\":[264,2312]}," ++
        "\"layers.1.engram.wkv.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[1,2],\"data_offsets\":[2312,2314]}}";
    const pad: [(8 - raw.len % 8) % 8]u8 = @splat(' ');
    break :blk raw ++ &pad;
};
const data_len = 2314;

fn sourceBytes() [8 + header.len + data_len]u8 {
    var b: [8 + header.len + data_len]u8 = undefined;
    std.mem.writeInt(u64, b[0..8], header.len, .little);
    @memcpy(b[8..][0..header.len], header);
    const d = b[8 + header.len ..];
    for (d, 0..) |*x, i| x.* = @truncate(i *% 37 +% 11);
    for (0..rows * dim / 32) |i| d[rows * dim + i] = @intCast(120 + i); // e8m0: 2^-7 .. 2^0
    return b;
}

const config =
    "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"quant_method\":\"fp8\",\"activation_scheme\":\"dynamic\"," ++
    "\"weight_block_size\":[32,32],\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"}," ++
    "\"text_config\":{\"engram_layer_ids\":[1],\"engram_num_embeddings\":[4],\"engram_head_dim\":64}}";
const index = "{\"metadata\":{},\"weight_map\":{\"layers.1.engram.embed.weight\":\"" ++ shard ++ "\",\"layers.1.engram.embed.scale\":\"" ++
    shard ++ "\",\"layers.1.engram.wkv.weight\":\"" ++ shard ++ "\",\"layers.1.engram.wkv.scale\":\"" ++ shard ++ "\"}}";

/// The fixture checkpoint in `td`/src, converted by the script as a user runs it into `td`/dst; returns dst's path.
fn convertFixture(td: *std.testing.TmpDir, src_bytes: []const u8) ![]u8 {
    const t = std.testing;
    const io = t.io;
    try td.dir.createDirPath(io, "src");
    try td.dir.writeFile(io, .{ .sub_path = "src/" ++ shard, .data = src_bytes });
    try td.dir.writeFile(io, .{ .sub_path = "src/config.json", .data = config });
    try td.dir.writeFile(io, .{ .sub_path = "src/model.safetensors.index.json", .data = index });
    var buf: [1024]u8 = undefined;
    const root = buf[0..try td.dir.realPath(io, &buf)];
    const src = try std.fs.path.join(t.allocator, &.{ root, "src" });
    defer t.allocator.free(src);
    const dst = try std.fs.path.join(t.allocator, &.{ root, "dst" });
    errdefer t.allocator.free(dst);
    const r = try std.process.run(t.allocator, io, .{ .argv = &.{ "python3", "-I", build_options.pack_script, src, dst } });
    defer t.allocator.free(r.stdout);
    defer t.allocator.free(r.stderr);
    if (!r.term.success()) {
        std.debug.print("converter failed:\n{s}{s}\n", .{ r.stdout, r.stderr });
        return error.ConverterFailed;
    }
    return dst;
}

test "nvfp4_ds41 pack: DeepSeek's own fp8 Engram table, converted, opens through the reader's oMLX arm as mxfp8 rows billed in their shard" {
    const t = std.testing;
    var td = t.tmpDir(.{});
    defer td.cleanup();
    const src_bytes = sourceBytes();
    const dst = try convertFixture(&td, &src_bytes);
    defer t.allocator.free(dst);

    var tbl = try engram.Table.open(t.allocator, dst, 0, 1, rows, dim);
    defer tbl.close();
    try t.expect(tbl.mode == .mxfp8);
    // The preflight bills the shard the index names, so the table's bytes come back out of the resident bill.
    try t.expect(tbl.in_shards);
    try t.expectEqual(@as(u64, rows * dim + rows * dim / 32), tbl.shardBytes());
    // Every row's codes and scales sit where the table reads them: the source's bytes.
    const out = try td.dir.readFileAlloc(t.io, "dst/" ++ shard, t.allocator, .limited(1 << 20));
    defer t.allocator.free(out);
    const d = src_bytes[8 + header.len ..];
    for (0..rows) |row| {
        const ru: u64 = row;
        const w: usize = @intCast(tbl.w_off + ru * tbl.w_stride);
        const s: usize = @intCast(tbl.s_off + ru * tbl.s_stride);
        try t.expectEqualSlices(u8, d[row * dim ..][0..dim], out[w..][0..dim]);
        try t.expectEqualSlices(u8, d[rows * dim + row * 2 ..][0..2], out[s..][0..2]);
    }
}

// Bar: the weight path follows whether the Engram tables fit. A load holds its tables when `engram.residentFits` says
// they fit beside the memory in use outside the file cache, below 7/8 of RAM (`holdEngram`); `fuse.settle` then reads
// whether every table is held, and auto is resident only if so. A converted pack's table, opened as the load opens it:
// at exactly the limit it is held and the path is resident; one byte past it the table stays on the drive and the path
// is ssd. (DeepSeek-V4.1-Flash-1214: 202.8 GB of fp8 tables beside 307.8 GB of other weights on a 512 GiB Mac, past
// the limit, so it serves on ssd.)
test "nvfp4_ds41 pack: a converted pack's Engram table is held up to 7/8 of RAM and the weight path is resident; one byte past it the path is ssd" {
    const t = std.testing;
    var td = t.tmpDir(.{});
    defer td.cleanup();
    const src_bytes = sourceBytes();
    const dst = try convertFixture(&td, &src_bytes);
    defer t.allocator.free(dst);
    var tbl = try engram.Table.open(t.allocator, dst, 0, 1, rows, dim);
    defer tbl.close();
    const tables = tbl.tableBytes();
    try t.expect(tables > 0);
    const ram: u64 = 512 << 30;
    const limit = ram - ram / 8;
    for ([_]u64{ 0, 1 }) |over| {
        const held = engram.residentFits(limit - tables + over, tables, ram, 0);
        try t.expectEqual(over == 0, held);
        const mode = try fuse.choose(.auto, false, held);
        try t.expectEqual(held, mode.resident);
        try t.expectEqualStrings(if (held) "auto: every bank and Engram table is resident" else "auto: the Engram tables are read from disk per lookup", mode.why);
    }
}

// Bar: the same 1214 pack with its two Engram tables as MXFP4 (`dsv41_nvfp4_pack.py --engram-mxfp4`, NVIDIA's 1017
// layout: 128 bytes of e2m1 pairs and 8 e8m0 scales a row of 256, 104.5 GB for both) serves resident, as 1017 does:
// beside the pack's other 307.8 GB, and beside the 323.3 GB the 1214 load had in use outside the file cache when it
// decided (job 1680's log), the tables fit within 7/8 of a 512 GiB Mac (481.0 GB), so `holdEngram` holds them and
// `fuse.settle`'s auto path takes resident, with the fusions. The fp8 tables stay on the drive (ssd).
test "nvfp4_ds41 pack: 1214 with MXFP4 Engram tables holds them on a 512 GiB Mac (resident weight path); with fp8 tables, ssd" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const ram = 512 * gib;
    const table_rows: u64 = 384_006_168 + 384_016_682;
    const fp8: u64 = table_rows * (256 + 8);
    const mx4: u64 = table_rows * (256 / 2 + 256 / 32);
    try t.expectEqual(@as(u64, 104_451_107_600), mx4);
    const weights: u64 = 510_517_315_928 - fp8;
    const at_load: u64 = 323_300_000_000;
    const line = ram - ram / 8;
    try t.expect(engram.residentFits(weights, mx4, ram, 0));
    try t.expect(engram.residentFits(at_load, mx4, ram, 0));
    // The margins the 1214 MXFP4 pack keeps under the line: 68.8 GB on the bill, 53.3 GB at the load's measured use.
    try t.expectEqual(@as(u64, 68_825_946_024), line - (weights + mx4));
    try t.expectEqual(@as(u64, 53_285_229_552), line - (at_load + mx4));
    try t.expect(!engram.residentFits(weights, fp8, ram, 0));
    try t.expect(!engram.residentFits(at_load, fp8, ram, 0));
    const held = try fuse.choose(.auto, false, true);
    try t.expect(held.resident);
    try t.expectEqualStrings("auto: every bank and Engram table is resident", held.why);
    try t.expect(!(try fuse.choose(.auto, false, false)).resident);
}

// Bar: the same pack with its two tables as HINT4XL rows (`dsv41_nvfp4_pack.py --engram-hint4xl`: 148 bytes a row of
// 256, 113.7 GB for both) is held too: within 7/8 of a 512 GiB Mac beside the other 307.8 GB (59.6 GB to spare) and
// beside the load's measured 323.3 GB (44.1 GB to spare), so the weight path is resident with the fusions.
test "nvfp4_ds41 pack: 1214 with HINT4XL Engram tables holds them on a 512 GiB Mac (resident weight path)" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const ram = 512 * gib;
    const table_rows: u64 = 384_006_168 + 384_016_682;
    const fp8: u64 = table_rows * (256 + 8);
    const h4xl: u64 = table_rows * hint4xl.row_bytes;
    try t.expectEqual(@as(u64, 113_667_381_800), h4xl);
    const weights: u64 = 510_517_315_928 - fp8;
    const line = ram - ram / 8;
    try t.expect(engram.residentFits(weights, h4xl, ram, 0));
    try t.expect(engram.residentFits(323_300_000_000, h4xl, ram, 0));
    try t.expectEqual(@as(u64, 59_609_671_824), line - (weights + h4xl));
    try t.expectEqual(@as(u64, 44_068_955_352), line - (323_300_000_000 + h4xl));
}

// The runner's reader against the converter: with DSV41_HINT4XL_FIXTURE=<dir> (a tiny pack converted by
// `--engram-hint4xl` and the converter's own decode of its rows, written by test_dsv41_engram_hint4xl.py under
// DSV41_HINT4XL_FIXTURE_OUT), the table opens as HINT4XL rows billed in their shard, and every row read and decoded here
// equals the converter's decode bit for bit. Skipped without the variable (the gate sets it and checks the line).
test "nvfp4_ds41 pack: a HINT4XL table the converter wrote opens and decodes as the converter decodes it" {
    const t = std.testing;
    const dir = std.mem.span(std.c.getenv("DSV41_HINT4XL_FIXTURE") orelse return error.SkipZigTest);
    const pack_dir = try std.fs.path.join(t.allocator, &.{ dir, "pack" });
    defer t.allocator.free(pack_dir);
    const n_rows = 8;
    var tbl = try engram.Table.open(t.allocator, pack_dir, 0, 1, n_rows, hint4xl.width);
    defer tbl.close();
    try t.expect(tbl.hint4xl and tbl.in_shards and !tbl.dequantsTo());
    try t.expectEqual(@as(u64, n_rows * hint4xl.row_bytes), tbl.tableBytes());
    try t.expectEqual(@as(u64, n_rows * hint4xl.row_bytes), tbl.shardBytes());
    const io = t.io;
    const exp_path = try std.fs.path.join(t.allocator, &.{ dir, "expected.f32" });
    defer t.allocator.free(exp_path);
    const want = try std.Io.Dir.cwd().readFileAlloc(io, exp_path, t.allocator, .limited(1 << 20));
    defer t.allocator.free(want);
    try t.expectEqual(@as(usize, n_rows * hint4xl.width * 4), want.len);
    const ids = [_]u32{ 7, 0, 3, 3, 5, 1, 2, 4, 6 };
    const raw = try tbl.read(t.allocator, &ids);
    defer raw.deinit(t.allocator);
    var out: [hint4xl.width]f32 = undefined;
    for (ids, 0..) |id, i| {
        hint4xl.decodeRow(raw.w[i * hint4xl.row_bytes ..][0..hint4xl.row_bytes], &out);
        try t.expectEqualSlices(u8, want[id * hint4xl.width * 4 ..][0 .. hint4xl.width * 4], std.mem.sliceAsBytes(&out));
    }
    std.debug.print("[hint4xl-fixture] {d} rows read and decoded equal the converter's decode\n", .{ids.len});
}

// ── The converter's packs through the plugin's claim, its served parse (stub = false) and the reader ──
// DeepSeek's own checkpoint at the release's width: the iq3 fixture's config (Engram layers 1 and 14, head_dim 256),
// edited to DeepSeek's own quantization_config, no oMLX entry and 4 rows a table; each table in a shard of its own,
// F8_E4M3 [4, 256] beside F8_E8M0 [4, 8]. Values in +-[0.5, 2), every scale 2^0.
const wide_rows = 4;
const wide_dim = 256;
const wide_layers = [_]u32{ 1, 14 };
const own_qc = "{\"quant_method\":\"fp8\",\"activation_scheme\":\"dynamic\",\"weight_block_size\":[32,32],\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"}";

fn wideShardName(comptime k: usize) []const u8 {
    return std.fmt.comptimePrint("model-{d:0>5}-of-00002.safetensors", .{k + 1});
}

fn wideHeader(comptime layer: u32, comptime wdt: []const u8, comptime sdt: []const u8) []const u8 {
    const raw = std.fmt.comptimePrint("{{\"layers.{d}.engram.embed.weight\":{{\"dtype\":\"{s}\",\"shape\":[4,256],\"data_offsets\":[0,1024]}}," ++
        "\"layers.{d}.engram.embed.scale\":{{\"dtype\":\"{s}\",\"shape\":[4,8],\"data_offsets\":[1024,1056]}}}}", .{ layer, wdt, layer, sdt });
    const pad: [(8 - raw.len % 8) % 8]u8 = @splat(' ');
    return raw ++ &pad;
}

/// Layer `layer`'s table as a shard, its dtypes `wdt` and `sdt` (the release's F8_E4M3 and F8_E8M0; 0.1.0 relabelled
/// both U8, the same bytes).
fn wideShard(gpa: std.mem.Allocator, comptime layer: u32, comptime wdt: []const u8, comptime sdt: []const u8) ![]u8 {
    const h = comptime wideHeader(layer, wdt, sdt);
    const b = try gpa.alloc(u8, 8 + h.len + 1056);
    std.mem.writeInt(u64, b[0..8], h.len, .little);
    @memcpy(b[8..][0..h.len], h);
    const d = b[8 + h.len ..];
    for (d[0..1024], 0..) |*x, i| x.* = @intCast((0x30 + (i * 7 + layer) % 16) | (if (i % 3 == 0) @as(usize, 0x80) else 0));
    @memset(d[1024..], 127);
    return b;
}

/// The iq3 fixture's config as DeepSeek's own checkpoint ships it (no oMLX entry), with 4 rows a table.
fn wideConfig(gpa: std.mem.Allocator) ![]u8 {
    var p = try std.json.parseFromSlice(std.json.Value, gpa, @embedFile("../fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json"), .{});
    defer p.deinit();
    const a = p.arena.allocator();
    const root = &p.value.object;
    _ = root.orderedRemove("omlx_deepseek_v41");
    try root.put(a, "quantization_config", try std.json.parseFromSliceLeaky(std.json.Value, a, own_qc, .{}));
    try root.getPtr("text_config").?.object.put(a, "engram_num_embeddings", try std.json.parseFromSliceLeaky(std.json.Value, a, "[4,4]", .{}));
    return std.json.Stringify.valueAlloc(gpa, p.value, .{});
}

/// The converter run as a user runs it, `args` after the script.
fn runConverter(args: []const []const u8) !void {
    const t = std.testing;
    var argv: [6][]const u8 = undefined;
    argv[0] = "python3";
    argv[1] = "-I";
    argv[2] = build_options.pack_script;
    @memcpy(argv[3..][0..args.len], args);
    const r = try std.process.run(t.allocator, t.io, .{ .argv = argv[0 .. 3 + args.len] });
    defer t.allocator.free(r.stdout);
    defer t.allocator.free(r.stderr);
    if (!r.term.success()) {
        std.debug.print("converter failed ({s}):\n{s}{s}\n", .{ args[args.len - 1], r.stdout, r.stderr });
        return error.ConverterFailed;
    }
}

/// The wide checkpoint's index: each table's two names in its shard.
fn wideIndex() []const u8 {
    var s: []const u8 = "{\"metadata\":{},\"weight_map\":{";
    for (wide_layers, 0..) |l, k| s = s ++ std.fmt.comptimePrint("{s}\"layers.{d}.engram.embed.weight\":\"{s}\",\"layers.{d}.engram.embed.scale\":\"{s}\"", .{ if (k == 0) "" else ",", l, wideShardName(k), l, wideShardName(k) });
    return s ++ "}}";
}

/// The wide checkpoint in `td`/src, converted by the default mode into `td`/mx; returns `td`'s path.
fn widePack(td: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    try td.dir.createDirPath(io, "src");
    const cfg = try wideConfig(gpa);
    defer gpa.free(cfg);
    try td.dir.writeFile(io, .{ .sub_path = "src/config.json", .data = cfg });
    inline for (wide_layers, 0..) |l, k| {
        const s = try wideShard(gpa, l, "F8_E4M3", "F8_E8M0");
        defer gpa.free(s);
        try td.dir.writeFile(io, .{ .sub_path = "src/" ++ comptime wideShardName(k), .data = s });
    }
    try td.dir.writeFile(io, .{ .sub_path = "src/model.safetensors.index.json", .data = comptime wideIndex() });
    const root = buf[0..try td.dir.realPath(io, buf)];
    var pb: [2][1024]u8 = undefined;
    try runConverter(&.{ try std.fmt.bufPrint(&pb[0], "{s}/src", .{root}), try std.fmt.bufPrint(&pb[1], "{s}/mx", .{root}) });
    return root;
}

/// Pack `dir`'s claim and served parse, its config.json read from the pack. `ok`: the parse is expected to pass.
fn claimAndParse(dir_path: []const u8, ok: bool) !?abi.Parsed {
    const t = std.testing;
    const gpa = t.allocator;
    var pack = try engram_tables.DirPack.open(t.io, dir_path);
    defer pack.close();
    const pd = pack.packDir();
    var cb: [1024]u8 = undefined;
    const cfg = try std.Io.Dir.cwd().readFileAlloc(t.io, try std.fmt.bufPrint(&cb, "{s}/config.json", .{dir_path}), gpa, .limited(1 << 20));
    defer gpa.free(cfg);
    try t.expectEqual(abi.Claim.by_marker, plugin_config.claims(.of("deepseek_v41"), .of(cfg), &pd));
    var p: abi.Parsed = .{};
    const v = plugin_config.parse(&pd, .of(cfg), .of(""), null, false, &p);
    if (!ok) {
        try t.expect(!v.isOk() and v.code == .failed and p.private == null);
        // The refusal names what to do.
        try t.expect(std.mem.indexOf(u8, v.why.slice(), "scripts/dsv41_nvfp4_pack.py") != null);
        return null;
    }
    try t.expect(v.isOk());
    return p;
}

test "nvfp4_ds41 pack: the converter's table modes give packs the plugin claims, its served parse takes and the reader opens: FP8-E4-N4 (--engram-hint4xl), its --engram-mxfp4 twin, and HINT8-E4-N4 over FP8-E4-N4" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    var td = t.tmpDir(.{});
    defer td.cleanup();
    var rb: [1024]u8 = undefined;
    const root = try widePack(&td, &rb);
    const Mode = struct { flag: []const u8, name: []const u8, hint4xl: bool };
    for ([_]Mode{ .{ .flag = "--engram-hint4xl", .name = "h4", .hint4xl = true }, .{ .flag = "--engram-mxfp4", .name = "m4", .hint4xl = false } }) |m| {
        var pb: [3][1024]u8 = undefined;
        const mx = try std.fmt.bufPrint(&pb[0], "{s}/mx", .{root});
        const dst = try std.fmt.bufPrint(&pb[1], "{s}/{s}", .{ root, m.name });
        try runConverter(&.{ mx, dst, m.flag });
        var p = (try claimAndParse(dst, true)).?;
        plugin_config.freeParsed(&p);
        for (wide_layers, 0..) |l, k| {
            var tbl = try engram.Table.open(gpa, dst, k, l, wide_rows, wide_dim);
            defer tbl.close();
            try t.expectEqual(m.hint4xl, tbl.hint4xl);
            try t.expect(tbl.in_shards and (m.hint4xl or tbl.mode == .mxfp4));
        }
        if (!m.hint4xl) continue;
        // HINT8-E4-N4's shape: the hint8_trunk marker in config.json and its shard beside FP8-E4-N4's files.
        const cp = try std.fmt.bufPrint(&pb[2], "{s}/config.json", .{m.name});
        const cfg = try td.dir.readFileAlloc(io, cp, gpa, .limited(1 << 20));
        defer gpa.free(cfg);
        const marked = try hint8_marker.withMarker(gpa, cfg, 20);
        defer gpa.free(marked);
        try td.dir.writeFile(io, .{ .sub_path = cp, .data = marked });
        var hb: [2048]u8 = undefined;
        var sb: [4096]u8 = undefined;
        const sp = try std.fmt.bufPrint(&pb[2], "{s}/" ++ hint8_marker.file, .{m.name});
        try td.dir.createDirPath(io, std.fs.path.dirname(sp).?);
        try td.dir.writeFile(io, .{ .sub_path = sp, .data = hint8_marker.shardBytes(&sb, try hint8_marker.headerJson(&hb, hint8_marker.format, hint8_marker.sites_joined, "20", hint8_marker.convert)) });
        var q = (try claimAndParse(dst, true)).?;
        defer plugin_config.freeParsed(&q);
        try t.expect(plugin_config.of(&q).dsv41_hint8_trunk);
    }
}

test "nvfp4_ds41 pack: a 0.1.0 conversion of DeepSeek's own checkpoint (its tables relabelled U8, no oMLX entry, the marker) is claimed and refused by the served parse; the reader refuses its geometry" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    var td = t.tmpDir(.{});
    defer td.cleanup();
    var rb: [1024]u8 = undefined;
    const root = try widePack(&td, &rb);
    // 0.1.0 linked DeepSeek's config.json and relabelled the tables' dtypes U8 in the shard headers.
    const cfg = try td.dir.readFileAlloc(io, "src/config.json", gpa, .limited(1 << 20));
    defer gpa.free(cfg);
    try td.dir.writeFile(io, .{ .sub_path = "mx/config.json", .data = cfg });
    inline for (wide_layers, 0..) |l, k| {
        const s = try wideShard(gpa, l, "U8", "U8");
        defer gpa.free(s);
        try td.dir.deleteFile(io, "mx/" ++ comptime wideShardName(k));
        try td.dir.writeFile(io, .{ .sub_path = "mx/" ++ comptime wideShardName(k), .data = s });
    }
    var pb: [1024]u8 = undefined;
    const mx = try std.fmt.bufPrint(&pb, "{s}/mx", .{root});
    try t.expect((try claimAndParse(mx, false)) == null);
    try t.expectError(error.EngramTableGeometry, engram.Table.open(gpa, mx, 0, wide_layers[0], wide_rows, wide_dim));
}

test "nvfp4_ds41 pack: a table under a name this build does not read (layers.1.engram.embed.hint5 only) is claimed and refused by the served parse; the reader finds no table" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    var td = t.tmpDir(.{});
    defer td.cleanup();
    var rb: [1024]u8 = undefined;
    const root = try widePack(&td, &rb);
    const cfg = try td.dir.readFileAlloc(io, "src/config.json", gpa, .limited(1 << 20));
    defer gpa.free(cfg);
    try td.dir.writeFile(io, .{ .sub_path = "mx/config.json", .data = cfg });
    // The index names layer 1's table only as `.hint5`, in the shard that holds it.
    const raw = try td.dir.readFileAlloc(io, "mx/model.safetensors.index.json", gpa, .limited(1 << 20));
    defer gpa.free(raw);
    const p = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer p.deinit();
    const wm = &p.value.object.getPtr("weight_map").?.object;
    _ = wm.orderedRemove("layers.1.engram.embed.weight");
    _ = wm.orderedRemove("layers.1.engram.embed.scale");
    try wm.put(p.arena.allocator(), "layers.1.engram.embed.hint5", .{ .string = comptime wideShardName(0) });
    const idx = try std.json.Stringify.valueAlloc(gpa, p.value, .{});
    defer gpa.free(idx);
    try td.dir.writeFile(io, .{ .sub_path = "mx/model.safetensors.index.json", .data = idx });
    var pb: [1024]u8 = undefined;
    const mx = try std.fmt.bufPrint(&pb, "{s}/mx", .{root});
    try t.expect((try claimAndParse(mx, false)) == null);
    try t.expectError(error.EngramTableMissing, engram.Table.open(gpa, mx, 0, 1, wide_rows, wide_dim));
}

// Real packs, read-only (the gate sets DSV41_CLAIM_PACKS to its packs, separated by colons; skipped without it): the
// plugin's claim, its stub parse and its served parse, MLX-free, read through engram_tables.DirPack (config.json, the
// index and the Engram table shards' headers). No model load.
test "nvfp4_ds41 pack: real packs (DSV41_CLAIM_PACKS): each is claimed by its marker and both parses take it" {
    const t = std.testing;
    const list = std.mem.span(std.c.getenv("DSV41_CLAIM_PACKS") orelse return error.SkipZigTest);
    var it = std.mem.splitScalar(u8, list, ':');
    var n: usize = 0;
    while (it.next()) |dir| {
        var pack = try engram_tables.DirPack.open(t.io, dir);
        defer pack.close();
        const pd = pack.packDir();
        var cb: [1024]u8 = undefined;
        const cfg = try std.Io.Dir.cwd().readFileAlloc(t.io, try std.fmt.bufPrint(&cb, "{s}/config.json", .{dir}), t.allocator, .limited(4 << 20));
        defer t.allocator.free(cfg);
        const c = plugin_config.claims(.of("deepseek_v41"), .of(cfg), &pd);
        var ok: [2]bool = .{ false, false };
        var stored = false;
        for ([_]bool{ true, false }, 0..) |stub, i| {
            var p: abi.Parsed = .{};
            const v = plugin_config.parse(&pd, .of(cfg), .of(""), null, stub, &p);
            ok[i] = v.isOk();
            if (!v.isOk()) {
                std.debug.print("[claim-probe] {s}: parse (stub {}) refused: {s}\n", .{ dir, stub, v.why.slice() });
                continue;
            }
            if (!stub) stored = plugin_config.of(&p).dsv41_hint8_trunk;
            plugin_config.freeParsed(&p);
        }
        std.debug.print("[claim-probe] {s}: claim {t}, stub parse {s}, served parse {s}, hint8 trunk {}\n", .{ dir, c, if (ok[0]) "ok" else "REFUSED", if (ok[1]) "ok" else "REFUSED", stored });
        try t.expectEqual(abi.Claim.by_marker, c);
        try t.expect(ok[0] and ok[1]);
        n += 1;
    }
    try t.expect(n > 0);
}
