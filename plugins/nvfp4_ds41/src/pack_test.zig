//! The converter (scripts/dsv41_nvfp4_pack.py) against the runner's Engram reader: a tiny checkpoint in DeepSeek's own
//! layout (deepseek-ai/DeepSeek-V4.1-Flash-1214: an F8_E4M3 table beside an F8_E8M0 scale per 32, in one shard with
//! its fp8 `wkv`), converted by the script as a user runs it, opens through `openRawTable` as mxfp8 rows read in place
//! and billed in their shard. The script needs only the system python3 (stdlib), so this runs MLX-free.

const std = @import("std");
const build_options = @import("build_options");
const engram = @import("ds41/engram.zig");
const fuse = @import("ds41/fuse.zig");
const hint4xl = @import("engram_hint4xl.zig");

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

test "nvfp4_ds41 pack: DeepSeek's own fp8 Engram table, converted, opens through openRawTable as mxfp8 rows billed in their shard" {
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
