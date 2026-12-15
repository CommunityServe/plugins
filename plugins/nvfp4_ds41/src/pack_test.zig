//! The converter (scripts/dsv41_nvfp4_pack.py) against the runner's Engram reader: a tiny checkpoint in DeepSeek's own
//! layout (deepseek-ai/DeepSeek-V4.1-Flash-1214: an F8_E4M3 table beside an F8_E8M0 scale per 32, in one shard with
//! its fp8 `wkv`), converted by the script as a user runs it, opens through `openRawTable` as mxfp8 rows read in place
//! and billed in their shard. The script needs only the system python3 (stdlib), so this runs MLX-free.

const std = @import("std");
const build_options = @import("build_options");
const engram = @import("ds41/engram.zig");
const fuse = @import("ds41/fuse.zig");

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

test "nvfp4_ds41 pack: DeepSeek's own fp8 Engram table, converted, opens through openRawTable as mxfp8 rows billed in their shard" {
    const t = std.testing;
    const io = t.io;
    var td = t.tmpDir(.{});
    defer td.cleanup();
    try td.dir.createDirPath(io, "src");
    const src_bytes = sourceBytes();
    try td.dir.writeFile(io, .{ .sub_path = "src/" ++ shard, .data = &src_bytes });
    try td.dir.writeFile(io, .{ .sub_path = "src/config.json", .data = config });
    try td.dir.writeFile(io, .{ .sub_path = "src/model.safetensors.index.json", .data = index });
    var buf: [1024]u8 = undefined;
    const root = buf[0..try td.dir.realPath(io, &buf)];
    const src = try std.fs.path.join(t.allocator, &.{ root, "src" });
    defer t.allocator.free(src);
    const dst = try std.fs.path.join(t.allocator, &.{ root, "dst" });
    defer t.allocator.free(dst);

    const r = try std.process.run(t.allocator, io, .{ .argv = &.{ "python3", "-I", build_options.pack_script, src, dst } });
    defer t.allocator.free(r.stdout);
    defer t.allocator.free(r.stderr);
    if (!r.term.success()) {
        std.debug.print("converter failed:\n{s}{s}\n", .{ r.stdout, r.stderr });
        return error.ConverterFailed;
    }

    var tbl = try engram.Table.open(t.allocator, dst, 0, 1, rows, dim);
    defer tbl.close();
    try t.expect(tbl.mode == .mxfp8);
    // The preflight bills the shard the index names, so the table's bytes come back out of the resident bill.
    try t.expect(tbl.in_shards);
    try t.expectEqual(@as(u64, rows * dim + rows * dim / 32), tbl.shardBytes());
    // Every row's codes and scales sit where the table reads them: the source's bytes.
    const out = try td.dir.readFileAlloc(io, "dst/" ++ shard, t.allocator, .limited(1 << 20));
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

// Bar: DeepSeek-V4.1-Flash-1214 converted (1214-MX) on a 512 GiB Mac serves on the ssd weight path. Its two fp8 Engram
// tables (384,006,168 and 384,016,682 rows of 256 fp8 codes and 8 e8m0 scales: 202.8 GB) do not fit in memory beside
// the pack's other 307.8 GB (the converted index's total_size, 510,517,315,928 B, less the tables), so `holdEngram`
// leaves them on the drive and `fuse.settle`'s auto path takes ssd: no resident fusion. The same at the load's measured
// 323.9 GB outside the file cache (job 1680's log). A pack half the tables' size beside the same weights is held.
test "nvfp4_ds41 pack: 1214-MX on a 512 GiB Mac reads its two fp8 Engram tables from the drive, so the weight path is ssd" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const ram = 512 * gib;
    const tables: u64 = (384_006_168 + 384_016_682) * (256 + 8);
    try t.expectEqual(@as(u64, 202_758_032_400), tables);
    const weights: u64 = 510_517_315_928 - tables;
    try t.expect(!engram.residentFits(weights, tables, ram, 0));
    try t.expect(!engram.residentFits(323_900_000_000, tables, ram, 0));
    try t.expect(engram.residentFits(weights, tables / 2, ram, 0));
    const mode = try fuse.choose(.auto, false, false);
    try t.expect(!mode.resident);
    try t.expectEqualStrings("auto: the Engram tables are read from disk per lookup", mode.why);
}
