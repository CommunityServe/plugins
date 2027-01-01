//! A debug dump for the layer cut against another engine: with `HY4F_DUMP=<dir>` set, a forward from position 0
//! writes the streams after each layer named in `HY4F_DUMP_LAYERS` (comma-separated, default 0,1,2,5,11,21,31,41)
//! as raw little-endian f32 `[rows, 4 x hidden]` files `<dir>/rows<R>/layer<L>.f32` and the final normed hidden
//! `<dir>/rows<R>/final.f32` `[rows, hidden]` (model.zig), and where the forward returns logits, those
//! `<dir>/rows<N>/logits.f32` `[N, vocab]` (plugin.zig; N the rows it returns: a prompt chunk's last row, and none for a
//! chunk that returns no logits), R and N each file's own rows. The head is the same code on `final`, so equal
//! `final.f32` files mean equal logits for every row. A layer list naming no layer (e.g. 99) dumps `final` alone.
//! Native drafter verifies also dump `verify_logits.f32` (before suppression) and `verify_ids.f32` in the same folder.
//! The latter has one float32 per input token ID, exactly represented for the Hy4 vocabularies.
//! `HY4F_DUMP_EVERY=1` (default off): every forward dumps, not only the one from position 0, each in
//! `<dir>/rows<R>-pos<P>/` (P the forward's first position), and model.zig logs one line a forward with the fused
//! finishes' calls and refusals and this plugin's turboexl3 pg2 launches. Off (no env) costs one getenv per forward.
//! `HY4F_DUMP_AT` limits the trace to one forward start position.
//! copied_from: CommunityServe/plugins plugins/inkling2/src/dump.zig (the env names and the default layers
//! changed).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

/// Whether every forward dumps (`HY4F_DUMP_EVERY=1`), each in its position's folder.
pub fn every() bool {
    const v = std.c.getenv("HY4F_DUMP_EVERY") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// The dump directory when this forward dumps (`HY4F_DUMP` set, and `pos` 0 or `every`), else null.
pub fn dir(pos: u32) ?[]const u8 {
    const d = std.c.getenv("HY4F_DUMP") orelse return null;
    if (std.c.getenv("HY4F_DUMP_AT")) |raw| {
        const wanted = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch return null;
        if (pos != wanted) return null;
    }
    if (pos != 0 and !every()) return null;
    return std.mem.span(d);
}

/// Whether `layer` is one the dump names.
pub fn wants(layer: u32) bool {
    const list: []const u8 = if (std.c.getenv("HY4F_DUMP_LAYERS")) |l| std.mem.span(l) else "0,1,2,5,11,21,31,41";
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |t| if ((std.fmt.parseInt(u32, t, 10) catch continue) == layer) return true;
    return false;
}

/// `x` `[rows, cols]` as f32, evaluated and written whole to `<d>/rows<rows>/<name>.f32` (`<d>/rows<rows>-pos<pos>/`
/// with `every`; `pos` the forward's first position).
pub fn write(d: []const u8, pos: u32, name: []const u8, x: ops.Array, s: ops.Stream) !void {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c);
    const data = mlx.mlx_array_data_float32(c) orelse return error.DumpNoData;
    // One folder per forward width: the warm-up's and other forwards from position 0 never overwrite the prompt's own.
    const rows = mlx.getShape(c)[0];
    var db: [512]u8 = undefined;
    const sub = if (every())
        try std.fmt.bufPrintSentinel(&db, "{s}/rows{d}-pos{d}", .{ d, rows, pos }, 0)
    else
        try std.fmt.bufPrintSentinel(&db, "{s}/rows{d}", .{ d, rows }, 0);
    _ = std.c.mkdir(sub, 0o755);
    var pb: [512]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}.f32", .{ sub, name }, 0);
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.DumpOpenFailed;
    defer _ = std.c.close(fd);
    const bytes = std.mem.sliceAsBytes(data[0..n]);
    var at: usize = 0;
    while (at < bytes.len) {
        const w = std.c.write(fd, bytes[at..].ptr, bytes.len - at);
        if (w <= 0) return error.DumpWriteFailed;
        at += @intCast(w);
    }
    kit.log.info("hy4f: dumped {s} ({d} f32)\n", .{ path, n });
}
