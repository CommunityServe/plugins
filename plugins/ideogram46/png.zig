//! Minimal PNG encoder: RGB8, zlib stored (uncompressed) blocks, CRC32 + ADLER32.
//! Input is an MLX array (1, 3, H, W) f32 in [-1, 1].

const std = @import("std");
const c = @import("mlx_c");
const ig = @import("ideogram46.zig");

const crc_table: [256]u32 = blk: {
    @setEvalBranchQuota(5000);
    var t: [256]u32 = undefined;
    for (&t, 0..) |*e, i| {
        var v: u32 = @intCast(i);
        for (0..8) |_| v = if (v & 1 != 0) 0xEDB88320 ^ (v >> 1) else v >> 1;
        e.* = v;
    }
    break :blk t;
};

fn crc32(buf: []const u8) u32 {
    var v: u32 = 0xFFFFFFFF;
    for (buf) |b| v = crc_table[(v ^ b) & 0xFF] ^ (v >> 8);
    return v ^ 0xFFFFFFFF;
}

fn adler32(buf: []const u8) u32 {
    var a: u32 = 1;
    var b: u32 = 0;
    for (buf) |ch| {
        a = (a + ch) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

fn chunk(a: std.mem.Allocator, out: *std.ArrayList(u8), typ: *const [4]u8, data: []const u8) !void {
    var len: [4]u8 = undefined;
    std.mem.writeInt(u32, &len, @intCast(data.len), .big);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, typ);
    try out.appendSlice(a, data);
    var crcbuf: [4 + 256]u8 = undefined;
    std.mem.copyForwards(u8, crcbuf[0..4], typ);
    std.mem.copyForwards(u8, crcbuf[4..][0..data.len], data);
    const crc = crc32(crcbuf[0 .. 4 + data.len]);
    var crcb: [4]u8 = undefined;
    std.mem.writeInt(u32, &crcb, crc, .big);
    try out.appendSlice(a, &crcb);
}

pub fn encode(a: std.mem.Allocator, x: c.mlx_array, w: u32, h: u32) ![]u8 {
    // pull pixels to CPU
    var shb: [8]c_int = undefined; const nsh = ig.shapeOf(x, &shb); const sh = shb[0..nsh];
    _ = sh;
    var ev: c.mlx_array = undefined;
    _ = &ev;
    // assume already evaluated by caller; read via mlx_array_to_cpu? use data ptr
    const n = @as(usize, w) * @as(usize, h);
    const plane = n;
    const buf = try a.alloc(u8, plane * 3);
    // channels are contiguous (1,3,H,W): r,g,b planes
    const r = try readPlane(x, 0, plane);
    const g = try readPlane(x, 1, plane);
    const b = try readPlane(x, 2, plane);
    for (0..n) |i| {
        buf[i * 3] = toU8(r[i]);
        buf[i * 3 + 1] = toU8(g[i]);
        buf[i * 3 + 2] = toU8(b[i]);
    }
    a.free(r); a.free(g); a.free(b);

    var out = std.ArrayList(u8).empty;
    try out.appendSlice(a, &.{ 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type RGB
    ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    try chunk(a, &out, "IHDR", &ihdr);

    // zlib: one stored block per scanline (filter 0)
    var z = std.ArrayList(u8).empty;
    try z.append(a, 0x78);
    try z.append(a, 0x01);
    var row: [1 + 3 * 1024]u8 = undefined;
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        row[0] = 0;
        const off = @as(usize, y) * @as(usize, w) * 3;
        std.mem.copyForwards(u8, row[1..][0 .. @as(usize, w) * 3], buf[off..][0 .. @as(usize, w) * 3]);
        const len = 1 + @as(usize, w) * 3;
        try z.append(a, if (y == h - 1) 1 else 0); // final block
        var nlen: [2]u8 = undefined;
        std.mem.writeInt(u16, &nlen, @intCast(len), .little);
        try z.appendSlice(a, &nlen);
        const nlen2: u16 = (~@as(u16, nlen[0])) | ((~@as(u16, nlen[1])) << 8);
        var n2: [2]u8 = undefined;
        std.mem.writeInt(u16, &n2, @intCast(nlen2 & 0xFFFF), .little);
        try z.appendSlice(a, &n2);
        try z.appendSlice(a, row[0..len]);
    }
    const ad = adler32(buf);
    var adb: [4]u8 = undefined;
    std.mem.writeInt(u32, &adb, ad, .big);
    try z.appendSlice(a, &adb);
    try chunk(a, &out, "IDAT", z.items);
    try chunk(a, &out, "IEND", &.{});
    return out.toOwnedSlice(a);
}

fn toU8(v: f32) u8 {
    const x = @round((v + 1) * 127.5);
    const clamped = if (x < 0) 0 else if (x > 255) 255 else x;
    return @intFromFloat(clamped);
}

fn readPlane(x: c.mlx_array, ch: usize, n: usize) ![]f32 {
    // copy the whole array to CPU f32 once per plane via mlx_array_data_float32
    const ptr = c.mlx_array_data_float32(x) orelse return error.Mlx;
    const f: [*]const f32 = @ptrCast(ptr);
    const out = try std.heap.c_allocator.alloc(f32, n);
    const off = ch * n;
    @memcpy(out, f[off..][0..n]);
    return out;
}