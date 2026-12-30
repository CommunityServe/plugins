//! Minimal PNG encoder: RGB8, zlib stored (uncompressed) blocks, CRC32 + ADLER32.
//! Input is an MLX array (1, 3, H, W) f32 in [-1, 1] (evaluated by the caller).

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

fn crcUpdate(v0: u32, buf: []const u8) u32 {
    var v = v0;
    for (buf) |b| v = crc_table[(v ^ b) & 0xFF] ^ (v >> 8);
    return v;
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
    var crc: u32 = 0xFFFFFFFF;
    crc = crcUpdate(crc, typ);
    crc = crcUpdate(crc, data);
    crc ^= 0xFFFFFFFF;
    var crcb: [4]u8 = undefined;
    std.mem.writeInt(u32, &crcb, crc, .big);
    try out.appendSlice(a, &crcb);
}

pub fn encode(a: std.mem.Allocator, x: c.mlx_array, w: u32, h: u32) ![]u8 {
    const n = @as(usize, w) * @as(usize, h);
    const buf = try a.alloc(u8, n * 3);
    defer a.free(buf);
    const r = try readPlane(x, 0, n);
    defer std.heap.c_allocator.free(r);
    const g = try readPlane(x, 1, n);
    defer std.heap.c_allocator.free(g);
    const b = try readPlane(x, 2, n);
    defer std.heap.c_allocator.free(b);
    for (0..n) |i| {
        buf[i * 3] = toU8(r[i]);
        buf[i * 3 + 1] = toU8(g[i]);
        buf[i * 3 + 2] = toU8(b[i]);
    }

    // raw scanlines: filter byte 0 + RGB row
    const stride = 1 + @as(usize, w) * 3;
    const raw = try a.alloc(u8, stride * @as(usize, h));
    defer a.free(raw);
    for (0..@as(usize, h)) |y| {
        raw[y * stride] = 0;
        const off = y * @as(usize, w) * 3;
        @memcpy(raw[y * stride + 1 ..][0 .. @as(usize, w) * 3], buf[off..][0 .. @as(usize, w) * 3]);
    }

    var out = std.ArrayList(u8).empty;
    try out.appendSlice(a, &.{ 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type RGB
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try chunk(a, &out, "IHDR", &ihdr);

    // zlib stream: stored (uncompressed) deflate blocks of <= 65535 bytes
    var z = std.ArrayList(u8).empty;
    defer z.deinit(a);
    try z.append(a, 0x78);
    try z.append(a, 0x01);
    var off: usize = 0;
    while (off < raw.len) {
        const chunk_len = @min(raw.len - off, 65535);
        const final = off + chunk_len >= raw.len;
        try z.append(a, if (final) 1 else 0);
        var nlen: [2]u8 = undefined;
        std.mem.writeInt(u16, &nlen, @intCast(chunk_len), .little);
        try z.appendSlice(a, &nlen);
        var n2: [2]u8 = undefined;
        const nlen16: u16 = @as(u16, nlen[0]) | (@as(u16, nlen[1]) << 8);
        std.mem.writeInt(u16, &n2, ~nlen16, .little);
        try z.appendSlice(a, &n2);
        try z.appendSlice(a, raw[off..][0..chunk_len]);
        off += chunk_len;
    }
    const ad = adler32(raw);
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
    const ptr = c.mlx_array_data_float32(x) orelse return error.Mlx;
    const out = try std.heap.c_allocator.alloc(f32, n);
    const off = ch * n;
    @memcpy(out, ptr[off..][0..n]);
    return out;
}