//! The Engram tables on SSD: `ngram_embedding.safetensors` in exllamav3's `exl3_ngram_trellis` v1 form (metadata
//! format exl3_ngram_trellis, version 1, K 8, codebook mul1, row_dim 96; `util/convert_ngram.py`), per Engram layer L
//! (decoder index) under `model.layers.L.engram_layer.multi_head_embedding.embedding.`: `trellis` I16 `[rows, 49]`
//! (one 98-byte row a table row: trellis.zig), `head_bias` F16 `[heads, 96]`, `head_offsets` and `head_vocab_sizes`
//! I64 `[heads]`, `layer_multipliers` I64 `[max_ngram]`. Rows are read one pread each on a plain descriptor with the page
//! cache off (`F_NOCACHE`) and read-ahead off (`F_RDAHEAD` 0): no mmap, no `F_RDADVISE`, nothing relies on the page
//! cache. The RAM copy is the LRU (`lru.zig`). The small tensors are read once at the open; `checkHash` holds the
//! file's hash parameters against the runner's own (config moduli, NumPy multipliers).
//! copied_from: src/plugins/deepseek_v41/engram.zig@c60de411 (Table 249: the header read of `open` 330-410, `preadAll`
//! 1037-1039, `fileSize`, `openAt`). Edits: one file for all layers, the trellis rows and the small tensors read at the
//! open, the metadata checked, F_NOCACHE + F_RDAHEAD 0 on the descriptor, no GGUF/repack/manifest arms.

const std = @import("std");
const builtin = @import("builtin");
const trellis = @import("trellis.zig");
const hash_mod = @import("hash.zig");

pub const file_name = "ngram_embedding.safetensors";
pub const row_bytes = trellis.row_bytes;
pub const Codec = enum { trellis, signed_int8 };
pub const int8_format = "hy4f_rowwise_i8";
const MAX_LAYERS = hash_mod.MAX_LAYERS;
const MAX_COLS = hash_mod.MAX_COLS;
const MAX_NGRAM = hash_mod.MAX_NGRAM;

pub const Error = error{ EngramTableMissing, EngramTableHeader, EngramTableFormat, EngramTableGeometry, EngramTableSize, EngramTableHash, EngramRead };

/// The file's `__metadata__` the reader serves: every other format, version, K, codebook or row width is refused.
const want_meta = [_][2][]const u8{
    .{ "format", "exl3_ngram_trellis" },
    .{ "version", "1" },
    .{ "K", "8" },
    .{ "codebook", "mul1" },
    .{ "row_dim", "96" },
};

pub const Tables = struct {
    fd: c_int,
    codec: Codec = .trellis,
    n: u32,
    heads: u32,
    ngram: u32,
    /// Each layer's rows and the absolute offset of its first.
    rows: [MAX_LAYERS]u64 = @splat(0),
    off: [MAX_LAYERS]u64 = @splat(0),
    /// Each layer's `head_bias` `[heads][96]` as fp16 bits.
    bias: [MAX_LAYERS][MAX_COLS * trellis.row_dim]u16 = @splat(@splat(0)),
    offsets: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    sizes: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    mult: [MAX_LAYERS][MAX_NGRAM]u64 = @splat(@splat(0)),

    /// `dir_path/ngram_embedding.safetensors`: the tables of decoder layers `layers` (`rows[i]` rows each, `heads` hash
    /// heads, `ngram` multipliers). Refuses another format, a missing tensor, another dtype or shape, or a region past
    /// the file's end.
    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, layers: []const u32, rows: []const u64, heads: u32, ngram: u32) !Tables {
        if (layers.len == 0 or layers.len > MAX_LAYERS or rows.len != layers.len) return error.EngramTableGeometry;
        if (heads == 0 or heads > MAX_COLS or ngram == 0 or ngram > MAX_NGRAM) return error.EngramTableGeometry;
        if (comptime builtin.cpu.arch.endian() != .little) @compileError("the tables are read as the file's little-endian words");
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, file_name }, 0);
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.EngramTableMissing;
        errdefer _ = std.c.close(fd);
        if (comptime builtin.os.tag.isDarwin()) {
            // Random reads of 98 B rows: no page cache, no read-ahead.
            _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
            _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
        }
        var hl: [8]u8 = undefined;
        if (!preadAll(fd, &hl, 0)) return error.EngramTableHeader;
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen == 0 or hlen > 16 << 20) return error.EngramTableHeader;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        if (!preadAll(fd, hbuf, 8)) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        const meta = hdr.object.get("__metadata__") orelse return error.EngramTableFormat;
        if (meta != .object) return error.EngramTableFormat;
        const format = meta.object.get("format") orelse return error.EngramTableFormat;
        if (format != .string) return error.EngramTableFormat;
        const codec: Codec = if (std.mem.eql(u8, format.string, int8_format)) .signed_int8 else .trellis;
        for (want_meta) |kv| {
            const common = std.mem.eql(u8, kv[0], "version") or std.mem.eql(u8, kv[0], "row_dim");
            if (codec == .signed_int8 and !common) continue;
            const v = meta.object.get(kv[0]) orelse return error.EngramTableFormat;
            if (v != .string or !std.mem.eql(u8, v.string, kv[1])) return error.EngramTableFormat;
        }
        const size = fileSize(fd);
        const base = 8 + hlen;
        var t: Tables = .{ .fd = fd, .codec = codec, .n = @intCast(layers.len), .heads = heads, .ngram = ngram };
        for (layers, rows, 0..) |layer, want_rows, i| {
            var nb: [128]u8 = undefined;
            const R = struct {
                fn at(hd: std.json.ObjectMap, buf: []u8, l: u32, comptime what: []const u8, dtype: []const u8, shape: []const u64, item: u64, b: u64, sz: u64) !u64 {
                    const name = try std.fmt.bufPrint(buf, "model.layers.{d}.engram_layer.multi_head_embedding.embedding." ++ what, .{l});
                    return region(hd, name, dtype, shape, item, b, sz);
                }
            };
            t.off[i] = switch (codec) {
                .trellis => try R.at(hdr.object, &nb, layer, "trellis", "I16", &.{ want_rows, trellis.words }, 2, base, size),
                .signed_int8 => try R.at(hdr.object, &nb, layer, "i8_rows", "U8", &.{ want_rows, row_bytes }, 1, base, size),
            };
            t.rows[i] = want_rows;
            if (codec == .trellis) {
                const bo = try R.at(hdr.object, &nb, layer, "head_bias", "F16", &.{ heads, trellis.row_dim }, 2, base, size);
                if (!preadAll(fd, std.mem.sliceAsBytes(t.bias[i][0 .. heads * trellis.row_dim]), bo)) return error.EngramTableHeader;
            }
            const oo = try R.at(hdr.object, &nb, layer, "head_offsets", "I64", &.{heads}, 8, base, size);
            if (!preadAll(fd, std.mem.sliceAsBytes(t.offsets[i][0..heads]), oo)) return error.EngramTableHeader;
            const so = try R.at(hdr.object, &nb, layer, "head_vocab_sizes", "I64", &.{heads}, 8, base, size);
            if (!preadAll(fd, std.mem.sliceAsBytes(t.sizes[i][0..heads]), so)) return error.EngramTableHeader;
            const mo = try R.at(hdr.object, &nb, layer, "layer_multipliers", "I64", &.{ngram}, 8, base, size);
            if (!preadAll(fd, std.mem.sliceAsBytes(t.mult[i][0..ngram]), mo)) return error.EngramTableHeader;
        }
        return t;
    }

    pub fn close(self: *Tables) void {
        _ = std.c.close(self.fd);
        self.fd = -1;
    }

    /// Table `layer`'s hash parameters as the file holds them against the runner's (`offsets` and `sizes` per head,
    /// `mult` per lookback): refused by name where any differs, since every row id would name another row.
    pub fn checkHash(self: *const Tables, layer: usize, offsets: []const u64, sizes: []const u64, mult: []const u64) Error!void {
        if (offsets.len != self.heads or sizes.len != self.heads or mult.len != self.ngram) return error.EngramTableHash;
        if (!std.mem.eql(u64, self.offsets[layer][0..self.heads], offsets)) return error.EngramTableHash;
        if (!std.mem.eql(u64, self.sizes[layer][0..self.heads], sizes)) return error.EngramTableHash;
        if (!std.mem.eql(u64, self.mult[layer][0..self.ngram], mult)) return error.EngramTableHash;
    }

    /// Table `layer`'s head biases, `[heads][96]` fp16 bits.
    pub fn biasOf(self: *const Tables, layer: usize) []const u16 {
        return self.bias[layer][0 .. self.heads * trellis.row_dim];
    }

    /// Row `row` of table `layer` (index among the Engram layers): its 98 bytes into `w`, one pread. Any thread.
    pub fn readRow(self: *const Tables, layer: usize, row: u64, w: []u8) Error!void {
        std.debug.assert(w.len == row_bytes);
        if (row >= self.rows[layer]) return error.EngramRead;
        if (!preadAll(self.fd, w, self.off[layer] + row * row_bytes)) return error.EngramRead;
    }
};

/// Absolute file offset of tensor `name` (`dtype`, `shape`, `item` bytes an element).
fn region(hdr: std.json.ObjectMap, name: []const u8, dtype: []const u8, shape: []const u64, item: u64, base: u64, size: u64) !u64 {
    const v = hdr.get(name) orelse return error.EngramTableMissing;
    if (v != .object) return error.EngramTableHeader;
    const dt = v.object.get("dtype") orelse return error.EngramTableHeader;
    const shp = v.object.get("shape") orelse return error.EngramTableHeader;
    const offs = v.object.get("data_offsets") orelse return error.EngramTableHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.EngramTableGeometry;
    if (shp != .array or shp.array.items.len != shape.len or offs != .array or offs.array.items.len != 2) return error.EngramTableHeader;
    for (shp.array.items) |x| if (x != .integer or x.integer < 0) return error.EngramTableHeader;
    for (offs.array.items) |x| if (x != .integer or x.integer < 0) return error.EngramTableHeader;
    var n: u64 = item;
    for (shp.array.items, shape, 0..) |x, want, d| {
        const got: u64 = @intCast(x.integer);
        // the first axis of the trellis is the row count; any other mismatch is the geometry's
        if (got != want) return if (d == 0 and shape.len == 2 and std.mem.eql(u8, dtype, "I16")) error.EngramTableSize else error.EngramTableGeometry;
        n *= got;
    }
    const lo: u64 = @intCast(offs.array.items[0].integer);
    const hi: u64 = @intCast(offs.array.items[1].integer);
    if (hi < lo or hi - lo != n or base + hi > size) return error.EngramTableSize;
    return base + lo;
}

fn preadAll(fd: c_int, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, @intCast(off + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn fileSize(fd: c_int) u64 {
    return @intCast(@max(std.c.lseek(fd, 0, std.c.SEEK.END), 0));
}

/// A row's 49 words from its 98 bytes (little-endian).
pub fn wordsOf(bytes: []const u8) [trellis.words]u16 {
    std.debug.assert(bytes.len == row_bytes);
    var w: [trellis.words]u16 = undefined;
    for (&w, 0..) |*x, i| x.* = std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
    return w;
}

// ── tests ──

const testing = std.testing;

/// A table file in the exllamav3 trellis layout, written for the tests: for each layer `i` (decoder index
/// `layers[i]`, the hash's Engram layer `i`) the hash's rows, whose words are `word(i, r, w)`, its head biases
/// `bias(i, h, j)` and the hash's own offsets, moduli and multipliers.
pub const Fixture = struct {
    dir: [256]u8 = undefined,
    dir_len: usize = 0,

    /// Word `w` of row `r` of table `i`: word 0 a positive fp16 scale (1 ..= 29 / 128, exact), the rest seeded bits.
    pub fn word(i: usize, r: u64, w: usize) u16 {
        if (w == 0) return trellis.bitsOf(@as(f32, @floatFromInt((r * 7 + i * 3) % 29 + 1)) * 0.0078125);
        const x: u64 = (r *% 0x9E3779B97F4A7C15) ^ (@as(u64, w) *% 0xC2B2AE3D27D4EB4F) ^ (@as(u64, i) *% 0x165667B19E3779F9);
        return @truncate((x ^ (x >> 29)) *% 0xBF58476D1CE4E5B9 >> 40);
    }

    /// Element `j` of head `h`'s bias in table `i` (multiples of 1/64 in -8/64 ..= 8/64, exact in fp16).
    pub fn bias(i: usize, h: usize, j: usize) u16 {
        return trellis.bitsOf(@as(f32, @floatFromInt(@as(i32, @intCast((h * 31 + j * 7 + i * 5) % 17)) - 8)) / 64.0);
    }

    /// Row `r` of table `i`.
    pub fn row(i: usize, r: u64) [trellis.words]u16 {
        var w: [trellis.words]u16 = undefined;
        for (&w, 0..) |*x, k| x.* = word(i, r, k);
        return w;
    }

    /// Table `i`'s biases, `[heads][96]` bits.
    pub fn biases(i: usize, heads: usize, out: []u16) void {
        for (0..heads) |h| for (0..trellis.row_dim) |j| {
            out[h * trellis.row_dim + j] = bias(i, h, j);
        };
    }

    pub fn path(self: *const Fixture) []const u8 {
        return self.dir[0..self.dir_len];
    }

    /// The tables of `layers` (decoder indices) for `h`'s Engram layers 0 .. layers.len.
    pub fn write(gpa: std.mem.Allocator, tag: []const u8, layers: []const u32, h: *const hash_mod.Hash) !Fixture {
        return writeCodec(gpa, tag, layers, h, .trellis);
    }

    pub fn writeCodec(gpa: std.mem.Allocator, tag: []const u8, layers: []const u32, h: *const hash_mod.Hash, codec: Codec) !Fixture {
        var f: Fixture = .{};
        const tmp = if (std.c.getenv("TMPDIR")) |p| std.mem.trimEnd(u8, std.mem.span(p), "/") else "/tmp";
        const d = try std.fmt.bufPrint(&f.dir, "{s}/hy4f-engram-{s}-{d}", .{ tmp, tag, std.c.getpid() });
        f.dir_len = d.len;
        var zb: [272]u8 = undefined;
        _ = std.c.mkdir(try std.fmt.bufPrintSentinel(&zb, "{s}", .{d}, 0), @as(std.c.mode_t, 0o755));
        const heads = h.cols();
        const ng = h.max_ngram;
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(gpa);
        if (codec == .trellis) {
            try hdr.appendSlice(gpa, "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\"8\",\"codebook\":\"mul1\",\"row_dim\":\"96\"}");
        } else {
            try hdr.appendSlice(gpa, "{\"__metadata__\":{\"format\":\"" ++ int8_format ++ "\",\"version\":\"1\",\"row_dim\":\"96\"}");
        }
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(gpa);
        const pre = "model.layers.{d}.engram_layer.multi_head_embedding.embedding.";
        for (layers, 0..) |l, i| {
            const n = h.table_rows[i];
            var off: u64 = body.items.len;
            try hdr.print(gpa, ",\"" ++ pre ++ "head_bias\":{{\"dtype\":\"F16\",\"shape\":[{d},96],\"data_offsets\":[{d},{d}]}}", .{ l, heads, off, off + heads * 96 * 2 });
            for (0..heads) |hh| for (0..trellis.row_dim) |j| try appendInt(gpa, &body, u16, bias(i, hh, j));
            off = body.items.len;
            try hdr.print(gpa, ",\"" ++ pre ++ "head_offsets\":{{\"dtype\":\"I64\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ l, heads, off, off + heads * 8 });
            for (h.offsets[i][0..heads]) |o| try appendInt(gpa, &body, u64, o);
            off = body.items.len;
            try hdr.print(gpa, ",\"" ++ pre ++ "head_vocab_sizes\":{{\"dtype\":\"I64\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ l, heads, off, off + heads * 8 });
            for (h.moduli[i][0..heads]) |m| try appendInt(gpa, &body, u64, m);
            off = body.items.len;
            try hdr.print(gpa, ",\"" ++ pre ++ "layer_multipliers\":{{\"dtype\":\"I64\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ l, ng, off, off + ng * 8 });
            for (h.mult[i][0..ng]) |m| try appendInt(gpa, &body, u64, m);
            off = body.items.len;
            if (codec == .trellis) {
                try hdr.print(gpa, ",\"" ++ pre ++ "trellis\":{{\"dtype\":\"I16\",\"shape\":[{d},49],\"data_offsets\":[{d},{d}]}}", .{ l, n, off, off + n * row_bytes });
                for (0..n) |r| for (0..trellis.words) |w| try appendInt(gpa, &body, u16, word(i, r, w));
            } else {
                try hdr.print(gpa, ",\"" ++ pre ++ "i8_rows\":{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ l, n, row_bytes, off, off + n * row_bytes });
                for (0..n) |r| {
                    try appendInt(gpa, &body, u16, 0x3000); // binary16 scale 0.125
                    for (0..trellis.row_dim) |j| try body.append(gpa, @bitCast(i8Code(r, j)));
                }
            }
        }
        try hdr.appendSlice(gpa, "}");
        while (hdr.items.len % 8 != 0) try hdr.append(gpa, ' ');
        var pb: [320]u8 = undefined;
        const p = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ d, file_name }, 0);
        const fd = std.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.FixtureWrite;
        defer _ = std.c.close(fd);
        var lb: [8]u8 = undefined;
        std.mem.writeInt(u64, &lb, hdr.items.len, .little);
        for ([_][]const u8{ &lb, hdr.items, body.items }) |part| {
            if (std.c.write(fd, part.ptr, part.len) != @as(isize, @intCast(part.len))) return error.FixtureWrite;
        }
        return f;
    }

    pub fn i8Code(row_id: usize, column: usize) i8 {
        return @intCast(@as(i16, @intCast((row_id * 13 + column * 5) % 255)) - 127);
    }

    fn appendInt(gpa: std.mem.Allocator, body: *std.ArrayList(u8), comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try body.appendSlice(gpa, &b);
    }

    pub fn remove(self: *const Fixture) void {
        var pb: [320]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ self.path(), file_name }, 0) catch return;
        _ = std.c.unlink(p);
        const d = std.fmt.bufPrintSentinel(&pb, "{s}", .{self.path()}, 0) catch return;
        _ = std.c.rmdir(d);
    }
};

/// Two Engram layers (ids 2 and 12), 2 heads an order (4 heads), the moduli of the store's tests.
fn smallHash() !hash_mod.Hash {
    const moduli = [2][4]u64{ .{ 13, 17, 19, 23 }, .{ 29, 31, 37, 11 } };
    return hash_mod.Hash.init(&.{ 2, 12 }, &.{ &moduli[0], &moduli[1] }, 3, 2, 0, 9, 7);
}

test "hy4f engram table: rows, biases and hash parameters read through pread equal the written ones" {
    const h = try smallHash();
    const layers = [_]u32{ 1, 11 };
    const fx = try Fixture.write(testing.allocator, "table", &layers, &h);
    defer fx.remove();
    var t = try Tables.open(testing.allocator, fx.path(), &layers, h.table_rows[0..2], 4, 3);
    defer t.close();
    var w: [row_bytes]u8 = undefined;
    for (0..2) |i| {
        for ([_]u64{ 0, 1, 17, h.table_rows[i] - 1 }) |r| {
            try t.readRow(i, r, &w);
            try testing.expectEqualSlices(u16, &Fixture.row(i, r), &wordsOf(&w));
        }
        var b: [4 * 96]u16 = undefined;
        Fixture.biases(i, 4, &b);
        try testing.expectEqualSlices(u16, &b, t.biasOf(i));
        try t.checkHash(i, h.offsets[i][0..4], h.moduli[i][0..4], h.mult[i][0..3]);
    }
    try testing.expectError(error.EngramRead, t.readRow(1, h.table_rows[1], &w));
    // red: the neighbouring row (an off-by-one offset) is not this row; another layer's hash is refused
    try t.readRow(0, 18, &w);
    try testing.expect(!std.mem.eql(u16, &Fixture.row(0, 17), &wordsOf(&w)));
    try testing.expectError(error.EngramTableHash, t.checkHash(0, h.offsets[1][0..4], h.moduli[1][0..4], h.mult[1][0..3]));
    var m = h.mult[0];
    m[2] += 2;
    try testing.expectError(error.EngramTableHash, t.checkHash(0, h.offsets[0][0..4], h.moduli[0][0..4], m[0..3]));
}

test "hy4f engram table: refuses a missing layer, another row count, head count or format" {
    const h = try smallHash();
    const layers = [_]u32{ 1, 11 };
    const fx = try Fixture.write(testing.allocator, "refuse", &layers, &h);
    defer fx.remove();
    try testing.expectError(error.EngramTableMissing, Tables.open(testing.allocator, fx.path(), &.{2}, h.table_rows[0..1], 4, 3));
    try testing.expectError(error.EngramTableSize, Tables.open(testing.allocator, fx.path(), &.{1}, &.{h.table_rows[0] + 1}, 4, 3));
    try testing.expectError(error.EngramTableGeometry, Tables.open(testing.allocator, fx.path(), &.{1}, h.table_rows[0..1], 8, 3));
    try testing.expectError(error.EngramTableMissing, Tables.open(testing.allocator, "/nonexistent-hy4f", &layers, h.table_rows[0..2], 4, 3));
    // the fp8 form (and any other format) is refused by its metadata
    var pb: [320]u8 = undefined;
    const p = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ fx.path(), file_name }, 0);
    const fd = std.c.open(p, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const at = 8 + std.mem.indexOf(u8, "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\"", "trellis").?;
    try testing.expect(std.c.pwrite(fd, "trellix", 7, @intCast(at)) == 7);
    try testing.expectError(error.EngramTableFormat, Tables.open(testing.allocator, fx.path(), &layers, h.table_rows[0..2], 4, 3));
}
