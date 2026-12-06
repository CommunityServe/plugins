//! The Engram table's row codec (exllamav3 `exl3_ngram_trellis` v1, K 8, codebook mul1, row_dim 96): the host
//! reference decode the tests hold the GPU's against, and the format's constants.
//! A row is 49 little-endian 16-bit words: word 0 an fp16 row scale's bits, words 1 ..= 48 the 768-bit ring bitstream
//! of a tail-biting trellis, where stream bits [8 i, 8 i + 8) are the low 8 bits of element i's 16-bit state and its
//! higher 8 bits are element i - 1's (mod 96). Element i of a row of hash head h:
//!   prod = state * 0x83DCD12D (u32), c = fp16(1024 + (prod's four bytes summed)) * fp16(0x1eee) + fp16(0xc931)),
//!   out = fp16(f32(c) * f32(scale) + f32(head_bias[h][i])), each fp16 rounding to nearest even.
//! Reference: exllamav3 dev 2d79ab55 `exllamav3_ext/ngram.cu` `ngram_dequant_kernel` (357-428; rotate off) and
//! `modules/quant/exl3_lib/ngram_codec.py` (`mul1_codebook`, `pack_rows`, `unpack_rows`, `dequant_rows`). Both
//! products are exact in f32 (11-bit by 11-bit significands), so the CUDA kernel's contracted multiply-adds and the
//! separate multiply and add here round alike.
//! A row's hash head is the head whose id range holds it: `head_offsets` are the ascending first rows of the heads'
//! disjoint ranges (exllamav3 `ngram_hash_cpu`: upper_bound over the offsets, less one).

const std = @import("std");

pub const K = 8;
pub const row_dim = 96;
/// 16-bit words a row holds: the scale and `row_dim * K / 16` words of bits.
pub const words = 1 + row_dim * K / 16;
pub const row_bytes = 2 * words;
pub const mul1: u32 = 0x83DCD12D;
/// The fp16 constants of the mul1 decode, as bits.
pub const k_inv_bits: u16 = 0x1eee;
pub const k_bias_bits: u16 = 0xc931;

/// The planted defects the host tests must catch (never set outside them): `.wrap` reads element 0's previous symbol
/// as 0 (the ring not tail-biting), `.head` takes the bias of the next head.
pub const Fault = enum { none, wrap, head };
pub var fault: Fault = .none;

pub fn f16Of(bits: u16) f32 {
    return @as(f16, @bitCast(bits));
}

pub fn bitsOf(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

/// The mul1 codebook value of state `st`, rounded to fp16 (exllamav3 `mul1_codebook`, the kernel's `decode_3inst`).
pub fn codebook(st: u16) f32 {
    const prod = @as(u32, st) *% mul1;
    const sum = (prod & 0xff) + ((prod >> 8) & 0xff) + ((prod >> 16) & 0xff) + (prod >> 24);
    const h: f32 = 1024.0 + @as(f32, @floatFromInt(sum));
    return f16Of(bitsOf(h * f16Of(k_inv_bits) + f16Of(k_bias_bits)));
}

/// Element `i`'s 16-bit state, read bit by bit as the CUDA kernel reads it: state bit m is stream bit
/// ((i - m / K) mod row_dim) * K + m % K.
pub fn state(row: *const [words]u16, i: usize) u16 {
    var s: u16 = 0;
    for (0..16) |m| {
        var pos: isize = @as(isize, @intCast(i)) - @as(isize, @intCast(m / K));
        if (pos < 0) pos = if (fault == .wrap) -1 else pos + row_dim;
        if (pos < 0) continue;
        const sb: usize = @as(usize, @intCast(pos)) * K + m % K;
        const bit: u16 = (row[1 + sb / 16] >> @intCast(sb % 16)) & 1;
        s |= bit << @intCast(m);
    }
    return s;
}

/// The hash head of global row `id`: the last head whose first row is at or before it (`offsets` ascending).
pub fn headOf(offsets: []const u64, id: u64) u32 {
    var h: u32 = 0;
    for (offsets, 0..) |o, i| {
        if (o <= id) h = @intCast(i);
    }
    return h;
}

/// Row `row` of head `head` decoded into `out` as fp16 bits; `bias` the table's `head_bias` `[heads][row_dim]` bits.
pub fn decodeRow(row: *const [words]u16, bias: []const u16, head: u32, out: *[row_dim]u16) void {
    const heads = bias.len / row_dim;
    const h = if (fault == .head) (head + 1) % heads else head;
    const scale = f16Of(row[0]);
    for (out, 0..) |*o, i| {
        const c = codebook(state(row, i));
        o.* = bitsOf(c * scale + f16Of(bias[h * row_dim + i]));
    }
}

/// exllamav3 `pack_rows` for one row: the low K bits of each of `states` into the ring bitstream, the scale's bits in
/// word 0. The tests' writer of rows.
pub fn pack(sts: *const [row_dim]u16, scale_bits: u16, row: *[words]u16) void {
    @memset(row, 0);
    row[0] = scale_bits;
    for (sts, 0..) |s, i| for (0..K) |b| {
        const bit: u16 = (s >> @intCast(b)) & 1;
        const sb = i * K + b;
        row[1 + sb / 16] |= bit << @intCast(sb % 16);
    };
}

/// exllamav3's own decode of sampled real table rows (the titan fixture `engram-trellis-fixture.safetensors`, made with
/// exllamav3 dev 2d79ab55 on turboderp's sc_2.00bpw `ngram_embedding.safetensors`): per Engram layer L (1, 11, 21, 31)
/// `layerL.packed` I16 `[n, 49]` (the rows as stored), `.row_id` I64 `[n]`, `.head_id` I32 `[n]`, `.head_bias` F16
/// `[16, 96]`, `.head_offsets` I64 `[16]` and `.cuda_dequant` F16 `[n, 96]` (`ext.ngram_dequant`'s output). The path is
/// `HY4F_ENGRAM_FIXTURE`'s; the tests that read it skip, saying so, where it is unset.
pub const CudaFixture = struct {
    pub const layers = [_]u32{ 1, 11, 21, 31 };
    pub const Layer = struct {
        n: usize,
        stored: []const u16,
        row_id: []const i64,
        head_id: []const i32,
        bias: []const u16,
        offsets: []const i64,
        sizes: []const i64,
        mult: []const i64,
        cuda: []const u16,
    };
    bytes: []align(16) u8,
    layer: [layers.len]Layer,

    pub const env = "HY4F_ENGRAM_FIXTURE";

    /// The fixture at `HY4F_ENGRAM_FIXTURE`, null where the variable is unset; a file that does not read whole or lacks
    /// a tensor is refused.
    pub fn load(gpa: std.mem.Allocator) !?CudaFixture {
        const p = std.c.getenv(env) orelse return null;
        const fd = std.c.open(p, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.EngramFixtureMissing;
        defer _ = std.c.close(fd);
        const size: usize = @intCast(@max(std.c.lseek(fd, 0, std.c.SEEK.END), 0));
        const bytes = try gpa.alignedAlloc(u8, .@"16", size);
        errdefer gpa.free(bytes);
        var done: usize = 0;
        while (done < size) {
            const n = std.c.pread(fd, bytes[done..].ptr, size - done, @intCast(done));
            if (n <= 0) return error.EngramFixtureRead;
            done += @intCast(n);
        }
        const hlen: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const hdr = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), bytes[8 .. 8 + hlen], .{});
        const base = 8 + hlen;
        var f: CudaFixture = .{ .bytes = bytes, .layer = undefined };
        for (layers, 0..) |l, i| {
            const T = struct {
                fn get(h: std.json.Value, all: []const u8, b: usize, layer: u32, comptime what: []const u8, comptime E: type) ![]const E {
                    var nb: [64]u8 = undefined;
                    const name = try std.fmt.bufPrint(&nb, "layer{d}." ++ what, .{layer});
                    const v = h.object.get(name) orelse return error.EngramFixtureTensor;
                    const offs = v.object.get("data_offsets").?.array.items;
                    const lo: usize = @intCast(offs[0].integer);
                    const hi: usize = @intCast(offs[1].integer);
                    const raw = all[b + lo .. b + hi];
                    if (raw.len % @sizeOf(E) != 0 or @intFromPtr(raw.ptr) % @alignOf(E) != 0) return error.EngramFixtureTensor;
                    return @as([*]const E, @ptrCast(@alignCast(raw.ptr)))[0 .. raw.len / @sizeOf(E)];
                }
            };
            const packed_rows = try T.get(hdr, bytes, base, l, "packed", u16);
            const L: Layer = .{
                .n = packed_rows.len / words,
                .stored = packed_rows,
                .row_id = try T.get(hdr, bytes, base, l, "row_id", i64),
                .head_id = try T.get(hdr, bytes, base, l, "head_id", i32),
                .bias = try T.get(hdr, bytes, base, l, "head_bias", u16),
                .offsets = try T.get(hdr, bytes, base, l, "head_offsets", i64),
                .sizes = try T.get(hdr, bytes, base, l, "head_vocab_sizes", i64),
                .mult = try T.get(hdr, bytes, base, l, "layer_multipliers", i64),
                .cuda = try T.get(hdr, bytes, base, l, "cuda_dequant", u16),
            };
            if (L.row_id.len != L.n or L.head_id.len != L.n or L.cuda.len != L.n * row_dim or L.bias.len != 16 * row_dim) return error.EngramFixtureTensor;
            f.layer[i] = L;
        }
        return f;
    }

    pub fn deinit(f: *CudaFixture, gpa: std.mem.Allocator) void {
        gpa.free(f.bytes);
    }

    /// Row `r` of layer `i` as the decode reads it.
    pub fn row(f: *const CudaFixture, i: usize, r: usize) *const [words]u16 {
        return f.layer[i].stored[r * words ..][0..words];
    }
};

// ── tests ──

const testing = std.testing;

test "hy4f engram trellis: the format's sizes (the bill's among them) and the mul1 codebook's range" {
    const config = @import("../../config.zig");
    try testing.expectEqual(@as(usize, 49), words);
    try testing.expectEqual(@as(usize, 98), row_bytes);
    try testing.expectEqual(config.engram_row_bytes, row_bytes);
    try testing.expectEqual(config.engram_row_dim, row_dim);
    // c = (1024 + sum) * k_inv + k_bias over byte sums 0 ..= 1020: inside (-3.5, 3.5), both signs
    var lo: f32 = std.math.inf(f32);
    var hi: f32 = -std.math.inf(f32);
    var s: u32 = 0;
    while (s < 65536) : (s += 1) {
        const v = codebook(@intCast(s));
        lo = @min(lo, v);
        hi = @max(hi, v);
    }
    try testing.expect(lo < -2.5 and lo > -3.5 and hi > 2.5 and hi < 3.5);
}

test "hy4f engram trellis: a packed ring reads back each element's state as its symbol over the one before it, the first over the last (tail-biting); the planted wrap is caught" {
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var sym: [row_dim]u16 = undefined;
    for (&sym) |*x| x.* = r.int(u8);
    // the writer's states: each element's symbol in the low byte, the previous element's in the high byte
    var sts: [row_dim]u16 = undefined;
    for (&sts, 0..) |*st, i| st.* = sym[i] | (sym[(i + row_dim - 1) % row_dim] << 8);
    var row: [words]u16 = undefined;
    pack(&sts, 0x3c00, &row);
    for (0..row_dim) |i| try testing.expectEqual(sts[i], state(&row, i));
    // K 8: stream byte i is symbol i (word 1 + i / 2, the low byte at even i)
    for (0..row_dim) |i| try testing.expectEqual(sym[i], (row[1 + i / 2] >> @intCast(8 * (i % 2))) & 0xff);
    fault = .wrap;
    const bad = state(&row, 0);
    fault = .none;
    try testing.expect(bad != sts[0] or sym[row_dim - 1] == 0);
}

test "hy4f engram trellis: a row's head is the head whose range holds it" {
    const offs = [_]u64{ 0, 13, 30, 49 };
    try testing.expectEqual(@as(u32, 0), headOf(&offs, 0));
    try testing.expectEqual(@as(u32, 0), headOf(&offs, 12));
    try testing.expectEqual(@as(u32, 1), headOf(&offs, 13));
    try testing.expectEqual(@as(u32, 2), headOf(&offs, 48));
    try testing.expectEqual(@as(u32, 3), headOf(&offs, 1000));
}

test "hy4f engram trellis: the decode is codebook times scale plus the head's bias, rounded once to fp16; the wrong head's bias is caught" {
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    var row: [words]u16 = undefined;
    for (&row) |*w| w.* = r.int(u16);
    row[0] = bitsOf(0.0546875);
    var bias: [2 * row_dim]u16 = undefined;
    for (&bias, 0..) |*b, j| b.* = bitsOf(@as(f32, @floatFromInt(@as(i32, @intCast(j % 17)) - 8)) / 64.0);
    var out: [row_dim]u16 = undefined;
    decodeRow(&row, &bias, 1, &out);
    for (0..row_dim) |i| {
        // f64 product, rounded once: the f32 product is exact
        const want = codebook(state(&row, i));
        const v: f64 = @as(f64, want) * 0.0546875 + @as(f64, f16Of(bias[row_dim + i]));
        try testing.expectEqual(bitsOf(@floatCast(v)), out[i]);
    }
    fault = .head;
    var red: [row_dim]u16 = undefined;
    decodeRow(&row, &bias, 1, &red);
    fault = .none;
    try testing.expect(!std.mem.eql(u16, &out, &red));
}

test "hy4f engram trellis: the host decode is exllamav3's CUDA decode word for word on every row of the titan fixture, each row's head the one its id names; the planted wrap and head are caught" {
    var f = (try CudaFixture.load(testing.allocator)) orelse {
        std.debug.print("hy4f engram trellis fixture: {s} unset: skipped\n", .{CudaFixture.env});
        return error.SkipZigTest;
    };
    defer f.deinit(testing.allocator);
    for (CudaFixture.layers, 0..) |l, i| {
        const L = f.layer[i];
        var offs: [16]u64 = undefined;
        for (&offs, L.offsets) |*o, x| o.* = @intCast(x);
        var heads_off: usize = 0;
        var words_off: usize = 0;
        var red: [2]usize = .{ 0, 0 };
        for (0..L.n) |r| {
            const h = headOf(&offs, @intCast(L.row_id[r]));
            heads_off += @intFromBool(h != L.head_id[r]);
            var out: [row_dim]u16 = undefined;
            decodeRow(f.row(i, r), L.bias, @intCast(L.head_id[r]), &out);
            for (out, L.cuda[r * row_dim ..][0..row_dim]) |x, y| words_off += @intFromBool(x != y);
            for ([_]Fault{ .wrap, .head }, 0..) |fl, k| {
                fault = fl;
                decodeRow(f.row(i, r), L.bias, @intCast(L.head_id[r]), &out);
                fault = .none;
                for (out, L.cuda[r * row_dim ..][0..row_dim]) |x, y| red[k] += @intFromBool(x != y);
            }
        }
        std.debug.print("hy4f engram trellis fixture layer {d}: {d} rows, {d}/{d} words differ from exllamav3's CUDA decode, {d} heads off; red wrap {d} words, red head {d} words\n", .{ l, L.n, words_off, L.n * row_dim, heads_off, red[0], red[1] });
        try testing.expectEqual(@as(usize, 0), words_off);
        try testing.expectEqual(@as(usize, 0), heads_off);
        try testing.expect(red[0] > 0 and red[1] > 0);
    }
    // the tables' hash parameters are hy4f's own: the multipliers NumPy draws for config ids 2, 12, 22, 32 over the
    // pack's token map, the config's moduli for ids 2 and 32 (testdata/hash_vectors.json), offsets their running sum
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const V = struct { mults: std.json.Value, moduli: std.json.Value };
    const v = try std.json.parseFromSliceLeaky(V, arena.allocator(), @embedFile("testdata/hash_vectors.json"), .{ .ignore_unknown_fields = true });
    for (CudaFixture.layers, 0..) |l, i| {
        var nb: [8]u8 = undefined;
        const id = try std.fmt.bufPrint(&nb, "{d}", .{l + 1});
        const want = v.mults.object.get(id).?.array.items;
        try testing.expectEqual(want.len, f.layer[i].mult.len);
        for (want, f.layer[i].mult) |w, m| try testing.expectEqual(w.integer, m);
        var sum: i64 = 0;
        for (f.layer[i].sizes, f.layer[i].offsets) |sz, o| {
            try testing.expectEqual(sum, o);
            sum += sz;
        }
        if (v.moduli.object.get(id)) |mods| {
            for (mods.array.items, f.layer[i].sizes) |w, sz| try testing.expectEqual(w.integer, sz);
        }
    }
}
