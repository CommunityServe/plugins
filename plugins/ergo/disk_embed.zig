//! `tok_embeddings.weight` read straight from the pack's safetensors shard with `pread`, so the table never sits in wired
//! GPU memory. MLX-free and std-only: the pack is untrusted, so every name, offset and size read from its files is
//! checked here and the tests below run without the kit.
//!
//! - The shard's name comes from the pack's `model.safetensors.index.json`: a plain file name in the pack's folder (no
//!   separator, no NUL, no `.` or `..`, `.safetensors`), never a path. When the index exists it decides alone: a bad
//!   name, an unusable shard or no entry gives `null`, and `top.safetensors` / `model.safetensors` are tried only for a
//!   pack with no index.
//! - Every file opens relative to the pack's folder with `O_NOFOLLOW | O_NONBLOCK` and must be a regular file
//!   (`fstat`), so a symlink does not leave the folder and a FIFO does not block the load.
//! - The tensor must be F32 or BF16 of exactly `[vocab, hidden]`, and its bytes must lie inside the file.

const std = @import("std");

const max_json_bytes: u64 = 64 * 1024 * 1024;
const tensor_name = "tok_embeddings.weight";
const index_name = "model.safetensors.index.json";
const unindexed_shards = [_][]const u8{ "top.safetensors", "model.safetensors" };

pub const DiskEmbed = struct {
    fd: std.c.fd_t = -1,
    base_off: u64 = 0,
    vocab: u32 = 0,
    hidden: u32 = 0,
    is_bf16: bool = false,

    pub fn close(d: *DiskEmbed) void {
        if (d.fd >= 0) {
            _ = std.c.close(d.fd);
            d.fd = -1;
        }
    }

    /// `null` when the pack has no usable `tok_embeddings.weight` shard (the caller loads the table through the
    /// weight source instead). An error only for an allocation or a read that failed after the file opened.
    pub fn open(a: std.mem.Allocator, model_dir: []const u8, vocab: u32, hidden: u32) !?DiskEmbed {
        if (model_dir.len == 0 or vocab == 0 or hidden == 0) return null;
        if (std.mem.indexOfScalar(u8, model_dir, 0) != null) return null;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const al = arena.allocator();

        const dir_path = try al.dupeSentinel(u8, model_dir, 0);
        const dir_fd = std.c.open(dir_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECTORY = true }, @as(std.c.mode_t, 0));
        if (dir_fd < 0) return null;
        defer _ = std.c.close(dir_fd);

        switch (try readIndex(al, dir_fd)) {
            .unusable => return null,
            .shard => |name| return openShard(al, dir_fd, name, vocab, hidden),
            .absent => for (unindexed_shards) |name| {
                if (try openShard(al, dir_fd, name, vocab, hidden)) |d| return d;
            },
        }
        return null;
    }

    fn openShard(al: std.mem.Allocator, dir_fd: std.c.fd_t, name: []const u8, vocab: u32, hidden: u32) !?DiskEmbed {
        if (!isPlainShardName(name)) return null;
        const f = openRegular(al, dir_fd, name) catch return null;
        errdefer _ = std.c.close(f.fd);
        const l = (try layoutOfShard(al, f.fd, f.size, vocab, hidden)) orelse {
            _ = std.c.close(f.fd);
            return null;
        };
        return .{ .fd = f.fd, .base_off = l.base_off, .vocab = vocab, .hidden = hidden, .is_bf16 = l.is_bf16 };
    }

    pub fn readRowF32(d: *const DiskEmbed, tok: u32, dst: []f32) !void {
        if (tok >= d.vocab or dst.len != d.hidden) return error.InvalidTokenId;
        const h: u64 = d.hidden;
        if (!d.is_bf16) {
            try preadAll(d.fd, std.mem.sliceAsBytes(dst), d.base_off + @as(u64, tok) * h * 4);
            return;
        }
        var raw: [1024]u16 = undefined;
        var done: usize = 0;
        while (done < dst.len) {
            const n = @min(raw.len, dst.len - done);
            const off = d.base_off + (@as(u64, tok) * h + done) * 2;
            try preadAll(d.fd, std.mem.sliceAsBytes(raw[0..n]), off);
            for (raw[0..n], dst[done..][0..n]) |b16, *f| f.* = @bitCast(@as(u32, b16) << 16);
            done += n;
        }
    }
};

/// A single file name in the pack's folder: not empty, no `/`, `\`, NUL, not `.` or `..`, ends in `.safetensors`.
pub fn isPlainShardName(name: []const u8) bool {
    if (name.len == 0 or name.len > 255) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |c| if (c == '/' or c == '\\' or c == 0) return false;
    return std.mem.endsWith(u8, name, ".safetensors");
}

/// The shard `weight_map` names for `tok_embeddings.weight`, or null (not JSON, no map, no entry, not a string).
fn indexedShard(a: std.mem.Allocator, buf: []const u8) ?[]const u8 {
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, buf, .{}) catch return null;
    if (root != .object) return null;
    const wm = root.object.get("weight_map") orelse return null;
    if (wm != .object) return null;
    const v = wm.object.get(tensor_name) orelse return null;
    return if (v == .string) v.string else null;
}

const Opened = struct { fd: std.c.fd_t, size: u64 };

const OpenError = error{ NotFound, Refused };

/// `name` under `dir_fd` as a regular file: refuses a symlink (`O_NOFOLLOW`), never blocks on a FIFO (`O_NONBLOCK`).
/// Closes what it opened when the file is no regular file.
fn openRegular(a: std.mem.Allocator, dir_fd: std.c.fd_t, name: []const u8) OpenError!Opened {
    const z = a.dupeSentinel(u8, name, 0) catch return error.Refused;
    const fd = std.c.openat(dir_fd, z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return if (std.c._errno().* == @backingInt(std.posix.E.NOENT)) error.NotFound else error.Refused;
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or !std.c.S.ISREG(st.mode) or st.size < 0) {
        _ = std.c.close(fd);
        return error.Refused;
    }
    return .{ .fd = fd, .size = @intCast(st.size) };
}

/// What the pack's `model.safetensors.index.json` says. Once the file exists the index decides: a hostile, unreadable
/// or silent index is `unusable`, and the unindexed shard names are never tried.
const Index = union(enum) { absent, unusable, shard: []const u8 };

fn readIndex(a: std.mem.Allocator, dir_fd: std.c.fd_t) !Index {
    const f = openRegular(a, dir_fd, index_name) catch |e| return if (e == error.NotFound) .absent else .unusable;
    defer _ = std.c.close(f.fd);
    if (f.size == 0 or f.size > max_json_bytes) return .unusable;
    const buf = try a.alloc(u8, @intCast(f.size));
    preadAll(f.fd, buf, 0) catch return .unusable;
    const shard = indexedShard(a, buf) orelse return .unusable;
    return .{ .shard = shard };
}

pub const Layout = struct { base_off: u64, is_bf16: bool };

/// Reads the header of the open shard and checks `layoutOf`; null when the shard does not hold a usable table.
fn layoutOfShard(a: std.mem.Allocator, fd: std.c.fd_t, file_size: u64, vocab: u32, hidden: u32) !?Layout {
    if (file_size < 8) return null;
    var len_bytes: [8]u8 = undefined;
    preadAll(fd, &len_bytes, 0) catch return null;
    const hdr_len = std.mem.readInt(u64, &len_bytes, .little);
    if (hdr_len == 0 or hdr_len > max_json_bytes or hdr_len > file_size - 8) return null;
    const hdr = try a.alloc(u8, @intCast(hdr_len));
    preadAll(fd, hdr, 8) catch return null;
    return layoutOf(a, hdr, file_size, vocab, hidden);
}

/// The table's place in a shard of `file_size` bytes whose JSON header is `hdr`: the header's `tok_embeddings.weight`
/// is F32 or BF16 of shape `[vocab, hidden]`, its `data_offsets` span exactly that many bytes and end inside the file.
pub fn layoutOf(a: std.mem.Allocator, hdr: []const u8, file_size: u64, vocab: u32, hidden: u32) ?Layout {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, hdr, .{}) catch return null;
    if (parsed != .object) return null;
    const entry = parsed.object.get(tensor_name) orelse return null;
    if (entry != .object) return null;
    const dt = entry.object.get("dtype") orelse return null;
    if (dt != .string) return null;
    const is_bf16 = if (std.mem.eql(u8, dt.string, "F32")) false else if (std.mem.eql(u8, dt.string, "BF16")) true else return null;

    const shape = entry.object.get("shape") orelse return null;
    if (shape != .array or shape.array.items.len != 2) return null;
    if (jsonU64(shape.array.items[0]) != vocab or jsonU64(shape.array.items[1]) != hidden) return null;

    const offs = entry.object.get("data_offsets") orelse return null;
    if (offs != .array or offs.array.items.len != 2) return null;
    const s_off = jsonU64(offs.array.items[0]) orelse return null;
    const e_off = jsonU64(offs.array.items[1]) orelse return null;
    const elem_b: u64 = if (is_bf16) 2 else 4;
    const cells = std.math.mul(u64, vocab, hidden) catch return null;
    const expected = std.math.mul(u64, cells, elem_b) catch return null;
    if (e_off <= s_off or e_off - s_off != expected) return null;

    const hdr_end = std.math.add(u64, 8, hdr.len) catch return null;
    const base = std.math.add(u64, hdr_end, s_off) catch return null;
    const data_end = std.math.add(u64, base, expected) catch return null;
    if (data_end > file_size or data_end > std.math.maxInt(i64)) return null;
    return .{ .base_off = base, .is_bf16 = is_bf16 };
}

fn jsonU64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) !void {
    if (off > std.math.maxInt(i64) or dst.len > std.math.maxInt(i64) - off) return error.DiskEmbedReadFailed;
    var got: usize = 0;
    while (got < dst.len) {
        const n = std.c.pread(fd, dst[got..].ptr, dst.len - got, @intCast(off + got));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.posix.E.INTR)) continue;
            return error.DiskEmbedReadFailed;
        }
        if (n == 0) return error.DiskEmbedEof;
        got += @intCast(n);
    }
}

// ── tests (no kit, no model) ──

const testing = std.testing;

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

/// A safetensors file's bytes: the 8-byte header length, `header` (its JSON), then `data`.
fn shardBytes(a: std.mem.Allocator, header: []const u8, data: []const u8) ![]u8 {
    const out = try a.alloc(u8, 8 + header.len + data.len);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    @memcpy(out[8 + header.len ..], data);
    return out;
}

fn writeFile(dir: std.Io.Dir, name: []const u8, bytes: []const u8) !void {
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = bytes });
}

fn dirPath(a: std.mem.Allocator, t: *testing.TmpDir) ![]u8 {
    return t.dir.realPathFileAlloc(testing.io, ".", a);
}

test "disk embed: a plain shard name is one file name ending in .safetensors" {
    try testing.expect(isPlainShardName("model-00001-of-00009.safetensors"));
    try testing.expect(isPlainShardName("top.safetensors"));
    try testing.expect(!isPlainShardName(""));
    try testing.expect(!isPlainShardName(".."));
    try testing.expect(!isPlainShardName("../../other/model.safetensors"));
    try testing.expect(!isPlainShardName("sub/top.safetensors"));
    try testing.expect(!isPlainShardName("sub\\top.safetensors"));
    try testing.expect(!isPlainShardName("/etc/passwd"));
    try testing.expect(!isPlainShardName("secret\x00.safetensors"));
    try testing.expect(!isPlainShardName("top.bin"));
    var long: [262]u8 = undefined;
    @memset(long[0..250], 'a');
    @memcpy(long[250..], ".safetensors");
    try testing.expect(!isPlainShardName(&long));
}

test "disk embed: the header must give F32 or BF16 of exactly [vocab, hidden] inside the file" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]}}";
    const l = layoutOf(a, ok, 8 + ok.len + 128, 4, 8).?;
    try testing.expectEqual(@as(u64, 8 + ok.len), l.base_off);
    try testing.expect(!l.is_bf16);

    // BF16 at an offset
    const bf = "{\"tok_embeddings.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[16,80]}}";
    const lb = layoutOf(a, bf, 8 + bf.len + 80, 4, 8).?;
    try testing.expectEqual(@as(u64, 8 + bf.len + 16), lb.base_off);
    try testing.expect(lb.is_bf16);

    // the file is shorter than the offsets claim
    try testing.expect(layoutOf(a, ok, 8 + ok.len + 127, 4, 8) == null);
    // the shape is not [vocab, hidden], whatever the byte count
    try testing.expect(layoutOf(a, ok, 8 + ok.len + 128, 8, 4) == null);
    try testing.expect(layoutOf(a, ok, 8 + ok.len + 128, 2, 16) == null);
    const flat = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[0,128]}}";
    try testing.expect(layoutOf(a, flat, 8 + flat.len + 128, 4, 8) == null);
    // the offsets span other than vocab * hidden * element size
    const wrong = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,64]}}";
    try testing.expect(layoutOf(a, wrong, 8 + wrong.len + 128, 4, 8) == null);
    // another dtype
    const f16_hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F16\",\"shape\":[4,8],\"data_offsets\":[0,64]}}";
    try testing.expect(layoutOf(a, f16_hdr, 8 + f16_hdr.len + 128, 4, 8) == null);
    // no entry, entry not an object, not JSON
    try testing.expect(layoutOf(a, "{}", 1024, 4, 8) == null);
    try testing.expect(layoutOf(a, "{\"tok_embeddings.weight\":1}", 1024, 4, 8) == null);
    try testing.expect(layoutOf(a, "not json", 1024, 4, 8) == null);
}

test "disk embed: offsets near the top of i64 are refused, not wrapped" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 33554432 = 4096 * 2048 * 4 / 1, spanned by offsets whose sum with the header leaves i64
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1024,8192],\"data_offsets\":[9223372036821221375,9223372036854775807]}}";
    try testing.expect(layoutOf(a, hdr, std.math.maxInt(u64), 1024, 8192) == null);
    const neg = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[-8,0]}}";
    try testing.expect(layoutOf(a, neg, 4096, 1, 2) == null);
    // a count past i64 parses as a number string, not an integer
    const big = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,18446744073709551615]}}";
    try testing.expect(layoutOf(a, big, 4096, 1, 2) == null);
    var row: [2]f32 = undefined;
    const d: DiskEmbed = .{ .fd = -1, .base_off = std.math.maxInt(i64) - 4, .vocab = 1, .hidden = 2 };
    try testing.expectError(error.DiskEmbedReadFailed, d.readRowF32(0, &row));
}

test "disk embed: reads rows of an F32 and a BF16 table, and refuses a token past the vocabulary" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var f32s: [4 * 8]f32 = undefined;
    for (&f32s, 0..) |*f, i| f.* = @floatFromInt(i);
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]}}";
    try writeFile(t.dir, "top.safetensors", try shardBytes(a, hdr, std.mem.sliceAsBytes(&f32s)));

    var d = (try DiskEmbed.open(a, try dirPath(a, &t), 4, 8)).?;
    defer d.close();
    var row: [8]f32 = undefined;
    try d.readRowF32(2, &row);
    try testing.expectEqual(@as(f32, 16), row[0]);
    try testing.expectEqual(@as(f32, 23), row[7]);
    try testing.expectError(error.InvalidTokenId, d.readRowF32(4, &row));
    var short: [7]f32 = undefined;
    try testing.expectError(error.InvalidTokenId, d.readRowF32(0, &short));

    // BF16: a row wider than the read chunk
    var t2 = testing.tmpDir(.{});
    defer t2.cleanup();
    const H = 2500;
    const bf = try a.alloc(u16, 2 * H);
    for (bf, 0..) |*b, i| b.* = @intCast((@as(u32, @bitCast(@as(f32, @floatFromInt(i % 100)))) >> 16));
    const hdr_bf = try std.fmt.allocPrint(a, "{{\"tok_embeddings.weight\":{{\"dtype\":\"BF16\",\"shape\":[2,{d}],\"data_offsets\":[0,{d}]}}}}", .{ H, 2 * H * 2 });
    try writeFile(t2.dir, "model.safetensors", try shardBytes(a, hdr_bf, std.mem.sliceAsBytes(bf)));
    var d2 = (try DiskEmbed.open(a, try dirPath(a, &t2), 2, H)).?;
    defer d2.close();
    const big = try a.alloc(f32, H);
    try d2.readRowF32(1, big);
    try testing.expectEqual(@as(f32, @floatFromInt((H + 0) % 100)), big[0]);
    try testing.expectEqual(@as(f32, @floatFromInt((H + 2049) % 100)), big[2049]);
    try testing.expectEqual(@as(f32, @floatFromInt((2 * H - 1) % 100)), big[H - 1]);
}

test "disk embed: the index's shard name cannot leave the pack's folder" {
    var outer = testing.tmpDir(.{});
    defer outer.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}";
    const shard = try shardBytes(a, hdr, &std.mem.zeroes([8]u8));
    try writeFile(outer.dir, "other.safetensors", shard);
    try outer.dir.createDir(testing.io, "pack", .default_dir);
    var pack = try outer.dir.openDir(testing.io, "pack", .{});
    defer pack.close(testing.io);
    const path = try std.fmt.allocPrint(a, "{s}/pack", .{try dirPath(a, &outer)});

    try writeFile(pack, "model.safetensors.index.json", "{\"weight_map\":{\"tok_embeddings.weight\":\"../other.safetensors\"}}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
    try writeFile(pack, "model.safetensors.index.json", "{\"weight_map\":{\"tok_embeddings.weight\":\"/etc/hosts\"}}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
    try writeFile(pack, "model.safetensors.index.json", "{\"weight_map\":{\"tok_embeddings.weight\":\"..\"}}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);

    // a plain name in the folder is taken
    try writeFile(pack, "shard-1.safetensors", shard);
    try writeFile(pack, "model.safetensors.index.json", "{\"weight_map\":{\"tok_embeddings.weight\":\"shard-1.safetensors\"}}");
    var d = (try DiskEmbed.open(a, path, 1, 2)).?;
    d.close();
}

test "disk embed: a symlink is not followed and a FIFO does not block the load" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}";
    const shard = try shardBytes(a, hdr, &std.mem.zeroes([8]u8));
    try t.dir.createDir(testing.io, "elsewhere", .default_dir);
    var elsewhere = try t.dir.openDir(testing.io, "elsewhere", .{});
    defer elsewhere.close(testing.io);
    try writeFile(elsewhere, "real.safetensors", shard);
    try t.dir.createDir(testing.io, "pack", .default_dir);
    const base = try dirPath(a, &t);
    const pack_path = try std.fmt.allocPrint(a, "{s}/pack", .{base});

    // top.safetensors is a symlink out of the folder
    const target = try std.fmt.allocPrintSentinel(a, "{s}/elsewhere/real.safetensors", .{base}, 0);
    const link = try std.fmt.allocPrintSentinel(a, "{s}/top.safetensors", .{pack_path}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(target, link));
    try testing.expect(try DiskEmbed.open(a, pack_path, 1, 2) == null);

    // model.safetensors is a FIFO: no read, no block
    const fifo = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{pack_path}, 0);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo, 0o600));
    try testing.expect(try DiskEmbed.open(a, pack_path, 1, 2) == null);
}

/// How many descriptors the process has open.
fn openFds() usize {
    var n: usize = 0;
    var fd: std.c.fd_t = 0;
    while (fd < 512) : (fd += 1) {
        if (std.c.fcntl(fd, std.c.F.GETFD) != -1) n += 1;
    }
    return n;
}

test "disk embed: a rejected shard closes its descriptor" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hdr = "{\"other\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    try writeFile(t.dir, "top.safetensors", try shardBytes(a, hdr, &std.mem.zeroes([4]u8)));
    try writeFile(t.dir, "model.safetensors", "\x00\x00\x00\x00\x00\x00\x00\x00");
    const path = try dirPath(a, &t);
    // a descriptor that leaked would be the next one `open` hands out: probe before and after
    const before = openFds();
    for (0..8) |_| try testing.expect(try DiskEmbed.open(a, path, 4, 8) == null);
    try testing.expectEqual(before, openFds());
}

test "disk embed: an index that names the table decides alone, an unrelated top.safetensors is never read" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try dirPath(a, &t);

    const f32_hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}";
    const f16_hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F16\",\"shape\":[1,2],\"data_offsets\":[0,4]}}";
    try writeFile(t.dir, "top.safetensors", try shardBytes(a, f32_hdr, &std.mem.zeroes([8]u8)));
    try writeFile(t.dir, "model.safetensors", try shardBytes(a, f32_hdr, &std.mem.zeroes([8]u8)));
    try writeFile(t.dir, "shard-1.safetensors", try shardBytes(a, f16_hdr, &std.mem.zeroes([4]u8)));

    // the index picks an F16 table the disk reader cannot use: null, not the F32 file beside it
    try writeFile(t.dir, "model.safetensors.index.json", "{\"weight_map\":{\"tok_embeddings.weight\":\"shard-1.safetensors\"}}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);

    // the index names a shard that is not there
    try writeFile(t.dir, "model.safetensors.index.json", "{\"weight_map\":{\"tok_embeddings.weight\":\"gone.safetensors\"}}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);

    // an index with no entry for the table, or no JSON, or no weight_map
    try writeFile(t.dir, "model.safetensors.index.json", "{\"weight_map\":{\"lm_head.weight\":\"top.safetensors\"}}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
    try writeFile(t.dir, "model.safetensors.index.json", "not json");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
    try writeFile(t.dir, "model.safetensors.index.json", "{}");
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);

    // no index: the unindexed files are the single-file layout
    try t.dir.deleteFile(testing.io, "model.safetensors.index.json");
    var d = (try DiskEmbed.open(a, path, 1, 2)).?;
    d.close();
}

test "disk embed: a hostile index path does not fall through to the unindexed shards" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try dirPath(a, &t);
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}";
    try writeFile(t.dir, "top.safetensors", try shardBytes(a, hdr, &std.mem.zeroes([8]u8)));
    try writeFile(t.dir, "model.safetensors", try shardBytes(a, hdr, &std.mem.zeroes([8]u8)));

    const hostile = [_][]const u8{ "../other.safetensors", "/etc/hosts", "sub/top.safetensors", "..", "top.bin", "a\\u0000b.safetensors" };
    for (hostile) |name| {
        const index = try std.fmt.allocPrint(a, "{{\"weight_map\":{{\"tok_embeddings.weight\":\"{s}\"}}}}", .{name});
        try writeFile(t.dir, "model.safetensors.index.json", index);
        try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
    }

    // the index itself a symlink: refused, and the unindexed shards stay unread
    try t.dir.deleteFile(testing.io, "model.safetensors.index.json");
    const target = try std.fmt.allocPrintSentinel(a, "{s}/top.safetensors", .{path}, 0);
    const link = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors.index.json", .{path}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(target, link));
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
}

test "disk embed: a table whose byte count overflows u64 is refused, not wrapped" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // (2^31 + 1) * 2^31 * 4 wraps u64 to 2^33, exactly the span these offsets claim
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[2147483649,2147483648],\"data_offsets\":[0,8589934592]}}";
    try testing.expect(layoutOf(a, hdr, std.math.maxInt(u64), (1 << 31) + 1, 1 << 31) == null);
    // 2^31 * 2^31 * 4 wraps to 0, which the span check already refuses
    const zero = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[2147483648,2147483648],\"data_offsets\":[0,4]}}";
    try testing.expect(layoutOf(a, zero, std.math.maxInt(u64), 1 << 31, 1 << 31) == null);
}

test "disk embed: a model dir with an embedded NUL is refused" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hdr = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}";
    try writeFile(t.dir, "top.safetensors", try shardBytes(a, hdr, &std.mem.zeroes([8]u8)));
    const path = try std.fmt.allocPrint(a, "{s}\x00/ignored", .{try dirPath(a, &t)});
    try testing.expect(try DiskEmbed.open(a, path, 1, 2) == null);
}

test "disk embed: an allocation that fails after the shard opened closes its descriptor" {
    var t = testing.tmpDir(.{});
    defer t.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const json = "{\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}}";
    const hdr = try a.alloc(u8, 8192);
    @memset(hdr, ' ');
    @memcpy(hdr[0..json.len], json);
    try writeFile(t.dir, "top.safetensors", try shardBytes(a, hdr, &std.mem.zeroes([8]u8)));
    const path = try dirPath(a, &t);

    const before = openFds();
    var fail_at: usize = 0;
    while (fail_at < 24) : (fail_at += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_at });
        const opened = DiskEmbed.open(failing.allocator(), path, 1, 2) catch null;
        if (opened) |d| {
            var owned = d;
            owned.close();
        }
        try testing.expectEqual(before, openFds());
    }
}
