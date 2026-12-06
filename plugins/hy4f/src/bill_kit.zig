//! The memory arithmetic hy4f's bill and forward share, kept in the plugin so it builds on a stock mlx-serve kit: MLX's
//! allocation size of one buffer (`mlxAllocBytes`), a KV layer's row bytes at a store (`KvStore`, `kvLayerRowBytes`,
//! `kvLayerBytes`), the pack's activation dtype (`actDtype`), the block rule the kept group keys grow by
//! (`blockStoreRows`), and a walk of the pack's safetensors headers (`PackVisitor`) that hands each tensor the load keeps
//! with its stored dtype, element count and bytes at MLX's allocation size (`StoredTensor`).
//! copied_from: ddalcu/mlx-serve PR 1344 (davidtai:hy4f-settle-native-round at 3ad7a395d): src/sdk/bill/alloc.zig
//! (`actBytes`, `page_bytes`, `mlxAllocBytes`, `KvStore`, `affine_group`, `sideRows`, `kvLayerRowBytes`, `kvLayerBytes`),
//! src/sdk/config/json.zig (`actDtype`), src/sdk/kv/cache.zig (`KVCache.blockStoreRows`, `store_block_rows`,
//! `store_block_slack`), src/sdk/bill/resident.zig (`PackHeaders`, `Diag`, `readPackHeaders`, `readHeader`, `Keep`,
//! `forEachTensor`, `PackVisitor`) and src/abi/plugin.zig (`StoredTensor`, `TensorVisitor`); and mlx-serve main
//! (cb04d5607) src/sdk/weights/load.zig (`indexOwners`) and src/sdk/weights/resident.zig (`indexShardSet`). Edits:
//! the Metal allocator's rule only (no CUDA arm, no shared backend switch); `KvStore.withScales` dropped; plain Zig
//! structs in place of the ABI's extern ones (no `size` field); the index read here in place of the kit's weights
//! loader, owned by the walk's arena; `actDtype` over `std.json.ObjectMap`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;

// ── MLX's allocation size ──

/// The bytes of one element of the activation dtype `d`: 4 for f32, 2 for f16 and bf16 (and unset).
pub fn actBytes(d: abi.DType) u8 {
    return if (d == .f32) 4 else 2;
}

/// `vm_page_size` on Apple silicon: the unit MLX rounds a buffer past one page up to.
pub const page_bytes: u64 = 16 * 1024;

/// The length MLX's Metal allocator gives a fresh buffer of `n` bytes, which is what `active_memory` counts for it: none
/// for an empty array, `n` up to one page (a heap buffer below 256 B, a device buffer of its own length above), and `n`
/// rounded up to whole pages past one page. A buffer MLX reuses from its cache may be longer.
pub fn mlxAllocBytes(n: u64) u64 {
    if (n <= page_bytes) return n;
    return ((n - 1) / page_bytes + 1) *| page_bytes;
}

/// What one layer's K and V buffers store: `bits` 0 = dense rows of `elem_bytes` each, or 4 or 8 = the engine's affine
/// scheme, a packed buffer and a scale and a bias buffer per side, one pair every `affine_group` elements.
pub const KvStore = struct {
    bits: u8 = 0,
    elem_bytes: u8 = 2,

    /// The store at a KV width (0 = the activation dtype, 32 = f32, 8 or 4 = affine) for a pack whose activation dtype
    /// is `act`: its elements, and an affine store's scales and biases, are that dtype's.
    pub fn atShapeBits(bits: u8, act: abi.DType) KvStore {
        return switch (bits) {
            0, 16 => .{ .elem_bytes = actBytes(act) },
            32 => .{ .elem_bytes = 4 },
            else => .{ .bits = bits, .elem_bytes = actBytes(act) },
        };
    }
};

/// The engine's affine KV group.
pub const affine_group: u64 = 64;

/// The row bytes of each buffer one side (K or V) of a layer keeps, `heads` heads of width `dim`: one buffer dense;
/// packed, scales and biases affine.
fn sideRows(heads: u64, dim: u64, store: KvStore) [3]u64 {
    if (store.bits == 0) return .{ heads * dim * store.elem_bytes, 0, 0 };
    const pair = heads * ((dim + affine_group - 1) / affine_group);
    return .{ heads * dim * store.bits / 8, pair * store.elem_bytes, pair * store.elem_bytes };
}

/// The bytes one row adds to a layer's own K and V buffers. Not rounded: a rate is not a buffer.
pub fn kvLayerRowBytes(heads: u64, k_dim: u64, v_dim: u64, store: KvStore) u64 {
    var sum: u64 = 0;
    for (sideRows(heads, k_dim, store) ++ sideRows(heads, v_dim, store)) |r| sum += r;
    return sum;
}

/// The bytes MLX allocates for a layer's own K and V buffers at `rows` rows of capacity: each buffer through
/// `mlxAllocBytes`.
pub fn kvLayerBytes(heads: u64, k_dim: u64, v_dim: u64, rows: u64, store: KvStore) u64 {
    var sum: u64 = 0;
    for (sideRows(heads, k_dim, store) ++ sideRows(heads, v_dim, store)) |r| sum +|= mlxAllocBytes(rows *| r);
    return sum;
}

// ── the pack's activation dtype ──

/// The pack's activation dtype: `torch_dtype` (or `dtype`) of `cfg`, else of `root` (a nested text config names it
/// either place); bf16 when neither names one it knows.
pub fn actDtype(root: std.json.ObjectMap, cfg: std.json.ObjectMap) abi.DType {
    for ([_]std.json.ObjectMap{ cfg, root }) |o| for ([_][]const u8{ "torch_dtype", "dtype" }) |k| {
        const v = o.get(k) orelse continue;
        if (v != .string) continue;
        if (std.mem.eql(u8, v.string, "float32")) return .f32;
        if (std.mem.eql(u8, v.string, "float16")) return .f16;
        if (std.mem.eql(u8, v.string, "bfloat16")) return .bf16;
    };
    return .bf16;
}

// ── the kept group keys' block rule ──

/// The rows of a store that grows in whole blocks (`store_block_rows`) with `store_block_slack` rows of headroom past its
/// `units` written rows: the count the indexed layers' kept group keys hold (`model.growGroupKeys`), which the bill
/// prices by this same rule. Grown in its own step before the forward, never inside one.
pub fn blockStoreRows(units: u64) u64 {
    return (units + store_block_slack + store_block_rows - 1) / store_block_rows * store_block_rows;
}

pub const store_block_rows: u64 = 1024;
pub const store_block_slack: u64 = 512;

// ── the pack's tensors as stored ──

/// One tensor of the pack as stored: its name, its safetensors dtype ("F16", "BF16", "F32", "U32", "U8", ...), its
/// element count, its bytes once loaded as one buffer at MLX's allocation size, and the file under the pack holding it.
pub const StoredTensor = struct {
    name: abi.Str = .{},
    dtype: abi.Str = .{},
    elements: u64 = 0,
    bytes: u64 = 0,
    file: abi.Str = .{},
};

/// A reader of a pack's tensors: calls `each(user, &t)` for every tensor the load keeps of the shards the pack's index
/// names and of the files `extra` names (paths under the pack, such as the drafter's own `.safetensors`), each in the
/// file the index gives it; `each` returning false stops the walk. Refuses by name a file it cannot read.
pub const TensorVisitor = struct {
    ctx: ?*anyopaque = null,
    visit: *const fn (ctx: ?*anyopaque, extra: []const []const u8, user: ?*anyopaque, each: *const fn (user: ?*anyopaque, t: *const StoredTensor) bool) abi.Verdict,
};

/// The index a sharded pack carries.
pub const index_file = "model.safetensors.index.json";

/// One shard's safetensors header: the shard's name in the pack and its JSON.
pub const Header = struct { shard: []const u8, json: []const u8 };

/// Tensor name -> the shard the index places it in.
pub const Owners = std.StringHashMapUnmanaged([]const u8);

/// The headers of the shards a pack's index names (every `*.safetensors` without an index), and the shard the index
/// gives each tensor, read once by `readPackHeaders`.
pub const PackHeaders = struct {
    arena: std.heap.ArenaAllocator,
    headers: []const Header = &.{},
    /// null = no index (each shard's own tensors count).
    owners: ?Owners = null,

    pub fn deinit(self: *PackHeaders) void {
        self.arena.deinit();
    }
};

/// The longest header a shard may carry.
const max_header_bytes: u64 = 64 * 1024 * 1024;

/// Why `readPackHeaders` failed, by file: the name of the file it could not read.
pub const Diag = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn name(d: *const Diag) []const u8 {
        return d.buf[0..d.len];
    }
    fn set(d: *Diag, n: []const u8) void {
        d.len = @min(n.len, d.buf.len);
        @memcpy(d.buf[0..d.len], n[0..d.len]);
    }
};

/// The index's tensor -> shard map, and the shards it names that are on disk (in the arena `a`); null without an index,
/// or with one none of whose shards is on disk (a re-sharded pack's stale index: the directory is then the set).
fn readIndex(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir) ?struct { owners: Owners, shards: []const []const u8 } {
    const raw = dir.readFileAlloc(io, index_file, a, .limited(64 * 1024 * 1024)) catch return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return null;
    if (parsed != .object) return null;
    const wm = parsed.object.get("weight_map") orelse return null;
    if (wm != .object) return null;
    var owners: Owners = .empty;
    var shards: std.ArrayList([]const u8) = .empty;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var it = wm.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string) continue;
        const shard = e.value_ptr.string;
        // An owner shard that is not on disk claims nothing.
        const present = if (dir.statFile(io, shard, .{})) |_| true else |_| false;
        if (present) owners.put(a, e.key_ptr.*, shard) catch return null;
        if (seen.contains(shard)) continue;
        seen.put(a, shard, {}) catch return null;
        shards.append(a, shard) catch return null;
    }
    if (owners.count() == 0 and shards.items.len > 0) return null;
    return .{ .owners = owners, .shards = shards.items };
}

/// Reads the safetensors headers of the shards `model_dir`'s index names (every `*.safetensors` without one) and of the
/// files `extra` names (paths under the pack). A file the index or `extra` names that is missing or unreadable is an
/// error, its name in `diag`: never skipped.
pub fn readPackHeaders(io: std.Io, gpa: std.mem.Allocator, model_dir: []const u8, extra: []const []const u8, diag: ?*Diag) !PackHeaders {
    var out: PackHeaders = .{ .arena = .init(gpa) };
    errdefer out.deinit();
    const a = out.arena.allocator();
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    if (readIndex(io, a, dir)) |ix| {
        out.owners = ix.owners;
        try names.appendSlice(a, ix.shards);
    } else {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (std.mem.endsWith(u8, entry.name, ".safetensors")) try names.append(a, try a.dupe(u8, entry.name));
        }
    }
    for (extra) |e| try names.append(a, try a.dupe(u8, e));
    var list: std.ArrayList(Header) = .empty;
    for (names.items) |name| {
        const json = readHeader(io, a, dir, name) catch |e| {
            if (diag) |d| d.set(name);
            return switch (e) {
                error.FileNotFound => error.MissingShard,
                else => error.InvalidSafetensorsHeader,
            };
        };
        try list.append(a, .{ .shard = name, .json = json });
    }
    out.headers = try list.toOwnedSlice(a);
    return out;
}

/// One file's safetensors header JSON.
fn readHeader(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir, name: []const u8) ![]u8 {
    var file = try dir.openFile(io, name, .{});
    defer file.close(io);
    var rbuf: [8192]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    const len = try rs.interface.takeInt(u64, .little);
    if (len > max_header_bytes) return error.InvalidSafetensorsHeader;
    return rs.interface.readAlloc(a, @intCast(len));
}

/// Which tensors the load keeps: the plugin's `WeightHooks.keep_key` over its parse, or every tensor without one.
pub const Keep = struct {
    p: ?*const abi.Parsed = null,
    key: @FieldType(abi.WeightHooks, "keep_key") = null,

    fn keeps(k: Keep, name: []const u8) bool {
        const f = k.key orelse return true;
        return f(k.p.?, abi.Str.of(name));
    }
};

/// Calls `each(user, &t)` for every tensor `keep` keeps, in the shard the index gives it, with its stored dtype, element
/// count and bytes at MLX's allocation size; `each` returning false stops. A header that is not one is refused.
pub fn forEachTensor(a: std.mem.Allocator, pack: *const PackHeaders, keep: Keep, user: ?*anyopaque, each: *const fn (user: ?*anyopaque, t: *const StoredTensor) bool) !void {
    for (pack.headers) |h| {
        var parsed = std.json.parseFromSlice(std.json.Value, a, h.json, .{}) catch return error.InvalidSafetensorsHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;
        var it = parsed.value.object.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (e.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            if (pack.owners) |o| if (o.get(name)) |owner| if (!std.mem.eql(u8, owner, h.shard)) continue;
            if (!keep.keeps(name)) continue;
            const o = e.value_ptr.object;
            const offs = o.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
            if (offs != .array or offs.array.items.len != 2 or offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.InvalidSafetensorsHeader;
            const lo = offs.array.items[0].integer;
            const hi = offs.array.items[1].integer;
            if (lo < 0 or hi < lo) return error.InvalidSafetensorsHeader;
            const dtype = if (o.get("dtype")) |d| (if (d == .string) d.string else return error.InvalidSafetensorsHeader) else return error.InvalidSafetensorsHeader;
            var elements: u64 = 1;
            const shape = o.get("shape") orelse return error.InvalidSafetensorsHeader;
            if (shape != .array) return error.InvalidSafetensorsHeader;
            for (shape.array.items) |d| {
                if (d != .integer or d.integer < 0) return error.InvalidSafetensorsHeader;
                elements *|= @intCast(d.integer);
            }
            const t: StoredTensor = .{ .name = .of(name), .dtype = .of(dtype), .elements = elements, .bytes = mlxAllocBytes(@intCast(hi - lo)), .file = .of(h.shard) };
            if (!each(user, &t)) return;
        }
    }
}

/// The `TensorVisitor` over the pack at `model_dir`: the I/O and the header parse are here, the plugin's `keep_key`
/// decides which tensors it sees.
pub const PackVisitor = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    model_dir: []const u8,
    keep: Keep = .{},
    /// The refusal the last walk gave, by name.
    why: [320]u8 = undefined,

    pub fn visitor(self: *PackVisitor) TensorVisitor {
        return .{ .ctx = self, .visit = &visit };
    }

    fn visit(ctx: ?*anyopaque, extra: []const []const u8, user: ?*anyopaque, each: *const fn (user: ?*anyopaque, t: *const StoredTensor) bool) abi.Verdict {
        const self: *PackVisitor = @ptrCast(@alignCast(ctx.?));
        var diag: Diag = .{};
        var pack = readPackHeaders(self.io, self.gpa, self.model_dir, extra, &diag) catch |e| return self.refuse(e, diag.name());
        defer pack.deinit();
        forEachTensor(self.gpa, &pack, self.keep, user, each) catch |e| return self.refuse(e, "");
        return .ok;
    }

    fn refuse(self: *PackVisitor, e: anyerror, file: []const u8) abi.Verdict {
        const msg = std.fmt.bufPrint(&self.why, "the tensor visitor: {s}{s}{s}", .{ @errorName(e), if (file.len > 0) ": " else "", file }) catch "the tensor visitor: a file it could not read";
        return .{ .code = .failed, .why = abi.Str.of(msg) };
    }
};

// ── tests ──

const testing = std.testing;

test "hy4f bill kit: mlxAllocBytes: nothing for an empty array, a buffer's own length up to a page, whole pages past one" {
    try testing.expectEqual(@as(u64, 0), mlxAllocBytes(0));
    try testing.expectEqual(@as(u64, 255), mlxAllocBytes(255));
    try testing.expectEqual(@as(u64, page_bytes), mlxAllocBytes(page_bytes));
    try testing.expectEqual(@as(u64, 2 * page_bytes), mlxAllocBytes(page_bytes + 1));
}

test "hy4f bill kit: kvLayerBytes: each of a layer's K and V buffers at MLX's allocation size, dense and affine" {
    try testing.expectEqual(@as(u64, 2 * 768 * 2048), kvLayerBytes(8, 128, 128, 768, .{}));
    try testing.expectEqual(@as(u64, 4096), kvLayerRowBytes(8, 128, 128, .{}));
    try testing.expectEqual(@as(u64, 2 * (384 * 1024 + 2 * 12_288)), kvLayerBytes(8, 128, 128, 384, .{ .bits = 8 }));
    try testing.expectEqual(@as(u64, mlxAllocBytes(100 * 192 * 4) + mlxAllocBytes(100 * 128 * 4)), kvLayerBytes(1, 192, 128, 100, .atShapeBits(32, .bf16)));
    try testing.expectEqual(2 * kvLayerRowBytes(8, 128, 128, .atShapeBits(0, .bf16)), kvLayerRowBytes(8, 128, 128, .atShapeBits(0, .f32)));
}

test "hy4f bill kit: blockStoreRows: whole blocks with the slack past the written rows" {
    try testing.expectEqual(@as(u64, 1024), blockStoreRows(0));
    try testing.expectEqual(@as(u64, 1024), blockStoreRows(512));
    try testing.expectEqual(@as(u64, 2048), blockStoreRows(513));
}

/// Writes a safetensors file of `json`'s header and `data` zero bytes.
fn writeShard(dir: std.Io.Dir, name: []const u8, comptime json: []const u8, data: usize) !void {
    var buf: [8 + json.len + 64]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], json.len, .little);
    @memcpy(buf[8..][0..json.len], json);
    @memset(buf[8 + json.len ..][0..data], 0);
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = buf[0 .. 8 + json.len + data] });
}

test "hy4f bill kit: readPackHeaders: the index's shards only, plus the extra files the plugin names; a missing one by name" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    try writeShard(tmp.dir, "model-1.safetensors", json, 4);
    try writeShard(tmp.dir, "stray.safetensors", json, 4);
    try writeShard(tmp.dir, "dfly.safetensors", "{\"d\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[0,16]}}", 16);
    try tmp.dir.writeFile(io, .{ .sub_path = index_file, .data = "{\"weight_map\":{\"w\":\"model-1.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var pack = try readPackHeaders(io, testing.allocator, path, &.{"dfly.safetensors"}, null);
    defer pack.deinit();
    try testing.expectEqual(@as(usize, 2), pack.headers.len);
    try testing.expectEqualStrings("model-1.safetensors", pack.headers[0].shard);
    try testing.expectEqualStrings(json, pack.headers[0].json);
    // A shard the index names that is not on disk.
    try tmp.dir.writeFile(io, .{ .sub_path = index_file, .data = "{\"weight_map\":{\"w\":\"model-1.safetensors\",\"x\":\"model-2.safetensors\"}}" });
    var diag: Diag = .{};
    try testing.expectError(error.MissingShard, readPackHeaders(io, testing.allocator, path, &.{}, &diag));
    try testing.expectEqualStrings("model-2.safetensors", diag.name());
}
