//! Where a DeepSeek-V4.1 pack's Engram tables lie on disk: the files, their tensors and the rows a rank's cut holds.
//! copied_from: mlx-serve src/sdk/weights/engram_table.zig at 60ae12c3 (trimmed).

const std = @import("std");
const shard = @import("mlx_serve").weights.shard;
const Cut = shard.TensorCut;
const Value = std.json.Value;
const Allocator = std.mem.Allocator;

pub const rows_prefix = "mlx_serve.engram_rows.";

/// A safetensors header's cut (`TensorCut.parse`), from its `__metadata__`.
pub fn cutOf(a: Allocator, meta: Value) !Cut {
    if (meta != .object) return error.InvalidSafetensors;
    for (meta.object.values()) |v| if (v != .string) return error.InvalidSafetensors;
    const part = meta.object.get(Cut.part_key);
    const list = meta.object.get(Cut.cut_key);
    return Cut.parse(a, if (part) |v| v.string else null, if (list) |v| v.string else null);
}

/// The rows `[lo, hi)` rank `sh.rank` owns of a table of `rows`.
pub fn rowRange(sh: shard.Shard, rows: u64) [2]u64 {
    return .{ rows * sh.rank / sh.size, rows * (sh.rank + 1) / sh.size };
}

const Layout = struct {
    rows: u64,
    part: ?shard.Shard,
    cols: [3]u64 = @splat(0),
    starts: [3]u64 = @splat(0),
};

pub const Spec = struct {
    layer: u32,
    file: []const u8,
    names: []const []const u8,
    billed: bool,
    configured_rows: ?u64 = null,

    pub fn affine(self: Spec) bool {
        return self.names.len == 3;
    }

    pub fn rowKey(self: Spec, a: Allocator) ![]const u8 {
        return std.mem.concat(a, u8, &.{ rows_prefix, self.names[0] });
    }

    /// A table may share a shard with ordinary TP cuts. Its own components must be cut together.
    fn originalRows(self: Spec, a: Allocator, meta: Value, cut: Cut) !?u64 {
        const value = meta.object.get(try self.rowKey(a));
        for (self.names) |name| if (cut.names.contains(name) != (value != null)) return error.InvalidEngramCut;
        const v = value orelse return null;
        const rows = try Cut.decimal(u32, v.string);
        if (rows == 0) return error.InvalidEngramCut;
        return rows;
    }

    /// The group can assign zero rows to a rank. Only a marked cut may have an empty matrix.
    pub fn layout(self: Spec, a: Allocator, doc: Value, meta: Value, cut: Cut, payload: u64) !Layout {
        const Matrix = struct { dtype: []const u8, shape: [2]u32, data_offsets: [2]u64 };
        const original = try self.originalRows(a, meta, cut);
        var result: Layout = .{ .rows = original orelse 0, .part = if (original != null) cut.part else null };
        var ends: [3]u64 = undefined;
        for (self.names, 0..) |name, i| {
            const v = doc.object.get(name) orelse return error.EngramTableMissing;
            const m = std.json.parseFromValueLeaky(Matrix, a, v, .{ .ignore_unknown_fields = true }) catch return error.EngramTableHeader;
            const dtype = if (self.affine()) (if (i == 0) "U32" else "BF16") else (if (i == 0) "F8_E4M3" else "F8_E8M0");
            const elem: u64 = if (self.affine()) (if (i == 0) 4 else 2) else 1;
            if (!std.mem.eql(u8, m.dtype, dtype)) return error.EngramTableHeader;
            const n, const cols = m.shape;
            if (i == 0 and original == null) result.rows = n;
            if (result.rows == 0 or cols == 0 or (self.configured_rows orelse result.rows) != result.rows) return error.EngramTableSize;
            const lo, const hi = if (result.part) |p| rowRange(p, result.rows) else [2]u64{ 0, result.rows };
            const start, const end = m.data_offsets;
            if (n != hi - lo or start > end or end > payload or end - start != try std.math.mul(u64, n, elem * cols)) return error.EngramTableSize;
            for (ends[0..i], 0..) |other, j| if (start < other and result.starts[j] < end) return error.EngramTableHeader;
            result.cols[i] = cols;
            result.starts[i] = start;
            ends[i] = end;
        }
        if (self.affine()) {
            if (result.cols[2] != result.cols[1]) return error.EngramTableGeometry;
        } else if (result.cols[0] != 32 * result.cols[1]) return error.EngramTableGeometry;
        return result;
    }
};

fn layerOf(name: []const u8, comptime suffix: []const u8) ?u32 {
    const bare = shard.dsv41Name(name);
    if (!std.mem.startsWith(u8, bare, "layers.") or !std.mem.endsWith(u8, bare, suffix) or bare.len <= 7 + suffix.len) return null;
    return Cut.decimal(u32, bare[7 .. bare.len - suffix.len]) catch null;
}

fn readJson(a: Allocator, io: std.Io, dir: std.Io.Dir, file: []const u8) !Value {
    const raw = dir.readFileAlloc(io, file, a, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => return .null,
        else => return err,
    };
    return std.json.parseFromSliceLeaky(Value, a, raw, .{});
}

fn field(v: Value, name: []const u8) Value {
    return if (v == .object) v.object.get(name) orelse .null else .null;
}

/// Names and paths borrow the arena. Raw oMLX tables take precedence over indexed affine triples.
pub fn discover(a: Allocator, io: std.Io, dir: std.Io.Dir, index: ?Value) ![]const Spec {
    const cfg = try readJson(a, io, dir, "config.json");
    const raw = field(field(cfg, "omlx_deepseek_v41"), "engram_tables");
    const wm = field(index orelse try readJson(a, io, dir, "model.safetensors.index.json"), "weight_map");
    var specs: std.ArrayList(Spec) = .empty;
    if (raw == .object) {
        var it = raw.object.iterator();
        while (it.next()) |e| {
            const layer = layerOf(e.key_ptr.*, ".engram.embed") orelse continue;
            const v = e.value_ptr.*;
            if (field(v, "bits") != .null) continue;
            const file = field(v, "weight_file");
            const w = field(v, "weight_key");
            const s = field(v, "scale_key");
            const sf = field(v, "scale_file");
            if (file != .string or w != .string or s != .string) return error.EngramTableHeader;
            if (sf != .null and (sf != .string or !std.mem.eql(u8, sf.string, file.string))) return error.EngramTableSplit;
            if (std.mem.indexOf(u8, file.string, "..") != null or std.fs.path.isAbsolute(file.string)) return error.EngramTableMissing;
            var billed = std.mem.indexOfScalar(u8, file.string, '/') == null;
            if (wm == .object and wm.object.count() != 0) {
                billed = for (wm.object.values()) |f| {
                    if (f == .string and std.mem.eql(u8, f.string, file.string)) break true;
                } else false;
            }
            try specs.append(a, .{ .layer = layer, .file = file.string, .names = try a.dupe([]const u8, &.{ w.string, s.string }), .billed = billed });
        }
    }
    if (wm == .object) for (wm.object.keys()) |key| {
        const layer = layerOf(key, ".engram.embed.weight") orelse continue;
        for (specs.items) |spec| {
            if (spec.layer == layer) break;
        } else {
            const names = try a.alloc([]const u8, 3);
            var file: ?[]const u8 = null;
            for ([_][]const u8{ "weight", "scales", "biases" }, names) |part, *name| {
                name.* = try std.fmt.allocPrint(a, "layers.{d}.engram.embed.{s}", .{ layer, part });
                if (!wm.object.contains(name.*)) name.* = try std.mem.concat(a, u8, &.{ shard.dsv41_text_prefix, name.* });
                const f = field(wm, name.*);
                if (f != .string or std.mem.indexOfAny(u8, f.string, "/\\") != null) return error.EngramTableMissing;
                if (file) |prev| if (!std.mem.eql(u8, prev, f.string)) return error.EngramTableSplit;
                file = f.string;
            }
            try specs.append(a, .{ .layer = layer, .file = file.?, .names = names, .billed = true });
        }
    };
    const text = field(cfg, "text_config");
    const model = if (text == .object) text else cfg;
    const layers = field(model, "engram_layer_ids");
    if (layers == .array) {
        const rows = field(model, "engram_num_embeddings");
        if (rows != .array or rows.array.items.len != layers.array.items.len) return error.EngramTableSize;
        for (layers.array.items, rows.array.items) |layer, n| {
            if (layer != .integer or n != .integer or n.integer <= 0) return error.EngramTableSize;
            for (specs.items) |*spec| {
                if (spec.layer != layer.integer) continue;
                spec.configured_rows = @intCast(n.integer);
                break;
            } else return error.EngramTableMissing;
        }
    }
    return specs.items;
}
