//! The one owner of "this pack's Engram tables are readable": `resolve` finds Engram layer `layer`'s table in a pack,
//! through `abi.PackDir` only, and says where it sits and how its rows read (`Spec`), or refuses by name. MLX-free and
//! TurboNAX-free, so the plugin's served parse calls it for every Engram layer the config names (config.zig `parse`),
//! and the runner's reader opens what it returns (`engram.Table.open`, which tries a GGUF first): the bill, the load and
//! the parse read the tables by the same rules.
//!
//! The arms, in order: a repack's `engram/engram-manifest.json`; oMLX's entry in config.json
//! (`omlx_deepseek_v41.engram_tables`, raw fp8 rows); the index's HINT4XL rows (`.hint4xl`); NVIDIA's MXFP4 rows
//! (`.weight` beside `.scale`); an MLX pack's affine table (`.weight`, `.scales`, `.biases`).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const log = kit.log;
const qwen4_ple = @import("qwen4/ple_table.zig");

/// The text model's prefix on an Engram table's name (mlx-serve `weights.load.dsv41_text_prefix`; engram.zig holds the
/// two equal at compile time).
pub const text_prefix = "language_model.";

/// HINT4XL rows (L4G16M8-B256F, src/engram_hint4xl.zig, which re-exports these): 256 values in one 148-byte record.
pub const hint4xl_width: usize = 256;
pub const hint4xl_row_bytes: usize = hint4xl_width / 2 + hint4xl_width / 16 + 4;
/// The format, table and rotation a pack states for its rows (the shard's `__metadata__`, dsv41_nvfp4_pack.py
/// H4XL_META). The table is TurboNAX's g16-m8-v1, by its sha256 (TurboNAX tools/quantize/hint_spec.py LUT_TABLE_SHA256).
pub const hint4xl_format = "L4G16M8-B256F";
pub const hint4xl_lut_sha256 = "5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc";
pub const hint4xl_rotation = "none";

/// A table shard's metadata checked against what the HINT4XL decode reads: this format, this table (by its sha256)
/// and no rotation. Each mismatch refused by name; a shard that states none is refused too.
pub fn checkMeta(meta: ?std.json.Value) !void {
    const m = meta orelse return error.EngramHint4xlMetaMissing;
    if (m != .object) return error.EngramHint4xlMetaMissing;
    const want = [_]struct { []const u8, []const u8, anyerror }{
        .{ "engram_embed_format", hint4xl_format, error.EngramHint4xlFormat },
        .{ "engram_embed_lut_sha256", hint4xl_lut_sha256, error.EngramHint4xlLut },
        .{ "engram_embed_rotation", hint4xl_rotation, error.EngramHint4xlRotation },
    };
    for (want) |w| {
        const v = m.object.get(w[0]) orelse return error.EngramHint4xlMetaMissing;
        if (v != .string or !std.mem.eql(u8, v.string, w[1])) return w[2];
    }
}

/// The served parse's refusal of a pack whose tables `resolve` refuses (the log line names the layer and why).
pub const why = "a pack whose Engram tables this build does not read (the log names the layer and why); convert the checkpoint again with scripts/dsv41_nvfp4_pack.py";

/// How a table's rows sit in its file: `rows` records of codes from `w_off`, `w_stride` apart (`wlen` bytes each), and
/// of scales from `s_off`, `s_stride` apart (`slen`); an affine table's biases from `b_off`. `in_shards`: the file is a
/// shard the preflight bills. A HINT4XL table (`hint4xl`) has no scales: each record holds its own.
pub const Geometry = struct {
    fmt: enum { mxfp8, mxfp4, affine, hint4xl },
    bits: u32,
    group_size: u32,
    w_off: u64,
    w_stride: u64,
    wlen: usize,
    s_off: u64,
    s_stride: u64,
    slen: usize,
    b_off: u64 = 0,
    in_shards: bool = false,
    hint4xl: bool = false,
};

/// Layer `layer`'s table: its file, relative to the pack, and its rows' geometry.
pub const Spec = struct { file: []const u8, geo: Geometry };

/// `head_dim` e4m3 codes, then one e8m0 scale per 32: one record a row, from `base` (a repack's file; a DS4 GGUF's rows).
pub fn mxfp8Records(head_dim: u32, base: u64) Geometry {
    const rec: u64 = head_dim + head_dim / 32;
    return .{ .fmt = .mxfp8, .bits = 8, .group_size = 32, .w_off = base, .w_stride = rec, .wlen = head_dim, .s_off = base + head_dim, .s_stride = rec, .slen = head_dim / 32 };
}

/// Engram layer `layer`'s table in the pack `dir` (`rows` rows of `head_dim`), or its refusal by name, logged with the
/// layer, the file it read and the `layers.<l>.engram.embed.*` names the index holds. Allocates in `a` (an arena).
pub fn resolve(a: std.mem.Allocator, dir: *const abi.PackDir, layer: usize, rows: u64, head_dim: u32) !Spec {
    var r: Reads = .{ .a = a, .dir = dir };
    return find(&r, layer, rows, head_dim) catch |e| {
        log.err("nvfp4_ds41: Engram layer {d}'s table is refused: {t} (file {s}; the index names {s})\n", .{ layer, e, if (r.file.len > 0) r.file else "none", r.names(layer) });
        return e;
    };
}

fn find(r: *Reads, layer: usize, rows: u64, head_dim: u32) !Spec {
    const a = r.a;
    // A repack: `engram/engram-manifest.json` names each layer's file of mxfp8 records.
    if (r.bytes("engram/engram-manifest.json", 16 << 20)) |raw| {
        const Layer = struct { layer_id: u32, file: []const u8, rows: u64, record_bytes: u32, quant: struct { bits: u32, group_size: u32, mode: []const u8, head_dim: u32 } };
        const M = struct { layers: []const Layer };
        const man = std.json.parseFromSliceLeaky(M, a, raw, .{ .ignore_unknown_fields = true }) catch return error.EngramManifest;
        for (man.layers) |ly| {
            if (ly.layer_id != layer) continue;
            const rec: u32 = head_dim + head_dim / 32;
            if (ly.rows != rows or ly.record_bytes != rec or ly.quant.bits != 8 or ly.quant.group_size != 32 or
                !std.mem.eql(u8, ly.quant.mode, "mxfp8") or ly.quant.head_dim != head_dim) return error.EngramManifest;
            if (std.mem.indexOfAny(u8, ly.file, "/\\") != null) return error.EngramManifest;
            r.file = try std.fmt.allocPrint(a, "engram/{s}", .{ly.file});
            const size = r.dir.fileBytes(r.file);
            if (size == 0 and !r.dir.has(r.file)) return error.FileNotFound;
            if (size != rows * rec) return error.EngramTableSize;
            return .{ .file = r.file, .geo = mxfp8Records(head_dim, 0) };
        }
        return error.EngramManifest;
    }
    if (try rawTable(r, layer, rows, head_dim)) |s| return s;
    if (try hint4xlTable(r, layer, rows, head_dim)) |s| return s;
    if (try mxfp4Table(r, layer, rows, head_dim)) |s| return s;
    // An MLX pack: the three tensors in one shard named by the index.
    const wm = r.weightMap() orelse return error.EngramTableMissing;
    r.file = "";
    var names: [3][]const u8 = undefined;
    for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |part, i| {
        names[i] = (try r.indexed(wm, layer, part)) orelse return error.EngramTableMissing;
    }
    const h = try r.header(r.file);
    var regions: [3]qwen4_ple.HeaderRegion = undefined;
    for (names, 0..) |name, i| {
        regions[i] = qwen4_ple.headerRegion(h.obj, name, if (i == 0) "U32" else "BF16", if (i == 0) 4 else 2, h.size, h.base, .matrix) catch return error.EngramTableHeader;
        if (regions[i].rows != rows) return error.EngramTableSize;
    }
    const wcols = regions[0].cols;
    const scols = regions[1].cols;
    if (regions[2].cols != scols or scols == 0 or head_dim % scols != 0 or (wcols * 32) % head_dim != 0) return error.EngramTableGeometry;
    return .{ .file = r.file, .geo = .{
        .fmt = .affine,
        .bits = @intCast(wcols * 32 / head_dim),
        .group_size = @intCast(head_dim / scols),
        .w_off = h.base + regions[0].start,
        .w_stride = wcols * 4,
        .wlen = @intCast(wcols * 4),
        .s_off = h.base + regions[1].start,
        .s_stride = scols * 2,
        .slen = @intCast(scols * 2),
        .b_off = h.base + regions[2].start,
        .in_shards = true,
    } };
}

/// oMLX's lossless layout: `omlx_deepseek_v41.engram_tables` names the release's own shard, its table e4m3 with one e8m0
/// scale per 32 (mxfp8). Null where config.json names no table for the layer.
fn rawTable(r: *Reads, layer: usize, rows: u64, head_dim: u32) !?Spec {
    const a = r.a;
    const raw = r.bytes("config.json", 64 << 20) orelse return null;
    const Entry = struct { weight_file: []const u8, weight_key: []const u8, scale_file: ?[]const u8 = null, scale_key: ?[]const u8 = null, bits: ?u32 = null };
    const cfg = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return null;
    const fmt = (if (cfg == .object) cfg.object.get("omlx_deepseek_v41") else null) orelse return null;
    const entries = (if (fmt == .object) fmt.object.get("engram_tables") else null) orelse return null;
    if (entries != .object) return null;
    const name = try std.fmt.allocPrint(a, "{s}layers.{d}.engram.embed", .{ text_prefix, layer });
    const v = entries.object.get(name) orelse return null;
    const e = std.json.parseFromValueLeaky(Entry, a, v, .{ .ignore_unknown_fields = true }) catch return error.EngramTableHeader;
    if (e.bits != null) return null; // a requantized table rides the index arm
    const scale_key = e.scale_key orelse return error.EngramTableHeader;
    if (e.scale_file) |sf| if (!std.mem.eql(u8, sf, e.weight_file)) return error.EngramTableSplit;
    if (std.mem.indexOf(u8, e.weight_file, "..") != null or std.fs.path.isAbsolute(e.weight_file)) return error.EngramTableMissing;
    r.file = e.weight_file;
    const h = try r.header(r.file);
    const w = qwen4_ple.headerRegion(h.obj, e.weight_key, "F8_E4M3", 1, h.size, h.base, .matrix) catch return error.EngramTableHeader;
    const s = qwen4_ple.headerRegion(h.obj, scale_key, "F8_E8M0", 1, h.size, h.base, .matrix) catch return error.EngramTableHeader;
    if (w.rows != rows or s.rows != rows) return error.EngramTableSize;
    if (w.cols != head_dim or s.cols * 32 != head_dim) return error.EngramTableGeometry;
    return .{ .file = r.file, .geo = .{ .fmt = .mxfp8, .bits = 8, .group_size = 32, .w_off = h.base + w.start, .w_stride = head_dim, .wlen = head_dim, .s_off = h.base + s.start, .s_stride = s.cols, .slen = @intCast(s.cols), .in_shards = r.billed(r.file) } };
}

/// A HINT4XL table (`dsv41_nvfp4_pack.py --engram-hint4xl`: `layers.<l>.engram.embed.hint4xl` U8 [rows, 148],
/// L4G16M8-B256F rows), read as stored. Null where the index names none.
fn hint4xlTable(r: *Reads, layer: usize, rows: u64, head_dim: u32) !?Spec {
    const wm = r.weightMap() orelse return null;
    const name = (try r.indexed(wm, layer, "hint4xl")) orelse return null;
    if (head_dim != hint4xl_width) return error.EngramTableGeometry;
    const h = try r.header(r.file);
    try checkMeta(h.obj.get("__metadata__"));
    const w = qwen4_ple.headerRegion(h.obj, name, "U8", 1, h.size, h.base, .matrix) catch return error.EngramTableHeader;
    if (w.rows != rows) return error.EngramTableSize;
    if (w.cols != hint4xl_row_bytes) return error.EngramTableGeometry;
    return .{ .file = r.file, .geo = .{ .fmt = .hint4xl, .bits = 4, .group_size = 16, .w_off = h.base + w.start, .w_stride = hint4xl_row_bytes, .wlen = hint4xl_row_bytes, .s_off = 0, .s_stride = 0, .slen = 0, .in_shards = true, .hint4xl = true } };
}

/// NVIDIA's mxfp4 table (`layers.<l>.engram.embed.weight` U8 e2m1 pairs [rows, head_dim/2] beside `.scale`, one e8m0
/// per 32, F8_E8M0 or relabelled U8, in the same shard): MLX's mxfp4 at group 32, read as stored. Null where the index
/// names no `.weight` and `.scale`.
fn mxfp4Table(r: *Reads, layer: usize, rows: u64, head_dim: u32) !?Spec {
    const wm = r.weightMap() orelse return null;
    r.file = "";
    var names: [2][]const u8 = undefined;
    for ([_][]const u8{ "weight", "scale" }, 0..) |part, i| names[i] = (try r.indexed(wm, layer, part)) orelse return null;
    const h = try r.header(r.file);
    const w = qwen4_ple.headerRegion(h.obj, names[0], "U8", 1, h.size, h.base, .matrix) catch return error.EngramTableHeader;
    const s = qwen4_ple.headerRegion(h.obj, names[1], "F8_E8M0", 1, h.size, h.base, .matrix) catch
        qwen4_ple.headerRegion(h.obj, names[1], "U8", 1, h.size, h.base, .matrix) catch return error.EngramTableHeader;
    if (w.rows != rows or s.rows != rows) return error.EngramTableSize;
    if (w.cols * 2 != head_dim or s.cols * 32 != head_dim) return error.EngramTableGeometry;
    return .{ .file = r.file, .geo = .{ .fmt = .mxfp4, .bits = 4, .group_size = 32, .w_off = h.base + w.start, .w_stride = w.cols, .wlen = @intCast(w.cols), .s_off = h.base + s.start, .s_stride = s.cols, .slen = @intCast(s.cols), .in_shards = true } };
}

/// The pack's files as `resolve` reads them: config.json, the index (read once) and one safetensors header a table.
const Reads = struct {
    a: std.mem.Allocator,
    dir: *const abi.PackDir,
    /// The table file the last arm took, for the refusal's log line.
    file: []const u8 = "",
    wm: ?std.json.ObjectMap = null,
    wm_read: bool = false,

    /// `rel`'s bytes, null where it is missing, larger than `cap` or does not read.
    fn bytes(r: *Reads, rel: []const u8, cap: u64) ?[]u8 {
        const n = r.dir.fileBytes(rel);
        if ((n == 0 and !r.dir.has(rel)) or n > cap) return null;
        const buf = r.a.alloc(u8, @intCast(n)) catch return null;
        var v: abi.Verdict = .{};
        return r.dir.readFile(rel, buf, &v);
    }

    /// The index's weight_map; null where the pack has none or it does not parse. The index is read once, its buffer
    /// sized by the file (up to 64 MiB).
    fn weightMap(r: *Reads) ?std.json.ObjectMap {
        if (!r.wm_read) {
            r.wm_read = true;
            const raw = r.bytes("model.safetensors.index.json", 64 << 20) orelse return null;
            const idx = std.json.parseFromSliceLeaky(std.json.Value, r.a, raw, .{}) catch return null;
            const wm = (if (idx == .object) idx.object.get("weight_map") else null) orelse return null;
            if (wm == .object) r.wm = wm.object;
        }
        return r.wm;
    }

    /// `layers.<layer>.engram.embed.<part>` as the index names it (bare or under `text_prefix`), its file taken as the
    /// table's (one file a table); null where the index names neither.
    fn indexed(r: *Reads, wm: std.json.ObjectMap, layer: usize, part: []const u8) !?[]const u8 {
        var name = try std.fmt.allocPrint(r.a, "layers.{d}.engram.embed.{s}", .{ layer, part });
        if (wm.get(name) == null) name = try std.fmt.allocPrint(r.a, "{s}{s}", .{ text_prefix, name });
        const f = wm.get(name) orelse return null;
        if (f != .string or std.mem.indexOfAny(u8, f.string, "/\\") != null) return error.EngramTableMissing;
        if (r.file.len > 0 and !std.mem.eql(u8, r.file, f.string)) return error.EngramTableSplit;
        r.file = f.string;
        return name;
    }

    const Header = struct { obj: std.json.ObjectMap, base: usize, size: usize };

    /// The safetensors header of `file` (at most 16 MiB), where its data starts and the file's size.
    fn header(r: *Reads, file: []const u8) !Header {
        const size = r.dir.fileBytes(file);
        if (size == 0) return if (r.dir.has(file)) error.EngramTableHeader else error.FileNotFound;
        const buf = try r.a.alloc(u8, @intCast(@min(size, 16 << 20)));
        var len: usize = 0;
        if (!r.dir.safetensors_header(r.dir.ctx, abi.Str.of(file), buf.ptr, buf.len, &len).isOk()) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, r.a, buf[0..len], .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        return .{ .obj = hdr.object, .base = 8 + len, .size = @intCast(size) };
    }

    /// Whether the preflight bills `file` (`preflight.modelDiskBytes`): a shard the index names, or with no index a
    /// top-level one.
    fn billed(r: *Reads, file: []const u8) bool {
        const wm = r.weightMap() orelse return std.mem.indexOfScalar(u8, file, '/') == null;
        for (wm.values()) |v| if (v == .string and std.mem.eql(u8, v.string, file)) return true;
        return false;
    }

    /// The `layers.<layer>.engram.embed.*` names the index holds, comma-joined (the refusal's log line).
    fn names(r: *Reads, layer: usize) []const u8 {
        const wm = r.weightMap() orelse return "no readable index";
        const stem = std.fmt.allocPrint(r.a, "layers.{d}.engram.embed.", .{layer}) catch return "?";
        var out: std.ArrayList(u8) = .empty;
        for (wm.keys()) |k| {
            const bare = if (std.mem.startsWith(u8, k, text_prefix)) k[text_prefix.len..] else k;
            if (!std.mem.startsWith(u8, bare, stem)) continue;
            if (out.items.len > 0) out.appendSlice(r.a, ", ") catch return "?";
            out.appendSlice(r.a, k) catch return "?";
        }
        return if (out.items.len > 0) out.items else "none";
    }
};

/// A pack folder on disk as an `abi.PackDir`, opened the way the runner's reader opens it (`std.Io.Dir.cwd().openDir`,
/// so a relative path works; the kit exports no FsPackDir, whose open takes absolute paths only). Its reads follow
/// mlx-serve's FsPackDir (sdk/util/pack_dir.zig): every name relative to the pack, an absolute one refused, symlinks
/// followed. It lists nothing (`resolve` lists no folder).
/// Kept apart from src/pack_dir.zig's FsPackDir: the runner's table reader passes relative paths, which that copy refuses.
pub const DirPack = struct {
    io: std.Io,
    root: std.Io.Dir,

    pub fn open(io: std.Io, path: []const u8) !DirPack {
        return .{ .io = io, .root = try std.Io.Dir.cwd().openDir(io, path, .{}) };
    }

    pub fn close(self: *DirPack) void {
        self.root.close(self.io);
    }

    pub fn packDir(self: *const DirPack) abi.PackDir {
        return .{ .ctx = @constCast(self), .exists = exists, .read = read, .safetensors_header = header, .list = list, .file_bytes = fileBytes };
    }

    fn of(ctx: ?*anyopaque) *const DirPack {
        return @ptrCast(@alignCast(ctx.?));
    }

    /// `rel` when it stays inside the pack: an absolute path would make `Dir` ignore the root.
    fn inside(rel: abi.Str) ?[]const u8 {
        return if (std.fs.path.isAbsolute(rel.slice())) null else rel.slice();
    }

    fn exists(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
        const self = of(ctx);
        _ = self.root.statFile(self.io, inside(rel) orelse return false, .{}) catch return false;
        return true;
    }

    fn read(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const self = of(ctx);
        const size = fileBytes(ctx, rel);
        if (size == 0 and !exists(ctx, rel)) return abi.Verdict.refuse(.failed, "no such file in the pack");
        if (size > cap) return abi.Verdict.refuse(.too_large, "file larger than the read bound");
        const got = self.root.readFile(self.io, inside(rel) orelse return abi.Verdict.refuse(.failed, "no such file in the pack"), buf[0..cap]) catch return abi.Verdict.refuse(.failed, "the file does not read");
        len.* = got.len;
        return .ok;
    }

    fn header(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const self = of(ctx);
        const f = self.root.openFile(self.io, inside(rel) orelse return abi.Verdict.refuse(.failed, "no such file in the pack"), .{}) catch return abi.Verdict.refuse(.failed, "no such file in the pack");
        defer f.close(self.io);
        var rb: [4096]u8 = undefined;
        var rs = f.reader(self.io, &rb);
        const n = rs.interface.takeInt(u64, .little) catch return abi.Verdict.refuse(.failed, "not a safetensors file");
        if (n > cap) return abi.Verdict.refuse(.too_large, "safetensors header larger than the read bound");
        rs.interface.readSliceAll(buf[0..@intCast(n)]) catch return abi.Verdict.refuse(.failed, "safetensors header past the end of the file");
        len.* = @intCast(n);
        return .ok;
    }

    fn list(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
        return abi.Verdict.refuse(.failed, "this pack reader lists no folder");
    }

    fn fileBytes(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
        const self = of(ctx);
        const st = self.root.statFile(self.io, inside(rel) orelse return 0, .{}) catch return 0;
        return if (st.kind == .file) @intCast(st.size) else 0;
    }
};
