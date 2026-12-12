//! The `.npz` speaker cache is an np.savez zip, one of the two reference forms this pack takes. The other is a
//! WAV reference, which `ref_fe.zig` turns into the same four tensors in-process. The cache carries the
//! reference wholesale, so synthesis never runs w2v-bert-2.0 or campplus (speaker_cache_v25.py
//! `REQUIRED_TENSORS`, `_validate_features`).
//!
//! Entries (f32, little-endian, C order; the reader takes stored and deflate):
//!   spk_cond_emb.npy    (1, T, 1024)  w2v-bert-2.0 layer-17 mean/std-normalized states (16 kHz
//!                                     semantic frames; T is this entry's own, independent of Tm)
//!   ref_mel.npy         (1, 80, Tm)   the 22 050 Hz / hop-256 reference mel
//!   style.npy           (1, 192)      campplus speaker style vector
//!   prompt_condition.npy(1, Tm, 512)  s2mel's prompt conditioning (Tm MUST equal ref_mel's)
//!   metadata_json.npy   a 0-d `<U…` array holding JSON text:
//!     { "cache_schema_version": 1, "model_family": "IndexTTS", "model_version": "2.5",
//!       "model_revision": "<pack source_revision>", "preprocessing": …,
//!       "source_audio_sha256": …, "tensors": { name: {"shape": […], "dtype": "float32"} } }
//! `parse` validates every shape and dtype. It refuses a cache whose `model_revision` is not the loaded pack's
//! `source_revision`, and it cross-checks the metadata's `tensors` block against the entries beside it. A
//! mismatched cache would clone another revision's voice.

const std = @import("std");
const log = @import("mlx_serve").log;

pub const ParseError = error{ OutOfMemory, BadSpeakerCache, SpeakerCacheRevision };

pub const SpeakerCache = struct {
    /// (1, T, 1024) f32, row-major.
    spk_cond_emb: []f32 = &.{},
    T: usize = 0,
    /// (1, 80, Tm) f32.
    ref_mel: []f32 = &.{},
    /// Tm, the frame count of `ref_mel`. `prompt_condition` has as many rows.
    mel_T: usize = 0,
    /// (1, 192) f32.
    style: []f32 = &.{},
    /// (1, Tm, 512) f32.
    prompt_condition: []f32 = &.{},

    pub fn deinit(self: *SpeakerCache, alloc: std.mem.Allocator) void {
        alloc.free(self.spk_cond_emb);
        alloc.free(self.ref_mel);
        alloc.free(self.style);
        alloc.free(self.prompt_condition);
        self.* = .{};
    }
};

pub const entry_names = [5][]const u8{
    "spk_cond_emb.npy", "ref_mel.npy", "style.npy", "prompt_condition.npy", "metadata_json.npy",
};

/// Parses and validates an `.npz` speaker cache. `expect_revision` is the loaded pack's `source_revision`, as
/// `config.readManifest` returns it. `conditioning_width` is the pack's `length_channels`, the last dimension
/// `prompt_condition` must carry. The reference fixes that width at 512, and the conformance fixture's pack is
/// narrower. A cache that names another revision, or no revision, is refused by name and never half-applied.
pub fn parse(alloc: std.mem.Allocator, bytes: []const u8, expect_revision: []const u8, conditioning_width: usize) ParseError!SpeakerCache {
    var it = ZipIterator.open(bytes) orelse return error.BadSpeakerCache;
    var found: [5]?ZipEntry = @splat(null);
    var seen: usize = 0;
    while (try it.next()) |e| : (seen += 1) {
        for (entry_names, 0..) |name, k| {
            if (std.mem.eql(u8, e.name, name)) found[k] = e;
        }
    }
    if (seen == 0) return error.BadSpeakerCache;

    var cache = SpeakerCache{};
    errdefer cache.deinit(alloc);

    var spk_npy = try parseNpy(alloc, try readEntry(alloc, bytes, found[0] orelse return error.BadSpeakerCache));
    defer spk_npy.deinit(alloc);
    if (!spk_npy.isF32() or !spk_npy.isShape(&.{ 1, null, 1024 })) return error.BadSpeakerCache;
    cache.T = spk_npy.shape[1];
    cache.spk_cond_emb = try f32Copy(alloc, spk_npy.data());

    var mel_npy = try parseNpy(alloc, try readEntry(alloc, bytes, found[1] orelse return error.BadSpeakerCache));
    defer mel_npy.deinit(alloc);
    if (!mel_npy.isF32() or !mel_npy.isShape(&.{ 1, 80, null })) return error.BadSpeakerCache;
    cache.mel_T = mel_npy.shape[2];
    cache.ref_mel = try f32Copy(alloc, mel_npy.data());

    var sty_npy = try parseNpy(alloc, try readEntry(alloc, bytes, found[2] orelse return error.BadSpeakerCache));
    defer sty_npy.deinit(alloc);
    if (!sty_npy.isF32() or !sty_npy.isShape(&.{ 1, 192 })) return error.BadSpeakerCache;
    cache.style = try f32Copy(alloc, sty_npy.data());

    var pc_npy = try parseNpy(alloc, try readEntry(alloc, bytes, found[3] orelse return error.BadSpeakerCache));
    defer pc_npy.deinit(alloc);
    if (!pc_npy.isF32() or !pc_npy.isShape(&.{ 1, null, conditioning_width })) return error.BadSpeakerCache;
    cache.prompt_condition = try f32Copy(alloc, pc_npy.data());

    if (pc_npy.shape[1] != cache.mel_T) return error.BadSpeakerCache;

    var meta_npy = try parseNpy(alloc, try readEntry(alloc, bytes, found[4] orelse return error.BadSpeakerCache));
    defer meta_npy.deinit(alloc);
    if (!std.mem.startsWith(u8, meta_npy.descr, "<U")) return error.BadSpeakerCache;
    const text = try meta_npy.utf32String(alloc);
    defer alloc.free(text);

    try validateMetadata(alloc, text, expect_revision, .{
        .{ "spk_cond_emb", spk_npy.shape },
        .{ "ref_mel", mel_npy.shape },
        .{ "style", sty_npy.shape },
        .{ "prompt_condition", pc_npy.shape },
    });
    return cache;
}

/// Whether `bytes` opens with a zip's local-file signature. An `.npz` is a zip.
pub fn looksLikeNpz(bytes: []const u8) bool {
    return bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], "PK\x03\x04");
}

/// Reads a float32 `[n]` array out of another `.npz` of this family, the front end's `stats.npz`. The entry is
/// `<name>.npy`, `<f4`, C order, with exactly `n` samples. The caller frees. Anything else is `BadSpeakerCache`.
pub fn f32Array(alloc: std.mem.Allocator, bytes: []const u8, name: []const u8, n: usize) ParseError![]f32 {
    var nb: [64]u8 = undefined;
    const want = std.fmt.bufPrint(&nb, "{s}.npy", .{name}) catch return error.BadSpeakerCache;
    var it = ZipIterator.open(bytes) orelse return error.BadSpeakerCache;
    var found: ?ZipEntry = null;
    while (try it.next()) |e| {
        if (std.mem.eql(u8, e.name, want)) found = e;
    }
    var npy = try parseNpy(alloc, try readEntry(alloc, bytes, found orelse return error.BadSpeakerCache));
    defer npy.deinit(alloc);
    if (!npy.isF32() or !npy.isShape(&.{n})) return error.BadSpeakerCache;
    return f32Copy(alloc, npy.data());
}

/// The cache's metadata JSON text, from `metadata_json.npy`, a `<U…` array. The caller frees.
pub fn metadataText(alloc: std.mem.Allocator, bytes: []const u8) ParseError![]u8 {
    var it = ZipIterator.open(bytes) orelse return error.BadSpeakerCache;
    var found: ?ZipEntry = null;
    while (try it.next()) |e| {
        if (std.mem.eql(u8, e.name, "metadata_json.npy")) found = e;
    }
    var npy = try parseNpy(alloc, try readEntry(alloc, bytes, found orelse return error.BadSpeakerCache));
    defer npy.deinit(alloc);
    if (!std.mem.startsWith(u8, npy.descr, "<U")) return error.BadSpeakerCache;
    return npy.utf32String(alloc);
}

const NamedShape = struct { []const u8, []const usize };

fn validateMetadata(
    alloc: std.mem.Allocator,
    text: []const u8,
    expect_revision: []const u8,
    tensors: [4]NamedShape,
) ParseError!void {
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, text, .{}) catch return refuseMember("is not JSON", .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuseMember("is not an object", .{});
    const o = parsed.value.object;

    const version = o.get("model_version") orelse return refuseMember("has no model_version", .{});
    if (version != .string or !std.mem.eql(u8, version.string, "2.5")) return refuseMember("model_version is not 2.5", .{});

    // The reference has one form, `cache_schema_version: 1` beside a tensor table (speaker_cache_v25.py
    // `save_speaker_cache`, `load_speaker_cache`). A cache without the table is not one the reference wrote.
    const schema = o.get("cache_schema_version") orelse return refuseMember("has no cache_schema_version", .{});
    if (schema != .integer or schema.integer != 1) return refuseMember("cache_schema_version is not 1", .{});

    const revision = o.get("model_revision") orelse return error.SpeakerCacheRevision;
    if (revision != .string or revision.string.len == 0) return error.SpeakerCacheRevision;
    if (!std.mem.eql(u8, revision.string, expect_revision)) return error.SpeakerCacheRevision;

    const table = o.get("tensors") orelse return refuseMember("has no tensors table", .{});
    if (table != .object) return refuseMember("tensors is not an object", .{});
    for (tensors) |ns| {
        const recorded = table.object.get(ns[0]) orelse return refuseMember("tensors.{s} is missing", .{ns[0]});
        if (recorded != .object) return refuseMember("tensors.{s}", .{ns[0]});
        const shape = recorded.object.get("shape") orelse return refuseMember("tensors.{s}", .{ns[0]});
        if (shape != .array or shape.array.items.len != ns[1].len) return refuseMember("tensors.{s}", .{ns[0]});
        for (shape.array.items, ns[1]) |dim, want| {
            if (dim != .integer or dim.integer < 0) return refuseMember("tensors.{s}", .{ns[0]});
            if (@as(u64, @intCast(dim.integer)) != want) return refuseMember("tensors.{s}", .{ns[0]});
        }
        const dtype = recorded.object.get("dtype") orelse return refuseMember("tensors.{s}", .{ns[0]});
        if (dtype != .string or !std.mem.eql(u8, dtype.string, "float32")) return refuseMember("tensors.{s}.dtype", .{ns[0]});
    }
}

/// Names the metadata member that failed in the server log, then refuses the cache.
fn refuseMember(comptime fmt: []const u8, args: anytype) error{BadSpeakerCache} {
    log.err("[indextts] npz: metadata_json " ++ fmt ++ ", refusing\n", args);
    return error.BadSpeakerCache;
}

/// A parsed `.npy`. It holds the python-literal header's three fields plus the payload.
pub const Npy = struct {
    raw: []u8,
    descr: []u8,
    shape: []usize,
    data_at: usize,

    pub fn deinit(self: *Npy, alloc: std.mem.Allocator) void {
        alloc.free(self.raw);
        alloc.free(self.descr);
        alloc.free(self.shape);
    }

    pub fn isF32(self: *const Npy) bool {
        return std.mem.eql(u8, self.descr, "<f4");
    }

    /// True when the shape equals `want`, where `null` wildcards one dimension.
    pub fn isShape(self: *const Npy, want: []const ?usize) bool {
        if (self.shape.len != want.len) return false;
        for (want, self.shape) |w, got| {
            if (w) |v| {
                if (v != got) return false;
            }
        }
        return true;
    }

    pub fn data(self: *const Npy) []const u8 {
        return self.raw[self.data_at..];
    }

    /// Decode a `<U…` payload (UTF-32LE) into UTF-8 text.
    pub fn utf32String(self: *const Npy, alloc: std.mem.Allocator) ParseError![]u8 {
        const n = std.fmt.parseInt(usize, self.descr[2..], 10) catch return error.BadSpeakerCache;
        const payload = self.data();
        if (payload.len != n * 4) return error.BadSpeakerCache;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var buf: [4]u8 = undefined;
        for (0..n) |i| {
            const cp = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
            if (cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF)) return error.BadSpeakerCache;
            const len = std.unicode.utf8Encode(@intCast(cp), &buf) catch return error.BadSpeakerCache;
            try out.appendSlice(alloc, buf[0..len]);
        }
        return out.toOwnedSlice(alloc);
    }
};

fn parseNpy(alloc: std.mem.Allocator, bytes: []u8) ParseError!Npy {
    errdefer alloc.free(bytes);
    if (bytes.len < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.BadSpeakerCache;
    if (bytes[7] != 0) return error.BadSpeakerCache; // 1.0 / 2.0 only
    var hdr_len: usize = undefined;
    var at: usize = undefined;
    if (bytes[6] == 1) {
        hdr_len = std.mem.readInt(u16, bytes[8..10], .little);
        at = 10;
    } else if (bytes[6] == 2) {
        if (bytes.len < 12) return error.BadSpeakerCache;
        hdr_len = std.mem.readInt(u32, bytes[8..12], .little);
        at = 12;
    } else return error.BadSpeakerCache;
    if (at + hdr_len > bytes.len or hdr_len == 0) return error.BadSpeakerCache;
    const hdr = bytes[at .. at + hdr_len];
    const data_at = at + hdr_len;

    const descr_at = std.mem.indexOf(u8, hdr, "'descr': '") orelse return error.BadSpeakerCache;
    const descr_s = descr_at + "'descr': '".len;
    const descr_e = std.mem.indexOfScalarPos(u8, hdr, descr_s, '\'') orelse return error.BadSpeakerCache;
    const descr = try alloc.dupe(u8, hdr[descr_s..descr_e]);
    errdefer alloc.free(descr);

    var fortran = true;
    if (std.mem.indexOf(u8, hdr, "'fortran_order': ")) |p| {
        const s = p + "'fortran_order': ".len;
        if (std.mem.startsWith(u8, hdr[s..], "False")) {
            fortran = false;
        } else if (!std.mem.startsWith(u8, hdr[s..], "True")) return error.BadSpeakerCache;
    } else return error.BadSpeakerCache;

    var shape: []usize = &.{};
    errdefer alloc.free(shape);
    const shape_at = std.mem.indexOf(u8, hdr, "'shape': (") orelse return error.BadSpeakerCache;
    const shape_s = shape_at + "'shape': (".len;
    const shape_e = std.mem.indexOfScalarPos(u8, hdr, shape_s, ')') orelse return error.BadSpeakerCache;
    {
        var list: std.ArrayList(usize) = .empty;
        errdefer list.deinit(alloc);
        var cur: ?usize = null;
        var i = shape_s;
        while (i <= shape_e) : (i += 1) {
            const c = hdr[i];
            if (c >= '0' and c <= '9') {
                cur = (cur orelse 0) * 10 + (c - '0');
            } else if (c == ',' or c == ')') {
                if (cur) |v| {
                    try list.append(alloc, v);
                    cur = null;
                }
                if (c == ')') break;
            } else if (c != ' ') return error.BadSpeakerCache;
        }
        shape = try list.toOwnedSlice(alloc);
    }

    var elems: usize = 1;
    for (shape) |d| {
        if (elems > std.math.maxInt(usize) / @max(d, 1)) return error.BadSpeakerCache;
        elems *= d;
    }
    if (std.mem.eql(u8, descr, "<f4")) {
        if (bytes.len - data_at != elems * 4) return error.BadSpeakerCache;
    } else if (std.mem.startsWith(u8, descr, "<U")) {
        const n = std.fmt.parseInt(usize, descr[2..], 10) catch return error.BadSpeakerCache;
        if (n == 0) return error.BadSpeakerCache;
        if (bytes.len - data_at != elems * n * 4) return error.BadSpeakerCache;
    } else return error.BadSpeakerCache;
    if (fortran and shape.len > 1) return error.BadSpeakerCache;

    return .{ .raw = bytes, .descr = descr, .shape = shape, .data_at = data_at };
}

fn f32Copy(alloc: std.mem.Allocator, data: []const u8) ParseError![]f32 {
    const out = try alloc.alloc(f32, data.len / 4);
    errdefer alloc.free(out);
    for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, data[i * 4 ..][0..4], .little));
    return out;
}

const eocd_sig: u32 = 0x06054b50;
const cd_sig: u32 = 0x02014b50;
const local_sig: u32 = 0x04034b50;

/// One central-directory entry. It carries enough to locate and size the payload.
pub const ZipEntry = struct {
    name: []const u8,
    method: u16,
    comp_size: usize,
    uncomp_size: usize,
    local_at: usize,
};

pub const ZipIterator = struct {
    bytes: []const u8,
    at: usize,
    left: usize,

    /// Locates the end-of-central-directory record. The search covers a trailing comment of up to 64 KiB. It
    /// then starts the walk over the central directory.
    pub fn open(bytes: []const u8) ?ZipIterator {
        if (bytes.len < 22) return null;
        var i: usize = bytes.len - 22;
        const floor = if (bytes.len > 22 + 65535) bytes.len - 22 - 65535 else 0;
        while (true) : (i -= 1) {
            if (std.mem.readInt(u32, bytes[i..][0..4], .little) == eocd_sig) {
                const count = std.mem.readInt(u16, bytes[i + 10 ..][0..2], .little);
                const cd_len = std.mem.readInt(u32, bytes[i + 12 ..][0..4], .little);
                const cd_at = std.mem.readInt(u32, bytes[i + 16 ..][0..4], .little);
                if (@as(u64, cd_at) + cd_len > bytes.len) return null;
                return .{ .bytes = bytes, .at = cd_at, .left = count };
            }
            if (i == floor) return null;
        }
    }

    fn next(self: *ZipIterator) ParseError!?ZipEntry {
        if (self.left == 0) return null;
        self.left -= 1;
        const b = self.bytes;
        if (self.at + 46 > b.len) return error.BadSpeakerCache;
        if (std.mem.readInt(u32, b[self.at..][0..4], .little) != cd_sig) return error.BadSpeakerCache;
        const flags = std.mem.readInt(u16, b[self.at + 8 ..][0..2], .little);
        if (flags & 1 != 0) return error.BadSpeakerCache; // encrypted
        const method = std.mem.readInt(u16, b[self.at + 10 ..][0..2], .little);
        const comp_size = std.mem.readInt(u32, b[self.at + 20 ..][0..4], .little);
        const uncomp_size = std.mem.readInt(u32, b[self.at + 24 ..][0..4], .little);
        const name_len = std.mem.readInt(u16, b[self.at + 28 ..][0..2], .little);
        const extra_len = std.mem.readInt(u16, b[self.at + 30 ..][0..2], .little);
        const comment_len = std.mem.readInt(u16, b[self.at + 32 ..][0..2], .little);
        const local_at = std.mem.readInt(u32, b[self.at + 42 ..][0..4], .little);
        if (self.at + 46 + @as(usize, name_len) > b.len) return error.BadSpeakerCache;
        const name = b[self.at + 46 ..][0..name_len];
        self.at += 46 + @as(usize, name_len) + extra_len + comment_len;
        return .{
            .name = name,
            .method = method,
            .comp_size = comp_size,
            .uncomp_size = uncomp_size,
            .local_at = local_at,
        };
    }
};

fn readEntry(alloc: std.mem.Allocator, bytes: []const u8, e: ZipEntry) ParseError![]u8 {
    const b = bytes;
    const at = e.local_at;
    if (at + 30 > b.len) return error.BadSpeakerCache;
    if (std.mem.readInt(u32, b[at..][0..4], .little) != local_sig) return error.BadSpeakerCache;
    const name_len = std.mem.readInt(u16, b[at + 26 ..][0..2], .little);
    const extra_len = std.mem.readInt(u16, b[at + 28 ..][0..2], .little);
    const data_at: usize = at + 30 + @as(usize, name_len) + extra_len;
    if (data_at + e.comp_size > b.len) return error.BadSpeakerCache;
    const stored = b[data_at .. data_at + e.comp_size];
    switch (e.method) {
        0 => {
            if (stored.len != e.uncomp_size) return error.BadSpeakerCache;
            return alloc.dupe(u8, stored);
        },
        8 => {
            var src: std.Io.Reader = .fixed(stored);
            var window: [std.compress.flate.max_window_len]u8 = undefined;
            var dec: std.compress.flate.Decompress = .init(&src, .raw, &window);
            const out = dec.reader.allocRemaining(alloc, .limited64(@max(e.uncomp_size, 1) + 1)) catch
                return error.BadSpeakerCache;
            if (out.len != e.uncomp_size) {
                alloc.free(out);
                return error.BadSpeakerCache;
            }
            return out;
        },
        else => return error.BadSpeakerCache,
    }
}

const testing = std.testing;

// The shapes mirror the real cache the reference implementation wrote. It has T=143 semantic frames beside
// Tm=248 mel frames, at revision d0aa86e…
const real_revision = "d0aa86e75bb6f3437f3831e95056fa72842d89ef";
const fixture_meta =
    \\{"cache_schema_version":1,"model_family":"IndexTTS",
    \\ "model_revision":"d0aa86e75bb6f3437f3831e95056fa72842d89ef","model_version":"2.5",
    \\ "preprocessing":{"campplus_features":80,"max_seconds":15,"mel_sample_rate":22050,
    \\  "semantic_sample_rate":16000},"source_audio_sha256":"abc",
    \\ "tensors":{"prompt_condition":{"dtype":"float32","shape":[1,248,512]},
    \\  "ref_mel":{"dtype":"float32","shape":[1,80,248]},
    \\  "spk_cond_emb":{"dtype":"float32","shape":[1,143,1024]},
    \\  "style":{"dtype":"float32","shape":[1,192]}}}
;

/// A metadata object that names the `schema` string and carries no tensor table.
const schema_string_meta =
    \\{"model_version":"2.5","schema":"indextts_speaker_cache_v1","model_revision":"d0aa86e75bb6f3437f3831e95056fa72842d89ef"}
;

fn npyF32(a: std.mem.Allocator, shape: []const usize, fill: u8) ![]u8 {
    var dict: std.ArrayList(u8) = .empty;
    defer dict.deinit(a);
    try dict.print(a, "{{'descr': '<f4', 'fortran_order': False, 'shape': (", .{});
    for (shape, 0..) |d, i| try dict.print(a, "{s}{d}", .{ if (i == 0) "" else ", ", d });
    try dict.appendSlice(a, "), }");
    const D = dict.items.len;
    const pad = (54 + 64 - @rem(D, 64)) % 64;
    try dict.appendNTimes(a, ' ', pad);
    const hdr_len = D + pad;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x93NUMPY\x01\x00");
    try out.appendSlice(a, &[2]u8{ @intCast(hdr_len & 0xff), @intCast((hdr_len >> 8) & 0xff) });
    try out.appendSlice(a, dict.items);
    var elems: usize = 1;
    for (shape) |d| elems *= d;
    try out.appendNTimes(a, fill, elems * 4);
    return out.toOwnedSlice(a);
}

fn npyUnicode(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var buf: [64]u8 = undefined;
    const descr = try std.fmt.bufPrint(&buf, "<U{d}", .{text.len});
    var dict: std.ArrayList(u8) = .empty;
    defer dict.deinit(a);
    try dict.print(a, "{{'descr': '{s}', 'fortran_order': False, 'shape': (), }}", .{descr});
    const D = dict.items.len;
    const pad = (54 + 64 - @rem(D, 64)) % 64;
    try dict.appendNTimes(a, ' ', pad);
    const hdr_len = D + pad;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x93NUMPY\x01\x00");
    try out.appendSlice(a, &[2]u8{ @intCast(hdr_len & 0xff), @intCast((hdr_len >> 8) & 0xff) });
    try out.appendSlice(a, dict.items);
    for (text) |c| try out.appendSlice(a, &[4]u8{ c, 0, 0, 0 });
    return out.toOwnedSlice(a);
}

const TestEntry = struct { name: []const u8, bytes: []const u8 };

fn put16(out: *std.ArrayList(u8), a: std.mem.Allocator, v: u16) !void {
    try out.appendSlice(a, &[2]u8{ @intCast(v & 0xff), @intCast((v >> 8) & 0xff) });
}
fn put32(out: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    try out.appendSlice(a, &[4]u8{
        @intCast(v & 0xff),
        @intCast((v >> 8) & 0xff),
        @intCast((v >> 16) & 0xff),
        @intCast((v >> 24) & 0xff),
    });
}

fn deflate(a: std.mem.Allocator, bytes: []const u8) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    try aw.ensureUnusedCapacity(64);
    var window: [std.compress.flate.max_window_len]u8 = undefined;
    var comp = std.compress.flate.Compress.init(&aw.writer, &window, .raw, .default) catch
        return error.CompressFailed;
    try comp.writer.writeAll(bytes);
    try comp.finish();
    return a.dupe(u8, aw.written());
}

fn zipDeflate(a: std.mem.Allocator, entries: []const TestEntry) ![]u8 {
    const comps = try a.alloc([]u8, entries.len);
    defer {
        for (comps) |c| a.free(c);
        a.free(comps);
    }
    for (entries, 0..) |e, i| comps[i] = try deflate(a, e.bytes);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const offsets = try a.alloc(u32, entries.len);
    defer a.free(offsets);
    for (entries, comps, 0..) |e, comp, i| {
        offsets[i] = @intCast(out.items.len);
        try out.appendSlice(a, "PK\x03\x04");
        try put16(&out, a, 20); // version needed
        try put16(&out, a, 0); // flags
        try put16(&out, a, 8); // method: deflate
        try put16(&out, a, 0); // mtime
        try put16(&out, a, 0); // mdate
        try put32(&out, a, std.hash.Crc32.hash(e.bytes));
        try put32(&out, a, @intCast(comp.len));
        try put32(&out, a, @intCast(e.bytes.len));
        try put16(&out, a, @intCast(e.name.len));
        try put16(&out, a, 0); // extra
        try out.appendSlice(a, e.name);
        try out.appendSlice(a, comp);
    }
    const cd_at: u32 = @intCast(out.items.len);
    for (entries, comps, 0..) |e, comp, i| {
        try out.appendSlice(a, "PK\x01\x02");
        try put16(&out, a, 20); // version made by
        try put16(&out, a, 20); // version needed
        try put16(&out, a, 0); // flags
        try put16(&out, a, 8); // method
        try put16(&out, a, 0); // mtime
        try put16(&out, a, 0); // mdate
        try put32(&out, a, std.hash.Crc32.hash(e.bytes));
        try put32(&out, a, @intCast(comp.len));
        try put32(&out, a, @intCast(e.bytes.len));
        try put16(&out, a, @intCast(e.name.len));
        try put16(&out, a, 0); // extra
        try put16(&out, a, 0); // comment
        try put16(&out, a, 0); // disk
        try put16(&out, a, 0); // internal attrs
        try put32(&out, a, 0); // external attrs
        try put32(&out, a, offsets[i]);
        try out.appendSlice(a, e.name);
    }
    const cd_len: u32 = @intCast(out.items.len - cd_at);
    try out.appendSlice(a, "PK\x05\x06");
    try put16(&out, a, 0);
    try put16(&out, a, 0);
    try put16(&out, a, @intCast(entries.len));
    try put16(&out, a, @intCast(entries.len));
    try put32(&out, a, cd_len);
    try put32(&out, a, cd_at);
    try put16(&out, a, 0);
    return out.toOwnedSlice(a);
}

fn cacheWithMeta(a: std.mem.Allocator, meta: []const u8) ![]u8 {
    const entries = [_]TestEntry{
        .{ .name = "spk_cond_emb.npy", .bytes = try npyF32(a, &.{ 1, 143, 1024 }, 1) },
        .{ .name = "ref_mel.npy", .bytes = try npyF32(a, &.{ 1, 80, 248 }, 2) },
        .{ .name = "style.npy", .bytes = try npyF32(a, &.{ 1, 192 }, 3) },
        .{ .name = "prompt_condition.npy", .bytes = try npyF32(a, &.{ 1, 248, 512 }, 4) },
        .{ .name = "metadata_json.npy", .bytes = try npyUnicode(a, meta) },
    };
    defer for (entries) |e| a.free(e.bytes);
    return zipDeflate(a, &entries);
}

test "npz: a deflated cache parses, checks out and carries its metadata" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const zip = try cacheWithMeta(a, fixture_meta);
    try testing.expect(looksLikeNpz(zip));
    var cache = try parse(a, zip, real_revision, 512);
    defer cache.deinit(a);
    try testing.expectEqual(@as(usize, 143), cache.T);
    try testing.expectEqual(@as(usize, 1024), cache.spk_cond_emb.len / cache.T);
    try testing.expectEqual(@as(usize, 248), cache.mel_T);
    try testing.expectEqual(@as(usize, 80 * 248), cache.ref_mel.len);
    try testing.expectEqual(@as(usize, 192), cache.style.len);
    try testing.expectEqual(@as(usize, 248 * 512), cache.prompt_condition.len);
    try testing.expectError(error.BadSpeakerCache, parse(a, zip, real_revision, 511));
}

test "npz: wrong revision, lying shapes, a missing entry, a Tm mismatch, a schema string without a table and a wrong conditioning width are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const zip = try cacheWithMeta(a, fixture_meta);
    try testing.expectError(error.SpeakerCacheRevision, parse(a, zip, "another-revision", 512));

    const bad_shape_meta = try std.mem.replaceOwned(
        u8,
        a,
        fixture_meta,
        "\"ref_mel\":{\"dtype\":\"float32\",\"shape\":[1,80,248]}",
        "\"ref_mel\":{\"dtype\":\"float32\",\"shape\":[1,80,247]}",
    );
    {
        const lying = try cacheWithMeta(a, bad_shape_meta);
        try testing.expectError(error.BadSpeakerCache, parse(a, lying, real_revision, 512));
    }

    {
        const entries = [_]TestEntry{
            .{ .name = "spk_cond_emb.npy", .bytes = try npyF32(a, &.{ 1, 143, 1024 }, 1) },
            .{ .name = "ref_mel.npy", .bytes = try npyF32(a, &.{ 1, 80, 248 }, 2) },
            .{ .name = "style.npy", .bytes = try npyF32(a, &.{ 1, 192 }, 3) },
            .{ .name = "prompt_condition.npy", .bytes = try npyF32(a, &.{ 1, 248, 512 }, 4) },
        };
        defer for (entries) |e| a.free(e.bytes);
        const short = try zipDeflate(a, &entries);
        try testing.expectError(error.BadSpeakerCache, parse(a, short, real_revision, 512));
    }

    {
        const entries = [_]TestEntry{
            .{ .name = "spk_cond_emb.npy", .bytes = try npyF32(a, &.{ 1, 143, 1024 }, 1) },
            .{ .name = "ref_mel.npy", .bytes = try npyF32(a, &.{ 1, 80, 248 }, 2) },
            .{ .name = "style.npy", .bytes = try npyF32(a, &.{ 1, 192 }, 3) },
            .{ .name = "prompt_condition.npy", .bytes = try npyF32(a, &.{ 1, 247, 512 }, 4) },
            .{ .name = "metadata_json.npy", .bytes = try npyUnicode(a, fixture_meta) },
        };
        defer for (entries) |e| a.free(e.bytes);
        const tm = try zipDeflate(a, &entries);
        try testing.expectError(error.BadSpeakerCache, parse(a, tm, real_revision, 512));
    }

    {
        const untabled = try cacheWithMeta(a, schema_string_meta);
        try testing.expectError(error.BadSpeakerCache, parse(a, untabled, real_revision, 512));
    }
}

test "npz: the conformance fixture's stored cache parses" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fixture = @import("fixture.zig");
    const zip = try fixture.speakerCacheFixture(a);
    var cache = try parse(a, zip, "fixture", fixture.fx_length_ch);
    defer cache.deinit(a);
    try testing.expectEqual(@as(usize, 4), cache.T);
    try testing.expectEqual(@as(usize, 8), cache.mel_T);
    try testing.expectError(error.BadSpeakerCache, parse(a, zip, "fixture", 512));
}

/// The value of the environment variable `name`, or null when the process does not carry it. The plugin serves on
/// macOS, whose libc exports `environ`.
fn envVar(name: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (std.c.environ[i]) |entry| : (i += 1) {
        const e = std.mem.span(entry);
        if (e.len > name.len and std.mem.startsWith(u8, e, name) and e[name.len] == '=') return e[name.len + 1 ..];
    }
    return null;
}

// The cache the reference implementation wrote is a 1.08 MB binary that the repository does not carry.
// `INDEXTTS25_TEST_CACHE` names it. It has T=143 semantic frames beside Tm=248 mel frames.
test "npz: a reference-written cache parses end to end (skipped when INDEXTTS25_TEST_CACHE is unset)" {
    const path = envVar("INDEXTTS25_TEST_CACHE") orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, std.Io.Limit.limited(8 << 20));
    var cache = try parse(a, bytes, real_revision, 512);
    defer cache.deinit(a);
    try testing.expectEqual(@as(usize, 143), cache.T);
    try testing.expectEqual(@as(usize, 248), cache.mel_T);
}

test "ref_fe: f32Array reads the front end's stats entries and refuses what is not a [n] float32 array" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mean_npy = try npyF32(a, &.{1024}, 0);
    const payload = mean_npy[mean_npy.len - 1024 * 4 ..];
    for (0..1024) |i| std.mem.writeInt(u32, payload[i * 4 ..][0..4], @bitCast(@as(f32, @floatFromInt(i)) * 0.25), .little);
    const entries = [_]TestEntry{
        .{ .name = "mean.npy", .bytes = mean_npy },
        .{ .name = "var.npy", .bytes = try npyF32(a, &.{1024}, 0x3f) },
        .{ .name = "note.npy", .bytes = try npyUnicode(a, "x") },
    };
    defer for (entries) |e| a.free(e.bytes);
    const zip = try zipDeflate(a, &entries);

    const mean = try f32Array(a, zip, "mean", 1024);
    defer a.free(mean);
    try testing.expectEqual(@as(f32, 0), mean[0]);
    try testing.expectEqual(@as(f32, 0.25), mean[1]);
    try testing.expectEqual(@as(f32, 1023 * 0.25), mean[1023]);
    const variance = try f32Array(a, zip, "var", 1024);
    try testing.expectEqual(@as(f32, @bitCast(@as(u32, 0x3f3f3f3f))), variance[0]);

    try testing.expectError(error.BadSpeakerCache, f32Array(a, zip, "mean", 1023));
    try testing.expectError(error.BadSpeakerCache, f32Array(a, zip, "std", 1024));
    try testing.expectError(error.BadSpeakerCache, f32Array(a, zip, "note", 1));
    try testing.expectError(error.BadSpeakerCache, f32Array(a, "PK\x03\x04garbage", "mean", 1024));
}
