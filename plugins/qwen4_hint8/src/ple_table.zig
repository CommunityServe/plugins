//! Embedded BF16 PLE n-gram table reader and n-gram row hashing for Qwen4-35B-A3B.
//! Memory-maps the 128 BF16 `ple_embedding.ngram_embedding.shard_*.weight` slices
//! directly from disk without copying 41 GB to the GPU.

const std = @import("std");
const builtin = @import("builtin");
const tnx = @import("turbonax");

const c = struct {
    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
};
const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;
const F_RDAHEAD_DARWIN: c_int = 45;
const MADV_RANDOM_DARWIN: c_int = 1;

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

pub const MAX_HEADS: usize = 32;
pub const MAX_NGRAM_SIZE: usize = 8;

/// How the table stores one row: the one owner of a stored row's size and of its decode to BF16. The pack's
/// `ple_ngram_quant` marker picks it (config.zig); `EmbeddedBf16Table.open` checks the tensors against it.
pub const RowFormat = enum {
    /// The checkpoint's own table: `dim` BF16 values, `dim * 2` bytes.
    bf16,
    /// L4G16-B128F (TurboNAX tools/quantize/quantize_ple_ngram.py): 128 values in 72 bytes. Bytes 0..63 hold the 4-bit
    /// codes (value k in byte k / 2, even k in the low nibble), bytes 64..67 a little-endian u32 whose nibble g picks the
    /// HINT4_LUT_G16 row of values 16g..16g+15, bytes 68..71 the f32 scale s. Value k = bf16_rne(s * LUT[row][code]).
    hint4l_g16_b128f,
    /// L4G16M8-B128F (the same tool, --format hint4xl; the HINT4XL experts' 256-row table g16-m8-v1): 128 values in 76
    /// bytes. Bytes 0..63 hold the codes as above, byte 64 + g is the HINT4_LUT_G16_M8 row of values 16g..16g+15,
    /// bytes 72..75 the f32 scale s. Value k = bf16_rne(s * LUT_M8[row][code]).
    hint4xl_g16m8_b128f,

    /// Values per row of a quantized table (one block per row).
    pub const hint4l_row_width: u32 = 128;
    pub const hint4l_row_bytes: usize = 72;
    pub const hint4xl_row_bytes: usize = 76;
    /// The quantized formats a pack's `ple_ngram_quant` marker may name.
    pub const quantized = [_]RowFormat{ .hint4l_g16_b128f, .hint4xl_g16m8_b128f };

    pub fn label(self: RowFormat) []const u8 {
        return switch (self) {
            .bf16 => "BF16",
            .hint4l_g16_b128f => "HINT4L L4G16-B128F",
            .hint4xl_g16m8_b128f => "HINT4XL L4G16M8-B128F",
        };
    }

    /// The safetensors dtype of the stored shard tensors.
    pub fn dtype(self: RowFormat) []const u8 {
        return switch (self) {
            .bf16 => "BF16",
            .hint4l_g16_b128f, .hint4xl_g16m8_b128f => "U8",
        };
    }

    /// The marker's `format` value (TurboNAX quantize_ple_ngram.py Fmt.marker); null for BF16, which has no marker.
    pub fn markerFormat(self: RowFormat) ?[]const u8 {
        return switch (self) {
            .bf16 => null,
            .hint4l_g16_b128f => "L4G16-B128F",
            .hint4xl_g16m8_b128f => "L4G16M8-B128F",
        };
    }

    /// The marker's `lut` value: the TurboNAX table the rows decode with.
    pub fn lutName(self: RowFormat) []const u8 {
        return switch (self) {
            .bf16 => "",
            .hint4l_g16_b128f => "HINT4_LUT_G16",
            .hint4xl_g16m8_b128f => "HINT4_LUT_G16_M8",
        };
    }

    /// sha256 (hex) of the table's bytes as the decoder reads it; the marker names the table the rows were rounded
    /// against by the same digest (`lut_sha256`), so a pack made against another table is refused.
    pub fn lutSha256Hex(self: RowFormat) [64]u8 {
        const bytes: []const u8 = switch (self) {
            .bf16 => &.{},
            .hint4l_g16_b128f => std.mem.asBytes(&tnx.hint4l.moe.HINT4_LUT_G16),
            .hint4xl_g16m8_b128f => std.mem.asBytes(&tnx.hint4l.moe.HINT4_LUT_G16_M8),
        };
        return sha256Hex(bytes);
    }

    /// Decoded values per row for a stored tensor of shape [rows, `shape1`], or null when the shape is not this format's.
    pub fn dimOf(self: RowFormat, shape1: u64) ?u32 {
        return switch (self) {
            .bf16 => if (shape1 == 0 or shape1 > 1 << 16) null else @as(u32, @intCast(shape1)),
            .hint4l_g16_b128f, .hint4xl_g16m8_b128f => if (shape1 == self.rowBytes(hint4l_row_width)) hint4l_row_width else null,
        };
    }

    /// Stored bytes of one row of `dim` decoded values.
    pub fn rowBytes(self: RowFormat, dim: u32) usize {
        return switch (self) {
            .bf16 => @as(usize, dim) * 2,
            .hint4l_g16_b128f => hint4l_row_bytes,
            .hint4xl_g16m8_b128f => hint4xl_row_bytes,
        };
    }

    /// Decode one stored row `src` (`rowBytes` bytes) into `dst` (`dim` BF16 values).
    pub inline fn decodeRow(self: RowFormat, src: []const u8, dst: []u16) void {
        switch (self) {
            .bf16 => @memcpy(std.mem.sliceAsBytes(dst), src),
            .hint4l_g16_b128f => decodeHint4lRow(src[0..hint4l_row_bytes], dst[0..hint4l_row_width]),
            .hint4xl_g16m8_b128f => decodeHint4xlRow(src[0..hint4xl_row_bytes], dst[0..hint4l_row_width]),
        }
    }
};

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return hexOf(digest);
}

fn hexOf(digest: [32]u8) [64]u8 {
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |byte, i| {
        out[2 * i] = hex[byte >> 4];
        out[2 * i + 1] = hex[byte & 15];
    }
    return out;
}

/// IEEE f32 -> bf16, round to nearest even (TurboNAX formats/common.py bf16_round).
pub inline fn bf16Rne(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

/// One group of 16 values: the 16 levels of table row `row` times `scale`, rounded to bf16, picked by 8 bytes of codes.
inline fn decodeGroup(row: *const [16]i8, scale: f32, codes: *const [8]u8, dst: *[16]u16) void {
    var vals: [16]u16 = undefined;
    for (0..16) |c_i| vals[c_i] = bf16Rne(scale * @as(f32, @floatFromInt(row[c_i])));
    for (0..8) |b_i| {
        dst[2 * b_i] = vals[codes[b_i] & 15];
        dst[2 * b_i + 1] = vals[codes[b_i] >> 4];
    }
}

fn decodeHint4lRow(src: *const [72]u8, dst: *[128]u16) void {
    const lut = &tnx.hint4l.moe.HINT4_LUT_G16;
    const sel = std.mem.readInt(u32, src[64..68], .little);
    const scale: f32 = @bitCast(std.mem.readInt(u32, src[68..72], .little));
    for (0..8) |g| decodeGroup(&lut[(sel >> @intCast(4 * g)) & 15], scale, src[g * 8 ..][0..8], dst[g * 16 ..][0..16]);
}

fn decodeHint4xlRow(src: *const [76]u8, dst: *[128]u16) void {
    const lut = &tnx.hint4l.moe.HINT4_LUT_G16_M8;
    const scale: f32 = @bitCast(std.mem.readInt(u32, src[72..76], .little));
    for (0..8) |g| decodeGroup(&lut[src[64 + g]], scale, src[g * 8 ..][0..8], dst[g * 16 ..][0..16]);
}

var g_ple_workers: std.atomic.Value(u8) = .init(0); // 0=unset
var g_ple_fast_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_ple_superpage_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_ngram_offload_fast: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off('0')
var g_ngram_cache_mb: std.atomic.Value(u32) = .init(std.math.maxInt(u32)); // maxInt=unset
var g_ngram_io_threads: std.atomic.Value(u8) = .init(0); // 0=unset
var g_ngram_nocache: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_offload_init_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_ple_pool_init_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;

pub fn pleFastEnabled() bool {
    const cached = g_ple_fast_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_FAST")) |v| v[0] == '1' else false;
    g_ple_fast_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn pleFastWorkers() usize {
    if (std.c.getenv("TNX_PLE_WORKERS") != null) return pleGatherWorkers();
    return 16;
}

pub fn pleGatherWorkers() usize {
    const cached = g_ple_workers.load(.monotonic);
    if (cached != 0) return @intCast(cached);
    const val: usize = if (std.c.getenv("TNX_PLE_WORKERS")) |raw| blk: {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(usize, trimmed, 10) catch 8;
        break :blk std.math.clamp(parsed, 1, 32);
    } else 8;
    g_ple_workers.store(@intCast(val), .monotonic);
    return val;
}

fn pleSuperpageEnabled() bool {
    const cached = g_ple_superpage_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_PLE_SUPERPAGE")) |v| v[0] == '1' else false;
    g_ple_superpage_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn envSpan(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// `MLX_SERVE_QWEN4_NGRAM_OFFLOAD_FAST` (`raw`, null when unset): on unless the value starts with 0.
pub fn parseOffloadFast(raw: ?[]const u8) bool {
    const val = raw orelse return true;
    return !(val.len > 0 and val[0] == '0');
}

pub fn offloadFastEnabled() bool {
    const cached = g_ngram_offload_fast.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = parseOffloadFast(envSpan("MLX_SERVE_QWEN4_NGRAM_OFFLOAD_FAST"));
    g_ngram_offload_fast.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// `MLX_SERVE_QWEN4_NGRAM_CACHE_MB` (`raw`, null when unset): the offload LRU cache size, 256 MB by default, at most 4096.
pub fn parseNgramCacheMb(raw: ?[]const u8) u32 {
    const val = raw orelse return 256;
    const parsed = std.fmt.parseInt(u32, std.mem.trim(u8, val, " \t\r\n"), 10) catch 256;
    return @min(parsed, 4096);
}

pub fn ngramCacheMb() u32 {
    const cached = g_ngram_cache_mb.load(.monotonic);
    if (cached != std.math.maxInt(u32)) return cached;
    const val = parseNgramCacheMb(envSpan("MLX_SERVE_QWEN4_NGRAM_CACHE_MB"));
    g_ngram_cache_mb.store(val, .monotonic);
    return val;
}

/// `MLX_SERVE_QWEN4_NGRAM_IO_THREADS` (`raw`, null when unset): the offload read threads, 32 by default, 1 to 64.
pub fn parseNgramIoThreads(raw: ?[]const u8) usize {
    const val = raw orelse return 32;
    const parsed = std.fmt.parseInt(usize, std.mem.trim(u8, val, " \t\r\n"), 10) catch 32;
    return std.math.clamp(parsed, 1, 64);
}

pub fn ngramIoThreads() usize {
    const cached = g_ngram_io_threads.load(.monotonic);
    if (cached != 0) return @intCast(cached);
    const val = parseNgramIoThreads(envSpan("MLX_SERVE_QWEN4_NGRAM_IO_THREADS"));
    g_ngram_io_threads.store(@intCast(val), .monotonic);
    return val;
}

pub fn ngramNoCacheEnabled() bool {
    const cached = g_ngram_nocache.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_NGRAM_NOCACHE")) |v| v[0] == '1' else false;
    g_ngram_nocache.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn splitmix64(v0: u64) u64 {
    var v = v0 +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u32) u64 {
    var p = start;
    for (0..count) |_| {
        p += 1;
        while (!isPrime(p)) p += 1;
    }
    return p;
}

pub const NgramHash = struct {
    ngram_size: u32,
    heads_per_ngram: u32,
    n_heads: u32,
    eos: u32,
    multipliers: [MAX_NGRAM_SIZE]i64 = @splat(0),
    vocab: [MAX_HEADS]i64 = @splat(0),
    offsets: [MAX_HEADS]i64 = @splat(0),
    total_rows: u64 = 0,

    pub fn init(unigram_vocab: u32, ngram_size: u32, heads_per_ngram: u32, vocab_base: u64, divisor: u64, seed: u64, ple_layer_index: u32, eos: u32) !NgramHash {
        if (ngram_size < 2 or ngram_size > MAX_NGRAM_SIZE) return error.InvalidQwen4NgramSize;
        if (heads_per_ngram == 0 or (ngram_size - 1) * heads_per_ngram > MAX_HEADS) return error.InvalidQwen4NgramHeads;
        if (divisor == 0 or vocab_base < 2) return error.InvalidQwen4NgramVocab;

        var h: NgramHash = .{
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .n_heads = (ngram_size - 1) * heads_per_ngram,
            .eos = eos,
        };
        const max_long: u64 = (1 << 63) - 1;
        const half_bound: u64 = @max(1, (max_long / @max(unigram_vocab, 1)) / 2);
        const base_seed: u64 = seed +% PRIME_1 *% ple_layer_index;
        for (0..ngram_size) |i| {
            const v = base_seed +% SPLITMIX_GAMMA *% (@as(u64, i) + 1);
            h.multipliers[i] = @intCast(2 * (splitmix64(v) % half_bound) + 1);
        }
        var total: u64 = 0;
        for (0..h.n_heads) |i| {
            const global = ple_layer_index * h.n_heads + @as(u32, @intCast(i));
            const size = nthPrimeAfter(vocab_base - 1, global + 1);
            h.vocab[i] = @intCast(size);
            h.offsets[i] = @intCast(total);
            total += size;
        }
        h.total_rows = (total + divisor - 1) / divisor * divisor;
        return h;
    }

    pub fn rowIds(self: *const NgramHash, prev: []const u32, ids: []const u32, out: []i64) void {
        const ctx: usize = self.ngram_size - 1;
        std.debug.assert(prev.len == ctx and out.len == ids.len * self.n_heads);
        var last_eos: i64 = -1;
        var t: usize = 0;
        while (t < ctx + ids.len) : (t += 1) {
            const tok = if (t < prev.len) prev[t] else ids[t - prev.len];
            if (t >= ctx) {
                const seg_pos: i64 = @as(i64, @intCast(t)) - (last_eos + 1);
                var mixed: i64 = @as(i64, tok) *% self.multipliers[0];
                const row = out[(t - ctx) * self.n_heads ..][0..self.n_heads];
                var n: usize = 2;
                var pos: usize = 1;
                while (n <= self.ngram_size) : (n += 1) {
                    while (pos < n) : (pos += 1) {
                        const shifted: u32 = if (seg_pos >= @as(i64, @intCast(pos)) and t >= pos)
                            (if (t - pos < prev.len) prev[t - pos] else ids[(t - pos) - prev.len])
                        else
                            self.eos;
                        mixed ^= @as(i64, shifted) *% self.multipliers[pos];
                    }
                    const h0 = (n - 2) * self.heads_per_ngram;
                    for (h0..h0 + self.heads_per_ngram) |hh| {
                        row[hh] = @mod(mixed, self.vocab[hh]) + self.offsets[hh];
                    }
                }
            }
            if (tok == self.eos) last_eos = @intCast(t);
        }
    }
};

pub fn embeddedShardName(name: []const u8) ?struct { layer: u32, shard: u32 } {
    const marker = ".ple.ple_embedding.ngram_embedding.shard_";
    const mpos = std.mem.indexOf(u8, name, marker) orelse return null;
    if (!std.mem.endsWith(u8, name, ".weight")) return null;
    const before = name[0..mpos];
    const dot = std.mem.lastIndexOfScalar(u8, before, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, before[dot + 1 ..], 10) catch return null;
    const after = name[mpos + marker.len .. name.len - ".weight".len];
    if (after.len == 0) return null;
    const shard = std.fmt.parseInt(u32, after, 10) catch return null;
    return .{ .layer = layer, .shard = shard };
}

pub fn isUnusedModelKey(name: []const u8) bool {
    if (embeddedShardName(name) != null) return true;
    if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.")) return true;
    return false;
}

const MappedFile = struct {
    fd: c_int,
    map: []align(std.heap.page_size_min) const u8,
};

const ShardSlice = struct {
    first_row: u64,
    rows: u64,
    file_idx: usize,
    data_off: usize,
};

const LocatedSlice = struct { slice: *const ShardSlice, local: u64 };

fn locateSlice(shards: []const ShardSlice, rows_total: u64, row: u64) LocatedSlice {
    std.debug.assert(row < rows_total);
    var lo: usize = 0;
    var hi: usize = shards.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (shards[mid].first_row <= row) lo = mid else hi = mid;
    }
    return .{ .slice = &shards[lo], .local = row - shards[lo].first_row };
}

const RowPosPair = struct {
    row_id: u64,
    pos: u32,
};

const ReadItem = struct {
    row_id: u64,
    fd: c_int,
    file_off: u64,
    run_start: u32,
    run_end: u32,
};

/// Bounded in-RAM hot-row LRU cache keyed by `u64` row id. Not thread-safe on its own;
/// callers hold `OffloadState.lru_mu` around batch lookups and batch inserts.
pub const OffloadLru = struct {
    const NIL: u32 = std.math.maxInt(u32);
    pub const OVERHEAD: usize = 28;

    allocator: std.mem.Allocator,
    row_bytes: usize,
    cap: u32,
    used: u32 = 0,
    keys: []u64,
    data: []u8,
    hnext: []u32,
    prev: []u32,
    next: []u32,
    buckets: []u32,
    shift: u6,
    head: u32 = NIL,
    tail: u32 = NIL,

    pub fn init(allocator: std.mem.Allocator, budget: u64, row_bytes: usize) !?OffloadLru {
        if (row_bytes == 0) return null;
        const n64 = budget / (row_bytes + OVERHEAD);
        if (n64 < 2) return null;
        const n: u32 = @intCast(@min(n64, NIL - 1));
        var nb: u64 = 2;
        var bits: u6 = 1;
        while (nb < n) {
            nb <<= 1;
            bits += 1;
        }
        const keys = try allocator.alloc(u64, n);
        errdefer allocator.free(keys);
        const data = try allocator.alloc(u8, @as(usize, n) * row_bytes);
        errdefer allocator.free(data);
        const hnext = try allocator.alloc(u32, n);
        errdefer allocator.free(hnext);
        const prev = try allocator.alloc(u32, n);
        errdefer allocator.free(prev);
        const next = try allocator.alloc(u32, n);
        errdefer allocator.free(next);
        const buckets = try allocator.alloc(u32, @intCast(nb));
        @memset(buckets, NIL);
        return .{
            .allocator = allocator,
            .row_bytes = row_bytes,
            .cap = n,
            .keys = keys,
            .data = data,
            .hnext = hnext,
            .prev = prev,
            .next = next,
            .buckets = buckets,
            .shift = @intCast(64 - @as(u7, bits)),
        };
    }

    pub fn deinit(self: *OffloadLru) void {
        self.allocator.free(self.buckets);
        self.allocator.free(self.next);
        self.allocator.free(self.prev);
        self.allocator.free(self.hnext);
        self.allocator.free(self.data);
        self.allocator.free(self.keys);
    }

    fn bucketOf(self: *const OffloadLru, key: u64) usize {
        return @intCast((key *% SPLITMIX_GAMMA) >> self.shift);
    }

    fn find(self: *const OffloadLru, key: u64) ?u32 {
        var slot = self.buckets[self.bucketOf(key)];
        while (slot != NIL) : (slot = self.hnext[slot]) {
            if (self.keys[slot] == key) return slot;
        }
        return null;
    }

    fn unlinkList(self: *OffloadLru, slot: u32) void {
        const p = self.prev[slot];
        const n = self.next[slot];
        if (p != NIL) self.next[p] = n else self.head = n;
        if (n != NIL) self.prev[n] = p else self.tail = p;
    }

    fn pushFront(self: *OffloadLru, slot: u32) void {
        self.prev[slot] = NIL;
        self.next[slot] = self.head;
        if (self.head != NIL) self.prev[self.head] = slot;
        self.head = slot;
        if (self.tail == NIL) self.tail = slot;
    }

    fn touch(self: *OffloadLru, slot: u32) void {
        if (self.head == slot) return;
        self.unlinkList(slot);
        self.pushFront(slot);
    }

    fn unlinkHash(self: *OffloadLru, slot: u32) void {
        const bk = self.bucketOf(self.keys[slot]);
        var p: u32 = NIL;
        var x = self.buckets[bk];
        while (x != NIL and x != slot) : (x = self.hnext[x]) p = x;
        if (x == NIL) return;
        if (p == NIL) self.buckets[bk] = self.hnext[slot] else self.hnext[p] = self.hnext[slot];
    }

    pub fn put(self: *OffloadLru, key: u64, src: []const u8) bool {
        std.debug.assert(src.len == self.row_bytes);
        if (self.find(key)) |slot| {
            self.touch(slot);
            return false;
        }
        var slot: u32 = undefined;
        var evicted = false;
        if (self.used < self.cap) {
            slot = self.used;
            self.used += 1;
        } else {
            slot = self.tail;
            self.unlinkList(slot);
            self.unlinkHash(slot);
            evicted = true;
        }
        self.keys[slot] = key;
        const bk = self.bucketOf(key);
        self.hnext[slot] = self.buckets[bk];
        self.buckets[bk] = slot;
        self.pushFront(slot);
        @memcpy(self.data[@as(usize, slot) * self.row_bytes ..][0..self.row_bytes], src);
        return evicted;
    }

    pub fn get(self: *OffloadLru, key: u64, dst: []u8) bool {
        std.debug.assert(dst.len == self.row_bytes);
        const slot = self.find(key) orelse return false;
        self.touch(slot);
        @memcpy(dst, self.data[@as(usize, slot) * self.row_bytes ..][0..self.row_bytes]);
        return true;
    }

    /// Valid only while caller holds `OffloadState.lru_mu`.
    pub fn getPtr(self: *OffloadLru, key: u64) ?[]const u8 {
        const slot = self.find(key) orelse return null;
        self.touch(slot);
        return self.data[@as(usize, slot) * self.row_bytes ..][0..self.row_bytes];
    }

    pub fn contains(self: *const OffloadLru, key: u64) bool {
        return self.find(key) != null;
    }
};

const OffloadPool = struct {
    const Job = struct {
        items: []const ReadItem,
        files: []const MappedFile,
        shards: []const ShardSlice,
        rows_total: u64,
        dim: usize,
        row_bytes: usize,
        format: RowFormat,
        pairs: []const RowPosPair,
        miss_buf: []u8,
        out_u16: []u16,
        chunk_size: usize,
        next_idx: std.atomic.Value(usize),
    };

    threads: []std.Thread = &.{},
    n_threads_active: usize = 0,
    exec_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work_cond: std.c.pthread_cond_t = .{},
    done_cond: std.c.pthread_cond_t = .{},
    shutdown: bool = false,
    job_gen: u64 = 0,
    workers_pending: usize = 0,
    active_job: ?*Job = null,

    fn initInPlace(self: *OffloadPool, allocator: std.mem.Allocator, io_threads: usize) !void {
        const count = std.math.clamp(io_threads, 1, 64);
        self.threads = try allocator.alloc(std.Thread, count);
        var made: usize = 0;
        errdefer {
            _ = std.c.pthread_mutex_lock(&self.mu);
            self.shutdown = true;
            _ = std.c.pthread_cond_broadcast(&self.work_cond);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            for (self.threads[0..made]) |th| th.join();
            allocator.free(self.threads);
            self.threads = &.{};
            self.n_threads_active = 0;
        }
        for (self.threads) |*th| {
            th.* = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
            made += 1;
        }
        self.n_threads_active = made;
    }

    fn deinit(self: *OffloadPool, allocator: std.mem.Allocator) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.shutdown = true;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        for (self.threads[0..self.n_threads_active]) |th| th.join();
        if (self.threads.len > 0) allocator.free(self.threads);
        self.threads = &.{};
        self.n_threads_active = 0;
        _ = std.c.pthread_cond_destroy(&self.work_cond);
        _ = std.c.pthread_cond_destroy(&self.done_cond);
        _ = std.c.pthread_mutex_destroy(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.exec_mu);
    }

    fn processJob(job: *Job) void {
        while (true) {
            const start = job.next_idx.fetchAdd(job.chunk_size, .acq_rel);
            if (start >= job.items.len) return;
            const end = @min(start + job.chunk_size, job.items.len);
            for (start..end) |item_idx| {
                const item = job.items[item_idx];
                const dst_row = job.miss_buf[item_idx * job.row_bytes ..][0..job.row_bytes];
                var got: usize = 0;
                var read_ok = true;
                while (got < job.row_bytes) {
                    const rc = std.c.pread(item.fd, dst_row[got..].ptr, job.row_bytes - got, @intCast(item.file_off + got));
                    if (rc < 0) {
                        if (std.posix.errno(rc) == .INTR) continue;
                        read_ok = false;
                        break;
                    }
                    if (rc == 0) {
                        read_ok = false;
                        break;
                    }
                    got += @intCast(rc);
                }
                if (!read_ok) {
                    const where = locateSlice(job.shards, job.rows_total, item.row_id);
                    const src_off = where.slice.data_off + @as(usize, @intCast(where.local)) * job.row_bytes;
                    const src = job.files[where.slice.file_idx].map[src_off .. src_off + job.row_bytes];
                    @memcpy(dst_row, src);
                }
                for (job.pairs[item.run_start..item.run_end]) |pr| {
                    job.format.decodeRow(dst_row, job.out_u16[@as(usize, pr.pos) * job.dim ..][0..job.dim]);
                }
            }
        }
    }

    fn workerMain(self: *OffloadPool) void {
        var seen_gen: u64 = 0;
        _ = std.c.pthread_mutex_lock(&self.mu);
        while (true) {
            while (!self.shutdown and (self.active_job == null or self.job_gen == seen_gen)) {
                _ = std.c.pthread_cond_wait(&self.work_cond, &self.mu);
            }
            if (self.shutdown and self.active_job == null) {
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            }
            const job = self.active_job.?;
            seen_gen = self.job_gen;
            _ = std.c.pthread_mutex_unlock(&self.mu);

            processJob(job);

            _ = std.c.pthread_mutex_lock(&self.mu);
            self.workers_pending -= 1;
            if (self.workers_pending == 0) {
                self.active_job = null;
                _ = std.c.pthread_cond_signal(&self.done_cond);
            }
            if (self.shutdown and self.active_job == null) {
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            }
        }
    }

    fn exec(
        self: *OffloadPool,
        items: []const ReadItem,
        files: []const MappedFile,
        shards: []const ShardSlice,
        rows_total: u64,
        dim: usize,
        row_bytes: usize,
        format: RowFormat,
        pairs: []const RowPosPair,
        miss_buf: []u8,
        out_u16: []u16,
    ) void {
        if (items.len == 0) return;
        const n_workers = if (self.n_threads_active == 0) 1 else self.n_threads_active + 1;
        const chunk_size: usize = @max(@as(usize, 1), @min(@as(usize, 16), items.len / (n_workers * 4)));
        var job = Job{
            .items = items,
            .files = files,
            .shards = shards,
            .rows_total = rows_total,
            .dim = dim,
            .row_bytes = row_bytes,
            .format = format,
            .pairs = pairs,
            .miss_buf = miss_buf,
            .out_u16 = out_u16,
            .chunk_size = chunk_size,
            .next_idx = .init(0),
        };
        if (items.len == 1 or self.n_threads_active == 0) {
            processJob(&job);
            return;
        }

        _ = std.c.pthread_mutex_lock(&self.exec_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.exec_mu);

        _ = std.c.pthread_mutex_lock(&self.mu);
        self.active_job = &job;
        self.job_gen +%= 1;
        self.workers_pending = self.n_threads_active;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);

        processJob(&job);

        _ = std.c.pthread_mutex_lock(&self.mu);
        while (self.workers_pending > 0) {
            _ = std.c.pthread_cond_wait(&self.done_cond, &self.mu);
        }
        self.active_job = null;
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }
};

pub const OffloadInfo = struct {
    cache_mb: u32,
    lru_cap: u32,
    io_threads: usize,
    lookups: u64,
    lru_hits: u64,
    coalesced: u64,
    disk_reads: u64,
};

const OffloadState = struct {
    allocator: std.mem.Allocator,
    cache_mb: u32,
    io_threads: usize,
    lru_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    lru: ?OffloadLru = null,
    pool: OffloadPool = .{},
    lookups: std.atomic.Value(u64) = .init(0),
    lru_hits: std.atomic.Value(u64) = .init(0),
    coalesced: std.atomic.Value(u64) = .init(0),
    disk_reads: std.atomic.Value(u64) = .init(0),

    fn init(allocator: std.mem.Allocator, rows_total: u64, row_bytes: usize, cache_mb: u32, io_threads: usize) !*OffloadState {
        const st = try allocator.create(OffloadState);
        errdefer allocator.destroy(st);
        const req_budget: u64 = @as(u64, cache_mb) * 1024 * 1024;
        const max_useful_budget: u64 = rows_total *| (@as(u64, row_bytes) + OffloadLru.OVERHEAD);
        const budget: u64 = @min(req_budget, max_useful_budget);
        var lru = try OffloadLru.init(allocator, budget, row_bytes);
        errdefer if (lru) |*l| l.deinit();
        st.* = .{
            .allocator = allocator,
            .cache_mb = cache_mb,
            .io_threads = std.math.clamp(io_threads, 1, 64),
            .lru = lru,
        };
        errdefer _ = std.c.pthread_mutex_destroy(&st.lru_mu);
        try st.pool.initInPlace(allocator, st.io_threads);
        return st;
    }

    fn deinit(self: *OffloadState) void {
        self.pool.deinit(self.allocator);
        if (self.lru) |*l| l.deinit();
        _ = std.c.pthread_mutex_destroy(&self.lru_mu);
        self.allocator.destroy(self);
    }
};

fn applyOffloadFileHints(files: []const MappedFile) void {
    if (comptime !builtin.os.tag.isDarwin()) return;
    const nocache = ngramNoCacheEnabled();
    for (files) |mf| {
        _ = std.c.fcntl(mf.fd, F_RDAHEAD_DARWIN, @as(c_int, 0));
        if (mf.map.len > 0) {
            _ = c.madvise(@ptrCast(@constCast(mf.map.ptr)), mf.map.len, MADV_RANDOM_DARWIN);
        }
        if (nocache) {
            _ = std.c.fcntl(mf.fd, std.c.F.NOCACHE, @as(c_int, 1));
        }
    }
}

/// Where the PLE n-gram table lives. `off`: on disk, rows read per lookup (through the offload LRU cache when
/// `offloadFastEnabled`). `auto`: read into memory once at load where it fits (`residentFits`). `wired`: `auto`, then
/// the copy is mlock'd.
pub const ResidentMode = enum {
    off,
    auto,
    wired,

    /// The mode's name in the load log.
    pub fn label(self: ResidentMode) []const u8 {
        return switch (self) {
            .off => "offload",
            .auto => "resident",
            .wired => "wired",
        };
    }
};

pub const ResidentSetting = struct {
    mode: ResidentMode,
    /// True when `MLX_SERVE_QWEN4_NGRAM_RESIDENT` chose the mode, false when the default chose it.
    from_env: bool,
};

/// The one owner of the PLE n-gram table's placement. `raw` is `MLX_SERVE_QWEN4_NGRAM_RESIDENT`, null when unset;
/// `format` is the table's row format. Unset or empty: the format's default. A BF16 table (41 GB) stays on disk and only
/// the offload cache is held in memory (`off`); a HINT4L or HINT4XL table (11.5 or 12.2 GB, the size of stock's in-memory
/// 4-bit table) is held resident (`auto`). `1` or `auto`: resident; `wired`: resident and mlock'd; `0` or `off`: off. Any other value
/// refuses the load.
pub fn resolveResidentMode(raw: ?[]const u8, format: RowFormat) !ResidentSetting {
    const val = raw orelse "";
    if (val.len == 0) return .{ .mode = switch (format) {
        .bf16 => .off,
        .hint4l_g16_b128f, .hint4xl_g16m8_b128f => .auto,
    }, .from_env = false };
    const mode: ResidentMode = if (std.mem.eql(u8, val, "auto") or std.mem.eql(u8, val, "1"))
        .auto
    else if (std.mem.eql(u8, val, "0") or std.mem.eql(u8, val, "off"))
        .off
    else if (std.mem.eql(u8, val, "wired"))
        .wired
    else
        return error.InvalidNgramResidentSetting;
    return .{ .mode = mode, .from_env = true };
}

/// The resident weight bytes `residentBytes` (serve.zig) reports for a pack whose safetensors total `shards` bytes: the
/// total less the vision tower and, unless held in memory, the n-gram table. A BF16 table keeps the earlier rule, the total
/// less a fixed 44 GiB (its 40.96 GB plus the vision tower) whatever the mode. A HINT4L or HINT4XL table in the pack leaves
/// out the same vision share, and the table only when it stays on disk (`off`). A table in its own directory
/// (`external`, resolveTableDir) is not in `shards`, so it is added when held.
pub fn residentPackBytes(shards: u64, format: RowFormat, mode: ResidentMode, table_rows: u64, external: bool) u64 {
    const bf16_table_and_vision: u64 = 44 * 1024 * 1024 * 1024;
    const held = mode != .off;
    return switch (format) {
        .bf16 => if (shards > bf16_table_and_vision) shards - bf16_table_and_vision else shards,
        .hint4l_g16_b128f, .hint4xl_g16m8_b128f => blk: {
            const vision = bf16_table_and_vision -| table_rows *| RowFormat.bf16.rowBytes(RowFormat.hint4l_row_width);
            const table = table_rows *| format.rowBytes(RowFormat.hint4l_row_width);
            if (external) break :blk (shards -| vision) +| (if (held) table else 0);
            const cap = vision + if (held) 0 else table;
            break :blk if (shards > cap) shards - cap else shards;
        },
    };
}

/// A pack's `ple_ngram_table` block (config.zig): the n-gram table lives in its own directory (and HF repo), not in the
/// pack. `dir` is the directory's name, looked for next to the pack; `sha256` the digest of the table's
/// `ple_ngram_table.json`, which names its format and files.
pub const ExternalTable = struct {
    present: bool = false,
    repo_buf: [128]u8 = undefined,
    repo_len: usize = 0,
    dir_buf: [128]u8 = undefined,
    dir_len: usize = 0,
    sha256: [64]u8 = undefined,

    pub fn repo(self: *const ExternalTable) []const u8 {
        return self.repo_buf[0..self.repo_len];
    }

    pub fn dir(self: *const ExternalTable) []const u8 {
        return self.dir_buf[0..self.dir_len];
    }
};

/// The file a table directory carries: its format (the `ple_ngram_quant` marker), rows, shards and files.
pub const table_manifest = "ple_ngram_table.json";

pub const TableKind = enum {
    /// MLX_SERVE_QWEN4_NGRAM_TABLE named the directory.
    env,
    /// The pack holds the shard tensors itself (every pack before the table had its own repo).
    in_pack,
    /// The directory the pack's `ple_ngram_table` names, next to the pack.
    sibling,
};

pub const TableLocation = struct { kind: TableKind, dir: []const u8 };

/// The one owner of where the PLE n-gram table's files are. In order: `env_dir` (MLX_SERVE_QWEN4_NGRAM_TABLE), the pack
/// itself when its index names the shard tensors, then `<the pack's parent>/<ext.dir>` when the pack names an external
/// table. `buf` holds a sibling path. None: error.NgramTableNotFound (load.zig logs the repo to download and both ways to
/// point at it).
pub fn resolveTableDir(allocator: std.mem.Allocator, buf: []u8, model_dir: []const u8, env_dir: ?[]const u8, ext: *const ExternalTable) !TableLocation {
    if (env_dir) |d| if (d.len > 0) return .{ .kind = .env, .dir = d };
    if (try packHasShards(allocator, model_dir)) return .{ .kind = .in_pack, .dir = model_dir };
    if (!ext.present) return error.NgramTableNotFound;
    var end = model_dir.len;
    while (end > 1 and model_dir[end - 1] == '/') end -= 1;
    const parent = if (std.mem.lastIndexOfScalar(u8, model_dir[0..end], '/')) |i| (if (i == 0) "/" else model_dir[0..i]) else ".";
    const sib = try std.fmt.bufPrint(buf, "{s}/{s}", .{ parent, ext.dir() });
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = std.Io.Dir.cwd().openDir(io, sib, .{}) catch return error.NgramTableNotFound;
    d.close(io);
    return .{ .kind = .sibling, .dir = sib };
}

fn packHasShards(allocator: std.mem.Allocator, model_dir: []const u8) !bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    const idx = try dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(idx);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsIndex;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (wm != .object) return error.InvalidSafetensorsIndex;
    var it = wm.object.iterator();
    while (it.next()) |e| if (embeddedShardName(e.key_ptr.*) != null) return true;
    return false;
}

/// Check a table directory outside the pack (`loc.kind` env or sibling) against what the pack expects: its
/// `ple_ngram_table.json` names the pack's row format (format, row bytes, table digest), and, when the pack names a
/// table, the file's sha256 is the pack's `ple_ngram_table.sha256`. A table in the pack is the pack's own: no check.
pub fn checkTableDir(allocator: std.mem.Allocator, loc: TableLocation, format: RowFormat, ext: *const ExternalTable) !void {
    if (loc.kind == .in_pack) return;
    if (format == .bf16) return error.NgramTableFormatMismatch; // only a quantized table lives outside a pack
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.cwd().openDir(io, loc.dir, .{}) catch return error.NgramTableNotFound;
    defer dir.close(io);
    const bytes = dir.readFileAlloc(io, table_manifest, allocator, .limited(1024 * 1024)) catch return error.NgramTableNotFound;
    defer allocator.free(bytes);
    if (ext.present) {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        const hex = hexOf(digest);
        if (!std.mem.eql(u8, &hex, &ext.sha256)) return error.NgramTableShaMismatch;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return error.NgramTableFormatMismatch;
    defer parsed.deinit();
    if (parsed.value != .object) return error.NgramTableFormatMismatch;
    const fv = parsed.value.object.get("format") orelse return error.NgramTableFormatMismatch;
    if (fv != .object) return error.NgramTableFormatMismatch;
    const name = fv.object.get("format") orelse return error.NgramTableFormatMismatch;
    const lut_sha = fv.object.get("lut_sha256") orelse return error.NgramTableFormatMismatch;
    const rb = fv.object.get("row_bytes") orelse return error.NgramTableFormatMismatch;
    const want_lut = format.lutSha256Hex();
    if (name != .string or !std.mem.eql(u8, name.string, format.markerFormat().?) or
        lut_sha != .string or !std.mem.eql(u8, lut_sha.string, &want_lut) or
        rb != .integer or rb.integer != @as(i64, @intCast(format.rowBytes(RowFormat.hint4l_row_width))))
        return error.NgramTableFormatMismatch;
}

pub fn residentFits(other_bytes: u64, table_bytes: u64, total_ram: u64) bool {
    if (total_ram == 0) return false;
    return (other_bytes +| table_bytes) <= (total_ram - total_ram / 8);
}

pub fn totalRamBytes() u64 {
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", @ptrCast(&mem), &len, null, 0) != 0) return 0;
    return mem;
}

/// Persistent 16 KB page-aligned mmap slot for zero-copy MLX array wrapping across async GPU execution.
pub const PleMmapSlot = struct {
    mem: []align(std.heap.page_size_min) u8 = &.{},
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cond: std.c.pthread_cond_t = .{},
    in_use_by_gpu: bool = false,
    dtor_fired_cur: bool = false,
    pool_alive: bool = true,

    pub fn create() !*PleMmapSlot {
        const s = try std.heap.c_allocator.create(PleMmapSlot);
        s.* = .{};
        return s;
    }

    pub fn releaseFromPool(self: *PleMmapSlot) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.pool_alive = false;
        const can_free = !self.in_use_by_gpu;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (can_free) {
            if (self.mem.len > 0) std.posix.munmap(self.mem);
            _ = std.c.pthread_cond_destroy(&self.cond);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    pub fn waitAndAcquire(self: *PleMmapSlot, need_bytes: usize) !void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        while (self.in_use_by_gpu) {
            _ = std.c.pthread_cond_wait(&self.cond, &self.mu);
        }
        self.in_use_by_gpu = true;
        self.dtor_fired_cur = false;
        _ = std.c.pthread_mutex_unlock(&self.mu);

        if (need_bytes > self.mem.len) {
            if (self.mem.len > 0) {
                std.posix.munmap(self.mem);
                self.mem = &.{};
            }
            const page = std.heap.pageSize();
            const cap = std.mem.alignForward(usize, @max(need_bytes, page), page);
            self.mem = std.posix.mmap(null, cap, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch |err| {
                self.releaseUnused();
                return err;
            };
        }
    }

    pub fn releaseUnused(self: *PleMmapSlot) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.in_use_by_gpu = false;
        _ = std.c.pthread_cond_broadcast(&self.cond);
        const should_destroy = !self.pool_alive;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (should_destroy) {
            if (self.mem.len > 0) std.posix.munmap(self.mem);
            _ = std.c.pthread_cond_destroy(&self.cond);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    pub fn releaseIfNotFired(self: *PleMmapSlot) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        const need_rel = self.in_use_by_gpu and !self.dtor_fired_cur;
        if (need_rel) {
            self.in_use_by_gpu = false;
            _ = std.c.pthread_cond_broadcast(&self.cond);
        }
        const should_destroy = !self.pool_alive and !self.in_use_by_gpu;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (should_destroy) {
            if (self.mem.len > 0) std.posix.munmap(self.mem);
            _ = std.c.pthread_cond_destroy(&self.cond);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    pub fn onMlxRelease(payload: ?*anyopaque) callconv(.c) void {
        const slot: *PleMmapSlot = @ptrCast(@alignCast(payload orelse return));
        _ = std.c.pthread_mutex_lock(&slot.mu);
        slot.dtor_fired_cur = true;
        slot.in_use_by_gpu = false;
        _ = std.c.pthread_cond_broadcast(&slot.cond);
        const should_destroy = !slot.pool_alive;
        _ = std.c.pthread_mutex_unlock(&slot.mu);
        if (should_destroy) {
            if (slot.mem.len > 0) std.posix.munmap(slot.mem);
            _ = std.c.pthread_cond_destroy(&slot.cond);
            _ = std.c.pthread_mutex_destroy(&slot.mu);
            std.heap.c_allocator.destroy(slot);
        }
    }
};

/// Persistent 16-worker pool for fast PLE n-gram hash + BF16 row gather with ring-buffered prefetch
/// (`PREF_DIST=16`), per-worker local `eos_dist` scan (zero cross-thread atomics), aligned `@Vector(8, u16)`
/// row copies, and a double-buffered 16 KB-page-aligned `mmap` slot pair.
pub const PleGatherPool = struct {
    pub const PREF_DIST: usize = 16;

    pub const Job = struct {
        held: []const u8,
        hash: *const NgramHash,
        prev: [MAX_NGRAM_SIZE]u32,
        ids: []const u32,
        out_u16: []u16,
        dim: usize,
        row_bytes: usize,
        format: RowFormat,
        ctx_len: usize,
        worker_count: usize,
        gather_ns: i64 = 0,
    };

    allocator: std.mem.Allocator,
    threads: []std.Thread = &.{},
    n_threads_active: usize = 0,
    slots: [2]*PleMmapSlot,
    next_slot: usize = 0,
    exec_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work_cond: std.c.pthread_cond_t = .{},
    done_cond: std.c.pthread_cond_t = .{},
    shutdown: bool = false,
    job_gen: u64 = 0,
    workers_pending: usize = 0,
    active_job: ?*Job = null,
    job_storage: Job = undefined,

    pub fn create(allocator: std.mem.Allocator, num_workers: usize) !*PleGatherPool {
        const self = try allocator.create(PleGatherPool);
        errdefer allocator.destroy(self);

        const s0 = try PleMmapSlot.create();
        errdefer s0.releaseFromPool();
        const s1 = try PleMmapSlot.create();
        errdefer s1.releaseFromPool();

        const count = std.math.clamp(num_workers, 1, 32);
        const threads = try allocator.alloc(std.Thread, count);
        errdefer allocator.free(threads);

        self.* = .{
            .allocator = allocator,
            .threads = threads,
            .slots = .{ s0, s1 },
        };

        var made: usize = 0;
        errdefer {
            _ = std.c.pthread_mutex_lock(&self.mu);
            self.shutdown = true;
            _ = std.c.pthread_cond_broadcast(&self.work_cond);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            for (self.threads[0..made]) |th| th.join();
            _ = std.c.pthread_cond_destroy(&self.work_cond);
            _ = std.c.pthread_cond_destroy(&self.done_cond);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            _ = std.c.pthread_mutex_destroy(&self.exec_mu);
        }
        for (self.threads, 0..) |*th, wid| {
            th.* = std.Thread.spawn(.{}, workerMain, .{ self, wid }) catch break;
            made += 1;
        }
        self.n_threads_active = made;
        return self;
    }

    pub fn deinit(self: *PleGatherPool) void {
        _ = std.c.pthread_mutex_lock(&self.exec_mu);
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.shutdown = true;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        for (self.threads[0..self.n_threads_active]) |th| th.join();
        if (self.threads.len > 0) self.allocator.free(self.threads);
        self.threads = &.{};
        self.n_threads_active = 0;
        self.slots[0].releaseFromPool();
        self.slots[1].releaseFromPool();
        _ = std.c.pthread_mutex_unlock(&self.exec_mu);
        _ = std.c.pthread_cond_destroy(&self.work_cond);
        _ = std.c.pthread_cond_destroy(&self.done_cond);
        _ = std.c.pthread_mutex_destroy(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.exec_mu);
        self.allocator.destroy(self);
    }

    inline fn computeTokRowsLocal(job: *const Job, tok_i: usize, last_eos: *i64, row_offs_out: []usize) void {
        const h = job.hash;
        const ctx_l = job.ctx_len;
        const t = ctx_l + tok_i;
        const tok = job.ids[tok_i];
        const seg_pos: i64 = @as(i64, @intCast(t)) - (last_eos.* + 1);
        const dist: usize = @intCast(@min(@max(seg_pos, 0), @as(i64, @intCast(h.ngram_size))));
        const rb = job.row_bytes;
        var mixed: i64 = @as(i64, tok) *% h.multipliers[0];
        var n: usize = 2;
        var pos: usize = 1;
        while (n <= h.ngram_size) : (n += 1) {
            while (pos < n) : (pos += 1) {
                const shifted: u32 = if (dist >= pos and t >= pos)
                    (if (t - pos < ctx_l) job.prev[t - pos] else job.ids[(t - pos) - ctx_l])
                else
                    h.eos;
                mixed ^= @as(i64, shifted) *% h.multipliers[pos];
            }
            const h0 = (n - 2) * h.heads_per_ngram;
            for (h0..h0 + h.heads_per_ngram) |hh| {
                const row_id = @mod(mixed, h.vocab[hh]) + h.offsets[hh];
                row_offs_out[hh] = @as(usize, @intCast(row_id)) * rb;
            }
        }
        if (tok == h.eos) last_eos.* = @intCast(t);
    }

    inline fn prefetchRowSlice(held_ptr: [*]const u8, rb: usize, offs: []const usize) void {
        for (offs) |off| {
            @prefetch(held_ptr + off, .{ .rw = .read, .locality = 0, .cache = .data });
            if (rb > 128) {
                @prefetch(held_ptr + off + 128, .{ .rw = .read, .locality = 0, .cache = .data });
            } else {
                // A short (HINT4L) row may cross into the next cache line.
                @prefetch(held_ptr + off + rb - 1, .{ .rw = .read, .locality = 0, .cache = .data });
            }
        }
    }

    inline fn copyTokenRows(held_ptr: [*]const u8, rb: usize, dim_u: usize, format: RowFormat, offs: []const usize, dst_tok_u16: []u16) void {
        if (format != .bf16) {
            for (offs, 0..) |src_off, hh| format.decodeRow(held_ptr[src_off .. src_off + rb], dst_tok_u16[hh * dim_u ..][0..dim_u]);
            return;
        }
        const V8 = @Vector(8, u16);
        const can_vec16 = (dim_u >= 8 and (dim_u & 7) == 0 and (rb & 15) == 0 and
            (@intFromPtr(dst_tok_u16.ptr) & 15) == 0 and (@intFromPtr(held_ptr) & 15) == 0);
        if (can_vec16) {
            const n_vec = dim_u >> 3;
            for (offs, 0..) |src_off, hh| {
                const src_v: [*]align(16) const V8 = @ptrCast(@alignCast(held_ptr + src_off));
                const dst_v: [*]align(16) V8 = @ptrCast(@alignCast(dst_tok_u16.ptr + hh * dim_u));
                for (0..n_vec) |vi| {
                    dst_v[vi] = src_v[vi];
                }
            }
        } else {
            for (offs, 0..) |src_off, hh| {
                const dst_bytes = std.mem.sliceAsBytes(dst_tok_u16[hh * dim_u ..][0..dim_u]);
                @memcpy(dst_bytes, held_ptr[src_off .. src_off + rb]);
            }
        }
    }

    fn processWorker(job: *const Job, wid: usize) void {
        const n_toks = job.ids.len;
        if (wid >= job.worker_count) return;
        const lo = (n_toks * wid) / job.worker_count;
        const hi = (n_toks * (wid + 1)) / job.worker_count;
        if (lo >= hi) return;

        const ctx_l = job.ctx_len;
        const h = job.hash;
        const nh_u: usize = h.n_heads;
        const dim_u = job.dim;
        const rb = job.row_bytes;
        const held_ptr = job.held.ptr;

        // Per-worker local eos_dist initialization: look back up to ctx_len tokens with zero atomics.
        var last_eos: i64 = @as(i64, @intCast(lo)) - 1;
        for (lo..ctx_l + lo) |t_prev| {
            const ptok = if (t_prev < ctx_l) job.prev[t_prev] else job.ids[t_prev - ctx_l];
            if (ptok == h.eos) last_eos = @intCast(t_prev);
        }

        var ring: [PREF_DIST][MAX_HEADS]usize = undefined;
        const count0 = @min(PREF_DIST, hi - lo);
        for (0..count0) |ri| {
            computeTokRowsLocal(job, lo + ri, &last_eos, ring[ri][0..nh_u]);
            prefetchRowSlice(held_ptr, rb, ring[ri][0..nh_u]);
        }

        var tok_i: usize = lo;
        while (tok_i < hi) : (tok_i += 1) {
            const slot_i = (tok_i - lo) & (PREF_DIST - 1);
            const offs = ring[slot_i][0..nh_u];
            const base_dst = tok_i * nh_u * dim_u;
            copyTokenRows(held_ptr, rb, dim_u, job.format, offs, job.out_u16[base_dst .. base_dst + nh_u * dim_u]);
            const nxt_tok = tok_i + PREF_DIST;
            if (nxt_tok < hi) {
                computeTokRowsLocal(job, nxt_tok, &last_eos, ring[slot_i][0..nh_u]);
                prefetchRowSlice(held_ptr, rb, ring[slot_i][0..nh_u]);
            }
        }
    }

    fn workerMain(self: *PleGatherPool, wid: usize) void {
        var seen_gen: u64 = 0;
        _ = std.c.pthread_mutex_lock(&self.mu);
        while (true) {
            while (!self.shutdown and (self.active_job == null or self.job_gen == seen_gen)) {
                _ = std.c.pthread_cond_wait(&self.work_cond, &self.mu);
            }
            if (self.shutdown and self.active_job == null) {
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            }
            const job = self.active_job.?;
            seen_gen = self.job_gen;
            _ = std.c.pthread_mutex_unlock(&self.mu);

            processWorker(job, wid);

            _ = std.c.pthread_mutex_lock(&self.mu);
            self.workers_pending -= 1;
            if (self.workers_pending == 0) {
                self.active_job = null;
                _ = std.c.pthread_cond_signal(&self.done_cond);
            }
            if (self.shutdown and self.active_job == null) {
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            }
        }
    }

    pub fn execSync(
        self: *PleGatherPool,
        held: []const u8,
        hash: *const NgramHash,
        prev: []const u32,
        ids: []const u32,
        out_u16: []u16,
        dim: usize,
        format: RowFormat,
    ) void {
        if (ids.len == 0) return;
        _ = std.c.pthread_mutex_lock(&self.exec_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.exec_mu);

        const nw = if (self.n_threads_active > 0) self.n_threads_active else 1;
        var prev_copy: [MAX_NGRAM_SIZE]u32 = @splat(0);
        @memcpy(prev_copy[0..prev.len], prev);
        self.job_storage = .{
            .held = held,
            .hash = hash,
            .prev = prev_copy,
            .ids = ids,
            .out_u16 = out_u16,
            .dim = dim,
            .row_bytes = format.rowBytes(@intCast(dim)),
            .format = format,
            .ctx_len = hash.ngram_size - 1,
            .worker_count = nw,
        };
        if (self.n_threads_active == 0) {
            processWorker(&self.job_storage, 0);
            return;
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.active_job = &self.job_storage;
        self.job_gen +%= 1;
        self.workers_pending = self.n_threads_active;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        while (self.workers_pending > 0) {
            _ = std.c.pthread_cond_wait(&self.done_cond, &self.mu);
        }
        self.active_job = null;
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    pub fn acquireMmapSlot(self: *PleGatherPool, need_bytes: usize) !*PleMmapSlot {
        // Pick the slot under `exec_mu`, unlocking exactly once (the old function-scope errdefer stayed
        // armed after the explicit unlock, so a failing `waitAndAcquire` double-unlocked the mutex).
        const slot = blk: {
            _ = std.c.pthread_mutex_lock(&self.exec_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.exec_mu);
            const picked = self.slots[self.next_slot];
            self.next_slot ^= 1;
            break :blk picked;
        };
        try slot.waitAndAcquire(need_bytes);
        return slot;
    }

    pub const AsyncHandle = struct {
        pool: *PleGatherPool,
        slot: *PleMmapSlot,
        out_u16: []u16,
        n_heads: usize,
        dim: u32,
        seq_len: usize,
        waited: bool = false,
        slot_consumed: bool = false,
        start_ns: i64 = 0,
        gather_ns: i64 = 0,

        pub fn wait(self: *AsyncHandle) void {
            if (self.waited) return;
            self.waited = true;
            if (self.pool.n_threads_active > 0) {
                _ = std.c.pthread_mutex_lock(&self.pool.mu);
                while (self.pool.workers_pending > 0) {
                    _ = std.c.pthread_cond_wait(&self.pool.done_cond, &self.pool.mu);
                }
                self.pool.active_job = null;
                _ = std.c.pthread_mutex_unlock(&self.pool.mu);
            }
            if (self.start_ns != 0) {
                var ts: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &ts);
                const now = @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
                self.gather_ns = now - self.start_ns;
            }
            _ = std.c.pthread_mutex_unlock(&self.pool.exec_mu);
        }

        pub fn deinit(self: *AsyncHandle) void {
            if (!self.waited) self.wait();
            if (!self.slot_consumed) {
                self.slot.releaseUnused();
                self.slot_consumed = true;
            }
        }
    };

    pub fn submitAsync(
        self: *PleGatherPool,
        held: []const u8,
        hash: *const NgramHash,
        prev: []const u32,
        ids: []const u32,
        dim: u32,
        format: RowFormat,
        do_timing: bool,
    ) !AsyncHandle {
        const nh: usize = hash.n_heads;
        const emb_dim: usize = @as(usize, dim) * nh;
        const n_u16: usize = ids.len * emb_dim;
        const need_bytes: usize = n_u16 * 2;
        const slot = try self.acquireMmapSlot(need_bytes);
        errdefer slot.releaseUnused();

        const out_u16: []u16 = @as([*]u16, @ptrCast(@alignCast(slot.mem.ptr)))[0..n_u16];
        var t0: i64 = 0;
        if (do_timing) {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            t0 = @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
        }

        _ = std.c.pthread_mutex_lock(&self.exec_mu);
        const nw = if (self.n_threads_active > 0) self.n_threads_active else 1;
        var prev_copy: [MAX_NGRAM_SIZE]u32 = @splat(0);
        @memcpy(prev_copy[0..prev.len], prev);
        self.job_storage = .{
            .held = held,
            .hash = hash,
            .prev = prev_copy,
            .ids = ids,
            .out_u16 = out_u16,
            .dim = dim,
            .row_bytes = format.rowBytes(dim),
            .format = format,
            .ctx_len = hash.ngram_size - 1,
            .worker_count = nw,
        };
        if (self.n_threads_active == 0) {
            processWorker(&self.job_storage, 0);
            _ = std.c.pthread_mutex_unlock(&self.exec_mu);
            var h = AsyncHandle{
                .pool = self,
                .slot = slot,
                .out_u16 = out_u16,
                .n_heads = nh,
                .dim = dim,
                .seq_len = ids.len,
                .waited = true,
                .start_ns = t0,
            };
            if (do_timing) {
                var ts: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &ts);
                const now = @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
                h.gather_ns = now - t0;
            }
            return h;
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.active_job = &self.job_storage;
        self.job_gen +%= 1;
        self.workers_pending = self.n_threads_active;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mu);

        return .{
            .pool = self,
            .slot = slot,
            .out_u16 = out_u16,
            .n_heads = nh,
            .dim = dim,
            .seq_len = ids.len,
            .start_ns = t0,
        };
    }
};

/// Embedded n-gram table split across `split_ngram_parts` safetensors shard tensors. Rows are stored in `format` (BF16,
/// or HINT4L L4G16-B128F) and every reader returns them decoded to BF16, `dim` values per row.
pub const EmbeddedBf16Table = struct {
    allocator: std.mem.Allocator,
    files: []MappedFile,
    shards: []ShardSlice,
    rows: u64,
    dim: u32,
    payload_bytes: u64,
    format: RowFormat = .bf16,
    held: []align(std.heap.page_size_min) u8 = &.{},
    held_wired: bool = false,
    held_superpage: bool = false,
    offload: std.atomic.Value(?*OffloadState) = .init(null),
    ple_pool: std.atomic.Value(?*PleGatherPool) = .init(null),

    /// Stored bytes of one row (`format.rowBytes(dim)`).
    pub fn rowBytes(self: *const EmbeddedBf16Table) usize {
        return self.format.rowBytes(self.dim);
    }

    /// Open the shard tensors of `layer_idx`, each [rows, d] in `format`'s dtype and row shape (a named error otherwise).
    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, layer_idx: u32, num_shards: u32, format: RowFormat) !EmbeddedBf16Table {
        if (num_shards == 0 or num_shards > 1024) return error.InvalidEmbeddedPleShards;
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
        defer dir.close(io);

        const idx_bytes = try dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(idx_bytes);
        var parsed_idx = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed_idx.deinit();
        if (parsed_idx.value != .object) return error.InvalidSafetensorsIndex;
        const wm = parsed_idx.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
        if (wm != .object) return error.InvalidSafetensorsIndex;

        const Cand = struct {
            name: ?[]const u8 = null,
            file: ?[]const u8 = null,
        };
        const cands = try allocator.alloc(Cand, num_shards);
        defer allocator.free(cands);
        @memset(cands, .{});

        var found: usize = 0;
        var it = wm.object.iterator();
        while (it.next()) |e| {
            const info = embeddedShardName(e.key_ptr.*) orelse continue;
            if (info.layer != layer_idx or info.shard >= num_shards) continue;
            if (e.value_ptr.* != .string) return error.InvalidSafetensorsIndex;
            if (cands[info.shard].name == null) found += 1;
            cands[info.shard] = .{ .name = e.key_ptr.*, .file = e.value_ptr.string };
        }
        if (found != num_shards) return error.MissingEmbeddedPleShards;

        var files: std.ArrayList(MappedFile) = .empty;
        errdefer {
            for (files.items) |mf| {
                std.posix.munmap(mf.map);
                _ = c.close(mf.fd);
            }
            files.deinit(allocator);
        }
        var hdr_objs = std.ArrayList(std.json.Parsed(std.json.Value)).empty;
        defer {
            for (hdr_objs.items) |*p| p.deinit();
            hdr_objs.deinit(allocator);
        }
        var data_offs = std.ArrayList(usize).empty;
        defer data_offs.deinit(allocator);
        var file_map = std.StringHashMapUnmanaged(usize).empty;
        defer file_map.deinit(allocator);

        const slices = try allocator.alloc(ShardSlice, num_shards);
        errdefer allocator.free(slices);

        var first_row: u64 = 0;
        var dim: u32 = 0;
        var payload: u64 = 0;

        for (cands, 0..) |cand, i| {
            const fname = cand.file.?;
            const tname = cand.name.?;
            const fid = if (file_map.get(fname)) |existing| existing else blk: {
                var path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const full = try std.fmt.bufPrint(&path_buf, "{s}/{s}\x00", .{ model_dir, fname });
                const full_z: [:0]const u8 = full[0 .. full.len - 1 :0];
                const fd = c.open(full_z.ptr, O_RDONLY);
                if (fd < 0) return error.FileNotFound;
                errdefer _ = c.close(fd);
                const end = c.lseek(fd, 0, SEEK_END);
                if (end < 8) return error.InvalidSafetensorsFile;
                const fsize: usize = @intCast(end);
                const map = try std.posix.mmap(null, fsize, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
                errdefer std.posix.munmap(map);
                const hlen: usize = @intCast(std.mem.readInt(u64, map[0..8], .little));
                if (hlen == 0 or hlen > 64 * 1024 * 1024 or hlen > fsize - 8) return error.InvalidSafetensorsFile;
                const hp = try std.json.parseFromSlice(std.json.Value, allocator, map[8 .. 8 + hlen], .{});
                errdefer hp.deinit();
                if (hp.value != .object) return error.InvalidSafetensorsFile;
                const next_id = files.items.len;
                try files.append(allocator, .{ .fd = fd, .map = map });
                try hdr_objs.append(allocator, hp);
                try data_offs.append(allocator, 8 + hlen);
                try file_map.put(allocator, fname, next_id);
                break :blk next_id;
            };

            const obj = hdr_objs.items[fid].value.object;
            const tv = obj.get(tname) orelse return error.MissingEmbeddedPleTensor;
            if (tv != .object) return error.InvalidSafetensorsFile;
            const dt = tv.object.get("dtype") orelse return error.InvalidSafetensorsFile;
            if (dt != .string or !std.mem.eql(u8, dt.string, format.dtype())) return error.UnsupportedPleDtype;
            const sh = tv.object.get("shape") orelse return error.InvalidSafetensorsFile;
            const offs = tv.object.get("data_offsets") orelse return error.InvalidSafetensorsFile;
            if (sh != .array or sh.array.items.len != 2 or offs != .array or offs.array.items.len != 2) return error.InvalidSafetensorsFile;
            if (sh.array.items[0] != .integer or sh.array.items[1] != .integer or sh.array.items[0].integer < 0 or
                sh.array.items[1].integer < 0) return error.InvalidSafetensorsFile;
            const r_u: u64 = @intCast(sh.array.items[0].integer);
            const d_u: u32 = format.dimOf(@intCast(sh.array.items[1].integer)) orelse return error.PleRowShapeMismatch;
            const o0: usize = @intCast(offs.array.items[0].integer);
            const o1: usize = @intCast(offs.array.items[1].integer);
            if (o1 < o0 or o1 - o0 != r_u * format.rowBytes(d_u)) return error.InvalidSafetensorsFile;
            if (i == 0) dim = d_u else if (d_u != dim) return error.EmbeddedPleShapeMismatch;
            const abs_off = data_offs.items[fid] + o0;
            if (abs_off + (o1 - o0) > files.items[fid].map.len) return error.InvalidSafetensorsFile;

            slices[i] = .{
                .first_row = first_row,
                .rows = r_u,
                .file_idx = fid,
                .data_off = abs_off,
            };
            first_row += r_u;
            payload += o1 - o0;
        }

        return .{
            .allocator = allocator,
            .files = try files.toOwnedSlice(allocator),
            .shards = slices,
            .rows = first_row,
            .dim = dim,
            .payload_bytes = payload,
            .format = format,
        };
    }

    pub fn close(self: *EmbeddedBf16Table) void {
        self.disableOffload();
        self.unhold();
        for (self.files) |mf| {
            std.posix.munmap(mf.map);
            _ = c.close(mf.fd);
        }
        self.allocator.free(self.files);
        self.allocator.free(self.shards);
    }

    pub fn enableOffload(self: *EmbeddedBf16Table) !void {
        try self.enableOffloadWithCacheMb(ngramCacheMb());
    }

    pub fn enableOffloadWithCacheMb(self: *EmbeddedBf16Table, cache_mb: u32) !void {
        if (self.isHeld() or self.dim == 0 or self.files.len == 0) return;
        _ = std.c.pthread_mutex_lock(&g_offload_init_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_offload_init_mu);
        if (self.offload.swap(null, .acq_rel)) |old_st| old_st.deinit();
        applyOffloadFileHints(self.files);
        const st = try OffloadState.init(self.allocator, self.rows, self.rowBytes(), cache_mb, ngramIoThreads());
        self.offload.store(st, .release);
    }

    pub fn disableOffload(self: *EmbeddedBf16Table) void {
        _ = std.c.pthread_mutex_lock(&g_offload_init_mu);
        const old_st = self.offload.swap(null, .acq_rel);
        _ = std.c.pthread_mutex_unlock(&g_offload_init_mu);
        if (old_st) |st| st.deinit();
    }

    fn ensureOffload(self: *EmbeddedBf16Table, cache_mb: u32) !*OffloadState {
        if (self.offload.load(.acquire)) |st| return st;
        _ = std.c.pthread_mutex_lock(&g_offload_init_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_offload_init_mu);
        if (self.offload.load(.monotonic)) |st| return st;
        if (self.isHeld() or self.dim == 0 or self.files.len == 0) return error.OffloadNotAvailable;
        applyOffloadFileHints(self.files);
        const st = try OffloadState.init(self.allocator, self.rows, self.rowBytes(), cache_mb, ngramIoThreads());
        self.offload.store(st, .release);
        return st;
    }

    pub fn offloadInfo(self: *const EmbeddedBf16Table) OffloadInfo {
        if (self.offload.load(.acquire)) |st| {
            return .{
                .cache_mb = st.cache_mb,
                .lru_cap = if (st.lru) |l| l.cap else 0,
                .io_threads = st.io_threads,
                .lookups = st.lookups.load(.monotonic),
                .lru_hits = st.lru_hits.load(.monotonic),
                .coalesced = st.coalesced.load(.monotonic),
                .disk_reads = st.disk_reads.load(.monotonic),
            };
        }
        return .{ .cache_mb = 0, .lru_cap = 0, .io_threads = 0, .lookups = 0, .lru_hits = 0, .coalesced = 0, .disk_reads = 0 };
    }

    pub fn isHeld(self: *const EmbeddedBf16Table) bool {
        return self.held.len > 0;
    }

    pub fn unhold(self: *EmbeddedBf16Table) void {
        self.destroyPlePool();
        if (self.held.len > 0) {
            std.posix.munmap(self.held);
            self.held = &.{};
            self.held_wired = false;
            self.held_superpage = false;
        }
    }

    pub fn ensurePlePool(self: *const EmbeddedBf16Table) !*PleGatherPool {
        if (self.ple_pool.load(.acquire)) |p| return p;
        _ = std.c.pthread_mutex_lock(&g_ple_pool_init_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_ple_pool_init_mu);
        if (self.ple_pool.load(.monotonic)) |p| return p;
        const pool = try PleGatherPool.create(self.allocator, pleFastWorkers());
        @constCast(self).ple_pool.store(pool, .release);
        return pool;
    }

    pub fn destroyPlePool(self: *EmbeddedBf16Table) void {
        _ = std.c.pthread_mutex_lock(&g_ple_pool_init_mu);
        const old = self.ple_pool.swap(null, .acq_rel);
        _ = std.c.pthread_mutex_unlock(&g_ple_pool_init_mu);
        if (old) |p| p.deinit();
    }

    /// Read all table rows once into a contiguous anonymous memory mapping (`threads` parallel preads).
    /// On Darwin, reopens shards with `F_NOCACHE` so loading does not pollute the OS file cache; if
    /// `wire` is true, locks the mapping in RAM with `mlock`. Exact byte copy — only source changes.
    pub fn hold(self: *EmbeddedBf16Table, threads: usize, wire: bool) !void {
        if (self.held.len > 0 or self.payload_bytes == 0) return;

        const page: usize = std.heap.pageSize();
        const total_bytes: usize = std.math.cast(usize, self.payload_bytes) orelse return error.NgramTableTooLarge;
        const map_len: usize = std.mem.alignForward(usize, total_bytes, page);
        const prot: std.posix.PROT = .{ .READ = true, .WRITE = true };
        const map_flags: std.posix.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true };
        var used_superpage = false;
        const mem: []align(std.heap.page_size_min) u8 = if (comptime builtin.os.tag.isDarwin()) blk_sp: {
            if (pleSuperpageEnabled()) {
                const super_len = std.mem.alignForward(usize, map_len, 2 * 1024 * 1024);
                const raw_ptr = std.c.mmap(null, super_len, prot, map_flags, 2 << 16, 0);
                if (raw_ptr != std.c.MAP_FAILED) {
                    used_superpage = true;
                    break :blk_sp @as([*]align(std.heap.page_size_min) u8, @ptrCast(@alignCast(raw_ptr)))[0..super_len];
                }
            }
            break :blk_sp try std.posix.mmap(null, map_len, prot, map_flags, -1, 0);
        } else try std.posix.mmap(null, map_len, prot, map_flags, -1, 0);
        errdefer std.posix.munmap(mem);

        const row_bytes: usize = self.rowBytes();
        const read_fds = try self.allocator.alloc(c_int, self.files.len);
        defer self.allocator.free(read_fds);
        const owns_fd = try self.allocator.alloc(bool, self.files.len);
        defer self.allocator.free(owns_fd);
        @memset(owns_fd, false);
        defer for (read_fds, owns_fd) |fd_v, owned| {
            if (owned and fd_v >= 0) _ = c.close(fd_v);
        };

        for (self.files, 0..) |mf, fid| {
            if (comptime builtin.os.tag.isDarwin()) {
                var path_buf: [std.c.PATH_MAX]u8 = undefined;
                if (std.c.fcntl(mf.fd, std.c.F.GETPATH, &path_buf) != -1) {
                    const nfd = c.open(@ptrCast(&path_buf), O_RDONLY);
                    if (nfd >= 0) {
                        _ = std.c.fcntl(nfd, std.c.F.NOCACHE, @as(c_int, 1));
                        read_fds[fid] = nfd;
                        owns_fd[fid] = true;
                        continue;
                    }
                }
            }
            read_fds[fid] = mf.fd;
        }

        const chunk_bytes: usize = 64 << 20;
        const Chunk = struct {
            fd: c_int,
            src_off: u64,
            dst_off: usize,
            len: usize,
        };
        var chunks: std.ArrayList(Chunk) = .empty;
        defer chunks.deinit(self.allocator);

        for (self.shards) |sl| {
            const slice_bytes: usize = @as(usize, @intCast(sl.rows)) * row_bytes;
            const dst_base: usize = @as(usize, @intCast(sl.first_row)) * row_bytes;
            var off: usize = 0;
            while (off < slice_bytes) {
                const take: usize = @min(chunk_bytes, slice_bytes - off);
                try chunks.append(self.allocator, .{
                    .fd = read_fds[sl.file_idx],
                    .src_off = @as(u64, sl.data_off) + off,
                    .dst_off = dst_base + off,
                    .len = take,
                });
                off += take;
            }
        }

        const HoldCtx = struct {
            chunks: []const Chunk,
            dst: []u8,
            next: std.atomic.Value(usize) = .init(0),
            bad: std.atomic.Value(bool) = .init(false),

            fn run(ctx: *@This()) void {
                while (!ctx.bad.load(.acquire)) {
                    const idx = ctx.next.fetchAdd(1, .acq_rel);
                    if (idx >= ctx.chunks.len) return;
                    const ch = ctx.chunks[idx];
                    var got: usize = 0;
                    while (got < ch.len) {
                        const rc = std.c.pread(ch.fd, ctx.dst[ch.dst_off + got ..].ptr, ch.len - got, @intCast(ch.src_off + got));
                        if (rc <= 0) {
                            if (rc < 0 and std.posix.errno(rc) == .INTR) continue;
                            ctx.bad.store(true, .release);
                            return;
                        }
                        got += @intCast(rc);
                    }
                }
            }
        };

        var ctx: HoldCtx = .{ .chunks = chunks.items, .dst = mem[0..total_bytes] };
        const max_workers: usize = 64;
        var spawned_threads: [max_workers - 1]std.Thread = undefined;
        var n_spawned: usize = 0;
        const worker_target = @min(@max(threads, 1), @min(chunks.items.len, max_workers));
        {
            defer for (spawned_threads[0..n_spawned]) |th| th.join();
            while (n_spawned + 1 < worker_target) {
                spawned_threads[n_spawned] = std.Thread.spawn(.{}, HoldCtx.run, .{&ctx}) catch break;
                n_spawned += 1;
            }
            ctx.run();
        }
        if (ctx.bad.load(.acquire)) return error.NgramHoldReadFailed;
        if (wire and std.c.mlock(mem.ptr, mem.len) != 0) return error.NgramWireFailed;

        self.held = mem;
        self.held_wired = wire;
        self.held_superpage = used_superpage;
        self.disableOffload();
        if (pleFastEnabled()) {
            _ = self.ensurePlePool() catch {};
        }
    }

    fn locate(self: *const EmbeddedBf16Table, row: u64) LocatedSlice {
        return locateSlice(self.shards, self.rows, row);
    }

    fn gatherOffloadFast(self: *const EmbeddedBf16Table, row_ids: []const i64, out_u16: []u16) !void {
        if (self.files.len == 0 or self.shards.len == 0) return error.OffloadNotAvailable;
        const st = self.offload.load(.acquire) orelse try @constCast(self).ensureOffload(ngramCacheMb());
        const d: usize = self.dim;
        const row_bytes: usize = self.rowBytes();

        var stack_pairs: [256]RowPosPair = undefined;
        const pairs: []RowPosPair = if (row_ids.len <= stack_pairs.len)
            stack_pairs[0..row_ids.len]
        else
            try self.allocator.alloc(RowPosPair, row_ids.len);
        defer if (row_ids.len > stack_pairs.len) self.allocator.free(pairs);

        for (row_ids, 0..) |r, idx| {
            pairs[idx] = .{ .row_id = @intCast(r), .pos = @intCast(idx) };
        }
        std.mem.sortUnstable(RowPosPair, pairs, {}, struct {
            fn less(_: void, a: RowPosPair, b: RowPosPair) bool {
                if (a.row_id != b.row_id) return a.row_id < b.row_id;
                return a.pos < b.pos;
            }
        }.less);

        var stack_misses: [256]ReadItem = undefined;
        const misses_buf: []ReadItem = if (row_ids.len <= stack_misses.len)
            stack_misses[0..row_ids.len]
        else
            try self.allocator.alloc(ReadItem, row_ids.len);
        defer if (row_ids.len > stack_misses.len) self.allocator.free(misses_buf);

        var n_misses: usize = 0;
        var n_hits: u64 = 0;
        var n_coalesced: u64 = 0;

        if (st.lru != null) {
            _ = std.c.pthread_mutex_lock(&st.lru_mu);
            defer _ = std.c.pthread_mutex_unlock(&st.lru_mu);
            const lru = &st.lru.?;
            var rs: usize = 0;
            while (rs < pairs.len) {
                const rid = pairs[rs].row_id;
                var re = rs + 1;
                while (re < pairs.len and pairs[re].row_id == rid) : (re += 1) {}
                n_coalesced += @intCast(re - rs - 1);
                if (lru.getPtr(rid)) |cached_bytes| {
                    for (pairs[rs..re]) |pr| {
                        self.format.decodeRow(cached_bytes, out_u16[@as(usize, pr.pos) * d ..][0..d]);
                    }
                    n_hits += @intCast(re - rs);
                } else {
                    const where = self.locate(rid);
                    const file_off: u64 = @as(u64, where.slice.data_off) + where.local * @as(u64, row_bytes);
                    misses_buf[n_misses] = .{
                        .row_id = rid,
                        .fd = self.files[where.slice.file_idx].fd,
                        .file_off = file_off,
                        .run_start = @intCast(rs),
                        .run_end = @intCast(re),
                    };
                    n_misses += 1;
                }
                rs = re;
            }
        } else {
            var rs: usize = 0;
            while (rs < pairs.len) {
                const rid = pairs[rs].row_id;
                var re = rs + 1;
                while (re < pairs.len and pairs[re].row_id == rid) : (re += 1) {}
                n_coalesced += @intCast(re - rs - 1);
                const where = self.locate(rid);
                const file_off: u64 = @as(u64, where.slice.data_off) + where.local * @as(u64, row_bytes);
                misses_buf[n_misses] = .{
                    .row_id = rid,
                    .fd = self.files[where.slice.file_idx].fd,
                    .file_off = file_off,
                    .run_start = @intCast(rs),
                    .run_end = @intCast(re),
                };
                n_misses += 1;
                rs = re;
            }
        }

        if (n_misses > 0) {
            var stack_miss_bytes: [8192]u8 = undefined;
            const need_miss_bytes = n_misses * row_bytes;
            const miss_buf: []u8 = if (need_miss_bytes <= stack_miss_bytes.len)
                stack_miss_bytes[0..need_miss_bytes]
            else
                try self.allocator.alloc(u8, need_miss_bytes);
            defer if (need_miss_bytes > stack_miss_bytes.len) self.allocator.free(miss_buf);

            st.pool.exec(
                misses_buf[0..n_misses],
                self.files,
                self.shards,
                self.rows,
                d,
                row_bytes,
                self.format,
                pairs,
                miss_buf,
                out_u16,
            );

            if (st.lru != null) {
                _ = std.c.pthread_mutex_lock(&st.lru_mu);
                defer _ = std.c.pthread_mutex_unlock(&st.lru_mu);
                const lru = &st.lru.?;
                const start_idx: usize = if (n_misses > lru.cap) n_misses - lru.cap else 0;
                for (start_idx..n_misses) |mi| {
                    _ = lru.put(misses_buf[mi].row_id, miss_buf[mi * row_bytes ..][0..row_bytes]);
                }
            }
        }

        _ = st.lookups.fetchAdd(@intCast(row_ids.len), .monotonic);
        if (n_hits > 0) _ = st.lru_hits.fetchAdd(n_hits, .monotonic);
        if (n_coalesced > 0) _ = st.coalesced.fetchAdd(n_coalesced, .monotonic);
        if (n_misses > 0) _ = st.disk_reads.fetchAdd(@intCast(n_misses), .monotonic);
    }

    /// Write each requested row, decoded to little-endian u16 BF16 values, into `out_u16` (`dim` values per row).
    pub fn gatherBf16(self: *const EmbeddedBf16Table, row_ids: []const i64, out_u16: []u16) void {
        const d: usize = self.dim;
        const row_bytes = self.rowBytes();
        std.debug.assert(out_u16.len == row_ids.len * d);
        if (row_ids.len == 0 or d == 0) return;
        if (self.held.len > 0) {
            const max_workers: usize = pleGatherWorkers();
            if (row_ids.len >= 2048 and max_workers > 1) {
                const GatherCtx = struct {
                    held: []const u8,
                    row_ids: []const i64,
                    out_u16: []u16,
                    dim: usize,
                    row_bytes: usize,
                    format: RowFormat,
                    worker_count: usize,

                    fn runWorker(ctx: *const @This(), wid: usize) void {
                        const n = ctx.row_ids.len;
                        const lo = (n * wid) / ctx.worker_count;
                        const hi = (n * (wid + 1)) / ctx.worker_count;
                        const held_ptr = ctx.held.ptr;
                        const rb = ctx.row_bytes;
                        const dim_u = ctx.dim;
                        var idx = lo;
                        while (idx < hi) : (idx += 1) {
                            if (idx + 4 < hi) {
                                const pf_off = @as(usize, @intCast(ctx.row_ids[idx + 4])) * rb;
                                @prefetch(held_ptr + pf_off, .{ .rw = .read, .locality = 0, .cache = .data });
                            }
                            const src_off = @as(usize, @intCast(ctx.row_ids[idx])) * rb;
                            ctx.format.decodeRow(ctx.held[src_off .. src_off + rb], ctx.out_u16[idx * dim_u ..][0..dim_u]);
                        }
                    }
                };
                const ctx = GatherCtx{
                    .held = self.held,
                    .row_ids = row_ids,
                    .out_u16 = out_u16,
                    .dim = d,
                    .row_bytes = row_bytes,
                    .format = self.format,
                    .worker_count = max_workers,
                };
                var spawned: [31]std.Thread = undefined;
                var n_spawned: usize = 0;
                defer for (spawned[0..n_spawned]) |th| th.join();
                while (n_spawned + 1 < max_workers) {
                    spawned[n_spawned] = std.Thread.spawn(.{}, GatherCtx.runWorker, .{ &ctx, n_spawned + 1 }) catch break;
                    n_spawned += 1;
                }
                if (n_spawned + 1 == max_workers) {
                    ctx.runWorker(0);
                    return;
                }
                // Wait for any partial threads before falling back so disjoint ranges do not overlap.
                for (spawned[0..n_spawned]) |th| th.join();
                n_spawned = 0;
            }
            for (row_ids, 0..) |r, idx| {
                const src_off = @as(usize, @intCast(r)) * row_bytes;
                self.format.decodeRow(self.held[src_off .. src_off + row_bytes], out_u16[idx * d ..][0..d]);
            }
            return;
        }
        if (offloadFastEnabled()) {
            if (self.gatherOffloadFast(row_ids, out_u16)) |_| {
                return;
            } else |_| {}
        }
        for (row_ids, 0..) |r, idx| {
            const where = self.locate(@intCast(r));
            const src_off = where.slice.data_off + @as(usize, @intCast(where.local)) * row_bytes;
            const src = self.files[where.slice.file_idx].map[src_off .. src_off + row_bytes];
            self.format.decodeRow(src, out_u16[idx * d ..][0..d]);
        }
    }

    /// Fast persistent-pool hashed BF16 gather (`PleGatherPool` with 16 workers, `PREF_DIST=16`,
    /// local per-worker `eos_dist` scan, and aligned 128-bit `@Vector(8, u16)` copies).
    pub fn gatherHashedBf16Fast(
        self: *const EmbeddedBf16Table,
        hash: *const NgramHash,
        prev: []const u32,
        ids: []const u32,
        out_u16: []u16,
    ) !void {
        const ctx_len: usize = hash.ngram_size - 1;
        const d: usize = self.dim;
        const nh: usize = hash.n_heads;
        std.debug.assert(prev.len == ctx_len and out_u16.len == ids.len * nh * d);
        if (self.held.len == 0) return error.PleTableNotHeld;
        if (ids.len == 0) return;
        const pool = try self.ensurePlePool();
        pool.execSync(self.held, hash, prev, ids, out_u16, d, self.format);
    }

    /// Fused parallel n-gram hash + BF16 row gather using mini-batch dual-cacheline prefetching.
    pub fn gatherHashedBf16Parallel(
        self: *const EmbeddedBf16Table,
        allocator: std.mem.Allocator,
        hash: *const NgramHash,
        prev: []const u32,
        ids: []const u32,
        out_u16: []u16,
    ) !void {
        const ctx_len: usize = hash.ngram_size - 1;
        const d: usize = self.dim;
        const nh: usize = hash.n_heads;
        std.debug.assert(prev.len == ctx_len and out_u16.len == ids.len * nh * d);

        if (pleFastEnabled() and self.held.len > 0 and ids.len >= 256) {
            try self.gatherHashedBf16Fast(hash, prev, ids, out_u16);
            return;
        }

        if (ids.len < 256 or (self.held.len == 0 and !offloadFastEnabled())) {
            const rows = try allocator.alloc(i64, ids.len * nh);
            defer allocator.free(rows);
            hash.rowIds(prev, ids, rows);
            self.gatherBf16(rows, out_u16);
            return;
        }

        const eos_dist = try allocator.alloc(u8, ids.len);
        defer allocator.free(eos_dist);

        var last_eos: i64 = -1;
        for (prev, 0..) |ptok, pi| {
            if (ptok == hash.eos) last_eos = @intCast(pi);
        }
        for (ids, 0..) |tok, ii| {
            const t_val: i64 = @intCast(ctx_len + ii);
            const seg_pos: i64 = t_val - (last_eos + 1);
            eos_dist[ii] = @intCast(@min(seg_pos, @as(i64, @intCast(hash.ngram_size))));
            if (tok == hash.eos) last_eos = t_val;
        }

        if (self.held.len == 0) {
            const rows = try allocator.alloc(i64, ids.len * nh);
            defer allocator.free(rows);
            const HashCtx = struct {
                hash: *const NgramHash,
                prev: []const u32,
                ids: []const u32,
                eos_dist: []const u8,
                rows: []i64,
                ctx_len: usize,
                worker_count: usize,

                fn runWorker(ctx: *const @This(), wid: usize) void {
                    const n_toks = ctx.ids.len;
                    const lo = (n_toks * wid) / ctx.worker_count;
                    const hi = (n_toks * (wid + 1)) / ctx.worker_count;
                    const h = ctx.hash;
                    const ctx_l = ctx.ctx_len;
                    const nh_u: usize = h.n_heads;
                    for (lo..hi) |tok_i| {
                        const t = ctx_l + tok_i;
                        const tok = ctx.ids[tok_i];
                        const dist: usize = ctx.eos_dist[tok_i];
                        const row = ctx.rows[tok_i * nh_u ..][0..nh_u];
                        var mixed: i64 = @as(i64, tok) *% h.multipliers[0];
                        var n: usize = 2;
                        var pos: usize = 1;
                        while (n <= h.ngram_size) : (n += 1) {
                            while (pos < n) : (pos += 1) {
                                const shifted: u32 = if (dist >= pos and t >= pos)
                                    (if (t - pos < ctx_l) ctx.prev[t - pos] else ctx.ids[(t - pos) - ctx_l])
                                else
                                    h.eos;
                                mixed ^= @as(i64, shifted) *% h.multipliers[pos];
                            }
                            const h0 = (n - 2) * h.heads_per_ngram;
                            for (h0..h0 + h.heads_per_ngram) |hh| {
                                row[hh] = @mod(mixed, h.vocab[hh]) + h.offsets[hh];
                            }
                        }
                    }
                }
            };
            const nw_hash: usize = pleGatherWorkers();
            if (nw_hash > 1) {
                const hctx = HashCtx{
                    .hash = hash,
                    .prev = prev,
                    .ids = ids,
                    .eos_dist = eos_dist,
                    .rows = rows,
                    .ctx_len = ctx_len,
                    .worker_count = nw_hash,
                };
                var spawned: [31]std.Thread = undefined;
                var n_spawned: usize = 0;
                while (n_spawned + 1 < nw_hash) {
                    spawned[n_spawned] = std.Thread.spawn(.{}, HashCtx.runWorker, .{ &hctx, n_spawned + 1 }) catch break;
                    n_spawned += 1;
                }
                if (n_spawned + 1 == nw_hash) {
                    hctx.runWorker(0);
                    for (spawned[0..n_spawned]) |th| th.join();
                } else {
                    for (spawned[0..n_spawned]) |th| th.join();
                    const single_hctx = HashCtx{
                        .hash = hash,
                        .prev = prev,
                        .ids = ids,
                        .eos_dist = eos_dist,
                        .rows = rows,
                        .ctx_len = ctx_len,
                        .worker_count = 1,
                    };
                    single_hctx.runWorker(0);
                }
            } else {
                const single_hctx = HashCtx{
                    .hash = hash,
                    .prev = prev,
                    .ids = ids,
                    .eos_dist = eos_dist,
                    .rows = rows,
                    .ctx_len = ctx_len,
                    .worker_count = 1,
                };
                single_hctx.runWorker(0);
            }
            self.gatherBf16(rows, out_u16);
            return;
        }

        const row_bytes = self.rowBytes();
        const GatherHashCtx = struct {
            held: []const u8,
            hash: *const NgramHash,
            prev: []const u32,
            ids: []const u32,
            eos_dist: []const u8,
            out_u16: []u16,
            dim: usize,
            row_bytes: usize,
            format: RowFormat,
            ctx_len: usize,
            worker_count: usize,

            fn computeTokRows(ctx: *const @This(), tok_i: usize, row_offs_out: []usize) void {
                const h = ctx.hash;
                const ctx_l = ctx.ctx_len;
                const t = ctx_l + tok_i;
                const tok = ctx.ids[tok_i];
                const dist: usize = ctx.eos_dist[tok_i];
                const rb = ctx.row_bytes;
                var mixed: i64 = @as(i64, tok) *% h.multipliers[0];
                var n: usize = 2;
                var pos: usize = 1;
                while (n <= h.ngram_size) : (n += 1) {
                    while (pos < n) : (pos += 1) {
                        const shifted: u32 = if (dist >= pos and t >= pos)
                            (if (t - pos < ctx_l) ctx.prev[t - pos] else ctx.ids[(t - pos) - ctx_l])
                        else
                            h.eos;
                        mixed ^= @as(i64, shifted) *% h.multipliers[pos];
                    }
                    const h0 = (n - 2) * h.heads_per_ngram;
                    for (h0..h0 + h.heads_per_ngram) |hh| {
                        const row_id = @mod(mixed, h.vocab[hh]) + h.offsets[hh];
                        row_offs_out[hh] = @as(usize, @intCast(row_id)) * rb;
                    }
                }
            }

            fn runWorker(ctx: *const @This(), wid: usize) void {
                const n_toks = ctx.ids.len;
                const lo = (n_toks * wid) / ctx.worker_count;
                const hi = (n_toks * (wid + 1)) / ctx.worker_count;
                if (lo >= hi) return;

                const bs: usize = 2;
                const nh_u: usize = ctx.hash.n_heads;
                const dim_u = ctx.dim;
                const rb = ctx.row_bytes;
                const held_ptr = ctx.held.ptr;

                var offs_a: [bs * MAX_HEADS]usize = undefined;
                var offs_b: [bs * MAX_HEADS]usize = undefined;
                var cur_offs: *[bs * MAX_HEADS]usize = &offs_a;
                var nxt_offs: *[bs * MAX_HEADS]usize = &offs_b;

                const count0 = @min(bs, hi - lo);
                for (0..count0) |bi| {
                    const off_slice = cur_offs[bi * nh_u ..][0..nh_u];
                    computeTokRows(ctx, lo + bi, off_slice);
                    for (off_slice) |off| {
                        @prefetch(held_ptr + off, .{ .rw = .read, .locality = 0, .cache = .data });
                        if (rb > 128) @prefetch(held_ptr + off + 128, .{ .rw = .read, .locality = 0, .cache = .data }) else @prefetch(held_ptr + off + rb - 1, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                }

                var tok_base = lo;
                while (tok_base < hi) : (tok_base += bs) {
                    const cur_cnt = @min(bs, hi - tok_base);
                    const nxt_base = tok_base + bs;
                    const nxt_cnt = if (nxt_base < hi) @min(bs, hi - nxt_base) else 0;

                    for (0..nxt_cnt) |bi| {
                        const off_slice = nxt_offs[bi * nh_u ..][0..nh_u];
                        computeTokRows(ctx, nxt_base + bi, off_slice);
                        for (off_slice) |off| {
                            @prefetch(held_ptr + off, .{ .rw = .read, .locality = 0, .cache = .data });
                            if (rb > 128) @prefetch(held_ptr + off + 128, .{ .rw = .read, .locality = 0, .cache = .data }) else @prefetch(held_ptr + off + rb - 1, .{ .rw = .read, .locality = 0, .cache = .data });
                        }
                    }

                    for (0..cur_cnt) |bi| {
                        const tok_idx = tok_base + bi;
                        const off_slice = cur_offs[bi * nh_u ..][0..nh_u];
                        for (0..nh_u) |hh| {
                            const src_off = off_slice[hh];
                            ctx.format.decodeRow(ctx.held[src_off .. src_off + rb], ctx.out_u16[(tok_idx * nh_u + hh) * dim_u ..][0..dim_u]);
                        }
                    }

                    const tmp = cur_offs;
                    cur_offs = nxt_offs;
                    nxt_offs = tmp;
                }
            }
        };

        const nw: usize = pleGatherWorkers();
        if (nw > 1) {
            const ctx = GatherHashCtx{
                .held = self.held,
                .hash = hash,
                .prev = prev,
                .ids = ids,
                .eos_dist = eos_dist,
                .out_u16 = out_u16,
                .dim = d,
                .row_bytes = row_bytes,
                .format = self.format,
                .ctx_len = ctx_len,
                .worker_count = nw,
            };
            var spawned: [31]std.Thread = undefined;
            var n_spawned: usize = 0;
            defer for (spawned[0..n_spawned]) |th| th.join();
            while (n_spawned + 1 < nw) {
                spawned[n_spawned] = std.Thread.spawn(.{}, GatherHashCtx.runWorker, .{ &ctx, n_spawned + 1 }) catch break;
                n_spawned += 1;
            }
            if (n_spawned + 1 == nw) {
                ctx.runWorker(0);
                return;
            }
            for (spawned[0..n_spawned]) |th| th.join();
            n_spawned = 0;
        }

        const single_ctx = GatherHashCtx{
            .held = self.held,
            .hash = hash,
            .prev = prev,
            .ids = ids,
            .eos_dist = eos_dist,
            .out_u16 = out_u16,
            .dim = d,
            .row_bytes = row_bytes,
            .format = self.format,
            .ctx_len = ctx_len,
            .worker_count = 1,
        };
        single_ctx.runWorker(0);
    }
};

test "qwen4_hint8: resolveResidentMode: unset is offload for a BF16 table and resident for a HINT4L or HINT4XL table; set values win" {
    const t = std.testing;
    const S = ResidentSetting;
    // Unset or empty: the table format's default.
    for ([_]?[]const u8{ null, "" }) |raw| {
        try t.expectEqual(S{ .mode = .off, .from_env = false }, try resolveResidentMode(raw, .bf16));
        try t.expectEqual(S{ .mode = .auto, .from_env = false }, try resolveResidentMode(raw, .hint4l_g16_b128f));
        try t.expectEqual(S{ .mode = .auto, .from_env = false }, try resolveResidentMode(raw, .hint4xl_g16m8_b128f));
    }
    // Explicit settings win for both formats; anything else refuses the load.
    for ([_]RowFormat{ .bf16, .hint4l_g16_b128f, .hint4xl_g16m8_b128f }) |f| {
        try t.expectEqual(S{ .mode = .auto, .from_env = true }, try resolveResidentMode("1", f));
        try t.expectEqual(S{ .mode = .auto, .from_env = true }, try resolveResidentMode("auto", f));
        try t.expectEqual(S{ .mode = .wired, .from_env = true }, try resolveResidentMode("wired", f));
        try t.expectEqual(S{ .mode = .off, .from_env = true }, try resolveResidentMode("0", f));
        try t.expectEqual(S{ .mode = .off, .from_env = true }, try resolveResidentMode("off", f));
        try t.expectError(error.InvalidNgramResidentSetting, resolveResidentMode("bogus", f));
        try t.expectError(error.InvalidNgramResidentSetting, resolveResidentMode("2", f));
    }
    // The offload settings' defaults (256 MB cache, fast path, 32 threads) and bounds.
    try t.expectEqual(@as(u32, 256), parseNgramCacheMb(null));
    try t.expect(parseOffloadFast(null));
    try t.expectEqual(@as(usize, 32), parseNgramIoThreads(null));
    try t.expectEqual(@as(u32, 4096), parseNgramCacheMb("4097"));
    try t.expectEqual(@as(u32, 256), parseNgramCacheMb("x"));
    try t.expectEqual(@as(u32, 64), parseNgramCacheMb(" 64\n"));
    try t.expect(!parseOffloadFast("0"));
    try t.expect(parseOffloadFast("1"));
    try t.expectEqual(@as(usize, 1), parseNgramIoThreads("0"));
    try t.expectEqual(@as(usize, 64), parseNgramIoThreads("65"));

    const total: u64 = 512 * 1024 * 1024 * 1024;
    try std.testing.expect(residentFits(20 * 1024 * 1024 * 1024, 41 * 1024 * 1024 * 1024, total));
    try std.testing.expect(!residentFits(430 * 1024 * 1024 * 1024, 41 * 1024 * 1024 * 1024, total));
    try std.testing.expect(!residentFits(0, 1024, 0));
}

test "qwen4_hint8: residentPackBytes: BF16 keeps the 44 GiB rule; a quantized table is billed when held, in the pack or in its own directory" {
    const t = std.testing;
    // Qwen4-35B-A3B's table: the hash's row count is the 160,003,584 rows of the released shards.
    const h = try NgramHash.init(248320, 3, 8, 10_000_000, 512, 1234, 0, 248044);
    try t.expectEqual(@as(u64, 160_003_584), h.total_rows);
    const gib: u64 = 1024 * 1024 * 1024;
    const shards: u64 = 100 * gib;
    for ([_]ResidentMode{ .off, .auto, .wired }) |m| try t.expectEqual(shards - 44 * gib, residentPackBytes(shards, .bf16, m, h.total_rows, false));
    const vision: u64 = 44 * gib - 160_003_584 * 256; // 6,283,722,752 B beside the 40,960,917,504 B BF16 table
    for ([_]struct { RowFormat, u64 }{ .{ .hint4l_g16_b128f, 72 }, .{ .hint4xl_g16m8_b128f, 76 } }) |fb| {
        const table = 160_003_584 * fb[1];
        // In the pack: the table is part of `shards`; it leaves only when it stays on disk.
        try t.expectEqual(shards - vision, residentPackBytes(shards, fb[0], .auto, h.total_rows, false));
        try t.expectEqual(shards - vision, residentPackBytes(shards, fb[0], .wired, h.total_rows, false));
        try t.expectEqual(shards - vision - table, residentPackBytes(shards, fb[0], .off, h.total_rows, false));
        // In its own directory: not part of `shards`; it is added when held.
        try t.expectEqual(shards - vision + table, residentPackBytes(shards, fb[0], .auto, h.total_rows, true));
        try t.expectEqual(shards - vision, residentPackBytes(shards, fb[0], .off, h.total_rows, true));
    }
}

/// A test fixture: a directory holding a model.safetensors.index.json that names (or not) an n-gram shard tensor, and,
/// when `manifest` is given, a ple_ngram_table.json with those bytes.
fn writeTableFixture(dir: std.Io.Dir, io: std.Io, sub: []const u8, with_shard: bool, manifest: ?[]const u8) !void {
    try dir.createDirPath(io, sub);
    var nb: [256]u8 = undefined;
    const key = if (with_shard) "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" else "model.language_model.norm.weight";
    const idx = try std.fmt.bufPrint(&nb, "{{\"weight_map\":{{\"{s}\":\"m.safetensors\"}}}}", .{key});
    var pb: [512]u8 = undefined;
    try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&pb, "{s}/model.safetensors.index.json", .{sub}), .data = idx });
    if (manifest) |m| try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&pb, "{s}/" ++ table_manifest, .{sub}), .data = m });
}

fn externalTable(repo_id: []const u8, dir_name: []const u8, sha_hex: []const u8) ExternalTable {
    var e: ExternalTable = .{ .present = true };
    @memcpy(e.repo_buf[0..repo_id.len], repo_id);
    e.repo_len = repo_id.len;
    @memcpy(e.dir_buf[0..dir_name.len], dir_name);
    e.dir_len = dir_name.len;
    @memcpy(&e.sha256, sha_hex[0..64]);
    return e;
}

test "qwen4_hint8: resolveTableDir: the environment, then the pack, then the named directory next to the pack; none is NgramTableNotFound" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try writeTableFixture(td.dir, io, "inpack", true, null);
    try writeTableFixture(td.dir, io, "tableless", false, null);
    try writeTableFixture(td.dir, io, "Qwen4-35B-A3B-NGRAM-HINT4XL", false, "{}");
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try td.dir.realPath(io, &rb)];
    var pa: [std.fs.max_path_bytes]u8 = undefined;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const inpack = try std.fmt.bufPrint(&pa, "{s}/inpack", .{root});
    const tableless = try std.fmt.bufPrint(&pb, "{s}/tableless/", .{root}); // a trailing slash, as a CLI path may have
    const none: ExternalTable = .{};
    const ext = externalTable("OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL", "Qwen4-35B-A3B-NGRAM-HINT4XL", "0000000000000000000000000000000000000000000000000000000000000000");

    // A pack with the shard tensors: the pack itself (every pack before the table had its own repo).
    const l1 = try resolveTableDir(alloc, &buf, inpack, null, &none);
    try std.testing.expectEqual(TableKind.in_pack, l1.kind);
    try std.testing.expectEqualStrings(inpack, l1.dir);
    // The environment wins, even over a pack that holds its table.
    const l2 = try resolveTableDir(alloc, &buf, inpack, "/elsewhere/table", &none);
    try std.testing.expectEqual(TableKind.env, l2.kind);
    try std.testing.expectEqualStrings("/elsewhere/table", l2.dir);
    // A table-less pack that names its table: the directory of that name next to it.
    const l3 = try resolveTableDir(alloc, &buf, tableless, null, &ext);
    try std.testing.expectEqual(TableKind.sibling, l3.kind);
    var pc: [std.fs.max_path_bytes]u8 = undefined;
    try std.testing.expectEqualStrings(try std.fmt.bufPrint(&pc, "{s}/Qwen4-35B-A3B-NGRAM-HINT4XL", .{root}), l3.dir);
    // A table-less pack whose named table is not there, or that names none: NgramTableNotFound.
    const missing = externalTable("OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4L", "Qwen4-35B-A3B-NGRAM-HINT4L", "0000000000000000000000000000000000000000000000000000000000000000");
    try std.testing.expectError(error.NgramTableNotFound, resolveTableDir(alloc, &buf, tableless, null, &missing));
    try std.testing.expectError(error.NgramTableNotFound, resolveTableDir(alloc, &buf, tableless, null, &none));
}

test "qwen4_hint8: checkTableDir: a table outside the pack must carry the pack's format and digest; the pack's own table needs neither" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const fmt: RowFormat = .hint4xl_g16m8_b128f;
    const lut = fmt.lutSha256Hex();
    var mb: [512]u8 = undefined;
    const manifest = try std.fmt.bufPrint(&mb, "{{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL\",\"format\":{{\"format\":\"L4G16M8-B128F\",\"row_width\":128,\"row_bytes\":76,\"lut\":\"HINT4_LUT_G16_M8\",\"lut_sha256\":\"{s}\",\"rotation\":\"none\"}},\"rows\":160003584}}", .{&lut});
    try writeTableFixture(td.dir, io, "tbl", false, manifest);
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try td.dir.realPath(io, &rb)];
    var pa: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try std.fmt.bufPrint(&pa, "{s}/tbl", .{root});
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(manifest, &digest, .{});
    const digest_hex = hexOf(digest);
    const good = externalTable("OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL", "tbl", &digest_hex);
    const bad_sha = externalTable("OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL", "tbl", "abababababababababababababababababababababababababababababababab");
    const none: ExternalTable = .{};

    try checkTableDir(alloc, .{ .kind = .sibling, .dir = dir }, fmt, &good);
    try checkTableDir(alloc, .{ .kind = .env, .dir = dir }, fmt, &none); // no digest named: the format alone
    try std.testing.expectError(error.NgramTableShaMismatch, checkTableDir(alloc, .{ .kind = .sibling, .dir = dir }, fmt, &bad_sha));
    try std.testing.expectError(error.NgramTableFormatMismatch, checkTableDir(alloc, .{ .kind = .sibling, .dir = dir }, .hint4l_g16_b128f, &none));
    try std.testing.expectError(error.NgramTableFormatMismatch, checkTableDir(alloc, .{ .kind = .env, .dir = dir }, .bf16, &none));
    // The pack's own table: no manifest to check.
    try checkTableDir(alloc, .{ .kind = .in_pack, .dir = "/no/such/dir" }, fmt, &bad_sha);
}

test "qwen4_hint8: bf16Rne rounds to nearest, ties to even" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0x3F80), bf16Rne(@bitCast(@as(u32, 0x3F808000)))); // tie, even stays
    try t.expectEqual(@as(u16, 0x3F82), bf16Rne(@bitCast(@as(u32, 0x3F818000)))); // tie, odd rounds up
    try t.expectEqual(@as(u16, 0x3F81), bf16Rne(@bitCast(@as(u32, 0x3F80C000)))); // above half
    try t.expectEqual(@as(u16, 0x3F80), bf16Rne(@bitCast(@as(u32, 0x3F807FFF)))); // below half
    try t.expectEqual(@as(u16, 0xBF81), bf16Rne(@bitCast(@as(u32, 0xBF80C000)))); // sign kept
}

test "qwen4_hint8: a HINT4L row decodes to scale x HINT4_LUT_G16[selector][code]; a BF16 row copies through" {
    const t = std.testing;
    const lut = &tnx.hint4l.moe.HINT4_LUT_G16;
    const code = struct {
        fn of(k: usize) u8 {
            return @intCast((k * 7 + 3) % 16);
        }
        fn sel(g: usize) u32 {
            return @intCast((g * 5 + 1) % 16);
        }
    };
    var row: [72]u8 = undefined;
    for (0..64) |b_i| row[b_i] = code.of(2 * b_i) | (code.of(2 * b_i + 1) << 4);
    var word: u32 = 0;
    for (0..8) |g| word |= code.sel(g) << @intCast(4 * g);
    std.mem.writeInt(u32, row[64..68], word, .little);
    const scale: f32 = 0.015625; // 2^-6: every scale x level (|level| <= 127) is exact in bf16
    std.mem.writeInt(u32, row[68..72], @bitCast(scale), .little);
    var out: [128]u16 = undefined;
    RowFormat.hint4l_g16_b128f.decodeRow(&row, &out);
    for (0..128) |k| {
        const want: f32 = scale * @as(f32, @floatFromInt(lut[code.sel(k / 16)][code.of(k)]));
        const bits: u32 = @bitCast(want);
        try t.expectEqual(@as(u32, 0), bits & 0xFFFF);
        try t.expectEqual(@as(u16, @intCast(bits >> 16)), out[k]);
    }
    try t.expectEqual(@as(usize, 72), RowFormat.hint4l_g16_b128f.rowBytes(128));
    try t.expectEqual(@as(?u32, 128), RowFormat.hint4l_g16_b128f.dimOf(72));
    try t.expectEqual(@as(?u32, null), RowFormat.hint4l_g16_b128f.dimOf(256));

    const bf_src = [_]u16{ 0x3F80, 0xBF80, 0x0001, 0x7F7F };
    var bf_out: [4]u16 = undefined;
    RowFormat.bf16.decodeRow(std.mem.sliceAsBytes(&bf_src), &bf_out);
    try t.expectEqualSlices(u16, &bf_src, &bf_out);
    try t.expectEqual(@as(usize, 256), RowFormat.bf16.rowBytes(128));
}

test "qwen4_hint8: a HINT4XL row decodes to scale x HINT4_LUT_G16_M8[selector byte][code]" {
    const t = std.testing;
    const lut = &tnx.hint4l.moe.HINT4_LUT_G16_M8;
    const code = struct {
        fn of(k: usize) u8 {
            return @intCast((k * 11 + 5) % 16);
        }
        fn sel(g: usize) u8 {
            return @intCast((g * 37 + 200) % 256); // rows past 15, which a nibble selector cannot name
        }
    };
    var row: [76]u8 = undefined;
    for (0..64) |b_i| row[b_i] = code.of(2 * b_i) | (code.of(2 * b_i + 1) << 4);
    for (0..8) |g| row[64 + g] = code.sel(g);
    const scale: f32 = 0.03125; // 2^-5: every scale x level (|level| <= 127) is exact in bf16
    std.mem.writeInt(u32, row[72..76], @bitCast(scale), .little);
    var out: [128]u16 = undefined;
    RowFormat.hint4xl_g16m8_b128f.decodeRow(&row, &out);
    for (0..128) |k| {
        const want: f32 = scale * @as(f32, @floatFromInt(lut[code.sel(k / 16)][code.of(k)]));
        const bits: u32 = @bitCast(want);
        try t.expectEqual(@as(u32, 0), bits & 0xFFFF);
        try t.expectEqual(@as(u16, @intCast(bits >> 16)), out[k]);
    }
    try t.expectEqual(@as(usize, 76), RowFormat.hint4xl_g16m8_b128f.rowBytes(128));
    try t.expectEqual(@as(?u32, 128), RowFormat.hint4xl_g16m8_b128f.dimOf(76));
    try t.expectEqual(@as(?u32, null), RowFormat.hint4xl_g16m8_b128f.dimOf(72));
}

test "qwen4_hint8: a HINT4L table returns the same decoded rows from disk, the offload cache, held memory and the gather pool" {
    try expectReadersAgree(.hint4l_g16_b128f);
}

test "qwen4_hint8: a HINT4XL table returns the same decoded rows from disk, the offload cache, held memory and the gather pool" {
    try expectReadersAgree(.hint4xl_g16m8_b128f);
}

/// A two-shard table of `fmt` rows (random codes and selectors, finite scales): every reader returns each row as the
/// format's own decode of its stored bytes.
fn expectReadersAgree(fmt: RowFormat) !void {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();

    const rb = fmt.rowBytes(RowFormat.hint4l_row_width);
    const dim_u: usize = RowFormat.hint4l_row_width;
    const eos_tok: u32 = 999;
    const hash = try NgramHash.init(1000, 3, 8, 17, 16, 42, 0, eos_tok);
    const total_rows: usize = @intCast(hash.total_rows);
    const rows0 = total_rows / 2;
    const rows1 = total_rows - rows0;

    // Random codes and selectors; finite scales.
    const raw = try alloc.alloc(u8, total_rows * rb);
    defer alloc.free(raw);
    var prng = std.Random.DefaultPrng.init(1207);
    prng.random().bytes(raw);
    for (0..total_rows) |r| {
        const sc: f32 = 0.0007 * @as(f32, @floatFromInt(1 + r % 13));
        std.mem.writeInt(u32, raw[r * rb + rb - 4 ..][0..4], @bitCast(sc), .little);
    }

    const names = [_][]const u8{
        "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight",
    };
    const parts = [_][]const u8{ raw[0 .. rows0 * rb], raw[rows0 * rb ..] };
    const part_rows = [_]usize{ rows0, rows1 };
    const files = [_][]const u8{ "s0.safetensors", "s1.safetensors" };
    for (0..2) |i| {
        const hdr = try std.fmt.allocPrint(alloc, "{{\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ names[i], part_rows[i], rb, parts[i].len });
        defer alloc.free(hdr);
        const st = try alloc.alloc(u8, 8 + hdr.len + parts[i].len);
        defer alloc.free(st);
        std.mem.writeInt(u64, st[0..8], hdr.len, .little);
        @memcpy(st[8..][0..hdr.len], hdr);
        @memcpy(st[8 + hdr.len ..], parts[i]);
        try td.dir.writeFile(io, .{ .sub_path = files[i], .data = st });
    }
    const idx_json = try std.fmt.allocPrint(alloc, "{{\"weight_map\":{{\"{s}\":\"s0.safetensors\",\"{s}\":\"s1.safetensors\"}}}}", .{ names[0], names[1] });
    defer alloc.free(idx_json);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    // A BF16 reader refuses the U8 shards; the HINT4L reader opens them.
    try std.testing.expectError(error.UnsupportedPleDtype, EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 2, 2, .bf16));
    var table = try EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 2, 2, fmt);
    defer table.close();
    try std.testing.expectEqual(@as(u32, 128), table.dim);
    try std.testing.expectEqual(@as(u64, total_rows * rb), table.payload_bytes);

    // Row ids across both shards with duplicates, enough for the parallel held gather (>= 2048).
    const row_ids = try alloc.alloc(i64, 4096);
    defer alloc.free(row_ids);
    for (row_ids, 0..) |*slot, i| slot.* = @intCast((i * 37 + (i % 5) * 13) % total_rows);
    const ref = try alloc.alloc(u16, row_ids.len * dim_u);
    defer alloc.free(ref);
    for (row_ids, 0..) |r, i| {
        const ru: usize = @intCast(r);
        fmt.decodeRow(raw[ru * rb ..][0..rb], ref[i * dim_u ..][0..dim_u]);
    }
    var ids: [320]u32 = undefined;
    for (&ids, 0..) |*tok, i| tok.* = if (i == 0 or i == 63 or i == 200 or i == 319) eos_tok else @intCast((i * 29 + 3) % 950);
    const prev_case = [_]u32{ eos_tok, 12 };
    const hashed_rows = try alloc.alloc(i64, ids.len * hash.n_heads);
    defer alloc.free(hashed_rows);
    hash.rowIds(&prev_case, &ids, hashed_rows);
    const ref_hashed = try alloc.alloc(u16, hashed_rows.len * dim_u);
    defer alloc.free(ref_hashed);
    for (hashed_rows, 0..) |r, i| {
        const ru: usize = @intCast(r);
        fmt.decodeRow(raw[ru * rb ..][0..rb], ref_hashed[i * dim_u ..][0..dim_u]);
    }
    const got = try alloc.alloc(u16, row_ids.len * dim_u);
    defer alloc.free(got);
    const got_hashed = try alloc.alloc(u16, ref_hashed.len);
    defer alloc.free(got_hashed);

    // On disk through a 1 MiB offload cache: cold (reads), warm (cache hits), and the hashed gather.
    try table.enableOffloadWithCacheMb(1);
    for (0..2) |_| {
        @memset(got, 0);
        table.gatherBf16(row_ids, got);
        try std.testing.expectEqualSlices(u16, ref, got);
    }
    @memset(got_hashed, 0);
    try table.gatherHashedBf16Parallel(alloc, &hash, &prev_case, &ids, got_hashed);
    try std.testing.expectEqualSlices(u16, ref_hashed, got_hashed);
    try std.testing.expect(table.offloadInfo().lru_hits > 0 and table.offloadInfo().disk_reads > 0);

    // Held in memory: the serial and parallel gathers, the hashed gather and the persistent gather pool.
    table.disableOffload();
    try table.hold(4, false);
    try std.testing.expect(table.isHeld());
    @memset(got, 0);
    table.gatherBf16(row_ids[0..100], got[0 .. 100 * dim_u]);
    try std.testing.expectEqualSlices(u16, ref[0 .. 100 * dim_u], got[0 .. 100 * dim_u]);
    @memset(got, 0);
    table.gatherBf16(row_ids, got);
    try std.testing.expectEqualSlices(u16, ref, got);
    @memset(got_hashed, 0);
    try table.gatherHashedBf16Parallel(alloc, &hash, &prev_case, &ids, got_hashed);
    try std.testing.expectEqualSlices(u16, ref_hashed, got_hashed);
    @memset(got_hashed, 0);
    try table.gatherHashedBf16Fast(&hash, &prev_case, &ids, got_hashed);
    try std.testing.expectEqualSlices(u16, ref_hashed, got_hashed);
}

test "qwen4_hint8: EmbeddedBf16Table hold reads bit-identical rows to disk mmap" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();

    // Two shards: shard_0 has 3 rows x 4 BF16, shard_1 has 2 rows x 4 BF16 in a second file.
    const raw0 = [_]u16{ 100, 101, 102, 103, 200, 201, 202, 203, 300, 301, 302, 303 };
    const raw1 = [_]u16{ 400, 401, 402, 403, 500, 501, 502, 503 };
    const hdr0 = "{\"model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight\":{\"dtype\":\"BF16\",\"shape\":[3,4],\"data_offsets\":[0,24]}}";
    const hdr1 = "{\"model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";

    const st0 = try alloc.alloc(u8, 8 + hdr0.len + raw0.len * 2);
    defer alloc.free(st0);
    std.mem.writeInt(u64, st0[0..8], hdr0.len, .little);
    @memcpy(st0[8..][0..hdr0.len], hdr0);
    @memcpy(st0[8 + hdr0.len ..], std.mem.sliceAsBytes(&raw0));
    try td.dir.writeFile(io, .{ .sub_path = "s0.safetensors", .data = st0 });

    const st1 = try alloc.alloc(u8, 8 + hdr1.len + raw1.len * 2);
    defer alloc.free(st1);
    std.mem.writeInt(u64, st1[0..8], hdr1.len, .little);
    @memcpy(st1[8..][0..hdr1.len], hdr1);
    @memcpy(st1[8 + hdr1.len ..], std.mem.sliceAsBytes(&raw1));
    try td.dir.writeFile(io, .{ .sub_path = "s1.safetensors", .data = st1 });

    const idx_json =
        \\{"weight_map":{
        \\  "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight":"s0.safetensors",
        \\  "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight":"s1.safetensors"
        \\}}
    ;
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var table = try EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 2, 2, .bf16);
    defer table.close();

    const q_rows = [_]i64{ 4, 0, 2, 3, 1 };
    var ref_out: [q_rows.len * 4]u16 = undefined;
    var held_out: [q_rows.len * 4]u16 = undefined;
    var unheld_out: [q_rows.len * 4]u16 = undefined;

    table.gatherBf16(&q_rows, &ref_out);
    try table.hold(4, false);
    try std.testing.expect(table.isHeld());
    table.gatherBf16(&q_rows, &held_out);
    try std.testing.expectEqualSlices(u16, &ref_out, &held_out);

    table.unhold();
    try std.testing.expect(!table.isHeld());
    table.gatherBf16(&q_rows, &unheld_out);
    try std.testing.expectEqualSlices(u16, &ref_out, &unheld_out);
}

test "qwen4_hint8: gatherHashedBf16Parallel matches rowIds + gatherBf16 bit-for-bit" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();

    const eos_tok: u32 = 999;
    const hash = try NgramHash.init(1000, 3, 8, 17, 16, 42, 0, eos_tok);
    const dim_u: usize = 128;
    const total_rows: usize = @intCast(hash.total_rows);

    const raw = try alloc.alloc(u16, total_rows * dim_u);
    defer alloc.free(raw);
    for (raw, 0..) |*slot, idx| {
        slot.* = @intCast((idx * 131 + 7) & 0xFFFF);
    }

    const hdr = try std.fmt.allocPrint(
        alloc,
        "{{\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ total_rows, dim_u, total_rows * dim_u * 2 },
    );
    defer alloc.free(hdr);

    const st_bytes = try alloc.alloc(u8, 8 + hdr.len + raw.len * 2);
    defer alloc.free(st_bytes);
    std.mem.writeInt(u64, st_bytes[0..8], hdr.len, .little);
    @memcpy(st_bytes[8..][0..hdr.len], hdr);
    @memcpy(st_bytes[8 + hdr.len ..], std.mem.sliceAsBytes(raw));
    try td.dir.writeFile(io, .{ .sub_path = "s0.safetensors", .data = st_bytes });

    const idx_json =
        \\{"weight_map":{
        \\  "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":"s0.safetensors"
        \\}}
    ;
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var table = try EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 1, 1, .bf16);
    defer table.close();
    try table.hold(4, false);

    var ids: [320]u32 = undefined;
    for (&ids, 0..) |*tok, idx| {
        tok.* = if (idx == 0 or idx == 1 or idx == 63 or idx == 64 or idx == 200 or idx == 319)
            eos_tok
        else
            @intCast((idx * 37 + 11) % 950);
    }

    const ref_rows = try alloc.alloc(i64, ids.len * hash.n_heads);
    defer alloc.free(ref_rows);
    const ref_out = try alloc.alloc(u16, ids.len * hash.n_heads * dim_u);
    defer alloc.free(ref_out);
    const fast_out = try alloc.alloc(u16, ids.len * hash.n_heads * dim_u);
    defer alloc.free(fast_out);

    const prev_cases = [_][2]u32{
        .{ eos_tok, 12 },
        .{ 12, eos_tok },
        .{ 45, 67 },
    };
    for (prev_cases) |prev_case| {
        hash.rowIds(&prev_case, &ids, ref_rows);
        table.gatherBf16(ref_rows, ref_out);
        @memset(fast_out, 0);
        try table.gatherHashedBf16Parallel(alloc, &hash, &prev_case, &ids, fast_out);
        try std.testing.expectEqualSlices(u16, ref_out, fast_out);
    }
}

test "qwen4_hint8: OffloadLru hit, touch, and LRU eviction order" {
    const alloc = std.testing.allocator;
    const row_b: usize = 8;
    const budget: u64 = 3 * (row_b + OffloadLru.OVERHEAD);
    var lru = (try OffloadLru.init(alloc, budget, row_b)).?;
    defer lru.deinit();
    try std.testing.expectEqual(@as(u32, 3), lru.cap);

    const v1 = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const v2 = [_]u8{ 11, 12, 13, 14, 15, 16, 17, 18 };
    const v3 = [_]u8{ 21, 22, 23, 24, 25, 26, 27, 28 };
    const v4 = [_]u8{ 31, 32, 33, 34, 35, 36, 37, 38 };
    const v5 = [_]u8{ 41, 42, 43, 44, 45, 46, 47, 48 };
    var out: [row_b]u8 = undefined;

    try std.testing.expect(!lru.put(10, &v1));
    try std.testing.expect(!lru.put(20, &v2));
    try std.testing.expect(!lru.put(30, &v3));

    // Touch 10 -> order becomes [10, 30, 20]; next put evicts 20.
    try std.testing.expect(lru.get(10, &out));
    try std.testing.expectEqualSlices(u8, &v1, &out);
    try std.testing.expect(!lru.get(999, &out));

    try std.testing.expect(lru.put(40, &v4));
    try std.testing.expect(!lru.contains(20));
    try std.testing.expect(lru.contains(10) and lru.contains(30) and lru.contains(40));

    // Re-putting existing 30 touches it without eviction -> order [30, 40, 10]; next put evicts 10.
    try std.testing.expect(!lru.put(30, &v3));
    try std.testing.expect(lru.put(50, &v5));
    try std.testing.expect(!lru.contains(10));
    try std.testing.expect(lru.contains(30) and lru.contains(40) and lru.contains(50));

    try std.testing.expect((try OffloadLru.init(alloc, row_b + OffloadLru.OVERHEAD, row_b)) == null);
}

test "qwen4_hint8: EmbeddedBf16Table unheld fast offload matches held and ref bit-for-bit" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();

    const dim_u: usize = 128;
    const rows0: usize = 2200;
    const rows1: usize = 2300;
    const total_rows = rows0 + rows1; // 4500 rows (~1.15 MiB > 1 MiB LRU cap)

    const raw0 = try alloc.alloc(u16, rows0 * dim_u);
    defer alloc.free(raw0);
    for (raw0, 0..) |*slot, idx| slot.* = @intCast((idx * 73 + 19) & 0xFFFF);

    const raw1 = try alloc.alloc(u16, rows1 * dim_u);
    defer alloc.free(raw1);
    for (raw1, 0..) |*slot, idx| slot.* = @intCast((idx * 139 + 53) & 0xFFFF);

    const hdr0 = try std.fmt.allocPrint(
        alloc,
        "{{\"model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ rows0, dim_u, rows0 * dim_u * 2 },
    );
    defer alloc.free(hdr0);
    const hdr1 = try std.fmt.allocPrint(
        alloc,
        "{{\"model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ rows1, dim_u, rows1 * dim_u * 2 },
    );
    defer alloc.free(hdr1);

    const st0 = try alloc.alloc(u8, 8 + hdr0.len + raw0.len * 2);
    defer alloc.free(st0);
    std.mem.writeInt(u64, st0[0..8], hdr0.len, .little);
    @memcpy(st0[8..][0..hdr0.len], hdr0);
    @memcpy(st0[8 + hdr0.len ..], std.mem.sliceAsBytes(raw0));
    try td.dir.writeFile(io, .{ .sub_path = "s0.safetensors", .data = st0 });

    const st1 = try alloc.alloc(u8, 8 + hdr1.len + raw1.len * 2);
    defer alloc.free(st1);
    std.mem.writeInt(u64, st1[0..8], hdr1.len, .little);
    @memcpy(st1[8..][0..hdr1.len], hdr1);
    @memcpy(st1[8 + hdr1.len ..], std.mem.sliceAsBytes(raw1));
    try td.dir.writeFile(io, .{ .sub_path = "s1.safetensors", .data = st1 });

    const idx_json =
        \\{"weight_map":{
        \\  "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight":"s0.safetensors",
        \\  "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight":"s1.safetensors"
        \\}}
    ;
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var table = try EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 2, 2, .bf16);
    defer table.close();

    // Small decode batch with duplicate rows across both shards.
    const small_rows = [_]i64{ 5, 2200, 5, 4499, 12, 2200, 0, 4499, 5, 2199, 2201, 12 };
    var ref_small: [small_rows.len * dim_u]u16 = undefined;
    var fast_small: [small_rows.len * dim_u]u16 = undefined;

    // 4096-row multi-shard batch with duplicates.
    const large_rows = try alloc.alloc(i64, 4096);
    defer alloc.free(large_rows);
    for (large_rows, 0..) |*slot, idx| {
        slot.* = @intCast((idx * 37 + (idx % 5) * 13) % total_rows);
    }
    const ref_large = try alloc.alloc(u16, large_rows.len * dim_u);
    defer alloc.free(ref_large);
    const fast_large = try alloc.alloc(u16, large_rows.len * dim_u);
    defer alloc.free(fast_large);

    // Gather ground-truth reference while held in memory.
    try table.hold(4, false);
    try std.testing.expect(table.isHeld());
    table.gatherBf16(&small_rows, &ref_small);
    table.gatherBf16(large_rows, ref_large);

    // Also capture hashed parallel ground-truth while held.
    const hash = try NgramHash.init(1000, 3, 8, 17, 16, 42, 0, 999);
    var ids: [320]u32 = undefined;
    for (&ids, 0..) |*tok, idx| {
        tok.* = if (idx == 0 or idx == 63 or idx == 200 or idx == 319) 999 else @intCast((idx * 29 + 3) % 950);
    }
    const prev_case = [_]u32{ 999, 12 };
    const ref_hashed = try alloc.alloc(u16, ids.len * hash.n_heads * dim_u);
    defer alloc.free(ref_hashed);
    const fast_hashed = try alloc.alloc(u16, ids.len * hash.n_heads * dim_u);
    defer alloc.free(fast_hashed);
    try table.gatherHashedBf16Parallel(alloc, &hash, &prev_case, &ids, ref_hashed);

    // Transition to unheld + 1 MiB offload LRU cache.
    table.unhold();
    try std.testing.expect(!table.isHeld());
    try table.enableOffloadWithCacheMb(1);

    // Cold small decode batch + warm repeat (hits LRU).
    @memset(&fast_small, 0);
    table.gatherBf16(&small_rows, &fast_small);
    try std.testing.expectEqualSlices(u16, &ref_small, &fast_small);
    @memset(&fast_small, 0);
    table.gatherBf16(&small_rows, &fast_small);
    try std.testing.expectEqualSlices(u16, &ref_small, &fast_small);

    // 4096-row multi-shard batch (misses + evictions + duplicates) + warm repeat.
    @memset(fast_large, 0);
    table.gatherBf16(large_rows, fast_large);
    try std.testing.expectEqualSlices(u16, ref_large, fast_large);
    @memset(fast_large, 0);
    table.gatherBf16(large_rows, fast_large);
    try std.testing.expectEqualSlices(u16, ref_large, fast_large);

    // Parallel hash + offloaded gather path.
    @memset(fast_hashed, 0);
    try table.gatherHashedBf16Parallel(alloc, &hash, &prev_case, &ids, fast_hashed);
    try std.testing.expectEqualSlices(u16, ref_hashed, fast_hashed);

    const info = table.offloadInfo();
    try std.testing.expect(info.lookups > 0);
    try std.testing.expect(info.lru_hits > 0);
    try std.testing.expect(info.coalesced > 0);
    try std.testing.expect(info.disk_reads > 0);
}
