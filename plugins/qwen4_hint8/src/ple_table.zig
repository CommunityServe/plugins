//! Embedded BF16 PLE n-gram table reader and n-gram row hashing for Qwen4-35B-A3B.
//! Memory-maps the 128 BF16 `ple_embedding.ngram_embedding.shard_*.weight` slices
//! directly from disk without copying 41 GB to the GPU.

const std = @import("std");
const builtin = @import("builtin");

const c = struct {
    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
};
const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

pub const MAX_HEADS: usize = 32;
pub const MAX_NGRAM_SIZE: usize = 8;

var g_ple_workers: std.atomic.Value(u8) = .init(0); // 0=unset
var g_ple_superpage_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)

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

pub const ResidentMode = enum { off, auto, wired };

pub fn parseResidentMode(raw: ?[]const u8) !ResidentMode {
    const val = raw orelse return .auto;
    if (val.len == 0 or std.mem.eql(u8, val, "auto") or std.mem.eql(u8, val, "1")) return .auto;
    if (std.mem.eql(u8, val, "0") or std.mem.eql(u8, val, "off")) return .off;
    if (std.mem.eql(u8, val, "wired")) return .wired;
    return error.InvalidNgramResidentSetting;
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

/// Embedded BF16 n-gram table split across `split_ngram_parts` safetensors shard tensors.
pub const EmbeddedBf16Table = struct {
    allocator: std.mem.Allocator,
    files: []MappedFile,
    shards: []ShardSlice,
    rows: u64,
    dim: u32,
    payload_bytes: u64,
    held: []align(std.heap.page_size_min) u8 = &.{},
    held_wired: bool = false,
    held_superpage: bool = false,

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, layer_idx: u32, num_shards: u32) !EmbeddedBf16Table {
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
            if (dt != .string or !std.mem.eql(u8, dt.string, "BF16")) return error.UnsupportedPleDtype;
            const sh = tv.object.get("shape") orelse return error.InvalidSafetensorsFile;
            const offs = tv.object.get("data_offsets") orelse return error.InvalidSafetensorsFile;
            if (sh != .array or sh.array.items.len != 2 or offs != .array or offs.array.items.len != 2) return error.InvalidSafetensorsFile;
            const r_u: u64 = @intCast(sh.array.items[0].integer);
            const d_u: u32 = @intCast(sh.array.items[1].integer);
            const o0: usize = @intCast(offs.array.items[0].integer);
            const o1: usize = @intCast(offs.array.items[1].integer);
            if (o1 - o0 != r_u * d_u * 2) return error.InvalidSafetensorsFile;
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
        };
    }

    pub fn close(self: *EmbeddedBf16Table) void {
        self.unhold();
        for (self.files) |mf| {
            std.posix.munmap(mf.map);
            _ = c.close(mf.fd);
        }
        self.allocator.free(self.files);
        self.allocator.free(self.shards);
    }

    pub fn isHeld(self: *const EmbeddedBf16Table) bool {
        return self.held.len > 0;
    }

    pub fn unhold(self: *EmbeddedBf16Table) void {
        if (self.held.len > 0) {
            std.posix.munmap(self.held);
            self.held = &.{};
            self.held_wired = false;
            self.held_superpage = false;
        }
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

        const row_bytes: usize = @as(usize, self.dim) * 2;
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
                const take = @min(chunk_bytes, slice_bytes - off);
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
    }

    fn locate(self: *const EmbeddedBf16Table, row: u64) struct { slice: *const ShardSlice, local: u64 } {
        std.debug.assert(row < self.rows);
        var lo: usize = 0;
        var hi: usize = self.shards.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.shards[mid].first_row <= row) lo = mid else hi = mid;
        }
        return .{ .slice = &self.shards[lo], .local = row - self.shards[lo].first_row };
    }

    /// Copy raw little-endian u16 BF16 row values for each requested row id.
    pub fn gatherBf16(self: *const EmbeddedBf16Table, row_ids: []const i64, out_u16: []u16) void {
        const d: usize = self.dim;
        const row_bytes = d * 2;
        std.debug.assert(out_u16.len == row_ids.len * d);
        if (self.held.len > 0) {
            const max_workers: usize = pleGatherWorkers();
            if (row_ids.len >= 2048 and max_workers > 1) {
                const GatherCtx = struct {
                    held: []const u8,
                    row_ids: []const i64,
                    out_u16: []u16,
                    dim: usize,
                    row_bytes: usize,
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
                            const dst_bytes = std.mem.sliceAsBytes(ctx.out_u16[idx * dim_u ..][0..dim_u]);
                            @memcpy(dst_bytes, ctx.held[src_off .. src_off + rb]);
                        }
                    }
                };
                const ctx = GatherCtx{
                    .held = self.held,
                    .row_ids = row_ids,
                    .out_u16 = out_u16,
                    .dim = d,
                    .row_bytes = row_bytes,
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
                const dst_bytes = std.mem.sliceAsBytes(out_u16[idx * d ..][0..d]);
                @memcpy(dst_bytes, self.held[src_off .. src_off + row_bytes]);
            }
            return;
        }
        for (row_ids, 0..) |r, idx| {
            const where = self.locate(@intCast(r));
            const src_off = where.slice.data_off + @as(usize, @intCast(where.local)) * row_bytes;
            const src = self.files[where.slice.file_idx].map[src_off .. src_off + row_bytes];
            const dst_bytes = std.mem.sliceAsBytes(out_u16[idx * d ..][0..d]);
            @memcpy(dst_bytes, src);
        }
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

        if (self.held.len == 0 or ids.len < 256) {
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

        const row_bytes = d * 2;
        const GatherHashCtx = struct {
            held: []const u8,
            hash: *const NgramHash,
            prev: []const u32,
            ids: []const u32,
            eos_dist: []const u8,
            out_u16: []u16,
            dim: usize,
            row_bytes: usize,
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
                        if (rb > 128) @prefetch(held_ptr + off + 128, .{ .rw = .read, .locality = 0, .cache = .data });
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
                            if (rb > 128) @prefetch(held_ptr + off + 128, .{ .rw = .read, .locality = 0, .cache = .data });
                        }
                    }

                    for (0..cur_cnt) |bi| {
                        const tok_idx = tok_base + bi;
                        const off_slice = cur_offs[bi * nh_u ..][0..nh_u];
                        for (0..nh_u) |hh| {
                            const src_off = off_slice[hh];
                            const dst_bytes = std.mem.sliceAsBytes(ctx.out_u16[(tok_idx * nh_u + hh) * dim_u ..][0..dim_u]);
                            @memcpy(dst_bytes, ctx.held[src_off .. src_off + rb]);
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
            .ctx_len = ctx_len,
            .worker_count = 1,
        };
        single_ctx.runWorker(0);
    }
};

test "qwen4_hint8: parseResidentMode and residentFits handle all settings and 7/8 RAM cap" {
    try std.testing.expectEqual(ResidentMode.auto, try parseResidentMode(null));
    try std.testing.expectEqual(ResidentMode.auto, try parseResidentMode(""));
    try std.testing.expectEqual(ResidentMode.auto, try parseResidentMode("auto"));
    try std.testing.expectEqual(ResidentMode.auto, try parseResidentMode("1"));
    try std.testing.expectEqual(ResidentMode.off, try parseResidentMode("0"));
    try std.testing.expectEqual(ResidentMode.off, try parseResidentMode("off"));
    try std.testing.expectEqual(ResidentMode.wired, try parseResidentMode("wired"));
    try std.testing.expectError(error.InvalidNgramResidentSetting, parseResidentMode("bogus"));

    const total: u64 = 512 * 1024 * 1024 * 1024;
    try std.testing.expect(residentFits(20 * 1024 * 1024 * 1024, 41 * 1024 * 1024 * 1024, total));
    try std.testing.expect(!residentFits(430 * 1024 * 1024 * 1024, 41 * 1024 * 1024 * 1024, total));
    try std.testing.expect(!residentFits(0, 1024, 0));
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
    var table = try EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 2, 2);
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
    var table = try EmbeddedBf16Table.open(alloc, pbuf[0..root_len], 1, 1);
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
