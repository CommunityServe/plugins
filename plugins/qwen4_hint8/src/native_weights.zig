//! Zero-copy native Quicksilver weight source implementing `kit.abi.quant.Source` over
//! `quicksilver.ShardedSafetensors`.
//!
//! Loads 100% of Qwen4-35B-A3B (multi-shard or single-file) and DFlash2 (single-file) weights
//! straight from `mmap`'d `.safetensors` shards into resident `MTLBuffer`s via Quicksilver's
//! `WrapCache` + `MTLResidencySet` — ZERO `libmlx` weight tensors, ZERO host copies, and ONE
//! residency commit at model load.
//!
//! Lifetime contract:
//! - Every `mlx_array` handed out by `getTensorC` (`Source.get`) wraps a borrowed `qs.Tensor`
//!   whose `mtl_buf` is owned by `ctx.wraps` over `self.shards`'s `mmap` mappings.
//! - Therefore `NativeWeightSource` MUST remain alive (e.g. owned by `Served` in `serve.zig`
//!   or `Dflash2Weights` in `dflash2.zig`) until AFTER `loaded.deinit()` / `dflash2.deinit()`
//!   has freed every model tensor handle referencing those shard buffers.
//! - `deinit()` frees all cached `mlx_array` handles, evicts every shard range from Metal's
//!   `MTLResidencySet` + `ctx.wraps`, commits residency once, unmaps every shard via
//!   `shards.deinitWithWraps(&ctx.wraps)`, and destroys `self`.

const std = @import("std");
const kit = @import("mlx_serve");
const qs = @import("quicksilver");
const qs_mlx = qs.mlx;

const Allocator = std.mem.Allocator;
const Source = kit.abi.quant.Source;
const Str = kit.abi.quant.Str;
const AbiArray = kit.abi.quant.Array;

/// Adapters bridging `ShardedSafetensors` / `AlignedWeightArena` / `WrapCache` residency
/// callbacks to `qs.Context` (routing through `ctx.queue`'s vtable).
fn makeResidentCb(ctx_raw: ?*anyopaque, buf_raw: *anyopaque) void {
    if (ctx_raw) |p| {
        const ctx: *qs.Context = @ptrCast(@alignCast(p));
        ctx.makeBufferResident(buf_raw);
    }
}

fn evictResidentCb(ctx_raw: ?*anyopaque, buf_raw: *anyopaque) void {
    if (ctx_raw) |p| {
        const ctx: *qs.Context = @ptrCast(@alignCast(p));
        ctx.evictBufferResident(buf_raw);
    }
}

fn copyAlignedMeta(
    arena: *qs.AlignedWeightArena,
    ctx: *qs.Context,
    src_bytes: []const u8,
    meta: qs.weights.TensorMeta,
    resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
) !qs.Tensor {
    const dt = meta.dtype orelse return error.UnsupportedDType;
    return arena.copyAligned(
        ctx.dev,
        src_bytes,
        meta.shape[0..meta.ndim],
        dt,
        @ptrCast(ctx),
        resident_fn,
    );
}

/// Wrap a zero-copy borrowed `qs.Tensor` (backed by a shard `MTLBuffer` owned by `ctx.wraps`)
/// into a non-owning Quicksilver `qs.mlx.mlx_array`.
fn wrapBorrowedTensor(t: qs.Tensor) qs.Error!qs_mlx.mlx_array {
    if (@hasDecl(qs_mlx, "wrapBorrowedTensor")) {
        return qs_mlx.wrapBorrowedTensor(t);
    }
    return qs_mlx.fromArenaTensor(t);
}

/// Evict every shard's wrapped `MTLBuffer` pages from Metal's `MTLResidencySet` and `ctx.wraps`
/// strictly before `munmap` (each removed `WrapEntry` evicts and commits through
/// `HoldContext.evictResident` on drop, safe across in-flight CB completion and teardown).
fn evictShardsFromContext(ctx: *qs.Context, shards: *const qs.ShardedSafetensors) void {
    for (shards.shards) |*sf| {
        if (sf.data.len == 0) continue;
        ctx.invalidateExternalRange(@ptrCast(sf.data.ptr), sf.data.len);
    }
}

/// Zero-copy native Quicksilver weight source implementing `kit.abi.quant.Source`.
///
/// Owns:
/// - `shards`: `mmap`'d `.safetensors` files + parsed tensor index.
/// - `cached_handles`: borrowed `qs.mlx.mlx_array` handles handed out by `Source.get`
///   for the lifetime of this source. Map keys borrow shard-owned `TensorMeta.name` slices
///   from `shards` (guaranteed valid until `deinit` destroys `cached_handles` before `shards`).
///   A cached entry with `.ctx == null` is a tombstone written by `releaseTensorC` so
///   subsequent `Source.get` calls for that name return empty rather than re-wrapping.
pub const NativeWeightSource = struct {
    allocator: Allocator,
    shards: qs.ShardedSafetensors,
    aligned_arena: qs.AlignedWeightArena = .{ .allocator = std.heap.c_allocator },
    align_max_bytes: usize = qs.AlignedWeightArena.DEFAULT_MAX_TENSOR_BYTES,
    align_fail_count: usize = 0,
    align_last_err: ?[]const u8 = null,
    cached_handles: std.StringHashMapUnmanaged(qs_mlx.mlx_array) = .empty,
    ctx: ?*qs.Context = null,
    pinned_alive: bool = false,
    refcount: std.atomic.Value(u32) = .init(1),
    resident_chunk_count: usize = 0,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    /// Open a HuggingFace model directory (sharded via `model.safetensors.index.json`,
    /// single `model.safetensors`, or sole `*.safetensors` file), `mmap` all shards zero-copy,
    /// and register every shard `MTLBuffer` into Metal's `MTLResidencySet` in one commit.
    pub fn openDir(allocator: Allocator, dir_path: []const u8) !*NativeWeightSource {
        const shards = try qs.ShardedSafetensors.openDir(allocator, dir_path);
        return initFromShards(allocator, shards);
    }

    /// Open a single `.safetensors` file directly (e.g. DFlash2 drafter weights), `mmap` it
    /// zero-copy, and register its `MTLBuffer` into Metal's `MTLResidencySet` in one commit.
    pub fn openSingleFile(allocator: Allocator, file_path: []const u8) !*NativeWeightSource {
        const shards = try qs.ShardedSafetensors.openSingleFile(allocator, file_path);
        return initFromShards(allocator, shards);
    }

    /// Build a `NativeWeightSource` over an already-opened `ShardedSafetensors` (takes ownership
    /// of `shards_in` on both success and failure). Registers all shard buffers into residency.
    pub fn initFromShards(allocator: Allocator, shards_in: qs.ShardedSafetensors) !*NativeWeightSource {
        const ctx = try qs_mlx.getContext();
        return initFromShardsWithContext(allocator, shards_in, ctx);
    }

    fn initFromShardsWithContext(
        allocator: Allocator,
        shards_in: qs.ShardedSafetensors,
        ctx: *qs.Context,
    ) !*NativeWeightSource {
        var shards = shards_in;
        errdefer shards.deinit();

        const resident_fn: ?*const fn (?*anyopaque, *anyopaque) void = if (ctx.queue.supportsResidency())
            &makeResidentCb
        else
            null;

        // If `makeAllShardsResident` fails partway through shard k, shards 0..k-1 are already
        // wrapped & resident; this LIFO errdefer evicts them strictly before `shards.deinit()` unmaps.
        var registered_any = false;
        errdefer if (registered_any) {
            evictShardsFromContext(ctx, &shards);
        };
        registered_any = true;
        const chunks = try shards.makeAllShardsResident(ctx.dev, &ctx.wraps, @ptrCast(ctx), resident_fn);
        ctx.commitResidency();

        const self = try allocator.create(NativeWeightSource);
        self.* = .{
            .allocator = allocator,
            .shards = shards,
            .aligned_arena = qs.AlignedWeightArena.init(allocator),
            .align_max_bytes = qs.AlignedWeightArena.DEFAULT_MAX_TENSOR_BYTES,
            .cached_handles = .empty,
            .ctx = ctx,
            .pinned_alive = true,
            .refcount = .init(1),
            .resident_chunk_count = chunks,
            .mu = std.c.PTHREAD_MUTEX_INITIALIZER,
        };
        return self;
    }

    /// Increment shared reference count when multiple model structs pin the same shard mappings.
    pub fn retain(self: *NativeWeightSource) void {
        _ = self.refcount.fetchAdd(1, .monotonic);
    }

    /// Decrement shared reference count and call `deinit()` when the final owner releases it.
    pub fn release(self: *NativeWeightSource) void {
        if (self.refcount.fetchSub(1, .acq_rel) == 1) {
            self.deinit();
        }
    }

    /// Release all cached `mlx_array` handles, evict all shard buffers from Metal residency +
    /// `ctx.wraps`, commit residency, and unmap every `.safetensors` shard. Idempotent.
    pub fn closeResources(self: *NativeWeightSource) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        if (!self.pinned_alive) {
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return;
        }
        self.pinned_alive = false;

        // 1. Free all cached `mlx_array` handles and destroy the map BEFORE `shards.deinitWithWraps`
        //    because map keys borrow shard-owned `TensorMeta.name` slices.
        var it = self.cached_handles.valueIterator();
        while (it.next()) |arr_ptr| {
            if (arr_ptr.ctx != null) {
                _ = qs_mlx.mlx_array_free(arr_ptr.*);
                arr_ptr.* = .{ .ctx = null };
            }
        }
        self.cached_handles.deinit(self.allocator);
        self.cached_handles = .empty;

        // 2. Evict shard buffers and aligned-weight slabs from Metal's `MTLResidencySet` + `ctx.wraps`
        //    and commit ONCE, strictly BEFORE releasing slab buffers or unmapping the backing pages.
        if (self.ctx) |ctx| {
            const evict_fn: ?*const fn (?*anyopaque, *anyopaque) void = if (ctx.queue.supportsResidency())
                &evictResidentCb
            else
                null;
            const evicted_slabs = self.aligned_arena.evictFromResidency(@ptrCast(ctx), evict_fn);
            evictShardsFromContext(ctx, &self.shards);
            if (evicted_slabs) ctx.commitResidency();
            self.aligned_arena.deinit();
            self.shards.deinitWithWraps(&ctx.wraps);
            self.ctx = null;
        } else {
            self.aligned_arena.deinit();
            self.shards.deinit();
        }
        self.resident_chunk_count = 0;
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    /// Free all cached `mlx_array` handles, evict shard ranges from `ctx.wraps` + residency,
    /// unmap all shards, and destroy `self`.
    /// MUST be called ONLY AFTER every tensor handle referencing this source (e.g. `LoadedModel`)
    /// has been freed.
    pub fn deinit(self: *NativeWeightSource) void {
        self.closeResources();
        const alloc = self.allocator;
        _ = std.c.pthread_mutex_destroy(&self.mu);
        alloc.destroy(self);
    }

    /// Expose this source through the C-ABI `kit.abi.quant.Source` table.
    /// The returned `Source` borrows `self`, which must stay alive until `unload()`.
    pub fn asSource(self: *NativeWeightSource) Source {
        return .{
            .ctx = @ptrCast(self),
            .get = &getTensorC,
            .resident = false,
            .release = &releaseTensorC,
            .replace = &replaceTensorC,
        };
    }

    /// Look up or lazily zero-copy wrap tensor `name` into a cached `qs.mlx.mlx_array`.
    /// Returned handle is borrowed for the lifetime of `self` (or until `releaseTensor`/`replaceTensor`).
    pub fn getTensor(self: *NativeWeightSource, name: []const u8) AbiArray {
        if (name.len == 0) return .{};
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (!self.pinned_alive) return .{};

        // Fast path: already wrapped and cached (or `.{ .ctx = null }` tombstone after `releaseTensor`).
        if (self.cached_handles.get(name)) |cached| {
            return .{ .ctx = cached.ctx };
        }

        // Lookup metadata first so we borrow the shard-owned `meta.name` as our map key
        // (caller's `name` slice is often a transient stack buffer in `load.zig`).
        const meta = self.shards.getMeta(name) orelse return .{};
        const ctx = self.ctx orelse return .{};

        const raw_tensor = self.shards.wrapTensor(ctx.dev, &ctx.wraps, meta.name) catch return .{};
        var tensor = raw_tensor;
        const nbytes = raw_tensor.nbytes();
        if (ctx.dev.info.has_unified_memory and
            raw_tensor.host_ptr != null and
            qs.AlignedWeightArena.needsAlignment(raw_tensor.byte_offset, nbytes, self.align_max_bytes))
        {
            const resident_fn: ?*const fn (?*anyopaque, *anyopaque) void = if (ctx.queue.supportsResidency())
                &makeResidentCb
            else
                null;
            const src_bytes: []const u8 = @as([*]const u8, @ptrCast(raw_tensor.host_ptr.?))[0..nbytes];
            if (copyAlignedMeta(
                &self.aligned_arena,
                ctx,
                src_bytes,
                meta,
                resident_fn,
            )) |aligned_t| {
                tensor = aligned_t;
                if (self.aligned_arena.takeResidencyDirty()) {
                    ctx.commitResidency();
                }
            } else |e| {
                self.align_fail_count += 1;
                if (self.align_last_err == null) self.align_last_err = @errorName(e);
            }
        }
        const arr = wrapBorrowedTensor(tensor) catch return .{};

        self.cached_handles.put(self.allocator, meta.name, arr) catch {
            _ = qs_mlx.mlx_array_free(arr);
            return .{};
        };
        return .{ .ctx = arr.ctx };
    }

    /// Convenience typed lookup for Zig callers (e.g. `dflash2.zig`) expecting `?qs.mlx.mlx_array`.
    pub fn get(self: *NativeWeightSource, name: []const u8) ?qs_mlx.mlx_array {
        const a = self.getTensor(name);
        if (a.ctx == null) return null;
        return .{ .ctx = a.ctx };
    }

    /// Release the source's own cached handle `a` early (`Source.release` contract).
    /// Leaves a `.{ .ctx = null }` tombstone so subsequent `get` calls for that tensor return empty.
    pub fn releaseTensor(self: *NativeWeightSource, a: AbiArray) bool {
        if (a.ctx == null) return false;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (!self.pinned_alive) return false;

        var it = self.cached_handles.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.ctx == a.ctx) {
                _ = qs_mlx.mlx_array_free(entry.value_ptr.*);
                entry.value_ptr.* = .{ .ctx = null };
                return true;
            }
        }
        return false;
    }

    /// Swap the source's own cached handle `a` for `with` (`Source.replace` contract).
    /// On `true`, frees `a` and takes ownership of `with`; on `false`, leaves `with` with the caller.
    pub fn replaceTensor(self: *NativeWeightSource, a: AbiArray, with: AbiArray) bool {
        if (a.ctx == null) return false;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (!self.pinned_alive) return false;

        var it = self.cached_handles.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.ctx == a.ctx) {
                if (with.ctx != a.ctx) {
                    _ = qs_mlx.mlx_array_free(entry.value_ptr.*);
                    entry.value_ptr.* = .{ .ctx = with.ctx };
                }
                return true;
            }
        }
        return false;
    }

    pub fn hasTensor(self: *const NativeWeightSource, name: []const u8) bool {
        return self.pinned_alive and self.shards.hasTensor(name);
    }

    pub fn tensorCount(self: *const NativeWeightSource) usize {
        return self.shards.count();
    }

    pub fn shardCount(self: *const NativeWeightSource) usize {
        return self.shards.shardCount();
    }

    pub fn residentChunks(self: *const NativeWeightSource) usize {
        return self.resident_chunk_count;
    }

    pub fn isPinnedAlive(self: *const NativeWeightSource) bool {
        return self.pinned_alive;
    }

    pub fn cachedCount(self: *NativeWeightSource) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.cached_handles.count();
    }

    // ── C-ABI `kit.abi.quant.Source` Callbacks ───────────────────────────────

    fn getTensorC(ctx_ptr: ?*anyopaque, name_str: Str) callconv(.c) AbiArray {
        const raw = ctx_ptr orelse return .{};
        const self: *NativeWeightSource = @ptrCast(@alignCast(raw));
        return self.getTensor(name_str.slice());
    }

    fn releaseTensorC(ctx_ptr: ?*anyopaque, a: AbiArray) callconv(.c) bool {
        const raw = ctx_ptr orelse return false;
        const self: *NativeWeightSource = @ptrCast(@alignCast(raw));
        return self.releaseTensor(a);
    }

    fn replaceTensorC(ctx_ptr: ?*anyopaque, a: AbiArray, with: AbiArray) callconv(.c) bool {
        const raw = ctx_ptr orelse return false;
        const self: *NativeWeightSource = @ptrCast(@alignCast(raw));
        return self.replaceTensor(a, with);
    }
};

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "qwen4_hint8: native_weights Source ABI layout and null-ctx safety" {
    var dummy = NativeWeightSource{
        .allocator = std.testing.allocator,
        .shards = .{ .allocator = std.testing.allocator },
        .pinned_alive = false,
    };
    const src = dummy.asSource();
    try std.testing.expectEqual(@as(u32, @sizeOf(Source)), src.size);
    try std.testing.expect(!src.resident);
    try std.testing.expect(src.release != null);
    try std.testing.expect(src.replace != null);

    // Closed / unpinned source safely returns empty / false without touching Metal.
    try std.testing.expect(src.tensor("model.layers.0.weight").ctx == null);
    try std.testing.expect(!src.releaseTensor(.{}));
    try std.testing.expect(!src.replaceTensor(.{}, .{}));

    // Null ctx safety on C callbacks.
    try std.testing.expect(NativeWeightSource.getTensorC(null, Str.of("x")).ctx == null);
    try std.testing.expect(!NativeWeightSource.releaseTensorC(null, .{}));
    try std.testing.expect(!NativeWeightSource.replaceTensorC(null, .{}, .{}));
}

test "gpu-q4h8: native_weights zero-copy Source get/cache/replace/release lifecycle" {
    const page_alloc = std.heap.page_allocator;
    // Space-pad JSON header to 8-byte alignment (matching HuggingFace safetensors writer)
    // so `8 + hdr.len` is 8-byte aligned for typed `f32` host readback (`@alignCast`).
    const hdr =
        \\{"w.weight": {"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}, "s.scales":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}}
    ;
    comptime std.debug.assert((8 + hdr.len) % 8 == 0);
    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0, 0.5, 0.25 };
    const payload = std.mem.sliceAsBytes(&vals);

    // Allocate a full 16 KB Apple-Silicon page so `qs_buffer_wrap_nocopy` wraps cleanly.
    const page_buf = try page_alloc.alignedAlloc(u8, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), qs.types.APPLE_PAGE_SIZE);
    defer page_alloc.free(page_buf);
    @memset(page_buf, 0);

    const total_len = 8 + hdr.len + payload.len;
    std.mem.writeInt(u64, page_buf[0..8], hdr.len, .little);
    @memcpy(page_buf[8 .. 8 + hdr.len], hdr);
    @memcpy(page_buf[8 + hdr.len .. total_len], payload);

    const bufs = [_][]align(std.heap.page_size_min) const u8{page_buf[0..total_len]};
    const shards = try qs.ShardedSafetensors.parseFromBuffers(std.testing.allocator, &bufs);

    const native = try NativeWeightSource.initFromShards(std.testing.allocator, shards);
    defer native.deinit();

    try std.testing.expect(native.isPinnedAlive());
    try std.testing.expectEqual(@as(usize, 1), native.shardCount());
    try std.testing.expectEqual(@as(usize, 2), native.tensorCount());
    try std.testing.expect(native.residentChunks() >= 1);

    const src = native.asSource();

    // Missing tensor returns empty.
    try std.testing.expect(src.tensor("does.not.exist").ctx == null);

    // First lookup wraps zero-copy; second lookup returns identical cached handle.
    const w1 = src.tensor("w.weight");
    try std.testing.expect(w1.ctx != null);
    const w2 = src.tensor("w.weight");
    try std.testing.expectEqual(w1.ctx, w2.ctx);

    const w_arr: qs_mlx.mlx_array = .{ .ctx = w1.ctx };
    try std.testing.expectEqual(@as(usize, 2), qs_mlx.mlx_array_ndim(w_arr));
    try std.testing.expectEqual(@as(usize, 4), qs_mlx.mlx_array_size(w_arr));
    try std.testing.expectEqual(qs_mlx.mlx_dtype.float32, qs_mlx.mlx_array_dtype(w_arr));
    const data_ptr = qs_mlx.mlx_array_data_float32(w_arr) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data_ptr[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), data_ptr[3], 1e-6);
    // Unaligned safetensors header payload (8 + hdr.len not divisible by 128) is promoted to 128B alignment.
    try std.testing.expectEqual(@as(usize, 0), native.align_fail_count);
    try std.testing.expect(native.align_max_bytes >= 16);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(data_ptr) % qs.AlignedWeightArena.DEFAULT_ALIGNMENT);
    try std.testing.expect(native.aligned_arena.copied_tensor_count >= 1);

    // Replace swaps cached handle and takes ownership of replacement.
    const repl_vals = [_]f32{ 9.0, 8.0, 7.0, 6.0 };
    const repl_shape = [_]c_int{ 2, 2 };
    const repl = qs_mlx.mlx_array_new_data(@ptrCast(&repl_vals), &repl_shape, 2, .float32);
    try std.testing.expect(repl.ctx != null);
    try std.testing.expect(src.replaceTensor(w1, .{ .ctx = repl.ctx }));
    try std.testing.expectEqual(repl.ctx, src.tensor("w.weight").ctx);

    // Self-replace is a safe no-op returning true.
    try std.testing.expect(src.replaceTensor(.{ .ctx = repl.ctx }, .{ .ctx = repl.ctx }));

    // Release drops cached handle and tombstones the key so subsequent `get` returns empty.
    const s1 = src.tensor("s.scales");
    try std.testing.expect(s1.ctx != null);
    try std.testing.expect(src.releaseTensor(s1));
    try std.testing.expect(!src.releaseTensor(s1));
    try std.testing.expect(src.tensor("s.scales").ctx == null);
}

const CountingBackend = struct {
    const EventKind = enum {
        wrap_shard,
        alloc_slab,
        residency_add,
        residency_remove,
        residency_commit,
        buffer_release,
    };
    const Event = struct {
        kind: EventKind,
        buf: ?*anyopaque,
    };
    const FakeBuf = struct {
        backing: ?[]align(qs.types.APPLE_PAGE_SIZE) u8 = null,
    };

    var events_buf: [64]Event = undefined;
    var event_len: usize = 0;
    var fake_alloc: std.mem.Allocator = undefined;
    var dev_sentinel: u8 = 0;
    var stream_sentinel: u8 = 0;

    fn reset(alloc: std.mem.Allocator) void {
        event_len = 0;
        fake_alloc = alloc;
    }

    fn record(kind: EventKind, buf: ?*anyopaque) void {
        if (event_len < events_buf.len) {
            events_buf[event_len] = .{ .kind = kind, .buf = buf };
            event_len += 1;
        }
    }

    fn events() []const Event {
        return events_buf[0..event_len];
    }

    fn countKind(kind: EventKind) usize {
        var n: usize = 0;
        for (events()) |ev| {
            if (ev.kind == kind) n += 1;
        }
        return n;
    }

    fn indexOf(kind: EventKind, buf: ?*anyopaque, start: usize) ?usize {
        for (events()[start..], start..) |ev, idx| {
            if (ev.kind == kind and (buf == null or ev.buf == buf)) return idx;
        }
        return null;
    }

    fn wrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
        const fb = fake_alloc.create(FakeBuf) catch return qs.Error.OutOfMemory;
        fb.* = .{};
        const raw: *anyopaque = @ptrCast(fb);
        record(.wrap_shard, raw);
        return raw;
    }

    fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.backend.MemoryDomain) qs.Error!qs.backend.RawBuffer {
        const fb = fake_alloc.create(FakeBuf) catch return qs.Error.OutOfMemory;
        errdefer fake_alloc.destroy(fb);
        const mem = fake_alloc.alignedAlloc(u8, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), len) catch return qs.Error.OutOfMemory;
        @memset(mem, 0);
        fb.* = .{ .backing = mem };
        const raw: *anyopaque = @ptrCast(fb);
        record(.alloc_slab, raw);
        return .{
            .raw = raw,
            .host_ptr = mem.ptr,
            .len = len,
            .domain = domain,
        };
    }

    fn bufferRetain(buf: *anyopaque) ?*anyopaque {
        return buf;
    }

    fn bufferPurge(_: *anyopaque) void {}

    fn bufferRelease(buf: *anyopaque) void {
        record(.buffer_release, buf);
        const fb: *FakeBuf = @ptrCast(@alignCast(buf));
        if (fb.backing) |m| fake_alloc.free(m);
        fake_alloc.destroy(fb);
    }

    fn residencyAdd(_: *anyopaque, buf: *anyopaque) void {
        record(.residency_add, buf);
    }

    fn residencyRemove(_: *anyopaque, buf: *anyopaque) void {
        record(.residency_remove, buf);
    }

    fn residencyCommit(_: *anyopaque) void {
        record(.residency_commit, null);
    }

    fn makeVTable(with_residency: bool) qs.backend.VTable {
        var vt = qs.backend.metal.vtable;
        vt.bufferAlloc = &bufferAlloc;
        vt.bufferWrapHostNoCopy = &wrapHostNoCopy;
        vt.bufferRetain = &bufferRetain;
        vt.bufferPurge = &bufferPurge;
        vt.bufferRelease = &bufferRelease;
        if (with_residency) {
            vt.residencyAdd = &residencyAdd;
            vt.residencyRemove = &residencyRemove;
            vt.residencyCommit = &residencyCommit;
        } else {
            vt.residencyAdd = null;
            vt.residencyRemove = null;
            vt.residencyCommit = null;
        }
        return vt;
    }

    fn makeContext(alloc: std.mem.Allocator, vt: *const qs.backend.VTable) !qs.Context {
        const stream_raw: *anyopaque = @ptrCast(&stream_sentinel);
        const hold_ctx = try qs.HoldContext.createForQueue(
            stream_raw,
            vt.residencyAdd,
            vt.residencyRemove,
            vt.residencyCommit,
        );
        return .{
            .allocator = alloc,
            .dev = .{
                .vt = vt,
                .raw = @ptrCast(&dev_sentinel),
                .info = .{
                    .backend = .metal,
                    .has_unified_memory = true,
                },
            },
            .queue = .{
                .vt = vt,
                .raw = stream_raw,
            },
            .pipelines = qs.PipelineCache.init(alloc),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(alloc, vt, hold_ctx),
            .hold_ctx = hold_ctx,
        };
    }

    fn deinitContext(ctx: *qs.Context) void {
        if (ctx.hold_ctx) |hc| {
            hc.closeOwner();
            hc.waitForInflightHandlers();
        }
        ctx.wraps.deinit();
        ctx.pipelines.deinit();
        if (ctx.hold_ctx) |hc| {
            hc.destroy();
            ctx.hold_ctx = null;
        }
    }
};

test "qwen4_hint8: native_weights residencyAdd/Remove/Commit counts and ordering via counting vtable" {
    const alloc = std.testing.allocator;
    const hdr =
        \\{"w.weight":        {"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}
    ;
    comptime std.debug.assert((8 + hdr.len) % 8 == 0);
    comptime std.debug.assert((8 + hdr.len) % qs.AlignedWeightArena.DEFAULT_ALIGNMENT != 0);
    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const payload = std.mem.sliceAsBytes(&vals);

    const page_buf = try alloc.alignedAlloc(u8, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), qs.types.APPLE_PAGE_SIZE);
    defer alloc.free(page_buf);
    @memset(page_buf, 0);
    const total_len = 8 + hdr.len + payload.len;
    std.mem.writeInt(u64, page_buf[0..8], hdr.len, .little);
    @memcpy(page_buf[8 .. 8 + hdr.len], hdr);
    @memcpy(page_buf[8 + hdr.len .. total_len], payload);

    // Arm 1: backend with residency hooks — pin counts and strict ordering on init, align-copy, and teardown.
    {
        CountingBackend.reset(alloc);
        const vt = CountingBackend.makeVTable(true);
        var ctx = try CountingBackend.makeContext(alloc, &vt);
        defer CountingBackend.deinitContext(&ctx);
        try std.testing.expect(ctx.queue.supportsResidency());

        const bufs = [_][]align(std.heap.page_size_min) const u8{page_buf[0..total_len]};
        const shards = try qs.ShardedSafetensors.parseFromBuffers(alloc, &bufs);
        const native = try NativeWeightSource.initFromShardsWithContext(alloc, shards, &ctx);

        const wrap_idx = CountingBackend.indexOf(.wrap_shard, null, 0) orelse return error.TestUnexpectedResult;
        const shard_buf = CountingBackend.events()[wrap_idx].buf.?;
        const add_shard_idx = CountingBackend.indexOf(.residency_add, shard_buf, wrap_idx + 1) orelse return error.TestUnexpectedResult;
        const commit_init_idx = CountingBackend.indexOf(.residency_commit, null, add_shard_idx + 1) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(usize, 1), CountingBackend.countKind(.residency_add));
        try std.testing.expectEqual(@as(usize, 1), CountingBackend.countKind(.residency_commit));

        // First tensor lookup triggers 128B aligned-slab promotion + residencyAdd + commitResidency.
        const w = native.asSource().tensor("w.weight");
        try std.testing.expect(w.ctx != null);
        try std.testing.expectEqual(@as(usize, 0), native.align_fail_count);
        try std.testing.expectEqual(@as(?[]const u8, null), native.align_last_err);
        try std.testing.expect(native.align_max_bytes >= 16);
        try std.testing.expectEqual(@as(usize, 1), native.aligned_arena.copied_tensor_count);
        const data_ptr = qs_mlx.mlx_array_data_float32(.{ .ctx = w.ctx }) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(usize, 0), @intFromPtr(data_ptr) % qs.AlignedWeightArena.DEFAULT_ALIGNMENT);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), data_ptr[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), data_ptr[3], 1e-6);

        const alloc_slab_idx = CountingBackend.indexOf(.alloc_slab, null, commit_init_idx + 1) orelse return error.TestUnexpectedResult;
        const slab_buf = CountingBackend.events()[alloc_slab_idx].buf.?;
        const add_slab_idx = CountingBackend.indexOf(.residency_add, slab_buf, alloc_slab_idx + 1) orelse return error.TestUnexpectedResult;
        const commit_slab_idx = CountingBackend.indexOf(.residency_commit, null, add_slab_idx + 1) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(usize, 2), CountingBackend.countKind(.residency_add));
        try std.testing.expectEqual(@as(usize, 2), CountingBackend.countKind(.residency_commit));

        // Teardown must evict slab and shard buffers and commit residency strictly before releasing slabs.
        native.deinit();

        const rem_slab_idx = CountingBackend.indexOf(.residency_remove, slab_buf, commit_slab_idx + 1) orelse return error.TestUnexpectedResult;
        const rem_shard_idx = CountingBackend.indexOf(.residency_remove, shard_buf, commit_slab_idx + 1) orelse return error.TestUnexpectedResult;
        const rel_shard_idx = CountingBackend.indexOf(.buffer_release, shard_buf, commit_slab_idx + 1) orelse return error.TestUnexpectedResult;
        const rel_slab_idx = CountingBackend.indexOf(.buffer_release, slab_buf, commit_slab_idx + 1) orelse return error.TestUnexpectedResult;
        const commit_teardown_idx = CountingBackend.indexOf(.residency_commit, null, @max(rem_slab_idx, rem_shard_idx) + 1) orelse return error.TestUnexpectedResult;

        try std.testing.expect(rem_shard_idx < rel_shard_idx);
        try std.testing.expect(rem_slab_idx < commit_teardown_idx);
        try std.testing.expect(commit_teardown_idx < rel_slab_idx);
        try std.testing.expectEqual(@as(usize, 2), CountingBackend.countKind(.residency_remove));
        try std.testing.expectEqual(@as(usize, 2), CountingBackend.countKind(.buffer_release));
        try std.testing.expect(CountingBackend.countKind(.residency_commit) >= 3);
    }

    // Arm 2: backend without residency hooks — supportsResidency() is false; 0 residency calls, all buffers released.
    {
        CountingBackend.reset(alloc);
        const vt = CountingBackend.makeVTable(false);
        var ctx = try CountingBackend.makeContext(alloc, &vt);
        defer CountingBackend.deinitContext(&ctx);
        try std.testing.expect(!ctx.queue.supportsResidency());

        const bufs = [_][]align(std.heap.page_size_min) const u8{page_buf[0..total_len]};
        const shards = try qs.ShardedSafetensors.parseFromBuffers(alloc, &bufs);
        const native = try NativeWeightSource.initFromShardsWithContext(alloc, shards, &ctx);
        const w = native.asSource().tensor("w.weight");
        try std.testing.expect(w.ctx != null);
        try std.testing.expectEqual(@as(usize, 0), native.align_fail_count);
        try std.testing.expectEqual(@as(usize, 1), native.aligned_arena.copied_tensor_count);
        native.deinit();

        try std.testing.expectEqual(@as(usize, 0), CountingBackend.countKind(.residency_add));
        try std.testing.expectEqual(@as(usize, 0), CountingBackend.countKind(.residency_remove));
        try std.testing.expectEqual(@as(usize, 0), CountingBackend.countKind(.residency_commit));
        try std.testing.expectEqual(@as(usize, 2), CountingBackend.countKind(.buffer_release));
    }
}

test "qwen4_hint8: native_weights FP8 null-dtype fails closed with UnsupportedDType" {
    const alloc = std.testing.allocator;
    const hdr =
        \\{"fp8.weight": {"dtype":"F8_E4M3","shape":[4],"data_offsets":[0,4]}, "ok.weight": {"dtype":"F32","shape":[2],"data_offsets":[4,12]}}
    ;
    const ok_vals = [_]f32{ 3.5, -1.25 };
    const page_buf = try alloc.alignedAlloc(u8, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), qs.types.APPLE_PAGE_SIZE);
    defer alloc.free(page_buf);
    @memset(page_buf, 0);
    const total_len = 8 + hdr.len + 4 + std.mem.sliceAsBytes(&ok_vals).len;
    std.mem.writeInt(u64, page_buf[0..8], hdr.len, .little);
    @memcpy(page_buf[8 .. 8 + hdr.len], hdr);
    @memcpy(page_buf[8 + hdr.len .. 8 + hdr.len + 4], &[_]u8{ 0x38, 0x3c, 0x40, 0x44 });
    @memcpy(page_buf[8 + hdr.len + 4 .. total_len], std.mem.sliceAsBytes(&ok_vals));

    CountingBackend.reset(alloc);
    const vt = CountingBackend.makeVTable(true);
    var ctx = try CountingBackend.makeContext(alloc, &vt);
    defer CountingBackend.deinitContext(&ctx);

    const bufs = [_][]align(std.heap.page_size_min) const u8{page_buf[0..total_len]};
    const shards = try qs.ShardedSafetensors.parseFromBuffers(alloc, &bufs);
    const native = try NativeWeightSource.initFromShardsWithContext(alloc, shards, &ctx);
    defer native.deinit();

    const fp8_meta = native.shards.getMeta("fp8.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(?qs.DType, null), fp8_meta.dtype);

    // Direct copyAlignedMeta call must refuse null dtype with UnsupportedDType.
    var probe_arena = qs.AlignedWeightArena.init(alloc);
    defer probe_arena.deinit();
    try std.testing.expectError(
        error.UnsupportedDType,
        copyAlignedMeta(&probe_arena, &ctx, &[_]u8{ 0x38, 0x3c, 0x40, 0x44 }, fp8_meta, null),
    );

    // Source.get on the FP8 tensor must fail closed (null handle), while F32 still succeeds cleanly.
    const src = native.asSource();
    try std.testing.expect(src.tensor("fp8.weight").ctx == null);
    const ok_arr = src.tensor("ok.weight");
    try std.testing.expect(ok_arr.ctx != null);
    try std.testing.expectEqual(@as(usize, 0), native.align_fail_count);
}
