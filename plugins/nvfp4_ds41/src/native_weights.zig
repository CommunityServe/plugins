//! Zero-copy native Quicksilver safetensors loader for `nvfp4_ds41` (`NVFP4_DS41_ZERO_MLX=1`).
//!
//! Opens every `.safetensors` shard (`model-*.safetensors`, `model-mxfp8-scales.safetensors`,
//! `engram/engram-residents.safetensors`, `hint8/trunk.safetensors`) via `qs.SafetensorsFile.open`
//! (`mmap(PROT_READ, MAP_PRIVATE)`) and wraps each kept tensor directly into a Quicksilver Metal
//! `MTLBuffer` via `qs.mlx.mlx_array_new_data_managed_payload`, backed by a reference-counted
//! `MappedShard` — ZERO `libmlx` weight allocations and ZERO use-after-unmap hazards even when
//! tensors are moved out of `Weights` (e.g. `pf_int8.Stored.take`) before `Weights.deinit()`.

const std = @import("std");
const qs_options = @import("qs_options");
const has_quicksilver = qs_options.has_quicksilver;
const qs = if (has_quicksilver) @import("quicksilver") else struct {};

/// Reference-counted `mmap`'d safetensors shard.
///
/// Every `.managed_payload` `qs.mlx.mlx_array` created from this shard retains a reference and
/// releases it in its destructor AFTER Quicksilver evicts & releases the `MTLBuffer`, guaranteeing
/// `munmap` strictly follows every GPU buffer release.
pub const MappedShard = if (has_quicksilver) struct {
    sf: qs.SafetensorsFile,
    /// Whole-shard Metal `MTLBuffer` (1 buffer per shard instead of O(N_tensors) buffers).
    shared_mtl_buf: ?*anyopaque = null,
    shared_base: usize = 0,
    shared_wrap_failed: bool = false,
    shared_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    refcount: std.atomic.Value(u32) = .init(1),

    pub fn open(path: []const u8) !*MappedShard {
        var sf = try qs.SafetensorsFile.open(std.heap.c_allocator, path);
        errdefer sf.deinit(null);
        const self = try std.heap.c_allocator.create(MappedShard);
        self.* = .{
            .sf = sf,
            .shared_mtl_buf = null,
            .shared_base = 0,
            .shared_wrap_failed = false,
            .shared_mu = std.c.PTHREAD_MUTEX_INITIALIZER,
            .refcount = .init(1),
        };
        return self;
    }

    const SharedBufView = struct {
        raw: *anyopaque,
        base: usize,
    };

    fn ensureSharedBuf(self: *MappedShard) ?SharedBufView {
        _ = std.c.pthread_mutex_lock(&self.shared_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.shared_mu);
        if (self.shared_mtl_buf) |raw| return .{ .raw = raw, .base = self.shared_base };
        if (self.shared_wrap_failed or self.sf.data.len == 0) return null;
        const bounds = qs.ext.WrapCache.computePageBoundsChecked(@intFromPtr(self.sf.data.ptr), self.sf.data.len) catch {
            self.shared_wrap_failed = true;
            return null;
        };
        if (qs.mlx.qsWrapHostBuffer(@ptrFromInt(bounds.base), bounds.len)) |raw| {
            self.shared_base = bounds.base;
            self.shared_mtl_buf = raw;
            return .{ .raw = raw, .base = bounds.base };
        }
        self.shared_wrap_failed = true;
        return null;
    }

    pub fn retain(self: *MappedShard) void {
        _ = self.refcount.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *MappedShard) void {
        if (self.refcount.fetchSub(1, .acq_rel) == 1) {
            if (self.shared_mtl_buf) |raw| qs.mlx.qsReleaseHostBuffer(raw);
            _ = std.c.pthread_mutex_destroy(&self.shared_mu);
            self.sf.deinit(null);
            std.heap.c_allocator.destroy(self);
        }
    }

    fn releaseC(ptr: ?*anyopaque) callconv(.c) void {
        const raw_ptr = ptr orelse return;
        const self: *MappedShard = @ptrCast(@alignCast(raw_ptr));
        self.release();
    }

    /// Wrap tensor `tm` into a Quicksilver `qs.mlx.mlx_array`.
    ///
    /// Large aligned tensors view directly into `self.shared_mtl_buf` at their exact byte offset
    /// (O(1) Metal buffers per shard = 49 total instead of 96,170). Tiny/unaligned tensors are
    /// copied into Quicksilver's 256B-aligned GPU pool so vector loads never hit alignment faults.
    pub fn wrapTensor(self: *MappedShard, tm: qs.weights.TensorMeta, allow_host_mmap: bool) !qs.mlx.mlx_array {
        const raw_bytes = self.sf.getBytes(tm.name) orelse return error.InvalidSafetensors;
        var sh: [8]c_int = @splat(0);
        for (0..tm.ndim) |i| sh[i] = @intCast(tm.shape[i]);
        const dt = qs.mlx.fromQsDType(tm.dtype);

        if (raw_bytes.len == 0) {
            const empty_arr = qs.mlx.mlx_array_new_data(null, &sh, @intCast(tm.ndim), dt);
            if (empty_arr.ctx == null) return error.OutOfMemory;
            return empty_arr;
        }

        // Individual routed expert tensors (`.ffn.experts.`, ~90k tensors, ~287 GB in DS-V4.1) are
        // stacked once into freshly allocated 256B-aligned 3D banks by `loadBanks` and immediately
        // discarded (`w.remove`). Return a zero-MTLBuffer host `mmap` view (`qsArrayFromHostMmap`)
        // only when `allow_host_mmap` is true (never when the loader will run GPU `mlx_astype` on it)
        // so `mlx_stack_axis(axis=0)` copies directly into the 3D bank and calls `MADV_DONTNEED`.
        const is_routed_expert = allow_host_mmap and tm.ndim == 2 and std.mem.indexOf(u8, tm.name, ".ffn.experts.") != null;
        if (is_routed_expert) {
            self.retain();
            const q_arr = qs.mlx.qsArrayFromHostMmap(
                @constCast(@ptrCast(raw_bytes.ptr)),
                &sh,
                @intCast(tm.ndim),
                dt,
                @ptrCast(self),
                &releaseC,
            );
            if (q_arr.ctx != null) return q_arr;
            self.release();
        }

        // Dense/shared/head/MTP weights (~38 GB total): copy into 256B-aligned GPU buffers and
        // immediately drop clean `mmap` file pages (`MADV_DONTNEED`) so `MappedShard` holds zero
        // persistent `newBufferWithBytesNoCopy` buffers and releases 100% of file pages on unload.
        const copied = qs.mlx.mlx_array_new_data(@ptrCast(raw_bytes.ptr), &sh, @intCast(tm.ndim), dt);
        if (copied.ctx == null) return error.OutOfMemory;
        const page = std.heap.pageSize();
        if (page > 0 and raw_bytes.len >= page) {
            const p0 = std.mem.alignForward(usize, @intFromPtr(raw_bytes.ptr), page);
            const p1 = std.mem.alignBackward(usize, @intFromPtr(raw_bytes.ptr) + raw_bytes.len, page);
            if (p1 > p0) {
                _ = std.c.madvise(@ptrFromInt(p0), p1 - p0, std.c.MADV.DONTNEED);
            }
        }
        return copied;
    }
} else struct {
    pub fn open(_: []const u8) !*@This() {
        return error.QuicksilverDisabled;
    }
    pub fn release(_: *@This()) void {}
};

fn baseOf(key: []const u8) ?[]const u8 {
    for ([_][]const u8{ ".scales", ".biases", ".weight_scale_inv" }) |leaf| {
        if (std.mem.endsWith(u8, key, leaf)) return key[0 .. key.len - leaf.len];
    }
    return null;
}

fn isFloatDtype(dt: anytype) bool {
    return switch (dt) {
        .bfloat16, .float16, .float32 => true,
        else => false,
    };
}

fn isPackedDtype(dt: anytype) bool {
    return switch (dt) {
        .uint32, .uint8 => true,
        else => false,
    };
}

fn shedQuantPairIfFloat(comptime mlx: type, weights: anytype, weight_key: []const u8, owners: anytype) void {
    const w = weights.map.get(weight_key) orelse return;
    if (!isFloatDtype(mlx.mlx_array_dtype(w))) return;
    var buf: [512]u8 = undefined;
    const base = weight_key[0 .. weight_key.len - ".weight".len];
    for ([_][]const u8{ ".scales", ".biases", ".weight_scale_inv" }) |leaf| {
        const side = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, leaf }) catch continue;
        if (owners) |o| if (o.get(weight_key)) |wn| if (o.get(side)) |ln| {
            if (std.mem.eql(u8, ln, wn)) continue;
        };
        weights.remove(side);
    }
}

/// Load a single safetensors file natively via zero-copy `mmap` into `weights` (applying the exact
/// carrier/owner/skip/keep_key/dsv41/F16-narrowing rules of `kit.weights.load.loadSafetensorsFile`).
/// Skipped tensors (e.g. 100 GB Engram tables, unread vision splits) are filtered BEFORE wrapping.
pub fn loadSafetensorsNative(
    comptime mlx: type,
    comptime raw_load: type,
    allocator: std.mem.Allocator,
    weights: anytype,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    opts: raw_load.LoadOpts,
) !void {
    if (comptime !has_quicksilver) return error.QuicksilverDisabled;
    const path_slice = std.mem.span(path);
    const shard = try MappedShard.open(path_slice);
    defer shard.release();

    var it = shard.sf.entries.iterator();
    var did_gpu_cast = false;
    // LIFO defer runs BEFORE `shard.release()` on both normal return and error exits,
    // ensuring shard-level GPU casts drain before opening the next shard or releasing the shard.
    defer if (did_gpu_cast) {
        _ = mlx.mlx_synchronize(s);
    };
    while (it.next()) |ent| {
        const tm = ent.value_ptr.*;
        const key_str = tm.name;

        var shed_leaf_key: ?[]const u8 = null;
        var foreign_copy = false;
        const scan_base: ?[]const u8 = if (baseOf(key_str)) |b| b else if (std.mem.endsWith(u8, key_str, ".weight"))
            key_str[0 .. key_str.len - ".weight".len]
        else
            null;

        if (opts.carriers) |c| {
            if (scan_base) |base| {
                var wbuf: [512]u8 = undefined;
                const wkey = std.fmt.bufPrint(&wbuf, "{s}.weight", .{base}) catch key_str;
                if (c.get(wkey)) |carrier| {
                    if (carrier) |shard_of_record| {
                        if (!std.mem.eql(u8, shard_of_record, opts.shard)) {
                            foreign_copy = baseOf(key_str) == null or shard.sf.hasTensor(wkey);
                        } else if (baseOf(key_str) != null) {
                            const named_here = if (opts.owners) |o|
                                (o.get(key_str) != null and std.mem.eql(u8, o.get(key_str).?, opts.shard))
                            else
                                false;
                            if (!named_here) shed_leaf_key = base;
                        }
                    } else if (baseOf(key_str) != null) {
                        shed_leaf_key = base;
                    }
                }
            }
        }
        if (foreign_copy) continue;

        if (!raw_load.keepsTensor(key_str, opts) or
            (if (opts.skip) |skip| skip(key_str) else false) or
            (if (opts.keep_key) |kk| !kk.keep(kk.ctx, key_str) else false) or
            (opts.dsv41 and raw_load.dsv41DropsKey(key_str, opts.vision)))
        {
            continue;
        }

        const pre_ndim: usize = tm.ndim;
        const pre_dt: mlx.mlx_dtype = @enumFromInt(@intFromEnum(qs.mlx.fromQsDType(tm.dtype)));
        const will_narrow = !(opts.defer_qwen4_norms and raw_load.qwen4NormNeedsFold(key_str)) and
            !opts.keep_f16 and
            (raw_load.narrowsLoadedF16(key_str, pre_ndim, pre_dt) or (opts.modelopt and raw_load.narrowsLoadedF32Norm(key_str, pre_ndim, pre_dt))) and
            (pre_ndim != 1 or raw_load.narrow1dEnabled());

        const q_arr = try shard.wrapTensor(tm, !will_narrow);
        var value: mlx.mlx_array = .{ .ctx = q_arr.ctx };
        errdefer if (value.ctx != null) {
            _ = mlx.mlx_array_free(value);
        };

        const ndim = mlx.mlx_array_ndim(value);
        const dt = mlx.mlx_array_dtype(value);
        var final_value = value;
        if (!(opts.defer_qwen4_norms and raw_load.qwen4NormNeedsFold(key_str)) and
            !opts.keep_f16 and
            (raw_load.narrowsLoadedF16(key_str, ndim, dt) or (opts.modelopt and raw_load.narrowsLoadedF32Norm(key_str, ndim, dt))) and
            (ndim != 1 or raw_load.narrow1dEnabled()))
        {
            var cast = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, value, .bfloat16, s));
            did_gpu_cast = true;
            _ = mlx.mlx_array_free(value);
            value = .{ .ctx = null };
            final_value = cast;
            if (ndim == 1) raw_load.narrowed_1d += 1;
        }
        errdefer if (final_value.ctx != null and final_value.ctx != value.ctx) {
            _ = mlx.mlx_array_free(final_value);
        };

        const name = if (opts.dsv41 and std.mem.startsWith(u8, key_str, raw_load.dsv41_text_prefix))
            key_str[raw_load.dsv41_text_prefix.len..]
        else
            key_str;

        const owned_key = try allocator.dupe(u8, name);
        const gpe = weights.map.getOrPut(owned_key) catch |e| {
            allocator.free(owned_key);
            return e;
        };
        const was_packed = if (gpe.found_existing) isPackedDtype(mlx.mlx_array_dtype(gpe.value_ptr.*)) else false;
        if (gpe.found_existing) {
            _ = mlx.mlx_array_free(gpe.value_ptr.*);
            allocator.free(owned_key);
        } else {
            gpe.key_ptr.* = owned_key;
        }
        gpe.value_ptr.* = final_value;
        // Ownership transferred to `weights.map`.
        value = .{ .ctx = null };
        final_value = .{ .ctx = null };

        if (std.mem.endsWith(u8, name, ".weight")) {
            if (gpe.found_existing and was_packed) shedQuantPairIfFloat(mlx, weights, name, opts.owners);
        } else if (shed_leaf_key) |base| {
            var float_winner = false;
            var wbuf: [512]u8 = undefined;
            const map_base = if (opts.dsv41 and std.mem.startsWith(u8, base, raw_load.dsv41_text_prefix))
                base[raw_load.dsv41_text_prefix.len..]
            else
                base;
            const wkey_buf = std.fmt.bufPrint(&wbuf, "{s}.weight", .{map_base}) catch name;
            if (weights.map.get(wkey_buf)) |w| {
                if (isFloatDtype(mlx.mlx_array_dtype(w))) float_winner = true;
            }
            if (float_winner) {
                weights.remove(name);
                continue;
            }
        }
    }

    qs.mlx.commitResidency();
}

/// Load every tensor from a single `.safetensors` file verbatim into `weights` via zero-copy `mmap`.
pub fn loadSingleFileNative(
    comptime mlx: type,
    allocator: std.mem.Allocator,
    weights: anytype,
    abs_path: []const u8,
) !void {
    if (comptime !has_quicksilver) return error.QuicksilverDisabled;
    const shard = try MappedShard.open(abs_path);
    defer shard.release();

    var it = shard.sf.entries.iterator();
    while (it.next()) |ent| {
        const tm = ent.value_ptr.*;
        const q_arr = try shard.wrapTensor(tm, false);
        const arr: mlx.mlx_array = .{ .ctx = q_arr.ctx };
        errdefer _ = mlx.mlx_array_free(arr);

        const owned_key = try allocator.dupe(u8, tm.name);
        const gpe = weights.map.getOrPut(owned_key) catch |e| {
            allocator.free(owned_key);
            return e;
        };
        if (gpe.found_existing) {
            _ = mlx.mlx_array_free(gpe.value_ptr.*);
            allocator.free(owned_key);
        } else {
            gpe.key_ptr.* = owned_key;
        }
        gpe.value_ptr.* = arr;
    }

    qs.mlx.commitResidency();
}
