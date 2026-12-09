//! Per-slot incremental state the plugin owns (`Caps.owns_decode_state`).
//!
//! HCA layers keep the sliding-window keys (window - 1 + L while a prompt chunk runs, window on decode), the
//! compressor's pooled entries and its unfinished window. DSA layers keep the MLA latent and rope keys.
//! Buffers grow by doubling; rows are written with `mlx_slice_update`. A forward appends through these and reads
//! the views it needs; the plugin evaluates every state array at the end of the step so no lazy chain piles up.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const A = c.mlx_array;
const gpa = std.heap.c_allocator;

pub const empty: A = .{ .ctx = null };

/// Keeps `updated` as `dst`: one more reference, the old one released (the graph holds its own until eval).
pub fn put(dst: *A, updated: A) void {
    if (updated.ctx == null) {
        if (dst.ctx != null) _ = c.mlx_array_free(dst.*);
        dst.* = empty;
        return;
    }
    var r = c.mlx_array_new();
    _ = c.mlx_array_set(&r, updated);
    if (dst.ctx != null) _ = c.mlx_array_free(dst.*);
    dst.* = r;
}

fn release(a: *A) void {
    if (a.ctx != null) _ = c.mlx_array_free(a.*);
    a.* = empty;
}

/// A retained reference (the source stays valid).
fn retainCopy(a: A) A {
    if (a.ctx == null) return empty;
    var r = c.mlx_array_new();
    _ = c.mlx_array_set(&r, a);
    return r;
}

/// `buf` grown from `old` to `new` rows of `dim` columns, zeros appended.
fn grown(g: *ops.Graph, buf: A, old: u32, new: u32, dim: c_int, dtype: c.mlx_dtype) !A {
    const pad = try g.op(c.mlx_zeros, .{ &[_]c_int{ @intCast(new - old), dim }, 2, dtype });
    if (old == 0) return pad;
    return g.concatenateAxis(&.{ buf, pad }, 0);
}

pub const HcaState = struct {
    /// [key_n, head_dim] roped local keys, in temporal order.
    keys: A = empty,
    key_n: u32 = 0,
    /// [pooled_cap, head_dim] roped pooled entries.
    pooled: A = empty,
    pooled_cap: u32 = 0,
    pooled_n: u32 = 0,
    /// [part_n, head_dim] raw kv/gate of the unfinished window.
    part_kv: A = empty,
    part_gate: A = empty,
    part_n: u32 = 0,

    pub fn clear(self: *HcaState) void {
        release(&self.keys);
        release(&self.pooled);
        release(&self.part_kv);
        release(&self.part_gate);
        self.* = .{};
    }

    /// Appends this chunk's roped local keys `[1, L, d]`; returns the window `[1, 1, n, d]` the queries read,
    /// holding every key a query of the chunk can attend: `window - 1 + L` at most (the reference's trim).
    pub fn pushKeys(self: *HcaState, g: *ops.Graph, new: A, window: u32, l: c_int, d: c_int) !A {
        const flat = try g.reshape(new, &.{ l, d });
        var all = if (self.key_n == 0) flat else try g.concatenateAxis(&.{ self.keys, flat }, 0);
        var n: c_int = @intCast(self.key_n + @as(u32, @intCast(l)));
        const max_keep: c_int = @as(c_int, @intCast(window)) - 1 + l;
        if (n > max_keep) {
            all = try g.slice(all, &.{ n - max_keep, 0 }, &.{ n, d }, &.{ 1, 1 });
            n = max_keep;
        }
        put(&self.keys, all);
        self.key_n = @intCast(n);
        return g.reshape(all, &.{ 1, 1, n, d });
    }

    /// Appends pooled rows `[n, d]`; returns the full view `[1, 1, pooled_n, d]` (null before the first entry).
    pub fn appendPooled(self: *HcaState, g: *ops.Graph, rows: A, n_rows: u32, d: c_int) !?A {
        const need = self.pooled_n + n_rows;
        var base = self.pooled;
        if (need > self.pooled_cap) {
            var ncap: u32 = if (self.pooled_cap == 0) 256 else self.pooled_cap;
            while (ncap < need) ncap *= 2;
            base = try grown(g, base, self.pooled_cap, ncap, d, c.mlx_array_dtype(rows));
            self.pooled_cap = ncap;
        }
        const at: c_int = @intCast(self.pooled_n);
        const end: c_int = @intCast(need);
        const start = [_]c_int{ at, 0 };
        const stop = [_]c_int{ end, d };
        const strides = [_]c_int{ 1, 1 };
        const updated = try g.op(c.mlx_slice_update, .{
            base, rows, &start, 2, &stop, 2, &strides, 2,
        });
        put(&self.pooled, updated);
        self.pooled_n = need;
        return self.pooledView(g, d);
    }

    pub fn pooledView(self: *HcaState, g: *ops.Graph, d: c_int) !?A {
        if (self.pooled_n == 0) return null;
        const rows = try g.slice(self.pooled, &.{ 0, 0 }, &.{ @intCast(self.pooled_n), d }, &.{ 1, 1 });
        return try g.reshape(rows, &.{ 1, 1, @intCast(self.pooled_n), d });
    }

    /// Retains this state's handles into `d` (immutable arrays, so the copy is cheap and exact).
    pub fn snap(self: *const HcaState, d: *HcaState) void {
        d.keys = retainCopy(self.keys);
        d.key_n = self.key_n;
        d.pooled = retainCopy(self.pooled);
        d.pooled_cap = self.pooled_cap;
        d.pooled_n = self.pooled_n;
        d.part_kv = retainCopy(self.part_kv);
        d.part_gate = retainCopy(self.part_gate);
        d.part_n = self.part_n;
    }

    /// Takes `s`'s handles back (the snapshot is emptied).
    pub fn restore(self: *HcaState, s: *HcaState) void {
        self.clear();
        self.* = s.*;
        s.* = .{};
    }

    /// Stores the unfinished window `[n, d]` (taken from this step's graph).
    pub fn setPart(self: *HcaState, kv: A, gate: A, n: u32) void {
        put(&self.part_kv, kv);
        put(&self.part_gate, gate);
        self.part_n = n;
    }
};

pub const LatentViews = struct {
    latent: A,
    kpe: A,
    index: A,
    n: c_int,
    /// Cached dense up-projections of the latent ([1, 1, n, heads*dim] flat), empty when not maintained.
    k_up: A = empty,
    v_up: A = empty,
};

pub const DsaState = struct {
    /// [cap, kv_lora] normalized latent keys, [cap, rope] roped k_pe and [cap, index_head_dim] indexer keys.
    latent: A = empty,
    kpe: A = empty,
    index: A = empty,
    cap: u32 = 0,
    n: u32 = 0,
    /// Cached dense up-projections of the latent: [up_cap, heads*qk_nope] keys and
    /// [up_cap, heads*v_head] values, valid for the first `up_n` rows. The dense prompt path
    /// would otherwise re-project every past latent on every chunk (O(S) per chunk).
    k_up: A = empty,
    v_up: A = empty,
    up_cap: u32 = 0,
    up_n: u32 = 0,

    pub fn clear(self: *DsaState) void {
        release(&self.latent);
        release(&self.kpe);
        release(&self.index);
        release(&self.k_up);
        release(&self.v_up);
        self.* = .{};
    }

    pub fn snap(self: *const DsaState, d: *DsaState) void {
        d.latent = retainCopy(self.latent);
        d.kpe = retainCopy(self.kpe);
        d.index = retainCopy(self.index);
        d.cap = self.cap;
        d.n = self.n;
        d.k_up = retainCopy(self.k_up);
        d.v_up = retainCopy(self.v_up);
        d.up_cap = self.up_cap;
        d.up_n = self.up_n;
    }

    pub fn restore(self: *DsaState, s: *DsaState) void {
        self.clear();
        self.* = s.*;
        s.* = .{};
    }

    /// Appends `l` rows and returns the whole cache as `[1, 1, n, *]` attention views.
    /// `k_rows`/`v_rows` (flattened up-projections of the new latents, or empty to not maintain
    /// the cache this call) are appended alongside when the cache is current (`up_n == n`).
    pub fn append(self: *DsaState, g: *ops.Graph, latent_rows: A, kpe_rows: A, index_rows: A, k_rows: A, v_rows: A, l: c_int, kd: c_int, rd: c_int, id: c_int) !LatentViews {
        const need = self.n + @as(u32, @intCast(l));
        var base_l = self.latent;
        var base_r = self.kpe;
        var base_i = self.index;
        if (need > self.cap) {
            var ncap: u32 = if (self.cap == 0) 1024 else self.cap;
            while (ncap < need) ncap *= 2;
            base_l = try grown(g, base_l, self.cap, ncap, kd, c.mlx_array_dtype(latent_rows));
            base_r = try grown(g, base_r, self.cap, ncap, rd, c.mlx_array_dtype(kpe_rows));
            base_i = try grown(g, base_i, self.cap, ncap, id, c.mlx_array_dtype(index_rows));
            self.cap = ncap;
        }
        const at: c_int = @intCast(self.n);
        const end: c_int = @intCast(need);
        const start = [_]c_int{ at, 0 };
        const stop_l = [_]c_int{ end, kd };
        const stop_r = [_]c_int{ end, rd };
        const stop_i = [_]c_int{ end, id };
        const strides = [_]c_int{ 1, 1 };
        const lat = try g.op(c.mlx_slice_update, .{ base_l, latent_rows, &start, 2, &stop_l, 2, &strides, 2 });
        const kpe = try g.op(c.mlx_slice_update, .{ base_r, kpe_rows, &start, 2, &stop_r, 2, &strides, 2 });
        const idx = try g.op(c.mlx_slice_update, .{ base_i, index_rows, &start, 2, &stop_i, 2, &strides, 2 });
        put(&self.latent, lat);
        put(&self.kpe, kpe);
        put(&self.index, idx);
        // The up-projection cache: maintained only while every row is present, invalidated whole
        // by any append that does not carry its rows (the caller falls back to recomputing).
        const maintain_up = k_rows.ctx != null and self.up_n == self.n;
        if (maintain_up) {
            const kw: c_int = ops.shape(k_rows)[1];
            const vw: c_int = ops.shape(v_rows)[1];
            var base_k = self.k_up;
            var base_v = self.v_up;
            if (need > self.up_cap) {
                var ncap: u32 = if (self.up_cap == 0) 1024 else self.up_cap;
                while (ncap < need) ncap *= 2;
                base_k = try grown(g, base_k, self.up_cap, ncap, kw, c.mlx_array_dtype(k_rows));
                base_v = try grown(g, base_v, self.up_cap, ncap, vw, c.mlx_array_dtype(v_rows));
                self.up_cap = ncap;
            }
            const stop_k = [_]c_int{ end, kw };
            const stop_v = [_]c_int{ end, vw };
            const kup = try g.op(c.mlx_slice_update, .{ base_k, k_rows, &start, 2, &stop_k, 2, &strides, 2 });
            const vup = try g.op(c.mlx_slice_update, .{ base_v, v_rows, &start, 2, &stop_v, 2, &strides, 2 });
            put(&self.k_up, kup);
            put(&self.v_up, vup);
            self.up_n = need;
        } else if (self.up_n > 0) {
            release(&self.k_up);
            release(&self.v_up);
            self.up_cap = 0;
            self.up_n = 0;
        }
        self.n = need;
        var views: LatentViews = .{
            .latent = try g.reshape(try g.slice(self.latent, &.{ 0, 0 }, &.{ end, kd }, &.{ 1, 1 }), &.{ 1, 1, end, kd }),
            .kpe = try g.reshape(try g.slice(self.kpe, &.{ 0, 0 }, &.{ end, rd }, &.{ 1, 1 }), &.{ 1, 1, end, rd }),
            .index = try g.reshape(try g.slice(self.index, &.{ 0, 0 }, &.{ end, id }, &.{ 1, 1 }), &.{ 1, 1, end, id }),
            .n = end,
        };
        if (maintain_up) {
            const kw: c_int = ops.shape(k_rows)[1];
            const vw: c_int = ops.shape(v_rows)[1];
            views.k_up = try g.reshape(try g.slice(self.k_up, &.{ 0, 0 }, &.{ end, kw }, &.{ 1, 1 }), &.{ 1, 1, end, kw });
            views.v_up = try g.reshape(try g.slice(self.v_up, &.{ 0, 0 }, &.{ end, vw }, &.{ 1, 1 }), &.{ 1, 1, end, vw });
        }
        return views;
    }
};

pub const LayerState = struct {
    hca: HcaState = .{},
    dsa: DsaState = .{},
};

pub const State = struct {
    layers: []LayerState,
    /// Absolute position of the next token this state expects.
    pos: u32 = 0,
    valid: bool = false,

    pub fn init(n: u32) !State {
        const layers = try gpa.alloc(LayerState, n);
        for (layers) |*l| l.* = .{};
        return .{ .layers = layers };
    }

    pub fn deinit(self: *State) void {
        self.clear();
        gpa.free(self.layers);
    }

    pub fn clear(self: *State) void {
        for (self.layers) |*l| {
            l.hca.clear();
            l.dsa.clear();
        }
        self.pos = 0;
        self.valid = false;
    }

    /// Retains the whole state into `d` (same layer count), for a speculative round's rollback.
    pub fn snap(self: *const State, d: *State) void {
        for (self.layers, d.layers) |*l, *dl| {
            l.hca.snap(&dl.hca);
            l.dsa.snap(&dl.dsa);
        }
        d.pos = self.pos;
        d.valid = self.valid;
    }

    /// Puts the snapshot back and empties it.
    pub fn restore(self: *State, s: *State) void {
        for (self.layers, s.layers) |*l, *sl| {
            l.hca.restore(&sl.hca);
            l.dsa.restore(&sl.dsa);
        }
        self.pos = s.pos;
        self.valid = s.valid;
        s.pos = 0;
        s.valid = false;
    }

    /// Appends every live state array to `list` (a batched step evals several slots at once).
    pub fn collectArrays(self: *State, list: *std.ArrayList(A)) void {
        for (self.layers) |*l| {
            inline for (.{
                &l.hca.keys, &l.hca.pooled, &l.hca.part_kv, &l.hca.part_gate,
                &l.dsa.latent, &l.dsa.kpe, &l.dsa.index, &l.dsa.k_up, &l.dsa.v_up,
            }) |a| {
                if (a.ctx != null) list.append(gpa, @as(A, a.*)) catch return;
            }
        }
    }

    /// Evaluates every live state array (and the `extra` arrays) in one call, so the next step's graph starts
    /// from materialized buffers instead of a lazy chain of the whole conversation.
    pub fn evalAll(self: *State, extra: []const A) void {
        var list: std.ArrayList(A) = .empty;
        defer list.deinit(gpa);
        self.collectArrays(&list);
        for (extra) |e| list.append(gpa, e) catch return;
        if (list.items.len == 0) return;
        const vec = c.mlx_vector_array_new_data(list.items.ptr, list.items.len);
        _ = c.mlx_eval(vec);
        _ = c.mlx_vector_array_free(vec);
    }
};
