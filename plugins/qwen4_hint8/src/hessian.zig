//! Opt-in blockwise Hessian collector (`[K/256, 256, 256]`) for Hadamard-256 GPTQ calibration.
//! Zero-overhead no-op unless `MLX_SERVE_QWEN4_COLLECT_HESSIANS=<dir>` is set.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const tnx = @import("turbonax");
const cmm = @import("common.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;

const alloc = std.heap.c_allocator;
const block_size: usize = 256;
const block_size_c: c_int = 256;
const block_elems: usize = block_size * block_size;

const LayerHessians = struct {
    h_gu: []f64 = &.{}, // [n_blk_gu * 256 * 256]
    n_gu: u64 = 0,
    h_dn_shared: []f64 = &.{}, // [n_blk_dn * 256 * 256]
    n_dn_shared: u64 = 0,
    h_dn_exp: []f32 = &.{}, // [E * n_blk_dn * 256 * 256] when per_expert
    n_dn_exp: []u64 = &.{}, // [E] when per_expert
};

const Collector = struct {
    dir: []u8 = &.{},
    per_expert: bool = false,
    full_k: bool = false,
    flush_after: u64 = 0,
    num_layers: usize = 0,
    num_experts: usize = 0,
    k_gu: usize = 0,
    k_dn: usize = 0,
    n_blk_gu: usize = 0,
    n_blk_dn: usize = 0,
    gu_elems: usize = 0,
    dn_elems: usize = 0,
    chunks_recorded: u64 = 0,
    dirty: bool = false,
    layers: []LayerHessians = &.{},

    fn deinitLocked(self: *Collector) void {
        for (self.layers) |*lh| {
            if (lh.h_gu.len > 0) alloc.free(lh.h_gu);
            if (lh.h_dn_shared.len > 0) alloc.free(lh.h_dn_shared);
            if (lh.h_dn_exp.len > 0) alloc.free(lh.h_dn_exp);
            if (lh.n_dn_exp.len > 0) alloc.free(lh.n_dn_exp);
        }
        if (self.layers.len > 0) alloc.free(self.layers);
        if (self.dir.len > 0) alloc.free(self.dir);
        self.layers = &.{};
        self.dir = &.{};
        self.num_layers = 0;
        self.num_experts = 0;
        self.k_gu = 0;
        self.k_dn = 0;
        self.n_blk_gu = 0;
        self.n_blk_dn = 0;
        self.gu_elems = 0;
        self.dn_elems = 0;
        self.chunks_recorded = 0;
        self.dirty = false;
    }

    fn ensureInitLocked(self: *Collector, dir_str: []const u8, layer_idx: usize, total_layers: usize, e: usize, k: usize, inter: usize) !void {
        const nb_gu = k / block_size;
        const nb_dn = inter / block_size;
        const per_exp = if (std.c.getenv("MLX_SERVE_QWEN4_HESSIAN_PER_EXPERT")) |v| (v[0] != 0 and v[0] != '0') else false;
        const is_full = if (std.c.getenv("MLX_SERVE_QWEN4_HESSIAN_FULL_K")) |fk|
            std.mem.trim(u8, std.mem.span(fk), " \t\r\n").len > 0
        else
            false;
        var flush_after_val: u64 = 0;
        if (std.c.getenv("MLX_SERVE_QWEN4_HESSIAN_FLUSH_AFTER")) |fa| {
            flush_after_val = std.fmt.parseInt(u64, std.mem.trim(u8, std.mem.span(fa), " \t\r\n"), 10) catch 0;
        }

        if (self.layers.len == 0) {
            self.dir = try alloc.dupe(u8, dir_str);
            self.per_expert = per_exp;
            self.full_k = is_full;
            self.flush_after = flush_after_val;
            self.num_experts = e;
            self.k_gu = k;
            self.k_dn = inter;
            self.n_blk_gu = nb_gu;
            self.n_blk_dn = nb_dn;
            self.gu_elems = if (is_full) k * k else nb_gu * block_elems;
            self.dn_elems = if (is_full) inter * inter else nb_dn * block_elems;
            const cap = @max(total_layers, layer_idx + 1);
            self.layers = try alloc.alloc(LayerHessians, cap);
            for (self.layers) |*lh_slot| lh_slot.* = .{};
            self.num_layers = cap;
        }
        if (layer_idx >= self.layers.len) {
            const new_n = @max(self.layers.len, layer_idx + 1);
            const old_len = self.layers.len;
            self.layers = try alloc.realloc(self.layers, new_n);
            for (old_len..new_n) |idx| self.layers[idx] = .{};
            self.num_layers = new_n;
        }
        var lh = &self.layers[layer_idx];
        if (lh.h_gu.len == 0) {
            lh.h_gu = try alloc.alloc(f64, self.gu_elems);
            @memset(lh.h_gu, 0.0);
        }
        if (lh.h_dn_shared.len == 0) {
            lh.h_dn_shared = try alloc.alloc(f64, self.dn_elems);
            @memset(lh.h_dn_shared, 0.0);
        }
        if (self.per_expert and lh.h_dn_exp.len == 0) {
            lh.h_dn_exp = try alloc.alloc(f32, e * self.dn_elems);
            @memset(lh.h_dn_exp, 0.0);
            lh.n_dn_exp = try alloc.alloc(u64, e);
            @memset(lh.n_dn_exp, 0);
        }
    }
};

var g_col_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_col: Collector = .{};

pub fn isActive() bool {
    const p = std.c.getenv("MLX_SERVE_QWEN4_COLLECT_HESSIANS") orelse return false;
    return std.mem.span(p).len > 0;
}

fn evalContigF32(arr: Array, s: Stream) !Array {
    var c_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c_arr);
    try mlx.check(mlx.mlx_contiguous(&c_arr, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c_arr));
    return c_arr;
}

/// Compute either exact `[n_blk, 256, 256]` block Gramians or full `[cols, cols]` Gramian in float32.
fn gramianFromRotF32(x_rot: Array, rows: c_int, cols: c_int, full_k: bool, s: Stream) !Array {
    if (full_k) {
        var xt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xt);
        try mlx.check(mlx.mlx_transpose(&xt, x_rot, s));
        var gram = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gram);
        try mlx.check(mlx.mlx_matmul(&gram, xt, x_rot, s));
        return try evalContigF32(gram, s);
    }
    const n_blk: c_int = @divExact(cols, block_size_c);
    var r3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r3);
    try mlx.check(mlx.mlx_reshape(&r3, x_rot, &[_]c_int{ rows, n_blk, block_size_c }, 3, s));

    var bt = mlx.mlx_array_new(); // [n_blk, rows, 256]
    defer _ = mlx.mlx_array_free(bt);
    try mlx.check(mlx.mlx_transpose_axes(&bt, r3, &[_]c_int{ 1, 0, 2 }, 3, s));

    var btt = mlx.mlx_array_new(); // [n_blk, 256, rows]
    defer _ = mlx.mlx_array_free(btt);
    try mlx.check(mlx.mlx_transpose_axes(&btt, r3, &[_]c_int{ 1, 2, 0 }, 3, s));

    var gram = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gram);
    try mlx.check(mlx.mlx_matmul(&gram, btt, bt, s));
    return try evalContigF32(gram, s);
}

const ExpWorkerCtx = struct {
    a_ptr: [*]const f32,
    cols: usize,
    n_mats: usize,
    mat_dim: usize,
    mat_elems: usize,
    e: usize,
    row_lists: []const []const u32,
    lh: *LayerHessians,
    next_exp: std.atomic.Value(usize),
};

fn expWorkerMain(ctx: *ExpWorkerCtx) void {
    const dim = ctx.mat_dim;
    const total_mat_elems = ctx.n_mats * ctx.mat_elems;
    while (true) {
        const ex = ctx.next_exp.fetchAdd(1, .monotonic);
        if (ex >= ctx.e) break;
        const rows_e = ctx.row_lists[ex];
        if (rows_e.len == 0) continue;
        ctx.lh.n_dn_exp[ex] += rows_e.len;
        const exp_base = ex * total_mat_elems;
        for (0..ctx.n_mats) |b| {
            const dst = ctx.lh.h_dn_exp[exp_base + b * ctx.mat_elems ..][0..ctx.mat_elems];
            const b_off = b * dim;
            for (rows_e) |row_idx| {
                const rv = ctx.a_ptr[@as(usize, row_idx) * ctx.cols + b_off ..][0..dim];
                for (0..dim) |i| {
                    const xi = rv[i];
                    const d_row = dst[i * dim ..];
                    for (i..dim) |j| {
                        d_row[j] += xi * rv[j];
                    }
                }
            }
        }
    }
}

/// Accumulate rotated Hessians (`[K/256, 256, 256]` or `[K, K]` when `MLX_SERVE_QWEN4_HESSIAN_FULL_K=1`)
/// for MoE `gate_up_proj` and `down_proj`. Only records prefill/calibration passes (`m >= 32`).
pub fn recordMoE(
    layer_idx: u32,
    total_layers: u32,
    x_2d: Array, // [M, K]
    act_3d: Array, // [M, topk, inter]
    inds: Array, // [M, topk]
    m: c_int,
    k: c_int,
    inter: c_int,
    topk: c_int,
    e: c_int,
    s: Stream,
) !void {
    const env_p = std.c.getenv("MLX_SERVE_QWEN4_COLLECT_HESSIANS") orelse return;
    const dir_str = std.mem.trim(u8, std.mem.span(env_p), " \t\r\n");
    if (dir_str.len == 0 or m < 32) return;
    const bs_c: c_int = block_size_c;
    if (@rem(k, bs_c) != 0 or @rem(inter, bs_c) != 0) return;

    const full_k = if (std.c.getenv("MLX_SERVE_QWEN4_HESSIAN_FULL_K")) |fk|
        std.mem.trim(u8, std.mem.span(fk), " \t\r\n").len > 0
    else
        false;
    const gu_elems: usize = if (full_k) @intCast(@as(usize, @intCast(k)) * @as(usize, @intCast(k))) else @as(usize, @intCast(@divExact(k, bs_c))) * block_elems;
    const dn_elems: usize = if (full_k) @intCast(@as(usize, @intCast(inter)) * @as(usize, @intCast(inter))) else @as(usize, @intCast(@divExact(inter, bs_c))) * block_elems;
    const total_pairs: c_int = m * topk;

    // 1. Rotate & compute GPU Gramians outside mutex so GPU work proceeds freely.
    const gu_rot = try tnx.hint8_gemv.rotateHint8(x_2d, bs_c, .float32, s);
    defer _ = mlx.mlx_array_free(gu_rot);
    const gu_gram = try gramianFromRotF32(gu_rot, m, k, full_k, s);
    defer _ = mlx.mlx_array_free(gu_gram);
    const gu_ptr = mlx.mlx_array_data_float32(gu_gram) orelse return error.HessianUnreadable;

    var act_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_2d);
    try mlx.check(mlx.mlx_reshape(&act_2d, act_3d, &[_]c_int{ total_pairs, inter }, 2, s));

    const dn_rot = try tnx.hint8_gemv.rotateHint8(act_2d, bs_c, .float32, s);
    defer _ = mlx.mlx_array_free(dn_rot);
    const dn_gram = try gramianFromRotF32(dn_rot, total_pairs, inter, full_k, s);
    defer _ = mlx.mlx_array_free(dn_gram);
    const dn_ptr = mlx.mlx_array_data_float32(dn_gram) orelse return error.HessianUnreadable;

    const per_exp = if (std.c.getenv("MLX_SERVE_QWEN4_HESSIAN_PER_EXPERT")) |v| (v[0] != 0 and v[0] != '0') else false;
    var dn_rot_eval: Array = .{ .ctx = null };
    var inds_eval: Array = .{ .ctx = null };
    defer cmm.freeArr(&dn_rot_eval);
    defer cmm.freeArr(&inds_eval);
    if (per_exp) {
        dn_rot_eval = try evalContigF32(dn_rot, s);
        var flat_i = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_i);
        try mlx.check(mlx.mlx_reshape(&flat_i, inds, &[_]c_int{total_pairs}, 1, s));
        var i32_a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(i32_a);
        try mlx.check(mlx.mlx_astype(&i32_a, flat_i, .int32, s));
        var ci32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ci32);
        try mlx.check(mlx.mlx_contiguous(&ci32, i32_a, false, s));
        try mlx.check(mlx.mlx_array_eval(ci32));
        inds_eval = ci32;
    }

    var should_flush = false;
    _ = std.c.pthread_mutex_lock(&g_col_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_col_mu);

    try g_col.ensureInitLocked(dir_str, layer_idx, @intCast(@max(total_layers, 1)), @intCast(e), @intCast(k), @intCast(inter));
    const lh = &g_col.layers[layer_idx];

    for (0..gu_elems) |i| lh.h_gu[i] += @floatCast(gu_ptr[i]);
    lh.n_gu += @intCast(m);
    for (0..dn_elems) |i| lh.h_dn_shared[i] += @floatCast(dn_ptr[i]);
    lh.n_dn_shared += @intCast(total_pairs);

    if (g_col.per_expert) {
        const eu: usize = @intCast(e);
        const npu: usize = @intCast(total_pairs);
        const a_ptr = mlx.mlx_array_data_float32(dn_rot_eval) orelse return error.HessianUnreadable;
        const i_ptr = mlx.mlx_array_data_int32(inds_eval) orelse return error.HessianUnreadable;

        const counts = try alloc.alloc(usize, eu);
        defer alloc.free(counts);
        @memset(counts, 0);
        for (0..npu) |p_i| {
            const ex = i_ptr[p_i];
            if (ex >= 0 and ex < e) counts[@intCast(ex)] += 1;
        }
        const buf_rows = try alloc.alloc(u32, npu);
        defer alloc.free(buf_rows);
        const lists = try alloc.alloc([]u32, eu);
        defer alloc.free(lists);
        var off: usize = 0;
        for (0..eu) |ex| {
            lists[ex] = buf_rows[off .. off + counts[ex]];
            off += counts[ex];
            counts[ex] = 0;
        }
        for (0..npu) |p_i| {
            const ex = i_ptr[p_i];
            if (ex >= 0 and ex < e) {
                const exu: usize = @intCast(ex);
                lists[exu][counts[exu]] = @intCast(p_i);
                counts[exu] += 1;
            }
        }

        const const_lists: []const []const u32 = @ptrCast(lists);
        const n_mats: usize = if (g_col.full_k) 1 else g_col.n_blk_dn;
        const mat_dim: usize = if (g_col.full_k) @intCast(inter) else block_size;
        var wctx: ExpWorkerCtx = .{
            .a_ptr = a_ptr,
            .cols = @intCast(inter),
            .n_mats = n_mats,
            .mat_dim = mat_dim,
            .mat_elems = mat_dim * mat_dim,
            .e = eu,
            .row_lists = const_lists,
            .lh = lh,
            .next_exp = .init(0),
        };
        const n_threads: usize = 8;
        var threads: [n_threads]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_threads) |ti| {
            threads[ti] = std.Thread.spawn(.{}, expWorkerMain, .{&wctx}) catch break;
            spawned += 1;
        }
        for (0..spawned) |ti| threads[ti].join();
        if (spawned == 0) expWorkerMain(&wctx);
    }

    g_col.dirty = true;
    if (layer_idx + 1 == g_col.num_layers) {
        g_col.chunks_recorded += 1;
        if (g_col.flush_after > 0 and g_col.chunks_recorded == g_col.flush_after) {
            should_flush = true;
        }
    }
    if (should_flush) {
        try flushLocked(&g_col);
    }
}

fn ensureDirExists(dir: []const u8) !void {
    var it = std.mem.splitScalar(u8, dir, '/');
    var prefix: std.ArrayList(u8) = .empty;
    defer prefix.deinit(alloc);
    if (dir.len > 0 and dir[0] == '/') try prefix.append(alloc, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) continue;
        if (prefix.items.len > 1 or (prefix.items.len == 1 and prefix.items[0] != '/')) {
            try prefix.append(alloc, '/');
        }
        try prefix.appendSlice(alloc, seg);
        try prefix.append(alloc, 0);
        _ = std.c.mkdir(@ptrCast(prefix.items.ptr), 0o755);
        _ = prefix.pop();
    }
}

fn writeNpy(path: []const u8, descr: []const u8, shape: []const usize, data: []const u8) !void {
    var shape_buf: [128]u8 = undefined;
    var sl: usize = 0;
    for (shape, 0..) |d, i| {
        if (i > 0) {
            @memcpy(shape_buf[sl .. sl + 2], ", ");
            sl += 2;
        }
        const written = try std.fmt.bufPrint(shape_buf[sl..], "{d}", .{d});
        sl += written.len;
    }
    if (shape.len == 1) {
        shape_buf[sl] = ',';
        sl += 1;
    }

    var hdr_buf: [256]u8 = undefined;
    const prefix = try std.fmt.bufPrint(
        &hdr_buf,
        "{{'descr': '{s}', 'fortran_order': False, 'shape': ({s}), }}",
        .{ descr, shape_buf[0..sl] },
    );
    const total_raw = 10 + prefix.len + 1;
    const pad_total = std.mem.alignForward(usize, total_raw, 64);
    const hlen: u16 = @intCast(pad_total - 10);

    var header = try alloc.alloc(u8, pad_total);
    defer alloc.free(header);
    header[0] = 0x93;
    @memcpy(header[1..6], "NUMPY");
    header[6] = 1;
    header[7] = 0;
    header[8] = @intCast(hlen & 0xFF);
    header[9] = @intCast((hlen >> 8) & 0xFF);
    @memcpy(header[10 .. 10 + prefix.len], prefix);
    @memset(header[10 + prefix.len .. pad_total - 1], ' ');
    header[pad_total - 1] = '\n';

    var path_z: [1025]u8 = undefined;
    if (path.len >= path_z.len) return error.HessianPathTooLong;
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;
    const fp = std.c.fopen(@ptrCast(&path_z), "wb") orelse return error.HessianFileOpenFailed;
    defer _ = std.c.fclose(fp);
    if (std.c.fwrite(header.ptr, 1, header.len, fp) != header.len) return error.HessianWriteFailed;
    if (std.c.fwrite(data.ptr, 1, data.len, fp) != data.len) return error.HessianWriteFailed;
}

fn flushLocked(col: *Collector) !void {
    if (!col.dirty or col.dir.len == 0 or col.layers.len == 0) return;
    try ensureDirExists(col.dir);

    const n_gu_elems = col.gu_elems;
    const n_dn_elems = col.dn_elems;
    const n_dn_mats: usize = if (col.full_k) 1 else col.n_blk_dn;
    const dn_dim: usize = if (col.full_k) col.k_dn else block_size;
    const dn_mat_elems: usize = dn_dim * dn_dim;
    const norm_gu = try alloc.alloc(f64, n_gu_elems);
    defer alloc.free(norm_gu);
    const norm_dn_shared = try alloc.alloc(f64, n_dn_elems);
    defer alloc.free(norm_dn_shared);
    const norm_dn_exp: []f32 = if (col.per_expert) try alloc.alloc(f32, col.num_experts * n_dn_elems) else @as([]f32, &.{});
    defer if (col.per_expert) alloc.free(norm_dn_exp);

    var path_buf: [1024]u8 = undefined;
    for (col.layers, 0..) |*lh, li| {
        if (lh.h_gu.len == 0 or lh.n_gu == 0) continue;
        const inv_gu = 1.0 / @as(f64, @floatFromInt(lh.n_gu));
        for (0..n_gu_elems) |i| norm_gu[i] = lh.h_gu[i] * inv_gu;
        const gu_path = try std.fmt.bufPrint(&path_buf, "{s}/layers.{d}.mlp.experts.gate_up_proj.npy", .{ col.dir, li });
        if (col.full_k) {
            try writeNpy(gu_path, "<f8", &[_]usize{ col.k_gu, col.k_gu }, std.mem.sliceAsBytes(norm_gu));
        } else {
            try writeNpy(gu_path, "<f8", &[_]usize{ col.n_blk_gu, block_size, block_size }, std.mem.sliceAsBytes(norm_gu));
        }

        const inv_dn_sh = if (lh.n_dn_shared > 0) 1.0 / @as(f64, @floatFromInt(lh.n_dn_shared)) else 1.0;
        for (0..n_dn_elems) |i| norm_dn_shared[i] = lh.h_dn_shared[i] * inv_dn_sh;

        if (!col.per_expert) {
            const dn_path = try std.fmt.bufPrint(&path_buf, "{s}/layers.{d}.mlp.experts.down_proj.npy", .{ col.dir, li });
            if (col.full_k) {
                try writeNpy(dn_path, "<f8", &[_]usize{ col.k_dn, col.k_dn }, std.mem.sliceAsBytes(norm_dn_shared));
            } else {
                try writeNpy(dn_path, "<f8", &[_]usize{ col.n_blk_dn, block_size, block_size }, std.mem.sliceAsBytes(norm_dn_shared));
            }
        } else {
            // Bayesian / Stein shrinkage toward identity-mean prior scaled by feature dim:
            // at cnt == dn_dim (sufficient rank for a dn_dim x dn_dim matrix), alpha = 0.5;
            // at small cnt (e.g. 32 for dn_dim=512), shrinkage dominates so rank-deficient outer
            // products don't pollute GPTQ Hessians.
            const prior_n: f64 = @floatFromInt(dn_dim);
            for (0..col.num_experts) |ex| {
                const cnt = lh.n_dn_exp[ex];
                const cnt_f: f64 = @floatFromInt(cnt);
                const alpha: f64 = if (cnt == 0) 0.0 else cnt_f / (cnt_f + prior_n);
                const inv_e: f64 = if (cnt > 0) 1.0 / cnt_f else 0.0;
                const src_base = ex * n_dn_elems;
                const dst_base = ex * n_dn_elems;
                for (0..n_dn_mats) |b| {
                    const sb = src_base + b * dn_mat_elems;
                    const db = dst_base + b * dn_mat_elems;
                    const mb = b * dn_mat_elems;
                    for (0..dn_dim) |i| {
                        for (i..dn_dim) |j| {
                            const h_e = @as(f64, lh.h_dn_exp[sb + i * dn_dim + j]) * inv_e;
                            const h_m = norm_dn_shared[mb + i * dn_dim + j];
                            const val: f32 = @floatCast(alpha * h_e + (1.0 - alpha) * h_m);
                            norm_dn_exp[db + i * dn_dim + j] = val;
                            norm_dn_exp[db + j * dn_dim + i] = val;
                        }
                    }
                }
            }
            const dn_path = try std.fmt.bufPrint(&path_buf, "{s}/layers.{d}.mlp.experts.down_proj.npy", .{ col.dir, li });
            if (col.full_k) {
                try writeNpy(dn_path, "<f4", &[_]usize{ col.num_experts, col.k_dn, col.k_dn }, std.mem.sliceAsBytes(norm_dn_exp));
            } else {
                try writeNpy(dn_path, "<f4", &[_]usize{ col.num_experts, col.n_blk_dn, block_size, block_size }, std.mem.sliceAsBytes(norm_dn_exp));
            }
        }
    }

    const meta_path = try std.fmt.bufPrint(&path_buf, "{s}/meta.json", .{col.dir});
    var meta_z: [1025]u8 = undefined;
    if (meta_path.len < meta_z.len) {
        @memcpy(meta_z[0..meta_path.len], meta_path);
        meta_z[meta_path.len] = 0;
        if (std.c.fopen(@ptrCast(&meta_z), "wb")) |fp| {
            defer _ = std.c.fclose(fp);
            var mbuf: [512]u8 = undefined;
            const n0_gu = col.layers[0].n_gu;
            const n0_dn = col.layers[0].n_dn_shared;
            const txt = try std.fmt.bufPrint(
                &mbuf,
                "{{\"layers\": {d}, \"experts\": {d}, \"per_expert_down\": {s}, \"full_k\": {s}, \"chunks_recorded\": {d}, \"l0_n_gu\": {d}, \"l0_n_dn\": {d}}}\n",
                .{
                    col.num_layers,
                    col.num_experts,
                    if (col.per_expert) "true" else "false",
                    if (col.full_k) "true" else "false",
                    col.chunks_recorded,
                    n0_gu,
                    n0_dn,
                },
            );
            _ = std.c.fwrite(txt.ptr, 1, txt.len, fp);
        }
    }
    col.dirty = false;
    std.debug.print("[qwen4_hint8] flushed {d} layers of rotated Hessians (per_expert={s}, chunks={d}) -> {s}\n", .{
        col.num_layers,
        if (col.per_expert) "true" else "false",
        col.chunks_recorded,
        col.dir,
    });
}

pub fn flush() void {
    _ = std.c.pthread_mutex_lock(&g_col_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_col_mu);
    flushLocked(&g_col) catch |e| {
        std.debug.print("[qwen4_hint8] hessian flush failed: {s}\n", .{@errorName(e)});
    };
}

pub fn deinit() void {
    flush();
    _ = std.c.pthread_mutex_lock(&g_col_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_col_mu);
    g_col.deinitLocked();
}
