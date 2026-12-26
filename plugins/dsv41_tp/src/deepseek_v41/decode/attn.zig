//! A decode step's sparse attention over the window and the picked compressed rows, as the split kernel's partials
//! (`dec_attn.metal`, on the tensor units), which the caller merges.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/attn.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_attn.metal");
pub const HEADER = kernelSource("kernels/common/mpp_tensor_ops.metal");
pub const INS = [_][*:0]const u8{ "q", "ring", "comp", "topk", "meta", "scal" };
pub const OUTS = [_][*:0]const u8{ "pacc", "pm", "pl" };

const HD = 512;
/// The most keys a split holds, and the most splits a (row, head group) has.
const BK = 128;
pub const MAX_SPLITS = 8;
/// Simdgroups a threadgroup: four score the keys; the P V dims are dealt over all of them (4: 128 dims each, 16: 32).
/// The words are the same on either: a dim's sum over the key blocks does not change.
const psg: c_int = 16;

pub fn build() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41tp_dec_attn", &INS, &OUTS, SOURCE, HEADER);
}

/// The states one `usersPartials` launch holds. Its inputs are the rows, a ring, a compressed table and a pick table
/// a state, `meta` and `scal`: with the three outputs that is 30 of the 31 buffers a Metal function binds.
pub const USERS = 8;

/// `SOURCE` for a batch of states: `dec_attn_users.metal` in place of its first line gives
/// each query row its own position and its state's ring, compressed rows and picks. The rest is `SOURCE`'s text, so
/// a row's threadgroups run the launch its state would have run alone.
pub const USERS_SOURCE = dsv41.patched(
    dsv41.patched(SOURCE, "const int p0 = meta[0], nc = meta[1], window = meta[2], cap = meta[3];\n", kernelSource("plugins/deepseek_v41/kernels/dec_attn_users.metal")),
    "topk[qi * K + t - nw]",
    "topk[urow_ * K + t - nw]",
);
pub const USERS_INS = [_][*:0]const u8{"q"} ++ perUser("ring") ++ perUser("comp") ++ perUser("topk") ++ [_][*:0]const u8{ "meta", "scal" };

/// `name0` .. `name7`: one input a state.
fn perUser(comptime name: []const u8) [USERS][*:0]const u8 {
    var out: [USERS][*:0]const u8 = undefined;
    for (&out, 0..) |*o, u| o.* = std.fmt.comptimePrint("{s}{d}", .{ name, u });
    return out;
}

/// `SOURCE` reading a call's own window rows from `kvnew` (wq_b's `kv_row`, `[R, 512]`, the rows the ring write puts
/// at positions p0 ..) and every older key from the ring as it was before that write: the same key words, without
/// waiting for the write.
pub const FRESH_SOURCE = dsv41.patched(
    dsv41.patched(
        dsv41.patched(SOURCE, "constexpr int RING = 1 << 24;\n", "constexpr int RING = 1 << 24;\nconstexpr int FRESH = 1 << 25;\n"),
        "    if (t < nw) s = RING | ((lo + t) % cap);",
        "    if (t < nw) s = lo + t >= p0 ? (FRESH | (lo + t - p0)) : (RING | ((lo + t) % cap));",
    ),
    "  return s >= RING ? ring + size_t(s - RING) * D : comp + size_t(metal::max(s, 0)) * D;",
    "  return s >= FRESH ? kvnew + size_t(s - FRESH) * D : s >= RING ? ring + size_t(s - RING) * D : comp + size_t(metal::max(s, 0)) * D;",
);
pub const FRESH_INS = INS ++ [_][*:0]const u8{"kvnew"};

pub fn buildFresh() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41tp_dec_attn_fresh", &FRESH_INS, &OUTS, FRESH_SOURCE, HEADER);
}

/// A call's window before its rows were written, and those rows (`partialsFresh`).
pub const Fresh = struct { ring: dsv41.Ring, kv: A };

/// `partials` on `FRESH_SOURCE`: `f.ring` is the window before this call's rows were written, `f.kv` those rows
/// `[R, 512]` bf16. Null where `partials` would be, or the rows are not that.
pub fn partialsFresh(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, f: Fresh, comp_rows: A, topk: A, p0: usize, scale: f32) !?Partials {
    const ks = mlx.getShape(f.kv);
    if (ks.len != 2 or ks[0] != mlx.getShape(q)[0] or ks[1] != HD or mlx.mlx_array_dtype(f.kv) != .bfloat16) return null;
    return run(sc, kern, m, q, f.ring, comp_rows, topk, p0, scale, f.kv);
}

/// What `attn_split_epilogue.metal` writes: each split's unnormalised weighted keys `acc` [R, H, splits, 512], its max
/// score `m` and weight sum `l` [R, H, splits], all f32. `m` is -inf and `l` 0 where no key counted.
pub const Partials = struct { acc: A, m: A, l: A, splits: c_int };

fn dimOf(x: A, axis: usize) c_int {
    return mlx.getShape(x)[axis];
}

/// The splits for a list of `keys`: at most BK keys each, and for a short list about 32, which is all the parallelism
/// a row's 16-head groups get, up to `most`. Null: the list needs more than MAX_SPLITS.
fn splitsFor(keys: usize, most: usize) ?c_int {
    const least = (keys + BK - 1) / BK;
    if (least > MAX_SPLITS) return null;
    return @intCast(@max(least, @min(most, (keys + 31) / 32)));
}

/// The splits a grouped step of `rows` rows aims for in each list: past 32 rows the rows themselves keep the cores busy.
pub fn mostSplits(rows: usize) usize {
    return if (rows > 32) 2 else MAX_SPLITS;
}

test "attention splits: a cap never leaves a split more keys than it holds" {
    for ([_]struct { usize, usize, ?c_int }{ .{ 640, 8, 8 }, .{ 640, 5, 5 }, .{ 640, 1, 5 }, .{ 128, 8, 4 }, .{ 128, 5, 4 }, .{ 128, 2, 2 }, .{ 128, 1, 1 }, .{ 129, 1, 2 }, .{ 1024, 1, 8 }, .{ 1025, 8, null } }) |c|
        try std.testing.expectEqual(c[2], splitsFor(c[0], c[1]));
}

/// Rows q [R, H, 512] bf16 (roped, 1..`decode.max_rows` of them, H a multiple of 16) at positions p0.., the window
/// ring already holding their keys, the latest KV source's compressed rows and the rows' picks `topk` [R, K] (-1 =
/// none; absent at ratio 0). Null: the shape, dtype or stream is not one it serves (the caller keeps its chain).
pub fn partials(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, win: dsv41.Ring, comp_rows: A, topk: A, p0: usize, scale: f32) !?Partials {
    return run(sc, kern, m, q, win, comp_rows, topk, p0, scale, null);
}

/// `kvnew`: the call's own window rows, which `FRESH_SOURCE` takes as one more input.
fn run(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, win: dsv41.Ring, comp_rows: A, topk: A, p0: usize, scale: f32, kvnew: ?A) !?Partials {
    if (!mlx.streamIsGpu(sc.s)) return null;
    const qs = mlx.getShape(q);
    if (qs.len != 3 or qs[2] != HD or @mod(qs[1], 16) != 0 or qs[0] < 1 or qs[0] > decode.max_rows) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(win.buf) != .bfloat16 or win.width != HD) return null;
    const K: c_int = if (comp_rows.ctx != null) dimOf(topk, 1) else 0;
    const nc: c_int = if (K > 0) dimOf(comp_rows, 0) else 0;
    if (K > 0 and nc == 0) return null;
    const S = splitsFor(m.cfg.sliding_window + @as(usize, @intCast(K)), MAX_SPLITS) orelse return null;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const meta_v = [_]i32{ @intCast(p0), nc, @intCast(m.cfg.sliding_window), @intCast(win.cap) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const comp = if (K > 0) try sc.astype(comp_rows, .bfloat16) else win.buf;
    const ids = if (K > 0) try sc.astype(topk, .int32) else meta;
    const ins = [_]A{ q, win.buf, comp, ids, meta, scal, kvnew orelse .{ .ctx = null } };
    return try launch(sc, kern, ins[0..if (kvnew == null) 6 else 7], qs[0], qs[1], S, K);
}

/// One launch of the split kernel, or of the batch of states' (`USERS_SOURCE`), on `inputs`: `R` rows of `H` heads,
/// each in `S` splits, with `K` picks a row.
fn launch(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, inputs: []const A, R: c_int, H: c_int, S: c_int, K: c_int) !Partials {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ R, H, S, HD }, 4, .float32));
    for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ R, H, S }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(H, 16) * 32 * psg, R, S));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * psg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PSG", psg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", S));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", K));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", H));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var parts: [3]A = undefined;
    for (&parts, 0..) |*x, k| {
        x.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(x, ov, k));
        _ = try sc.keep(x.*);
    }
    return .{ .acc = parts[0], .m = parts[1], .l = parts[2], .splits = S };
}

pub fn buildUsers() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41tp_dec_attn_users", &USERS_INS, &OUTS, USERS_SOURCE, HEADER);
}

/// The window already holds all the slot's keys. Each query retains its own picks and the length
/// of the append-only compressed table it could see at that position.
pub const User = struct {
    win: dsv41.Ring,
    p0: usize,
    reads: []const dsv41.FusedReads,
};

pub fn picks(rd: dsv41.FusedReads) usize {
    return if (rd.comp.ctx == null) 0 else @intCast(dimOf(rd.topk, 1));
}

/// MLX binds fewer than eight elements as constant pointers; the table selector takes device pointers.
pub fn servesPicks(k: usize) bool {
    return k == 0 or k >= 8;
}

/// The split kernel over up to `USERS` slots. Its grid covers all rows, with the split count and the sequence of keys in
/// each split of the one-row launch. With `most` under 8 a wide launch, whose rows keep the GPU busy, cuts its lists into
/// fewer: less FP32 to write and to merge, the sums added in another order.
pub fn usersPartials(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, users: []const User, scale: f32, most: usize) !?Partials {
    if (!mlx.streamIsGpu(sc.s) or !device.naxAvailable() or users.len == 0 or users.len > USERS or users[0].reads.len == 0) return null;
    const qs = mlx.getShape(q);
    if (qs.len != 3 or qs[2] != HD or @mod(qs[1], 16) != 0 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    const K = picks(users[0].reads[0]);
    if (!servesPicks(K)) return null;
    const S = splitsFor(m.cfg.sliding_window + K, most) orelse return null;
    const width = 8;
    var meta_v: [USERS * dsv41.RING_SLACK][width]i32 = undefined;
    var inputs: [3 * USERS + 3]A = undefined;
    inputs[0] = q;
    var rows: usize = 0;
    for (users, 0..) |u, ui| {
        if (u.reads.len < 1 or u.reads.len > dsv41.RING_SLACK or u.win.cap < m.cfg.sliding_window + u.reads.len - 1) return null;
        if (mlx.mlx_array_dtype(u.win.buf) != .bfloat16 or u.win.width != HD) return null;
        var ids: [dsv41.RING_SLACK]A = undefined;
        var nc: c_int = 0;
        for (u.reads, 0..) |rd, r| {
            if (picks(rd) != K) return null;
            if (K > 0) {
                if (dimOf(rd.comp, 0) < @max(1, nc) or dimOf(rd.comp, 1) != HD or dimOf(rd.topk, 0) != 1) return null;
                nc = dimOf(rd.comp, 0);
                ids[r] = rd.topk;
            }
            meta_v[rows] = .{ @intCast(u.p0 + r), nc, @intCast(m.cfg.sliding_window), @intCast(u.win.cap), @intCast(ui), @intCast(r), 0, 0 };
            rows += 1;
        }
        inputs[1 + ui] = u.win.buf;
        inputs[1 + USERS + ui] = if (K > 0) try sc.astype(u.reads[u.reads.len - 1].comp, .bfloat16) else u.win.buf;
        if (K > 0) inputs[1 + 2 * USERS + ui] = try sc.astype(try sc.concat(ids[0..u.reads.len], 0), .int32);
    }
    if (rows != qs[0]) return null;
    const meta = try sc.ints(@as([*]const i32, @ptrCast(&meta_v))[0 .. rows * width], &.{ @intCast(rows), width });
    for (0..USERS) |slot| {
        if (slot >= users.len) {
            inputs[1 + slot] = inputs[1];
            inputs[1 + USERS + slot] = inputs[1 + USERS];
            if (K > 0) inputs[1 + 2 * USERS + slot] = inputs[1 + 2 * USERS];
        }
        if (K == 0) inputs[1 + 2 * USERS + slot] = meta;
    }
    inputs[3 * USERS + 1] = meta;
    inputs[3 * USERS + 2] = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    return try launch(sc, kern, &inputs, qs[0], qs[1], S, @intCast(K));
}
