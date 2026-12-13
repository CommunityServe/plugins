//! The DFlash2 overlap (`MLX_SERVE_QWEN4_DFLASH2_OVERLAP=1`): a greedy tree round queues the next round's drafter
//! work on the GPU behind its own verify, so the GPU runs the drafter while the host reads the verify and commits.
//!
//! The one owner of the round order it adds. In `mtp.draftStep`:
//!   1. build the verify (as before);
//!   2. `dispatch`: on the GPU, the greedy tree walk (`verdict` kernel: the accepted path, its length L and the next
//!      anchor), the context rows for every possible L (`ContextPlan`: one chain per row-count class, selected by L),
//!      their padded write into the ring's free gap, and the next round's block forward, top-k and edge
//!      probabilities, all read from the verdict's arrays; the verify picks get their own command buffer first;
//!   3. the host reads the picks and walks the tree (`greedyTreeWalk`, the walk's host form), and `check` compares the
//!      GPU's L, leaf and anchor with it;
//!   4. the commit advances the ring by the host's L (`Dflash2State.advancePadded`) instead of appending;
//!   5. `seal` keys the queued draft to the state the next round must find;
//!   6. the next round's `take` uses it when its key matches (else drops it) and builds the tree on the host.
//! Every array the queued draft keeps is evaluated when it is dispatched and goes through the round's `RoundWrites`.
//! A verdict that differs from the host walk turns the overlap off for the process; the commit then appends serially
//! over the same ring rows.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const tnx = @import("turbonax");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const dflash2 = @import("dflash2.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const Dflash2State = dflash2.Dflash2State;
const Dflash2Weights = dflash2.Dflash2Weights;
const max_rows = dflash2.max_block_size;

var g_disabled: std.atomic.Value(bool) = .init(false);
var g_engaged_logged: std.atomic.Value(bool) = .init(false);
pub var g_kept: std.atomic.Value(u64) = .init(0);
pub var g_dropped: std.atomic.Value(u64) = .init(0);

pub fn enabled() bool {
    return dflash2.overlapEnabled() and !g_disabled.load(.monotonic);
}

/// A dispatch that failed turns the overlap off for the process; its round continues serially.
pub fn disable(e: anyerror) void {
    if (!g_disabled.swap(true, .monotonic)) {
        log.err("[qwen4_hint8] DFlash2 overlap: dispatch failed ({s}); the overlap is off for this process\n", .{@errorName(e)});
    }
}

/// Test seam: undo `disable` and a failed `check`.
pub fn reenableForTest() void {
    g_disabled.store(false, .monotonic);
}

// ── The host walk ──

pub const Walk = struct {
    /// Accepted tree rows, root first; `path_len` = 1 + accepted.
    path: [max_rows]i32 = @splat(0),
    path_len: usize = 1,
    /// The verify's pick at the last accepted row: the next round's anchor.
    next_token: u32 = 0,
};

/// The greedy walk of a verified tree: from the root, follow the first child (in row order) whose token is the
/// verify's pick at its parent, until no child matches, the matched token is a stop token, or `max_accept` rows
/// were accepted. `want[i]` is the verify's pick at row i. Out-of-range picks are an error.
pub fn greedyTreeWalk(
    tokens: []const u32,
    parents: []const i32,
    want: []const i32,
    stops: []const u32,
    max_accept: usize,
    vocab: usize,
) !Walk {
    if (tokens.len == 0 or tokens.len > max_rows or parents.len != tokens.len or want.len < tokens.len) return error.MtpVerifyUnreadable;
    var out: Walk = .{};
    var cur: usize = 0;
    const w0 = want[0];
    if (w0 < 0 or @as(usize, @intCast(w0)) >= vocab) return error.MtpVerifyTokenOutOfRange;
    var next: u32 = @intCast(w0);
    while (out.path_len - 1 < max_accept) {
        var found: ?usize = null;
        for (cur + 1..tokens.len) |c| {
            if (parents[c] == @as(i32, @intCast(cur)) and tokens[c] == next) {
                found = c;
                break;
            }
        }
        const matched = found orelse break;
        if (std.mem.indexOfScalar(u32, stops, next) != null) break;
        out.path[out.path_len] = @intCast(matched);
        out.path_len += 1;
        cur = matched;
        const wc = want[cur];
        if (wc < 0 or @as(usize, @intCast(wc)) >= vocab) return error.MtpVerifyTokenOutOfRange;
        next = @intCast(wc);
    }
    out.next_token = next;
    return out;
}

// ── The verdict kernel ──
//
// Shape: one tree of W <= 32 rows, a padded path of P <= 32 rows, a block of Q <= 32 ids. It moves well under 1 KB and
// runs one serial walk of at most P levels over W rows: latency-bound by its launch, so one thread does the walk and
// the writes (W, P and Q are template constants). Inputs: `want` [W] int32 (the verify picks), `tree` [3W] int32
// (tokens, parents, stop flags), `params` [10] int32, `lut` [P + 1] int32 (L -> context class index).

const VERDICT_SOURCE: [*:0]const u8 =
    \\if (thread_position_in_grid.x != 0) return;
    \\const int max_accept = params[0];
    \\const int vocab = params[1];
    \\int cur = 0;
    \\int len = 1;
    \\int ok = 1;
    \\int nxt = want[0];
    \\if (nxt < 0 || nxt >= vocab) ok = 0;
    \\path[0] = 0;
    \\while (ok != 0 && len - 1 < max_accept) {
    \\  int found = -1;
    \\  for (int c = cur + 1; c < W; ++c) {
    \\    if (tree[W + c] == cur && tree[c] == nxt) { found = c; break; }
    \\  }
    \\  if (found < 0) break;
    \\  if (tree[2 * W + found] != 0) break;
    \\  if (len < P) path[len] = found;
    \\  len += 1;
    \\  cur = found;
    \\  nxt = want[cur];
    \\  if (nxt < 0 || nxt >= vocab) ok = 0;
    \\}
    \\if (len > P) ok = 0;
    \\for (int i = len; i < P; ++i) path[i] = cur;
    \\const int lc = len < P ? len : P;
    \\info[0] = len;
    \\info[1] = cur;
    \\info[2] = nxt;
    \\info[3] = ok;
    \\pos[0] = params[2] + len;
    \\meta[0] = (params[3] + len + params[5]) % params[4];
    \\meta[1] = params[6];
    \\meta[2] = params[4];
    \\meta[3] = params[7];
    \\meta[4] = params[8];
    \\ids[0] = nxt;
    \\for (int i = 1; i < Q; ++i) ids[i] = params[9];
    \\aid[0] = nxt;
    \\vidx[0] = lut[lc];
;

const VerdictKey = struct { w: c_int, p: c_int, q: c_int };

var g_verdict_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_verdict_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_verdict_cfgs: std.AutoHashMapUnmanaged(VerdictKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getVerdictKernel(key: VerdictKey) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_verdict_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_verdict_mu);
    const kern = g_verdict_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "want", "tree", "params", "lut" };
        const outs = [_][*:0]const u8{ "path", "info", "pos", "meta", "ids", "aid", "vidx" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_overlap_verdict", iv, ov, VERDICT_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_verdict_kern = k;
        break :blk_k k;
    };
    const cfg = g_verdict_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.p}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{4}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{5}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.q}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "W", key.w));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "P", key.p));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "Q", key.q));
        try g_verdict_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };
    return .{ .kern = kern, .cfg = cfg };
}

pub const VerdictParams = struct {
    max_accept: usize,
    vocab: usize,
    p0: u64,
    /// Ring geometry before the round's rows land.
    head: usize,
    cap: usize,
    /// The next round's window (`Dflash2State.lazyWindow`).
    skip: usize,
    eff_ctx_len: usize,
    kps: c_int,
    window: usize,
    mask_token: u32,
};

pub const Verdict = struct {
    path: Array, // [P] int32: accepted rows, padded with the leaf
    info: Array, // [4] int32: L, leaf, anchor, ok
    pos: Array, // [1] int32: p0 + L
    meta: Array, // [5] int32: the next window's attention meta
    ids: Array, // [Q] int32: anchor, then mask ids
    aid: Array, // [1] int32: anchor
    vidx: Array, // [1] int32: the context class for L

    pub fn deinit(self: *Verdict) void {
        cmm.freeArr(&self.path);
        cmm.freeArr(&self.info);
        cmm.freeArr(&self.pos);
        cmm.freeArr(&self.meta);
        cmm.freeArr(&self.ids);
        cmm.freeArr(&self.aid);
        cmm.freeArr(&self.vidx);
    }
};

/// The greedy walk on the GPU, from the lazy verify picks `want` ([W] int32) and the host's tree.
pub fn verdict(
    want: Array,
    tokens: []const u32,
    parents: []const i32,
    stops: []const u32,
    p_rows: usize,
    q_len: usize,
    lut: []const i32,
    prm: VerdictParams,
    s: Stream,
) !Verdict {
    const w_n = tokens.len;
    if (w_n == 0 or w_n > max_rows or parents.len != w_n or p_rows == 0 or p_rows > max_rows or q_len == 0 or q_len > max_rows or lut.len != p_rows + 1) {
        return error.Dflash2OverlapShape;
    }
    var tree_buf: [3 * max_rows]i32 = @splat(0);
    for (0..w_n) |i| {
        tree_buf[i] = @intCast(tokens[i]);
        tree_buf[w_n + i] = parents[i];
        tree_buf[2 * w_n + i] = @intFromBool(std.mem.indexOfScalar(u32, stops, tokens[i]) != null);
    }
    const params = [_]i32{
        @intCast(prm.max_accept),
        @intCast(prm.vocab),
        @intCast(prm.p0),
        @intCast(prm.head),
        @intCast(prm.cap),
        @intCast(prm.skip),
        @intCast(prm.eff_ctx_len),
        prm.kps,
        @intCast(prm.window),
        @intCast(prm.mask_token),
    };
    const tree_arr = mlx.mlx_array_new_data(&tree_buf, &[_]c_int{@intCast(3 * w_n)}, 1, .int32);
    defer _ = mlx.mlx_array_free(tree_arr);
    const params_arr = mlx.mlx_array_new_data(&params, &[_]c_int{params.len}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);
    const lut_arr = mlx.mlx_array_new_data(lut.ptr, &[_]c_int{@intCast(lut.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(lut_arr);

    var want_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want_flat);
    try mlx.check(mlx.mlx_reshape(&want_flat, want, &[_]c_int{-1}, 1, s));
    if (mlx.getShape(want_flat)[0] < @as(c_int, @intCast(w_n))) return error.Dflash2OverlapShape;
    if (mlx.mlx_array_dtype(want_flat) != .int32) return error.Dflash2OverlapShape;

    const kc = try getVerdictKernel(.{ .w = @intCast(w_n), .p = @intCast(p_rows), .q = @intCast(q_len) });
    const ins = [_]Array{ want_flat, tree_arr, params_arr, lut_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var v: Verdict = .{
        .path = mlx.mlx_array_new(),
        .info = mlx.mlx_array_new(),
        .pos = mlx.mlx_array_new(),
        .meta = mlx.mlx_array_new(),
        .ids = mlx.mlx_array_new(),
        .aid = mlx.mlx_array_new(),
        .vidx = mlx.mlx_array_new(),
    };
    errdefer v.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&v.path, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&v.info, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&v.pos, outs, 2));
    try mlx.check(mlx.mlx_vector_array_get(&v.meta, outs, 3));
    try mlx.check(mlx.mlx_vector_array_get(&v.ids, outs, 4));
    try mlx.check(mlx.mlx_vector_array_get(&v.aid, outs, 5));
    try mlx.check(mlx.mlx_vector_array_get(&v.vidx, outs, 6));
    return v;
}

// ── Context rows for an unknown L ──
//
// The serial commit computes the accepted rows' context K/V with M = L rows. MLX picks its quantized matmul kernel by
// row count (on M5: qmv at 1, qmv_wide at 2-3, qmv_nax at 4-16), and kernels differ in summation order, so rows from
// an M = P chain are not bit-identical to the M = L chain. `ContextPlan` measures, once per process on the real drafter
// weights, which row counts give bit-identical leading rows (`eq[L][M]`: the first L rows of the M chain equal the L
// chain). A round with P padded rows then runs one chain per class representative and takes the one for L.

pub const Plan = struct {
    n: usize = 0,
    ms: [max_rows]usize = @splat(0),
    /// L (1..P) -> index into `ms`.
    lut: [max_rows + 1]i32 = @splat(0),
};

const Calib = struct {
    done: bool = false,
    ok: bool = false,
    weights: ?*const Dflash2Weights = null,
    rmax: usize = 0,
    plans: [max_rows + 1]Plan = @splat(.{}),
};

var g_calib_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_calib: Calib = .{};

/// The class plan for P padded rows, calibrating on first use. Null when calibration failed (the overlap stays off).
pub fn contextPlan(w: *const Dflash2Weights, p_rows: usize, rmax: usize) ?Plan {
    _ = std.c.pthread_mutex_lock(&g_calib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_calib_mu);
    if (!g_calib.done or g_calib.weights != w or g_calib.rmax < rmax) {
        g_calib = .{ .done = true, .weights = w, .rmax = rmax };
        calibrate(w, rmax, &g_calib.plans) catch |e| {
            log.err("[qwen4_hint8] DFlash2 overlap: context-row calibration failed ({s}); the overlap stays off\n", .{@errorName(e)});
            return null;
        };
        g_calib.ok = true;
    }
    if (!g_calib.ok or p_rows == 0 or p_rows > g_calib.rmax) return null;
    if (force_single_chain_for_test) {
        var one: Plan = .{ .n = 1 };
        one.ms[0] = p_rows;
        return one;
    }
    return g_calib.plans[p_rows];
}

/// Test seam: forget the calibration so the next `contextPlan` measures again.
pub fn resetCalibrationForTest() void {
    _ = std.c.pthread_mutex_lock(&g_calib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_calib_mu);
    g_calib = .{};
}

/// Test seam: arm a drafter with one target layer (see `arm`).
pub var allow_single_tap_for_test: bool = false;

/// Test seam: when set, `draftStep` copies each round's host walk here.
pub var test_walk_sink: ?*Walk = null;

/// Test seam: after a round whose ring holds its padded rows, `draftStep` recomputes the round's rows the serial way
/// from the same taps (`shadowCheck`) and counts rounds whose ring rows differ.
pub var test_shadow_check: bool = false;
pub var g_shadow_checked: std.atomic.Value(u64) = .init(0);
pub var g_shadow_mismatch: std.atomic.Value(u64) = .init(0);

/// The serial commit's rows for `path` from `caps` (its gather: the whole tap for a full sequential path, a prefix
/// view for a shorter one, a gather otherwise), compared with the newest L live rows of `ds`.
pub fn shadowCheck(ds: *const Dflash2State, w: *const Dflash2Weights, caps: []const Array, path: []const i32, tree_len: usize, first_pos: usize, pd: ?*const PreDraft, s: Stream) !bool {
    const l = path.len;
    var seq = true;
    for (path, 0..) |pv, i| {
        if (pv != @as(i32, @intCast(i))) seq = false;
    }
    var kept: [dflash2.max_target_layers]Array = @splat(.{ .ctx = null });
    defer for (&kept) |*a| cmm.freeArr(a);
    const st3 = [_]c_int{ 1, 1, 1 };
    for (caps, 0..) |cf, ci| {
        if (seq and l == tree_len) {
            kept[ci] = try cmm.cloneArr(cf);
        } else if (seq) {
            const sh = mlx.getShape(cf);
            kept[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&kept[ci], cf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], @intCast(l), sh[2] }, 3, &st3, 3, s));
        } else {
            const idx = mlx.mlx_array_new_data(path.ptr, &[_]c_int{@intCast(l)}, 1, .int32);
            defer _ = mlx.mlx_array_free(idx);
            kept[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&kept[ci], cf, idx, 1, s));
        }
    }
    var rows: [16]Array = @splat(.{ .ctx = null });
    defer for (&rows) |*a| cmm.freeArr(a);
    _ = try dflash2.contextKvRows(w, kept[0..caps.len], first_pos, rows[0..w.layers.len], s);
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    var same = true;
    for (0..w.layers.len) |li| {
        const v = try ds.layerView(li, ds.ctx_len - l, s);
        defer {
            if (v.k.ctx != null) _ = mlx.mlx_array_free(v.k);
            if (v.v.ctx != null) _ = mlx.mlx_array_free(v.v);
        }
        const sh = mlx.getShape(rows[li]);
        var rk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk);
        try mlx.check(mlx.mlx_slice(&rk, rows[li], &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, sh[1], sh[2], sh[3] }, 4, &st4, 4, s));
        var rv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rv);
        try mlx.check(mlx.mlx_slice(&rv, rows[li], &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, sh[1], sh[2], sh[3] }, 4, &st4, 4, s));
        if (!try bitsEqual(rk, v.k, s) or !try bitsEqual(rv, v.v, s)) same = false;
    }
    _ = g_shadow_checked.fetchAdd(1, .monotonic);
    if (!same) {
        const nth = g_shadow_mismatch.fetchAdd(1, .monotonic);
        if (nth == 0) if (pd) |q| try shadowExplain(ds, w, caps, path, first_pos, rows[0..w.layers.len], q, s);
    }
    return same;
}

/// The first shadow mismatch, taken apart: the GPU verdict's path and class, each class chain against the serial rows,
/// the padded rows recomputed from the host-read path and class, and those against the ring.
fn shadowExplain(ds: *const Dflash2State, w: *const Dflash2Weights, caps: []const Array, path: []const i32, first_pos: usize, serial_rows: []const Array, pd: *const PreDraft, s: Stream) !void {
    const l = path.len;
    const p_rows = pd.p_rows;
    const plan = &pd.plan;
    const n_layers = w.layers.len;
    const vp = mlx.mlx_array_data_int32(pd.verdict.path) orelse return;
    const vi_p = mlx.mlx_array_data_int32(pd.verdict.vidx) orelse return;
    const info = mlx.mlx_array_data_int32(pd.verdict.info) orelse return;
    std.debug.print("  [overlap shadow] P={d} L={d} host path {any}; GPU path {any} info {any} class {d}; plan M {any} lut {any}\n", .{ p_rows, l, path, vp[0..p_rows], info[0..4], vi_p[0], plan.ms[0..plan.n], plan.lut[0 .. p_rows + 1] });
    var host_path: [max_rows]i32 = undefined;
    for (0..p_rows) |i| host_path[i] = vp[i];
    for (0..plan.n) |vi| {
        const m = plan.ms[vi];
        const idx = mlx.mlx_array_new_data(&host_path, &[_]c_int{@intCast(m)}, 1, .int32);
        defer _ = mlx.mlx_array_free(idx);
        var sub: [dflash2.max_target_layers]Array = @splat(.{ .ctx = null });
        defer for (&sub) |*a| cmm.freeArr(a);
        for (caps, 0..) |cf, ci| {
            sub[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&sub[ci], cf, idx, 1, s));
        }
        var r: [16]Array = @splat(.{ .ctx = null });
        defer for (&r) |*a| cmm.freeArr(a);
        _ = try dflash2.contextKvRows(w, sub[0..caps.len], first_pos, r[0..n_layers], s);
        var same = true;
        if (m >= l) {
            for (0..n_layers) |li| if (!try leadingRowsEqual(r[li], serial_rows[li], l, s)) {
                same = false;
            };
        }
        std.debug.print("  [overlap shadow] class {d} (M={d}) leading {d} rows vs serial: {s}\n", .{ vi, m, l, if (m < l) "n/a (M < L)" else if (same) "same" else "DIFFER" });
    }
    const path_arr = mlx.mlx_array_new_data(&host_path, &[_]c_int{@intCast(p_rows)}, 1, .int32);
    defer _ = mlx.mlx_array_free(path_arr);
    const vidx_arr = mlx.mlx_array_new_data(vi_p, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(vidx_arr);
    var re: [16]Array = @splat(.{ .ctx = null });
    defer for (&re) |*a| cmm.freeArr(a);
    try paddedContextRows(w, caps, path_arr, vidx_arr, plan, p_rows, first_pos, re[0..n_layers], s);
    var vs_serial = true;
    var vs_ring = true;
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    for (0..n_layers) |li| {
        if (!try leadingRowsEqual(re[li], serial_rows[li], l, s)) vs_serial = false;
        const v = try ds.layerView(li, ds.ctx_len - l, s);
        defer {
            if (v.k.ctx != null) _ = mlx.mlx_array_free(v.k);
            if (v.v.ctx != null) _ = mlx.mlx_array_free(v.v);
        }
        const sh = mlx.getShape(re[li]);
        var rk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk);
        try mlx.check(mlx.mlx_slice(&rk, re[li], &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, sh[1], @intCast(l), sh[3] }, 4, &st4, 4, s));
        var rv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rv);
        try mlx.check(mlx.mlx_slice(&rv, re[li], &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, sh[1], @intCast(l), sh[3] }, 4, &st4, 4, s));
        if (!try bitsEqual(rk, v.k, s) or !try bitsEqual(rv, v.v, s)) vs_ring = false;
    }
    std.debug.print("  [overlap shadow] padded rows recomputed from the host-read path and class: vs serial {s}, vs the ring's newest rows {s}\n", .{ if (vs_serial) "same" else "DIFFER", if (vs_ring) "same" else "DIFFER" });
}

/// Test seam: when set, every plan uses one chain of P rows (no class select), which is what the overlap would do
/// without `ContextPlan`.
pub var force_single_chain_for_test: bool = false;

fn calibrate(w: *const Dflash2Weights, rmax: usize, plans: *[max_rows + 1]Plan) !void {
    if (rmax == 0 or rmax > max_rows) return error.Dflash2OverlapShape;
    const s = w.s;
    const n_caps = w.config.num_target_layers;
    const hid: c_int = @intCast(w.config.hidden_size);
    const n_layers = w.layers.len;
    const alloc = std.heap.c_allocator;

    var caps: [dflash2.max_target_layers]Array = @splat(.{ .ctx = null });
    defer for (&caps) |*a| cmm.freeArr(a);
    for (0..n_caps) |ci| {
        var rk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk);
        try mlx.check(mlx.mlx_random_key(&rk, 0x0D2F_0000 + @as(u64, ci)));
        const lo = mlx.mlx_array_new_float(-2.0);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(2.0);
        defer _ = mlx.mlx_array_free(hi);
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_random_uniform(&f, lo, hi, &[_]c_int{ 1, @intCast(rmax), hid }, 3, .float32, rk, s));
        caps[ci] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&caps[ci], f, .bfloat16, s));
    }

    // rows[m - 1][li]: the chain over the first m rows.
    const rows = try alloc.alloc(Array, rmax * n_layers);
    @memset(rows, .{ .ctx = null });
    defer {
        for (rows) |*a| cmm.freeArr(a);
        alloc.free(rows);
    }
    var iota: [max_rows]i32 = undefined;
    for (&iota, 0..) |*v, i| v.* = @intCast(i);
    for (1..rmax + 1) |m| {
        // Rows gathered by index, as the commit and the padded write gather the accepted rows.
        const idx = mlx.mlx_array_new_data(&iota, &[_]c_int{@intCast(m)}, 1, .int32);
        defer _ = mlx.mlx_array_free(idx);
        var sub: [dflash2.max_target_layers]Array = @splat(.{ .ctx = null });
        defer for (&sub) |*a| cmm.freeArr(a);
        for (0..n_caps) |ci| {
            sub[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&sub[ci], caps[ci], idx, 1, s));
        }
        _ = try dflash2.contextKvRows(w, sub[0..n_caps], 4096, rows[(m - 1) * n_layers .. m * n_layers], s);
        const vec = mlx.mlx_vector_array_new_data(rows[(m - 1) * n_layers ..].ptr, n_layers);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }

    // eq[l][m] for 1 <= l <= m <= rmax.
    var eq: [max_rows + 1][max_rows + 1]bool = @splat(@splat(false));
    for (1..rmax + 1) |l| {
        eq[l][l] = true;
        for (l + 1..rmax + 1) |m| {
            var same = true;
            for (0..n_layers) |li| {
                if (!try leadingRowsEqual(rows[(l - 1) * n_layers + li], rows[(m - 1) * n_layers + li], l, s)) {
                    same = false;
                    break;
                }
            }
            eq[l][m] = same;
        }
    }

    // A plan per P: cover L = P down to 1, each new chain the widest one bit-identical for the largest uncovered L.
    var classes: usize = 0;
    for (1..rmax + 1) |p| {
        var plan: Plan = .{};
        var l: usize = p;
        while (l >= 1) : (l -= 1) {
            var covered = false;
            for (0..plan.n) |vi| {
                if (plan.ms[vi] >= l and eq[l][plan.ms[vi]]) {
                    plan.lut[l] = @intCast(vi);
                    covered = true;
                    break;
                }
            }
            if (!covered) {
                var m_best: usize = l;
                var m: usize = p;
                while (m > l) : (m -= 1) {
                    if (eq[l][m]) {
                        m_best = m;
                        break;
                    }
                }
                plan.ms[plan.n] = m_best;
                plan.lut[l] = @intCast(plan.n);
                plan.n += 1;
            }
        }
        plan.lut[0] = plan.lut[1];
        plans[p] = plan;
        if (p == rmax) classes = plan.n;
    }
    var buf: [256]u8 = undefined;
    var fbs = std.Io.Writer.fixed(&buf);
    for (0..plans[rmax].n) |vi| fbs.print("{s}{d}", .{ if (vi == 0) "" else ",", plans[rmax].ms[vi] }) catch {};
    log.info("[qwen4_hint8] DFlash2 overlap: context rows for P={d} padded rows run {d} chain(s), M={s}\n", .{ rmax, classes, fbs.buffered() });
}

pub fn leadingRowsEqual(a: Array, b: Array, l: usize, s: Stream) !bool {
    // [2, HKV, M, D]: compare the first l rows' bits.
    const ash = mlx.getShape(a);
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    var sa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sa);
    try mlx.check(mlx.mlx_slice(&sa, a, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ash[0], ash[1], @intCast(l), ash[3] }, 4, &st4, 4, s));
    var sb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sb);
    try mlx.check(mlx.mlx_slice(&sb, b, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ash[0], ash[1], @intCast(l), ash[3] }, 4, &st4, 4, s));
    var va = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(va);
    try mlx.check(mlx.mlx_view(&va, sa, .uint16, s));
    var vb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vb);
    try mlx.check(mlx.mlx_view(&vb, sb, .uint16, s));
    var eqa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eqa);
    try mlx.check(mlx.mlx_array_equal(&eqa, va, vb, false, s));
    try mlx.check(mlx.mlx_array_eval(eqa));
    var r: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&r, eqa));
    return r;
}

/// The context rows of the accepted path for every possible L, as `[2, HKV, P, D]` per drafter layer: one chain per
/// plan class over the first M rows of the padded path, padded to P rows, and the class for L taken on the GPU.
/// The first L rows equal the serial commit's rows bit for bit.
pub fn paddedContextRows(
    w: *const Dflash2Weights,
    caps_full: []const Array, // [1, W, hidden] per target layer: the verify's taps
    path: Array, // [P] int32
    vidx: Array, // [1] int32
    plan: *const Plan,
    p_rows: usize,
    first_pos: usize,
    out: []Array,
    s: Stream,
) !void {
    const n_layers = w.layers.len;
    if (out.len != n_layers or plan.n == 0 or caps_full.len > dflash2.max_target_layers) return error.Dflash2OverlapShape;
    const alloc = std.heap.c_allocator;
    const per = try alloc.alloc(Array, plan.n * n_layers);
    @memset(per, .{ .ctx = null });
    defer {
        for (per) |*a| cmm.freeArr(a);
        alloc.free(per);
    }
    const kv_h: c_int = @intCast(w.config.num_key_value_heads);
    const hd: c_int = @intCast(w.config.head_dim);
    for (0..plan.n) |vi| {
        const m = plan.ms[vi];
        var idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_slice(&idx, path, &[_]c_int{0}, 1, &[_]c_int{@intCast(m)}, 1, &[_]c_int{1}, 1, s));
        var sub: [dflash2.max_target_layers]Array = @splat(.{ .ctx = null });
        defer for (&sub) |*a| cmm.freeArr(a);
        for (caps_full, 0..) |cf, ci| {
            sub[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&sub[ci], cf, idx, 1, s));
        }
        const dt = try dflash2.contextKvRows(w, sub[0..caps_full.len], first_pos, per[vi * n_layers .. (vi + 1) * n_layers], s);
        if (m < p_rows) {
            var z = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z);
            try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 2, kv_h, @intCast(p_rows - m), hd }, 4, dt, s));
            for (0..n_layers) |li| {
                const pair = [_]Array{ per[vi * n_layers + li], z };
                const pv = mlx.mlx_vector_array_new_data(&pair, 2);
                defer _ = mlx.mlx_vector_array_free(pv);
                var padded = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(padded);
                try mlx.check(mlx.mlx_concatenate_axis(&padded, pv, 2, s));
                _ = mlx.mlx_array_free(per[vi * n_layers + li]);
                per[vi * n_layers + li] = padded;
            }
        }
    }
    errdefer for (out) |*a| cmm.freeArr(a);
    for (0..n_layers) |li| {
        if (plan.n == 1) {
            out[li] = per[li];
            per[li] = .{ .ctx = null };
            continue;
        }
        var parts: [max_rows]Array = undefined;
        for (0..plan.n) |vi| parts[vi] = per[vi * n_layers + li];
        const pv = mlx.mlx_vector_array_new_data(&parts, plan.n);
        defer _ = mlx.mlx_vector_array_free(pv);
        var stacked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stacked);
        try mlx.check(mlx.mlx_stack_axis(&stacked, pv, 0, s));
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_take_axis(&picked, stacked, vidx, 0, s));
        out[li] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&out[li], picked, &[_]c_int{ 2, kv_h, @intCast(p_rows), hd }, 4, s));
    }
}

// ── The queued draft ──

pub const Key = struct {
    epoch: u64 = 0,
    p0: u64 = 0,
    anchor: u32 = 0,
    /// The suppress mask's buffer (`maskKey`): 0 = no mask.
    suppress: usize = 0,
    stops_hash: u64 = 0,
    max_d: usize = 0,
    tree_w: usize = 0,
    max_children: usize = 0,

    pub fn eql(a: Key, b: Key) bool {
        return a.epoch == b.epoch and a.p0 == b.p0 and a.anchor == b.anchor and a.suppress == b.suppress and
            a.stops_hash == b.stops_hash and a.max_d == b.max_d and a.tree_w == b.tree_w and a.max_children == b.max_children;
    }
};

/// A suppress mask's identity: the address of its evaluated buffer (0 = no mask, 1 = not evaluated, which no sealed
/// draft carries). A sealed draft holds its mask (`PreDraft.mask_hold`), so while it lives no other mask can have
/// that buffer.
pub fn maskKey(mask_ctx: ?*anyopaque) usize {
    const ctx = mask_ctx orelse return 0;
    const arr: Array = .{ .ctx = ctx };
    var avail = false;
    if (mlx._mlx_array_is_available(&avail, arr) != 0 or !avail) return 1;
    const p = mlx.mlx_array_data_bool(arr) orelse return 1;
    return @intFromPtr(p);
}

pub fn stopsHash(stops: []const u32) u64 {
    return std.hash.Wyhash.hash(0x5D2F, std.mem.sliceAsBytes(stops)) ^ @as(u64, stops.len);
}

pub const PreDraft = struct {
    cands: Dflash2State.DraftCandidates,
    verdict: Verdict,
    eff_drafts: usize,
    /// The round's padded rows and context plan (kept for the test seam `shadowCheck`).
    p_rows: usize = 0,
    plan: Plan = .{},
    /// Set by `seal` after the round's commit; until then the draft is not usable.
    key: Key = .{},
    sealed: bool = false,
    /// The suppress mask the draft's top-k read, kept alive so its buffer address stays its identity.
    mask_hold: Array = .{ .ctx = null },

    pub fn deinit(self: *PreDraft) void {
        self.cands.deinit();
        self.verdict.deinit();
        cmm.freeArr(&self.mask_hold);
    }
};

/// What a round must know to queue the next round's draft.
pub const Armed = struct {
    p_rows: usize,
    q_len: u32,
    eff_drafts: usize,
    max_d: usize,
    tree_w: usize,
    max_children: usize,
    window: dflash2.LazyWindow,
    plan: Plan,
};

/// The one place the overlap's conditions live. `round_tree_depth`: this round's tree depth (its padded path is
/// depth + 1 rows). `max_d`/`tree_w`: what this round passed to the tree draft, assumed for the next (`Key`).
pub fn arm(
    ds: *const Dflash2State,
    w: *const Dflash2Weights,
    round_tree_len: usize,
    round_tree_depth: usize,
    n_caps: usize,
    max_d: usize,
    tree_w: usize,
) ?Armed {
    if (!enabled()) return null;
    if (round_tree_len == 0 or round_tree_len > max_rows or n_caps != w.config.num_target_layers) return null;
    // With one target layer the context chain's `fc` input is the verify's tap itself (MLX's concatenate of one array
    // returns it), and the serial commit passes it whole, sliced or gathered, so its layout follows the round; with
    // two or more the concatenate copies, and both paths read a fresh contiguous array. The served drafter has five.
    if (n_caps < 2 and !allow_single_tap_for_test) return null;
    if (w.selector == null or dflash2.noSelectorEnabled()) return null;
    if (!dflash2.fusedAttnEnabled() and !dflash2.naxAttnEnabled()) return null;
    if (!dflash2.fusedQkvRopeEnabled() or !mlx.streamIsGpu(w.s)) return null;
    const p_rows = round_tree_depth + 1;
    if (!ds.paddedWriteFits(p_rows)) return null;
    const target_w: usize = @min(@max(tree_w, 1), max_rows);
    const eff_drafts: usize = @min(@min(dflash2.maxDraftTokens(w.config.draftCount()), max_d), target_w -| 1);
    if (eff_drafts == 0 or target_w <= 1) return null;
    const q_len: u32 = if (dflash2.causalEnabled(w.config.is_causal)) @intCast(1 + eff_drafts) else w.config.block_size;
    if (q_len > 8 and !dflash2.naxAttnEnabled()) return null;
    const rmax = @min(target_w, max_rows);
    if (p_rows > rmax) return null;
    const plan = contextPlan(w, p_rows, rmax) orelse return null;
    if (!g_engaged_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] DFlash2 overlap engaged: the next round's draft is queued behind the verify (MLX_SERVE_QWEN4_DFLASH2_OVERLAP=1)\n", .{});
    }
    return .{
        .p_rows = p_rows,
        .q_len = q_len,
        .eff_drafts = eff_drafts,
        .max_d = max_d,
        .tree_w = tree_w,
        .max_children = dflash2.treeMaxChildren(),
        .window = ds.lazyWindow(w, q_len),
        .plan = plan,
    };
}

pub const DispatchIn = struct {
    want: Array, // the verify picks (lazy)
    tokens: []const u32,
    parents: []const i32,
    stops: []const u32,
    max_accept: usize,
    vocab: usize,
    p0: u64,
    caps: []const Array, // the verify's DFlash2 taps, [1, W, hidden] each
    embed_w: Array,
    lm_head: *const h8l.LinearWeight,
    q2_head: ?*const tnx.hint8_decode.Q2G64Weight,
    suppress_mask: ?Array,
};

/// Step 2 of the round order (see the file comment). On return the verify picks and the verdict are scheduled in
/// one command buffer and everything else in the next; `ds` holds the padded rows (geometry unchanged).
pub fn dispatch(ds: *Dflash2State, w: *const Dflash2Weights, a: *const Armed, in: DispatchIn) !PreDraft {
    const s = w.s;
    var lut: [max_rows + 1]i32 = @splat(0);
    @memcpy(lut[0 .. a.p_rows + 1], a.plan.lut[0 .. a.p_rows + 1]);
    var v = try verdict(in.want, in.tokens, in.parents, in.stops, a.p_rows, a.q_len, lut[0 .. a.p_rows + 1], .{
        .max_accept = in.max_accept,
        .vocab = in.vocab,
        .p0 = in.p0,
        .head = ds.head,
        .cap = ds.cap,
        .skip = a.window.skip,
        .eff_ctx_len = a.window.eff_ctx_len,
        .kps = a.window.kps,
        .window = w.config.sliding_window,
        .mask_token = w.config.mask_token_id,
    }, s);
    errdefer v.deinit();
    asyncEval(&[_]Array{ in.want, v.info });

    const n_layers = w.layers.len;
    var rows: [16]Array = @splat(.{ .ctx = null });
    if (n_layers > rows.len) return error.Dflash2OverlapShape;
    defer for (rows[0..n_layers]) |*r| cmm.freeArr(r);
    try paddedContextRows(w, in.caps, v.path, v.vidx, &a.plan, a.p_rows, @intCast(in.p0), rows[0..n_layers], s);
    try ds.writePaddedRows(w, rows[0..n_layers], a.p_rows, s);

    const lazy: dflash2.LazyAnchor = .{
        .ids = v.ids,
        .anchor_id = v.aid,
        .pos = v.pos,
        .meta = v.meta,
        .q_len = a.q_len,
        .eff_ctx_len = a.window.eff_ctx_len,
        .kps = a.window.kps,
        .splits = a.window.splits,
    };
    var cands = try ds.draftCandidatesLazy(w, &lazy, in.embed_w, in.lm_head, in.q2_head, in.suppress_mask, a.eff_drafts);
    errdefer cands.deinit();

    var ev: [2 + 2 * 16]Array = undefined;
    ev[0] = cands.cands_flat;
    ev[1] = cands.probs;
    var n_ev: usize = 2;
    for (ds.layers) |*lkv| {
        if (n_ev + 2 > ev.len) break;
        ev[n_ev] = lkv.k_buf;
        ev[n_ev + 1] = lkv.v_buf;
        n_ev += 2;
    }
    asyncEval(ev[0..n_ev]);
    return .{ .cands = cands, .verdict = v, .eff_drafts = a.eff_drafts, .p_rows = a.p_rows, .plan = a.plan };
}

/// Step 3: the host walk must equal the GPU's. `info` was evaluated with the picks.
pub fn check(pd: *const PreDraft, walk: *const Walk) bool {
    const ip = mlx.mlx_array_data_int32(pd.verdict.info) orelse return false;
    const ok = ip[3] == 1 and ip[0] == @as(i32, @intCast(walk.path_len)) and
        ip[1] == walk.path[walk.path_len - 1] and ip[2] == @as(i32, @intCast(walk.next_token));
    if (!ok) {
        g_disabled.store(true, .monotonic);
        log.err("[qwen4_hint8] DFlash2 overlap: the GPU walk (L={d} leaf={d} anchor={d} ok={d}) differs from the host walk (L={d} leaf={d} anchor={d}); the overlap is off for this process and the commit appends serially\n", .{ ip[0], ip[1], ip[2], ip[3], walk.path_len, walk.path[walk.path_len - 1], walk.next_token });
    }
    return ok;
}

/// Step 5: the state the next round must find for this draft to be its own. A mask that is not evaluated leaves the
/// draft unsealed (it is then dropped).
pub fn seal(pd: *PreDraft, key: Key, mask_ctx: ?*anyopaque) !void {
    if (key.suppress == 1) return;
    if (mask_ctx) |ctx| pd.mask_hold = try cmm.cloneArr(.{ .ctx = ctx });
    pd.key = key;
    pd.sealed = true;
}

/// Step 6: the queued draft when `key` is the one it was sealed with; otherwise it is dropped (and freed).
pub fn take(slot_pd: *?PreDraft, key: Key) ?PreDraft {
    var pd = slot_pd.* orelse return null;
    slot_pd.* = null;
    if (pd.sealed and Key.eql(pd.key, key)) {
        const k = g_kept.fetchAdd(1, .monotonic) + 1;
        if (k % 4096 == 0) {
            log.info("[qwen4_hint8] DFlash2 overlap: {d} queued drafts used, {d} dropped\n", .{ k, g_dropped.load(.monotonic) });
        }
        return pd;
    }
    _ = g_dropped.fetchAdd(1, .monotonic);
    pd.deinit();
    return null;
}

/// Frees a slot's queued draft, if any.
pub fn drop(slot_pd: *?PreDraft) void {
    if (slot_pd.*) |*pd| {
        pd.deinit();
        slot_pd.* = null;
        _ = g_dropped.fetchAdd(1, .monotonic);
    }
}

/// The next round's tree from a taken draft: wait for its candidates and build the tree on the host.
pub fn treeOf(pd: *PreDraft, anchor_token: u32, tree_w: usize, max_children: usize, stops: []const u32) !Dflash2State.TreeResult {
    const ev = [_]Array{ pd.cands.cands_flat, pd.cands.probs };
    const vec = mlx.mlx_vector_array_new_data(&ev, ev.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    const target_w: usize = @min(@max(tree_w, 1), max_rows);
    return Dflash2State.treeFromCandidates(anchor_token, pd.cands.cands_flat, pd.cands.probs, pd.eff_drafts, pd.cands.k, target_w, max_children, stops);
}

fn asyncEval(arrs: []const Array) void {
    if (arrs.len == 0) return;
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    const rc = mlx.mlx_async_eval(vec);
    if (rc != 0) log.warn("[qwen4_hint8] mlx_async_eval returned rc={d}\n", .{rc});
}

test "mtp: greedyTreeWalk follows the first matching child, stops before a stop token, and honours max_accept" {
    // root 0 -> {1: 10, 2: 11}; 1 -> {3: 20}; 2 -> {4: 21, 5: 21}; 4 -> {6: 30}
    const toks = [_]u32{ 5, 10, 11, 20, 21, 21, 30 };
    const pars = [_]i32{ -1, 0, 0, 1, 2, 2, 4 };
    {
        const want = [_]i32{ 11, 0, 21, 0, 30, 0, 7 };
        const wk = try greedyTreeWalk(&toks, &pars, &want, &.{}, 8, 64);
        try std.testing.expectEqual(@as(usize, 4), wk.path_len);
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0, 2, 4, 6 }, wk.path[0..4]);
        try std.testing.expectEqual(@as(u32, 7), wk.next_token);
    }
    {
        const want = [_]i32{ 11, 0, 21, 0, 30, 0, 7 };
        const wk = try greedyTreeWalk(&toks, &pars, &want, &[_]u32{21}, 8, 64);
        try std.testing.expectEqual(@as(usize, 2), wk.path_len);
        try std.testing.expectEqual(@as(u32, 21), wk.next_token);
    }
    {
        const want = [_]i32{ 11, 0, 21, 0, 30, 0, 7 };
        const wk = try greedyTreeWalk(&toks, &pars, &want, &.{}, 1, 64);
        try std.testing.expectEqual(@as(usize, 2), wk.path_len);
        try std.testing.expectEqual(@as(u32, 21), wk.next_token);
    }
    {
        const want = [_]i32{ 99, 0, 0, 0, 0, 0, 0 };
        const wk = try greedyTreeWalk(&toks, &pars, &want, &.{}, 8, 128);
        try std.testing.expectEqual(@as(usize, 1), wk.path_len);
        try std.testing.expectEqual(@as(u32, 99), wk.next_token);
        try std.testing.expectError(error.MtpVerifyTokenOutOfRange, greedyTreeWalk(&toks, &pars, &want, &.{}, 8, 64));
    }
}

// ── Test fixtures ──

pub const testing_fixture = struct {
    pub fn randBf16(seed: u64, shape: []const c_int, scale: f32, s: Stream) !Array {
        var rk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk);
        try mlx.check(mlx.mlx_random_key(&rk, seed));
        const lo = mlx.mlx_array_new_float(-scale);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(scale);
        defer _ = mlx.mlx_array_free(hi);
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_random_uniform(&f, lo, hi, shape.ptr, shape.len, .float32, rk, s));
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, f, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(bf));
        return bf;
    }

    /// A Q4-G64 linear `[rows, cols]`, as the served drafter quantizes its weights at load.
    pub fn q4(seed: u64, rows: c_int, cols: c_int, scale: f32, s: Stream) !h8l.LinearWeight {
        const bf = try randBf16(seed, &[_]c_int{ rows, cols }, scale, s);
        defer _ = mlx.mlx_array_free(bf);
        var qw = try h8l.quantizeBf16ToQ4(bf, 4, 64, s);
        errdefer qw.deinit();
        const ev = [_]Array{ qw.w, qw.scales, qw.biases };
        const vec = mlx.mlx_vector_array_new_data(&ev, ev.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        return .{ .q4 = qw };
    }

    /// A DFlash2 drafter with random Q4-G64 weights for `cfg`. `context_only`: only the weights the context append
    /// reads (`fc`, `hidden_norm`, each layer's `kv_proj` and `k_norm`).
    pub fn drafter(alloc: std.mem.Allocator, cfg: dflash2.Dflash2Config, context_only: bool, seed: u64, s: Stream) !Dflash2Weights {
        const hid: c_int = @intCast(cfg.hidden_size);
        const hd: c_int = @intCast(cfg.head_dim);
        const nq: c_int = @intCast(cfg.num_attention_heads);
        const nkv: c_int = @intCast(cfg.num_key_value_heads);
        const inter: c_int = @intCast(cfg.intermediate_size);
        const n_t: c_int = @intCast(cfg.num_target_layers);
        const empty: h8l.LinearWeight = .{ .bf16 = .{ .ctx = null } };
        const layers = try alloc.alloc(dflash2.Dflash2Layer, cfg.num_hidden_layers);
        for (layers, 0..) |*ly, li| {
            const b = seed + 100 * @as(u64, li);
            ly.* = .{
                .input_layernorm = .{ .ctx = null },
                .post_attention_layernorm = .{ .ctx = null },
                .qkv_proj = empty,
                .kv_proj = try q4(b + 1, 2 * nkv * hd, hid, 0.05, s),
                .o_proj = empty,
                .q_norm = .{ .ctx = null },
                .k_norm = try randBf16(b + 2, &[_]c_int{hd}, 1.0, s),
                .gate_up_proj = empty,
                .mlp_down = empty,
            };
            if (context_only) continue;
            const gs: c_int = @intCast(cfg.conv_group_size);
            const ks: c_int = @intCast(cfg.conv_kernel_size);
            const groups = @divExact(hid, gs);
            ly.input_layernorm = try randBf16(b + 3, &[_]c_int{hid}, 1.0, s);
            ly.post_attention_layernorm = try randBf16(b + 4, &[_]c_int{hid}, 1.0, s);
            ly.qkv_proj = try q4(b + 5, (nq + 2 * nkv) * hd, hid, 0.05, s);
            ly.o_proj = try q4(b + 6, hid, nq * hd, 0.05, s);
            ly.q_norm = try randBf16(b + 7, &[_]c_int{hd}, 1.0, s);
            ly.gate_up_proj = try q4(b + 8, 2 * inter, hid, 0.05, s);
            ly.mlp_down = try q4(b + 9, hid, inter, 0.05, s);
            ly.attention_conv = .{
                .base_kernel = try randBf16(b + 10, &[_]c_int{ 2, ks, hid }, 0.15, s),
                .kernel_projection = try q4(b + 11, 2 * ks * groups, hid, 0.04, s),
            };
            ly.mlp_conv = .{
                .base_kernel = try randBf16(b + 12, &[_]c_int{ 2, ks, hid }, 0.15, s),
                .kernel_projection = try q4(b + 13, 2 * ks * groups, hid, 0.04, s),
            };
        }
        var selector: ?dflash2.CandidateSelector = null;
        if (!context_only and cfg.selector_rank > 0) {
            const rank: c_int = @intCast(cfg.selector_rank);
            const vocab: c_int = @intCast(cfg.vocab_size);
            const hp_nk = try randBf16(seed + 90, &[_]c_int{ rank, hid }, 0.05, s);
            defer _ = mlx.mlx_array_free(hp_nk);
            var hp_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hp_t);
            try mlx.check(mlx.mlx_transpose(&hp_t, hp_nk, s));
            var hp_c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&hp_c, hp_t, true, s));
            try mlx.check(mlx.mlx_array_eval(hp_c));
            selector = .{
                .hidden_projection = .{ .bf16 = hp_c },
                .predecessor_codebook = try randBf16(seed + 91, &[_]c_int{ vocab, rank }, 0.2, s),
                .successor_codebook = try randBf16(seed + 92, &[_]c_int{ vocab, rank }, 0.2, s),
            };
        }
        return .{
            .allocator = alloc,
            .config = cfg,
            .s = s,
            .fc = try q4(seed + 80, hid, n_t * hid, 0.03, s),
            .hidden_norm = try randBf16(seed + 81, &[_]c_int{hid}, 1.0, s),
            .norm = if (context_only) .{ .ctx = null } else try randBf16(seed + 82, &[_]c_int{hid}, 1.0, s),
            .layers = layers,
            .selector = selector,
            .quant_bits = 4,
        };
    }
};

pub fn bitsEqual(a: Array, b: Array, s: Stream) !bool {
    var va = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(va);
    try mlx.check(mlx.mlx_view(&va, a, .uint16, s));
    var vb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vb);
    try mlx.check(mlx.mlx_view(&vb, b, .uint16, s));
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_array_equal(&e, va, vb, false, s));
    try mlx.check(mlx.mlx_array_eval(e));
    var r = false;
    try mlx.check(mlx.mlx_array_item_bool(&r, e));
    return r;
}

pub const RowDiff = struct { count: usize = 0, first: usize = 0, last: usize = 0, len: usize = 0 };

/// Which live window rows (0 = oldest) of two rings of the same geometry differ in any layer's K or V bits.
pub fn ringRowDiff(a: *const Dflash2State, b: *const Dflash2State, s: Stream) !RowDiff {
    var d: RowDiff = .{ .len = a.ctx_len };
    if (a.ctx_len != b.ctx_len or a.layers.len != b.layers.len) return d;
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    var first_set = false;
    for (0..a.ctx_len) |row| {
        var same = true;
        for (0..a.layers.len) |li| {
            const va = try a.layerView(li, 0, s);
            defer {
                if (va.k.ctx != null) _ = mlx.mlx_array_free(va.k);
                if (va.v.ctx != null) _ = mlx.mlx_array_free(va.v);
            }
            const vb = try b.layerView(li, 0, s);
            defer {
                if (vb.k.ctx != null) _ = mlx.mlx_array_free(vb.k);
                if (vb.v.ctx != null) _ = mlx.mlx_array_free(vb.v);
            }
            if (va.k.ctx == null or vb.k.ctx == null) continue;
            const sh = mlx.getShape(va.k);
            const lo = [_]c_int{ 0, 0, @intCast(row), 0 };
            const hi = [_]c_int{ sh[0], sh[1], @intCast(row + 1), sh[3] };
            for ([_][2]Array{ .{ va.k, vb.k }, .{ va.v, vb.v } }) |pair| {
                var ra = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ra);
                try mlx.check(mlx.mlx_slice(&ra, pair[0], &lo, 4, &hi, 4, &st4, 4, s));
                var rb = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rb);
                try mlx.check(mlx.mlx_slice(&rb, pair[1], &lo, 4, &hi, 4, &st4, 4, s));
                if (!try bitsEqual(ra, rb, s)) same = false;
            }
        }
        if (!same) {
            d.count += 1;
            if (!first_set) d.first = row;
            first_set = true;
            d.last = row;
        }
    }
    return d;
}

/// The live window rows of two rings are the same bits (and the same geometry).
pub fn ringsEqual(a: *const Dflash2State, b: *const Dflash2State, s: Stream) !bool {
    if (a.absLen() != b.absLen() or a.ctx_len != b.ctx_len or a.layers.len != b.layers.len) return false;
    for (0..a.layers.len) |li| {
        const va = try a.layerView(li, 0, s);
        defer {
            if (va.k.ctx != null) _ = mlx.mlx_array_free(va.k);
            if (va.v.ctx != null) _ = mlx.mlx_array_free(va.v);
        }
        const vb = try b.layerView(li, 0, s);
        defer {
            if (vb.k.ctx != null) _ = mlx.mlx_array_free(vb.k);
            if (vb.v.ctx != null) _ = mlx.mlx_array_free(vb.v);
        }
        if ((va.k.ctx == null) != (vb.k.ctx == null)) return false;
        if (va.k.ctx == null) continue;
        if (!try bitsEqual(va.k, vb.k, s) or !try bitsEqual(va.v, vb.v, s)) return false;
    }
    return true;
}

test "gpu-q4h8: overlap verdict kernel matches the host greedy walk on 20,000 random trees" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x0D2F_7E11);
    const rnd = prng.random();
    const vocab: usize = 6;
    var deep: usize = 0;
    for (0..20_000) |it| {
        const w_n = rnd.intRangeAtMost(usize, 1, 16);
        var toks: [16]u32 = undefined;
        var pars: [16]i32 = undefined;
        var depth: [16]usize = @splat(0);
        var max_depth: usize = 0;
        for (0..w_n) |i| {
            toks[i] = rnd.uintLessThan(u32, @intCast(vocab)); // a small alphabet: duplicate sibling tokens happen
            pars[i] = if (i == 0) -1 else @intCast(rnd.uintLessThan(usize, i));
            if (i > 0) depth[i] = depth[@intCast(pars[i])] + 1;
            max_depth = @max(max_depth, depth[i]);
        }
        var want: [16]i32 = undefined;
        for (0..w_n) |i| {
            // Mostly the token of one of i's children, so walks go deep.
            var child: ?usize = null;
            for (i + 1..w_n) |c| {
                if (pars[c] == @as(i32, @intCast(i)) and (child == null or rnd.boolean())) child = c;
            }
            want[i] = if (child != null and rnd.uintLessThan(u32, 10) < 8) @intCast(toks[child.?]) else @intCast(rnd.uintLessThan(u32, @intCast(vocab)));
        }
        var stops_buf: [2]u32 = undefined;
        const n_stops = rnd.uintLessThan(usize, 3);
        for (0..n_stops) |i| stops_buf[i] = rnd.uintLessThan(u32, @intCast(vocab));
        const stops = stops_buf[0..n_stops];
        const max_accept = rnd.uintLessThan(usize, 9);
        const p_rows = max_depth + 1;
        var lut: [max_rows + 1]i32 = undefined;
        for (0..p_rows + 1) |i| lut[i] = @intCast(100 + i);
        const prm: VerdictParams = .{
            .max_accept = max_accept,
            .vocab = vocab,
            .p0 = 1000 + it,
            .head = rnd.uintLessThan(usize, 96),
            .cap = 96,
            .skip = 1,
            .eff_ctx_len = 63,
            .kps = 32,
            .window = 64,
            .mask_token = 5,
        };
        const host = try greedyTreeWalk(toks[0..w_n], pars[0..w_n], want[0..w_n], stops, max_accept, vocab);
        const want_arr = mlx.mlx_array_new_data(&want, &[_]c_int{@intCast(w_n)}, 1, .int32);
        defer _ = mlx.mlx_array_free(want_arr);
        var v = try verdict(want_arr, toks[0..w_n], pars[0..w_n], stops, p_rows, 8, lut[0 .. p_rows + 1], prm, s);
        defer v.deinit();
        const outs = [_]Array{ v.path, v.info, v.pos, v.meta, v.ids, v.aid, v.vidx };
        const vec = mlx.mlx_vector_array_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        const info = mlx.mlx_array_data_int32(v.info).?;
        const path = mlx.mlx_array_data_int32(v.path).?;
        const l = host.path_len;
        const leaf = host.path[l - 1];
        try std.testing.expectEqual(@as(i32, 1), info[3]);
        try std.testing.expectEqual(@as(i32, @intCast(l)), info[0]);
        try std.testing.expectEqual(leaf, info[1]);
        try std.testing.expectEqual(@as(i32, @intCast(host.next_token)), info[2]);
        try std.testing.expectEqualSlices(i32, host.path[0..l], path[0..l]);
        for (l..p_rows) |i| try std.testing.expectEqual(leaf, path[i]);
        try std.testing.expectEqual(@as(i32, @intCast(prm.p0 + l)), mlx.mlx_array_data_int32(v.pos).?[0]);
        const meta = mlx.mlx_array_data_int32(v.meta).?;
        try std.testing.expectEqualSlices(i32, &[_]i32{ @intCast((prm.head + l + 1) % 96), 63, 96, 32, 64 }, meta[0..5]);
        const ids = mlx.mlx_array_data_int32(v.ids).?;
        try std.testing.expectEqual(@as(i32, @intCast(host.next_token)), ids[0]);
        for (1..8) |i| try std.testing.expectEqual(@as(i32, 5), ids[i]);
        try std.testing.expectEqual(@as(i32, @intCast(host.next_token)), mlx.mlx_array_data_int32(v.aid).?[0]);
        try std.testing.expectEqual(lut[l], mlx.mlx_array_data_int32(v.vidx).?[0]);
        if (l >= 4) deep += 1;
    }
    std.debug.print("  [overlap verdict] 20000 trees: {d} walks accepted >= 3 rows\n", .{deep});
    try std.testing.expect(deep > 500);
}

test "gpu-q4h8: overlap padded context rows equal the serial append for every L <= P <= 8 at the drafter's shapes" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const prev_ov = dflash2.setOverlapOverrideForTest(2);
    defer _ = dflash2.setOverlapOverrideForTest(prev_ov);
    resetCalibrationForTest();
    defer resetCalibrationForTest();

    // The served drafter's context shapes: fc [2048, 5 x 2048], kv_proj [512, 2048] x 5 layers, Q4-G64.
    // A 256-row window: its ring is 288 rows (256 + the 32-row gap), so 64 rounds wrap it.
    var cfg: dflash2.Dflash2Config = .{ .sliding_window = 256 };
    cfg.num_target_layers = 5;
    var w = try testing_fixture.drafter(alloc, cfg, true, 0x0D2F_C000, s);
    defer w.deinit();
    const hid: c_int = @intCast(cfg.hidden_size);
    const n_caps = cfg.num_target_layers;
    const w_rows: usize = 8;

    var seed_caps: [5]Array = undefined;
    for (0..n_caps) |ci| seed_caps[ci] = try testing_fixture.randBf16(0x0D2F_C100 + ci, &[_]c_int{ 1, 256, hid }, 2.0, s);
    defer for (seed_caps[0..n_caps]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var mismatches: usize = 0;
    var cases: usize = 0;
    for (1..w_rows + 1) |p_rows| {
        const plan = contextPlan(&w, p_rows, w_rows) orelse return error.CalibrationFailed;
        var serial = try Dflash2State.init(alloc, &w);
        defer serial.deinit();
        var padded = try Dflash2State.init(alloc, &w);
        defer padded.deinit();
        try serial.appendContext(&w, seed_caps[0..n_caps], 0);
        try padded.appendContext(&w, seed_caps[0..n_caps], 0);
        // 64 rounds: every L in 1..P, and the writes wrap the ring.
        for (0..64) |step| {
            const l = 1 + step % p_rows;
            var caps: [5]Array = undefined;
            for (0..n_caps) |ci| caps[ci] = try testing_fixture.randBf16(0x0D2F_D000 + 1000 * p_rows + 10 * step + ci, &[_]c_int{ 1, @intCast(w_rows), hid }, 2.0, s);
            defer for (caps[0..n_caps]) |a| {
                _ = mlx.mlx_array_free(a);
            };
            var path_v: [max_rows]i32 = undefined;
            for (0..p_rows) |i| path_v[i] = @intCast((i * 3 + step) % w_rows);
            for (l..p_rows) |i| path_v[i] = path_v[l - 1];
            const first_pos = serial.absLen();

            // The serial commit: the accepted rows gathered, M = L.
            const idx_l = mlx.mlx_array_new_data(&path_v, &[_]c_int{@intCast(l)}, 1, .int32);
            defer _ = mlx.mlx_array_free(idx_l);
            var kept: [5]Array = undefined;
            for (0..n_caps) |ci| {
                kept[ci] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_take_axis(&kept[ci], caps[ci], idx_l, 1, s));
            }
            defer for (kept[0..n_caps]) |a| {
                _ = mlx.mlx_array_free(a);
            };
            try serial.appendContext(&w, kept[0..n_caps], first_pos);

            // The overlap: P padded rows, the class for L, then the advance by L.
            const path_arr = mlx.mlx_array_new_data(&path_v, &[_]c_int{@intCast(p_rows)}, 1, .int32);
            defer _ = mlx.mlx_array_free(path_arr);
            const vi: i32 = plan.lut[l];
            const vidx = mlx.mlx_array_new_data(&vi, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(vidx);
            var rows: [5]Array = @splat(.{ .ctx = null });
            defer for (&rows) |*r| cmm.freeArr(r);
            try paddedContextRows(&w, caps[0..n_caps], path_arr, vidx, &plan, p_rows, first_pos, rows[0..w.layers.len], s);
            try std.testing.expect(padded.paddedWriteFits(p_rows));
            try padded.writePaddedRows(&w, rows[0..w.layers.len], p_rows, s);
            padded.advancePadded(l);

            cases += 1;
            if (!try ringsEqual(&serial, &padded, s)) {
                mismatches += 1;
                std.debug.print("  [overlap context rows] P={d} L={d} step={d}: the live windows differ\n", .{ p_rows, l, step });
                // Resynchronize so later steps test their own rows.
                padded.deinit();
                padded = try Dflash2State.init(alloc, &w);
                try padded.appendContext(&w, seed_caps[0..n_caps], 0);
                serial.deinit();
                serial = try Dflash2State.init(alloc, &w);
                try serial.appendContext(&w, seed_caps[0..n_caps], 0);
            }
        }
    }
    std.debug.print("  [overlap context rows] {d} cases, {d} with different rows\n", .{ cases, mismatches });
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}
