//! A solo draft's weighted and unweighted SwiGLU. The sigmoid table and
//! reduction order follow mlx-serve 60ae12c3, adapted to plugin-owned kernels.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const model = @import("deepseek_v41.zig");
const A = mlx.mlx_array;
const Scope = model.Scope;
fn ci(v: usize) c_int {
    return @intCast(v);
}
fn dim(x: A, i: usize) usize {
    return @intCast(mlx.getShape(x)[i]);
}
pub const Activation = struct {
    kernel: mlx.mlx_fast_metal_kernel,
    sig: A,
    lim: A,

    pub fn init(gpa: std.mem.Allocator, m: *const model.Dsv41Model) !?Activation {
        const limit = m.cfg.dsv4_swiglu_limit;
        if (!mlx.streamIsGpu(m.s) or m.act != .bfloat16 or m.dspark == null or !std.math.isFinite(limit) or !(limit > 0) or @as(u32, @bitCast(limit)) & 0xffff != 0) return null;
        const k = try model.buildKernel("dsv41tp_moe_act_rows", &.{ "y", "wts", "sig", "lim" }, &.{"out"}, @embedFile("kernels/moe_act_rows.metal"), "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(k);
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const bits = try sc.astype(try sc.arange(0, 65536), .uint16);
        const sig = try sc.sigmoid(try sc.astype(try sc.view(bits, .bfloat16), .float32));
        const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32));
        try model.evalAll(&.{ sig, lim });
        // Compile both weight modes on local inputs before the first round.
        // Fall back to the original chain if their words differ on this GPU.
        const probe: Activation = .{ .kernel = k, .sig = sig, .lim = lim };
        const stages = m.dspark.?.stages;
        if (stages.len == 0 or stages[0].experts.gu == null or stages[0].shared_gu == null) {
            _ = mlx.mlx_fast_metal_kernel_free(k);
            return null;
        }
        const widths = [_]usize{ dim(stages[0].experts.gu.?.w, 1), dim(stages[0].shared_gu.?.w, 0) };
        for (widths, 0..) |cols, i| {
            const rows = if (i == 0) 5 * stages[0].top_k else 5;
            if (!try probe.agrees(&sc, rows, cols, limit, i == 0)) {
                _ = mlx.mlx_fast_metal_kernel_free(k);
                return null;
            }
        }
        return .{ .kernel = k, .sig = sc.out(sig), .lim = sc.out(lim) };
    }
    pub fn deinit(a: *Activation) void {
        _ = mlx.mlx_fast_metal_kernel_free(a.kernel);
        _ = mlx.mlx_array_free(a.sig);
        _ = mlx.mlx_array_free(a.lim);
    }

    fn agrees(a: *const Activation, sc: *Scope, rows: usize, cols: usize, limit: f32, weighted: bool) !bool {
        const raw = try sc.reshape(try sc.arange(0, rows * cols), &.{ ci(rows), ci(cols) });
        const wave = try sc.op1(mlx.mlx_sin, try sc.astype(raw, .float32));
        const y = try sc.astype(try sc.mul(wave, try sc.f(2 * limit)), .bfloat16);
        const w = if (weighted) try sc.mul(try sc.ones(&.{ ci(rows), 1 }, .float32), try sc.f(0.37)) else null;
        const got = try a.apply(sc, y, w) orelse return false;
        const z = try model.clampedSwiglu(sc, try sc.slice(y, 1, 0, cols / 2), try sc.slice(y, 1, cols / 2, cols), limit);
        const ref = try sc.astype(if (w) |v| try sc.mul(z, v) else z, .bfloat16);
        try model.evalAll(&.{ ref, got });
        const want = mlx.mlx_array_data_uint8(ref) orelse return error.NoData;
        const have = mlx.mlx_array_data_uint8(got) orelse return error.NoData;
        return std.mem.eql(u8, want[0 .. rows * cols], have[0 .. rows * cols]);
    }

    fn apply(a: *const Activation, sc: *Scope, y: A, weights: ?A) !?A {
        if (mlx.mlx_array_dtype(y) != .bfloat16) return null;
        const n2 = dim(y, mlx.getShape(y).len - 1);
        if (n2 == 0 or n2 % 2 != 0) return null;
        const rows = mlx.mlx_array_size(y) / n2;
        if (rows == 0) return null;
        const w = if (weights) |x| try sc.reshape(try sc.astype(x, .float32), &.{ci(rows)}) else a.sig;
        return try launchActRows(sc, a.kernel, try sc.reshape(y, &.{ ci(rows), ci(n2) }), w, a.sig, a.lim, rows, n2 / 2, weights != null);
    }

    pub fn partial(a: *const Activation, sc: *Scope, ly: *const model.Layer, x: A, idx: A, wts: A) !?A {
        const e = &ly.experts;
        const gu = if (e.gu) |*v| v else return null;
        const shared = if (ly.shared_gu) |*v| v else return null;
        const n = dim(x, 0);
        if (n != 5) return null;
        const k = dim(idx, 1);
        const d = dim(x, 1);
        const none: A = .{ .ctx = null };
        const ids = try sc.astype(idx, .uint32);
        const xe = try sc.reshape(x, &.{ ci(n), 1, 1, ci(d) });
        const act = try a.apply(sc, try model.gatherMm(sc, xe, gu, none, ids, false), wts) orelse return null;
        const dn = try model.gatherMm(sc, try sc.reshape(act, &.{ ci(n), ci(k), 1, -1 }), &e.down, none, ids, false);
        const routed = try sc.sum(try sc.astype(try sc.reshape(dn, &.{ ci(n), ci(k), ci(d) }), .float32), 1, false);
        const sh = try a.apply(sc, try shared.apply(sc, x), null) orelse return null;
        const out = try ly.shared[2].apply(sc, sh);
        return try sc.add(routed, try sc.astype(out, .float32));
    }
};

// copied_from: mlx-serve src/plugins/deepseek_v41/deepseek_v41.zig at 60ae12c3.
fn launchActRows(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, y: A, w: A, sig: A, lim: A, R: usize, N: usize, weighted: bool) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(R), ci(N) }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(@min(N, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(N)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W", @intFromBool(weighted)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ y, w, sig, lim }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
