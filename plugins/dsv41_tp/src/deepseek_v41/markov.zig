//! Solo DSpark chain on the two Flash vocabulary shards. Preserve the
//! plugin's three floats per position and rank zero's confidence logit.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const model = @import("deepseek_v41.zig");
const A = mlx.mlx_array;
const Scope = model.Scope;
const Kernel = mlx.mlx_fast_metal_kernel;
const header = @embedFile("kernels/markov_header.metal");
const nt = 1010;
const rank = 256;
const width = 5120;
const vocab = 64640;
const positions = 5;

fn shape(a: A, dims: []const c_int, dt: mlx.mlx_dtype) bool {
    return mlx.mlx_array_dtype(a) == dt and std.mem.eql(c_int, mlx.getShape(a), dims);
}

// A 16-bit activation times a BF16 weight is exact in f32. Decline
// other confidence heads before starting the first collective.
fn bf16Weights(cw: A) !bool {
    try mlx.check(mlx.mlx_array_eval(cw));
    const data = mlx.mlx_array_data_float32(cw) orelse return error.NoData;
    for (data[0 .. width + rank]) |w| {
        if (@as(u32, @bitCast(w)) & 0xffff != 0 or !std.math.isFinite(w)) return false;
    }
    return true;
}

pub const Kernels = struct {
    step: Kernel,
    best: Kernel,
    picks: Kernel,

    pub fn init(m: *const model.Dsv41Model) !?Kernels {
        const d = &(m.dspark orelse return null);
        const part = &m.head_part;
        const h = &d.heads;
        if (!mlx.streamIsGpu(m.s) or m.act != .bfloat16 or m.cfg.hidden_size != width or d.block != positions or
            part.size != 2 or part.rows != vocab or part.hi - part.lo != vocab or (part.lo != 0 and part.lo != vocab) or
            !shape(h.embed, &.{ 2 * vocab, rank }, .bfloat16) or !shape(h.head, &.{ vocab, rank }, .bfloat16) or
            !shape(h.conf, &.{ 1, width + rank }, .float32) or !try bf16Weights(h.conf)) return null;

        const step = try model.buildKernel("dsv41tp_markov_step", &.{ "lg", "emb", "mh", "t1", "gin" }, &.{"pout"}, @embedFile("kernels/markov_step.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(step);
        const best = try model.buildKernel("dsv41tp_markov_best", &.{ "pin", "hout", "emb", "cw" }, &.{"best"}, @embedFile("kernels/markov_best.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(best);
        const picks = try model.buildKernel("dsv41tp_markov_picks", &.{ "g0", "g1", "g2", "g3", "g4" }, &.{"out"}, @embedFile("kernels/markov_picks.metal"), header);
        return .{ .step = step, .best = best, .picks = picks };
    }

    pub fn deinit(k: *Kernels) void {
        for ([_]Kernel{ k.step, k.best, k.picks }) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
    }

    pub fn chain(k: *const Kernels, sc: *Scope, m: *const model.Dsv41Model, logits: A, h: A, first: A, gather: *const fn (A) anyerror!A) !A {
        const hd = &m.dspark.?.heads;
        var winners: [positions]A = undefined;
        // A placeholder for the previous gather at position zero, never read.
        var prev = hd.conf;
        for (&winners, 0..) |*out, i| {
            const pairs = try launch(sc, k.step, &.{ logits, hd.embed, hd.head, first, prev }, &.{nt * 2 + 1}, .uint32, nt, 256, &.{ .{ "V", vocab }, .{ "R", rank }, .{ "NT", nt }, .{ "K", i } });
            const mine = try launch(sc, k.best, &.{ pairs, h, hd.embed, hd.conf }, &.{ 1, 3 }, .float32, 1, 512, &.{ .{ "D", width }, .{ "R", rank }, .{ "NT", nt }, .{ "K", i }, .{ "LO", m.head_part.lo } });
            prev = try sc.keep(try gather(mine));
            out.* = prev;
        }
        return launch(sc, k.picks, &winners, &.{ 1, 2 * positions }, .float32, 1, 32, &.{});
    }
};

const Arg = struct { [*:0]const u8, usize };

fn launch(sc: *Scope, k: Kernel, inputs: []const A, dims: []const c_int, dt: mlx.mlx_dtype, groups: c_int, threads: c_int, args: []const Arg) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, dims.ptr, dims.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, groups * threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    for (args) |arg| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, arg[0], @intCast(arg[1])));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}
