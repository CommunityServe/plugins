//! BigVGAN vocoder (stage 8): the 22 kHz mel becomes the waveform.
//! Port of `bigvgan_v2.py` + `activations.py`.

const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const config = @import("config.zig");
const weights_mod = @import("mlx_serve").weights.load;
const common = @import("common.zig");

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = mlx_scope.Scope;
const Weights = weights_mod.Weights;
const key = common.key;
const expandDims = common.expandDims;
const none = common.none;

/// Polyphase interpolation (ratio 2, 12 taps; the edge pad and crop folded into the index math) and Snakeβ in
/// one kernel. `x` is NCL f32 (B, C, L); `alpha` is exp(alpha_logscale) and `beta` is 1/(exp(beta)+1e-9), one
/// per channel; `uf` holds the 12 taps. `out` is (B, C, 2L).
const up_snake_source = @embedFile("kernels/alias_free_up_snake.metal");

/// The matching FIR decimation (ratio 2, 12 taps, the asymmetric 5/6 edge pad in the index math). `x` is NCL
/// f32 (B, C, 2L); `out` is (B, C, L).
const down_source = @embedFile("kernels/alias_free_down.metal");

fn newMetalKernel(name: [*:0]const u8, comptime inputs: []const [*:0]const u8, comptime outputs: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, "", true, false);
    if (k.ctx == null) {
        log.err("[indextts] bigvgan: mlx-c refused the {s} kernel\n", .{name});
        return error.MetalKernelRefused;
    }
    return k;
}

/// Runs `kernel` on `inputs` (MLX evaluates them first) and returns its one output as a handle the caller owns.
fn metalApply(sc: *Scope, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config) !Array {
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel, in_vec, cfg, sc.s));
    var out = mlx.mlx_array_new();
    errdefer common.freeArr(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

fn prepareSnake(o: *common.Owned, sn: *Snake, s: S) !void {
    var sc = Scope.init(o.alloc, s);
    defer sc.deinit();
    const ea = try sc.exp(sn.alpha);
    const einv = try sc.div(try sc.scalarLike(sn.beta, 1), try sc.addS(try sc.exp(sn.beta), 1e-9));
    try mlx.check(mlx.mlx_array_eval(ea));
    try mlx.check(mlx.mlx_array_eval(einv));
    const ea_h = sc.out(ea);
    errdefer common.freeArr(ea_h);
    try o.take(ea_h);
    const einv_h = sc.out(einv);
    try o.take(einv_h);
    sn.ea = ea_h;
    sn.einv = einv_h;
}

/// The resblock dilations (AMPBlock1 `dilations=[1, 3, 5]`), indexed per convs1 slot;
/// convs2 slots use a fixed dilation of 1 (bigvgan_v2.py:98-111).
const dilations = [3]u32{ 1, 3, 5 };

/// get_padding(kernel_size, dilation), bigvgan_v2.py.
fn convPad(kernel: u32, dilation: u32) u32 {
    return (kernel * dilation - dilation) / 2;
}

/// UpSample1d/DownSample1d geometry at ratio 2 for a filter of `k` taps: the ops path's pads and crop
/// (activations.py UpSample1d.__call__ and DownSample1d.__call__). The down pad is asymmetric, 5 left and
/// 6 right at k = 12.
const CropGeometry = struct { up_pad: u32 = 0, up_pad_left: u32 = 0, up_pad_right: u32 = 0, down_pad_left: u32 = 0, down_pad_right: u32 = 0 };

fn cropGeometry(k: u32) CropGeometry {
    const pad = k / 2 - 1;
    return .{ .up_pad = pad, .up_pad_left = pad * 2 + (k - 2) / 2, .up_pad_right = pad * 2 + (k - 2 + 1) / 2, .down_pad_left = k / 2 - 1, .down_pad_right = k / 2 };
}

/// Modified Bessel I₀ by its power series (np.i0's definition).
fn besselI0(x: f64) f64 {
    var sum: f64 = 1.0;
    var term: f64 = 1.0;
    var k: u32 = 1;
    while (k < 60) : (k += 1) {
        term *= (x / 2.0) / @as(f64, @floatFromInt(k));
        sum += term * term;
    }
    return sum;
}

fn sinc(x: f64) f64 {
    if (x == 0) return 1.0;
    return @sin(std.math.pi * x) / (std.math.pi * x);
}

/// activations.py kaiser_sinc_filter1d(cutoff, half_width, kernel_size) fills `out` (kernel_size f32, sums to 1).
pub fn kaiserSinc(cutoff: f64, half_width: f64, out: []f32) void {
    const k = out.len;
    const even = k % 2 == 0;
    const half_size = k / 2;
    const delta_f = 4 * half_width;
    const a = 2.285 * @as(f64, @floatFromInt(half_size - 1)) * std.math.pi * delta_f + 7.95;
    const beta: f64 = if (a > 50)
        0.1102 * (a - 8.7)
    else if (a >= 21)
        0.5842 * std.math.pow(f64, a - 21, 0.4) + 0.07886 * (a - 21)
    else
        0;
    // np.kaiser(k, beta): i0(β·√(1-t²))/i0(β) over t = 2n/(k-1) − 1.
    const denom = besselI0(beta);
    var win: [64]f64 = undefined;
    for (0..k) |n| {
        const t = 2.0 * @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(k - 1)) - 1.0;
        win[n] = besselI0(beta * @sqrt(@max(0.0, 1.0 - t * t))) / denom;
    }
    var sum: f64 = 0;
    for (0..k) |i| {
        const x: f64 = if (even)
            @as(f64, @floatFromInt(@as(i64, @intCast(i)) - @as(i64, @intCast(half_size)))) + 0.5
        else
            @as(f64, @floatFromInt(i)) - @as(f64, @floatFromInt(half_size));
        const v = 2 * cutoff * win[i] * sinc(2 * cutoff * x);
        out[i] = @floatCast(v);
        sum += v;
    }
    for (out) |*v| v.* = @floatCast(@as(f64, @floatCast(v.*)) / sum);
}

const Layer = struct { w: Array = none, b: Array = none };

const Snake = struct { alpha: Array = none, beta: Array = none, ea: Array = none, einv: Array = none };

/// One AMPBlock1 (bigvgan_v2.py:81-133): the stage's three resblocks carry kernel sizes
/// (3,7,11) from `resblock_kernel_sizes`; every convs1.{j} uses dilation (1,3,5)[j] and every
/// convs2.{j} uses fixed dilation 1 (the kernels are constant within a block, so the tensor
/// shapes alone cannot distinguish this from a per-block dilation; the reference code decides).
const ResBlock = struct {
    c1: []Layer = &.{},
    c2: []Layer = &.{},
    acts: []Snake = &.{},
};

const Stage = struct {
    up: Layer = .{},
    stride: u32 = 0,
    pad: u32 = 0,
    blocks: []ResBlock = &.{},
};

pub const BigVGAN = struct {
    cfg: *const config.Config,
    alloc: std.mem.Allocator,
    o: common.Owned,

    conv_pre: Layer = .{},
    stages: []Stage = &.{},
    post: Snake = .{},
    conv_post_w: Array = none,
    conv_post_b: Array = none,
    up_filter: Array = none,
    down_filter: Array = none,
    crop: CropGeometry = .{},
    up_kernel: mlx.mlx_fast_metal_kernel = .{},
    down_kernel: mlx.mlx_fast_metal_kernel = .{},

    fn release(self: *BigVGAN) void {
        self.o.deinit();
        for (self.stages) |*st| {
            for (st.blocks) |*b| {
                if (b.c1.len > 0) self.alloc.free(b.c1);
                if (b.c2.len > 0) self.alloc.free(b.c2);
                if (b.acts.len > 0) self.alloc.free(b.acts);
            }
            if (st.blocks.len > 0) self.alloc.free(st.blocks);
        }
        if (self.stages.len > 0) self.alloc.free(self.stages);
        if (self.up_kernel.ctx != null) _ = mlx.mlx_fast_metal_kernel_free(self.up_kernel);
        if (self.down_kernel.ctx != null) _ = mlx.mlx_fast_metal_kernel_free(self.down_kernel);
        self.* = .{ .cfg = self.cfg, .alloc = self.alloc, .o = self.o };
    }

    /// Loads conv_pre, the `ups` convs, every resblock's convs + Snakeβ tables and conv_post from the pack's
    /// `bigvgan.safetensors` view, upcast to f32, and builds the Kaiser filters on the host at load. Channel
    /// widths come from the tensors. The upsample strides are this file's port of bigvgan_v2.py (their
    /// product is the hop 256, validated against `cfg.mel_hop`).
    pub fn load(alloc: std.mem.Allocator, w: *const Weights, s: S, cfg: *const config.Config) !BigVGAN {
        var self = BigVGAN{ .cfg = cfg, .alloc = alloc, .o = .{ .tag = "bigvgan", .alloc = alloc } };
        errdefer self.release();
        const o = &self.o;

        var kb: [80]u8 = undefined;

        self.conv_pre.w = try o.ownF32(w, "conv_pre.weight", s);
        {
            const sh = mlx.getShape(self.conv_pre.w);
            if (sh.len != 3 or sh[2] != @as(c_int, @intCast(cfg.mel_bands)) or sh[0] <= 0 or sh[1] != 7) {
                return o.refuseShape("conv_pre.weight", sh);
            }
        }
        const init_ch: u64 = @intCast(mlx.getShape(self.conv_pre.w)[0]);
        self.conv_pre.b = try o.ownF32Shaped(w, "conv_pre.bias", &.{init_ch}, s);

        var n_stages: u32 = 0;
        while (n_stages < 16) : (n_stages += 1) {
            if (w.get(key(&kb, "ups.{d}.weight", .{n_stages})) == null) break;
        }
        if (n_stages == 0) {
            log.err("[indextts] bigvgan: no ups tensors, refusing\n", .{});
            return error.UnsupportedIndexttsGeometry;
        }
        self.stages = try alloc.alloc(Stage, n_stages);
        for (self.stages) |*st| st.* = .{};

        var ch = init_ch;
        var hop: u64 = 1;
        var resblock_base: u32 = 0;
        for (0..n_stages) |si| {
            const st = &self.stages[si];
            const uwk = key(&kb, "ups.{d}.weight", .{si});
            const uw = w.get(uwk) orelse {
                log.err("[indextts] bigvgan: MISSING WEIGHT {s}\n", .{uwk});
                return error.MissingIndexttsWeight;
            };
            const sh = mlx.getShape(uw);
            if (sh.len != 3 or sh[0] <= 0 or sh[2] != @as(c_int, @intCast(ch)) or sh[1] <= 0) {
                return o.refuseShape(uwk, sh);
            }
            const k = @as(u64, @intCast(sh[1]));
            const out_ch: u64 = @intCast(sh[0]);
            // The published `ups` convs share one rule: kernel = 2×stride, pad = (kernel − stride)/2, and
            // each input width is twice its output width.
            if (k % 2 != 0 or out_ch * 2 != ch) return o.refuseShape(uwk, sh);
            st.stride = @intCast(k / 2);
            st.pad = @intCast((k - st.stride) / 2);
            hop *= st.stride;
            st.up.w = try o.ownF32(w, uwk, s);
            st.up.b = try o.ownF32Shaped(w, key(&kb, "ups.{d}.bias", .{si}), &.{out_ch}, s);

            const oc: c_int = @intCast(out_ch);
            var n_blocks: u32 = 0;
            while (n_blocks < 64) : (n_blocks += 1) {
                const bw = w.get(key(&kb, "resblocks.{d}.convs1.0.weight", .{resblock_base + n_blocks})) orelse break;
                const bsh = mlx.getShape(bw);
                if (bsh.len != 3 or bsh[0] != oc) break;
            }
            if (n_blocks == 0) {
                log.err("[indextts] bigvgan: ups.{d} has no resblocks, refusing\n", .{si});
                return error.UnsupportedIndexttsGeometry;
            }
            st.blocks = try alloc.alloc(ResBlock, n_blocks);
            for (st.blocks) |*b| b.* = .{};

            for (0..n_blocks) |bi| {
                const b = &st.blocks[bi];
                const bidx = resblock_base + bi;
                var nj: u32 = 0;
                while (nj < dilations.len) : (nj += 1) {
                    if (w.get(key(&kb, "resblocks.{d}.convs1.{d}.weight", .{ bidx, nj })) == null) break;
                }
                if (nj == 0) {
                    log.err("[indextts] bigvgan: MISSING resblocks.{d}.convs1.*\n", .{bidx});
                    return error.MissingIndexttsWeight;
                }
                const bkey = key(&kb, "resblocks.{d}.convs1.0.weight", .{bidx});
                const kernel: u32 = @intCast(mlx.getShape(w.get(bkey).?)[1]);
                b.c1 = try alloc.alloc(Layer, nj);
                b.c2 = try alloc.alloc(Layer, nj);
                b.acts = try alloc.alloc(Snake, nj * 2);
                for (0..nj) |j| {
                    b.c1[j] = .{
                        .w = try o.ownF32(w, key(&kb, "resblocks.{d}.convs1.{d}.weight", .{ bidx, j }), s),
                        .b = try o.ownF32(w, key(&kb, "resblocks.{d}.convs1.{d}.bias", .{ bidx, j }), s),
                    };
                    try o.check(b.c1[j].w, key(&kb, "resblocks.{d}.convs1.{d}.weight", .{ bidx, j }), &.{ out_ch, kernel, out_ch });
                    try o.check(b.c1[j].b, key(&kb, "resblocks.{d}.convs1.{d}.bias", .{ bidx, j }), &.{out_ch});
                    b.c2[j] = .{
                        .w = try o.ownF32(w, key(&kb, "resblocks.{d}.convs2.{d}.weight", .{ bidx, j }), s),
                        .b = try o.ownF32(w, key(&kb, "resblocks.{d}.convs2.{d}.bias", .{ bidx, j }), s),
                    };
                    try o.check(b.c2[j].w, key(&kb, "resblocks.{d}.convs2.{d}.weight", .{ bidx, j }), &.{ out_ch, kernel, out_ch });
                    try o.check(b.c2[j].b, key(&kb, "resblocks.{d}.convs2.{d}.bias", .{ bidx, j }), &.{out_ch});
                    inline for (.{ 0, 1 }) |half| {
                        const ai = j * 2 + half;
                        b.acts[ai] = .{
                            .alpha = try o.ownF32(w, key(&kb, "resblocks.{d}.activations.{d}.act.alpha", .{ bidx, ai }), s),
                            .beta = try o.ownF32(w, key(&kb, "resblocks.{d}.activations.{d}.act.beta", .{ bidx, ai }), s),
                        };
                        try o.check(b.acts[ai].alpha, key(&kb, "resblocks.{d}.activations.{d}.act.alpha", .{ bidx, ai }), &.{out_ch});
                        try o.check(b.acts[ai].beta, key(&kb, "resblocks.{d}.activations.{d}.act.beta", .{ bidx, ai }), &.{out_ch});
                        try prepareSnake(o, &b.acts[ai], s);
                    }
                }
            }
            resblock_base += n_blocks;
            ch = out_ch;
        }
        if (hop != cfg.mel_hop) {
            log.err("[indextts] bigvgan: upsample product {d} != mel hop {d}, refusing\n", .{ hop, cfg.mel_hop });
            return error.UnsupportedIndexttsGeometry;
        }

        self.post.alpha = try o.ownF32(w, "activation_post.act.alpha", s);
        self.post.beta = try o.ownF32(w, "activation_post.act.beta", s);
        try o.check(self.post.alpha, "activation_post.act.alpha", &.{ch});
        try o.check(self.post.beta, "activation_post.act.beta", &.{ch});
        try prepareSnake(o, &self.post, s);
        self.conv_post_w = try o.ownF32Shaped(w, "conv_post.weight", &.{ 1, 7, ch }, s);
        // use_bias_at_final is false in the reference config, so the pack has no bias tensor here. This port
        // takes one if a pack ships it.
        if (w.get("conv_post.bias") != null) {
            self.conv_post_b = try o.ownF32Shaped(w, "conv_post.bias", &.{1}, s);
        }

        const resample_ratio: usize = 2;
        const filter_taps: usize = (6 * resample_ratio / 2) * 2;
        // mlx_array_new_data copies its buffer, so the taps stay on the stack.
        var up_taps: [filter_taps]f32 = undefined;
        var down_taps: [filter_taps]f32 = undefined;
        kaiserSinc(0.5 / 2.0, 0.6 / 2.0, &up_taps);
        @memcpy(&down_taps, &up_taps);
        const fsh = [_]c_int{ 1, @intCast(filter_taps), 1 };
        self.up_filter = mlx.mlx_array_new_data(&up_taps, &fsh, 3, .float32);
        try o.take(self.up_filter);
        self.down_filter = mlx.mlx_array_new_data(&down_taps, &fsh, 3, .float32);
        try o.take(self.down_filter);
        if (self.up_filter.ctx == null or self.down_filter.ctx == null) return error.MlxFailure;
        self.crop = cropGeometry(@intCast(filter_taps));
        if (mlx.streamIsGpu(s)) {
            self.up_kernel = try newMetalKernel("indextts_alias_up_snake_fp32", &.{ "x", "alpha", "beta", "uf" }, &.{"out"}, up_snake_source);
            self.down_kernel = try newMetalKernel("indextts_alias_down_fp32", &.{ "x", "df" }, &.{"out"}, down_source);
        }
        return self;
    }

    pub fn deinit(self: *BigVGAN) void {
        self.release();
        self.* = undefined;
    }

    /// Activation1d.__call__ (activations.py), NCL in/out. On a stream that runs Metal kernels, one
    /// kernel interpolates ×2 and applies Snakeβ and the other decimates. The (B, C, 2L) intermediate is
    /// freed as soon as the second kernel has read it. Any other stream (the conformance fixture's) runs
    /// the ops path.
    fn act1d(self: *BigVGAN, sc: *Scope, sn: *const Snake, x: Array) !Array {
        if (self.up_kernel.ctx != null and mlx.streamIsGpu(sc.s)) return self.act1dMetal(sc, sn, x);
        var y = try self.upsample(sc, x);
        y = try snakebeta(sc, sn, y);
        return self.downsample(sc, y);
    }

    fn act1dMetal(self: *BigVGAN, sc: *Scope, sn: *const Snake, x: Array) !Array {
        const sh = mlx.getShape(x);
        const two_l = 2 * sh[2];
        const up_cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(up_cfg);
        const up_shape = [_]c_int{ sh[0], sh[1], two_l };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(up_cfg, &up_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(up_cfg, sh[0] * sh[1] * two_l, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(up_cfg, 256, 1, 1));
        const up_ins = [_]mlx.mlx_array{ x, sn.ea, sn.einv, self.up_filter };
        const up = try metalApply(sc, self.up_kernel, &up_ins, up_cfg);
        defer common.freeArr(up);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, sh[0] * sh[1] * sh[2], 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        const ins = [_]mlx.mlx_array{ up, self.down_filter };
        return sc.keep(try metalApply(sc, self.down_kernel, &ins, cfg));
    }

    /// Edge (replicate) pad on the time axis of an NCL tensor, activations.py mx.pad(mode="edge").
    fn padEdge(sc: *Scope, x: Array, lo: i32, hi: i32) !Array {
        var o = mlx.mlx_array_new();
        const v = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(v);
        return sc.res(mlx.mlx_pad(&o, x, &[_]c_int{2}, 1, &[_]c_int{lo}, 1, &[_]c_int{hi}, 1, v, "edge", sc.s), &o);
    }

    fn depthwiseConv(sc: *Scope, x_nlc: Array, filter: Array, c: c_int, stride: c_int) !Array {
        const sh = mlx.getShape(filter);
        return common.conv1dGroups(sc, x_nlc, try sc.broadcast(filter, &.{ c, sh[1], 1 }), stride, 0, c);
    }

    /// The up path's depthwise TRANSPOSED conv (activations.py:158 mx.conv_transpose1d); groups = C.
    fn depthwiseConvT(sc: *Scope, x_nlc: Array, filter: Array, c: c_int, stride: c_int) !Array {
        const sh = mlx.getShape(filter);
        const fw = try sc.broadcast(filter, &.{ c, sh[1], 1 });
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_conv_transpose1d(&o, x_nlc, fw, stride, 0, 1, 0, c, sc.s), &o);
    }

    /// UpSample1d.__call__ (activations.py:141-173): edge pad, depthwise transposed conv ×ratio, crop
    /// [pad_left : -pad_right]. NCL in/out.
    fn upsample(self: *BigVGAN, sc: *Scope, x: Array) !Array {
        const c = mlx.getShape(x)[1];
        var y = try padEdge(sc, x, @intCast(self.crop.up_pad), @intCast(self.crop.up_pad));
        y = try sc.transpose(y, &.{ 0, 2, 1 });
        y = try depthwiseConvT(sc, y, self.up_filter, c, 2);
        y = try sc.transpose(y, &.{ 0, 2, 1 });
        y = try sc.mulS(y, 2);
        const len = mlx.getShape(y)[2];
        return sc.slice(y, 2, @intCast(self.crop.up_pad_left), @intCast(@as(i64, len) - @as(i64, @intCast(self.crop.up_pad_right))));
    }

    /// DownSample1d.__call__ (activations.py:203-224): asymmetric edge pad, depthwise strided conv.
    fn downsample(self: *BigVGAN, sc: *Scope, x: Array) !Array {
        const c = mlx.getShape(x)[1];
        var y = try padEdge(sc, x, @intCast(self.crop.down_pad_left), @intCast(self.crop.down_pad_right));
        y = try sc.transpose(y, &.{ 0, 2, 1 });
        y = try depthwiseConv(sc, y, self.down_filter, c, 2);
        return sc.transpose(y, &.{ 0, 2, 1 });
    }

    fn square(sc: *Scope, x: Array) !Array {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_square(&o, x, sc.s), &o);
    }

    /// SnakeBeta.__call__ (activations.py:107-113): x + (1/(exp(β)+1e-9))·sin(exp(α)·x)², alpha_logscale.
    fn snakebeta(sc: *Scope, sn: *const Snake, x: Array) !Array {
        var a = try expandDims(sc, try expandDims(sc, sn.alpha, 0), 2);
        var b = try expandDims(sc, try expandDims(sc, sn.beta, 0), 2);
        a = try sc.exp(a);
        b = try sc.exp(b);
        const p = try square(sc, try sc.sin(try sc.mul(a, x)));
        const inv = try sc.div(try sc.scalarLike(x, 1), try sc.addS(b, 1e-9));
        return sc.add(x, try sc.mul(inv, p));
    }

    fn convBias(sc: *Scope, x_nlc: Array, w: Array, b: ?Array, pad: c_int, dil: c_int) !Array {
        const y = try sc.conv1d(x_nlc, w, 1, pad, dil);
        return if (b) |bb| sc.add(y, bb) else y;
    }

    /// One unit of the vocoder's graph. `build` runs with a scope whose handles are freed before the unit's
    /// output is evaluated, and the evaluated output escapes as a new handle. The handles matter. An eval
    /// frees nothing until it ends, so handles held across one pin all the unit's intermediates.
    fn unit(a: std.mem.Allocator, s: S, ctx: anytype, comptime build: fn (anytype, *Scope) anyerror!Array) !Array {
        const y = blk: {
            var ls = Scope.init(a, s);
            defer ls.deinit();
            break :blk ls.out(try build(ctx, &ls));
        };
        errdefer common.freeArr(y);
        try mlx.check(mlx.mlx_array_eval(y));
        return y;
    }

    /// ConvTranspose1d upsample (bias added after, because MLX takes no conv-transpose bias).
    fn buildUp(ctx: anytype, ls: *Scope) anyerror!Array {
        var h = try ls.transpose(ctx.x, &.{ 0, 2, 1 });
        h = try ls.convT1d(h, ctx.up.w, @intCast(ctx.stride), @intCast(ctx.pad));
        h = try ls.add(h, ctx.up.b);
        return ls.transpose(h, &.{ 0, 2, 1 });
    }

    fn buildAct(ctx: anytype, ls: *Scope) anyerror!Array {
        return ctx.self.act1d(ls, ctx.sn, ctx.x);
    }

    /// The rest of a resblock's conv slot: dilated convs1, act, convs2, the residual add. `ctx.a` is the
    /// slot's first activation, evaluated on its own.
    fn buildSlotRest(ctx: anytype, ls: *Scope) anyerror!Array {
        var xt = try convBias(ls, try ls.transpose(ctx.a, &.{ 0, 2, 1 }), ctx.l1.w, ctx.l1.b, @intCast(convPad(ctx.kernel, ctx.dilation)), @intCast(ctx.dilation));
        xt = try ls.transpose(xt, &.{ 0, 2, 1 });
        xt = try ctx.self.act1d(ls, ctx.a2, xt);
        xt = try ls.transpose(xt, &.{ 0, 2, 1 });
        xt = try convBias(ls, xt, ctx.l2.w, ctx.l2.b, @intCast(convPad(ctx.kernel, 1)), 1);
        xt = try ls.transpose(xt, &.{ 0, 2, 1 });
        return ls.add(ctx.x, xt);
    }

    /// Maps mel (1,80,T) f32 to samples (1,1,T·256) f32 on `s`. The graph is evaluated one unit at a time:
    /// each stage's upsample, then each resblock's conv slots, each slot as its first activation and then the
    /// rest. On a stream that runs Metal kernels, an activation takes two kernels (`act1d`).
    pub fn decode(self: *BigVGAN, mel: Array, s: S) !Array {
        const sh = mlx.getShape(mel);
        if (sh.len != 3 or sh[0] != 1 or sh[1] != @as(c_int, @intCast(self.cfg.mel_bands)) or sh[2] <= 0 or
            mlx.mlx_array_dtype(mel) != .float32) return error.UnsupportedIndexttsGeometry;
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        var x = try sc.transpose(mel, &.{ 0, 2, 1 });
        x = try sc.conv1d(x, self.conv_pre.w, 1, 3, 1);
        x = try sc.add(x, self.conv_pre.b);
        x = try sc.transpose(x, &.{ 0, 2, 1 });

        for (self.stages) |*st| {
            const h = try sc.keep(try unit(sc.a, sc.s, .{ .x = x, .up = st.up, .stride = st.stride, .pad = st.pad }, buildUp));

            // The stage's resblock outputs average (xs / num_kernels in bigvgan_v2.py).
            const n = st.blocks.len;
            var acc: ?Array = null;
            for (st.blocks) |*b| {
                const kernel: u32 = @intCast(mlx.getShape(b.c1[0].w)[1]);
                var slot_input = Scope.init(sc.a, sc.s);
                defer slot_input.deinit();
                _ = try slot_input.keep(sc.out(h));
                for (b.c1, b.c2, 0..) |l1, l2, j| {
                    const x0 = slot_input.items.items[0];
                    const a1 = try unit(sc.a, sc.s, .{ .self = self, .sn = &b.acts[j * 2], .x = x0 }, buildAct);
                    errdefer common.freeArr(a1);
                    const rn = try unit(sc.a, sc.s, .{ .self = self, .x = x0, .a = a1, .a2 = &b.acts[j * 2 + 1], .l1 = l1, .l2 = l2, .kernel = kernel, .dilation = dilations[j] }, buildSlotRest);
                    slot_input.deinit();
                    slot_input = Scope.init(sc.a, sc.s);
                    _ = try slot_input.keep(rn);
                    common.freeArr(a1);
                }
                acc = if (acc) |a| try sc.add(a, slot_input.items.items[0]) else try sc.keep(sc.out(slot_input.items.items[0]));
            }
            const total = acc.?;
            // The divide stays lazy. The next unit's eval takes it along (the tail's eval, for the last stage).
            x = try sc.div(total, try sc.scalarLike(total, @floatFromInt(n)));
        }

        x = try self.act1d(&sc, &self.post, x);

        x = try sc.transpose(x, &.{ 0, 2, 1 });
        x = try convBias(&sc, x, self.conv_post_w, if (self.conv_post_b.ctx != null) self.conv_post_b else null, 3, 1);
        x = try sc.transpose(x, &.{ 0, 2, 1 });

        // use_tanh_at_final is false, so the tail clips and applies no tanh (bigvgan_v2.py __call__ tail).
        const lo = try sc.scalar(-1);
        const hi = try sc.scalar(1);
        var o = mlx.mlx_array_new();
        x = try sc.res(mlx.mlx_clip(&o, x, lo, hi, sc.s), &o);
        return sc.out(x);
    }
};

const testing = std.testing;

test "bigvgan: the Kaiser-sinc filter is the reference's kaiser_sinc_filter1d" {
    // UpSample1d/DownSample1d at ratio 2 use kaiser_sinc_filter1d(0.5/2, 0.6/2, 12) (BigVGAN
    // activations.py: A = 2.285*(half_size-1)*pi*delta_f + 7.95, taps at +-0.5, +-1.5, ...). The
    // expected taps are the reference's float64 values as f32. The tolerance is 1e-6 and not bit
    // equality, because the order of the float rounding is not part of the contract. A wrong window
    // or cutoff misses by 1e-2.
    const want = [_]f32{
        0.00202896656, 0.00938946381, -0.0255434643, -0.0576573759, 0.128572613,   0.443209797,
        0.443209797,   0.128572613,   -0.0576573759, -0.0255434643, 0.00938946381, 0.00202896656,
    };
    var got: [12]f32 = undefined;
    kaiserSinc(0.25, 0.3, &got);
    for (got, want) |g, w| {
        try testing.expectApproxEqAbs(w, g, 1e-6);
    }
    var sum: f64 = 0;
    for (got) |v| sum += v;
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum, 1e-6);
}

test "bigvgan: the up/down crop geometry is the reference's at ratio 2, kernel 12" {
    const g = cropGeometry(12);
    try testing.expectEqual(@as(u32, 5), g.up_pad);
    try testing.expectEqual(@as(u32, 15), g.up_pad_left);
    try testing.expectEqual(@as(u32, 15), g.up_pad_right);
    try testing.expectEqual(@as(u32, 5), g.down_pad_left);
    try testing.expectEqual(@as(u32, 6), g.down_pad_right);
}
