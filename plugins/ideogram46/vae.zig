//! Flux2 VAE decoder (AutoencoderKLFlux2): conv_in -> mid (resnets + attention) ->
//! 4 up blocks (3 resnets each, nearest-2x + conv upsampler on the first three) ->
//! groupnorm -> silu -> conv_out. Latent denorm uses the pipeline's 128-d shift/scale.

const std = @import("std");
const c = @import("mlx_c");
const ig = @import("ideogram46.zig");

const A = c.mlx_array;
const S = c.mlx_stream;

pub const LATENT_SHIFT = [_]f32{ 0.0198436, 0.101497, 0.296895, 0.271886, -0.214456, -0.159795, 0.050211, -0.150836, -0.153601, -0.201318, 0.0192235, 0.0622626, 0.10141, -0.0673943, 0.375826, -0.233712, 0.351645, -0.0259091, -0.0271935, -0.108339, -0.147685, -0.0113096, -0.229837, 0.235264, -0.108935, 0.119576, 0.040478, 0.313459, -0.172251, -0.186461, -0.34692, -0.0357125, 0.0258386, 0.101901, 0.284023, 0.269522, -0.216347, -0.179387, 0.0435891, -0.150076, -0.15485, -0.189711, 0.0271086, 0.0560949, 0.106978, -0.0685497, 0.381677, -0.242699, 0.357055, -0.030633, -0.0294611, -0.112443, -0.14336, -0.0136214, -0.218637, 0.23229, -0.117398, 0.11693, 0.0256331, 0.313566, -0.174206, -0.190063, -0.349054, -0.0402501, 0.0192414, 0.0765298, 0.299561, 0.262806, -0.220117, -0.127154, 0.0487988, -0.140757, -0.159359, -0.212358, 0.0197481, 0.0552355, 0.10012, -0.0642896, 0.377819, -0.214916, 0.342542, -0.0315353, -0.0310082, -0.107614, -0.147304, -0.0247518, -0.228559, 0.251508, -0.104451, 0.12446, 0.0706287, 0.308802, -0.180169, -0.188692, -0.345335, -0.0129177, 0.0257817, 0.0799366, 0.286422, 0.260384, -0.224594, -0.148202, 0.0405955, -0.140435, -0.161112, -0.202031, 0.0260207, 0.0485272, 0.104322, -0.0630994, 0.384024, -0.22397, 0.348145, -0.0377443, -0.0338144, -0.112457, -0.141288, -0.0285321, -0.21752, 0.248725, -0.113998, 0.122269, 0.0562083, 0.309178, -0.180657, -0.194015, -0.344951, -0.0176059 };
pub const LATENT_SCALE = [_]f32{ 1.63934, 1.70204, 1.73643, 1.90005, 1.66753, 1.6906, 1.56853, 1.62315, 1.89107, 1.58087, 1.60822, 1.60963, 1.63322, 1.56074, 1.7342, 1.79193, 1.64041, 1.66803, 1.6039, 1.7548, 1.63188, 1.64335, 1.61723, 1.60146, 1.63459, 1.55291, 1.68771, 1.68416, 1.78966, 1.66632, 1.65627, 1.65976, 1.63488, 1.69513, 1.72934, 1.91311, 1.67035, 1.72287, 1.56719, 1.61935, 1.88629, 1.56912, 1.59455, 1.6083, 1.62471, 1.56053, 1.73677, 1.77564, 1.63733, 1.66371, 1.59509, 1.75154, 1.63029, 1.64518, 1.61659, 1.59722, 1.64103, 1.54085, 1.6861, 1.67773, 1.78999, 1.66622, 1.65459, 1.66041, 1.64711, 1.68164, 1.74, 1.92785, 1.67411, 1.67396, 1.57407, 1.62199, 1.87618, 1.55844, 1.57439, 1.61711, 1.63094, 1.55644, 1.73124, 1.80667, 1.64636, 1.65932, 1.60816, 1.75683, 1.64696, 1.63122, 1.61381, 1.60479, 1.63396, 1.53505, 1.65534, 1.67132, 1.80317, 1.67673, 1.65701, 1.68426, 1.6534, 1.67541, 1.73299, 1.94067, 1.67894, 1.70635, 1.57309, 1.61929, 1.87149, 1.56245, 1.56697, 1.61584, 1.62759, 1.5548, 1.73484, 1.79055, 1.64689, 1.66121, 1.60136, 1.75255, 1.64798, 1.6299, 1.61382, 1.60793, 1.6394, 1.53076, 1.65371, 1.66801, 1.80029, 1.67591, 1.65655, 1.68533 };

const GROUPS: u32 = 32;
const EPS: f32 = 1e-6;

fn chk(rc: c_int) !void {
    if (rc != 0) return error.Mlx;
}
inline fn free(a: A) void {
    ig.tmpFree(a);
}
inline fn tr(a: A) A {
    return ig.track(a);
}
inline fn addA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_add(&o, a, b, s));
    return tr(o);
}
inline fn mulA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_multiply(&o, a, b, s));
    return tr(o);
}
inline fn astype(x: A, dt: c.mlx_dtype, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_astype(&o, x, dt, s));
    return tr(o);
}
fn conv2d(x: A, w: A, b: ?A, pad: c_int, s: S) !A {
    // The model is NCHW; MLX conv2d is NHWC with OHWI weights.
    const wt = try transpose(w, &.{ 0, 2, 3, 1 }, s);
    const xh = try transpose(x, &.{ 0, 2, 3, 1 }, s);
    var o = c.mlx_array_new();
    try chk(c.mlx_conv2d(&o, xh, wt, 1, 1, pad, pad, 1, 1, 1, s));
    _ = tr(o);
    const on = try transpose(o, &.{ 0, 3, 1, 2 }, s);
    if (b) |bb| {
        const Cs = c.mlx_array_shape(bb)[0];
        const b4 = try reshape(bb, &.{ 1, Cs, 1, 1 }, s);
        return addA(on, b4, s);
    }
    return on;
}
inline fn subA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_subtract(&o, a, b, s));
    return tr(o);
}
fn scalarA(v: f32, s: S) !A {
    _ = s;
    return tr(c.mlx_array_new_float(v));
}
fn groupNorm(x: A, g: A, b: ?A, s: S) !A {
    // x: (N, C, H, W); g, b: (C,). Manual group norm: no mlx_group_norm in the C API.
    var shb: [8]c_int = undefined; const nsh = ig.shapeOf(x, &shb); const sh = shb[0..nsh];
    const N = sh[0]; const C = sh[1]; const H = sh[2]; const W = sh[3];
    const G: c_int = @intCast(GROUPS);
    const Cg = @divTrunc(C, G);
    const x5 = try reshape(x, &.{ N, G, Cg, H, W }, s);
    const axes = [_]c_int{ 2, 3, 4 };
    var mean = c.mlx_array_new();
    try chk(c.mlx_mean_axes(&mean, x5, &axes, 3, true, s));
    const xc = try subA(x5, mean, s);
    free(mean);
    const x2 = try mulA(xc, xc, s);
    var v = c.mlx_array_new();
    try chk(c.mlx_mean_axes(&v, x2, &axes, 3, true, s));
    const eps = try scalarA(EPS, s);
    const ve = try addA(v, eps, s);
    free(eps);
    var r = c.mlx_array_new();
    try chk(c.mlx_rsqrt(&r, ve, s));
    _ = tr(r);
    free(ve);
    var xn = try mulA(xc, r, s);
    free(xc); free(x2); free(v); free(r);
    xn = try reshape(xn, &.{ N, C, H, W }, s);
    const gs = try reshape(g, &.{ 1, C, 1, 1 }, s);
    const o = try mulA(xn, gs, s);
    free(xn); free(gs);
    if (b) |bb| {
        const bs = try reshape(bb, &.{ 1, C, 1, 1 }, s);
        const o2 = try addA(o, bs, s);
        free(o); free(bs);
        return o2;
    }
    return o;
}
fn siluA(x: A, s: S) !A {
    return ig.siluA(x, s);
}
fn sdpa(q: A, k: A, v: A, s: S) !A {
    var o = c.mlx_array_new();
    const none = c.mlx_array_new();
    try chk(c.mlx_fast_scaled_dot_product_attention(&o, q, k, v, 0.04419417, "", none, none, false, s));
    _ = tr(none);
    return tr(o);
}
fn linearW(x: A, w: A, b: ?A, s: S) !A {
    var o = c.mlx_array_new();
    const wt = try transpose(w, &.{ 1, 0 }, s);
    try chk(c.mlx_matmul(&o, x, wt, s));
    _ = tr(o);
    if (b) |bb| return addA(o, bb, s);
    return o;
}
fn reshape(x: A, shape: []const c_int, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_reshape(&o, x, shape.ptr, shape.len, s));
    return tr(o);
}
fn transpose(x: A, axes: []const c_int, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s));
    return tr(o);
}
fn upNearest2x(x: A, s: S) !A {
    // No mlx_upsample_nearest2d in the C API: repeat each element 2x on H then W.
    var o = c.mlx_array_new();
    try chk(c.mlx_repeat_axis(&o, x, 2, 2, s));
    _ = tr(o);
    var o2 = c.mlx_array_new();
    try chk(c.mlx_repeat_axis(&o2, o, 2, 3, s));
    return tr(o2);
}

const Res = struct {
    n1g: A, n1b: A, c1w: A, c1b: A,
    n2g: A, n2b: A, c2w: A, c2b: A,
    scw: ?A, scb: ?A,
};

fn resFwd(r: *const Res, x: A, s: S) !A {
    var h = try siluA(try groupNorm(x, r.n1g, r.n1b, s), s);
    h = try conv2d(h, r.c1w, r.c1b, 1, s);
    h = try siluA(try groupNorm(h, r.n2g, r.n2b, s), s);
    h = try conv2d(h, r.c2w, r.c2b, 1, s);
    if (r.scw) |w| {
        const sc = try conv2d(x, w, r.scb, 0, s);
        return addA(sc, h, s);
    }
    return addA(x, h, s);
}

pub const Vae = struct {
    w: *const @import("ideogram46.zig").Weights,
    post_q_w: A, post_q_b: A,
    conv_in_w: A, conv_in_b: A,
    mid: [2]Res,
    mid_q: A, mid_k: A, mid_v: A, mid_o: A, mid_qb: A, mid_kb: A, mid_vb: A, mid_ob: A,
    mid_g: A, mid_gb: A,
    up: [4][3]Res,
    upsc: [3]A, upscb: [3]A,
    norm_g: A, norm_b: A,
    conv_out_w: A, conv_out_b: A,

    pub fn load(w: *const @import("ideogram46.zig").Weights, s: S) !Vae {
        const a = std.heap.c_allocator;
        var mid: [2]Res = undefined;
        for (&mid, 0..) |*r, i| {
            const p = try std.fmt.allocPrint(a, "decoder.mid_block.resnets.{d}.", .{i});
            defer a.free(p);
            r.* = try loadRes(w, p, s);
        }
        var up: [4][3]Res = undefined;
        for (&up, 0..) |*blk, i| {
            for (blk, 0..) |*r, j| {
                const p = try std.fmt.allocPrint(a, "decoder.up_blocks.{d}.resnets.{d}.", .{ i, j });
                defer a.free(p);
                r.* = try loadRes(w, p, s);
            }
        }
        var upsc: [3]A = undefined;
        var upscb: [3]A = undefined;
        for (0..3) |i| {
            const p = try std.fmt.allocPrint(a, "decoder.up_blocks.{d}.upsamplers.0.conv.", .{i});
            defer a.free(p);
            upsc[i] = try w.need(try std.fmt.allocPrint(a, "{s}weight", .{p}));
            upscb[i] = try w.need(try std.fmt.allocPrint(a, "{s}bias", .{p}));
        }
        return .{
            .w = w,
            .post_q_w = try w.need("post_quant_conv.weight"),
            .post_q_b = try w.need("post_quant_conv.bias"),
            .conv_in_w = try w.need("decoder.conv_in.weight"),
            .conv_in_b = try w.need("decoder.conv_in.bias"),
            .mid = mid,
            .mid_q = try w.need("decoder.mid_block.attentions.0.to_q.weight"),
            .mid_k = try w.need("decoder.mid_block.attentions.0.to_k.weight"),
            .mid_v = try w.need("decoder.mid_block.attentions.0.to_v.weight"),
            .mid_o = try w.need("decoder.mid_block.attentions.0.to_out.0.weight"),
            .mid_qb = try w.need("decoder.mid_block.attentions.0.to_q.bias"),
            .mid_kb = try w.need("decoder.mid_block.attentions.0.to_k.bias"),
            .mid_vb = try w.need("decoder.mid_block.attentions.0.to_v.bias"),
            .mid_ob = try w.need("decoder.mid_block.attentions.0.to_out.0.bias"),
            .mid_g = try w.need("decoder.mid_block.attentions.0.group_norm.weight"),
            .mid_gb = try w.need("decoder.mid_block.attentions.0.group_norm.bias"),
            .up = up,
            .upsc = upsc,
            .upscb = upscb,
            .norm_g = try w.need("decoder.conv_norm_out.weight"),
            .norm_b = try w.need("decoder.conv_norm_out.bias"),
            .conv_out_w = try w.need("decoder.conv_out.weight"),
            .conv_out_b = try w.need("decoder.conv_out.bias"),
        };
    }

    fn midAttn(self: *const Vae, x: A, s: S) !A {
        var shb: [8]c_int = undefined;
        _ = ig.shapeOf(x, &shb);
        const H = shb[2];
        const W = shb[3];
        const HW = H * W;
        const gn = try groupNorm(x, self.mid_g, self.mid_gb, s);
        const flat = try transpose(try reshape(gn, &.{ 1, 512, HW }, s), &.{ 0, 2, 1 }, s);
        const q = try linearW(flat, self.mid_q, self.mid_qb, s);
        const k = try linearW(flat, self.mid_k, self.mid_kb, s);
        const vv = try linearW(flat, self.mid_v, self.mid_vb, s);
        const q4 = try reshape(q, &.{ 1, 1, HW, 512 }, s);
        const k4 = try reshape(k, &.{ 1, 1, HW, 512 }, s);
        const v4 = try reshape(vv, &.{ 1, 1, HW, 512 }, s);
        const att4 = try sdpa(q4, k4, v4, s);
        const att = try reshape(att4, &.{ 1, HW, 512 }, s);
        const out = try linearW(att, self.mid_o, self.mid_ob, s);
        const out3 = try transpose(out, &.{ 0, 2, 1 }, s);
        const out4 = try reshape(out3, &.{ 1, 512, H, W }, s);
        return addA(x, out4, s);
    }

    /// z: (1, 32, h, w) f32, already denormalized. Returns (1, 3, H, W) in [-1, 1].
    pub fn decode(self: *const Vae, z: A, s: S) !A {
        const pq = try conv2d(z, self.post_q_w, self.post_q_b, 0, s);
        _ = c.mlx_array_eval(pq);
        ig.tmpKeepEval(&.{pq});
        var x = try conv2d(pq, self.conv_in_w, self.conv_in_b, 1, s);
        ig.tmpFree(pq);
        _ = c.mlx_array_eval(x);
        ig.tmpKeepEval(&.{x});
        // mid block: resnet 0 -> attention -> resnet 1
        {
            const nx = try resFwd(&self.mid[0], x, s);
            _ = c.mlx_array_eval(nx);
            ig.tmpKeepEval(&.{nx});
            ig.tmpFree(x);
            x = nx;
        }
        {
            const nx = try self.midAttn(x, s);
            _ = c.mlx_array_eval(nx);
            ig.tmpKeepEval(&.{nx});
            ig.tmpFree(x);
            x = nx;
        }
        {
            const nx = try resFwd(&self.mid[1], x, s);
            _ = c.mlx_array_eval(nx);
            ig.tmpKeepEval(&.{nx});
            ig.tmpFree(x);
            x = nx;
        }
        // up blocks
        for (&self.up, 0..) |*blk, i| {
            for (blk) |*r| {
                const nx = try resFwd(r, x, s);
                _ = c.mlx_array_eval(nx);
                ig.tmpKeepEval(&.{nx});
                ig.tmpFree(x);
                x = nx;
            }
            if (i < 3) {
                const up = try upNearest2x(x, s);
                const nx = try conv2d(up, self.upsc[i], self.upscb[i], 1, s);
                _ = c.mlx_array_eval(nx);
                ig.tmpKeepEval(&.{nx});
                ig.tmpFree(x);
                x = nx;
            }
        }
        const res = try conv2d(try siluA(try groupNorm(x, self.norm_g, self.norm_b, s), s), self.conv_out_w, self.conv_out_b, 1, s);
        _ = c.mlx_array_eval(res);
        ig.tmpKeepEval(&.{res});
        ig.tmpFree(x);
        return res;
    }
};

fn groupNorm2d(x: A, g: A, b: A, s: S) !A {
    return groupNorm(x, g, b, s);
}

fn loadRes(w: *const @import("ideogram46.zig").Weights, p: []const u8, s: S) !Res {
    _ = s;
    const scw = w.get(try std.fmt.allocPrint(std.heap.c_allocator, "{s}conv_shortcut.weight", .{p}));
    const scb = if (scw != null) w.get(try std.fmt.allocPrint(std.heap.c_allocator, "{s}conv_shortcut.bias", .{p})) else null;
    return .{
        .n1g = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}norm1.weight", .{p})),
        .n1b = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}norm1.bias", .{p})),
        .c1w = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}conv1.weight", .{p})),
        .c1b = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}conv1.bias", .{p})),
        .n2g = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}norm2.weight", .{p})),
        .n2b = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}norm2.bias", .{p})),
        .c2w = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}conv2.weight", .{p})),
        .c2b = try w.need(try std.fmt.allocPrint(std.heap.c_allocator, "{s}conv2.bias", .{p})),
        .scw = scw,
        .scb = scb,
    };
}
