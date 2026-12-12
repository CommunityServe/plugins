//! CAMPPlus, the speaker embedding of an IndexTTS-2.5 reference clip. The port follows
//! `windextts_mlx/models/campplus.py` (baicai-1145/WIndexTTS, Apache-2.0) op for op on mlx-c, with `feat_dim` 80
//! and `embedding_size` 192 as `Frontend` builds it. `indextts_fe.py::Frontend.extract_style` removes each frame's
//! mean from the Kaldi fbank `[B, T, 80]` (`frameMeanRemoved`), `CAMPPlus.__call__` maps it to `[B, 192]`
//! (`CampPlus.run`), the cache's `style`.
//!
//! The reference is eval-only. Every batch norm is `BN1d` over the channel axis (axis 1 of torch's `[B, C, T]` and
//! `[B, C, F, T]`) from running statistics, and the weights' float16 shows there. `running_var + 1e-5` and its
//! square root are computed in float16, as the Python literal makes them, before the f32 activations are divided
//! by it. Convolutions and linears promote their float16 weights to the f32 input, so every activation is f32.
//! Scalars the Python code writes as literals are weakly typed there and take the dtype of the array they are
//! combined with. `Scope.scalarLike` builds that scalar here, and `Scope.relu` already does the same.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const log = @import("mlx_serve").log;
const Weights = @import("mlx_serve").weights.load.Weights;
const util = @import("nn_util.zig");

const A = mlx.mlx_array;
const expand = util.expand;
const isFloat = util.isFloat;
const fmtShape = util.fmtShape;
const glued = util.glued;
/// The weight handles this model owns: FCM 60, then `xvector`'s tdnn, dense layers, transits and dense.
const Handles = util.Owned(tensor_count);

/// `CAMPPlus(feat_dim=80, embedding_size=192)` with its defaults `growth_rate=32, bn_size=4, init_channels=128`, and
/// `FCM`'s `m_channels=32`.
pub const feat_dim: c_int = 80;
pub const embedding_size: c_int = 192;
const growth: c_int = 32;
const bn_size: c_int = 4;
const init_channels: c_int = 128;
const m_channels: c_int = 32;
/// `ops.avg_pool_expand(x, 100)`: the window of `CAMLayer`'s squeeze.
const pool_window: c_int = 100;
/// `BN1d`'s epsilon.
const bn_eps: f32 = 1e-5;

/// The dense blocks of `CAMPPlus.__init__`: `zip((12, 24, 16), (3, 3, 3), (1, 2, 2))` is layers, kernel size,
/// dilation, and every kernel is 3.
const blocks = [3]struct { layers: c_int, dilation: c_int }{
    .{ .layers = 12, .dilation = 1 },
    .{ .layers = 24, .dilation = 2 },
    .{ .layers = 16, .dilation = 2 },
};
const block_offsets = blk: {
    var off: [blocks.len]usize = undefined;
    var n: usize = 0;
    for (blocks, 0..) |b, i| {
        off[i] = n;
        n += @intCast(b.layers);
    }
    break :blk off;
};
const dense_layer_count = block_offsets[blocks.len - 1] + @as(usize, @intCast(blocks[blocks.len - 1].layers));
const bn_channels: c_int = bn_size * growth;
/// Tensors `load` takes: FCM 60, `tdnn` 5, a dense layer 14, a transit 5, `out_nonlinear` 4, `dense` 3.
const tensor_count = 60 + 5 + dense_layer_count * 14 + blocks.len * 5 + 4 + 3;

/// `nn.Conv1d`: weight `[out, k, in]` in MLX's layout, an optional bias, and the geometry its layer was built with.
pub const Conv1d = struct {
    w: A,
    b: ?A = null,
    stride: c_int = 1,
    padding: c_int = 0,
    dilation: c_int = 1,
};

/// `nn.Conv2d`: weight `[out, kh, kw, in]`, stride and padding per axis. Every one here is bias-free.
pub const Conv2d = struct {
    w: A,
    stride: [2]c_int = .{ 1, 1 },
    padding: [2]c_int = .{ 0, 0 },
};

/// `BN1d`: eval-mode batch norm over axis 1 from running statistics, with the affine `weight` and `bias` or without.
pub const BatchNorm = struct {
    affine: bool,
    weight: ?A,
    bias: ?A,
    running_mean: A,
    running_var: A,

    pub fn forward(self: *const BatchNorm, sc: *Scope, x: A) !A {
        // shp = (1, -1) + (1,) * (x.ndim - 2): x is [B, C, T] or [B, C, F, T]
        const shp_buf = [4]c_int{ 1, mlx.getShape(self.running_mean)[0], 1, 1 };
        const shp = shp_buf[0..mlx.getShape(x).len];
        const m = try sc.reshape(self.running_mean, shp);
        const v = try sc.reshape(self.running_var, shp);
        const y = try sc.div(try sc.sub(x, m), try sqrt(sc, try sc.add(v, try sc.scalarLike(v, bn_eps))));
        if (!self.affine) return y;
        return sc.add(try sc.mul(y, try sc.reshape(self.weight.?, shp)), try sc.reshape(self.bias.?, shp));
    }
};

/// `_nonlin(config_str, channels)`: the batch norm, then ReLU when the config has it (`"batchnorm-relu"` does,
/// `"batchnorm_"` is the bare norm).
pub const Nonlinear = struct {
    bn: BatchNorm,
    relu: bool,

    pub fn forward(self: *const Nonlinear, sc: *Scope, x: A) !A {
        const y = try self.bn.forward(sc, x);
        return if (self.relu) sc.relu(y) else y;
    }
};

/// `BasicResBlock`: two 3x3 convolutions with their norms and ReLUs around a shortcut, the first convolution and the
/// shortcut striding the frequency axis when `stride` is 2.
pub const ResBlock = struct {
    conv1: Conv2d,
    bn1: BatchNorm,
    conv2: Conv2d,
    bn2: BatchNorm,
    /// `Seq({"0": Conv2d 1x1, "1": BN1d})` when the block strides or changes width; the FCM's blocks only stride.
    shortcut: ?Shortcut,

    const Shortcut = struct { conv: Conv2d, bn: BatchNorm };

    pub fn forward(self: *const ResBlock, sc: *Scope, x: A) !A {
        var y = try sc.relu(try self.bn1.forward(sc, try c2(sc, &self.conv1, x)));
        y = try self.bn2.forward(sc, try c2(sc, &self.conv2, y));
        if (self.shortcut) |sh| {
            y = try sc.add(y, try sh.bn.forward(sc, try c2(sc, &sh.conv, x)));
        } else {
            y = try sc.add(y, x);
        }
        return sc.relu(y);
    }
};

/// `FCM.__call__` maps `[B, F, T] -> [B, m_channels * (F // 8), T]` through a 3x3 convolution and its norm, two
/// pairs of residual blocks (the first of each halves the frequency axis), then the 3x3 stride (2, 1) squeeze
/// convolution.
pub const Fcm = struct {
    conv1: Conv2d,
    bn1: BatchNorm,
    layer1: [2]ResBlock,
    layer2: [2]ResBlock,
    conv2: Conv2d,
    bn2: BatchNorm,

    pub const out_channels: c_int = m_channels * @divExact(feat_dim, 8);

    pub fn forward(self: *const Fcm, sc: *Scope, x: A) !A {
        const sh = mlx.getShape(x);
        var y = try expand(sc, x, 1);
        y = try sc.relu(try self.bn1.forward(sc, try c2(sc, &self.conv1, y)));
        for (&self.layer1) |*blk| y = try blk.forward(sc, y);
        for (&self.layer2) |*blk| y = try blk.forward(sc, y);
        y = try sc.relu(try self.bn2.forward(sc, try c2(sc, &self.conv2, y)));
        return sc.reshape(y, &.{ sh[0], out_channels, sh[2] });
    }
};

/// `TDNNLayer`: `nonlinear(_c1(linear, x))`.
pub const Tdnn = struct {
    linear: Conv1d,
    nonlinear: Nonlinear,

    pub fn forward(self: *const Tdnn, sc: *Scope, x: A) !A {
        return self.nonlinear.forward(sc, try c1(sc, &self.linear, x));
    }
};

/// `CAMLayer`: the local convolution of every dense layer, gated by the squeeze-and-excitation mask that two 1x1
/// convolutions make of the channel mean over `pool_window` frames.
pub const CamLayer = struct {
    linear_local: Conv1d,
    linear1: Conv1d,
    linear2: Conv1d,

    pub fn forward(self: *const CamLayer, sc: *Scope, x: A) !A {
        const y = try c1(sc, &self.linear_local, x);
        const seg = try avgPoolExpand(sc, x);
        const z = try c1(sc, &self.linear1, try sc.add(try mean(sc, x, 2, true), seg));
        const m = try sc.sigmoid(try c1(sc, &self.linear2, try sc.relu(z)));
        return sc.mul(y, m);
    }
};

/// `CAMDenseTDNNLayer`: `cam_layer(nonlinear2(_c1(linear1, nonlinear1(x))))`, the `growth` channels a dense block
/// concatenates.
pub const CamDense = struct {
    nonlinear1: Nonlinear,
    linear1: Conv1d,
    nonlinear2: Nonlinear,
    cam_layer: CamLayer,

    pub fn forward(self: *const CamDense, sc: *Scope, x: A) !A {
        const y = try c1(sc, &self.linear1, try self.nonlinear1.forward(sc, x));
        return self.cam_layer.forward(sc, try self.nonlinear2.forward(sc, y));
    }
};

/// `TransitLayer`: `_c1(linear, nonlinear(x))`, the block's channels halved.
pub const Transit = struct {
    nonlinear: Nonlinear,
    linear: Conv1d,

    pub fn forward(self: *const Transit, sc: *Scope, x: A) !A {
        return c1(sc, &self.linear, try self.nonlinear.forward(sc, x));
    }
};

/// `StatsPool`: `[B, C, T] -> [B, C * 2]`, each channel's mean then its standard deviation (`var`, ddof 1).
pub const StatsPool = struct {
    pub fn forward(_: *const StatsPool, sc: *Scope, x: A) !A {
        const last: usize = mlx.getShape(x).len - 1;
        return sc.concat(&.{ try mean(sc, x, last, false), try sqrt(sc, try varDdof1(sc, x, last)) }, -1);
    }
};

/// `DenseLayer` on `[B, C]` or `[B, C, T]`: a 1x1 convolution and the bare batch norm (`"batchnorm_"`, no ReLU).
pub const Dense = struct {
    linear: Conv1d,
    nonlinear: Nonlinear,

    pub fn forward(self: *const Dense, sc: *Scope, x: A) !A {
        const is2d = mlx.getShape(x).len == 2;
        const xin = if (is2d) try expand(sc, x, 2) else x;
        const y = try self.nonlinear.forward(sc, try c1(sc, &self.linear, xin));
        // y[..., 0]
        const sh = mlx.getShape(y);
        return if (is2d) sc.reshape(y, &.{ sh[0], sh[1] }) else y;
    }
};

pub const CampPlus = struct {
    /// `head`
    head: Fcm,
    /// `xvector.tdnn`
    tdnn: Tdnn,
    /// `xvector.block{i}.tdnnd{j}` in order
    dense_layers: [dense_layer_count]CamDense,
    /// `xvector.transit{i}`
    transits: [blocks.len]Transit,
    /// `xvector.out_nonlinear`
    out_nonlinear: Nonlinear,
    /// `xvector.stats`
    stats: StatsPool = .{},
    /// `xvector.dense`
    dense: Dense,
    owned: Handles,

    /// The 815 tensors the module declares (`load_into`'s selection; the file's `num_batches_tracked` counters are
    /// never read).
    pub fn load(w: *const Weights) !CampPlus {
        var owned = Handles{};
        errdefer owned.deinit();
        const head = try loadFcm(&owned, w);
        // TDNNLayer(channels, init_channels, 5, stride=2, padding=-1): -1 is the same-padding contract, (5 - 1) // 2.
        const tdnn = Tdnn{
            .linear = .{
                .w = try owned.take(w, .{ "xvector", "tdnn", "linear", "weight" }, &.{ init_channels, 5, Fcm.out_channels }),
                .stride = 2,
                .padding = 2,
            },
            .nonlinear = try loadNonlinear(&owned, w, .{ "xvector", "tdnn", "nonlinear" }, init_channels, true, true),
        };
        var dense_layers: [dense_layer_count]CamDense = undefined;
        var transits: [blocks.len]Transit = undefined;
        var c: c_int = init_channels;
        for (blocks, block_offsets, 0..) |blk, off, i| {
            for (0..@intCast(blk.layers)) |j| {
                const in_c = c + @as(c_int, @intCast(j)) * growth;
                dense_layers[off + j] = try loadCamDense(&owned, w, i + 1, j, in_c, blk.dilation);
            }
            c += blk.layers * growth;
            // TransitLayer(channels, channels // 2, bias=False)
            transits[i] = .{
                .nonlinear = try loadNonlinear(&owned, w, .{ "xvector", "transit", glued(i + 1), "nonlinear" }, c, true, true),
                .linear = .{ .w = try owned.take(w, .{ "xvector", "transit", glued(i + 1), "linear", "weight" }, &.{ @divExact(c, 2), 1, c }) },
            };
            c = @divExact(c, 2);
        }
        const out_nonlinear = try loadNonlinear(&owned, w, .{ "xvector", "out_nonlinear" }, c, true, true);
        // DenseLayer(channels * 2, embedding_size, config_str="batchnorm_")
        const dense = Dense{
            .linear = .{ .w = try owned.take(w, .{ "xvector", "dense", "linear", "weight" }, &.{ embedding_size, 1, 2 * c }) },
            .nonlinear = try loadNonlinear(&owned, w, .{ "xvector", "dense", "nonlinear" }, embedding_size, false, false),
        };
        try owned.evalAll();
        return .{
            .head = head,
            .tdnn = tdnn,
            .dense_layers = dense_layers,
            .transits = transits,
            .out_nonlinear = out_nonlinear,
            .dense = dense,
            .owned = owned,
        };
    }

    /// The model is fixed-size; the handles in `owned` are the only thing to release.
    pub fn deinit(self: *CampPlus, _: std.mem.Allocator) void {
        self.owned.deinit();
    }

    /// The layers of dense block `i` (`xvector.block{i + 1}`), in `DenseBlock`'s order.
    pub fn block(self: *const CampPlus, i: usize) []const CamDense {
        return self.dense_layers[block_offsets[i]..][0..@intCast(blocks[i].layers)];
    }

    /// `CAMPPlus.__call__`: `fbank` `[B, T, 80]` as float (the frame mean already removed, `frameMeanRemoved`), the
    /// embedding `[B, 192]` as float32, kept in `sc`. `run` borrows `fbank`. Every xvector module runs in a scope of
    /// its own and is evaluated before its temporaries go, as `Seq.__call__` evaluates after each item. Each stage
    /// after the head consumes its input handle and releases it on every exit.
    pub fn run(self: *const CampPlus, sc: *Scope, fbank: A) !A {
        const fs = mlx.getShape(fbank);
        const fdt = mlx.mlx_array_dtype(fbank);
        var b1: [64]u8 = undefined;
        if (fs.len != 3 or fs[1] < 1 or fs[2] != feat_dim or !isFloat(fdt)) {
            log.err("[indextts] campplus fbank is {s} {s}, expected float [B, T, 80] with T >= 1\n", .{ @tagName(fdt), fmtShape(&b1, fs) });
            return error.BadCampplusFbank;
        }
        var h: A = undefined;
        {
            var sub = Scope.init(sc.a, sc.s);
            defer sub.deinit();
            // x = mx.transpose(x, (0, 2, 1))  # (B,T,F) => (B,F,T)
            h = sub.out(try self.head.forward(&sub, try sub.transpose(fbank, &.{ 0, 2, 1 })));
        }
        h = try staged(sc, Tdnn.forward, &self.tdnn, h);
        for (0..blocks.len) |i| {
            h = try denseBlock(sc, self.block(i), h);
            h = try staged(sc, Transit.forward, &self.transits[i], h);
        }
        h = try staged(sc, Nonlinear.forward, &self.out_nonlinear, h);
        h = try staged(sc, StatsPool.forward, &self.stats, h);
        h = try staged(sc, Dense.forward, &self.dense, h);
        return astypeOwned(sc, h, .float32);
    }
};

/// `Frontend.extract_style`'s input: `f - f.mean(1, keepdims=True)`, each frame's mean over the 80 bins removed.
pub fn frameMeanRemoved(sc: *Scope, fbank: A) !A {
    return sc.sub(fbank, try mean(sc, fbank, 1, true));
}

/// `DenseBlock.__call__`: each layer's `[B, growth, T]` output concatenated onto the channels, axis 1 of torch's
/// `[B, C, T]`. The block consumes `x` and returns the output of its last stage.
fn denseBlock(sc: *Scope, layers: []const CamDense, x_in: A) !A {
    var x = x_in;
    for (layers) |*layer| x = try staged(sc, denseForward, layer, x);
    return x;
}

/// One layer of a dense block inside its stage, `CamDense.forward` then the concatenation of `x` and the layer's
/// output on axis 1. `staged` owns `x`, so this function borrows it.
fn denseForward(layer: *const CamDense, sc: *Scope, x: A) !A {
    return sc.concat(&.{ x, try layer.forward(sc, x) }, 1);
}

/// One xvector module in a scope of its own. Its output is evaluated before the scope's temporaries go and is
/// returned as a handle the caller owns. The stage consumes `x` and releases it on every exit.
fn staged(sc: *Scope, comptime forward: anytype, module: anytype, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    errdefer _ = mlx.mlx_array_free(x);
    const y = sub.out(try forward(module, &sub, x));
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));
    _ = mlx.mlx_array_free(x);
    return y;
}

/// `sc.astype` with `x` consumed. The caller-owned input is released whichever way the cast goes.
fn astypeOwned(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
    const y = sc.astype(x, dt) catch |e| {
        _ = mlx.mlx_array_free(x);
        return e;
    };
    _ = mlx.mlx_array_free(x);
    return y;
}

fn loadBn(o: *Handles, w: *const Weights, path: anytype, c: c_int, affine: bool) !BatchNorm {
    const dims = [_]c_int{c};
    var bn = BatchNorm{
        .affine = affine,
        .weight = null,
        .bias = null,
        .running_mean = try o.take(w, .{ path, "running_mean" }, &dims),
        .running_var = try o.take(w, .{ path, "running_var" }, &dims),
    };
    if (affine) {
        bn.weight = try o.take(w, .{ path, "weight" }, &dims);
        bn.bias = try o.take(w, .{ path, "bias" }, &dims);
    }
    return bn;
}

/// `_nonlin(config_str, channels)`, with its items named `batchnorm` and `relu` as `get_nonlinear` names them.
fn loadNonlinear(o: *Handles, w: *const Weights, path: anytype, c: c_int, affine: bool, relu: bool) !Nonlinear {
    return .{ .bn = try loadBn(o, w, .{ path, "batchnorm" }, c, affine), .relu = relu };
}

/// The `nn.Conv1d(in, out, k, bias)` of a 1x1 layer (`linear1`, `linear2`, `transit*.linear`, `dense.linear`).
fn loadPointwise(o: *Handles, w: *const Weights, path: anytype, out_c: c_int, in_c: c_int, bias: bool) !Conv1d {
    var layer = Conv1d{ .w = try o.take(w, .{ path, "weight" }, &.{ out_c, 1, in_c }) };
    if (bias) layer.b = try o.take(w, .{ path, "bias" }, &.{out_c});
    return layer;
}

fn loadFcm(o: *Handles, w: *const Weights) !Fcm {
    const c = m_channels;
    const one: c_int = 1;
    return .{
        .conv1 = .{ .w = try o.take(w, .{ "head", "conv1", "weight" }, &.{ c, 3, 3, one }), .padding = .{ 1, 1 } },
        .bn1 = try loadBn(o, w, .{ "head", "bn1" }, c, true),
        .layer1 = .{ try loadResBlock(o, w, .{ "head", "layer1", 0 }, 2), try loadResBlock(o, w, .{ "head", "layer1", 1 }, 1) },
        .layer2 = .{ try loadResBlock(o, w, .{ "head", "layer2", 0 }, 2), try loadResBlock(o, w, .{ "head", "layer2", 1 }, 1) },
        .conv2 = .{ .w = try o.take(w, .{ "head", "conv2", "weight" }, &.{ c, 3, 3, c }), .stride = .{ 2, 1 }, .padding = .{ 1, 1 } },
        .bn2 = try loadBn(o, w, .{ "head", "bn2" }, c, true),
    };
}

/// `BasicResBlock(m_channels, m_channels, stride)`. In and out are both `m_channels`, so the shortcut exists
/// exactly when the block strides.
fn loadResBlock(o: *Handles, w: *const Weights, path: anytype, stride: c_int) !ResBlock {
    const c = m_channels;
    const kernel3 = [_]c_int{ c, 3, 3, c };
    var blk = ResBlock{
        .conv1 = .{ .w = try o.take(w, .{ path, "conv1", "weight" }, &kernel3), .stride = .{ stride, 1 }, .padding = .{ 1, 1 } },
        .bn1 = try loadBn(o, w, .{ path, "bn1" }, c, true),
        .conv2 = .{ .w = try o.take(w, .{ path, "conv2", "weight" }, &kernel3), .padding = .{ 1, 1 } },
        .bn2 = try loadBn(o, w, .{ path, "bn2" }, c, true),
        .shortcut = null,
    };
    if (stride != 1) {
        blk.shortcut = .{
            .conv = .{ .w = try o.take(w, .{ path, "shortcut", 0, "weight" }, &.{ c, 1, 1, c }), .stride = .{ stride, 1 } },
            .bn = try loadBn(o, w, .{ path, "shortcut", 1 }, c, true),
        };
    }
    return blk;
}

/// `CAMDenseTDNNLayer(in_c, growth, bn_channels, 3, dilation)`: `padding = (3 - 1) // 2 * dilation`.
fn loadCamDense(o: *Handles, w: *const Weights, block: usize, j: usize, in_c: c_int, dilation: c_int) !CamDense {
    const layer = .{ "xvector", "block", glued(block), "tdnnd", glued(j + 1) };
    return .{
        .nonlinear1 = try loadNonlinear(o, w, .{ layer, "nonlinear1" }, in_c, true, true),
        .linear1 = .{ .w = try o.take(w, .{ layer, "linear1", "weight" }, &.{ bn_channels, 1, in_c }) },
        .nonlinear2 = try loadNonlinear(o, w, .{ layer, "nonlinear2" }, bn_channels, true, true),
        .cam_layer = .{
            .linear_local = .{
                .w = try o.take(w, .{ layer, "cam_layer", "linear_local", "weight" }, &.{ growth, 3, bn_channels }),
                .padding = dilation,
                .dilation = dilation,
            },
            .linear1 = try loadPointwise(o, w, .{ layer, "cam_layer", "linear1" }, @divExact(bn_channels, 2), bn_channels, true),
            .linear2 = try loadPointwise(o, w, .{ layer, "cam_layer", "linear2" }, growth, @divExact(bn_channels, 2), true),
        },
    };
}

/// `_c1(layer, x)`: torch's `[B, C, T]` through an MLX `Conv1d` on `[B, T, C]`, back to `[B, O, T]`.
pub fn c1(sc: *Scope, layer: *const Conv1d, x: A) !A {
    var o = mlx.mlx_array_new();
    const xt = try sc.transpose(x, &.{ 0, 2, 1 });
    var y = try sc.res(mlx.mlx_conv1d(&o, xt, layer.w, layer.stride, layer.padding, layer.dilation, 1, sc.s), &o);
    if (layer.b) |b| y = try sc.add(y, b);
    return sc.transpose(y, &.{ 0, 2, 1 });
}

/// `_c2(layer, x)`: torch's `[B, C, F, T]` through an MLX `Conv2d` on `[B, F, T, C]`, back to `[B, O, F', T']`.
pub fn c2(sc: *Scope, layer: *const Conv2d, x: A) !A {
    var o = mlx.mlx_array_new();
    const xt = try sc.transpose(x, &.{ 0, 2, 3, 1 });
    const y = try sc.res(mlx.mlx_conv2d(&o, xt, layer.w, layer.stride[0], layer.stride[1], layer.padding[0], layer.padding[1], 1, 1, 1, sc.s), &o);
    return sc.transpose(y, &.{ 0, 3, 1, 2 });
}

/// `ops.avg_pool_expand(x, 100)`: `avg_pool1d(100, stride 100, ceil_mode=True)`. The partial last window is divided
/// by the frames it has. Each mean is written back over its `100` frames and cut to `T` (`ops.py`).
pub fn avgPoolExpand(sc: *Scope, x: A) !A {
    const sh = mlx.getShape(x);
    const t = sh[2];
    const n = @divTrunc(t + pool_window - 1, pool_window);
    const padded = try pad(sc, x, 2, 0, n * pool_window - t);
    const seg = try mean(sc, try sc.reshape(padded, &.{ sh[0], sh[1], n, pool_window }), 3, false);
    const scaled = if (n * pool_window > t) try sc.mul(seg, try poolFactors(sc, n, t)) else seg;
    const repeated = try sc.broadcast(try sc.reshape(scaled, &.{ sh[0], sh[1], n, 1 }), &.{ sh[0], sh[1], n, pool_window });
    return sc.slice(try sc.reshape(repeated, &.{ sh[0], sh[1], n * pool_window }), 2, 0, t);
}

/// `k / valid` as `[1, 1, n]`: 1 for a full window, whose count is `k`, and `k` over the partial window's count.
fn poolFactors(sc: *Scope, n: c_int, t: c_int) !A {
    const fac = try sc.a.alloc(f32, @intCast(n));
    defer sc.a.free(fac);
    @memset(fac[0..@intCast(n - 1)], 1.0);
    const valid = pool_window - (n * pool_window - t);
    fac[@intCast(n - 1)] = @as(f32, @floatFromInt(pool_window)) / @as(f32, @floatFromInt(valid));
    const shape = [_]c_int{ 1, 1, n };
    return sc.keep(mlx.mlx_array_new_data(fac.ptr, &shape, 3, .float32));
}

/// `mx.mean(x, axis, keepdims)`.
fn mean(sc: *Scope, x: A, axis: usize, keepdims: bool) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_mean_axis(&o, x, @intCast(axis), keepdims, sc.s), &o);
}

/// `mx.var(x, axis, ddof=1)` as mlx computes it (`ops.cpp::var`). The mean is kept, the squared deviations are
/// summed without it, and the sum is divided by `n - 1` (a scalar of `x`'s dtype, `at_least_float`).
fn varDdof1(sc: *Scope, x: A, axis: usize) !A {
    const mu = try mean(sc, x, axis, true);
    var sq = mlx.mlx_array_new();
    const squared = try sc.res(mlx.mlx_square(&sq, try sc.sub(x, mu), sc.s), &sq);
    var sum = mlx.mlx_array_new();
    const v = try sc.res(mlx.mlx_sum_axis(&sum, squared, @intCast(axis), false, sc.s), &sum);
    const n_minus_1: f32 = @floatFromInt(mlx.getShape(x)[axis] - 1);
    return sc.div(v, try sc.scalarLike(v, n_minus_1));
}

/// `mx.pad(x, [(0, 0), ..., (lo, hi)])` with the zero in `x`'s dtype.
fn pad(sc: *Scope, x: A, axis: c_int, low: c_int, high: c_int) !A {
    const axes = [_]c_int{axis};
    const lo = [_]c_int{low};
    const hi = [_]c_int{high};
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_pad(&o, x, &axes, 1, &lo, 1, &hi, 1, try sc.scalarLike(x, 0), "constant", sc.s), &o);
}

fn sqrt(sc: *Scope, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_sqrt(&o, x, sc.s), &o);
}
