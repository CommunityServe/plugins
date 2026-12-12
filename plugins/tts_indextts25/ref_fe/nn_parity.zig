//! Parity test of the IndexTTS-2.5 frontend port's neural slices. It runs `ref_w2v.zig` and `ref_campplus.zig`
//! against the Python-MLX reference (baicai-1145/WIndexTTS's `windextts_mlx/models/`, run by `dump_ref.py`).
//! `dump_ref.py` records the reference's intermediates by module path, and this test reproduces them under the
//! same names.
//!
//! The program is a test binary because Zig 0.17 gives `std.testing.allocator` only to a test build, and a leak
//! fails the run. The test runner takes no arguments, so the paths come from the environment, which
//! `zig build nn-parity` sets:
//!
//!     PARITY_STAGE        `<name>.bin` inputs and `shapes.json`
//!     PARITY_WEIGHTS      w2v_bert.safetensors, campplus.safetensors
//!     PARITY_OUT          this test binary's raw float32 outputs
//!     PARITY_LOG          when set, the kit's log (tensor counts, every refusal) goes to stderr
//!
//!     zig build nn-parity -Dparity-dir=<oracles> -Dfe-weights=<dir> && python ref_fe/nn_compare.py <oracles>
//!
//! Besides the three results (`<out>/w2v_bert.out.npy`, `<out>/w2v_bert.masked.out.npy`, `<out>/campplus.out.npy`),
//! the test binary walks the reference's module tree by hand with the port's modules (`trace*`) and writes every stage
//! `dump_ref.py` records to `<out>/stages/<name>.npy`. The walk ends in the same array `run` returns, bit for bit
//! (`expectBitsEqual`), so a stage that matches its reference file proves the module that produced it.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const weights = @import("mlx_serve").weights.load;
const log = @import("mlx_serve").log;
const w2v = @import("ref_w2v.zig");
const campplus = @import("ref_campplus.zig");
const util = @import("nn_util.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const testing = std.testing;

/// `dump_ref.py`'s `MASKED`: the padding frames at the end of the masked run's mask.
const masked_frames = 7;
const max_dims = 8;

fn env(name: [*:0]const u8, default: []const u8) []const u8 {
    return std.mem.span(std.c.getenv(name) orelse return default);
}

fn requiredEnv(name: [*:0]const u8) ![]const u8 {
    return std.mem.span(std.c.getenv(name) orelse {
        std.debug.print("nn-parity: {s} is not set; run `zig build nn-parity`\n", .{name});
        return error.MissingEnvironment;
    });
}

fn showLog() void {
    if (env("PARITY_LOG", "").len > 0) log.enableStderr();
}

test "w2v_bert: run() and the stage-traced walk agree, and refuse a bad input by name" {
    const alloc = testing.allocator;
    const io = testing.io;
    showLog();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var stage = try Stage.open(io, arena.allocator(), try requiredEnv("PARITY_STAGE"));
    defer stage.close();
    var out = try Out.open(io, arena.allocator(), try requiredEnv("PARITY_OUT"));
    defer out.close();
    var model = try loadW2v(alloc, try requiredEnv("PARITY_WEIGHTS"));
    defer model.deinit(alloc);

    const feat = try stage.load("w2v_bert.feat", .float32);
    defer _ = mlx.mlx_array_free(feat);
    const mask = try stage.load("w2v_bert.mask", .int32);
    defer _ = mlx.mlx_array_free(mask);
    const masked = try stage.maskedMask("w2v_bert.mask", masked_frames);
    defer _ = mlx.mlx_array_free(masked);
    const fs = mlx.getShape(feat);
    const ms = mlx.getShape(mask);
    if (fs.len != 3 or fs[1] != ms[1] or ms.len != 2) return error.BadParityInput;

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const y = try runW2v(alloc, s, &model, feat, mask);
    defer _ = mlx.mlx_array_free(y);
    try out.write("w2v_bert.out", s, y);
    const y_masked = try runW2v(alloc, s, &model, feat, masked);
    defer _ = mlx.mlx_array_free(y_masked);
    try out.write("w2v_bert.masked.out", s, y_masked);

    const traced = try traceW2v(alloc, arena.allocator(), s, &model, &out, feat, mask, "w2v", true);
    defer _ = mlx.mlx_array_free(traced);
    const traced_masked = try traceW2v(alloc, arena.allocator(), s, &model, &out, feat, masked, "w2v_masked", false);
    defer _ = mlx.mlx_array_free(traced_masked);
    try expectBitsEqual(s, y, traced);
    try expectBitsEqual(s, y_masked, traced_masked);

    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    try testing.expectError(error.BadW2vFeatures, model.run(&sc, try sc.reshape(feat, &.{ fs[1], fs[2] }), mask));
    try testing.expectError(error.BadW2vFeatures, model.run(&sc, try sc.slice(feat, 2, 0, fs[2] - 1), mask));
    try testing.expectError(error.BadW2vMask, model.run(&sc, feat, try sc.astype(mask, .float32)));
    try testing.expectError(error.BadW2vMask, model.run(&sc, feat, try sc.slice(mask, 1, 0, ms[1] - 1)));
}

test "campplus: run() and the stage-traced walk agree, and refuse a bad input by name" {
    const alloc = testing.allocator;
    const io = testing.io;
    showLog();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var stage = try Stage.open(io, arena.allocator(), try requiredEnv("PARITY_STAGE"));
    defer stage.close();
    var out = try Out.open(io, arena.allocator(), try requiredEnv("PARITY_OUT"));
    defer out.close();
    var model = try loadCampplus(alloc, try requiredEnv("PARITY_WEIGHTS"));
    defer model.deinit(alloc);

    // `campplus.fbank` is stored without its batch axis: `[298, 80] -> [1, 298, 80]`.
    const fbank_stored = try stage.load("campplus.fbank", .float32);
    defer _ = mlx.mlx_array_free(fbank_stored);
    const ss = mlx.getShape(fbank_stored);
    if (ss.len != 2) return error.BadParityInput;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const fbank = blk: {
        var sc0 = Scope.init(alloc, s);
        defer sc0.deinit();
        break :blk sc0.out(try sc0.reshape(fbank_stored, &.{ 1, ss[0], ss[1] }));
    };
    defer _ = mlx.mlx_array_free(fbank);
    const fs = mlx.getShape(fbank);

    const y = try runCampplus(alloc, s, &model, fbank);
    defer _ = mlx.mlx_array_free(y);
    try out.write("campplus.out", s, y);
    const traced = try traceCampplus(alloc, arena.allocator(), s, &model, &out, fbank);
    defer _ = mlx.mlx_array_free(traced);
    try expectBitsEqual(s, y, traced);

    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    try testing.expectError(error.BadCampplusFbank, model.run(&sc, fbank_stored));
    try testing.expectError(error.BadCampplusFbank, model.run(&sc, try sc.slice(fbank, 2, 0, fs[2] - 1)));
}

test "load refuses a missing or a mis-shaped weight by key" {
    const alloc = testing.allocator;
    showLog();
    var w = weights.Weights.init(alloc);
    defer w.deinit();
    try testing.expectError(error.MissingRefFeWeight, w2v.W2VBert.load(&w));
    try testing.expectError(error.MissingRefFeWeight, campplus.CampPlus.load(&w));

    // The first key each load reads, present but float32 `[1]` where float16 `[160]` / `[32, 3, 3, 1]` is expected.
    const one: f32 = 0;
    const shape = [_]c_int{1};
    const bad = mlx.mlx_array_new_data(&one, &shape, 1, .float32);
    const bad2 = mlx.mlx_array_new_data(&one, &shape, 1, .float32);
    try w.put("feature_projection.layer_norm.weight", bad);
    try w.put("head.conv1.weight", bad2);
    try testing.expectError(error.BadRefFeWeight, w2v.W2VBert.load(&w));
    try testing.expectError(error.BadRefFeWeight, campplus.CampPlus.load(&w));
}

fn loadW2v(alloc: std.mem.Allocator, weights_dir: []const u8) !w2v.W2VBert {
    var w = try weights.loadWeightsFile(alloc, weights_dir, "w2v_bert.safetensors");
    defer w.deinit();
    return w2v.W2VBert.load(&w);
}

fn loadCampplus(alloc: std.mem.Allocator, weights_dir: []const u8) !campplus.CampPlus {
    var w = try weights.loadWeightsFile(alloc, weights_dir, "campplus.safetensors");
    defer w.deinit();
    return campplus.CampPlus.load(&w);
}

/// `W2VBert.run` on the GPU stream; the result is a handle the caller owns.
fn runW2v(alloc: std.mem.Allocator, s: S, model: *const w2v.W2VBert, feat: A, mask: A) !A {
    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    return sc.out(try model.run(&sc, feat, mask));
}

/// `extract_style`'s frame-mean removal, then `CampPlus.run`, on the GPU stream; a handle the caller owns.
fn runCampplus(alloc: std.mem.Allocator, s: S, model: *const campplus.CampPlus, fbank: A) !A {
    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    return sc.out(try model.run(&sc, try campplus.frameMeanRemoved(&sc, fbank)));
}

/// `Wav2Vec2BertConformer.__call__` up to layer 17, every stage of `dump_ref.py` recorded under `prefix` (`w2v` for
/// the all-ones mask, `w2v_masked` for the padded one; only `w2v` records `attn_mask`, the only one dumped).
fn traceW2v(alloc: std.mem.Allocator, a: std.mem.Allocator, s: S, model: *const w2v.W2VBert, out: *const Out, feat: A, mask: A, prefix: []const u8, attn_stage: bool) !A {
    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    const fs = mlx.getShape(feat);
    const x = try sc.astype(feat, .float16);
    try out.stage(s, prefix, "in", x);
    var h: A = undefined;
    {
        var sub = Scope.init(alloc, s);
        defer sub.deinit();
        const proj = try model.fp_projection.forward(&sub, try model.fp_layer_norm.forward(&sub, x));
        try out.stage(s, prefix, "feature_projection", proj);
        h = try sc.keep(sub.out(try w2v.whereZero(&sub, try util.expand(&sub, mask, 2), proj)));
    }
    const attn_mask = try w2v.attentionMask(&sc, mask, fs[0], fs[1]);
    if (attn_stage) try out.stage(s, prefix, "attn_mask", attn_mask);
    for (&model.enc, 0..) |*layer, i| {
        const name = try std.fmt.allocPrint(a, "{s}.encoder_layers.{d}", .{ prefix, i });
        h = try traceLayer(&sc, out, layer, name, h, attn_mask, mask);
    }
    const result = try sc.astype(h, .float32);
    try out.stage(s, prefix, "out", result);
    return sc.out(result);
}

/// `Wav2Vec2BertEncoderLayer.__call__`: its four modules and its own output.
fn traceLayer(sc: *Scope, out: *const Out, layer: *const w2v.EncoderLayer, name: []const u8, x_in: A, attn_mask: A, conv_mask: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const ffn1 = try layer.ffn1.forward(&sub, try layer.ffn1_layer_norm.forward(&sub, x_in));
    try out.stage(sc.s, name, "ffn1", ffn1);
    const x1 = try sub.add(x_in, try sub.mulLike(ffn1, 0.5));
    const attn = try layer.self_attn.forward(&sub, try layer.self_attn_layer_norm.forward(&sub, x1), attn_mask);
    try out.stage(sc.s, name, "self_attn", attn);
    const x2 = try sub.add(x1, attn);
    const conv = try layer.conv_module.forward(&sub, x2, conv_mask);
    try out.stage(sc.s, name, "conv_module", conv);
    const x3 = try sub.add(x2, conv);
    const ffn2 = try layer.ffn2.forward(&sub, try layer.ffn2_layer_norm.forward(&sub, x3));
    try out.stage(sc.s, name, "ffn2", ffn2);
    const y = try layer.final_layer_norm.forward(&sub, try sub.add(x3, try sub.mulLike(ffn2, 0.5)));
    return finish(sc, &sub, out, name, null, y);
}

/// `CAMPPlus.__call__` from `extract_style`'s input, every stage of `dump_ref.py` recorded.
fn traceCampplus(alloc: std.mem.Allocator, a: std.mem.Allocator, s: S, model: *const campplus.CampPlus, out: *const Out, fbank: A) !A {
    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    const x = try campplus.frameMeanRemoved(&sc, fbank);
    try out.stage(s, "campplus", "in", x);
    var h = try traceHead(&sc, out, &model.head, try sc.transpose(x, &.{ 0, 2, 1 }));
    h = try traceTdnn(&sc, out, &model.tdnn, "campplus.xvector.tdnn", h);
    for (0..model.transits.len) |i| {
        for (model.block(i), 0..) |*layer, j| {
            const name = try std.fmt.allocPrint(a, "campplus.xvector.block{d}.tdnnd{d}", .{ i + 1, j + 1 });
            const y = try traceDense(&sc, out, layer, name, h);
            var sub = Scope.init(alloc, s);
            defer sub.deinit();
            h = try sc.keep(sub.out(try sub.concat(&.{ h, y }, 1)));
        }
        const name = try std.fmt.allocPrint(a, "campplus.xvector.transit{d}", .{i + 1});
        h = try traceTransit(&sc, out, &model.transits[i], name, h);
    }
    {
        var sub = Scope.init(alloc, s);
        defer sub.deinit();
        const bn = try model.out_nonlinear.bn.forward(&sub, h);
        try out.stage(s, "campplus.xvector.out_nonlinear", "batchnorm.batchnorm", bn);
        h = try finish(&sc, &sub, out, "campplus.xvector.out_nonlinear", null, try sub.relu(bn));
    }
    h = try step(&sc, campplus.StatsPool.forward, &model.stats, h);
    try out.stage(s, "campplus.xvector", "stats", h);
    h = try traceDenseLayer(&sc, out, &model.dense, h);
    try out.stage(s, "campplus", "xvector", h);
    const result = try sc.astype(h, .float32);
    try out.stage(s, "campplus", "out", result);
    return sc.out(result);
}

/// `FCM.__call__`, `x` `[B, F, T]`.
fn traceHead(sc: *Scope, out: *const Out, head: *const campplus.Fcm, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const name = "campplus.head";
    var y = try util.expand(&sub, x, 1);
    const bn1 = try head.bn1.forward(&sub, try campplus.c2(&sub, &head.conv1, y));
    try out.stage(sc.s, name, "bn1.batchnorm", bn1);
    y = try sub.relu(bn1);
    const groups = [_]struct { name: []const u8, blocks: []const campplus.ResBlock }{
        .{ .name = "layer1", .blocks = &head.layer1 },
        .{ .name = "layer2", .blocks = &head.layer2 },
    };
    for (groups) |g| {
        for (g.blocks, 0..) |*blk, i| {
            const bname = try std.fmt.allocPrint(out.a, "{s}.{s}.{d}", .{ name, g.name, i });
            y = try traceResBlock(&sub, out, blk, bname, y);
        }
        try out.stage(sc.s, name, g.name, y);
    }
    const bn2 = try head.bn2.forward(&sub, try campplus.c2(&sub, &head.conv2, y));
    try out.stage(sc.s, name, "bn2.batchnorm", bn2);
    y = try sub.relu(bn2);
    const sh = mlx.getShape(x);

    const r = try sub.reshape(y, &.{ sh[0], campplus.Fcm.out_channels, sh[2] });
    return finish(sc, &sub, out, name, null, r);
}

/// `BasicResBlock.__call__` in the caller's scope.
fn traceResBlock(sub: *Scope, out: *const Out, blk: *const campplus.ResBlock, name: []const u8, x: A) !A {
    const bn1 = try blk.bn1.forward(sub, try campplus.c2(sub, &blk.conv1, x));
    try out.stage(sub.s, name, "bn1.batchnorm", bn1);
    const relu1 = try sub.relu(bn1);
    const bn2 = try blk.bn2.forward(sub, try campplus.c2(sub, &blk.conv2, relu1));
    try out.stage(sub.s, name, "bn2.batchnorm", bn2);
    var y = bn2;
    if (blk.shortcut) |sh| {
        const sb = try sh.bn.forward(sub, try campplus.c2(sub, &sh.conv, x));
        try out.stage(sub.s, name, "shortcut.1.batchnorm", sb);
        y = try sub.add(y, sb);
    } else {
        y = try sub.add(y, x);
    }
    y = try sub.relu(y);
    try out.stage(sub.s, name, null, y);
    return y;
}

/// `TDNNLayer.__call__`: `nonlinear(_c1(linear, x))`.
fn traceTdnn(sc: *Scope, out: *const Out, layer: *const campplus.Tdnn, name: []const u8, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const lin = try campplus.c1(&sub, &layer.linear, x);
    const n = try traceNonlinear(&sub, out, &layer.nonlinear, name, "nonlinear", lin);
    return finish(sc, &sub, out, name, null, n);
}

/// `TransitLayer.__call__`.
fn traceTransit(sc: *Scope, out: *const Out, layer: *const campplus.Transit, name: []const u8, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const n = try traceNonlinear(&sub, out, &layer.nonlinear, name, "nonlinear", x);
    return finish(sc, &sub, out, name, null, try campplus.c1(&sub, &layer.linear, n));
}

/// `CAMDenseTDNNLayer.__call__`.
fn traceDense(sc: *Scope, out: *const Out, layer: *const campplus.CamDense, name: []const u8, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const n1 = try traceNonlinear(&sub, out, &layer.nonlinear1, name, "nonlinear1", x);
    const lin = try campplus.c1(&sub, &layer.linear1, n1);
    const n2 = try traceNonlinear(&sub, out, &layer.nonlinear2, name, "nonlinear2", lin);
    // CAMLayer.__call__
    const cam = &layer.cam_layer;
    const local = try campplus.c1(&sub, &cam.linear_local, n2);
    const seg = try campplus.avgPoolExpand(&sub, n2);
    const z = try campplus.c1(&sub, &cam.linear1, try sub.add(try meanLast(&sub, n2), seg));
    const m = try sub.sigmoid(try campplus.c1(&sub, &cam.linear2, try sub.relu(z)));
    const y = try sub.mul(local, m);
    try out.stage(sc.s, name, "cam_layer", y);
    return finish(sc, &sub, out, name, null, y);
}

/// `DenseLayer.__call__` on the 2-D `[B, C]` the `xvector` passes it.
fn traceDenseLayer(sc: *Scope, out: *const Out, layer: *const campplus.Dense, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const name = "campplus.xvector.dense";
    const bn = try layer.nonlinear.bn.forward(&sub, try campplus.c1(&sub, &layer.linear, try util.expand(&sub, x, 2)));
    try out.stage(sc.s, name, "nonlinear.batchnorm.batchnorm", bn);
    // "batchnorm_": the Seq is the bare norm, so its output is the norm's.
    try out.stage(sc.s, name, "nonlinear", bn);
    // y[..., 0]: the output's leading axes, not the input's
    const sh = mlx.getShape(bn);
    return finish(sc, &sub, out, name, null, try sub.reshape(bn, &.{ sh[0], sh[1] }));
}

/// `_nonlin`'s Seq: the norm recorded as `<name>.<leaf>.batchnorm.batchnorm`, ReLU after it when the layer has one,
/// the Seq's output as `<name>.<leaf>`. It runs in the caller's scope.
fn traceNonlinear(sub: *Scope, out: *const Out, nl: *const campplus.Nonlinear, name: []const u8, leaf: []const u8, x: A) !A {
    const bn = try nl.bn.forward(sub, x);
    try out.stage(sub.s, name, try std.fmt.allocPrint(out.a, "{s}.batchnorm.batchnorm", .{leaf}), bn);
    const y = if (nl.relu) try sub.relu(bn) else bn;
    try out.stage(sub.s, name, leaf, y);
    return y;
}

/// `forward(module, x)` in a scope of its own, evaluated as `Seq.__call__` does after each item; kept in `sc`.
fn step(sc: *Scope, comptime forward: anytype, module: anytype, x: A) !A {
    var sub = Scope.init(sc.a, sc.s);
    defer sub.deinit();
    const y = sub.out(try forward(module, &sub, x));
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));
    return sc.keep(y);
}

/// A module's output: evaluated before its scope's temporaries go, recorded as the stage `name` (with the leaf
/// left out, the stage is `name` itself), and kept in `sc`.
fn finish(sc: *Scope, sub: *Scope, out: *const Out, name: []const u8, leaf: ?[]const u8, y: A) !A {
    try mlx.check(mlx.mlx_array_eval(y));
    try out.stage(sub.s, name, leaf, y);
    return sc.keep(sub.out(y));
}

/// `x.mean(-1, keepdims=True)`, the module's private `mean`.
fn meanLast(sc: *Scope, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_mean_axis(&o, x, -1, true, sc.s), &o);
}

/// An array brought to the host as contiguous, evaluated float32.
const Host = struct { arr: A, bytes: []const u8 };

fn toHost(s: S, x: A) !Host {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const data = mlx.mlx_array_data_float32(c) orelse return error.NoHostBuffer;
    return .{ .arr = c, .bytes = @as([*]const u8, @ptrCast(data))[0 .. mlx.mlx_array_size(c) * @sizeOf(f32)] };
}

/// `x` and `y` hold the same float32 bits.
fn expectBitsEqual(s: S, x: A, y: A) !void {
    const a = try toHost(s, x);
    defer _ = mlx.mlx_array_free(a.arr);
    const b = try toHost(s, y);
    defer _ = mlx.mlx_array_free(b.arr);
    if (!std.mem.eql(u8, a.bytes, b.bytes)) return error.TraceDiffersFromRun;
}

/// The parity inputs: `<name>.bin` (raw little-endian, no header) in the shape `shapes.json` declares.
const Stage = struct {
    io: std.Io,
    dir: std.Io.Dir,
    a: std.mem.Allocator,
    shapes: std.json.Parsed(std.json.Value),
    dims: [max_dims]c_int = undefined,

    fn open(io: std.Io, a: std.mem.Allocator, path: []const u8) !Stage {
        const dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        errdefer dir.close(io);
        const raw = try dir.readFileAlloc(io, "shapes.json", a, .limited(1 << 20));
        const shapes = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        return .{ .io = io, .dir = dir, .a = a, .shapes = shapes };
    }

    fn close(self: *Stage) void {
        self.dir.close(self.io);
    }

    /// The shape `shapes.json` gives `name`.
    fn shape(self: *Stage, name: []const u8) ![]const c_int {
        const meta = self.shapes.value.object.get(name) orelse return error.UnknownParityInput;
        const dims = meta.object.get("shape") orelse return error.BadShapesFile;
        if (dims != .array or dims.array.items.len == 0 or dims.array.items.len > max_dims) return error.BadShapesFile;
        for (dims.array.items, 0..) |d, i| {
            if (d != .integer or d.integer < 1) return error.BadShapesFile;
            self.dims[i] = @intCast(d.integer);
        }
        return self.dims[0..dims.array.items.len];
    }

    fn load(self: *Stage, name: []const u8, dt: mlx.mlx_dtype) !A {
        const file_name = try std.fmt.allocPrint(self.a, "{s}.bin", .{name});
        const bytes = try self.dir.readFileAlloc(self.io, file_name, self.a, .limited(1 << 28));
        const dims = try self.shape(name);
        return fromBytes(bytes, dims, dt);
    }

    /// `<name>.bin` as int32 with its last `count` entries zeroed, `dump_ref.py`'s masked mask.
    fn maskedMask(self: *Stage, name: []const u8, count: usize) !A {
        const file_name = try std.fmt.allocPrint(self.a, "{s}.bin", .{name});
        const bytes = try self.dir.readFileAllocOptions(self.io, file_name, self.a, .limited(1 << 28), .of(i32), null);
        const dims = try self.shape(name);
        if (dims.len != 2 or dims[1] <= count) return error.BadParityInput;
        const vals = std.mem.bytesAsSlice(i32, bytes);
        @memset(vals[vals.len - count ..], 0);
        return fromBytes(bytes, dims, .int32);
    }
};

/// `bytes` as an array of `dims` and `dt`, refused when the lengths disagree.
fn fromBytes(bytes: []const u8, dims: []const c_int, dt: mlx.mlx_dtype) !A {
    const item: usize = switch (dt) {
        .int32, .float32 => 4,
        .float16 => 2,
        else => return error.UnsupportedParityDtype,
    };
    var n: usize = 1;
    for (dims) |d| n *= @intCast(d);
    if (bytes.len != n * item) return error.BadParityInput;
    return mlx.mlx_array_new_data(bytes.ptr, dims.ptr, @intCast(dims.len), dt);
}

/// This test binary's outputs: the results in the output directory, the stages in its `stages/`.
const Out = struct {
    io: std.Io,
    a: std.mem.Allocator,
    root: std.Io.Dir,
    stages: std.Io.Dir,

    fn open(io: std.Io, a: std.mem.Allocator, path: []const u8) !Out {
        const root = try std.Io.Dir.cwd().createDirPathOpen(io, path, .{});
        errdefer root.close(io);
        const stages = try root.createDirPathOpen(io, "stages", .{});
        return .{ .io = io, .a = a, .root = root, .stages = stages };
    }

    fn close(self: *Out) void {
        self.stages.close(self.io);
        self.root.close(self.io);
    }

    /// `x` as raw float32 to `<name>.npy` in the output directory.
    fn write(self: *const Out, name: []const u8, s: S, x: A) !void {
        try self.put(self.root, name, s, x);
    }

    /// Stage `<prefix>.<leaf>` (with no leaf, the stage is `prefix` itself) as raw float32 in `stages/`.
    fn stage(self: *const Out, s: S, prefix: []const u8, leaf: ?[]const u8, x: A) !void {
        const name = if (leaf) |l| try std.fmt.allocPrint(self.a, "{s}.{s}", .{ prefix, l }) else prefix;
        try self.put(self.stages, name, s, x);
    }

    fn put(self: *const Out, dir: std.Io.Dir, name: []const u8, s: S, x: A) !void {
        const h = try toHost(s, x);
        defer _ = mlx.mlx_array_free(h.arr);
        const file_name = try std.fmt.allocPrintSentinel(self.a, "{s}.npy", .{name}, 0);
        const file = try dir.createFile(self.io, file_name, .{});
        defer file.close(self.io);
        try file.writeStreamingAll(self.io, h.bytes);
    }
};
