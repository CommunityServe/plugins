//! The forward against the float64 reference on the Metal device: the proof geometry's seeded f32 pack through the
//! plugin's own load and forward, a plain dense cache (K/V grown by concatenation; a sliding layer's view its last
//! `keep` rows), every logit of a whole prompt (in one attention piece and in many), of token-by-token decode and of
//! a two-chunk prompt within `tol` of `reference.run`. The prompt passes the indexer's threshold, so the selected-keys
//! path, the sliding window, the sinks, the routed clamp and the hyper-connections all reach the logits; the
//! reference's own test shows each planted defect (no sink, rope halves, the own-group rule, dense past the threshold,
//! no clamp) moves them by more than ten times `tol`.
//! copied_from: CommunityServe/plugins plugins/inkling2/src/gpu_tests.zig (`DenseOps`, `Proof`); edits: no
//! conv state, Hy4's checks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const config = @import("../config.zig");
const reference = @import("reference.zig");
const plugin = @import("../plugin.zig");
const load_mod = @import("load.zig");
const hc = @import("hc.zig");
const model = @import("model.zig");

const testing = std.testing;

const gpa = std.heap.c_allocator;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

/// The bar: f32 (no TF32) against f64 over 4 layers.
pub const tol = reference.tol;

pub const Arrays = std.StringHashMapUnmanaged(mlx.mlx_array);

pub fn sourceGet(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
    const m: *const Arrays = @ptrCast(@alignCast(ctx.?));
    const a = m.get(name.slice()) orelse return .{};
    return .{ .ctx = a.ctx };
}

/// One sequence's dense cache, with each layer's `.conv` and `.ssm` states.
pub const Dense = struct {
    // Reference only: round writes independently and retain f32 backing for the normal f32 reader.
    round_writes: ?mlx.mlx_dtype = null,
    k: [config.max_layers]mlx.mlx_array = @splat(.{ .ctx = null }),
    v: [config.max_layers]mlx.mlx_array = @splat(.{ .ctx = null }),
    conv: [config.max_layers]mlx.mlx_array = @splat(.{ .ctx = null }),
    ssm: [config.max_layers]mlx.mlx_array = @splat(.{ .ctx = null }),

    pub fn deinit(d: *Dense) void {
        for (&d.k, &d.v, &d.conv, &d.ssm) |*k, *v, *cv, *sm| {
            if (k.ctx != null) _ = mlx.mlx_array_free(k.*);
            if (v.ctx != null) _ = mlx.mlx_array_free(v.*);
            if (cv.ctx != null) _ = mlx.mlx_array_free(cv.*);
            if (sm.ctx != null) _ = mlx.mlx_array_free(sm.*);
        }
    }

    /// Every layer's K/V cut to its first `n` rows, the states left as they are (an engine's truncate).
    pub fn truncate(d: *Dense, n: u32, s: abi.Stream) !void {
        for (&d.k, &d.v) |*k, *v| for ([_]*mlx.mlx_array{ k, v }) |x| {
            if (x.ctx == null or mlx.getShape(x.*)[2] <= n) continue;
            const sh = mlx.getShape(x.*);
            var r = mlx.mlx_array_new();
            const start = [_]c_int{ 0, 0, 0, 0 };
            const stop = [_]c_int{ sh[0], sh[1], @intCast(n), sh[3] };
            const strides = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&r, x.*, &start, 4, &stop, 4, &strides, 4, .{ .ctx = s.ctx }));
            _ = mlx.mlx_array_free(x.*);
            x.* = r;
        };
    }
};

fn dense(h: abi.Handle) *Dense {
    return @ptrCast(@alignCast(h.?));
}

fn grow(old: *mlx.mlx_array, x: abi.Array, s: abi.Stream) !void {
    var r = mlx.mlx_array_new();
    if (old.ctx == null) {
        _ = mlx.mlx_array_set(&r, .{ .ctx = x.ctx });
    } else {
        const arr = [_]mlx.mlx_array{ old.*, .{ .ctx = x.ctx } };
        const vec = mlx.mlx_vector_array_new_data(&arr, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&r, vec, 2, .{ .ctx = s.ctx }));
        _ = mlx.mlx_array_free(old.*);
    }
    old.* = r;
}

fn tail(x: mlx.mlx_array, keep: u32, s: abi.Stream) !abi.Array {
    const sh = mlx.getShape(x);
    const n = sh[2];
    const from: c_int = if (keep == 0 or keep >= n) 0 else n - @as(c_int, @intCast(keep));
    var r = mlx.mlx_array_new();
    const start = [_]c_int{ 0, 0, from, 0 };
    const stop = [_]c_int{ sh[0], sh[1], n, sh[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&r, x, &start, 4, &stop, 4, &strides, 4, .{ .ctx = s.ctx }));
    return .{ .ctx = r.ctx };
}

pub const DenseOps = struct {
    fn len(h: abi.Handle, layer: u32) callconv(.c) u64 {
        const k = dense(h).k[layer];
        return if (k.ctx == null) 0 else @intCast(mlx.getShape(k)[2]);
    }
    fn append(h: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        const d = dense(h);
        if (d.round_writes) |dt| {
            var g = kit.mlx_ops.Graph.init(gpa, .{ .ctx = s.ctx });
            defer g.deinit();
            const rk = g.astype(.{ .ctx = k.ctx }, dt) catch return abi.Verdict.refuse(.failed, "round K");
            const rv = g.astype(.{ .ctx = v.ctx }, dt) catch return abi.Verdict.refuse(.failed, "round V");
            const wk = g.astype(rk, .float32) catch return abi.Verdict.refuse(.failed, "widen K");
            const wv = g.astype(rv, .float32) catch return abi.Verdict.refuse(.failed, "widen V");
            d.round_writes = null;
            defer d.round_writes = dt;
            return append(h, layer, .{ .ctx = wk.ctx }, .{ .ctx = wv.ctx }, keep, s, out);
        }
        grow(&d.k[layer], k, s) catch return abi.Verdict.refuse(.failed, "dense: append");
        grow(&d.v[layer], v, s) catch return abi.Verdict.refuse(.failed, "dense: append");
        out.* = .{ .owned = true, .k = tail(d.k[layer], keep, s) catch return abi.Verdict.refuse(.failed, "dense: view"), .v = tail(d.v[layer], keep, s) catch return abi.Verdict.refuse(.failed, "dense: view") };
        return .ok;
    }
    fn appendRing(h: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, _: u32, _: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        return append(h, layer, k, v, keep, s, out);
    }
    fn view(h: abi.Handle, layer: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        const d = dense(h);
        out.* = .{ .owned = true, .k = tail(d.k[layer], 0, s) catch return abi.Verdict.refuse(.failed, "dense: view"), .v = tail(d.v[layer], 0, s) catch return abi.Verdict.refuse(.failed, "dense: view") };
        return .ok;
    }
    fn release(v: *abi.KvView) callconv(.c) void {
        if (v.owned) {
            _ = mlx.mlx_array_free(.{ .ctx = v.k.ctx });
            _ = mlx.mlx_array_free(.{ .ctx = v.v.ctx });
        }
        v.* = .{};
    }
    fn appendRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) abi.Verdict {
        return abi.Verdict.refuse(.unsupported, "dense: no batched rows");
    }
    fn state(h: abi.Handle, layer: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
        return switch (slot) {
            .conv => .{ .ctx = dense(h).conv[layer].ctx },
            .ssm => .{ .ctx = dense(h).ssm[layer].ctx },
            else => .{},
        };
    }
    fn setState(h: abi.Handle, layer: u32, slot: abi.StateSlot, value: abi.Array) callconv(.c) abi.Verdict {
        const d = dense(h);
        const dst = switch (slot) {
            .conv => &d.conv[layer],
            .ssm => &d.ssm[layer],
            else => return abi.Verdict.refuse(.unsupported, "dense: conv and ssm states only"),
        };
        var r: mlx.mlx_array = .{ .ctx = null };
        if (value.ctx != null) {
            r = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&r, .{ .ctx = value.ctx });
        }
        if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
        dst.* = r;
        return .ok;
    }
    fn stateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
        return .{};
    }
    fn setStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) abi.Verdict {
        return abi.Verdict.refuse(.unsupported, "dense: no batched rows");
    }
    pub const table: abi.CacheOps = .{
        .len = len,
        .append = append,
        .append_ring = appendRing,
        .view = view,
        .release = release,
        .append_rows = appendRows,
        .state = state,
        .set_state = setState,
        .state_rows = stateRows,
        .set_state_rows = setStateRows,
    };
};

/// The proof pack loaded through the plugin's own table.
pub const Proof = struct {
    arena: std.heap.ArenaAllocator,
    arrays: Arrays = .empty,
    parsed: abi.Parsed = .{},
    model: *anyopaque,
    want: [][]f64,

    pub fn init() !*Proof {
        return make(reference.proof_config_json, &reference.proof_tokens, true, false, null);
    }

    /// The pack of the proof geometry `json` (a config.json `reference.run` models).
    pub fn initWith(json: []const u8) !*Proof {
        return make(json, &reference.proof_tokens, true, false, null);
    }

    /// The proof geometry's pack, `fused`: loaded with `Model.hc_fused`.
    pub fn initFused(fused: bool) !*Proof {
        return make(reference.proof_config_json, &reference.proof_tokens, true, fused, null);
    }

    /// The pack of `json`, loaded with `Model.hc_fused` set to `fused`.
    pub fn open(json: []const u8, fused: bool) !*Proof {
        return make(json, &reference.proof_tokens, true, fused, null);
    }

    /// The pack of `json` (with its Engram's fields) carrying `eng`'s Engram, loaded with `Model.hc_fused` set to
    /// `fused`; the reference applies `eng.ref` at its Engram layers.
    pub fn openEngram(json: []const u8, fused: bool, eng: *const EngramPack) !*Proof {
        return make(json, &reference.proof_tokens, true, fused, eng);
    }

    /// The pack of the proof config `json_in` (seeded weights), and the reference's logits for `tokens` (`want`
    /// empty without `with_reference`).
    pub fn initRun(json_in: []const u8, tokens: []const u32, with_reference: bool) !*Proof {
        return make(json_in, tokens, with_reference, false, null);
    }

    /// The pack of `json_in` (seeded weights) loaded with `Model.hc_fused` set to `fused`, the cache f32,
    /// and the reference's logits for `tokens` (empty without `with_reference`); `eng`: the pack's Engram.
    fn make(json_in: []const u8, tokens: []const u32, with_reference: bool, fused: bool, eng: ?*const EngramPack) !*Proof {
        return makeWithAffine(json_in, tokens, with_reference, fused, eng, .none);
    }

    const AffineFixture = enum { none, dense, quantized };

    fn makeWithAffine(json_in: []const u8, tokens: []const u32, with_reference: bool, fused: bool, eng: ?*const EngramPack, affine: AffineFixture) !*Proof {
        // The reference is plain f32 against f64: MLX's f32 matmuls must not round to TF32 (~1e-3) on NAX. A run that
        // sets it (the TF32 run of the idxcache proofs) keeps its own.
        try tf32Default("Proof.make");
        startPass();
        // the fused hyper-connections as asked for this load only (the parse keeps them in `Config.opts`)
        const held = config.options.hc_fused;
        config.options.hc_fused = fused;
        defer config.options.hc_fused = held;
        const p = try gpa.create(Proof);
        p.arena = std.heap.ArenaAllocator.init(gpa);
        const a = p.arena.allocator();
        const json = try a.dupe(u8, json_in);
        const c = try configOf(json);
        const w = try reference.randomWeights(a, &c, 7);
        if (affine == .dense) {
            for (w.layers) |layer| {
                for ([_][]f64{ layer.e_gate, layer.e_up, layer.e_down }) |weights| {
                    for (weights) |*value| value.* = @as(f64, @floatFromInt(affineNibble(value.*))) / 8 - 1;
                }
            }
        }
        const er: ?reference.EngramRef = if (eng) |e| e.ref else null;
        p.want = if (with_reference) try reference.runEngram(a, &c, &w, tokens, .none, null, er) else &.{};
        p.arrays = .empty;
        if (eng) |e| try e.put(e.ctx, a, &p.arrays);
        if (affine == .quantized) {
            for (w.layers, 0..) |layer, i| {
                if (c.dense_mlp[i]) continue;
                try putAffineBank(a, &p.arrays, i, "gate_proj", layer.e_gate, c.num_experts);
                try putAffineBank(a, &p.arrays, i, "up_proj", layer.e_up, c.num_experts);
                try putAffineBank(a, &p.arrays, i, "down_proj", layer.e_down, c.num_experts);
            }
        }
        for (try reference.packTensors(a, &c, &w)) |t| {
            if (affine == .quantized and std.mem.indexOf(u8, t.name, ".mlp.experts.") != null) continue;
            var shape: [4]c_int = undefined;
            for (t.shape, 0..) |d, i| shape[i] = @intCast(d);
            const arr = mlx.mlx_array_new_data(t.data.ptr, &shape, @intCast(t.shape.len), .float32);
            try p.arrays.put(a, t.name, arr);
        }
        const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
        const dir = mem.packDir();
        p.parsed = .{};
        if (!config.parse(&dir, abi.Str.of(json), .{}, null, false, &p.parsed).isOk()) return error.ParseRefused;
        const src: quant_abi.Source = .{ .ctx = &p.arrays, .get = sourceGet };
        const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of(if (eng) |e| e.dir else "/nonexistent"), .dir = &dir, .parsed = &p.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx }, .weights = &src };
        var v: abi.Verdict = .ok;
        p.model = plugin.table.load(&ctx, &v) orelse return error.LoadRefused;
        return p;
    }
    pub fn deinit(p: *Proof) void {
        plugin.table.unload(p.model);
        var it = p.arrays.valueIterator();
        while (it.next()) |a| _ = mlx.mlx_array_free(a.*);
        config.freeParsed(&p.parsed);
        p.arena.deinit();
        gpa.destroy(p);
    }

    /// Logits for `tokens` at `pos` on `cache`, every row, as f32 rows.
    pub fn forward(p: *Proof, cache: *Dense, tokens: []const u32, pos: u32) ![]f32 {
        const handles = [_]abi.Handle{cache};
        const positions = [_]u32{pos};
        const f: abi.Forward = .{
            .mode = if (tokens.len > 1) .prefill else .decode,
            .logits = .all_rows,
            .rows = @intCast(tokens.len),
            .tokens = .of(tokens),
            .positions = .of(&positions),
            .caches = .of(&handles),
            .cache_ops = &DenseOps.table,
        };
        var out: abi.ForwardOut = .{};
        const v = plugin.table.forward(p.model, &f, &out);
        if (!v.isOk()) {
            std.debug.print("hy4f gpu: forward refused: {s}\n", .{v.why.slice()});
            return error.ForwardRefused;
        }
        const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        const data = mlx.mlx_array_data_float32(logits) orelse return error.NoData;
        return p.arena.allocator().dupe(f32, data[0..mlx.mlx_array_size(logits)]);
    }

    /// The largest gap between `got` (rows from `first`) and the reference's logits.
    pub fn gap(p: *const Proof, got: []const f32, first: usize) f64 {
        const want = p.want;
        const v = want[0].len;
        var m: f64 = 0;
        for (0..got.len / v) |r| for (0..v) |j| {
            m = @max(m, @abs(@as(f64, got[r * v + j]) - want[first + r][j]));
        };
        return m;
    }
};

fn affineNibble(value: f64) u32 {
    return @intFromFloat(@round(@min(@max((value + 1) * 8, 0), 15)));
}

fn putAffineBank(a: std.mem.Allocator, arrays: *Arrays, layer: usize, projection: []const u8, values: []const f64, experts: u32) !void {
    const words = try a.alloc(u32, values.len / 8);
    for (words, 0..) |*word, i| {
        word.* = 0;
        for (0..8) |j| word.* |= affineNibble(values[i * 8 + j]) << @as(u5, @intCast(j * 4));
    }
    const scales = try a.alloc(f32, values.len / 64);
    const biases = try a.alloc(f32, values.len / 64);
    @memset(scales, 0.125);
    @memset(biases, -1);
    const prefix = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{s}", .{ layer, projection });
    const n: c_int = @intCast(experts);
    try arrays.put(a, try std.fmt.allocPrint(a, "{s}.weight", .{prefix}), mlx.mlx_array_new_data(words.ptr, &.{ n, 64, 8 }, 3, .uint32));
    try arrays.put(a, try std.fmt.allocPrint(a, "{s}.scales", .{prefix}), mlx.mlx_array_new_data(scales.ptr, &.{ n, 64, 1 }, 3, .float32));
    try arrays.put(a, try std.fmt.allocPrint(a, "{s}.biases", .{prefix}), mlx.mlx_array_new_data(biases.ptr, &.{ n, 64, 1 }, 3, .float32));
}

test "hy4f gpu: affine expert banks match the dense dequantized fixture" {
    if (skip()) return error.SkipZigTest;
    const json = try std.mem.replaceOwned(u8, testing.allocator, reference.proof_config_json, "\"moe_intermediate_size\":8,\"routed_expert_hidden_size\":12", "\"moe_intermediate_size\":64,\"routed_expert_hidden_size\":64");
    defer testing.allocator.free(json);
    const tokens = &reference.proof_tokens;
    const dense_model = try Proof.makeWithAffine(json, tokens, false, false, null, .dense);
    defer dense_model.deinit();
    const affine_model = try Proof.makeWithAffine(json, tokens, false, false, null, .quantized);
    defer affine_model.deinit();
    const layer = &loaded(affine_model).m.layers[1];
    try testing.expectEqual(@as(u32, 4), layer.mlp.moe.experts.gate.qp.bits);
    try testing.expectEqual(@as(u32, 64), layer.mlp.moe.experts.gate.qp.group_size);
    var dense_cache: Dense = .{};
    defer dense_cache.deinit();
    var affine_cache: Dense = .{};
    defer affine_cache.deinit();
    const prompt = tokens[0 .. tokens.len - 1];
    const expected = try dense_model.forward(&dense_cache, prompt, 0);
    const got = try affine_model.forward(&affine_cache, prompt, 0);
    try testing.expectEqual(expected.len, got.len);
    try testing.expect(spread(expected, got) < 0.002);
    const tail_tokens = tokens[tokens.len - 1 ..];
    const expected_tail = try dense_model.forward(&dense_cache, tail_tokens, @intCast(prompt.len));
    const got_tail = try affine_model.forward(&affine_cache, tail_tokens, @intCast(prompt.len));
    try testing.expect(spread(expected_tail, got_tail) < 0.002);
}

/// What a pack's Engram adds to a proof (src/engram_gemv_test.zig, src/dfly_gpu_tests.zig, src/engram_ahead_test.zig):
/// its tensors (`put` adds them to the proof's source map, which then owns them), the folder of its table (the load's
/// model folder) and the float64 update the reference applies.
pub const EngramPack = struct {
    ctx: *const anyopaque,
    put: *const fn (ctx: *const anyopaque, a: std.mem.Allocator, arrays: *Arrays) anyerror!void,
    dir: []const u8,
    ref: reference.EngramRef,
};

/// The config `json` as the plugin parses it.
fn configOf(json: []const u8) !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, true, &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

pub fn loaded(p: *const Proof) *load_mod.Loaded {
    return @ptrCast(@alignCast(p.model));
}

/// MLX's TF32 setting for this test process (`MLX_ENABLE_TF32`). MLX reads the variable once a process: the first
/// `config::get("MLX_ENABLE_TF32", 1)` (mlx/config.cpp, at its first f32 matmul or quantized matmul) keeps the value
/// in its global configs, and later changes to the environment do not move it. The proofs set it up before their first
/// load (`tf32Default`, `tf32Off`), so the value held here at the first of those is MLX's; after that neither touches
/// the environment again, so the environment (and the dylib's own reads, `sparse_sk.available`) keep agreeing with MLX.
/// Every test that branches on TF32 reads this.
pub fn tf32Run() bool {
    if (tf32_held == null) tf32_held = @import("sparse_sk.zig").tf32();
    return tf32_held.?;
}

var tf32_held: ?bool = null;

/// TF32 off for the process unless the run set it (`MLX_ENABLE_TF32` unset: 0), where MLX has not read it yet; then
/// held (`tf32Run`) and asserted against MLX's own matmul (`expectTf32State`, `what` the caller's set-up).
pub fn tf32Default(what: []const u8) !void {
    if (tf32_held == null) _ = setenv("MLX_ENABLE_TF32", "0", 0);
    try expectTf32State(tf32Run(), what);
}

/// TF32 off for the process where the run did not set it (as `tf32Default`: the variable is written only where it is
/// unset, never overwritten, so a process the run set to TF32 on stays on and says so); then held and asserted.
pub fn tf32Off(what: []const u8) !void {
    try tf32Default(what);
}

/// Whether this process's MLX runs its f32 matmuls with reduced (TF32) operands, read from MLX's own output: MLX caches
/// MLX_ENABLE_TF32 at its first read and exports no way to read it back. x = 1 + 2^-15 (not a TF32 value) at 2 rows
/// against ones, K 64, N 64 (MLX's regular NAX GEMM with TF32 on, its f32 GEMM off): f32 sums give exactly 64 + 2^-9,
/// reduced operands exactly 64; anything else is refused by name.
/// copied_from: plugins/hy4f/src/engram/gpu_test.zig `mlxReducedMatmul` (`ops` named locally)
pub fn mlxReducedMatmul() !bool {
    const ops = kit.mlx_ops;
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const xs: [2 * 64]f32 = @splat(1 + 0x1p-15);
    const ws: [64 * 64]f32 = @splat(1);
    const y = try g.matmul(try g.fromSlice(f32, &xs, &.{ 2, 64 }), try g.fromSlice(f32, &ws, &.{ 64, 64 }));
    try ops.eval(y);
    const d = (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0];
    if (d == 64 + 0x1p-9) return false;
    if (d == 64) return true;
    std.debug.print("hy4f gpu: TF32 probe: MLX's 2-row f32 matmul gave {e}, neither f32's nor reduced operands'\n", .{d});
    return error.Tf32ProbeUnclear;
}

/// `what` claims MLX's TF32 setting `claim` (on: MLX's f32 matmuls take reduced operands where the GPU has the tensor
/// units its TF32 GEMM runs on): MLX's own matmul (`mlxReducedMatmul`) must have run that way, else the proof ran the
/// other state. Prints one `hy4f tf32 state` line.
/// copied_from: plugins/hy4f/src/engram/gpu_test.zig `expectTf32State` (the claim passed in, not read)
pub fn expectTf32State(claim: bool, what: []const u8) !void {
    const want = claim and kit.blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable();
    const ran = try mlxReducedMatmul();
    std.debug.print("hy4f tf32 state {s}: claimed TF32 {s}, MLX's f32 matmul ran {s} {s}\n", .{ what, if (claim) "on" else "off", if (ran) "reduced" else "f32", if (want == ran) "PASS" else "FAIL" });
    try testing.expectEqual(want, ran);
}

pub fn skip() bool {
    startPass();
    return mlx.noGpuBackend() or mlx.virtualGpu();
}

/// The options this process starts from (build.zig `Pass`), set once before its first proof: every option off but the
/// pass's. A proof that changes `config.options` puts back what it found.
pub fn startPass() void {
    if (started) return;
    started = true;
    const pass = @import("hy4f_test_pass");
    config.options.idx_cache = pass.idx_cache;
    if (pass.fused_finishes) {
        config.options.gate_fused = true;
        config.options.swiglu_fused = true;
        config.options.qb_rope_fused = true;
    }
}

var started = false;

fn expectClose(p: *const Proof, got: []const f32, first: usize, what: []const u8) !void {
    const g = p.gap(got, first);
    std.debug.print("hy4f gpu: {s}: max |logit - reference| {e} (bar {e})\n", .{ what, g, tol });
    try testing.expect(g <= tol);
}

test "hy4f gpu: a whole prompt's logits match the float64 reference, in one attention piece and in many" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    {
        var cache: Dense = .{};
        defer cache.deinit();
        try expectClose(p, try p.forward(&cache, &reference.proof_tokens, 0), 0, "whole prompt, one piece");
    }
    // pieces of a few query rows each: the selection and the window run piece by piece
    loaded(p).m.attn_piece_bytes = 3 * 31 * 4 * 4;
    var cache: Dense = .{};
    defer cache.deinit();
    try expectClose(p, try p.forward(&cache, &reference.proof_tokens, 0), 0, "whole prompt, many pieces");
}

test "hy4f gpu: token-by-token decode matches the float64 reference at every position" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    var cache: Dense = .{};
    defer cache.deinit();
    var worst: f64 = 0;
    for (reference.proof_tokens, 0..) |t, i| {
        const got = try p.forward(&cache, &.{t}, @intCast(i));
        worst = @max(worst, p.gap(got, i));
    }
    std.debug.print("hy4f gpu: decode: max |logit - reference| {e} (bar {e})\n", .{ worst, tol });
    try testing.expect(worst <= tol);
}

test "hy4f gpu: a two-chunk prompt (the second past the indexer's threshold) matches the float64 reference" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    var cache: Dense = .{};
    defer cache.deinit();
    const toks = &reference.proof_tokens;
    try expectClose(p, try p.forward(&cache, toks[0..9], 0), 0, "chunk 1 of 2 (9 rows)");
    try expectClose(p, try p.forward(&cache, toks[9..], 9), 9, "chunk 2 of 2 (21 rows)");
}

// The Engram's id history in the slot's cache state: the last two ids across forwards, none at position 0, and a
// slot past position 0 that lost its state refused by name (the red check: a history silently empty there would hash
// the wrong n-grams).
test "hy4f gpu: the Engram id history keeps the slot's last two ids across forwards and refuses a lost state" {
    if (skip()) return error.SkipZigTest;
    const hook = @import("engram_hook.zig");
    var cache: Dense = .{};
    defer cache.deinit();
    var hb: [2]u32 = undefined;
    try testing.expectError(error.Hy4fEngramHistoryMissing, hook.history(&DenseOps.table, &cache, 3, &hb));
    try testing.expectEqual(@as(usize, 0), (try hook.history(&DenseOps.table, &cache, 0, &hb)).len);
    try hook.setHistory(&DenseOps.table, &cache, &.{}, &.{5});
    try testing.expectEqualSlices(u32, &.{5}, try hook.history(&DenseOps.table, &cache, 1, &hb));
    try hook.setHistory(&DenseOps.table, &cache, &.{5}, &.{ 6, 7, 119999 });
    try testing.expectEqualSlices(u32, &.{ 7, 119999 }, try hook.history(&DenseOps.table, &cache, 4, &hb));
    try hook.setHistory(&DenseOps.table, &cache, &.{ 7, 119999 }, &.{120831});
    try testing.expectEqualSlices(u32, &.{ 119999, 120831 }, try hook.history(&DenseOps.table, &cache, 5, &hb));
    // a new sequence on the same cache at position 0 starts empty
    try testing.expectEqual(@as(usize, 0), (try hook.history(&DenseOps.table, &cache, 0, &hb)).len);
}

// ── `Model.hc_fused` (src/hc.zig) ──

/// `tokens` in chunks of `w` rows from position 0 on a fresh cache: the largest gap to the reference over every row.
fn chunked(p: *Proof, w: usize) !f64 {
    var cache: Dense = .{};
    defer cache.deinit();
    const toks = &reference.proof_tokens;
    var worst: f64 = 0;
    var i: usize = 0;
    while (i < toks.len) : (i += w) {
        const j = @min(toks.len, i + w);
        worst = @max(worst, p.gap(try p.forward(&cache, toks[i..j], @intCast(i)), i));
    }
    return worst;
}

test "hy4f gpu: fused hc: a whole prompt, two chunks, decode and chunks of 1..16 rows match the float64 reference" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.initFused(true);
    defer p.deinit();
    try testing.expect(loaded(p).m.hc_fused);
    {
        var cache: Dense = .{};
        defer cache.deinit();
        try expectClose(p, try p.forward(&cache, &reference.proof_tokens, 0), 0, "fused: whole prompt, op-chain mixes");
    }
    {
        const keep_min = hc.mixes_min_rows;
        hc.mixes_min_rows = 0;
        defer hc.mixes_min_rows = keep_min;
        var cache: Dense = .{};
        defer cache.deinit();
        try expectClose(p, try p.forward(&cache, &reference.proof_tokens, 0), 0, "fused: whole prompt, mixes kernel");
    }
    {
        var cache: Dense = .{};
        defer cache.deinit();
        const toks = &reference.proof_tokens;
        try expectClose(p, try p.forward(&cache, toks[0..9], 0), 0, "fused: chunk 1 of 2 (9 rows, one launch a site)");
        try expectClose(p, try p.forward(&cache, toks[9..], 9), 9, "fused: chunk 2 of 2 (21 rows)");
    }
    var worst: f64 = 0;
    for (1..@as(usize, hc.pre_max_rows) + 1) |w| {
        const g = try chunked(p, w);
        std.debug.print("hy4f gpu: fused: chunks of {d} rows: max |logit - reference| {e}\n", .{ w, g });
        worst = @max(worst, g);
    }
    std.debug.print("hy4f gpu: fused: chunks of 1..16 rows (1 = decode): max |logit - reference| {e} (bar {e})\n", .{ worst, tol });
    try testing.expect(worst <= tol);
}

fn logitDiff(what: []const u8, x: []const f32, y: []const f32) void {
    var m: f64 = 0;
    var n: usize = 0;
    for (x, y) |u, v| {
        m = @max(m, @abs(@as(f64, u) - v));
        n += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    }
    std.debug.print("hy4f gpu: fused vs composed {s}: max |logit diff| {e}, {d} of {d} logits differ\n", .{ what, m, n, x.len });
}

test "hy4f gpu: fused hc against the composed path: the logits of a whole prompt and of decode" {
    if (skip()) return error.SkipZigTest;
    const pc = try Proof.initFused(false);
    defer pc.deinit();
    const pf = try Proof.initFused(true);
    defer pf.deinit();
    try testing.expect(!loaded(pc).m.hc_fused and loaded(pf).m.hc_fused);
    const toks = &reference.proof_tokens;
    var c1: Dense = .{};
    defer c1.deinit();
    var c2: Dense = .{};
    defer c2.deinit();
    const a = try pc.forward(&c1, toks, 0);
    const b = try pf.forward(&c2, toks, 0);
    std.debug.print("hy4f gpu: composed whole prompt vs float64 {e}, fused {e}\n", .{ pc.gap(a, 0), pf.gap(b, 0) });
    logitDiff("whole prompt", a, b);
    var d1: Dense = .{};
    defer d1.deinit();
    var d2: Dense = .{};
    defer d2.deinit();
    var da: std.ArrayList(f32) = .empty;
    defer da.deinit(gpa);
    var db: std.ArrayList(f32) = .empty;
    defer db.deinit(gpa);
    for (toks, 0..) |t, i| {
        try da.appendSlice(gpa, try pc.forward(&d1, &.{t}, @intCast(i)));
        try db.appendSlice(gpa, try pf.forward(&d2, &.{t}, @intCast(i)));
    }
    logitDiff("decode", da.items, db.items);
}

// An Engram layer reads the whole streams: on the one-launch path the pending expand is materialized first. Layers 1
// and 2 marked as Engram layers (no Engram is served, so the layer adds nothing) keep decode on the reference; handing
// them the stale stream (the pending expand dropped) must move the logits past ten times the bar.
test "hy4f gpu: fused hc: an Engram layer's materialize point keeps decode on the reference; the stale stream fails" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.initFused(true);
    defer p.deinit();
    defer hc.fault = .none;
    loaded(p).m.cfg.engram[1] = true;
    loaded(p).m.cfg.engram[2] = true;
    const g = try chunked(p, 1);
    std.debug.print("hy4f gpu: fused: decode with Engram layers 1, 2: max |logit - reference| {e} (bar {e})\n", .{ g, tol });
    try testing.expect(g <= tol);
    hc.fault = .stale_engram;
    const r = try chunked(p, 1);
    std.debug.print("hy4f gpu: hc red stale Engram stream: {e} = {d:.0}x the bar\n", .{ r, r / tol });
    try testing.expect(r > 10 * tol);
}

// Both options together: under `Model.hc_fused` the kept group keys (`Config.idx_cache`) still give the
// float64 reference's logits, and bit for bit the logits without them.
test "hy4f gpu: fused hc with the kept group keys: chunks of 1..16 rows match the reference and the cache-off logits bit for bit" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.initFused(true);
    defer p.deinit();
    const m = &loaded(p).m;
    defer m.cfg.idx_cache = false;
    m.idx_pool_groups = 1;
    const toks = &reference.proof_tokens;
    var worst: f64 = 0;
    var differ: usize = 0;
    var n: usize = 0;
    for ([_]usize{ 1, 2, 5, 9, 16, 30 }) |w| {
        var off: Dense = .{};
        defer off.deinit();
        var on: Dense = .{};
        defer on.deinit();
        var i: usize = 0;
        while (i < toks.len) : (i += w) {
            const j = @min(toks.len, i + w);
            m.cfg.idx_cache = false;
            const a = try p.forward(&off, toks[i..j], @intCast(i));
            m.cfg.idx_cache = true;
            const b = try p.forward(&on, toks[i..j], @intCast(i));
            worst = @max(worst, p.gap(b, i));
            for (a, b) |x, y| differ += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
            n += a.len;
        }
    }
    std.debug.print("hy4f gpu: fused + idxcache: chunks of 1, 2, 5, 9, 16, 30 rows: max |logit - reference| {e} (bar {e}); {d} of {d} logits differ from cache off\n", .{ worst, tol, differ, n });
    try testing.expect(worst <= tol);
    try testing.expectEqual(@as(usize, 0), differ);
}

// ── `Model.attn_sparse`: attention over only the keys each query may see ──

/// The largest gap between two runs' logits.
pub fn spread(x: []const f32, y: []const f32) f64 {
    var m: f64 = 0;
    for (x, y) |u, v| m = @max(m, @abs(@as(f64, u) - v));
    return m;
}

/// The proof prompt's logits under one setting of the model: the whole prompt, token-by-token decode, and two chunks
/// (9 + 21 rows), each row concatenated in position order.
pub const Runs = struct { whole: []f32, decode: []f32, chunks: []f32 };

pub fn runAll(p: *Proof) !Runs {
    const a = p.arena.allocator();
    const toks = &reference.proof_tokens;
    var r: Runs = undefined;
    {
        var cache: Dense = .{};
        defer cache.deinit();
        r.whole = try p.forward(&cache, toks, 0);
    }
    {
        var cache: Dense = .{};
        defer cache.deinit();
        var rows: std.ArrayList(f32) = .empty;
        for (toks, 0..) |t, i| try rows.appendSlice(a, try p.forward(&cache, &.{t}, @intCast(i)));
        r.decode = rows.items;
    }
    {
        var cache: Dense = .{};
        defer cache.deinit();
        const first = try p.forward(&cache, toks[0..9], 0);
        const second = try p.forward(&cache, toks[9..], 9);
        r.chunks = try std.mem.concat(a, f32, &.{ first, second });
    }
    return r;
}

pub fn setSparse(p: *Proof, on: bool, sparse_rows: c_int, fault: model.SparseFault) void {
    const m = &loaded(p).m;
    m.attn_sparse = on;
    m.sparse_rows = sparse_rows;
    m.sparse_fault = fault;
}

// At the proof geometry (2 and 3 heads, a 16-wide latent): the f32 MLX route (decode and prompt gather the indexer's
// rows; the sliding band and the causal prefix in blocks).
test "hy4f gpu: sparse attention matches the float64 reference (prompt, decode, chunks) and the base path to rounding" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    setSparse(p, false, 256, .none);
    const base = try runAll(p);
    // blocks of 4 query rows (the window is 6, the threshold 12): the band's slices and the causal prefixes move block
    // by block; then one block per prompt, the slices at their widest
    for ([_]c_int{ 4, 256 }) |rows| {
        setSparse(p, true, rows, .none);
        const got = try runAll(p);
        std.debug.print("hy4f gpu: sparse (blocks of {d}): vs reference whole {e} decode {e} chunks {e}; vs base whole {e} decode {e} chunks {e} (bar {e})\n", .{
            rows,                          p.gap(got.whole, 0),             p.gap(got.decode, 0),            p.gap(got.chunks, 0),
            spread(got.whole, base.whole), spread(got.decode, base.decode), spread(got.chunks, base.chunks), tol,
        });
        try testing.expect(p.gap(got.whole, 0) <= tol and p.gap(got.decode, 0) <= tol and p.gap(got.chunks, 0) <= tol);
    }
}

// Red checks: each planted fault in the sparse path moves the logits past ten times the bar.
test "hy4f gpu: sparse attention's planted faults (no sink, a window one wider, no own group) fail the reference" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    const faults = [_]model.SparseFault{ .no_sink, .window_plus_one, .no_own_group };
    for (faults) |f| {
        setSparse(p, true, 4, f);
        const got = try runAll(p);
        const wg = p.gap(got.whole, 0);
        const dg = p.gap(got.decode, 0);
        const cg = p.gap(got.chunks, 0);
        std.debug.print("hy4f gpu: sparse fault {s}: whole {e} decode {e} chunks {e} (must pass {e})\n", .{ @tagName(f), wg, dg, cg, 10 * tol });
        try testing.expect(@max(wg, @max(dg, cg)) > 10 * tol);
    }
}

/// `proof_config_json` with `swaps` applied, each of which must match once.
pub fn proofJson(a: std.mem.Allocator, swaps: []const [2][]const u8) ![]const u8 {
    return swapJson(a, reference.proof_config_json, swaps);
}

/// `base` with `swaps` applied, each of which must match once.
pub fn swapJson(a: std.mem.Allocator, base: []const u8, swaps: []const [2][]const u8) ![]const u8 {
    var j: []const u8 = base;
    for (swaps) |sw| {
        if (std.mem.count(u8, j, sw[0]) != 1) return error.ProofConfigChanged;
        j = try std.mem.replaceOwned(u8, a, j, sw[0], sw[1]);
    }
    return j;
}

/// Hy4's own thresholds: the indexer selects past 2048 keys (512 groups of 4), the sliding layers read 512 keys.
pub const hy4_thresholds = [_][2][]const u8{
    .{ "\"compressed_indexer_group_topk\":3", "\"compressed_indexer_group_topk\":512" },
    .{ "\"compressed_indexer_candidate_topk\":12", "\"compressed_indexer_candidate_topk\":2048" },
    .{ "\"sliding_window\":6", "\"sliding_window\":512" },
};

/// Hy4's attention geometry: 32 indexed and 64 sliding heads, a 512-wide latent, qk 192 + 64, v 256, the indexer's 16
/// heads of 128 (with the proof's 2, a quarter of the groups score exactly 0 and the top-k cut falls in that tie).
pub const hy4_attention = [_][2][]const u8{
    .{ "\"num_attention_heads\":2,\"swa_num_attention_heads\":3", "\"num_attention_heads\":32,\"swa_num_attention_heads\":64" },
    .{ "\"kv_lora_rank\":16,\"qk_nope_head_dim\":8", "\"kv_lora_rank\":512,\"qk_nope_head_dim\":192" },
    .{ "\"qk_rope_head_dim\":4,\"v_head_dim\":8,\"swa_qk_nope_head_dim\":8,\"swa_qk_rope_head_dim\":4,\"swa_v_head_dim\":8", "\"qk_rope_head_dim\":64,\"v_head_dim\":256,\"swa_qk_nope_head_dim\":192,\"swa_qk_rope_head_dim\":64,\"swa_v_head_dim\":256" },
    .{ "\"compressed_indexer_num_attention_heads\":2,\"compressed_indexer_head_dim\":8", "\"compressed_indexer_num_attention_heads\":16,\"compressed_indexer_head_dim\":128" },
};

/// A run of `toks` on a fresh cache: the first `prompt` in two chunks (1000 rows, then the rest), then token-by-token
/// decode; every row's logits in position order.
pub fn longRun(p: *Proof, a: std.mem.Allocator, toks: []const u32, prompt: usize) ![]f32 {
    var cache: Dense = .{};
    defer cache.deinit();
    var rows: std.ArrayList(f32) = .empty;
    try rows.appendSlice(a, try p.forward(&cache, toks[0..1000], 0));
    try rows.appendSlice(a, try p.forward(&cache, toks[1000..prompt], 1000));
    for (prompt..toks.len) |i| try rows.appendSlice(a, try p.forward(&cache, toks[i .. i + 1], @intCast(i)));
    return rows.items;
}

pub fn randomTokens(a: std.mem.Allocator, n: usize) ![]u32 {
    const toks = try a.alloc(u32, n);
    var prng = std.Random.DefaultPrng.init(11);
    for (toks) |*t| t.* = prng.random().uintLessThan(u32, 256);
    return toks;
}

test "hy4f gpu: sparse attention past Hy4's thresholds (2048 indexed keys, a 512 window) on a 2,608-token run matches the reference as the base path does" {
    if (skip()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = 2600;
    const toks = try randomTokens(a, prompt + 8);
    const p = try Proof.initRun(try proofJson(a, &hy4_thresholds), toks, true);
    defer p.deinit();
    setSparse(p, false, 256, .none);
    const base = try longRun(p, a, toks, prompt);
    setSparse(p, true, 256, .none);
    const got = try longRun(p, a, toks, prompt);
    const v = p.want[0].len;
    const pre = spread(got[0 .. prompt * v], base[0 .. prompt * v]);
    const dec = spread(got[prompt * v ..], base[prompt * v ..]);
    std.debug.print("hy4f gpu: long run (proof heads), sparse: vs reference {e} (base {e}); vs base prompt {e} decode {e}\n", .{ p.gap(got, 0), p.gap(base, 0), pre, dec });
    try testing.expect(p.gap(got, 0) <= @max(tol, 2 * p.gap(base, 0)));
    try testing.expect(pre <= tol and dec <= tol);
}

// Hy4's attention geometry: the f32 MLX route's logits against the base path's.
test "hy4f gpu: sparse attention at Hy4's attention geometry on a 2,608-token run: the f32 route against the base path" {
    if (skip()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = 2600;
    const toks = try randomTokens(a, prompt + 8);
    const p = try Proof.initRun(try proofJson(a, &(hy4_thresholds ++ hy4_attention)), toks, false);
    defer p.deinit();
    setSparse(p, false, 256, .none);
    const base = try longRun(p, a, toks, prompt);
    var mag: f64 = 0;
    for (base) |x| mag = @max(mag, @abs(x));
    setSparse(p, true, 256, .none);
    const mlx_route = try longRun(p, a, toks, prompt);
    const v: usize = loaded(p).m.cfg.vocab_size;
    const n = prompt * v;
    const c1 = 1000 * v;
    std.debug.print("hy4f gpu: Hy4 geometry, f32 route vs base: chunk 1 (below the threshold) {e}, chunk 2 {e}, decode {e} (max |logit| {d:.2})\n", .{ spread(mlx_route[0..c1], base[0..c1]), spread(mlx_route[c1..n], base[c1..n]), spread(mlx_route[n..], base[n..]), mag });
    // Both f32 on the same key sets, the blocks' shorter sums the only difference: below the threshold (no selection)
    // rounding only, within 1e-4 of the logits' scale. Past it the indexer's discrete top-k turns that rounding into
    // other picks at near-ties (one group of 512 for a query), so the second chunk is reported, not barred here: the
    // f32 route's selection is checked against the float64 reference on the proof heads (the 2,608-token run above).
    try testing.expect(spread(mlx_route[0..c1], base[0..c1]) <= 1e-4 * @max(1.0, mag));
}

/// A deterministic f32 array of `shape`, values in +-amp.
pub fn wave(g: *kit.mlx_ops.Graph, shape: []const c_int, amp: f32, phase: f32) !mlx.mlx_array {
    var n: c_int = 1;
    for (shape) |d| n *= d;
    const x = try g.arange(0, @floatFromInt(n), 1, .float32);
    return g.reshape(try g.mulScalar(try g.sin(try g.addScalar(try g.mulScalar(x, 0.6180339), phase)), amp), shape);
}

pub fn maxDiff(g: *kit.mlx_ops.Graph, x: mlx.mlx_array, y: mlx.mlx_array) !f32 {
    const d = try g.max(try g.reshape(try g.abs(try g.sub(x, y)), &.{-1}), 0, false);
    try kit.mlx_ops.eval(d);
    return mlx.mlx_array_data_float32(d).?[0];
}

// The sparse path's MLX cores against the base path's form on the same keys at Hy4's attention geometry (576-wide keys,
// 32 and 64 heads): the folded window blocks, MLX's causal sdpa with sinks, the gathered rows.
test "hy4f gpu: sparse cores at Hy4's geometry equal the base form on the same keys" {
    if (skip()) return error.SkipZigTest;
    try tf32Default("sparse cores");
    const ops = kit.mlx_ops;
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const scale: f32 = 1.0 / 16.0;
    for ([_][3]c_int{ .{ 32, 700, 40 }, .{ 64, 700, 40 }, .{ 32, 1000, 1000 }, .{ 64, 767, 256 } }) |dims| {
        const h = dims[0];
        const t = dims[1];
        const n = dims[2];
        const keys = try wave(&g, &.{ 1, 1, t, 576 }, 1, 0.1);
        const q = try wave(&g, &.{ 1, h, n, 576 }, 0.3, 0.3);
        const sinks = try wave(&g, &.{ 1, h, 1, 1 }, 1, 0.2);
        const kp = try g.reshape(try g.arange(0, @floatFromInt(t), 1, .int32), &.{ 1, t });
        const qp = try g.reshape(try g.arange(@floatFromInt(t - n), @floatFromInt(t), 1, .int32), &.{ n, 1 });
        const causal = try g.call(mlx.mlx_less_equal, .{ kp, qp });
        const band = try g.call(mlx.mlx_logical_and, .{ causal, try g.less(try g.sub(qp, kp), try g.scalar(512, .int32)) });
        // the base form (attendPieces' piece)
        const Base = struct {
            fn core(gg: *ops.Graph, qq: mlx.mlx_array, k: mlx.mlx_array, sk: mlx.mlx_array, allowed: mlx.mlx_array, sc: f32) !mlx.mlx_array {
                const hh = ops.shape(qq)[1];
                const nn = ops.shape(qq)[2];
                const l = ops.shape(k)[2];
                const scores = try gg.mulScalar(try gg.matmul(qq, try gg.transpose(k, &.{ 0, 1, 3, 2 })), sc);
                const masked = try gg.where(try gg.reshape(allowed, &.{ 1, 1, nn, l }), scores, try gg.scalar(-1e30, .float32));
                const ws = try gg.concat(&.{ masked, try gg.broadcast(sk, &.{ 1, hh, nn, 1 }) }, 3);
                const probs = try gg.sliceAxis(try gg.softmax(ws, 3, true), 3, 0, l);
                return gg.matmul(probs, try gg.sliceAxis(k, 3, 0, 512));
            }
        };
        const want_band = try Base.core(&g, q, keys, sinks, band, scale);
        const got_band = try model.foldedCore(&g, q, keys, 512, sinks, band, scale);
        const want_causal = try Base.core(&g, q, keys, sinks, causal, scale);
        const sd = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, keys, keys, scale, "causal", mlx.mlx_array{}, try g.reshape(sinks, &.{h}), false });
        const got_sdpa = try g.sliceAxis(sd, 3, 0, 512);
        // a selection: every third key at or before the query
        const sel = try g.call(mlx.mlx_logical_and, .{ causal, try g.equal(try g.call(mlx.mlx_remainder, .{ kp, try g.scalar(3, .int32) }), try g.scalar(0, .int32)) });
        const want_sel = try Base.core(&g, q, keys, sinks, sel, scale);
        const w: c_int = @divTrunc(t + 2, 3);
        const idx = try g.broadcast(try g.reshape(try g.arange(0, @floatFromInt(w * 3), 3, .int32), &.{ 1, w }), &.{ n, w });
        const valid = try g.call(mlx.mlx_less_equal, .{ idx, qp });
        const got_sel = try model.gatherCore(&g, q, try g.astype(keys, .float16), 512, sinks, idx, valid, scale);
        const want_sel16 = try Base.core(&g, q, try g.astype(try g.astype(keys, .float16), .float32), sinks, sel, scale);
        const mag = try g.max(try g.reshape(try g.abs(want_band), &.{-1}), 0, false);
        try ops.eval(mag);
        const db = try maxDiff(&g, got_band, want_band);
        const ds = try maxDiff(&g, got_sdpa, want_causal);
        const dg = try maxDiff(&g, got_sel, want_sel16);
        std.debug.print("hy4f gpu: sparse cores, {d} heads, {d} keys, {d} rows (|out| {d:.3}): folded window {e}, causal sdpa {e}, gathered (fp16 rows) {e}; fp16 rows' own effect {e}\n", .{ h, t, n, mlx.mlx_array_data_float32(mag).?[0], db, ds, dg, try maxDiff(&g, want_sel16, want_sel) });
        try testing.expect(db < 1e-5 and ds < 1e-5 and dg < 1e-5);
    }
}

test "hy4f gpu: dense KV precision covers indexed and sliding writes, reuse and truncation" {
    if (skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    const m = &loaded(p).m;
    const tokens = &reference.proof_tokens;
    const end = tokens.len - 1;
    m.cfg.requires_affine_experts = true;
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    for ([_]abi.DType{ .bf16, .f16, .f32 }, [_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |act, dt| {
        m.cfg.act_dtype = act;
        var cache: Dense = .{};
        defer cache.deinit();
        const prompt = try p.forward(&cache, tokens[0..end], 0);
        const logits = try p.forward(&cache, tokens[end..], end);
        var indexed: usize = 0;
        for (0..m.cfg.num_hidden_layers) |l| {
            try testing.expectEqual(dt, mlx.mlx_array_dtype(cache.k[l]));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(cache.v[l]));
            if (m.cfg.indexed[l]) {
                indexed += 1;
                try testing.expect(cache.ssm[l].ctx != null);
                try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(cache.ssm[l]));
            }
        }
        try testing.expect(indexed > 0 and indexed < m.cfg.num_hidden_layers);
        const gap = @max(p.gap(prompt, 0), p.gap(logits, end));
        std.debug.print("hy4f dense KV {s}: max logit error vs float64 {e}\n", .{ @tagName(act), gap });
        try testing.expect(std.math.isFinite(gap));
        if (act == .f32) try testing.expect(gap <= tol);
        // Compare every logit against the independent cache writer with exactly the same rounding.
        var oracle: Dense = .{ .round_writes = dt };
        defer oracle.deinit();
        m.cfg.act_dtype = .f32;
        try testing.expectEqualSlices(f32, prompt, try p.forward(&oracle, tokens[0..end], 0));
        try testing.expectEqualSlices(f32, logits, try p.forward(&oracle, tokens[end..], end));
        m.cfg.act_dtype = act;
        try cache.truncate(end, .{ .ctx = m.s.ctx });
        try testing.expectEqualSlices(f32, logits, try p.forward(&cache, tokens[end..], end));
    }
}

fn kvFixture(g: *kit.mlx_ops.Graph, dim: c_int, bits: u8) ![4]mlx.mlx_array {
    const x = try g.astype(try wave(g, &.{ 1, 1, 257, dim }, 2.3, 0.07), .bfloat16);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    const gs = mlx.mlx_optional_int.some(64);
    const width = mlx.mlx_optional_int.some(@intCast(bits));
    try mlx.check(mlx.mlx_quantize(&q, x, gs, width, "affine", .{}, g.s));
    var parts: [4]mlx.mlx_array = undefined;
    for (parts[0..3], 0..) |*a, i| {
        var y = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&y, q, i)) catch |err| {
            _ = mlx.mlx_array_free(y);
            return err;
        };
        a.* = try g.adopt(y);
    }
    parts[3] = try g.call(mlx.mlx_dequantize, .{ parts[0], parts[1], parts[2], gs, width, "affine", mlx.mlx_array{}, mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true } });
    return parts;
}

test "hy4f gpu: affine KV sparse reads match full dequantization at 4 and 8 bits" {
    if (skip()) return error.SkipZigTest;
    const Affine = @import("affine_kv.zig").Affine;
    const ops = kit.mlx_ops;
    try testing.expect(try Affine.from(&.{}) == null);
    for ([_]u8{ 4, 8 }) |bits| {
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const k = try kvFixture(&g, 576, bits);
        const v = try kvFixture(&g, 128, bits);
        var view: abi.KvView = .{
            .bits = bits,
            .group_size = 64,
            .k = .{ .ctx = k[3].ctx },
            .v = .{ .ctx = v[3].ctx },
            .k_q = .{ .ctx = k[0].ctx },
            .k_scales = .{ .ctx = k[1].ctx },
            .k_biases = .{ .ctx = k[2].ctx },
            .v_q = .{ .ctx = v[0].ctx },
            .v_scales = .{ .ctx = v[1].ctx },
            .v_biases = .{ .ctx = v[2].ctx },
        };
        const a = (try Affine.from(&view)).?;
        const reverse = try g.arange(256, -1, -8, .int32);
        const ids = try g.broadcast(try g.reshape(reverse, &.{ 1, 33 }), &.{ 8, 33 });
        const actual = try a.selected(&g, ids);
        const expected = try g.take(k[3], try g.reshape(ids, &.{-1}), 2);
        const got = try a.indexRows(&g, 172, 256);
        const want = try g.reshape(try g.sliceAxis(v[3], 2, 172, 256), &.{ 84, 128 });
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, ops.dtype(actual));
        try testing.expectEqual(@as(f32, 0), try maxDiff(&g, try model.f32s(&g, actual), try model.f32s(&g, expected)));
        try testing.expectEqual(@as(f32, 0), try maxDiff(&g, try model.f32s(&g, got), try model.f32s(&g, want)));
        view.k_scales = view.v_scales;
        try testing.expectError(error.Hy4fBadKvTriple, Affine.from(&view));
        view.group_size = 0;
        try testing.expectError(error.Hy4fUnsupportedKvLayout, Affine.from(&view));
    }
}
