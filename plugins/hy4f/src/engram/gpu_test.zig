//! The Engram module's GPU tests (`hy4f gpu: engram ...`): an Engram layer opened through `Engram.openWith` (a
//! map-backed weights source, a table file in exllamav3's trellis layout read by pread) and applied on the Metal device,
//! against a float64 reference of exllamav3 dev's `PLELayer.forward_streams_reference` written here from the table's
//! rows through the host decode (trellis.zig) and the hash. Two geometries: a tiny one (`Tiny`: hidden 32, 4 streams, 2
//! orders of 2 heads, head dim 96, the table's one row width) and Hy4's (`Hy4`: hidden 3072, 4 streams, 2 orders of 8
//! heads, head dim 96), each with `Opts.gemv` off (the prologue, then MLX's op chain on f32 copies) and on (fused.zig's
//! three launches at 1 ..= 6 rows). The decode (`decodeCase`): the prologue's decoded rows bit for bit the host
//! decode's on every token row at Hy4's geometry up to the prompt chunk, its embedding bit for bit MLX's ops on those
//! rows, each planted decode fault (no tail bite, the next head's bias, the sum order) moving words; exllamav3's CUDA
//! output on the titan fixture (`cudaFixture`). Red checks: the reference with a planted fault (no head bias, no
//! signed square root, no per-stream scale, no per-head norm) is far from the GPU; under the switch each kernel's
//! planted defect is far from the reference. `Opts.pf` at prompt rows (`promptCase`): 0 words against both switches
//! off at rows up to the 3,584-row prompt chunk, each kernel's planted defect moving words. `ProofEngram` puts the tiny
//! Engram on the forward proofs' packs (src/engram_gemv_test.zig, src/dfly_gpu_tests.zig).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const root = @import("root.zig");
const table_mod = @import("table.zig");
const trellis = @import("trellis.zig");
const hash_mod = @import("hash.zig");
const fused = @import("fused.zig");
const store_mod = @import("store.zig");
const reference_mod = @import("../reference.zig");
const gt = @import("../gpu_tests.zig");
const Fixture = table_mod.Fixture;

const testing = std.testing;
const gpa = std.heap.c_allocator;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

/// f32 on the GPU (TF32 off) against f64, outputs of order 1.
const tol: f64 = 1e-4;

const H = 4;
const LAYER = 1; // decoder index; config id 2
const VOCAB = 10;
const PAD = 9;
/// An image placeholder id: exllamav3 dev masks only the pad in a text forward, so it takes the update.
const IMAGE = 8;
const lookup_table = [VOCAB]i32{ 0, 1, 2, 2, 3, 4, 5, 6, 8, 7 };

fn bf16Of(x: f64) f64 {
    const b: u32 = @bitCast(@as(f32, @floatCast(x)));
    const r = (b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000;
    return @as(f32, @bitCast(r));
}

const Fault = enum { none, no_head_bias, no_signed_sqrt, no_hc_scale, no_head_norm };

fn rmsInPlace(x: []f64) void {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const k = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + @as(f64, std.math.floatEps(f32)));
    for (x) |*v| v.* *= k;
}

const Arrays = std.StringHashMapUnmanaged(mlx.mlx_array);

fn sourceGet(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
    const m: *const Arrays = @ptrCast(@alignCast(ctx.?));
    const a = m.get(name.slice()) orelse return .{};
    return .{ .ctx = a.ctx };
}

/// A bf16 array of `vals` with `shape` (the caller owns it).
fn bf16Array(vals: []const f64, shape: []const c_int) !mlx.mlx_array {
    const f = try gpa.alloc(f32, vals.len);
    defer gpa.free(f);
    for (f, vals) |*o, v| o.* = @floatCast(v);
    const raw = mlx.mlx_array_new_data(f.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(raw);
    var cast = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&cast, raw, .bfloat16, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(cast));
    return cast;
}

/// The hash `Engram.openWith` builds for `cfg` over the token map `lookup` (pad id `pad_id`): the fixture's tables are
/// written from it.
fn hashOf(cfg: *const root.Config, lookup: []const i32, pad_id: u32) !hash_mod.Hash {
    var tm = try hash_mod.TokenMap.init(gpa, lookup, pad_id);
    defer tm.deinit(gpa);
    var mods: [hash_mod.MAX_LAYERS][]const u64 = undefined;
    for (0..cfg.n_layers) |k| mods[k] = cfg.moduliOf(k);
    return hash_mod.Hash.init(cfg.layer_ids[0..cfg.n_layers], mods[0..cfg.n_layers], cfg.max_ngram, cfg.heads_per_ngram, cfg.seed, tm.compressed_vocab, tm.pad());
}

/// A layer geometry: hidden `d`, `n` heads of `hd` (2 orders of n / 2), its config.json, the table's rows (the sum of
/// the config's moduli).
const Spec = struct { d: usize, n: usize, hd: usize, json: []const u8, rows: u64 };

fn Geo(comptime spec: Spec) type {
    return struct {
        pub const D = spec.d;
        pub const N = spec.n;
        pub const HD = spec.hd;
        pub const E = N * HD;
        pub const config_json = spec.json;

        /// The layer's tensors as f64 (bf16-exact values, as a bf16 pack stores them), row-major.
        pub const W = struct {
            /// [N][HD]
            n_head: []f64,
            /// [H * D][E] and [H * D]
            wk: []f64,
            bk: []f64,
            /// [D][E] and [D]
            wv: []f64,
            bv: []f64,
            /// [H][D] each
            n_key: []f64,
            n_query: []f64,
            scales: []f64,
            /// [D]
            gamma: []f64,

            pub fn random(a: std.mem.Allocator, seed: u64) !W {
                var p = std.Random.DefaultPrng.init(seed);
                const r = p.random();
                const u = struct {
                    fn f(rr: std.Random, x: []f64, lo: f64, hi: f64) void {
                        for (x) |*v| v.* = bf16Of(lo + (hi - lo) * rr.float(f64));
                    }
                }.f;
                const w: W = .{
                    .n_head = try a.alloc(f64, N * HD),
                    .wk = try a.alloc(f64, H * D * E),
                    .bk = try a.alloc(f64, H * D),
                    .wv = try a.alloc(f64, D * E),
                    .bv = try a.alloc(f64, D),
                    .n_key = try a.alloc(f64, H * D),
                    .n_query = try a.alloc(f64, H * D),
                    .scales = try a.alloc(f64, H * D),
                    .gamma = try a.alloc(f64, D),
                };
                u(r, w.n_head, 0.5, 1.5);
                u(r, w.wk, -0.3, 0.3);
                u(r, w.bk, -0.1, 0.1);
                u(r, w.wv, -0.3, 0.3);
                u(r, w.bv, -0.1, 0.1);
                u(r, w.n_key, 0.5, 1.5);
                u(r, w.n_query, 0.5, 1.5);
                u(r, w.scales, -0.05, 0.05);
                u(r, w.gamma, 0.5, 1.5);
                return w;
            }

            /// The pack's tensors of decoder layer `layer`, bf16, into `arrays` (names in `a`; the map owns the arrays).
            pub fn put(w: *const W, a: std.mem.Allocator, arrays: *Arrays, layer: u32) !void {
                var pb: [64]u8 = undefined;
                const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.engram_layer.", .{layer});
                const P = struct {
                    fn one(al: std.mem.Allocator, m: *Arrays, pre: []const u8, comptime fmt: []const u8, args: anytype, vals: []const f64, shape: []const c_int) !void {
                        var nb: [128]u8 = undefined;
                        const n = try std.fmt.bufPrint(&nb, "{s}" ++ fmt, .{pre} ++ args);
                        try m.put(al, try al.dupe(u8, n), try bf16Array(vals, shape));
                    }
                };
                const d: c_int = @intCast(D);
                const e: c_int = @intCast(E);
                const hd: c_int = @intCast(HD);
                for (0..N) |c| try P.one(a, arrays, p, "lookup_per_head_norms.{d}.weight", .{c}, w.n_head[c * HD ..][0..HD], &.{hd});
                for (0..H) |h| {
                    try P.one(a, arrays, p, "key_projs.{d}.weight", .{h}, w.wk[h * D * E ..][0 .. D * E], &.{ d, e });
                    try P.one(a, arrays, p, "key_projs.{d}.bias", .{h}, w.bk[h * D ..][0..D], &.{d});
                    try P.one(a, arrays, p, "norm_key.{d}.weight", .{h}, w.n_key[h * D ..][0..D], &.{d});
                    try P.one(a, arrays, p, "norm_query.{d}.weight", .{h}, w.n_query[h * D ..][0..D], &.{d});
                    try P.one(a, arrays, p, "unified_per_hc_scales.{d}", .{h}, w.scales[h * D ..][0..D], &.{d});
                }
                try P.one(a, arrays, p, "value_proj.weight", .{}, w.wv, &.{ d, e });
                try P.one(a, arrays, p, "value_proj.bias", .{}, w.bv, &.{d});
                try P.one(a, arrays, p, "unified_pre_gamma", .{}, w.gamma, &.{d});
            }
        };

        /// exllamav3 `forward_streams_reference` + `forward` in f64 for one token: `rows` its N table rows (of layer 0
        /// of the fixture's table, row c of head c) decoded on the host (trellis.zig), `x` its H streams.
        pub fn reference(w: *const W, rows: [N]u32, keep: bool, x: *const [H][D]f64, fault: Fault) [H][D]f64 {
            var flat: [E]f64 = undefined;
            var bias: [N * HD]u16 = undefined;
            Fixture.biases(0, N, &bias);
            if (fault == .no_head_bias) @memset(&bias, 0);
            for (0..N) |c| {
                const e = flat[c * HD ..][0..HD];
                var dec: [HD]u16 = undefined;
                trellis.decodeRow(&Fixture.row(0, rows[c]), &bias, @intCast(c), &dec);
                for (e, dec) |*v, b| v.* = trellis.f16Of(b);
                if (fault != .no_head_norm) {
                    rmsInPlace(e);
                    for (e, 0..) |*v, j| v.* *= w.n_head[c * HD + j];
                }
            }
            var main: [D]f64 = undefined;
            for (&main, 0..) |*m, d| {
                var acc = w.bv[d];
                for (flat, w.wv[d * E ..][0..E]) |f, wv| acc += wv * f;
                m.* = acc;
            }
            rmsInPlace(&main);
            for (&main, 0..) |*m, d| m.* *= w.gamma[d];
            var out = x.*;
            if (!keep) return out;
            for (0..H) |h| {
                var key: [D]f64 = undefined;
                for (&key, 0..) |*kv, d| {
                    var acc = w.bk[h * D + d];
                    for (flat, w.wk[(h * D + d) * E ..][0..E]) |f, wk| acc += wk * f;
                    kv.* = acc;
                }
                rmsInPlace(&key);
                var q = x[h];
                rmsInPlace(&q);
                var dot: f64 = 0;
                for (0..D) |d| dot += key[d] * w.n_key[h * D + d] * q[d] * w.n_query[h * D + d];
                dot /= @sqrt(@as(f64, @floatFromInt(D)));
                const mag = @sqrt(@max(@abs(dot), 1e-6));
                const signed = if (fault == .no_signed_sqrt) mag else std.math.sign(dot) * mag;
                const gate = 1.0 / (1.0 + @exp(-signed));
                for (0..D) |d| {
                    const sc: f64 = if (fault == .no_hc_scale) 0 else w.scales[h * D + d];
                    out[h][d] += (gate + sc) * main[d];
                }
            }
            return out;
        }

        /// The layer opened through the module's own open with the switches `opts`.
        pub const Setup = struct {
            arena: std.heap.ArenaAllocator,
            arrays: Arrays = .empty,
            w: W,
            fx: Fixture,
            e: *root.Engram,
            cfg: root.Config,

            pub fn init(tag: []const u8, opts: root.Opts) !*Setup {
                return initCodec(tag, opts, .trellis);
            }

            pub fn initCodec(tag: []const u8, opts: root.Opts, codec: table_mod.Codec) !*Setup {
                // TF32 off where the run leaves it unset (the float64 bars hold MLX's f32 op chain); a run that sets it
                // (gpu-test-tf32, -Dgpu-filter's second process) keeps its own: MLX reads it once, at its first f32
                // matmul, and the switch's projections follow MLX's reading (`kit.mlx_device.tf32Matmul`)
                _ = setenv("MLX_ENABLE_TF32", "0", 0);
                const st = try gpa.create(Setup);
                st.* = .{ .arena = std.heap.ArenaAllocator.init(gpa), .w = undefined, .fx = undefined, .e = undefined, .cfg = undefined };
                const a = st.arena.allocator();
                st.w = try W.random(a, 11);
                st.cfg = (try root.Config.parse(gpa, config_json)).?;
                st.cfg.codec = codec;
                const h = try hashOf(&st.cfg, &lookup_table, PAD);
                std.debug.assert(h.table_rows[0] == spec.rows);
                st.fx = try Fixture.writeCodec(gpa, tag, &.{LAYER}, &h, codec);
                try st.w.put(a, &st.arrays, LAYER);
                const lt = mlx.mlx_array_new_data(&lookup_table, &[_]c_int{VOCAB}, 1, .int32);
                try st.arrays.put(a, "model.layers.1.engram_layer.lookup_table", lt);
                const src: quant_abi.Source = .{ .ctx = &st.arrays, .get = sourceGet };
                st.e = try root.Engram.openWith(gpa, st.fx.path(), &st.cfg, &src, mlx.gpuStream(), 1 << 20, .{ .readers = 4, .ahead_readers = 4 }, opts);
                st.e.store.log_lines = false;
                return st;
            }

            pub fn deinit(st: *Setup) void {
                st.e.close();
                st.fx.remove();
                var it = st.arrays.valueIterator();
                while (it.next()) |v| _ = mlx.mlx_array_free(v.*);
                st.arena.deinit();
                gpa.destroy(st);
            }
        };

        /// A forward's seeded streams (`3 + T`), f64 and as the f32 the GPU reads.
        pub const Inputs = struct {
            xs: [][H][D]f64,
            xf: []f32,
            fn init(a: std.mem.Allocator, T: usize) !Inputs {
                const xf = try streamsOf(a, T);
                const in: Inputs = .{ .xs = try a.alloc([H][D]f64, T), .xf = xf };
                for (in.xs, 0..) |*x, t| for (x, 0..) |*row, h| for (row, 0..) |*v, d| {
                    v.* = xf[(t * H + h) * D + d];
                };
                return in;
            }
            /// The f32 streams alone (prompt rows: no f64 copy).
            fn streamsOf(a: std.mem.Allocator, T: usize) ![]f32 {
                var p = std.Random.DefaultPrng.init(3 + T);
                const r = p.random();
                const xf = try a.alloc(f32, T * H * D);
                for (xf) |*v| v.* = @floatCast(r.floatNorm(f64) * 1.5);
                return xf;
            }
        };

        /// The GPU's streams after the layer for `ids` after `hist` (in `a`).
        pub fn gpuOut(st: *Setup, a: std.mem.Allocator, ids: []const u32, hist: []const u32) ![]f32 {
            const xf = try Inputs.streamsOf(a, ids.len);
            defer a.free(xf);
            var g = ops.Graph.init(gpa, mlx.gpuStream());
            defer g.deinit();
            const streams = try g.fromSlice(f32, xf, &.{ @intCast(ids.len), H, D });
            const b = try st.e.prefetch(&.{.{ .ids = ids, .history = hist }});
            defer st.e.finish(b);
            const out = try g.contiguous(try st.e.apply(&g, b, LAYER, streams));
            try ops.eval(out);
            const got = mlx.mlx_array_data_float32(out) orelse return error.NoData;
            return a.dupe(f32, got[0 .. ids.len * H * D]);
        }

        /// The float64 reference's streams for `ids` after `hist` (in `a`): the rows the hash names, from the hash
        /// itself (the store's gather is what is under test).
        pub fn refOut(st: *Setup, a: std.mem.Allocator, ids: []const u32, hist: []const u32, fault: Fault) ![][H][D]f64 {
            const T = ids.len;
            const in = try Inputs.init(a, T);
            const s = st.e.store;
            var comp: [16]u32 = undefined;
            const hn: usize = @min(hist.len, 2);
            for (hist[hist.len - hn ..], 0..) |t, i| comp[i] = s.tmap.of(t);
            for (ids, 0..) |t, i| comp[hn + i] = s.tmap.of(t);
            var rows: [16 * N]u32 = undefined;
            s.hash.rows(comp[0..hn], comp[hn .. hn + T], rows[0 .. T * N]);
            const want = try a.alloc([H][D]f64, T);
            for (want, 0..) |*o, t| {
                const keep = ids[t] != PAD;
                o.* = reference(&st.w, rows[t * N ..][0..N].*, keep, &in.xs[t], fault);
            }
            return want;
        }

        /// The largest |got - want|.
        pub fn gap(got: []const f32, want: []const [H][D]f64) f64 {
            var worst: f64 = 0;
            for (want, 0..) |o, t| for (0..H) |h| for (0..D) |d| {
                worst = @max(worst, @abs(@as(f64, got[(t * H + h) * D + d]) - o[h][d]));
            };
            return worst;
        }

        /// The largest |gpu - reference| over the forward of `ids` after `hist`, the reference faulted by `fault`.
        pub fn run(st: *Setup, ids: []const u32, hist: []const u32, fault: Fault) !f64 {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            const a = arena.allocator();
            return gap(try gpuOut(st, a, ids, hist), try refOut(st, a, ids, hist, fault));
        }
    };
}

const Tiny = Geo(.{ .d = 32, .n = 4, .hd = 96, .rows = 13 + 17 + 19 + 23, .json =
    \\{"image_token_id": 8, "text_config": {"hidden_size": 32, "hc_mult": 4, "engram_layer_ids": [2],
    \\ "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2, "engram_n_embed_per_ngram": 192, "engram_pad_id": 9,
    \\ "engram_seed": 0, "engram_fp8_embedding": true,
    \\ "engram_layer_head_vocab_sizes": {"2": [[13, 17], [19, 23]]}}}
});

/// Hy4-flash's Engram geometry (hidden 3072, 16 heads of 96 over the 2- and 3-grams, the joined weight [15360, 1536]) on
/// small moduli.
const Hy4 = Geo(.{ .d = 3072, .n = 16, .hd = 96, .rows = 13 + 17 + 19 + 23 + 29 + 31 + 37 + 41 + 43 + 47 + 53 + 59 + 61 + 67 + 71 + 73, .json =
    \\{"image_token_id": 8, "text_config": {"hidden_size": 3072, "hc_mult": 4, "engram_layer_ids": [2],
    \\ "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 8, "engram_n_embed_per_ngram": 768, "engram_pad_id": 9,
    \\ "engram_seed": 0, "engram_fp8_embedding": true,
    \\ "engram_layer_head_vocab_sizes": {"2": [[13, 17, 19, 23, 29, 31, 37, 41], [43, 47, 53, 59, 61, 67, 71, 73]]}}}
});

test "hy4f gpu: engram layer matches the float64 reference (prompt and decode)" {
    const st = try Tiny.Setup.init("gpu", .{});
    defer st.deinit();
    const prompt = [_]u32{ 4, 5, 6, 9, 1, 8, 2 };
    const d1 = try Tiny.run(st, &prompt, &.{}, .none);
    const d2 = try Tiny.run(st, &.{3}, &prompt, .none);
    const d3 = try Tiny.run(st, &.{ 3, 3, 7 }, &prompt, .none);
    std.debug.print("hy4f gpu: engram max |gpu - f64|: prompt {e:.3}, decode {e:.3}, chunk {e:.3} (tol {e:.1})\n", .{ d1, d2, d3, tol });
    try testing.expect(d1 < tol and d2 < tol and d3 < tol);
    const s = st.e.stats();
    try testing.expectEqual(@as(u64, 3), s.forwards);
    try testing.expect(s.hits > 0 and s.swap_ins > 0);
}

test "hy4f gpu: engram red checks, each planted reference fault is far from the GPU" {
    const st = try Tiny.Setup.init("gpured", .{});
    defer st.deinit();
    const prompt = [_]u32{ 4, 5, 6, 9, 1, 8, 2 };
    for ([_]Fault{ .no_head_bias, .no_signed_sqrt, .no_hc_scale, .no_head_norm }) |f| {
        const d = try Tiny.run(st, &prompt, &.{}, f);
        std.debug.print("hy4f gpu: engram fault {t}: max |gpu - f64| {e:.3}\n", .{ f, d });
        try testing.expect(d > 10 * tol);
    }
}

test "hy4f gpu: engram masked positions (the pad) are left unchanged and an image placeholder is not masked, gemv off and on" {
    for ([_]bool{ false, true }) |gemv| {
        const st = try Tiny.Setup.init(if (gemv) "gpumask1" else "gpumask0", .{ .gemv = gemv });
        defer st.deinit();
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const ids = [_]u32{ 9, 8, 9 };
        var xf: [3 * H * Tiny.D]f32 = undefined;
        for (&xf, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
        const streams = try g.fromSlice(f32, &xf, &.{ 3, H, Tiny.D });
        const b = try st.e.prefetch(&.{.{ .ids = &ids, .history = &.{} }});
        defer st.e.finish(b);
        const before = Calls.now();
        const out = try g.contiguous(try st.e.apply(&g, b, LAYER, streams));
        try ops.eval(out);
        // under the switch the 3 rows took the three launches, off it the prologue alone
        try testing.expectEqual(@as(u64, if (gemv) 3 else 1), Calls.now().since(before).total());
        const got = mlx.mlx_array_data_float32(out) orelse return error.NoData;
        const row = H * Tiny.D;
        try testing.expectEqualSlices(f32, xf[0..row], got[0..row]);
        try testing.expectEqualSlices(f32, xf[2 * row ..], got[2 * row .. 3 * row]);
        try testing.expect(!std.mem.eql(f32, xf[row .. 2 * row], got[row .. 2 * row]));
        try testing.expectError(error.EngramLayer, st.e.apply(&g, b, 2, streams));
    }
}

/// The words where `x` and `y` differ, and their largest distance.
fn differ(x: []const f32, y: []const f32) struct { n: usize, max: f64 } {
    var n: usize = 0;
    var m: f64 = 0;
    for (x, y) |u, v| {
        n += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
        m = @max(m, @abs(@as(f64, u) - v));
    }
    return .{ .n = n, .max = m };
}

/// The switch's launches: its own kernels (`fused.launches`) and the projections it left to MLX's matmul
/// (`fused.mlx_projections`).
const Calls = struct {
    kernels: u64,
    mlx_proj: u64,
    fn now() Calls {
        return .{ .kernels = fused.launches.load(.monotonic), .mlx_proj = fused.mlx_projections.load(.monotonic) };
    }
    fn since(c: Calls, b: Calls) Calls {
        return .{ .kernels = c.kernels - b.kernels, .mlx_proj = c.mlx_proj - b.mlx_proj };
    }
    fn total(c: Calls) u64 {
        return c.kernels + c.mlx_proj;
    }
};

/// Whether this process's MLX runs its f32 matmuls with reduced operands (TF32 on), read from MLX's own output: MLX
/// caches MLX_ENABLE_TF32 at its first read and exports no way to read it back. x = 1 + 2^-15 (not a TF32 value) at 2
/// rows against ones, K 64, N 64 (MLX's regular NAX GEMM with TF32 on, its f32 GEMM off): f32 sums give exactly
/// 64 + 2^-9, reduced operands exactly 64; anything else is refused by name.
pub fn mlxReducedMatmul() !bool {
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

/// The TF32 state the switch's projections follow (`kit.mlx_device.tf32Matmul`, the environment) against the one MLX's
/// matmuls run under (`mlxReducedMatmul`): they must agree, else a test that claims TF32 on (or off) ran the other.
pub fn expectTf32State(what: []const u8) !bool {
    const claimed = kit.mlx_device.tf32Matmul();
    const ran = try mlxReducedMatmul();
    std.debug.print("hy4f engram gemv TF32 state ({s}): claimed {d}, MLX's matmul ran reduced {d}\n", .{ what, @intFromBool(claimed), @intFromBool(ran) });
    try testing.expectEqual(claimed, ran);
    return claimed;
}

/// The projections' kernel MLX takes at `rows` rows (the module's served path), for the launch counts: at 1 row its
/// gemv (copied), at 2 ..= 6 its regular NAX GEMM (copied) with TF32 on, MLX's own matmul with TF32 off.
fn projOnKernel(rows: usize) bool {
    return rows == 1 or kit.mlx_device.tf32Matmul();
}

/// One geometry's proof under the switch: decode and verify rows (1, 3, 6 after a 7-row prompt) on the three
/// launches, 0 words off the switch off's (the prologue and MLX's op chain, the served path whatever TF32); with TF32
/// off also within the float64 bar (with TF32 on MLX's chain is TF32's: the gap printed). The prompt's 7 rows bit for
/// bit the switch off's on the prologue alone. Red checks at 6 rows (and the gemv's at 1): each planted defect moves
/// words.
fn exactCase(comptime G: type, tag_on: []const u8, tag_off: []const u8, reds: []const fused.Fault) !void {
    const off = try G.Setup.init(tag_off, .{});
    defer off.deinit();
    const on = try G.Setup.init(tag_on, .{ .gemv = true });
    defer on.deinit();
    const tf32 = try expectTf32State(if (G.D == 32) "tiny" else "Hy4");
    try testing.expect(on.e.w[0].kv != null and off.e.w[0].kv == null);
    try testing.expectEqualSlices(c_int, &.{ (H + 1) * G.D, G.E }, ops.shape(on.e.w[0].kv.?.w));
    try testing.expect(ops.dtype(on.e.w[0].kv.?.w) == .bfloat16 and on.e.w[0].w_k.ctx == null);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = [_]u32{ 4, 5, 6, 9, 1, 8, 2 };
    const verify = [_]u32{ 3, 3, 7, 1, 2, 5 };
    var words: usize = 0;
    for ([_][]const u32{ verify[0..1], verify[0..3], &verify }) |ids| {
        const k0 = Calls.now();
        const got = try G.gpuOut(on, a, ids, &prompt);
        const calls = Calls.now().since(k0);
        try testing.expectEqual(@as(u64, 3), calls.total());
        try testing.expectEqual(@as(u64, if (projOnKernel(ids.len)) 0 else 1), calls.mlx_proj);
        const mo = try G.gpuOut(off, a, ids, &prompt);
        const want = try G.refOut(on, a, ids, &prompt, .none);
        const m = differ(got, mo);
        const gap = G.gap(got, want);
        std.debug.print("hy4f engram gemv D={d} TF32={d} rows={d}: {d}/{d} words differ from the switch off (max {e:.3}); projections on {s}; |kernel - f64| {e:.3} (tol {e:.1}, held with TF32 off)\n", .{ G.D, @intFromBool(tf32), ids.len, m.n, got.len, m.max, if (calls.mlx_proj == 0) "the copied kernel" else "MLX's matmul", gap, tol });
        words += m.n;
        if (!tf32) try testing.expect(gap < tol);
    }
    try testing.expectEqual(@as(usize, 0), words);
    {
        const k0 = Calls.now();
        const p_on = try G.gpuOut(on, a, &prompt, &.{});
        try testing.expectEqual(@as(u64, 1), Calls.now().since(k0).total());
        try testing.expectEqualSlices(f32, try G.gpuOut(off, a, &prompt, &.{}), p_on);
    }
    for (reds) |f| {
        // the prologue's at 1 row: at 2 ..= 6 rows with TF32 on the tensor op's relaxed operands absorb the ulps its
        // order moves in emb before they reach the streams (0 of its 73,728 words move);
        // the gemv at 1 row reads emb in f32 in both processes
        const rows: usize = if (f == .gemv_order or f == .pro_order) 1 else verify.len;
        if (f == .nax_k_split and !tf32) continue;
        const mo = try G.gpuOut(off, a, verify[0..rows], &prompt);
        fused.fault = f;
        const got = G.gpuOut(on, a, verify[0..rows], &prompt);
        fused.fault = .none;
        const m = differ(try got, mo);
        std.debug.print("hy4f engram gemv red D={d} TF32={d} {s} rows={d}: {d}/{d} words differ (max {e:.3})\n", .{ G.D, @intFromBool(tf32), @tagName(f), rows, m.n, mo.len, m.max });
        try testing.expect(m.n > 0);
    }
}

// `Opts.gemv` on the tiny layer (rows of 96 and 32: the key and value sums MLX's one-thread row sums): `exactCase`.
// Then the planted misalignment: every layer keeps the f32 copies and its rows are bit for bit the switch off's at
// 1 ..= 7 rows, on the prologue alone.
test "hy4f gpu: engram gemv: the tiny layer on the three launches is bit for bit the switch off's at 1, 3 and 6 rows, its prompt rows too; a misaligned layer keeps the op chain bit for bit" {
    try exactCase(Tiny, "gemv1", "gemv0", &.{.gemv_order});
    const off = try Tiny.Setup.init("gemvmis0", .{});
    defer off.deinit();
    fused.fault = .misaligned;
    const mis = Tiny.Setup.init("gemvmis", .{ .gemv = true }) catch |e| {
        fused.fault = .none;
        return e;
    };
    fused.fault = .none;
    defer mis.deinit();
    try testing.expect(mis.e.w[0].kv == null and mis.e.w[0].w_k.ctx != null);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const all = [_]u32{ 4, 5, 6, 9, 1, 8, 2, 3, 3, 7, 1, 2, 5 };
    for (1..all.len - 5) |n| {
        const ids = all[all.len - n - 3 ..][0..n];
        const hist = all[0 .. all.len - n - 3];
        const k0 = Calls.now();
        const got = try Tiny.gpuOut(mis, a, ids, hist);
        try testing.expectEqual(@as(u64, 1), Calls.now().since(k0).total());
        try testing.expectEqualSlices(f32, try Tiny.gpuOut(off, a, ids, hist), got);
    }
}

// `Opts.gemv` at Hy4's geometry (the prologue's rows of 96, the projections over the joined [15360, 1536] bf16
// weight, the epilogue's rows of 3072 on 768 threads): `exactCase`, with every red check. MLX_ENABLE_TF32 is MLX's
// (`kit.mlx_device.tf32Matmul`): gpu-test-tf32 runs this test again with TF32 on, the served path, where verify rows
// take the copied NAX GEMM.
test "hy4f gpu: engram gemv: Hy4's geometry on the three launches is bit for bit the switch off's at 1, 3 and 6 rows, its prompt rows too; each kernel's planted defect moves words" {
    // the prologue's sum order is held against MLX's ops on the decoded rows directly (`decodeView`'s test): its ulps in
    // emb do not reach the streams at 1 row on these rows
    try exactCase(Hy4, "g4on", "g4off", &.{ .pro_wrap, .pro_head, .epi_order, .gemv_order, .nax_k_split });
}

/// `T` seeded ids over the test vocabulary (pad and image among them: masked rows).
fn promptIds(a: std.mem.Allocator, T: usize) ![]u32 {
    var p = std.Random.DefaultPrng.init(7 + T);
    const r = p.random();
    const ids = try a.alloc(u32, T);
    for (ids) |*v| v.* = r.uintLessThan(u32, VOCAB);
    return ids;
}

/// One geometry's proof under `Opts.pf` at prompt rows `rows` (after 2 ids of history): the prologue, MLX's two
/// matmuls and the epilogue (2 launches and 1 MLX projection a call), 0 words off both switches off's (MLX's op chain,
/// the served path whatever TF32), on the f32 copies (`Opts.gemv` off) and on the joined bf16 weight (on); at 7
/// rows with TF32 off also within the float64 bar. Red checks at `red_rows` on the f32 copies: each planted defect moves
/// words (the prologue's with TF32 off: the TF32 projections absorb it). Then verify rows (6) without `Opts.gemv` stay on the
/// prologue and MLX's op chain bit for bit.
fn promptCase(comptime G: type, comptime tag: []const u8, rows: []const usize, red_rows: []const usize, reds: []const fused.Fault) !void {
    const off = try G.Setup.init(tag ++ "0", .{});
    defer off.deinit();
    const pf = try G.Setup.init(tag ++ "1", .{ .pf = true });
    defer pf.deinit();
    const gpf = try G.Setup.init(tag ++ "2", .{ .gemv = true, .pf = true });
    defer gpf.deinit();
    // the state claimed (`kit.mlx_device.tf32Matmul`) asserted against MLX's own matmul, after the opens
    const tf32 = try expectTf32State(if (G.D == 32) "pf tiny" else "pf Hy4");
    try testing.expect(pf.e.pf and pf.e.w[0].kv == null and gpf.e.w[0].kv != null and !off.e.pf);
    // per row count: the switch off's output (`ka`), each other run's (`sa`, reset per run)
    var keep_arena = std.heap.ArenaAllocator.init(gpa);
    defer keep_arena.deinit();
    var scratch = std.heap.ArenaAllocator.init(gpa);
    defer scratch.deinit();
    const hist = [_]u32{ 4, 5 };
    var words: usize = 0;
    for (rows) |T| {
        _ = keep_arena.reset(.retain_capacity);
        const ka = keep_arena.allocator();
        const ids = try promptIds(ka, T);
        const mo = try G.gpuOut(off, ka, ids, &hist);
        for ([_]*G.Setup{ pf, gpf }, [_][]const u8{ "f32 copies", "joined bf16 weight" }) |st, form| {
            _ = scratch.reset(.retain_capacity);
            const sa = scratch.allocator();
            const k0 = Calls.now();
            const got = try G.gpuOut(st, sa, ids, &hist);
            const calls = Calls.now().since(k0);
            try testing.expectEqual(@as(u64, 2), calls.kernels);
            try testing.expectEqual(@as(u64, 1), calls.mlx_proj);
            const m = differ(got, mo);
            var gap: f64 = -1;
            if (T == 7) gap = G.gap(got, try G.refOut(st, sa, ids, &hist, .none));
            std.debug.print("hy4f engram pf D={d} TF32={d} rows={d} on the {s}: {d}/{d} words differ from the switches off (max {e:.3}); |kernel - f64| {e:.3} (7 rows only; tol {e:.1}, held with TF32 off)\n", .{ G.D, @intFromBool(tf32), T, form, m.n, got.len, m.max, gap, tol });
            words += m.n;
            if (T == 7 and !tf32) try testing.expect(gap < tol);
        }
        for (red_rows) |rr| if (rr == T) for (reds) |f| {
            // TF32 on: every prompt shape's projections are MLX's TF32 NAX GEMM, whose relaxed operands absorb a
            // one-ulp change in emb by construction, so the prologue's order fault cannot reach the streams there
            // (0 words move at 33 rows or at 3584).
            // The prologue reads no TF32 setting and runs one branch at any row count; the TF32-off process proves
            // its order at every row count here (4836311 of 44040192 words at 3584 rows). Every 0-word bar above
            // holds in both processes.
            if (f == .pro_order and tf32) continue;
            _ = scratch.reset(.retain_capacity);
            fused.fault = f;
            const got = G.gpuOut(pf, scratch.allocator(), ids, &hist);
            fused.fault = .none;
            const m = differ(try got, mo);
            std.debug.print("hy4f engram pf red D={d} TF32={d} {s} rows={d}: {d}/{d} words differ (max {e:.3})\n", .{ G.D, @intFromBool(tf32), @tagName(f), T, m.n, mo.len, m.max });
            try testing.expect(m.n > 0);
        };
    }
    try testing.expectEqual(@as(usize, 0), words);
    {
        _ = scratch.reset(.retain_capacity);
        const sa = scratch.allocator();
        const verify = [_]u32{ 3, 3, 7, 1, 2, 5 };
        const k0 = Calls.now();
        const got = try G.gpuOut(pf, sa, &verify, &hist);
        try testing.expectEqual(@as(u64, 1), Calls.now().since(k0).total());
        try testing.expectEqualSlices(f32, try G.gpuOut(off, sa, &verify, &hist), got);
    }
}

// `Opts.pf` on the tiny layer (rows of 8 and 32: MLX's one-thread row sums at any row count): `promptCase`.
test "hy4f gpu: engram pf: the tiny layer at prompt rows (7, 33, 1024) on the prologue and epilogue is bit for bit the switches off's, on the f32 copies and the joined weight; each planted sum order moves words" {
    // (the prologue's sum order: `decodeView`'s test)
    try promptCase(Tiny, "pft", &.{ 7, 33, 1024 }, &.{ 7, 1024 }, &.{.epi_order});
}

// `Opts.pf` at Hy4's geometry (the prologue's rows of 96, the epilogue's rows of 3072 on 768 threads with the
// 128-bit loads; 7 rows: the looped key and value sums, 31: the looped value sum, 33 and more: MLX's simple row
// kernel; 3584 the prompt chunk, 3125 the 17,492-token prompt's last full chunk): `promptCase` with every red check of
// the two kernels. gpu-test-tf32 runs it again with TF32 on, the served path.
test "hy4f gpu: engram pf: Hy4's geometry at prompt rows (7, 31, 33, 1024, 3125, 3584) on the prologue and epilogue is bit for bit the switches off's, on the f32 copies and the joined weight; each kernel's planted defect moves words at 33 and 3584 rows" {
    try promptCase(Hy4, "pfh", &.{ 7, 31, 33, 1024, 3125, 3584 }, &.{ 33, 3584 }, &.{ .pro_order, .pro_wrap, .pro_head, .epi_order, .epi_vec });
}

// ── the prologue's decode ──

/// The prologue's view of a forward of `ids` after `hist` on `st`'s layer: its decoded rows (fp16 bits `[T N][96]`), its
/// embedding (f32 `[T][E]`) and MLX's ops' head norm over those decoded rows (`layer.applyRows`' former chain: x *
/// rsqrt(mean(x^2) + eps), then * n_head), and the words where the decoded rows are not the host decode's
/// (trellis.zig) of the rows the store named, at the head of each token row's column.
fn decodeView(comptime G: type, st: *G.Setup, a: std.mem.Allocator, ids: []const u32, hist: []const u32) !struct { rows: []u16, emb: []f32, mlx_emb: []f32, host_off: usize, head_off: usize } {
    const layer = @import("layer.zig");
    const T = ids.len;
    const b = try st.e.prefetch(&.{.{ .ids = ids, .history = hist }});
    defer st.e.finish(b);
    try st.e.store.wait(b, 0);
    const lr = &b.layers[0];
    const w = &st.e.w[0];
    const sm: fused.Small = .{ .n_head = w.n_head, .bias = w.bias, .n_key = w.n_key, .n_query = w.n_query, .scales = w.scales, .gamma = w.gamma };
    const geo: fused.Geo = .{ .n = G.N, .hd = G.HD, .d = G.D, .h = H };
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const dec = try g.contiguous(try fused.decoded(&g, sm, geo, @intCast(T), lr, b.keep));
    const emb = try g.contiguous(try fused.embedding(&g, sm, geo, layer.rms_eps, layer.gate_floor, @intCast(T), lr, b.keep));
    const x = try g.reshape(try g.astype(dec, .float32), &.{ @intCast(T), G.N, G.HD });
    const ms = try g.mean(try g.square(x), -1, true);
    const normed = try g.mul(x, try g.rsqrt(try g.add(ms, try g.scalar(layer.rms_eps, .float32))));
    const me = try g.contiguous(try g.reshape(try g.mul(normed, w.n_head), &.{ @intCast(T), G.E }));
    try ops.evalMany(&.{ dec, emb, me });
    const dv = (mlx.mlx_array_data_float16(dec) orelse return error.NoData)[0 .. T * G.N * G.HD];
    const rows = try a.alloc(u16, dv.len);
    for (rows, dv) |*o, v| o.* = @bitCast(v);
    var bias: [G.N * G.HD]u16 = undefined;
    Fixture.biases(0, G.N, &bias);
    var host_off: usize = 0;
    var head_off: usize = 0;
    for (0..T * G.N) |tn| {
        const u = lr.slot[tn];
        const n = tn % G.N;
        head_off += @intFromBool(lr.heads[u] != n);
        var want: [G.HD]u16 = undefined;
        trellis.decodeRow(&Fixture.row(0, lr.uniq[u]), &bias, @intCast(n), &want);
        for (want, rows[tn * G.HD ..][0..G.HD]) |x0, y0| host_off += @intFromBool(x0 != y0);
    }
    return .{
        .rows = rows,
        .emb = try a.dupe(f32, (mlx.mlx_array_data_float32(emb) orelse return error.NoData)[0 .. T * G.E]),
        .mlx_emb = try a.dupe(f32, (mlx.mlx_array_data_float32(me) orelse return error.NoData)[0 .. T * G.E]),
        .host_off = host_off,
        .head_off = head_off,
    };
}

// The prologue's decode at Hy4's geometry, at decode, verify and prompt rows (1, 6, 33, 3584 after 2 ids of history):
// every token row's decoded fp16 words are the host decode's (trellis.zig, exllamav3's `ngram_dequant` rule) of the
// row the store named, every row's head its column's; the embedding bit for bit MLX's ops on the decoded rows. Red
// checks: no tail bite and the next head's bias move decoded words, the sum in another order moves the embedding's.
test "hy4f gpu: engram decode: the prologue's decoded rows are the host decode's word for word at 1, 6, 33 and 3584 rows, its head norm MLX's ops' on them; a planted wrap, head or sum order moves words" {
    const st = try Hy4.Setup.init("dec", .{});
    defer st.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const hist = [_]u32{ 4, 5 };
    for ([_]usize{ 1, 6, 33, 3584 }) |T| {
        const ids = try promptIds(a, T);
        const v = try decodeView(Hy4, st, a, ids, &hist);
        const m = differ(v.emb, v.mlx_emb);
        std.debug.print("hy4f gpu: engram decode rows={d}: {d} token rows, {d}/{d} decoded words differ from the host decode, {d} heads off; embedding {d}/{d} words differ from MLX's ops on the decoded rows (max {e:.3})\n", .{ T, T * Hy4.N, v.host_off, v.rows.len, v.head_off, m.n, v.emb.len, m.max });
        try testing.expectEqual(@as(usize, 0), v.host_off);
        try testing.expectEqual(@as(usize, 0), v.head_off);
        try testing.expectEqual(@as(usize, 0), m.n);
        if (T != 6 and T != 3584) continue;
        for ([_]fused.Fault{ .pro_wrap, .pro_head, .pro_order }) |f| {
            fused.fault = f;
            const r = decodeView(Hy4, st, a, ids, &hist);
            fused.fault = .none;
            const rv = try r;
            var moved: usize = 0;
            for (v.rows, rv.rows) |x0, y0| moved += @intFromBool(x0 != y0);
            const me = differ(rv.emb, v.emb);
            std.debug.print("hy4f gpu: engram decode red {s} rows={d}: {d}/{d} decoded words move, {d}/{d} embedding words\n", .{ @tagName(f), T, moved, v.rows.len, me.n, v.emb.len });
            if (f == .pro_order) {
                try testing.expectEqual(@as(usize, 0), moved);
                try testing.expect(me.n > 0);
            } else try testing.expect(moved > 0 and rv.host_off > 0);
        }
    }
}

// exllamav3's own CUDA decode on the titan fixture's sampled real rows (trellis.CudaFixture, `HY4F_ENGRAM_FIXTURE`):
// the prologue's decoded rows, at Hy4's 16 heads, bit for bit exllamav3's on every fixture row of the 4 layers, each
// row's bias the fixture's head id's; the planted wrap and head move words.
test "hy4f gpu: engram decode: the prologue's decoded rows are exllamav3's CUDA decode word for word on every row of the titan fixture; the planted wrap and head move words" {
    var fx = (try trellis.CudaFixture.load(gpa)) orelse {
        std.debug.print("hy4f gpu: engram decode fixture: {s} unset: skipped\n", .{trellis.CudaFixture.env});
        return error.SkipZigTest;
    };
    defer fx.deinit(gpa);
    for (trellis.CudaFixture.layers, 0..) |l, i| {
        const L = fx.layer[i];
        const N: usize = 16;
        const T = (L.n + N - 1) / N;
        // the fixture's rows as the store's distinct rows, each token row (t, n) reading row (t N + n) mod rows
        const uniq = try gpa.alloc(u32, L.n);
        defer gpa.free(uniq);
        for (uniq, L.row_id) |*u, r| u.* = @intCast(r);
        const heads = try gpa.alloc(u8, L.n);
        defer gpa.free(heads);
        for (heads, L.head_id) |*h, x| h.* = @intCast(x);
        const slot = try gpa.alloc(u32, T * N);
        defer gpa.free(slot);
        for (slot, 0..) |*sl, k| sl.* = @intCast(k % L.n);
        const keep = try gpa.alloc(f32, T);
        defer gpa.free(keep);
        @memset(keep, 1);
        const lr: store_mod.LayerRows = .{ .uniq = uniq, .slot = slot, .rows = @constCast(std.mem.sliceAsBytes(L.stored)), .heads = heads };
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const bias = try g.adopt(mlx.mlx_array_new_data(L.bias.ptr, &[_]c_int{ 16, 96 }, 2, .float16));
        const ones: [16 * 96]f32 = @splat(1);
        const one = try g.fromSlice(f32, &ones, &.{ 16, 96 });
        const sm: fused.Small = .{ .n_head = one, .bias = bias, .n_key = one, .n_query = one, .scales = one, .gamma = one };
        const geo: fused.Geo = .{ .n = 16, .hd = 96, .d = 3072, .h = H };
        var off: [3]usize = .{ 0, 0, 0 };
        for ([_]fused.Fault{ .none, .pro_wrap, .pro_head }, 0..) |f, k| {
            fused.fault = f;
            const d = g.contiguous(try fused.decoded(&g, sm, geo, @intCast(T), &lr, keep));
            fused.fault = .none;
            const dec = try d;
            try ops.eval(dec);
            const dv = (mlx.mlx_array_data_float16(dec) orelse return error.NoData)[0 .. L.n * 96];
            for (dv, L.cuda) |x, y| off[k] += @intFromBool(@as(u16, @bitCast(x)) != y);
        }
        std.debug.print("hy4f gpu: engram decode fixture layer {d}: {d} rows, {d}/{d} decoded words differ from exllamav3's CUDA decode; red wrap {d} words, red head {d} words\n", .{ l, L.n, off[0], L.n * 96, off[1], off[2] });
        try testing.expectEqual(@as(usize, 0), off[0]);
        try testing.expect(off[1] > 0 and off[2] > 0);
    }
}

// ── the tiny Engram on the forward proofs' packs ──

/// The tiny Engram at decoder layer 1 of a proof pack (hidden 32, 4 streams: `reference.proof_config_json`'s and
/// `dfly_reference.proof_config_json`'s geometry): the config fields, its tensors in bf16, its table, its lookup over
/// the proofs' 260 ids (pad 258, the proofs' pad token: no proof token is masked), and the float64 update the trunk's
/// reference applies at each position of `tokens` (`reference.EngramRef`).
pub const ProofEngram = struct {
    arena: std.heap.ArenaAllocator,
    w: Tiny.W,
    fx: Fixture,
    /// Per position of `tokens`: the N table rows and the mask.
    rows: [][Tiny.N]u32,
    keep: []bool,
    lookup: [vocab]i32,

    /// The Engram's fields, in place of the proof configs' `"engram_layer_ids":[]` (its table's moduli in them).
    fields: []const u8,

    pub const vocab = 260;
    pub const pad = 258;

    /// `json` with the Engram's fields (in `a`).
    pub fn splice(pe: *const ProofEngram, a: std.mem.Allocator, json: []const u8) ![]u8 {
        const key = "\"engram_layer_ids\":[]";
        const at = std.mem.indexOf(u8, json, key) orelse return error.NoEngramField;
        return std.mem.concat(a, u8, &.{ json[0..at], pe.fields, json[at + key.len ..] });
    }

    /// On the tiny table (moduli 13, 17, 19, 23).
    pub fn init(tag: []const u8, tokens: []const u32) !*ProofEngram {
        return initModuli(tag, tokens, .{ 13, 17, 19, 23 });
    }

    /// On tables of `moduli` rows (2 orders of 2 heads; large ones give each chunk of a prompt rows of its own,
    /// src/engram_ahead_test.zig).
    /// copied_from: plugins/hy4f/src/engram/gpu_test.zig `ProofEngram.init` (the moduli a parameter, the config
    /// fields made from them)
    pub fn initModuli(tag: []const u8, tokens: []const u32, moduli: [4]u64) !*ProofEngram {
        const pe = try gpa.create(ProofEngram);
        errdefer gpa.destroy(pe);
        pe.arena = std.heap.ArenaAllocator.init(gpa);
        errdefer pe.arena.deinit();
        const a = pe.arena.allocator();
        pe.w = try Tiny.W.random(a, 11);
        for (&pe.lookup, 0..) |*v, i| v.* = @intCast((i * 7) % 13);
        pe.fields = try std.fmt.allocPrint(a, "\"engram_layer_ids\":[2],\"engram_max_ngram_size\":3,\"engram_n_head_per_ngram\":2,\"engram_n_embed_per_ngram\":192,\"engram_pad_id\":{d},\"engram_seed\":0,\"engram_fp8_embedding\":true,\"engram_layer_head_vocab_sizes\":{{\"2\":[[{d},{d}],[{d},{d}]]}}", .{ pad, moduli[0], moduli[1], moduli[2], moduli[3] });
        var tm = try hash_mod.TokenMap.init(gpa, &pe.lookup, pad);
        defer tm.deinit(gpa);
        const h = try hash_mod.Hash.init(&[_]u32{2}, &[_][]const u64{&moduli}, 3, 2, 0, tm.compressed_vocab, tm.pad());
        pe.fx = try Fixture.write(gpa, tag, &.{LAYER}, &h);
        const comp = try a.alloc(u32, tokens.len);
        for (comp, tokens) |*c, t| c.* = tm.of(t);
        const flat = try a.alloc(u32, tokens.len * Tiny.N);
        h.rows(&.{}, comp, flat);
        pe.rows = try a.alloc([Tiny.N]u32, tokens.len);
        pe.keep = try a.alloc(bool, tokens.len);
        for (pe.rows, pe.keep, tokens, 0..) |*r, *k, t, i| {
            r.* = flat[i * Tiny.N ..][0..Tiny.N].*;
            k.* = t != pad;
        }
        return pe;
    }

    pub fn deinit(pe: *ProofEngram) void {
        pe.fx.remove();
        pe.arena.deinit();
        gpa.destroy(pe);
    }

    /// The Engram's tensors for one pack's source map (names in `a`; the map owns the arrays).
    pub fn put(pe: *const ProofEngram, a: std.mem.Allocator, arrays: *Arrays) !void {
        try pe.w.put(a, arrays, LAYER);
        const lt = mlx.mlx_array_new_data(&pe.lookup, &[_]c_int{vocab}, 1, .int32);
        try arrays.put(a, try a.dupe(u8, "model.layers.1.engram_layer.lookup_table"), lt);
    }

    fn apply(ctx: *const anyopaque, l: usize, p: usize, streams: []f64) void {
        const pe: *const ProofEngram = @ptrCast(@alignCast(ctx));
        std.debug.assert(l == LAYER);
        var x: [H][Tiny.D]f64 = undefined;
        for (0..H) |h| @memcpy(&x[h], streams[h * Tiny.D ..][0..Tiny.D]);
        const y = Tiny.reference(&pe.w, pe.rows[p], pe.keep[p], &x, .none);
        for (0..H) |h| @memcpy(streams[h * Tiny.D ..][0..Tiny.D], &y[h]);
    }

    /// The reference's update at the Engram layer.
    pub fn ref(pe: *const ProofEngram) reference_mod.EngramRef {
        return .{ .ctx = pe, .apply = apply };
    }

    fn putPack(ctx: *const anyopaque, a: std.mem.Allocator, arrays: *Arrays) anyerror!void {
        const pe: *const ProofEngram = @ptrCast(@alignCast(ctx));
        try pe.put(a, arrays);
    }

    /// What a proof's open takes (`gpu_tests.Proof.openEngram`).
    pub fn pack(pe: *const ProofEngram) gt.EngramPack {
        return .{ .ctx = pe, .put = putPack, .dir = pe.fx.path(), .ref = pe.ref() };
    }
};
fn hostF32(g: *ops.Graph, x: ops.Array) ![]const f32 {
    const c = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(c);
    return (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..mlx.mlx_array_size(c)];
}

/// The arrays the open's graph owns and their bytes.
fn ownedSum(e: *root.Engram) struct { arrays: usize, bytes: usize } {
    const own = &e.owned.owned;
    var arrays: usize = 0;
    var bytes: usize = 0;
    for (own.buf[0..own.n]) |x| {
        arrays += 1;
        bytes += mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
    }
    for (own.heap.items) |x| {
        arrays += 1;
        bytes += mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
    }
    return .{ .arrays = arrays, .bytes = bytes };
}

// The open holds each layer's tensors once: the arrays its graph owns are the layer's own and its table's head biases,
// their bytes the shapes' sum (the f32 widenings the concats read, the per-projection keys and biases and the per-head and
// per-stream norms, are not held beside their copies); the projections are the stored bf16, widened bit for bit with
// `Opts.gemv` off, as stored in the one joined weight with it on.
test "hy4f gpu: engram the open holds each layer's tensors once, their bytes the shapes' sum, the projections the stored bf16 widened bit for bit" {
    const G = Tiny;
    const D = G.D;
    const E = G.E;
    var nb: [96]u8 = undefined;
    // `Opts.gemv` off: nine tensors, f32
    {
        const st = try G.Setup.init("gpuonce", .{});
        defer st.deinit();
        const got = ownedSum(st.e);
        const want = (G.N * G.HD + H * D * E + H * D + D * E + D + 3 * H * D + D) * 4 + G.N * G.HD * 2;
        std.debug.print("hy4f gpu: engram open (gemv off) holds {d} arrays, {d} bytes (the shapes' sum {d})\n", .{ got.arrays, got.bytes, want });
        try testing.expect(st.e.w[0].kv == null);
        try testing.expectEqual(@as(usize, 9 + 1), got.arrays);
        // the head biases the table's, as stored
        var bias: [G.N * G.HD]u16 = undefined;
        Fixture.biases(0, G.N, &bias);
        var gb = ops.Graph.init(gpa, mlx.gpuStream());
        defer gb.deinit();
        const hb = try gb.contiguous(st.e.w[0].bias);
        try ops.eval(hb);
        try testing.expect(ops.dtype(hb) == .float16);
        const hv = (mlx.mlx_array_data_float16(hb) orelse return error.NoData)[0 .. G.N * G.HD];
        for (bias, hv) |bw, bg| try testing.expectEqual(bw, @as(u16, @bitCast(bg)));
        try testing.expectEqual(@as(usize, want), got.bytes);
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const wk = try hostF32(&g, st.e.w[0].w_k);
        for (0..H) |h| {
            const src = st.arrays.get(try std.fmt.bufPrint(&nb, "model.layers.1.engram_layer.key_projs.{d}.weight", .{h})).?;
            try testing.expectEqualSlices(f32, try hostF32(&g, src), wk[h * D * E ..][0 .. D * E]);
        }
        try testing.expectEqualSlices(f32, try hostF32(&g, st.arrays.get("model.layers.1.engram_layer.value_proj.weight").?), try hostF32(&g, st.e.w[0].w_v));
    }
    // `Opts.gemv` on: the five norms f32, the joined weight bf16 and its biases f32
    {
        const st = try G.Setup.init("gpuonce-gemv", .{ .gemv = true });
        defer st.deinit();
        const got = ownedSum(st.e);
        const want = (G.N * G.HD + 3 * H * D + D) * 4 + (H + 1) * D * E * 2 + (H + 1) * D * 4 + G.N * G.HD * 2;
        std.debug.print("hy4f gpu: engram open (gemv on) holds {d} arrays, {d} bytes (the shapes' sum {d})\n", .{ got.arrays, got.bytes, want });
        try testing.expect(st.e.w[0].kv != null);
        try testing.expectEqual(@as(usize, 5 + 2 + 1), got.arrays);
        try testing.expectEqual(@as(usize, want), got.bytes);
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const jw = try hostF32(&g, st.e.w[0].kv.?.w);
        for (0..H + 1) |h| {
            const n = if (h < H) try std.fmt.bufPrint(&nb, "model.layers.1.engram_layer.key_projs.{d}.weight", .{h}) else "model.layers.1.engram_layer.value_proj.weight";
            try testing.expectEqualSlices(f32, try hostF32(&g, st.arrays.get(n).?), jw[h * D * E ..][0 .. D * E]);
        }
    }
}

test "hy4f gpu: signed INT8 Engram SSD rows decode exactly" {
    if (gt.skip()) return error.SkipZigTest;
    const st = try Hy4.Setup.initCodec("i8", .{ .gemv = true, .pf = true }, .signed_int8);
    defer st.deinit();
    try testing.expect(st.e.pf);
    try testing.expect(st.e.w[0].kv != null);
    const ids = [_]u32{ 4, 5, 6 };
    const b = try st.e.prefetch(&.{.{ .ids = &ids, .history = &.{ 1, 2 } }});
    defer st.e.finish(b);
    try st.e.store.wait(b, 0);
    const lr = &b.layers[0];
    const w = &st.e.w[0];
    const sm: fused.Small = .{ .n_head = w.n_head, .bias = w.bias, .n_key = w.n_key, .n_query = w.n_query, .scales = w.scales, .gamma = w.gamma, .signed_int8 = true };
    const geo: fused.Geo = .{ .n = Hy4.N, .hd = Hy4.HD, .d = Hy4.D, .h = H };
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const out = try g.contiguous(try fused.decoded(&g, sm, geo, ids.len, lr, b.keep));
    try ops.eval(out);
    const data = mlx.mlx_array_data_float16(out) orelse return error.NoData;
    for (lr.slot, 0..) |slot, i| {
        for (0..Hy4.HD) |j| {
            const want: f16 = @as(f16, @floatFromInt(Fixture.i8Code(lr.uniq[slot], j))) * 0.125;
            try testing.expectEqual(want, data[i * Hy4.HD + j]);
        }
    }
    try testing.expect(st.e.stats().bytes_read > 0 or b.stats.bytes_read > 0);
}

test "hy4f gpu: engram gemv: Hy4's signed INT8 stream updates match the composed path" {
    if (gt.skip()) return error.SkipZigTest;
    const off = try Hy4.Setup.initCodec("i8off", .{}, .signed_int8);
    defer off.deinit();
    const on = try Hy4.Setup.initCodec("i8on", .{ .gemv = true, .pf = true }, .signed_int8);
    defer on.deinit();
    try testing.expect(on.e.pf and on.e.w[0].kv != null);
    var ids: [128]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = if (i % 4 == 3) PAD else @intCast(4 + i % 4);
    for ([_]usize{ 1, 2, 6, 7, 8, 128 }) |rows| {
        const ref = try Hy4.gpuOut(off, testing.allocator, ids[0..rows], &.{ 1, 2 });
        defer testing.allocator.free(ref);
        const out = try Hy4.gpuOut(on, testing.allocator, ids[0..rows], &.{ 1, 2 });
        defer testing.allocator.free(out);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(out));
    }
}
