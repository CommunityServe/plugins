//! The Engram's MLX part: its small tensors as f32 arrays, the tables' head biases, and the update of the streams at an
//! Engram layer.
//! Reference: exllamav3 dev 2d79ab55 `PLELayer.forward_streams_reference` and `forward` (the parity oracle; see
//! root.zig for where hy4f's arithmetic differs), transformers `HYV4FlashEngramLayer.forward`.
//! copied_from: src/plugins/deepseek_v41/deepseek_v41.zig@c60de411 (`engramGateOps` 4660-4677)
//! Edits: Hy4's gate per stream from its own key projection and key norm (DeepSeek: one key with the stream's
//! `qk` scale), query = RMSNorm(stream) * norm_query (no `h * qk`), the norms' eps the fp32 epsilon, the signed sqrt as
//! `sign(g) * sqrt(max(|g|, 1e-6))` (torch's `sign(0) = 0`), the value RMSNormed and scaled by `unified_pre_gamma`, the
//! update `(gate + unified_per_hc_scales) * main`, the mask; the rows' trellis decode and the per-head RMSNorm in one
//! launch (fused.zig's prologue, on every path: no standalone decode), the projections after it.
//! `Opts.gemv`: each layer's key and value projections kept as stored, bf16, joined in one
//! `[(H + 1) D, E]` weight with their biases in one f32 `[(H + 1) D]` (no f32 copies), and its update at 1 ..= 6 rows
//! in three launches, bit for bit the op chain's (fused.zig `update`); prompt rows widen the joined weight's slices to
//! f32 in the call (exact), so they run the op chain on the copies' values bit for bit. A layer whose joined weight is
//! not bf16 or not 16-byte aligned keeps the f32 copies and op chain (one log line at load names how many).
//! `Opts.pf`: the update at prompt rows (7 and more) on the prologue and epilogue kernels around
//! MLX's own two matmuls (fused.zig `prompt`), bit for bit the op chain's, on the joined weight or the f32 copies.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const quant_abi = kit.abi.quant;
const root = @import("root.zig");
const store_mod = @import("store.zig");
const hash_mod = @import("hash.zig");
const table_mod = @import("table.zig");
const trellis = @import("trellis.zig");
const fused = @import("fused.zig");
const small_gemv = @import("../small_gemv.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const MAX_LAYERS = hash_mod.MAX_LAYERS;

/// torch `nn.RMSNorm(eps=None)` on bf16: the opmath (fp32) epsilon (exllamav3 `_TORCH_RMS_EPS`).
pub const rms_eps: f32 = std.math.floatEps(f32);
/// The gate's magnitude floor before the square root.
pub const gate_floor: f32 = 1e-6;

/// One Engram layer's tensors, f32. N = hash heads (16), hd = head dim (96), E = N * hd, H = streams, D = hidden.
pub const LayerWeights = struct {
    /// [N, hd]
    n_head: Array,
    /// [N, hd] f16: the table's `head_bias` (ngram_embedding.safetensors), as stored.
    bias: Array,
    /// [H * D, E] and [H * D]: the H key projections stacked. Unset where `kv` is set.
    w_k: Array = .{},
    b_k: Array = .{},
    /// [D, E] and [D]. Unset where `kv` is set.
    w_v: Array = .{},
    b_v: Array = .{},
    /// `Opts.gemv` and the layer's joined weight bf16 and 16-byte aligned: the key projections, then the value
    /// projection, bf16 as stored, and their biases f32 (fused.zig); null: the f32 copies above.
    kv: ?fused.Joined = null,
    /// [H, D] each
    n_key: Array,
    n_query: Array,
    scales: Array,
    /// [D]
    gamma: Array,
};

pub const Opts = root.Opts;

pub const Engram = struct {
    gpa: std.mem.Allocator,
    cfg: root.Config,
    /// `Opts.pf`: prompt rows on fused.zig's `prompt`.
    pf: bool = false,
    store: *store_mod.Store,
    /// Owns every array below.
    owned: Graph,
    w: [MAX_LAYERS]LayerWeights = undefined,

    /// The server's open: the LRU of `store.default_mb` MiB; `opts` the update's kernels; `pool` the pool's form.
    pub fn open(gpa: std.mem.Allocator, pack_dir: []const u8, cfg: *const root.Config, src: *const quant_abi.Source, s: ops.Stream, opts: Opts, pool: store_mod.Options) !*Engram {
        return openWith(gpa, pack_dir, cfg, src, s, @as(u64, store_mod.default_mb) << 20, pool, opts);
    }

    pub fn openWith(gpa: std.mem.Allocator, pack_dir: []const u8, cfg: *const root.Config, src: *const quant_abi.Source, s: ops.Stream, lru_bytes: u64, pool: store_mod.Options, opts: Opts) !*Engram {
        const c = cfg.*;
        const gemv = opts.gemv;
        const e = try gpa.create(Engram);
        errdefer gpa.destroy(e);
        e.* = .{ .gpa = gpa, .cfg = c, .pf = opts.pf, .store = undefined, .owned = Graph.init(gpa, s) };
        errdefer e.owned.deinit();
        var nb: [160]u8 = undefined;

        // The token map: every layer's lookup_table, which must agree (one map serves them).
        var tmap: ?hash_mod.TokenMap = null;
        errdefer if (tmap) |*t| t.deinit(gpa);
        for (0..c.n_layers) |k| {
            const t = try need(src, try std.fmt.bufPrint(&nb, "model.layers.{d}.engram_layer.lookup_table", .{c.decoderLayer(k)}));
            var g = Graph.init(gpa, s);
            defer g.deinit();
            if (ops.dtype(t) != .int32 or ops.shape(t).len != 1) return error.EngramTokenMap;
            const x = try g.contiguous(t);
            try ops.eval(x);
            const p = mlx.mlx_array_data_int32(x) orelse return error.EngramTokenMap;
            const data = p[0..mlx.mlx_array_size(x)];
            if (tmap) |*have| {
                if (have.map.len != data.len) return error.EngramTokenMap;
                for (have.map, data) |a, b| if (a != b) return error.EngramTokenMap;
            } else tmap = try hash_mod.TokenMap.init(gpa, data, c.pad_id);
        }
        const tm = tmap.?;
        var mods: [MAX_LAYERS][]const u64 = undefined;
        for (0..c.n_layers) |k| mods[k] = c.moduliOf(k);
        const h = try hash_mod.Hash.init(c.layer_ids[0..c.n_layers], mods[0..c.n_layers], c.max_ngram, c.heads_per_ngram, c.seed, try c.hashVocab(&tm), tm.pad());
        var dec: [MAX_LAYERS]u32 = undefined;
        for (0..c.n_layers) |k| dec[k] = c.decoderLayer(k);
        // the tables' rows are 96 wide (trellis.zig): the config's head width must be theirs
        if (c.headDim() != trellis.row_dim) return error.EngramGeometry;
        var tables = try table_mod.Tables.open(gpa, pack_dir, dec[0..c.n_layers], h.table_rows[0..c.n_layers], c.cols(), c.max_ngram);
        errdefer tables.close();
        if (tables.codec != c.codec) return error.EngramTableFormat;
        for (0..c.n_layers) |k| tables.checkHash(k, h.offsets[k][0..c.cols()], h.moduli[k][0..c.cols()], h.mult[k][0..c.max_ngram]) catch |err| {
            kit.log.err("hy4f: the Engram table of decoder layer {d} ({s}) was hashed with other offsets, sizes or multipliers than the config's and the token map's\n", .{ dec[k], table_mod.file_name });
            return err;
        };

        // The tensors.
        const g = &e.owned;
        const hd: c_int = @intCast(c.headDim());
        const E: c_int = @intCast(c.engramSize());
        const D: c_int = @intCast(c.hidden);
        const H = c.hc_mult;
        var outs: std.ArrayList(Array) = .empty;
        defer outs.deinit(gpa);
        // `Opts.gemv`: the layers whose joined weight is not bf16 as stored, and those not 16-byte aligned
        var not_bf16: u32 = 0;
        var misaligned: u32 = 0;
        for (0..c.n_layers) |k| {
            const L = c.decoderLayer(k);
            const pre = try std.fmt.bufPrint(&nb, "model.layers.{d}.engram_layer.", .{L});
            var name: [192]u8 = undefined;
            // The layer's graph: what it builds from the source's tensors; `g` keeps only the layer's own arrays, so the
            // f32 widenings the concats read (the per-projection keys, the per-head and per-stream norms) are freed once
            // evaluated, not held beside their copies (and, under `Opts.gemv`, the joined weight's biases' f32
            // widenings the same way).
            var lg = g.scope();
            defer lg.deinit();
            const F = struct {
                /// The tensor `p ++ fmt`, of shape `want`, as stored.
                fn raw(sr: *const quant_abi.Source, buf: []u8, p: []const u8, comptime fmt: []const u8, args: anytype, want: []const c_int) !Array {
                    const n = try std.fmt.bufPrint(buf, "{s}" ++ fmt, .{p} ++ args);
                    const t = try need(sr, n);
                    if (!std.mem.eql(c_int, ops.shape(t), want)) {
                        kit.log.err("hy4f: engram tensor {s} has another shape\n", .{n});
                        return error.EngramWeightShape;
                    }
                    return t;
                }
                /// `raw`'s, f32.
                fn get(gg: *Graph, sr: *const quant_abi.Source, buf: []u8, p: []const u8, comptime fmt: []const u8, args: anytype, want: []const c_int) !Array {
                    return gg.astype(try raw(sr, buf, p, fmt, args, want), .float32);
                }
            };
            var heads: [hash_mod.MAX_COLS]Array = undefined;
            for (0..c.cols()) |i| heads[i] = try lg.reshape(try F.get(&lg, src, &name, pre, "lookup_per_head_norms.{d}.weight", .{i}, &.{hd}), &.{ 1, hd });
            var nk: [8]Array = undefined;
            var nq: [8]Array = undefined;
            var sc: [8]Array = undefined;
            if (H > nk.len) return error.EngramGeometry;
            for (0..H) |i| {
                nk[i] = try lg.reshape(try F.get(&lg, src, &name, pre, "norm_key.{d}.weight", .{i}, &.{D}), &.{ 1, D });
                nq[i] = try lg.reshape(try F.get(&lg, src, &name, pre, "norm_query.{d}.weight", .{i}, &.{D}), &.{ 1, D });
                sc[i] = try lg.reshape(try F.get(&lg, src, &name, pre, "unified_per_hc_scales.{d}", .{i}, &.{D}), &.{ 1, D });
            }
            var lw: LayerWeights = .{
                .n_head = try g.keep(try lg.concat(heads[0..c.cols()], 0)),
                // the head biases' fp16 bits as stored
                .bias = try g.adopt(mlx.mlx_array_new_data(tables.biasOf(k).ptr, &[_]c_int{ @intCast(c.cols()), hd }, 2, .float16)),
                .n_key = try g.keep(try lg.concat(nk[0..H], 0)),
                .n_query = try g.keep(try lg.concat(nq[0..H], 0)),
                .scales = try g.keep(try lg.concat(sc[0..H], 0)),
                .gamma = try g.keep(try F.get(&lg, src, &name, pre, "unified_pre_gamma", .{}, &.{D})),
            };
            if (gemv) {
                // the H key projections and the value projection as stored, one [(H + 1) D, E]; their biases f32
                var ws: [9]Array = undefined;
                var bs: [9]Array = undefined;
                for (0..H) |i| {
                    ws[i] = try F.raw(src, &name, pre, "key_projs.{d}.weight", .{i}, &.{ D, E });
                    bs[i] = try F.get(&lg, src, &name, pre, "key_projs.{d}.bias", .{i}, &.{D});
                }
                ws[H] = try F.raw(src, &name, pre, "value_proj.weight", .{}, &.{ D, E });
                bs[H] = try F.get(&lg, src, &name, pre, "value_proj.bias", .{}, &.{D});
                var bf16 = true;
                for (ws[0 .. H + 1]) |w| bf16 = bf16 and ops.dtype(w) == .bfloat16;
                if (bf16) {
                    const jw = try g.keep(try lg.concat(ws[0 .. H + 1], 0));
                    const jb = try g.keep(try lg.concat(bs[0 .. H + 1], 0));
                    try ops.evalMany(&.{ jw, jb });
                    if (fused.fault != .misaligned and small_gemv.aligned16(jw)) {
                        lw.kv = .{ .w = jw, .b = jb };
                    } else {
                        g.drop(jw);
                        g.drop(jb);
                        misaligned += 1;
                    }
                } else not_bf16 += 1;
            }
            if (lw.kv == null) {
                var wk: [8]Array = undefined;
                var bk: [8]Array = undefined;
                for (0..H) |i| {
                    wk[i] = try F.get(&lg, src, &name, pre, "key_projs.{d}.weight", .{i}, &.{ D, E });
                    bk[i] = try F.get(&lg, src, &name, pre, "key_projs.{d}.bias", .{i}, &.{D});
                }
                lw.w_k = try g.keep(try lg.concat(wk[0..H], 0));
                lw.b_k = try g.keep(try lg.concat(bk[0..H], 0));
                lw.w_v = try g.keep(try F.get(&lg, src, &name, pre, "value_proj.weight", .{}, &.{ D, E }));
                lw.b_v = try g.keep(try F.get(&lg, src, &name, pre, "value_proj.bias", .{}, &.{D}));
                try outs.appendSlice(gpa, &.{ lw.w_k, lw.b_k, lw.w_v, lw.b_v });
            }
            e.w[k] = lw;
            try outs.appendSlice(gpa, &.{ lw.n_head, lw.bias, lw.n_key, lw.n_query, lw.scales, lw.gamma });
        }
        if (gemv) {
            const on = c.n_layers - not_bf16 - misaligned;
            if (on == c.n_layers) kit.log.info("hy4f: the Engram update: all {d} Engram layers' projections bf16 as stored, 16-byte aligned: their 1 to 6 rows on three launches\n", .{on}) else kit.log.warn("hy4f: the Engram update: {d} of {d} Engram layers keep MLX's op chain on f32 copies ({d} not bf16 as stored, {d} not 16-byte aligned)\n", .{ c.n_layers - on, c.n_layers, not_bf16, misaligned });
        }
        // Materialized now, so they hold no reference into the source's tensors.
        try ops.evalMany(outs.items);
        const mask: store_mod.MaskIds = .{ .pad = c.pad_id };
        e.store = try store_mod.Store.initWith(gpa, h, tm, mask, tables, lru_bytes, pool);
        tmap = null;
        return e;
    }

    pub fn close(e: *Engram) void {
        e.store.deinit();
        e.owned.deinit();
        e.gpa.destroy(e);
    }

    pub fn isEngramLayer(e: *const Engram, layer: u32) bool {
        return e.cfg.indexOf(layer) != null;
    }

    pub fn prefetch(e: *Engram, segs: []const store_mod.Segment) !*store_mod.Batch {
        return e.store.prefetch(segs);
    }

    pub fn finish(e: *Engram, b: *store_mod.Batch) void {
        e.store.finish(b);
    }

    pub fn stats(e: *Engram) store_mod.Stats {
        return e.store.stats();
    }

    /// The streams after decoder layer `layer`'s Engram update, in `g` and in the streams' dtype and shape.
    pub fn apply(e: *Engram, g: *Graph, b: *store_mod.Batch, layer: u32, streams: Array) !Array {
        const k = e.cfg.indexOf(layer) orelse return error.EngramLayer;
        try e.store.wait(b, k);
        return applyRows(g, &e.w[k], &e.cfg, e.pf, b.tokens, &b.layers[k], b.keep, streams);
    }
};

fn need(src: *const quant_abi.Source, name: []const u8) !Array {
    const t = src.tensor(name);
    if (t.ctx == null) {
        kit.log.err("hy4f: the pack has no tensor {s}\n", .{name});
        return error.MissingWeight;
    }
    return .{ .ctx = t.ctx };
}

/// x * rsqrt(mean(x^2) + eps) over the last axis (exllamav3 `_rms`), f32.
fn rms(g: *Graph, x: Array) !Array {
    var c = g.scope();
    defer c.deinit();
    const ms = try c.mean(try c.square(x), -1, true);
    return g.keep(try c.mul(x, try c.rsqrt(try c.add(ms, try c.scalar(rms_eps, .float32)))));
}

/// `apply` on a layer's rows: `lr` the batch's rows of this layer, `keep` its mask. A layer with `kv` (`Opts.gemv`)
/// at 1 ..= 6 rows: the three launches (fused.zig `update`); `pf` (`Opts.pf`) at prompt rows: fused.zig's
/// `prompt` on `kv` or the f32 copies; else fused.zig's prologue (the rows' decode and head norm) and MLX's op chain
/// after it, on `kv`'s slices widened to f32 where set.
pub fn applyRows(g: *Graph, w: *const LayerWeights, cfg: *const root.Config, pf: bool, tokens: u32, lr: *const store_mod.LayerRows, keep: []const f32, streams: Array) !Array {
    const T: c_int = @intCast(tokens);
    const N: c_int = @intCast(cfg.cols());
    const hd: c_int = @intCast(cfg.headDim());
    const D: c_int = @intCast(cfg.hidden);
    const H: c_int = @intCast(cfg.hc_mult);
    const sh = ops.shape(streams);
    if (sh.len < 2 or sh[sh.len - 1] != D or sh[sh.len - 2] != H) return error.EngramStreamsShape;
    var lead: c_int = 1;
    for (sh[0 .. sh.len - 2]) |d| lead *= d;
    if (lead != T) return error.EngramStreamsShape;
    if (tokens == 0) return g.keep(streams);
    var shape_buf: [8]c_int = undefined;
    if (sh.len > shape_buf.len) return error.EngramStreamsShape;
    @memcpy(shape_buf[0..sh.len], sh);
    const out_shape = shape_buf[0..sh.len];
    const out_dtype = ops.dtype(streams);
    const geo: fused.Geo = .{ .n = N, .hd = hd, .d = D, .h = H };
    const sm: fused.Small = .{ .n_head = w.n_head, .bias = w.bias, .n_key = w.n_key, .n_query = w.n_query, .scales = w.scales, .gamma = w.gamma, .signed_int8 = cfg.codec == .signed_int8 };
    if (w.kv) |j| if (fused.takes(tokens, streams, geo)) return fused.update(g, j, sm, geo, rms_eps, gate_floor, tokens, lr, keep, streams);
    if (pf and fused.takesPrompt(tokens, streams, geo)) {
        const p: fused.Proj = if (w.kv) |j| .{ .joined = j } else .{ .copies = .{ .w_k = w.w_k, .b_k = w.b_k, .w_v = w.w_v, .b_v = w.b_v } };
        return fused.prompt(g, p, sm, geo, rms_eps, gate_floor, tokens, lr, keep, streams);
    }

    var c = g.scope();
    defer c.deinit();
    // the projections: the f32 copies, or (`Opts.gemv`, prompt rows) the joined bf16 weight's slices widened
    const HD = H * D;
    const w_k = if (w.kv) |j| try c.astype(try c.sliceAxis(j.w, 0, 0, HD), .float32) else w.w_k;
    const b_k = if (w.kv) |j| try c.sliceAxis(j.b, 0, 0, HD) else w.b_k;
    const w_v = if (w.kv) |j| try c.astype(try c.sliceAxis(j.w, 0, HD, HD + D), .float32) else w.w_v;
    const b_v = if (w.kv) |j| try c.sliceAxis(j.b, 0, HD, HD + D) else w.b_v;
    const keep_a = try c.adopt(mlx.mlx_array_new_data(keep.ptr, &[_]c_int{ T, 1, 1 }, 3, .float32));
    // the rows decoded and head-normed in the prologue (MLX's row sum in MLX's order: fused.zig)
    const emb = try fused.embedding(&c, sm, geo, rms_eps, gate_floor, tokens, lr, keep);
    const key = try c.mul(try rms(&c, try c.reshape(try c.linear(emb, w_k, b_k), &.{ T, H, D })), w.n_key);
    const x = try c.astype(try c.reshape(streams, &.{ T, H, D }), .float32);
    const query = try c.mul(try rms(&c, x), w.n_query);
    const dot = try c.mulScalar(try c.sum(try c.mul(key, query), -1, false), 1.0 / @sqrt(@as(f32, @floatFromInt(D))));
    const mag = try c.sqrt(try c.maximum(try c.abs(dot), try c.scalar(gate_floor, .float32)));
    const gate = try c.sigmoid(try c.mul(mag, try c.call(mlx.mlx_sign, .{dot})));
    const main = try c.mul(try rms(&c, try c.linear(emb, w_v, b_v)), w.gamma);
    const delta = try c.mul(try c.add(try c.expandDims(gate, -1), w.scales), try c.expandDims(main, 1));
    const out = try c.add(x, try c.mul(delta, keep_a));
    return g.keep(try c.reshape(try c.astype(out, out_dtype), out_shape));
}
