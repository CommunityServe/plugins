//! The pack's DFly drafter (`dfly.safetensors`, dense: bf16 in our packs; the turboderp repack's projections fp16, its
//! kv_b fp16, its sinks and fusion gate f32; `dfly_reference.zig` is its float64 copy), as vLLM main
//! 8e45c458 runs it (`vllm/models/hy_v4/nvidia/dfly.py`, `dfly_speculator.py`, `dfly_inputs.py`,
//! `dfly_target_reuse.py`; Flash's policy `vllm/models/hy_v4_flash/dfly_config.py`): its weights as the file holds
//! them, each request slot's source row (the target's final normed hidden and its index layers' selections at the
//! last committed token, which every forward leaves), and proposals from the bonus token. DFly2.1 adds fuse012,
//! anchor-row sampling, low-rank logit correction, and confidence as described by vLLM's common DFly speculator.
//! The draft only proposes: the round (`round.zig`) keeps what the target's own verify argmax agrees with.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const kvb_mix = @import("kvb_mix.zig");
const model = @import("model.zig");
const dfly_rows = @import("dfly_rows.zig");
const small_gemv = @import("small_gemv.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;
const max_l = config.max_dfly_layers;

pub const Layer = struct {
    in_norm: Array,
    post_norm: Array,
    /// Projections `[out, in]` as stored (bf16 or fp16 in a pack).
    q_a: Array,
    q_a_norm: Array,
    q_b: Array,
    kv_a: Array,
    kv_a_norm: Array,
    /// kv_b's k rows per head `[1, H, nope, kv_lora]` and its v rows transposed `[1, H, kv_lora, v]` (stored dtype;
    /// f32 under `cfg.lean`, widened once at the load, unless `cfg.kvb16`).
    wk: Array,
    wv_t: Array,
    gate: Array,
    o: Array,
    post_proj_norm: Array,
    /// f32 `[1, H, 1, 1]`.
    sinks: Array,
    mlp_gate: Array,
    mlp_up: Array,
    mlp_down: Array,
    /// `cfg.lean`: q_a | kv_a | linear_gate `[q_lora + kv_lora + rope + H x v, hidden]` and mlp gate | up
    /// `[2 x mlp, hidden]` (stored dtype). The separate weights above are then row slices of these (`keepFused`).
    qkg: Array = .{},
    mlp_gu: Array = .{},
    q_gu: model.Linear = .{},
    q_down: model.Linear = .{},
    q_qkg: model.Linear = .{},
    q_query: model.Linear = .{},
    q_out: model.Linear = .{},
};

/// A defect planted in a lever's own path by the proofs' red checks; a load never sets it.
pub const Fault = enum { none, sparse_no_causal, lean_gate_shift, rows_reversed };

/// One request slot's source row: the position after it (the next round's `p0`; 0 = none yet), the target's final
/// normed hidden there `[1, H]` f32, and per draft layer its index layer's selection there `[1, at]` bool (null where
/// that layer read every key).
pub const Tail = struct {
    slot: u32 = std.math.maxInt(u32),
    at: u32 = 0,
    hidden: mlx.mlx_array = .{ .ctx = null },
    sel: [max_l]mlx.mlx_array = @splat(.{ .ctx = null }),
    /// The slot's request so far (`ModelTable.meters` reads and resets them): rounds, drafts verified, drafts accepted.
    policy: config.Adaptive = .{},
    rounds: u64 = 0,
    propose_ns: u64 = 0,
    verify_ns: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// Of `accepted`, the drafts kept under `Dfly.typical` that were not their row's argmax.
    lossy: u64 = 0,
    confidence_sum: f64 = 0,
    confidence_count: u64 = 0,

    pub fn clear(t: *Tail) void {
        free(&t.hidden);
        for (&t.sel) |*s| free(s);
        t.at = 0;
    }
};

fn free(x: *mlx.mlx_array) void {
    if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
    x.* = .{ .ctx = null };
}

const max_slots = 4;

pub const Dfly = struct {
    cfg: config.Dfly,
    store: Graph,
    layers: [max_l]Layer = undefined,
    enorm: Array = .{},
    hnorm: Array = .{},
    eh: Array = .{},
    /// f32 `[H]`.
    fgate: Array = .{},
    fgate1: Array = .{},
    fgate2: Array = .{},
    hidden_norm: Array = .{},
    embed_norm: Array = .{},
    hc_gate: Array = .{},
    hc_up: Array = .{},
    hc_down: Array = .{},
    lc_out: Array = .{},
    lc_scale: Array = .{},
    confidence_weight: Array = .{},
    confidence_bias: Array = .{},
    final_norm: Array = .{},
    /// `cfg.lean`: hidden_correction gate | up `[2 x hc_inter, 2 x hidden]` (hc_gate and hc_up its row slices).
    hc_gu: Array = .{},
    readout: model.Linear = .{},
    fault: Fault = .none,
    tails: [max_slots]Tail = @splat(.{}),

    pub fn deinit(d: *Dfly) void {
        for (&d.tails) |*t| t.clear();
        d.store.deinit();
        gpa.destroy(d);
    }

    /// Request slot `slot`'s source row (the oldest other slot's is reused for a new slot).
    pub fn tailFor(d: *Dfly, slot: u32) *Tail {
        for (&d.tails) |*t| if (t.slot == slot) return t;
        for (&d.tails) |*t| if (t.slot == std.math.maxInt(u32)) {
            t.slot = slot;
            return t;
        };
        const t = &d.tails[slot % max_slots];
        t.clear();
        t.* = .{ .slot = slot };
        return t;
    }

    /// Sets slot `slot`'s source row: position `at`'s successor, its hidden `[1, H]` and per draft layer its selection
    /// `[1, at]` (`.ctx` null = every key), each a new reference (the caller keeps its own).
    /// Slot `slot`'s source row, null when it has none.
    pub fn findTail(d: *Dfly, slot: u32) ?*Tail {
        for (&d.tails) |*t| if (t.slot == slot) return t;
        return null;
    }

    pub fn setTail(d: *Dfly, slot: u32, at: u32, hidden: Array, sel: []const Array) void {
        const t = d.tailFor(slot);
        t.clear();
        t.at = at;
        t.hidden = keepRef(hidden);
        for (sel, t.sel[0..sel.len]) |s, *o| o.* = if (s.ctx == null) .{ .ctx = null } else keepRef(s);
    }
};

fn keepRef(x: Array) mlx.mlx_array {
    var r = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&r, x);
    return r;
}

// ── the load ──

fn need(src: *const quant_abi.Source, comptime fmt: []const u8, args: anytype) !Array {
    var nb: [160]u8 = undefined;
    const n = try std.fmt.bufPrint(&nb, config.dfly_prefix ++ fmt, args);
    const t = src.tensor(n);
    if (t.ctx == null) {
        kit.log.err("hy4f: the drafter has no tensor {s}\n", .{n});
        return error.MissingDflyWeight;
    }
    return .{ .ctx = t.ctx };
}

/// The drafter's tensors from `src` (`dfly.safetensors`' names; a fixture's ride its shards), every array evaluated:
/// the projections as stored, the norms and sinks in f32, kv_b split per head. Under `cfg.lean` the projections
/// that read one input are fused (`keepFused`) and kv_b's halves widened to f32, all built in a scope the store does not
/// keep: after the eval the store holds those and no part they came from, the same bytes as without the switch
/// (`config.dflyHeld`).
pub fn load(m: *const model.Model, src: *const quant_abi.Source) !*Dfly {
    const c = &m.cfg;
    const dc = c.dfly.?;
    const d = try gpa.create(Dfly);
    d.* = .{ .cfg = dc, .store = Graph.init(gpa, m.s) };
    errdefer d.deinit();
    const g = &d.store;
    const nh: c_int = @intCast(c.heads);
    const nope: c_int = @intCast(c.qk_nope);
    const vh: c_int = @intCast(c.v_head);
    const lat: c_int = @intCast(c.kv_lora_rank);
    var t = g.scope();
    defer t.deinit();
    // the lean load's parts and their split live in `t`; without the switch the store keeps them, as stored
    const sg: *Graph = if (dc.lean) &t else g;
    // In affine mode the original projection handles only live through load.
    // Keep kv_b, norms, correction, and the shared target weights in their original formats.
    var dense = g.scope();
    defer dense.deinit();
    const affine = dc.logit_correction != null and dc.lean and mlx.streamIsGpu(m.s) and c.draft_bits > 0;
    const projections: *Graph = if (affine) &dense else g;
    for (d.layers[0..dc.layers], 0..) |*ly, i| {
        const kvb = try sg.reshape(try need(src, "{d}.self_attn.kv_b_proj.weight", .{i}), &.{ nh, nope + vh, lat });
        const wk = try sg.contiguous(try sg.reshape(try sg.sliceAxis(kvb, 1, 0, nope), &.{ 1, nh, nope, lat }));
        const wv_t = try sg.contiguous(try sg.reshape(try sg.transpose(try sg.sliceAxis(kvb, 1, nope, nope + vh), &.{ 0, 2, 1 }), &.{ 1, nh, lat, vh }));
        const q_a = try need(src, "{d}.self_attn.q_a_proj.weight", .{i});
        const kv_a = try need(src, "{d}.self_attn.kv_a_proj_with_mqa.weight", .{i});
        const gate = try need(src, "{d}.self_attn.linear_gate.weight", .{i});
        const mlp_gate = try need(src, "{d}.mlp.gate_proj.weight", .{i});
        const mlp_up = try need(src, "{d}.mlp.up_proj.weight", .{i});
        ly.* = .{
            .in_norm = try loadNorm(g, try need(src, "{d}.input_layernorm.weight", .{i})),
            .post_norm = try loadNorm(g, try need(src, "{d}.post_attention_layernorm.weight", .{i})),
            .q_a = if (dc.lean) .{} else try g.keep(q_a),
            .q_a_norm = try loadNorm(g, try need(src, "{d}.self_attn.q_a_layernorm.weight", .{i})),
            .q_b = try projections.keep(try need(src, "{d}.self_attn.q_b_proj.weight", .{i})),
            .kv_a = if (dc.lean) .{} else try g.keep(kv_a),
            .kv_a_norm = try loadNorm(g, try need(src, "{d}.self_attn.kv_a_layernorm.weight", .{i})),
            // `cfg.kvb16` with the lean load: the halves as stored (the forward reads them in the kernel)
            .wk = if (dc.lean) try g.keep(if (dc.kvb16) wk else try t.astype(wk, .float32)) else wk,
            .wv_t = if (dc.lean) try g.keep(if (dc.kvb16) wv_t else try t.astype(wv_t, .float32)) else wv_t,
            .gate = if (dc.lean) .{} else try g.keep(gate),
            .o = try projections.keep(try need(src, "{d}.self_attn.o_proj.weight", .{i})),
            .post_proj_norm = try loadNorm(g, try need(src, "{d}.self_attn.post_proj_norm.weight", .{i})),
            .sinks = try g.reshape(try loadNorm(g, try need(src, "{d}.self_attn.learnable_sink_param", .{i})), &.{ 1, nh, 1, 1 }),
            .mlp_gate = if (dc.lean) .{} else try g.keep(mlp_gate),
            .mlp_up = if (dc.lean) .{} else try g.keep(mlp_up),
            .mlp_down = try projections.keep(try need(src, "{d}.mlp.down_proj.weight", .{i})),
        };
        if (dc.lean) {
            ly.qkg = try keepFused(projections, &t, &.{ q_a, kv_a, gate }, &.{ &ly.q_a, &ly.kv_a, &ly.gate });
            ly.mlp_gu = try keepFused(projections, &t, &.{ mlp_gate, mlp_up }, &.{ &ly.mlp_gate, &ly.mlp_up });
        }
    }
    d.enorm = try loadNorm(g, try need(src, "mtp_fusion.enorm.weight", .{}));
    d.hnorm = try loadNorm(g, try need(src, "mtp_fusion.hnorm.weight", .{}));
    d.eh = try g.keep(try need(src, "mtp_fusion.eh_proj.weight", .{}));
    d.fgate = try loadNorm(g, try need(src, "mtp_fusion.gate", .{}));
    if (dc.logit_correction != null) {
        d.fgate1 = try loadNorm(g, try need(src, "mtp_fusion.gate1", .{}));
        d.fgate2 = try loadNorm(g, try need(src, "mtp_fusion.gate2", .{}));
        try loadCorrection(d, &t, src, "logit_correction.");
        d.lc_out = try g.keep(try need(src, "logit_correction.out_proj.weight", .{}));
        d.lc_scale = try loadNorm(g, try need(src, "logit_correction.slot_scale", .{}));
        d.confidence_weight = try g.keep(try need(src, "confidence_head.proj.weight", .{}));
        d.confidence_bias = try loadNorm(g, try need(src, "confidence_head.proj.bias", .{}));
    } else try loadCorrection(d, &t, src, "hidden_correction.");
    d.final_norm = try loadNorm(g, try need(src, "final_norm.weight", .{}));
    // `t`'s references go before the eval, so the parts it read are pinned by nothing the store keeps once it has run
    t.deinit();
    t = g.scope();
    const v = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(v);
    for (g.owned.buf[0..g.owned.n]) |x| _ = mlx.mlx_vector_array_append_value(v, x);
    for (g.owned.heap.items) |x| _ = mlx.mlx_vector_array_append_value(v, x);
    try mlx.check(mlx.mlx_eval(v));
    if (dc.logit_correction != null) {
        for (g.owned.buf[0..g.owned.n]) |x| try checkFinite(g, x);
        for (g.owned.heap.items) |x| try checkFinite(g, x);
    }
    if (dc.logit_correction != null and dc.lean and mlx.streamIsGpu(m.s)) {
        if (affine) {
            for (dense.owned.buf[0..dense.owned.n]) |x| try checkFinite(g, x);
            for (dense.owned.heap.items) |x| try checkFinite(g, x);
            for (d.layers[0..dc.layers]) |*ly| {
                ly.q_gu = try compress(g, ly.mlp_gu, c.draft_bits);
                ly.q_down = try compress(g, ly.mlp_down, c.draft_bits);
                ly.q_qkg = try compress(g, ly.qkg, c.draft_bits);
                ly.q_query = try compress(g, ly.q_b, c.draft_bits);
                ly.q_out = try compress(g, ly.o, c.draft_bits);
                // The split views also reference dense's fused buffers.
                inline for (.{ "q_a", "kv_a", "gate", "qkg", "q_b", "o", "mlp_gate", "mlp_up", "mlp_gu", "mlp_down" }) |name|
                    @field(ly, name) = .{};
            }
        }
        if (c.draft_head_bits > 0) {
            if (m.fast_head.ctx == null) {
                kit.log.err("hy4f: HY4F_DRAFT_HEAD_BITS requires an active BF16 vocabulary projection\n", .{});
                return error.Hy4fDraftReadoutRequiresBF16;
            }
            d.readout = try compress(g, m.fast_head, c.draft_head_bits);
        }
        kit.log.info("hy4f: draft-only affine bits={d}, head={d} (zero retains BF16)\n", .{ c.draft_bits, c.draft_head_bits });
    }
    logPaths(d, c.dfly_gemv and mlx.streamIsGpu(m.s), mlx.streamIsGpu(m.s) and kit.mlx_device.tf32Matmul());
    return d;
}

fn loadCorrection(d: *Dfly, temp: *Graph, src: *const quant_abi.Source, comptime prefix: []const u8) !void {
    const g = &d.store;
    d.hidden_norm = try loadNorm(g, try need(src, prefix ++ "hidden_norm.weight", .{}));
    d.embed_norm = try loadNorm(g, try need(src, prefix ++ "embed_norm.weight", .{}));
    const gate = try need(src, prefix ++ "gate_proj.weight", .{});
    const up = try need(src, prefix ++ "up_proj.weight", .{});
    if (d.cfg.lean) {
        d.hc_gu = try keepFused(g, temp, &.{ gate, up }, &.{ &d.hc_gate, &d.hc_up });
    } else {
        d.hc_gate = try g.keep(gate);
        d.hc_up = try g.keep(up);
    }
    d.hc_down = try g.keep(try need(src, prefix ++ "down_proj.weight", .{}));
}

fn loadNorm(g: *Graph, x: Array) !Array {
    return if (ops.dtype(x) == .float32) g.keep(x) else g.astype(x, .float32);
}

fn checkFinite(parent: *Graph, value: Array) !void {
    var g = parent.scope();
    defer g.deinit();
    const finite = try g.call(mlx.mlx_isfinite, .{value});
    const all = try g.call(mlx.mlx_all, .{ finite, false });
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, all));
    if (!ok) return error.Hy4fDflyNonFiniteWeight;
}

/// The load's engagement lines for the drafter's dtype-keyed paths, once: `Config.dfly_gemv` (how many of the linears
/// `lin` reads the small GEMV takes, by stored dtype; a warning naming those that stay on MLX's matmul) and
/// `Dfly.kvb16` (kv_b's halves as stored on the kernel's NAX GEMM, or a warning where their dtype keeps MLX's f32
/// matmul on them widened a call). `gemv`: the switch on a Metal stream; `nax`: the device runs MLX's NAX GEMM (Metal,
/// NAX, TF32 on), where the kv_b GEMM serves; elsewhere both keep MLX's matmuls (the portable path), said once.
fn logPaths(d: *const Dfly, gemv: bool, nax: bool) void {
    if (gemv) {
        var ws: [8 * max_l + 6]Array = undefined;
        var n: usize = 0;
        for (d.layers[0..d.cfg.layers]) |*ly| {
            if (ly.q_gu.s.ctx != null) continue;
            const lean = [5]Array{ ly.qkg, ly.q_b, ly.o, ly.mlp_gu, ly.mlp_down };
            const plain = [8]Array{ ly.q_a, ly.q_b, ly.kv_a, ly.gate, ly.o, ly.mlp_gate, ly.mlp_up, ly.mlp_down };
            const per: []const Array = if (d.cfg.lean) &lean else &plain;
            @memcpy(ws[n..][0..per.len], per);
            n += per.len;
        }
        const lean_rest = [3]Array{ d.eh, d.hc_gu, d.hc_down };
        const plain_rest = [4]Array{ d.eh, d.hc_gate, d.hc_up, d.hc_down };
        const rest: []const Array = if (d.cfg.lean) &lean_rest else &plain_rest;
        @memcpy(ws[n..][0..rest.len], rest);
        n += rest.len;
        if (d.cfg.logit_correction != null) {
            ws[n] = d.lc_out;
            ws[n + 1] = d.confidence_weight;
            n += 2;
        }
        var bf: usize = 0;
        var hf: usize = 0;
        var other: ?ops.Dtype = null;
        for (ws[0..n]) |w| switch (ops.dtype(w)) {
            .bfloat16 => bf += 1,
            .float16 => hf += 1,
            else => |t| other = t,
        };
        if (other) |t|
            kit.log.warn("hy4f: dfly_gemv: {d} of the drafter's {d} linears stored {s} stay on MLX's matmul (the small GEMV takes bf16 and fp16 as stored); {d} bf16, {d} fp16 on it\n", .{ n - bf - hf, n, @tagName(t), bf, hf })
        else
            kit.log.info("hy4f: dfly_gemv: {d} dense drafter linears on the small GEMV as stored ({d} bf16, {d} fp16)\n", .{ n, bf, hf });
    }
    if (d.cfg.kvb16) {
        const t = ops.dtype(d.layers[0].wk);
        if (!nax)
            kit.log.info("hy4f: the drafter's kv_b matmuls: this device runs no NAX GEMM with TF32 (or no Metal): MLX's f32 matmul on its halves ({s}) widened a call\n", .{@tagName(t)})
        else if (t == .bfloat16 or t == .float16)
            kit.log.info("hy4f: the drafter's kv_b matmuls on its halves as stored ({s}) where MLX's f32 matmuls run its NAX GEMM{s}\n", .{ @tagName(t), if (d.cfg.lean) "; the lean load keeps the stored halves, not f32 ones" else "" })
        else
            kit.log.warn("hy4f: the drafter's kv_b is stored {s}: its matmuls stay on MLX's f32 matmul (the kv_b GEMM takes bf16 and fp16 halves)\n", .{@tagName(t)});
    }
}

/// The lean load's fused weight: `parts` (each `[n_i, in]` as stored, row-contiguous) as one `[sum n_i, in]` the store
/// keeps, built in `t` so the store keeps no part, and in `views` each part as a row slice of it: row-contiguous at a
/// row offset, so a matmul on a slice runs the part's own kernel on the part's own words. Parts of different dtypes are
/// refused by name: MLX's concat would promote them (bf16 with fp16 to f32), a weight the bill prices as stored.
fn keepFused(g: *Graph, t: *Graph, parts: []const Array, views: []const *Array) !Array {
    const dt = ops.dtype(parts[0]);
    for (parts[1..]) |p| if (ops.dtype(p) != dt) {
        kit.log.err("hy4f: the drafter's lean load joins projections stored {s} and {s}: one dtype a join (the repack writes them alike)\n", .{ @tagName(dt), @tagName(ops.dtype(p)) });
        return error.Hy4fDflyJoinDtypes;
    };
    const f = try g.keep(try t.contiguous(try t.concat(parts, 0)));
    var at: c_int = 0;
    for (parts, views) |p, v| {
        const n = ops.shape(p)[0];
        v.* = try g.sliceAxis(f, 0, at, at + n);
        at += n;
    }
    return f;
}

const Arrays = std.StringHashMapUnmanaged(mlx.mlx_array);

fn arraysGet(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
    const arrays: *const Arrays = @ptrCast(@alignCast(ctx.?));
    const a = arrays.get(name.slice()) orelse return .{};
    return .{ .ctx = a.ctx };
}

/// `dfly.safetensors` in `model_dir`, read whole (its arrays bound to the drafter, the file's map freed).
/// copied_from: CommunityServe/plugins plugins/inkling2/src/drafter.zig `loadFile` (the file's name).
pub fn loadFile(m: *const model.Model, model_dir: []const u8) !*Dfly {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ model_dir, config.dfly_file }, 0);
    defer gpa.free(path);
    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    try mlx.check(mlx.mlx_load_safetensors(&map, &meta, path, s));
    var arrays: Arrays = .empty;
    defer {
        var it = arrays.iterator();
        while (it.next()) |e| {
            _ = mlx.mlx_array_free(e.value_ptr.*);
            gpa.free(e.key_ptr.*);
        }
        arrays.deinit(gpa);
    }
    const iter = mlx.mlx_map_string_to_array_iterator_new(map);
    defer _ = mlx.mlx_map_string_to_array_iterator_free(iter);
    while (true) {
        var key: ?[*:0]const u8 = null;
        var value = mlx.mlx_array_new();
        if (mlx.mlx_map_string_to_array_iterator_next(&key, &value, iter) != 0 or key == null) {
            _ = mlx.mlx_array_free(value);
            break;
        }
        const name = gpa.dupe(u8, std.mem.span(key.?)) catch |e| {
            _ = mlx.mlx_array_free(value);
            return e;
        };
        arrays.put(gpa, name, value) catch |e| {
            gpa.free(name);
            _ = mlx.mlx_array_free(value);
            return e;
        };
    }
    const src: quant_abi.Source = .{ .ctx = &arrays, .get = arraysGet };
    return load(m, &src);
}

// ── the draft ──

/// Create an optional group-64 affine copy for proposal generation only.
/// The verifier continues to use the target's original projections.
fn compress(g: *Graph, w: Array, bits: u32) !model.Linear {
    if (ops.dtype(w) != .bfloat16 or ops.shape(w).len != 2 or @rem(ops.shape(w)[1], 64) != 0) return error.Hy4fDraftAffineLayout;
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, g.s));
    try mlx.check(mlx.mlx_eval(q));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*a, i| {
        var x = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&x, q, i)) catch |err| {
            _ = mlx.mlx_array_free(x);
            return err;
        };
        a.* = try g.adopt(x);
    }
    try checkFinite(g, parts[1]);
    try checkFinite(g, parts[2]);
    return .{ .w = parts[0], .s = parts[1], .b = parts[2], .group_size = 64, .bits = bits };
}

fn applyDraft(m: *const model.Model, g: *Graph, x: Array, w: Array, q: *const model.Linear) !Array {
    if (q.s.ctx == null) return lin(m, g, x, w);
    return model.f32s(g, try q.forward(g, try g.astype(x, .bfloat16)));
}

fn readout(d: *const Dfly, m: *const model.Model, g: *Graph, h: Array) !Array {
    if (d.readout.s.ctx == null) return model.head(m, g, h);
    return model.f32s(g, try d.readout.forward(g, try g.astype(h, .bfloat16)));
}

/// `x @ w^T` with `x` in `w`'s stored dtype and `w` as stored, f32 out. Not the activation dtype: with act f32 an f32 `x`
/// against bf16 drafter weights would make MLX promote every weight to f32 on every call (a 2 GB bf16 -> f32 copy and an
/// f32 GEMV over 4 GB a round); the drafter's linears are MLX's, not turboexl3's, and keep control's bf16 inputs. With
/// act bf16 this is the same call as before. fp16 weights (the turboderp repack's) take fp16 inputs, as exllamav3's
/// drafter runs these linears (dev 2d79ab55 `hy_v4_flash_dfly.py`: the norms before them `out_dtype = torch.half`, the
/// MLPs' `interm_dtype = torch.half`; its EXL3 kernels read fp16 rows).
/// `Config.dfly_gemv`: the plugin's small-M GEMV (`small_gemv.zig`) where it takes the call (bf16 or fp16 weights,
/// 1 ..= 6 rows: every drafter call on a pack; f32 weights, the proof fixture's, stay on MLX's, as `load` logs), its f32
/// output in place of the cast.
fn lin(m: *const model.Model, g: *Graph, x: Array, w: Array) !Array {
    const xw = try g.astype(x, ops.dtype(w));
    // a Metal kernel: off Metal (a CUDA or CPU stream) MLX's matmul
    if (m.cfg.dfly_gemv and mlx.streamIsGpu(g.s) and small_gemv.rows(xw, w) != null) return small_gemv.gemv(g, xw, w);
    return model.f32s(g, try g.linear(xw, w, null));
}

/// The lean load's SwiGLU MLP on `x` f32: one matmul for gate | up (`gu` `[2 n, in]`), its halves, `down`.
fn mlpLean(m: *const model.Model, g: *Graph, x: Array, gu: Array, down: Array) !Array {
    const n = @divExact(ops.shape(gu)[0], 2);
    const y = try lin(m, g, x, gu);
    return lin(m, g, try model.swigluOut(g, try g.sliceAxis(y, 1, 0, n), try g.sliceAxis(y, 1, n, 2 * n), 0), down);
}

pub const Drafted = struct {
    /// The drafts `[k]` uint32 (lazy).
    tokens: Array,
    /// Each step's logits `[k, vocab]` f32 (the proofs read them).
    logits: Array,
    /// DFly2.1 confidence `[k, 1]`, for telemetry rather than acceptance.
    confidence: ?Array = null,
};

/// Draft `k` proposals from bonus token `t1` at `p0`. Fuse the first query rows with the cached target state, run
/// the causal draft block, then correct and sample each slot in order. A slot's argmax provides the previous token
/// for the following slot. DFly2.1 starts on row zero and corrects logits. DFly2 starts on row one and corrects hidden.
pub fn draft(d: *const Dfly, m: *const model.Model, g: *Graph, cops: *const abi.CacheOps, cache: abi.Handle, tail: *const Tail, t1: u32, p0: u32, k: u32) !Drafted {
    const c = &m.cfg;
    const eps = c.rms_norm_eps;
    if (k == 0 or k > d.cfg.drafts) return error.Hy4fDflyProposalDepth;
    const from_anchor = d.cfg.logit_correction != null;
    const batched = from_anchor and c.dfly_batch_head;
    const block: c_int = @intCast(if (batched) k else d.cfg.queryRows());
    var ids: [config.dfly21_drafts]u32 = @splat(d.cfg.mask_id);
    ids[0] = t1;
    const e = try model.f32s(g, try model.embedRows(m, g, try g.fromSlice(u32, ids[0..@intCast(block)], &.{block})));
    const e0 = try g.sliceAxis(e, 0, 0, 1);
    const h: Array = .{ .ctx = tail.hidden.ctx };
    const fused = try lin(m, g, try g.concat(&.{ try model.norm(g, e0, d.enorm, eps), try model.norm(g, h, d.hnorm, eps) }, 1), d.eh);
    const first = try g.add(e0, try g.mul(d.fgate, fused));
    var x = if (from_anchor) fusion: {
        if (block == 1) break :fusion first;
        const second = try g.add(try g.sliceAxis(e, 0, 1, 2), try g.mul(d.fgate1, fused));
        if (block == 2) break :fusion try g.concat(&.{ first, second }, 0);
        const third = try g.add(try g.sliceAxis(e, 0, 2, 3), try g.mul(d.fgate2, fused));
        if (block == 3) break :fusion try g.concat(&.{ first, second, third }, 0);
        break :fusion try g.concat(&.{ first, second, third, try g.sliceAxis(e, 0, 3, block) }, 0);
    } else try g.concat(&.{ first, try g.sliceAxis(e, 0, 1, block) }, 0);
    var res: ?Array = null;
    for (d.layers[0..d.cfg.layers], 0..) |*ly, i| {
        if (res) |r| x = try g.add(x, r);
        const r = x;
        const sel: Array = .{ .ctx = tail.sel[i].ctx };
        const a = try attention(d, m, g, ly, cops, cache, try model.norm(g, x, ly.in_norm, eps), p0, d.cfg.kv_layers[i], if (sel.ctx == null) null else sel);
        x = try g.add(a, r);
        res = x;
        const xm = try model.norm(g, x, ly.post_norm, eps);
        x = if (d.cfg.lean)
            if (ly.q_gu.s.ctx == null) try mlpLean(m, g, xm, ly.mlp_gu, ly.mlp_down) else quant: {
                const n = @divExact(ops.shape(ly.q_gu.w)[0], 2);
                const y = try applyDraft(m, g, xm, ly.mlp_gu, &ly.q_gu);
                const act = try model.swigluOut(g, try g.sliceAxis(y, 1, 0, n), try g.sliceAxis(y, 1, n, 2 * n), 0);
                break :quant try applyDraft(m, g, act, ly.mlp_down, &ly.q_down);
            }
        else
            try lin(m, g, try model.swigluOut(g, try lin(m, g, xm, ly.mlp_gate), try lin(m, g, xm, ly.mlp_up), 0), ly.mlp_down);
    }
    const hid = try model.norm(g, try g.add(x, res.?), d.final_norm, eps);
    // Only the correction depends on previously drafted tokens.
    const base_logits = if (batched) try readout(d, m, g, try g.sliceAxis(hid, 0, 0, @intCast(k))) else null;
    var toks: [config.dfly21_drafts]Array = undefined;
    var lgs: [config.dfly21_drafts]Array = undefined;
    var probs: [config.dfly21_drafts]Array = undefined;
    var prev = try g.fromSlice(u32, &.{t1}, &.{1});
    for (0..k) |s| {
        const si: c_int = @intCast(s);
        const row = si + @as(c_int, @intFromBool(!from_anchor));
        const hk = try g.sliceAxis(hid, 0, row, row + 1);
        const pe = try model.f32s(g, try model.embedRows(m, g, prev));
        const cat = try g.concat(&.{ try model.norm(g, hk, d.hidden_norm, eps), try model.norm(g, pe, d.embed_norm, eps) }, 1);
        const delta = if (d.cfg.lean)
            try mlpLean(m, g, cat, d.hc_gu, d.hc_down)
        else
            try lin(m, g, try model.swigluOut(g, try lin(m, g, cat, d.hc_gate), try lin(m, g, cat, d.hc_up), 0), d.hc_down);
        if (from_anchor) {
            const low = try g.mul(delta, try g.sliceAxis(d.lc_scale, 0, si, si + 1));
            const base = if (base_logits) |b| try g.sliceAxis(b, 0, si, si + 1) else try readout(d, m, g, hk);
            lgs[s] = try g.add(base, try lin(m, g, low, d.lc_out));
            const conf = try lin(m, g, try g.concat(&.{ hk, low }, 1), d.confidence_weight);
            probs[s] = try g.sigmoid(try g.add(conf, d.confidence_bias));
        } else lgs[s] = try model.head(m, g, try g.add(hk, delta));
        prev = try g.astype(try g.argmax(lgs[s], -1, false), .uint32);
        toks[s] = prev;
    }
    return .{
        .tokens = try g.concat(toks[0..k], 0),
        .logits = try g.concat(lgs[0..k], 0),
        .confidence = if (from_anchor) try g.concat(probs[0..k], 0) else null,
    };
}

/// Draft layer `ly` on the block's normed rows `x` `[R, H]` at `p0 ..`: its own MLA projections, rope at the indexed
/// layers' theta (the target KV layers' own: `HYV4FlashDFlySpeculatorConfig.target_rope_parameters`), GPT-J pairs,
/// over target layer `kvl`'s cached latent rows `0 .. p0` (the target's own keys, its rope applied) at the source row's
/// selection `sel` `[1, p0]`, then the block's rows causally (`_build_dfly_reuse_indices_kernel`: history < anchor, then
/// anchor + j for j <= the query's offset), scale qk^-0.5, one sink per head; the per-element sigmoid gate, o_proj,
/// post_proj_norm (`HYV4MLAAttention.forward`). f32 `[R, H]`.
fn attention(d: *const Dfly, m: *const model.Model, g: *Graph, ly: *const Layer, cops: *const abi.CacheOps, cache: abi.Handle, x: Array, p0: u32, kvl: u32, sel: ?Array) !Array {
    const c = &m.cfg;
    const eps = c.rms_norm_eps;
    const nh: c_int = @intCast(c.heads);
    const nope: c_int = @intCast(c.qk_nope);
    const rope: c_int = @intCast(c.qk_rope);
    const qk: c_int = nope + rope;
    const lat: c_int = @intCast(c.kv_lora_rank);
    const vh: c_int = @intCast(c.v_head);
    const pos: c_int = @intCast(p0);
    const block = ops.shape(x)[0];
    const lean = d.cfg.lean;
    // the lean load: q_a, kv_a and linear_gate as one matmul on the input cast once
    const qa_n: c_int = @intCast(c.q_lora_rank);
    const kv_n = lat + rope;
    const fused: ?Array = if (lean) try applyDraft(m, g, x, ly.qkg, &ly.q_qkg) else null;
    const shift: c_int = @intFromBool(d.fault == .lean_gate_shift);
    const qa = if (fused) |f| try g.sliceAxis(f, 1, 0, qa_n) else try lin(m, g, x, ly.q_a);
    const q_resid = try model.norm(g, qa, ly.q_a_norm, eps);
    const q = try g.transpose(try g.reshape(try applyDraft(m, g, q_resid, ly.q_b, &ly.q_query), &.{ 1, block, nh, qk }), &.{ 0, 2, 1, 3 });
    const q_pe = try model.ropeGptj(g, try g.sliceAxis(q, 3, nope, qk), c.theta_indexed, 1, pos);
    const ckv = if (fused) |f| try g.sliceAxis(f, 1, qa_n, qa_n + kv_n) else try lin(m, g, x, ly.kv_a);
    const c_kv = try g.reshape(try model.norm(g, try g.sliceAxis(ckv, 1, 0, lat), ly.kv_a_norm, eps), &.{ 1, 1, block, lat });
    const k_pe = try model.ropeGptj(g, try g.reshape(try g.sliceAxis(ckv, 1, lat, lat + rope), &.{ 1, 1, block, rope }), c.theta_indexed, 1, pos);
    var view: abi.KvView = .{};
    if (!cops.view(cache, kvl, .{ .ctx = g.s.ctx }, &view).isOk()) return error.CacheViewRefused;
    defer cops.release(&view);
    const hist_c: Array = .{ .ctx = view.k.ctx }; // [1, 1, p0, lat + rope], the cache's dtype
    if (ops.shape(hist_c)[2] != pos) return error.Hy4fDflyHistoryLength;
    const blk = try g.concat(&.{ c_kv, k_pe }, 3); // [1, 1, 6, lat + rope]
    const qcat = try g.concat(&.{ try kvbDraft(d, m, g, try g.sliceAxis(q, 3, 0, nope), ly.wk), q_pe }, 3);
    const o_lat = if (d.cfg.sparse and sel != null) try attendSelected(d, m, g, qcat, hist_c, &view, blk, ly.sinks, sel.?) else dense: {
        const keys = try g.concat(&.{ try model.f32s(g, hist_c), blk }, 2);
        const latent = try g.sliceAxis(keys, 3, 0, lat);
        const extra: ?Array = if (sel) |s| try g.concat(&.{ try g.broadcast(s, &.{ block, pos }), try g.ones(&.{ block, block }, .bool_) }, 1) else null;
        break :dense try attend(m, g, qcat, keys, latent, ly.sinks, p0, extra);
    };
    // kv_b's halves: f32 as the lean load keeps them, otherwise widened here
    const o = try kvbDraft(d, m, g, o_lat, ly.wv_t); // [1, H, block, v]
    const flat = try g.reshape(try g.transpose(o, &.{ 0, 2, 1, 3 }), &.{ block, nh * vh });
    const gate_in = if (fused) |f| try g.sliceAxis(f, 1, qa_n + kv_n - shift, qa_n + kv_n - shift + nh * vh) else try lin(m, g, x, ly.gate);
    const gated = try g.mul(flat, try g.sigmoid(gate_in));
    const out = try model.norm(g, try applyDraft(m, g, gated, ly.o, &ly.q_out), ly.post_proj_norm, eps);
    return out;
}

/// `x @ w` for one of the drafter's kv_b halves `w` (`[1, H, K, N]`, f32 under `cfg.lean`, else as stored): under
/// `Dfly.cfg.kvb16` on the stored bf16 or fp16 half in MLX's NAX GEMM where it serves (`kvb_mix.matmulStored`:
/// the same words), else MLX's f32 matmul on it widened (a no-op for the lean load's f32 halves).
fn kvbDraft(d: *const Dfly, m: *const model.Model, g: *Graph, x: Array, w: Array) !Array {
    if (d.cfg.kvb16 and m.cfg.bf16_kvb and ops.shape(x)[2] == 1) {
        if (try kvb_mix.matmul(g, x, w, .{ .mix = true, .bf16 = true })) |y| return y;
    }
    if (d.cfg.kvb16) if (try kvb_mix.matmulStored(g, x, w)) |y| return y;
    return g.matmul(x, try model.f32s(g, w));
}

/// The draft's attention core over `keys` (the history at positions `0 .. p0`, the block's rows after it), `extra` the
/// history's selection: the runner's absorbed core with its causal mask and sinks.
fn attend(m: *const model.Model, g: *Graph, qcat: Array, keys: Array, latent: Array, sinks: Array, p0: u32, extra: ?Array) !Array {
    return model.attendPieces(m, g, qcat, keys, latent, sinks, @intCast(p0), 0, null, null, extra, null);
}

/// The source row's selected history rows of `sel` `[1, p0]` (at most `candidate()` true): their positions `[w]`
/// (`w = min(candidate, p0)`; the trues first in ascending order, then falses where fewer are true) and which are
/// selected. Below `p0` rows, MLX's stable sort (`sortedRows`) or, `kernel` (`cfg.rows`), the same words in one
/// launch (`dfly_rows.compact`, `fault` its red check's).
pub fn selectedRows(c: *const config.Config, g: *Graph, sel: Array, kernel: bool, fault: dfly_rows.Fault) !dfly_rows.Rows {
    const pos = ops.shape(sel)[1];
    const w: c_int = @min(@as(c_int, @intCast(c.candidate())), pos);
    const flat = try g.reshape(sel, &.{pos});
    if (w == pos) {
        const idx = try g.arange(0, @floatFromInt(pos), 1, .int32);
        return .{ .idx = idx, .valid = try g.take(flat, idx, 0) };
    }
    return if (kernel) dfly_rows.compact(g, flat, w, fault) else sortedRows(g, flat, w);
}

/// The first `w` positions of `flat` `[P]` bool in MLX's argpartition order of `-int(flat)` (its GPU merge sort, stable:
/// the trues ascending, then the falses ascending), uint32, and `flat` there.
pub fn sortedRows(g: *Graph, flat: Array, w: c_int) !dfly_rows.Rows {
    const idx = try g.sliceAxis(try g.argpartition(try g.neg(try g.astype(flat, .int32)), w - 1, 0), 0, 0, w);
    return .{ .idx = idx, .valid = try g.take(flat, idx, 0) };
}

/// The sparse attention's core (`cfg.sparse`): the queries `qcat` `[1, H, 6, D]` against only the source row's selected history rows of
/// `hist` `[1, 1, p0, D]` (cache dtype; gathered, then f32) and the block's rows `blk` `[1, 1, 6, D]` f32 causally, the
/// heads folded into the GEMM's rows (`model.foldedCore`, the base path's sink and scale). `[1, H, 6, lat]`.
/// The planted `sparse_no_causal` lets every query read every block row.
fn attendSelected(d: *const Dfly, m: *const model.Model, g: *Graph, qcat: Array, hist: Array, view: *const abi.KvView, blk: Array, sinks: Array, sel: Array) !Array {
    const c = &m.cfg;
    const lat: c_int = @intCast(c.kv_lora_rank);
    const block = ops.shape(blk)[2];
    const pick = try selectedRows(c, g, sel, d.cfg.rows, if (d.fault == .rows_reversed) .reversed else .none);
    const w = ops.shape(pick.idx)[0];
    const packed_kv = if (c.requires_affine_experts) try @import("affine_kv.zig").Affine.from(view) else null;
    const rows = try model.f32s(g, if (packed_kv) |a| try a.selected(g, pick.idx) else try g.take(hist, pick.idx, 2)); // [1, 1, w, D]
    const keys = try g.concat(&.{ rows, blk }, 2);
    const kj = try g.reshape(try g.arange(0, @floatFromInt(block), 1, .int32), &.{ 1, block });
    const qi = try g.reshape(try g.arange(0, @floatFromInt(block), 1, .int32), &.{ block, 1 });
    const causal = if (d.fault == .sparse_no_causal) try g.ones(&.{ block, block }, .bool_) else try g.call(mlx.mlx_less_equal, .{ kj, qi });
    const allowed = try g.concat(&.{ try g.broadcast(try g.reshape(pick.valid, &.{ 1, w }), &.{ block, w }), causal }, 1);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.qkHead())));
    const o = try model.foldedCore(g, qcat, keys, lat, sinks, allowed, scale);
    return o;
}

test "hy4f gpu: DFly2.1 affine proposal handles multiple groups without changing BF16 source" {
    if (@import("gpu_tests.zig").skip()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const x = try g.ones(&.{ 2, 128 }, .bfloat16);
    var weights: [32 * 128]f32 = undefined;
    for (&weights, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i / 128)) + (if (i % 128 < 64) @as(f32, -2) else @as(f32, 1)) + @as(f32, @floatFromInt(i % 2));
    const w = try g.astype(try g.fromSlice(f32, &weights, &.{ 32, 128 }), .bfloat16);
    try testing.expectError(error.Hy4fDraftAffineLayout, compress(&g, try g.ones(&.{ 32, 65 }, .bfloat16), 4));
    try testing.expectError(error.Hy4fDraftAffineLayout, compress(&g, try g.astype(w, .float32), 8));
    for ([_]u32{ 4, 8 }) |bits| {
        const q = try compress(&g, w, bits);
        try testing.expectEqual(@as(c_int, @intCast(128 / 32 * bits)), ops.shape(q.w)[1]);
        const y = try model.f32s(&g, try q.forward(&g, x));
        try ops.eval(y);
        const data = mlx.mlx_array_data_float32(y) orelse return error.NoData;
        for (0..64) |i| try testing.expectEqual(@as(f32, @floatFromInt(128 * (i % 32))), data[i]);
    }
    const original = try g.astype(w, .float32);
    try ops.eval(original);
    const data = mlx.mlx_array_data_float32(original) orelse return error.NoData;
    try testing.expectEqualSlices(f32, &weights, data[0..weights.len]);
}
