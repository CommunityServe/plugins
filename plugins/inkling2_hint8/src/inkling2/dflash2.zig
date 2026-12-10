//! Inkling 2's DFlash2 block drafter (`incoai/Inkling-2-Mini-DFlash2`, in the pack's `drafter/`), as z-lab's MLX
//! reference runs it (`dflash/model_mlx.py`, MIT): five sliding layers over a block of one anchor (the committed
//! token's normed embedding) and `block - 1` copies of the mask token's. The layers attend the trunk's taps, projected
//! once through `fc` and `hidden_norm`, at the newest `window - 1` committed positions and the block in both
//! directions, under a rotary over absolute positions; a grouped dynamic convolution (kernels `base + projected from
//! the input`) wraps attention and the MLP. The block's rows go through the trunk's head, and a selector chains one
//! path through each row's top `top_k` candidates: a candidate's score is its logit plus an edge from the token before
//! it (two per-token codebooks and a projection of the row), soft-capped AFTER the edge is added
//! (`selector_softcap_mode: after_correction`, as the sglang adapter shipped with the weights). Drafts only: the trunk
//! verifies every one. Tests: `tests/dump_inkling2_dflash2_fixtures.py` writes the reference's outputs.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx_serve").mlx;
const ops = @import("mlx_serve").mlx_ops;
const log = @import("mlx_serve").log;
const kernelSource = @import("../compat/kernel_source.zig").source;
const head_block = @import("../compat/head.zig");
const Linear = @import("../compat/linear.zig").Linear;
const wload = @import("../compat/weights.zig");
const config = @import("../../config.zig");
const bundled = @import("draft.zig");
const kernels = @import("kernels.zig");
const layers_mod = @import("layers.zig");
const hint8_trunk = @import("hint8_trunk.zig");
const load_plan = @import("load_plan.zig");
const registry = @import("../../config.zig").registry;
const turbonax = @import("turbonax");
const device = @import("mlx_serve").mlx_device;
const w8a8 = @import("mlx_serve").blocks.dit.w8a8;
const fused_act = @import("mlx_serve").blocks.mlp.fused_activations;

const Array = ops.Array;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;
const project = head_block.project;

pub const dflash_conv_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_conv_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_conv", .ins = &.{ "X", "DYN", "BASE", "RES" }, .outs = &.{"OUT"}, .source = kernelSource("plugins/inkling2/kernels/dflash_conv.metal") };
pub const dflash_top16_shard_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_top16_shard_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_top16_shard", .ins = &.{ "LOGITS", "CAP" }, .outs = &.{ "PIDS", "PVALS", "PSTAT" }, .source = kernelSource("plugins/inkling2/kernels/dflash_top16_shard.metal"), .header = kernels.mask_header };
/// DFLASH_TOP16_FAST's shard kernel: the default kernel's candidates and logits, four candidates a thread in registers.
pub const dflash_top16_shard_fast_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_top16_shard_fast_kernel"), .origin = .plugin, .rows = &.{.DFLASH_TOP16_FAST}, .name = "msv_inkling2_dflash_top16_shard_fast", .ins = &.{ "LOGITS", "CAP" }, .outs = &.{ "PIDS", "PVALS", "PSTAT" }, .source = kernelSource("plugins/inkling2/kernels/dflash_top16_shard_fast.metal"), .header = kernels.mask_header };
pub const dflash_top16_merge_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_top16_merge_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_top16_merge", .ins = &.{ "PIDS", "PVALS", "PSTAT", "CAP" }, .outs = &.{ "IDS", "VALS", "TAIL_LSE" }, .source = kernelSource("plugins/inkling2/kernels/dflash_top16_merge.metal"), .header = kernels.mask_header };
pub const dflash_edges_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_edges_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_edges", .ins = &.{ "T1", "CANDS", "UNARY", "PROJ", "PRED", "SUCC", "CAP", "TAIL_LSE" }, .outs = &.{"PROBS"}, .source = kernelSource("plugins/inkling2/kernels/dflash_edges.metal"), .header = kernels.mask_header };
pub const dflash_attn_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_attn_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_attn", .ins = &.{ "q", "kb", "vb", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "LANES", "scale" }, .outs = &.{ "PART", "ML" }, .source = kernelSource("plugins/inkling2/kernels/dflash_attn.metal"), .header = kernels.mask_header };
pub const dflash_attn_direct_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_attn_direct_kernel"), .origin = .plugin, .rows = &.{.DFLASH_DIRECT}, .name = "msv_inkling2_dflash_attn_direct", .ins = &.{ "q", "kb", "vb", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "LANES", "scale" }, .outs = &.{"OUT"}, .source = "#define DIRECT 1\n" ++ kernelSource("plugins/inkling2/kernels/dflash_attn.metal"), .header = kernels.mask_header };
pub const dflash_heads_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_heads_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_heads", .ins = &.{ "P", "QN", "KN", "ANG", "PR" }, .outs = &.{ "OQ", "OK", "OV" }, .source = kernelSource("plugins/inkling2/kernels/dflash_heads.metal") };
/// `finishAdd` and the RMS norm after it: the SDK's add-norm template (MLX's `rms_norm`, bit for bit) over the
/// convolution's second stage as `dflash_conv.metal` computes it.
pub const conv_norm_source = std.fmt.comptimePrint(kernelSource("kernels/norms/add_norm.fmt.metal"), .{
    kernelSource("plugins/inkling2/kernels/dflash_conv_norm_delta.metal"),
    "H_NEW[at] = hn;",
    "HN[size_t(r) * D + c] = T(float(W[c]) * float(T(hv[p * 4 + i] * inv)));",
});
pub const dflash_conv_norm_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_conv_norm_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_conv_norm", .ins = &.{ "H", "X", "DYN", "BASE", "W", "eps" }, .outs = &.{ "H_NEW", "HN" }, .source = conv_norm_source };
/// A test build's choice of the draft layers' path (read only under `builtin.is_test`): the fused launches
/// (`served`), the op chain they replace (`chain`), or the bit test's planted control (`planted`: the SiLU x up with
/// the chain's roundings left out).
pub const DraftTestPath = enum { served, chain, planted };
pub var conv_norm_plant: DraftTestPath = .served;
pub const dflash_tree_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_tree_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_dflash_tree", .ins = &.{ "T1", "CANDS", "PROBS", "CALIB", "TEMPS", "SEEDS", "COPY_IDS", "COPY_LEN", "COPY_RATE", "STOPS", "PARAMS" }, .outs = &.{ "TOKENS", "PARENT", "TMETA", "NEXT_Q", "DRAWS", "SCORES" }, .source = kernelSource("plugins/inkling2/kernels/dflash_tree.metal"), .header = kernels.mask_header };
/// DFLASH_TREE_SIMD's tree builder: `dflash_tree.metal` with one SIMD group a lane (top-k <= 32).
pub const dflash_tree_simd_kernel: kernels.Kernel = .{ .slot = kernels.kernelSlot("dflash2.dflash_tree_simd_kernel"), .origin = .plugin, .rows = &.{.DFLASH_TREE_SIMD}, .name = "msv_inkling2_dflash_tree_simd", .ins = &.{ "T1", "CANDS", "PROBS", "CALIB", "TEMPS", "SEEDS", "COPY_IDS", "COPY_LEN", "COPY_RATE", "STOPS", "PARAMS" }, .outs = &.{ "TOKENS", "PARENT", "TMETA", "NEXT_Q", "DRAWS", "SCORES" }, .source = "#define SIMD_TREE 1\n" ++ kernelSource("plugins/inkling2/kernels/dflash_tree.metal"), .header = kernels.mask_header };

/// One sublayer's grouped dynamic convolution: `base` `[2, kernel, hidden]` (prepare, finish) and the projection of
/// the sublayer's normed input to its per-position kernels `[2 * kernel * groups]`.
/// Exclusive drafter projection storage (`linear` `[out, in]`, pre-transposed dense `linear_t` `[in, out]`, or `hint8_rf`).
pub const DraftLinear = union(enum) {
    linear: Linear,
    linear_t: Linear,
    hint8_rf: hint8_trunk.RfWeight,

    pub fn isPresent(self: *const DraftLinear) bool {
        return switch (self.*) {
            .linear, .linear_t => |*l| l.w.ctx != null,
            .hint8_rf => |*rf| rf.isReady(),
        };
    }

    pub fn deinitIfRf(self: *DraftLinear) void {
        switch (self.*) {
            .hint8_rf => |*rf| {
                rf.deinit();
                self.* = .{ .linear = .{} };
            },
            .linear, .linear_t => {},
        }
    }
};

/// A layer's grouped dynamic conv: the static `[2, kernel, hidden]` kernel (attn / mlp) and the `[2 * kernel * groups,
/// hidden]` projection off the sublayer's input.
pub const Conv = struct { base: Array, proj: DraftLinear };

pub const Layer = struct {
    in_norm: Array,
    post_norm: Array,
    q_norm: Array,
    k_norm: Array,
    q: DraftLinear = .{ .linear = .{} },
    k: DraftLinear = .{ .linear = .{} },
    v: DraftLinear = .{ .linear = .{} },
    kv: DraftLinear = .{ .linear = .{} },
    qkv: DraftLinear = .{ .linear = .{} },
    o: DraftLinear = .{ .linear = .{} },
    gate: DraftLinear = .{ .linear = .{} },
    up: DraftLinear = .{ .linear = .{} },
    gate_up: DraftLinear = .{ .linear = .{} },
    down: DraftLinear = .{ .linear = .{} },
    attn: Conv,
    mlp: Conv,
};

/// `hidden` `[B, L, H]` convolved causally along L (each of the B rows its own sequence), `H / group` groups of `group`
/// channels, by the kernel `base` `[taps, H]` plus the dynamic one `dyn` `[B, L, taps, groups]`: per tap the shifted rows
/// (zeros before the first) times the base, then times the dynamic, summed in the reference's order.
pub fn groupedConv(g: *Graph, hidden: Array, dyn: Array, base: Array, group: u32) !Array {
    const sh = ops.shape(hidden);
    const lanes = sh[0];
    const len = sh[1];
    const groups = @divExact(sh[2], @as(c_int, @intCast(group)));
    const gs: c_int = @intCast(group);
    const taps = ops.shape(base)[0];
    const dt = ops.dtype(hidden);
    const blocks = try g.reshape(hidden, &.{ lanes, len, groups, gs });
    var out: Array = .{};
    for (0..@intCast(taps)) |t| {
        const at: c_int = @intCast(t);
        const values = if (t == 0) blocks else try g.concat(&.{ try g.zeros(&.{ lanes, at, groups, gs }, dt), try g.sliceAxis(blocks, 1, 0, len - at) }, 1);
        const kernel = try g.astype(try g.reshape(try g.sliceAxis(base, 0, at, at + 1), &.{ 1, 1, groups, gs }), dt);
        const fixed = try g.mul(kernel, values);
        out = if (t == 0) fixed else try g.add(out, fixed);
        const moving = try g.mul(try g.reshape(try g.sliceAxis(dyn, 2, at, at + 1), &.{ lanes, len, groups, 1 }), values);
        out = try g.add(out, moving);
    }
    return g.reshape(out, &.{ lanes, len, sh[2] });
}

/// The convolution a sublayer's input takes on the way in, and the kernels the way out needs (`finish`).
const Prepared = struct { out: Array, kernel: Array };

const narrowed = bundled.At.narrowed;

/// Converts a `Linear` to `DraftLinear`, pre-transposing dense weights `[out, in]` -> `[in, out]` only when `pretranspose` is set.
fn toDraftLinear(at: bundled.At, lin: Linear, pretranspose: bool) !DraftLinear {
    if (lin.w.ctx == null or lin.s.ctx != null) return .{ .linear = lin };
    if (!pretranspose) return .{ .linear = .{ .w = try at.keep(lin.w) } };
    return .{ .linear_t = .{ .w = try at.keep(try at.g.contiguous(try at.g.transpose(lin.w, &.{ 1, 0 }))) } };
}

/// Like `narrowed`, returning `.linear_t` (pre-transposed `[in, out]`) only when `pretranspose` is set and weight remains dense.
fn narrowedDraft(at: bundled.At, base: []const u8, bits: u32, pretranspose: bool) !DraftLinear {
    const lin = try narrowed(at, base, bits);
    if (!pretranspose or lin.s.ctx != null) return .{ .linear = lin };
    return .{ .linear_t = .{ .w = try at.keep(try at.g.contiguous(try at.g.transpose(lin.w, &.{ 1, 0 }))) } };
}

/// Stack multiple quantized or dense linears of matching quantization params along axis 0 into one matmul.
fn joinLinears(at: bundled.At, parts: []const *const Linear) !Linear {
    const first = parts[0];
    var ws: [3]Array = undefined;
    var ss: [3]Array = undefined;
    var bs: [3]Array = undefined;
    const quantized_w = first.s.ctx != null;
    for (parts, 0..) |p, i| {
        if ((p.s.ctx != null) != quantized_w or p.bits != first.bits or p.group_size != first.group_size) return .{};
        ws[i] = p.w;
        ss[i] = p.s;
        bs[i] = p.b;
    }
    var out: Linear = .{
        .w = try at.keep(try at.g.concat(ws[0..parts.len], 0)),
        .bits = first.bits,
        .group_size = first.group_size,
    };
    if (quantized_w) {
        out.s = try at.keep(try at.g.concat(ss[0..parts.len], 0));
        if (first.b.ctx != null) out.b = try at.keep(try at.g.concat(bs[0..parts.len], 0));
    }
    return out;
}

/// The drafter top-k's shards (DFLASH_SHARDS, a fixed row): 16 or 32 (`dflash_top16_merge.metal` requires
/// `SHARDS <= 32`).
fn topkShards() c_int {
    return registry.fixed(.DFLASH_SHARDS);
}

// DFLASH_SLIM (with DFLASH=cached and LM_HEAD=cached) shares `ctx[0]`'s rotation or quantization across matching
// `.hint8_rf` layers, and `rows`' between `lm_head` and `d.sel` (`headAndSelSharedAct`, `blockRowsBatch`).
// DFLASH_DIRECT normalizes a single-split draft attention directly, skipping `PART`/`ML` and `relcomb` (`plan`).
// TREE_OPT (a fixed row) is the draft tree's bitmask (the registry refuses bits past 15):
//   bit 0 (1): `RAW_Q`       - greedy `est_prob` and `SCORES` use raw top-K `PROBS` instead of mass-normalized `r_next`
//   bit 1 (2): `WIDE_CH`     - greedy `ch_lim = min(max_ch, K)` instead of `min(max_ch, 4)`
//   bit 2 (4): `NO_CAP_LEFT` - greedy skips sibling `left`/`bound` clipping when `!has_copy`
//   bit 3 (8): `SUBPROB`     - greedy uses raw `PROBS` with calibrated sub-probability weighting over top-K + tail

/// The drafter's forward record: a step of `rows` rows over `lanes` slots, on which its levers open (DFLASH_DIRECT,
/// DFLASH_SLIM) and its component records. A draft replaces the round's record while it runs: it is no verify.
fn draftFwd(rows: c_int, lanes: usize, sampled: bool) registry.Fwd {
    return .{ .phase = .step, .rows = if (rows < 0) 0 else @intCast(rows), .n_slots = @intCast(lanes), .sampled = sampled };
}

const RfPath = enum { none, gemv_rot, small_q, wide_q };

const SharedRfAct = union(enum) {
    none,
    gemv_rot: Array,
    small_q: turbonax.QuantI8,
    wide_q: w8a8.Act,

    fn deinit(self: *SharedRfAct) void {
        switch (self.*) {
            .none => {},
            .gemv_rot => |xr| _ = mlx.mlx_array_free(xr),
            .small_q => |*sqa| sqa.deinit(),
            .wide_q => |*act| act.deinit(),
        }
        self.* = .none;
    }
};

/// The int8 path `rw` takes over `m` rows of width `k` by `r`'s routing, where its shapes allow it; `.none` where no
/// shared activation serves (each projection then quantizes its own).
fn rfPathFor(rw: *const hint8_trunk.RfWeight, r: load_plan.Route, m: c_int, k: c_int, dt: ops.Dtype) RfPath {
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return .none;
    if (!rw.isReady() or rw.k != k or m < 1) return .none;
    if (k < 256 or @rem(k, 256) != 0) return .none;
    if (r.narrow(m) and @rem(rw.w_n, 64) == 0 and k <= turbonax.max_k and turbonax.nax()) {
        return .small_q;
    }
    if (m <= 16) {
        if (k <= turbonax.max_k) {
            if (turbonax.hint8Format(@intCast(k))) |fmt| {
                if (fmt.h == 64 or fmt.h == 128 or fmt.h == 256) return .gemv_rot;
            }
        }
        return .none;
    }
    return .wide_q;
}

fn makeSharedRfAct(g: *Graph, path: RfPath, x: Array, m: c_int, k: c_int) !SharedRfAct {
    if (path == .none) return .none;
    var x2 = try g.reshape(x, &.{ m, k });
    switch (path) {
        .none => return .none,
        .gemv_rot => {
            if (ops.dtype(x2) == .float16) x2 = try g.astype(x2, .bfloat16);
            x2 = try g.contiguous(x2);
            if (turbonax.hint8_gemv.refusalRotate(x2) != null) return .none;
            return .{ .gemv_rot = try turbonax.rotateHint8XWithDtype(x2, .bfloat16, g.s) };
        },
        .small_q => {
            x2 = try g.contiguous(x2);
            if (ops.dtype(x2) == .float16) x2 = try g.contiguous(try g.astype(x2, .bfloat16));
            if (turbonax.refusalQuantActSmallM(x2) != null) return .none;
            return .{ .small_q = try turbonax.quantizeActSmallM(x2, false, g.s) };
        },
        .wide_q => {
            const x2_dt = ops.dtype(x2);
            const x2_in = if (x2_dt == .bfloat16 or x2_dt == .float16) x2 else try g.astype(x2, .bfloat16);
            return .{ .wide_q = try w8a8.quantize(x2_in, g.s) };
        },
    }
}

fn consumeSharedRfAct(
    g: *Graph,
    r: load_plan.Route,
    rw: *const hint8_trunk.RfWeight,
    x: Array,
    m: c_int,
    lead: []const c_int,
    shared: SharedRfAct,
) !Array {
    const dt = ops.dtype(x);
    switch (shared) {
        .none => return projectRf(g, r, rw, x),
        .gemv_rot => |x_rot| {
            if (try hint8_trunk.gemvRfPreRotatedArrays(g, r, x_rot, rw.wq, rw.ws, rw.w_n, rw.n, dt, lead)) |y| return y;
            return projectRf(g, r, rw, x);
        },
        .small_q => |sqa| {
            if (registry.take(.DFLASH_BATCH)) |lv| {
                if (try batchSmallQ(g, r, sqa, rw, m, dt, lead)) |y| {
                    lv.served();
                    return y;
                }
                lv.refused("TurboNAX refuses the batched draft's GEMM configs: the narrow GEMM serves");
            }
            if (try hint8_trunk.narrowRfWithAct(g, r, sqa, rw.wq, rw.ws, rw.w_n, rw.n, dt, lead)) |y| return y;
            if (m > 8) return hint8_trunk.applyRfWeight(g, r, .{ .xq = sqa.q, .xs = sqa.s }, rw, dt, lead);
            return projectRf(g, r, rw, x);
        },
        .wide_q => |act| {
            if (registry.take(.DFLASH_BATCH)) |lv| {
                if (try batchWideQ(g, r, act, rw, m, dt, lead)) |y| {
                    lv.served();
                    return y;
                }
                lv.refused("no batched GEMM config takes these shapes: the int8 GEMM's table serves");
            }
            return hint8_trunk.applyRfWeight(g, r, act, rw, dt, lead);
        },
    }
}

/// The lanes of the running draft (its record's slots; 1 outside one).
fn draftLanes() usize {
    const f = registry.current() orelse return 1;
    return f.n_slots;
}

/// The drafter's int8 RF routing for the running draft: a batched draft's threshold where the plan sets one
/// (`load_plan.dflashRf`).
fn dflashRf() load_plan.Route {
    return load_plan.dflashRf(draftLanes());
}

/// DFLASH_BATCH's TurboNAX int8 GEMM config for a batched draft's `m` rows over a weight of `w_n` rows and width `k`:
/// a tile by rows for a head-wide weight (past 32768 rows), and split-K for a narrow weight over a wide K; null where
/// the table's pick serves.
fn batchGemmConfig(m: c_int, w_n: c_int, k: c_int) ?turbonax.Config {
    if (m > 16 and w_n > 32768) {
        if (m <= 32) return .{ .mode = 0, .bm = 32, .bn = 128, .nsg = 4, .swz = 0, .split = 1 };
        if (m <= 128) return .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .swz = 0, .split = 1 };
    }
    if (m > 16 and m <= 128 and w_n <= 2304 and k >= 4096) {
        return .{ .mode = 0, .bm = if (m <= 32) 32 else 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .split = 4 };
    }
    return null;
}

/// DFLASH_BATCH over the small-M quantizer's codes of a batched draft's `m` rows: the batched GEMM config, else the
/// narrow GEMM's tile for the weight's width (BN 32 or 128 at 2 SIMD groups); null where TurboNAX refuses each (the
/// route's narrow GEMM then serves).
fn batchSmallQ(g: *Graph, r: load_plan.Route, sqa: turbonax.QuantI8, rw: *const hint8_trunk.RfWeight, m: c_int, dt: ops.Dtype, lead: []const c_int) !?Array {
    if (!turbonax.nax()) return null;
    if (batchGemmConfig(m, rw.w_n, rw.k)) |cfg| {
        if (turbonax.refusal(.int8, cfg, sqa.q, rw.wq, sqa.s, rw.ws, dt) == null) {
            const y = try g.adopt(try turbonax.gemmWith(.int8, cfg, sqa.q, rw.wq, sqa.s, rw.ws, dt, g.s));
            r.served();
            return try hint8_trunk.reshapeOutLead(g, y, rw.w_n, rw.n, lead);
        }
    }
    if (m > 16) {
        if (rw.w_n <= 2304) {
            if (@rem(rw.w_n, 32) == 0) if (try batchNarrow(g, r, sqa, rw, dt, lead, 32)) |y| return y;
        } else if (rw.w_n <= 32768) {
            if (try batchNarrow(g, r, sqa, rw, dt, lead, 128)) |y| return y;
        }
    }
    if (@rem(rw.w_n, 128) == 0) if (try batchNarrow(g, r, sqa, rw, dt, lead, 128)) |y| return y;
    return null;
}

/// The narrow GEMM at BN `bn` and 2 SIMD groups; null where TurboNAX refuses it.
fn batchNarrow(g: *Graph, r: load_plan.Route, sqa: turbonax.QuantI8, rw: *const hint8_trunk.RfWeight, dt: ops.Dtype, lead: []const c_int, bn: c_int) !?Array {
    if (turbonax.refusalGemmI8NarrowWithOpts(sqa.q, sqa.s, rw.wq, rw.ws, dt, bn, 2) != null) return null;
    const y = try g.adopt(try turbonax.gemmI8NarrowWithOpts(sqa.q, sqa.s, rw.wq, rw.ws, dt, bn, 2, g.s));
    r.served();
    return try hint8_trunk.reshapeOutLead(g, y, rw.w_n, rw.n, lead);
}

/// DFLASH_BATCH over the W8A8 quantizer's codes: the batched GEMM config; null where none takes the shapes.
fn batchWideQ(g: *Graph, r: load_plan.Route, act: w8a8.Act, rw: *const hint8_trunk.RfWeight, m: c_int, dt: ops.Dtype, lead: []const c_int) !?Array {
    if (!turbonax.nax()) return null;
    const cfg = batchGemmConfig(m, rw.w_n, rw.k) orelse return null;
    if (turbonax.refusal(.int8, cfg, act.xq, rw.wq, act.xs, rw.ws, dt) != null) return null;
    const y = try g.adopt(try turbonax.gemmWith(.int8, cfg, act.xq, rw.wq, act.xs, rw.ws, dt, g.s));
    r.served();
    return try hint8_trunk.reshapeOutLead(g, y, rw.w_n, rw.n, lead);
}

/// An int8 RF projection of the drafter or its head by route `r`: DFLASH_BATCH's GEMM configs where a batched draft
/// takes it and the route sends the rows to a narrow or int8 GEMM, else the route's own path.
fn projectRf(g: *Graph, r: load_plan.Route, rw: *const hint8_trunk.RfWeight, x: Array) !Array {
    const sh = ops.shape(x);
    const k = if (sh.len > 0) sh[sh.len - 1] else 0;
    const m: c_int = if (k > 0) @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k))) else 0;
    if (m > 0 and r.path(m) != .gemv) if (registry.take(.DFLASH_BATCH)) |lv| {
        if (try batchProject(g, r, rw, x, m, k)) |y| {
            lv.served();
            return y;
        }
        lv.refused("the rows' dtype or the weight's shape is not the batched GEMMs', or TurboNAX refuses them");
    };
    return hint8_trunk.projectRfWeight(g, r, rw, x);
}

fn batchProject(g: *Graph, r: load_plan.Route, rw: *const hint8_trunk.RfWeight, x: Array, m: c_int, k: c_int) !?Array {
    const dt = ops.dtype(x);
    if (!turbonax.nax() or !mlx.streamIsGpu(g.s) or !rw.isReady() or rw.k != k) return null;
    if ((dt != .bfloat16 and dt != .float16 and dt != .float32) or k < 256 or @rem(k, 256) != 0 or @rem(rw.w_n, 64) != 0 or k > turbonax.max_k) return null;
    const sh = ops.shape(x);
    const lead = sh[0 .. sh.len - 1];
    var x2 = try g.reshape(x, &.{ m, k });
    switch (r.path(m)) {
        .gemv => return null,
        .narrow => {
            x2 = try g.contiguous(x2);
            if (ops.dtype(x2) == .float16) x2 = try g.contiguous(try g.astype(x2, .bfloat16));
            if (turbonax.refusalQuantActSmallM(x2) != null) return null;
            var sqa = try turbonax.quantizeActSmallM(x2, false, g.s);
            defer sqa.deinit();
            return batchSmallQ(g, r, sqa, rw, m, dt, lead);
        },
        .gemm => {
            if (batchGemmConfig(m, rw.w_n, k) == null) return null;
            const x2_in = if (dt == .bfloat16 or dt == .float16) x2 else try g.astype(x2, .bfloat16);
            var act = try w8a8.quantize(x2_in, g.s);
            defer act.deinit();
            return try batchWideQ(g, r, act, rw, m, dt, lead);
        },
    }
}

pub const Drafter = struct {
    cfg: config.Dflash2,
    hidden: u32,
    s: mlx.mlx_stream,
    owned: std.ArrayList(Array) = .empty,
    layers: []Layer = &.{},
    /// The trunk's taps side by side to one context row: `fc` `[hidden, taps * hidden]`, then its norm.
    fc: DraftLinear = .{ .linear = .{} },
    hidden_norm: Array = .{},
    norm: Array = .{},
    /// The selector: each token's two codebook rows `[vocab, rank]` (bf16 gather tables, never quantized) and the
    /// projection of a block row to `rank`.
    pred: Array = .{},
    succ: Array = .{},
    sel: DraftLinear = .{ .linear = .{} },
    /// The mask token's normed embedding `[1, 1, hidden]`, set by the plugin (`setMask`).
    mask: Array = .{},
    /// An 8-bit copy of a dense trunk head, which the block rows are read through (`draft.headCopy`); null = the trunk's.
    head: ?Linear = null,
    /// Ones `[max_lanes * block * heads * head_dim]` f32, the unit gate `attendKernel` joins its splits under.
    unit: Array = .{},
    /// Pre-evaluated `[1, 1, 1, head_dim]` f32 `[1..1 | 0..0]` probe broadcast by `ropeAngles` without CPU allocs.
    rope_probe: Array = .{},
    /// Pre-evaluated 1-element / scalar f32 constant buffers reused across draft rounds to avoid per-layer/per-round host allocs.
    eps_arr: Array = .{},
    eps_scalar: Array = .{},
    scale_arr: Array = .{},
    cap_arr: Array = .{},
    /// Pre-evaluated zero-copy / empty-stops / greedy-tree constant buffers reused in `finishTreeFromPrep`.
    zero_copy_ids_1: Array = .{},
    zero_copy_len_1: Array = .{},
    zero_copy_rate_1: Array = .{},
    zero_copy_ids: Array = .{},
    zero_i32_lanes: Array = .{},
    zero_f32_lanes: Array = .{},
    zero_seeds_1: Array = .{},
    zero_seeds: Array = .{},
    neg1_stops: Array = .{},
    params_0_4: Array = .{},
    params_0_8: Array = .{},
    /// The int8 mode this drafter's load built its copies under (the plan's), for its release; the projections route
    /// by the plan's handle (`load_plan.dflashRoute`).
    h8_mode: config.Hint8Mode = .off,

    /// `dl` over `x`: an int8 RF copy by the drafter's routing (DFLASH_NARROW_MIN_M), a dense one on the plan's int8
    /// path where it serves one (`projectLinearWith` records a fallback), else as loaded.
    pub fn projectH8(d: *const Drafter, g: *Graph, dl: *const DraftLinear, x: Array) !Array {
        _ = d;
        return switch (dl.*) {
            .hint8_rf => |*rw| projectRf(g, dflashRf(), rw, x),
            .linear => |*l| (if (load_plan.dflashRoute()) |r| try hint8_trunk.projectLinearWith(g, r, l, x, false) else null) orelse project(g, l, x),
            .linear_t => |*l| (if (load_plan.dflashRoute()) |r| try hint8_trunk.projectLinearWith(g, r, l, x, true) else null) orelse l.forward(g, x),
        };
    }

    fn rfSingle(l: *const Linear, s: mlx.mlx_stream) !DraftLinear {
        const rf = (try hint8_trunk.quantizeLinearRfPadded(l, s)) orelse return error.Inkling2DraftGeometry;
        return .{ .hint8_rf = rf };
    }

    fn rfJoined(parts: []const *const Linear, s: mlx.mlx_stream) !DraftLinear {
        const rf = (try hint8_trunk.joinRfPadded(parts, s)) orelse return error.Inkling2DraftGeometry;
        return .{ .hint8_rf = rf };
    }

    fn releaseTmp(tmp: *std.ArrayList(Array)) void {
        for (tmp.items) |a| _ = mlx.mlx_array_free(a);
        tmp.clearRetainingCapacity();
    }

    /// The draft in `dir` (`config.json` parsed as `cfg`, `model.safetensors`), holding projections as native single-copy
    /// HINT8 (`use_h8_rf`) or affine `bits` copies (`0 = bf16`). When `head` is `.hint8_rf`, zero duplicate head copy is made.
    pub fn load(dir: []const u8, cfg: config.Dflash2, hidden: u32, head: ?*const layers_mod.HeadWeight, s: mlx.mlx_stream, bits: u32, use_h8_rf: bool) !*Drafter {
        var path: [std.fs.max_path_bytes]u8 = undefined;
        var w = try wload.loadWeightsSingleFile(gpa, try std.fmt.bufPrint(&path, "{s}/model.safetensors", .{dir}));
        defer w.deinit();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .cfg = cfg, .hidden = hidden, .s = s };
        errdefer d.release();
        if (cfg.head_dim != 128) log.info("[inkling2] dflash2: the fused draft layers take head dim 128; this drafter's {d} keeps the op chain\n", .{cfg.head_dim});
        var g = Graph.init(gpa, s);
        defer g.deinit();
        var at: bundled.At = .{ .owned = &d.owned, .src = w.source(), .g = &g };
        const rf_ok = use_h8_rf and hidden >= 256 and hidden % 256 == 0 and cfg.heads * cfg.head_dim >= 256 and (cfg.heads * cfg.head_dim) % 256 == 0 and cfg.intermediate >= 256 and cfg.intermediate % 256 == 0;
        var tmp_owned: std.ArrayList(Array) = .empty;
        defer {
            releaseTmp(&tmp_owned);
            tmp_owned.deinit(gpa);
        }
        var raw_at: bundled.At = .{ .owned = &tmp_owned, .src = w.source(), .g = &g };

        d.layers = try gpa.alloc(Layer, cfg.layers);
        const empty_dl: DraftLinear = .{ .linear = .{} };
        for (d.layers) |*L| L.* = .{
            .in_norm = .{},
            .post_norm = .{},
            .q_norm = .{},
            .k_norm = .{},
            .attn = .{ .base = .{}, .proj = empty_dl },
            .mlp = .{ .base = .{}, .proj = empty_dl },
        };
        for (d.layers, 0..) |*L, i| {
            at.layer = @intCast(i);
            raw_at.layer = @intCast(i);
            if (rf_ok) {
                defer releaseTmp(&tmp_owned);
                const rq = try narrowed(raw_at, "self_attn.q_proj", 0);
                const rk = try narrowed(raw_at, "self_attn.k_proj", 0);
                const rv = try narrowed(raw_at, "self_attn.v_proj", 0);
                const ro = try narrowed(raw_at, "self_attn.o_proj", 0);
                const rgate = try narrowed(raw_at, "mlp.gate_proj", 0);
                const rup = try narrowed(raw_at, "mlp.up_proj", 0);
                const rdn = try narrowed(raw_at, "mlp.down_proj", 0);
                const rat = try raw_at.linear("attention_conv.kernel_projection");
                const rmlp = try raw_at.linear("mlp_conv.kernel_projection");
                L.in_norm = try at.need("input_layernorm.weight");
                L.post_norm = try at.need("post_attention_layernorm.weight");
                L.q_norm = try at.need("self_attn.q_norm.weight");
                L.k_norm = try at.need("self_attn.k_norm.weight");
                L.kv = try rfJoined(&.{ &rk, &rv }, s);
                L.qkv = try rfJoined(&.{ &rq, &rk, &rv }, s);
                L.o = try rfSingle(&ro, s);
                L.gate_up = try rfJoined(&.{ &rgate, &rup }, s);
                L.down = try rfSingle(&rdn, s);
                L.attn.base = try at.need("attention_conv.base_kernel");
                L.attn.proj = try rfSingle(&rat, s);
                L.mlp.base = try at.need("mlp_conv.base_kernel");
                L.mlp.proj = try rfSingle(&rmlp, s);
            } else {
                defer releaseTmp(&tmp_owned);
                const q = try narrowed(raw_at, "self_attn.q_proj", bits);
                const k = try narrowed(raw_at, "self_attn.k_proj", bits);
                const v = try narrowed(raw_at, "self_attn.v_proj", bits);
                const gate = try narrowed(raw_at, "mlp.gate_proj", bits);
                const up = try narrowed(raw_at, "mlp.up_proj", bits);
                const is_quant = k.s.ctx != null;
                const kv_dl = if (is_quant or !use_h8_rf)
                    DraftLinear{ .linear = try joinLinears(at, &.{ &k, &v }) }
                else
                    try toDraftLinear(at, try joinLinears(raw_at, &.{ &k, &v }), true);
                const qkv_dl = if (is_quant or !use_h8_rf)
                    DraftLinear{ .linear = try joinLinears(at, &.{ &q, &k, &v }) }
                else
                    try toDraftLinear(at, try joinLinears(raw_at, &.{ &q, &k, &v }), true);
                const gu_dl = if (is_quant or !use_h8_rf)
                    DraftLinear{ .linear = try joinLinears(at, &.{ &gate, &up }) }
                else
                    try toDraftLinear(at, try joinLinears(raw_at, &.{ &gate, &up }), true);
                L.* = .{
                    .in_norm = try at.need("input_layernorm.weight"),
                    .post_norm = try at.need("post_attention_layernorm.weight"),
                    .q_norm = try at.need("self_attn.q_norm.weight"),
                    .k_norm = try at.need("self_attn.k_norm.weight"),
                    .kv = kv_dl,
                    .qkv = qkv_dl,
                    .o = try narrowedDraft(at, "self_attn.o_proj", bits, use_h8_rf),
                    .gate_up = gu_dl,
                    .down = try narrowedDraft(at, "mlp.down_proj", bits, use_h8_rf),
                    .attn = .{ .base = try at.need("attention_conv.base_kernel"), .proj = try narrowedDraft(at, "attention_conv.kernel_projection", 0, use_h8_rf) },
                    .mlp = .{ .base = try at.need("mlp_conv.base_kernel"), .proj = try narrowedDraft(at, "mlp_conv.kernel_projection", 0, use_h8_rf) },
                };
            }
            const want = [3]c_int{ 2, @intCast(cfg.conv_kernel), @intCast(hidden) };
            for ([_]*const Conv{ &L.attn, &L.mlp }) |c| if (!std.mem.eql(c_int, ops.shape(c.base), &want)) return error.Inkling2DraftGeometry;
        }
        at.layer = null;
        raw_at.layer = null;
        if (rf_ok) {
            defer releaseTmp(&tmp_owned);
            const rfc = try narrowed(raw_at, "fc", 0);
            const rsel = try raw_at.linear("candidate_selector.hidden_projection");
            d.fc = try rfSingle(&rfc, s);
            d.sel = try rfSingle(&rsel, s);
        } else {
            d.fc = try narrowedDraft(at, "fc", bits, use_h8_rf);
            d.sel = try narrowedDraft(at, "candidate_selector.hidden_projection", 0, use_h8_rf);
        }
        d.hidden_norm = try at.need("hidden_norm.weight");
        d.norm = try at.need("norm.weight");
        d.pred = try at.need("candidate_selector.predecessor_codebook");
        d.succ = try at.need("candidate_selector.successor_codebook");
        const fc_ok = switch (d.fc) {
            .hint8_rf => |rf| rf.n == @as(c_int, @intCast(hidden)) and rf.k == @as(c_int, @intCast(cfg.tap_count * hidden)),
            .linear => |fl| blk: {
                const fsh = ops.shape(fl.w);
                const fc_in: c_int = if (fl.s.ctx != null) @divExact(fsh[1] * 32, @as(c_int, @intCast(bits))) else fsh[1];
                break :blk fsh.len == 2 and fsh[0] == @as(c_int, @intCast(hidden)) and fc_in == @as(c_int, @intCast(cfg.tap_count * hidden));
            },
            .linear_t => |fl| blk: {
                const fsh = ops.shape(fl.w);
                break :blk fsh.len == 2 and fsh[1] == @as(c_int, @intCast(hidden)) and fsh[0] == @as(c_int, @intCast(cfg.tap_count * hidden));
            },
        };
        if (!fc_ok) return error.Inkling2DraftGeometry;
        if (ops.shape(d.pred)[1] != @as(c_int, @intCast(cfg.rank)) or ops.shape(d.succ)[1] != @as(c_int, @intCast(cfg.rank))) return error.Inkling2DraftGeometry;
        if (head) |h| switch (h.*) {
            .hint8_rf => {},
            .linear => |*hl| d.head = try at.draftHead(hl),
        };
        d.unit = try at.keep(try g.ones(&.{@intCast(max_lanes * cfg.block * cfg.heads * cfg.head_dim)}, .float32));
        const half_hd: usize = cfg.head_dim / 2;
        const pbuf = try gpa.alloc(f32, cfg.head_dim);
        defer gpa.free(pbuf);
        for (pbuf, 0..) |*px, idx| px.* = if (idx < half_hd) 1.0 else 0.0;
        d.rope_probe = try at.keep(try g.fromSlice(f32, pbuf, &.{ 1, 1, 1, @intCast(cfg.head_dim) }));
        d.eps_arr = try at.keep(try g.fromSlice(f32, &.{cfg.eps}, &.{1}));
        d.eps_scalar = try at.keep(try g.scalar(cfg.eps, .float32));
        d.scale_arr = try at.keep(try g.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))), .float32));
        d.cap_arr = try at.keep(try g.fromSlice(f32, &.{ cfg.softcap, 1.0 }, &.{2}));
        d.zero_copy_ids = try at.keep(try g.zeros(&.{ max_lanes, max_copy }, .int32));
        d.zero_copy_ids_1 = try at.keep(try g.sliceAxis(d.zero_copy_ids, 0, 0, 1));
        d.zero_i32_lanes = try at.keep(try g.zeros(&.{max_lanes}, .int32));
        d.zero_copy_len_1 = try at.keep(try g.sliceAxis(d.zero_i32_lanes, 0, 0, 1));
        d.zero_f32_lanes = try at.keep(try g.zeros(&.{max_lanes}, .float32));
        d.zero_copy_rate_1 = try at.keep(try g.sliceAxis(d.zero_f32_lanes, 0, 0, 1));
        d.zero_seeds = try at.keep(try g.zeros(&.{ max_lanes, 2 }, .uint32));
        d.zero_seeds_1 = try at.keep(try g.sliceAxis(d.zero_seeds, 0, 0, 1));
        const neg1_stops: [16]i32 = @splat(-1);
        d.neg1_stops = try at.keep(try g.fromSlice(i32, &neg1_stops, &.{16}));
        d.params_0_4 = try at.keep(try g.fromSlice(i32, &.{ 0, 4, 0 }, &.{3}));
        d.params_0_8 = try at.keep(try g.fromSlice(i32, &.{ 0, 8, 0 }, &.{3}));
        return d;
    }

    /// The head `rows` block rows are read through: the draft's 8-bit copy, or past `dense_head_rows` on the tensor
    /// unit the trunk's dense one, where a pass costs its bytes however many rows ride it and the copy costs by the row.
    fn headFor(d: *const Drafter, trunk: *const Linear, rows: c_int) *const Linear {
        const own = if (d.head) |*h| h else return trunk;
        return if (rows > dense_head_rows and device.naxAvailable()) trunk else own;
    }

    /// `rows` `[B, r, hidden]` through `head`, `[B, r, out]`: on the tensor unit a quantized head reads at most
    /// `head_rows` rows a call, MLX's few-row kernel (past it the tiled one, at the head's width, cost several times one
    /// call). Other GPUs keep one call: their few-row kernels' reach is unmeasured.
    fn headLogits(g: *Graph, head: *const Linear, rows: Array) !Array {
        const sh = ops.shape(rows);
        const total = sh[0] * sh[1];
        if (head.s.ctx == null or total <= head_rows or !device.naxAvailable()) return project(g, head, rows);
        const flat = try g.reshape(rows, &.{ 1, total, sh[2] });
        var parts: [max_lanes * abi_max_round]Array = undefined;
        var n: usize = 0;
        var at: c_int = 0;
        while (at < total) : (at += head_rows) {
            parts[n] = try project(g, head, try g.sliceAxis(flat, 1, at, @min(total, at + head_rows)));
            n += 1;
        }
        return g.reshape(try g.concat(parts[0..n], 1), &.{ sh[0], sh[1], -1 });
    }

    fn headLogitsFor(d: *const Drafter, g: *Graph, trunk_head: *const layers_mod.HeadWeight, rows: Array) !Array {
        return d.headLogitsWithShared(g, trunk_head, rows, .none);
    }

    fn headLogitsWithShared(d: *const Drafter, g: *Graph, trunk_head: *const layers_mod.HeadWeight, rows: Array, shared: SharedRfAct) !Array {
        switch (trunk_head.*) {
            .hint8_rf => |*rf| {
                if (shared != .none) {
                    const sh = ops.shape(rows);
                    return consumeSharedRfAct(g, load_plan.heldRf(.lm_head), rf, rows, sh[0] * sh[1], sh[0..2], shared);
                }
                return projectRf(g, load_plan.heldRf(.lm_head), rf, rows);
            },
            .linear => |*lin| {
                const sh = ops.shape(rows);
                const head = d.headFor(lin, sh[0] * sh[1]);
                if (load_plan.headRoute()) |r| {
                    if (try hint8_trunk.projectLinear(g, r, head, rows)) |y| return y;
                }
                return headLogits(g, head, rows);
            },
        }
    }

    /// DFLASH_SLIM's one activation of the block rows for the head and the selector, where both take the same int8 path;
    /// `.none` otherwise (each quantizes its own; a refusal is recorded on the handle).
    fn headAndSelSharedAct(d: *const Drafter, g: *Graph, head: *const layers_mod.HeadWeight, rows: Array) !SharedRfAct {
        const lv = registry.take(.DFLASH_SLIM) orelse return .none;
        if (!mlx.streamIsGpu(g.s)) {
            lv.refused("the draft runs off a GPU stream");
            return .none;
        }
        if (head.* != .hint8_rf or d.sel != .hint8_rf) {
            lv.refused("the head or the selector is not an int8 RF copy");
            return .none;
        }
        const sh = ops.shape(rows);
        if (sh.len != 3) {
            lv.refused("the block rows are not [lanes, rows, hidden]");
            return .none;
        }
        const m = sh[0] * sh[1];
        const k = sh[2];
        const dt = ops.dtype(rows);
        const p_head = rfPathFor(&head.hint8_rf, load_plan.heldRf(.lm_head), m, k, dt);
        const p_sel = rfPathFor(&d.sel.hint8_rf, dflashRf(), m, k, dt);
        if (p_head == .none or p_head != p_sel) {
            lv.refused("the head and the selector take different int8 paths at these rows");
            return .none;
        }
        const act = try makeSharedRfAct(g, p_head, rows, m, k);
        if (act == .none) lv.refused("TurboNAX refuses the shared activation") else lv.served();
        return act;
    }

    fn release(d: *Drafter) void {
        for (d.layers) |*L| {
            for ([_]*DraftLinear{ &L.q, &L.k, &L.v, &L.kv, &L.qkv, &L.o, &L.gate, &L.up, &L.gate_up, &L.down, &L.attn.proj, &L.mlp.proj }) |dl| {
                dl.deinitIfRf();
            }
        }
        d.fc.deinitIfRf();
        d.sel.deinitIfRf();
        for (d.owned.items) |a| _ = mlx.mlx_array_free(a);
        d.owned.deinit(gpa);
        gpa.free(d.layers);
    }

    pub fn deinit(d: *Drafter) void {
        if (d.h8_mode == .cached) @import("hint8_trunk.zig").freeLinearCache();
        d.release();
        gpa.destroy(d);
    }

    /// The mask token's normed embedding `[1, 1, hidden]`, kept by the drafter.
    pub fn setMask(d: *Drafter, g: *Graph, row: Array) !void {
        const x = try g.astype(row, ops.dtype(d.norm));
        try ops.eval(x);
        const em = g.escape(x);
        errdefer _ = mlx.mlx_array_free(em);
        try d.owned.append(gpa, em);
        d.mask = em;
    }

    /// Where a block's rotary starts: nowhere, at one position, or at each batch row's (`[B]` int32).
    pub const Rope = union(enum) { none, at: c_int, each: Array };

    /// `x` `[B, n, count * head_dim]` as heads `[B, count, n, head_dim]`, normed per head (null = not) and rotated.
    pub fn heads(d: *const Drafter, g: *Graph, x: Array, count: u32, norm_weight: ?Array, rope: Rope) !Array {
        const lanes = ops.shape(x)[0];
        const n = ops.shape(x)[1];
        const hd: c_int = @intCast(d.cfg.head_dim);
        var h = try g.reshape(x, &.{ lanes, n, @intCast(count), hd });
        if (norm_weight) |w| h = try g.rmsNorm(h, w, d.cfg.eps);
        h = try g.transpose(h, &.{ 0, 2, 1, 3 });
        return switch (rope) {
            .none => h,
            .at => |p| g.rope(h, hd, d.cfg.theta, p),
            .each => |p| g.ropeEach(h, hd, d.cfg.theta, p),
        };
    }

    /// The context rows' keys `k` `[1, rows, kv_heads * hd]`, normed by `norm_weight` and rotated each at its position
    /// `pos` `[rows]`, then their values `v`, as heads `[1, 2 kv_heads, rows, hd]`: the op chain `headsOf` replaces.
    pub fn contextHeads(d: *const Drafter, g: *Graph, k: Array, v: Array, norm_weight: Array, pos: Array) !Array {
        const rows = ops.shape(k)[1];
        const kvh: c_int = @intCast(d.cfg.kv_heads);
        const hd: c_int = @intCast(d.cfg.head_dim);
        const k_rows = try g.ropeEach(try g.rmsNorm(try g.reshape(k, &.{ rows, kvh, 1, hd }), norm_weight, d.cfg.eps), hd, d.cfg.theta, pos);
        // A row-per-batch `[rows, heads, 1, hd]` as heads `[1, heads, rows, hd]`.
        return g.transpose(try g.concat(&.{ k_rows, try g.reshape(v, &.{ rows, kvh, 1, hd }) }, 1), &.{ 2, 1, 0, 3 });
    }

    pub fn prepare(d: *const Drafter, g: *Graph, c: *const Conv, x: Array) !Prepared {
        const dyn_raw = try d.projectH8(g, &c.proj, x);
        const lanes = ops.shape(x)[0];
        const len = ops.shape(x)[1];
        const dt = ops.dtype(x);
        const ks: c_int = @intCast(d.cfg.conv_kernel);
        const groups: c_int = @intCast(d.hidden / d.cfg.conv_group);
        const dyn_t = if (ops.dtype(dyn_raw) == dt) dyn_raw else try g.astype(dyn_raw, dt);
        const dyn = try g.reshape(dyn_t, &.{ lanes, len, 2, ks, groups });
        if (mlx.streamIsGpu(g.s) and kernels.enabled() and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
            const total = lanes * len * @as(c_int, @intCast(d.hidden));
            const grid = @divTrunc(total + 63, 64) * 64;
            const out = (try kernels.launch(g, &dflash_conv_kernel, &.{ x, dyn, c.base, x }, 1, .{.{ .shape = &.{ lanes, len, @intCast(d.hidden) }, .dtype = dt }}, grid, 64, &.{
                .{ "T", .{ .dtype = dt } },
                .{ "BT", .{ .dtype = ops.dtype(c.base) } },
                .{ "H", .{ .int = @intCast(d.hidden) } },
                .{ "GS", .{ .int = @intCast(d.cfg.conv_group) } },
                .{ "KT", .{ .int = ks } },
                .{ "STAGE", .{ .int = 0 } },
            }))[0];
            return .{ .out = out, .kernel = dyn };
        }
        const base = try g.reshape(try g.sliceAxis(c.base, 0, 0, 1), &.{ ks, @intCast(d.hidden) });
        return .{
            .out = try groupedConv(g, x, try g.reshape(try g.sliceAxis(dyn, 2, 0, 1), &.{ lanes, len, ks, groups }), base, d.cfg.conv_group),
            .kernel = dyn,
        };
    }

    pub fn finishAdd(d: *const Drafter, g: *Graph, c: *const Conv, x: Array, dyn: Array, res: Array) !Array {
        const lanes = ops.shape(x)[0];
        const len = ops.shape(x)[1];
        const dt = ops.dtype(x);
        const ks: c_int = @intCast(d.cfg.conv_kernel);
        const groups: c_int = @intCast(d.hidden / d.cfg.conv_group);
        if (mlx.streamIsGpu(g.s) and kernels.enabled() and ops.dtype(dyn) == dt and ops.dtype(res) == dt and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
            const total = lanes * len * @as(c_int, @intCast(d.hidden));
            const grid = @divTrunc(total + 63, 64) * 64;
            return (try kernels.launch(g, &dflash_conv_kernel, &.{ x, dyn, c.base, res }, 1, .{.{ .shape = &.{ lanes, len, @intCast(d.hidden) }, .dtype = dt }}, grid, 64, &.{
                .{ "T", .{ .dtype = dt } },
                .{ "BT", .{ .dtype = ops.dtype(c.base) } },
                .{ "H", .{ .int = @intCast(d.hidden) } },
                .{ "GS", .{ .int = @intCast(d.cfg.conv_group) } },
                .{ "KT", .{ .int = ks } },
                .{ "STAGE", .{ .int = 1 } },
            }))[0];
        }
        const base = try g.reshape(try g.sliceAxis(c.base, 0, 1, 2), &.{ ks, @intCast(d.hidden) });
        const k1 = try g.reshape(try g.sliceAxis(dyn, 2, 1, 2), &.{ lanes, len, ks, groups });
        return g.add(res, try groupedConv(g, x, k1, base, d.cfg.conv_group));
    }

    /// Whether a draft's layers take the fused launches (`headsOf`, `finishNorm`, `siluMul`), each bit for bit the
    /// op chain it replaces; a test build sends them down that chain (`conv_norm_plant`).
    fn fusedLayers(d: *const Drafter, g: *const Graph, dt: ops.Dtype) bool {
        if (comptime builtin.is_test) {
            if (conv_norm_plant == .chain) return false;
        }
        if (!mlx.streamIsGpu(g.s) or !kernels.enabled() or !(dt == .bfloat16 or dt == .float16)) return false;
        // A head dim other than 128 keeps the op chain (named at load).
        return d.cfg.head_dim == 128;
    }

    /// MLX's own cos | sin of `lanes * s` rows, `[lanes * s, head_dim]` f32: its rope over ones | zeros `[lanes, 1, s,
    /// head_dim]` at the rows' positions, as the layers rotate them (`heads`). Broadcasts `d.rope_probe` with zero CPU alloc.
    pub fn ropeAngles(d: *const Drafter, g: *Graph, lanes: c_int, s: c_int, rope: Rope) !Array {
        const hd_c: c_int = @intCast(d.cfg.head_dim);
        const half_c: c_int = @divExact(hd_c, 2);
        const base_probe = if (d.rope_probe.ctx != null)
            d.rope_probe
        else
            try g.concat(&.{ try g.ones(&.{ 1, 1, 1, half_c }, .float32), try g.zeros(&.{ 1, 1, 1, half_c }, .float32) }, 3);
        const probe = try g.broadcast(base_probe, &.{ lanes, 1, s, hd_c });
        const rot = switch (rope) {
            .none => try g.contiguous(probe),
            .at => |p| try g.rope(probe, hd_c, d.cfg.theta, p),
            .each => |p| try g.ropeEach(probe, hd_c, d.cfg.theta, p),
        };
        return g.reshape(rot, &.{ lanes * s, hd_c });
    }

    /// The rows `p` `[.., R, heads * 128]` of a joined projection as heads `[lanes, heads, R / lanes, 128]`: the first
    /// `nq` normed by `qn`, the next `nk` by `kn`, both rotated by `ang` (`ropeAngles`), the rest copied. `[q, k, v]`,
    /// or with `nq` 0 every head in the first; bit for bit `heads` (the context rows' keys and values likewise).
    /// Null: the caller keeps the chain.
    pub fn headsOf(d: *const Drafter, g: *Graph, p: Array, nq: u32, nk: u32, qn: Array, kn: Array, ang: Array, lanes: c_int) !?[3]Array {
        const dt = ops.dtype(p);
        const sh = ops.shape(p);
        const hd: c_int = @intCast(d.cfg.head_dim);
        const width = sh[sh.len - 1];
        const nh = @divTrunc(width, hd);
        const rows: c_int = @intCast(mlx.mlx_array_size(p) / @as(usize, @intCast(width)));
        if (nh * hd != width or nh <= @as(c_int, @intCast(nq + nk)) or ops.dtype(qn) != dt or ops.dtype(kn) != dt or @rem(rows, lanes) != 0) return null;
        const s = @divExact(rows, lanes);
        const all = [_]c_int{ lanes, nh, s, hd };
        const qs = [_]c_int{ lanes, @intCast(nq), s, hd };
        const ks = [_]c_int{ lanes, @intCast(nk), s, hd };
        const vs = [_]c_int{ lanes, nh - @as(c_int, @intCast(nq + nk)), s, hd };
        // Unwritten outputs are T, so the kernel's every branch types.
        const one: kernels.Out = .{ .shape = &.{1}, .dtype = dt };
        const outs: [3]kernels.Out = if (nq == 0) .{ .{ .shape = &all, .dtype = dt }, one, one } else .{ .{ .shape = &qs, .dtype = dt }, .{ .shape = &ks, .dtype = dt }, .{ .shape = &vs, .dtype = dt } };
        const eps_arg = if (d.eps_arr.ctx != null) d.eps_arr else try g.fromSlice(f32, &.{d.cfg.eps}, &.{1});
        const o = try kernels.launchGrid(g, &dflash_heads_kernel, &.{ p, qn, kn, ang, eps_arg }, 3, outs, .{ 32 * nh, rows, 1 }, .{ 32, 1, 1 }, &.{
            .{ "T", .{ .dtype = dt } },
            .{ "NQ", .{ .int = @intCast(nq) } },
            .{ "NK", .{ .int = @intCast(nk) } },
            .{ "NH", .{ .int = nh } },
            .{ "SEQ", .{ .int = s } },
        });
        return o;
    }

    /// `finishAdd` of `x` onto `res` and the RMS norm by `w` after it in one launch: `[sum, normed]`, bit for bit the
    /// two (`conv_norm_source`). Null: the caller keeps them.
    pub fn finishNorm(d: *const Drafter, g: *Graph, c: *const Conv, x: Array, dyn: Array, res: Array, w: Array) !?[2]Array {
        const dt = ops.dtype(x);
        if (ops.dtype(dyn) != dt or ops.dtype(res) != dt or ops.dtype(w) != dt) return null;
        const sh = ops.shape(x);
        const hidden: c_int = @intCast(d.hidden);
        // MLX's single-row norm: four elements a thread.
        const tn = @divTrunc(hidden + 3, 4);
        if (sh.len != 3 or tn > 1024) return null;
        const eps_arg = if (d.eps_scalar.ctx != null) d.eps_scalar else try g.scalar(d.cfg.eps, .float32);
        const out = kernels.launch(g, &dflash_conv_norm_kernel, &.{ res, x, dyn, c.base, w, eps_arg }, 2, .{
            .{ .shape = &.{ sh[0], sh[1], hidden }, .dtype = dt },
            .{ .shape = &.{ sh[0], sh[1], hidden }, .dtype = dt },
        }, tn * sh[0] * sh[1], tn, &.{
            .{ "T", .{ .dtype = dt } },
            .{ "D", .{ .int = hidden } },
            .{ "TN", .{ .int = tn } },
            .{ "BT", .{ .dtype = ops.dtype(c.base) } },
            .{ "GS", .{ .int = @intCast(d.cfg.conv_group) } },
            .{ "KT", .{ .int = @intCast(d.cfg.conv_kernel) } },
        }) catch |e| switch (e) {
            // A pipeline past its threadgroup limit: this launch keeps the two (checked at every launch).
            error.ThreadLimit => {
                log.debug("[inkling2] dflash2 conv norm: the threadgroup is past this GPU's pipeline limit; the two launches serve\n", .{});
                return null;
            },
            else => return e,
        };
        return out;
    }

    /// `silu(gate) * up` over a joined `gate | up` projection in one launch: the SDK's table kernel, bit for bit the
    /// chain. Null: the caller keeps it.
    fn siluMul(g: *Graph, gu: Array) !?Array {
        if (comptime builtin.is_test) {
            if (conv_norm_plant == .planted) {
                // The bit test's planted control: the same activation with its roundings left out.
                const f = try g.astype(gu, .float32);
                const half = @divExact(ops.shape(f)[2], 2);
                return try g.astype(try g.mul(try g.silu(try g.sliceAxis(f, 2, 0, half)), try g.sliceAxis(f, 2, half, 2 * half)), ops.dtype(gu));
            }
        }
        const y = (try fused_act.swigluJoined(g.s, gu)) orelse return null;
        return try g.adopt(y);
    }

    /// One lane of a batched block pass: its trunk taps `[1, n, taps * hidden]` at the `n` committed positions before
    /// `position` (the anchor's), at most `window - 1`, and the context keys and values it carries over its rounds
    /// (null: projected afresh).
    pub const BlockLane = struct { taps: Array, position: c_int, cache: ?*bundled.ContextKv };

    /// The block `noise` `[1, block, hidden]` (the anchor's row, then masks) through the layers: `[1, block, hidden]`
    /// after the final norm. `taps` `[1, n, taps * hidden]` are the trunk's taps at the `n` committed positions before
    /// `position` (the anchor's), at most `window - 1`. `cache` carries each layer's context keys and values over the
    /// slot's rounds (null: projected afresh): a round projects only the rows committed since.
    pub fn blockRows(d: *const Drafter, g: *Graph, noise: Array, taps: Array, position: c_int, cache: ?*bundled.ContextKv) !Array {
        return d.blockRowsBatch(g, noise, &.{.{ .taps = taps, .position = position, .cache = cache }});
    }

    /// MLX-free metadata for one context lane in `planFreshRows`.
    pub const FreshLaneMeta = struct {
        all: c_int,
        position: c_int,
        cache_whole: bool,
        cache_end: u64,
        cache_rows: c_int,
    };

    /// Computes exact per-lane context slice `[start, end)` (`[all - f, all)`), `held` count, `fresh` count, packed
    /// offset `first`, and total fresh rows across all lanes without padding unused block rows.
    pub fn planFreshRows(
        metas: []const FreshLaneMeta,
        keep: c_int,
        held_out: []c_int,
        fresh_out: []c_int,
        slices_out: [][2]c_int,
        first_out: []c_int,
    ) !c_int {
        if (keep <= 0 or metas.len != held_out.len or metas.len != fresh_out.len or metas.len != slices_out.len or metas.len != first_out.len) {
            return error.Inkling2DraftRound;
        }
        var total_fresh: c_int = 0;
        for (metas, 0..) |meta, idx| {
            const n = @min(meta.all, keep);
            if (n <= 0) return error.Inkling2DraftRound;
            const end: u64 = @intCast(meta.position);
            var f: c_int = n;
            if (meta.cache_whole and meta.cache_end <= end and end - meta.cache_end <= @as(u64, @intCast(n)) and
                @as(c_int, @intCast(end - meta.cache_end)) + meta.cache_rows >= n)
            {
                f = @intCast(end - meta.cache_end);
            }
            held_out[idx] = n;
            fresh_out[idx] = f;
            slices_out[idx] = .{ meta.all - f, meta.all };
            first_out[idx] = total_fresh;
            total_fresh += f;
        }
        return total_fresh;
    }

    /// Fills exact absolute positions `[at - f .. at - 1]` for each lane's packed fresh rows at `first_out[idx]`.
    pub fn fillFreshPositions(
        metas: []const FreshLaneMeta,
        fresh_in: []const c_int,
        first_in: []const c_int,
        pos_out: []i32,
    ) void {
        for (metas, 0..) |meta, idx| {
            const f_cnt = fresh_in[idx];
            if (f_cnt <= 0) continue;
            const base_off: usize = @intCast(first_in[idx]);
            for (0..@intCast(f_cnt)) |step| {
                pos_out[base_off + step] = meta.position - f_cnt + @as(c_int, @intCast(step));
            }
        }
    }

    /// Builds `[total_fresh]` int32 absolute positions for packed fresh context rows.
    fn freshPosArray(g: *Graph, metas: []const FreshLaneMeta, fresh_in: []const c_int, first_in: []const c_int, total_fresh: c_int) !Array {
        var pos_stack: [max_lanes * abi_max_round]i32 = undefined;
        const tf_len: usize = @intCast(total_fresh);
        var pos_heap: ?[]i32 = null;
        defer if (pos_heap) |ph| gpa.free(ph);
        const pos_buf: []i32 = if (tf_len <= pos_stack.len) pos_stack[0..tf_len] else heap_blk: {
            const heap = try gpa.alloc(i32, tf_len);
            pos_heap = heap;
            break :heap_blk heap;
        };
        fillFreshPositions(metas, fresh_in, first_in, pos_buf);
        return g.fromSlice(i32, pos_buf, &.{total_fresh});
    }

    /// `[total_fresh + positions.len * block]` int32 absolute positions: the packed fresh context rows, then each lane's
    /// block rows from its position (DFLASH_BATCH's one rotary-angle launch for both).
    fn combinedPosArray(
        g: *Graph,
        metas: []const FreshLaneMeta,
        fresh_in: []const c_int,
        first_in: []const c_int,
        total_fresh: c_int,
        positions: []const c_int,
        block: c_int,
    ) !Array {
        const tf_len: usize = @intCast(total_fresh);
        const blk_len: usize = @intCast(block);
        const total_len: usize = tf_len + positions.len * blk_len;
        var pos_stack: [max_lanes * abi_max_round + max_lanes * 16]i32 = undefined;
        var pos_heap: ?[]i32 = null;
        defer if (pos_heap) |ph| gpa.free(ph);
        const pos_buf: []i32 = if (total_len <= pos_stack.len) pos_stack[0..total_len] else heap_blk: {
            const heap = try gpa.alloc(i32, total_len);
            pos_heap = heap;
            break :heap_blk heap;
        };
        fillFreshPositions(metas, fresh_in, first_in, pos_buf[0..tf_len]);
        for (positions, 0..) |pos, j| {
            const base = tf_len + j * blk_len;
            for (0..blk_len) |t| pos_buf[base + t] = pos + @as(i32, @intCast(t));
        }
        return g.fromSlice(i32, pos_buf, &.{@intCast(total_len)});
    }

    /// `blockRows` for several lanes at once: `noise` `[N, block, hidden]`, lane `j`'s block its row `j`. The layers' dense
    /// work (projections, convolutions, MLP, the context rows' keys and values) runs over only the exact `fresh` rows
    /// across all lanes (skipping `fc`, `L.kv`, and `headsOf` completely when `total_fresh == 0`); each lane's attention
    /// reads its own ring.
    pub fn blockRowsBatch(d: *const Drafter, g: *Graph, noise: Array, lanes: []const BlockLane) !Array {
        const cfg = &d.cfg;
        const block = ops.shape(noise)[1];
        const count = lanes.len;
        if (count == 0 or count > max_lanes or ops.shape(noise)[0] != @as(c_int, @intCast(count)) or block != @as(c_int, @intCast(cfg.block))) return error.Inkling2DraftRound;
        var fwd = draftFwd(block * @as(c_int, @intCast(count)), count, false);
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        const dt = ops.dtype(d.norm);
        const keep: c_int = @intCast(cfg.window - 1);
        const kvh: c_int = @intCast(cfg.kv_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        // Per lane: its ring (a temporary one without a cache), the context rows it reads and the rows its ring lacks
        // (those committed since its end, while it holds the rest of the window).
        var own: [max_lanes]bundled.ContextKv = @splat(.{});
        defer for (own[0..count]) |*c| c.release();
        var ring: [max_lanes]*bundled.ContextKv = undefined;
        var held: [max_lanes]c_int = undefined;
        var fresh: [max_lanes]c_int = undefined;
        var positions: [max_lanes]c_int = undefined;
        var metas: [max_lanes]FreshLaneMeta = undefined;
        for (lanes, 0..) |lane, j| {
            const all = ops.shape(lane.taps)[1];
            const n = @min(all, keep);
            const cc = lane.cache orelse &own[j];
            ring[j] = cc;
            positions[j] = lane.position;
            const whole = n > 0 and cc.k[0].ctx != null and ops.shape(cc.k[0])[1] == 2 * kvh and ops.shape(cc.k[0])[2] == ringSlots(n, keep);
            metas[j] = .{
                .all = all,
                .position = lane.position,
                .cache_whole = whole,
                .cache_end = cc.end,
                .cache_rows = cc.rows,
            };
        }
        var slices: [max_lanes][2]c_int = undefined;
        var first: [max_lanes]c_int = @splat(0);
        const total_fresh = try planFreshRows(metas[0..count], keep, held[0..count], fresh[0..count], slices[0..count], first[0..count]);

        var srcs: [1]Array = .{.{}};
        var src_pos: [1]Array = .{.{}};
        const n_srcs: usize = if (total_fresh > 0) 1 else 0;
        var ctx: [1]Array = .{.{}};
        if (n_srcs > 0) {
            var tap_parts: [max_lanes]Array = undefined;
            var n_parts: usize = 0;
            for (lanes, 0..) |lane, j| {
                if (fresh[j] == 0) continue;
                const sl = slices[j];
                tap_parts[n_parts] = if (sl[0] == 0 and sl[1] == metas[j].all)
                    lane.taps
                else
                    try g.sliceAxis(lane.taps, 1, sl[0], sl[1]);
                n_parts += 1;
            }
            srcs[0] = if (n_parts == 1) tap_parts[0] else try g.concat(tap_parts[0..n_parts], 1);
            ctx[0] = try g.rmsNorm(try d.projectH8(g, &d.fc, srcs[0]), d.hidden_norm, cfg.eps);
        }

        const rope: Rope = if (count == 1) .{ .at = lanes[0].position } else .{ .each = try g.fromSlice(i32, positions[0..count], &.{@intCast(count)}) };
        const q_dim: c_int = @intCast(cfg.heads * cfg.head_dim);
        const kv_dim = kvh * hd;
        const inter_dim: c_int = @intCast(cfg.intermediate);
        const attn = try d.plan(g, dt, positions[0..count], held[0..count]);
        const fused = d.fusedLayers(g, dt);

        const merged_solo_rope = fused and count == 1 and total_fresh > 0 and lanes[0].position >= total_fresh;
        // DFLASH_BATCH: a batched draft's context and block rows take their angles from one launch.
        const merged_batch_rope = fused and count > 1 and n_srcs > 0 and blk: {
            const lv = registry.take(.DFLASH_BATCH) orelse break :blk false;
            lv.served();
            break :blk true;
        };
        if (n_srcs > 0 and !merged_solo_rope and !merged_batch_rope) {
            src_pos[0] = try freshPosArray(g, metas[0..count], fresh[0..count], first[0..count], total_fresh);
        }

        // MLX's cos | sin of every context row and block row, which every layer's fused heads read.
        var ctx_ang: [1]Array = .{.{}};
        var blk_ang: Array = .{};
        if (fused) {
            if (merged_solo_rope) {
                const comb_ang = try d.ropeAngles(g, 1, total_fresh + block, .{ .at = lanes[0].position - total_fresh });
                ctx_ang[0] = try g.sliceAxis(comb_ang, 0, 0, total_fresh);
                blk_ang = try g.sliceAxis(comb_ang, 0, total_fresh, total_fresh + block);
            } else if (merged_batch_rope) {
                const all_pos = try combinedPosArray(g, metas[0..count], fresh[0..count], first[0..count], total_fresh, positions[0..count], block);
                const blk_rows = @as(c_int, @intCast(count)) * block;
                const comb_ang = try d.ropeAngles(g, total_fresh + blk_rows, 1, .{ .each = all_pos });
                ctx_ang[0] = try g.sliceAxis(comb_ang, 0, 0, total_fresh);
                blk_ang = try g.sliceAxis(comb_ang, 0, total_fresh, total_fresh + blk_rows);
            } else {
                if (n_srcs > 0) ctx_ang[0] = try d.ropeAngles(g, total_fresh, 1, .{ .each = src_pos[0] });
                blk_ang = try d.ropeAngles(g, @intCast(count), block, rope);
            }
        }

        var ctx_act: SharedRfAct = .none;
        var ctx_act_path: RfPath = .none;
        defer ctx_act.deinit();
        if (n_srcs > 0) if (registry.take(.DFLASH_SLIM)) |slim| slim_blk: {
            if (!mlx.streamIsGpu(g.s)) {
                slim.refused("the draft runs off a GPU stream");
                break :slim_blk;
            }
            const c_sh = ops.shape(ctx[0]);
            const c_dt = ops.dtype(ctx[0]);
            const c_k = c_sh[2];
            const rt = dflashRf();
            var match_count: usize = 0;
            var candidate_path: RfPath = .none;
            for (d.layers) |*L| {
                const rws: [2]?*const hint8_trunk.RfWeight = if (L.kv == .hint8_rf and L.kv.hint8_rf.isReady())
                    .{ &L.kv.hint8_rf, null }
                else if (!L.kv.isPresent())
                    .{
                        if (L.k == .hint8_rf and L.k.hint8_rf.isReady()) &L.k.hint8_rf else null,
                        if (L.v == .hint8_rf and L.v.hint8_rf.isReady()) &L.v.hint8_rf else null,
                    }
                else
                    .{ null, null };
                for (rws) |rw_opt| if (rw_opt) |rw| {
                    const path = rfPathFor(rw, rt, total_fresh, c_k, c_dt);
                    if (path == .none) continue;
                    if (candidate_path == .none) {
                        candidate_path = path;
                        match_count = 1;
                    } else if (candidate_path == path) {
                        match_count += 1;
                    }
                };
            }
            if (match_count >= 2 and candidate_path != .none) {
                ctx_act = try makeSharedRfAct(g, candidate_path, ctx[0], total_fresh, c_k);
                if (ctx_act != .none) {
                    ctx_act_path = candidate_path;
                    slim.served();
                } else slim.refused("TurboNAX refuses the shared activation");
            } else slim.refused("fewer than two context projections take one int8 path at these rows");
        };

        var h = try g.astype(noise, dt);
        // The next layer's normed input, where the launch before it made it.
        var normed: ?Array = null;
        for (d.layers, 0..) |*L, i| {
            var lg = g.scope();
            defer lg.deinit();
            // The fresh rows' keys, normed and rotated each at its position, then their values, as heads `[1, 2 kv_heads,
            // rows, hd]`, written into their lanes' rings: in place, the old handle freed before the write runs.
            var ckv: [1]Array = .{.{}};
            for (ctx[0..n_srcs], 0..) |c, s| {
                const ctx_lead = [_]c_int{ 1, total_fresh };
                const ctx_k = ops.shape(c)[2];
                const ctx_dt = ops.dtype(c);
                const kv_c: ?Array = if (L.kv.isPresent()) blk_kv: {
                    if (ctx_act != .none and L.kv == .hint8_rf and
                        rfPathFor(&L.kv.hint8_rf, dflashRf(), total_fresh, ctx_k, ctx_dt) == ctx_act_path)
                    {
                        break :blk_kv try consumeSharedRfAct(&lg, dflashRf(), &L.kv.hint8_rf, c, total_fresh, &ctx_lead, ctx_act);
                    }
                    break :blk_kv try d.projectH8(&lg, &L.kv, c);
                } else null;
                if (fused) if (kv_c) |p| if (try d.headsOf(&lg, p, 0, cfg.kv_heads, L.k_norm, L.k_norm, ctx_ang[s], 1)) |o| {
                    ckv[s] = o[0];
                    continue;
                };
                if (src_pos[s].ctx == null) {
                    src_pos[s] = try freshPosArray(g, metas[0..count], fresh[0..count], first[0..count], total_fresh);
                }
                var k_raw: Array = undefined;
                var v_raw: Array = undefined;
                if (kv_c) |p| {
                    k_raw = try lg.sliceAxis(p, 2, 0, kv_dim);
                    v_raw = try lg.sliceAxis(p, 2, kv_dim, 2 * kv_dim);
                } else {
                    k_raw = if (ctx_act != .none and L.k == .hint8_rf and
                        rfPathFor(&L.k.hint8_rf, dflashRf(), total_fresh, ctx_k, ctx_dt) == ctx_act_path)
                        try consumeSharedRfAct(&lg, dflashRf(), &L.k.hint8_rf, c, total_fresh, &ctx_lead, ctx_act)
                    else
                        try d.projectH8(&lg, &L.k, c);
                    v_raw = if (ctx_act != .none and L.v == .hint8_rf and
                        rfPathFor(&L.v.hint8_rf, dflashRf(), total_fresh, ctx_k, ctx_dt) == ctx_act_path)
                        try consumeSharedRfAct(&lg, dflashRf(), &L.v.hint8_rf, c, total_fresh, &ctx_lead, ctx_act)
                    else
                        try d.projectH8(&lg, &L.v, c);
                }
                ckv[s] = try d.contextHeads(&lg, k_raw, v_raw, L.k_norm, src_pos[s]);
            }
            var rings: [max_lanes]Array = undefined;
            for (0..count) |j| {
                const cc = ring[j];
                const f = fresh[j];
                const slots = ringSlots(held[j], keep);
                if (f > 0) {
                    const base = if (cc.k[i].ctx != null and ops.shape(cc.k[i])[1] == 2 * kvh and ops.shape(cc.k[i])[2] == slots) cc.k[i] else try lg.zeros(&.{ 1, 2 * kvh, slots, hd }, dt);
                    const lane_ckv = if (first[j] == 0 and f == total_fresh) ckv[0] else try lg.sliceAxis(ckv[0], 2, first[j], first[j] + f);
                    const next = lg.escape(try ringWrite(&lg, base, lane_ckv, @mod(positions[j] - f, slots)));
                    if (cc.k[i].ctx != null) _ = mlx.mlx_array_free(cc.k[i]);
                    cc.k[i] = next;
                }
                rings[j] = cc.k[i];
            }
            const x = normed orelse try lg.rmsNorm(h, L.in_norm, cfg.eps);
            const prep = try d.prepare(&lg, &L.attn, x);
            var q: Array = undefined;
            var kb: Array = undefined;
            var vb: Array = undefined;
            const qkv: ?Array = if (L.qkv.isPresent()) try d.projectH8(&lg, &L.qkv, prep.out) else null;
            const three: ?[3]Array = if (!fused) null else if (qkv) |p| try d.headsOf(&lg, p, cfg.heads, cfg.kv_heads, L.q_norm, L.k_norm, blk_ang, @intCast(count)) else null;
            if (three) |o| {
                q = o[0];
                kb = o[1];
                vb = o[2];
            } else if (qkv) |p| {
                q = try d.heads(&lg, try lg.sliceAxis(p, 2, 0, q_dim), cfg.heads, L.q_norm, rope);
                kb = try d.heads(&lg, try lg.sliceAxis(p, 2, q_dim, q_dim + kv_dim), cfg.kv_heads, L.k_norm, rope);
                vb = try d.heads(&lg, try lg.sliceAxis(p, 2, q_dim + kv_dim, q_dim + 2 * kv_dim), cfg.kv_heads, null, .none);
            } else {
                q = try d.heads(&lg, try d.projectH8(&lg, &L.q, prep.out), cfg.heads, L.q_norm, rope);
                kb = try d.heads(&lg, try d.projectH8(&lg, &L.k, prep.out), cfg.kv_heads, L.k_norm, rope);
                vb = try d.heads(&lg, try d.projectH8(&lg, &L.v, prep.out), cfg.kv_heads, null, .none);
            }
            const read = try d.attend(&lg, q, kb, vb, rings[0..count], &attn);
            const attn_out = try d.projectH8(&lg, &L.o, read);
            var mid: Array = undefined;
            var y: Array = undefined;
            if (if (fused) try d.finishNorm(&lg, &L.attn, attn_out, prep.kernel, h, L.post_norm) else null) |two| {
                mid = two[0];
                y = two[1];
            } else {
                mid = try d.finishAdd(&lg, &L.attn, attn_out, prep.kernel, h);
                y = try lg.rmsNorm(mid, L.post_norm, cfg.eps);
            }
            const prep2 = try d.prepare(&lg, &L.mlp, y);
            const act = if (L.gate_up.isPresent()) blk: {
                const gu = try d.projectH8(&lg, &L.gate_up, prep2.out);
                if (fused) if (try siluMul(&lg, gu)) |a| break :blk a;
                break :blk try lg.mul(try lg.silu(try lg.sliceAxis(gu, 2, 0, inter_dim)), try lg.sliceAxis(gu, 2, inter_dim, 2 * inter_dim));
            } else try lg.mul(try lg.silu(try d.projectH8(&lg, &L.gate, prep2.out)), try d.projectH8(&lg, &L.up, prep2.out));
            const mlp = try d.projectH8(&lg, &L.down, act);
            // The next layer's input norm, or the final one after the last layer.
            const next_norm = if (i + 1 < d.layers.len) d.layers[i + 1].in_norm else d.norm;
            normed = null;
            if (if (fused) try d.finishNorm(&lg, &L.mlp, mlp, prep2.kernel, mid, next_norm) else null) |two| {
                h = try g.keep(two[0]);
                normed = try g.keep(two[1]);
            } else h = try g.keep(try d.finishAdd(&lg, &L.mlp, mlp, prep2.kernel, mid));
        }
        for (ring[0..count], held[0..count]) |cc, n| cc.rows = n;
        return normed orelse g.rmsNorm(h, d.norm, cfg.eps);
    }

    /// The block rows `q` `[N, heads, block, hd]` of N lanes, each over its ring (`rings[j]` `[1, 2 kv_heads, slots, hd]`,
    /// keys then values, position p at slot p % slots; the `ns[j]` positions before `positions[j]` its context, which
    /// row r reads only within `window` of `positions[j] + r`) and its block's own keys and values `kb`, `vb` `[N,
    /// kv_heads, block, hd]`: `[N, block, heads * hd]`. One `dflash_attn` launch on the GPU, else per lane MLX's
    /// attention over the ring and the block under a mask.
    fn attend(d: *const Drafter, g: *Graph, q: Array, kb: Array, vb: Array, rings: []const Array, p: *const Plan) !Array {
        if (p.splits > 0) return d.attendKernel(g, q, kb, vb, rings, p);
        return d.attendChain(g, q, kb, vb, rings, p.positions, p.ns);
    }

    /// A round's draft attention besides each layer's arrays: each lane's position and context rows and, where
    /// `dflash_attn` runs, its launch's (position, n, ring slots, keys a split) a lane, splits, scale and the unit gate
    /// `relcomb` joins the splits under.
    /// `direct`: a single split normalizes directly (DFLASH_DIRECT taken; `dflash_attn_direct` is its launch).
    const Plan = struct { positions: []const c_int, ns: []const c_int, meta: Array = .{}, splits: c_int = 0, scale: Array = .{}, unit: Array = .{}, direct: bool = false };

    fn plan(d: *const Drafter, g: *Graph, dt: ops.Dtype, positions: []const c_int, ns: []const c_int) !Plan {
        var p: Plan = .{ .positions = positions, .ns = ns };
        const c = &d.cfg;
        if (!(mlx.streamIsGpu(g.s) and kernels.enabled() and (dt == .bfloat16 or dt == .float16 or dt == .float32) and
            c.block <= 8 and c.head_dim % 8 == 0 and c.heads % c.kv_heads == 0 and c.heads / c.kv_heads <= 8)) return p;
        const block: c_int = @intCast(c.block);
        const hkv: c_int = @intCast(c.kv_heads);
        const nl: c_int = @intCast(ns.len);
        var meta: [4 * max_lanes]i32 = undefined;
        p.splits = 1;
        // DFLASH_BATCH at 4 lanes or more: a short ring (768 keys or fewer) is one split, a longer one splits as two
        // lanes' would.
        const batch_lv = if (nl >= 4) registry.take(.DFLASH_BATCH) else null;
        if (batch_lv) |lv| lv.served();
        for (positions, ns, 0..) |at, n, j| {
            const keys = n + block;
            const kps = if (batch_lv == null)
                keysPerSplit(nl, hkv, keys)
            else if (keys <= 768)
                @divTrunc(keys + 15, 16) * 16
            else
                keysPerSplit(@min(nl, @as(c_int, 2)), hkv, keys);
            meta[4 * j ..][0..4].* = .{ at, n, ringSlots(n, @intCast(c.window - 1)), kps };
            p.splits = @max(p.splits, @divTrunc(keys + kps - 1, kps));
        }
        p.meta = try g.fromSlice(i32, meta[0..@intCast(4 * nl)], &.{ nl, 4 });
        p.scale = if (d.scale_arr.ctx != null) d.scale_arr else try g.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))), .float32);
        p.direct = p.splits == 1 and registry.take(.DFLASH_DIRECT) != null;
        if (!p.direct) {
            p.unit = try g.sliceAxis(d.unit, 0, 0, nl * block * @as(c_int, @intCast(c.heads * c.head_dim)));
        }
        return p;
    }

    fn attendKernel(d: *const Drafter, g: *Graph, q: Array, kb: Array, vb: Array, rings: []const Array, p: *const Plan) !Array {
        if (p.direct) {
            return attnDirect(g, q, kb, vb, rings, p.meta, p.scale, d.cfg.window);
        }
        const sh = ops.shape(q);
        const part = try attnParts(g, q, kb, vb, rings, p.meta, p.scale, p.splits, d.cfg.window);
        const unit = if (p.unit.ctx != null) p.unit else try g.sliceAxis(d.unit, 0, 0, sh[0] * sh[2] * sh[1] * sh[3]);
        return g.reshape(try kernels.splitJoin(g, part, unit, sh[0] * sh[2], ops.dtype(q)), &.{ sh[0], sh[2], sh[1] * sh[3] });
    }

    fn attendChain(d: *const Drafter, g: *Graph, q: Array, kb: Array, vb: Array, rings: []const Array, positions: []const c_int, ns: []const c_int) !Array {
        const c = &d.cfg;
        const block: c_int = @intCast(c.block);
        const keep: c_int = @intCast(c.window - 1);
        const hkv: c_int = @intCast(c.kv_heads);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const count = rings.len;
        var reads: [max_lanes]Array = undefined;
        for (0..count) |j| {
            const at: c_int = @intCast(j);
            const solo = count == 1;
            const slots = ops.shape(rings[j])[2];
            const total: usize = @intCast(slots + block);
            const bits = try gpa.alloc(bool, @as(usize, @intCast(block)) * total);
            defer gpa.free(bits);
            // Slot s holds the position `slots - rank` before `positions[j]`; row r reads ranks from
            // max(slots - n, slots - keep + r), and every block key.
            for (0..@intCast(block)) |r| {
                const from = @max(slots - ns[j], slots - keep + @as(c_int, @intCast(r)));
                for (bits[r * total ..][0..total], 0..) |*b, s| b.* = s >= @as(usize, @intCast(slots)) or @mod(@as(c_int, @intCast(s)) - positions[j], slots) >= from;
            }
            const kb_j = if (solo) kb else try g.sliceAxis(kb, 0, at, at + 1);
            const vb_j = if (solo) vb else try g.sliceAxis(vb, 0, at, at + 1);
            const keys = try g.concat(&.{ try g.sliceAxis(rings[j], 1, 0, hkv), kb_j }, 2);
            const values = try g.concat(&.{ try g.sliceAxis(rings[j], 1, hkv, 2 * hkv), vb_j }, 2);
            const mask = try g.fromSlice(bool, bits, &.{ 1, 1, block, @intCast(total) });
            reads[j] = try g.sdpa(if (solo) q else try g.sliceAxis(q, 0, at, at + 1), keys, values, scale, .{ .array = mask });
        }
        const attn = if (count == 1) reads[0] else try g.concat(reads[0..count], 0);
        return g.reshape(try g.transpose(attn, &.{ 0, 2, 1, 3 }), &.{ @intCast(count), block, -1 });
    }

    const TopCandidatesResult = struct { cands: Array, vals: Array, tail_lse: Array };

    /// Top-k candidates `[B, r, k]` i32 and their raw logits `[B, r, k]` f32 from `raw` `[B, r, >= vocab]`.
    pub fn topCandidates(d: *const Drafter, g: *Graph, raw: Array, vocab: c_int) ![2]Array {
        const res = try d.topCandidatesWithTail(g, raw, vocab, false, .{});
        return .{ res.cands, res.vals };
    }

    fn topCandidatesWithTail(d: *const Drafter, g: *Graph, raw: Array, vocab: c_int, full_z: bool, cap_opt: Array) !TopCandidatesResult {
        const k: c_int = @intCast(d.cfg.top_k);
        const dt = ops.dtype(raw);
        if (mlx.streamIsGpu(g.s) and kernels.enabled() and k <= 32 and vocab >= k and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
            const sh = ops.shape(raw);
            const b = sh[0];
            const r = sh[1];
            const stride = sh[2];
            const r_total = b * r;
            const shards: c_int = topkShards();
            const full_z_i: c_int = if (full_z) 1 else 0;
            const cap_arr = if (cap_opt.ctx != null) cap_opt else if (d.cap_arr.ctx != null) d.cap_arr else try g.fromSlice(f32, &.{d.cfg.softcap}, &.{1});
            const flat = try g.reshape(raw, &.{ r_total, stride });
            // DFLASH_TOP16_FAST: the shard kernel that keeps four candidates a thread in registers (the same candidates).
            const shard_kernel: *const kernels.Kernel = if (registry.take(.DFLASH_TOP16_FAST) != null) &dflash_top16_shard_fast_kernel else &dflash_top16_shard_kernel;
            const part = try kernels.launchGrid(g, shard_kernel, &.{ flat, cap_arr }, 3, .{
                .{ .shape = &.{ r_total, shards, k }, .dtype = .int32 },
                .{ .shape = &.{ r_total, shards, k }, .dtype = .float32 },
                .{ .shape = &.{ if (full_z) r_total else 1, if (full_z) shards else 1, 2 }, .dtype = .float32 },
            }, .{ shards * 256, r_total, 1 }, .{ 256, 1, 1 }, &.{
                .{ "T", .{ .dtype = dt } },
                .{ "V", .{ .int = vocab } },
                .{ "STRIDE", .{ .int = stride } },
                .{ "SHARDS", .{ .int = shards } },
                .{ "K", .{ .int = k } },
                .{ "FULL_Z", .{ .int = full_z_i } },
            });
            const merged = try kernels.launchGrid(g, &dflash_top16_merge_kernel, &.{ part[0], part[1], part[2], cap_arr }, 3, .{
                .{ .shape = &.{ r_total, k }, .dtype = .int32 },
                .{ .shape = &.{ r_total, k }, .dtype = .float32 },
                .{ .shape = &.{ if (full_z) r_total else 1 }, .dtype = .float32 },
            }, .{ 32, r_total, 1 }, .{ 32, 1, 1 }, &.{
                .{ "SHARDS", .{ .int = shards } },
                .{ "K", .{ .int = k } },
                .{ "FULL_Z", .{ .int = full_z_i } },
            });
            return .{
                .cands = try g.reshape(merged[0], &.{ b, r, k }),
                .vals = try g.reshape(merged[1], &.{ b, r, k }),
                .tail_lse = if (full_z) try g.reshape(merged[2], &.{ b, r }) else merged[2],
            };
        }
        const f = if (dt == .float32) raw else try g.astype(raw, .float32);
        const logits = if (ops.shape(f)[2] == vocab) f else try g.sliceAxis(f, 2, 0, vocab);
        const cands = try g.sliceAxis(try g.argpartition(logits, vocab - k, 2), 2, vocab - k, vocab);
        return .{
            .cands = try g.astype(cands, .int32),
            .vals = try g.takeAlong(logits, cands, 2),
            .tail_lse = .{},
        };
    }

    /// The path the selector chains over `rows` `[1, r, hidden]` (block rows after the anchor's, final-normed) and their
    /// raw head logits `logits` `[1, r, >= vocab]`, from the committed token `t1`: each row's `top_k` candidates by
    /// logit, scored `softcap(logit + edge(previous token, candidate))`; argmax, or a draw under `law`.
    pub fn pick(d: *const Drafter, g: *Graph, t1: Array, rows: Array, logits: Array, law: ?bundled.Drafter.Law) !bundled.Drafter.Block {
        return d.pickVocab(g, t1, rows, logits, ops.shape(logits)[2], law);
    }

    pub fn pickVocab(d: *const Drafter, g: *Graph, t1: Array, rows: Array, logits: Array, vocab: c_int, law: ?bundled.Drafter.Law) !bundled.Drafter.Block {
        const b = try d.pickBatch(g, t1, rows, logits, vocab, if (law) |l| .{ .temperatures = &.{l.temperature}, .seed = l.seed } else null);
        const r = ops.shape(rows)[1];
        return .{
            .tokens = try g.reshape(b.tokens, &.{r}),
            .confidence = try g.reshape(b.confidence, &.{r}),
            .probs = if (b.probs.ctx != null) try g.reshape(b.probs, &.{ r, vocab }) else .{},
        };
    }

    /// How a batch's drafts are drawn: each lane's temperature, one key from `seed` and the step for the batch.
    pub const Draws = struct { temperatures: []const f32, seed: u64 };

    /// `pickVocab` for `B` lanes at once: `t1` `[B]`, `rows` `[B, r, hidden]`, `logits` `[B, r, >= vocab]`; the lanes'
    /// tokens and confidence `[B, r]` and, drawn, the laws `[B, r, vocab]`. A lane's draws are independent of its
    /// neighbours' (one key keys the whole `[B, k]` draw).
    pub fn pickBatch(d: *const Drafter, g: *Graph, t1: Array, rows: Array, logits: Array, vocab: c_int, draws: ?Draws) !bundled.Drafter.Block {
        return d.pickBatchWithShared(g, t1, rows, logits, vocab, draws, .none);
    }

    fn pickBatchWithShared(d: *const Drafter, g: *Graph, t1: Array, rows: Array, logits: Array, vocab: c_int, draws: ?Draws, shared_sel: SharedRfAct) !bundled.Drafter.Block {
        const k: c_int = @intCast(d.cfg.top_k);
        const rank: c_int = @intCast(d.cfg.rank);
        const lanes = ops.shape(rows)[0];
        const r = ops.shape(rows)[1];
        const cap = d.cfg.softcap;
        const top = try d.topCandidates(g, logits, vocab);
        const cands = top[0];
        const unary = top[1];
        const proj = if (shared_sel != .none and d.sel == .hint8_rf)
            try consumeSharedRfAct(g, dflashRf(), &d.sel.hint8_rf, rows, lanes * r, &.{ lanes, r }, shared_sel)
        else
            try d.projectH8(g, &d.sel, rows);
        var inverse: Array = .{};
        if (draws) |dr| {
            var inv: [max_lanes]f32 = undefined;
            for (dr.temperatures, inv[0..dr.temperatures.len]) |t, *x| x.* = 1.0 / t;
            inverse = try g.fromSlice(f32, inv[0..dr.temperatures.len], &.{ lanes, 1 });
        }
        var prev = t1;
        var drafted: [abi_max_round]Array = undefined;
        var sure: [abi_max_round]Array = undefined;
        var probs: [abi_max_round]Array = undefined;
        for (0..@intCast(r)) |i| {
            const at: c_int = @intCast(i);
            const ids = try g.reshape(try g.sliceAxis(cands, 1, at, at + 1), &.{ lanes, k });
            const pe = try g.take(d.pred, prev, 0);
            const pi = try g.reshape(try g.sliceAxis(proj, 1, at, at + 1), &.{ lanes, rank });
            const edges = try g.sum(try g.mul(try g.expandDims(try g.mul(pe, pi), 1), try g.take(d.succ, ids, 0)), -1, false);
            const edges_scaled = try g.astype(edges, .float32);
            const scores = try g.add(try g.reshape(try g.sliceAxis(unary, 1, at, at + 1), &.{ lanes, k }), edges_scaled);
            const capped = try g.mulScalar(try g.tanh(try g.mulScalar(scores, 1.0 / cap)), cap);
            if (draws) |dr| {
                const scaled = try g.mul(capped, inverse);
                const key = try g.call(mlx.mlx_random_key, .{dr.seed +% @as(u64, i) *% 0x9E3779B97F4A7C15});
                const which = try g.reshape(try g.call(mlx.mlx_random_categorical, .{ scaled, @as(c_int, -1), key }), &.{ lanes, 1 });
                const q = try g.softmax(scaled, -1, true);
                prev = try g.astype(try g.reshape(try g.takeAlong(ids, which, 1), &.{lanes}), .int32);
                // The law over the whole vocabulary: its mass on the candidates, none elsewhere.
                probs[i] = try g.call(mlx.mlx_put_along_axis, .{ try g.zeros(&.{ lanes, vocab }, .float32), ids, q, @as(c_int, 1) });
                sure[i] = try g.max(q, -1, false);
            } else {
                const which = try g.reshape(try g.argmax(scores, -1, false), &.{ lanes, 1 });
                prev = try g.astype(try g.reshape(try g.takeAlong(ids, which, 1), &.{lanes}), .int32);
                sure[i] = try g.max(try g.softmax(capped, -1, true), -1, false);
            }
            drafted[i] = prev;
        }
        const steps: usize = @intCast(r);
        for (drafted[0..steps], sure[0..steps]) |*x, *y| {
            x.* = try g.reshape(x.*, &.{ lanes, 1 });
            y.* = try g.reshape(y.*, &.{ lanes, 1 });
        }
        if (draws != null) for (probs[0..steps]) |*x| {
            x.* = try g.reshape(x.*, &.{ lanes, 1, vocab });
        };
        return .{
            .tokens = try g.concat(drafted[0..steps], 1),
            .confidence = try g.concat(sure[0..steps], 1),
            .probs = if (draws != null) try g.concat(probs[0..steps], 1) else .{},
        };
    }

    /// The blocks of `anchors` (each `[1, 1, hidden]`, a committed token's normed embedding): `[N, block, hidden]`, each
    /// anchor's row then the mask token's.
    fn blockNoise(d: *const Drafter, g: *Graph, anchors: []const Array) !Array {
        const first = try g.astype(if (anchors.len == 1) anchors[0] else try g.concat(anchors, 0), ops.dtype(d.norm));
        const masks = try g.broadcast(d.mask, &.{ @intCast(anchors.len), @as(c_int, @intCast(d.cfg.block)) - 1, @intCast(d.hidden) });
        return g.concat(&.{ first, masks }, 1);
    }

    /// One lane of a batched draft: the committed token `t1` (`[1]` int32) and its normed embedding `anchor` `[1, 1, hidden]`,
    /// the lane's trunk taps and context (`BlockLane`), and the drafts it asks for (`steps`, at most `block - 1`).
    pub const DraftLane = struct { t1: Array, anchor: Array, taps: Array, position: c_int, cache: ?*bundled.ContextKv, steps: u32 };

    var prof_df_prints: u32 = 0;

    /// `draft` for several lanes at once: the layers, the head and the selector run over all their rows, each lane reading
    /// its own context. `out[j]` is lane `j`'s block: its `steps` tokens and confidence and, drawn (`draws`: each lane's
    /// temperature), the law of each `[steps, vocab]`.
    pub fn draftBatch(d: *const Drafter, g: *Graph, lanes: []const DraftLane, draws: ?Draws, head: *const layers_mod.HeadWeight, vocab: c_int, out: []bundled.Drafter.Block) !void {
        const do_prof = kernels.profileEnabled() and prof_df_prints < 6;
        const t0 = if (do_prof) kernels.ForwardProfile.nowNs() else 0;
        const block: c_int = @intCast(d.cfg.block);
        const count = lanes.len;
        var fwd = draftFwd(block * @as(c_int, @intCast(count)), count, draws != null);
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        var anchors: [max_lanes]Array = undefined;
        var lane_in: [max_lanes]BlockLane = undefined;
        var t1s: [max_lanes]Array = undefined;
        var most: c_int = 1;
        for (lanes, 0..) |lane, j| {
            anchors[j] = lane.anchor;
            lane_in[j] = .{ .taps = lane.taps, .position = lane.position, .cache = lane.cache };
            t1s[j] = lane.t1;
            most = @max(most, @min(block - 1, @as(c_int, @intCast(lane.steps))));
        }
        const rows_all = try d.blockRowsBatch(g, try d.blockNoise(g, anchors[0..count]), lane_in[0..count]);
        for (lanes) |lane| if (lane.cache) |cc| {
            cc.end = @intCast(lane.position);
        };
        const rows = try g.sliceAxis(rows_all, 1, 1, 1 + most);
        if (do_prof) kernels.ForwardProfile.syncEval(&.{rows});
        const t_head0 = if (do_prof) kernels.ForwardProfile.nowNs() else 0;
        var row_shared = try d.headAndSelSharedAct(g, head, rows);
        defer row_shared.deinit();
        const logits = try d.headLogitsWithShared(g, head, rows, row_shared);
        if (do_prof) kernels.ForwardProfile.syncEval(&.{logits});
        const t_sel0 = if (do_prof) kernels.ForwardProfile.nowNs() else 0;
        const b = try d.pickBatchWithShared(g, if (count == 1) t1s[0] else try g.concat(t1s[0..count], 0), rows, logits, vocab, draws, row_shared);
        if (do_prof) {
            kernels.ForwardProfile.syncEval(&.{ b.tokens, b.confidence });
            const t_end = kernels.ForwardProfile.nowNs();
            log.info("[HINT8_PROF_DFLASH] draft_total={d:.2}ms (layers={d:.2}ms lm_head={d:.2}ms sel={d:.2}ms kind=batch lanes={d} rows={d})\n", .{
                @as(f64, @floatFromInt(t_end - t0)) / 1e6,
                @as(f64, @floatFromInt(t_head0 - t0)) / 1e6,
                @as(f64, @floatFromInt(t_sel0 - t_head0)) / 1e6,
                @as(f64, @floatFromInt(t_end - t_sel0)) / 1e6,
                count,
                most,
            });
            prof_df_prints += 1;
        }
        for (lanes, out[0..count], 0..) |lane, *o, j| {
            const at: c_int = @intCast(j);
            const steps: c_int = @min(block - 1, @as(c_int, @intCast(lane.steps)));
            o.* = .{
                .tokens = try g.reshape(try g.sliceAxis(try g.sliceAxis(b.tokens, 0, at, at + 1), 1, 0, steps), &.{steps}),
                .confidence = try g.reshape(try g.sliceAxis(try g.sliceAxis(b.confidence, 0, at, at + 1), 1, 0, steps), &.{steps}),
                .probs = if (b.probs.ctx != null) try g.reshape(try g.sliceAxis(try g.sliceAxis(b.probs, 0, at, at + 1), 1, 0, steps), &.{ steps, vocab }) else .{},
            };
        }
    }

    /// The `block - 1` tokens drafted after the committed token `t1` (`[1]` int32) at `position`. `anchor` `[1, 1,
    /// hidden]` is `t1`'s normed embedding, `taps` the ring (`blockRows`), `head` the trunk's LM head over `vocab` real
    /// rows. `law` draws the drafts at the request's temperature, as many as it allows.
    pub fn draft(d: *const Drafter, g: *Graph, t1: Array, anchor: Array, taps: Array, position: c_int, head: *const layers_mod.HeadWeight, vocab: c_int, cache: ?*bundled.ContextKv, law: ?bundled.Drafter.Law) !bundled.Drafter.Block {
        var out: [1]bundled.Drafter.Block = undefined;
        const steps: u32 = if (law) |l| @min(l.steps, d.cfg.block - 1) else d.cfg.block - 1;
        try d.draftBatch(g, &.{.{ .t1 = t1, .anchor = anchor, .taps = taps, .position = position, .cache = cache, .steps = steps }}, if (law) |l| .{ .temperatures = &.{l.temperature}, .seed = l.seed } else null, head, vocab, &out);
        return out[0];
    }

    pub const max_copy = 15;

    /// Context-only lane inputs for speculative `draftPrepBatch` (`dflash2`).
    pub const PrepLane = struct {
        t1: u32,
        anchor: Array,
        taps: Array,
        position: c_int,
        cache: ?*bundled.ContextKv = null,
    };

    /// Precomputed candidate + edge-score state before tree sampling/copy expansion (`dflash_tree_kernel`).
    pub const DraftPrep = struct {
        t1_arr: Array,
        cands: Array,
        probs: Array,
        w: c_int,
        r: c_int,
        k: c_int,
    };

    /// One lane of a GPU-side draft tree round (`draftTreeBatch`).
    pub const TreeLane = struct {
        t1: u32,
        anchor: Array,
        taps: Array,
        position: c_int,
        cache: ?*bundled.ContextKv,
        /// <= 0 = greedy top-k tree; > 0 = sampled Gumbel-top-k without replacement at this temperature.
        temperature: f32 = 0,
        seed: u64 = 0,
        calib_slope: f32 = 0.7,
        calib_intercepts: [8]f32 = .{ 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45, -0.45 },
        copy: []const u32 = &.{},
        copy_rate: f32 = 0.9,
    };

    /// The GPU-built draft tree for `B` lanes of `w` verify rows each (`draftTreeBatch`).
    pub const TreeBlock = struct {
        tokens: Array, // [B, W] i32
        parent: Array, // [B, W] i32
        tmeta: Array,  // [B * W, 2] i32
        cands: Array,  // [B, R, K] i32
        next_q: Array, // [B, W, K] f32
        draws: Array,  // [B, W, 4] u8
        scores: Array, // [B, W] f32
        w: c_int,
        r: c_int,
        k: c_int,
    };

    pub fn computeDraftPrep(
        d: *const Drafter,
        g: *Graph,
        t1s: []const u32,
        rows: Array,
        logits: Array,
        vocab: c_int,
        w: c_int,
    ) !DraftPrep {
        return d.computeDraftPrepWithShared(g, t1s, rows, logits, vocab, w, .none);
    }

    fn computeDraftPrepWithShared(
        d: *const Drafter,
        g: *Graph,
        t1s: []const u32,
        rows: Array,
        logits: Array,
        vocab: c_int,
        w: c_int,
        shared_sel: SharedRfAct,
    ) !DraftPrep {
        const b: c_int = @intCast(t1s.len);
        const r: c_int = ops.shape(rows)[1];
        const k: c_int = @intCast(d.cfg.top_k);
        const rank: c_int = @intCast(d.cfg.rank);
        const cap_arr = if (d.cap_arr.ctx != null) d.cap_arr else try g.fromSlice(f32, &.{ d.cfg.softcap, 1.0 }, &.{2});
        const top = try d.topCandidatesWithTail(g, logits, vocab, false, cap_arr);
        const cands = top.cands;
        const unary = top.vals;
        const proj = if (shared_sel != .none and d.sel == .hint8_rf)
            try consumeSharedRfAct(g, dflashRf(), &d.sel.hint8_rf, rows, b * r, &.{ b, r }, shared_sel)
        else
            try d.projectH8(g, &d.sel, rows);

        var t1_buf: [max_lanes]i32 = undefined;
        for (t1s, 0..) |t1, i| t1_buf[i] = @intCast(t1);
        const t1_arr = try g.fromSlice(i32, t1_buf[0..t1s.len], &.{b});
        const pred_dt = ops.dtype(d.pred);
        const succ = if (ops.dtype(d.succ) == pred_dt) d.succ else try g.astype(d.succ, pred_dt);
        const tail_lse = if (d.zero_copy_rate_1.ctx != null) d.zero_copy_rate_1 else try g.zeros(&.{1}, .float32);
        const probs = (try kernels.launchGrid(g, &dflash_edges_kernel, &.{ t1_arr, cands, unary, proj, d.pred, succ, cap_arr, tail_lse }, 1, .{.{ .shape = &.{ b, r, k, k }, .dtype = .float32 }}, .{ k * 32, r, b }, .{ 32, 1, 1 }, &.{
            .{ "PT", .{ .dtype = ops.dtype(proj) } },
            .{ "CT", .{ .dtype = pred_dt } },
            .{ "R", .{ .int = r } },
            .{ "K", .{ .int = k } },
            .{ "RANK", .{ .int = rank } },
            .{ "FULL_Z", .{ .int = 0 } },
            .{ "V", .{ .int = vocab } },
        }))[0];
        return .{ .t1_arr = t1_arr, .cands = cands, .probs = probs, .w = w, .r = r, .k = k };
    }

    /// Expands `DraftPrep` into a `w`-row draft tree (`dflash_tree_kernel`) using per-round `calib`/`temp`/`seed`/`copy`.
    pub fn finishTreeFromPrep(
        d: *const Drafter,
        g: *Graph,
        prep: DraftPrep,
        lanes: []const TreeLane,
        max_children: c_int,
        stops: []const u32,
    ) !TreeBlock {
        const b: c_int = @intCast(lanes.len);
        const r = prep.r;
        const k = prep.k;
        const w = prep.w;

        var calib_buf: [max_lanes * abi_max_round]f32 = undefined;
        var temp_buf: [max_lanes]f32 = undefined;
        var seed_buf: [max_lanes * 2]u32 = undefined;
        var copy_ids_buf: [max_lanes * max_copy]i32 = undefined;
        var copy_len_buf: [max_lanes]i32 = undefined;
        var copy_rate_buf: [max_lanes]f32 = undefined;
        var any_copy = false;
        var any_sampled = false;
        const cal_stride: usize = @intCast(1 + r);
        if (lanes.len > max_lanes or cal_stride > abi_max_round) return error.Inkling2DraftRound;
        for (lanes, 0..) |lane, i| {
            calib_buf[i * cal_stride + 0] = lane.calib_slope;
            for (0..@intCast(r)) |p| calib_buf[i * cal_stride + 1 + p] = lane.calib_intercepts[@min(p, lane.calib_intercepts.len - 1)];
            if (lane.temperature > 0.0) any_sampled = true;
            temp_buf[i] = lane.temperature;
            seed_buf[i * 2 + 0] = @truncate(lane.seed);
            seed_buf[i * 2 + 1] = @truncate(lane.seed >> 32);
            const cn: usize = @min(lane.copy.len, max_copy);
            if (cn > 0) any_copy = true;
            copy_len_buf[i] = @intCast(cn);
            copy_rate_buf[i] = lane.copy_rate;
            for (0..cn) |j| copy_ids_buf[i * max_copy + j] = @intCast(lane.copy[j]);
            if (cn < max_copy) {
                @memset(copy_ids_buf[i * max_copy + cn .. (i + 1) * max_copy], 0);
            }
        }

        const n_stops: usize = @min(stops.len, 16);
        const copy_ids_arr = if (!any_copy and lanes.len == 1 and d.zero_copy_ids_1.ctx != null)
            d.zero_copy_ids_1
        else if (!any_copy and d.zero_copy_ids.ctx != null)
            try g.sliceAxis(d.zero_copy_ids, 0, 0, b)
        else
            try g.fromSlice(i32, copy_ids_buf[0 .. lanes.len * max_copy], &.{ b, max_copy });

        const copy_len_arr = if (!any_copy and lanes.len == 1 and d.zero_copy_len_1.ctx != null)
            d.zero_copy_len_1
        else if (!any_copy and d.zero_i32_lanes.ctx != null)
            try g.sliceAxis(d.zero_i32_lanes, 0, 0, b)
        else
            try g.fromSlice(i32, copy_len_buf[0..lanes.len], &.{b});

        const copy_rate_arr = if (!any_copy and lanes.len == 1 and d.zero_copy_rate_1.ctx != null)
            d.zero_copy_rate_1
        else if (!any_copy and d.zero_f32_lanes.ctx != null)
            try g.sliceAxis(d.zero_f32_lanes, 0, 0, b)
        else
            try g.fromSlice(f32, copy_rate_buf[0..lanes.len], &.{b});

        const temp_arr = if (!any_sampled and lanes.len == 1 and d.zero_copy_rate_1.ctx != null)
            d.zero_copy_rate_1
        else if (!any_sampled and d.zero_f32_lanes.ctx != null)
            try g.sliceAxis(d.zero_f32_lanes, 0, 0, b)
        else
            try g.fromSlice(f32, temp_buf[0..lanes.len], &.{b});

        const seed_arr = if (!any_sampled and lanes.len == 1 and d.zero_seeds_1.ctx != null)
            d.zero_seeds_1
        else if (!any_sampled and d.zero_seeds.ctx != null)
            try g.sliceAxis(d.zero_seeds, 0, 0, b)
        else
            try g.fromSlice(u32, seed_buf[0 .. lanes.len * 2], &.{ b, 2 });

        const stops_arr = if (n_stops == 0 and d.neg1_stops.ctx != null)
            d.neg1_stops
        else blk_stops: {
            var stop_buf: [16]i32 = undefined;
            if (n_stops < stop_buf.len) @memset(stop_buf[n_stops..], -1);
            for (stops[0..n_stops], stop_buf[0..n_stops]) |sid, *dst| dst.* = @intCast(sid);
            break :blk_stops try g.fromSlice(i32, &stop_buf, &.{@intCast(stop_buf.len)});
        };

        const params_arr = if (n_stops == 0 and max_children == 4 and d.params_0_4.ctx != null)
            d.params_0_4
        else if (n_stops == 0 and max_children == 8 and d.params_0_8.ctx != null)
            d.params_0_8
        else
            try g.fromSlice(i32, &.{ @intCast(n_stops), max_children, w }, &.{3});

        // DFLASH_TREE_SIMD: one SIMD group a lane (a lane's candidates on its threads), where the top-k fits a SIMD group.
        const simd_lv = registry.take(.DFLASH_TREE_SIMD);
        const use_simd = if (simd_lv) |lv| blk_simd: {
            if (k > 32) {
                lv.refused("the draft's top-k is past a SIMD group's 32 lanes");
                break :blk_simd false;
            }
            if (!mlx.streamIsGpu(g.s) or !kernels.enabled()) {
                lv.refused("a CPU stream or the step kernels off");
                break :blk_simd false;
            }
            break :blk_simd true;
        } else false;
        const tree = try kernels.launchGrid(g, if (use_simd) &dflash_tree_simd_kernel else &dflash_tree_kernel, &.{
            prep.t1_arr,
            prep.cands,
            prep.probs,
            try g.fromSlice(f32, calib_buf[0 .. lanes.len * cal_stride], &.{ b, 1 + r }),
            temp_arr,
            seed_arr,
            copy_ids_arr,
            copy_len_arr,
            copy_rate_arr,
            stops_arr,
            params_arr,
        }, 6, .{
            .{ .shape = &.{ b, w }, .dtype = .int32 },
            .{ .shape = &.{ b, w }, .dtype = .int32 },
            .{ .shape = &.{ b * w, 2 }, .dtype = .int32 },
            .{ .shape = &.{ b, w, k }, .dtype = .float32 },
            .{ .shape = &.{ b, w, 4 }, .dtype = .uint8 },
            .{ .shape = &.{ b, w }, .dtype = .float32 },
        }, .{ if (use_simd) b * 32 else b, 1, 1 }, .{ if (use_simd) 32 else 1, 1, 1 }, &.{
            .{ "W", .{ .int = w } },
            .{ "R", .{ .int = r } },
            .{ "K", .{ .int = k } },
            .{ "MAX_COPY", .{ .int = max_copy } },
            .{ "TREE_OPT", .{ .int = registry.fixed(.TREE_OPT) } },
        });
        return .{
            .tokens = tree[0],
            .parent = tree[1],
            .tmeta = tree[2],
            .cands = prep.cands,
            .next_q = tree[3],
            .draws = tree[4],
            .scores = tree[5],
            .w = w,
            .r = r,
            .k = k,
        };
    }

    const DraftProfTimes = struct { t_head0: u64 = 0, t_sel0: u64 = 0 };

    fn draftPrepBatchInner(
        d: *const Drafter,
        g: *Graph,
        lanes: []const PrepLane,
        head: *const layers_mod.HeadWeight,
        vocab: c_int,
        w: c_int,
        prof: ?*DraftProfTimes,
    ) !DraftPrep {
        const block: c_int = @intCast(d.cfg.block);
        const count = lanes.len;
        if (count == 0 or count > max_lanes) return error.Inkling2DraftRound;
        var fwd = draftFwd(block * @as(c_int, @intCast(count)), count, false);
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        var anchors: [max_lanes]Array = undefined;
        var lane_in: [max_lanes]BlockLane = undefined;
        var t1s: [max_lanes]u32 = undefined;
        for (lanes, 0..) |lane, j| {
            anchors[j] = lane.anchor;
            lane_in[j] = .{ .taps = lane.taps, .position = lane.position, .cache = lane.cache };
            t1s[j] = lane.t1;
        }
        const noise = try d.blockNoise(g, anchors[0..count]);
        const rows_all = try d.blockRowsBatch(g, noise, lane_in[0..count]);
        for (lanes) |lane| if (lane.cache) |cc| {
            cc.end = @intCast(lane.position);
        };
        const r: c_int = @min(block - 1, @max(@as(c_int, 1), w - 1));
        const rows = try g.sliceAxis(rows_all, 1, 1, 1 + r);
        if (prof) |p| {
            kernels.ForwardProfile.syncEval(&.{rows});
            p.t_head0 = kernels.ForwardProfile.nowNs();
        } else if (registry.fixedOn(.FLUSH_DRAFT_MID)) {
            try ops.asyncMany(&.{rows});
        }
        var row_shared = try d.headAndSelSharedAct(g, head, rows);
        defer row_shared.deinit();
        const logits = try d.headLogitsWithShared(g, head, rows, row_shared);
        if (prof) |p| {
            kernels.ForwardProfile.syncEval(&.{logits});
            p.t_sel0 = kernels.ForwardProfile.nowNs();
        }
        return d.computeDraftPrepWithShared(g, t1s[0..count], rows, logits, vocab, w, row_shared);
    }

    /// Runs the 5-layer DFlash2 block forward + head logits + top-k edge scores into `DraftPrep` (deferring tree build).
    pub fn draftPrepBatch(
        d: *const Drafter,
        g: *Graph,
        lanes: []const PrepLane,
        head: *const layers_mod.HeadWeight,
        vocab: c_int,
        w: c_int,
    ) !DraftPrep {
        return d.draftPrepBatchInner(g, lanes, head, vocab, w, null);
    }

    /// Builds the `B`-lane `w`-row draft tree on GPU from block rows `[B, R, hidden]` and raw logits `[B, R, >= vocab]`.
    pub fn buildTreeFromLogits(
        d: *const Drafter,
        g: *Graph,
        lanes: []const TreeLane,
        rows: Array,
        logits: Array,
        vocab: c_int,
        w: c_int,
        max_children: c_int,
        stops: []const u32,
    ) !TreeBlock {
        return d.buildTreeFromLogitsWithShared(g, lanes, rows, logits, vocab, w, max_children, stops, .none);
    }

    fn buildTreeFromLogitsWithShared(
        d: *const Drafter,
        g: *Graph,
        lanes: []const TreeLane,
        rows: Array,
        logits: Array,
        vocab: c_int,
        w: c_int,
        max_children: c_int,
        stops: []const u32,
        shared_sel: SharedRfAct,
    ) !TreeBlock {
        if (lanes.len == 0 or lanes.len > max_lanes) return error.Inkling2DraftRound;
        var t1s: [max_lanes]u32 = undefined;
        for (lanes, 0..) |lane, i| t1s[i] = lane.t1;
        const prep = try d.computeDraftPrepWithShared(g, t1s[0..lanes.len], rows, logits, vocab, w, shared_sel);
        return d.finishTreeFromPrep(g, prep, lanes, max_children, stops);
    }

    /// Runs the 5-layer DFlash2 block forward for `lanes` and builds each lane's `w`-row draft tree on GPU with zero
    /// mid-round syncs and no `[B, R, V]` dense probability materialization.
    pub fn draftTreeBatch(
        d: *const Drafter,
        g: *Graph,
        lanes: []const TreeLane,
        head: *const layers_mod.HeadWeight,
        vocab: c_int,
        w: c_int,
        max_children: c_int,
        stops: []const u32,
    ) !TreeBlock {
        const do_prof = kernels.profileEnabled() and prof_df_prints < 6;
        const t0 = if (do_prof) kernels.ForwardProfile.nowNs() else 0;
        const count = lanes.len;
        if (count == 0 or count > max_lanes) return error.Inkling2DraftRound;
        var prep_lanes: [max_lanes]PrepLane = undefined;
        for (lanes, 0..) |lane, j| {
            prep_lanes[j] = .{ .t1 = lane.t1, .anchor = lane.anchor, .taps = lane.taps, .position = lane.position, .cache = lane.cache };
        }
        var prof_times: DraftProfTimes = .{};
        const prep = try d.draftPrepBatchInner(g, prep_lanes[0..count], head, vocab, w, if (do_prof) &prof_times else null);
        const tb = try d.finishTreeFromPrep(g, prep, lanes, max_children, stops);
        if (do_prof) {
            kernels.ForwardProfile.syncEval(&.{ tb.tokens, tb.scores });
            const t_end = kernels.ForwardProfile.nowNs();
            log.info("[HINT8_PROF_DFLASH] draft_total={d:.2}ms (layers={d:.2}ms lm_head={d:.2}ms sel={d:.2}ms kind=tree lanes={d} rows={d})\n", .{
                @as(f64, @floatFromInt(t_end - t0)) / 1e6,
                @as(f64, @floatFromInt(prof_times.t_head0 - t0)) / 1e6,
                @as(f64, @floatFromInt(prof_times.t_sel0 - prof_times.t_head0)) / 1e6,
                @as(f64, @floatFromInt(t_end - prof_times.t_sel0)) / 1e6,
                count,
                prep.r,
            });
            prof_df_prints += 1;
        }
        return tb;
    }
};

const abi_max_round = @import("mlx_serve").abi.plugin.max_round_tokens;


/// The slots of a ring that holds `n` context rows, at most `keep`: a power of two from 128 up, so a short context holds
/// little, and the ring is rebuilt the few times it grows.
pub fn ringSlots(n: c_int, keep: c_int) c_int {
    return @min(keep, std.math.ceilPowerOfTwoAssert(u32, @intCast(@max(n, 128))));
}

/// `rows` `[1, heads, m, hd]` written into the ring `buf` `[1, heads, slots, hd]` from slot `start` on, wrapping.
fn ringWrite(g: *Graph, buf: Array, rows: Array, start: c_int) !Array {
    const sh = ops.shape(buf);
    const m = ops.shape(rows)[2];
    const head = @min(m, sh[2] - start);
    var out = try g.sliceUpdate(buf, if (head == m) rows else try g.sliceAxis(rows, 2, 0, head), &.{ 0, 0, start, 0 }, &.{ sh[0], sh[1], start + head, sh[3] });
    if (head < m) out = try g.sliceUpdate(out, try g.sliceAxis(rows, 2, head, m), &.{ 0, 0, 0, 0 }, &.{ sh[0], sh[1], m - head, sh[3] });
    return out;
}

/// The lanes one batched pass of the drafter carries.
pub const max_lanes = 16;

/// The threadgroups a `dflash_attn` launch aims for, and its fewest keys a split.
const attn_groups = 512;
const attn_keys = 32;

/// A lane's keys a split in a launch of `nl` lanes over `hkv` KV heads, the lane holding `keys`: enough splits that the
/// launch fills the GPU, whole 16-key tiles, at least `attn_keys`; its own keys and the lane count set them, so its rows
/// do not move with its neighbours'.
pub fn keysPerSplit(nl: c_int, hkv: c_int, keys: c_int) c_int {
    const want = @divTrunc(attn_groups + nl * hkv - 1, nl * hkv);
    return @max(attn_keys, @divTrunc(@divTrunc(keys + want - 1, want) + 15, 16) * 16);
}

fn packAttnInputs(q: Array, kb: Array, vb: Array, rings: []const Array, meta: Array, scale: Array) [5 + max_lanes]Array {
    var inputs: [5 + max_lanes]Array = undefined;
    inputs[0] = q;
    inputs[1] = kb;
    inputs[2] = vb;
    // Every lane input is bound; past the lanes they repeat the first, unread.
    for (inputs[3..][0..max_lanes], 0..) |*x, j| x.* = rings[if (j < rings.len) j else 0];
    inputs[3 + max_lanes] = meta;
    inputs[4 + max_lanes] = scale;
    return inputs;
}

/// One `dflash_attn` launch: the block rows `q` `[NL, HQ, B, D]` of NL lanes over each lane's ring (`rings`) and its
/// block's own keys and values `kb`, `vb` `[NL, HKV, B, D]`, as `meta` `[NL, 4]` (position, context rows, ring slots,
/// keys a split) lays them out in `splits` splits: each row's unnormalised sums `[splits, NL * B * HQ, D]` and its max
/// and sum `[splits, NL * B * HQ, 2]` f32, which `kernels.splitJoin` joins.
pub fn attnParts(g: *Graph, q: Array, kb: Array, vb: Array, rings: []const Array, meta: Array, scale: Array, splits: c_int, window: u32) ![2]Array {
    const sh = ops.shape(q);
    const hq = sh[1];
    const block = sh[2];
    const hd = sh[3];
    const hkv = ops.shape(kb)[1];
    const inputs = packAttnInputs(q, kb, vb, rings, meta, scale);
    return kernels.launchGrid(g, &dflash_attn_kernel, &inputs, 2, .{
        .{ .shape = &.{ splits, sh[0] * block * hq, hd }, .dtype = .float32 },
        .{ .shape = &.{ splits, sh[0] * block * hq, 2 }, .dtype = .float32 },
    }, .{ splits * 32 * @divExact(hq, hkv), hkv, sh[0] }, .{ 32 * @divExact(hq, hkv), 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(q) } }, .{ "D", .{ .int = hd } },     .{ "HQ", .{ .int = hq } },
        .{ "HKV", .{ .int = hkv } },          .{ "B", .{ .int = block } }, .{ "WINDOW", .{ .int = @intCast(window) } },
    });
}

/// Single-split `dflash_attn` launch (`DIRECT == 1`): normalizes directly into `[NL, B, HQ * D]` in `q`'s dtype,
/// bypassing `PART`/`ML` and `kernels.splitJoin`.
pub fn attnDirect(g: *Graph, q: Array, kb: Array, vb: Array, rings: []const Array, meta: Array, scale: Array, window: u32) !Array {
    const sh = ops.shape(q);
    const hq = sh[1];
    const block = sh[2];
    const hd = sh[3];
    const hkv = ops.shape(kb)[1];
    const dt = ops.dtype(q);
    const inputs = packAttnInputs(q, kb, vb, rings, meta, scale);
    return (try kernels.launchGrid(g, &dflash_attn_direct_kernel, &inputs, 1, .{
        .{ .shape = &.{ sh[0], block, hq * hd }, .dtype = dt },
    }, .{ 32 * @divExact(hq, hkv), hkv, sh[0] }, .{ 32 * @divExact(hq, hkv), 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "D", .{ .int = hd } },     .{ "HQ", .{ .int = hq } },
        .{ "HKV", .{ .int = hkv } }, .{ "B", .{ .int = block } }, .{ "WINDOW", .{ .int = @intCast(window) } },
    }))[0];
}

/// The block rows past which a draft reads the trunk's dense head (`Drafter.headFor`).
pub const dense_head_rows = 16;
/// The rows one call through a quantized head takes (`Drafter.headLogits`).
const head_rows = 16;

// ── tests ──

const testing = std.testing;

// Bar: a draft of a few rows reads its own head copy, one of many rows the trunk's dense head where the tensor unit is.
test "gpu-h8: dflash2: many block rows read the trunk's dense head, a few the draft's copy" {
    try kernels.gpuTestStart();
    var d: Drafter = .{ .cfg = undefined, .hidden = 0, .s = undefined, .head = .{} };
    const trunk: Linear = .{};
    try testing.expectEqual(&d.head.?, d.headFor(&trunk, dense_head_rows));
    try testing.expectEqual(if (device.naxAvailable()) &trunk else &d.head.?, d.headFor(&trunk, dense_head_rows + 1));
    d.head = null;
    try testing.expectEqual(&trunk, d.headFor(&trunk, 1));
}

fn cpu() mlx.mlx_stream {
    return mlx.mlx_default_cpu_stream_new();
}

fn host(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    const data = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return data[0..mlx.mlx_array_size(f)];
}

/// A drafter of `layers` random f32 layers (hidden 32, 2 heads of 16 over one KV head, block 4) on `g`'s stream; layer 0
/// runs the joined projections, the others the separate ones.
fn tinyDrafter(g: *Graph, layers: []Layer, window: u32, seed: u64) !Drafter {
    const H = 32;
    const hd = 16;
    const inter = 32;
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const rand = struct {
        fn make(gr: *Graph, r: std.Random, sh: []const c_int, sc: f32) !Array {
            var n: usize = 1;
            for (sh) |x| n *= @intCast(x);
            const buf = try gpa.alloc(f32, n);
            defer gpa.free(buf);
            for (buf) |*x| x.* = r.floatNorm(f32) * sc;
            return gr.fromSlice(f32, buf, sh);
        }
    }.make;
    var d: Drafter = .{
        .cfg = .{ .layers = @intCast(layers.len), .heads = 2, .kv_heads = 1, .head_dim = hd, .intermediate = inter, .window = window, .block = 4, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 8, .rank = 4, .top_k = 4, .softcap = 30 },
        .hidden = H,
        .s = g.s,
        .layers = layers,
    };
    const lin = struct {
        fn make(gr: *Graph, r: std.Random, out: c_int, in: c_int) !DraftLinear {
            return .{ .linear = .{ .w = try rand(gr, r, &.{ out, in }, 1.0 / @sqrt(@as(f32, @floatFromInt(in)))) } };
        }
    }.make;
    for (layers, 0..) |*L, i| {
        L.* = .{
            .in_norm = try rand(g, rng, &.{H}, 0.1),
            .post_norm = try rand(g, rng, &.{H}, 0.1),
            .q_norm = try rand(g, rng, &.{hd}, 0.1),
            .k_norm = try rand(g, rng, &.{hd}, 0.1),
            .q = try lin(g, rng, 2 * hd, H),
            .k = try lin(g, rng, hd, H),
            .v = try lin(g, rng, hd, H),
            .o = try lin(g, rng, H, 2 * hd),
            .gate = try lin(g, rng, inter, H),
            .up = try lin(g, rng, inter, H),
            .down = try lin(g, rng, H, inter),
            .attn = .{ .base = try rand(g, rng, &.{ 2, 2, H }, 0.3), .proj = try lin(g, rng, 2 * 2 * 4, H) },
            .mlp = .{ .base = try rand(g, rng, &.{ 2, 2, H }, 0.3), .proj = try lin(g, rng, 2 * 2 * 4, H) },
        };
        for ([_]*Array{ &L.in_norm, &L.post_norm, &L.q_norm, &L.k_norm }) |x| x.* = try g.addScalar(x.*, 1);
        if (i == 0) {
            L.kv = .{ .linear = .{ .w = try g.concat(&.{ L.k.linear.w, L.v.linear.w }, 0) } };
            L.qkv = .{ .linear = .{ .w = try g.concat(&.{ L.q.linear.w, L.k.linear.w, L.v.linear.w }, 0) } };
            L.gate_up = .{ .linear = .{ .w = try g.concat(&.{ L.gate.linear.w, L.up.linear.w }, 0) } };
        }
    }
    d.fc = try lin(g, rng, H, 2 * H);
    d.hidden_norm = try g.addScalar(try rand(g, rng, &.{H}, 0.1), 1);
    d.norm = try g.addScalar(try rand(g, rng, &.{H}, 0.1), 1);
    return d;
}

// Bar: a lane's context ring carried over rounds (growing through its sizes to the window, sliding past it, wrapping
// its slots, rebuilt after a jump) drafts what a fresh projection of the same taps does, and is written in place.
test "gpu-h8: dflash2: a carried context ring is written in place and drafts what a fresh one does" {
    try kernels.gpuTestStart();
    const s = cpu();
    defer _ = mlx.mlx_stream_free(s);
    // Buffers earlier tests left in MLX's cache, of the ring's size, would otherwise take its place (a full suite's order).
    _ = mlx.mlx_clear_cache();
    var g0 = Graph.init(testing.allocator, s);
    defer g0.deinit();
    var layers: [2]Layer = undefined;
    const d = try tinyDrafter(&g0, &layers, 300, 41);
    var prng = std.Random.DefaultPrng.init(42);
    const T = 420;
    const all_host = try testing.allocator.alloc(f32, T * 64);
    defer testing.allocator.free(all_host);
    for (all_host) |*x| x.* = prng.random().floatNorm(f32);
    const all = try g0.fromSlice(f32, all_host, &.{ 1, T, 64 });
    const noise_host = try testing.allocator.alloc(f32, 4 * 32);
    defer testing.allocator.free(noise_host);
    for (noise_host) |*x| x.* = prng.random().floatNorm(f32);
    const noise = try g0.fromSlice(f32, noise_host, &.{ 1, 4, 32 });
    // (position, ring rows): growing a few rows a round and by a long run, through 128 and 256 slots to the window's
    // 299, sliding and wrapping, a jump past the ring onto a short one, regrowing.
    const rounds = [_][2]c_int{ .{ 5, 5 }, .{ 8, 8 }, .{ 120, 120 }, .{ 127, 127 }, .{ 130, 130 }, .{ 255, 255 }, .{ 258, 258 }, .{ 300, 299 }, .{ 303, 299 }, .{ 307, 299 }, .{ 350, 299 }, .{ 400, 6 }, .{ 403, 9 } };
    var carried: bundled.ContextKv = .{};
    defer carried.release();
    var where: usize = 0;
    var slots: c_int = 0;
    for (rounds) |rd| {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const ring = try g.sliceAxis(all, 1, rd[0] - rd[1], rd[0]);
        const got = try d.blockRows(&g, noise, ring, rd[0], &carried);
        carried.end = @intCast(rd[0]);
        const want = try d.blockRows(&g, noise, ring, rd[0], null);
        const x = try host(&g, got);
        const y = try host(&g, want);
        for (x, y) |u, v| try testing.expectApproxEqAbs(v, u, 1e-4 * @max(1, @abs(v)));
        const at = @intFromPtr(mlx.mlx_array_data_float32(carried.k[0]).?);
        if (ops.shape(carried.k[0])[2] == slots) try testing.expectEqual(where, at);
        where = at;
        slots = ops.shape(carried.k[0])[2];
    }
}

// Bar: on the GPU the draft attention kernel (`dflash_attn`, joined by `relcomb`) reads each lane's ring and its block's
// keys as the op chain does (MLX's attention under the ring mask): full and short rings of their own sizes, wrapped
// slots, several splits, 1 to 10 lanes, in bf16, f16 and f32.
test "gpu-h8: dflash2: the draft attention kernel reads each lane's ring as the op chain does" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    // DFLASH_DIRECT's gate is a drafter round's (a step beside a drafter): the draft attention runs in a step's record
    // (a lever with a per-call gate is taken only in a forward).
    var fwd: registry.Fwd = .{ .phase = .step, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xd2a7);
    const rng = prng.random();
    const H = 8;
    const KV = 2;
    const HD = 128;
    const B = 8;
    const W = 600;
    const keep = W - 1;
    var d: Drafter = .{
        .cfg = .{ .layers = 1, .heads = H, .kv_heads = KV, .head_dim = HD, .intermediate = 64, .window = W, .block = B, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 16, .top_k = 16, .softcap = 30 },
        .hidden = 64,
        .s = s,
    };
    const ns = [_]c_int{ keep, keep, 5, 300, keep, 1, keep, 450, keep, 12 };
    const pos = [_]c_int{ 5000, 1234, 5, 300, 640, 9, 2 * keep + 3, 450, 9999, 12 };
    const rand = struct {
        fn make(gr: *Graph, r: std.Random, sh: []const c_int, sc: f32, dt: ops.Dtype) !Array {
            var n: usize = 1;
            for (sh) |x| n *= @intCast(x);
            const buf = try gpa.alloc(f32, n);
            defer gpa.free(buf);
            for (buf) |*x| x.* = r.floatNorm(f32) * sc;
            return gr.astype(try gr.fromSlice(f32, buf, sh), dt);
        }
    }.make;
    for ([_]ops.Dtype{ .bfloat16, .float16, .float32 }) |dt| for ([_]usize{ 1, 3, ns.len }) |count| {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        d.unit = try g.ones(&.{max_lanes * B * H * HD}, .float32);
        const nl: c_int = @intCast(count);
        const q = try rand(&g, rng, &.{ nl, H, B, HD }, 1.0, dt);
        const kb = try rand(&g, rng, &.{ nl, KV, B, HD }, 1.0, dt);
        const vb = try rand(&g, rng, &.{ nl, KV, B, HD }, 1.0, dt);
        var rings: [ns.len]Array = undefined;
        for (rings[0..count], ns[0..count]) |*r, n| r.* = try rand(&g, rng, &.{ 1, 2 * KV, ringSlots(n, keep), HD }, 1.0, dt);
        const plan = try d.plan(&g, dt, pos[0..count], ns[0..count]);
        try testing.expect(plan.splits > 0);
        const got = try host(&g, try d.attendKernel(&g, q, kb, vb, rings[0..count], &plan));
        const want = try host(&g, try d.attendChain(&g, q, kb, vb, rings[0..count], pos[0..count], ns[0..count]));
        try testing.expectEqual(want.len, got.len);
        const tol: f32 = if (dt == .float32) 2e-3 else 3e-2;
        for (got, want) |u, v| try testing.expectApproxEqAbs(v, u, tol);
    };
}

test "gpu-h8: dflash2: DIRECT=1 attention matches DIRECT=0 + splitJoin across shapes and dtypes" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    // DFLASH_DIRECT's gate is a drafter round's (a step beside a drafter): the draft attention runs in a step's record
    // (a lever with a per-call gate is taken only in a forward).
    var fwd: registry.Fwd = .{ .phase = .step, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xd14c);
    const rng = prng.random();
    const H: c_int = 8;
    const KV: c_int = 2;
    const HD: c_int = 128;
    const W: u32 = 128;
    const keep: c_int = @intCast(W - 1);
    const rand = struct {
        fn make(gr: *Graph, r: std.Random, sh: []const c_int, sc: f32, dt: ops.Dtype) !Array {
            var n: usize = 1;
            for (sh) |x| n *= @intCast(x);
            const buf = try gpa.alloc(f32, n);
            defer gpa.free(buf);
            for (buf) |*x| x.* = r.floatNorm(f32) * sc;
            return gr.astype(try gr.fromSlice(f32, buf, sh), dt);
        }
    }.make;

    registry.testBool(.DFLASH_DIRECT, false);
    try testing.expect(registry.take(.DFLASH_DIRECT) == null);
    registry.testBool(.DFLASH_DIRECT, true);
    try testing.expect(registry.take(.DFLASH_DIRECT) != null);

    const ns_all = [_]c_int{ 0, 5, 16, 120, 250, 3, 64, 19 };
    const pos_all = [_]c_int{ 0, 5, 144, 500, 999, 130, 64, 275 };

    for ([_]ops.Dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const tol: f32 = switch (dt) {
            .float32 => 1e-5,
            .float16 => 4e-3,
            else => 2e-2,
        };
        for ([_]c_int{ 1, 4, 8 }) |B| {
            for ([_]usize{ 1, 3, 8 }) |count| {
                var g = Graph.init(testing.allocator, s);
                defer g.deinit();
                const nl: c_int = @intCast(count);
                const q = try rand(&g, rng, &.{ nl, H, B, HD }, 1.0, dt);
                const kb = try rand(&g, rng, &.{ nl, KV, B, HD }, 1.0, dt);
                const vb = try rand(&g, rng, &.{ nl, KV, B, HD }, 1.0, dt);
                var rings: [ns_all.len]Array = undefined;
                var meta_buf: [4 * ns_all.len]i32 = undefined;
                for (0..count) |j| {
                    const n = ns_all[j];
                    const slots = ringSlots(n, keep);
                    rings[j] = try rand(&g, rng, &.{ 1, 2 * KV, slots, HD }, 1.0, dt);
                    const kps = @divTrunc(n + B + 15, 16) * 16;
                    meta_buf[4 * j ..][0..4].* = .{ pos_all[j], n, slots, @max(@as(c_int, 16), kps) };
                }
                const meta = try g.fromSlice(i32, meta_buf[0 .. 4 * count], &.{ nl, 4 });
                const scale = try g.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(HD))), .float32);
                const unit = try g.ones(&.{nl * B * H * HD}, .float32);

                const got_direct = try attnDirect(&g, q, kb, vb, rings[0..count], meta, scale, W);
                const parts = try attnParts(&g, q, kb, vb, rings[0..count], meta, scale, 1, W);
                const ref_joined = try g.reshape(try kernels.splitJoin(&g, parts, unit, nl * B, dt), &.{ nl, B, H * HD });

                const got = try host(&g, got_direct);
                const want = try host(&g, ref_joined);
                try testing.expectEqual(want.len, got.len);
                for (got, want) |u, v| try testing.expectApproxEqAbs(v, u, tol);
            }
        }

        // Dispatch path through Drafter.plan + Drafter.attendKernel when splits == 1.
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const B_sp: c_int = 8;
        var d: Drafter = .{
            .cfg = .{ .layers = 1, .heads = H, .kv_heads = KV, .head_dim = HD, .intermediate = 64, .window = W, .block = B_sp, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 16, .top_k = 16, .softcap = 30 },
            .hidden = 64,
            .s = s,
        };
        d.unit = try g.ones(&.{max_lanes * B_sp * H * HD}, .float32);
        const sp_ns = [_]c_int{ 5, 16, 20 };
        const sp_pos = [_]c_int{ 5, 144, 200 };
        const q = try rand(&g, rng, &.{ sp_ns.len, H, B_sp, HD }, 1.0, dt);
        const kb = try rand(&g, rng, &.{ sp_ns.len, KV, B_sp, HD }, 1.0, dt);
        const vb = try rand(&g, rng, &.{ sp_ns.len, KV, B_sp, HD }, 1.0, dt);
        var rings: [sp_ns.len]Array = undefined;
        for (&rings, sp_ns) |*r, n| r.* = try rand(&g, rng, &.{ 1, 2 * KV, ringSlots(n, keep), HD }, 1.0, dt);

        registry.testBool(.DFLASH_DIRECT, false);
        const p0 = try d.plan(&g, dt, &sp_pos, &sp_ns);
        try testing.expectEqual(@as(c_int, 1), p0.splits);
        const out0 = try host(&g, try d.attendKernel(&g, q, kb, vb, &rings, &p0));

        registry.testBool(.DFLASH_DIRECT, true);
        const p1 = try d.plan(&g, dt, &sp_pos, &sp_ns);
        try testing.expectEqual(@as(c_int, 1), p1.splits);
        try testing.expect(p1.unit.ctx == null);
        const out1 = try host(&g, try d.attendKernel(&g, q, kb, vb, &rings, &p1));

        try testing.expectEqual(out0.len, out1.len);
        for (out1, out0) |u, v| try testing.expectApproxEqAbs(v, u, tol);
    }
}

// Bar: the grouped dynamic convolution is, per group of channels and per tap, the base plus the dynamic kernel times
// the row that many rows back (zeros before the first), a row's own tap first.
test "gpu-h8: dflash2: a grouped dynamic convolution sums each tap's kernel over the shifted rows" {
    try kernels.gpuTestStart();
    const s = cpu();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const L = 5;
    const H = 4;
    const gs = 2;
    var hidden: [L * H]f32 = undefined;
    for (&hidden, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) * 0.5 - 1;
    var dyn: [L * 2 * 2]f32 = undefined; // [L, taps, groups]
    for (&dyn, 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 3) % 5)) * 0.25 - 0.4;
    const base = [_]f32{ 1, 2, 3, 4, 0.5, -1, 0.25, 2 }; // [taps, H]
    const got = try host(&g, try groupedConv(&g, try g.fromSlice(f32, &hidden, &.{ 1, L, H }), try g.fromSlice(f32, &dyn, &.{ 1, L, 2, 2 }), try g.fromSlice(f32, &base, &.{ 2, H }), gs));
    for (0..L) |l| for (0..H) |c| {
        var want: f32 = 0;
        for (0..2) |t| {
            if (l < t) continue;
            const x = hidden[(l - t) * H + c];
            want += base[t * H + c] * x + dyn[(l * 2 + t) * 2 + c / gs] * x;
        }
        try testing.expectApproxEqAbs(want, got[l * H + c], 1e-5);
    };
}

// Bar: the selector chains a path over each row's top candidates: a candidate scores its logit plus an edge from the
// token before it, capped after the sum; the path's first predecessor is the committed token.
test "gpu-h8: dflash2: the selector chains each row's best candidate off the token before it" {
    try kernels.gpuTestStart();
    const s = cpu();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const V = 24;
    const R = 4;
    const H = 6;
    const K = 3;
    var d: Drafter = .{ .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .intermediate = 2, .window = 16, .block = R + 1, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 2, .rank = R, .top_k = K, .softcap = 5 }, .hidden = H, .s = s };
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var pred: [V * R]f32 = undefined;
    var succ: [V * R]f32 = undefined;
    var sel: [R * H]f32 = undefined;
    var rows: [R * H]f32 = undefined;
    var logits: [R * V]f32 = undefined;
    for (&pred) |*x| x.* = rng.floatNorm(f32);
    for (&succ) |*x| x.* = rng.floatNorm(f32);
    for (&sel) |*x| x.* = rng.floatNorm(f32);
    for (&rows) |*x| x.* = rng.floatNorm(f32);
    for (&logits, 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 7919) % 101)) * 0.07 + rng.floatNorm(f32) * 0.001;
    d.pred = try g.fromSlice(f32, &pred, &.{ V, R });
    d.succ = try g.fromSlice(f32, &succ, &.{ V, R });
    d.sel = .{ .linear = .{ .w = try g.fromSlice(f32, &sel, &.{ R, H }) } };
    const t1: i32 = 5;
    const t1_a = try g.fromSlice(i32, &.{t1}, &.{1});
    const rows_a = try g.fromSlice(f32, &rows, &.{ 1, R, H });
    const logits_a = try g.fromSlice(f32, &logits, &.{ 1, R, V });
    const block = try d.pick(&g, t1_a, rows_a, logits_a, null);
    try ops.evalMany(&.{ block.tokens, block.confidence });
    const got = mlx.mlx_array_data_int32(block.tokens).?[0..R];
    var prev: usize = @intCast(t1);
    for (0..R) |r| {
        // The row's top K by logit, then the best of them by logit + edge.
        var ids: [K]usize = undefined;
        var taken: [V]bool = @splat(false);
        for (&ids) |*id| {
            var best: usize = V;
            for (0..V) |v| if (!taken[v] and (best == V or logits[r * V + v] > logits[r * V + best])) {
                best = v;
            };
            taken[best] = true;
            id.* = best;
        }
        var best_id: usize = 0;
        var best_score: f32 = -std.math.inf(f32);
        for (ids) |id| {
            var edge: f32 = 0;
            for (0..R) |c| {
                var proj: f32 = 0;
                for (0..H) |h| proj += sel[c * H + h] * rows[r * H + h];
                edge += pred[prev * R + c] * proj * succ[id * R + c];
            }
            const score = logits[r * V + id] + edge;
            if (score > best_score) {
                best_score = score;
                best_id = id;
            }
        }
        try testing.expectEqual(@as(i32, @intCast(best_id)), got[r]);
        prev = best_id;
    }
    const sure = mlx.mlx_array_data_float32(block.confidence).?[0..R];
    for (sure) |x| try testing.expect(x > 1.0 / @as(f32, K) - 1e-6 and x <= 1.0);
}

// Bar: on the published weights (`INKLING2_DFLASH2_DIR`) and the reference's outputs (`INKLING2_DFLASH2_FIXTURES`), the
// block rows after the final norm agree with z-lab's MLX model (cosine and scale) on a short context and on one past the
// window, where the ring's oldest keys fall out of a later row's reach, and the selector chains the reference's path.
test "gpu-h8: dflash2: the published draft's block rows and selector path match the reference" {
    try kernels.gpuTestStart();
    const dir = registry.fixture(.INKLING2_DFLASH2_DIR) orelse return error.SkipZigTest;
    const fixtures = registry.fixture(.INKLING2_DFLASH2_FIXTURES) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const json = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/config.json", .{dir}), a, .limited(1 << 20));
    const cfg = config.readDflash2(json, 2304, 48) orelse return error.TestUnexpectedResult;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const d = try Drafter.load(dir, cfg, 2304, null, s, 0, false);
    defer d.deinit();
    var fx = try wload.loadWeightsSingleFile(gpa, fixtures);
    defer fx.deinit();
    var g = Graph.init(gpa, s);
    defer g.deinit();
    const cases = [_]struct { name: []const u8, rows: c_int, first: c_int }{ .{ .name = "short", .rows = 40, .first = 100 }, .{ .name = "long", .rows = 2100, .first = 5000 } };
    for (cases) |c| {
        var buf: [32]u8 = undefined;
        const noise = fx.get(try std.fmt.bufPrint(&buf, "{s}.noise", .{c.name})).?;
        const taps = fx.get(try std.fmt.bufPrint(&buf, "{s}.taps", .{c.name})).?;
        const want = fx.get(try std.fmt.bufPrint(&buf, "{s}.hidden", .{c.name})).?;
        // The ring keeps the newest `window - 1` rows; the reference drops the older ones itself.
        const keep: c_int = @intCast(cfg.window - 1);
        const ring = try g.sliceAxis(taps, 1, @max(0, c.rows - keep), c.rows);
        const got = try d.blockRows(&g, noise, ring, c.first + c.rows, null);
        const x = try host(&g, got);
        const y = try host(&g, want);
        try testing.expectEqual(y.len, x.len);
        var dot: f64 = 0;
        var xx: f64 = 0;
        var yy: f64 = 0;
        for (x, y) |u, v| {
            dot += @as(f64, u) * v;
            xx += @as(f64, u) * u;
            yy += @as(f64, v) * v;
        }
        const cos = dot / @sqrt(xx * yy);
        const rms_ratio = @sqrt(xx / yy);
        std.debug.print("dflash2 {s}: cos {d:.6} rms ratio {d:.4}\n", .{ c.name, cos, rms_ratio });
        try testing.expect(cos > 0.999);
        try testing.expect(rms_ratio > 0.99 and rms_ratio < 1.01);
    }

    // The 8-bit copies (`DFLASH_BITS` auto or 8) stay within rounding of the reference on the short context.
    {
        const d8 = try Drafter.load(dir, cfg, 2304, null, s, 8, false);
        defer d8.deinit();
        const taps = fx.get("short.taps").?;
        const got = try d8.blockRows(&g, fx.get("short.noise").?, taps, 140, null);
        const x = try host(&g, got);
        const y = try host(&g, fx.get("short.hidden").?);
        var dot: f64 = 0;
        var xx: f64 = 0;
        var yy: f64 = 0;
        for (x, y) |u, v| {
            dot += @as(f64, u) * v;
            xx += @as(f64, u) * u;
            yy += @as(f64, v) * v;
        }
        std.debug.print("dflash2 8-bit: cos {d:.6} rms ratio {d:.4}\n", .{ dot / @sqrt(xx * yy), @sqrt(xx / yy) });
        try testing.expect(dot / @sqrt(xx * yy) > 0.995);
        try testing.expect(@sqrt(xx / yy) > 0.97 and @sqrt(xx / yy) < 1.03);
    }

    // The selector, on the reference's rows and sparse logits.
    const rows = fx.get("sel.rows").?;
    const ids = fx.get("sel.logits_ids").?;
    const vals = fx.get("sel.logits_vals").?;
    const path = fx.get("sel.path").?;
    const vocab: usize = 200058;
    const r: usize = @intCast(ops.shape(rows)[1]);
    const dense = try a.alloc(f32, r * vocab);
    @memset(dense, -10);
    const id_host = try g.astype(ids, .int32);
    try ops.eval(id_host);
    const idp = mlx.mlx_array_data_int32(id_host).?;
    const vp = try host(&g, vals);
    const per = @as(usize, @intCast(ops.shape(ids)[2]));
    for (0..r) |pos| for (0..per) |j| {
        dense[pos * vocab + @as(usize, @intCast(idp[pos * per + j]))] = vp[pos * per + j];
    };
    const block = try d.pick(&g, try g.fromSlice(i32, &.{4242}, &.{1}), rows, try g.fromSlice(f32, dense, &.{ 1, @intCast(r), @intCast(vocab) }), null);
    try ops.evalMany(&.{block.tokens});
    const got_path = mlx.mlx_array_data_int32(block.tokens).?[0..r];
    const path_i32 = try g.astype(path, .int32);
    try ops.eval(path_i32);
    const want_path = mlx.mlx_array_data_int32(path_i32).?[0..r];
    std.debug.print("dflash2 selector path {any} reference {any}\n", .{ got_path, want_path });
    try testing.expectEqualSlices(i32, want_path, got_path);
}

// Bar: on GPU, the fused grouped dynamic convolution (`dflash_conv.metal` prepare + finishAdd) matches `groupedConv` +
// residual add, and the 16-shard top-K selector (`dflash_top16_*`) matches exact sorted top-K (lowest id on ties).
test "gpu-h8: dflash2: GPU fused groupedConv and topCandidates match CPU reference" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const gs_s = mlx.gpuStream();
    var g = Graph.init(a, gs_s);
    defer g.deinit();

    var prng = std.Random.DefaultPrng.init(0xdf12);
    const rng = prng.random();
    const B: c_int = 3;
    const L: c_int = 8;
    const H: c_int = 64;
    const GS: u32 = 16;
    const KT: c_int = 2;
    const G: c_int = @divExact(H, @as(c_int, @intCast(GS)));

    const x_buf = try a.alloc(f32, @intCast(B * L * H));
    defer a.free(x_buf);
    const res_buf = try a.alloc(f32, @intCast(B * L * H));
    defer a.free(res_buf);
    const base_buf = try a.alloc(f32, @intCast(2 * KT * H));
    defer a.free(base_buf);
    const proj_buf = try a.alloc(f32, @intCast(2 * KT * G * H));
    defer a.free(proj_buf);
    for (x_buf) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (res_buf) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (base_buf) |*v| v.* = rng.floatNorm(f32) * 0.3;
    for (proj_buf) |*v| v.* = rng.floatNorm(f32) * 0.1;

    var d: Drafter = .{
        .cfg = .{ .layers = 1, .heads = 2, .kv_heads = 1, .head_dim = 32, .intermediate = 64, .window = 16, .block = L, .mask_id = 0, .tap_count = 2, .conv_kernel = @intCast(KT), .conv_group = GS, .rank = 16, .top_k = 16, .softcap = 30 },
        .hidden = @intCast(H),
        .s = gs_s,
    };
    const conv: Conv = .{
        .base = try g.astype(try g.fromSlice(f32, base_buf, &.{ 2, KT, H }), .bfloat16),
        .proj = .{ .linear = .{ .w = try g.astype(try g.fromSlice(f32, proj_buf, &.{ 2 * KT * G, H }), .bfloat16) } },
    };
    const x_bf = try g.astype(try g.fromSlice(f32, x_buf, &.{ B, L, H }), .bfloat16);
    const res_bf = try g.astype(try g.fromSlice(f32, res_buf, &.{ B, L, H }), .bfloat16);

    const prep = try d.prepare(&g, &conv, x_bf);
    const got_fin = try d.finishAdd(&g, &conv, prep.out, prep.kernel, res_bf);

    // Reference via groupedConv on same bf16 tensors.
    const dyn0 = try g.reshape(try g.sliceAxis(prep.kernel, 2, 0, 1), &.{ B, L, KT, G });
    const dyn1 = try g.reshape(try g.sliceAxis(prep.kernel, 2, 1, 2), &.{ B, L, KT, G });
    const base0 = try g.reshape(try g.sliceAxis(conv.base, 0, 0, 1), &.{ KT, H });
    const base1 = try g.reshape(try g.sliceAxis(conv.base, 0, 1, 2), &.{ KT, H });
    const ref_prep = try groupedConv(&g, x_bf, dyn0, base0, GS);
    const ref_fin = try g.add(res_bf, try groupedConv(&g, ref_prep, dyn1, base1, GS));

    const gp = try host(&g, prep.out);
    const rp = try host(&g, ref_prep);
    for (gp, rp) |u, v| try testing.expectApproxEqAbs(v, u, 2e-2);
    const gf = try host(&g, got_fin);
    const rf = try host(&g, ref_fin);
    for (gf, rf) |u, v| try testing.expectApproxEqAbs(v, u, 3e-2);

    // Sharded top-16 vs exact host top-16 with padding columns (STRIDE > V).
    const R_rows: usize = 7;
    const V: usize = 4096;
    const STRIDE: usize = 4200;
    const K: usize = 16;
    const l_buf = try a.alloc(f32, 2 * R_rows * STRIDE);
    defer a.free(l_buf);
    for (0..2 * R_rows) |row| {
        for (0..V) |c| l_buf[row * STRIDE + c] = @as(f32, @floatFromInt(((row * 131 + c * 7919) % 10007))) * 0.001;
        // Padding past V has larger values to verify V bound is respected.
        for (V..STRIDE) |c| l_buf[row * STRIDE + c] = 999.0;
    }
    const raw = try g.fromSlice(f32, l_buf, &.{ 2, @intCast(R_rows), @intCast(STRIDE) });
    const top = try d.topCandidates(&g, raw, @intCast(V));
    try ops.evalMany(&top);
    const got_ids = mlx.mlx_array_data_int32(top[0]).?;
    const got_vals = mlx.mlx_array_data_float32(top[1]).?;
    for (0..2 * R_rows) |row| {
        var taken = try a.alloc(bool, V);
        defer a.free(taken);
        @memset(taken, false);
        for (0..K) |m| {
            var best: usize = V;
            for (0..V) |c| {
                if (taken[c]) continue;
                const val = l_buf[row * STRIDE + c];
                if (best == V or val > l_buf[row * STRIDE + best]) best = c;
            }
            taken[best] = true;
            try testing.expectEqual(@as(i32, @intCast(best)), got_ids[row * K + m]);
            try testing.expectApproxEqAbs(l_buf[row * STRIDE + best], got_vals[row * K + m], 1e-6);
        }
    }
}

// Bar: GPU `buildTreeFromLogits` produces valid topological trees, extends greedy copy chains past R, excludes stops
// from greedy trees, and maintains exact draw-order child placement prefixes for sampled trees.
test "gpu-h8: dflash2: GPU draft tree builder builds valid greedy, copy-merged, and sampled trees" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const gs_s = mlx.gpuStream();
    var g = Graph.init(a, gs_s);
    defer g.deinit();

    const V: c_int = 128;
    const R: c_int = 7;
    const K: c_int = 16;
    const RANK: c_int = 16;
    const H: c_int = 32;
    const W: c_int = 16;
    var prng = std.Random.DefaultPrng.init(0x7ee);
    const rng = prng.random();

    const allocRand = struct {
        fn make(al: std.mem.Allocator, r: std.Random, n: usize, sc: f32) ![]f32 {
            const buf = try al.alloc(f32, n);
            for (buf) |*x| x.* = r.floatNorm(f32) * sc;
            return buf;
        }
    }.make;
    const pred_b = try allocRand(a, rng, @intCast(V * RANK), 0.3);
    defer a.free(pred_b);
    const succ_b = try allocRand(a, rng, @intCast(V * RANK), 0.3);
    defer a.free(succ_b);
    const sel_b = try allocRand(a, rng, @intCast(RANK * H), 0.2);
    defer a.free(sel_b);
    const rows_b = try allocRand(a, rng, @intCast(2 * R * H), 0.5);
    defer a.free(rows_b);
    const logits_b = try allocRand(a, rng, @intCast(2 * R * V), 2.0);
    defer a.free(logits_b);
    // Make token 2 (stop id) the highest logit on lane 0 pos 0 to prove greedy excludes stops.
    logits_b[2] = 50.0;

    var d: Drafter = .{
        .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 16, .intermediate = 32, .window = 16, .block = R + 1, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = @intCast(RANK), .top_k = @intCast(K), .softcap = 30 },
        .hidden = @intCast(H),
        .s = gs_s,
    };
    d.pred = try g.astype(try g.fromSlice(f32, pred_b, &.{ V, RANK }), .bfloat16);
    d.succ = try g.astype(try g.fromSlice(f32, succ_b, &.{ V, RANK }), .bfloat16);
    d.sel = .{ .linear = .{ .w = try g.astype(try g.fromSlice(f32, sel_b, &.{ RANK, H }), .bfloat16) } };

    const copy_seq = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
    const lanes = [_]Drafter.TreeLane{
        .{ .t1 = 5, .anchor = .{}, .taps = .{}, .position = 10, .cache = null, .temperature = 0.0, .seed = 1, .copy = &copy_seq, .copy_rate = 0.99 },
        .{ .t1 = 9, .anchor = .{}, .taps = .{}, .position = 10, .cache = null, .temperature = 0.8, .seed = 42 },
    };
    const tb = try d.buildTreeFromLogits(
        &g,
        &lanes,
        try g.astype(try g.fromSlice(f32, rows_b, &.{ 2, R, H }), .bfloat16),
        try g.astype(try g.fromSlice(f32, logits_b, &.{ 2, R, V }), .bfloat16),
        V,
        W,
        4,
        &.{2},
    );
    try ops.evalMany(&.{ tb.tokens, tb.parent, tb.tmeta, tb.cands, tb.next_q, tb.draws });
    const toks = mlx.mlx_array_data_int32(tb.tokens).?;
    const pars = mlx.mlx_array_data_int32(tb.parent).?;
    const meta = mlx.mlx_array_data_int32(tb.tmeta).?;
    const cands = mlx.mlx_array_data_int32(tb.cands).?;
    const nq = mlx.mlx_array_data_float32(tb.next_q).?;
    const draws = mlx.mlx_array_data_uint8(tb.draws).?;

    // Check topological invariants for both lanes.
    for (0..2) |b| {
        const base = b * @as(usize, @intCast(W));
        try testing.expectEqual(@as(i32, @intCast(lanes[b].t1)), toks[base]);
        try testing.expectEqual(@as(i32, -1), pars[base]);
        try testing.expectEqual(@as(i32, 0), meta[base * 2]);
        try testing.expectEqual(@as(i32, 1), meta[base * 2 + 1]);
        for (1..@intCast(W)) |r| {
            const p = pars[base + r];
            try testing.expect(p >= 0 and p < @as(i32, @intCast(r)));
            const pu: usize = @intCast(p);
            try testing.expectEqual(meta[(base + pu) * 2] + 1, meta[(base + r) * 2]);
            try testing.expectEqual(meta[(base + pu) * 2 + 1] | (@as(i32, 1) << @intCast(r)), meta[(base + r) * 2 + 1]);
            if (b == 0) try testing.expect(toks[base + r] != 2); // greedy never places stop id
        }
    }
    // Lane 0 has copy_rate = 0.99 over 12 copy tokens: verify copy chain extends past R = 7.
    var max_dep0: i32 = 0;
    for (0..@intCast(W)) |r| max_dep0 = @max(max_dep0, meta[r * 2]);
    try testing.expect(max_dep0 > R);

    // Lane 1 (sampled): verify next_q sums to 1 for expanded nodes and every placed draw slot matches a child.
    const b1: usize = @intCast(W);
    for (0..@intCast(W)) |r| {
        const dep: usize = @intCast(meta[(b1 + r) * 2]);
        if (dep < @as(usize, @intCast(R))) {
            var qsum: f32 = 0;
            for (0..@intCast(K)) |k| qsum += nq[(b1 + r) * @as(usize, @intCast(K)) + k];
            if (qsum > 0) try testing.expectApproxEqAbs(@as(f32, 1.0), qsum, 1e-4);
        }
        var ended = false;
        for (0..4) |ch| {
            const di = draws[(b1 + r) * 4 + ch];
            if (di == 255) {
                ended = true;
            } else {
                try testing.expect(!ended);
                try testing.expect(di < @as(u8, @intCast(K)));
                const expect_tok = cands[(1 * @as(usize, @intCast(R)) + dep) * @as(usize, @intCast(K)) + di];
                var found = false;
                for (r + 1..@intCast(W)) |child| {
                    if (pars[b1 + child] == @as(i32, @intCast(r)) and toks[b1 + child] == expect_tok) {
                        found = true;
                        break;
                    }
                }
                try testing.expect(found);
            }
        }
    }
}

test "gpu-h8: dflash2: TREE_OPT variants" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    const al = testing.allocator;
    const gs_s = mlx.gpuStream();
    var gr = Graph.init(al, gs_s);
    defer gr.deinit();

    const V: c_int = 128;
    const R: c_int = 7;
    const K: c_int = 16;
    const RANK: c_int = 16;
    const H: c_int = 32;
    var prng = std.Random.DefaultPrng.init(0x7ee0);
    const rng = prng.random();

    const allocRand = struct {
        fn make(alloc: std.mem.Allocator, r: std.Random, count: usize, sc: f32) ![]f32 {
            const buf = try alloc.alloc(f32, count);
            for (buf) |*x| x.* = r.floatNorm(f32) * sc;
            return buf;
        }
    }.make;
    const pred_b = try allocRand(al, rng, @intCast(V * RANK), 0.3);
    defer al.free(pred_b);
    const succ_b = try allocRand(al, rng, @intCast(V * RANK), 0.3);
    defer al.free(succ_b);
    const sel_b = try allocRand(al, rng, @intCast(RANK * H), 0.2);
    defer al.free(sel_b);
    const rows_b = try allocRand(al, rng, @intCast(2 * R * H), 0.5);
    defer al.free(rows_b);
    const logits_b = try allocRand(al, rng, @intCast(2 * R * V), 1.5);
    defer al.free(logits_b);
    // Stop token 2 has highest logit on lane 0 pos 0 to verify greedy stop exclusion across all TREE_OPT modes.
    logits_b[2] = 50.0;

    var dr: Drafter = .{
        .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 16, .intermediate = 32, .window = 16, .block = R + 1, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = @intCast(RANK), .top_k = @intCast(K), .softcap = 30 },
        .hidden = @intCast(H),
        .s = gs_s,
    };
    dr.pred = try gr.astype(try gr.fromSlice(f32, pred_b, &.{ V, RANK }), .bfloat16);
    dr.succ = try gr.astype(try gr.fromSlice(f32, succ_b, &.{ V, RANK }), .bfloat16);
    dr.sel = .{ .linear = .{ .w = try gr.astype(try gr.fromSlice(f32, sel_b, &.{ RANK, H }), .bfloat16) } };

    const rows_arr = try gr.astype(try gr.fromSlice(f32, rows_b, &.{ 2, R, H }), .bfloat16);
    const logits_arr = try gr.astype(try gr.fromSlice(f32, logits_b, &.{ 2, R, V }), .bfloat16);
    const wide_inter: [8]f32 = .{ -1.5, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0 };
    const copy_seq = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    const lanes = [_]Drafter.TreeLane{
        .{ .t1 = 5, .anchor = .{}, .taps = .{}, .position = 10, .cache = null, .temperature = 0.0, .seed = 1, .calib_slope = 0.7, .calib_intercepts = wide_inter },
        .{ .t1 = 9, .anchor = .{}, .taps = .{}, .position = 10, .cache = null, .temperature = 0.8, .seed = 42, .copy = &copy_seq, .copy_rate = 0.9 },
    };

    for ([_]c_int{ 8, 16 }) |tw| {
        var samp_ref: [5][]u8 = undefined;
        var has_ref = false;
        defer if (has_ref) for (samp_ref) |buf| al.free(buf);

        for ([_]i32{ 0, 1, 2, 3, 7, 8, 10, 15 }) |opt| {
            registry.testInt(.TREE_OPT, opt);
            const tb = try dr.buildTreeFromLogits(&gr, &lanes, rows_arr, logits_arr, V, tw, 6, &.{2});
            try ops.evalMany(&.{ tb.tokens, tb.parent, tb.tmeta, tb.next_q, tb.draws, tb.scores });
            const toks = mlx.mlx_array_data_int32(tb.tokens).?;
            const pars = mlx.mlx_array_data_int32(tb.parent).?;
            const meta = mlx.mlx_array_data_int32(tb.tmeta).?;
            const nq = mlx.mlx_array_data_float32(tb.next_q).?;
            const scs = mlx.mlx_array_data_float32(tb.scores).?;
            const draws_ptr = mlx.mlx_array_data_uint8(tb.draws).?;

            const wu: usize = @intCast(tw);
            for (0..2) |bi| {
                const base = bi * wu;
                try testing.expectEqual(@as(i32, @intCast(lanes[bi].t1)), toks[base]);
                try testing.expectEqual(@as(i32, -1), pars[base]);
                try testing.expectEqual(@as(i32, 0), meta[base * 2]);
                try testing.expectEqual(@as(i32, 1), meta[base * 2 + 1]);
                try testing.expectEqual(@as(f32, 1.0), scs[base]);
                for (1..wu) |ri| {
                    const p = pars[base + ri];
                    try testing.expect(p >= 0 and p < @as(i32, @intCast(ri)));
                    const pu: usize = @intCast(p);
                    try testing.expectEqual(meta[(base + pu) * 2] + 1, meta[(base + ri) * 2]);
                    try testing.expectEqual(meta[(base + pu) * 2 + 1] | (@as(i32, 1) << @intCast(ri)), meta[(base + ri) * 2 + 1]);
                    if (bi == 0) try testing.expect(toks[base + ri] != 2);
                    const scv = scs[base + ri];
                    try testing.expect(!std.math.isNan(scv) and !std.math.isInf(scv));
                    try testing.expect(scv == -1.0 or (scv >= 0.0 and scv <= 1.0));
                }
                for (0..wu * @as(usize, @intCast(K))) |qi| {
                    const qv = nq[bi * wu * @as(usize, @intCast(K)) + qi];
                    try testing.expect(!std.math.isNan(qv) and !std.math.isInf(qv));
                    try testing.expect(qv >= 0.0 and qv <= 1.0);
                }
            }

            // Root child count on lane 0: <= 4 without WIDE_CH (opt 0,1), > 4 (6) with WIDE_CH (opt 2,3,7).
            var root_ch: usize = 0;
            for (1..wu) |ri| if (pars[ri] == 0) {
                root_ch += 1;
            };
            if ((opt & 2) != 0) {
                // Token 2 (highest logit) is skipped as a stop token, so 5 of top-6 candidates place under root.
                try testing.expect(root_ch > 4 and root_ch <= 6);
            } else {
                try testing.expect(root_ch <= 4);
            }

            // Sampled lane (lane 1) must be 100% invariant across all TREE_OPT bits.
            const tok_bytes = try al.dupe(u8, std.mem.sliceAsBytes(toks[wu .. 2 * wu]));
            const par_bytes = try al.dupe(u8, std.mem.sliceAsBytes(pars[wu .. 2 * wu]));
            const meta_bytes = try al.dupe(u8, std.mem.sliceAsBytes(meta[2 * wu .. 4 * wu]));
            const drw_bytes = try al.dupe(u8, draws_ptr[4 * wu .. 8 * wu]);
            const sc_bytes = try al.dupe(u8, std.mem.sliceAsBytes(scs[wu .. 2 * wu]));
            if (!has_ref) {
                samp_ref = .{ tok_bytes, par_bytes, meta_bytes, drw_bytes, sc_bytes };
                has_ref = true;
            } else {
                defer {
                    al.free(tok_bytes);
                    al.free(par_bytes);
                    al.free(meta_bytes);
                    al.free(drw_bytes);
                    al.free(sc_bytes);
                }
                try testing.expectEqualSlices(u8, samp_ref[0], tok_bytes);
                try testing.expectEqualSlices(u8, samp_ref[1], par_bytes);
                try testing.expectEqualSlices(u8, samp_ref[2], meta_bytes);
                try testing.expectEqualSlices(u8, samp_ref[3], drw_bytes);
                try testing.expectEqualSlices(u8, samp_ref[4], sc_bytes);
            }
        }
    }

    // Verify RAW_Q (bit 0) passes raw PROBS (not normalized r_next) to SCORES and est_prob.
    const rw_w: c_int = 8;
    const rw_r: c_int = 2;
    const rw_k: c_int = 4;
    var cands_raw: [1 * 2 * 4]i32 = undefined;
    for (0..2) |ri| for (0..4) |ki| {
        cands_raw[ri * 4 + ki] = @intCast(10 + ri * 10 + ki);
    };
    var probs_raw: [1 * 2 * 4 * 4]f32 = @splat(0);
    // Pos 0: unnormalized probs [0.20, 0.10, 0.05, 0.05] (sum = 0.40, normalized = [0.50, 0.25, 0.125, 0.125]).
    probs_raw[0] = 0.20;
    probs_raw[1] = 0.10;
    probs_raw[2] = 0.05;
    probs_raw[3] = 0.05;
    for (0..4) |pi| probs_raw[(1 * 4 + pi) * 4 + 0] = 0.01;
    const raw_prep: Drafter.DraftPrep = .{
        .t1_arr = try gr.fromSlice(i32, &.{5}, &.{1}),
        .cands = try gr.fromSlice(i32, &cands_raw, &.{ 1, rw_r, rw_k }),
        .probs = try gr.fromSlice(f32, &probs_raw, &.{ 1, rw_r, rw_k, rw_k }),
        .w = rw_w,
        .r = rw_r,
        .k = rw_k,
    };
    const raw_lane = [_]Drafter.TreeLane{.{ .t1 = 5, .anchor = .{}, .taps = .{}, .position = 0, .cache = null }};

    registry.testInt(.TREE_OPT, 0);
    const tb_norm = try dr.finishTreeFromPrep(&gr, raw_prep, &raw_lane, 4, &.{});
    try ops.evalMany(&.{ tb_norm.scores, tb_norm.next_q });
    const sc_norm = mlx.mlx_array_data_float32(tb_norm.scores).?;
    try testing.expectApproxEqAbs(@as(f32, 0.50), sc_norm[1], 1e-5);

    registry.testInt(.TREE_OPT, 1);
    const tb_raw = try dr.finishTreeFromPrep(&gr, raw_prep, &raw_lane, 4, &.{});
    try ops.evalMany(&.{ tb_raw.scores, tb_raw.next_q });
    const sc_raw = mlx.mlx_array_data_float32(tb_raw.scores).?;
    try testing.expectApproxEqAbs(@as(f32, 0.20), sc_raw[1], 1e-5);

    // Verify NO_CAP_LEFT (bit 2) does not clip sibling probability by remaining `left` mass when !has_copy.
    var nc_cands = [_]i32{ 10, 11, 20, 21 };
    var nc_probs: [1 * 2 * 2 * 2]f32 = @splat(0);
    nc_probs[0] = 0.6;
    nc_probs[1] = 0.4;
    nc_probs[(1 * 2 + 0) * 2 + 0] = 0.8;
    nc_probs[(1 * 2 + 0) * 2 + 1] = 0.2;
    nc_probs[(1 * 2 + 1) * 2 + 0] = 0.8;
    nc_probs[(1 * 2 + 1) * 2 + 1] = 0.2;
    const nc_prep: Drafter.DraftPrep = .{
        .t1_arr = try gr.fromSlice(i32, &.{5}, &.{1}),
        .cands = try gr.fromSlice(i32, &nc_cands, &.{ 1, 2, 2 }),
        .probs = try gr.fromSlice(f32, &nc_probs, &.{ 1, 2, 2, 2 }),
        .w = 4,
        .r = 2,
        .k = 2,
    };
    const nc_lane = [_]Drafter.TreeLane{.{
        .t1 = 5,
        .anchor = .{},
        .taps = .{},
        .position = 0,
        .cache = null,
        .calib_slope = 1.0,
        .calib_intercepts = .{ 2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0 },
    }};
    registry.testInt(.TREE_OPT, 0);
    const tb_cap = try dr.finishTreeFromPrep(&gr, nc_prep, &nc_lane, 2, &.{});
    try ops.eval(tb_cap.tokens);
    try testing.expectEqual(@as(i32, 20), mlx.mlx_array_data_int32(tb_cap.tokens).?[2]);

    registry.testInt(.TREE_OPT, 4);
    const tb_nocap = try dr.finishTreeFromPrep(&gr, nc_prep, &nc_lane, 2, &.{});
    try ops.eval(tb_nocap.tokens);
    try testing.expectEqual(@as(i32, 11), mlx.mlx_array_data_int32(tb_nocap.tokens).?[2]);
}

test "gpu-h8: dflash2: SUBPROB (TREE_OPT=8 and 10) at W=8 and W=16" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    const al = testing.allocator;
    const gs_s = mlx.gpuStream();
    var gr = Graph.init(al, gs_s);
    defer gr.deinit();

    var dr: Drafter = .{
        .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 16, .intermediate = 32, .window = 16, .block = 4, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 16, .top_k = 8, .softcap = 30 },
        .hidden = 32,
        .s = gs_s,
    };

    // Synthetic unnormalized (FULL_Z=1 style) PROBS:
    // Pos 0: two root children [10, 11] with q=[0.50, 0.30] (q_sum=0.80).
    // Pos 1 under child 10 (pred_i=0): low total mass q=[0.20, 0.05, 0...] (q_sum=0.25, q_tail=0.75).
    //   Under RAW_Q (opt=1): max est_prob sees q=0.20 (ignores q_tail=0.75).
    //   Under SUBPROB (opt=8): q_tail^0.7 dominates denom, so child 10's children score LOWER than child 11's.
    // Pos 1 under child 11 (pred_i=1): concentrated mass q=[0.18, 0.17, 0.16, 0.15, 0.14, 0.10, 0.05, 0.05] (q_sum=1.0, q_tail=0).
    const r_cnt: c_int = 3;
    const k_cnt: c_int = 8;
    var cands_buf: [1 * r_cnt * k_cnt]i32 = undefined;
    for (0..@intCast(r_cnt)) |ri| {
        for (0..@intCast(k_cnt)) |ki| {
            cands_buf[ri * @as(usize, @intCast(k_cnt)) + ki] = @intCast((ri + 1) * 100 + ki);
        }
    }
    var probs_buf: [1 * r_cnt * k_cnt * k_cnt]f32 = @splat(0);
    probs_buf[0] = 0.45;
    probs_buf[1] = 0.35;
    probs_buf[(1 * k_cnt + 0) * k_cnt + 0] = 0.20;
    probs_buf[(1 * k_cnt + 0) * k_cnt + 1] = 0.05;
    const high_mass = [_]f32{ 0.60, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03, 0.02 };
    for (high_mass, 0..) |hv, ki| probs_buf[(1 * k_cnt + 1) * k_cnt + ki] = hv;
    for (0..@intCast(k_cnt)) |pi| probs_buf[(2 * k_cnt + pi) * k_cnt + 0] = 0.02;

    const lane = [_]Drafter.TreeLane{.{
        .t1 = 5,
        .anchor = .{},
        .taps = .{},
        .position = 0,
        .cache = null,
        .calib_slope = 0.7,
        .calib_intercepts = .{ 0.0, 0.0, -3.0, 0, 0, 0, 0, 0 },
    }};

    for ([_]c_int{ 8, 16 }) |tw| {
        const prep: Drafter.DraftPrep = .{
            .t1_arr = try gr.fromSlice(i32, &.{5}, &.{1}),
            .cands = try gr.fromSlice(i32, &cands_buf, &.{ 1, r_cnt, k_cnt }),
            .probs = try gr.fromSlice(f32, &probs_buf, &.{ 1, r_cnt, k_cnt, k_cnt }),
            .w = tw,
            .r = r_cnt,
            .k = k_cnt,
        };
        registry.testInt(.TREE_OPT, 8);
        const tb8 = try dr.finishTreeFromPrep(&gr, prep, &lane, 8, &.{});
        registry.testInt(.TREE_OPT, 10);
        const tb10 = try dr.finishTreeFromPrep(&gr, prep, &lane, 8, &.{});
        try ops.evalMany(&.{ tb8.tokens, tb8.parent, tb10.tokens, tb10.parent });

        const t8 = mlx.mlx_array_data_int32(tb8.tokens).?;
        const p8 = mlx.mlx_array_data_int32(tb8.parent).?;
        const t10 = mlx.mlx_array_data_int32(tb10.tokens).?;
        const p10 = mlx.mlx_array_data_int32(tb10.parent).?;

        // Under SUBPROB, child 101 (q=0.30 at pos 0) places before child 100's low-total-mass child 200 (q=0.20, q_tail=0.75).
        try testing.expectEqual(@as(i32, 100), t8[1]);
        try testing.expectEqual(@as(i32, 101), t8[2]);
        // And child 101's high-mass children (parent==2) expand before child 100's (parent==1).
        try testing.expectEqual(@as(i32, 2), p8[3]);

        // Under SUBPROB + WIDE_CH (opt=10), node 2 (token 101) expands > 4 children when W=16.
        if (tw == 16) {
            var ch2: usize = 0;
            for (1..@intCast(tw)) |ri| if (p10[ri] == 2) {
                ch2 += 1;
            };
            try testing.expect(ch2 > 4);
            var ch2_narrow: usize = 0;
            for (1..@intCast(tw)) |ri| if (p8[ri] == 2) {
                ch2_narrow += 1;
            };
            try testing.expect(ch2_narrow <= 4);
        }
        for (1..@intCast(tw)) |ri| {
            try testing.expect(p10[ri] >= 0 and p10[ri] < @as(i32, @intCast(ri)));
            try testing.expect(t10[ri] >= 100);
        }
    }
}

test "gpu-h8: dflash2: sampled tree placed count invariance across 4096 seeds" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const gs_s = mlx.gpuStream();
    var gr = Graph.init(al, gs_s);
    defer gr.deinit();

    var dr: Drafter = .{
        .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 16, .intermediate = 32, .window = 16, .block = 3, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 16, .top_k = 2, .softcap = 30 },
        .hidden = 32,
        .s = gs_s,
    };

    // Counterexample setup for Bug 1 (optional-stopping bias):
    // Pos 0: [0.5, 0.5] -> tokens [10, 11]. Both children enter at rows 1 and 2 (W=4).
    // Pos 1 under pred 0 (tok 10): q = [0.8, 0.2] -> tokens [20, 21].
    // Pos 1 under pred 1 (tok 11): q = [0.6, 0.4] -> tokens [20, 21].
    // With deterministic slot score q_desc[0]: branch 0 scores est(0.5)*est(0.8) > est(0.5)*est(0.6),
    // so row with parent tok=10 ALWAYS wins the 4th verify row regardless of whether it drew 20 (0.8) or 21 (0.2)!
    const batch: usize = 16;
    const rounds: usize = 256; // 16 * 256 = 4096 seeds
    const w: c_int = 4;
    var t1_buf: [batch]i32 = @splat(5);
    var cands_buf: [batch * 2 * 2]i32 = undefined;
    var probs_buf: [batch * 2 * 2 * 2]f32 = @splat(0);
    for (0..batch) |bi| {
        const cb = bi * 4;
        cands_buf[cb + 0] = 10;
        cands_buf[cb + 1] = 11;
        cands_buf[cb + 2] = 20;
        cands_buf[cb + 3] = 21;
        const pb = bi * 8;
        probs_buf[pb + 0] = 0.5;
        probs_buf[pb + 1] = 0.5;
        probs_buf[pb + 4 + 0] = 0.8;
        probs_buf[pb + 4 + 1] = 0.2;
        probs_buf[pb + 6 + 0] = 0.6;
        probs_buf[pb + 6 + 1] = 0.4;
    }
    const prep: Drafter.DraftPrep = .{
        .t1_arr = try gr.fromSlice(i32, &t1_buf, &.{@intCast(batch)}),
        .cands = try gr.fromSlice(i32, &cands_buf, &.{ @intCast(batch), 2, 2 }),
        .probs = try gr.fromSlice(f32, &probs_buf, &.{ @intCast(batch), 2, 2, 2 }),
        .w = w,
        .r = 2,
        .k = 2,
    };

    var count_tok20: usize = 0;
    var count_tok21: usize = 0;
    for (0..rounds) |rd| {
        var lanes: [batch]Drafter.TreeLane = undefined;
        for (0..batch) |bi| {
            lanes[bi] = .{
                .t1 = 5,
                .anchor = .{},
                .taps = .{},
                .position = 0,
                .cache = null,
                .temperature = 1.0,
                .seed = @as(u64, rd * batch + bi) *% 0x9E3779B97F4A7C15 +% 1,
                .calib_slope = 1.0,
                .calib_intercepts = .{ 0.0, 0.0, 0, 0, 0, 0, 0, 0 },
            };
        }
        const tb = try dr.finishTreeFromPrep(&gr, prep, &lanes, 2, &.{});
        try ops.evalMany(&.{ tb.tokens, tb.parent, tb.draws });
        const toks = mlx.mlx_array_data_int32(tb.tokens).?;
        const pars = mlx.mlx_array_data_int32(tb.parent).?;
        const drw = mlx.mlx_array_data_uint8(tb.draws).?;

        for (0..batch) |bi| {
            const base = bi * @as(usize, @intCast(w));
            // Both root children (rows 1 and 2) have tied q_desc = [0.5, 0.5]; lazy push must place DRAWS[0,0..1] in exact prefix order.
            try testing.expectEqual(@as(i32, 0), pars[base + 1]);
            try testing.expectEqual(@as(i32, 0), pars[base + 2]);
            try testing.expect(drw[base * 4 + 0] < 2 and drw[base * 4 + 1] < 2 and drw[base * 4 + 0] != drw[base * 4 + 1]);
            try testing.expectEqual(@as(u8, 255), drw[base * 4 + 2]);

            // Find the row holding tok=10; it MUST ALWAYS own the 4th row (row 3) regardless of draw.
            const row_10: usize = if (toks[base + 1] == 10) 1 else 2;
            const row_11: usize = if (row_10 == 1) 2 else 1;
            try testing.expectEqual(@as(i32, 10), toks[base + row_10]);
            try testing.expectEqual(@as(i32, 11), toks[base + row_11]);
            try testing.expectEqual(@as(i32, @intCast(row_10)), pars[base + 3]);
            try testing.expect(drw[(base + row_10) * 4 + 0] < 2);
            try testing.expectEqual(@as(u8, 255), drw[(base + row_10) * 4 + 1]);
            try testing.expectEqual(@as(u8, 255), drw[(base + row_11) * 4 + 0]);

            if (toks[base + 3] == 20) {
                count_tok20 += 1;
                try testing.expectEqual(@as(u8, 0), drw[(base + row_10) * 4 + 0]);
            } else {
                try testing.expectEqual(@as(i32, 21), toks[base + 3]);
                count_tok21 += 1;
                try testing.expectEqual(@as(u8, 1), drw[(base + row_10) * 4 + 0]);
            }
        }
    }
    const freq_20 = @as(f64, @floatFromInt(count_tok20)) / @as(f64, @floatFromInt(batch * rounds));
    try testing.expectEqual(@as(usize, batch * rounds), count_tok20 + count_tok21);
    try testing.expectApproxEqAbs(@as(f64, 0.80), freq_20, 0.03);
}

/// `x`'s bytes on the host (a float as f32, exact from bf16), owned by the caller.
fn hostBytes(g: *Graph, x: Array) ![]u8 {
    const int = ops.dtype(x) == .int32;
    const c = try g.contiguous(if (int) x else try g.astype(x, .float32));
    try ops.eval(c);
    const n = mlx.mlx_array_size(c);
    const raw: []const u8 = if (int) std.mem.sliceAsBytes(mlx.mlx_array_data_int32(c).?[0..n]) else std.mem.sliceAsBytes(mlx.mlx_array_data_float32(c).?[0..n]);
    return testing.allocator.dupe(u8, raw);
}

/// Random bf16 `sh` at `scale` on `g`'s stream.
fn randBf16(g: *Graph, sh: []const c_int, scale: f32, seed: u64) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    return g.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, ops.Dtype.bfloat16, @as(f32, 0), scale, key });
}

/// A norm weight `[n]` near one, bf16.
fn randNorm(g: *Graph, n: c_int, seed: u64) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{n}, @as(usize, 1), ops.Dtype.float32, @as(f32, 1), @as(f32, 0.1), key });
    return g.astype(x, .bfloat16);
}

/// The projections `parts` `[out, in]` as the plugin serves them: each an affine 8-bit g64 copy (`quantized`), then
/// joined along the rows (`joinLinears`); evaluated, so no dense copy outlives the call.
fn served8(g: *Graph, parts: []const [2]c_int, seed: u64) !Linear {
    var c = g.scope();
    defer c.deinit();
    var ws: [3]Array = undefined;
    var ss: [3]Array = undefined;
    var bs: [3]Array = undefined;
    for (parts, 0..) |p, i| {
        const dense: Linear = .{ .w = try randBf16(&c, &p, 1.0 / @sqrt(@as(f32, @floatFromInt(p[1]))), seed +% @as(u64, i)) };
        const q = try bundled.quantizeDense(&c, dense.w, 8);
        ws[i] = q.w;
        ss[i] = q.s;
        bs[i] = q.b;
    }
    const n = parts.len;
    const out: Linear = .{
        .w = try g.keep(if (n == 1) ws[0] else try c.concat(ws[0..n], 0)),
        .s = try g.keep(if (n == 1) ss[0] else try c.concat(ss[0..n], 0)),
        .b = try g.keep(if (n == 1) bs[0] else try c.concat(bs[0..n], 0)),
        .bits = 8,
        .group_size = 64,
    };
    try ops.evalMany(&.{ out.w, out.s, out.b });
    return out;
}

/// The release's draft geometry (`config.zig`'s pinned config) on the GPU, random bf16 weights held as the plugin
/// serves them (`Drafter.load` at 8 bits: joined 8-bit projections, bf16 convolutions and selector), and a
/// head of `vocab` rows (the head and selector are not what the fused layers change).
fn releaseShaped(g: *Graph, layers: []Layer, vocab: c_int, seed: u64) !struct { d: Drafter, head: Linear } {
    const H = 2304;
    const Q = 4096;
    const KV = 1024;
    const F = 6912;
    const G = H / 16;
    var d: Drafter = .{
        .cfg = .{ .layers = @intCast(layers.len), .heads = 32, .kv_heads = 8, .head_dim = 128, .intermediate = F, .window = 2048, .block = 8, .mask_id = 0, .tap_count = 4, .conv_kernel = 2, .conv_group = 16, .rank = 256, .top_k = 16, .softcap = 30 },
        .hidden = H,
        .s = g.s,
        .layers = layers,
    };
    var at = seed;
    const next = struct {
        fn of(x: *u64) u64 {
            x.* +%= 0x9E3779B97F4A7C15;
            return x.*;
        }
    }.of;
    for (layers) |*L| {
        const gate_up = try served8(g, &.{ .{ F, H }, .{ F, H } }, next(&at));
        L.* = .{
            .in_norm = try randNorm(g, H, next(&at)),
            .post_norm = try randNorm(g, H, next(&at)),
            .q_norm = try randNorm(g, 128, next(&at)),
            .k_norm = try randNorm(g, 128, next(&at)),
            .kv = .{ .linear = try served8(g, &.{ .{ KV, H }, .{ KV, H } }, next(&at)) },
            .qkv = .{ .linear = try served8(g, &.{ .{ Q, H }, .{ KV, H }, .{ KV, H } }, next(&at)) },
            .o = .{ .linear = try served8(g, &.{.{ H, Q }}, next(&at)) },
            .gate = .{ .linear = .{ .w = try g.sliceAxis(gate_up.w, 0, 0, F) } },
            .gate_up = .{ .linear = gate_up },
            .down = .{ .linear = try served8(g, &.{.{ H, F }}, next(&at)) },
            .attn = .{ .base = try randBf16(g, &.{ 2, 2, H }, 0.3, next(&at)), .proj = .{ .linear = .{ .w = try randBf16(g, &.{ 2 * 2 * G, H }, 0.02, next(&at)) } } },
            .mlp = .{ .base = try randBf16(g, &.{ 2, 2, H }, 0.3, next(&at)), .proj = .{ .linear = .{ .w = try randBf16(g, &.{ 2 * 2 * G, H }, 0.02, next(&at)) } } },
        };
    }
    d.fc = .{ .linear = try served8(g, &.{.{ H, 4 * H }}, next(&at)) };
    d.hidden_norm = try randNorm(g, H, next(&at));
    d.norm = try randNorm(g, H, next(&at));
    d.pred = try randBf16(g, &.{ vocab, 256 }, 0.3, next(&at));
    d.succ = try randBf16(g, &.{ vocab, 256 }, 0.3, next(&at));
    d.sel = .{ .linear = .{ .w = try randBf16(g, &.{ 256, H }, 0.02, next(&at)) } };
    d.mask = try randBf16(g, &.{ 1, 1, H }, 1, next(&at));
    d.unit = try g.ones(&.{max_lanes * 8 * 32 * 128}, .float32);
    return .{ .d = d, .head = try served8(g, &.{.{ vocab, H }}, next(&at)) };
}

// Bar: at the release's shapes on the GPU, the fused draft layers (`headsOf`, `finishNorm`, `siluMul`) give the op
// chain's bytes: one lane and a group of three, fresh rings and carried ones (a rebuild, then five fresh rows), the
// rings they write, a chain draft's tokens and confidences and a tree's nodes; a planted rounding slip is caught.
test "gpu-h8: dflash2: the fused draft layers give the op chain's bytes at the release's shapes" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var g0 = Graph.init(a, s);
    defer g0.deinit();
    defer conv_norm_plant = .served;
    // The draft's launches on a serving load's record: the fused heads and conv-norm kernels are FUSED's, so the fused
    // path records more FUSED launches than the op chain does.
    var rec: registry.Record = .{};
    const exact: registry.Settings = .{};
    try testing.expect(registry.install(&exact, .{}, &rec) == null);
    defer registry.uninstall();
    const fused_i = @intFromEnum(registry.Id.FUSED);
    var layers: [5]Layer = undefined;
    const V: c_int = 16384;
    const shaped = try releaseShaped(&g0, &layers, V, 0xa1a);
    const d = &shaped.d;
    const H: c_int = 2304;
    const B: c_int = 8;
    // Lanes past the window, in the middle of it and under one ring's 128 slots; a second round five positions on.
    const pos = [_]c_int{ 2060, 300, 9 };
    const T: c_int = 2100;
    var taps: [pos.len]Array = undefined;
    for (&taps, 0..) |*t, j| t.* = try randBf16(&g0, &.{ 1, T, 4 * H }, 1, 0x7a95 + @as(u64, j));
    const noise = try randBf16(&g0, &.{ @intCast(pos.len), B, H }, 1, 0x4015e);
    try ops.evalMany(&.{ taps[0], taps[1], taps[2], noise });
    const keep: c_int = @intCast(d.cfg.window - 1);

    const Path = enum { chain, fused, planted };
    const set = struct {
        fn path(p: Path) void {
            conv_norm_plant = switch (p) {
                .chain => .chain,
                .fused => .served,
                .planted => .planted,
            };
        }
    };
    const lanesAt = struct {
        fn of(gr: *Graph, t: []const Array, ps: []const c_int, shift: c_int, k: c_int, caches: ?[]bundled.ContextKv, out: []Drafter.BlockLane) !void {
            for (t, ps, out, 0..) |x, p, *o, j| {
                const at = p + shift;
                o.* = .{ .taps = try gr.sliceAxis(x, 1, @max(0, at - k), at), .position = at, .cache = if (caches) |c| &c[j] else null };
            }
        }
    }.of;

    // One lane, a fresh ring: the rope at one position. The planted slip must change the bytes.
    {
        var got: [3][]u8 = undefined;
        var launches: [3]u64 = @splat(0);
        for ([_]Path{ .chain, .fused, .planted }, &got, &launches) |p, *out, *n| {
            var g = Graph.init(a, s);
            defer g.deinit();
            set.path(p);
            var lane: [1]Drafter.BlockLane = undefined;
            try lanesAt(&g, taps[0..1], pos[0..1], 0, keep, null, &lane);
            const n0 = rec.served[fused_i][1];
            out.* = try hostBytes(&g, try d.blockRowsBatch(&g, try g.sliceAxis(noise, 0, 0, 1), &lane));
            n.* = rec.served[fused_i][1] - n0;
        }
        defer for (got) |x| a.free(x);
        try testing.expect(launches[1] > launches[0]);
        try testing.expectEqualSlices(u8, got[0], got[1]);
        try testing.expect(!std.mem.eql(u8, got[0], got[2]));
    }

    // A group of three over carried rings: round one rebuilds each ring, round two writes five fresh rows; the rows
    // and every layer's ring agree.
    {
        var rings: [2][pos.len]bundled.ContextKv = @splat(@splat(.{}));
        defer for (&rings) |*row| for (row) |*c| c.release();
        for ([_]c_int{ 0, 5 }) |shift| {
            var got: [2][]u8 = undefined;
            var launches: [2]u64 = @splat(0);
            for ([_]Path{ .chain, .fused }, &got, 0..) |p, *out, w| {
                var g = Graph.init(a, s);
                defer g.deinit();
                set.path(p);
                var lanes: [pos.len]Drafter.BlockLane = undefined;
                try lanesAt(&g, &taps, &pos, shift, keep, @as([]bundled.ContextKv, &rings[w]), &lanes);
                const n0 = rec.served[fused_i][1];
                out.* = try hostBytes(&g, try d.blockRowsBatch(&g, noise, &lanes));
                launches[w] = rec.served[fused_i][1] - n0;
                for (&rings[w], pos) |*c, p0| c.end = @intCast(p0 + shift);
            }
            defer for (got) |x| a.free(x);
            try testing.expect(launches[1] > launches[0]);
            try testing.expectEqualSlices(u8, got[0], got[1]);
            var g = Graph.init(a, s);
            defer g.deinit();
            for (rings[0], rings[1]) |x, y| for (x.k[0..layers.len], y.k[0..layers.len]) |kx, ky| {
                const bx = try hostBytes(&g, kx);
                defer a.free(bx);
                const by = try hostBytes(&g, ky);
                defer a.free(by);
                try testing.expectEqualSlices(u8, bx, by);
            };
        }
    }

    // A chain draft's tokens and confidences, and a tree round's nodes, for the group.
    {
        var got: [2][6][]u8 = undefined;
        var launches: [2]u64 = @splat(0);
        for ([_]Path{ .chain, .fused }, &got, &launches) |p, *out, *n| {
            const n0 = rec.served[fused_i][1];
            defer n.* = rec.served[fused_i][1] - n0;
            var g = Graph.init(a, s);
            defer g.deinit();
            set.path(p);
            var lanes: [pos.len]Drafter.BlockLane = undefined;
            try lanesAt(&g, &taps, &pos, 0, keep, null, &lanes);
            var draft: [pos.len]Drafter.DraftLane = undefined;
            var tree: [pos.len]Drafter.TreeLane = undefined;
            for (lanes, &draft, &tree, 0..) |l, *dl, *tl, j| {
                const anchor = try g.sliceAxis(noise, 0, @intCast(j), @intCast(j + 1));
                const anchor_row = try g.sliceAxis(anchor, 1, 0, 1);
                dl.* = .{ .t1 = try g.fromSlice(i32, &.{@intCast(100 + j)}, &.{1}), .anchor = anchor_row, .taps = l.taps, .position = l.position, .cache = null, .steps = 7 };
                tl.* = .{ .t1 = @intCast(100 + j), .anchor = anchor_row, .taps = l.taps, .position = l.position, .cache = null };
            }
            var blocks: [pos.len]bundled.Drafter.Block = undefined;
            const head_w: layers_mod.HeadWeight = .{ .linear = shaped.head };
            try d.draftBatch(&g, &draft, null, &head_w, V, &blocks);
            const tb = try d.draftTreeBatch(&g, &tree, &head_w, V, B, 4, &.{});
            const toks = try g.concat(&.{ blocks[0].tokens, blocks[1].tokens, blocks[2].tokens }, 0);
            const sure = try g.concat(&.{ blocks[0].confidence, blocks[1].confidence, blocks[2].confidence }, 0);
            for ([_]Array{ toks, sure, tb.tokens, tb.parent, tb.next_q, tb.scores }, out) |x, *o| o.* = try hostBytes(&g, x);
        }
        defer for (got) |row| for (row) |x| a.free(x);
        try testing.expect(launches[1] > launches[0]);
        for (got[0], got[1]) |x, y| try testing.expectEqualSlices(u8, x, y);
    }
}

test "mlx-free: dflash2: planFreshRows computes exact slices and positions for f=0, 1, 5, 8, 12 and multi-lane" {
    const keep: c_int = 2047;
    // Solo f=0 (ring already covers position): total_fresh == 0 skips fc / L.kv / headsOf.
    {
        const metas = [_]Drafter.FreshLaneMeta{.{
            .all = 20,
            .position = 100,
            .cache_whole = true,
            .cache_end = 100,
            .cache_rows = 20,
        }};
        var held: [1]c_int = undefined;
        var fresh: [1]c_int = undefined;
        var slices: [1][2]c_int = undefined;
        var first: [1]c_int = undefined;
        const tot = try Drafter.planFreshRows(&metas, keep, &held, &fresh, &slices, &first);
        try testing.expectEqual(@as(c_int, 0), tot);
        try testing.expectEqual(@as(c_int, 20), held[0]);
        try testing.expectEqual(@as(c_int, 0), fresh[0]);
        try testing.expectEqual(@as(c_int, 20), slices[0][0]);
        try testing.expectEqual(@as(c_int, 20), slices[0][1]);
        try testing.expectEqual(@as(c_int, 0), first[0]);
    }
    // Solo f=1, f=5, f=8 (<= block=8), and f=12 (> block=8).
    for ([_]c_int{ 1, 5, 8, 12 }) |f_want| {
        const all_rows: c_int = 24;
        const pos_now: c_int = 200;
        const metas = [_]Drafter.FreshLaneMeta{.{
            .all = all_rows,
            .position = pos_now,
            .cache_whole = true,
            .cache_end = @intCast(pos_now - f_want),
            .cache_rows = all_rows,
        }};
        var held: [1]c_int = undefined;
        var fresh: [1]c_int = undefined;
        var slices: [1][2]c_int = undefined;
        var first: [1]c_int = undefined;
        const tot = try Drafter.planFreshRows(&metas, keep, &held, &fresh, &slices, &first);
        try testing.expectEqual(f_want, tot);
        try testing.expectEqual(all_rows, held[0]);
        try testing.expectEqual(f_want, fresh[0]);
        try testing.expectEqual(all_rows - f_want, slices[0][0]);
        try testing.expectEqual(all_rows, slices[0][1]);
        try testing.expectEqual(@as(c_int, 0), first[0]);
        var pos_buf: [16]i32 = undefined;
        Drafter.fillFreshPositions(&metas, &fresh, &first, pos_buf[0..@intCast(tot)]);
        for (0..@intCast(f_want)) |step| {
            try testing.expectEqual(pos_now - f_want + @as(i32, @intCast(step)), pos_buf[step]);
        }
    }
    // Multi-lane: mix of f=0, f=3, f=12 (> block), and short fresh rebuild (all=5 < block=8).
    {
        const metas = [_]Drafter.FreshLaneMeta{
            .{ .all = 100, .position = 500, .cache_whole = true, .cache_end = 500, .cache_rows = 100 },
            .{ .all = 100, .position = 600, .cache_whole = true, .cache_end = 597, .cache_rows = 100 },
            .{ .all = 100, .position = 700, .cache_whole = true, .cache_end = 688, .cache_rows = 100 },
            .{ .all = 5, .position = 5, .cache_whole = false, .cache_end = 0, .cache_rows = 0 },
        };
        var held: [4]c_int = undefined;
        var fresh: [4]c_int = undefined;
        var slices: [4][2]c_int = undefined;
        var first: [4]c_int = undefined;
        const tot = try Drafter.planFreshRows(&metas, keep, &held, &fresh, &slices, &first);
        try testing.expectEqual(@as(c_int, 20), tot);
        try testing.expectEqualSlices(c_int, &.{ 0, 3, 12, 5 }, &fresh);
        try testing.expectEqualSlices(c_int, &.{ 0, 0, 3, 15 }, &first);
        try testing.expectEqual([2]c_int{ 100, 100 }, slices[0]);
        try testing.expectEqual([2]c_int{ 97, 100 }, slices[1]);
        try testing.expectEqual([2]c_int{ 88, 100 }, slices[2]);
        try testing.expectEqual([2]c_int{ 0, 5 }, slices[3]);
        var pos_buf: [20]i32 = undefined;
        Drafter.fillFreshPositions(&metas, &fresh, &first, &pos_buf);
        const want_pos = [_]i32{ 597, 598, 599, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699, 0, 1, 2, 3, 4 };
        try testing.expectEqualSlices(i32, &want_pos, &pos_buf);
    }
}

test "mlx-free: dflash2: the draft's levers open on the drafter's step record, never on a prompt's" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    try testing.expectEqual(@as(c_int, 16), topkShards());
    registry.testInt(.DFLASH_SHARDS, 32);
    try testing.expectEqual(@as(c_int, 32), topkShards());
    // DFLASH_DIRECT (on by default) was read with no gate: a prompt's record now never takes it.
    {
        var f: registry.Fwd = .{ .phase = .prompt, .rows = 8 };
        const prev = registry.enter(&f);
        defer registry.leave(prev);
        try testing.expect(registry.take(.DFLASH_DIRECT) == null);
    }
    {
        var f = draftFwd(8, 1, false);
        const prev = registry.enter(&f);
        defer registry.leave(prev);
        try testing.expect(registry.take(.DFLASH_DIRECT) != null);
    }
}

test "mlx-free: dflash2 DraftLinear presence and rfPathFor's choice by rows, K and readiness" {
    const dummy_ptr: ?*anyopaque = @ptrFromInt(8);
    var dl_t: DraftLinear = .{ .linear_t = .{ .w = .{ .ctx = dummy_ptr } } };
    try testing.expect(dl_t.isPresent());
    dl_t.deinitIfRf();
    try testing.expect(dl_t.isPresent());
    const rw: hint8_trunk.RfWeight = .{
        .wq = .{ .ctx = dummy_ptr },
        .ws = .{ .ctx = dummy_ptr },
        .n = 256,
        .w_n = 256,
        .k = 2304,
    };
    const r17: load_plan.Route = .{ .comp = .dflash, .narrow_min = 17 };
    const r9: load_plan.Route = .{ .comp = .dflash, .narrow_min = 9 };
    try testing.expectEqual(RfPath.gemv_rot, rfPathFor(&rw, r17, 1, 2304, .bfloat16));
    try testing.expectEqual(RfPath.gemv_rot, rfPathFor(&rw, r9, 7, 2304, .bfloat16));
    try testing.expectEqual(RfPath.none, rfPathFor(&rw, r9, 7, 1024, .bfloat16));
    try testing.expectEqual(RfPath.none, rfPathFor(&rw, r9, 0, 2304, .bfloat16));
    const rw_bad_k: hint8_trunk.RfWeight = .{
        .wq = .{ .ctx = dummy_ptr },
        .ws = .{ .ctx = dummy_ptr },
        .n = 256,
        .w_n = 256,
        .k = 128,
    };
    try testing.expectEqual(RfPath.none, rfPathFor(&rw_bad_k, r17, 4, 128, .bfloat16));
    const rw_unready: hint8_trunk.RfWeight = .{ .n = 256, .w_n = 256, .k = 2304 };
    try testing.expectEqual(RfPath.none, rfPathFor(&rw_unready, r17, 4, 2304, .bfloat16));
}

test "gpu-h8: dflash2 slim parity across ctx sharing, lm_head+sel sharing, and tree meta" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const gs = mlx.gpuStream();
    var g0 = Graph.init(al, gs);
    defer g0.deinit();
    const scope = registry.testScope();
    defer scope.end();
    registry.testSet(.DFLASH, "cached");
    registry.testSet(.LM_HEAD, "cached");

    const H: c_int = 256;
    const Q: c_int = 256;
    const KV: c_int = 128;
    const F: c_int = 256;
    const V: c_int = 256;
    const B: c_int = 8;
    const G: c_int = H / 16;

    var seed_st: u64 = 0x51a9;
    const nextSeed = struct {
        fn of(state: *u64) u64 {
            state.* +%= 0x9E3779B97F4A7C15;
            return state.*;
        }
    }.of;

    var d_layers: [3]Layer = undefined;
    var built_layers: usize = 0;
    defer {
        for (d_layers[0..built_layers]) |*L| {
            for ([_]*DraftLinear{ &L.q, &L.k, &L.v, &L.kv, &L.qkv, &L.o, &L.gate, &L.up, &L.gate_up, &L.down, &L.attn.proj, &L.mlp.proj }) |dl| {
                dl.deinitIfRf();
            }
        }
    }

    for (&d_layers) |*L| {
        const lq: Linear = .{ .w = try randBf16(&g0, &.{ Q, H }, 0.06, nextSeed(&seed_st)) };
        const lk: Linear = .{ .w = try randBf16(&g0, &.{ KV, H }, 0.06, nextSeed(&seed_st)) };
        const lv: Linear = .{ .w = try randBf16(&g0, &.{ KV, H }, 0.06, nextSeed(&seed_st)) };
        const lo: Linear = .{ .w = try randBf16(&g0, &.{ H, Q }, 0.06, nextSeed(&seed_st)) };
        const lgate: Linear = .{ .w = try randBf16(&g0, &.{ F, H }, 0.06, nextSeed(&seed_st)) };
        const lup: Linear = .{ .w = try randBf16(&g0, &.{ F, H }, 0.06, nextSeed(&seed_st)) };
        const ldn: Linear = .{ .w = try randBf16(&g0, &.{ H, F }, 0.06, nextSeed(&seed_st)) };
        const lat: Linear = .{ .w = try randBf16(&g0, &.{ 2 * 2 * G, H }, 0.02, nextSeed(&seed_st)) };
        const lmlp: Linear = .{ .w = try randBf16(&g0, &.{ 2 * 2 * G, H }, 0.02, nextSeed(&seed_st)) };
        try ops.evalMany(&.{ lq.w, lk.w, lv.w, lo.w, lgate.w, lup.w, ldn.w, lat.w, lmlp.w });
        L.* = .{
            .in_norm = try randNorm(&g0, H, nextSeed(&seed_st)),
            .post_norm = try randNorm(&g0, H, nextSeed(&seed_st)),
            .q_norm = try randNorm(&g0, 128, nextSeed(&seed_st)),
            .k_norm = try randNorm(&g0, 128, nextSeed(&seed_st)),
            .kv = try Drafter.rfJoined(&.{ &lk, &lv }, gs),
            .qkv = try Drafter.rfJoined(&.{ &lq, &lk, &lv }, gs),
            .o = try Drafter.rfSingle(&lo, gs),
            .gate_up = try Drafter.rfJoined(&.{ &lgate, &lup }, gs),
            .down = try Drafter.rfSingle(&ldn, gs),
            .attn = .{ .base = try randBf16(&g0, &.{ 2, 2, H }, 0.3, nextSeed(&seed_st)), .proj = try Drafter.rfSingle(&lat, gs) },
            .mlp = .{ .base = try randBf16(&g0, &.{ 2, 2, H }, 0.3, nextSeed(&seed_st)), .proj = try Drafter.rfSingle(&lmlp, gs) },
        };
        built_layers += 1;
    }

    const fc_lin: Linear = .{ .w = try randBf16(&g0, &.{ H, 2 * H }, 0.04, nextSeed(&seed_st)) };
    const sel_lin: Linear = .{ .w = try randBf16(&g0, &.{ 256, H }, 0.02, nextSeed(&seed_st)) };
    const head_lin: Linear = .{ .w = try randBf16(&g0, &.{ V, H }, 0.06, nextSeed(&seed_st)) };
    try ops.evalMany(&.{ fc_lin.w, sel_lin.w, head_lin.w });

    var d: Drafter = .{
        .cfg = .{ .layers = d_layers.len, .heads = 2, .kv_heads = 1, .head_dim = 128, .intermediate = F, .window = 64, .block = B, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 256, .top_k = 16, .softcap = 30 },
        .hidden = @intCast(H),
        .s = gs,
        .layers = &d_layers,
    };
    d.fc = try Drafter.rfSingle(&fc_lin, gs);
    defer d.fc.deinitIfRf();
    d.sel = try Drafter.rfSingle(&sel_lin, gs);
    defer d.sel.deinitIfRf();
    d.hidden_norm = try randNorm(&g0, H, nextSeed(&seed_st));
    d.norm = try randNorm(&g0, H, nextSeed(&seed_st));
    d.pred = try randBf16(&g0, &.{ V, 256 }, 0.3, nextSeed(&seed_st));
    d.succ = try randBf16(&g0, &.{ V, 256 }, 0.3, nextSeed(&seed_st));
    d.mask = try randBf16(&g0, &.{ 1, 1, H }, 1.0, nextSeed(&seed_st));
    d.unit = try g0.ones(&.{max_lanes * B * 2 * 128}, .float32);
    const pbuf = try al.alloc(f32, 128);
    defer al.free(pbuf);
    for (pbuf, 0..) |*px, idx| px.* = if (idx < 64) 1.0 else 0.0;
    d.rope_probe = try g0.fromSlice(f32, pbuf, &.{ 1, 1, 1, 128 });
    d.eps_arr = try g0.fromSlice(f32, &.{d.cfg.eps}, &.{1});
    d.eps_scalar = try g0.scalar(d.cfg.eps, .float32);
    d.scale_arr = try g0.scalar(1.0 / @sqrt(@as(f32, 128.0)), .float32);
    d.cap_arr = try g0.fromSlice(f32, &.{d.cfg.softcap}, &.{1});
    const zeros_copy: [Drafter.max_copy]i32 = @splat(0);
    d.zero_copy_ids_1 = try g0.fromSlice(i32, &zeros_copy, &.{ 1, Drafter.max_copy });
    d.zero_copy_len_1 = try g0.fromSlice(i32, &.{0}, &.{1});
    d.zero_copy_rate_1 = try g0.fromSlice(f32, &.{0}, &.{1});
    const neg1_stops: [16]i32 = @splat(-1);
    d.neg1_stops = try g0.fromSlice(i32, &neg1_stops, &.{16});

    var head_rf = (try hint8_trunk.quantizeLinearRfPadded(&head_lin, gs)).?;
    defer head_rf.deinit();
    const head_w: layers_mod.HeadWeight = .{ .hint8_rf = head_rf };

    const T: c_int = 48;
    const taps = try randBf16(&g0, &.{ 1, T, 2 * H }, 1.0, nextSeed(&seed_st));
    const anchor = try randBf16(&g0, &.{ 1, 1, H }, 1.0, nextSeed(&seed_st));
    try ops.evalMany(&.{ taps, anchor });

    // 1) blockRowsBatch bit-exactness across total_fresh regimes (1, 5, 20, 40).
    for ([_]c_int{ 1, 5, 20, 40 }) |tf| {
        const noise_1 = try randBf16(&g0, &.{ 1, B, H }, 1.0, nextSeed(&seed_st));
        try ops.evalMany(&.{noise_1});
        var got_bytes: [2][]u8 = undefined;
        for ([_]i32{ 0, 1 }, &got_bytes) |flag, *out_b| {
            registry.testBool(.DFLASH_SLIM, flag != 0);
            var gr = Graph.init(al, gs);
            defer gr.deinit();
            const sl_taps = try gr.sliceAxis(taps, 1, T - tf, T);
            const y_rows = try d.blockRowsBatch(&gr, noise_1, &.{.{ .taps = sl_taps, .position = 100 + tf, .cache = null }});
            out_b.* = try hostBytes(&gr, y_rows);
        }
        defer {
            al.free(got_bytes[0]);
            al.free(got_bytes[1]);
        }
        try testing.expectEqualSlices(u8, got_bytes[0], got_bytes[1]);
    }

    // 2) draftBatch + draftTreeBatch bit-exactness (1 lane: M=7 gemv_rot + zero-copy/empty-stops reuse,
    //    and 3 lanes: M=21 small_q + non-empty copy/stops).
    for ([_]usize{ 1, 3 }) |nl| {
        var got_pair: [2][6][]u8 = undefined;
        for ([_]i32{ 0, 1 }, &got_pair) |flag, *out_arrs| {
            registry.testBool(.DFLASH_SLIM, flag != 0);
            var gr = Graph.init(al, gs);
            defer gr.deinit();
            var dl_buf: [3]Drafter.DraftLane = undefined;
            var tl_buf: [3]Drafter.TreeLane = undefined;
            for (0..nl) |idx| {
                const pos_i: c_int = 120 + @as(c_int, @intCast(idx));
                const sl_taps = try gr.sliceAxis(taps, 1, 0, 12);
                const t1_arr = try gr.fromSlice(i32, &.{@intCast(10 + idx)}, &.{1});
                dl_buf[idx] = .{ .t1 = t1_arr, .anchor = anchor, .taps = sl_taps, .position = pos_i, .cache = null, .steps = 7 };
                tl_buf[idx] = .{
                    .t1 = @intCast(10 + idx),
                    .anchor = anchor,
                    .taps = sl_taps,
                    .position = pos_i,
                    .cache = null,
                    .copy = if (nl == 1) &.{} else &.{ 3, 4, 5 },
                };
            }
            var blocks: [3]bundled.Drafter.Block = undefined;
            try d.draftBatch(&gr, dl_buf[0..nl], null, &head_w, V, blocks[0..nl]);
            const stops_slice: []const u32 = if (nl == 1) &.{} else &.{2};
            const tb = try d.draftTreeBatch(&gr, tl_buf[0..nl], &head_w, V, B, 4, stops_slice);
            var tok_parts: [3]Array = undefined;
            var sure_parts: [3]Array = undefined;
            for (0..nl) |idx| {
                tok_parts[idx] = blocks[idx].tokens;
                sure_parts[idx] = blocks[idx].confidence;
            }
            const toks = if (nl == 1) tok_parts[0] else try gr.concat(tok_parts[0..nl], 0);
            const sure = if (nl == 1) sure_parts[0] else try gr.concat(sure_parts[0..nl], 0);
            for ([_]Array{ toks, sure, tb.tokens, tb.parent, tb.next_q, tb.scores }, out_arrs) |arr, *dst| {
                dst.* = try hostBytes(&gr, arr);
            }
        }
        defer for (got_pair) |row| for (row) |buf| al.free(buf);
        for (got_pair[0], got_pair[1]) |b0, b1| try testing.expectEqualSlices(u8, b0, b1);
    }
}

// Bar: DFLASH_TOP16_FAST's shard kernel gives the default shard kernel's candidates and logits bit for bit, at both
// shard counts, with and without the tail's softmax sum, on a row whose 16 best columns are all one thread's (its four
// registers overflow, so the exact rescan runs), a row of ties (lowest id first) and random rows, at an unaligned row
// stride (the vector loads' fallback).
test "gpu-h8: dflash2: DFLASH_TOP16_FAST keeps the shard kernel's candidates and logits" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    defer registry.testReset();
    var fwd: registry.Fwd = .{ .phase = .step, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const gs = mlx.gpuStream();
    var g = Graph.init(testing.allocator, gs);
    defer g.deinit();
    const d: Drafter = .{ .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .intermediate = 2, .window = 16, .block = 2, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 2, .rank = 4, .top_k = 16, .softcap = 30 }, .hidden = 6, .s = gs };
    const K: usize = 16;
    const n_rows: usize = 4;
    for ([_][2]c_int{ .{ 1023, 1025 }, .{ 65539, 65541 } }) |vs| {
        const V = vs[0];
        const stride = vs[1];
        const st: usize = @intCast(stride);
        const buf = try gpa.alloc(f32, n_rows * st);
        defer gpa.free(buf);
        var prng = std.Random.DefaultPrng.init(0x7016);
        const rng = prng.random();
        for (0..n_rows) |row| for (0..st) |col| {
            buf[row * st + col] = if (col >= @as(usize, @intCast(V)))
                999.0
            else switch (row) {
                // Thread 0 of shard 0 reads columns 4j..4j+3 + 1024 i: the 16 best of the row.
                0 => if (col < 4096 and col % 1024 < 4) 50.0 - @as(f32, @floatFromInt((col / 1024) * 4 + col % 1024)) * 0.25 else rng.floatNorm(f32) * 0.5,
                1 => 1.5,
                else => rng.floatNorm(f32) * 3.0,
            };
        };
        const raw = try g.astype(try g.fromSlice(f32, buf, &.{ 2, 2, stride }), .bfloat16);
        for ([_]i64{ 16, 32 }) |shards| for ([_]bool{ false, true }) |full_z| {
            registry.testInt(.DFLASH_SHARDS, shards);
            registry.testBool(.DFLASH_TOP16_FAST, false);
            const want = try d.topCandidatesWithTail(&g, raw, V, full_z, .{});
            registry.testBool(.DFLASH_TOP16_FAST, true);
            const got = try d.topCandidatesWithTail(&g, raw, V, full_z, .{});
            try ops.evalMany(&.{ want.cands, want.vals, got.cands, got.vals });
            const wc = mlx.mlx_array_data_int32(want.cands).?[0 .. n_rows * K];
            const gc = mlx.mlx_array_data_int32(got.cands).?[0 .. n_rows * K];
            try testing.expectEqualSlices(i32, wc, gc);
            const wv = mlx.mlx_array_data_float32(want.vals).?[0 .. n_rows * K];
            const gv = mlx.mlx_array_data_float32(got.vals).?[0 .. n_rows * K];
            for (wv, gv) |a, b| try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
            // The tie row keeps the lowest ids, in order.
            for (0..K) |i| try testing.expectEqual(@as(i32, @intCast(i)), gc[K + i]);
            if (full_z) {
                try ops.evalMany(&.{ want.tail_lse, got.tail_lse });
                const wl = mlx.mlx_array_data_float32(want.tail_lse).?[0..n_rows];
                const gl = mlx.mlx_array_data_float32(got.tail_lse).?[0..n_rows];
                // The tail's sum runs over other column chunks: the same terms in another f32 order.
                for (wl, gl) |a, b| try testing.expectApproxEqRel(a, b, 1e-5);
            }
        };
    }
}

// Bar: mask.metal's masked score on the draft's top-k: a row whose every logit is suppressed (INK_MASKED) has 16 empty
// slots (value INK_MASKED; the test does not fix an empty slot's id) and no tail (INK_MASKED), and a row with 5 live logits has
// them first, best first, then empty slots; on the shard kernel and on DFLASH_TOP16_FAST alike, nothing NaN.
test "gpu-h8: mask rule: dflash top-16 gives a fully masked row empty slots and no tail, on both shard kernels" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    defer registry.testReset();
    var fwd: registry.Fwd = .{ .phase = .step, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const gs = mlx.gpuStream();
    var g = Graph.init(testing.allocator, gs);
    defer g.deinit();
    const d: Drafter = .{ .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .intermediate = 2, .window = 16, .block = 2, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 2, .rank = 4, .top_k = 16, .softcap = 30 }, .hidden = 6, .s = gs };
    const K: usize = 16;
    const n_rows: usize = 4;
    const V: c_int = 65539;
    const stride: c_int = 65541;
    const st: usize = @intCast(stride);
    const live_ids = [_]usize{ 70, 1029, 4096, 33000, 65538 };
    const live_vals = [_]f32{ 4.0, 3.5, 3.0, 2.5, 2.0 };
    const buf = try gpa.alloc(f32, n_rows * st);
    defer gpa.free(buf);
    var prng = std.Random.DefaultPrng.init(0x3a5d);
    const rng = prng.random();
    for (0..n_rows) |row| for (0..st) |col| {
        buf[row * st + col] = if (col >= @as(usize, @intCast(V))) 999.0 else switch (row) {
            0, 1 => -std.math.inf(f32),
            else => rng.floatNorm(f32) * 3.0,
        };
    };
    for (live_ids, live_vals) |id, v| buf[st + id] = v;
    const raw = try g.astype(try g.fromSlice(f32, buf, &.{ 2, 2, stride }), .bfloat16);
    for ([_]i64{ 16, 32 }) |shards| for ([_]bool{ false, true }) |full_z| for ([_]bool{ false, true }) |fast| {
        registry.testInt(.DFLASH_SHARDS, shards);
        registry.testBool(.DFLASH_TOP16_FAST, fast);
        const top = try d.topCandidatesWithTail(&g, raw, V, full_z, .{});
        try ops.evalMany(&.{ top.cands, top.vals });
        const ids = mlx.mlx_array_data_int32(top.cands).?[0 .. n_rows * K];
        const vals = mlx.mlx_array_data_float32(top.vals).?[0 .. n_rows * K];
        for (vals) |v| try testing.expect(!std.math.isNan(v));
        for (0..K) |i| {
            try testing.expect(std.math.isNegativeInf(vals[i]));
            if (i < live_ids.len) {
                try testing.expectEqual(@as(i32, @intCast(live_ids[i])), ids[K + i]);
                try testing.expect(std.math.isFinite(vals[K + i]));
            } else try testing.expect(std.math.isNegativeInf(vals[K + i]));
        }
        if (full_z) {
            try ops.eval(top.tail_lse);
            const tl = mlx.mlx_array_data_float32(top.tail_lse).?[0..n_rows];
            try testing.expect(std.math.isNegativeInf(tl[0]));
            for (tl) |x| try testing.expect(!std.math.isNan(x));
        }
    };
    std.debug.print("gpu-h8: mask rule: dflash_top16_shard, _fast and _merge: a fully masked row gives empty slots and no tail: ran on the GPU\n", .{});
}

// Bar: DFLASH_BATCH and DFLASH_BATCH_NARROW_MIN_M are a batched draft's: a one-lane draft gives the same block rows and
// the same tree, byte for byte, with both rows set as with both off (their gates and the plan's batched threshold read
// the draft's lanes); a three-lane draft with both set runs and proposes tokens of the vocabulary.
test "gpu-h8: dflash2: DFLASH_BATCH and DFLASH_BATCH_NARROW_MIN_M leave a one-lane draft's bytes" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const gs = mlx.gpuStream();
    var g0 = Graph.init(al, gs);
    defer g0.deinit();
    const scope = registry.testScope();
    defer scope.end();
    defer registry.testReset();
    // DFLASH_BATCH is int8-only, so both arms run under the int8 preset; its 4-bit drafter width goes back to auto,
    // which the int8 drafter (DFLASH=cached) needs.
    registry.testInt8Preset();
    registry.testSet(.DFLASH_BITS, "auto");
    registry.testSet(.DFLASH, "cached");
    registry.testSet(.LM_HEAD, "cached");

    const H: c_int = 256;
    const Q: c_int = 256;
    const KV: c_int = 128;
    const F: c_int = 256;
    const V: c_int = 512;
    const B: c_int = 8;
    const G: c_int = H / 16;
    var seed_st: u64 = 0xba7c;
    const nextSeed = struct {
        fn of(state: *u64) u64 {
            state.* +%= 0x9E3779B97F4A7C15;
            return state.*;
        }
    }.of;

    var d_layers: [1]Layer = undefined;
    var built_layers: usize = 0;
    defer for (d_layers[0..built_layers]) |*L| {
        for ([_]*DraftLinear{ &L.q, &L.k, &L.v, &L.kv, &L.qkv, &L.o, &L.gate, &L.up, &L.gate_up, &L.down, &L.attn.proj, &L.mlp.proj }) |dl| dl.deinitIfRf();
    };
    for (&d_layers) |*L| {
        const lq: Linear = .{ .w = try randBf16(&g0, &.{ Q, H }, 0.06, nextSeed(&seed_st)) };
        const lk: Linear = .{ .w = try randBf16(&g0, &.{ KV, H }, 0.06, nextSeed(&seed_st)) };
        const lv: Linear = .{ .w = try randBf16(&g0, &.{ KV, H }, 0.06, nextSeed(&seed_st)) };
        const lo: Linear = .{ .w = try randBf16(&g0, &.{ H, Q }, 0.06, nextSeed(&seed_st)) };
        const lgate: Linear = .{ .w = try randBf16(&g0, &.{ F, H }, 0.06, nextSeed(&seed_st)) };
        const lup: Linear = .{ .w = try randBf16(&g0, &.{ F, H }, 0.06, nextSeed(&seed_st)) };
        const ldn: Linear = .{ .w = try randBf16(&g0, &.{ H, F }, 0.06, nextSeed(&seed_st)) };
        const lat: Linear = .{ .w = try randBf16(&g0, &.{ 2 * 2 * G, H }, 0.02, nextSeed(&seed_st)) };
        const lmlp: Linear = .{ .w = try randBf16(&g0, &.{ 2 * 2 * G, H }, 0.02, nextSeed(&seed_st)) };
        try ops.evalMany(&.{ lq.w, lk.w, lv.w, lo.w, lgate.w, lup.w, ldn.w, lat.w, lmlp.w });
        L.* = .{
            .in_norm = try randNorm(&g0, H, nextSeed(&seed_st)),
            .post_norm = try randNorm(&g0, H, nextSeed(&seed_st)),
            .q_norm = try randNorm(&g0, 128, nextSeed(&seed_st)),
            .k_norm = try randNorm(&g0, 128, nextSeed(&seed_st)),
            .kv = try Drafter.rfJoined(&.{ &lk, &lv }, gs),
            .qkv = try Drafter.rfJoined(&.{ &lq, &lk, &lv }, gs),
            .o = try Drafter.rfSingle(&lo, gs),
            .gate_up = try Drafter.rfJoined(&.{ &lgate, &lup }, gs),
            .down = try Drafter.rfSingle(&ldn, gs),
            .attn = .{ .base = try randBf16(&g0, &.{ 2, 2, H }, 0.3, nextSeed(&seed_st)), .proj = try Drafter.rfSingle(&lat, gs) },
            .mlp = .{ .base = try randBf16(&g0, &.{ 2, 2, H }, 0.3, nextSeed(&seed_st)), .proj = try Drafter.rfSingle(&lmlp, gs) },
        };
        built_layers += 1;
    }
    const fc_lin: Linear = .{ .w = try randBf16(&g0, &.{ H, 2 * H }, 0.04, nextSeed(&seed_st)) };
    const sel_lin: Linear = .{ .w = try randBf16(&g0, &.{ 256, H }, 0.02, nextSeed(&seed_st)) };
    const head_lin: Linear = .{ .w = try randBf16(&g0, &.{ V, H }, 0.06, nextSeed(&seed_st)) };
    try ops.evalMany(&.{ fc_lin.w, sel_lin.w, head_lin.w });
    var d: Drafter = .{
        .cfg = .{ .layers = d_layers.len, .heads = 2, .kv_heads = 1, .head_dim = 128, .intermediate = F, .window = 64, .block = B, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 256, .top_k = 16, .softcap = 30 },
        .hidden = @intCast(H),
        .s = gs,
        .layers = &d_layers,
    };
    d.fc = try Drafter.rfSingle(&fc_lin, gs);
    defer d.fc.deinitIfRf();
    d.sel = try Drafter.rfSingle(&sel_lin, gs);
    defer d.sel.deinitIfRf();
    d.hidden_norm = try randNorm(&g0, H, nextSeed(&seed_st));
    d.norm = try randNorm(&g0, H, nextSeed(&seed_st));
    d.pred = try randBf16(&g0, &.{ V, 256 }, 0.3, nextSeed(&seed_st));
    d.succ = try randBf16(&g0, &.{ V, 256 }, 0.3, nextSeed(&seed_st));
    d.mask = try randBf16(&g0, &.{ 1, 1, H }, 1.0, nextSeed(&seed_st));
    d.unit = try g0.ones(&.{max_lanes * B * 2 * 128}, .float32);
    var head_rf = (try hint8_trunk.quantizeLinearRfPadded(&head_lin, gs)).?;
    defer head_rf.deinit();
    const head_w: layers_mod.HeadWeight = .{ .hint8_rf = head_rf };

    const T: c_int = 48;
    const taps = try randBf16(&g0, &.{ 1, T, 2 * H }, 1.0, nextSeed(&seed_st));
    const anchor = try randBf16(&g0, &.{ 1, 1, H }, 1.0, nextSeed(&seed_st));
    const noise = try randBf16(&g0, &.{ 1, B, H }, 1.0, nextSeed(&seed_st));
    try ops.evalMany(&.{ taps, anchor, noise, d.hidden_norm, d.norm, d.pred, d.succ, d.mask, d.unit });

    // One lane, the rows off and then both set: the block rows (40 fresh context rows: the narrow and int8 GEMM routes)
    // and the tree, byte for byte.
    var got: [2][3][]u8 = undefined;
    var filled: usize = 0;
    defer for (got[0..filled]) |set| for (set) |b| al.free(b);
    for (0..2) |on| {
        registry.testBool(.DFLASH_BATCH, on == 1);
        registry.testInt(.DFLASH_BATCH_NARROW_MIN_M, if (on == 1) 9 else null);
        var gr = Graph.init(al, gs);
        defer gr.deinit();
        const sl_taps = try gr.sliceAxis(taps, 1, T - 40, T);
        const rows = try d.blockRowsBatch(&gr, noise, &.{.{ .taps = sl_taps, .position = 140, .cache = null }});
        const tb = try d.draftTreeBatch(&gr, &.{.{ .t1 = 7, .anchor = anchor, .taps = sl_taps, .position = 140, .cache = null }}, &head_w, V, B, 4, &.{});
        got[on] = .{ try hostBytes(&gr, rows), try hostBytes(&gr, tb.tokens), try hostBytes(&gr, tb.scores) };
        filled += 1;
    }
    for (got[0], got[1]) |a, b| try testing.expectEqualSlices(u8, a, b);

    // Three lanes with both set: the batched paths run, and every proposed token is a vocabulary id.
    {
        var gr = Graph.init(al, gs);
        defer gr.deinit();
        var lanes: [3]Drafter.TreeLane = undefined;
        for (&lanes, 0..) |*ln, j| {
            const tf: c_int = 12 + 12 * @as(c_int, @intCast(j));
            ln.* = .{ .t1 = @intCast(7 + j), .anchor = anchor, .taps = try gr.sliceAxis(taps, 1, T - tf, T), .position = 100 + tf, .cache = null };
        }
        const tb = try d.draftTreeBatch(&gr, &lanes, &head_w, V, B, 4, &.{});
        try ops.evalMany(&.{tb.tokens});
        const toks = mlx.mlx_array_data_int32(tb.tokens).?[0..@intCast(3 * B)];
        for (toks) |tk| try testing.expect(tk >= 0 and tk < V);
    }
}
