//! A tensor rank's MoE over a round's rows: MXFP4 routed experts and an MXFP8 shared one. Up to four rows take a gate/up
//! and a down launch that go row by row. More rows take the twin launches, which go expert by expert and read each routed
//! expert once, with the first two's products, sums and rounding. At 3, 4 and 6 rows the gate/up is a launch of its own that
//! reads each expert once and needs no plan (`runOnce`), in the same words.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/moe_fp4.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const inside = @import("../inside.zig");

const A = mlx.mlx_array;

pub const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_up.metal");
pub const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_down.metal");
/// `DOWN_SOURCE` for one row and NC = 8, two columns to four lanes: an activation is read once for both, and the shared
/// expert's two columns have a simdgroup each. A column's units, their order and its reduction (index bit 1, then bit 0) are `DOWN_SOURCE`'s.
pub const DOWN_TWINS_SOURCE = dsv41.patched(
    dsv41.replaced(DOWN_SOURCE, "const uint r = threadgroup_position_in_grid.y;", "threadgroup_barrier(", kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_down_twins.metal") ++ "\n"),
    "lane < uint(NC * HC)",
    "lane < uint(2 * NC * HC)",
);
/// `DOWN_TWINS_SOURCE` for a stream of one copy: the group's sixteen values go out as whole words, and the last group rings for the CPU
/// where `out` crosses to it (inside.zig).
pub const DOWN_RING_SOURCE = blk: {
    var t: [:0]const u8 = DOWN_TWINS_SOURCE;
    for ([_][2][]const u8{
        .{ "if (sgi == 0 && lane < uint(2 * NC * HC)) {", "threadgroup T made[2 * NC];\nif (sgi == 0 && lane < uint(2 * NC * HC)) {" },
        .{ "  out[(r * HC + h) * N + d] = T(", "  made[lane] = T(" },
    }) |p| t = dsv41.patched(t, p[0], p[1]);
    break :blk t ++ "\n" ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_down_ring.metal");
};
pub const HEADER = kernelSource("plugins/deepseek_v41/kernels/dec_moe_up_header.metal") ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_header.metal");
/// Rows the two launches take (`moeFused`).
pub const max_rows = dsv41.region_rows;

/// The rows the twin launches take (`moeTwin`).
pub const twin_rows = 64;
pub const twin_from = 5;
const twin_threads = 256;
/// The most rows whose `down` runs in groups of `small_threads`: 5 and 6 rows took 42 us a round less on two M5 Ultra. Prompts and wide rounds in pieces
/// keep `twin_threads`.
const small_rows = 8;
const small_threads = 64;

pub const TWIN_HEADER = HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_header.metal");
/// By bradleypeters (CommunityServe/plugins#142): `UP_SOURCE` with each routed expert read once, and no plan before it.
pub const ONCE_UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_once_up.metal");
const TWIN_PLAN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_plan.metal");
const TWIN_UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_up.metal");
const PACK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_pack.metal");
const PACKED_UP_SOURCE = dsv41.patched(TWIN_UP_SOURCE, "row, x, sl, wt", "row, interleaved, sl, wt");
pub const TWIN_DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_down.metal");
const TWIN_SUM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_sum.metal");
/// `TWIN_HEADER` for routed scales of four bits (`moe_nax.packScales`): byte i / 2 of a weight row holds its scales i and i + 1, the even one low, and the
/// high half of each is 7. The shared expert's scales stay bytes.
pub const NIB_HEADER = blk: {
    var t: [:0]const u8 = TWIN_HEADER;
    for ([_][2][]const u8{
        .{ "// One unit's dot: the 32 codes", "// Scale `i` of the weight row whose packed scales begin at `s`.\ninline uint dec_fp4_nib(const device uint8_t* s, uint i) { return 0x70u | ((uint(s[i >> 1]) >> (4u * (i & 1u))) & 15u); }\n\n// One unit's dot: the 32 codes" },
        .{ "s0 = sc + row * KG + lane;", "s0 = sc + row * (KG / 2);" },
        .{ "s1 = sc + (row + N) * KG + lane;", "s1 = sc + (row + N) * (KG / 2);" },
        .{ "uint(s0[32 * k])", "dec_fp4_nib(s0, 32 * k + lane)" },
        .{ "uint(s1[32 * k])", "dec_fp4_nib(s1, 32 * k + lane)" },
        .{ "uint8_t* sp = sc + row * (K / 32);", "uint8_t* sp = sc + row * (K / 64);" },
        .{ "dec_fp4_scale(uint(sp[u]))", "dec_fp4_scale(dec_fp4_nib(sp, u))" },
        .{ "sq = sc + row * KG + lane;", "sq = sc + row * (KG / 2);" },
        .{ "uint(sq[at * KG + 32 * k])", "dec_fp4_nib(sq + at * (KG / 2), 32 * k + lane)" },
        .{ "sp[q] = sc + row * (K / 32);", "sp[q] = sc + row * (K / 64);" },
        .{ "dec_fp4_scale(uint(sp[q][u]))", "dec_fp4_scale(dec_fp4_nib(sp[q], u))" },
        .{ "sq = sc + row0 * (K / 32);", "sq = sc + row0 * (K / 64);" },
        .{ "uint(sq[ra * NU + u0])", "dec_fp4_nib(sq + ra * (NU / 2), u0)" },
        .{ "uint(sq[rb * NU + u0])", "dec_fp4_nib(sq + rb * (NU / 2), u0)" },
        .{ "uint(sq[ra * NU + u0 + 4])", "dec_fp4_nib(sq + ra * (NU / 2), u0 + 4)" },
        .{ "uint(sq[rb * NU + u0 + 4])", "dec_fp4_nib(sq + rb * (NU / 2), u0 + 4)" },
        .{ "uint(sq[ra * NU + u])", "dec_fp4_nib(sq + ra * (NU / 2), u)" },
        .{ "uint(sq[rb * NU + u])", "dec_fp4_nib(sq + rb * (NU / 2), u)" },
    }) |p| t = dsv41.patched(t, p[0], p[1]);
    break :blk t;
};

pub const UP_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "wts", "lim" };
pub const DOWN_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "res", "post", "comb" };
const TWIN_PLAN_INS = [_][*:0]const u8{"inds"};
const TWIN_UP_INS = UP_INS ++ [_][*:0]const u8{"plan"};
pub const TWIN_DOWN_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "plan" };
const TWIN_SUM_INS = [_][*:0]const u8{ "parts", "res", "post", "comb" };
/// Threads a threadgroup of the gate/up launch: two simdgroups.
const up_threads = 64;

/// The pipelines and the swiglu clamp they read (`dsv4_swiglu_limit`).
pub const Kernels = struct {
    up: mlx.mlx_fast_metal_kernel,
    down: mlx.mlx_fast_metal_kernel,
    twin_plan: mlx.mlx_fast_metal_kernel,
    twin_up: mlx.mlx_fast_metal_kernel,
    twin_down: mlx.mlx_fast_metal_kernel,
    twin_sum: mlx.mlx_fast_metal_kernel,
    pack: mlx.mlx_fast_metal_kernel,
    packed_up: mlx.mlx_fast_metal_kernel,
    /// `DOWN_TWINS_SOURCE`.
    down_twins: mlx.mlx_fast_metal_kernel,
    /// `DOWN_RING_SOURCE`.
    down_ring: mlx.mlx_fast_metal_kernel,
    /// `ONCE_UP_SOURCE`.
    once_up: mlx.mlx_fast_metal_kernel,
    lim: A,
    /// Specializations for narrow routed products.
    few: Few,
    /// Packed scales for the current layer, when selected by `forCall`.
    nib: ?[2]A = null,

    pub fn deinit(self: Kernels) void {
        self.few.deinit();
        inline for (.{ self.up, self.down, self.twin_plan, self.twin_up, self.twin_down, self.twin_sum, self.pack, self.packed_up, self.down_twins, self.down_ring, self.once_up }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        _ = mlx.mlx_array_free(self.lim);
    }
};

/// Upper bound for the narrow kernels that read packed scales.
pub const few_rows = 32;

/// Use packed scales only for narrow products with an admitted copy.
pub fn nibRows(rows: usize) bool {
    return rows >= 2 and rows <= few_rows;
}

/// Narrow products using packed scales when available.
pub const Few = struct {
    /// On `NIB_HEADER`, in the order of `nib_names`.
    nib: [nib_names.len]mlx.mlx_fast_metal_kernel,

    /// The launches of `Kernels` that read routed scales in a call of 2 to `few_rows` rows.
    pub const nib_names = [_][:0]const u8{ "up", "down", "twin_up", "packed_up", "twin_down", "once_up" };

    pub fn build() !Few {
        return .{ .nib = try buildNib("_nib", NIB_HEADER) };
    }

    pub fn buildNib(comptime suffix: []const u8, comptime header: [:0]const u8) ![nib_names.len]mlx.mlx_fast_metal_kernel {
        const specs = .{
            .{ "up", &UP_INS, "out", UP_SOURCE },
            .{ "down", &DOWN_INS, "out", DOWN_SOURCE },
            .{ "twin_up", &TWIN_UP_INS, "out", TWIN_UP_SOURCE },
            .{ "packed_up", &(TWIN_UP_INS ++ [_][*:0]const u8{"interleaved"}), "out", PACKED_UP_SOURCE },
            .{ "twin_down", &TWIN_DOWN_INS, "parts", TWIN_DOWN_SOURCE },
            .{ "once_up", &UP_INS, "out", ONCE_UP_SOURCE },
        };
        var ks: [nib_names.len]mlx.mlx_fast_metal_kernel = undefined;
        var made: usize = 0;
        errdefer for (ks[0..made]) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
        inline for (specs, 0..) |sp, i| {
            if (comptime !std.mem.eql(u8, sp[0], nib_names[i])) @compileError("nib kernels out of order");
            ks[i] = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_" ++ sp[0] ++ suffix, sp[1], &.{sp[2]}, sp[3], header);
            made += 1;
        }
        return ks;
    }

    pub fn deinit(self: Few) void {
        for (self.nib) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }
};

/// Choose kernels and their matching scales together for this layer and row count.
fn forCall(kern: Kernels, ly: *const dsv41.Layer, rows: usize) Kernels {
    const few = kern.few;
    var k = kern;
    k.nib = if (nibRows(rows)) ly.experts.nib else null;
    if (k.nib != null) inline for (Few.nib_names, 0..) |slot, i| {
        @field(k, slot) = few.nib[i];
    };
    return k;
}

pub fn build(limit: f32) !Kernels {
    var ks: [11]mlx.mlx_fast_metal_kernel = undefined;
    var made: usize = 0;
    errdefer for (ks[0..made]) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    const specs = .{
        .{ "dsv41tp_dec_moe_fp4_up", &UP_INS, "out", UP_SOURCE, HEADER },
        .{ "dsv41tp_dec_moe_fp4_down", &DOWN_INS, "out", DOWN_SOURCE, HEADER },
        .{ "dsv41tp_dec_moe_fp4_twin_plan", &TWIN_PLAN_INS, "plan", TWIN_PLAN_SOURCE, "" },
        .{ "dsv41tp_dec_moe_fp4_twin_up", &TWIN_UP_INS, "out", TWIN_UP_SOURCE, TWIN_HEADER },
        .{ "dsv41tp_dec_moe_fp4_twin_down", &TWIN_DOWN_INS, "parts", TWIN_DOWN_SOURCE, TWIN_HEADER },
        .{ "dsv41tp_dec_moe_fp4_twin_sum", &TWIN_SUM_INS, "out", TWIN_SUM_SOURCE, "" },
        .{ "dsv41tp_dec_moe_fp4_pack", &[_][*:0]const u8{"x"}, "out", PACK_SOURCE, "" },
        .{ "dsv41tp_dec_moe_fp4_packed_up", &(TWIN_UP_INS ++ [_][*:0]const u8{"interleaved"}), "out", PACKED_UP_SOURCE, TWIN_HEADER },
        .{ "dsv41tp_dec_moe_fp4_down_twins", &DOWN_INS, "out", DOWN_TWINS_SOURCE, HEADER },
        .{ "dsv41tp_dec_moe_fp4_once_up", &UP_INS, "out", ONCE_UP_SOURCE, TWIN_HEADER },
    };
    inline for (specs) |sp| {
        ks[made] = try dsv41.buildKernel(sp[0], sp[1], &.{sp[2]}, sp[3], sp[4]);
        made += 1;
    }
    ks[made] = try inside.build("dsv41tp_dec_moe_fp4_down_ring", &DOWN_INS, &.{"out"}, DOWN_RING_SOURCE, HEADER, .{ .rings = &.{"out"} });
    made += 1;
    const few = try Few.build();
    return .{ .up = ks[0], .down = ks[1], .twin_plan = ks[2], .twin_up = ks[3], .twin_down = ks[4], .twin_sum = ks[5], .pack = ks[6], .packed_up = ks[7], .down_twins = ks[8], .once_up = ks[9], .down_ring = ks[10], .few = few, .lim = mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32) };
}

/// Rows from which the routed gate/up reads its inputs packed by lane.
const packed_from = 32;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dims(a: A, axis: usize) usize {
    return @intCast(mlx.getShape(a)[axis]);
}

/// The gate/up half of `h2`'s MoE (`h2` `[R, K]`, `idx` `[R, k]` u32, `wts` `[R, k]` f32; R <= `max_rows`) as
/// `[R, k + 1, N]`: slot j < k the clamped SwiGLU of row r's j-th expert times its weight, slot k the shared expert's.
/// Null where the layer's formats are not the served ones (routed mxfp4 group 32 with no biases, shared mxfp8, a bf16
/// stream) or the shape is not.
pub fn moeUp(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h2: A, idx: A, wts: A) !?A {
    var g = upArgs(m, ly, h2, idx, wts, max_rows) orelse return null;
    if (kern.nib) |s| g.s = s[0];
    if (servesOnce(g.rows)) return try runOnce(sc, kern, g, h2, idx, wts);
    return try runUp(sc, kern, g.rows, g.k, g.n, g.topk, h2, g.w, g.s, g.sw, g.ss, idx, wts);
}

/// A gate/up call both launches serve: its widths and the banks they bind (an expert bank's one-expert view).
pub const Up = struct { rows: usize, k: usize, n: usize, topk: usize, experts: usize, w: A, s: A, sw: A, ss: A };

/// `moeUp`'s checks.
pub fn upArgs(m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h2: A, idx: A, wts: A, cap: usize) ?Up {
    const gu = ly.experts.gu orelse return null;
    const sgu = ly.shared_gu orelse return null;
    if (gu.s.ctx == null or gu.b.ctx != null or sgu.s.ctx == null) return null;
    if (mlx.getShape(h2).len != 2 or mlx.getShape(idx).len != 2 or mlx.getShape(gu.w).len != 3) return null;
    const rows = dims(h2, 0);
    const k = dims(h2, 1);
    const topk = dims(idx, 1);
    const n2 = dims(gu.w, 1);
    if (rows < 1 or rows > cap or topk < 1 or topk > 16 or k == 0 or k % 1024 != 0 or n2 % 2 != 0) return null;
    if (dims(idx, 0) != rows or !std.mem.eql(c_int, mlx.getShape(idx), mlx.getShape(wts))) return null;
    if (gu.qp.mode != .mxfp4 or gu.qp.bits != 4 or gu.qp.group_size != 32 or dims(gu.w, 2) != k / 8 or dims(gu.s, 1) != n2 or dims(gu.s, 2) != k / 32) return null;
    if (sgu.qp.mode != .mxfp8 or sgu.qp.bits != 8 or sgu.qp.group_size != 32) return null;
    if (mlx.mlx_array_dtype(h2) != .bfloat16 or h2.ctx == null or m.act != .bfloat16) return null;
    if (mlx.mlx_array_dtype(gu.w) != .uint32 or mlx.mlx_array_dtype(gu.s) != .uint8) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_dtype(wts) != .float32) return null;
    const sw = mlx.getShape(sgu.w);
    const ss = mlx.getShape(sgu.s);
    if (sw.len != 2 or ss.len != 2 or sw[0] != ci(n2) or sw[1] != ci(k / 4) or ss[0] != ci(n2) or ss[1] != ci(k / 32)) return null;
    if (mlx.mlx_array_dtype(sgu.w) != .uint32 or mlx.mlx_array_dtype(sgu.s) != .uint8) return null;
    const vgu = if (ly.experts.views) |v| v[0] else gu;
    return .{ .rows = rows, .k = k, .n = n2 / 2, .topk = topk, .experts = dims(gu.w, 0), .w = vgu.w, .s = vgu.s, .sw = sgu.w, .ss = sgu.s };
}

/// The gate/up launch over arrays already checked.
pub fn runUp(sc: *dsv41.Scope, kern: Kernels, rows: usize, k: usize, n: usize, topk: usize, x: A, w: A, scales: A, sw: A, sscales: A, idx: A, wts: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(topk + 1), ci(n) }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * n * (topk * rows + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, up_threads, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "TOPK", topk } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ x, w, scales, sw, sscales, idx, wts, kern.lim };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.up, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The rows at which `runOnce` was faster on two M5 Ultra (30 December 2026). 1 and 5 rows showed nothing, 2 lost there, 8 on one Mac.
pub fn servesOnce(rows: usize) bool {
    return rows == 3 or rows == 4 or rows == 6;
}

/// `runUp` with each routed expert read once, in the same words. An expert has a slot a row at most, or takes further passes.
pub fn runOnce(sc: *dsv41.Scope, kern: Kernels, g: Up, x: A, idx: A, wts: A) !A {
    return twinLaunch(sc, kern.once_up, &.{ x, g.w, g.s, g.sw, g.ss, idx, wts, kern.lim }, &.{ ci(g.rows), ci(g.topk + 1), ci(g.n) }, .bfloat16, .{ 32 * g.n * (g.topk * g.rows + 1), 1 }, up_threads, &.{
        .{ "R", g.rows }, .{ "K", g.k }, .{ "N", g.n }, .{ "TOPK", g.topk }, .{ "RG", @min(g.rows, 4) },
    }, true);
}

/// Output columns a down threadgroup takes: the fewest whose lanes split a row's K / 32 units evenly (32 / NC lanes a
/// column), else 8; null where N or the combine's lanes (NC x hc) do not fit.
pub fn downCols(k: usize, n: usize, hc: usize) ?usize {
    const units = k / 32;
    const nc: usize = for ([_]usize{ 1, 2, 4, 8 }) |c| {
        if (units % (32 / c) == 0) break c;
    } else 8;
    if (n % nc != 0 or nc * hc > 32) return null;
    return nc;
}

/// x' `[R, hc, N]` = `hcExpand(x1, y, sp)` for y = the `idx` `[R, k]` experts' down rows plus the shared expert's over
/// `act` `[R, k + 1, K]` (what `moeUp` makes). Null where the kernel does not serve the call: the down bank is not
/// mxfp4 group 32, the shared is not mxfp8, the stream is not bf16, or K is not a multiple of 32.
pub fn moeDown(sc: *dsv41.Scope, kern: Kernels, ly: *const dsv41.Layer, act: A, idx: A, x1: A, sp: *const dsv41.Split) !?A {
    if (mlx.getShape(act).len != 3 or mlx.getShape(idx).len != 2) return null;
    const R = dims(act, 0);
    const topk = dims(idx, 1);
    if (dims(act, 1) != topk + 1 or dims(idx, 0) != R) return null;
    if (mlx.mlx_array_dtype(act) != .bfloat16 or mlx.mlx_array_dtype(idx) != .uint32) return null;
    var d = downArgs(ly, R, dims(act, 2), topk, x1, sp, max_rows) orelse return null;
    if (kern.nib) |s| d.s = s[1];
    return try runDown(sc, kern, R, d.k, d.n, d.hc, d.nc, topk, act, d.w, d.s, d.sw, d.ss, idx, x1, sp.post, sp.comb);
}

/// A down call both launches serve over `R` rows of `topk + 1` slots `k` wide: the output width, hc, columns a
/// threadgroup (`downCols`) and the banks they bind.
pub const Down = struct { k: usize, n: usize, hc: usize, nc: usize, w: A, s: A, sw: A, ss: A };

/// `moeDown`'s checks.
pub fn downArgs(ly: *const dsv41.Layer, R: usize, K: usize, topk: usize, x1: A, sp: *const dsv41.Split, cap: usize) ?Down {
    const down = if (ly.experts.views) |v| &v[1] else &ly.experts.down;
    const shared = &ly.shared[2];
    if (mlx.getShape(x1).len != 3 or down.w.ctx == null or shared.w.ctx == null) return null;
    const N = dims(x1, 2);
    const hc = dims(x1, 1);
    if (R < 1 or R > cap or dims(x1, 0) != R or topk < 1 or topk > 16 or hc < 1 or hc > 32) return null;
    if (K == 0 or K % 32 != 0 or sp.post.ctx == null or sp.comb.ctx == null) return null;
    if (down.qp.mode != .mxfp4 or down.qp.bits != 4 or down.qp.group_size != 32 or down.s.ctx == null or down.b.ctx != null) return null;
    if (shared.qp.mode != .mxfp8 or shared.qp.bits != 8 or shared.qp.group_size != 32 or shared.s.ctx == null) return null;
    if (mlx.mlx_array_dtype(x1) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(down.w) != .uint32 or mlx.mlx_array_dtype(down.s) != .uint8 or mlx.mlx_array_dtype(shared.w) != .uint32 or mlx.mlx_array_dtype(shared.s) != .uint8) return null;
    if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32 or mlx.mlx_array_size(sp.post) != R * hc or mlx.mlx_array_size(sp.comb) != R * hc * hc) return null;
    if (mlx.getShape(down.w).len != 3 or mlx.getShape(down.s).len != 3 or dims(down.w, 1) != N or dims(down.w, 2) != K / 8 or dims(down.s, 1) != N or dims(down.s, 2) != K / 32) return null;
    if (mlx.getShape(shared.w).len != 2 or mlx.getShape(shared.s).len != 2 or dims(shared.w, 0) != N or dims(shared.w, 1) != K / 4 or dims(shared.s, 0) != N or dims(shared.s, 1) != K / 32) return null;
    const nc = downCols(K, N, hc) orelse return null;
    return .{ .k = K, .n = N, .hc = hc, .nc = nc, .w = down.w, .s = down.s, .sw = shared.w, .ss = shared.s };
}

/// Whether a down launch takes `DOWN_TWINS_SOURCE`: a row alone, and the close has a lane a column and hc row.
fn downTwins(lone: bool, R: usize, N: usize, hc: usize, nc: usize) bool {
    return lone and R == 1 and nc == 8 and N % 16 == 0 and 16 * hc <= 32;
}

test "dsv41_tp down: only a row alone whose columns pair up shares its activations" {
    const t = std.testing;
    try t.expect(downTwins(true, 1, 5120, 1, 8) and downTwins(true, 1, 5120, 2, 8));
    for ([_]bool{ downTwins(false, 1, 5120, 1, 8), downTwins(true, 2, 5120, 1, 8), downTwins(true, 1, 5128, 1, 8), downTwins(true, 1, 5120, 4, 8), downTwins(true, 1, 5120, 1, 4) }) |x| try t.expect(!x);
}

/// The down launch over arrays already checked, `nc` from `downCols`. Where it rings, `[1, N]`.
pub fn runDown(sc: *dsv41.Scope, kern: Kernels, R: usize, K: usize, N: usize, hc: usize, nc: usize, topk: usize, act: A, w: A, scales: A, sw: A, sscales: A, idx: A, x1: A, post: A, comb: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const twins = downTwins(sc.lone, R, N, hc, nc);
    // One copy is the part of the ranks' sum, shaped as it crosses: a view would cross in its place.
    const rings = twins and hc == 1 and inside.rings();
    const shape = [_]c_int{ ci(R), ci(hc), ci(N) };
    const out: []const c_int = if (rings) shape[1..] else &shape;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out.ptr, out.len, .bfloat16));
    const tg = 32 * (topk + 1 + @intFromBool(twins));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / (if (twins) 2 * nc else nc) * tg), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    inline for (.{ .{ "K", K }, .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ act, w, scales, sw, sscales, idx, x1, post, comb };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (rings) kern.down_ring else if (twins) kern.down_twins else kern.down, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// A tensor rank's MoE rows `[R, dim]` (bf16 parts): the down's hc expand over `unit` (one copy, no residual, a unit
/// post) is the MoE output itself. The down is encoded behind what makes `first`, if set. Null where the launches decline.
pub fn fused(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, own: Kernels, ly: *const dsv41.Layer, h: A, idx: A, wts: A, unit: *const dsv41.Split, first: A) !?A {
    const rows = dims(h, 0);
    const kern = forCall(own, ly, rows);
    if (rows >= twin_from and rows <= twin_rows) {
        if (try moeTwin(sc, m, kern, ly, h, idx, wts, unit)) |y| return try sc.reshape(y, &.{ ci(rows), ci(dims(h, 1)) });
    }
    var act = try moeUp(sc, m, kern, ly, h, idx, wts) orelse return null;
    if (first.ctx != null) {
        act = (try sc.beside(first, act))[1];
        dsv41.hc_splits.moved[1] += 1;
    }
    const y = try moeDown(sc, kern, ly, act, idx, unit.pre, unit) orelse return null;
    return try sc.reshape(y, &.{ ci(dims(h, 0)), ci(dims(h, 1)) });
}

var twin_logged = [_]bool{ false, false };

/// The twin launches: gate/up passes of up to four slots, down passes of three. From sixteen rows on the down launch has a
/// plan of its own and takes eight shared rows a pass.
fn moeTwin(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h: A, idx: A, wts: A, unit: *const dsv41.Split) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    var g = upArgs(m, ly, h, idx, wts, twin_rows) orelse return null;
    var d = downArgs(ly, g.rows, g.n, g.topk, unit.pre, unit, twin_rows) orelse return null;
    if (kern.nib) |s| {
        g.s = s[0];
        d.s = s[1];
    }
    const bank = ly.experts.down.w;
    if (g.experts == 0 or g.experts > 1024 or bank.ctx == null or dims(bank, 0) != g.experts) return null;
    const plan = try runTwinPlan(sc, kern, idx, g, 4);
    const act = if (servesOnce(g.rows)) try runOnce(sc, kern, g, h, idx, wts) else try runTwinUp(sc, kern, g, h, idx, wts, plan);
    const down = downPass(g.rows);
    const down_plan = if (down.span == 3) try runTwinPlan(sc, kern, idx, g, down.span) else plan;
    const parts = try runTwinDown(sc, kern, d, g, act, idx, down_plan, down, g.rows <= small_rows);
    const y = try runTwinSum(sc, kern, g.rows, g.topk, d.n, d.hc, parts, unit.pre, unit.post, unit.comb);
    const logged = &twin_logged[@intFromBool(g.rows > max_rows)];
    if (!logged.*) {
        log.info("[dsv41-moe-twin] engaged rows={d} topk={d} experts={d} rank={d}\n", .{ g.rows, g.topk, g.experts, m.tp.rank });
        logged.* = true;
    }
    return y;
}

const Pass = struct { span: usize, shared: usize };

pub fn downPass(rows: usize) Pass {
    return if (rows >= 16) .{ .span = 3, .shared = 8 } else .{ .span = 4, .shared = 4 };
}

/// The GPU walks any excess work in strides of the grid, so no host read of the plan is needed.
fn twinGroups(g: Up, per: usize, pass: Pass, threads: usize) usize {
    const slots = g.rows * g.topk;
    const entries = @min(slots, g.experts + slots / pass.span);
    const shared = (g.rows + pass.shared - 1) / pass.shared;
    const sgs = threads / 32;
    return @max(1, @min(8192, ((entries + shared) * per + sgs - 1) / sgs));
}

const Tpl = struct { [*:0]const u8, usize };

/// One launch of a twin kernel: its inputs in order, one output, the template ints in order, then T = bf16 if `typed`.
pub fn twinLaunch(sc: *dsv41.Scope, k: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, grid: [2]usize, tg: usize, ints: []const Tpl, typed: bool) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(grid[0]), ci(grid[1]), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    if (typed) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The plan holds entry offsets followed by the flattened slot IDs in expert order.
pub fn runTwinPlan(sc: *dsv41.Scope, kern: Kernels, idx: A, g: Up, span: usize) !A {
    const shape = [_]c_int{ci(3 + 2 * g.rows * g.topk)};
    // Memory in steps of rows: MLX compiles a kernel anew for every other constant.
    return twinLaunch(sc, kern.twin_plan, &.{idx}, &shape, .uint32, .{ twin_threads, 1 }, twin_threads, &.{
        .{ "E", g.experts }, .{ "TOPK", g.topk }, .{ "NMAX", std.mem.alignForward(usize, g.rows, twin_rows) * g.topk }, .{ "TPG", twin_threads },
        .{ "SPAN", span },
    }, false);
}

pub fn runTwinUp(sc: *dsv41.Scope, kern: Kernels, g: Up, x: A, idx: A, wts: A, plan: A) !A {
    const shape = [_]c_int{ ci(g.rows), ci(g.topk + 1), ci(g.n) };
    const cs: usize = if (g.n % 2 == 0) 2 else 1;
    const groups = twinGroups(g, g.n / cs, .{ .span = 4, .shared = 4 }, twin_threads);
    var inputs = [_]A{ x, g.w, g.s, g.sw, g.ss, idx, wts, kern.lim, plan, undefined };
    const pack = g.rows >= packed_from;
    if (pack) inputs[9] = try twinLaunch(sc, kern.pack, &.{x}, &.{ ci(g.rows), ci(g.k) }, .float32, .{ g.rows * g.k / 4, 1 }, twin_threads, &.{}, false);
    return twinLaunch(sc, if (pack) kern.packed_up else kern.twin_up, inputs[0..if (pack) @as(usize, 10) else 9], &shape, .bfloat16, .{ groups * twin_threads, 1 }, twin_threads, &.{
        .{ "K", g.k }, .{ "N", g.n }, .{ "TOPK", g.topk }, .{ "RG", 4 }, .{ "CS", cs }, .{ "SRG", 4 },
    }, true);
}

/// `small`: in groups of `small_threads`, in the same words.
pub fn runTwinDown(sc: *dsv41.Scope, kern: Kernels, d: Down, g: Up, act: A, idx: A, plan: A, pass: Pass, small: bool) !A {
    const shape = [_]c_int{ ci(g.rows * (g.topk + 1)), ci(d.n) };
    const dc: usize = if (d.n % (2 * d.nc) == 0) 2 else 1;
    const blocks = d.n / (d.nc * dc);
    const threads: usize = if (small) small_threads else twin_threads;
    const groups = twinGroups(g, blocks, pass, threads);
    return twinLaunch(sc, kern.twin_down, &.{ act, d.w, d.s, d.sw, d.ss, idx, plan }, &shape, .float32, .{ groups * threads, 1 }, threads, &.{
        .{ "K", d.k }, .{ "N", d.n }, .{ "TOPK", g.topk },                         .{ "NC", d.nc },
        .{ "DC", dc }, .{ "RG", 3 },  .{ "SWIDE", @intFromBool(blocks % 2 == 0) }, .{ "SRG", pass.shared },
    }, true);
}

/// The down launch's close over the twin's `parts`: `[rows, hc, n]`.
pub fn runTwinSum(sc: *dsv41.Scope, kern: Kernels, rows: usize, topk: usize, n: usize, hc: usize, parts: A, x1: A, post: A, comb: A) !A {
    const shape = [_]c_int{ ci(rows), ci(hc), ci(n) };
    return twinLaunch(sc, kern.twin_sum, &.{ parts, x1, post, comb }, &shape, .bfloat16, .{ n, rows }, @min(twin_threads, n), &.{ .{ "N", n }, .{ "TOPK", topk }, .{ "HC", hc } }, true);
}

test "dsv41_tp moe twin: down uses its own plan from sixteen rows and limits the grid" {
    const t = std.testing;
    try t.expectEqual(Pass{ .span = 4, .shared = 4 }, downPass(15));
    try t.expectEqual(Pass{ .span = 3, .shared = 8 }, downPass(16));
    var g: Up = undefined;
    g.rows = 64;
    g.topk = 6;
    g.experts = 256;
    // 384 routed entries and 8 shared passes, eight simdgroups per threadgroup.
    try t.expectEqual(49, twinGroups(g, 1, downPass(g.rows), twin_threads));
    try t.expectEqual(8192, twinGroups(g, 1024, downPass(g.rows), twin_threads));
    g.experts = 4;
    try t.expectEqual(18, twinGroups(g, 1, downPass(g.rows), twin_threads));
    // Six rows: 36 entries and two shared passes on 320 column blocks, whatever the groups' size.
    g.rows = 6;
    g.experts = 384;
    for ([_]usize{ small_threads, twin_threads }) |threads| try t.expectEqual((36 + 2) * 320, twinGroups(g, 320, downPass(g.rows), threads) * (threads / 32));
}

test "dsv41_tp moe twin: every lane of the pack reads its original eight channels" {
    const t = std.testing;
    // Five 1024-channel blocks a row and the first block of the next row.
    for (0..6) |block| for (0..32) |lane| for (0..4) |c| for (0..2) |half| {
        const word = block * 256 + c * 64 + lane + half * 32;
        const src = (word & ~@as(usize, 255)) + (word & 31) * 8 + ((word >> 5) & 7);
        try t.expectEqual((block * 32 + lane) * 32 + c * 8 + half * 4, src * 4);
    };
}

test "dsv41_tp narrow experts: packed scales serve 2 to 32 rows" {
    for (0..40) |rows| try std.testing.expectEqual(rows >= 2 and rows <= 32, nibRows(rows));
}
