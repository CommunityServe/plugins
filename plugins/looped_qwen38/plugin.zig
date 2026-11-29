//! Looped Qwen3.8-27B (`LoopedQwen38` v3) standalone outside plugin (`liblooped_qwen38.dylib`) for `mlx-serve`.
//!
//! Architecture:
//!   1. `prelude`   layers `0 .. core_start - 1`     (run once, frozen)
//!   2. `core`      layers `core_start .. core_end - 1` (run `T` times: pass 0 frozen; passes `1 .. T-1` apply
//!                  `WorkspaceEntry` + per-layer `CrossPassMixer` + pass/rem-gated BF16 LoRA)
//!   3. `coda`      layers `core_end .. N - 1`       (run once; first `coda_lora_layers` apply BF16 LoRA when `T > 1`)
//!   4. `SpecHooks` native 1-layer BF16 Multi-Token Prediction (`MTP`) speculative decoding head (`mtp.zig`)
//!
//! Each recurrent pass gets dedicated KV + GatedDeltaNet recurrent state slots (`80` slots for `T=2`, `96` for `T=3`),
//! preserving `mlx-serve`'s fused Metal GatedDeltaNet kernels, continuous batching, prefix caching, and MTP drafting
//! with zero forks or patches to `mlx-serve`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const common = kit.abi.common;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const arr_util = kit.mlx_array;
const run_mod = kit.bases.run;
const gdn = kit.bases.blocks.gdn;
const compiled = kit.bases.blocks.compiled;

pub const config = @import("config.zig");
const mtp = @import("mtp.zig");

pub const version = "0.3.4";

pub const plugin = kit.sdk.Plugin{
    .name = "looped_qwen38",
    .kind = .model,
    .claims = &config.model_types,
    .options = &.{
        .{
            .name = "LOOPED_QWEN38_NUM_PASSES",
            .kind = .number,
            .default = "",
            .help = "Override recurrent core passes T (1, 2, 3, or 4); empty uses config.json looped_qwen.num_passes",
        },
        .{
            .name = "LOOPED_QWEN38_CD_OMEGA",
            .kind = .number,
            .default = "",
            .help = "Override LoopCD-Hidden extrapolation weight omega (default 0.15 when T>=3, 0.0 when T<3)",
        },
        .{
            .name = "LOOPED_QWEN38_CD_REF",
            .kind = .text,
            .default = "",
            .help = "Override LoopCD-Hidden reference pass ('prev' for m_{T-2} or 'first' for m_0)",
        },
    },
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &config.layout },
    .spec = &.{ .head = &head_hooks, .trunk_weight = &trunkWeight },
    .weights = &.{},
};

pub const head_hooks: abi.HeadHooks = .{
    .load = &headLoad,
    .activate = &headSlot,
    .release = &headRelease,
    .forward = &headForward,
    .truncate = &headTruncate,
    .adopt = &headAdopt,
    .mark = &headRelease,
    .draft_select = &headSelect,
    .bill = &headBill,
    .forward_lanes = &headForwardLanes,
    .cost_fingerprint = &headFingerprint,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Array = ops.Array;
const Graph = ops.Graph;

const Linear = kit.bases.kda_hybrid.trunk.Linear;
const Joined = @FieldType(gdn.Gdn.Weights, "in");
const QuantMode = @FieldType(Linear, "mode");
const ExtWeight = @typeInfo(@FieldType(Linear, "ext")).optional.child;

const Run = run_mod.Run;
const Ctx = @typeInfo(@TypeOf(Run.ctx)).@"fn".return_type.?;
const Shared = @typeInfo(@FieldType(Ctx, "shared")).pointer.child;
const Memo = @typeInfo(@typeInfo(@FieldType(Ctx, "memo")).optional.child).pointer.child;

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

const qmatmulBits = kit.blocks.linear.qmatmul.qmatmulBits;
const fuseRowGroup = kit.blocks.linear.fused_rows.fuseRowGroup;
const FUSED_ROWS_MAX_M = kit.blocks.linear.fused_rows.FUSED_ROWS_MAX_M;
const fused_act = kit.blocks.mlp.fused_activations;
const add_norm = kit.blocks.norms.add_norm;
const residual_norm = kit.blocks.norms.residual_norm;
const qk_norm_rope = kit.blocks.rope.qk_norm_rope;
const attn256 = kit.blocks.attention.attn256;
const sdpa = kit.blocks.attention.sdpa;
const gates = kit.blocks.attention.gates;

pub fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

// ── LoRA extension table (`Linear.ext`) so `kit.bases.blocks.gdn.Gdn` runs LoRA projections natively ──

const LoraPayload = struct {
    base: Linear,
    signs_f32: Array = .{},
    hadamard_block: c_int = 0,
    a_t: Array = .{}, // [in, rank]
    b_t: Array = .{}, // [rank, out]
};

const LoraTable = struct {
    fn claimsFn(_: quant_abi.Str, _: quant_abi.Str) callconv(.c) common.Claim {
        return .no;
    }
    fn validateFn(_: quant_abi.Str, _: quant_abi.Str, _: *const common.PackDir) callconv(.c) common.Verdict {
        return .ok;
    }
    fn billFn(_: quant_abi.Str, _: quant_abi.Str, stored: u64) callconv(.c) u64 {
        return stored;
    }
    fn openFn(_: *quant_abi.LoadCtx) callconv(.c) common.Verdict {
        return .ok;
    }
    fn closeFn(_: *quant_abi.LoadCtx) callconv(.c) void {}
    fn loadFn(_: *const quant_abi.LoadCtx, _: quant_abi.Str, _: u32, _: *quant_abi.Weight) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, "internal_lora");
    }
    fn releaseFn(w: *quant_abi.Weight) callconv(.c) void {
        if (w.state) |st| {
            gpa.destroy(@as(*LoraPayload, @ptrCast(@alignCast(st))));
        }
        w.* = .{};
    }
    fn moeFn(_: *const quant_abi.Weight, _: quant_abi.Array, _: quant_abi.Array, _: quant_abi.Array, _: bool, _: quant_abi.Stream, _: *quant_abi.Array) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, "internal_lora");
    }
    fn matmulFn(w: *const quant_abi.Weight, x_abi: quant_abi.Array, s_abi: quant_abi.Stream, out: *quant_abi.Array) callconv(.c) common.Verdict {
        const p: *const LoraPayload = @ptrCast(@alignCast(w.state orelse return common.Verdict.refuse(.failed, "lora: null state")));
        const s: mlx.mlx_stream = .{ .ctx = s_abi.ctx };
        const x: Array = .{ .ctx = x_abi.ctx };
        const y = runLoraMatmul(p, x, s) catch |e| return common.Verdict.named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn runLoraMatmul(p: *const LoraPayload, x: Array, s: mlx.mlx_stream) !Array {
        const x_dt = mlx.mlx_array_dtype(x);
        const base_dt: mlx.mlx_dtype = if (p.base.s.ctx != null) blk: {
            const sdt = mlx.mlx_array_dtype(p.base.s);
            break :blk if (sdt == .float16 or sdt == .bfloat16 or sdt == .float32) sdt else x_dt;
        } else x_dt;

        var x_base = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_base);
        if (p.hadamard_block > 0 and p.signs_f32.ctx != null) {
            _ = mlx.mlx_array_free(x_base);
            x_base = try mtp.fwht(x, p.signs_f32, p.hadamard_block, false, base_dt, s);
        } else if (x_dt == base_dt) {
            try mlx.check(mlx.mlx_array_set(&x_base, x));
        } else {
            try mlx.check(mlx.mlx_astype(&x_base, x, base_dt, s));
        }

        const raw_y = if (p.base.s.ctx != null)
            try qmatmulBits(x_base, p.base.w, p.base.s, p.base.b, p.base.bits, p.base.group_size, p.base.mode, s)
        else blk: {
            var mm = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(mm);
            try mlx.check(mlx.mlx_matmul(&mm, x_base, p.base.w, s));
            break :blk mm;
        };

        var base_y = mlx.mlx_array_new();
        if (mlx.mlx_array_dtype(raw_y) == x_dt) {
            _ = mlx.mlx_array_free(base_y);
            base_y = raw_y;
        } else {
            defer _ = mlx.mlx_array_free(raw_y);
            errdefer _ = mlx.mlx_array_free(base_y);
            try mlx.check(mlx.mlx_astype(&base_y, raw_y, x_dt, s));
        }
        errdefer _ = mlx.mlx_array_free(base_y);

        if (p.a_t.ctx == null) return base_y;

        const lora_dt = mlx.mlx_array_dtype(p.a_t);
        var x_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_in);
        if (x_dt == lora_dt) {
            try mlx.check(mlx.mlx_array_set(&x_in, x));
        } else {
            try mlx.check(mlx.mlx_astype(&x_in, x, lora_dt, s));
        }

        var xa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa);
        try mlx.check(mlx.mlx_matmul(&xa, x_in, p.a_t, s));

        var delta = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta);
        try mlx.check(mlx.mlx_matmul(&delta, xa, p.b_t, s));

        const out_dt = mlx.mlx_array_dtype(base_y);
        var delta_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta_cast);
        if (mlx.mlx_array_dtype(delta) == out_dt) {
            try mlx.check(mlx.mlx_array_set(&delta_cast, delta));
        } else {
            try mlx.check(mlx.mlx_astype(&delta_cast, delta, out_dt, s));
        }

        var sum = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, base_y, delta_cast, s));
        _ = mlx.mlx_array_free(base_y);
        return sum;
    }

    const table: quant_abi.QuantTable = .{
        .name = .of("looped_qwen38_lora"),
        .claims = &claimsFn,
        .validate = &validateFn,
        .bill = &billFn,
        .open = &openFn,
        .close = &closeFn,
        .load_tensor = &loadFn,
        .load_bank = &loadFn,
        .release = &releaseFn,
        .matmul = &matmulFn,
        .moe = &moeFn,
    };
};

// ── Blocks built over `kit` ──

const TableEmbed = struct {
    pub const Weights = struct {
        table: Linear,
        signs_f32: Array = .{},
        hadamard_block: c_int = 0,
        hidden: c_int,
        act: mlx.mlx_dtype = .bfloat16,
    };

    pub fn forward(w: *const Weights, c: *Ctx, ids: Array) !Array {
        const g = c.g;
        const sh = ops.shape(ids);
        const flat = try g.reshape(ids, &.{sh[0] * sh[1]});
        var sub = g.scope();
        defer sub.deinit();
        const taken = try sub.take(w.table.w, flat, 0);
        const rows = if (w.table.s.ctx == null)
            try g.keep(try sub.astype(taken, w.act))
        else blk: {
            const ts = try sub.take(w.table.s, flat, 0);
            const tb = if (w.table.b.ctx != null) try sub.take(w.table.b, flat, 0) else Array{};
            if (w.hadamard_block > 0 and w.signs_f32.ctx != null) {
                const dq = try sub.call(mlx.mlx_dequantize, .{
                    taken,
                    ts,
                    tb,
                    mlx.mlx_optional_int.some(@intCast(w.table.group_size)),
                    mlx.mlx_optional_int.some(@intCast(w.table.bits)),
                    w.table.mode.cstr(),
                    Array{},
                    mlx.mlx_optional_dtype{},
                });
                const unrot = try sub.adopt(try mtp.fwht(dq, w.signs_f32, w.hadamard_block, true, w.act, g.s));
                break :blk try g.keep(unrot);
            }
            const sdt = mlx.mlx_array_dtype(w.table.s);
            const dq_opt: mlx.mlx_optional_dtype = if (sdt == .float16) .{} else .{ .value = w.act, .has_value = true };
            const dq = try sub.call(mlx.mlx_dequantize, .{
                taken,
                ts,
                tb,
                mlx.mlx_optional_int.some(@intCast(w.table.group_size)),
                mlx.mlx_optional_int.some(@intCast(w.table.bits)),
                w.table.mode.cstr(),
                Array{},
                dq_opt,
            });
            break :blk try g.keep(if (ops.dtype(dq) == w.act) dq else try sub.astype(dq, w.act));
        };
        return g.reshape(rows, &.{ sh[0], sh[1], w.hidden });
    }
};

const RmsNorm = struct {
    pub const Weights = Array;
    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        return c.g.rmsNorm(x, w.*, c.shared.eps);
    }
};

const AddNorm = struct {
    const Mid = struct { h: Array, normed: Array };
    const End = struct { h: Array, normed: ?Array = null };

    fn narrow(c: *const Ctx, h: Array, delta: Array, w: ?Array) !?add_norm.Out {
        const nw = w orelse return null;
        if (nw.ctx == null) return null;
        const sh = ops.shape(h);
        if (sh.len != 3 or sh[0] * sh[1] > residual_norm.add_norm_max_rows) return null;
        return add_norm.addNorm(h, delta, nw, c.shared.eps_arr, c.stream());
    }

    fn take2(g: *Graph, a: Array, b: Array) ![2]Array {
        const x = g.adopt(a) catch |e| {
            _ = mlx.mlx_array_free(b);
            return e;
        };
        return .{ x, try g.adopt(b) };
    }

    pub fn mid(c: *Ctx, h: Array, delta: Array, nw: *const Array) !Mid {
        if (try narrow(c, h, delta, nw.*)) |r| {
            const t = try take2(c.g, r.h, r.normed);
            return .{ .h = t[0], .normed = t[1] };
        }
        const sum = try c.g.add(h, delta);
        return .{ .h = sum, .normed = try RmsNorm.forward(nw, c, sum) };
    }

    pub fn end(c: *Ctx, h: Array, delta: Array, next: ?*const Array) !End {
        const w: ?Array = if (next) |nw| nw.* else null;
        if (try narrow(c, h, delta, w)) |r| {
            const t = try take2(c.g, r.h, r.normed);
            return .{ .h = t[0], .normed = t[1] };
        }
        return .{ .h = try c.g.add(h, delta) };
    }
};

const AngleCache = struct {
    arr: Array = .{ .ctx = null },
    offset: c_int = 0,
    rd: c_int = 0,
    rows: c_int = 0,

    pub fn deinit(self: *AngleCache) void {
        if (self.arr.ctx != null) {
            _ = mlx.mlx_array_free(self.arr);
            self.* = .{};
        }
    }

    pub fn rowsFor(self: *AngleCache, s: ops.Stream, rd: c_int, base: f32, offset: c_int, rows: c_int) !Array {
        if (self.arr.ctx != null and self.offset == offset and self.rd == rd and self.rows == rows) return self.arr;
        if (self.arr.ctx != null) _ = mlx.mlx_array_free(self.arr);
        self.arr = .{ .ctx = null };
        self.arr = try qk_norm_rope.ropeAngleRows(s, rd, mlx.mlx_optional_float.some(base), .{ .ctx = null }, offset, rows, gpa, 1.0, 1.0);
        self.offset = offset;
        self.rd = rd;
        self.rows = rows;
        return self.arr;
    }
};

const GatedAttention = struct {
    const perm = [_]c_int{ 0, 2, 1, 3 };

    pub const Geo = struct {
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
        rope_dims: c_int,
        rope_base: f32,
    };

    pub const Weights = struct {
        q: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        q_norm: Array,
        k_norm: Array,
        qkv: Joined = .{},
        geo: Geo,
        angles: *AngleCache,
    };

    fn split2(g: *Graph, x: Array) ![2]Array {
        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_split(&vec, x, 2, -1, g.s));
        if (mlx.mlx_vector_array_size(vec) != 2) return error.UnexpectedSplitCount;
        var out: [2]Array = undefined;
        for (&out, 0..) |*o, i| {
            var a = mlx.mlx_array_new();
            mlx.check(mlx.mlx_vector_array_get(&a, vec, i)) catch |e| {
                _ = mlx.mlx_array_free(a);
                return e;
            };
            o.* = try g.adopt(a);
        }
        return out;
    }

    fn ownOpt(g: *Graph, x: ?Array) !?Array {
        return if (x) |a| try g.adopt(a) else null;
    }

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const g = c.g;
        const geo = &w.geo;
        const is_batched = c.mode == .batched_rows;
        const b: c_int = if (is_batched) c.slots else 1;
        const s = c.rows;
        const h = geo.heads;
        const kvh = geo.kv_heads;
        const hd = geo.head_dim;
        const rd = geo.rope_dims;

        const joined = w.qkv.built() and b * s <= FUSED_ROWS_MAX_M;
        const all: Array = if (joined) try w.qkv.lin.forward(g, x) else .{};
        const q_proj = if (joined) try w.qkv.part(g, all, 0) else try w.q.forward(g, x);
        const halves = try split2(g, try g.reshape(q_proj, &.{ b, s, h, hd * 2 }));
        const queries = halves[0];
        const gate = halves[1];

        const k_proj = if (joined) try w.qkv.part(g, all, 1) else try w.k.forward(g, x);
        const v_proj = if (joined) try w.qkv.part(g, all, 2) else try w.v.forward(g, x);
        const k_r = try g.reshape(k_proj, &.{ b, s, kvh, hd });
        const v_r = try g.reshape(v_proj, &.{ b, s, kvh, hd });
        const v_t = try g.transpose(v_r, &perm);

        const off: c_int = @intCast(c.offset());
        var q_rope: ?Array = null;
        var k_rope: Array = undefined;
        const fusable = b == 1 and c.mrope == null and w.q_norm.ctx != null and w.k_norm.ctx != null and qk_norm_rope.qkNormRopeFusedEnabled();
        if (fusable and s == 1 and hd == 128) blk: {
            const ang = w.angles.rowsFor(g.s, rd, geo.rope_base, off, 1) catch break :blk;
            const pair = (qk_norm_rope.fusedQkNormRope(g.s, queries, k_r, w.q_norm, w.k_norm, ang, null, c.shared.eps_arr, h, kvh, rd) catch null) orelse break :blk;
            q_rope = g.adopt(pair[0]) catch |e| {
                _ = mlx.mlx_array_free(pair[1]);
                return e;
            };
            k_rope = try g.adopt(pair[1]);
        }
        if (q_rope == null and fusable and hd == 256 and s <= 32) blk: {
            const ang = w.angles.rowsFor(g.s, rd, geo.rope_base, off, s) catch break :blk;
            const none = Array{ .ctx = null };
            const r = (qk_norm_rope.fusedQkNormRope256(g.s, queries, k_r, none, w.q_norm, w.k_norm, none, ang, c.shared.eps_arr, h, kvh, s, rd) catch null) orelse break :blk;
            if (r[2].ctx != null) _ = mlx.mlx_array_free(r[2]);
            q_rope = g.adopt(r[0]) catch |e| {
                _ = mlx.mlx_array_free(r[1]);
                return e;
            };
            k_rope = try g.adopt(r[1]);
        }
        if (q_rope == null) {
            const q_t = try g.transpose(try g.rmsNorm(queries, w.q_norm, c.shared.eps), &perm);
            const k_t = try g.transpose(try g.rmsNorm(k_r, w.k_norm, c.shared.eps), &perm);
            if (c.mrope) |m| {
                q_rope = try mtp.applyMrope(g, q_t, m[0], m[1], rd);
                k_rope = try mtp.applyMrope(g, k_t, m[0], m[1], rd);
            } else if (is_batched) {
                if (c.positions.len > mtp.MAX_LANES) return error.TooManySlots;
                var off_buf: [mtp.MAX_LANES]i32 = undefined;
                for (c.positions, 0..) |p, i| off_buf[i] = @intCast(p);
                const offsets = try g.fromSlice(i32, off_buf[0..c.positions.len], &.{b});
                const base = mlx.mlx_optional_float.some(geo.rope_base);
                const none = Array{ .ctx = null };
                q_rope = try g.call(mlx.mlx_fast_rope_dynamic, .{ q_t, rd, false, base, @as(f32, 1.0), offsets, none });
                k_rope = try g.call(mlx.mlx_fast_rope_dynamic, .{ k_t, rd, false, base, @as(f32, 1.0), offsets, none });
            } else {
                const base = mlx.mlx_optional_float.some(geo.rope_base);
                const none = Array{ .ctx = null };
                q_rope = try g.call(mlx.mlx_fast_rope, .{ q_t, rd, false, base, @as(f32, 1.0), off, none });
                k_rope = try g.call(mlx.mlx_fast_rope, .{ k_t, rd, false, base, @as(f32, 1.0), off, none });
            }
        }
        const q = q_rope.?;
        const attn = if (is_batched) try batchedRead(c, q, k_rope, v_t, s, geo.scale) else try soloRead(c, q, k_rope, v_t, s, geo.scale);

        var t = g.scope();
        defer t.deinit();
        const flat = [_]c_int{ b, s, h * hd };
        const attn_t = try t.transpose(attn, &perm);
        if (b * s <= residual_norm.add_norm_max_rows) {
            if (try ownOpt(&t, try gates.stridedSigmoidGateMul(t.s, attn_t, gate))) |gated| {
                return g.keep(try w.o.forward(&t, try t.reshape(gated, &flat)));
            }
        }
        return g.keep(try w.o.forward(&t, try t.reshape(try t.mul(attn_t, try t.sigmoid(gate)), &flat)));
    }

    fn soloRead(c: *Ctx, q: Array, k: Array, v: Array, s: c_int, scale: f32) !Array {
        const g = c.g;
        const co = try c.cacheOps();
        var view: abi.KvView = .{};
        const vd = co.append(c.cache(), c.layer, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = g.s.ctx }, &view);
        if (!vd.isOk()) return error.KvAppendFailed;
        defer co.release(&view);

        const vk: Array = .{ .ctx = view.k.ctx };
        const vv: Array = .{ .ctx = view.v.ctx };
        const none = Array{ .ctx = null };
        if (s > 1) {
            if (try ownOpt(g, try attn256.fusedSdpa256Prefill(g.s, q, vk, vv, scale, 0))) |o| return o;
            if (try ownOpt(g, try sdpa.splitCausalSdpa(g.s, q, vk, vv, scale))) |o| return o;
            return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, vk, vv, scale, "causal", none, none, sdpa.sdpaForceFused(q, vk) });
        }
        return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, vk, vv, scale, "", none, none, false });
    }

    fn batchedRead(c: *Ctx, q: Array, k: Array, v: Array, s: c_int, scale: f32) !Array {
        const g = c.g;
        const co = try c.cacheOps();
        const n = c.caches.len;
        if (n == 0 or n > mtp.MAX_LANES) return error.TooManySlots;
        const none = Array{ .ctx = null };
        const mode: [*:0]const u8 = if (s > 1) "causal" else "";
        var parts: [mtp.MAX_LANES]Array = undefined;
        for (c.caches, 0..) |hdl, i| {
            const idx: c_int = @intCast(i);
            const qs = try g.sliceAxis(q, 0, idx, idx + 1);
            const ks = try g.sliceAxis(k, 0, idx, idx + 1);
            const vs = try g.sliceAxis(v, 0, idx, idx + 1);
            var view: abi.KvView = .{};
            const vd = co.append(hdl, c.layer, .{ .ctx = ks.ctx }, .{ .ctx = vs.ctx }, 0, .{ .ctx = g.s.ctx }, &view);
            if (!vd.isOk()) return error.KvAppendFailed;
            defer co.release(&view);
            const vk: Array = .{ .ctx = view.k.ctx };
            const vv: Array = .{ .ctx = view.v.ctx };
            parts[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ qs, vk, vv, scale, mode, none, none, false });
        }
        return g.concat(parts[0..n], 0);
    }
};

const Mixer = union(enum) {
    gdn: gdn.Gdn.Weights,
    attn: GatedAttention.Weights,

    pub fn forward(w: *const Mixer, c: *Ctx, x: Array) !Array {
        return switch (w.*) {
            .gdn => |*gd| gdn.Gdn.forward(gd, c, x),
            .attn => |*at| GatedAttention.forward(at, c, x),
        };
    }
};

const GatedMlp = struct {
    pub const Weights = struct {
        gate: Linear,
        up: Linear,
        down: Linear,
        gu: Joined = .{},
    };

    fn swiglu(g: *Graph, gate: Array, up: Array) !Array {
        if (try fused_act.fusedSwiGLU(g.s, gate, up)) |y| return g.adopt(y);
        var t = g.scope();
        defer t.deinit();
        return g.keep(try t.mul(try t.mul(gate, try t.sigmoid(gate)), up));
    }

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const g = c.g;
        const sh = ops.shape(x);
        var rows: c_int = 1;
        for (sh[0 .. sh.len - 1]) |d| rows *= d;
        if (w.gu.built() and rows <= FUSED_ROWS_MAX_M) {
            const both = try w.gu.lin.forward(g, x);
            if (w.gu.widths[0] == w.gu.widths[1]) {
                if (try fused_act.swigluJoined(g.s, both)) |act| return w.down.forward(g, try g.adopt(act));
            }
            return w.down.forward(g, try swiglu(g, try w.gu.part(g, both, 0), try w.gu.part(g, both, 1)));
        }
        return w.down.forward(g, try swiglu(g, try w.gate.forward(g, x), try w.up.forward(g, x)));
    }
};

const LmHead = struct {
    pub const Weights = Linear;

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const g = c.g;
        if (w.s.ctx != null or w.ext != null) {
            const sdt = if (w.s.ctx != null) mlx.mlx_array_dtype(w.s) else ops.dtype(x);
            const x_in = if (w.s.ctx != null and (sdt == .float16 or sdt == .bfloat16 or sdt == .float32) and ops.dtype(x) != sdt)
                try g.astype(x, sdt)
            else
                x;
            const y = try w.forward(g, x_in);
            return if (ops.dtype(y) == .float16) g.astype(y, .bfloat16) else y;
        }
        var t = g.scope();
        defer t.deinit();
        const sh = ops.shape(w.w);
        var perm: [8]c_int = undefined;
        for (0..sh.len) |i| perm[i] = @intCast(i);
        perm[sh.len - 2] = @intCast(sh.len - 1);
        perm[sh.len - 1] = @intCast(sh.len - 2);
        return g.keep(try t.matmul(x, try t.transpose(w.w, perm[0..sh.len])));
    }
};

const DenseLayer = struct {
    input_norm: Array,
    mixer: Mixer,
    post_norm: Array,
    mlp: GatedMlp.Weights,
};

// ── Recurrent WorkspaceEntry, CrossPassMixer, and LoopedDense Base ──

const WorkspacePass = struct {
    gs_eff: Array, // F32 [H] = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])
    gm_eff: Array, // F32 [H] = g_mix_base + g_mix_pass[p_idx] + g_mix_rem[rem_idx]
};

const WorkspaceEntry = struct {
    norm_s: Array,
    norm_a: Array,
    entry_a_t: Array,
    entry_b_t: Array,
    passes: []WorkspacePass,

    pub fn forward(ws: *const WorkspaceEntry, p_idx: usize, g: *Graph, anchor: Array, s_prev: Array) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(anchor);
        const af = try t.astype(anchor, .float32);
        const sf = try t.astype(s_prev, .float32);
        const ns = try t.rmsNorm(sf, ws.norm_s, 1e-5);
        const na = try t.rmsNorm(af, ws.norm_a, 1e-5);

        const axis: c_int = @as(c_int, @intCast(ops.shape(ns).len)) - 1;
        const eps = try t.scalar(1e-6, .float32);
        const src_rms = try t.sqrt(try t.add(try t.mean(try t.mul(ns, ns), axis, true), eps));
        const ref_rms = try t.sqrt(try t.add(try t.mean(try t.mul(af, af), axis, true), eps));
        const s_hat = try t.mul(ns, try t.div(ref_rms, src_rms));

        const cat = try t.concat(&.{ ns, na }, axis);
        const delta = try t.matmul(try t.matmul(cat, ws.entry_a_t), ws.entry_b_t);
        const ps = &ws.passes[p_idx];
        const out_f32 = try t.add(
            try t.add(af, try t.mul(ps.gs_eff, try t.sub(s_hat, af))),
            try t.mul(ps.gm_eff, delta),
        );
        return g.keep(try t.astype(out_f32, dt));
    }
};

const CrossPassMixer = struct {
    norm: Array,
    mix_a_t: Array,
    mix_b_t: Array,
    one_plus_dk: Array,
    g_eff: Array,

    pub fn forward(m: *const CrossPassMixer, g: *Graph, x: Array, m_prev_f32: Array) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(x);
        const u = try t.rmsNorm(m_prev_f32, m.norm, 1e-5);
        const delta = try t.matmul(try t.matmul(u, m.mix_a_t), m.mix_b_t);
        const xf = try t.astype(x, .float32);
        const out_f32 = try t.add(try t.mul(xf, m.one_plus_dk), try t.mul(m.g_eff, delta));
        return g.keep(try t.astype(out_f32, dt));
    }
};

const LoopedDense = struct {
    pub const batches_decode = true;

    pub const Weights = struct {
        embed: TableEmbed.Weights,
        prelude: []const DenseLayer,
        core_pass0: []const DenseLayer,
        core_extra: []const []const DenseLayer,
        coda: []const DenseLayer,
        workspace_entry: ?WorkspaceEntry = null,
        mixers: []const []const CrossPassMixer = &.{},
        final_norm: Array,
        head: Linear,
        head_signs_f32: Array = .{},
        hadamard_block: c_int = 0,
        mtp_pre_norm: bool = true,
        has_mtp: bool = false,
        loop_cd_omega: f32 = 0.0,
        loop_cd_ref_pass: u32 = 1,
        loop_cd_rms_match: bool = true,
    };

    fn applyLoopCd(g: *Graph, final: Array, ref_arr: Array, omega: f32, rms_match: bool) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(final);
        const mf = try t.astype(final, .float32);
        const rf = try t.astype(ref_arr, .float32);
        var h_cd = try t.add(mf, try t.mulScalar(try t.sub(mf, rf), omega));
        if (rms_match) {
            const axis: c_int = @as(c_int, @intCast(ops.shape(mf).len)) - 1;
            const eps = try t.scalar(1e-6, .float32);
            const src_rms = try t.sqrt(try t.add(try t.mean(try t.mul(h_cd, h_cd), axis, true), eps));
            const ref_rms = try t.sqrt(try t.add(try t.mean(try t.mul(mf, mf), axis, true), eps));
            h_cd = try t.mul(h_cd, try t.div(ref_rms, src_rms));
        }
        return g.keep(try t.astype(h_cd, dt));
    }

    fn runLayer(
        L: *const DenseLayer,
        slot: u32,
        total_slots: usize,
        c: *Ctx,
        g: *Graph,
        run: *const Run,
        h: *Array,
        carried: *?Array,
        next_norm: ?*const Array,
    ) !void {
        var lg = g.scope();
        defer lg.deinit();
        c.g = &lg;
        c.layer = slot;
        const normed = carried.* orelse try RmsNorm.forward(&L.input_norm, c, h.*);
        const mixed = try Mixer.forward(&L.mixer, c, normed);
        const mid = try AddNorm.mid(c, h.*, mixed, &L.post_norm);
        const m_out = try GatedMlp.forward(&L.mlp, c, mid.normed);
        const end = try AddNorm.end(c, mid.h, m_out, next_norm);

        c.g = g;
        const old_h = h.*;
        h.* = try g.keep(end.h);
        g.drop(old_h);
        if (carried.*) |old| g.drop(old);
        carried.* = if (end.normed) |n| try g.keep(n) else null;
        try run.capture(g, slot, h.*);
        try run.cadence(slot, total_slots, h.*);
    }

    pub fn forward(w: *const Weights, shared: *const Shared, g: *Graph, ids: Array, run: Run) !run_mod.Out {
        var c = run.ctx(g, shared);
        var memo: Memo = .{ .g = g };
        c.memo = &memo;
        var h = try run.input(g, try TableEmbed.forward(&w.embed, &c, ids), ids);

        const n_pre = w.prelude.len;
        const n_core = w.core_pass0.len;
        const n_extra = w.core_extra.len;
        const n_coda = w.coda.len;
        const total_slots = n_pre + (1 + n_extra) * n_core + n_coda;

        var carried: ?Array = null;
        var slot: u32 = 0;

        for (w.prelude, 0..) |*L, i| {
            const next: ?*const Array = if (i + 1 < n_pre) &w.prelude[i + 1].input_norm else null;
            try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, next);
            slot += 1;
        }
        const anchor = try g.keep(h);
        defer g.drop(anchor);

        for (w.core_pass0, 0..) |*L, i| {
            const next: ?*const Array = if (i + 1 < n_core) &w.core_pass0[i + 1].input_norm else null;
            try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, next);
            slot += 1;
        }

        if (n_extra > 0) {
            const ws = &(w.workspace_entry orelse return error.MissingWeight);
            var m_prev = try g.keep(h);
            defer g.drop(m_prev);
            var m_ref: ?Array = if (w.loop_cd_omega != 0.0 and w.loop_cd_ref_pass == 1) try g.keep(h) else null;
            defer if (m_ref) |mr| g.drop(mr);
            for (0..n_extra) |p_idx| {
                const h_in = try ws.forward(p_idx, g, anchor, m_prev);
                g.drop(h);
                h = h_in;
                if (carried) |old| {
                    g.drop(old);
                    carried = null;
                }
                const m_prev_f32 = try g.astype(m_prev, .float32);
                defer g.drop(m_prev_f32);
                const pass_layers = w.core_extra[p_idx];
                const pass_mixers = w.mixers[p_idx];
                for (pass_layers, 0..) |*L, j| {
                    const h_mix = try pass_mixers[j].forward(g, h, m_prev_f32);
                    g.drop(h);
                    h = h_mix;
                    try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, null);
                    slot += 1;
                }
                if (w.loop_cd_omega != 0.0 and p_idx + 1 < n_extra and p_idx + 2 == w.loop_cd_ref_pass) {
                    if (m_ref) |old| g.drop(old);
                    m_ref = try g.keep(h);
                }
                const old_mp = m_prev;
                m_prev = try g.keep(h);
                g.drop(old_mp);
            }
            if (w.loop_cd_omega != 0.0) {
                if (carried) |old| {
                    g.drop(old);
                    carried = null;
                }
                if (m_ref) |ref_arr| {
                    const h_cd = try applyLoopCd(g, h, ref_arr, w.loop_cd_omega, w.loop_cd_rms_match);
                    g.drop(h);
                    h = h_cd;
                }
            }
        }

        for (w.coda, 0..) |*L, i| {
            const next: ?*const Array = if (i + 1 < n_coda) &w.coda[i + 1].input_norm else null;
            try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, next);
            slot += 1;
        }

        c.g = g;
        var final = carried orelse try RmsNorm.forward(&w.final_norm, &c, h);
        if (w.hadamard_block > 0 and w.head_signs_f32.ctx != null) {
            const hdt = if (w.head.s.ctx != null) mlx.mlx_array_dtype(w.head.s) else ops.dtype(final);
            const rot_dt: mlx.mlx_dtype = if (hdt == .float16 or hdt == .bfloat16 or hdt == .float32) hdt else ops.dtype(final);
            final = try g.adopt(try mtp.fwht(final, w.head_signs_f32, w.hadamard_block, false, rot_dt, g.s));
        }
        var out = try run.finish(g, &c, final, LmHead, &w.head);
        if (run.want_hidden and w.mtp_pre_norm and w.has_mtp) {
            out.hidden = h;
        }
        return out;
    }
};

// ── Model ownership & weight loader ──

const Owned = struct {
    arrays: std.ArrayList(Array) = .empty,
    loras: std.ArrayList(*LoraPayload) = .empty,

    fn own(o: *Owned, a: Array) !void {
        if (a.ctx != null) try o.arrays.append(gpa, a);
    }

    fn linear(o: *Owned, l: Linear) !void {
        for ([_]Array{ l.w, l.s, l.b, l.bias }) |a| try o.own(a);
    }

    fn deinit(o: *Owned) void {
        for (o.loras.items) |p| gpa.destroy(p);
        o.loras.deinit(gpa);
        for (o.arrays.items) |a| _ = mlx.mlx_array_free(a);
        o.arrays.deinit(gpa);
    }
};

const Loaded = struct {
    caps: abi.Caps,
    geo: gdn.Geo = undefined,
    angles: AngleCache = .{},
    base: run_mod.Model(LoopedDense) = undefined,
    prelude: []DenseLayer = &.{},
    core_pass0: []DenseLayer = &.{},
    core_extra: [][]DenseLayer = &.{},
    coda: []DenseLayer = &.{},
    ws_passes: []WorkspacePass = &.{},
    mixers: [][]CrossPassMixer = &.{},
    owned: Owned = .{},
    embed_signs_f32: Array = .{},
    head_signs_f32: Array = .{},
    mtp_head: Linear = .{},
    head: ?mtp.Head = null,

    fn release(m: *Loaded) void {
        if (m.head) |*h| h.deinit();
        for (m.core_extra) |sl| gpa.free(sl);
        if (m.core_extra.len > 0) gpa.free(m.core_extra);
        for (m.mixers) |sl| gpa.free(sl);
        if (m.mixers.len > 0) gpa.free(m.mixers);
        if (m.ws_passes.len > 0) gpa.free(m.ws_passes);
        if (m.prelude.len > 0) gpa.free(m.prelude);
        if (m.core_pass0.len > 0) gpa.free(m.core_pass0);
        if (m.coda.len > 0) gpa.free(m.coda);
        m.base.shared.deinit();
        m.angles.deinit();
        gdn.freeConsts(&m.geo);
        m.owned.deinit();
    }
};

const Reader = struct {
    src: *const quant_abi.Source,
    extra_map: mlx.mlx_map_string_to_array = .{},
    extra_meta: mlx.mlx_map_string_to_string = .{},
    prefix: []const u8,
    c: *const config.Config,
    s: mlx.mlx_stream,

    fn close(r: *Reader) void {
        if (r.extra_map.ctx != null) _ = mlx.mlx_map_string_to_array_free(r.extra_map);
        if (r.extra_meta.ctx != null) _ = mlx.mlx_map_string_to_string_free(r.extra_meta);
    }

    fn name(r: *const Reader, buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}." ++ fmt, .{r.prefix} ++ args);
    }

    fn has(r: *const Reader, full: []const u8) bool {
        if (r.src.tensor(full).ctx != null) return true;
        if (r.extra_map.ctx != null) {
            var kb: [320]u8 = undefined;
            const kz = bufPrintZ(&kb, "{s}", .{full}) catch return false;
            var v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v);
            return mlx.mlx_map_string_to_array_get(&v, r.extra_map, kz.ptr) == 0 and v.ctx != null;
        }
        return false;
    }

    fn share(r: *const Reader, full: []const u8) !Array {
        const a = r.src.tensor(full);
        if (a.ctx != null) {
            var h = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_array_set(&h, .{ .ctx = a.ctx }));
            return h;
        }
        if (r.extra_map.ctx != null) {
            var kb: [320]u8 = undefined;
            const kz = bufPrintZ(&kb, "{s}", .{full}) catch return .{};
            var v = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&v, r.extra_map, kz.ptr) == 0 and v.ctx != null) return v;
            _ = mlx.mlx_array_free(v);
        }
        return .{};
    }

    fn need(r: *const Reader, full: []const u8) !Array {
        const a = try r.share(full);
        if (a.ctx == null) return error.MissingWeight;
        return a;
    }

    /// Loads a 1-D norm / conv weight, casting to F32 (when `keep_f32`) or BF16 so activations never mismatch dtype.
    fn norm(r: *const Reader, owned: *Owned, full: []const u8, keep_f32: bool) !Array {
        const raw = try r.need(full);
        const target_dt: mlx.mlx_dtype = if (keep_f32) .float32 else .bfloat16;
        if (mlx.mlx_array_dtype(raw) == target_dt) {
            try owned.own(raw);
            return raw;
        }
        defer _ = mlx.mlx_array_free(raw);
        var casted = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(casted);
        try mlx.check(mlx.mlx_astype(&casted, raw, target_dt, r.s));
        try mlx.check(mlx.mlx_array_eval(casted));
        try owned.own(casted);
        return casted;
    }

    fn loadSignsF32(r: *const Reader, owned: *Owned, base: []const u8) !Array {
        if (r.c.hadamard_block == 0) return .{};
        var nb: [320]u8 = undefined;
        const raw = try r.share(try std.fmt.bufPrint(&nb, "{s}.signs", .{base}));
        if (raw.ctx == null) return .{};
        if (mlx.mlx_array_dtype(raw) == .float32) {
            try owned.own(raw);
            return raw;
        }
        defer _ = mlx.mlx_array_free(raw);
        var sf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sf);
        try mlx.check(mlx.mlx_astype(&sf, raw, .float32, r.s));
        try mlx.check(mlx.mlx_array_eval(sf));
        try owned.own(sf);
        return sf;
    }

    fn solveQuant(r: *const Reader, w: Array, sc: Array, in_dim: u32) struct { bits: u32, gs: u32, mode: QuantMode } {
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(sc);
        const w_cols: u32 = if (ws.len >= 2) @intCast(ws[ws.len - 1]) else 0;
        const s_cols: u32 = if (ss.len >= 2) @intCast(ss[ss.len - 1]) else 0;
        const mode: QuantMode = switch (r.c.quant.mode) {
            .nvfp4 => .nvfp4,
            .mxfp4 => .mxfp4,
            .mxfp8 => .mxfp8,
            else => .affine,
        };
        if (in_dim > 0 and w_cols > 0 and s_cols > 0) {
            return .{ .bits = (w_cols * 32) / in_dim, .gs = in_dim / s_cols, .mode = mode };
        }
        return .{
            .bits = if (r.c.quant.bits > 0) r.c.quant.bits else 4,
            .gs = if (r.c.quant.group_size > 0) r.c.quant.group_size else 64,
            .mode = mode,
        };
    }

    /// Loads `<base>` projection (dense pre-transposed to `[in, out]` in BF16, or packed quantized, plus optional Hadamard signs).
    fn proj(r: *const Reader, owned: *Owned, base: []const u8, in_dim: u32) !Linear {
        var nb: [320]u8 = undefined;
        const w = try r.need(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        const sc = try r.share(try std.fmt.bufPrint(&nb, "{s}.scales", .{base}));
        const bi = try r.share(try std.fmt.bufPrint(&nb, "{s}.biases", .{base}));
        var lin: Linear = if (sc.ctx != null) blk: {
            const qp = r.solveQuant(w, sc, in_dim);
            break :blk .{ .w = w, .s = sc, .b = bi, .bits = qp.bits, .group_size = qp.gs, .mode = qp.mode };
        } else blk: {
            defer _ = mlx.mlx_array_free(w);
            var src_w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(src_w);
            if (mlx.mlx_array_dtype(w) != .bfloat16) {
                try mlx.check(mlx.mlx_astype(&src_w, w, .bfloat16, r.s));
            } else {
                try mlx.check(mlx.mlx_array_set(&src_w, w));
            }
            var t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(t);
            try mlx.check(mlx.mlx_transpose(&t, src_w, r.s));
            const copy = try arr_util.materializedOwnedCopy(r.s, t);
            errdefer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.mlx_array_eval(copy));
            break :blk .{ .w = copy };
        };
        const signs = try r.loadSignsF32(owned, base);
        if (signs.ctx != null) {
            const payload = try gpa.create(LoraPayload);
            payload.* = .{ .base = lin, .signs_f32 = signs, .hadamard_block = @intCast(r.c.hadamard_block) };
            try owned.loras.append(gpa, payload);
            lin.ext = .{ .t = &LoraTable.table, .w = .{ .w = .{ .ctx = lin.w.ctx }, .state = payload } };
        }
        return lin;
    }

    /// Loads `[out, in]` table (`embed_tokens` or `lm_head`) without pre-transposing.
    fn tableAt(r: *const Reader, base: []const u8, in_dim: u32) !Linear {
        var nb: [320]u8 = undefined;
        const w = try r.need(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        const sc = try r.share(try std.fmt.bufPrint(&nb, "{s}.scales", .{base}));
        const bi = try r.share(try std.fmt.bufPrint(&nb, "{s}.biases", .{base}));
        if (sc.ctx == null) {
            if (mlx.mlx_array_dtype(w) == .bfloat16) return .{ .w = w };
            defer _ = mlx.mlx_array_free(w);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, w, .bfloat16, r.s));
            try mlx.check(mlx.mlx_array_eval(bf));
            return .{ .w = bf };
        }
        const qp = r.solveQuant(w, sc, in_dim);
        return .{ .w = w, .s = sc, .b = bi, .bits = qp.bits, .group_size = qp.gs, .mode = qp.mode };
    }
};

fn probePrefix(src: *const quant_abi.Source) ?[]const u8 {
    for ([_][]const u8{ "language_model.model", "model.language_model", "model" }) |p| {
        var nb: [96]u8 = undefined;
        const k = std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{p}) catch continue;
        if (src.tensor(k).ctx != null) return p;
    }
    return null;
}

fn joinRows(o: *Owned, parts: []const *Linear, s: mlx.mlx_stream) !Joined {
    var triples: [4][3]*Array = undefined;
    var originals: [4][3]Array = undefined;
    for (parts, 0..) |p, i| {
        triples[i] = .{ &p.w, &p.s, &p.b };
        originals[i] = .{ p.w, p.s, p.b };
    }
    const fused = (try fuseRowGroup(triples[0..parts.len], s)) orelse return .{};
    for (originals[0..parts.len]) |orig| for (orig) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_]Array{ fused.w, fused.s, fused.b }) |a| try o.own(a);
    const q = parts[0];
    return .{ .lin = .{ .w = fused.w, .s = fused.s, .b = fused.b, .bits = q.bits, .group_size = q.group_size, .mode = q.mode }, .widths = fused.widths };
}

fn loadLayer(m: *Loaded, r: *const Reader, c: *const config.Config, i: u32, s: mlx.mlx_stream) !DenseLayer {
    var nb: [256]u8 = undefined;
    const in_norm = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.input_layernorm.weight", .{i}), false);
    const post_norm = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}), false);

    const mixer: Mixer = if (c.linear(i)) blk: {
        const hidden = c.hidden_size;
        var qkv = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.in_proj_qkv", .{i}), hidden);
        var z = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.in_proj_z", .{i}), hidden);
        var a = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.in_proj_a", .{i}), hidden);
        var bb = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.in_proj_b", .{i}), hidden);
        const out = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.out_proj", .{i}), c.linear_num_value_heads * c.linear_value_head_dim);
        const can_join_gdn = qkv.s.ctx != null and z.s.ctx != null and a.s.ctx != null and bb.s.ctx != null and
            qkv.ext == null and z.ext == null and a.ext == null and bb.ext == null;
        const in_j = if (can_join_gdn) try joinRows(&m.owned, &.{ &qkv, &z, &a, &bb }, s) else Joined{};
        for ([_]Linear{ qkv, z, a, bb, out }) |l| try m.owned.linear(l);

        var conv_w = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.conv1d.weight", .{i}), false);
        const csh = mlx.getShape(conv_w);
        if (csh.len == 3 and csh[1] == 1 and csh[2] > 1) {
            var sw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sw);
            try mlx.check(mlx.mlx_swapaxes(&sw, conv_w, 1, 2, s));
            conv_w = try arr_util.materializedOwnedCopy(s, sw);
            try mlx.check(mlx.mlx_array_eval(conv_w));
            try m.owned.own(conv_w);
        }
        break :blk .{ .gdn = .{
            .qkv = qkv,
            .z = z,
            .a = a,
            .b = bb,
            .out = out,
            .in = in_j,
            .conv_w = conv_w,
            .A_log = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.A_log", .{i}), true),
            .dt_bias = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.dt_bias", .{i}), true),
            .norm_w = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.norm.weight", .{i}), false),
            .geo = m.geo,
        } };
    } else blk: {
        const hidden = c.hidden_size;
        var q = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.self_attn.q_proj", .{i}), hidden);
        var k = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.self_attn.k_proj", .{i}), hidden);
        var v = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.self_attn.v_proj", .{i}), hidden);
        const o = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.self_attn.o_proj", .{i}), c.num_attention_heads * c.head_dim);
        const can_join_qkv = kit.mlx_device.naxAvailable() and q.s.ctx != null and k.s.ctx != null and v.s.ctx != null and
            q.ext == null and k.ext == null and v.ext == null;
        const qkv = if (can_join_qkv) try joinRows(&m.owned, &.{ &q, &k, &v }, s) else Joined{};
        for ([_]Linear{ q, k, v, o }) |l| try m.owned.linear(l);
        break :blk .{ .attn = .{
            .q = q,
            .k = k,
            .v = v,
            .o = o,
            .q_norm = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), false),
            .k_norm = try r.norm(&m.owned, try r.name(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), false),
            .qkv = qkv,
            .geo = .{
                .heads = @intCast(c.num_attention_heads),
                .kv_heads = @intCast(c.num_key_value_heads),
                .head_dim = @intCast(c.head_dim),
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar))),
                .rope_dims = @intCast(c.ropeDims()),
                .rope_base = c.rope_theta,
            },
            .angles = &m.angles,
        } };
    };

    var gate = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.mlp.gate_proj", .{i}), c.hidden_size);
    var up = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.mlp.up_proj", .{i}), c.hidden_size);
    const down = try r.proj(&m.owned, try r.name(&nb, "layers.{d}.mlp.down_proj", .{i}), c.intermediate_size);
    const gu = if (gate.s.ctx != null and up.s.ctx != null and gate.ext == null and up.ext == null)
        try joinRows(&m.owned, &.{ &gate, &up }, s)
    else
        Joined{};
    for ([_]Linear{ gate, up, down }) |l| try m.owned.linear(l);

    return .{
        .input_norm = in_norm,
        .mixer = mixer,
        .post_norm = post_norm,
        .mlp = .{ .gate = gate, .up = up, .down = down, .gu = gu },
    };
}

fn sliceRow(g: *Graph, arr: Array, idx: usize) !Array {
    const sh = ops.shape(arr);
    const i: c_int = @intCast(idx);
    const sl = try g.sliceAxis(arr, 0, i, i + 1);
    return g.reshape(sl, &.{sh[1]});
}

fn transpose2d(g: *Graph, arr: Array) !Array {
    return g.contiguous(try g.transpose(arr, &.{ 1, 0 }));
}

fn attachLinearLora(
    lin: *Linear,
    owned: *Owned,
    r: *const Reader,
    g: *Graph,
    eval_list: *std.ArrayList(Array),
    key_prefix: []const u8,
    alpha: f32,
    p_idx: ?usize,
    rem_idx: ?usize,
    act: ops.Dtype,
) !void {
    var kb: [256]u8 = undefined;
    const ka = try std.fmt.bufPrint(&kb, "{s}.lora_a", .{key_prefix});
    if (!r.has(ka)) return;
    const raw_a = try g.adopt(try r.need(ka));
    const kb_str = try std.fmt.bufPrint(&kb, "{s}.lora_b", .{key_prefix});
    const raw_b = try g.adopt(try r.need(kb_str));

    const sa = ops.shape(raw_a);
    const rank_f: f32 = @floatFromInt(sa[0]);
    const scale: f32 = if (alpha > 0.0 and rank_f > 0.0) alpha / rank_f else 1.0;

    var b_f32 = try g.mulScalar(try g.astype(raw_b, .float32), scale);
    if (p_idx != null and rem_idx != null) {
        var kb_p: [256]u8 = undefined;
        var kb_r: [256]u8 = undefined;
        const kp = try std.fmt.bufPrint(&kb_p, "{s}.pass_delta", .{key_prefix});
        const kr = try std.fmt.bufPrint(&kb_r, "{s}.rem_delta", .{key_prefix});
        if (r.has(kp) and r.has(kr)) {
            const pd = try g.adopt(try r.need(kp));
            const rd = try g.adopt(try r.need(kr));
            const g_p = try sliceRow(g, pd, p_idx.?);
            const g_r = try sliceRow(g, rd, rem_idx.?);
            const gate = try g.add(try g.addScalar(g_p, 1.0), g_r);
            b_f32 = try g.mul(b_f32, gate);
        }
    }

    const a_t = g.escape(try transpose2d(g, try g.astype(raw_a, act)));
    errdefer _ = mlx.mlx_array_free(a_t);
    const b_t = g.escape(try transpose2d(g, try g.astype(b_f32, act)));
    errdefer _ = mlx.mlx_array_free(b_t);
    try owned.own(a_t);
    try owned.own(b_t);
    try eval_list.append(gpa, a_t);
    try eval_list.append(gpa, b_t);

    var base_lin = lin.*;
    var signs_f32: Array = .{};
    var had_blk: c_int = 0;
    if (lin.ext) |existing| {
        if (existing.w.state) |st| {
            const prev: *const LoraPayload = @ptrCast(@alignCast(st));
            base_lin = prev.base;
            signs_f32 = prev.signs_f32;
            had_blk = prev.hadamard_block;
        }
    }
    base_lin.ext = null;

    const payload = try gpa.create(LoraPayload);
    payload.* = .{
        .base = base_lin,
        .signs_f32 = signs_f32,
        .hadamard_block = had_blk,
        .a_t = a_t,
        .b_t = b_t,
    };
    try owned.loras.append(gpa, payload);

    const ext: ExtWeight = .{
        .t = &LoraTable.table,
        .w = .{ .w = .{ .ctx = lin.w.ctx }, .state = payload },
    };
    lin.ext = ext;
}

fn attachLayerLora(
    L: *DenseLayer,
    owned: *Owned,
    r: *const Reader,
    g: *Graph,
    eval_list: *std.ArrayList(Array),
    prefix: []const u8,
    alpha: f32,
    p_idx: ?usize,
    rem_idx: ?usize,
    act: ops.Dtype,
) !void {
    var pb: [256]u8 = undefined;
    switch (L.mixer) {
        .gdn => |*gd| {
            gd.in = .{};
            try attachLinearLora(&gd.qkv, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.in_proj_qkv", .{prefix}), alpha, p_idx, rem_idx, act);
            try attachLinearLora(&gd.a, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.in_proj_a", .{prefix}), alpha, p_idx, rem_idx, act);
            try attachLinearLora(&gd.b, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.in_proj_b", .{prefix}), alpha, p_idx, rem_idx, act);
            try attachLinearLora(&gd.out, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.out_proj", .{prefix}), alpha, p_idx, rem_idx, act);
        },
        .attn => |*at| {
            at.qkv = .{};
            try attachLinearLora(&at.q, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.q_proj", .{prefix}), alpha, p_idx, rem_idx, act);
            try attachLinearLora(&at.k, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.k_proj", .{prefix}), alpha, p_idx, rem_idx, act);
            try attachLinearLora(&at.v, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.v_proj", .{prefix}), alpha, p_idx, rem_idx, act);
            try attachLinearLora(&at.o, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.o_proj", .{prefix}), alpha, p_idx, rem_idx, act);
        },
    }
    L.mlp.gu = .{};
    try attachLinearLora(&L.mlp.up, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.mlp.up_proj", .{prefix}), alpha, p_idx, rem_idx, act);
    try attachLinearLora(&L.mlp.down, owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.mlp.down_proj", .{prefix}), alpha, p_idx, rem_idx, act);
}

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    const src = ctx.weights orelse return error.NoWeightSource;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    const prefix = probePrefix(src) orelse return error.MissingWeight;

    var r: Reader = .{ .src = src, .prefix = prefix, .c = c, .s = s };
    defer r.close();

    // If `loop_adapter.safetensors` is not indexed in `model.safetensors.index.json`, load it directly as a sidecar.
    if (c.loop.num_passes > 1 and !r.has("workspace_entry.norm_s.weight") and ctx.dir.has("loop_adapter.safetensors")) {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const pz = try bufPrintZ(&pbuf, "{s}/loop_adapter.safetensors", .{ctx.model_dir.slice()});
        r.extra_map = mlx.mlx_map_string_to_array_new();
        r.extra_meta = mlx.mlx_map_string_to_string_new();
        const cpu_s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu_s);
        if (mlx.mlx_load_safetensors(&r.extra_map, &r.extra_meta, pz.ptr, cpu_s) != 0) return error.MissingWeight;
    }

    const act: ops.Dtype = .bfloat16;
    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    m.* = .{
        .caps = ctx.parsed.caps,
        .geo = .{
            .hk = @intCast(c.linear_num_key_heads),
            .hv = @intCast(c.linear_num_value_heads),
            .dk = @intCast(c.linear_key_head_dim),
            .dv = @intCast(c.linear_value_head_dim),
            .kernel = @intCast(c.linear_conv_kernel_dim),
            .state = .bfloat16,
            .qk_eps = 1e-6,
            .arch = "qwen3_5_moe",
            .q_scale = .{ .ctx = null },
            .k_scale = .{ .ctx = null },
            .ones = .{ .ctx = null },
        },
        .base = .{
            .weights = undefined,
            .shared = Shared.init(c.rms_norm_eps, c.rms_norm_eps),
            .a = gpa,
            .s = s,
            .placeholders = ctx.parsed.placeholder_ids,
            .row_exact = .off,
        },
    };
    errdefer m.release();

    try gdn.consts(&m.geo, act, s);
    if (!mlx.noGpuBackend() and mlx.streamIsGpu(s)) {
        m.geo.gate_fn = gdn.compileGate(m.geo.state, s);
    }

    const lp = c.loop;
    const n_pre: usize = lp.core_start;
    const n_core: usize = lp.core_end - lp.core_start;
    const n_coda: usize = c.num_hidden_layers - lp.core_end;
    const n_extra: usize = lp.num_passes - 1;

    m.prelude = try gpa.alloc(DenseLayer, n_pre);
    for (m.prelude, 0..) |*L, i| L.* = try loadLayer(m, &r, c, @intCast(i), s);

    m.core_pass0 = try gpa.alloc(DenseLayer, n_core);
    for (m.core_pass0, 0..) |*L, j| L.* = try loadLayer(m, &r, c, @intCast(n_pre + j), s);

    m.coda = try gpa.alloc(DenseLayer, n_coda);
    for (m.coda, 0..) |*L, k| L.* = try loadLayer(m, &r, c, @intCast(lp.core_end + k), s);

    var ws_entry: ?WorkspaceEntry = null;
    if (n_extra > 0) {
        var eval_list: std.ArrayList(Array) = .empty;
        defer eval_list.deinit(gpa);
        var g = Graph.init(gpa, s);
        defer g.deinit();

        m.core_extra = try gpa.alloc([]DenseLayer, n_extra);
        @memset(m.core_extra, &.{});
        m.mixers = try gpa.alloc([]CrossPassMixer, n_extra);
        @memset(m.mixers, &.{});
        m.ws_passes = try gpa.alloc(WorkspacePass, n_extra);

        const ws_ns = g.escape(try g.astype(try g.adopt(try r.need("workspace_entry.norm_s.weight")), .float32));
        try m.owned.own(ws_ns);
        try eval_list.append(gpa, ws_ns);
        const ws_na = g.escape(try g.astype(try g.adopt(try r.need("workspace_entry.norm_a.weight")), .float32));
        try m.owned.own(ws_na);
        try eval_list.append(gpa, ws_na);
        const ws_ea = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need("workspace_entry.entry_a")), .float32)));
        try m.owned.own(ws_ea);
        try eval_list.append(gpa, ws_ea);
        const ws_eb = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need("workspace_entry.entry_b")), .float32)));
        try m.owned.own(ws_eb);
        try eval_list.append(gpa, ws_eb);

        const g_sb = try g.astype(try g.adopt(try r.need("workspace_entry.g_state_base")), .float32);
        const g_sp = try g.astype(try g.adopt(try r.need("workspace_entry.g_state_pass")), .float32);
        const g_sr = try g.astype(try g.adopt(try r.need("workspace_entry.g_state_rem")), .float32);
        const g_mb = try g.astype(try g.adopt(try r.need("workspace_entry.g_mix_base")), .float32);
        const g_mp = try g.astype(try g.adopt(try r.need("workspace_entry.g_mix_pass")), .float32);
        const g_mr = try g.astype(try g.adopt(try r.need("workspace_entry.g_mix_rem")), .float32);

        for (0..n_extra) |p_idx| {
            const rem_idx = n_extra - 1 - p_idx;
            const gs = g.escape(try g.tanh(try g.add(try g.add(g_sb, try sliceRow(&g, g_sp, p_idx)), try sliceRow(&g, g_sr, rem_idx))));
            const gm = g.escape(try g.add(try g.add(g_mb, try sliceRow(&g, g_mp, p_idx)), try sliceRow(&g, g_mr, rem_idx)));
            try m.owned.own(gs);
            try m.owned.own(gm);
            try eval_list.append(gpa, gs);
            try eval_list.append(gpa, gm);
            m.ws_passes[p_idx] = .{ .gs_eff = gs, .gm_eff = gm };
            m.core_extra[p_idx] = try gpa.alloc(DenseLayer, n_core);
            m.mixers[p_idx] = try gpa.alloc(CrossPassMixer, n_core);
        }
        ws_entry = .{
            .norm_s = ws_ns,
            .norm_a = ws_na,
            .entry_a_t = ws_ea,
            .entry_b_t = ws_eb,
            .passes = m.ws_passes,
        };

        var kb: [256]u8 = undefined;
        for (0..n_core) |j| {
            const mn = g.escape(try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.norm.weight", .{j}))), .float32));
            const ma = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.mix_a", .{j}))), .float32)));
            const mb = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.mix_b", .{j}))), .float32)));
            try m.owned.own(mn);
            try m.owned.own(ma);
            try m.owned.own(mb);
            try eval_list.append(gpa, mn);
            try eval_list.append(gpa, ma);
            try eval_list.append(gpa, mb);

            const dk_b = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.delta_kappa", .{j}))), .float32);
            const dk_p = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.dkappa_pass", .{j}))), .float32);
            const dk_r = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.dkappa_rem", .{j}))), .float32);
            const gm_b = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.gamma", .{j}))), .float32);
            const gm_p = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.gamma_pass", .{j}))), .float32);
            const gm_r = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.gamma_rem", .{j}))), .float32);

            for (0..n_extra) |p_idx| {
                const rem_idx = n_extra - 1 - p_idx;
                const one_dk = g.escape(try g.addScalar(try g.add(try g.add(dk_b, try sliceRow(&g, dk_p, p_idx)), try sliceRow(&g, dk_r, rem_idx)), 1.0));
                const g_eff = g.escape(try g.add(try g.add(gm_b, try sliceRow(&g, gm_p, p_idx)), try sliceRow(&g, gm_r, rem_idx)));
                try m.owned.own(one_dk);
                try m.owned.own(g_eff);
                try eval_list.append(gpa, one_dk);
                try eval_list.append(gpa, g_eff);
                m.mixers[p_idx][j] = .{
                    .norm = mn,
                    .mix_a_t = ma,
                    .mix_b_t = mb,
                    .one_plus_dk = one_dk,
                    .g_eff = g_eff,
                };

                m.core_extra[p_idx][j] = m.core_pass0[j];
                const pfx = try std.fmt.bufPrint(&kb, "core_steps.{d}.layer", .{j});
                try attachLayerLora(&m.core_extra[p_idx][j], &m.owned, &r, &g, &eval_list, pfx, lp.lora_alpha, p_idx, rem_idx, act);
            }
        }

        const n_coda_lora = @min(lp.coda_lora_layers, n_coda);
        for (0..n_coda_lora) |k| {
            const pfx = try std.fmt.bufPrint(&kb, "coda.{d}", .{k});
            try attachLayerLora(&m.coda[k], &m.owned, &r, &g, &eval_list, pfx, lp.lora_alpha, null, null, act);
        }

        if (eval_list.items.len > 0) {
            try ops.evalMany(eval_list.items);
        }
    }

    var nb: [256]u8 = undefined;
    const embed_base = try r.name(&nb, "embed_tokens", .{});
    const embed = try r.tableAt(embed_base, c.hidden_size);
    try m.owned.linear(embed);
    m.embed_signs_f32 = try r.loadSignsF32(&m.owned, embed_base);
    const final_norm = try r.norm(&m.owned, try r.name(&nb, "norm.weight", .{}), false);

    const head: Linear = blk: {
        const nested = if (std.mem.eql(u8, prefix, "language_model.model")) "language_model" else prefix;
        var hb: [160]u8 = undefined;
        for ([_][]const u8{ try std.fmt.bufPrint(&hb, "{s}.lm_head", .{nested}), "lm_head" }) |base| {
            var kb_w: [192]u8 = undefined;
            if (r.has(try std.fmt.bufPrint(&kb_w, "{s}.weight", .{base}))) {
                const hd = try r.tableAt(base, c.hidden_size);
                try m.owned.linear(hd);
                m.head_signs_f32 = try r.loadSignsF32(&m.owned, base);
                break :blk hd;
            }
        }
        if (!c.tie_word_embeddings) return error.MissingWeight;
        m.head_signs_f32 = m.embed_signs_f32;
        break :blk embed;
    };

    m.base.weights = .{
        .embed = .{
            .table = embed,
            .signs_f32 = m.embed_signs_f32,
            .hadamard_block = @intCast(c.hadamard_block),
            .hidden = @intCast(c.hidden_size),
            .act = act,
        },
        .prelude = m.prelude,
        .core_pass0 = m.core_pass0,
        .core_extra = m.core_extra,
        .coda = m.coda,
        .workspace_entry = ws_entry,
        .mixers = m.mixers,
        .final_norm = final_norm,
        .head = head,
        .head_signs_f32 = m.head_signs_f32,
        .hadamard_block = @intCast(c.hadamard_block),
        .mtp_pre_norm = lp.mtp_pre_norm,
        .has_mtp = c.has_mtp,
        .loop_cd_omega = lp.loop_cd_omega,
        .loop_cd_ref_pass = lp.loop_cd_ref_pass,
        .loop_cd_rms_match = lp.loop_cd_rms_match,
    };

    kit.log.info("[looped_qwen38] loaded v3.1 recurrent adapter: T={d}, core={d}..{d}, cache_slots={d}, mtp={}, cd_omega={d:.3}, cd_ref_pass={d}, hadamard_block={d}\n", .{
        lp.num_passes, lp.core_start, lp.core_end, c.cacheLayers(), c.has_mtp, lp.loop_cd_omega, lp.loop_cd_ref_pass, c.hadamard_block,
    });
    return m;
}

pub fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = switch (e) {
            error.MissingWeight => Verdict.refuse(.failed, "MissingWeight"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

pub fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    m.release();
    gpa.destroy(m);
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "looped_qwen38: forward mode not declared");
    return run_mod.tableForward(LoopedDense, &m.base, f, out);
}

fn buildUnrotatedMtpHead(owned: *Owned, head: *const Linear, head_signs_f32: Array, block: c_int, s: mlx.mlx_stream) !Linear {
    const sh = mlx.getShape(head.w);
    if (sh.len < 2 or head.s.ctx == null) return head.*;
    const vocab: c_int = sh[0];
    const w_cols: c_int = sh[1];
    const s_cols: c_int = mlx.getShape(head.s)[1];
    const chunk_rows: c_int = 16384;

    var w_parts: std.ArrayList(Array) = .empty;
    defer {
        for (w_parts.items) |a| _ = mlx.mlx_array_free(a);
        w_parts.deinit(gpa);
    }
    var s_parts: std.ArrayList(Array) = .empty;
    defer {
        for (s_parts.items) |a| _ = mlx.mlx_array_free(a);
        s_parts.deinit(gpa);
    }
    var b_parts: std.ArrayList(Array) = .empty;
    defer {
        for (b_parts.items) |a| _ = mlx.mlx_array_free(a);
        b_parts.deinit(gpa);
    }

    var start: c_int = 0;
    while (start < vocab) : (start += chunk_rows) {
        const stop: c_int = @min(vocab, start + chunk_rows);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        try mlx.check(mlx.mlx_slice(&cw, head.w, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, w_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var cs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cs);
        try mlx.check(mlx.mlx_slice(&cs, head.s, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, s_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var cb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cb);
        if (head.b.ctx != null) {
            try mlx.check(mlx.mlx_slice(&cb, head.b, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, s_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        }

        var dq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dq);
        try mlx.check(mlx.mlx_dequantize(&dq, cw, cs, cb, mlx.mlx_optional_int.some(@intCast(head.group_size)), mlx.mlx_optional_int.some(@intCast(head.bits)), head.mode.cstr(), .{}, .{}, s));

        const unrot = try mtp.fwht(dq, head_signs_f32, block, true, .bfloat16, s);
        defer _ = mlx.mlx_array_free(unrot);

        var qvec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qvec);
        try mlx.check(mlx.mlx_quantize(&qvec, unrot, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));

        var qw = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(qw);
        try mlx.check(mlx.mlx_vector_array_get(&qw, qvec, 0));
        var qs = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(qs);
        try mlx.check(mlx.mlx_vector_array_get(&qs, qvec, 1));
        var qb = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(qb);
        try mlx.check(mlx.mlx_vector_array_get(&qb, qvec, 2));
        try ops.evalMany(&.{ qw, qs, qb });
        try w_parts.append(gpa, qw);
        try s_parts.append(gpa, qs);
        try b_parts.append(gpa, qb);
    }

    const concat0 = struct {
        fn run(items: []const Array, st: mlx.mlx_stream) !Array {
            const vec = mlx.mlx_vector_array_new_data(items.ptr, items.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, st));
            return out;
        }
    }.run;

    const full_w = try concat0(w_parts.items, s);
    errdefer _ = mlx.mlx_array_free(full_w);
    const full_s = try concat0(s_parts.items, s);
    errdefer _ = mlx.mlx_array_free(full_s);
    const full_b = try concat0(b_parts.items, s);
    errdefer _ = mlx.mlx_array_free(full_b);
    try ops.evalMany(&.{ full_w, full_s, full_b });

    const out_lin: Linear = .{ .w = full_w, .s = full_s, .b = full_b, .bits = 8, .group_size = 64, .mode = .affine };
    try owned.linear(out_lin);
    return out_lin;
}

pub fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    const l = switch (which) {
        .embed => &m.base.weights.embed.table,
        .head => if (m.mtp_head.w.ctx != null) &m.mtp_head else &m.base.weights.head,
    };
    if (l.w.ctx == null) return Verdict.refuse(.unsupported, "looped_qwen38: missing trunk weight");
    out.* = .{ .w = .{ .ctx = l.w.ctx }, .scales = .{ .ctx = l.s.ctx }, .biases = .{ .ctx = l.b.ctx } };
    if (l.s.ctx != null) {
        out.bits = @intCast(l.bits);
        out.group_size = l.group_size;
    }
    return .ok;
}

fn headLoad(mp: *anyopaque, ctx: *const abi.LoadCtx) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (m.head != null) return .ok;
    const c = config.of(ctx.parsed);
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    if (c.hadamard_block > 0 and m.head_signs_f32.ctx != null and m.mtp_head.w.ctx == null) {
        m.mtp_head = buildUnrotatedMtpHead(&m.owned, &m.base.weights.head, m.head_signs_f32, @intCast(c.hadamard_block), s) catch |e| {
            return Verdict.named(.failed, @errorName(e));
        };
    }
    m.head = mtp.load(c, &m.base.weights.embed.table, m.embed_signs_f32, m.head_signs_f32, ctx.dir, ctx.model_dir.slice(), s) catch |e| {
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

fn headSlot(_: *anyopaque, _: u32) callconv(.c) Verdict {
    return .ok;
}

fn headRelease(_: *anyopaque, _: u32) callconv(.c) void {}
fn headTruncate(_: *anyopaque, _: u32, _: u64) callconv(.c) void {}

fn headAdopt(_: *anyopaque, _: u32, _: abi.Handle) callconv(.c) Verdict {
    return .ok;
}

fn headSelect(_: *anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "the engine selects drafts");
}

fn headBill(_: *const abi.Parsed) callconv(.c) u64 {
    return 0;
}

fn headForward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    const h = &(m.head orelse return Verdict.refuse(.failed, "looped_qwen38: no MTP head loaded"));
    mtp.forward(h, f, out) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn headForwardLanes(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    const h = &(m.head orelse return Verdict.refuse(.failed, "looped_qwen38: no MTP head loaded"));
    mtp.forwardLanes(h, f, out) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn headFingerprint(_: *anyopaque) callconv(.c) u32 {
    return 0;
}

// ── Conformance Fixture (`mlx-serve plugin check`) ──
// Builds a complete 4-layer hybrid GDN+GQA pack with `T=2` recurrent `WorkspaceEntry` + `CrossPassMixer` + LoRA!

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const fx = kit.sdk.fixture;
    const v = 260;
    const h = 64;
    const inter = 128;
    const heads = 2;
    const kv_heads = 1;
    const hd = 32;
    const hk = 1;
    const hv = 2;
    const dk = 32;
    const dv = 32;
    const conv = 2 * hk * dk + hv * dv;
    const rank = 4;

    var tensors: std.ArrayList(fx.Tensor) = .empty;
    var seed: u64 = 38;
    const put = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(fx.Tensor), sd: *u64, nm: []const u8, sh: []const u64, sc: f32) !void {
            var n: usize = 1;
            for (sh) |d| n *= @intCast(d);
            sd.* += 1;
            try list.append(al, .{ .name = nm, .shape = sh, .data = try fx.randomF32(al, sd.*, n, sc) });
        }
    }.f;

    const ones = try a.alloc(f32, h);
    @memset(ones, 1.0);
    const zeros_h = try a.alloc(f32, h);
    @memset(zeros_h, 0.0);

    try put(a, &tensors, &seed, "language_model.model.embed_tokens.weight", &.{ v, h }, 0.5);
    try put(a, &tensors, &seed, "language_model.lm_head.weight", &.{ v, h }, 0.1);
    try tensors.append(a, .{ .name = "language_model.model.norm.weight", .shape = &.{h}, .data = ones });

    for (0..4) |i| {
        const L = struct {
            fn n(al: std.mem.Allocator, li: usize, leaf: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "language_model.model.layers.{d}.{s}", .{ li, leaf });
            }
        };
        try tensors.append(a, .{ .name = try L.n(a, i, "input_layernorm.weight"), .shape = &.{h}, .data = ones });
        try tensors.append(a, .{ .name = try L.n(a, i, "post_attention_layernorm.weight"), .shape = &.{h}, .data = ones });
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.gate_proj.weight"), &.{ inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.up_proj.weight"), &.{ inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.down_proj.weight"), &.{ h, inter }, 0.1);
        if (i % 4 != 3) {
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_qkv.weight"), &.{ conv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_z.weight"), &.{ hv * dv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_a.weight"), &.{ hv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_b.weight"), &.{ hv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.conv1d.weight"), &.{ conv, 4, 1 }, 0.3);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.A_log"), &.{hv}, 0.5);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.dt_bias"), &.{hv}, 0.5);
            try tensors.append(a, .{ .name = try L.n(a, i, "linear_attn.norm.weight"), .shape = &.{dv}, .data = ones[0..dv] });
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.out_proj.weight"), &.{ h, hv * dv }, 0.1);
        } else {
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.q_proj.weight"), &.{ 2 * heads * hd, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.k_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.v_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.o_proj.weight"), &.{ h, heads * hd }, 0.1);
            try tensors.append(a, .{ .name = try L.n(a, i, "self_attn.q_norm.weight"), .shape = &.{hd}, .data = ones[0..hd] });
            try tensors.append(a, .{ .name = try L.n(a, i, "self_attn.k_norm.weight"), .shape = &.{hd}, .data = ones[0..hd] });
        }
    }

    // Recurrent WorkspaceEntry + CrossPassMixer + LoRA weights for core layers 1..3 (2 core layers, T=2 -> 6 total slots)
    try tensors.append(a, .{ .name = "workspace_entry.norm_s.weight", .shape = &.{h}, .data = ones });
    try tensors.append(a, .{ .name = "workspace_entry.norm_a.weight", .shape = &.{h}, .data = ones });
    try put(a, &tensors, &seed, "workspace_entry.entry_a", &.{ rank, 2 * h }, 0.05);
    try put(a, &tensors, &seed, "workspace_entry.entry_b", &.{ h, rank }, 0.05);
    try put(a, &tensors, &seed, "workspace_entry.g_state_base", &.{h}, 0.1);
    try put(a, &tensors, &seed, "workspace_entry.g_state_pass", &.{ 2, h }, 0.05);
    try put(a, &tensors, &seed, "workspace_entry.g_state_rem", &.{ 2, h }, 0.05);
    try put(a, &tensors, &seed, "workspace_entry.g_mix_base", &.{h}, 0.1);
    try put(a, &tensors, &seed, "workspace_entry.g_mix_pass", &.{ 2, h }, 0.05);
    try put(a, &tensors, &seed, "workspace_entry.g_mix_rem", &.{ 2, h }, 0.05);

    for (0..2) |j| {
        const P = struct {
            fn k(al: std.mem.Allocator, step: usize, leaf: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "core_steps.{d}.{s}", .{ step, leaf });
            }
        };
        try tensors.append(a, .{ .name = try P.k(a, j, "mixer.norm.weight"), .shape = &.{h}, .data = ones });
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.mix_a"), &.{ rank, h }, 0.05);
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.mix_b"), &.{ h, rank }, 0.05);
        try tensors.append(a, .{ .name = try P.k(a, j, "mixer.delta_kappa"), .shape = &.{h}, .data = zeros_h });
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.dkappa_pass"), &.{ 2, h }, 0.02);
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.dkappa_rem"), &.{ 2, h }, 0.02);
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.gamma"), &.{h}, 0.05);
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.gamma_pass"), &.{ 2, h }, 0.02);
        try put(a, &tensors, &seed, try P.k(a, j, "mixer.gamma_rem"), &.{ 2, h }, 0.02);

        // Attach a pass-gated LoRA on core linear_attn.out_proj and mlp.down_proj to exercise LoraTable end-to-end!
        try put(a, &tensors, &seed, try P.k(a, j, "layer.linear_attn.out_proj.lora_a"), &.{ rank, hv * dv }, 0.05);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.linear_attn.out_proj.lora_b"), &.{ h, rank }, 0.05);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.linear_attn.out_proj.pass_delta"), &.{ 2, rank }, 0.02);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.linear_attn.out_proj.rem_delta"), &.{ 2, rank }, 0.02);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.mlp.down_proj.lora_a"), &.{ rank, inter }, 0.05);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.mlp.down_proj.lora_b"), &.{ h, rank }, 0.05);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.mlp.down_proj.pass_delta"), &.{ 2, rank }, 0.02);
        try put(a, &tensors, &seed, try P.k(a, j, "layer.mlp.down_proj.rem_delta"), &.{ 2, rank }, 0.02);
    }

    // Coda layer 0 (full attention layer 3) LoRA on self_attn.o_proj
    try put(a, &tensors, &seed, "coda.0.self_attn.o_proj.lora_a", &.{ rank, heads * hd }, 0.05);
    try put(a, &tensors, &seed, "coda.0.self_attn.o_proj.lora_b", &.{ h, rank }, 0.05);

    // Sidecar MTP fixture (`model-mtp.safetensors`) to conformance-test `headLoad`, `headForward`, and `headForwardLanes` on GPU stream!
    var mtp_tensors: std.ArrayList(fx.Tensor) = .empty;
    try put(a, &mtp_tensors, &seed, "mtp.fc.weight", &.{ h, 2 * h }, 0.05);
    try mtp_tensors.append(a, .{ .name = "mtp.pre_fc_norm_embedding.weight", .shape = &.{h}, .data = ones });
    try mtp_tensors.append(a, .{ .name = "mtp.pre_fc_norm_hidden.weight", .shape = &.{h}, .data = ones });
    try mtp_tensors.append(a, .{ .name = "mtp.norm.weight", .shape = &.{h}, .data = ones });
    try mtp_tensors.append(a, .{ .name = "mtp.layers.0.input_layernorm.weight", .shape = &.{h}, .data = ones });
    try mtp_tensors.append(a, .{ .name = "mtp.layers.0.post_attention_layernorm.weight", .shape = &.{h}, .data = ones });
    try mtp_tensors.append(a, .{ .name = "mtp.layers.0.self_attn.q_norm.weight", .shape = &.{hd}, .data = ones[0..hd] });
    try mtp_tensors.append(a, .{ .name = "mtp.layers.0.self_attn.k_norm.weight", .shape = &.{hd}, .data = ones[0..hd] });
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.self_attn.q_proj.weight", &.{ 2 * heads * hd, h }, 0.1);
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.self_attn.k_proj.weight", &.{ kv_heads * hd, h }, 0.1);
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.self_attn.v_proj.weight", &.{ kv_heads * hd, h }, 0.1);
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.self_attn.o_proj.weight", &.{ h, heads * hd }, 0.1);
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.mlp.gate_proj.weight", &.{ inter, h }, 0.1);
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.mlp.up_proj.weight", &.{ inter, h }, 0.1);
    try put(a, &mtp_tensors, &seed, "mtp.layers.0.mlp.down_proj.weight", &.{ h, inter }, 0.1);

    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 256, .content = "<|end|>" },  .{ .id = 257, .content = "<|system|>" },
        .{ .id = 258, .content = "<|user|>" }, .{ .id = 259, .content = "<|assistant|>" },
    };
    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes =
        \\{"model_type":"looped_qwen38","tie_word_embeddings":false,"eos_token_id":256,
        \\ "text_config":{"model_type":"qwen3_5_text","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":260,"rms_norm_eps":1e-6,
        \\ "full_attention_interval":4,"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":32,
        \\ "linear_value_head_dim":32,"linear_conv_kernel_dim":4,"max_position_embeddings":4096,"hidden_act":"silu",
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\ "looped_qwen":{"core_start":1,"core_end":3,"num_passes":2,"lora_alpha":32.0,"coda_lora_layers":1,"mtp_pre_norm":true,"loop_cd_omega":0.15}}
        },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6}" },
        .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
        .{ .name = "tokenizer_config.json", .bytes =
        \\{"eos_token":"<|end|>","chat_template":"{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"}
        },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors.items) },
        .{ .name = "model-mtp.safetensors", .bytes = try fx.safetensors(a, mtp_tensors.items) },
    }) };
}

test {
    _ = config;
    _ = mtp;
}
