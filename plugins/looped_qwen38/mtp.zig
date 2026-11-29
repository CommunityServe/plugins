//! Native Qwen3.5/3.8 1-layer MTP speculative decoding head (`SpecHooks.head`) built purely against `mlx_serve` kit.
//! Loads `model-mtp.safetensors` (or `mtp/weights.safetensors`), auto-detects delta-encoded vs pre-folded RMSNorms,
//! pre-transposes dense BF16 weights, and serves both solo (`forward`) and multi-request (`forwardLanes`) drafting.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const arr_util = kit.mlx_array;
const config = @import("config.zig");

const Linear = kit.bases.kda_hybrid.trunk.Linear;
const verifyQmm = kit.blocks.linear.verify_qmm.verifyQmm;
const fusedSdpa256Prefill = kit.blocks.attention.attn256.fusedSdpa256Prefill;
const sdpaForceFused = kit.blocks.attention.sdpa.sdpaForceFused;

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
pub const MAX_LANES: usize = 32;

pub const QProj = struct {
    w: Array = .{}, // dense: pre-transposed [in, out]; quantized: [out, packed_in]
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,

    pub fn deinit(p: *QProj) void {
        inline for (.{ p.w, p.s, p.b }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        p.* = .{};
    }
};

pub const Head = struct {
    s: mlx.mlx_stream,
    c: *const config.Config,
    embed: *const Linear,
    embed_signs_f32: Array = .{},
    head_signs_f32: Array = .{},
    hadamard_block: c_int = 0,
    fc: QProj,
    pre_fc_norm_emb: Array,
    pre_fc_norm_hidden: Array,
    final_norm: Array,
    input_norm: Array,
    post_attn_norm: Array,
    q_norm: Array,
    k_norm: Array,
    q: QProj,
    k: QProj,
    v: QProj,
    o: QProj,
    gate: QProj,
    up: QProj,
    down: QProj,

    pub fn deinit(h: *Head) void {
        h.fc.deinit();
        h.q.deinit();
        h.k.deinit();
        h.v.deinit();
        h.o.deinit();
        h.gate.deinit();
        h.up.deinit();
        h.down.deinit();
        inline for (.{
            h.pre_fc_norm_emb,
            h.pre_fc_norm_hidden,
            h.final_norm,
            h.input_norm,
            h.post_attn_norm,
            h.q_norm,
            h.k_norm,
        }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }

    fn scale(h: *const Head) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(h.c.query_pre_attn_scalar)));
    }
};

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn mapGet(map: mlx.mlx_map_string_to_array, key: []const u8) ?Array {
    var kb: [320]u8 = undefined;
    const kz = bufPrintZ(&kb, "{s}", .{key}) catch return null;
    var val = mlx.mlx_array_new();
    if (mlx.mlx_map_string_to_array_get(&val, map, kz.ptr) != 0 or val.ctx == null) {
        _ = mlx.mlx_array_free(val);
        return null;
    }
    return val;
}

fn negFraction(arr: Array, s: mlx.mlx_stream) !f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    var lt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lt);
    try mlx.check(mlx.mlx_less(&lt, f, zero, s));
    var ltf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ltf);
    try mlx.check(mlx.mlx_astype(&ltf, lt, .float32, s));
    var m = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m);
    try mlx.check(mlx.mlx_mean(&m, ltf, false, s));
    try mlx.check(mlx.mlx_array_eval(m));
    var out: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&out, m));
    return out;
}

fn normsAreDeltaEncoded(map: mlx.mlx_map_string_to_array, pfx: []const u8, s: mlx.mlx_stream) bool {
    var kb: [256]u8 = undefined;
    var max_neg: f32 = 0;
    const probes = [_][]const u8{
        "layers.0.input_layernorm.weight",
        "layers.0.self_attn.q_norm.weight",
        "norm.weight",
    };
    for (probes) |leaf| {
        const k = std.fmt.bufPrint(&kb, "{s}mtp.{s}", .{ pfx, leaf }) catch continue;
        if (mapGet(map, k)) |arr| {
            defer _ = mlx.mlx_array_free(arr);
            const nf = negFraction(arr, s) catch continue;
            if (nf > max_neg) max_neg = nf;
        }
    }
    return max_neg > 0.05;
}

fn loadNorm(map: mlx.mlx_map_string_to_array, key: []const u8, fold: bool, s: mlx.mlx_stream) !Array {
    const raw = mapGet(map, key) orelse return error.MissingMtpWeight;
    if (!fold) {
        errdefer _ = mlx.mlx_array_free(raw);
        try mlx.check(mlx.mlx_array_eval(raw));
        return raw;
    }
    defer _ = mlx.mlx_array_free(raw);
    const dt = mlx.mlx_array_dtype(raw);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, raw, .float32, s));
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, f, one, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, sum, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn loadProj(map: mlx.mlx_map_string_to_array, base: []const u8, in_dim: u32, s: mlx.mlx_stream) !QProj {
    var kb: [320]u8 = undefined;
    const w = mapGet(map, try std.fmt.bufPrint(&kb, "{s}.weight", .{base})) orelse return error.MissingMtpWeight;
    var w_transferred = false;
    errdefer if (!w_transferred) {
        _ = mlx.mlx_array_free(w);
    };
    const sc = mapGet(map, try std.fmt.bufPrint(&kb, "{s}.scales", .{base})) orelse Array{};
    var sc_transferred = false;
    errdefer if (!sc_transferred and sc.ctx != null) {
        _ = mlx.mlx_array_free(sc);
    };
    const bi = mapGet(map, try std.fmt.bufPrint(&kb, "{s}.biases", .{base})) orelse Array{};
    var bi_transferred = false;
    errdefer if (!bi_transferred and bi.ctx != null) {
        _ = mlx.mlx_array_free(bi);
    };
    if (sc.ctx != null) {
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(sc);
        if (ws.len < 2 or ss.len < 2 or in_dim == 0) return error.UnsupportedMtpHead;
        const w_cols: u32 = @intCast(ws[ws.len - 1]);
        const s_cols: u32 = @intCast(ss[ss.len - 1]);
        if (s_cols == 0) return error.UnsupportedMtpHead;
        const bits = (w_cols * 32) / in_dim;
        const gs = in_dim / s_cols;
        try mlx.check(mlx.mlx_array_eval(w));
        try mlx.check(mlx.mlx_array_eval(sc));
        if (bi.ctx != null) try mlx.check(mlx.mlx_array_eval(bi));
        w_transferred = true;
        sc_transferred = true;
        bi_transferred = true;
        return .{ .w = w, .s = sc, .b = bi, .bits = bits, .group_size = gs };
    }
    if (bi.ctx != null) {
        _ = mlx.mlx_array_free(bi);
        bi_transferred = true;
    }
    var t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose(&t, w, s));
    const copy = try arr_util.materializedOwnedCopy(s, t);
    errdefer _ = mlx.mlx_array_free(copy);
    try mlx.check(mlx.mlx_array_eval(copy));
    _ = mlx.mlx_array_free(w);
    w_transferred = true;
    return .{ .w = copy };
}

pub fn load(
    c: *const config.Config,
    embed: *const Linear,
    embed_signs_f32: Array,
    head_signs_f32: Array,
    dir: *const abi.PackDir,
    model_dir: []const u8,
    s: mlx.mlx_stream,
) !Head {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var arr_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(arr_map);
    var meta_map = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta_map);
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);

    var loaded = false;
    inline for (.{ "model-mtp.safetensors", "mtp/weights.safetensors" }) |rel| {
        if (!loaded and dir.has(rel)) {
            const pz = try bufPrintZ(&path_buf, "{s}/{s}", .{ model_dir, rel });
            if (mlx.mlx_load_safetensors(&arr_map, &meta_map, pz.ptr, cpu_s) == 0) {
                loaded = true;
            }
        }
    }
    if (!loaded) return error.MissingMtpWeight;

    const has_lm_pfx = blk: {
        if (mapGet(arr_map, "language_model.mtp.fc.weight")) |a| {
            _ = mlx.mlx_array_free(a);
            break :blk true;
        }
        break :blk false;
    };
    const pfx: []const u8 = if (has_lm_pfx) "language_model." else "";
    const fold = normsAreDeltaEncoded(arr_map, pfx, s);
    if (fold) kit.log.info("[looped_qwen38/mtp] folding +1 into delta-encoded MTP norms\n", .{});

    var kb: [256]u8 = undefined;
    const K = struct {
        fn k(buf: []u8, p: []const u8, rest: []const u8) []const u8 {
            return std.fmt.bufPrint(buf, "{s}mtp.{s}", .{ p, rest }) catch unreachable;
        }
    };

    const hidden = c.hidden_size;
    var fc = try loadProj(arr_map, K.k(&kb, pfx, "fc"), 2 * hidden, s);
    errdefer fc.deinit();
    const pre_emb = try loadNorm(arr_map, K.k(&kb, pfx, "pre_fc_norm_embedding.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(pre_emb);
    const pre_hid = try loadNorm(arr_map, K.k(&kb, pfx, "pre_fc_norm_hidden.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(pre_hid);
    const final_n = try loadNorm(arr_map, K.k(&kb, pfx, "norm.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(final_n);
    const in_n = try loadNorm(arr_map, K.k(&kb, pfx, "layers.0.input_layernorm.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(in_n);
    const post_n = try loadNorm(arr_map, K.k(&kb, pfx, "layers.0.post_attention_layernorm.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(post_n);
    const q_n = try loadNorm(arr_map, K.k(&kb, pfx, "layers.0.self_attn.q_norm.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(q_n);
    const k_n = try loadNorm(arr_map, K.k(&kb, pfx, "layers.0.self_attn.k_norm.weight"), fold, s);
    errdefer _ = mlx.mlx_array_free(k_n);

    var q = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.self_attn.q_proj"), hidden, s);
    errdefer q.deinit();
    var k = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.self_attn.k_proj"), hidden, s);
    errdefer k.deinit();
    var v = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.self_attn.v_proj"), hidden, s);
    errdefer v.deinit();
    var o = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.self_attn.o_proj"), c.num_attention_heads * c.head_dim, s);
    errdefer o.deinit();
    var gate = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.mlp.gate_proj"), hidden, s);
    errdefer gate.deinit();
    var up = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.mlp.up_proj"), hidden, s);
    errdefer up.deinit();
    var down = try loadProj(arr_map, K.k(&kb, pfx, "layers.0.mlp.down_proj"), c.intermediate_size, s);
    errdefer down.deinit();

    return .{
        .s = s,
        .c = c,
        .embed = embed,
        .embed_signs_f32 = embed_signs_f32,
        .head_signs_f32 = head_signs_f32,
        .hadamard_block = @intCast(c.hadamard_block),
        .fc = fc,
        .pre_fc_norm_emb = pre_emb,
        .pre_fc_norm_hidden = pre_hid,
        .final_norm = final_n,
        .input_norm = in_n,
        .post_attn_norm = post_n,
        .q_norm = q_n,
        .k_norm = k_n,
        .q = q,
        .k = k,
        .v = v,
        .o = o,
        .gate = gate,
        .up = up,
        .down = down,
    };
}

fn rmsNorm(x: Array, w: Array, eps: f32, s: mlx.mlx_stream) !Array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, eps, s));
    return out;
}

fn linear(s: mlx.mlx_stream, x: Array, lin: *const QProj) !Array {
    var out = mlx.mlx_array_new();
    if (lin.s.ctx == null) {
        try mlx.check(mlx.mlx_matmul(&out, x, lin.w, s));
        return out;
    }
    if (try verifyQmm(s, x, lin.w, lin.s, lin.b, lin.bits, lin.group_size)) |y| {
        _ = mlx.mlx_array_free(out);
        return y;
    }
    try mlx.check(mlx.mlx_quantized_matmul(&out, x, lin.w, lin.s, lin.b, true, mlx.mlx_optional_int.some(@intCast(lin.group_size)), mlx.mlx_optional_int.some(@intCast(lin.bits)), "affine", s));
    return out;
}

pub fn fwht(x: Array, signs_f32: Array, block: c_int, inverse: bool, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(x);
    if (sh.len < 2 or block <= 0 or signs_f32.ctx == null) return cast(x, out_dt, s);
    var orig_shape: [8]c_int = undefined;
    const ndim = sh.len;
    if (ndim > orig_shape.len) return error.InvalidHadamardRank;
    var lead: c_int = 1;
    for (sh[0 .. ndim - 1], 0..) |dim, idx| {
        orig_shape[idx] = dim;
        lead *= dim;
    }
    const width: c_int = sh[ndim - 1];
    orig_shape[ndim - 1] = width;
    if (@rem(width, block) != 0) return error.InvalidHadamardWidth;
    if (lead == 0) return cast(x, out_dt, s);

    const n_blocks: c_int = lead * @divExact(width, block);
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));

    var pre = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pre);
    if (!inverse) {
        try mlx.check(mlx.mlx_multiply(&pre, xf, signs_f32, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&pre, xf));
    }

    var flat2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat2d);
    try mlx.check(mlx.mlx_reshape(&flat2d, pre, &[_]c_int{ n_blocks, block }, 2, s));

    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(block)));
    var rot2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rot2d);
    try mlx.check(mlx.mlx_hadamard_transform(&rot2d, flat2d, mlx.mlx_optional_float.some(inv_sqrt), s));

    var rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rot);
    try mlx.check(mlx.mlx_reshape(&rot, rot2d, &orig_shape, ndim, s));

    var post = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(post);
    if (inverse) {
        try mlx.check(mlx.mlx_multiply(&post, rot, signs_f32, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&post, rot));
    }

    return cast(post, out_dt, s);
}

fn embedRows(h: *const Head, ids: Array, n: c_int) !Array {
    const s = h.s;
    const e = h.embed;
    const shape = [_]c_int{ 1, n, @intCast(h.c.hidden_size) };
    var tw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tw);
    try mlx.check(mlx.mlx_take_axis(&tw, e.w, ids, 0, s));
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    if (e.s.ctx == null) {
        try mlx.check(mlx.mlx_astype(&rows, tw, .bfloat16, s));
    } else {
        var ts = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ts);
        try mlx.check(mlx.mlx_take_axis(&ts, e.s, ids, 0, s));
        var tb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tb);
        if (e.b.ctx != null) try mlx.check(mlx.mlx_take_axis(&tb, e.b, ids, 0, s));
        if (h.hadamard_block > 0 and h.embed_signs_f32.ctx != null) {
            var dq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dq);
            try mlx.check(mlx.mlx_dequantize(&dq, tw, ts, tb, mlx.mlx_optional_int.some(@intCast(e.group_size)), mlx.mlx_optional_int.some(@intCast(e.bits)), e.mode.cstr(), .{}, .{}, s));
            const unrot = try fwht(dq, h.embed_signs_f32, h.hadamard_block, true, .bfloat16, s);
            _ = mlx.mlx_array_free(rows);
            rows = unrot;
        } else {
            try mlx.check(mlx.mlx_dequantize(&rows, tw, ts, tb, mlx.mlx_optional_int.some(@intCast(e.group_size)), mlx.mlx_optional_int.some(@intCast(e.bits)), e.mode.cstr(), .{}, .{ .value = .bfloat16, .has_value = true }, s));
        }
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, rows, &shape, 3, s));
    return out;
}

fn cast(x: Array, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_array_dtype(x) == dt) {
        try mlx.check(mlx.mlx_array_set(&out, x));
    } else try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    return out;
}

fn fcConcat(h: *const Head, ids: Array, hidden: Array, n: c_int) !Array {
    const s = h.s;
    const eps = h.c.rms_norm_eps;
    const dt = mlx.mlx_array_dtype(h.pre_fc_norm_hidden);
    const raw = try embedRows(h, ids, n);
    defer _ = mlx.mlx_array_free(raw);
    const e = try cast(raw, dt, s);
    defer _ = mlx.mlx_array_free(e);
    const hid = try cast(hidden, dt, s);
    defer _ = mlx.mlx_array_free(hid);
    const en = try rmsNorm(e, h.pre_fc_norm_emb, eps, s);
    defer _ = mlx.mlx_array_free(en);
    const hn = try rmsNorm(hid, h.pre_fc_norm_hidden, eps, s);
    defer _ = mlx.mlx_array_free(hn);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    _ = mlx.mlx_vector_array_append_value(vec, en);
    _ = mlx.mlx_vector_array_append_value(vec, hn);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
    return linear(s, cat, &h.fc);
}

pub fn applyMrope(parent: *ops.Graph, x: Array, cos: Array, sin: Array, rd: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const sh = ops.shape(x);
    const half = @divExact(rd, 2);
    const rot = try g.slice(x, &.{ 0, 0, 0, 0 }, &.{ sh[0], sh[1], sh[2], rd });
    const r2 = try g.slice(rot, &.{ 0, 0, 0, half }, &.{ sh[0], sh[1], sh[2], rd });
    const r1 = try g.slice(rot, &.{ 0, 0, 0, 0 }, &.{ sh[0], sh[1], sh[2], half });
    const rh = try g.concat(&.{ try g.neg(r2), r1 }, -1);
    const out_rot = try g.add(try g.mul(rot, cos), try g.mul(rh, sin));
    if (sh[3] == rd) return parent.keep(try g.astype(out_rot, ops.dtype(x)));
    const pass = try g.slice(x, &.{ 0, 0, 0, rd }, &.{ sh[0], sh[1], sh[2], sh[3] });
    return parent.keep(try g.concat(&.{ out_rot, pass }, -1));
}

fn rope(x: Array, h: *const Head, off: c_int, mr: ?[2]Array, s: mlx.mlx_stream) !Array {
    const rd: c_int = @intCast(h.c.ropeDims());
    if (mr) |m| {
        var g = ops.Graph.init(gpa, s);
        defer g.deinit();
        return g.escape(try applyMrope(&g, x, m[0], m[1], rd));
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_rope(&out, x, rd, false, mlx.mlx_optional_float.some(h.c.rope_theta), 1.0, off, .{ .ctx = null }, s));
    return out;
}

fn transposed(x: Array, s: mlx.mlx_stream) !Array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, x, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    return out;
}

fn reshaped(x: Array, shape: []const c_int, s: mlx.mlx_stream) !Array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, x, shape.ptr, shape.len, s));
    return out;
}

fn sliceRows(x: Array, start: c_int, stop: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(x);
    var out = mlx.mlx_array_new();
    if (sh.len == 1) {
        try mlx.check(mlx.mlx_slice(&out, x, &[_]c_int{start}, 1, &[_]c_int{stop}, 1, &[_]c_int{1}, 1, s));
    } else {
        try mlx.check(mlx.mlx_slice(&out, x, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ sh[0], stop, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    }
    return out;
}

fn angleHalf(x: Array, i: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(x);
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_slice(&one, x, &[_]c_int{ i, 0, 0, 0, 0 }, 5, &[_]c_int{ i + 1, sh[1], sh[2], sh[3], sh[4] }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
    return reshaped(one, sh[1..], s);
}

const Kv = struct {
    ops: *const abi.CacheOps,
    cache: abi.Handle,
    s: mlx.mlx_stream,

    fn append(kv: Kv, k: Array, v: Array) !abi.KvView {
        var view: abi.KvView = .{};
        const vd = kv.ops.append(kv.cache, 0, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = kv.s.ctx }, &view);
        if (!vd.isOk()) return error.KvAppendFailed;
        return view;
    }
};

fn appendKvOnly(h: *const Head, kv: Kv, ids: Array, hidden: Array, off: c_int, mr: ?[2]Array) !void {
    const s = h.s;
    const c = h.c;
    const n: c_int = mlx.getShape(hidden)[1];
    const x = try fcConcat(h, ids, hidden, n);
    defer _ = mlx.mlx_array_free(x);
    const normed = try rmsNorm(x, h.input_norm, c.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(normed);
    const kp = try linear(s, normed, &h.k);
    defer _ = mlx.mlx_array_free(kp);
    const vp = try linear(s, normed, &h.v);
    defer _ = mlx.mlx_array_free(vp);
    const kv_shape = [_]c_int{ 1, n, @intCast(c.num_key_value_heads), @intCast(c.head_dim) };
    const kr = try reshaped(kp, &kv_shape, s);
    defer _ = mlx.mlx_array_free(kr);
    const vr = try reshaped(vp, &kv_shape, s);
    defer _ = mlx.mlx_array_free(vr);
    const kn = try rmsNorm(kr, h.k_norm, c.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(kn);
    const kt = try transposed(kn, s);
    defer _ = mlx.mlx_array_free(kt);
    const vt = try transposed(vr, s);
    defer _ = mlx.mlx_array_free(vt);
    const kro = try rope(kt, h, off, mr, s);
    defer _ = mlx.mlx_array_free(kro);
    var view = try kv.append(kro, vt);
    kv.ops.release(&view);
}

const Front = struct {
    x: Array,
    q: Array,
    k: Array,
    v: Array,
    gate: Array,

    fn deinit(f: *const Front) void {
        for ([_]Array{ f.x, f.q, f.k, f.v, f.gate }) |a| _ = mlx.mlx_array_free(a);
    }
};

fn front(h: *const Head, ids: Array, hidden: Array, n: c_int) !Front {
    const s = h.s;
    const c = h.c;
    const heads: c_int = @intCast(c.num_attention_heads);
    const kvh: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const eps = c.rms_norm_eps;
    const x = try fcConcat(h, ids, hidden, n);
    errdefer _ = mlx.mlx_array_free(x);
    const normed = try rmsNorm(x, h.input_norm, eps, s);
    defer _ = mlx.mlx_array_free(normed);
    const qp = try linear(s, normed, &h.q);
    defer _ = mlx.mlx_array_free(qp);
    const qg = try reshaped(qp, &.{ 1, n, heads, hd * 2 }, s);
    defer _ = mlx.mlx_array_free(qg);
    var split = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(split);
    try mlx.check(mlx.mlx_split(&split, qg, 2, -1, s));
    var queries = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(queries);
    var gate = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_vector_array_get(&queries, split, 0));
    try mlx.check(mlx.mlx_vector_array_get(&gate, split, 1));
    const kp = try linear(s, normed, &h.k);
    defer _ = mlx.mlx_array_free(kp);
    const vp = try linear(s, normed, &h.v);
    defer _ = mlx.mlx_array_free(vp);
    const kr = try reshaped(kp, &.{ 1, n, kvh, hd }, s);
    defer _ = mlx.mlx_array_free(kr);
    const vr = try reshaped(vp, &.{ 1, n, kvh, hd }, s);
    defer _ = mlx.mlx_array_free(vr);
    const qn = try rmsNorm(queries, h.q_norm, eps, s);
    defer _ = mlx.mlx_array_free(qn);
    const kn = try rmsNorm(kr, h.k_norm, eps, s);
    defer _ = mlx.mlx_array_free(kn);
    const qt = try transposed(qn, s);
    errdefer _ = mlx.mlx_array_free(qt);
    const kt = try transposed(kn, s);
    errdefer _ = mlx.mlx_array_free(kt);
    const vt = try transposed(vr, s);
    return .{ .x = x, .q = qt, .k = kt, .v = vt, .gate = gate };
}

fn denseMlp(h: *const Head, ff: Array) !Array {
    const s = h.s;
    const g = try linear(s, ff, &h.gate);
    defer _ = mlx.mlx_array_free(g);
    const u = try linear(s, ff, &h.up);
    defer _ = mlx.mlx_array_free(u);
    var gsig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gsig);
    try mlx.check(mlx.mlx_sigmoid(&gsig, g, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, g, gsig, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, u, s));
    return linear(s, act, &h.down);
}

fn back(h: *const Head, fr: *const Front, attn: Array, n: c_int) !Array {
    const s = h.s;
    const c = h.c;
    const heads: c_int = @intCast(c.num_attention_heads);
    const hd: c_int = @intCast(c.head_dim);
    const eps = c.rms_norm_eps;
    const at = try transposed(attn, s);
    defer _ = mlx.mlx_array_free(at);
    var gs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gs);
    try mlx.check(mlx.mlx_sigmoid(&gs, fr.gate, s));
    var g4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g4);
    try mlx.check(mlx.mlx_multiply(&g4, at, gs, s));
    const gated = try reshaped(g4, &.{ 1, n, heads * hd }, s);
    defer _ = mlx.mlx_array_free(gated);
    const o = try linear(s, gated, &h.o);
    defer _ = mlx.mlx_array_free(o);
    var h1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h1);
    try mlx.check(mlx.mlx_add(&h1, fr.x, o, s));
    const ff = try rmsNorm(h1, h.post_attn_norm, eps, s);
    defer _ = mlx.mlx_array_free(ff);
    const down = try denseMlp(h, ff);
    defer _ = mlx.mlx_array_free(down);
    var xo = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xo);
    try mlx.check(mlx.mlx_add(&xo, h1, down, s));
    return rmsNorm(xo, h.final_norm, eps, s);
}

fn forwardRows(h: *const Head, kv: Kv, ids: Array, hidden: Array, off: c_int, want_logits: bool, mr: ?[2]Array) !Array {
    const s = h.s;
    const c = h.c;
    const n: c_int = mlx.getShape(hidden)[1];
    const hs: c_int = @intCast(c.hidden_size);
    if (want_logits and n > 1) {
        const ids_head = try sliceRows(ids, 0, n - 1, s);
        defer _ = mlx.mlx_array_free(ids_head);
        const ids_last = try sliceRows(ids, n - 1, n, s);
        defer _ = mlx.mlx_array_free(ids_last);
        const hid_head = try sliceRows(hidden, 0, n - 1, s);
        defer _ = mlx.mlx_array_free(hid_head);
        const hid_last = try sliceRows(hidden, n - 1, n, s);
        defer _ = mlx.mlx_array_free(hid_last);
        try appendKvOnly(h, kv, ids_head, hid_head, off, null);
        return forwardRows(h, kv, ids_last, hid_last, off + n - 1, true, null);
    }
    const fr = try front(h, ids, hidden, n);
    defer fr.deinit();
    const qro = try rope(fr.q, h, off, mr, s);
    defer _ = mlx.mlx_array_free(qro);
    const kro = try rope(fr.k, h, off, mr, s);
    defer _ = mlx.mlx_array_free(kro);
    var view = try kv.append(kro, fr.v);
    defer kv.ops.release(&view);
    const vk: Array = .{ .ctx = view.k.ctx };
    const vv: Array = .{ .ctx = view.v.ctx };

    var attn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn);
    const fused = if (n > 1) try fusedSdpa256Prefill(s, qro, vk, vv, h.scale(), 0) else null;
    if (fused) |a| {
        _ = mlx.mlx_array_free(attn);
        attn = a;
    } else {
        const none = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(none);
        const mode: [*:0]const u8 = if (n > 1) "causal" else "";
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn, qro, vk, vv, h.scale(), mode, none, .{ .ctx = null }, n > 1 and sdpaForceFused(qro, vk), s));
    }
    const post = try back(h, &fr, attn, n);
    if (n == 1) return post;
    defer _ = mlx.mlx_array_free(post);
    var last = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(last);
    try mlx.check(mlx.mlx_slice(&last, post, &[_]c_int{ 0, n - 1, 0 }, 3, &[_]c_int{ 1, n, hs }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return last;
}

pub fn forward(h: *const Head, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const s = h.s;
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_reshape(&ids, .{ .ctx = f.ids.ctx }, &[_]c_int{@intCast(f.rows)}, 1, s));
    const hidden: Array = .{ .ctx = f.hidden_in.ctx };
    const off: c_int = @intCast(f.positions.slice()[0]);
    const kv: Kv = .{ .ops = f.cache_ops orelse return error.NoCacheOps, .cache = f.caches.slice()[0], .s = s };
    var mr: ?[2]Array = null;
    if (f.mrope.ctx != null) {
        if (f.logits == .last_row and f.rows > 1) return error.UnsupportedMropeSplit;
        const a0 = try angleHalf(.{ .ctx = f.mrope.ctx }, 0, s);
        errdefer _ = mlx.mlx_array_free(a0);
        const a1 = try angleHalf(.{ .ctx = f.mrope.ctx }, 1, s);
        mr = .{ a0, a1 };
    }
    defer if (mr) |m| for (m) |x| {
        _ = mlx.mlx_array_free(x);
    };
    if (f.logits == .none and !f.want_hidden) return appendKvOnly(h, kv, ids, hidden, off, mr);
    const post = try forwardRows(h, kv, ids, hidden, off, f.logits == .last_row, mr);
    out.hidden = .{ .ctx = post.ctx };
}

pub fn forwardLanes(h: *const Head, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const s = h.s;
    const handles = f.caches.slice();
    const positions = f.positions.slice();
    const n = handles.len;
    if (n == 0 or n > MAX_LANES or positions.len != n) return error.MtpLaneCount;
    const ops_ = f.cache_ops orelse return error.NoCacheOps;
    const nc: c_int = @intCast(n);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_reshape(&ids, .{ .ctx = f.ids.ctx }, &[_]c_int{nc}, 1, s));
    const fr = try front(h, ids, .{ .ctx = f.hidden_in.ctx }, nc);
    defer fr.deinit();

    var offsets: [MAX_LANES]i32 = undefined;
    for (positions, 0..) |p, k| offsets[k] = @intCast(p);
    const off_arr = mlx.mlx_array_new_data(&offsets, &[_]c_int{nc}, 1, .int32);
    defer _ = mlx.mlx_array_free(off_arr);
    var roped: [2]Array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (roped) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const rd: c_int = @intCast(h.c.ropeDims());
    for ([_]Array{ fr.q, fr.k }, &roped) |x, *o| {
        var by_lane = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(by_lane);
        try mlx.check(mlx.mlx_transpose_axes(&by_lane, x, &[_]c_int{ 2, 1, 0, 3 }, 4, s));
        var r = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(r);
        try mlx.check(mlx.mlx_fast_rope_dynamic(&r, by_lane, rd, false, mlx.mlx_optional_float.some(h.c.rope_theta), 1.0, off_arr, .{ .ctx = null }, s));
        _ = mlx.mlx_array_free(o.*);
        o.* = r;
    }

    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    var outs: [MAX_LANES]Array = undefined;
    var built: usize = 0;
    defer for (outs[0..built]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for (handles, 0..) |handle, k| {
        const q = try arr_util.axisView(s, roped[0], 0, k);
        defer _ = mlx.mlx_array_free(q);
        const key = try arr_util.axisView(s, roped[1], 0, k);
        defer _ = mlx.mlx_array_free(key);
        const val = try arr_util.axisView(s, fr.v, 2, k);
        defer _ = mlx.mlx_array_free(val);
        const kv: Kv = .{ .ops = ops_, .cache = handle, .s = s };
        var view = try kv.append(key, val);
        defer kv.ops.release(&view);
        outs[built] = mlx.mlx_array_new();
        built += 1;
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&outs[k], q, .{ .ctx = view.k.ctx }, .{ .ctx = view.v.ctx }, h.scale(), "", none, .{ .ctx = null }, false, s));
    }
    var attn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn);
    const vec = mlx.mlx_vector_array_new_data(&outs, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_concatenate_axis(&attn, vec, 2, s));
    const post = try back(h, &fr, attn, nc);
    out.hidden = .{ .ctx = post.ctx };
}
