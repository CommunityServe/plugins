//! Quicksilver-native drop-in replacement for `mlx_serve_raw.blocks`.
//!
//! Exported via `Blocks(mlx, raw_blocks, isZeroMlx)` so `sdk_mlx_wrap.zig` can publish
//! `pub const blocks = @import("native_blocks.zig").Blocks(mlx, raw.blocks, zeroMlxEnabled);`
//! with zero circular imports.
//!
//! - When `!isZeroMlx()`, every function delegates straight to `raw_blocks.*`, leaving legacy
//!   MLX paths 100% untouched until cutover.
//! - When `isZeroMlx()`, every `kit.blocks.*` call runs 100% natively on Quicksilver Metal 4
//!   through the wrapped `mlx` namespace with ZERO `libmlx` / `libmlxc` calls, preserving
//!   exact kernel sources, grids, threadgroups, template arguments, and 0-ULP bit-identity.

const std = @import("std");
const raw_kit = @import("mlx_serve_raw");
const kernelSource = raw_kit.mlx_kernels.source;
const log = raw_kit.log;

fn f32ToBf16Bits(x: f32) u16 {
    if (std.math.isNan(x)) return 0x7fc0;
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) >= 0x7f800000) return @intCast(u >> 16);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% 0x7fff +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact MLX Metal `Sigmoid<bfloat16_t>` rounding:
/// `T y = T(1) / (T(1) + T(exp(abs(x)))); return (x < T(0)) ? y : T(1) - y;`
/// Matches `gdn_prework.metal` (`TAB=0`), `ple.zig` (`q4_ple_mlx_sigmoid_bf`), and stock MLX's
/// `mlx_sigmoid` BF16 lookup table (eliminating the 1,097/65,536 1-ULP diffs from FP32 sigmoid,
/// e.g. `-2.125 -> 0.10645` vs `0.10693` and `-0.4921875 -> 0.38086` vs `0.37891`).
pub fn bf16SigmoidBits(bits: u16) u16 {
    const x = bf16BitsToF32(bits);
    if (std.math.isNan(x)) return 0x7fc0;
    const ax = @abs(x);
    const ex = bf16BitsToF32(f32ToBf16Bits(@exp(ax)));
    const den = bf16BitsToF32(f32ToBf16Bits(1.0 + ex));
    const y_b = f32ToBf16Bits(1.0 / den);
    if (x < 0.0) return y_b;
    return f32ToBf16Bits(1.0 - bf16BitsToF32(y_b));
}

/// Exact MLX Metal `Sigmoid<half>` rounding:
/// `half y = half(1) / (half(1) + half(exp(abs(x)))); return (x < half(0)) ? y : half(1) - y;`
pub fn f16SigmoidBits(bits: u16) u16 {
    const x_h: f16 = @bitCast(bits);
    if (std.math.isNan(x_h)) return 0x7e00;
    const x_f: f32 = @floatCast(x_h);
    const ex_h: f16 = @floatCast(@exp(@abs(x_f)));
    const den_h: f16 = @as(f16, 1.0) + ex_h;
    const y_h: f16 = @as(f16, 1.0) / den_h;
    const out_h: f16 = if (x_h < 0.0) y_h else (@as(f16, 1.0) - y_h);
    return @bitCast(out_h);
}

pub fn Blocks(
    comptime mlx: type,
    comptime raw_blocks: type,
    comptime isZeroMlx: fn () bool,
    comptime mlx_device_mod: type,
) type {
    return struct {
        const Self = @This();

        // Unused top-level namespaces re-exported verbatim from `raw_blocks`.
        pub const norms = raw_blocks.norms;
        pub const conv = raw_blocks.conv;
        pub const ssm = raw_blocks.ssm;
        pub const schedulers = raw_blocks.schedulers;
        pub const vae = raw_blocks.vae;
        pub const dit = raw_blocks.dit;
        pub const embedding = raw_blocks.embedding;
        pub const linear = raw_blocks.linear;
        pub const qmm = raw_blocks.qmm;
        pub const kda = raw_blocks.kda;

        const SharedShapeKey = raw_blocks.moe.router_kernel.ShapeKey;

        fn makeMetalKernel(
            name: [*:0]const u8,
            ins: []const [*:0]const u8,
            outs: []const [*:0]const u8,
            src: [*:0]const u8,
            header: [*:0]const u8,
            ensure_row_contiguous: bool,
        ) !mlx.mlx_fast_metal_kernel {
            const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
            defer _ = mlx.mlx_vector_string_free(in_vec);
            const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
            defer _ = mlx.mlx_vector_string_free(out_vec);
            const kern = mlx.mlx_fast_metal_kernel_new(
                name,
                in_vec,
                out_vec,
                src,
                header,
                ensure_row_contiguous,
                false,
            );
            if (kern.ctx == null) return error.MetalKernelCompileFailed;
            return kern;
        }

        // ── 1. attention ─────────────────────────────────────────────────────

        pub const attention = struct {
            pub const batched = raw_blocks.attention.batched;
            pub const dec_attn = raw_blocks.attention.dec_attn;
            pub const decode_attn_quant = raw_blocks.attention.decode_attn_quant;
            pub const kv_quant = raw_blocks.attention.kv_quant;
            pub const kv_quant_attn = raw_blocks.attention.kv_quant_attn;
            pub const kv_view = raw_blocks.attention.kv_view;
            pub const lane_attn = raw_blocks.attention.lane_attn;
            pub const masks = raw_blocks.attention.masks;
            pub const contract = raw_blocks.attention.contract;

            pub const row_attn = struct {
                const raw_ra = raw_blocks.attention.row_attn;

                const CK: c_int = 128;
                const SPLIT: c_int = 4;
                const BLK: c_int = 4;

                pub const MAX_ROWS = raw_ra.MAX_ROWS;
                pub const PARTIAL = raw_ra.PARTIAL;
                pub const MERGE = raw_ra.MERGE;
                pub const Tree = raw_ra.Tree;

                var row_attn_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var partial_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;

                fn getKernel(
                    slot: *?mlx.mlx_fast_metal_kernel,
                    name: [*:0]const u8,
                    ins: []const [*:0]const u8,
                    outs: []const [*:0]const u8,
                    src: [*:0]const u8,
                    row_contig: bool,
                ) !mlx.mlx_fast_metal_kernel {
                    _ = std.c.pthread_mutex_lock(&row_attn_mu);
                    defer _ = std.c.pthread_mutex_unlock(&row_attn_mu);
                    if (slot.*) |k| return k;
                    const k = try makeMetalKernel(name, ins, outs, src, "", row_contig);
                    slot.* = k;
                    return k;
                }

                pub fn fits(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array) bool {
                    if (!isZeroMlx()) return raw_ra.fits(q, k, v);
                    for ([_]mlx.mlx_array{ q, k, v }) |a| {
                        if (mlx.mlx_array_dtype(a) != .bfloat16) return false;
                    }
                    const qs = mlx.getShape(q);
                    const ks = mlx.getShape(k);
                    if (qs.len != 4 or ks.len != 4 or qs[0] != 1 or ks[0] != 1) return false;
                    if (qs[3] <= 0 or ks[1] <= 0) return false;
                    if (@rem(qs[3], 32) != 0 or ks[3] != qs[3] or @rem(qs[1], ks[1]) != 0) return false;
                    const g = @divExact(qs[1], ks[1]);
                    return g * SPLIT * 32 <= 1024 and qs[2] >= 1 and qs[2] <= MAX_ROWS and ks[2] >= qs[2];
                }

                pub fn sdpa(
                    out: *mlx.mlx_array,
                    q: mlx.mlx_array,
                    k: mlx.mlx_array,
                    v: mlx.mlx_array,
                    scale: f32,
                    tree: ?Tree,
                    s: mlx.mlx_stream,
                ) !bool {
                    if (!isZeroMlx()) return raw_ra.sdpa(out, q, k, v, scale, tree, s);
                    if (!mlx.streamIsGpu(s) or !fits(q, k, v)) return false;

                    const qs = mlx.getShape(q);
                    const ks = mlx.getShape(k);
                    const h = qs[1];
                    const w = qs[2];
                    const d = qs[3];
                    const hkv = ks[1];
                    const g = @divExact(h, hkv);
                    const p = ks[2] - w;
                    const nch = @divTrunc(ks[2] + CK - 1, CK);

                    const pk = try getKernel(
                        &partial_kernel,
                        "msv_row_attn_partial",
                        &.{ "Q", "K", "V", "depth", "path", "scale", "dims" },
                        &.{ "PM", "PL", "PO" },
                        PARTIAL,
                        false,
                    );
                    const mk = try getKernel(
                        &merge_kernel,
                        "msv_row_attn_merge",
                        &.{ "PM", "PL", "PO", "dims" },
                        &.{"OUT"},
                        MERGE,
                        true,
                    );

                    var chain: [MAX_ROWS * MAX_ROWS]i32 = undefined;
                    var chain_depth: [MAX_ROWS]i32 = undefined;
                    const t = tree orelse blk: {
                        const wu: usize = @intCast(w);
                        for (0..wu) |r| {
                            chain_depth[r] = @intCast(r);
                            for (0..wu) |i| chain[r * wu + i] = @intCast(i);
                        }
                        break :blk Tree{
                            .depth = mlx.mlx_array_new_data(&chain_depth, &[_]c_int{w}, 1, .int32),
                            .path = mlx.mlx_array_new_data(&chain, &[_]c_int{ w, w }, 2, .int32),
                            .max_depth = w - 1,
                        };
                    };
                    defer if (tree == null) {
                        _ = mlx.mlx_array_free(t.depth);
                        _ = mlx.mlx_array_free(t.path);
                    };

                    const dims_v = [_]i32{ p, w, nch, t.max_depth + 1 };
                    const dims = mlx.mlx_array_new_data(&dims_v, &[_]c_int{4}, 1, .int32);
                    defer _ = mlx.mlx_array_free(dims);
                    const scale_arr = mlx.mlx_array_new_data(&scale, &[_]c_int{1}, 1, .float32);
                    defer _ = mlx.mlx_array_free(scale_arr);

                    var qc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(qc);
                    try mlx.check(mlx.mlx_contiguous(&qc, q, false, s));

                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    const slots = h * w * nch;
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{slots}, 1, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{slots}, 1, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ slots, d }, 2, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * g * SPLIT, nch, hkv * w));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * g * SPLIT, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", g));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CK", CK));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLIT", SPLIT));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BLK", BLK));

                    const ins = [_]mlx.mlx_array{ qc, k, v, t.depth, t.path, scale_arr, dims };
                    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
                    defer _ = mlx.mlx_vector_array_free(in_vec);
                    var parts = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(parts);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, pk, in_vec, cfg, s));

                    const mcfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(mcfg);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mcfg, &[_]c_int{ 1, h, w, d }, 4, .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mcfg, 32, h, w));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mcfg, 32, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mcfg, "D", d));

                    var pm = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pm);
                    var pl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pl);
                    var po = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(po);
                    try mlx.check(mlx.mlx_vector_array_get(&pm, parts, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&pl, parts, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&po, parts, 2));

                    const mins = [_]mlx.mlx_array{ pm, pl, po, dims };
                    const mvec = mlx.mlx_vector_array_new_data(&mins, mins.len);
                    defer _ = mlx.mlx_vector_array_free(mvec);
                    var res = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(res);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&res, mk, mvec, mcfg, s));
                    try mlx.check(mlx.mlx_vector_array_get(out, res, 0));
                    return true;
                }
            };

            pub const gates = struct {
                const raw_gates = raw_blocks.attention.gates;

                pub const SIGMOID_GATE_MUL_SOURCE = raw_gates.SIGMOID_GATE_MUL_SOURCE;
                pub const STRIDED_SIGMOID_GATE_MUL_SOURCE = raw_gates.STRIDED_SIGMOID_GATE_MUL_SOURCE;

                const SigGateCfgKey = struct { shape: SharedShapeKey, group: c_int, dtype: mlx.mlx_dtype };

                var sig_gate_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var sig_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var sig_gate_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var sig_gate_cfg_key: SigGateCfgKey = std.mem.zeroes(SigGateCfgKey);
                var sig_gate_engaged: bool = false;

                var strided_sig_gate_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var strided_sig_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var strided_sig_gate_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var strided_sig_gate_key: SigGateCfgKey = std.mem.zeroes(SigGateCfgKey);

                pub fn stridedSigmoidGateMul(s: mlx.mlx_stream, x: mlx.mlx_array, g: mlx.mlx_array) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_gates.stridedSigmoidGateMul(s, x, g);
                    if (!mlx.streamIsGpu(s)) return null;
                    const dt = mlx.mlx_array_dtype(x);
                    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(g) != dt) return null;
                    const xsh = mlx.getShape(x);
                    if (xsh.len != 4 or !std.mem.eql(c_int, xsh, mlx.getShape(g))) return null;
                    const n: i64 = @as(i64, xsh[0]) * xsh[1] * xsh[2] * xsh[3];
                    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
                    const ni: c_int = @intCast(n);
                    const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), @divTrunc(ni + 31, 32) * 32));
                    const key = SigGateCfgKey{ .shape = SharedShapeKey.from(xsh), .group = 1, .dtype = dt };
                    // Acquire sigmoid table BEFORE locking strided_sig_gate_mu to avoid nested locks.
                    const sigtab = try Self.mlp.fused_activations.sigmoidTableFor(s, dt);
                    const ni_arr = mlx.mlx_array_new_int(ni);
                    defer _ = mlx.mlx_array_free(ni_arr);

                    _ = std.c.pthread_mutex_lock(&strided_sig_gate_mu);
                    defer _ = std.c.pthread_mutex_unlock(&strided_sig_gate_mu);
                    if (strided_sig_gate_cfg == null or !std.meta.eql(strided_sig_gate_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, xsh.ptr, xsh.len, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @divTrunc(ni + tg - 1, tg) * tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        if (strided_sig_gate_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        strided_sig_gate_cfg = config;
                        strided_sig_gate_key = key;
                    }
                    if (strided_sig_gate_kernel == null) {
                        strided_sig_gate_kernel = try makeMetalKernel(
                            "mlxserve_strided_sigmoid_gate_mul",
                            &.{ "x", "gate", "sigtab", "N_size" },
                            &.{"y"},
                            STRIDED_SIGMOID_GATE_MUL_SOURCE,
                            "",
                            false,
                        );
                    }
                    const inputs_arr = [_]mlx.mlx_array{ x, g, sigtab, ni_arr };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, strided_sig_gate_kernel.?, inputs_vec, strided_sig_gate_cfg.?, s));
                    var y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_vector_array_get(&y, outputs_vec, 0));
                    return y;
                }

                pub fn fusedSigmoidGateMul(s: mlx.mlx_stream, x: mlx.mlx_array, g: mlx.mlx_array, heads: c_int) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_gates.fusedSigmoidGateMul(s, x, g, heads);
                    if (!Self.mlp.fused_activations.swigluFusedEnabled() or !mlx.streamIsGpu(s)) return null;
                    const dt = mlx.mlx_array_dtype(x);
                    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(g) != dt) return null;
                    const xsh = mlx.getShape(x);
                    const gsh = mlx.getShape(g);
                    if (xsh.len == 0 or xsh.len != gsh.len or xsh.len > 5) return null;
                    var n: i64 = 1;
                    for (xsh, gsh, 0..) |a, b, i| {
                        n *= a;
                        if (i + 1 < xsh.len and a != b) return null;
                    }
                    const last_x = xsh[xsh.len - 1];
                    const last_g = gsh[gsh.len - 1];
                    const group: c_int = if (heads > 0) @divTrunc(last_x, heads) else 1;
                    if (group < 1 or last_g * group != last_x) return null;
                    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
                    const ni: c_int = @intCast(n);
                    const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), @divTrunc(ni + 31, 32) * 32));
                    const key = SigGateCfgKey{ .shape = SharedShapeKey.from(xsh), .group = group, .dtype = dt };
                    // Acquire sigmoid table BEFORE locking sig_gate_mu to avoid nested locks.
                    const sigtab = try Self.mlp.fused_activations.sigmoidTableFor(s, dt);
                    const ni_arr = mlx.mlx_array_new_int(ni);
                    defer _ = mlx.mlx_array_free(ni_arr);

                    _ = std.c.pthread_mutex_lock(&sig_gate_mu);
                    defer _ = std.c.pthread_mutex_unlock(&sig_gate_mu);
                    if (sig_gate_cfg == null or !std.meta.eql(sig_gate_cfg_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, xsh.ptr, xsh.len, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @divTrunc(ni + tg - 1, tg) * tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GROUP", group));
                        if (sig_gate_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        sig_gate_cfg = config;
                        sig_gate_cfg_key = key;
                    }
                    if (sig_gate_kernel == null) {
                        sig_gate_kernel = try makeMetalKernel(
                            "mlxserve_sigmoid_gate_mul",
                            &.{ "x", "gate", "sigtab", "N_size" },
                            &.{"y"},
                            SIGMOID_GATE_MUL_SOURCE,
                            "",
                            true,
                        );
                    }
                    const inputs_arr = [_]mlx.mlx_array{ x, g, sigtab, ni_arr };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, sig_gate_kernel.?, inputs_vec, sig_gate_cfg.?, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
                    var y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_vector_array_get(&y, outputs_vec, 0));
                    if (!sig_gate_engaged) {
                        sig_gate_engaged = true;
                        log.info("[attn] native fused sigmoid gate engaged: n={d} group={d}\n", .{ ni, group });
                    }
                    return y;
                }
            };

            pub const attn256 = struct {
                const raw_a256 = raw_blocks.attention.attn256;

                pub const FUSED256_MIN_Q_LEN = raw_a256.FUSED256_MIN_Q_LEN;
                pub const ATTN256_KERNEL_HEADER = raw_a256.ATTN256_KERNEL_HEADER;
                pub const ATTN256_KERNEL_SOURCE = raw_a256.ATTN256_KERNEL_SOURCE;
                pub const fused256Enabled = raw_a256.fused256Enabled;
                pub const prefillHeadDimFused = raw_a256.prefillHeadDimFused;

                pub fn fusedSdpa256Prefill(
                    s: mlx.mlx_stream,
                    q: mlx.mlx_array,
                    k: mlx.mlx_array,
                    v: mlx.mlx_array,
                    scale: f32,
                    window: c_int,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_a256.fusedSdpa256Prefill(s, q, k, v, scale, window);
                    // Zero-MLX prefill uses TurboNAX K27 or `qs_flash_sdpa_prefill_bf16` via SDPA.
                    return null;
                }
            };

            pub const sdpa = struct {
                const raw_sdpa = raw_blocks.attention.sdpa;

                pub const sdpaForceFusedFor = raw_sdpa.sdpaForceFusedFor;

                pub fn naxSdpaPreferred() bool {
                    if (!isZeroMlx()) return raw_sdpa.naxSdpaPreferred();
                    return mlx_device_mod.computeNaxAvailable();
                }

                pub fn sdpaForceFused(q: mlx.mlx_array, k: mlx.mlx_array) bool {
                    if (!isZeroMlx()) return raw_sdpa.sdpaForceFused(q, k);
                    if (!naxSdpaPreferred()) return false;
                    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4) return false;
                    const qs = mlx.getShape(q);
                    const ks = mlx.getShape(k);
                    return sdpaForceFusedFor(true, qs[2], ks[2], qs[3]);
                }

                fn causalSplitGroupRows(q_len: c_int, gqa: c_int, head_dim: c_int) ?c_int {
                    const vector_hd = head_dim == 64 or head_dim == 96 or head_dim == 128 or head_dim == 256;
                    if (!vector_hd or gqa < 1) return null;
                    if (q_len < 2 or q_len >= attn256.FUSED256_MIN_Q_LEN) return null;
                    const fits_vector = q_len <= 8 and q_len * gqa <= 32;
                    if (fits_vector) return null;
                    if (head_dim != 256) return null;
                    return @min(8, @max(1, @divTrunc(32, gqa)));
                }

                pub fn splitCausalSdpa(
                    s: mlx.mlx_stream,
                    q: mlx.mlx_array,
                    k: mlx.mlx_array,
                    v: mlx.mlx_array,
                    scale: f32,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_sdpa.splitCausalSdpa(s, q, k, v, scale);
                    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
                    const qs = mlx.getShape(q);
                    const ks = mlx.getShape(k);
                    const vs = mlx.getShape(v);
                    const hd = qs[3];
                    if (ks[3] != hd or vs[3] != hd) return null;
                    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
                    if (ks[2] < qs[2] or ks[2] != vs[2] or ks[1] != vs[1] or ks[1] < 1) return null;
                    if (@rem(qs[1], ks[1]) != 0) return null;
                    const qL = qs[2];
                    const kL = ks[2];
                    const gqa = @divTrunc(qs[1], ks[1]);
                    const group = causalSplitGroupRows(qL, gqa, hd) orelse return null;
                    if (sdpaForceFusedFor(naxSdpaPreferred(), qL, kL, hd)) return null;

                    const strides = [_]c_int{ 1, 1, 1, 1 };
                    const none_mask = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(none_mask);
                    var parts = std.ArrayList(mlx.mlx_array).empty;
                    defer {
                        for (parts.items) |a| _ = mlx.mlx_array_free(a);
                        parts.deinit(std.heap.c_allocator);
                    }
                    var r0: c_int = 0;
                    while (r0 < qL) : (r0 += group) {
                        const r1: c_int = @min(r0 + group, qL);
                        const k_end: c_int = kL - (qL - r1);
                        var q_g = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(q_g);
                        var k_g = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(k_g);
                        var v_g = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(v_g);
                        try mlx.check(mlx.mlx_slice(&q_g, q, &[_]c_int{ 0, 0, r0, 0 }, 4, &[_]c_int{ 1, qs[1], r1, hd }, 4, &strides, 4, s));
                        try mlx.check(mlx.mlx_slice(&k_g, k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, ks[1], k_end, hd }, 4, &strides, 4, s));
                        try mlx.check(mlx.mlx_slice(&v_g, v, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, vs[1], k_end, hd }, 4, &strides, 4, s));
                        var o_g = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(o_g);
                        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_g, q_g, k_g, v_g, scale, "causal", none_mask, .{ .ctx = null }, false, s));
                        try parts.append(std.heap.c_allocator, o_g);
                    }
                    const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
                    return out;
                }
            };

            pub const nax_attention = struct {
                const raw_nax = raw_blocks.attention.nax_attention;

                pub inline fn naxCli() @TypeOf(raw_nax.naxCli()) {
                    return raw_nax.naxCli();
                }

                pub fn attention256Int8(
                    s: mlx.mlx_stream,
                    q: mlx.mlx_array,
                    k: mlx.mlx_array,
                    v: mlx.mlx_array,
                    scale: f32,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_nax.attention256Int8(s, q, k, v, scale);
                    return null;
                }

                pub fn attention256Int8Impl(
                    s: mlx.mlx_stream,
                    q: mlx.mlx_array,
                    k: mlx.mlx_array,
                    v: mlx.mlx_array,
                    scale: f32,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_nax.attention256Int8Impl(s, q, k, v, scale);
                    return null;
                }
            };
        };

        // ── 2. rope ──────────────────────────────────────────────────────────

        pub const rope = struct {
            pub const mrope = raw_blocks.rope.mrope;
            pub const rope = raw_blocks.rope.rope;
            pub const scaled = raw_blocks.rope.scaled;
            pub const yarn = raw_blocks.rope.yarn;

            pub const qk_norm_rope = struct {
                const raw_qk = raw_blocks.rope.qk_norm_rope;

                pub const QkAngleSlot = raw_qk.QkAngleSlot;
                pub const QK_NORM_ROPE_SOURCE = raw_qk.QK_NORM_ROPE_SOURCE;
                pub const QK_NORM_ROPE_256_SOURCE = raw_qk.QK_NORM_ROPE_256_SOURCE;
                pub const qkNormRopeFusedEnabled = raw_qk.qkNormRopeFusedEnabled;
                pub const qkNormRopeFusedWanted = raw_qk.qkNormRopeFusedWanted;

                const QkFusedCfgKey = struct { hq: c_int, hk: c_int, rd: c_int, scaled: bool, dtype: mlx.mlx_dtype };
                const Qk256CfgKey = struct { hq: c_int, hk: c_int, hv: c_int, seq: c_int, rd: c_int, normed: bool, dtype: mlx.mlx_dtype };

                var qk_fused_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var qk_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var qk_fused_engaged: bool = false;
                var qk_fused_cfgs: [2]struct {
                    cfg: ?mlx.mlx_fast_metal_kernel_config = null,
                    key: QkFusedCfgKey = std.mem.zeroes(QkFusedCfgKey),
                } = .{ .{}, .{} };
                var qk_fused_next: usize = 0;

                var qk256_fused_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var qk256_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var qk256_fused_engaged: bool = false;
                var qk256_fused_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var qk256_fused_cfg_key: Qk256CfgKey = std.mem.zeroes(Qk256CfgKey);

                pub fn ropeAngleRow(
                    s: mlx.mlx_stream,
                    rd: c_int,
                    base: mlx.mlx_optional_float,
                    freqs: mlx.mlx_array,
                    offset: c_int,
                    allocator: std.mem.Allocator,
                ) !mlx.mlx_array {
                    return ropeAngleRows(s, rd, base, freqs, offset, 1, allocator, 1.0, 1.0);
                }

                pub fn ropeAngleRows(
                    s: mlx.mlx_stream,
                    rd: c_int,
                    base: mlx.mlx_optional_float,
                    freqs: mlx.mlx_array,
                    offset: c_int,
                    rows: c_int,
                    allocator: std.mem.Allocator,
                    mscale: f32,
                    scale: f32,
                ) !mlx.mlx_array {
                    if (!isZeroMlx()) return raw_qk.ropeAngleRows(s, rd, base, freqs, offset, rows, allocator, mscale, scale);

                    const n: usize = @intCast(rd);
                    const nrows: usize = @intCast(rows);
                    const buf = try allocator.alloc(f32, n * nrows);
                    defer allocator.free(buf);
                    for (buf, 0..) |*v, i| v.* = if ((i % n) < n / 2) 1.0 else 0.0;
                    const shape = [_]c_int{ 1, 1, rows, rd };
                    const probe = mlx.mlx_array_new_data(buf.ptr, &shape, 4, .float32);
                    defer _ = mlx.mlx_array_free(probe);
                    var rotated = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(rotated);
                    try mlx.check(mlx.mlx_fast_rope(&rotated, probe, rd, false, base, scale, offset, freqs, s));
                    const flat_shape = [_]c_int{rows * rd};
                    if (mscale == 1.0) {
                        var flat = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(flat);
                        try mlx.check(mlx.mlx_reshape(&flat, rotated, &flat_shape, 1, s));
                        return flat;
                    }
                    var scaled_arr = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(scaled_arr);
                    const ms = mlx.mlx_array_new_float(mscale);
                    defer _ = mlx.mlx_array_free(ms);
                    try mlx.check(mlx.mlx_multiply(&scaled_arr, rotated, ms, s));
                    var flat = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(flat);
                    try mlx.check(mlx.mlx_reshape(&flat, scaled_arr, &flat_shape, 1, s));
                    return flat;
                }

                pub fn fusedQkNormRope(
                    s: mlx.mlx_stream,
                    q_flat: mlx.mlx_array,
                    k_flat: mlx.mlx_array,
                    q_norm_w: mlx.mlx_array,
                    k_norm_w: mlx.mlx_array,
                    angles: mlx.mlx_array,
                    ms: ?mlx.mlx_array,
                    eps_arr: mlx.mlx_array,
                    hq: c_int,
                    hk: c_int,
                    rd: c_int,
                ) !?[2]mlx.mlx_array {
                    if (!isZeroMlx()) return raw_qk.fusedQkNormRope(s, q_flat, k_flat, q_norm_w, k_norm_w, angles, ms, eps_arr, hq, hk, rd);
                    if (!qkNormRopeFusedEnabled() or !mlx.streamIsGpu(s)) return null;
                    const dt = mlx.mlx_array_dtype(q_flat);
                    if (dt != .bfloat16 or mlx.mlx_array_dtype(k_flat) != .bfloat16) return null;
                    if (rd != 0 and rd != 32 and rd != 64 and rd != 128) return null;
                    if (q_norm_w.ctx == null or k_norm_w.ctx == null) return null;

                    const key = QkFusedCfgKey{ .hq = hq, .hk = hk, .rd = rd, .scaled = ms != null, .dtype = dt };
                    _ = std.c.pthread_mutex_lock(&qk_fused_mu);
                    defer _ = std.c.pthread_mutex_unlock(&qk_fused_mu);
                    const slot = for (&qk_fused_cfgs) |*c| {
                        if (c.cfg != null and std.meta.eql(c.key, key)) break c;
                    } else blk: {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        const oq_shape = [_]c_int{ 1, hq, 1, 128 };
                        const ok_shape = [_]c_int{ 1, hk, 1, 128 };
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &oq_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ok_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, (hq + hk) * 32, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HQ", hq));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RD", rd));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "SCALED", if (ms != null) 1 else 0));
                        const c = &qk_fused_cfgs[qk_fused_next];
                        qk_fused_next ^= 1;
                        if (c.cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        c.* = .{ .cfg = config, .key = key };
                        break :blk c;
                    };

                    if (qk_fused_kernel == null) {
                        qk_fused_kernel = try makeMetalKernel(
                            "mlxserve_qk_norm_rope",
                            &.{ "q", "k", "qw", "kw", "angles", "ms", "eps" },
                            &.{ "oq", "ok" },
                            QK_NORM_ROPE_SOURCE,
                            "",
                            true,
                        );
                    }
                    const inputs_arr = [_]mlx.mlx_array{ q_flat, k_flat, q_norm_w, k_norm_w, angles, ms orelse q_norm_w, eps_arr };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, qk_fused_kernel.?, inputs_vec, slot.cfg.?, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
                    var oq = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(oq);
                    try mlx.check(mlx.mlx_vector_array_get(&oq, outputs_vec, 0));
                    var ok = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(ok);
                    try mlx.check(mlx.mlx_vector_array_get(&ok, outputs_vec, 1));
                    if (!qk_fused_engaged) {
                        qk_fused_engaged = true;
                        log.info("[attn] native fused QK-norm+RoPE engaged: hq={d} hk={d} rd={d} scaled={}\n", .{ hq, hk, rd, ms != null });
                    }
                    return .{ oq, ok };
                }

                pub fn fusedQkNormRope256(
                    s: mlx.mlx_stream,
                    q_in: mlx.mlx_array,
                    k_in: mlx.mlx_array,
                    v_in: mlx.mlx_array,
                    q_norm_w: mlx.mlx_array,
                    k_norm_w: mlx.mlx_array,
                    v_norm_w: mlx.mlx_array,
                    angles: mlx.mlx_array,
                    eps_arr: mlx.mlx_array,
                    hq: c_int,
                    hk: c_int,
                    seq: c_int,
                    rd: c_int,
                ) !?[3]mlx.mlx_array {
                    if (!isZeroMlx()) return raw_qk.fusedQkNormRope256(s, q_in, k_in, v_in, q_norm_w, k_norm_w, v_norm_w, angles, eps_arr, hq, hk, seq, rd);
                    if (!qkNormRopeFusedEnabled() or !mlx.streamIsGpu(s)) return null;
                    if (seq < 1 or seq > 32) return null;
                    const dt = mlx.mlx_array_dtype(q_in);
                    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(k_in) != dt) return null;
                    const normed = q_norm_w.ctx != null;
                    if (normed != (k_norm_w.ctx != null)) return null;
                    if (normed and (mlx.mlx_array_dtype(q_norm_w) != dt or mlx.mlx_array_dtype(k_norm_w) != dt)) return null;
                    if (rd != 32 and rd != 64 and rd != 128 and rd != 256) return null;
                    const with_v = v_in.ctx != null;
                    if (with_v and !normed) return null;
                    var hv: c_int = 0;
                    if (with_v) {
                        if (v_norm_w.ctx == null or mlx.mlx_array_dtype(v_in) != dt or mlx.mlx_array_dtype(v_norm_w) != dt) return null;
                        const vsh = mlx.getShape(v_in);
                        if (vsh.len != 4 or vsh[0] != 1 or vsh[1] != seq or vsh[3] != 256) return null;
                        hv = vsh[2];
                    }

                    const key = Qk256CfgKey{ .hq = hq, .hk = hk, .hv = hv, .seq = seq, .rd = rd, .normed = normed, .dtype = dt };
                    _ = std.c.pthread_mutex_lock(&qk256_fused_mu);
                    defer _ = std.c.pthread_mutex_unlock(&qk256_fused_mu);
                    if (qk256_fused_cfg == null or !std.meta.eql(qk256_fused_cfg_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        const oq_shape = [_]c_int{ 1, hq, seq, 256 };
                        const ok_shape = [_]c_int{ 1, hk, seq, 256 };
                        const ov_shape = [_]c_int{ 1, @max(hv, 1), if (with_v) seq else 1, 256 };
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &oq_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ok_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ov_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, (hq + hk + hv) * seq * 64, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 64, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HQ", hq));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HK", hk));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HV", hv));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "S", seq));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RD", rd));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(config, "NORM", normed));
                        if (qk256_fused_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        qk256_fused_cfg = config;
                        qk256_fused_cfg_key = key;
                    }

                    if (qk256_fused_kernel == null) {
                        qk256_fused_kernel = try makeMetalKernel(
                            "mlxserve_qk_norm_rope_256",
                            &.{ "q", "k", "v", "qw", "kw", "vw", "angles", "eps" },
                            &.{ "oq", "ok", "ov" },
                            QK_NORM_ROPE_256_SOURCE,
                            "",
                            true,
                        );
                    }
                    const inputs_arr = [_]mlx.mlx_array{
                        q_in,
                        k_in,
                        if (with_v) v_in else k_in,
                        if (normed) q_norm_w else q_in,
                        if (normed) k_norm_w else k_in,
                        if (with_v) v_norm_w else k_in,
                        angles,
                        eps_arr,
                    };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, qk256_fused_kernel.?, inputs_vec, qk256_fused_cfg.?, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != 3) return error.MetalKernelBadOutputCount;

                    var outs: [3]mlx.mlx_array = @splat(.{ .ctx = null });
                    errdefer for (outs) |a| {
                        if (a.ctx != null) _ = mlx.mlx_array_free(a);
                    };
                    for (&outs, 0..) |*o, i| {
                        o.* = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_vector_array_get(o, outputs_vec, i));
                    }
                    if (!with_v) {
                        _ = mlx.mlx_array_free(outs[2]);
                        outs[2] = .{ .ctx = null };
                    }
                    if (!qk256_fused_engaged) {
                        qk256_fused_engaged = true;
                        log.info("[attn] native fused QK-norm+RoPE (hd-256) engaged: hq={d} hk={d} hv={d} S={d} rd={d}\n", .{ hq, hk, hv, seq, rd });
                    }
                    return outs;
                }
            };
        };

        // ── 3. gdn ───────────────────────────────────────────────────────────

        pub const gdn = struct {
            pub const gate = raw_blocks.gdn.gate;
            pub const gated_delta_net = raw_blocks.gdn.gated_delta_net;

            pub const decode = struct {
                const raw_dec = raw_blocks.gdn.decode;

                pub const HEADER = raw_dec.HEADER;
                pub const K1_SOURCE = raw_dec.K1_SOURCE;
                pub const K2_SOURCE = raw_dec.K2_SOURCE;
                pub const K1S_SOURCE = raw_dec.K1S_SOURCE;
                pub const K1S_FOLD_SOURCE = raw_dec.K1S_FOLD_SOURCE;
                pub const K1P_SOURCE = raw_dec.K1P_SOURCE;
                pub const K1TR_SOURCE = raw_dec.K1TR_SOURCE;
                pub const K1R_SOURCE = raw_dec.K1R_SOURCE;
                pub const MAX_SEQ = raw_dec.MAX_SEQ;
                pub const FOLD_MAX_SEQ = raw_dec.FOLD_MAX_SEQ;

                pub const Geometry = raw_dec.Geometry;
                pub const Inputs = raw_dec.Inputs;
                pub const Outputs = raw_dec.Outputs;
                pub const Recur = raw_dec.Recur;
                pub const Prework = raw_dec.Prework;
                pub const RecurSeq = raw_dec.RecurSeq;
                pub const Joined = raw_dec.Joined;
                pub const RecurTree = raw_dec.RecurTree;
                pub const Commit = raw_dec.Commit;
                pub const RecurSeqFold = raw_dec.RecurSeqFold;

                pub const gateDtype = raw_dec.gateDtype;
                pub const treeTable = raw_dec.treeTable;

                const SPLIT: c_int = 4;
                const NT: c_int = 256;
                const FOLD_NT: c_int = 1024;

                fn seqNt() c_int {
                    return if (mlx_device_mod.naxAvailable()) 1024 else NT;
                }

                fn foldNt() c_int {
                    return raw_dec.fold_nt_override orelse FOLD_NT;
                }

                const CfgKey = struct { g: Geometry, dt: mlx.mlx_dtype, st: mlx.mlx_dtype };
                const TreeKey = struct { k: CfgKey, cols: [4]c_int };
                const FoldKey = struct { k: CfgKey, swish: bool, nt: c_int };

                var k1_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var k1_cache: ?mlx.mlx_fast_metal_kernel = null;
                var cfg_key: ?CfgKey = null;
                var cfg1: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };

                var k1s_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var k1s_cache: ?mlx.mlx_fast_metal_kernel = null;
                var seq_cfgs: [MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(null);
                var seq_cfg_key: ?CfgKey = null;

                var k1tr_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var k1p_cache: ?mlx.mlx_fast_metal_kernel = null;
                var k1tr_cache: ?mlx.mlx_fast_metal_kernel = null;
                var tree_cfgs: [MAX_SEQ + 1]?[2]mlx.mlx_fast_metal_kernel_config = @splat(null);
                var tree_cfg_key: ?TreeKey = null;

                var k1r_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var k1r_cache: ?mlx.mlx_fast_metal_kernel = null;
                var replay_cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };
                var replay_key: ?CfgKey = null;

                var k1f_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var k1f_cache: ?mlx.mlx_fast_metal_kernel = null;
                var fold_cfgs: [FOLD_MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(null);
                var fold_ok: [FOLD_MAX_SEQ + 1]?bool = @splat(null);
                var fold_cfg_key: ?FoldKey = null;

                pub fn foldDeclined(t_len: c_int) bool {
                    if (!isZeroMlx()) return raw_dec.foldDeclined(t_len);
                    if (t_len < 0 or t_len > FOLD_MAX_SEQ) return false;
                    _ = std.c.pthread_mutex_lock(&k1f_mu);
                    defer _ = std.c.pthread_mutex_unlock(&k1f_mu);
                    return fold_ok[@intCast(t_len)] == false;
                }

                fn rowsAre(a: mlx.mlx_array, t_len: c_int, width: c_int) bool {
                    const sh = mlx.getShape(a);
                    return sh.len == 3 and sh[0] == 1 and sh[1] == t_len and sh[2] == width;
                }

                fn sizeIs(a: mlx.mlx_array, n: c_int) bool {
                    return n >= 0 and mlx.mlx_array_size(a) == @as(usize, @intCast(n));
                }

                fn inputsFit(g: Geometry, t_len: c_int, in: Inputs, with_gate: bool) bool {
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    const base = rowsAre(in.qkv, t_len, c) and rowsAre(in.a, t_len, g.hv) and rowsAre(in.b, t_len, g.hv) and
                        sizeIs(in.conv_state, 3 * c) and sizeIs(in.ssm_state, g.hv * g.dv * g.dk) and sizeIs(in.conv_w, 4 * c) and
                        sizeIs(in.A_log, g.hv) and sizeIs(in.dt_bias, g.hv) and sizeIs(in.q_scale, 1) and sizeIs(in.k_scale, 1);
                    if (!with_gate) return base;
                    return base and rowsAre(in.z, t_len, g.hv * g.dv) and sizeIs(in.norm_w, g.dv) and sizeIs(in.eps, 1);
                }

                fn seqDtypes(g: Geometry, t_len: c_int, in: Inputs) ?CfgKey {
                    if (t_len < 1 or t_len > MAX_SEQ) return null;
                    if (g.hk <= 0 or g.hv <= 0 or g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0) return null;
                    const dt = mlx.mlx_array_dtype(in.qkv);
                    if (dt != .bfloat16 and dt != .float16) return null;
                    for ([_]mlx.mlx_array{ in.a, in.b, in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale }) |arr| {
                        if (mlx.mlx_array_dtype(arr) != dt) return null;
                    }
                    const st = mlx.mlx_array_dtype(in.ssm_state);
                    if (st != dt and st != .float32) return null;
                    if (!inputsFit(g, t_len, in, false)) return null;
                    return .{ .g = g, .dt = dt, .st = st };
                }

                /// Caller must hold `k1_mu`.
                fn buildConfigs(g: Geometry, dt: mlx.mlx_dtype, st: mlx.mlx_dtype) !void {
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    const c1 = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c1);
                    const y_shape = [_]c_int{ 1, 1, g.hv, g.dv };
                    const cs_shape = [_]c_int{ 1, 3, c };
                    const st_shape = [_]c_int{ 1, g.hv, g.dv, g.dk };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &y_shape, 4, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &cs_shape, 3, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &st_shape, 4, st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c1, g.hv * SPLIT * NT, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c1, NT, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "T", dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "StT", st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "GT", gateDtype(dt, st)));
                    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", NT }, .{ "SPLIT", SPLIT } }) |kv| {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c1, kv[0], kv[1]));
                    }
                    if (cfg1.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(cfg1);
                    cfg1 = c1;
                    cfg_key = .{ .g = g, .dt = dt, .st = st };
                }

                pub fn recur(g: Geometry, in: Inputs, s: mlx.mlx_stream) !?Recur {
                    if (!isZeroMlx()) return raw_dec.recur(g, in, s);
                    if (!mlx.streamIsGpu(s)) return null;
                    if (g.hk <= 0 or g.hv <= 0 or g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0 or @rem(g.hv * g.dv, 1024) != 0) return null;
                    const dt = mlx.mlx_array_dtype(in.qkv);
                    if (dt != .bfloat16 and dt != .float16) return null;
                    for ([_]mlx.mlx_array{ in.a, in.b, in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale }) |arr| {
                        if (mlx.mlx_array_dtype(arr) != dt) return null;
                    }
                    const st = mlx.mlx_array_dtype(in.ssm_state);
                    if (st != dt and st != .float32) return null;
                    if (!inputsFit(g, 1, in, false)) return null;
                    _ = std.c.pthread_mutex_lock(&k1_mu);
                    defer _ = std.c.pthread_mutex_unlock(&k1_mu);
                    if (k1_cache == null) {
                        k1_cache = try makeMetalKernel(
                            "msv_gdn_decode_recur",
                            &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" },
                            &.{ "y", "conv_out", "state_out" },
                            K1_SOURCE,
                            HEADER,
                            true,
                        );
                    }
                    const key = CfgKey{ .g = g, .dt = dt, .st = st };
                    if (cfg_key == null or !std.meta.eql(cfg_key.?, key)) try buildConfigs(g, dt, st);

                    const in1 = [_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale };
                    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
                    defer _ = mlx.mlx_vector_array_free(v1);
                    var o1 = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o1);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1_cache.?, v1, cfg1, s));

                    var y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(y);
                    var conv_out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(conv_out);
                    var state_out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(state_out);
                    try mlx.check(mlx.mlx_vector_array_get(&y, o1, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&conv_out, o1, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&state_out, o1, 2));
                    return .{ .y = y, .conv_state = conv_out, .ssm_state = state_out };
                }

                fn buildSeqConfig(g: Geometry, t_len: c_int, dt: mlx.mlx_dtype, st: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, t_len, g.hv, g.dv }, 4, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3, c }, 3, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, 1, g.hv, g.dv, g.dk }, 5, st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * SPLIT * seqNt(), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, seqNt(), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
                    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", seqNt() }, .{ "SPLIT", SPLIT } }) |kv| {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
                    }
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TL", t_len));
                    return cfg;
                }

                pub fn recurSeq(g: Geometry, t_len: c_int, in: Inputs, s: mlx.mlx_stream) !?RecurSeq {
                    if (!isZeroMlx()) return raw_dec.recurSeq(g, t_len, in, s);
                    if (!mlx.streamIsGpu(s)) return null;
                    const key = seqDtypes(g, t_len, in) orelse return null;
                    _ = std.c.pthread_mutex_lock(&k1s_mu);
                    defer _ = std.c.pthread_mutex_unlock(&k1s_mu);
                    if (k1s_cache == null) {
                        k1s_cache = try makeMetalKernel(
                            "msv_gdn_decode_recur_seq",
                            &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" },
                            &.{ "y", "conv_out", "state_out", "state_seq" },
                            K1S_SOURCE,
                            HEADER,
                            true,
                        );
                    }
                    if (seq_cfg_key == null or !std.meta.eql(seq_cfg_key.?, key)) {
                        for (&seq_cfgs) |*slot| {
                            if (slot.*) |c| {
                                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                                slot.* = null;
                            }
                        }
                        seq_cfg_key = key;
                    }
                    const idx: usize = @intCast(t_len);
                    if (seq_cfgs[idx] == null) seq_cfgs[idx] = try buildSeqConfig(g, t_len, key.dt, key.st);

                    const in1 = [_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale };
                    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
                    defer _ = mlx.mlx_vector_array_free(v1);
                    var o1 = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o1);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1s_cache.?, v1, seq_cfgs[idx].?, s));
                    var out: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    errdefer for (out) |a| {
                        if (a.ctx != null) _ = mlx.mlx_array_free(a);
                    };
                    for (&out, 0..) |*a, i| {
                        a.* = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
                    }
                    return .{ .y = out[0], .conv_state = out[1], .ssm_state = out[2], .state_seq = out[3] };
                }

                fn buildTreeConfigs(
                    g: Geometry,
                    t_len: c_int,
                    dt: mlx.mlx_dtype,
                    st: mlx.mlx_dtype,
                    cols: [4]c_int,
                ) ![2]mlx.mlx_fast_metal_kernel_config {
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    const pre = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(pre);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hk, g.dk }, 3, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hk, g.dk }, 3, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hv, g.dv }, 3, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hv, 2 }, 3, .float32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ 1, 3 + t_len, c }, 3, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(pre, 32, 2 * g.hk + g.hv, t_len));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(pre, 32, 1, 1));
                    inline for (.{ "QS", "ABS", "AOFF", "BOFF" }, 0..) |name, i| {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(pre, name, cols[i]));
                    }
                    const tree_cfg = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(tree_cfg);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(tree_cfg, &[_]c_int{ 1, t_len, g.hv, g.dv }, 4, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(tree_cfg, 32, g.dv, g.hv));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(tree_cfg, 32, 4, 1));
                    for ([_]mlx.mlx_fast_metal_kernel_config{ pre, tree_cfg }) |cfg| {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
                        inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "TL", t_len } }) |kv| {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
                        }
                    }
                    return .{ pre, tree_cfg };
                }

                pub fn recurTree(
                    g: Geometry,
                    t_len: c_int,
                    in: Inputs,
                    joined: ?Joined,
                    table: mlx.mlx_array,
                    s: mlx.mlx_stream,
                ) !?RecurTree {
                    if (!isZeroMlx()) return raw_dec.recurTree(g, t_len, in, joined, table, s);
                    if (!mlx.streamIsGpu(s)) return null;
                    const key = seqDtypes(g, t_len, in) orelse return null;
                    if (!sizeIs(table, 6 * t_len)) return null;
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    var cols = [4]c_int{ c, g.hv, 0, 0 };
                    var srcs = [3]mlx.mlx_array{ in.qkv, in.a, in.b };
                    if (joined) |j| {
                        const jsh = mlx.getShape(j.all);
                        if (jsh.len != 3) return null;
                        const w = jsh[2];
                        if (!rowsAre(j.all, t_len, w) or mlx.mlx_array_dtype(j.all) != key.dt or j.a_off < c or j.b_off < c or j.a_off + g.hv > w or j.b_off + g.hv > w) return null;
                        cols = .{ w, w, j.a_off, j.b_off };
                        srcs = .{ j.all, j.all, j.all };
                    }
                    _ = std.c.pthread_mutex_lock(&k1tr_mu);
                    defer _ = std.c.pthread_mutex_unlock(&k1tr_mu);
                    if (k1p_cache == null) {
                        k1p_cache = try makeMetalKernel(
                            "msv_gdn_decode_tree_pre",
                            &.{ "qkv", "a_in", "b_in", "conv_state", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents" },
                            &.{ "pq", "pk", "pv", "pg", "conv_in" },
                            K1P_SOURCE,
                            HEADER,
                            true,
                        );
                    }
                    if (k1tr_cache == null) {
                        k1tr_cache = try makeMetalKernel(
                            "msv_gdn_decode_tree",
                            &.{ "pq", "pk", "pv", "pg", "state_in", "parents" },
                            &.{"y"},
                            K1TR_SOURCE,
                            "",
                            true,
                        );
                    }
                    const tkey = TreeKey{ .k = key, .cols = cols };
                    if (tree_cfg_key == null or !std.meta.eql(tree_cfg_key.?, tkey)) {
                        for (&tree_cfgs) |*slot| {
                            if (slot.*) |cs| {
                                for (cs) |cfg| _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                                slot.* = null;
                            }
                        }
                        tree_cfg_key = tkey;
                    }
                    const idx: usize = @intCast(t_len);
                    if (tree_cfgs[idx] == null) tree_cfgs[idx] = try buildTreeConfigs(g, t_len, key.dt, key.st, cols);
                    const cfgs = tree_cfgs[idx].?;

                    const in1 = [_]mlx.mlx_array{ srcs[0], srcs[1], srcs[2], in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, table };
                    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
                    defer _ = mlx.mlx_vector_array_free(v1);
                    var o1 = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o1);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1p_cache.?, v1, cfgs[0], s));

                    var pre: [5]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer if (pre[0].ctx != null) {
                        _ = mlx.mlx_array_free(pre[0]);
                    };
                    errdefer for (pre[1..]) |a| {
                        if (a.ctx != null) _ = mlx.mlx_array_free(a);
                    };
                    for (&pre, 0..) |*a, i| {
                        a.* = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
                    }

                    const in2 = [_]mlx.mlx_array{ pre[0], pre[1], pre[2], pre[3], in.ssm_state, table };
                    const v2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
                    defer _ = mlx.mlx_vector_array_free(v2);
                    var o2 = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o2);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o2, k1tr_cache.?, v2, cfgs[1], s));
                    var y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_vector_array_get(&y, o2, 0));
                    return .{ .y = y, .conv_input = pre[4], .prework = .{ .k = pre[1], .v = pre[2], .gb = pre[3] } };
                }

                pub fn replay(
                    g: Geometry,
                    state_in: mlx.mlx_array,
                    pw: Prework,
                    path: []const i32,
                    conv_input: mlx.mlx_array,
                    conv_rows: [3]i32,
                    s: mlx.mlx_stream,
                ) !?Commit {
                    if (!isZeroMlx()) return raw_dec.replay(g, state_in, pw, path, conv_input, conv_rows, s);
                    if (!mlx.streamIsGpu(s) or pw.k.ctx == null or path.len == 0) return null;
                    if (g.hk <= 0 or g.hv <= 0 or g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0) return null;
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    const csh = mlx.getShape(conv_input);
                    if (csh.len != 3 or csh[0] != 1 or csh[2] != c or 3 * c > 32 * g.dv * g.hv) return null;
                    for (conv_rows) |r| {
                        if (r < 0 or r >= csh[1]) return null;
                    }
                    const st = mlx.mlx_array_dtype(state_in);
                    const dt = mlx.mlx_array_dtype(conv_input);
                    const path_arr = mlx.mlx_array_new_data(path.ptr, &[_]c_int{@intCast(path.len)}, 1, .int32);
                    defer _ = mlx.mlx_array_free(path_arr);
                    const n_path: i32 = @intCast(path.len);
                    const n_arr = mlx.mlx_array_new_data(&n_path, &[_]c_int{1}, 1, .int32);
                    defer _ = mlx.mlx_array_free(n_arr);
                    const rows_arr = mlx.mlx_array_new_data(&conv_rows, &[_]c_int{3}, 1, .int32);
                    defer _ = mlx.mlx_array_free(rows_arr);

                    _ = std.c.pthread_mutex_lock(&k1r_mu);
                    defer _ = std.c.pthread_mutex_unlock(&k1r_mu);
                    if (k1r_cache == null) {
                        k1r_cache = try makeMetalKernel(
                            "msv_gdn_decode_replay",
                            &.{ "state_in", "pk", "pv", "pg", "path", "n_path", "conv_in", "conv_rows" },
                            &.{ "state_out", "conv_out" },
                            K1R_SOURCE,
                            HEADER,
                            true,
                        );
                    }
                    const key = CfgKey{ .g = g, .dt = dt, .st = st };
                    if (replay_key == null or !std.meta.eql(replay_key.?, key)) {
                        const new_cfg = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(new_cfg);
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(new_cfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, st));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(new_cfg, &[_]c_int{ 1, 3, c }, 3, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(new_cfg, 32, g.dv, g.hv));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(new_cfg, 32, 4, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(new_cfg, "StT", st));
                        inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c } }) |kv| {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(new_cfg, kv[0], kv[1]));
                        }
                        if (replay_cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(replay_cfg);
                        replay_cfg = new_cfg;
                        replay_key = key;
                    }
                    const ins = [_]mlx.mlx_array{ state_in, pw.k, pw.v, pw.gb, path_arr, n_arr, conv_input, rows_arr };
                    const v = mlx.mlx_vector_array_new_data(&ins, ins.len);
                    defer _ = mlx.mlx_vector_array_free(v);
                    var o = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, k1r_cache.?, v, replay_cfg, s));
                    var st_out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(st_out);
                    try mlx.check(mlx.mlx_vector_array_get(&st_out, o, 0));
                    var conv_out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(conv_out);
                    try mlx.check(mlx.mlx_vector_array_get(&conv_out, o, 1));
                    return .{ .ssm_state = st_out, .conv_state = conv_out };
                }

                fn buildFoldConfig(
                    g: Geometry,
                    t_len: c_int,
                    dt: mlx.mlx_dtype,
                    st: mlx.mlx_dtype,
                    swish: bool,
                ) !mlx.mlx_fast_metal_kernel_config {
                    const c = 2 * g.hk * g.dk + g.hv * g.dv;
                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, t_len, g.hv * g.dv }, 3, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3, c }, 3, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, 1, g.hv, g.dv, g.dk }, 5, st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3 + t_len, c }, 3, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * foldNt(), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, foldNt(), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
                    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", foldNt() }, .{ "SPLIT", @as(c_int, 1) }, .{ "TL", t_len } }) |kv| {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
                    }
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SWISH", @intFromBool(swish)));
                    return cfg;
                }

                pub fn recurSeqFold(
                    g: Geometry,
                    t_len: c_int,
                    in: Inputs,
                    swish: bool,
                    s: mlx.mlx_stream,
                ) !?RecurSeqFold {
                    if (!isZeroMlx()) return raw_dec.recurSeqFold(g, t_len, in, swish, s);
                    if (!mlx.streamIsGpu(s)) return null;
                    if (t_len < 1 or t_len > FOLD_MAX_SEQ) return null;
                    if (g.hk <= 0 or g.hv <= 0 or g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0) return null;
                    const dt = mlx.mlx_array_dtype(in.qkv);
                    if (dt != .bfloat16 and dt != .float16) return null;
                    for ([_]mlx.mlx_array{ in.a, in.b, in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, in.z, in.norm_w }) |arr| {
                        if (mlx.mlx_array_dtype(arr) != dt) return null;
                    }
                    if (mlx.mlx_array_dtype(in.eps) != .float32) return null;
                    const st = mlx.mlx_array_dtype(in.ssm_state);
                    if (st != dt and st != .float32) return null;
                    if (!inputsFit(g, t_len, in, true)) return null;
                    _ = std.c.pthread_mutex_lock(&k1f_mu);
                    defer _ = std.c.pthread_mutex_unlock(&k1f_mu);
                    if (k1f_cache == null) {
                        k1f_cache = try makeMetalKernel(
                            "msv_gdn_decode_recur_seq_fold",
                            &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" },
                            &.{ "gated", "conv_out", "state_out", "state_seq", "conv_in" },
                            K1S_FOLD_SOURCE,
                            HEADER,
                            true,
                        );
                    }
                    const key = FoldKey{ .k = .{ .g = g, .dt = dt, .st = st }, .swish = swish, .nt = foldNt() };
                    if (fold_cfg_key == null or !std.meta.eql(fold_cfg_key.?, key)) {
                        for (&fold_cfgs) |*slot| {
                            if (slot.*) |c| {
                                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                                slot.* = null;
                            }
                        }
                        fold_ok = @splat(null);
                        fold_cfg_key = key;
                    }
                    const idx: usize = @intCast(t_len);
                    if (fold_ok[idx] == false) return null;
                    if (fold_cfgs[idx] == null) fold_cfgs[idx] = try buildFoldConfig(g, t_len, dt, st, swish);

                    const in1 = [_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, in.z, in.norm_w, in.eps };
                    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
                    defer _ = mlx.mlx_vector_array_free(v1);
                    var o1 = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o1);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1f_cache.?, v1, fold_cfgs[idx].?, s));
                    var out: [5]mlx.mlx_array = @splat(.{ .ctx = null });
                    errdefer for (out) |a| {
                        if (a.ctx != null) _ = mlx.mlx_array_free(a);
                    };
                    for (&out, 0..) |*a, i| {
                        a.* = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
                    }
                    if (fold_ok[idx] == null and !mlx.errorPending()) {
                        _ = mlx.mlx_eval(o1);
                        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
                            fold_ok[idx] = false;
                            log.info("[gdn-fold] native declined at T={d}: threadgroup limit < {d}\n", .{ t_len, foldNt() });
                            for (out) |a| _ = mlx.mlx_array_free(a);
                            return null;
                        }
                        if (!mlx.errorPending()) fold_ok[idx] = true;
                    }
                    return .{ .gated = out[0], .conv_state = out[1], .ssm_state = out[2], .state_seq = out[3], .conv_input = out[4] };
                }
            };

            pub const decode_fused = struct {
                const raw_df = raw_blocks.gdn.decode_fused;

                pub const GdnPrework = raw_df.GdnPrework;
                pub const GdnPreworkArgs = raw_df.GdnPreworkArgs;
                pub const GDN_FUSED_MAX_ROWS = raw_df.GDN_FUSED_MAX_ROWS;

                pub var gdn_prework_override: ?bool = null;

                pub const gdnDecodeFusedEnabled = raw_df.gdnDecodeFusedEnabled;
                pub const gdnPrefillFusedFor = raw_df.gdnPrefillFusedFor;

                const GDN_KERNEL_HEADER = kernelSource("kernels/gdn/log1p.metal");
                const GDN_PREWORK_SOURCE = kernelSource("kernels/gdn/gdn_prework.metal");
                const GDN_NORMGATE_SOURCE = kernelSource("kernels/gdn/gdn_normgate.metal");

                const GdnPreworkCfgKey = struct {
                    hk: c_int,
                    hv: c_int,
                    seq: c_int,
                    batch: c_int,
                    c: c_int,
                    qs: c_int,
                    qo: c_int,
                    bs: c_int,
                    bo: c_int,
                    as: c_int,
                    ao: c_int,
                    dt: mlx.mlx_dtype,
                    gt: mlx.mlx_dtype,
                    gate: bool,
                    tab: bool,
                };
                const GdnNormGateCfgKey = struct {
                    hv: c_int,
                    seq: c_int,
                    batch: c_int,
                    zs: c_int,
                    zo: c_int,
                    swish: bool,
                    dt: mlx.mlx_dtype,
                    tab: bool,
                };

                var gdn_prework_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var gdn_prework_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var gdn_prework_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var gdn_prework_cfg_key: GdnPreworkCfgKey = std.mem.zeroes(GdnPreworkCfgKey);
                var gdn_prework_engaged: bool = false;

                var gdn_normgate_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var gdn_normgate_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var gdn_normgate_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var gdn_normgate_cfg_key: GdnNormGateCfgKey = std.mem.zeroes(GdnNormGateCfgKey);
                var gdn_normgate_engaged: bool = false;

                fn gdnPreworkEnabled() bool {
                    return gdn_prework_override orelse raw_df.gdn_prework_override orelse true;
                }

                fn sigTable(seq: c_int, table: bool) bool {
                    return table or seq >= 17;
                }

                fn promptRows(prompt: bool, seq: c_int, batch: c_int) bool {
                    return prompt and batch == 1 and seq >= 17;
                }

                pub fn gdnPreworkFused(s: mlx.mlx_stream, in: GdnPreworkArgs) !?GdnPrework {
                    if (!isZeroMlx()) return raw_df.gdnPreworkFused(s, in);
                    if (!gdnPreworkEnabled() or !mlx.streamIsGpu(s)) return null;
                    if (!gdnPrefillFusedFor(in.seq, in.batch) and (in.seq < 1 or in.seq > 9 or in.batch < 1 or in.batch * in.seq > GDN_FUSED_MAX_ROWS)) return null;
                    if (in.seq < 3 and !gdnDecodeFusedEnabled()) return null;
                    if (in.dk != 128 or in.dv != 128) return null;
                    const dt = mlx.mlx_array_dtype(in.qkv);
                    if (dt != .bfloat16 and dt != .float16) return null;
                    inline for (.{ in.b, in.conv_state, in.conv_w, in.q_scale, in.k_scale }) |arr| {
                        if (mlx.mlx_array_dtype(arr) != dt) return null;
                    }
                    if (in.gate and (mlx.mlx_array_dtype(in.a) != dt or mlx.mlx_array_dtype(in.dt_bias) != dt)) return null;
                    const wsh = mlx.getShape(in.conv_w);
                    if (wsh.len < 2 or wsh[1] != 4) return null;
                    const c_dim: c_int = in.hk * in.dk * 2 + in.hv * in.dv;
                    const qsh = mlx.getShape(in.qkv);
                    if (qsh.len != 3 or qsh[0] != in.batch or qsh[1] != in.seq or qsh[2] != in.qkv_stride or in.qkv_off + c_dim > in.qkv_stride) return null;
                    const bsh = mlx.getShape(in.b);
                    if (bsh.len != 3 or bsh[0] != in.batch or bsh[1] != in.seq or bsh[2] != in.b_stride or in.b_off + in.hv > in.b_stride) return null;
                    const ash = mlx.getShape(in.a);
                    if (in.gate and (ash.len != 3 or ash[0] != in.batch or ash[1] != in.seq or ash[2] != in.a_stride or in.a_off + in.hv > in.a_stride)) return null;
                    const csh = mlx.getShape(in.conv_state);
                    if (csh.len != 3 or csh[0] != in.batch or csh[1] != 3 or csh[2] != c_dim) return null;

                    const nkeep: c_int = 3;
                    const gt = in.g_dtype orelse dt;
                    const tab = sigTable(in.seq, in.table);
                    const key = GdnPreworkCfgKey{
                        .hk = in.hk,
                        .hv = in.hv,
                        .seq = in.seq,
                        .batch = in.batch,
                        .c = c_dim,
                        .qs = in.qkv_stride,
                        .qo = in.qkv_off,
                        .bs = in.b_stride,
                        .bo = in.b_off,
                        .as = in.a_stride,
                        .ao = in.a_off,
                        .dt = dt,
                        .gt = gt,
                        .gate = in.gate,
                        .tab = tab,
                    };
                    // Acquire sigmoid table BEFORE locking gdn_prework_mu to avoid nested locks.
                    const sigtab = if (tab) try Self.mlp.fused_activations.sigmoidTableFor(s, dt) else in.qkv;
                    const seq_arr = mlx.mlx_array_new_int(in.seq);
                    defer _ = mlx.mlx_array_free(seq_arr);
                    const eps_arr = mlx.mlx_array_new_float(in.qk_eps);
                    defer _ = mlx.mlx_array_free(eps_arr);

                    _ = std.c.pthread_mutex_lock(&gdn_prework_mu);
                    defer _ = std.c.pthread_mutex_unlock(&gdn_prework_mu);
                    if (gdn_prework_cfg == null or !std.meta.eql(gdn_prework_cfg_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        const q_shape = [_]c_int{ in.batch, in.seq, in.hk, in.dk };
                        const v_shape = [_]c_int{ in.batch, in.seq, in.hv, in.dv };
                        const st_shape = [_]c_int{ in.batch, nkeep, c_dim };
                        const g_shape = [_]c_int{ in.batch, in.seq, in.hv };
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &q_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &q_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &v_shape, 4, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &st_shape, 3, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &g_shape, 3, gt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &g_shape, 3, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, in.batch * in.seq, 2 * in.hk + in.hv));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "GT", gt));
                        const ints = .{
                            .{ "HK", in.hk },
                            .{ "HV", in.hv },
                            .{ "DK", in.dk },
                            .{ "DV", in.dv },
                            .{ "NKEEP", nkeep },
                            .{ "C", c_dim },
                            .{ "TAB", @as(c_int, @intFromBool(tab)) },
                            .{ "QSTRIDE", in.qkv_stride },
                            .{ "QOFF", in.qkv_off },
                            .{ "BSTRIDE", in.b_stride },
                            .{ "BOFF", in.b_off },
                            .{ "ASTRIDE", in.a_stride },
                            .{ "AOFF", in.a_off },
                            .{ "GATE", @as(c_int, @intFromBool(in.gate)) },
                        };
                        inline for (ints) |kv| {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, kv[0], kv[1]));
                        }
                        if (gdn_prework_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        gdn_prework_cfg = config;
                        gdn_prework_cfg_key = key;
                    }
                    if (gdn_prework_kernel == null) {
                        gdn_prework_kernel = try makeMetalKernel(
                            "mlxserve_gdn_prework2",
                            &.{ "qkv", "conv_state", "conv_w", "q_scale", "k_scale", "b_in", "a_in", "A_log", "dt_bias", "sigtab", "seq", "qk_eps" },
                            &.{ "q_out", "k_out", "v_out", "conv_out", "g_out", "beta_out" },
                            GDN_PREWORK_SOURCE,
                            GDN_KERNEL_HEADER,
                            true,
                        );
                    }

                    const inputs_arr = [_]mlx.mlx_array{
                        in.qkv, in.conv_state, in.conv_w, in.q_scale, in.k_scale, in.b, in.a, in.A_log, in.dt_bias, sigtab, seq_arr, eps_arr,
                    };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, gdn_prework_kernel.?, inputs_vec, gdn_prework_cfg.?, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != 6) return error.MetalKernelBadOutputCount;

                    var out = GdnPrework{
                        .q = mlx.mlx_array_new(),
                        .k = mlx.mlx_array_new(),
                        .v = mlx.mlx_array_new(),
                        .conv_state = mlx.mlx_array_new(),
                        .g = mlx.mlx_array_new(),
                        .beta = mlx.mlx_array_new(),
                    };
                    errdefer {
                        inline for (.{ &out.q, &out.k, &out.v, &out.conv_state, &out.g, &out.beta }) |p| {
                            if (p.*.ctx != null) _ = mlx.mlx_array_free(p.*);
                        }
                    }
                    try mlx.check(mlx.mlx_vector_array_get(&out.q, outputs_vec, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&out.k, outputs_vec, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&out.v, outputs_vec, 2));
                    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, outputs_vec, 3));
                    try mlx.check(mlx.mlx_vector_array_get(&out.g, outputs_vec, 4));
                    try mlx.check(mlx.mlx_vector_array_get(&out.beta, outputs_vec, 5));
                    if (!gdn_prework_engaged) {
                        gdn_prework_engaged = true;
                        log.info("[gdn] native packed prework engaged: Hk={d} Hv={d} S={d} B={d}\n", .{ in.hk, in.hv, in.seq, in.batch });
                    }
                    return out;
                }

                pub fn gdnNormGateFused(
                    s: mlx.mlx_stream,
                    y: mlx.mlx_array,
                    z: mlx.mlx_array,
                    z_off: c_int,
                    z_stride: c_int,
                    norm_w: mlx.mlx_array,
                    eps: mlx.mlx_array,
                    swish: bool,
                    hv: c_int,
                    dv: c_int,
                    batch: c_int,
                    seq: c_int,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_df.gdnNormGateFused(s, y, z, z_off, z_stride, norm_w, eps, swish, hv, dv, batch, seq);
                    return normGate(s, y, z, z_off, z_stride, norm_w, eps, swish, hv, dv, batch, seq, false, false);
                }

                pub fn gdnNormGateChain(
                    s: mlx.mlx_stream,
                    y: mlx.mlx_array,
                    z: mlx.mlx_array,
                    z_off: c_int,
                    z_stride: c_int,
                    norm_w: mlx.mlx_array,
                    eps: mlx.mlx_array,
                    swish: bool,
                    hv: c_int,
                    dv: c_int,
                    batch: c_int,
                    seq: c_int,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_df.gdnNormGateChain(s, y, z, z_off, z_stride, norm_w, eps, swish, hv, dv, batch, seq);
                    return normGate(s, y, z, z_off, z_stride, norm_w, eps, swish, hv, dv, batch, seq, false, true);
                }

                pub fn gdnNormGatePrompt(
                    s: mlx.mlx_stream,
                    y: mlx.mlx_array,
                    z: mlx.mlx_array,
                    z_off: c_int,
                    z_stride: c_int,
                    norm_w: mlx.mlx_array,
                    eps: mlx.mlx_array,
                    swish: bool,
                    hv: c_int,
                    dv: c_int,
                    seq: c_int,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_df.gdnNormGatePrompt(s, y, z, z_off, z_stride, norm_w, eps, swish, hv, dv, seq);
                    return normGate(s, y, z, z_off, z_stride, norm_w, eps, swish, hv, dv, 1, seq, true, false);
                }

                fn normGate(
                    s: mlx.mlx_stream,
                    y: mlx.mlx_array,
                    z: mlx.mlx_array,
                    z_off: c_int,
                    z_stride: c_int,
                    norm_w: mlx.mlx_array,
                    eps: mlx.mlx_array,
                    swish: bool,
                    hv: c_int,
                    dv: c_int,
                    batch: c_int,
                    seq: c_int,
                    prompt: bool,
                    table: bool,
                ) !?mlx.mlx_array {
                    if (dv != 128 or !mlx.streamIsGpu(s)) return null;
                    const prefill = promptRows(prompt, seq, batch) or gdnPrefillFusedFor(seq, batch);
                    if (!prefill and !gdnDecodeFusedEnabled()) return null;
                    if (!prefill and (seq < 1 or seq > GDN_FUSED_MAX_ROWS or batch < 1 or batch * seq > GDN_FUSED_MAX_ROWS)) return null;
                    const dt = mlx.mlx_array_dtype(y);
                    inline for (.{ y, z, norm_w }) |arr| {
                        if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(arr) != dt) return null;
                    }
                    const ysh = mlx.getShape(y);
                    const zsh = mlx.getShape(z);
                    if (ysh.len != 4 or ysh[0] != batch or ysh[1] != seq or ysh[2] != hv or ysh[3] != dv or zsh.len != 3 or zsh[0] != batch or zsh[1] != seq or zsh[2] != z_stride or z_off + hv * dv > z_stride) {
                        return null;
                    }
                    const tab = sigTable(seq, table);
                    const key = GdnNormGateCfgKey{ .hv = hv, .seq = seq, .batch = batch, .zs = z_stride, .zo = z_off, .swish = swish, .dt = dt, .tab = tab };
                    // Acquire sigmoid table BEFORE locking gdn_normgate_mu to avoid nested locks.
                    const sigtab = if (tab) try Self.mlp.fused_activations.sigmoidTableFor(s, dt) else y;

                    _ = std.c.pthread_mutex_lock(&gdn_normgate_mu);
                    defer _ = std.c.pthread_mutex_unlock(&gdn_normgate_mu);
                    if (gdn_normgate_cfg == null or !std.meta.eql(gdn_normgate_cfg_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        const out_shape = [_]c_int{ batch, seq, hv * dv };
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, 3, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, batch * seq, hv));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, if (prefill) 2 else 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        const ints = .{
                            .{ "HV", hv },
                            .{ "DV", dv },
                            .{ "ZSTRIDE", z_stride },
                            .{ "ZOFF", z_off },
                            .{ "TAB", @as(c_int, @intFromBool(tab)) },
                            .{ "SWISH", @as(c_int, @intFromBool(swish)) },
                        };
                        inline for (ints) |kv| {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, kv[0], kv[1]));
                        }
                        if (gdn_normgate_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        gdn_normgate_cfg = config;
                        gdn_normgate_cfg_key = key;
                    }
                    if (gdn_normgate_kernel == null) {
                        gdn_normgate_kernel = try makeMetalKernel(
                            "mlxserve_gdn_normgate",
                            &.{ "y", "z", "norm_w", "eps", "sigtab" },
                            &.{"out"},
                            GDN_NORMGATE_SOURCE,
                            "",
                            true,
                        );
                    }
                    const inputs_arr = [_]mlx.mlx_array{ y, z, norm_w, eps, sigtab };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, gdn_normgate_kernel.?, inputs_vec, gdn_normgate_cfg.?, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
                    if (!gdn_normgate_engaged) {
                        gdn_normgate_engaged = true;
                        log.info("[gdn] native fused norm-gate engaged: Hv={d} S={d} gate={s}\n", .{ hv, seq, if (swish) "swish" else "sigmoid" });
                    }
                    return out;
                }
            };

            pub const kernels = struct {
                const raw_gk = raw_blocks.gdn.kernels;

                pub const GDN_BLOCK_T = raw_gk.GDN_BLOCK_T;
                pub const GDN_BLOCKED_MIN_T = raw_gk.GDN_BLOCKED_MIN_T;
                pub const GdnRoute = raw_gk.GdnRoute;
                pub const gdnKernelSource = raw_gk.gdnKernelSource;
                pub const gdnBlockTFor = raw_gk.gdnBlockTFor;
                pub const gdnBlockedTgBytes = raw_gk.gdnBlockedTgBytes;
                pub const gdnBlockedEligible = raw_gk.gdnBlockedEligible;
                pub const gdnBlockedEnabled = raw_gk.gdnBlockedEnabled;
                pub const gdnPipelinedFor = raw_gk.gdnPipelinedFor;
                pub const gdnPipelinedEnabled = raw_gk.gdnPipelinedEnabled;

                pub const GdnOpsResult = struct {
                    y: mlx.mlx_array,
                    state: mlx.mlx_array,
                    state_seq: mlx.mlx_array,
                };

                const GDN_BLOCKED_TBS = [_]u32{ 16, 32, 48 };
                const GDN_KERNEL_BLOCKED_BODY = kernelSource("kernels/gdn/gated_delta_blocked_body.metal");
                const GDN_PIPELINED_SOURCE = kernelSource("kernels/gdn/gdn_pipelined.metal");

                var gdn_kernels_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var gdn_blocked_cached: [GDN_BLOCKED_TBS.len]?mlx.mlx_fast_metal_kernel = @splat(null);
                var gdn_pipelined_cached: ?mlx.mlx_fast_metal_kernel = null;

                fn gdnBlockedSource(comptime tb: u32) [:0]const u8 {
                    return std.fmt.comptimePrint("constexpr int TB = {d};\n", .{tb}) ++ GDN_KERNEL_BLOCKED_BODY;
                }

                fn getGdnKernelFor(comptime vectorized: bool, comptime capture_seq: bool) !mlx.mlx_fast_metal_kernel {
                    const Cache = struct {
                        const is_vectorized = vectorized;
                        const is_capture_seq = capture_seq;
                        var mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                        var kernel: ?mlx.mlx_fast_metal_kernel = null;
                    };
                    _ = std.c.pthread_mutex_lock(&Cache.mu);
                    defer _ = std.c.pthread_mutex_unlock(&Cache.mu);
                    if (Cache.kernel) |k| return k;
                    const input_names: []const [*:0]const u8 = if (capture_seq)
                        &.{ "q", "k", "v", "g", "beta", "state_in", "T", "seq_stride" }
                    else
                        &.{ "q", "k", "v", "g", "beta", "state_in", "T" };
                    const output_names: []const [*:0]const u8 = if (capture_seq)
                        &.{ "y", "state_seq", "state_out" }
                    else
                        &.{ "y", "state_out" };
                    const name = "gated_delta_step" ++
                        (if (capture_seq) "_seq" else "") ++
                        (if (vectorized) "_vec" else "");
                    const k = try makeMetalKernel(name, input_names, output_names, gdnKernelSource(vectorized, capture_seq), "", true);
                    Cache.kernel = k;
                    return k;
                }

                pub fn getGdnKernel(vector_gate: bool) !mlx.mlx_fast_metal_kernel {
                    if (!isZeroMlx()) return raw_gk.getGdnKernel(vector_gate);
                    return if (vector_gate) getGdnKernelFor(true, false) else getGdnKernelFor(false, false);
                }

                pub fn getGdnKernelSeq(vector_gate: bool) !mlx.mlx_fast_metal_kernel {
                    if (!isZeroMlx()) return raw_gk.getGdnKernelSeq(vector_gate);
                    return if (vector_gate) getGdnKernelFor(true, true) else getGdnKernelFor(false, true);
                }

                fn getGdnKernelBlocked(tb: u32) !mlx.mlx_fast_metal_kernel {
                    inline for (GDN_BLOCKED_TBS, 0..) |cand, i| {
                        if (cand == tb) {
                            _ = std.c.pthread_mutex_lock(&gdn_kernels_mu);
                            defer _ = std.c.pthread_mutex_unlock(&gdn_kernels_mu);
                            if (gdn_blocked_cached[i]) |k| return k;
                            const k = try makeMetalKernel(
                                std.fmt.comptimePrint("gated_delta_blocked_tb{d}", .{cand}),
                                &.{ "q", "k", "v", "g", "beta", "state_in", "T" },
                                &.{ "y", "state_out" },
                                gdnBlockedSource(cand),
                                "",
                                true,
                            );
                            gdn_blocked_cached[i] = k;
                            return k;
                        }
                    }
                    return error.UnsupportedGdnBlockT;
                }

                fn getGdnKernelPipelined() !mlx.mlx_fast_metal_kernel {
                    _ = std.c.pthread_mutex_lock(&gdn_kernels_mu);
                    defer _ = std.c.pthread_mutex_unlock(&gdn_kernels_mu);
                    if (gdn_pipelined_cached) |k| return k;
                    const k = try makeMetalKernel(
                        "gated_delta_pipelined_tb12",
                        &.{ "q", "k", "v", "g", "beta", "state_in", "T" },
                        &.{ "y", "state_out" },
                        GDN_PIPELINED_SOURCE,
                        "",
                        true,
                    );
                    gdn_pipelined_cached = k;
                    return k;
                }

                pub fn gdnRouteKernel(route: GdnRoute, tb: u32, vector_gate: bool) !mlx.mlx_fast_metal_kernel {
                    if (!isZeroMlx()) return raw_gk.gdnRouteKernel(route, tb, vector_gate);
                    if (route == .stock) return getGdnKernel(vector_gate);
                    if (route == .blocked) return getGdnKernelBlocked(tb);
                    return getGdnKernelPipelined();
                }

                pub fn gdnSetGrid(config: mlx.mlx_fast_metal_kernel_config, route: GdnRoute, dv: c_int, hv: c_int, batch: c_int) !void {
                    if (!isZeroMlx()) return raw_gk.gdnSetGrid(config, route, dv, hv, batch);
                    if (route == .stock) {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, dv, batch * hv));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
                    } else if (route == .blocked) {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 256 * @divExact(dv, 32), hv, batch));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
                    } else if (route == .pipelined) {
                        if (comptime @hasField(GdnRoute, "pipelined_wide")) {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DB", 16));
                        }
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 128 * @divExact(dv, 16), hv, batch));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 128, 1, 1));
                    } else {
                        // Forward-compatible with newer kits' `.pipelined_wide` (DB=32).
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DB", 32));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 8 * dv, hv, batch));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
                    }
                }

                pub fn gdnRecurOps(
                    s: mlx.mlx_stream,
                    q: mlx.mlx_array,
                    k: mlx.mlx_array,
                    v: mlx.mlx_array,
                    g: mlx.mlx_array,
                    beta: mlx.mlx_array,
                    state_in: mlx.mlx_array,
                    vectorized: bool,
                    capture: bool,
                    out_dtype: mlx.mlx_dtype,
                ) !GdnOpsResult {
                    if (!isZeroMlx()) {
                        const r = try raw_gk.gdnRecurOps(s, q, k, v, g, beta, state_in, vectorized, capture, out_dtype);
                        return .{ .y = r.y, .state = r.state, .state_seq = r.state_seq };
                    }
                    const qs = mlx.getShape(q);
                    const vs = mlx.getShape(v);
                    const b = qs[0];
                    const t_len = qs[1];
                    const hk = qs[2];
                    const dk = qs[3];
                    const hv = vs[2];
                    const dv = vs[3];
                    const state_dtype = mlx.mlx_array_dtype(state_in);

                    const Prep = struct {
                        fn run(st: mlx.mlx_stream, a: mlx.mlx_array, rep: c_int, shape: []const c_int) !mlx.mlx_array {
                            var f = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(f);
                            try mlx.check(mlx.mlx_astype(&f, a, .float32, st));
                            var r = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(r);
                            if (rep > 1) {
                                try mlx.check(mlx.mlx_repeat_axis(&r, f, rep, 2, st));
                            } else {
                                try mlx.check(mlx.mlx_copy(&r, f, st));
                            }
                            var out = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(out);
                            try mlx.check(mlx.mlx_reshape(&out, r, shape.ptr, shape.len, st));
                            return out;
                        }
                        fn step(st: mlx.mlx_stream, a: mlx.mlx_array, t: c_int) !mlx.mlx_array {
                            const sh = mlx.getShape(a);
                            var start = [5]c_int{ 0, 0, 0, 0, 0 };
                            var stop: [5]c_int = undefined;
                            const strides = [5]c_int{ 1, 1, 1, 1, 1 };
                            for (sh, 0..) |d, i| stop[i] = d;
                            start[1] = t;
                            stop[1] = t + 1;
                            var sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(sl);
                            try mlx.check(mlx.mlx_slice(&sl, a, &start, sh.len, &stop, sh.len, &strides, sh.len, st));
                            var shape: [4]c_int = undefined;
                            shape[0] = sh[0];
                            for (sh[2..], 1..) |d, i| shape[i] = d;
                            var out = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(out);
                            try mlx.check(mlx.mlx_reshape(&out, sl, &shape, sh.len - 1, st));
                            return out;
                        }
                    };

                    const rep = @divExact(hv, hk);
                    const q_col = try Prep.run(s, q, rep, &.{ b, t_len, hv, dk, 1 });
                    defer _ = mlx.mlx_array_free(q_col);
                    const k_col = try Prep.run(s, k, rep, &.{ b, t_len, hv, dk, 1 });
                    defer _ = mlx.mlx_array_free(k_col);
                    const k_row = try Prep.run(s, k, rep, &.{ b, t_len, hv, 1, dk });
                    defer _ = mlx.mlx_array_free(k_row);
                    const v_col = try Prep.run(s, v, 1, &.{ b, t_len, hv, dv, 1 });
                    defer _ = mlx.mlx_array_free(v_col);
                    const beta_b = try Prep.run(s, beta, 1, &.{ b, t_len, hv, 1, 1 });
                    defer _ = mlx.mlx_array_free(beta_b);
                    const g_b = try Prep.run(s, g, 1, if (vectorized) &.{ b, t_len, hv, 1, dk } else &.{ b, t_len, hv, 1, 1 });
                    defer _ = mlx.mlx_array_free(g_b);

                    var state = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_astype(&state, state_in, .float32, s));
                    defer _ = mlx.mlx_array_free(state);

                    const n: usize = @intCast(t_len);
                    const ys = try std.heap.c_allocator.alloc(mlx.mlx_array, n);
                    defer std.heap.c_allocator.free(ys);
                    var n_ys: usize = 0;
                    defer for (ys[0..n_ys]) |y_item| {
                        _ = mlx.mlx_array_free(y_item);
                    };
                    const seq_buf = try std.heap.c_allocator.alloc(mlx.mlx_array, if (capture) n else 0);
                    defer std.heap.c_allocator.free(seq_buf);
                    var n_seq: usize = 0;
                    defer for (seq_buf[0..n_seq]) |x_item| {
                        _ = mlx.mlx_array_free(x_item);
                    };

                    var t: c_int = 0;
                    while (t < t_len) : (t += 1) {
                        const gt = try Prep.step(s, g_b, t);
                        defer _ = mlx.mlx_array_free(gt);
                        const kc = try Prep.step(s, k_col, t);
                        defer _ = mlx.mlx_array_free(kc);
                        const kr = try Prep.step(s, k_row, t);
                        defer _ = mlx.mlx_array_free(kr);
                        const qc = try Prep.step(s, q_col, t);
                        defer _ = mlx.mlx_array_free(qc);
                        const vc = try Prep.step(s, v_col, t);
                        defer _ = mlx.mlx_array_free(vc);
                        const bt = try Prep.step(s, beta_b, t);
                        defer _ = mlx.mlx_array_free(bt);

                        var decayed = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(decayed);
                        try mlx.check(mlx.mlx_multiply(&decayed, state, gt, s));
                        var kv_mem = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(kv_mem);
                        try mlx.check(mlx.mlx_matmul(&kv_mem, decayed, kc, s));
                        var diff = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(diff);
                        try mlx.check(mlx.mlx_subtract(&diff, vc, kv_mem, s));
                        var delta = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(delta);
                        try mlx.check(mlx.mlx_multiply(&delta, diff, bt, s));
                        var upd = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(upd);
                        try mlx.check(mlx.mlx_matmul(&upd, delta, kr, s));
                        var next = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_add(&next, decayed, upd, s));
                        _ = mlx.mlx_array_free(state);
                        state = next;

                        var y_step = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_matmul(&y_step, state, qc, s));
                        ys[n_ys] = y_step;
                        n_ys += 1;
                        if (capture) {
                            var cap_arr = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_astype(&cap_arr, state, state_dtype, s));
                            seq_buf[n_seq] = cap_arr;
                            n_seq += 1;
                        }
                    }

                    var y_stack = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(y_stack);
                    {
                        const vec = mlx.mlx_vector_array_new_data(ys.ptr, n_ys);
                        defer _ = mlx.mlx_vector_array_free(vec);
                        try mlx.check(mlx.mlx_stack_axis(&y_stack, vec, 1, s));
                    }
                    var y_shaped = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(y_shaped);
                    const y_shape = [_]c_int{ b, t_len, hv, dv };
                    try mlx.check(mlx.mlx_reshape(&y_shaped, y_stack, &y_shape, 4, s));

                    var out: GdnOpsResult = .{
                        .y = mlx.mlx_array_new(),
                        .state = mlx.mlx_array_new(),
                        .state_seq = .{ .ctx = null },
                    };
                    errdefer {
                        _ = mlx.mlx_array_free(out.y);
                        _ = mlx.mlx_array_free(out.state);
                        if (out.state_seq.ctx != null) _ = mlx.mlx_array_free(out.state_seq);
                    }
                    try mlx.check(mlx.mlx_astype(&out.y, y_shaped, out_dtype, s));
                    try mlx.check(mlx.mlx_astype(&out.state, state, state_dtype, s));
                    if (capture) {
                        const vec = mlx.mlx_vector_array_new_data(seq_buf.ptr, n_seq);
                        defer _ = mlx.mlx_vector_array_free(vec);
                        out.state_seq = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_stack_axis(&out.state_seq, vec, 0, s));
                    }
                    return out;
                }
            };
        };

        // ── 4. mlp ───────────────────────────────────────────────────────────

        pub const mlp = struct {
            pub const activations = raw_blocks.mlp.activations;
            pub const dense = raw_blocks.mlp.dense;
            pub const gelu = raw_blocks.mlp.gelu;

            pub const fused_activations = struct {
                const raw_fa = raw_blocks.mlp.fused_activations;

                pub const SWIGLU_SOURCE = raw_fa.SWIGLU_SOURCE;
                pub const SWIGLU_CLAMP_SOURCE = raw_fa.SWIGLU_CLAMP_SOURCE;
                pub const SWIGLU_JOINED_SOURCE = raw_fa.SWIGLU_JOINED_SOURCE;
                pub const TABLE_MUL_SOURCE = raw_fa.TABLE_MUL_SOURCE;
                pub const swigluFusedEnabled = raw_fa.swigluFusedEnabled;

                const GateMulCfgKey = struct { shape: SharedShapeKey, dtype: mlx.mlx_dtype };

                var sig_tables_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var native_sig_tables: [2][2]?mlx.mlx_array = @splat(@splat(null));

                var swiglu_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var swiglu_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var swiglu_key: GateMulCfgKey = std.mem.zeroes(GateMulCfgKey);
                var swiglu_engaged: bool = false;

                var swiglu_joined_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var swiglu_joined_kernel: ?mlx.mlx_fast_metal_kernel = null;
                var swiglu_joined_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
                var swiglu_joined_key: GateMulCfgKey = std.mem.zeroes(GateMulCfgKey);

                pub fn sigmoidTableFor(s: mlx.mlx_stream, dt: mlx.mlx_dtype) !mlx.mlx_array {
                    if (!isZeroMlx()) return raw_fa.sigmoidTableFor(s, dt);
                    return swigluSigTable(s, dt, std.heap.c_allocator);
                }

                pub fn swigluSigTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype, allocator: std.mem.Allocator) !mlx.mlx_array {
                    if (!isZeroMlx()) return raw_fa.swigluSigTable(s, dt, allocator);
                    const slot: usize = switch (dt) {
                        .bfloat16 => 0,
                        .float16 => 1,
                        else => return error.UnsupportedSwigluDtype,
                    };
                    const gpu_idx: usize = @intFromBool(mlx.streamIsGpu(s));
                    _ = std.c.pthread_mutex_lock(&sig_tables_mu);
                    defer _ = std.c.pthread_mutex_unlock(&sig_tables_mu);
                    const cached = &native_sig_tables[gpu_idx][slot];
                    if (cached.*) |t| return t;

                    const n_patterns: usize = 1 << 16;
                    const u16_buf = try allocator.alloc(u16, n_patterns);
                    defer allocator.free(u16_buf);
                    // Build the exact MLX `Sigmoid<T>` table directly in `bfloat16`/`float16`
                    // arithmetic instead of calling `qs.mlx.mlx_sigmoid` (which computes in FP32
                    // and differs by 1 ULP on 1,097/65,536 BF16 patterns).
                    if (dt == .bfloat16) {
                        for (u16_buf, 0..) |*v, i| v.* = bf16SigmoidBits(@intCast(i));
                    } else {
                        for (u16_buf, 0..) |*v, i| v.* = f16SigmoidBits(@intCast(i));
                    }
                    const sh = [_]c_int{@intCast(n_patterns)};
                    const table = mlx.mlx_array_new_data(u16_buf.ptr, &sh, 1, dt);
                    if (table.ctx == null) return error.OutOfMemory;
                    cached.* = table;
                    return table;
                }

                pub fn fusedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_fa.fusedSwiGLU(s, gate, up);
                    if (!swigluFusedEnabled() or !mlx.streamIsGpu(s)) return null;
                    const dt = mlx.mlx_array_dtype(gate);
                    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(up) != dt) return null;
                    const gsh = mlx.getShape(gate);
                    const ush = mlx.getShape(up);
                    if (gsh.len != ush.len or gsh.len == 0 or gsh.len > 5) return null;
                    var n: i64 = 1;
                    for (gsh, ush) |a, b| {
                        if (a != b) return null;
                        n *= a;
                    }
                    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
                    const ni: c_int = @intCast(n);
                    const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), @divTrunc(ni + 31, 32) * 32));
                    const key = GateMulCfgKey{ .shape = SharedShapeKey.from(gsh), .dtype = dt };
                    // Acquire sigmoid table BEFORE locking swiglu_mu to avoid nested locks.
                    const sigtab = try sigmoidTableFor(s, dt);
                    const ni_arr = mlx.mlx_array_new_int(ni);
                    defer _ = mlx.mlx_array_free(ni_arr);

                    _ = std.c.pthread_mutex_lock(&swiglu_mu);
                    defer _ = std.c.pthread_mutex_unlock(&swiglu_mu);
                    if (swiglu_cfg == null or !std.meta.eql(swiglu_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, gsh.ptr, gsh.len, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @divTrunc(ni + tg - 1, tg) * tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        if (swiglu_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        swiglu_cfg = config;
                        swiglu_key = key;
                    }
                    if (swiglu_kernel == null) {
                        swiglu_kernel = try makeMetalKernel(
                            "mlxserve_swiglu",
                            &.{ "gate", "up", "sigtab", "N_size" },
                            &.{"y"},
                            SWIGLU_SOURCE,
                            "",
                            true,
                        );
                    }
                    const inputs_arr = [_]mlx.mlx_array{ gate, up, sigtab, ni_arr };
                    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, swiglu_kernel.?, inputs_vec, swiglu_cfg.?, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
                    var y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_vector_array_get(&y, outputs_vec, 0));
                    if (!swiglu_engaged) {
                        swiglu_engaged = true;
                        log.info("[mlp] native fused silu kernel engaged: n={d} tg={d}\n", .{ ni, tg });
                    }
                    return y;
                }

                pub fn swigluJoined(s: mlx.mlx_stream, both: mlx.mlx_array) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_fa.swigluJoined(s, both);
                    if (!swigluFusedEnabled() or !mlx.streamIsGpu(s)) return null;
                    const dt = mlx.mlx_array_dtype(both);
                    if (dt != .bfloat16 and dt != .float16) return null;
                    const sh = mlx.getShape(both);
                    if (sh.len == 0 or sh.len > 5 or @rem(sh[sh.len - 1], 2) != 0) return null;
                    var out_shape: [5]c_int = undefined;
                    @memcpy(out_shape[0..sh.len], sh);
                    const f = @divExact(sh[sh.len - 1], 2);
                    out_shape[sh.len - 1] = f;
                    var n: i64 = f;
                    for (sh[0 .. sh.len - 1]) |d| n *= d;
                    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
                    const ni: c_int = @intCast(n);
                    const key = GateMulCfgKey{ .shape = SharedShapeKey.from(sh), .dtype = dt };
                    // Acquire sigmoid table BEFORE locking swiglu_joined_mu to avoid nested locks.
                    const sigtab = try sigmoidTableFor(s, dt);
                    const ni_arr = mlx.mlx_array_new_int(ni);
                    defer _ = mlx.mlx_array_free(ni_arr);

                    _ = std.c.pthread_mutex_lock(&swiglu_joined_mu);
                    defer _ = std.c.pthread_mutex_unlock(&swiglu_joined_mu);
                    if (swiglu_joined_cfg == null or !std.meta.eql(swiglu_joined_key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, sh.len, dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @divTrunc(ni + 255, 256) * 256, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "F", f));
                        if (swiglu_joined_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                        swiglu_joined_cfg = config;
                        swiglu_joined_key = key;
                    }
                    if (swiglu_joined_kernel == null) {
                        swiglu_joined_kernel = try makeMetalKernel(
                            "mlxserve_swiglu_joined",
                            &.{ "both", "sigtab", "N_size" },
                            &.{"y"},
                            SWIGLU_JOINED_SOURCE,
                            "",
                            true,
                        );
                    }
                    const ins = [_]mlx.mlx_array{ both, sigtab, ni_arr };
                    const v = mlx.mlx_vector_array_new_data(&ins, ins.len);
                    defer _ = mlx.mlx_vector_array_free(v);
                    var o = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(o);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, swiglu_joined_kernel.?, v, swiglu_joined_cfg.?, s));
                    var y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
                    return y;
                }
            };
        };

        // ── 5. moe ───────────────────────────────────────────────────────────

        pub const moe = struct {
            pub const decode = raw_blocks.moe.decode;
            pub const down_reduce = raw_blocks.moe.down_reduce;
            pub const expert_sum = raw_blocks.moe.expert_sum;
            pub const experts = raw_blocks.moe.experts;
            pub const gather_qmv = raw_blocks.moe.gather_qmv;
            pub const gather_qmv_rows = raw_blocks.moe.gather_qmv_rows;
            pub const moe_affine4 = raw_blocks.moe.moe_affine4;
            pub const moe_fp4 = raw_blocks.moe.moe_fp4;
            pub const routing = raw_blocks.moe.routing;
            pub const verify_kernels = raw_blocks.moe.verify_kernels;
            pub const weights = raw_blocks.moe.weights;

            pub const router_kernel = struct {
                const raw_rk = raw_blocks.moe.router_kernel;
                const MoeRouting = raw_blocks.moe.routing.MoeRouting;

                pub const RouterMode = raw_rk.RouterMode;
                pub const ROUTER_SOURCES = raw_rk.ROUTER_SOURCES;
                pub const ShapeKey = raw_rk.ShapeKey;
                pub const RouterGate = raw_rk.RouterGate;
                pub const moeRouterThreadGroup = raw_rk.moeRouterThreadGroup;
                pub const moeRouterFusedEnabled = raw_rk.moeRouterFusedEnabled;

                const ROUTER_MAX_EXPERTS: c_int = 2048;
                const ROUTER_NAMES = [5][*:0]const u8{
                    "mlxserve_moe_router_softmax",
                    "mlxserve_moe_router_sigmoid",
                    "mlxserve_moe_router_sigmoid_grouped",
                    "mlxserve_moe_router_softmax_gate",
                    "mlxserve_moe_router_logit_bias",
                };

                const RouterCfgKey = struct {
                    shape: ShapeKey,
                    k: c_int,
                    out_dtype: mlx.mlx_dtype,
                    norm: bool,
                    scale: f32,
                    n_group: c_int = 0,
                    topk_group: c_int = 0,
                    gate_k: c_int = 0,
                };
                const RouterCfgSlot = struct {
                    cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null },
                    key: RouterCfgKey = std.mem.zeroes(RouterCfgKey),
                };

                var router_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var router_kernels: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
                var router_cfg_cache: [5]RouterCfgSlot = .{ .{}, .{}, .{}, .{}, .{} };
                var moe_router_engaged: bool = false;

                /// Caller must hold `router_mu`.
                fn getMoeRouterKernel(mode: RouterMode) !mlx.mlx_fast_metal_kernel {
                    const mi: usize = @intFromEnum(mode);
                    if (router_kernels[mi]) |kern| return kern;
                    const softmax_inputs = [_][*:0]const u8{"logits"};
                    const gate_inputs = [_][*:0]const u8{ "logits", "gx", "gw" };
                    const sigmoid_inputs = [_][*:0]const u8{ "logits", "bias", "scale" };
                    const input_names: []const [*:0]const u8 = switch (mode) {
                        .softmax => &softmax_inputs,
                        .softmax_gate => &gate_inputs,
                        .sigmoid_bias, .sigmoid_bias_grouped, .logit_bias => &sigmoid_inputs,
                    };
                    const plain_outputs = [_][*:0]const u8{ "inds", "scores" };
                    const gate_outputs = [_][*:0]const u8{ "inds", "scores", "glogit" };
                    const output_names: []const [*:0]const u8 = if (mode == .softmax_gate) &gate_outputs else &plain_outputs;
                    const kern = try makeMetalKernel(
                        ROUTER_NAMES[mi],
                        input_names,
                        output_names,
                        ROUTER_SOURCES[mi],
                        "",
                        true,
                    );
                    router_kernels[mi] = kern;
                    return kern;
                }

                pub fn moeRouterTopK(
                    s: mlx.mlx_stream,
                    logits: mlx.mlx_array,
                    bias: mlx.mlx_array,
                    k: c_int,
                    mode_in: RouterMode,
                    route_norm: bool,
                    route_scale: f32,
                    out_dtype: mlx.mlx_dtype,
                    n_group: c_int,
                    topk_group: c_int,
                    gate: ?RouterGate,
                ) !?MoeRouting {
                    if (!isZeroMlx()) return raw_rk.moeRouterTopK(s, logits, bias, k, mode_in, route_norm, route_scale, out_dtype, n_group, topk_group, gate);
                    if (!moeRouterFusedEnabled() or !mlx.streamIsGpu(s)) return null;
                    const mode: RouterMode = if (gate != null and mode_in == .softmax) .softmax_gate else mode_in;
                    const sigmoid_mode = mode == .sigmoid_bias or mode == .sigmoid_bias_grouped or mode == .logit_bias;
                    const lsh = mlx.getShape(logits);
                    if (lsh.len < 1 or lsh.len > 4) return null;
                    const num_experts = lsh[lsh.len - 1];
                    if (num_experts < k or num_experts > ROUTER_MAX_EXPERTS) return null;
                    if (k < 1 or k > 32) return null;
                    const ldt = mlx.mlx_array_dtype(logits);
                    if (ldt != .bfloat16 and ldt != .float16 and ldt != .float32) return null;
                    if (sigmoid_mode and bias.ctx == null) return null;
                    if (mode == .sigmoid_bias_grouped) {
                        if (n_group <= 1 or n_group > 32) return null;
                        if (topk_group <= 0 or topk_group > n_group) return null;
                        if (@rem(num_experts, n_group) != 0) return null;
                        if (@divExact(num_experts, n_group) < 2) return null;
                    }

                    var rows: c_int = 1;
                    for (lsh[0 .. lsh.len - 1]) |d| rows *= d;
                    if (rows < 1) return null;

                    var gate_k: c_int = 0;
                    if (gate) |gt| {
                        const wn = mlx.mlx_array_size(gt.w);
                        if (wn == 0 or wn > 65536 or mlx.mlx_array_size(gt.x) != @as(usize, @intCast(rows)) * wn) return null;
                        const xd = mlx.mlx_array_dtype(gt.x);
                        const wd = mlx.mlx_array_dtype(gt.w);
                        if ((xd != .bfloat16 and xd != .float16) or (wd != .bfloat16 and wd != .float16)) return null;
                        gate_k = @intCast(wn);
                    }

                    const tg = moeRouterThreadGroup(num_experts);
                    if (mode == .softmax_gate and tg < 64) {
                        return moeRouterTopK(s, logits, bias, k, .softmax, route_norm, route_scale, out_dtype, n_group, topk_group, null);
                    }

                    const key = RouterCfgKey{
                        .shape = ShapeKey.from(lsh),
                        .k = k,
                        .out_dtype = out_dtype,
                        .norm = route_norm,
                        .scale = route_scale,
                        .n_group = n_group,
                        .topk_group = topk_group,
                        .gate_k = gate_k,
                    };
                    const scale_arr: mlx.mlx_array = if (sigmoid_mode) mlx.mlx_array_new_float(route_scale) else .{ .ctx = null };
                    defer if (scale_arr.ctx != null) {
                        _ = mlx.mlx_array_free(scale_arr);
                    };

                    // Lock AFTER the recursive softmax fallback above to prevent self-deadlock.
                    _ = std.c.pthread_mutex_lock(&router_mu);
                    defer _ = std.c.pthread_mutex_unlock(&router_mu);
                    const slot = &router_cfg_cache[@intFromEnum(mode)];
                    if (slot.cfg.ctx == null or !std.meta.eql(slot.key, key)) {
                        const config = mlx.mlx_fast_metal_kernel_config_new();
                        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
                        var out_shape: [4]c_int = undefined;
                        for (lsh[0 .. lsh.len - 1], 0..) |d, i| out_shape[i] = d;
                        out_shape[lsh.len - 1] = k;
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, lsh.len, .uint32));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, lsh.len, out_dtype));
                        if (mode == .softmax_gate) {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{rows}, 1, out_dtype));
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GK", gate_k));
                        }
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, tg, rows, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "TOUT", out_dtype));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NE", num_experts));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NK", k));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TG", tg));
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NORM", @intFromBool(route_norm)));
                        if (mode == .sigmoid_bias_grouped) {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NG", n_group));
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GSZ", @divExact(num_experts, n_group)));
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TOPKG", topk_group));
                        }
                        if (slot.cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(slot.cfg);
                        slot.* = .{ .cfg = config, .key = key };
                    }

                    const softmax_inputs = [_]mlx.mlx_array{logits};
                    const gate_inputs = [_]mlx.mlx_array{
                        logits,
                        if (gate) |gt| gt.x else logits,
                        if (gate) |gt| gt.w else logits,
                    };
                    const sigmoid_inputs = [_]mlx.mlx_array{ logits, bias, scale_arr };
                    const inputs_arr: []const mlx.mlx_array = switch (mode) {
                        .softmax => &softmax_inputs,
                        .softmax_gate => &gate_inputs,
                        .sigmoid_bias, .sigmoid_bias_grouped, .logit_bias => &sigmoid_inputs,
                    };
                    const inputs_vec = mlx.mlx_vector_array_new_data(inputs_arr.ptr, inputs_arr.len);
                    defer _ = mlx.mlx_vector_array_free(inputs_vec);

                    const kern = try getMoeRouterKernel(mode);
                    var outputs_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outputs_vec);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kern, inputs_vec, slot.cfg, s));
                    if (mlx.mlx_vector_array_size(outputs_vec) != (if (mode == .softmax_gate) @as(usize, 3) else 2)) {
                        return error.MetalKernelBadOutputCount;
                    }

                    var inds = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(inds);
                    try mlx.check(mlx.mlx_vector_array_get(&inds, outputs_vec, 0));
                    var scores = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(scores);
                    try mlx.check(mlx.mlx_vector_array_get(&scores, outputs_vec, 1));
                    var gate_logit = mlx.mlx_array{ .ctx = null };
                    errdefer if (gate_logit.ctx != null) {
                        _ = mlx.mlx_array_free(gate_logit);
                    };
                    if (mode == .softmax_gate) {
                        gate_logit = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_vector_array_get(&gate_logit, outputs_vec, 2));
                    }

                    if (!moe_router_engaged) {
                        moe_router_engaged = true;
                        log.info("[moe] native fused router kernel engaged: mode={s} E={d} K={d} tg={d}\n", .{ @tagName(mode), num_experts, k, tg });
                    }
                    return .{ .inds = inds, .norm_scores = scores, .gate_logit = gate_logit };
                }
            };

            pub const gather_qmm_nax = struct {
                const raw_gq = raw_blocks.moe.gather_qmm_nax;

                pub const Plan = raw_gq.Plan;
                pub const plan = raw_gq.plan;

                /// Own `Tiles` type so `.deinit()` ALWAYS frees through our wrapped `mlx`
                /// (safe for both native Quicksilver `*ArrayBox` and legacy MLX handles).
                pub const Tiles = struct {
                    tiles: mlx.mlx_array,
                    count: mlx.mlx_array,
                    max_tiles: c_int,

                    pub fn deinit(self: Tiles) void {
                        _ = mlx.mlx_array_free(self.tiles);
                        _ = mlx.mlx_array_free(self.count);
                    }
                };

                const SCAN_SOURCE = kernelSource("kernels/moe/gather_qmm_nax_scan.metal");
                const SCAN_HEADER = kernelSource("kernels/moe/gather_qmm_nax_header.metal");
                var scan_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var scan_kernel: ?mlx.mlx_fast_metal_kernel = null;

                pub fn scanTiles(idx: mlx.mlx_array, m: c_int, e: c_int, bm: c_int, s: mlx.mlx_stream) !Tiles {
                    if (!isZeroMlx()) {
                        const rt = try raw_gq.scanTiles(idx, m, e, bm, s);
                        return .{ .tiles = rt.tiles, .count = rt.count, .max_tiles = rt.max_tiles };
                    }
                    const kern = blk: {
                        _ = std.c.pthread_mutex_lock(&scan_mu);
                        defer _ = std.c.pthread_mutex_unlock(&scan_mu);
                        if (scan_kernel == null) {
                            scan_kernel = try makeMetalKernel(
                                "msv_gqmm_tile_scan",
                                &.{ "idx", "params" },
                                &.{ "tiles", "tile_count" },
                                SCAN_SOURCE,
                                SCAN_HEADER,
                                true,
                            );
                        }
                        break :blk scan_kernel.?;
                    };
                    const max_tiles = @divTrunc(m + bm - 1, bm) + @min(e, m);
                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    const tile_shape = [_]c_int{max_tiles * 4};
                    const one = [_]c_int{1};
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &tile_shape, 1, .uint32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &one, 1, .uint32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1024, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1024, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAXE", 2048));

                    const params_data = [_]c_int{ m, e, max_tiles };
                    const params = mlx.mlx_array_new_data(&params_data, &[_]c_int{3}, 1, .int32);
                    defer _ = mlx.mlx_array_free(params);
                    const inputs = [_]mlx.mlx_array{ idx, params };
                    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
                    defer _ = mlx.mlx_vector_array_free(in_vec);
                    var outs = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outs);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kern, in_vec, cfg, s));
                    if (mlx.mlx_vector_array_size(outs) != 2) return error.MetalKernelBadOutputCount;

                    var tiles_arr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(tiles_arr);
                    try mlx.check(mlx.mlx_vector_array_get(&tiles_arr, outs, 0));
                    var count_arr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(count_arr);
                    try mlx.check(mlx.mlx_vector_array_get(&count_arr, outs, 1));
                    return .{ .tiles = tiles_arr, .count = count_arr, .max_tiles = max_tiles };
                }
            };
        };

        // ── 6. hc ────────────────────────────────────────────────────────────

        pub const hc = struct {
            pub const hc_decode2 = raw_blocks.hc.hc_decode2;

            pub const hc_prefill = struct {
                const raw_hcp = raw_blocks.hc.hc_prefill;

                pub const max_seq = raw_hcp.max_seq;
                pub const Pending = raw_hcp.Pending;

                /// Own `Norm` type so `.deinit()` ALWAYS frees through our wrapped `mlx`.
                pub const Norm = struct {
                    normalized: mlx.mlx_array,
                    raw_inject: mlx.mlx_array,
                    stream: mlx.mlx_array,

                    pub fn deinit(self: Norm) void {
                        _ = mlx.mlx_array_free(self.normalized);
                        _ = mlx.mlx_array_free(self.raw_inject);
                        _ = mlx.mlx_array_free(self.stream);
                    }
                };

                const NORM_SOURCE = kernelSource("kernels/hc/hc_prefill_norm.metal");
                const MIX_SOURCE = kernelSource("kernels/hc/hc_prefill_mix.metal");

                var hc_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
                var hc_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
                var announced: bool = false;

                fn geometry(batch: c_int, seq: c_int) bool {
                    return batch >= 1 and batch <= 2 and seq > 16 and seq <= @divTrunc(max_seq, batch);
                }

                fn getHcKernel(which: usize) !mlx.mlx_fast_metal_kernel {
                    _ = std.c.pthread_mutex_lock(&hc_mu);
                    defer _ = std.c.pthread_mutex_unlock(&hc_mu);
                    if (hc_kernels[which]) |k| return k;
                    const k = if (which == 0)
                        try makeMetalKernel(
                            "msv_hc_prefill_norm",
                            &.{ "x", "w", "eps", "wo", "wi", "iw" },
                            &.{ "normed", "stream", "raw" },
                            NORM_SOURCE,
                            "",
                            true,
                        )
                    else
                        try makeMetalKernel(
                            "msv_hc_prefill_mix",
                            &.{ "up", "normed", "sigtab", "rows" },
                            &.{"out"},
                            MIX_SOURCE,
                            "",
                            true,
                        );
                    hc_kernels[which] = k;
                    return k;
                }

                pub fn eligible(
                    batch: c_int,
                    seq: c_int,
                    hc_cnt: u32,
                    hidden: u32,
                    inject: mlx.mlx_array,
                    dtype: mlx.mlx_dtype,
                ) bool {
                    if (!isZeroMlx()) return raw_hcp.eligible(batch, seq, hc_cnt, hidden, inject, dtype);
                    return inject.ctx != null and
                        dtype == .bfloat16 and
                        mlx.mlx_array_dtype(inject) == .bfloat16 and
                        geometry(batch, seq) and
                        hc_cnt >= 1 and hc_cnt <= 8 and
                        hidden >= 128 and hidden <= 4096 and hidden % 128 == 0;
                }

                pub fn norm(
                    s: mlx.mlx_stream,
                    x: mlx.mlx_array,
                    w: mlx.mlx_array,
                    iw: mlx.mlx_array,
                    eps: mlx.mlx_array,
                    batch: c_int,
                    seq: c_int,
                    pending: ?Pending,
                ) !?Norm {
                    if (!isZeroMlx()) {
                        const r = (try raw_hcp.norm(s, x, w, iw, eps, batch, seq, pending)) orelse return null;
                        return .{ .normalized = r.normalized, .raw_inject = r.raw_inject, .stream = r.stream };
                    }
                    if (!mlx.streamIsGpu(s) or !geometry(batch, seq) or iw.ctx == null) return null;
                    const ws = mlx.getShape(w);
                    if (ws.len != 2) return null;
                    const hc_cnt = ws[0];
                    const hidden = ws[1];
                    if (hc_cnt < 1 or hc_cnt > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
                    const width = hc_cnt * hidden;
                    const expected_x: usize = @intCast(@as(i64, batch) * seq * width);
                    const expected_iw: usize = @intCast(@as(i64, width) * hc_cnt);
                    if (mlx.mlx_array_size(x) != expected_x or mlx.mlx_array_size(iw) != expected_iw) return null;
                    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16 or mlx.mlx_array_dtype(iw) != .bfloat16) return null;
                    if (pending) |p| {
                        if (mlx.mlx_array_dtype(p.out) != .bfloat16 or mlx.mlx_array_dtype(p.inj) != .bfloat16) return null;
                    }

                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    const shape = [_]c_int{ batch, seq, hc_cnt, hidden };
                    const xsh = if (pending != null) [_]c_int{ batch, seq, width } else [_]c_int{ 1, 1, 1 };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 4, .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &xsh, 3, .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, seq, hc_cnt }, 3, .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, batch * seq * @divTrunc(hidden, 4), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @divTrunc(hidden, 4), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_cnt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WR", @intFromBool(pending != null)));

                    const arrays = [_]mlx.mlx_array{
                        x,
                        w,
                        eps,
                        if (pending) |p| p.out else x,
                        if (pending) |p| p.inj else x,
                        iw,
                    };
                    const ins = mlx.mlx_vector_array_new_data(&arrays, arrays.len);
                    defer _ = mlx.mlx_vector_array_free(ins);
                    var outs = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outs);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getHcKernel(0), ins, cfg, s));

                    var normalized = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(normalized);
                    var stream_arr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(stream_arr);
                    try mlx.check(mlx.mlx_vector_array_get(&normalized, outs, 0));
                    if (pending != null) {
                        try mlx.check(mlx.mlx_vector_array_get(&stream_arr, outs, 1));
                    } else {
                        try mlx.check(mlx.mlx_array_set(&stream_arr, x));
                    }
                    var raw_inj = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(raw_inj);
                    try mlx.check(mlx.mlx_vector_array_get(&raw_inj, outs, 2));
                    if (seq >= 512) {
                        const should_announce = blk: {
                            _ = std.c.pthread_mutex_lock(&hc_mu);
                            defer _ = std.c.pthread_mutex_unlock(&hc_mu);
                            if (announced) break :blk false;
                            announced = true;
                            break :blk true;
                        };
                        if (should_announce) {
                            log.info("[hc-prefill] native engaged: S={d} B={d} pending={} fused_inject=true\n", .{ seq, batch, pending != null });
                        }
                    }
                    return .{ .normalized = normalized, .raw_inject = raw_inj, .stream = stream_arr };
                }

                pub fn mix(
                    s: mlx.mlx_stream,
                    up: mlx.mlx_array,
                    normalized: mlx.mlx_array,
                    batch: c_int,
                    seq: c_int,
                ) !?mlx.mlx_array {
                    if (!isZeroMlx()) return raw_hcp.mix(s, up, normalized, batch, seq);
                    if (!mlx.streamIsGpu(s) or !geometry(batch, seq) or mlx.mlx_array_dtype(up) != .bfloat16 or mlx.mlx_array_dtype(normalized) != .bfloat16) {
                        return null;
                    }
                    const shape4 = mlx.getShape(normalized);
                    if (shape4.len != 4) return null;
                    const hc_cnt = shape4[2];
                    const hidden = shape4[3];
                    if (hc_cnt < 1 or hc_cnt > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
                    const count: usize = @intCast(@as(i64, batch) * seq * hc_cnt * hidden);
                    if (mlx.mlx_array_size(up) != count or mlx.mlx_array_size(normalized) != count) return null;

                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    const shape = [_]c_int{ batch, seq, hidden };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 3, .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, batch * seq * hidden, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_cnt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));

                    const rows = mlx.mlx_array_new_int(batch * seq);
                    defer _ = mlx.mlx_array_free(rows);
                    const sigtab = try Self.mlp.fused_activations.sigmoidTableFor(s, .bfloat16);
                    const ins_arr = [_]mlx.mlx_array{ up, normalized, sigtab, rows };
                    const ins = mlx.mlx_vector_array_new_data(&ins_arr, ins_arr.len);
                    defer _ = mlx.mlx_vector_array_free(ins);
                    var outs = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(outs);
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getHcKernel(1), ins, cfg, s));
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
                    return out;
                }
            };
        };
    };
}

test "qwen4_hint8: native_blocks exact MLX BF16 and FP16 sigmoid table" {
    const testing = std.testing;
    // Exact 1-ULP cases observed at L=0 GDN S=30:
    // -2.125 (0xc008): MLX BF16 = 0.10645 (0x3dda), FP32->BF16 = 0.10693 (0x3ddb)
    try testing.expectEqual(@as(u16, 0x3dda), bf16SigmoidBits(0xc008));
    // -0.4921875 (0xbefc): MLX BF16 = 0.38086 (0x3ec3), FP32->BF16 = 0.37891 (0x3ec2)
    try testing.expectEqual(@as(u16, 0x3ec3), bf16SigmoidBits(0xbefc));
    // Boundary & special values
    try testing.expectEqual(@as(u16, 0x3f00), bf16SigmoidBits(0x0000)); // +0.0 -> 0.5
    try testing.expectEqual(@as(u16, 0x3f00), bf16SigmoidBits(0x8000)); // -0.0 -> 0.5
    try testing.expectEqual(@as(u16, 0x3f80), bf16SigmoidBits(0x7f80)); // +inf -> 1.0
    try testing.expectEqual(@as(u16, 0x0000), bf16SigmoidBits(0xff80)); // -inf -> 0.0
    try testing.expectEqual(@as(u16, 0x7fc0), bf16SigmoidBits(0x7fc0)); // NaN -> NaN
    // FP16 boundaries
    try testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), f16SigmoidBits(@bitCast(@as(f16, 0.0))));
    try testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), f16SigmoidBits(0x8000));
    try testing.expectEqual(@as(u16, @bitCast(@as(f16, 1.0))), f16SigmoidBits(0x7c00)); // +inf
    try testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.0))), f16SigmoidBits(0xfc00)); // -inf
    try testing.expectEqual(@as(u16, 0x7e00), f16SigmoidBits(0x7e00)); // NaN
}
