//! Weight loading for Qwen4-35B-A3B (BF16 reference and uniform HINT8 quantized packs).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const log = kit.log;
const tnx = @import("turbonax");
const cfg_mod = @import("../config.zig");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const h8m = @import("hint8_moe.zig");
const hc = @import("hc.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const ple_table = @import("ple_table.zig");
const mtp_mod = @import("mtp.zig");
const dflash2_mod = @import("dflash2.zig");
const precision_line = @import("precision_line.zig");

const Source = kit.abi.quant.Source;

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const LayerAttn = union(enum) {
    linear: gdn.GdnWeights,
    full: attn.FullAttnWeights,

    pub fn deinit(self: *LayerAttn) void {
        switch (self.*) {
            .linear => |*gw| gw.deinit(),
            .full => |*aw| aw.deinit(),
        }
    }
};

pub const Layer = struct {
    hc_attn: hc.HcWeights,
    hc_mlp: hc.HcWeights,
    ple: ?ple.PleWeights = null,
    attn: LayerAttn,
    moe: h8m.MoeWeights,

    pub fn deinit(self: *Layer) void {
        self.hc_attn.deinit();
        self.hc_mlp.deinit();
        if (self.ple) |*pw| pw.deinit();
        self.attn.deinit();
        self.moe.deinit();
    }
};

pub const LoadedModel = struct {
    allocator: std.mem.Allocator,
    config: *const cfg_mod.Config,
    s: Stream,
    embed_w: Array, // [vocab, hidden] BF16
    lm_head: LinearWeight,
    draft_lm_head_q4: ?tnx.hint8_decode.Q4G64Weight = null,
    draft_lm_head_q2: ?tnx.hint8_decode.Q2G64Weight = null,
    layers: []Layer,
    mixer: hc.HcWeights,
    ones_hidden: Array,
    ple_hash: ple_table.NgramHash,
    ple_table: ple_table.EmbeddedBf16Table,
    gdn_scratch: gdn.GdnScratch = .{},
    df2_kv_pool: dflash2_mod.Dflash2GroupKvPool = .{},
    trunk_kv_pool: attn.TrunkGroupKvPool = .{},
    mtp: ?mtp_mod.MtpWeights = null,
    dflash2: ?dflash2_mod.Dflash2Weights = null,
    resident_gpu_bytes: u64 = 0,
    ple_payload_bytes: u64 = 0,
    hint8_linear_count: u32 = 0,
    bf16_linear_count: u32 = 0,
    hint8_moe_count: u32 = 0,
    hint4l_moe_count: u32 = 0,

    pub fn deinit(self: *LoadedModel) void {
        @import("model.zig").freeCompiledDecode(self);
        kit.quicksilver_bridge.evictDirectSegCacheForModel(@intFromPtr(self));
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(self));
        mtp_mod.clearPersistentGroupsForModel(@intFromPtr(self));
        cmm.freeArr(&self.embed_w);
        self.lm_head.deinit();
        if (self.draft_lm_head_q4) |*qw| qw.deinit();
        if (self.draft_lm_head_q2) |*q2w| q2w.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.mixer.deinit();
        cmm.freeArr(&self.ones_hidden);
        if (self.s.ctx != null) _ = mlx.mlx_synchronize(self.s);
        ple.releaseGpuTableWrap(&self.ple_table);
        self.ple_table.close();
        self.gdn_scratch.deinit();
        self.df2_kv_pool.deinit();
        self.trunk_kv_pool.deinit();
        if (self.mtp) |*mw| mw.deinit();
        if (self.dflash2) |*dw| dw.deinit();
    }
};

const Reader = struct {
    src: *const Source,
    s: Stream,
    eval_list: *std.ArrayList(Array),
    hint4l_packed_src: ?*std.ArrayList(Array) = null,
    allocator: std.mem.Allocator,
    hint8_linears: u32 = 0,
    bf16_linears: u32 = 0,
    hint8_moes: u32 = 0,
    hint4l_moes: u32 = 0,

    const Borrowed = struct {
        arr: Array,
        src_arr: Array,
    };

    fn borrowWithSrc(self: *const Reader, name: []const u8) !Borrowed {
        const a = self.src.tensor(name);
        if (a.ctx == null) return .{ .arr = .{ .ctx = null }, .src_arr = .{ .ctx = null } };
        return .{ .arr = try cmm.cloneArr(.{ .ctx = a.ctx }), .src_arr = .{ .ctx = a.ctx } };
    }

    fn needWithSrc(self: *const Reader, name: []const u8) !Borrowed {
        const b = try self.borrowWithSrc(name);
        if (b.arr.ctx == null) {
            log.err("[qwen4_hint8] missing weight tensor: {s}\n", .{name});
            return error.MissingWeight;
        }
        return b;
    }

    fn borrow(self: *const Reader, name: []const u8) !Array {
        return (try self.borrowWithSrc(name)).arr;
    }

    fn need(self: *const Reader, name: []const u8) !Array {
        return (try self.needWithSrc(name)).arr;
    }

    fn track(self: *Reader, arr: Array) !void {
        if (arr.ctx != null) try self.eval_list.append(self.allocator, arr);
    }

    fn loadLinear(self: *Reader, base: []const u8, scale_mul: ?f32) !LinearWeight {
        return self.loadLinearWithLayout(base, scale_mul, true);
    }

    fn loadLinearWithLayout(self: *Reader, base: []const u8, scale_mul: ?f32, allow_col_major: bool) !LinearWeight {
        var nb: [320]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const w = try self.need(w_name);
        const dt = mlx.mlx_array_dtype(w);
        if (dt == .int8) {
            errdefer _ = mlx.mlx_array_free(w);
            var sb: [320]u8 = undefined;
            const s_name = try std.fmt.bufPrint(&sb, "{s}.scales", .{base});
            var sc = try self.need(s_name);
            errdefer _ = mlx.mlx_array_free(sc);
            if (mlx.mlx_array_dtype(sc) != .float32) {
                var sc32 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&sc32, sc, .float32, self.s));
                _ = mlx.mlx_array_free(sc);
                sc = sc32;
            }
            if (scale_mul) |mul| {
                const mv = mlx.mlx_array_new_float(mul);
                defer _ = mlx.mlx_array_free(mv);
                var scaled = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_multiply(&scaled, sc, mv, self.s));
                _ = mlx.mlx_array_free(sc);
                sc = scaled;
            }
            const wsh = mlx.getShape(w);
            if (wsh.len != 2) return error.InvalidHint8Shape;
            const rows: u32 = @intCast(wsh[0]);
            const cols: u32 = @intCast(wsh[1]);
            const fmt = tnx.hint8Format(cols) orelse return error.InvalidHint8Shape;
            try self.track(w);
            try self.track(sc);
            self.hint8_linears += 1;
            return .{ .hint8 = .{ .q = w, .s = sc, .fmt = fmt, .rows = rows, .cols = cols } };
        }

        defer _ = mlx.mlx_array_free(w);
        var w_use = try cmm.cloneArr(w);
        defer _ = mlx.mlx_array_free(w_use);
        if (dt != .bfloat16) {
            var bf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&bf, w_use, .bfloat16, self.s));
            _ = mlx.mlx_array_free(w_use);
            w_use = bf;
        }
        if (scale_mul) |mul| {
            var f32_w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32_w);
            try mlx.check(mlx.mlx_astype(&f32_w, w_use, .float32, self.s));
            const mv = mlx.mlx_array_new_float(mul);
            defer _ = mlx.mlx_array_free(mv);
            var scaled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_multiply(&scaled, f32_w, mv, self.s));
            var scaled_bf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&scaled_bf, scaled, .bfloat16, self.s));
            _ = mlx.mlx_array_free(w_use);
            w_use = scaled_bf;
        }
        var wt_c = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(wt_c);
        {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, w_use, self.s));
            try mlx.check(mlx.mlx_contiguous(&wt_c, wt, allow_col_major, self.s));
        }
        try self.track(wt_c);
        self.bf16_linears += 1;
        return .{ .bf16 = wt_c };
    }

    fn loadNorm(self: *Reader, full: []const u8, add_delta: bool, reshape_2d: ?[2]c_int) !Array {
        const raw = try self.need(full);
        defer _ = mlx.mlx_array_free(raw);
        var cur = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cur);
        if (add_delta) {
            var f32_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32_a);
            try mlx.check(mlx.mlx_astype(&f32_a, raw, .float32, self.s));
            const one = mlx.mlx_array_new_float(1.0);
            defer _ = mlx.mlx_array_free(one);
            var shifted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(shifted);
            try mlx.check(mlx.mlx_add(&shifted, f32_a, one, self.s));
            try mlx.check(mlx.mlx_astype(&cur, shifted, .bfloat16, self.s));
        } else if (mlx.mlx_array_dtype(raw) == .bfloat16) {
            try mlx.check(mlx.mlx_array_set(&cur, raw));
        } else {
            try mlx.check(mlx.mlx_astype(&cur, raw, .bfloat16, self.s));
        }
        if (reshape_2d) |sh2| {
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, cur, &sh2, 2, self.s));
            _ = mlx.mlx_array_free(cur);
            cur = r;
        }
        try self.track(cur);
        return cur;
    }

    fn loadRaw(self: *Reader, full: []const u8) !Array {
        const raw = try self.need(full);
        try self.track(raw);
        return raw;
    }

    fn loadRawBf16(self: *Reader, full: []const u8) !Array {
        const raw = try self.need(full);
        if (mlx.mlx_array_dtype(raw) == .bfloat16) {
            try self.track(raw);
            return raw;
        }
        defer _ = mlx.mlx_array_free(raw);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, raw, .bfloat16, self.s));
        try self.track(out);
        return out;
    }

    fn loadConv1d(self: *Reader, full: []const u8) !Array {
        const raw = try self.need(full);
        defer _ = mlx.mlx_array_free(raw);
        var bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bf);
        if (mlx.mlx_array_dtype(raw) == .bfloat16) {
            try mlx.check(mlx.mlx_array_set(&bf, raw));
        } else {
            try mlx.check(mlx.mlx_astype(&bf, raw, .bfloat16, self.s));
        }
        const sh = mlx.getShape(bf);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        if (sh.len == 3 and sh[1] == 1 and sh[2] > 1) {
            var tr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tr);
            try mlx.check(mlx.mlx_transpose_axes(&tr, bf, &[_]c_int{ 0, 2, 1 }, 3, self.s));
            try mlx.check(mlx.mlx_contiguous(&out, tr, true, self.s));
        } else {
            try mlx.check(mlx.mlx_array_set(&out, bf));
        }
        try self.track(out);
        return out;
    }

    fn loadHc(self: *Reader, base: []const u8, with_inject: bool, c: *const cfg_mod.Config) !hc.HcWeights {
        var nb: [320]u8 = undefined;
        const delta = c.norm_convention == .delta;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(c.hc_count));
        const hc_sh = [2]c_int{ @intCast(c.hc_count), @intCast(c.hidden_size) };
        var out_owned = false;
        const norm_w = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}), delta, hc_sh);
        errdefer if (!out_owned) {
            _ = mlx.mlx_array_free(norm_w);
        };
        var down = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}), inv_hc);
        errdefer if (!out_owned) down.deinit();
        var up = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}), null);
        errdefer if (!out_owned) up.deinit();
        // `block_inject_weight` (`[hc*hidden, hc]`) is consumed exclusively by TurboNAX HC custom
        // Metal kernels (`ensure_row_contiguous = true`); materialize row-major ONCE at model load
        // instead of re-transposing via 80x `qs_copy_strided_2d_u16` on every forward pass (0-ULP exact).
        const inject: ?LinearWeight = if (with_inject)
            try self.loadLinearWithLayout(try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base}), inv_hc, false)
        else
            null;
        var out = hc.HcWeights{ .norm_w = norm_w, .down = down, .up = up, .inject = inject };
        out_owned = true;
        errdefer out.deinit();
        try hc.prepareUpJhs(&out, c.hc_count, c.hidden_size, self.s);
        try self.track(out.up_jhs_q);
        try self.track(out.up_jhs_s);
        return out;
    }

    fn loadPle(self: *Reader, base: []const u8, c: *const cfg_mod.Config) !ple.PleWeights {
        var nb: [320]u8 = undefined;
        const delta = c.norm_convention == .delta;
        const hc_sh: [2]c_int = .{ @intCast(c.hc_count), @intCast(c.hidden_size) };
        var key_proj = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.ple.key_proj", .{base}), null);
        errdefer key_proj.deinit();
        var value_proj = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.ple.value_proj", .{base}), null);
        errdefer value_proj.deinit();
        const norm_key = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.ple.norm_key.weight", .{base}), delta, hc_sh);
        errdefer _ = mlx.mlx_array_free(norm_key);
        const norm_query = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.ple.norm_query.weight", .{base}), delta, hc_sh);
        errdefer _ = mlx.mlx_array_free(norm_query);
        const norm_conv = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.ple.norm_conv.weight", .{base}), delta, hc_sh);
        errdefer _ = mlx.mlx_array_free(norm_conv);
        const conv_w = try self.loadConv1d(try std.fmt.bufPrint(&nb, "{s}.ple.conv1d.weight", .{base}));
        return .{
            .key_proj = key_proj,
            .value_proj = value_proj,
            .norm_key = norm_key,
            .norm_query = norm_query,
            .norm_conv = norm_conv,
            .conv_w = conv_w,
        };
    }

    fn loadExperts(self: *Reader, base: []const u8, c: *const cfg_mod.Config) !h8m.RoutedExperts {
        var nb: [320]u8 = undefined;
        // Support both `.weight` (HINT8 pack) and unsuffixed raw HF `experts.{gate_up,down}_proj`.
        const gu_w = try self.borrowWithSrc(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.weight", .{base}));
        const gu_b = if (gu_w.arr.ctx != null) gu_w else try self.needWithSrc(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{base}));
        const gu = gu_b.arr;
        var gu_alive = true;
        errdefer if (gu_alive) {
            _ = mlx.mlx_array_free(gu);
        };

        const dn_w = try self.borrowWithSrc(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.weight", .{base}));
        const dn_b = if (dn_w.arr.ctx != null) dn_w else try self.needWithSrc(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{base}));
        const dn = dn_b.arr;
        var dn_alive = true;
        errdefer if (dn_alive) {
            _ = mlx.mlx_array_free(dn);
        };

        if (mlx.mlx_array_dtype(gu) == .uint8) {
            const gu_m_b = try self.needWithSrc(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.mscales", .{base}));
            const gu_m = gu_m_b.arr;
            errdefer _ = mlx.mlx_array_free(gu_m);
            const gu_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(gu_s);
            const dn_m_b = try self.needWithSrc(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.mscales", .{base}));
            const dn_m = dn_m_b.arr;
            errdefer _ = mlx.mlx_array_free(dn_m);
            const dn_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(dn_s);

            const group_size = try h8m.validateHint4lExperts(gu, gu_m, gu_s, dn, dn_m, dn_s, c.num_experts, c.hidden_size, c.moe_intermediate_size);
            try self.track(gu);
            try self.track(gu_m);
            try self.track(gu_s);
            try self.track(dn);
            try self.track(dn_m);
            try self.track(dn_s);
            if (self.hint4l_packed_src) |list| {
                try list.appendSlice(self.allocator, &.{ gu_b.src_arr, gu_m_b.src_arr, dn_b.src_arr, dn_m_b.src_arr });
            }
            const routed = try h8m.hint4lRouted(gu, gu_m, gu_s, dn, dn_m, dn_s, group_size, self.s);
            if (routed.hint4l.one_exp) |ov| {
                try self.track(ov.gu_v);
                try self.track(ov.gum_v);
                try self.track(ov.gus_v);
                try self.track(ov.dn_v);
                try self.track(ov.dnm_v);
                try self.track(ov.dns_v);
            }
            self.hint4l_moes += 1;
            return routed;
        }

        if (mlx.mlx_array_dtype(gu) == .int8) {
            const gu_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(gu_s);
            const dn_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(dn_s);

            const gsh = mlx.getShape(gu);
            const dsh = mlx.getShape(dn);
            if (gsh.len != 3 or dsh.len != 3) return error.InvalidMoeShape;
            if (gsh[0] != @as(c_int, @intCast(c.num_experts)) or dsh[0] != gsh[0]) return error.InvalidMoeShape;

            try self.track(gu);
            try self.track(gu_s);
            try self.track(dn);
            try self.track(dn_s);
            const routed = try h8m.hint8Routed(gu, gu_s, dn, dn_s, self.s);
            if (routed.hint8.one_exp) |ov| {
                try self.track(ov.gu_v);
                try self.track(ov.gus_v);
                try self.track(ov.dn_v);
                try self.track(ov.dns_v);
            }
            self.hint8_moes += 1;
            return routed;
        }

        var gu_nk = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gu_nk);
        try mlx.check(mlx.mlx_contiguous(&gu_nk, gu, false, self.s));
        _ = mlx.mlx_array_free(gu);
        gu_alive = false;
        var dn_nk = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(dn_nk);
        try mlx.check(mlx.mlx_contiguous(&dn_nk, dn, false, self.s));
        _ = mlx.mlx_array_free(dn);
        dn_alive = false;
        try self.track(gu_nk);
        try self.track(dn_nk);
        return .{ .bf16 = .{ .gate_up_nk = gu_nk, .down_nk = dn_nk } };
    }

    fn loadMoe(self: *Reader, base: []const u8, c: *const cfg_mod.Config) !h8m.MoeWeights {
        var nb: [320]u8 = undefined;
        var router = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.gate", .{base}), null);
        errdefer router.deinit();
        var routed = try self.loadExperts(base, c);
        errdefer routed.deinit();
        var sg = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj", .{base}), null);
        errdefer sg.deinit();
        var su = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj", .{base}), null);
        errdefer su.deinit();
        var sd = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj", .{base}), null);
        errdefer sd.deinit();
        var seg = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate", .{base}), null);
        errdefer seg.deinit();

        var router_q: Array = .{ .ctx = null };
        errdefer cmm.freeArr(&router_q);
        var router_s: Array = .{ .ctx = null };
        errdefer cmm.freeArr(&router_s);
        var sg_rot_f32: Array = .{ .ctx = null };
        errdefer cmm.freeArr(&sg_rot_f32);
        if (h8m.moeRouterI8Enabled() and router == .bf16 and seg == .bf16) {
            const rsh = mlx.getShape(router.bf16);
            const sgh = mlx.getShape(seg.bf16);
            if (rsh.len == 2 and sgh.len == 2 and rsh[0] == sgh[0] and sgh[1] == 1) {
                const k_dim = rsh[0];
                const e_cnt = rsh[1];
                if (k_dim >= 256 and @rem(k_dim, 256) == 0 and e_cnt >= 1 and e_cnt <= 256) {
                    var wr_t = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wr_t);
                    try mlx.check(mlx.mlx_transpose(&wr_t, router.bf16, self.s));
                    var wr_tc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wr_tc);
                    try mlx.check(mlx.mlx_contiguous(&wr_tc, wr_t, false, self.s));
                    const fmt_r: tnx.w8a8_block_f64.Format = if (tnx.hint8Format(@intCast(k_dim))) |hf|
                        if (hf.scale == .block and hf.h == 256 and hf.b == 256) hf else .{ .h = 256, .scale = .block, .b = 256 }
                    else
                        .{ .h = 256, .scale = .block, .b = 256 };
                    var qr = try tnx.quantizeI8(wr_tc, fmt_r, .w, self.s);
                    errdefer qr.deinit();

                    var wsg_t = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wsg_t);
                    try mlx.check(mlx.mlx_transpose(&wsg_t, seg.bf16, self.s));
                    var wsg_tc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wsg_tc);
                    try mlx.check(mlx.mlx_contiguous(&wsg_tc, wsg_t, false, self.s));
                    const wsg_rot_2d = try tnx.rotateHint8(wsg_tc, 256, .float32, self.s);
                    defer _ = mlx.mlx_array_free(wsg_rot_2d);
                    var wsg_rot_1d = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(wsg_rot_1d);
                    try mlx.check(mlx.mlx_reshape(&wsg_rot_1d, wsg_rot_2d, &[_]c_int{k_dim}, 1, self.s));

                    try self.track(qr.q);
                    try self.track(qr.s);
                    try self.track(wsg_rot_1d);
                    router_q = qr.q;
                    router_s = qr.s;
                    sg_rot_f32 = wsg_rot_1d;
                }
            }
        }

        return .{
            .router = router,
            .routed = routed,
            .shared_gate = sg,
            .shared_up = su,
            .shared_down = sd,
            .shared_expert_gate = seg,
            .router_q = router_q,
            .router_s = router_s,
            .sg_rot_f32 = sg_rot_f32,
        };
    }

    fn loadGdn(self: *Reader, base: []const u8) !gdn.GdnWeights {
        var nb: [320]u8 = undefined;
        var qkv = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_qkv", .{base}), null);
        errdefer qkv.deinit();
        var z = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_z", .{base}), null);
        errdefer z.deinit();
        var a = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_a", .{base}), null);
        errdefer a.deinit();
        var b = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_b", .{base}), null);
        errdefer b.deinit();
        var o = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.linear_attn.out_proj", .{base}), null);
        errdefer o.deinit();
        const cw = try self.loadConv1d(try std.fmt.bufPrint(&nb, "{s}.linear_attn.conv1d.weight", .{base}));
        errdefer _ = mlx.mlx_array_free(cw);
        const al = try self.loadRaw(try std.fmt.bufPrint(&nb, "{s}.linear_attn.A_log", .{base}));
        errdefer _ = mlx.mlx_array_free(al);
        const al_bf16 = try self.loadRawBf16(try std.fmt.bufPrint(&nb, "{s}.linear_attn.A_log", .{base}));
        errdefer _ = mlx.mlx_array_free(al_bf16);
        const dtb = try self.loadRawBf16(try std.fmt.bufPrint(&nb, "{s}.linear_attn.dt_bias", .{base}));
        errdefer _ = mlx.mlx_array_free(dtb);
        // linear_attn.norm.weight uses plain 1.0 convention on Qwen4 (NOT delta +1).
        const nw = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.linear_attn.norm.weight", .{base}), false, null);
        return .{
            .in_proj_qkv = qkv,
            .in_proj_z = z,
            .in_proj_a = a,
            .in_proj_b = b,
            .out_proj = o,
            .conv1d_w = cw,
            .a_log = al,
            .a_log_bf16 = al_bf16,
            .dt_bias = dtb,
            .norm_w = nw,
        };
    }

    fn loadFullAttn(self: *Reader, base: []const u8, c: *const cfg_mod.Config) !attn.FullAttnWeights {
        var nb: [320]u8 = undefined;
        const delta = c.norm_convention == .delta;
        var q = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj", .{base}), null);
        errdefer q.deinit();
        var k = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj", .{base}), null);
        errdefer k.deinit();
        var v = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj", .{base}), null);
        errdefer v.deinit();
        var o = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj", .{base}), null);
        errdefer o.deinit();
        const qn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(qn);
        const kn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(kn);
        var iqk = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj", .{base}), null);
        errdefer iqk.deinit();
        const iqn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(iqn);
        const ikn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{base}), delta, null);
        return .{
            .q_proj = q,
            .k_proj = k,
            .v_proj = v,
            .o_proj = o,
            .q_norm = qn,
            .k_norm = kn,
            .idx_qk = iqk,
            .idx_q_norm = iqn,
            .idx_k_norm = ikn,
        };
    }
};

fn probePrefix(src: *const Source) ?[]const u8 {
    for ([_][]const u8{ "model.language_model", "language_model.model", "model" }) |pfx| {
        var nb: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&nb, "{s}.layers.0.attn_hyper_connection.hc_norm.weight", .{pfx}) catch continue;
        if (src.tensor(key).ctx != null) return pfx;
    }
    return null;
}

fn overrideHashFromCheckpoint(src: *const Source, base: []const u8, hash: *ple_table.NgramHash) !void {
    var nb: [320]u8 = undefined;
    if (src.tensor(try std.fmt.bufPrint(&nb, "{s}.ple.ple_embedding.layer_multipliers", .{base})).ctx) |p| {
        const a: Array = .{ .ctx = p };
        try mlx.check(mlx.mlx_array_eval(a));
        if (mlx.mlx_array_data_int64(a)) |ptr| {
            const n = @min(mlx.mlx_array_size(a), hash.ngram_size);
            for (0..n) |i| hash.multipliers[i] = ptr[i];
        }
    }
    if (src.tensor(try std.fmt.bufPrint(&nb, "{s}.ple.ple_embedding.ngram_heads_offsets", .{base})).ctx) |p| {
        const a: Array = .{ .ctx = p };
        try mlx.check(mlx.mlx_array_eval(a));
        if (mlx.mlx_array_data_int64(a)) |ptr| {
            const n = @min(mlx.mlx_array_size(a), hash.n_heads);
            for (0..n) |i| hash.offsets[i] = ptr[i];
        }
    }
    if (src.tensor(try std.fmt.bufPrint(&nb, "{s}.ple.ple_embedding.ngram_heads_vocab_sizes", .{base})).ctx) |p| {
        const a: Array = .{ .ctx = p };
        try mlx.check(mlx.mlx_array_eval(a));
        if (mlx.mlx_array_data_int64(a)) |ptr| {
            const n = @min(mlx.mlx_array_size(a), hash.n_heads);
            for (0..n) |i| hash.vocab[i] = ptr[i];
        }
    }
}

fn trackJoinedLinear(allocator: std.mem.Allocator, list: *std.ArrayList(Array), lw: *const LinearWeight) !void {
    switch (lw.*) {
        .bf16 => |a| try list.append(allocator, a),
        .hint8 => |hw| {
            try list.append(allocator, hw.q);
            try list.append(allocator, hw.s);
        },
        .q4 => |qw| {
            try list.append(allocator, qw.w);
            try list.append(allocator, qw.scales);
            try list.append(allocator, qw.biases);
        },
    }
}

fn joinAttnWeights(allocator: std.mem.Allocator, aw: *attn.FullAttnWeights, list: *std.ArrayList(Array), s: Stream) !void {
    const parts = [_]LinearWeight{ aw.q_proj, aw.k_proj, aw.v_proj, aw.idx_qk };
    const joined = h8l.joinWeights(allocator, &parts, s) catch return;
    errdefer {
        var j_err = joined;
        j_err.deinit();
    }
    try trackJoinedLinear(allocator, list, &joined);
    aw.joined_qkvi = joined;
}

fn joinKviWeights(allocator: std.mem.Allocator, aw: *attn.FullAttnWeights, list: *std.ArrayList(Array), s: Stream) !void {
    const parts = [_]LinearWeight{ aw.k_proj, aw.v_proj, aw.idx_qk };
    const joined = h8l.joinWeights(allocator, &parts, s) catch return;
    errdefer {
        var j_err = joined;
        j_err.deinit();
    }
    try trackJoinedLinear(allocator, list, &joined);
    aw.joined_kvi = joined;
}

fn joinGdnWeights(allocator: std.mem.Allocator, gw: *gdn.GdnWeights, list: *std.ArrayList(Array), do_qkvz: bool, do_ab: bool, s: Stream) !void {
    if (do_qkvz) {
        const parts = [_]LinearWeight{ gw.in_proj_qkv, gw.in_proj_z };
        if (h8l.joinWeights(allocator, &parts, s)) |joined| {
            var j_ok = joined;
            errdefer j_ok.deinit();
            try trackJoinedLinear(allocator, list, &j_ok);
            gw.joined_qkvz = j_ok;
        } else |_| {}
    }
    if (do_ab) {
        const parts_ab = [_]LinearWeight{ gw.in_proj_a, gw.in_proj_b };
        if (h8l.joinWeights(allocator, &parts_ab, s)) |joined_ab| {
            var jab_ok = joined_ab;
            errdefer jab_ok.deinit();
            try trackJoinedLinear(allocator, list, &jab_ok);
            gw.joined_ab = jab_ok;
        } else |_| {}
    }
}

fn joinMoeWeights(allocator: std.mem.Allocator, mw: *h8m.MoeWeights, list: *std.ArrayList(Array), s: Stream) !void {
    const parts = [_]LinearWeight{ mw.shared_gate, mw.shared_up };
    const joined = h8l.joinWeights(allocator, &parts, s) catch return;
    errdefer {
        var j_err = joined;
        j_err.deinit();
    }
    try trackJoinedLinear(allocator, list, &joined);
    mw.shared_gate_up = joined;
}

fn joinPleWeights(allocator: std.mem.Allocator, pw: *ple.PleWeights, list: *std.ArrayList(Array), s: Stream) !void {
    const parts = [_]LinearWeight{ pw.key_proj, pw.value_proj };
    const joined = h8l.joinWeights(allocator, &parts, s) catch return;
    errdefer {
        var j_err = joined;
        j_err.deinit();
    }
    try trackJoinedLinear(allocator, list, &joined);
    pw.joined_kv = joined;
}

fn maybeBuildDecodeQ4(allocator: std.mem.Allocator, list: *std.ArrayList(Array), lw: *LinearWeight, bytes_out: *u64, count_out: *u32, s: Stream) !void {
    if (lw.* != .hint8) return;
    const hw = &lw.hint8;
    if (hw.fmt.h != 256 or hw.cols < 64 or @rem(hw.cols, 64) != 0) return;
    try h8l.buildDecodeQ4(hw, s);
    if (hw.decode_q4) |dq| {
        try list.append(allocator, dq.w);
        try list.append(allocator, dq.scales);
        try list.append(allocator, dq.biases);
        bytes_out.* += dq.residentBytes();
        count_out.* += 1;
    }
}

fn releaseUnjoinedParts(layers: []Layer, mtp_w: ?*mtp_mod.MtpWeights) void {
    for (layers) |*l| {
        if (l.ple) |*pw| {
            if (pw.joined_kv != null) {
                pw.key_proj.deinit();
                pw.value_proj.deinit();
            }
        }
        switch (l.attn) {
            .linear => |*gw| {
                if (gw.joined_qkvz != null) {
                    gw.in_proj_qkv.deinit();
                    gw.in_proj_z.deinit();
                }
                if (gw.joined_ab != null) {
                    gw.in_proj_a.deinit();
                    gw.in_proj_b.deinit();
                }
            },
            .full => |*aw| {
                if (aw.joined_qkvi != null) {
                    aw.q_proj.deinit();
                    aw.k_proj.deinit();
                    aw.v_proj.deinit();
                    aw.idx_qk.deinit();
                }
            },
        }
        if (l.moe.shared_gate_up != null) {
            l.moe.shared_gate.deinit();
            l.moe.shared_up.deinit();
        }
    }
    if (mtp_w) |mw| {
        if (mw.self_attn.joined_qkvi != null) {
            mw.self_attn.q_proj.deinit();
            mw.self_attn.k_proj.deinit();
            mw.self_attn.v_proj.deinit();
            mw.self_attn.idx_qk.deinit();
        }
        if (mw.moe.shared_gate_up != null) {
            mw.moe.shared_gate.deinit();
            mw.moe.shared_up.deinit();
        }
    }
}

pub fn load(allocator: std.mem.Allocator, config: *const cfg_mod.Config, model_dir: []const u8, src: *const Source, s: Stream) !LoadedModel {
    const prefix = probePrefix(src) orelse return error.MissingWeight;
    // Every table is held in memory (ple_table.holdResident): the mode only says whether the copy is mlock'd, and a table
    // that does not fit beside the weights stops the load. Resolved before any weight loads, so a retired or unknown
    // setting refuses at once.
    const resident_raw: ?[]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_NGRAM_RESIDENT")) |p| std.mem.span(p) else null;
    const resident = ple_table.resolveResidentMode(resident_raw) catch |e| {
        if (e == error.NgramOffloadRetired) {
            log.err("[qwen4_hint8] MLX_SERVE_QWEN4_NGRAM_RESIDENT={s}: the on-disk PLE n-gram reader (offload) is retired; every table is held in memory. Unset it, or set 1 or wired\n", .{resident_raw.?});
        } else {
            log.err("[qwen4_hint8] MLX_SERVE_QWEN4_NGRAM_RESIDENT={s} is not a setting: unset, 1, auto or wired\n", .{resident_raw.?});
        }
        return e;
    };
    var eval_list: std.ArrayList(Array) = .empty;
    defer eval_list.deinit(allocator);
    var hint4l_packed_src: std.ArrayList(Array) = .empty;
    defer hint4l_packed_src.deinit(allocator);

    var r: Reader = .{ .src = src, .s = s, .eval_list = &eval_list, .hint4l_packed_src = &hint4l_packed_src, .allocator = allocator };
    var nb: [320]u8 = undefined;

    const emb_w = try r.loadRawBf16(try std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{prefix}));
    errdefer cmm.freeArr(@constCast(&emb_w));

    var lm_head = blk: {
        for ([_][]const u8{ "lm_head", "language_model.lm_head" }) |hbase| {
            var kb: [160]u8 = undefined;
            if (src.tensor(try std.fmt.bufPrint(&kb, "{s}.weight", .{hbase})).ctx != null) {
                break :blk try r.loadLinear(hbase, null);
            }
        }
        break :blk try r.loadLinear(try std.fmt.bufPrint(&nb, "{s}.lm_head", .{prefix}), null);
    };
    errdefer lm_head.deinit();

    const ple_idx = config.pleLocalLayer() orelse return error.InvalidPleLayer;
    const layers = try allocator.alloc(Layer, config.num_hidden_layers);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| l.deinit();
        allocator.free(layers);
    }

    for (0..config.num_hidden_layers) |li| {
        const base = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ prefix, li });
        var hc_nb: [320]u8 = undefined;
        var hc_attn = try r.loadHc(try std.fmt.bufPrint(&hc_nb, "{s}.layers.{d}.attn_hyper_connection", .{ prefix, li }), true, config);
        errdefer hc_attn.deinit();
        var hc_mlp = try r.loadHc(try std.fmt.bufPrint(&hc_nb, "{s}.layers.{d}.mlp_hyper_connection", .{ prefix, li }), true, config);
        errdefer hc_mlp.deinit();
        var pw: ?ple.PleWeights = if (li == ple_idx) try r.loadPle(base, config) else null;
        errdefer if (pw) |*p| p.deinit();
        var lat: LayerAttn = if (config.isFullLayer(@intCast(li)))
            .{ .full = try r.loadFullAttn(base, config) }
        else
            .{ .linear = try r.loadGdn(base) };
        errdefer lat.deinit();
        const mw = try r.loadMoe(base, config);
        layers[li] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .ple = pw, .attn = lat, .moe = mw };
        built += 1;
    }

    var mixer = try r.loadHc(try std.fmt.bufPrint(&nb, "{s}.hyper_connection_mixer", .{prefix}), false, config);
    errdefer mixer.deinit();

    const one = try cmm.scalarOf(1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(one);
    var ones_hidden = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ones_hidden);
    try mlx.check(mlx.mlx_full(&ones_hidden, &[_]c_int{@intCast(config.hidden_size)}, 1, one, .bfloat16, s));
    try r.track(ones_hidden);

    if (eval_list.items.len > 0) {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (eval_list.items) |a| _ = mlx.mlx_vector_array_append_value(ev, a);
        try mlx.check(mlx.mlx_eval(ev));
        eval_list.clearAndFree(allocator);
    }

    const draft_lm_hint8_ok = (lm_head == .hint8 and lm_head.hint8.fmt.scale == .block and @rem(lm_head.hint8.cols, 256) == 0);
    var draft_lm_head_q2: ?tnx.hint8_decode.Q2G64Weight = if (h8l.draftLmQ2Enabled() and draft_lm_hint8_ok) blk_q2: {
        var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(lm_head.hint8.q, lm_head.hint8.s, s);
        errdefer q2w.deinit();
        const evq = mlx.mlx_vector_array_new_data(&[_]Array{ q2w.q, q2w.s, q2w.b }, 3);
        defer _ = mlx.mlx_vector_array_free(evq);
        try mlx.check(mlx.mlx_eval(evq));
        log.info("[qwen4_hint8] built Q2-G64 draft lm_head ({d:.1} MB)\n", .{
            @as(f64, @floatFromInt(q2w.residentBytes())) / (1024.0 * 1024.0),
        });
        break :blk_q2 q2w;
    } else null;
    errdefer if (draft_lm_head_q2) |*q2w| q2w.deinit();

    var draft_lm_head_q4: ?tnx.hint8_decode.Q4G64Weight = if (!h8l.draftLmQ2Enabled() and h8l.draftLmQ4Enabled() and draft_lm_hint8_ok) blk_q4: {
        var qw = try tnx.hint8_decode.quantizeHint8ToQ4G64(lm_head.hint8.q, lm_head.hint8.s, s);
        errdefer qw.deinit();
        const evq = mlx.mlx_vector_array_new_data(&[_]Array{ qw.q, qw.s }, 2);
        defer _ = mlx.mlx_vector_array_free(evq);
        try mlx.check(mlx.mlx_eval(evq));
        log.info("[qwen4_hint8] built Q4-G64 draft lm_head ({d:.1} MB)\n", .{
            @as(f64, @floatFromInt(qw.residentBytes())) / (1024.0 * 1024.0),
        });
        break :blk_q4 qw;
    } else null;
    errdefer if (draft_lm_head_q4) |*qw| qw.deinit();

    var mtp_w = try mtp_mod.loadMtpWeights(allocator, config, src, s);
    errdefer if (mtp_w) |*mw| mw.deinit();

    var dflash2_w = try dflash2_mod.Dflash2Weights.loadFromEnv(allocator, s);
    errdefer if (dflash2_w) |*dw| dw.deinit();
    if (dflash2_w) |*dw| try dw.validateTrunkLayers(layers.len);

    // Join sibling weights sharing K along N, evaluate materialized buffers, then release originals.
    {
        var join_eval: std.ArrayList(Array) = .empty;
        defer join_eval.deinit(allocator);
        for (layers) |*l| {
            if (l.ple) |*pw| try joinPleWeights(allocator, pw, &join_eval, s);
            switch (l.attn) {
                .linear => |*gw| try joinGdnWeights(allocator, gw, &join_eval, true, true, s),
                .full => |*aw| try joinAttnWeights(allocator, aw, &join_eval, s),
            }
            try joinMoeWeights(allocator, &l.moe, &join_eval, s);
        }
        if (mtp_w) |*mw| {
            if (mw.self_attn.joined_qkvi == null) try joinAttnWeights(allocator, &mw.self_attn, &join_eval, s);
            if (mw.self_attn.joined_kvi == null) try joinKviWeights(allocator, &mw.self_attn, &join_eval, s);
            if (mw.moe.shared_gate_up == null) try joinMoeWeights(allocator, &mw.moe, &join_eval, s);
        }
        if (join_eval.items.len > 0) {
            const jev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(jev);
            for (join_eval.items) |a| _ = mlx.mlx_vector_array_append_value(jev, a);
            try mlx.check(mlx.mlx_eval(jev));
            releaseUnjoinedParts(layers, if (mtp_w) |*mw| mw else null);
        }
    }

    if (h8l.trunkQ4Enabled()) {
        var q4_eval: std.ArrayList(Array) = .empty;
        defer q4_eval.deinit(allocator);
        var q4_bytes: u64 = 0;
        var q4_count: u32 = 0;
        for (layers) |*l| {
            switch (l.attn) {
                .linear => |*gw| {
                    if (gw.joined_qkvz) |*jq| {
                        try maybeBuildDecodeQ4(allocator, &q4_eval, jq, &q4_bytes, &q4_count, s);
                    } else {
                        for ([_]*LinearWeight{ &gw.in_proj_qkv, &gw.in_proj_z }) |pt| {
                            try maybeBuildDecodeQ4(allocator, &q4_eval, pt, &q4_bytes, &q4_count, s);
                        }
                    }
                    try maybeBuildDecodeQ4(allocator, &q4_eval, &gw.out_proj, &q4_bytes, &q4_count, s);
                },
                .full => |*aw| {
                    if (aw.joined_qkvi) |*jq| {
                        try maybeBuildDecodeQ4(allocator, &q4_eval, jq, &q4_bytes, &q4_count, s);
                    } else {
                        for ([_]*LinearWeight{ &aw.q_proj, &aw.k_proj, &aw.v_proj, &aw.idx_qk }) |pt| {
                            try maybeBuildDecodeQ4(allocator, &q4_eval, pt, &q4_bytes, &q4_count, s);
                        }
                    }
                    try maybeBuildDecodeQ4(allocator, &q4_eval, &aw.o_proj, &q4_bytes, &q4_count, s);
                },
            }
            if (l.moe.shared_gate_up) |*sgu| {
                try maybeBuildDecodeQ4(allocator, &q4_eval, sgu, &q4_bytes, &q4_count, s);
            } else {
                for ([_]*LinearWeight{ &l.moe.shared_gate, &l.moe.shared_up }) |pt| {
                    try maybeBuildDecodeQ4(allocator, &q4_eval, pt, &q4_bytes, &q4_count, s);
                }
            }
            try maybeBuildDecodeQ4(allocator, &q4_eval, &l.moe.shared_down, &q4_bytes, &q4_count, s);

            if (q4_eval.items.len > 0) {
                const qev = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(qev);
                for (q4_eval.items) |a| _ = mlx.mlx_vector_array_append_value(qev, a);
                try mlx.check(mlx.mlx_eval(qev));
                q4_eval.clearRetainingCapacity();
            }
        }
        if (q4_count > 0) {
            log.info("[qwen4_hint8] built Hadamard-rotated Q4-G64 decode weights: {d} trunk linears ({d:.1} MB)\n", .{
                q4_count,
                @as(f64, @floatFromInt(q4_bytes)) / (1024.0 * 1024.0),
            });
        }
    }

    const mtp_hint4l_moes: u32 = if (mtp_w) |mw| mw.hint4l_moes else 0;
    if ((r.hint4l_moes > 0 or mtp_hint4l_moes > 0) and h8m.h4lI8CacheMode() == .eager) {
        // Release the Source's handles to packed 4-bit expert arrays so batch-by-batch freeing
        // inside warmHint4lI8Cache drops refcounts to 0 immediately instead of pinning ~17.3 GiB.
        if (h8m.shouldReclaimHint4lPacked()) {
            for (hint4l_packed_src.items) |sa| {
                _ = src.releaseTensor(.{ .ctx = sa.ctx });
            }
            hint4l_packed_src.clearAndFree(allocator);
        }
        var routed: std.ArrayList(*h8m.RoutedExperts) = .empty;
        defer routed.deinit(allocator);
        for (layers) |*layer| try routed.append(allocator, &layer.moe.routed);
        if (mtp_w) |*mw| try routed.append(allocator, &mw.moe.routed);
        try h8m.warmHint4lI8Cache(routed.items, config, s);
    }

    var hash = try ple_table.NgramHash.init(config.vocab_size, config.ngram_size, config.heads_per_ngram, config.ngram_vocab_base, config.ngram_vocab_divisor, config.ngram_seed, 0, config.ngram_eos);
    try overrideHashFromCheckpoint(src, try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ prefix, ple_idx }), &hash);

    // Where the table is (ple_table.resolveTableDir): MLX_SERVE_QWEN4_NGRAM_TABLE, the pack itself, or the directory the
    // pack's ple_ngram_table names next to it; a table outside the pack must be the format (and digest) the pack expects.
    const env_table: ?[]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_NGRAM_TABLE")) |p| std.mem.span(p) else null;
    var table_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ext = &config.ple_ngram_table;
    const table_loc = ple_table.resolveTableDir(allocator, &table_dir_buf, model_dir, env_table, ext) catch |e| {
        if (e == error.NgramTableNotFound) {
            if (ext.present) {
                log.err("[qwen4_hint8] this pack's PLE n-gram table is the repo {s}: download it as {s}/ next to the pack (or set MLX_SERVE_QWEN4_NGRAM_TABLE=<its directory>); not found beside {s}\n", .{ ext.repo(), ext.dir(), model_dir });
            } else {
                log.err("[qwen4_hint8] {s} holds no PLE n-gram table and names none: set MLX_SERVE_QWEN4_NGRAM_TABLE=<the table directory>\n", .{model_dir});
            }
        }
        return e;
    };
    ple_table.checkTableDir(allocator, table_loc, config.ple_ngram_format, ext) catch |e| {
        log.err("[qwen4_hint8] the PLE n-gram table at {s} ({s}) is not the one this pack expects ({s}{s}{s}): {s}\n", .{
            table_loc.dir, @tagName(table_loc.kind), config.ple_ngram_format.label(), if (ext.present) ", sha256 " else "", if (ext.present) ext.sha256[0..16] else "", @errorName(e),
        });
        return e;
    };
    log.info("[qwen4_hint8] PLE n-gram table: {s} at {s} ({s})\n", .{ @tagName(table_loc.kind), table_loc.dir, config.ple_ngram_format.label() });

    var table = try ple_table.EmbeddedBf16Table.open(allocator, table_loc.dir, ple_idx, config.split_ngram_parts, config.ple_ngram_format);
    errdefer table.close();

    var gpu_bytes: u64 = cmm.arrayNbytes(emb_w);
    gpu_bytes += lm_head.residentBytes();
    if (draft_lm_head_q4) |*qw| gpu_bytes += qw.residentBytes();
    if (draft_lm_head_q2) |*q2w| gpu_bytes += q2w.residentBytes();
    for (layers) |*l| {
        gpu_bytes += l.moe.residentBytes();
        if (l.ple) |*pw| {
            gpu_bytes += if (pw.joined_kv) |*jkv| jkv.residentBytes() else pw.key_proj.residentBytes() + pw.value_proj.residentBytes();
            gpu_bytes += cmm.arrayNbytes(pw.conv_w);
        }
        gpu_bytes += l.hc_attn.down.residentBytes() + l.hc_attn.up.residentBytes();
        if (l.hc_attn.inject) |*inj| gpu_bytes += inj.residentBytes();
        gpu_bytes += l.hc_mlp.down.residentBytes() + l.hc_mlp.up.residentBytes();
        if (l.hc_mlp.inject) |*inj| gpu_bytes += inj.residentBytes();
        switch (l.attn) {
            .linear => |*gw| {
                gpu_bytes += if (gw.joined_qkvz) |*jq| jq.residentBytes() else gw.in_proj_qkv.residentBytes() + gw.in_proj_z.residentBytes();
                gpu_bytes += if (gw.joined_ab) |*jab| jab.residentBytes() else gw.in_proj_a.residentBytes() + gw.in_proj_b.residentBytes();
                gpu_bytes += gw.out_proj.residentBytes();
            },
            .full => |*aw| {
                gpu_bytes += if (aw.joined_qkvi) |*jq| jq.residentBytes() else aw.q_proj.residentBytes() + aw.k_proj.residentBytes() + aw.v_proj.residentBytes() + aw.idx_qk.residentBytes();
                gpu_bytes += aw.o_proj.residentBytes();
            },
        }
    }
    if (mtp_w) |*mw| gpu_bytes += mw.residentBytes();
    if (dflash2_w) |*dw| gpu_bytes += dw.residentBytes();

    const resident_mode = resident.mode;
    // "(default)" or "(MLX_SERVE_QWEN4_NGRAM_RESIDENT=<value>)": where the mode came from.
    const mode_src: [2][]const u8 = if (resident.from_env) .{ "MLX_SERVE_QWEN4_NGRAM_RESIDENT=", resident_raw.? } else .{ "default", "" };
    const total_ram = ple_table.totalRamBytes();
    const gib = 1024.0 * 1024.0 * 1024.0;
    const ple_gib = @as(f64, @floatFromInt(table.payload_bytes)) / gib;
    var ts0: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts0);
    const t0_ms = @as(i64, @intCast(ts0.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts0.nsec)), 1_000_000);
    table.holdResident(resident_mode, gpu_bytes, total_ram) catch |e| {
        if (e == error.NgramTableDoesNotFit) {
            const four_bit = table.format != .bf16;
            log.err("[qwen4_hint8] the PLE n-gram table ({s}, {d:.2} GiB) does not fit beside {d:.2} GiB of weights in 7/8 of {d:.2} GiB RAM; every table is held in memory. {s}{s}{s}\n", .{
                table.format.label(),
                ple_gib,
                @as(f64, @floatFromInt(gpu_bytes)) / gib,
                @as(f64, @floatFromInt(total_ram)) / gib,
                if (four_bit) "It is already a 4-bit table: this box needs more memory" else "The 4-bit table ",
                if (four_bit) "" else ple_table.four_bit_table_repo,
                if (four_bit) "." else " (about 11.3 GiB) serves every pack: download it next to the pack or set MLX_SERVE_QWEN4_NGRAM_TABLE=<its directory>",
            });
        } else {
            log.err("[qwen4_hint8] reading the PLE n-gram table ({d:.2} GiB) into memory failed: {s}\n", .{ ple_gib, @errorName(e) });
        }
        return e;
    };
    var ts1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts1);
    const t1_ms = @as(i64, @intCast(ts1.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts1.nsec)), 1_000_000);
    log.info("[qwen4_hint8] PLE n-gram table ({d:.2} GiB, {s}): mode {s} ({s}{s}), held in memory, read in {d} ms\n", .{
        ple_gib,
        table.format.label(),
        resident_mode.label(),
        mode_src[0],
        mode_src[1],
        @max(@as(i64, 0), t1_ms - t0_ms),
    });

    log.info("[qwen4_hint8] loaded {s}: {d} layers ({d} linear, {d} full), HINT8 linears={d}, BF16 linears={d}, HINT8 MoEs={d}, HINT4L MoEs={d}, GPU={d:.2} GiB, PLE={d:.2} GiB ({s})\n", .{
        if (r.hint4l_moes > 0) "HINT4L" else if (config.hint8.enabled) "HINT8" else "BF16",
        config.num_hidden_layers,
        config.linearLayerCount(),
        config.attnCacheLayerCount(),
        r.hint8_linears,
        r.bf16_linears,
        r.hint8_moes,
        r.hint4l_moes,
        @as(f64, @floatFromInt(gpu_bytes)) / (1024.0 * 1024.0 * 1024.0),
        ple_gib,
        "in-memory",
    });
    logPrecision();

    return .{
        .allocator = allocator,
        .config = config,
        .s = s,
        .embed_w = emb_w,
        .lm_head = lm_head,
        .draft_lm_head_q4 = draft_lm_head_q4,
        .draft_lm_head_q2 = draft_lm_head_q2,
        .layers = layers,
        .mixer = mixer,
        .ones_hidden = ones_hidden,
        .ple_hash = hash,
        .ple_table = table,
        .mtp = mtp_w,
        .dflash2 = dflash2_w,
        .resident_gpu_bytes = gpu_bytes,
        .ple_payload_bytes = table.payload_bytes,
        .hint8_linear_count = r.hint8_linears,
        .bf16_linear_count = r.bf16_linears,
        .hint8_moe_count = r.hint8_moes,
        .hint4l_moe_count = r.hint4l_moes,
    };
}

fn envOrUnset(name: [*:0]const u8) []const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else "unset";
}

/// The precision load line (`src/precision_line.zig`): the resolved lossy and nondeterministic levers, then every set
/// lever variable.
fn logPrecision() void {
    log.info("[qwen4_hint8] precision levers: claim_all={} int8_qk(--int8-qk)={} qsa_prefill_i8={} qsa_score_i8={} attn_dense_int8_gqa8={} attn_k26_quant={} qsa_k19_prefill={} moe_router_i8={} w8a8_moe_decode={} xrot_f32={} trunk_q4={} hc_up_quant={} gdn_prefill_quant_ab={} draft_lm_q2={} draft_lm_q4={} h4l_i8_cache={s} ple_fused={} moe_s2_sorted={s} moe_s2_no_atomic={s} moe_s2_fast={s}\n", .{
        cfg_mod.claimAll(),
        kit.blocks.attention.nax_attention.naxCli().int8_qk_cli,
        attn.qsaPrefillI8Enabled(),
        attn.qsaScoreI8Enabled(),
        attn.attnDenseInt8Gqa8Enabled(),
        attn.attnK26QuantEnabled(),
        attn.qsaK19PrefillEnabled(),
        h8m.moeRouterI8Enabled(),
        h8m.w8a8MoeDecodeEnabled(),
        h8l.xrotF32Enabled(),
        h8l.trunkQ4Enabled(),
        hc.hcUpQuantEnabled(),
        gdn.gdnPrefillQuantAbEnabled(),
        h8l.draftLmQ2Enabled(),
        h8l.draftLmQ4Enabled(),
        @tagName(h8m.h4lI8CacheMode()),
        ple.pleFusedEnabled(),
        envOrUnset("TNX_MOE_S2_SORTED"),
        envOrUnset("TNX_MOE_S2_NO_ATOMIC"),
        envOrUnset("TNX_MOE_S2_FAST"),
    });
    var env_buf: [4096][]const u8 = undefined;
    var scratch: [4096][]const u8 = undefined;
    const env = precision_line.processEnv(&env_buf);
    var text: [32768]u8 = undefined;
    log.info("[qwen4_hint8] precision env: {s}\n", .{precision_line.envPart(env, &scratch, &text)});
}
