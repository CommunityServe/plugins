//! Real-pack MTP-head load test (filter "gpu-q4h8:"). It loads the MTP head from the real BF16 and HINT8 packs
//! (`QWEN4_BF16_PACK`, `QWEN4_HINT8_PACK`; skipped when either is unset) and checks the returned `MtpWeights`:
//! every handle the head serves from is live and non-empty, with the dtype and shape its source tensor gives.

const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const h8l = @import("hint8_linear.zig");
const h8m = @import("hint8_moe.zig");
const hc = @import("hc.zig");
const attn = @import("attn.zig");
const mtp = @import("mtp.zig");
const cfg_mod = @import("../config.zig");

const Array = mlx.mlx_array;
const Dtype = mlx.mlx_dtype;

const Check = struct {
    src: *const kit.abi.quant.Source,
    pfx: []const u8,
    arena: std.mem.Allocator,
    fails: u32 = 0,

    fn fail(self: *Check, comptime fmt: []const u8, args: anytype) void {
        std.debug.print("MTP-LOAD FAIL " ++ fmt ++ "\n", args);
        self.fails += 1;
    }

    fn name(self: *Check, comptime fmt: []const u8, args: anytype) []const u8 {
        return std.fmt.allocPrint(self.arena, "{s}." ++ fmt, .{self.pfx} ++ args) catch @panic("oom");
    }

    /// A pack-relative base name (no prefix), for `linear`.
    fn rel(self: *Check, comptime fmt: []const u8, args: anytype) []const u8 {
        return std.fmt.allocPrint(self.arena, fmt, args) catch @panic("oom");
    }

    /// The pack's tensor `full`; null (and a failure) when the pack lacks it.
    fn source(self: *Check, full: []const u8) ?Array {
        const a = self.src.tensor(full);
        if (a.ctx == null) {
            self.fail("{s}: not in the pack", .{full});
            return null;
        }
        return .{ .ctx = a.ctx };
    }

    fn sourceOpt(self: *Check, full: []const u8) ?Array {
        const a = self.src.tensor(full);
        if (a.ctx == null) return null;
        return .{ .ctx = a.ctx };
    }

    /// `a` is a live, non-empty handle of dtype `dt`; `shape` (when given) is its exact shape.
    fn live(self: *Check, what: []const u8, a: Array, dt: ?Dtype, shape: ?[]const c_int) void {
        if (a.ctx == null) return self.fail("{s}: empty handle (ctx = null)", .{what});
        const n = mlx.mlx_array_size(a);
        if (n == 0) return self.fail("{s}: zero elements", .{what});
        const got_dt = mlx.mlx_array_dtype(a);
        if (dt) |want| if (got_dt != want) return self.fail("{s}: dtype {s}, want {s}", .{ what, @tagName(got_dt), @tagName(want) });
        if (shape) |want| {
            const got = mlx.getShape(a);
            if (!std.mem.eql(c_int, got, want)) return self.fail("{s}: shape {any}, want {any}", .{ what, got, want });
        }
    }

    fn norm(self: *Check, what: []const u8, a: Array, full: []const u8, reshape: ?[2]c_int) void {
        const sa = self.source(full) orelse return;
        if (reshape) |r| self.live(what, a, .bfloat16, &r) else self.live(what, a, .bfloat16, mlx.getShape(sa));
    }

    /// One linear built from the pack bases `bases` (one, or several joined along N).
    fn linear(self: *Check, what: []const u8, lw: *const h8l.LinearWeight, bases: []const []const u8) void {
        var n_sum: c_int = 0;
        var k: c_int = -1;
        var src_dt: ?Dtype = null;
        var scale_elems: usize = 0;
        var single_scales: ?Array = null;
        for (bases) |b| {
            const w = self.source(self.name("{s}.weight", .{b})) orelse return;
            const sh = mlx.getShape(w);
            if (sh.len != 2) return self.fail("{s}: source {s}.weight is {d}-D", .{ what, b, sh.len });
            n_sum += sh[0];
            if (k >= 0 and k != sh[1]) return self.fail("{s}: joined parts disagree on K", .{what});
            k = sh[1];
            const dt = mlx.mlx_array_dtype(w);
            if (src_dt) |d| if (d != dt) return self.fail("{s}: joined parts disagree on dtype", .{what});
            src_dt = dt;
            if (self.sourceOpt(self.name("{s}.scales", .{b}))) |sc| {
                scale_elems += mlx.mlx_array_size(sc);
                single_scales = sc;
            }
        }
        const quant = src_dt.? == .int8;
        switch (lw.*) {
            .hint8 => |hw| {
                if (!quant) return self.fail("{s}: HINT8 handle from a {s} source", .{ what, @tagName(src_dt.?) });
                self.live(what, hw.q, .int8, &[_]c_int{ n_sum, k });
                if (bases.len == 1) {
                    if (single_scales) |sc| self.live(what, hw.s, .float32, mlx.getShape(sc)) else self.fail("{s}: int8 source without scales", .{what});
                } else {
                    self.live(what, hw.s, .float32, null);
                    if (hw.s.ctx != null and mlx.mlx_array_size(hw.s) != scale_elems) self.fail("{s}: joined scales hold {d} elements, want {d}", .{ what, mlx.mlx_array_size(hw.s), scale_elems });
                }
                if (hw.rows != @as(u32, @intCast(n_sum)) or hw.cols != @as(u32, @intCast(k))) self.fail("{s}: rows/cols {d}x{d}, want {d}x{d}", .{ what, hw.rows, hw.cols, n_sum, k });
                if (hw.decode_q4) |dq| {
                    self.live(what, dq.w, null, null);
                    self.live(what, dq.scales, null, null);
                    self.live(what, dq.biases, null, null);
                }
            },
            .bf16 => |a| {
                if (quant) return self.fail("{s}: BF16 handle from an int8 source", .{what});
                self.live(what, a, .bfloat16, &[_]c_int{ k, n_sum });
            },
            .q4 => |qw| {
                if (quant) return self.fail("{s}: Q4 handle from an int8 source", .{what});
                const per_word: c_int = @intCast(32 / qw.bits);
                const gs: c_int = @intCast(qw.group_size);
                self.live(what, qw.w, .uint32, &[_]c_int{ n_sum, @divExact(k, per_word) });
                self.live(what, qw.scales, null, &[_]c_int{ n_sum, @divExact(k, gs) });
                self.live(what, qw.biases, null, &[_]c_int{ n_sum, @divExact(k, gs) });
                if (qw.rows != @as(u32, @intCast(n_sum)) or qw.cols != @as(u32, @intCast(k))) self.fail("{s}: rows/cols {d}x{d}, want {d}x{d}", .{ what, qw.rows, qw.cols, n_sum, k });
            },
        }
    }

    fn hcw(self: *Check, what: []const u8, w: *const hc.HcWeights, base: []const u8, with_inject: bool, c: *const cfg_mod.Config) void {
        const hc_sh = [2]c_int{ @intCast(c.hc_count), @intCast(c.hidden_size) };
        self.norm(what, w.norm_w, self.name("{s}.hc_norm.weight", .{base}), hc_sh);
        self.linear(what, &w.down, &.{self.rel("{s}.input_mix_weight_down", .{base})});
        self.linear(what, &w.up, &.{self.rel("{s}.input_mix_weight_up", .{base})});
        if (with_inject) {
            if (w.inject) |*inj| self.linear(what, inj, &.{self.rel("{s}.block_inject_weight", .{base})}) else self.fail("{s}: inject missing", .{what});
        } else if (w.inject != null) self.fail("{s}: unexpected inject", .{what});
        if (w.up_jhs_q.ctx != null) self.live(what, w.up_jhs_q, .int8, null);
        if (w.up_jhs_s.ctx != null) self.live(what, w.up_jhs_s, .float32, null);
    }

    fn experts(self: *Check, r: *const h8m.RoutedExperts) void {
        const gu_name = if (self.src.tensor(self.name("layers.0.mlp.experts.gate_up_proj.weight", .{})).ctx != null)
            self.name("layers.0.mlp.experts.gate_up_proj.weight", .{})
        else
            self.name("layers.0.mlp.experts.gate_up_proj", .{});
        const dn_name = if (self.src.tensor(self.name("layers.0.mlp.experts.down_proj.weight", .{})).ctx != null)
            self.name("layers.0.mlp.experts.down_proj.weight", .{})
        else
            self.name("layers.0.mlp.experts.down_proj", .{});
        const gu = self.source(gu_name) orelse return;
        const dn = self.source(dn_name) orelse return;
        const what = "moe.routed";
        switch (r.*) {
            .bf16 => |e| {
                self.live(what, e.gate_up_nk, mlx.mlx_array_dtype(gu), mlx.getShape(gu));
                self.live(what, e.down_nk, mlx.mlx_array_dtype(dn), mlx.getShape(dn));
            },
            .hint8 => |e| {
                self.live(what, e.gate_up_q, .int8, mlx.getShape(gu));
                self.live(what, e.down_q, .int8, mlx.getShape(dn));
                const gs = self.source(self.name("layers.0.mlp.experts.gate_up_proj.scales", .{})) orelse return;
                const ds = self.source(self.name("layers.0.mlp.experts.down_proj.scales", .{})) orelse return;
                self.live(what, e.gate_up_s, mlx.mlx_array_dtype(gs), mlx.getShape(gs));
                self.live(what, e.down_s, mlx.mlx_array_dtype(ds), mlx.getShape(ds));
            },
            .hint4l => |e| {
                self.live(what, e.gate_up_q, .uint8, mlx.getShape(gu));
                self.live(what, e.down_q, .uint8, mlx.getShape(dn));
                inline for (.{ .{ "gate_up_proj.mscales", "gate_up_m" }, .{ "gate_up_proj.scales", "gate_up_s" }, .{ "down_proj.mscales", "down_m" }, .{ "down_proj.scales", "down_s" } }) |p| {
                    const sa = self.source(self.name("layers.0.mlp.experts." ++ p[0], .{})) orelse return;
                    self.live(what, @field(e, p[1]), mlx.mlx_array_dtype(sa), mlx.getShape(sa));
                }
            },
            .q4 => |e| {
                const per_word: c_int = @intCast(32 / e.bits);
                const g: c_int = @intCast(e.group_size);
                self.q4Experts(what, gu, e.gate_up_w, e.gate_up_s, e.gate_up_b, per_word, g);
                self.q4Experts(what, dn, e.down_w, e.down_s, e.down_b, per_word, g);
            },
        }
    }

    fn q4Experts(self: *Check, what: []const u8, src_w: Array, w: Array, s: Array, b: Array, per_word: c_int, g: c_int) void {
        const sh = mlx.getShape(src_w);
        if (sh.len != 3) return self.fail("{s}: source is {d}-D", .{ what, sh.len });
        const s0 = sh[0];
        const s1 = sh[1];
        const s2 = sh[2];
        self.live(what, w, .uint32, &[_]c_int{ s0, s1, @divExact(s2, per_word) });
        self.live(what, s, null, &[_]c_int{ s0, s1, @divExact(s2, g) });
        self.live(what, b, null, &[_]c_int{ s0, s1, @divExact(s2, g) });
    }
};

fn checkPack(env_name: []const u8, path: []const u8) !void {
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const ca = std.heap.c_allocator;
    var arena_state = std.heap.ArenaAllocator.init(ca);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    const cfg_json = try dir.readFileAlloc(io, "config.json", arena, .limited(16 * 1024 * 1024));
    dir.close(io);
    var c: cfg_mod.Config = .{};
    try cfg_mod.parseInto(&c, null, cfg_json, false);

    var weights = try kit.weights.load.loadWeights(io, ca, path);
    defer weights.deinit();
    const src = weights.source();
    const pfx = mtp.probeMtpPrefix(&src) orelse {
        std.debug.print("MTP-LOAD FAIL {s}={s}: no MTP head in the pack\n", .{ env_name, path });
        return error.NoMtpHead;
    };

    var mw = (try mtp.loadMtpWeights(testing.allocator, &c, &src, s)) orelse return error.NoMtpHead;
    defer mw.deinit();

    var ck: Check = .{ .src = &src, .pfx = pfx, .arena = arena };
    ck.norm("pre_norm_emb", mw.pre_norm_emb, ck.name("pre_fc_norm_embedding.weight", .{}), null);
    ck.norm("pre_norm_hid", mw.pre_norm_hid, ck.name("pre_fc_norm_hidden.weight", .{}), null);
    ck.linear("fc_emb", &mw.fc_emb, &.{"fc_embedding"});
    ck.linear("fc_hid", &mw.fc_hid, &.{"fc_hidden"});
    ck.hcw("hc_attn", &mw.hc_attn, "layers.0.attn_hyper_connection", true, &c);
    ck.hcw("hc_mlp", &mw.hc_mlp, "layers.0.mlp_hyper_connection", true, &c);
    ck.hcw("mixer", &mw.mixer, "hyper_connection_mixer", false, &c);

    const sa: *const attn.FullAttnWeights = &mw.self_attn;
    const q = "layers.0.self_attn.q_proj";
    const k = "layers.0.self_attn.k_proj";
    const v = "layers.0.self_attn.v_proj";
    const iqk = "layers.0.self_attn.indexer.index_qk_proj";
    if (sa.joined_qkvi) |*jq| {
        ck.linear("self_attn.joined_qkvi", jq, &.{ q, k, v, iqk });
    } else {
        ck.linear("self_attn.q_proj", &sa.q_proj, &.{q});
        ck.linear("self_attn.k_proj", &sa.k_proj, &.{k});
        ck.linear("self_attn.v_proj", &sa.v_proj, &.{v});
        ck.linear("self_attn.idx_qk", &sa.idx_qk, &.{iqk});
    }
    if (sa.joined_kvi) |*jk| ck.linear("self_attn.joined_kvi", jk, &.{ k, v, iqk });
    ck.linear("self_attn.o_proj", &sa.o_proj, &.{"layers.0.self_attn.o_proj"});
    ck.norm("self_attn.q_norm", sa.q_norm, ck.name("layers.0.self_attn.q_norm.weight", .{}), null);
    ck.norm("self_attn.k_norm", sa.k_norm, ck.name("layers.0.self_attn.k_norm.weight", .{}), null);
    ck.norm("self_attn.idx_q_norm", sa.idx_q_norm, ck.name("layers.0.self_attn.indexer.q_layernorm.weight", .{}), null);
    ck.norm("self_attn.idx_k_norm", sa.idx_k_norm, ck.name("layers.0.self_attn.indexer.k_layernorm.weight", .{}), null);

    const moe: *const h8m.MoeWeights = &mw.moe;
    ck.linear("moe.router", &moe.router, &.{"layers.0.mlp.gate"});
    ck.experts(&moe.routed);
    const sg = "layers.0.mlp.shared_expert.gate_proj";
    const su = "layers.0.mlp.shared_expert.up_proj";
    if (moe.shared_gate_up) |*sgu| {
        ck.linear("moe.shared_gate_up", sgu, &.{ sg, su });
    } else {
        ck.linear("moe.shared_gate", &moe.shared_gate, &.{sg});
        ck.linear("moe.shared_up", &moe.shared_up, &.{su});
    }
    ck.linear("moe.shared_down", &moe.shared_down, &.{"layers.0.mlp.shared_expert.down_proj"});
    ck.linear("moe.shared_expert_gate", &moe.shared_expert_gate, &.{"layers.0.mlp.shared_expert_gate"});

    try testing.expectEqual(@as(u32, 0), ck.fails);
}

test "gpu-q4h8: real-pack MTP head: every MTP-head tensor of the BF16 and HINT8 packs loads live with its source dtype and shape (QWEN4_BF16_PACK, QWEN4_HINT8_PACK)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const bf16 = std.c.getenv("QWEN4_BF16_PACK") orelse return error.SkipZigTest;
    const hint8 = std.c.getenv("QWEN4_HINT8_PACK") orelse return error.SkipZigTest;
    var first_err: ?anyerror = null;
    checkPack("QWEN4_BF16_PACK", std.mem.span(bf16)) catch |e| {
        first_err = e;
    };
    checkPack("QWEN4_HINT8_PACK", std.mem.span(hint8)) catch |e| {
        if (first_err == null) first_err = e;
    };
    if (first_err) |e| return e;
}
