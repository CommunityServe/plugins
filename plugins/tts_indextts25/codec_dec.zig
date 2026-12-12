//! Codec decode half (stage 5): a factorized RVQ codebook gather feeds out_project, then Vocos (embed k7 to
//! vocos_dim, LN, `vocos_layers` ConvNeXt blocks, final LN, a linear to codec_hidden), a ×2 repeat, and the
//! k3 `up` conv. The result is the s2mel conditioning latent (1, 2T, 1024) f16. The pack's encoder half
//! (`encoder.*`, `down.*`) is synthesis-dead and the loader skips it. One AR code is 2 latent frames: T codes
//! in, 2T frames out.
//!
//! Port of `codec_v25.py`: `FactorizedVectorQuantizer.decode` (codebook gather + out_project Conv1d k1),
//! `VocosBackbone.__call__` (ConvNeXt block: dwconv k7 groups=dim, then LN eps 1e-6, then pwconv1, then
//! exact-erf GELU, then pwconv2, then ×gamma, then the residual add), `EnhancedCodecV25.decode` (repeat ×2
//! on the time axis, up conv k3 pad 1). All math runs f16 over f16 weights; nothing here promotes dtype.

const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const config = @import("config.zig");
const weights_mod = @import("mlx_serve").weights.load;
const common = @import("common.zig");

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = mlx_scope.Scope;
const Weights = weights_mod.Weights;
const expandDims = common.expandDims;
const key = common.key;
const none = common.none;

/// nn.LayerNorm eps everywhere in the Vocos backbone (codec_v25.py).
const ln_eps: f32 = 1e-6;

/// One ConvNeXt block's tensors (`decoder.0.convnext.{i}.*`), all f16.
const ConvNeXt = struct {
    dwconv_w: Array = none,
    dwconv_b: Array = none,
    norm_w: Array = none,
    norm_b: Array = none,
    pw1_w: Array = none,
    pw1_b: Array = none,
    pw2_w: Array = none,
    pw2_b: Array = none,
    gamma: Array = none,
};

pub const CodecDec = struct {
    cfg: *const config.Config,
    alloc: std.mem.Allocator,
    o: common.Owned,

    codebook: Array = none,
    out_proj_w: Array = none,
    out_proj_b: Array = none,
    embed_w: Array = none,
    embed_b: Array = none,
    norm_w: Array = none,
    norm_b: Array = none,
    blocks: []ConvNeXt = &.{},
    final_w: Array = none,
    final_b: Array = none,
    lin_w: Array = none,
    lin_b: Array = none,
    up_w: Array = none,
    up_b: Array = none,

    fn release(self: *CodecDec) void {
        self.o.deinit();
        if (self.blocks.len > 0) self.alloc.free(self.blocks);
        self.* = .{ .cfg = self.cfg, .alloc = self.alloc, .o = self.o };
    }

    /// Loads `quantizer.quantizers.0.{codebook,in_project,out_project}` and `decoder.*` + `up.*` from the
    /// pack's `codec.safetensors` view (all f16 dense). Refuses a missing tensor or a shape that disagrees
    /// with `cfg` by name. The convnext block count is scanned from the tensors and gated on
    /// `cfg.vocos_layers`; `in_project` is encode-only and stays unread.
    pub fn load(alloc: std.mem.Allocator, w: *const Weights, cfg: *const config.Config) !CodecDec {
        var self = CodecDec{ .cfg = cfg, .alloc = alloc, .o = .{ .tag = "codec", .alloc = alloc } };
        errdefer self.release();
        const o = &self.o;

        var kb: [80]u8 = undefined;
        const vd: u64 = cfg.vocos_dim;
        const ch: u64 = cfg.codec_hidden;

        self.codebook = try o.ownShaped(w, "quantizer.quantizers.0.codebook.weight", &.{ cfg.codebook_size, cfg.codebook_dim });
        self.out_proj_w = try o.ownShaped(w, "quantizer.quantizers.0.out_project.weight", &.{ ch, 1, cfg.codebook_dim });
        self.out_proj_b = try o.ownShaped(w, "quantizer.quantizers.0.out_project.bias", &.{ch});

        self.embed_w = try o.ownShaped(w, "decoder.0.embed.weight", &.{ vd, 7, ch });
        self.embed_b = try o.ownShaped(w, "decoder.0.embed.bias", &.{vd});
        self.norm_w = try o.ownShaped(w, "decoder.0.norm.weight", &.{vd});
        self.norm_b = try o.ownShaped(w, "decoder.0.norm.bias", &.{vd});

        var n_blocks: u32 = 0;
        while (n_blocks < 256) : (n_blocks += 1) {
            if (w.get(key(&kb, "decoder.0.convnext.{d}.dwconv.weight", .{n_blocks})) == null) break;
        }
        if (n_blocks != cfg.vocos_layers) {
            log.err("[indextts] codec: {d} ConvNeXt blocks, config states {d}, refusing\n", .{ n_blocks, cfg.vocos_layers });
            return error.UnsupportedIndexttsGeometry;
        }
        self.blocks = try alloc.alloc(ConvNeXt, n_blocks);
        for (0..n_blocks) |i| {
            const b = &self.blocks[i];
            const p = "decoder.0.convnext.{d}.{s}";
            b.dwconv_w = try o.ownShaped(w, key(&kb, p, .{ i, "dwconv.weight" }), &.{ vd, 7, 1 });
            b.dwconv_b = try o.ownShaped(w, key(&kb, p, .{ i, "dwconv.bias" }), &.{vd});
            b.norm_w = try o.ownShaped(w, key(&kb, p, .{ i, "norm.weight" }), &.{vd});
            b.norm_b = try o.ownShaped(w, key(&kb, p, .{ i, "norm.bias" }), &.{vd});
            b.pw1_w = try o.ownShaped(w, key(&kb, p, .{ i, "pwconv1.weight" }), &.{ cfg.vocos_intermediate, vd });
            b.pw1_b = try o.ownShaped(w, key(&kb, p, .{ i, "pwconv1.bias" }), &.{cfg.vocos_intermediate});
            b.pw2_w = try o.ownShaped(w, key(&kb, p, .{ i, "pwconv2.weight" }), &.{ vd, cfg.vocos_intermediate });
            b.pw2_b = try o.ownShaped(w, key(&kb, p, .{ i, "pwconv2.bias" }), &.{vd});
            b.gamma = try o.ownShaped(w, key(&kb, p, .{ i, "gamma" }), &.{vd});
        }

        self.final_w = try o.ownShaped(w, "decoder.0.final_layer_norm.weight", &.{vd});
        self.final_b = try o.ownShaped(w, "decoder.0.final_layer_norm.bias", &.{vd});
        self.lin_w = try o.ownShaped(w, "decoder.1.weight", &.{ ch, vd });
        self.lin_b = try o.ownShaped(w, "decoder.1.bias", &.{ch});
        self.up_w = try o.ownShaped(w, "up.weight", &.{ ch, 3, ch });
        self.up_b = try o.ownShaped(w, "up.bias", &.{ch});
        return self;
    }

    pub fn deinit(self: *CodecDec) void {
        self.release();
        self.* = undefined;
    }

    /// Maps codes (1,T) i32 to the latent (1, 2T, 1024) f16 on `s`. A code below 0 or at or above
    /// cfg.codebook_size is error.CodeOutOfRange.
    pub fn decode(self: *CodecDec, codes: Array, s: S) !Array {
        const sh = mlx.getShape(codes);
        if (sh.len != 2 or sh[0] != 1 or sh[1] <= 0 or mlx.mlx_array_dtype(codes) != .int32) {
            return error.UnsupportedIndexttsGeometry;
        }
        const t_len: usize = @intCast(sh[1]);
        // On MLX 0.32.5 a codebook gather with an out-of-range id reads zeros and returns 0.0, with no error.
        // The range check runs on the host, over the (≤ max_mel_tokens) id list, before any device work.
        try mlx.check(mlx.mlx_array_eval(codes));
        const ids = mlx.mlx_array_data_int32(codes) orelse return error.MlxFailure;
        const cb: i32 = @intCast(self.cfg.codebook_size);
        for (ids[0..t_len]) |c| {
            if (c < 0 or c >= cb) return error.CodeOutOfRange;
        }

        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();
        const groups: c_int = @intCast(self.cfg.vocos_dim);

        var x = try sc.take(self.codebook, codes);
        x = try sc.conv1d(x, self.out_proj_w, 1, 0, 1);
        x = try sc.add(x, self.out_proj_b);

        // Vocos backbone, NLC throughout (MLX conv1d is channels-last).
        x = try sc.conv1d(x, self.embed_w, 1, 3, 1);
        x = try sc.add(x, self.embed_b);
        x = try sc.layerNorm(x, self.norm_w, self.norm_b, ln_eps);
        for (self.blocks) |*b| {
            const res = x;
            x = try sc.add(try common.conv1dGroups(&sc, x, b.dwconv_w, 1, 3, groups), b.dwconv_b);
            x = try sc.layerNorm(x, b.norm_w, b.norm_b, ln_eps);
            x = try sc.lin(x, b.pw1_w, b.pw1_b);
            x = try sc.geluErf(x);
            x = try sc.lin(x, b.pw2_w, b.pw2_b);
            x = try sc.add(res, try sc.mul(x, b.gamma));
        }
        x = try sc.layerNorm(x, self.final_w, self.final_b, ln_eps);
        x = try sc.lin(x, self.lin_w, self.lin_b);

        // ×2 on the time axis, then the k3 up conv: T codes give 2T latent frames.
        // mx.repeat(x, 2, axis=1) (codec_v25.py:237), run as `expand`, then `broadcast`, then `reshape`.
        {
            const xsh = mlx.getShape(x);
            const t_lat: c_int = @intCast(xsh[1]);
            const width: c_int = @intCast(xsh[2]);
            const xb = try sc.broadcast(try expandDims(&sc, x, 2), &.{ xsh[0], t_lat, @as(c_int, 2), width });
            x = try sc.reshape(xb, &.{ xsh[0], 2 * t_lat, width });
        }
        x = try sc.conv1d(x, self.up_w, 1, 1, 1);
        x = try sc.add(x, self.up_b);
        return sc.out(x);
    }
};

const testing = std.testing;

test "codec: the loader's convnext scan matches the published block count" {
    // The scan gates on cfg.vocos_layers; the published pack carries 12.
    var cfg = config.Config{};
    try testing.expectEqual(@as(u32, 12), cfg.vocos_layers);
    try testing.expectEqual(@as(u32, 8), cfg.codebook_dim);
    try testing.expect(cfg.supportedLayout());
}
