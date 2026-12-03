//! mlx-serve's MLX formats (`sdk/quant/native.zig`) as the copied readers name them: the weight layouts, the matmul
//! mode a layout reads as, and `affine`, the table a reader falls back to when the host names none. The host's own
//! affine format serves through `formats.claimant`; this `affine` stands only where the host predates
//! `Host.format_claimant`, and refuses the load by name.

const std = @import("std");
const kit = @import("mlx_serve");
const quant = kit.abi.quant;
const common = kit.abi.common;
const QuantMode = kit.quant.params.QuantMode;

pub const Layout = kit.quant.layout.Layout;

/// The matmul mode a weight's layout reads as (mlx-serve's `native.modeOf`).
pub fn modeOf(w: *const quant.Weight) QuantMode {
    return switch (@as(Layout, @enumFromInt(w.layout))) {
        .nvfp4 => .nvfp4,
        .mxfp4 => .mxfp4,
        .mxfp8 => .mxfp8,
        else => .affine,
    };
}

const why = "inkling2_fast: this mlx-serve names no quant format for an outside model (Host.format_claimant); update mlx-serve";

const Refuse = struct {
    fn claims(_: quant.Str, _: quant.Str) callconv(.c) common.Claim {
        return .no;
    }
    fn validate(_: quant.Str, _: quant.Str, _: *const common.PackDir) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, why);
    }
    fn bill(_: quant.Str, _: quant.Str, stored: u64) callconv(.c) u64 {
        return stored;
    }
    fn open(_: *quant.LoadCtx) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, why);
    }
    fn close(_: *quant.LoadCtx) callconv(.c) void {}
    fn load(_: *const quant.LoadCtx, _: quant.Str, _: u32, _: *quant.Weight) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, why);
    }
    fn release(w: *quant.Weight) callconv(.c) void {
        w.* = .{};
    }
    fn matmul(_: *const quant.Weight, _: quant.Array, _: quant.Stream, _: *quant.Array) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, why);
    }
    fn moe(_: *const quant.Weight, _: quant.Array, _: quant.Array, _: quant.Array, _: bool, _: quant.Stream, _: *quant.Array) callconv(.c) common.Verdict {
        return common.Verdict.refuse(.unsupported, why);
    }
};

pub const affine: quant.QuantTable = .{
    .name = quant.Str.of("affine"),
    .claims = &Refuse.claims,
    .validate = &Refuse.validate,
    .bill = &Refuse.bill,
    .open = &Refuse.open,
    .close = &Refuse.close,
    .load_tensor = &Refuse.load,
    .load_bank = &Refuse.load,
    .release = &Refuse.release,
    .matmul = &Refuse.matmul,
    .moe = &Refuse.moe,
};

test "inkling2_fast shims: a layout reads as mlx-serve's matmul mode, and the fallback affine refuses its open by name" {
    var w: quant.Weight = .{};
    w.layout = @intFromEnum(Layout.nvfp4);
    try std.testing.expectEqual(QuantMode.nvfp4, modeOf(&w));
    w.layout = @intFromEnum(Layout.mxfp8);
    try std.testing.expectEqual(QuantMode.mxfp8, modeOf(&w));
    w.layout = @intFromEnum(Layout.affine);
    try std.testing.expectEqual(QuantMode.affine, modeOf(&w));
    var ctx: quant.LoadCtx = undefined;
    const v = affine.open(&ctx);
    try std.testing.expect(!v.isOk());
    try std.testing.expectEqualStrings(why, v.why.slice());
}
