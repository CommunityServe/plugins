//! The SDK's built-in quant formats (mlx-serve `sdk/quant/formats.zig`) as the copied readers reach them from this
//! dylib: the host's own, through `Host.format_claimant`. The built-in formats import the EXL3 module the kit does not
//! ship, so the plugin asks the host for the table its in-tree models open the same block with. `host` is the load's
//! (`LoadCtx.host`); scripts/sync_inkling2.py passes it at the copies' one call.

const kit = @import("mlx_serve");
const quant = kit.abi.quant;
const host_abi = kit.abi.host;

/// The host's format for `block_json` of `config_json`; null without a host, or from one that predates the member
/// (the caller then takes `native.affine`, which refuses the load by name).
pub fn claimant(host: ?*const host_abi.Host, block_json: []const u8, config_json: []const u8) error{Ambiguous}!?*const quant.QuantTable {
    const h = host orelse return null;
    const f = host_abi.formatClaimantOf(h) orelse return null;
    return f(h.ctx, .of(block_json), .of(config_json));
}
