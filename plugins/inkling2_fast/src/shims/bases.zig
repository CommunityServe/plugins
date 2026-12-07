//! mlx-serve's `sdk/bases/bases.zig` as the copied runner names it, over the kit's exports of the same files: the bases'
//! root imports the trunk-weight block, which reaches the EXL3 module the kit does not ship, so the copies import this
//! instead. Each declaration is the server's own file.

const kit = @import("mlx_serve");

pub const block = kit.bases.block;
pub const kv = kit.bases.kv;
pub const run = kit.bases.run;

pub const Ctx = block.Ctx;
pub const Shared = block.Shared;
pub const Either = block.Either;
pub const Model = run.Model;

pub const blocks = struct {
    pub const linear = kit.bases.blocks.linear;
    pub const embed = kit.bases.blocks.embed;
    pub const head = kit.bases.blocks.head;
    pub const moe = kit.bases.blocks.moe;
    pub const sliding = kit.bases.blocks.sliding;
    pub const decoder_attention = kit.bases.blocks.decoder_attention;
};
