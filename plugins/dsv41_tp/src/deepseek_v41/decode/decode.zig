//! DeepSeek-V4.1's decode kernels, one file a kernel.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/decode.zig at 60ae12c3 (trimmed).

const std = @import("std");

pub const in_proj = @import("in_proj.zig");
pub const wq_b = @import("wq_b.zig");
pub const idx_score = @import("idx_score.zig");
pub const topk = @import("topk.zig");
pub const attn = @import("attn.zig");
pub const wo_a = @import("wo_a.zig");
pub const qmv_twin = @import("qmv_twin.zig");
pub const moe_fp4 = @import("moe_fp4.zig");
pub const moe_nax = @import("moe_nax.zig");
pub const wide_proj = @import("wide_proj.zig");
pub const int8_head = @import("int8_head.zig");
pub const ends = @import("ends.zig");
pub const head4 = @import("head4.zig");
pub const wo_b_ring = @import("wo_b_ring.zig");
pub const wo_b_rows = @import("wo_b_rows.zig");
pub const ring = @import("ring.zig");

/// Maximum rows in a solo decode launch or a group projection tile.
pub const max_rows = 6;

/// The grid of the input and the query projection. Up to `max_rows` rows are one tile, the weight's groups along x. More
/// rows are tiles along x, each walking the same weights over its own rows, with the weight's groups along y.
pub const Projection = struct {
    rows: usize,
    tiled: bool,
    grid: [3]c_int,

    pub fn init(rows: usize, groups: usize, threads: usize) Projection {
        std.debug.assert(rows > 0);
        const tiles = (rows + max_rows - 1) / max_rows;
        return .{
            .rows = @min(rows, max_rows),
            .tiled = tiles > 1,
            .grid = if (tiles == 1)
                .{ @intCast(groups * threads), 1, 1 }
            else
                .{ @intCast(tiles * threads), @intCast(groups), 1 },
        };
    }
};
