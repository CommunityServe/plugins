//! Kernels that the plugin does not launch: other forms of its own, which the timing program runs beside them and the tests hold to the same results.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const experts = @import("experts.zig");
const l = @import("launch.zig");

const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

/// `experts.expert_kernel` with the weights unpacked to BF16 before the matrix unit reads them.
pub var unpacked: l.Kernel = .{
    .name = "hy41tp_expert_unpacked",
    .inputs = &experts.expert_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert_unpacked.metal"),
    .header = nax_header,
};

var window_kernel: l.Kernel = .{
    .name = "hy41tp_attn_window",
    .inputs = &.{ "q", "kv", "meta" },
    .outputs = &.{ "pacc", "pm", "pl" },
    .body = @embedFile("kernels/attn_window.metal"),
    .header = nax_header,
};

/// The reads of a prompt's rows over a window, `together` (1, 2 or 4) rows to a load of the keys. The rows are one user's, each a token after
/// the one before, and have no picks.
pub fn window(comptime together: c_int) *const attn.Read {
    return &struct {
        fn read(g: *l.Graph, c: *const attn.Call, q: l.Array, r: c_int, h: c_int) anyerror![3]l.Array {
            std.debug.assert(c.kv.len == 1 and c.picks == null);
            const parts = [_]c_int{ r, h, 1, attn.latent };
            const at: l.Grid = .{ .grid = .{ @divExact(h, 16) * 128 * together, @divTrunc(r + together - 1, together), 1 }, .group = 128 * together };
            return l.launch(g, &window_kernel, &.{ q, c.kv[0], try attn.facts(g, c.rows) }, at, &.{.{ "ROWS", together }}, 3, .{
                .{ &parts, .bfloat16 }, .{ parts[0..3], .float32 }, .{ parts[0..3], .float32 },
            });
        }
    }.read;
}

/// A decode step's window rows in fours: the neighbouring rows of a user share their joined window. Key 0 is a token whose place in the text is a
/// multiple of `tile`, so a row's tiles are the same alone and beside others.
pub fn windowFours(rows: []const attn.Row, tile: u32, out: *[attn.decode_rows]attn.Four) []attn.Four {
    var n: usize = 0;
    var row: usize = 0;
    while (row < rows.len) : (n += 1) {
        const lead = rows[row];
        const held = @min(4, attn.userEnd(rows, row) - row);
        const skip: i32 = @intCast(lead.token % tile);
        const x = &out[n];
        x.* = .{ .user = @intCast(lead.user), .row = @intCast(row), .held = @intCast(held), .first = @mod(@as(i32, @intCast(lead.first)) - skip, @as(i32, @intCast(lead.cap))), .cap = @intCast(lead.cap), .fresh = std.math.maxInt(i32), .own = 0, .keys = undefined };
        for (rows[row..][0..held], x.from[0..held], x.to[0..held]) |one, *from, *to| {
            from.* = skip + @as(i32, @intCast(one.token - lead.token));
            to.* = from.* + @as(i32, @intCast(one.count));
        }
        x.keys = x.to[held - 1];
        row += held;
    }
    return out[0..n];
}

/// The reads of `windowFours`. The rows have no picks.
pub fn near(comptime tile: c_int) *const attn.Read {
    return &struct {
        fn read(g: *l.Graph, c: *const attn.Call, q: l.Array, r: c_int, h: c_int) anyerror![3]l.Array {
            std.debug.assert(c.picks == null and c.own == null);
            var fours: [attn.decode_rows]attn.Four = undefined;
            return attn.shared(g, c, q, r, h, windowFours(c.rows, tile, &fours), tile);
        }
    }.read;
}
