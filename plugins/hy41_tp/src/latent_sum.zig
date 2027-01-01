//! For a prompt's pass that runs uncut the ranks add the routed experts' latent rows in place of the finished ones: half the bytes on the link. Each
//! rank then needs the shared expert whole. The half it lacks today, and that expert's own last product, run while the sum is on the link; behind
//! the sum stands the routed experts' last product alone. In rounds that product takes longer than the bytes it saves (one M5 Ultra, us a layer: +44
//! at 116 rows, -26 at 400, -56 at 512, -121 at 905). A pass in two halves has the other half's work there already.
//! Another rounding. The pair of 31 December, ms to the first token behind 33,000 kept: -3.7 at 500 new, -6.7 at 900. The matrices for it take
//! 0.6 GB a Mac (`bill.Copies.latent`).

const std = @import("std");
const kit = @import("mlx_serve");
const trunk = @import("trunk.zig");
const weights = @import("weights.zig");

const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Matrix = weights.Matrix;
const shape = kit.mlx_ops.shape;

/// The sums made so.
pub var ran: usize = 0;
/// The fewest rows: more than any round has. Only a test moves it.
pub var least: usize = @import("fast/fast.zig").experts.round_plan_rows + 1;

/// A test's: the rank that cannot make its own matrices.
pub var broken: ?u32 = null;

/// What a rank multiplies by in an expert layer besides its own part of it.
pub const Whole = struct {
    /// Whether this rank's half of the shared expert is the first.
    first: bool,
    /// The other rank's gate rows of the shared expert, then its up rows.
    other: Matrix,
    /// From both halves' inner numbers to the stream.
    down: Matrix,
    /// From the routed experts' latent sum to the stream.
    up: Matrix,

    /// From what both ranks sent, and `close`. Nothing in it waits for the link. `g` holds it.
    fn of(g: *Graph, tp: weights.Tp, both: *const Both, close: Matrix) !Whole {
        if (broken) |rank| if (rank == tp.rank) return error.Broken;
        var tmp = g.scope();
        defer tmp.deinit();
        var out: Whole = .{ .first = tp.rank == 0, .other = both.shared, .down = both.columns, .up = .{ .w = .{}, .bits = close.bits } };
        inline for (.{ "w", "s", "b" }) |field| if (@field(both.shared, field).ctx != null) {
            const shared = @field(both.shared, field);
            const rows = @divExact(shape(shared)[0], 2);
            const at: c_int = if (out.first) rows else 0;
            @field(out.other, field) = try weights.owned(g, try tmp.sliceAxis(shared, 0, at, at + rows));
            @field(out.down, field) = try weights.owned(g, try weights.joined(&tmp, @field(both.columns, field), 1));
            const joint = @field(close, field);
            @field(out.up, field) = try weights.owned(g, try tmp.sliceAxis(joint, 1, 0, shape(joint)[1] - @divExact(shape(@field(out.down, field))[1], 2)));
        };
        return out;
    }

    /// What `down` multiplies: this rank's inner numbers and the other's, in the same order on both.
    pub fn inner(w: *const Whole, g: *Graph, own: A, other: A) !A {
        return g.concat(&if (w.first) .{ own, other } else .{ other, own }, 1);
    }
};

/// One layer's halves from both ranks, one behind the other: each rank's `shared`, its gate and up rows, and the columns of its `close` behind
/// the `k` that multiply the routed experts' sum.
const Both = struct {
    shared: Matrix,
    columns: Matrix,

    /// Both ranks ask for it at the same place.
    fn of(g: *Graph, tp: weights.Tp, shared: Matrix, close: Matrix, k: c_int) !Both {
        var out: Both = .{ .shared = .{ .w = .{}, .bits = shared.bits }, .columns = .{ .w = .{}, .bits = close.bits } };
        inline for (.{ "w", "s", "b" }) |field| if (@field(shared, field).ctx != null) {
            const joint = @field(close, field);
            const end = shape(joint)[1];
            const cut = @divExact(end * k, k + @divExact(shape(shared.w)[0], 2));
            const columns = try g.contiguous(try g.sliceAxis(joint, 1, cut, end));
            inline for (.{ &out.shared, &out.columns }, .{ @field(shared, field), columns }) |to, x| {
                @field(to, field) = try weights.exchanged(g, tp, x);
                try kit.mlx_ops.eval(@field(to, field));
            }
        };
        return out;
    }
};

/// Every expert layer's, null for a dense one; `a` and `g` hold them. Null if one of the ranks could not make its own: a rank that cannot goes on
/// with the exchanges, so that the other one is not left waiting.
pub fn hold(a: std.mem.Allocator, g: *Graph, tp: weights.Tp, w: *const trunk.Trunk.Weights) !?[]const ?Whole {
    const wholes = try a.alloc(?Whole, w.layers.len);
    @memset(wholes, null);
    var made = true;
    for (wholes, w.layers) |*to, *l| if (l.mlp == .experts) {
        const e = &l.mlp.experts;
        var tmp = g.scope();
        defer tmp.deinit();
        const both: Both = try .of(&tmp, tp, e.shared, e.close, @intCast(w.cfg.routed_expert_hidden_size));
        if (made) to.* = Whole.of(g, tp, &both, e.close) catch |err| no: {
            kit.log.warn("hy41_tp: the shared expert whole: {t}\n", .{err});
            made = false;
            break :no null;
        };
    };
    return if (try weights.common(g, tp, @intFromBool(made)) != 0) wholes else null;
}

/// The bytes that a rank keeps for it beside the `part` bytes it has of the pack's tensor `name`.
pub fn billed(name: []const u8, part: u64) u64 {
    if (std.mem.indexOf(u8, name, ".mlp.routed_expert_up_proj.") != null) return part;
    if (std.mem.indexOf(u8, name, ".mlp.shared_experts.") == null) return 0;
    return if (std.mem.indexOf(u8, name, ".down_proj.") != null) 2 * part else part;
}
