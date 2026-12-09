const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const quant_params = @import("quant_params.zig");
const QuantMode = quant_params.QuantMode;
const qmatmulBits = kit.blocks.linear.qmatmul.qmatmulBits;
const sliceQkvPart = kit.blocks.linear.fused_rows.sliceQkvPart;
const qmv2 = kit.blocks.qmm.qmv2;
const qmv_nax2 = kit.blocks.qmm.qmv_nax2;

const Array = ops.Array;
const Graph = ops.Graph;

pub const Linear = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bias: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,
    ternary: bool = false,
    ext: ?*const anyopaque = null,
    rht: ?*const anyopaque = null,
    /// A `hint8-rf` pack's tensor (`hint8_rf.check`): `w` I8 codes [N, K], `s` F32 row scales [N], h 256. Only the
    /// int8 RF paths read it (`hint8_trunk.quantizeLinearRf` takes it as it is); it has no MLX matmul.
    pack_rf: bool = false,

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.bias.ctx == null) return g.adopt(try l.matmul(g, x));
        var t = g.scope();
        defer t.deinit();
        return g.keep(try t.add(try t.adopt(try l.matmul(g, x)), l.bias));
    }

    pub fn exactRows(l: *const Linear) c_int {
        _ = l;
        return 1;
    }

    pub fn forwardRows(l: *const Linear, g: *Graph, x: Array) !Array {
        const Call = struct {
            l: *const Linear,
            g: *Graph,
            fn run(c: @This(), part: Array) anyerror!Array {
                return c.l.matmul(c.g, part);
            }
        };
        const y = try g.adopt(try eachRows(x, l.exactRows(), g.s, Call{ .l = l, .g = g }, Call.run));
        return if (l.bias.ctx == null) y else g.add(y, l.bias);
    }

    fn matmul(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.pack_rf) return error.Inkling2PackRfHasNoMlxMatmul;
        if (l.ternary) {
            if (try qmv_nax2.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, g.s)) |y| return y;
            if (try qmv2.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, true, false, g.s)) |y| return y;
        }
        return qmatmulBits(x, l.w, l.s, l.b, l.bits, l.group_size, l.mode, g.s);
    }
};

pub fn eachRows(x: Array, width: c_int, s: ops.Stream, ctx: anytype, comptime f: fn (@TypeOf(ctx), Array) anyerror!Array) !Array {
    const sh = mlx.getShape(x);
    const nd = sh.len;
    const rows = sh[nd - 2];
    if (rows <= width) return f(ctx, x);
    const parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    var lo: [8]c_int = @splat(0);
    var hi: [8]c_int = undefined;
    const ones: [8]c_int = @splat(1);
    @memcpy(hi[0..nd], sh);
    var at: c_int = 0;
    while (at < rows) : (at += width) {
        lo[nd - 2] = at;
        hi[nd - 2] = @min(rows, at + width);
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, x, &lo, nd, &hi, nd, &ones, nd, s));
        const y = try f(ctx, part);
        defer _ = mlx.mlx_array_free(y);
        _ = mlx.mlx_vector_array_append_value(parts, y);
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, parts, @intCast(nd - 2), s));
    return out;
}

pub const Joined = struct {
    lin: Linear = .{},
    widths: [4]c_int = @splat(0),

    pub fn built(j: *const Joined) bool {
        return j.lin.w.ctx != null;
    }

    pub fn part(j: *const Joined, g: *Graph, y: Array, i: usize) !Array {
        var start: c_int = 0;
        for (j.widths[0..i]) |w| start += w;
        var out = mlx.mlx_array_new();
        sliceQkvPart(&out, y, start, j.widths[i], g.s) catch |e| {
            _ = mlx.mlx_array_free(out);
            return e;
        };
        return g.adopt(out);
    }
};
