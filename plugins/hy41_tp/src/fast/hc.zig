//! The hyper-connections: all that lies between two sublayers in one launch or two, for any number of rows. A sublayer's output is not added to the
//! streams at once: `Streams` holds it beside them, and the next `enter` norms it, adds it, and makes the next sublayer's input.
//! Everything is F32 but the sublayers' inputs and outputs. `refusal` names what is not served.

const std = @import("std");
const kit = @import("mlx_serve");
const forms = @import("../forms.zig");
const l = @import("launch.zig");
const waits = @import("waits.zig");

const Array = l.Array;
const Graph = l.Graph;

pub const mult = 4;
const most_rows = 128;

/// The threadgroups a row is cut into, and the threads of one.
pub const Cut = struct { slices: c_int = 24, threads: c_int = 512 };

/// How the threadgroups share a call. Each sums in an order of its own, so a row has the same words within one form, not in two.
pub const Form = union(enum) {
    /// One launch, for up to 128 rows.
    row: Cut,
    /// Two launches: the mixes of each eight rows in so many slices, which read the mixes' weights once for the eight, then each row's sums.
    eight: c_int,

    /// A decode step's rows need small slices to keep all cores busy. A prompt's do not, and each slice reads all of its rows' `y`.
    pub fn of(rows: c_int) Form {
        return if (rows <= 16) .{ .row = .{} } else .{ .eight = if (rows <= most_rows) 16 else 4 };
    }
};

/// Let a small target round use the eight-gate mix of a larger group.
/// Form.of chooses sixteen slices throughout this interval.
pub fn smallPairs(users: usize, rows: usize) bool {
    return users >= 2 and users <= 4 and rows >= 17 and rows <= 40;
}

/// Short prompt passes use pairs on the same slices as the ordinary mix.
pub fn promptPairs(rows: usize) bool {
    return rows >= 128 and rows <= round_most;
}

/// The rows' streams and what the last sublayer adds to them: `h[i] + gates[4 + i] * rms_norm(y, norm)`.
pub const Streams = struct {
    /// F32 `[R, 4, D]`.
    h: Array,
    /// F32 `[R, 8]`, as `enter` gives them.
    gates: Array,
    /// The sublayer's output before its own norm, BF16 `[R, D]`, and that norm's weight F32 `[D]`.
    y: Array,
    norm: Array,
    /// `y` is the ranks' sum as the link gives it, and its one reader waits for it itself (`waits.zig`). One row, or a few.
    waits: bool = false,
    large: bool = false,
    /// `h` is a buffer that `enter` made and that no launch but the next `enter` reads. That one may write the new streams over it (`in_place`).
    own: bool = false,
};

/// One hyper-connection's weights, F32.
pub const Site = struct {
    /// `[8, 4 D]`; the head's `[4, 4 D]`.
    mixes: Array,
    /// `[2]` and `[8]`; the head's `[1]` and `[4]`.
    scale: Array,
    base: Array,
    /// The norm of the sublayer's input, `[D]`; the head's is the model's last.
    norm: Array,
};

pub const Eps = struct { norm: f32, hc: f32, magnitude: f32 };

pub const Entered = struct {
    /// The sublayer's normed input, BF16 `[R, D]`.
    x: Array,
    /// The streams, for `Streams` with the sublayer's output.
    h: Array,
    gates: Array,
    /// For `Streams.own`.
    own: bool = false,

    /// An array that `enter`'s own launch made, for who asks which stream and launch that was (`rows.landed`). Written in place `h` is the array of
    /// a layer before, handed over long ago: MLX knows no stream of it any more and would take the link's.
    pub fn made(e: *const Entered) Array {
        return if (in_place and e.own) e.gates else e.h;
    }
};

pub const Refusal = enum { no_gpu, width, formats };

pub fn streamsRefusal(s: kit.mlx_ops.Stream, x: Streams) ?Refusal {
    const sh = kit.mlx_ops.shape(x.h);
    if (sh.len != 3 or sh[0] < 1 or sh[1] != mult) return .formats;
    const r = sh[0];
    const d = sh[2];
    if (d < 1024 or @rem(d, 1024) != 0 or @rem(mult * d, (Cut{}).slices) != 0) return .width;
    if (!l.is(x.h, .float32, sh) or !l.is(x.gates, .float32, &.{ r, 2 * mult }) or !l.is(x.y, .bfloat16, &.{ r, d }) or !l.is(x.norm, .float32, &.{d})) return .formats;
    return if (kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(s)) null else .no_gpu;
}

pub fn refusal(s: kit.mlx_ops.Stream, x: Streams, site: *const Site) ?Refusal {
    const why = streamsRefusal(s, x);
    if (why != null and why != .no_gpu) return why;
    const d = kit.mlx_ops.shape(x.h)[2];
    const m = kit.mlx_ops.shape(site.mixes);
    if (m.len != 2 or (m[0] != mult and m[0] != 2 * mult)) return .formats;
    const fits = l.is(site.mixes, .float32, &.{ m[0], mult * d }) and l.is(site.scale, .float32, &.{@divExact(m[0], mult)}) and
        l.is(site.base, .float32, &.{m[0]}) and l.is(site.norm, .float32, &.{d});
    return if (fits) why else .formats;
}

const inputs = [_][*:0]const u8{ "y", "y_norm", "gates_in", "stream_in", "eps" };

const row_inputs = inputs ++ [_][*:0]const u8{ "fn", "scale", "base", "x_norm", "counter" };
const row_outputs = [_][*:0]const u8{ "x", "gates", "stream", "parts" };
pub var row_kernel: l.Kernel = .{ .name = "hy41tp_hc_row", .inputs = &row_inputs, .outputs = &row_outputs, .body = @embedFile("kernels/hc_row.metal") };
/// For one row, or a few. It reads `stream_in` after it has written `stream`. MLX gives each output of such a launch a buffer of its own (`CustomKernel::eval_gpu`).
pub var row_one_kernel: l.Kernel = .{ .name = "hy41tp_hc_row_one", .inputs = &row_inputs, .outputs = &row_outputs, .body = @embedFile("kernels/hc_row_one.metal") };
const five_outputs = row_outputs ++ [_][*:0]const u8{"coeff"};
/// The same, whose last threadgroup also gives `coeff`.
pub var row_five_kernel: l.Kernel = .{ .name = "hy41tp_hc_row_five", .inputs = &row_inputs, .outputs = &five_outputs, .body = @embedFile("kernels/hc_row_one.metal") ++ @embedFile("kernels/hc_row_five.metal") };
pub const row_wait_text = waits.waiting(@embedFile("kernels/hc_row_one.metal"), "const uint lane = thread_index_in_simdgroup", &.{
    .{ "y[row * D + d]", "landed[d]", 2 },
    .{ "((const device bfloat4*)y)[(row * D + d) / 4]", "landed4[d / 4]", 1 },
});
/// `row_one_kernel` that waits for `y`.
pub var row_wait_kernel: l.Kernel = .{ .name = "hy41tp_hc_row_wait", .inputs = &row_inputs, .outputs = &row_outputs, .body = row_wait_text, .header = waits.header };

/// Each threadgroup of a few rows takes its own row.
pub const rows_prologue = waits.replaced(waits.prologue, "mlxserve_wait_get(y, 4 * i", "mlxserve_wait_get(y, uint(row) * D + 4 * i", 4);
fn ofRows(comptime text: []const u8) [:0]const u8 {
    return waits.replaced(text, waits.prologue, rows_prologue, 1);
}
/// `row_one_kernel` that waits for `y`, for a few rows.
pub var rows_again_wait_kernel: l.Kernel = .{ .name = "hy41tp_hc_rows_again_wait", .inputs = &row_inputs, .outputs = &row_outputs, .body = rows_again_wait_text, .header = waits.header };
pub const rows_again_wait_text = ofRows(row_wait_text);

/// `row_five_kernel` that waits for `y`, and behind its NT threadgroups those of q_a's and kv_a's products of the five rows (`five.metal`). Metal
/// gives a launch one size of threadgroup, so a product's has 16 simdgroups here.
pub var five_wait_kernel: l.Kernel = .{
    .name = "hy41tp_hc_five_wait",
    .inputs = &(row_inputs ++ [_][*:0]const u8{ "q_w", "q_s", "q_b", "kv_w", "kv_s", "kv_b" }),
    .outputs = &(five_outputs ++ [_][*:0]const u8{ "q_rows", "kv_rows" }),
    .body = five_wait_text,
    .header = waits.header,
};
var five_wait_plain_kernel: l.Kernel = .{
    .name = "hy41tp_hc_five_wait_bf16",
    .inputs = &(row_inputs ++ [_][*:0]const u8{ "q_w", "kv_w" }),
    .outputs = &(five_outputs ++ [_][*:0]const u8{ "q_rows", "kv_rows" }),
    .body = l.bf16 ++ five_wait_text,
    .header = waits.header,
};
pub const five_wait_text = joined: {
    const at = "const uint lane = thread_index_in_simdgroup";
    break :joined l.edited(row_wait_text, at, "if (g >= NT) {\n" ++ five_part ++ "return;\n}\n" ++ at) ++ @embedFile("kernels/hc_row_five.metal");
};
const five_part = waits.replaced(
    waits.replaced(@embedFile("kernels/five.metal"), "y_norm[d] * float(y[d])", "y_norm[d] * float(landed[d])", 1),
    "const int e = (int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup)) * OUTS;",
    @embedFile("kernels/five_part.metal"),
    1,
);
var mix_kernel: l.Kernel = .{ .name = "hy41tp_hc_mix", .inputs = &(inputs ++ .{"fn"}), .outputs = &.{ "stream", "parts" }, .body = @embedFile("kernels/hc_mix.metal"), .header = mix_header };
/// The same words in less time: the squares' loop, one float a turn, is unrolled, and a slice, which lies within one stream, takes its gate once
/// and its columns two at a time. 20 us less a launch in 16 slices, 28 to 31 in 4.
var mix_pairs_kernel = [2]l.Kernel{ mixPairs("hy41tp_hc_mix_pairs16", "unroll(full)"), mixPairs("hy41tp_hc_mix_pairs4", "unroll_count(4)") };
const round_most = 384;
/// Whether such a call writes the new streams over the old where `Streams.own` lets it: those lines are in the cache, a new buffer's are not. Same words.
/// MLX is not told of that write. The order holds without it: the close reads this launch's `parts`, and the next launch on these streams the close's gates.
/// Only a test turns it off.
pub var in_place = true;
/// Launches that did.
pub var placed: usize = 0;
var place_kernel: l.Kernel = .{ .name = "hy41tp_hc_place", .inputs = &(inputs ++ .{"fn"}), .outputs = &.{"parts"}, .body = place_text, .header = mix_header };
const place_text = l.edited(pairsText("unroll_count(4)"), "*(device float2*)(stream + r * K", "*(device float2*)(stream_in + r * K");
const mix_header = "#include <metal_simdgroup_matrix>\n";
fn mixPairs(comptime name: [:0]const u8, comptime unroll: []const u8) l.Kernel {
    return .{ .name = name, .inputs = &(inputs ++ .{"fn"}), .outputs = &.{ "stream", "parts" }, .body = pairsText(unroll), .header = mix_header };
}
fn pairsText(comptime unroll: []const u8) [:0]const u8 {
    const squares = l.edited(@embedFile("kernels/hc_mix.metal"), "  if (r0 + sg < rows) for (int d = lane;", "  if (r0 + sg < rows)\n#pragma clang loop unroll_count(32)\n  for (int d = lane;");
    const gate = l.edited(squares, "for (int k0 = first; k0 < first + KS; k0 += 8) {",
        \\static_assert(NT % HC == 0, "a slice within one stream");
        \\const int jh = slice / (NT / HC);
        \\const float gate = gates_in[r * 8 + HC + jh];
        \\
    ++ "#pragma clang loop " ++ unroll ++ "\nfor (int k0 = first; k0 < first + KS; k0 += 8) {");
    return l.edited(gate,
        \\  if (live) for (int j = 0; j < 2; ++j) {
        \\    const int k = k0 + mc + j, d = k % D;
        \\    v[j] = fma(gates_in[r * 8 + HC + k / D], y_norm[d] * (float(y[r * D + d]) * yinv[mr]), stream_in[r * K + k]);
        \\    stream[r * K + k] = v[j];
        \\  }
    ,
        \\  if (live) {
        \\    const int d = k0 + mc - jh * D;
        \\    const float2 yy = float2(float(y[r * D + d]), float(y[r * D + d + 1])), nn = float2(y_norm[d], y_norm[d + 1]);
        \\    v = fma(float2(gate), nn * (yy * yinv[mr]), *(const device float2*)(stream_in + r * K + k0 + mc));
        \\    *(device float2*)(stream + r * K + k0 + mc) = v;
        \\  }
    );
}
var close_kernel: l.Kernel = .{ .name = "hy41tp_hc_close", .inputs = &.{ "parts", "stream", "eps", "scale", "base", "x_norm" }, .outputs = &.{ "x", "gates" }, .body = @embedFile("kernels/hc_close.metal") };
var stream_kernel: l.Kernel = .{ .name = "hy41tp_hc_stream", .inputs = &inputs, .outputs = &.{"stream"}, .body = @embedFile("kernels/hc_stream.metal") };

fn epsArray(g: *Graph, e: Eps) !Array {
    return g.fromSlice(f32, &.{ e.norm, e.hc, e.magnitude }, &.{3});
}

/// The next sublayer's input, or the head's last hidden rows. Null where `refusal` names a reason.
pub fn enter(g: *Graph, x: Streams, site: *const Site, eps: Eps) !?Entered {
    if (refusal(g.s, x, site) != null) return null;
    return try enterBy(g, x, site, eps, .of(kit.mlx_ops.shape(x.h)[0]));
}

/// `enter` for a call that `refusal` serves, in the form `by`.
pub fn enterBy(g: *Graph, x: Streams, site: *const Site, eps: Eps, by: Form) !Entered {
    const sh = kit.mlx_ops.shape(x.h);
    const r = sh[0];
    const d = sh[2];
    const mix = kit.mlx_ops.shape(site.mixes)[0];
    const e = try epsArray(g, eps);
    const rows: l.Out = .{ &.{ r, d }, .bfloat16 };
    const gates: l.Out = .{ &.{ r, 2 * mult }, .float32 };
    switch (by) {
        .row => |cut| {
            const out = try rowLaunch(false, g, x, site, e, cut);
            return .{ .x = out[0], .gates = out[1], .h = out[2] };
        },
        .eight => |slices| {
            const eights = @divTrunc(r + 7, 8);
            const ints = [_]l.Int{ .{ "D", d }, .{ "MIX", mix }, .{ "NT", slices } };
            const parts: l.Out = .{ &.{ eights * slices, 72 }, .float32 };
            const at: l.Grid = .{ .grid = .{ slices * 256, l.filled(eights, slices, l.gpuCores()), 1 }, .group = 256 };
            const args = [_]Array{ x.y, x.norm, x.gates, x.h, e, site.mixes };
            // Measured with Hy4.1's streams, in 16 slices and in 4.
            const unrolled = (x.large or r > round_most) and (slices == 16 or slices == 4) and d == 3072 and mix == 2 * mult;
            const mixed: [2]Array = if (in_place and x.own and r > round_most and slices == 4 and d == 3072 and mix == 2 * mult) placed: {
                placed += 1;
                break :placed .{ x.h, (try l.launch(g, &place_kernel, &args, at, &ints, 1, .{parts}))[0] };
            } else try l.launch(g, if (unrolled) &mix_pairs_kernel[@intFromBool(slices == 4)] else &mix_kernel, &args, at, &ints, 2, .{ .{ sh, .float32 }, parts });
            if (unrolled and r <= round_most) forms.launched(.pairs);
            const out = try l.launch(g, &close_kernel, &.{ mixed[1], mixed[0], e, site.scale, site.base, site.norm }, .{ .grid = .{ l.filled(r, 1, l.gpuCores()) * 256, 1, 1 }, .group = 256 }, &ints, 2, .{ rows, gates });
            return .{ .x = out[0], .gates = out[1], .h = mixed[0], .own = true };
        },
    }
}

/// The launch of `Form.row`; `five`: with `coeff`, of one row that does not wait.
fn rowLaunch(comptime five: bool, g: *Graph, x: Streams, site: *const Site, e: Array, cut: Cut) ![if (five) 5 else 4]Array {
    const sh = kit.mlx_ops.shape(x.h);
    const r = sh[0];
    const d = sh[2];
    const mix = kit.mlx_ops.shape(site.mixes)[0];
    // The threadgroups of a row count themselves in here, so each launch needs its own.
    const counter = try g.fromSlice(u32, &@as([most_rows]u32, @splat(0)), &.{most_rows});
    const at: l.Grid = .{ .grid = .{ cut.slices * cut.threads, l.filled(r, cut.slices, l.gpuCores()), 1 }, .group = cut.threads };
    const few: usize = @intCast(r);
    std.debug.assert(!x.waits or (!five and r <= forms.most_rows));
    // The same sums as row_kernel. At 9..16 the sum has already landed.
    const extra = !five and d == 3072 and forms.extended(few, .streams);
    const again = forms.few(few) or extra;
    if (x.waits) forms.ran(.waited, few);
    if (again) forms.ran(.twice, few);
    const kernel = if (five)
        &row_five_kernel
    else if (r == 1)
        (if (x.waits) &row_wait_kernel else &row_one_kernel)
    else if (again)
        (if (x.waits) &rows_again_wait_kernel else &row_one_kernel)
    else
        &row_kernel;
    const outs = [_]l.Out{ .{ &.{ r, d }, .bfloat16 }, .{ &.{ r, 2 * mult }, .float32 }, .{ sh, .float32 }, .{ &.{ r * cut.slices, mix + 1 }, .float32 } };
    const result = try l.launch(g, kernel, &.{ x.y, x.norm, x.gates, x.h, e, site.mixes, site.scale, site.base, site.norm, counter }, at, &.{
        .{ "D", d }, .{ "MIX", mix }, .{ "NT", cut.slices }, .{ "TPG", cut.threads },
    }, if (five) 5 else 4, if (five) outs ++ [_]l.Out{.{ &.{8}, .float32 }} else outs);
    if (extra) forms.launched(.streams);
    return result;
}

/// `enter` for one row that `refusal` serves, and the numbers which join products of five rows to one of `x` (`five.zig`), F32 `[8]`.
pub fn enterFive(g: *Graph, x: Streams, site: *const Site, eps: Eps) !struct { Entered, Array } {
    const out = try rowLaunch(true, g, x, site, try epsArray(g, eps), .{});
    return .{ .{ .x = out[0], .gates = out[1], .h = out[2] }, out[4] };
}

/// Outputs of a product a threadgroup of `enterWithProducts` makes, two a simdgroup as `five.cut`.
pub const product_outputs = 32;

/// `enterFive` and the products of the five rows, F32 `[5, outputs]`, for `x.waits`: all that reads the sum in one launch.
pub fn enterWithProducts(g: *Graph, x: Streams, site: *const Site, eps: Eps, q: l.Packed, kv: l.Packed) !struct { Entered, Array, [2]Array } {
    const sh = kit.mlx_ops.shape(x.h);
    const d = sh[2];
    const cut: Cut = .{};
    const n = [2]c_int{ kit.mlx_ops.shape(q.w)[0], kit.mlx_ops.shape(kv.w)[0] };
    const counter = try g.fromSlice(u32, &@as([most_rows]u32, @splat(0)), &.{most_rows});
    const plain = q.scales.ctx == null;
    const common = [_]Array{ x.y, x.norm, x.gates, x.h, try epsArray(g, eps), site.mixes, site.scale, site.base, site.norm, counter };
    const args: []const Array = if (plain) &(common ++ [_]Array{ q.w, kv.w }) else &(common ++ [_]Array{ q.w, q.scales, q.biases, kv.w, kv.scales, kv.biases });
    const out = try l.launch(g, if (plain) &five_wait_plain_kernel else &five_wait_kernel, args, .{
        .grid = .{ (cut.slices + @divExact(n[0] + n[1], product_outputs)) * cut.threads, 1, 1 },
        .group = cut.threads,
    }, &.{
        .{ "D", d },     .{ "MIX", 2 * mult }, .{ "NT", cut.slices },                                     .{ "TPG", cut.threads },
        .{ "QN", n[0] }, .{ "KN", n[1] },      .{ "OUTS", @divExact(product_outputs * 32, cut.threads) }, .{ "SGS", @divExact(cut.threads, 32) },
    }, 7, .{
        .{ &.{ 1, d }, .bfloat16 }, .{ &.{ 1, 2 * mult }, .float32 }, .{ sh, .float32 }, .{ &.{ cut.slices, 2 * mult + 1 }, .float32 }, .{ &.{8}, .float32 }, .{ &.{ 5, n[0] }, .float32 }, .{ &.{ 5, n[1] }, .float32 },
    });
    return .{ .{ .x = out[0], .gates = out[1], .h = out[2] }, out[4], out[5..7].* };
}

/// The streams with the last sublayer's output in them, F32 `[R, 4, D]`: for a layer that adds to them itself. Null as `enter`.
pub fn settle(g: *Graph, x: Streams, eps: Eps) !?Array {
    if (streamsRefusal(g.s, x) != null) return null;
    const sh = kit.mlx_ops.shape(x.h);
    const out = try l.launch(g, &stream_kernel, &.{ x.y, x.norm, x.gates, x.h, try epsArray(g, eps) }, .{ .grid = .{ sh[0] * 256, 1, 1 }, .group = 256 }, &.{ .{ "D", sh[2] }, .{ "TPG", 256 } }, 1, .{.{ sh, .float32 }});
    return out[0];
}

/// Streams to which nothing is left to add.
pub fn settled(g: *Graph, h: Array) !Streams {
    const sh = kit.mlx_ops.shape(h);
    return .{ .h = h, .gates = try g.zeros(&.{ sh[0], 2 * mult }, .float32), .y = try g.zeros(&.{ sh[0], sh[2] }, .bfloat16), .norm = try g.zeros(&.{sh[2]}, .float32) };
}
