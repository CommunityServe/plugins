//! How a prompt's pass runs, by its rows: whether it is cut in two halves where it would run whole, and how its sums cross between the Macs. One
//! table for all of it, from runs of the pair that read the same texts in every form (`table`). On the release fixture no form but `share` changed a
//! bit of the logits or the kept state at 1,024, 2,048 and 4,096 rows (M5 Ultra, 29 December).

const std = @import("std");
const log = @import("mlx_serve").log;

pub const Form = struct {
    /// Two halves that overlap on the link. Acts from 2,048 to 6,416 rows, normally excluding the first 16 past a multiple of 256; a longer pass has its own
    /// halves. A half has other rows than the pass, so off a multiple of 256 it rounds unlike a whole one.
    cut: bool = false,
    /// The Macs share the pass's rows, also where it would run whole on both. Each takes its own through the router and the query projection with
    /// the kernels their number gives, so the pass rounds unlike a whole one. Its own query heads and its rows of the shared expert run under the
    /// exchange that brings the other's. Acts in an uncut pass of more than 256 rows, normally excluding the first 16 past a multiple of 256.
    share: bool = false,
    /// Each Mac sends only the rows the other one owns. Acts up to 8,192 rows where the Macs share the rows.
    scatter: bool = false,
    /// Behind the encoder only the compressor's rows and the replayed ones cross. Acts in an uncut pass whose rows the Macs share.
    ced: bool = false,
    /// Each Mac's own rows run in two pieces of whole spans. The first piece goes on to the experts while attention's last spans run. Where no round of
    /// the writers rides in the pass, the experts' sum crosses in the same pieces and the next layer starts on the first. Acts in an uncut shared pass.
    pieces: bool = false,
};

pub const Line = struct { from: usize, form: Form };

/// A line holds from its rows on up to the next line. Below the first a pass keeps the plain form.
/// Two M5 Ultra, 29 December, 1,500 to 8,000 new tokens behind a kept chat of 33,200, one load, ms to the first token against the plain form, 95 %:
/// cut and scatter -2.6 (1.7) at 2,500, -23.6 (2.6) at 3,000, -14.5 (3.8) at 3,500, -50.6 (3.6) at 4,090, -63.9 (2.0) at 4,200, -75.6 (3.2) at 5,000,
/// -70.0 (7.0) at 5,600, -111.6 (10.3) at 6,200; scatter and ced -35.9 (3.8) at 3,500, -31.5 (3.6) at 4,090, less than the cut from there on.
/// Another load of the same day, 300 to 3,500 new tokens: share, scatter and ced +21.4 (0.6) at 300, -0.5 (0.5) at 500, +5.8 (0.7) at 750, -8.8 (0.6) at
/// 1,000, -7.8 (0.9) at 1,300, -6.2 (0.9) at 1,600, -24.7 (0.8) at 2,000, -37.2 (1.1) at 2,500, -40.0 (1.0) at 3,000, -41.4 (1.3) at 3,500; there cut and
/// scatter -0.5 (1.1) at 2,500, -23.8 (1.0) at 3,000, -14.8 (1.3) at 3,500, scatter and ced alone -35.8 (1.3) at 3,500.
/// A line stands only where its form was surely faster at two neighbouring sizes. At 8,000 scatter alone was 3.3 ms (1.8) faster and 14 (11) slower in
/// another load, so nothing is sure there.
const shared: Form = .{ .share = true, .scatter = true, .ced = true };
/// One load of 2 January, one user behind 33,200 kept tokens, against `shared`, ms with their 95 % range: the experts' input in pieces -3.8 (-5.1 to -2.5)
/// at 2,000 and 2,100, -8.8 (-9.7 to -7.8) at 2,900 to 3,700; the experts' sum on top -1.6 (-2.6 to -0.7) and -7.0 (-8.9 to -5.1). For 28 writers a
/// prompt of 3,000 rows cost 10.3 (4.0 to 18.1) less with the input in pieces, and the sum in pieces alone made it 7.6 (-0.6 to +14.5) dearer.
const in_pieces: Form = .{ .share = true, .scatter = true, .ced = true, .pieces = true };
const table = [_]Line{
    .{ .from = 996, .form = shared },
    // The first Mac has 768 rows and the second few: up to 3 ms slower than whole up to about 1,100 rows (calculated from the sizes around it).
    .{ .from = 1025, .form = .{} },
    .{ .from = 1116, .form = shared },
    // From here on every piece has more than a span's 256 rows, and no word changes: MLX can add the products of fewer in another order (`RowCut`).
    .{ .from = 1793, .form = in_pieces },
    // From here on a cut pass's first half has 2,048 rows, as at 4,090, where the cut brought 50.6 ms. Sharing was not timed past 3,500.
    .{ .from = 3840, .form = .{ .cut = true, .scatter = true } },
    // Past the cut's last rows: a longer pass has halves of its own.
    .{ .from = 6417, .form = .{} },
};

/// For a test: the two Macs' rows of what ran under an exchange change places.
pub var swapped: enum { none, heads, act } = .none;

/// For a test: every pass keeps its rows in one piece.
pub var whole = false;

/// For tests: the layers that took each half of `Form.pieces`, both Macs' together.
pub var ran: struct { inputs: usize = 0, sums: usize = 0 } = .{};

var forced: ?Form = null;
var logged = false;

/// For tests: every pass takes this form, null for the table's.
pub fn force(form: ?Form) void {
    forced = form;
}

/// The form of a pass of `rows` rows. Its halves ask with the pass's rows, not with their own.
pub fn of(rows: usize) Form {
    var form = forced orelse pick(&table, rows);
    if (whole) form.pieces = false;
    return form;
}

fn pick(lines: []const Line, rows: usize) Form {
    var form: Form = .{};
    for (lines) |l| if (rows >= l.from) {
        form = l.form;
    };
    return form;
}

pub fn count(comptime half: enum { inputs, sums }) void {
    if (@import("builtin").is_test) _ = @atomicRmw(usize, &@field(ran, @tagName(half)), .Add, 1, .monotonic);
}

pub fn note(rows: usize) void {
    const f = of(rows);
    if (logged or std.meta.eql(f, .{})) return;
    log.info("[dsv41-prompt-forms] a pass of {d} rows: cut {}, share {}, scatter {}, ced {}, pieces {}\n", .{ rows, f.cut, f.share, f.scatter, f.ced, f.pieces });
    logged = true;
}

test "dsv41_tp prompt forms: a line holds up to the next one, with plain rows before the first" {
    const t = std.testing;
    const lines = [_]Line{ .{ .from = 1024, .form = .{ .share = true } }, .{ .from = 2048, .form = .{ .cut = true, .scatter = true } }, .{ .from = 6417, .form = .{} } };
    for ([_]usize{ 1, 1023, 1024, 2047, 2048, 6416, 6417, 32768 }, [_]Form{ .{}, .{}, lines[0].form, lines[0].form, lines[1].form, lines[1].form, .{}, .{} }) |rows, want| {
        try t.expectEqual(want, pick(&lines, rows));
    }
    for ([_]usize{ 1, 1500, 3000, 6200, 8000, 32768 }) |rows| try t.expectEqual(pick(&table, rows), of(rows));
}

test "dsv41_tp prompt forms: each size the pair was timed at has the form that was surely fastest there" {
    const t = std.testing;
    const cut: Form = .{ .cut = true, .scatter = true };
    // New tokens. The last four are a step of their own; behind a kept chat the pass has the chat's last four rows for them.
    for ([_]struct { Form, []const usize }{
        .{ .{}, &.{ 300, 500, 750, 7000, 8000 } },
        .{ shared, &.{ 1000, 1300, 1600 } },
        .{ in_pieces, &.{ 2000, 2100, 2500, 2900, 3000, 3500, 3700 } },
        .{ cut, &.{ 4090, 4200, 5000, 5600, 6200 } },
    }) |c| for (c[1]) |tokens| for ([_]usize{ 4, 0 }) |less| try t.expectEqual(c[0], of(tokens - less));
    // Where the first Mac's part is more than twice the second's.
    for ([_]usize{ 1025, 1041, 1100, 1115 }) |rows| try t.expectEqual(Form{}, of(rows));
}

test "dsv41_tp prompt forms: the table's lines ascend, and none asks for what its pass cannot do" {
    var last: usize = 0;
    for (table) |l| {
        try std.testing.expect(l.from > last);
        try std.testing.expect(!l.form.cut or !l.form.ced and !l.form.share);
        try std.testing.expect(!l.form.pieces or l.form.share and l.form.scatter);
        last = l.from;
    }
}
