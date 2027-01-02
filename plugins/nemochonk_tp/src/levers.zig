//! The plugin's switches. Every speedup that keeps the arithmetic's precision is on. The LOSSY ones have a variable each and
//! are off: both ranks need the same values.
const std = @import("std");
const log = @import("mlx_serve").log;
const packed_row = @import("packed_row.zig");

/// How the dense weights are stored for narrow steps, beside their BF16.
pub const Pack = enum {
    off,
    /// The same values in 12 bits.
    bf12,
    /// LOSSY: a byte a value, for the trunk, the draft head and the LM head.
    int8,

    /// `packed_row`'s form: exponent bits a value keeps, or `INT8`; 0 packs nothing.
    pub fn bits(self: Pack) u5 {
        return switch (self) {
            .off => 0,
            .bf12 => 4,
            .int8 => packed_row.INT8,
        };
    }
};
pub const Mqa = enum { stock, tiled };
pub const Wire = enum { f32, bf16 };
pub const Gdp = enum { stock, block };
pub const Top = enum { sort, count };
pub const Score = enum { mma, nax };
/// `tiles`: a step of up to 32 rows runs on the matrix units.
pub const Router = enum { stock, fused, rows, tiles };
pub const Head = enum { stock, tiles };
/// LOSSY. The dense projections a prompt chunk runs in int8.
pub const Int8 = enum { off, mixer, ffn, dense };
/// LOSSY. A step of 9 to 32 rows reads fewer experts: a row's `best` strongest picks stay, as does an expert more than
/// `alone` rows picked. Each other pick moves to the row's next best expert among those, so a reply depends on the
/// requests it shares a step with.
pub const Vote = struct {
    /// 0: no vote.
    best: u8 = 0,
    alone: u8 = 1,

    /// "4", or "4,2" with `alone`: 1 to 9 picks, 1 to 8 rows. Anything else is off.
    fn parse(raw: ?[]const u8) Vote {
        const v = raw orelse return .{};
        if (v.len == 0 or std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "0")) return .{};
        var parts = std.mem.splitScalar(u8, v, ',');
        const out: Vote = .{
            .best = std.fmt.parseInt(u8, parts.next().?, 10) catch 0,
            .alone = if (parts.next()) |p| std.fmt.parseInt(u8, p, 10) catch 0 else 1,
        };
        if (out.best >= 1 and out.best <= 9 and out.alone >= 1 and out.alone <= 8 and parts.next() == null) return out;
        log.err("[nemochonk_tp] unknown expert vote '{s}', using off\n", .{v});
        return .{};
    }

    pub fn serves(self: Vote, rows: c_int) bool {
        return self.best != 0 and rows > 8 and rows <= 32;
    }
};

/// The fields are what a test turns off to compare a kernel with the one it stands in for.
pub const Levers = struct {
    pack: Pack = .bf12,
    /// The routed experts run while the mixer's sum is on the link.
    overlap: bool = true,
    mqa: Mqa = .tiled,
    wire: Wire = .bf16,
    /// The experts' sum of a prompt chunk crosses on its own.
    split: bool = true,
    /// A prompt chunk runs as two halves, one computing while the other's sums cross.
    halves: bool = true,
    /// The shortest chunk that does. Each half reads nearly every expert's weights, so under this the second read takes
    /// longer than the sums it hides. On two M5 Ultra behind 24,000 tokens and more a chunk of 1,000 rows took 437 ms
    /// whole and 466 in halves, one of 2,000 rows 743 and 723: a line through each pair meets near 1,600.
    halves_from: u32 = 1536,
    weigh: bool = true,
    gdp: Gdp = .block,
    top: Top = .count,
    score: Score = .nax,
    act: bool = true,
    router: Router = .tiles,
    head: Head = .tiles,
    gates: bool = true,
    verify: bool = true,
    /// The new rows of all users in one attention launch.
    users: bool = true,
    /// A step of 9 to 32 rows sorts its picks and finds the runs of each expert in one launch.
    route: bool = true,
    vote: Vote = .{},
    int8: Int8 = .off,

    /// These with other values for the named fields.
    pub fn with(self: Levers, changes: anytype) Levers {
        var out = self;
        inline for (@typeInfo(@TypeOf(changes)).@"struct".field_names) |name| @field(out, name) = @field(changes, name);
        return out;
    }

    /// Whether a prompt chunk of `rows` runs as two halves.
    pub fn halved(self: Levers, rows: c_int) bool {
        return self.halves and rows >= self.halves_from and @import("halves.zig").firstRows(@intCast(rows)) > 0;
    }

    /// Whether the experts' sum crosses on its own. A decode step keeps one message.
    pub fn splits(self: Levers, rows: c_int) bool {
        return self.split and rows > 32;
    }

    /// What every rank must have alike: the plugin's build, the chip (its generation picks kernels) and the switches a user sets.
    pub fn words(self: Levers) Words {
        var build = std.hash.Crc32.init();
        inline for (step_files) |name| build.update(@embedFile(name));
        var chip: [64]u8 = undefined;
        build.update(@import("mlx_serve").mlx_device.gpuArchitecture(&chip) orelse "");
        return .{ @bitCast(build.final()), @backingInt(self.pack), @backingInt(self.int8), self.vote.best, self.vote.alone };
    }
};

pub const Words = [5]i32;

/// The files that decide what a step sends and what it adds up. All but the tests'.
const step_files = .{
    "../build.zig.zon",                    "../config.zig",                              "../plugin.zig",                       "decode_rows.zig",
    "draft.zig",                           "dsa.zig",                                    "gdp.zig",                             "halves.zig",
    "head_cache.zig",                      "kernel_text.zig",                            "kernels.zig",                         "levers.zig",
    "own_pool.zig",
    "moe.zig",                             "mtp.zig",                                    "packed_row.zig",                      "profile.zig",
    "prompt_kernels.zig",                  "rank_bytes.zig",                             "tp.zig",                              "vision.zig",
    "weights.zig",                         "wide_residual.zig",                          "sdk/dsa_nax.zig",                     "sdk/gate_gemm.zig",
    "sdk/gather_qmm_nax.zig",              "sdk/mxfp8_qmv.zig",                          "sdk/state_rows.zig",                  "sdk/tall_gemm.zig",
    "kernels/dense_tile.metal",            "kernels/dsa_indexer_nax.metal",              "kernels/dsa_pick.metal",              "kernels/dsa_pick_header.metal",
    "kernels/dsa_rows.metal",              "kernels/dsa_sparse_nax.metal",               "kernels/dsa_sparse_nax_header.metal", "kernels/expert_route.metal",
    "kernels/expert_vote.metal",           "kernels/expert_weigh.metal",                 "kernels/gate_gemm_loop.metal",        "kernels/gate_gemm_nt.metal",
    "kernels/gather_qmm_nax_mapped.metal", "kernels/gather_qmm_nax_mapped_header.metal", "kernels/gdp_block.metal",             "kernels/gdp_decode.metal",
    "kernels/gdp_decode_header.metal",     "kernels/gdp_gates.metal",                    "kernels/gdp_gram.metal",              "kernels/packed_bf16_row.metal",
};

test "nemochonk levers: the build word covers every file but the tests' own" {
    const tests = [_][]const u8{ "contract.zig", "draft_test.zig", "gdp_test.zig", "proof_test.zig", "sdk/contract_kit.zig", "sdk/pack_dir.zig", "sdk/test_cache.zig" };
    const io = std.testing.io;
    for ([_][2][]const u8{ .{ "src", "" }, .{ "src/sdk", "sdk/" }, .{ "src/kernels", "kernels/" } }) |at| {
        var dir = try std.Io.Dir.cwd().openDir(io, at[0], .{ .iterate = true });
        defer dir.close(io);
        var it = dir.iterate();
        files: while (try it.next(io)) |e| {
            if (e.kind != .file) continue;
            var buf: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ at[1], e.name });
            for (tests) |t| if (std.mem.eql(u8, t, name)) continue :files;
            inline for (step_files) |known| if (std.mem.eql(u8, known, name)) continue :files;
            std.debug.print("{s} is in neither list\n", .{name});
            return error.FileNotCovered;
        }
    }
}

/// Every speedup off: the reference a test compares with.
pub const stock: Levers = .{
    .pack = .off,
    .overlap = false,
    .mqa = .stock,
    .wire = .f32,
    .split = false,
    .halves = false,
    .halves_from = 0,
    .weigh = false,
    .gdp = .stock,
    .top = .sort,
    .score = .mma,
    .act = false,
    .router = .stock,
    .head = .stock,
    .gates = false,
    .verify = false,
    .users = false,
    .route = false,
};

pub var active: Levers = .{};

fn variable(comptime name: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// `NEMOCHONK_TP_FAST=on` (or 1): LOSSY 8-bit weights in decode steps and prompt chunks.
fn from(fast: ?[]const u8, vote: ?[]const u8) Levers {
    var l: Levers = .{ .vote = .parse(vote) };
    const f = fast orelse return l;
    if (std.mem.eql(u8, f, "on") or std.mem.eql(u8, f, "1")) {
        l.pack = .int8;
        l.int8 = .dense;
    } else if (f.len > 0 and !std.mem.eql(u8, f, "off") and !std.mem.eql(u8, f, "0")) log.err("[nemochonk_tp] unknown NEMOCHONK_TP_FAST '{s}', using off\n", .{f});
    return l;
}

/// The switches a load will use, for the memory bill that comes before it.
pub fn asked() Levers {
    // A test picks its own.
    if (@import("builtin").is_test) return active;
    return from(variable("NEMOCHONK_TP_FAST"), variable("NEMOCHONK_TP_EXPERT_VOTE"));
}

pub fn load() void {
    active = asked();
    log.info("[nemochonk_tp] weights={t} prompt weights={t} expert vote={d},{d}\n", .{ active.pack, active.int8, active.vote.best, active.vote.alone });
}

test "nemochonk levers: every speedup is on, and FAST adds only the 8-bit weights" {
    try std.testing.expectEqual(Levers{}, from(null, null));
    try std.testing.expectEqual(Levers{ .pack = .int8, .int8 = .dense }, from("on", null));
    for ([_][]const u8{ "", "off", "0", "of" }) |v| try std.testing.expectEqual(Levers{}, from(v, null));
    try std.testing.expect(!(Levers{}).splits(32) and (Levers{}).splits(33) and !stock.splits(2048));
}

test "nemochonk levers: a chunk runs in halves from the width where that pays" {
    const l: Levers = .{};
    for ([_]c_int{ 1, 31, 200, 1024, 1535 }) |rows| try std.testing.expect(!l.halved(rows));
    for ([_]c_int{ 1536, 2000, 2048, 4096 }) |rows| try std.testing.expect(l.halved(rows));
    // The arm that turns halves on by itself, as the tests of the halves do, cuts every chunk that can be cut.
    try std.testing.expect(!stock.halved(4096) and stock.with(.{ .halves = true }).halved(128) and !stock.with(.{ .halves = true }).halved(127));
}

test "nemochonk levers: an expert vote names the picks a row keeps, and only 9 to 32 rows take it" {
    try std.testing.expectEqual(Vote{ .best = 4 }, Vote.parse("4"));
    try std.testing.expectEqual(Vote{ .best = 5, .alone = 2 }, Vote.parse("5,2"));
    for ([_]?[]const u8{ null, "", "off", "0", "10", "4,0", "4,9", "4,", "4,1,1", "on" }) |v| try std.testing.expectEqual(Vote{}, Vote.parse(v));
    for ([_]c_int{ 1, 8, 33, 2048 }) |rows| try std.testing.expect(!(Vote{ .best = 4 }).serves(rows));
    for ([_]c_int{ 9, 32 }) |rows| try std.testing.expect((Vote{ .best = 4 }).serves(rows) and !(Vote{}).serves(rows));
}
