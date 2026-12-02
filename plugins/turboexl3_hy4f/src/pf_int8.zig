//! `TURBOEXL3_HY4F_PF_INT8` (a plugin option, read at load; NOT EXACT; unset, empty or `0`: the exact prefill, the
//! default): turboexl3's int8 prefill GEMMs for the routed experts at prompt rows, on Hy4-flash's MUL1 packs
//! (turboderp/Hy4-flash-exl3) and MCG packs. Each activation goes in as int8, the products are int8 MMAs into int32
//! sums, and each GEMM's epilogue rebuilds the weight:
//! - MUL1: the deferred map's byte sum t (0..1005) as the int8 q = round((t - 510) / 4), rebuilt as 4 A q + (c A + C) at
//!   the centered c = 509.5 (`Config.pf_int8_c2` 1019; turboexl3's int8_center.zig: mean +0.000004, rms 0.007570 of a
//!   unit of t);
//! - MCG: the codeword's weight w as int8 rint(w 127 / 3.94921875) at that one scale (turboexl3's int8_mcg.zig).
//! Levels:
//! - 1: a scale each activation 128-block (`Config.pf_int8` 1);
//! - 2: one scale a row (`Config.pf_int8` 2; a row of 1536 is 12 blocks, so it fits).
//! Trunk linears, decode and verify rows stay exact. turboexl3's src/models/hy4f/hy4f_int8_test.zig holds each scheme to
//! the exact chain at Hy4's routed geometry under both codebooks, with a red check that must miss the bar. MLX-free.

const std = @import("std");

/// `TURBOEXL3_HY4F_PF_INT8`'s level: 1 or 2
pub const PfInt8 = struct {
    level: u8,

    pub const name = "TURBOEXL3_HY4F_PF_INT8";

    /// The level a value names: `1` or `2`; anything else error.Hy4fPfInt8Switch.
    pub fn parse(s: []const u8) !PfInt8 {
        if (s.len == 1 and (s[0] == '1' or s[0] == '2')) return .{ .level = s[0] - '0' };
        return error.Hy4fPfInt8Switch;
    }

    /// The option's level: null when unset, empty or `0`; a value `parse` refuses refuses the load by name.
    pub fn read(env: *const fn ([:0]const u8) ?[]const u8) !?PfInt8 {
        const v = env(name) orelse return null;
        if (v.len == 0 or std.mem.eql(u8, v, "0")) return null;
        return try parse(v);
    }

    /// turboexl3's routed scheme (`Config.pf_int8`)
    pub fn routed(p: PfInt8) u8 {
        return p.level;
    }

    /// The level in the load line's words.
    pub fn words(p: PfInt8) []const u8 {
        return if (p.level == 2) "the routed experts at one scale a row" else "the routed experts at a scale each activation 128-block";
    }
};

/// turboexl3's weight center (`Config.pf_int8_c2`, doubled) for a pack's codebook: MUL1 the centered 509.5 (1019); MCG
/// its one center (1020, which its GEMMs never read: the codebook is symmetric)
pub fn centerOf(mul1: bool) u16 {
    return if (mul1) 1019 else 1020;
}

/// The load line: `{d}` the level, `{s}` its words, `{s}` the codebook, `{s}` the weights' rebuild
pub const line = "[turboexl3_hy4f] TURBOEXL3_HY4F_PF_INT8={d}: the prefill's routed gate, up and down GEMMs on int8, {s}; {s} weights {s} (turboexl3's Config.pf_int8 and pf_int8_c2; NOT EXACT; trunk, decode and verify rows exact)\n";

/// The rebuild's words in the load line, for a pack's codebook
pub fn rebuildWords(mul1: bool) []const u8 {
    return if (mul1) "on the deferred map, centered at 509.5" else "at one scale";
}

/// The refusal's words
pub const refused = "[turboexl3_hy4f] {s}: TURBOEXL3_HY4F_PF_INT8 takes 1 (the routed experts on int8, a scale each 128-block) or 2 (one scale a row); unset or 0: the exact prefill. The load is refused\n";

test "turboexl3_hy4f pf int8: TURBOEXL3_HY4F_PF_INT8 takes 1 or 2 (unset, empty and 0: exact); anything else refuses by the switch's name; MUL1 at the 509.5 center" {
    const t = std.testing;
    for ([_][]const u8{ "1", "2" }) |v| try t.expectEqual(PfInt8{ .level = v[0] - '0' }, try PfInt8.parse(v));
    for ([_][]const u8{ "", "0", "3", "4", "5", "12", "01", " 1", "-1", "on", "int8", "1 " }) |v| try t.expectError(error.Hy4fPfInt8Switch, PfInt8.parse(v));
    try t.expectEqual(@as(u8, 1), (PfInt8{ .level = 1 }).routed());
    try t.expectEqual(@as(u8, 2), (PfInt8{ .level = 2 }).routed());
    try t.expectEqual(@as(u16, 1019), centerOf(true));
    try t.expectEqual(@as(u16, 1020), centerOf(false));
    const Env = struct {
        var v: ?[]const u8 = null;
        fn get(n: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, n, "TURBOEXL3_HY4F_PF_INT8")) v else null;
        }
    };
    try t.expectEqual(@as(?PfInt8, null), try PfInt8.read(&Env.get));
    for ([_][]const u8{ "", "0" }) |off| {
        Env.v = off;
        try t.expectEqual(@as(?PfInt8, null), try PfInt8.read(&Env.get));
    }
    Env.v = "2";
    try t.expectEqual(@as(?PfInt8, .{ .level = 2 }), try PfInt8.read(&Env.get));
    Env.v = "x";
    try t.expectError(error.Hy4fPfInt8Switch, PfInt8.read(&Env.get));
}
