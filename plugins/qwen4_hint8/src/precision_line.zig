//! The load line that states the precision of what this load serves. It has two parts:
//!
//! - `levers`: the resolved state of every path that rounds below the pack's dtype (int8 attention, int8 router,
//!   quantized activations) or that does not repeat (the float-atomic MoE scatter, the fused PLE kernels), each as the
//!   code reads it, after `qwen4_hint8.env` and the process environment. `int8_qk` is the host's `--int8-qk` flag,
//!   which gates the kit's dense int8 QK attention.
//! - `env`: every `MLX_SERVE_QWEN4_*`, `QWEN4_*` and `TNX_*` variable that is set, sorted by name. Every other lever
//!   reads one of these names over a code default, so the binary plus this list names the whole composition.
//!
//! The settings registry replaces this line with its own load line (one row per switch, with its class).

const std = @import("std");
const builtin = @import("builtin");

pub const prefixes = [_][]const u8{ "MLX_SERVE_QWEN4_", "QWEN4_", "TNX_" };

pub fn hasLeverPrefix(entry: []const u8) bool {
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, entry, p)) return true;
    }
    return false;
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Writes the `env` part: the lever variables of `env` (entries `NAME=value`), sorted, separated by single spaces.
/// Returns the written text; it is cut at `out.len` and then ends with `...`.
pub fn envPart(env: []const []const u8, scratch: [][]const u8, out: []u8) []const u8 {
    var n: usize = 0;
    for (env) |e| {
        if (!hasLeverPrefix(e)) continue;
        if (n == scratch.len) break;
        scratch[n] = e;
        n += 1;
    }
    const picked = scratch[0..n];
    std.mem.sort([]const u8, picked, {}, lessThan);
    var w: usize = 0;
    for (picked, 0..) |e, i| {
        const need = e.len + @intFromBool(i > 0);
        if (w + need > out.len) {
            const cut: usize = @min(out.len, 3);
            @memcpy(out[out.len - cut ..], "..."[0..cut]);
            return out;
        }
        if (i > 0) {
            out[w] = ' ';
            w += 1;
        }
        @memcpy(out[w .. w + e.len], e);
        w += e.len;
    }
    return out[0..w];
}

/// The process environment's entries (`NAME=value`), at most `out.len`.
pub fn processEnv(out: [][]const u8) []const []const u8 {
    if (comptime builtin.os.tag == .windows) return out[0..0];
    var i: usize = 0;
    var n: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) {
        if (n == out.len) break;
        out[n] = std.mem.span(e);
        n += 1;
    }
    return out[0..n];
}

test "qwen4_hint8: the precision line's env part lists only lever variables, sorted by name" {
    const env = [_][]const u8{
        "HOME=/Users/x",
        "TNX_MOE_S2_SORTED=0",
        "MLX_SERVE_QWEN4_QSA_SCORE_I8=0",
        "QWEN4_MTP_PROFILE=1",
        "MLX_SERVE_FLAGS=--ctx-size 32768",
        "MLX_SERVE_QWEN4_PLE_FUSED=0",
    };
    var scratch: [16][]const u8 = undefined;
    var out: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "MLX_SERVE_QWEN4_PLE_FUSED=0 MLX_SERVE_QWEN4_QSA_SCORE_I8=0 QWEN4_MTP_PROFILE=1 TNX_MOE_S2_SORTED=0",
        envPart(&env, &scratch, &out),
    );
}

test "qwen4_hint8: the precision line's env part marks a cut with three dots" {
    const env = [_][]const u8{ "TNX_A=1", "TNX_B=2" };
    var scratch: [4][]const u8 = undefined;
    var out: [10]u8 = undefined;
    const got = envPart(&env, &scratch, &out);
    try std.testing.expect(std.mem.endsWith(u8, got, "..."));
    try std.testing.expectEqual(@as(usize, 10), got.len);
}
