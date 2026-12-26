//! The index scorer's integer route, MLX-free: when a prompt chunk takes it, and why its dot is the f32 word the wide
//! scorer makes (the codes themselves are made by kernels/idx_i8_code.metal).
//!
//! Index queries and keys are FP4 values (`ropeQat(.fp4_ue8m0)`): every 32 channels are m x 2^e, m one of 0, 0.5, 1,
//! 1.5, 2, 3, 4, 6. So a 128-channel vector is often a vector of small integers times one power of two. The coder
//! finds that power (the unit) and takes the vector when every channel is at most 127 units: then
//! `q . k = (sum of int8 products) x 2^(eq + ek)`.
//!
//! Why the f32 word is the same. Every product and every partial sum of a taken pair is a whole number of
//! 2^(eq + ek), and no sum of them passes 128 x 127 x 127 < 2^21 units. f32 holds every such number, so adding the
//! products in f32 never rounds, in any order, fused or not. The integer sum, converted and scaled by powers of two,
//! is that same number.
//!
//! The sign of a zero. An exact zero from products that cancel is +0 in f32 and +0 here. A dot whose 128 products
//! are all zero can be -0 in f32, depending on where the sum starts. A taken vector has more than half its channels
//! nonzero, so two taken vectors share a nonzero channel and that case cannot reach the integer route.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/idx_int8.zig at 60ae12c3 (trimmed).

const std = @import("std");

pub const channels = 128;
/// The exponent byte of a vector the integer route leaves to the bf16 scorer.
pub const refused: i8 = -128;
/// A taken vector's unit is 2^e with e within this of 0, so a scaled dot is far from f32's range ends.
pub const exp_max = 48;
/// A taken vector has more nonzero channels than this (half).
pub const min_nonzero = channels / 2;
/// A taken value is under 2^(unit + 7): at most 127 units.
pub const span_max = 6;

/// Reciprocal powers of two on channels where the encoder's queries have outliers.
/// Each product is unchanged, so the exact-dot argument applies to the original bf16 inputs.
pub const Balance = enum(c_int) {
    off,
    outer,
    inner,

    pub fn layer(li: usize) Balance {
        return switch (li) {
            2 => .outer,
            8, 14 => .inner,
            else => .off,
        };
    }
};

/// Every folded weight lies on the 2^-63 lattice. Even after a key's ±48 shift, every nonzero
/// partial sum is normal and its magnitude is bounded by 32 heads times 2^21 times 2^41 times 2^48.
pub const unit_weight_exp = 40;

/// Whether a prompt chunk's launches should take the int8 scorer, from the counts of the chunk before it: the coded
/// share of its cells, coded query rows times coded key tiles, is at least three fifths. A refused row or tile costs
/// more on the int8 scorer's bf16 arm than on the wide scorer.
pub fn worth(rows: u64, rows_coded: u64, tiles: u64, tiles_coded: u64) bool {
    if (rows == 0 or tiles == 0) return false;
    return 5 * @as(u128, rows_coded) * tiles_coded >= 3 * @as(u128, rows) * tiles;
}

// ── The scorer's row order, as kernels/idx_nax_wide_i8.metal makes it ──────────────────────────────────────

/// Eight simdgroups of two rows each. Neighboring groups read the same key tiles.
pub fn pairGrid(rows: usize, key_threads: usize) struct { gx: usize, gy: usize } {
    return .{ .gx = (rows + 15) / 16 * 256, .gy = key_threads / 256 };
}

// ── tests ──

const testing = std.testing;

test "dsv41_tp idx int8: a chunk takes the int8 scorer only where three fifths of the last chunk's cells were coded" {
    try testing.expect(worth(100, 100, 10, 6));
    try testing.expect(!worth(100, 99, 10, 6));
    try testing.expect(!worth(0, 0, 10, 10) and !worth(10, 10, 0, 0));
}
