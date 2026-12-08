//! Shared HINT8 mode enums (std-only so config.zig and src/*.zig can both import without module boundary cycles).

pub const Hint8Mode = enum { off, otf, otf_rf, cached, pf1 };
pub const MoeHint8Mode = enum { off, pf2 };

pub fn pad64(x: anytype) @TypeOf(x) {
    return @divTrunc(x + 63, 64) * 64;
}
