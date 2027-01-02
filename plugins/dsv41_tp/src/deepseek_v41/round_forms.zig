//! The released forms run on wide rounds. A small group keeps its own launches.
//! Memory admission can still decline the optional weight copies on either rank.

const std = @import("std");

pub const Form = enum(u4) {
    nib = 1,
    one_merge = 2,
    mix_wait = 3,
    rope_in = 4,
    compress_once = 5,
    keep4 = 6,
    heads_blocks = 7,
    low_steps = 8,
    step0 = 9,
    query_blocks = 10,
    output_blocks = 11, // Admission at load. Narrow calls check the resulting weight directly.
    abreast = 12, // Launches that wait for the same rows stand side by side (`batch.abreast`).
    heads_in_wait = 13, // What a layer's reads need beside the picks is made in front of the wait for the other Mac's (`group_index.Layer.join`).
};

pub fn bit(form: Form) u16 {
    return @as(u16, 1) << @backingInt(form);
}

const valid: u16 = blk: {
    var mask: u16 = 0;
    for (std.enums.values(Form)) |f| mask |= bit(f);
    break :blk mask;
};
pub const all: u16 = valid;
pub const copies = bit(.heads_blocks) | bit(.nib) | bit(.query_blocks) | bit(.output_blocks);
var active: u16 = all;
/// Whose round this thread runs: none, up to four users, more.
const Who = enum { none, small, wide };
threadlocal var who: Who = .none;

pub fn use(mask: u16) void {
    // Only the optional weight copies may be declined outside reference tests.
    active = if (@import("builtin").is_test) mask else (all & ~copies) | (mask & copies);
}

pub fn current() u16 {
    return if (who == .small) 0 else active;
}

/// Long copied drafts can put even four users above a wide kernel's row threshold.
/// Two ranks can run on separate threads in the same process.
pub fn enter(slots: usize) Who {
    const saved = who;
    who = if (slots <= 4) .small else .wide;
    return saved;
}

pub fn leave(saved: Who) void {
    who = saved;
}

pub inline fn on(form: Form) bool {
    if (who == .small) return false;
    return active & bit(form) != 0;
}

/// The eight-part products and roped heads from codes run only in wide rounds.
/// A prompt outside a round keeps its own launches.
pub fn wide() bool {
    return who == .wide;
}

pub fn set(these: []const Form) void {
    if (!@import("builtin").is_test) @compileError("reference forms are only available in tests");
    active = 0;
    for (these) |f| active |= bit(f);
}

test "dsv41_tp round forms: wide launches exclude small rounds and prompts even without optional copies" {
    defer use(all);
    for ([_]u16{ all, all & ~copies }) |forms| {
        use(forms);
        try std.testing.expect(!wide());
        for ([_]usize{ 1, 4, 5, 28 }) |slots| {
            const saved = enter(slots);
            defer leave(saved);
            try std.testing.expectEqual(slots > 4, wide());
            try std.testing.expectEqual(slots > 4 and forms == all, on(.query_blocks));
        }
        try std.testing.expect(!wide());
    }
}

test "dsv41_tp round forms: one to four users keep the previous launches, even between wide groups" {
    const t = std.testing;
    defer use(all);
    for ([_]u16{ 0, bit(.mix_wait), all & ~bit(.heads_blocks), all }) |mask| {
        use(mask);
        for ([_]usize{ 32, 1, 2, 3, 4, 5 }) |slots| {
            const saved = enter(slots);
            defer leave(saved);
            try t.expectEqual(if (slots <= 4) 0 else mask, current());
        }
        try t.expectEqual(mask, current());
    }
}

test "dsv41_tp round forms: all released forms are admitted by default" {
    defer use(all);
    use(all);
    try std.testing.expectEqual(0x3ffe, all);
    for (std.enums.values(Form)) |f| try std.testing.expect(on(f));
}
