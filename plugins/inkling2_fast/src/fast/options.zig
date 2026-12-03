//! The switches of inkling2_fast's paths that are not the in-tree runner's exact code, their claim, schedule and
//! bill, MLX-free (folded in from CommunityServe's inkling2_int8, #60). The copied runner calls them at its sites
//! through its accelerator seam (`src/vendor/accel_abi.zig`, `src/fast/accel.zig`). The geometry's slots are the
//! runner's: 0-6 the trunk projections (q4, kv, k, v, k_dyn, v_dyn, o), 7 and 8 a layer's gate_up and down banks
//! (`experts` > 0), 9 the bundled drafter's Markov fold `[V, R]`, 10 its RNN `[3R, 2R + 2H]`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = @import("../vendor/accel_abi.zig");

pub const name = "inkling2_fast";
pub const model_type = "inkling2_loop";

/// The plugin options these paths read (the manifest's, beside the copied runner's own switches).
pub const options = [_]kit.sdk.plugin.Option{
    .{ .name = "INKLING2_FAST_RELNAX", .kind = .bool, .default = "1", .help = "A prompt's attention read on the tensor units, its bias made in the read (order class: the text can change)" },
    .{ .name = "INKLING2_FAST_GATE_MM", .kind = .bool, .default = "1", .help = "A prompt's message gates as one tiled f32 kernel (order class, precision up: the text can change)" },
    .{ .name = "INKLING2_FAST_PROMPT_TAIL", .kind = .bool, .default = "0", .help = "A prompt's last chunk, backoff rows and last token as one forward, the head over its last row (order class; off: it flipped the text and lowered decode)" },
    .{ .name = "INKLING2_FAST_TRUNK_Q8", .kind = .bool, .default = "0", .help = "The dense trunk (attention and conv projections, embedding, head) at 8-bit affine, group 64, from load (lossy)" },
    .{ .name = "INKLING2_FAST_MARKOV_Q8", .kind = .bool, .default = "0", .help = "The bundled drafter's Markov fold as int8 a vocab row (lossy, drafts only)" },
};

/// The level of `MLX_SERVE_INKLING2_PF_INT8` (the name David kept; an `MLX_` name cannot be a manifest option): 0 off,
/// 1 the trunk's projections on int8, 2 those and the routed experts.
pub const level_env = "MLX_SERVE_INKLING2_PF_INT8";

/// The switches a load reads (`fromEnv`).
pub const Options = struct {
    relnax: bool = true,
    gate_mm: bool = true,
    prompt_tail: bool = false,
    trunk_q8: bool = false,
    markov_q8: bool = false,
    pf_int8: u8 = 0,
};

/// The switches' raw values; null = unset.
pub const Raw = struct {
    relnax: ?[]const u8 = null,
    gate_mm: ?[]const u8 = null,
    prompt_tail: ?[]const u8 = null,
    trunk_q8: ?[]const u8 = null,
    markov_q8: ?[]const u8 = null,
    pf_int8: ?[]const u8 = null,
};

pub const Error = error{ Inkling2FastSwitchNotABool, Inkling2FastLevelUnknown };

fn flag(v: ?[]const u8, default: bool) Error!bool {
    const s = v orelse return default;
    if (std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return error.Inkling2FastSwitchNotABool;
}

/// `r` as switches; a value that is not one, by name.
pub fn parse(r: Raw) Error!Options {
    const lv: u8 = if (r.pf_int8) |s| (if (std.mem.eql(u8, s, "0")) 0 else if (std.mem.eql(u8, s, "1")) 1 else if (std.mem.eql(u8, s, "2")) 2 else return error.Inkling2FastLevelUnknown) else 0;
    return .{
        .relnax = try flag(r.relnax, true),
        .gate_mm = try flag(r.gate_mm, true),
        .prompt_tail = try flag(r.prompt_tail, false),
        .trunk_q8 = try flag(r.trunk_q8, false),
        .markov_q8 = try flag(r.markov_q8, false),
        .pf_int8 = lv,
    };
}

fn env(comptime n: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(n)) |v| std.mem.span(v) else null;
}

/// The process's switches (the host sets the options before it opens the plugin).
pub fn fromEnv() Error!Options {
    return parse(.{
        .relnax = env("INKLING2_FAST_RELNAX"),
        .gate_mm = env("INKLING2_FAST_GATE_MM"),
        .prompt_tail = env("INKLING2_FAST_PROMPT_TAIL"),
        .trunk_q8 = env("INKLING2_FAST_TRUNK_Q8"),
        .markov_q8 = env("INKLING2_FAST_MARKOV_Q8"),
        .pf_int8 = env(level_env),
    });
}

pub fn claims(mt: abi.Str, config_json: abi.Str) callconv(.c) abi.Claim {
    _ = config_json;
    return if (std.mem.eql(u8, mt.slice(), model_type)) .by_type else .no;
}

pub fn schedules(config_json: abi.Str) callconv(.c) abi.Schedules {
    _ = config_json;
    const o = fromEnv() catch return .{};
    return .{ .prompt_tail = o.prompt_tail };
}

// ── slots and their copies' bytes ──

pub const Slot = enum(u32) { q4, kv, k, v, k_dyn, v_dyn, o, gate_up, down, markov_fold, markov_rnn, _ };

/// The trunk copies' rotation block (`w8a8.BLOCK`): a K it does not divide gets no copy.
pub const rot_block: u64 = 256;
/// The experts' activation groups: gate_up's input, down's input.
pub const gu_group: u64 = 128;
pub const dn_group: u64 = 64;

pub fn pad64(x: u64) u64 {
    return (x + 63) / 64 * 64;
}

/// A trunk projection's int8 copy: a byte a weight and an f32 scale a row, the rows padded to 64.
pub fn trunkBytes(n: u64, k: u64) u64 {
    if (k % rot_block != 0) return 0;
    return pad64(n) * (k + 4);
}

/// A bank's int8 copy (`turbonax.inkling2.bankBytes`): 0 where the grouped tiles do not take it.
pub fn bankBytes(experts: u64, n: u64, k: u64, group: u64) u64 {
    if (group == 0 or k % group != 0 or n % 128 != 0) return 0;
    return experts * n * (k + 4 * (k / group));
}

/// Whether the load settings decline the accelerator's bill (`"accel":false`, which #1401's host wrote; mlx-serve main
/// writes none, so a load that cannot fit the copies is refused by the preflight and a lossy switch goes off).
pub fn declinedBy(settings_json: []const u8) bool {
    if (settings_json.len == 0) return false;
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const S = struct { accel: bool = true };
    const p = std.json.parseFromSliceLeaky(S, fba.allocator(), settings_json, .{ .ignore_unknown_fields = true }) catch return false;
    return !p.accel;
}

/// What a load under `o` builds beside the model at `shapes`: the trunk copies at level 1 and 2, the experts' at 2,
/// the drafter's int8 fold and RNN columns with MARKOV_Q8.
pub fn billOf(shapes: []const abi.Shape, o: Options) u64 {
    var b: u64 = 0;
    for (shapes) |s| {
        const slot: Slot = @enumFromInt(s.slot);
        b += switch (slot) {
            .q4, .kv, .k, .v, .k_dyn, .v_dyn, .o => if (o.pf_int8 >= 1) trunkBytes(s.n, s.k) else 0,
            .gate_up => if (o.pf_int8 == 2) bankBytes(s.experts, s.n, s.k, gu_group) else 0,
            .down => if (o.pf_int8 == 2) bankBytes(s.experts, s.n, s.k, dn_group) else 0,
            .markov_fold => if (o.markov_q8) @as(u64, s.n) * s.k + 4 * @as(u64, s.n) else 0,
            .markov_rnn => if (o.markov_q8) 2 * @as(u64, s.n) * s.k else 0,
            _ => 0,
        };
    }
    return b;
}

pub fn bill(geo: *const abi.Geometry, config_json: abi.Str, settings_json: abi.Str) callconv(.c) u64 {
    _ = config_json;
    if (declinedBy(settings_json.slice())) return 0;
    const o = fromEnv() catch return 0;
    return billOf(geo.shapes.slice(), o);
}

// ── tests ──

const testing = std.testing;

/// Inkling 2 Mini's geometry as inkling2 lends it: 24 layers, the middle 12 looped, every fourth global (the stand-in
/// pattern mlx-serve's bill test used), 128 experts of hidden 2304 and intermediate 1152.
fn miniShapes(buf: []abi.Shape) []const abi.Shape {
    var n: usize = 0;
    const add = struct {
        fn f(b: []abi.Shape, at: *usize, s: abi.Shape) void {
            b[at.*] = s;
            at.* += 1;
        }
    }.f;
    for (0..24) |i| {
        const l: u32 = @intCast(i);
        const global = i % 4 == 3;
        const loop = i >= 6 and i < 18;
        add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.q4), .n = 6592, .k = 2304 });
        add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.o), .n = 2304, .k = 3072 });
        if (!global) add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.kv), .n = 2048, .k = 2304 });
        if (global or loop) {
            add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.k), .n = 1024, .k = 2304 });
            add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.v), .n = 1024, .k = 2304 });
        }
        if (global) {
            add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.k_dyn), .n = 32, .k = 2304 });
            add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.v_dyn), .n = 32, .k = 2304 });
        }
        add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.gate_up), .n = 2304, .k = 2304, .experts = 128 });
        add(buf, &n, .{ .layer = l, .slot = @intFromEnum(Slot.down), .n = 2304, .k = 1152, .experts = 128 });
    }
    return buf[0..n];
}

// Bar: mlx-serve's PF_INT8 bill at the release's shapes (pf_int8.zig and experts_i8.zig at d163e053f): nothing at level
// 0, the trunk at level 1, the trunk and 25,480,396,800 bytes of expert copies at level 2.
test "inkling2_fast: the bill is mlx-serve's PF_INT8 bill at the release's shapes" {
    var buf: [256]abi.Shape = undefined;
    const shapes = miniShapes(&buf);
    const q4o: u64 = 6592 * 2308 + 2304 * 3076;
    const kv: u64 = 2048 * 2308;
    const kandv: u64 = 2 * 1024 * 2308;
    const taps: u64 = 2 * 64 * 2308;
    var want: u64 = 0;
    for (0..24) |i| {
        const global = i % 4 == 3;
        const loop = i >= 6 and i < 18;
        want += q4o + (if (global) 0 else kv) + (if (global or loop) kandv else 0) + (if (global) taps else 0);
    }
    try testing.expectEqual(@as(u64, 0), billOf(shapes, .{}));
    try testing.expectEqual(want, billOf(shapes, .{ .pf_int8 = 1 }));
    try testing.expectEqual(want + 25_480_396_800, billOf(shapes, .{ .pf_int8 = 2 }));
}

test "inkling2_fast: the load settings decline the bill only with accel false" {
    try testing.expect(declinedBy("{\"accel\":false}"));
    try testing.expect(declinedBy("{\"mtp\":false,\"accel\":false}"));
    try testing.expect(!declinedBy(""));
    try testing.expect(!declinedBy("{}"));
    try testing.expect(!declinedBy("{\"mtp\":false}"));
}

test "inkling2_fast: switches default to the order-class reads on, the prompt tail fold and the lossy paths off; a bad value is refused by name" {
    const d = try parse(.{});
    try testing.expect(d.relnax and d.gate_mm and !d.prompt_tail and !d.trunk_q8 and !d.markov_q8 and d.pf_int8 == 0);
    const o = try parse(.{ .relnax = "0", .prompt_tail = "1", .pf_int8 = "2" });
    try testing.expect(!o.relnax and o.prompt_tail and o.pf_int8 == 2);
    try testing.expectError(error.Inkling2FastLevelUnknown, parse(.{ .pf_int8 = "3" }));
    try testing.expectError(error.Inkling2FastLevelUnknown, parse(.{ .pf_int8 = "" }));
    try testing.expectError(error.Inkling2FastSwitchNotABool, parse(.{ .trunk_q8 = "yes" }));
}

test "inkling2_fast: claims Inkling 2 Mini by type and nothing else" {
    try testing.expectEqual(abi.Claim.by_type, claims(.of(model_type), .of("{}")));
    try testing.expectEqual(abi.Claim.no, claims(.of("inkling_mm_model"), .of("{}")));
    try testing.expectEqual(abi.Claim.no, claims(.of(""), .of("{}")));
}

test "inkling2_fast: the Markov copies bill their int8 fold and scales and the RNN's two column ranges" {
    const shapes = [_]abi.Shape{ .{ .slot = @intFromEnum(Slot.markov_fold), .n = 1000, .k = 32 }, .{ .slot = @intFromEnum(Slot.markov_rnn), .n = 96, .k = 64 + 2 * 512 } };
    try testing.expectEqual(@as(u64, 0), billOf(&shapes, .{}));
    try testing.expectEqual(@as(u64, 1000 * 32 + 4000 + 2 * 96 * 1088), billOf(&shapes, .{ .markov_q8 = true }));
}
