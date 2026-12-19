//! The composition a load serves, as one record read from the loaded model: the trunk's int8 plan (`pf_int8.Plan.of`:
//! its form, its level, the weights it built, how many an epilogue serves), the head the load took (`pf_int8.head8Of`),
//! every Engram table as its reader opened it (`engram.Table.open`) and whether it is held, the routed experts' format
//! (`dsv41.routedBank`) and the weight path's fusions (`fuse.settle`; they are on only on the resident path); then the
//! prompt attention the load configured (`configureLoad`: flash attention's mode, trim and psum, process state), the
//! f16 attention core, the activation dtype, the DSpark stages loaded and the prompt pass plan (`passSettle`).
//! The line prints the first part as it always did and appends the rest, so a reader of the old line's prefix still
//! matches.
//!
//! The served load logs `format` (src/ds41/plugin.zig `logComposition`: "nvfp4_ds41: composition: <record>"), and a
//! test that loads a pack in-process (src/load.zig) reads the same record from its model. `fromLog` reads the record
//! back from a server's log, so a test compares the two field by field (`differs`).

const std = @import("std");
const dsv41 = @import("ds41/deepseek_v41.zig");
const QuantMode = @import("mlx_serve").quant.params.QuantMode;
const Dtype = @import("mlx_serve").mlx.mlx_dtype;
const flash_attn = @import("ds41/prompt/flash_attn.zig");

/// The tag the served load's line carries before the record.
pub const tag = "nvfp4_ds41: composition: ";

pub const Trunk = enum {
    exact,
    kit_w8a8,
    hint8,

    pub fn name(t: Trunk) []const u8 {
        return switch (t) {
            .exact => "exact",
            .kit_w8a8 => "kit w8a8",
            .hint8 => "HINT8-RF (I8-H256-RF)",
        };
    }
};

pub const Head = enum {
    bf16,
    @"8-bit",
};

/// The routed experts: an in-memory bank's format, a streamed bank, or an outside quant plugin's weights.
pub const Experts = union(enum) {
    bank: QuantMode,
    streamed,
    outside,

    pub fn name(e: Experts) []const u8 {
        return switch (e) {
            .bank => |q| @tagName(q),
            .streamed => "streamed",
            .outside => "outside",
        };
    }

    fn of(text: []const u8) ?Experts {
        if (std.mem.eql(u8, text, "streamed")) return .streamed;
        if (std.mem.eql(u8, text, "outside")) return .outside;
        return .{ .bank = std.meta.stringToEnum(QuantMode, text) orelse return null };
    }
};

pub const Composition = struct {
    trunk: Trunk,
    level: u32,
    int8: usize,
    by_epilogue: usize,
    head: Head,
    tables: usize,
    hint4xl: usize,
    mxfp4: usize,
    other: usize,
    held: usize,
    experts: Experts,
    expert_bits: u32,
    down_scale: bool,
    mxfp8_qmm: bool,
    flash: flash_attn.Mode,
    trim: bool,
    psum: bool,
    attn_f16: bool,
    act: Dtype,
    dspark_stages: usize,
    pass_plan: bool,
    pass_no_lead: bool,

    pub fn format(c: Composition, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("trunk {s} level {d}, {d} int8 weights ({d} by epilogue) | head {t} | Engram {d} tables: {d} HINT4XL, {d} MXFP4, {d} other ({d} held) | routed experts {s} bits {d} | fusions down_scale={} mxfp8_qmm={} | attention flash={t} trim={} psum={} attn_f16={} | act {t} | DSpark {d} stages | pass plan={} no_lead={}", .{ c.trunk.name(), c.level, c.int8, c.by_epilogue, c.head, c.tables, c.hint4xl, c.mxfp4, c.other, c.held, c.experts.name(), c.expert_bits, c.down_scale, c.mxfp8_qmm, c.flash, c.trim, c.psum, c.attn_f16, c.act, c.dspark_stages, c.pass_plan, c.pass_no_lead });
    }
};

/// The composition model `m` serves, each part read from its owner.
pub fn of(m: *const dsv41.Dsv41Model) Composition {
    var c: Composition = undefined;
    c.tables = m.engrams.len;
    c.hint4xl = 0;
    c.mxfp4 = 0;
    c.other = 0;
    c.held = 0;
    for (m.engrams) |*e| {
        if (e.table.hint4xl) c.hint4xl += 1 else if (e.table.mode == .mxfp4) c.mxfp4 += 1 else c.other += 1;
        c.held += @intFromBool(e.table.isHeld());
    }
    const plan = m.trunk8.plan;
    c.trunk = if (plan.hint8()) .hint8 else if (plan.on()) .kit_w8a8 else .exact;
    c.level = plan.level;
    c.int8 = m.trunk8.count();
    c.by_epilogue = m.trunk8.epilogueCount();
    c.head = if (m.head.s.ctx == null and m.head_h8 == null) .bf16 else .@"8-bit";
    const ex: ?dsv41.QuantParams = if (m.layers.len == 0) null else if (dsv41.routedBank(&m.layers[0].experts)) |b| b.qp else null;
    c.experts = if (ex) |q| .{ .bank = q.mode } else if (m.streamed_experts) .streamed else .outside;
    c.expert_bits = if (ex) |q| @intCast(q.bits) else 0;
    c.down_scale = m.fuse.down_scale;
    c.mxfp8_qmm = m.fuse.mxfp8_qmm;
    c.flash = flash_attn.ps().mode;
    c.trim = flash_attn.ps().trim;
    c.psum = flash_attn.ps().psum;
    c.attn_f16 = m.attn_f16;
    c.act = m.act;
    c.dspark_stages = m.n_mtp;
    c.pass_plan = m.pass_plan;
    c.pass_no_lead = m.pass_no_lead;
    return c;
}

pub const ParseError = error{CompositionLine};

/// The record `format` wrote (the text after `tag`), read back; anything else is refused.
pub fn parse(text: []const u8) ParseError!Composition {
    var s: Scan = .{ .s = std.mem.trimEnd(u8, text, "\r\n") };
    var c: Composition = undefined;
    try s.lit("trunk ");
    const trunk = try s.until(" level ");
    c.trunk = for (std.meta.tags(Trunk)) |t| {
        if (std.mem.eql(u8, t.name(), trunk)) break t;
    } else return error.CompositionLine;
    c.level = try s.int(u32);
    try s.lit(", ");
    c.int8 = try s.int(usize);
    try s.lit(" int8 weights (");
    c.by_epilogue = try s.int(usize);
    try s.lit(" by epilogue) | head ");
    c.head = std.meta.stringToEnum(Head, try s.until(" | Engram ")) orelse return error.CompositionLine;
    c.tables = try s.int(usize);
    try s.lit(" tables: ");
    c.hint4xl = try s.int(usize);
    try s.lit(" HINT4XL, ");
    c.mxfp4 = try s.int(usize);
    try s.lit(" MXFP4, ");
    c.other = try s.int(usize);
    try s.lit(" other (");
    c.held = try s.int(usize);
    try s.lit(" held) | routed experts ");
    c.experts = Experts.of(try s.until(" bits ")) orelse return error.CompositionLine;
    c.expert_bits = try s.int(u32);
    try s.lit(" | fusions down_scale=");
    c.down_scale = try s.boolean();
    try s.lit(" mxfp8_qmm=");
    c.mxfp8_qmm = try s.boolean();
    try s.lit(" | attention flash=");
    c.flash = std.meta.stringToEnum(flash_attn.Mode, try s.until(" trim=")) orelse return error.CompositionLine;
    c.trim = try s.boolean();
    try s.lit(" psum=");
    c.psum = try s.boolean();
    try s.lit(" attn_f16=");
    c.attn_f16 = try s.boolean();
    try s.lit(" | act ");
    c.act = std.meta.stringToEnum(Dtype, try s.until(" | DSpark ")) orelse return error.CompositionLine;
    c.dspark_stages = try s.int(usize);
    try s.lit(" stages | pass plan=");
    c.pass_plan = try s.boolean();
    try s.lit(" no_lead=");
    c.pass_no_lead = try s.boolean();
    if (s.i != s.s.len) return error.CompositionLine;
    return c;
}

pub const LogError = error{ CompositionLineMissing, CompositionLineTwice } || ParseError;

/// The one composition line of a server's log (one load), read as a record: no line, or two, is refused by name.
pub fn fromLog(log_text: []const u8) LogError!Composition {
    var found: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, log_text, '\n');
    while (it.next()) |line| {
        const at = std.mem.indexOf(u8, line, tag) orelse continue;
        if (found != null) return error.CompositionLineTwice;
        found = line[at + tag.len ..];
    }
    return parse(found orelse return error.CompositionLineMissing);
}

pub const Field = std.meta.FieldEnum(Composition);

/// The fields where `got` differs from `want`.
pub fn differs(want: Composition, got: Composition) std.EnumSet(Field) {
    var out: std.EnumSet(Field) = .empty;
    inline for (@typeInfo(Composition).@"struct".field_names) |name| {
        if (!std.meta.eql(@field(want, name), @field(got, name))) out.insert(@field(Field, name));
    }
    return out;
}

/// One line per field where `got` differs from `want` (`who` names the two sides).
pub fn printDiff(want: Composition, got: Composition, who: [2][]const u8) void {
    const set = differs(want, got);
    var it = set.iterator();
    while (it.next()) |f| switch (f) {
        inline else => |t| {
            const a = @field(want, @tagName(t));
            const b = @field(got, @tagName(t));
            std.debug.print("[composition] {t}: {s} {any}, {s} {any}\n", .{ t, who[0], a, who[1], b });
        },
    };
}

const Scan = struct {
    s: []const u8,
    i: usize = 0,

    fn lit(self: *Scan, comptime t: []const u8) ParseError!void {
        if (!std.mem.startsWith(u8, self.s[self.i..], t)) return error.CompositionLine;
        self.i += t.len;
    }

    fn until(self: *Scan, comptime stop: []const u8) ParseError![]const u8 {
        const at = std.mem.indexOfPos(u8, self.s, self.i, stop) orelse return error.CompositionLine;
        const out = self.s[self.i..at];
        self.i = at + stop.len;
        return out;
    }

    fn int(self: *Scan, comptime T: type) ParseError!T {
        const start = self.i;
        while (self.i < self.s.len and std.ascii.isDigit(self.s[self.i])) self.i += 1;
        if (self.i == start) return error.CompositionLine;
        return std.fmt.parseInt(T, self.s[start..self.i], 10) catch error.CompositionLine;
    }

    fn boolean(self: *Scan) ParseError!bool {
        if (std.mem.startsWith(u8, self.s[self.i..], "true")) {
            self.i += 4;
            return true;
        }
        if (std.mem.startsWith(u8, self.s[self.i..], "false")) {
            self.i += 5;
            return false;
        }
        return error.CompositionLine;
    }
};

// ── tests ──

const testing = std.testing;

/// The line the served load of ~/models/DeepSeek-V4.1-Flash-1214-HINT8-E4-N4 logs (a load-only server on an M5 Ultra
/// 512 GB, this plugin build).
const served_1214 = "info: nvfp4_ds41: composition: trunk HINT8-RF (I8-H256-RF) level 5, 100 int8 weights (80 by epilogue) | head bf16 | Engram 2 tables: 2 HINT4XL, 0 MXFP4, 0 other (2 held) | routed experts mxfp4 bits 4 | fusions down_scale=true mxfp8_qmm=true | attention flash=on trim=true psum=false attn_f16=false | act bfloat16 | DSpark 3 stages | pass plan=true no_lead=true";

test "nvfp4_ds41 composition: a server's line reads back as the record it printed, field by field, and prints the same text" {
    const log_text = "info: [plugin] loading\n" ++ served_1214 ++ "\ninfo: [plugin] nvfp4_ds41 serves deepseek_v41 (40 layers)\n";
    const c = try fromLog(log_text);
    try testing.expectEqual(Composition{ .trunk = .hint8, .level = 5, .int8 = 100, .by_epilogue = 80, .head = .bf16, .tables = 2, .hint4xl = 2, .mxfp4 = 0, .other = 0, .held = 2, .experts = .{ .bank = .mxfp4 }, .expert_bits = 4, .down_scale = true, .mxfp8_qmm = true, .flash = .on, .trim = true, .psum = false, .attn_f16 = false, .act = .bfloat16, .dspark_stages = 3, .pass_plan = true, .pass_no_lead = true }, c);
    var buf: [512]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "info: " ++ tag ++ "{f}", .{c});
    try testing.expectEqualStrings(served_1214, text);
    // The other forms print and read back too.
    for ([_]Composition{
        .{ .trunk = .exact, .level = 0, .int8 = 0, .by_epilogue = 0, .head = .@"8-bit", .tables = 2, .hint4xl = 0, .mxfp4 = 1, .other = 1, .held = 0, .experts = .streamed, .expert_bits = 0, .down_scale = false, .mxfp8_qmm = false, .flash = .off, .trim = false, .psum = false, .attn_f16 = true, .act = .float32, .dspark_stages = 0, .pass_plan = false, .pass_no_lead = false },
        .{ .trunk = .kit_w8a8, .level = 4, .int8 = 140, .by_epilogue = 0, .head = .bf16, .tables = 0, .hint4xl = 0, .mxfp4 = 0, .other = 0, .held = 0, .experts = .outside, .expert_bits = 0, .down_scale = false, .mxfp8_qmm = true, .flash = .on, .trim = false, .psum = true, .attn_f16 = false, .act = .bfloat16, .dspark_stages = 3, .pass_plan = true, .pass_no_lead = false },
    }) |want| {
        const t = try std.fmt.bufPrint(&buf, "{f}", .{want});
        try testing.expectEqual(want, try parse(t));
    }
}

test "nvfp4_ds41 composition: a log with no line, two lines or a changed line is refused by name; a difference is named by its field" {
    try testing.expectError(error.CompositionLineMissing, fromLog("info: [plugin] nvfp4_ds41 serves deepseek_v41\n"));
    try testing.expectError(error.CompositionLineTwice, fromLog(served_1214 ++ "\n" ++ served_1214 ++ "\n"));
    try testing.expectError(error.CompositionLine, fromLog(tag ++ "trunk HINT8-RF (I8-H256-RF) level 5, 100 int8 weights (80 by epilogue) | head bf16"));
    try testing.expectError(error.CompositionLine, fromLog(served_1214 ++ " | flash on"));
    try testing.expectError(error.CompositionLine, fromLog(tag ++ "trunk HINT8-RF level 5, 100 int8 weights (80 by epilogue) | head bf16 | Engram 2 tables: 2 HINT4XL, 0 MXFP4, 0 other (2 held) | routed experts mxfp4 bits 4 | fusions down_scale=true mxfp8_qmm=true"));
    const want = try fromLog(served_1214);
    var got = want;
    try testing.expectEqual(@as(usize, 0), differs(want, got).count());
    got.head = .@"8-bit";
    var d = differs(want, got);
    try testing.expectEqual(@as(usize, 1), d.count());
    try testing.expect(d.contains(.head));
    // The gather where the server runs flash (FLASH_ATTN=0): the flash field, and trim with it.
    var gather = want;
    gather.flash = .off;
    gather.trim = false;
    d = differs(want, gather);
    try testing.expect(d.count() == 2 and d.contains(.flash) and d.contains(.trim));
    // The hand route of 1834: level 0, the exact trunk and the requantized head.
    got.trunk = .exact;
    got.level = 0;
    got.int8 = 0;
    got.by_epilogue = 0;
    d = differs(want, got);
    try testing.expectEqual(@as(usize, 5), d.count());
    for ([_]Field{ .trunk, .level, .int8, .by_epilogue, .head }) |f| try testing.expect(d.contains(f));
}
