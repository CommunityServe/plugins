//! This plugin's copy of mlx-serve's src/env.zig (scripts/sync_inkling2.py): its accessors, and only the
//! variables the copied runner reads. The runner's switches are `INKLING2_FAST_<NAME>` here (mlx-serve's
//! in-tree runner reads `MLX_SERVE_INKLING2_<NAME>`), so they are this plugin's options.
//! The process environment, in one place. Every variable the code reads is registered in `vars` (kind, type,
//! default, owning folder, the release that first shipped it, one line of doc) and read through the accessors
//! below, which refuse an unregistered name at compile time. Nothing else calls getenv/setenv or walks environ
//! (`zig build lint`, rule env-read).
//!
//! When a value is read: `public` and `tuning` variables once, by `init` at startup (before it, as in tests and
//! the iOS library, on every call); `kill` and `fixture` variables on every call, so a call site that latches its
//! answer decides how often. A `diag` is no variable of its own: it is a token of `MLX_SERVE_DIAG` (`STEP_TRACE`
//! is `step-trace`; `token=value` gives a value), read when `MLX_SERVE_DIAG` is.

const std = @import("std");
const builtin = @import("builtin");

const is_windows = builtin.os.tag == .windows;

pub const Kind = enum {
    /// Picks one of two arms of a path (a default-on path's `=0`, or an opt-in arm); retires two releases after
    /// `since`, with its losing arm.
    kill,
    /// Traces, profiles, dumps, probes, µbenches and fault injection; never changes what is served. Armed only
    /// through `MLX_SERVE_DIAG`, so its name carries no `MLX_SERVE_` prefix.
    diag,
    /// A number or plan the code should measure instead; becomes a constant or a per-machine table, two releases
    /// after `since`.
    tuning,
    /// A user-facing or system variable; no expiry.
    public,
    /// A test input: fixture paths and env-gated tests; unset, the test skips.
    fixture,
};

pub const Type = enum { flag, int, float, text };

pub const Var = struct {
    kind: Kind,
    type: Type,
    /// What unset means: a value, a named constant, or the arm in words.
    default: []const u8,
    /// The folder under src/ that reads it.
    owner: []const u8,
    /// The release that first shipped it (`-` for the system's own variables).
    since: []const u8,
    doc: []const u8,
};

/// The registration of `name`; a name missing from `vars` is a compile error.
pub fn info(comptime name: @EnumLiteral()) Var {
    const n = @tagName(name);
    if (!@hasDecl(vars, n)) @compileError("env: " ++ n ++ " is not registered in this plugin's src/env.zig");
    return @field(vars, n);
}

/// The raw value of a registered variable, or null when unset.
pub fn get(comptime name: @EnumLiteral()) ?[*:0]const u8 {
    return named(@tagName(name));
}

/// `get` for a name built at compile time (a plugin's `tag ++ "_ROUTE_TRACE"`, a helper's comptime parameter).
pub fn named(comptime n: []const u8) ?[*:0]const u8 {
    if (!@hasDecl(vars, n)) @compileError("env: " ++ n ++ " is not registered in this plugin's src/env.zig");
    const z = comptime std.fmt.comptimePrint("{s}", .{n});
    switch (comptime @field(vars, n).kind) {
        .public, .tuning => if (snapshot_taken) return Slot(n).value,
        .diag => return diagFind(span(.MLX_SERVE_DIAG) orelse "", comptime diagToken(n), &DiagValue(n).buf),
        .kill, .fixture => {},
    }
    return std.c.getenv(z);
}

pub fn span(comptime name: @EnumLiteral()) ?[:0]const u8 {
    return if (get(name)) |v| std.mem.span(v) else null;
}

/// Set and not starting with `0`: `FOO=0` is off, `FOO=` and `FOO=yes` are on.
pub fn on(comptime name: @EnumLiteral()) bool {
    comptime expectType(name, .flag);
    return onValue(get(name));
}

/// A default-on kill switch: on unless `FOO=0` (`on` reads unset as off).
pub fn notOff(comptime name: @EnumLiteral()) bool {
    comptime expectType(name, .flag);
    return notOffValue(get(name));
}

pub fn notOffValue(raw: ?[*:0]const u8) bool {
    const v = raw orelse return true;
    return v[0] != '0';
}

/// Set at all, `FOO=0` included.
pub fn present(comptime name: @EnumLiteral()) bool {
    return get(name) != null;
}

/// Exactly `1`.
pub fn one(comptime name: @EnumLiteral()) bool {
    comptime expectType(name, .flag);
    const v = get(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// Base 10; `default` when unset, empty or unparseable.
pub fn int(comptime name: @EnumLiteral(), comptime T: type, default: T) T {
    comptime expectType(name, .int);
    return intValue(T, get(name), default);
}

/// A finite, non-negative number; `default` otherwise.
pub fn float(comptime name: @EnumLiteral(), default: f32) f32 {
    comptime expectType(name, .float);
    return floatValue(get(name), default);
}

/// `on`, asked once: the first answer is latched in `cache`.
pub fn onCached(cache: *?bool, comptime name: @EnumLiteral()) bool {
    if (cache.*) |v| return v;
    const v = on(name);
    cache.* = v;
    return v;
}

/// A variable whose name is chosen at run time (`--api-key-env`, a provider's key variable, a plugin's lever
/// through the Host table); read on every call, registered or not.
pub fn byName(name: [*:0]const u8) ?[*:0]const u8 {
    return std.c.getenv(name);
}

/// The process environment as the C runtime holds it, for a child process that inherits it (`posix_spawn`).
pub fn block() [*:null]?[*:0]u8 {
    return std.c.environ;
}

/// Whether any diag token starting with `prefix` is armed and not `0` (the qwen4 profilers, `qwen4-profile-`).
pub fn diagAny(comptime prefix: []const u8) bool {
    var it = std.mem.splitScalar(u8, span(.MLX_SERVE_DIAG) orelse "", ',');
    while (it.next()) |item| {
        if (!std.mem.startsWith(u8, item, prefix)) continue;
        const eq = std.mem.indexOfScalar(u8, item, '=') orelse return true;
        if (!std.mem.startsWith(u8, item[eq + 1 ..], "0")) return true;
    }
    return false;
}

/// Reads every `public` and `tuning` variable (`MLX_SERVE_DIAG` among them) once; `main` calls it first.
pub fn init() void {
    @setEvalBranchQuota(10_000);
    inline for (comptime std.meta.declarations(vars)) |n| {
        switch (comptime @field(vars, n).kind) {
            .public, .tuning => Slot(n).value = std.c.getenv(n),
            else => {},
        }
    }
    snapshot_taken = true;
}

/// Sets a registered variable for this process; `get` answers with it from then on.
pub fn set(comptime name: @EnumLiteral(), value: [*:0]const u8) void {
    _ = comptime info(name);
    _ = setForeign(@tagName(name), value);
    if (snapshot_taken) init();
}

/// Sets a variable another library reads (MLX's distributed rank, ds4's kernel sources); false when the C
/// runtime refuses.
pub fn setForeign(name: [*:0]const u8, value: [*:0]const u8) bool {
    return (if (is_windows) c._putenv_s(name, value) else c.setenv(name, value, 1)) == 0;
}

/// Unsets a variable `setForeign` set.
pub fn unsetForeign(name: [*:0]const u8) void {
    _ = if (is_windows) c._putenv_s(name, "") else c.unsetenv(name);
}

/// Whether `name` is one of `vars` (a plugin option may not reuse it).
pub fn registered(name: []const u8) bool {
    inline for (comptime std.meta.declarations(vars)) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

pub fn unset(comptime name: @EnumLiteral()) void {
    _ = comptime info(name);
    _ = if (is_windows) c._putenv_s(@tagName(name), "") else c.unsetenv(@tagName(name));
    if (snapshot_taken) init();
}

/// Test seam: `name` holds `value` (null: unset) until `restore` puts back what was there.
pub fn override(comptime name: @EnumLiteral(), value: ?[*:0]const u8) Override(name) {
    var o: Override(name) = .{};
    if (get(name)) |v| {
        const s = std.mem.span(v);
        o.len = @min(s.len, o.buf.len - 1);
        @memcpy(o.buf[0..o.len], s[0..o.len]);
        o.buf[o.len] = 0;
        o.had = true;
    }
    if (value) |v| set(name, v) else unset(name);
    return o;
}

pub fn Override(comptime name: @EnumLiteral()) type {
    return struct {
        buf: [512]u8 = undefined,
        len: usize = 0,
        had: bool = false,

        pub fn restore(self: *const @This()) void {
            if (self.had) set(name, self.buf[0..self.len :0].ptr) else unset(name);
        }
    };
}

pub fn onValue(raw: ?[*:0]const u8) bool {
    const v = raw orelse return false;
    return v[0] != '0';
}

pub fn intValue(comptime T: type, raw: ?[*:0]const u8, default: T) T {
    const s = std.mem.span(raw orelse return default);
    if (s.len == 0) return default;
    return std.fmt.parseInt(T, s, 10) catch default;
}

pub fn floatValue(raw: ?[*:0]const u8, default: f32) f32 {
    const s = std.mem.span(raw orelse return default);
    if (s.len == 0) return default;
    const v = std.fmt.parseFloat(f32, s) catch return default;
    return if (std.math.isFinite(v) and v >= 0) v else default;
}

const c = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    extern "c" fn _putenv_s(name: [*:0]const u8, value: [*:0]const u8) c_int;
};

var snapshot_taken = false;

/// One process-lifetime slot per snapshotted variable, keyed by its registration (a decl's address is unique).
fn Slot(comptime n: []const u8) type {
    return SlotOf(&@field(vars, n));
}

fn SlotOf(comptime v: *const Var) type {
    return struct {
        const of = v;
        var value: ?[*:0]const u8 = null;
    };
}

fn expectType(comptime name: @EnumLiteral(), comptime t: Type) void {
    if (info(name).type != t) @compileError("env: " ++ @tagName(name) ++ " is registered as ." ++ @tagName(info(name).type));
}

/// `STEP_TRACE` -> `step-trace`.
fn diagToken(comptime n: []const u8) []const u8 {
    var out: [n.len]u8 = undefined;
    for (n, 0..) |ch, i| out[i] = if (ch == '_') '-' else std.ascii.toLower(ch);
    const final = out;
    return &final;
}

/// The longest value a diag token carries (`DiagValue.buf` less its NUL): a longer one is cut, so a consumer that turns
/// a diag value into a path must refuse a value this long rather than use a truncated one.
pub const diag_value_max = 255;

/// A diag's value, NUL-terminated for `get`: one buffer per registration.
fn DiagValue(comptime n: []const u8) type {
    return struct {
        const of = &@field(vars, n);
        var buf: [diag_value_max + 1]u8 = undefined;
    };
}

/// What the comma list gives `token`: `1` for the bare token, the text after `=` for `token=value` (copied into
/// `out`), null when absent.
fn diagFind(list: []const u8, token: []const u8, out: []u8) ?[*:0]const u8 {
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |item| {
        if (std.mem.eql(u8, item, token)) return "1";
        if (item.len > token.len and item[token.len] == '=' and std.mem.startsWith(u8, item, token)) {
            const v = item[token.len + 1 ..];
            if (out.len == 0) return null;
            // `out` is the caller's buffer: a value wider than it is cut to what it holds, and to what a diag token
            // promises to carry.
            const len = @min(v.len, @min(diag_value_max, out.len - 1));
            @memcpy(out[0..len], v[0..len]);
            out[len] = 0;
            return out[0..len :0].ptr;
        }
    }
    return null;
}

/// Every environment variable the code reads, one line each; sorted by kind, then name.
pub const vars = struct {
    pub const HOME: Var = .{ .kind = .public, .type = .text, .default = "/tmp where a caller needs one", .owner = "host", .since = "-", .doc = "the user's home: ~/.mlx-serve (models, settings, logs, caches)" };
    pub const MLX_SERVE_DIAG: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = ".", .since = "-", .doc = "comma list of diag tokens (`step-trace`, `decode-graph-dump=/path`): arms each diag variable by name" };
    pub const INKLING2_FAST_FUSED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "inkling2_fast", .since = "26.11.4", .doc = "Inkling 2 one-row step kernels (=0: the op chain)" };
    pub const INKLING2_FAST_PIPELINES_AT_LOAD: Var = .{ .kind = .kill, .type = .text, .default = "~/.mlx-serve/inkling2_fast", .owner = "inkling2_fast", .since = "26.12.1", .doc = "Inkling 2: a folder for this build, machine and composition's record of first kernel launches, replayed at load so their pipelines are built before ready; it takes first launches until the load is ready, and a launch then does no work for it (=0: none)" };
    pub const INKLING2_FAST_TREE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "inkling2_fast", .since = "26.11.4", .doc = "Inkling 2 DFlash2 GPU draft tree and fused accept (=0: chain verify)" };
    pub const GQMM_UBENCH: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "sdk/blocks/moe", .since = "26.10.2", .doc = "gather-QMM NAX ubench (`sweep`: every tile config)" };
    pub const INKLING2_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "inkling2_fast", .since = "26.11.3", .doc = "an Inkling 2 pack dir whose lm_head the last-row test reads" };
    pub const INKLING2_DFLASH2_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "inkling2_fast", .since = "26.11.4", .doc = "incoai/Inkling-2-Mini-DFlash2's directory, for the DFlash2 parity test" };
    pub const INKLING2_DFLASH2_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "inkling2_fast", .since = "26.11.4", .doc = "tests/dump_inkling2_dflash2_fixtures.py's output (the reference's block rows and selector path)" };
};
