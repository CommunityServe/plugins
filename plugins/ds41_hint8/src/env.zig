//! This plugin's copy of mlx-serve's src/env.zig (scripts/sync_ds41.py): its accessors, and only the variables
//! the copied runner reads. The runner's levers are `DS41_HINT8_<NAME>` here (legacy `NVFP4_DS41_<NAME>` aliases
//! remain supported as fallbacks when `DS41_HINT8_<NAME>` is unset; mlx-serve's in-tree runner reads
//! `MLX_SERVE_DSV41_<NAME>`).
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

pub const primary_prefix = "DS41_HINT8_";
pub const legacy_prefix = "NVFP4_DS41_";

/// Reads `DS41_HINT8_<suffix>` first, falling back to legacy `NVFP4_DS41_<suffix>` when unset.
pub fn getenvPrefixed(comptime suffix: []const u8) ?[*:0]const u8 {
    return std.c.getenv(primary_prefix ++ suffix) orelse std.c.getenv(legacy_prefix ++ suffix);
}

fn legacyName(comptime n: []const u8) ?[:0]const u8 {
    if (!std.mem.startsWith(u8, n, primary_prefix)) return null;
    return comptime std.fmt.comptimePrint("{s}{s}", .{ legacy_prefix, n[primary_prefix.len..] });
}

fn rawRead(comptime n: []const u8) ?[*:0]const u8 {
    const z = comptime std.fmt.comptimePrint("{s}", .{n});
    if (std.c.getenv(z)) |v| return v;
    if (comptime legacyName(n)) |leg| return std.c.getenv(leg.ptr);
    return null;
}

/// `get` for a name built at compile time (a plugin's `tag ++ "_ROUTE_TRACE"`, a helper's comptime parameter).
pub fn named(comptime n: []const u8) ?[*:0]const u8 {
    if (!@hasDecl(vars, n)) @compileError("env: " ++ n ++ " is not registered in this plugin's src/env.zig");
    switch (comptime @field(vars, n).kind) {
        .public, .tuning => if (snapshot_taken) return Slot(n).value,
        .diag => return diagFind(span(.MLX_SERVE_DIAG) orelse "", comptime diagToken(n), &DiagValue(n).buf),
        .kill, .fixture => {},
    }
    return rawRead(n);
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

/// A default-on flag: on unless set to a value starting with `0` (`notOff` by its levers' name).
pub const onUnlessZero = notOff;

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
            .public, .tuning => Slot(n).value = rawRead(n),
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
    const n = @tagName(name);
    _ = if (is_windows) c._putenv_s(n, "") else c.unsetenv(n);
    if (comptime legacyName(n)) |leg| {
        _ = if (is_windows) c._putenv_s(leg.ptr, "") else c.unsetenv(leg.ptr);
    }
    if (snapshot_taken) init();
}

/// Test seam: `name` holds `value` (null: unset) until `restore` puts back what was there.
pub fn override(comptime name: @EnumLiteral(), value: ?[*:0]const u8) Override(name) {
    _ = comptime info(name);
    const n = @tagName(name);
    var o: Override(name) = .{};
    if (std.c.getenv(n)) |v| {
        const s = std.mem.span(v);
        o.len = @min(s.len, o.buf.len - 1);
        @memcpy(o.buf[0..o.len], s[0..o.len]);
        o.buf[o.len] = 0;
        o.had = true;
    }
    if (comptime legacyName(n)) |leg| {
        if (std.c.getenv(leg.ptr)) |v| {
            const s = std.mem.span(v);
            o.legacy_len = @min(s.len, o.legacy_buf.len - 1);
            @memcpy(o.legacy_buf[0..o.legacy_len], s[0..o.legacy_len]);
            o.legacy_buf[o.legacy_len] = 0;
            o.had_legacy = true;
        }
    }
    if (value) |v| set(name, v) else unset(name);
    return o;
}

pub fn Override(comptime name: @EnumLiteral()) type {
    return struct {
        buf: [512]u8 = undefined,
        len: usize = 0,
        had: bool = false,
        legacy_buf: [512]u8 = undefined,
        legacy_len: usize = 0,
        had_legacy: bool = false,

        pub fn restore(self: *const @This()) void {
            const n = @tagName(name);
            if (self.had) {
                _ = setForeign(n, self.buf[0..self.len :0].ptr);
            } else {
                unsetForeign(n);
            }
            if (comptime legacyName(n)) |leg| {
                if (self.had_legacy) {
                    _ = setForeign(leg.ptr, self.legacy_buf[0..self.legacy_len :0].ptr);
                } else {
                    unsetForeign(leg.ptr);
                }
            }
            if (snapshot_taken) init();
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
    pub const MLX_ENABLE_TF32: Var = .{ .kind = .public, .type = .flag, .default = "on", .owner = "mlx", .since = "26.9.3", .doc = "MLX's own TF32 switch; the QSA score and Idol's 3xTF32 RePo follow it" };
    pub const MLX_METAL_FAST_SYNCH: Var = .{ .kind = .public, .type = .flag, .default = "on in a Thunderbolt group, else MLX's off", .owner = "engines/mlx/cluster", .since = "unreleased", .doc = "MLX's shared-memory GPU/CPU fences; the group's collectives hand off through them" };
    pub const MLX_SERVE_DIAG: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = ".", .since = "-", .doc = "comma list of diag tokens (`step-trace`, `decode-graph-dump=/path`): arms each diag variable by name" };
    pub const MLX_SERVE_DSV4_DSPARK: Var = .{ .kind = .public, .type = .flag, .default = "on (drafting; --dspark sets 1 to load the stages)", .owner = "engines/mlx/spec", .since = "26.7.12", .doc = "DSpark drafting on DeepSeek-V4, V4.1 and plugin draft stages (=0 off); V4 loads its stages only at 1 (--dspark) or f (force: skips the fit check); on V4.1 any set value that does not start with 0 loads them even under --no-mtp, which still keeps drafting off" };
    pub const DSV41_TP_SUM: Var = .{ .kind = .kill, .type = .text, .default = "auto", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "DeepSeek-V4.1 tensor group sums: auto (activation dtype past a pair, a pair's rule otherwise), bf16 (at any size), f32 (a wider payload past a pair); any other value refuses the load; rank 0's value reaches the workers in its plan" };
    pub const MLX_SERVE_DSPARK_POLICY2: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx/spec", .since = "26.11.5", .doc = "on (default; =0: the GLM-5.3-priced policy): a DeepSeek-V4.1 DSpark request verifies the rows that maximize tokens less its own decode rate times the round's measured ms, its calibration learns the first unverified draft from the next token, and its drafting backoff waits at most 8 plain rounds; read at request start" };
    pub const MLX_SERVE_DSPARK_POLICY2_MODELED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx/spec", .since = "26.11.5", .doc = "on (default; =0 the stopwatch-priced policy2): the DSpark policy2 prices a round's time by its fitted ladder in plain steps, never the round timers, so a request's verify widths (and a greedy text) repeat from run to run and box to box; read at request start" };
    pub const DS41_HINT8_ATTN_F16: Var = .{ .kind = .kill, .type = .flag, .default = "off (lossless); under --precision lossy on without NAX, off on NAX", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "a DeepSeek-V4.1 prompt-attention call the flash kernel and the gather do not take runs an f16 core (f16 scores and probabilities): LOSSY, farther from float64 than the f32 chain; off under lossless on every GPU (the f32 chain); under --precision lossy on without NAX and off on NAX unless named on (=1); read at load" };
    pub const DS41_HINT8_CED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "DeepSeek-V4.1 CED prefill chunks (=0: full forward)" };
    pub const DS41_HINT8_PROMPT_ASYNC_EVAL: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 waited for): a DeepSeek-V4.1 prompt pass's last wide layer is committed, not waited for, as the layers before it are (the same arrays in the same order); off beside a streamed bank, a pair or a tensor split" };
    pub const DS41_HINT8_PF_CED_HC: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the hc pre-norm a span at a time): a DeepSeek-V4.1 CED prompt pass's compressor at the split layer takes its hc pre-norm once over the pass's whole stream, not a span at a time (the compressor itself still a span at a time); the same words; read each call" };
    pub const DS41_HINT8_PF_ROPE_PAIRS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 an angle, cosine and sine an element): a DeepSeek-V4.1 wide prompt layer's query tail rope a thread a (row, pair) over the row's heads, the angle, cosine and sine once a pair, not once an element (the same words)" };
    pub const DS41_HINT8_PF_RMS_ROWS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 after MLX's contiguous copy): a DeepSeek-V4.1 prompt layer's query-latent rms norm reads its rows where q_kv's output holds them (MLX's single-row kernel and sums, the same words), not after MLX's contiguous copy" };
    pub const DS41_HINT8_CED_LAZY: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 every replay run): a DeepSeek-V4.1 prompt chunk's CED replay that another replaying chunk of the prompt follows is left to its first reader and dropped when that chunk replays (the same logits and window rows; the decoder rings' slots outside the window hold zeros)" };
    pub const DS41_HINT8_ENGRAM_LRU_MB: Var = .{ .kind = .kill, .type = .text, .default = "256", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "DeepSeek-V4.1 Engram LRU's size in MiB: the rows kept across a conversation's turns and their index, 1 to 16384, billed at load beside the host's bytes" };
    pub const DS41_HINT8_ENGRAM_RESIDENT: Var = .{ .kind = .kill, .type = .text, .default = "auto", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "DeepSeek-V4.1 Engram tables read into memory once at load, their rows then copied from it, not read from disk. auto: where the bill with them fits 7/8 of RAM and the GPU working set and the memory is free after the weights; wired: auto, then their host pages mlock'd (host only, not GPU residency: mlx-serve's MLX keeps the held tables' no-copy buffers in its wired residency set either way); 0: read from disk per lookup" };
    pub const DS41_HINT8_MOE_FP4_NAX: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 the routed gathers): DeepSeek-V4.1 fused fp4 MoE decode kernels (MXFP4, NVFP4 with per-expert scales) on a NAX GPU too, read each call (=0: there decode runs the routed gathers; without NAX the kernels always serve)" };
    pub const DS41_HINT8_MOE_PAIR_FP4: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "on (default; =0 the split gathers): a DeepSeek-V4.1 prompt call runs an fp4 bank's gate and up as one paired launch with moe_act in its epilogue, either format: NVFP4 with ModelOpt's per-expert scales in the epilogue, MXFP4 (or the MXFP4 view) with that step compiled out; a reorder held to bounds against float64: under 1% of the activation's words differ (measured about 0.2% on NVFP4, 0.0015% on MXFP4), each within one bf16 step of its row's largest value (a word the split path gives as zero keeps a tiny value), float64 l2 within 1.05x of the split path's over the test's sample (measured equal); read each call. Replaces MOE_PAIR_SCALED (NVFP4 only), which no release on main carried" };
    pub const DS41_HINT8_IN_PROJ_MIXR: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the mixes last, one threadgroup a mix): a DeepSeek-V4.1 decode in_proj of 3..6 rows (a DSpark verify) runs its hc mixes as one threadgroup a (mix, row), first in the grid, so the mixes no longer trail the launch by every row's stream (each row's sums as before: the same words); read each call" };
    pub const DS41_HINT8_DRAFT_FUSED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 the batched draft kernels): a DeepSeek-V4.1 DSpark stage of up to 6 draft rows runs on the fused decode kernels a trunk layer's decode runs (in_proj, wq_b, ffn_in, the fused MoE with the hc expand; a batched draft's stage the last two), its attention core as before, instead of the op chain; read each stage" };
    pub const DS41_HINT8_DRAFT_SAMPLE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 one-hot acceptance of argmax drafts): a sampled request's DeepSeek-V4.1 DSpark rounds draw each draft token from the draft's own distribution (softmax of its Markov-biased row at the request's temperature, inside the fused Markov chain) and accept it with min(1, p / q), resampling a reject from max(0, p - q), in place of the argmax draft's one-hot acceptance; greedy rounds unchanged; read each round" };
    pub const DS41_HINT8_DRAFT_QKV: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the stage's projections on MLX's quantized matmuls): a DeepSeek-V4.1 DSpark stage's wq_a and wkv rows are fused at load into the q_kv the fused decode in_proj reads, as a trunk layer's are (its wkv a row view of them, no second copy), so under DS41_HINT8_DRAFT_FUSED a one-state stage runs in_proj and wq_b on the fused decode kernels too; read at load" };
    pub const DS41_HINT8_HC_EXPAND_NORM: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 off): a wide prompt layer's FFN-side hc expand and norm as one launch into a fresh stream (the fused kernel a streamed bank's layers take), the stock launches' math; read each call" };
    pub const DS41_HINT8_PF_MOE_EPI: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the two argsorts): a DeepSeek-V4.1 prompt MoE call sorts its routed pairs by expert with the counting-sort route pack (three launches and one scatter, not two argsorts, a divide and two takes), the same words; read each call" };
    pub const DS41_HINT8_PF_GU_SEG: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the staged gather everywhere): under PF_FP4_GEMM a DeepSeek-V4.1 prompt MoE call's routed gate/up takes the seg 128 x 128 paired launch where the gather planner picks it (96 routed rows an expert and more), the staged gather elsewhere; the same words; read each call" };
    pub const DS41_HINT8_PF_KV_ROWS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 kv_row, one 512-thread threadgroup a row): a DeepSeek-V4.1 prompt call's window kv rows (more than 16) get kv_row's rms, rope and fp8 round trip from one simdgroup a row, the row width compiled in, no threadgroup memory or barrier; the same words; read each call" };
    pub const DS41_HINT8_PF_DOWN_TOKORD: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the down rows in expert order, unsorted by the combine): a DeepSeek-V4.1 prompt MoE call's staged fp4 down (PF_FP4_GEMM) writes each expert row straight to its pair's slot (token order), and the combine, MOE_TAIL and the hc_v2 tail read the rows in place with no unsort gather; the same words; read each call" };
    pub const DS41_HINT8_PF_DOWN_BK32: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "on (default; =0 the 64-deep step): under PF_FP4_GEMM a DeepSeek-V4.1 prompt MoE call of 96 routed rows an expert and more runs its staged fp4 down (and PF_DOWN_TOKORD's scatter) on the 64 x 64 tile 32 deep a step (turbonax.gather.wide_down) instead of 64; the k16 blocks sum in the same order, so the same words; read each call" };
    pub const DS41_HINT8_PF_INT8: Var = .{ .kind = .kill, .type = .int, .default = "0", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "NOT LOSSLESS; a single-Mac (M5 Ultra 512 GB) feature. 3: a resident DeepSeek-V4.1 wide prompt pass runs wq_b and wo_b of the CED encoder's layers on w8a8's int8 GEMM (input and weight rotated by a signed 256-point Hadamard transform, an f32 scale a row each over int8 values; the int8 weights made from the mxfp8 weights at load, billed); 4: level 3, and the shared expert's gate/up and down and the fused wq_a+wkv on the same GEMM; 5: level 4's five sites on conforming HINT8-RF (I8-H256-RF) instead, each weight made at load from its MXFP8 rows by the HINT8 standard's retrofit (H256, a scale a row, plain rounding) and the activations by its quantizer, on TurboNAX's gemmI8; the decoder layers stay exact on every call; inert (a load line names why) on a two-Mac pair, a tensor split, streamed weights or without NAX; the served text can change; 0 and every other value (default 0; lossless): the exact path; --precision lossy picks 5; read at load" };
    pub const DS41_HINT8_PF_FP4_GEMM: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 MLX's gather_qmm): a DeepSeek-V4.1 prompt MoE call runs an fp4 bank's routed gate/up (with moe_act) and down on the staged NAX gather (activations and weight words a 64-deep step ahead, one barrier a step, K and N compiled in), the same words; read each call" };
    pub const DS41_HINT8_WOA_JOIN: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 two copies): a wide prompt layer joins its spans' wo_a rows from their groups' views (one copy where each span's reshape and the join made two), the same math; read each call" };
    pub const DS41_HINT8_PF_HC_V2: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the five passes): a resident DeepSeek-V4.1 wide prompt layer on a NAX GPU (bf16, the release's hc shapes) runs its hyper-connections in three passes over the stream (the FFN side's expand, norm and mixes; the tail's expand with the next layer's attention-side norm and mixes), 64 rows a threadgroup sharing the mix weights; an f32 reorder held to bounds: the attention side's mixes and split within 1e-5 of float64 in l2 and max (measured 2-6x farther than the five passes, at the 1e-7 level, below the bf16 rounding that follows), every other output within 1.01x of the five passes' float64 l2, the stream the same words; read each call" };
    pub const DS41_HINT8_PF_PASS_SIZE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 8192-row chunks and a tail): a resident DeepSeek-V4.1 prompt runs in near-equal passes no wider than the widest pass the load-time memory share bills (`--prefill-chunk` narrows it), not 8192-row chunks and a short tail; each pass runs its MoE over all of its rows in one call, and with every Engram table held a chunk sends no lead pass ahead; no layer pair or tensor split; read at load" };
    pub const DS41_HINT8_PF_PASS_CEIL: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "on (default; =0 the memory-sized width): under PF_PASS_SIZE a DeepSeek-V4.1 memory-sized prompt pass's working set (its prompt bill) is capped at PASS_KNEE_BYTES, the bill of the 39,680 rows (155 spans) measured as the knee on the M5 Ultra 512 GiB at 1M prompt rows on both fp4 formats (wider passes' fresh allocations, which the pass's reserve does not hold, cost more than their fewer passes save); a machine whose share sizes a narrower pass keeps it, one with more memory stops at the cap; --prefill-chunk is never capped; a reorder (a different partition into passes); read at load" };
    pub const DS41_HINT8_PF_IDX_NAX: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 idx_tile): a DeepSeek-V4.1 wide prompt span's indexer scores run on the matrix units (pf_idx_score: 8 rows a threadgroup over a range of 16-key tiles, the 32 heads' queries in registers), not idx_tile's 8x8 simdgroup matrices; f32 sums in another order; read each call" };
    pub const DS41_HINT8_PF_CED_COMP: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "on (default; =0 span by span): under DS41_HINT8_PF_CED_HC, a DeepSeek-V4.1 CED prompt pass's compressor at the split layer (ratio 1) projects each span as today, then norms, makes the index keys (a span's groups at a time) and ropes every span's rows in one pass of its ops: the same words in a few launches, not about 50 a span; read each call" };
    pub const DS41_HINT8_PF_COMP_PASS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "on (default; =0 span by span): a DeepSeek-V4.1 wide prompt layer's compressor (under DS41_HINT8_PF_COMP_BF16) pools, norms and ropes every span's rows in one pass of its ops instead of span by span, each span's index-key linear still over its own groups: the same words in about 15 launches a layer, not about 1,000" };
    pub const DS41_HINT8_PF_IDX_PASS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "on (default; =0 per span): a DeepSeek-V4.1 wide prompt layer's indexer queries (wq_b, rope and fp4 round trip) and head weights over the whole pass before its span loop, each span reading its rows; the head weights on one shape-cut launch (TurboNAX gemm_n32, 16 partial sums of 320 products) in place of MLX's split GEMM per span (a reorder)" };
    pub const DS41_HINT8_PF_COMP_BF16: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 a TF32 GEMM per 256-row span): on a NAX GPU a DeepSeek-V4.1 wide prompt layer's compressor projection (wkv and wgate, bf16 weights, f32 out) runs once over all of the layer's rows, each GEMM one launch with its MMA in bf16, each 256-wide K block summed in its own f32 tile and then added (every product exact; no farther from float64 than the per-span TF32 chain); read each call" };
    pub const DS41_HINT8_PF_ROUTE_PACK: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 route.metal's top-6 and the one-threadgroup pack scan): a DeepSeek-V4.1 prompt layer's router top-6 (past 32 rows) on one simdgroup a row with no threadgroup barrier, and its route pack's offsets scan on a whole 1024-thread threadgroup instead of one thread an expert walking every block twice: the same words; read each call" };
    pub const DS41_HINT8_PF_ROUTER_BF16: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the f32 chain: MLX's words, as one launch where MLX runs its regular kernel): on a NAX GPU a DeepSeek-V4.1 wide prompt layer's router logits (x and gate_w both bf16, f32 out), where MLX runs its single-sum kernel (1,707 rows and more at 384 experts), run as one launch with its MMA in bf16 into f32 accumulators: every product exact and the same single sum, the same words; narrower calls keep MLX's split-K matmul; read each call" };
    pub const DS41_HINT8_PF_KEEP_WIDE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 fresh allocations, the reserve never armed): a DeepSeek-V4.1 prompt pass's large intermediates come from a reserve of Metal buffers MLX keeps outside its cache (patches/mlx-metal-wide-reserve.patch), allocated and written once at load at the pinned pass width, not fresh in every request's first layer (the same words); inside the pass's billed working set; armed only under DS41_HINT8_PF_PASS_SIZE's pinned pass width; declined by name without the patched libmlx, with no array of 64 MB or more, or past the pass's working set; read at load" };
    pub const DS41_HINT8_PF_ENGRAM_PASS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 once per span): a DeepSeek-V4.1 wide prompt layer's Engram wkv runs once over each run of 16 spans' rows (M = 4096, not a span's 256), each span's gate on its slice; read each call" };
    pub const DS41_HINT8_MOE_TAIL: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 two launches): a DeepSeek-V4.1 resident wide prompt layer's MoE combine (unsort, k-sum, shared add) and its hc expand in one launch, the combined rows never in memory; the same words; read each call" };
    pub const DS41_HINT8_MXFP4_VIEW: Var = .{ .kind = .kill, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "serves pow2-scale NVFP4 routed banks as MXFP4; default off keeps NVFP4" };
    pub const DS41_HINT8_HEAD8: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "DeepSeek-V4.1 dense LM head requantized to 8-bit (=0: as shipped); a pack with the hint8_trunk marker serves its head as shipped unless this or DS41_HINT8_PRECISION is set" };
    pub const DS41_HINT8_DRAFT_VOCAB_PROMPT: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the file's ids alone): under DS41_HINT8_DRAFT_VOCAB a request's own prompt ids (its 16384 most frequent outside the file) join the DeepSeek-V4.1 DSpark drafts' vocabulary before its first round, scored through their rows of the trunk's head, so a prompt's identifiers and languages stay draftable; read per request" };
    pub const DS41_HINT8_DRAFT_VOCAB: Var = .{ .kind = .kill, .type = .text, .default = "unset: the pack's draft-vocab.txt where it has one, else the whole vocabulary", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "path (empty or 0: none, the pack's file too): a file of token ids (decimal, whitespace-separated): the DeepSeek-V4.1 DSpark drafts score only those ids (the LM head's and markov_head's rows of them), so a draft never proposes another id; the trunk and every verify keep the whole vocabulary, so only the drafts change; read at load" };
    pub const DS41_HINT8_EXACT: Var = .{ .kind = .kill, .type = .text, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "DeepSeek-V4.1 exact DSpark (unset, empty or 0: off). Another value: verify rows run plain decode's kernels, so a greedy drafted request's output equals plain decode bit for bit, one request at a time (copy verifies cut to 5 drafts). solo: that, and every request on the model decodes alone (no batched decode, DSpark never yields to company). One owner (deepseek_v41/decode/plan.zig) gives each verify row its plain step's kernel for every decode op, or a multi-row plan a test holds to the one-row launch; a declined kernel is a counted, logged miss. It needs an Apple GPU of the M3 generation or later, bf16, a resident unsplit pack in MLX arrays the fused decode kernels read; any other load is refused. Without NAX the verify tail runs a row at a time; solo is served only there; read at load" };
    pub const DS41_HINT8_FLASH_ATTN: Var = .{ .kind = .kill, .type = .text, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "DeepSeek-V4.1 prompt attention, every pack (on by default): unset, empty or 1, each prompt-attention call (a wide layer's span, a one-span call, a replay tail) as one flash kernel at any pick count within 1,024 columns (window plus picks) (keys in blocks of 128, an online softmax, the scores and probabilities never in memory), its heads into the run region; NOT exact (the probabilities round to f16 before the division); =1 refuses by name a prompt-attention call the kernel cannot take; 0: the gather (picks in tiles of 64; on NAX another count takes the f32 chain, without NAX DS41_HINT8_ATTN_F16's core)" };
    pub const DS41_HINT8_FLASH_TRIM: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 FLASH_ATTN's text): DeepSeek-V4.1 wide prompt layers' flash attention spans on FLASH_ATTN's kernel with its block max over the raw scores, scaled once, and 8-byte output stores: the same values as DS41_HINT8_FLASH_ATTN, word for word; the default follows DS41_HINT8_FLASH_ATTN (off with it), =1 beside DS41_HINT8_FLASH_ATTN=0 refused by name; 0 or 1 only, another value refused by name; read at load" };
    pub const DS41_HINT8_FLASH_PSUM: Var = .{ .kind = .kill, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "=1: DeepSeek-V4.1 wide prompt layers' flash attention spans with the row sum l over the f16 P the accumulator takes (DS41_HINT8_FLASH_ATTN: over the f32 exps before their rounding), so the key that carries a row has its rounding cancel; nearer float64, the same numerics class and launches; refuses DS41_HINT8_FLASH_ATTN=0 by name; 0 or 1 only, another value refused by name; off: FLASH_ATTN's sums" };
    pub const DS41_HINT8_FFN_IN_SINK: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 launch 2 runs the mix tail itself): the DeepSeek-V4.1 decode ffn_in launch 2 leaves its mix tail (the 40 slices' reduce and the Sinkhorn split of the FFN's hc mixes) to its own one-threadgroup launch, which only the MoE down's hc expand reads, so the MoE up starts when the router's top K is in; the same words; read each call" };
    pub const DS41_HINT8_SPEC_ENGRAM_AHEAD: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 each verify reads and projects its own Engram rows): under DS41_HINT8_SPEC_SYNC, a DeepSeek-V4.1 DSpark round queues the next verify's Engram kv behind the next draft (its rows [t1, the drafts] hashed on the GPU, gathered from the wrapped tables, projected by wkv), so the GPU runs it while the host reads the draft and builds the verify, and the verify only gates it: the same words; read each round" };
    pub const DS41_HINT8_SPEC_SYNC: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the host reads each verify and builds the next draft after it): a DeepSeek-V4.1 greedy DSpark round accepts on the GPU: the verify's argmax, the accepted count and the next token stay GPU arrays, the verify's main rows go to the stage windows, and the next round's draft (its token, position and window read the GPU's) is queued behind the verify before the host reads the count; the next round collects that draft. The same verify and accept rule, so the same kept tokens (a draft's bits can move with the row count main_proj sees); resident packs, one process, a context at least the sliding window long" };
    pub const DS41_HINT8_FFN_IN_R5_COLS1: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 two columns a simdgroup at 5 rows, as at 6): the DeepSeek-V4.1 fused decode ffn_in launch 1 at 5 rows (a 5-row verify) gives a simdgroup one output column instead of two (the same bytes); off: two; read each call" };
    pub const DS41_HINT8_DRAFT_POS_ONCE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 each stage rebuilds its ring slots and positions): a DeepSeek-V4.1 GPU-accept DSpark draft makes its window ring slots and row positions once for its stages instead of once a stage (the same int32 values, so the same bytes); off: each stage's own; read each draft" };
    pub const DS41_HINT8_FUSE_WQB_RING: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 a slice_update launch): the DeepSeek-V4.1 fused decode wq_b launch also writes the step's window rows into the layer's ring (a copy of the ring with the rows at their slots), so no slice_update launch sits between wq_b and attention; off: the ring's own write; read each call" };
    pub const DS41_HINT8_ENGRAM_GPU_IDS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the host hash): a DeepSeek-V4.1 decode step whose token is still on the GPU hashes its Engram row ids on the GPU and gathers the rows from the held tables there (the fused wkv), so the whole step is committed before the host reads the token (=0: layer 0, then a host wait for the token, the host hash and the rows); resident packs whose every Engram table is held; read at load" };
    pub const DS41_HINT8_ENGRAM_KV_SLOTS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the rows kernel): a DeepSeek-V4.1 decode row's Engram wkv runs slot-blocked (each 256-input table row's partial reduced alone with its rounding error carried, the partials added in slot order the same way; closer to float64 than the rows kernel, other bits); DS41_HINT8_ENGRAM_KV_CACHE (on by default) always runs the slot kernel, so =0 acts only where the cache does not serve; read each call" };
    pub const DS41_HINT8_ENGRAM_KV_CACHE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 no cache, the slot kernel computes every partial): a DeepSeek-V4.1 decode step on the GPU ids (DS41_HINT8_ENGRAM_GPU_IDS) keeps each Engram slot's wkv partial per table row in a GPU cache of at most 4 GB (billed at load where the load allocates it, cleared when the decoding state changes) and reads a repeated row's partial instead of its weights, on the slot-blocked kernel: the same bits as DS41_HINT8_ENGRAM_KV_SLOTS=1 without it; read at load" };
    pub const DS41_HINT8_FP4_READS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 MLX's reads): the DeepSeek-V4.1 fused fp4 MoE decode reads the shared expert's down e4m3 by bit placement and e8m0 as a float exponent times 2^8 (e4m3 S.1111.111 reads 480, e8m0 0xFF +Inf, codes 247 and up overflow) and sums each NVFP4 16-group apart; one of those codes in any layer's shared down turns it off for the whole load, by name; =0: MLX's reads, and an NVFP4 32-span with two equal scales summed in MXFP4's order (its MXFP4 conversion's bytes); read each call" };
    pub const DS41_HINT8_FP4_DEC_WORD: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 a byte at a time): the DeepSeek-V4.1 fused fp4 MoE decode kernels decode the routed e2m1 codes a 32-bit word at a time (four masked moves place two codes each, codes i and i + 4 in one half2) instead of a byte at a time: the same values in the same fma chain, the same bytes; read each call" };
    pub const DS41_HINT8_FP4_UP_SPLIT: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 one simdgroup both rows): the DeepSeek-V4.1 fused fp4 MoE gate/up launch gives the shared expert's gate row and up row a simdgroup each (one threadgroup, meeting in threadgroup memory), so its mxfp8 slot carries about a routed slot's bytes; the same chains, the same bytes; read each call" };
    pub const DS41_HINT8_FP8_FOLD: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 MLX's reads): the DeepSeek-V4.1 decode kernels' mxfp8 reads fold 2^8 onto the e8m0 scale with e4m3 read at 2^-8 (the earlier form: e8m0 0xFF reads +Inf, codes 247 and up overflow, e4m3 S.1111.111 reads 480) instead of MLX's reads, each dot times its scale; the same bytes on every finite code under 247; one of those codes in any layer's mxfp8 linear turns it off for the whole load, by name; =0: MLX's reads; read each call" };
    pub const DS41_HINT8_ATTN_DEC: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 dec_attn): the DeepSeek-V4.1 fused decode attention runs on its shape-cut kernel (dec_attn_tile: a simdgroup loads its channel slice of each key once for both Q K^T and P V, 16-byte loads, splits picked from the rows and keys; window-only keys run 2 splits of 64, a reorder no farther from float64 than dec_attn); read each call" };
    pub const DS41_HINT8_WOA_PLAIN: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 dec_wo_a): a DeepSeek-V4.1 decode step's attention splits are merged once (attn_merge, f32 heads, inverse rope) and wo_a runs as a plain grouped mxfp8 GEMV over them (dec_wo_a_plain: a threadgroup a tile of one group's outputs, a simdgroup a head; no per-tile merge, atomics or last-arriver); =0: dec_wo_a merging the splits in every tile; read each call" };
    pub const DS41_HINT8_MOE_DOWN_ORDER: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "on (default; =0 the row-major grid): a DeepSeek-V4.1 verify's fused fp4 MoE down launch of 3 rows or more runs its threadgroups column block major (a block's rows adjacent, so they read the shared expert and common picks back to back), the same bytes; off: row major; read each call" };
    pub const DS41_HINT8_FUSE_DOWN_SCALE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 three ops on the route): DeepSeek-V4.1 decode and verify put an NVFP4 bank's per-expert down scale on the routing weights inside the fused fp4 gate/up launch, not as three ops on the route (the same f32 products), read at load, resident path only" };
    pub const DS41_HINT8_FUSE_MXFP8_QMM: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "on (default; =0 off): DeepSeek-V4.1 mxfp8 linears over 1024 rows or more (a prompt chunk's) run MLX's quantized matmul (its NAX qmm reads the codes), not a dequantized bf16 weight and the dense GEMM; read at load, resident path only" };
    pub const DS41_HINT8_WEIGHT_PATH: Var = .{ .kind = .kill, .type = .text, .default = "auto", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "DeepSeek-V4.1 kernel family, read at load: resident = the in-memory fusions (DS41_HINT8_FUSE_DOWN_SCALE and FUSE_MXFP8_QMM, both on by default), refused by name on a pack whose experts stream or whose Engram tables are not all held; ssd = the streamed and staged kernels, no fusion; auto (unset or empty) resident when nothing streams and every Engram table is held, else ssd; another value is refused. The load logs the choice and why" };
    pub const DS41_HINT8_PRECISION: Var = .{ .kind = .kill, .type = .text, .default = "lossless", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 precision (`--precision` sets it): lossless (default) serves every EXACT, REORDER, TF32 and DRAFT-ONLY lever and HEAD8, the one accepted requantization; lossy adds the LOSSY picks of `deepseek_v41/levers.zig` (PF_INT8=5, ATTN_F16 without NAX, and a sampled DSpark request's typical acceptance at delta 0.3, eps 0.09 where no --mtp-typical, --mtp-tokenv3 or model mtp_acceptance sets it); any other value refuses the load; a lever's own variable wins over it; read at each load" };
    pub const DS41_HINT8_STACK_PREFILL: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "=0: every default-on DeepSeek-V4.1 prompt-pass lever of `deepseek_v41/levers.zig`'s prefill stack takes its =0 path; a lever's own variable wins over it; read at each load" };
    pub const DS41_HINT8_STACK_ATTENTION: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "=0: every default-on DeepSeek-V4.1 prompt-attention lever of `deepseek_v41/levers.zig`'s attention stack takes its =0 path; a lever's own variable wins over it; read at each load" };
    pub const DS41_HINT8_STACK_DECODE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "=0: every default-on DeepSeek-V4.1 decode and verify lever of `deepseek_v41/levers.zig`'s decode stack takes its =0 path; a lever's own variable wins over it; read at each load" };
    pub const DS41_HINT8_STACK_SPEC: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "=0: every default-on DeepSeek-V4.1 DSpark drafter lever of `deepseek_v41/levers.zig`'s spec stack takes its =0 path; a lever's own variable wins over it; read at each load" };
    pub const DS41_HINT8_STACK_MEMORY: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "=0: every default-on DeepSeek-V4.1 memory-for-speed lever of `deepseek_v41/levers.zig`'s memory stack takes its =0 path; a lever's own variable wins over it; read at each load" };
    pub const DSPARK_PROFILE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v4", .since = "26.7.12", .doc = "DeepSeek-V4 DSpark per-round profile" };
    pub const DSV41_PHASE: Var = .{ .kind = .diag, .type = .text, .default = "off", .owner = "ds41_hint8 src/phase_prof.zig", .since = "unreleased", .doc = "DeepSeek-V4.1 per-phase GPU profile (syncs at every phase): =<dir> writes per-chunk/per-round rows and per-request summaries there, the bare token logs each request's summary; =0 off" };
    pub const DSV41_TAP_DIR: Var = .{ .kind = .diag, .type = .text, .default = "unset (no tap)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "calibration tap directory for the built-in DeepSeek-V4.1 ablation stream tap: each prompt forward's per-layer stream means (its last rows) as tap-<stamp>.npy beside its .json sidecar, the dir 0700, the files 0600; a bare token or =0 leaves it off" };
    pub const DSV41_ROUTE_DUMP: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "each DeepSeek-V4.1 prompt MoE call with under 4 rows an expert (every call under DSV41_ROUTE_DUMP_WIDE) appends its routing to the named file (u32 rows, picks a row, experts, pairs, then the pairs' experts in expert order and their rows), a profile of the calls' expert reuse" };
    pub const DSV41_TRUNK_DUMP: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "a directory: each DeepSeek-V4.1 wide prompt pass writes the inputs of its trunk projections (the q/kv input, wq_b, wo_b, the shared expert's gate/up and down) at layers 3, 10 and 17, every stride-th row to at most 1,024 rows, raw bf16 (L<layer>_<name>.bin: u32 rows, u32 columns, then the words), for DS41_HINT8_PF_INT8's quality test" };
    pub const DSV41_ROUTE_DUMP_WIDE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "=1: DSV41_ROUTE_DUMP records every prompt MoE call, the wide passes too" };
    pub const DSV41_BENCH_ATTN: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 bench: one-token decode attention as a dependent chain (DSV41_BENCH_ATTN)" };
    pub const DSV41_BENCH_HC: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 bench: one hyper-connection stage as a dependent chain (DSV41_BENCH_HC = rows)" };
    pub const DSV41_BENCH_HC_ROUTE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "hc_v2 tail bench: a DSV41_ROUTE_DUMP file; each record at DSV41_BENCH_HC rows gives the served unsort the stock tails read, against the TOK builds reading in pair order (PF_DOWN_TOKORD)" };
    pub const DSV41_BENCH_MOEK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 bench: one-token FFN as a dependent chain, composed vs kernels (DSV41_BENCH_MOEK)" };
    pub const DSV41_EXACT_GATE: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "dsv41 exact: verify rows equal serial steps bit for bit at the release shapes (DSV41_EXACT_GATE)" };
    pub const DSV41_EXACT_GATE_BATCHED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: every part exact", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "dsv41 exact gate: the parts it leaves on the batched kernels (comma list of tail, engram, head, argmax), to measure what each contributes" };
    pub const DSV41_EXACT_GATE_OFF: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "dsv41 exact gate: run it with exact off and print the differences instead of asserting" };
    pub const DSV41_DEC_UBENCH: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the ubenches skip", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "dsv41 decode kernels: each kernel's ubench vs its byte floor and the chain it replaces" };
    pub const DSV41_GROUP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "dsv41 group: batched plain steps, verifies and drafts timed by states and rows (DSV41_GROUP)" };
    pub const DSV41_PPL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_PPL_TEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_PPL_WINDOWS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_PREFILL_ROWS: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.4", .doc = "dsv41 prefill rows: each wide layer stage's words per row whatever rows share the launch, 384 experts in both formats (DSV41_PREFILL_ROWS)" };
    pub const DSV41_ROUND: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" };
    pub const DSV41_ROUND_OFFSET: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" };
    pub const DSV41_ROUND_TEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" };
    pub const DSV41_STEP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 decode step: serial one-token steps as the server pipelines them (DSV41_STEP)" };
    pub const DSV41_STEP_CTX: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 decode step: serial one-token steps as the server pipelines them (DSV41_STEP)" };
    pub const DSV41_TF32_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "dsv41 tf32: a directory of a served run's f32 GEMM operands (<site>-<i>.safetensors); the trunk's sites read TF32-exact operands, each GEMM measured against float64 under the process's MLX_ENABLE_TF32" };
    pub const DSV41_TINY: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 fixture: prefill, chunked prefill, spans and decode match DeepSeek's reference (DSV41_TINY)" };
    pub const DSV41_VERIFY_ROWS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 verify width: time of a verify block per draft count (DSV41_VERIFY_ROWS)" };
    pub const DSV41_TRUNK_Q: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.5", .doc = "dsv41 pf int8 quality: <DSV41_TRUNK_DUMP dir>:<pack dir>, each trunk projection's served mxfp8 and int8 outputs against float64" };
    pub const DSV41_VERIFY_EXACT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.0", .doc = "dsv41 verify exact: on a real pack, each verify row's logits against the plain step's (DSV41_VERIFY_EXACT = the pack dir)" };
    pub const DSV41_VERIFY_EXACT_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "120", .owner = "plugins/deepseek_v41", .since = "26.11.0", .doc = "dsv41 verify exact: the plain steps the real-pack check decodes and verifies" };
    pub const DSV41_VERIFY_EXACT_DUMP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: no dump", .owner = "plugins/deepseek_v41", .since = "26.11.0", .doc = "dsv41 verify exact: a file for each plain step's token and logits hash" };
    pub const DSV41_VERIFY_EXACT_NODSPARK: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the stages load", .owner = "plugins/deepseek_v41", .since = "26.11.0", .doc = "dsv41 verify exact: the DSpark stages left unloaded, plain steps only" };
    pub const DSV41_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "test input read by `fixtureEnv`" };
    pub const DSV41_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 vision: tower, aligner and span match the reference" };
    pub const GLM5_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "test input read by `fixtureEnv`" };
    pub const GLM5_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "glm vision: tower and merger match the reference" };
    pub const MLX_SERVE_GGUF_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/quant/gguf", .since = "26.10.1", .doc = "real GGUF: stands in for a model dir, and --engine turns it off (set MLX_SERVE_GGUF_TEST_MODEL)" };
    pub const MLX_SERVE_TEST_FLIP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: every lever at its default", .owner = "sdk/testing", .since = "unreleased", .doc = "the flip proof: a lever (NAME, or NAME=value) every test starts at its other arm (`sdk/testing/world.zig`, `scripts/flip_proof.py`)" };
};

test "ds41_hint8 env: DS41_HINT8_* takes precedence over legacy NVFP4_DS41_* fallback" {
    const t = std.testing;
    const ov = override(.DS41_HINT8_PF_GU_SEG, null);
    defer ov.restore();
    try t.expect(get(.DS41_HINT8_PF_GU_SEG) == null);
    try t.expect(getenvPrefixed("PF_GU_SEG") == null);

    // Legacy alias works when primary is unset.
    try t.expect(setForeign("NVFP4_DS41_PF_GU_SEG", "0"));
    try t.expectEqualStrings("0", span(.DS41_HINT8_PF_GU_SEG).?);
    try t.expectEqualStrings("0", std.mem.span(getenvPrefixed("PF_GU_SEG").?));

    // Primary DS41_HINT8_* wins when both are set.
    set(.DS41_HINT8_PF_GU_SEG, "1");
    try t.expectEqualStrings("1", span(.DS41_HINT8_PF_GU_SEG).?);
    try t.expectEqualStrings("1", std.mem.span(getenvPrefixed("PF_GU_SEG").?));

    // unset clears both primary and legacy so legacy does not leak through.
    unset(.DS41_HINT8_PF_GU_SEG);
    try t.expect(get(.DS41_HINT8_PF_GU_SEG) == null);
    try t.expect(getenvPrefixed("PF_GU_SEG") == null);
}
