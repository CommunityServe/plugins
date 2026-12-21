//! Loads canonical default flags from `qwen4_hint8.env` at plugin startup (`overwrite = 0`).

const std = @import("std");
const kit = @import("mlx_serve");
const log = kit.log;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn remove(path: [*:0]const u8) c_int;

const embedded_hint4l_env = @embedFile("../qwen4_hint4l.env");
const embedded_hint4l_fast_env = @embedFile("../qwen4_hint4l_fast.env");
const embedded_hint8_env = @embedFile("../qwen4_hint8.env");

var g_loaded: std.atomic.Value(bool) = .init(false);

const ApplyStats = struct {
    loaded: usize = 0,
    overridden: usize = 0,
};

fn trimWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

fn stripInlineComment(val_raw: []const u8) []const u8 {
    const v = trimWs(val_raw);
    if (v.len >= 2 and ((v[0] == '"' and v[v.len - 1] == '"') or (v[0] == '\'' and v[v.len - 1] == '\''))) {
        return v[1 .. v.len - 1];
    }
    if (v.len > 0 and (v[0] == '"' or v[0] == '\'')) {
        const q = v[0];
        if (std.mem.indexOfScalarPos(u8, v, 1, q)) |end_q| {
            return v[1..end_q];
        }
    }
    for (v, 0..) |ch, i| {
        if (ch == '#' and (i == 0 or v[i - 1] == ' ' or v[i - 1] == '\t')) {
            return trimWs(v[0..i]);
        }
    }
    return v;
}

fn applyContent(content: []const u8, force_prefix: ?[]const u8) ApplyStats {
    var stats: ApplyStats = .{};
    var it = std.mem.splitScalar(u8, content, '\n');
    while (it.next()) |line_raw| {
        var line = trimWs(line_raw);
        if (line.len == 0 or line[0] == '#') continue;
        if (std.mem.startsWith(u8, line, "export ")) {
            line = trimWs(line["export ".len..]);
        }
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = trimWs(line[0..eq]);
        if (key.len == 0 or key.len >= 256) continue;
        if (std.mem.eql(u8, key, "MLX_SERVE_FLAGS")) continue;
        const val = stripInlineComment(line[eq + 1 ..]);
        if (val.len >= 4096) continue;

        var key_buf: [256]u8 = undefined;
        var val_buf: [4096]u8 = undefined;
        var off: usize = 0;
        if (force_prefix) |pfx| {
            if (pfx.len + key.len >= key_buf.len) continue;
            @memcpy(key_buf[0..pfx.len], pfx);
            off = pfx.len;
        }
        @memcpy(key_buf[off .. off + key.len], key);
        key_buf[off + key.len] = 0;
        @memcpy(val_buf[0..val.len], val);
        val_buf[val.len] = 0;

        const key_z: [*:0]const u8 = @ptrCast(key_buf[0 .. off + key.len :0]);
        const val_z: [*:0]const u8 = @ptrCast(val_buf[0..val.len :0]);
        if (std.c.getenv(key_z) != null) {
            stats.overridden += 1;
            continue;
        }
        if (setenv(key_z, val_z, 0) == 0) {
            stats.loaded += 1;
        }
    }
    return stats;
}

/// Recognizes `# @include <filename>` directives inside overlay `.env` files.
/// Rejects empty targets and path separators / `..` so includes resolve strictly to sibling preset names.
pub fn parseIncludeLine(line_raw: []const u8) ?[]const u8 {
    const line = trimWs(line_raw);
    if (line.len == 0 or line[0] != '#') return null;
    const after_hash = trimWs(line[1..]);
    if (!std.mem.startsWith(u8, after_hash, "@include")) return null;
    const rest = after_hash["@include".len..];
    if (rest.len == 0 or (rest[0] != ' ' and rest[0] != '\t')) return null;
    const target = trimWs(rest);
    if (target.len == 0 or target.len >= 256) return null;
    if (std.mem.indexOfScalar(u8, target, '/') != null or
        std.mem.indexOfScalar(u8, target, '\\') != null or
        std.mem.indexOf(u8, target, "..") != null)
    {
        return null;
    }
    return target;
}

/// Returns true iff `MLX_SERVE_QWEN4_PROFILE` requests the opt-in HINT4L fast-math overlay.
pub fn profileIsHint4lFast(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return false;
    const s = trimWs(raw);
    return std.ascii.eqlIgnoreCase(s, "hint4l_fast") or
        std.ascii.eqlIgnoreCase(s, "hint4l-fast") or
        std.ascii.eqlIgnoreCase(s, "hint4_fast") or
        std.ascii.eqlIgnoreCase(s, "hint4-fast") or
        std.ascii.eqlIgnoreCase(s, "fast");
}

fn embeddedByName(filename: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, filename, "qwen4_hint4l.env")) return embedded_hint4l_env;
    if (std.mem.eql(u8, filename, "qwen4_hint4l_fast.env")) return embedded_hint4l_fast_env;
    if (std.mem.eql(u8, filename, "qwen4_hint8.env")) return embedded_hint8_env;
    return null;
}

fn readFileBytes(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const f = std.c.fopen(path_z, "rb") orelse return null;
    defer _ = std.c.fclose(f);
    const n = std.c.fread(buf.ptr, 1, buf.len, f);
    if (n == buf.len) {
        log.warn("[qwen4_hint8] env file reached {d}-byte buffer cap; trailing defaults may be truncated\n", .{buf.len});
    }
    return buf[0..n];
}

fn loadFromPath(path_z: [*:0]const u8, buf: []u8) ?ApplyStats {
    const data = readFileBytes(path_z, buf) orelse return null;
    return applyContent(data, null);
}

fn applyIncludesFromContent(content: []const u8, source_path: ?[]const u8, inc_buf: []u8) void {
    var it = std.mem.splitScalar(u8, content, '\n');
    while (it.next()) |line_raw| {
        const target = parseIncludeLine(line_raw) orelse continue;
        // 1. Sibling directory of `source_path` (when loaded from an explicit path)
        if (source_path) |sp| {
            if (std.mem.lastIndexOfScalar(u8, sp, '/')) |slash| {
                var sib_buf: [4096]u8 = undefined;
                if (std.fmt.bufPrint(sib_buf[0 .. sib_buf.len - 1], "{s}/{s}", .{ sp[0..slash], target })) |sib_slice| {
                    sib_buf[sib_slice.len] = 0;
                    const sib_z: [:0]const u8 = sib_buf[0..sib_slice.len :0];
                    if (loadFromPath(sib_z.ptr, inc_buf)) |st| {
                        log.info("[qwen4_hint8] loaded {d} included defaults from {s} ({d} overridden by env)\n", .{ st.loaded, sib_slice, st.overridden });
                        continue;
                    }
                } else |_| {}
            }
        }
        // 2. `$HOME/.mlx-serve/<target>` or `./<target>`
        if (tryLoadNamed(target, inc_buf)) continue;
        // 3. Embedded preset fallback
        if (embeddedByName(target)) |emb| {
            const st = applyContent(emb, null);
            log.info("[qwen4_hint8] loaded {d} included defaults from embedded {s} ({d} overridden by env)\n", .{ st.loaded, target, st.overridden });
        } else {
            log.warn("[qwen4_hint8] @include target not found: {s}\n", .{target});
        }
    }
}

/// Loads `path_z` (`overwrite = 0`) and, if it contains any `# @include <name>` directive,
/// resolves each included base file one level deep (`overwrite = 0`, so overlay keys win).
fn loadFromPathWithIncludes(path_z: [*:0]const u8, path_slice: []const u8, content_buf: []u8, inc_buf: []u8) ?ApplyStats {
    const data = readFileBytes(path_z, content_buf) orelse return null;
    const st = applyContent(data, null);
    log.info("[qwen4_hint8] loaded {d} defaults from {s} ({d} overridden by env)\n", .{ st.loaded, path_slice, st.overridden });
    applyIncludesFromContent(data, path_slice, inc_buf);
    return st;
}

const hint4l_default_files = [_][]const u8{ "qwen4_hint4l.env", "qwen4_hint8.env" };
const hint8_default_files = [_][]const u8{"qwen4_hint8.env"};

/// Ordered candidate env filenames for the pack type (`hint4l` falls back to `hint8`).
pub fn selectDefaultFilenames(is_hint4l: bool) []const []const u8 {
    return if (is_hint4l) &hint4l_default_files else &hint8_default_files;
}

fn tryLoadNamed(filename: []const u8, content_buf: []u8) bool {
    if (std.c.getenv("HOME")) |home_raw| {
        const home = trimWs(std.mem.span(home_raw));
        if (home.len > 0) {
            var home_buf: [4096]u8 = undefined;
            if (std.fmt.bufPrint(home_buf[0 .. home_buf.len - 1], "{s}/.mlx-serve/{s}", .{ home, filename })) |home_slice| {
                home_buf[home_slice.len] = 0;
                const home_z: [:0]const u8 = home_buf[0..home_slice.len :0];
                if (loadFromPath(home_z.ptr, content_buf)) |st| {
                    log.info("[qwen4_hint8] loaded {d} defaults from {s} ({d} overridden by env)\n", .{ st.loaded, home_slice, st.overridden });
                    return true;
                }
            } else |_| {}
        }
    }

    var rel_buf: [256]u8 = undefined;
    const rel_slice = std.fmt.bufPrint(rel_buf[0 .. rel_buf.len - 1], "{s}", .{filename}) catch return false;
    rel_buf[rel_slice.len] = 0;
    const rel_z: [:0]const u8 = rel_buf[0..rel_slice.len :0];
    if (loadFromPath(rel_z.ptr, content_buf)) |st| {
        log.info("[qwen4_hint8] loaded {d} defaults from {s} ({d} overridden by env)\n", .{ st.loaded, filename, st.overridden });
        return true;
    }
    return false;
}

/// Loads `qwen4_hint8.env` once per process (`overwrite = 0`), respecting explicit env overrides.
pub fn loadDefaults() void {
    loadDefaultsForPack(false);
}

/// Loads pack-specific env defaults (`qwen4_hint4l.env` with `qwen4_hint8.env` fallback for
/// HINT4 expert packs; `qwen4_hint8.env` for uniform HINT8 packs), respecting explicit overrides.
/// Supports `# @include <base.env>` overlays in `MLX_SERVE_QWEN4_ENV_FILE` and the opt-in
/// `MLX_SERVE_QWEN4_PROFILE=hint4l_fast` (`fast`) profile layered over `qwen4_hint4l.env`.
pub fn loadDefaultsForPack(is_hint4l: bool) void {
    if (g_loaded.swap(true, .acq_rel)) return;
    defer if (@hasDecl(kit, "resetZeroMlxCache")) kit.resetZeroMlxCache();

    const content_buf = std.heap.c_allocator.alloc(u8, 262144) catch return;
    defer std.heap.c_allocator.free(content_buf);
    const inc_buf = std.heap.c_allocator.alloc(u8, 262144) catch return;
    defer std.heap.c_allocator.free(inc_buf);

    if (std.c.getenv("MLX_SERVE_QWEN4_ENV_FILE")) |raw| {
        const p = trimWs(std.mem.span(raw));
        if (p.len == 0 or std.mem.eql(u8, p, "0") or std.mem.eql(u8, p, "none")) return;
        var p_buf: [4096]u8 = undefined;
        if (p.len < p_buf.len) {
            @memcpy(p_buf[0..p.len], p);
            p_buf[p.len] = 0;
            const p_z: [*:0]const u8 = @ptrCast(p_buf[0..p.len :0]);
            if (loadFromPathWithIncludes(p_z, p, content_buf, inc_buf) == null) {
                log.warn("[qwen4_hint8] MLX_SERVE_QWEN4_ENV_FILE not readable: {s}\n", .{p});
            }
        }
        return;
    }

    if (is_hint4l and profileIsHint4lFast(if (std.c.getenv("MLX_SERVE_QWEN4_PROFILE")) |raw| std.mem.span(raw) else null)) {
        if (!tryLoadNamed("qwen4_hint4l_fast.env", content_buf)) {
            const st_fast = applyContent(embedded_hint4l_fast_env, null);
            log.info("[qwen4_hint8] loaded {d} defaults from embedded qwen4_hint4l_fast.env ({d} overridden by env)\n", .{ st_fast.loaded, st_fast.overridden });
        }
        // Fall through to load base `qwen4_hint4l.env` defaults with `overwrite = 0` so overlay keys stay active.
    }

    for (selectDefaultFilenames(is_hint4l)) |fname| {
        if (tryLoadNamed(fname, content_buf)) return;
    }

    const embedded = if (is_hint4l) embedded_hint4l_env else embedded_hint8_env;
    const emb_name = if (is_hint4l) "qwen4_hint4l.env" else "qwen4_hint8.env";
    const st = applyContent(embedded, null);
    log.info("[qwen4_hint8] loaded {d} defaults from embedded {s} ({d} overridden by env)\n", .{ st.loaded, emb_name, st.overridden });
}

test "qwen4_hint8: env_file parses KEY=VAL, strips quotes/comments, skips MLX_SERVE_FLAGS, and respects no-overwrite" {
    const tmp_path: [*:0]const u8 = "/tmp/qwen4_hint8_env_test.env";
    defer _ = remove(tmp_path);

    const payload =
        \\# header comment
        \\
        \\MLX_SERVE_FLAGS="--ctx-size 32768 --no-pld"
        \\export __Q4H8_ENVTEST_A="hello world"
        \\__Q4H8_ENVTEST_B='42' # trailing comment
        \\__Q4H8_ENVTEST_C=1 # inline
        \\__Q4H8_ENVTEST_OVR=from_file
        \\
    ;
    const wf = std.c.fopen(tmp_path, "wb") orelse return error.TestUnexpectedResult;
    _ = std.c.fwrite(payload.ptr, 1, payload.len, wf);
    _ = std.c.fclose(wf);

    try std.testing.expectEqual(@as(c_int, 0), setenv("__Q4H8_ENVTEST_OVR", "from_env", 1));
    const rf = std.c.fopen(tmp_path, "rb") orelse return error.TestUnexpectedResult;
    var buf: [4096]u8 = undefined;
    const n = std.c.fread(&buf, 1, buf.len, rf);
    _ = std.c.fclose(rf);

    const st = applyContent(buf[0..n], null);
    try std.testing.expectEqual(@as(usize, 3), st.loaded);
    try std.testing.expectEqual(@as(usize, 1), st.overridden);
    try std.testing.expect(std.c.getenv("MLX_SERVE_FLAGS") == null or !std.mem.eql(u8, std.mem.span(std.c.getenv("MLX_SERVE_FLAGS").?), "--ctx-size 32768 --no-pld"));
    try std.testing.expectEqualStrings("hello world", std.mem.span(std.c.getenv("__Q4H8_ENVTEST_A").?));
    try std.testing.expectEqualStrings("42", std.mem.span(std.c.getenv("__Q4H8_ENVTEST_B").?));
    try std.testing.expectEqualStrings("1", std.mem.span(std.c.getenv("__Q4H8_ENVTEST_C").?));
    try std.testing.expectEqualStrings("from_env", std.mem.span(std.c.getenv("__Q4H8_ENVTEST_OVR").?));
}

test "qwen4_hint8: env_file selects hint4l.env with hint8.env fallback for HINT4L packs" {
    const h8 = selectDefaultFilenames(false);
    try std.testing.expectEqual(@as(usize, 1), h8.len);
    try std.testing.expectEqualStrings("qwen4_hint8.env", h8[0]);

    const h4 = selectDefaultFilenames(true);
    try std.testing.expectEqual(@as(usize, 2), h4.len);
    try std.testing.expectEqualStrings("qwen4_hint4l.env", h4[0]);
    try std.testing.expectEqualStrings("qwen4_hint8.env", h4[1]);
}

test "qwen4_hint8: embedded default env files carry combined Wave 5 speed, decode, and accuracy settings" {
    const required = [_][]const u8{
        "TNX_GDN_PAR_ST_DT=f32",
        "MLX_SERVE_QWEN4_WIDE_RESERVE=4",
        "TNX_QUANT_FAST=1",
        "TNX_MOE_RQ_FAST=2",
        "TNX_MOE_S2_KG2_OVERLAP=1",
    };
    for (required) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, embedded_hint4l_env, needle) != null);
        try std.testing.expect(std.mem.indexOf(u8, embedded_hint8_env, needle) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, embedded_hint4l_fast_env, "# @include qwen4_hint4l.env") != null);
    try std.testing.expect(std.mem.indexOf(u8, embedded_hint4l_fast_env, "MLX_SERVE_QWEN4_FAST_TOPK=7") != null);
}

test "qwen4_hint8: env_file parses @include overlays, profileIsHint4lFast, and preserves precedence" {
    // Pure directive parser cases
    try std.testing.expectEqualStrings("qwen4_hint4l.env", parseIncludeLine("# @include qwen4_hint4l.env").?);
    try std.testing.expectEqualStrings("qwen4_hint4l.env", parseIncludeLine("  #\t@include\tqwen4_hint4l.env  \r").?);
    try std.testing.expect(parseIncludeLine("# regular comment") == null);
    try std.testing.expect(parseIncludeLine("# @include") == null);
    try std.testing.expect(parseIncludeLine("# @include   ") == null);
    try std.testing.expect(parseIncludeLine("# @include ../secret.env") == null);
    try std.testing.expect(parseIncludeLine("# @include sub/file.env") == null);
    try std.testing.expect(parseIncludeLine("KEY=VAL") == null);

    // Profile matcher cases
    try std.testing.expect(!profileIsHint4lFast(null));
    try std.testing.expect(!profileIsHint4lFast(""));
    try std.testing.expect(!profileIsHint4lFast("hint4l"));
    try std.testing.expect(!profileIsHint4lFast("hint8"));
    try std.testing.expect(profileIsHint4lFast("hint4l_fast"));
    try std.testing.expect(profileIsHint4lFast("HINT4L-FAST"));
    try std.testing.expect(profileIsHint4lFast("fast"));

    // End-to-end overlay + @include precedence: process env > overlay > included base (plus bounded depth on self-include)
    const base_path: [*:0]const u8 = "/tmp/q4h8_inc_base.env";
    const ovr_path: [*:0]const u8 = "/tmp/q4h8_inc_overlay.env";
    defer _ = remove(base_path);
    defer _ = remove(ovr_path);
    _ = unsetenv("__Q4H8_INC_PROC");
    _ = unsetenv("__Q4H8_INC_OVR");
    _ = unsetenv("__Q4H8_INC_BASE");
    defer _ = unsetenv("__Q4H8_INC_PROC");
    defer _ = unsetenv("__Q4H8_INC_OVR");
    defer _ = unsetenv("__Q4H8_INC_BASE");

    const base_payload =
        \\# @include q4h8_inc_overlay.env
        \\__Q4H8_INC_PROC=from_base
        \\__Q4H8_INC_OVR=from_base
        \\__Q4H8_INC_BASE=from_base
        \\
    ;
    const ovr_payload =
        \\# @include q4h8_inc_base.env
        \\__Q4H8_INC_PROC=from_overlay
        \\__Q4H8_INC_OVR=from_overlay
        \\
    ;
    {
        const bf = std.c.fopen(base_path, "wb") orelse return error.TestUnexpectedResult;
        _ = std.c.fwrite(base_payload.ptr, 1, base_payload.len, bf);
        _ = std.c.fclose(bf);
        const of = std.c.fopen(ovr_path, "wb") orelse return error.TestUnexpectedResult;
        _ = std.c.fwrite(ovr_payload.ptr, 1, ovr_payload.len, of);
        _ = std.c.fclose(of);
    }

    try std.testing.expectEqual(@as(c_int, 0), setenv("__Q4H8_INC_PROC", "from_proc", 1));
    var c_buf: [4096]u8 = undefined;
    var i_buf: [4096]u8 = undefined;
    const st = loadFromPathWithIncludes(ovr_path, std.mem.span(ovr_path), &c_buf, &i_buf) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 1), st.loaded);
    try std.testing.expectEqual(@as(usize, 1), st.overridden);
    try std.testing.expectEqualStrings("from_proc", std.mem.span(std.c.getenv("__Q4H8_INC_PROC").?));
    try std.testing.expectEqualStrings("from_overlay", std.mem.span(std.c.getenv("__Q4H8_INC_OVR").?));
    try std.testing.expectEqualStrings("from_base", std.mem.span(std.c.getenv("__Q4H8_INC_BASE").?));
}
