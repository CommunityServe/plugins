//! Loads canonical default flags from `qwen4_hint8.env` at plugin startup (`overwrite = 0`).

const std = @import("std");
const kit = @import("mlx_serve");
const log = kit.log;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn remove(path: [*:0]const u8) c_int;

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

fn loadFromPath(path_z: [*:0]const u8, buf: []u8) ?ApplyStats {
    const f = std.c.fopen(path_z, "rb") orelse return null;
    defer _ = std.c.fclose(f);
    const n = std.c.fread(buf.ptr, 1, buf.len, f);
    if (n == buf.len) {
        log.warn("[qwen4_hint8] env file reached {d}-byte buffer cap; trailing defaults may be truncated\n", .{buf.len});
    }
    return applyContent(buf[0..n], null);
}

/// Loads `qwen4_hint8.env` once per process (`overwrite = 0`), respecting explicit env overrides.
pub fn loadDefaults() void {
    if (g_loaded.swap(true, .acq_rel)) return;

    const content_buf = std.heap.c_allocator.alloc(u8, 262144) catch return;
    defer std.heap.c_allocator.free(content_buf);
    if (std.c.getenv("MLX_SERVE_QWEN4_ENV_FILE")) |raw| {
        const p = trimWs(std.mem.span(raw));
        if (p.len == 0 or std.mem.eql(u8, p, "0") or std.mem.eql(u8, p, "none")) return;
        var p_buf: [4096]u8 = undefined;
        if (p.len < p_buf.len) {
            @memcpy(p_buf[0..p.len], p);
            p_buf[p.len] = 0;
            const p_z: [*:0]const u8 = @ptrCast(p_buf[0..p.len :0]);
            if (loadFromPath(p_z, content_buf)) |st| {
                log.info("[qwen4_hint8] loaded {d} defaults from {s} ({d} overridden by env)\n", .{ st.loaded, p, st.overridden });
            } else {
                log.warn("[qwen4_hint8] MLX_SERVE_QWEN4_ENV_FILE not readable: {s}\n", .{p});
            }
        }
        return;
    }

    if (std.c.getenv("HOME")) |home_raw| {
        const home = trimWs(std.mem.span(home_raw));
        const suffix = "/.mlx-serve/qwen4_hint8.env";
        var home_buf: [4096]u8 = undefined;
        if (home.len > 0 and home.len + suffix.len < home_buf.len) {
            @memcpy(home_buf[0..home.len], home);
            @memcpy(home_buf[home.len .. home.len + suffix.len], suffix);
            home_buf[home.len + suffix.len] = 0;
            const home_z: [*:0]const u8 = @ptrCast(home_buf[0 .. home.len + suffix.len :0]);
            if (loadFromPath(home_z, content_buf)) |st| {
                const disp = home_buf[0 .. home.len + suffix.len];
                log.info("[qwen4_hint8] loaded {d} defaults from {s} ({d} overridden by env)\n", .{ st.loaded, disp, st.overridden });
                return;
            }
        }
    }

    const rel_path = "qwen4_hint8.env";
    if (loadFromPath(rel_path, content_buf)) |st| {
        log.info("[qwen4_hint8] loaded {d} defaults from {s} ({d} overridden by env)\n", .{ st.loaded, rel_path, st.overridden });
    }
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
