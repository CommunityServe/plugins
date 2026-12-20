//! Permanent 0-ULP Differential Oracle Test: Stock `libmlx` vs Quicksilver `QUICKSILVER_MATH_ORDER=mlx`.
//!
//! Runs identical BF16/F32/Q4/Q2/I64/U64 inputs across Qwen4-35B-A3B, DFlash2, and all
//! Round-1 Audit + Lean 4 counterexample boundary shapes through BOTH Stock `libmlx` (`mlx_c`)
//! and Quicksilver Native Metal (`quicksilver.mlx` under `MathOrder.mlx`).
//!
//! Strictness:
//! - Default `QS_ORACLE_STRICT=1`: fails with `error.OracleMismatch` on ANY 1-bit mismatch
//!   (`diff_count > 0` or `max_ulp > 0`) against Stock `libmlx`.
//! - Override `QS_ORACLE_STRICT=0` for diagnostic sweeping without aborting on first mismatch.
//! - Set `QS_ORACLE_VERBOSE=1` to print every individual passing row in dense boundary sweeps.
//!
//! Run on Apple Silicon:
//!   zig build gpu-test -Doptimize=ReleaseFast --fork=<rel-quicksilver> -Dquicksilver=true -Dturbonax=... \
//!     -Dmlx-serve-kit=... -Dmlx-lib=<host/zig-out/bin> \
//!     -Dgpu-filter="gpu-q4h8: MathOrder.mlx 0-ULP oracle"

const std = @import("std");
const raw = @import("mlx_c");
const qs_opts = @import("qs_options");
const qs = @import("quicksilver");

extern "c" fn mlx_array_data_bfloat16(arr: raw.mlx_array) ?[*]const u16;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @intCast(@as(u128, @intCast(ts.sec)) * 1_000_000_000 + @as(u128, @intCast(ts.nsec)));
}

fn isStrictMode() bool {
    const env_ptr = std.c.getenv("QS_ORACLE_STRICT") orelse return true;
    const trimmed = std.mem.trim(u8, std.mem.span(env_ptr), " \t\r\n");
    if (trimmed.len == 0) return true;
    return !(std.mem.eql(u8, trimmed, "0") or std.ascii.eqlIgnoreCase(trimmed, "false"));
}

fn isVerboseMode() bool {
    const env_ptr = std.c.getenv("QS_ORACLE_VERBOSE") orelse return false;
    const trimmed = std.mem.trim(u8, std.mem.span(env_ptr), " \t\r\n");
    return std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
}

fn fillBf16Rand(seed: u64, dst: []u16, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (dst) |*v| {
        const f = (rnd.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(f);
    }
}

fn fillF32Rand(seed: u64, dst: []f32, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (dst) |*v| {
        v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
    }
}

const DiffStats = struct {
    mismatches: usize = 0,
    total: usize = 0,
    max_ulp: u32 = 0,
    first_idx: usize = 0,
    first_st_bits: u64 = 0,
    first_qs_bits: u64 = 0,
    len_mismatch: bool = false,
};

const FailRecord = struct {
    label: []u8,
    dtype: []const u8,
    mismatches: usize,
    total: usize,
    max_ulp: u32,
    first_idx: usize,
    first_st_bits: u64,
    first_qs_bits: u64,
    len_mismatch: bool,
};

const OracleTracker = struct {
    alloc: std.mem.Allocator,
    verbose: bool,
    total_cases: usize = 0,
    fail_count: usize = 0,
    failures: std.ArrayListUnmanaged(FailRecord) = .empty,

    fn init(alloc: std.mem.Allocator) OracleTracker {
        return .{
            .alloc = alloc,
            .verbose = isVerboseMode(),
        };
    }

    fn deinit(self: *OracleTracker) void {
        for (self.failures.items) |rec| {
            self.alloc.free(rec.label);
        }
        self.failures.deinit(self.alloc);
    }

    fn recordFailure(self: *OracleTracker, label: []const u8, dtype: []const u8, d: DiffStats) !void {
        self.fail_count += 1;
        const owned = try self.alloc.dupe(u8, label);
        errdefer self.alloc.free(owned);
        try self.failures.append(self.alloc, .{
            .label = owned,
            .dtype = dtype,
            .mismatches = d.mismatches,
            .total = d.total,
            .max_ulp = d.max_ulp,
            .first_idx = d.first_idx,
            .first_st_bits = d.first_st_bits,
            .first_qs_bits = d.first_qs_bits,
            .len_mismatch = d.len_mismatch,
        });
    }

    fn reportBf16(self: *OracleTracker, label: []const u8, d: DiffStats, st_us: f64, qs_us: f64, always_print: bool) !void {
        self.total_cases += 1;
        const failed = (d.mismatches > 0) or d.len_mismatch;
        if (failed) try self.recordFailure(label, "bf16", d);
        if (failed or always_print or self.verbose) {
            const status = if (!failed) "0-ULP" else "DIFF ";
            if (st_us > 0.0 or qs_us > 0.0) {
                std.debug.print(
                    "  [{s}] {s: <44} | diff={d: >8}/{d: <8} max_ulp={d: >4} | st={d: >7.1}us qs={d: >7.1}us ({d: >5.2}x)",
                    .{ status, label, d.mismatches, d.total, d.max_ulp, st_us, qs_us, if (st_us > 0) qs_us / st_us else 0.0 },
                );
            } else {
                std.debug.print(
                    "  [{s}] {s: <44} | diff={d: >8}/{d: <8} max_ulp={d: >4} | bf16",
                    .{ status, label, d.mismatches, d.total, d.max_ulp },
                );
            }
            if (d.len_mismatch) {
                std.debug.print(" | LEN_MISMATCH st={d} qs={d}", .{ d.first_st_bits, d.first_qs_bits });
            } else if (d.mismatches > 0) {
                const st16: u16 = @truncate(d.first_st_bits);
                const qs16: u16 = @truncate(d.first_qs_bits);
                std.debug.print(" | @{d}: st=0x{x:0>4}({d:.5}) qs=0x{x:0>4}({d:.5})", .{
                    d.first_idx, st16, qs.bf16ToF32(st16), qs16, qs.bf16ToF32(qs16),
                });
            }
            std.debug.print("\n", .{});
        }
    }

    fn reportF32(self: *OracleTracker, label: []const u8, d: DiffStats, always_print: bool) !void {
        self.total_cases += 1;
        const failed = (d.mismatches > 0) or d.len_mismatch;
        if (failed) try self.recordFailure(label, "f32", d);
        if (failed or always_print or self.verbose) {
            const status = if (!failed) "0-ULP" else "DIFF ";
            std.debug.print(
                "  [{s}] {s: <44} | diff={d: >8}/{d: <8} max_ulp={d: >4} | f32",
                .{ status, label, d.mismatches, d.total, d.max_ulp },
            );
            if (d.len_mismatch) {
                std.debug.print(" | LEN_MISMATCH st={d} qs={d}", .{ d.first_st_bits, d.first_qs_bits });
            } else if (d.mismatches > 0) {
                const st32: u32 = @truncate(d.first_st_bits);
                const qs32: u32 = @truncate(d.first_qs_bits);
                const sf: f32 = @bitCast(st32);
                const qf: f32 = @bitCast(qs32);
                std.debug.print(" | @{d}: st=0x{x:0>8}({d:.6}) qs=0x{x:0>8}({d:.6})", .{
                    d.first_idx, st32, sf, qs32, qf,
                });
            }
            std.debug.print("\n", .{});
        }
    }

    fn reportBool(self: *OracleTracker, label: []const u8, d: DiffStats, always_print: bool) !void {
        self.total_cases += 1;
        const failed = (d.mismatches > 0) or d.len_mismatch;
        if (failed) try self.recordFailure(label, "bool", d);
        if (failed or always_print or self.verbose) {
            const status = if (!failed) "0-ULP" else "DIFF ";
            std.debug.print(
                "  [{s}] {s: <44} | diff={d: >8}/{d: <8} | bool",
                .{ status, label, d.mismatches, d.total },
            );
            if (d.len_mismatch) {
                std.debug.print(" | LEN_MISMATCH st={d} qs={d}", .{ d.first_st_bits, d.first_qs_bits });
            } else if (d.mismatches > 0) {
                std.debug.print(" | @{d}: st={d} qs={d}", .{
                    d.first_idx, d.first_st_bits, d.first_qs_bits,
                });
            }
            std.debug.print("\n", .{});
        }
    }

    fn reportShape(self: *OracleTracker, label: []const u8, st_sh: []const c_int, qs_sh: []const c_int, always_print: bool) !void {
        self.total_cases += 1;
        var d: DiffStats = .{ .total = @max(st_sh.len, qs_sh.len) };
        if (st_sh.len != qs_sh.len) {
            d.len_mismatch = true;
            d.mismatches = 1;
            d.first_st_bits = st_sh.len;
            d.first_qs_bits = qs_sh.len;
        } else {
            for (0..st_sh.len) |i| {
                if (st_sh[i] != qs_sh[i]) {
                    if (d.mismatches == 0) {
                        d.first_idx = i;
                        d.first_st_bits = @bitCast(@as(i64, st_sh[i]));
                        d.first_qs_bits = @bitCast(@as(i64, qs_sh[i]));
                    }
                    d.mismatches += 1;
                }
            }
        }
        const failed = (d.mismatches > 0) or d.len_mismatch;
        if (failed) try self.recordFailure(label, "shape", d);
        if (failed or always_print or self.verbose) {
            const status = if (!failed) "0-ULP" else "DIFF ";
            std.debug.print("  [{s}] {s: <44} | ndim={d} shape_diff={d}\n", .{
                status, label, st_sh.len, d.mismatches,
            });
        }
    }

    fn reportCustom(self: *OracleTracker, label: []const u8, dtype: []const u8, d: DiffStats) !void {
        self.total_cases += 1;
        if (d.mismatches > 0 or d.len_mismatch) {
            try self.recordFailure(label, dtype, d);
        }
    }

    fn printGroupSummary(self: *const OracleTracker, group_name: []const u8, start_total: usize, start_fails: usize) void {
        const g_total = self.total_cases - start_total;
        const g_fails = self.fail_count - start_fails;
        const g_pass = g_total - g_fails;
        const tag = if (g_fails == 0) "GROUP 0-ULP" else "GROUP DIFF ";
        std.debug.print("  [{s}] {s: <44} | {d}/{d} exact 0-ULP ({d} fail)\n", .{
            tag, group_name, g_pass, g_total, g_fails,
        });
    }

    fn printSummary(self: *const OracleTracker, strict: bool) void {
        const pass_cases = self.total_cases - self.fail_count;
        std.debug.print("\n================================================================================\n", .{});
        std.debug.print("0-ULP DIFFERENTIAL ORACLE SUMMARY (Stock libmlx vs Quicksilver MathOrder.mlx)\n", .{});
        std.debug.print("  Total cases : {d}\n", .{self.total_cases});
        std.debug.print("  Exact 0-ULP : {d}\n", .{pass_cases});
        std.debug.print("  Failing     : {d}\n", .{self.fail_count});
        std.debug.print("  Strict mode : {s}\n", .{if (strict) "ON (QS_ORACLE_STRICT=1)" else "OFF (QS_ORACLE_STRICT=0)"});
        if (self.failures.items.len > 0) {
            std.debug.print("--------------------------------------------------------------------------------\n", .{});
            std.debug.print("FAILING CASES:\n", .{});
            for (self.failures.items, 0..) |f, idx| {
                if (f.len_mismatch) {
                    std.debug.print("  #{d: >3} [{s: <5}] {s: <44} | LEN_MISMATCH st={d} qs={d}\n", .{
                        idx + 1, f.dtype, f.label, f.first_st_bits, f.first_qs_bits,
                    });
                } else if (std.mem.eql(u8, f.dtype, "bf16")) {
                    const st16: u16 = @truncate(f.first_st_bits);
                    const qs16: u16 = @truncate(f.first_qs_bits);
                    std.debug.print("  #{d: >3} [bf16 ] {s: <44} | diff={d}/{d} max_ulp={d} @{d}: st=0x{x:0>4} qs=0x{x:0>4}\n", .{
                        idx + 1, f.label, f.mismatches, f.total, f.max_ulp, f.first_idx, st16, qs16,
                    });
                } else if (std.mem.eql(u8, f.dtype, "f32")) {
                    const st32: u32 = @truncate(f.first_st_bits);
                    const qs32: u32 = @truncate(f.first_qs_bits);
                    std.debug.print("  #{d: >3} [f32  ] {s: <44} | diff={d}/{d} max_ulp={d} @{d}: st=0x{x:0>8} qs=0x{x:0>8}\n", .{
                        idx + 1, f.label, f.mismatches, f.total, f.max_ulp, f.first_idx, st32, qs32,
                    });
                } else {
                    std.debug.print("  #{d: >3} [{s: <5}] {s: <44} | diff={d}/{d} @{d}: st=0x{x} qs=0x{x}\n", .{
                        idx + 1, f.dtype, f.label, f.mismatches, f.total, f.first_idx, f.first_st_bits, f.first_qs_bits,
                    });
                }
            }
        }
        std.debug.print("================================================================================\n", .{});
    }
};

fn bf16UlpDist(a: u16, b: u16) u32 {
    const oa: i32 = if ((a & 0x8000) != 0) -@as(i32, a & 0x7FFF) else @as(i32, a & 0x7FFF);
    const ob: i32 = if ((b & 0x8000) != 0) -@as(i32, b & 0x7FFF) else @as(i32, b & 0x7FFF);
    return @intCast(@abs(oa - ob));
}

fn f32UlpDist(a: u32, b: u32) u32 {
    const oa: i64 = if ((a & 0x8000_0000) != 0) -@as(i64, a & 0x7FFF_FFFF) else @as(i64, a & 0x7FFF_FFFF);
    const ob: i64 = if ((b & 0x8000_0000) != 0) -@as(i64, b & 0x7FFF_FFFF) else @as(i64, b & 0x7FFF_FFFF);
    return @intCast(@min(@abs(oa - ob), std.math.maxInt(u32)));
}

fn compareBf16Bits(st: []const u16, qv: []const u16) DiffStats {
    if (st.len != qv.len) {
        return .{
            .mismatches = @max(st.len, qv.len) - @min(st.len, qv.len),
            .total = @max(st.len, qv.len),
            .first_st_bits = st.len,
            .first_qs_bits = qv.len,
            .len_mismatch = true,
        };
    }
    var d: DiffStats = .{ .total = st.len };
    for (0..st.len) |i| {
        if (st[i] != qv[i]) {
            if (d.mismatches == 0) {
                d.first_idx = i;
                d.first_st_bits = st[i];
                d.first_qs_bits = qv[i];
            }
            d.mismatches += 1;
            const ulp = bf16UlpDist(st[i], qv[i]);
            if (ulp > d.max_ulp) d.max_ulp = ulp;
        }
    }
    return d;
}

fn compareF32Bits(st: []const f32, qv: []const f32) DiffStats {
    if (st.len != qv.len) {
        return .{
            .mismatches = @max(st.len, qv.len) - @min(st.len, qv.len),
            .total = @max(st.len, qv.len),
            .first_st_bits = st.len,
            .first_qs_bits = qv.len,
            .len_mismatch = true,
        };
    }
    var d: DiffStats = .{ .total = st.len };
    for (0..st.len) |i| {
        const sb: u32 = @bitCast(st[i]);
        const qb: u32 = @bitCast(qv[i]);
        if (sb != qb) {
            if (d.mismatches == 0) {
                d.first_idx = i;
                d.first_st_bits = sb;
                d.first_qs_bits = qb;
            }
            d.mismatches += 1;
            const ulp = f32UlpDist(sb, qb);
            if (ulp > d.max_ulp) d.max_ulp = ulp;
        }
    }
    return d;
}

fn compareBoolBits(st: []const bool, qv: []const bool) DiffStats {
    if (st.len != qv.len) {
        return .{
            .mismatches = @max(st.len, qv.len) - @min(st.len, qv.len),
            .total = @max(st.len, qv.len),
            .first_st_bits = st.len,
            .first_qs_bits = qv.len,
            .len_mismatch = true,
        };
    }
    var d: DiffStats = .{ .total = st.len };
    for (0..st.len) |i| {
        if (st[i] != qv[i]) {
            if (d.mismatches == 0) {
                d.first_idx = i;
                d.first_st_bits = @intFromBool(st[i]);
                d.first_qs_bits = @intFromBool(qv[i]);
            }
            d.mismatches += 1;
            d.max_ulp = 1;
        }
    }
    return d;
}

fn readRawBf16(alloc: std.mem.Allocator, a: raw.mlx_array, s: raw.mlx_stream) ![]u16 {
    var c_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(c_a);
    if (raw.mlx_contiguous(&c_a, a, false, s) != 0) return error.RawContiguousFailed;
    if (raw.mlx_array_eval(c_a) != 0) return error.RawEvalFailed;
    const n = raw.mlx_array_size(c_a);
    const out = try alloc.alloc(u16, n);
    if (n == 0) return out;
    const ptr: [*]const u16 = mlx_array_data_bfloat16(c_a) orelse {
        alloc.free(out);
        return error.RawDataNull;
    };
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readQsBf16(alloc: std.mem.Allocator, a: qs.mlx.mlx_array, s: qs.mlx.mlx_stream) ![]u16 {
    var c_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(c_a);
    if (qs.mlx.mlx_contiguous(&c_a, a, false, s) != 0) return error.QsContiguousFailed;
    if (qs.mlx.mlx_array_eval(c_a) != 0) return error.QsEvalFailed;
    const n = qs.mlx.mlx_array_size(c_a);
    const out = try alloc.alloc(u16, n);
    if (n == 0) return out;
    const ptr: [*]const u16 = @ptrCast(@alignCast(qs.mlx.mlx_array_data_bfloat16(c_a) orelse {
        alloc.free(out);
        return error.QsDataNull;
    }));
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readRawF32(alloc: std.mem.Allocator, a: raw.mlx_array, s: raw.mlx_stream) ![]f32 {
    var c_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(c_a);
    if (raw.mlx_contiguous(&c_a, a, false, s) != 0) return error.RawContiguousFailed;
    if (raw.mlx_array_eval(c_a) != 0) return error.RawEvalFailed;
    const n = raw.mlx_array_size(c_a);
    const out = try alloc.alloc(f32, n);
    if (n == 0) return out;
    const ptr: [*]const f32 = @as(?[*]const f32, raw.mlx_array_data_float32(c_a)) orelse {
        alloc.free(out);
        return error.RawDataNull;
    };
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readQsF32(alloc: std.mem.Allocator, a: qs.mlx.mlx_array, s: qs.mlx.mlx_stream) ![]f32 {
    var c_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(c_a);
    if (qs.mlx.mlx_contiguous(&c_a, a, false, s) != 0) return error.QsContiguousFailed;
    if (qs.mlx.mlx_array_eval(c_a) != 0) return error.QsEvalFailed;
    const n = qs.mlx.mlx_array_size(c_a);
    const out = try alloc.alloc(f32, n);
    if (n == 0) return out;
    const ptr: [*]const f32 = qs.mlx.mlx_array_data_float32(c_a) orelse {
        alloc.free(out);
        return error.QsDataNull;
    };
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readRawBool(alloc: std.mem.Allocator, a: raw.mlx_array, s: raw.mlx_stream) ![]bool {
    var c_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(c_a);
    if (raw.mlx_contiguous(&c_a, a, false, s) != 0) return error.RawContiguousFailed;
    if (raw.mlx_array_eval(c_a) != 0) return error.RawEvalFailed;
    const n = raw.mlx_array_size(c_a);
    const out = try alloc.alloc(bool, n);
    if (n == 0) return out;
    const ptr: [*]const bool = @as(?[*]const bool, raw.mlx_array_data_bool(c_a)) orelse {
        alloc.free(out);
        return error.RawDataNull;
    };
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readQsBool(alloc: std.mem.Allocator, a: qs.mlx.mlx_array, s: qs.mlx.mlx_stream) ![]bool {
    var c_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(c_a);
    if (qs.mlx.mlx_contiguous(&c_a, a, false, s) != 0) return error.QsContiguousFailed;
    if (qs.mlx.mlx_array_eval(c_a) != 0) return error.QsEvalFailed;
    const n = qs.mlx.mlx_array_size(c_a);
    const out = try alloc.alloc(bool, n);
    if (n == 0) return out;
    const ptr: [*]const bool = qs.mlx.mlx_array_data_bool(c_a) orelse {
        alloc.free(out);
        return error.QsDataNull;
    };
    @memcpy(out, ptr[0..n]);
    return out;
}

// ── Section 1: BF16 2D Matmul, GEMV, dot_product, GemvWide / ThinNAX / SplitK ─

fn benchMatmul(
    alloc: std.mem.Allocator,
    label: []const u8,
    M: c_int,
    N: c_int,
    K: c_int,
    transpose_b: bool,
    reps: usize,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const x_len: usize = @intCast(@as(i64, M) * K);
    const w_len: usize = @intCast(@as(i64, N) * K);
    const x_host = try alloc.alloc(u16, x_len);
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(u16, w_len);
    defer alloc.free(w_host);
    fillBf16Rand(0x1100 + @as(u64, @intCast(M)) * 31 + @as(u64, @intCast(N)), x_host, 0.5);
    fillBf16Rand(0x2200 + @as(u64, @intCast(M)) * 17 + @as(u64, @intCast(K)), w_host, 0.2);

    const x_sh = [_]c_int{ M, K };
    const w_sh = if (transpose_b) [_]c_int{ N, K } else [_]c_int{ K, N };

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    const wr0 = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr0);
    var wr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(wr);
    if (transpose_b) {
        if (raw.mlx_transpose(&wr, wr0, sr) != 0) return error.RawTransposeFailed;
    } else {
        if (raw.mlx_array_set(&wr, wr0) != 0) return error.RawSetFailed;
    }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_matmul(&yr, xr, wr, sr) != 0) return error.RawMatmulFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    var st_us: f64 = 0.0;
    if (reps > 0) {
        const tr0 = nowNs();
        for (0..reps) |_| {
            var tmp = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(tmp);
            if (raw.mlx_matmul(&tmp, xr, wr, sr) != 0) return error.RawMatmulFailed;
            if (raw.mlx_array_eval(tmp) != 0) return error.RawEvalFailed;
        }
        st_us = @as(f64, @floatFromInt(nowNs() - tr0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(xq);
    const wq0 = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(wq0);
    var wq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(wq);
    if (transpose_b) {
        if (qs.mlx.mlx_transpose(&wq, wq0, sq) != 0) return error.QsTransposeFailed;
    } else {
        if (qs.mlx.mlx_array_set(&wq, wq0) != 0) return error.QsSetFailed;
    }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_matmul(&yq, xq, wq, sq) != 0) return error.QsMatmulFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);

    var qs_us: f64 = 0.0;
    if (reps > 0) {
        const tq0 = nowNs();
        for (0..reps) |_| {
            var tmp = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(tmp);
            if (qs.mlx.mlx_matmul(&tmp, xq, wq, sq) != 0) return error.QsMatmulFailed;
            if (qs.mlx.mlx_synchronize(sq) != 0) return error.QsSyncFailed;
        }
        qs_us = @as(f64, @floatFromInt(nowNs() - tq0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), st_us, qs_us, always_print);
}

/// Tests `M = 1` BF16 matmul for BOTH NN (`allow_col_major=false`) and NT (`allow_col_major=true`)
/// constructed explicitly via `mlx_transpose + mlx_contiguous(allow_col_major)`.
fn benchM1TransposeContigSweep(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;
    const ns = [_]c_int{ 1, 4, 24, 32, 64, 128, 256, 512, 2048, 4096 };
    const ks = [_]c_int{ 64, 256, 2048 };
    const allow_modes = [_]bool{ true, false };

    for (ks) |K| {
        const x_host = try alloc.alloc(u16, @intCast(K));
        defer alloc.free(x_host);
        fillBf16Rand(0x1300 + @as(u64, @intCast(K)) * 19, x_host, 0.5);
        const x_sh = [_]c_int{ 1, K };

        const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(xr);
        const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(xq);

        for (ns) |N| {
            const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
            defer alloc.free(w_host);
            fillBf16Rand(0x1400 + @as(u64, @intCast(N)) * 29 + @as(u64, @intCast(K)), w_host, 0.25);
            const w_sh = [_]c_int{ N, K };

            const wr0 = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(wr0);
            var wrt = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(wrt);
            if (raw.mlx_transpose(&wrt, wr0, sr) != 0) return error.RawTransposeFailed;

            const wq0 = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(wq0);
            var wqt = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(wqt);
            if (qs.mlx.mlx_transpose(&wqt, wq0, sq) != 0) return error.QsTransposeFailed;

            for (allow_modes) |allow_cm| {
                var wrc = raw.mlx_array_new();
                defer _ = raw.mlx_array_free(wrc);
                if (raw.mlx_contiguous(&wrc, wrt, allow_cm, sr) != 0) return error.RawContiguousFailed;
                var yr = raw.mlx_array_new();
                defer _ = raw.mlx_array_free(yr);
                if (raw.mlx_matmul(&yr, xr, wrc, sr) != 0) return error.RawMatmulFailed;
                const st_out = try readRawBf16(alloc, yr, sr);
                defer alloc.free(st_out);

                var wqc = qs.mlx.mlx_array_new();
                defer _ = qs.mlx.mlx_array_free(wqc);
                if (qs.mlx.mlx_contiguous(&wqc, wqt, allow_cm, sq) != 0) return error.QsContiguousFailed;
                var yq = qs.mlx.mlx_array_new();
                defer _ = qs.mlx.mlx_array_free(yq);
                if (qs.mlx.mlx_matmul(&yq, xq, wqc, sq) != 0) return error.QsMatmulFailed;
                const qs_out = try readQsBf16(alloc, yq, sq);
                defer alloc.free(qs_out);

                var lbuf: [96]u8 = undefined;
                const tag = if (allow_cm) "NT(cm=1)" else "NN(cm=0)";
                const lbl = try std.fmt.bufPrint(&lbuf, "BF16-M1 {s} N={d} K={d}", .{ tag, N, K });
                try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
            }
        }
    }
    tracker.printGroupSummary("BF16 M=1 GEMV (NN+NT via contig cm)", start_t, start_f);
}

/// Tests `M >= 2` BF16 NT/NN transition boundaries (`gemv_wide` vs `thin_nax` vs `splitk_nax` vs `fused_nax`),
/// reusing W per `(N, K)` so 200+ boundary points finish in < 1s.
fn benchBf16TransitionSweep(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    // 1) dot_product (M=1, N=1, K in {64, 512, 2048}) NN + NT
    for ([_]c_int{ 64, 512, 2048 }) |K| {
        var lbuf1: [96]u8 = undefined;
        try benchMatmul(alloc, try std.fmt.bufPrint(&lbuf1, "BF16-NN dot M=1 N=1 K={d}", .{K}), 1, 1, K, false, 0, sr, sq, tracker, false);
        var lbuf2: [96]u8 = undefined;
        try benchMatmul(alloc, try std.fmt.bufPrint(&lbuf2, "BF16-NT dot M=1 N=1 K={d}", .{K}), 1, 1, K, true, 0, sr, sq, tracker, false);
    }

    // 2) N=1 shared_expert_gate sweep: M in {2, 4, 8, 15, 16, 27, 64, 256, 2048}, N=1, K=2048 (both NN and NT)
    {
        const K: c_int = 2048;
        const max_M: c_int = 2048;
        const x_all = try alloc.alloc(u16, @intCast(@as(i64, max_M) * K));
        defer alloc.free(x_all);
        const w_host = try alloc.alloc(u16, @intCast(K));
        defer alloc.free(w_host);
        fillBf16Rand(0x1501, x_all, 0.5);
        fillBf16Rand(0x1502, w_host, 0.25);

        const w_sh_nn = [_]c_int{ K, 1 };
        const w_sh_nt = [_]c_int{ 1, K };
        const wr_nn = raw.mlx_array_new_data(w_host.ptr, &w_sh_nn, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(wr_nn);
        const wr_nt0 = raw.mlx_array_new_data(w_host.ptr, &w_sh_nt, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(wr_nt0);
        var wr_nt = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(wr_nt);
        if (raw.mlx_transpose(&wr_nt, wr_nt0, sr) != 0) return error.RawTransposeFailed;

        const wq_nn = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh_nn, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(wq_nn);
        const wq_nt0 = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh_nt, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(wq_nt0);
        var wq_nt = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(wq_nt);
        if (qs.mlx.mlx_transpose(&wq_nt, wq_nt0, sq) != 0) return error.QsTransposeFailed;

        for ([_]c_int{ 2, 4, 8, 15, 16, 27, 64, 256, 2048 }) |M| {
            const x_sh = [_]c_int{ M, K };
            const xr = raw.mlx_array_new_data(x_all.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(xr);
            const xq = qs.mlx.mlx_array_new_data(x_all.ptr, &x_sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(xq);

            // NN
            {
                var yr = raw.mlx_array_new();
                defer _ = raw.mlx_array_free(yr);
                if (raw.mlx_matmul(&yr, xr, wr_nn, sr) != 0) return error.RawMatmulFailed;
                const st_out = try readRawBf16(alloc, yr, sr);
                defer alloc.free(st_out);

                var yq = qs.mlx.mlx_array_new();
                defer _ = qs.mlx.mlx_array_free(yq);
                if (qs.mlx.mlx_matmul(&yq, xq, wq_nn, sq) != 0) return error.QsMatmulFailed;
                const qs_out = try readQsBf16(alloc, yq, sq);
                defer alloc.free(qs_out);

                var lbuf: [96]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbuf, "BF16-NN gate M={d} N=1 K=2048", .{M});
                try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
            }
            // NT
            {
                var yr = raw.mlx_array_new();
                defer _ = raw.mlx_array_free(yr);
                if (raw.mlx_matmul(&yr, xr, wr_nt, sr) != 0) return error.RawMatmulFailed;
                const st_out = try readRawBf16(alloc, yr, sr);
                defer alloc.free(st_out);

                var yq = qs.mlx.mlx_array_new();
                defer _ = qs.mlx.mlx_array_free(yq);
                if (qs.mlx.mlx_matmul(&yq, xq, wq_nt, sq) != 0) return error.QsMatmulFailed;
                const qs_out = try readQsBf16(alloc, yq, sq);
                defer alloc.free(qs_out);

                var lbuf: [96]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbuf, "BF16-NT gate M={d} N=1 K=2048", .{M});
                try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
            }
        }
    }
    tracker.printGroupSummary("BF16 dot_product + N=1 gate (NN+NT)", start_t, start_f);

    // 3) NT gemv_wide / thin_nax / splitk_nax / fused_nax sweep:
    //    M in {2, 5, 6, 8, 15, 16, 17, 26, 27, 32, 64} x N in {32, 64, 65, 256, 512, 2048} x K in {64, 256, 2048}
    const nt_start_t = tracker.total_cases;
    const nt_start_f = tracker.fail_count;
    const ms = [_]c_int{ 2, 5, 6, 8, 15, 16, 17, 26, 27, 32, 64 };
    const ns = [_]c_int{ 32, 64, 65, 256, 512, 2048 };
    const ks = [_]c_int{ 64, 256, 2048 };

    for (ks) |K| {
        const x_all = try alloc.alloc(u16, @intCast(@as(i64, 64) * K));
        defer alloc.free(x_all);
        fillBf16Rand(0x1600 + @as(u64, @intCast(K)) * 13, x_all, 0.5);

        for (ns) |N| {
            const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
            defer alloc.free(w_host);
            fillBf16Rand(0x1700 + @as(u64, @intCast(N)) * 23 + @as(u64, @intCast(K)), w_host, 0.2);

            const w_sh = [_]c_int{ N, K };
            const wr0 = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(wr0);
            var wr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(wr);
            if (raw.mlx_transpose(&wr, wr0, sr) != 0) return error.RawTransposeFailed;

            const wq0 = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(wq0);
            var wq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(wq);
            if (qs.mlx.mlx_transpose(&wq, wq0, sq) != 0) return error.QsTransposeFailed;

            for (ms) |M| {
                const x_sh = [_]c_int{ M, K };
                const xr = raw.mlx_array_new_data(x_all.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
                defer _ = raw.mlx_array_free(xr);
                var yr = raw.mlx_array_new();
                defer _ = raw.mlx_array_free(yr);
                if (raw.mlx_matmul(&yr, xr, wr, sr) != 0) return error.RawMatmulFailed;
                const st_out = try readRawBf16(alloc, yr, sr);
                defer alloc.free(st_out);

                const xq = qs.mlx.mlx_array_new_data(x_all.ptr, &x_sh, 2, .bfloat16);
                defer _ = qs.mlx.mlx_array_free(xq);
                var yq = qs.mlx.mlx_array_new();
                defer _ = qs.mlx.mlx_array_free(yq);
                if (qs.mlx.mlx_matmul(&yq, xq, wq, sq) != 0) return error.QsMatmulFailed;
                const qs_out = try readQsBf16(alloc, yq, sq);
                defer alloc.free(qs_out);

                var lbuf: [96]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbuf, "BF16-NT M={d} N={d} K={d}", .{ M, N, K });
                try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
            }
        }
    }
    // Also test NN transitions at non-pow2 N=65 and hidden N=256/512
    for ([_][2]c_int{ .{ 65, 256 }, .{ 256, 2048 }, .{ 512, 2048 } }) |nk| {
        const N = nk[0];
        const K = nk[1];
        const x_all = try alloc.alloc(u16, @intCast(@as(i64, 64) * K));
        defer alloc.free(x_all);
        const w_host = try alloc.alloc(u16, @intCast(@as(i64, K) * N));
        defer alloc.free(w_host);
        fillBf16Rand(0x1800 + @as(u64, @intCast(N)), x_all, 0.5);
        fillBf16Rand(0x1850 + @as(u64, @intCast(K)), w_host, 0.2);

        const w_sh = [_]c_int{ K, N };
        const wr = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(wr);
        const wq = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(wq);

        for (ms) |M| {
            const x_sh = [_]c_int{ M, K };
            const xr = raw.mlx_array_new_data(x_all.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(xr);
            var yr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(yr);
            if (raw.mlx_matmul(&yr, xr, wr, sr) != 0) return error.RawMatmulFailed;
            const st_out = try readRawBf16(alloc, yr, sr);
            defer alloc.free(st_out);

            const xq = qs.mlx.mlx_array_new_data(x_all.ptr, &x_sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(xq);
            var yq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(yq);
            if (qs.mlx.mlx_matmul(&yq, xq, wq, sq) != 0) return error.QsMatmulFailed;
            const qs_out = try readQsBf16(alloc, yq, sq);
            defer alloc.free(qs_out);

            var lbuf: [96]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbuf, "BF16-NN M={d} N={d} K={d}", .{ M, N, K });
            try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
        }
    }
    tracker.printGroupSummary("BF16 NT/NN transition sweep (M=2..64)", nt_start_t, nt_start_f);
}

// ── Section 2: Batched / Broadcasted 3D & 4D BF16 Matmul + Col-Major A ───────

fn benchBatched3dMatmul(
    alloc: std.mem.Allocator,
    label: []const u8,
    BA: c_int,
    BB: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    transpose_a: bool,
    transpose_b: bool,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const a_host = try alloc.alloc(u16, @intCast(@as(i64, BA) * M * K));
    defer alloc.free(a_host);
    const b_host = try alloc.alloc(u16, @intCast(@as(i64, BB) * N * K));
    defer alloc.free(b_host);
    fillBf16Rand(0x2300 + @as(u64, @intCast(BA)) * 31 + @as(u64, @intCast(M)) * 7 + @as(u64, @intCast(N)), a_host, 0.5);
    fillBf16Rand(0x2400 + @as(u64, @intCast(BB)) * 17 + @as(u64, @intCast(K)) * 11, b_host, 0.25);

    const a_sh = if (transpose_a) [_]c_int{ BA, K, M } else [_]c_int{ BA, M, K };
    const b_sh = if (transpose_b) [_]c_int{ BB, N, K } else [_]c_int{ BB, K, N };
    const perm3 = [_]c_int{ 0, 2, 1 };

    const ar0 = raw.mlx_array_new_data(a_host.ptr, &a_sh, 3, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(ar0);
    var ar = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(ar);
    if (transpose_a) {
        if (raw.mlx_transpose_axes(&ar, ar0, &perm3, 3, sr) != 0) return error.RawTransposeFailed;
    } else {
        if (raw.mlx_array_set(&ar, ar0) != 0) return error.RawSetFailed;
    }
    const br0 = raw.mlx_array_new_data(b_host.ptr, &b_sh, 3, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(br0);
    var br = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(br);
    if (transpose_b) {
        if (raw.mlx_transpose_axes(&br, br0, &perm3, 3, sr) != 0) return error.RawTransposeFailed;
    } else {
        if (raw.mlx_array_set(&br, br0) != 0) return error.RawSetFailed;
    }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_matmul(&yr, ar, br, sr) != 0) return error.RawMatmulFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const aq0 = qs.mlx.mlx_array_new_data(a_host.ptr, &a_sh, 3, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(aq0);
    var aq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(aq);
    if (transpose_a) {
        if (qs.mlx.mlx_transpose_axes(&aq, aq0, &perm3, 3, sq) != 0) return error.QsTransposeFailed;
    } else {
        if (qs.mlx.mlx_array_set(&aq, aq0) != 0) return error.QsSetFailed;
    }
    const bq0 = qs.mlx.mlx_array_new_data(b_host.ptr, &b_sh, 3, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(bq0);
    var bq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(bq);
    if (transpose_b) {
        if (qs.mlx.mlx_transpose_axes(&bq, bq0, &perm3, 3, sq) != 0) return error.QsTransposeFailed;
    } else {
        if (qs.mlx.mlx_array_set(&bq, bq0) != 0) return error.QsSetFailed;
    }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_matmul(&yq, aq, bq, sq) != 0) return error.QsMatmulFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchBatched4dMatmul(
    alloc: std.mem.Allocator,
    label: []const u8,
    B0: c_int,
    HA: c_int,
    HB: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    transpose_b: bool,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const a_host = try alloc.alloc(u16, @intCast(@as(i64, B0) * HA * M * K));
    defer alloc.free(a_host);
    const b_host = try alloc.alloc(u16, @intCast(@as(i64, B0) * HB * N * K));
    defer alloc.free(b_host);
    fillBf16Rand(0x2500 + @as(u64, @intCast(HA)) * 13 + @as(u64, @intCast(M)), a_host, 0.45);
    fillBf16Rand(0x2600 + @as(u64, @intCast(HB)) * 19 + @as(u64, @intCast(N)), b_host, 0.25);

    const a_sh = [_]c_int{ B0, HA, M, K };
    const b_sh = if (transpose_b) [_]c_int{ B0, HB, N, K } else [_]c_int{ B0, HB, K, N };
    const perm4 = [_]c_int{ 0, 1, 3, 2 };

    const ar = raw.mlx_array_new_data(a_host.ptr, &a_sh, 4, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(ar);
    const br0 = raw.mlx_array_new_data(b_host.ptr, &b_sh, 4, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(br0);
    var br = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(br);
    if (transpose_b) {
        if (raw.mlx_transpose_axes(&br, br0, &perm4, 4, sr) != 0) return error.RawTransposeFailed;
    } else {
        if (raw.mlx_array_set(&br, br0) != 0) return error.RawSetFailed;
    }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_matmul(&yr, ar, br, sr) != 0) return error.RawMatmulFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const aq = qs.mlx.mlx_array_new_data(a_host.ptr, &a_sh, 4, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(aq);
    const bq0 = qs.mlx.mlx_array_new_data(b_host.ptr, &b_sh, 4, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(bq0);
    var bq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(bq);
    if (transpose_b) {
        if (qs.mlx.mlx_transpose_axes(&bq, bq0, &perm4, 4, sq) != 0) return error.QsTransposeFailed;
    } else {
        if (qs.mlx.mlx_array_set(&bq, bq0) != 0) return error.QsSetFailed;
    }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_matmul(&yq, aq, bq, sq) != 0) return error.QsMatmulFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchColMajorAMatmul(
    alloc: std.mem.Allocator,
    label: []const u8,
    M: c_int,
    N: c_int,
    K: c_int,
    transpose_b: bool,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const a_host = try alloc.alloc(u16, @intCast(@as(i64, K) * M));
    defer alloc.free(a_host);
    const b_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
    defer alloc.free(b_host);
    fillBf16Rand(0x2700 + @as(u64, @intCast(M)) * 17 + @as(u64, @intCast(N)), a_host, 0.5);
    fillBf16Rand(0x2800 + @as(u64, @intCast(K)) * 13 + @as(u64, @intCast(N)), b_host, 0.25);

    const a_km = [_]c_int{ K, M };
    const b_sh = if (transpose_b) [_]c_int{ N, K } else [_]c_int{ K, N };

    // Stock MLX: a = contiguous(transpose([K, M]), allow_col_major=true)
    const ar0 = raw.mlx_array_new_data(a_host.ptr, &a_km, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(ar0);
    var art = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(art);
    if (raw.mlx_transpose(&art, ar0, sr) != 0) return error.RawTransposeFailed;
    var ar = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(ar);
    if (raw.mlx_contiguous(&ar, art, true, sr) != 0) return error.RawContiguousFailed;

    const br0 = raw.mlx_array_new_data(b_host.ptr, &b_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(br0);
    var br = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(br);
    if (transpose_b) {
        if (raw.mlx_transpose(&br, br0, sr) != 0) return error.RawTransposeFailed;
    } else {
        if (raw.mlx_array_set(&br, br0) != 0) return error.RawSetFailed;
    }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_matmul(&yr, ar, br, sr) != 0) return error.RawMatmulFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    // Quicksilver: a = contiguous(transpose([K, M]), allow_col_major=true)
    const aq0 = qs.mlx.mlx_array_new_data(a_host.ptr, &a_km, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(aq0);
    var aqt = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(aqt);
    if (qs.mlx.mlx_transpose(&aqt, aq0, sq) != 0) return error.QsTransposeFailed;
    var aq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(aq);
    if (qs.mlx.mlx_contiguous(&aq, aqt, true, sq) != 0) return error.QsContiguousFailed;

    const bq0 = qs.mlx.mlx_array_new_data(b_host.ptr, &b_sh, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(bq0);
    var bq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(bq);
    if (transpose_b) {
        if (qs.mlx.mlx_transpose(&bq, bq0, sq) != 0) return error.QsTransposeFailed;
    } else {
        if (qs.mlx.mlx_array_set(&bq, bq0) != 0) return error.QsSetFailed;
    }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_matmul(&yq, aq, bq, sq) != 0) return error.QsMatmulFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn runBatchedAndColMajorSuite(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    // Lean counterexamples #4 & #5: 3D batch=1 thin_nax, batched NT 2<=M<=15 unfused SDPA Q@K^T, batched NN attn@V
    try benchBatched3dMatmul(alloc, "3D-NN [1,16,2048]@[1,2048,32] thin_nax", 1, 1, 16, 32, 2048, false, false, sr, sq, tracker, true);
    try benchBatched3dMatmul(alloc, "3D-NT [1,16,2048]@[1,2048,32] thin_nax", 1, 1, 16, 32, 2048, false, true, sr, sq, tracker, true);
    try benchBatched3dMatmul(alloc, "3D-NT [16,4,256]@[16,256,36] (Q@K^T)", 16, 16, 4, 36, 256, false, true, sr, sq, tracker, true);
    try benchBatched3dMatmul(alloc, "3D-NT [16,8,256]@[16,256,256] (Q@K^T)", 16, 16, 8, 256, 256, false, true, sr, sq, tracker, true);
    try benchBatched3dMatmul(alloc, "3D-NN [16,4,256]@[16,256,256] (W@V)", 16, 16, 4, 256, 256, false, false, sr, sq, tracker, true);

    // Broadcasted 3D & 4D matmuls
    try benchBatched3dMatmul(alloc, "3D-NN bcast [4,8,256]@[1,256,64]", 4, 1, 8, 64, 256, false, false, sr, sq, tracker, false);
    try benchBatched3dMatmul(alloc, "3D-NT bcast [4,8,256]@[1,256,64]", 4, 1, 8, 64, 256, false, true, sr, sq, tracker, false);
    try benchBatched3dMatmul(alloc, "3D-NN bcast [1,8,256]@[4,256,64]", 1, 4, 8, 64, 256, false, false, sr, sq, tracker, false);
    try benchBatched3dMatmul(alloc, "3D-TN [4,16,256]@[4,256,64] col-maj A", 4, 4, 16, 64, 256, true, false, sr, sq, tracker, false);
    try benchBatched3dMatmul(alloc, "3D-TT [4,8,256]@[4,256,36] col-maj A", 4, 4, 8, 36, 256, true, true, sr, sq, tracker, false);

    try benchBatched4dMatmul(alloc, "4D-NT [2,8,4,256]@[2,8,256,36]", 2, 8, 8, 4, 36, 256, true, sr, sq, tracker, true);
    try benchBatched4dMatmul(alloc, "4D-NN [2,8,4,36]@[2,8,36,256]", 2, 8, 8, 4, 256, 36, false, sr, sq, tracker, false);
    try benchBatched4dMatmul(alloc, "4D-NT bcast [2,8,4,256]@[2,1,256,36]", 2, 8, 1, 4, 36, 256, true, sr, sq, tracker, true);

    // Col-major `a` (`mlx_transpose` + `mlx_contiguous(true)`) 2D matmuls
    try benchColMajorAMatmul(alloc, "ColMaj-A TN M=1 N=32 K=256", 1, 32, 256, false, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TT M=1 N=32 K=256", 1, 32, 256, true, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TN M=8 N=1 K=2048", 8, 1, 2048, false, sr, sq, tracker, true);
    try benchColMajorAMatmul(alloc, "ColMaj-A TT M=8 N=1 K=2048", 8, 1, 2048, true, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TN M=8 N=65 K=256", 8, 65, 256, false, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TT M=8 N=65 K=256", 8, 65, 256, true, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TN M=16 N=256 K=2048", 16, 256, 2048, false, sr, sq, tracker, true);
    try benchColMajorAMatmul(alloc, "ColMaj-A TT M=16 N=256 K=2048", 16, 256, 2048, true, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TN M=27 N=32 K=256", 27, 32, 256, false, sr, sq, tracker, false);
    try benchColMajorAMatmul(alloc, "ColMaj-A TT M=64 N=256 K=64", 64, 256, 64, true, sr, sq, tracker, false);

    tracker.printGroupSummary("Batched/Broadcast 3D/4D + Col-Major A", start_t, start_f);
}

// ── Section 3: Q4-G64 & Q2-G64 Quantized Matmul Boundaries & Stress ──────────

fn benchQ4G64(
    alloc: std.mem.Allocator,
    label: []const u8,
    M: c_int,
    N: c_int,
    K: c_int,
    reps: usize,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const x_len: usize = @intCast(@as(i64, M) * K);
    const w_len: usize = @intCast(@as(i64, N) * K);
    const x_host = try alloc.alloc(u16, x_len);
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(u16, w_len);
    defer alloc.free(w_host);
    fillBf16Rand(0x3300 + @as(u64, @intCast(M)) * 13 + @as(u64, @intCast(N)), x_host, 0.5);
    fillBf16Rand(0x4400 + @as(u64, @intCast(N)) * 7 + @as(u64, @intCast(K)), w_host, 0.2);

    const x_sh = [_]c_int{ M, K };
    const w_sh = [_]c_int{ N, K };

    const wr_bf = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr_bf);
    var qvec = raw.mlx_vector_array_new();
    defer _ = raw.mlx_vector_array_free(qvec);
    const none_gs: raw.mlx_array = .{ .ctx = null };
    if (raw.mlx_quantize(&qvec, wr_bf, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", none_gs, sr) != 0) return error.RawQuantFailed;
    var wqr = raw.mlx_array_new();
    var scr = raw.mlx_array_new();
    var bir = raw.mlx_array_new();
    defer {
        _ = raw.mlx_array_free(wqr);
        _ = raw.mlx_array_free(scr);
        _ = raw.mlx_array_free(bir);
    }
    _ = raw.mlx_vector_array_get(&wqr, qvec, 0);
    _ = raw.mlx_vector_array_get(&scr, qvec, 1);
    _ = raw.mlx_vector_array_get(&bir, qvec, 2);
    _ = raw.mlx_array_eval(wqr);
    _ = raw.mlx_array_eval(scr);
    _ = raw.mlx_array_eval(bir);

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_quantized_matmul(&yr, xr, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    var st_us: f64 = 0.0;
    if (reps > 0) {
        const tr0 = nowNs();
        for (0..reps) |_| {
            var tmp = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(tmp);
            if (raw.mlx_quantized_matmul(&tmp, xr, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
            if (raw.mlx_array_eval(tmp) != 0) return error.RawEvalFailed;
        }
        st_us = @as(f64, @floatFromInt(nowNs() - tr0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    const wq_sh = [_]c_int{ N, @divExact(K, 8) };
    const sb_sh = [_]c_int{ N, @divExact(K, 64) };
    const wqq = qs.mlx.mlx_array_new_data(raw.mlx_array_data_uint32(wqr), &wq_sh, 2, .uint32);
    const scq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(scr), &sb_sh, 2, .bfloat16);
    const biq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(bir), &sb_sh, 2, .bfloat16);
    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
    defer {
        _ = qs.mlx.mlx_array_free(wqq);
        _ = qs.mlx.mlx_array_free(scq);
        _ = qs.mlx.mlx_array_free(biq);
        _ = qs.mlx.mlx_array_free(xq);
    }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_quantized_matmul(&yq, xq, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);

    var qs_us: f64 = 0.0;
    if (reps > 0) {
        const tq0 = nowNs();
        for (0..reps) |_| {
            var tmp = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(tmp);
            if (qs.mlx.mlx_quantized_matmul(&tmp, xq, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
            if (qs.mlx.mlx_synchronize(sq) != 0) return error.QsSyncFailed;
        }
        qs_us = @as(f64, @floatFromInt(nowNs() - tq0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), st_us, qs_us, always_print);
}

/// Fast quantized weight-reusing sweep across `m_list` for a single `(N, K, bits)` with `gs=64`.
fn sweepQuantG64ForNK(
    alloc: std.mem.Allocator,
    bits: c_int,
    N: c_int,
    K: c_int,
    m_list: []const c_int,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    var max_m: c_int = 1;
    for (m_list) |m| {
        if (m > max_m) max_m = m;
    }

    const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
    defer alloc.free(w_host);
    fillBf16Rand(0x4500 + @as(u64, @intCast(bits)) * 97 + @as(u64, @intCast(N)) * 13 + @as(u64, @intCast(K)), w_host, 0.2);

    const x_all = try alloc.alloc(u16, @intCast(@as(i64, max_m) * K));
    defer alloc.free(x_all);
    fillBf16Rand(0x3500 + @as(u64, @intCast(bits)) * 53 + @as(u64, @intCast(K)) * 7, x_all, 0.5);

    const w_sh = [_]c_int{ N, K };
    const wr_bf = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr_bf);
    var qvec = raw.mlx_vector_array_new();
    defer _ = raw.mlx_vector_array_free(qvec);
    const none_gs: raw.mlx_array = .{ .ctx = null };
    if (raw.mlx_quantize(&qvec, wr_bf, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", none_gs, sr) != 0) return error.RawQuantFailed;
    var wqr = raw.mlx_array_new();
    var scr = raw.mlx_array_new();
    var bir = raw.mlx_array_new();
    defer {
        _ = raw.mlx_array_free(wqr);
        _ = raw.mlx_array_free(scr);
        _ = raw.mlx_array_free(bir);
    }
    _ = raw.mlx_vector_array_get(&wqr, qvec, 0);
    _ = raw.mlx_vector_array_get(&scr, qvec, 1);
    _ = raw.mlx_vector_array_get(&bir, qvec, 2);
    _ = raw.mlx_array_eval(wqr);
    _ = raw.mlx_array_eval(scr);
    _ = raw.mlx_array_eval(bir);

    const elems_per_u32: c_int = @divExact(@as(c_int, 32), bits);
    const wq_sh = [_]c_int{ N, @divExact(K, elems_per_u32) };
    const sb_sh = [_]c_int{ N, @divExact(K, 64) };
    const wqq = qs.mlx.mlx_array_new_data(raw.mlx_array_data_uint32(wqr), &wq_sh, 2, .uint32);
    const scq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(scr), &sb_sh, 2, .bfloat16);
    const biq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(bir), &sb_sh, 2, .bfloat16);
    defer {
        _ = qs.mlx.mlx_array_free(wqq);
        _ = qs.mlx.mlx_array_free(scq);
        _ = qs.mlx.mlx_array_free(biq);
    }

    for (m_list) |M| {
        const x_sh = [_]c_int{ M, K };
        const xr = raw.mlx_array_new_data(x_all.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(xr);
        var yr = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(yr);
        if (raw.mlx_quantized_matmul(&yr, xr, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
        const st_out = try readRawBf16(alloc, yr, sr);
        defer alloc.free(st_out);

        const xq = qs.mlx.mlx_array_new_data(x_all.ptr, &x_sh, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(xq);
        var yq = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(yq);
        if (qs.mlx.mlx_quantized_matmul(&yq, xq, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
        const qs_out = try readQsBf16(alloc, yq, sq);
        defer alloc.free(qs_out);

        var lbuf: [96]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&lbuf, "Q{d}-G64 M={d} N={d} K={d}", .{ bits, M, N, K });
        try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
    }
}

/// Tests Q4-G64 and Q2-G64 with non-zero `byte_offset` sliced `x`:
///   - 16B-aligned contiguous offset (`x_offset = 16` bytes via 1D slice `[8 .. M*K+8]` + reshape `[M, K]`)
///   - unaligned contiguous offset (`x_offset = 2` bytes via 1D slice `[1 .. M*K+1]` + reshape `[M, K]`)
///   - 2D non-contiguous strided slice (`x_2d[0:M, 1:K+1]`, `x_offset = 2` bytes)
fn benchQuantSlicedOffsetX(
    alloc: std.mem.Allocator,
    bits: c_int,
    N: c_int,
    K: c_int,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
    defer alloc.free(w_host);
    fillBf16Rand(0x4800 + @as(u64, @intCast(bits)) * 17 + @as(u64, @intCast(N)), w_host, 0.25);

    const w_sh = [_]c_int{ N, K };
    const wr_bf = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr_bf);
    var qvec = raw.mlx_vector_array_new();
    defer _ = raw.mlx_vector_array_free(qvec);
    const none_gs: raw.mlx_array = .{ .ctx = null };
    if (raw.mlx_quantize(&qvec, wr_bf, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", none_gs, sr) != 0) return error.RawQuantFailed;
    var wqr = raw.mlx_array_new();
    var scr = raw.mlx_array_new();
    var bir = raw.mlx_array_new();
    defer {
        _ = raw.mlx_array_free(wqr);
        _ = raw.mlx_array_free(scr);
        _ = raw.mlx_array_free(bir);
    }
    _ = raw.mlx_vector_array_get(&wqr, qvec, 0);
    _ = raw.mlx_vector_array_get(&scr, qvec, 1);
    _ = raw.mlx_vector_array_get(&bir, qvec, 2);
    _ = raw.mlx_array_eval(wqr);
    _ = raw.mlx_array_eval(scr);
    _ = raw.mlx_array_eval(bir);

    const elems_per_u32: c_int = @divExact(@as(c_int, 32), bits);
    const wq_sh = [_]c_int{ N, @divExact(K, elems_per_u32) };
    const sb_sh = [_]c_int{ N, @divExact(K, 64) };
    const wqq = qs.mlx.mlx_array_new_data(raw.mlx_array_data_uint32(wqr), &wq_sh, 2, .uint32);
    const scq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(scr), &sb_sh, 2, .bfloat16);
    const biq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(bir), &sb_sh, 2, .bfloat16);
    defer {
        _ = qs.mlx.mlx_array_free(wqq);
        _ = qs.mlx.mlx_array_free(scq);
        _ = qs.mlx.mlx_array_free(biq);
    }

    const ms = [_]c_int{ 1, 4, 8, 16, 26, 33, 64 };
    const offsets = [_]c_int{ 8, 1 }; // 8 elems = 16B aligned, 1 elem = 2B unaligned!

    for (ms) |M| {
        const flat_n: c_int = M * K + 16;
        const x_flat_host = try alloc.alloc(u16, @intCast(flat_n));
        defer alloc.free(x_flat_host);
        fillBf16Rand(0x4900 + @as(u64, @intCast(M)) * 37 + @as(u64, @intCast(bits)), x_flat_host, 0.5);

        const flat_sh = [_]c_int{flat_n};
        const x_sh2 = [_]c_int{ M, K };
        const st1 = [_]c_int{1};

        const xr_flat = raw.mlx_array_new_data(x_flat_host.ptr, &flat_sh, 1, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(xr_flat);
        const xq_flat = qs.mlx.mlx_array_new_data(x_flat_host.ptr, &flat_sh, 1, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(xq_flat);

        for (offsets) |elem_off| {
            const s_start = [_]c_int{elem_off};
            const s_stop = [_]c_int{elem_off + M * K};

            var xr_sl = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(xr_sl);
            if (raw.mlx_slice(&xr_sl, xr_flat, &s_start, 1, &s_stop, 1, &st1, 1, sr) != 0) return error.RawSliceFailed;
            var xr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(xr);
            if (raw.mlx_reshape(&xr, xr_sl, &x_sh2, 2, sr) != 0) return error.RawReshapeFailed;
            var yr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(yr);
            if (raw.mlx_quantized_matmul(&yr, xr, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
            const st_out = try readRawBf16(alloc, yr, sr);
            defer alloc.free(st_out);

            var xq_sl = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(xq_sl);
            if (qs.mlx.mlx_slice(&xq_sl, xq_flat, &s_start, 1, &s_stop, 1, &st1, 1, sq) != 0) return error.QsSliceFailed;
            var xq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(xq);
            if (qs.mlx.mlx_reshape(&xq, xq_sl, &x_sh2, 2, sq) != 0) return error.QsReshapeFailed;
            var yq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(yq);
            if (qs.mlx.mlx_quantized_matmul(&yq, xq, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
            const qs_out = try readQsBf16(alloc, yq, sq);
            defer alloc.free(qs_out);

            var lbuf: [96]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbuf, "Q{d}-G64 off={d}B M={d} N={d} K={d}", .{ bits, elem_off * 2, M, N, K });
            try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
        }

        // Also test 2D non-contiguous column-offset slice `x_wide[0:M, 1:K+1]` (2B unaligned + strided!)
        const wide_sh = [_]c_int{ M, K + 2 };
        const x_wide_host = try alloc.alloc(u16, @intCast(@as(i64, M) * (K + 2)));
        defer alloc.free(x_wide_host);
        fillBf16Rand(0x4A00 + @as(u64, @intCast(M)) * 41 + @as(u64, @intCast(bits)), x_wide_host, 0.5);

        const st2 = [_]c_int{ 1, 1 };
        const lo2 = [_]c_int{ 0, 1 };
        const hi2 = [_]c_int{ M, K + 1 };

        const xrw = raw.mlx_array_new_data(x_wide_host.ptr, &wide_sh, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(xrw);
        var xrs = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(xrs);
        if (raw.mlx_slice(&xrs, xrw, &lo2, 2, &hi2, 2, &st2, 2, sr) != 0) return error.RawSliceFailed;
        var yrw = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(yrw);
        if (raw.mlx_quantized_matmul(&yrw, xrs, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
        const st_w = try readRawBf16(alloc, yrw, sr);
        defer alloc.free(st_w);

        const xqw = qs.mlx.mlx_array_new_data(x_wide_host.ptr, &wide_sh, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(xqw);
        var xqs = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(xqs);
        if (qs.mlx.mlx_slice(&xqs, xqw, &lo2, 2, &hi2, 2, &st2, 2, sq) != 0) return error.QsSliceFailed;
        var yqw = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(yqw);
        if (qs.mlx.mlx_quantized_matmul(&yqw, xqs, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
        const qs_w = try readQsBf16(alloc, yqw, sq);
        defer alloc.free(qs_w);

        var lbuf2: [96]u8 = undefined;
        const lbl2 = try std.fmt.bufPrint(&lbuf2, "Q{d}-G64 strided2B M={d} N={d} K={d}", .{ bits, M, N, K });
        try tracker.reportBf16(lbl2, compareBf16Bits(st_w, qs_w), 0.0, 0.0, false);
    }

    var gbuf: [64]u8 = undefined;
    const gname = try std.fmt.bufPrint(&gbuf, "Q{d}-G64 sliced x_offset (16B/2B/strided)", .{bits});
    tracker.printGroupSummary(gname, start_t, start_f);
}

/// Enqueues 8 consecutive multi-stage split-K Q4-G64 dispatches (independent + chained) on the
/// SAME stream without intermediate syncs, catching any shared scratch WAR/WAW hazard.
fn benchConsecutiveMultiStageQmm(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;
    const D: c_int = 2048;
    const n_stages: usize = 8;

    // Quantize 2 distinct [2048, 2048] Q4-G64 weights
    const w0_host = try alloc.alloc(u16, @intCast(@as(i64, D) * D));
    defer alloc.free(w0_host);
    const w1_host = try alloc.alloc(u16, @intCast(@as(i64, D) * D));
    defer alloc.free(w1_host);
    fillBf16Rand(0x4C01, w0_host, 0.12);
    fillBf16Rand(0x4C02, w1_host, 0.12);
    const w_sh = [_]c_int{ D, D };
    const none_gs: raw.mlx_array = .{ .ctx = null };

    var wqr_pair: [2]raw.mlx_array = .{ raw.mlx_array_new(), raw.mlx_array_new() };
    var scr_pair: [2]raw.mlx_array = .{ raw.mlx_array_new(), raw.mlx_array_new() };
    var bir_pair: [2]raw.mlx_array = .{ raw.mlx_array_new(), raw.mlx_array_new() };
    var wqq_pair: [2]qs.mlx.mlx_array = undefined;
    var scq_pair: [2]qs.mlx.mlx_array = undefined;
    var biq_pair: [2]qs.mlx.mlx_array = undefined;
    defer {
        for (0..2) |wi| {
            _ = raw.mlx_array_free(wqr_pair[wi]);
            _ = raw.mlx_array_free(scr_pair[wi]);
            _ = raw.mlx_array_free(bir_pair[wi]);
        }
    }

    const w_ptrs = [2][*]const u16{ w0_host.ptr, w1_host.ptr };
    const wq_sh = [_]c_int{ D, @divExact(D, 8) };
    const sb_sh = [_]c_int{ D, @divExact(D, 64) };
    for (0..2) |wi| {
        const wbf = raw.mlx_array_new_data(w_ptrs[wi], &w_sh, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(wbf);
        var qv = raw.mlx_vector_array_new();
        defer _ = raw.mlx_vector_array_free(qv);
        if (raw.mlx_quantize(&qv, wbf, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", none_gs, sr) != 0) return error.RawQuantFailed;
        _ = raw.mlx_vector_array_get(&wqr_pair[wi], qv, 0);
        _ = raw.mlx_vector_array_get(&scr_pair[wi], qv, 1);
        _ = raw.mlx_vector_array_get(&bir_pair[wi], qv, 2);
        _ = raw.mlx_array_eval(wqr_pair[wi]);
        _ = raw.mlx_array_eval(scr_pair[wi]);
        _ = raw.mlx_array_eval(bir_pair[wi]);
        wqq_pair[wi] = qs.mlx.mlx_array_new_data(raw.mlx_array_data_uint32(wqr_pair[wi]), &wq_sh, 2, .uint32);
        scq_pair[wi] = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(scr_pair[wi]), &sb_sh, 2, .bfloat16);
        biq_pair[wi] = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(bir_pair[wi]), &sb_sh, 2, .bfloat16);
    }
    defer {
        for (0..2) |wi| {
            _ = qs.mlx.mlx_array_free(wqq_pair[wi]);
            _ = qs.mlx.mlx_array_free(scq_pair[wi]);
            _ = qs.mlx.mlx_array_free(biq_pair[wi]);
        }
    }

    // Mix M in {26, 33, 48, 26, 26, 33, 48, 26}: 0..3 independent inputs, 4..7 chained outputs!
    const stage_ms = [n_stages]c_int{ 26, 33, 48, 26, 26, 26, 26, 26 };
    var x_hosts: [4][]u16 = undefined;
    for (0..4) |i| {
        x_hosts[i] = try alloc.alloc(u16, @intCast(@as(i64, stage_ms[i]) * D));
        fillBf16Rand(0x4D00 + i * 29, x_hosts[i], 0.35);
    }
    defer for (0..4) |i| alloc.free(x_hosts[i]);

    // Stock MLX: enqueue all 8 stages, then batch-eval
    var xr_in: [4]raw.mlx_array = undefined;
    for (0..4) |i| {
        const sh = [_]c_int{ stage_ms[i], D };
        xr_in[i] = raw.mlx_array_new_data(x_hosts[i].ptr, &sh, 2, raw.MLX_BFLOAT16);
    }
    defer { for (0..4) |i| { _ = raw.mlx_array_free(xr_in[i]); } }

    var yr_outs: [n_stages]raw.mlx_array = undefined;
    for (0..n_stages) |i| yr_outs[i] = raw.mlx_array_new();
    defer { for (0..n_stages) |i| { _ = raw.mlx_array_free(yr_outs[i]); } }

    for (0..n_stages) |i| {
        const wi = i & 1;
        const inp = if (i < 4) xr_in[i] else yr_outs[i - 1];
        if (raw.mlx_quantized_matmul(&yr_outs[i], inp, wqr_pair[wi], scr_pair[wi], bir_pair[wi], true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
    }
    const ev_r = raw.mlx_vector_array_new_data(&yr_outs, n_stages);
    defer _ = raw.mlx_vector_array_free(ev_r);
    if (raw.mlx_eval(ev_r) != 0) return error.RawEvalFailed;

    // Quicksilver: enqueue ALL 8 stages back-to-back on `sq` with ZERO intermediate syncs!
    var xq_in: [4]qs.mlx.mlx_array = undefined;
    for (0..4) |i| {
        const sh = [_]c_int{ stage_ms[i], D };
        xq_in[i] = qs.mlx.mlx_array_new_data(x_hosts[i].ptr, &sh, 2, .bfloat16);
    }
    defer { for (0..4) |i| { _ = qs.mlx.mlx_array_free(xq_in[i]); } }

    var yq_outs: [n_stages]qs.mlx.mlx_array = undefined;
    for (0..n_stages) |i| yq_outs[i] = qs.mlx.mlx_array_new();
    defer { for (0..n_stages) |i| { _ = qs.mlx.mlx_array_free(yq_outs[i]); } }

    for (0..n_stages) |i| {
        const wi = i & 1;
        const inp = if (i < 4) xq_in[i] else yq_outs[i - 1];
        if (qs.mlx.mlx_quantized_matmul(&yq_outs[i], inp, wqq_pair[wi], scq_pair[wi], biq_pair[wi], true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
    }
    if (qs.mlx.mlx_synchronize(sq) != 0) return error.QsSyncFailed;

    for (0..n_stages) |i| {
        const st_out = try readRawBf16(alloc, yr_outs[i], sr);
        defer alloc.free(st_out);
        const qs_out = try readQsBf16(alloc, yq_outs[i], sq);
        defer alloc.free(qs_out);
        var lbuf: [96]u8 = undefined;
        const kind = if (i < 4) "indep" else "chain";
        const lbl = try std.fmt.bufPrint(&lbuf, "Q4-MultiStage[{d}] {s} M={d} 2048x2048", .{ i, kind, stage_ms[i] });
        try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, false);
    }
    tracker.printGroupSummary("Q4-G64 consecutive 8-stage stream stress", start_t, start_f);
}

// ── Section 4: SDPA Boundaries (D=256 unfused, D=128 incl SQ>SK, D=192, Masks)

fn benchSdpa(
    alloc: std.mem.Allocator,
    label: []const u8,
    HQ: c_int,
    HKV: c_int,
    SQ: c_int,
    SK: c_int,
    D: c_int,
    causal: bool,
    force_fused: bool,
    reps: usize,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const q_len: usize = @intCast(@as(i64, HQ) * SQ * D);
    const kv_len: usize = @intCast(@as(i64, HKV) * SK * D);
    const q_host = try alloc.alloc(u16, q_len);
    defer alloc.free(q_host);
    const k_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(k_host);
    const v_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(v_host);
    fillBf16Rand(0x5500 + @as(u64, @intCast(SQ)) * 19 + @as(u64, @intCast(SK)) + @as(u64, @intCast(D)), q_host, 0.4);
    fillBf16Rand(0x6600 + @as(u64, @intCast(SQ)) * 23 + @as(u64, @intCast(D)), k_host, 0.4);
    fillBf16Rand(0x7700 + @as(u64, @intCast(SK)) * 29 + @as(u64, @intCast(D)), v_host, 0.4);

    const q_sh = [_]c_int{ 1, HQ, SQ, D };
    const kv_sh = [_]c_int{ 1, HKV, SK, D };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const mm: [*:0]const u8 = if (causal) "causal" else "";

    const qr = raw.mlx_array_new_data(q_host.ptr, &q_sh, 4, raw.MLX_BFLOAT16);
    const kr = raw.mlx_array_new_data(k_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const vr = raw.mlx_array_new_data(v_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    defer {
        _ = raw.mlx_array_free(qr);
        _ = raw.mlx_array_free(kr);
        _ = raw.mlx_array_free(vr);
    }
    const nr: raw.mlx_array = .{ .ctx = null };
    var or_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(or_a);
    if (raw.mlx_fast_scaled_dot_product_attention(&or_a, qr, kr, vr, scale, mm, nr, nr, force_fused, sr) != 0) return error.RawSdpaFailed;
    const st_out = try readRawBf16(alloc, or_a, sr);
    defer alloc.free(st_out);

    var st_us: f64 = 0.0;
    if (reps > 0) {
        const tr0 = nowNs();
        for (0..reps) |_| {
            var tmp = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(tmp);
            if (raw.mlx_fast_scaled_dot_product_attention(&tmp, qr, kr, vr, scale, mm, nr, nr, force_fused, sr) != 0) return error.RawSdpaFailed;
            if (raw.mlx_array_eval(tmp) != 0) return error.RawEvalFailed;
        }
        st_us = @as(f64, @floatFromInt(nowNs() - tr0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    const qq = qs.mlx.mlx_array_new_data(q_host.ptr, &q_sh, 4, .bfloat16);
    const kq = qs.mlx.mlx_array_new_data(k_host.ptr, &kv_sh, 4, .bfloat16);
    const vq = qs.mlx.mlx_array_new_data(v_host.ptr, &kv_sh, 4, .bfloat16);
    defer {
        _ = qs.mlx.mlx_array_free(qq);
        _ = qs.mlx.mlx_array_free(kq);
        _ = qs.mlx.mlx_array_free(vq);
    }
    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    var oq_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(oq_a);
    if (qs.mlx.mlx_fast_scaled_dot_product_attention(&oq_a, qq, kq, vq, scale, mm, nq, nq, force_fused, sq) != 0) return error.QsSdpaFailed;
    const qs_out = try readQsBf16(alloc, oq_a, sq);
    defer alloc.free(qs_out);

    var qs_us: f64 = 0.0;
    if (reps > 0) {
        const tq0 = nowNs();
        for (0..reps) |_| {
            var tmp = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(tmp);
            if (qs.mlx.mlx_fast_scaled_dot_product_attention(&tmp, qq, kq, vq, scale, mm, nq, nq, force_fused, sq) != 0) return error.QsSdpaFailed;
            if (qs.mlx.mlx_synchronize(sq) != 0) return error.QsSyncFailed;
        }
        qs_us = @as(f64, @floatFromInt(nowNs() - tq0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), st_us, qs_us, always_print);
}

fn benchSdpaBoolMask(
    alloc: std.mem.Allocator,
    label: []const u8,
    HQ: c_int,
    HKV: c_int,
    SQ: c_int,
    SK: c_int,
    D: c_int,
    reps: usize,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const q_len: usize = @intCast(@as(i64, HQ) * SQ * D);
    const kv_len: usize = @intCast(@as(i64, HKV) * SK * D);
    const m_len: usize = @intCast(@as(i64, SQ) * SK);
    const q_host = try alloc.alloc(u16, q_len);
    defer alloc.free(q_host);
    const k_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(k_host);
    const v_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(v_host);
    const m_host = try alloc.alloc(bool, m_len);
    defer alloc.free(m_host);
    fillBf16Rand(0x8100 + @as(u64, @intCast(SQ)) * 17 + @as(u64, @intCast(D)), q_host, 0.4);
    fillBf16Rand(0x8200 + @as(u64, @intCast(SK)) * 13 + @as(u64, @intCast(D)), k_host, 0.4);
    fillBf16Rand(0x8300 + @as(u64, @intCast(SQ)) * 29 + @as(u64, @intCast(SK)), v_host, 0.4);
    // Realistic branching tree mask (every row attends at least key 0)
    const pref: usize = @intCast(@max(@as(c_int, 0), SK - SQ));
    const sk_u: usize = @intCast(SK);
    for (0..@as(usize, @intCast(SQ))) |qi| {
        for (0..sk_u) |ki| {
            m_host[qi * sk_u + ki] = (ki == 0) or (ki < pref) or (ki == pref) or (ki == pref + (qi % @max(@as(usize, 1), sk_u - pref)));
        }
    }

    const q_sh = [_]c_int{ 1, HQ, SQ, D };
    const kv_sh = [_]c_int{ 1, HKV, SK, D };
    const m_sh = [_]c_int{ 1, 1, SQ, SK };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const qr = raw.mlx_array_new_data(q_host.ptr, &q_sh, 4, raw.MLX_BFLOAT16);
    const kr = raw.mlx_array_new_data(k_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const vr = raw.mlx_array_new_data(v_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const mr = raw.mlx_array_new_data(m_host.ptr, &m_sh, 4, raw.MLX_BOOL);
    defer {
        _ = raw.mlx_array_free(qr);
        _ = raw.mlx_array_free(kr);
        _ = raw.mlx_array_free(vr);
        _ = raw.mlx_array_free(mr);
    }
    const nr: raw.mlx_array = .{ .ctx = null };
    var or_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(or_a);
    if (raw.mlx_fast_scaled_dot_product_attention(&or_a, qr, kr, vr, scale, "", mr, nr, false, sr) != 0) return error.RawSdpaFailed;
    const st_out = try readRawBf16(alloc, or_a, sr);
    defer alloc.free(st_out);

    var st_us: f64 = 0.0;
    if (reps > 0) {
        const tr0 = nowNs();
        for (0..reps) |_| {
            var tmp = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(tmp);
            if (raw.mlx_fast_scaled_dot_product_attention(&tmp, qr, kr, vr, scale, "", mr, nr, false, sr) != 0) return error.RawSdpaFailed;
            if (raw.mlx_array_eval(tmp) != 0) return error.RawEvalFailed;
        }
        st_us = @as(f64, @floatFromInt(nowNs() - tr0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    const qq = qs.mlx.mlx_array_new_data(q_host.ptr, &q_sh, 4, .bfloat16);
    const kq = qs.mlx.mlx_array_new_data(k_host.ptr, &kv_sh, 4, .bfloat16);
    const vq = qs.mlx.mlx_array_new_data(v_host.ptr, &kv_sh, 4, .bfloat16);
    const mq = qs.mlx.mlx_array_new_data(m_host.ptr, &m_sh, 4, .bool_);
    defer {
        _ = qs.mlx.mlx_array_free(qq);
        _ = qs.mlx.mlx_array_free(kq);
        _ = qs.mlx.mlx_array_free(vq);
        _ = qs.mlx.mlx_array_free(mq);
    }
    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    var oq_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(oq_a);
    if (qs.mlx.mlx_fast_scaled_dot_product_attention(&oq_a, qq, kq, vq, scale, "", mq, nq, false, sq) != 0) return error.QsSdpaFailed;
    const qs_out = try readQsBf16(alloc, oq_a, sq);
    defer alloc.free(qs_out);

    var qs_us: f64 = 0.0;
    if (reps > 0) {
        const tq0 = nowNs();
        for (0..reps) |_| {
            var tmp = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(tmp);
            if (qs.mlx.mlx_fast_scaled_dot_product_attention(&tmp, qq, kq, vq, scale, "", mq, nq, false, sq) != 0) return error.QsSdpaFailed;
            if (qs.mlx.mlx_synchronize(sq) != 0) return error.QsSyncFailed;
        }
        qs_us = @as(f64, @floatFromInt(nowNs() - tq0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
    }

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), st_us, qs_us, always_print);
}

fn benchSdpaAdditiveMask(
    alloc: std.mem.Allocator,
    label: []const u8,
    HQ: c_int,
    HKV: c_int,
    SQ: c_int,
    SK: c_int,
    D: c_int,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const q_host = try alloc.alloc(u16, @intCast(@as(i64, HQ) * SQ * D));
    defer alloc.free(q_host);
    const k_host = try alloc.alloc(u16, @intCast(@as(i64, HKV) * SK * D));
    defer alloc.free(k_host);
    const v_host = try alloc.alloc(u16, @intCast(@as(i64, HKV) * SK * D));
    defer alloc.free(v_host);
    const m_host = try alloc.alloc(u16, @intCast(@as(i64, SQ) * SK));
    defer alloc.free(m_host);
    fillBf16Rand(0x8401, q_host, 0.4);
    fillBf16Rand(0x8402, k_host, 0.4);
    fillBf16Rand(0x8403, v_host, 0.4);
    const pref: usize = @intCast(@max(@as(c_int, 0), SK - SQ));
    const sk_u: usize = @intCast(SK);
    for (0..@as(usize, @intCast(SQ))) |qi| {
        for (0..sk_u) |ki| {
            const vis = (ki <= pref + qi);
            m_host[qi * sk_u + ki] = if (vis) 0x0000 else 0xFF80; // 0.0 or -inf
        }
    }

    const q_sh = [_]c_int{ 1, HQ, SQ, D };
    const kv_sh = [_]c_int{ 1, HKV, SK, D };
    const m_sh = [_]c_int{ 1, 1, SQ, SK };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const qr = raw.mlx_array_new_data(q_host.ptr, &q_sh, 4, raw.MLX_BFLOAT16);
    const kr = raw.mlx_array_new_data(k_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const vr = raw.mlx_array_new_data(v_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const mr = raw.mlx_array_new_data(m_host.ptr, &m_sh, 4, raw.MLX_BFLOAT16);
    defer {
        _ = raw.mlx_array_free(qr);
        _ = raw.mlx_array_free(kr);
        _ = raw.mlx_array_free(vr);
        _ = raw.mlx_array_free(mr);
    }
    const nr: raw.mlx_array = .{ .ctx = null };
    var or_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(or_a);
    if (raw.mlx_fast_scaled_dot_product_attention(&or_a, qr, kr, vr, scale, "", mr, nr, false, sr) != 0) return error.RawSdpaFailed;
    const st_out = try readRawBf16(alloc, or_a, sr);
    defer alloc.free(st_out);

    const qq = qs.mlx.mlx_array_new_data(q_host.ptr, &q_sh, 4, .bfloat16);
    const kq = qs.mlx.mlx_array_new_data(k_host.ptr, &kv_sh, 4, .bfloat16);
    const vq = qs.mlx.mlx_array_new_data(v_host.ptr, &kv_sh, 4, .bfloat16);
    const mq = qs.mlx.mlx_array_new_data(m_host.ptr, &m_sh, 4, .bfloat16);
    defer {
        _ = qs.mlx.mlx_array_free(qq);
        _ = qs.mlx.mlx_array_free(kq);
        _ = qs.mlx.mlx_array_free(vq);
        _ = qs.mlx.mlx_array_free(mq);
    }
    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    var oq_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(oq_a);
    if (qs.mlx.mlx_fast_scaled_dot_product_attention(&oq_a, qq, kq, vq, scale, "", mq, nq, false, sq) != 0) return error.QsSdpaFailed;
    const qs_out = try readQsBf16(alloc, oq_a, sq);
    defer alloc.free(qs_out);

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

// ── Section 5: Reductions, Norm (BF16+F32), RoPE (Static+Dynamic B=4), Conv1d,
//               Int64/UInt64 Compares, Edge FP, Slice/Contig ──────────────────

fn benchRmsNormBf16(alloc: std.mem.Allocator, label: []const u8, M: c_int, D: c_int, sr: raw.mlx_stream, sq: qs.mlx.mlx_stream, tracker: *OracleTracker, always_print: bool) !void {
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * D));
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(u16, @intCast(D));
    defer alloc.free(w_host);
    fillBf16Rand(0x9100 + @as(u64, @intCast(D)), x_host, 0.8);
    fillBf16Rand(0x9200 + @as(u64, @intCast(D)), w_host, 1.0);
    const x_sh = [_]c_int{ M, D };
    const w_sh = [_]c_int{D};

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    const wr = raw.mlx_array_new_data(w_host.ptr, &w_sh, 1, raw.MLX_BFLOAT16);
    defer { _ = raw.mlx_array_free(xr); _ = raw.mlx_array_free(wr); }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_fast_rms_norm(&yr, xr, wr, 1e-6, sr) != 0) return error.RawRmsFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
    const wq = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 1, .bfloat16);
    defer { _ = qs.mlx.mlx_array_free(xq); _ = qs.mlx.mlx_array_free(wq); }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_fast_rms_norm(&yq, xq, wq, 1e-6, sq) != 0) return error.QsRmsFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchRmsNormF32(alloc: std.mem.Allocator, label: []const u8, M: c_int, D: c_int, sr: raw.mlx_stream, sq: qs.mlx.mlx_stream, tracker: *OracleTracker, always_print: bool) !void {
    const x_host = try alloc.alloc(f32, @intCast(@as(i64, M) * D));
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(w_host);
    fillF32Rand(0x9300 + @as(u64, @intCast(D)), x_host, 0.8);
    fillF32Rand(0x9400 + @as(u64, @intCast(D)), w_host, 1.0);
    const x_sh = [_]c_int{ M, D };
    const w_sh = [_]c_int{D};

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_FLOAT32);
    const wr = raw.mlx_array_new_data(w_host.ptr, &w_sh, 1, raw.MLX_FLOAT32);
    defer { _ = raw.mlx_array_free(xr); _ = raw.mlx_array_free(wr); }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_fast_rms_norm(&yr, xr, wr, 1e-6, sr) != 0) return error.RawRmsFailed;
    const st_out = try readRawF32(alloc, yr, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .float32);
    const wq = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 1, .float32);
    defer { _ = qs.mlx.mlx_array_free(xq); _ = qs.mlx.mlx_array_free(wq); }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_fast_rms_norm(&yq, xq, wq, 1e-6, sq) != 0) return error.QsRmsFailed;
    const qs_out = try readQsF32(alloc, yq, sq);
    defer alloc.free(qs_out);
    try tracker.reportF32(label, compareF32Bits(st_out, qs_out), always_print);
}

fn benchRope(alloc: std.mem.Allocator, label: []const u8, H: c_int, S: c_int, D: c_int, dims: c_int, offset: c_int, base: f32, sr: raw.mlx_stream, sq: qs.mlx.mlx_stream, tracker: *OracleTracker, always_print: bool) !void {
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, H) * S * D));
    defer alloc.free(x_host);
    fillBf16Rand(0xA100 + @as(u64, @intCast(D)) + @as(u64, @intCast(offset)), x_host, 0.8);
    const x_sh = [_]c_int{ 1, H, S, D };
    const nr: raw.mlx_array = .{ .ctx = null };
    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 4, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_fast_rope(&yr, xr, dims, false, .{ .value = base, .has_value = true }, 1.0, offset, nr, sr) != 0) return error.RawRopeFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 4, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(xq);
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_fast_rope(&yq, xq, dims, false, .{ .value = base, .has_value = true }, 1.0, offset, nq, sq) != 0) return error.QsRopeFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

const DynOffsetKind = enum { scalar_0d, vec_1elem, vec_per_batch };

fn benchRopeDynamicBatched(
    alloc: std.mem.Allocator,
    label: []const u8,
    B: c_int,
    H: c_int,
    S: c_int,
    D: c_int,
    dims: c_int,
    traditional: bool,
    kind: DynOffsetKind,
    base: f32,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, B) * H * S * D));
    defer alloc.free(x_host);
    fillBf16Rand(0xA200 + @as(u64, @intCast(B)) * 31 + @as(u64, @intCast(D)) + @intFromEnum(kind), x_host, 0.8);
    const x_sh = [_]c_int{ B, H, S, D };
    const off_1 = [_]i32{37};
    const off_b = [_]i32{ 0, 17, 37, 129 };
    const sh_1 = [_]c_int{1};
    const sh_b = [_]c_int{B};

    const nr: raw.mlx_array = .{ .ctx = null };
    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 4, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    const offr = switch (kind) {
        .scalar_0d => raw.mlx_array_new_int(37),
        .vec_1elem => raw.mlx_array_new_data(&off_1, &sh_1, 1, raw.MLX_INT32),
        .vec_per_batch => raw.mlx_array_new_data(&off_b, &sh_b, 1, raw.MLX_INT32),
    };
    defer _ = raw.mlx_array_free(offr);
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_fast_rope_dynamic(&yr, xr, dims, traditional, .{ .value = base, .has_value = true }, 1.0, offr, nr, sr) != 0) return error.RawRopeDynFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 4, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(xq);
    const offq = switch (kind) {
        .scalar_0d => qs.mlx.mlx_array_new_int(37),
        .vec_1elem => qs.mlx.mlx_array_new_data(&off_1, &sh_1, 1, .int32),
        .vec_per_batch => qs.mlx.mlx_array_new_data(&off_b, &sh_b, 1, .int32),
    };
    defer _ = qs.mlx.mlx_array_free(offq);
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_fast_rope_dynamic(&yq, xq, dims, traditional, .{ .value = base, .has_value = true }, 1.0, offq, nq, sq) != 0) return error.QsRopeDynFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);

    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchSoftmax(alloc: std.mem.Allocator, label: []const u8, M: c_int, N: c_int, precise: bool, sr: raw.mlx_stream, sq: qs.mlx.mlx_stream, tracker: *OracleTracker, always_print: bool) !void {
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * N));
    defer alloc.free(x_host);
    fillBf16Rand(0xB100 + @as(u64, @intCast(N)), x_host, 3.0);
    const x_sh = [_]c_int{ M, N };

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_softmax_axis(&yr, xr, -1, precise, sr) != 0) return error.RawSoftmaxFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(xq);
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_softmax_axis(&yq, xq, -1, precise, sq) != 0) return error.QsSoftmaxFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchUnaryElem(alloc: std.mem.Allocator, label: []const u8, op: enum { sigmoid, exp, logaddexp }, M: c_int, N: c_int, sr: raw.mlx_stream, sq: qs.mlx.mlx_stream, tracker: *OracleTracker, always_print: bool) !void {
    const len: usize = @intCast(@as(i64, M) * N);
    const x_host = try alloc.alloc(u16, len);
    defer alloc.free(x_host);
    const y_host = try alloc.alloc(u16, len);
    defer alloc.free(y_host);
    fillBf16Rand(@as(u64, 0xC100) + @as(u64, @intFromEnum(op)), x_host, 2.5);
    fillBf16Rand(@as(u64, 0xC200) + @as(u64, @intFromEnum(op)), y_host, 2.5);
    const sh = [_]c_int{ M, N };

    const xr = raw.mlx_array_new_data(x_host.ptr, &sh, 2, raw.MLX_BFLOAT16);
    const yr_in = raw.mlx_array_new_data(y_host.ptr, &sh, 2, raw.MLX_BFLOAT16);
    defer { _ = raw.mlx_array_free(xr); _ = raw.mlx_array_free(yr_in); }
    var or_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(or_a);
    switch (op) {
        .sigmoid => if (raw.mlx_sigmoid(&or_a, xr, sr) != 0) return error.RawSigmoidFailed,
        .exp => if (raw.mlx_exp(&or_a, xr, sr) != 0) return error.RawExpFailed,
        .logaddexp => if (raw.mlx_logaddexp(&or_a, xr, yr_in, sr) != 0) return error.RawLogAddExpFailed,
    }
    const st_out = try readRawBf16(alloc, or_a, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &sh, 2, .bfloat16);
    const yq_in = qs.mlx.mlx_array_new_data(y_host.ptr, &sh, 2, .bfloat16);
    defer { _ = qs.mlx.mlx_array_free(xq); _ = qs.mlx.mlx_array_free(yq_in); }
    var oq_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(oq_a);
    switch (op) {
        .sigmoid => if (qs.mlx.mlx_sigmoid(&oq_a, xq, sq) != 0) return error.QsSigmoidFailed,
        .exp => if (qs.mlx.mlx_exp(&oq_a, xq, sq) != 0) return error.QsExpFailed,
        .logaddexp => if (qs.mlx.mlx_logaddexp(&oq_a, xq, yq_in, sq) != 0) return error.QsLogAddExpFailed,
    }
    const qs_out = try readQsBf16(alloc, oq_a, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchQuantizeAffine(
    alloc: std.mem.Allocator,
    label: []const u8,
    N: c_int,
    K: c_int,
    bits: c_int,
    gs: c_int,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
    defer alloc.free(w_host);
    fillBf16Rand(0xE100 + @as(u64, @intCast(bits)) * 17, w_host, 0.5);
    const w_sh = [_]c_int{ N, K };

    const wr = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr);
    var qvr = raw.mlx_vector_array_new();
    defer _ = raw.mlx_vector_array_free(qvr);
    const nr: raw.mlx_array = .{ .ctx = null };
    if (raw.mlx_quantize(&qvr, wr, .{ .value = gs, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", nr, sr) != 0) return error.RawQuantFailed;
    var wqr = raw.mlx_array_new();
    var scr = raw.mlx_array_new();
    var bir = raw.mlx_array_new();
    defer { _ = raw.mlx_array_free(wqr); _ = raw.mlx_array_free(scr); _ = raw.mlx_array_free(bir); }
    _ = raw.mlx_vector_array_get(&wqr, qvr, 0);
    _ = raw.mlx_vector_array_get(&scr, qvr, 1);
    _ = raw.mlx_vector_array_get(&bir, qvr, 2);
    _ = raw.mlx_array_eval(wqr);
    _ = raw.mlx_array_eval(scr);
    _ = raw.mlx_array_eval(bir);

    const wq_in = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(wq_in);
    var qvq = qs.mlx.mlx_vector_array_new();
    defer _ = qs.mlx.mlx_vector_array_free(qvq);
    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    if (qs.mlx.mlx_quantize(&qvq, wq_in, .{ .value = gs, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", nq, sq) != 0) return error.QsQuantFailed;
    var wqq = qs.mlx.mlx_array_new();
    var scq = qs.mlx.mlx_array_new();
    var biq = qs.mlx.mlx_array_new();
    defer { _ = qs.mlx.mlx_array_free(wqq); _ = qs.mlx.mlx_array_free(scq); _ = qs.mlx.mlx_array_free(biq); }
    _ = qs.mlx.mlx_vector_array_get(&wqq, qvq, 0);
    _ = qs.mlx.mlx_vector_array_get(&scq, qvq, 1);
    _ = qs.mlx.mlx_vector_array_get(&biq, qvq, 2);
    _ = qs.mlx.mlx_synchronize(sq);

    const n_w = raw.mlx_array_size(wqr);
    const rw: [*]const u32 = @as(?[*]const u32, raw.mlx_array_data_uint32(wqr)) orelse return error.RawDataNull;
    const qw: [*]const u32 = @ptrCast(@alignCast(qs.mlx.mlx_array_data_uint32(wqq) orelse return error.QsDataNull));
    var w_diff: usize = 0;
    var first_wi: usize = 0;
    var first_rw: u32 = 0;
    var first_qw: u32 = 0;
    for (0..n_w) |i| {
        if (rw[i] != qw[i]) {
            if (w_diff == 0) {
                first_wi = i;
                first_rw = rw[i];
                first_qw = qw[i];
            }
            w_diff += 1;
        }
    }
    const st_sc = try readRawBf16(alloc, scr, sr);
    defer alloc.free(st_sc);
    const qs_sc = try readQsBf16(alloc, scq, sq);
    defer alloc.free(qs_sc);
    const sc_d = compareBf16Bits(st_sc, qs_sc);
    const st_bi = try readRawBf16(alloc, bir, sr);
    defer alloc.free(st_bi);
    const qs_bi = try readQsBf16(alloc, biq, sq);
    defer alloc.free(qs_bi);
    const bi_d = compareBf16Bits(st_bi, qs_bi);
    const tot_diff = w_diff + sc_d.mismatches + bi_d.mismatches;
    const d_rec: DiffStats = .{
        .mismatches = tot_diff,
        .total = n_w + st_sc.len + st_bi.len,
        .max_ulp = @max(sc_d.max_ulp, @max(bi_d.max_ulp, if (w_diff > 0) @as(u32, 1) else @as(u32, 0))),
        .first_idx = if (w_diff > 0) first_wi else if (sc_d.mismatches > 0) sc_d.first_idx else bi_d.first_idx,
        .first_st_bits = if (w_diff > 0) first_rw else if (sc_d.mismatches > 0) sc_d.first_st_bits else bi_d.first_st_bits,
        .first_qs_bits = if (w_diff > 0) first_qw else if (sc_d.mismatches > 0) sc_d.first_qs_bits else bi_d.first_qs_bits,
    };
    try tracker.reportCustom(label, "quant", d_rec);
    std.debug.print("  [{s}] {s: <44} | w_diff={d}/{d} sc_diff={d} bi_diff={d}\n", .{
        if (tot_diff == 0) "0-ULP" else "DIFF ",
        label,
        w_diff,
        n_w,
        sc_d.mismatches,
        bi_d.mismatches,
    });
}

fn benchConv1dGeneral(
    alloc: std.mem.Allocator,
    label: []const u8,
    B: c_int,
    S: c_int,
    C_in: c_int,
    C_out: c_int,
    KW: c_int,
    stride: c_int,
    padding: c_int,
    dilation: c_int,
    groups: c_int,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const c_per_g: c_int = @divExact(C_in, groups);
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, B) * S * C_in));
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(u16, @intCast(@as(i64, C_out) * KW * c_per_g));
    defer alloc.free(w_host);
    fillBf16Rand(0xFA00 + @as(u64, @intCast(S)) * 17 + @as(u64, @intCast(groups)), x_host, 0.5);
    fillBf16Rand(0xFB00 + @as(u64, @intCast(C_out)) * 13 + @as(u64, @intCast(KW)), w_host, 0.25);
    const x_sh = [_]c_int{ B, S, C_in };
    const w_sh = [_]c_int{ C_out, KW, c_per_g };

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 3, raw.MLX_BFLOAT16);
    const wr = raw.mlx_array_new_data(w_host.ptr, &w_sh, 3, raw.MLX_BFLOAT16);
    defer { _ = raw.mlx_array_free(xr); _ = raw.mlx_array_free(wr); }
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (raw.mlx_conv1d(&yr, xr, wr, stride, padding, dilation, groups, sr) != 0) return error.RawConvFailed;
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 3, .bfloat16);
    const wq = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 3, .bfloat16);
    defer { _ = qs.mlx.mlx_array_free(xq); _ = qs.mlx.mlx_array_free(wq); }
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (qs.mlx.mlx_conv1d(&yq, xq, wq, stride, padding, dilation, groups, sq) != 0) return error.QsConvFailed;
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchReduceMeanSumAxis(
    alloc: std.mem.Allocator,
    label: []const u8,
    M: c_int,
    K: c_int,
    axis: c_int,
    keepdims: bool,
    is_mean: bool,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
    always_print: bool,
) !void {
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * K));
    defer alloc.free(x_host);
    fillBf16Rand(0xFC00 + @as(u64, @intCast(M)) * 13 + @as(u64, @intCast(K)) + @intFromBool(is_mean), x_host, 1.5);
    const sh = [_]c_int{ M, K };

    const xr = raw.mlx_array_new_data(x_host.ptr, &sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    var yr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(yr);
    if (is_mean) {
        if (raw.mlx_mean_axis(&yr, xr, axis, keepdims, sr) != 0) return error.RawMeanFailed;
    } else {
        if (raw.mlx_sum_axis(&yr, xr, axis, keepdims, sr) != 0) return error.RawSumFailed;
    }
    const st_out = try readRawBf16(alloc, yr, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &sh, 2, .bfloat16);
    defer _ = qs.mlx.mlx_array_free(xq);
    var yq = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(yq);
    if (is_mean) {
        if (qs.mlx.mlx_mean_axis(&yq, xq, axis, keepdims, sq) != 0) return error.QsMeanFailed;
    } else {
        if (qs.mlx.mlx_sum_axis(&yq, xq, axis, keepdims, sq) != 0) return error.QsSumFailed;
    }
    const qs_out = try readQsBf16(alloc, yq, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

fn benchMoreElem(alloc: std.mem.Allocator, label: []const u8, op: enum { add, mul, div, rsqrt, sqrt, silu }, M: c_int, N: c_int, sr: raw.mlx_stream, sq: qs.mlx.mlx_stream, tracker: *OracleTracker, always_print: bool) !void {
    const len: usize = @intCast(@as(i64, M) * N);
    const x_host = try alloc.alloc(u16, len);
    defer alloc.free(x_host);
    const y_host = try alloc.alloc(u16, len);
    defer alloc.free(y_host);
    fillBf16Rand(@as(u64, 0xFD00) + @as(u64, @intFromEnum(op)), x_host, 2.0);
    fillBf16Rand(@as(u64, 0xFE00) + @as(u64, @intFromEnum(op)), y_host, 2.0);
    if (op == .rsqrt or op == .sqrt) {
        for (x_host) |*v| v.* = qs.f32ToBf16(@abs(qs.bf16ToF32(v.*)) + 0.05);
    }
    if (op == .div) {
        for (y_host) |*v| v.* = qs.f32ToBf16(if (qs.bf16ToF32(v.*) >= 0) @abs(qs.bf16ToF32(v.*)) + 0.1 else -@abs(qs.bf16ToF32(v.*)) - 0.1);
    }
    const sh = [_]c_int{ M, N };

    const xr = raw.mlx_array_new_data(x_host.ptr, &sh, 2, raw.MLX_BFLOAT16);
    const yr_in = raw.mlx_array_new_data(y_host.ptr, &sh, 2, raw.MLX_BFLOAT16);
    defer { _ = raw.mlx_array_free(xr); _ = raw.mlx_array_free(yr_in); }
    var or_a = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(or_a);
    switch (op) {
        .add => if (raw.mlx_add(&or_a, xr, yr_in, sr) != 0) return error.RawFailed,
        .mul => if (raw.mlx_multiply(&or_a, xr, yr_in, sr) != 0) return error.RawFailed,
        .div => if (raw.mlx_divide(&or_a, xr, yr_in, sr) != 0) return error.RawFailed,
        .rsqrt => if (raw.mlx_rsqrt(&or_a, xr, sr) != 0) return error.RawFailed,
        .sqrt => if (raw.mlx_sqrt(&or_a, xr, sr) != 0) return error.RawFailed,
        .silu => {
            var sg = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(sg);
            if (raw.mlx_sigmoid(&sg, xr, sr) != 0) return error.RawFailed;
            if (raw.mlx_multiply(&or_a, xr, sg, sr) != 0) return error.RawFailed;
        },
    }
    const st_out = try readRawBf16(alloc, or_a, sr);
    defer alloc.free(st_out);

    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &sh, 2, .bfloat16);
    const yq_in = qs.mlx.mlx_array_new_data(y_host.ptr, &sh, 2, .bfloat16);
    defer { _ = qs.mlx.mlx_array_free(xq); _ = qs.mlx.mlx_array_free(yq_in); }
    var oq_a = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(oq_a);
    switch (op) {
        .add => if (qs.mlx.mlx_add(&oq_a, xq, yq_in, sq) != 0) return error.QsFailed,
        .mul => if (qs.mlx.mlx_multiply(&oq_a, xq, yq_in, sq) != 0) return error.QsFailed,
        .div => if (qs.mlx.mlx_divide(&oq_a, xq, yq_in, sq) != 0) return error.QsFailed,
        .rsqrt => if (qs.mlx.mlx_rsqrt(&oq_a, xq, sq) != 0) return error.QsFailed,
        .sqrt => if (qs.mlx.mlx_sqrt(&oq_a, xq, sq) != 0) return error.QsFailed,
        .silu => {
            var sg = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(sg);
            if (qs.mlx.mlx_sigmoid(&sg, xq, sq) != 0) return error.QsFailed;
            if (qs.mlx.mlx_multiply(&oq_a, xq, sg, sq) != 0) return error.QsFailed;
        },
    }
    const qs_out = try readQsBf16(alloc, oq_a, sq);
    defer alloc.free(qs_out);
    try tracker.reportBf16(label, compareBf16Bits(st_out, qs_out), 0.0, 0.0, always_print);
}

/// Tests `mlx_equal`, `mlx_less`, `mlx_greater` on `int64` & `uint64` with values exceeding `2^32` (Auditor A P0-8).
fn benchInt64Uint64Compares(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    // Pairs that share identical low 32 bits, differ only in upper 32 bits, differ by 1 above 2^32,
    // plus min/max/negative boundaries!
    const i64_a = [_]i64{
        0,
        @as(i64, 1) << 32,
        (@as(i64, 1) << 32) + 7,
        (@as(i64, 1) << 32) + 7,
        (@as(i64, 5) << 32) + 99,
        -(@as(i64, 1) << 32),
        -(@as(i64, 3) << 33) - 1,
        (@as(i64, 1) << 53) + 1,
        (@as(i64, 1) << 53) + 2,
        std.math.maxInt(i64),
        std.math.minInt(i64),
        std.math.maxInt(i64) - 1,
        (@as(i64, 1) << 40) + 12345,
        -(@as(i64, 1) << 40) - 12345,
        0x7FFF_FFFF_0000_0001,
        -0x0000_0001_0000_0000,
    };
    const i64_b = [_]i64{
        @as(i64, 1) << 32, // same low 32 bits as 0!
        (@as(i64, 2) << 32), // same low 32 bits as 1<<32!
        (@as(i64, 1) << 32) + 7, // equal
        (@as(i64, 2) << 32) + 7, // same low 32 bits, higher upper 32!
        (@as(i64, 4) << 32) + 99, // same low 32 bits, lower upper 32!
        0, // same low 32 bits as -(1<<32)!
        -(@as(i64, 3) << 33) - 2,
        (@as(i64, 1) << 53) + 2, // beyond f64/f32 mantissa precision!
        (@as(i64, 1) << 53) + 2,
        std.math.maxInt(i64),
        std.math.minInt(i64) + 1,
        std.math.maxInt(i64),
        (@as(i64, 1) << 40) + 12345,
        -(@as(i64, 1) << 40) - 12344,
        0x0000_0000_0000_0001, // same low 32 bits!
        0x0000_0000_0000_0000, // same low 32 bits!
    };

    const u64_a = [_]u64{
        0,
        @as(u64, 1) << 32,
        (@as(u64, 1) << 32) + 7,
        (@as(u64, 1) << 32) + 7,
        (@as(u64, 5) << 32) + 99,
        (@as(u64, 1) << 63),
        (@as(u64, 1) << 63) + 1,
        (@as(u64, 1) << 53) + 1,
        (@as(u64, 1) << 53) + 2,
        std.math.maxInt(u64),
        std.math.maxInt(u64) - 1,
        0xFFFF_FFFF_0000_0001,
        0x8000_0000_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
        (@as(u64, 9) << 48) + 42,
        (@as(u64, 9) << 48) + 42,
    };
    const u64_b = [_]u64{
        @as(u64, 1) << 32,
        @as(u64, 2) << 32,
        (@as(u64, 1) << 32) + 7,
        (@as(u64, 2) << 32) + 7,
        (@as(u64, 4) << 32) + 99,
        0, // signed vs unsigned bit-63 trap!
        (@as(u64, 1) << 63),
        (@as(u64, 1) << 53) + 2,
        (@as(u64, 1) << 53) + 2,
        std.math.maxInt(u64),
        std.math.maxInt(u64),
        0x0000_0000_0000_0001,
        0x7FFF_FFFF_FFFF_FFFF, // unsigned > signed max!
        0x8000_0000_0000_0000,
        (@as(u64, 9) << 48) + 43,
        (@as(u64, 9) << 48) + 42,
    };

    const sh = [_]c_int{@intCast(i64_a.len)};
    const cmp_ops = [_]struct { name: []const u8, kind: u8 }{
        .{ .name = "equal", .kind = 0 },
        .{ .name = "less", .kind = 1 },
        .{ .name = "greater", .kind = 2 },
    };

    // int64
    const iar = raw.mlx_array_new_data(&i64_a, &sh, 1, raw.MLX_INT64);
    const ibr = raw.mlx_array_new_data(&i64_b, &sh, 1, raw.MLX_INT64);
    defer { _ = raw.mlx_array_free(iar); _ = raw.mlx_array_free(ibr); }
    const iaq = qs.mlx.mlx_array_new_data(&i64_a, &sh, 1, .int64);
    const ibq = qs.mlx.mlx_array_new_data(&i64_b, &sh, 1, .int64);
    defer { _ = qs.mlx.mlx_array_free(iaq); _ = qs.mlx.mlx_array_free(ibq); }

    for (cmp_ops) |cop| {
        var yr = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(yr);
        var yq = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(yq);
        switch (cop.kind) {
            0 => {
                if (raw.mlx_equal(&yr, iar, ibr, sr) != 0) return error.RawCmpFailed;
                if (qs.mlx.mlx_equal(&yq, iaq, ibq, sq) != 0) return error.QsCmpFailed;
            },
            1 => {
                if (raw.mlx_less(&yr, iar, ibr, sr) != 0) return error.RawCmpFailed;
                if (qs.mlx.mlx_less(&yq, iaq, ibq, sq) != 0) return error.QsCmpFailed;
            },
            else => {
                if (raw.mlx_greater(&yr, iar, ibr, sr) != 0) return error.RawCmpFailed;
                if (qs.mlx.mlx_greater(&yq, iaq, ibq, sq) != 0) return error.QsCmpFailed;
            },
        }
        const st_b = try readRawBool(alloc, yr, sr);
        defer alloc.free(st_b);
        const qs_b = try readQsBool(alloc, yq, sq);
        defer alloc.free(qs_b);
        var lbuf: [64]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&lbuf, "Cmp int64 (>2^32) mlx_{s}", .{cop.name});
        try tracker.reportBool(lbl, compareBoolBits(st_b, qs_b), true);
    }

    // uint64
    const uar = raw.mlx_array_new_data(&u64_a, &sh, 1, raw.MLX_UINT64);
    const ubr = raw.mlx_array_new_data(&u64_b, &sh, 1, raw.MLX_UINT64);
    defer { _ = raw.mlx_array_free(uar); _ = raw.mlx_array_free(ubr); }
    const uaq = qs.mlx.mlx_array_new_data(&u64_a, &sh, 1, .uint64);
    const ubq = qs.mlx.mlx_array_new_data(&u64_b, &sh, 1, .uint64);
    defer { _ = qs.mlx.mlx_array_free(uaq); _ = qs.mlx.mlx_array_free(ubq); }

    for (cmp_ops) |cop| {
        var yr = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(yr);
        var yq = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(yq);
        switch (cop.kind) {
            0 => {
                if (raw.mlx_equal(&yr, uar, ubr, sr) != 0) return error.RawCmpFailed;
                if (qs.mlx.mlx_equal(&yq, uaq, ubq, sq) != 0) return error.QsCmpFailed;
            },
            1 => {
                if (raw.mlx_less(&yr, uar, ubr, sr) != 0) return error.RawCmpFailed;
                if (qs.mlx.mlx_less(&yq, uaq, ubq, sq) != 0) return error.QsCmpFailed;
            },
            else => {
                if (raw.mlx_greater(&yr, uar, ubr, sr) != 0) return error.RawCmpFailed;
                if (qs.mlx.mlx_greater(&yq, uaq, ubq, sq) != 0) return error.QsCmpFailed;
            },
        }
        const st_b = try readRawBool(alloc, yr, sr);
        defer alloc.free(st_b);
        const qs_b = try readQsBool(alloc, yq, sq);
        defer alloc.free(qs_b);
        var lbuf: [64]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&lbuf, "Cmp uint64 (>2^32) mlx_{s}", .{cop.name});
        try tracker.reportBool(lbl, compareBoolBits(st_b, qs_b), true);
    }

    tracker.printGroupSummary("Int64/UInt64 (>2^32) comparisons", start_t, start_f);
}

/// Edge FP values (+0.0, -0.0, subnormals, -inf, large magnitudes) in softmax, rms_norm, logaddexp, matmul.
fn benchEdgeFpValues(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    // 1. Edge Softmax: rows with +0.0, -0.0, subnormals, -inf masked logits, large magnitudes
    {
        const M: c_int = 4;
        const N: c_int = 64;
        const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * N));
        defer alloc.free(x_host);
        const palette = [_]u16{
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // +min_subnormal
            0x8001, // -min_subnormal
            0x007F, // +max_subnormal
            0x807F, // -max_subnormal
            0x0080, // +min_normal
            0x3F80, // +1.0
            0xBF80, // -1.0
            0xFF80, // -inf
            0x42A0, // +80.0
            0xC2A0, // -80.0
            0x6000, // large +
            0xE000, // large -
            0xFF7F, // bf16 min (-3.3895e38)
            0x4000, // +2.0
        };
        for (0..@as(usize, @intCast(M))) |r| {
            for (0..@as(usize, @intCast(N))) |c| {
                const v = palette[(r * 7 + c) % palette.len];
                // Row 0: normal + subnormals + -inf; Row 1: all zeros/subnormals; Row 2: large + -inf; Row 3: mixed
                x_host[r * @as(usize, @intCast(N)) + c] = switch (r) {
                    0 => if (c % 3 == 0) 0xFF80 else palette[c % 10],
                    1 => if (c % 2 == 0) 0x0000 else if (c % 4 == 1) 0x8000 else 0x0001,
                    2 => if (c == 0) 0x6000 else if (c % 2 == 0) 0xFF80 else 0xC2A0,
                    else => v,
                };
            }
        }
        const sh = [_]c_int{ M, N };
        for ([_]bool{ true, false }) |prec| {
            const xr = raw.mlx_array_new_data(x_host.ptr, &sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(xr);
            var yr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(yr);
            if (raw.mlx_softmax_axis(&yr, xr, -1, prec, sr) != 0) return error.RawSoftmaxFailed;
            const st_out = try readRawBf16(alloc, yr, sr);
            defer alloc.free(st_out);

            const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(xq);
            var yq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(yq);
            if (qs.mlx.mlx_softmax_axis(&yq, xq, -1, prec, sq) != 0) return error.QsSoftmaxFailed;
            const qs_out = try readQsBf16(alloc, yq, sq);
            defer alloc.free(qs_out);

            var lbuf: [64]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbuf, "EdgeFP Softmax precise={}", .{prec});
            try tracker.reportBf16(lbl, compareBf16Bits(st_out, qs_out), 0.0, 0.0, true);
        }
    }

    // 2. Edge RMSNorm: +0.0/-0.0 row, subnormal row, large magnitude row (within f32 square range)
    {
        const M: c_int = 4;
        const D: c_int = 128;
        const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * D));
        defer alloc.free(x_host);
        const w_host = try alloc.alloc(u16, @intCast(D));
        defer alloc.free(w_host);
        for (0..@as(usize, @intCast(D))) |c| {
            w_host[c] = if (c % 5 == 0) 0x3F80 else if (c % 5 == 1) 0xBF80 else if (c % 5 == 2) 0x0000 else if (c % 5 == 3) 0x8000 else 0x007F;
            x_host[0 * @as(usize, @intCast(D)) + c] = if (c % 2 == 0) 0x0000 else 0x8000;
            x_host[1 * @as(usize, @intCast(D)) + c] = if (c % 3 == 0) 0x0001 else if (c % 3 == 1) 0x8001 else 0x007F;
            x_host[2 * @as(usize, @intCast(D)) + c] = if (c % 2 == 0) 0x5015 else 0xD015; // ~ +/- 1e10 (sq = 1e20 < f32 max)
            x_host[3 * @as(usize, @intCast(D)) + c] = if (c % 4 == 0) 0x5D6B else if (c % 4 == 1) 0x0001 else if (c % 4 == 2) 0x8000 else 0x3F80;
        }
        const x_sh = [_]c_int{ M, D };
        const w_sh = [_]c_int{D};

        const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
        const wr = raw.mlx_array_new_data(w_host.ptr, &w_sh, 1, raw.MLX_BFLOAT16);
        defer { _ = raw.mlx_array_free(xr); _ = raw.mlx_array_free(wr); }
        var yr = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(yr);
        if (raw.mlx_fast_rms_norm(&yr, xr, wr, 1e-6, sr) != 0) return error.RawRmsFailed;
        const st_out = try readRawBf16(alloc, yr, sr);
        defer alloc.free(st_out);

        const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
        const wq = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 1, .bfloat16);
        defer { _ = qs.mlx.mlx_array_free(xq); _ = qs.mlx.mlx_array_free(wq); }
        var yq = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(yq);
        if (qs.mlx.mlx_fast_rms_norm(&yq, xq, wq, 1e-6, sq) != 0) return error.QsRmsFailed;
        const qs_out = try readQsBf16(alloc, yq, sq);
        defer alloc.free(qs_out);
        try tracker.reportBf16("EdgeFP RMSNorm BF16 (0/subnorm/large)", compareBf16Bits(st_out, qs_out), 0.0, 0.0, true);
    }

    // 3. Edge LogAddExp: pairs of (+0, -0, subnormal, -inf, large)
    {
        const vals = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x3F80, 0xBF80, 0xFF80, 0x42A0, 0xC2A0, 0x6000, 0xE000 };
        const n_pairs: usize = vals.len * vals.len;
        const a_host = try alloc.alloc(u16, n_pairs);
        defer alloc.free(a_host);
        const b_host = try alloc.alloc(u16, n_pairs);
        defer alloc.free(b_host);
        for (vals, 0..) |va, i| {
            for (vals, 0..) |vb, j| {
                a_host[i * vals.len + j] = va;
                b_host[i * vals.len + j] = vb;
            }
        }
        const sh = [_]c_int{@intCast(n_pairs)};
        const ar = raw.mlx_array_new_data(a_host.ptr, &sh, 1, raw.MLX_BFLOAT16);
        const br = raw.mlx_array_new_data(b_host.ptr, &sh, 1, raw.MLX_BFLOAT16);
        defer { _ = raw.mlx_array_free(ar); _ = raw.mlx_array_free(br); }
        var yr = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(yr);
        if (raw.mlx_logaddexp(&yr, ar, br, sr) != 0) return error.RawLogAddExpFailed;
        const st_out = try readRawBf16(alloc, yr, sr);
        defer alloc.free(st_out);

        const aq = qs.mlx.mlx_array_new_data(a_host.ptr, &sh, 1, .bfloat16);
        const bq = qs.mlx.mlx_array_new_data(b_host.ptr, &sh, 1, .bfloat16);
        defer { _ = qs.mlx.mlx_array_free(aq); _ = qs.mlx.mlx_array_free(bq); }
        var yq = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(yq);
        if (qs.mlx.mlx_logaddexp(&yq, aq, bq, sq) != 0) return error.QsLogAddExpFailed;
        const qs_out = try readQsBf16(alloc, yq, sq);
        defer alloc.free(qs_out);
        try tracker.reportBf16("EdgeFP LogAddExp (0/subnorm/-inf/large)", compareBf16Bits(st_out, qs_out), 0.0, 0.0, true);
    }

    // 4. Edge Matmul (NN + NT): +0.0, -0.0, subnormals, normal, large magnitudes
    {
        const M: c_int = 8;
        const N: c_int = 32;
        const K: c_int = 64;
        const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * K));
        defer alloc.free(x_host);
        const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
        defer alloc.free(w_host);
        const edge_v = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x3F80, 0xBF80, 0x4800, 0xC800 };
        for (x_host, 0..) |*v, i| v.* = edge_v[(i * 3 + i / 17) % edge_v.len];
        for (w_host, 0..) |*v, i| v.* = edge_v[(i * 5 + 1) % edge_v.len];

        const x_sh = [_]c_int{ M, K };
        for ([_]bool{ false, true }) |tb| {
            const w_sh = if (tb) [_]c_int{ N, K } else [_]c_int{ K, N };
            const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(xr);
            const wr0 = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
            defer _ = raw.mlx_array_free(wr0);
            var wr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(wr);
            if (tb) {
                if (raw.mlx_transpose(&wr, wr0, sr) != 0) return error.RawTransposeFailed;
            } else {
                if (raw.mlx_array_set(&wr, wr0) != 0) return error.RawSetFailed;
            }
            var yr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(yr);
            if (raw.mlx_matmul(&yr, xr, wr, sr) != 0) return error.RawMatmulFailed;
            const st_out = try readRawBf16(alloc, yr, sr);
            defer alloc.free(st_out);

            const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(xq);
            const wq0 = qs.mlx.mlx_array_new_data(w_host.ptr, &w_sh, 2, .bfloat16);
            defer _ = qs.mlx.mlx_array_free(wq0);
            var wq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(wq);
            if (tb) {
                if (qs.mlx.mlx_transpose(&wq, wq0, sq) != 0) return error.QsTransposeFailed;
            } else {
                if (qs.mlx.mlx_array_set(&wq, wq0) != 0) return error.QsSetFailed;
            }
            var yq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(yq);
            if (qs.mlx.mlx_matmul(&yq, xq, wq, sq) != 0) return error.QsMatmulFailed;
            const qs_out = try readQsBf16(alloc, yq, sq);
            defer alloc.free(qs_out);

            try tracker.reportBf16(
                if (tb) "EdgeFP Matmul-NT (0/subnorm/large)" else "EdgeFP Matmul-NN (0/subnorm/large)",
                compareBf16Bits(st_out, qs_out),
                0.0,
                0.0,
                true,
            );
        }
    }

    tracker.printGroupSummary("Edge FP (+0/-0/subnormal/-inf/large)", start_t, start_f);
}

/// Tests non-zero `byte_offset` `mlx_slice` + `mlx_contiguous(allow_col_major=true/false)`
/// + negative-step empty & non-empty slices.
fn benchSliceAndContiguous(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    // 1. 2D non-zero byte_offset slice + mlx_contiguous(allow_col_major=false/true)
    {
        const H: c_int = 16;
        const W: c_int = 64;
        const host = try alloc.alloc(u16, @intCast(@as(i64, H) * W));
        defer alloc.free(host);
        fillBf16Rand(0xE501, host, 1.0);
        const sh2 = [_]c_int{ H, W };

        const ar = raw.mlx_array_new_data(host.ptr, &sh2, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(ar);
        const aq = qs.mlx.mlx_array_new_data(host.ptr, &sh2, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(aq);

        const SliceCase = struct {
            name: []const u8,
            transpose_first: bool,
            start: [2]c_int,
            stop: [2]c_int,
            step: [2]c_int,
            allow_cm: bool,
        };
        const cases = [_]SliceCase{
            .{ .name = "Slice2D off + contig(cm=0)", .transpose_first = false, .start = .{ 3, 5 }, .stop = .{ 11, 53 }, .step = .{ 1, 1 }, .allow_cm = false },
            .{ .name = "Slice2D off + contig(cm=1)", .transpose_first = false, .start = .{ 3, 5 }, .stop = .{ 11, 53 }, .step = .{ 1, 1 }, .allow_cm = true },
            .{ .name = "Slice2D strided + contig(cm=0)", .transpose_first = false, .start = .{ 1, 3 }, .stop = .{ 15, 61 }, .step = .{ 2, 3 }, .allow_cm = false },
            .{ .name = "Slice2D trans+off + contig(cm=1)", .transpose_first = true, .start = .{ 5, 3 }, .stop = .{ 53, 11 }, .step = .{ 1, 1 }, .allow_cm = true },
            .{ .name = "Slice2D trans+off + contig(cm=0)", .transpose_first = true, .start = .{ 5, 3 }, .stop = .{ 53, 11 }, .step = .{ 1, 1 }, .allow_cm = false },
        };

        for (cases) |sc| {
            var base_r = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(base_r);
            var base_q = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(base_q);
            if (sc.transpose_first) {
                if (raw.mlx_transpose(&base_r, ar, sr) != 0) return error.RawTransposeFailed;
                if (qs.mlx.mlx_transpose(&base_q, aq, sq) != 0) return error.QsTransposeFailed;
            } else {
                if (raw.mlx_array_set(&base_r, ar) != 0) return error.RawSetFailed;
                if (qs.mlx.mlx_array_set(&base_q, aq) != 0) return error.QsSetFailed;
            }

            var sl_r = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(sl_r);
            if (raw.mlx_slice(&sl_r, base_r, &sc.start, 2, &sc.stop, 2, &sc.step, 2, sr) != 0) return error.RawSliceFailed;
            var ct_r = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(ct_r);
            if (raw.mlx_contiguous(&ct_r, sl_r, sc.allow_cm, sr) != 0) return error.RawContiguousFailed;
            const st_out = try readRawBf16(alloc, ct_r, sr);
            defer alloc.free(st_out);

            var sl_q = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(sl_q);
            if (qs.mlx.mlx_slice(&sl_q, base_q, &sc.start, 2, &sc.stop, 2, &sc.step, 2, sq) != 0) return error.QsSliceFailed;
            var ct_q = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(ct_q);
            if (qs.mlx.mlx_contiguous(&ct_q, sl_q, sc.allow_cm, sq) != 0) return error.QsContiguousFailed;
            const qs_out = try readQsBf16(alloc, ct_q, sq);
            defer alloc.free(qs_out);

            try tracker.reportBf16(sc.name, compareBf16Bits(st_out, qs_out), 0.0, 0.0, true);
        }
    }

    // 2. Negative-step slices: empty (including out-of-bounds negative start!) and non-empty reverse
    {
        const N1: c_int = 16;
        var host1: [16]u16 = undefined;
        fillBf16Rand(0xE502, &host1, 1.0);
        const sh1 = [_]c_int{N1};
        const a1r = raw.mlx_array_new_data(&host1, &sh1, 1, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(a1r);
        const a1q = qs.mlx.mlx_array_new_data(&host1, &sh1, 1, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(a1q);

        const Neg1Case = struct {
            name: []const u8,
            start: c_int,
            stop: c_int,
            step: c_int,
        };
        const neg1_cases = [_]Neg1Case{
            .{ .name = "Slice1D neg-step empty [2:5:-1]", .start = 2, .stop = 5, .step = -1 },
            .{ .name = "Slice1D neg-step empty [0:0:-1]", .start = 0, .stop = 0, .step = -1 },
            .{ .name = "Slice1D neg-step empty [-20:-25:-1]", .start = -20, .stop = -25, .step = -1 },
            .{ .name = "Slice1D neg-step rev [13:2:-2]", .start = 13, .stop = 2, .step = -2 },
            .{ .name = "Slice1D neg-step full [15:-100:-1]", .start = 15, .stop = -100, .step = -1 },
        };

        for (neg1_cases) |nc| {
            const st_arr = [_]c_int{nc.start};
            const sp_arr = [_]c_int{nc.stop};
            const sr_arr = [_]c_int{nc.step};

            var yr = raw.mlx_array_new();
            defer _ = raw.mlx_array_free(yr);
            if (raw.mlx_slice(&yr, a1r, &st_arr, 1, &sp_arr, 1, &sr_arr, 1, sr) != 0) return error.RawSliceFailed;
            const st_out = try readRawBf16(alloc, yr, sr);
            defer alloc.free(st_out);

            var yq = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(yq);
            const qs_rc = qs.mlx.mlx_slice(&yq, a1q, &st_arr, 1, &sp_arr, 1, &sr_arr, 1, sq);
            if (qs_rc != 0) {
                const fail_d: DiffStats = .{
                    .mismatches = 1,
                    .total = 1,
                    .max_ulp = 1,
                    .first_st_bits = 0,
                    .first_qs_bits = @bitCast(@as(i64, qs_rc)),
                };
                try tracker.reportBf16(nc.name, fail_d, 0.0, 0.0, true);
                continue;
            }
            const qs_out = try readQsBf16(alloc, yq, sq);
            defer alloc.free(qs_out);

            const rnd_r = raw.mlx_array_ndim(yr);
            const rnd_q = qs.mlx.mlx_array_ndim(yq);
            const rsh_ptr: [*]const c_int = @as(?[*]const c_int, raw.mlx_array_shape(yr)) orelse return error.RawDataNull;
            const qsh_ptr = qs.mlx.mlx_array_shape(yq);
            var sbuf: [80]u8 = undefined;
            const slbl = try std.fmt.bufPrint(&sbuf, "{s} (shape)", .{nc.name});
            try tracker.reportShape(slbl, rsh_ptr[0..rnd_r], qsh_ptr[0..rnd_q], false);
            try tracker.reportBf16(nc.name, compareBf16Bits(st_out, qs_out), 0.0, 0.0, true);
        }

        // 2D negative-step empty slice
        var host2: [8 * 16]u16 = undefined;
        fillBf16Rand(0xE503, &host2, 1.0);
        const sh2 = [_]c_int{ 8, 16 };
        const a2r = raw.mlx_array_new_data(&host2, &sh2, 2, raw.MLX_BFLOAT16);
        defer _ = raw.mlx_array_free(a2r);
        const a2q = qs.mlx.mlx_array_new_data(&host2, &sh2, 2, .bfloat16);
        defer _ = qs.mlx.mlx_array_free(a2q);
        const lo2 = [_]c_int{ 1, 0 };
        const hi2 = [_]c_int{ 4, 8 };
        const st2 = [_]c_int{ -1, 1 };

        var y2r = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(y2r);
        if (raw.mlx_slice(&y2r, a2r, &lo2, 2, &hi2, 2, &st2, 2, sr) != 0) return error.RawSliceFailed;
        const st2_out = try readRawBf16(alloc, y2r, sr);
        defer alloc.free(st2_out);

        var y2q = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(y2q);
        const qs2_rc = qs.mlx.mlx_slice(&y2q, a2q, &lo2, 2, &hi2, 2, &st2, 2, sq);
        if (qs2_rc != 0) {
            try tracker.reportBf16("Slice2D neg-step empty [1:4:-1, 0:8:1]", .{
                .mismatches = 1,
                .total = 1,
                .max_ulp = 1,
                .first_st_bits = 0,
                .first_qs_bits = @bitCast(@as(i64, qs2_rc)),
            }, 0.0, 0.0, true);
        } else {
            const qs2_out = try readQsBf16(alloc, y2q, sq);
            defer alloc.free(qs2_out);
            const nd2_r = raw.mlx_array_ndim(y2r);
            const nd2_q = qs.mlx.mlx_array_ndim(y2q);
            const rsh2: [*]const c_int = @as(?[*]const c_int, raw.mlx_array_shape(y2r)) orelse return error.RawDataNull;
            const qsh2 = qs.mlx.mlx_array_shape(y2q);
            try tracker.reportShape("Slice2D neg-step empty (shape)", rsh2[0..nd2_r], qsh2[0..nd2_q], false);
            try tracker.reportBf16("Slice2D neg-step empty [1:4:-1, 0:8:1]", compareBf16Bits(st2_out, qs2_out), 0.0, 0.0, true);
        }
    }

    tracker.printGroupSummary("Slice byte_offset / contig / neg-step", start_t, start_f);
}

// ── Section 6: NativeGraph Replay vs Eager vs Stock libmlx Equivalence ───────

fn runMiniBlockRaw(
    x: raw.mlx_array,
    k_in: raw.mlx_array,
    v_in: raw.mlx_array,
    rms_w: raw.mlx_array,
    q4_w: raw.mlx_array,
    q4_sc: raw.mlx_array,
    q4_bi: raw.mlx_array,
    gate_w: raw.mlx_array,
    sr: raw.mlx_stream,
) !raw.mlx_array {
    const M: c_int = 26;
    const D_hid: c_int = 2048;
    const HQ: c_int = 8;
    const HD: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    var h_norm = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(h_norm);
    if (raw.mlx_fast_rms_norm(&h_norm, x, rms_w, 1e-6, sr) != 0) return error.RawRmsFailed;

    var h_q4 = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(h_q4);
    if (raw.mlx_quantized_matmul(&h_q4, h_norm, q4_w, q4_sc, q4_bi, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;

    var g_raw = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(g_raw);
    if (raw.mlx_matmul(&g_raw, h_norm, gate_w, sr) != 0) return error.RawMatmulFailed;

    var g_sig = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(g_sig);
    if (raw.mlx_sigmoid(&g_sig, g_raw, sr) != 0) return error.RawSigmoidFailed;

    const sh_4d_t = [_]c_int{ 1, M, HQ, HD };
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var q_4dt = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(q_4dt);
    if (raw.mlx_reshape(&q_4dt, h_q4, &sh_4d_t, 4, sr) != 0) return error.RawReshapeFailed;

    var q_4d = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(q_4d);
    if (raw.mlx_transpose_axes(&q_4d, q_4dt, &perm, 4, sr) != 0) return error.RawTransposeFailed;

    const nr: raw.mlx_array = .{ .ctx = null };
    var attn_4d = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(attn_4d);
    if (raw.mlx_fast_scaled_dot_product_attention(&attn_4d, q_4d, k_in, v_in, scale, "causal", nr, nr, false, sr) != 0) return error.RawSdpaFailed;

    var attn_t = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(attn_t);
    if (raw.mlx_transpose_axes(&attn_t, attn_4d, &perm, 4, sr) != 0) return error.RawTransposeFailed;

    const sh_2d = [_]c_int{ M, D_hid };
    var attn_2d = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(attn_2d);
    if (raw.mlx_reshape(&attn_2d, attn_t, &sh_2d, 2, sr) != 0) return error.RawReshapeFailed;

    var gated = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(gated);
    if (raw.mlx_multiply(&gated, attn_2d, g_sig, sr) != 0) return error.RawMulFailed;

    var out = raw.mlx_array_new();
    errdefer _ = raw.mlx_array_free(out);
    if (raw.mlx_add(&out, x, gated, sr) != 0) return error.RawAddFailed;
    return out;
}

fn runMiniBlockQs(
    x: qs.mlx.mlx_array,
    k_in: qs.mlx.mlx_array,
    v_in: qs.mlx.mlx_array,
    rms_w: qs.mlx.mlx_array,
    q4_w: qs.mlx.mlx_array,
    q4_sc: qs.mlx.mlx_array,
    q4_bi: qs.mlx.mlx_array,
    gate_w: qs.mlx.mlx_array,
    sq: qs.mlx.mlx_stream,
) !qs.mlx.mlx_array {
    const M: c_int = 26;
    const D_hid: c_int = 2048;
    const HQ: c_int = 8;
    const HD: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    var h_norm = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(h_norm);
    if (qs.mlx.mlx_fast_rms_norm(&h_norm, x, rms_w, 1e-6, sq) != 0) return error.QsRmsFailed;

    var h_q4 = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(h_q4);
    if (qs.mlx.mlx_quantized_matmul(&h_q4, h_norm, q4_w, q4_sc, q4_bi, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;

    var g_raw = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(g_raw);
    if (qs.mlx.mlx_matmul(&g_raw, h_norm, gate_w, sq) != 0) return error.QsMatmulFailed;

    var g_sig = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(g_sig);
    if (qs.mlx.mlx_sigmoid(&g_sig, g_raw, sq) != 0) return error.QsSigmoidFailed;

    const sh_4d_t = [_]c_int{ 1, M, HQ, HD };
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var q_4dt = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(q_4dt);
    if (qs.mlx.mlx_reshape(&q_4dt, h_q4, &sh_4d_t, 4, sq) != 0) return error.QsReshapeFailed;

    var q_4d = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(q_4d);
    if (qs.mlx.mlx_transpose_axes(&q_4d, q_4dt, &perm, 4, sq) != 0) return error.QsTransposeFailed;

    const nq: qs.mlx.mlx_array = .{ .ctx = null };
    var attn_4d = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(attn_4d);
    if (qs.mlx.mlx_fast_scaled_dot_product_attention(&attn_4d, q_4d, k_in, v_in, scale, "causal", nq, nq, false, sq) != 0) return error.QsSdpaFailed;

    var attn_t = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(attn_t);
    if (qs.mlx.mlx_transpose_axes(&attn_t, attn_4d, &perm, 4, sq) != 0) return error.QsTransposeFailed;

    const sh_2d = [_]c_int{ M, D_hid };
    var attn_2d = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(attn_2d);
    if (qs.mlx.mlx_reshape(&attn_2d, attn_t, &sh_2d, 2, sq) != 0) return error.QsReshapeFailed;

    var gated = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(gated);
    if (qs.mlx.mlx_multiply(&gated, attn_2d, g_sig, sq) != 0) return error.QsMulFailed;

    var out = qs.mlx.mlx_array_new();
    errdefer _ = qs.mlx.mlx_array_free(out);
    if (qs.mlx.mlx_add(&out, x, gated, sq) != 0) return error.QsAddFailed;
    return out;
}

/// Multi-op mini-block (RMSNorm + Q4-G64 M=26 split-K + BF16 N=1 gate + batched SDPA + residual add)
/// via Eager Quicksilver AND NativeGraph Replay (replayed twice back-to-back with an interleaved
/// eager Q4-G64 M=26 split-K op between replay 1 and replay 2 — directly testing Lean #1 & #2!).
fn benchNativeGraphEquivalence(
    alloc: std.mem.Allocator,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
    tracker: *OracleTracker,
) !void {
    const start_t = tracker.total_cases;
    const start_f = tracker.fail_count;

    const M: c_int = 26;
    const D_hid: c_int = 2048;
    const HKV: c_int = 2;
    const SK: c_int = 36;
    const HD: c_int = 256;

    const x_len: usize = @intCast(@as(i64, M) * D_hid);
    const kv_len: usize = @intCast(@as(i64, HKV) * SK * HD);
    const w_len: usize = @intCast(@as(i64, D_hid) * D_hid);

    const x1_host = try alloc.alloc(u16, x_len);
    defer alloc.free(x1_host);
    const k1_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(k1_host);
    const v1_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(v1_host);
    const x2_host = try alloc.alloc(u16, x_len);
    defer alloc.free(x2_host);
    const k2_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(k2_host);
    const v2_host = try alloc.alloc(u16, kv_len);
    defer alloc.free(v2_host);
    const inter_x_host = try alloc.alloc(u16, x_len);
    defer alloc.free(inter_x_host);

    const rms_host = try alloc.alloc(u16, @intCast(D_hid));
    defer alloc.free(rms_host);
    const wq4_host = try alloc.alloc(u16, w_len);
    defer alloc.free(wq4_host);
    const gate_host = try alloc.alloc(u16, @intCast(D_hid));
    defer alloc.free(gate_host);

    fillBf16Rand(0x7101, x1_host, 0.5);
    fillBf16Rand(0x7102, k1_host, 0.4);
    fillBf16Rand(0x7103, v1_host, 0.4);
    fillBf16Rand(0x7201, x2_host, 0.5);
    fillBf16Rand(0x7202, k2_host, 0.4);
    fillBf16Rand(0x7203, v2_host, 0.4);
    fillBf16Rand(0x7301, inter_x_host, 0.6);
    fillBf16Rand(0x7401, rms_host, 1.0);
    fillBf16Rand(0x7402, wq4_host, 0.18);
    fillBf16Rand(0x7403, gate_host, 0.25);

    const x_sh = [_]c_int{ M, D_hid };
    const kv_sh = [_]c_int{ 1, HKV, SK, HD };
    const rms_sh = [_]c_int{D_hid};
    const w_sh = [_]c_int{ D_hid, D_hid };
    const gate_sh = [_]c_int{ D_hid, 1 };

    // Quantize shared Q4-G64 weight via Stock MLX
    const wr_bf = raw.mlx_array_new_data(wq4_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr_bf);
    var qvec = raw.mlx_vector_array_new();
    defer _ = raw.mlx_vector_array_free(qvec);
    const nr: raw.mlx_array = .{ .ctx = null };
    if (raw.mlx_quantize(&qvec, wr_bf, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", nr, sr) != 0) return error.RawQuantFailed;
    var wqr = raw.mlx_array_new();
    var scr = raw.mlx_array_new();
    var bir = raw.mlx_array_new();
    defer { _ = raw.mlx_array_free(wqr); _ = raw.mlx_array_free(scr); _ = raw.mlx_array_free(bir); }
    _ = raw.mlx_vector_array_get(&wqr, qvec, 0);
    _ = raw.mlx_vector_array_get(&scr, qvec, 1);
    _ = raw.mlx_vector_array_get(&bir, qvec, 2);
    _ = raw.mlx_array_eval(wqr);
    _ = raw.mlx_array_eval(scr);
    _ = raw.mlx_array_eval(bir);

    // Stock MLX reference outputs (input set 1, interleaved split-K, input set 2)
    const rms_r = raw.mlx_array_new_data(rms_host.ptr, &rms_sh, 1, raw.MLX_BFLOAT16);
    const gate_r = raw.mlx_array_new_data(gate_host.ptr, &gate_sh, 2, raw.MLX_BFLOAT16);
    const x1_r = raw.mlx_array_new_data(x1_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    const k1_r = raw.mlx_array_new_data(k1_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const v1_r = raw.mlx_array_new_data(v1_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const x2_r = raw.mlx_array_new_data(x2_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    const k2_r = raw.mlx_array_new_data(k2_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const v2_r = raw.mlx_array_new_data(v2_host.ptr, &kv_sh, 4, raw.MLX_BFLOAT16);
    const ix_r = raw.mlx_array_new_data(inter_x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    defer {
        _ = raw.mlx_array_free(rms_r);
        _ = raw.mlx_array_free(gate_r);
        _ = raw.mlx_array_free(x1_r);
        _ = raw.mlx_array_free(k1_r);
        _ = raw.mlx_array_free(v1_r);
        _ = raw.mlx_array_free(x2_r);
        _ = raw.mlx_array_free(k2_r);
        _ = raw.mlx_array_free(v2_r);
        _ = raw.mlx_array_free(ix_r);
    }

    const st_arr1 = try runMiniBlockRaw(x1_r, k1_r, v1_r, rms_r, wqr, scr, bir, gate_r, sr);
    defer _ = raw.mlx_array_free(st_arr1);
    const st_out1 = try readRawBf16(alloc, st_arr1, sr);
    defer alloc.free(st_out1);

    const st_arr2 = try runMiniBlockRaw(x2_r, k2_r, v2_r, rms_r, wqr, scr, bir, gate_r, sr);
    defer _ = raw.mlx_array_free(st_arr2);
    const st_out2 = try readRawBf16(alloc, st_arr2, sr);
    defer alloc.free(st_out2);

    var st_inter_arr = raw.mlx_array_new();
    defer _ = raw.mlx_array_free(st_inter_arr);
    if (raw.mlx_quantized_matmul(&st_inter_arr, ix_r, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr) != 0) return error.RawQmmFailed;
    const st_inter = try readRawBf16(alloc, st_inter_arr, sr);
    defer alloc.free(st_inter);

    // Quicksilver tensors
    const wq_sh = [_]c_int{ D_hid, @divExact(D_hid, 8) };
    const sb_sh = [_]c_int{ D_hid, @divExact(D_hid, 64) };
    const wqq = qs.mlx.mlx_array_new_data(raw.mlx_array_data_uint32(wqr), &wq_sh, 2, .uint32);
    const scq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(scr), &sb_sh, 2, .bfloat16);
    const biq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(bir), &sb_sh, 2, .bfloat16);
    const rms_q = qs.mlx.mlx_array_new_data(rms_host.ptr, &rms_sh, 1, .bfloat16);
    const gate_q = qs.mlx.mlx_array_new_data(gate_host.ptr, &gate_sh, 2, .bfloat16);
    const x1_q = qs.mlx.mlx_array_new_data(x1_host.ptr, &x_sh, 2, .bfloat16);
    const k1_q = qs.mlx.mlx_array_new_data(k1_host.ptr, &kv_sh, 4, .bfloat16);
    const v1_q = qs.mlx.mlx_array_new_data(v1_host.ptr, &kv_sh, 4, .bfloat16);
    const x2_q = qs.mlx.mlx_array_new_data(x2_host.ptr, &x_sh, 2, .bfloat16);
    const k2_q = qs.mlx.mlx_array_new_data(k2_host.ptr, &kv_sh, 4, .bfloat16);
    const v2_q = qs.mlx.mlx_array_new_data(v2_host.ptr, &kv_sh, 4, .bfloat16);
    const ix_q = qs.mlx.mlx_array_new_data(inter_x_host.ptr, &x_sh, 2, .bfloat16);
    defer {
        _ = qs.mlx.mlx_array_free(wqq);
        _ = qs.mlx.mlx_array_free(scq);
        _ = qs.mlx.mlx_array_free(biq);
        _ = qs.mlx.mlx_array_free(rms_q);
        _ = qs.mlx.mlx_array_free(gate_q);
        _ = qs.mlx.mlx_array_free(x1_q);
        _ = qs.mlx.mlx_array_free(k1_q);
        _ = qs.mlx.mlx_array_free(v1_q);
        _ = qs.mlx.mlx_array_free(x2_q);
        _ = qs.mlx.mlx_array_free(k2_q);
        _ = qs.mlx.mlx_array_free(v2_q);
        _ = qs.mlx.mlx_array_free(ix_q);
    }

    // 1. Eager Quicksilver
    const eq_arr1 = try runMiniBlockQs(x1_q, k1_q, v1_q, rms_q, wqq, scq, biq, gate_q, sq);
    defer _ = qs.mlx.mlx_array_free(eq_arr1);
    const eq_out1 = try readQsBf16(alloc, eq_arr1, sq);
    defer alloc.free(eq_out1);

    const eq_arr2 = try runMiniBlockQs(x2_q, k2_q, v2_q, rms_q, wqq, scq, biq, gate_q, sq);
    defer _ = qs.mlx.mlx_array_free(eq_arr2);
    const eq_out2 = try readQsBf16(alloc, eq_arr2, sq);
    defer alloc.free(eq_out2);

    try tracker.reportBf16("MiniBlock Eager-QS(1) vs Stock", compareBf16Bits(st_out1, eq_out1), 0.0, 0.0, true);
    try tracker.reportBf16("MiniBlock Eager-QS(2) vs Stock", compareBf16Bits(st_out2, eq_out2), 0.0, 0.0, true);

    // 2. Capture NativeGraph (with concurrent scheduler + compacted exec_arena)
    var ng = qs.mlx.NativeGraph.init(alloc);
    defer ng.deinit();
    try ng.beginCapture(32 * 1024 * 1024, 256 * 1024);
    const dx = try ng.bindDynamic(x1_q);
    defer _ = qs.mlx.mlx_array_free(dx);
    const dk = try ng.bindDynamic(k1_q);
    defer _ = qs.mlx.mlx_array_free(dk);
    const dv = try ng.bindDynamic(v1_q);
    defer _ = qs.mlx.mlx_array_free(dv);
    const cap_out = try runMiniBlockQs(dx, dk, dv, rms_q, wqq, scq, biq, gate_q, sq);
    defer _ = qs.mlx.mlx_array_free(cap_out);
    try ng.finalizeCapture(&.{cap_out});
    if (!ng.isFinalized() or ng.cmdCount() == 0) return error.NativeGraphCaptureFailed;

    // 3. Back-to-back Replay 1 -> Interleaved Eager Q4-G64 M=26 split-K -> Replay 2 on SAME open stream!
    var ng_out1 = [_]qs.mlx.mlx_array{qs.mlx.mlx_array_new()};
    defer _ = qs.mlx.mlx_array_free(ng_out1[0]);
    var ng_out2 = [_]qs.mlx.mlx_array{qs.mlx.mlx_array_new()};
    defer _ = qs.mlx.mlx_array_free(ng_out2[0]);
    var inter_y = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(inter_y);

    _ = try ng.replayAsync(&.{ x1_q, k1_q, v1_q }, &ng_out1);
    if (qs.mlx.mlx_quantized_matmul(&inter_y, ix_q, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq) != 0) return error.QsQmmFailed;
    _ = try ng.replayAsync(&.{ x2_q, k2_q, v2_q }, &ng_out2);
    if (qs.mlx.mlx_synchronize(sq) != 0) return error.QsSyncFailed;

    const r1_bits = try readQsBf16(alloc, ng_out1[0], sq);
    defer alloc.free(r1_bits);
    const inter_bits = try readQsBf16(alloc, inter_y, sq);
    defer alloc.free(inter_bits);
    const r2_bits = try readQsBf16(alloc, ng_out2[0], sq);
    defer alloc.free(r2_bits);

    // 4. Also verify standalone `replayAndWait` matches Stock 0-ULP
    var ng_out3 = [_]qs.mlx.mlx_array{qs.mlx.mlx_array_new()};
    defer _ = qs.mlx.mlx_array_free(ng_out3[0]);
    _ = try ng.replayAndWait(&.{ x1_q, k1_q, v1_q }, &ng_out3);
    const r3_bits = try readQsBf16(alloc, ng_out3[0], sq);
    defer alloc.free(r3_bits);

    try tracker.reportBf16("NativeGraph Replay1 vs Stock", compareBf16Bits(st_out1, r1_bits), 0.0, 0.0, true);
    try tracker.reportBf16("NativeGraph Replay1 vs Eager-QS", compareBf16Bits(eq_out1, r1_bits), 0.0, 0.0, true);
    try tracker.reportBf16("Interleaved Eager Q4-M26-SplitK vs Stock", compareBf16Bits(st_inter, inter_bits), 0.0, 0.0, true);
    try tracker.reportBf16("NativeGraph Replay2 vs Stock", compareBf16Bits(st_out2, r2_bits), 0.0, 0.0, true);
    try tracker.reportBf16("NativeGraph Replay2 vs Eager-QS", compareBf16Bits(eq_out2, r2_bits), 0.0, 0.0, true);
    try tracker.reportBf16("NativeGraph replayAndWait vs Stock", compareBf16Bits(st_out1, r3_bits), 0.0, 0.0, true);

    tracker.printGroupSummary("NativeGraph Replay vs Eager vs Stock", start_t, start_f);
}

// ── Section 7: Batched GPU Throughput Microbench ─────────────────────────────

fn benchQ4G64Batched(
    alloc: std.mem.Allocator,
    label: []const u8,
    M: c_int,
    N: c_int,
    K: c_int,
    batch_ops: usize,
    sr: raw.mlx_stream,
    sq: qs.mlx.mlx_stream,
) !void {
    const x_host = try alloc.alloc(u16, @intCast(@as(i64, M) * K));
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(u16, @intCast(@as(i64, N) * K));
    defer alloc.free(w_host);
    fillBf16Rand(0xD100 + @as(u64, @intCast(N)), x_host, 0.5);
    fillBf16Rand(0xD200 + @as(u64, @intCast(K)), w_host, 0.2);
    const x_sh = [_]c_int{ M, K };
    const w_sh = [_]c_int{ N, K };

    const wr_bf = raw.mlx_array_new_data(w_host.ptr, &w_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(wr_bf);
    var qvec = raw.mlx_vector_array_new();
    defer _ = raw.mlx_vector_array_free(qvec);
    const none_gs: raw.mlx_array = .{ .ctx = null };
    if (raw.mlx_quantize(&qvec, wr_bf, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", none_gs, sr) != 0) return error.RawQuantFailed;
    var wqr = raw.mlx_array_new();
    var scr = raw.mlx_array_new();
    var bir = raw.mlx_array_new();
    defer { _ = raw.mlx_array_free(wqr); _ = raw.mlx_array_free(scr); _ = raw.mlx_array_free(bir); }
    _ = raw.mlx_vector_array_get(&wqr, qvec, 0);
    _ = raw.mlx_vector_array_get(&scr, qvec, 1);
    _ = raw.mlx_vector_array_get(&bir, qvec, 2);
    _ = raw.mlx_array_eval(wqr);
    _ = raw.mlx_array_eval(scr);
    _ = raw.mlx_array_eval(bir);

    const xr = raw.mlx_array_new_data(x_host.ptr, &x_sh, 2, raw.MLX_BFLOAT16);
    defer _ = raw.mlx_array_free(xr);
    {
        var tmp = raw.mlx_array_new();
        defer _ = raw.mlx_array_free(tmp);
        _ = raw.mlx_quantized_matmul(&tmp, xr, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr);
        _ = raw.mlx_array_eval(tmp);
    }
    const tr0 = nowNs();
    {
        var outs = try alloc.alloc(raw.mlx_array, batch_ops);
        defer { for (outs) |a| { _ = raw.mlx_array_free(a); } alloc.free(outs); }
        for (0..batch_ops) |i| {
            outs[i] = raw.mlx_array_new();
            _ = raw.mlx_quantized_matmul(&outs[i], xr, wqr, scr, bir, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sr);
        }
        const ev = raw.mlx_vector_array_new_data(outs.ptr, outs.len);
        defer _ = raw.mlx_vector_array_free(ev);
        _ = raw.mlx_eval(ev);
    }
    const st_us = @as(f64, @floatFromInt(nowNs() - tr0)) / (@as(f64, @floatFromInt(batch_ops)) * 1000.0);

    const wq_sh = [_]c_int{ N, @divExact(K, 8) };
    const sb_sh = [_]c_int{ N, @divExact(K, 64) };
    const wqq = qs.mlx.mlx_array_new_data(raw.mlx_array_data_uint32(wqr), &wq_sh, 2, .uint32);
    const scq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(scr), &sb_sh, 2, .bfloat16);
    const biq = qs.mlx.mlx_array_new_data(mlx_array_data_bfloat16(bir), &sb_sh, 2, .bfloat16);
    const xq = qs.mlx.mlx_array_new_data(x_host.ptr, &x_sh, 2, .bfloat16);
    defer { _ = qs.mlx.mlx_array_free(wqq); _ = qs.mlx.mlx_array_free(scq); _ = qs.mlx.mlx_array_free(biq); _ = qs.mlx.mlx_array_free(xq); }
    {
        var tmp = qs.mlx.mlx_array_new();
        defer _ = qs.mlx.mlx_array_free(tmp);
        _ = qs.mlx.mlx_quantized_matmul(&tmp, xq, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq);
        _ = qs.mlx.mlx_synchronize(sq);
    }
    const tq0 = nowNs();
    {
        var outs = try alloc.alloc(qs.mlx.mlx_array, batch_ops);
        defer { for (outs) |a| { _ = qs.mlx.mlx_array_free(a); } alloc.free(outs); }
        for (0..batch_ops) |i| {
            outs[i] = qs.mlx.mlx_array_new();
            _ = qs.mlx.mlx_quantized_matmul(&outs[i], xq, wqq, scq, biq, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", sq);
        }
        _ = qs.mlx.mlx_synchronize(sq);
    }
    const qs_us = @as(f64, @floatFromInt(nowNs() - tq0)) / (@as(f64, @floatFromInt(batch_ops)) * 1000.0);
    std.debug.print("  [BATCH {d}x] {s: <40} | st={d: >7.1}us/op qs={d: >7.1}us/op ({d: >5.2}x)\n", .{ batch_ops, label, st_us, qs_us, if (st_us > 0) qs_us / st_us else 0.0 });
}

// ── Main Permanent 0-ULP Oracle Test ─────────────────────────────────────────

test "gpu-q4h8: MathOrder.mlx 0-ULP oracle vs Stock libmlx" {
    if (comptime !qs_opts.has_quicksilver) return error.SkipZigTest;
    const prev_order = qs.getMathOrder();
    qs.setMathOrder(.mlx);
    defer qs.setMathOrder(prev_order);

    const alloc = std.heap.c_allocator;
    const sr = raw.mlx_default_gpu_stream_new();
    const sq = qs.mlx.gpuStream();
    const strict = isStrictMode();

    var tracker = OracleTracker.init(alloc);
    defer tracker.deinit();

    const t_suite0 = nowNs();
    std.debug.print("\n=== PERMANENT 0-ULP DIFFERENTIAL ORACLE: Stock libmlx vs Quicksilver MathOrder.mlx ===\n", .{});

    // 1. Core BF16 Matmul NN & NT (Qwen4 + DFlash2 timed shapes) + Exhaustive N=1 / M=1 / Transition Sweeps
    std.debug.print("\n-- [1] BF16 Matmul, GEMV, dot_product, GemvWide / ThinNAX / SplitK Boundaries --\n", .{});
    try benchMatmul(alloc, "BF16-NN M=1 N=256 K=2048 (router1)", 1, 256, 2048, false, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=4 N=256 K=2048 (router4)", 4, 256, 2048, false, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=8 N=256 K=2048 (router8)", 8, 256, 2048, false, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=8 N=512 K=2048 (df2_conv_nn)", 8, 512, 2048, false, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=7 N=256 K=2048 (df2_sel_nn)", 7, 256, 2048, false, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=26 N=256 K=2048 (web)", 26, 256, 2048, false, 5, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=4096 N=256 K=2048 (prefill)", 4096, 256, 2048, false, 3, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=17724 N=256 K=2048 (16K)", 17724, 256, 2048, false, 2, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NN M=8 N=1 K=2048 (sg_gate)", 8, 1, 2048, false, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=1 N=32 K=2048 (gdn_ab1)", 1, 32, 2048, true, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=4 N=32 K=2048 (gdn_ab4)", 4, 32, 2048, true, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=8 N=32 K=2048 (gdn_ab8)", 8, 32, 2048, true, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=26 N=32 K=2048 (gdn_ab26)", 26, 32, 2048, true, 5, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=4096 N=32 K=2048 (gdn_4K)", 4096, 32, 2048, true, 3, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=8 N=512 K=2048 (df2_conv)", 8, 512, 2048, true, 10, sr, sq, &tracker, true);
    try benchMatmul(alloc, "BF16-NT M=7 N=256 K=2048 (df2_sel)", 7, 256, 2048, true, 10, sr, sq, &tracker, true);

    try benchM1TransposeContigSweep(alloc, sr, sq, &tracker);
    try benchBf16TransitionSweep(alloc, sr, sq, &tracker);

    // 2. Batched / Broadcasted 3D & 4D BF16 Matmul + Col-Major A
    std.debug.print("\n-- [2] Batched / Broadcasted 3D & 4D BF16 Matmul + Col-Major A --\n", .{});
    try runBatchedAndColMajorSuite(alloc, sr, sq, &tracker);

    // 3. Q4-G64 & Q2-G64 Quantized Matmul Boundaries, Sliced Offset X, & Multi-Stage Stream Stress
    std.debug.print("\n-- [3] Q4-G64 & Q2-G64 Quantized Matmul Boundaries & Stream Stress --\n", .{});
    // Core timed DFlash2 / Qwen4 shapes
    try benchQ4G64(alloc, "Q4-G64 M=1 N=2560 K=2048 (df2_qkv1)", 1, 2560, 2048, 10, sr, sq, &tracker, true);
    try benchQ4G64(alloc, "Q4-G64 M=4 N=2560 K=2048 (df2_qkv4)", 4, 2560, 2048, 10, sr, sq, &tracker, true);
    try benchQ4G64(alloc, "Q4-G64 M=8 N=2560 K=2048 (df2_qkv8)", 8, 2560, 2048, 10, sr, sq, &tracker, true);
    try benchQ4G64(alloc, "Q4-G64 M=8 N=12288 K=2048 (df2_gu8)", 8, 12288, 2048, 10, sr, sq, &tracker, true);
    try benchQ4G64(alloc, "Q4-G64 M=8 N=2048 K=6144 (df2_dn8)", 8, 2048, 6144, 10, sr, sq, &tracker, true);
    try benchQ4G64(alloc, "Q4-G64 M=26 N=2048 K=10240 (web_fc26)", 26, 2048, 10240, 5, sr, sq, &tracker, true);
    try benchQ4G64(alloc, "Q4-G64 M=2048 N=2048 K=10240 (16K_fc)", 2048, 2048, 10240, 2, sr, sq, &tracker, true);

    // Exhaustive Q4-G64 boundary sweep: M in {1,2,4,8,15,16,17,26,27,32,33,48,64,128,2048} x N in {64,96,512,2048} x K in {64,128,256,512,2048,10240}
    {
        const q4_start_t = tracker.total_cases;
        const q4_start_f = tracker.fail_count;
        const q_ms = [_]c_int{ 1, 2, 4, 8, 15, 16, 17, 26, 27, 32, 33, 48, 64, 128, 2048 };
        const q_ns = [_]c_int{ 64, 96, 512, 2048 };
        const q_ks = [_]c_int{ 64, 128, 256, 512, 2048, 10240 };
        for (q_ns) |N| {
            for (q_ks) |K| {
                try sweepQuantG64ForNK(alloc, 4, N, K, &q_ms, sr, sq, &tracker);
            }
        }
        tracker.printGroupSummary("Q4-G64 full sweep (15M x 4N x 6K)", q4_start_t, q4_start_f);
    }

    // Comprehensive Q2-G64 boundary sweep across all M, N, K regimes
    {
        const q2_start_t = tracker.total_cases;
        const q2_start_f = tracker.fail_count;
        const q_ms = [_]c_int{ 1, 2, 4, 8, 15, 16, 17, 26, 27, 32, 33, 48, 64, 128, 2048 };
        const q2_nks = [_][2]c_int{
            .{ 64, 64 },
            .{ 96, 128 },
            .{ 64, 256 },
            .{ 512, 512 },
            .{ 512, 2048 },
            .{ 2048, 2048 },
            .{ 2048, 10240 },
            .{ 4096, 2048 },
        };
        for (q2_nks) |nk| {
            try sweepQuantG64ForNK(alloc, 2, nk[0], nk[1], &q_ms, sr, sq, &tracker);
        }
        tracker.printGroupSummary("Q2-G64 full sweep (15M x 8 NK shapes)", q2_start_t, q2_start_f);
    }

    // Non-zero byte_offset sliced x (16B-aligned AND 2B-unaligned AND 2D strided)
    try benchQuantSlicedOffsetX(alloc, 4, 512, 2048, sr, sq, &tracker);
    try benchQuantSlicedOffsetX(alloc, 4, 96, 128, sr, sq, &tracker);
    try benchQuantSlicedOffsetX(alloc, 2, 512, 2048, sr, sq, &tracker);

    // Consecutive 8-stage multi-stage Q4-G64 split-K dispatches on the same stream (zero WAR/WAW race)
    try benchConsecutiveMultiStageQmm(alloc, sr, sq, &tracker);

    try benchQuantizeAffine(alloc, "QuantizeAffine Q2-G64 256x2048", 256, 2048, 2, 64, sr, sq, &tracker);
    try benchQuantizeAffine(alloc, "QuantizeAffine Q4-G64 256x2048", 256, 2048, 4, 64, sr, sq, &tracker);

    // 4. SDPA Boundaries (D=256 unfused, D=128 incl SQ>SK causal, D=192, Bool & Additive Masks)
    std.debug.print("\n-- [4] SDPA Boundaries (D=256, D=128 incl SQ>SK, D=192, Masks) --\n", .{});
    // Core timed WEB / 16K / tree-mask cases
    try benchSdpa(alloc, "SDPA D=256 SQ=1 SK=26 (web_dec1)", 16, 2, 1, 26, 256, false, false, 10, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=4 SK=26 causal (web_v4)", 16, 2, 4, 26, 256, true, false, 10, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=6 SK=26 causal (web_v6)", 16, 2, 6, 26, 256, true, false, 10, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=8 SK=36 causal (web_v8)", 16, 2, 8, 36, 256, true, false, 10, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=26 SK=26 causal FF=1", 16, 2, 26, 26, 256, true, true, 5, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=26 SK=26 causal FF=0", 16, 2, 26, 26, 256, true, false, 0, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=1 SK=4096 (16K_dec1)", 16, 2, 1, 4096, 256, false, false, 5, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=4 SK=4096 causal (v4)", 16, 2, 4, 4096, 256, true, false, 5, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=6 SK=4096 causal (v6)", 16, 2, 6, 4096, 256, true, false, 5, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=256 SQ=8 SK=4096 causal (v8)", 16, 2, 8, 4096, 256, true, false, 5, sr, sq, &tracker, true);
    try benchSdpaBoolMask(alloc, "SDPA-MASK D=256 SQ=4 SK=30 (tree4)", 16, 2, 4, 30, 256, 5, sr, sq, &tracker, true);
    try benchSdpaBoolMask(alloc, "SDPA-MASK D=256 SQ=6 SK=32 (tree6)", 16, 2, 6, 32, 256, 5, sr, sq, &tracker, true);
    try benchSdpaBoolMask(alloc, "SDPA-MASK D=256 SQ=8 SK=34 (tree8)", 16, 2, 8, 34, 256, 5, sr, sq, &tracker, true);
    try benchSdpaBoolMask(alloc, "SDPA-MASK D=256 SQ=12 SK=40 (tree12)", 16, 2, 12, 40, 256, 5, sr, sq, &tracker, true);

    // D=256 unfused sweep: SQ in {1, 4, 8, 16, 64} x SK in {36, 256, 1024} (causal + masked)
    {
        const s256_t = tracker.total_cases;
        const s256_f = tracker.fail_count;
        for ([_]c_int{ 1, 4, 8, 16, 64 }) |sq_len| {
            for ([_]c_int{ 36, 256, 1024 }) |sk_len| {
                var lbuf1: [96]u8 = undefined;
                const lbl1 = try std.fmt.bufPrint(&lbuf1, "SDPA D=256 SQ={d} SK={d} causal", .{ sq_len, sk_len });
                try benchSdpa(alloc, lbl1, 16, 2, sq_len, sk_len, 256, true, false, 0, sr, sq, &tracker, false);

                var lbuf2: [96]u8 = undefined;
                const lbl2 = try std.fmt.bufPrint(&lbuf2, "SDPA-MASK D=256 SQ={d} SK={d}", .{ sq_len, sk_len });
                try benchSdpaBoolMask(alloc, lbl2, 16, 2, sq_len, sk_len, 256, 0, sr, sq, &tracker, false);
            }
        }
        try benchSdpaAdditiveMask(alloc, "SDPA-ADDMASK D=256 SQ=4 SK=1024", 16, 2, 4, 1024, 256, sr, sq, &tracker, true);
        tracker.printGroupSummary("SDPA D=256 sweep (SQ 1..64 x SK 36..1024)", s256_t, s256_f);
    }

    // D=128 sweep: SQ in {1, 4, 8, 16, 64} x SK in {8, 36, 256, 2048} (incl SQ=16 > SK=8 causal!)
    {
        const s128_t = tracker.total_cases;
        const s128_f = tracker.fail_count;
        for ([_]c_int{ 1, 4, 8, 16, 64 }) |sq_len| {
            for ([_]c_int{ 8, 36, 256, 2048 }) |sk_len| {
                var lbuf1: [96]u8 = undefined;
                const lbl1 = try std.fmt.bufPrint(&lbuf1, "SDPA D=128 SQ={d} SK={d} causal", .{ sq_len, sk_len });
                try benchSdpa(alloc, lbl1, 16, 2, sq_len, sk_len, 128, true, false, 0, sr, sq, &tracker, (sq_len == 16 and sk_len == 8));

                var lbuf2: [96]u8 = undefined;
                const lbl2 = try std.fmt.bufPrint(&lbuf2, "SDPA D=128 SQ={d} SK={d} unmasked", .{ sq_len, sk_len });
                try benchSdpa(alloc, lbl2, 16, 2, sq_len, sk_len, 128, false, false, 0, sr, sq, &tracker, false);
            }
        }
        try benchSdpaBoolMask(alloc, "SDPA-MASK D=128 SQ=4 SK=1024", 16, 2, 4, 1024, 128, 0, sr, sq, &tracker, true);
        tracker.printGroupSummary("SDPA D=128 sweep (incl SQ=16>SK=8 causal)", s128_t, s128_f);
    }

    // D=192 boundaries
    try benchSdpa(alloc, "SDPA D=192 SQ=16 SK=16 causal", 16, 2, 16, 16, 192, true, false, 0, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=192 SQ=16 SK=16 unmasked", 16, 2, 16, 16, 192, false, false, 0, sr, sq, &tracker, true);
    try benchSdpa(alloc, "SDPA D=192 SQ=1 SK=64 unmasked", 16, 2, 1, 64, 192, false, false, 0, sr, sq, &tracker, false);
    try benchSdpa(alloc, "SDPA D=192 SQ=8 SK=128 causal", 16, 2, 8, 128, 192, true, false, 0, sr, sq, &tracker, false);

    // 5. Reductions, RMSNorm (BF16+F32), RoPE (Static+Dynamic B=4), Conv1d, Int64/UInt64 Cmp, Edge FP, Slice/Contig
    std.debug.print("\n-- [5] Reductions, RMSNorm, RoPE, Conv1d, Int64/UInt64 Cmp, Edge FP, Slice --\n", .{});
    // BF16 sum & mean reductions (Lean counterexample_reduce_row_bf16_simd_sum)
    try benchReduceMeanSumAxis(alloc, "Sum BF16 [32, 2048] axis=-1", 32, 2048, -1, false, false, sr, sq, &tracker, true);
    try benchReduceMeanSumAxis(alloc, "Mean BF16 [32, 2048] axis=-1", 32, 2048, -1, false, true, sr, sq, &tracker, true);
    try benchReduceMeanSumAxis(alloc, "Sum BF16 [4, 256] axis=-1", 4, 256, -1, false, false, sr, sq, &tracker, true);
    try benchReduceMeanSumAxis(alloc, "Mean BF16 [4, 256] axis=-1", 4, 256, -1, false, true, sr, sq, &tracker, true);
    try benchReduceMeanSumAxis(alloc, "Sum BF16 [8, 4] axis=-1 (hc/tap)", 8, 4, -1, false, false, sr, sq, &tracker, false);
    try benchReduceMeanSumAxis(alloc, "Mean BF16 [8, 4] axis=-1 (tap)", 8, 4, -1, false, true, sr, sq, &tracker, false);
    try benchReduceMeanSumAxis(alloc, "Sum BF16 [8, 2048] axis=-1", 8, 2048, -1, false, false, sr, sq, &tracker, false);
    try benchReduceMeanSumAxis(alloc, "Mean BF16 [8, 2048] axis=-1", 8, 2048, -1, false, true, sr, sq, &tracker, false);
    try benchReduceMeanSumAxis(alloc, "Sum BF16 [4, 33] axis=-1 (non-32)", 4, 33, -1, false, false, sr, sq, &tracker, false);
    try benchReduceMeanSumAxis(alloc, "Sum BF16 [32, 256] axis=0 keepdims", 32, 256, 0, true, false, sr, sq, &tracker, false);
    try benchReduceMeanSumAxis(alloc, "Mean BF16 [32, 256] axis=0 keepdims", 32, 256, 0, true, true, sr, sq, &tracker, false);

    // RMSNorm in BOTH bfloat16 AND float32
    try benchRmsNormBf16(alloc, "RMSNorm BF16 [8, 2048] (hidden)", 8, 2048, sr, sq, &tracker, true);
    try benchRmsNormBf16(alloc, "RMSNorm BF16 [8, 256] (qk_norm)", 8, 256, sr, sq, &tracker, false);
    try benchRmsNormBf16(alloc, "RMSNorm BF16 [8, 128] (df2_norm)", 8, 128, sr, sq, &tracker, false);
    try benchRmsNormBf16(alloc, "RMSNorm BF16 [4, 65] (odd D)", 4, 65, sr, sq, &tracker, false);
    try benchRmsNormF32(alloc, "RMSNorm F32 [8, 2048]", 8, 2048, sr, sq, &tracker, true);
    try benchRmsNormF32(alloc, "RMSNorm F32 [8, 256]", 8, 256, sr, sq, &tracker, false);
    try benchRmsNormF32(alloc, "RMSNorm F32 [4, 65]", 4, 65, sr, sq, &tracker, false);

    // RoPE static + Batched B=4 dynamic offset (1-element scalar & vec & per-batch, Auditor A P0-4)
    try benchRope(alloc, "RoPE H=16 S=8 D=256 dims=64 off=30", 16, 8, 256, 64, 30, 10_000_000.0, sr, sq, &tracker, true);
    try benchRope(alloc, "RoPE H=16 S=8 D=128 dims=128 off=30", 16, 8, 128, 128, 30, 10_000_000.0, sr, sq, &tracker, false);
    try benchRopeDynamicBatched(alloc, "RoPE-Dyn B=4 D=256 dims=64 off=[1]", 4, 16, 8, 256, 64, false, .vec_1elem, 10_000_000.0, sr, sq, &tracker, true);
    try benchRopeDynamicBatched(alloc, "RoPE-Dyn B=4 D=256 dims=64 off=0D", 4, 16, 8, 256, 64, false, .scalar_0d, 10_000_000.0, sr, sq, &tracker, true);
    try benchRopeDynamicBatched(alloc, "RoPE-Dyn B=4 D=256 dims=64 off=[4]", 4, 16, 8, 256, 64, false, .vec_per_batch, 10_000_000.0, sr, sq, &tracker, true);
    try benchRopeDynamicBatched(alloc, "RoPE-Dyn B=4 D=128 dims=128 off=[1]", 4, 16, 8, 128, 128, false, .vec_1elem, 10_000_000.0, sr, sq, &tracker, true);
    try benchRopeDynamicBatched(alloc, "RoPE-Dyn B=4 D=128 dims=64 trad off=[1]", 4, 8, 8, 128, 64, true, .vec_1elem, 10_000.0, sr, sq, &tracker, true);

    // Conv1d: groups=1 (dense), groups=4 (grouped), depthwise groups=C_in (GDN C=4096/8192/2048, K=4)
    try benchConv1dGeneral(alloc, "Conv1D dense g=1 [1,16,64]->128 KW=4", 1, 16, 64, 128, 4, 1, 0, 1, 1, sr, sq, &tracker, true);
    try benchConv1dGeneral(alloc, "Conv1D dense g=1 pad=1 [1,16,64]->64", 1, 16, 64, 64, 4, 1, 1, 1, 1, sr, sq, &tracker, true);
    try benchConv1dGeneral(alloc, "Conv1D dense g=1 B=2 s=2 p=1 KW=3", 2, 12, 32, 64, 3, 2, 1, 1, 1, sr, sq, &tracker, true);
    try benchConv1dGeneral(alloc, "Conv1D grouped g=4 [1,16,64]->64 KW=4", 1, 16, 64, 64, 4, 1, 0, 1, 4, sr, sq, &tracker, true);
    try benchConv1dGeneral(alloc, "Conv1D depthwise GDN S=16 C=4096 KW=4", 1, 16, 4096, 4096, 4, 1, 0, 1, 4096, sr, sq, &tracker, true);
    try benchConv1dGeneral(alloc, "Conv1D depthwise S=29 C=8192 KW=4", 1, 29, 8192, 8192, 4, 1, 0, 1, 8192, sr, sq, &tracker, false);
    try benchConv1dGeneral(alloc, "Conv1D depthwise S=11 C=2048 KW=4", 1, 11, 2048, 2048, 4, 1, 0, 1, 2048, sr, sq, &tracker, false);

    // Softmax & Elementwise ops
    try benchSoftmax(alloc, "Softmax M=8 N=256 precise=true", 8, 256, true, sr, sq, &tracker, false);
    try benchSoftmax(alloc, "Softmax M=8 N=256 precise=false", 8, 256, false, sr, sq, &tracker, false);
    try benchSoftmax(alloc, "Softmax M=64 N=32 precise=true", 64, 32, true, sr, sq, &tracker, false);
    try benchUnaryElem(alloc, "Sigmoid BF16 M=8 N=2048", .sigmoid, 8, 2048, sr, sq, &tracker, false);
    try benchUnaryElem(alloc, "Exp BF16 M=8 N=2048", .exp, 8, 2048, sr, sq, &tracker, false);
    try benchUnaryElem(alloc, "LogAddExp BF16 M=8 N=2048", .logaddexp, 8, 2048, sr, sq, &tracker, false);
    try benchMoreElem(alloc, "Add BF16 M=8 N=2048", .add, 8, 2048, sr, sq, &tracker, false);
    try benchMoreElem(alloc, "Mul BF16 M=8 N=2048", .mul, 8, 2048, sr, sq, &tracker, false);
    try benchMoreElem(alloc, "Div BF16 M=8 N=2048", .div, 8, 2048, sr, sq, &tracker, false);
    try benchMoreElem(alloc, "Rsqrt BF16 M=8 N=2048", .rsqrt, 8, 2048, sr, sq, &tracker, false);
    try benchMoreElem(alloc, "Sqrt BF16 M=8 N=2048", .sqrt, 8, 2048, sr, sq, &tracker, false);
    try benchMoreElem(alloc, "SiLU BF16 M=8 N=2048", .silu, 8, 2048, sr, sq, &tracker, false);

    // Int64 / UInt64 > 2^32 comparisons (P0-8)
    try benchInt64Uint64Compares(alloc, sr, sq, &tracker);

    // Edge FP values (+0, -0, subnormals, -inf, large magnitudes)
    try benchEdgeFpValues(alloc, sr, sq, &tracker);

    // Non-zero byte_offset slice + contiguous(allow_col_major=true/false) + negative-step empty slice
    try benchSliceAndContiguous(alloc, sr, sq, &tracker);

    // 6. NativeGraph Replay vs Eager vs Stock libmlx Equivalence (Lean #1 & #2)
    std.debug.print("\n-- [6] NativeGraph Replay vs Eager vs Stock libmlx Equivalence --\n", .{});
    try benchNativeGraphEquivalence(alloc, sr, sq, &tracker);

    // 7. Batched GPU throughput (back-to-back ops in 1 CB, true GPU kernel time!)
    std.debug.print("\n-- [7] Batched GPU Throughput (1-CB Kernel Time) --\n", .{});
    try benchQ4G64Batched(alloc, "Q4-G64 M=8 N=2560 K=2048", 8, 2560, 2048, 20, sr, sq);
    try benchQ4G64Batched(alloc, "Q4-G64 M=8 N=12288 K=2048", 8, 12288, 2048, 20, sr, sq);
    try benchQ4G64Batched(alloc, "Q4-G64 M=8 N=2048 K=6144", 8, 2048, 6144, 20, sr, sq);
    try benchQ4G64Batched(alloc, "Q4-G64 M=4 N=2048 K=10240 (fc4)", 4, 2048, 10240, 20, sr, sq);
    try benchQ4G64Batched(alloc, "Q4-G64 M=26 N=2048 K=10240 (fc26)", 26, 2048, 10240, 10, sr, sq);
    try benchQ4G64Batched(alloc, "Q4-G64 M=2048 N=512 K=2048 (kv2048)", 2048, 512, 2048, 10, sr, sq);
    try benchQ4G64Batched(alloc, "Q4-G64 M=2048 N=2048 K=10240 (fc2K)", 2048, 2048, 10240, 5, sr, sq);

    const elapsed_s = @as(f64, @floatFromInt(nowNs() - t_suite0)) / 1_000_000_000.0;
    std.debug.print("\n  Total oracle runtime: {d:.2}s\n", .{elapsed_s});
    tracker.printSummary(strict);

    if (strict and tracker.fail_count > 0) {
        return error.OracleMismatch;
    }
}
