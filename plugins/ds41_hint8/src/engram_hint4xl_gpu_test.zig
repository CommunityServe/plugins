//! HINT4XL Engram rows on the GPU (decode/engram_kv.zig's `H4XL` kernels, the decode in engram_hint4xl.zig's
//! `metal_header`) against the host decode (`engram_hint4xl.decodeRow`, the rows the table-only KLD measured) and the
//! served mxfp8 table path; and a held HINT4XL table wrapped and served by the GPU-ids path's owners
//! (`engram_kv.tableOf`, `fuse.wrapHeld`, `fuse.kvServes`).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const env = @import("env.zig");
const hint4xl = @import("engram_hint4xl.zig");
const dsv41 = @import("ds41/deepseek_v41.zig");
const engram = @import("ds41/engram.zig");
const fuse = @import("ds41/fuse.zig");
const ekv = @import("ds41/decode/engram_kv.zig");
const fixture = @import("ds41/decode/fixture.zig");

const testing = std.testing;
const A = mlx.mlx_array;
const W = hint4xl.width;
const RB = hint4xl.row_bytes;
const G = hint4xl.groups;
const H4: ekv.Table = .{ .hd = W, .tb = 4, .fmt = .hint4xl };
/// The release's decode row: 24 table rows of 256 (6144 inputs), wkv 25600 outputs.
const NC = 24;
const K = NC * W;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn free(a: A) void {
    _ = mlx.mlx_array_free(a);
}

fn gpuOk() bool {
    return mlx.metalKernelsAvailable() and !mlx.noGpuBackend() and !mlx.virtualGpu();
}

/// One record: value k's code `codes[k]`, group g's table row `sel[g]`, scale `s`.
fn putRow(dst: []u8, codes: *const [W]u8, sel: *const [G]u8, s: f32) void {
    for (0..W / 2) |b| dst[b] = (codes[2 * b] & 15) | (codes[2 * b + 1] & 15) << 4;
    @memcpy(dst[W / 2 ..][0..G], sel);
    std.mem.writeInt(u32, dst[RB - 4 ..][0..4], @bitCast(s), .little);
}

/// `n` records at byte `base` of a 4-aligned buffer, as one uint32 array (the kernels read bytes at `geo`).
fn recordsArray(gpa: std.mem.Allocator, recs: []const u8, base: usize) !A {
    const len = std.mem.alignForward(usize, base + recs.len, 4);
    const buf = try gpa.alignedAlloc(u8, .@"4", len);
    defer gpa.free(buf);
    @memset(buf, 0xA5);
    @memcpy(buf[base..][0..recs.len], recs);
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ci(len / 4)}, 1, .uint32);
}

fn idsArray(ids: []const u32) A {
    return mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ci(ids.len)}, 1, .uint32);
}

fn geoArray(g: ekv.Geo) A {
    const w = g.words();
    return mlx.mlx_array_new_data(&w, &[_]c_int{6}, 1, .uint32);
}

/// The host decode of record `id` of `recs` as bf16 bits (each value a bf16, exact in f32).
fn hostBits(recs: []const u8, id: usize, out: *[W]u16) void {
    var f: [W]f32 = undefined;
    hint4xl.decodeRow(recs[id * RB ..][0..RB], &f);
    for (f, out) |v, *o| o.* = @intCast(@as(u32, @bitCast(v)) >> 16);
}

/// bf16 bits of a launch's output (`hostF32` is exact on bf16).
fn bitsOf(gpa: std.mem.Allocator, a: A) ![]u16 {
    const f = try dsv41.hostF32(a);
    defer testing.allocator.free(f);
    const out = try gpa.alloc(u16, f.len);
    for (f, out) |v, *o| o.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    return out;
}

/// Values of the gathered rows `got` (`ids.len` x 256 bf16 bits) that differ from `recs` decoded on the host.
fn differFromHost(got: []const u16, recs: []const u8, ids: []const u32) usize {
    var n: usize = 0;
    var want: [W]u16 = undefined;
    for (ids, 0..) |id, i| {
        hostBits(recs, id, &want);
        for (want, got[i * W ..][0..W]) |w, g| n += @intFromBool(w != g);
    }
    return n;
}

// Rows: the first 16 run through every table row (group g of row r reads row 16r + g), every group through every
// code; the scales the edges (1, a negative scale, zero (signed zeros), 2^-120 (the smallest normal results), 2^100,
// two that put levels on a bf16 halfway point), the rest random over the real tables' range.
fn boundaryRows(gpa: std.mem.Allocator, n: usize, rng: std.Random) ![]u8 {
    const recs = try gpa.alloc(u8, n * RB);
    const edges = [_]f32{ 1.0, -0.375, 0.0, 0x1p-120, 0x1p100, 1.0 + 0x1p-8, 1.0 + 3 * 0x1p-8 };
    for (0..n) |r| {
        var codes: [W]u8 = undefined;
        var sel: [G]u8 = undefined;
        for (&sel, 0..) |*x, g| x.* = if (r < 16) @intCast(r * G + g) else rng.int(u8);
        for (&codes, 0..) |*c, k| c.* = if (r < 64) @intCast((k + r) % 16) else rng.uintLessThan(u8, 16);
        const s: f32 = if (r < edges.len) edges[r] else @floatCast(std.math.exp(-11.5 + 10.8 * rng.float(f64)));
        putRow(recs[r * RB ..][0..RB], &codes, &sel, s);
    }
    return recs;
}

test "dsv41 engram hint4xl gpu: rows gathered by id and decoded on the GPU are the host decode's bf16 bits, every table row and code, scale edges and ties, a decode row's 24 ids and a prompt chunk's 64 x 24, 4-aligned records; a wrong table row, scale word or nibble order on the host differs" {
    if (!gpuOk()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4A11);
    const rng = prng.random();
    const n = 64 * NC;
    const recs = try boundaryRows(gpa, n, rng);
    defer gpa.free(recs);
    // Row 0 at 4 bytes past an 8-byte boundary: odd rows start 4-aligned only, as 148-byte rows do.
    const base: usize = 4096 + 1044;
    const codes = try recordsArray(gpa, recs, base);
    defer free(codes);
    const geo = geoArray(.{ .w_base = base, .w_stride = RB, .s_base = base, .s_stride = RB });
    defer free(geo);
    const perm = try gpa.alloc(u32, n);
    defer gpa.free(perm);
    for (perm, 0..) |*v, i| v.* = @intCast(i);
    rng.shuffle(u32, perm);
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    for ([_]usize{ NC, n }) |count| {
        const ids = perm[0..count];
        const ia = try sc.keep(idsArray(ids));
        const got = (try ekv.gatherRows(&sc, H4, codes, codes, ia, geo)) orelse return error.Declined;
        const gb = try bitsOf(gpa, got);
        defer gpa.free(gb);
        const d = differFromHost(gb, recs, ids);
        // Plants, each on the host: every group's table row one on, the scale read from the selectors' last word,
        // each code byte's nibbles swapped.
        var plants: [3]usize = undefined;
        for (&plants, 0..) |*p, which| {
            const bad = try gpa.dupe(u8, recs);
            defer gpa.free(bad);
            for (0..n) |r| {
                const row = bad[r * RB ..][0..RB];
                switch (which) {
                    0 => for (row[W / 2 ..][0..G]) |*x| {
                        x.* +%= 1;
                    },
                    1 => @memcpy(row[RB - 4 ..][0..4], recs[r * RB + RB - 8 ..][0..4]),
                    else => for (row[0 .. W / 2]) |*x| {
                        x.* = x.* >> 4 | x.* << 4;
                    },
                }
            }
            p.* = differFromHost(gb, bad, ids);
        }
        std.debug.print("[hint4xl-gpu] rows {d} ids: {d} of {d} values differ from the host decode; plants (table row, scale word, nibbles) {d} {d} {d}\n", .{ count, d, count * W, plants[0], plants[1], plants[2] });
        try testing.expectEqual(@as(usize, 0), d);
        for (plants) |p| try testing.expect(p > 0);
    }
}

/// The e4m3 code of integer `l` where e4m3 holds it (at most 4 significant bits), else null.
fn e4m3Of(l: i8) ?u8 {
    const a: u32 = @abs(@as(i32, l));
    if (a == 0) return null;
    const e: u5 = @intCast(31 - @clz(a));
    const m = (a - (@as(u32, 1) << e)) << 3;
    if (m % (@as(u32, 1) << e) != 0) return null;
    return @as(u8, if (l < 0) 0x80 else 0) | @as(u8, @intCast(e + 7)) << 3 | @as(u8, @intCast(m >> e));
}

/// `n` HINT4XL records and the mxfp8 rows (e4m3 bytes, an e8m0 per 32) holding the same values: each row's scale a
/// power of two, each value a table level e4m3 holds. Both formats then stage the same f32 inputs.
fn twinRows(gpa: std.mem.Allocator, n: usize, rng: std.Random) !struct { h4: []u8, w8: []align(4) u8, s8: []u8 } {
    const h4 = try gpa.alloc(u8, n * RB);
    const w8 = try gpa.alignedAlloc(u8, .@"4", n * W);
    const s8 = try gpa.alloc(u8, n * (W / 32));
    for (0..n) |r| {
        const e: i32 = -12 + @as(i32, rng.uintLessThan(u8, 9));
        var codes: [W]u8 = undefined;
        var sel: [G]u8 = undefined;
        for (0..G) |g| {
            var exact: [16]u8 = undefined;
            var ne: usize = 0;
            while (ne < 2) {
                sel[g] = rng.int(u8);
                ne = 0;
                for (hint4xl.lut[sel[g]], 0..) |l, c| if (e4m3Of(l) != null) {
                    exact[ne] = @intCast(c);
                    ne += 1;
                };
            }
            for (0..16) |k| {
                const c = exact[rng.uintLessThan(usize, ne)];
                codes[g * 16 + k] = c;
                w8[r * W + g * 16 + k] = e4m3Of(hint4xl.lut[sel[g]][c]).?;
            }
        }
        @memset(s8[r * (W / 32) ..][0 .. W / 32], @intCast(127 + e));
        putRow(h4[r * RB ..][0..RB], &codes, &sel, std.math.ldexp(@as(f32, 1), e));
    }
    return .{ .h4 = h4, .w8 = w8, .s8 = s8 };
}

/// f32 bits of a launch's output.
fn f32Bits(a: A) ![]f32 {
    return dsv41.hostF32(a);
}

fn sameBits(x: []const f32, y: []const f32) usize {
    var n: usize = 0;
    for (x, y) |a, b| n += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    return n;
}

test "dsv41 engram hint4xl gpu: the wkv over HINT4XL records is the served mxfp8 table's wkv bit for bit where both hold the same values, at the release's decode row (N 25600, K 6144): the rows kernel R = 1..6, the slot kernel, the slot kernel storing the cache's partials; a code's nibbles swapped differ" {
    if (!gpuOk()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4A12);
    const rng = prng.random();
    const N: usize = 25600;
    const max_r = 6;
    const n = max_r * NC;
    const tw = try twinRows(gpa, n, rng);
    defer {
        gpa.free(tw.h4);
        gpa.free(tw.w8);
        gpa.free(tw.s8);
    }
    // The twins decode to the same values on the host.
    var hv: [W]f32 = undefined;
    for (0..n) |r| {
        hint4xl.decodeRow(tw.h4[r * RB ..][0..RB], &hv);
        const sc8 = std.math.ldexp(@as(f32, 1), @as(i32, tw.s8[r * (W / 32)]) - 127);
        for (hv, 0..) |v, k| {
            const b = tw.w8[r * W + k];
            const mag = std.math.ldexp(@as(f32, 1.0) + @as(f32, @floatFromInt(b & 7)) / 8.0, @as(i32, (b >> 3) & 15) - 7);
            try testing.expectEqual(if (b & 0x80 != 0) -mag * sc8 else mag * sc8, v);
        }
    }
    // The wkv: random e4m3 words (no NaN code) and e8m0 exponents near 2^-4.
    const wb = try gpa.alignedAlloc(u8, .@"4", N * K);
    defer gpa.free(wb);
    for (wb) |*b| b.* = @as(u8, rng.uintLessThan(u8, 2)) << 7 | (2 + rng.uintLessThan(u8, 12)) << 3 | rng.uintLessThan(u8, 8);
    const wsb = try gpa.alloc(u8, N * (K / 32));
    defer gpa.free(wsb);
    for (wsb) |*b| b.* = 120 + rng.uintLessThan(u8, 7);
    const w = mlx.mlx_array_new_data(wb.ptr, &[_]c_int{ ci(N), ci(K / 4) }, 2, .uint32);
    defer free(w);
    const wsc = mlx.mlx_array_new_data(wsb.ptr, &[_]c_int{ ci(N), ci(K / 32) }, 2, .uint8);
    defer free(wsc);
    const base: usize = 4;
    const h4c = try recordsArray(gpa, tw.h4, base);
    defer free(h4c);
    const h4g = geoArray(.{ .w_base = base, .w_stride = RB, .s_base = base, .s_stride = RB });
    defer free(h4g);
    const w8c = mlx.mlx_array_new_data(tw.w8.ptr, &[_]c_int{ci(n * W / 4)}, 1, .uint32);
    defer free(w8c);
    const s8c = mlx.mlx_array_new_data(tw.s8.ptr, &[_]c_int{ci(n * W / 32)}, 1, .uint8);
    defer free(s8c);
    const w8g = geoArray(.{ .w_base = 0, .w_stride = W, .s_base = 0, .s_stride = W / 32 });
    defer free(w8g);
    const MX: ekv.Table = .{ .hd = W, .tb = 8 };
    const perm = try gpa.alloc(u32, n);
    defer gpa.free(perm);
    for (perm, 0..) |*v, i| v.* = @intCast(i);
    rng.shuffle(u32, perm);
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var bad: usize = 0;
    // The rows kernel at R = 1..6 (R = 1 with the slot kernel off), then the slot kernel without and with the cache.
    for (0..max_r + 2) |case| {
        const R: usize = if (case < max_r) case + 1 else 1;
        const ia = try sc.keep(idsArray(perm[0 .. R * NC]));
        var kv: [2]A = undefined;
        var vals: [2]A = .{ .{ .ctx = null }, .{ .ctx = null } };
        for ([_]ekv.Table{ H4, MX }, [_]A{ h4c, w8c }, [_]A{ h4c, s8c }, [_]A{ h4g, w8g }, 0..) |t, c, s, g, i| {
            if (case < max_r) {
                const sw = env.override(.DS41_HINT8_ENGRAM_KV_SLOTS, "0");
                defer sw.restore();
                kv[i] = (try ekv.launch(&sc, t, R, c, s, ia, g, w, wsc)) orelse return error.Declined;
            } else {
                const cache: ?ekv.Kvc = if (case == max_r + 1) blk: {
                    var plan: [NC]u32 = undefined;
                    for (&plan, 0..) |*p, j| p.* = @intCast(j);
                    const zeros = try gpa.alloc(f32, NC * N);
                    defer gpa.free(zeros);
                    @memset(zeros, 0);
                    vals[i] = try sc.keep(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ NC, ci(N) }, 2, .float32));
                    break :blk .{ .plan = try sc.keep(idsArray(&plan)), .vals = vals[i] };
                } else null;
                kv[i] = (try ekv.launchSlots(&sc, t, c, s, ia, g, w, wsc, cache)) orelse return error.Declined;
            }
        }
        const a = try f32Bits(kv[0]);
        defer testing.allocator.free(a);
        const b = try f32Bits(kv[1]);
        defer testing.allocator.free(b);
        var d = sameBits(a, b);
        if (vals[0].ctx != null) {
            const va = try f32Bits(vals[0]);
            defer testing.allocator.free(va);
            const vb = try f32Bits(vals[1]);
            defer testing.allocator.free(vb);
            d += sameBits(va, vb);
        }
        std.debug.print("[hint4xl-gpu] wkv {s} R={d}: {d} outputs differ from the mxfp8 twin's\n", .{ if (case < max_r) "rows kernel" else if (case == max_r) "slot kernel" else "slot kernel, cache stores", R, d });
        bad += d;
    }
    // Plant: the first id's record with its first code byte's nibbles swapped (two different levels).
    const planted = try gpa.dupe(u8, tw.h4);
    defer gpa.free(planted);
    const r0 = perm[0];
    var at: usize = r0 * RB;
    while (planted[at] >> 4 == planted[at] & 15 or hint4xl.lut[planted[r0 * RB + W / 2 + (at - r0 * RB) / 8]][planted[at] & 15] == hint4xl.lut[planted[r0 * RB + W / 2 + (at - r0 * RB) / 8]][planted[at] >> 4]) at += 1;
    planted[at] = planted[at] >> 4 | planted[at] << 4;
    const pc = try recordsArray(gpa, planted, base);
    defer free(pc);
    const ia = try sc.keep(idsArray(perm[0 .. 2 * NC]));
    const kp = (try ekv.launch(&sc, H4, 2, pc, pc, ia, h4g, w, wsc)) orelse return error.Declined;
    const kt = (try ekv.launch(&sc, MX, 2, w8c, s8c, ia, w8g, w, wsc)) orelse return error.Declined;
    const pa = try f32Bits(kp);
    defer testing.allocator.free(pa);
    const pb = try f32Bits(kt);
    defer testing.allocator.free(pb);
    const pd = sameBits(pa, pb);
    std.debug.print("[hint4xl-gpu] wkv plant (a code byte's nibbles swapped): {d} outputs differ\n", .{pd});
    try testing.expectEqual(@as(usize, 0), bad);
    try testing.expect(pd > 0);
}

test "dsv41 engram hint4xl gpu: a held HINT4XL table wraps as one GPU buffer bound as codes and scales, the fused wkv serves it (kvServes, the slot kernel's table), the held write by id is the write over the rows copied out of it bit for bit (R = 1..6), its rows by id are the host decode; ids one row off differ; records off 4-byte alignment are refused" {
    if (!gpuOk()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 0, .hi = 1, .ctx = 8, .fused = true });
    defer fx.deinit();
    const m = fx.m;
    const s = mlx.gpuStream();
    const d = m.cfg.hidden_size;
    const hc = m.cfg.dsv4_hc_mult;
    const N = (hc + 1) * d;
    const ew = try fx.normal(&.{ ci(N), ci(K) }, .bfloat16, 0, 0.02);
    defer free(ew);
    const eq = try fixture.quantize(ew, 32, 8, "mxfp8");
    defer for (eq) |q| if (q.ctx != null) free(q);
    const qk = try fx.normal(&.{ ci(hc), ci(d) }, .float32, 0.5, 0.2);
    defer free(qk);
    var prng = std.Random.DefaultPrng.init(0x4A13);
    const rng = prng.random();
    const n_rows: usize = 5000;
    const recs = try boundaryRows(gpa, n_rows, rng);
    defer gpa.free(recs);
    const page = std.heap.pageSize();
    const base: usize = 4096 + 1044;
    const mem = try std.posix.mmap(null, std.mem.alignForward(usize, base + n_rows * RB, page), .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mem);
    @memcpy(mem[base..][0 .. n_rows * RB], recs);
    const tbl: engram.Table = .{ .fd = -1, .rows = n_rows, .head_dim = W, .mode = .gguf, .bits = 4, .group_size = 16, .w_off = base, .w_stride = RB, .wlen = RB, .s_off = 0, .s_stride = 0, .slen = 0, .hint4xl = true };
    var e: dsv41.EngramLayer = .{ .layer = 0, .wkv = .{ .w = eq[0], .s = eq[1], .b = eq[2], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } }, .qk = qk, .table = tbl };
    e.table.held[0] = mem;
    defer e.table.held[0] = &.{};
    // Off 4-byte alignment: refused by the owner, so never wrapped.
    var off = e;
    off.table.w_off = base + 2;
    try testing.expect(ekv.tableOf(&off.table) == null);
    try testing.expect(!fuse.wrapHeld(&off));
    try testing.expect(off.gpu == null);
    const kt = ekv.tableOf(&e.table) orelse return error.NotServed;
    try testing.expectEqual(ekv.Fmt.hint4xl, kt.fmt);
    std.debug.print("[hint4xl-gpu] Metal's largest buffer {d} bytes; the release's larger table {d}\n", .{ mlx.maxBufferLength(), @as(u64, 384016682) * RB });
    try testing.expect(fuse.wrapHeld(&e));
    defer {
        _ = mlx.mlx_synchronize(s);
        fuse.unwrap(&e);
    }
    const g = e.gpu.?;
    var sc = dsv41.Scope.init(gpa, s);
    defer sc.deinit();
    var bad: usize = 0;
    var plant_same: usize = 0;
    for (1..7) |R| {
        try testing.expect(fuse.kvServes(m, &e, R));
        // Two tables' ids interleaved as `Hash.rows` lays them out, this one the second.
        const ids = try gpa.alloc(u32, R * 2 * NC);
        defer gpa.free(ids);
        for (ids) |*v| v.* = rng.uintLessThan(u32, @intCast(n_rows - 1));
        const x = try sc.keep(try fx.normal(&.{ ci(R), ci(hc), ci(d) }, .bfloat16, 0, 1));
        // The same rows copied out, in order, read by the same kernel at base 0.
        const copied = try gpa.alloc(u8, R * NC * RB);
        defer gpa.free(copied);
        var seq: [6 * NC]u32 = undefined;
        for (0..R) |r| for (0..NC) |j| {
            const id = ids[(r * 2 + 1) * NC + j];
            @memcpy(copied[(r * NC + j) * RB ..][0..RB], recs[id * RB ..][0..RB]);
            seq[r * NC + j] = @intCast(r * NC + j);
        };
        const cc = try sc.keep(try recordsArray(gpa, copied, 0));
        const cg = try sc.keep(geoArray(.{ .w_base = 0, .w_stride = RB, .s_base = 0, .s_stride = RB }));
        const kv = (try ekv.launch(&sc, kt, R, cc, cc, try sc.keep(idsArray(seq[0 .. R * NC])), cg, e.wkv.w, e.wkv.s)) orelse return error.Declined;
        const want = try dsv41.engramGate(&sc, m, e.qk, x, kv);
        const got = (try fuse.heldWrite(&sc, m, &e, ids, 2, 1, NC, 0, R, x)) orelse return error.Declined;
        // Plant: every id one row on.
        for (ids) |*v| v.* += 1;
        const plant = (try fuse.heldWrite(&sc, m, &e, ids, 2, 1, NC, 0, R, x)) orelse return error.Declined;
        const wa = try f32Bits(want);
        defer testing.allocator.free(wa);
        const ga = try f32Bits(got);
        defer testing.allocator.free(ga);
        const pa = try f32Bits(plant);
        defer testing.allocator.free(pa);
        const dd = sameBits(ga, wa);
        const dp = sameBits(pa, wa);
        std.debug.print("[hint4xl-gpu] held write R={d}: {d} values differ from the copied rows' write; ids one row on {d}\n", .{ R, dd, dp });
        bad += dd;
        if (dp == 0) plant_same += 1;
    }
    // The held rows by id, as the verify's kv made ahead gathers them.
    const ids = try gpa.alloc(u32, 64 * NC);
    defer gpa.free(ids);
    for (ids) |*v| v.* = rng.uintLessThan(u32, @intCast(n_rows));
    const gw = ekv.geoOf(&e.table);
    const rows = (try ekv.gatherRows(&sc, kt, g[0], g[1], try sc.keep(idsArray(ids)), try sc.keep(geoArray(gw)))) orelse return error.Declined;
    const rb = try bitsOf(gpa, rows);
    defer gpa.free(rb);
    const dr = differFromHost(rb, recs, ids);
    std.debug.print("[hint4xl-gpu] held rows: {d} of {d} values differ from the host decode\n", .{ dr, rb.len });
    try testing.expectEqual(@as(usize, 0), bad);
    try testing.expectEqual(@as(usize, 0), plant_same);
    try testing.expectEqual(@as(usize, 0), dr);
}

test "dsv41 unconditional residency (spec-off / no warmup): wrapHeld Engram + >=64 KiB owned weights are wired at applyWiredPolicy with zero GPU dispatch" {
    if (!gpuOk()) return error.SkipZigTest;
    // Prime wired policy on a clean cache before snapshotting `before`: on Stock MLX libmlx's
    // wired limit starts at 0 until applyWiredPolicy(), and clearing pooled buffers prevents
    // earlier tests' cached slabs from evicting mid-test under MLX_SERVE_WIRED=fit.
    _ = mlx.mlx_clear_cache();
    _ = mlx.applyWiredPolicy();
    const before = mlx.wiredResidency() orelse return error.SkipZigTest;
    if (before.limit == 0) return error.SkipZigTest;

    const gpa = testing.allocator;
    const page = std.heap.pageSize();
    const mib: usize = 1024 * 1024;
    const nil_arr: A = .{ .ctx = null };

    // 1. Held HINT4XL Engram table wrapped via fuse.wrapHeld (exact path of 113.7 GB Engram tables).
    const n_rows: usize = 512;
    const base: usize = 4096;
    const pad = std.mem.alignForward(usize, base + n_rows * RB, page);
    const mem = try std.posix.mmap(null, pad, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mem);
    @memset(mem, 0x33);

    const tbl: engram.Table = .{
        .fd = -1,
        .rows = n_rows,
        .head_dim = W,
        .mode = .gguf,
        .bits = 4,
        .group_size = 16,
        .w_off = base,
        .w_stride = RB,
        .wlen = RB,
        .s_off = 0,
        .s_stride = 0,
        .slen = 0,
        .hint4xl = true,
    };
    var e: dsv41.EngramLayer = .{
        .layer = 1,
        .wkv = .{ .w = nil_arr, .s = nil_arr, .b = nil_arr, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } },
        .qk = nil_arr,
        .table = tbl,
    };
    e.table.held[0] = mem;
    defer e.table.held[0] = &.{};
    try testing.expect(fuse.wrapHeld(&e));
    defer fuse.unwrap(&e);

    // 2. Host-copied >=64 KiB weight (.owned_buf, exact path of stored HINT8 trunk & engram_ids.map).
    const owned_len = 2 * mib;
    const owned_host = try gpa.alloc(u8, owned_len);
    defer gpa.free(owned_host);
    @memset(owned_host, 0x77);
    const owned_arr = mlx.mlx_array_new_data(owned_host.ptr, &[_]c_int{@intCast(owned_len)}, 1, .uint8);
    try testing.expect(owned_arr.ctx != null);
    defer _ = mlx.mlx_array_free(owned_arr);

    // 3. Apply wired policy + trivial 1+1 eval (exact `wireLoaded` sequence) with ZERO model
    //    forward and ZERO DSpark warm-up: both the wrapped Engram buffer and the >=64 KiB owned
    //    weight MUST be tracked and wired.
    const r = mlx.applyWiredPolicy();
    const one = mlx.mlx_array_new_float(1.0);
    defer free(one);
    var sum = mlx.mlx_array_new();
    defer free(sum);
    try mlx.check(mlx.mlx_add(&sum, one, one, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(sum));
    const after = mlx.wiredResidency() orelse r.residency orelse return error.TestUnexpectedResult;
    const expected_delta = pad + owned_len;
    std.debug.print("[residency-test] before=({d}/{d}) after=({d}/{d}) expected_delta={d} (pad={d} owned={d})\n", .{
        before.wired, before.tracked, after.wired, after.tracked, expected_delta, pad, owned_len,
    });
    try testing.expect(after.tracked >= before.tracked + expected_delta);
    try testing.expect(after.wired >= before.wired + expected_delta);
    try testing.expectEqual(after.tracked, after.wired);
}

