//! The drafter's one-launch row selection's byte test (`dfly_rows.compact` against `dfly.sortedRows`, MLX's ArgPartition, and a host oracle of
//! the stable order), on the GPU.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const dfly = @import("dfly.zig");
const dfly_rows = @import("dfly_rows.zig");
const gt = @import("gpu_tests.zig");

const gpa = std.heap.c_allocator;
const testing = std.testing;

/// `x` (uint32 or bool) as uint32 words on the host (in `a`).
fn words(a: std.mem.Allocator, x: ops.Array) ![]u32 {
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const y = try g.contiguous(try g.astype(x, .uint32));
    try ops.eval(y);
    return a.dupe(u32, (mlx.mlx_array_data_uint32(y) orelse return error.NoData)[0..mlx.mlx_array_size(y)]);
}

const Pattern = enum { first, last, stride, blocks4, lcg };

/// Mask `out` (`P` positions) with `nt` trues laid out by `pat` (deterministic).
fn fillMask(out: []u32, nt: usize, pat: Pattern) void {
    const p = out.len;
    @memset(out, 0);
    if (nt == 0) return;
    switch (pat) {
        .first => @memset(out[0..nt], 1),
        .last => @memset(out[p - nt ..], 1),
        .stride => {
            const step = p / nt;
            for (0..nt) |i| out[i * step] = 1;
        },
        .blocks4 => {
            // groups of 4 (the indexer's compress ratio), the groups spread over the range
            const groups = (nt + 3) / 4;
            const gstep = (p / 4) / groups;
            var left = nt;
            for (0..groups) |gi| for (0..4) |j| if (left > 0) {
                out[gi * gstep * 4 + j] = 1;
                left -= 1;
            };
        },
        .lcg => {
            var x: u64 = 0x9e3779b97f4a7c15 ^ (p * 31 + nt);
            var left = nt;
            while (left > 0) {
                x = x *% 6364136223846793005 +% 1442695040888963407;
                const i: usize = @intCast((x >> 33) % p);
                if (out[i] == 0) {
                    out[i] = 1;
                    left -= 1;
                }
            }
        },
    }
}

// Bar: for every case (P positions from 1,025 to 70,001, w from 1 to P - 1, 0 .. P trues in five layouts), the kernel's
// idx and valid words equal MLX's (`dfly.sortedRows`: ArgPartition, MLX's stable merge sort) and the host oracle's (the
// trues ascending, then the falses ascending; the first w): 0 differing words, and MLX's own words are the oracle's (the
// stability the kernel relies on). Red: with the trues reversed (fault 1) the idx words move wherever 2+ trues fall in the first w.
test "hy4f gpu: dfly rows: the one-launch compaction writes MLX's ArgPartition words (idx, valid) for every mask, as the stable order says; a planted reversal moves them" {
    if (gt.skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { p: usize, w: usize };
    const cases = [_]Case{ .{ .p = 1025, .w = 1 }, .{ .p = 2049, .w = 2048 }, .{ .p = 4096, .w = 2048 }, .{ .p = 5000, .w = 777 }, .{ .p = 17489, .w = 2048 }, .{ .p = 17500, .w = 2048 }, .{ .p = 70001, .w = 2048 }, .{ .p = 2048 + 1023, .w = 3070 } };
    var total: usize = 0;
    var red_moved: usize = 0;
    var red_cases: usize = 0;
    for (cases) |cs| {
        const nts = [_]usize{ 0, 1, 2, cs.w / 2, cs.w -| 1, cs.w, @min(cs.w + 1, cs.p), cs.p / 2, cs.p };
        for (nts) |nt| inline for (comptime std.enums.values(Pattern)) |pat| {
            const mask = try a.alloc(u32, cs.p);
            fillMask(mask, nt, pat);
            // the host oracle
            const want_idx = try a.alloc(u32, cs.w);
            const want_valid = try a.alloc(u32, cs.w);
            var r: usize = 0;
            for (0..2) |pass| for (mask, 0..) |v, i| {
                if ((v != 0) != (pass == 0)) continue;
                if (r < cs.w) {
                    want_idx[r] = @intCast(i);
                    want_valid[r] = v;
                }
                r += 1;
            };
            var g = ops.Graph.init(gpa, mlx.gpuStream());
            defer g.deinit();
            const flat = try g.astype(try g.fromSlice(u32, mask, &.{@intCast(cs.p)}), .bool_);
            const w: c_int = @intCast(cs.w);
            const mx = try dfly.sortedRows(&g, flat, w);
            const kr = try dfly_rows.compact(&g, flat, w, .none);
            const red = try dfly_rows.compact(&g, flat, w, .reversed);
            const got = .{ try words(a, mx.idx), try words(a, mx.valid), try words(a, kr.idx), try words(a, kr.valid), try words(a, red.idx) };
            var differ: usize = 0;
            for (0..cs.w) |i| {
                differ += @intFromBool(got[0][i] != want_idx[i]) + @intFromBool(got[1][i] != want_valid[i]);
                differ += @intFromBool(got[2][i] != got[0][i]) + @intFromBool(got[3][i] != got[1][i]);
            }
            if (differ != 0) std.debug.print("hy4f dfly rows bytes FAIL P={d} w={d} trues={d} {s}: {d} words differ\n", .{ cs.p, cs.w, nt, @tagName(pat), differ });
            try testing.expectEqual(@as(usize, 0), differ);
            total += 2 * cs.w;
            if (@min(nt, cs.w) >= 2) {
                red_cases += 1;
                var moved: usize = 0;
                for (0..cs.w) |i| moved += @intFromBool(got[4][i] != got[0][i]);
                red_moved += @intFromBool(moved > 0);
            }
        };
    }
    std.debug.print("hy4f dfly rows bytes cases={d} words={d} differ=0 (kernel = MLX ArgPartition = stable-order oracle); red (trues reversed) moved idx in {d}/{d} cases with 2+ trues in the first w\n", .{ cases.len * 9 * 5, total, red_moved, red_cases });
    try testing.expectEqual(red_cases, red_moved);
}
