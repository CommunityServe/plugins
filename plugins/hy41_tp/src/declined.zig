//! The calls that a kernel left to the plain path. That path gives the same numbers many times slower, so each reason is logged once.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");

pub const Kernel = enum { attention, kv_rows, picks, index_rows, route, experts, streams, engram_gate, engram_hash };

fn Why(comptime k: Kernel) type {
    return switch (k) {
        .attention, .kv_rows => fast.attn.Refusal,
        .picks, .index_rows => fast.indexer.Refusal,
        .route, .experts => fast.experts.Refusal,
        .streams => fast.hc.Refusal,
        .engram_gate, .engram_hash => fast.engram.Refusal,
    };
}

/// The reasons so far, and whether one of the kit's kernels declined a call that ours would take.
pub fn Seen(comptime k: Kernel) type {
    return struct { why: std.EnumSet(Why(k)) = .empty, kit: bool = false };
}

pub fn seen(comptime k: Kernel) *Seen(k) {
    const S = struct {
        var all: Seen(k) = .{};
    };
    return &S.all;
}

/// `why` is null where the kernel would take the call but one of the kit's inside it did not.
pub fn note(comptime k: Kernel, why: ?Why(k)) void {
    const s = seen(k);
    if (why) |reason| {
        if (!s.why.contains(reason)) kit.log.info("hy41_tp: {t}: plain path, {t}\n", .{ k, reason });
        s.why.insert(reason);
    } else {
        if (!s.kit) kit.log.warn("hy41_tp: {t}: a kernel of the kit declined\n", .{k});
        s.kit = true;
    }
}
