//! The Metal kernels of Hy4.1-flash and their launchers. Each launcher returns null where it does not serve a call, and the plain path in
//! MLX operations runs: that path is the reference of all of them.

pub const ahead = @import("ahead.zig");
pub const attn = @import("attn.zig");
pub const engram = @import("engram.zig");
pub const expert12 = @import("expert12.zig");
pub const experts = @import("experts.zig");
pub const five = @import("five.zig");
pub const hc = @import("hc.zig");
pub const head = @import("head.zig");
pub const head4 = @import("head4.zig");
pub const indexer = @import("indexer.zig");
pub const keys = @import("keys.zig");
pub const packed12 = @import("packed12.zig");
pub const router_wide = @import("router_wide.zig");
pub const small = @import("small.zig");
pub const small_wide = @import("small_wide.zig");
pub const waits = @import("waits.zig");
pub const Packed = @import("launch.zig").Packed;
pub const ready = @import("launch.zig").ready;

test {
    _ = ahead;
    _ = attn;
    _ = @import("attn_test.zig");
    _ = engram;
    _ = @import("engram_test.zig");
    _ = expert12;
    _ = experts;
    _ = @import("experts_test.zig");
    _ = five;
    _ = @import("five_test.zig");
    _ = hc;
    _ = @import("hc_test.zig");
    _ = head;
    _ = head4;
    _ = @import("head4_test.zig");
    _ = indexer;
    _ = @import("indexer_test.zig");
    _ = keys;
    _ = @import("launch_test.zig");
    if (@import("launch.zig").rings) _ = @import("ring_test.zig");
    if (@import("launch.zig").rings) _ = @import("waits_test.zig");
    _ = packed12;
    _ = router_wide;
    _ = @import("router_wide_test.zig");
    _ = small;
    _ = @import("small_test.zig");
    _ = small_wide;
    _ = @import("small_wide_test.zig");
    _ = waits;
}
