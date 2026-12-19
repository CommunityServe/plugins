//! `NVFP4_DS41_FLASH_ATTN` (read at load; unset, empty or `1`: on; `0`: off, the exact gather served; anything
//! else is refused by name): a wide prompt layer's attention span as one kernel (kernels/attn_flash.metal) in place of
//! the gather's three launches (qk_t, sm, pv) and the ring's scores and probabilities (scratch_attn.zig).
//!
//! One threadgroup is a query row and `hgn` groups of 16 heads, which share the row's keys (one KV head; the keys are the
//! values). The keys go in blocks of 128 (the window's rows, then the picks in their order); per block each simdgroup
//! scores its 32 keys for its 16 heads on the tensor units, the block's max joins the running max, exp(scale * s - m)
//! goes to threadgroup memory as f16, and the simdgroup accumulates its 128 output dims over the block, its f32
//! accumulator scaled by exp(m_old - m_new). The sink starts the state (m = sink, l = 1). Epilogue: O / l, the last 64
//! dims inverse-roped, stored grouped, or straight into the run region as pv's heads twin does.
//!
//! NOT exact: the probabilities round to f16 against the running max before the division (the gather's sm divides
//! first), the accumulator is rescaled in f32, and the sum's order differs.
//!
//! `NVFP4_DS41_FLASH_TRIM` (read at load; unset or empty: on with FLASH_ATTN; 0 off; =1 refuses FLASH_ATTN=0 by
//! name): the same kernel's FA_TRIM text (`plan.definesTrim`): the block max over the raw scores, scaled once, and
//! 8-byte output stores; FLASH_ATTN's values word for word, the same launches.
//! `NVFP4_DS41_FLASH_PSUM` (read at load; =1 on, unset, empty or 0 off; refuses FLASH_ATTN=0 by name): the same
//! kernel with l summing the f16 P the accumulator takes (`plan.definesPsum`): nearer float64, the same launches.

const std = @import("std");
pub const plan = @import("flash_plan.zig");
pub const Mode = plan.Mode;
pub const Error = plan.Error;
pub const parse = plan.parse;
pub const hgn = plan.hgn;
pub const source = plan.source;
pub const i8_source = plan.i8_source;
pub const regionTwin = plan.regionTwin;
pub const i8RegionTwin = plan.i8RegionTwin;
const base_header = @import("../decode/attn.zig").HEADER;
pub const i8_quant_header_1s = "#define FA_I8_QUANT_BODY 1\n#define FA_I8_SPLIT_ROPE 0\n";
pub const i8_quant_header_2s = "#define FA_I8_QUANT_BODY 1\n#define FA_I8_SPLIT_ROPE 1\n";
pub const i8_header_1s = base_header ++ "#define FA_I8_SPLIT_ROPE 0\n";
pub const i8_header_2s = base_header ++ "#define FA_I8_SPLIT_ROPE 1\n";

/// `NVFP4_DS41_FLASH_I8_ROPE`: fuse RoPE into `quantAttnD512Rope` (0-ULP, -5.74 GB DRAM; default ON under ZERO_MLX=1).
pub fn i8RopeOn() bool {
    if (std.c.getenv("NVFP4_DS41_FLASH_I8_ROPE")) |raw| {
        return raw[0] == '1' and raw[1] == 0;
    }
    return @import("mlx_serve").zeroMlxEnabled();
}
/// NVFP4_DS41_FLASH_TRIM's header: the attention header and `plan.definesTrim`.
pub const header_trim = base_header ++ plan.definesTrim(0);
/// NVFP4_DS41_FLASH_PSUM's header: the attention header and `plan.definesPsum`.
pub const header_psum = base_header ++ plan.definesPsum(0);
/// Both switches' header.
pub const header_trim_psum = base_header ++ plan.defines(true, true, 0);

/// Off until the plugin's load configures it (on unless the setting says otherwise): a harness that loads the model
/// without the plugin's configure keeps the gather's words.
/// This file's process state.
const State = struct {
    mode: Mode = .off,
    explicit: bool = false,
    /// NVFP4_DS41_FLASH_TRIM: the kernel built with `header_trim`.
    trim: bool = false,
    /// NVFP4_DS41_FLASH_PSUM: the kernel built with `header_psum`.
    psum: bool = false,
    /// NVFP4_DS41_FLASH_HGN=1|2|4: head-groups per threadgroup (default 2 under ZERO_MLX=1, else plan.hgn = 4).
    active_hgn: c_int = plan.hgn,
    /// NVFP4_DS41_FLASH_I8=0|1|2: 0=off, 1=INT8 NAX 1-scale (7.5 KiB SMEM), 2=INT8 NAX 2-scale nope+rope (13 KiB SMEM).
    i8_mode: u8 = 0,
    configured: bool = false,
};
pub var plugin_state: State = .{};
pub inline fn ps() *State {
    return &plugin_state;
}

fn envHgn() c_int {
    if (std.c.getenv("NVFP4_DS41_FLASH_HGN")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return plan.parseHgn(s);
    }
    return if (@import("mlx_serve").zeroMlxEnabled()) 2 else plan.hgn;
}

pub fn activeHgn() c_int {
    if (ps().mode != .on) return plan.hgn;
    return ps().active_hgn;
}

fn envI8Mode() u8 {
    if (std.c.getenv("NVFP4_DS41_FLASH_I8")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t");
        if (s.len > 0) {
            if (std.mem.eql(u8, s, "1")) return 1;
            if (std.mem.eql(u8, s, "2")) return 2;
            return 0;
        }
    }
    const exact = if (std.c.getenv("NVFP4_DS41_EXACT")) |p| blk: {
        const t = std.mem.trim(u8, std.mem.span(p), " \t");
        break :blk t.len > 0 and !std.mem.eql(u8, t, "0");
    } else false;
    const explicit_lossless = if (std.c.getenv("NVFP4_DS41_PRECISION")) |p|
        std.mem.eql(u8, std.mem.trim(u8, std.mem.span(p), " \t"), "lossless")
    else
        false;
    return if (@import("mlx_serve").zeroMlxEnabled() and !exact and !explicit_lossless) 1 else 0;
}

pub fn i8Mode() u8 {
    if (ps().mode != .on) return 0;
    return ps().i8_mode;
}

pub fn configure(value: ?[]const u8, trim: plan.Trim, psum: bool) Error!void {
    const mode = try parse(value);
    if (trim == .on and mode == .off) return error.FlashTrimOff;
    if (psum and mode == .off) return error.FlashPsumOff;
    ps().mode = mode;
    ps().explicit = plan.explicitOn(value);
    ps().trim = trim != .off and mode != .off;
    ps().psum = psum;
    ps().active_hgn = if (mode != .off) envHgn() else plan.hgn;
    ps().i8_mode = if (mode != .off) envI8Mode() else 0;
    ps().configured = true;
}

/// The flash kernel's header and name as the switches build it (`heads`: its heads-region twin's name).
pub fn header() [*:0]const u8 {
    const hdrs = [2][2][*:0]const u8{
        .{ base_header, header_psum },
        .{ header_trim, header_trim_psum },
    };
    return hdrs[@intFromBool(ps().trim)][@intFromBool(ps().psum)];
}
pub fn kernelName(heads: bool) [*:0]const u8 {
    const names = [2][2][2][*:0]const u8{
        .{
            .{ "dsv41_attn_flash", "dsv41_attn_flash_heads" },
            .{ "dsv41_attn_flash_psum", "dsv41_attn_flash_psum_heads" },
        },
        .{
            .{ "dsv41_attn_flash_trim", "dsv41_attn_flash_trim_heads" },
            .{ "dsv41_attn_flash_trim_psum", "dsv41_attn_flash_trim_psum_heads" },
        },
    };
    return names[@intFromBool(ps().trim)][@intFromBool(ps().psum)][@intFromBool(heads)];
}
