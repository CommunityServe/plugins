//! Inkling 2's visit as a few kernels around the matmuls. A one-row visit is bound by the launches on its critical
//! path, a prompt's rows by the passes over their arrays, not by the weights' bytes: each kernel here stands for a
//! whole op chain of `layers.zig`, which stays the reference and serves a CPU stream, batched slots and any dtype
//! outside the kernels' set.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx_serve").mlx;
const ops = @import("mlx_serve").mlx_ops;
const kernelSource = @import("../compat/kernel_source.zig").source;
const block = @import("../compat/block.zig");
const kv = @import("../compat/kv.zig");
const abi = @import("mlx_serve").abi.plugin;
const sdk_host = @import("mlx_serve").host;
const band = @import("../compat/sliding.zig");
const slot_state = @import("../compat/state.zig");
const sdpaSinks = @import("../compat/sdpa_sinks.zig").sdpaSinks;
const moe_fp4 = @import("mlx_serve").blocks.moe.moe_fp4;
const mxfp8 = @import("mlx_serve").blocks.qmm.mxfp8_qmv;
const log = @import("mlx_serve").log;
const rel = @import("../compat/inkling_attn.zig");
const layers = @import("layers.zig");
const experts_i8 = @import("experts_i8.zig");
const relnax_q8 = @import("relnax_q8.zig");
const pf_int8 = @import("pf_int8.zig");
const hint8_trunk = @import("hint8_trunk.zig");
const load_plan = @import("load_plan.zig");
const turbonax = @import("turbonax");
const w8a8 = @import("mlx_serve").blocks.dit.w8a8;
const int8_attn = @import("mlx_serve").blocks.dit.int8_attn;
const MoeBank = @import("mlx_serve").bases.blocks.moe.Bank;

/// Every lever's value: the serving load's settings (`settings.zig`). A dispatch site reads a lever only by
/// `registry.take`, which evaluates the row's one gate on the running forward's facts (`registry.Fwd`).
const registry = @import("../../config.zig").registry;

/// The handle type `registry.take(.ID)` returns, from its optional.
fn LeverOf(comptime T: type) type {
    return @typeInfo(T).optional.child;
}
const verifyQmmNaxAvailable = @import("mlx_serve").blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable;
const gnax = @import("mlx_serve").blocks.moe.gather_qmm_nax;
const config = @import("../../config.zig");
const Config = config.Config;

pub const ForwardProfile = struct {
    pre_ns: u64 = 0,
    prep_ns: u64 = 0,
    attend_slide_ns: u64 = 0,
    attend_global_ns: u64 = 0,
    attend_slide_append_ns: u64 = 0,
    attend_global_append_ns: u64 = 0,
    o_proj_ns: u64 = 0,
    mid_post_ns: u64 = 0,
    moe_route_ns: u64 = 0,
    moe_conv_ns: u64 = 0,
    moe_rf_tile_ns: u64 = 0,
    moe_rf_gather_ns: u64 = 0,
    moe_rf_gu_ns: u64 = 0,
    moe_rf_b64_ns: u64 = 0,
    moe_rf_dn_ns: u64 = 0,
    moe_nvfp4_gu_ns: u64 = 0,
    moe_nvfp4_dn_ns: u64 = 0,
    moe_few_ups_ns: u64 = 0,
    moe_few_downs_ns: u64 = 0,
    moe_few_tail_ns: u64 = 0,
    moe_sum_ns: u64 = 0,
    conv_state_ns: u64 = 0,
    final_head_ns: u64 = 0,
    dflash_ns: u64 = 0,
    pre_streams_ns: u64 = 0,
    pre_gdown_ns: u64 = 0,
    pre_gmm_ns: u64 = 0,
    pre_norm_ns: u64 = 0,
    pre_qkv_ns: u64 = 0,
    mid_kern_ns: u64 = 0,
    mid_gdown_ns: u64 = 0,
    mid_gmm_ns: u64 = 0,
    mid_norm_ns: u64 = 0,
    mid_router_ns: u64 = 0,
    gate_rank: c_int = 0,
    visits: u32 = 0,
    rf_visits: u32 = 0,
    nvfp4_visits: u32 = 0,
    conv_layers: u32 = 0,
    slide_visits: u32 = 0,
    global_visits: u32 = 0,

    pub fn nowNs() u64 {
        const ns = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .boot).toNanoseconds();
        return if (ns > 0) @intCast(ns) else 0;
    }

    pub fn syncEval(arrs: []const Array) void {
        var buf: [8]Array = undefined;
        var n: usize = 0;
        for (arrs) |a| {
            if (a.ctx != null and n < buf.len) {
                buf[n] = a;
                n += 1;
            }
        }
        if (n > 0) {
            ops.evalMany(buf[0..n]) catch {};
        } else {
            _ = mlx.mlx_synchronize(mlx.gpuStream());
        }
    }

    pub fn sumNs(self: *const ForwardProfile) u64 {
        return self.pre_ns + self.prep_ns + self.attend_slide_ns + self.attend_global_ns +
            self.o_proj_ns + self.mid_post_ns + self.moe_route_ns + self.moe_conv_ns +
            self.moe_rf_tile_ns + self.moe_rf_gather_ns + self.moe_rf_gu_ns + self.moe_rf_b64_ns + self.moe_rf_dn_ns +
            self.moe_nvfp4_gu_ns + self.moe_nvfp4_dn_ns +
            self.moe_few_ups_ns + self.moe_few_downs_ns + self.moe_few_tail_ns +
            self.moe_sum_ns + self.conv_state_ns + self.final_head_ns + self.dflash_ns;
    }
};

/// The running forward's profile, or null. Thread-local, like `active_split_meta`: a forward points it at its own stack
/// frame, so forwards of two loads on two threads never read each other's.
pub threadlocal var active_prof: ?*ForwardProfile = null;

pub const SplitMetaSlot = struct {
    valid: bool = false,
    key: [37]i32 = undefined,
    arr: Array = .{},
};

pub const SplitMetaSlot85 = struct {
    valid: bool = false,
    key: [85]i32 = undefined,
    arr: Array = .{},
};

pub const SplitMetaCache = struct {
    g: ?*Graph = null,
    batches: [2][4]SplitMetaSlot = @splat(@splat(.{})),
    slots85: [2]SplitMetaSlot85 = @splat(.{}),

    pub fn getOrCreate(self: *SplitMetaCache, g: *Graph, is_global: bool, key: *const [37]i32) !Array {
        return self.getOrCreateBatch(g, is_global, 0, key);
    }

    pub fn getOrCreateBatch(self: *SplitMetaCache, g: *Graph, is_global: bool, batch_idx: usize, key: *const [37]i32) !Array {
        if (batch_idx >= self.batches[0].len) return g.fromSlice(i32, key, &.{37});
        const slot = &self.batches[@intFromBool(is_global)][batch_idx];
        if (slot.valid and std.mem.eql(i32, &slot.key, key)) return slot.arr;
        const alloc_g = self.g orelse g;
        const arr = try alloc_g.fromSlice(i32, key, &.{37});
        slot.key = key.*;
        slot.arr = arr;
        slot.valid = true;
        return arr;
    }

    pub fn getOrCreate85(self: *SplitMetaCache, g: *Graph, is_global: bool, key: *const [85]i32) !Array {
        const slot = &self.slots85[@intFromBool(is_global)];
        if (slot.valid and std.mem.eql(i32, &slot.key, key)) return slot.arr;
        const alloc_g = self.g orelse g;
        const arr = try alloc_g.fromSlice(i32, key, &.{85});
        slot.key = key.*;
        slot.arr = arr;
        slot.valid = true;
        return arr;
    }
};

/// The running forward's split-read metadata cache (a stack local of the forward), or null. Thread-local, so forwards of
/// two loads on two threads never read each other's.
pub threadlocal var active_split_meta: ?*SplitMetaCache = null;

pub fn profileEnabled() bool {
    return registry.fixedOn(.PROFILE);
}

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Layer = layers.Layer;
const Body = layers.Body;

/// Where a kernel's source comes from. `main`: the audited builtin's own file, byte for byte; `plugin`: the plugin's own or a changed copy, which serves only through the rows that
/// own it (`rows`, checked at compile time and at each launch).
pub const Origin = enum { main, plugin };

/// How a kernel that writes int8 outputs is bound to the format's one reference quantizer (TurboNAX's `RQ_HEADER`,
/// `w8a8/rq.metal`, which TurboNAX's own quantizers are bound to bit for bit). A launch with an int8 output on a
/// `.none` descriptor is refused by name (`contractRefusal`), and `all_kernels` checks that every `.exception` is listed
/// at compile time.
pub const Int8Rows = union(enum) {
    /// Writes no int8 output.
    none,
    /// An int8 tail of a row family (`rowFamily`): declared with `rq_header` (TurboNAX's) as its header and built with
    /// the staged tail (`rq_rows.metal`); the GPU tests bind its codes to `turbonax.quantizeI8`.
    rq_tail,
    /// Bound by the named GPU test to `turbonax.quantizeI8`, codes and scales bit for bit (the name of a `test` in
    /// `gpu_tests.zig`; an MLX-free test checks that it exists).
    bit_test: []const u8,
    /// Moves codes another declared writer made (a gather): it quantizes nothing.
    copy,
    /// Writes int8 in a way not bound to the reference: named in `int8_exceptions` with its reason.
    exception,
};

/// Descriptors that write int8 not bound to the reference quantizer, each with its reason (the decl as `all_kernels`
/// names it: `<module>.<decl>`). A descriptor marked `.exception` must be listed, and every entry must name one.
pub const int8_exceptions = [_]struct { []const u8, []const u8 }{
    .{ "experts_i8.b64_to_rf_kernel", "re-scales I8-H64-B64F codes to I8-H64-RF: a code times its block's scale over the row's, rounded again, can land one code from a fresh quantize of the same rows (lossy, declared)" },
    .{ "experts_i8.b64_to_rf_v3_kernel", "as b64_to_rf_kernel (MOE_B64_V2): up to one code from a fresh quantize" },
    .{ "experts_i8.b64_to_rf_v3_half4_kernel", "as b64_to_rf_kernel, its rescale in half precision (MOE_B64_V2=5): up to one code from a fresh quantize" },
};

/// The GPU test that binds the prep's int8 Q (the four `prep_vec4_q8*` kernels) to `turbonax.quantizeI8`.
pub const prep_q8_binding = "gpu-h8: int8 binding: the prep's int8 Q (PREP_Q8, all four kernels) is turbonax.quantizeI8 at I8-R0-RF";

// The load-time weight converters are TurboNAX's (`turbonax.hint8_convert`): `convertBank` (NVFP4, MXFP8 and affine
// 8-bit expert banks to I8-H<h>-RF, called by `experts_i8.convertRf`) and `convertLinear` (affine 8-bit and MXFP8
// projections, called by `hint8.zig`). TurboNAX builds their pipelines, so they have no descriptor here and no launch
// check sees them. Their int8 rows are bound in TurboNAX: its test `gpu-nax: hint8_convert: ...` holds every code and
// scale to the retrofit reference (the HINT8 standard's dequantize of the source row, then the formats' quantizer),
// and this plugin's test `gpu-h8: hint8-rf pack: one real layer ...` runs the same check on a real layer.

/// A kernel's descriptor: what it is and who may launch it. Its pipeline cache is `slot`, apart.
pub const Kernel = struct {
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    /// `#define` lines that come before `source` in the text MLX compiles (`textOf`). Variants of one file keep the
    /// file once in the dylib: each one's text is these lines and then the shared `source`, joined at its first build.
    /// Each line ends in a newline.
    defines: [*:0]const u8 = "",
    header: [*:0]const u8 = "",
    /// False = the kernel walks its inputs' strides itself (a cache view is not copied).
    contiguous: bool = true,
    atomic_outputs: bool = false,
    /// The atomic outputs are integers (counts); otherwise atomic outputs are float and their sum's order changes run
    /// to run, so every owner row must be declared `nondeterministic`.
    atomic_int: bool = false,
    init_value: ?f32 = null,
    /// How its int8 outputs, if any, are bound to the reference quantizer (`Int8Rows`).
    int8_rows: Int8Rows = .none,
    origin: Origin = .plugin,
    /// The rows whose paths launch it: a launch records them served, and when every owner is a lever one of them must
    /// be taken in the running forward (`registry.launched`).
    rows: []const registry.Id = &.{},
    /// The kernel's pipeline cache (`kernelSlot(key)`).
    slot: *Slot,
};

/// One kernel's pipeline cache and pipeline-record state.
pub const Slot = struct {
    built: ?mlx.mlx_fast_metal_kernel = null,
    host_built: ?*anyopaque = null,
    host_src: ?*const sdk_host.abi.Host = null,
    /// Launches of this kernel an open pipeline record has seen since it opened (`Pipes.saw`), for `seen_epoch`.
    seen_sigs: [8]u64 = @splat(0),
    seen_at: u8 = 0,
    seen_epoch: u32 = 0,
    /// `defines` and then `source`, joined at the kernel's first build (`textOf`) and kept for the process.
    text: ?[*:0]const u8 = null,
};

/// The pipeline cache of the kernel named `key` (its file and declaration): one per key.
pub fn kernelSlot(comptime key: []const u8) *Slot {
    // The struct names `key`, so each kernel has its own slot (a type that captures nothing is one type for all).
    const S = struct {
        const k = key;
        var s: Slot = .{};
    };
    return &S.s;
}

/// Every module that declares kernels, for `all_kernels` and the owner check.
const kernel_modules = [_]type{ @This(), experts_i8, @import("dflash2.zig"), pf_int8, @import("vision_kernels.zig"), relnax_q8 };

/// Every kernel declaration of `kernel_modules`, by enumeration: a pipeline record's replay looks names up here, and a
/// plugin-origin kernel with no owner fails the build.
pub const all_kernels = blk: {
    @setEvalBranchQuota(200_000_000);
    var c: usize = 0;
    for (kernel_modules) |M| {
        for (@typeInfo(M).@"struct".decl_names) |dn| {
            if (std.mem.eql(u8, dn, "all_kernels")) continue;
            if (@TypeOf(@field(M, dn)) == Kernel) c += 1;
        }
    }
    var a: [c]*const Kernel = undefined;
    var i: usize = 0;
    for (kernel_modules) |M| {
        for (@typeInfo(M).@"struct".decl_names) |dn| {
            if (std.mem.eql(u8, dn, "all_kernels")) continue;
            if (@TypeOf(@field(M, dn)) != Kernel) continue;
            const k = &@field(M, dn);
            if (k.origin == .plugin and k.rows.len == 0) @compileError("kernels: plugin-origin kernel " ++ dn ++ " has no owner rows");
            // Exact and order rows repeat bit for bit: a float atomic accumulation belongs only to a nondeterministic row.
            if (k.atomic_outputs and !k.atomic_int) for (k.rows) |r| {
                if (registry.class_of[@intFromEnum(r)].class != .nondeterministic)
                    @compileError("kernels: " ++ dn ++ " accumulates float outputs atomically (not reproducible run to run), and its owner " ++ @tagName(r) ++ " is not declared nondeterministic");
            };
            // int8 outputs are bound to the one reference quantizer (TurboNAX's RQ_HEADER), or listed.
            const qual = moduleName(M) ++ "." ++ dn;
            const defs = std.mem.span(k.defines);
            if (defs.len > 0 and defs[defs.len - 1] != '\n') @compileError("kernels: " ++ qual ++ "'s defines do not end in a newline");
            // Every kernel compiles within Metal's buffer table.
            const bound = declaredBuffers(k);
            if (bound > max_bindings)
                @compileError(std.fmt.comptimePrint("kernels: {s} declares {d} Metal buffers (its inputs and outputs), and Metal takes {d}", .{ qual, bound, max_bindings }));
            switch (k.int8_rows) {
                .none, .bit_test, .copy, .rq_tail => {},
                .exception => for (int8_exceptions) |e| {
                    if (std.mem.eql(u8, e[0], qual)) break;
                } else @compileError("kernels: " ++ qual ++ " is an int8 exception that int8_exceptions does not name"),
            }
            a[i] = k;
            i += 1;
        }
    }
    for (int8_exceptions) |e| {
        var found = false;
        for (kernel_modules) |M| for (@typeInfo(M).@"struct".decl_names) |dn| {
            if (std.mem.eql(u8, dn, "all_kernels")) continue;
            if (@TypeOf(@field(M, dn)) != Kernel) continue;
            if (std.mem.eql(u8, moduleName(M) ++ "." ++ dn, e[0]) and @field(M, dn).int8_rows == .exception) found = true;
        };
        if (!found) @compileError("kernels: int8_exceptions names " ++ e[0] ++ ", which is no kernel declared .exception");
    }
    break :blk a;
};

/// Metal's buffer table: `[[buffer(0)]]` to `[[buffer(30)]]`.
pub const max_bindings = 31;

/// The buffers `k` declares: one an input, one an output. `all_kernels` holds every declared kernel to
/// `max_bindings` at compile time; a launch of any other past it is refused. MLX also binds a `<input>_shape`,
/// `_strides` or `_ndim` buffer for each one a source names; a kernel those take past Metal's table fails its pipeline
/// build with MLX's own error.
pub fn declaredBuffers(k: *const Kernel) usize {
    return k.ins.len + k.outs.len;
}

/// The text MLX compiles as `k`'s source: `source` itself, or `defines` and then `source` joined once (at the
/// kernel's first build) and kept for the process. The bytes are those of a comptime `defines ++ source`.
fn textOf(k: *const Kernel) ![*:0]const u8 {
    const defs = std.mem.span(k.defines);
    if (defs.len == 0) return k.source;
    if (k.slot.text) |t| return t;
    const src = std.mem.span(k.source);
    const t = try std.heap.c_allocator.allocSentinel(u8, defs.len + src.len, 0);
    @memcpy(t[0..defs.len], defs);
    @memcpy(t[defs.len..], src);
    k.slot.text = t.ptr;
    return t.ptr;
}

/// A kernel module's short name, as `int8_exceptions` names its decls.
fn moduleName(comptime M: type) []const u8 {
    const full = @typeName(M);
    const dot = std.mem.lastIndexOfScalar(u8, full, '.') orelse return full;
    return full[dot + 1 ..];
}

/// Why a launch of `k` with outputs `outs` is refused, or null: its declared buffers past Metal's table
/// (`declaredBuffers`; a declared kernel cannot reach it); an int8 output
/// on a kernel that declares no binding to the reference quantizer (`Int8Rows`); a float output from a kernel whose
/// atomic outputs are declared integer (`atomic_int`).
fn contractRefusal(k: *const Kernel, outs: []const Out) ?[]const u8 {
    if (declaredBuffers(k) > max_bindings) return "more buffers than Metal's 31 (its inputs and outputs)";
    for (outs) |o| {
        if (o.dtype == .int8 and k.int8_rows == .none) return "an int8 output, and the kernel declares no binding to the reference quantizer (int8_rows)";
        if (k.atomic_outputs and k.atomic_int and (o.dtype == .float32 or o.dtype == .float16 or o.dtype == .bfloat16))
            return "a float output, and the kernel declares its atomic outputs integer (atomic_int)";
    }
    return null;
}

/// Active host table for cached Metal kernel launches (`Host.kernel` + `HostGpu.launch`), bound at load.
var kernel_host: ?sdk_host.Host = null;
/// A host whose `HostGpu.launch` returned `unsupported` (e.g. FakeHost or non-Metal build) falls back to MLX's apply.
var kernel_host_declined: ?*const sdk_host.abi.Host = null;

pub fn setHost(raw: ?*const anyopaque) void {
    const ptr = raw orelse return;
    if (kernel_host) |cur| if (@as(*const anyopaque, @ptrCast(cur.t)) == ptr) return;
    const h = sdk_host.Host.of(raw) catch return;
    kernel_host = h;
}

pub fn clearHost(raw: ?*const anyopaque) void {
    if (raw == null) {
        kernel_host = null;
        kernel_host_declined = null;
        return;
    }
    const h = sdk_host.Host.of(raw) catch return;
    if (kernel_host) |cur| if (cur.t == h.t) {
        kernel_host = null;
    };
    if (kernel_host_declined == h.t) kernel_host_declined = null;
}

/// The SDK's fp4 and fp8 decodes under the packed expert kernels' chunk reader.
/// The bank decode header: the kit's fp4 header (`moe_fp4.HEADER`: the e4m3/e8m0 group-scale reads and the e2m1 dot) and
/// its mxfp8 header (which repeats the fp4 scale header; its guard keeps one copy), then the plugin's bank_header.metal.
pub const bank_header = moe_fp4.HEADER ++ mxfp8.HEADER ++ kernelSource("plugins/inkling2/kernels/bank_header.metal");
pub const e4m3_lut_header =
    \\constant float E4M3_LUT[256] = {
    \\    0.0f, 7.62939453125e-06f, 1.52587890625e-05f, 2.288818359375e-05f, 3.0517578125e-05f, 3.814697265625e-05f, 4.57763671875e-05f, 5.340576171875e-05f,
    \\    6.103515625e-05f, 6.866455078125e-05f, 7.62939453125e-05f, 8.392333984375e-05f, 9.1552734375e-05f, 9.918212890625e-05f, 0.0001068115234375f, 0.00011444091796875f,
    \\    0.0001220703125f, 0.0001373291015625f, 0.000152587890625f, 0.0001678466796875f, 0.00018310546875f, 0.0001983642578125f, 0.000213623046875f, 0.0002288818359375f,
    \\    0.000244140625f, 0.000274658203125f, 0.00030517578125f, 0.000335693359375f, 0.0003662109375f, 0.000396728515625f, 0.00042724609375f, 0.000457763671875f,
    \\    0.00048828125f, 0.00054931640625f, 0.0006103515625f, 0.00067138671875f, 0.000732421875f, 0.00079345703125f, 0.0008544921875f, 0.00091552734375f,
    \\    0.0009765625f, 0.0010986328125f, 0.001220703125f, 0.0013427734375f, 0.00146484375f, 0.0015869140625f, 0.001708984375f, 0.0018310546875f,
    \\    0.001953125f, 0.002197265625f, 0.00244140625f, 0.002685546875f, 0.0029296875f, 0.003173828125f, 0.00341796875f, 0.003662109375f,
    \\    0.00390625f, 0.00439453125f, 0.0048828125f, 0.00537109375f, 0.005859375f, 0.00634765625f, 0.0068359375f, 0.00732421875f,
    \\    0.0078125f, 0.0087890625f, 0.009765625f, 0.0107421875f, 0.01171875f, 0.0126953125f, 0.013671875f, 0.0146484375f,
    \\    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    \\    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    \\    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    \\    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    \\    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    \\    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    \\    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    \\    -0.0f, -7.62939453125e-06f, -1.52587890625e-05f, -2.288818359375e-05f, -3.0517578125e-05f, -3.814697265625e-05f, -4.57763671875e-05f, -5.340576171875e-05f,
    \\    -6.103515625e-05f, -6.866455078125e-05f, -7.62939453125e-05f, -8.392333984375e-05f, -9.1552734375e-05f, -9.918212890625e-05f, -0.0001068115234375f, -0.00011444091796875f,
    \\    -0.0001220703125f, -0.0001373291015625f, -0.000152587890625f, -0.0001678466796875f, -0.00018310546875f, -0.0001983642578125f, -0.000213623046875f, -0.0002288818359375f,
    \\    -0.000244140625f, -0.000274658203125f, -0.00030517578125f, -0.000335693359375f, -0.0003662109375f, -0.000396728515625f, -0.00042724609375f, -0.000457763671875f,
    \\    -0.00048828125f, -0.00054931640625f, -0.0006103515625f, -0.00067138671875f, -0.000732421875f, -0.00079345703125f, -0.0008544921875f, -0.00091552734375f,
    \\    -0.0009765625f, -0.0010986328125f, -0.001220703125f, -0.0013427734375f, -0.00146484375f, -0.0015869140625f, -0.001708984375f, -0.0018310546875f,
    \\    -0.001953125f, -0.002197265625f, -0.00244140625f, -0.002685546875f, -0.0029296875f, -0.003173828125f, -0.00341796875f, -0.003662109375f,
    \\    -0.00390625f, -0.00439453125f, -0.0048828125f, -0.00537109375f, -0.005859375f, -0.00634765625f, -0.0068359375f, -0.00732421875f,
    \\    -0.0078125f, -0.0087890625f, -0.009765625f, -0.0107421875f, -0.01171875f, -0.0126953125f, -0.013671875f, -0.0146484375f,
    \\    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    \\    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    \\    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    \\    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    \\    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    \\    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    \\    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f
    \\};
    \\#define MSV_INK2_DECODE16_FP4_H4_LUT(Q2, SB, H0, H1, H2, H3, SC_OUT) do { \
    \\    MSV_INK2_DECODE16_FP4_H4_RAW(Q2, H0, H1, H2, H3); \
    \\    (SC_OUT) = E4M3_LUT[uint(SB)]; \
    \\} while (0)
    \\#define MSV_INK2_DECODE16_FP4_H4_SC16384_LUT(Q2, SB, H0, H1, H2, H3, SC_OUT) do { \
    \\    half4 _dsl_h0, _dsl_h1, _dsl_h2, _dsl_h3; \
    \\    MSV_INK2_DECODE16_FP4_H4_RAW(Q2, _dsl_h0, _dsl_h1, _dsl_h2, _dsl_h3); \
    \\    (H0) = _dsl_h0 * half(16384.0h); \
    \\    (H1) = _dsl_h1 * half(16384.0h); \
    \\    (H2) = _dsl_h2 * half(16384.0h); \
    \\    (H3) = _dsl_h3 * half(16384.0h); \
    \\    (SC_OUT) = E4M3_LUT[uint(SB)]; \
    \\} while (0)
    \\
;
pub const v3_header = bank_header ++ e4m3_lut_header;
/// `relsplit_lanes.metal`'s matrix element: half, and float where the stream is float32 (its read is then the chain's sums).
pub const lanes_header = "template <typename T> struct msv_ink2_el { typedef half type; };\ntemplate <> struct msv_ink2_el<float> { typedef float type; };\n" ++
    \\template <int BITS, int GS, typename T, typename E, typename ST>
    \\inline void msv_ink2_dequant8(const device uint* q, const device ST* sc, const device ST* bi, int row, int col, int64_t qstep, int64_t sstep, thread vec<E, 4>& lo, thread vec<E, 4>& hi) {
    \\    const float s = float(sc[row * sstep + col / GS]);
    \\    const float b = float(bi[row * sstep + col / GS]);
    \\    const uint w0 = q[row * qstep + (BITS == 8 ? col / 4 : col / 8)];
    \\    const uint w1 = BITS == 8 ? q[row * qstep + col / 4 + 1] : 0u;
    \\    float v[8];
    \\    for (int i = 0; i < 8; ++i) v[i] = BITS == 8 ? float(((i < 4 ? w0 : w1) >> (8 * (i & 3))) & 0xFFu) : float((w0 >> (4 * i)) & 0xFu);
    \\    for (int i = 0; i < 4; ++i) {
    \\        lo[i] = E(float(T(fma(v[i], s, b))));
    \\        hi[i] = E(float(T(fma(v[i + 4], s, b))));
    \\    }
    \\}
    \\
;
/// Output rows a SIMD group of a packed expert kernel owns (one: a lane's loop sets the launch's latency, and here
/// that beats keeping x in registers across rows), and the up kernel's SIMD groups per threadgroup (each threadgroup
/// ranks its row's picks: fewer, wider ones rank fewer times).
const bank_rows: c_int = 1;
const bank_groups: c_int = 8;

pub const pre_ins = &[_][*:0]const u8{ "HIN", "BLK", "QY", "NW0", "NW1", "NW2", "BANK", "BPART", "MQ", "PR" };
pub const pre_outs = &[_][*:0]const u8{ "X", "NORMED", "A", "MSGO", "BOTH" };
pub const pre_kernel: Kernel = .{ .slot = kernelSlot("kernels.pre_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_pre", .ins = pre_ins, .outs = pre_outs, .source = kernelSource("plugins/inkling2/kernels/pre.metal") };
pub const pre_nonorm_kernel: Kernel = .{ .slot = kernelSlot("kernels.pre_nonorm_kernel"), .origin = .plugin, .rows = &.{.FUSED, .SKIP_DEAD_WRITES}, .name = "msv_inkling2_pre_nonorm", .ins = pre_ins, .outs = pre_outs, .source = "#define SKIP_NORMED 1\n" ++ kernelSource("plugins/inkling2/kernels/pre.metal") };
/// The one int8 activation quantizer: TurboNAX's reference HINT8 row quantizer (`turbonax.RQ_HEADER`, which its own
/// quantizers are bound to bit for bit), the header of every int8 tail and of the NORM_ROT rotation tails.
pub const rq_header: [*:0]const u8 = turbonax.RQ_HEADER;
const rq_rows_src = kernelSource("plugins/inkling2/kernels/rq_rows.metal");
const pre_rq_ins = &(pre_ins.* ++ [_][*:0]const u8{"SIGNS"});
const pre_rq_outs = &(pre_outs.* ++ [_][*:0]const u8{ "XQ", "XS" });
/// `pre_kernel` with its int8 tail (a prompt's first pass, ONE_TG): X staged as stored (`pre_rq.metal`), then the
/// quantizer (`rq_rows.metal`). The int8 trunk's copy (PF_INT8, TRUNK) asks for it.
const pre_rq_src = kernelSource("plugins/inkling2/kernels/pre.metal") ++ kernelSource("plugins/inkling2/kernels/pre_rq.metal") ++ rq_rows_src;
pub const pre_rq_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.pre_rq_kernel"), .origin = .plugin, .rows = &.{ .PF_INT8, .TRUNK }, .name = "msv_inkling2_pre_rq", .ins = pre_rq_ins, .outs = pre_rq_outs, .source = pre_rq_src, .header = rq_header };
pub const pre_rq_nonorm_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.pre_rq_nonorm_kernel"), .origin = .plugin, .rows = &.{ .PF_INT8, .TRUNK, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_pre_rq_nonorm", .ins = pre_rq_ins, .outs = pre_rq_outs, .source = "#define SKIP_NORMED 1\n" ++ pre_rq_src, .header = rq_header };
const pre_vec4_src = @embedFile("../../kernels/pre_vec4.metal");
pub const pre_vec4_kernel: Kernel = .{ .slot = kernelSlot("kernels.pre_vec4_kernel"), .origin = .plugin, .rows = &.{.STREAM_VEC4}, .name = "msv_inkling2_pre_vec4", .ins = pre_ins, .outs = pre_outs, .source = pre_vec4_src };
pub const pre_vec4_nonorm_kernel: Kernel = .{ .slot = kernelSlot("kernels.pre_vec4_nonorm_kernel"), .origin = .plugin, .rows = &.{.STREAM_VEC4, .SKIP_DEAD_WRITES}, .name = "msv_inkling2_pre_vec4_nonorm", .ins = pre_ins, .outs = pre_outs, .source = "#define WRITE_NORMED 0\n" ++ pre_vec4_src };
/// `pre_vec4_kernel` with its int8 tail (RQ 1: X staged as stored, then `rq_rows.metal`), and the variants that leave
/// X or NORMED unwritten. The vec4 family (STREAM_VEC4) chooses the kernel; the int8 trunk's copy asks for the tail.
pub const pre_vec4_rq_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.pre_vec4_rq_kernel"), .origin = .plugin, .rows = &.{ .STREAM_VEC4, .PF_INT8, .TRUNK }, .name = "msv_inkling2_pre_vec4_rq", .ins = pre_rq_ins, .outs = pre_rq_outs, .source = "#define RQ 1\n" ++ pre_vec4_src ++ rq_rows_src, .header = rq_header };
pub const pre_vec4_rq_nox_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.pre_vec4_rq_nox_kernel"), .origin = .plugin, .rows = &.{ .STREAM_VEC4, .PF_INT8, .TRUNK, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_pre_vec4_rq_nox", .ins = pre_rq_ins, .outs = pre_rq_outs, .source = "#define RQ 1\n#define WRITE_X 0\n" ++ pre_vec4_src ++ rq_rows_src, .header = rq_header };
pub const pre_vec4_rq_nonorm_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.pre_vec4_rq_nonorm_kernel"), .origin = .plugin, .rows = &.{ .STREAM_VEC4, .PF_INT8, .TRUNK, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_pre_vec4_rq_nonorm", .ins = pre_rq_ins, .outs = pre_rq_outs, .source = "#define RQ 1\n#define WRITE_NORMED 0\n" ++ pre_vec4_src ++ rq_rows_src, .header = rq_header };
pub const pre_vec4_rq_nox_nonorm_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.pre_vec4_rq_nox_nonorm_kernel"), .origin = .plugin, .rows = &.{ .STREAM_VEC4, .PF_INT8, .TRUNK, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_pre_vec4_rq_nox_nonorm", .ins = pre_rq_ins, .outs = pre_rq_outs, .source = "#define RQ 1\n#define WRITE_X 0\n#define WRITE_NORMED 0\n" ++ pre_vec4_src ++ rq_rows_src, .header = rq_header };
/// `pre_kernel` with its rotation tail (NORM_ROT, a verify's first pass): X staged as stored (`pre_rot.metal`), then
/// rotated as the GEMV reads it (`rot_rows.metal`), X_ROT [J, S, D] bf16.
const pre_rot_src = kernelSource("plugins/inkling2/kernels/pre.metal") ++ kernelSource("plugins/inkling2/kernels/pre_rot.metal") ++ kernelSource("plugins/inkling2/kernels/rot_rows.metal");
pub const pre_rot_kernel: Kernel = .{ .slot = kernelSlot("kernels.pre_rot_kernel"), .origin = .plugin, .rows = &.{.NORM_ROT}, .name = "msv_inkling2_pre_rot", .ins = pre_ins, .outs = &(pre_outs.* ++ [_][*:0]const u8{"X_ROT"}), .source = pre_rot_src, .header = rq_header };
pub const pre_rot_nonorm_kernel: Kernel = .{ .slot = kernelSlot("kernels.pre_rot_nonorm_kernel"), .origin = .plugin, .rows = &.{ .NORM_ROT, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_pre_rot_nonorm", .ins = pre_ins, .outs = &(pre_outs.* ++ [_][*:0]const u8{"X_ROT"}), .source = "#define SKIP_NORMED 1\n" ++ pre_rot_src, .header = rq_header };
pub const prep_ins = &[_][*:0]const u8{ "QP", "GP", "RP", "KP", "VP", "KDY", "VDY", "ST", "KW", "VW", "QS", "RS", "RJ", "PR", "PARENT" };
pub const prep_outs = &[_][*:0]const u8{ "Q", "GATE", "K", "V", "BIAS", "REL" };
pub const prep_kernel: Kernel = .{ .slot = kernelSlot("kernels.prep_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_prep", .ins = prep_ins, .outs = prep_outs, .source = kernelSource("plugins/inkling2/kernels/prep_step.metal") };
/// `prep_kernel` taking its inputs as they are (a prompt chunk past `split_rows`): a joined projection's parts read
/// by their strides, not copied first.
pub const prep_strided_kernel: Kernel = .{ .slot = kernelSlot("kernels.prep_strided_kernel"), .origin = .plugin, .rows = &.{ .PREP_STRIDED, .PREP_VERIFY_STRIDED, .PREP_VERIFY_WIDE }, .name = "msv_inkling2_prep_strided", .ins = prep_ins, .outs = prep_outs, .source = kernelSource("plugins/inkling2/kernels/prep.metal"), .contiguous = false };
pub const prep_vec4_kernel: Kernel = .{ .slot = kernelSlot("kernels.prep_vec4_kernel"), .origin = .plugin, .rows = &.{ .PREP_VEC4, .PREP_VERIFY_VEC4, .PREP_STRIDED, .PREP_VERIFY_STRIDED, .PREP_VERIFY_WIDE }, .name = "msv_inkling2_prep_vec4", .ins = prep_ins, .outs = prep_outs, .source = @embedFile("../../kernels/prep_vec4.metal"), .contiguous = false };
pub const prep_vec4_skip_gate_kernel: Kernel = .{ .slot = kernelSlot("kernels.prep_vec4_skip_gate_kernel"), .origin = .plugin, .rows = &.{.PREP_VEC4, .PREP_STRIDED}, .name = "msv_inkling2_prep_vec4_sg", .ins = prep_ins, .outs = prep_outs, .source = "#define SKIP_GATE 1\n" ++ @embedFile("../../kernels/prep_vec4.metal"), .contiguous = false };
pub const prep_vec4_q8_kernel: Kernel = .{ .int8_rows = .{ .bit_test = prep_q8_binding }, .slot = kernelSlot("kernels.prep_vec4_q8_kernel"), .origin = .plugin, .rows = &.{.PREP_Q8, .PREP_VEC4, .PREP_STRIDED}, .name = "msv_inkling2_prep_vec4_q8", .ins = prep_ins, .outs = prep_outs, .source = "#define PREP_Q8_OUT 1\n" ++ @embedFile("../../kernels/prep_vec4.metal"), .contiguous = false };
pub const prep_vec4_q8_skip_gate_kernel: Kernel = .{ .int8_rows = .{ .bit_test = prep_q8_binding }, .slot = kernelSlot("kernels.prep_vec4_q8_skip_gate_kernel"), .origin = .plugin, .rows = &.{.PREP_Q8, .PREP_VEC4, .PREP_STRIDED}, .name = "msv_inkling2_prep_vec4_q8_sg", .ins = prep_ins, .outs = prep_outs, .source = "#define PREP_Q8_OUT 1\n#define SKIP_GATE 1\n" ++ @embedFile("../../kernels/prep_vec4.metal"), .contiguous = false };
pub const prep_vec4_q8_tau_kernel: Kernel = .{ .int8_rows = .{ .bit_test = prep_q8_binding }, .slot = kernelSlot("kernels.prep_vec4_q8_tau_kernel"), .origin = .plugin, .rows = &.{.PREP_Q8, .PREP_VEC4, .PREP_STRIDED},
    .name = "msv_inkling2_prep_vec4_q8_tau",
    .ins = prep_ins,
    .outs = prep_outs,
    .source = "#define PREP_Q8_OUT 1\n#define PREP_Q8_TAU 1\n" ++ @embedFile("../../kernels/prep_vec4.metal"),
    .contiguous = false,
};
pub const prep_vec4_q8_tau_skip_gate_kernel: Kernel = .{ .int8_rows = .{ .bit_test = prep_q8_binding }, .slot = kernelSlot("kernels.prep_vec4_q8_tau_skip_gate_kernel"), .origin = .plugin, .rows = &.{.PREP_Q8, .PREP_VEC4, .PREP_STRIDED},
    .name = "msv_inkling2_prep_vec4_q8_tau_sg",
    .ins = prep_ins,
    .outs = prep_outs,
    .source = "#define PREP_Q8_OUT 1\n#define PREP_Q8_TAU 1\n#define SKIP_GATE 1\n" ++ @embedFile("../../kernels/prep_vec4.metal"),
    .contiguous = false,
};
pub const oproj_kernel: Kernel = .{ .slot = kernelSlot("kernels.oproj_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_oproj", .ins = &.{ "ATT", "GATE", "WQ", "WS", "WB" }, .outs = &.{"Y"}, .source = kernelSource("plugins/inkling2/kernels/oproj.metal"), .header = bank_header };
pub const gated_kernel: Kernel = .{ .slot = kernelSlot("kernels.gated_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_gated", .ins = &.{ "ATT", "GATE" }, .outs = &.{"OUT"}, .source = kernelSource("plugins/inkling2/kernels/gated.metal") };
pub const mid_ins = &[_][*:0]const u8{ "OP", "ST", "AW", "HIN", "NORMED", "BLK", "QY", "PN", "MSG3", "PR", "PARENT" };
pub const mid_kernel: Kernel = .{ .slot = kernelSlot("kernels.mid_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_mid", .ins = mid_ins, .outs = &.{ "RES", "X", "X32", "M", "BOTH" }, .source = kernelSource("plugins/inkling2/kernels/mid.metal") };
const mid_vec4_src = @embedFile("../../kernels/mid_vec4.metal");
const mid_rq_ins = &(mid_ins.* ++ [_][*:0]const u8{"SIGNS"});
const mid_rq_outs = &[_][*:0]const u8{ "RES", "X", "X32", "M", "BOTH", "XQ", "XS" };
pub const mid_vec4_kernel: Kernel = .{ .slot = kernelSlot("kernels.mid_vec4_kernel"), .origin = .plugin, .rows = &.{.STREAM_VEC4}, .name = "msv_inkling2_mid_vec4", .ins = mid_ins, .outs = &.{ "RES", "X", "X32", "M", "BOTH" }, .source = mid_vec4_src };
/// `mid_kernel` with its int8 tail (a prompt's rows, MSG 0, ONE_TG): X staged as stored (`mid_rq.metal`), then the
/// quantizer (`rq_rows.metal`). The int8 experts' copy (MOE, PF_INT8 level 2) asks for it.
pub const mid_rq_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.mid_rq_kernel"), .origin = .plugin, .rows = &.{ .MOE, .PF_INT8 }, .name = "msv_inkling2_mid_rq", .ins = mid_rq_ins, .outs = mid_rq_outs, .source = kernelSource("plugins/inkling2/kernels/mid.metal") ++ kernelSource("plugins/inkling2/kernels/mid_rq.metal") ++ rq_rows_src, .header = rq_header };
/// `mid_vec4_kernel` with its int8 tail (RQ 1: X staged as stored, then `rq_rows.metal`), and the variant that leaves
/// X32 unwritten.
pub const mid_vec4_rq_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.mid_vec4_rq_kernel"), .origin = .plugin, .rows = &.{ .STREAM_VEC4, .MOE, .PF_INT8 }, .name = "msv_inkling2_mid_vec4_rq", .ins = mid_rq_ins, .outs = mid_rq_outs, .source = "#define RQ 1\n" ++ mid_vec4_src ++ rq_rows_src, .header = rq_header };
pub const mid_vec4_rq_nox32_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.mid_vec4_rq_nox32_kernel"), .origin = .plugin, .rows = &.{ .STREAM_VEC4, .MOE, .PF_INT8, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_mid_vec4_rq_nox32", .ins = mid_rq_ins, .outs = mid_rq_outs, .source = "#define RQ 1\n#define WRITE_X32 0\n" ++ mid_vec4_src ++ rq_rows_src, .header = rq_header };
pub const gate_kernel: Kernel = .{ .slot = kernelSlot("kernels.gate_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_gate", .ins = &.{ "A", "MS", "ST", "F", "G" }, .outs = &.{"Y"}, .source = kernelSource("plugins/inkling2/kernels/gate.metal") };
/// A prompt chunk's message gates on the matrix units (`gateAt` past `packed_rows`).
pub const gate_mm_kernel: Kernel = .{ .slot = kernelSlot("kernels.gate_mm_kernel"), .origin = .plugin, .rows = &.{.GATE_MM}, .name = "msv_inkling2_gate_mm", .ins = &.{ "A", "MS", "ST", "F", "G" }, .outs = &.{"Y"}, .source = kernelSource("plugins/inkling2/kernels/gate_mm.metal"), .header = "#include <metal_simdgroup_matrix>\n" };
/// Fused NAX bfloat16->f32 message gates (`matmul2d` + coalesced `float4` tanh epilogue).
pub const gate_mm_nax_kernel: Kernel = .{ .slot = kernelSlot("kernels.gate_mm_nax_kernel"), .origin = .plugin, .rows = &.{ .GATE_NAX, .STEP_GATE_NO_BOTH }, .name = "msv_inkling2_gate_mm_nax", .ins = &.{ "A", "MS", "ST", "F", "G" }, .outs = &.{"Y"}, .source = @embedFile("../../kernels/gate_mm_nax.metal"), .header = turbonax.w8a8.HEADER };
/// Fused NAX bfloat16 split-input gate_down batched GEMM (`NO_BOTH` path reading A, B, and [inv0, inv1]).
pub const gate_down_nax_split_kernel: Kernel = .{ .slot = kernelSlot("kernels.gate_down_nax_split_kernel"), .origin = .plugin, .rows = &.{ .GATE_NO_BOTH, .STEP_GATE_NO_BOTH }, .name = "msv_inkling2_gate_down_nax_split", .ins = &.{ "A", "B", "W", "INV" }, .outs = &.{"Y"}, .source = @embedFile("../../kernels/gate_down_nax_split.metal"), .header = turbonax.w8a8.HEADER };
pub const norm_kernel: Kernel = .{ .slot = kernelSlot("kernels.norm_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_norm", .ins = norm_ins, .outs = norm_outs, .source = kernelSource("plugins/inkling2/kernels/norm_step.metal") };
/// `norm_kernel` with its rotation tail (NORM_ROT, a verify's rows, no router): X staged as stored
/// (`norm_step_rot.metal`), then rotated as the GEMV reads it (`rot_rows.metal`), X_ROT [J, S, D] bf16.
pub const norm_rot_kernel: Kernel = .{ .slot = kernelSlot("kernels.norm_rot_kernel"), .origin = .plugin, .rows = &.{.NORM_ROT}, .name = "msv_inkling2_norm_rot", .ins = norm_ins, .outs = &.{ "X", "SCORES", "X_ROT" }, .source = kernelSource("plugins/inkling2/kernels/norm_step.metal") ++ kernelSource("plugins/inkling2/kernels/norm_step_rot.metal") ++ kernelSource("plugins/inkling2/kernels/rot_rows.metal"), .header = rq_header };
/// `norm_kernel` over a prompt's rows one threadgroup a row (`streamRow`).
pub const norm_row_kernel: Kernel = .{ .slot = kernelSlot("kernels.norm_row_kernel"), .origin = .plugin, .rows = &.{ .STREAM_ROW, .STEP_NORM_ROW }, .name = "msv_inkling2_norm_row", .ins = norm_ins, .outs = norm_outs, .source = kernelSource("plugins/inkling2/kernels/norm.metal") };
/// `norm_row_kernel` with its int8 tail (no router threads): X staged as stored (`norm_rq.metal`), then the quantizer
/// (`rq_rows.metal`). The int8 trunk's copy (PF_INT8, TRUNK: a later pass's three streams) and the int8 experts' (MOE:
/// a looped layer's MLP input) ask for it.
pub const norm_row_rq_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.norm_row_rq_kernel"), .origin = .plugin, .rows = &.{ .STREAM_ROW, .STEP_NORM_ROW, .PF_INT8, .TRUNK, .MOE }, .name = "msv_inkling2_norm_row_rq", .ins = &(norm_ins.* ++ [_][*:0]const u8{"SIGNS"}), .outs = &.{ "X", "SCORES", "XQ", "XS" }, .source = kernelSource("plugins/inkling2/kernels/norm.metal") ++ kernelSource("plugins/inkling2/kernels/norm_rq.metal") ++ rq_rows_src, .header = rq_header };
pub const norm_row_rq_nox_kernel: Kernel = .{ .int8_rows = .rq_tail, .slot = kernelSlot("kernels.norm_row_rq_nox_kernel"), .origin = .plugin, .rows = &.{ .STREAM_ROW, .STEP_NORM_ROW, .PF_INT8, .TRUNK, .MOE, .SKIP_DEAD_WRITES }, .name = "msv_inkling2_norm_row_rq_nox", .ins = &(norm_ins.* ++ [_][*:0]const u8{"SIGNS"}), .outs = &.{ "X", "SCORES", "XQ", "XS" }, .source = "#define SKIP_X 1\n" ++ kernelSource("plugins/inkling2/kernels/norm.metal") ++ kernelSource("plugins/inkling2/kernels/norm_rq.metal") ++ rq_rows_src, .header = rq_header };
pub const norm_ins = &[_][*:0]const u8{ "Y", "NW0", "NW1", "NW2", "RT", "PR" };
const norm_outs = &[_][*:0]const u8{ "X", "SCORES" };
pub const topk_kernel: Kernel = .{ .slot = kernelSlot("kernels.topk_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_topk", .ins = &.{ "SC", "RB", "PR" }, .outs = &.{ "IDX", "WTS" }, .source = kernelSource("plugins/inkling2/kernels/topk.metal") };
pub const topk_simd_kernel: Kernel = .{ .slot = kernelSlot("kernels.topk_simd_kernel"), .origin = .plugin, .rows = &.{.TOPK_SIMD}, .name = "msv_inkling2_topk_simd", .ins = &.{ "SC", "RB", "PR" }, .outs = &.{ "IDX", "WTS" }, .source = @embedFile("../../kernels/topk_simd.metal"), .header = mask_header };
pub const topk_group_kernel: Kernel = .{ .slot = kernelSlot("kernels.topk_group_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_topk_group", .ins = &.{ "SC", "RB", "PR" }, .outs = &.{ "IDX", "WTS", "TEXP", "TCNT", "TPICK" }, .source = kernelSource("plugins/inkling2/kernels/topk_group.metal"), .header = mask_header };
/// The router's top-k, a counting sort of its pairs by expert (each expert's pairs in ascending pick order) and the
/// expert tiles in one launch, for a concurrent step's experts (TOPK_ROUTE_SORT: 128 experts, 1024 pairs or fewer).
pub const topk_route_sort_tiles_kernel: Kernel = .{ .slot = kernelSlot("kernels.topk_route_sort_tiles_kernel"), .origin = .plugin, .rows = &.{.TOPK_ROUTE_SORT}, .name = "msv_inkling2_topk_route_sort_tiles", .ins = &.{ "SC", "RB", "PR" }, .outs = &.{ "IDX", "WTS", "SEL", "TOKEN", "INV", "ORIG", "TILES", "TCOUNT" }, .source = @embedFile("../../kernels/topk_route_sort_tiles.metal"), .header = mask_header };
pub const topk_group_v3_kernel: Kernel = .{ .slot = kernelSlot("kernels.topk_group_v3_kernel"), .origin = .plugin, .rows = &.{ .TOPK_GROUP_V3, .TOPK_GROUP_V3_WIDE }, .name = "msv_inkling2_topk_group_v3", .ins = &.{ "SC", "RB", "PR" }, .outs = &.{ "IDX", "WTS", "TEXP", "TCNT", "TPICK" }, .source = @embedFile("../../kernels/topk_group_v3.metal"), .header = mask_header };
pub const topk_group_v3_noidx_kernel: Kernel = .{ .slot = kernelSlot("kernels.topk_group_v3_noidx_kernel"), .origin = .plugin, .rows = &.{ .TOPK_GROUP_V3, .TOPK_GROUP_V3_WIDE }, .name = "msv_inkling2_topk_group_v3_noidx", .ins = &.{ "SC", "RB", "PR" }, .outs = &.{ "WTS", "TEXP", "TCNT", "TPICK" }, .source = "#define SKIP_IDX 1\n" ++ @embedFile("../../kernels/topk_group_v3.metal"), .header = mask_header };
pub const act_kernel: Kernel = .{ .slot = kernelSlot("kernels.act_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_act", .ins = &.{ "GU", "IDX", "SC", "PR" }, .outs = &.{"ACT"}, .source = kernelSource("plugins/inkling2/kernels/act.metal") };
pub const ups_kernel: Kernel = .{ .slot = kernelSlot("kernels.ups_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_ups", .ins = &.{ "X", "WQ", "WS", "WB", "SCR", "RB", "RS", "IDX", "SC", "PR" }, .outs = &.{ "ACT", "PIDX", "PWTS" }, .source = kernelSource("plugins/inkling2/kernels/ups.metal"), .header = bank_header };
pub const downs_kernel: Kernel = .{ .slot = kernelSlot("kernels.downs_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_downs", .ins = &.{ "ACT", "WQ", "WS", "WB", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP" }, .outs = &.{ "HOUT", "XM", "NST" }, .source = kernelSource("plugins/inkling2/kernels/downs.metal"), .header = bank_header };
pub const group_kernel: Kernel = .{ .slot = kernelSlot("kernels.group_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_group", .ins = &.{"IDX"}, .outs = &.{ "TEXP", "TCNT", "TPICK" }, .source = kernelSource("plugins/inkling2/kernels/group.metal") };
pub const ups_grp_kernel: Kernel = .{ .slot = kernelSlot("kernels.ups_grp_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_ups_grp", .ins = &.{ "X", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK", "SC", "PR" }, .outs = &.{"ACT"}, .source = kernelSource("plugins/inkling2/kernels/ups_grp.metal"), .header = bank_header };
pub const downs_grp_kernel: Kernel = .{ .slot = kernelSlot("kernels.downs_grp_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_downs_grp", .ins = &.{ "ACT", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK" }, .outs = &.{"DN"}, .source = kernelSource("plugins/inkling2/kernels/downs_grp.metal"), .header = bank_header };
pub const ups_grp_8l_kernel: Kernel = .{ .slot = kernelSlot("kernels.ups_grp_8l_kernel"), .origin = .plugin, .rows = &.{.MOE_FEW_OPT}, .name = "msv_inkling2_ups_grp_8l", .ins = &.{ "X", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK", "SC", "PR" }, .outs = &.{"ACT"}, .source = @embedFile("../../kernels/ups_grp_8l.metal"), .header = bank_header };
pub const ups_grp_8l_h4_kernel: Kernel = .{ .slot = kernelSlot("kernels.ups_grp_8l_h4_kernel"), .origin = .plugin, .rows = &.{.MOE_FEW_OPT}, .name = "msv_inkling2_ups_grp_8l_h4", .ins = &.{ "X", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK", "SC", "PR" }, .outs = &.{"ACT"}, .source = "#define OPT_H4_LUT 1\n" ++ @embedFile("../../kernels/ups_grp_8l.metal"), .header = v3_header };
/// The 8-lane down tiles store each pick's row once (no atomics): `few_tail` sums a token's picks in pick order.
pub const downs_grp_8l_kernel: Kernel = .{ .slot = kernelSlot("kernels.downs_grp_8l_kernel"), .origin = .plugin, .rows = &.{.MOE_FEW_FUSED_SUM, .MOE_FEW_OPT}, .name = "msv_inkling2_downs_grp_8l", .ins = &.{ "ACT", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK" }, .outs = &.{"DN"}, .atomic_outputs = false, .source = @embedFile("../../kernels/downs_grp_8l.metal"), .header = bank_header };
pub const downs_grp_8l_h4_kernel: Kernel = .{ .slot = kernelSlot("kernels.downs_grp_8l_h4_kernel"), .origin = .plugin, .rows = &.{.MOE_FEW_FUSED_SUM, .MOE_FEW_OPT}, .name = "msv_inkling2_downs_grp_8l_h4", .ins = &.{ "ACT", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK" }, .outs = &.{"DN"}, .atomic_outputs = false, .source = "#define OPT_H4_LUT 1\n" ++ @embedFile("../../kernels/downs_grp_8l.metal"), .header = v3_header };
pub const relattn_kernel: Kernel = .{ .slot = kernelSlot("kernels.relattn_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_relattn", .ins = &.{ "q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale", "GATE" }, .outs = &.{"out"}, .source = kernelSource("plugins/inkling2/kernels/relattn.metal"), .contiguous = false };
pub const tile_scan_kernel: Kernel = .{ .slot = kernelSlot("kernels.tile_scan_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_tile_scan", .ins = &.{ "idx", "params" }, .outs = &.{ "tiles", "tile_count" }, .source = kernelSource("plugins/inkling2/kernels/tile_scan.metal") };
/// GU_ACT's launch (`gatherMappedAct`): the kit's NAX gather tile loop and its interleaved soft-capped SwiGLU epilogue;
/// the source is mlx-serve's own Inkling 2 runner's (`src/plugins/inkling2/kernels/moe_nax_up.metal`, b7e7b64a3).
pub const moe_nax_up_kernel: Kernel = .{ .slot = kernelSlot("kernels.moe_nax_up_kernel"), .origin = .plugin, .rows = &.{.GU_ACT}, .name = "msv_inkling2_hint8_moe_nax_up", .ins = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params", "rmap", "esc", "caps" }, .outs = &.{"y"}, .source = kernelSource("plugins/inkling2/kernels/moe_nax_up.metal"), .header = gnax.NAX_HEADER ++ kernelSource("kernels/moe/gather_qmm_nax_mapped_header.metal") };
pub const moe_wide_kernel: Kernel = .{ .slot = kernelSlot("kernels.moe_wide_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_moe_wide", .ins = &.{ "X", "W", "WS", "WB", "tiles", "tile_count", "SC", "PR", "RMAP" }, .outs = &.{"Y"}, .source = kernelSource("plugins/inkling2/kernels/moe_wide.metal"), .header = bank_header };
/// A concurrent step's experts on the matrix units (MOE_CONC_NAX): the narrow sorted-tile bf16 NAX MoE over the pack's
/// banks (`moeNaxNarrow`, 16 x 64 tiles), its tile variants (MOE_NARROW_V2, `moeNaxNarrowV2`), and the down variant
/// that stores each sorted row at its pick's position (`ORIG`) for a tail that sums the picks in pick order.
pub const moe_nax_narrow_kernel: Kernel = .{ .slot = kernelSlot("kernels.moe_nax_narrow_kernel"), .origin = .plugin, .rows = &.{.MOE_CONC_NAX}, .name = "msv_inkling2_moe_nax_narrow", .ins = &.{ "X", "W", "WS", "WB", "tiles", "tile_count", "SC", "PR", "RMAP" }, .outs = &.{"Y"}, .source = @embedFile("../../kernels/moe_nax_narrow.metal"), .header = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ bank_header };
pub const moe_nax_narrow_v2_kernel: Kernel = .{ .slot = kernelSlot("kernels.moe_nax_narrow_v2_kernel"), .origin = .plugin, .rows = &.{ .MOE_CONC_NAX, .MOE_NARROW_V2 }, .name = "msv_inkling2_moe_nax_narrow_v2", .ins = &.{ "X", "W", "WS", "WB", "tiles", "tile_count", "SC", "PR", "RMAP" }, .outs = &.{"Y"}, .source = @embedFile("../../kernels/moe_nax_narrow_v2.metal"), .header = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ v3_header };
pub const moe_nax_narrow_v2_unsort_kernel: Kernel = .{ .slot = kernelSlot("kernels.moe_nax_narrow_v2_unsort_kernel"), .origin = .plugin, .rows = &.{ .MOE_CONC_NAX, .MOE_NARROW_V2, .FEW_TAIL_INV }, .name = "msv_inkling2_moe_nax_narrow_v2_unsort", .ins = &.{ "X", "W", "WS", "WB", "tiles", "tile_count", "SC", "PR", "ORIG" }, .outs = &.{"Y"}, .source = "#define UNSORT 1\n" ++ @embedFile("../../kernels/moe_nax_narrow_v2.metal"), .header = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ v3_header };
pub const router_kernel: Kernel = .{ .slot = kernelSlot("kernels.router_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_router", .ins = &.{ "X", "RT" }, .outs = &.{"SC"}, .source = kernelSource("plugins/inkling2/kernels/router.metal") };
pub const relattn_nax_kernel: Kernel = .{ .slot = kernelSlot("kernels.relattn_nax_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_relattn_nax", .ins = &.{ "q", "k", "v", "rel", "rproj", "sinks", "sizes", "scale" }, .outs = &.{"out"}, .source = kernelSource("plugins/inkling2/kernels/relattn_nax.metal"), .header = mask_header ++ kernelSource("kernels/common/mpp_tensor_ops.metal"), .contiguous = false };
pub const relsplit_nax_kernel: Kernel = .{ .slot = kernelSlot("kernels.relsplit_nax_kernel"), .origin = .plugin, .rows = &.{.FUSED, .SPLIT_KPS_SLIDE, .SPLIT_KPS_GLOBAL, .SPLIT_KPS_SLIDE_CONC, .SPLIT_KPS_GLOBAL_CONC}, .name = "msv_inkling2_relsplit_nax", .ins = &.{ "q", "k0", "k1", "k2", "k3", "v0", "v1", "v2", "v3", "q0", "q1", "q2", "q3", "kb", "vb", "rel", "rproj", "sinks", "GATE", "TMETA", "sizes" }, .outs = &.{ "PART", "ML", "OUT" }, .source = kernelSource("plugins/inkling2/kernels/relsplit_nax.metal"), .header = mask_header ++ kernelSource("kernels/common/mpp_tensor_ops.metal"), .contiguous = false };
pub const relsplit_nax_opt_kernel: Kernel = .{ .slot = kernelSlot("kernels.relsplit_nax_opt_kernel"), .origin = .plugin, .rows = &.{.RELSPLIT_OPT, .SPLIT_KPS_SLIDE, .SPLIT_KPS_GLOBAL, .SPLIT_KPS_SLIDE_CONC, .SPLIT_KPS_GLOBAL_CONC}, .name = "msv_inkling2_relsplit_nax_opt", .ins = &.{ "q", "k0", "k1", "k2", "k3", "v0", "v1", "v2", "v3", "q0", "q1", "q2", "q3", "kb", "vb", "rel", "rproj", "sinks", "GATE", "TMETA", "sizes" }, .outs = &.{ "PART", "ML", "OUT" }, .source = @embedFile("../../kernels/relsplit_nax_opt.metal"), .header = mask_header ++ kernelSource("kernels/common/mpp_tensor_ops.metal"), .contiguous = false };
pub const relsplit_nax_opt_8l_kernel: Kernel = .{ .slot = kernelSlot("kernels.relsplit_nax_opt_8l_kernel"), .origin = .plugin, .rows = &.{.RELSPLIT_OPT, .SPLIT_KPS_SLIDE, .SPLIT_KPS_GLOBAL, .SPLIT_KPS_SLIDE_CONC, .SPLIT_KPS_GLOBAL_CONC}, .name = "msv_inkling2_relsplit_nax_opt_8l", .ins = &.{ "q", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "kb", "vb", "rel", "rproj", "sinks", "GATE", "TMETA", "sizes" }, .outs = &.{ "PART", "ML", "OUT" }, .source = @embedFile("../../kernels/relsplit_nax_opt_8l.metal"), .header = mask_header ++ kernelSource("kernels/common/mpp_tensor_ops.metal"), .contiguous = false };
pub const relsplit_nax_gqa1_8l_kernel: Kernel = .{ .slot = kernelSlot("kernels.relsplit_nax_gqa1_8l_kernel"), .origin = .plugin, .rows = &.{.RELSPLIT_OPT, .SPLIT_KPS_SLIDE, .SPLIT_KPS_GLOBAL, .SPLIT_KPS_SLIDE_CONC, .SPLIT_KPS_GLOBAL_CONC}, .name = "msv_inkling2_relsplit_nax_gqa1_8l", .ins = &.{ "q", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "kb", "vb", "rel", "rproj", "sinks", "GATE", "TMETA", "sizes" }, .outs = &.{ "PART", "ML", "OUT" }, .source = @embedFile("../../kernels/relsplit_nax_gqa1_8l_defs.metal") ++ @embedFile("../../kernels/relsplit_nax_gqa1.metal"), .header = mask_header ++ kernelSource("kernels/common/mpp_tensor_ops.metal"), .contiguous = false };
pub const relsplit_lanes_kernel: Kernel = .{ .slot = kernelSlot("kernels.relsplit_lanes_kernel"), .origin = .plugin, .rows = &.{ .FUSED, .SPLIT_KPS_SLIDE, .SPLIT_KPS_GLOBAL }, .name = "msv_inkling2_relsplit_lanes", .ins = &.{ "q", "k0", "k1", "k2", "k3", "v0", "v1", "v2", "v3", "q0", "q1", "q2", "q3", "kb", "vb", "rel", "rproj", "sinks", "GATE", "TMETA", "sizes" }, .outs = &.{ "PART", "ML", "OUT" }, .source = kernelSource("plugins/inkling2/kernels/relsplit_lanes.metal"), .header = mask_header ++ lanes_header, .contiguous = false };
pub const relsplit_kernel: Kernel = .{ .slot = kernelSlot("kernels.relsplit_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_relsplit", .ins = &.{ "q", "k", "v", "kb", "vb", "rel", "sinks", "sizes", "scale" }, .outs = &.{ "PART", "ML" }, .source = kernelSource("plugins/inkling2/kernels/relsplit.metal"), .contiguous = false, .header = mask_header };
pub const relcomb_kernel: Kernel = .{ .slot = kernelSlot("kernels.relcomb_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_relcomb", .ins = &.{ "PART", "ML", "GATE" }, .outs = &.{"OUT"}, .source = kernelSource("plugins/inkling2/kernels/relcomb.metal"), .header = mask_header };
/// The Markov kernels' argmax order.
const markov_header = kernelSource("plugins/inkling2/kernels/markov_header.metal");
pub const markov_rnn_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_rnn_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_rnn", .ins = &.{ "W", "B", "ST", "PREV", "ROWS", "NEW", "TOK", "AT" }, .outs = &.{"P"}, .source = kernelSource("plugins/inkling2/kernels/markov_rnn.metal") };
pub const markov_fold_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_fold_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_fold", .ins = &.{ "P", "FOLD", "FB", "BASE", "AT", "CAP" }, .outs = &.{ "PM", "PI", "PS" }, .source = kernelSource("plugins/inkling2/kernels/markov_fold.metal"), .header = markov_header };
pub const markov_fold_q8_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_fold_q8_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_fold_q8", .ins = &.{ "P", "FQ", "FS", "FQB", "FB", "BASE", "AT", "CAP", "LPARAMS" }, .outs = &.{ "PM", "PI", "PS", "GM", "SCALED" }, .source = kernelSource("plugins/inkling2/kernels/markov_fold_q8.metal"), .header = markov_header };
/// `MLX_SERVE_INKLING2_MARKOV_Q8` (opt-in): one RNN step over a block's precomputed context, and the int8 fold a vocab row.
pub const markov_step_rnn_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_step_rnn_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_step_rnn", .ins = &.{ "W", "KAPPA", "ST", "PREV", "TOK", "AT" }, .outs = &.{"P"}, .source = kernelSource("plugins/inkling2/kernels/markov_step_rnn.metal") };
pub const markov_fold_q8_row_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_fold_q8_row_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_fold_q8_row", .ins = &.{ "P", "FQ", "FSC", "BASE", "AT", "CAP" }, .outs = &.{ "PM", "PI", "PS" }, .source = kernelSource("plugins/inkling2/kernels/markov_fold_q8_row.metal"), .header = markov_header };
pub const markov_pick_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_pick_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_pick", .ins = &.{ "PM", "PI", "PS", "P", "ST", "CAP" }, .outs = &.{ "TOKN", "CONF", "NST" }, .source = kernelSource("plugins/inkling2/kernels/markov_pick.metal"), .header = markov_header };
pub const markov_fold_batch_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_fold_batch_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_fold_batch", .ins = &.{ "P", "FOLD", "FB", "BASE", "AT", "CAP" }, .outs = &.{ "PM", "PI", "PS" }, .source = kernelSource("plugins/inkling2/kernels/markov_fold_batch.metal"), .header = markov_header };
pub const markov_pick_batch_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_pick_batch_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_pick_batch", .ins = &.{ "PM", "PI", "PS", "P", "ST", "CAP" }, .outs = &.{ "TOKN", "CONF", "NST" }, .source = kernelSource("plugins/inkling2/kernels/markov_pick_batch.metal"), .header = markov_header };
pub const markov_pick_sample_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_pick_sample_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_pick_sample", .ins = &.{ "PM", "PI", "P", "ST", "CAP", "LPARAMS", "SEEDS", "AT" }, .outs = &.{ "TOKN", "CANDS", "PROBS", "DRAW", "NST" }, .source = kernelSource("plugins/inkling2/kernels/markov_pick_sample.metal"), .header = markov_header };
pub const markov_pick_rnn_kernel: Kernel = .{ .slot = kernelSlot("kernels.markov_pick_rnn_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_markov_pick_rnn", .ins = &.{ "PM", "PI", "PS", "GM", "P", "ST", "CAP", "W", "B", "PREV", "ROWS", "NEW", "AT" }, .outs = &.{ "TOKN", "CONF", "NST", "PN", "LSE" }, .source = kernelSource("plugins/inkling2/kernels/markov_pick_rnn.metal"), .header = markov_header };
pub const relslots_kernel: Kernel = .{ .slot = kernelSlot("kernels.relslots_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_relslots", .ins = &.{ "q", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "rel", "sinks", "KEYS", "scale" }, .outs = &.{ "PART", "ML" }, .source = kernelSource("plugins/inkling2/kernels/relslots.metal"), .contiguous = false, .header = mask_header };
pub const relmask_kernel: Kernel = .{ .slot = kernelSlot("kernels.relmask_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_relmask", .ins = &.{ "rel", "sinks", "sizes" }, .outs = &.{"M"}, .source = kernelSource("plugins/inkling2/kernels/relmask.metal"), .header = mask_header };
pub const sum_kernel: Kernel = .{ .slot = kernelSlot("kernels.sum_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_sum", .ins = &.{ "DN", "IDX", "INV", "SC", "WTS", "RES", "ST", "MW", "PR", "PARENT" }, .outs = &.{ "HOUT", "XM" }, .source = kernelSource("plugins/inkling2/kernels/sum.metal") };
pub const sum_tiled_kernel: Kernel = .{ .slot = kernelSlot("kernels.sum_tiled_kernel"), .origin = .plugin, .rows = &.{.SUM_TILED}, .name = "msv_inkling2_sum_tiled", .ins = &.{ "DN", "IDX", "INV", "SC", "WTS", "RES", "ST", "MW", "PR" }, .outs = &.{ "HOUT", "XM" }, .source = @embedFile("../../kernels/sum_tiled.metal") };
pub const sum_tiled_nst_kernel: Kernel = .{ .slot = kernelSlot("kernels.sum_tiled_nst_kernel"), .origin = .plugin, .rows = &.{.SUM_CSTATE}, .name = "msv_inkling2_sum_tiled_nst", .ins = &.{ "DN", "IDX", "INV", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP" }, .outs = &.{ "HOUT", "NST" }, .source = @embedFile("../../kernels/sum_tiled_nst.metal"), .contiguous = false };
pub const few_tail_kernel: Kernel = .{ .slot = kernelSlot("kernels.few_tail_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_few_tail", .ins = &.{ "DN", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP", "PARENT" }, .outs = &.{ "HOUT", "XM", "WIN" }, .source = @embedFile("../../kernels/few_tail.metal") };
pub const few_tail_strided_kernel: Kernel = .{ .slot = kernelSlot("kernels.few_tail_strided_kernel"), .origin = .plugin, .rows = &.{.FEW_TAIL_STRIDED}, .name = "msv_inkling2_few_tail_strided", .ins = &.{ "DN", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP", "PARENT" }, .outs = &.{ "HOUT", "XM", "WIN" }, .source = "#define STRIDED_KVO 1\n" ++ @embedFile("../../kernels/few_tail.metal"), .contiguous = false };
pub const commit_gather_few_kernel: Kernel = .{ .slot = kernelSlot("kernels.commit_gather_few_kernel"), .origin = .plugin, .rows = &.{ .COMMIT_FUSE, .COMMIT_FUSE_CONC }, .name = "msv_inkling2_commit_gather_few", .ins = &.{ "K", "V", "WIN", "KV_IDS", "CONV_IDS" }, .outs = &.{ "KS", "VS", "CONV_ST" }, .source = @embedFile("../../kernels/commit_gather_few.metal") };
pub const commit_gather_few_split_kernel: Kernel = .{ .slot = kernelSlot("kernels.commit_gather_few_split_kernel"), .origin = .plugin, .rows = &.{ .COMMIT_FUSE, .COMMIT_FUSE_CONC }, .name = "msv_inkling2_commit_gather_few_split", .ins = &.{ "K", "V", "ST", "WIN", "KV_IDS", "CONV_IDS" }, .outs = &.{ "KS", "VS", "CONV_ST" }, .source = "#define SPLIT_ST 1\n" ++ @embedFile("../../kernels/commit_gather_few.metal") };
/// `few_tail` over a concurrent step's sorted pairs (FEW_TAIL_INV): each pick read back through `INV`, summed in pick
/// order; and `few_tail` itself at a concurrent step's width (up to `step_packed_rows` rows), for pairs stored in pick
/// order. The few-row path's kernels above keep `packed_rows`.
pub const few_tail_inv_kernel: Kernel = .{ .slot = kernelSlot("kernels.few_tail_inv_kernel"), .origin = .plugin, .rows = &.{.FEW_TAIL_INV}, .name = "msv_inkling2_few_tail_inv", .ins = &.{ "DN", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP", "PARENT", "INV" }, .outs = &.{ "HOUT", "XM", "WIN" }, .source = "#define USE_INV 1\n#define FEW_MAX_S 128\n" ++ @embedFile("../../kernels/few_tail.metal") };
pub const few_tail_inv_strided_kernel: Kernel = .{ .slot = kernelSlot("kernels.few_tail_inv_strided_kernel"), .origin = .plugin, .rows = &.{ .FEW_TAIL_INV, .FEW_TAIL_STRIDED }, .name = "msv_inkling2_few_tail_inv_strided", .ins = &.{ "DN", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP", "PARENT", "INV" }, .outs = &.{ "HOUT", "XM", "WIN" }, .source = "#define STRIDED_KVO 1\n#define USE_INV 1\n#define FEW_MAX_S 128\n" ++ @embedFile("../../kernels/few_tail.metal"), .contiguous = false };
pub const few_tail_wide_kernel: Kernel = .{ .slot = kernelSlot("kernels.few_tail_wide_kernel"), .origin = .plugin, .rows = &.{.FEW_TAIL_INV}, .name = "msv_inkling2_few_tail_wide", .ins = &.{ "DN", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP", "PARENT" }, .outs = &.{ "HOUT", "XM", "WIN" }, .source = "#define FEW_MAX_S 128\n" ++ @embedFile("../../kernels/few_tail.metal") };
pub const few_tail_wide_strided_kernel: Kernel = .{ .slot = kernelSlot("kernels.few_tail_wide_strided_kernel"), .origin = .plugin, .rows = &.{ .FEW_TAIL_INV, .FEW_TAIL_STRIDED }, .name = "msv_inkling2_few_tail_wide_strided", .ins = &.{ "DN", "IDX", "SC", "WTS", "RES", "ST", "MW", "PR", "KP", "VP", "OP", "PARENT" }, .outs = &.{ "HOUT", "XM", "WIN" }, .source = "#define STRIDED_KVO 1\n#define FEW_MAX_S 128\n" ++ @embedFile("../../kernels/few_tail.metal"), .contiguous = false };
pub const state_kernel: Kernel = .{ .slot = kernelSlot("kernels.state_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_state", .ins = &.{ "ST", "KP", "VP", "OP", "XM" }, .outs = &.{"NST"}, .source = kernelSource("plugins/inkling2/kernels/state.metal") };
pub const state_strided_kernel: Kernel = .{ .slot = kernelSlot("kernels.state_strided_kernel"), .origin = .plugin, .rows = &.{.STATE_STRIDED}, .name = "msv_inkling2_state_strided", .ins = &.{ "ST", "KP", "VP", "OP", "XM" }, .outs = &.{"NST"}, .source = @embedFile("../../kernels/state_strided.metal"), .contiguous = false };
pub const sample_mass_kernel: Kernel = .{ .slot = kernelSlot("kernels.sample_mass_kernel"), .origin = .main, .rows = &.{.FUSED}, .name = "msv_inkling2_sample_mass", .ins = &.{ "LOGITS", "SUPPRESS", "LPARAMS" }, .outs = &.{"PMASS"}, .source = kernelSource("plugins/inkling2/kernels/sample_tree_mass.metal") };
pub const sample_search_kernel: Kernel = .{ .slot = kernelSlot("kernels.sample_search_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_sample_search", .ins = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "PMASS" }, .outs = &.{"VROW"}, .source = kernelSource("plugins/inkling2/kernels/sample_tree_search.metal"), .header = mask_header };
pub const sample_draw_kernel: Kernel = .{ .slot = kernelSlot("kernels.sample_draw_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_sample_draw", .ins = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "VROW", "SEEDS", "TMETA", "CANDS", "NEXT_Q", "DRAWS" }, .outs = &.{"SELECTED"}, .source = kernelSource("plugins/inkling2/kernels/sample_tree_draw.metal"), .header = mask_header };
pub const accept_tree_kernel: Kernel = .{ .slot = kernelSlot("kernels.accept_tree_kernel"), .origin = .plugin, .rows = &.{.FUSED}, .name = "msv_inkling2_accept_tree", .ins = &.{ "TOKENS", "PARENT", "SELECTED", "ACCEPT_CAP", "STOPS", "N_STOPS" }, .outs = &.{"RESULT"}, .source = kernelSource("plugins/inkling2/kernels/accept_tree.metal") };
pub const accept_tree_greedy_kernel: Kernel = .{ .slot = kernelSlot("kernels.accept_tree_greedy_kernel"), .origin = .plugin, .rows = &.{.GREEDY_ACCEPT_2K}, .name = "msv_inkling2_accept_tree_greedy", .ins = &.{ "TOKENS", "PARENT", "PMASS", "ACCEPT_CAP", "STOPS", "N_STOPS" }, .outs = &.{"RESULT"}, .source = @embedFile("../../kernels/accept_tree_greedy.metal"), .header = mask_header };
const moe_route_sort_src = @embedFile("../../kernels/moe_route_sort.metal");
pub const route_hist_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_hist_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT, .MOE_CONC_NAX, .MOE_CONC_I8 }, .name = "msv_inkling2_route_hist", .ins = &.{ "FLAT", "PARAMS" }, .outs = &.{"BHIST"}, .source = "#define PASS 1\n" ++ moe_route_sort_src };
pub const route_prefix_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_prefix_kernel"), .origin = .plugin, .rows = &.{.ROUTE_SORT}, .name = "msv_inkling2_route_prefix", .ins = &.{ "BHIST", "PARAMS" }, .outs = &.{"BOFF"}, .source = "#define PASS 2\n" ++ moe_route_sort_src };
pub const route_prefix_tiles_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_prefix_tiles_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT, .MOE_CONC_NAX, .MOE_CONC_I8 }, .name = "msv_inkling2_route_prefix_tiles", .ins = &.{ "BHIST", "PARAMS" }, .outs = &.{ "BOFF", "TILES", "TCOUNT" }, .source = "#define PASS 2\n#define EMIT_TILES 1\n" ++ moe_route_sort_src };
pub const route_scatter_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_scatter_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT, .MOE_CONC_NAX, .MOE_CONC_I8 }, .name = "msv_inkling2_route_scatter", .ins = &.{ "FLAT", "BOFF", "PARAMS" }, .outs = &.{ "SEL", "TOKEN", "INV" }, .source = "#define PASS 3\n" ++ moe_route_sort_src };
/// The route sort over ROUTE_SORT_BLOCKS's blocks (`DYN_BLOCKS`: PARAMS[3] threadgroups, not 64).
pub const route_hist_dyn_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_hist_dyn_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT_BLOCKS, .ROUTE_SORT, .MOE_CONC_NAX, .MOE_CONC_I8 }, .name = "msv_inkling2_route_hist_dyn", .ins = &.{ "FLAT", "PARAMS" }, .outs = &.{"BHIST"}, .source = "#define PASS 1\n#define DYN_BLOCKS 1\n" ++ moe_route_sort_src };
pub const route_prefix_dyn_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_prefix_dyn_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT_BLOCKS, .ROUTE_SORT }, .name = "msv_inkling2_route_prefix_dyn", .ins = &.{ "BHIST", "PARAMS" }, .outs = &.{"BOFF"}, .source = "#define PASS 2\n#define DYN_BLOCKS 1\n" ++ moe_route_sort_src };
pub const route_prefix_tiles_dyn_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_prefix_tiles_dyn_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT_BLOCKS, .ROUTE_SORT, .MOE_CONC_NAX, .MOE_CONC_I8 }, .name = "msv_inkling2_route_prefix_tiles_dyn", .ins = &.{ "BHIST", "PARAMS" }, .outs = &.{ "BOFF", "TILES", "TCOUNT" }, .source = "#define PASS 2\n#define EMIT_TILES 1\n#define DYN_BLOCKS 1\n" ++ moe_route_sort_src };
pub const route_scatter_dyn_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_scatter_dyn_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT_BLOCKS, .ROUTE_SORT, .MOE_CONC_NAX, .MOE_CONC_I8 }, .name = "msv_inkling2_route_scatter_dyn", .ins = &.{ "FLAT", "BOFF", "PARAMS" }, .outs = &.{ "SEL", "TOKEN", "INV" }, .source = "#define PASS 3\n#define DYN_BLOCKS 1\n" ++ moe_route_sort_src };
pub const route_scatter_orig_dyn_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_scatter_orig_dyn_kernel"), .origin = .plugin, .rows = &.{ .ROUTE_SORT_BLOCKS, .MOE_CONC_NAX, .FEW_TAIL_INV }, .name = "msv_inkling2_route_scatter_orig_dyn", .ins = &.{ "FLAT", "BOFF", "PARAMS" }, .outs = &.{ "SEL", "TOKEN", "INV", "ORIG" }, .source = "#define PASS 3\n#define EMIT_ORIG 1\n#define DYN_BLOCKS 1\n" ++ moe_route_sort_src };
/// The scatter that also stores each sorted pair's pick position (`ORIG`), for a concurrent step's down that writes in
/// pick order.
pub const route_scatter_orig_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_scatter_orig_kernel"), .origin = .plugin, .rows = &.{ .MOE_CONC_NAX, .FEW_TAIL_INV }, .name = "msv_inkling2_route_scatter_orig", .ins = &.{ "FLAT", "BOFF", "PARAMS" }, .outs = &.{ "SEL", "TOKEN", "INV", "ORIG" }, .source = "#define PASS 3\n#define EMIT_ORIG 1\n" ++ moe_route_sort_src };
pub const route_from_order_kernel: Kernel = .{ .slot = kernelSlot("kernels.route_from_order_kernel"), .origin = .plugin, .rows = &.{.ROUTE_ORDER}, .name = "msv_inkling2_route_from_order", .ins = &.{ "FLAT", "ORDER" }, .outs = &.{ "SEL", "TOKEN", "INV" }, .source = @embedFile("../../kernels/route_from_order.metal") };
/// The step kernels serve (`INKLING2_HINT8_FUSED` on a Metal build, as the serving load's facts hold it).
pub fn enabled() bool {
    return registry.facts().fused;
}

/// A launch's template argument. One built from a lever's handle (`by`) carries its row, and the launch records the
/// row served.
pub const TArg = union(enum) {
    dtype: Dtype,
    int: c_int,
    flag: bool,
    lever_dtype: struct { v: Dtype, row: registry.Id },
    lever_int: struct { v: c_int, row: registry.Id },
    lever_flag: struct { v: bool, row: registry.Id },

    /// The value as MLX takes it.
    pub fn plain(t: TArg) TArg {
        return switch (t) {
            .lever_dtype => |x| .{ .dtype = x.v },
            .lever_int => |x| .{ .int = x.v },
            .lever_flag => |x| .{ .flag = x.v },
            else => t,
        };
    }

    /// The lever it was built from, or null.
    pub fn row(t: TArg) ?registry.Id {
        return switch (t) {
            .lever_dtype => |x| x.row,
            .lever_int => |x| x.row,
            .lever_flag => |x| x.row,
            else => null,
        };
    }

    /// `t` built from the handle `lv` (a `registry.Lever`, or an optional one: null leaves `t` plain).
    pub fn by(lv: anytype, t: TArg) TArg {
        const T = @TypeOf(lv);
        const L = switch (@typeInfo(T)) {
            .optional => |o| o.child,
            else => T,
        };
        if (@typeInfo(T) == .optional) {
            if (lv == null) return t;
        }
        const id = L.row_id;
        return switch (t) {
            .dtype => |d| .{ .lever_dtype = .{ .v = d, .row = id } },
            .int => |x| .{ .lever_int = .{ .v = x, .row = id } },
            .flag => |f| .{ .lever_flag = .{ .v = f, .row = id } },
            else => t,
        };
    }
};
pub const Out = struct { shape: []const c_int, dtype: Dtype };
/// An output a kernel variant never writes.
pub const unused: Out = .{ .shape = &.{1}, .dtype = .float32 };

pub const TArgs = []const struct { [*:0]const u8, TArg };

/// `outs` of `k` over `grid` threads in threadgroups of `tg`, owned by `g`.
pub fn launch(g: *Graph, k: *const Kernel, inputs: []const Array, comptime n: usize, outs: [n]Out, grid: c_int, tg: c_int, targs: TArgs) ![n]Array {
    return launchGrid(g, k, inputs, n, outs, .{ grid, 1, 1 }, .{ tg, 1, 1 }, targs);
}

/// One launch: runs it, then records "served" for `k`'s owners and the levers its template arguments came from
/// (`registry.launched`). A launch the pipeline refuses (`ThreadLimit`) records nothing; its site names the refusal.
pub fn launchGrid(g: *Graph, k: *const Kernel, inputs: []const Array, comptime n: usize, outs: [n]Out, grid: [3]c_int, tg: [3]c_int, targs: TArgs) ![n]Array {
    const res = try launchQuiet(g, k, inputs, n, outs, grid, tg, targs);
    var tags: [8]registry.Id = undefined;
    var nt: usize = 0;
    for (targs) |t| if (t[1].row()) |r| if (nt < tags.len) {
        tags[nt] = r;
        nt += 1;
    };
    registry.launched(k.rows, tags[0..nt]);
    return res;
}

/// Every GPU test's first statement: installs the latching MLX error handler and fails
/// when an MLX error is pending. `mlx.check` reports a failed call but leaves its error latched, so an error the test
/// before left would otherwise silence later work (a launch skips its threadgroup proof while one is pending). The
/// pending error is consumed and named, so the failure lands beside the test that left it.
pub fn gpuTestStart() !void {
    if (!builtin.is_test) @compileError("kernels.gpuTestStart is for tests");
    mlx.installErrorHandler();
    var eb: [512]u8 = undefined;
    if (mlx.takeError(&eb)) |e| {
        std.debug.print("an MLX error the test before this one left pending: {s}\n", .{e});
        return error.MlxErrorPending;
    }
}

/// The Metal math modes MLX compiles a custom kernel in (`mlx::core::fast::MathMode`).
pub const MathMode = enum { safe, relaxed, fast };

/// The math mode every kernel this plugin builds compiles in, stated once: safe math, MLX's default. `launchQuiet`
/// below is the plugin's one pipeline builder. On both of its paths (the host's `HostGpu.kernel` and the direct
/// `mlx_fast_metal_kernel_new`) MLX makes the kernel with its default `fast::CompileOptions{}`
/// (`MTL::MathModeSafe`, fast math off). mlx-c at the kit's pin takes no compile options, so this names that default
/// and does not set it. The GPU test "gpu-h8: math mode: ..." builds a kernel through `launchQuiet` and fails if it
/// is ever not safe math. The masked and empty-row rules (`mask_header`) depend on it.
pub const math_mode: MathMode = .safe;

/// The one definition of a masked score (`INK_MASKED`), an online softmax's running-max floor (`INK_MAX_FLOOR`) and
/// the empty-row rule (`ink_inv_den`: a denominator of 0 gives 0), in safe math (`math_mode`). It heads every
/// plugin-origin kernel that masks a score or divides by a softmax denominator. Builtin-byte kernels
/// (`.origin = .main`) keep their own text.
pub const mask_header: [:0]const u8 = @embedFile("../../kernels/mask.metal");

/// A launch that records nothing: the pipeline replay's at load.
fn launchQuiet(g: *Graph, k: *const Kernel, inputs: []const Array, comptime n: usize, outs: [n]Out, grid: [3]c_int, tg: [3]c_int, targs: TArgs) ![n]Array {
    if (contractRefusal(k, &outs)) |why| {
        log.err("[inkling2_hint8] kernel {s} refused: {s}\n", .{ std.mem.span(k.name), why });
        return error.KernelContractRefused;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    if (k.init_value) |init_v| try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(cfg, init_v));
    for (targs) |t| switch (t[1].plain()) {
        .dtype => |d| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t[0], d)),
        .int => |v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], v)),
        .flag => |v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, t[0], v)),
        else => unreachable,
    };
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    var launched = false;
    if (kernel_host) |h| if (h.t != kernel_host_declined) {
        const hk: ?*anyopaque = if (k.slot.host_src == h.t) k.slot.host_built else blk: {
            var in_s: [32]sdk_host.abi.Str = undefined;
            var out_s: [8]sdk_host.abi.Str = undefined;
            if (k.ins.len > in_s.len or k.outs.len > out_s.len) break :blk null;
            for (k.ins, in_s[0..k.ins.len]) |s, *dst| dst.* = sdk_host.abi.Str.of(std.mem.span(s));
            for (k.outs, out_s[0..k.outs.len]) |s, *dst| dst.* = sdk_host.abi.Str.of(std.mem.span(s));
            const src_s = std.mem.span(try textOf(k));
            const hdr_s = std.mem.span(k.header);
            const desc: sdk_host.abi.KernelDesc = .{
                .backend = .metal,
                .ensure_row_contiguous = k.contiguous,
                .atomic_outputs = k.atomic_outputs,
                .digest = sdk_host.digest(src_s, hdr_s),
                .name = sdk_host.abi.Str.of(std.mem.span(k.name)),
                .source = sdk_host.abi.Str.of(src_s),
                .header = sdk_host.abi.Str.of(hdr_s),
                .inputs = .of(in_s[0..k.ins.len]),
                .outputs = .of(out_s[0..k.outs.len]),
            };
            const made = h.kernel(&desc);
            k.slot.host_src = h.t;
            k.slot.host_built = made;
            break :blk made;
        };
        if (hk) |handle| {
            var h_ov: sdk_host.abi.VectorArray = .{ .ctx = ov.ctx };
            const g_tbl = h.gpu();
            const v = g_tbl.launch(g_tbl.ctx, &h_ov, handle, .{ .ctx = iv.ctx }, .{ .ctx = cfg.ctx }, .{ .ctx = g.s.ctx });
            ov.ctx = h_ov.ctx;
            if (v.isOk()) {
                launched = true;
            } else if (v.code == .unsupported) {
                kernel_host_declined = h.t;
                k.slot.host_src = null;
                k.slot.host_built = null;
            } else {
                return error.MlxError;
            }
        }
    };
    if (!launched) {
        const kernel = k.slot.built orelse blk: {
            const ins_v = mlx.mlx_vector_string_new_data(k.ins.ptr, k.ins.len);
            defer _ = mlx.mlx_vector_string_free(ins_v);
            const outs_v = mlx.mlx_vector_string_new_data(k.outs.ptr, k.outs.len);
            defer _ = mlx.mlx_vector_string_free(outs_v);
            const made = mlx.mlx_fast_metal_kernel_new(k.name, ins_v, outs_v, try textOf(k), k.header, k.contiguous, k.atomic_outputs);
            if (made.ctx == null) return error.MetalKernelCompileFailed;
            k.slot.built = made;
            break :blk made;
        };
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, g.s));
    }
    if (pipes.watching) pipes.saw(k, inputs, &outs, grid, tg, targs);
    if (unproven(k, tg, targs)) |key| if (!mlx.errorPending()) {
        _ = mlx.mlx_eval(ov);
        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) return error.ThreadLimit;
        // A full table re-proves: correct, one evaluation a launch.
        if (!mlx.errorPending() and probed_n < probed.len) {
            probed[probed_n] = key;
            probed_n += 1;
        }
    };
    var res: [n]Array = undefined;
    for (&res, 0..) |*r, i| {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&o, ov, i));
        r.* = try g.adopt(o);
    }
    return res;
}


/// SHA-256 over every embedded plugin Metal kernel's name, header, and source so pipeline cache records
/// automatically invalidate whenever a dynamic plugin rebuild changes Metal templates or code.
pub fn sourcesDigest() [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (all_kernels) |k| {
        h.update(std.mem.span(k.name));
        h.update("\x00");
        h.update(std.mem.span(k.header));
        h.update("\x00");
        // `defines` then `source`: the same digest as their joined text.
        h.update(std.mem.span(k.defines));
        h.update(std.mem.span(k.source));
        h.update("\x00");
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

/// The plugin's kernel pipelines (`MLX_SERVE_INKLING2_PIPELINES_AT_LOAD`): MLX builds one for each kernel, template
/// arguments and input and output dtypes at its first launch. At load the build's record is replayed on zero inputs of
/// its launches' shapes, and until the load is ready (`ready`: its replay, warm-up and own requests) each first launch
/// is appended to it. From ready on, and in a process that replays a closed record or runs with the switch off, a
/// launch does no work for it: the one `watching` test in `launchGrid`.
pub const Pipes = struct {
    seen: [1024]u64 = undefined,
    n: usize = 0,
    /// Launches the record held at this load, and first launches the load added to it before ready.
    held: u64 = 0,
    added: u64 = 0,
    record: [512]u8 = undefined,
    record_len: usize = 0,
    replaying: bool = false,
    /// Each launch is looked up, and a first one appended unless `replaying`: from `pipelinesAtLoad` to `ready`.
    watching: bool = false,

    /// The line that ends a complete record: a load whose warm-up launched nothing it lacked.
    pub const closed_mark = "#closed";

    /// The load is ready: no later launch looks anything up. A record this load replayed and added nothing to is
    /// complete for the load's warm-up and is closed, so the next load replays it and watches nothing; one that grew
    /// (or is still empty) stays open for the next load's warm-up, which may take another path (a stored ladder's warm
    /// prompt in place of the rounds' timing).
    pub fn ready(p: *Pipes) void {
        if (!p.watching) return;
        p.watching = false;
        if (p.record_len == 0) return;
        const complete = p.added == 0 and p.held > 0;
        if (complete) if (std.c.fopen(@ptrCast(&p.record), "ab")) |fh| {
            _ = std.c.fwrite(closed_mark ++ "\n", 1, closed_mark.len + 1, fh);
            _ = std.c.fclose(fh);
        };
        log.info("[inkling2] pipelines at load: record closed at ready, {d} first launches added ({d} kept){s}\n", .{ p.added, p.n, if (complete) ", record complete" else "" });
    }

    /// One launch of a kernel within this process: its template arguments' names (by address) and values, its inputs'
    /// and outputs' dtypes. Never 0.
    fn sigOf(inputs: []const Array, outs: []const Out, targs: TArgs) u64 {
        const m: u64 = 0x100000001b3;
        var h: u64 = 0x9e3779b97f4a7c15;
        for (targs) |t| {
            const v: u64 = switch (t[1].plain()) {
                .dtype => |d| @as(u64, @intCast(@intFromEnum(d))),
                .int => |x| @as(u64, @as(u32, @bitCast(x))),
                .flag => |f| @as(u64, @intFromBool(f)),
                else => unreachable,
            };
            const at: u64 = @intCast(@intFromPtr(t[0]));
            h = (h ^ at ^ (v << 32)) *% m;
        }
        for (inputs) |x| {
            const d: u64 = @intCast(@intFromEnum(ops.dtype(x)));
            h = (h ^ d) *% m;
        }
        for (outs) |o| {
            const d: u64 = @intCast(@intFromEnum(o.dtype));
            h = (h ^ (d << 8)) *% m;
        }
        return h | 1;
    }

    fn keyOf(k: *const Kernel, inputs: []const Array, outs: []const Out, targs: TArgs) u64 {
        var h = std.hash.Wyhash.init(0x51ce);
        h.update(std.mem.span(k.name));
        for (targs) |t| {
            h.update(std.mem.span(t[0]));
            switch (t[1].plain()) {
                .dtype => |d| h.update(std.mem.asBytes(&d)),
                .int => |v| h.update(std.mem.asBytes(&v)),
                .flag => |v| h.update(std.mem.asBytes(&v)),
                else => unreachable,
            }
        }
        for (inputs) |x| {
            const d = ops.dtype(x);
            h.update(std.mem.asBytes(&d));
        }
        for (outs) |o| h.update(std.mem.asBytes(&o.dtype));
        return h.final();
    }

    /// `keyOf` for a record line: the same kernel, template arguments and dtypes give the same key.
    fn keyOfLine(r: *const RecordLine) u64 {
        var h = std.hash.Wyhash.init(0x51ce);
        h.update(std.mem.span(r.kernel.name));
        for (r.targs) |t| {
            h.update(std.mem.span(t[0]));
            switch (t[1].plain()) {
                .dtype => |d| h.update(std.mem.asBytes(&d)),
                .int => |v| h.update(std.mem.asBytes(&v)),
                .flag => |v| h.update(std.mem.asBytes(&v)),
                else => unreachable,
            }
        }
        for (r.ins) |x| h.update(std.mem.asBytes(&x.dtype));
        for (r.outs) |o| h.update(std.mem.asBytes(&o.dtype));
        return h.final();
    }

    fn saw(p: *Pipes, k: *const Kernel, inputs: []const Array, outs: []const Out, grid: [3]c_int, tg: [3]c_int, targs: TArgs) void {
        // A launch this kernel already made since the record opened (every decode step repeats its launches): no key
        // over the names, no scan of the seen keys.
        const sl = k.slot;
        if (sl.seen_epoch != pipes_epoch) {
            sl.seen_sigs = @splat(0);
            sl.seen_at = 0;
            sl.seen_epoch = pipes_epoch;
        }
        const sig = sigOf(inputs, outs, targs);
        if (std.mem.indexOfScalar(u64, &sl.seen_sigs, sig) != null) return;
        sl.seen_sigs[sl.seen_at] = sig;
        sl.seen_at = (sl.seen_at + 1) & 7;
        const key = keyOf(k, inputs, outs, targs);
        if (std.mem.indexOfScalar(u64, p.seen[0..p.n], key) != null) return;
        if (p.n < p.seen.len) {
            p.seen[p.n] = key;
            p.n += 1;
        }
        if (p.replaying) return;
        p.added += 1;
        log.debug("[inkling2] pipeline built before ready: {s} ({d} so far)\n", .{ k.name, p.added });
        if (p.record_len > 0) p.append(k, inputs, outs, grid, tg, targs) catch {};
    }

    /// One launch as a record line: name, grid, threadgroup, template arguments, inputs, outputs.
    fn append(p: *Pipes, k: *const Kernel, inputs: []const Array, outs: []const Out, grid: [3]c_int, tg: [3]c_int, targs: TArgs) !void {
        var buf: [8192]u8 = undefined;
        var at: usize = 0;
        const put = struct {
            fn f(b: []u8, n: *usize, comptime fmt: []const u8, args: anytype) !void {
                const w = try std.fmt.bufPrint(b[n.*..], fmt, args);
                n.* += w.len;
            }
        }.f;
        try put(&buf, &at, "{s}\t{d},{d},{d}\t{d},{d},{d}\t", .{ k.name, grid[0], grid[1], grid[2], tg[0], tg[1], tg[2] });
        for (targs) |t| switch (t[1].plain()) {
            .dtype => |d| try put(&buf, &at, "{s}=d{d};", .{ t[0], @intFromEnum(d) }),
            .int => |v| try put(&buf, &at, "{s}=i{d};", .{ t[0], v }),
            .flag => |v| try put(&buf, &at, "{s}=f{d};", .{ t[0], @intFromBool(v) }),
            else => unreachable,
        };
        try put(&buf, &at, "\t", .{});
        for (inputs) |x| {
            try put(&buf, &at, "{d}:", .{@intFromEnum(ops.dtype(x))});
            for (ops.shape(x), 0..) |d, i| try put(&buf, &at, "{s}{d}", .{ if (i == 0) "" else "x", d });
            try put(&buf, &at, ";", .{});
        }
        try put(&buf, &at, "\t", .{});
        for (outs) |o| {
            try put(&buf, &at, "{d}:", .{@intFromEnum(o.dtype)});
            for (o.shape, 0..) |d, i| try put(&buf, &at, "{s}{d}", .{ if (i == 0) "" else "x", d });
            try put(&buf, &at, ";", .{});
        }
        try put(&buf, &at, "\n", .{});
        const fh = std.c.fopen(@ptrCast(&p.record), "ab") orelse return error.PipelineRecordOpen;
        _ = std.c.fwrite(&buf, 1, at, fh);
        _ = std.c.fclose(fh);
    }
};
pub var pipes: Pipes = .{};
/// Moves at each `pipelinesAtLoad`: a kernel's seen launches (`Slot.seen_sigs`) hold for one record.
var pipes_epoch: u32 = 0;

/// A shape as a record writes it, `2x3`; empty for a scalar.
fn parseShape(a: std.mem.Allocator, txt: []const u8) ![]c_int {
    var out: std.ArrayList(c_int) = .empty;
    if (txt.len == 0) return out.toOwnedSlice(a);
    var it = std.mem.splitScalar(u8, txt, 'x');
    while (it.next()) |d| try out.append(a, try std.fmt.parseInt(c_int, d, 10));
    return out.toOwnedSlice(a);
}

/// One record line: a kernel's launch, its inputs as dtypes and shapes.
const RecordLine = struct {
    kernel: *const Kernel,
    grid: [3]c_int,
    tg: [3]c_int,
    targs: TArgs,
    ins: []const Out,
    outs: []const Out,
};

fn parseOuts(a: std.mem.Allocator, txt: []const u8) ![]const Out {
    var outs: std.ArrayList(Out) = .empty;
    var it = std.mem.splitScalar(u8, txt, ';');
    while (it.next()) |x| {
        if (x.len == 0) continue;
        const c = std.mem.indexOfScalar(u8, x, ':') orelse return error.PipelineRecordLine;
        try outs.append(a, .{ .shape = try parseShape(a, x[c + 1 ..]), .dtype = @enumFromInt(try std.fmt.parseInt(std.meta.Tag(Dtype), x[0..c], 10)) });
    }
    return outs.toOwnedSlice(a);
}

/// A record line parsed; null for a kernel this build does not have.
fn parseRecordLine(a: std.mem.Allocator, line: []const u8) !?RecordLine {
    var f = std.mem.splitScalar(u8, line, '\t');
    const name = f.next() orelse return error.PipelineRecordLine;
    const kp = for (all_kernels) |k| {
        if (std.mem.eql(u8, std.mem.span(k.name), name)) break k;
    } else return null;
    var r: RecordLine = .{ .kernel = kp, .grid = undefined, .tg = undefined, .targs = &.{}, .ins = &.{}, .outs = &.{} };
    for ([_]*[3]c_int{ &r.grid, &r.tg }) |dst| {
        var it = std.mem.splitScalar(u8, f.next() orelse return error.PipelineRecordLine, ',');
        for (dst) |*v| v.* = try std.fmt.parseInt(c_int, it.next() orelse return error.PipelineRecordLine, 10);
    }
    var targs: std.ArrayList(std.meta.Child(TArgs)) = .empty;
    var ti = std.mem.splitScalar(u8, f.next() orelse return error.PipelineRecordLine, ';');
    while (ti.next()) |t| {
        if (t.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, t, '=') orelse return error.PipelineRecordLine;
        if (eq + 2 > t.len) return error.PipelineRecordLine;
        const nm = try a.dupeSentinel(u8, t[0..eq], 0);
        const v = t[eq + 2 ..];
        const arg: TArg = switch (t[eq + 1]) {
            'd' => .{ .dtype = @enumFromInt(try std.fmt.parseInt(std.meta.Tag(Dtype), v, 10)) },
            'i' => .{ .int = try std.fmt.parseInt(c_int, v, 10) },
            'f' => .{ .flag = (try std.fmt.parseInt(c_int, v, 10)) != 0 },
            else => return error.PipelineRecordLine,
        };
        try targs.append(a, .{ nm.ptr, arg });
    }
    r.targs = targs.items;
    r.ins = try parseOuts(a, f.next() orelse return error.PipelineRecordLine);
    r.outs = try parseOuts(a, f.next() orelse return error.PipelineRecordLine);
    return r;
}

/// `MLX_SERVE_INKLING2_PIPELINES_AT_LOAD`: the record at `path` (this build, machine and composition) replayed on `s`,
/// each launch on zero inputs of its shapes, all evaluated: its pipelines built before ready. Returns (pipelines
/// built, launches replayed, lines unreadable); keeps `path` as the record first launches before ready append to,
/// unless it is closed. An unreadable line is skipped, never the record.
pub fn pipelinesAtLoad(s: mlx.mlx_stream, path: []const u8) ![3]usize {
    if (path.len + 1 >= pipes.record.len) return error.PipelineRecordPath;
    @memcpy(pipes.record[0..path.len], path);
    pipes.record[path.len] = 0;
    pipes.record_len = path.len;
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    pipes.held = 0;
    pipes.added = 0;
    pipes.watching = true;
    pipes_epoch +%= 1;
    const fh = std.c.fopen(@ptrCast(&pipes.record), "rb") orelse return .{ 0, 0, 0 };
    var text_list: std.ArrayList(u8) = .empty;
    {
        defer _ = std.c.fclose(fh);
        var chunk: [65536]u8 = undefined;
        while (true) {
            const got = std.c.fread(&chunk, 1, chunk.len, fh);
            if (got == 0) break;
            try text_list.appendSlice(a, chunk[0..got]);
        }
    }
    // The replay looks every launch up (a closed record's too), so its keys are seen; it appends none.
    var closed = false;
    pipes.replaying = true;
    defer {
        pipes.replaying = false;
        pipes.watching = !closed;
    }
    const before = pipes.n;
    var done: usize = 0;
    var bad: usize = 0;
    var lines = std.mem.splitScalar(u8, text_list.items, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.eql(u8, line, Pipes.closed_mark)) {
            closed = true;
            continue;
        }
        const r = (parseRecordLine(a, line) catch {
            bad += 1;
            continue;
        }) orelse continue;
        pipes.held += 1;
        // One launch a pipeline, each evaluated and freed before the next: the record repeats keys at other shapes.
        if (std.mem.indexOfScalar(u64, pipes.seen[0..pipes.n], Pipes.keyOfLine(&r)) != null) continue;
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        var ins: std.ArrayList(Array) = .empty;
        for (r.ins) |x| try ins.append(a, try g.zeros(x.shape, x.dtype));
        const made = replayOne(&g, r.kernel, ins.items, r.outs, r.grid, r.tg, r.targs) catch continue;
        try ops.evalMany(made);
        done += 1;
    }
    return .{ pipes.n - before, done, bad };
}

/// A record line's launch, its output count at run time (the record's), each output's array.
fn replayOne(g: *Graph, k: *const Kernel, inputs: []const Array, outs: []const Out, grid: [3]c_int, tg: [3]c_int, targs: TArgs) ![]const Array {
    const res = struct {
        var buf: [8]Array = undefined;
    };
    switch (outs.len) {
        inline 1...8 => |n| {
            var o: [n]Out = undefined;
            for (&o, outs[0..n]) |*d, x| d.* = x;
            const r = try launchQuiet(g, k, inputs, n, o, grid, tg, targs);
            for (res.buf[0..n], r) |*d, x| d.* = x;
            return res.buf[0..n];
        },
        else => return error.PipelineRecordOutputs,
    }
}

fn floating(dt: Dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// The most threads a stream kernel's threadgroup takes. An M1 or M2 compiles a pipeline for what its registers
/// allow, under 768 for some instantiations: a launch one refuses retries at the next narrower group (`narrower`),
/// that launch only. Nothing remembers it for the next launch or the process.
pub const stream_threads: u32 = 768;

/// The threadgroup of a kernel that sums over the stream: SIMD groups of 32 that tile the width, as few groups as
/// `stream_threads` allow (every group redoes the sums).
pub fn streamGroup(hidden: u32) ?c_int {
    return streamGroupBelow(stream_threads, hidden);
}

/// `streamGroup` with at most `cap` threads.
fn streamGroupBelow(cap: u32, hidden: u32) ?c_int {
    var tg: u32 = cap;
    while (tg >= 32) : (tg -= 32) if (hidden % tg == 0) return @intCast(tg);
    return null;
}

/// After a launch the pipeline refused at `cap` threads: the cap of the next narrower stream group, or null when
/// none is left.
fn narrower(cap: u32, hidden: u32) ?u32 {
    const now = streamGroupBelow(cap, hidden) orelse return null;
    if (now <= 32) return null;
    const next: u32 = @intCast(now - 32);
    return if (streamGroupBelow(next, hidden) != null) next else null;
}

/// The norm's one-threadgroup-a-row handle: STREAM_ROW's on a prompt chunk, STEP_NORM_ROW's on a step's rows.
pub const RowLever = union(enum) {
    prompt: LeverOf(@TypeOf(registry.take(.STREAM_ROW))),
    step: LeverOf(@TypeOf(registry.take(.STEP_NORM_ROW))),

    pub fn refused(l: RowLever, comptime why: []const u8) void {
        switch (l) {
            inline else => |x| x.refused(why),
        }
    }
};

/// The norm kernel one threadgroup a row (`STREAM_ROW`: a prompt chunk past `small_rows` on NAX; `STEP_NORM_ROW`: a
/// step of at least its value's rows, 32..128), each thread keeping at most `row_elems` of a row's elements in
/// registers: the handle, or null where main's D / TG threadgroups a row serve (a decode, a verify, a few rows, a GPU
/// without NAX). A threadgroup narrowed past `row_elems` is refused by name. `pre` and `mid` take one threadgroup a
/// row by their own rows (`oneTg`), at the same bound.
pub fn streamRow(d: c_int, tg: c_int) ?RowLever {
    const lv: RowLever = if (registry.take(.STREAM_ROW)) |x| .{ .prompt = x } else if (registry.take(.STEP_NORM_ROW)) |x| blk: {
        const rows: u32 = if (registry.current()) |f| f.rows else 0;
        if (rows < x.u()) {
            x.refused("a step of fewer rows than its value");
            return null;
        }
        break :blk .{ .step = x };
    } else return null;
    if (@divTrunc(d, tg) > row_elems) {
        lv.refused("a threadgroup narrowed past 4 elements a thread");
        return null;
    }
    return lv;
}

/// The most elements of a row a stream kernel's thread keeps at one threadgroup a row.
pub const row_elems = 4;

/// Threads a group every pipeline runs; a wider launch is evaluated at each instantiation's first dispatch, where a
/// pipeline that refuses it says so.
const sure_threads = 256;
var probed: [2048]u64 = @splat(0);
var probed_n: usize = 0;
/// The threadgroup past which a launch is proven; a test lowers it to count every instantiation.
pub var prove_past: c_int = sure_threads;

/// The instantiations proven so far. One a launch's template arguments must not mint per shape: every prompt length
/// would be a new one, and past the table each launch pays an evaluation.
pub fn instantiations() usize {
    return probed_n;
}

/// Whether this instantiation's first dispatch still has to show its pipeline takes the launch.
fn unproven(k: *const Kernel, tg: [3]c_int, targs: TArgs) ?u64 {
    if (tg[0] * tg[1] * tg[2] <= prove_past) return null;
    var h = std.hash.Wyhash.init(@intFromPtr(k));
    h.update(std.mem.asBytes(&tg));
    for (targs) |t| switch (t[1].plain()) {
        .dtype => |d| h.update(std.mem.asBytes(&d)),
        .int => |v| h.update(std.mem.asBytes(&v)),
        .flag => |v| h.update(std.mem.asBytes(&v)),
        else => unreachable,
    };
    const key = h.final() | 1;
    return if (std.mem.indexOfScalar(u64, probed[0..probed_n], key) == null) key else null;
}

/// Whether the kernels serve a one-row visit of `L` on the stream `h`.
pub fn runs(g: *const Graph, L: *const Layer, cfg: *const Config, h: Array) bool {
    if (!mlx.streamIsGpu(g.s) or !enabled()) return false;
    // The top-k kernel's threadgroup is the experts.
    if (streamGroup(cfg.hidden_size) == null or cfg.num_experts > sure_threads or cfg.top_k > cfg.num_experts) return false;
    const kw = if (L.k_conv == .dynamic) L.k_conv.dynamic.static else L.k_conv.static;
    const vw = if (L.v_conv == .dynamic) L.v_conv.dynamic.static else L.v_conv.static;
    for ([_]Array{ h, L.attn_conv, L.mlp_conv, L.post_norm, L.in_norm[0], L.in_norm[1], L.in_norm[2], L.q_scale, L.rel_scale, kw, vw }) |x|
        if (!floating(ops.dtype(x))) return false;
    if (ops.dtype(kw) != ops.dtype(vw) or ops.dtype(L.q_scale) != ops.dtype(L.rel_scale)) return false;
    if (L.gates) |gt| if (!floating(ops.dtype(gt.down))) return false;
    return true;
}

/// A later loop pass's inputs to `pre.metal`: the last pass's bank and normed output, the layer's message queries
/// and its gates' dtype.
pub const Messaged = struct { bank: Array, partial: Array, query: Array, gt: Dtype, skip_both: bool = false };

/// The vec4 stream kernel's threadgroup for STREAM_VEC4's value `v` (1: 288, 2: 192), or null where `4 * TG` does
/// not divide `d`.
fn vec4Tg(v: i32, d: c_int) ?c_int {
    const base: c_int = switch (v) {
        1 => 288,
        2 => 192,
        else => 0,
    };
    return if (base > 0 and d > 0 and @rem(d, 4 * base) == 0) base else null;
}

const StreamVec4 = LeverOf(@TypeOf(registry.take(.STREAM_VEC4)));
/// The vec4 family on a launch: STREAM_VEC4's handle and the threadgroup.
pub const Vec4 = struct { lv: StreamVec4, tg: c_int };

/// A site of the row kernels: the stream's `pre`, the `mid`, the later passes' `norm`.
pub const RowSite = enum { pre, mid, norm };

/// The one selector of a site's row kernel family: the vec4 family (`pre_vec4`, `mid_vec4`: STREAM_VEC4's handle and
/// threadgroup, `vec4Stream`), or null for the scalar family (`pre.metal`, `mid.metal`, `norm.metal`; threadgroup from
/// `selectStreamTg`). It reads the forward's rows (STREAM_VEC4's gate: rows >= STREAM_VEC4_MIN_S), the width and
/// STREAM_VEC4, and nothing else: an int8 copy asked of a launch never moves its family, so a row's bf16 values come
/// from one kernel source with or without its int8 tail (RQ 1), which stages the stored rows and quantizes them
/// (`rq_rows.metal`). The norm has the scalar family only (`norm.metal`: one threadgroup a row on a prompt's rows,
/// `streamRow`; a thread an element elsewhere).
pub fn rowFamily(site: RowSite, d: c_int) ?Vec4 {
    if (site == .norm) return null;
    return vec4Stream(d);
}

/// Whose int8 copy a row kernel's tail writes: the trunk's projections (`pf_int8`, the cached int8 trunk) or the
/// routed experts' (`experts_i8`). A refused tail is recorded on that component.
pub const RqCopy = enum { trunk, experts };

/// An int8 copy asked of a row kernel's launch: `out` receives { XQ int8, XS f32 } where the family's tail ran (left
/// as it is elsewhere: the reader quantizes the rows); a tail the pipeline refuses is recorded on `copy`'s component
/// and the launch runs without it; `skip_x` (X32 for the mid) drops a row output only the tail's reader would have read.
pub const Rq = struct {
    out: *[2]Array,
    copy: RqCopy,
    skip_x: bool = false,

    fn refused(r: Rq, comptime why: []const u8) void {
        switch (r.copy) {
            .trunk => load_plan.refusedBy(.trunk, why),
            .experts => registry.componentRefused(.MOE, why),
        }
    }
};

/// The vec4 stream on this launch (`STREAM_VEC4`, rows >= STREAM_VEC4_MIN_S): its handle and threadgroup; a width
/// `4 * TG` does not divide is refused by name.
fn vec4Stream(d: c_int) ?Vec4 {
    const lv = registry.take(.STREAM_VEC4) orelse return null;
    const tg = vec4Tg(lv.v, d) orelse {
        lv.refused("the hidden width is not a multiple of 4 x its threadgroup");
        return null;
    };
    return .{ .lv = lv, .tg = tg };
}

/// A scalar stream launch's threadgroup: VERIFY_STREAM_TG's (`vst`, 16 rows or fewer: auto = 256 at 9..16 rows, or the
/// value) or the stream group under `cap`.
const StreamSel = struct { tg: c_int, vst: ?LeverOf(@TypeOf(registry.take(.VERIFY_STREAM_TG))) };

fn selectStreamTg(hidden: u32, d: c_int, s: c_int, allow_vst: bool, cap: u32) ?StreamSel {
    if (allow_vst) if (registry.take(.VERIFY_STREAM_TG)) |lv| {
        if (lv.v > 0) {
            if (d > 0 and @rem(d, @as(c_int, @intCast(lv.v))) == 0) return .{ .tg = @intCast(lv.v), .vst = lv };
            lv.refused("its threadgroup does not divide the hidden width");
        } else if (s > 8 and d > 0 and @rem(d, 256) == 0) {
            return .{ .tg = 256, .vst = lv };
        } else if (s > 8) {
            lv.refused("auto's 256 does not divide the hidden width");
        } else {
            lv.refused("auto keeps the stream group below 9 rows");
        }
    };
    const tg = streamGroupBelow(cap, hidden) orelse return null;
    return .{ .tg = tg, .vst = null };
}

/// The `ONE_TG` layout of the scalar stream kernels (`pre`, `mid`) at threadgroup `tg`: one threadgroup a row, each
/// thread keeping at most `row_elems` of a row (WIDE_ONE_TG from 64 rows, VERIFY_ONE_TG below), else main's D / TG
/// threadgroups a row. The template argument carries the lever that chose it.
const OneTg = struct { on: bool, arg: TArg };

fn oneTg(d: c_int, tg: c_int) OneTg {
    const off: OneTg = .{ .on = false, .arg = .{ .int = 0 } };
    const fits = @divExact(d, tg) <= row_elems;
    if (registry.take(.WIDE_ONE_TG)) |lv| {
        if (fits) return .{ .on = true, .arg = TArg.by(lv, .{ .int = 1 }) };
        lv.refused("a threadgroup narrowed past 4 elements a thread");
        return off;
    }
    if (registry.take(.VERIFY_ONE_TG)) |lv| {
        if (fits) return .{ .on = true, .arg = TArg.by(lv, .{ .int = 1 }) };
        lv.refused("a threadgroup narrowed past 4 elements a thread");
    }
    return off;
}

pub fn streams(g: *Graph, cfg: *const Config, consts: ?*const layers.Consts, h: Array, blocks: ?Array, query: Array, nw: [3]Array, inputs: c_int, msg: ?Messaged, rq: ?*[2]Array) ![5]Array {
    return streamsOpts(g, cfg, consts, h, blocks, query, nw, inputs, msg, rq, false, false, null);
}

/// `pre.metal`'s family (`rowFamily(.pre, ..)`) on the stream `h` `[1, S, D]`: its outputs in order. With `rq` (a
/// prompt's first pass, MSG 0), the same launch's int8 tail also writes the inputs X rotated and quantized as w8a8's
/// GEMM reads them, into `rq`: `[inputs, S, D]` int8 and `[inputs, S]` f32 (left as they are where no tail runs: the
/// reader quantizes X; a tail the pipeline refuses is recorded on the trunk). With `rot` (NORM_ROT, a verify's first
/// pass: the caller holds its handle), the scalar family's rotation tail writes X rotated as the HINT8 GEMV reads it
/// into `rot`, `[inputs, S, D]` bf16 (left as it is elsewhere: the reader rotates X, and the caller records why).
pub fn streamsOpts(g: *Graph, cfg: *const Config, consts: ?*const layers.Consts, h: Array, blocks: ?Array, query: Array, nw: [3]Array, inputs: c_int, msg: ?Messaged, rq: ?*[2]Array, skip_x: bool, skip_normed: bool, rot: ?*Array) ![5]Array {
    const d: c_int = @intCast(cfg.hidden_size);
    const s = ops.shape(h)[1];
    const dt = ops.dtype(h);
    const q: c_int = if (query.ctx != null) ops.shape(query)[1] else 0;
    const eps = if (consts != null and consts.?.eps.ctx != null) consts.?.eps else try g.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
    const m: Messaged = msg orelse .{ .bank = h, .partial = h, .query = h, .gt = .float32 };
    const on = msg != null;
    const cache_nb: c_int = registry.fixed(.STREAM_CACHE_NB);
    const want_rq = rq != null and !on and @rem(d, 256) == 0;
    const nb: c_int = if (blocks) |b| ops.shape(b)[2] else 0;
    if (rowFamily(.pre, d)) |v4| {
        const tg_v4 = v4.tg;
        const blk = registry.take(.BLK_BF16);
        const norm_dt: Dtype = if (blk != null) .bfloat16 else .float32;
        const gio = registry.take(.GATE_IO_BF16);
        const bt_blk: Dtype = if (blocks) |b| ops.dtype(b) else dt;
        const bt_bk: Dtype = if (on) ops.dtype(m.bank) else dt;
        const skip_both = on and m.skip_both;
        // The bf16 gate path's split down reads bf16 rows (a prompt chunk's GATE_NO_BOTH needs GATE_IO_BF16 on; a
        // step's STEP_GATE_NO_BOTH writes them bf16 itself).
        const gate_io_dt: Dtype = if (gio != null or skip_both) .bfloat16 else .float32;
        const gt_v4: Dtype = if (skip_both) .float32 else m.gt;
        const m_partial = if (on and ops.dtype(m.partial) != bt_bk) try g.astype(m.partial, bt_bk) else m.partial;
        const ins_v4 = [_]Array{ h, blocks orelse h, if (q > 0) query else h, nw[0], nw[1], nw[2], m.bank, m_partial, m.query, eps };
        const targs_v4: TArgs = &.{
            .{ "T", .{ .dtype = dt } },                                  .{ "GT", .{ .dtype = gt_v4 } },
            .{ "BT_BLK", .{ .dtype = bt_blk } },                         .{ "BT_BK", .{ .dtype = bt_bk } },
            .{ "NT", TArg.by(blk, .{ .dtype = norm_dt }) },              .{ "AT", TArg.by(gio, .{ .dtype = gate_io_dt }) },
            .{ "TG", TArg.by(v4.lv, .{ .int = tg_v4 }) },                .{ "D", .{ .int = d } },
            .{ "Q", .{ .int = q } },                                     .{ "J", .{ .int = inputs } },
            .{ "NB", .{ .int = nb } },                                   .{ "MSG", .{ .int = @intFromBool(on) } },
            .{ "NBK", .{ .int = if (on) ops.shape(m.bank)[2] else 0 } }, .{ "ONE_TG", .{ .int = 1 } },
            .{ "SKIP_BOTH", .{ .int = @intFromBool(skip_both) } },       .{ "CACHE_NB", .{ .int = cache_nb } },
        };
        const x_out: Out = .{ .shape = &.{ inputs, s, d }, .dtype = dt };
        const normed_out: Out = if (skip_normed) unused else .{ .shape = &.{ 1, s, d }, .dtype = norm_dt };
        // The int8 tail of the same kernel (`pre_vec4_rq_kernel`, RQ 1).
        if (want_rq) tail: {
            const dst = rq.?;
            const rq_kern: *const Kernel = if (skip_x and skip_normed)
                &pre_vec4_rq_nox_nonorm_kernel
            else if (skip_x)
                &pre_vec4_rq_nox_kernel
            else if (skip_normed)
                &pre_vec4_rq_nonorm_kernel
            else
                &pre_vec4_rq_kernel;
            const o = launchGrid(g, rq_kern, &(ins_v4 ++ [_]Array{try pf_int8.signs(g, d, dt)}), 7, .{
                if (skip_x) unused else x_out, normed_out, unused, unused, unused,
                .{ .shape = &.{ inputs, s, d }, .dtype = .int8 },
                .{ .shape = &.{ inputs, s }, .dtype = .float32 },
            }, .{ tg_v4, s, 1 }, .{ tg_v4, 1, 1 }, targs_v4) catch |e| if (e == error.ThreadLimit) {
                load_plan.refusedBy(.trunk, "the pipeline refuses the vec4 stream's int8 tail's threadgroup: the stream without it and the unfused quantize serve");
                break :tail;
            } else return e;
            dst.* = .{ o[5], o[6] };
            return o[0..5].*;
        }
        const pv4_kern: *const Kernel = if (skip_normed) &pre_vec4_nonorm_kernel else &pre_vec4_kernel;
        return launchGrid(g, pv4_kern, &ins_v4, 5, .{
            if (on) unused else x_out,
            normed_out,
            if (on) .{ .shape = &.{ 3, s, d }, .dtype = gate_io_dt } else unused,
            if (on) .{ .shape = &.{ 4, s, d }, .dtype = gate_io_dt } else unused,
            if (on) .{ .shape = &.{ 3, s, if (skip_both) @as(c_int, 2) else 2 * d }, .dtype = gt_v4 } else unused,
        }, .{ tg_v4, s, 1 }, .{ tg_v4, 1, 1 }, targs_v4);
    }
    var allow_vst = true;
    var cap: u32 = stream_threads;
    while (true) {
        const sel = selectStreamTg(cfg.hidden_size, d, s, allow_vst, cap) orelse return error.ThreadLimit;
        const tg = sel.tg;
        // Wide forwards launch one TG per row so BLK/BANK/HIN/QY/MQ are read once per row instead of D/TG times.
        const one = oneTg(d, tg);
        const ins = [_]Array{ h, blocks orelse h, if (q > 0) query else h, nw[0], nw[1], nw[2], m.bank, m.partial, m.query, eps };
        const targs: TArgs = &.{
            .{ "T", .{ .dtype = dt } },                                  .{ "GT", .{ .dtype = m.gt } },
            .{ "TG", TArg.by(sel.vst, .{ .int = tg }) },                 .{ "D", .{ .int = d } },
            .{ "Q", .{ .int = q } },                                     .{ "J", .{ .int = inputs } },
            .{ "NB", .{ .int = nb } },                                   .{ "MSG", .{ .int = @intFromBool(on) } },
            .{ "NBK", .{ .int = if (on) ops.shape(m.bank)[2] else 0 } }, .{ "ONE_TG", one.arg },
        };
        const outs = [5]Out{
            if (on) unused else .{ .shape = &.{ inputs, s, d }, .dtype = dt },
            .{ .shape = &.{ 1, s, d }, .dtype = .float32 },
            if (on) .{ .shape = &.{ 3, s, d }, .dtype = .float32 } else unused,
            if (on) .{ .shape = &.{ 4, s, d }, .dtype = .float32 } else unused,
            if (on) .{ .shape = &.{ 3, s, 2 * d }, .dtype = m.gt } else unused,
        };
        // The rotation tail of the same kernel (`pre_rot_kernel` / `pre_rot_nonorm_kernel`): where a threadgroup holds whole blocks of 256.
        if (rot) |xr| if (!on and @rem(d, 256) == 0 and (one.on or @rem(tg, 256) == 0)) tail_rot: {
            const rot_kern: *const Kernel = if (skip_normed) &pre_rot_nonorm_kernel else &pre_rot_kernel;
            const outs_rot = [6]Out{ outs[0], if (skip_normed) unused else outs[1], outs[2], outs[3], outs[4], .{ .shape = &.{ inputs, s, d }, .dtype = .bfloat16 } };
            const o = launchGrid(g, rot_kern, &ins, 6, outs_rot, .{ if (one.on) tg else d, s, 1 }, .{ tg, 1, 1 }, targs) catch |e| if (e == error.ThreadLimit) {
                break :tail_rot;
            } else return e;
            xr.* = o[5];
            return o[0..5].*;
        };
        // The int8 tail of the same kernel (`pre_rq_kernel` / `pre_rq_nonorm_kernel`): only where a row is one threadgroup.
        if (want_rq and one.on) tail: {
            const dst = rq.?;
            const rq_kern: *const Kernel = if (skip_normed) &pre_rq_nonorm_kernel else &pre_rq_kernel;
            const outs_rq = [7]Out{ outs[0], if (skip_normed) unused else outs[1], outs[2], outs[3], outs[4], .{ .shape = &.{ inputs, s, d }, .dtype = .int8 }, .{ .shape = &.{ inputs, s }, .dtype = .float32 } };
            const o = launchGrid(g, rq_kern, &(ins ++ [_]Array{try pf_int8.signs(g, d, dt)}), 7, outs_rq, .{ tg, s, 1 }, .{ tg, 1, 1 }, targs) catch |e| if (e == error.ThreadLimit) {
                load_plan.refusedBy(.trunk, "the pipeline refuses the fused int8 stream's threadgroup: main's stream and the unfused quantize serve");
                break :tail;
            } else return e;
            dst.* = .{ o[5], o[6] };
            return o[0..5].*;
        }
        const pre_kern: *const Kernel = if (skip_normed) &pre_nonorm_kernel else &pre_kernel;
        const outs_pre = [5]Out{ outs[0], if (skip_normed) unused else outs[1], outs[2], outs[3], outs[4] };
        return launchGrid(g, pre_kern, &ins, 5, outs_pre, .{ if (one.on) tg else d, s, 1 }, .{ tg, 1, 1 }, targs) catch |e| if (e == error.ThreadLimit) {
            if (sel.vst) |lv| {
                lv.refused("the pipeline refuses its threadgroup");
                allow_vst = false;
                continue;
            }
            cap = narrower(cap, cfg.hidden_size) orelse return e;
            continue;
        } else return e;
    }
}

/// Gates `from .. from + n` of a looped layer over the streams `a` `[n, S, D]` and their messages `ms` (its first `n`
/// streams), from each gate's state `st` `[n, S, rank]`: `[n, S, D]` f32. A few rows' threads take the forget and
/// message projections themselves (MLX's f32 matmul at two rows is several launches' latency); a prompt's rows take
/// them from two matmuls.
/// `gate_mm_kernel`'s rows a threadgroup.
pub const gate_mm_rows: c_int = 64;

pub fn gateNaxWithDt(g: *Graph, a: Array, ms: Array, st: Array, forget: Array, message: Array, bm: c_int, bn: c_int, nsg: c_int, y_dt: Dtype) !Array {
    return gateNaxLaunch(g, a, ms, st, forget, message, bm, bn, nsg, .{ .dtype = y_dt });
}

/// `gate_mm_nax.metal` with its output dtype `yt` (a template argument a lever may carry).
fn gateNaxLaunch(g: *Graph, a: Array, ms: Array, st: Array, forget: Array, message: Array, bm: c_int, bn: c_int, nsg: c_int, yt: TArg) !Array {
    const fsh = ops.shape(forget);
    const d = fsh[1];
    const rank = fsh[2];
    const n = ops.shape(st)[0];
    const s = ops.shape(st)[1];
    const nt = 32 * nsg;
    const y_dt = yt.plain().dtype;
    const o = try launchGrid(g, &gate_mm_nax_kernel, &.{ a, ms, st, forget, message }, 1, .{.{ .shape = &.{ n, s, d }, .dtype = y_dt }}, .{ @divExact(d, bn) * nt, @divTrunc(s + bm - 1, bm), n }, .{ nt, 1, 1 }, &.{
        .{ "YT", yt }, .{ "AT", .{ .dtype = ops.dtype(a) } }, .{ "D", .{ .int = d } }, .{ "RANK", .{ .int = rank } }, .{ "BM", .{ .int = bm } }, .{ "BN", .{ .int = bn } }, .{ "NSG", .{ .int = nsg } },
    });
    return o[0];
}

pub fn gateNaxWith(g: *Graph, a: Array, ms: Array, st: Array, forget: Array, message: Array, bm: c_int, bn: c_int, nsg: c_int) !Array {
    return gateNaxWithDt(g, a, ms, st, forget, message, bm, bn, nsg, .float32);
}

pub fn gate(g: *Graph, gates: *const layers.Gates, a: Array, ms: Array, st: Array, from: c_int, n: c_int) !Array {
    return gateAt(g, .prompt, gates, a, ms, st, from, n);
}

/// `gate` in a forward: the running forward's record (`registry.Fwd`) decides its paths, not the `Load` argument,
/// which the callers' signature keeps.
pub fn gateAt(g: *Graph, _: Load, gates: *const layers.Gates, a: Array, ms: Array, st: Array, from: c_int, n: c_int) !Array {
    const sh = ops.shape(gates.forget);
    const s = ops.shape(st)[1];
    var forget = try g.sliceAxis(gates.forget, 0, from, from + n);
    var message = try g.sliceAxis(gates.message, 0, from, from + n);
    // GATE_NAX (a prompt chunk past `packed_rows` on NAX): the gates on the NAX tiles of mode 1..5.
    if (registry.take(.GATE_NAX)) |gn| nax: {
        const gn_mode = gn.u();
        const g_bm: c_int = if (gn_mode == 3) 32 else 64;
        const g_bn: c_int = if (gn_mode == 3 or gn_mode == 4 or gn_mode == 5) 128 else 64;
        const g_nsg: c_int = if (gn_mode == 1 or gn_mode == 5) 4 else 8;
        if (@rem(sh[1], g_bn) != 0 or @rem(sh[2], 32) != 0) {
            gn.refused("the gate widths are not multiples of its tile");
            break :nax;
        }
        if (!((ops.dtype(a) == .float32 or ops.dtype(a) == .bfloat16) and ops.dtype(ms) == ops.dtype(a) and ops.dtype(st) == .bfloat16 and ops.dtype(forget) == .bfloat16 and ops.dtype(message) == .bfloat16)) {
            gn.refused("the gates' dtypes are not the NAX tiles' (bf16 weights and state, f32 or bf16 streams)");
            break :nax;
        }
        const bf = registry.take(.GATE_NAX_BF16);
        return gateNaxLaunch(g, a, ms, st, forget, message, g_bm, g_bn, g_nsg, TArg.by(bf, .{ .dtype = if (bf != null) .bfloat16 else .float32 }));
    }
    // STEP_GATE_NO_BOTH (a step of its value's rows on NAX): the gates on the NAX tiles of a step's 16 or 32 rows
    // (BN 64, 4 SIMD groups), the output in bf16 as the bf16 gate path reads it.
    if (registry.take(.STEP_GATE_NO_BOTH)) |sg| step_nax: {
        if (s < @as(c_int, @intCast(sg.u()))) {
            sg.refused("a step of fewer rows than its value");
            break :step_nax;
        }
        if (@rem(sh[1], 64) != 0 or @rem(sh[2], 32) != 0) {
            sg.refused("the gate widths are not multiples of its tile");
            break :step_nax;
        }
        if (!((ops.dtype(a) == .float32 or ops.dtype(a) == .bfloat16) and ops.dtype(ms) == ops.dtype(a) and ops.dtype(st) == .bfloat16 and ops.dtype(forget) == .bfloat16 and ops.dtype(message) == .bfloat16)) {
            sg.refused("the gates' dtypes are not the NAX tiles' (bf16 weights and state, f32 or bf16 streams)");
            break :step_nax;
        }
        return gateNaxLaunch(g, a, ms, st, forget, message, if (s <= 16) 16 else 32, 64, 4, .{ .dtype = .bfloat16 });
    }
    const a32 = if (ops.dtype(a) != .float32) try g.astype(a, .float32) else a;
    const ms32 = if (ops.dtype(ms) != .float32) try g.astype(ms, .float32) else ms;
    // GATE_MM: past `packed_rows`, a prompt's rows on NAX through one tiled kernel, F st and G st on the matrix units
    // in f32 and the mix in its epilogue: no [n, S, D] product written and read back, no TF32 (precision-up against
    // the TF32 matmuls). 64-row tiles (eight SIMD groups), each projection slice staged once. A step's rows, widths
    // the tiles do not divide and every GPU without NAX (M1-M4) take main's gate kernel below (past `packed_rows`, on
    // two matmuls' products).
    if (registry.take(.GATE_MM)) |gm| mm: {
        if (@rem(sh[1], 32) != 0 or @rem(sh[2], 32) != 0) {
            gm.refused("the gate widths are not multiples of 32");
            break :mm;
        }
        const bm: c_int = gate_mm_rows;
        const nt = @divExact(bm, 16) * 2 * 32;
        const o = try launchGrid(g, &gate_mm_kernel, &.{ a32, ms32, st, forget, message }, 1, .{.{ .shape = &.{ n, s, sh[1] }, .dtype = .float32 }}, .{ nt * @divExact(sh[1], 32), @divTrunc(s + bm - 1, bm), n }, .{ nt, 1, 1 }, &.{
            .{ "D", .{ .int = sh[1] } }, .{ "RANK", .{ .int = sh[2] } }, .{ "BM", .{ .int = bm } },
        });
        return o[0];
    }
    const projected = s > packed_rows;
    if (projected) {
        const st32 = try g.astype(st, .float32);
        forget = try g.matmul(st32, try g.transpose(try g.astype(forget, .float32), &.{ 0, 2, 1 }));
        message = try g.matmul(st32, try g.transpose(try g.astype(message, .float32), &.{ 0, 2, 1 }));
    }
    const o = try launch(g, &gate_kernel, &.{ a32, ms32, st, forget, message }, 1, .{.{ .shape = &.{ n, s, sh[1] }, .dtype = .float32 }}, n * s * sh[1], 64, &.{
        .{ "D", .{ .int = sh[1] } }, .{ "RANK", .{ .int = sh[2] } }, .{ "PROJ", .{ .int = @intFromBool(projected) } },
    });
    return o[0];
}

/// The threads a stream kernel adds to a row for the router: a SIMD group per expert, in whole threadgroups.
fn routerThreads(cfg: *const Config, tg: c_int) c_int {
    return @divTrunc(@as(c_int, @intCast(cfg.num_experts)) * 32 + tg - 1, tg) * tg;
}

/// The `n` streams `y` `[n, S, D]` f32 under their weighted RMS norms, `[n, S, D]` in `dt`; with a `router`, its
/// scores `[S, E]` f32 over the first.
pub fn norm(g: *Graph, cfg: *const Config, y: Array, nw: [3]Array, n: c_int, dt: Dtype, router: ?Array) ![2]Array {
    return normWithConsts(g, cfg, null, y, nw, n, dt, router, null);
}

/// `norm` in a forward: the running forward's record decides its paths, not the `Load` argument.
pub fn normAt(g: *Graph, _: Load, cfg: *const Config, y: Array, nw: [3]Array, n: c_int, dt: Dtype, router: ?Array) ![2]Array {
    return normWithConsts(g, cfg, null, y, nw, n, dt, router, null);
}

pub const RouterBf16 = ?LeverOf(@TypeOf(registry.take(.ROUTER_BF16)));

/// `norm` with the layer's constants; `rt_bf16`: ROUTER_BF16's handle when `router` is the bf16 router copy.
fn normWithConsts(g: *Graph, cfg: *const Config, consts: ?*const layers.Consts, y: Array, nw: [3]Array, n: c_int, dt: Dtype, router: ?Array, rt_bf16: RouterBf16) ![2]Array {
    const eps = if (consts != null and consts.?.eps.ctx != null) consts.?.eps else try g.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
    return normRows(g, cfg, eps, y, nw, n, dt, router, rt_bf16, null, null);
}

/// The norm rows' one launcher (`norm`, and the int8 copies' producers `pf_int8.normRows` and `experts_i8.normRows`):
/// `norm.metal` (`rowFamily(.norm, ..)` is the scalar family), and `rq` adds the int8 tail of the same kernel
/// (`[n, S, D]` int8, `[n, S]` f32) where a row is one threadgroup (`streamRow`) with no router. With `rot` (NORM_ROT,
/// a verify's rows, no router: the caller holds its handle), the element kernel's rotation tail writes X rotated as the
/// HINT8 GEMV reads it into `rot`, `[n, S, D]` bf16, where a threadgroup holds whole blocks of 256. The running
/// forward's record decides the paths; `rt_bf16`: ROUTER_BF16's handle when `router` is the bf16 router copy.
pub fn normRows(g: *Graph, cfg: *const Config, eps: Array, y: Array, nw: [3]Array, n: c_int, dt: Dtype, router: ?Array, rt_bf16: RouterBf16, rq: ?Rq, rot: ?*Array) ![2]Array {
    const d: c_int = @intCast(cfg.hidden_size);
    const s = ops.shape(y)[1];
    const want_rq = rq != null and router == null and @rem(d, 256) == 0;
    var allow_vst = true;
    var cap: u32 = stream_threads;
    while (true) {
        const sel = selectStreamTg(cfg.hidden_size, d, s, allow_vst, cap) orelse return error.ThreadLimit;
        const tg = sel.tg;
        const row = streamRow(d, tg);
        const experts_n: c_int = if (router != null) @intCast(cfg.num_experts) else 0;
        const rt: c_int = if (router != null) routerThreads(cfg, tg) else 0;
        const ins = [_]Array{ y, nw[0], nw[1], nw[2], router orelse y, eps };
        const targs: TArgs = &.{
            .{ "T", .{ .dtype = dt } }, .{ "TG", TArg.by(sel.vst, .{ .int = tg }) }, .{ "D", .{ .int = d } }, .{ "J", .{ .int = n } }, .{ "E", TArg.by(rt_bf16, .{ .int = experts_n }) },
        };
        // The int8 tail of the same kernel (`norm_row_rq_kernel` / `norm_row_rq_nox_kernel`): only at one threadgroup a row.
        if (want_rq and row != null) tail: {
            const r = rq.?;
            const rq_kern: *const Kernel = if (r.skip_x) &norm_row_rq_nox_kernel else &norm_row_rq_kernel;
            const o = launchGrid(g, rq_kern, &(ins ++ [_]Array{try pf_int8.signs(g, d, dt)}), 4, .{
                if (r.skip_x) unused else .{ .shape = &.{ n, s, d }, .dtype = dt },
                unused,
                .{ .shape = &.{ n, s, d }, .dtype = .int8 },
                .{ .shape = &.{ n, s }, .dtype = .float32 },
            }, .{ tg, s, 1 }, .{ tg, 1, 1 }, &.{
                targs[0], targs[1], targs[2], targs[3], targs[4], .{ "ROW", .{ .int = 1 } },
            }) catch |e| if (e == error.ThreadLimit) {
                r.refused("the pipeline refuses the norm's int8 tail's threadgroup: the norm without it and the unfused quantize serve");
                break :tail;
            } else return e;
            r.out.* = .{ o[2], o[3] };
            return .{ o[0], .{} };
        }
        // The rotation tail of the element kernel (`norm_rot_kernel`): where a threadgroup holds whole blocks of 256.
        if (rot) |xr| if (row == null and router == null and @rem(d, 256) == 0 and @rem(tg, 256) == 0) tail_rot: {
            const o = launchGrid(g, &norm_rot_kernel, &ins, 3, .{
                .{ .shape = &.{ n, s, d }, .dtype = dt },
                unused,
                .{ .shape = &.{ n, s, d }, .dtype = .bfloat16 },
            }, .{ d, s, 1 }, .{ tg, 1, 1 }, targs) catch |e| if (e == error.ThreadLimit) {
                break :tail_rot;
            } else return e;
            xr.* = o[2];
            return .{ o[0], .{} };
        };
        // A prompt's rows a threadgroup a row on their own kernel; every other load main's, a thread an element.
        const o = (if (row != null) normRowLaunch(g, &ins, n, s, d, dt, experts_n, tg, rt, targs) else launchGrid(g, &norm_kernel, &ins, 2, .{
            .{ .shape = &.{ n, s, d }, .dtype = dt },
            if (router != null) .{ .shape = &.{ s, experts_n }, .dtype = .float32 } else unused,
        }, .{ d + rt, s, 1 }, .{ tg, 1, 1 }, targs)) catch |e| if (e == error.ThreadLimit) {
            if (row) |lv| lv.refused("the pipeline refuses its threadgroup");
            if (sel.vst) |lv| {
                lv.refused("the pipeline refuses its threadgroup");
                allow_vst = false;
                continue;
            }
            cap = narrower(cap, cfg.hidden_size) orelse return e;
            continue;
        } else return e;
        return o;
    }
}

/// `norm` over a prompt's rows (`norm_row_kernel`, `norm.metal`'s row mode): `tg` threads a row, then `rt` router
/// threads; `targs` the scalar norm's, `ROW` added.
fn normRowLaunch(g: *Graph, ins: []const Array, n: c_int, s: c_int, d: c_int, dt: Dtype, experts_n: c_int, tg: c_int, rt: c_int, targs: TArgs) ![2]Array {
    return launchGrid(g, &norm_row_kernel, ins, 2, .{
        .{ .shape = &.{ n, s, d }, .dtype = dt },
        if (experts_n > 0) .{ .shape = &.{ s, experts_n }, .dtype = .float32 } else unused,
    }, .{ tg + rt, s, 1 }, .{ tg, 1, 1 }, &.{
        targs[0], targs[1], targs[2], targs[3], targs[4], .{ "ROW", .{ .int = 1 } },
    });
}

/// A visit's projections with what its second half reads: the stream's unweighted norm `[1, S, D]`, and on a later
/// loop pass the visit's messages `[4, S, D]` f32.
pub const Fore = struct { proj: [6]Array, dyn: ?[2]Array, normed: Array, messages: ?Array };

pub fn gateDownNaxSplitWith(g: *Graph, a: Array, b: Array, down_w: Array, inv: Array, from: c_int, bm: c_int, nsg: c_int) !Array {
    const sh = ops.shape(a);
    const j = sh[0];
    const s = sh[1];
    const d = sh[2];
    const rank = ops.shape(down_w)[1];
    const bn: c_int = 64;
    const nt = 32 * nsg;
    const o = try launchGrid(g, &gate_down_nax_split_kernel, &.{ a, b, down_w, inv }, 1, .{.{ .shape = &.{ j, s, rank }, .dtype = .bfloat16 }}, .{ @divExact(rank, bn) * nt, @divTrunc(s + bm - 1, bm), j }, .{ nt, 1, 1 }, &.{
        .{ "D", .{ .int = d } }, .{ "RANK", .{ .int = rank } }, .{ "FROM", .{ .int = from } }, .{ "BM", .{ .int = bm } }, .{ "BN", .{ .int = bn } }, .{ "NSG", .{ .int = nsg } },
    });
    return o[0];
}

/// Gates `from .. from + n`'s down projections of their inputs `x` `[n, S, 2 hidden]`, `[n, S, rank]`. From 16 rows a
/// matmul a gate over the gate's own rows: MLX's batched matmul leaves its few-row kernel there for a slow general one.
pub fn gateDowns(g: *Graph, x: Array, gates: *const layers.Gates, from: c_int, n: c_int) !Array {
    const sh = ops.shape(x);
    const rank = ops.shape(gates.down)[1];
    if (sh[1] < 16) return g.matmul(x, try layers.downs(g, gates, from, n));
    var parts: [3]Array = undefined;
    for (parts[0..@intCast(n)], 0..) |*part, j| {
        const at: c_int = @intCast(j);
        const w = try g.reshape(try g.sliceAxis(gates.down, 0, from + at, from + at + 1), &.{ rank, sh[2] });
        const y = try g.matmul(try g.reshape(try g.sliceAxis(x, 0, at, at + 1), &.{ sh[1], sh[2] }), try g.transpose(w, &.{ 1, 0 }));
        part.* = try g.reshape(y, &.{ 1, sh[1], rank });
    }
    return if (n == 1) parts[0] else g.concat(parts[0..@intCast(n)], 0);
}

/// `layers.project`. `bank` is the last pass's bank and normed output on a later loop pass.
pub fn pre(g: *Graph, L: *const Layer, w: *const Body, h: Array, blocks: ?Array, bank: ?[2]Array) !Fore {
    return preAt(g, .prompt, L, w, h, blocks, bank);
}

/// `pre` for a forward of `load`.
pub fn preAt(g: *Graph, load: Load, L: *const Layer, w: *const Body, h: Array, blocks: ?Array, bank: ?[2]Array) !Fore {
    const prof_opt = active_prof;
    const cfg = &w.cfg;
    const dt = ops.dtype(h);
    const s = ops.shape(h)[1];
    const d: c_int = @intCast(cfg.hidden_size);
    var x: Array = undefined;
    var normed: Array = undefined;
    var messages: ?Array = null;
    // PF_INT8 / HINT8-OTF_RF: the inputs' producer also writes them rotated and quantized for the int8 projections.
    var rq: [2]Array = .{ .{}, .{} };
    var pre_rot_qkv: ?[3]Array = null;
    // The visit's normed stream is read past this layer only at a block's boundary (SKIP_DEAD_WRITES).
    const skip_normed = !L.boundary and registry.take(.SKIP_DEAD_WRITES) != null;
    if (bank) |bk| {
        const gates = &(L.gates orelse return error.Inkling2NoMessageGate);
        if (prof_opt) |prof| {
            if (prof.gate_rank == 0) prof.gate_rank = ops.shape(gates.down)[1];
        }
        const want_rq = pf_int8.takesQkv(g, load, L, s, 3, dt) or hint8_trunk.takesQkv(g, load, cfg, L, s, 3, dt);
        const no_both = noBoth(g, cfg, gates.down, true);
        const use_no_both = no_both != null;
        const t_st0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const o = try streamsOpts(g, cfg, &w.consts, h, blocks, L.attn_query, L.in_norm, 3, .{ .bank = bk[0], .partial = bk[1], .query = L.message_query, .gt = ops.dtype(gates.down), .skip_both = use_no_both }, null, false, skip_normed, null);
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{ o[1], o[2], o[3], o[4] });
            prof.pre_streams_ns += ForwardProfile.nowNs() - t_st0;
        }
        const t_gd0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const st = if (no_both) |nb|
            try gateDownNaxSplitWith(g, o[2], o[3], gates.down, o[4], 0, nb.downTile(s)[0], nb.downTile(s)[1])
        else
            try gateDowns(g, o[4], gates, 0, 3);
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{st});
            prof.pre_gdown_ns += ForwardProfile.nowNs() - t_gd0;
        }
        if (!want_rq) {
            const t_gm0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            const mixed = try gateAt(g, load, gates, o[2], o[3], st, 0, 3);
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{mixed});
                prof.pre_gmm_ns += ForwardProfile.nowNs() - t_gm0;
            }
            const t_nm0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            // NORM_ROT: the norm's rotation tail also writes X rotated for the HINT8 GEMV (empty where it does not run).
            var x_rot: Array = .{};
            const nr = normRot(g, cfg, L, s, 3, dt);
            const eps = if (w.consts.eps.ctx != null) w.consts.eps else try g.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
            x = (try normRows(g, cfg, eps, mixed, L.in_norm, 3, dt, null, null, null, if (nr != null) &x_rot else null))[0];
            if (nr) |lv| if (x_rot.ctx == null) lv.refused("the norm ran no rotation tail (a threadgroup without whole blocks of 256, or the pipeline refused it): the GEMV rotates the rows");
            if (x_rot.ctx != null) pre_rot_qkv = .{
                try g.reshape(try g.sliceAxis(x_rot, 0, 0, 1), &.{ s, d }),
                try g.reshape(try g.sliceAxis(x_rot, 0, 1, 2), &.{ s, d }),
                try g.reshape(try g.sliceAxis(x_rot, 0, 2, 3), &.{ s, d }),
            };
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{x});
                prof.pre_norm_ns += ForwardProfile.nowNs() - t_nm0;
            }
        } else {
            const t_gm0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            // The int8 trunk reads only the norm's int8 rows (want_rq on its own path: a prompt chunk past 64 rows).
            const skip_x_msg = !pf_int8.takesQkv(g, load, L, s, 3, dt) and hint8_trunk.canUsePreRqOnly(cfg, L) and registry.take(.SKIP_DEAD_WRITES) != null;
            const mixed = try gateAt(g, load, gates, o[2], o[3], st, 0, 3);
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{mixed});
                prof.pre_gmm_ns += ForwardProfile.nowNs() - t_gm0;
            }
            const t_nm0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            const xr = try pf_int8.normRowsOpts(g, load, cfg, &w.consts, mixed, L.in_norm, dt, skip_x_msg);
            x = xr[0];
            rq = .{ xr[1], xr[2] };
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{ x, rq[0], rq[1] });
                prof.pre_norm_ns += ForwardProfile.nowNs() - t_nm0;
            }
        }
        normed = o[1];
        messages = o[3];
    } else {
        const inputs: c_int = if (L.global) 3 else 1;
        const want_rq = pf_int8.takesQkv(g, load, L, s, inputs, dt) or hint8_trunk.takesQkv(g, load, cfg, L, s, inputs, dt);
        const t_st0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        // The int8 trunk reads only the stream's int8 rows (want_rq on its own path: a prompt chunk past 64 rows).
        const skip_x_pre = want_rq and !pf_int8.takesQkv(g, load, L, s, inputs, dt) and hint8_trunk.canUsePreRqOnly(cfg, L) and registry.take(.SKIP_DEAD_WRITES) != null;
        // NORM_ROT: the stream kernel's rotation tail also writes X rotated for the HINT8 GEMV (empty where it does not
        // run).
        var x_rot: Array = .{};
        const nr = if (!want_rq) normRot(g, cfg, L, s, inputs, dt) else null;
        const o = try streamsOpts(g, cfg, &w.consts, h, blocks, L.attn_query, L.in_norm, inputs, null, if (want_rq) &rq else null, skip_x_pre, skip_normed, if (nr != null) &x_rot else null);
        x = o[0];
        normed = o[1];
        if (nr) |lv| if (x_rot.ctx == null) lv.refused("the stream ran no rotation tail (the vec4 family, a threadgroup without whole blocks of 256, or the pipeline refused it): the GEMV rotates the rows");
        if (x_rot.ctx != null) {
            if (inputs == 1) {
                const r1 = try g.reshape(x_rot, &.{ s, d });
                pre_rot_qkv = .{ r1, r1, r1 };
            } else {
                pre_rot_qkv = .{
                    try g.reshape(try g.sliceAxis(x_rot, 0, 0, 1), &.{ s, d }),
                    try g.reshape(try g.sliceAxis(x_rot, 0, 1, 2), &.{ s, d }),
                    try g.reshape(try g.sliceAxis(x_rot, 0, 2, 3), &.{ s, d }),
                };
            }
        }
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{ x, normed, rq[0], rq[1] });
            prof.pre_streams_ns += ForwardProfile.nowNs() - t_st0;
        }
    }
    var qkv: [3]Array = if (ops.shape(x).len == 1) @splat(h) else @splat(x);
    if (ops.shape(x).len >= 2 and ops.shape(x)[0] == 3) for (&qkv, 0..) |*r, i| {
        r.* = try g.sliceAxis(x, 0, @intCast(i), @intCast(i + 1));
    };
    const pre_rq: ?[2]Array = if (rq[0].ctx != null) rq else null;
    const t_qkv0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const ps = (try pf_int8.projections(g, load, L, qkv, pre_rq)) orelse (try hint8_trunk.projectionsWithPreRot(g, load, cfg, L, qkv, pre_rq, pre_rot_qkv)) orelse try layers.projections(g, L, qkv);
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{ ps.proj[0], ps.proj[4], ps.proj[5] });
        prof.pre_qkv_ns += ForwardProfile.nowNs() - t_qkv0;
    }
    return .{ .proj = ps.proj, .dyn = ps.dyn, .normed = normed, .messages = messages };
}

const NormRot = LeverOf(@TypeOf(registry.take(.NORM_ROT)));

/// NORM_ROT on this launch (the int8 trunk's GEMV rows): its handle when the layer's q, k and v read pre-rotated rows;
/// a layer whose projections do not is refused by name.
fn normRot(g: *const Graph, cfg: *const Config, L: *const Layer, s: c_int, inputs: c_int, dt: Dtype) ?NormRot {
    const nr = registry.take(.NORM_ROT) orelse return null;
    if (hint8_trunk.qkvUsesPreRotated(g, cfg, L, s, inputs, dt)) return nr;
    nr.refused("the layer's q, k and v do not read pre-rotated rows");
    return null;
}

/// The bf16 gate path's lever: GATE_NO_BOTH on a prompt chunk, STEP_GATE_NO_BOTH on a step's rows.
const NoBothLever = union(enum) {
    prompt: LeverOf(@TypeOf(registry.take(.GATE_NO_BOTH))),
    step: LeverOf(@TypeOf(registry.take(.STEP_GATE_NO_BOTH))),

    fn refused(l: NoBothLever, comptime why: []const u8) void {
        switch (l) {
            inline else => |x| x.refused(why),
        }
    }
};

/// The bf16 gate path on this launch (null: off): the gate path writes neither gate copy. It needs the vec4 stream
/// (the scalar stream writes both), the NAX split down's widths and dtypes, and `shapes_ok` (the caller's own launch
/// shapes); what it lacks is refused by name. A step takes it by STEP_GATE_NO_BOTH from its value's rows; its gate
/// tiles are a step's (`gateTiles`).
const NoBoth = struct {
    step: bool,

    /// The NAX split down's rows a threadgroup and SIMD groups: a step's 16 or 32 rows over 4 groups, else 64 over 8.
    fn downTile(nb: NoBoth, s: c_int) [2]c_int {
        return if (nb.step) .{ if (s <= 16) 16 else 32, 4 } else .{ 64, 8 };
    }
};

fn noBoth(g: *const Graph, cfg: *const Config, down: Array, shapes_ok: bool) ?NoBoth {
    const nb: NoBothLever = if (registry.take(.GATE_NO_BOTH)) |x| .{ .prompt = x } else if (registry.take(.STEP_GATE_NO_BOTH)) |x| blk: {
        const rows: u32 = if (registry.current()) |f| f.rows else 0;
        if (rows < x.u()) {
            x.refused("a step of fewer rows than its value");
            return null;
        }
        break :blk .{ .step = x };
    } else return null;
    if (!mlx.streamIsGpu(g.s)) {
        nb.refused("a CPU stream");
        return null;
    }
    if (vec4Stream(@intCast(cfg.hidden_size)) == null) {
        nb.refused("the vec4 stream does not serve these rows");
        return null;
    }
    if (!(ops.dtype(down) == .bfloat16 and @rem(ops.shape(down)[1], 64) == 0 and @rem(cfg.hidden_size, 32) == 0 and shapes_ok)) {
        nb.refused("the split down's dtypes or widths (bf16 down, rank and hidden multiples of 64 and 32)");
        return null;
    }
    return .{ .step = nb == .step };
}

/// The final stream: `layers.finalInput` under the final norm; null where the kernel does not run.
pub fn finalStream(g: *Graph, w: *const Body, h: Array, blocks: ?Array, norm_weight: Array) !?Array {
    if (!mlx.streamIsGpu(g.s) or !enabled() or streamGroup(w.cfg.hidden_size) == null) return null;
    if (!floating(ops.dtype(h)) or !floating(ops.dtype(norm_weight))) return null;
    // The final stream's normed output has no reader (SKIP_DEAD_WRITES).
    return (try streamsOpts(g, &w.cfg, &w.consts, h, blocks, w.final_query, @splat(norm_weight), 1, null, null, false, registry.take(.SKIP_DEAD_WRITES) != null, null))[0];
}

/// What the attention read takes: q (clipped; `[1, H, 1, hd]` log-scaled at one row, `[1, S, H, hd]` for more), the
/// k and v rows the cache appends `[1, Hkv, S, hd]`, the output gate's sigmoid `[S * H * hd]` f32, and at one row its
/// additive bias `[1, H, 1, keys]`, for more the clipped relative states `[1, S, H, d_rel]`.
pub const Prep = struct { q: Array, k: Array, v: Array, gate: Array, bias: Array, rel: Array, q_scale: Array = .{}, rel_tau_applied: bool = false, gate_is_gp: bool = false };

/// The keys a one-row read of `L` sees once its row makes the sequence `total` long.
pub fn keysSeen(L: *const Layer, cfg: *const Config, total: c_int) c_int {
    return band.view(if (L.global) 0 else cfg.sliding_window, @intCast(cfg.head_dim), total, 1).kv_len;
}

/// `layers.prepare` as one launch. One row takes its log-scaling factor `tau` and the count of `keys` it will read,
/// for its bias row; more rows leave both to the read. Null where the projections are not one float dtype.
/// Whether `x`'s last axis is unit-strided (a joined projection's part is).
pub fn unitLast(x: Array) bool {
    const n = mlx.mlx_array_ndim(x);
    return n > 0 and mlx.mlx_array_strides(x)[n - 1] == 1;
}

pub fn isRowContiguous(x: Array) bool {
    const n = mlx.mlx_array_ndim(x);
    if (n == 0) return false;
    const sh = mlx.mlx_array_shape(x);
    const st = mlx.mlx_array_strides(x);
    var expect: usize = 1;
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        const dim: usize = @intCast(@max(sh[i], 0));
        if (dim > 1 and st[i] != expect) return false;
        expect *= dim;
    }
    return true;
}

pub fn prep(g: *Graph, L: *const Layer, cfg: *const Config, proj: *const [6]Array, taps: ?[2]Array, st: Array, tau: f32, keys: c_int) !?Prep {
    return prepWith(g, L, cfg, proj, taps, st, tau, keys, null);
}

pub fn prepWith(g: *Graph, L: *const Layer, cfg: *const Config, proj: *const [6]Array, taps: ?[2]Array, st: Array, tau: f32, keys: c_int, parent: ?Array) !?Prep {
    return prepWithConsts(g, L, cfg, null, proj, taps, st, tau, keys, parent);
}

/// `prepWith` in a forward: the running forward's record decides its paths, not the `Load` argument.
pub fn prepAt(g: *Graph, _: Load, L: *const Layer, cfg: *const Config, proj: *const [6]Array, taps: ?[2]Array, st: Array, tau: f32, keys: c_int, parent: ?Array) !?Prep {
    return prepWithConsts(g, L, cfg, null, proj, taps, st, tau, keys, parent);
}

fn prepWithConsts(g: *Graph, L: *const Layer, cfg: *const Config, consts: ?*const layers.Consts, proj: *const [6]Array, taps: ?[2]Array, st: Array, tau: f32, keys: c_int, parent: ?Array) !?Prep {
    return prepWithConstsOpts(g, L, cfg, consts, proj, taps, st, tau, keys, parent, 0, false, false);
}

/// `q8_all`: PREP_Q8's every value serves this layer (a sliding layer, or a global one within `log_n_floor`); value 2
/// also serves a global layer past it.
fn prepWithConstsOpts(g: *Graph, L: *const Layer, cfg: *const Config, consts: ?*const layers.Consts, proj: *const [6]Array, taps: ?[2]Array, st: Array, tau: f32, keys: c_int, parent: ?Array, offset: c_int, q8_all: bool, inline_gp: bool) !?Prep {
    const dt = ops.dtype(proj[0]);
    for (proj) |x| if (ops.dtype(x) != dt) return null;
    // A head is one threadgroup.
    if (!floating(dt) or cfg.head_dim > sure_threads) return null;
    const dynamic = L.k_conv == .dynamic;
    const kw = if (dynamic) L.k_conv.dynamic.static else L.k_conv.static;
    const vw = if (dynamic) L.v_conv.dynamic.static else L.v_conv.static;
    const dyn: [2]Array = taps orelse .{ proj[4], proj[5] };
    if (ops.dtype(dyn[0]) != dt or ops.dtype(dyn[1]) != dt) return null;

    const s = ops.shape(proj[0])[1];
    const wide = s > 1;
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_rel: c_int = @intCast(cfg.d_rel);
    const kt: c_int = @intCast(cfg.sconv_kernel);
    const conv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(if (dynamic) 2 * kt + 1 else kt + 1)));
    const par = parent orelse (if (consts != null and consts.?.zero_i32.ctx != null) consts.?.zero_i32 else try g.zeros(&.{1}, .int32));
    // A prompt chunk past `split_rows` on NAX (PREP_STRIDED) or a verify/batched step (PREP_VERIFY_STRIDED): the
    // projections' parts read directly by their row strides (unit last stride), avoiding contiguous copy kernels.
    const strided = stridedPrep(proj);
    const kern: *const Kernel = if (strided) &prep_strided_kernel else &prep_kernel;
    const pick = prepPick(kern, hd);
    // PREP_Q8 (RELNAX_Q8's pre-quantized modes, a prompt chunk of 256 rows or more) rides the vec4 prep.
    const q8_out = if (if (pick.vec4) registry.take(.PREP_Q8) else null) |q8| blk: {
        if (!q8_all and q8.v < 2) {
            q8.refused("PREP_Q8=1 leaves a global layer past log_n_floor to the bf16 Q");
            break :blk false;
        }
        if (dt != .bfloat16) {
            q8.refused("projections in a dtype other than bf16");
            break :blk false;
        }
        break :blk true;
    } else false;
    const q8_global_tau = q8_out and L.global and offset + s > @as(c_int, @intCast(cfg.log_n_floor)) and cfg.log_alpha != 0.0;
    const skip_gate = inline_gp and pick.vec4 and s > packed_rows;
    const cached_pr = if (!q8_global_tau and wide and tau == 1.0 and keys == 0 and consts != null)
        (if (dynamic) consts.?.prep_pr_dyn else consts.?.prep_pr_static)
    else
        Array{};
    const pr = if (cached_pr.ctx != null)
        cached_pr
    else if (q8_global_tau)
        try g.fromSlice(f32, &.{ cfg.qk_clip, cfg.rel_clip, cfg.rms_norm_eps, tau, conv_scale, @floatFromInt(keys), @floatFromInt(offset), @floatFromInt(cfg.log_n_floor), cfg.log_alpha }, &.{9})
    else
        try g.fromSlice(f32, &.{ cfg.qk_clip, cfg.rel_clip, cfg.rms_norm_eps, tau, conv_scale, @floatFromInt(keys) }, &.{6});
    var ins = [_]Array{ proj[0], proj[1], proj[2], proj[4], proj[5], dyn[0], dyn[1], st, kw, vw, L.q_scale, L.rel_scale, L.rel_proj_rev, pr, par };
    // A static conv's KDY, VDY slots hold k and v, which it never reads.
    if (strided) for (ins[if (dynamic) 5 else 7..13]) |*x| {
        x.* = try g.contiguous(x.*);
    };
    if (strided) ins[14] = try g.contiguous(ins[14]);
    const o = try prepLaunchPicked(g, kern, &ins, .{ .heads = heads, .kv_heads = kv_heads, .hd = hd, .d_rel = d_rel, .kt = kt, .keys = keys, .dynamic = dynamic, .tree = parent != null }, pick, q8_out, skip_gate);
    const gate_out = if (skip_gate) proj[1] else o[1];
    if (q8_out) {
        return .{ .q = o[0], .gate = gate_out, .k = o[2], .v = o[3], .bias = .{}, .rel = o[5], .q_scale = o[4], .rel_tau_applied = q8_global_tau, .gate_is_gp = skip_gate };
    }
    // The launch writes a bias row only for one row with keys to read (`prepLaunchPicked`: not its wide tail, not the
    // vec4 prep); otherwise output 4 is the `unused` placeholder. A Prep without a bias holds `.{}`, the one meaning of
    // "no bias" its readers test (`attend` builds a one-row read's bias itself then).
    const has_bias = !pick.vec4 and !wide and keys != 0;
    return .{ .q = o[0], .gate = gate_out, .k = o[2], .v = o[3], .bias = if (has_bias) o[4] else .{}, .rel = o[5], .gate_is_gp = skip_gate };
}

/// Whether the prep reads its projections by their strides: PREP_STRIDED (a prompt chunk past `split_rows` on NAX),
/// PREP_VERIFY_STRIDED (a verify of 2..`open_rows` rows on NAX) or PREP_VERIFY_WIDE (a step of 17..`step_packed_rows`
/// rows with PREP_VERIFY_STRIDED set), over projections whose last axis is unit-strided; another layout is refused by
/// name.
fn stridedPrep(proj: *const [6]Array) bool {
    const unit = for (proj) |x| {
        if (!unitLast(x)) break false;
    } else true;
    if (registry.take(.PREP_STRIDED)) |lv| {
        if (unit) return true;
        lv.refused("a projection whose last axis is not unit-strided");
    } else if (registry.take(.PREP_VERIFY_STRIDED)) |lv| {
        if (unit) return true;
        lv.refused("a projection whose last axis is not unit-strided");
    } else if (registry.take(.PREP_VERIFY_WIDE)) |lv| {
        if (unit) return true;
        lv.refused("a projection whose last axis is not unit-strided");
    }
    return false;
}

/// What the prep launch on kernel `k` serves: its norms by simd_sum (`simd`: always on the step kernel, PREP_SIMD on
/// the strided one), the vec4 prep (PREP_VEC4 past 64 rows, or PREP_VERIFY_VEC4 at verify widths; simd norms at head
/// dim 128) and its gate's dtype (GATE_FP16 past 64 rows). The template arguments carry the levers that chose them.
const PrepPick = struct { simd: bool, simd_arg: TArg, vec4: bool, gate_dt: Dtype, gate_arg: TArg };

fn prepPick(k: *const Kernel, hd: c_int) PrepPick {
    const strided = k == &prep_strided_kernel;
    var p: PrepPick = .{ .simd = false, .simd_arg = .{ .int = 0 }, .vec4 = false, .gate_dt = .float32, .gate_arg = .{ .dtype = .float32 } };
    if (!strided) {
        p.simd = @rem(hd, 32) == 0;
        p.simd_arg = .{ .int = @intFromBool(p.simd) };
        return p;
    }
    if (registry.take(.PREP_SIMD)) |ps| {
        if (@rem(hd, 32) == 0) {
            p.simd = true;
            p.simd_arg = TArg.by(ps, .{ .int = 1 });
        } else ps.refused("a head dim that is not a multiple of 32");
    }
    const pvv = registry.take(.PREP_VERIFY_VEC4);
    if (registry.take(.PREP_VEC4)) |pv| {
        if (p.simd and hd == 128) {
            p.vec4 = true;
        } else pv.refused("simd norms at head dim 128 (PREP_SIMD off or another head dim)");
    } else if (pvv) |v| v.refused("PREP_VEC4 is off");
    if (!p.vec4) return p;
    p.gate_arg = prepGateDt(true);
    p.gate_dt = p.gate_arg.plain().dtype;
    return p;
}

/// The dtype main's prep stores the attention output gate in, as the template argument that names it: f16 from the
/// vec4 prep (`use_vec4`) where GATE_FP16's gate opens (a prompt chunk past 64 rows), carried by its handle; else f32.
/// The int8 path's inline sigmoid (`pf_int8.gatedActGp`, which runs where the vec4 prep skipped the gate) rounds to the
/// same dtype, so its codes are the quantize of main's gated rows.
pub fn prepGateDt(use_vec4: bool) TArg {
    if (!use_vec4) return .{ .dtype = .float32 };
    if (registry.take(.GATE_FP16)) |gf| return TArg.by(gf, .{ .dtype = .float16 });
    return .{ .dtype = .float32 };
}

/// What `prepLaunch` takes besides its inputs: the attention's widths, the conv's taps, a one-row read's `keys`, the
/// conv's kind and whether the rows are a verify tree's.
pub const PrepDims = struct { heads: c_int, kv_heads: c_int, hd: c_int, d_rel: c_int, kt: c_int, keys: c_int, dynamic: bool, tree: bool = false };

/// `prep.metal` over `ins` (`prep_ins`' order) at the rows of `ins[0]`: `prep_strided_kernel` with `strided` (the
/// projections read as they are), else `prep_kernel`. Q, GATE, K, V, then BIAS (one row) or REL (more).
pub fn prepLaunch(g: *Graph, ins: []const Array, d: PrepDims, strided: bool) ![6]Array {
    return prepLaunchOn(g, if (strided) &prep_strided_kernel else &prep_kernel, ins, d);
}

/// `prepLaunch` on the kernel `k` (a source of `prep.metal`'s interface).
pub fn prepLaunchOn(g: *Graph, k: *const Kernel, ins: []const Array, d: PrepDims) ![6]Array {
    return prepLaunchOnQ8(g, k, ins, d, false);
}

pub fn prepLaunchOnQ8(g: *Graph, k: *const Kernel, ins: []const Array, d: PrepDims, q8_out: bool) ![6]Array {
    return prepLaunchOnQ8Opts(g, k, ins, d, q8_out, false);
}

pub fn prepLaunchOnQ8Opts(g: *Graph, k: *const Kernel, ins: []const Array, d: PrepDims, q8_out: bool, skip_gate: bool) ![6]Array {
    return prepLaunchPicked(g, k, ins, d, prepPick(k, d.hd), q8_out, skip_gate);
}

fn prepLaunchPicked(g: *Graph, k: *const Kernel, ins: []const Array, d: PrepDims, pick: PrepPick, q8_out: bool, skip_gate: bool) ![6]Array {
    const dt = ops.dtype(ins[0]);
    const s = ops.shape(ins[0])[1];
    const wide = s > 1;
    const simd_prep = pick.simd;
    const qkv_per_head: c_int = if (simd_prep) 32 else d.hd;
    const tg_x: c_int = if (simd_prep) 32 else d.hd;
    // Only `prep_vec4_kernel` supports template `GT` (bf16/fp16 gate output); `prep.metal` / `prep_step.metal` write `float GATE`.
    // Keep `gate_dt = .float32` at verify/small widths (`s <= packed_rows`) where downstream `relsplit_nax*`/`relcomb` read `float GATE`.
    const gate_dt: Dtype = pick.gate_dt;
    if (pick.vec4) {
        const grid_x = (d.heads + 2 * d.kv_heads) * 32 + d.heads * d.d_rel;
        const pref_tg: c_int = registry.fixed(.PREP_TG);
        const grid_x_pad = @divTrunc(grid_x + pref_tg - 1, pref_tg) * pref_tg;
        var targs_vec4 = [_]struct { [*:0]const u8, TArg }{
            .{ "T", .{ .dtype = dt } },                     .{ "WT", .{ .dtype = ops.dtype(ins[8]) } }, .{ "S", .{ .dtype = ops.dtype(ins[10]) } },
            .{ "H", .{ .int = d.heads } },                  .{ "HD", .{ .int = d.hd } },                .{ "HKV", .{ .int = d.kv_heads } },
            .{ "DREL", .{ .int = d.d_rel } },               .{ "KT", .{ .int = d.kt } },                .{ "DYN", .{ .int = @intFromBool(d.dynamic) } },
            .{ "WIDE", .{ .int = @intFromBool(wide) } },    .{ "TREE", .{ .int = @intFromBool(d.tree) } },
            .{ "SIMD", pick.simd_arg },                     .{ "GT", pick.gate_arg },
        };
        const vec4_kern = if (q8_out)
            (if (ops.shape(ins[13])[0] >= 9)
                (if (skip_gate) &prep_vec4_q8_tau_skip_gate_kernel else &prep_vec4_q8_tau_kernel)
            else
                (if (skip_gate) &prep_vec4_q8_skip_gate_kernel else &prep_vec4_q8_kernel))
        else if (skip_gate)
            &prep_vec4_skip_gate_kernel
        else
            &prep_vec4_kernel;
        return launchGrid(g, vec4_kern, ins, 6, .{
            if (q8_out) .{ .shape = &.{ 1, d.heads, s, d.hd }, .dtype = .int8 } else .{ .shape = &.{ 1, s, d.heads, d.hd }, .dtype = dt },
            if (skip_gate) unused else .{ .shape = &.{s * d.heads * d.hd}, .dtype = gate_dt },
            .{ .shape = &.{ 1, d.kv_heads, s, d.hd }, .dtype = dt },
            .{ .shape = &.{ 1, d.kv_heads, s, d.hd }, .dtype = dt },
            if (q8_out) .{ .shape = &.{d.heads * s}, .dtype = .float32 } else unused,
            .{ .shape = &.{ 1, s, d.heads, d.d_rel }, .dtype = dt },
        }, .{ grid_x_pad, s, 1 }, .{ pref_tg, 1, 1 }, &targs_vec4);
    }
    const wide_tail = wide or d.keys == 0;
    var targs = [_]struct { [*:0]const u8, TArg }{
        .{ "T", .{ .dtype = dt } },                         .{ "WT", .{ .dtype = ops.dtype(ins[8]) } }, .{ "S", .{ .dtype = ops.dtype(ins[10]) } },
        .{ "H", .{ .int = d.heads } },                      .{ "HD", .{ .int = d.hd } },                .{ "HKV", .{ .int = d.kv_heads } },
        .{ "DREL", .{ .int = d.d_rel } },                   .{ "KT", .{ .int = d.kt } },                .{ "DYN", .{ .int = @intFromBool(d.dynamic) } },
        .{ "WIDE", .{ .int = @intFromBool(wide_tail) } },   .{ "TREE", .{ .int = @intFromBool(d.tree) } },
        .{ "SIMD", pick.simd_arg },
    };
    return launchGrid(g, k, ins, 6, .{
        .{ .shape = if (wide) &.{ 1, s, d.heads, d.hd } else &.{ 1, d.heads, 1, d.hd }, .dtype = dt },
        .{ .shape = &.{s * d.heads * d.hd}, .dtype = gate_dt },
        .{ .shape = &.{ 1, d.kv_heads, s, d.hd }, .dtype = dt },
        .{ .shape = &.{ 1, d.kv_heads, s, d.hd }, .dtype = dt },
        if (wide_tail) unused else .{ .shape = &.{ 1, d.heads, 1, d.keys }, .dtype = dt },
        if (wide_tail) .{ .shape = &.{ 1, s, d.heads, d.d_rel }, .dtype = dt } else unused,
    }, .{ (d.heads + 2 * d.kv_heads) * qkv_per_head + d.heads * (if (wide_tail) d.d_rel else d.keys), s, 1 }, .{ tg_x, 1, 1 }, &targs);
}

/// `x` (any shape) times the output gate's sigmoid element by element, `[1, S, H * hd]` in its dtype.
/// How `oproj` reads an output projection: an affine weight at a width the bank reader takes (FMT 3) or a dense one in
/// the activation's dtype (FMT 4); null for any other (an outside or rotated weight, a bias), which keeps `gated` and
/// `projectRows`.
pub const OFormat = struct { fmt: c_int, bits: u32, gs: u32, k: c_int };

pub fn oFormat(o: *const layers.Linear, dt: Dtype) ?OFormat {
    if (o.ext != null or o.rht != null or o.ternary or o.bias.ctx != null or !floating(dt)) return null;
    const sh = ops.shape(o.w);
    if (sh.len != 2) return null;
    if (o.s.ctx == null) {
        if (ops.dtype(o.w) != dt or @rem(sh[1], 16) != 0) return null;
        return .{ .fmt = 4, .bits = 16, .gs = 16, .k = sh[1] };
    }
    if (o.mode != .affine or o.b.ctx == null or !affineWidth(o.bits, o.group_size)) return null;
    const k: c_int = @intCast(@divExact(@as(u32, @intCast(sh[1])) * 32, o.bits));
    return .{ .fmt = 3, .bits = o.bits, .gs = o.group_size, .k = k };
}

fn layerOFormat(L: *const Layer, dt: Dtype) ?OFormat {
    const raw = L.rawTrunk() orelse return null;
    return oFormat(&raw.o, dt);
}

/// One row's output projection of its attention read `att` `[H * HD]` under the output gate `gate_sigmoid` (f32):
/// `projectRows(gated(att, gate))` as one launch, the gated read rounded to the activation's dtype as `gated` leaves it.
pub fn oGated(g: *Graph, o: *const layers.Linear, att: Array, gate_sigmoid: Array) !Array {
    const dt = ops.dtype(att);
    const f = oFormat(o, dt) orelse return error.Inkling2OutputLayout;
    const n = ops.shape(o.w)[0];
    const affine = f.fmt == 3;
    const y = try launchGrid(g, &oproj_kernel, &.{ att, gate_sigmoid, o.w, if (affine) o.s else o.w, if (affine) o.b else o.w }, 1, .{.{ .shape = &.{ 1, 1, n }, .dtype = dt }}, .{ 32, n, 1 }, .{ 32, 4, 1 }, &.{
        .{ "T", .{ .dtype = dt } },            .{ "S", .{ .dtype = if (affine) ops.dtype(o.s) else dt } }, .{ "K", .{ .int = f.k } },
        .{ "GS", .{ .int = @intCast(f.gs) } }, .{ "BITS", .{ .int = @intCast(f.bits) } },                  .{ "FMT", .{ .int = f.fmt } },
    });
    return y[0];
}

fn oGatedLayer(g: *Graph, L: *const Layer, att: Array, gate_sigmoid: Array) !Array {
    const raw = L.rawTrunk() orelse return error.Inkling2UnsupportedLayout;
    return oGated(g, &raw.o, att, gate_sigmoid);
}

pub fn gated(g: *Graph, x: Array, gate_sigmoid: Array, rows: c_int) !Array {
    const n: c_int = @intCast(mlx.mlx_array_size(gate_sigmoid));
    const o = try launch(g, &gated_kernel, &.{ x, gate_sigmoid }, 1, .{.{ .shape = &.{ 1, rows, @divExact(n, rows) }, .dtype = ops.dtype(x) }}, n, 64, &.{.{ "T", .{ .dtype = ops.dtype(x) } }});
    return o[0];
}

/// A few rows' additive mask `[1, H, S, keys + 1]` in the bias's dtype: each row's `bias` `[1, S, H, R]` where a key
/// is visible (the rows are the last S of the `keys`; `window` > 0 keeps the keys fewer than it behind a row), -inf
/// elsewhere, its sink `[1, S, H]` f32 in the last column; without `sink` that column is left out.
pub fn relMask(g: *Graph, bias: Array, sinks: Array, keys: c_int, window: c_int, sink: bool) !Array {
    const sh = ops.shape(bias);
    const dt = ops.dtype(bias);
    const extra: c_int = @intFromBool(sink);
    const mask = try launchGrid(g, &relmask_kernel, &.{ bias, sinks, try g.fromSlice(i32, &.{ sh[1], keys }, &.{2}) }, 1, .{.{ .shape = &.{ 1, sh[2], sh[1], keys + extra }, .dtype = dt }}, .{ @divTrunc(keys + extra + 31, 32) * 32, sh[1], sh[2] }, .{ 32, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "HQ", .{ .int = sh[2] } }, .{ "R", .{ .int = sh[3] } }, .{ "WINDOW", .{ .int = window } }, .{ "SINK", .{ .int = extra } },
    });
    return mask[0];
}

/// The load a forward serves: `.prompt` a prompt chunk, `.step` a decode, a verify, a grouped verify or batched slots.
/// One owner: `visit` and `sequence` read it from the forward's mode (`of`), and the forward's record
/// (`registry.Fwd.phase`) carries it to every lever's gate, never the row count alone (a grouped verify of 11 DFlash2
/// lanes is past 64 rows, batched decode past 8).
pub const Load = enum {
    prompt,
    step,

    pub fn of(mode: abi.Mode) Load {
        return if (mode == .prefill) .prompt else .step;
    }
};

/// The rows a read hands MLX's attention under a built mask: the flash kernel walks the keys 16 at a time on one
/// threadgroup, which is a prompt's throughput and a draft verify's latency.
pub const small_rows = 32;

/// `layers.wideRead`: the rows `q` `[1, S, H, hd]` read `k` and `v` (the view after the append, the rows at its last
/// S keys) under the bias of their clipped relative `states` `[1, S, H, d_rel]` and their `sinks` `[1, S, H]`:
/// `[1, S, H, hd]`. `offset` is the first row's position. One flash launch with no mask built, or (at most
/// `small_rows` rows, unless `flash`) a mask launch and MLX's attention.
pub fn relative(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, k: Array, v: Array, offset: c_int, flash: bool) !Array {
    return relativeWith(g, L, cfg, q_rows, rel_states, sinks, k, v, offset, flash, null);
}

/// `relative` with an optional fused output gate `out_gate` `[S * H * hd]` f32: when given, returns the gated output
/// `[1, S, H * hd]` directly (fused into `relattn.metal` on non-NAX GPUs, or via `gated` on NAX / small-row paths).
pub fn relativeWith(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, k: Array, v: Array, offset: c_int, flash: bool, out_gate: ?Array) !Array {
    return relativeWithQ8(g, L, cfg, q_rows, .{}, rel_states, sinks, k, v, offset, flash, out_gate);
}

pub fn relativeWithQ8(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, q_scale: Array, rel_states: Array, sinks: Array, k: Array, v: Array, offset: c_int, flash: bool, out_gate: ?Array) !Array {
    return relativeWithQ8Opts(g, L, cfg, q_rows, q_scale, rel_states, sinks, k, v, offset, flash, out_gate, false);
}

fn relativeWithQ8Opts(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, q_scale: Array, rel_states: Array, sinks: Array, k: Array, v: Array, offset: c_int, flash: bool, out_gate: ?Array, skip_rel_tau: bool) !Array {
    const has_pre_q = q_scale.ctx != null and ops.dtype(q_rows) == .int8;
    const s = if (has_pre_q) ops.shape(q_rows)[2] else ops.shape(q_rows)[1];
    const dt = if (has_pre_q) ops.dtype(k) else ops.dtype(q_rows);
    const hd: c_int = @intCast(cfg.head_dim);
    if (ops.dtype(k) != dt or ops.dtype(v) != dt or @rem(hd, 8) != 0) return error.Inkling2StepDtype;
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const keys = ops.shape(k)[2];
    // RELNAX_PATH: `relative_attention_nax.metal`'s read, its bias made in f32 inside it. A prompt it does not take (no
    // tensor units, another dtype or width: `relnaxTakes`) reads main's `relattn_nax.metal` below: the one fallback.
    if (s > small_rows or flash) if (registry.take(.RELNAX_PATH)) |rp| {
        if (relnaxTakes(dt, ops.dtype(k), ops.dtype(v), ops.dtype(rel_states), hd, @intCast(cfg.d_rel))) {
            const win: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
            const read = if (has_pre_q) blk: {
                var states_q = rel_states;
                if (!skip_rel_tau and L.global and offset + s > @as(c_int, @intCast(cfg.log_n_floor))) {
                    const tau = try g.adopt(try rel.inklingLogScaleTau(g.s, offset, s, cfg.log_n_floor, cfg.log_alpha));
                    states_q = try g.astype(try g.mul(try g.astype(states_q, .float32), try g.reshape(tau, &.{ 1, s, 1, 1 })), dt);
                }
                const sinks_c = try g.contiguous(try g.astype(sinks, .float32));
                break :blk try relativeNaxStatesWithQ8(g, heads, @intCast(cfg.num_key_value_heads), q_rows, q_scale, k, v, states_q, try relPad(g, L, dt), sinks_c, win, s, keys, ops.shape(L.rel_proj)[1], sc);
            } else blk: {
                const st = try readStates(g, L, cfg, q_rows, rel_states, sinks, offset);
                break :blk try relativeNaxStates(g, heads, @intCast(cfg.num_key_value_heads), st.q, k, v, st.states, try relPad(g, L, dt), st.sinks, win, s, keys, ops.shape(L.rel_proj)[1], sc);
            };
            if (read) |o| {
                rp.served();
                return if (out_gate) |gt| gated(g, o, gt, s) else o;
            }
            rp.refused("the relnax read does not take this launch");
        } else rp.refused("q, k, v and the relative states are not bf16 at head dim 128 with 16 relative dims, or no NAX");
    };
    // A Q that prep wrote as int8 (`PREP_Q8`) has no other reader: every read below takes bf16 rows `[1, S, H * hd]`.
    if (has_pre_q) return error.Inkling2PreQuantizedQNotRead;
    if (s > small_rows) if (try relativeNax(g, L, cfg, q_rows, rel_states, sinks, k, v, offset)) |o| {
        return if (out_gate) |gt| gated(g, o, gt, s) else o;
    };
    const in = try readInputs(g, L, cfg, q_rows, rel_states, sinks, offset);
    const q = in.q;
    const bias = in.bias;
    const sink_rows = in.sinks;
    const window: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    if (s <= small_rows and !flash) {
        const zero = try g.zeros(&.{ 1, @intCast(cfg.num_key_value_heads), 1, hd }, dt);
        const read = try g.sdpa(q, try g.concat(&.{ k, zero }, 2), try g.concat(&.{ v, zero }, 2), scale, .{ .array = try relMask(g, bias, sink_rows, keys, window, true) });
        const out = try g.transpose(read, &.{ 0, 2, 1, 3 });
        return if (out_gate) |gt| gated(g, out, gt, s) else out;
    }
    const fused_gate = out_gate != null;
    const wide = s >= 4096;
    const bq: c_int = if (wide) 64 else 32;
    const bk: c_int = 32;
    const tg: c_int = if (wide) 256 else 128;
    const o = try launchGrid(g, &relattn_kernel, &.{
        q, k, v, bias, sink_rows, try g.zeros(&.{1}, .int32), try g.fromSlice(i32, &.{ s, keys }, &.{2}), try g.scalar(scale, .float32), out_gate orelse sink_rows,
    }, 1, .{.{ .shape = if (fused_gate) &.{ 1, s, heads * hd } else &.{ 1, s, heads, hd }, .dtype = dt }}, .{ @divTrunc(s + bq - 1, bq) * tg, heads, 1 }, .{ tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },                     .{ "D", .{ .int = hd } },
        .{ "HQ", .{ .int = heads } },                   .{ "HKV", .{ .int = @intCast(cfg.num_key_value_heads) } },
        .{ "R", .{ .int = ops.shape(L.rel_proj)[1] } }, .{ "WINDOW", .{ .int = window } },
        .{ "BQ", .{ .int = bq } },                      .{ "BK", .{ .int = bk } },
        .{ "TG", .{ .int = tg } },                      .{ "GATED", .{ .int = @intFromBool(fused_gate) } },
    });
    return o[0];
}

/// `relative_attention_nax.metal` (Stéphane Busso's): the flash read's loop on the tensor units, 64 rows a threadgroup
/// of 4 SIMD groups, keys 32 at a time.
pub const relnax_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_kernel"), .origin = .plugin, .rows = &.{.RELNAX_PATH}, .name = "msv_inkling2_relnax", .ins = relnax_ins, .outs = &.{"out"}, .source = kernelSource("plugins/inkling2/kernels/relative_attention_nax.metal"), .header = relnax_header, .contiguous = false };
const relnax_q8_ins = &[_][*:0]const u8{ "qq", "kq", "v", "q_scale", "k_scale", "rel", "sinks", "key_start", "sizes", "scale", "relp" };
const relnax_q8_pv_ins = &[_][*:0]const u8{ "qq", "kq", "vq", "q_scale", "k_scale", "v_scale", "rel", "sinks", "key_start", "sizes", "scale", "relp" };
const relnax_q8_src = @embedFile("../../kernels/relative_attention_nax_q8.metal");
pub const relnax_q8_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8, .RELNAX_PATH}, .name = "msv_inkling2_relnax_q8", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8, .RELNAX_PATH}, .name = "msv_inkling2_relnax_q8_bf16", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_nb_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_nb_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_nb", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_nbrs_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_nbrs_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_nbrs", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 1\n#define RESCALE_SKIP 1\n#define PV_IK_OUTER 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_nbrs_id_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_nbrs_id_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_nbrs_id", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 1\n#define RESCALE_SKIP 1\n#define PV_IK_OUTER 0\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_rs_id_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_rs_id_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_rs_id", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 0\n#define RESCALE_SKIP 1\n#define PV_IK_OUTER 0\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_nbrs_bar_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_nbrs_bar_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_nbrs_bar", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 1\n#define RESCALE_SKIP 1\n#define PV_IK_OUTER 0\n#define RESCALE_BAR 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_pk_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_pk_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_pk", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define PAIR_K 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_pknb_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_pknb_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_bf16_pknb", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define PAIR_K 1\n#define NO_PV_BAR 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_nbrs_skip_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_nbrs_skip_kernel"), .origin = .plugin, .rows = &.{ .RELNAX_Q8, .RELNAX_PV_SKIP }, .name = "msv_inkling2_relnax_q8_bf16_nbrs_skip", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 1\n#define RESCALE_SKIP 1\n#define PV_IK_OUTER 0\n#define PV_SKIP 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_bf16_nbrs_dt_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_bf16_nbrs_dt_kernel"), .origin = .plugin, .rows = &.{ .RELNAX_Q8, .RELNAX_DT_PHASE2 }, .name = "msv_inkling2_relnax_q8_bf16_nbrs_dt", .ins = relnax_q8_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_BF16 1\n#define PV_Q8 0\n#define NO_PV_BAR 1\n#define RESCALE_SKIP 1\n#define PV_IK_OUTER 0\n#define DT_PHASE2 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_pv_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_pv_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8}, .name = "msv_inkling2_relnax_q8_pv", .ins = relnax_q8_pv_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_Q8 1\n", .header = relnax_header, .contiguous = false };
pub const relnax_q8_pv_fast_kernel: Kernel = .{ .slot = kernelSlot("kernels.relnax_q8_pv_fast_kernel"), .origin = .plugin, .rows = &.{ .RELNAX_Q8, .RELNAX_PV_Q8_FAST }, .name = "msv_inkling2_relnax_q8_pv_fast", .ins = relnax_q8_pv_ins, .outs = &.{"out"}, .source = relnax_q8_src, .defines = "#define PV_Q8 1\n#define V_ROT 1\n#define NO_PV_BAR 1\n#define RESCALE_SKIP 1\n#define PV_SKIP 1\n", .header = relnax_header, .contiguous = false };
const relnax_ins = &[_][*:0]const u8{ "q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale", "relp" };
const relnax_header = mask_header ++ kernelSource("kernels/attention/nax_tiles.metal") ++ kernelSource("kernels/attention/nax_attention.metal");

/// Whether `relative_attention_nax.metal` reads a prompt of these dtypes and widths: tensor units, bf16 q, k, v and
/// relative states at head dim 128 with 16 relative dims. A layout check, not a lever: the read's dispatch site takes
/// RELNAX_PATH (`relativeWithQ8Opts`), and every prompt this does not take reads main's `relattn_nax.metal`.
pub fn relnaxTakes(q: Dtype, k: Dtype, v: Dtype, states: Dtype, hd: c_int, d_rel: c_int) bool {
    return verifyQmmNaxAvailable() and
        q == .bfloat16 and k == .bfloat16 and v == .bfloat16 and states == .bfloat16 and hd == 128 and d_rel == 16;
}

/// Fused INT8 Q*K^T + P*V (`INKLING2_HINT8_RELNAX_Q8`; 0 in the exact preset), its base mode for value `v`:
/// 0 = off,
/// 1 = plain global HOLD_Q=0, 2 = plain global HOLD_Q=1, 3 = plain all HOLD_Q=1, 4 = plain all HOLD_Q=0,
/// 5 = H128 global HOLD_Q=0, 6 = H128 all HOLD_Q=0, 7 = H128 global HOLD_Q=1, 8 = H128 all HOLD_Q=1,
/// 9 = H128+PV_BF16 global HOLD_Q=0, 10 = H128+PV_BF16 all HOLD_Q=0,
/// 11 = H128+PV_Q8 global HOLD_Q=0, 12 = H128+PV_Q8 all HOLD_Q=0,
/// 13 = plain all HOLD_Q=1 + PV_BF16, 14 = H128 all HOLD_Q=1 + PV_BF16,
/// 15 = NO_ROT all HOLD_Q=1 + PV_BF16,
/// 16 = NO_ROT all HOLD_Q=1 + PV_BF16 + NO_PV_BAR,
/// 17 = NO_ROT all HOLD_Q=1 + PV_BF16 + PAIR_K,
/// 18 = NO_ROT all HOLD_Q=1 + PV_BF16 + PAIR_K + NO_PV_BAR,
/// 19 = NO_ROT all HOLD_Q=1 + PV_Q8,
/// 20 = H128 all HOLD_Q=1 + PV_Q8,
/// 21..24 = NO_ROT all HOLD_Q=1 with P*V modes 6..9 (`relnax_q8.runModeWithPreQ`).
/// The registry accepts 0..24 and 31 (mode 23 with the PAIR_K opt bit, `relnax_q8.q8OptFlags`). P*V precision
/// (`INKLING2_HINT8_RELNAX_PV`, default 0) under the modes that read it: 0 = f32 Stile * bf16 V, 1 = bf16 Ptile * bf16 V,
/// 2 = per-row q8 Ptile * per-(32k, 16d) q8 V.
fn q8ModeOf(v: i32) u8 {
    const m: u8 = @intCast(v);
    return if (m <= 24) m else m & ~(relnax_q8.flag_pair_k_q8 | relnax_q8.flag_interior_fast);
}

fn adoptPair(g: *Graph, pair: [2]mlx.mlx_array) ![2]Array {
    var owned = true;
    errdefer if (owned) {
        _ = mlx.mlx_array_free(pair[1]);
    };
    const a0 = try g.adopt(.{ .ctx = pair[0].ctx });
    owned = false;
    const a1 = try g.adopt(.{ .ctx = pair[1].ctx });
    return .{ a0, a1 };
}

/// Fused INT8 NAX Q*K^T + P*V launcher (`relative_attention_nax_q8.metal`, `pv_mode`: 0 = f32 Stile * bf16 V, 1 = bf16 Ptile * bf16 V).
pub fn relativeNaxStatesQ8OptPv(g: *Graph, heads: c_int, kv_heads: c_int, q: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, window: c_int, s: c_int, keys: c_int, r: c_int, scale: f32, hold_q: c_int, pv_mode: u8) !?Array {
    if (pv_mode > 1) return null;
    if (!relnaxTakes(ops.dtype(q), ops.dtype(k), ops.dtype(v), ops.dtype(states), ops.shape(q)[3], ops.shape(states)[3]) or ops.dtype(relp) != .bfloat16 or s < 2) return null;
    const q_pair = try adoptPair(g, try int8_attn.quantRows(.{ .ctx = q.ctx }, 16, null, 1e-6, false, false, g.s));
    const k_pair = try adoptPair(g, try int8_attn.quantRows(.{ .ctx = k.ctx }, 32, null, 1e-6, false, false, g.s));
    const TArgEntry = @typeInfo(TArgs).pointer.child;
    const targs = [_]TArgEntry{
        .{ "T", .{ .dtype = .bfloat16 } },             .{ "D", .{ .int = 128 } },
        .{ "HQ", .{ .int = heads } },                  .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = r } },                       .{ "WINDOW", .{ .int = window } },
        .{ "ALIGN_Q", .{ .flag = @rem(s, 64) == 0 } }, .{ "ALIGN_K", .{ .flag = @rem(keys, 32) == 0 } },
        .{ "RP", .{ .int = ops.shape(relp)[1] } },     .{ "PADL", .{ .int = relp_before } },
        .{ "HOLD_Q", .{ .int = hold_q } },             .{ "GRID_ORD", .{ .int = 0 } },
        .{ "BQ", .{ .int = 64 } },
    };
    const attn_kernel = if (pv_mode == 1) &relnax_q8_bf16_kernel else &relnax_q8_kernel;
    const o = try launchGrid(g, attn_kernel, &.{
        q_pair[0], k_pair[0], v, q_pair[1], k_pair[1], try g.contiguous(states), try g.contiguous(sinks), try g.zeros(&.{1}, .int32), try g.fromSlice(i32, &.{ s, keys }, &.{2}), try g.scalar(scale, .float32), relp,
    }, 1, .{.{ .shape = &.{ 1, s, heads, 128 }, .dtype = .bfloat16 }}, .{ @divTrunc(s + 63, 64) * 128, heads, 1 }, .{ 128, 1, 1 }, &targs);
    return o[0];
}

/// Fused INT8 NAX Q*K^T + BF16 P*V launcher (`relative_attention_nax_q8.metal`).
pub fn relativeNaxStatesQ8Opt(g: *Graph, heads: c_int, kv_heads: c_int, q: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, window: c_int, s: c_int, keys: c_int, r: c_int, scale: f32, hold_q: c_int) !?Array {
    return relativeNaxStatesQ8OptPv(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, hold_q, 0);
}

/// Explicit-option launcher for `relative_attention_nax.metal` (`SPLIT_PLAIN`, `HOLD_Q`).
pub fn relativeNaxStatesOpt(g: *Graph, heads: c_int, kv_heads: c_int, q: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, window: c_int, s: c_int, keys: c_int, r: c_int, scale: f32, split_plain: c_int, hold_q: c_int) !?Array {
    return relnaxBf16(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, .{ .int = split_plain }, hold_q);
}

/// `relativeNaxStatesOpt` with `SPLIT_PLAIN` as a template argument a lever may carry (RELNAX_OPT's).
fn relnaxBf16(g: *Graph, heads: c_int, kv_heads: c_int, q: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, window: c_int, s: c_int, keys: c_int, r: c_int, scale: f32, split_plain: TArg, hold_q: c_int) !?Array {
    if (!relnaxTakes(ops.dtype(q), ops.dtype(k), ops.dtype(v), ops.dtype(states), ops.shape(q)[3], ops.shape(states)[3]) or ops.dtype(relp) != .bfloat16 or s < 2) return null;
    const TArgEntry = @typeInfo(TArgs).pointer.child;
    const targs = [_]TArgEntry{
        .{ "T", .{ .dtype = .bfloat16 } },             .{ "D", .{ .int = 128 } },
        .{ "HQ", .{ .int = heads } },                  .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = r } },                       .{ "WINDOW", .{ .int = window } },
        .{ "ALIGN_Q", .{ .flag = @rem(s, 64) == 0 } }, .{ "ALIGN_K", .{ .flag = @rem(keys, 32) == 0 } },
        .{ "RP", .{ .int = ops.shape(relp)[1] } },     .{ "PADL", .{ .int = relp_before } },
        .{ "SPLIT_PLAIN", split_plain },               .{ "HOLD_Q", .{ .int = hold_q } },
    };
    const o = try launchGrid(g, &relnax_kernel, &.{
        q, k, v, try g.contiguous(states), try g.contiguous(sinks), try g.zeros(&.{1}, .int32), try g.fromSlice(i32, &.{ s, keys }, &.{2}), try g.scalar(scale, .float32), relp,
    }, 1, .{.{ .shape = &.{ 1, s, heads, 128 }, .dtype = .bfloat16 }}, .{ @divTrunc(s + 63, 64) * 128, heads, 1 }, .{ 128, 1, 1 }, &targs);
    return o[0];
}

/// A prompt's flash read (`relative`'s arguments) on the tensor units, its bias made inside the read in f32: `states`
/// the rows' clipped relative states `[1, S, H, 16]`, `relp` the projection padded by `relPad`. Null where `relnaxTakes`
/// does not take it.
pub fn relativeNaxStates(g: *Graph, heads: c_int, kv_heads: c_int, q: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, window: c_int, s: c_int, keys: c_int, r: c_int, scale: f32) !?Array {
    return relativeNaxStatesWithQ8(g, heads, kv_heads, q, .{}, k, v, states, relp, sinks, window, s, keys, r, scale);
}

/// The relnax read: RELNAX_Q8's int8 attention where its mode serves this launch (RELNAX_PV's P*V precision under the
/// modes that read it), else the bf16 read under RELNAX_OPT's options. A mode that does not serve the launch, and a
/// RELNAX_PV value the mode does not read, are refused by name.
pub fn relativeNaxStatesWithQ8(g: *Graph, heads: c_int, kv_heads: c_int, q: Array, q_scale: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, window: c_int, s: c_int, keys: c_int, r: c_int, scale: f32) !?Array {
    if (registry.take(.RELNAX_Q8)) |q8| q8_read: {
        const q8_mode = q8ModeOf(q8.v);
        const pv = registry.take(.RELNAX_PV);
        const pv_skip = registry.take(.RELNAX_PV_SKIP);
        const pv_fast = registry.take(.RELNAX_PV_Q8_FAST);
        const dt_p2 = registry.take(.RELNAX_DT_PHASE2);
        const pv_v: i32 = if (pv) |p| p.v else 0;
        var pv_read = false;
        var pv_skip_served = false;
        var pv_fast_served = false;
        var dt_p2_served = false;
        var pv_fast_skip_conflict = false;
        var pv_fast_dt_conflict = false;
        var dt_skip_conflict = false;
        var pv_fast_reason: u8 = 0;
        const got: ?Array = if (registry.q8PreQ(q8.v)) blk: {
            pv_read = q8_mode == 15;
            var pv_mode: u8 = switch (q8_mode) {
                16 => 3,
                17 => 4,
                18 => 5,
                19 => 2,
                21 => 6,
                22 => 7,
                23 => 8,
                24 => 9,
                else => if (pv_v == 2) 2 else 1,
            };
            if (pv_mode == 7 and q8.v == 62) {
                if (pv_fast) |pf| {
                    const use_fast = switch (pf.v) {
                        1 => window == 0,
                        2 => true,
                        3 => window == 0 and keys >= relnax_q8.long_ctx_threshold,
                        else => false,
                    };
                    if (use_fast) {
                        pv_mode = 11;
                        pv_fast_served = true;
                        if (pv_skip != null) pv_fast_skip_conflict = true;
                        if (dt_p2 != null) pv_fast_dt_conflict = true;
                    } else if (pf.v == 1) {
                        pv_fast_reason = 1;
                    } else if (window != 0) {
                        pv_fast_reason = 2;
                    } else {
                        pv_fast_reason = 3;
                    }
                }
                if (!pv_fast_served) {
                    if (dt_p2 != null) {
                        pv_mode = 12;
                        dt_p2_served = true;
                        if (pv_skip != null) dt_skip_conflict = true;
                    } else if (pv_skip != null) {
                        pv_mode = 10;
                        pv_skip_served = true;
                    }
                }
            }
            break :blk try relnax_q8.runModeWithPreQ(g, heads, kv_heads, q, q_scale, k, v, states, relp, sinks, window, s, keys, r, scale, 1, pv_mode, false, q8, if (pv_read) pv else null);
        } else if ((q8_mode >= 5 and q8_mode <= 12) or q8_mode == 14 or q8_mode == 20) blk: {
            if (!(window == 0 or q8_mode == 6 or q8_mode == 8 or q8_mode == 10 or q8_mode == 12 or q8_mode == 14 or q8_mode == 20)) {
                q8.refused("its mode reads global layers only");
                if (pv) |p| p.refused("RELNAX_Q8's mode reads global layers only");
                if (pv_skip) |ps| ps.refused("RELNAX_Q8's mode reads global layers only");
                if (pv_fast) |pf| pf.refused("RELNAX_Q8's mode reads global layers only");
                if (dt_p2) |dp| dp.refused("RELNAX_Q8's mode reads global layers only");
                break :q8_read;
            }
            const hq_q8: c_int = if (q8_mode == 7 or q8_mode == 8 or q8_mode == 14 or q8_mode == 20) 1 else 0;
            pv_read = q8_mode >= 5 and q8_mode <= 8;
            const pv_mode: u8 = switch (q8_mode) {
                9, 10, 14 => 1,
                11, 12, 20 => 2,
                else => @intCast(pv_v),
            };
            break :blk try relnax_q8.runH128Mode(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, hq_q8, pv_mode);
        } else blk: {
            if (!(window == 0 or q8_mode >= 3)) {
                q8.refused("its mode reads global layers only");
                if (pv) |p| p.refused("RELNAX_Q8's mode reads global layers only");
                if (pv_skip) |ps| ps.refused("RELNAX_Q8's mode reads global layers only");
                if (pv_fast) |pf| pf.refused("RELNAX_Q8's mode reads global layers only");
                if (dt_p2) |dp| dp.refused("RELNAX_Q8's mode reads global layers only");
                break :q8_read;
            }
            const hq_q8: c_int = if (q8_mode == 2 or q8_mode == 3 or q8_mode == 13) 1 else 0;
            pv_read = q8_mode != 13 and pv_v == 1;
            const pv_mode: u8 = if (q8_mode == 13 or pv_v == 1) 1 else 0;
            break :blk try relativeNaxStatesQ8OptPv(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, hq_q8, pv_mode);
        };
        if (got) |o| {
            q8.served();
            if (pv) |p| if (pv_read) p.served() else p.refused("RELNAX_Q8's mode does not read it");
            if (pv_skip) |ps| {
                if (pv_fast_skip_conflict) {
                    ps.refused("RELNAX_PV_Q8_FAST already includes PV_SKIP");
                } else if (dt_skip_conflict) {
                    ps.refused("RELNAX_DT_PHASE2 replaces the Phase 2 P*V loop");
                } else if (!pv_skip_served) {
                    ps.refused("RELNAX_PV_SKIP serves only RELNAX_Q8=62");
                }
            }
            if (dt_p2) |dp| {
                if (pv_fast_dt_conflict) {
                    dp.refused("RELNAX_PV_Q8_FAST conflicts with RELNAX_DT_PHASE2");
                } else if (!dt_p2_served) {
                    dp.refused("RELNAX_DT_PHASE2 serves only RELNAX_Q8=62");
                }
            }
            if (pv_fast) |pf| if (!pv_fast_served) {
                switch (pv_fast_reason) {
                    1 => pf.refused("RELNAX_PV_Q8_FAST=global reads global layers only"),
                    2 => pf.refused("RELNAX_PV_Q8_FAST=long reads global layers only"),
                    3 => pf.refused("RELNAX_PV_Q8_FAST=long reads keys >= 65536"),
                    else => pf.refused("RELNAX_PV_Q8_FAST serves only RELNAX_Q8=62"),
                }
            };
            return o;
        }
        q8.refused("the int8 attention does not take this launch");
        if (pv) |p| p.refused("the int8 attention does not take this launch");
        if (pv_skip) |ps| ps.refused("the int8 attention does not take this launch");
        if (pv_fast) |pf| pf.refused("the int8 attention does not take this launch");
        if (dt_p2) |dp| dp.refused("the int8 attention does not take this launch");
    }
    // RELNAX_OPT: 0 (the bf16 read), 1 (split plain) or 2 (and hold Q).
    const opt = registry.take(.RELNAX_OPT);
    const mode: i32 = if (opt) |x| x.v else 0;
    const split_plain: c_int = if (mode >= 1) 1 else 0;
    const hold_q: c_int = if (mode >= 2) 1 else 0;
    const o = try relnaxBf16(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, TArg.by(opt, .{ .int = split_plain }), hold_q);
    if (o == null) if (opt) |x| x.refused("the bf16 relnax read does not take this launch");
    return o;
}

/// Zero columns `relPad` puts before a projection's distance 0 and after its last (sized for `BQ=128` whose reads reach 158 before and 63 after).
pub const relp_before: c_int = 192;
const relp_after = 64;

/// Builds a padded `[16, R + relp_before + relp_after]` relative bias projection array in `dt`.
pub fn relPadArray(g: *Graph, rel_proj: Array, dt: Dtype) !Array {
    const sh = ops.shape(rel_proj);
    return g.contiguous(try g.concat(&.{ try g.zeros(&.{ sh[0], relp_before }, dt), try g.astype(rel_proj, dt), try g.zeros(&.{ sh[0], relp_after }, dt) }, 1));
}

/// The layer's bias projection `[16, R]` in `dt`, `relp_before` zero columns before it and `relp_after` after.
pub fn relPad(g: *Graph, L: *const Layer, dt: Dtype) !Array {
    if (L.rel_proj_pad.ctx != null and ops.dtype(L.rel_proj_pad) == dt) return L.rel_proj_pad;
    return relPadArray(g, L.rel_proj, dt);
}

fn relProjT(g: *Graph, L: *const Layer, dt: Dtype) !Array {
    if (L.rel_proj_t.ctx != null and ops.dtype(L.rel_proj_t) == dt) return L.rel_proj_t;
    return g.contiguous(try g.astype(try g.transpose(L.rel_proj, &.{ 1, 0 }), dt));
}

fn relProjTRaw(g: *Graph, L: *const Layer) !Array {
    if (L.rel_proj_t.ctx != null) return L.rel_proj_t;
    return g.contiguous(try g.transpose(L.rel_proj, &.{ 1, 0 }));
}

/// `relative`'s read of a prompt's rows on the NAX tensor unit (`relattn_nax.metal`): `[1, S, H, hd]`, null where it does
/// not serve the read (a GPU without NAX, a dtype but half or bfloat16, a head width off 16).
pub fn relativeNax(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, k: Array, v: Array, offset: c_int) !?Array {
    const dt = ops.dtype(q_rows);
    const hd: c_int = @intCast(cfg.head_dim);
    if ((dt != .bfloat16 and dt != .float16) or ops.dtype(k) != dt or ops.dtype(v) != dt or @rem(hd, 16) != 0) return null;
    if (!mlx.streamIsGpu(g.s) or !enabled() or !@import("mlx_serve").mlx_device.naxAvailable()) return null;
    const s = ops.shape(q_rows)[1];
    var q = try g.transpose(q_rows, &.{ 0, 2, 1, 3 });
    var states = rel_states;
    if (L.global and offset + s > @as(c_int, @intCast(cfg.log_n_floor))) {
        const tau = try g.adopt(try rel.inklingLogScaleTau(g.s, offset, s, cfg.log_n_floor, cfg.log_alpha));
        q = try g.astype(try g.mul(try g.astype(q, .float32), tau), dt);
        states = try g.astype(try g.mul(try g.astype(states, .float32), try g.reshape(tau, &.{ 1, s, 1, 1 })), dt);
    }
    const rproj = try relProjT(g, L, dt);
    const sink_rows = try g.contiguous(try g.astype(sinks, .float32));
    return try naxRead(g, q, k, v, try g.contiguous(states), rproj, sink_rows, if (L.global) 0 else @intCast(cfg.sliding_window));
}

/// `relattn_nax.metal` over prepared inputs: `q` `[1, H, S, hd]`, `k` and `v` `[1, Hkv, keys, hd]`, `rel_states`
/// `[1, S, H, d_rel]`, `rproj` `[R, d_rel]` and `sinks` `[1, S, H]` f32; `window` 0 on a global layer. `[1, S, H, hd]`.
pub fn naxRead(g: *Graph, q: Array, k: Array, v: Array, rel_states: Array, rproj: Array, sinks: Array, window: c_int) !Array {
    const dt = ops.dtype(q);
    const sh = ops.shape(q);
    const heads = sh[1];
    const s = sh[2];
    const hd = sh[3];
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const o = try launchGrid(g, &relattn_nax_kernel, &.{
        q, k, v, rel_states, rproj, sinks, try g.fromSlice(i32, &.{ s, ops.shape(k)[2] }, &.{2}), try g.scalar(scale, .float32),
    }, 1, .{.{ .shape = &.{ 1, s, heads, hd }, .dtype = dt }}, .{ @divTrunc(s + 63, 64) * 128, heads, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },                .{ "D", .{ .int = hd } },
        .{ "HQ", .{ .int = heads } },              .{ "HKV", .{ .int = ops.shape(k)[1] } },
        .{ "R", .{ .int = ops.shape(rproj)[0] } }, .{ "DREL", .{ .int = ops.shape(rproj)[1] } },
        .{ "WINDOW", .{ .int = window } },
    });
    return o[0];
}

/// The fold kernel's threads a threadgroup and vocab columns a thread.
const markov_tg = 256;
const markov_cols = 8;

/// Whether `markovStep` serves a drafter of `rank` whose fold is `fold` `[rank, V]` and RNN weight `rnn` on `g`'s
/// stream: half dtypes, the fold read 8 columns at a time.
pub fn markovRuns(g: *const Graph, rnn: Array, fold: Array, rank: c_int) bool {
    const dt = ops.dtype(fold);
    if (!mlx.streamIsGpu(g.s) or !enabled() or (dt != .bfloat16 and dt != .float16) or ops.dtype(rnn) != dt) return false;
    return @rem(ops.shape(fold)[1], markov_cols) == 0 and @rem(3 * rank, 8) == 0;
}

/// One step of the drafter's Markov chain as three launches: the RNN's projection of [state | the previous token's
/// row | block row `at` | the newest mix], the latent's bias over the vocab with each threadgroup's share of the pick,
/// and the pick with the next state. `base` `[1, block - 1, V]` f32 is the block rows' head logits, `softcap` the
/// head's (the probability reads the capped logits; 0 = none).
pub const MarkovStep = struct { token: Array, confidence: Array, state: Array };

pub fn markovStep(g: *Graph, rnn: Array, rnn_bias: Array, state: Array, prev_rows: Array, rows: Array, newest: Array, token: Array, fold: Array, fold_bias: Array, base: Array, at: c_int, vocab: c_int, softcap: f32) !MarkovStep {
    const step = try g.fromSlice(i32, &.{at}, &.{1});
    const cap = try g.fromSlice(f32, &.{softcap}, &.{1});
    const p = try markovRnn(g, rnn, rnn_bias, state, prev_rows, rows, newest, token, step);
    const o = try markovPick(g, try markovFold(g, p, fold, fold_bias, base, step, vocab, cap), p, state, cap);
    return .{ .token = o[0], .confidence = o[1], .state = o[2] };
}

/// Whether `markovStepQ8` serves a drafter with the RNN's step columns `rnn_step` `[3R, 2R]` and the 8-bit fold
/// `fold_q` `[V, R]` (`MLX_SERVE_INKLING2_MARKOV_Q8`, opt-in).
pub fn markovQ8Runs(g: *const Graph, rnn_step: Array, fold_q: Array, rank: c_int) bool {
    const dt = ops.dtype(rnn_step);
    if (!mlx.streamIsGpu(g.s) or !enabled() or (dt != .bfloat16 and dt != .float16) or ops.dtype(fold_q) != .int8) return false;
    return @rem(rank, 4) == 0 and @rem(3 * rank, 8) == 0;
}

/// `markovStep` over the 8-bit fold: the step's RNN reads its block-row and newest-mix share from `kappa`
/// `[steps, 3R]` f32 (made once a block), and the fold `fold_q` `[V, R]` int8 with a scale a vocab row `fold_sc` `[V]`
/// f32; `base_b` `[1, steps, V]` f32 is the rows' head logits with the fold's bias in.
pub fn markovStepQ8(g: *Graph, rnn_step: Array, kappa: Array, state: Array, prev_rows: Array, token: Array, fold_q: Array, fold_sc: Array, base_b: Array, at: c_int, vocab: c_int, softcap: f32) !MarkovStep {
    const step = try g.fromSlice(i32, &.{at}, &.{1});
    const cap = try g.fromSlice(f32, &.{softcap}, &.{1});
    const p = try markovStepRnn(g, rnn_step, kappa, state, prev_rows, token, step);
    const o = try markovPick(g, try markovFoldQ8Row(g, p, fold_q, fold_sc, base_b, step, vocab, cap, ops.dtype(rnn_step)), p, state, cap);
    return .{ .token = o[0], .confidence = o[1], .state = o[2] };
}

/// `markov_step_rnn.metal`: the step's RNN projection `[3 R]` f32 over `rnn_step` `[3 R, 2 R]` plus `kappa`'s row.
pub fn markovStepRnn(g: *Graph, rnn_step: Array, kappa: Array, state: Array, prev_rows: Array, token: Array, step: Array) !Array {
    const rank = @divExact(ops.shape(rnn_step)[0], 3);
    const o = try launch(g, &markov_step_rnn_kernel, &.{ rnn_step, kappa, state, prev_rows, token, step }, 1, .{.{ .shape = &.{3 * rank}, .dtype = .float32 }}, 32 * 3 * rank, 256, &.{
        .{ "T", .{ .dtype = ops.dtype(rnn_step) } }, .{ "R", .{ .int = rank } },
    });
    return o[0];
}

/// `markov_fold_q8_row.metal`: each threadgroup's (max, argmax, sum of exp) over 64 vocab rows of the 8-bit fold.
pub fn markovFoldQ8Row(g: *Graph, p: Array, fold_q: Array, fold_sc: Array, base_b: Array, step: Array, vocab: c_int, cap: Array, dt: Dtype) ![3]Array {
    const groups = @divTrunc(vocab + 63, 64);
    return launch(g, &markov_fold_q8_row_kernel, &.{ p, fold_q, fold_sc, base_b, step, cap }, 3, .{
        .{ .shape = &.{groups}, .dtype = .float32 }, .{ .shape = &.{groups}, .dtype = .uint32 }, .{ .shape = &.{groups}, .dtype = .float32 },
    }, groups * 256, 256, &.{
        .{ "T", .{ .dtype = dt } }, .{ "R", .{ .int = ops.shape(fold_q)[1] } }, .{ "VOCAB", .{ .int = vocab } },
    });
}

/// `markov_rnn.metal`: the step's RNN projection `[3 R]` f32.
pub fn markovRnn(g: *Graph, rnn: Array, rnn_bias: Array, state: Array, prev_rows: Array, rows: Array, newest: Array, token: Array, step: Array) !Array {
    const rank = @divExact(ops.shape(rnn)[0], 3);
    const o = try launch(g, &markov_rnn_kernel, &.{ rnn, rnn_bias, state, prev_rows, rows, newest, token, step }, 1, .{.{ .shape = &.{3 * rank}, .dtype = .float32 }}, 32 * 3 * rank, 256, &.{
        .{ "T", .{ .dtype = ops.dtype(rnn) } }, .{ "R", .{ .int = rank } }, .{ "H", .{ .int = ops.shape(rows)[2] } },
    });
    return o[0];
}

/// `markov_fold.metal`: each fold threadgroup's (max, argmax, sum of exp) over the step's `vocab` logits.
pub fn markovFold(g: *Graph, p: Array, fold: Array, fold_bias: Array, base: Array, step: Array, vocab: c_int, cap: Array) ![3]Array {
    const groups = @divTrunc(vocab + markov_tg * markov_cols - 1, markov_tg * markov_cols);
    return launch(g, &markov_fold_kernel, &.{ p, fold, fold_bias, base, step, cap }, 3, .{
        .{ .shape = &.{groups}, .dtype = .float32 }, .{ .shape = &.{groups}, .dtype = .uint32 }, .{ .shape = &.{groups}, .dtype = .float32 },
    }, groups * markov_tg, markov_tg, &.{
        .{ "T", .{ .dtype = ops.dtype(fold) } }, .{ "R", .{ .int = ops.shape(fold)[0] } }, .{ "TG", .{ .int = markov_tg } },
        .{ "VPT", .{ .int = markov_cols } },     .{ "VOCAB", .{ .int = vocab } },
    });
}

/// `markov_fold_q8.metal`: 8-bit group-64 quantized fold over the vocab (54.7 MB fits in SLC).
pub fn markovFoldQ8(g: *Graph, p: Array, fq: Array, fs: Array, fqb: Array, fold_bias: Array, base: Array, step: Array, vocab: c_int, cap: Array, dt: Dtype) ![3]Array {
    const groups = @divTrunc(vocab + markov_tg * markov_cols - 1, markov_tg * markov_cols);
    const rank = ops.shape(fq)[0];
    const gs = @divExact(rank, ops.shape(fs)[0]);
    const o = try launch(g, &markov_fold_q8_kernel, &.{ p, fq, fs, fqb, fold_bias, base, step, cap, step }, 5, .{
        .{ .shape = &.{groups}, .dtype = .float32 }, .{ .shape = &.{groups}, .dtype = .uint32 }, .{ .shape = &.{groups}, .dtype = .float32 }, unused, unused,
    }, groups * markov_tg, markov_tg, &.{
        .{ "T", .{ .dtype = dt } },          .{ "R", .{ .int = rank } },      .{ "GS", .{ .int = gs } }, .{ "TG", .{ .int = markov_tg } },
        .{ "VPT", .{ .int = markov_cols } }, .{ "VOCAB", .{ .int = vocab } }, .{ "LAW", .{ .int = 0 } },
    });
    return .{ o[0], o[1], o[2] };
}

/// `markov_fold_q8.metal` (`LAW=1`): 8-bit SLC fold + scaled logits `[1, vocab]` f32 + exact Gumbel-max partials.
pub fn markovFoldQ8Law(g: *Graph, p: Array, fq: Array, fs: Array, fqb: Array, fold_bias: Array, base: Array, step: Array, vocab: c_int, cap: Array, lparams: Array, dt: Dtype) ![5]Array {
    const groups = @divTrunc(vocab + markov_tg * markov_cols - 1, markov_tg * markov_cols);
    const rank = ops.shape(fq)[0];
    const gs = @divExact(rank, ops.shape(fs)[0]);
    return launch(g, &markov_fold_q8_kernel, &.{ p, fq, fs, fqb, fold_bias, base, step, cap, lparams }, 5, .{
        .{ .shape = &.{groups}, .dtype = .float32 },
        .{ .shape = &.{groups}, .dtype = .uint32 },
        .{ .shape = &.{groups}, .dtype = .float32 },
        .{ .shape = &.{groups}, .dtype = .float32 },
        .{ .shape = &.{ 1, vocab }, .dtype = .float32 },
    }, groups * markov_tg, markov_tg, &.{
        .{ "T", .{ .dtype = dt } },          .{ "R", .{ .int = rank } },      .{ "GS", .{ .int = gs } }, .{ "TG", .{ .int = markov_tg } },
        .{ "VPT", .{ .int = markov_cols } }, .{ "VOCAB", .{ .int = vocab } }, .{ "LAW", .{ .int = 1 } },
    });
}

/// `markov_pick.metal`: the step's token `[1]` int32, its probability `[1]` f32 and the next state `[1, 1, R]`.
pub fn markovPick(g: *Graph, part: [3]Array, p: Array, state: Array, cap: Array) ![3]Array {
    const rank = @divExact(ops.shape(p)[0], 3);
    return launch(g, &markov_pick_kernel, &.{ part[0], part[1], part[2], p, state, cap }, 3, .{
        .{ .shape = &.{1}, .dtype = .int32 }, .{ .shape = &.{1}, .dtype = .float32 }, .{ .shape = &.{ 1, 1, rank }, .dtype = ops.dtype(state) },
    }, 256, 256, &.{ .{ "T", .{ .dtype = ops.dtype(state) } }, .{ "R", .{ .int = rank } } });
}

fn foldBatchTile(b: c_int) struct { nb: c_int, vpt: c_int } {
    if (b <= 2) return .{ .nb = 2, .vpt = 4 };
    if (b <= 4) return .{ .nb = 4, .vpt = 4 };
    return .{ .nb = 8, .vpt = 2 };
}

/// `markov_fold_batch.metal`: batched fold over `B` lanes (`P [B, 3R]`, `BASE [B, steps, V]`).
pub fn markovFoldBatch(g: *Graph, p: Array, fold: Array, fold_bias: Array, base: Array, step: Array, vocab: c_int, cap: Array) ![3]Array {
    const b = ops.shape(p)[0];
    const tile = foldBatchTile(b);
    const groups = @divTrunc(vocab + markov_tg * tile.vpt - 1, markov_tg * tile.vpt);
    const bg = @divTrunc(b + tile.nb - 1, tile.nb);
    return launchGrid(g, &markov_fold_batch_kernel, &.{ p, fold, fold_bias, base, step, cap }, 3, .{
        .{ .shape = &.{ b, groups }, .dtype = .float32 },
        .{ .shape = &.{ b, groups }, .dtype = .uint32 },
        .{ .shape = &.{ b, groups }, .dtype = .float32 },
    }, .{ groups * markov_tg, bg, 1 }, .{ markov_tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(fold) } }, .{ "R", .{ .int = ops.shape(fold)[0] } }, .{ "TG", .{ .int = markov_tg } },
        .{ "VPT", .{ .int = tile.vpt } },        .{ "VOCAB", .{ .int = vocab } },          .{ "NB", .{ .int = tile.nb } },
        .{ "SG_OUT", .{ .int = 0 } },
    });
}

/// `markov_fold_batch.metal` (`SG_OUT = 1`): emits exact top-4 candidates per simdgroup (`groups * (TG/32) * 4` per lane)
/// so dense common-token BPE blocks retain competing candidates for top-K sampling.
pub fn markovFoldBatchSg(g: *Graph, p: Array, fold: Array, fold_bias: Array, base: Array, step: Array, vocab: c_int, cap: Array) ![3]Array {
    const b = ops.shape(p)[0];
    const tile = foldBatchTile(b);
    const groups = @divTrunc(vocab + markov_tg * tile.vpt - 1, markov_tg * tile.vpt);
    const nt = groups * @divExact(markov_tg, 32) * 4;
    const bg = @divTrunc(b + tile.nb - 1, tile.nb);
    return launchGrid(g, &markov_fold_batch_kernel, &.{ p, fold, fold_bias, base, step, cap }, 3, .{
        .{ .shape = &.{ b, nt }, .dtype = .float32 },
        .{ .shape = &.{ b, nt }, .dtype = .uint32 },
        unused,
    }, .{ groups * markov_tg, bg, 1 }, .{ markov_tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(fold) } }, .{ "R", .{ .int = ops.shape(fold)[0] } }, .{ "TG", .{ .int = markov_tg } },
        .{ "VPT", .{ .int = tile.vpt } },        .{ "VOCAB", .{ .int = vocab } },          .{ "NB", .{ .int = tile.nb } },
        .{ "SG_OUT", .{ .int = 1 } },
    });
}

/// `markov_pick_batch.metal`: batched pick over `B` lanes returning `{ token [B], confidence [B], state [B, 1, R] }`.
pub fn markovPickBatch(g: *Graph, part: [3]Array, p: Array, state: Array, cap: Array) ![3]Array {
    const b = ops.shape(state)[0];
    const rank = @divExact(ops.shape(p)[1], 3);
    return launchGrid(g, &markov_pick_batch_kernel, &.{ part[0], part[1], part[2], p, state, cap }, 3, .{
        .{ .shape = &.{b}, .dtype = .int32 }, .{ .shape = &.{b}, .dtype = .float32 }, .{ .shape = &.{ b, 1, rank }, .dtype = ops.dtype(state) },
    }, .{ 256, b, 1 }, .{ 256, 1, 1 }, &.{ .{ "T", .{ .dtype = ops.dtype(state) } }, .{ "R", .{ .int = rank } } });
}

/// Top-K sparse proposal width for GPU-sampled bundled drafter rounds.
pub const markov_sample_k: c_int = 16;

pub const MarkovSampledStep = struct {
    token: Array,
    cands: Array,
    probs: Array,
    draw: Array,
    state: Array,
};

/// `markov_pick_sample.metal`: top-K sparse proposal (with matching `lparams` `{ temp, top_k, top_p, min_p }` filter) +
/// draw + RNN state update over `B` lanes.
pub fn markovPickSample(g: *Graph, pm: Array, pi: Array, p: Array, state: Array, cap: Array, lparams: Array, seeds: Array, step: Array, k: c_int) !MarkovSampledStep {
    const b = ops.shape(state)[0];
    const rank = @divExact(ops.shape(p)[1], 3);
    const o = try launchGrid(g, &markov_pick_sample_kernel, &.{ pm, pi, p, state, cap, lparams, seeds, step }, 5, .{
        .{ .shape = &.{b}, .dtype = .int32 },
        .{ .shape = &.{ b, k }, .dtype = .int32 },
        .{ .shape = &.{ b, k }, .dtype = .float32 },
        .{ .shape = &.{b}, .dtype = .uint8 },
        .{ .shape = &.{ b, 1, rank }, .dtype = ops.dtype(state) },
    }, .{ 256, b, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(state) } }, .{ "R", .{ .int = rank } }, .{ "K", .{ .int = k } },
    });
    return .{ .token = o[0], .cands = o[1], .probs = o[2], .draw = o[3], .state = o[4] };
}

/// Batched Markov step for `B` lanes: reads `fold` once per 8 lanes. `state` `[B, 1, R]`, `rows` `[B, steps, H]`,
/// `newest` `[B, 1, H]`, `tokens` `[B]` int32, `base` `[B, steps, V]` f32; returns `{ token [B], confidence [B], state [B, 1, R] }`.
pub fn markovStepBatch(g: *Graph, rnn: Array, rnn_bias: Array, state: Array, prev_rows: Array, rows: Array, newest: Array, tokens: Array, fold: Array, fold_bias: Array, base: Array, at: c_int, vocab: c_int, softcap: f32) !MarkovStep {
    const b = ops.shape(state)[0];
    const rank = @divExact(ops.shape(rnn)[0], 3);
    const step = try g.fromSlice(i32, &.{at}, &.{1});
    const cap = try g.fromSlice(f32, &.{softcap}, &.{1});
    const p = (try launchGrid(g, &markov_rnn_kernel, &.{ rnn, rnn_bias, state, prev_rows, rows, newest, tokens, step }, 1, .{.{ .shape = &.{ b, 3 * rank }, .dtype = .float32 }}, .{ 32 * 3 * rank, b, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(rnn) } }, .{ "R", .{ .int = rank } }, .{ "H", .{ .int = ops.shape(rows)[2] } },
    }))[0];
    const part = try markovFoldBatch(g, p, fold, fold_bias, base, step, vocab, cap);
    const o = try markovPickBatch(g, part, p, state, cap);
    return .{ .token = o[0], .confidence = o[1], .state = o[2] };
}

/// Batched sampled Markov step for `B` lanes: shares one `fold` read per tile and emits a top-K sparse proposal for
/// `sampleAndAcceptTree` (`K = markov_sample_k`, `lparams` `[B, 4]` `{ temp, top_k, top_p, min_p }`).
pub fn markovStepBatchSampled(g: *Graph, rnn: Array, rnn_bias: Array, state: Array, prev_rows: Array, rows: Array, newest: Array, tokens: Array, fold: Array, fold_bias: Array, base: Array, at: c_int, vocab: c_int, cap: Array, lparams: Array, seeds: Array) !MarkovSampledStep {
    const b = ops.shape(state)[0];
    const rank = @divExact(ops.shape(rnn)[0], 3);
    const step = try g.fromSlice(i32, &.{at}, &.{1});
    const p = (try launchGrid(g, &markov_rnn_kernel, &.{ rnn, rnn_bias, state, prev_rows, rows, newest, tokens, step }, 1, .{.{ .shape = &.{ b, 3 * rank }, .dtype = .float32 }}, .{ 32 * 3 * rank, b, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(rnn) } }, .{ "R", .{ .int = rank } }, .{ "H", .{ .int = ops.shape(rows)[2] } },
    }))[0];
    const part = try markovFoldBatchSg(g, p, fold, fold_bias, base, step, vocab, cap);
    return markovPickSample(g, part[0], part[1], p, state, cap, lparams, seeds, step, markov_sample_k);
}

/// `markov_pick_rnn.metal`: fused pick of step `at - 1` + RNN projection of step `at` in one launch.
pub fn markovPickRnn(g: *Graph, part: [3]Array, p: Array, state: Array, cap: Array, rnn: Array, rnn_bias: Array, prev_rows: Array, rows: Array, newest: Array, next_step: Array) ![4]Array {
    const rank = @divExact(ops.shape(p)[0], 3);
    const o = try launch(g, &markov_pick_rnn_kernel, &.{ part[0], part[1], part[2], part[0], p, state, cap, rnn, rnn_bias, prev_rows, rows, newest, next_step }, 5, .{
        .{ .shape = &.{1}, .dtype = .int32 },
        .{ .shape = &.{1}, .dtype = .float32 },
        .{ .shape = &.{ 1, 1, rank }, .dtype = ops.dtype(state) },
        .{ .shape = &.{3 * rank}, .dtype = .float32 },
        unused,
    }, 32 * 3 * rank, 256, &.{
        .{ "T", .{ .dtype = ops.dtype(state) } }, .{ "R", .{ .int = rank } },   .{ "H", .{ .int = ops.shape(rows)[2] } },
        .{ "LAW", .{ .int = 0 } },                .{ "DO_RNN", .{ .int = 1 } },
    });
    return .{ o[0], o[1], o[2], o[3] };
}

/// `markov_pick_rnn.metal` (`LAW=1`): reduces Gumbel-max pick + softmax LSE, optionally running next-step RNN (`do_rnn`).
pub fn markovPickRnnLaw(g: *Graph, part: [4]Array, p: Array, state: Array, cap: Array, rnn: Array, rnn_bias: Array, prev_rows: Array, rows: Array, newest: Array, next_step: Array, do_rnn: bool) ![5]Array {
    const rank = @divExact(ops.shape(p)[0], 3);
    return launch(g, &markov_pick_rnn_kernel, &.{ part[0], part[1], part[2], part[3], p, state, cap, rnn, rnn_bias, prev_rows, rows, newest, next_step }, 5, .{
        .{ .shape = &.{1}, .dtype = .int32 },
        .{ .shape = &.{1}, .dtype = .float32 },
        if (do_rnn) .{ .shape = &.{ 1, 1, rank }, .dtype = ops.dtype(state) } else unused,
        if (do_rnn) .{ .shape = &.{3 * rank}, .dtype = .float32 } else unused,
        .{ .shape = &.{1}, .dtype = .float32 },
    }, if (do_rnn) 32 * 3 * rank else 256, 256, &.{
        .{ "T", .{ .dtype = ops.dtype(state) } }, .{ "R", .{ .int = rank } },                      .{ "H", .{ .int = ops.shape(rows)[2] } },
        .{ "LAW", .{ .int = 1 } },                .{ "DO_RNN", .{ .int = @intFromBool(do_rnn) } },
    });
}

/// What a read of the rows takes: q `[1, H, S, hd]` (log-scaled on a global layer past the floor), the bias rows
/// `[1, S, H, R]` and the sinks `[1, S, H]` f32.
const ReadInputs = struct { q: Array, bias: Array, sinks: Array };

/// `readInputs` before the bias projection: q, the relative states as the projection reads them (log-scaled on a
/// global layer past the floor) and the sinks.
const ReadStates = struct { q: Array, states: Array, sinks: Array };

fn readStates(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, offset: c_int) !ReadStates {
    const dt = ops.dtype(q_rows);
    const s = ops.shape(q_rows)[1];
    var q = try g.transpose(q_rows, &.{ 0, 2, 1, 3 });
    var states = rel_states;
    if (L.global and offset + s > @as(c_int, @intCast(cfg.log_n_floor))) {
        // As the reference: q and the relative states times each row's factor, rounded, before the bias projection.
        const tau = try g.adopt(try rel.inklingLogScaleTau(g.s, offset, s, cfg.log_n_floor, cfg.log_alpha));
        q = try g.astype(try g.mul(try g.astype(q, .float32), tau), dt);
        states = try g.astype(try g.mul(try g.astype(states, .float32), try g.reshape(tau, &.{ 1, s, 1, 1 })), dt);
    }
    return .{ .q = q, .states = states, .sinks = try g.contiguous(try g.astype(sinks, .float32)) };
}

fn readInputs(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, offset: c_int) !ReadInputs {
    const r = try readStates(g, L, cfg, q_rows, rel_states, sinks, offset);
    return .{ .q = r.q, .bias = try g.matmul(r.states, try g.astype(L.rel_proj, ops.dtype(q_rows))), .sinks = r.sinks };
}


/// Rows from which a read behind a cache splits over the keys (`splitRead`): below it MLX's attention under a mask is
/// as fast; up to `split_rows`, the kernel's one 8-row fragment.
pub const split_from = 4;
pub const split_rows = 8;
/// Keys a threadgroup of the split read takes.
const split_keys = 128;
/// The most rows a verify's read splits, a fragment at a time.
pub const open_rows = 16;

/// `gated(relative(..))` for a few half-exact rows (bf16, f16): the keys split over threadgroups that each read a K/V
/// tile once for every query head of its KV head, then the splits combined under the output gate `gate_sigmoid`
/// `[S * H * hd]` f32: `[1, S, H * hd]`. `k`, `v` hold every key (`split_from` to `split_rows` rows at their last), or
/// with `own` (a verify's keys and values `[1, Hkv, S, hd]`, which its cache does not hold) the keys before the
/// rows': 2 to `open_rows` rows, read in place, `split_rows` a launch. Null where it does not serve the read.
pub fn splitRead(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, k: Array, v: Array, own: ?[2]Array, offset: c_int, gate_sigmoid: Array) !?Array {
    const dt = ops.dtype(q_rows);
    const s = ops.shape(q_rows)[1];
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const group = @divTrunc(heads, kv_heads);
    if (own) |o| {
        if (s < 2 or s > open_rows or ops.dtype(o[0]) != dt or ops.dtype(o[1]) != dt) return null;
    } else if (s < split_from or s > split_rows) return null;
    if ((dt != .bfloat16 and dt != .float16) or ops.dtype(k) != dt or ops.dtype(v) != dt) return null;
    if (@rem(hd, 8) != 0 or @rem(heads, kv_heads) != 0 or 32 * group > sure_threads) return null;
    const in = try readInputs(g, L, cfg, q_rows, rel_states, sinks, offset);
    const window: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
    var outs: [open_rows / split_rows]Array = undefined;
    var n: usize = 0;
    var r0: c_int = 0;
    while (r0 < s) : (r0 += split_rows) {
        const r1 = @min(s, r0 + split_rows);
        // A fragment's rows see no key past their last: its read ends there.
        const mine: ?[2]Array = if (own) |o| .{ try g.sliceAxis(o[0], 2, 0, r1), try g.sliceAxis(o[1], 2, 0, r1) } else null;
        const parts = try splitParts(g, try g.sliceAxis(in.q, 2, r0, r1), k, v, mine, try g.sliceAxis(in.bias, 1, r0, r1), try g.sliceAxis(in.sinks, 1, r0, r1), window);
        outs[n] = try splitJoin(g, parts, try g.sliceAxis(gate_sigmoid, 0, r0 * heads * hd, r1 * heads * hd), r1 - r0, dt);
        n += 1;
    }
    return if (n == 1) outs[0] else try g.concat(outs[0..n], 1);
}

/// `relsplit.metal` over q `[1, H, S, hd]`, the keys and values `[1, Hkv, ., hd]` (`k`, `v`, then `own`'s behind
/// them), the bias rows `[1, S, H, R]` and the sinks `[1, S, H]` f32, the rows at the last S keys: each split's
/// unnormalised sums `[splits, S * H, hd]` and (max, sum) `[splits, S * H, 2]`, f32.
pub fn splitParts(g: *Graph, q: Array, k: Array, v: Array, own: ?[2]Array, bias: Array, sinks: Array, window: c_int) ![2]Array {
    const heads = ops.shape(q)[1];
    const s = ops.shape(q)[2];
    const hd = ops.shape(q)[3];
    const kv_heads = ops.shape(k)[1];
    const cached = ops.shape(k)[2];
    const keys = cached + if (own) |o| ops.shape(o[0])[2] else 0;
    const group = @divTrunc(heads, kv_heads);
    // The first row's oldest visible key: a split before it would read nothing.
    const first: c_int = if (window > 0) @max(0, keys - s - window + 1) else 0;
    const kps = splitKps(keys - first, 1);
    const splits: c_int = @max(@as(c_int, 1), @divTrunc(keys - first + kps - 1, kps));
    const kb, const vb = own orelse .{ k, v };
    return launchGrid(g, &relsplit_kernel, &.{ q, k, v, kb, vb, bias, sinks, try g.fromSlice(i32, &.{ s, keys, first, cached, kps }, &.{5}), try g.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32) }, 2, .{
        .{ .shape = &.{ splits, s * heads, hd }, .dtype = .float32 },
        .{ .shape = &.{ splits, s * heads, 2 }, .dtype = .float32 },
    }, .{ splits * 32 * group, kv_heads, 1 }, .{ 32 * group, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(q) } },     .{ "D", .{ .int = hd } },
        .{ "HQ", .{ .int = heads } },             .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = ops.shape(bias)[3] } }, .{ "WINDOW", .{ .int = window } },
    });
}

/// `relcomb.metal`: the splits `parts` of `s` rows joined, normalised and times the output gate, `[1, S, H * hd]`
/// in `dt`.
pub fn splitJoin(g: *Graph, parts: [2]Array, gate_sigmoid: Array, s: c_int, dt: Dtype) !Array {
    const rows = ops.shape(parts[0])[1];
    const hd = ops.shape(parts[0])[2];
    const gate_f32 = if (ops.dtype(gate_sigmoid) == .float32) gate_sigmoid else try g.astype(gate_sigmoid, .float32);
    const o = try launchGrid(g, &relcomb_kernel, &.{ parts[0], parts[1], gate_f32 }, 1, .{.{ .shape = &.{ 1, s, @divExact(rows, s) * hd }, .dtype = dt }}, .{ 128, rows, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "D", .{ .int = hd } },
    });
    return o[0];
}

/// Lanes one launch of `relsplit_nax.metal` reads: 4 dense (K, V per lane) or 2 quantized (6 packed KV buffers per lane,
/// 30 buffers <= 31).
pub const nax_lanes = 4;
pub const nax_quant_lanes = 2;

/// Keys per split for long-context attention: saturates wide GPUs up to 128 splits solo (bounded per-launch partial
/// memory across multi-lane batches so `splits * here <= 128`).
pub fn splitKps(most: c_int, here: usize) c_int {
    const max_splits: c_int = if (here == 1 and most >= 65536) 40 else @max(@as(c_int, 16), @divTrunc(@as(c_int, 128), @as(c_int, @intCast(here))));
    const base: c_int = if (most <= 1040) 64 else if (most <= 4096) 128 else if (most <= 16384) 256 else 512;
    const floor_kps: c_int = @divTrunc(@divTrunc(most + max_splits - 1, max_splits) + 31, 32) * 32;
    return @max(base, floor_kps);
}

/// Keys per split with layer-type overrides and `BK`-aligned stepping: SPLIT_KPS_SLIDE on a sliding layer (1040 keys or
/// fewer), SPLIT_KPS_GLOBAL on a global one (past 4096 keys), on the running read's keys (`registry.Fwd.keys`, which
/// `splitReadNaxImpl` narrows to `most`). A launch over 4 lanes or more (`here`) takes SPLIT_KPS_SLIDE_CONC where
/// SPLIT_KPS_SLIDE is unset, and SPLIT_KPS_GLOBAL_CONC ahead of SPLIT_KPS_GLOBAL. With none, at `bk` 32 it equals
/// `splitKps`.
pub fn splitKpsFor(most: c_int, here: usize, bk: c_int) c_int {
    const step: c_int = if (bk == 64) 64 else 32;
    const max_splits: c_int = if (here == 1 and most >= 65536) 40 else @max(@as(c_int, 16), @divTrunc(@as(c_int, 128), @as(c_int, @intCast(here))));
    var base: c_int = if (most <= 1040) 64 else if (most <= 4096) 128 else if (most <= 16384) 256 else 512;
    const wide = here >= 4;
    if (registry.take(.SPLIT_KPS_SLIDE)) |ov| {
        base = ov.v;
    } else if (if (wide) registry.take(.SPLIT_KPS_SLIDE_CONC) else null) |ov| {
        base = ov.v;
    } else if (if (wide) registry.take(.SPLIT_KPS_GLOBAL_CONC) else null) |ov| {
        base = ov.v;
    } else if (registry.take(.SPLIT_KPS_GLOBAL)) |ov| {
        base = ov.v;
    }
    const floor_kps: c_int = @divTrunc(@divTrunc(most + max_splits - 1, max_splits) + step - 1, step) * step;
    const chosen = @max(base, floor_kps);
    return @divTrunc(chosen + step - 1, step) * step;
}

/// Tree metadata for a tree-structured verify forward: `parent` `[NSLOT, RPS]` int32 (per-row parent within slot,
/// -1 for root) and `meta` `[NSLOT * RPS, 2]` int32 (`{ depth, ancestors_mask }` per row).
pub const TreeCtx = struct { parent: Array, meta: Array };

/// `relsplit_nax.metal`: single-pass 2..16-row NAX split-K relative attention (no Q transpose, no tau ops, no sink
/// cast, no second pass for 9..16 rows, direct gated output when `splits == 1`). Null where NAX does not serve it.
pub fn splitReadNax(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, k: Array, v: Array, own: ?[2]Array, offset: c_int, gate_sigmoid: Array) !?Array {
    return splitReadNaxLanesTree(g, L, cfg, q_rows, rel_states, sinks, &.{k}, &.{v}, own, &.{offset}, gate_sigmoid, ops.shape(q_rows)[1], null);
}

/// `splitReadNax` for a verify of several slots: slot `i`'s `s` rows are rows `i * s` on of `q_rows` `[1, N * s, H, hd]`,
/// `rel_states`, `sinks`, `gate_sigmoid` and of `own`, the slots' keys and values stacked `[1, Hkv, N * s, hd]`; they read
/// the slot's cache `ks[i]`, `vs[i]` (the whole view: the kernel finds a sliding window's start) from position `offsets[i]`.
/// `[1, N * s, H * hd]`; null where the kernel does not serve the read.
pub fn splitReadNaxLanes(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, ks: []const Array, vs: []const Array, own: ?[2]Array, offsets: []const c_int, gate_sigmoid: Array, s: c_int) !?Array {
    return splitReadNaxLanesTree(g, L, cfg, q_rows, rel_states, sinks, ks, vs, own, offsets, gate_sigmoid, s, null);
}

pub fn splitReadNaxLanesTree(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, ks: []const Array, vs: []const Array, own: ?[2]Array, offsets: []const c_int, gate_sigmoid: Array, s: c_int, tree_meta: ?Array) !?Array {
    return splitReadNaxImpl(g, L, cfg, null, q_rows, rel_states, sinks, .{ .dense = .{ .ks = ks, .vs = vs } }, own, offsets, gate_sigmoid, s, tree_meta);
}

/// Quantized dispatch count of `relsplit_nax.metal` (test seam).
pub var split_nax_quant_calls: usize = 0;

/// `relsplit_nax.metal` (`BITS = 4|8`): 2..16-row NAX split-K relative attention reading affine-quantized cached KV
/// triples in place (up to 2 lanes per launch), with dense `own` verify keys and optional tree masks. Null where
/// ineligible (dense views, `packed_reads == false`, non-NAX GPU, unsupported width).
pub fn splitReadNaxQuantLanesTree(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, views: []const abi.KvView, own: ?[2]Array, offsets: []const c_int, gate_sigmoid: Array, s: c_int, tree_meta: ?Array) !?Array {
    return splitReadNaxImpl(g, L, cfg, null, q_rows, rel_states, sinks, .{ .quant = views }, own, offsets, gate_sigmoid, s, tree_meta);
}

const NaxKvSource = union(enum) {
    /// `caps[i]`: lane `i`'s buffer capacity on axis 2 (0 = unknown), which the 8-lane kernels check its strides against.
    dense: struct { ks: []const Array, vs: []const Array, caps: ?[]const u32 = null },
    quant: []const abi.KvView,
};

/// Whether `x` is evaluated and row-contiguous: MLX reports a lazy slice view's logical strides until it is evaluated,
/// so only an evaluated array's strides are its buffer's.
pub fn isEvalRowContiguous(x: Array) bool {
    var ready = false;
    if (mlx._mlx_array_is_available(&ready, x) != 0 or !ready) return false;
    return isRowContiguous(x);
}

/// Why the 8-lane read does not take a read (RELSPLIT_OPT 5 and 6).
const EightWhy = enum { quant, lanes, unevaluated, layout, strides, caps, gate };

fn refuseEight(lv: anytype, why: EightWhy) void {
    switch (why) {
        .quant => lv.refused("the 8-lane read needs a dense KV cache"),
        .lanes => lv.refused("the 8-lane read takes 5 to 8 lanes"),
        .unevaluated => lv.refused("the 8-lane read needs each lane's KV view evaluated (its buffer strides)"),
        .layout => lv.refused("the 8-lane read needs [1, H, T, D] KV views"),
        .strides => lv.refused("the 8-lane read needs K and V in one unit-stride layout"),
        .caps => lv.refused("the 8-lane read's lane strides disagree with its cache's capacity"),
        .gate => lv.refused("the 8-lane tuned read needs an f32 gate"),
    }
}

/// The 8-lane read's per-lane strides (head, row) of `n` dense lanes, read from the evaluated views; the reason when
/// a lane cannot be read that way (null = every lane can).
fn eightLaneStrides(source: NaxKvSource, n: usize, hd: c_int, cached: []const c_int, h_stride: []i32, row_stride: []i32) ?EightWhy {
    const d = switch (source) {
        .dense => |x| x,
        .quant => return .quant,
    };
    if (n < 5 or n > 8) return .lanes;
    for (0..n) |i| {
        var k_ready = false;
        var v_ready = false;
        if (mlx._mlx_array_is_available(&k_ready, d.ks[i]) != 0 or !k_ready or
            mlx._mlx_array_is_available(&v_ready, d.vs[i]) != 0 or !v_ready)
            return .unevaluated;
        const k_sh = ops.shape(d.ks[i]);
        const v_sh = ops.shape(d.vs[i]);
        if (k_sh[0] != 1 or v_sh[0] != 1 or k_sh[3] != hd or v_sh[3] != hd) return .layout;
        const k_st = mlx.mlx_array_strides(d.ks[i]);
        const v_st = mlx.mlx_array_strides(d.vs[i]);
        if (k_st[3] != 1 or v_st[3] != 1 or k_st[1] != v_st[1] or k_st[2] != v_st[2] or k_st[1] == 0 or k_st[2] == 0 or
            k_st[1] > std.math.maxInt(i32) or k_st[2] > std.math.maxInt(i32))
            return .strides;
        if (d.caps) |caps| if (caps[i] > 0) {
            const cap = caps[i];
            const h_s = @as(u64, cap) * @as(u64, @intCast(hd));
            if (cap < @as(u32, @intCast(cached[i])) or k_st[1] != h_s or k_st[2] != @as(usize, @intCast(hd)))
                return .caps;
        };
        h_stride[i] = @intCast(k_st[1]);
        row_stride[i] = @intCast(k_st[2]);
    }
    return null;
}

/// The kernel a split read launches and its tiling, by RELSPLIT_OPT's requested value `rs_req` (0 = not requested),
/// the read's lanes `n`, rows `s`, query heads a KV head `group`, head width `hd` and KV bits, and two launch facts:
/// the 8-lane read takes the lanes (`eight_ok`), the gate is f32. One slot at 5 and 1..4 lanes at 5 and 6 pick what 0
/// and 1 pick, to the bit.
pub const RelsplitPick = struct {
    kern: enum { base, opt, opt_8l, gqa1_8l },
    bk: c_int,
    nr: c_int,
    tg_groups: c_int,
};

pub fn relsplitPick(rs_req: u32, n: usize, s: c_int, group: c_int, hd: c_int, bits: c_int, eight_ok: bool, gate_f32: bool) RelsplitPick {
    const rs_opt: u32 = if (rs_req == 5 and n == 1) 0 else rs_req;
    const geom = s >= 2 and s <= 8 and group * s <= 32 and hd <= 128 and @rem(hd, 8) == 0;
    const lanes8 = n > 4 and n <= 8 and bits == 0 and eight_ok;
    const kern: @FieldType(RelsplitPick, "kern") = if (rs_opt == 5 and lanes8 and geom)
        .gqa1_8l
    else if (rs_opt == 6 and lanes8 and gate_f32)
        .opt_8l
    else if (rs_opt != 0)
        .opt
    else
        .base;
    const packed_gqa = kern == .gqa1_8l;
    const nr: c_int = if (packed_gqa) (if (group * s <= 16) 1 else 2) else (if (s > 8) 2 else 1);
    return .{
        .kern = kern,
        .bk = if (kern == .opt and rs_opt == 2 and bits == 0) 64 else 32,
        .nr = nr,
        .tg_groups = if (packed_gqa) (if (nr > 1) @as(c_int, 2) else 1) else group,
    };
}

fn splitReadNaxImpl(g: *Graph, L: *const Layer, cfg: *const Config, consts: ?*const layers.Consts, q_rows: Array, rel_states: Array, sinks: Array, source: NaxKvSource, own: ?[2]Array, offsets: []const c_int, gate_sigmoid: Array, s: c_int, tree_meta: ?Array) !?Array {
    const nax = @import("mlx_serve").mlx_device.naxAvailable();
    if (!mlx.streamIsGpu(g.s) or !enabled() or (!nax and (source == .dense or own == null))) return null;
    const n: usize = switch (source) {
        .dense => |d| d.ks.len,
        .quant => |vs| vs.len,
    };
    if (n == 0 or n > max_slots) return null;
    const dt = ops.dtype(q_rows);
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const group = @divTrunc(heads, kv_heads);
    if (own) |o| {
        if (s < 2 or s > open_rows or ops.dtype(o[0]) != dt or ops.dtype(o[1]) != dt) return null;
    } else if (n != 1 or s < split_from or s > open_rows) return null;
    if ((dt != .bfloat16 and dt != .float16) or ops.dtype(sinks) != dt) return null;
    if (@rem(hd, 16) != 0 or @rem(heads, kv_heads) != 0 or 32 * group > sure_threads) return null;

    var bits: c_int = 0;
    var gs_c: c_int = 1;
    var s_dt: Dtype = dt;
    const window: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
    const own_rows: c_int = if (own != null) s else 0;
    var cached_arr: [max_slots]c_int = undefined;
    var keys: [max_slots]c_int = undefined;
    var first: [max_slots]c_int = undefined;
    var most: c_int = 0;

    switch (source) {
        .dense => |d| {
            for (d.ks, d.vs, 0..) |k, v, i| {
                if (ops.dtype(k) != dt or ops.dtype(v) != dt) return null;
                const cached = ops.shape(k)[2];
                // MLX binds small inputs (< 4 KB) in Metal `constant` address space, incompatible with `device` NAX tensors.
                if (!naxMinBytesOk(cached, kv_heads, hd) or !naxMinBytesOk(s, kv_heads, hd)) return null;
                cached_arr[i] = cached;
                keys[i] = cached + own_rows;
                first[i] = if (window > 0) @max(0, keys[i] - s - window + 1) else 0;
                most = @max(most, keys[i] - first[i]);
            }
        },
        .quant => |views| {
            if (2 * 32 * hd * 2 > 32768) return null;
            const b = views[0].bits;
            const gs = views[0].group_size;
            if ((b != 4 and b != 8) or (gs != 32 and gs != 64 and gs != 128)) return null;
            gs_c = @intCast(gs);
            if (@rem(hd, gs_c) != 0 or views[0].k_scales.ctx == null) return null;
            s_dt = ops.dtype(.{ .ctx = views[0].k_scales.ctx });
            if (!floating(s_dt)) return null;
            bits = @intCast(b);
            const li: c_int = @as(c_int, @intCast(n)) * s;
            if (!naxMinBytesOk(li, heads, hd) or (own != null and !naxMinBytesOk(li, kv_heads, hd))) return null;
            const q_w: c_int = @divExact(hd, @divExact(@as(c_int, 32), bits));
            const sc_w: c_int = @divExact(hd, gs_c);
            for (views, 0..) |v, i| {
                if (!v.packed_reads or v.bits != b or v.group_size != gs) return null;
                if (v.k_q.ctx == null or v.k_scales.ctx == null or v.k_biases.ctx == null or
                    v.v_q.ctx == null or v.v_scales.ctx == null or v.v_biases.ctx == null) return null;
                const kq: Array = .{ .ctx = v.k_q.ctx };
                const ks: Array = .{ .ctx = v.k_scales.ctx };
                const kb_: Array = .{ .ctx = v.k_biases.ctx };
                const vq: Array = .{ .ctx = v.v_q.ctx };
                const vs: Array = .{ .ctx = v.v_scales.ctx };
                const vb_: Array = .{ .ctx = v.v_biases.ctx };
                if (ops.dtype(kq) != .uint32 or ops.dtype(vq) != .uint32) return null;
                if (ops.dtype(ks) != s_dt or ops.dtype(kb_) != s_dt or ops.dtype(vs) != s_dt or ops.dtype(vb_) != s_dt) return null;
                const ksh = ops.shape(kq);
                const vsh = ops.shape(vq);
                const ssh = ops.shape(ks);
                if (ksh.len != 4 or vsh.len != 4 or ssh.len != 4) return null;
                if (ksh[1] != kv_heads or ksh[3] != q_w or vsh[1] != kv_heads or vsh[2] != ksh[2] or vsh[3] != q_w or ssh[2] != ksh[2] or ssh[3] != sc_w) return null;
                const cached = ksh[2];
                // MLX binds inputs with < 8 elements in `constant` address space; require `device` for all KV buffers.
                if (cached <= 0 or cached * kv_heads * sc_w < 8) return null;
                cached_arr[i] = cached;
                keys[i] = cached + own_rows;
                first[i] = if (window > 0) @max(0, keys[i] - s - window + 1) else 0;
                most = @max(most, keys[i] - first[i]);
            }
        },
    }

    if (ops.dtype(rel_states) != dt) return null;
    const rproj = try relProjTRaw(g, L);
    const r_len = ops.shape(rproj)[0];
    const d_rel = ops.shape(rproj)[1];
    // MLX binds inputs with < 8 elements in `constant` address space; fall back if `rproj` is smaller.
    if (r_len * d_rel < 8) return null;
    const rel_contig = try g.contiguous(rel_states);
    const kb, const vb = own orelse switch (source) {
        .dense => |d| .{ d.ks[0], d.vs[0] },
        .quant => .{ q_rows, q_rows },
    };
    const scale_bits: i32 = @bitCast(@as(f32, 1.0 / @sqrt(@as(f32, @floatFromInt(hd)))));
    const log_alpha_bits: i32 = @bitCast(cfg.log_alpha);
    const tmeta = tree_meta orelse (if (consts != null and consts.?.zero_tmeta.ctx != null) consts.?.zero_tmeta else try g.zeros(&.{ 1, 2 }, .int32));
    const lanes: usize = if (source == .quant) nax_quant_lanes else nax_lanes;
    // RELSPLIT_OPT (NAX): 1 the tuned kernel; 2 also BK 64 on a dense KV cache; 5 the 8-lane GQA-packed read at 5..8
    // lanes (a KV head's query heads and rows in one tile; the base kernel at one slot, 1 elsewhere); 6 the 8-lane
    // tuned read at 5..8 lanes (1 elsewhere). Where 5's or 6's own kernel does not take the read, the tuned kernel at
    // BK 32 serves, as 1, and the reason is recorded.
    const rs = if (nax) registry.take(.RELSPLIT_OPT) else null;
    const rs_req: u32 = if (rs) |x| x.u() else 0;
    const rs_opt: u32 = if (rs_req == 5 and n == 1) 0 else rs_req;
    if (rs_req == 5 and n == 1) rs.?.refused("5 reads one slot with the base kernel");
    if (rs_opt == 2 and bits != 0) rs.?.refused("2 serves BK 32 on a quantized KV cache (BK 64 needs a dense one)");
    var lane_h_stride: [max_slots]i32 = undefined;
    var lane_row_stride: [max_slots]i32 = undefined;
    const eight_why: ?EightWhy = if ((rs_opt == 5 or rs_opt == 6) and n > 4)
        eightLaneStrides(source, n, hd, cached_arr[0..n], &lane_h_stride, &lane_row_stride)
    else
        .lanes;
    const pick = relsplitPick(rs_req, n, s, group, hd, bits, eight_why == null, ops.dtype(gate_sigmoid) == .float32);
    const use_gqa1_8l = pick.kern == .gqa1_8l;
    const use_opt_8l = pick.kern == .opt_8l;
    const use_8l = use_gqa1_8l or use_opt_8l;
    if (rs) |lv| switch (rs_opt) {
        5 => if (n > 4 and !use_gqa1_8l) {
            if (eight_why) |why| refuseEight(lv, why) else lv.refused("5 above 4 lanes needs 2..8 rows, a KV head's query rows <= 32 and a head width <= 128 (a multiple of 8)");
        },
        6 => if (n > 4 and !use_opt_8l) refuseEight(lv, eight_why orelse .gate),
        else => {},
    };
    const bk_c: c_int = pick.bk;
    const use_rs_opt = pick.kern != .base;
    const kern = switch (pick.kern) {
        .opt => &relsplit_nax_opt_kernel,
        .opt_8l => &relsplit_nax_opt_8l_kernel,
        .gqa1_8l => &relsplit_nax_gqa1_8l_kernel,
        .base => if (nax) &relsplit_nax_kernel else &relsplit_lanes_kernel,
    };
    const nr_val = pick.nr;
    const tg_groups = pick.tg_groups;
    const targ_n: usize = if (use_rs_opt) 16 else if (nax) 14 else 15;
    var targs = [_]struct { [*:0]const u8, TArg }{
        .{ "T", .{ .dtype = dt } },                               .{ "ST", .{ .dtype = s_dt } },
        .{ "RPT", .{ .dtype = ops.dtype(rproj) } },                .{ "D", .{ .int = hd } },
        .{ "HQ", .{ .int = heads } },                              .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = r_len } },                               .{ "DREL", .{ .int = d_rel } },
        .{ "WINDOW", .{ .int = window } },                         .{ "GLOBAL", .{ .int = @intFromBool(L.global) } },
        .{ "DIRECT", .{ .int = 0 } },                              .{ "TREE", .{ .int = @intFromBool(tree_meta != null) } },
        .{ "BITS", .{ .int = bits } },                             .{ "GS", .{ .int = gs_c } },
        .{ "NR", .{ .int = nr_val } },                             .{ "BK", .{ .int = bk_c } },
    };
    // RELSPLIT_OPT 5 or 6 at 5..8 dense lanes: one launch reads every lane (explicit per-lane strides in `sizes`).
    if (use_8l) {
        // The split overrides' gates read the read's keys (the most any lane reads).
        var keys_fwd: registry.Fwd = undefined;
        const keys_prev = registry.current();
        if (keys_prev != null) {
            const most_keys: u32 = @intCast(@max(most, 0));
            keys_fwd = registry.narrow(.{ .keys = most_keys });
            _ = registry.enter(&keys_fwd);
        }
        defer registry.leave(keys_prev);
        const d_dense = source.dense;
        const kps = splitKpsFor(most, n, bk_c);
        const splits: c_int = @max(1, @divTrunc(most + kps - 1, kps));
        const direct = splits == 1;
        targs[10][1] = .{ .int = @intFromBool(direct) };
        const rows: c_int = @as(c_int, @intCast(n)) * s;
        var sizes85: [85]i32 = @splat(0);
        for (0..n) |i| {
            sizes85[i * 10 ..][0..9].* = .{ s, keys[i], first[i], cached_arr[i], offsets[i], @as(c_int, @intCast(i)) * s, @as(c_int, @intCast(i)) * s, lane_h_stride[i], lane_row_stride[i] };
        }
        sizes85[80] = kps;
        sizes85[81] = @intCast(cfg.log_n_floor);
        sizes85[82] = rows;
        sizes85[83] = scale_bits;
        sizes85[84] = log_alpha_bits;
        var in_k8: [8]Array = undefined;
        var in_v8: [8]Array = undefined;
        for (0..8) |z| {
            const idx = if (z < n) z else 0;
            in_k8[z] = d_dense.ks[idx];
            in_v8[z] = d_dense.vs[idx];
        }
        // The 8-lane kernels index these rows densely: each is copied unless MLX already holds it row-contiguous.
        const q_c = if (isEvalRowContiguous(q_rows)) q_rows else try g.contiguous(q_rows);
        const kb_c = if (isEvalRowContiguous(kb)) kb else try g.contiguous(kb);
        const vb_c = if (isEvalRowContiguous(vb)) vb else try g.contiguous(vb);
        const rproj_c = if (isEvalRowContiguous(rproj)) rproj else try g.contiguous(rproj);
        const sinks_c = if (isEvalRowContiguous(sinks)) sinks else try g.contiguous(sinks);
        const gate_c = if (isEvalRowContiguous(gate_sigmoid)) gate_sigmoid else try g.contiguous(gate_sigmoid);
        const tmeta_c = if (isEvalRowContiguous(tmeta)) tmeta else try g.contiguous(tmeta);
        const sizes_arr = if (registry.fixedOn(.CACHE_SPLIT_META)) blk_sm85: {
            if (active_split_meta) |smc| break :blk_sm85 try smc.getOrCreate85(g, L.global, &sizes85);
            break :blk_sm85 try g.fromSlice(i32, &sizes85, &.{85});
        } else try g.fromSlice(i32, &sizes85, &.{85});
        const o = try launchGrid(g, kern, &.{
            q_c,
            in_k8[0], in_k8[1], in_k8[2], in_k8[3], in_k8[4], in_k8[5], in_k8[6], in_k8[7],
            in_v8[0], in_v8[1], in_v8[2], in_v8[3], in_v8[4], in_v8[5], in_v8[6], in_v8[7],
            kb_c,     vb_c,     rel_contig, rproj_c,
            sinks_c,  gate_c,   tmeta_c,    sizes_arr,
        }, 3, .{
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, hd }, .dtype = .float32 },
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, 2 }, .dtype = .float32 },
            if (direct) .{ .shape = &.{ 1, rows, heads * hd }, .dtype = dt } else unused,
        }, .{ splits * 32 * tg_groups, kv_heads, @intCast(n) }, .{ 32 * tg_groups, 1, 1 }, targs[0..targ_n]);
        if (direct) return o[2];
        return try splitJoin(g, .{ o[0], o[1] }, gate_c, rows, dt);
    }
    const gate_f32 = if (ops.dtype(gate_sigmoid) == .float32) gate_sigmoid else try g.astype(gate_sigmoid, .float32);
    var outs: [max_slots / nax_quant_lanes]Array = undefined;
    var made: usize = 0;
    var from: usize = 0;
    while (from < n) : (from += lanes) {
        const here = @min(n - from, lanes);
        var batch_most: c_int = 0;
        for (from..from + here) |i| batch_most = @max(batch_most, keys[i] - first[i]);
        // The split overrides' gates read this batch's keys (the most any lane in the batch reads).
        var batch_fwd: registry.Fwd = undefined;
        const batch_prev = registry.current();
        if (batch_prev != null) {
            const batch_keys: u32 = @intCast(@max(batch_most, 0));
            batch_fwd = registry.narrow(.{ .keys = batch_keys });
            _ = registry.enter(&batch_fwd);
        }
        defer registry.leave(batch_prev);
        const kps = splitKpsFor(batch_most, here, bk_c);
        const splits: c_int = @max(1, @divTrunc(batch_most + kps - 1, kps));
        const direct = splits == 1;
        targs[10][1] = .{ .int = @intFromBool(direct) };
        const rows: c_int = @as(c_int, @intCast(here)) * s;
        var sizes: [37]i32 = @splat(0);
        for (0..here) |z| {
            const i = from + z;
            sizes[z * 8 ..][0..7].* = .{ s, keys[i], first[i], cached_arr[i], offsets[i], @as(c_int, @intCast(i)) * s, @as(c_int, @intCast(z)) * s };
        }
        sizes[32] = kps;
        sizes[33] = @intCast(cfg.log_n_floor);
        sizes[34] = rows;
        sizes[35] = scale_bits;
        sizes[36] = log_alpha_bits;

        var in_k: [4]Array = undefined;
        var in_v: [4]Array = undefined;
        var in_q: [4]Array = undefined;
        switch (source) {
            .dense => |d| {
                for (0..nax_lanes) |z| {
                    const i = from + (if (z < here) z else 0);
                    in_k[z] = d.ks[i];
                    in_v[z] = d.vs[i];
                    in_q[z] = d.ks[from];
                }
            },
            .quant => |views| {
                const v0 = views[from];
                const v1 = views[from + (if (here > 1) @as(usize, 1) else 0)];
                in_k = .{ .{ .ctx = v0.k_q.ctx }, .{ .ctx = v1.k_q.ctx }, .{ .ctx = v0.k_scales.ctx }, .{ .ctx = v1.k_scales.ctx } };
                in_v = .{ .{ .ctx = v0.v_q.ctx }, .{ .ctx = v1.v_q.ctx }, .{ .ctx = v0.k_biases.ctx }, .{ .ctx = v1.k_biases.ctx } };
                in_q = .{ .{ .ctx = v0.v_scales.ctx }, .{ .ctx = v1.v_scales.ctx }, .{ .ctx = v0.v_biases.ctx }, .{ .ctx = v1.v_biases.ctx } };
            },
        }

        const sizes_arr = if (registry.fixedOn(.CACHE_SPLIT_META)) blk_sm: {
            if (active_split_meta) |smc| break :blk_sm try smc.getOrCreateBatch(g, L.global, made, &sizes);
            break :blk_sm try g.fromSlice(i32, &sizes, &.{37});
        } else try g.fromSlice(i32, &sizes, &.{37});

        const o = try launchGrid(g, kern, &.{
            q_rows,
            in_k[0], in_k[1], in_k[2], in_k[3],
            in_v[0], in_v[1], in_v[2], in_v[3],
            in_q[0], in_q[1], in_q[2], in_q[3],
            kb,      vb,      rel_contig, rproj,
            sinks,   gate_f32, tmeta, sizes_arr,
        }, 3, .{
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, hd }, .dtype = .float32 },
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, 2 }, .dtype = .float32 },
            if (direct) .{ .shape = &.{ 1, rows, heads * hd }, .dtype = dt } else unused,
        }, .{ splits * 32 * tg_groups, kv_heads, @intCast(here) }, .{ 32 * tg_groups, 1, 1 }, targs[0..targ_n]);
        if (source == .quant) split_nax_quant_calls += 1;
        outs[made] = if (direct) o[2] else blk: {
            const lo: c_int = @as(c_int, @intCast(from)) * s * heads * hd;
            const gate_rows = if (here == n) gate_f32 else try g.sliceAxis(gate_f32, 0, lo, lo + rows * heads * hd);
            break :blk try splitJoin(g, .{ o[0], o[1] }, gate_rows, rows, dt);
        };
        made += 1;
    }
    return if (made == 1) outs[0] else try g.concat(outs[0..made], 1);
}

/// `relsplit_lanes.metal`: 2..16-row multi-lane relative attention on non-NAX GPUs (M3/M4), reading up to 4 slots and
/// 16 rows in one pass over each 16-key tile, with DIRECT gated output when `splits == 1` and optional tree masks.
pub fn splitReadLanesM4(g: *Graph, L: *const Layer, cfg: *const Config, q_rows: Array, rel_states: Array, sinks: Array, ks: []const Array, vs: []const Array, own: ?[2]Array, offsets: []const c_int, gate_sigmoid: Array, s: c_int, tree_meta: ?Array) !?Array {
    if (!mlx.streamIsGpu(g.s) or !enabled()) return null;
    const n = ks.len;
    const dt = ops.dtype(q_rows);
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const group = @divTrunc(heads, kv_heads);
    if (own) |o| {
        if (s < 2 or s > open_rows or ops.dtype(o[0]) != dt or ops.dtype(o[1]) != dt) return null;
    } else if (n != 1 or s < split_from or s > open_rows) return null;
    if (((dt != .bfloat16 and dt != .float16) and !(dt == .float32 and tree_meta != null)) or ops.dtype(sinks) != dt) return null;
    for (ks, vs) |k, v| if (ops.dtype(k) != dt or ops.dtype(v) != dt) return null;
    if (@rem(hd, 8) != 0 or @rem(heads, kv_heads) != 0 or 32 * group > sure_threads) return null;
    if (ops.dtype(rel_states) != dt) return null;

    const rproj = try relProjTRaw(g, L);
    const r_len = ops.shape(rproj)[0];
    const d_rel = ops.shape(rproj)[1];
    if (r_len * d_rel < 8) return null;
    const rel_contig = try g.contiguous(rel_states);
    const window: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
    const own_rows: c_int = if (own != null) s else 0;
    var keys: [max_slots]c_int = undefined;
    var first: [max_slots]c_int = undefined;
    var most: c_int = 0;
    for (ks, 0..) |k, i| {
        const cached = ops.shape(k)[2];
        keys[i] = cached + own_rows;
        first[i] = if (window > 0) @max(0, keys[i] - s - window + 1) else 0;
        most = @max(most, keys[i] - first[i]);
    }
    const kb, const vb = own orelse .{ ks[0], vs[0] };
    const scale_bits: i32 = @bitCast(@as(f32, 1.0 / @sqrt(@as(f32, @floatFromInt(hd)))));
    const log_alpha_bits: i32 = @bitCast(cfg.log_alpha);
    const tmeta = tree_meta orelse try g.zeros(&.{ 1, 2 }, .int32);
    const nr: c_int = if (s > 8) 2 else 1;
    var outs: [max_slots / nax_lanes]Array = undefined;
    var made: usize = 0;
    var from: usize = 0;
    while (from < n) : (from += nax_lanes) {
        const here: usize = @min(n - from, nax_lanes);
        const kps = splitKps(most, here);
        const splits: c_int = @max(1, @divTrunc(most + kps - 1, kps));
        const direct = splits == 1;
        const rows: c_int = @as(c_int, @intCast(here)) * s;
        var sizes: [37]i32 = @splat(0);
        var kin: [nax_lanes]Array = undefined;
        var vin: [nax_lanes]Array = undefined;
        for (0..nax_lanes) |z| {
            const i = from + (if (z < here) z else 0);
            kin[z] = ks[i];
            vin[z] = vs[i];
            if (z >= here) continue;
            sizes[z * 8 ..][0..7].* = .{ s, keys[i], first[i], ops.shape(ks[i])[2], offsets[i], @as(c_int, @intCast(i)) * s, @as(c_int, @intCast(z)) * s };
        }
        sizes[32] = kps;
        sizes[33] = @intCast(cfg.log_n_floor);
        sizes[34] = rows;
        sizes[35] = scale_bits;
        sizes[36] = log_alpha_bits;
        const gate_f32 = if (ops.dtype(gate_sigmoid) == .float32) gate_sigmoid else try g.astype(gate_sigmoid, .float32);
        const o = try launchGrid(g, &relsplit_lanes_kernel, &.{ q_rows, kin[0], kin[1], kin[2], kin[3], vin[0], vin[1], vin[2], vin[3], kin[0], kin[0], kin[0], kin[0], kb, vb, rel_contig, rproj, sinks, gate_f32, tmeta, try g.fromSlice(i32, &sizes, &.{37}) }, 3, .{
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, hd }, .dtype = .float32 },
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, 2 }, .dtype = .float32 },
            if (direct) .{ .shape = &.{ 1, rows, heads * hd }, .dtype = dt } else unused,
        }, .{ splits * 32 * group, kv_heads, @intCast(here) }, .{ 32 * group, 1, 1 }, &.{
            .{ "T", .{ .dtype = dt } },                               .{ "RPT", .{ .dtype = ops.dtype(rproj) } },
            .{ "D", .{ .int = hd } },                                 .{ "HQ", .{ .int = heads } },
            .{ "HKV", .{ .int = kv_heads } },                         .{ "R", .{ .int = r_len } },
            .{ "DREL", .{ .int = d_rel } },                           .{ "WINDOW", .{ .int = window } },
            .{ "GLOBAL", .{ .int = @intFromBool(L.global) } },        .{ "DIRECT", .{ .int = @intFromBool(direct) } },
            .{ "TREE", .{ .int = @intFromBool(tree_meta != null) } }, .{ "NR", .{ .int = nr } },
            .{ "ST", .{ .dtype = dt } },                              .{ "BITS", .{ .int = 0 } },
            .{ "GS", .{ .int = 1 } },
        });
        outs[made] = if (direct) o[2] else blk: {
            const lo: c_int = @as(c_int, @intCast(from)) * s * heads * hd;
            const gate_rows = if (here == n) gate_f32 else try g.sliceAxis(gate_f32, 0, lo, lo + rows * heads * hd);
            break :blk try splitJoin(g, .{ o[0], o[1] }, gate_rows, rows, dt);
        };
        made += 1;
    }
    return if (made == 1) outs[0] else try g.concat(outs[0..made], 1);
}

/// A few or a prompt's rows read behind the keys `k`, `v` (the rows at their last S), gated.
fn readRows(g: *Graph, L: *const Layer, cfg: *const Config, p: *const Prep, sinks: Array, k: Array, v: Array, offset: c_int, _: c_int) !Array {
    if (p.q_scale.ctx == null) {
        if (try splitReadNax(g, L, cfg, p.q, p.rel, sinks, k, v, null, offset, p.gate)) |o| return o;
        if (try splitRead(g, L, cfg, p.q, p.rel, sinks, k, v, null, offset, p.gate)) |o| return o;
    }
    return relativeWithQ8Opts(g, L, cfg, p.q, p.q_scale, p.rel, sinks, k, v, offset, false, p.gate, p.rel_tau_applied);
}

/// A draft verify's visit: its rows read the cache without appending and leave here, kept by `g`, what a commit
/// needs: their keys and values `[1, Hkv, S, hd]` and the conv windows `[1, K - 1 + S, .]` (the state before them,
/// then every row's conv inputs). When `tree` is set, the verify rows form a per-slot tree.
pub const Open = struct { g: *Graph, k: Array = .{}, v: Array = .{}, window: Array = .{}, st: Array = .{}, tree: ?TreeCtx = null };

/// Keeps each lane's accepted path of a verify of `paths.len` lanes, lane i on `c.caches[i]` (`paths[i]`: its row
/// indices, root 0 first; a chain's are 0, 1, ...): each visit's K/V rows appended to the lane's cache and its conv
/// state the window's last `KT - 1` rows along the path. A visit gathers every lane's rows in one take a source (a lone
/// chain's are views).
pub fn commitPaths(c: *block.Ctx, cfg: *const Config, opens: []const Open, paths: []const []const u32) !void {
    return commitPathsCollect(c, cfg, opens, paths, 0, null, null);
}

/// Variant of `commitPaths` that optionally collects unevaluated KV/conv update handles into `out_eval`
/// (`flush_mode`: 0=none, 1=kv+conv, 2=conv-only, 3=kv-only; `out_views` held until after `ops.asyncMany`).
pub fn commitGatherFewWithChain(g: *Graph, k: Array, v: Array, win: Array, kv_ids: Array, conv_ids: Array, is_chain: bool) ![3]Array {
    const k_sh = ops.shape(k);
    const hkv = k_sh[1];
    const hd = k_sh[3];
    const kept = ops.shape(kv_ids)[0];
    const n_slot = ops.shape(conv_ids)[0];
    const n_conv = ops.shape(conv_ids)[1];
    const sw = ops.shape(win)[2];
    const vec4 = @rem(hd, 4) == 0 and @rem(sw, 4) == 0;
    const total = if (vec4) hkv * kept * @divExact(hd, 4) + n_slot * n_conv * @divExact(sw, 4) else hkv * kept * hd + n_slot * n_conv * sw;
    const grid_x = @divTrunc(total + 255, 256) * 256;
    const dt = ops.dtype(k);
    const wt = ops.dtype(win);
    return launchGrid(g, &commit_gather_few_kernel, &.{ k, v, win, kv_ids, conv_ids }, 3, .{
        .{ .shape = &.{ 1, hkv, kept, hd }, .dtype = dt },
        .{ .shape = &.{ 1, hkv, kept, hd }, .dtype = dt },
        if (n_conv == 0) unused else .{ .shape = &.{ n_slot, n_conv, sw }, .dtype = wt },
    }, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "WT", .{ .dtype = wt } },
        .{ "HKV", .{ .int = hkv } },
        .{ "HD", .{ .int = hd } },
        .{ "SW", .{ .int = sw } },
        .{ "CHAIN", .{ .int = @intFromBool(is_chain) } },
        .{ "VEC4", .{ .int = @intFromBool(vec4) } },
    });
}

pub fn commitGatherFew(g: *Graph, k: Array, v: Array, win: Array, kv_ids: Array, conv_ids: Array) ![3]Array {
    return commitGatherFewWithChain(g, k, v, win, kv_ids, conv_ids, false);
}

pub fn commitGatherFewSplitWithChain(g: *Graph, k: Array, v: Array, st: Array, win: Array, kv_ids: Array, conv_ids: Array, is_chain: bool) ![3]Array {
    const k_sh = ops.shape(k);
    const hkv = k_sh[1];
    const hd = k_sh[3];
    const kept = ops.shape(kv_ids)[0];
    const n_slot = ops.shape(conv_ids)[0];
    const n_conv = ops.shape(conv_ids)[1];
    const sw = ops.shape(win)[2];
    const vec4 = @rem(hd, 4) == 0 and @rem(sw, 4) == 0;
    const total = if (vec4) hkv * kept * @divExact(hd, 4) + n_slot * n_conv * @divExact(sw, 4) else hkv * kept * hd + n_slot * n_conv * sw;
    const grid_x = @divTrunc(total + 255, 256) * 256;
    const dt = ops.dtype(k);
    const wt = ops.dtype(win);
    return launchGrid(g, &commit_gather_few_split_kernel, &.{ k, v, st, win, kv_ids, conv_ids }, 3, .{
        .{ .shape = &.{ 1, hkv, kept, hd }, .dtype = dt },
        .{ .shape = &.{ 1, hkv, kept, hd }, .dtype = dt },
        if (n_conv == 0) unused else .{ .shape = &.{ n_slot, n_conv, sw }, .dtype = wt },
    }, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "WT", .{ .dtype = wt } },
        .{ "HKV", .{ .int = hkv } },
        .{ "HD", .{ .int = hd } },
        .{ "SW", .{ .int = sw } },
        .{ "CHAIN", .{ .int = @intFromBool(is_chain) } },
        .{ "VEC4", .{ .int = @intFromBool(vec4) } },
    });
}

pub fn commitPathsCollect(
    c: *block.Ctx,
    cfg: *const Config,
    opens: []const Open,
    paths: []const []const u32,
    flush_mode: u8,
    out_eval: ?*std.ArrayList(Array),
    out_views: ?*std.ArrayList(abi.KvView),
) !void {
    const gpa_c = std.heap.c_allocator;
    const flush_kv = (flush_mode == 1 or flush_mode == 3) and out_eval != null and out_views != null;
    const flush_conv = (flush_mode == 1 or flush_mode == 2) and out_eval != null;
    const n = paths.len;
    const kt: usize = @intCast(cfg.sconv_kernel);
    const per: usize = @intCast(@divExact(ops.shape(opens[0].k)[2], @as(c_int, @intCast(n))));
    var kv_idx: [max_slots * abi.max_round_tokens]i32 = undefined;
    var conv_idx: [max_slots * (config.max_sconv_kernel - 1)]i32 = undefined;
    var from: [max_slots]c_int = undefined;
    var rows: usize = 0;
    var chains = true;
    if (n > max_slots or kt < 1 or n * (kt - 1) > conv_idx.len) return error.Inkling2DraftRound;
    for (paths, 0..) |path, i| {
        if (rows + path.len > kv_idx.len) return error.Inkling2DraftRound;
        from[i] = @intCast(rows);
        for (path, 0..) |r, k| {
            kv_idx[rows + k] = @intCast(i * per + r);
            chains = chains and r == k;
        }
        rows += path.len;
        for (0..kt - 1) |j| {
            const at = path.len + j;
            conv_idx[i * (kt - 1) + j] = @intCast(if (at < kt - 1) at else kt - 1 + path[at - (kt - 1)]);
        }
    }
    // COMMIT_FUSE (a drafter's commit): 1 gathers a tree's kept rows in one launch, 2 also a chain's. COMMIT_FUSE_CONC
    // (with it): one launch gathers every lane's kept rows and conv rows at 2..8 lanes (the same copies).
    const cf = registry.take(.COMMIT_FUSE);
    const cf_mode: u32 = if (cf) |x| x.u() else 0;
    const conc = if (n > 1 and n <= 8) registry.take(.COMMIT_FUSE_CONC) else null;
    const gpu_ok = rows > 0 and kt > 1 and mlx.streamIsGpu(c.g.s) and enabled();
    if (conc) |x| if (!gpu_ok) x.refused("the fused gather needs kept rows, a conv window and the GPU");
    const use_conc_fuse = conc != null and gpu_ok;
    if (chains and !use_conc_fuse) for (0..n) |i| {
        from[i] = @intCast(i * per);
    };
    const kv_ids = if (chains and !use_conc_fuse) null else try c.g.fromSlice(i32, kv_idx[0..rows], &.{@intCast(rows)});
    const lone_kept: c_int = @intCast(paths[0].len);
    const n_conv_i: c_int = @intCast(kt - 1);
    const chain_gather = cf_mode >= 2 and chains and n == 1 and rows > 0 and @as(usize, @intCast(lone_kept)) < per and kt > 1 and mlx.streamIsGpu(c.g.s) and enabled();
    const use_commit_fuse = (cf_mode >= 1 and !chains and n == 1 and gpu_ok) or use_conc_fuse;
    if (cf) |x| if (!chain_gather and !use_commit_fuse) x.refused("no fused gather serves this commit (several lanes, a chain kept whole, or a chain under 1)");
    var any_split_short = false;
    if (chain_gather and lone_kept < n_conv_i) {
        for (opens) |*o| {
            if (o.st.ctx != null) {
                any_split_short = true;
                break;
            }
        }
    }
    const conv_ids = if (use_commit_fuse)
        try c.g.fromSlice(i32, conv_idx[0 .. n * (kt - 1)], &.{ @intCast(n), n_conv_i, 1 })
    else if (chain_gather and any_split_short)
        try c.g.zeros(&.{ 1, n_conv_i, 1 }, .int32)
    else if (chains and n == 1)
        Array{}
    else
        try c.g.fromSlice(i32, conv_idx[0 .. n * (kt - 1)], &.{ @intCast(n), n_conv_i, 1 });
    const conv_ids_zero = if (chain_gather) try c.g.zeros(&.{ 1, 0, 1 }, .int32) else Array{};
    const kv_ids_arg = if (kv_ids) |ids| ids else if (chain_gather) try c.g.zeros(&.{lone_kept}, .int32) else Array{};
    for (opens, 0..) |*o, v| {
        c.layer = @intCast(v);
        const global = cfg.global[cfg.visit(@intCast(v)).layer];
        const has_split_st = o.st.ctx != null;
        const can_slice_conv_chain = chains and n == 1 and (!has_split_st or lone_kept >= n_conv_i);
        const need_split_gather = has_split_st and !can_slice_conv_chain;
        const n_i: c_int = @intCast(n);
        const fused: ?[3]Array = if ((use_commit_fuse or chain_gather) and ops.dtype(o.k) == ops.dtype(o.v) and ops.shape(o.k)[0] == 1 and ops.shape(o.v)[0] == 1 and ops.shape(o.window)[0] == n_i and (!need_split_gather or ops.shape(o.st)[0] == n_i))
            (if (need_split_gather)
                try commitGatherFewSplitWithChain(c.g, o.k, o.v, o.st, o.window, kv_ids_arg, conv_ids, chain_gather)
            else
                try commitGatherFewWithChain(c.g, o.k, o.v, o.window, kv_ids_arg, if (chain_gather) conv_ids_zero else conv_ids, chain_gather))
        else
            null;
        if (fused == null and (use_commit_fuse or chain_gather)) {
            if (cf) |x| x.refused("an open's K, V or window is not one batch row a lane");
            if (conc) |x| x.refused("an open's K, V or window is not one batch row a lane");
        }
        const ks = if (fused) |f| f[0] else if (kv_ids) |ids| try c.g.take(o.k, ids, 2) else o.k;
        const vs = if (fused) |f| f[1] else if (kv_ids) |ids| try c.g.take(o.v, ids, 2) else o.v;
        for (paths, c.caches, from[0..n]) |path, cache, at| {
            const kept: c_int = @intCast(path.len);
            const k_lane = if ((fused != null and n == 1) or (kv_ids != null and n == 1) or (chains and n == 1 and @as(usize, @intCast(kept)) == per)) ks else try c.g.sliceAxis(ks, 2, at, at + kept);
            const v_lane = if ((fused != null and n == 1) or (kv_ids != null and n == 1) or (chains and n == 1 and @as(usize, @intCast(kept)) == per)) vs else try c.g.sliceAxis(vs, 2, at, at + kept);
            var view = try layers.appendKv(c, cache, global, cfg, k_lane, v_lane, 0);
            if (flush_kv) {
                var handed_off = false;
                errdefer if (!handed_off) kv.release(c, &view);
                if (view.bits != 0 and view.k_q.ctx != null) {
                    inline for (.{ view.k_q, view.k_scales, view.k_biases, view.v_q, view.v_scales, view.v_biases }) |ka| {
                        if (ka.ctx != null) try out_eval.?.append(gpa_c, .{ .ctx = ka.ctx });
                    }
                } else {
                    if (view.k.ctx != null) try out_eval.?.append(gpa_c, .{ .ctx = view.k.ctx });
                    if (view.v.ctx != null) try out_eval.?.append(gpa_c, .{ .ctx = view.v.ctx });
                }
                try out_views.?.append(gpa_c, view);
                handed_off = true;
            } else {
                kv.release(c, &view);
            }
        }
        const lone: c_int = @intCast(paths[0].len);
        const conv_st = if (fused != null and !(chain_gather and can_slice_conv_chain))
            fused.?[2]
        else if (has_split_st and chains and n == 1 and lone >= n_conv_i)
            try c.g.sliceAxis(o.window, 1, lone - n_conv_i, lone)
        else blk_cw: {
            const full_win = if (has_split_st) try c.g.concat(&.{ o.st, o.window }, 1) else o.window;
            break :blk_cw if (chains and n == 1)
                try c.g.sliceAxis(full_win, 1, lone, lone + n_conv_i)
            else
                try c.g.takeAlong(full_win, conv_ids, 1);
        };
        try slot_state.put(c, .conv, conv_st);
        if (flush_conv) try out_eval.?.append(gpa_c, conv_st);
    }
}

/// `layers.attend`: appends the visit's k and v, reads under the bias and the `sinks`, gates. An `open` verify reads
/// the cache's rows with its own behind them and appends nothing.
/// `raw`: the read is returned without its output gate, which one row's `oGated` folds into the output projection and a
/// prompt chunk's `pf_int8.gatedRows` into its int8 quantization.
fn attend(c: *block.Ctx, L: *const Layer, cfg: *const Config, consts: ?*const layers.Consts, p: *const Prep, sinks: Array, open: ?*Open, raw: bool) !Array {
    const g = c.g;
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const s = c.rows;
    const offset: c_int = @intCast(c.offset());
    const span: u32 = if (L.global) 0 else cfg.sliding_window;
    if (open) |o| {
        if (s < 2) return error.Inkling2DraftVerify;
        o.k = try o.g.keep(p.k);
        o.v = try o.g.keep(p.v);
        return attendOpen(c, L, cfg, consts, p, sinks, if (o.tree) |t| t.meta else null);
    }
    const prof_opt = active_prof;
    const t_app0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const keep_raw: u32 = if (span > 0) band.view(span, hd, offset + s, s).span else 0;
    const ring_use = if (span > 0) layers.slidingRingFor(cfg, s) else 0;
    const keep_cap: u32 = if (span > 0 and ring_use > 0) ring_use + @as(u32, @intCast(s)) else keep_raw;
    const keep_kv: u32 = if (span > 0 and s >= 64 and keep_raw > 0) @min(keep_cap, ((keep_raw + 31) / 32) * 32) else keep_raw;
    // SLIDE_SUB_CAP (a sliding layer's prompt chunk of 2048 rows or more, its ring in use): the chunk's keys appended
    // to the ring in sub-chunks, each its own launch's rows.
    if (registry.take(.SLIDE_SUB_CAP)) |sc| sub: {
        const sub_cap: u32 = sc.u();
        if (!raw) {
            sc.refused("the read is gated here (no int8 output projection takes it raw)");
            break :sub;
        }
        var prev_opt: ?abi.KvView = if (offset > 0) try kv.view(c, c.cache(), c.layer) else null;
        defer if (prev_opt) |*pv| kv.release(c, pv);
        const dense_prev_ok = if (offset == 0) true else blk_dp: {
            const pv = prev_opt.?;
            break :blk_dp pv.bits == 0 and pv.k_q.ctx == null and pv.v_q.ctx == null and pv.k.ctx != null and pv.v.ctx != null;
        };
        if (!dense_prev_ok) {
            sc.refused("the cached sliding keys are quantized");
            break :sub;
        }
        {
            var k_attn = p.k;
            var v_attn = p.v;
            if (offset > 0) {
                const prev_dv = kv.dense(prev_opt.?);
                const prev_len = ops.shape(prev_dv.k)[2];
                const want_prev: c_int = @max(@as(c_int, @intCast(span)), @as(c_int, @intCast(keep_kv)) - s);
                const need_prev = @min(prev_len, want_prev);
                const pk_tail = if (need_prev == prev_len) prev_dv.k else try g.sliceAxis(prev_dv.k, 2, prev_len - need_prev, prev_len);
                const pv_tail = if (need_prev == prev_len) prev_dv.v else try g.sliceAxis(prev_dv.v, 2, prev_len - need_prev, prev_len);
                k_attn = try g.concat(&.{ pk_tail, p.k }, 2);
                v_attn = try g.concat(&.{ pv_tail, p.v }, 2);
            }
            const sub_max: c_int = @max(@as(c_int, 512), @as(c_int, @intCast(sub_cap)) - @as(c_int, @intCast(ring_use + 64)));
            var pos: c_int = 0;
            while (pos < s) {
                const step: c_int = if (offset == 0 and pos == 0) @min(s, @as(c_int, @intCast(sub_cap))) else @min(s - pos, sub_max);
                const ks = if (pos == 0 and step == s) p.k else try g.sliceAxis(p.k, 2, pos, pos + step);
                const vs = if (pos == 0 and step == s) p.v else try g.sliceAxis(p.v, 2, pos, pos + step);
                const step_u: u32 = @intCast(step);
                const want_final_ring: u32 = if (cfg.ring > step_u) cfg.ring - step_u else ring_use;
                const max_ring: u32 = if (sub_cap > step_u) sub_cap - step_u else ring_use;
                const eff_ring: u32 = if (pos + step >= s) @max(ring_use, @min(want_final_ring, max_ring)) else ring_use;
                var sub_fwd: registry.Fwd = undefined;
                const sub_prev = registry.current();
                if (sub_prev != null) {
                    sub_fwd = registry.narrow(.{ .rows = step_u });
                    _ = registry.enter(&sub_fwd);
                }
                defer registry.leave(sub_prev);
                var sv = try kv.appendSliding(c, c.cache(), ks, vs, 1, cfg.sliding_window, eff_ring);
                if (pos + step >= s) if (prof_opt) |prof| {
                    const dv_p = kv.dense(sv);
                    ForwardProfile.syncEval(&.{ dv_p.k, dv_p.v });
                    prof.attend_slide_append_ns += ForwardProfile.nowNs() - t_app0;
                };
                kv.release(c, &sv);
                sc.served();
                pos += step;
            }
            return relativeWithQ8Opts(g, L, cfg, p.q, p.q_scale, p.rel, sinks, k_attn, v_attn, offset, false, null, p.rel_tau_applied);
        }
    }
    var view = try layers.appendKv(c, c.cache(), L.global, cfg, p.k, p.v, keep_kv);
    defer kv.release(c, &view);
    if (prof_opt) |prof| {
        const dv_p = kv.dense(view);
        ForwardProfile.syncEval(&.{ dv_p.k, dv_p.v, .{ .ctx = view.k_q.ctx }, .{ .ctx = view.v_q.ctx } });
        const dt_app = ForwardProfile.nowNs() - t_app0;
        if (L.global) prof.attend_global_append_ns += dt_app else prof.attend_slide_append_ns += dt_app;
    }
    if (s > 1) {
        const dv = kv.dense(view);
        const k_attn = dv.k;
        const v_attn = dv.v;
        // A prompt chunk's ungated read (`raw`, past every split read's rows) is gated in its int8 quantization.
        if (raw) {
            // RELNAX_KCACHE: a global layer's read of one slot may keep its int8 keys for the slot's next chunk.
            const kc_prev = relnax_q8.kcache_at;
            defer relnax_q8.kcache_at = kc_prev;
            relnax_q8.kcache_at = if (L.global and c.caches.len == 1 and c.cache() != null)
                .{ .cache = @intFromPtr(c.cache().?), .visit = c.layer }
            else
                null;
            return relativeWithQ8Opts(g, L, cfg, p.q, p.q_scale, p.rel, sinks, k_attn, v_attn, offset, false, null, p.rel_tau_applied);
        }
        if (p.q_scale.ctx == null) {
            if (try splitReadNaxImpl(g, L, cfg, consts, p.q, p.rel, sinks, .{ .quant = &.{view} }, null, &.{offset}, p.gate, s, null)) |o| return o;
        }
        return readRows(g, L, cfg, p, sinks, k_attn, v_attn, offset, s);
    }
    const dv = kv.dense(view);
    if (!raw and L.global and p.bias.ctx == null and p.rel.ctx != null and view.bits == 0 and slotsRuns(g, cfg, ops.dtype(p.q), &.{dv.k}, &.{dv.v})) {
        const dt = ops.dtype(p.q);
        const q = try g.reshape(p.q, &.{ 1, 1, heads, hd });
        var states = p.rel;
        if (offset + 1 > @as(c_int, @intCast(cfg.log_n_floor))) {
            const tau = layers.stepTau(cfg, offset + 1);
            if (tau != 1.0) states = try g.astype(try g.mulScalar(try g.astype(states, .float32), tau), dt);
        }
        const rel_proj = if (ops.dtype(L.rel_proj) == dt) L.rel_proj else try g.astype(L.rel_proj, dt);
        const bias = try g.matmul(states, rel_proj);
        const sink_rows = try g.contiguous(try g.astype(sinks, .float32));
        return slotsReadWithConsts(g, consts, q, &.{dv.k}, &.{dv.v}, bias, sink_rows, 0, p.gate);
    }
    if (p.bias.ctx == null or ops.shape(dv.k)[2] != ops.shape(p.bias)[3]) return error.Inkling2KvView;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const row_sinks = try g.reshape(sinks, &.{heads});
    const attn = (try layers.packedRead(g, view, p.q, p.bias, row_sinks, scale)) orelse try sdpaSinks(g, p.q, dv.k, dv.v, scale, "array", p.bias, row_sinks, false);
    return if (raw) attn else gated(g, attn, p.gate, 1);
}

/// An open verify's read: each slot's `c.rows` rows read its own cache where it lies, its own rows behind it.
fn attendOpen(c: *block.Ctx, L: *const Layer, cfg: *const Config, consts: ?*const layers.Consts, p: *const Prep, sinks: Array, tree_meta: ?Array) !Array {
    const g = c.g;
    const n = c.caches.len;
    const s = c.rows;
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const span: u32 = if (L.global) 0 else cfg.sliding_window;
    var views: [max_slots]abi.KvView = undefined;
    var made: usize = 0;
    defer for (views[0..made]) |*v| kv.release(c, v);
    var outs: [max_slots]Array = undefined;
    var whole_k: [max_slots]Array = undefined;
    var whole_v: [max_slots]Array = undefined;
    var whole_at: [max_slots]c_int = undefined;
    var whole_caps: [max_slots]u32 = undefined;
    for (c.caches, c.positions, 0..) |cache, position, i| {
        views[i] = try kv.view(c, cache, c.layer);
        made += 1;
        whole_at[i] = @intCast(position);
        whole_caps[i] = if (views[i].bits == 0 and !views[i].owned) views[i].capacity else 0;
    }
    // Quantized KV caches read packed triples in place on NAX without materializing dense K/V tensors.
    if (try splitReadNaxImpl(g, L, cfg, consts, p.q, p.rel, sinks, .{ .quant = views[0..n] }, .{ p.k, p.v }, whole_at[0..n], p.gate, s, tree_meta)) |read| return read;
    for (0..n) |i| {
        const dv = kv.dense(views[i]);
        whole_k[i] = dv.k;
        whole_v[i] = dv.v;
    }
    // The tensor unit reads every slot's block in a launch up to 4 slots wide (8 with RELSPLIT_OPT 5 or 6); non-NAX GPUs
    // use the 4-lane M4 kernel.
    if (try splitReadNaxImpl(g, L, cfg, consts, p.q, p.rel, sinks, .{ .dense = .{ .ks = whole_k[0..n], .vs = whole_v[0..n], .caps = whole_caps[0..n] } }, .{ p.k, p.v }, whole_at[0..n], p.gate, s, tree_meta)) |read| return read;
    if (try splitReadLanesM4(g, L, cfg, p.q, p.rel, sinks, whole_k[0..n], whole_v[0..n], .{ p.k, p.v }, whole_at[0..n], p.gate, s, tree_meta)) |read| return read;
    if (tree_meta != null) return error.Inkling2TreeAttend;
    for (c.positions, 0..) |position, i| {
        const keys = ops.shape(whole_k[i])[2];
        // A sliding layer's rows reach at most `window - 1` keys before the block.
        const from: c_int = if (span > 0) @max(0, keys - @as(c_int, @intCast(span - 1))) else 0;
        const cached = [2]Array{ try g.sliceAxis(whole_k[i], 2, from, keys), try g.sliceAxis(whole_v[i], 2, from, keys) };
        const offset: c_int = @intCast(position);
        // The slot's rows of the stacked projections.
        const at: c_int = @intCast(i * @as(usize, @intCast(s)));
        const solo = n == 1;
        const q = if (solo) p.q else try g.sliceAxis(p.q, 1, at, at + s);
        const rel_states = if (solo) p.rel else try g.sliceAxis(p.rel, 1, at, at + s);
        const sink_rows = if (solo) sinks else try g.sliceAxis(sinks, 1, at, at + s);
        const gate_rows = if (solo) p.gate else try g.sliceAxis(p.gate, 0, at * heads * hd, (at + s) * heads * hd);
        const own = [2]Array{ if (solo) p.k else try g.sliceAxis(p.k, 2, at, at + s), if (solo) p.v else try g.sliceAxis(p.v, 2, at, at + s) };
        // The cache is read where it lies; a read the split kernel does not serve joins the rows to a copy of it.
        outs[i] = if (try splitReadNax(g, L, cfg, q, rel_states, sink_rows, cached[0], cached[1], own, offset, gate_rows)) |read| read else if (try splitRead(g, L, cfg, q, rel_states, sink_rows, cached[0], cached[1], own, offset, gate_rows)) |read| read else blk: {
            const slot_p: Prep = .{ .q = q, .k = own[0], .v = own[1], .gate = gate_rows, .bias = p.bias, .rel = rel_states };
            break :blk try readRows(g, L, cfg, &slot_p, sink_rows, try g.concat(&.{ cached[0], own[0] }, 2), try g.concat(&.{ cached[1], own[1] }, 2), offset, s);
        };
    }
    return if (n == 1) outs[0] else g.concat(outs[0..n], 1);
}

/// A few rows' router logits `[S, E]` f32: `x` `[1, S, D]` f32/bf16/f16 over the router's rows `[E, D]`. MLX's GPU f32
/// matmul past one row is ~7x a row's latency and good to ~1e-3; its one-row path, and this, are exact.
pub fn routerRows(g: *Graph, x: Array, router: Array) !Array {
    const sh = ops.shape(router);
    const s = ops.shape(x)[1];
    const o = try launchGrid(g, &router_kernel, &.{ x, router }, 1, .{.{ .shape = &.{ s, sh[0] }, .dtype = .float32 }}, .{ 32 * sh[0], s, 1 }, .{ 32, 1, 1 }, &.{ .{ "D", .{ .int = sh[1] } }, .{ "E", .{ .int = sh[0] } } });
    return o[0];
}

/// The router's picks for the rows' logits `scores` `[S, E]` (or `[1, S, E]`) f32: the `k` experts of the largest
/// sigmoid plus `bias` `[E]`, by rank, `[1, S, k]` uint32, and their sigmoids over their sum times `scale` (`[1]`),
/// `[1, S, k]` f32.
pub fn topK(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int) ![2]Array {
    const sh = ops.shape(scores);
    const s = sh[sh.len - 2];
    const e = sh[sh.len - 1];
    if (registry.fixedOn(.TOPK_SIMD) and e == 128 and k >= 1 and k <= 32 and mlx.streamIsGpu(g.s)) {
        const sc2 = if (sh.len == 2) scores else try g.reshape(scores, &.{ s, e });
        return launchGrid(g, &topk_simd_kernel, &.{ sc2, bias, scale }, 2, .{
            .{ .shape = &.{ 1, s, k }, .dtype = .uint32 },
            .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
        }, .{ 32, @divTrunc(s + 3, 4) * 4, 1 }, .{ 32, 4, 1 }, &.{ .{ "E", .{ .int = e } }, .{ "K", .{ .int = k } } });
    }
    return launchGrid(g, &topk_kernel, &.{ scores, bias, scale }, 2, .{
        .{ .shape = &.{ 1, s, k }, .dtype = .uint32 },
        .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
    }, .{ e, s, 1 }, .{ e, 1, 1 }, &.{ .{ "E", .{ .int = e } }, .{ "K", .{ .int = k } } });
}

/// Batched slots at once (`batched_rows`, one row a slot).
pub const max_slots = 64;

/// Whether batched slots ride the kernels as rows, each a sequence of its own, on the stream `h` is on.
pub fn batches(g: *const Graph, w: *const Body, h: Array, slots: c_int) bool {
    if (slots > max_slots) return false;
    for (w.layers) |*L| if (!runs(g, L, &w.cfg, h)) return false;
    return true;
}

/// `attend` for batched slots: row i of the visit's q, k, v and relative states is slot i's, appended to its own
/// cache and read through its own view under its own bias and sink.
fn attendSlots(c: *block.Ctx, L: *const Layer, cfg: *const Config, consts: ?*const layers.Consts, p: *const Prep, sinks: Array) !Array {
    const g = c.g;
    const n = c.caches.len;
    const hd: c_int = @intCast(cfg.head_dim);
    const dt = ops.dtype(p.q);
    const span: u32 = if (L.global) 0 else cfg.sliding_window;
    var views: [max_slots]abi.KvView = undefined;
    var made: usize = 0;
    defer for (views[0..made]) |*v| kv.release(c, v);
    var ks: [max_slots]Array = undefined;
    var vs: [max_slots]Array = undefined;
    for (c.caches, c.positions, 0..) |cache, position, i| {
        const at: c_int = @intCast(i);
        const offset: c_int = @intCast(position);
        views[i] = try layers.appendKv(c, cache, L.global, cfg, try g.sliceAxis(p.k, 2, at, at + 1), try g.sliceAxis(p.v, 2, at, at + 1), if (span > 0) band.view(span, hd, offset + 1, 1).span else 0);
        made += 1;
        const dv = kv.dense(views[i]);
        ks[i] = dv.k;
        vs[i] = dv.v;
    }
    const use_slots = slotsRuns(g, cfg, dt, ks[0..n], vs[0..n]);
    var q = if (use_slots) p.q else try g.transpose(p.q, &.{ 0, 2, 1, 3 });
    var states = p.rel;
    if (L.global) {
        // As a one-row step: q and the relative states times the slot's factor, rounded, before the bias projection.
        var taus: [max_slots]f32 = undefined;
        var scaled = false;
        for (c.positions, taus[0..n]) |at, *t| {
            t.* = layers.stepTau(cfg, @as(c_int, @intCast(at)) + 1);
            scaled = scaled or t.* != 1.0;
        }
        if (scaled) {
            const rows: c_int = @intCast(n);
            const tau_s = try g.fromSlice(f32, taus[0..n], &.{ 1, rows, 1, 1 });
            const tau_q = if (use_slots) tau_s else try g.reshape(tau_s, &.{ 1, 1, rows, 1 });
            q = try g.astype(try g.mul(try g.astype(q, .float32), tau_q), dt);
            states = try g.astype(try g.mul(try g.astype(states, .float32), tau_s), dt);
        }
    }
    const rel_proj = if (ops.dtype(L.rel_proj) == dt) L.rel_proj else try g.astype(L.rel_proj, dt);
    const bias = try g.matmul(states, rel_proj);
    if (use_slots) {
        const sink_rows = try g.contiguous(try g.astype(sinks, .float32));
        return slotsReadWithConsts(g, consts, q, ks[0..n], vs[0..n], bias, sink_rows, @intCast(span), p.gate);
    }
    return slotsChain(g, q, ks[0..n], vs[0..n], bias, sinks, @intCast(span), p.gate);
}

/// The per-slot read `slotsRead` replaces: a mask launch and MLX's attention a slot, gated. `q` `[1, H, n, hd]`,
/// `sinks` `[1, n, H]` in the projections' dtype; the rest as `slotsRead`'s.
pub fn slotsChain(g: *Graph, q: Array, ks: []const Array, vs: []const Array, bias: Array, sinks: Array, window: c_int, gate_sigmoid: Array) !Array {
    const heads = ops.shape(q)[1];
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(ops.shape(q)[3])));
    const sink_rows = try g.contiguous(try g.astype(sinks, .float32));
    var outs: [max_slots]Array = undefined;
    for (ks, vs, 0..) |k, v, i| {
        const at: c_int = @intCast(i);
        const mask = try relMask(g, try g.sliceAxis(bias, 1, at, at + 1), sink_rows, ops.shape(k)[2], window, false);
        outs[i] = try sdpaSinks(g, try g.sliceAxis(q, 2, at, at + 1), k, v, scale, "array", mask, try g.reshape(try g.sliceAxis(sinks, 1, at, at + 1), &.{heads}), false);
    }
    return gated(g, try g.transpose(try g.concat(outs[0..ks.len], 2), &.{ 0, 2, 1, 3 }), gate_sigmoid, @intCast(ks.len));
}

/// Slots one launch of `relslots.metal` reads: each slot's K, V and K's strides take a buffer, and a kernel has 31.
pub const slots_per_read = 8;
/// Its keys a threadgroup and SIMD groups a threadgroup.
const slot_keys = 256;
const slot_groups = 8;

/// Whether `slotsRead` serves batched slots of `dt` on `g`'s stream: a float dtype the caches share, head widths of
/// whole 8-value chunks, the query heads a KV head in one threadgroup's memory.
pub fn slotsRuns(g: *const Graph, cfg: *const Config, dt: Dtype, ks: []const Array, vs: []const Array) bool {
    if (!mlx.streamIsGpu(g.s) or !enabled() or !floating(dt)) return false;
    const group = cfg.num_attention_heads / cfg.num_key_value_heads;
    if (cfg.head_dim % 8 != 0 or cfg.num_attention_heads % cfg.num_key_value_heads != 0 or group > slot_groups) return false;
    for (ks, vs) |k, v| if (ops.dtype(k) != dt or ops.dtype(v) != dt) return false;
    return true;
}

/// One row a slot read behind its own cache view (`ks[i]`, `vs[i]` `[1, Hkv, keys_i, hd]`, the row at its last key,
/// V laid out as K) under its bias rows `bias` `[1, n, H, R]` and sinks `[1, n, H]` f32, `q` `[1, n, H, hd]`
/// contiguous: `relslots.metal` for up to `slots_per_read` slots a launch, joined under the output gate by
/// `relcomb.metal`, `[1, n, H * hd]`.
pub fn slotsRead(g: *Graph, q: Array, ks: []const Array, vs: []const Array, bias: Array, sinks: Array, window: c_int, gate_sigmoid: Array) !Array {
    return slotsReadWithConsts(g, null, q, ks, vs, bias, sinks, window, gate_sigmoid);
}

fn slotsReadWithConsts(g: *Graph, consts: ?*const layers.Consts, q: Array, ks: []const Array, vs: []const Array, bias: Array, sinks: Array, window: c_int, gate_sigmoid: Array) !Array {
    const n = ks.len;
    const width = ops.shape(q)[2] * ops.shape(q)[3];
    var outs: [max_slots / slots_per_read]Array = undefined;
    var groups: usize = 0;
    var from: usize = 0;
    while (from < n) : (groups += 1) {
        const to = @min(n, from + slots_per_read);
        const whole = from == 0 and to == n;
        const lo: c_int = @intCast(from);
        const hi: c_int = @intCast(to);
        const qg = if (whole) q else try g.sliceAxis(q, 1, lo, hi);
        const bg = if (whole) bias else try g.sliceAxis(bias, 1, lo, hi);
        const sg = if (whole) sinks else try g.sliceAxis(sinks, 1, lo, hi);
        const gg = if (whole) gate_sigmoid else try g.sliceAxis(gate_sigmoid, 0, lo * width, hi * width);
        const part = try slotPartsWithConsts(g, consts, qg, ks[from..to], vs[from..to], bg, sg, window);
        outs[groups] = try splitJoin(g, part, gg, hi - lo, ops.dtype(q));
        from = to;
    }
    return if (groups == 1) outs[0] else g.concat(outs[0..groups], 1);
}

/// `relslots.metal` for up to `slots_per_read` slots: each split's unnormalised sums `[splits, n * H, hd]` and (max,
/// sum) `[splits, n * H, 2]`, f32, as `splitParts`'.
pub fn slotParts(g: *Graph, q: Array, ks: []const Array, vs: []const Array, bias: Array, sinks: Array, window: c_int) ![2]Array {
    return slotPartsWithConsts(g, null, q, ks, vs, bias, sinks, window);
}

fn slotPartsWithConsts(g: *Graph, consts: ?*const layers.Consts, q: Array, ks: []const Array, vs: []const Array, bias: Array, sinks: Array, window: c_int) ![2]Array {
    const ng: c_int = @intCast(ks.len);
    const heads = ops.shape(q)[2];
    const hd = ops.shape(q)[3];
    var inputs: [21]Array = undefined;
    inputs[0] = q;
    var keys: [slots_per_read + 1]i32 = undefined;
    var most_seen: c_int = 1;
    for (0..slots_per_read) |j| {
        // A launch binds every slot input; the slots past the group read the first one's, unused.
        const at = if (j < ks.len) j else 0;
        inputs[1 + j] = ks[at];
        inputs[1 + slots_per_read + j] = vs[at];
        if (j >= ks.len) continue;
        const len = ops.shape(ks[j])[2];
        keys[j] = len;
        const seen = if (window > 0) @min(len, window) else len;
        most_seen = @max(most_seen, seen);
    }
    const max_splits: c_int = @max(@as(c_int, 16), @divTrunc(@as(c_int, 128), ng));
    const kps: c_int = @max(@as(c_int, slot_keys), @divTrunc(@divTrunc(most_seen + max_splits - 1, max_splits) + 31, 32) * 32);
    const splits: c_int = @max(@as(c_int, 1), @divTrunc(most_seen + kps - 1, kps));
    keys[ks.len] = kps;
    inputs[17] = bias;
    inputs[18] = sinks;
    inputs[19] = try g.fromSlice(i32, keys[0 .. ks.len + 1], &.{ng + 1});
    inputs[20] = if (consts != null and consts.?.attn_scale.ctx != null) consts.?.attn_scale else try g.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32);
    return launchGrid(g, &relslots_kernel, &inputs, 2, .{
        .{ .shape = &.{ splits, ng * heads, hd }, .dtype = .float32 },
        .{ .shape = &.{ splits, ng * heads, 2 }, .dtype = .float32 },
    }, .{ splits * 32 * slot_groups, ops.shape(ks[0])[1], ng }, .{ 32 * slot_groups, 1, 1 }, &.{
        .{ "T", .{ .dtype = ops.dtype(q) } },        .{ "D", .{ .int = hd } },                 .{ "HQ", .{ .int = heads } },
        .{ "HKV", .{ .int = ops.shape(ks[0])[1] } }, .{ "R", .{ .int = ops.shape(bias)[3] } }, .{ "NS", .{ .int = ng } },
        .{ "NSG", .{ .int = slot_groups } },         .{ "WINDOW", .{ .int = window } },
    });
}

/// A visit between its attention and its experts: the MLP's input, the router's logits `[S, E]` f32, the f32 residual
/// the MLP's output joins, the block stack when the layer opened a block, and the output projection (the attention
/// conv's newest inputs).
/// `xq`, `xs`: the MLP input's int8 copy in 128-groups (`PF_INT8` level 2, a prompt chunk); null otherwise.
pub const Middle = struct { x: Array, scores: Array, residual: Array, blocks: ?Array, op: Array, xq: Array = .{}, xs: Array = .{} };

/// `layers.mid`: `attn` are the gated attention rows, `h` the visit's input stream, `normed` its unweighted norm,
/// `messages` `[4, S, D]` on a later loop pass.
/// `out_gate`: the output gate of a read `attend` left ungated, applied inside the output projection (one row) or the
/// int8 path's quantization (a prompt chunk).
pub fn mid(g: *Graph, L: *const Layer, w: *const Body, attn: Array, out_gate: ?Array, h: Array, normed: Array, blocks: ?Array, st: Array, messages: ?Array) !Middle {
    return midWith(g, L, w, attn, out_gate, h, normed, blocks, st, messages, null);
}

pub fn midWith(g: *Graph, L: *const Layer, w: *const Body, attn: Array, out_gate: ?Array, h: Array, normed: Array, blocks: ?Array, st: Array, messages: ?Array, parent: ?Array) !Middle {
    return midAt(g, .prompt, L, w, attn, out_gate, h, normed, blocks, st, messages, parent);
}

/// `midWith` for a forward of `load`.
pub fn midAt(g: *Graph, load: Load, L: *const Layer, w: *const Body, attn: Array, out_gate: ?Array, h: Array, normed: Array, blocks: ?Array, st: Array, messages: ?Array, parent: ?Array) !Middle {
    return midAtLayer(g, load, L, 0, w, attn, out_gate, h, normed, blocks, st, messages, parent, null);
}

/// A prompt chunk's router scores `[1, S, E]` f32 by TurboNAX's bf16 GEMM over the layer's bf16 router copy
/// (ROUTER_NAX, on the tune table's config), or a step's (STEP_ROUTER_NAX, on TurboNAX's small-M split-K config
/// `tune.router_small_m`); null where MLX's f32 matmul or the few-row router serves. The running forward's record
/// decides, not the `Load` argument.
pub fn routerBf16Nax(g: *Graph, _: Load, s: c_int, x: Array, L: *const Layer) !?Array {
    const rr = (try routerNax(g, s, x, L, true)) orelse return null;
    const y = try g.adopt(try turbonax.gemmWith(.bf16, rr.cfg, rr.x2, L.router_bf16, null, null, .float32, g.s));
    rr.lv.served();
    return try g.reshape(y, &.{ 1, s, ops.shape(L.router_bf16)[0] });
}

/// Whether STEP_ROUTER_NAX takes a step's router off the norm (the mid's wide router path): its value's rows and a bf16
/// router copy over bf16 rows; what it lacks is refused by name.
fn stepRouterWide(s: c_int, L: *const Layer, dt: Dtype) bool {
    const lv = registry.take(.STEP_ROUTER_NAX) orelse return false;
    if (s < @as(c_int, @intCast(lv.u()))) {
        lv.refused("a step of fewer rows than its value");
        return false;
    }
    if (L.router_bf16.ctx == null) {
        lv.refused("the layer has no bf16 router copy");
        return false;
    }
    if (dt != .bfloat16) {
        lv.refused("the router copy or the rows are not bf16");
        return false;
    }
    return true;
}

/// The router GEMM's lever: ROUTER_NAX on a prompt chunk, STEP_ROUTER_NAX on a step's rows.
const RouterLever = union(enum) {
    prompt: LeverOf(@TypeOf(registry.take(.ROUTER_NAX))),
    step: LeverOf(@TypeOf(registry.take(.STEP_ROUTER_NAX))),

    fn refused(l: RouterLever, comptime why: []const u8) void {
        switch (l) {
            inline else => |x| x.refused(why),
        }
    }

    fn served(l: RouterLever) void {
        switch (l) {
            inline else => |x| x.served(),
        }
    }
};

const RouterRows = struct { lv: RouterLever, x2: Array, cfg: turbonax.Config };

/// ROUTER_NAX on the rows `x` `[1, S, D]` (a prompt chunk past `packed_rows` on NAX), or STEP_ROUTER_NAX on a step's
/// rows (at least its value's, 16..128, over 2 slots or more): its handle, the config and the rows as the GEMM reads
/// them (`contig`: a contiguous copy), when the layer has a bf16 router copy, the rows are bf16 and TurboNAX's bf16
/// GEMM takes the shapes; what it lacks is refused by name. The one predicate for the router's GEMM and for the probe
/// that tells the mid kernel the f32 rows have no reader.
fn routerNax(g: *Graph, s: c_int, x: Array, L: *const Layer, contig: bool) !?RouterRows {
    const lv: RouterLever = if (registry.take(.ROUTER_NAX)) |p| .{ .prompt = p } else if (registry.take(.STEP_ROUTER_NAX)) |p| blk: {
        if (s < @as(c_int, @intCast(p.u()))) {
            p.refused("a step of fewer rows than its value");
            return null;
        }
        break :blk .{ .step = p };
    } else return null;
    if (L.router_bf16.ctx == null) {
        lv.refused("the layer has no bf16 router copy");
        return null;
    }
    if (ops.dtype(L.router_bf16) != .bfloat16 or ops.dtype(x) != .bfloat16) {
        lv.refused("the router copy or the rows are not bf16");
        return null;
    }
    const d = ops.shape(L.router_bf16)[1];
    const rows = try g.reshape(x, &.{ s, d });
    const x2 = if (contig) try g.contiguous(rows) else rows;
    const rcfg = switch (lv) {
        .prompt => turbonax.configFor(.bf16, s, ops.shape(L.router_bf16)[0], d),
        .step => turbonax.tune.router_small_m,
    };
    if (turbonax.refusal(.bf16, rcfg, x2, L.router_bf16, null, null, .float32) != null) {
        lv.refused("TurboNAX's bf16 GEMM refuses the router's shapes");
        return null;
    }
    return .{ .lv = lv, .x2 = x2, .cfg = rcfg };
}

/// The mid rows' inputs (`mid.metal`'s): { OP, ST, AW, HIN, NORMED, BLK, QY, PN, MSG3, PR, PARENT }, and the facts that
/// pick the kernel's variant. `xt` is X's dtype, `gt` BOTH's; `on` a later loop pass (MSG 1).
pub const MidIn = struct { ins: [11]Array, nb: c_int, bound: bool, tree: bool, xt: Dtype, gt: Dtype = .float32, on: bool = false, skip_both: bool = false };

/// The mid rows' one launcher: the family is `rowFamily(.mid, ..)` (the vec4 family where the conv state and the dtypes
/// take float4s; one that does not is refused by name), and `rq` (MSG 0) adds the int8 tail of the same kernel:
/// `[S, D]` int8, `[S]` f32; `rq.skip_x` drops X32. Outputs { RES, X, X32, M, BOTH }.
pub fn midRows(g: *Graph, cfg: *const Config, s: c_int, m: MidIn, rq: ?Rq) ![5]Array {
    const d: c_int = @intCast(cfg.hidden_size);
    const op = m.ins[0];
    const st = m.ins[1];
    const off: c_int = @intCast(2 * cfg.kvDim());
    const kt: c_int = @intCast(cfg.sconv_kernel);
    const t_dt = ops.dtype(op);
    const want_rq = rq != null and !m.on and @rem(d, 256) == 0;
    const res_out: Out = .{ .shape = &.{ 1, s, d }, .dtype = .float32 };
    const x_out: Out = .{ .shape = &.{ 1, s, d }, .dtype = m.xt };
    const xq_outs = [2]Out{ .{ .shape = &.{ s, d }, .dtype = .int8 }, .{ .shape = &.{s}, .dtype = .float32 } };
    // The vec4 mid kernel's own launch shapes: the conv state's widths and the stream dtypes.
    const vec4_ok = @rem(off, 4) == 0 and @rem(ops.shape(st)[2], 4) == 0 and ops.dtype(m.ins[3]) == t_dt and ops.dtype(m.ins[7]) == t_dt;
    if (rowFamily(.mid, d)) |v4| v4_mid: {
        if (!vec4_ok) {
            v4.lv.refused("the conv state's widths or the stream dtypes");
            break :v4_mid;
        }
        const tg_v4 = v4.tg;
        const bt_blk: Dtype = ops.dtype(m.ins[5]);
        const mt_in: Dtype = if (m.on) ops.dtype(m.ins[8]) else t_dt;
        const gt_v4: Dtype = if (m.skip_both) .float32 else m.gt;
        const gio = if (m.on) registry.take(.GATE_IO_BF16) else null;
        const gate_io_dt: Dtype = if (gio != null or m.skip_both) .bfloat16 else .float32;
        const targs_v4: TArgs = &.{
            .{ "T", .{ .dtype = t_dt } },                                .{ "XT", .{ .dtype = m.xt } },
            .{ "WT", .{ .dtype = ops.dtype(m.ins[2]) } },                .{ "GT", .{ .dtype = gt_v4 } },
            .{ "BT", .{ .dtype = bt_blk } },                             .{ "NT", .{ .dtype = ops.dtype(m.ins[4]) } },
            .{ "MT", .{ .dtype = mt_in } },                              .{ "AT", TArg.by(gio, .{ .dtype = gate_io_dt }) },
            .{ "TG", TArg.by(v4.lv, .{ .int = tg_v4 }) },                .{ "D", .{ .int = d } },
            .{ "KT", .{ .int = kt } },                                   .{ "OFF", .{ .int = off } },
            .{ "NB", .{ .int = m.nb } },                                 .{ "BOUND", .{ .int = @intFromBool(m.bound) } },
            .{ "MSG", .{ .int = @intFromBool(m.on) } },                  .{ "TREE", .{ .int = @intFromBool(m.tree) } },
            .{ "ONE_TG", .{ .int = 1 } },                                .{ "SKIP_BOTH", .{ .int = @intFromBool(m.skip_both) } },
            .{ "CACHE_NB", .{ .int = registry.fixed(.STREAM_CACHE_NB) } },
        };
        // The int8 tail of the same kernel (`mid_vec4_rq_kernel`, RQ 1).
        if (want_rq) tail: {
            const r = rq.?;
            const kern: *const Kernel = if (r.skip_x) &mid_vec4_rq_nox32_kernel else &mid_vec4_rq_kernel;
            const q = launchGrid(g, kern, &(m.ins ++ [_]Array{try pf_int8.signs(g, d, m.xt)}), 7, .{
                res_out, x_out, if (r.skip_x) unused else res_out, unused, unused, xq_outs[0], xq_outs[1],
            }, .{ tg_v4, s, 1 }, .{ tg_v4, 1, 1 }, targs_v4) catch |e| if (e == error.ThreadLimit) {
                r.refused("the pipeline refuses the vec4 mid kernel's int8 tail's threadgroup: the mid without it and the unfused quantize serve");
                break :tail;
            } else return e;
            r.out.* = .{ q[5], q[6] };
            return q[0..5].*;
        }
        return launchGrid(g, &mid_vec4_kernel, &m.ins, 5, .{
            res_out,
            if (m.on) unused else x_out,
            if (m.on) unused else res_out,
            if (m.on) .{ .shape = &.{ 1, s, d }, .dtype = gate_io_dt } else unused,
            if (m.on) .{ .shape = &.{ 1, s, if (m.skip_both) @as(c_int, 2) else 2 * d }, .dtype = gt_v4 } else unused,
        }, .{ tg_v4, s, 1 }, .{ tg_v4, 1, 1 }, targs_v4);
    }
    var allow_vst = true;
    var cap: u32 = stream_threads;
    while (true) {
        const sel = selectStreamTg(cfg.hidden_size, d, s, allow_vst, cap) orelse return error.ThreadLimit;
        const tg = sel.tg;
        const one = oneTg(d, tg);
        const targs: TArgs = &.{
            .{ "T", .{ .dtype = t_dt } },                 .{ "XT", .{ .dtype = m.xt } },
            .{ "WT", .{ .dtype = ops.dtype(m.ins[2]) } }, .{ "GT", .{ .dtype = m.gt } },
            .{ "TG", TArg.by(sel.vst, .{ .int = tg }) },  .{ "D", .{ .int = d } },
            .{ "KT", .{ .int = kt } },                    .{ "OFF", .{ .int = off } },
            .{ "NB", .{ .int = m.nb } },                  .{ "BOUND", .{ .int = @intFromBool(m.bound) } },
            .{ "MSG", .{ .int = @intFromBool(m.on) } },   .{ "TREE", .{ .int = @intFromBool(m.tree) } },
            .{ "ONE_TG", one.arg },
        };
        // The int8 tail of the same kernel (`mid_rq_kernel`): only where a row is one threadgroup.
        if (want_rq and one.on) tail: {
            const r = rq.?;
            const q = launchGrid(g, &mid_rq_kernel, &(m.ins ++ [_]Array{try pf_int8.signs(g, d, m.xt)}), 7, .{
                res_out, x_out, res_out, unused, unused, xq_outs[0], xq_outs[1],
            }, .{ tg, s, 1 }, .{ tg, 1, 1 }, targs) catch |e| if (e == error.ThreadLimit) {
                r.refused("the pipeline refuses the fused int8 mid kernel's threadgroup");
                break :tail;
            } else return e;
            r.out.* = .{ q[5], q[6] };
            return q[0..5].*;
        }
        return launchGrid(g, &mid_kernel, &m.ins, 5, .{
            res_out,
            if (m.on) unused else x_out,
            if (m.on) unused else res_out,
            if (m.on) .{ .shape = &.{ 1, s, d }, .dtype = .float32 } else unused,
            if (m.on) .{ .shape = &.{ 1, s, 2 * d }, .dtype = m.gt } else unused,
        }, .{ if (one.on) tg else d, s, 1 }, .{ tg, 1, 1 }, targs) catch |e| if (e == error.ThreadLimit) {
            if (sel.vst) |lv| {
                lv.refused("the pipeline refuses its threadgroup");
                allow_vst = false;
                continue;
            }
            cap = narrower(cap, cfg.hidden_size) orelse return e;
            continue;
        } else return e;
    }
}

/// `gate_inline`: GATE_INLINE's handle when `out_gate` is the raw gate projection (the prep skipped the gate).
fn midAtLayer(g: *Graph, load: Load, L: *const Layer, layer_idx: u32, w: *const Body, attn: Array, out_gate: ?Array, h: Array, normed: Array, blocks: ?Array, st: Array, messages: ?Array, parent: ?Array, gate_inline: pf_int8.GateInline) !Middle {
    const prof_opt = active_prof;
    const cfg = &w.cfg;
    const s = ops.shape(h)[1];
    const kt: c_int = @intCast(cfg.sconv_kernel);
    const t_o0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const op = if (out_gate) |gt| blk_g: {
        if (s == 1) break :blk_g try oGatedLayer(g, L, attn, gt);
        if (try pf_int8.gatedRowsOpts(g, load, L, attn, gt, gate_inline)) |y| break :blk_g y;
        if (try hint8_trunk.gatedRowsOpts(g, load, cfg, L, attn, gt, gate_inline)) |y| break :blk_g y;
        const sig_gt = if (gate_inline != null) try g.call(mlx.mlx_sigmoid, .{try g.astype(gt, .float32)}) else gt;
        break :blk_g try oRows(g, load, cfg, L, try gated(g, attn, sig_gt, s));
    } else try oRows(g, load, cfg, L, attn);
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{op});
        prof.o_proj_ns += ForwardProfile.nowNs() - t_o0;
    }
    const t_mid0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const dt = ops.dtype(attn);
    if (!floating(ops.dtype(op))) return error.Inkling2StepDtype;
    const gates: ?*const layers.Gates = if (messages != null) &(L.gates orelse return error.Inkling2NoMessageGate) else null;
    const gt: Dtype = if (gates) |x| ops.dtype(x.down) else .float32;
    const msg3: Array = if (messages) |m| try g.sliceAxis(m, 0, 3, 4) else h;
    const pr = if (w.consts.mid_pr.ctx != null) w.consts.mid_pr else try g.fromSlice(f32, &.{ 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1))), cfg.rms_norm_eps }, &.{2});
    const par = parent orelse (if (w.consts.zero_i32.ctx != null) w.consts.zero_i32 else try g.zeros(&.{1}, .int32));
    const on = gates != null;
    // PF_INT8 level 2 / native HINT8 RF: the MLP input's row kernel also writes its int8 copy (`midRows`, `normRows`).
    const rf_scratch = experts_i8.takesRfScratch(load, s, cfg, L, layer_idx, dt);
    const i8_in = experts_i8.takes(load, s, L, dt) or rf_scratch;
    // The vec4 mid kernel's own launch shapes: the conv state's widths and the stream dtypes.
    const v4_shapes = @rem(2 * cfg.kvDim(), 4) == 0 and @rem(ops.shape(st)[2], 4) == 0 and ops.dtype(h) == ops.dtype(op) and ops.dtype(L.post_norm) == ops.dtype(op);
    const no_both: ?NoBoth = if (gates) |gs| noBoth(g, cfg, gs.down, ops.dtype(msg3) == .bfloat16 and v4_shapes) else null;
    const use_no_both = no_both != null;
    var xq_pair: [2]Array = .{ .{}, .{} };
    const t_mk0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    // The router reads the bf16 rows by TurboNAX's GEMM (ROUTER_NAX), so the int8 tail leaves the f32 rows (X32)
    // unwritten.
    const skip_x32 = i8_in and !on and (try routerNax(g, s, h, L, false)) != null and registry.take(.SKIP_DEAD_WRITES) != null;
    const o = try midRows(g, cfg, s, .{
        .ins = .{ op, st, L.attn_conv, h, normed, blocks orelse h, L.mlp_query, L.post_norm, msg3, pr, par },
        .nb = if (blocks) |b| ops.shape(b)[2] else 0,
        .bound = L.boundary,
        .tree = parent != null,
        .xt = dt,
        .gt = gt,
        .on = on,
        .skip_both = on and use_no_both,
    }, if (i8_in and !on) .{ .out = &xq_pair, .copy = .experts, .skip_x = skip_x32 } else null);
    var xq = xq_pair[0];
    var xsc = xq_pair[1];
    if (prof_opt) |prof| {
        if (on) {
            ForwardProfile.syncEval(&.{ o[0], o[3], o[4] });
        } else {
            ForwardProfile.syncEval(&.{ o[0], o[1], o[2], xq, xsc });
        }
        prof.mid_kern_ns += ForwardProfile.nowNs() - t_mk0;
    }
    var x = o[1];
    // Wide forwards route through MLX's GEMM; few-row looped visits fuse the scalar router into `norm`.
    var scores: Array = .{};
    if (gates) |gs| {
        const t_mgd0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        // Wide: past the packed rows, or a step whose router STEP_ROUTER_NAX takes.
        const wide_router = s > packed_rows or (load == .step and stepRouterWide(s, L, dt));
        const state = if (no_both) |nb|
            try gateDownNaxSplitWith(g, o[3], msg3, gs.down, o[4], 3, nb.downTile(s)[0], nb.downTile(s)[1])
        else
            try gateDowns(g, o[4], gs, 3, 1);
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{state});
            prof.mid_gdown_ns += ForwardProfile.nowNs() - t_mgd0;
        }
        const eps = if (i8_in) (if (w.consts.eps.ctx != null) w.consts.eps else try g.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1})) else Array{};
        const t_mgm0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const mixed = try gateAt(g, load, gs, o[3], msg3, state, 3, 1);
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{mixed});
            prof.mid_gmm_ns += ForwardProfile.nowNs() - t_mgm0;
        }
        // The int8 experts' input (a prompt chunk past the packed rows: the wide router): the norm rows with their int8
        // tail where the family has one.
        if (if (i8_in) blk_mnm: {
            const t_mn0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            const res_mn = try experts_i8.normRows(g, load, cfg, eps, mixed, L.post_norm, dt);
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{ res_mn[0], res_mn[1], res_mn[2] });
                prof.mid_norm_ns += ForwardProfile.nowNs() - t_mn0;
            }
            break :blk_mnm @as(?[3]Array, res_mn);
        } else null) |twin| {
            x = twin[0];
            xq = twin[1];
            xsc = twin[2];
            const t_mr0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            scores = (try routerBf16Nax(g, load, s, x, L)) orelse try g.matmul(try g.astype(x, .float32), try g.transpose(L.router, &.{ 1, 0 }));
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{scores});
                prof.mid_router_ns += ForwardProfile.nowNs() - t_mr0;
            }
        } else {
            const t_mn0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            // A few rows' router rides the norm (ROUTER_BF16: on the bf16 router copy).
            const rt_bf16: RouterBf16 = if (wide_router) null else if (registry.take(.ROUTER_BF16)) |rb| blk: {
                if (L.router_bf16.ctx != null) break :blk rb;
                rb.refused("the layer has no bf16 router copy");
                break :blk null;
            } else null;
            const norm_rt: ?Array = if (wide_router) null else if (rt_bf16 != null) L.router_bf16 else L.router;
            const xs = try normWithConsts(g, cfg, &w.consts, mixed, @splat(L.post_norm), 1, dt, norm_rt, rt_bf16);
            x = xs[0];
            if (prof_opt) |prof| {
                if (wide_router) {
                    ForwardProfile.syncEval(&.{x});
                } else {
                    ForwardProfile.syncEval(&.{ x, xs[1] });
                }
                prof.mid_norm_ns += ForwardProfile.nowNs() - t_mn0;
            }
            const t_mr0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            scores = if (wide_router)
                ((try routerBf16Nax(g, load, s, x, L)) orelse try g.matmul(try g.astype(x, .float32), try g.transpose(L.router, &.{ 1, 0 })))
            else
                xs[1];
            if (prof_opt) |prof| if (wide_router) {
                ForwardProfile.syncEval(&.{scores});
                prof.mid_router_ns += ForwardProfile.nowNs() - t_mr0;
            };
        }
    } else {
        const t_mr0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        // A few rows: the few-row router, or TurboNAX's GEMM where STEP_ROUTER_NAX takes the step.
        scores = if (s > 1 and s <= packed_rows)
            ((if (load == .step) try routerBf16Nax(g, load, s, o[1], L) else null) orelse try routerRows(g, o[2], L.router))
        else
            (try routerBf16Nax(g, load, s, o[1], L)) orelse try g.matmul(o[2], try g.transpose(L.router, &.{ 1, 0 }));
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{scores});
            prof.mid_router_ns += ForwardProfile.nowNs() - t_mr0;
        }
    }
    var opened: ?Array = null;
    if (L.boundary) {
        const saved = try g.expandDims(normed, 2);
        opened = if (blocks) |stack| try g.concat(&.{ stack, saved }, 2) else saved;
    }
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{ x, if (scores.ctx != null) scores else x, o[0], xq, xsc, opened orelse o[0] });
        prof.mid_post_ns += ForwardProfile.nowNs() - t_mid0;
    }
    return .{ .x = x, .scores = scores, .residual = o[0], .blocks = opened, .op = op, .xq = xq, .xs = xsc };
}

/// The output projection of a read's gated rows: the int8 path's where it takes them.
fn oRows(g: *Graph, load: Load, cfg: *const Config, L: *const Layer, attn: Array) !Array {
    if (try pf_int8.rows(g, load, L, .o, attn)) |y| return y;
    if (try hint8_trunk.oRows(g, load, cfg, L, attn)) |y| return y;
    const raw = L.rawTrunk() orelse return error.Inkling2UnsupportedLayout;
    return layers.projectRows(g, &raw.o, attn);
}

/// A visit's output stream, its new conv state and the MLP's output rows (the conv input the state's last columns
/// hold; empty on a verify's rows).
pub const Tail = struct { h: Array, state: Array, xm: Array = .{} };

/// The picked experts' soft-capped SwiGLU `[N, 1, I]` in `gu`'s dtype: `gu` `[N, 1, 2 I]` holds each pick's gate
/// (even) and up (odd) rows, times `scale[sel]` when `scaled`; `caps` = { 1 / gate cap, gate cap, 1 / up cap, up cap }.
pub fn activation(g: *Graph, gu: Array, sel: Array, scale: Array, caps: Array, scaled: bool) !Array {
    const sh = ops.shape(gu);
    const inter = @divExact(sh[2], 2);
    const vec4 = @rem(inter, 256) == 0;
    const grid = if (vec4) sh[0] * @divExact(inter, 4) else sh[0] * inter;
    const o = try launch(g, &act_kernel, &.{ gu, sel, scale, caps }, 1, .{.{ .shape = &.{ sh[0], 1, inter }, .dtype = ops.dtype(gu) }}, grid, 64, &.{
        .{ "T", .{ .dtype = ops.dtype(gu) } }, .{ "SCALED", .{ .int = @intFromBool(scaled) } }, .{ "VEC4", .{ .int = @intFromBool(vec4) } },
    });
    return o[0];
}

/// A visit's output stream and MLP output `[1, S, D]`, each in `dn`'s dtype: the rows' `k` picks `dn` `[S * k, 1, D]`
/// (pair (row, pick) at `inverse[row * k + pick]`, of expert `sel` there) times `scale[sel]` when `scaled` and their
/// routing `weights` `[1, S, k]`, summed; then the MLP's short conv behind `st` with `taps`, and the residual.
pub fn pickSum(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool) ![2]Array {
    return pickSumWith(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, k, scaled, null);
}

pub fn pickSumTiledOptWithUnsort(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool, s_tile: c_int, xm_tail: bool, unsort: c_int) ![2]Array {
    const s = ops.shape(residual)[1];
    const d = ops.shape(residual)[2];
    const dt = ops.dtype(dn);
    const out: Out = .{ .shape = &.{ 1, s, d }, .dtype = dt };
    const xm_out: Out = if (xm_tail) .{ .shape = &.{ 1, ops.shape(st)[1], d }, .dtype = dt } else out;
    return launchGrid(g, &sum_tiled_kernel, &.{ dn, sel, inverse, scale, weights, residual, st, taps, conv_scale }, 2, .{ out, xm_out }, .{
        @divExact(d, 256) * 32,
        @divTrunc(s + s_tile - 1, s_tile) * 4,
        1,
    }, .{ 32, 4, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "WT", .{ .dtype = ops.dtype(taps) } }, .{ "K", .{ .int = k } }, .{ "KT", .{ .int = ops.shape(st)[1] + 1 } }, .{ "SCALED", .{ .int = @intFromBool(scaled) } }, .{ "S_TILE", .{ .int = s_tile } }, .{ "XM_TAIL", .{ .int = @intFromBool(xm_tail) } }, .{ "UNSORT", .{ .int = unsort } },
    });
}

pub fn pickSumTiledOpt(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool, s_tile: c_int, xm_tail: bool) ![2]Array {
    return pickSumTiledOptWithUnsort(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, k, scaled, s_tile, xm_tail, 0);
}

pub fn pickSumTiledWith(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool, s_tile: c_int) ![2]Array {
    return pickSumTiledOpt(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, k, scaled, s_tile, false);
}

/// Fused wide-coalesced `sum_tiled` + `convState`: produces `{ HOUT, NST }` without emitting `XM` DRAM traffic.
pub fn pickSumTiledNstWith(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, kp: Array, vp: Array, op: Array, k: c_int, scaled: bool, s_tile: c_int, unsort: c_int) ![2]Array {
    const s = ops.shape(residual)[1];
    const d = ops.shape(residual)[2];
    const dt = ops.dtype(dn);
    const kt_m1 = ops.shape(st)[1];
    const sw = ops.shape(st)[2];
    const dn_c = try g.contiguous(dn);
    const sel_c = try g.contiguous(sel);
    const inv_c = try g.contiguous(inverse);
    const sc_c = try g.contiguous(scale);
    const wts_c = try g.contiguous(weights);
    const res_c = try g.contiguous(residual);
    const st_c = try g.contiguous(st);
    const taps_c = try g.contiguous(taps);
    const cs_c = try g.contiguous(conv_scale);
    return launchGrid(g, &sum_tiled_nst_kernel, &.{ dn_c, sel_c, inv_c, sc_c, wts_c, res_c, st_c, taps_c, cs_c, kp, vp, op }, 2, .{
        .{ .shape = &.{ 1, s, d }, .dtype = dt },
        .{ .shape = &.{ 1, kt_m1, sw }, .dtype = .float32 },
    }, .{
        @divExact(d, 256) * 32,
        @divTrunc(s + s_tile - 1, s_tile) * 4,
        1,
    }, .{ 32, 4, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "WT", .{ .dtype = ops.dtype(taps_c) } },
        .{ "K", .{ .int = k } },
        .{ "KT", .{ .int = kt_m1 + 1 } },
        .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "S_TILE", .{ .int = s_tile } },
        .{ "UNSORT", .{ .int = unsort } },
    });
}

pub fn pickSumTiledNst(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, kp: Array, vp: Array, op: Array, k: c_int, scaled: bool, s_tile: c_int) ![2]Array {
    return pickSumTiledNstWith(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, kp, vp, op, k, scaled, s_tile, 0);
}

pub fn pickSumTiled(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool) ![2]Array {
    // The tiled sum's S tile (SUM_STILE: 61, 53, 45, 29 or 13; 29 at most on f32).
    const raw_s_tile: c_int = registry.fixed(.SUM_STILE);
    const s_tile: c_int = if (ops.dtype(dn) == .float32) @min(raw_s_tile, 29) else raw_s_tile;
    return pickSumTiledOpt(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, k, scaled, s_tile, false);
}

pub fn pickSumWith(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool, parent: ?Array) ![2]Array {
    return pickSumWithTail(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, k, scaled, parent, false);
}

fn pickSumWithTail(g: *Graph, dn: Array, sel: Array, inverse: Array, scale: Array, weights: Array, residual: Array, st: Array, taps: Array, conv_scale: Array, k: c_int, scaled: bool, parent: ?Array, allow_xm_tail: bool) ![2]Array {
    const s = ops.shape(residual)[1];
    const d = ops.shape(residual)[2];
    const dt = ops.dtype(dn);
    if (registry.fixedOn(.SUM_TILED) and s > packed_rows and parent == null and ops.shape(st)[0] == 1 and @rem(d, 256) == 0 and mlx.metalKernelsAvailable()) {
        const use_xm_tail = allow_xm_tail and registry.fixedOn(.SUM_XM_TAIL) and registry.fixedOn(.STATE_STRIDED) and s >= ops.shape(st)[1];
        const raw_s_tile: c_int = registry.fixed(.SUM_STILE);
        const s_tile: c_int = if (dt == .float32) @min(raw_s_tile, 29) else raw_s_tile;
        return pickSumTiledOptWithUnsort(g, dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, k, scaled, s_tile, use_xm_tail, 0);
    }
    const par = parent orelse try g.zeros(&.{1}, .int32);
    const out: Out = .{ .shape = &.{ 1, s, d }, .dtype = dt };
    const vec4 = @rem(d, 256) == 0;
    const grid = if (vec4) s * @divExact(d, 4) else s * d;
    return launch(g, &sum_kernel, &.{ dn, sel, inverse, scale, weights, residual, st, taps, conv_scale, par }, 2, .{ out, out }, grid, 64, &.{
        .{ "T", .{ .dtype = dt } }, .{ "WT", .{ .dtype = ops.dtype(taps) } }, .{ "K", .{ .int = k } }, .{ "KT", .{ .int = ops.shape(st)[1] + 1 } }, .{ "SCALED", .{ .int = @intFromBool(scaled) } }, .{ "TREE", .{ .int = @intFromBool(parent != null) } }, .{ "VEC4", .{ .int = @intFromBool(vec4) } },
    });
}

/// The most rows the packed expert kernels serve (64 * 8 = 512 fits `group.metal`'s shared buffer).
pub const packed_rows = 64;
/// The most rows a concurrent step runs as one batch (8 slots of a 16-row verify window).
pub const step_packed_rows = 128;
/// The packed layout `ups.metal` and `downs.metal` read in place, of a bank over `in_dim` inputs: 0 NVFP4, 1 MXFP4,
/// 2 MXFP8, 3 affine (2 to 6 and 8 bits, groups 32, 64, 128, scales and biases of one float dtype); null = another (a
/// dense bank), which MLX's gather serves.
pub fn packedFormat(bank: anytype, in_dim: c_int) ?c_int {
    if (bank.s.ctx == null or ops.dtype(bank.w) != .uint32) return null;
    const qp = bank.qp;
    const fp = ops.dtype(bank.s) == .uint8;
    const fmt: c_int = switch (qp.mode) {
        .nvfp4 => if (fp and qp.bits == 4 and qp.group_size == 16) 0 else return null,
        .mxfp4 => if (fp and qp.bits == 4 and qp.group_size == 32) 1 else return null,
        .mxfp8 => if (fp and qp.bits == 8 and qp.group_size == 32) 2 else return null,
        .affine => if (!fp and bank.b.ctx != null and ops.dtype(bank.b) == ops.dtype(bank.s) and floating(ops.dtype(bank.s)) and affineWidth(qp.bits, qp.group_size)) 3 else return null,
        else => return null,
    };
    const rows = ops.shape(bank.w)[1];
    return if (@rem(in_dim, 32) == 0 and @rem(rows, 2 * bank_rows) == 0 and @rem(rows, 2 * bank_groups) == 0) fmt else null;
}

fn affineWidth(bits: u32, group: u32) bool {
    return (bits >= 2 and bits <= 6 or bits == 8) and (group == 32 or group == 64 or group == 128);
}

/// A bank's biases for the packed kernels' `WB`: the affine bank's own, the scales again for the formats with none.
fn biasesOf(bank: anytype) Array {
    return if (bank.b.ctx != null) bank.b else bank.s;
}

const RowMap = LeverOf(@TypeOf(registry.take(.GATHER_ROWMAP)));

/// The row map's gate, and so the gate_up epilogue's (GATHER_ROWMAP: a prompt chunk's rows on NAX). The NAX gather
/// checks the bank's layout itself (`gather_qmm_nax.promptSupported`); a bank it does not take returns no rows, which
/// refuses the row by name and keeps MLX's gather.
fn rowMapped(bank: *const MoeBank) ?RowMap {
    _ = bank;
    return registry.take(.GATHER_ROWMAP);
}

/// Whether `rows * heads * hd` BF16/FP16 elements meet MLX's 4 KB `device` buffer binding floor (widened to i64).
pub fn naxMinBytesOk(rows: c_int, heads: c_int, hd: c_int) bool {
    return @as(i64, rows) * @as(i64, heads) * @as(i64, hd) * 2 >= 4096;
}

/// The sorted pairs' gate_up over the prompt rows `x` `[1, S, D]` read through `token` (each pair's row): the NAX
/// gather's mapped kernel, `[N, 1, out]`; null where it does not serve (no NAX, another format).
fn gatherMapped(g: *Graph, x: Array, token: Array, bank: *const MoeBank, sel: Array) !?Array {
    const sh = ops.shape(x);
    const rows = try g.reshape(x, &.{ sh[1], 1, sh[2] });
    const map = try g.contiguous(try g.astype(token, .uint32));
    const ids = try g.contiguous(try g.astype(sel, .uint32));
    const y = (try gnax.sortedGatherMappedPrompt(rows, map, bank.w, bank.s, bank.b, ids, bank.qp.bits, bank.qp.group_size, bank.qp.mode != .affine, verifyQmmNaxAvailable(), g.s)) orelse return null;
    return try g.adopt(y);
}

/// `gatherMapped` then `activation` as one launch: the NAX gather's mapped gate_up with the kit's interleaved soft-capped
/// SwiGLU epilogue (`moe_nax_up.metal`, the kit's `gather_qmm_nax` header and mapped header), on the gather's paired
/// plan and tiles. It takes the rounded gate (even) and up (odd) products, times the expert's `scale` (null = none),
/// through act.metal's soft-capped SwiGLU under `caps`: `[N, 1, I]`, the same values. Null where it does not serve (a
/// layout or shape the gather does not take, or a gate_up not a multiple of 64), which keeps `gatherMapped` and its own
/// activation launch.
fn gatherMappedAct(g: *Graph, x: Array, token: Array, bank: *const MoeBank, sel: Array, scale: ?Array, caps: Array) !?Array {
    if (!verifyQmmNaxAvailable() or !mlx.streamIsGpu(g.s)) return null;
    const sh = ops.shape(x);
    const ws = ops.shape(bank.w);
    const n_full = ws[1];
    if (@rem(n_full, 64) != 0) return null;
    const rows = try g.reshape(x, &.{ sh[1], 1, sh[2] });
    const map = try g.contiguous(try g.astype(token, .uint32));
    const ids = try g.contiguous(try g.astype(sel, .uint32));
    const mx = bank.qp.mode != .affine;
    if (!gnax.promptSupported(rows, bank.w, bank.s, bank.b, ids, bank.qp.bits, bank.qp.group_size, mx, map)) return null;
    const m = ops.shape(ids)[0];
    const k = sh[2];
    const p = gnax.plan(m, ws[0], k, n_full, true);
    const raw = try gnax.scanTiles(ids, m, ws[0], p.bm, g.s);
    errdefer _ = mlx.mlx_array_free(raw.count);
    const tiles = try g.adopt(raw.tiles);
    const count = try g.adopt(raw.count);
    const esc: Array = if (scale) |sc| try g.contiguous(try g.reshape(try g.astype(sc, .float32), &.{ws[0]})) else .{};
    const caps4 = try g.contiguous(try g.astype(caps, .float32));
    const cols = @divTrunc(n_full + 63, 64);
    const grid_x = if (p.gx > 0) p.gx else cols;
    const grid_y = if (p.gx > 0) @divTrunc(raw.max_tiles + p.gx - 1, p.gx) * cols else raw.max_tiles;
    const params = try g.fromSlice(i32, &.{ n_full, k }, &.{2});
    const o = try launchGrid(g, &moe_nax_up_kernel, &.{ rows, bank.w, bank.s, gnax.biasArg(bank.b), tiles, count, params, map, gnax.wtArg(esc), caps4 }, 1, .{.{ .shape = &.{ m, 1, @divExact(n_full, 2) }, .dtype = .bfloat16 }}, .{ grid_x * 32, grid_y * 2, @divTrunc(p.bm, 32) }, .{ 32, 2, @divTrunc(p.bm, 32) }, &.{
        .{ "T", .{ .dtype = .bfloat16 } },                       .{ "GS", .{ .int = @intCast(bank.qp.group_size) } },
        .{ "BITS", .{ .int = @intCast(bank.qp.bits) } },         .{ "MX", .{ .int = @intFromBool(mx) } },
        .{ "SCHED", .{ .int = if (p.sched == .db) 1 else 0 } },  .{ "ALIGN_N", .{ .int = 1 } },
        .{ "ALIGN_K", .{ .int = @intFromBool(@rem(k, p.bk) == 0) } }, .{ "BM", .{ .int = p.bm } },
        .{ "BK", .{ .int = p.bk } },                             .{ "GX", .{ .int = p.gx } },
        .{ "PAD", .{ .int = p.pad } },                           .{ "SCALED", .{ .int = @intFromBool(scale != null) } },
    });
    return o[0];
}

/// Tile width for grouped expert picks: 4 up to 128 picks (low register footprint for solo/2-slot verifies), 8 past that.
pub fn groupTileWidth(n: c_int) c_int {
    return if (n <= 128) 4 else 8;
}

/// `group.metal` over `sel` `[N]` u32 expert ids with an explicit tile width `bm` (4 or 8).
pub fn groupPicksWidth(g: *Graph, sel: Array, num_experts: u32, bm: c_int) ![3]Array {
    const n = ops.shape(sel)[0];
    const e: c_int = @intCast(num_experts);
    const max_tiles: c_int = @min(n, e + @divTrunc(n - 1, bm));
    const tg = @divTrunc(e + 31, 32) * 32;
    return launch(g, &group_kernel, &.{sel}, 3, .{
        .{ .shape = &.{max_tiles}, .dtype = .uint32 },
        .{ .shape = &.{max_tiles}, .dtype = .uint32 },
        .{ .shape = &.{max_tiles * bm}, .dtype = .uint32 },
    }, tg, tg, &.{ .{ "E", .{ .int = e } }, .{ "TG", .{ .int = tg } }, .{ "BM", .{ .int = bm } } });
}

/// `group.metal` over `sel` `[N]` u32 expert ids (a row's picks together): the picks as tiles of at most `BM` (4 or 8) of one
/// expert, `{ expert [max_tiles] (0xFFFFFFFF past the last tile), picks in the tile [max_tiles], pick indices [max_tiles * BM] }`.
pub fn groupPicks(g: *Graph, sel: Array, num_experts: u32) ![3]Array {
    return groupPicksWidth(g, sel, num_experts, groupTileWidth(ops.shape(sel)[0]));
}

/// What a packed gate_up launch reads its picks from: the router's logits `[S, E]` f32, ranked inside the launch as
/// `topK` ranks them (one row), or the picks `[S * k]` u32 a `topK` launch left (more rows).
pub const UpsRoute = union(enum) { scores: Array, picks: Array };

/// Applies block-`h_blk` FWHT + splitmix64 signs to `[..., K]` without quantizing (`out_dt`).
pub fn rotateHint8Arr(g: *Graph, x: Array, h_blk: c_int, dt: Dtype) !Array {
    const sh = ops.shape(x);
    const k = sh[sh.len - 1];
    const m: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    var x2 = try g.reshape(x, &.{ m, k });
    if (ops.dtype(x2) != .bfloat16 and ops.dtype(x2) != .float16 and ops.dtype(x2) != .float32) {
        x2 = try g.astype(x2, .bfloat16);
    }
    x2 = try g.contiguous(x2);
    const out_dt: Dtype = if (dt == .bfloat16 or dt == .float16 or dt == .float32) dt else .bfloat16;
    const rot = try g.adopt(try turbonax.rotateHint8(x2, h_blk, out_dt, g.s));
    return g.reshape(rot, sh);
}

pub const ExpertDispatch = struct {
    wq: Array,
    ws: Array,
    wb: Array,
    fmt: c_int,
    gs: c_int,
    bits: c_int,
    s_dt: Dtype,
    rot_h: c_int,
};

fn guDispatch(L: *const Layer, hidden: c_int) ?ExpertDispatch {
    switch (L.experts) {
        .hint8_rf => |h| {
            if (@rem(hidden, 32) != 0) return null;
            const rows = ops.shape(h.gate_up.q)[1];
            if (@rem(rows, 2 * bank_rows) != 0 or @rem(rows, 2 * bank_groups) != 0) return null;
            return .{ .wq = h.gate_up.q, .ws = h.gate_up.s, .wb = h.gate_up.q, .fmt = 4, .gs = 64, .bits = 8, .s_dt = .float32, .rot_h = h.gu_h };
        },
        .packed_bank, .pf_int8_dual => {
            const pk = L.packedExperts().?;
            const fmt = packedFormat(pk.gate_up, hidden) orelse return null;
            return .{ .wq = pk.gate_up.w, .ws = pk.gate_up.s, .wb = biasesOf(pk.gate_up), .fmt = fmt, .gs = @intCast(pk.gate_up.qp.group_size), .bits = @intCast(pk.gate_up.qp.bits), .s_dt = ops.dtype(pk.gate_up.s), .rot_h = 0 };
        },
    }
}

fn dnDispatch(L: *const Layer, inter: c_int) ?ExpertDispatch {
    switch (L.experts) {
        .hint8_rf => |h| {
            if (@rem(inter, 32) != 0) return null;
            const rows = ops.shape(h.down.q)[1];
            if (@rem(rows, 2 * bank_rows) != 0 or @rem(rows, 2 * bank_groups) != 0) return null;
            return .{ .wq = h.down.q, .ws = h.down.s, .wb = h.down.q, .fmt = 4, .gs = 64, .bits = 8, .s_dt = .float32, .rot_h = h.dn_h };
        },
        .packed_bank, .pf_int8_dual => {
            const pk = L.packedExperts().?;
            const fmt = packedFormat(pk.down, inter) orelse return null;
            return .{ .wq = pk.down.w, .ws = pk.down.s, .wb = biasesOf(pk.down), .fmt = fmt, .gs = @intCast(pk.down.qp.group_size), .bits = @intCast(pk.down.qp.bits), .s_dt = ops.dtype(pk.down.s), .rot_h = 0 };
        },
    }
}

/// The rows' picked experts' soft-capped SwiGLU `[S * k, 1, I]` from a packed or native HINT8 gate_up bank, in one launch:
/// { act, picks, weights }, the picks `[1, S, k]` and their weights only when `route` is the logits.
pub fn ups(g: *Graph, L: *const Layer, cfg: *const Config, x: Array, route: UpsRoute) ![3]Array {
    const dt = ops.dtype(x);
    const s = ops.shape(x)[1];
    const top_k: c_int = @intCast(cfg.top_k);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const gu = guDispatch(L, hidden) orelse return error.Inkling2ExpertLayout;
    const x_in = if (gu.rot_h > 0) try rotateHint8Arr(g, x, gu.rot_h, dt) else x;
    const caps = try g.fromSlice(f32, &.{ 1.0 / cfg.gate_softcap, cfg.gate_softcap, 1.0 / cfg.up_softcap, cfg.up_softcap }, &.{4});
    const scaled = L.gate_up_scale.ctx != null;
    const ranked = route == .scores;
    // The arm not taken reads none of its inputs: any array of a float dtype stands in.
    const scores = if (ranked) route.scores else caps;
    const sh = ops.shape(scores);
    return launchGrid(g, &ups_kernel, &.{ x_in, gu.wq, gu.ws, gu.wb, scores, if (ranked) L.router_bias else caps, try g.fromSlice(f32, &.{cfg.route_scale}, &.{1}), if (ranked) caps else route.picks, if (scaled) L.gate_up_scale else caps, caps }, 3, .{
        .{ .shape = &.{ s * top_k, 1, inter }, .dtype = dt },
        if (ranked) .{ .shape = &.{ 1, s, top_k }, .dtype = .uint32 } else unused,
        if (ranked) .{ .shape = &.{ 1, s, top_k }, .dtype = .float32 } else unused,
    }, .{ 32, @divExact(inter, bank_rows), s * top_k }, .{ 32, bank_groups, 1 }, &.{
        .{ "T", .{ .dtype = dt } },       .{ "K", .{ .int = hidden } },                    .{ "I", .{ .int = inter } },
        .{ "GS", .{ .int = gu.gs } },     .{ "FMT", .{ .int = gu.fmt } },                  .{ "ROWS", .{ .int = bank_rows } },
        .{ "BITS", .{ .int = gu.bits } }, .{ "S", .{ .dtype = gu.s_dt } },                 .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "KSEL", .{ .int = top_k } },   .{ "E", .{ .int = if (ranked) sh[sh.len - 1] else 1 } }, .{ "SGS", .{ .int = bank_groups } },
        .{ "ROUTE", .{ .int = @intFromBool(ranked) } }, .{ "ROT_H", .{ .int = 0 } },
    });
}

/// Sorted expert tile descriptors produced by `tile_scan.metal`, shared across a visit's `gate_up` and `down`.
pub const ExpertTiles = struct { tiles: Array, count: Array, max_tiles: c_int, bm: c_int, m: c_int };

/// Derives `{ sel, token, inverse }` in one O(N) Metal pass from MLX `argsort` order,
/// avoiding the second `argsort(order)`, `floor_divide`, `take`, and `uint32` cast.
pub fn routeFromOrder(g: *Graph, idx: Array, s: c_int, top_k: c_int) ![3]Array {
    const n = s * top_k;
    const flat = try g.reshape(idx, &.{n});
    const order = try g.argsort(flat, 0);
    const grid = @divTrunc(n + 255, 256) * 256;
    return launch(g, &route_from_order_kernel, &.{ flat, order }, 3, .{
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
    }, grid, 256, &.{ .{ "TOPK", .{ .int = top_k } } });
}

const RouteSortOut = struct {
    sel: Array,
    token: Array,
    inverse: Array,
    /// Each sorted pair's pick position (`orig = true`).
    orig: ?Array = null,
    tiles: ?ExpertTiles,
};

/// The threadgroups (blocks) the counting sort splits `n` pairs over: 64 (the kernels' constant), or ROUTE_SORT_BLOCKS's
/// count for 1024 pairs or fewer, on the `_dyn` kernels (an exact row: a pair's place inside its expert's run moves,
/// and every reader reads back by `INV`/`ORIG`).
fn routeSortBlocks(n: c_int) c_int {
    const want = registry.fixed(.ROUTE_SORT_BLOCKS);
    return if (n <= 1024 and want > 0) want else 64;
}

fn routeSortCore(
    g: *Graph,
    idx: Array,
    s: c_int,
    top_k: c_int,
    n_experts: u32,
    bm_opt: ?c_int,
    orig: bool,
) !RouteSortOut {
    if (n_experts == 0 or n_experts > 128) return error.InvalidHint8MoeTile;
    if (bm_opt) |bm_v| if (bm_v != 16 and bm_v != 32 and bm_v != 64 and bm_v != 128) return error.InvalidHint8MoeTile;
    const n = s * top_k;
    const e: c_int = @intCast(n_experts);
    const blocks: c_int = routeSortBlocks(n);
    const dyn = blocks != 64;
    const flat = try g.astype(try g.reshape(idx, &.{n}), .uint32);
    const params = try g.fromSlice(i32, &.{ n, e, top_k, blocks }, &.{4});
    const bhist = (try launch(g, if (dyn) &route_hist_dyn_kernel else &route_hist_kernel, &.{ flat, params }, 1, .{
        .{ .shape = &.{ blocks, e }, .dtype = .uint32 },
    }, blocks * 256, 256, &.{}))[0];

    var boff: Array = undefined;
    var tiles_out: ?ExpertTiles = null;
    if (bm_opt) |bm_v| {
        const max_tiles = @divTrunc(n + bm_v - 1, bm_v) + @min(e, n);
        const pref = try launch(g, if (dyn) &route_prefix_tiles_dyn_kernel else &route_prefix_tiles_kernel, &.{ bhist, params }, 3, .{
            .{ .shape = &.{ blocks, e }, .dtype = .uint32 },
            .{ .shape = &.{max_tiles * 4}, .dtype = .uint32 },
            .{ .shape = &.{1}, .dtype = .uint32 },
        }, 128, 128, &.{.{ "BM", .{ .int = bm_v } }});
        boff = pref[0];
        tiles_out = .{ .tiles = pref[1], .count = pref[2], .max_tiles = max_tiles, .bm = bm_v, .m = n };
    } else {
        boff = (try launch(g, if (dyn) &route_prefix_dyn_kernel else &route_prefix_kernel, &.{ bhist, params }, 1, .{
            .{ .shape = &.{ blocks, e }, .dtype = .uint32 },
        }, 128, 128, &.{}))[0];
    }

    if (orig) {
        const so = try launch(g, if (dyn) &route_scatter_orig_dyn_kernel else &route_scatter_orig_kernel, &.{ flat, boff, params }, 4, .{
            .{ .shape = &.{n}, .dtype = .uint32 },
            .{ .shape = &.{n}, .dtype = .uint32 },
            .{ .shape = &.{n}, .dtype = .uint32 },
            .{ .shape = &.{n}, .dtype = .uint32 },
        }, blocks * 256, 256, &.{});
        return .{ .sel = so[0], .token = so[1], .inverse = so[2], .orig = so[3], .tiles = tiles_out };
    }
    const sc = try launch(g, if (dyn) &route_scatter_dyn_kernel else &route_scatter_kernel, &.{ flat, boff, params }, 3, .{
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
    }, blocks * 256, 256, &.{});
    return .{ .sel = sc[0], .token = sc[1], .inverse = sc[2], .tiles = tiles_out };
}

/// Three-pass GPU counting sort replacing `2x argsort` for prompt MoE routing when `E <= 128`.
/// Returns `{ sel [N] u32, token [N] u32, inverse [N] u32 }`.
pub fn routeSort(g: *Graph, idx: Array, s: c_int, top_k: c_int, n_experts: u32) ![3]Array {
    const r = try routeSortCore(g, idx, s, top_k, n_experts, null, false);
    return .{ r.sel, r.token, r.inverse };
}

pub const RouteSortTilesOut = struct { sel: Array, token: Array, inverse: Array, orig: ?Array = null, tiles: ExpertTiles };

/// Fused GPU counting-sort + `TILES`/`TCOUNT` emission in PASS 2 (`INKLING2_HINT8_ROUTE_SORT=2`), eliminating `tile_scan`.
pub fn routeSortWithTiles(g: *Graph, idx: Array, s: c_int, top_k: c_int, n_experts: u32, bm: c_int) !RouteSortTilesOut {
    const r = try routeSortCore(g, idx, s, top_k, n_experts, bm, false);
    return .{ .sel = r.sel, .token = r.token, .inverse = r.inverse, .tiles = r.tiles.? };
}

/// `routeSortWithTiles` that also returns each sorted pair's pick position (`orig`).
pub fn routeSortWithTilesOrig(g: *Graph, idx: Array, s: c_int, top_k: c_int, n_experts: u32, bm: c_int) !RouteSortTilesOut {
    const r = try routeSortCore(g, idx, s, top_k, n_experts, bm, true);
    return .{ .sel = r.sel, .token = r.token, .inverse = r.inverse, .orig = r.orig, .tiles = r.tiles.? };
}

/// Cuts sorted expert indices `sel` `[M]` u32 into `(row_start, expert, rows, 0)` tiles of at most `bm` rows.
pub fn tileScan(g: *Graph, sel: Array, num_experts: u32, bm: c_int) !ExpertTiles {
    const m = ops.shape(sel)[0];
    const e: c_int = @intCast(num_experts);
    const max_tiles = @divTrunc(m + bm - 1, bm) + @min(e, m);
    const params = try g.fromSlice(i32, &.{ m, e, max_tiles }, &.{3});
    const o = try launch(g, &tile_scan_kernel, &.{ sel, params }, 2, .{
        .{ .shape = &.{max_tiles * 4}, .dtype = .uint32 },
        .{ .shape = &.{1}, .dtype = .uint32 },
    }, 256, 256, &.{ .{ "BM", .{ .int = bm } }, .{ "MAXE", .{ .int = 2048 } } });
    return .{ .tiles = o[0], .count = o[1], .max_tiles = max_tiles, .bm = bm, .m = m };
}

/// Minimum prefill rows for `moeWide`: below 1536, per-expert row counts underfill wide 32/64-row tiles and stock
/// sorted `gather_qmm` is faster; from 1536 rows on, `moeWide` wins via fused SwiGLU and direct `rmap` row reads.
pub const moe_wide_min_rows: c_int = 1536;

/// Whether `moeWide` serves a prompt's sorted experts on this GPU: non-NAX Apple9+ (native `simdgroup_matrix<bfloat>`),
/// packed banks over multiples of 32, and rows at or past `moe_wide_min_rows`.
pub fn moeWideRuns(g: *const Graph, dt: Dtype, s: c_int, cfg: *const Config, L: *const Layer) bool {
    if (!mlx.streamIsGpu(g.s) or !enabled()) return false;
    const dev = @import("mlx_serve").mlx_device;
    if (dev.naxAvailable() or dev.deviceGeneration().gen < 15) return false;
    if (dt != .bfloat16 and dt != .float16) return false;
    if (s < moe_wide_min_rows or cfg.num_experts > 2048) return false;
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    if (@rem(hidden, 32) != 0 or @rem(inter, 32) != 0) return false;
    const pk = L.packedExperts() orelse return false;
    return packedFormat(pk.gate_up, hidden) != null and packedFormat(pk.down, inter) != null;
}

/// Wide-tile sorted MoE GEMM (`moe_wide.metal`) over `tiles`: with `swiglu`, fuses `scale` + soft-capped SwiGLU over
/// adjacent `(gate, up)` columns; with `rmap`, reads rows directly from `x` `[1, S, K]` without a scatter copy.
pub fn moeWide(g: *Graph, x: Array, bank: anytype, scale: Array, tiles: ExpertTiles, rmap: ?Array, caps: Array, swiglu: bool) !Array {
    const dt = ops.dtype(x);
    const xsh = ops.shape(x);
    const k = xsh[xsh.len - 1];
    const n = ops.shape(bank.w)[1];
    const fmt = packedFormat(bank, k) orelse return error.Inkling2ExpertLayout;
    const scaled = swiglu and scale.ctx != null;
    const out_n = if (swiglu) @divExact(n, 2) else n;
    const n_blks = @divTrunc(n + 63, 64);
    const o = try launchGrid(g, &moe_wide_kernel, &.{
        x, bank.w, bank.s, biasesOf(bank), tiles.tiles, tiles.count, if (scaled) scale else caps, caps, rmap orelse tiles.count,
    }, 1, .{.{ .shape = &.{ tiles.m, 1, out_n }, .dtype = dt }}, .{ tiles.max_tiles * 128, n_blks, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },                              .{ "S", .{ .dtype = if (fmt == 3) ops.dtype(bank.s) else dt } },
        .{ "K", .{ .int = k } },                                 .{ "N", .{ .int = n } },
        .{ "BM", .{ .int = tiles.bm } },                         .{ "FMT", .{ .int = fmt } },
        .{ "GS", .{ .int = @intCast(bank.qp.group_size) } },     .{ "BITS", .{ .int = @intCast(bank.qp.bits) } },
        .{ "SWIGLU", .{ .int = @intFromBool(swiglu) } },         .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "USE_RMAP", .{ .int = @intFromBool(rmap != null) } },
    });
    return o[0];
}

/// A concurrent step's experts on the matrix units, 16 x 64 tiles (`moe_nax_narrow.metal`): the sorted pairs' rows of
/// `x` (through `rmap` when given) by bank `d` over `tiles` (`bm` 16), with the soft-capped SwiGLU when `swiglu`.
pub fn moeNaxNarrow(g: *Graph, x: Array, d: ExpertDispatch, scale: Array, tiles: ExpertTiles, rmap: ?Array, caps: Array, swiglu: bool) !Array {
    // The narrow kernels' tile is 16 rows (their Metal asserts it): other tiles are refused before a compile.
    if (tiles.bm != 16) return error.InvalidHint8MoeTile;
    const dt = ops.dtype(x);
    const xsh = ops.shape(x);
    const k = xsh[xsh.len - 1];
    const n = ops.shape(d.wq)[1];
    const scaled = swiglu and scale.ctx != null;
    const out_n = if (swiglu) @divExact(n, 2) else n;
    const n_blks = @divTrunc(n + 63, 64);
    const o = try launchGrid(g, &moe_nax_narrow_kernel, &.{
        x, d.wq, d.ws, d.wb, tiles.tiles, tiles.count, if (scaled) scale else caps, caps, rmap orelse tiles.count,
    }, 1, .{.{ .shape = &.{ tiles.m, 1, out_n }, .dtype = dt }}, .{ tiles.max_tiles * 128, n_blks, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },                          .{ "S", .{ .dtype = if (d.fmt == 3) d.s_dt else dt } },
        .{ "K", .{ .int = k } },                             .{ "N", .{ .int = n } },
        .{ "BM", .{ .int = tiles.bm } },                     .{ "FMT", .{ .int = d.fmt } },
        .{ "GS", .{ .int = d.gs } },                         .{ "BITS", .{ .int = d.bits } },
        .{ "SWIGLU", .{ .int = @intFromBool(swiglu) } },     .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "USE_RMAP", .{ .int = @intFromBool(rmap != null) } },
    });
    return o[0];
}

/// MOE_NARROW_V2's tile per value: 1 BN 64 / BK 32, 2 BN 128 / BK 32, 3 BN 64 / BK 64, 4 BN 64 / BK 32 ping-pong,
/// 5 BN 128 / BK 64, 6 BN 64 / BK 64 with a 4-element pad (the BK 64 tiles fall back to BK 32 where K is not a multiple
/// of 64). Each tile is its own f32 order (the row is order class).
pub fn moeNaxNarrowV2Config(mode: u32, k: c_int) struct { bn: c_int, bk: c_int, pp: c_int, pad: c_int } {
    const can64 = @rem(k, 64) == 0;
    return switch (mode) {
        2 => .{ .bn = 128, .bk = 32, .pp = 0, .pad = 8 },
        3 => if (can64) .{ .bn = 64, .bk = 64, .pp = 0, .pad = 8 } else .{ .bn = 64, .bk = 32, .pp = 0, .pad = 8 },
        4 => .{ .bn = 64, .bk = 32, .pp = 1, .pad = 8 },
        5 => if (can64) .{ .bn = 128, .bk = 64, .pp = 0, .pad = 8 } else .{ .bn = 128, .bk = 32, .pp = 0, .pad = 8 },
        6 => if (can64) .{ .bn = 64, .bk = 64, .pp = 0, .pad = 4 } else .{ .bn = 64, .bk = 32, .pp = 0, .pad = 8 },
        else => .{ .bn = 64, .bk = 32, .pp = 0, .pad = 8 },
    };
}

/// `moeNaxNarrow` on MOE_NARROW_V2's tile `mode` (`moe_nax_narrow_v2.metal`; 0 is the first kernel).
pub fn moeNaxNarrowV2(g: *Graph, x: Array, d: ExpertDispatch, scale: Array, tiles: ExpertTiles, rmap: ?Array, caps: Array, swiglu: bool, mode: u32) !Array {
    if (mode == 0) return moeNaxNarrow(g, x, d, scale, tiles, rmap, caps, swiglu);
    if (tiles.bm != 16) return error.InvalidHint8MoeTile;
    const dt = ops.dtype(x);
    const xsh = ops.shape(x);
    const k = xsh[xsh.len - 1];
    const n = ops.shape(d.wq)[1];
    const cv = moeNaxNarrowV2Config(mode, k);
    const scaled = swiglu and scale.ctx != null;
    const out_n = if (swiglu) @divExact(n, 2) else n;
    const n_blks = @divTrunc(n + cv.bn - 1, cv.bn);
    const o = try launchGrid(g, &moe_nax_narrow_v2_kernel, &.{
        x, d.wq, d.ws, d.wb, tiles.tiles, tiles.count, if (scaled) scale else caps, caps, rmap orelse tiles.count,
    }, 1, .{.{ .shape = &.{ tiles.m, 1, out_n }, .dtype = dt }}, .{ tiles.max_tiles * 128, n_blks, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },                      .{ "S", .{ .dtype = if (d.fmt == 3) d.s_dt else dt } },
        .{ "K", .{ .int = k } },                         .{ "N", .{ .int = n } },
        .{ "BM", .{ .int = tiles.bm } },                 .{ "BN", .{ .int = cv.bn } },
        .{ "BK", .{ .int = cv.bk } },                    .{ "PP", .{ .int = cv.pp } },
        .{ "PAD", .{ .int = cv.pad } },                  .{ "FMT", .{ .int = d.fmt } },
        .{ "GS", .{ .int = d.gs } },                     .{ "BITS", .{ .int = d.bits } },
        .{ "SWIGLU", .{ .int = @intFromBool(swiglu) } }, .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "USE_RMAP", .{ .int = @intFromBool(rmap != null) } },
    });
    return o[0];
}

/// The down of `moeNaxNarrowV2` storing each sorted row at its pick's position `orig` (`UNSORT`), so the tail reads the
/// picks in pick order with no `INV` (the store moves rows; it adds nothing).
pub fn moeNaxNarrowV2Unsort(g: *Graph, x: Array, d: ExpertDispatch, tiles: ExpertTiles, orig: Array, caps: Array, mode: u32) !Array {
    // The narrow kernels' tile is 16 rows (their Metal asserts it): other tiles are refused before a compile.
    if (tiles.bm != 16) return error.InvalidHint8MoeTile;
    const dt = ops.dtype(x);
    const xsh = ops.shape(x);
    const k = xsh[xsh.len - 1];
    const n = ops.shape(d.wq)[1];
    const cv = moeNaxNarrowV2Config(if (mode == 0) 1 else mode, k);
    const n_blks = @divTrunc(n + cv.bn - 1, cv.bn);
    const o = try launchGrid(g, &moe_nax_narrow_v2_unsort_kernel, &.{
        x, d.wq, d.ws, d.wb, tiles.tiles, tiles.count, caps, caps, orig,
    }, 1, .{.{ .shape = &.{ tiles.m, 1, n }, .dtype = dt }}, .{ tiles.max_tiles * 128, n_blks, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },         .{ "S", .{ .dtype = if (d.fmt == 3) d.s_dt else dt } },
        .{ "K", .{ .int = k } },            .{ "N", .{ .int = n } },
        .{ "BM", .{ .int = tiles.bm } },    .{ "BN", .{ .int = cv.bn } },
        .{ "BK", .{ .int = cv.bk } },       .{ "PP", .{ .int = cv.pp } },
        .{ "PAD", .{ .int = cv.pad } },     .{ "FMT", .{ .int = d.fmt } },
        .{ "GS", .{ .int = d.gs } },        .{ "BITS", .{ .int = d.bits } },
        .{ "SWIGLU", .{ .int = 0 } },       .{ "SCALED", .{ .int = 0 } },
        .{ "USE_RMAP", .{ .int = 0 } },
    });
    return o[0];
}

pub const TopKRouteSortOut = struct { idx: Array, wts: Array, sel: Array, token: Array, inv: Array, orig: Array, tiles: ExpertTiles };

/// The router's top-k picks and weights, the pairs counting-sorted by expert (ascending pick order inside an expert)
/// and the expert tiles, in one launch (`topk_route_sort_tiles.metal`: 128 experts, 1024 pairs or fewer, `bm` 16 or
/// 32). The picks and weights are `topK`'s (the same selection, ties to the lowest expert, and the same sums).
pub fn topKRouteSortWithTiles(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32, bm: c_int) !TopKRouteSortOut {
    if (num_experts != 128 or (bm != 16 and bm != 32)) return error.InvalidHint8MoeTile;
    const sh = ops.shape(scores);
    const s = sh[sh.len - 2];
    const e: c_int = @intCast(num_experts);
    const n = s * k;
    if (s <= 0 or k <= 0 or n > 1024) return error.InvalidHint8MoeTile;
    const sc2 = if (sh.len == 2) scores else try g.reshape(scores, &.{ s, e });
    const max_s: c_int = if (s <= 8) 8 else if (s <= 16) 16 else if (s <= 24) 24 else if (s <= 32) 32 else if (s <= 48) 48 else if (s <= 64) 64 else if (s <= 80) 80 else if (s <= 96) 96 else if (s <= 128) 128 else s;
    const max_n: c_int = @min(max_s * k, 1024);
    const tg: c_int = if (s < 4) 128 else @min(max_s, 16) * 32;
    const max_tiles: c_int = @min(n, e + @divTrunc(n - 1, bm));
    const out_meta = [8]Out{
        .{ .shape = &.{ 1, s, k }, .dtype = .uint32 },
        .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{max_tiles * 4}, .dtype = .uint32 },
        .{ .shape = &.{1}, .dtype = .uint32 },
    };
    const o = try launch(g, &topk_route_sort_tiles_kernel, &.{ sc2, bias, scale }, 8, out_meta, tg, tg, &.{
        .{ "E", .{ .int = e } }, .{ "KSEL", .{ .int = k } }, .{ "MAXN", .{ .int = max_n } }, .{ "TG", .{ .int = tg } }, .{ "BM", .{ .int = bm } },
    });
    return .{ .idx = o[0], .wts = o[1], .sel = o[2], .token = o[3], .inv = o[4], .orig = o[5], .tiles = .{ .tiles = o[6], .count = o[7], .max_tiles = max_tiles, .bm = bm, .m = n } };
}

pub fn selectGroupSgs(dim: c_int, opt_mode: u32) c_int {
    if (opt_mode == 5 and @rem(dim, 8) == 0) return 8;
    if (@rem(dim, 4) == 0) return 4;
    if (@rem(dim, 2) == 0) return 2;
    return 1;
}

/// Fused `topK` + `groupPicks` for verify widths (`s = 2..16`, `E <= 128`, `E % 32 == 0`), bit-identical to running
/// both kernels in sequence. Returns `{ idx [1, S, k], wts [1, S, k], texp [N], tcnt [N], tpick [N * bm] }`.
pub fn topKGroup(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32, bm: c_int) ![5]Array {
    return topKGroupWith(g, scores, bias, scale, k, num_experts, bm, registry.take(.TOPK_GROUP_V3) != null);
}

/// The rows the group top-k's shared buffers are sized for: 8 or 16 up to 16 rows (as before), then 24, 32, 48 or 64
/// (TOPK_GROUP_V3_WIDE's steps).
fn topkGroupMaxS(s: c_int) c_int {
    return if (s <= 8) 8 else if (s <= 16) 16 else if (s <= 24) 24 else if (s <= 32) 32 else if (s <= 48) 48 else if (s <= 64) 64 else s;
}

/// `topKGroup` on the v3 kernel where `v3` (TOPK_GROUP_V3's or TOPK_GROUP_V3_WIDE's path) holds.
pub fn topKGroupWith(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32, bm: c_int, v3: bool) ![5]Array {
    const sh = ops.shape(scores);
    const s = sh[sh.len - 2];
    const e: c_int = @intCast(num_experts);
    const sc2 = if (sh.len == 2) scores else try g.reshape(scores, &.{ s, e });
    const n = s * k;
    const max_s = topkGroupMaxS(s);
    const rpar: c_int = @min(s, @divTrunc(512, e));
    const tg: c_int = if (e == 128) @min(max_s, 16) * 32 else rpar * e;
    const kern = if (v3) &topk_group_v3_kernel else &topk_group_kernel;
    const out_meta = [5]Out{
        .{ .shape = &.{ 1, s, k }, .dtype = .uint32 },
        .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n * bm}, .dtype = .uint32 },
    };
    return launch(g, kern, &.{ sc2, bias, scale }, 5, out_meta, tg, tg, &.{
        .{ "E", .{ .int = e } }, .{ "KSEL", .{ .int = k } }, .{ "MAXN", .{ .int = max_s * k } }, .{ "TG", .{ .int = tg } }, .{ "BM", .{ .int = bm } },
    });
}

/// 4-output `topKGroup` omitting `IDX` (`SKIP_IDX=1` on `topk_group_v3`) when `IDX` is unused (`MOE_FEW_FUSED_SUM=1` on an
/// unscaled down bank, so `few_tail` reads no per-pick expert ids).
pub fn topKGroupNoIdx(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32, bm: c_int) ![4]Array {
    if (registry.take(.TOPK_GROUP_V3) == null) {
        const o = try topKGroupWith(g, scores, bias, scale, k, num_experts, bm, false);
        return o[1..5].*;
    }
    return topKGroupNoIdxV3(g, scores, bias, scale, k, num_experts, bm);
}

/// `topk_group_v3_noidx_kernel` (owned by TOPK_GROUP_V3: its caller holds the handle).
pub fn topKGroupNoIdxV3(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32, bm: c_int) ![4]Array {
    const sh = ops.shape(scores);
    const s = sh[sh.len - 2];
    const e: c_int = @intCast(num_experts);
    const sc2 = if (sh.len == 2) scores else try g.reshape(scores, &.{ s, e });
    const n = s * k;
    const max_s = topkGroupMaxS(s);
    const rpar: c_int = @min(s, @divTrunc(512, e));
    const tg: c_int = if (e == 128) @min(max_s, 16) * 32 else rpar * e;
    const out_meta = [4]Out{
        .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n}, .dtype = .uint32 },
        .{ .shape = &.{n * bm}, .dtype = .uint32 },
    };
    return launch(g, &topk_group_v3_noidx_kernel, &.{ sc2, bias, scale }, 4, out_meta, tg, tg, &.{
        .{ "E", .{ .int = e } }, .{ "KSEL", .{ .int = k } }, .{ "MAXN", .{ .int = max_s * k } }, .{ "TG", .{ .int = tg } }, .{ "BM", .{ .int = bm } },
    });
}

/// `layers.tail`. The visit's new conv state (off the next visit's path) is `st` behind the rows' k and v projections
/// `kp`, `vp`, their output projection and the MLP's output.
/// One row, a packed bank read in place: the router's picks, their gate_up and the soft-capped SwiGLU as one launch,
/// their down, the weighted sum, the MLP's conv behind `st` and the final add as a second. 2 to `packed_rows` rows read
/// the packed banks in place with their picks grouped by expert (`groupPicks`: `ups_grp`, `downs_grp`, so a shared
/// expert is read once for up to eight picks), then `few_tail` sums, convolves and adds, and in a verify keeps the conv
/// window. Another bank, or more rows (their pairs sorted by expert), go through `topK` and MLX's gather, with the
/// SwiGLU and the sum, conv and add as launches of their own.
pub fn experts(g: *Graph, L: *const Layer, cfg: *const Config, m: *const Middle, kp: Array, vp: Array, st: Array, open: ?*Open) !Tail {
    return expertsWithConsts(g, .prompt, L, 0, cfg, null, m, kp, vp, st, open, true);
}

/// `experts` for a forward of `load`.
pub fn expertsAt(g: *Graph, load: Load, L: *const Layer, cfg: *const Config, m: *const Middle, kp: Array, vp: Array, st: Array, open: ?*Open) !Tail {
    return expertsWithConsts(g, load, L, 0, cfg, null, m, kp, vp, st, open, true);
}

/// `experts` for a prompt chunk where only the conv-state tail of `XM` is needed (`!need_full_xm`).
pub fn expertsPrompt(g: *Graph, load: Load, L: *const Layer, cfg: *const Config, m: *const Middle, kp: Array, vp: Array, st: Array) !Tail {
    return expertsWithConsts(g, load, L, 0, cfg, null, m, kp, vp, st, null, false);
}

/// A concurrent step's experts (MOE_CONC_I8, MOE_CONC_NAX: 2..8 slots, MOE_CONC_MIN_S rows or more): the levers that
/// serve this layer and the pairs' tile height. MOE_CONC_I8 serves a layer with int8 experts (and, unless its value is
/// 4, a layer whose int8 core scratch exists); MOE_CONC_NAX serves the layers MOE_CONC_I8 does not take.
const ConcMoe = struct {
    nax: ?LeverOf(@TypeOf(registry.take(.MOE_CONC_NAX))) = null,
    i8: ?LeverOf(@TypeOf(registry.take(.MOE_CONC_I8))) = null,
    bm: c_int = 0,

    fn any(c: ConcMoe) bool {
        return c.nax != null or c.i8 != null;
    }
};

fn concMoe(load: Load, s: c_int, cfg: *const Config, L: *const Layer, layer_idx: u32, gu_d: ?ExpertDispatch, dn_d: ?ExpertDispatch, dt: Dtype, hidden: c_int, inter: c_int) ConcMoe {
    if (load != .step) return .{};
    const i8l = registry.take(.MOE_CONC_I8);
    const naxl = registry.take(.MOE_CONC_NAX);
    if (i8l == null and naxl == null) return .{};
    const base_ok = s <= step_packed_rows and verifyQmmNaxAvailable() and (dt == .bfloat16 or dt == .float16) and cfg.num_experts <= 128 and mlx.metalKernelsAvailable();
    if (!base_ok) {
        if (i8l) |x| x.refused("more rows than a concurrent batch, rows not bf16 or f16, more than 128 experts, or no NAX kernels");
        if (naxl) |x| x.refused("more rows than a concurrent batch, rows not bf16 or f16, more than 128 experts, or no NAX kernels");
        return .{};
    }
    if (i8l) |x| {
        const core16 = x.v == 4;
        if (L.i8Experts() != null or (!core16 and L.packedExperts() != null and experts_i8.hasCoreScratch(layer_idx))) {
            if (naxl) |y| y.refused("MOE_CONC_I8 serves this layer");
            const bm: c_int = switch (x.v) {
                2, 4 => 16,
                3 => 32,
                else => experts_i8.preferredGuBm(s * @as(c_int, @intCast(cfg.top_k))),
            };
            return .{ .i8 = x, .bm = bm };
        }
        x.refused("the layer has no int8 experts and (or with core16) no int8 core scratch");
    }
    if (naxl) |y| {
        const fmt_ok = if (gu_d != null and dn_d != null) (gu_d.?.fmt == 0 or gu_d.?.fmt == 4) and (dn_d.?.fmt == 0 or dn_d.?.fmt == 4) else false;
        if (fmt_ok and @rem(hidden, 32) == 0 and @rem(inter, 32) == 0) return .{ .nax = y, .bm = 16 };
        y.refused("the banks are not NVFP4 or int8 RF, or a width is not a multiple of 32");
    }
    return .{};
}

fn expertsWithConsts(g: *Graph, load: Load, L: *const Layer, layer_idx: u32, cfg: *const Config, consts: ?*const layers.Consts, m: *const Middle, kp: Array, vp: Array, st: Array, open: ?*Open, need_full_xm: bool) !Tail {
    const prof_opt = active_prof;
    const dt = ops.dtype(m.x);
    const s = ops.shape(m.x)[1];
    const top_k: c_int = @intCast(cfg.top_k);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const kt: c_int = @intCast(cfg.sconv_kernel);
    const n = s * top_k;
    const pk_opt = L.packedExperts();
    const rf_scratch = open == null and experts_i8.takesRfScratch(load, s, cfg, L, layer_idx, dt);
    const gu_d = guDispatch(L, hidden);
    const dn_d = dnDispatch(L, inter);
    const conc = concMoe(load, s, cfg, L, layer_idx, gu_d, dn_d, dt, hidden, inter);
    const few = !conc.any() and (s > 1 or open != null) and s <= packed_rows and n <= 512 and gu_d != null and dn_d != null;
    // The few-row levers (2..64 rows, or a verify's window), taken where the few-row path serves: MOE_FEW_OPT's 42
    // tiles, MOE_FEW_I8_8L's 8-lane tiles on int8 RF banks, MOE_FEW_FUSED_SUM's 8-lane down (its picks' rows summed by
    // `few_tail` in pick order, as on the 4-lane path).
    const opt = if (few) registry.take(.MOE_FEW_OPT) else null;
    const opt_mode: u32 = if (opt) |x| x.u() else 0;
    const i8_8l = if (few) registry.take(.MOE_FEW_I8_8L) else null;
    const fsum = if (few) registry.take(.MOE_FEW_FUSED_SUM) else null;
    const opt_bm: c_int = groupTileWidth(n);
    const elig_dn_8l_fp4 = if (dn_d) |dd| (dd.fmt == 0 and dd.bits == 4 and dd.gs == 16) and dd.rot_h == 0 and @rem(inter, 128) == 0 and @rem(hidden, 8) == 0 else false;
    const elig_dn_8l_i8 = if (dn_d) |dd| dd.fmt == 4 and i8_8l != null and @rem(inter, 128) == 0 and @rem(hidden, 8) == 0 else false;
    const use_dn_8l = (opt_mode == 42) and fsum != null and (elig_dn_8l_fp4 or elig_dn_8l_i8);
    if (fsum) |x| if (!use_dn_8l) x.refused("the down bank takes no 8-lane tile, or MOE_FEW_OPT is not 42");
    const use_fused_sum = few and use_dn_8l;
    const tkg_shape = (opt_bm == 4 or opt_bm == 8) and cfg.num_experts <= 128 and @rem(cfg.num_experts, 32) == 0;
    // TOPK_GROUP_V3_WIDE (a step of 17..64 rows): the v3 group top-k past 16 rows, up to 512 picks.
    const v3_wide = if (few and s > 16) registry.take(.TOPK_GROUP_V3_WIDE) else null;
    if (v3_wide) |x| if (!tkg_shape) x.refused("the picks' tile width or the expert count does not take the group top-k");
    const fused_tkg = few and (s <= 16 or v3_wide != null) and tkg_shape;
    // TOPK_GROUP_V3 (16 rows or fewer): the v3 group top-k, and with the fused sum its index-free variant.
    const v3 = if (fused_tkg and s <= 16) registry.take(.TOPK_GROUP_V3) else null;
    const on_v3 = v3 != null or (fused_tkg and v3_wide != null);
    // The index-free top-k only where `few_tail` reads no per-pick expert ids: an unscaled down bank.
    const use_tkg_noidx = fused_tkg and use_fused_sum and on_v3 and cfg.num_experts == 128 and n <= (if (v3_wide != null) @as(c_int, 512) else 128) and L.down_scale.ctx == null;
    const route_scale = if (consts != null and consts.?.route_scale.ctx != null) consts.?.route_scale else try g.fromSlice(f32, &.{cfg.route_scale}, &.{1});
    // A concurrent step's tail (FEW_TAIL_INV, a verify): `few_tail` over the sorted pairs, through INV, or in pick
    // order where MOE_NARROW_V2's down stores each row at its pick's position. MOE_NARROW_V2: the narrow kernel's tile.
    const conc_nslot = ops.shape(st)[0];
    const fti = if (conc.any() and open != null) registry.take(.FEW_TAIL_INV) else null;
    const fti_ok = fti != null and @rem(s, conc_nslot) == 0 and mlx.metalKernelsAvailable();
    if (fti) |x| if (!fti_ok) x.refused("the rows are not whole slots, or no Metal kernels");
    const v2 = if (conc.nax != null) registry.take(.MOE_NARROW_V2) else null;
    const want_unsort = v2 != null and fti_ok and dn_d != null and dn_d.?.rot_h == 0;
    // TOPK_ROUTE_SORT: the top-k, the counting sort and the tiles of a concurrent step in one launch.
    const trs = if (conc.any()) registry.take(.TOPK_ROUTE_SORT) else null;
    const trs_ok = trs != null and cfg.num_experts == 128 and n <= 1024 and (conc.bm == 16 or conc.bm == 32);
    if (trs) |x| if (!trs_ok) x.refused("not 128 experts, more than 1024 pairs, or a tile height past 32");
    const t_rt0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const fused_trs: ?TopKRouteSortOut = if (trs_ok) try topKRouteSortWithTiles(g, m.scores, L.router_bias, route_scale, top_k, cfg.num_experts, conc.bm) else null;
    const tkg_noidx: ?[4]Array = if (use_tkg_noidx)
        try topKGroupNoIdxV3(g, m.scores, L.router_bias, route_scale, top_k, cfg.num_experts, opt_bm)
    else
        null;
    const tkg: ?[5]Array = if (fused_tkg and !use_tkg_noidx)
        try topKGroupWith(g, m.scores, L.router_bias, route_scale, top_k, cfg.num_experts, opt_bm, on_v3)
    else
        null;
    if (prof_opt) |prof| {
        if (tkg_noidx) |tk| {
            ForwardProfile.syncEval(&.{ tk[0], tk[1], tk[2], tk[3] });
            prof.moe_route_ns += ForwardProfile.nowNs() - t_rt0;
        } else if (tkg) |tk| {
            ForwardProfile.syncEval(&.{ tk[0], tk[1], tk[2], tk[3], tk[4] });
            prof.moe_route_ns += ForwardProfile.nowNs() - t_rt0;
        }
    }
    const t_up0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const up = if (s == 1 and open == null and gu_d != null) try ups(g, L, cfg, m.x, .{ .scores = m.scores }) else null;
    if (prof_opt) |prof| if (up) |u| {
        ForwardProfile.syncEval(&.{ u[0], u[1], u[2] });
        prof.moe_few_ups_ns += ForwardProfile.nowNs() - t_up0;
    };
    const t_pk0 = if (prof_opt != null and fused_trs == null and tkg_noidx == null and tkg == null and up == null) ForwardProfile.nowNs() else 0;
    const picks: [2]Array = if (fused_trs) |ft| .{ ft.idx, ft.wts } else if (tkg_noidx) |tk| .{ .{}, tk[0] } else if (tkg) |tk| .{ tk[0], tk[1] } else if (up) |u| .{ u[1], u[2] } else try topK(g, m.scores, L.router_bias, route_scale, top_k);
    if (prof_opt) |prof| if (fused_trs == null and tkg_noidx == null and tkg == null and up == null) {
        ForwardProfile.syncEval(&.{ picks[0], picks[1] });
        prof.moe_route_ns += ForwardProfile.nowNs() - t_pk0;
    };
    const weights = picks[1];
    const caps = if (consts != null and consts.?.caps.ctx != null) consts.?.caps else try g.fromSlice(f32, &.{ 1.0 / cfg.gate_softcap, cfg.gate_softcap, 1.0 / cfg.up_softcap, cfg.up_softcap }, &.{4});
    const conv_scale = if (consts != null and consts.?.conv_scale.ctx != null) consts.?.conv_scale else try g.fromSlice(f32, &.{1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)))}, &.{1});
    const dn_scale = if (L.down_scale.ctx != null) L.down_scale else weights;
    const dn_scaled: TArg = .{ .int = @intFromBool(L.down_scale.ctx != null) };
    const tail_out: [2]Out = .{ .{ .shape = &.{ 1, s, hidden }, .dtype = dt }, .{ .shape = &.{ 1, s, hidden }, .dtype = dt } };

    if (few) {
        const gd = gu_d.?;
        const dd = dn_d.?;
        const bm = opt_bm;
        const t_grp0 = if (prof_opt != null and tkg_noidx == null and tkg == null) ForwardProfile.nowNs() else 0;
        const grp: [3]Array = if (tkg_noidx) |tk| .{ tk[1], tk[2], tk[3] } else if (tkg) |tk| .{ tk[2], tk[3], tk[4] } else try groupPicksWidth(g, try g.reshape(picks[0], &.{n}), cfg.num_experts, bm);
        const sel = if (tkg_noidx != null) grp[0] else try g.reshape(picks[0], &.{n});
        if (prof_opt) |prof| if (tkg_noidx == null and tkg == null) {
            ForwardProfile.syncEval(&.{ grp[0], grp[1], grp[2] });
            prof.moe_route_ns += ForwardProfile.nowNs() - t_grp0;
        };
        const max_tiles = ops.shape(grp[0])[0];
        const gu_scale = if (L.gate_up_scale.ctx != null) L.gate_up_scale else caps;
        const gu_scaled: TArg = .{ .int = @intFromBool(L.gate_up_scale.ctx != null) };
        const act_out: [1]Out = .{.{ .shape = &.{ n, 1, inter }, .dtype = dt }};
        const t_few_u0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const x_in = if (gd.rot_h > 0) try rotateHint8Arr(g, m.x, gd.rot_h, dt) else m.x;
        const elig_ups_8l_fp4 = (gd.fmt == 0 and gd.bits == 4 and gd.gs == 16) and gd.rot_h == 0 and @rem(hidden, 128) == 0 and @rem(inter, 4) == 0;
        const elig_ups_8l_i8 = gd.fmt == 4 and i8_8l != null and @rem(hidden, 128) == 0 and @rem(inter, 4) == 0;
        const use_ups_8l = (opt_mode == 42) and (elig_ups_8l_fp4 or elig_ups_8l_i8);
        const use_h4_lut = opt_mode == 42 and gd.fmt == 0 and dd.fmt == 0;
        if (i8_8l) |x| if (!(use_ups_8l and gd.fmt == 4) and !(use_dn_8l and dd.fmt == 4)) x.refused("its tiles need MOE_FEW_OPT=42 and int8 RF banks of widths they take");
        const dn: [1]Array = blk_dn: {
            const act = if (use_ups_8l) blk_u8: {
                const ups_kern = if (use_h4_lut) &ups_grp_8l_h4_kernel else &ups_grp_8l_kernel;
                const ups_row_groups = @divExact(inter, 4);
                const ups8_sgs = selectGroupSgs(ups_row_groups, opt_mode);
                const ups8_swap: c_int = if (@rem(ups_row_groups, ups8_sgs) == 0) 1 else 0;
                const ups8_grid: [3]c_int = if (ups8_swap != 0) .{ 32 * @divExact(ups_row_groups, ups8_sgs), ups8_sgs * max_tiles, 1 } else .{ 32 * max_tiles, ups_row_groups, 1 };
                break :blk_u8 try launchGrid(g, ups_kern, &.{ x_in, gd.wq, gd.ws, gd.wb, grp[0], grp[1], grp[2], gu_scale, caps }, 1, act_out, ups8_grid, .{ 32, ups8_sgs, 1 }, &.{
                    .{ "T", .{ .dtype = dt } },      .{ "K", .{ .int = hidden } },       .{ "I", .{ .int = inter } },
                    .{ "GS", .{ .int = gd.gs } },    .{ "FMT", TArg.by(if (gd.fmt == 4) i8_8l else null, .{ .int = gd.fmt }) }, .{ "BITS", .{ .int = gd.bits } },
                    .{ "S", .{ .dtype = gd.s_dt } },  .{ "SCALED", gu_scaled },            .{ "KSEL", .{ .int = top_k } },
                    .{ "BM", .{ .int = bm } },       .{ "ROT_H", .{ .int = 0 } },         .{ "SWAP_GRID", .{ .int = ups8_swap } },
                    .{ "SGS", .{ .int = ups8_sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
                });
            } else blk_u4: {
                const half_inter = @divExact(inter, 2);
                const fb_mode: u32 = if (opt_mode == 42) 5 else 0;
                const ups_sgs: c_int = selectGroupSgs(half_inter, fb_mode);
                const ups_grid: [3]c_int = .{ 32 * max_tiles, half_inter, 1 };
                break :blk_u4 try launchGrid(g, &ups_grp_kernel, &.{ x_in, gd.wq, gd.ws, gd.wb, grp[0], grp[1], grp[2], gu_scale, caps }, 1, act_out, ups_grid, .{ 32, ups_sgs, 1 }, &.{
                    .{ "T", .{ .dtype = dt } },           .{ "K", .{ .int = hidden } },       .{ "I", .{ .int = inter } },
                    .{ "GS", .{ .int = gd.gs } },         .{ "FMT", .{ .int = gd.fmt } },      .{ "BITS", .{ .int = gd.bits } },
                    .{ "S", .{ .dtype = gd.s_dt } },       .{ "SCALED", gu_scaled },             .{ "KSEL", .{ .int = top_k } },
                    .{ "BM", .{ .int = bm } },            .{ "ROT_H", .{ .int = 0 } },         .{ "SWAP_GRID", .{ .int = 0 } },
                    .{ "FP4_FAST", .{ .int = 0 } },       .{ "SGS", TArg.by(opt, .{ .int = ups_sgs }) },
                });
            };
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{act[0]});
                prof.moe_few_ups_ns += ForwardProfile.nowNs() - t_few_u0;
            }
            const t_few_d0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            const act_in = if (dd.rot_h > 0) try rotateHint8Arr(g, act[0], dd.rot_h, dt) else act[0];
            const dn_mono = if (use_dn_8l) blk_d8: {
                const dn_row_groups = @divExact(hidden, 8);
                const dn8_sgs = selectGroupSgs(dn_row_groups, opt_mode);
                const dn8_swap: c_int = if (@rem(dn_row_groups, dn8_sgs) == 0) 1 else 0;
                const dn8_grid: [3]c_int = if (dn8_swap != 0) .{ 32 * @divExact(dn_row_groups, dn8_sgs), dn8_sgs * max_tiles, 1 } else .{ 32 * max_tiles, dn_row_groups, 1 };
                const dn8_kern = if (use_h4_lut) &downs_grp_8l_h4_kernel else &downs_grp_8l_kernel;
                break :blk_d8 try launchGrid(g, dn8_kern, &.{ act_in, dd.wq, dd.ws, dd.wb, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n, 1, hidden }, .dtype = dt }}, dn8_grid, .{ 32, dn8_sgs, 1 }, &.{
                    .{ "T", .{ .dtype = dt } },          .{ "I", .{ .int = inter } },       .{ "D", .{ .int = hidden } },
                    .{ "GS", .{ .int = dd.gs } },        .{ "FMT", TArg.by(if (dd.fmt == 4) i8_8l else null, .{ .int = dd.fmt }) }, .{ "BITS", .{ .int = dd.bits } },
                    .{ "S", .{ .dtype = dd.s_dt } },      .{ "BM", .{ .int = bm } },         .{ "ROT_H", .{ .int = 0 } },
                    .{ "SWAP_GRID", .{ .int = dn8_swap } }, .{ "SGS", .{ .int = dn8_sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
                });
            } else blk_d4: {
                const qtr_hidden = @divExact(hidden, 4);
                const fb_mode: u32 = if (opt_mode == 42) 5 else 0;
                const dn_sgs: c_int = selectGroupSgs(qtr_hidden, fb_mode);
                const dn_grid: [3]c_int = .{ 32 * max_tiles, qtr_hidden, 1 };
                break :blk_d4 try launchGrid(g, &downs_grp_kernel, &.{ act_in, dd.wq, dd.ws, dd.wb, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n, 1, hidden }, .dtype = dt }}, dn_grid, .{ 32, dn_sgs, 1 }, &.{
                    .{ "T", .{ .dtype = dt } },           .{ "I", .{ .int = inter } },        .{ "D", .{ .int = hidden } },
                    .{ "GS", .{ .int = dd.gs } },         .{ "FMT", .{ .int = dd.fmt } },      .{ "BITS", .{ .int = dd.bits } },
                    .{ "S", .{ .dtype = dd.s_dt } },       .{ "BM", .{ .int = bm } },          .{ "ROT_H", .{ .int = 0 } },
                    .{ "SWAP_GRID", .{ .int = 0 } },      .{ "FP4_FAST", .{ .int = 0 } },      .{ "SGS", TArg.by(opt, .{ .int = dn_sgs }) },
                });
            };
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{dn_mono[0]});
                prof.moe_few_downs_ns += ForwardProfile.nowNs() - t_few_d0;
            }
            break :blk_dn dn_mono;
        };
        const sw = ops.shape(st)[2];
        const nslot = ops.shape(st)[0];
        const rps = @divExact(s, nslot);
        const is_open = open != null;
        const owc = if (is_open) registry.take(.OPEN_WIN_COMPACT) else null;
        const compact_open = owc != null;
        const open_mode: c_int = if (!is_open) 0 else if (compact_open) 2 else 1;
        const tree_parent: ?Array = if (open) |o| (if (o.tree) |t| t.parent else null) else null;
        const par = tree_parent orelse (if (consts != null and consts.?.zero_i32.ctx != null) consts.?.zero_i32 else try g.zeros(&.{1}, .int32));
        const off = sw - hidden;
        const n_col_tgs = @divTrunc(hidden + 31, 32);
        const win_threads = if (open_mode == 1) nslot * (kt - 1) * sw + s * off else if (open_mode == 2) s * off else nslot * (kt - 1) * off;
        const win_tgs = @divTrunc(win_threads + 255, 256);
        const total_threads = (n_col_tgs + win_tgs) * 256;
        const use_strided_ft = if (registry.take(.FEW_TAIL_STRIDED)) |fts| blk: {
            if (unitLast(kp) and unitLast(vp) and unitLast(m.op) and unitLast(st) and unitLast(m.residual) and isRowContiguous(dn[0]) and isRowContiguous(L.mlp_conv) and isRowContiguous(par) and isRowContiguous(weights)) break :blk true;
            fts.refused("an input whose last axis is not unit-strided, or a row-strided weight");
            break :blk false;
        } else false;
        const ft_kern = if (use_strided_ft) &few_tail_strided_kernel else &few_tail_kernel;
        const t_few_t0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const ft = try launch(g, ft_kern, &.{ dn[0], sel, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, kp, vp, m.op, par }, 3, .{
            tail_out[0],
            if (is_open) unused else tail_out[1],
            if (open_mode == 1) .{ .shape = &.{ nslot, kt - 1 + rps, sw }, .dtype = .float32 } else if (open_mode == 2) .{ .shape = &.{ nslot, rps, sw }, .dtype = .float32 } else .{ .shape = &.{ nslot, kt - 1, sw }, .dtype = .float32 },
        }, total_threads, 256, &.{
            .{ "T", .{ .dtype = dt } },
            .{ "WT", .{ .dtype = ops.dtype(L.mlp_conv) } },
            .{ "KSEL", .{ .int = top_k } },
            .{ "KT", .{ .int = kt } },
            .{ "SCALED", dn_scaled },
            .{ "OPEN", TArg.by(owc, .{ .int = open_mode }) },
            .{ "STATE", .{ .int = @intFromBool(!is_open) } },
            .{ "TREE", .{ .int = @intFromBool(tree_parent != null) } },
            .{ "PRE_SUMMED", .{ .int = 0 } },
        });
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{ ft[0], ft[1], ft[2] });
            prof.moe_few_tail_ns += ForwardProfile.nowNs() - t_few_t0;
        }
        if (open) |v| {
            v.window = try v.g.keep(ft[2]);
            v.st = if (compact_open) try v.g.keep(st) else .{};
            return .{ .h = ft[0], .state = st };
        }
        return .{ .h = ft[0], .state = ft[2], .xm = ft[1] };
    }

    if (moeWideRuns(g, dt, s, cfg, L)) {
        const pk = pk_opt.?;
        const flat = try g.reshape(picks[0], &.{n});
        const order = try g.argsort(flat, 0);
        const token = try g.call(mlx.mlx_floor_divide, .{ order, try g.astype(try g.scalar(@floatFromInt(top_k), .float32), ops.dtype(order)) });
        const sel = try g.take(flat, order, 0);
        const inverse = try g.argsort(order, 0);
        const rmap = try g.astype(token, .uint32);
        const bm: c_int = if (@divTrunc(n, @as(c_int, @intCast(cfg.num_experts))) < 48) 32 else 64;
        const tiles = try tileScan(g, sel, cfg.num_experts, bm);
        const act_wide = try moeWide(g, m.x, pk.gate_up, L.gate_up_scale, tiles, rmap, caps, true);
        const dn_wide = try moeWide(g, act_wide, pk.down, .{}, tiles, null, caps, false);
        const tree_parent: ?Array = if (open) |v| (if (v.tree) |tr| tr.parent else null) else null;
        const o = try pickSumWithTail(g, dn_wide, sel, inverse, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, top_k, L.down_scale.ctx != null, tree_parent, !need_full_xm);
        if (open) |v| {
            const nslot = ops.shape(st)[0];
            const rows = try g.astype(try g.concat(&.{ kp, vp, m.op, o[1] }, 2), .float32);
            v.window = try v.g.keep(try g.concat(&.{ st, try g.reshape(rows, &.{ nslot, @divExact(s, nslot), -1 }) }, 1));
            return .{ .h = o[0], .state = st };
        }
        return .{ .h = o[0], .state = try convState(g, st, kp, vp, m.op, o[1]), .xm = o[1] };
    }

    const can_fast_route = load == .prompt and n >= layers.sort_from and mlx.metalKernelsAvailable();
    // ROUTE_SORT (a prompt chunk of `layers.sort_from` pairs or more): GPU counting-sort routing (on unsorted M=8192
    // E=128 k=8 routing, MLX `layers.pairs` argsort is 0.425ms vs 1.379ms); 2 also emits the expert tiles.
    const route_sort = if (conc.any()) null else if (registry.take(.ROUTE_SORT)) |rs| blk: {
        if (!mlx.metalKernelsAvailable()) {
            rs.refused("no Metal kernels");
            break :blk null;
        }
        if (cfg.num_experts > 128) {
            rs.refused("more than 128 experts");
            break :blk null;
        }
        break :blk rs;
    } else null;
    const use_route_sort = route_sort != null;
    const use_route_order = can_fast_route and !use_route_sort and registry.fixedOn(.ROUTE_ORDER);
    const i8_e_pre = L.i8Experts();
    const has_rf_i8 = (i8_e_pre != null) or rf_scratch;
    const t_rord0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const rs_with_tiles: ?RouteSortTilesOut = if (fused_trs) |ft|
        .{ .sel = ft.sel, .token = ft.token, .inverse = ft.inv, .orig = ft.orig, .tiles = ft.tiles }
    else if (conc.any() and want_unsort)
        try routeSortWithTilesOrig(g, picks[0], s, top_k, cfg.num_experts, conc.bm)
    else if (conc.any())
        try routeSortWithTiles(g, picks[0], s, top_k, cfg.num_experts, conc.bm)
    else if (use_route_sort and route_sort.?.v == 2 and has_rf_i8 and open == null)
        try routeSortWithTiles(g, picks[0], s, top_k, cfg.num_experts, experts_i8.preferredGuBm(n))
    else
        null;
    const orig_opt: ?Array = if (rs_with_tiles) |rt| rt.orig else null;
    const rs_opt: ?[3]Array = if (rs_with_tiles) |rt|
        .{ rt.sel, rt.token, rt.inverse }
    else if (use_route_sort)
        try routeSort(g, picks[0], s, top_k, cfg.num_experts)
    else if (use_route_order)
        try routeFromOrder(g, picks[0], s, top_k)
    else
        null;
    const precomputed_tiles: ?ExpertTiles = if (rs_with_tiles) |rt| rt.tiles else null;
    const pairs_opt: ?layers.Pairs = if (rs_opt == null) try layers.pairs(g, cfg, m.x, picks[0]) else null;
    const sel: Array = if (rs_opt) |rs| rs[0] else pairs_opt.?.sel;
    const tok_opt: ?Array = if (rs_opt) |rs| rs[1] else pairs_opt.?.token;
    const inv_opt: ?Array = if (rs_opt) |rs| rs[2] else pairs_opt.?.inverse;
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{ sel, tok_opt orelse sel, inv_opt orelse sel });
        prof.moe_route_ns += ForwardProfile.nowNs() - t_rord0;
    }
    const sorted = inv_opt != null;
    // PF_INT8 level 2 / native HINT8 / NVFP4 RF scratch: both GEMMs on int8 (quantizing `m.x` if producer skipped `xq`).
    var fallback_act: ?w8a8.Act = null;
    defer if (fallback_act) |*fa| fa.deinit();
    // The concurrent down stored its rows in pick order (MOE_NARROW_V2's down with ORIG).
    var dn_unsorted = false;
    const dn_i8: ?Array = blk_i8: {
        const t = tok_opt orelse break :blk_i8 null;
        if (conc.nax != null) {
            const gd = gu_d.?;
            const dd = dn_d.?;
            const tiles_n = precomputed_tiles.?;
            const rmap_u32 = if (ops.dtype(t) == .uint32) try g.contiguous(t) else try g.contiguous(try g.astype(t, .uint32));
            const gu_scale = if (L.gate_up_scale.ctx != null) L.gate_up_scale else Array{};
            const v2_mode: u32 = if (v2) |x| x.u() else 0;
            const x_in = if (gd.rot_h > 0) try rotateHint8Arr(g, m.x, gd.rot_h, dt) else m.x;
            const act_n = try moeNaxNarrowV2(g, x_in, gd, gu_scale, tiles_n, rmap_u32, caps, true, v2_mode);
            const act_in = if (dd.rot_h > 0) try rotateHint8Arr(g, act_n, dd.rot_h, dt) else act_n;
            if (want_unsort) {
                dn_unsorted = true;
                break :blk_i8 try moeNaxNarrowV2Unsort(g, act_in, dd, tiles_n, orig_opt.?, caps, v2_mode);
            }
            break :blk_i8 try moeNaxNarrowV2(g, act_in, dd, .{}, tiles_n, null, caps, false, v2_mode);
        }
        const i8_e_opt = L.i8Experts();
        if (i8_e_opt == null and !rf_scratch and conc.i8 == null) break :blk_i8 null;
        const act_pair: [2]Array = if (m.xq.ctx != null) .{ m.xq, m.xs } else blk_q: {
            if (i8_e_opt) |i8_e| {
                if (!i8_e.rf or i8_e.gu_h != w8a8.BLOCK) break :blk_i8 null;
            }
            var x2 = try g.reshape(m.x, &.{ s, hidden });
            if (ops.dtype(x2) != .bfloat16 and ops.dtype(x2) != .float16) x2 = try g.astype(x2, .bfloat16);
            fallback_act = try w8a8.quantize(x2, g.s);
            break :blk_q .{ fallback_act.?.xq, fallback_act.?.xs };
        };
        if (i8_e_opt) |i8_e| {
            if (conc.i8 != null) break :blk_i8 (try experts_i8.runConcRfWithBanksTiles(g, L, cfg, i8_e.gate_up.*, i8_e.down.*, act_pair[0], act_pair[1], t, sel, caps, dt, conc.bm, precomputed_tiles))[2];
            break :blk_i8 try experts_i8.runWithTiles(g, L, cfg, act_pair[0], act_pair[1], t, sel, caps, dt, precomputed_tiles);
        }
        const pk = pk_opt orelse break :blk_i8 null;
        var gu_i8: layers.I8Bank = undefined;
        var dn_i8_bank: layers.I8Bank = undefined;
        // A non-core layer's scratch for this call: the plan's non-core scratch item counts it until it drops.
        var noncore: ?[2]layers.I8Bank = null;
        if (experts_i8.isLoopedCoreLayer(cfg, layer_idx) or experts_i8.hasCoreScratch(layer_idx)) {
            const need_conv = prof_opt != null and !experts_i8.hasCoreScratch(layer_idx);
            const t_conv0 = if (need_conv) ForwardProfile.nowNs() else 0;
            const pair = try experts_i8.getOrBuildCoreScratch(layer_idx, g.s, pk.gate_up, pk.down, hidden, inter);
            gu_i8 = pair[0];
            dn_i8_bank = pair[1];
            if (need_conv) if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{ gu_i8.q, gu_i8.s, dn_i8_bank.q, dn_i8_bank.s });
                const conv_dt = ForwardProfile.nowNs() - t_conv0;
                prof.moe_conv_ns += conv_dt;
                prof.conv_layers += 1;
                var act_b: usize = 0;
                var pk_b: usize = 0;
                _ = mlx.mlx_get_active_memory(&act_b);
                _ = mlx.mlx_get_peak_memory(&pk_b);
                log.info("[HINT8_PROF_CONV] layer={d} dt={d:.2}ms (act={d:.2}GB peak={d:.2}GB)\n", .{
                    layer_idx,
                    @as(f64, @floatFromInt(conv_dt)) / 1e6,
                    @as(f64, @floatFromInt(act_b)) / 1e9,
                    @as(f64, @floatFromInt(pk_b)) / 1e9,
                });
            };
        } else {
            const t_conv0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
            noncore = try experts_i8.buildNoncoreScratch(g.s, pk.gate_up, pk.down, hidden, inter);
            gu_i8 = noncore.?[0];
            dn_i8_bank = noncore.?[1];
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{ gu_i8.q, gu_i8.s, dn_i8_bank.q, dn_i8_bank.s });
                prof.moe_conv_ns += ForwardProfile.nowNs() - t_conv0;
                prof.conv_layers += 1;
            }
        }
        defer if (noncore) |*nc| experts_i8.dropNoncoreScratch(nc) else {
            experts_i8.deinitBank(&gu_i8);
            experts_i8.deinitBank(&dn_i8_bank);
        };
        if (conc.i8 != null) break :blk_i8 (try experts_i8.runConcRfWithBanksTiles(g, L, cfg, gu_i8, dn_i8_bank, act_pair[0], act_pair[1], t, sel, caps, dt, conc.bm, precomputed_tiles))[2];
        break :blk_i8 (try experts_i8.runRfWithBanksWithTiles(g, L, cfg, gu_i8, dn_i8_bank, act_pair[0], act_pair[1], t, sel, caps, dt, precomputed_tiles))[2];
    };
    if (prof_opt) |prof| {
        if (up == null and dn_i8 == null) {
            prof.nvfp4_visits += 1;
        } else if (up == null and dn_i8 != null) {
            prof.rf_visits += 1;
        }
    }

    const t_nvgu0 = if (prof_opt != null and dn_i8 == null and up == null) ForwardProfile.nowNs() else 0;
    const act: [1]Array = if (dn_i8 != null) .{.{}} else if (up) |u| .{u[0]} else blk: {
        const pk = pk_opt orelse return error.Inkling2UnsupportedLayout;
        // A prompt chunk's gate_up reads each sorted pair's row through its row map (the NAX gather's mapped kernel,
        // the same tile and bytes), so the pairs' rows are never written out. A verify or batched slots keep MLX's
        // gather and its bits.
        const rm = rowMapped(pk.gate_up);
        const mapped: ?Array = if (rm != null) tok_opt else null;
        // GU_ACT: the mapped gate_up and its activation as one launch.
        if (mapped) |t| if (registry.take(.GU_ACT)) |ga| {
            if (try gatherMappedAct(g, m.x, t, pk.gate_up, sel, if (L.gate_up_scale.ctx != null) L.gate_up_scale else null, caps)) |act_rows| {
                rm.?.served();
                ga.served();
                break :blk .{act_rows};
            }
            ga.refused("the NAX gather's epilogue refuses these rows (a layout or shape it does not take, or a gate_up not a multiple of 64)");
        };
        const by_map: ?Array = if (mapped) |t| try gatherMapped(g, m.x, t, pk.gate_up, sel) else null;
        if (rm) |x| {
            if (by_map != null) {
                x.served();
            } else if (mapped == null) {
                x.refused("the pairs are not sorted by expert");
            } else x.refused("the NAX gather refuses these rows");
        }
        const gathered_rows: Array = if (pairs_opt) |po|
            po.rows
        else
            try g.reshape(try g.take(try g.reshape(m.x, &.{ s, hidden }), tok_opt.?, 0), &.{ n, 1, hidden });
        const gu = by_map orelse try layers.gather(g, gathered_rows, pk.gate_up, sel, sorted);
        if (!floating(ops.dtype(gu))) return error.Inkling2StepDtype;
        break :blk .{try activation(g, gu, sel, if (L.gate_up_scale.ctx != null) L.gate_up_scale else caps, caps, L.gate_up_scale.ctx != null)};
    };
    if (prof_opt) |prof| if (dn_i8 == null and up == null) {
        ForwardProfile.syncEval(&.{act[0]});
        prof.moe_nvfp4_gu_ns += ForwardProfile.nowNs() - t_nvgu0;
    };

    // The down kernel's threadgroup holds every pick of its row and updates the conv state in-place.
    if (if (s == 1 and open == null and 32 * top_k <= sure_threads) dn_d else null) |dd| {
        const t_dn1_0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const st_sh = ops.shape(st);
        const act_in = if (dd.rot_h > 0) try rotateHint8Arr(g, act[0], dd.rot_h, dt) else act[0];
        const o = try launchGrid(g, &downs_kernel, &.{ act_in, dd.wq, dd.ws, dd.wb, sel, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, kp, vp, m.op }, 3, .{
            tail_out[0], tail_out[1], .{ .shape = &.{ st_sh[0], st_sh[1], st_sh[2] }, .dtype = .float32 },
        }, .{ 32, top_k, @divExact(hidden, bank_rows) }, .{ 32, top_k, 1 }, &.{
            .{ "T", .{ .dtype = dt } },     .{ "WT", .{ .dtype = ops.dtype(L.mlp_conv) } }, .{ "I", .{ .int = inter } },
            .{ "D", .{ .int = hidden } },   .{ "GS", .{ .int = dd.gs } },                    .{ "FMT", .{ .int = dd.fmt } },
            .{ "ROWS", .{ .int = bank_rows } }, .{ "KSEL", .{ .int = top_k } },              .{ "KT", .{ .int = kt } },
            .{ "BITS", .{ .int = dd.bits } }, .{ "S", .{ .dtype = dd.s_dt } },               .{ "SCALED", dn_scaled },
            .{ "TAIL", .{ .int = 1 } },     .{ "ROT_H", .{ .int = 0 } },
        });
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{ o[0], o[1], o[2] });
            prof.moe_few_downs_ns += ForwardProfile.nowNs() - t_dn1_0;
        }
        return .{ .h = o[0], .state = o[2], .xm = o[1] };
    }
    const o = blk: {
        const t_nvdn0 = if (prof_opt != null and dn_i8 == null) ForwardProfile.nowNs() else 0;
        const dn = dn_i8 orelse try layers.gather(g, act[0], (pk_opt orelse return error.Inkling2UnsupportedLayout).down, sel, sorted);
        if (prof_opt) |prof| if (dn_i8 == null) {
            ForwardProfile.syncEval(&.{dn});
            prof.moe_nvfp4_dn_ns += ForwardProfile.nowNs() - t_nvdn0;
        };
        if (!floating(ops.dtype(dn))) return error.Inkling2StepDtype;
        // Unsorted pairs sit in (row, pick) order already.
        const t_sum0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
        const inverse = inv_opt orelse try g.arange(0, @floatFromInt(n), 1, .uint32);
        if (open) |v| if (fti_ok) {
            const sw = ops.shape(st)[2];
            const rps = @divExact(s, conc_nslot);
            const owc = registry.take(.OPEN_WIN_COMPACT);
            const open_mode: c_int = if (owc != null) 2 else 1;
            const tree_parent: ?Array = if (v.tree) |tr| tr.parent else null;
            const par = tree_parent orelse (if (consts != null and consts.?.zero_i32.ctx != null) consts.?.zero_i32 else try g.zeros(&.{1}, .int32));
            const off = sw - hidden;
            const n_col_tgs = @divTrunc(hidden + 31, 32);
            const win_threads = if (open_mode == 1) conc_nslot * (kt - 1) * sw + s * off else s * off;
            const total_threads = (n_col_tgs + @divTrunc(win_threads + 255, 256)) * 256;
            // Pairs in pick order read their own rows; sorted pairs read back through INV (IDX: the sorted experts).
            const idx_ft = if (dn_unsorted) try g.reshape(picks[0], &.{n}) else sel;
            const fts = registry.take(.FEW_TAIL_STRIDED);
            const strided = fts != null and unitLast(kp) and unitLast(vp) and unitLast(m.op) and unitLast(st) and unitLast(m.residual) and isRowContiguous(dn) and isRowContiguous(idx_ft) and (dn_unsorted or isRowContiguous(inverse)) and isRowContiguous(L.mlp_conv) and isRowContiguous(par) and isRowContiguous(weights);
            if (fts) |x| if (!strided) x.refused("an input whose last axis is not unit-strided, or a row-strided weight");
            const ft_kern: *const Kernel = if (dn_unsorted)
                (if (strided) &few_tail_wide_strided_kernel else &few_tail_wide_kernel)
            else
                (if (strided) &few_tail_inv_strided_kernel else &few_tail_inv_kernel);
            const ins_unsort = [_]Array{ dn, idx_ft, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, kp, vp, m.op, par };
            const ins_inv = [_]Array{ dn, idx_ft, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, kp, vp, m.op, par, inverse };
            const ft = try launch(g, ft_kern, if (dn_unsorted) &ins_unsort else &ins_inv, 3, .{
                tail_out[0],
                unused,
                if (open_mode == 1) .{ .shape = &.{ conc_nslot, kt - 1 + rps, sw }, .dtype = .float32 } else .{ .shape = &.{ conc_nslot, rps, sw }, .dtype = .float32 },
            }, total_threads, 256, &.{
                .{ "T", .{ .dtype = dt } },
                .{ "WT", .{ .dtype = ops.dtype(L.mlp_conv) } },
                .{ "KSEL", .{ .int = top_k } },
                .{ "KT", .{ .int = kt } },
                .{ "SCALED", dn_scaled },
                .{ "OPEN", TArg.by(owc, .{ .int = open_mode }) },
                .{ "STATE", .{ .int = 0 } },
                .{ "TREE", .{ .int = @intFromBool(tree_parent != null) } },
                .{ "PRE_SUMMED", .{ .int = 0 } },
            });
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{ ft[0], ft[2] });
                prof.moe_sum_ns += ForwardProfile.nowNs() - t_sum0;
            }
            v.window = try v.g.keep(ft[2]);
            v.st = if (owc != null) try v.g.keep(st) else .{};
            return .{ .h = ft[0], .state = st };
        };
        // SUM_CSTATE (a prompt chunk past 64 rows, not a verify): the tiled sum keeps the conv state; a launch whose
        // shapes it does not take, or SUM_TILED / STATE_STRIDED off, is refused by name.
        const cstate = if (!need_full_xm) registry.take(.SUM_CSTATE) else null;
        const cstate_ok = if (cstate) |cs| blk_cs: {
            if (registry.fixedOn(.SUM_TILED) and registry.fixedOn(.STATE_STRIDED) and s >= kt - 1 and ops.shape(st)[0] == 1 and @rem(hidden, 256) == 0 and ops.shape(kp)[2] <= hidden and ops.shape(st)[2] == 2 * ops.shape(kp)[2] + 2 * hidden and mlx.metalKernelsAvailable() and unitLast(st) and unitLast(kp) and unitLast(vp) and unitLast(m.op)) break :blk_cs true;
            cs.refused("SUM_TILED or STATE_STRIDED off, or the conv state's layout");
            break :blk_cs false;
        } else false;
        if (cstate_ok) {
            const raw_s_tile: c_int = registry.fixed(.SUM_STILE);
            const s_tile: c_int = if (ops.dtype(dn) == .float32) @min(raw_s_tile, 29) else raw_s_tile;
            const sum_nst = try pickSumTiledNstWith(g, dn, sel, inverse, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, kp, vp, m.op, top_k, L.down_scale.ctx != null, s_tile, 0);
            if (prof_opt) |prof| {
                ForwardProfile.syncEval(&.{ sum_nst[0], sum_nst[1] });
                prof.moe_sum_ns += ForwardProfile.nowNs() - t_sum0;
            }
            return .{ .h = sum_nst[0], .state = sum_nst[1], .xm = .{} };
        }
        const tree_parent: ?Array = if (open) |v| (if (v.tree) |tr| tr.parent else null) else null;
        const sum_out = try pickSumWithTail(g, dn, sel, inverse, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, top_k, L.down_scale.ctx != null, tree_parent, !need_full_xm);
        if (prof_opt) |prof| {
            ForwardProfile.syncEval(&.{ sum_out[0], sum_out[1] });
            prof.moe_sum_ns += ForwardProfile.nowNs() - t_sum0;
        }
        break :blk sum_out;
    };
    if (open) |v| {
        const nslot = ops.shape(st)[0];
        const rows = try g.astype(try g.concat(&.{ kp, vp, m.op, o[1] }, 2), .float32);
        v.window = try v.g.keep(try g.concat(&.{ st, try g.reshape(rows, &.{ nslot, @divExact(s, nslot), -1 }) }, 1));
        return .{ .h = o[0], .state = st };
    }
    const t_cs0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const cs = try convState(g, st, kp, vp, m.op, o[1]);
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{cs});
        prof.conv_state_ns += ForwardProfile.nowNs() - t_cs0;
    }
    return .{ .h = o[0], .state = cs, .xm = o[1] };
}

/// A visit's conv state `[1, KT - 1, .]` f32 after its rows: the last KT - 1 rows of the old state `st` followed
/// by the rows' conv inputs `[kp | vp | op | xm]`. With a state per row (`[S, KT - 1, .]`, batched slots) each moves
/// on by its own row.
pub fn convState(g: *Graph, st: Array, kp: Array, vp: Array, op: Array, xm: Array) !Array {
    const sh = ops.shape(st);
    if (registry.fixedOn(.STATE_STRIDED) and mlx.streamIsGpu(g.s) and enabled() and unitLast(st) and unitLast(kp) and unitLast(vp) and unitLast(op) and unitLast(xm)) {
        const state = try launch(g, &state_strided_kernel, &.{ st, kp, vp, op, xm }, 1, .{.{ .shape = &.{ sh[0], sh[1], sh[2] }, .dtype = .float32 }}, sh[0] * sh[1] * sh[2], 64, &.{.{ "KT", .{ .int = sh[1] + 1 } }});
        return state[0];
    }
    const s_rows = ops.shape(kp)[1];
    if (sh[0] == 1 and s_rows > sh[1] and ops.shape(xm)[1] == s_rows) {
        const lo = s_rows - sh[1];
        const kp_t = try g.sliceAxis(kp, 1, lo, s_rows);
        const vp_t = try g.sliceAxis(vp, 1, lo, s_rows);
        const op_t = try g.sliceAxis(op, 1, lo, s_rows);
        const xm_t = try g.sliceAxis(xm, 1, lo, s_rows);
        const state = try launch(g, &state_kernel, &.{ st, kp_t, vp_t, op_t, xm_t }, 1, .{.{ .shape = &.{ sh[0], sh[1], sh[2] }, .dtype = .float32 }}, sh[0] * sh[1] * sh[2], 64, &.{.{ "KT", .{ .int = sh[1] + 1 } }});
        return state[0];
    }
    const state = try launch(g, &state_kernel, &.{ st, kp, vp, op, xm }, 1, .{.{ .shape = &.{ sh[0], sh[1], sh[2] }, .dtype = .float32 }}, sh[0] * sh[1] * sh[2], 64, &.{.{ "KT", .{ .int = sh[1] + 1 } }});
    return state[0];
}

/// One visit of one sequence's rows `[1, S, D]`: `layers.layerForward`, or null where the kernels do not run (nothing
/// is appended then). `bank` is the last pass's bank and normed output on a later loop pass; `open` a draft verify's
/// visit; `cut` > 0 asks for the conv state after that many rows. Batched slots (`c.slots` > 1) are the rows, each a
/// sequence of its own with its own cache and conv state.
/// One visit of one sequence's rows `[1, S, D]` with explicit physical `layer_idx`.
pub fn visitWithLayer(c: *block.Ctx, L: *const Layer, layer_idx: u32, w: *const Body, h: Array, blocks: ?Array, bank: ?[2]Array, open: ?*Open, cut: c_int) !?layers.Post {
    const g = c.g;
    const cfg = &w.cfg;
    if (!runs(g, L, cfg, h)) return null;
    // The layer's facts every lever's gate reads in this visit: its attention kind, its experts' banks, the loop's
    // boundary and its sliding ring. Outside a forward (a kernel test) no record is entered.
    var layer_fwd: registry.Fwd = undefined;
    const fwd_prev = registry.current();
    if (fwd_prev) |fwd| {
        checkRecord(fwd, c, h, open != null);
        layer_fwd = registry.narrow(.{
            .global = L.global,
            .sliding = !L.global,
            .rf_banks = L.experts == .hint8_rf,
            .boundary = L.boundary,
            .ring = !L.global and cfg.sliding_window > 0 and cfg.ring > 0,
        });
        _ = registry.enter(&layer_fwd);
    }
    defer registry.leave(fwd_prev);
    const prof_opt = active_prof;
    if (prof_opt) |prof| prof.visits += 1;
    const batch = c.slots > 1 and c.rows == 1;
    const held = if (c.slots > 1)
        try slot_state.get(c, .conv)
    else
        try kv.state(c, .conv);
    const st = held orelse try g.zeros(&.{ c.slots, @intCast(cfg.sconv_kernel - 1), @intCast(2 * cfg.kvDim() + 2 * cfg.hidden_size) }, .float32);
    const load = Load.of(c.mode);
    const t_pre0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const f = try preAt(g, load, L, w, h, blocks, bank);
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{ f.proj[0], f.proj[1], f.proj[2], f.proj[3], f.proj[4], f.proj[5], f.normed });
        prof.pre_ns += ForwardProfile.nowNs() - t_pre0;
    }
    const total = @as(c_int, @intCast(c.offset())) + 1;
    const one = c.rows == 1 and !batch;
    const offset: c_int = @intCast(c.offset());
    const q8_all = !L.global or (offset + c.rows <= @as(c_int, @intCast(cfg.log_n_floor)));
    const o_dt = ops.dtype(h);
    const fuse = open == null and ((one and layerOFormat(L, o_dt) != null) or (!batch and (pf_int8.takesO(g, load, L, c.rows, o_dt) or hint8_trunk.takesO(g, load, cfg, L, c.rows, o_dt))));
    // GATE_INLINE (a prompt chunk past 64 rows on the fused output projection): the prep skips the gate, whose sigmoid
    // the int8 quantize computes inline from the raw gate projection.
    const gi: pf_int8.GateInline = if (fuse) if (registry.take(.GATE_INLINE)) |lv| blk: {
        if (!unitLast(f.proj[1])) {
            lv.refused("the raw gate projection is not unit-strided");
            break :blk null;
        }
        if (!(pf_int8.takesO(g, load, L, c.rows, o_dt) or hint8_trunk.canGatedAct(cfg, L))) {
            lv.refused("no int8 output projection quantizes the gated rows");
            break :blk null;
        }
        break :blk lv;
    } else null else null;
    const tree_parent: ?Array = if (open) |o| (if (o.tree) |t| t.parent else null) else null;
    const skip_decode_bias: bool = if (one and L.global and !fuse and total > 4096 and c.cache_ops != null and c.caches.len > 0) blk_sb: {
        var pv = kv.view(c, c.cache(), c.layer) catch break :blk_sb false;
        defer kv.release(c, &pv);
        if (pv.bits != 0 or pv.k_q.ctx != null or pv.v_q.ctx != null or pv.k.ctx == null or pv.v.ctx == null) break :blk_sb false;
        break :blk_sb slotsRuns(g, cfg, o_dt, &.{.{ .ctx = pv.k.ctx }}, &.{.{ .ctx = pv.v.ctx }});
    } else false;
    const t_prep0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const p = (try prepWithConstsOpts(g, L, cfg, &w.consts, &f.proj, f.dyn, st, if (one and L.global) layers.stepTau(cfg, total) else 1.0, if (one and !skip_decode_bias) keysSeen(L, cfg, total) else 0, tree_parent, offset, q8_all, gi != null)) orelse return null;
    if (gi) |lv| if (!p.gate_is_gp) lv.refused("the vec4 prep does not serve these rows: the gate is materialized");
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{ p.q, p.k, p.v, p.gate, p.bias, p.rel });
        prof.prep_ns += ForwardProfile.nowNs() - t_prep0;
    }
    const t_att0 = if (prof_opt != null) ForwardProfile.nowNs() else 0;
    const read = if (batch) try attendSlots(c, L, cfg, &w.consts, &p, f.proj[3]) else try attend(c, L, cfg, &w.consts, &p, f.proj[3], open, fuse);
    if (prof_opt) |prof| {
        ForwardProfile.syncEval(&.{read});
        const dt_att = ForwardProfile.nowNs() - t_att0;
        if (L.global) {
            prof.attend_global_ns += dt_att;
            prof.global_visits += 1;
        } else {
            prof.attend_slide_ns += dt_att;
            prof.slide_visits += 1;
        }
    }
    const m = try midAtLayer(g, load, L, layer_idx, w, read, if (fuse) p.gate else null, h, f.normed, blocks, st, f.messages, tree_parent, if (fuse and p.gate_is_gp) gi else null);
    const t = try expertsWithConsts(g, load, L, layer_idx, cfg, &w.consts, &m, f.proj[4], f.proj[5], st, open, (cut != 0) or (open != null));
    // Built before the state moves on: `held` is the cache's, and replacing the state frees it.
    const at_cut: Array = if (cut == 0 or open != null or batch) .{} else blk: {
        // Only the K - 1 rows before the cut reach its state: a slice of them, never a copy of the chunk's rows.
        const lo: c_int = @max(0, cut - @as(c_int, @intCast(cfg.sconv_kernel - 1)));
        var rows: [4]Array = undefined;
        for (&rows, [_]Array{ f.proj[4], f.proj[5], m.op, t.xm }) |*x, all| x.* = try g.sliceAxis(all, 1, lo, cut);
        break :blk try convState(g, st, rows[0], rows[1], rows[2], rows[3]);
    };
    if (open == null) {
        if (batch) try slot_state.put(c, .conv, t.state) else try kv.setState(c, .conv, t.state);
    }
    return .{ .h = t.h, .blocks = m.blocks, .cut = at_cut };
}

/// A test build's check that the running forward's record is this visit's: every lever's gate reads its rows, phase
/// and verify where the kernels read the visit's own (`h`'s rows, `c.mode`, `open`).
fn checkRecord(fwd: *const registry.Fwd, c: *const block.Ctx, h: Array, verify: bool) void {
    if (!builtin.is_test) return;
    const rows: u32 = @intCast(ops.shape(h)[1]);
    const prompt = Load.of(c.mode) == .prompt;
    if (fwd.rows != rows or fwd.phase == .any or (fwd.phase == .prompt) != prompt or fwd.verify != verify) {
        std.debug.panic("inkling2_hint8: the forward's record (rows {d}, {s}, verify {d}) is not the visit's (rows {d}, {s}, verify {d})", .{ fwd.rows, @tagName(fwd.phase), @intFromBool(fwd.verify), rows, if (prompt) "prompt" else "step", @intFromBool(verify) });
    }
}

pub fn visit(c: *block.Ctx, L: *const Layer, w: *const Body, h: Array, blocks: ?Array, bank: ?[2]Array, open: ?*Open, cut: c_int) !?layers.Post {
    const visits = w.cfg.visits();
    const layer_idx: u32 = if (c.layer < visits) w.cfg.visit(c.layer).layer else w.cfg.core_end + (c.layer - visits);
    return visitWithLayer(c, L, layer_idx, w, h, blocks, bank, open, cut);
}

/// Per-lane sampling parameters for GPU-side tree selection + acceptance (`sampleAndAcceptTree`).
pub const SampleLane = struct {
    /// <= 0 = greedy argmax; > 0 = sampled at this temperature.
    temperature: f32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    seed: u64 = 0,
    accept_cap: u32 = 15,
    stops: []const u32 = &.{},
};

/// Optional sparse-16 draft tree proposal inputs for sampled multi-child tree rejection.
pub const SampleTreeIn = struct {
    tmeta: Array,
    cands: Array,
    next_q: Array,
    draws: Array,
    r: c_int,
    k: c_int,
};

/// The stop ids a lane's accept holds (`STOPS [B, 16]` in `accept_tree.metal` and `accept_tree_greedy.metal`). A round
/// whose forward carries more distinct stop ids is refused before it drafts (`engine.stopsFit`).
pub const max_stop_ids = 16;

fn buildCapAndStops(g: *Graph, lanes: []const SampleLane, stops: []const u32) !struct { cap_arr: Array, stop_arr: Array, nstop_arr: Array } {
    if (lanes.len > max_slots) return error.TooManySlots;
    const b: c_int = @intCast(lanes.len);
    var caps: [max_slots]u32 = undefined;
    var stop_buf: [max_slots * max_stop_ids]i32 = @splat(-1);
    var nstop_buf: [max_slots]u32 = @splat(0);
    var any_lane_stops = false;
    for (lanes) |l| {
        if (l.stops.len > 0) {
            any_lane_stops = true;
            break;
        }
    }
    for (lanes, 0..) |l, i| {
        caps[i] = l.accept_cap;
        const lane_stops = if (any_lane_stops) l.stops else stops;
        if (lane_stops.len > max_stop_ids) return error.Inkling2TooManyStopIds;
        const n_stops: usize = lane_stops.len;
        nstop_buf[i] = @intCast(n_stops);
        const row_off = i * max_stop_ids;
        for (lane_stops[0..n_stops], stop_buf[row_off .. row_off + n_stops]) |s_id, *dst| dst.* = @intCast(s_id);
    }
    return .{
        .cap_arr = try g.fromSlice(u32, caps[0..lanes.len], &.{b}),
        .stop_arr = try g.fromSlice(i32, stop_buf[0 .. lanes.len * max_stop_ids], &.{ b, max_stop_ids }),
        .nstop_arr = try g.fromSlice(u32, nstop_buf[0..lanes.len], &.{b}),
    };
}

fn acceptTreeGreedyFromMass(
    g: *Graph,
    tokens: Array,
    parent: Array,
    pmass: Array,
    lanes: []const SampleLane,
    w: c_int,
    stops: []const u32,
    shards: c_int,
) !Array {
    if (lanes.len > max_slots) return error.TooManySlots;
    const b: c_int = @intCast(lanes.len);
    const cs = try buildCapAndStops(g, lanes, stops);
    return (try launchGrid(g, &accept_tree_greedy_kernel, &.{ tokens, parent, pmass, cs.cap_arr, cs.stop_arr, cs.nstop_arr }, 1, .{.{ .shape = &.{ b, 2 + 2 * w }, .dtype = .int32 }}, .{ b, 1, 1 }, .{ 1, 1, 1 }, &.{
        .{ "W", .{ .int = w } },
        .{ "SHARDS", .{ .int = shards } },
    }))[0];
}

/// Fused GPU-side token selection (greedy argmax or exact temperature/top-k/top-p/min-p + multi-child sparse-16
/// rejection sampling) + tree walk for `B` lanes of `w` verify rows each over `logits` `[B * w, stride]`.
/// Returns `RESULT [B, 2 + 2 * w]` int32: `{ accepted, next_token, path_rows[0..w-1], emitted_tokens[0..w-1] }`.
pub fn sampleAndAcceptTree(
    g: *Graph,
    logits: Array,
    vocab: c_int,
    suppress_mask: Array,
    tokens: Array,
    parent: Array,
    lanes: []const SampleLane,
    w: c_int,
    stops: []const u32,
    tree_in: ?SampleTreeIn,
) !Array {
    if (lanes.len > max_slots) return error.TooManySlots;
    const b: c_int = @intCast(lanes.len);
    const total_rows: c_int = b * w;
    const flat_logits = try g.reshape(logits, &.{ total_rows, -1 });
    const stride = ops.shape(flat_logits)[1];
    const dt = ops.dtype(flat_logits);
    const has_mask = suppress_mask.ctx != null;
    const mask = if (has_mask) suppress_mask else try g.zeros(&.{1}, .bool_);

    var lp: [max_slots * 4]f32 = undefined;
    var seeds: [max_slots * 2]u32 = undefined;
    var all_greedy = true;
    for (lanes, 0..) |l, i| {
        if (l.temperature > 0.0) all_greedy = false;
        lp[i * 4 + 0] = l.temperature;
        lp[i * 4 + 1] = @floatFromInt(l.top_k);
        lp[i * 4 + 2] = l.top_p;
        lp[i * 4 + 3] = l.min_p;
        seeds[i * 2 + 0] = @truncate(l.seed);
        seeds[i * 2 + 1] = @truncate(l.seed >> 32);
    }
    const lparams = try g.fromSlice(f32, lp[0 .. lanes.len * 4], &.{ b, 4 });

    const shards: c_int = 16;
    const pmass = (try launchGrid(g, &sample_mass_kernel, &.{ flat_logits, mask, lparams }, 1, .{.{ .shape = &.{ total_rows, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "V", .{ .int = vocab } },
        .{ "STRIDE", .{ .int = stride } },
        .{ "SHARDS", .{ .int = shards } },
        .{ "W", .{ .int = w } },
        .{ "MASK", .{ .int = @intFromBool(has_mask) } },
    }))[0];

    // GREEDY_ACCEPT_2K (a drafter's greedy verify): the accept from the mass kernel's argmaxes.
    if (all_greedy) if (registry.take(.GREEDY_ACCEPT_2K) != null) {
        return acceptTreeGreedyFromMass(g, tokens, parent, pmass, lanes, w, stops, shards);
    };

    const cs = try buildCapAndStops(g, lanes, stops);
    const cap_arr = cs.cap_arr;
    const stop_arr = cs.stop_arr;
    const nstop_arr = cs.nstop_arr;

    const seed_arr = try g.fromSlice(u32, seeds[0 .. lanes.len * 2], &.{ b, 2 });
    const vrow = (try launchGrid(g, &sample_search_kernel, &.{ flat_logits, mask, lparams, pmass }, 1, .{.{ .shape = &.{ total_rows, 4 }, .dtype = .float32 }}, .{ 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "V", .{ .int = vocab } },
        .{ "STRIDE", .{ .int = stride } },
        .{ "SHARDS", .{ .int = shards } },
        .{ "W", .{ .int = w } },
        .{ "MASK", .{ .int = @intFromBool(has_mask) } },
    }))[0];

    const has_tree = tree_in != null;
    const ti: SampleTreeIn = tree_in orelse .{
        .tmeta = try g.zeros(&.{ total_rows, 2 }, .int32),
        .cands = try g.zeros(&.{ 1, 1, 1 }, .int32),
        .next_q = try g.zeros(&.{ 1, 1, 1 }, .float32),
        .draws = try g.zeros(&.{ total_rows, 4 }, .uint8),
        .r = 1,
        .k = 1,
    };
    const selected = (try launchGrid(g, &sample_draw_kernel, &.{ flat_logits, mask, lparams, vrow, seed_arr, ti.tmeta, ti.cands, ti.next_q, ti.draws }, 1, .{.{ .shape = &.{total_rows}, .dtype = .int32 }}, .{ 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "V", .{ .int = vocab } },
        .{ "STRIDE", .{ .int = stride } },
        .{ "W", .{ .int = w } },
        .{ "MASK", .{ .int = @intFromBool(has_mask) } },
        .{ "TREE", .{ .int = @intFromBool(has_tree) } },
        .{ "R", .{ .int = ti.r } },
        .{ "K", .{ .int = ti.k } },
    }))[0];

    return (try launchGrid(g, &accept_tree_kernel, &.{ tokens, parent, selected, cap_arr, stop_arr, nstop_arr }, 1, .{.{ .shape = &.{ b, 2 + 2 * w }, .dtype = .int32 }}, .{ b, 1, 1 }, .{ 1, 1, 1 }, &.{
        .{ "W", .{ .int = w } },
    }))[0];
}

// ── tests ──

// Bar: a launch wider than the pipeline takes is refused as `ThreadLimit` at its first dispatch with no MLX error
// left behind.
test "gpu-h8: kernels: a threadgroup past the pipeline's limit is refused by name" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const n = 4096;
    const x = try g.ones(&.{n}, .float32);
    const out: [1]Out = .{.{ .shape = &.{n}, .dtype = .float32 }};
    const targs: TArgs = &.{.{ "T", .{ .dtype = .float32 } }};
    // 2048 threads a group: past every Apple GPU.
    try std.testing.expectError(error.ThreadLimit, launch(&g, &gated_kernel, &.{ x, x }, 1, out, n, 2048, targs));
    try std.testing.expect(!mlx.errorPending());
    const y = try launch(&g, &gated_kernel, &.{ x, x }, 1, out, n, 64, targs);
    try ops.eval(y[0]);
}

// Bar (map: process latches, `stream_threads`): a refused stream launch narrows through the widths that tile the
// stream until none is left, for that launch only: the next launch starts from the widest group again.
test "mlx-free: kernels: a refused stream threadgroup narrows that launch only, with no process latch" {
    var seen: [8]c_int = undefined;
    var count: usize = 0;
    var cap: u32 = stream_threads;
    while (true) {
        seen[count] = streamGroupBelow(cap, 2304).?;
        count += 1;
        if (count == seen.len) break;
        cap = narrower(cap, 2304) orelse break;
    }
    try std.testing.expectEqualSlices(c_int, &.{ 768, 576, 384, 288, 256, 192, 128, 96 }, seen[0..count]);
    try std.testing.expectEqual(@as(?c_int, 768), streamGroup(2304));
    try std.testing.expect(streamGroupBelow(64, 64).? == 64 and narrower(64, 64).? == 32 and streamGroupBelow(32, 64).? == 32 and narrower(32, 64) == null);
}

test "mlx-free: pipeline record: a scalar input parses to no dimensions; a malformed line is an error, not a record's end" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = (try parseRecordLine(a, "msv_inkling2_relsplit\t96,8,1\t96,1,1\tT=d12;D=i128;F=f1;\t12:1x24x8x128;10:;\t10:1x192x2;")).?;
    try std.testing.expectEqual(@as(usize, 2), r.ins.len);
    try std.testing.expectEqual(@as(usize, 0), r.ins[1].shape.len);
    try std.testing.expectEqual(@as(usize, 4), r.ins[0].shape.len);
    try std.testing.expectEqual(@as(usize, 3), r.targs.len);
    try std.testing.expectError(error.PipelineRecordLine, parseRecordLine(a, "msv_inkling2_relsplit\t96,8"));
    try std.testing.expect((try parseRecordLine(a, "msv_not_a_kernel\t1,1,1")) == null);
}

// Bar (map: TestMain paths): the row norm is STREAM_ROW's path, taken on a prompt chunk past `small_rows` at a
// threadgroup wide enough; STREAM_ROW=0 serves main's threadgroups a row, as only a test build could select before.
test "mlx-free: kernels: only a prompt chunk is a prompt's load; the row norm is STREAM_ROW's, past 32 rows at a threadgroup wide enough" {
    defer registry.testReset();
    try std.testing.expectEqual(Load.prompt, Load.of(.prefill));
    for ([_]abi.Mode{ .decode, .verify, .batched_rows }) |m| try std.testing.expectEqual(Load.step, Load.of(m));
    const scope = registry.testScope();
    defer scope.end();
    var wide: registry.Fwd = .{ .phase = .prompt, .rows = 512 };
    var prev = registry.enter(&wide);
    try std.testing.expect(streamRow(2304, 768) != null);
    // Narrowed to 288 threads a thread would keep 8 elements of a row: refused, the D / TG grid serves it.
    try std.testing.expect(streamRow(2304, 288) == null);
    registry.testBool(.STREAM_ROW, false);
    try std.testing.expect(streamRow(2304, 768) == null);
    registry.testSet(.STREAM_ROW, null);
    registry.leave(prev);
    var few: registry.Fwd = .{ .phase = .prompt, .rows = small_rows };
    prev = registry.enter(&few);
    try std.testing.expect(streamRow(2304, 768) == null);
    registry.leave(prev);
    var step: registry.Fwd = .{ .phase = .step, .rows = 512, .verify = true };
    prev = registry.enter(&step);
    try std.testing.expect(streamRow(2304, 768) == null);
    registry.leave(prev);
}

test "mlx-free: kernels: an int8 output needs a binding to the reference quantizer" {
    // An int8 output on a kernel with no binding is refused; a declared one is not.
    try std.testing.expect(contractRefusal(&pre_kernel, &.{.{ .shape = &.{1}, .dtype = .int8 }}) != null);
    try std.testing.expect(contractRefusal(&pre_rq_kernel, &.{.{ .shape = &.{1}, .dtype = .int8 }}) == null);
}

const binding_plant_ins = [_][*:0]const u8{ "X0", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10", "X11", "X12", "X13", "X14", "X15", "X16", "X17", "X18", "X19", "X20", "X21", "X22", "X23", "X24", "X25", "X26", "X27", "X28", "X29" };

test "mlx-free: kernels: a launch of a kernel that declares more buffers than Metal's 31 is refused" {
    // 30 inputs and one output fit; 30 inputs and two outputs do not.
    const fits: Kernel = .{ .slot = kernelSlot("kernels.test_binding_fits"), .rows = &.{.FUSED}, .name = "plant_fits", .ins = &binding_plant_ins, .outs = &.{"Y"}, .source = "Y[0] = X0[0];" };
    try std.testing.expect(contractRefusal(&fits, &.{.{ .shape = &.{1}, .dtype = .float32 }}) == null);
    const big: Kernel = .{ .slot = kernelSlot("kernels.test_binding_plant"), .rows = &.{.FUSED}, .name = "plant_bind", .ins = &binding_plant_ins, .outs = &.{ "Y", "Z" }, .source = "Y[0] = X0[0]; Z[0] = X1[0];" };
    try std.testing.expect(contractRefusal(&big, &.{ .{ .shape = &.{1}, .dtype = .float32 }, .{ .shape = &.{1}, .dtype = .float32 } }) != null);
}

test "mlx-free: kernels: every plugin kernel has owners, and every kernel its own slot" {
    for (all_kernels, 0..) |k, i| {
        if (k.origin == .plugin) try std.testing.expect(k.rows.len > 0);
        for (all_kernels[i + 1 ..]) |o| try std.testing.expect(o.slot != k.slot);
    }
    try std.testing.expect(all_kernels.len >= 120);
}

test "gpu-h8: kernels.routeSort matches layers.pairs bijection and pickSumWith" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const st = mlx.gpuStream();
    var g = Graph.init(a, st);
    defer g.deinit();

    const s_rows: c_int = 256;
    const top_k: c_int = 8;
    const n_exp: u32 = 128;
    const n: usize = @intCast(s_rows * top_k);
    const ids_host = try a.alloc(u32, n);
    defer a.free(ids_host);
    var prng = std.Random.DefaultPrng.init(0x5077);
    const rng = prng.random();
    for (ids_host) |*dst| dst.* = rng.intRangeLessThan(u32, 0, n_exp);

    const idx = try g.fromSlice(u32, ids_host, &.{ 1, s_rows, top_k });
    const dummy_x = try g.zeros(&.{ 1, s_rows, 64 }, .bfloat16);
    var cfg: Config = undefined;
    cfg.top_k = top_k;
    cfg.num_experts = n_exp;
    const ref_pairs = try layers.pairs(&g, &cfg, dummy_x, idx);
    const rs = try routeSort(&g, idx, s_rows, top_k, n_exp);

    const sel_f = try g.astype(rs[0], .uint32);
    const tok_f = try g.astype(rs[1], .uint32);
    const inv_f = try g.astype(rs[2], .uint32);
    const ref_sel_f = try g.astype(ref_pairs.sel, .uint32);
    try ops.evalMany(&.{ sel_f, tok_f, inv_f, ref_sel_f });

    const sel_got = (mlx.mlx_array_data_uint32(sel_f) orelse return error.NoData)[0..n];
    const tok_got = (mlx.mlx_array_data_uint32(tok_f) orelse return error.NoData)[0..n];
    const inv_got = (mlx.mlx_array_data_uint32(inv_f) orelse return error.NoData)[0..n];
    const ref_sel = (mlx.mlx_array_data_uint32(ref_sel_f) orelse return error.NoData)[0..n];

    // Identical sorted expert multiset (`sel` is ascending and matches `ref_sel` elementwise).
    try std.testing.expectEqualSlices(u32, ref_sel, sel_got);
    // Exact bijection: `inv[p]` is unique in `0..n`, `sel[inv[p]] == ids_host[p]`, `tok[inv[p]] == p / top_k`.
    const seen = try a.alloc(bool, n);
    defer a.free(seen);
    @memset(seen, false);
    for (0..n) |p| {
        const dst = inv_got[p];
        try std.testing.expect(dst < n);
        try std.testing.expect(!seen[dst]);
        seen[dst] = true;
        try std.testing.expectEqual(ids_host[p], sel_got[dst]);
        try std.testing.expectEqual(@as(u32, @intCast(p / @as(usize, @intCast(top_k)))), tok_got[dst]);
    }

    // Verify routeFromOrder matches layers.pairs bijection and sorted selection bit-for-bit.
    const rfo = try routeFromOrder(&g, idx, s_rows, top_k);
    const rfo_sel = try g.astype(rfo[0], .uint32);
    const rfo_tok = try g.astype(rfo[1], .uint32);
    const rfo_inv = try g.astype(rfo[2], .uint32);
    try ops.evalMany(&.{ rfo_sel, rfo_tok, rfo_inv });
    const r_sel = (mlx.mlx_array_data_uint32(rfo_sel) orelse return error.NoData)[0..n];
    const r_tok = (mlx.mlx_array_data_uint32(rfo_tok) orelse return error.NoData)[0..n];
    const r_inv = (mlx.mlx_array_data_uint32(rfo_inv) orelse return error.NoData)[0..n];
    try std.testing.expectEqualSlices(u32, ref_sel, r_sel);
    @memset(seen, false);
    for (0..n) |p| {
        const dst = r_inv[p];
        try std.testing.expect(dst < n);
        try std.testing.expect(!seen[dst]);
        seen[dst] = true;
        try std.testing.expectEqual(ids_host[p], r_sel[dst]);
        try std.testing.expectEqual(@as(u32, @intCast(p / @as(usize, @intCast(top_k)))), r_tok[dst]);
    }
}

// Bar (map rows 79-84, 86, 91): each kernel lever reads the registry's resolved value; a test sets one through the
// registry's resolve (`testInt`/`testBool`), so a test cannot serve a value the registry refuses.
test "mlx-free: kernel levers read the resolved settings" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    try std.testing.expectEqual(@as(?c_int, 288), vec4Tg(1, 2304));
    try std.testing.expectEqual(@as(?c_int, null), vec4Tg(1, 256));
    try std.testing.expectEqual(@as(?c_int, 192), vec4Tg(2, 2304));
    try std.testing.expectEqual(@as(?c_int, null), vec4Tg(0, 2304));
    var f: registry.Fwd = .{ .phase = .prompt, .rows = 128 };
    const prev = registry.enter(&f);
    defer registry.leave(prev);
    try std.testing.expectEqual(@as(c_int, 288), vec4Stream(2304).?.tg);
    registry.testInt(.STREAM_VEC4, 2);
    try std.testing.expectEqual(@as(c_int, 192), vec4Stream(2304).?.tg);
    registry.testInt(.STREAM_VEC4, 0);
    try std.testing.expect(vec4Stream(2304) == null);
    try std.testing.expectEqual(@as(i32, 128), registry.fixed(.PREP_TG));
    registry.testInt(.PREP_TG, 256);
    try std.testing.expectEqual(@as(i32, 256), registry.fixed(.PREP_TG));
    try std.testing.expectEqual(@as(i32, 61), registry.fixed(.SUM_STILE));
    try std.testing.expectEqual(@as(u8, 23), q8ModeOf(31));
    try std.testing.expectEqual(@as(u8, 22), q8ModeOf(54));
    try std.testing.expectEqual(@as(u8, 22), q8ModeOf(62));
    try std.testing.expectEqual(@as(u8, 16), q8ModeOf(16));
}

// Bar (map: VERIFY_STREAM_TG G, E): the stream's threadgroup serves 9..16 rows in either phase (a prompt tail as a
// verify), auto keeps the stream group below 9 rows and names it, and 0 asks for nothing.
test "mlx-free: kernels: the stream TG serves 9..16 rows in either phase; auto refuses below 9 rows by name" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    const defaults = switch (registry.resolve(&.{})) {
        .ok => |x| x,
        .refused => return error.TestUnexpectedResult,
    };
    var rec: registry.Record = .{};
    try std.testing.expect(registry.install(&defaults, .{}, &rec) == null);
    defer registry.uninstall();
    const base_tg = streamGroup(2304).?;
    var tail: registry.Fwd = .{ .phase = .prompt, .rows = 12 };
    var prev = registry.enter(&tail);
    const auto_12 = selectStreamTg(2304, 2304, 12, true, stream_threads).?;
    try std.testing.expectEqual(@as(c_int, 256), auto_12.tg);
    try std.testing.expect(auto_12.vst != null);
    registry.leave(prev);
    var dec: registry.Fwd = .{ .phase = .step, .rows = 8, .verify = true };
    prev = registry.enter(&dec);
    const auto_8 = selectStreamTg(2304, 2304, 8, true, stream_threads).?;
    try std.testing.expectEqual(base_tg, auto_8.tg);
    try std.testing.expect(auto_8.vst == null);
    const row = @intFromEnum(@TypeOf(registry.take(.VERIFY_STREAM_TG).?).row_id);
    try std.testing.expectEqual(@as(u64, 1), rec.refused[row][1]);
    registry.testInt(.VERIFY_STREAM_TG, 0);
    const forced_base = selectStreamTg(2304, 2304, 12, true, stream_threads).?;
    try std.testing.expectEqual(base_tg, forced_base.tg);
    try std.testing.expect(forced_base.vst == null);
    registry.leave(prev);
    // Past 16 rows the stream group serves.
    var wide: registry.Fwd = .{ .phase = .prompt, .rows = 17 };
    prev = registry.enter(&wide);
    registry.testSet(.VERIFY_STREAM_TG, null);
    try std.testing.expect(selectStreamTg(2304, 2304, 17, true, stream_threads).?.vst == null);
    registry.leave(prev);
}

// Bar (map: VERIFY_ONE_TG G, P, S; the s >= 64 rule had no row): one threadgroup a row from 64 rows is WIDE_ONE_TG's,
// which 0 turns off; below 64 rows (one row included) VERIFY_ONE_TG's; either refuses a threadgroup past 4 elements a
// thread, and the template argument carries the lever that chose it.
test "mlx-free: kernels: one threadgroup a row is WIDE_ONE_TG's from 64 rows and VERIFY_ONE_TG's below, one row included" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    var wide: registry.Fwd = .{ .phase = .step, .rows = 88, .verify = true };
    var prev = registry.enter(&wide);
    try std.testing.expect(oneTg(2304, 768).on and oneTg(2304, 768).arg.row() != null);
    try std.testing.expect(!oneTg(2304, 384).on);
    registry.testBool(.WIDE_ONE_TG, false);
    try std.testing.expect(!oneTg(2304, 768).on);
    registry.testSet(.WIDE_ONE_TG, null);
    registry.leave(prev);
    var one: registry.Fwd = .{ .phase = .step, .rows = 1 };
    prev = registry.enter(&one);
    try std.testing.expect(!oneTg(2304, 768).on and oneTg(2304, 768).arg.row() == null);
    registry.testBool(.VERIFY_ONE_TG, true);
    try std.testing.expect(oneTg(2304, 768).on and oneTg(2304, 768).arg.row() != null);
    registry.leave(prev);
}

// Bar (map: GATE_NAX U; router_nax U, P; SKIP_DEAD_WRITES G; RELSPLIT_OPT, SPLIT_KPS_* phase): GATE_NAX=0 serves the
// plugin's gate_mm (GATE_MM's path) and GATE_MM=0 main's gate; the router's NAX GEMM has a row; a boundary layer still
// skips the writes no reader reads; the split overrides and the tuned relsplit serve a prompt tail's split read.
test "mlx-free: kernels: gates are the code's: the gate and router paths have rows, SKIP_DEAD_WRITES on any layer, split levers on prompt tails" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    const defaults = switch (registry.resolve(&.{})) {
        .ok => |x| x,
        .refused => return error.TestUnexpectedResult,
    };
    var rec: registry.Record = .{};
    // Known facts: the static predicates (`set GATE_MM`) are evaluated.
    try std.testing.expect(registry.install(&defaults, .{ .known = true }, &rec) == null);
    defer registry.uninstall();
    var chunk: registry.Fwd = .{ .phase = .prompt, .rows = 65 };
    var prev = registry.enter(&chunk);
    try std.testing.expect(registry.take(.GATE_NAX) != null and registry.take(.GATE_MM) != null and registry.take(.ROUTER_NAX) != null);
    registry.testInt(.GATE_NAX, 0);
    try std.testing.expect(registry.take(.GATE_NAX) == null and registry.take(.GATE_MM) != null);
    registry.testSet(.GATE_NAX, null);
    registry.testBool(.GATE_MM, false);
    try std.testing.expect(registry.take(.GATE_NAX) == null and registry.take(.GATE_MM) == null);
    registry.testSet(.GATE_MM, null);
    registry.testBool(.ROUTER_NAX, false);
    try std.testing.expect(registry.take(.ROUTER_NAX) == null);
    registry.testSet(.ROUTER_NAX, null);
    registry.leave(prev);
    var narrow_chunk: registry.Fwd = .{ .phase = .prompt, .rows = 64 };
    prev = registry.enter(&narrow_chunk);
    try std.testing.expect(registry.take(.GATE_MM) == null and registry.take(.ROUTER_NAX) == null);
    registry.leave(prev);
    registry.testBool(.SKIP_DEAD_WRITES, true);
    var bound: registry.Fwd = .{ .phase = .step, .rows = 1, .boundary = true };
    prev = registry.enter(&bound);
    try std.testing.expect(registry.take(.SKIP_DEAD_WRITES) != null);
    registry.leave(prev);
    registry.testInt(.SPLIT_KPS_GLOBAL, 1024);
    registry.testInt(.RELSPLIT_OPT, 1);
    var tail: registry.Fwd = .{ .phase = .prompt, .rows = 10, .keys = 8192, .global = true };
    prev = registry.enter(&tail);
    try std.testing.expectEqual(@as(c_int, 1024), splitKpsFor(8192, 1, 64));
    try std.testing.expect(registry.take(.RELSPLIT_OPT) != null);
    registry.leave(prev);
    var near: registry.Fwd = .{ .phase = .step, .rows = 1, .keys = 4096, .global = true };
    prev = registry.enter(&near);
    try std.testing.expectEqual(@as(c_int, 128), splitKpsFor(4096, 1, 32));
    registry.leave(prev);
    var slide: registry.Fwd = .{ .phase = .step, .rows = 2, .keys = 8192, .sliding = true };
    prev = registry.enter(&slide);
    try std.testing.expectEqual(@as(c_int, 256), splitKpsFor(8192, 1, 64));
    registry.leave(prev);
}

// Bar (map: PREP_VEC4 S, PREP_VERIFY_VEC4 G, PREP_SIMD S): the vec4 prep serves the strided prep past 64 rows and at
// verify widths only with PREP_VERIFY_VEC4; GATE_FP16 rides it past 64 rows; the step prep's norms are simd whatever
// PREP_SIMD holds, and take no PREP_SIMD.
test "mlx-free: kernels: the vec4 prep is PREP_VEC4's on the strided prep; the step prep takes no PREP_SIMD" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    var chunk: registry.Fwd = .{ .phase = .prompt, .rows = 100 };
    var prev = registry.enter(&chunk);
    try std.testing.expect(registry.take(.PREP_STRIDED) != null);
    const p = prepPick(&prep_strided_kernel, 128);
    try std.testing.expect(p.simd and p.vec4 and p.gate_dt == .float32 and p.simd_arg.row() != null);
    try std.testing.expect(!prepPick(&prep_strided_kernel, 64).vec4);
    registry.testBool(.GATE_FP16, true);
    try std.testing.expect(prepPick(&prep_strided_kernel, 128).gate_dt == .float16);
    registry.testSet(.GATE_FP16, null);
    registry.leave(prev);
    registry.testBool(.PREP_VERIFY_STRIDED, true);
    var verify: registry.Fwd = .{ .phase = .step, .rows = 4, .verify = true };
    prev = registry.enter(&verify);
    try std.testing.expect(registry.take(.PREP_VERIFY_STRIDED) != null);
    try std.testing.expect(!prepPick(&prep_strided_kernel, 128).vec4);
    registry.testBool(.PREP_VERIFY_VEC4, true);
    try std.testing.expect(prepPick(&prep_strided_kernel, 128).vec4);
    registry.testBool(.PREP_SIMD, false);
    const st = prepPick(&prep_kernel, 128);
    try std.testing.expect(st.simd and st.simd_arg.row() == null and !st.vec4);
    registry.leave(prev);
}

test "mlx-free: selectGroupSgs handles 0, 5, and 42" {
    try std.testing.expectEqual(@as(c_int, 4), selectGroupSgs(576, 0));
    try std.testing.expectEqual(@as(c_int, 8), selectGroupSgs(576, 5));
    try std.testing.expectEqual(@as(c_int, 4), selectGroupSgs(288, 42));
    try std.testing.expectEqual(@as(c_int, 2), selectGroupSgs(6, 42));
    try std.testing.expectEqual(@as(c_int, 1), selectGroupSgs(145, 42));
}

test "mlx-free: splitKpsFor aligns to BK step and respects bounds" {
    const scope = registry.testScope();
    defer scope.end();
    registry.testSet(.SPLIT_KPS_SLIDE, null);
    registry.testSet(.SPLIT_KPS_GLOBAL, null);
    try std.testing.expectEqual(@as(c_int, 64), splitKpsFor(512, 1, 32));
    try std.testing.expectEqual(@as(c_int, 64), splitKpsFor(1040, 4, 64));
    try std.testing.expectEqual(@as(c_int, 64), splitKpsFor(512, 1, 64));
    try std.testing.expectEqual(@as(c_int, 128), splitKpsFor(4096, 1, 32));
    try std.testing.expectEqual(@as(c_int, 128), splitKpsFor(4096, 4, 64));
    try std.testing.expectEqual(@as(c_int, 256), splitKpsFor(8192, 4, 64));
    try std.testing.expectEqual(@as(c_int, 320), splitKpsFor(4160, 8, 64));
    try std.testing.expectEqual(@as(c_int, 512), splitKpsFor(32768, 1, 32));
    try std.testing.expectEqual(@as(c_int, 6560), splitKpsFor(262144, 1, 32));
    try std.testing.expectEqual(@as(c_int, 13120), splitKpsFor(524288, 1, 32));
    try std.testing.expectEqual(@as(c_int, 4096), splitKpsFor(131072, 4, 64));
    // At BK 32 with no override it is `splitKps`.
    for ([_]c_int{ 512, 1040, 4096, 4160, 8192, 32768, 131072 }) |most| for ([_]usize{ 1, 2, 4, 8 }) |here| {
        try std.testing.expectEqual(splitKps(most, here), splitKpsFor(most, here, 32));
    };
}

test "mlx-free: kernels: RELSPLIT_OPT 5 at one slot, and 5 and 6 at 1..4 lanes, pick what 0 and 1 pick (the one-slot read is unchanged)" {
    for ([_]c_int{ 2, 3, 4, 6, 8, 9, 12, 16 }) |s| for ([_]c_int{ 1, 3, 4, 8 }) |group| for ([_]c_int{ 0, 4, 8 }) |bits| for ([_]bool{ false, true }) |ok| {
        const one = relsplitPick(0, 1, s, group, 128, bits, ok, ok);
        try std.testing.expectEqual(one, relsplitPick(5, 1, s, group, 128, bits, ok, ok));
        try std.testing.expectEqual(RelsplitPick{ .kern = .base, .bk = 32, .nr = if (s > 8) 2 else 1, .tg_groups = group }, one);
        for (2..5) |n| try std.testing.expectEqual(relsplitPick(1, n, s, group, 128, bits, ok, ok), relsplitPick(5, n, s, group, 128, bits, ok, ok));
        for (1..5) |n| try std.testing.expectEqual(relsplitPick(1, n, s, group, 128, bits, ok, ok), relsplitPick(6, n, s, group, 128, bits, ok, ok));
        // Past 4 lanes 5 and 6 are 1 wherever their 8-lane reads do not take the lanes.
        for (5..9) |n| {
            try std.testing.expectEqual(relsplitPick(1, n, s, group, 128, bits, false, ok), relsplitPick(5, n, s, group, 128, bits, false, ok));
            try std.testing.expectEqual(relsplitPick(1, n, s, group, 128, bits, false, ok), relsplitPick(6, n, s, group, 128, bits, false, ok));
        }
    };
    // Each 8-lane kernel at its own geometry; off it (16 rows for 5, an f16 gate for 6) the tuned kernel at BK 32.
    try std.testing.expectEqual(RelsplitPick{ .kern = .gqa1_8l, .bk = 32, .nr = 1, .tg_groups = 1 }, relsplitPick(5, 8, 4, 3, 128, 0, true, true));
    try std.testing.expectEqual(RelsplitPick{ .kern = .gqa1_8l, .bk = 32, .nr = 2, .tg_groups = 2 }, relsplitPick(5, 8, 8, 3, 128, 0, true, true));
    try std.testing.expectEqual(@as(@FieldType(RelsplitPick, "kern"), .opt), relsplitPick(5, 8, 16, 3, 128, 0, true, true).kern);
    try std.testing.expectEqual(@as(@FieldType(RelsplitPick, "kern"), .opt), relsplitPick(5, 3, 4, 3, 128, 0, true, true).kern);
    try std.testing.expectEqual(@as(@FieldType(RelsplitPick, "kern"), .opt_8l), relsplitPick(6, 8, 16, 3, 128, 0, true, true).kern);
    try std.testing.expectEqual(@as(@FieldType(RelsplitPick, "kern"), .opt), relsplitPick(6, 8, 16, 3, 128, 0, true, false).kern);
    try std.testing.expectEqual(@as(c_int, 64), relsplitPick(2, 1, 4, 3, 128, 0, false, true).bk);
    try std.testing.expectEqual(@as(c_int, 32), relsplitPick(2, 1, 4, 3, 128, 8, false, true).bk);
    // 3 and 4 are no values of the row.
    for ([_][]const u8{ "3", "4" }) |t| try std.testing.expectEqual(@as(?i32, null), registry.parseValue(.RELSPLIT_OPT, t, null));
}

test "mlx-free: kernels: SPLIT_KPS_*_CONC take a launch of 4 lanes or more; one slot keeps splitKps" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    const defaults = switch (registry.resolve(&.{})) {
        .ok => |x| x,
        .refused => return error.TestUnexpectedResult,
    };
    var rec: registry.Record = .{};
    try std.testing.expect(registry.install(&defaults, .{ .known = true, .nax = true }, &rec) == null);
    defer registry.uninstall();
    registry.testInt(.SPLIT_KPS_SLIDE_CONC, 384);
    registry.testInt(.SPLIT_KPS_GLOBAL_CONC, 4096);
    for ([_]u32{ 1, 2, 3 }) |slots| {
        var slide: registry.Fwd = .{ .phase = .step, .rows = 4 * slots, .keys = 1024, .sliding = true, .n_slots = slots };
        var p0 = registry.enter(&slide);
        try std.testing.expectEqual(splitKps(1024, slots), splitKpsFor(1024, slots, 32));
        try std.testing.expect(registry.take(.SPLIT_KPS_SLIDE_CONC) == null);
        registry.leave(p0);
        var global: registry.Fwd = .{ .phase = .step, .rows = 4 * slots, .keys = 65536, .global = true, .n_slots = slots };
        p0 = registry.enter(&global);
        try std.testing.expectEqual(splitKps(65536, slots), splitKpsFor(65536, slots, 32));
        try std.testing.expect(registry.take(.SPLIT_KPS_GLOBAL_CONC) == null);
        registry.leave(p0);
    }
    var slide8: registry.Fwd = .{ .phase = .step, .rows = 32, .keys = 1024, .sliding = true, .n_slots = 8 };
    var prev = registry.enter(&slide8);
    try std.testing.expectEqual(@as(c_int, 384), splitKpsFor(1024, 4, 32));
    // A launch of 2 lanes (the quantized read's) keeps the computed split.
    try std.testing.expectEqual(splitKps(1024, 2), splitKpsFor(1024, 2, 32));
    registry.leave(prev);
    var global8: registry.Fwd = .{ .phase = .step, .rows = 32, .keys = 65536, .global = true, .n_slots = 8 };
    prev = registry.enter(&global8);
    try std.testing.expectEqual(@as(c_int, 4096), splitKpsFor(65536, 8, 32));
    registry.leave(prev);
}

test "mlx-free: kernels: the concurrency rows' gates stay closed at one slot (any step of up to 16 rows, any prompt chunk) and open at a 4-slot step" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    const defaults = switch (registry.resolve(&.{})) {
        .ok => |x| x,
        .refused => return error.TestUnexpectedResult,
    };
    var rec: registry.Record = .{};
    try std.testing.expect(registry.install(&defaults, .{ .known = true, .nax = true, .drafter = true }, &rec) == null);
    defer registry.uninstall();
    // Every value a concurrency row's path needs, and each row at an engaging value (STEP_GATE_NO_BOTH is int8-only).
    registry.testInt8Preset();
    registry.testBool(.GATE_IO_BF16, true);
    registry.testBool(.PREP_VERIFY_STRIDED, true);
    registry.testBool(.TOPK_GROUP_V3, true);
    registry.testInt(.COMMIT_FUSE, 1);
    registry.testInt(.STEP_NORM_ROW, 32);
    registry.testInt(.STEP_ROUTER_NAX, 16);
    registry.testInt(.STEP_GATE_NO_BOTH, 32);
    registry.testBool(.PREP_VERIFY_WIDE, true);
    registry.testBool(.TOPK_GROUP_V3_WIDE, true);
    registry.testBool(.COMMIT_FUSE_CONC, true);
    registry.testInt(.SPLIT_KPS_SLIDE_CONC, 128);
    registry.testInt(.SPLIT_KPS_GLOBAL_CONC, 4096);
    const Probe = struct {
        fn any() bool {
            _ = registry.take(.COMMIT_FUSE);
            return registry.take(.STEP_NORM_ROW) != null or registry.take(.STEP_ROUTER_NAX) != null or
                registry.take(.STEP_GATE_NO_BOTH) != null or registry.take(.PREP_VERIFY_WIDE) != null or
                registry.take(.TOPK_GROUP_V3_WIDE) != null or registry.take(.COMMIT_FUSE_CONC) != null or
                registry.take(.SPLIT_KPS_SLIDE_CONC) != null or registry.take(.SPLIT_KPS_GLOBAL_CONC) != null;
        }
    };
    for (1..open_rows + 1) |rows| for ([_]bool{ false, true }) |verify| for ([_]bool{ false, true }) |global| {
        var one: registry.Fwd = .{ .phase = .step, .rows = @intCast(rows), .n_slots = 1, .verify = verify, .keys = if (global) 65536 else 1024, .global = global, .sliding = !global };
        const prev = registry.enter(&one);
        try std.testing.expect(!Probe.any());
        registry.leave(prev);
    };
    for ([_]u32{ 1, 16, 64, 65, 512, 4096 }) |rows| {
        var chunk: registry.Fwd = .{ .phase = .prompt, .rows = rows, .n_slots = 1, .keys = 65536, .global = true };
        const prev = registry.enter(&chunk);
        try std.testing.expect(!Probe.any());
        registry.leave(prev);
    }
    // Four slots of 16 verify rows: each step-width row opens (the split rows need a launch of 4 lanes too).
    var four: registry.Fwd = .{ .phase = .step, .rows = 64, .n_slots = 4, .verify = true, .keys = 1024, .sliding = true };
    const prev = registry.enter(&four);
    _ = registry.take(.COMMIT_FUSE);
    try std.testing.expect(registry.take(.STEP_NORM_ROW) != null and registry.take(.STEP_ROUTER_NAX) != null and registry.take(.STEP_GATE_NO_BOTH) != null);
    try std.testing.expect(registry.take(.PREP_VERIFY_WIDE) != null and registry.take(.TOPK_GROUP_V3_WIDE) != null and registry.take(.COMMIT_FUSE_CONC) != null);
    try std.testing.expect(registry.take(.SPLIT_KPS_SLIDE_CONC) != null);
    registry.leave(prev);
}

test "mlx-free: kernels: sourcesDigest is deterministic and non-zero" {
    const d1 = sourcesDigest();
    const d2 = sourcesDigest();
    try std.testing.expectEqualSlices(u8, &d1, &d2);
    try std.testing.expect(!std.mem.allEqual(u8, &d1, 0));
}

test "gpu-h8: kernels.sample_tree_search bn > BCAP fallback matches exact kept_mass" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const alloc_t = std.testing.allocator;
    const st = mlx.gpuStream();
    var gr = Graph.init(alloc_t, st);
    defer gr.deinit();

    // Case 1: 700 tokens in cut_bin (bn > BCAP=512) with top_p=0.9, plus Case 2: min_p=0.95 inside cut_bin,
    // plus Case 3: cb == 0 with 700 ties at rmax, plus Case 4: 65536 small-mass tokens verifying ceil(mf).
    const Case = struct {
        vocab: usize,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        fill_fn: *const fn ([]f32) void,
        check_not_last_bin: bool = false,
    };
    const fillers = struct {
        fn interiorBin(buf: []f32) void {
            @memset(buf, -20.0);
            buf[0] = 5.0; // bin 0
            for (1..701) |idx| buf[idx] = 4.97; // bin 1 (700 tokens > BCAP=512)
        }
        fn withMinP(buf: []f32) void {
            @memset(buf, -20.0);
            buf[0] = 5.0; // bin 0
            for (1..701) |idx| buf[idx] = 4.97; // exp(-0.03) = 0.9704 >= 0.95 (bin 1)
            for (701..1401) |idx| buf[idx] = 4.93; // exp(-0.07) = 0.9324 < 0.95 (excluded by min_p)
        }
        fn tiesAtMax(buf: []f32) void {
            @memset(buf, -20.0);
            for (0..700) |idx| buf[idx] = 5.0; // bin 0 (cb == 0, bn = 700 > BCAP=512)
        }
        fn smallMass65k(buf: []f32) void {
            @memset(buf, -17.0); // mf = exp(-17) * 16M / rsum ~= 0.69 (ceil -> 1, floor -> 0)
            buf[0] = 0.0;
        }
    };
    const cases = [_]Case{
        .{ .vocab = 2048, .top_k = 0, .top_p = 0.9, .min_p = 0.0, .fill_fn = fillers.interiorBin },
        .{ .vocab = 2048, .top_k = 600, .top_p = 1.0, .min_p = 0.0, .fill_fn = fillers.interiorBin },
        .{ .vocab = 2048, .top_k = 0, .top_p = 0.9, .min_p = 0.95, .fill_fn = fillers.withMinP },
        .{ .vocab = 2048, .top_k = 0, .top_p = 0.9, .min_p = 0.0, .fill_fn = fillers.tiesAtMax },
        .{ .vocab = 65536, .top_k = 0, .top_p = 0.999, .min_p = 0.0, .fill_fn = fillers.smallMass65k, .check_not_last_bin = true },
    };

    for (cases) |tc| {
        const logits_host = try alloc_t.alloc(f32, tc.vocab);
        defer alloc_t.free(logits_host);
        tc.fill_fn(logits_host);

        const vocab_i: c_int = @intCast(tc.vocab);
        const shards: c_int = 16;
        const logits_arr = try gr.fromSlice(f32, logits_host, &.{ 1, vocab_i });
        const mask_arr = try gr.zeros(&.{1}, .bool_);
        const lparams_arr = try gr.fromSlice(f32, &.{ 1.0, @floatFromInt(tc.top_k), tc.top_p, tc.min_p }, &.{ 1, 4 });

        const pmass = (try launchGrid(&gr, &sample_mass_kernel, &.{ logits_arr, mask_arr, lparams_arr }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } },
            .{ "V", .{ .int = vocab_i } },
            .{ "STRIDE", .{ .int = vocab_i } },
            .{ "SHARDS", .{ .int = shards } },
            .{ "W", .{ .int = 1 } },
            .{ "MASK", .{ .int = 0 } },
        }))[0];
        const vrow = (try launchGrid(&gr, &sample_search_kernel, &.{ logits_arr, mask_arr, lparams_arr, pmass }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } },
            .{ "V", .{ .int = vocab_i } },
            .{ "STRIDE", .{ .int = vocab_i } },
            .{ "SHARDS", .{ .int = shards } },
            .{ "W", .{ .int = 1 } },
            .{ "MASK", .{ .int = 0 } },
        }))[0];
        try ops.eval(vrow);

        const vr = (mlx.mlx_array_data_float32(vrow) orelse return error.NoData)[0..4];
        const rmax = vr[0];
        const cut_l = vr[1];
        const cut_id: i32 = @bitCast(vr[2]);
        const kept_mass = vr[3];

        try std.testing.expect(kept_mass > 0.0 and std.math.isFinite(kept_mass));
        if (tc.check_not_last_bin) {
            // With ceil(mf), 65k tokens at -17.0 (diff=17.0) stay at bin 434 rather than skipping to -INFINITY.
            try std.testing.expect(cut_l > -18.0);
        }

        var cpu_mass: f64 = 0.0;
        for (logits_host, 0..) |v, col_idx| {
            if (v > cut_l or (v == cut_l and @as(i32, @intCast(col_idx)) <= cut_id)) {
                cpu_mass += @exp(@as(f64, v) - @as(f64, rmax));
            }
        }
        try std.testing.expectApproxEqAbs(@as(f64, kept_mass), cpu_mass, 1e-4 * @as(f64, kept_mass));
    }
    std.debug.print("gpu-h8: sample_tree_search bn > BCAP fallback exact kept_mass\n", .{});
}

test "gpu-h8: kernels.accept_tree and accept_tree_greedy enforce per-lane stops" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const alloc_t = std.testing.allocator;
    const st = mlx.gpuStream();
    var gr = Graph.init(alloc_t, st);
    defer gr.deinit();

    const scope = registry.testScope();
    defer scope.end();
    // GREEDY_ACCEPT_2K is a drafter round's greedy accept: the accepts run in a round's record (a verify step), greedy
    // (a lever with a per-call gate is taken only in a forward).
    var fwd: registry.Fwd = .{ .phase = .step, .rows = 1, .verify = true };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);

    const b_cnt: c_int = 2;
    const w_rows: c_int = 4;
    const vocab: c_int = 64;
    const v_u: usize = @intCast(vocab);

    const logits_host = try alloc_t.alloc(f32, @intCast(b_cnt * w_rows * vocab));
    defer alloc_t.free(logits_host);
    @memset(logits_host, -20.0);
    // Lane 0 selects 20 -> 30 -> 40 -> 50.
    logits_host[0 * v_u + 20] = 10.0;
    logits_host[1 * v_u + 30] = 10.0;
    logits_host[2 * v_u + 40] = 10.0;
    logits_host[3 * v_u + 50] = 10.0;
    // Lane 1 selects 21 -> 30 -> 41 -> 51.
    logits_host[4 * v_u + 21] = 10.0;
    logits_host[5 * v_u + 30] = 10.0;
    logits_host[6 * v_u + 41] = 10.0;
    logits_host[7 * v_u + 51] = 10.0;

    const logits_arr = try gr.fromSlice(f32, logits_host, &.{ b_cnt, w_rows, vocab });
    const tokens_arr = try gr.fromSlice(i32, &.{
        10, 20, 30, 40,
        11, 21, 30, 41,
    }, &.{ b_cnt, w_rows });
    const parent_arr = try gr.fromSlice(i32, &.{
        -1, 0, 1, 2,
        -1, 0, 1, 2,
    }, &.{ b_cnt, w_rows });

    const out_stride: usize = @intCast(2 + 2 * w_rows);
    const lane0_stops = [_]u32{30};
    const lane1_stops = [_]u32{41};

    // Subcase A: lane 0 stops on 30; lane 1 has NO stops -> lane 1 accepts all 3 (21, 30, 41) -> next_token=51.
    const lanes_a_greedy = [_]SampleLane{
        .{ .temperature = 0.0, .accept_cap = 3, .stops = &lane0_stops },
        .{ .temperature = 0.0, .accept_cap = 3, .stops = &.{} },
    };
    const lanes_a_sampled = [_]SampleLane{
        .{ .temperature = 0.05, .seed = 123, .accept_cap = 3, .stops = &lane0_stops },
        .{ .temperature = 0.05, .seed = 456, .accept_cap = 3, .stops = &.{} },
    };
    for ([_]bool{ false, true }) |use_2k| {
        registry.testBool(.GREEDY_ACCEPT_2K, use_2k);
        const res = try sampleAndAcceptTree(&gr, logits_arr, vocab, .{}, tokens_arr, parent_arr, &lanes_a_greedy, w_rows, &.{}, null);
        try ops.eval(res);
        const data = (mlx.mlx_array_data_int32(res) orelse return error.NoData)[0 .. @as(usize, @intCast(b_cnt)) * out_stride];
        try std.testing.expectEqual(@as(i32, 1), data[0]);
        try std.testing.expectEqual(@as(i32, 30), data[1]);
        try std.testing.expectEqual(@as(i32, 3), data[out_stride + 0]);
        try std.testing.expectEqual(@as(i32, 51), data[out_stride + 1]);
    }
    // Sampled path uses sample_search + sample_draw + accept_tree.metal.
    {
        const res = try sampleAndAcceptTree(&gr, logits_arr, vocab, .{}, tokens_arr, parent_arr, &lanes_a_sampled, w_rows, &.{}, null);
        try ops.eval(res);
        const data = (mlx.mlx_array_data_int32(res) orelse return error.NoData)[0 .. @as(usize, @intCast(b_cnt)) * out_stride];
        try std.testing.expectEqual(@as(i32, 1), data[0]);
        try std.testing.expectEqual(@as(i32, 30), data[1]);
        try std.testing.expectEqual(@as(i32, 3), data[out_stride + 0]);
        try std.testing.expectEqual(@as(i32, 51), data[out_stride + 1]);
    }

    // Subcase B: lane 0 stops on 30; lane 1 stops on 41 -> lane 1 accepts 2 (21, 30) -> next_token=41.
    const lanes_b_greedy = [_]SampleLane{
        .{ .temperature = 0.0, .accept_cap = 3, .stops = &lane0_stops },
        .{ .temperature = 0.0, .accept_cap = 3, .stops = &lane1_stops },
    };
    for ([_]bool{ false, true }) |use_2k| {
        registry.testBool(.GREEDY_ACCEPT_2K, use_2k);
        const res = try sampleAndAcceptTree(&gr, logits_arr, vocab, .{}, tokens_arr, parent_arr, &lanes_b_greedy, w_rows, &.{}, null);
        try ops.eval(res);
        const data = (mlx.mlx_array_data_int32(res) orelse return error.NoData)[0 .. @as(usize, @intCast(b_cnt)) * out_stride];
        try std.testing.expectEqual(@as(i32, 1), data[0]);
        try std.testing.expectEqual(@as(i32, 30), data[1]);
        try std.testing.expectEqual(@as(i32, 2), data[out_stride + 0]);
        try std.testing.expectEqual(@as(i32, 41), data[out_stride + 1]);
    }
    std.debug.print("gpu-h8: accept_tree per-lane stops exact match\n", .{});
}

test "mlx-free: kernels: naxMinBytesOk widens to i64" {
    try std.testing.expect(!naxMinBytesOk(1, 8, 128));
    try std.testing.expect(naxMinBytesOk(2, 8, 128));
    try std.testing.expect(naxMinBytesOk(1_000_000, 64, 128));
}

test "gpu-h8: math mode: a kernel built by the plugin's pipeline builder compiles in safe math, and mask.metal's masked and empty-row rules hold on the GPU" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    try std.testing.expectEqual(MathMode.safe, math_mode);
    var gr = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer gr.deinit();
    // The inputs come from a device buffer (8 values: MLX binds fewer in constant space), so the compiler cannot fold
    // them: NaN, -inf, 1, +inf, 0, 4, 1e8, 0.
    const x = try gr.fromSlice(f32, &.{ std.math.nan(f32), -std.math.inf(f32), 1.0, std.math.inf(f32), 0.0, 4.0, 1.0e8, 0.0 }, &.{8});
    // Under fast math the compiler assumes no NaN and no infinity: isnan folds to false, a compare against -inf and
    // exp2(-inf) are undefined, and (a + b) - a may fold to b.
    const canary: Kernel = .{ .slot = kernelSlot("kernels.test_math_mode_canary"), .rows = &.{.FUSED}, .name = "msv_inkling2_test_math_mode", .ins = &.{"X"}, .outs = &.{"Y"}, .header = mask_header, .source = 
        \\const float nan_v = X[0], ninf = X[1], one = X[2], pinf = X[3], big = X[6];
        \\if (thread_position_in_grid.x != 0u) return;
        \\Y[0] = isnan(nan_v) ? 1.0f : 0.0f;
        \\Y[1] = (nan_v != nan_v) ? 1.0f : 0.0f;
        \\Y[2] = isnan(nan_v + one) ? 1.0f : 0.0f;
        \\Y[3] = (isinf(pinf) && isinf(ninf)) ? 1.0f : 0.0f;
        \\Y[4] = (ninf < one && metal::max(ninf, one) == one && !(ninf > ninf)) ? 1.0f : 0.0f;
        \\Y[5] = (metal::exp2(ninf) == 0.0f) ? 1.0f : 0.0f;
        \\Y[6] = (metal::exp(ninf) == 0.0f) ? 1.0f : 0.0f;
        \\Y[7] = (fast::exp2(ninf - one) == 0.0f) ? 1.0f : 0.0f;
        \\Y[8] = (precise::exp(ninf) == 0.0f) ? 1.0f : 0.0f;
        \\Y[9] = ((big + one) - big == 0.0f) ? 1.0f : 0.0f;
        \\Y[10] = (INK_MASKED == ninf) ? 1.0f : 0.0f;
        \\Y[11] = (fast::exp2(INK_MASKED - INK_MAX_FLOOR) == 0.0f && fast::exp2(INK_MAX_FLOOR - INK_MAX_FLOOR) == 1.0f) ? 1.0f : 0.0f;
        \\Y[12] = (ink_inv_den(X[4]) == 0.0f && ink_inv_den(X[5]) == 0.25f && ink_inv_den(nan_v) == 0.0f) ? 1.0f : 0.0f;
    };
    const y = (try launchGrid(&gr, &canary, &.{x}, 1, .{.{ .shape = &.{13}, .dtype = .float32 }}, .{ 1, 1, 1 }, .{ 1, 1, 1 }, &.{}))[0];
    try ops.eval(y);
    const got = (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..13];
    const what = [_][]const u8{ "isnan(NaN)", "NaN != NaN", "isnan(NaN + 1)", "isinf(+inf) and isinf(-inf)", "-inf < 1, max(-inf, 1) == 1", "exp2(-inf) == 0", "exp(-inf) == 0", "fast::exp2(-inf) == 0", "precise::exp(-inf) == 0", "(1e8 + 1) - 1e8 == 0 (no reassociation)", "mask.metal: INK_MASKED == -inf", "mask.metal: exp2(INK_MASKED - INK_MAX_FLOOR) == 0, exp2(0) == 1", "mask.metal: ink_inv_den(0) == 0, ink_inv_den(4) == 0.25, ink_inv_den(NaN) == 0" };
    var bad = false;
    for (got, what) |v, w| if (v != 1.0) {
        std.debug.print("math mode canary: {s} does not hold: the plugin's kernels are not in safe math\n", .{w});
        bad = true;
    };
    try std.testing.expect(!bad);
    std.debug.print("gpu-h8: math mode canary: safe math and mask.metal's rules hold: ran on the GPU\n", .{});
}

/// A bf16 test input `[shape]` of sin(i * f) * amp (deterministic, no two neighbours equal).
fn maskTestInput(g: *Graph, sh: []const c_int, f: f32, amp: f32, dt: Dtype) !Array {
    var n: c_int = 1;
    for (sh) |x| n *= x;
    return g.astype(try g.reshape(try g.mulScalar(try g.sin(try g.mulScalar(try g.arange(0, @floatFromInt(n), 1, .float32), f)), amp), sh), dt);
}

test "gpu-h8: mask rule: relnax and relnax_q8 give a row that sees no key the empty-row rule's 0, through the tile it reads" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!relnaxTakes(.bfloat16, .bfloat16, .bfloat16, .bfloat16, 128, 16)) return error.SkipZigTest;
    var gr = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer gr.deinit();
    // Inkling 2 Mini's attention on a global layer: 24 query heads over 8 KV heads of 128, 16 relative dims, a relative
    // extent of 1024. A 64-row prompt chunk after 1024 cached keys: row r's diagonal at key 1024 + r. With key_start at
    // key 1087, rows 0..62 see no key at all, and the threadgroup still reads the tile [1056, 1088) for row 63. Each
    // masked row's softmax holds only its sink, whose value is zero: its output is 0.
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 1024;
    const L: c_int = 64;
    const S: c_int = 1088;
    const q = try maskTestInput(&gr, &.{ 1, hq, L, hd }, 0.071, 0.7, .bfloat16);
    const k = try maskTestInput(&gr, &.{ 1, hkv, S, hd }, 0.053, 0.65, .bfloat16);
    const v = try maskTestInput(&gr, &.{ 1, hkv, S, hd }, 0.037, 0.6, .bfloat16);
    const states = try maskTestInput(&gr, &.{ 1, L, hq, d_rel }, 0.19, 0.3, .bfloat16);
    const relp = try relPadArray(&gr, try maskTestInput(&gr, &.{ d_rel, r_ext }, 0.13, 0.2, .bfloat16), .bfloat16);
    const sinks = try maskTestInput(&gr, &.{ 1, L, hq }, 0.11, 0.4, .float32);
    const sizes = try gr.fromSlice(i32, &.{ L, S }, &.{2});
    const scale = try gr.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32);
    const q_pair = try adoptPair(&gr, try int8_attn.quantRows(.{ .ctx = q.ctx }, 16, null, 1e-6, false, false, gr.s));
    const k_pair = try adoptPair(&gr, try int8_attn.quantRows(.{ .ctx = k.ctx }, 32, null, 1e-6, false, false, gr.s));
    const TA = @typeInfo(TArgs).pointer.child;
    // The launchers' template arguments (`relnaxBf16`, `relativeNaxStatesQ8OptPv`), with key_start set here.
    const q8_targs = [_]TA{
        .{ "T", .{ .dtype = .bfloat16 } },     .{ "D", .{ .int = 128 } },
        .{ "HQ", .{ .int = hq } },             .{ "HKV", .{ .int = hkv } },
        .{ "R", .{ .int = r_ext } },           .{ "WINDOW", .{ .int = 0 } },
        .{ "ALIGN_Q", .{ .flag = true } },     .{ "ALIGN_K", .{ .flag = true } },
        .{ "RP", .{ .int = ops.shape(relp)[1] } }, .{ "PADL", .{ .int = relp_before } },
        .{ "HOLD_Q", .{ .int = 0 } },          .{ "GRID_ORD", .{ .int = 0 } },
        .{ "BQ", .{ .int = 64 } },
    };
    var bf16_targs: [12]TA = undefined;
    @memcpy(bf16_targs[0..11], q8_targs[0..11]);
    bf16_targs[11] = .{ "SPLIT_PLAIN", .{ .int = 0 } };
    const grid: [3]c_int = .{ @divTrunc(L + 63, 64) * 128, hq, 1 };
    const out_sh = [_]c_int{ 1, L, hq, 128 };
    for ([_]c_int{ S - 1, 0 }) |start| {
        const ks = try gr.fromSlice(i32, &.{start}, &.{1});
        const outs = [_]Array{
            (try launchGrid(&gr, &relnax_kernel, &.{ q, k, v, try gr.contiguous(states), try gr.contiguous(sinks), ks, sizes, scale, relp }, 1, .{.{ .shape = &out_sh, .dtype = .bfloat16 }}, grid, .{ 128, 1, 1 }, &bf16_targs))[0],
            (try launchGrid(&gr, &relnax_q8_kernel, &.{ q_pair[0], k_pair[0], v, q_pair[1], k_pair[1], try gr.contiguous(states), try gr.contiguous(sinks), ks, sizes, scale, relp }, 1, .{.{ .shape = &out_sh, .dtype = .bfloat16 }}, grid, .{ 128, 1, 1 }, &q8_targs))[0],
        };
        for (outs, [_][]const u8{ "relnax", "relnax_q8" }) |o, name| {
            const f = try gr.astype(o, .float32);
            try ops.eval(f);
            const got = (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
            for (got, 0..) |x, i| if (!std.math.isFinite(x)) {
                std.debug.print("gpu-h8: mask rule: {s} key_start {d}: value {d} at {d} is not finite\n", .{ name, start, x, i });
                return error.TestUnexpectedResult;
            };
            if (start == 0) continue;
            const row_w: usize = @intCast(hq * 128);
            for (got[0 .. 63 * row_w]) |x| try std.testing.expectEqual(@as(f32, 0.0), x);
            var live = false;
            for (got[63 * row_w ..][0..row_w]) |x| live = live or x != 0.0;
            try std.testing.expect(live);
            std.debug.print("gpu-h8: mask rule: {s}: 63 rows with no key give 0: ran on the GPU\n", .{name});
        }
    }
}

test "gpu-h8: mask rule: relattn_nax: a tile a row cannot see changes none of its bits" {
    try gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    var gr = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer gr.deinit();
    // Inkling 2 Mini's attention (24 query heads over 8 KV heads of 128, 16 relative dims, a relative extent of 1024),
    // a 64-row prompt chunk after 8 cached keys. Rows 16..31 are one 16-row tile whose diagonals run 24..39, so it reads
    // the key tiles [0, 32) and [32, 64); rows 16..23 (diagonals 24..31) see no key of the second. The same rows as the
    // last of a 24-row chunk over 32 keys read only [0, 32). A fully masked tile adds exp2(INK_MASKED - m) = 0 and
    // rescales by exp2(0) = 1: the two give the same bits.
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 1024;
    const L: c_int = 64;
    const S: c_int = 72;
    const L2: c_int = 24;
    const S2: c_int = 32;
    const q = try maskTestInput(&gr, &.{ 1, hq, L, hd }, 0.071, 0.7, .bfloat16);
    const k = try maskTestInput(&gr, &.{ 1, hkv, S, hd }, 0.053, 0.65, .bfloat16);
    const v = try maskTestInput(&gr, &.{ 1, hkv, S, hd }, 0.037, 0.6, .bfloat16);
    const states = try maskTestInput(&gr, &.{ 1, L, hq, d_rel }, 0.19, 0.3, .bfloat16);
    const rproj = try maskTestInput(&gr, &.{ r_ext, d_rel }, 0.13, 0.2, .bfloat16);
    const sinks = try maskTestInput(&gr, &.{ 1, L, hq }, 0.11, 0.4, .float32);
    try ops.evalMany(&.{ q, k, v, states, rproj, sinks });
    const full = try gr.astype(try naxRead(&gr, q, k, v, states, rproj, sinks, 0), .float32);
    const part = try gr.astype(try naxRead(&gr, try gr.contiguous(try gr.sliceAxis(q, 2, 0, L2)), try gr.contiguous(try gr.sliceAxis(k, 2, 0, S2)), try gr.contiguous(try gr.sliceAxis(v, 2, 0, S2)), try gr.contiguous(try gr.sliceAxis(states, 1, 0, L2)), rproj, try gr.contiguous(try gr.sliceAxis(sinks, 1, 0, L2)), 0), .float32);
    try ops.evalMany(&.{ full, part });
    const a = (mlx.mlx_array_data_float32(full) orelse return error.NoData)[0..mlx.mlx_array_size(full)];
    const b = (mlx.mlx_array_data_float32(part) orelse return error.NoData)[0..mlx.mlx_array_size(part)];
    for (a) |x| try std.testing.expect(std.math.isFinite(x));
    const row_w: usize = @intCast(hq * hd);
    for (a[16 * row_w .. 24 * row_w], b[16 * row_w .. 24 * row_w]) |x, y| try std.testing.expectEqual(@as(u32, @bitCast(y)), @as(u32, @bitCast(x)));
    std.debug.print("gpu-h8: mask rule: relattn_nax: a fully masked tile leaves rows 16..23 bit for bit: ran on the GPU\n", .{});
}
