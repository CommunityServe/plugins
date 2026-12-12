//! The DSP port's parity program. It runs each stage on its `<stage dir>/<name>.bin` input (shapes from the
//! `shapes.json` beside them) and writes its raw float32 / int32 output and its float32 constants to the output
//! dir for `dsp_compare.py`. Both dirs are arguments; `zig build dsp-parity -Dparity-dir=<oracles>` passes them.
//!
//!   cd plugins/tts_indextts25 && zig build dsp-parity -Dparity-dir=<oracles>
//!
//! Two checks gate leaks, and a failure in either gives exit code 1. Every Zig allocation goes through
//! `std.testing`'s allocator instance, which is what `std.testing.allocator` is inside a test; a Debug build
//! reports each leak. MLX's active GPU memory is back at its baseline once every stage and scope is released.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const log = @import("mlx_serve").log;
const dsp = @import("ref_dsp.zig");

const Array = mlx.mlx_array;
const Scope = mlx_scope.Scope;

/// The stages' files: their input tensors, the oracle shapes and where the outputs go.
const Stage = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    out: []const u8,
    shapes: *const std.json.Value,
    s: mlx.mlx_stream,

    /// `shapes.json`'s `name`.shape; the caller frees it.
    fn shape(st: *const Stage, name: []const u8) ![]c_int {
        const dims = st.shapes.object.get(name).?.object.get("shape").?.array.items;
        const out = try st.alloc.alloc(c_int, dims.len);
        for (out, dims) |*d, v| d.* = @intCast(v.integer);
        return out;
    }

    /// `<dir>/<name>.bin` as a resident `[shape]` float32 array; the caller frees it.
    fn input(st: *const Stage, name: []const u8) !Array {
        const dims = try st.shape(name);
        defer st.alloc.free(dims);
        const file_name = try std.fmt.allocPrint(st.alloc, "{s}.bin", .{name});
        defer st.alloc.free(file_name);
        const file_path = try std.fs.path.join(st.alloc, &.{ st.dir, file_name });
        defer st.alloc.free(file_path);

        var n: usize = 1;
        for (dims) |d| n *= @intCast(d);
        const samples = try st.alloc.alloc(f32, n);
        defer st.alloc.free(samples);
        const file = try std.Io.Dir.cwd().openFile(st.io, file_path, .{});
        defer file.close(st.io);
        if (try file.length(st.io) != n * @sizeOf(f32)) {
            std.debug.print("parity: {s} is not {d} float32 samples\n", .{ file_path, n });
            return error.BadInputSize;
        }
        var reader = file.reader(st.io, &.{});
        try reader.interface.readSliceAll(std.mem.sliceAsBytes(samples));

        const x = mlx.mlx_array_new_data(samples.ptr, dims.ptr, @intCast(dims.len), .float32);
        return x;
    }

    /// `a`'s raw little-endian bytes as `<out>/<name>`, in `a`'s logical order (a transposed view is made
    /// contiguous first, because a view's data pointer follows its buffer's own layout).
    fn write(st: *const Stage, name: []const u8, a: Array, dt: mlx.mlx_dtype) !void {
        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_contiguous(&dense, a, false, st.s));
        try mlx.check(mlx.mlx_array_eval(dense));
        const n = mlx.mlx_array_size(dense);
        const bytes: []const u8 = switch (dt) {
            .float32 => std.mem.sliceAsBytes(mlx.mlx_array_data_float32(dense).?[0..n]),
            .int32 => std.mem.sliceAsBytes(mlx.mlx_array_data_int32(dense).?[0..n]),
            else => unreachable,
        };
        const file_path = try std.fs.path.join(st.alloc, &.{ st.out, name });
        defer st.alloc.free(file_path);
        try std.Io.Dir.cwd().writeFile(st.io, .{ .sub_path = file_path, .data = bytes });
    }
};

/// MLX's live GPU bytes once the stream is idle and its freed buffers are returned.
fn activeMemory(s: mlx.mlx_stream) usize {
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var bytes: usize = 0;
    _ = mlx.mlx_get_active_memory(&bytes);
    return bytes;
}

fn usage() u8 {
    std.debug.print("usage: parity --stage DIR --out DIR\n", .{});
    return 2;
}

pub fn main(init: std.process.Init) !u8 {
    std.testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true });
    defer if (std.testing.allocator_instance.deinit() != 0) std.process.exit(1);
    const alloc = std.testing.allocator_instance.allocator();
    const io = init.io;

    var stage_opt: ?[]const u8 = null;
    var out_opt: ?[]const u8 = null;
    var args = init.minimal.args.iterate();
    _ = args.skip();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--stage")) {
            stage_opt = args.next() orelse return usage();
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_opt = args.next() orelse return usage();
        } else return usage();
    }
    const stage_dir = stage_opt orelse return usage();
    const out_dir = out_opt orelse return usage();

    mlx.installErrorHandler();
    log.enableStderr();
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const shapes_path = try std.fs.path.join(alloc, &.{ stage_dir, "shapes.json" });
    defer alloc.free(shapes_path);
    const shapes_text = try std.Io.Dir.cwd().readFileAlloc(io, shapes_path, alloc, .unlimited);
    defer alloc.free(shapes_text);
    const shapes = try std.json.parseFromSlice(std.json.Value, alloc, shapes_text, .{});
    defer shapes.deinit();

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const st = Stage{ .alloc = alloc, .io = io, .dir = stage_dir, .out = out_dir, .shapes = &shapes.value, .s = s };
    const baseline = activeMemory(s);

    // Featurizer: `[B, N] 16 kHz -> out [B, T/2, 160]` float32, mask `[B, T/2]` int32.
    {
        const x = try st.input("featurizer.audio");
        defer _ = mlx.mlx_array_free(x);
        var fe = try dsp.Featurizer.init();
        defer fe.deinit();
        var sc = Scope.init(alloc, s);
        defer sc.deinit();
        const out = try fe.run(&sc, x);
        try st.write("featurizer.out", out.out, .float32);
        try st.write("featurizer.mask", out.mask, .int32);
    }

    // Fbank: `[B, N] 16 kHz -> [B, m, 80]` float32.
    {
        const x = try st.input("fbank.audio");
        defer _ = mlx.mlx_array_free(x);
        var fb = try dsp.Fbank.init(alloc);
        defer fb.deinit();
        try st.write("fbank.window", fb.window, .float32);
        try st.write("fbank.banks", fb.banks, .float32);
        var sc = Scope.init(alloc, s);
        defer sc.deinit();
        try st.write("fbank.out", try fb.run(&sc, x), .float32);
    }

    // Mel: `[B, N] 22 050 Hz -> [B, 80, F]` float32.
    {
        const x = try st.input("mel.audio");
        defer _ = mlx.mlx_array_free(x);
        var mel = try dsp.Mel.init(alloc);
        defer mel.deinit();
        try st.write("mel.hann", mel.hann, .float32);
        var sc = Scope.init(alloc, s);
        defer sc.deinit();
        try st.write("mel.out", try mel.run(&sc, x), .float32);
    }

    // Resample: the 48 kHz cache audio to 16 kHz and to 22 050 Hz.
    {
        const x = try st.input("resample.audio");
        defer _ = mlx.mlx_array_free(x);
        var to16 = try dsp.Resampler.init(alloc, 48000, 16000);
        defer to16.deinit();
        var to22 = try dsp.Resampler.init(alloc, 48000, 22050);
        defer to22.deinit();
        try st.write("resample.kernel16", to16.kernel, .float32);
        try st.write("resample.kernel22", to22.kernel, .float32);
        {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            try st.write("resample.out16", try to16.run(&sc, x), .float32);
        }
        {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            try st.write("resample.out22", try to22.run(&sc, x), .float32);
        }
    }

    const released = activeMemory(s);
    std.debug.print("parity: wrote to {s}; MLX active GPU bytes {d} before the stages, {d} after\n", .{ out_dir, baseline, released });
    if (released != baseline) {
        std.debug.print("parity: MLX arrays leaked\n", .{});
        return 1;
    }
    return 0;
}
