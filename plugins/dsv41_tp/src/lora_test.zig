//! An independent BF16 pack, its whole adapter, and the same weights folded before writing.
const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const lora = kit.weights.lora;
const fixture = @import("deepseek_v4/fixture.zig");
const adapters = @import("lora.zig");
const config = @import("deepseek_v41/config.zig");
const pair = @import("pair_test.zig");
const Shard = kit.weights.shard.Shard;
const Weights = kit.weights.resident.Weights;
const target = "layers.3.attn.wo_a";
const key = target ++ ".weight";
const peft = "base_model.model.model." ++ target;
const cfg =
    \\{"peft_type":"LORA","r":2,"lora_alpha":1,"target_modules":["wo_a"]}
;

fn bits(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn write(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = data });
}

fn adapter(a: std.mem.Allocator, dir: std.Io.Dir) !void {
    var p = fixture.Pack.init(a, 0);
    var down: [2][128]f32 = undefined;
    var up: [128][2]f16 = undefined;
    for (0..128) |i| {
        down[0][i] = first(i);
        down[1][i] = second(i);
        up[i] = .{ sign(i), 1.0009765625 };
    }
    try p.put(peft ++ ".lora_A.weight", "F32", &.{ 2, 128 }, std.mem.asBytes(&down));
    try p.put(peft ++ ".lora_B.weight", "F16", &.{ 128, 2 }, std.mem.asBytes(&up));
    try write(dir, "adapter_model.safetensors", try p.bytes());
    try write(dir, "adapter_config.json", cfg);
}

fn first(i: usize) f32 {
    // At scale 1/2 the first two columns are halfway cases with opposite parities.
    return switch (i % 4) {
        0 => 1.0 / 128.0,
        1 => 3.0 / 128.0,
        2 => 0.007813,
        else => -0.5,
    };
}
fn second(i: usize) f32 {
    return if (i % 4 == 3) 0.5078125 else 0;
}
fn sign(i: usize) f16 {
    return if (i < 64) 1 else -1;
}

fn pack(a: std.mem.Allocator, dir: std.Io.Dir, scale: f32, part: ?u32) !void {
    const n: usize = if (part != null) 64 else 128;
    const words = try a.alloc(u16, n * 128);
    for (words, 0..) |*w, i| {
        const r = i / 128 + (part orelse 0) * n;
        const col = i % 128;
        w.* = bits(1 + scale * (@as(f32, sign(r)) * first(col) + 1.0009765625 * second(col)));
    }
    var p = fixture.Pack.init(a, 0);
    try p.put("language_model." ++ key, "BF16", &.{ n, 128 }, std.mem.sliceAsBytes(words));
    const data = try p.bytes();
    if (part) |r| {
        const meta = try std.fmt.allocPrint(a,
            \\{{"__metadata__":{{"mlx_serve.tensor_part":"{d}/2","mlx_serve.tensor_cut":"language_model.layers.3.attn.wo_a.weight"}},
        , .{r});
        const cut = try std.mem.concat(a, u8, &.{ data[0..8], meta, data[9..] });
        std.mem.writeInt(u64, cut[0..8], std.mem.readInt(u64, data[0..8], .little) + meta.len - 1, .little);
        return write(dir, "model.safetensors", cut);
    }
    try write(dir, "model.safetensors", data);
}

fn load(dir: []const u8, sh: Shard) !Weights {
    var v: kit.abi.plugin.Verdict = .ok;
    var plan = try adapters.Adapter.open(testing.io, testing.allocator, dir, &small, &v);
    defer if (plan) |*ad| ad.deinit();
    return adapters.loadPack(testing.io, testing.allocator, dir, false, sh, if (plan) |*ad| ad else null);
}

const small: config.Config = .{ .num_hidden_layers = 8, .dsv4_o_groups = 2, .dsv4_o_lora_rank = 64, .num_attention_heads = 4, .head_dim = 64 };

pub fn compare() !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    try td.dir.createDir(testing.io, "adapter", .default_dir);
    var ad = try td.dir.openDir(testing.io, "adapter", .{});
    defer ad.close(testing.io);
    try adapter(a, ad);
    const path = try std.fmt.allocPrint(a, "{s}/adapter", .{dir});
    defer lora.setLaunch("", null, &.{});
    for ([_]?f32{ null, 2 }) |scale| {
        const spec = try lora.parseSpec(if (scale == null) path else try std.mem.concat(a, u8, &.{ path, "/adapter_model.safetensors:2" }));
        for ([_]Shard{ .{ .rank = 0, .size = 1 }, .{ .rank = 0, .size = 2 }, .{ .rank = 1, .size = 2 } }) |sh| {
            for ([_]bool{ false, true }) |cut| {
                if (sh.size == 1 and cut) continue;
                const part: ?u32 = if (cut) sh.rank else null;
                lora.setLaunch("", null, &.{});
                try pack(a, td.dir, scale orelse 0.5, part);
                var want = try load(dir, sh);
                defer want.deinit();
                try mlx.check(mlx.mlx_array_eval(want.get(key).?));
                try pack(a, td.dir, 0, part);
                var bare = try load(dir, sh);
                defer bare.deinit();
                const b = bare.get(key).?;
                try mlx.check(mlx.mlx_array_eval(b));
                for (std.mem.bytesAsSlice(u16, (mlx.mlx_array_data_uint8(b) orelse return error.NoData)[0 .. mlx.mlx_array_size(b) * 2])) |word| try testing.expectEqual(bits(1), word);
                lora.setLaunch(dir, .{ .path = spec.path, .scale = spec.scale }, &.{});
                var got = try load(dir, sh);
                defer got.deinit();
                try testing.expect(try pair.same(want.get(key).?, got.get(key).?));
            }
        }
    }
}

test "dsv41_tp LoRA: refuse unsupported keys, missing layers and malformed pairs by name without a model pack" {
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    defer lora.setLaunch("", null, &.{});
    var v: kit.abi.plugin.Verdict = .ok;
    lora.setLaunch(dir, null, &.{.{ .alias = "x", .path = dir }});
    try testing.expectError(error.LoraModuleUnsupported, adapters.Adapter.open(testing.io, testing.allocator, dir, &small, &v));
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "use --lora") != null);
    lora.setLaunch(dir, .{ .path = dir }, &.{});
    try write(td.dir, "adapter_config.json", cfg);
    const Case = struct { name: []const u8 = peft ++ ".lora_A.weight", shape: []const u64 = &.{ 2, 128 }, dtype: []const u8 = "F32", b: ?[]const u64 = &.{ 128, 2 }, want: anyerror, part: []const u8 = target };
    for ([_]Case{
        .{ .name = "model.layers.0.attn.wo_b.lora_A.weight", .want = error.UnsupportedLoraTarget, .part = "attn.wo_b" },
        .{ .name = "mtp.0.attn.wo_a.lora_A.weight", .want = error.UnsupportedLoraTarget, .part = "mtp.0" },
        .{ .name = "layers.8.attn.wo_a.lora_A.weight", .want = error.UnknownLoraLayer, .part = "layers.8" },
        .{ .name = "layers.0.attn.wo_a.bias", .want = error.UnsupportedLoraTarget, .part = "wo_a.bias" },
        .{ .shape = &.{ 2, 127 }, .want = error.BadLoraShape },
        .{ .shape = &.{256}, .want = error.BadLoraShape },
        .{ .shape = &.{ 257, 128 }, .want = error.BadLoraShape },
        .{ .b = &.{ 64, 2 }, .want = error.BadLoraShape },
        .{ .b = &.{ 128, 3 }, .want = error.BadLoraShape },
        .{ .dtype = "I32", .want = error.BadLoraDtype },
        .{ .b = null, .want = error.IncompleteAdapter },
    }) |case| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var p = fixture.Pack.init(a, 0);
        const cols = if (case.shape.len == 2) case.shape[1] else 1;
        const data = try a.alloc(u8, 4 * case.shape[0] * cols);
        @memset(data, 0);
        try p.put(case.name, case.dtype, case.shape, data);
        if (case.b) |b| try p.dense(peft ++ ".lora_B.weight", b, 0, 1, true);
        try write(td.dir, "adapter_model.safetensors", try p.bytes());
        v = .ok;
        try testing.expectError(case.want, adapters.Adapter.open(testing.io, testing.allocator, dir, &small, &v));
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), case.part) != null);
    }
}

const ds = @import("deepseek_v41/deepseek_v41.zig");
const wo_a = @import("deepseek_v41/decode/wo_a.zig");

test "dsv41_tp LoRA: mlx-lm BF16 on eight groups derives both ranks' MXFP8 codes and blocks from the changed matrix" {
    const c: config.Config = .{ .num_hidden_layers = 8, .dsv4_o_groups = 8, .dsv4_o_lora_rank = 32, .num_attention_heads = 16, .head_dim = 512 };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const path = try std.fmt.allocPrint(a, "{s}/adapters.safetensors", .{dir});
    try write(td.dir, "adapter_config.json",
        \\{"fine_tune_type":"lora","lora_parameters":{"rank":1,"scale":0.25}}
    );
    var p = fixture.Pack.init(a, 7);
    try p.dense("language_model.model." ++ target ++ ".lora_a", &.{ 1024, 1 }, 0, 1, true);
    var up: [256]u16 = undefined;
    for (&up, 0..) |*x, i| x.* = bits(if (i < 128) 1 else -1);
    try p.put("language_model.model." ++ target ++ ".lora_b", "BF16", &.{ 1, 256 }, std.mem.asBytes(&up));
    const file = try p.bytes();
    try write(td.dir, "adapters.safetensors", file);
    var v: kit.abi.plugin.Verdict = .ok;
    defer lora.setLaunch("", null, &.{});
    lora.setLaunch(dir, .{ .path = path }, &.{});
    var ad = (try adapters.Adapter.open(testing.io, testing.allocator, dir, &c, &v)).?;
    defer ad.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]u32{ 0, 1 }) |rank| {
        var m: ds.Dsv41Model = undefined;
        m.gpa = testing.allocator;
        m.s = s;
        m.owned = .empty;
        m.cfg = ds.rankConfig(&c, 2);
        defer {
            for (m.owned.items) |x| _ = mlx.mlx_array_free(x);
            m.owned.deinit(m.gpa);
        }
        var sc = ds.Scope.init(testing.allocator, s);
        defer sc.deinit();
        var blocks: [3]mlx.mlx_array = undefined;
        var scales: [3]mlx.mlx_array = undefined;
        const words = try a.alloc(u16, 128 * 1024);
        for (0..3) |i| {
            @memset(words, bits(if (i != 1) 1 else if (rank == 0) 1.25 else 0.75));
            var w = Weights.init(testing.allocator);
            defer w.deinit();
            try w.put(key, mlx.mlx_array_new_data(words.ptr, &[_]c_int{ 128, 1024 }, 2, .bfloat16));
            if (i == 2) try ad.fold(&w, .{ .size = 2, .rank = rank });
            const lin = try ds.loadWoA(&m, &w, "layers", 3);
            try testing.expect(wo_a.inBlocks(&lin));
            blocks[i] = try wo_a.codeBlocks(&sc, lin.w);
            scales[i] = lin.s;
        }
        try testing.expect(try pair.same(blocks[1], blocks[2]));
        try testing.expect(try pair.same(scales[1], scales[2]));
        try testing.expect(!try pair.same(blocks[0], blocks[2]));
    }
    // Same path, config and length. A scale override or even one changed byte must fail agreement.
    lora.setLaunch(dir, .{ .path = path, .scale = 0.5 }, &.{});
    var scaled = (try adapters.Adapter.open(testing.io, testing.allocator, dir, &c, &v)).?;
    defer scaled.deinit();
    try testing.expect(ad.loaded.digest != scaled.loaded.digest);
    file[file.len - 1] ^= 0x80;
    try write(td.dir, "adapters.safetensors", file);
    lora.setLaunch(dir, .{ .path = path }, &.{});
    var changed = (try adapters.Adapter.open(testing.io, testing.allocator, dir, &c, &v)).?;
    defer changed.deinit();
    try testing.expect(ad.loaded.digest != changed.loaded.digest);
}

/// Enter through the plugin's ABI as the two ranks do. The tiny pack's target
/// stays dense even after folding, so all of its BF16 words can be checked.
pub fn registered(comptime P: type, ops: kit.abi.plugin.DistOps) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const files = try fixture.v41Files(a, 7);
    for (files) |f| try write(td.dir, f.name, f.bytes);
    try write(td.dir, P.config.marker, "{}");
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var parsed: kit.abi.plugin.Parsed = .{};
    try testing.expect(P.config.parse(&pd, .of(fixture.v41_config), .{}, null, false, &parsed).isOk());
    defer P.config.freeParsed(&parsed);
    try td.dir.createDir(testing.io, "adapter", .default_dir);
    var sub = try td.dir.openDir(testing.io, "adapter", .{});
    defer sub.close(testing.io);
    try adapter(a, sub);
    lora.setLaunch(dir, .{ .path = try std.fmt.allocPrint(a, "{s}/adapter", .{dir}) }, &.{});
    defer lora.setLaunch("", null, &.{});
    defer lora.publishProps("", &.{});
    const raw = files[3].bytes;
    const data_off = 8 + std.mem.readInt(u64, raw[0..8], .little);
    const header = try std.json.parseFromSliceLeaky(std.json.Value, a, raw[8..data_off], .{});
    const start: usize = @intCast(header.object.get(key).?.object.get("data_offsets").?.array.items[0].integer);
    var d = ops;
    for ([_]u32{ 0, 1 }) |rank| {
        d.rank = rank;
        const ctx: kit.abi.plugin.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &parsed, .dist = &d, .stream = .{ .ctx = mlx.gpuStream().ctx } };
        var v: kit.abi.plugin.Verdict = .ok;
        const m: *P.Model = @ptrCast(@alignCast(P.table.load(&ctx, &v) orelse return error.LoadFailed));
        defer P.unload(m);
        const props = lora.propsFor(dir);
        try testing.expect(props.len == 1 and props[0].folded and props[0].scale == 0.5);
        const w = m.mdl.layers[3].wo_a.w;
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(w));
        try mlx.check(mlx.mlx_array_eval(w));
        const actual = (mlx.mlx_array_data_uint8(w) orelse return error.NoData)[0 .. 64 * 128 * 2];
        for (0..64 * 128) |i| {
            const j = rank * 64 * 128 + i;
            const old = std.mem.readInt(u16, raw[data_off + start + 2 * j ..][0..2], .little);
            const base: f32 = @bitCast(@as(u32, old) << 16);
            const delta = @as(f32, sign(j / 128)) * first(i % 128) + 1.0009765625 * second(i % 128);
            try testing.expectEqual(bits(base + 0.5 * delta), std.mem.readInt(u16, actual[2 * i ..][0..2], .little));
        }
    }
}

test "dsv41_tp LoRA: rank 256 folds the first and last named layers only and another directory stays bare" {
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    defer lora.setLaunch("", null, &.{});
    lora.setLaunch(dir, .{ .path = dir }, &.{});
    var v: kit.abi.plugin.Verdict = .ok;
    try testing.expect((try adapters.Adapter.open(testing.io, testing.allocator, "/different", &small, &v)) == null);
    for ([_]usize{ 256, 257 }) |r| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var p = fixture.Pack.init(a, 7);
        inline for (.{ "layers.0.attn.wo_a", "layers.7.attn.wo_a" }) |base| {
            try p.dense(base ++ ".lora_A.weight", &.{ r, 128 }, 0, 0.0625, true);
            try p.dense(base ++ ".lora_B.weight", &.{ 128, r }, 0, 0.0625, true);
        }
        try write(td.dir, "adapter_model.safetensors", try p.bytes());
        try write(td.dir, "adapter_config.json", try std.fmt.allocPrint(a,
            \\{{"peft_type":"LORA","r":{d},"lora_alpha":256,"target_modules":["wo_a"]}}
        , .{r}));
        if (r > 256) {
            try testing.expectError(error.BadLoraShape, adapters.Adapter.open(testing.io, testing.allocator, dir, &small, &v));
            continue;
        }
        var ad = (try adapters.Adapter.open(testing.io, testing.allocator, dir, &small, &v)).?;
        defer ad.deinit();
        var w = Weights.init(testing.allocator);
        defer w.deinit();
        const words: [128 * 128]u16 = @splat(bits(1));
        const names = [_][]const u8{ "layers.0.attn.wo_a.weight", key, "layers.7.attn.wo_a.weight" };
        for (names) |name| try w.put(name, mlx.mlx_array_new_data(&words, &[_]c_int{ 128, 128 }, 2, .bfloat16));
        try ad.fold(&w, .{ .rank = 0, .size = 1 });
        for (names, 0..) |name, i| {
            const x = w.get(name).?;
            try mlx.check(mlx.mlx_array_eval(x));
            const data = (mlx.mlx_array_data_uint8(x) orelse return error.NoData)[0 .. words.len * 2];
            for (std.mem.bytesAsSlice(u16, data)) |val| try testing.expectEqual(bits(if (i == 1) 1 else 2), val);
        }
    }
}
