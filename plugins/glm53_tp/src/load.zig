//! The pack as one rank holds it, for `trunk.bind`: this rank's half of every cut tensor (a whole pack is cut here, a
//! rank pack is already), the latent's two expansions apart, and each layer's experts stacked into one bank a
//! projection. Every other tensor keeps the release's name.
//! copied_from: mlx-serve src/engines/mlx/load/glm_adapt.zig and src/sdk/config/model.zig at 70727897, and
//! src/sdk/weights/glm5_cut.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const Weights = kit.weights.resident.Weights;
const Shard = kit.weights.shard.Shard;
const TensorCut = kit.weights.shard.TensorCut;
const Config = @import("../config.zig").Config;
const drafts = @import("../config.zig").drafts;
const Draft = @import("glm/draft.zig").Draft;
const fp8 = @import("fp8/fp8_dynamic.zig");

const Array = mlx.mlx_array;

fn endsWithAny(name: []const u8, tails: []const []const u8) bool {
    for (tails) |t| if (std.mem.endsWith(u8, name, t)) return true;
    return false;
}

/// Which axis of the text model's tensor `name` the ranks share; null: each holds it whole. An FP8 weight and its
/// scale grid share the same axis.
pub fn axisOf(name: []const u8) ?Shard.Axis {
    const stem = for ([_][]const u8{ ".weight_scale_inv", ".weight" }) |leaf| {
        if (std.mem.endsWith(u8, name, leaf)) break name[0 .. name.len - leaf.len];
    } else name;
    if (std.mem.eql(u8, stem, "lm_head")) return .rows;
    if (std.mem.indexOf(u8, stem, ".self_attn.")) |at| {
        const part = stem[at + ".self_attn.".len ..];
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "f_b_proj", "g_b_proj", "b_proj", "q_b_proj", "kv_b_proj" }) |p| if (std.mem.eql(u8, part, p)) return .rows;
        for ([_][]const u8{ "q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias" }) |p| if (std.mem.eql(u8, part, p)) return .vec;
        return if (std.mem.eql(u8, part, "o_proj")) .cols else null;
    }
    if (std.mem.indexOf(u8, stem, ".mlp.") == null) return null;
    if (endsWithAny(stem, &.{ ".gate_proj", ".up_proj" })) return .rows;
    return if (std.mem.endsWith(u8, stem, ".down_proj")) .cols else null;
}

/// Whether a text load reads `name`: not the vision tower, nor a layer past the trunk's that does not draft.
fn keeps(ctx: *const anyopaque, name: []const u8) bool {
    const c: *const Config = @ptrCast(@alignCast(ctx));
    if (std.mem.startsWith(u8, name, "model.visual.")) return false;
    const at = std.mem.indexOf(u8, name, ".layers.") orelse return true;
    const rest = name[at + ".layers.".len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return true;
    const layer = std.fmt.parseUnsigned(u32, rest[0..dot], 10) catch return true;
    return layer < c.num_hidden_layers + @intFromBool(drafts(c));
}

/// The pack in `dir` as rank `sh` holds it. Every tensor stays unread until its bank, or the trunk, evaluates it.
pub fn rankWeights(io: std.Io, a: std.mem.Allocator, dir: []const u8, c: *const Config, sh: Shard, s: mlx.mlx_stream) !Weights {
    var w = try kit.weights.load.loadWeightsOpt(io, a, dir, .{ .shard_experts = true, .nocache = true, .keep_key = .{ .ctx = c, .keep = &keeps } });
    errdefer w.deinit();
    try cut(&w, sh);
    try splitLatent(&w, c, sh, s);
    try stackExperts(&w, c, s);
    return w;
}

/// Keeps this rank's slice of every tensor `axisOf` cuts. A tensor the pack holds cut already (`Weights.tensor_parts`)
/// must be this rank's part.
pub fn cut(w: *Weights, sh: Shard) !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var it = w.map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const axis = axisOf(name);
        if (w.tensor_parts.get(name)) |part| {
            if (axis == null or part.rank != sh.rank or part.size != sh.size) {
                log.err("[dist] {s} holds tensor part {d}/{d}, incompatible with load {d}/{d}\n", .{ name, part.rank, part.size, sh.rank, sh.size });
                return error.DistTensorPartMismatch;
            }
            continue;
        }
        const shape = mlx.getShape(kv.value_ptr.*);
        const ax = (axis orelse continue).of(shape.len);
        const ranks: c_int = @intCast(sh.size);
        if (@rem(shape[ax], ranks) != 0) {
            log.err("[dist] {d} ranks cannot split {s} ({d} wide) evenly\n", .{ sh.size, name, shape[ax] });
            return error.DistShardUneven;
        }
        const part = @divExact(shape[ax], ranks);
        var start: [4]c_int = @splat(0);
        var stop: [4]c_int = undefined;
        const strides: [4]c_int = @splat(1);
        @memcpy(stop[0..shape.len], shape);
        start[ax] = part * @as(c_int, @intCast(sh.rank));
        stop[ax] = start[ax] + part;
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, kv.value_ptr.*, &start, shape.len, &stop, shape.len, &strides, shape.len, s));
        const owned = try kit.mlx_array.materializedOwnedCopy(s, view);
        _ = mlx.mlx_array_free(kv.value_ptr.*);
        kv.value_ptr.* = owned;
    }
    w.tensor_parts.clearAndFree(w.allocator);
}

/// The map's names ending in `tail`, copied: a caller drops them while it walks.
fn names(w: *const Weights, a: std.mem.Allocator, tail: []const u8) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = w.map.keyIterator();
    while (it.next()) |k| {
        if (std.mem.endsWith(u8, k.*, tail)) try out.append(a, try a.dupe(u8, k.*));
    }
    return out.items;
}

/// The latent's expansion `kv_b_proj` (this rank's heads, each its key rows then its value rows) as the trunk's two
/// halves per head: `embed_q` `[H, latent, d]` and `unembed_out` `[H, d, latent]`.
fn splitLatent(w: *Weights, c: *const Config, sh: Shard, s: mlx.mlx_stream) !void {
    var arena = std.heap.ArenaAllocator.init(w.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h: c_int = @intCast(c.num_attention_heads / sh.size);
    const d: c_int = @intCast(c.dsa_head_dim);
    const r: c_int = @intCast(c.dsa_kv_lora_rank);
    const tail = ".kv_b_proj.weight";
    for (try names(w, a, tail)) |name| {
        var g = kit.mlx_ops.Graph.init(w.allocator, s);
        defer g.deinit();
        const x = w.get(name).?;
        if (!std.mem.eql(c_int, mlx.getShape(x), &.{ h * 2 * d, r })) return error.GlmKvBGeometry;
        const cube = try g.reshape(x, &.{ h, 2 * d, r });
        const key = try g.contiguous(try g.transpose(try g.sliceAxis(cube, 1, 0, d), &.{ 0, 2, 1 }));
        const val = try g.contiguous(try g.sliceAxis(cube, 1, d, 2 * d));
        try evalAll(&.{ key, val });
        const base = name[0 .. name.len - tail.len];
        try w.put(try std.mem.concat(a, u8, &.{ base, ".embed_q.weight" }), g.escape(key));
        try w.put(try std.mem.concat(a, u8, &.{ base, ".unembed_out.weight" }), g.escape(val));
        w.remove(name);
    }
}

/// Each routed layer's experts, stored one by one, as one `[E, out, in]` bank and scale grid a projection. A bank is
/// evaluated before the next is stacked, so one bank's sources at most sit beside it. Codes are laid out for the path
/// this machine's prompts take.
fn stackExperts(w: *Weights, c: *const Config, s: mlx.mlx_stream) !void {
    var arena = std.heap.ArenaAllocator.init(w.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tail = ".mlp.experts.0.gate_proj.weight";
    for (try names(w, a, tail)) |first| {
        const base = first[0 .. first.len - ".0.gate_proj.weight".len];
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            for ([_][]const u8{ "weight", "weight_scale_inv" }) |leaf| {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                for (0..c.num_experts) |e| {
                    const name = try std.fmt.allocPrint(a, "{s}.{d}.{s}.{s}", .{ base, e, proj, leaf });
                    const x = w.get(name) orelse {
                        log.err("MISSING WEIGHT: {s}\n", .{name});
                        return error.MissingWeight;
                    };
                    try mlx.check(mlx.mlx_vector_array_append_value(vec, x));
                    w.remove(name);
                }
                var bank = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(bank);
                try mlx.check(mlx.mlx_stack_axis(&bank, vec, 0, s));
                try mlx.check(mlx.mlx_array_eval(bank));
                if (fp8.promptPath() == .direct and std.mem.eql(u8, leaf, "weight")) {
                    const tiles = try fp8.tiled(bank, s);
                    _ = mlx.mlx_array_free(bank);
                    bank = tiles;
                    try mlx.check(mlx.mlx_array_eval(bank));
                }
                try w.put(try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ base, proj, leaf }), bank);
            }
        }
    }
}

fn evalAll(xs: []const Array) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// The trunk's config at a rank's widths: its share of the heads, the dense and the expert widths.
pub fn rankConfig(c: *const Config, ranks: u32) Config {
    var r = c.*;
    inline for (.{ "linear_num_key_heads", "linear_num_value_heads", "num_attention_heads", "num_key_value_heads", "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size" }) |f| @field(r, f) /= ranks;
    return r;
}

/// The bytes a load holds for the `stored` ones of `name`: a BF16 tensor widened to F32 counts twice, the router also as
/// stored, and the vocabulary rows also as the draft layer's small copy.
fn held(c: *const Config, name: []const u8, stored: u64) u64 {
    if (std.mem.endsWith(u8, name, ".mlp.gate.weight")) return 3 * stored;
    if (std.mem.eql(u8, name, "lm_head.weight") and drafts(c)) return stored + stored / 2 * Draft.bits / 8 + stored / 2 / Draft.group * 4;
    return if (endsWithAny(name, &.{ ".hc_attn_fn", ".hc_ffn_fn", ".index_kpool_compress_gate", ".index_kpool_compress_ape" })) 2 * stored else stored;
}

/// The bytes one of `ranks` ranks holds of the pack in `dir`, from its headers alone. A tensor the pack holds whole
/// counts by the rank's part of it.
pub fn residentBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, c: *const Config, ranks: u32) !u64 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var total: u64 = 0;
    var files = d.iterate();
    while (try files.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        var f = try d.openFile(io, entry.name, .{});
        defer f.close(io);
        var buf: [8192]u8 = undefined;
        var r = f.reader(io, &buf);
        const len = try r.interface.takeInt(u64, .little);
        if (len > 100_000_000) return error.InvalidSafetensors;
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, try r.interface.readAllocAll(a, @intCast(len)), .{});
        if (doc != .object) return error.InvalidSafetensors;
        const parts = try partsOf(a, doc.object);
        var it = doc.object.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__") or !keeps(c, name)) continue;
            const at = (try field(kv.value_ptr.*, "data_offsets")).array.items;
            const bytes: u64 = @intCast(at[1].integer - at[0].integer);
            const mine = if (axisOf(name) != null and !parts.names.contains(name)) bytes / ranks else bytes;
            total += held(c, name, mine);
        }
    }
    return total;
}

fn field(v: std.json.Value, name: []const u8) !std.json.Value {
    if (v != .object) return error.InvalidSafetensors;
    return v.object.get(name) orelse error.InvalidSafetensors;
}

/// The names one file of the pack already holds cut.
fn partsOf(a: std.mem.Allocator, header: std.json.ObjectMap) !TensorCut {
    const meta = header.get("__metadata__") orelse return .{};
    var text: [2]?[]const u8 = @splat(null);
    for (&text, [_][]const u8{ TensorCut.part_key, TensorCut.cut_key }) |*t, key| {
        if (field(meta, key) catch null) |v| if (v == .string) {
            t.* = v.string;
        };
    }
    return .parse(a, text[0], text[1]);
}

/// Whether `ranks` ranks can share the pack: whole heads and an even vocabulary, and every FP8 width they split in
/// whole 128-wide scale blocks.
pub fn splits(c: *const Config, ranks: u32) bool {
    const block = ranks * 128;
    return c.linear_num_key_heads % ranks == 0 and c.num_attention_heads % ranks == 0 and c.vocab_size % ranks == 0 and
        c.num_attention_heads * c.dsa_head_dim % block == 0 and c.intermediate_size % block == 0 and
        c.moe_intermediate_size % block == 0 and c.shared_expert_intermediate_size % block == 0;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");
const config = @import("../config.zig");
const plugin = @import("../plugin.zig");
const Graph = kit.mlx_ops.Graph;

/// An expert bank as `[E, n, k]`, whichever way this machine's prompts want it laid out.
fn plainBank(g: *Graph, bank: Array) !Array {
    const sh = mlx.getShape(bank);
    if (sh.len != 5) return bank;
    return g.reshape(try g.transpose(bank, &.{ 0, 1, 3, 2, 4 }), &.{ sh[0], sh[1] * sh[3], sh[2] * sh[4] });
}

/// The rank's part of the pack's tensor `name`, taken back out of the form the trunk binds.
fn partOf(g: *Graph, a: std.mem.Allocator, w: *const Weights, name: []const u8) !Array {
    const routed = ".mlp.experts";
    if (std.mem.indexOf(u8, name, routed ++ ".")) |at| {
        const rest = name[at + routed.len + 1 ..];
        const dot = std.mem.indexOfScalar(u8, rest, '.').?;
        const e = try std.fmt.parseInt(c_int, rest[0..dot], 10);
        const held_bank = w.get(try std.mem.concat(a, u8, &.{ name[0 .. at + routed.len], rest[dot..] })) orelse return error.MissingWeight;
        const bank = try plainBank(g, held_bank);
        const sh = mlx.getShape(bank);
        return g.reshape(try g.sliceAxis(bank, 0, e, e + 1), &.{ sh[1], sh[2] });
    }
    const tail = ".kv_b_proj.weight";
    if (std.mem.endsWith(u8, name, tail)) {
        const base = name[0 .. name.len - tail.len];
        const key = w.get(try std.mem.concat(a, u8, &.{ base, ".embed_q.weight" })) orelse return error.MissingWeight;
        const val = w.get(try std.mem.concat(a, u8, &.{ base, ".unembed_out.weight" })) orelse return error.MissingWeight;
        const both = try g.concat(&.{ try g.transpose(key, &.{ 0, 2, 1 }), val }, 1);
        return g.reshape(both, &.{ -1, mlx.getShape(both)[2] });
    }
    return w.get(name) orelse error.MissingWeight;
}

/// Holds what the ranks loaded, joined where they share a tensor, to the bytes of the pack's `file`.
fn expectWhole(a: std.mem.Allocator, file: []const u8, ranks: *const [2]Weights, s: mlx.mlx_stream) !void {
    const start = 8 + std.mem.readInt(u64, file[0..8], .little);
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, file[8..start], .{});
    var it = doc.object.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        // The vision tower and the layer past the draft layer stay unread.
        if (std.mem.eql(u8, name, "__metadata__") or std.mem.startsWith(u8, name, "model.visual.") or std.mem.indexOf(u8, name, ".layers.17.") != null) continue;
        errdefer std.debug.print("not the pack's: {s}\n", .{name});
        const at = (try field(kv.value_ptr.*, "data_offsets")).array.items;
        const want = file[start + @as(usize, @intCast(at[0].integer)) .. start + @as(usize, @intCast(at[1].integer))];
        const shape = (try field(kv.value_ptr.*, "shape")).array.items;
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const parts = [2]Array{ try partOf(&g, a, &ranks[0], name), try partOf(&g, a, &ranks[1], name) };
        const whole = if (axisOf(name)) |axis| &[_]Array{try g.concat(&parts, @intCast(axis.of(shape.len)))} else &parts;
        for (whole) |part| {
            const got = try g.contiguous(part);
            try mlx.check(mlx.mlx_array_eval(got));
            try testing.expectEqual(shape.len, mlx.getShape(got).len);
            for (shape, mlx.getShape(got)) |n, m| try testing.expectEqual(n.integer, m);
            const bytes = mlx.mlx_array_size(got) * mlx.mlx_array_itemsize(got);
            try testing.expectEqualSlices(u8, want, (mlx.mlx_array_data_uint8(got) orelse return error.NoData)[0..bytes]);
        }
    }
}

test "glm53_tp: each rank holds its half of the tiny pack, and the halves joined are the pack byte for byte" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.files(arena.allocator());
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    var p: kit.abi.plugin.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const at = "model.language_model.layers.";
    var ranks: [2]Weights = undefined;
    ranks[0] = try rankWeights(testing.io, testing.allocator, dir, config.of(&p), .{ .rank = 0, .size = 2 }, s);
    defer ranks[0].deinit();
    ranks[1] = try rankWeights(testing.io, testing.allocator, dir, config.of(&p), .{ .rank = 1, .size = 2 }, s);
    defer ranks[1].deinit();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    for (&ranks) |*w| {
        for ([_]struct { []const u8, []const c_int }{
            .{ "lm_head.weight", &.{ 128, 128 } },
            .{ "model.language_model.embed_tokens.weight", &.{ 256, 128 } },
            .{ at ++ "0.hc_attn_fn", &.{ 24, 512 } },
            .{ at ++ "0.self_attn.q_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.self_attn.q_conv1d.weight", &.{ 128, 1, 4 } },
            .{ at ++ "0.self_attn.f_a_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.self_attn.A_log", &.{1} },
            .{ at ++ "0.self_attn.o_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.mlp.gate_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.mlp.down_proj.weight_scale_inv", &.{ 1, 1 } },
            .{ at ++ "3.self_attn.embed_q.weight", &.{ 1, 128, 128 } },
            .{ at ++ "3.self_attn.unembed_out.weight", &.{ 1, 128, 128 } },
            .{ at ++ "3.self_attn.indexer.wq_b.weight", &.{ 256, 128 } },
            .{ at ++ "3.mlp.gate.weight", &.{ 3, 128 } },
            .{ at ++ "3.mlp.experts.up_proj.weight", &.{ 3, 128, 128 } },
            .{ at ++ "3.mlp.experts.down_proj.weight_scale_inv", &.{ 3, 1, 1 } },
            .{ at ++ "3.mlp.shared_experts.down_proj.weight", &.{ 128, 128 } },
            .{ at ++ "16.eh_proj.weight", &.{ 128, 256 } },
            .{ at ++ "16.self_attn.embed_q.weight", &.{ 1, 128, 128 } },
            .{ at ++ "16.mlp.experts.gate_proj.weight", &.{ 3, 128, 128 } },
        }) |want| try testing.expectEqualSlices(c_int, want[1], mlx.getShape(try plainBank(&g, w.get(want[0]) orelse return error.MissingWeight)));
        // `kv_b_proj` becomes two halves of the same size.
        var total: u64 = 0;
        var it = w.map.iterator();
        while (it.next()) |kv| total += held(config.of(&p), kv.key_ptr.*, mlx.mlx_array_size(kv.value_ptr.*) * mlx.mlx_array_itemsize(kv.value_ptr.*));
        try testing.expectEqual(total, try residentBytes(testing.io, testing.allocator, dir, config.of(&p), 2));
        for ([_][]const u8{ at ++ "17.enorm.weight", "model.visual.post_layernorm.weight", at ++ "3.mlp.experts.2.up_proj.weight" }) |gone| try testing.expect(w.get(gone) == null);
    }
    const pack = for (files) |f| {
        if (std.mem.endsWith(u8, f.name, ".safetensors")) break f.bytes;
    } else unreachable;
    try expectWhole(arena.allocator(), pack, &ranks, s);
}

test "glm53_tp: a pack cut for one rank is billed at its own size" {
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const name = "model.language_model.layers.0.mlp.down_proj.weight";
    const whole = "{\"" ++ name ++ "\":{\"dtype\":\"U8\",\"shape\":[2,8],\"data_offsets\":[0,16]}}";
    const part = "{\"__metadata__\":{\"mlx_serve.tensor_part\":\"1/2\",\"mlx_serve.tensor_cut\":\"" ++ name ++ "\"},\"" ++ name ++ "\":{\"dtype\":\"U8\",\"shape\":[2,4],\"data_offsets\":[0,8]}}";
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    var c: Config = .{};
    c.num_hidden_layers = 1;
    const p: kit.abi.plugin.Parsed = .{ .private = &c };
    const hook = plugin.table.dist.?.rankBytes().?;
    for ([_][]const u8{ whole, part }) |header| {
        const bytes = try std.mem.concat(testing.allocator, u8, &.{ &std.mem.toBytes(@as(u64, header.len)), header });
        defer testing.allocator.free(bytes);
        try td.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = bytes });
        try testing.expectEqual(8, try residentBytes(testing.io, testing.allocator, dir, &c, 2));
        var billed: u64 = 0;
        const v = if (comptime @TypeOf(hook) == *const @TypeOf(plugin.rankBytes)) hook(&p, .of(dir), .of("{}"), 1, 2, &billed) else hook(&p, .of(dir), 1, 2, &billed);
        try testing.expect(v.isOk());
        try testing.expectEqual(8, billed);
    }
}

test "glm53_tp: a whole tensor is cut to the rank's part, and a part cut for the other rank is refused" {
    const vals = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const name = "model.language_model.layers.0.mlp.down_proj.weight";
    for ([_]u32{ 0, 1 }, [_][4]f32{ .{ 0, 1, 4, 5 }, .{ 2, 3, 6, 7 } }) |rank, want| {
        var w = Weights.init(testing.allocator);
        defer w.deinit();
        try w.put(name, mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4 }, 2, .float32));
        try cut(&w, .{ .rank = rank, .size = 2 });
        const x = w.get(name).?;
        try mlx.check(mlx.mlx_array_eval(x));
        try testing.expectEqualSlices(f32, &want, (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..4]);
        try w.tensor_parts.put(w.allocator, w.map.getKey(name).?, .{ .rank = rank, .size = 2 });
        try cut(&w, .{ .rank = rank, .size = 2 });
        try testing.expectEqualSlices(c_int, &.{ 2, 2 }, mlx.getShape(w.get(name).?));
        try w.tensor_parts.put(w.allocator, w.map.getKey(name).?, .{ .rank = rank ^ 1, .size = 2 });
        try testing.expectError(error.DistTensorPartMismatch, cut(&w, .{ .rank = rank, .size = 2 }));
    }
}
