//! What a prompt needs beside the weights, for the host's admission and for the width of a pass (MLX-free).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config = @import("../config.zig");
const Config = config.Config;
const max_rows = @import("fast/attn.zig").max_rows;
const block_rows = @import("fast/experts.zig").block_rows;
/// The rows of a prompt's rest that the host joins to its last pass, and one.
const rest = kit.bases.run.TAIL_MERGE_MAX;
const TensorCut = kit.weights.shard.TensorCut;

pub fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{ .kv_per_token = cached(c, 1, 0), .fixed_slot_bytes = cached(c, 0, p.cache.sliding_ring), .prefill_bytes = &promptBytes };
}

/// The caches' bytes with `tokens` rows in each that keeps them all and `ring` in each window. A rank of a pair holds them whole too.
pub fn cached(c: *const Config, tokens: u64, ring: u64) u64 {
    var sum: u64 = 0;
    for (0..c.num_hidden_layers) |i| {
        const e = config.entry(c, i);
        sum += 2 * (e.k_dim + e.v_dim) * if (e.kind == .full) tokens else ring;
    }
    return sum;
}

/// The most one pass over `rows` rows allocates beside the caches with `seq` tokens cached, by the kernels (`fused`) or by plain MLX calls.
pub fn passBytes(c: *const Config, seq: u64, rows: u64, fused: bool) u64 {
    const latent: u64 = c.kv_lora_rank + c.qk_rope_head_dim;
    const f32s = 4;
    if (fused) {
        // The GPU has two layers of a prompt while the third is built. Counted in each: the indexer's F32 score of every group of four tokens,
        // a copy of its cache, and a row's widest arrays, BF16 but for the streams: the queries before and behind kv_b, what attention reads
        // and gives, both products of the experts, the streams before both halves.
        const queries: u64 = c.swa_num_attention_heads * (c.swa_qk_nope_head_dim + c.swa_qk_rope_head_dim + latent);
        const given: u64 = c.swa_num_attention_heads * (c.kv_lora_rank + c.swa_v_head_dim);
        const experts: u64 = c.num_experts_per_tok * (c.moe_intermediate_size + c.routed_expert_hidden_size);
        const row = 2 * (queries + given + experts) + 2 * f32s * c.hc_mult * c.hidden_size;
        return 3 * (rows * (seq + row) + seq * 2 * (latent + c.index_head_dim));
    }
    // MLX runs ahead of its frees, so several steps' F32 arrays are alive at once. Counted: three score matrices of the widest layer and three
    // of its indexer's, what a layer reads of each cached token three times, and each number a row has in the widest arrays four times.
    const indexed = seq * (3 * f32s * (c.num_attention_heads + c.index_n_heads / c.compressed_indexer_compress_ratio) + 16);
    const window = @min(seq, rows + c.sliding_window) * 3 * f32s * c.swa_num_attention_heads;
    const experts: u64 = c.num_experts_per_tok * (4 * c.moe_intermediate_size + c.routed_expert_hidden_size);
    const vectors = c.engram_layer_ids.len * (c.engram_max_ngram_size - 1) * c.engram_n_embed_per_ngram;
    const row = c.hc_mult * c.hidden_size + experts + c.swa_num_attention_heads * latent + vectors;
    return rows * (@max(indexed, window) + 4 * f32s * row) + seq * 3 * f32s * (latent + c.index_head_dim);
}

/// The bill of the whole model: a rank of a pair needs less, and the host does not say which of them asks.
fn promptBytes(p: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
    const c = config.of(p);
    const rows = @min(seq, chunk + rest);
    return withMargin(cached(c, seq, p.cache.sliding_ring + rows) + passBytes(c, seq, rows, kit.mlx_device.naxAvailable()));
}

fn withMargin(bytes: u64) u64 {
    return (bytes + kit.bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES) * 5 / 4;
}

pub fn widestPass(p: *const abi.Parsed, room: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    return widest(config.of(p), withCopy(room, if (leftOut("width")) 0 else copied.load(.monotonic)), context, explicit, ladder, kit.mlx_device.naxAvailable());
}

/// The bytes of the experts' second copy that a load holds. The host gives a pass a quarter of what the weights leave free, so the copy would halve
/// the passes: 2,048 rows in place of 4,096, and 7 % more time for a prompt of 8K. `beside` has kept the room for the pass, so its share is given back.
pub var copied: std.atomic.Value(u64) = .init(0);

fn withCopy(room: u64, copy: u64) u64 {
    return room + copy / 4;
}

/// The launch's chunk, or the engine's halved until a pass of it fits `room`; no kernel takes more rows than the limit here. The caches do
/// not count: `room` is a share for what a pass allocates and frees again.
fn widest(c: *const Config, room: u64, context: u64, explicit: u32, ladder: u32, fused: bool) u32 {
    const most = max_rows - rest;
    if (explicit != 0) return @min(explicit, most);
    var rows: u32 = @min(ladder, most);
    while (rows > 64 and withMargin(passBytes(c, context, @min(context, rows + rest), fused)) > room) rows /= 2;
    return rows;
}

pub fn passRows(_: *const abi.Parsed, _: u64, pinned: u32) callconv(.c) u32 {
    return pinned;
}

/// The bytes that rank `rank` of a pair holds of the pack in `dir`, and its second copy of the experts where the load makes one.
pub fn rankBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, p: *const abi.Parsed, rank: u32) !u64 {
    const h = try held(io, gpa, dir, p, rank);
    return h.all + if (blocksHere(p, &h) == .on) h.experts else 0;
}

/// Bytes of a pack's tensors as a load holds them: `all`, and the `experts`' two banks among them. `four`: both are at 4 bits in every layer.
pub const Held = struct { all: u64 = 0, experts: u64 = 0, four: ?bool = null };

/// Whether a load holds the experts a second time in blocks (`fast/experts.zig`), or why not.
pub const Blocks = enum { on, left_out, not_4_bits, no_matrix_unit, no_room };

/// `HY41TP_LEAVE_OUT=blocks,warm,width` measures a build without the copy, without what `launch.warms` turns on, without `copied`'s share.
pub fn leftOut(part: []const u8) bool {
    var parts = std.mem.splitScalar(u8, std.mem.span(std.c.getenv("HY41TP_LEAVE_OUT") orelse return false), ',');
    while (parts.next()) |x| if (std.mem.eql(u8, x, part)) return true;
    return false;
}

/// Stands in for the GPU's matrix unit: a test's.
pub var matrix_unit: ?bool = null;

/// The bill and the load both ask here. The answer hangs on the pack and the machine, not on what else runs, so they agree.
pub fn blocksHere(p: *const abi.Parsed, h: *const Held) Blocks {
    if (leftOut("blocks")) return .left_out;
    if (!(matrix_unit orelse kit.mlx_device.naxAvailable())) return .no_matrix_unit;
    return blocksFor(config.of(p), h, kit.system.deviceWorkingSet());
}

/// The longest context the model takes, and how many requests of that length have to fit beside the copy.
const longest = 1 << 20;
const long_users = 2;
/// For the prompts that the host keeps between requests: as much as our service gives them.
const kept_prompts = 20 << 30;

/// `ceiling`: the bytes the GPU may hold.
fn blocksFor(c: *const Config, h: *const Held, ceiling: u64) Blocks {
    // Two ranks halve `moe_intermediate_size`.
    if (h.four != true or c.routed_expert_hidden_size % block_rows != 0 or c.moe_intermediate_size % (2 * block_rows) != 0) return .not_4_bits;
    return if (h.all + h.experts + beside(c) <= ceiling) .on else .no_room;
}

fn beside(c: *const Config) u64 {
    const rows = 4096 + rest;
    return long_users * cached(c, longest, c.sliding_window + rows) + withMargin(passBytes(c, longest, rows, true)) + kept_prompts;
}

/// From the files' headers: a whole tensor counts with the part it cuts, one already cut for a rank with all of its bytes. `rank` null: one
/// Mac holds everything.
pub fn held(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, p: *const abi.Parsed, rank: ?u32) !Held {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var sum: Held = .{};
    var files = d.iterate();
    while (try files.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var f = try d.openFile(io, entry.name, .{});
        defer f.close(io);
        var buf: [8192]u8 = undefined;
        var r = f.reader(io, &buf);
        const len = try r.interface.takeInt(u64, .little);
        if (len > max_header) return error.InvalidSafetensors;
        try headerBytes(arena.allocator(), try r.interface.readAlloc(arena.allocator(), @intCast(len)), p, rank, &sum);
    }
    return sum;
}

const max_header = 100_000_000;
const Tensor = struct { dtype: []const u8, shape: []const u64, data_offsets: [2]u64 };

fn headerBytes(a: std.mem.Allocator, json: []const u8, p: *const abi.Parsed, rank: ?u32, sum: *Held) !void {
    const doc = try std.json.parseFromSliceLeaky(std.json.ArrayHashMap(std.json.Value), a, json, .{});
    const meta = doc.map.get("__metadata__") orelse std.json.Value{ .object = .empty };
    const cut: TensorCut = try .parse(a, text(meta, TensorCut.part_key), text(meta, TensorCut.cut_key));
    var it = doc.map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (!config.reads(p, name)) continue;
        const t = try std.json.parseFromValueLeaky(Tensor, a, kv.value_ptr.*, .{ .ignore_unknown_fields = true });
        const bytes = try std.math.sub(u64, t.data_offsets[1], t.data_offsets[0]);
        const own = if (rank == null or cut.names.contains(name)) null else try config.partOf(config.of(p), name, t.shape, rank.?);
        const part = if (own) |x| @divExact(bytes, x.len) * (x.to - x.from) else bytes;
        // BF16 in the pack, F32 in the forward.
        sum.all += if (config.wide(name) and std.mem.eql(u8, t.dtype, "BF16")) 2 * part else part;
        if (std.mem.indexOf(u8, name, ".mlp.experts.") == null) continue;
        sum.experts += part;
        if (std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases")) continue;
        // 8 codes a word. A rank's part keeps all inputs of the gate and up bank, and half of the down bank's.
        const c = config.of(p);
        const down = std.mem.indexOf(u8, name, ".down_proj") != null;
        const inputs = if (!down) c.routed_expert_hidden_size else if (cut.names.contains(name)) c.moe_intermediate_size / 2 else c.moe_intermediate_size;
        sum.four = sum.four != false and t.shape[t.shape.len - 1] * 8 == inputs;
    }
}

fn text(meta: std.json.Value, key: []const u8) ?[]const u8 {
    const v = (if (meta == .object) meta.object.get(key) else null) orelse return null;
    return if (v == .string) v.string else null;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");

test "hy41_tp: the bill counts the rows each layer caches" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    var b: abi.Bill = .{};
    bill(&p, &.{}, &b);
    try testing.expectEqual(2 * 3 * (64 + 8 + 16), b.kv_per_token);
    try testing.expectEqual(2 * (3 * (64 + 8 + 3) + 2 * 16) * (24 + 2048), b.fixed_slot_bytes);
}

test "hy41_tp: the experts are held twice only where two contexts of 1M tokens still fit" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    // The release's rank.
    const h: Held = .{ .all = 79_957_339_912, .experts = 41_787_850_752, .four = true };
    const need = h.all + h.experts + beside(c);
    try testing.expectEqual(.on, blocksFor(c, &h, need));
    try testing.expectEqual(.no_room, blocksFor(c, &h, need - 1));
    try testing.expectEqual(.not_4_bits, blocksFor(c, &.{ .all = h.all, .experts = h.experts }, need));
    // This pack has two of the release's twelve indexed layers, whose caches grow. The machine lets the GPU hold 240 GiB.
    try testing.expect(need + long_users * 5 * cached(c, longest, 0) < 240 << 30);
}

test "hy41_tp: the experts are held twice only where both banks of every layer are at 4 bits" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    // The bits of layer 1's and of layer 2's banks: gate and up, down. 32 bits: floats.
    for ([_]struct { [4]u64, Blocks }{
        .{ .{ 4, 4, 4, 4 }, .on },         .{ .{ 4, 5, 4, 5 }, .not_4_bits },  .{ .{ 4, 8, 4, 8 }, .not_4_bits }, .{ .{ 8, 4, 8, 4 }, .not_4_bits },
        .{ .{ 4, 4, 8, 8 }, .not_4_bits }, .{ .{ 8, 8, 4, 4 }, .not_4_bits },  .{ .{ 4, 4, 4, 6 }, .not_4_bits }, .{ .{ 4, 6, 4, 4 }, .not_4_bits },
        .{ .{ 8, 8, 8, 8 }, .not_4_bits }, .{ .{ 4, 32, 4, 4 }, .not_4_bits },
    }) |x| for ([_]bool{ false, true }) |cut| {
        errdefer std.debug.print("bits {any}, cut {}\n", .{ x[0], cut });
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const h = try bankHeader(arena.allocator(), &p, x[0], cut);
        try testing.expectEqual(x[1], blocksFor(c, &h, std.math.maxInt(u64)));
        // Two layers of two banks, 17 experts each: half of a bank's codes, a scale and a bias of BF16 for 64 of them.
        const codes = 17 * @as(u64, c.routed_expert_hidden_size) * c.moe_intermediate_size / 2;
        try testing.expectEqual(codes * (2 * (x[0][0] + x[0][2]) + x[0][1] + x[0][3]) / 8 + 6 * codes / 16, h.experts);
    };
}

/// What `headerBytes` makes of rank 1's part of the banks of layers 1 and 2 at `bits`, in a whole pack or in one that is `cut` for the rank.
fn bankHeader(a: std.mem.Allocator, p: *const abi.Parsed, bits: [4]u64, cut: bool) !Held {
    const c = config.of(p);
    const k: u64 = c.routed_expert_hidden_size;
    const n: u64 = if (cut) c.moe_intermediate_size / 2 else c.moe_intermediate_size;
    var json: std.ArrayList(u8) = .empty;
    try json.appendSlice(a, "{");
    var names: std.ArrayList(u8) = .empty;
    for (bits, 0..) |b, i| {
        const down = i % 2 == 1;
        const rows, const inputs = if (down) .{ k, n } else .{ 2 * n, k };
        const stem = if (down) "down_proj" else "gate_up_proj";
        for ([_][]const u8{ "weight", "scales", "biases" }) |end| {
            const words = std.mem.eql(u8, end, "weight");
            const last = if (words) inputs * b / 32 else inputs / 64;
            const name = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{s}.{s}", .{ 1 + i / 2, stem, end });
            try json.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[17,{d},{d}],\"data_offsets\":[0,{d}]}},", .{ name, if (words) "U32" else "BF16", rows, last, 17 * rows * last * @as(u64, if (words) 4 else 2) });
            try names.print(a, "{s}{s}", .{ if (names.items.len == 0) "" else ",", name });
        }
    }
    const cut_of = "\"__metadata__\":{{\"" ++ TensorCut.part_key ++ "\":\"1/2\",\"" ++ TensorCut.cut_key ++ "\":\"{s}\"}}}}";
    if (cut) try json.print(a, cut_of, .{names.items}) else try json.appendSlice(a, "\"__metadata__\":{}}");
    var h: Held = .{};
    try headerBytes(a, json.items, p, 1, &h);
    return h;
}

test "hy41_tp: a long context narrows a pass, but no chunk that the launch names" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    // A quarter of what the release's weights leave on a machine with 256 GB.
    const room = 30_000_000_000;
    const million = 1 << 20;
    for ([_]struct { u64, u32 }{ .{ million / 8, 8192 }, .{ million / 4, 8192 }, .{ million, 2048 } }) |x| {
        errdefer std.debug.print("{d} tokens: {d} rows\n", .{ x[0], widest(c, room, x[0], 0, 16384, true) });
        try testing.expectEqual(x[1], widest(c, room, x[0], 0, 16384, true));
    }
    // Two users with a context that long fit beside the pass: this pack has two of the release's twelve indexed layers.
    try testing.expect(2 * 6 * cached(c, million, 0) + withMargin(passBytes(c, million, 2048 + rest, true)) < 4 * room);

    // The second copy leaves the width as it was: here a quarter of 40 GB is missing from the room.
    try testing.expectEqual(4096, widest(c, withCopy(36_900_000_000, 0), million, 0, 8192, true));
    try testing.expectEqual(2048, widest(c, withCopy(26_500_000_000, 0), million, 0, 8192, true));
    try testing.expectEqual(4096, widest(c, withCopy(26_500_000_000, 41_787_850_752), million, 0, 8192, true));

    try testing.expectEqual(4096, widest(c, 0, million, 4096, 512, true));
    try testing.expectEqual(8192, widest(c, 0, million, 16384, 512, true));
    try testing.expectEqual(64, widest(c, room, million, 0, 8192, false));
    try testing.expectEqual(64, widest(c, 0, million, 0, 8192, true));
}
