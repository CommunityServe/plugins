//! What a prompt needs beside the weights, for the host's admission and for the width of a pass (MLX-free).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config = @import("../config.zig");
const Config = config.Config;
const max_rows = @import("fast/attn.zig").max_rows;
const block_rows = @import("fast/experts.zig").block_rows;
const trial = @import("trial.zig");
const Upper = @import("fast/head4.zig").Upper;
const small_wide = @import("fast/small_wide.zig");
const keys = @import("fast/keys.zig");
const packed12 = @import("fast/packed12.zig");
const latent_sum = @import("latent_sum.zig");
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
    return widest(config.of(p), withCopy(room, copied.load(.monotonic)), context, explicit, ladder, kit.mlx_device.naxAvailable());
}

/// The bytes of the second copies that a load holds, nearly all the experts'. The host gives a pass a quarter of what the weights leave free, so they
/// would halve the passes: 2,048 rows in place of 4,096, and 7 % more time for a prompt of 8K. `beside` has kept the room for the pass, so their share
/// is given back.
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

/// The bytes that rank `rank` of a pair holds of the pack in `dir`, and its second copies of the experts and the head where the load makes them.
pub fn rankBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, p: *const abi.Parsed, rank: u32) !u64 {
    const h = try held(io, gpa, dir, p, rank);
    return h.all + Copies.here(p, &h).bytes(&h);
}

/// Bytes of a pack's tensors as a load holds them: `all`, and the `experts`' two banks among them. `four`: both are at 4 bits in every layer.
/// `latent`: what a rank's sums of latent rows would take beside them (`latent_sum.zig`).
/// `head`: what the head's second copy would take beside them; 0 where nothing reads one. `head_bf16`: its scales and biases are BF16, as the
/// kernels of the copy read them. `expanded` is separate, for the full width BF16 rows of the 8-bit head. `lossless`: the experts are BF16 numbers in
/// 12 bits, there once and in blocks.
pub const Held = struct { all: u64 = 0, experts: u64 = 0, four: ?bool = null, affine: bool = true, head: u64 = 0, head_bf16: bool = true, expanded: u64 = 0, latent: u64 = 0, lossless: bool = false };

/// The local plan also sets admission's upper bound. A peer can veto the expanded head at load.
pub const Copies = struct {
    blocks: Blocks,
    head: HeadCopy,
    bf16: enum { unused, off, no_matrix_unit, no_room, peer, on } = .unused,
    /// `not_4_bits`: a pack without loss would need twice the room for the same milliseconds.
    latent: enum { unused, not_4_bits, no_matrix_unit, no_room, on } = .unused,

    pub fn here(p: *const abi.Parsed, h: *const Held) Copies {
        return of(config.of(p), h, matrix_unit orelse kit.mlx_device.naxAvailable(), kit.system.deviceWorkingSet());
    }

    /// `ceiling`: the bytes the GPU may hold. The experts' copy goes first: it saves more.
    fn of(c: *const Config, h: *const Held, unit: bool, ceiling: u64) Copies {
        const one = @import("fast/experts.zig").oneExperts();
        var x: Copies = .{ .blocks = if (h.lossless) .lossless else if (!unit) .no_matrix_unit else if (one) onlyFor(c, h, ceiling) else blocksFor(c, h, ceiling), .head = .on };
        if (h.head == 0) x.head = .unused else if (!h.head_bf16) x.head = .scales_not_bf16 else if (!unit) x.head = .no_matrix_unit else if (h.all + x.bytes(h) + beside(c) > ceiling) x.head = .no_room;
        // The first to go where memory is short: it saves the least.
        if (h.latent != 0) x.latent = if (h.four != true) .not_4_bits else if (!unit) .no_matrix_unit else if (h.all + x.bytes(h) + h.latent + beside(c) > ceiling) .no_room else .on;
        // Never displace the others for a trial.
        if (h.expanded != 0) x.bf16 = if (!trial.wanted()) .off else if (!unit) .no_matrix_unit else if (h.all + x.bytes(h) + h.expanded + beside(c) > ceiling) .no_room else .on;
        return x;
    }

    /// What a pass gets back of the share it loses to the weights (`copied`): that of the copies, and of what a pack without loss holds more in its
    /// experts than one at 4 bits, 12 bits a number for 4.5. Only where `beside` has room for it.
    pub fn given(x: Copies, c: *const Config, h: *const Held, ceiling: u64) u64 {
        const more = if (h.lossless and h.all + beside(c) <= ceiling) h.experts / 8 * 5 else 0;
        return x.bytes(h) + more;
    }

    pub fn bytes(x: Copies, h: *const Held) u64 {
        return (if (x.blocks == .on) h.experts else 0) + (if (x.head == .on) h.head else 0) + (if (x.bf16 == .on) h.expanded else 0) + (if (x.latent == .on) h.latent else 0);
    }
};

/// Whether a load holds the head a second time in 4 bits (`fast/head4.zig`), or why not. `unused`: no pair, no rounds, or another
/// format. `scales_not_bf16`: a tool wrote the head's scales or biases in another type. `no_bound`: the load finds a column that has none.
pub const HeadCopy = enum { on, unused, scales_not_bf16, no_matrix_unit, no_room, no_bound };

/// Whether a load holds the experts a second time in blocks (`fast/experts.zig`), or why not. `lossless`: once, at 12 bits.
pub const Blocks = enum { on, only, not_4_bits, no_matrix_unit, no_room, lossless };

/// Stands in for the GPU's matrix unit: a test's.
pub var matrix_unit: ?bool = null;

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

// The single copy is in all. The room for chats is free for staging while the load is in progress.
fn onlyFor(c: *const Config, h: *const Held, ceiling: u64) Blocks {
    if (h.four != true or !h.affine or c.routed_expert_hidden_size % 64 != 0 or c.moe_intermediate_size % 128 != 0) return .not_4_bits;
    return if (h.all + beside(c) <= ceiling) .only else .no_room;
}

/// What has to fit beside the weights: the chats, a pass and the kept prompts.
pub fn beside(c: *const Config) u64 {
    const rows = 4096 + rest;
    return long_users * cached(c, longest, c.sliding_window + rows) + withMargin(passBytes(c, longest, rows, true)) + kept_prompts;
}

/// From the files' headers: a whole tensor counts with the part it cuts, one already cut for a rank with all of its bytes. `rank` null: one
/// Mac holds everything.
pub fn held(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, p: *const abi.Parsed, rank: ?u32) !Held {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var sum: Held = .{ .lossless = config.kind(p) == .lossless };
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
    const unit = matrix_unit orelse kit.mlx_device.naxAvailable();
    const hidden = config.of(p).hidden_size;
    const cut: TensorCut = try .parse(a, text(meta, TensorCut.part_key), text(meta, TensorCut.cut_key));
    var it = doc.map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (!config.reads(p, name)) continue;
        const t = try std.json.parseFromValueLeaky(Tensor, a, kv.value_ptr.*, .{ .ignore_unknown_fields = true });
        const bytes = try std.math.sub(u64, t.data_offsets[1], t.data_offsets[0]);
        const own = if (rank == null or cut.names.contains(name)) null else try config.partOf(config.of(p), name, t.shape, rank.?);
        const expert = std.mem.indexOf(u8, name, ".mlp.experts.") != null;
        const stored = if (own) |x| @divExact(bytes, x.len) * (x.to - x.from) else bytes;
        const part = if (sum.lossless and expert) packed12.heldBytes(name, stored, t.shape[t.shape.len - 1]) else stored;
        // BF16 in the pack, F32 in the forward; the router in both (`experts.Experts.narrow`).
        const router = std.mem.endsWith(u8, name, ".mlp.gate.weight");
        sum.all += if (config.wide(name) and std.mem.eql(u8, t.dtype, "BF16")) @as(u64, if (router) 3 else 2) * part else part;
        if (unit and t.shape.len == 2 and t.shape[1] * 4 == hidden and std.mem.eql(u8, t.dtype, "U32"))
            sum.all += small_wide.billed(name, part, hidden);
        if (unit and std.mem.eql(u8, t.dtype, "U32")) sum.all += keys.billed(name, part, 4 * t.shape[t.shape.len - 1]);
        if (rank != null) sum.latent += latent_sum.billed(name, part);
        // A lone row of a pair's rounds reads the copy (`rounds.Rounds.picked`).
        const coded = std.mem.eql(u8, t.dtype, "U32");
        if (std.mem.eql(u8, name, "lm_head.weight") and t.shape.len == 2 and hidden > 0 and t.shape[1] * @as(u64, if (coded) 4 else 1) == hidden and (coded or std.mem.eql(u8, t.dtype, "BF16"))) {
            const n = part / hidden / @as(u64, if (coded) 1 else 2);
            if (rank != null and config.drafter(p) != null) sum.head = Upper.bytes(n, hidden, coded);
            if (coded and n >= 32 and n % 32 == 0 and hidden % 128 == 0) sum.expanded = 2 * part;
        }
        if (std.mem.eql(u8, name, "lm_head.scales") or std.mem.eql(u8, name, "lm_head.biases")) sum.head_bf16 = sum.head_bf16 and std.mem.eql(u8, t.dtype, "BF16");
        if (!expert) continue;
        sum.experts += part;
        if (sum.lossless) continue;
        const side = std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases");
        sum.affine = sum.affine and std.mem.eql(u8, t.dtype, if (side) "BF16" else "U32");
        if (side) continue;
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
    const h: Held = .{ .all = 80_086_314_760, .experts = 41_787_850_752, .four = true };
    const need = h.all + h.experts + beside(c);
    try testing.expectEqual(.on, blocksFor(c, &h, need));
    try testing.expectEqual(.no_room, blocksFor(c, &h, need - 1));
    const one = need - h.experts;
    try testing.expectEqual(.only, onlyFor(c, &h, one));
    try testing.expectEqual(.no_room, onlyFor(c, &h, one - 1));
    try testing.expectEqual(.not_4_bits, onlyFor(c, &.{ .four = true, .affine = false }, need));
    try testing.expectEqual(.not_4_bits, blocksFor(c, &.{ .all = h.all, .experts = h.experts }, need));
    // This pack has two of the release's twelve indexed layers, whose caches grow. The machine lets the GPU hold 240 GiB.
    try testing.expect(need + long_users * 5 * cached(c, longest, 0) < 240 << 30);
}

test "hy41_tp lossless: two contexts of 1M tokens fit beside the release's rank, and its passes stay as wide as beside 4 bits" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    // From the headers of the release's 132 files and the outliers of two banks, rounded up.
    const h: Held = .{ .all = 154_400_000_000, .experts = 111_900_000_000, .lossless = true, .head = Upper.bytes(60416, 3072, false) };
    const ceiling: u64 = 240 << 30;
    const copies: Copies = .of(c, &h, true, ceiling);
    try testing.expectEqual(Copies{ .blocks = .lossless, .head = .on }, copies);
    try testing.expectEqual(h.head, copies.bytes(&h));
    // This pack has two of the release's twelve indexed layers.
    try testing.expect(h.all + h.head + beside(c) + long_users * 5 * cached(c, longest, 0) < ceiling);
    const room = (ceiling - h.all) / 4;
    try testing.expectEqual(2048, widest(c, room, longest, 0, 8192, true));
    try testing.expectEqual(4096, widest(c, withCopy(room, copies.given(c, &h, ceiling)), longest, 0, 8192, true));
    // Without room for the chats a pass gets nothing back.
    const short = h.all + beside(c) - 1;
    try testing.expectEqual(0, Copies.of(c, &h, true, short).given(c, &h, short));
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
        try testing.expectEqual(if (x[1] == .on) Blocks.only else Blocks.not_4_bits, onlyFor(c, &h, std.math.maxInt(u64)));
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

test "hy41_tp: the bill counts a router in F32 and in BF16, another tensor that the forward needs in F32 once" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    for ([_]struct { []const u8, u64 }{ .{ "model.layers.1.mlp.gate.weight", 6 }, .{ "model.layers.1.input_layernorm.weight", 4 }, .{ "model.embed_tokens.weight", 2 } }) |x| {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const json = try std.fmt.allocPrint(arena.allocator(), "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[17,64],\"data_offsets\":[0,2176]}}}}", .{x[0]});
        var h: Held = .{};
        try headerBytes(arena.allocator(), json, &p, 1, &h);
        try testing.expectEqual(17 * 64 * x[1], h.all);
    }
}

test "hy41_tp small_wide: the bill counts the BF16 numbers of the target's small matrices including the shared gate and up" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const was = matrix_unit;
    defer matrix_unit = was;
    // The rank's share of the 393216 codes, and whether it also holds their BF16 values.
    for ([_]struct { []const u8, u64, bool }{
        .{ "model.layers.1.self_attn.q_a_proj.weight", 393216, true },
        .{ "model.layers.1.self_attn.kv_a_proj_with_mqa.weight", 393216, true },
        .{ "model.layers.1.mlp.routed_expert_down_proj.weight", 393216, true },
        .{ "model.layers.1.mlp.shared_experts.gate_proj.weight", 196608, true },
        .{ "model.layers.1.mlp.shared_experts.up_proj.weight", 196608, true },
        .{ "model.layers.1.self_attn.q_b_proj.weight", 196608, false },
        .{ "model.dfly_layers.0.self_attn.q_a_proj.weight", 393216, false },
    }) |x| {
        const json = try std.fmt.allocPrint(arena.allocator(), "{{\"{s}\":{{\"dtype\":\"U32\",\"shape\":[128,768],\"data_offsets\":[0,393216]}}}}", .{x[0]});
        for ([_]bool{ false, true }) |unit| {
            matrix_unit = unit;
            var h: Held = .{};
            try headerBytes(arena.allocator(), json, &p, 1, &h);
            try testing.expectEqual(if (unit and x[2]) 3 * x[1] else x[1], h.all);
        }
    }
}

test "hy41_tp key rows: the bill counts those of the target's and of the drafter's layers where there is a matrix unit" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const was = matrix_unit;
    defer matrix_unit = was;
    // Eight heads: 192 of each one's 448 rows, two bytes a number.
    for ([_][]const u8{ "model.layers.1.self_attn.kv_b_proj.weight", "model.dfly_layers.0.self_attn.kv_b_proj.weight" }) |name| {
        const json = try std.fmt.allocPrint(arena.allocator(), "{{\"{s}\":{{\"dtype\":\"U32\",\"shape\":[3584,128],\"data_offsets\":[0,{d}]}}}}", .{ name, 8 * 448 * 512 });
        var bytes: [2]u64 = undefined;
        for (&bytes, [_]bool{ false, true }) |*b, unit| {
            matrix_unit = unit;
            var h: Held = .{};
            try headerBytes(arena.allocator(), json, &p, 1, &h);
            b.* = h.all;
        }
        try testing.expect(bytes[0] > 0);
        try testing.expectEqual((448 + 2 * 192) * bytes[0], 448 * bytes[1]);
    }
}

test "hy41_tp latent sum: a rank is billed the other's part of the shared expert and both closes, to the byte, or none of it" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const half = 1536 * 3072 / 2;
    // This rank's bytes of a tensor, and what it holds of it beside them.
    for ([_]struct { []const u8, []const u8, u64, u64 }{
        .{ "shared_experts.gate_proj.weight", "[1536,768]", half, half },
        .{ "shared_experts.up_proj.weight", "[1536,768]", half, half },
        .{ "shared_experts.up_proj.scales", "[1536,48]", half / 32, half / 32 },
        .{ "shared_experts.down_proj.weight", "[3072,384]", half, 2 * half },
        .{ "routed_expert_up_proj.weight", "[3072,384]", 2 * half, 2 * half },
        .{ "routed_expert_down_proj.weight", "[1536,768]", 2 * half, 0 },
    }) |x| {
        const codes = std.mem.endsWith(u8, x[0], ".weight");
        const json = try std.fmt.allocPrint(arena.allocator(), "{{\"model.layers.1.mlp.{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[0,{d}]}}}}", .{
            x[0], if (codes) "U32" else "BF16", x[1], @as(u64, if (codes) 2 * half else half / 16),
        });
        const was = matrix_unit;
        defer matrix_unit = was;
        matrix_unit = false;
        var h: Held = .{};
        try headerBytes(arena.allocator(), json, &p, 1, &h);
        try testing.expectEqual([2]u64{ x[2], x[3] }, [2]u64{ h.all, h.latent });
        // One Mac has no sums.
        h = .{};
        try headerBytes(arena.allocator(), json, &p, null, &h);
        try testing.expectEqual(0, h.latent);
    }
    // The release's rank. Where not all fits, the experts' and the head's copies stay.
    const c = config.of(&p);
    const h: Held = .{ .all = 80_086_314_760, .experts = 41_787_850_752, .four = true, .head = Upper.bytes(60416, 3072, true), .latent = 600_000_000 };
    const one = @import("fast/experts.zig").oneExperts();
    const others = (if (one) 0 else h.experts) + h.head;
    const need = h.all + others + h.latent + beside(c);
    const all = Copies.of(c, &h, true, need);
    try testing.expectEqual(.on, all.latent);
    try testing.expectEqual(others + h.latent, all.bytes(&h));
    const short = Copies.of(c, &h, true, need - 1);
    try testing.expectEqual(.no_room, short.latent);
    try testing.expectEqual(others, short.bytes(&h));
    try testing.expectEqual(.no_matrix_unit, Copies.of(c, &h, false, need).latent);
    var lossless = h;
    lossless.four = null;
    lossless.lossless = true;
    try testing.expectEqual(.not_4_bits, Copies.of(c, &lossless, true, std.math.maxInt(u64)).latent);
}

test "hy41_tp one row: the head's second copy is billed to a rank whose rounds read it, where it fits beside the experts'" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    try testing.expect(config.draftOn(&p));
    const c = config.of(&p);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    // 256 columns of 3072 codes at 8 bits, and at 4.
    for ([_]struct { ?u32, u64, u64 }{ .{ 0, 768, 128 * 1541 }, .{ 1, 768, 128 * 1541 }, .{ 1, 384, 0 }, .{ null, 768, 0 } }) |x| {
        const json = try std.fmt.allocPrint(arena.allocator(), "{{\"lm_head.weight\":{{\"dtype\":\"U32\",\"shape\":[256,{d}],\"data_offsets\":[0,{d}]}}}}", .{ x[1], 1024 * x[1] });
        var h: Held = .{};
        try headerBytes(arena.allocator(), json, &p, x[0], &h);
        try testing.expectEqual(x[2], h.head);
        try testing.expectEqual(if (x[1] == 768) 2 * h.all else 0, h.expanded);
        try testing.expectEqual(1024 * x[1] / @as(u64, if (x[0] == null) 1 else 2), h.all);
    }
    // The release's rank: the experts' copy goes first, and where only that one fits the head goes without.
    const h: Held = .{ .all = 80_086_314_760, .experts = 41_787_850_752, .four = true, .head = Upper.bytes(60416, 3072, true) };
    const need = h.all + h.experts + beside(c);
    const reader = @import("fast/experts.zig");
    reader.test_one = false;
    defer reader.test_one = null;
    for ([_]struct { u64, bool, Blocks, HeadCopy, u64 }{
        .{ need + h.head, true, .on, .on, h.experts + h.head },
        .{ need + h.head - 1, true, .on, .no_room, h.experts },
        .{ need - 1, true, .no_room, .on, h.head },
        .{ need - h.experts, true, .no_room, .no_room, 0 },
        .{ need + h.head, false, .no_matrix_unit, .no_matrix_unit, 0 },
    }) |x| {
        const got: Copies = .of(c, &h, x[1], x[0]);
        try testing.expectEqual(Copies{ .blocks = x[2], .head = x[3] }, got);
        try testing.expectEqual(x[4], got.bytes(&h));
    }
    try testing.expectEqual(.unused, Copies.of(c, &.{ .all = h.all }, true, need).head);
    var other = h;
    other.head_bf16 = false;
    try testing.expectEqual(.scales_not_bf16, Copies.of(c, &other, true, need + h.head).head);

    reader.test_one = null;
    const one = need - h.experts;
    const exact = Copies.of(c, &h, true, one);
    try testing.expectEqual(Copies{ .blocks = .only, .head = .no_room }, exact);
    try testing.expectEqual(one, withCopy(one, exact.bytes(&h)));
    const both = Copies.of(c, &h, true, one + h.head);
    try testing.expectEqual(Copies{ .blocks = .only, .head = .on }, both);
    try testing.expectEqual(h.head, both.bytes(&h));
    try testing.expectEqual(.no_matrix_unit, Copies.of(c, &h, false, need).blocks);
}

test "hy41_tp BF16 head: both copies fit to the byte, and only the original is charged for a plain pack" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.wide_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const json =
        \\{"lm_head.weight":{"dtype":"BF16","shape":[120832,3072],"data_offsets":[0,742391808]}}
    ;
    var h: Held = .{};
    try headerBytes(arena.allocator(), json, &p, 1, &h);
    try testing.expectEqual(@as(u64, 371195904), h.all);
    try testing.expectEqual(0, h.expanded);
    // Such a pack's own numbers give the copy that a lone row reads.
    try testing.expectEqual(Upper.bytes(60416, 3072, false), h.head);
    h = .{ .all = 80_086_314_760, .experts = 41_787_850_752, .four = true, .head = Upper.bytes(60416, 3072, true), .expanded = h.all };
    const reader = @import("fast/experts.zig");
    reader.test_one = false;
    defer reader.test_one = null;
    const need = h.all + h.experts + h.head + h.expanded + beside(c);
    trial.test_wanted = false;
    defer trial.test_wanted = null;
    try testing.expectEqual(.off, Copies.of(c, &h, true, need).bf16);
    trial.test_wanted = true;
    try testing.expectEqual(.no_matrix_unit, Copies.of(c, &h, false, need).bf16);
    const almost = Copies.of(c, &h, true, need - 1);
    try testing.expectEqual(.no_room, almost.bf16);
    try testing.expectEqual(h.experts + h.head, almost.bytes(&h));
    const exact = Copies.of(c, &h, true, need);
    try testing.expectEqual(.on, exact.bf16);
    try testing.expectEqual(h.experts + h.head + h.expanded, exact.bytes(&h));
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
