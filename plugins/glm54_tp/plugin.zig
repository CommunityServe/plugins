//! glm54_tp: GLM-5.4 (`glm_loop`) from MLX's affine conversions, whole on one Mac or shared by two over the server's
//! tensor route (`--dist tensor`). Text only.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const pack = @import("src/load.zig");
const fwd = @import("src/forward.zig");
const sparse = @import("src/sparse.zig");
const draft = @import("src/draft.zig");
const drafts = @import("src/drafts.zig");
const block = @import("src/block.zig");
const sliding_ring = kit.config.sliding_ring;
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "glm54_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &config.layout },
    .weights = &.{ .keep_key = &keepNone },
    .spec = &.{ .native_drafter = &drafter },
    .passes = &.{ .widest = &widestPass, .chunk = &passRows },
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline, .rank_bytes = &rankBytes },
};

/// The block drafter weighs its guesses itself, so the server hands it every round (`load`). The draft layer leaves that
/// to the server, which then also finds copies of the context.
var drafter: abi.NativeDrafter = .{ .step = &draftRound, .verify = &draftVerify, .finish = &draftFinish };

const Verdict = abi.Verdict;
const Array = mlx.mlx_array;
const gpa = std.heap.c_allocator;

pub const Model = struct { cfg: config.Config, m: fwd.Model, drafts: drafts.State = .{} };

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d: ?abi.DistOps = if (ctx.distOps()) |x| (if (x.world_size > 1) x.copy() else null) else null;
    if (d) |x| if (x.rank >= x.world_size or !pack.splits(config.of(ctx.parsed), x.world_size)) {
        out.* = Verdict.refuse(.unsupported, "glm54_tp: this tensor group cannot share the model's heads and widths evenly");
        return null;
    };
    if (!denseCache(ctx.settings_json.slice())) {
        out.* = Verdict.refuse(.unsupported, "glm54_tp: no quantized KV cache; load it with kv_quant off");
        return null;
    }
    return loadModel(ctx, .{ .ctx = ctx.stream.ctx }, d) catch |e| {
        std.log.err("glm54_tp: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "glm54_tp: out of memory"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

/// Whether the load keeps the cache's rows as the model writes them. The host tells a symmetric scheme by this setting
/// alone: its rows come back rounded, in views that look plain.
fn denseCache(settings: []const u8) bool {
    if (settings.len == 0) return true;
    const S = struct { kv_quant: []const u8 = "off" };
    const p = std.json.parseFromSlice(S, gpa, settings, .{ .ignore_unknown_fields = true }) catch return false;
    defer p.deinit();
    return std.mem.eql(u8, p.value.kv_quant, "off");
}

/// The whole model, or with `d` the part its rank holds.
pub fn loadModel(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, d: ?abi.DistOps) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const self = try gpa.create(Model);
    errdefer gpa.destroy(self);
    self.drafts = .{};
    self.cfg = config.of(ctx.parsed).*;
    drafter.every_round = self.cfg.block != null;
    const sh: pack.Shard = if (d) |x| .{ .rank = x.rank, .size = x.world_size } else .{};
    {
        var w = try pack.rankWeights(io, gpa, ctx.model_dir.slice(), &self.cfg, sh);
        defer w.deinit();
        self.m = .{ .c = &self.cfg, .w = try pack.bind(gpa, &w, &self.cfg, sh.size), .s = s, .shard = sh, .dist = d };
    }
    errdefer self.m.w.deinit(gpa);
    try self.m.w.join(gpa, s);
    // The whole tensors a rank's halves were cut from stay in MLX's pool otherwise.
    try mlx.check(mlx.mlx_clear_cache());
    return self;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const self: *Model = @ptrCast(@alignCast(mp));
    self.drafts.deinit();
    self.m.w.deinit(gpa);
    gpa.destroy(self);
}

/// A greedy round: guess, read, keep what the trunk agrees with.
fn draftRound(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const self: *Model = @ptrCast(@alignCast(mp));
    out.round = drafts.step(&self.m, &self.drafts, f) catch |e| return failed(e);
    return .ok;
}

fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const self: *Model = @ptrCast(@alignCast(mp));
    drafts.verify(&self.m, &self.drafts, f, out) catch |e| return failed(e);
    return .ok;
}

fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const self: *Model = @ptrCast(@alignCast(mp));
    out.round.position = drafts.finish(&self.m, &self.drafts, accepted) catch |e| return failed(e);
    return .ok;
}

fn failed(e: anyerror) Verdict {
    std.log.err("glm54_tp: the draft round failed: {t}", .{e});
    return Verdict.named(.failed, @errorName(e));
}

/// One slot's rows (a prompt's, a token or drafts to check), or a token for each of several, the same on every rank.
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const self: *Model = @ptrCast(@alignCast(mp));
    if (f.caches.len == 0 or f.positions.len != f.caches.len or f.rows == 0) return Verdict.refuse(.failed, "glm54_tp: a forward without its slots' rows");
    if (f.caches.len > 1 and f.rows > 1) return Verdict.refuse(.unsupported, "glm54_tp: several rows for one slot only");
    if (f.media.ctx != null or f.embeds.ctx != null or f.mask_add.ctx != null or f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "glm54_tp: text rows only, no layer capture");
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "glm54_tp: a forward without cache_ops");
    if (f.ids.ctx == null) {
        if (f.tokens.len != @as(usize, f.rows) * f.caches.len) return Verdict.refuse(.failed, "glm54_tp: tokens are not rows x slots");
        for (f.tokens.slice()) |t| if (t >= self.cfg.vocab) return Verdict.refuse(.failed, "glm54_tp: a token id past the vocabulary");
    }
    self.drafts.close();
    self.drafts.drop();
    // A prompt: another request's rounds say little about this one's.
    if (f.rows > 1) self.drafts.calib = .{ .head = true };
    run(&self.m, ops, f, out) catch |e| {
        std.log.err("glm54_tp: the forward failed: {t}", .{e});
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

/// The slots one after another. Each is handed to the GPU before the next is built: neither needs the other's sums, so
/// MLX would otherwise choose their order, and the ranks could choose differently.
fn run(m: *const fwd.Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = kit.mlx_ops.Graph.init(gpa, m.s);
    defer g.deinit();
    const slots = f.caches.len;
    const all = try g.reshape(try g.adopt(try kit.bases.kda_hybrid.host.tokenIds(f)), &.{ @intCast(slots), @intCast(f.rows) });
    var rows: std.ArrayList(Array) = .empty;
    defer rows.deinit(gpa);
    var said: std.ArrayList(Array) = .empty;
    defer said.deinit(gpa);
    for (f.caches.slice(), f.positions.slice(), 0..) |cache, at, i| {
        const ids = try g.sliceAxis(all, 0, @intCast(i), @intCast(i + 1));
        const st: fwd.Step = .{ .ops = ops, .cache = cache, .at = at, .rows = f.rows, .eval_every = f.eval_every };
        const h = try g.adopt(try if (m.c.block != null) block.trunk(m, st, ids) else if (m.c.drafts) draft.trunk(m, st, ids, true) else fwd.hidden(m, st, ids, null));
        if (f.want_hidden) try rows.append(gpa, h);
        const n = mlx.getShape(h)[1];
        const last = if (f.logits == .last_row) try g.sliceAxis(h, 1, n - 1, n) else h;
        const y = if (f.logits == .none) h else try g.adopt(try fwd.logits(m, last));
        if (f.logits != .none) try said.append(gpa, y);
        if (f.logits == .none and !f.want_hidden) {
            // Nothing goes back that the host could wait on: the last sums run here, on every rank.
            try mlx.check(mlx.mlx_array_eval(y));
        } else if (i + 1 < slots) try kit.mlx_ops.asyncMany(&.{y});
    }
    const last_rows: ?Array = if (f.want_hidden) try g.concat(rows.items, 1) else null;
    const scores: ?Array = if (f.logits != .none) try g.concat(said.items, 0) else null;
    if (last_rows) |x| out.hidden = .{ .ctx = g.escape(x).ctx };
    if (scores) |x| out.logits = .{ .ctx = g.escape(x).ctx };
}

/// The caches are whole on each rank. A repeated visit's entry is bounded by its window whatever the context.
fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{ .kv_per_token = 2 * c.rowWidth(), .fixed_slot_bytes = windowBytes(c), .prefill_bytes = &promptBytes };
}

/// What the repeated visits' entries, the one of the trunk's outputs for the draft layer and the block drafter's hold at
/// most: a ring's rows, one pass's more, doubled for a buffer that grows.
fn windowBytes(c: *const config.Config) u64 {
    const again: u64 = @as(u64, c.cycles - 1) * c.loop;
    const outputs: u64 = if (c.drafts) c.hidden else 0;
    const trunk = (sliding_ring.rows(c.window) + asked_rows + tail_rows) * (again * (c.latent + c.rope) + outputs);
    const own = if (c.block) |b| (sliding_ring.rows(b.window) + asked_rows + tail_rows) * @as(u64, b.layers) * 2 * b.rowWidth() else 0;
    return 2 * (trunk + own) * 2;
}

/// A pass of `chunk` rows into a cache of `seq` tokens, beside the weights: the caches, each layer's picks, a
/// launch's attention scores (stored, masked, as F32 and as shares) and the experts' rows.
fn promptBytes(p: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
    const c = config.of(p);
    // The sparse launch takes over once there are more tokens than picks, so a prompt's early passes, over few tokens held,
    // can need more than its last.
    const early = @min(seq, c.index_topk);
    return @max(passBytes(c, early, chunk, false), passBytes(c, seq, chunk, fwd.attended(c) and seq > early));
}

fn passBytes(c: *const config.Config, seq: u64, chunk: u32, direct: bool) u64 {
    // The host reads a prompt's short tail with the pass before it.
    const rows = @min(seq, @as(u64, chunk) + tail_rows);
    const kept = seq * 2 * c.rowWidth() + windowBytes(c);
    // The loop's picks are held until its last pass, and those of the layers around it until the next selection: the one the
    // loop starts with, the one before a new one, and the new one.
    var picks: u64 = 3;
    for (c.selects[c.prelude .. c.prelude + c.loop]) |s| picks += @intFromBool(s);
    const picked = picks * rows * 4 * @min(seq, c.index_topk);
    const most: fwd.Limits = .{};
    // Every token held is scored only until a pass starts with `fetch` of them; its rows then fetch the keys they read.
    // One row at least is taken whole.
    const scored = @min(seq, @as(u64, @intCast(most.fetch)) + rows);
    const attention = 10 * @min(@as(u64, c.heads) * rows * scored, @max(most.attention, c.heads * scored));
    // The fetched keys, their half that is summed, and room for the scores.
    const fetched = if (seq > most.fetch) 6 * @as(u64, most.picked) else 0;
    const index = if (fwd.summed(c)) 8 * @min(rows * seq, @max(most.sums, seq)) else 16 * @min(@as(u64, c.index_heads) * rows * seq, @max(most.index, c.index_heads * seq));
    // A pack with Q4_K scales is BF16: its gate and up are one array, and its experts' rows are added up where they lie
    // (`fwd.weighed`).
    const expert: u64 = if (c.blocks) 4 * c.expert + 2 * c.hidden else 4 * 2 * c.expert + 10 * c.hidden;
    const routed = rows * c.picked * expert;
    // The sparse launch reads the keys where they are. What is copied then is an entry whose buffer grows.
    const width: u64 = 2 * (c.latent + c.rope);
    const keys = if (direct) seq * (width + 2 * c.index_dim) else 3 * seq * width;
    // A quarter more than the pass's own arrays, for what MLX rounds up and keeps between them.
    // The draft layer reads each row as a pair, twice the width. The block drafter's input rows are held until the end
    // of the pass, and joined a part at a time.
    const pairs = if (c.block) |b| 2 * (b.tap_count + 4) * rows * c.hidden else if (c.drafts) 8 * rows * 2 * c.hidden else 0;
    // Beside the keys, the sparse launch takes its queries in two parts and what it writes.
    const reading = if (direct) @as(u64, c.heads) * rows * 2 * (2 * (c.latent + c.rope) + c.latent) + sparse.partBytes(c.heads, rows, c.index_topk + c.window) else @max(attention, fetched);
    const pass = picked + @max(reading + keys, index) + routed + 8 * rows * 2 * c.hidden + pairs;
    return kept + pass * 5 / 4 + kit.bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES;
}

/// The most rows the host adds to a prompt's last pass (`TAIL_MERGE_MAX`, less one).
const tail_rows: u64 = kit.bases.run.TAIL_MERGE_MAX - 1;
/// The widest prompt pass. A pass reads every expert of a layer once, or twice where its sums are made in halves.
const most_rows = 4096;
/// The widest a launch may ask for (`--prefill-chunk`).
const asked_rows = 8192;

/// A prompt pass of `most_rows`, or fewer where the context leaves no room for that many. Without this hook the host
/// prices a prompt as 64 heads of the full row width, several times what the shared compressed rows take.
fn widestPass(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    // The launch's own width stands, whatever the budget, as it does for the host's chunks.
    if (explicit != 0) return @min(explicit, asked_rows);
    var rows: u32 = most_rows;
    while (rows > @max(ladder, 1) and promptBytes(p, context, rows, 0, 0) > budget) rows /= 2;
    return rows;
}

fn passRows(_: *const abi.Parsed, _: u64, widest: u32) callconv(.c) u32 {
    return widest;
}

/// The plugin reads the pack and cuts its part itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn rankBytes(p: *const abi.Parsed, model_dir: abi.Str, _: abi.Str, _: u32, size: u32, out: *u64) callconv(.c) Verdict {
    const io = std.Io.Threaded.global_single_threaded.io();
    out.* = pack.residentBytes(io, gpa, model_dir.slice(), config.of(p), size) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn distPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn distServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "glm54_tp: a tensor group only, never a layer split");
}

fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    return hosts == 2 and pack.splits(config.of(p), hosts);
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

/// The tiny pack the parity test runs, with the byte tokenizer.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 256, .content = "<|end|>" },  .{ .id = 257, .content = "<|system|>" },
        .{ .id = 258, .content = "<|user|>" }, .{ .id = 259, .content = "<|assistant|>" },
    };
    return .{ .files = try a.dupe(kit.sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = config.tiny_json },
        .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
        .{ .name = "tokenizer_config.json", .bytes =
        \\{"eos_token":"<|end|>","chat_template":"{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"}
        },
        .{ .name = "model.safetensors", .bytes = @embedFile("src/fixtures/tiny.safetensors") },
    }) };
}

test {
    _ = config;
    _ = drafts;
    _ = @import("src/parity_test.zig");
    _ = @import("src/draft_test.zig");
    _ = @import("src/block_test.zig");
    _ = @import("src/q4k_test.zig");
    _ = @import("src/sparse_test.zig");
    _ = @import("src/bench.zig");
    _ = @import("src/block_bench.zig");
}
