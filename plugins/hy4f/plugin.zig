//! hy4f: Tencent Hy4-flash as an outside model plugin, text only. The forward is this plugin's (`src/model.zig`); an
//! EXL3 pack's projections and resident routed experts are the quant plugin's that claims the pack (turboexl3_hy4f),
//! reached through the host (`kit.outside_model`). A dense pack (the fixture) runs alone. Serial (one slot a forward).
//! Speculative decoding is the engine's PLD, or, where the pack carries one, its DFly2 drafter (`src/dfly.zig`) as the
//! engine's native drafter (`step` for a greedy request; `verify` and `finish` for a sampled one, which the engine
//! accepts itself; `src/round.zig`), which needs a host that hands a native round the slot's engine cache and settles
//! its KV after it (`Forward.settles_round`; `SpecHooks.native_drafter`).
//! copied_from: CommunityServe/plugins plugins/inkling2/plugin.zig (the table, `forward`'s checks, `run`,
//! `conformanceFixture`, the native drafter's `step`); edits: no streamed bank, no meters, the sampled rounds' hooks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const ops = kit.mlx_ops;
const model = @import("src/model.zig");
const load_mod = @import("src/load.zig");
const reference = @import("src/reference.zig");
const dump = @import("src/dump.zig");
const engram_hook = @import("src/engram_hook.zig");
const pf_reuse = @import("src/pf_reuse.zig");
const sparse_sk = @import("src/sparse_sk.zig");
const idx_sel = @import("src/idx_sel.zig");
const bill_kit = @import("src/bill_kit.zig");
pub const round_mod = @import("src/round.zig");
pub const config = @import("config.zig");

pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "hy4f",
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
    .release_slot = &releaseSlot,
    .cache = &.{ .layout = &config.layout, .resume_prompt = &resumePrompt },
    .weights = &.{ .keep_key = &keepKey, .resident_bytes = &residentBytes },
    .spec = &spec_hooks,
    .meters = &meters,
    .passes = &pass_hooks,
};

/// `ModelTable.passes`: hy4f cuts its own prompt passes at the width its published text and digests ran at
/// (`config.passWidth`: 3,584 rows where they fit the engine's share), every pass at that width but a prompt's last.
const pass_hooks: abi.PassHooks = .{ .widest = &passWidest, .chunk = &passChunk };

fn passWidest(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    _ = ladder;
    const c = config.configFor(config.of(p).*, .gpu);
    return config.passWidth(&c, serveOf(&c), budget, context, explicit);
}

fn passChunk(_: *const abi.Parsed, rows: u64, widest: u32) callconv(.c) u32 {
    _ = rows;
    return widest;
}

/// `CacheHooks.resume_prompt`, called before a prefill with the whole prompt: the plugin keeps no conversation state,
/// so 0 (the engine prefills the prompt as it would without the hook). Under `Config.engram_ahead` with an Engram it
/// keeps the prompt for the Engram's read-ahead of each next chunk (`engram_hook.Ahead`); otherwise it drops any kept
/// one. Under `Switches.reuse` it keeps the prompt's length, so the run carried across its chunks ends with its last
/// (`pf_reuse.promptStart`).
fn resumePrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), media_rows: abi.Array) callconv(.c) u64 {
    _ = slot;
    _ = media_rows;
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    if (ld.m.cfg.engram_ahead and ld.engram != null) ld.ahead.set(prompt.slice()) else ld.ahead.clear();
    pf_reuse.promptStart(&ld.m.cfg, prompt.len);
    return 0;
}

/// The request's `[dfly-stats]` line (`round_mod.meterLine`); none without the drafter or before a round.
fn meters(mp: *anyopaque, slot: u32, out: *abi.Str) callconv(.c) void {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    const d = ld.dfly orelse {
        out.* = .{};
        return;
    };
    out.* = abi.Str.of(round_mod.meterLine(d, slot, &meters_buf));
}
var meters_buf: [256]u8 = undefined;

/// The drafter as the engine's native drafter. Its pointer is set only while a loaded model serves the drafter
/// (`Config.dfly`; `load`, `unload`): a host that sees any native drafter turns PLD off, so a pack without a drafter
/// leaves the engine's PLD on. The host reads it per request, after the load.
// Hy4's DFly2 rounds pay at every draft count it serves: every round drafts (`every_round`, no round policy). A sampled
// request's rounds go through `verify` and `finish` (the engine's accept), a greedy one's through `step`.
pub const native_drafter: abi.NativeDrafter = .{ .step = &step, .verify = &verify, .finish = &finish, .every_round = true };
var spec_hooks: abi.SpecHooks = .{ .warmup_shapes = &warmupShapes };

/// The verify width a round runs (`Dfly.drafts` + 1) when the drafter is served.
fn warmupShapes(p: *const abi.Parsed, out: [*]u32, cap: u32) callconv(.c) u32 {
    if (cap == 0 or p.private == null) return 0;
    const d = config.of(p).dfly orelse return 0;
    out[0] = d.drafts + 1;
    return 1;
}

/// `NativeDrafter.step`: one greedy draft round on the slot's engine cache (`src/round.zig`).
fn step(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    var res: round_mod.Result = .{};
    round_mod.round(ld, f, .{}, &res) catch |e| {
        kit.log.err("hy4f: draft round failed: {s}\n", .{@errorName(e)});
        return Verdict.named(.failed, @errorName(e));
    };
    out.round = res.round;
    return .ok;
}

/// `NativeDrafter.verify`: a sampled round's draft and verify on the slot's engine cache, left open (`round_mod.verify`).
fn verify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    round_mod.verify(ld, f, .{}, out) catch |e| {
        kit.log.err("hy4f: draft verify failed: {s}\n", .{@errorName(e)});
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

/// `NativeDrafter.finish`: the open verify's first `accepted` drafts kept (`round_mod.finish`).
fn finish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    round_mod.finish(ld, accepted, out) catch |e| {
        kit.log.err("hy4f: draft finish failed: {s}\n", .{@errorName(e)});
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

/// hy4f's Bill (`config.billFor`) for the parse's config as a GPU load runs it (`config.configFor` at `.gpu`: the stock
/// ABI hands the bill no stream, and the engine serves on the GPU): per-token KV, the slot's rings and the prompt
/// forward's working set (`prefillBytes`). The resident weights are `residentBytes`.
fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.configFor(config.of(p).*, .gpu);
    out.* = config.billFor(&c, &prefillBytes);
}

/// `Bill.prefill_bytes`: one prompt forward's working set (`config.promptBytes`) for the parse's config as a GPU load
/// runs it, on the routes this process's forward takes (`serveOf`). The engine's own terms hold the KV and the
/// margin; `kv_bits` (the forward keeps f32 rows) and `warm` (the engine's credit) price nothing here.
fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 {
    _ = .{ kv_bits, warm };
    const c = config.configFor(config.of(p).*, .gpu);
    return config.promptBytes(&c, serveOf(&c), seq, chunk);
}

/// The runtime facts the forward's routes read for `c` (a config as its load runs it). The prompt attention kernel's
/// route has one owner, `sparse_sk.serves`, which the forward reads too (`model.attendSparse`): here at an indexed and at
/// a sliding layer's geometry, under the options that serve the kernel (`attn_sparse`, `sparse_sk`); the kept group keys'
/// re-pool launch has one owner too, `idx_sel.poolServesHere`, which `idx_sel.poolLaunch` reads. It stays out of
/// `config.configFor`, which is MLX-free; it reads no memory (memory_census.tsv). The reuse raise's row floor is
/// `pf_reuse.min_rows`, which `pf_reuse.begin` reads.
pub fn serveOf(c: *const config.Config) config.Serve {
    const on = c.opts.attn_sparse and c.opts.sparse_sk;
    const lat: c_int = @intCast(c.kv_lora_rank);
    const row: c_int = @intCast(c.kv_lora_rank + c.qk_rope);
    return .{
        .sk_indexed = on and sparse_sk.serves(@intCast(c.heads), lat, row),
        .sk_sliding = on and sparse_sk.serves(@intCast(c.swa_heads), lat, row),
        .pool_kernel = c.idx_poolf and idx_sel.poolServesHere(@intCast(c.idx_head_dim), @intCast(c.idx_ratio), @intCast(c.qk_rope)),
        .reuse_min_rows = pf_reuse.min_rows,
    };
}

/// The text model only; never an Engram table (`config.keeps`).
fn keepKey(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    return config.keeps(key.slice());
}

/// The resident bytes of a GPU load, the one the engine makes (`config.residentFor` at `.gpu`), over a walk of the
/// pack's safetensors headers at `model_dir` (`bill_kit.PackVisitor` with this plugin's `keep_key`, `config.storedOf`):
/// the tensors the load keeps, its copies in place of those it frees, the Engram's 256 MiB LRU, the drafter's. A walk
/// that cannot read a file the pack names is refused by name.
fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, _: abi.Str, _: u64, out: *u64) callconv(.c) Verdict {
    const c = config.of(p);
    // A refusal's text lives in the visitor, which the host reads after the call returns.
    resident_walk = .{
        .io = std.Io.Threaded.global_single_threaded.io(),
        .gpa = gpa,
        .model_dir = model_dir.slice(),
        .keep = .{ .p = p, .key = &keepKey },
    };
    const v = resident_walk.visitor();
    const s = switch (config.storedOf(c, &v)) {
        .ok => |x| x,
        .refused => |r| return r,
    };
    out.* = config.residentFor(c, .gpu, &s, @as(u64, engram_hook.engram.store.default_mb) << 20);
    return .ok;
}
var resident_walk: bill_kit.PackVisitor = undefined;

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const ld = load_mod.load(ctx) catch |e| {
        kit.log.err("hy4f: load failed: {s}\n", .{@errorName(e)});
        out.* = Verdict.named(.failed, @errorName(e));
        return null;
    };
    if (ld.dfly != null) spec_hooks.native_drafter = &native_drafter;
    // the lossy decode profile's engagement lines
    const c = &ld.m.cfg;
    if (c.opts.dfly_typical > 0) {
        if (ld.dfly) |d| {
            kit.log.info("hy4f: LOSSY HY4F_LOSSY_TYPICAL={d}: draft rounds keep a draft its verify row's argmax disagrees with when its probability there exceeds min(1, {d} x exp(-H)) (temperature 1, the suppress mask applied); the bonus token stays the argmax\n", .{ d.cfg.typical, d.cfg.typical });
        } else kit.log.warn("hy4f: HY4F_LOSSY_TYPICAL is set but no drafter is served: it changes nothing\n", .{});
    }
    return ld;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    if (ld.dfly != null) spec_hooks.native_drafter = null;
    pf_reuse.release();
    ld.deinit();
}

/// A request's slot is gone: `Switches.reuse`'s run carried from its prompt (a request that ends inside its prompt)
/// is put back, and a sampled round's open verify of that slot is dropped. The drafter's per-slot tails stay as before.
fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    if (ld.pending.open and ld.pending.v.slot == slot) ld.pending.clear();
    pf_reuse.release();
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *load_mod.Loaded = @ptrCast(@alignCast(mp));
    const m = &ld.m;
    if (!abi.declaresMode(ld.caps, f.mode)) return Verdict.refuse(.unsupported, "hy4f: serial decode only (no batched rows)");
    if (f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "hy4f: no layer capture");
    const cops = f.cache_ops orelse return Verdict.refuse(.failed, "hy4f: a decoder needs the engine's cache");
    const slots = f.caches.len;
    if (slots == 0 or f.rows == 0 or f.positions.len != slots) return Verdict.refuse(.failed, "hy4f: tokens are not rows x slots");
    if (f.ids.ctx == null) {
        const ids = f.tokens.slice();
        if (ids.len != f.rows * slots) return Verdict.refuse(.failed, "hy4f: tokens are not rows x slots");
        for (ids) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "hy4f: token id past the vocabulary");
    }
    run(ld, f, cops, out) catch |e| {
        kit.log.err("hy4f: forward failed: {s}\n", .{@errorName(e)});
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

/// Each slot on its own cache and position; the rows stack slot after slot.
fn run(ld: *load_mod.Loaded, f: *const abi.Forward, cops: *const abi.CacheOps, out: *abi.ForwardOut) !void {
    const m = &ld.m;
    var g = ops.Graph.init(gpa, m.s);
    defer g.deinit();
    const rows: c_int = @intCast(f.rows);
    var hiddens: std.ArrayList(ops.Array) = .empty;
    defer hiddens.deinit(gpa);
    var head_ins: std.ArrayList(ops.Array) = .empty;
    defer head_ins.deinit(gpa);
    const tail: c_int = @intCast(@min(@as(u64, @intCast(rows)), config.head_tail_rows));
    for (f.caches.slice(), f.positions.slice(), 0..) |cache, pos, i| {
        const si: c_int = @intCast(i);
        const ids = if (f.ids.ctx != null)
            try g.reshape(try g.slice(.{ .ctx = f.ids.ctx }, &.{ si, 0 }, &.{ si + 1, rows }), &.{rows})
        else
            try g.fromSlice(u32, f.tokens.slice()[i * f.rows ..][0..f.rows], &.{rows});
        const ids_u = if (ops.dtype(ids) == .uint32) ids else try g.astype(ids, .uint32);
        // The Engram hashes on the host: the slot's ids (read off the device when the engine hands them lazy).
        const host: ?[]const u32 = if (ld.engram != null) try hostIds(&g, f, ids_u, i) else null;
        defer if (host != null and f.ids.ctx != null) gpa.free(host.?);
        // With the drafter served, the forward's last row is the slot's source row for its next round.
        var sel_out: [config.max_dfly_layers]ops.Array = undefined;
        var cap: ?model.SelCap = if (ld.dfly) |d| round_mod.capture(d, &g, rows - 1, &sel_out) else null;
        const h = try round_mod.forwardSlot(ld, &g, cops, cache, ids_u, host, pos, if (cap) |*cp| cp else null);
        if (ld.dfly) |d| try round_mod.keepTail(d, &g, if (f.slots.len > i) f.slots.slice()[i] else @intCast(i), h, &cap.?, pos, rows - 1);
        try hiddens.append(gpa, h);
        // A last-row prompt: the head runs on the chunk's last `head_tail_rows` rows (its linear on the chunk's own
        // path), then keeps the last row (`Caps.prompt_last_row`'s bytes); the hidden stays whole.
        try head_ins.append(gpa, if (f.logits == .last_row) try g.sliceAxis(h, 0, rows - tail, rows) else h);
    }
    const slots = hiddens.items.len;
    const h = if (slots == 1) hiddens.items[0] else try g.concat(hiddens.items, 0);
    if (f.logits != .none) {
        const hin = if (slots == 1) head_ins.items[0] else try g.concat(head_ins.items, 0);
        const all = try model.head(m, &g, hin);
        const logits = if (f.logits == .last_row) blk: {
            if (slots == 1) break :blk try g.contiguous(try g.sliceAxis(all, 0, tail - 1, tail));
            var lasts: std.ArrayList(ops.Array) = .empty;
            defer lasts.deinit(gpa);
            for (0..slots) |i| {
                const end: c_int = @as(c_int, @intCast(i + 1)) * tail;
                try lasts.append(gpa, try g.sliceAxis(all, 0, end - 1, end));
            }
            break :blk try g.concat(lasts.items, 0);
        } else all;
        if (slots == 1) if (dump.dir(f.positions.slice()[0])) |d| try dump.write(d, f.positions.slice()[0], "logits", logits, m.s);
        out.logits = .{ .ctx = g.escape(logits).ctx };
    }
    if (f.want_hidden) out.hidden = .{ .ctx = g.escape(h).ctx };
}

/// Slot `i`'s ids on the host: `f.tokens`' rows, or the device ids evaluated and copied (caller frees then).
fn hostIds(g: *ops.Graph, f: *const abi.Forward, ids: ops.Array, i: usize) ![]const u32 {
    if (f.ids.ctx == null) return f.tokens.slice()[i * f.rows ..][0..f.rows];
    const c = try g.contiguous(ids);
    try ops.eval(c);
    const d = kit.mlx.mlx_array_data_uint32(c) orelse return error.Hy4fIdsUnreadable;
    return gpa.dupe(u32, d[0..f.rows]);
}

/// The conformance suite's pack, complete enough to serve: the proof geometry (`reference.proofConfig`), its seeded
/// f32 weights in the pack's names, the 256 bytes plus four specials, a role-tag chat template.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const fx = kit.sdk.fixture;
    const cfg = reference.proofConfig();
    const w = try reference.randomWeights(a, &cfg, 7);
    const tensors = try reference.packTensors(a, &cfg, &w);
    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 256, .content = "<|end|>" },  .{ .id = 257, .content = "<|system|>" },
        .{ .id = 258, .content = "<|user|>" }, .{ .id = 259, .content = "<|assistant|>" },
    };
    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes = reference.proof_config_json },
        .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
        .{ .name = "tokenizer_config.json", .bytes =
        \\{"eos_token":"<|end|>","chat_template":"{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"}
        },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors) },
    }) };
}

test {
    _ = config;
    _ = reference;
    _ = load_mod;
    _ = @import("src/gpu_tests.zig");
    _ = @import("src/hc.zig");
    _ = @import("src/hc_gpu_test.zig");
    _ = @import("src/idx_cache_test.zig");
    _ = @import("src/idx_sel.zig");
    _ = @import("src/idx_sel_test.zig");
    _ = @import("src/kvb_mix.zig");
    _ = @import("src/kvb_mix_test.zig");
    _ = @import("src/pf_test.zig");
    _ = @import("src/pf_reuse.zig");
    _ = @import("src/router_kit_test.zig");
    _ = @import("src/router_nax.zig");
    _ = @import("src/router_nax_test.zig");
    _ = @import("src/digest_test.zig");
    _ = @import("src/attn_prompt_pass_test.zig");
    _ = @import("src/sk_test.zig");
    _ = @import("src/gate_fused.zig");
    _ = @import("src/gate_fused_test.zig");
    _ = @import("src/swiglu_fused.zig");
    _ = @import("src/swiglu_fused_test.zig");
    _ = @import("src/qb_rope.zig");
    _ = @import("src/qb_rope_test.zig");
    _ = @import("src/norm_fused.zig");
    _ = @import("src/norm_fused_test.zig");
    _ = @import("src/vattn.zig");
    _ = @import("src/vattn_test.zig");
    _ = @import("src/engram/root.zig");
    _ = @import("src/engram/gpu_test.zig");
    _ = @import("src/engram_ahead_test.zig");
    _ = @import("src/dfly_reference.zig");
    _ = @import("src/dfly_gpu_tests.zig");
    _ = @import("src/lossy_dec_test.zig");
    _ = @import("src/dfly_rows_test.zig");
    _ = @import("src/dfly_hy4_test.zig");
    _ = @import("src/sampled_test.zig");
    _ = @import("src/small_gemv_test.zig");
    _ = @import("src/engram_gemv_test.zig");
    _ = @import("src/f32t_test.zig");
    _ = @import("src/ws_attr_test.zig");
}

