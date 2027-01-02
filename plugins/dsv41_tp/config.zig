//! dsv41_tp's claim and parse (MLX-free): a DeepSeek-V4.1 pack carrying the sidecar `mlx-serve-dsv41_tp.json`, served
//! on a two-Mac tensor pair. Every other pack stays with the server's own `deepseek_v41`: this plugin claims by marker
//! only, and a marker outranks a `model_type` match.
//!
//! The shell names the pack `deepseek_v41_tp`, never `deepseek_v41`: the cluster keys its own DeepSeek-V4.1 pair
//! protocol on that type, and a pair this plugin serves takes the generic tensor route on both ranks instead.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const v41 = @import("src/deepseek_v41/config.zig");

/// The sidecar a pair's pack copies carry.
pub const marker = "mlx-serve-dsv41_tp.json";
/// The engine-facing type of a pack this plugin serves.
pub const model_type = "deepseek_v41_tp";
pub const model_types = [_][]const u8{"deepseek_v41"};

pub const Config = v41.Config;
pub const of = v41.of;
pub const freeParsed = v41.freeParsed;

pub fn claims(t: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = config_json;
    if (!std.mem.eql(u8, t.slice(), model_types[0])) return .no;
    return if (dir.has(marker)) .by_marker else .no;
}

/// Whether the host runs a plugin's draft rounds on every rank of a tensor group, which a plugin asks for by this bit of
/// `Caps`. Built against a kit without it the plugin loads no drafter and decodes one token a step: such a host would draft
/// on rank 0 alone. The one switch: every other part of the drafter follows `Parsed.spec.native_stages` (`drafts`).
pub const drafts_bit = "tensor_drafts";
pub const host_drafts = @hasField(abi.Caps, drafts_bit);

/// Whether the host hands a prompt step's picture rows to every rank of a tensor group, which a plugin asks for by this bit
/// of `Caps`. Built against a kit without it the plugin serves text.
pub const images_bit = "tensor_media";
pub const host_images = @hasField(abi.Caps, images_bit);

/// Whether the kit's ABI carries layered ablation tables, every field of them `ablation.zig` reads. Without them the
/// plugin serves no ablation.
pub const host_ablation = @hasField(abi.Ablation, "rows") and @hasField(abi.Ablation, "reads") and @hasField(abi.Ablation, "sites");

/// Whether this load drafts (DSpark, `src/deepseek_v41/dspark.zig`).
pub fn drafts(p: *const abi.Parsed) bool {
    return p.spec.native_stages > 0;
}

/// Whether a model's settings (`--no-mtp` writes them too) leave its drafter on.
pub fn draftsAllowed(settings_json: []const u8) bool {
    const parsed = std.json.parseFromSlice(struct { mtp: ?std.json.Value = null }, std.heap.page_allocator, settings_json, .{ .ignore_unknown_fields = true }) catch return true;
    defer parsed.deinit();
    const v = parsed.value.mtp orelse return true;
    return v != .bool or v.bool;
}

/// The copied V4.1 parse, then what a pair serves: text, and pictures where the pack has the tower and the host takes
/// their rows to both ranks (`host_images`); each request's prompt whole in one forward (the plugin cuts it), the live
/// requests' decode tokens as one step (`tensor_batched`, each with a state of its own), and grouped draft rounds where
/// the host runs them (`host_drafts`). A host that mirrors auxiliary cache calls across ranks can restore an entire
/// prompt boundary. Steering stays disabled.
pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = span;
    const v = v41.parse(dir, config_json, settings_json, stub, out);
    if (!v.isOk()) return v;
    const c: *Config = @constCast(of(out));
    if (c.dsv41_streamed) {
        freeParsed(out);
        return abi.Verdict.refuse(.unsupported, "dsv41_tp: a tensor pair holds half of every expert resident; turn stream_experts off");
    }
    c.dsv41_vision = c.dsv41_vision and host_images;
    c.has_vision = c.dsv41_vision;
    out.shell.model_type = abi.Str.of(model_type);
    out.caps.slot_state = true;
    out.caps.lora = true;
    out.caps.batches_decode = true;
    out.caps.tensor_batched = true;
    out.caps.batch_pads_kv = false; // each request keeps a state of its own, so a step pads none of them
    out.caps.images = c.dsv41_vision;
    if (host_images) @field(out.caps, images_bit) = c.dsv41_vision;
    out.caps.ablation = host_ablation;
    if (@hasField(abi.Caps, "ablation_layers")) out.caps.ablation_layers = host_ablation;
    out.caps.whole_prompt_prefill = true;
    out.placeholder_ids.image = if (c.dsv41_vision) c.image_token_id else 0;
    const on = host_drafts and draftsAllowed(settings_json.slice());
    if (!on) out.spec.native_stages = 0;
    if (host_drafts) @field(out.caps, drafts_bit) = drafts(out);
    // The host counts the committed token in a block; the pack's block is its drafts.
    out.spec.native_block = c.dsv4_dspark_block_size + 1;
    return .ok;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("src/deepseek_v4/fixture.zig");

test {
    _ = @import("src/deepseek_v41/decode/qmv_twin.zig");
    _ = @import("src/deepseek_v41/decode/wo_a.zig");
    _ = @import("src/deepseek_v41/round.zig");
}

test "dsv41_tp: claims a V4.1 pack by its marker only" {
    const cfg = fixture.v41_config;
    const marked: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = cfg }, .{ .name = marker, .bytes = "{}" } } };
    const plain: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg }} };
    try testing.expectEqual(abi.Claim.by_marker, claims(.of("deepseek_v41"), .of(cfg), &marked.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("deepseek_v41"), .of(cfg), &plain.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("deepseek_v4"), .of(cfg), &marked.packDir()));
}

test "dsv41_tp: the shell names deepseek_v41_tp and the prompt comes whole" {
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    var p: abi.Parsed = .{};
    try testing.expect(parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqualStrings(model_type, p.shell.model_type.slice());
    try testing.expect(p.caps.whole_prompt_prefill and !p.caps.cluster_plan);
    try testing.expectEqualStrings("deepseek_v41", p.chat.template_family.slice());
}

test "dsv41_tp: the caps ask the host for batched text decode and for nothing a tensor worker does not mirror" {
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    var p: abi.Parsed = .{};
    try testing.expect(parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    const c = p.caps;
    // What the host reads of a tensor pair: without any one of these it serves one request at a time.
    try testing.expect(c.tensor_batched and c.batches_decode and c.owns_decode_state and c.slot_state and !c.streamed_weights);
    // The host decodes the longer requests one by one where a batch would pad them.
    try testing.expect(!c.batch_pads_kv);
    // The engine's drafters and grouped prompts are refused or skipped by the host where these are off.
    try testing.expect(!c.verify_truncates and !c.spec_rollback and !c.spec_tree and !c.drafter and !c.dflash_capture);
    try testing.expect(!drafts(&p));
    try testing.expect(c.prefix_cache and !c.glp and c.lora and !c.images and !c.batches_prefill);
    // The host refuses a layered profile from a plugin that does not say it reads one.
    try testing.expectEqual(host_ablation, c.ablation);
    if (@hasField(abi.Caps, "ablation_layers")) try testing.expectEqual(host_ablation, c.ablation_layers);
}

test "dsv41_tp images: a pack with a tower takes pictures where the host hands their rows to both ranks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41ImageFiles(arena.allocator(), 7);
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    var p: abi.Parsed = .{};
    try testing.expect(parse(&mem.packDir(), .of(files[0].bytes), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(host_images, p.caps.images);
    if (host_images) try testing.expect(@field(p.caps, images_bit));
    try testing.expectEqual(if (host_images) fixture.v41_image_token else 0, p.placeholder_ids.image);
    try testing.expectEqual(host_images, of(&p).dsv41_vision);
}

test "dsv41_tp: a pack with DSpark stages drafts where the host runs both ranks' rounds and its settings leave it on" {
    const cfg = fixture.v41_dspark_config;
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = cfg }, .{ .name = marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    for ([_][]const u8{ "", "{\"mtp\":true}", "{\"ctx_size\":4096}", "{\"mtp\":false,\"ctx_size\":4096}" }, [_]bool{ true, true, true, false }) |settings, on| {
        try testing.expectEqual(on, draftsAllowed(settings));
        var p: abi.Parsed = .{};
        try testing.expect(parse(&mem.packDir(), .of(cfg), .of(settings), null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expectEqual(on and host_drafts, drafts(&p));
        if (host_drafts) try testing.expectEqual(on, @field(p.caps, drafts_bit));
        // Three drafts and the committed token.
        try testing.expectEqual(4, p.spec.native_block);
    }
}
