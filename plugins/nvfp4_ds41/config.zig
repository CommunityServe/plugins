//! nvfp4_ds41's claim and parse, MLX-free. It claims a DeepSeek-V4.1 pack converted from NVIDIA's
//! DeepSeek-V4.1-Flash-1017-NVFP4 by scripts/dsv41_nvfp4_pack.py: `model_type` deepseek_v41, ModelOpt's
//! `quantization_config` (NVIDIA's config.json, linked: `producer.name` modelopt beside `quant_method` fp8; or
//! `quant_method` modelopt), or DeepSeek's own (deepseek-ai/DeepSeek-V4.1-Flash-1214; -1017 untested: `quant_method` fp8,
//! `scale_fmt` ue8m0, `expert_dtype` fp4, no `producer`), and the converter's side shard of row scales,
//! `model-mxfp8-scales.safetensors`. A marker claim outranks mlx-serve's in-tree deepseek_v41 (it claims by
//! `model_type`), and the in-tree plugin keeps every other V4.1 pack: NVIDIA's checkpoint as published, mlx-community's
//! packs, sushi's STQ packs (sushi_ds41) and the EXL3 repacks (turboexl3_ds41). The parse is the copied runner's
//! (`src/ds41/config.zig`); the served drafter's block holds the stages' drafts and `t1` (`native_block`).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const ds41 = @import("src/ds41/config.zig");
const lev = @import("src/ds41/levers.zig");
const hint8_marker = @import("src/hint8_marker.zig");
const log = kit.log;

pub const model_types = [_][]const u8{"deepseek_v41"};

/// The converter's side shard (scripts/dsv41_nvfp4_pack.py `SIDE`): the fp8 linears' row scales.
pub const marker_file = "model-mxfp8-scales.safetensors";

pub const Config = ds41.Config;
pub const of = ds41.of;
pub const freeParsed = ds41.freeParsed;

/// Whether `config_json` names a deepseek_v41 pack quantized by ModelOpt (the checkpoint's own config.json): its
/// `quantization_config` says `quant_method` modelopt, or (NVIDIA's DeepSeek-V4.1-Flash-1017-NVFP4) `quant_method` fp8
/// with `producer.name` modelopt.
pub fn isModelOpt(model_type: []const u8, config_json: []const u8) bool {
    if (!std.mem.eql(u8, model_type, model_types[0])) return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return false;
    if (doc != .object) return false;
    const qc = doc.object.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    if (qc.object.get("quant_method")) |m| if (m == .string and std.mem.eql(u8, m.string, "modelopt")) return true;
    const pr = qc.object.get("producer") orelse return false;
    if (pr != .object) return false;
    const n = pr.object.get("name") orelse return false;
    return n == .string and std.mem.eql(u8, n.string, "modelopt");
}

/// Whether `config_json` names a deepseek_v41 pack in DeepSeek's own format (deepseek-ai/DeepSeek-V4.1-Flash-1214;
/// -1017, the same format, untested: an fp8 trunk with MXFP4 routed experts): `quantization_config` with `quant_method` fp8, `scale_fmt` ue8m0,
/// `expert_dtype` fp4 and no ModelOpt `producer`.
pub fn isDeepSeekOwn(model_type: []const u8, config_json: []const u8) bool {
    if (!std.mem.eql(u8, model_type, model_types[0])) return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return false;
    if (doc != .object) return false;
    const qc = doc.object.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    return strIs(qc.object.get("quant_method"), "fp8") and strIs(qc.object.get("scale_fmt"), "ue8m0") and
        strIs(qc.object.get("expert_dtype"), "fp4") and qc.object.get("producer") == null;
}

fn strIs(v: ?std.json.Value, want: []const u8) bool {
    const s = v orelse return false;
    return s == .string and std.mem.eql(u8, s.string, want);
}

/// Whether DeepSeek's own config names its fp8 Engram tables (`omlx_deepseek_v41.engram_tables`, a non-empty object):
/// what the converter writes into config.json from 0.2.0 on, so the runner reads the tables in place. A pack converted
/// before (0.1.0: the tables relabelled U8, config.json linked to DeepSeek's) lacks it, and the runner cannot read
/// those tables.
pub fn namesEngramTables(config_json: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return false;
    if (doc != .object) return false;
    const o = doc.object.get("omlx_deepseek_v41") orelse return false;
    if (o != .object) return false;
    const t = o.object.get("engram_tables") orelse return false;
    return t == .object and t.object.count() > 0;
}

/// A pack the converter wrote: NVIDIA's ModelOpt checkpoint or DeepSeek's own, beside the converter's side shard.
/// DeepSeek's own also needs its Engram tables' entry (`namesEngramTables`): an older conversion is refused by name.
pub fn claims(model_type: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    const cj = config_json.slice();
    const own = isDeepSeekOwn(mt, cj);
    if (!isModelOpt(mt, cj) and !own) return .no;
    if (!dir.has(marker_file)) return .no;
    if (own and !namesEngramTables(cj)) {
        kit.log.err("nvfp4_ds41: a DeepSeek-V4.1 pack in DeepSeek's own format whose config.json does not name its fp8 Engram tables (omlx_deepseek_v41.engram_tables): converted before nvfp4_ds41 0.2.0; convert the checkpoint again with scripts/dsv41_nvfp4_pack.py. Not claimed\n", .{});
        return .no;
    }
    return .by_marker;
}

/// The copied runner's parse; a load with DSpark stages drafts their whole block in a served round. Under
/// `exactSolo` the pack declares no batched decode.
pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    const v = ds41.parse(dir, config_json, settings_json, span, stub, out);
    if (v.isOk() and out.spec.native_stages > 0) out.spec.native_block = @intCast(of(out).dsv4_dspark_block_size + 1);
    if (v.isOk() and exactSolo()) out.caps.batches_decode = false;
    if (v.isOk()) {
        // A pack that stores level 5's HINT8-RF trunk (src/hint8_marker.zig): level 5 by default, read from the pack.
        const c: *Config = @ptrCast(@alignCast(out.private.?));
        const k = hint8_marker.read(config_json.slice(), dir) catch |e| {
            freeParsed(out);
            log.err("{s}\n", .{hint8_marker.why(e)});
            return switch (e) {
                inline else => |x| abi.Verdict.refuse(.failed, comptime hint8_marker.why(x)),
            };
        };
        hint8_marker.applyTo(c, k);
    }
    return v;
}

/// `NVFP4_DS41_EXACT=solo`: every request decodes alone, on any GPU. The pack declares no batched decode (the
/// scheduler ticks each slot on its own) and the drafter no group rounds (src/drafter.zig `groupWidth`), so no
/// request's rows share a forward with another's.
pub fn exactSolo() bool {
    return isSolo(lev.get(.EXACT));
}

fn isSolo(v: ?[*:0]const u8) bool {
    return std.mem.eql(u8, std.mem.trim(u8, std.mem.span(v orelse return false), " "), "solo");
}

test "nvfp4_ds41 claim: a ModelOpt deepseek_v41 config, and nothing else" {
    const t = std.testing;
    try t.expect(isModelOpt("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"modelopt\"}}"));
    try t.expect(!isModelOpt("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"exl3\"}}"));
    try t.expect(!isModelOpt("deepseek_v41", "{\"expert_quant\":{\"format\":\"stq\"}}"));
    try t.expect(!isModelOpt("deepseek_v4", "{\"quantization_config\":{\"quant_method\":\"modelopt\"}}"));
    try t.expect(!isModelOpt("deepseek_v41", "not json"));
    try t.expect(!isModelOpt("deepseek_v41", "{\"quantization_config\":\"modelopt\"}"));
    try t.expect(isModelOpt("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"fp8\",\"producer\":{\"name\":\"modelopt\"}}}"));
    try t.expect(!isModelOpt("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"fp8\"}}"));
    try t.expect(!isModelOpt("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"fp8\",\"producer\":\"modelopt\"}}"));
}

test "nvfp4_ds41 exact solo: only NVFP4_DS41_EXACT=solo keeps every request alone" {
    const t = std.testing;
    try t.expect(isSolo("solo") and isSolo(" solo "));
    for ([_]?[*:0]const u8{ null, "", "0", "1", "on", "solo2" }) |v| try t.expect(!isSolo(v));
}

test "nvfp4_ds41 claim: every pack the converter writes outranks mlx-serve's in-tree deepseek_v41; other V4.1 packs stay with it" {
    const t = std.testing;
    const MemDir = kit.sdk.fixture.MemDir;
    // NVIDIA's config.json as the converter links it (both expert views: NVFP4, and MXFP4 with --experts-mxfp4).
    const nv = "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"quant_method\":\"fp8\",\"producer\":{\"name\":\"modelopt\",\"version\":\"dsv4-nvfp4-experts\"}}}";
    const converted: MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = nv }, .{ .name = marker_file, .bytes = "" } } };
    const raw: MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = nv }} };
    const exl3 = "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":2.81}}";
    const stq = "{\"model_type\":\"deepseek_v41\",\"expert_quant\":{\"format\":\"stq\"}}";
    const mt: abi.Str = .of("deepseek_v41");
    const cd = converted.packDir();
    const rd = raw.packDir();
    // DeepSeek's own config (deepseek-ai/DeepSeek-V4.1-Flash-1214's, written into the pack by the converter), converted
    // and as published.
    const own_qc = "\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"quant_method\":\"fp8\",\"activation_scheme\":\"dynamic\",\"weight_block_size\":[32,32],\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"}";
    const own = "{" ++ own_qc ++ ",\"omlx_deepseek_v41\":{\"version\":1,\"engram_tables\":{\"language_model.layers.1.engram.embed\":" ++
        "{\"weight_file\":\"model-00047-of-00048.safetensors\",\"weight_key\":\"layers.1.engram.embed.weight\",\"scale_file\":\"model-00047-of-00048.safetensors\"," ++
        "\"scale_key\":\"layers.1.engram.embed.scale\",\"bias_key\":null,\"bits\":null,\"group_size\":null}}}}";
    const own_converted: MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = own }, .{ .name = marker_file, .bytes = "" } } };
    const own_raw: MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = own }} };
    const ocd = own_converted.packDir();
    const ord = own_raw.packDir();
    try t.expectEqual(abi.Claim.by_marker, claims(mt, .of(own), &ocd));
    try t.expectEqual(abi.Claim.no, claims(mt, .of(own), &ord));
    // A 0.1.0 conversion of DeepSeek's own checkpoint: the marker beside DeepSeek's config as published (linked, no
    // Engram tables' entry; the tables relabelled U8, which the runner cannot read). Refused at the claim, by name.
    const own_old = "{" ++ own_qc ++ "}";
    const own_empty = "{" ++ own_qc ++ ",\"omlx_deepseek_v41\":{\"version\":1,\"engram_tables\":{}}}";
    try t.expect(!namesEngramTables(own_old) and !namesEngramTables(own_empty) and namesEngramTables(own));
    const old_converted: MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = own_old }, .{ .name = marker_file, .bytes = "" } } };
    const oold = old_converted.packDir();
    try t.expectEqual(abi.Claim.no, claims(mt, .of(own_old), &oold));
    try t.expectEqual(abi.Claim.no, claims(mt, .of(own_empty), &oold));
    // The in-tree runner claims by type; a marker claim outranks it, so an installed plugin serves the converted pack.
    try t.expectEqual(abi.Claim.by_marker, claims(mt, .of(nv), &cd));
    try t.expect(@intFromEnum(claims(mt, .of(nv), &cd)) > @intFromEnum(abi.Claim.by_type));
    // NVIDIA's checkpoint as published (no side shard: the runner reads the converted layout), the EXL3 repacks
    // (turboexl3_ds41) and sushi's STQ packs (sushi_ds41): not claimed.
    try t.expectEqual(abi.Claim.no, claims(mt, .of(nv), &rd));
    try t.expectEqual(abi.Claim.no, claims(mt, .of(exl3), &cd));
    try t.expectEqual(abi.Claim.no, claims(mt, .of(stq), &cd));
}

test "nvfp4_ds41 claim: DeepSeek's own format needs fp8, ue8m0, fp4 experts and no ModelOpt producer" {
    const t = std.testing;
    const q = "{\"quantization_config\":{\"quant_method\":\"fp8\",\"activation_scheme\":\"dynamic\",\"weight_block_size\":[32,32],\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"}}";
    try t.expect(isDeepSeekOwn("deepseek_v41", q));
    try t.expect(!isDeepSeekOwn("deepseek_v4", q));
    // NVIDIA's ModelOpt export carries the same three fields beside its producer: that pack is isModelOpt's.
    try t.expect(!isDeepSeekOwn("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"fp8\",\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\",\"producer\":{\"name\":\"modelopt\"}}}"));
    try t.expect(!isDeepSeekOwn("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"fp8\",\"scale_fmt\":\"e8m0\",\"expert_dtype\":\"fp4\"}}"));
    try t.expect(!isDeepSeekOwn("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"fp8\",\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp8\"}}"));
    try t.expect(!isDeepSeekOwn("deepseek_v41", "{\"quantization_config\":{\"quant_method\":\"exl3\",\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"}}"));
    try t.expect(!isDeepSeekOwn("deepseek_v41", "{\"quantization_config\":{\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"}}"));
    try t.expect(!isDeepSeekOwn("deepseek_v41", "{\"quantization_config\":\"fp8\"}"));
    try t.expect(!isDeepSeekOwn("deepseek_v41", "not json"));
}

test "nvfp4_ds41 claim: parse reads config.json's hint8_trunk marker and its shard into the config; a marker this build does not read, or a marker without its shard, refuses the parse by name" {
    const t = std.testing;
    const MemDir = kit.sdk.fixture.MemDir;
    const iq3 = @embedFile("fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json");
    const gpa = t.allocator;
    const marked = try hint8_marker.withMarker(gpa, iq3, 20);
    defer gpa.free(marked);
    const old = "hint8-rf-retrofit/1";
    const i = std.mem.indexOf(u8, marked, old).?;
    const other = try std.mem.concat(gpa, u8, &.{ marked[0..i], "hint8-rf-retrofit/0", marked[i + old.len ..] });
    defer gpa.free(other);
    var hb: [2048]u8 = undefined;
    var sb: [4096]u8 = undefined;
    const shard = hint8_marker.shardBytes(&sb, try hint8_marker.headerJson(&hb, hint8_marker.format, hint8_marker.sites_joined, "20", hint8_marker.convert));
    const Case = struct { json: []const u8, shard: bool, ok: bool, stored: bool };
    for ([_]Case{
        .{ .json = iq3, .shard = false, .ok = true, .stored = false },
        .{ .json = marked, .shard = true, .ok = true, .stored = true },
        .{ .json = marked, .shard = false, .ok = false, .stored = false },
        .{ .json = other, .shard = true, .ok = false, .stored = false },
    }) |c| {
        const with: MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = c.json }, .{ .name = marker_file, .bytes = "" }, .{ .name = hint8_marker.file, .bytes = shard } } };
        const without: MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = c.json }, .{ .name = marker_file, .bytes = "" } } };
        const dir = if (c.shard) with.packDir() else without.packDir();
        var p: abi.Parsed = .{};
        const v = parse(&dir, .of(c.json), .of(""), null, true, &p);
        try t.expectEqual(c.ok, v.isOk());
        if (!c.ok) {
            try t.expect(p.private == null);
            continue;
        }
        defer freeParsed(&p);
        try t.expectEqual(c.stored, of(&p).dsv41_hint8_trunk);
        try t.expectEqual(@as(u32, if (c.stored) 20 else 0), of(&p).dsv41_hint8_layers);
    }
}

test {
    _ = hint8_marker;
}
