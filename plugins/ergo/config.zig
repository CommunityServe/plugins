//! Amazon Ergo (`ergo`, ErgoForCausalLM): claim, MLX-free config parse into `Parsed` plus Ergo's own fields (3:1
//! sliding/global NoPE layout, dense prefix + MoE ReLU^2, per-expert output RMSNorm, foreign `mxfp4` quant config),
//! and `CacheHooks.layout`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const generation = kit.generation;
const untrusted = @import("untrusted.zig");

pub const plugin = kit.sdk.Plugin{
    .name = "ergo",
    .kind = .model,
    .claims = &model_types,
    .gate_models = &.{"Amazon-FMR/Ergo"},
};

pub const model_types = [_][]const u8{"ergo"};
pub const claims = kit.sdk.claimsByType(&model_types);

/// Serial decode only.
pub const batches_decode = false;
pub const max_layers = 256;

/// Rows a sliding layer's ring cache keeps (`window + 2048`; `parse` bounds the window, the sum saturates anyway).
pub fn slidingRingRows(window: u32) u32 {
    return if (window > 0) window +| 2048 else 0;
}

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    /// Local layer count served by this parse (`span_end - span_start`); equals `total_layers` when unspanned.
    num_hidden_layers: u32,
    total_layers: u32 = 0,
    span_start: u32 = 0,
    span_end: u32 = 0,
    has_span: bool = false,
    num_dense_blocks: u32 = 1,
    first_dense_intermediate_size: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_intermediate_size: u32 = 0,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    local_attention_window: u32 = 512,
    global_attention_every_n_layers: u32 = 4,
    global_attention_scale: ?f32 = null,
    rope_theta: f64 = 1_000_000.0,
    rms_norm_eps: f32 = 1e-12,
    max_position_embeddings: u32 = 524_288,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_routed_scaling_factor: f32 = 1.0,
    is_exl3: bool = false,

    pub fn localLayers(c: *const Config) u32 {
        return c.span_end - c.span_start;
    }

    pub fn isFirstRank(c: *const Config) bool {
        return c.span_start == 0;
    }

    /// 1-indexed global attention schedule: layers 3, 7, ..., 63 are global NoPE when `global_attention_every_n_layers == 4`.
    pub fn isGlobalLayer(c: *const Config, global_layer_idx: usize) bool {
        return c.global_attention_every_n_layers > 0 and ((global_layer_idx + 1) % c.global_attention_every_n_layers) == 0;
    }

    pub fn isDenseLayer(c: *const Config, global_layer_idx: usize) bool {
        return global_layer_idx < c.num_dense_blocks;
    }
};

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "ergo: " ++ why);
}

fn invalid(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.failed, "ergo: " ++ why);
}

const Object = std.json.ObjectMap;

fn asString(val: ?std.json.Value) ?[]const u8 {
    const v = val orelse return null;
    return if (v == .string) v.string else null;
}

fn asU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn intField(obj: Object, name: []const u8) !?u32 {
    const v = obj.get(name) orelse return null;
    if (v == .null) return null;
    return asU32(v) orelse error.InvalidInt;
}

fn floatField(obj: Object, name: []const u8) !?f64 {
    const v = obj.get(name) orelse return null;
    if (v == .null) return null;
    return switch (v) {
        .float => |f| if (std.math.isFinite(f)) f else error.InvalidFloat,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidFloat,
    };
}

fn parseEos(root: Object, s: *abi.Shell) !void {
    const v = root.get("eos_token_id") orelse return;
    switch (v) {
        .null => {},
        .integer => |i| {
            if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidEos;
            s.eos[0] = @intCast(i);
            s.eos_count = 1;
        },
        .array => |arr| {
            var count: u32 = 0;
            for (arr.items) |item| {
                const tok = asU32(item) orelse return error.InvalidEos;
                if (count < s.eos.len) {
                    s.eos[count] = tok;
                    count += 1;
                }
            }
            s.eos_count = count;
        },
        else => return error.InvalidEos,
    }
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed_json = std.json.parseFromSlice(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return invalid("config.json is not valid JSON");
    if (parsed_json.value != .object) return invalid("config.json is not a JSON object");
    const root = parsed_json.value.object;

    const mt = asString(root.get("model_type")) orelse return unsupported("no model_type");
    if (!std.mem.eql(u8, mt, "ergo")) return unsupported("another model_type");
    const quant_kind = untrusted.quantKind(root) catch |e| return switch (e) {
        error.MalformedQuantConfig => invalid("quantization_config is not an object with a string quant_method"),
        error.OtherQuantMethod => unsupported("a quantization_config naming another quant_method"),
        error.ExlMissingCodebook => unsupported("exl3 missing codebook"),
        error.ExlOtherCodebook => unsupported("exl3 codebook other than mul1"),
        error.ExlMissingLayout => unsupported("exl3 missing layout"),
        error.ExlOtherLayout => unsupported("exl3 layout other than ergoq-1"),
    };
    // Amazon-FMR/Ergo raw OCP MXFP4 expert banks, or HawkBearPig's ergoq-1 EXL3 packs.
    const is_exl3 = quant_kind == .exl3;

    if ((intField(root, "moe_latent_size") catch return invalid("moe_latent_size")) orelse 0 != 0)
        return unsupported("moe_latent_size != 0");
    if (root.get("moe_routing_method")) |rm| {
        const s = asString(rm) orelse return invalid("moe_routing_method");
        if (!std.mem.eql(u8, s, "sigmoid_topk")) return unsupported("moe_routing_method other than sigmoid_topk");
    }
    if (untrusted.boolField(root, "tie_word_embeddings", false) catch return invalid("tie_word_embeddings is not a boolean"))
        return unsupported("tie_word_embeddings");
    if (!(untrusted.boolField(root, "moe_expert_output_rms_norm", true) catch return invalid("moe_expert_output_rms_norm is not a boolean")))
        return unsupported("moe_expert_output_rms_norm == false");

    var c: Config = .{
        .vocab_size = (intField(root, "vocab_size") catch return invalid("vocab_size")) orelse return invalid("vocab_size"),
        .hidden_size = (intField(root, "hidden_size") catch return invalid("hidden_size")) orelse return invalid("hidden_size"),
        .num_hidden_layers = (intField(root, "num_hidden_layers") catch return invalid("num_hidden_layers")) orelse return invalid("num_hidden_layers"),
        .num_dense_blocks = (intField(root, "num_dense_blocks") catch return invalid("num_dense_blocks")) orelse 1,
        .first_dense_intermediate_size = (intField(root, "first_dense_intermediate_size") catch return invalid("first_dense_intermediate_size")) orelse 0,
        .moe_intermediate_size = (intField(root, "moe_intermediate_size") catch return invalid("moe_intermediate_size")) orelse 0,
        .shared_intermediate_size = (intField(root, "shared_intermediate_size") catch return invalid("shared_intermediate_size")) orelse 0,
        .num_attention_heads = (intField(root, "num_attention_heads") catch return invalid("num_attention_heads")) orelse return invalid("num_attention_heads"),
        .num_key_value_heads = (intField(root, "num_key_value_heads") catch return invalid("num_key_value_heads")) orelse return invalid("num_key_value_heads"),
        .head_dim = 0,
        .local_attention_window = (intField(root, "local_attention_window") catch return invalid("local_attention_window")) orelse 512,
        .global_attention_every_n_layers = (intField(root, "global_attention_every_n_layers") catch return invalid("global_attention_every_n_layers")) orelse 4,
        .max_position_embeddings = (intField(root, "max_position_embeddings") catch return invalid("max_position_embeddings")) orelse 524_288,
        .num_experts = (intField(root, "num_experts") catch return invalid("num_experts")) orelse 0,
        .num_experts_per_tok = (intField(root, "num_experts_per_tok") catch return invalid("num_experts_per_tok")) orelse 0,
        .is_exl3 = is_exl3,
    };
    if (c.max_position_embeddings == 0) c.max_position_embeddings = 524_288;

    if (c.num_attention_heads == 0 or c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers)
        return unsupported("dimensions out of range");
    c.head_dim = (intField(root, "head_dim") catch return invalid("head_dim")) orelse c.hidden_size / c.num_attention_heads;

    if (floatField(root, "rms_norm_eps") catch return invalid("rms_norm_eps")) |v|
        c.rms_norm_eps = untrusted.finiteF32(v) orelse return invalid("rms_norm_eps");
    if (floatField(root, "rope_theta") catch return invalid("rope_theta")) |v| c.rope_theta = v;
    if (floatField(root, "moe_routed_scaling_factor") catch return invalid("moe_routed_scaling_factor")) |v|
        c.moe_routed_scaling_factor = untrusted.finiteF32(v) orelse return invalid("moe_routed_scaling_factor");
    if (floatField(root, "global_attention_scale") catch return invalid("global_attention_scale")) |v| {
        if (!(v > 0)) return invalid("global_attention_scale");
        c.global_attention_scale = untrusted.finiteF32(v) orelse return invalid("global_attention_scale");
    }

    const total_layers = c.num_hidden_layers;
    var span_start: u32 = 0;
    var span_end: u32 = total_layers;
    if (span) |sp| {
        if (sp.count == 0 or sp.first >= total_layers or sp.count > total_layers - sp.first)
            return invalid("layer span out of range");
        span_start = sp.first;
        span_end = sp.first + sp.count;
    }
    c.total_layers = total_layers;
    c.span_start = span_start;
    c.span_end = span_end;
    c.has_span = span != null;
    c.num_hidden_layers = span_end - span_start;

    const has_moe = c.num_dense_blocks < total_layers;
    if (c.vocab_size == 0 or c.vocab_size > untrusted.max_vocab or
        c.hidden_size == 0 or c.hidden_size > untrusted.max_hidden or
        c.num_dense_blocks > total_layers or
        c.first_dense_intermediate_size > untrusted.max_intermediate or
        c.moe_intermediate_size > untrusted.max_intermediate or
        c.shared_intermediate_size > untrusted.max_intermediate or
        c.local_attention_window > untrusted.max_window or
        c.max_position_embeddings > untrusted.max_positions or
        !untrusted.attentionDimsFit(c.num_attention_heads, c.num_key_value_heads, c.head_dim) or
        c.num_attention_heads % c.num_key_value_heads != 0 or c.head_dim % 2 != 0 or
        !(c.rms_norm_eps > 0) or !(c.rope_theta > 0) or
        (c.num_dense_blocks > 0 and c.first_dense_intermediate_size == 0))
        return unsupported("dimensions out of range");
    if (has_moe and (c.num_experts > untrusted.max_experts or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_experts or c.moe_intermediate_size == 0 or c.shared_intermediate_size == 0))
        return unsupported("MoE dimensions out of range");
    if (c.is_exl3) {
        if (c.hidden_size % 128 != 0 or c.vocab_size % 128 != 0 or
            (c.num_key_value_heads * c.head_dim) % 128 != 0 or
            (c.num_dense_blocks > 0 and c.first_dense_intermediate_size % 128 != 0) or
            (has_moe and (c.moe_intermediate_size % 128 != 0 or c.shared_intermediate_size % 128 != 0)))
            return unsupported("exl3 dimensions must be multiples of 128");
    }

    if (c.global_attention_every_n_layers != 1 and c.local_attention_window == 0) return unsupported("local_attention_window");
    var has_local_sliding = false;
    for (span_start..span_end) |i| {
        if (!c.isGlobalLayer(i)) {
            has_local_sliding = true;
            break;
        }
    }

    if (has_local_sliding and !untrusted.invFreqsUsable(c.head_dim, c.rope_theta)) return unsupported("rope_theta");

    var p: abi.Parsed = .{
        .caps = .{
            .batches_decode = batches_decode,
            .moe = has_moe,
            .dflash_capture = true,
            .dflash_policy = has_moe,
            .verify_truncates = true,
            .prompt_last_row = true,
        },
        .chat = .{
            .thinking_default = .on,
            .reasoning_dialect = .ctrl_tags,
            .tool_dialect = .ctrl_json,
        },
    };
    if (c.vocab_size > 248) {
        p.tokenizer.extra_eos[0] = 248; // <ctrl100> turn terminator
        p.tokenizer.extra_eos_count = 1;
    }
    p.cache.sliding_ring = if (has_local_sliding) slidingRingRows(c.local_attention_window) else 0;
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = if (c.num_dense_blocks > 0) c.first_dense_intermediate_size else c.moe_intermediate_size,
        .num_hidden_layers = c.localLayers(),
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .act_dtype = .bf16,
        .model_type = abi.Str.of("ergo"),
    };
    if (root.get("bos_token_id")) |v| switch (v) {
        .null => {},
        else => s.bos = asU32(v) orelse return invalid("bos_token_id"),
    };
    parseEos(root, s) catch return invalid("eos_token_id");
    if (!stub) generation.apply(dir, s);

    const cfg_out = gpa.create(Config) catch return invalid("out of memory");
    cfg_out.* = c;
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        gpa.destroy(c);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

/// Whether every sharded dimension (Q/KV heads, dense/MoE/shared FFN intermediates, MXFP4 32-weight groups or EXL3
/// 128-weight Hadamard blocks, and vocabulary rows) divides evenly across `hosts` tensor-parallel ranks.
pub fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    if (hosts < 2) return false;
    const c = of(p);
    if (c.num_attention_heads % hosts != 0) return false;
    if (c.num_key_value_heads % hosts != 0) return false;
    if (c.vocab_size % hosts != 0) return false;
    if (c.num_dense_blocks > 0 and c.first_dense_intermediate_size % hosts != 0) return false;
    if (c.num_dense_blocks < c.total_layers) {
        if (c.moe_intermediate_size % hosts != 0) return false;
        if ((c.moe_intermediate_size / hosts) % 32 != 0) return false;
        if (c.shared_intermediate_size % hosts != 0) return false;
    }
    if (c.is_exl3) {
        if (((c.num_attention_heads / hosts) * c.head_dim) % 128 != 0) return false;
        if (((c.num_key_value_heads / hosts) * c.head_dim) % 128 != 0) return false;
        if ((c.vocab_size / hosts) % 128 != 0) return false;
        if (c.num_dense_blocks > 0 and (c.first_dense_intermediate_size / hosts) % 128 != 0) return false;
        if (c.num_dense_blocks < c.total_layers) {
            if ((c.moe_intermediate_size / hosts) % 128 != 0) return false;
            if ((c.shared_intermediate_size / hosts) % 128 != 0) return false;
        }
    }
    return true;
}

/// 3:1 sliding (`local_attention_window`) / global NoPE cache layout, pinned to global layer indices.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = of(p);
    const first: u32 = if (span) |sp| sp.first else c.span_start;
    const count: u32 = if (span) |sp| sp.count else c.localLayers();
    if (first >= c.total_layers or count > c.total_layers - first) return 0;
    const n = @min(count, cap);
    for (out[0..n], 0..) |*o, local_i| {
        const global_i = @as(usize, first) + local_i;
        o.* = if (c.isGlobalLayer(global_i))
            .{ .kind = .full, .nope = true, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim }
        else
            .{ .kind = .sliding, .window = c.local_attention_window, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim };
    }
    return n;
}

// ── MLX-free unit tests ──

const testing = std.testing;
const fixture = kit.sdk.fixture;

// The kit's `test` step roots config.zig: the distribution hooks' tests (dist.zig) ride along.
test {
    _ = @import("dist.zig");
}

fn parseJson(js: []const u8, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = js }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(js), .{}, null, true, out);
}

pub const ergo_55b =
    \\{"architectures":["ErgoForCausalLM"],"model_type":"ergo","model_flavor":"55b","torch_dtype":"bfloat16",
    \\ "bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"tie_word_embeddings":false,"vocab_size":262144,
    \\ "max_position_embeddings":1048576,"num_hidden_layers":64,"num_dense_blocks":1,"hidden_size":8192,
    \\ "first_dense_intermediate_size":32768,"intermediate_size":4096,"moe_intermediate_size":4096,
    \\ "shared_intermediate_size":8192,"moe_latent_size":0,"num_attention_heads":64,"num_key_value_heads":8,
    \\ "head_dim":128,"local_attention_window":512,"global_attention_every_n_layers":4,"global_attention_scale":null,
    \\ "rope_theta":1000000.0,"rms_norm_eps":1e-12,"num_experts":256,"num_experts_per_tok":8,
    \\ "moe_expert_output_rms_norm":true,"moe_routed_scaling_factor":2.8284271247461903,
    \\ "moe_routing_method":"sigmoid_topk","moe_load_balance_strategy":"deepseek",
    \\ "quantization_config":{"quant_method":"mxfp4"},"source_tp_size":1}
;

test "ergo config: Amazon-FMR/Ergo 55B parses with foreign mxfp4 quant_method and 3:1 sliding/global layout" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(ergo_55b, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 262144), p.shell.vocab_size);
    try testing.expectEqual(@as(u32, 8192), p.shell.hidden_size);
    try testing.expectEqual(@as(u32, 64), p.shell.num_hidden_layers);
    try testing.expectEqual(@as(u32, 128), p.shell.head_dim);
    try testing.expectEqual(@as(u64, 1_048_576), p.shell.context_cap);
    try testing.expectEqual(slidingRingRows(512), p.cache.sliding_ring);
    try testing.expectEqual(@as(u32, 256), c.num_experts);

    var lc: [64]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 64), layout(&p, null, &lc, lc.len));
    for (lc, 0..) |l, i| {
        if ((i + 1) % 4 == 0) {
            try testing.expect(l.kind == .full and l.nope and l.window == 0);
        } else {
            try testing.expect(l.kind == .sliding and !l.nope and l.window == 512);
        }
    }
}

test "ergo config: spanned parse pins layout to global layer indices and refuses invalid spans" {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = ergo_55b }} };
    const dir = mem.packDir();
    const sp: abi.LayerSpan = .{ .first = 20, .count = 22 };
    var p: abi.Parsed = .{};
    try testing.expect(parse(&dir, abi.Str.of(ergo_55b), .{}, &sp, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(@as(u32, 22), p.shell.num_hidden_layers);
    var lc: [22]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 22), layout(&p, null, &lc, lc.len));
    try testing.expect(lc[0].kind == .sliding); // global 20
    try testing.expect(lc[3].kind == .full and lc[3].nope); // global 23

    const bad: abi.LayerSpan = .{ .first = 60, .count = 10 };
    var p2: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.failed, parse(&dir, abi.Str.of(ergo_55b), .{}, &bad, true, &p2).code);
}

test "ergo config: refuses unsupported variants by name" {
    const base =
        \\{"model_type":"ergo","vocab_size":64,"hidden_size":64,"num_hidden_layers":4,"num_dense_blocks":1,
        \\ "first_dense_intermediate_size":96,"moe_intermediate_size":64,"shared_intermediate_size":48,
        \\ "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"local_attention_window":4,
        \\ "global_attention_every_n_layers":4,"num_experts":4,"num_experts_per_tok":2}
    ;
    var ok_p: abi.Parsed = .{};
    try testing.expect(parseJson(base, &ok_p).isOk());
    freeParsed(&ok_p);

    const cases = [_][]const u8{
        \\{"model_type":"ergo","vocab_size":64,"hidden_size":64,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":96,"moe_intermediate_size":64,"shared_intermediate_size":0,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_experts":4,"num_experts_per_tok":2}
        ,
        \\{"model_type":"ergo","vocab_size":64,"hidden_size":64,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":96,"moe_intermediate_size":64,"shared_intermediate_size":48,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_experts":4,"num_experts_per_tok":2,"moe_latent_size":16}
        ,
        \\{"model_type":"ergo","vocab_size":64,"hidden_size":64,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":96,"moe_intermediate_size":64,"shared_intermediate_size":48,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_experts":4,"num_experts_per_tok":2,"tie_word_embeddings":true}
        ,
        \\{"model_type":"ergo","vocab_size":64,"hidden_size":64,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":96,"moe_intermediate_size":64,"shared_intermediate_size":48,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_experts":4,"num_experts_per_tok":2,"quantization_config":{"quant_method":"awq"}}
        ,
    };
    for (cases) |js| {
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson(js, &p).code);
    }
}

test "ergo config: supportsTensor accepts 2/4/8 on 55B and refuses uneven splits" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(ergo_55b, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(!supportsTensor(&p, 1));
    try testing.expect(supportsTensor(&p, 2));
    try testing.expect(!supportsTensor(&p, 3));
    try testing.expect(supportsTensor(&p, 4));
    try testing.expect(supportsTensor(&p, 8));
    try testing.expect(!supportsTensor(&p, 16)); // only 8 KV heads
    try testing.expect(p.caps.dflash_capture and p.caps.verify_truncates and p.caps.dflash_policy and p.caps.prompt_last_row);
}

test "ergo config: accepts exl3 ergoq-1 mul1 and refuses unknown codebooks, layouts, or unaligned dims" {
    const exl3_55b =
        \\{"architectures":["ErgoForCausalLM"],"model_type":"ergo","bos_token_id":2,"eos_token_id":1,
        \\ "tie_word_embeddings":false,"vocab_size":262144,"max_position_embeddings":1048576,
        \\ "num_hidden_layers":64,"num_dense_blocks":1,"hidden_size":8192,
        \\ "first_dense_intermediate_size":32768,"moe_intermediate_size":4096,"shared_intermediate_size":8192,
        \\ "num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,"local_attention_window":512,
        \\ "global_attention_every_n_layers":4,"rope_theta":1000000.0,"rms_norm_eps":1e-12,
        \\ "num_experts":256,"num_experts_per_tok":8,"moe_expert_output_rms_norm":true,
        \\ "moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk",
        \\ "quantization_config":{"quant_method":"exl3","codebook":"mul1","layout":"ergoq-1","bits_per_weight":3.2343,"head_bits":6}}
    ;
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(exl3_55b, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).is_exl3);
    try testing.expect(supportsTensor(&p, 2));
    try testing.expect(supportsTensor(&p, 4));
    try testing.expect(supportsTensor(&p, 8));
    try testing.expect(!supportsTensor(&p, 16));

    const exl3_tiny =
        \\{"model_type":"ergo","vocab_size":512,"hidden_size":256,"num_hidden_layers":4,"num_dense_blocks":1,
        \\ "first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,
        \\ "num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"local_attention_window":4,
        \\ "global_attention_every_n_layers":4,"num_experts":8,"num_experts_per_tok":2,
        \\ "quantization_config":{"quant_method":"exl3","codebook":"mul1","layout":"ergoq-1"}}
    ;
    var pt: abi.Parsed = .{};
    try testing.expect(parseJson(exl3_tiny, &pt).isOk());
    defer freeParsed(&pt);
    try testing.expect(of(&pt).is_exl3);
    try testing.expect(supportsTensor(&pt, 2)); // Q/K/V/moe/shared locals all 128
    try testing.expect(!supportsTensor(&pt, 4)); // Q/K/V/moe/shared locals would be 64

    const bad_cases = [_][]const u8{
        // Unknown codebook
        \\{"model_type":"ergo","vocab_size":512,"hidden_size":256,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"num_experts":8,"num_experts_per_tok":2,"quantization_config":{"quant_method":"exl3","codebook":"mcg","layout":"ergoq-1"}}
        ,
        // Missing codebook
        \\{"model_type":"ergo","vocab_size":512,"hidden_size":256,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"num_experts":8,"num_experts_per_tok":2,"quantization_config":{"quant_method":"exl3","layout":"ergoq-1"}}
        ,
        // Unknown layout
        \\{"model_type":"ergo","vocab_size":512,"hidden_size":256,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"num_experts":8,"num_experts_per_tok":2,"quantization_config":{"quant_method":"exl3","codebook":"mul1","layout":"ergoq-2"}}
        ,
        // Missing layout
        \\{"model_type":"ergo","vocab_size":512,"hidden_size":256,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"num_experts":8,"num_experts_per_tok":2,"quantization_config":{"quant_method":"exl3","codebook":"mul1"}}
        ,
        // Unaligned hidden_size (not multiple of 128)
        \\{"model_type":"ergo","vocab_size":512,"hidden_size":192,"num_hidden_layers":4,"num_dense_blocks":1,"first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"num_experts":8,"num_experts_per_tok":2,"quantization_config":{"quant_method":"exl3","codebook":"mul1","layout":"ergoq-1"}}
        ,
    };
    for (bad_cases) |js| {
        var bp: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson(js, &bp).code);
    }
}

/// A tiny MoE config whose varying fields the tests below set; `extra` is appended as `,"key":value` members.
const Tiny = struct {
    vocab: []const u8 = "64",
    hidden: []const u8 = "64",
    layers: []const u8 = "4",
    dense_blocks: []const u8 = "1",
    heads: []const u8 = "4",
    kv_heads: []const u8 = "2",
    head_dim: []const u8 = "16",
    window: []const u8 = "4",
    dense: []const u8 = "96",
    moe: []const u8 = "64",
    shared: []const u8 = "48",
    experts: []const u8 = "4",
    topk: []const u8 = "2",
    extra: []const u8 = "",
};

fn tinyConfig(a: std.mem.Allocator, o: Tiny) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"model_type":"ergo","vocab_size":{s},"hidden_size":{s},"num_hidden_layers":{s},"num_dense_blocks":{s},
        \\ "first_dense_intermediate_size":{s},"moe_intermediate_size":{s},"shared_intermediate_size":{s},
        \\ "num_attention_heads":{s},"num_key_value_heads":{s},"head_dim":{s},"local_attention_window":{s},
        \\ "num_experts":{s},"num_experts_per_tok":{s}{s}}}
    , .{ o.vocab, o.hidden, o.layers, o.dense_blocks, o.dense, o.moe, o.shared, o.heads, o.kv_heads, o.head_dim, o.window, o.experts, o.topk, o.extra });
}

const exl3_extra = ",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"layout\":\"ergoq-1\"}";

fn expectParse(a: std.mem.Allocator, js: []u8, want: abi.Verdict.Code) !void {
    _ = a;
    var p: abi.Parsed = .{};
    const v = parseJson(js, &p);
    if (v.isOk()) freeParsed(&p);
    try testing.expectEqual(want, v.code);
}

test "ergo config: a hostile window, head count or intermediate size is refused, not wrapped" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try expectParse(a, try tinyConfig(a, .{}), .ok);
    // the bounds are inclusive
    try expectParse(a, try tinyConfig(a, .{ .window = "16777216" }), .ok);
    // window + 2048 wrapped u32 to 2047; a window past 2^31 overflowed c_int
    try expectParse(a, try tinyConfig(a, .{ .window = "16777217" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .window = "4294967295" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .window = "2147483648" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .window = "4294967296" }), .failed);
    // 67108864 heads * head_dim wrapped u32 past `% 128`
    try expectParse(a, try tinyConfig(a, .{ .heads = "67108864", .kv_heads = "67108864", .extra = ",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"layout\":\"ergoq-1\"}" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .heads = "1025", .kv_heads = "1025" }), .unsupported);
    // intermediate sizes past c_int
    try expectParse(a, try tinyConfig(a, .{ .dense = "2147483648" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .moe = "2147483648" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .shared = "2147483648" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .moe = "1048577" }), .unsupported);
}

test "ergo config: a malformed quantization_config, flag, float or token id fails closed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // quantization_config that is not an object, or names no quant_method, is no unquantized pack
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"quantization_config\":\"awq\"" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"quantization_config\":{\"bits\":4,\"group_size\":64}" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"quantization_config\":null" }), .ok);
    // finite as f64, infinite as f32
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"rms_norm_eps\":1e308" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"moe_routed_scaling_factor\":1e308" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"global_attention_scale\":1e308" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"rms_norm_eps\":1e-12,\"global_attention_scale\":2.0" }), .ok);
    // a rope_theta whose inverse frequencies leave f32: the cos table would be nan
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"rope_theta\":1e-100" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"rope_theta\":1e300" }), .unsupported);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"rope_theta\":10000.0" }), .ok);
    // a flag of another type is no default
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"tie_word_embeddings\":\"false\"" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"moe_expert_output_rms_norm\":0" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"moe_expert_output_rms_norm\":false" }), .unsupported);
    // a token id that is not a non-negative integer
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"bos_token_id\":-1" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"bos_token_id\":\"2\"" }), .failed);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"bos_token_id\":2" }), .ok);
    try expectParse(a, try tinyConfig(a, .{ .extra = ",\"bos_token_id\":null" }), .ok);
}

test "ergo config: each dimension guard refuses by name at its bound and accepts the bound itself" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const U = abi.Verdict.Code.unsupported;
    const F = abi.Verdict.Code.failed;
    const cases = [_]struct { o: Tiny, want: abi.Verdict.Code }{
        .{ .o = .{}, .want = .ok },
        // vocabulary 1..2^22
        .{ .o = .{ .vocab = "0" }, .want = U },
        .{ .o = .{ .vocab = "4194305" }, .want = U },
        .{ .o = .{ .vocab = "4194304" }, .want = .ok },
        // hidden 1..2^16
        .{ .o = .{ .hidden = "0" }, .want = U },
        .{ .o = .{ .hidden = "65537" }, .want = U },
        .{ .o = .{ .hidden = "65536" }, .want = .ok },
        // head_dim: set, even, at most 512
        .{ .o = .{ .head_dim = "0" }, .want = U },
        .{ .o = .{ .head_dim = "15" }, .want = U },
        .{ .o = .{ .head_dim = "514" }, .want = U },
        .{ .o = .{ .head_dim = "512" }, .want = .ok },
        // positions up to 2^30
        .{ .o = .{ .extra = ",\"max_position_embeddings\":1073741825" }, .want = U },
        .{ .o = .{ .extra = ",\"max_position_embeddings\":1073741824" }, .want = .ok },
        // heads divide by kv heads, kv heads set; heads and kv heads at most 1024
        .{ .o = .{ .heads = "4", .kv_heads = "3" }, .want = U },
        .{ .o = .{ .kv_heads = "0" }, .want = U },
        .{ .o = .{ .heads = "0" }, .want = U },
        .{ .o = .{ .heads = "1025", .kv_heads = "1" }, .want = U },
        .{ .o = .{ .heads = "1024", .kv_heads = "1025" }, .want = U },
        .{ .o = .{ .heads = "1024", .kv_heads = "1024" }, .want = .ok },
        // layers 1..256, dense blocks within the layers
        .{ .o = .{ .layers = "0" }, .want = U },
        .{ .o = .{ .layers = "257" }, .want = U },
        .{ .o = .{ .layers = "256" }, .want = .ok },
        .{ .o = .{ .layers = "0", .dense_blocks = "0", .moe = "0", .shared = "0", .experts = "0", .topk = "0", .dense = "0" }, .want = U },
        .{ .o = .{ .dense_blocks = "5" }, .want = U },
        .{ .o = .{ .dense_blocks = "4", .moe = "0", .shared = "0", .experts = "0", .topk = "0" }, .want = .ok },
        .{ .o = .{ .dense = "0" }, .want = U },
        // the MoE block: experts 1..4096, 1 <= top-k <= experts, both intermediates set
        .{ .o = .{ .experts = "0", .topk = "1" }, .want = U },
        .{ .o = .{ .experts = "4097", .topk = "2" }, .want = U },
        .{ .o = .{ .experts = "4096", .topk = "2" }, .want = .ok },
        .{ .o = .{ .topk = "0" }, .want = U },
        .{ .o = .{ .topk = "5" }, .want = U },
        .{ .o = .{ .topk = "4" }, .want = .ok },
        .{ .o = .{ .moe = "0" }, .want = U },
        .{ .o = .{ .shared = "0" }, .want = U },
        // routing, norm and positive floats
        .{ .o = .{ .extra = ",\"moe_routing_method\":\"softmax\"" }, .want = U },
        .{ .o = .{ .extra = ",\"moe_routing_method\":3" }, .want = F },
        .{ .o = .{ .extra = ",\"moe_routing_method\":\"sigmoid_topk\"" }, .want = .ok },
        .{ .o = .{ .extra = ",\"rms_norm_eps\":0" }, .want = U },
        .{ .o = .{ .extra = ",\"rms_norm_eps\":-1e-6" }, .want = U },
        .{ .o = .{ .extra = ",\"rope_theta\":0" }, .want = U },
        .{ .o = .{ .extra = ",\"rope_theta\":-10.0" }, .want = U },
        .{ .o = .{ .extra = ",\"moe_latent_size\":0" }, .want = .ok },
        .{ .o = .{ .extra = ",\"moe_latent_size\":-1" }, .want = F },
        .{ .o = .{ .extra = ",\"moe_latent_size\":16" }, .want = U },
        // a sliding layer needs a window
        .{ .o = .{ .window = "0" }, .want = U },
        .{ .o = .{ .window = "1" }, .want = .ok },
        // token ids
        .{ .o = .{ .extra = ",\"eos_token_id\":-1" }, .want = F },
        .{ .o = .{ .extra = ",\"eos_token_id\":4294967296" }, .want = F },
        .{ .o = .{ .extra = ",\"eos_token_id\":[1,-2]" }, .want = F },
        .{ .o = .{ .extra = ",\"eos_token_id\":\"x\"" }, .want = F },
        .{ .o = .{ .extra = ",\"eos_token_id\":[1,2]" }, .want = .ok },
        // EXL3 packs: hidden, vocab, the Q and KV widths and every intermediate are multiples of 128
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .want = .ok },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "16", .extra = exl3_extra }, .want = U },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "8", .kv_heads = "4", .head_dim = "16", .extra = exl3_extra }, .want = U },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "8", .kv_heads = "4", .head_dim = "32", .extra = exl3_extra }, .want = .ok },
        .{ .o = .{ .vocab = "500", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .want = U },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "500", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .want = U },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "250", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .want = U },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "256", .shared = "250", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .want = U },
    };
    for (cases, 0..) |c, i| expectParse(a, try tinyConfig(a, c.o), c.want) catch |e| {
        std.debug.print("guard case {d} failed\n", .{i});
        return e;
    };
}

test "ergo config: supportsTensor refuses a vocabulary, MoE or shared width the ranks cannot split" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { o: Tiny, hosts: u32, want: bool }{
        .{ .o = .{}, .hosts = 1, .want = false },
        .{ .o = .{}, .hosts = 2, .want = true },
        .{ .o = .{ .vocab = "63" }, .hosts = 2, .want = false },
        // 96 / 2 = 48 is not a multiple of the 32-weight MXFP4 group
        .{ .o = .{ .moe = "96" }, .hosts = 2, .want = false },
        .{ .o = .{ .moe = "128" }, .hosts = 2, .want = true },
        .{ .o = .{ .moe = "65" }, .hosts = 2, .want = false },
        .{ .o = .{ .shared = "47" }, .hosts = 2, .want = false },
        .{ .o = .{ .dense = "95" }, .hosts = 2, .want = false },
        .{ .o = .{ .heads = "4", .kv_heads = "1" }, .hosts = 2, .want = false },
        // EXL3: the locals are 128-aligned: 2 hosts split 4 KV heads * 64 into 128, 4 hosts into 64
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "512", .shared = "512", .heads = "8", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 2, .want = true },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "512", .shared = "512", .heads = "8", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 4, .want = false },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "512", .moe = "256", .shared = "512", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 2, .want = true },
        .{ .o = .{ .vocab = "256", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 2, .want = true },
        .{ .o = .{ .vocab = "384", .hidden = "256", .dense = "512", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 2, .want = false },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "768", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 2, .want = true },
        .{ .o = .{ .vocab = "512", .hidden = "256", .dense = "640", .moe = "256", .shared = "256", .heads = "4", .kv_heads = "4", .head_dim = "64", .extra = exl3_extra }, .hosts = 2, .want = false },
    };
    for (cases, 0..) |c, i| {
        const js = try tinyConfig(a, c.o);
        var p: abi.Parsed = .{};
        const v = parseJson(js, &p);
        try testing.expect(v.isOk());
        defer freeParsed(&p);
        testing.expectEqual(c.want, supportsTensor(&p, c.hosts)) catch |e| {
            std.debug.print("tensor case {d} failed\n", .{i});
            return e;
        };
    }
}

test "ergo config: layout refuses a span outside the layers and caps at the buffer; the ring is window + 2048" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(ergo_55b, &p).isOk());
    defer freeParsed(&p);
    var lc: [64]abi.LayerCache = undefined;
    const bad = [_]abi.LayerSpan{
        .{ .first = 0, .count = 0 },
        .{ .first = 64, .count = 1 },
        .{ .first = 63, .count = 2 },
        .{ .first = 60, .count = 10 },
        .{ .first = 70, .count = 1 },
        .{ .first = std.math.maxInt(u32), .count = 1 },
    };
    for (&bad) |sp| try testing.expectEqual(@as(u32, 0), layout(&p, &sp, &lc, lc.len));
    const last: abi.LayerSpan = .{ .first = 63, .count = 1 };
    try testing.expectEqual(@as(u32, 1), layout(&p, &last, &lc, lc.len));
    try testing.expect(lc[0].kind == .full and lc[0].nope);
    try testing.expectEqual(@as(u32, 2), layout(&p, null, &lc, 2));
    try testing.expectEqual(@as(u32, 2560), slidingRingRows(512));
    try testing.expectEqual(@as(u32, 2049), slidingRingRows(1));
    try testing.expectEqual(@as(u32, 0), slidingRingRows(0));
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), slidingRingRows(std.math.maxInt(u32)));
    try testing.expectEqual(@as(u32, 2560), p.cache.sliding_ring);
}
