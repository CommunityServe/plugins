//! MLX-free configuration parsing and claim checks for Qwen4-35B-A3B (`qwen4_moe`, `qwen4_moe_text`),
//! supporting both raw BF16 checkpoints and uniform HINT8 quantized checkpoints.

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const sdk = kit.sdk;
const generation = kit.generation;
const env_file = @import("src/env_file.zig");
const ple_table = @import("src/ple_table.zig");

pub const model_types = [_][]const u8{ "qwen4_moe", "qwen4_moe_text" };

/// `MLX_SERVE_QWEN4_CLAIM=all` (from the process environment; the host claims before the env file loads) claims every
/// qwen4_moe pack, the BF16 release included, by marker, so the plugin serves a pack that the host's built-in
/// `qwen4_exp` also claims. A KLD reference on the plugin's exact path sets it. Without it the plugin claims only
/// HINT8 and HINT4 packs, and the built-in keeps the release.
pub fn claimAll() bool {
    const v = std.c.getenv("MLX_SERVE_QWEN4_CLAIM") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "all");
}

fn claimsFn(model_type: abi.Str, config_json: abi.Str, _: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    var matched = false;
    for (model_types) |m| {
        if (std.mem.eql(u8, mt, m)) {
            matched = true;
            break;
        }
    }
    if (!matched) return .no;
    const cj = config_json.slice();
    if (std.mem.indexOf(u8, cj, "\"hint4l_quant\"") != null or
        std.mem.indexOf(u8, cj, "\"hint8_quant\"") != null)
    {
        return .by_marker;
    }
    return if (claimAll()) .by_marker else .no;
}

pub const claims: *const fn (abi.Str, abi.Str, *const abi.PackDir) callconv(.c) abi.Claim = &claimsFn;

pub const plugin = sdk.Plugin{
    .name = "qwen4_hint8",
    .kind = .model,
    .claims = &model_types,
};

pub const max_ngram_size = 8;
pub const max_heads = 32;
pub const default_draft_depth: u32 = 2;
pub const max_mtp_depth: u32 = 15;

const CliMtpFlags = struct {
    min_depth: ?u32 = null,
    max_depth: ?u32 = null,
    old_depth: ?u32 = null,
};

var g_cli_mtp_cache: std.atomic.Value(u32) = .init(0);

const macos_argv = if (builtin.os.tag == .macos) struct {
    extern "c" fn _NSGetArgc() *c_int;
    extern "c" fn _NSGetArgv() *[*:null]?[*:0]u8;
} else struct {};

fn parseOptU32(text: []const u8, lo: u32, hi: u32) ?u32 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return null;
    const val = std.fmt.parseInt(u32, trimmed, 10) catch return null;
    return std.math.clamp(val, lo, hi);
}

fn parseCliMtpFlags() CliMtpFlags {
    const cached = g_cli_mtp_cache.load(.monotonic);
    if ((cached & 0x8000_0000) != 0) {
        const b0: u8 = @intCast(cached & 0xff);
        const b1: u8 = @intCast((cached >> 8) & 0xff);
        const b2: u8 = @intCast((cached >> 16) & 0xff);
        return .{
            .min_depth = if (b0 == 0xff) null else b0,
            .max_depth = if (b1 == 0xff) null else b1,
            .old_depth = if (b2 == 0xff) null else b2,
        };
    }
    var out: CliMtpFlags = .{};
    if (builtin.os.tag == .macos) {
        const argc = macos_argv._NSGetArgc().*;
        if (argc > 0 and argc < 4096) {
            const argv = macos_argv._NSGetArgv().*;
            const n: usize = @intCast(argc);
            var i: usize = 1;
            while (i < n) : (i += 1) {
                const raw_arg = argv[i] orelse continue;
                const arg = std.mem.span(raw_arg);
                if (std.mem.eql(u8, arg, "--mtp-min-depth")) {
                    if (i + 1 < n) {
                        i += 1;
                        if (argv[i]) |nv| out.min_depth = parseOptU32(std.mem.span(nv), 1, max_mtp_depth);
                    }
                } else if (std.mem.startsWith(u8, arg, "--mtp-min-depth=")) {
                    out.min_depth = parseOptU32(arg["--mtp-min-depth=".len..], 1, max_mtp_depth);
                } else if (std.mem.eql(u8, arg, "--mtp-max-depth")) {
                    if (i + 1 < n) {
                        i += 1;
                        if (argv[i]) |nv| out.max_depth = parseOptU32(std.mem.span(nv), 1, max_mtp_depth);
                    }
                } else if (std.mem.startsWith(u8, arg, "--mtp-max-depth=")) {
                    out.max_depth = parseOptU32(arg["--mtp-max-depth=".len..], 1, max_mtp_depth);
                } else if (std.mem.eql(u8, arg, "--mtp-depth")) {
                    if (i + 1 < n) {
                        i += 1;
                        if (argv[i]) |nv| out.old_depth = parseOptU32(std.mem.span(nv), 0, max_mtp_depth);
                    }
                } else if (std.mem.startsWith(u8, arg, "--mtp-depth=")) {
                    out.old_depth = parseOptU32(arg["--mtp-depth=".len..], 0, max_mtp_depth);
                }
            }
        }
    }
    const b0: u32 = out.min_depth orelse 0xff;
    const b1: u32 = out.max_depth orelse 0xff;
    const b2: u32 = out.old_depth orelse 0xff;
    g_cli_mtp_cache.store(0x8000_0000 | b0 | (b1 << 8) | (b2 << 16), .monotonic);
    return out;
}

fn parseEnvBoolOpt(name: [*:0]const u8) ?bool {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return null;
    if (std.ascii.eqlIgnoreCase(s, "0") or std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "no")) return false;
    if (std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "yes")) return true;
    return null;
}

fn parseEnvU32Opt(name: [*:0]const u8, lo: u32, hi: u32) ?u32 {
    const raw = std.c.getenv(name) orelse return null;
    return parseOptU32(std.mem.span(raw), lo, hi);
}

pub fn adaptiveMinDepth() u32 {
    if (parseEnvU32Opt("MLX_SERVE_QWEN4_MTP_MIN_DEPTH", 1, max_mtp_depth)) |v| return v;
    if (parseCliMtpFlags().min_depth) |v| return v;
    return 1;
}

pub fn adaptiveMaxDepth() u32 {
    const min_d = adaptiveMinDepth();
    if (parseEnvU32Opt("MLX_SERVE_QWEN4_MTP_MAX_DEPTH", min_d, max_mtp_depth)) |v| return v;
    const cli = parseCliMtpFlags();
    if (cli.max_depth) |v| return @max(v, min_d);
    if (cli.old_depth) |v| return if (v == 0) 0 else @max(v, min_d);
    return @max(@as(u32, 6), min_d);
}

pub fn adaptiveEnabled() bool {
    if (parseEnvBoolOpt("MLX_SERVE_QWEN4_MTP_ADAPTIVE")) |b| return b;
    if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH") != null) return false;
    const cli = parseCliMtpFlags();
    const has_range_cfg = (std.c.getenv("MLX_SERVE_QWEN4_MTP_MIN_DEPTH") != null) or
        (std.c.getenv("MLX_SERVE_QWEN4_MTP_MAX_DEPTH") != null) or
        cli.min_depth != null or cli.max_depth != null or cli.old_depth != null;
    if (!has_range_cfg) return false;
    const min_d = adaptiveMinDepth();
    const max_d = adaptiveMaxDepth();
    return max_d > min_d;
}

pub fn configuredDraftDepth() u32 {
    if (parseEnvU32Opt("MLX_SERVE_QWEN4_MTP_DEPTH", 0, max_mtp_depth)) |v| return v;
    const cli = parseCliMtpFlags();
    if (cli.old_depth) |v| return v;
    if (cli.max_depth) |v| {
        if (cli.min_depth) |mn| {
            if (mn >= v) return v;
            return std.math.clamp(default_draft_depth, mn, v);
        }
        return std.math.clamp(default_draft_depth, 1, v);
    }
    if (cli.min_depth) |mn| return @max(mn, default_draft_depth);
    return default_draft_depth;
}

fn configuredDflash2TreeW() u32 {
    const base_raw = parseEnvU32Opt("MLX_SERVE_QWEN4_DFLASH2_TREE_W", 0, abi.max_round_tokens) orelse 0;
    const base_w: u32 = if (base_raw < 2) 0 else base_raw;
    if (base_w == 0) return 0;
    const dense_raw = parseEnvU32Opt("MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE", 0, abi.max_round_tokens) orelse 0;
    const dense_w: u32 = if (dense_raw < 2) 0 else dense_raw;
    var w: u32 = @max(base_w, dense_w);
    if (parseEnvBoolOpt("MLX_SERVE_QWEN4_DFLASH2_CHAIN2") orelse false) {
        const c2_w: u32 = parseEnvU32Opt("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W", 9, @min(@as(u32, 16), abi.max_round_tokens)) orelse 15;
        w = @max(w, c2_w);
    }
    return w;
}

pub fn dflash2SampleDraftEnabled() bool {
    return parseEnvBoolOpt("MLX_SERVE_QWEN4_DFLASH2_SAMPLE_DRAFT") orelse true;
}

/// Opt-in GDN SSM recurrent state dtype toggle (`MLX_SERVE_GDN_STATE_F32=0`/`false` -> BF16 state; default `true` = FP32).
pub fn gdnStateF32Enabled() bool {
    return parseEnvBoolOpt("MLX_SERVE_GDN_STATE_F32") orelse true;
}

/// Opt-in batched prefill capability gate (`MLX_SERVE_QWEN4_BATCH_PREFILL=1`, default OFF).
pub fn batchPrefillEnabled() bool {
    return parseEnvBoolOpt("MLX_SERVE_QWEN4_BATCH_PREFILL") orelse false;
}

/// Opt-in persistent trunk `GroupKvPool` (`MLX_SERVE_QWEN4_GROUP_KV_POOL=1`).
/// Defaults to `false` on Stock MLX (preserving echo logprobs) and `true` under `ZERO_MLX=1`
/// (which already enables `owns_decode_state` + `slot_state`).
pub fn groupKvPoolEnabled() bool {
    if (parseEnvBoolOpt("MLX_SERVE_QWEN4_GROUP_KV_POOL")) |v| return v;
    if (@hasDecl(kit, "zeroMlxEnabled") and kit.zeroMlxEnabled()) return true;
    return false;
}

pub const NormConvention = enum { delta, folded };

pub const Hint8QuantMeta = struct {
    enabled: bool = false,
    is_hint4l_experts: bool = false,
    block_size: u32 = 256,
    hadamard: u32 = 256,
    quantized_tensors: u32 = 0,
};

pub const Config = struct {
    model_type: []const u8 = "qwen4_moe",
    vocab_size: u32 = 248320,
    hidden_size: u32 = 2048,
    num_hidden_layers: u32 = 40,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 256,
    max_position_embeddings: u32 = 1048576,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000000.0,
    query_pre_attn_scalar: u32 = 256,
    partial_rotary_factor: f32 = 0.25,
    tie_word_embeddings: bool = false,
    bos_token_id: ?u32 = null,
    eos_token_ids: [8]u32 = @splat(0),
    num_eos_tokens: u32 = 0,

    num_experts: u32 = 256,
    num_experts_per_tok: u32 = 8,
    moe_intermediate_size: u32 = 512,
    shared_expert_intermediate_size: u32 = 512,

    linear_num_key_heads: u32 = 16,
    linear_num_value_heads: u32 = 32,
    linear_key_head_dim: u32 = 128,
    linear_value_head_dim: u32 = 128,
    linear_conv_kernel_dim: u32 = 4,
    full_attention_interval: u32 = 4,
    has_explicit_layer_types: bool = false,
    layer_is_global: [128]bool = @splat(false),
    ssm_state_f32: bool = true,

    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,
    ple_layer_idx: i32 = 1,
    ple_embed_dim: u32 = 2048,
    ple_conv_kernel: u32 = 4,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_vocab_base: u64 = 10_000_000,
    ngram_vocab_divisor: u32 = 512,
    ngram_seed: u64 = 1234,
    split_ngram_parts: u32 = 128,
    ngram_eos: u32 = 248044,

    indexer_n_heads: u32 = 4,
    indexer_head_dim: u32 = 128,
    indexer_budget: u32 = 2048,
    indexer_compress_ratio: u32 = 4,

    norm_convention: NormConvention = .delta,
    hint8: Hint8QuantMeta = .{},
    embedded_ngram: bool = false,
    /// The PLE n-gram table's row format: BF16 unless the pack carries a `ple_ngram_quant` marker.
    ple_ngram_format: ple_table.RowFormat = .bf16,
    /// The pack's `ple_ngram_table` block: the table lives in its own directory (ple_table.resolveTableDir).
    ple_ngram_table: ple_table.ExternalTable = .{},

    pub fn isLinearLayer(self: *const Config, layer_idx: u32) bool {
        if (self.has_explicit_layer_types and layer_idx < self.layer_is_global.len) {
            return !self.layer_is_global[layer_idx];
        }
        if (self.full_attention_interval == 0) return false;
        return ((layer_idx + 1) % self.full_attention_interval) != 0;
    }

    pub fn isFullLayer(self: *const Config, layer_idx: u32) bool {
        return !self.isLinearLayer(layer_idx);
    }

    pub fn attnCacheLayerCount(self: *const Config) u32 {
        var n: u32 = 0;
        for (0..self.num_hidden_layers) |i| {
            if (self.isFullLayer(@intCast(i))) n += 1;
        }
        return n;
    }

    pub fn linearLayerCount(self: *const Config) u32 {
        return self.num_hidden_layers -| self.attnCacheLayerCount();
    }

    pub fn pleLocalLayer(self: *const Config) ?u32 {
        if (self.ple_layer_idx < 0 or self.ple_layer_idx >= @as(i32, @intCast(self.num_hidden_layers))) return null;
        return @intCast(self.ple_layer_idx);
    }

    pub fn rotaryDims(self: *const Config) u32 {
        const rd_f = @round(@as(f32, @floatFromInt(self.head_dim)) * self.partial_rotary_factor);
        const rd: u32 = @intFromFloat(@max(0.0, rd_f));
        return if (rd == 0) self.head_dim else rd;
    }

    pub fn ssmCheckpointBytes(self: *const Config) u64 {
        const lin = self.linearLayerCount();
        if (lin == 0 or self.linear_num_value_heads == 0) return 0;
        const elem: u64 = if (self.ssm_state_f32) 4 else 2;
        const state: u64 = @as(u64, self.linear_num_value_heads) * self.linear_value_head_dim * self.linear_key_head_dim * elem;
        const conv_dim: u64 = 2 * @as(u64, self.linear_num_key_heads) * self.linear_key_head_dim + @as(u64, self.linear_num_value_heads) * self.linear_value_head_dim;
        return lin * (state + (@as(u64, self.linear_conv_kernel_dim) -| 1) * conv_dim * 2);
    }

    fn addEos(self: *Config, id: u32) void {
        if (self.num_eos_tokens < self.eos_token_ids.len) {
            if (std.mem.indexOfScalar(u32, self.eos_token_ids[0..self.num_eos_tokens], id) == null) {
                self.eos_token_ids[self.num_eos_tokens] = id;
                self.num_eos_tokens += 1;
            }
        }
    }
};

pub const ParseError = error{
    InvalidConfigField,
    Unsupported,
    UnsupportedHint8Config,
    UnsupportedHint4lFormat,
    UnsupportedPleNgramFormat,
    InvalidNormConvention,
    InvalidPleLayer,
    OutOfMemory,
};

/// The `hint4l_quant` formats this loader decodes (docs/FORMATS.md section 1). The tensors' dtypes pick the decoder, and
/// a `hint4l-g16-m6` or `hint4l-g16b` expert bank passes that check yet decodes wrongly (m6's U8 selectors through the
/// M8 table; g16b's biases never read), as would a HINT4 trunk (cast to bf16). So the marker refuses every other format.
/// `emit_as_hint8: true` packs store every quantized tensor as HINT8 and load whatever format the quantizer rounded.
const hint4l_expert_formats = [_][]const u8{ "hint4l-g16", "hint4l-g16-m8", "hint4l-g32", "hint8", "raw" };
const hint4l_trunk_formats = [_][]const u8{ "hint8", "raw" };

fn checkHint4lFormat(obj: std.json.ObjectMap, key: []const u8, allowed: []const []const u8) ParseError!void {
    const v = field(obj, key) orelse return;
    if (v != .string) return error.InvalidConfigField;
    for (allowed) |a| {
        if (std.mem.eql(u8, v.string, a)) return;
    }
    kit.log.err("qwen4_hint8: hint4l_quant.{s} \"{s}\" is not a format this plugin decodes (docs/FORMATS.md section 1)\n", .{ key, v.string });
    return error.UnsupportedHint4lFormat;
}

/// The `ple_ngram_quant` marker (TurboNAX tools/quantize/quantize_ple_ngram.py) of a quantized n-gram table: its `format`
/// names one of `ple_table.RowFormat.quantized` (L4G16-B128F or L4G16M8-B128F), and every other field must be that
/// format's own (RowFormat owns the values). Any other value is refused by name: the loader would read the rows wrong.
fn parsePleNgramQuant(v: std.json.Value) ParseError!ple_table.RowFormat {
    if (v != .object) return error.InvalidConfigField;
    const fv = field(v.object, "format") orelse return error.UnsupportedPleNgramFormat;
    if (fv != .string) return error.UnsupportedPleNgramFormat;
    const fmt: ple_table.RowFormat = for (ple_table.RowFormat.quantized) |q| {
        if (std.mem.eql(u8, fv.string, q.markerFormat().?)) break q;
    } else {
        kit.log.err("qwen4_hint8: ple_ngram_quant.format \"{s}\" is not an n-gram table format this plugin decodes\n", .{fv.string});
        return error.UnsupportedPleNgramFormat;
    };
    const strings = [_][2][]const u8{ .{ "lut", fmt.lutName() }, .{ "rotation", "none" } };
    for (strings) |kv| {
        const got = field(v.object, kv[0]) orelse return error.UnsupportedPleNgramFormat;
        if (got != .string or !std.mem.eql(u8, got.string, kv[1])) {
            kit.log.err("qwen4_hint8: ple_ngram_quant.{s} is not \"{s}\", the n-gram table format this plugin decodes\n", .{ kv[0], kv[1] });
            return error.UnsupportedPleNgramFormat;
        }
    }
    const ints = [_]struct { []const u8, u64 }{
        .{ "row_width", ple_table.RowFormat.hint4l_row_width },
        .{ "row_bytes", fmt.rowBytes(ple_table.RowFormat.hint4l_row_width) },
    };
    for (ints) |kv| {
        const got = field(v.object, kv[0]) orelse return error.UnsupportedPleNgramFormat;
        if (try u64Of(got) != kv[1]) {
            kit.log.err("qwen4_hint8: ple_ngram_quant.{s} is not {d}\n", .{ kv[0], kv[1] });
            return error.UnsupportedPleNgramFormat;
        }
    }
    const want_sha = fmt.lutSha256Hex();
    const sha = field(v.object, "lut_sha256") orelse return error.UnsupportedPleNgramFormat;
    if (sha != .string or !std.mem.eql(u8, sha.string, &want_sha)) {
        kit.log.err("qwen4_hint8: ple_ngram_quant.lut_sha256 is not {s}, the {s} this plugin decodes with\n", .{ &want_sha, fmt.lutName() });
        return error.UnsupportedPleNgramFormat;
    }
    return fmt;
}

/// The `ple_ngram_table` block of a pack whose n-gram table ships in its own repo: `repo` (the HF id to download),
/// `dir` (that directory's name, looked for next to the pack) and `sha256` (64 lowercase hex, the digest of the table's
/// ple_ngram_table.json). Untrusted: bounded lengths and character sets; `dir` is one path component.
fn parsePleNgramTable(v: std.json.Value) ParseError!ple_table.ExternalTable {
    if (v != .object) return error.InvalidConfigField;
    var t: ple_table.ExternalTable = .{ .present = true };
    const r = field(v.object, "repo") orelse return error.InvalidConfigField;
    const d = field(v.object, "dir") orelse return error.InvalidConfigField;
    const h = field(v.object, "sha256") orelse return error.InvalidConfigField;
    if (r != .string or d != .string or h != .string) return error.InvalidConfigField;
    if (r.string.len == 0 or r.string.len > t.repo_buf.len or d.string.len == 0 or d.string.len > t.dir_buf.len or h.string.len != 64)
        return error.InvalidConfigField;
    for (r.string) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.' or ch == '/')) return error.InvalidConfigField;
    for (d.string) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.')) return error.InvalidConfigField;
    if (std.mem.eql(u8, d.string, ".") or std.mem.eql(u8, d.string, "..")) return error.InvalidConfigField;
    for (h.string) |ch| if (!(std.ascii.isDigit(ch) or (ch >= 'a' and ch <= 'f'))) return error.InvalidConfigField;
    @memcpy(t.repo_buf[0..r.string.len], r.string);
    t.repo_len = r.string.len;
    @memcpy(t.dir_buf[0..d.string.len], d.string);
    t.dir_len = d.string.len;
    @memcpy(&t.sha256, h.string[0..64]);
    return t;
}

fn field(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = obj.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn u32Of(v: std.json.Value) ParseError!u32 {
    if (v != .integer or v.integer < 0) return error.InvalidConfigField;
    return std.math.cast(u32, v.integer) orelse error.InvalidConfigField;
}

fn u64Of(v: std.json.Value) ParseError!u64 {
    if (v != .integer or v.integer < 0) return error.InvalidConfigField;
    return @intCast(v.integer);
}

fn f32Of(v: std.json.Value) ParseError!f32 {
    const f: f32 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| @floatCast(x),
        else => return error.InvalidConfigField,
    };
    if (!std.math.isFinite(f)) return error.InvalidConfigField;
    return f;
}

fn readU32(obj: std.json.ObjectMap, key: []const u8, out: *u32) ParseError!void {
    if (field(obj, key)) |v| out.* = try u32Of(v);
}

fn readU64(obj: std.json.ObjectMap, key: []const u8, out: *u64) ParseError!void {
    if (field(obj, key)) |v| out.* = try u64Of(v);
}

fn readF32(obj: std.json.ObjectMap, key: []const u8, out: *f32) ParseError!void {
    if (field(obj, key)) |v| out.* = try f32Of(v);
}

fn readBool(obj: std.json.ObjectMap, key: []const u8, out: *bool) void {
    if (field(obj, key)) |v| if (v == .bool) {
        out.* = v.bool;
    };
}

pub fn parseJson(c: *Config, root: std.json.ObjectMap) ParseError!void {
    const cfg = if (field(root, "text_config")) |tc| (if (tc == .object) tc.object else return error.InvalidConfigField) else root;

    try readU32(cfg, "vocab_size", &c.vocab_size);
    try readU32(cfg, "hidden_size", &c.hidden_size);
    try readU32(cfg, "num_hidden_layers", &c.num_hidden_layers);
    try readU32(cfg, "num_attention_heads", &c.num_attention_heads);
    try readU32(cfg, "num_key_value_heads", &c.num_key_value_heads);
    try readU32(cfg, "head_dim", &c.head_dim);
    try readU32(cfg, "max_position_embeddings", &c.max_position_embeddings);
    try readF32(cfg, "rms_norm_eps", &c.rms_norm_eps);
    try readF32(cfg, "rope_theta", &c.rope_theta);
    try readU32(cfg, "query_pre_attn_scalar", &c.query_pre_attn_scalar);
    if (field(cfg, "query_pre_attn_scalar") == null) c.query_pre_attn_scalar = c.head_dim;
    try readF32(cfg, "partial_rotary_factor", &c.partial_rotary_factor);
    if (field(cfg, "rope_parameters")) |rp| {
        if (rp != .object) return error.InvalidConfigField;
        try readF32(rp.object, "rope_theta", &c.rope_theta);
        try readF32(rp.object, "partial_rotary_factor", &c.partial_rotary_factor);
    }

    try readU32(cfg, "num_experts", &c.num_experts);
    try readU32(cfg, "num_experts_per_tok", &c.num_experts_per_tok);
    try readU32(cfg, "moe_intermediate_size", &c.moe_intermediate_size);
    try readU32(cfg, "shared_expert_intermediate_size", &c.shared_expert_intermediate_size);

    try readU32(cfg, "linear_num_key_heads", &c.linear_num_key_heads);
    try readU32(cfg, "linear_num_value_heads", &c.linear_num_value_heads);
    try readU32(cfg, "linear_key_head_dim", &c.linear_key_head_dim);
    try readU32(cfg, "linear_value_head_dim", &c.linear_value_head_dim);
    try readU32(cfg, "linear_conv_kernel_dim", &c.linear_conv_kernel_dim);
    try readU32(cfg, "full_attention_interval", &c.full_attention_interval);

    if (field(cfg, "layer_types")) |lt| {
        if (lt != .array) return error.InvalidConfigField;
        c.has_explicit_layer_types = true;
        for (lt.array.items, 0..) |item, i| {
            if (i >= c.layer_is_global.len) break;
            if (item == .string) c.layer_is_global[i] = std.mem.eql(u8, item.string, "full_attention");
        }
    }

    readBool(root, "tie_word_embeddings", &c.tie_word_embeddings);
    readBool(cfg, "tie_word_embeddings", &c.tie_word_embeddings);

    if (field(cfg, "bos_token_id")) |v| if (v == .integer and v.integer >= 0) {
        c.bos_token_id = try u32Of(v);
    };
    if (field(cfg, "eos_token_id")) |v| switch (v) {
        .integer => |i| {
            const id = try u32Of(.{ .integer = i });
            c.ngram_eos = id;
            c.addEos(id);
        },
        .array => |arr| for (arr.items, 0..) |item, idx| {
            const id = try u32Of(item);
            if (idx == 0) c.ngram_eos = id;
            c.addEos(id);
        },
        else => return error.InvalidConfigField,
    };
    if (field(root, "eos_token_id")) |v| switch (v) {
        .integer => |i| c.addEos(try u32Of(.{ .integer = i })),
        .array => |arr| for (arr.items) |item| c.addEos(try u32Of(item)),
        else => {},
    };

    try readU32(cfg, "hc_count", &c.hc_count);
    try readU32(cfg, "hc_lowrank", &c.hc_lowrank);
    try readU32(cfg, "ple_embed_dim", &c.ple_embed_dim);
    if (field(cfg, "ple_embed_dim") == null) c.ple_embed_dim = c.hidden_size;
    try readU32(cfg, "ple_conv_kernel_size", &c.ple_conv_kernel);
    if (field(cfg, "ple_layer_ids")) |v| {
        if (v != .array or v.array.items.len != 1 or v.array.items[0] != .integer) return error.InvalidPleLayer;
        const id = v.array.items[0].integer;
        if (id < 1 or id > @as(i64, c.num_hidden_layers)) return error.InvalidPleLayer;
        c.ple_layer_idx = @intCast(id - 1);
    }
    try readU32(cfg, "ngram_size", &c.ngram_size);
    try readU32(cfg, "heads_per_ngram", &c.heads_per_ngram);
    try readU64(cfg, "ngram_vocab_size_base", &c.ngram_vocab_base);
    try readU32(cfg, "make_ngram_vocab_size_divisible_by", &c.ngram_vocab_divisor);
    try readU64(cfg, "seed", &c.ngram_seed);
    try readU32(cfg, "split_ngram_parts", &c.split_ngram_parts);

    try readU32(cfg, "indexer_n_heads", &c.indexer_n_heads);
    try readU32(cfg, "indexer_head_dim", &c.indexer_head_dim);
    try readU32(cfg, "indexer_budget", &c.indexer_budget);
    try readU32(cfg, "indexer_compress_ratio", &c.indexer_compress_ratio);

    if (field(root, "qwen4_norm_convention")) |v| {
        if (v != .string) return error.InvalidNormConvention;
        c.norm_convention = std.meta.stringToEnum(NormConvention, v.string) orelse return error.InvalidNormConvention;
    }

    if (field(root, "hint8_quant")) |hq| {
        if (hq != .object) return error.UnsupportedHint8Config;
        const fmt_v = field(hq.object, "format") orelse return error.UnsupportedHint8Config;
        if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, "hint8")) return error.UnsupportedHint8Config;
        c.hint8.enabled = true;
        try readU32(hq.object, "block_size", &c.hint8.block_size);
        try readU32(hq.object, "hadamard", &c.hint8.hadamard);
        try readU32(hq.object, "quantized_tensors", &c.hint8.quantized_tensors);
        if (c.hint8.block_size != 256 or c.hint8.hadamard != 256) return error.UnsupportedHint8Config;
    }

    if (field(root, "hint4l_quant")) |h4q| {
        if (h4q != .object) return error.UnsupportedHint8Config;
        const emit_as_hint8 = if (field(h4q.object, "emit_as_hint8")) |v| (if (v == .bool) v.bool else return error.InvalidConfigField) else false;
        if (!emit_as_hint8) {
            try checkHint4lFormat(h4q.object, "expert_format", &hint4l_expert_formats);
            try checkHint4lFormat(h4q.object, "trunk_format", &hint4l_trunk_formats);
            c.hint8.is_hint4l_experts = if (field(h4q.object, "expert_format")) |ef|
                std.mem.startsWith(u8, ef.string, "hint4l-")
            else
                true;
        }
        c.hint8.enabled = true;
        try readU32(h4q.object, "block_size", &c.hint8.block_size);
        try readU32(h4q.object, "hadamard", &c.hint8.hadamard);
        if (c.hint8.block_size != 256 or c.hint8.hadamard != 256) return error.UnsupportedHint8Config;
    }

    if (field(root, "ple_ngram_quant")) |pq| c.ple_ngram_format = try parsePleNgramQuant(pq);
    if (field(root, "ple_ngram_table")) |pt| {
        c.ple_ngram_table = try parsePleNgramTable(pt);
        if (c.ple_ngram_format == .bf16) {
            kit.log.err("qwen4_hint8: ple_ngram_table names an external n-gram table, but the pack has no ple_ngram_quant format\n", .{});
            return error.UnsupportedPleNgramFormat;
        }
    }

    if (c.num_hidden_layers == 0 or c.num_hidden_layers > 128) return error.InvalidConfigField;
    if (c.hidden_size == 0 or c.head_dim == 0 or c.num_attention_heads == 0 or c.num_key_value_heads == 0) return error.InvalidConfigField;
    if (c.ngram_size < 2 or c.ngram_size > max_ngram_size) return error.InvalidConfigField;
    if (c.heads_per_ngram == 0 or (c.ngram_size - 1) * c.heads_per_ngram > max_heads) return error.InvalidConfigField;
    if (c.ple_ngram_format != .bf16 and
        c.ple_embed_dim != (c.ngram_size - 1) * c.heads_per_ngram * ple_table.RowFormat.hint4l_row_width)
    {
        kit.log.err("qwen4_hint8: a quantized n-gram table needs ple_embed_dim = heads x 128, got {d}\n", .{c.ple_embed_dim});
        return error.UnsupportedPleNgramFormat;
    }
}

const gpa = std.heap.c_allocator;

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

pub fn parseInto(c: *Config, dir: ?*const abi.PackDir, config_json: []const u8, stub: bool) ParseError!void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return error.InvalidConfigField;
    if (doc != .object) return error.InvalidConfigField;
    const mt = field(doc.object, "model_type") orelse return error.Unsupported;
    if (mt != .string or (!std.mem.eql(u8, mt.string, model_types[0]) and !std.mem.eql(u8, mt.string, model_types[1]))) {
        return error.Unsupported;
    }
    c.model_type = if (std.mem.eql(u8, mt.string, model_types[1])) model_types[1] else model_types[0];
    try parseJson(c, doc.object);
    c.ssm_state_f32 = gdnStateF32Enabled();
    if (stub) return;
    _ = dir;
}

/// Returns true iff `MLX_SERVE_DIAG` contains a comma-delimited `prompt-logits-dump=<val>`
/// token with a non-empty value that is neither `"0"` nor `"false"` (case-insensitive).
pub fn diagPromptLogitsDumpActive(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return false;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const tok = std.mem.trim(u8, part, " \t\r\n");
        if (!std.mem.startsWith(u8, tok, "prompt-logits-dump=")) continue;
        const val = std.mem.trim(u8, tok["prompt-logits-dump=".len..], " \t\r\n");
        if (val.len > 0 and !std.mem.eql(u8, val, "0") and !std.ascii.eqlIgnoreCase(val, "false")) {
            return true;
        }
    }
    return false;
}

pub fn facts(c: *Config) abi.Parsed {
    var p: abi.Parsed = .{ .private = c };
    p.caps = .{
        .batches_decode = true,
        .long_ctx = true,
        .moe = c.num_experts > 0,
        .prefix_cache = false,
        .prompt_last_row = true,
    };
    if (@hasField(abi.Caps, "batches_prefill")) {
        if (batchPrefillEnabled()) {
            p.caps.batches_prefill = true;
        }
    }
    const zero_mlx_cap: bool = if (@hasDecl(kit, "zeroMlxEnabled")) kit.zeroMlxEnabled() else blk_z: {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_ZERO_MLX") orelse break :blk_z false;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_z std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
    };
    const diag_prompt_dump: bool = diagPromptLogitsDumpActive(
        if (std.c.getenv("MLX_SERVE_DIAG")) |raw| std.mem.span(raw) else null,
    );
    if (@hasField(abi.Caps, "slot_state") and !diag_prompt_dump and (zero_mlx_cap or (groupKvPoolEnabled() and !c.isFullLayer(0)))) {
        // Pool-bound batched slots and ZERO-MLX `NativeSlotCache` store KV/SSM natively without
        // populating host `KVCache.entries`, so `settleNativeRound` skips them cleanly while
        // `owns_decode_state + slot_state` lets the host track per-slot `cache.step` in
        // `forward`/`settleRow`/`forwardBatched` with full concurrent batching. Gating the non-zero-MLX
        // pool path on `!c.isFullLayer(0)` guarantees every full-attention layer has `li > 0`, so
        // `attn.kvCacheLayerIdx(c, qi, li)` never collides and never writes to layer 0 (preventing
        // `KVCache.update` from double-incrementing `cache.step` on solo fallback or pool export).
        p.caps.owns_decode_state = true;
        p.caps.slot_state = true;
    }
    p.shell = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .bos = if (c.bos_token_id) |b| @intCast(b) else -1,
        .eos_count = c.num_eos_tokens,
        .act_dtype = .bf16,
        .state_dtype = if (c.ssm_state_f32) .f32 else .bf16,
        .model_type = abi.Str.of(c.model_type),
    };
    for (0..c.num_eos_tokens) |i| p.shell.eos[i] = c.eos_token_ids[i];

    p.chat = .{
        .thinking_default = .on,
        .reasoning_dialect = .think_tags,
        .effort_vocab = .qwen38,
    };
    p.cache = .{
        .ssm_state = .{
            // Under Zero-MLX (`owns_decode_state` + `NativeSlotCache`), all KV/SSM/PLE states live
            // natively inside the plugin (`EdgeForwardGuard` never calls host `cache_ops.set_state`).
            // Leaving `entries > 0` makes `mlx-serve`'s `batchedGdnReady()` see uninitialized host
            // `ssm_entries` and silently fall back to serial B=1 decode (`runSingleDecodeTick`).
            .entries = if (zero_mlx_cap and p.caps.owns_decode_state) 0 else c.num_hidden_layers,
            .dtype = if (c.ssm_state_f32) .f32 else .bf16,
            .checkpoint_bytes = c.ssmCheckpointBytes(),
        },
    };
    const df2_on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_PATH")) |raw|
        std.mem.trim(u8, std.mem.span(raw), " \t\r\n").len > 0
    else
        false;
    const draft_depth = configuredDraftDepth();
    if (df2_on or draft_depth > 0) {
        const df2_tw = configuredDflash2TreeW();
        const block_d = if (df2_on) @max(@as(u32, 7), df2_tw -| 1) else if (adaptiveEnabled()) @max(draft_depth, adaptiveMaxDepth()) else draft_depth;
        const drafts: u32 = @min(block_d, abi.max_round_tokens - 1);
        p.spec = .{
            .native_stages = 1,
            .native_block = 1 + drafts,
            .policy = if (df2_on and dflash2SampleDraftEnabled()) .{ .draft_temperature = 1.0 } else .{},
        };
    }
    return p;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: layer span is unsupported");
    const c = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
    c.* = .{};
    parseInto(c, dir, config_json.slice(), stub) catch |e| {
        gpa.destroy(c);
        return switch (e) {
            error.Unsupported => abi.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            error.OutOfMemory => abi.Verdict.refuse(.failed, "qwen4_hint8: out of memory"),
            inline else => |x| abi.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
    };
    if (!stub) env_file.loadDefaultsForPack(c.hint8.is_hint4l_experts);
    c.ssm_state_f32 = gdnStateF32Enabled();
    out.* = facts(c);
    if (!stub) generation.apply(dir, &out.shell);
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        gpa.destroy(c);
    }
    p.private = null;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "qwen4_hint8: claims HINT-marked qwen4_moe packs only; CLAIM=all claims every qwen4_moe pack by marker" {
    var d: abi.PackDir = undefined;
    _ = unsetenv("MLX_SERVE_QWEN4_CLAIM");
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_moe"), .of("{}"), &d));
    try std.testing.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe"), .of("{\"hint4l_quant\":{}}"), &d));
    try std.testing.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe"), .of("{\"hint8_quant\":{}}"), &d));
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_moe_text"), .of("{}"), &d));
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_exp"), .of("{\"hint4l_quant\":{}}"), &d));
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_CLAIM", "all", 1));
    defer _ = unsetenv("MLX_SERVE_QWEN4_CLAIM");
    try std.testing.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe"), .of("{}"), &d));
    try std.testing.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe_text"), .of("{}"), &d));
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_exp"), .of("{}"), &d));
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_CLAIM", "1", 1));
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_moe"), .of("{}"), &d));
}

test "qwen4_hint8: parses Qwen4-35B-A3B BF16 and HINT8 configs" {
    const sample =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,
        \\"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\"hint8_quant":{"format":"hint8","block_size":256,"hadamard":256,"quantized_tensors":549}}
    ;
    var c: Config = .{};
    try parseInto(&c, null, sample, true);
    try std.testing.expectEqual(@as(u32, 40), c.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 10), c.attnCacheLayerCount());
    try std.testing.expectEqual(@as(u32, 30), c.linearLayerCount());
    try std.testing.expectEqual(@as(?u32, 1), c.pleLocalLayer());
    try std.testing.expectEqual(@as(u32, 64), c.rotaryDims());
    try std.testing.expect(c.hint8.enabled);
    try std.testing.expect(!c.hint8.is_hint4l_experts);
    try std.testing.expectEqual(@as(u32, 549), c.hint8.quantized_tensors);
    try std.testing.expectEqual(NormConvention.delta, c.norm_convention);
}

test "qwen4_hint8: parses hint4l_quant metadata block" {
    const sample =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,
        \\"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4l-g16","hadamard":256,"block_size":256}}
    ;
    var c: Config = .{};
    try parseInto(&c, null, sample, true);
    try std.testing.expect(c.hint8.enabled);
    try std.testing.expect(c.hint8.is_hint4l_experts);
    try std.testing.expectEqual(@as(u32, 256), c.hint8.block_size);
    try std.testing.expectEqual(@as(u32, 256), c.hint8.hadamard);
    try std.testing.expect(facts(&c).caps.batches_decode);
}

test "qwen4_hint8: DFlash2 tree width 31, 32 and 33 advertise a native block of 31, 32 and 32" {
    const sample =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,
        \\"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4l-g16","hadamard":256,"block_size":256}}
    ;
    var c: Config = .{};
    try parseInto(&c, null, sample, true);
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_PATH", "/nonexistent/dflash2", 1));
    defer _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_PATH");
    defer _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W");
    defer _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE");
    defer _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2");
    defer _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W");
    _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2");
    _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W");
    // The width is clamped to max_round_tokens (32); the block is the root plus at most 31 drafts.
    const Case = struct { tree_w: [*:0]const u8, block: u32 };
    for ([_]Case{ .{ .tree_w = "31", .block = 31 }, .{ .tree_w = "32", .block = 32 }, .{ .tree_w = "33", .block = 32 } }) |case| {
        try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W", case.tree_w, 1));
        const p = facts(&c);
        try std.testing.expectEqual(@as(u32, 1), p.spec.native_stages);
        try std.testing.expectEqual(case.block, p.spec.native_block);
    }
    // TREE_W_DENSE widens native_block when TREE_W is enabled, and stays a no-op when TREE_W is unset or 0.
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W", "12", 1));
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE", "16", 1));
    try std.testing.expectEqual(@as(u32, 16), facts(&c).spec.native_block);
    // CHAIN2 widens native_block to CHAIN2_MAX_W (default 15, clamped 9..16) when TREE_W is enabled.
    _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE");
    try std.testing.expectEqual(@as(u32, 12), facts(&c).spec.native_block);
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2", "1", 1));
    try std.testing.expectEqual(@as(u32, 15), facts(&c).spec.native_block);
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W", "16", 1));
    try std.testing.expectEqual(@as(u32, 16), facts(&c).spec.native_block);
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W", "24", 1));
    try std.testing.expectEqual(@as(u32, 16), facts(&c).spec.native_block);
    _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2");
    _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W");
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W", "0", 1));
    try std.testing.expectEqual(@as(u32, 8), facts(&c).spec.native_block);
    _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W");
    try std.testing.expectEqual(@as(u32, 8), facts(&c).spec.native_block);
}

test "qwen4_hint8: ple_ngram_quant selects the HINT4L or HINT4XL n-gram table and refuses by name any other table format" {
    const head =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ple_embed_dim":
    ;
    const mid =
        \\,"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4l-g16","hadamard":256,"block_size":256}
    ;
    const sha = ple_table.RowFormat.hint4l_g16_b128f.lutSha256Hex();
    // The digest of the 256 table bytes, as TurboNAX's quantizer records it (hashlib.sha256(HINT4_LUT_G16.tobytes())).
    try std.testing.expectEqualStrings("3f7de03b14fdf445f776b71b0ffc23caf3621a2196819e2cd412223abfe91444", &sha);
    // The M8 table's 4,096 bytes: g16-m8-v1 (TurboNAX docs/formats/hint4.md, src/hint4l/lut_g16_m8_v1.npy).
    const sha_m8 = ple_table.RowFormat.hint4xl_g16m8_b128f.lutSha256Hex();
    try std.testing.expectEqualStrings("5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc", &sha_m8);
    const Case = struct { dim: []const u8, marker: []const u8, want: ParseError!ple_table.RowFormat };
    const good_xl = "{\"format\":\"L4G16M8-B128F\",\"row_width\":128,\"row_bytes\":76,\"lut\":\"HINT4_LUT_G16_M8\",\"rotation\":\"none\",\"lut_sha256\":\"5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc\",\"rounding\":\"gptq\"}";
    const good = "{\"format\":\"L4G16-B128F\",\"row_width\":128,\"row_bytes\":72,\"lut\":\"HINT4_LUT_G16\",\"rotation\":\"none\",\"lut_sha256\":\"3f7de03b14fdf445f776b71b0ffc23caf3621a2196819e2cd412223abfe91444\",\"rounding\":\"gptq\"}";
    const cases = [_]Case{
        .{ .dim = "2048", .marker = "", .want = .bf16 },
        .{ .dim = "2048", .marker = good, .want = .hint4l_g16_b128f },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16-H256-B256F\",\"row_width\":128,\"row_bytes\":72,\"lut\":\"HINT4_LUT_G16\",\"rotation\":\"none\",\"lut_sha256\":\"3f7de03b14fdf445f776b71b0ffc23caf3621a2196819e2cd412223abfe91444\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16-B128F\",\"row_width\":128,\"row_bytes\":72,\"lut\":\"HINT4_LUT_G16\",\"rotation\":\"h128\",\"lut_sha256\":\"3f7de03b14fdf445f776b71b0ffc23caf3621a2196819e2cd412223abfe91444\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16-B128F\",\"row_width\":128,\"row_bytes\":70,\"lut\":\"HINT4_LUT_G16\",\"rotation\":\"none\",\"lut_sha256\":\"3f7de03b14fdf445f776b71b0ffc23caf3621a2196819e2cd412223abfe91444\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16-B128F\",\"row_width\":128,\"row_bytes\":72,\"lut\":\"HINT4_LUT_G16\",\"rotation\":\"none\",\"lut_sha256\":\"00\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16-B128F\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "7", .want = error.InvalidConfigField },
        // 16 heads x 128 values must be the embedding width.
        .{ .dim = "1024", .marker = good, .want = error.UnsupportedPleNgramFormat },
        // HINT4XL: its own table name, row size and table digest, and none of HINT4L's.
        .{ .dim = "2048", .marker = good_xl, .want = .hint4xl_g16m8_b128f },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16M8-B128F\",\"row_width\":128,\"row_bytes\":76,\"lut\":\"HINT4_LUT_G16\",\"rotation\":\"none\",\"lut_sha256\":\"5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16M8-B128F\",\"row_width\":128,\"row_bytes\":72,\"lut\":\"HINT4_LUT_G16_M8\",\"rotation\":\"none\",\"lut_sha256\":\"5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "2048", .marker = "{\"format\":\"L4G16M8-B128F\",\"row_width\":128,\"row_bytes\":76,\"lut\":\"HINT4_LUT_G16_M8\",\"rotation\":\"none\",\"lut_sha256\":\"3f7de03b14fdf445f776b71b0ffc23caf3621a2196819e2cd412223abfe91444\"}", .want = error.UnsupportedPleNgramFormat },
        .{ .dim = "1024", .marker = good_xl, .want = error.UnsupportedPleNgramFormat },
    };
    for (cases) |k| {
        const json = try std.mem.concat(std.testing.allocator, u8, &.{ head, k.dim, mid, if (k.marker.len > 0) ",\"ple_ngram_quant\":" else "", k.marker, "}" });
        defer std.testing.allocator.free(json);
        var c: Config = .{};
        if (k.want) |fmt| {
            try parseInto(&c, null, json, true);
            try std.testing.expectEqual(fmt, c.ple_ngram_format);
        } else |err| {
            try std.testing.expectError(err, parseInto(&c, null, json, true));
        }
    }
}

test "qwen4_hint8: ple_ngram_table names the table's repo, directory and digest, bounded, and needs a quantized table format" {
    const head =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ple_embed_dim":2048,
        \\"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4l-g16","hadamard":256,"block_size":256}
    ;
    const quant = ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F\",\"row_width\":128,\"row_bytes\":76,\"lut\":\"HINT4_LUT_G16_M8\",\"rotation\":\"none\",\"lut_sha256\":\"5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc\"}";
    const Case = struct { quant: []const u8, table: []const u8, want: ?ParseError };
    const cases = [_]Case{
        .{ .quant = quant, .table = "{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL\",\"dir\":\"Qwen4-35B-A3B-NGRAM-HINT4XL\",\"sha256\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f\"}", .want = null },
        .{ .quant = quant, .table = "{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL\",\"dir\":\"..\",\"sha256\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f\"}", .want = error.InvalidConfigField },
        .{ .quant = quant, .table = "{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL\",\"dir\":\"a/b\",\"sha256\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f\"}", .want = error.InvalidConfigField },
        .{ .quant = quant, .table = "{\"repo\":\"Opensource WTF\",\"dir\":\"t\",\"sha256\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f\"}", .want = error.InvalidConfigField },
        .{ .quant = quant, .table = "{\"repo\":\"r\",\"dir\":\"t\",\"sha256\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1\"}", .want = error.InvalidConfigField },
        .{ .quant = quant, .table = "{\"repo\":\"r\",\"dir\":\"t\",\"sha256\":\"1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F1F\"}", .want = error.InvalidConfigField },
        .{ .quant = quant, .table = "{\"repo\":\"r\",\"dir\":\"t\"}", .want = error.InvalidConfigField },
        // An external table is a quantized table: without ple_ngram_quant the pack is refused by name.
        .{ .quant = "", .table = "{\"repo\":\"r\",\"dir\":\"t\",\"sha256\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f\"}", .want = error.UnsupportedPleNgramFormat },
    };
    for (cases) |k| {
        const json = try std.mem.concat(std.testing.allocator, u8, &.{ head, k.quant, ",\"ple_ngram_table\":", k.table, "}" });
        defer std.testing.allocator.free(json);
        var c: Config = .{};
        if (k.want) |err| {
            try std.testing.expectError(err, parseInto(&c, null, json, true));
        } else {
            try parseInto(&c, null, json, true);
            try std.testing.expect(c.ple_ngram_table.present);
            try std.testing.expectEqual(ple_table.RowFormat.hint4xl_g16m8_b128f, c.ple_ngram_format);
            try std.testing.expectEqualStrings("OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL", c.ple_ngram_table.repo());
            try std.testing.expectEqualStrings("Qwen4-35B-A3B-NGRAM-HINT4XL", c.ple_ngram_table.dir());
            try std.testing.expectEqualStrings("1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f", &c.ple_ngram_table.sha256);
        }
    }
    // A pack without the block keeps its table in the pack.
    const plain = try std.mem.concat(std.testing.allocator, u8, &.{ head, quant, "}" });
    defer std.testing.allocator.free(plain);
    var c: Config = .{};
    try parseInto(&c, null, plain, true);
    try std.testing.expect(!c.ple_ngram_table.present);
}

test "qwen4_hint8: hint4l_quant refuses by name an expert or trunk format the loader would decode wrongly" {
    const head =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,
        \\"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},"hint4l_quant":
    ;
    const Case = struct { quant: []const u8, err: ?ParseError, is_hint4l: bool = false };
    const cases = [_]Case{
        // The marker of the round-to-nearest build of Qwen4-35B-A3B-HINT4L, and the other forms the loader decodes.
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16\",\"emit_as_hint8\":false,\"hadamard\":256,\"block_size\":256}}", .err = null, .is_hint4l = true },
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16-m8\",\"hadamard\":256,\"block_size\":256}}", .err = null, .is_hint4l = true },
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g32\"}}", .err = null, .is_hint4l = true },
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint8\"}}", .err = null, .is_hint4l = false },
        // Selectors the shape check accepts but the loader decodes another way, and a HINT4 trunk.
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16-m6\"}}", .err = error.UnsupportedHint4lFormat },
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16b\"}}", .err = error.UnsupportedHint4lFormat },
        .{ .quant = "{\"trunk_format\":\"hint4l-g16\",\"expert_format\":\"hint4l-g16\"}}", .err = error.UnsupportedHint4lFormat },
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":7}}", .err = error.InvalidConfigField },
        // Everything stored as HINT8: the rounded format does not matter.
        .{ .quant = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16-m6\",\"emit_as_hint8\":true}}", .err = null },
    };
    for (cases) |k| {
        const json = try std.mem.concat(std.testing.allocator, u8, &.{ head, k.quant });
        defer std.testing.allocator.free(json);
        var c: Config = .{};
        if (k.err) |want| {
            try std.testing.expectError(want, parseInto(&c, null, json, true));
        } else {
            try parseInto(&c, null, json, true);
            try std.testing.expect(c.hint8.enabled);
            try std.testing.expectEqual(k.is_hint4l, c.hint8.is_hint4l_experts);
        }
    }
}

test "qwen4_hint8: MLX_SERVE_GDN_STATE_F32 and MLX_SERVE_QWEN4_BATCH_PREFILL defaults and toggles" {
    const sample =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,
        \\"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"max_position_embeddings":1048576,"bos_token_id":248044,"eos_token_id":248044,
        \\"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\"hint8_quant":{"format":"hint8","block_size":256,"hadamard":256,"quantized_tensors":549}}
    ;
    const prev_zero = if (@hasDecl(kit, "setZeroMlxOverrideForTest")) kit.setZeroMlxOverrideForTest(1) else @as(u8, 0);
    defer if (@hasDecl(kit, "setZeroMlxOverrideForTest")) {
        _ = kit.setZeroMlxOverrideForTest(prev_zero);
    };
    _ = unsetenv("MLX_SERVE_GDN_STATE_F32");
    _ = unsetenv("MLX_SERVE_QWEN4_BATCH_PREFILL");
    _ = unsetenv("MLX_SERVE_QWEN4_GROUP_KV_POOL");
    defer _ = unsetenv("MLX_SERVE_GDN_STATE_F32");
    defer _ = unsetenv("MLX_SERVE_QWEN4_BATCH_PREFILL");
    defer _ = unsetenv("MLX_SERVE_QWEN4_GROUP_KV_POOL");

    // Defaults: FP32 GDN SSM state ON, batched prefill OFF, group KV pool OFF.
    var c: Config = .{};
    try std.testing.expect(c.ssm_state_f32);
    try std.testing.expect(gdnStateF32Enabled());
    try std.testing.expect(!batchPrefillEnabled());
    try std.testing.expect(!groupKvPoolEnabled());
    try parseInto(&c, null, sample, true);
    try std.testing.expect(c.ssm_state_f32);
    const p_def = facts(&c);
    try std.testing.expect(p_def.shell.state_dtype == .f32);
    try std.testing.expect(p_def.cache.ssm_state.dtype == .f32);
    try std.testing.expect(!p_def.caps.owns_decode_state);
    if (@hasField(abi.Caps, "slot_state")) {
        try std.testing.expect(!p_def.caps.slot_state);
    }
    if (@hasField(abi.Caps, "batches_prefill")) {
        try std.testing.expect(!p_def.caps.batches_prefill);
    }

    // Opt-in BF16 GDN state ("0" and "false") halves SSM state bytes.
    for ([_][*:0]const u8{ "0", "false" }) |v_off| {
        try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_GDN_STATE_F32", v_off, 1));
        try std.testing.expect(!gdnStateF32Enabled());
        var c_bf: Config = .{};
        try parseInto(&c_bf, null, sample, true);
        try std.testing.expect(!c_bf.ssm_state_f32);
        const p_bf = facts(&c_bf);
        try std.testing.expect(p_bf.shell.state_dtype == .bf16);
        try std.testing.expect(p_bf.cache.ssm_state.dtype == .bf16);
        try std.testing.expect(p_bf.cache.ssm_state.checkpoint_bytes < p_def.cache.ssm_state.checkpoint_bytes);
    }
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_GDN_STATE_F32", "1", 1));
    try std.testing.expect(gdnStateF32Enabled());

    // Opt-in batched prefill gate.
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_BATCH_PREFILL", "1", 1));
    try std.testing.expect(batchPrefillEnabled());
    const p_bp = facts(&c);
    if (@hasField(abi.Caps, "batches_prefill")) {
        try std.testing.expect(p_bp.caps.batches_prefill);
    }

    // Opt-in GroupKvPool sets owns_decode_state + slot_state (when supported by kit ABI and layer 0 is not full-attention).
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_GROUP_KV_POOL", "1", 1));
    try std.testing.expect(groupKvPoolEnabled());
    const p_kvp = facts(&c);
    if (@hasField(abi.Caps, "slot_state")) {
        try std.testing.expect(p_kvp.caps.owns_decode_state);
        try std.testing.expect(p_kvp.caps.slot_state);
    }
    var c_full0 = c;
    c_full0.full_attention_interval = 1;
    c_full0.has_explicit_layer_types = false;
    try std.testing.expect(c_full0.isFullLayer(0));
    const p_full0 = facts(&c_full0);
    if (@hasField(abi.Caps, "slot_state")) {
        try std.testing.expect(!p_full0.caps.owns_decode_state);
        try std.testing.expect(!p_full0.caps.slot_state);
    }

    // Diagnostic prompt-logits-dump disables owns_decode_state/slot_state only when active with a non-empty, non-zero value.
    _ = unsetenv("MLX_SERVE_DIAG");
    defer _ = unsetenv("MLX_SERVE_DIAG");
    try std.testing.expect(!diagPromptLogitsDumpActive(null));
    try std.testing.expect(!diagPromptLogitsDumpActive(""));
    try std.testing.expect(!diagPromptLogitsDumpActive("prompt-logits-dump"));
    try std.testing.expect(!diagPromptLogitsDumpActive("prompt-logits-dump="));
    try std.testing.expect(!diagPromptLogitsDumpActive("prompt-logits-dump=0"));
    try std.testing.expect(!diagPromptLogitsDumpActive("prompt-logits-dump=FALSE"));
    try std.testing.expect(!diagPromptLogitsDumpActive("foo-prompt-logits-dump=/tmp/d.bin"));
    try std.testing.expect(diagPromptLogitsDumpActive("prompt-logits-dump=/tmp/d.bin"));
    try std.testing.expect(diagPromptLogitsDumpActive("foo, prompt-logits-dump=/tmp/d.bin ,bar"));
    try std.testing.expect(diagPromptLogitsDumpActive("prompt-logits-dump=0,prompt-logits-dump=/tmp/d.bin"));

    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_DIAG", "prompt-logits-dump=0", 1));
    const p_diag_off = facts(&c);
    if (@hasField(abi.Caps, "slot_state")) {
        try std.testing.expect(p_diag_off.caps.owns_decode_state);
        try std.testing.expect(p_diag_off.caps.slot_state);
    }
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_DIAG", "foo,prompt-logits-dump=/tmp/d.bin", 1));
    const p_diag_on = facts(&c);
    if (@hasField(abi.Caps, "slot_state")) {
        try std.testing.expect(!p_diag_on.caps.owns_decode_state);
        try std.testing.expect(!p_diag_on.caps.slot_state);
    }

    // Zero-MLX owns all KV/SSM/PLE state natively and must advertise `ssm_state.entries = 0` so
    // `mlx-serve`'s `batchedGdnReady()` does not fall back to serial B=1 decode, and defaults
    // `groupKvPoolEnabled()` to true.
    _ = unsetenv("MLX_SERVE_DIAG");
    _ = unsetenv("MLX_SERVE_QWEN4_GROUP_KV_POOL");
    try std.testing.expectEqual(@as(c_int, 0), setenv("MLX_SERVE_QWEN4_ZERO_MLX", "1", 1));
    defer _ = unsetenv("MLX_SERVE_QWEN4_ZERO_MLX");
    if (@hasDecl(kit, "setZeroMlxOverrideForTest")) {
        _ = kit.setZeroMlxOverrideForTest(0);
    }
    if (@hasField(abi.Caps, "slot_state")) {
        const has_qs = if (@hasDecl(kit, "has_quicksilver")) kit.has_quicksilver else true;
        if (has_qs) {
            const p_z = facts(&c);
            try std.testing.expect(groupKvPoolEnabled());
            try std.testing.expect(p_z.caps.owns_decode_state);
            try std.testing.expect(p_z.caps.slot_state);
            try std.testing.expectEqual(@as(u32, 0), p_z.cache.ssm_state.entries);
        }
    }
}
