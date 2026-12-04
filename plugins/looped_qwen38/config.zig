//! Looped Qwen3.8 (`LoopedQwen38` v3) outside plugin claim, config parser, and hybrid GDN+GQA cache layout.
//! MLX-free (discovery runs `claims` and `parse` with no GPU device).
//!
//! Claims:
//! - `.by_type` on `"looped_qwen38"` (used by `mlx-serve plugin check` and explicit packs).
//! - `.by_marker` on `"qwen3_5"` / `"qwen3_5_text"` ONLY when `loop_adapter.safetensors` or `"looped_qwen"` is present,
//!   leaving standard un-looped Qwen3.5 / 3.6 / 3.8 packs untouched on `mlx-serve`'s built-in `qwen3_5` plugin.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const common = kit.abi.common;

pub const model_types = [_][]const u8{ "looped_qwen38" };

pub fn claims(model_type: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) common.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, "looped_qwen38")) return .by_type;
    if (std.mem.eql(u8, mt, "qwen3_5") or std.mem.eql(u8, mt, "qwen3_5_text") or std.mem.eql(u8, mt, "prism_hadamard_qwen35")) {
        if (dir.has("loop_adapter.safetensors") or std.mem.indexOf(u8, config_json.slice(), "\"looped_qwen\"") != null) {
            return .by_marker;
        }
    }
    return .no;
}

pub const LoopConfig = struct {
    num_passes: u32 = 2,
    core_start: u32 = 24,
    core_end: u32 = 40,
    coda_lora_layers: u32 = 12,
    lora_alpha: f32 = 32.0,
    mtp_pre_norm: bool = true,
    loop_cd_omega: f32 = 0.0,
    /// 1-indexed reference pass (1..num_passes-1; 1 = m_0, num_passes-1 = m_{T-2}).
    loop_cd_ref_pass: u32 = 1,
    loop_cd_rms_match: bool = true,
};

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    partial_rotary_factor: f32 = 1.0,
    max_position_embeddings: u32 = 0,
    query_pre_attn_scalar: u32,
    tie_word_embeddings: bool = false,
    full_attention_interval: u32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    linear_key_head_dim: u32,
    linear_value_head_dim: u32,
    linear_conv_kernel_dim: u32,
    quant: abi.Quant = .{},
    loop: LoopConfig = .{},
    hadamard_block: u32 = 0,
    has_mtp: bool = false,
    inv_freq: []f64 = &.{},
    cache_ns: []const u8 = "",

    /// Physical trunk layer `i` is a GatedDeltaNet layer (every `full_attention_interval`-th is full attention).
    pub fn linear(c: *const Config, i: u32) bool {
        return (i + 1) % c.full_attention_interval != 0;
    }

    /// Maps logical cache slot `slot` (0..cacheLayers()-1) back to physical trunk layer `0..num_hidden_layers-1`.
    pub fn physLayer(c: *const Config, slot: u32) u32 {
        const lp = c.loop;
        if (slot < lp.core_start) return slot;
        const core_len = lp.core_end - lp.core_start;
        const core_span = lp.num_passes * core_len;
        if (slot < lp.core_start + core_span) {
            return lp.core_start + (slot - lp.core_start) % core_len;
        }
        return lp.core_end + (slot - lp.core_start - core_span);
    }

    pub fn linearSlot(c: *const Config, slot: u32) bool {
        return c.linear(c.physLayer(slot));
    }

    /// Total logical KV / GDN cache slots across prelude + T * core + coda.
    pub fn cacheLayers(c: *const Config) u32 {
        const lp = c.loop;
        const core_len = lp.core_end - lp.core_start;
        return lp.core_start + lp.num_passes * core_len + (c.num_hidden_layers - lp.core_end);
    }

    pub fn ropeDims(c: *const Config) u32 {
        return @intFromFloat(@as(f32, @floatFromInt(c.head_dim)) * c.partial_rotary_factor);
    }

    pub fn formatLayoutNamespace(c: *const Config, a: std.mem.Allocator) ![]const u8 {
        const lp = c.loop;
        if (lp.loop_cd_omega != 0.0 and lp.num_passes >= 2) {
            return std.fmt.allocPrint(a, "looped-qwen38-t{d}-cd-r{d}-w{d:.4}-rms{d}", .{
                lp.num_passes,
                lp.loop_cd_ref_pass,
                lp.loop_cd_omega,
                @intFromBool(lp.loop_cd_rms_match),
            });
        }
        return std.fmt.allocPrint(a, "looped-qwen38-t{d}", .{lp.num_passes});
    }
};

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "looped_qwen38: " ++ why);
}

fn failed(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.failed, "looped_qwen38: " ++ why);
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn int(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    if (x != .integer) return null;
    return std.math.cast(u32, x.integer);
}

fn float(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

fn boolean(v: ?std.json.Value) ?bool {
    const x = v orelse return null;
    return if (x == .bool) x.bool else null;
}

fn ropeTheta(cfg: std.json.ObjectMap) ?f64 {
    var theta = float(field(cfg, "rope_theta"));
    if (field(cfg, "rope_parameters")) |rp| if (rp == .object) if (float(field(rp.object, "rope_theta"))) |t| {
        theta = t;
    };
    return theta;
}

fn partialRotary(cfg: std.json.ObjectMap) ?f64 {
    var p: f64 = 1.0;
    if (field(cfg, "partial_rotary_factor")) |v| {
        p = float(v) orelse return null;
    }
    if (field(cfg, "rope_parameters")) |rp| if (rp == .object) if (field(rp.object, "partial_rotary_factor")) |v| {
        p = float(v) orelse return null;
    };
    return p;
}

fn quantMode(name: []const u8) ?abi.QuantMode {
    inline for (.{ .affine, .nvfp4, .mxfp4, .mxfp8 }) |m| if (std.mem.eql(u8, name, @tagName(m))) return m;
    return null;
}

fn quantizationOf(root: std.json.ObjectMap) ?abi.Quant {
    const q = field(root, "quantization") orelse field(root, "quantization_config") orelse return .{};
    if (q != .object) return null;
    if (field(q.object, "quant_method") != null) return null;
    var out: abi.Quant = .{
        .bits = std.math.cast(u8, int(field(q.object, "bits")) orelse 0) orelse return null,
        .group_size = 64,
        .mode = .affine,
    };
    if (field(q.object, "group_size")) |g| out.group_size = int(g) orelse return null;
    if (field(q.object, "mode")) |m| {
        if (m != .string) return null;
        out.mode = quantMode(m.string) orelse return null;
    }
    if (out.bits == 0) return .{};
    switch (out.mode) {
        .affine => {
            switch (out.bits) {
                2, 3, 4, 5, 6, 8 => {},
                else => return null,
            }
            if (out.group_size != 32 and out.group_size != 64 and out.group_size != 128) return null;
        },
        .nvfp4 => if (out.bits != 4 or out.group_size != 16) return null,
        .mxfp4 => if (out.bits != 4 or out.group_size != 32) return null,
        .mxfp8 => if (out.bits != 8 or out.group_size != 32) return null,
        else => return null,
    }
    return out;
}

fn readEnvPasses() ?u32 {
    inline for (.{ "LOOPED_QWEN38_NUM_PASSES", "LOOPED_QWEN_NUM_PASSES" }) |name| {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (s.len > 0) {
                if (std.fmt.parseInt(u32, s, 10) catch null) |v| {
                    if (v >= 1 and v <= 8) return v;
                }
            }
        }
    }
    return null;
}

fn readEnvCdOmega() ?f32 {
    inline for (.{ "LOOPED_QWEN38_CD_OMEGA", "LOOPED_QWEN_CD_OMEGA" }) |name| {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (s.len > 0) {
                if (std.fmt.parseFloat(f32, s) catch null) |v| {
                    if (std.math.isFinite(v) and v >= 0.0) return v;
                }
            }
        }
    }
    return null;
}

fn readEnvCdRefFirst() ?bool {
    inline for (.{ "LOOPED_QWEN38_CD_REF", "LOOPED_QWEN_CD_REF" }) |name| {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "first") or std.mem.eql(u8, s, "0")) return true;
            if (std.mem.eql(u8, s, "prev") or std.mem.eql(u8, s, "penult")) return false;
        }
    }
    return null;
}

fn parseLoop(root: std.json.ObjectMap, cfg: std.json.ObjectMap, n_layers: u32) ?LoopConfig {
    var lp: LoopConfig = .{
        .num_passes = 2,
        .core_start = if (n_layers >= 64) 24 else n_layers / 4,
        .core_end = if (n_layers >= 64) 40 else (3 * n_layers) / 4,
        .coda_lora_layers = if (n_layers >= 64) 12 else n_layers - ((3 * n_layers) / 4),
        .lora_alpha = 32.0,
        .mtp_pre_norm = true,
    };
    var has_explicit_omega = false;
    var ref_first = false;
    var explicit_ref_pass: ?u32 = null;
    const lobj_val = field(root, "looped_qwen") orelse field(cfg, "looped_qwen");
    if (lobj_val) |lv| {
        if (lv != .object) return null;
        const lo = lv.object;
        if (field(lo, "num_passes")) |v| lp.num_passes = int(v) orelse return null;
        if (field(lo, "core_start")) |v| lp.core_start = int(v) orelse return null;
        if (field(lo, "core_end")) |v| lp.core_end = int(v) orelse return null;
        if (field(lo, "coda_lora_layers")) |v| lp.coda_lora_layers = int(v) orelse return null;
        if (field(lo, "lora_alpha")) |v| {
            const f: f32 = @floatCast(float(v) orelse return null);
            if (!std.math.isFinite(f) or f < 0.0) return null;
            lp.lora_alpha = f;
        }
        if (field(lo, "mtp_pre_norm")) |v| lp.mtp_pre_norm = boolean(v) orelse return null;
        if (field(lo, "loop_cd_omega")) |v| {
            const f: f32 = @floatCast(float(v) orelse return null);
            if (!std.math.isFinite(f) or f < 0.0) return null;
            lp.loop_cd_omega = f;
            has_explicit_omega = true;
        }
        if (field(lo, "loop_cd_ref")) |rv| {
            if (rv != .string) return null;
            if (std.mem.eql(u8, rv.string, "first")) {
                ref_first = true;
            } else if (std.mem.eql(u8, rv.string, "prev")) {
                ref_first = false;
            } else return null;
        }
        if (field(lo, "loop_cd_ref_pass")) |v| explicit_ref_pass = int(v) orelse return null;
        if (field(lo, "loop_cd_rms_match")) |v| lp.loop_cd_rms_match = boolean(v) orelse return null;
    }
    if (readEnvPasses()) |override_t| lp.num_passes = override_t;
    if (!has_explicit_omega) {
        lp.loop_cd_omega = if (lp.num_passes >= 3) 0.15 else 0.0;
    }
    if (readEnvCdOmega()) |om| lp.loop_cd_omega = om;
    if (readEnvCdRefFirst()) |rf| {
        ref_first = rf;
        explicit_ref_pass = null;
    }
    if (lp.num_passes == 0 or lp.num_passes > 8) return null;
    if (lp.core_end <= lp.core_start or lp.core_end > n_layers) return null;
    if (lp.num_passes <= 1) {
        lp.loop_cd_omega = 0.0;
        lp.loop_cd_ref_pass = 1;
    } else if (explicit_ref_pass) |rp| {
        if (rp == 0 or rp >= lp.num_passes) return null;
        lp.loop_cd_ref_pass = rp;
    } else {
        lp.loop_cd_ref_pass = if (ref_first) 1 else lp.num_passes - 1;
    }
    return lp;
}

const LoopCdSettingsError = error{
    InvalidLoopCd,
    UnsupportedMode,
    NeedsTwoPasses,
    RefPassOutOfRange,
};

/// Applies per-model `loopcd` from `~/.mlx-serve/model-settings.json` (`settings_json`), matching
/// mlx-serve's inkling2 contract: `"off"|"hidden"`, or `{"mode", "omega", "ref_pass", "rms_match"}`.
/// Unknown keys/modes or out-of-range values return an error so `parse` refuses the load by name.
fn applySettingsLoopCd(a: std.mem.Allocator, settings_json: []const u8, lp: *LoopConfig) LoopCdSettingsError!void {
    if (settings_json.len == 0) return;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, settings_json, .{}) catch return error.InvalidLoopCd;
    if (doc != .object) return error.InvalidLoopCd;
    const v = doc.object.get("loopcd") orelse return;

    const Mode = enum { off, hidden };
    var mode: Mode = .off;
    var omega: f32 = 0.15;
    var ref_pass: ?u32 = null;
    var rms_match: bool = lp.loop_cd_rms_match;
    var tuned = false;

    const parseMode = struct {
        fn f(s: []const u8) LoopCdSettingsError!Mode {
            if (std.mem.eql(u8, s, "off")) return .off;
            if (std.mem.eql(u8, s, "hidden")) return .hidden;
            if (std.mem.eql(u8, s, "logits") or std.mem.eql(u8, s, "adaptive")) return error.UnsupportedMode;
            return error.InvalidLoopCd;
        }
    }.f;

    switch (v) {
        .string => |s| mode = try parseMode(s),
        .object => |o| {
            var it = o.iterator();
            while (it.next()) |kv| {
                const k = kv.key_ptr.*;
                const x = kv.value_ptr.*;
                if (std.mem.eql(u8, k, "mode")) {
                    if (x != .string) return error.InvalidLoopCd;
                    mode = try parseMode(x.string);
                } else if (std.mem.eql(u8, k, "omega")) {
                    const f: f32 = @floatCast(float(x) orelse return error.InvalidLoopCd);
                    if (!std.math.isFinite(f) or f < 0) return error.InvalidLoopCd;
                    omega = f;
                    tuned = true;
                } else if (std.mem.eql(u8, k, "ref_pass")) {
                    const rp = int(x) orelse return error.InvalidLoopCd;
                    if (rp == 0) return error.InvalidLoopCd;
                    ref_pass = rp;
                    tuned = true;
                } else if (std.mem.eql(u8, k, "rms_match")) {
                    rms_match = boolean(x) orelse return error.InvalidLoopCd;
                    tuned = true;
                } else return error.InvalidLoopCd;
            }
        },
        else => return error.InvalidLoopCd,
    }

    if (mode == .off) {
        if (tuned) return error.InvalidLoopCd;
        lp.loop_cd_omega = 0.0;
        return;
    }

    if (lp.num_passes < 2) return error.NeedsTwoPasses;
    const rp = ref_pass orelse (lp.num_passes - 1);
    if (rp == 0 or rp >= lp.num_passes) return error.RefPassOutOfRange;
    lp.loop_cd_omega = omega;
    lp.loop_cd_ref_pass = rp;
    lp.loop_cd_rms_match = rms_match;
}

fn checkpointBytes(c: *const Config) u64 {
    var linear_slots: u64 = 0;
    const total = c.cacheLayers();
    for (0..total) |i| {
        if (c.linearSlot(@intCast(i))) linear_slots += 1;
    }
    const state: u64 = @as(u64, c.linear_num_value_heads) * c.linear_value_head_dim * c.linear_key_head_dim * 2;
    const conv_dim: u64 = 2 * @as(u64, c.linear_num_key_heads) * c.linear_key_head_dim + @as(u64, c.linear_num_value_heads) * c.linear_value_head_dim;
    return linear_slots * (state + (c.linear_conv_kernel_dim - 1) * conv_dim * 2);
}

fn parseHadamardBlock(root: std.json.ObjectMap) ?u32 {
    if (field(root, "looped_qwen")) |lv| if (lv == .object) {
        if (field(lv.object, "hadamard_block")) |hb| {
            const b = int(hb) orelse return null;
            if (b != 0 and (b < 16 or !std.math.isPowerOfTwo(b))) return null;
            return b;
        }
    };
    if (field(root, "modules")) |mv| {
        if (mv != .array) return null;
        var seen: u32 = 0;
        for (mv.array.items) |item| {
            if (item != .object) continue;
            if (field(item.object, "block")) |bv| {
                const b = int(bv) orelse return null;
                if (b > 0) {
                    if (b < 16 or !std.math.isPowerOfTwo(b)) return null;
                    if (seen != 0 and seen != b) return null;
                    seen = b;
                }
            }
        }
        return seen;
    }
    return 0;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    if (span != null) return unsupported("no layer span");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed_val = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return failed("config.json does not parse");
    if (parsed_val != .object) return failed("config.json is not an object");
    const root = parsed_val.object;
    const mt_val = field(root, "model_type") orelse return unsupported("missing model_type");
    if (mt_val != .string) return unsupported("invalid model_type");
    const mt = mt_val.string;
    const is_own_type = std.mem.eql(u8, mt, "looped_qwen38");
    const is_qwen35 = std.mem.eql(u8, mt, "qwen3_5") or std.mem.eql(u8, mt, "qwen3_5_text");
    const is_prism = std.mem.eql(u8, mt, "prism_hadamard_qwen35");
    if (!is_own_type and !is_qwen35 and !is_prism) return unsupported("unsupported model_type");

    const cfg = if (field(root, "text_config")) |tc| (if (tc == .object) tc.object else return failed("bad text_config")) else root;
    if (!is_own_type and !dir.has("loop_adapter.safetensors") and field(root, "looped_qwen") == null and field(cfg, "looped_qwen") == null) {
        return unsupported("not a looped_qwen pack");
    }
    if (field(cfg, "num_experts")) |e| if ((int(e) orelse 0) > 0) return unsupported("MoE not supported by looped_qwen38");

    var c: Config = .{
        .vocab_size = int(field(cfg, "vocab_size")) orelse return failed("vocab_size"),
        .hidden_size = int(field(cfg, "hidden_size")) orelse return failed("hidden_size"),
        .intermediate_size = int(field(cfg, "intermediate_size")) orelse return failed("intermediate_size"),
        .num_hidden_layers = int(field(cfg, "num_hidden_layers")) orelse return failed("num_hidden_layers"),
        .num_attention_heads = int(field(cfg, "num_attention_heads")) orelse return failed("num_attention_heads"),
        .num_key_value_heads = int(field(cfg, "num_key_value_heads")) orelse return failed("num_key_value_heads"),
        .head_dim = int(field(cfg, "head_dim")) orelse return failed("head_dim"),
        .rms_norm_eps = @floatCast(float(field(cfg, "rms_norm_eps")) orelse 1e-6),
        .rope_theta = @floatCast(ropeTheta(cfg) orelse 10000000.0),
        .query_pre_attn_scalar = 0,
        .full_attention_interval = int(field(cfg, "full_attention_interval")) orelse 4,
        .linear_num_key_heads = int(field(cfg, "linear_num_key_heads")) orelse return failed("linear_num_key_heads"),
        .linear_num_value_heads = int(field(cfg, "linear_num_value_heads")) orelse return failed("linear_num_value_heads"),
        .linear_key_head_dim = int(field(cfg, "linear_key_head_dim")) orelse return failed("linear_key_head_dim"),
        .linear_value_head_dim = int(field(cfg, "linear_value_head_dim")) orelse return failed("linear_value_head_dim"),
        .linear_conv_kernel_dim = int(field(cfg, "linear_conv_kernel_dim")) orelse 4,
    };
    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.intermediate_size == 0 or c.num_hidden_layers < 2 or c.num_hidden_layers > 256 or
        c.num_attention_heads == 0 or c.num_key_value_heads == 0 or c.num_attention_heads % c.num_key_value_heads != 0 or
        c.head_dim == 0 or c.head_dim % 2 != 0 or c.head_dim > 512 or c.full_attention_interval == 0 or
        c.linear_num_key_heads == 0 or c.linear_num_key_heads > 256 or
        c.linear_num_value_heads == 0 or c.linear_num_value_heads > 256 or
        c.linear_num_value_heads % c.linear_num_key_heads != 0 or
        c.linear_key_head_dim == 0 or c.linear_key_head_dim > 512 or
        c.linear_value_head_dim == 0 or c.linear_value_head_dim > 512 or
        c.linear_conv_kernel_dim < 2 or c.linear_conv_kernel_dim > 64 or
        !(c.rms_norm_eps > 0) or !(c.rope_theta > 0))
    {
        return failed("dimensions out of range");
    }
    c.query_pre_attn_scalar = if (field(cfg, "query_pre_attn_scalar")) |v| int(v) orelse return failed("query_pre_attn_scalar") else c.head_dim;
    if (c.query_pre_attn_scalar == 0) return failed("query_pre_attn_scalar");
    c.partial_rotary_factor = @floatCast(partialRotary(cfg) orelse return failed("partial_rotary_factor"));
    if (c.partial_rotary_factor <= 0 or c.partial_rotary_factor > 1.0 or c.ropeDims() == 0 or c.ropeDims() % 2 != 0) {
        return failed("partial_rotary_factor");
    }
    c.max_position_embeddings = int(field(cfg, "max_position_embeddings")) orelse int(field(root, "max_position_embeddings")) orelse 40960;
    if (boolean(field(root, "tie_word_embeddings"))) |t| c.tie_word_embeddings = t;
    if (boolean(field(cfg, "tie_word_embeddings"))) |t| c.tie_word_embeddings = t;
    c.quant = quantizationOf(root) orelse return unsupported("quantization");
    c.loop = parseLoop(root, cfg, c.num_hidden_layers) orelse return failed("invalid looped_qwen block");
    applySettingsLoopCd(arena.allocator(), settings_json.slice(), &c.loop) catch |err| return switch (err) {
        error.UnsupportedMode => unsupported("loopcd supports off or hidden"),
        error.NeedsTwoPasses => unsupported("loopcd needs at least 2 passes"),
        error.RefPassOutOfRange => unsupported("loopcd ref_pass out of range"),
        error.InvalidLoopCd => failed("invalid loopcd setting"),
    };
    c.hadamard_block = parseHadamardBlock(root) orelse return failed("invalid hadamard block");
    if (c.cacheLayers() > 128) return failed("expanded cache layers exceed 128");
    c.has_mtp = dir.has("model-mtp.safetensors") or dir.has("mtp/weights.safetensors");

    const total_slots = c.cacheLayers();
    var p: abi.Parsed = .{
        .caps = .{
            .batches_decode = true,
            .exact_resumed = true,
            .dflash_capture = true,
            .merged_state = true,
        },
    };
    p.cache.ssm_state = .{
        .entries = total_slots,
        .dtype = .bf16,
        .checkpoint_bytes = checkpointBytes(&c),
    };
    if (c.has_mtp) {
        p.spec = .{
            .mtp_layout = .sidecar,
            .head_reads_final_norm = !c.loop.mtp_pre_norm,
        };
    }

    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = total_slots,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .act_dtype = .bf16,
        .state_dtype = .bf16,
        .quant = c.quant,
        .model_type = abi.Str.of(model_types[0]),
    };
    if (field(cfg, "bos_token_id")) |v| if (v == .integer and v.integer >= 0) {
        s.bos = int(v) orelse return failed("bos_token_id");
    };
    if (field(root, "eos_token_id") orelse field(cfg, "eos_token_id")) |v| switch (v) {
        .integer => kit.generation.addEos(s, int(v) orelse return failed("eos_token_id")),
        .array => |arr| for (arr.items) |item| if (item == .integer) kit.generation.addEos(s, int(item) orelse return failed("eos_token_id")),
        else => {},
    };
    p.chat.tool_dialect = .qwen_xml;
    p.chat.sampling_defaults = .{ .top_k = 20, .top_p = 0.95 };
    if (!stub) kit.generation.apply(dir, s);
    // Thinking on: with it off the model solves multi-step problems with no scratchpad and
    // drops constraints (measured on a 24 GB M4 Pro, loopedqwen 2b48a77).
    p.chat.thinking_default = .on;
    p.chat.reasoning_dialect = .think_tags;
    p.chat.effort_vocab = .qwen38;

    var sections: [3]u32 = .{ 0, 0, 0 };
    var sections_sum: u32 = 0;
    const vision = field(root, "vision_config") != null;
    if (vision) {
        if (field(cfg, "rope_parameters")) |rp| if (rp == .object) if (field(rp.object, "mrope_section")) |v| if (v == .array) {
            for (v.array.items, 0..) |item, i| {
                if (i >= 3) break;
                const sec = int(item) orelse return failed("mrope_section");
                if (sec > c.ropeDims() or sec > c.ropeDims() - sections_sum) return failed("mrope_section");
                sections[i] = sec;
                sections_sum += sec;
            }
        };
        if (sections_sum > 0) {
            if (int(field(root, "image_token_id")) orelse int(field(root, "image_token_index"))) |img_id| {
                p.placeholder_ids = .{
                    .image = img_id,
                    .video = int(field(root, "video_token_id")) orelse 0,
                    .vision_start = int(field(root, "vision_start_token_id")) orelse 0,
                    .vision_end = int(field(root, "vision_end_token_id")) orelse 0,
                };
            }
        }
    }

    const cfg_out = gpa.create(Config) catch return failed("out of memory");
    cfg_out.* = c;
    cfg_out.cache_ns = cfg_out.formatLayoutNamespace(gpa) catch {
        gpa.destroy(cfg_out);
        return failed("out of memory");
    };
    p.cache.layout_namespace = abi.Str.of(cfg_out.cache_ns);
    if (vision and sections_sum > 0) {
        const rd = c.ropeDims();
        cfg_out.inv_freq = gpa.alloc(f64, rd / 2) catch {
            gpa.free(cfg_out.cache_ns);
            gpa.destroy(cfg_out);
            return failed("out of memory");
        };
        for (cfg_out.inv_freq, 0..) |*v, i| {
            v.* = 1.0 / std.math.pow(f64, @floatCast(c.rope_theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rd)));
        }
        p.mrope = .{ .sections = sections, .rope_dims = rd, .inv_freq = .of(cfg_out.inv_freq), .mscale = 1.0 };
    }
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.cacheLayers(), cap);
    for (out[0..n], 0..) |*l, i| l.* = if (c.linearSlot(@intCast(i)))
        .{ .kind = .linear }
    else
        .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim };
    return n;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        if (c.inv_freq.len > 0) gpa.free(c.inv_freq);
        if (c.cache_ns.len > 0) gpa.free(c.cache_ns);
        gpa.destroy(c);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;
const fixture = kit.sdk.fixture;

test "looped_qwen38 claims: claims looped_qwen38 by type, looped qwen3_5 by marker, and ignores plain qwen3_5" {
    const plain_files = [_]fixture.File{
        .{ .name = "config.json", .bytes = "{\"model_type\":\"qwen3_5\"}" },
    };
    const plain_mem: fixture.MemDir = .{ .files = &plain_files };
    const plain_dir = plain_mem.packDir();
    try testing.expectEqual(common.Claim.no, claims(abi.Str.of("qwen3_5"), abi.Str.of(plain_files[0].bytes), &plain_dir));
    try testing.expectEqual(common.Claim.by_type, claims(abi.Str.of("looped_qwen38"), abi.Str.of("{\"model_type\":\"looped_qwen38\"}"), &plain_dir));

    const looped_files = [_]fixture.File{
        .{ .name = "config.json", .bytes = "{\"model_type\":\"qwen3_5\",\"looped_qwen\":{\"num_passes\":2}}" },
        .{ .name = "loop_adapter.safetensors", .bytes = "" },
    };
    const looped_mem: fixture.MemDir = .{ .files = &looped_files };
    const looped_dir = looped_mem.packDir();
    try testing.expectEqual(common.Claim.by_marker, claims(abi.Str.of("qwen3_5"), abi.Str.of(looped_files[0].bytes), &looped_dir));
}

test "looped_qwen38 parse: expands 64-layer Qwen3.8 T=2 pack to 80 hybrid cache slots and detects sidecar MTP" {
    const json =
        \\{"model_type":"qwen3_5","eos_token_id":[248046,248044],"quantization":{"group_size":64,"bits":8,"mode":"affine"},
        \\ "text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
        \\ "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"rms_norm_eps":1e-6,
        \\ "full_attention_interval":4,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
        \\ "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"max_position_embeddings":262144,"hidden_act":"silu",
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\ "looped_qwen":{"core_start":24,"core_end":40,"num_passes":2,"lora_alpha":32.0,"coda_lora_layers":12,"mtp_pre_norm":true}}
    ;
    const files = [_]fixture.File{
        .{ .name = "config.json", .bytes = json },
        .{ .name = "loop_adapter.safetensors", .bytes = "" },
        .{ .name = "model-mtp.safetensors", .bytes = "" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(parse(&dir, abi.Str.of(json), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(@as(u32, 80), p.shell.num_hidden_layers);
    try testing.expectEqual(@as(u32, 80), p.cache.ssm_state.entries);
    try testing.expectEqual(abi.MtpLayout.sidecar, p.spec.mtp_layout);
    try testing.expect(!p.spec.head_reads_final_norm);
    try testing.expectEqual(abi.ThinkingDefault.on, p.chat.thinking_default);
    try testing.expectEqual(abi.EffortVocab.qwen38, p.chat.effort_vocab);
    var lay: [80]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 80), layout(&p, null, &lay, 80));
    try testing.expect(lay[0].kind == .linear and lay[3].kind == .full);
    try testing.expect(lay[24].kind == .linear and lay[27].kind == .full);
    try testing.expect(lay[40].kind == .linear and lay[43].kind == .full);
}

test "looped_qwen38 prism_hadamard_qwen35: ignores unlooped Bonsai pack and parses looped Bonsai pack with hadamard_block=1024" {
    const base_json =
        \\{"model_type":"prism_hadamard_qwen35","quantization":{"group_size":128,"bits":2,"mode":"affine"},
        \\ "modules":[{"path":"lm_head","block":1024,"embedding":false,"dtype":"float16"}],
        \\ "text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
        \\ "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"rms_norm_eps":1e-6,
        \\ "full_attention_interval":4,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
        \\ "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"max_position_embeddings":262144,
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    const plain_files = [_]fixture.File{.{ .name = "config.json", .bytes = base_json }};
    const plain_mem: fixture.MemDir = .{ .files = &plain_files };
    const plain_dir = plain_mem.packDir();
    try testing.expectEqual(common.Claim.no, claims(abi.Str.of("prism_hadamard_qwen35"), abi.Str.of(base_json), &plain_dir));

    const looped_json =
        \\{"model_type":"prism_hadamard_qwen35","quantization":{"group_size":128,"bits":2,"mode":"affine"},
        \\ "modules":[{"path":"lm_head","block":1024,"embedding":false,"dtype":"float16"}],
        \\ "text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
        \\ "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"rms_norm_eps":1e-6,
        \\ "full_attention_interval":4,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
        \\ "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"max_position_embeddings":262144,
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\ "looped_qwen":{"core_start":24,"core_end":40,"num_passes":3,"lora_alpha":32.0,"coda_lora_layers":12,"mtp_pre_norm":true}}
    ;
    const looped_files = [_]fixture.File{
        .{ .name = "config.json", .bytes = looped_json },
        .{ .name = "loop_adapter.safetensors", .bytes = "" },
        .{ .name = "model-mtp.safetensors", .bytes = "" },
    };
    const looped_mem: fixture.MemDir = .{ .files = &looped_files };
    const looped_dir = looped_mem.packDir();
    try testing.expectEqual(common.Claim.by_marker, claims(abi.Str.of("prism_hadamard_qwen35"), abi.Str.of(looped_json), &looped_dir));
    var p: abi.Parsed = .{};
    try testing.expect(parse(&looped_dir, abi.Str.of(looped_json), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(@as(u32, 1024), of(&p).hadamard_block);
    try testing.expectEqual(@as(u32, 96), p.shell.num_hidden_layers);
}

test "looped_qwen38 loopcd settings: parses model-settings loopcd, namespaces SSD prefix cache, and refuses invalid settings" {
    const t3_json =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":8,"mode":"affine"},
        \\ "text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
        \\ "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,"rms_norm_eps":1e-6,
        \\ "full_attention_interval":4,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
        \\ "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"max_position_embeddings":262144,
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\ "looped_qwen":{"core_start":24,"core_end":40,"num_passes":3,"lora_alpha":32.0,"coda_lora_layers":12}}
    ;
    const files = [_]fixture.File{
        .{ .name = "config.json", .bytes = t3_json },
        .{ .name = "loop_adapter.safetensors", .bytes = "" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    const dir = mem.packDir();

    // Default T=3 enables LoopCD-Hidden (omega=0.15, ref_pass=2) and includes it in layout_namespace.
    {
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(t3_json), .{}, null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expectApproxEqAbs(@as(f32, 0.15), of(&p).loop.loop_cd_omega, 1e-6);
        try testing.expectEqual(@as(u32, 2), of(&p).loop.loop_cd_ref_pass);
        try testing.expectEqualStrings("looped-qwen38-t3-cd-r2-w0.1500-rms1", p.cache.layout_namespace.slice());
    }

    // model-settings `{"loopcd":"off"}` disables LoopCD and switches namespace.
    {
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(t3_json), abi.Str.of("{\"loopcd\":\"off\"}"), null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expectEqual(@as(f32, 0.0), of(&p).loop.loop_cd_omega);
        try testing.expectEqualStrings("looped-qwen38-t3", p.cache.layout_namespace.slice());
    }

    // model-settings object overrides omega, ref_pass, and rms_match with a distinct SSD namespace.
    {
        var p: abi.Parsed = .{};
        const s = "{\"loopcd\":{\"mode\":\"hidden\",\"omega\":0.25,\"ref_pass\":1,\"rms_match\":false}}";
        try testing.expect(parse(&dir, abi.Str.of(t3_json), abi.Str.of(s), null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expectApproxEqAbs(@as(f32, 0.25), of(&p).loop.loop_cd_omega, 1e-6);
        try testing.expectEqual(@as(u32, 1), of(&p).loop.loop_cd_ref_pass);
        try testing.expect(!of(&p).loop.loop_cd_rms_match);
        try testing.expectEqualStrings("looped-qwen38-t3-cd-r1-w0.2500-rms0", p.cache.layout_namespace.slice());
    }

    // Non-loopcd settings keys are ignored cleanly.
    {
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(t3_json), abi.Str.of("{\"stream_experts\":true}"), null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expectApproxEqAbs(@as(f32, 0.15), of(&p).loop.loop_cd_omega, 1e-6);
    }

    // Invalid or unsupported loopcd settings are refused by name.
    for ([_][]const u8{
        "{\"loopcd\":\"bogus\"}",
        "{\"loopcd\":\"logits\"}",
        "{\"loopcd\":\"adaptive\"}",
        "{\"loopcd\":3}",
        "{\"loopcd\":{\"omega\":0.2}}",
        "{\"loopcd\":{\"mode\":\"off\",\"omega\":0.2}}",
        "{\"loopcd\":{\"mode\":\"hidden\",\"omega\":-0.1}}",
        "{\"loopcd\":{\"mode\":\"hidden\",\"omega\":1e300}}",
        "{\"loopcd\":{\"mode\":\"hidden\",\"ref_pass\":0}}",
        "{\"loopcd\":{\"mode\":\"hidden\",\"ref_pass\":3}}",
        "{\"loopcd\":{\"mode\":\"hidden\",\"foo\":1}}",
    }) |bad| {
        var p: abi.Parsed = .{};
        const v = parse(&dir, abi.Str.of(t3_json), abi.Str.of(bad), null, true, &p);
        try testing.expect(!v.isOk());
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), "loopcd") != null);
    }

    // T=1 refuses loopcd="hidden", T=4 allows ref_pass 1..3 and refuses 4.
    const t1_json =
        \\{"model_type":"qwen3_5",
        \\ "text_config":{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":260,
        \\ "full_attention_interval":4,"linear_num_key_heads":1,"linear_num_value_heads":2,
        \\ "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,
        \\ "looped_qwen":{"core_start":1,"core_end":3,"num_passes":1}}}
    ;
    {
        const f1 = [_]fixture.File{.{ .name = "config.json", .bytes = t1_json }};
        const d1 = (fixture.MemDir{ .files = &f1 }).packDir();
        // Claims and parses text_config.looped_qwen without sidecar file.
        try testing.expectEqual(common.Claim.by_marker, claims(abi.Str.of("qwen3_5"), abi.Str.of(t1_json), &d1));
        var p: abi.Parsed = .{};
        try testing.expect(parse(&d1, abi.Str.of(t1_json), .{}, null, true, &p).isOk());
        freeParsed(&p);
        var p2: abi.Parsed = .{};
        const v = parse(&d1, abi.Str.of(t1_json), abi.Str.of("{\"loopcd\":\"hidden\"}"), null, true, &p2);
        try testing.expect(!v.isOk());
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), "loopcd") != null);
    }

    const t4_json =
        \\{"model_type":"looped_qwen38",
        \\ "text_config":{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":260,
        \\ "full_attention_interval":4,"linear_num_key_heads":1,"linear_num_value_heads":2,
        \\ "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4},
        \\ "looped_qwen":{"core_start":1,"core_end":3,"num_passes":4}}
    ;
    {
        const f4 = [_]fixture.File{.{ .name = "config.json", .bytes = t4_json }};
        const d4 = (fixture.MemDir{ .files = &f4 }).packDir();
        for ([_]u32{ 1, 2, 3 }) |rp| {
            var buf: [64]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{{\"loopcd\":{{\"mode\":\"hidden\",\"ref_pass\":{d}}}}}", .{rp}) catch unreachable;
            var p: abi.Parsed = .{};
            try testing.expect(parse(&d4, abi.Str.of(t4_json), abi.Str.of(s), null, true, &p).isOk());
            defer freeParsed(&p);
            try testing.expectEqual(rp, of(&p).loop.loop_cd_ref_pass);
        }
        var p_bad: abi.Parsed = .{};
        try testing.expect(!parse(&d4, abi.Str.of(t4_json), abi.Str.of("{\"loopcd\":{\"mode\":\"hidden\",\"ref_pass\":4}}"), null, true, &p_bad).isOk());
    }

    // Negative omega or foreign quant_method in config.json are refused.
    for ([_][]const u8{
        \\{"model_type":"looped_qwen38","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
        \\"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":260,
        \\"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,
        \\"looped_qwen":{"core_start":1,"core_end":3,"num_passes":3,"loop_cd_omega":-0.1}}
        ,
        \\{"model_type":"looped_qwen38","quantization_config":{"quant_method":"awq","bits":4,"group_size":128},
        \\"hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
        \\"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":260,
        \\"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,
        \\"looped_qwen":{"core_start":1,"core_end":3,"num_passes":3}}
        ,
    }) |bad_cfg| {
        const fb = [_]fixture.File{.{ .name = "config.json", .bytes = bad_cfg }};
        const db = (fixture.MemDir{ .files = &fb }).packDir();
        var pb: abi.Parsed = .{};
        try testing.expect(!parse(&db, abi.Str.of(bad_cfg), .{}, null, true, &pb).isOk());
    }
}
