//! What a load keeps, from the safetensors headers alone: a tensor rank's cut weights, the packed copies and the drafts'
//! output layer. No MLX calls: the server asks before it loads.
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const resident = kit.weights.resident;
const config = @import("../config.zig");
const draft = @import("draft.zig");
const weights = @import("weights.zig");
const levers = @import("levers.zig");
const packed_row = @import("packed_row.zig");
const Bytes = []const u8;
const io = std.Io.Threaded.global_single_threaded.io();

/// Whether the server asks a plugin what a rank holds. One that does not bills a share of the whole pack.
pub const host_asks = @hasField(abi.DistHooks, "rank_bytes");

/// The hook in the order this kit's server calls it: mlx-serve's own, or the one without settings of the fork's releases up to
/// `mac-20261226`. The server cannot tell them apart when it loads the library, so a kit with any other order must not compile.
pub const hook = if (host_asks) switch (@typeInfo(@FieldType(abi.DistHooks, "rank_bytes")).optional.child) {
    *const @TypeOf(rankBytes) => &rankBytes,
    *const @TypeOf(rankBytesWithoutSettings) => &rankBytesWithoutSettings,
    else => @compileError("nemochonk_tp: this kit's DistHooks.rank_bytes takes its arguments in an order the plugin does not know"),
} else {};

pub fn rankBytes(p: *const abi.Parsed, dir: abi.Str, settings: abi.Str, rank: u32, size: u32, out: *u64) callconv(.c) abi.Verdict {
    if (size < 2 or rank >= size) return .refuse(.failed, "DistRankMismatch");
    const held = estimate(p, dir.slice(), size, rank == 0 and sees(settings.slice())) catch |e| return .named(.failed, @errorName(e));
    out.* = held.weights +| held.copies;
    return .ok;
}

fn rankBytesWithoutSettings(p: *const abi.Parsed, dir: abi.Str, rank: u32, size: u32, out: *u64) callconv(.c) abi.Verdict {
    return rankBytes(p, dir, .of("{}"), rank, size, out);
}

/// `WeightHooks.resident_bytes` of one device.
pub fn residentBytes(p: *const abi.Parsed, dir: abi.Str, settings: abi.Str, _: u64, out: *u64) callconv(.c) abi.Verdict {
    const held = estimate(p, dir.slice(), 1, sees(settings.slice())) catch |e| return .named(.failed, @errorName(e));
    out.* = held.weights +| held.copies;
    return .ok;
}

/// Whether the load brings up the image tower; `--no-vision` writes the setting.
fn sees(settings_json: Bytes) bool {
    const settings = std.json.parseFromSlice(struct { vision: ?bool = null }, std.heap.c_allocator, settings_json, .{ .ignore_unknown_fields = true }) catch return true;
    defer settings.deinit();
    return settings.value.vision orelse true;
}

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

fn has(name: Bytes, part: Bytes) bool {
    return std.mem.indexOf(u8, name, part) != null;
}

fn starts(name: Bytes, prefix: Bytes) bool {
    return std.mem.startsWith(u8, name, prefix);
}

fn ends(name: Bytes, suffix: Bytes) bool {
    return std.mem.endsWith(u8, name, suffix);
}

fn oneOf(name: Bytes, names: []const Bytes) bool {
    for (names) |n| if (eq(name, n)) return true;
    return false;
}

const Leaf = struct {
    count: u64,
    width: u64,
    /// A BF16 matrix, which `weights.Packer` may give a packed copy.
    dense: bool,
    /// A matrix's stored `[out, in]`.
    dims: [2]u64 = .{ 0, 0 },

    fn parse(desc: std.json.Value) !Leaf {
        if (desc != .object) return error.InvalidSafetensors;
        const dt = desc.object.get("dtype") orelse return error.InvalidSafetensors;
        const shape = desc.object.get("shape") orelse return error.InvalidSafetensors;
        if (dt != .string or shape != .array) return error.InvalidSafetensors;
        const width: u64 = if (eq(dt.string, "U8")) 1 else if (oneOf(dt.string, &.{ "BF16", "F16" }))
            2
        else if (oneOf(dt.string, &.{ "F32", "U32" }))
            4
        else
            return error.DistQuantUnsupported;
        var out: Leaf = .{ .count = 1, .width = width, .dense = eq(dt.string, "BF16") and shape.array.items.len == 2 };
        for (shape.array.items, 0..) |d, i| {
            if (d != .integer or d.integer < 0) return error.InvalidSafetensors;
            if (i < 2) out.dims[i] = @intCast(d.integer);
            out.count = try std.math.mul(u64, out.count, @intCast(d.integer));
        }
        return out;
    }
};

const Layer = struct {
    index: u32,
    key: Bytes,

    fn of(name: Bytes) ?Layer {
        const rest = std.mem.cutPrefix(u8, name, "layers.") orelse return null;
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        return .{ .index = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null, .key = rest[dot + 1 ..] };
    }
};

const Headers = struct {
    /// The layers whose attention is a GDP mixer.
    gdp: std.AutoHashMapUnmanaged(u32, void) = .empty,
    leaves: std.StringArrayHashMapUnmanaged(Leaf) = .empty,

    // The GDP marker and a projection's scale can each live in a different file from its weight.
    fn read(h: *Headers, a: std.mem.Allocator, p: *const abi.Parsed, tower: bool, dir: std.Io.Dir, file: Bytes) !void {
        const f = try dir.openFile(io, file, .{});
        defer f.close(io);
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        var buf: [4096]u8 = undefined;
        var r = f.reader(io, &buf);
        const n = try r.interface.takeInt(u64, .little);
        if (n > 256 << 20) return error.InvalidSafetensors;
        const text = try arena.allocator().alloc(u8, @intCast(n));
        try r.interface.readSliceAll(text);
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{});
        if (doc != .object) return error.InvalidSafetensors;
        for (doc.object.keys(), doc.object.values()) |name, desc| {
            if (eq(name, "__metadata__") or !weights.keepKey(p, .of(name)) or (!tower and weights.ofTower(name))) continue;
            if (Layer.of(name)) |l| if (eq(l.key, "attention.decay.A_log")) try h.gdp.put(a, l.index, {});
            try h.leaves.put(a, try a.dupe(u8, name), try .parse(desc));
        }
    }

    fn widthAfterLoad(h: *const Headers, c: *const config.Config, name: Bytes, width: u64) !u64 {
        // Dense linears ignore raw scales. MXFP8 converts them to E8M0, MXFP4 stacks them as stored.
        if (std.mem.cutSuffix(u8, name, ".qscale_weight") orelse std.mem.cutSuffix(u8, name, ".weight_scale")) |stem| {
            var buf: [320]u8 = undefined;
            const w = h.leaves.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{stem})) orelse return error.MissingWeight;
            if (w.width != 1) return 0;
            return if (has(stem, ".experts.")) width else 1;
        }
        if (ends(name, ".router_biases") and !c.use_load_balancing_bias) return 0;
        if (c.unemb_logits_in_fp32 and width != 1 and (oneOf(name, &.{ "output.scales", "output.biases" }) or
            ends(name, "lm_head.scales") or ends(name, "lm_head.biases"))) return 4;
        for ([_]Bytes{
            ".gate.weight",               ".router_biases",      "_logit",      "_conv1d.weight", ".A_log",         ".dt_bias", ".o_norm.weight",
            ".linear_attn.conv1d.weight", ".linear_attn.o_norm", "read_weight", ".write_weight",  ".retain_weight",
        }) |suffix| if (ends(name, suffix)) return 4;
        return width;
    }

    /// Whether each rank loads only its part of a tensor.
    fn split(h: *const Headers, key: Bytes) !bool {
        const name = std.mem.cutPrefix(u8, key, "language_model.") orelse key;
        if (starts(name, "lm_head.") or starts(name, "output.")) return true;
        // Adapted packs have already fused the GDP convolution and stacked the experts.
        if (starts(name, "model.") or starts(name, "mtp.")) {
            for ([_]Bytes{ ".linear_attn.", ".self_attn.q_proj.", ".self_attn.o_proj.", ".w1.", ".w2." }) |stem| if (has(name, stem)) return true;
            return false;
        }
        if (std.mem.cutPrefix(u8, name, "mtp_layers.0.")) |rest| return h.splitLayer(rest, false);
        const l = Layer.of(name) orelse return false;
        return h.splitLayer(l.key, h.gdp.contains(l.index));
    }

    fn splitLayer(_: *const Headers, key: Bytes, gdp: bool) !bool {
        if (oneOf(key, &.{
            "attention_norm.weight", "ffn_norm.weight", "shortcut_moe_pre_norm.weight", "routed_expert_norm.weight",
            "gate.weight",           "router_biases",   "routed_expert_up_proj.weight", "routed_expert_down_proj.weight",
        })) return false;
        const dot = std.mem.indexOfScalar(u8, key, '.') orelse return error.UnknownTensor;
        if (ends(key[0..dot], "_connection") or starts(key, "shortcut_moe_reader.") or starts(key, "attention.indexer.")) return false;
        if (gdp and oneOf(key, &.{
            "attention.decay.A_log",     "attention.decay.dt_bias",   "attention.o_norm.weight",
            "attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight",
        })) return true;
        const stem = key[0..std.mem.lastIndexOfScalar(u8, key, '.').?];
        if (oneOf(stem, &.{ "attention.wq", "attention.wo" })) return true;
        if (oneOf(stem, &.{ "attention.wk", "attention.wv" })) return gdp;
        if (gdp and oneOf(stem, &.{ "attention.wo_gate", "attention.w_decay", "attention.w_beta" })) return true;
        for ([_]Bytes{ "ffn.ffn.", "shared_experts.", "experts." }) |prefix|
            if (starts(stem, prefix) and (ends(stem, ".w1") or ends(stem, ".w2"))) return true;
        return error.UnknownTensor;
    }
};

fn table(name: Bytes) bool {
    return has(name, "tok_embeddings.") or has(name, "embed_tokens.");
}

const Held = struct { weights: u64 = 0, copies: u64 = 0 };

fn estimate(p: *const abi.Parsed, path: Bytes, size: u64, tower: bool) !Held {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var h: Headers = .{};
    if (resident.indexShardSet(io, dir)) |set| {
        var index = set;
        defer resident.freeShardSet(&index);
        var it = index.keyIterator();
        while (it.next()) |name| {
            if (std.fs.path.isAbsolute(name.*) or has(name.*, "..")) return error.InvalidIndex;
            try h.read(a, p, tower, dir, name.*);
        }
    } else {
        var it = dir.iterate();
        while (try it.next(io)) |e| {
            if ((e.kind == .file or e.kind == .sym_link) and ends(e.name, ".safetensors")) try h.read(a, p, tower, dir, e.name);
        }
    }
    const c = config.of(p);
    const l = levers.asked();
    const bits = l.pack.bits();
    const tied = c.tie_word_embeddings and !h.leaves.contains("output.weight") and
        !h.leaves.contains("lm_head.weight") and !h.leaves.contains("language_model.lm_head.weight");
    var out: Held = .{};
    for (h.leaves.keys(), h.leaves.values()) |name, t| {
        const cut = size > 1 and try h.split(name);
        const width = try h.widthAfterLoad(c, name, t.width);
        const bytes = try std.math.mul(u64, t.count, width);
        const head = has(name, "mtp");
        const output = if (tied) table(name) else starts(name, "output.") or has(name, "lm_head.");
        // `Packer` leaves the image tower and the index's queries as stored, `quantizeDense` also the output layer and the drafts' head.
        if (t.dense and width == t.width and !table(name) and !has(name, ".experts.") and !has(name, ".indexer.wq_b.") and !weights.ofTower(name)) {
            const mine = if (cut) t.count / size else t.count;
            if (bits != 0) out.copies +|= packed_row.bytesAtMost(mine, bits);
            // `Linear.int8`: a byte a value, up to 64 rows of padding and a scale a row.
            if (l.int8 != .off and !head and !output) out.copies +|= mine +| 64 *| t.dims[1] +| 4 *| (t.dims[0] +| 64);
        }
        // `MoeWeights.gate_rows`: the trunk's routers also keep the weight as stored.
        if (l.router != .stock and t.dense and ends(name, ".gate.weight") and !head) out.weights +|= t.count * t.width;
        if (c.mtp != null and output and t.dense) out.copies +|= draft.coarseBytes(t.dims[0] / size, t.dims[1]);
        if (!cut) out.weights +|= bytes;
        if (cut or (output and tied and size > 1)) {
            if (bytes % size != 0) return error.DistShardUneven;
            out.weights +|= bytes / size;
        }
    }
    if (out.weights == 0) return error.NoWeightFiles;
    return out;
}
