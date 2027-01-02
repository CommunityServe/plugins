//! Load-time only. A whole adapter is checked before either rank opens its trunk.
//! After the pack is cut, B's output rows follow wo_a's rows. Nothing is attached to a forward.
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const lora = kit.weights.lora;
const Weights = kit.weights.resident.Weights;
const Shard = kit.weights.shard.Shard;
const Verdict = kit.abi.plugin.Verdict;
const ds = @import("deepseek_v41/deepseek_v41.zig");
const Config = @import("deepseek_v41/config.zig").Config;
const A = mlx.mlx_array;

const Pair = struct {
    module: []const u8 = "",
    mlx_lm: bool = false,
    a: ?A = null,
    b: ?A = null,
};

fn layer(module: []const u8) !usize {
    var name = module;
    inline for (.{ "model.", "language_model.", "model." }) |p| {
        if (std.mem.startsWith(u8, name, p)) name = name[p.len..];
    }
    const prefix = "layers.";
    const suffix = ".attn.wo_a";
    if (name.len <= prefix.len + suffix.len or !std.mem.startsWith(u8, name, prefix) or !std.mem.endsWith(u8, name, suffix)) return error.UnsupportedLoraTarget;
    const number = name[prefix.len .. name.len - suffix.len];
    for (number) |c| if (!std.ascii.isDigit(c)) return error.UnsupportedLoraTarget;
    return std.fmt.parseUnsigned(usize, number, 10) catch error.UnknownLoraLayer;
}

// A verdict must outlive the adapter and the load call. Model loads run serially.
var reason: [1024]u8 = undefined;

fn reject(out: *Verdict, name: []const u8, err: anyerror) anyerror {
    const text = std.fmt.bufPrint(&reason, "dsv41_tp: {s} in {s}, expected trunk layers.N.attn.wo_a", .{ @errorName(err), name[0..@min(name.len, 896)] }) catch @errorName(err);
    out.* = .named(.unsupported, text);
    return err;
}

fn check(c: *const Config, pairs: []Pair, name: []const u8, x: A, rank: u32) !void {
    const k = lora.parseKey(name) orelse return error.UnsupportedLoraTarget;
    if (k.lokr or k.flat or (k.role != .a and k.role != .b)) return error.UnsupportedLoraTarget;
    const li = try layer(k.module);
    if (li >= pairs.len) return error.UnknownLoraLayer;
    const p = &pairs[li];
    if (p.module.len != 0 and (p.mlx_lm != k.mlx_lm or !std.mem.eql(u8, p.module, k.module))) return error.DuplicateLoraTarget;
    p.module = k.module;
    p.mlx_lm = k.mlx_lm;
    const side = if (k.role == .a) &p.a else &p.b;
    if (side.* != null) return error.DuplicateLoraTarget;
    side.* = x;
    switch (mlx.mlx_array_dtype(x)) {
        .bfloat16, .float16, .float32 => {},
        else => return error.BadLoraDtype,
    }
    const sh = mlx.getShape(x);
    const axis: usize = @intFromBool((k.role == .b) != k.mlx_lm);
    if (c.dsv4_o_groups == 0) return error.BadLoraShape;
    const width = if (k.role == .a) @as(u64, c.num_attention_heads) * c.head_dim / c.dsv4_o_groups else @as(u64, c.dsv4_o_groups) * c.dsv4_o_lora_rank;
    if (sh.len != 2 or sh[1 - axis] != width or sh[axis] < 1 or sh[axis] > 256 or (rank != 0 and sh[axis] != rank)) return error.BadLoraShape;
}

/// The kit's runtime loader narrows factors to BF16. For a fold, retain F16 and F32 in
/// their original precision until foldDense promotes the operands to F32.
fn keepPrecision(sc: *ds.Scope, dst: *A, raw: A, mlx_lm: bool) !void {
    if (mlx.mlx_array_dtype(raw) == .bfloat16) return;
    const full = if (mlx_lm) raw else try sc.t2(raw);
    try mlx.check(mlx.mlx_array_eval(full));
    try mlx.check(mlx.mlx_array_set(dst, full));
}

pub const Adapter = struct {
    loaded: lora.LoadedAdapter,

    pub fn deinit(self: *Adapter) void {
        self.loaded.file.allocator.free(self.loaded.name);
        self.loaded.file.deinit();
    }

    pub fn open(io: std.Io, a: std.mem.Allocator, dir: []const u8, c: *const Config, out: *Verdict) !?Adapter {
        const launch = lora.launchFor(dir);
        if (launch.modules.len != 0) {
            out.* = .refuse(.unsupported, "dsv41_tp: --lora-module is unsupported, use --lora on both Macs");
            return error.LoraModuleUnsupported;
        }
        const spec = launch.single orelse return null;
        const path = try lora.resolveAdapterWeights(io, a, spec.path);
        defer a.free(path);
        const z = try a.dupeSentinel(u8, path, 0);
        defer a.free(z);
        var parent = try std.Io.Dir.openDirAbsolute(io, std.fs.path.dirname(path).?, .{});
        defer parent.close(io);
        const json = try parent.readFileAlloc(io, "adapter_config.json", a, .limited(1 << 20));
        defer a.free(json);
        var cfg = try lora.parseAdapterConfig(a, json);
        defer cfg.deinit();
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        // Generic PEFT has no architecture table. Check every original key, even the ones
        // a permissive loader ignores, and reject malformed tensors before transposition.
        var raw = Weights.init(a);
        defer raw.deinit();
        try kit.weights.load.loadSafetensorsFile(a, &raw, z, s, .{ .keep_f16 = true });
        const pairs = try a.alloc(Pair, c.num_hidden_layers);
        defer a.free(pairs);
        @memset(pairs, .{});
        var it = raw.map.iterator();
        while (it.next()) |kv| check(c, pairs, kv.key_ptr.*, kv.value_ptr.*, cfg.r) catch |e| return reject(out, kv.key_ptr.*, e);
        var n: usize = 0;
        for (pairs) |p| {
            if (p.module.len == 0) continue;
            if (p.a == null or p.b == null) return reject(out, p.module, error.IncompleteAdapter);
            const axis: usize = @intFromBool(p.mlx_lm);
            if (mlx.getShape(p.a.?)[axis] != mlx.getShape(p.b.?)[1 - axis]) return reject(out, p.module, error.BadLoraShape);
            n += 1;
        }
        if (n == 0) return error.EmptyAdapter;
        var loaded = try lora.loadPeft(io, a, path, .generic, spec.scale, false);
        errdefer loaded.file.deinit();
        errdefer a.free(loaded.name);
        if (loaded.file.entries.len != n or loaded.file.incomplete != 0) return error.IncompleteAdapter;
        var sc = ds.Scope.init(a, s);
        defer sc.deinit();
        for (loaded.file.entries) |*e| {
            const li = try layer(e.module);
            if (li >= pairs.len or !std.mem.eql(u8, pairs[li].module, e.module)) return error.AdapterChanged;
            const p = pairs[li];
            try keepPrecision(&sc, &e.at, p.a.?, p.mlx_lm);
            try keepPrecision(&sc, &e.bt, p.b.?, p.mlx_lm);
        }
        // The kit digest covers the config and file length. Hash the factors
        // actually loaded, in layer order, too. Each array spans its entire
        // contiguous allocation, possibly as a transpose.
        var h = std.hash.Wyhash.init(loaded.digest);
        h.update(&std.mem.toBytes(loaded.scale));
        for (pairs) |p| {
            if (p.module.len == 0) continue;
            const e = loaded.file.find(p.module) orelse return error.AdapterChanged;
            h.update(e.module);
            h.update(&std.mem.toBytes(p.mlx_lm));
            for ([_]A{ e.at, e.bt }) |x| {
                try mlx.check(mlx.mlx_array_eval(x));
                h.update(&std.mem.toBytes(mlx.mlx_array_dtype(x)));
                h.update(std.mem.sliceAsBytes(mlx.getShape(x)));
                const bytes = mlx.mlx_array_data_uint8(x) orelse return error.NoData;
                h.update(bytes[0 .. mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x)]);
            }
        }
        loaded.digest = h.final();
        return .{ .loaded = loaded };
    }

    pub fn fold(self: *const Adapter, w: *Weights, sh: Shard) !void {
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        for (self.loaded.file.entries) |e| {
            var sc = ds.Scope.init(w.allocator, s);
            defer sc.deinit();
            var buf: [96]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "layers.{d}.attn.wo_a.weight", .{try layer(e.module)});
            const base = w.get(key) orelse return error.MissingWeight;
            if (mlx.mlx_array_dtype(base) != .bfloat16) return error.NotADenseProjection;
            const rows: usize = @intCast(mlx.getShape(e.bt)[1]);
            if (rows % sh.size != 0) return error.BadLoraShape;
            const count = rows / sh.size;
            const lo = sh.rank * count;
            const bt = if (sh.size == 1) e.bt else try sc.slice(e.bt, 1, lo, lo + count);
            const folded = try lora.foldDense(base, .{ .at = e.at, .bt = bt, .scale = e.scale }, .out_in, s);
            errdefer _ = mlx.mlx_array_free(folded);
            try mlx.check(mlx.mlx_array_eval(folded));
            w.replace(key, folded);
        }
    }

    /// The kit keeps this small identity across unloads. No factor or model pointer survives.
    pub fn publish(self: *const Adapter, dir: []const u8) !void {
        const a = std.heap.c_allocator;
        const saved = try a.dupe(u8, dir);
        errdefer a.free(saved);
        const meta = try a.alloc(lora.AdapterMeta, 1);
        errdefer a.free(meta);
        meta[0] = .{ .alias = "", .name = try a.dupe(u8, self.loaded.name), .scale = self.loaded.scale, .digest = self.loaded.digest, .folded = true };
        lora.publishProps(saved, meta);
    }
};

pub fn loadPack(io: std.Io, a: std.mem.Allocator, dir: []const u8, drafts: bool, sh: Shard, adapter: ?*const Adapter) !Weights {
    var w = try ds.loadPack(io, a, dir, drafts);
    errdefer w.deinit();
    if (sh.size > 1) try @import("shard.zig").shardExperts(&w, sh);
    if (adapter) |ad| try ad.fold(&w, sh);
    return w;
}
