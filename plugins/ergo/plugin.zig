//! Amazon Ergo (`ergo`, ErgoForCausalLM) outside model plugin (`libergo.dylib`) for `mlx-serve`:
//! FP32 residual stream with sandwich norms + spherical gated updates, 3:1 SWA-512 interleaved-RoPE / global-NoPE
//! GQA with per-head FP32 Q/K RMSNorm, dense ReLU^2 layer 0, MXFP4 ReLU^2 MoE layers 1..N-1 with FP32 `sigmoid_topk`
//! routing, pre-cast FP32 LM head, and N-rank `ModelTable.dist` pipeline support with `WeightHooks.keep_key`.

const std = @import("std");
const kit = @import("mlx_serve");
const sushi_exl3 = @import("sushi_exl3");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const run_mod = kit.bases.run;
const sup = @import("support.zig");
const attention_mod = @import("attention.zig");
const Attention = attention_mod.Attention;
const mlp = @import("mlp.zig");
pub const config = @import("config.zig");

pub const version = "0.1.0";
pub const plugin = config.plugin;

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = sup.Linear;
const Bank = sup.Bank;
const Ctx = sup.Ctx;
const Shared = sup.Shared;
const Memo = sup.Memo;
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

pub const Mlp = union(enum) {
    dense: mlp.DenseMlp.Weights,
    moe: mlp.Moe.Weights,
};

pub const ErgoHead = struct {
    pub const Weights = struct {
        linear: Linear = .{},
        dist: ?abi.DistOps = null,
        full_vocab: c_int = 0,
        rank0_only: bool = false,

        pub fn isReady(w: *const Weights) bool {
            return w.linear.isLoaded() or w.rank0_only;
        }
    };

    /// `ErgoLinearWithFP32Output(cast_input_to_weight_dtype=True)`: round input to BF16,
    /// then project to FP32 logits (via EXL3 `mul1` when `w.linear.exl3 != null`, or FP32 matmul).
    /// Under tensor parallelism (`w.dist != null`), each rank computes `[1, S, V/W]` and all-gathers full logits,
    /// unless `rank0_only` is set (rank 0 holds full head without `allGather`; worker ranks return `x` to drive graph eval).
    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (w.rank0_only and !w.linear.isLoaded()) return c.g.reshape(x, ops.shape(x));
        var t = c.g.scope();
        defer t.deinit();
        const x_bf16 = if (ops.dtype(x) == .bfloat16) x else try t.astype(x, .bfloat16);
        const x32 = try t.astype(x_bf16, .float32);
        const local = if (w.linear.exl3 != null)
            try w.linear.forward(&t, x32)
        else blk: {
            const w32 = if (ops.dtype(w.linear.w) == .float32) w.linear.w else try t.astype(w.linear.w, .float32);
            break :blk try t.matmul(x32, try t.transpose(w32, &.{ 1, 0 }));
        };
        if (w.dist) |d| {
            const ls = ops.shape(local);
            const gathered = try sup.allGather(&t, d, local);
            const transposed = try t.transpose(gathered, &.{ 1, 0, 2 });
            return c.g.keep(try t.reshape(transposed, &.{ ls[0], ls[1], w.full_vocab }));
        }
        return c.g.keep(local);
    }
};

pub const DiskEmbed = struct {
    fd: std.c.fd_t = -1,
    base_off: u64 = 0,
    vocab: u32 = 0,
    hidden: u32 = 0,
    is_bf16: bool = false,

    pub fn close(d: *DiskEmbed) void {
        if (d.fd >= 0) {
            _ = std.c.close(d.fd);
            d.fd = -1;
        }
    }

    fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) !void {
        var got: usize = 0;
        while (got < dst.len) {
            const n = std.c.pread(fd, dst[got..].ptr, dst.len - got, @intCast(off + got));
            if (n < 0) {
                if (std.c._errno().* == @intFromEnum(std.posix.E.INTR)) continue;
                return error.DiskEmbedReadFailed;
            }
            if (n == 0) return error.DiskEmbedEof;
            got += @intCast(n);
        }
    }

    fn open(model_dir: []const u8, vocab: u32, hidden: u32) !?DiskEmbed {
        if (model_dir.len == 0 or vocab == 0 or hidden == 0) return null;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        // Find which safetensors shard owns `tok_embeddings.weight`.
        var indexed_shard: ?[]const u8 = null;
        const idx_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors.index.json", .{model_dir}, 0);
        const idx_fd = std.c.open(idx_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (idx_fd >= 0) {
            defer _ = std.c.close(idx_fd);
            const sz = std.c.lseek(idx_fd, 0, std.c.SEEK.END);
            if (sz > 0 and sz <= 64 * 1024 * 1024) {
                const buf = try a.alloc(u8, @intCast(sz));
                if (preadAll(idx_fd, buf, 0)) |_| {
                    if (std.json.parseFromSliceLeaky(std.json.Value, a, buf, .{})) |root| {
                        if (root == .object) {
                            if (root.object.get("weight_map")) |wm| {
                                if (wm == .object) {
                                    if (wm.object.get("tok_embeddings.weight")) |v| {
                                        if (v == .string) indexed_shard = v.string;
                                    }
                                }
                            }
                        }
                    } else |_| {}
                } else |_| {}
            }
        }

        const candidates = [_]?[]const u8{ indexed_shard, "top.safetensors", "model.safetensors" };
        var fd: std.c.fd_t = -1;
        for (candidates) |cand_opt| {
            const cname = cand_opt orelse continue;
            const shard_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ model_dir, cname }, 0);
            const try_fd = std.c.open(shard_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
            if (try_fd >= 0) {
                fd = try_fd;
                break;
            }
        }
        if (fd < 0) return null;
        errdefer _ = std.c.close(fd);

        var len_bytes: [8]u8 = undefined;
        try preadAll(fd, &len_bytes, 0);
        const hdr_len = std.mem.readInt(u64, &len_bytes, .little);
        if (hdr_len == 0 or hdr_len > 64 * 1024 * 1024) return null;

        const hdr_buf = try a.alloc(u8, @intCast(hdr_len));
        try preadAll(fd, hdr_buf, 8);
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, hdr_buf, .{}) catch return null;
        if (parsed != .object) return null;
        const entry = parsed.object.get("tok_embeddings.weight") orelse return null;
        if (entry != .object) return null;
        const dt_v = entry.object.get("dtype") orelse return null;
        if (dt_v != .string) return null;
        const is_bf16 = if (std.mem.eql(u8, dt_v.string, "F32")) false else if (std.mem.eql(u8, dt_v.string, "BF16")) true else return null;
        const offs_v = entry.object.get("data_offsets") orelse return null;
        if (offs_v != .array or offs_v.array.items.len != 2) return null;
        const s_off: u64 = switch (offs_v.array.items[0]) {
            .integer => |i| if (i >= 0) @intCast(i) else return null,
            else => return null,
        };
        const e_off: u64 = switch (offs_v.array.items[1]) {
            .integer => |i| if (i >= 0) @intCast(i) else return null,
            else => return null,
        };
        const elem_b: u64 = if (is_bf16) 2 else 4;
        const expected: u64 = @as(u64, vocab) * @as(u64, hidden) * elem_b;
        if (e_off <= s_off or e_off - s_off != expected) return null;

        return .{
            .fd = fd,
            .base_off = 8 + hdr_len + s_off,
            .vocab = vocab,
            .hidden = hidden,
            .is_bf16 = is_bf16,
        };
    }

    pub fn readRowF32(d: *const DiskEmbed, tok: u32, dst: []f32) !void {
        if (tok >= d.vocab or dst.len != d.hidden) return error.InvalidTokenId;
        const h: usize = d.hidden;
        if (!d.is_bf16) {
            const row_b: u64 = @as(u64, h) * 4;
            try preadAll(d.fd, std.mem.sliceAsBytes(dst), d.base_off + @as(u64, tok) * row_b);
        } else {
            const row_b: u64 = @as(u64, h) * 2;
            const raw = try gpa.alloc(u16, h);
            defer gpa.free(raw);
            try preadAll(d.fd, std.mem.sliceAsBytes(raw), d.base_off + @as(u64, tok) * row_b);
            for (raw, dst) |b16, *f| f.* = @bitCast(@as(u32, b16) << 16);
        }
    }
};

pub const Model = struct {
    pub const batches_decode = false;

    pub const Embed = struct {
        table: Linear = .{},
        disk: ?*const DiskEmbed = null,
        hidden: c_int,

        pub fn isLoaded(e: *const Embed) bool {
            return e.table.isLoaded() or e.disk != null;
        }
    };

    pub const Layer = struct {
        attention_norm: Array,
        attention: Attention.Weights,
        post_attention_norm: Array,
        post_attention_b: Array,
        post_attention_r: Array,
        ffn_norm: Array,
        mlp: Mlp,
        post_ffn_norm: Array,
        post_ffn_b: Array,
        post_ffn_r: Array,
    };

    pub const Weights = struct {
        embed: Embed,
        layers: []const Layer,
        final_norm: Array,
        head: ErgoHead.Weights,
    };

    pub fn forward(w: *const Weights, shared: *const Shared, g: *Graph, ids: Array, run: run_mod.Run) !run_mod.Out {
        if (run.mode == .batched_rows) return error.BatchedRowsUnsupported;
        sup.Prof.beginStep(run.rows);
        defer sup.Prof.endStep();
        var c = run.ctx(g, shared);
        var memo: Memo = .{ .g = g };
        c.memo = &memo;
        const h_init = try run.input(g, try embedF32(&w.embed, g, ids), ids);
        sup.Prof.mark(.embed, h_init);
        const h = try runLayers(w.layers, shared, g, &c, h_init, run, 0);
        const final = try preNorm(g, h, w.final_norm, shared.eps);
        sup.Prof.mark(.prenorm, final);
        const res = try run.finish(g, &c, final, ErgoHead, &w.head);
        sup.Prof.mark(.lm_head, if (res.logits.ctx != null) res.logits else res.hidden);
        return res;
    }
};

fn runLayers(
    layers: []const Model.Layer,
    shared: *const Shared,
    g: *Graph,
    c: *Ctx,
    h_init: Array,
    run: run_mod.Run,
    span_start: u32,
) !Array {
    var h = h_init;
    var dt = mlx.DtypeTrace.begin("ergo", h, null);

    for (layers, 0..) |*L, i| {
        var lg = g.scope();
        defer lg.deinit();
        c.g = &lg;
        c.layer = @intCast(i);

        const attn_in = try preNorm(&lg, h, L.attention_norm, shared.eps);
        sup.Prof.mark(.prenorm, attn_in);
        const attn_out = try Attention.forward(&L.attention, c, attn_in);
        const h_mid = try sphericalResidual(&lg, h, attn_out, L.post_attention_norm, L.post_attention_b, L.post_attention_r, shared.eps);
        sup.Prof.mark(.attn_res, h_mid);

        const ffn_in = try preNorm(&lg, h_mid, L.ffn_norm, shared.eps);
        sup.Prof.mark(.prenorm, ffn_in);
        const ffn_out = switch (L.mlp) {
            .dense => |*d| try mlp.DenseMlp.forward(d, c, ffn_in),
            .moe => |*mo| try mlp.Moe.forward(mo, c, ffn_in),
        };
        const h_end = try sphericalResidual(&lg, h_mid, ffn_out, L.post_ffn_norm, L.post_ffn_b, L.post_ffn_r, shared.eps);
        sup.Prof.mark(.ffn_res, h_end);

        c.g = g;
        const old_h = h;
        h = try g.keep(h_end);
        g.drop(old_h);
        dt.layer(h, i);
        try run.capture(g, span_start + @as(u32, @intCast(i)), h);
        try run.cadence(i, layers.len, h);
    }

    dt.end(h);
    c.g = g;
    return h;
}

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = config.layout },
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &config.supportsTensor },
    .weights = &.{ .keep_key = &keepKey, .resident_bytes = &residentBytes },
    .spec = &.{ .trunk_weight = &trunkWeight },
};

fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

/// Filters checkpoint tensors for pipeline-parallel spans and drops EXL3 `.mul1` marker scalars.
pub fn keepKey(p: *const abi.Parsed, key_str: abi.Str) callconv(.c) bool {
    const c = config.of(p);
    const key = key_str.slice();
    if (c.is_exl3 and std.mem.endsWith(u8, key, ".mul1")) return false;
    if (!c.has_span) return true;
    if (std.mem.startsWith(u8, key, "layers.")) {
        const rest = key["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
        const layer_idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
        return layer_idx >= c.span_start and layer_idx < c.span_end;
    }
    if (!c.isFirstRank()) return false;
    return std.mem.eql(u8, key, "tok_embeddings.weight") or
        std.mem.eql(u8, key, "norm.weight") or
        std.mem.eql(u8, key, "output.weight") or
        (c.is_exl3 and std.mem.startsWith(u8, key, "output."));
}

/// Bills rank 0's extra LM head memory (FP32 head on MXFP4, or Q4 affine draft head on EXL3) and scales layer bytes across spans.
pub fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    const c = config.of(p);
    const vh: u64 = @as(u64, c.vocab_size) * @as(u64, c.hidden_size);
    const head_extra: u64 = if (c.is_exl3) (vh * 9) / 16 else vh * 2;
    if (!c.has_span) {
        out.* = shards +| head_extra;
        return .ok;
    }
    const embed_head_disk: u64 = if (c.is_exl3) vh * 4 + (vh * 3) / 4 else vh * 6;
    const layers_disk: u64 = if (shards > embed_head_disk) shards - embed_head_disk else shards;
    const local_layers: u64 = @intCast(@as(u128, layers_disk) * c.localLayers() / c.total_layers);
    out.* = if (c.isFirstRank())
        local_layers +| (if (shards > embed_head_disk) embed_head_disk else 0) +| head_extra
    else
        local_layers;
    return .ok;
}

fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    const l = switch (which) {
        .embed => if (m.draft_embed.w.ctx != null) &m.draft_embed else &m.base.weights.embed.table,
        .head => if (m.full_head_draft.w.ctx != null) &m.full_head_draft else &m.base.weights.head.linear,
    };
    if (l.w.ctx == null) return Verdict.refuse(.unsupported, "ergo: trunk weight is resident on rank 0 only");
    sup.trunkWeight(l, out);
    return .ok;
}

pub fn distPlan(p: *const abi.Parsed, hosts: u32, out: [*]abi.LayerSpan, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const total = c.total_layers;
    if (hosts == 0 or hosts > total or hosts > cap) return 0;
    const base = total / hosts;
    const rem = total % hosts;
    var cursor: u32 = 0;
    for (0..hosts) |i| {
        const count: u32 = base + @as(u32, if (i < rem) 1 else 0);
        out[i] = .{ .first = cursor, .count = count };
        cursor += count;
    }
    return hosts;
}

fn embedF32(w: *const Model.Embed, parent: *Graph, ids: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    const sh = ops.shape(ids);
    if (w.disk) |d| {
        const flat = try t.reshape(ids, &.{sh[0] * sh[1]});
        const flat_i32 = if (ops.dtype(flat) == .int32) flat else try t.astype(flat, .int32);
        try ops.eval(flat_i32);
        const n: usize = @intCast(sh[0] * sh[1]);
        const h: usize = @intCast(w.hidden);
        const id_ptr = mlx.mlx_array_data_int32(flat_i32) orelse return error.DiskEmbedIdsNull;
        const out_buf = try gpa.alloc(f32, n * h);
        defer gpa.free(out_buf);
        for (0..n) |i| {
            const raw_id = id_ptr[i];
            if (raw_id < 0) return error.InvalidTokenId;
            try d.readRowF32(@intCast(raw_id), out_buf[i * h ..][0..h]);
        }
        return parent.keep(try t.fromSlice(f32, out_buf, &.{ sh[0], sh[1], w.hidden }));
    }
    const flat = try t.reshape(ids, &.{sh[0] * sh[1]});
    const rows = try sup.gatherRows(&t, &w.table, flat, .float32);
    return parent.keep(try t.reshape(rows, &.{ sh[0], sh[1], w.hidden }));
}

fn preNorm(parent: *Graph, h: Array, w: Array, eps: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const normed = try t.rmsNorm(h, w, eps);
    return parent.keep(try t.astype(normed, .bfloat16));
}

pub fn sphericalResidual(parent: *Graph, res: Array, branch: Array, post_norm_w: Array, gate_b: Array, gate_r: Array, eps: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const br32 = try t.astype(branch, .float32);
    const normed = try t.rmsNorm(br32, post_norm_w, eps);
    return parent.keep(try t.add(try t.mul(gate_b, normed), try t.mul(gate_r, res)));
}

pub fn sphericalGates(scale: Array, s: mlx.mlx_stream) ![2]Array {
    var g = Graph.init(gpa, s);
    defer g.deinit();
    const w = try g.astype(scale, .float32);
    const gb = try g.sigmoid(w);
    const sp = try g.call(mlx.mlx_logaddexp, .{ w, try g.scalar(0.0, .float32) });
    const gr = try g.mul(try g.sqrt(try g.addScalar(gb, 1.0)), try g.exp(try g.mulScalar(sp, -0.5)));
    try ops.evalMany(&.{ gb, gr });
    return .{ g.escape(gb), g.escape(gr) };
}

pub const Loaded = struct {
    base: run_mod.Model(Model),
    layers: []Model.Layer = &.{},
    inv_freq: []f64 = &.{},
    owned: sup.Owned = .{},
    disk_embed: ?DiskEmbed = null,
    /// Optional compact Q8 affine `[V, H]` embedding table on rank 0 for sidecar drafters when `disk_embed` is used.
    draft_embed: Linear = .{},
    /// Unsharded rank-0 draft head for sidecar drafters (`DflashModel`): BF16 `output.weight` on MXFP4 TP rank 0,
    /// or 4-bit affine `gs=64` dequantized-and-quantized `output` on EXL3 rank 0 / SOLO.
    full_head_draft: Linear = .{},
    span_start: u32 = 0,
    span_end: u32 = 0,
    total_layers: u32 = 0,
    has_span: bool = false,

    fn release(m: *Loaded) void {
        if (m.disk_embed) |*d| d.close();
        m.owned.deinit();
        gpa.free(m.layers);
        gpa.free(m.inv_freq);
        m.base.shared.deinit();
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = switch (e) {
            error.UnsupportedQuantizedHead => Verdict.refuse(.unsupported, "ergo: quantized output.weight is unsupported"),
            error.MetalOnly => Verdict.refuse(.unsupported, "ergo: EXL3 kernels require Metal GPU"),
            else => .{ .code = .failed, .why = abi.Str.of(@errorName(e)) },
        };
        return null;
    };
}

fn loadF32(r: *sup.Reader, o: *sup.Owned, full: []const u8) !Array {
    const raw = try r.need(full);
    if (ops.dtype(raw) == .float32) {
        errdefer _ = mlx.mlx_array_free(raw);
        try o.own(raw);
        return raw;
    }
    defer _ = mlx.mlx_array_free(raw);
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    const f32_arr = try g.astype(raw, .float32);
    try ops.eval(f32_arr);
    const owned = g.escape(f32_arr);
    errdefer _ = mlx.mlx_array_free(owned);
    try o.own(owned);
    return owned;
}

fn loadF32Slice0(r: *sup.Reader, o: *sup.Owned, full: []const u8, start: c_int, end: c_int) !Array {
    const raw = try r.need(full);
    defer _ = mlx.mlx_array_free(raw);
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    const sliced = try g.sliceAxis(raw, 0, start, end);
    const out = if (ops.dtype(sliced) == .float32) try g.contiguous(sliced) else try g.contiguous(try g.astype(sliced, .float32));
    try ops.eval(out);
    const owned = g.escape(out);
    errdefer _ = mlx.mlx_array_free(owned);
    try o.own(owned);
    return owned;
}

fn loadSpherical(r: *sup.Reader, o: *sup.Owned, full: []const u8) ![2]Array {
    const scale = try r.need(full);
    defer _ = mlx.mlx_array_free(scale);
    const pair = try sphericalGates(scale, r.s);
    var b_owned = false;
    var r_owned = false;
    errdefer {
        if (!b_owned) _ = mlx.mlx_array_free(pair[0]);
        if (!r_owned) _ = mlx.mlx_array_free(pair[1]);
    }
    try o.own(pair[0]);
    b_owned = true;
    try o.own(pair[1]);
    r_owned = true;
    return pair;
}

fn loadRouter(r: *sup.Reader, o: *sup.Owned, full: []const u8, hidden: u32, experts: u32) !Array {
    const raw = try r.need(full);
    defer _ = mlx.mlx_array_free(raw);
    const sh = ops.shape(raw);
    if (sh.len != 2 or sh[0] != @as(c_int, @intCast(hidden)) or sh[1] != @as(c_int, @intCast(experts)))
        return error.InvalidRouterShape;
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    // Preserve native BF16 transposed `[E, H]` (saves 252 MiB/rank & 2x router DRAM BW with FP32 dot accumulation).
    const out_w = if (ops.dtype(raw) == .bfloat16)
        try g.contiguous(try g.transpose(raw, &.{ 1, 0 }))
    else
        try g.contiguous(try g.astype(raw, .float32));
    try ops.eval(out_w);
    const owned = g.escape(out_w);
    errdefer _ = mlx.mlx_array_free(owned);
    try o.own(owned);
    return owned;
}

fn loadRawInOut(r: *sup.Reader, o: *sup.Owned, full: []const u8, in_dim: u32, out_dim: u32, slice_axis: ?usize, slice_start: c_int, slice_end: c_int) !Linear {
    const raw = try r.need(full);
    const sh = ops.shape(raw);
    if (sh.len != 2 or sh[0] != @as(c_int, @intCast(in_dim)) or sh[1] != @as(c_int, @intCast(out_dim))) {
        _ = mlx.mlx_array_free(raw);
        return error.InvalidSharedExpertShape;
    }
    if (slice_axis) |ax| {
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const sliced = try g.contiguous(try g.sliceAxis(raw, ax, slice_start, slice_end));
        try ops.eval(sliced);
        const owned = g.escape(sliced);
        errdefer _ = mlx.mlx_array_free(owned);
        try o.own(owned);
        return .{ .w = owned };
    }
    var owned = false;
    errdefer if (!owned) {
        _ = mlx.mlx_array_free(raw);
    };
    try o.own(raw);
    owned = true;
    return .{ .w = raw };
}

fn loadExpertBank(r: *sup.Reader, o: *sup.Owned, base: []const u8, in_dim: u32, experts: u32, out_dim: u32, slice_axis: ?c_int, tp_rank: u32, tp_size: u32) !Bank {
    var nb: [256]u8 = undefined;
    const raw_w = try r.need(base);
    defer _ = mlx.mlx_array_free(raw_w);
    const raw_s = try r.need(try std.fmt.bufPrint(&nb, "{s}_scale", .{base}));

    const wsh = ops.shape(raw_w);
    const ssh = ops.shape(raw_s);
    if (wsh.len != 3 or ssh.len != 3) {
        _ = mlx.mlx_array_free(raw_s);
        return error.InvalidExpertShape;
    }
    if (ops.dtype(raw_w) != .uint8 or ops.dtype(raw_s) != .uint8) {
        _ = mlx.mlx_array_free(raw_s);
        return error.InvalidExpertDtype;
    }
    if (in_dim % 32 != 0) {
        _ = mlx.mlx_array_free(raw_s);
        return error.InvalidExpertShape;
    }
    if (wsh[0] != @as(c_int, @intCast(experts)) or wsh[1] != @as(c_int, @intCast(out_dim)) or wsh[2] != @as(c_int, @intCast(in_dim / 2))) {
        _ = mlx.mlx_array_free(raw_s);
        return error.InvalidExpertShape;
    }
    if (ssh[0] != wsh[0] or ssh[1] != wsh[1] or ssh[2] != @as(c_int, @intCast(in_dim / 32))) {
        _ = mlx.mlx_array_free(raw_s);
        return error.InvalidExpertShape;
    }

    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    var w_part = raw_w;
    var s_part = raw_s;
    const sliced = slice_axis != null and tp_size > 1;
    if (sliced) {
        const ax = slice_axis.?;
        if (ax == 1) {
            const out_local: c_int = @intCast(out_dim / tp_size);
            const lo: c_int = @as(c_int, @intCast(tp_rank)) * out_local;
            w_part = try g.sliceAxis(raw_w, 1, lo, lo + out_local);
            s_part = try g.sliceAxis(raw_s, 1, lo, lo + out_local);
        } else if (ax == 2) {
            const in_local = in_dim / tp_size;
            if (in_local % 32 != 0) {
                _ = mlx.mlx_array_free(raw_s);
                return error.InvalidExpertShape;
            }
            const w_step: c_int = @intCast(in_local / 2);
            const s_step: c_int = @intCast(in_local / 32);
            const rk: c_int = @intCast(tp_rank);
            w_part = try g.sliceAxis(raw_w, 2, rk * w_step, (rk + 1) * w_step);
            s_part = try g.sliceAxis(raw_s, 2, rk * s_step, (rk + 1) * s_step);
        } else {
            _ = mlx.mlx_array_free(raw_s);
            return error.InvalidExpertShape;
        }
    }

    const w_u32 = try g.call(mlx.mlx_view, .{ try g.contiguous(w_part), mlx.mlx_dtype.uint32 });
    const s_out = if (sliced) try g.contiguous(s_part) else raw_s;
    if (sliced) {
        try ops.evalMany(&.{ w_u32, s_out });
        _ = mlx.mlx_array_free(raw_s);
    } else {
        try ops.eval(w_u32);
    }
    const owned_w = g.escape(w_u32);
    const owned_s = if (sliced) g.escape(s_out) else raw_s;
    var w_owned = false;
    var s_owned = false;
    errdefer {
        if (!w_owned) _ = mlx.mlx_array_free(owned_w);
        if (!s_owned) _ = mlx.mlx_array_free(owned_s);
    }
    try o.own(owned_w);
    w_owned = true;
    try o.own(owned_s);
    s_owned = true;
    return .{
        .w = owned_w,
        .s = owned_s,
        .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 },
    };
}

fn loadHeadF32(r: *sup.Reader, o: *sup.Owned, vocab_start: c_int, vocab_end: c_int, keep_full_bf16: ?*Linear) !Linear {
    const raw_ref = r.src.tensor("output.weight");
    if (raw_ref.ctx == null) return error.MissingWeight;
    if (r.has("output.scales") or r.has("output.biases")) return error.UnsupportedQuantizedHead;
    switch (ops.dtype(.{ .ctx = raw_ref.ctx })) {
        .bfloat16, .float16, .float32 => {},
        else => return error.UnsupportedQuantizedHead,
    }
    const head = try r.table("output");
    const full_rows = ops.shape(head.w)[0];
    const is_slice = vocab_start != 0 or vocab_end != full_rows;
    if (!is_slice and ops.dtype(head.w) == .float32) {
        errdefer _ = mlx.mlx_array_free(head.w);
        try o.own(head.w);
        return head;
    }
    var owned_full = false;
    defer if (!owned_full) {
        _ = mlx.mlx_array_free(head.w);
    };
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    const src_w = if (is_slice) try g.sliceAxis(head.w, 0, vocab_start, vocab_end) else head.w;
    const f32_w = if (ops.dtype(src_w) == .float32) try g.contiguous(src_w) else try g.contiguous(try g.astype(src_w, .float32));
    try ops.eval(f32_w);
    const owned = g.escape(f32_w);
    errdefer _ = mlx.mlx_array_free(owned);
    try o.own(owned);
    if (is_slice) {
        if (keep_full_bf16) |dst| {
            try ops.eval(head.w);
            try o.own(head.w);
            owned_full = true;
            dst.* = head;
        }
    }
    return .{ .w = owned };
}

const Exl3ExpertShard = enum { none, out_slice, in_slice, expert_slice };

/// Loads per-expert EXL3 tensors `<base>.<e>.{trellis,suh,svh}` (`e = 0..experts-1`), bitcasts `I16 -> U16`,
/// applies 128-aligned TP slicing or EP expert-range slicing when sharded, and stacks into `[E_local, in_local/16, out_local/16, n]`.
/// Under TP/EP, stacks in 32-expert batches so raw unsliced source buffers are freed incrementally.
fn loadExl3ExpertBank(
    r: *sup.Reader,
    o: *sup.Owned,
    base: []const u8,
    in_dim: u32,
    experts: u32,
    out_dim: u32,
    shard: Exl3ExpertShard,
    tp_rank: u32,
    tp_size: u32,
    tile_major: bool,
) !sushi_exl3.Proj {
    if (in_dim == 0 or out_dim == 0 or experts == 0 or in_dim % 128 != 0 or out_dim % 128 != 0)
        return error.InvalidExl3Shape;
    var s0: c_int = 0;
    var s1: c_int = 0;
    var e_start: u32 = 0;
    var e_end: u32 = experts;
    switch (shard) {
        .none => {},
        .out_slice => {
            const local = out_dim / tp_size;
            if (out_dim % tp_size != 0 or local % 128 != 0) return error.InvalidExl3Slice;
            s0 = @intCast(tp_rank * local);
            s1 = s0 + @as(c_int, @intCast(local));
        },
        .in_slice => {
            const local = in_dim / tp_size;
            if (in_dim % tp_size != 0 or local % 128 != 0) return error.InvalidExl3Slice;
            s0 = @intCast(tp_rank * local);
            s1 = s0 + @as(c_int, @intCast(local));
        },
        .expert_slice => {
            if (experts % tp_size != 0) return error.InvalidExl3Slice;
            const local_e = experts / tp_size;
            e_start = tp_rank * local_e;
            e_end = e_start + local_e;
        },
    }

    var nb: [256]u8 = undefined;
    if (shard == .expert_slice) {
        for (0..experts) |ei| {
            const e: u32 = @intCast(ei);
            if (e >= e_start and e < e_end) continue;
            for ([_][]const u8{ "trellis", "suh", "svh" }) |suf| {
                const raw = r.src.tensor(try std.fmt.bufPrint(&nb, "{s}.{d}.{s}", .{ base, e, suf }));
                if (raw.ctx != null) _ = r.src.releaseTensor(raw);
            }
        }
    }

    const batch_sz: u32 = if (shard == .none) experts else 32;
    const chunk_tr = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(chunk_tr);
    const chunk_su = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(chunk_su);
    const chunk_sv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(chunk_sv);

    var bank_n: c_int = 0;
    var e0: u32 = e_start;
    while (e0 < e_end) : (e0 += batch_sz) {
        const e1 = @min(e_end, e0 + batch_sz);
        {
            var bg = Graph.init(gpa, r.s);
            defer bg.deinit();
            const tr_v = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(tr_v);
            const su_v = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(su_v);
            const sv_v = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(sv_v);

            var e = e0;
            while (e < e1) : (e += 1) {
                const raw_tr = try bg.adopt(try r.need(try std.fmt.bufPrint(&nb, "{s}.{d}.trellis", .{ base, e })));
                const raw_su = try bg.adopt(try r.need(try std.fmt.bufPrint(&nb, "{s}.{d}.suh", .{ base, e })));
                const raw_sv = try bg.adopt(try r.need(try std.fmt.bufPrint(&nb, "{s}.{d}.svh", .{ base, e })));

                const tsh = ops.shape(raw_tr);
                if (tsh.len != 3 or tsh[0] != @as(c_int, @intCast(in_dim / 16)) or tsh[1] != @as(c_int, @intCast(out_dim / 16)) or tsh[2] <= 0)
                    return error.InvalidExl3Shape;
                if (sushi_exl3.format.kFromPackedDim(@intCast(tsh[2])) == null) return error.InvalidExl3Rate;
                if (bank_n == 0) bank_n = tsh[2] else if (tsh[2] != bank_n) return error.Exl3MixedExpertRate;

                const sush = ops.shape(raw_su);
                const svsh = ops.shape(raw_sv);
                if (sush.len != 1 or sush[0] != @as(c_int, @intCast(in_dim)))
                    return error.InvalidExl3Shape;
                if (svsh.len != 1 or svsh[0] != @as(c_int, @intCast(out_dim)))
                    return error.InvalidExl3Shape;
                const su_f16 = switch (ops.dtype(raw_su)) {
                    .float16 => raw_su,
                    .bfloat16, .float32 => try bg.astype(raw_su, .float16),
                    else => return error.InvalidExl3Dtype,
                };
                const sv_f16 = switch (ops.dtype(raw_sv)) {
                    .float16 => raw_sv,
                    .bfloat16, .float32 => try bg.astype(raw_sv, .float16),
                    else => return error.InvalidExl3Dtype,
                };

                const tr_sliced = switch (shard) {
                    .none, .expert_slice => raw_tr,
                    .out_slice => try bg.sliceAxis(raw_tr, 1, @divExact(s0, 16), @divExact(s1, 16)),
                    .in_slice => try bg.sliceAxis(raw_tr, 0, @divExact(s0, 16), @divExact(s1, 16)),
                };
                const tr_u16 = switch (ops.dtype(raw_tr)) {
                    .uint16 => try bg.contiguous(tr_sliced),
                    .int16 => try bg.call(mlx.mlx_view, .{ try bg.contiguous(tr_sliced), mlx.mlx_dtype.uint16 }),
                    else => return error.InvalidExl3Dtype,
                };
                const tr_part = if (tile_major) blk_tm: {
                    const psh = ops.shape(tr_u16);
                    const it = psh[0];
                    const ot = psh[1];
                    const nn = psh[2];
                    const r4 = try bg.reshape(tr_u16, &.{ it, @divExact(ot, 2), 2, nn });
                    const tr4 = try bg.contiguous(try bg.transpose(r4, &.{ 1, 0, 2, 3 }));
                    break :blk_tm try bg.reshape(tr4, &.{ it, ot, nn });
                } else tr_u16;
                const su_part = switch (shard) {
                    .none, .out_slice, .expert_slice => su_f16,
                    .in_slice => try bg.sliceAxis(su_f16, 0, s0, s1),
                };
                const sv_part = switch (shard) {
                    .none, .in_slice, .expert_slice => sv_f16,
                    .out_slice => try bg.sliceAxis(sv_f16, 0, s0, s1),
                };
                try mlx.check(mlx.mlx_vector_array_append_value(tr_v, tr_part));
                try mlx.check(mlx.mlx_vector_array_append_value(su_v, su_part));
                try mlx.check(mlx.mlx_vector_array_append_value(sv_v, sv_part));
            }

            const ctr = try bg.call(mlx.mlx_stack_axis, .{ tr_v, @as(c_int, 0) });
            const csu = try bg.call(mlx.mlx_stack_axis, .{ su_v, @as(c_int, 0) });
            const csv = try bg.call(mlx.mlx_stack_axis, .{ sv_v, @as(c_int, 0) });
            try ops.evalMany(&.{ ctr, csu, csv });
            try mlx.check(mlx.mlx_vector_array_append_value(chunk_tr, ctr));
            try mlx.check(mlx.mlx_vector_array_append_value(chunk_su, csu));
            try mlx.check(mlx.mlx_vector_array_append_value(chunk_sv, csv));
        }
        if (shard != .none) _ = mlx.mlx_clear_cache();
    }

    if (mlx.mlx_vector_array_size(chunk_tr) == 1) {
        var out_tr = mlx.mlx_array_new();
        var out_su = mlx.mlx_array_new();
        var out_sv = mlx.mlx_array_new();
        var got = false;
        errdefer if (!got) {
            _ = mlx.mlx_array_free(out_tr);
            _ = mlx.mlx_array_free(out_su);
            _ = mlx.mlx_array_free(out_sv);
        };
        try mlx.check(mlx.mlx_vector_array_get(&out_tr, chunk_tr, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out_su, chunk_su, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out_sv, chunk_sv, 0));
        got = true;
        _ = mlx.mlx_clear_cache();
        return o.takeExl3Proj(out_tr, out_su, out_sv);
    }

    var fg = Graph.init(gpa, r.s);
    defer fg.deinit();
    const ftr = try fg.call(mlx.mlx_concatenate_axis, .{ chunk_tr, @as(c_int, 0) });
    const fsu = try fg.call(mlx.mlx_concatenate_axis, .{ chunk_su, @as(c_int, 0) });
    const fsv = try fg.call(mlx.mlx_concatenate_axis, .{ chunk_sv, @as(c_int, 0) });
    try ops.evalMany(&.{ ftr, fsu, fsv });
    _ = mlx.mlx_clear_cache();
    return o.takeExl3Proj(fg.escape(ftr), fg.escape(fsu), fg.escape(fsv));
}

/// Builds a compact 4-bit affine `gs=64` full-vocab `[V, H]` draft head from EXL3 `output.{trellis,suh,svh}`
/// on rank 0 by dequantizing vocab chunks of 4096 rows through `sushi_exl3.linear.linear` over `eye(H)`.
fn buildExl3DraftHeadQ4(
    s: mlx.mlx_stream,
    o: *sup.Owned,
    raw_tr: Array,
    raw_su: Array,
    raw_sv: Array,
    hidden: u32,
    vocab: u32,
) !Linear {
    const h_c: c_int = @intCast(hidden);
    const v_c: c_int = @intCast(vocab);
    const chunk_v: c_int = @min(v_c, 4096);

    const wv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(wv);
    const sv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(sv);
    const bv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bv);

    {
        var g_eye = Graph.init(gpa, s);
        defer g_eye.deinit();
        const idx = try g_eye.arange(0, @floatFromInt(hidden), 1, .int32);
        const row_i = try g_eye.reshape(idx, &.{ h_c, 1 });
        const col_i = try g_eye.reshape(idx, &.{ 1, h_c });
        const eye_h = try g_eye.astype(try g_eye.equal(row_i, col_i), .bfloat16);
        const tr_u16 = switch (ops.dtype(raw_tr)) {
            .uint16 => try g_eye.contiguous(raw_tr),
            .int16 => try g_eye.call(mlx.mlx_view, .{ try g_eye.contiguous(raw_tr), mlx.mlx_dtype.uint16 }),
            else => return error.InvalidExl3Dtype,
        };
        const su_full = try g_eye.expandDims(try g_eye.contiguous(raw_su), 0);
        try ops.evalMany(&.{ eye_h, tr_u16, su_full });

        var v0: c_int = 0;
        while (v0 < v_c) : (v0 += chunk_v) {
            const v1 = @min(v_c, v0 + chunk_v);
            {
                var cg = Graph.init(gpa, s);
                defer cg.deinit();
                const tr_c = try cg.expandDims(try cg.contiguous(try cg.sliceAxis(tr_u16, 1, @divExact(v0, 16), @divExact(v1, 16))), 0);
                const sv_c = try cg.expandDims(try cg.contiguous(try cg.sliceAxis(raw_sv, 0, v0, v1)), 0);
                const proj_c: sushi_exl3.Proj = .{ .trellis = tr_c, .suh = su_full, .svh = sv_c };
                const w_in_out = try cg.adopt(try sushi_exl3.linear.linear(s, eye_h, proj_c, .mul1));
                const w_out_in = try cg.contiguous(try cg.transpose(w_in_out, &.{ 1, 0 }));

                var triple = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(triple);
                try mlx.check(mlx.mlx_quantize(
                    &triple,
                    w_out_in,
                    mlx.mlx_optional_int.some(64),
                    mlx.mlx_optional_int.some(4),
                    "affine",
                    .{},
                    s,
                ));
                if (mlx.mlx_vector_array_size(triple) != 3) return error.UnexpectedQuantizeOutput;
                var parts = [3]Array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
                defer for (parts) |p| {
                    _ = mlx.mlx_array_free(p);
                };
                for (&parts, 0..) |*p, k| try mlx.check(mlx.mlx_vector_array_get(p, triple, k));
                try ops.evalMany(&parts);
                try mlx.check(mlx.mlx_vector_array_append_value(wv, parts[0]));
                try mlx.check(mlx.mlx_vector_array_append_value(sv, parts[1]));
                try mlx.check(mlx.mlx_vector_array_append_value(bv, parts[2]));
            }
            if (v_c > chunk_v) _ = mlx.mlx_clear_cache();
        }
    }

    var fg = Graph.init(gpa, s);
    defer fg.deinit();
    const qw = try fg.call(mlx.mlx_concatenate_axis, .{ wv, @as(c_int, 0) });
    const qs = try fg.call(mlx.mlx_concatenate_axis, .{ sv, @as(c_int, 0) });
    const qb = try fg.call(mlx.mlx_concatenate_axis, .{ bv, @as(c_int, 0) });
    try ops.evalMany(&.{ qw, qs, qb });
    const arrs = [3]Array{ fg.escape(qw), fg.escape(qs), fg.escape(qb) };
    var owned_n: usize = 0;
    errdefer for (arrs[owned_n..]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (arrs) |a| {
        try o.own(a);
        owned_n += 1;
    }
    _ = mlx.mlx_clear_cache();
    return .{
        .w = arrs[0],
        .s = arrs[1],
        .b = arrs[2],
        .bits = 4,
        .group_size = 64,
        .mode = .affine,
    };
}

fn loadHeadExl3(
    r: *sup.Reader,
    o: *sup.Owned,
    hidden: u32,
    vocab: u32,
    vocab_start: c_int,
    vocab_end: c_int,
    build_draft_q4: ?*Linear,
) !Linear {
    if (hidden == 0 or vocab == 0 or hidden % 128 != 0 or vocab % 128 != 0) return error.InvalidExl3Shape;
    const v_c: c_int = @intCast(vocab);
    if (vocab_start < 0 or vocab_end <= vocab_start or vocab_end > v_c or
        @rem(vocab_start, 128) != 0 or @rem(vocab_end, 128) != 0)
        return error.InvalidExl3Slice;

    const raw_tr = try r.need("output.trellis");
    defer _ = mlx.mlx_array_free(raw_tr);
    const raw_su = try r.need("output.suh");
    defer _ = mlx.mlx_array_free(raw_su);
    const raw_sv = try r.need("output.svh");
    defer _ = mlx.mlx_array_free(raw_sv);

    const tsh = ops.shape(raw_tr);
    if (tsh.len != 3 or tsh[0] != @as(c_int, @intCast(hidden / 16)) or tsh[1] != @as(c_int, @intCast(vocab / 16)) or tsh[2] <= 0)
        return error.InvalidExl3Shape;
    if (sushi_exl3.format.kFromPackedDim(@intCast(tsh[2])) == null) return error.InvalidExl3Rate;
    const sush = ops.shape(raw_su);
    const svsh = ops.shape(raw_sv);
    if (sush.len != 1 or sush[0] != @as(c_int, @intCast(hidden)) or ops.dtype(raw_su) != .float16)
        return error.InvalidExl3Shape;
    if (svsh.len != 1 or svsh[0] != v_c or ops.dtype(raw_sv) != .float16)
        return error.InvalidExl3Shape;

    if (build_draft_q4) |dst| {
        dst.* = try buildExl3DraftHeadQ4(r.s, o, raw_tr, raw_su, raw_sv, hidden, vocab);
    }

    const is_slice = vocab_start != 0 or vocab_end != v_c;
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    const tr_u16 = switch (ops.dtype(raw_tr)) {
        .uint16 => try g.contiguous(raw_tr),
        .int16 => try g.call(mlx.mlx_view, .{ try g.contiguous(raw_tr), mlx.mlx_dtype.uint16 }),
        else => return error.InvalidExl3Dtype,
    };
    const tr_sel = if (is_slice) try g.sliceAxis(tr_u16, 1, @divExact(vocab_start, 16), @divExact(vocab_end, 16)) else tr_u16;
    const sv_sel = if (is_slice) try g.sliceAxis(raw_sv, 0, vocab_start, vocab_end) else raw_sv;
    const tr = try g.expandDims(try g.contiguous(tr_sel), 0);
    const su = try g.expandDims(try g.contiguous(raw_su), 0);
    const sv = try g.expandDims(try g.contiguous(sv_sel), 0);
    try ops.evalMany(&.{ tr, su, sv });
    return .{ .exl3 = try o.takeExl3Proj(g.escape(tr), g.escape(su), g.escape(sv)) };
}

fn envBool(name: [*:0]const u8) ?bool {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    if (s.len == 0) return null;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return null;
}

fn envU64(name: [*:0]const u8) ?u64 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return null;
    return std.fmt.parseInt(u64, s, 10) catch null;
}

/// Builds a compact 4-bit or 8-bit affine `gs=64` `[V, H]` embedding table on rank 0 directly from `DiskEmbed`
/// in 4096-row chunks (avoids ever materializing the full 8.0 GiB F32 table in GPU memory).
fn buildDiskDraftEmbedQuant(s: mlx.mlx_stream, o: *sup.Owned, d: *const DiskEmbed, bits: c_int) !Linear {
    const chunk_v: u32 = @min(d.vocab, 4096);
    const h: usize = d.hidden;
    const row_buf = try gpa.alloc(f32, @as(usize, chunk_v) * h);
    defer gpa.free(row_buf);

    const wv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(wv);
    const sv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(sv);
    const bv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bv);

    var v0: u32 = 0;
    while (v0 < d.vocab) : (v0 += chunk_v) {
        const rows: u32 = @min(chunk_v, d.vocab - v0);
        for (0..rows) |r_i| {
            try d.readRowF32(v0 + @as(u32, @intCast(r_i)), row_buf[r_i * h ..][0..h]);
        }
        {
            var cg = Graph.init(gpa, s);
            defer cg.deinit();
            const f32_c = try cg.fromSlice(f32, row_buf[0 .. @as(usize, rows) * h], &.{ @intCast(rows), @intCast(h) });
            const bf16_c = try cg.astype(f32_c, .bfloat16);
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(
                &triple,
                bf16_c,
                mlx.mlx_optional_int.some(64),
                mlx.mlx_optional_int.some(bits),
                "affine",
                .{},
                s,
            ));
            if (mlx.mlx_vector_array_size(triple) != 3) return error.UnexpectedQuantizeOutput;
            var parts = [3]Array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            defer for (parts) |p| {
                _ = mlx.mlx_array_free(p);
            };
            for (&parts, 0..) |*p, k| try mlx.check(mlx.mlx_vector_array_get(p, triple, k));
            try ops.evalMany(&parts);
            try mlx.check(mlx.mlx_vector_array_append_value(wv, parts[0]));
            try mlx.check(mlx.mlx_vector_array_append_value(sv, parts[1]));
            try mlx.check(mlx.mlx_vector_array_append_value(bv, parts[2]));
        }
        _ = mlx.mlx_clear_cache();
    }

    var fg = Graph.init(gpa, s);
    defer fg.deinit();
    const qw = try fg.call(mlx.mlx_concatenate_axis, .{ wv, @as(c_int, 0) });
    const qs = try fg.call(mlx.mlx_concatenate_axis, .{ sv, @as(c_int, 0) });
    const qb = try fg.call(mlx.mlx_concatenate_axis, .{ bv, @as(c_int, 0) });
    try ops.evalMany(&.{ qw, qs, qb });
    const arrs = [3]Array{ fg.escape(qw), fg.escape(qs), fg.escape(qb) };
    var owned_n: usize = 0;
    errdefer for (arrs[owned_n..]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (arrs) |a| {
        try o.own(a);
        owned_n += 1;
    }
    _ = mlx.mlx_clear_cache();
    return .{
        .w = arrs[0],
        .s = arrs[1],
        .b = arrs[2],
        .bits = @intCast(bits),
        .group_size = 64,
        .mode = .affine,
    };
}

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    if (ctx.span) |sp| {
        if (sp.first != c.span_start or sp.count != c.localLayers()) return error.SpanMismatch;
    }
    const dist_opt: ?abi.DistOps = if (ctx.distOps()) |d| (if (d.world_size > 1) d.* else null) else null;
    const tp = dist_opt != null;
    const tp_rank: u32 = if (dist_opt) |d| d.rank else 0;
    const tp_size: u32 = if (dist_opt) |d| d.world_size else 1;
    if (tp) {
        if (c.has_span) return error.UnsupportedHybridDist;
        if (!config.supportsTensor(ctx.parsed, tp_size) or tp_rank >= tp_size) return error.DistShardUneven;
    }
    var r = try sup.Reader.open(ctx);
    if (c.is_exl3 and !mlx.streamIsGpu(r.s)) return error.MetalOnly;

    // Bound MLX's Metal buffer pool BEFORE loading layers so TP2 never hoards GiB of freed staging buffers.
    const cache_limit_mb: ?u64 = envU64("ERGO_CACHE_LIMIT_MB") orelse if (tp and tp_size == 2 and c.is_exl3) @as(u64, 256) else null;
    if (cache_limit_mb) |mb| {
        var old_cap: usize = 0;
        _ = mlx.mlx_set_cache_limit(&old_cap, @intCast(mb * 1024 * 1024));
        kit.log.info("[ergo] MLX cache limit set to {d} MB (was {d} MB)\n", .{ mb, old_cap >> 20 });
    }

    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    m.* = .{
        .base = .{
            .weights = undefined,
            .shared = Shared.init(c.rms_norm_eps, c.rms_norm_eps),
            .a = gpa,
            .s = r.s,
            .placeholders = ctx.parsed.placeholder_ids,
        },
        .span_start = c.span_start,
        .span_end = c.span_end,
        .total_layers = c.total_layers,
        .has_span = c.has_span,
    };
    errdefer m.release();

    const o = &m.owned;
    const ones_h = blk: {
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const ones = try g.ones(&.{@intCast(c.hidden_size)}, .float32);
        try ops.eval(ones);
        const owned = g.escape(ones);
        errdefer _ = mlx.mlx_array_free(owned);
        try o.own(owned);
        break :blk owned;
    };

    m.inv_freq = try gpa.alloc(f64, c.head_dim / 2);
    attention_mod.fillInvFreq(m.inv_freq, c.head_dim, c.rope_theta);

    const local_heads: u32 = c.num_attention_heads / tp_size;
    const local_kv_heads: u32 = c.num_key_value_heads / tp_size;
    const q_local: c_int = @intCast(local_heads * c.head_dim);
    const kv_local: c_int = @intCast(local_kv_heads * c.head_dim);
    const k_base: c_int = @intCast(c.num_attention_heads * c.head_dim);
    const v_base: c_int = k_base + @as(c_int, @intCast(c.num_key_value_heads * c.head_dim));
    const rk_i: c_int = @intCast(tp_rank);

    const qkv_out: u32 = (c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim;
    const attn_dim: u32 = c.num_attention_heads * c.head_dim;

    m.layers = try gpa.alloc(Model.Layer, c.localLayers());
    var nb: [256]u8 = undefined;
    for (m.layers, 0..) |*L, local_i| {
        const global_i: usize = @as(usize, c.span_start) + local_i;
        const global = c.isGlobalLayer(global_i);
        const wqkv = if (c.is_exl3) blk: {
            const base = try std.fmt.bufPrint(&nb, "layers.{d}.attention.wqkv", .{global_i});
            break :blk if (tp)
                try r.projExl3QkvSlice(
                    o,
                    base,
                    c.hidden_size,
                    qkv_out,
                    rk_i * q_local,
                    (rk_i + 1) * q_local,
                    k_base + rk_i * kv_local,
                    k_base + (rk_i + 1) * kv_local,
                    v_base + rk_i * kv_local,
                    v_base + (rk_i + 1) * kv_local,
                )
            else
                try r.projExl3(o, base, c.hidden_size, qkv_out);
        } else blk: {
            const lin = if (tp)
                try r.projQkvSlice(
                    try std.fmt.bufPrint(&nb, "layers.{d}.attention.wqkv", .{global_i}),
                    rk_i * q_local,
                    (rk_i + 1) * q_local,
                    k_base + rk_i * kv_local,
                    k_base + (rk_i + 1) * kv_local,
                    v_base + rk_i * kv_local,
                    v_base + (rk_i + 1) * kv_local,
                )
            else
                try r.proj(try std.fmt.bufPrint(&nb, "layers.{d}.attention.wqkv", .{global_i}), c.hidden_size);
            try o.linear(lin);
            break :blk lin;
        };
        const wo = if (c.is_exl3) blk: {
            const base = try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo", .{global_i});
            break :blk if (tp)
                try r.projExl3InSlice(o, base, attn_dim, c.hidden_size, rk_i * q_local, (rk_i + 1) * q_local)
            else
                try r.projExl3(o, base, attn_dim, c.hidden_size);
        } else blk: {
            const lin = if (tp)
                try r.projColSlice(
                    try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo", .{global_i}),
                    rk_i * q_local,
                    (rk_i + 1) * q_local,
                )
            else
                try r.proj(try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo", .{global_i}), attn_dim);
            try o.linear(lin);
            break :blk lin;
        };
        const q_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.attention.q_norm.weight", .{global_i}));
        const k_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.attention.k_norm.weight", .{global_i}));

        const attn_gates = try loadSpherical(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_residual.scale", .{global_i}));
        const ffn_gates = try loadSpherical(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.post_ffn_residual.scale", .{global_i}));

        const layer_mlp: Mlp = if (c.isDenseLayer(global_i)) blk: {
            const dense_local: c_int = @intCast(c.first_dense_intermediate_size / tp_size);
            const up = if (c.is_exl3) ublk: {
                const base = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up", .{global_i});
                break :ublk if (tp)
                    try r.projExl3OutSlice(o, base, c.hidden_size, c.first_dense_intermediate_size, rk_i * dense_local, (rk_i + 1) * dense_local)
                else
                    try r.projExl3(o, base, c.hidden_size, c.first_dense_intermediate_size);
            } else ublk: {
                const lin = if (tp)
                    try r.projRowSlice(
                        try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up", .{global_i}),
                        rk_i * dense_local,
                        (rk_i + 1) * dense_local,
                    )
                else
                    try r.proj(try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up", .{global_i}), c.hidden_size);
                try o.linear(lin);
                break :ublk lin;
            };
            const down = if (c.is_exl3) dblk: {
                const base = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down", .{global_i});
                break :dblk if (tp)
                    try r.projExl3InSlice(o, base, c.first_dense_intermediate_size, c.hidden_size, rk_i * dense_local, (rk_i + 1) * dense_local)
                else
                    try r.projExl3(o, base, c.first_dense_intermediate_size, c.hidden_size);
            } else dblk: {
                const lin = if (tp)
                    try r.projColSlice(
                        try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down", .{global_i}),
                        rk_i * dense_local,
                        (rk_i + 1) * dense_local,
                    )
                else
                    try r.proj(try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down", .{global_i}), c.first_dense_intermediate_size);
                try o.linear(lin);
                break :dblk lin;
            };
            break :blk .{ .dense = .{ .up = up, .down = down, .dist = dist_opt } };
        } else blk: {
            const router_w = try loadRouter(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.gate_kernel", .{global_i}), c.hidden_size, c.num_experts);
            const router_bias = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.router_bias", .{global_i}));
            const ep_cand = c.is_exl3 and tp and (c.num_experts % tp_size == 0) and
                (c.num_experts / tp_size <= sushi_exl3.sorted_windows.GPU_WINDOW_MAX_EXPERTS) and
                sushi_exl3.kernels.gemmWindowAligned() and
                c.hidden_size >= 128 and (c.hidden_size % 128 == 0) and (c.moe_intermediate_size % 128 == 0) and
                c.num_experts_per_tok >= 1 and c.num_experts_per_tok <= 16 and
                sushi_exl3.kernels.oneRowCoopServes(@intCast(c.hidden_size / 16), @intCast(c.moe_intermediate_size / 16)) and
                sushi_exl3.kernels.oneRowCoopServes(@intCast(c.moe_intermediate_size / 16), @intCast(c.hidden_size / 16));
            const use_ep = ep_cand and (envBool("ERGO_EXPERT_PARALLEL") orelse true);
            const local_inter: u32 = if (use_ep) c.moe_intermediate_size else c.moe_intermediate_size / tp_size;
            const can_tm = c.is_exl3 and (c.hidden_size % 128 == 0) and (local_inter % 128 == 0) and
                sushi_exl3.kernels.oneRowCoopServes(@intCast(c.hidden_size / 16), @intCast(local_inter / 16)) and
                sushi_exl3.kernels.oneRowCoopServes(@intCast(local_inter / 16), @intCast(c.hidden_size / 16));
            const want_tm = can_tm and (envBool("ERGO_EXL3_TILE_MAJOR") orelse true);
            const ep_local: u32 = if (use_ep) c.num_experts / tp_size else c.num_experts;
            const ep_start: c_int = if (use_ep) @intCast(tp_rank * ep_local) else 0;
            const experts_bank: mlp.Moe.Experts = if (c.is_exl3) blk_exl3: {
                if (global_i == 1) {
                    if (use_ep)
                        kit.log.info("[ergo] EXL3 routed experts using EP ({d}/{d} full-width experts, tile_major={}, 4.5x smaller all_sum)\n", .{ ep_local, c.num_experts, want_tm })
                    else if (want_tm)
                        kit.log.info("[ergo] EXL3 routed experts using TP tile_major [OT/2, IT, 2, N] + ONE_ROW_COOP\n", .{});
                }
                const up_shard: Exl3ExpertShard = if (use_ep) .expert_slice else if (tp) .out_slice else .none;
                const dn_shard: Exl3ExpertShard = if (use_ep) .expert_slice else if (tp) .in_slice else .none;
                break :blk_exl3 .{ .exl3 = .{
                    .up = try loadExl3ExpertBank(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up_proj", .{global_i}), c.hidden_size, c.num_experts, c.moe_intermediate_size, up_shard, tp_rank, tp_size, want_tm),
                    .down = try loadExl3ExpertBank(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down_proj", .{global_i}), c.moe_intermediate_size, c.num_experts, c.hidden_size, dn_shard, tp_rank, tp_size, want_tm),
                    .tile_major = want_tm,
                } };
            } else .{ .mxfp4 = .{
                .up = try loadExpertBank(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up_proj", .{global_i}), c.hidden_size, c.num_experts, c.moe_intermediate_size, if (tp) @as(?c_int, 1) else null, tp_rank, tp_size),
                .down = try loadExpertBank(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down_proj", .{global_i}), c.moe_intermediate_size, c.num_experts, c.hidden_size, if (tp) @as(?c_int, 2) else null, tp_rank, tp_size),
            } };
            const exp_norm = if (use_ep)
                try loadF32Slice0(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{global_i}), ep_start, ep_start + @as(c_int, @intCast(ep_local)))
            else
                try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{global_i}));
            const sh_s: c_int = blk_sh: {
                if (!tp) break :blk_sh 0;
                if (tp_size == 2) {
                    if (envU64("ERGO_TP_SHARED_R0_COLS")) |r0_u| {
                        if (r0_u >= 128 and r0_u < c.shared_intermediate_size and r0_u % 128 == 0) {
                            break :blk_sh if (tp_rank == 0) 0 else @intCast(r0_u);
                        }
                    }
                }
                const sh_local: c_int = @intCast(c.shared_intermediate_size / tp_size);
                break :blk_sh rk_i * sh_local;
            };
            const sh_e: c_int = blk_she: {
                if (!tp) break :blk_she @intCast(c.shared_intermediate_size);
                if (tp_size == 2) {
                    if (envU64("ERGO_TP_SHARED_R0_COLS")) |r0_u| {
                        if (r0_u >= 128 and r0_u < c.shared_intermediate_size and r0_u % 128 == 0) {
                            break :blk_she if (tp_rank == 0) @intCast(r0_u) else @intCast(c.shared_intermediate_size);
                        }
                    }
                }
                const sh_local: c_int = @intCast(c.shared_intermediate_size / tp_size);
                break :blk_she (rk_i + 1) * sh_local;
            };
            const sh_up = if (c.is_exl3) sblk: {
                const base = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_up_proj", .{global_i});
                break :sblk if (tp)
                    try r.projExl3OutSlice(o, base, c.hidden_size, c.shared_intermediate_size, sh_s, sh_e)
                else
                    try r.projExl3(o, base, c.hidden_size, c.shared_intermediate_size);
            } else try loadRawInOut(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_up_proj", .{global_i}), c.hidden_size, c.shared_intermediate_size, if (tp) @as(?usize, 1) else null, sh_s, sh_e);
            const sh_down = if (c.is_exl3) sblk: {
                const base = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_down_proj", .{global_i});
                break :sblk if (tp)
                    try r.projExl3InSlice(o, base, c.shared_intermediate_size, c.hidden_size, sh_s, sh_e)
                else
                    try r.projExl3(o, base, c.shared_intermediate_size, c.hidden_size);
            } else try loadRawInOut(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_down_proj", .{global_i}), c.shared_intermediate_size, c.hidden_size, if (tp) @as(?usize, 0) else null, sh_s, sh_e);
            const sh_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{global_i}));
            break :blk .{ .moe = .{
                .router = router_w,
                .router_bias = router_bias,
                .experts_bank = experts_bank,
                .expert_output_norm = exp_norm,
                .ones_h = ones_h,
                .shared_up = sh_up,
                .shared_down = sh_down,
                .shared_norm = sh_norm,
                .top_k = @intCast(c.num_experts_per_tok),
                .experts = @intCast(c.num_experts),
                .inter = @intCast(if (use_ep) c.moe_intermediate_size else c.moe_intermediate_size / tp_size),
                .ep_start = ep_start,
                .ep_count = if (use_ep) @intCast(ep_local) else 0,
                .route_scale = c.moe_routed_scaling_factor,
                .dist = dist_opt,
            } };
        };

        L.* = .{
            .attention_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.attention_norm.weight", .{global_i})),
            .attention = .{
                .wqkv = wqkv,
                .wo = wo,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .heads = @intCast(local_heads),
                .kv_heads = @intCast(local_kv_heads),
                .head_dim = @intCast(c.head_dim),
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
                .rope_base = c.rope_theta,
                .inv_freq = m.inv_freq,
                .global = global,
                .global_qk_scale = if (global) (if (c.global_attention_scale) |gs| @sqrt(gs) else 1.0) else 1.0,
                .window = if (global) 0 else c.local_attention_window,
                .ring = if (global) 0 else ctx.parsed.cache.sliding_ring,
                .dist = dist_opt,
            },
            .post_attention_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_norm.weight", .{global_i})),
            .post_attention_b = attn_gates[0],
            .post_attention_r = attn_gates[1],
            .ffn_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{global_i})),
            .mlp = layer_mlp,
            .post_ffn_norm = try loadF32(&r, o, try std.fmt.bufPrint(&nb, "layers.{d}.post_ffn_norm.weight", .{global_i})),
            .post_ffn_b = ffn_gates[0],
            .post_ffn_r = ffn_gates[1],
        };
        if (tp) _ = mlx.mlx_clear_cache();
    }

    var embed: Linear = .{};
    var final_norm: Array = .{};
    var head: ErgoHead.Weights = .{};
    const want_disk_embed = envBool("ERGO_DISK_EMBED") orelse (tp and c.vocab_size >= 65536);
    const skip_draft_head = envBool("ERGO_NO_DRAFT_HEAD") orelse false;
    if (c.isFirstRank()) {
        if (want_disk_embed) {
            if (try DiskEmbed.open(ctx.model_dir.slice(), c.vocab_size, c.hidden_size)) |de| {
                m.disk_embed = de;
                const raw_emb = r.src.tensor("tok_embeddings.weight");
                if (raw_emb.ctx != null) _ = r.src.releaseTensor(raw_emb);
                kit.log.info("[ergo] tok_embeddings.weight backed by disk pread (0 GiB wired GPU)\n", .{});
                if (tp_rank == 0 and !skip_draft_head) {
                    const emb_bits: c_int = @intCast(envU64("ERGO_DRAFT_EMBED_BITS") orelse 4);
                    m.draft_embed = try buildDiskDraftEmbedQuant(r.s, o, &m.disk_embed.?, emb_bits);
                    kit.log.info("[ergo] rank 0 built compact Q{d} g64 draft_embed for DSpark\n", .{emb_bits});
                }
            }
        }
        if (m.disk_embed == null) {
            embed = try r.table("tok_embeddings");
            try o.linear(embed);
        }
        final_norm = try loadF32(&r, o, "norm.weight");
        const head_rank0 = tp and (envBool("ERGO_HEAD_RANK0") orelse (tp_size == 2 and c.is_exl3));
        const build_draft = (tp_rank == 0) and !skip_draft_head;
        if (head_rank0 and tp_rank != 0) {
            for ([_][]const u8{ "output.trellis", "output.suh", "output.svh", "output.weight" }) |k| {
                const raw_h = r.src.tensor(k);
                if (raw_h.ctx != null) _ = r.src.releaseTensor(raw_h);
            }
            kit.log.info("[ergo] rank {d} skipping LM head (rank0-only, -768 MiB & no allGather)\n", .{tp_rank});
            head = .{
                .linear = .{},
                .dist = null,
                .full_vocab = @intCast(c.vocab_size),
                .rank0_only = true,
            };
        } else {
            const v_local: c_int = @intCast(c.vocab_size / tp_size);
            const v_s: c_int = if (tp and !head_rank0) rk_i * v_local else 0;
            const v_e: c_int = if (tp and !head_rank0) (rk_i + 1) * v_local else @intCast(c.vocab_size);
            const head_lin = if (c.is_exl3)
                try loadHeadExl3(&r, o, c.hidden_size, c.vocab_size, v_s, v_e, if (build_draft) &m.full_head_draft else null)
            else
                try loadHeadF32(&r, o, v_s, v_e, if (tp and build_draft) &m.full_head_draft else null);
            head = .{
                .linear = head_lin,
                .dist = if (head_rank0) null else dist_opt,
                .full_vocab = @intCast(c.vocab_size),
                .rank0_only = head_rank0,
            };
            if (head_rank0) kit.log.info("[ergo] rank 0 owns full LM head (no allGather)\n", .{});
        }
    }

    if (tp) _ = mlx.mlx_clear_cache();

    m.base.weights = .{
        .embed = .{
            .table = embed,
            .disk = if (m.disk_embed != null) &m.disk_embed.? else null,
            .hidden = @intCast(c.hidden_size),
        },
        .layers = m.layers,
        .final_norm = final_norm,
        .head = head,
    };
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    m.release();
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    if (f.mode == .batched_rows) return Verdict.refuse(.unsupported, "forward mode not declared");
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (m.span_start != 0 or m.span_end != m.total_layers or
        !m.base.weights.embed.isLoaded() or !m.base.weights.head.isReady())
        return Verdict.refuse(.unsupported, "ergo: partial rank forward requires dist.serve");
    return run_mod.tableForward(Model, &m.base, f, out);
}

fn idCount(ids: abi.Array) usize {
    var n: usize = 1;
    for (ops.shape(.{ .ctx = ids.ctx })) |d| n *= @intCast(d);
    return n;
}

fn tokenIds(g: *Graph, a: std.mem.Allocator, f: *const abi.Forward) !Array {
    var t = g.scope();
    defer t.deinit();
    const n_ids: usize = if (f.ids.ctx != null) idCount(f.ids) else f.tokens.len;
    if (n_ids != f.rows) return error.TokenRowMismatch;
    const sh = [_]c_int{ 1, @intCast(f.rows) };
    if (f.ids.ctx != null) return g.keep(try t.reshape(.{ .ctx = f.ids.ctx }, &sh));
    const tokens = f.tokens.slice();
    const buf = try a.alloc(i32, tokens.len);
    defer a.free(buf);
    for (tokens, buf) |tok, *i| i.* = @intCast(tok);
    return g.keep(try t.fromSlice(i32, buf, &sh));
}

pub fn distServe(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    if (f.mode == .batched_rows) return Verdict.refuse(.unsupported, "forward mode not declared");
    if (f.rows == 0) return Verdict.refuse(.failed, "rows must be > 0");
    if (f.mode == .decode and f.rows != 1) return Verdict.refuse(.failed, "a decode step is one row");
    if (f.embeds.ctx != null and f.hidden_in.ctx != null)
        return Verdict.refuse(.failed, "ergo: dist.serve takes embeds or hidden_in, not both");
    const m: *Loaded = @ptrCast(@alignCast(mp));
    distServeRun(m, f, out) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    return .ok;
}

fn distServeRun(m: *Loaded, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = Graph.init(m.base.a, m.base.s);
    defer g.deinit();

    if (f.hidden_in.ctx != null) {
        if (m.base.weights.final_norm.ctx == null or !m.base.weights.head.linear.isLoaded())
            return error.MissingRank0Head;
        const pos: []const u32 = if (f.positions.len > 0) f.positions.slice()[0..1] else &[_]u32{0};
        const r: run_mod.Run = .{
            .mode = f.mode,
            .rows = @intCast(f.rows),
            .slots = 1,
            .positions = pos,
            .logits = f.logits,
            .want_hidden = f.want_hidden,
        };
        var c = r.ctx(&g, &m.base.shared);
        const h_in: Array = .{ .ctx = f.hidden_in.ctx };
        const h32 = if (ops.dtype(h_in) == .float32) h_in else try g.astype(h_in, .float32);
        const final = try preNorm(&g, h32, m.base.weights.final_norm, m.base.shared.eps);
        const res = try r.finish(&g, &c, final, ErgoHead, &m.base.weights.head);
        out.logits = if (res.logits.ctx != null) .{ .ctx = g.escape(res.logits).ctx } else .{};
        out.hidden = if (res.hidden.ctx != null) .{ .ctx = g.escape(res.hidden).ctx } else .{};
        return;
    }

    if (f.positions.len < 1) return error.MissingPosition;
    const caps = f.capture_layers.slice();
    if (caps.len > 0 and out.captured == null) return error.NoCaptureBuffer;
    const captured = try m.base.a.alloc(Array, caps.len);
    defer m.base.a.free(captured);
    @memset(captured, .{});

    const r: run_mod.Run = .{
        .mode = f.mode,
        .rows = @intCast(f.rows),
        .slots = 1,
        .positions = f.positions.slice()[0..1],
        .caches = f.caches.slice(),
        .cache_ops = f.cache_ops,
        .logits = .none,
        .want_hidden = true,
        .capture_layers = caps,
        .captured = captured,
        .eval_every = if (f.rows > 1) f.eval_every else 0,
        .capture_spec = f.mode == .verify,
        .mask_add = .{ .ctx = f.mask_add.ctx },
        .pipeline_every = f.pipeline_every,
    };
    var c = r.ctx(&g, &m.base.shared);
    var memo: Memo = .{ .g = &g };
    c.memo = &memo;

    const h_init: Array = if (f.embeds.ctx != null) blk: {
        var own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&own, .{ .ctx = f.embeds.ctx }));
        const adopted = try g.adopt(own);
        if (ops.dtype(adopted) == .float32) break :blk adopted;
        const f32_h = try g.astype(adopted, .float32);
        g.drop(adopted);
        break :blk f32_h;
    } else blk: {
        if (!m.base.weights.embed.isLoaded()) return error.MissingRank0Embed;
        const ids = try tokenIds(&g, m.base.a, f);
        break :blk try embedF32(&m.base.weights.embed, &g, ids);
    };

    const h = try runLayers(m.base.weights.layers, &m.base.shared, &g, &c, h_init, r, m.span_start);
    if (caps.len > 0) {
        const dst = out.captured.?;
        for (captured, 0..) |x, k| dst[k] = if (x.ctx != null) .{ .ctx = g.escape(x).ctx } else .{};
    }
    out.logits = .{};
    out.hidden = .{ .ctx = g.escape(h).ctx };
}

pub const fixture_config =
    \\{"architectures":["ErgoForCausalLM"],"model_type":"ergo","bos_token_id":2,"eos_token_id":1,
    \\ "tie_word_embeddings":false,"vocab_size":64,"max_position_embeddings":4096,"num_hidden_layers":4,
    \\ "num_dense_blocks":1,"hidden_size":64,"first_dense_intermediate_size":96,"intermediate_size":64,
    \\ "moe_intermediate_size":64,"shared_intermediate_size":48,"moe_latent_size":0,"num_attention_heads":4,
    \\ "num_key_value_heads":2,"head_dim":16,"local_attention_window":4,"global_attention_every_n_layers":4,
    \\ "global_attention_scale":null,"rope_theta":1000000.0,"rms_norm_eps":1e-12,"num_experts":4,
    \\ "num_experts_per_tok":2,"moe_expert_output_rms_norm":true,"moe_routed_scaling_factor":2.8284271247461903,
    \\ "moe_routing_method":"sigmoid_topk","quantization_config":{"quant_method":"mxfp4"}}
;

const FixtureTensors = struct {
    const Dtype = enum {
        F32,
        BF16,
        U8,

        fn width(d: Dtype) usize {
            return switch (d) {
                .U8 => 1,
                .BF16 => 2,
                .F32 => 4,
            };
        }
    };
    const Entry = struct { name: []const u8, dtype: Dtype, shape: []const u64, bytes: []const u8 };

    a: std.mem.Allocator,
    prng: std.Random.DefaultPrng,
    list: std.ArrayList(Entry) = .empty,

    fn init(a: std.mem.Allocator, seed: u64) FixtureTensors {
        return .{ .a = a, .prng = .init(seed) };
    }

    fn count(shape: []const u64) usize {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        return n;
    }

    fn writeFloat(out: []u8, dtype: Dtype, i: usize, v: f32) void {
        switch (dtype) {
            .F32 => std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little),
            .BF16 => {
                const b: u32 = @bitCast(v);
                std.mem.writeInt(u16, out[i * 2 ..][0..2], @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16), .little);
            },
            .U8 => unreachable,
        }
    }

    fn put(t: *FixtureTensors, comptime fmt: []const u8, args: anytype, dtype: Dtype, shape: []const u64, data: []const u8) !void {
        try t.list.append(t.a, .{
            .name = try std.fmt.allocPrint(t.a, fmt, args),
            .dtype = dtype,
            .shape = try t.a.dupe(u64, shape),
            .bytes = data,
        });
    }

    fn rand(t: *FixtureTensors, comptime fmt: []const u8, args: anytype, shape: []const u64, dtype: Dtype, scale: f32) !void {
        const n = count(shape);
        const out = try t.a.alloc(u8, n * dtype.width());
        for (0..n) |i| writeFloat(out, dtype, i, t.prng.random().floatNorm(f32) * scale);
        try t.put(fmt, args, dtype, shape, out);
    }

    fn fill(t: *FixtureTensors, comptime fmt: []const u8, args: anytype, shape: []const u64, dtype: Dtype, v: f32) !void {
        const n = count(shape);
        const out = try t.a.alloc(u8, n * dtype.width());
        for (0..n) |i| writeFloat(out, dtype, i, v);
        try t.put(fmt, args, dtype, shape, out);
    }

    fn bytes(t: *const FixtureTensors) ![]u8 {
        var hdr: std.ArrayList(u8) = .empty;
        try hdr.append(t.a, '{');
        var off: u64 = 0;
        for (t.list.items, 0..) |e, i| {
            try hdr.print(t.a, "{s}\"{s}\":{{\"dtype\":\"{t}\",\"shape\":[", .{ if (i == 0) "" else ",", e.name, e.dtype });
            for (e.shape, 0..) |d, k| try hdr.print(t.a, "{s}{d}", .{ if (k == 0) "" else ",", d });
            try hdr.print(t.a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + e.bytes.len });
            off += e.bytes.len;
        }
        try hdr.append(t.a, '}');
        const out = try t.a.alloc(u8, @intCast(8 + hdr.items.len + off));
        std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
        @memcpy(out[8..][0..hdr.items.len], hdr.items);
        var at: usize = 8 + hdr.items.len;
        for (t.list.items) |e| {
            @memcpy(out[at..][0..e.bytes.len], e.bytes);
            at += e.bytes.len;
        }
        return out;
    }
};

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const V = 64;
    const H = 64;
    const DENSE_I = 96;
    const MOE_I = 64;
    const SHARED_I = 48;
    const HEADS = 4;
    const KV = 2;
    const HD = 16;
    const E = 4;
    var t = FixtureTensors.init(a, 0xE260);
    try t.rand("tok_embeddings.weight", .{}, &.{ V, H }, .F32, 0.5);
    try t.fill("norm.weight", .{}, &.{H}, .F32, 1.0);
    try t.rand("output.weight", .{}, &.{ V, H }, .BF16, 0.2);

    for (0..4) |i| {
        try t.fill("layers.{d}.attention_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.post_attention_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.rand("layers.{d}.post_attention_residual.scale", .{i}, &.{H}, .F32, 0.5);
        try t.fill("layers.{d}.ffn_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.post_ffn_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.rand("layers.{d}.post_ffn_residual.scale", .{i}, &.{H}, .F32, 0.5);

        try t.rand("layers.{d}.attention.wqkv.weight", .{i}, &.{ (HEADS + 2 * KV) * HD, H }, .BF16, 0.1);
        try t.rand("layers.{d}.attention.wo.weight", .{i}, &.{ H, HEADS * HD }, .BF16, 0.1);
        try t.fill("layers.{d}.attention.q_norm.weight", .{i}, &.{HD}, .F32, 1.0);
        try t.fill("layers.{d}.attention.k_norm.weight", .{i}, &.{HD}, .F32, 1.0);

        if (i == 0) {
            try t.rand("layers.{d}.feed_forward.up.weight", .{i}, &.{ DENSE_I, H }, .BF16, 0.1);
            try t.rand("layers.{d}.feed_forward.down.weight", .{i}, &.{ H, DENSE_I }, .BF16, 0.1);
        } else {
            const up_q = try a.alloc(u8, E * MOE_I * (H / 2));
            t.prng.random().bytes(up_q);
            const up_sc = try a.alloc(u8, E * MOE_I * (H / 32));
            for (up_sc) |*s| s.* = 120 + t.prng.random().uintLessThan(u8, 4);
            try t.put("layers.{d}.feed_forward.up_proj", .{i}, .U8, &.{ E, MOE_I, H / 2 }, up_q);
            try t.put("layers.{d}.feed_forward.up_proj_scale", .{i}, .U8, &.{ E, MOE_I, H / 32 }, up_sc);

            const dn_q = try a.alloc(u8, E * H * (MOE_I / 2));
            t.prng.random().bytes(dn_q);
            const dn_sc = try a.alloc(u8, E * H * (MOE_I / 32));
            for (dn_sc) |*s| s.* = 120 + t.prng.random().uintLessThan(u8, 4);
            try t.put("layers.{d}.feed_forward.down_proj", .{i}, .U8, &.{ E, H, MOE_I / 2 }, dn_q);
            try t.put("layers.{d}.feed_forward.down_proj_scale", .{i}, .U8, &.{ E, H, MOE_I / 32 }, dn_sc);

            try t.fill("layers.{d}.feed_forward.expert_output_norm.scale", .{i}, &.{ E, H }, .F32, 1.0);
            try t.rand("layers.{d}.feed_forward.gate_kernel", .{i}, &.{ H, E }, .BF16, 0.1);
            try t.fill("layers.{d}.feed_forward.router_bias", .{i}, &.{E}, .F32, 0.0);
            try t.rand("layers.{d}.feed_forward.shared_up_proj", .{i}, &.{ H, SHARED_I }, .BF16, 0.1);
            try t.rand("layers.{d}.feed_forward.shared_down_proj", .{i}, &.{ SHARED_I, H }, .BF16, 0.1);
            try t.fill("layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i}, &.{H}, .F32, 1.0);
        }
    }

    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 1, .content = "<|eos|>" },
        .{ .id = 2, .content = "<|bos|>" },
    };
    return .{ .files = try a.dupe(kit.sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = fixture_config },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6}" },
        .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
        .{ .name = "tokenizer_config.json", .bytes = "{\"eos_token\":\"<|eos|>\"}" },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }) };
}

test {
    _ = config;
}
