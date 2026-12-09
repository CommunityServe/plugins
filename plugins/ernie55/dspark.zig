//! DSpark (MTP) draft head: three decoder stages that read a draft context instead of a KV cache,
//! the trunk head over the block's logits, and the Markov bias between slots. Ported from the
//! LeanZero reference `DSpark`/`DSparkStage`/`DSparkContext`.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const hc = @import("hc.zig");
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const A = c.mlx_array;

pub const stages = 3;

pub const Stage = struct {
    attn_norm: A,
    ffn_norm: A,
    attn_hc: hc.HyperConnection,
    ffn_hc: hc.HyperConnection,
    attn: attn.Hca,
    ffn: moe.LatentMoe,
};

pub const Dspark = struct {
    layers: []Stage,
    feature_projection: weights.Linear,
    feature_norm: A,
    hc_head: hc.Head,
    norm: A,
    /// [vocab, rank] embedding rows and the rank -> vocab projection.
    markov_w1: A,
    markov_w2: weights.Linear,
    block_size: u32,
    noise: u32,
    hc_mult: u32,
    eps: f32,
    window: u32,
    uses_multimax: bool,
    multimax_ranges: A,
    multimax_ts: A,

    /// One request's draft context: per stage the roped keys of the committed rows (the last
    /// `window` of them), and where the next row goes.
    pub const Context = struct {
        keys: []A = &.{},
        offset: u32 = 0,
        rows: u32 = 0,

        pub fn deinit(self: *Context) void {
            for (self.keys) |*k| state.put(k, state.empty);
            std.heap.c_allocator.free(self.keys);
        }

        /// Materializes the context keys; call after the forward that wrote them.
        pub fn evalAll(self: *Context) void {
            var list: [stages]A = undefined;
            var n: usize = 0;
            for (self.keys) |k| {
                if (k.ctx != null) {
                    list[n] = k;
                    n += 1;
                }
            }
            if (n == 0) return;
            const vec = c.mlx_vector_array_new_data(&list, n);
            _ = c.mlx_eval(vec);
            _ = c.mlx_vector_array_free(vec);
        }
    };

    pub fn initContext(self: *const Dspark, allocator: std.mem.Allocator) !Context {
        const keys = try allocator.alloc(A, self.layers.len);
        for (keys) |*k| k.* = state.empty;
        return .{ .keys = keys };
    }

    /// Appends committed rows: `taps` [1, rows, taps*hidden] from the trunk, the first `kept` of
    /// them (all when null), starting at absolute position `start`.
    pub fn observe(self: *const Dspark, g: *ops.Graph, ctx: *Context, taps: A, start_in: c_int, kept: ?u32) !void {
        var t = taps;
        var start = start_in;
        const ts = ops.shape(taps);
        if (kept) |k| t = try g.slice(t, &.{ 0, 0, 0 }, &.{ 1, @intCast(k), ts[2] }, &.{ 1, 1, 1 });
        var rows: c_int = ops.shape(t)[1];
        if (rows == 0) return;
        // Only the last `window` rows survive as context keys: project those, not the whole chunk.
        const w: c_int = @intCast(self.window);
        if (rows > w) {
            t = try g.slice(t, &.{ 0, rows - w, 0 }, &.{ 1, rows, ops.shape(t)[2] }, &.{ 1, 1, 1 });
            start += rows - w;
            rows = w;
        }
        var x = try self.feature_projection.call(g, t);
        x = try g.fastRmsNorm(x, self.feature_norm, self.eps);
        for (self.layers, ctx.keys) |*stage, *key| {
            const keys = try stage.attn.contextKeys(g, x, start);
            var all = if (key.ctx == null) keys else try g.concatenateAxis(&.{ key.*, keys }, 2);
            const ks = ops.shape(all);
            if (ks[2] > w) all = try g.slice(all, &.{ 0, 0, ks[2] - w, 0 }, &.{ 1, 1, ks[2], ks[3] }, &.{ 1, 1, 1, 1 });
            state.put(key, all);
        }
        ctx.offset = @intCast(start + rows);
        ctx.rows += @intCast(rows);
    }

    /// One block forward over the context: [block_size, vocab] f32 logits per slot, before the
    /// Markov bias. `embed`/`head` are the trunk's tables.
    /// `head_t` is the trunk's transposed BF16 head (`Model.lm_head_t16`), read at every slot.
    pub fn block(self: *const Dspark, g: *ops.Graph, ctx: *Context, token: u32, embed: A, head_t: A) !A {
        const bs: c_int = @intCast(self.block_size);
        const hid: c_int = ops.shape(embed)[1];
        var vals: [32]u32 = undefined;
        vals[0] = token;
        for (vals[1..@intCast(bs)]) |*v| v.* = self.noise;
        const ids = try g.fromU32(vals[0..@intCast(bs)], &.{ 1, bs });
        var h = try g.takeAxis(embed, ids, 0); // [1, bs, hid]
        h = try g.expandDims(h, 2);
        h = try g.broadcastTo(h, &.{ 1, bs, @intCast(self.hc_mult), hid });
        h = try g.op(c.mlx_contiguous, .{ h, true });
        for (self.layers, ctx.keys) |*stage, key| {
            h = try stageForward(stage, g, h, key, @intCast(ctx.offset), self.eps);
        }
        var z = try hc.Head.call(g, &self.hc_head, h);
        z = try g.fastRmsNorm(z, self.norm, self.eps);
        const logits = try g.astype(try g.matmul(try g.astype(z, c.MLX_BFLOAT16), head_t), c.MLX_FLOAT32);
        return g.reshape(logits, &.{ bs, ops.shape(head_t)[1] });
    }

    /// One slot's logits [1, vocab] plus the Markov bias of the token before it (`idx` [1], the
    /// previous token's id), then multimax.
    pub fn markov(self: *const Dspark, g: *ops.Graph, idx: A, logits: A) !A {
        const row = try g.takeAxis(self.markov_w1, idx, 0); // [1, rank]
        var out = try g.add(logits, try self.markov_w2.call(g, row));
        if (self.uses_multimax) out = try g.multimax(out, self.multimax_ranges, self.multimax_ts);
        return out;
    }
};

fn stageForward(stage: *const Stage, g: *ops.Graph, h: A, context: A, offset: c_int, eps: f32) !A {
    const ap = try stage.attn_hc.pre(g, h);
    const an = try g.fastRmsNorm(ap.collapsed, stage.attn_norm, eps);
    const ao = try stage.attn.block(g, an, if (context.ctx != null) context else null, offset);
    const h1 = try stage.attn_hc.expand(g, ao, h, ap.post, ap.comb);
    const fp = try stage.ffn_hc.pre(g, h1);
    const fn_ = try g.fastRmsNorm(fp.collapsed, stage.ffn_norm, eps);
    const fo = try stage.ffn.forward(g, fn_);
    return stage.ffn_hc.expand(g, fo, h1, fp.post, fp.comb);
}
