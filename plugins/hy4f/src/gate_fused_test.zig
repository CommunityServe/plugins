//! The fused gate (src/gate_fused.zig): the forward with the gate's fused finish against the forward without it, every
//! logit word for word. The fixture is a seeded pack of a geometry EXL3 takes (whole 128-blocks) with each layer's
//! linear_gate and o_proj replaced by random K6 EXL3 linears on a stand-in for turboexl3_hy4f's table, so the gate and
//! o_proj run turboexl3 as on a pack. A schedule of a 40-row prompt chunk (`linear`'s matmul path), a 20-row chunk (its
//! register path), three decode steps (`linear`'s decode launch) and a 6-row forward from a decode position (the
//! target's forward of a DFly2 verify round at five drafts: the chain's prepare, lean GEMV and finish): the fused call
//! at both prompt chunks of every layer, declined at the decode and verify rows (no decode-row finish in this build),
//! its fused and declined counts printed by row count.
//! Arms: every option off, and the route options on (`setRoute`: the fused and one-pass hyper-connections, the index
//! cache, prefill reuse 3 with the router kit and cadence 1, the indexer kernels, the sparse attention core on one
//! kernel per layer kind, the host-paced selection, kv_b's mix and its prepared rows); each with the projections' rows
//! in bf16 (a bf16 pack's `act`) and in f32 (an f32 pack's). With the route options on, every forward kv_b's kernel
//! serves hands the gate o's rows where that kernel wrote them (`linearGateMulAt(.flat)`: no copy of the transposed
//! view); the others, o in its heads layout; the count of each is checked. Red: the fused finish with o read in the
//! other layout (turboexl3's planted fault) must move the logits.
//! copied_from: CommunityServe/plugins plugins/hy4f/src/gpu_tests.zig (`smallop_config_json`, `Stand`,
//! `SmallopFixture`'s load, `exlLinear` and `forward`, `wordsApart`); edits: no drafter and no groups, the gate and
//! o_proj made EXL3, a schedule past the decode rows.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const config = @import("../config.zig");
const reference = @import("reference.zig");
const plugin = @import("../plugin.zig");
const load_mod = @import("load.zig");
const model_mod = @import("model.zig");
const gt = @import("gpu_tests.zig");
const pf_reuse = @import("pf_reuse.zig");
const hc_mod = @import("hc.zig");
const gate_fused = @import("gate_fused.zig");
const swiglu_fused = @import("swiglu_fused.zig");
const qb_rope = @import("qb_rope.zig");
const kvb_mix = @import("kvb_mix.zig");
const t3 = @import("turboexl3");

const testing = std.testing;
const gpa = std.heap.c_allocator;

const ExtWeight = @typeInfo(@FieldType(model_mod.Linear, "ext")).optional.child;

/// A geometry EXL3 takes (whole 128-blocks): hidden 256, the gate 2 x 64 (indexed) and 4 x 64 (sliding) wide, so
/// o_proj reads 128 and 256.
const gate_config_json =
    \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash","text_config":{
    \\"vocab_size":260,"hidden_size":256,"num_hidden_layers":4,"rms_norm_eps":1e-05,"eos_token_id":256,
    \\"bos_token_id":257,"pad_token_id":258,"max_position_embeddings":4096,
    \\"layer_types":["deepseek_sparse_attention","sliding_attention","deepseek_sparse_attention","sliding_attention"],
    \\"swa_pattern":[0,1,0,1],"mlp_layer_types":["dense","sparse","sparse","sparse"],
    \\"num_attention_heads":2,"swa_num_attention_heads":4,"q_lora_rank":128,"kv_lora_rank":128,"qk_nope_head_dim":32,
    \\"qk_rope_head_dim":16,"v_head_dim":64,"swa_qk_nope_head_dim":32,"swa_qk_rope_head_dim":16,"swa_v_head_dim":64,
    \\"sliding_window":6,"rope_parameters":{"sliding_attention":{"rope_theta":100,"rope_type":"default"},
    \\"deepseek_sparse_attention":{"rope_theta":10000,"rope_type":"default"}},
    \\"compressed_indexer_num_attention_heads":2,"compressed_indexer_head_dim":32,"compressed_indexer_compress_ratio":4,
    \\"compressed_indexer_group_topk":3,"compressed_indexer_candidate_topk":12,"compressed_indexer_key_pooling":"gated",
    \\"use_compressed_indexer":true,"compressed_indexer_skip_fine_select":true,"gated_mla":true,"learnable_sink":true,
    \\"sandwich_norm":true,"gating_type":"elementwise","hidden_act":"silu","hc_mult":4,"hc_eps":1e-06,
    \\"hc_magnitude":2.0,"intermediate_size":256,"moe_intermediate_size":128,"routed_expert_hidden_size":128,
    \\"n_routed_experts":6,"num_experts_per_tok":2,"n_shared_experts":1,"n_group":1,"topk_group":1,
    \\"routed_scaling_factor":2.5,"swiglu_limit":0.3,"moe_router_use_sigmoid":true,"moe_router_enable_expert_bias":true,
    \\"norm_topk_prob":true,"engram_layer_ids":[]}}
;

/// `gate_config_json` with q_b a geometry EXL3 takes as well (the fused q_b rope's proof, src/qb_rope_test.zig): the
/// q heads 48 + 16 = 64 wide, so q_b is 128 -> 128 (2 heads) and 128 -> 256 (4 heads), each head's rope part off the
/// finish's 32-lane steps (dims 48 to 63)
const qb_config_json =
    \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash","text_config":{
    \\"vocab_size":260,"hidden_size":256,"num_hidden_layers":4,"rms_norm_eps":1e-05,"eos_token_id":256,
    \\"bos_token_id":257,"pad_token_id":258,"max_position_embeddings":4096,
    \\"layer_types":["deepseek_sparse_attention","sliding_attention","deepseek_sparse_attention","sliding_attention"],
    \\"swa_pattern":[0,1,0,1],"mlp_layer_types":["dense","sparse","sparse","sparse"],
    \\"num_attention_heads":2,"swa_num_attention_heads":4,"q_lora_rank":128,"kv_lora_rank":128,"qk_nope_head_dim":48,
    \\"qk_rope_head_dim":16,"v_head_dim":64,"swa_qk_nope_head_dim":48,"swa_qk_rope_head_dim":16,"swa_v_head_dim":64,
    \\"sliding_window":6,"rope_parameters":{"sliding_attention":{"rope_theta":100,"rope_type":"default"},
    \\"deepseek_sparse_attention":{"rope_theta":10000,"rope_type":"default"}},
    \\"compressed_indexer_num_attention_heads":2,"compressed_indexer_head_dim":32,"compressed_indexer_compress_ratio":4,
    \\"compressed_indexer_group_topk":3,"compressed_indexer_candidate_topk":12,"compressed_indexer_key_pooling":"gated",
    \\"use_compressed_indexer":true,"compressed_indexer_skip_fine_select":true,"gated_mla":true,"learnable_sink":true,
    \\"sandwich_norm":true,"gating_type":"elementwise","hidden_act":"silu","hc_mult":4,"hc_eps":1e-06,
    \\"hc_magnitude":2.0,"intermediate_size":256,"moe_intermediate_size":128,"routed_expert_hidden_size":128,
    \\"n_routed_experts":6,"num_experts_per_tok":2,"n_shared_experts":1,"n_group":1,"topk_group":1,
    \\"routed_scaling_factor":2.5,"swiglu_limit":0.3,"moe_router_use_sigmoid":true,"moe_router_enable_expert_bias":true,
    \\"norm_topk_prob":true,"engram_layer_ids":[]}}
;

/// The codebook the stand-in table's `matmul` decodes with: the fixture pack's (`GateFixture.Opts.codebook`), as
/// turboexl3_hy4f's reads it from the pack at `open`; the model plugin's own copy (`gate_fused.dec`) comes from its load.
pub var stand_dec: t3.format.Decode = .mcg;

/// A stand-in for turboexl3_hy4f's table in a test without a host: its name (the claimant `gate_fused.projOf` reads) and
/// its `matmul`, the quant plugin's own body (`t3.linear` at the pack's codebook, `stand_dec`); every other entry
/// refuses (the fixture's weights are already loaded).
const Stand = struct {
    const no = quant_abi.Verdict.refuse(.unsupported, "hy4f gpu: stand-in table");
    fn claims(_: quant_abi.Str, _: quant_abi.Str) callconv(.c) quant_abi.Claim {
        return .no;
    }
    fn validate(_: quant_abi.Str, _: quant_abi.Str, _: *const quant_abi.PackDir) callconv(.c) quant_abi.Verdict {
        return no;
    }
    fn bill(_: quant_abi.Str, _: quant_abi.Str, stored: u64) callconv(.c) u64 {
        return stored;
    }
    fn open(_: *quant_abi.LoadCtx) callconv(.c) quant_abi.Verdict {
        return no;
    }
    fn close(_: *quant_abi.LoadCtx) callconv(.c) void {}
    fn load(_: *const quant_abi.LoadCtx, _: quant_abi.Str, _: u32, _: *quant_abi.Weight) callconv(.c) quant_abi.Verdict {
        return no;
    }
    fn release(_: *quant_abi.Weight) callconv(.c) void {}
    fn matmul(w: *const quant_abi.Weight, x: quant_abi.Array, s: quant_abi.Stream, out: *quant_abi.Array) callconv(.c) quant_abi.Verdict {
        const y = t3.linear(.{ .ctx = s.ctx }, .{ .ctx = x.ctx }, .{ .ctx = w.w.ctx }, .{ .ctx = w.scales.ctx }, .{ .ctx = w.biases.ctx }, stand_dec) catch |e| return quant_abi.Verdict.named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }
    fn moe(_: *const quant_abi.Weight, _: quant_abi.Array, _: quant_abi.Array, _: quant_abi.Array, _: bool, _: quant_abi.Stream, _: *quant_abi.Array) callconv(.c) quant_abi.Verdict {
        return no;
    }
    const table = quant_abi.QuantTable{
        .name = quant_abi.Str.of(gate_fused.claimant),
        .claims = &claims,
        .validate = &validate,
        .bill = &bill,
        .open = &open,
        .close = &close,
        .load_tensor = &load,
        .load_bank = &load,
        .release = &release,
        .matmul = &matmul,
        .moe = &moe,
        .exact_rows = 16,
    };
};

/// The fixture's seeded pack (bf16 embedding, so the projections read bf16 as a pack's do) loaded through the plugin's
/// table with `Options.hc_fused` on, then each layer's linear_gate and o_proj replaced by a random K6 EXL3 linear of
/// its shape on the stand-in table, as turboexl3_hy4f loads one (trellis I16, suh and svh f16); with `mlp_exl3` (the
/// fused SwiGLU's proof, src/swiglu_fused_test.zig) layer 0's dense MLP and every shared expert as well, after the
/// attention's (whose weights stay the same); with `qb_exl3` (the fused q_b rope's proof, src/qb_rope_test.zig) on
/// `qb_config_json`'s geometry, each layer's q_b too, last; with `kvb_f16` kv_b stored fp16 in the pack (a pack's
/// dtype), so kv_b's mix and prepared-rows kernels (`Model.kvb_mix`, `Model.kvb_pf`) take the absorb and un-absorb
/// (they read kv_b as stored, fp16); with `qa_exl3` and `kva_exl3` (the fused norm finishes' proofs,
/// src/norm_fused_test.zig) q_a and kv_a too, last.
pub const GateFixture = struct {
    arena: std.heap.ArenaAllocator,
    arrays: gt.Arrays = .empty,
    parsed: abi.Parsed = .{},
    model: *anyopaque,
    owned: std.ArrayList(mlx.mlx_array) = .empty,

    fn host(f: *GateFixture, bytes: []const u8, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_array {
        const arr = mlx.mlx_array_new_data(bytes.ptr, shape.ptr, @intCast(shape.len), dt);
        if (arr.ctx == null) return error.MlxError;
        try f.owned.append(gpa, arr);
        return arr;
    }

    fn exlLinear(f: *GateFixture, rnd: std.Random, in: u32, out: u32) !model_mod.Linear {
        const a = f.arena.allocator();
        const n: u32 = 96;
        const tw = try a.alloc(u16, (in / 16) * (out / 16) * n);
        rnd.bytes(std.mem.sliceAsBytes(tw));
        const su = try a.alloc(u16, in);
        for (su) |*v| v.* = @bitCast(@as(f16, @floatCast(0.5 + rnd.float(f32))));
        const sv = try a.alloc(u16, out);
        for (sv) |*v| v.* = @bitCast(@as(f16, @floatCast((0.5 + rnd.float(f32)) / @sqrt(@as(f32, @floatFromInt(in))))));
        const tr = try f.host(std.mem.sliceAsBytes(tw), &.{ @intCast(in / 16), @intCast(out / 16), @intCast(n) }, .int16);
        const suh = try f.host(std.mem.sliceAsBytes(su), &.{@intCast(in)}, .float16);
        const svh = try f.host(std.mem.sliceAsBytes(sv), &.{@intCast(out)}, .float16);
        for ([_]mlx.mlx_array{ tr, suh, svh }) |x| try mlx.check(mlx.mlx_array_eval(x));
        const ext: ExtWeight = .{ .t = &Stand.table, .w = .{ .w = .{ .ctx = tr.ctx }, .scales = .{ .ctx = suh.ctx }, .biases = .{ .ctx = svh.ctx } } };
        return .{ .w = .{ .ctx = tr.ctx }, .ext = ext };
    }

    /// `codebook`: the pack's exllamav3 codebook, its config's `quantization_config.codebook` (the parse reads it and the
    /// load hands it to the fused finishes) and the stand-in table's (`stand_dec`); every EXL3 linear's words decode under it.
    pub const Opts = struct { mlp_exl3: bool = false, qb_exl3: bool = false, kvb_f16: bool = false, qa_exl3: bool = false, kva_exl3: bool = false, codebook: config.Codebook = .mcg };

    pub fn init(opts: Opts) !*GateFixture {
        // the process's TF32 (the fixture's proofs are word for word under either), asserted against MLX's own matmul
        try gt.tf32Default("GateFixture");
        const saved = config.options;
        defer config.options = saved;
        config.options.hc_fused = true;
        const base_json: []const u8 = if (opts.qb_exl3) qb_config_json else gate_config_json;
        const f = try gpa.create(GateFixture);
        f.* = .{ .arena = std.heap.ArenaAllocator.init(gpa), .model = undefined };
        const a = f.arena.allocator();
        // the pack's exllamav3 quantization_config, its codebook the fixture's
        const json = try std.mem.concat(a, u8, &.{ "{\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"", @tagName(opts.codebook), "\"},", base_json[1..] });
        stand_dec = switch (opts.codebook) {
            .mcg => .mcg,
            .mul1 => .mul1,
        };
        const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
        const dir = mem.packDir();
        if (!config.parseWith(&dir, abi.Str.of(json), .{}, null, false, config.options, &f.parsed).isOk()) return error.ParseRefused;
        const c = config.of(&f.parsed).*;
        const w = try reference.randomWeights(a, &c, 11);
        for (try reference.packTensors(a, &c, &w)) |t| {
            var shape: [4]c_int = undefined;
            for (t.shape, 0..) |d, i| shape[i] = @intCast(d);
            var arr = mlx.mlx_array_new_data(t.data.ptr, &shape, @intCast(t.shape.len), .float32);
            const half = opts.kvb_f16 and std.mem.endsWith(u8, t.name, "kv_b_proj.weight");
            if (half) {
                var h = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&h, arr, .float16, mlx.gpuStream()));
                try mlx.check(mlx.mlx_array_eval(h));
                _ = mlx.mlx_array_free(arr);
                arr = h;
            }
            if (std.mem.eql(u8, t.name, "model.embed_tokens.weight")) {
                var b = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&b, arr, .bfloat16, mlx.gpuStream()));
                try mlx.check(mlx.mlx_array_eval(b));
                _ = mlx.mlx_array_free(arr);
                arr = b;
            }
            try f.arrays.put(a, t.name, arr);
        }
        const src: quant_abi.Source = .{ .ctx = &f.arrays, .get = gt.sourceGet };
        const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of("/nonexistent"), .dir = &dir, .parsed = &f.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx }, .weights = &src };
        var v: abi.Verdict = .ok;
        f.model = plugin.table.load(&ctx, &v) orelse return error.LoadRefused;
        const ld = f.loaded();
        var prng = std.Random.DefaultPrng.init(0x6A7E);
        const rnd = prng.random();
        for (ld.m.layers) |*ly| {
            const at = &ly.attn;
            at.gate = try f.exlLinear(rnd, c.hidden_size, ly.heads * c.v_head);
            at.o = try f.exlLinear(rnd, ly.heads * c.v_head, c.hidden_size);
        }
        if (opts.mlp_exl3) {
            for (ld.m.layers) |*ly| {
                switch (ly.mlp) {
                    .dense => |*d| {
                        d.gate = try f.exlLinear(rnd, c.hidden_size, c.intermediate_size);
                        d.up = try f.exlLinear(rnd, c.hidden_size, c.intermediate_size);
                        d.down = try f.exlLinear(rnd, c.intermediate_size, c.hidden_size);
                    },
                    .moe => |*e| {
                        e.sh_gate = try f.exlLinear(rnd, c.hidden_size, c.moe_intermediate_size);
                        e.sh_up = try f.exlLinear(rnd, c.hidden_size, c.moe_intermediate_size);
                        e.sh_down = try f.exlLinear(rnd, c.moe_intermediate_size, c.hidden_size);
                    },
                }
            }
        }
        if (opts.qb_exl3) for (ld.m.layers) |*ly| {
            ly.attn.q_b = try f.exlLinear(rnd, c.q_lora_rank, ly.heads * c.qkHead());
        };
        // the fused norm finishes' proofs (src/norm_fused_test.zig): q_a and kv_a too, last (kv_a padded to whole 128-blocks as a
        // pack stores it: the first kv_lora + rope outputs the projection's)
        if (opts.qa_exl3) for (ld.m.layers) |*ly| {
            ly.attn.q_a = try f.exlLinear(rnd, c.hidden_size, c.q_lora_rank);
        };
        if (opts.kva_exl3) for (ld.m.layers) |*ly| {
            ly.attn.kv_a = try f.exlLinear(rnd, c.hidden_size, std.mem.alignForward(u32, c.kv_lora_rank + c.qk_rope, 128));
        };
        return f;
    }

    pub fn deinit(f: *GateFixture) void {
        plugin.table.unload(f.model);
        for (f.owned.items) |x| _ = mlx.mlx_array_free(x);
        f.owned.deinit(gpa);
        var it = f.arrays.valueIterator();
        while (it.next()) |x| _ = mlx.mlx_array_free(x.*);
        config.freeParsed(&f.parsed);
        f.arena.deinit();
        gpa.destroy(f);
    }

    pub fn loaded(f: *const GateFixture) *load_mod.Loaded {
        return @ptrCast(@alignCast(f.model));
    }

    /// Every logit of `schedule` on a new cache, as f32 words.
    pub fn sequence(f: *GateFixture) ![]u32 {
        return f.sequenceTally(null);
    }

    /// `sequence`, with each forward's fused calls and declines (`counts`' deltas) in `tally` when given.
    pub fn sequenceTally(f: *GateFixture, tally: ?*Tally) ![]u32 {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var out: std.ArrayList(u32) = .empty;
        var pos: usize = 0;
        for (schedule, 0..) |n, i| {
            const before = counts();
            const got = try f.forward(&cache, tokens[pos .. pos + n], @intCast(pos));
            if (tally) |t| {
                const after = counts();
                for (&t[i], before, after) |*d, b, e| d.* = e - b;
            }
            for (got) |x| try out.append(f.arena.allocator(), @bitCast(x));
            pos += n;
        }
        return out.items;
    }

    pub fn forward(f: *GateFixture, cache: *gt.Dense, toks: []const u32, pos: u32) ![]f32 {
        const handles = [_]abi.Handle{cache};
        const positions = [_]u32{pos};
        const fw: abi.Forward = .{
            .mode = if (toks.len > 1) .prefill else .decode,
            .logits = .all_rows,
            .rows = @intCast(toks.len),
            .tokens = .of(toks),
            .positions = .of(&positions),
            .caches = .of(&handles),
            .cache_ops = &gt.DenseOps.table,
        };
        var out: abi.ForwardOut = .{};
        const v = plugin.table.forward(f.model, &fw, &out);
        if (!v.isOk()) {
            std.debug.print("hy4f gpu: forward refused: {s}\n", .{v.why.slice()});
            return error.ForwardRefused;
        }
        const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        const data = mlx.mlx_array_data_float32(logits) orelse return error.NoData;
        return f.arena.allocator().dupe(f32, data[0..mlx.mlx_array_size(logits)]);
    }
};

/// The schedule's forwards: a 40-row prompt chunk (`linear`'s matmul path, past 32 rows), a 20-row chunk (its register
/// path, 17 to 32), three decode steps (`linear`'s decode launch) and a 6-row forward from the next position (a DFly2
/// verify round's at five drafts: the chain's prepare, lean GEMV and finish).
pub const schedule = [_]usize{ 40, 20, 1, 1, 1, 6 };
pub const prompt_forwards = 2;
pub const decode_forwards = 4;
pub const tokens = reference.proof_tokens ++ reference.proof_tokens ++ [_]u32{ 72, 101, 108, 32, 87, 111, 114, 108, 100 };
pub const layers = 4;

/// Per forward of `schedule`: the fused gate's calls and declines, then the fused SwiGLU's, then the fused q_b rope's
pub const Tally = [schedule.len][6]u64;

fn counts() [6]u64 {
    return .{ gate_fused.calls, gate_fused.declined, swiglu_fused.calls, swiglu_fused.declined, qb_rope.calls, qb_rope.declined };
}

/// One line a forward of `schedule` (`name` the line's tag): its rows and the fused and declined calls of the option at
/// column `col` (0 the gate's, 2 the SwiGLU's, 4 q_b's); the count of forwards whose `sites` calls were not all fused
/// (a prompt chunk's rows, and decode rows with `decode_too`) or all declined (decode rows without it).
pub fn printTally(name: []const u8, route: bool, act: model_mod.Dtype, t: *const Tally, col: usize, sites: u64, decode_too: bool) usize {
    var bad: usize = 0;
    for (schedule, t) |rows, row| {
        const want_fused: u64 = if (rows > 16 or decode_too) sites else 0;
        const ok = row[col] == want_fused and row[col + 1] == sites - want_fused;
        bad += @intFromBool(!ok);
        std.debug.print("{s} rows route={any} act={s} rows={d} fused={d} declined={d} {s}\n", .{ name, route, @tagName(act), rows, row[col], row[col + 1], if (ok) "PASS" else "FAIL" });
    }
    return bad;
}

pub fn wordsApart(x: []const u32, y: []const u32) usize {
    var d: usize = 0;
    for (x, y) |u, v| d += @intFromBool(u != v);
    return d;
}

/// The route options on the fixture's model, or every one off: the fused hyper-connections (`hc_fused`) and their one
/// dispatch a site (`hc_onepass`, which takes the prompt chunks with `hc.mixes_min_rows = 1`: the callers set it when
/// on), the index cache with the fixture's few groups kept, prefill reuse 3 with the router kit and cadence 1, the
/// indexer kernels, the sparse attention route and its core on one kernel per layer kind (`sparse_sk`, whose kernel
/// needs Hy4's attention geometry and leaves this fixture on the sparse route's composed core), the host-paced
/// selection (`pf_host`), and kv_b's mix and prepared rows (`kvb_mix`, `kvb_pf`). This fixture has no drafter.
pub fn setRoute(m: *model_mod.Model, on: bool) void {
    m.hc_fused = on;
    m.cfg.idx_cache = on;
    m.idx_pool_groups = 1;
    m.cfg.sw = if (on) .{ .reuse = 3, .router_kit = true, .cadence = 1 } else .{};
    m.idx_kernels = on;
    m.attn_sparse = on;
    m.sparse_sk = on;
    m.pf_host = on;
    m.hc_onepass = on;
    m.kvb_pf = on;
    m.kvb_mix = on;
}

/// The model fields a proof on the fixture changes (`setRoute`'s, `cfg` and `act`), to put back at its end.
pub const Saved = struct {
    cfg: @FieldType(model_mod.Model, "cfg"),
    act: @FieldType(model_mod.Model, "act"),
    hc_fused: @FieldType(model_mod.Model, "hc_fused"),
    idx_pool_groups: @FieldType(model_mod.Model, "idx_pool_groups"),
    idx_kernels: @FieldType(model_mod.Model, "idx_kernels"),
    attn_sparse: @FieldType(model_mod.Model, "attn_sparse"),
    sparse_sk: @FieldType(model_mod.Model, "sparse_sk"),
    pf_host: @FieldType(model_mod.Model, "pf_host"),
    hc_onepass: @FieldType(model_mod.Model, "hc_onepass"),
    kvb_pf: @FieldType(model_mod.Model, "kvb_pf"),
    kvb_mix: @FieldType(model_mod.Model, "kvb_mix"),

    pub fn of(m: *const model_mod.Model) Saved {
        var s: Saved = undefined;
        inline for (@typeInfo(Saved).@"struct".field_names) |name| @field(s, name) = @field(m, name);
        return s;
    }

    pub fn restore(s: *const Saved, m: *model_mod.Model) void {
        inline for (@typeInfo(Saved).@"struct".field_names) |name| @field(m, name) = @field(s, name);
    }
};

test "hy4f gpu: gate fused: the gate finish (fusedfin) gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), every option off and with the route options on (o's rows read where kv_b's kernel wrote them), the rows bf16 and f32; red: o read in the other layout moves them" {
    if (gt.skip()) return error.SkipZigTest;
    comptime {
        var n: usize = 0;
        for (schedule) |r| n += r;
        std.debug.assert(tokens.len >= n);
    }
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    // kv_b fp16 as a pack stores it: with the route options on, kv_b's kernels serve the absorb and un-absorb, and so
    // write o's rows
    const f = try GateFixture.init(.{ .kvb_f16 = true });
    defer f.deinit();
    const m = &f.loaded().m;
    const saved = Saved.of(m);
    defer saved.restore(m);
    // the one-pass hyper-connections on the 40- and 20-row prompt chunks (past `hc.pre_max_rows`)
    const keep_min = hc_mod.mixes_min_rows;
    defer hc_mod.mixes_min_rows = keep_min;
    defer t3.hy4f_gate.unplant();
    var base: []u32 = &.{};
    for ([_]bool{ false, true }) |route| for ([_]model_mod.Dtype{ .bfloat16, .float32 }) |act| {
        setRoute(m, route);
        hc_mod.mixes_min_rows = if (route) 1 else keep_min;
        m.act = act;
        m.cfg.gate_fused = false;
        const calls0 = gate_fused.calls;
        const declined0 = gate_fused.declined;
        const want = try f.sequence();
        try testing.expectEqual(calls0, gate_fused.calls);
        try testing.expectEqual(declined0, gate_fused.declined);
        m.cfg.gate_fused = true;
        var tally: Tally = undefined;
        const heads0 = gate_fused.heads_calls;
        const got = try f.sequenceTally(&tally);
        m.cfg.gate_fused = false;
        const calls = gate_fused.calls - calls0;
        const declined = gate_fused.declined - declined0;
        // the fused calls (the prompt chunks) read o's rows from kv_b's kernel where it serves the chunk (the route
        // options; its route at the chunk's rows and the TF32 setting, at either layer kind's heads, 2 and 4), o's
        // heads layout at the rest
        var kvb_forwards: u64 = 0;
        if (route) for (schedule) |rows| if (rows > kvb_mix.verify_max_rows) {
            kvb_forwards += @intFromBool(kvb_mix.route(@intCast(rows), 2, kit.mlx_device.tf32Matmul(), .{ .mix = true, .pf = true }) != .mlx);
        };
        const heads_calls = gate_fused.heads_calls - heads0;
        const want_heads: u64 = layers * (prompt_forwards - kvb_forwards);
        var finite: usize = 0;
        for (want) |w| finite += @intFromBool(std.math.isFinite(@as(f32, @bitCast(w))));
        const apart = wordsApart(want, got);
        // every layer's gate fused at both prompt chunks, declined at the decode steps' and the verify's rows
        const bad_rows = printTally("hy4f gate fused", route, act, &tally, 0, layers, false);
        const ok = want.len == got.len and finite == want.len and apart == 0 and calls == layers * prompt_forwards and declined == layers * decode_forwards and bad_rows == 0 and heads_calls == want_heads;
        std.debug.print("hy4f gate fused route={any} act={s} logits={d} finite={d} differing={d} fused_calls={d} declined={d} o_rows_calls={d} o_heads_calls={d} (want {d}) {s}\n", .{ route, @tagName(act), want.len, finite, apart, calls, declined, calls - heads_calls, heads_calls, want_heads, if (ok) "PASS" else "FAIL" });
        try testing.expectEqual(want.len, got.len);
        try testing.expectEqual(want.len, finite);
        try testing.expectEqual(@as(usize, 0), apart);
        // prompt rows alone (no decode-row finish in this build): the decode steps' and the verify's rows decline
        try testing.expectEqual(@as(u64, layers * prompt_forwards), calls);
        try testing.expectEqual(@as(u64, layers * decode_forwards), declined);
        try testing.expectEqual(@as(usize, 0), bad_rows);
        try testing.expectEqual(want_heads, heads_calls);
        if (route and act == .bfloat16) base = want;
    };
    // red: the route options at bf16 with the fused finish reading o in the other layout than the call's (turboexl3's
    // planted fault: the heads' order on the rows kv_b's kernel wrote, the rows' on o's heads layout)
    setRoute(m, true);
    hc_mod.mixes_min_rows = 1;
    m.act = .bfloat16;
    m.cfg.gate_fused = true;
    try t3.hy4f_gate.plant(.o_layout);
    const red = try f.sequence();
    t3.hy4f_gate.unplant();
    const moved = wordsApart(base, red);
    std.debug.print("hy4f gate fused red planted=o_layout differing={d}/{d} {s}\n", .{ moved, base.len, if (moved > 0) "PASS" else "FAIL" });
    try testing.expect(moved > 0);
}

// `Config.pg2_arms` through the plugin's own load (load.zig: `t3.hy4f_pg2.serve` before any forward): the gate fixture
// loaded with it serves pg2 in this plugin's turboexl3 (pgemm on, Hy4's table, split K off), loaded without it leaves
// pg2 off; a load with the option on and one without give the fixture's prompt logits word for word (pg2 has no tile at
// the fixture's shapes, so it declines there: `pgemm.calls` counted and printed; the schedule with the three fused
// finishes on). pg2's GEMM and the arms' finishes at Hy4's shapes are the t3 step's pg2arms tests over this plugin's
// sdk (`zig build t3-test -Dt3-filter=pg2arms`).
test "hy4f gpu: pg2arms hy4f: Config.pg2_arms through the load serves pg2 in this plugin's turboexl3 (Hy4's table), off without it; the gate fixture's schedule (fused finishes on) word for word" {
    if (gt.skip()) return error.SkipZigTest;
    defer t3.hy4f_pg2.unserve();
    var logits: [2][]u32 = undefined;
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    for ([_]bool{ false, true }, 0..) |on, i| {
        const saved = config.options;
        config.options.pg2_arms = on;
        const fr = GateFixture.init(.{ .mlp_exl3 = true, .qb_exl3 = true, .kvb_f16 = true });
        config.options = saved;
        const f = try fr;
        defer f.deinit();
        try testing.expectEqual(on, f.loaded().m.cfg.pg2_arms);
        try testing.expectEqual(if (on) t3.pgemm.Mode.on else t3.pgemm.Mode.off, t3.pgemm.mode.get().*);
        try testing.expect((t3.pgemm.host_table.get().* != null) == on);
        if (on) try testing.expect(t3.pgemm.host_table.get().*.?.ptr == &t3.hy4f_pg2.table);
        try testing.expect(!t3.pgemm.split_k.get().*);
        // the three fused finishes on, as served (pg2's arms ride them)
        const m = &f.loaded().m;
        m.cfg.gate_fused = true;
        m.cfg.swiglu_fused = true;
        m.cfg.qb_rope_fused = true;
        const pg2_before = t3.pgemm.calls.get().*.load(.monotonic);
        logits[i] = try ta.allocator().dupe(u32, try f.sequence());
        const pg2_after = t3.pgemm.calls.get().*.load(.monotonic);
        std.debug.print("hy4f pg2 arms load: option {d}: pgemm {s}, host table {s}; pg2 calls over the schedule {d}\n", .{ @intFromBool(on), @tagName(t3.pgemm.mode.get().*), if (t3.pgemm.host_table.get().* != null) "Hy4's" else "none", pg2_after - pg2_before });
    }
    var differ: usize = 0;
    for (logits[0], logits[1]) |x, y| differ += @intFromBool(x != y);
    std.debug.print("hy4f pg2 arms load: prompt logits differ {d}/{d} with the option on against off\n", .{ differ, logits[0].len });
    try testing.expectEqual(@as(usize, 0), differ);
}
