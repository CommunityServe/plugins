//! copied_from: src/plugins/clef/clef.zig@e64c777a
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const djson = kit.decision.json;
const dtrunk = kit.decision.trunk;
const model = kit.weights.load;
const tokenizer = kit.tokenizer;
const config_mod = @import("../config.zig");
const Progress = kit.abi.media.Progress;
const vision = @import("vision.zig");
const qwen_vision = kit.vision.qwen_vision;
const mrope = kit.vision.mrope;
const schema_mod = @import("schema.zig");
const Question = schema_mod.Question;
const Questions = schema_mod.Questions;
const HeadConfig = schema_mod.HeadConfig;
const render = schema_mod.render;
const truthy = schema_mod.truthy;
const appendAnswers = schema_mod.appendAnswers;
const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const free = dtrunk.free;
const V = std.json.Value;
const Allocator = std.mem.Allocator;

const system_prompt = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
const prefix = "<|im_start|>system\n" ++ system_prompt ++ "<|im_end|>\n<|im_start|>user\nSTATE:\n";
const suffix = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";
const Span = struct { start: usize, end: usize };
const EncodedQuestion = struct { instruction: Span, options: []Span };
const Encoded = struct {
    ids: []u32,
    questions: []EncodedQuestion,
    truncated_tokens: usize,
    fn deinit(self: *Encoded, a: Allocator) void {
        a.free(self.ids);
        for (self.questions) |q| a.free(q.options);
        a.free(self.questions);
    }
};

fn tokens(a: Allocator, tok: *const tokenizer.Tokenizer, out: *std.ArrayList(u32), text: []const u8) !void {
    const ids = try tok.encode(a, text);
    defer a.free(ids);
    try out.appendSlice(a, ids);
}

fn encode(a: Allocator, tok: *const tokenizer.Tokenizer, config: vision.Config, state: V, qs: []const Question, media_ids: []const u32, max_length: usize, truncate: bool) !Encoded {
    var schema: std.ArrayList(u32) = .empty;
    defer schema.deinit(a);
    var questions: std.ArrayList(EncodedQuestion) = .empty;
    errdefer {
        for (questions.items) |q| a.free(q.options);
        questions.deinit(a);
    }
    try tokens(a, tok, &schema, "\n\nSCHEMA FIELDS:\n");
    for (qs, 0..) |q, qi| {
        const label = try std.fmt.allocPrint(a, "\nFIELD {d}\nID: {s}\nTYPE: {s}\nINSTRUCTION: ", .{ qi + 1, q.id, @tagName(q.t) });
        defer a.free(label);
        try tokens(a, tok, &schema, label);
        const start = schema.items.len;
        try tokens(a, tok, &schema, q.instruction);
        const instruction = Span{ .start = start, .end = schema.items.len };
        if (instruction.start == instruction.end) return error.ClefBadQuestion;
        try tokens(a, tok, &schema, "\nALLOWED OPTIONS:\n");
        const options = try a.alloc(Span, q.options.len);
        errdefer a.free(options);
        for (q.options, 0..) |o, oi| {
            var buf: [64]u8 = undefined;
            try tokens(a, tok, &schema, try std.fmt.bufPrint(&buf, "OPTION {d}: ", .{oi + 1}));
            const os = schema.items.len;
            try tokens(a, tok, &schema, o.text);
            options[oi] = .{ .start = os, .end = schema.items.len };
            try tokens(a, tok, &schema, "\n");
        }
        try tokens(a, tok, &schema, "END FIELD\n");
        if (schema.items.len > max_length) return error.TooManyInputTokens;
        try questions.append(a, .{ .instruction = instruction, .options = options });
    }
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    try tokens(a, tok, &ids, prefix);
    try ids.appendSlice(a, media_ids);
    const end = try tok.encode(a, suffix);
    defer a.free(end);
    const fixed = ids.items.len + schema.items.len + end.len;
    if (fixed > max_length) return error.TooManyInputTokens;
    const state_text = try render(a, state);
    defer a.free(state_text);
    const state_ids = try tok.encode(a, state_text);
    defer a.free(state_ids);
    try config.checkText(state_ids);
    try config.checkText(schema.items);
    const kept = @min(state_ids.len, max_length - fixed);
    if (kept < state_ids.len) {
        if (!truncate) return error.TooManyInputTokens;
        kit.log.warn("[clef2] truncated state tokens kept={d} total={d} input limit={d}\n", .{ kept, state_ids.len, max_length });
    }
    try ids.appendSlice(a, state_ids[0..kept]);
    const offset = ids.items.len;
    for (questions.items) |*q| {
        q.instruction.start += offset;
        q.instruction.end += offset;
        for (q.options) |*o| {
            o.start += offset;
            o.end += offset;
        }
    }
    try ids.appendSlice(a, schema.items);
    try ids.appendSlice(a, end);
    const owned_q = try questions.toOwnedSlice(a);
    errdefer {
        for (owned_q) |q| a.free(q.options);
        a.free(owned_q);
    }
    return .{ .ids = try ids.toOwnedSlice(a), .questions = owned_q, .truncated_tokens = state_ids.len - kept };
}

// Keep temporary array handles for one head evaluation; the backbone's caches have already been released.
const Ops = struct {
    a: Allocator,
    s: S,
    arrays: std.ArrayList(A) = .empty,

    fn deinit(self: *Ops) void {
        for (self.arrays.items) |x| free(x);
        self.arrays.deinit(self.a);
    }
    fn own(self: *Ops, x: A) !A {
        errdefer free(x);
        try self.arrays.append(self.a, x);
        return x;
    }
    fn binary(self: *Ops, comptime f: anytype, x: A, y: A) !A {
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(f(&out, x, y, self.s));
        try self.arrays.append(self.a, out);
        return out;
    }
    fn unary(self: *Ops, comptime f: anytype, x: A) !A {
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(f(&out, x, self.s));
        try self.arrays.append(self.a, out);
        return out;
    }
    fn scalar(self: *Ops, x: A, value: f32) !A {
        const f = mlx.mlx_array_new_float(value);
        defer free(f);
        return self.own(try dtrunk.astype(f, mlx.mlx_array_dtype(x), self.s));
    }
    fn add(self: *Ops, x: A, y: A) !A {
        return self.binary(mlx.mlx_add, x, y);
    }
    fn mul(self: *Ops, x: A, y: A) !A {
        return self.binary(mlx.mlx_multiply, x, y);
    }
    fn reshape(self: *Ops, x: A, shape: []const c_int) !A {
        return self.own(try dtrunk.reshape(x, shape, self.s));
    }
    fn transpose(self: *Ops, x: A, axes: []const c_int) !A {
        return self.own(try dtrunk.transposeAxes(x, axes, self.s));
    }
    fn rows(self: *Ops, x: A, start: usize, end: usize) !A {
        const shape = mlx.getShape(x);
        var stops: [4]c_int = undefined;
        @memcpy(stops[0..shape.len], shape);
        stops[0] = @intCast(end);
        const starts = [_]c_int{ @intCast(start), 0, 0, 0 };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(mlx.mlx_slice(&out, x, &starts, shape.len, &stops, shape.len, &strides, shape.len, self.s));
        try self.arrays.append(self.a, out);
        return out;
    }
    fn reduce(self: *Ops, comptime f: anytype, x: A, axis: c_int) !A {
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(f(&out, x, axis, true, self.s));
        try self.arrays.append(self.a, out);
        return out;
    }
    fn meanSpan(self: *Ops, x: A, span: Span) !A {
        return self.reduce(mlx.mlx_mean_axis, try self.rows(x, span.start, span.end), 0);
    }
    fn cat(self: *Ops, xs: []const A, axis: c_int) !A {
        const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, self.s));
        try self.arrays.append(self.a, out);
        return out;
    }
    fn softmax(self: *Ops, x: A, axis: c_int) !A {
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(mlx.mlx_softmax_axis(&out, x, axis, true, self.s));
        try self.arrays.append(self.a, out);
        return out;
    }
    fn norm(self: *Ops, x: A) !A {
        return self.unary(mlx.mlx_sqrt, try self.reduce(mlx.mlx_sum_axis, try self.mul(x, x), -1));
    }
    fn normalize(self: *Ops, x: A) !A {
        const denom = try self.binary(mlx.mlx_maximum, try self.norm(x), try self.scalar(x, 1e-12));
        return self.binary(mlx.mlx_divide, x, denom);
    }
};

fn weight(weights: *const model.Weights, base: []const u8, suffix_: []const u8) !A {
    var buf: [256]u8 = undefined;
    return weights.get(try std.fmt.bufPrint(&buf, "{s}{s}", .{ base, suffix_ })) orelse error.ClefMissingHeadWeight;
}

fn checkWeight(weights: *const model.Weights, base: []const u8, suffix_: []const u8, shape: []const c_int) !void {
    const w = try weight(weights, base, suffix_);
    switch (mlx.mlx_array_dtype(w)) {
        .bfloat16, .float32 => {},
        else => return error.ClefBadHeadWeight,
    }
    if (!std.mem.eql(c_int, mlx.getShape(w), shape)) return error.ClefBadHeadWeight;
}

fn checkNorm(weights: *const model.Weights, base: []const u8, width: c_int) !void {
    try checkWeight(weights, base, ".weight", &.{width});
    try checkWeight(weights, base, ".bias", &.{width});
}

fn checkLinear(weights: *const model.Weights, base: []const u8, input: c_int, output: c_int, bias: bool) !void {
    try checkWeight(weights, base, ".weight", &.{ output, input });
    if (bias) try checkWeight(weights, base, ".bias", &.{output});
}

fn checkAttention(weights: *const model.Weights, base: []const u8, width: c_int) !void {
    try checkWeight(weights, base, ".in_proj_weight", &.{ 3 * width, width });
    try checkWeight(weights, base, ".in_proj_bias", &.{3 * width});
    try checkWeight(weights, base, ".out_proj.weight", &.{ width, width });
    try checkWeight(weights, base, ".out_proj.bias", &.{width});
}

fn checkHead(weights: *const model.Weights, c: HeadConfig) !void {
    try checkNorm(weights, "hidden_norm", c.hidden_size);
    for ([_][]const u8{ "memory_projection", "question_projection", "option_question_projection", "global_projection", "option_context_projection", "option_lexical_projection" }) |name| try checkLinear(weights, name, c.hidden_size, c.width, false);
    try checkWeight(weights, "type_embedding", ".weight", &.{ 3, c.width });
    for ([_][]const u8{ "option_summary_norm", "field_norm", "option_norm" }) |name| try checkNorm(weights, name, c.width);
    try checkLinear(weights, "residual_scorer.0", 4 * c.width, c.width, true);
    try checkLinear(weights, "residual_scorer.3", c.width, 1, true);
    for ([_][]const u8{ "prior_logit_scale", "joint_logit_scale", "residual_gate" }) |name| try checkWeight(weights, name, "", &.{});
    var buf: [256]u8 = undefined;
    for (0..c.routing_layers) |i| {
        for ([_][]const u8{ "query_norm", "memory_norm", "feedforward_norm" }) |name| try checkNorm(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.{s}", .{ i, name }), c.width);
        try checkAttention(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.attention", .{i}), c.width);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.feedforward.0", .{i}), c.width, c.feedforward, true);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.feedforward.3", .{i}), c.feedforward, c.width, true);
    }
    for (0..c.layers) |i| {
        for ([_][]const u8{ "norm1", "norm2", "norm3" }) |name| try checkNorm(weights, try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ i, name }), c.width);
        for ([_][]const u8{ "self_attn", "multihead_attn" }) |name| try checkAttention(weights, try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ i, name }), c.width);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "layers.{d}.linear1", .{i}), c.width, c.feedforward, true);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "layers.{d}.linear2", .{i}), c.feedforward, c.width, true);
    }
}

const Head = struct {
    weights: *const model.Weights,
    config: HeadConfig,
    ops: *Ops,
    gelu: mlx.mlx_closure,

    fn linear(self: Head, x: A, name: []const u8) !A {
        const wt = try self.ops.transpose(try weight(self.weights, name, ".weight"), &.{ 1, 0 });
        const bias = weight(self.weights, name, ".bias") catch null;
        if (bias) |b| {
            var out = mlx.mlx_array_new();
            errdefer free(out);
            try mlx.check(mlx.mlx_addmm(&out, b, x, wt, 1, 1, self.ops.s));
            try self.ops.arrays.append(self.ops.a, out);
            return out;
        }
        return self.ops.binary(mlx.mlx_matmul, x, wt);
    }
    fn norm(self: Head, x: A, name: []const u8) !A {
        return self.ops.own(try dtrunk.layerNorm(x, try weight(self.weights, name, ".weight"), try weight(self.weights, name, ".bias"), 1e-5, self.ops.s));
    }
    fn attention(self: Head, query: A, memory: A, name: []const u8) !A {
        const o = self.ops;
        const w = try weight(self.weights, name, ".in_proj_weight");
        const b = try weight(self.weights, name, ".in_proj_bias");
        const d = self.config.width;
        const nh = self.config.heads;
        var qkv: [3]A = undefined;
        for (0..3) |i| {
            const x = if (i == 0) query else memory;
            const wt = try o.transpose(try o.rows(w, i * @as(usize, @intCast(d)), (i + 1) * @as(usize, @intCast(d))), &.{ 1, 0 });
            const bi = try o.rows(b, i * @as(usize, @intCast(d)), (i + 1) * @as(usize, @intCast(d)));
            const projected = try o.own(try dtrunk.linear(x, wt, bi, o.s));
            qkv[i] = try o.transpose(try o.reshape(projected, &.{ 1, mlx.getShape(x)[0], nh, @divExact(d, nh) }), &.{ 0, 2, 1, 3 });
        }
        var attended = mlx.mlx_array_new();
        {
            errdefer free(attended);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attended, qkv[0], qkv[1], qkv[2], 1.0 / @sqrt(@as(f32, @floatFromInt(@divExact(d, nh)))), "", .{}, .{}, false, o.s));
            try o.arrays.append(o.a, attended);
        }
        const flat = try o.reshape(try o.transpose(attended, &.{ 0, 2, 1, 3 }), &.{ mlx.getShape(query)[0], d });
        const wt = try o.transpose(try weight(self.weights, name, ".out_proj.weight"), &.{ 1, 0 });
        var out = mlx.mlx_array_new();
        errdefer free(out);
        try mlx.check(mlx.mlx_addmm(&out, try weight(self.weights, name, ".out_proj.bias"), flat, wt, 1, 1, o.s));
        try o.arrays.append(o.a, out);
        return out;
    }
    fn feedforward(self: Head, x: A, first: []const u8, second: []const u8) !A {
        const input = mlx.mlx_vector_array_new_data(&.{try self.linear(x, first)}, 1);
        defer _ = mlx.mlx_vector_array_free(input);
        var output = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(output);
        try mlx.check(mlx.mlx_closure_apply(&output, self.gelu, input));
        var g = mlx.mlx_array_new();
        {
            errdefer free(g);
            try mlx.check(mlx.mlx_vector_array_get(&g, output, 0));
            try self.ops.arrays.append(self.ops.a, g);
        }
        return self.linear(g, second);
    }
};

fn geluClosure(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const s: *S = @ptrCast(@alignCast(payload.?));
    var x = mlx.mlx_array_new();
    defer free(x);
    mlx.check(mlx.mlx_vector_array_get(&x, input, 0)) catch return -1;
    var o = Ops{ .a = std.heap.page_allocator, .s = s.* };
    defer o.deinit();
    const scaled = o.binary(mlx.mlx_divide, x, o.scalar(x, @sqrt(@as(f32, 2))) catch return -1) catch return -1;
    const cdf = o.add(o.unary(mlx.mlx_erf, scaled) catch return -1, o.scalar(x, 1) catch return -1) catch return -1;
    const result = o.binary(mlx.mlx_divide, o.mul(x, cdf) catch return -1, o.scalar(x, 2) catch return -1) catch return -1;
    res.* = mlx.mlx_vector_array_new_data(&.{result}, 1);
    return 0;
}

// The vocabulary check needs the logical width, even when MLX packs several values per word.
fn vocabularyShape(weight_: kit.abi.quant.Weight, hidden: u32) ![2]c_int {
    const w = A{ .ctx = weight_.w.ctx };
    const shape = mlx.getShape(w);
    if (shape.len != 2) return error.ClefVocabMismatch;
    if (weight_.scales.ctx == null) {
        if (weight_.biases.ctx != null or mlx.mlx_array_dtype(w) != .bfloat16) return error.ClefExpectedBfloat16;
        return shape[0..2].*;
    }
    const scales = A{ .ctx = weight_.scales.ctx };
    const biases = A{ .ctx = weight_.biases.ctx };
    if (biases.ctx == null or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .bfloat16 or
        mlx.mlx_array_dtype(biases) != .bfloat16) return error.ClefUnsupportedVocabularyQuantization;
    return config_mod.affineVocabShape(shape, mlx.getShape(scales), mlx.getShape(biases), hidden, weight_.bits, weight_.group_size);
}

pub const Engine = struct {
    allocator: Allocator,
    stream: S,
    trunk: kit.bases.trunk.Trunk,
    head_weights: model.Weights,
    head_config: HeadConfig,
    tok: tokenizer.Tokenizer,
    config: vision.Config,
    visual_weights: model.Weights,
    tower: ?qwen_vision.QwenVision,
    gelu: mlx.mlx_closure,
    vision_room: u64,

    pub fn load(a: Allocator, ctx: *const kit.abi.media.LoadCtx) !*Engine {
        const io = std.Io.Threaded.global_single_threaded.io();
        const host = ctx.host orelse return error.NoHost;
        const dir = ctx.model_dir.slice();
        const s = S{ .ctx = ctx.stream.ctx };
        const self = try a.create(Engine);
        errdefer a.destroy(self);
        self.allocator = a;
        self.stream = s;
        const config_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(config_path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(1 << 20));
        defer a.free(raw);
        try config_mod.checkDepth(a, raw);
        try config_mod.validateConfig(a, raw);
        const resident = try config_mod.indexedBill(ctx.dir);
        const machine = if (ctx.machine) |m| m.* else kit.abi.media.Machine{};
        const limit = if (machine.gpu_working_set != 0) machine.gpu_working_set else machine.ram_total;
        self.vision_room = if (limit == 0) std.math.maxInt(u64) else limit -| resident;
        self.trunk = try kit.bases.trunk.Trunk.parseVia(io, a, dir, host, "{}");
        var loaded = false;
        errdefer self.trunk.close(loaded);
        const t = &self.trunk;
        if (!std.mem.eql(u8, t.table.name.slice(), "qwen4_exp") or t.table.release_slot == null) return error.ClefUnsupportedBase;
        const shell = t.parsed.shell;
        const cfg = try std.json.parseFromSlice(vision.Config, a, raw, .{ .ignore_unknown_fields = true });
        defer cfg.deinit();
        self.config = cfg.value;
        const cfg_path = try std.fmt.allocPrint(a, "{s}/joint_head_config.json", .{dir});
        defer a.free(cfg_path);
        const f = try std.Io.Dir.openFileAbsolute(io, cfg_path, .{});
        defer f.close(io);
        var rb: [4096]u8 = undefined;
        var reader = f.reader(io, &rb);
        const bytes = try reader.interface.allocRemaining(a, .limited(65536));
        defer a.free(bytes);
        const parsed = try std.json.parseFromSlice(HeadConfig, a, bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        self.head_config = parsed.value;
        try self.head_config.validate(shell.hidden_size);
        const head_path = try std.fmt.allocPrint(a, "{s}/joint_head.safetensors", .{dir});
        defer a.free(head_path);
        self.head_weights = try model.loadWeightsSingleFile(a, head_path);
        errdefer self.head_weights.deinit();
        try checkHead(&self.head_weights, self.head_config);
        var it = self.head_weights.map.valueIterator();
        while (it.next()) |w| {
            const cast = try dtrunk.astype(w.*, .bfloat16, s);
            free(w.*);
            w.* = cast;
        }
        self.tok = try tokenizer.loadTokenizerAny(io, a, dir);
        errdefer self.tok.deinit();
        if (self.tok.definedVocabSize() > shell.vocab_size) return error.ClefVocabMismatch;
        // A null source lets Qwen4 validate the embedded table and fold the checkpoint's norms itself.
        var why: abi.Verdict = .{};
        t.model = t.table.load(&.{
            .model_dir = ctx.model_dir,
            .dir = ctx.dir,
            .parsed = &t.parsed,
            .settings_json = .of("{\"host_ple\":true,\"int8_prefill\":false,\"lm_head_mxfp8\":false}"),
            .stream = ctx.stream,
            .host = host,
        }, &why) orelse {
            kit.log.err("[clef2] Qwen4 load failed: {s}\n", .{why.why.slice()});
            return error.TrunkLoadFailed;
        };
        t.s = s;
        loaded = true;
        const head = try vocabularyShape(try t.weight(.head), shell.hidden_size);
        const embed = try vocabularyShape(try t.weight(.embed), shell.hidden_size);
        try self.config.validateIds(shell.vocab_size, &embed, &head, shell.hidden_size);
        const raw_gelu = mlx.mlx_closure_new_func_payload(&geluClosure, &self.stream, null);
        defer _ = mlx.mlx_closure_free(raw_gelu);
        self.gelu = .{};
        errdefer _ = mlx.mlx_closure_free(self.gelu);
        try mlx.check(mlx.mlx_compile(&self.gelu, raw_gelu, true));
        self.visual_weights = model.Weights.init(a);
        errdefer self.visual_weights.deinit();
        self.tower = null;
        if (self.config.vision_config != null) {
            const geometry = try self.config.geometry(shell.hidden_size);
            self.visual_weights = try model.loadWeightsOpt(io, a, dir, .{ .vision = true, .keep_key = .{ .ctx = self, .keep = vision.keep } });
            try vision.validateTower(&self.visual_weights, geometry);
            self.tower = try qwen_vision.QwenVision.init(a, geometry, &self.visual_weights);
        }
        return self;
    }

    pub fn deinit(self: *Engine) void {
        _ = mlx.mlx_closure_free(self.gelu);
        if (self.tower) |*v| v.deinit();
        self.visual_weights.deinit();
        self.trunk.close(true);
        self.head_weights.deinit();
        self.tok.deinit();
        self.allocator.destroy(self);
    }

    pub fn prepareImages(self: *const Engine, a: Allocator, request: V, limit: usize, progress: *const Progress) ![]vision.ImageData {
        for ([_][]const u8{ "videos", "media_kwargs" }) |key| if (request.object.get(key)) |v| {
            if (truthy(v)) return if (std.mem.eql(u8, key, "videos")) error.ClefVideosUnsupported else error.ClefMediaOptionsUnsupported;
        };
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const plan = try vision.planImages(arena.allocator(), request, limit, progress);
        if (plan.sources.len != 0 and self.tower == null) return error.ClefNoVision;
        try plan.budget.checkRoom(self.vision_room);
        const images = try a.alloc(vision.ImageData, plan.sources.len);
        errdefer a.free(images);
        for (plan.sources, 0..) |source, i| {
            errdefer for (images[0..i]) |im| a.free(im.pixels);
            try vision.checkCancelled(progress);
            images[i] = try vision.decode(a, source);
        }
        return images;
    }

    fn mediaTokens(self: *const Engine, a: Allocator, images: []const vision.ImageData, max_length: usize) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        const c = self.config;
        for (images) |im| {
            const n = @as(usize, im.grid_h) * im.grid_w / (@as(usize, vision.merge) * vision.merge);
            if (n == 0 or out.items.len + n + 2 > max_length) return error.TooManyInputTokens;
            try out.append(a, c.vision_start_token_id);
            try out.appendNTimes(a, c.image_token_id, n);
            try out.append(a, c.vision_end_token_id);
        }
        if (images.len != 0) try tokens(a, &self.tok, &out, "\n");
        return out.toOwnedSlice(a);
    }

    fn hidden(self: *Engine, a: Allocator, ids: []const u32, images: []const vision.ImageData, progress: *const Progress) !A {
        var media_ops = Ops{ .a = a, .s = self.stream };
        defer media_ops.deinit();
        const grids = try a.alloc(mrope.ImageGrid, images.len);
        defer a.free(grids);
        const embeddings = try a.alloc(A, images.len);
        defer a.free(embeddings);
        for (images, 0..) |im, i| {
            if (i != 0) try vision.checkCancelled(progress);
            const tower = if (self.tower) |*v| v else return error.ClefNoVision;
            const shape = [_]c_int{ @intCast(im.grid_h * im.grid_w), @intCast(3 * vision.temporal * vision.patch * vision.patch) };
            const pixels = try media_ops.own(mlx.mlx_array_new_data(im.pixels.ptr, &shape, 2, .float32));
            embeddings[i] = try media_ops.own(try tower.forward(pixels, im.grid_h, im.grid_w));
            grids[i] = .{ .t = 1, .h = im.grid_h, .w = im.grid_w };
        }
        const positions = try a.alloc(i32, if (images.len != 0) 3 * ids.len else 0);
        defer a.free(positions);
        var axes: A = .{};
        var media: A = .{};
        if (images.len != 0) {
            const c = self.config;
            var ri = try mrope.getRopeIndex(a, ids, grids, &.{}, c.image_token_id, c.video_token_id, c.vision_start_token_id, vision.merge);
            defer ri.deinit();
            for (0..3) |axis| @memcpy(positions[axis * ids.len ..][0..ids.len], ri.pos[axis]);
            axes = try media_ops.own(mlx.mlx_array_new_data(positions.ptr, &.{ 3, @intCast(ids.len) }, 2, .int32));
            media = try media_ops.cat(embeddings, 1);
        }
        const input = try media_ops.own(mlx.mlx_array_new_data(ids.ptr, &.{ 1, @intCast(ids.len) }, 2, .uint32));
        const t = &self.trunk;
        // With no borrowed caches the table owns the slot, including QSA and recurrent state.
        defer t.table.release_slot.?(t.model, 1);
        var out: abi.ForwardOut = .{};
        const v = t.table.forward(t.model, &.{
            .mode = .prefill,
            .logits = .none,
            .want_hidden = true,
            .rows = @intCast(ids.len),
            .tokens = .{},
            .ids = .{ .ctx = input.ctx },
            .slots = .of(&.{1}),
            .positions = .of(&.{0}),
            .media = .{ .ctx = media.ctx },
            .mrope = .{ .ctx = axes.ctx },
        }, &out);
        if (out.logits.ctx != null) free(.{ .ctx = out.logits.ctx });
        const output = A{ .ctx = out.hidden.ctx };
        errdefer if (output.ctx != null) free(output);
        if (!v.isOk() or output.ctx == null) return error.TrunkForwardFailed;
        try mlx.check(mlx.mlx_array_eval(output));
        return output;
    }

    fn lexical(self: *Engine, o: *Ops, ids: []const u32) !A {
        const index = try o.own(mlx.mlx_array_new_data(ids.ptr, &.{@intCast(ids.len)}, 1, .uint32));
        const head = try self.trunk.weight(.head);
        if (head.scales.ctx != null) {
            // Dequantize only the option tokens. The full LM head stays packed.
            return o.own(try kit.blocks.embedding.gatherQuantizedRows(
                o.s,
                .{ .ctx = head.w.ctx },
                .{ .ctx = head.scales.ctx },
                .{ .ctx = head.biases.ctx },
                index,
                head.group_size,
                head.bits,
                .affine,
                .{ .ctx = null },
                .{ .value = .bfloat16, .has_value = true },
            ));
        }
        return o.own(try dtrunk.take(.{ .ctx = head.w.ctx }, index, 0, o.s));
    }

    fn score(self: *Engine, a: Allocator, enc: *const Encoded, qs: []const Question, images: []const vision.ImageData, progress: *const Progress) ![][]f64 {
        const hidden_states = try self.hidden(a, enc.ids, images, progress);
        defer free(hidden_states);
        return self.scoreHidden(a, enc, qs, hidden_states);
    }

    fn scoreHidden(self: *Engine, a: Allocator, enc: *const Encoded, qs: []const Question, hidden_states: A) ![][]f64 {
        var o = Ops{ .a = a, .s = self.stream };
        defer o.deinit();
        const head = Head{ .weights = &self.head_weights, .config = self.head_config, .ops = &o, .gelu = self.gelu };
        const h = try head.norm(try o.reshape(hidden_states, &.{ @intCast(enc.ids.len), self.head_config.hidden_size }), "hidden_norm");
        const memory = try head.linear(h, "memory_projection");
        const global = try o.rows(h, enc.ids.len - 1, enc.ids.len);
        const vectors = try a.alloc(A, qs.len);
        defer a.free(vectors);
        const lexical_options = try a.alloc(A, qs.len);
        defer a.free(lexical_options);
        const option_queries = try a.alloc(A, qs.len);
        defer a.free(option_queries);
        for (enc.questions, 0..) |q, i| {
            vectors[i] = try o.meanSpan(h, q.instruction);
            const contexts = try a.alloc(A, q.options.len);
            defer a.free(contexts);
            const lexical_rows = try a.alloc(A, q.options.len);
            defer a.free(lexical_rows);
            for (q.options, 0..) |span, j| {
                contexts[j] = try o.meanSpan(h, span);
                lexical_rows[j] = try o.reduce(mlx.mlx_mean_axis, try self.lexical(&o, enc.ids[span.start..span.end]), 0);
            }
            lexical_options[i] = try o.cat(lexical_rows, 0);
            option_queries[i] = try o.add(try o.add(try head.linear(try o.cat(contexts, 0), "option_context_projection"), try head.linear(lexical_options[i], "option_lexical_projection")), try head.linear(vectors[i], "option_question_projection"));
        }
        var routed = try o.cat(option_queries, 0);
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        for (0..self.head_config.routing_layers) |i| {
            const m = try head.norm(memory, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.memory_norm", .{i}));
            const q = try head.norm(routed, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.query_norm", .{i}));
            routed = try o.add(routed, try head.attention(q, m, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.attention", .{i})));
            const n = try head.norm(routed, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.feedforward_norm", .{i}));
            routed = try o.add(routed, try head.feedforward(n, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.feedforward.0", .{i}), try std.fmt.bufPrint(&b2, "evidence_layers.{d}.feedforward.3", .{i})));
        }
        const base_fields = try head.linear(try o.cat(vectors, 0), "question_projection");
        const options = try a.alloc(A, qs.len);
        defer a.free(options);
        const summaries = try a.alloc(A, qs.len);
        defer a.free(summaries);
        var offset: usize = 0;
        for (qs, 0..) |q, i| {
            options[i] = try o.rows(routed, offset, offset + q.options.len);
            offset += q.options.len;
            const field = try o.transpose(try o.rows(base_fields, i, i + 1), &.{ 1, 0 });
            const dots = try o.binary(mlx.mlx_matmul, options[i], field);
            const w = try o.softmax(try o.binary(mlx.mlx_divide, dots, try o.scalar(dots, @sqrt(@as(f32, @floatFromInt(self.head_config.width))))), 0);
            summaries[i] = try o.reduce(mlx.mlx_sum_axis, try o.mul(w, options[i]), 0);
        }
        const types = try a.alloc(u32, qs.len);
        defer a.free(types);
        for (qs, types) |q, *t| t.* = @backingInt(q.t);
        const type_ids = try o.own(mlx.mlx_array_new_data(types.ptr, &[_]c_int{@intCast(types.len)}, 1, .uint32));
        const type_embeddings = try o.own(try dtrunk.take(try weight(&self.head_weights, "type_embedding", ".weight"), type_ids, 0, o.s));
        var fields = try o.add(try o.add(try o.add(base_fields, try head.norm(try o.cat(summaries, 0), "option_summary_norm")), try head.linear(global, "global_projection")), type_embeddings);
        for (0..self.head_config.layers) |i| {
            const norm1 = try head.norm(fields, try std.fmt.bufPrint(&b1, "layers.{d}.norm1", .{i}));
            fields = try o.add(fields, try head.attention(norm1, norm1, try std.fmt.bufPrint(&b1, "layers.{d}.self_attn", .{i})));
            const norm2 = try head.norm(fields, try std.fmt.bufPrint(&b1, "layers.{d}.norm2", .{i}));
            fields = try o.add(fields, try head.attention(norm2, memory, try std.fmt.bufPrint(&b1, "layers.{d}.multihead_attn", .{i})));
            const norm3 = try head.norm(fields, try std.fmt.bufPrint(&b1, "layers.{d}.norm3", .{i}));
            fields = try o.add(fields, try head.feedforward(norm3, try std.fmt.bufPrint(&b1, "layers.{d}.linear1", .{i}), try std.fmt.bufPrint(&b2, "layers.{d}.linear2", .{i})));
        }
        fields = try head.norm(fields, "field_norm");
        const prior_weight = try weight(&self.head_weights, "prior_logit_scale", "");
        const joint_weight = try weight(&self.head_weights, "joint_logit_scale", "");
        const max_log = try o.scalar(prior_weight, @log(@as(f32, 100)));
        const prior_scale = try o.unary(mlx.mlx_exp, try o.binary(mlx.mlx_minimum, prior_weight, max_log));
        const joint_scale = try o.unary(mlx.mlx_exp, try o.binary(mlx.mlx_minimum, joint_weight, max_log));
        const gate = try o.unary(mlx.mlx_sigmoid, try weight(&self.head_weights, "residual_gate", ""));
        var probs: std.ArrayList([]f64) = .empty;
        errdefer {
            for (probs.items) |p| a.free(p);
            probs.deinit(a);
        }
        try probs.ensureTotalCapacityPrecise(a, qs.len);
        for (qs, 0..) |q, i| {
            const anchor = try o.transpose(try o.normalize(try o.add(vectors[i], global)), &.{ 1, 0 });
            const prior = try o.mul(prior_scale, try o.binary(mlx.mlx_matmul, try o.normalize(lexical_options[i]), anchor));
            const opts = try head.norm(options[i], "option_norm");
            const field = try o.rows(fields, i, i + 1);
            var rf = mlx.mlx_array_new();
            {
                errdefer free(rf);
                try mlx.check(mlx.mlx_broadcast_to(&rf, field, mlx.getShape(opts).ptr, mlx.getShape(opts).len, o.s));
                try o.arrays.append(o.a, rf);
            }
            const prod = try o.mul(rf, opts);
            const denom = try o.binary(mlx.mlx_maximum, try o.mul(try o.norm(rf), try o.norm(opts)), try o.scalar(opts, 1e-8));
            const cosine = try o.binary(mlx.mlx_divide, try o.reduce(mlx.mlx_sum_axis, prod, -1), denom);
            const diff = try o.unary(mlx.mlx_abs, try o.binary(mlx.mlx_subtract, rf, opts));
            const features = try o.cat(&.{ rf, opts, prod, diff }, -1);
            const residual = try head.feedforward(features, "residual_scorer.0", "residual_scorer.3");
            const logits = try o.add(prior, try o.mul(gate, try o.add(try o.mul(joint_scale, cosine), residual)));
            const p = try o.softmax(try o.own(try dtrunk.astype(logits, .float32, o.s)), 0);
            try mlx.check(mlx.mlx_array_eval(p));
            const values = mlx.mlx_array_data_float32(p).?[0..q.options.len];
            const result = try a.alloc(f64, values.len);
            for (values, result) |x, *y| y.* = x;
            probs.appendAssumeCapacity(result);
        }
        return probs.toOwnedSlice(a);
    }

    pub fn predict(self: *Engine, a: Allocator, model_id: []const u8, state: V, questions: *const Questions, max_length: usize, truncate: bool, images: []const vision.ImageData, progress: *const Progress) ![]u8 {
        const media_ids = try self.mediaTokens(a, images, max_length);
        defer a.free(media_ids);
        var enc = try encode(a, &self.tok, self.config, state, questions.qs, media_ids, max_length, truncate);
        defer enc.deinit(a);
        const probs = try self.score(a, &enc, questions.qs, images, progress);
        defer {
            for (probs) |p| a.free(p);
            a.free(probs);
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "{\"model\":");
        try djson.wireString(a, &out, model_id);
        try out.appendSlice(a, ",\"answers\":");
        try appendAnswers(a, &out, questions.qs, probs);
        try out.print(a, ",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0", .{enc.ids.len});
        if (enc.truncated_tokens != 0) try out.print(a, ",\"truncated_tokens\":{d}", .{enc.truncated_tokens});
        try out.appendSlice(a, "}}");
        return out.toOwnedSlice(a);
    }
};
