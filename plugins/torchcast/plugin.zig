//! Torchcast Decision on `POST /v1/decisions` (torchcast-ai/torchcast-decision-4b): typed decisions read from the
//! letters A-Z at the end of a one-pass chat prompt. The trunk is the server's own qwen3_5 table, reached through
//! `Host.model_claimant`; the prompt is read both ways in its full-attention layers (`Forward.bidirectional`), as the
//! packs were trained. One request at a time, each question its own forward from an empty cache.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const mlx = kit.mlx;
const trunk_mod = kit.bases.trunk;
const Trunk = trunk_mod.Trunk;
const Tokenizer = kit.tokenizer.Tokenizer;
pub const config = @import("config.zig");
pub const decide = @import("decide.zig");

pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "torchcast",
    .kind = .media,
    .claims = &config.model_types,
};

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of("decision_config.json"),
    .modality = .decision,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const A = mlx.mlx_array;

fn free(x: A) void {
    _ = mlx.mlx_array_free(x);
}

/// The request bounds the host passes in `LoadCtx.settings_json` (`MLX_SERVE_LAYA_MAX_QUESTIONS` /
/// `_MAX_INPUT_TOKENS`), shared with the built-in decision models.
const Limits = struct {
    max_questions: usize = 64,
    max_input_tokens: usize = 32 * 1024,

    fn parse(settings_json: []const u8) Limits {
        var l: Limits = .{};
        var buf: [1024]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&buf);
        const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), settings_json, .{}) catch return l;
        if (v != .object) return l;
        inline for (.{ "max_questions", "max_input_tokens" }) |k| if (v.object.get(k)) |x| {
            if (x == .integer and x.integer > 0) @field(l, k) = @intCast(x.integer);
        };
        return l;
    }
};

pub const Engine = struct {
    trunk: Trunk,
    tok: Tokenizer,
    folder: decide.Folder,
    /// The chat template's text: the added tokens it writes are what caller text may not spell.
    template: []u8,
    /// The LM head's rows of the letters A-Z, dequantized to f32, transposed: `[hidden, 26]`.
    letters_t: A,
    s: mlx.mlx_stream,
    limits: Limits = .{},
    answer: []u8 = &.{},

    pub fn open(io: std.Io, a: std.mem.Allocator, dir: []const u8, host: *const kit.abi.host.Host, s: mlx.mlx_stream) !*Engine {
        const self = try a.create(Engine);
        errdefer a.destroy(self);
        self.s = s;
        self.answer = &.{};
        self.folder = blk: {
            const text = try readFile(io, a, dir, "decision_config.json");
            defer a.free(text);
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            break :blk try decide.Folder.parse(arena.allocator(), text);
        };
        self.template = readFile(io, a, dir, "chat_template.jinja") catch try a.dupe(u8, "");
        errdefer a.free(self.template);

        self.trunk = try Trunk.parseVia(io, a, dir, host, "{}");
        var loaded = false;
        errdefer self.trunk.close(loaded);
        if (!std.mem.startsWith(u8, self.trunk.parsed.shell.model_type.slice(), "qwen3_5")) return error.TorchcastUnsupportedTrunk;

        self.tok = try kit.tokenizer.loadTokenizer(io, a, dir);
        errdefer self.tok.deinit();
        const letters = try self.letterIds(a);
        if (self.folder.letter_ids) |want| if (!std.mem.eql(u32, &want, &letters)) return error.TorchcastLetterIdsDiffer;

        // The reference reads the letters off an fp forward: the lossy int8 prefill moves them by up to 0.02.
        self.trunk.settings_json = "{\"int8_prefill\":false}";
        try self.trunk.load(io, a, dir, s, null);
        loaded = true;
        self.letters_t = try self.letterRows(&letters);
        return self;
    }

    pub fn deinit(self: *Engine, a: std.mem.Allocator) void {
        free(self.letters_t);
        self.trunk.close(true);
        self.tok.deinit();
        a.free(self.template);
        a.free(self.answer);
        a.destroy(self);
    }

    /// `prompt.check_tokenizer`: each letter one token of its own, also right after a prompt.
    fn letterIds(self: *const Engine, a: std.mem.Allocator) ![decide.MAX_OPTIONS]u32 {
        const probe = decide.FRAME_HEAD ++ "Evidence:\ns\n\nQuestion: q\nOptions:\nA) yes\nB) no" ++ decide.FRAME_TAIL;
        const base = try self.tok.encode(a, probe);
        defer a.free(base);
        var out: [decide.MAX_OPTIONS]u32 = undefined;
        for (decide.LETTERS, &out, 0..) |letter, *id, i| {
            const t = try self.tok.encode(a, &.{letter});
            defer a.free(t);
            if (t.len != 1) return error.TorchcastLetterNotOneToken;
            const both = try self.tok.encode(a, probe ++ .{letter});
            defer a.free(both);
            if (both.len != base.len + 1 or !std.mem.eql(u32, both[0..base.len], base) or both[base.len] != t[0]) return error.TorchcastLetterNotOneToken;
            for (out[0..i]) |prev| if (prev == t[0]) return error.TorchcastLetterNotOneToken;
            id.* = t[0];
        }
        return out;
    }

    /// The head's rows of `ids`, as the reference reads them: gathered, dequantized at the head's own width, f32.
    fn letterRows(self: *Engine, ids: []const u32) !A {
        const s = self.s;
        const w = try self.trunk.weight(.head);
        const shape = [_]c_int{@intCast(ids.len)};
        const idx = mlx.mlx_array_new_data(ids.ptr, &shape, 1, .uint32);
        defer free(idx);
        var rows = mlx.mlx_array_new();
        defer free(rows);
        try mlx.check(mlx.mlx_take_axis(&rows, .{ .ctx = w.w.ctx }, idx, 0, s));
        var dense = mlx.mlx_array_new();
        defer free(dense);
        if (w.scales.ctx == null) {
            try mlx.check(mlx.mlx_array_set(&dense, rows));
        } else {
            if (w.biases.ctx == null) return error.TorchcastUnsupportedHeadQuant;
            const hidden: c_int = @intCast(self.trunk.parsed.shell.hidden_size);
            const packed_cols = mlx.getShape(.{ .ctx = w.w.ctx })[1];
            const groups = mlx.getShape(.{ .ctx = w.scales.ctx })[1];
            const bits = @divExact(packed_cols * 32, hidden);
            const gs = @divExact(hidden, groups);
            var sc = mlx.mlx_array_new();
            defer free(sc);
            var bi = mlx.mlx_array_new();
            defer free(bi);
            try mlx.check(mlx.mlx_take_axis(&sc, .{ .ctx = w.scales.ctx }, idx, 0, s));
            try mlx.check(mlx.mlx_take_axis(&bi, .{ .ctx = w.biases.ctx }, idx, 0, s));
            try mlx.check(mlx.mlx_dequantize(&dense, rows, sc, bi, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = false }, s));
        }
        var f = mlx.mlx_array_new();
        defer free(f);
        try mlx.check(mlx.mlx_astype(&f, dense, .float32, s));
        var t = mlx.mlx_array_new();
        errdefer free(t);
        try mlx.check(mlx.mlx_transpose(&t, f, s));
        try mlx.check(mlx.mlx_array_eval(t));
        return t;
    }

    /// One prompt's tokens: the caller's text inside the chat frame, its added tokens read as plain text.
    pub fn promptIds(self: *const Engine, a: std.mem.Allocator, content: []const u8) ![]u32 {
        const marked = try self.tok.markControlTokens(a, content, .{ .template = self.template });
        defer if (marked) |m| a.free(m);
        const text = try std.mem.concat(a, u8, &.{ decide.FRAME_HEAD, marked orelse content, decide.FRAME_TAIL });
        defer a.free(text);
        return if (marked != null) self.tok.encodeMarked(a, text) else self.tok.encode(a, text);
    }

    /// The letters' logits at the prompt's last position, the prompt read both ways.
    pub fn letterLogits(self: *Engine, ids: []const u32, k: usize, out: []f64) !void {
        const s = self.s;
        var cache = try trunk_mod.Cache.init(gpa, self.trunk.parsed.shell.num_hidden_layers);
        defer cache.deinit();
        const shape = [_]c_int{ 1, @intCast(ids.len) };
        const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 2, .uint32);
        defer free(arr);
        const h = try self.trunk.forward(&cache, arr, .{ .bidirectional = true });
        defer free(h);
        const hidden: c_int = @intCast(self.trunk.parsed.shell.hidden_size);
        const n: c_int = @intCast(ids.len);
        const start = [_]c_int{ 0, n - 1, 0 };
        const stop = [_]c_int{ 1, n, hidden };
        const strides = [_]c_int{ 1, 1, 1 };
        var last = mlx.mlx_array_new();
        defer free(last);
        try mlx.check(mlx.mlx_slice(&last, h, &start, 3, &stop, 3, &strides, 3, s));
        var lf = mlx.mlx_array_new();
        defer free(lf);
        try mlx.check(mlx.mlx_astype(&lf, last, .float32, s));
        const flat_shape = [_]c_int{ 1, hidden };
        var flat = mlx.mlx_array_new();
        defer free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, lf, &flat_shape, 2, s));
        var z = mlx.mlx_array_new();
        defer free(z);
        try mlx.check(mlx.mlx_matmul(&z, flat, self.letters_t, s));
        try mlx.check(mlx.mlx_array_eval(z));
        const data = mlx.mlx_array_data_float32(z) orelse return error.MlxError;
        for (out[0..k], data[0..k]) |*o, v| {
            if (!std.math.isFinite(v)) return error.TorchcastNonFinite;
            o.* = v;
        }
    }

    /// The response for one request: `{"answers", "usage", "model"}`, as the reference server writes it.
    pub fn run(self: *Engine, a: std.mem.Allocator, r: *decide.Refusal, body: std.json.ObjectMap, model_id: []const u8, progress: *const abi.Progress) ![]u8 {
        try decide.checkImages(a, r, body);
        const state_v = body.get("state") orelse return error.TorchcastMissingState;
        const questions = body.get("questions") orelse return error.TorchcastMissingQuestions;
        const state = try decide.stateText(a, state_v);
        const qs = try decide.prepare(a, r, &self.folder, questions, self.limits.max_questions);
        const Reader = struct {
            e: *Engine,
            a: std.mem.Allocator,
            used: *usize,
            max: usize,
            pub fn read(rd: @This(), content: []const u8, k: usize) !decide.Read {
                if (!std.unicode.utf8ValidateSlice(content)) return error.TorchcastLoneSurrogate;
                const ids = try rd.e.promptIds(rd.a, content);
                if (ids.len > decide.BUDGET) return error.TorchcastPromptTooLong;
                rd.used.* += ids.len;
                if (rd.used.* > rd.max) return error.TooManyInputTokens;
                const z = try rd.a.alloc(f64, k);
                try rd.e.letterLogits(ids, k, z);
                return .{ .z = z, .tokens = ids.len };
            }
        };
        var used: usize = 0;
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"answers\": {");
        var tokens: usize = 0;
        for (qs, 0..) |q, i| {
            if (progress.boundary(progress.ctx)) return error.ClientLeft;
            if (i > 0) try out.appendSlice(a, ", ");
            try decide.jsonString(a, &out, q.key);
            try out.appendSlice(a, ": ");
            tokens += try decide.answer(a, &out, &self.folder, state, q, Reader{ .e = self, .a = a, .used = &used, .max = self.limits.max_input_tokens });
            progress.report(progress.ctx, .of("decide"), @intCast(i + 1), @intCast(qs.len));
        }
        try out.print(a, "}}, \"usage\": {{\"input_tokens\": {d}, \"output_tokens\": 0}}, \"model\": ", .{tokens});
        try decide.jsonString(a, &out, model_id);
        try out.append(a, '}');
        return gpa.dupe(u8, out.items);
    }
};

fn readFile(io: std.Io, a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(4 << 20));
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const host = ctx.host orelse {
        out.* = abi.Verdict.refuse(.unsupported, "torchcast: the host passed no host table");
        return null;
    };
    const s: mlx.mlx_stream = if (ctx.stream.ctx != null) .{ .ctx = ctx.stream.ctx } else mlx.gpuStream();
    const e = Engine.open(io, gpa, ctx.model_dir.slice(), host, s) catch |err| {
        out.* = abi.Verdict.named(.unsupported, loadMessage(err));
        return null;
    };
    e.limits = Limits.parse(ctx.settings_json.slice());
    return e;
}

fn loadMessage(err: anyerror) []const u8 {
    return switch (err) {
        error.HostHasNoModelClaimant => "torchcast: this mlx-serve cannot lend a plugin its qwen3_5 trunk (Host.model_claimant); update mlx-serve",
        error.TrunkUnsupported, error.TorchcastUnsupportedTrunk => "torchcast: the pack's trunk is not one this server serves as qwen3_5",
        error.TorchcastLetterIdsDiffer => "torchcast: the tokenizer's letter ids differ from letter_token_ids in decision_config.json",
        error.TorchcastLetterNotOneToken => "torchcast: a letter A-Z is not one token of its own after the prompt: not a Torchcast Decision tokenizer",
        error.TorchcastBadDecisionConfig => "torchcast: decision_config.json is not the Torchcast Decision format",
        error.TorchcastUnknownPromptFormat => "torchcast: decision_config.json does not name the jev_render_v3 prompt format",
        error.TorchcastUnsupportedHeadQuant => "torchcast: the LM head's quantization is not affine or dense",
        else => @errorName(err),
    };
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.deinit(gpa);
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const body = std.json.parseFromSliceLeaky(std.json.Value, a, req.body.slice(), .{ .max_value_len = 16 << 20 }) catch
        return abi.Verdict.refuse(.unsupported, "request body is not valid JSON");
    if (body != .object) return abi.Verdict.refuse(.unsupported, "request body must be a JSON object");
    var r: decide.Refusal = .{};
    const answer = e.run(a, &r, body.object, req.model_id.slice(), progress) catch |err| return switch (err) {
        error.TorchcastRefused => req.refuseFmt(.unsupported, "torchcast: the request was refused", "{s}", .{r.msg}),
        error.TorchcastMissingState => abi.Verdict.refuse(.unsupported, "missing 'state'"),
        error.TorchcastMissingQuestions => abi.Verdict.refuse(.unsupported, "missing 'questions'"),
        error.TooManyQuestions => req.refuseFmt(.unsupported, "too many questions in one request (MLX_SERVE_LAYA_MAX_QUESTIONS)", "too many questions in one request (limit {d}, MLX_SERVE_LAYA_MAX_QUESTIONS)", .{e.limits.max_questions}),
        error.TooManyInputTokens => req.refuseFmt(.unsupported, "the questions total too many input tokens (MLX_SERVE_LAYA_MAX_INPUT_TOKENS); split them over several requests", "the questions total more than {d} input tokens (MLX_SERVE_LAYA_MAX_INPUT_TOKENS); split them over several requests", .{e.limits.max_input_tokens}),
        error.TorchcastPromptTooLong => req.refuseFmt(.unsupported, "a Torchcast prompt is longer than its 16384-token budget; shorten the state", "a Torchcast prompt is longer than its {d}-token budget (the reference cuts the state's middle; this server does not): shorten the state", .{decide.BUDGET}),
        error.TorchcastTooManyFinalists => abi.Verdict.refuse(.unsupported, "a Torchcast choice with more than 208 options needs a second knock-out round, which this server does not run; split the options"),
        error.TorchcastLoneSurrogate => abi.Verdict.refuse(.unsupported, "the request carries a lone UTF-16 surrogate, which the tokenizer cannot read"),
        error.ClientLeft => abi.Verdict.refuse(.failed, "the client left"),
        else => abi.Verdict.named(.failed, @errorName(err)),
    };
    gpa.free(e.answer);
    e.answer = answer;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.answer.len == 0) return abi.Verdict.refuse(.failed, "torchcast: no finished job to encode");
    out.* = .of(e.answer);
    return .ok;
}

/// A tiny random Torchcast pack: the kit's two-layer qwen3_5 trunk over a byte tokenizer whose chat specials are
/// added tokens, and a `decision_config.json` with the byte letters A-Z.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    var t = kit.sdk.tensors.Tensors.init(a, 81);
    try kit.sdk.tiny_qwen35.weights(&t);
    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 256, .content = "<|im_start|>" }, .{ .id = 257, .content = "<|im_end|>" },
        .{ .id = 258, .content = "<think>" },      .{ .id = 259, .content = "</think>" },
    };
    return .{
        .files = try a.dupe(kit.sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = kit.sdk.tiny_qwen35.config },
            .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
            .{ .name = "tokenizer_config.json", .bytes = "{}" },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "decision_config.json", .bytes =
            \\{"letter_token_ids":[65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90],
            \\ "temperature_by_type":{"noul":1.3,"choice":1.1,"score":1.1},"max_options_per_pass":26,
            \\ "wide_choice":{"group":25,"keep":3,"residual":0.001},"prompt_format":"jev_render_v3",
            \\ "attention_mode":"noncausal_full_attention","noul_floor":0.801}
            },
        }),
        .body =
        \\{"state":"the order arrived broken","questions":{"refund":{"type":"noul","instructions":"refund?"},"tone":{"type":"choice","instructions":"tone","criteria":["calm","angry"]}}}
        ,
    };
}

test {
    _ = config;
    _ = decide;
}
