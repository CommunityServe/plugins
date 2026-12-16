//! End-to-end native MLX SheetSage2 audio-to-ABC transcriber (`pipeline_sheetsage2.py`).
//! Resolves `m-a-p/MERT-v2-FullSong` relative to the SheetSage2 pack directory (in-pack `mert2/` or sibling
//! `MERT-v2-FullSong`), keeps MERT2 + BART loaded on the host stream, runs sliding-window encoding + grammar-constrained
//! decoding, stitches events across windows, and emits validated two-voice (or `melody_only`) ABC notation.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const audio_mod = @import("audio.zig");
const mert2_mod = @import("mert2.zig");
const decoder_mod = @import("decoder.zig");
const tok = @import("tokenizer.zig");
const grammar = @import("grammar.zig");
const notation = @import("notation.zig");

fn hasWeights(io: std.Io, dir: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const w = std.fmt.bufPrint(&buf, "{s}/model.safetensors", .{dir}) catch return false;
    std.Io.Dir.cwd().access(io, w, .{}) catch return false;
    const c = std.fmt.bufPrint(&buf, "{s}/config.json", .{dir}) catch return false;
    std.Io.Dir.cwd().access(io, c, .{}) catch return false;
    return true;
}

/// Resolves the `MERT-v2-FullSong` directory relative to SheetSage2's `model_dir`:
/// 1. In-pack: `<model_dir>/mert2` (hermetic fixtures or bundled packs)
/// 2. Sibling: `<parent>/MERT-v2-FullSong` (`<root>/m-a-p/SheetSage2` beside `<root>/m-a-p/MERT-v2-FullSong`)
/// 3. Nested sibling: `<parent>/m-a-p/MERT-v2-FullSong`
pub fn resolveMertDir(io: std.Io, a: std.mem.Allocator, model_dir: []const u8) !?[]u8 {
    const clean = std.mem.trimEnd(u8, model_dir, "/");
    {
        const in_pack = try std.fmt.allocPrint(a, "{s}/mert2", .{clean});
        if (hasWeights(io, in_pack)) return in_pack;
        a.free(in_pack);
    }
    if (std.fs.path.dirname(clean)) |parent| {
        const sibling = try std.fmt.allocPrint(a, "{s}/MERT-v2-FullSong", .{parent});
        if (hasWeights(io, sibling)) return sibling;
        a.free(sibling);

        const nested = try std.fmt.allocPrint(a, "{s}/m-a-p/MERT-v2-FullSong", .{parent});
        if (hasWeights(io, nested)) return nested;
        a.free(nested);
    }
    return null;
}

pub const Tick = struct {
    ctx: ?*anyopaque = null,
    step: ?*const fn (ctx: ?*anyopaque, done: u32, total: u32) anyerror!void = null,

    fn at(self: Tick, done: usize, total: usize) !void {
        if (self.step) |f| try f(self.ctx, @intCast(done), @intCast(total));
    }
};

const CacheCap = struct {
    prev: usize,
    active: bool,

    fn lower(limit: usize) CacheCap {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, limit) != 0) return .{ .prev = 0, .active = false };
        if (prev != 0 and prev < limit) {
            var dummy: usize = 0;
            _ = mlx.mlx_set_cache_limit(&dummy, prev);
            return .{ .prev = prev, .active = false };
        }
        return .{ .prev = prev, .active = true };
    }

    fn restore(self: CacheCap) void {
        if (!self.active) return;
        var dummy: usize = 0;
        _ = mlx.mlx_set_cache_limit(&dummy, self.prev);
    }
};

pub const Engine = struct {
    a: std.mem.Allocator,
    encoder: *mert2_mod.Mert2,
    dec: *decoder_mod.BartDecoder,

    pub fn load(
        io: std.Io,
        a: std.mem.Allocator,
        model_dir: []const u8,
        mert_cfg: mert2_mod.Config,
        dec_cfg: decoder_mod.Config,
        s: mlx.mlx_stream,
    ) !*Engine {
        const mert_dir = (try resolveMertDir(io, a, model_dir)) orelse return error.Mert2Missing;
        defer a.free(mert_dir);

        const cap = CacheCap.lower(2 << 30);
        defer cap.restore();

        log.info("[sheetsage2] loading MERT-v2-FullSong ({s}) + SheetSage2 ({s})\n", .{ mert_dir, model_dir });
        const encoder = try mert2_mod.Mert2.load(a, mert_dir, model_dir, mert_cfg, s);
        errdefer encoder.deinit();
        const dec = try decoder_mod.BartDecoder.load(a, model_dir, dec_cfg, s);
        errdefer dec.deinit();

        const self = try a.create(Engine);
        self.* = .{ .a = a, .encoder = encoder, .dec = dec };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.dec.deinit();
        self.encoder.deinit();
        self.a.destroy(self);
    }

    /// Transcribes a 24 kHz mono PCM waveform into a validated two-voice (or `melody_only`) ABC score (owned by `a`).
    pub fn transcribe(
        self: *const Engine,
        a: std.mem.Allocator,
        pcm_24k: []const f32,
        melody_only: bool,
        tick: Tick,
    ) ![]u8 {
        const cap = CacheCap.lower(2 << 30);
        defer cap.restore();

        const duration = @as(f64, @floatFromInt(pcm_24k.len)) / @as(f64, audio_mod.SAMPLE_RATE);
        const windows = try audio_mod.slidingWindowPlan(a, duration, audio_mod.WINDOW_SECONDS, 200.0, 100.0);
        defer a.free(windows);

        try tick.at(0, windows.len);
        log.info("[sheetsage2] transcribing {d:.1} s ({d} window(s), melody_only={})\n", .{ duration, windows.len, melody_only });

        var stitched: std.ArrayList(tok.DecodedEvent) = .empty;
        defer {
            for (stitched.items) |*e| e.deinit(a);
            stitched.deinit(a);
        }

        const logits = try a.alloc(f32, self.dec.cfg.vocab_size);
        defer a.free(logits);

        for (windows, 0..) |win, wi| {
            try tick.at(wi + 1, windows.len);
            const seg = try audio_mod.sliceWindow(a, pcm_24k, win.start, audio_mod.WINDOW_SECONDS);
            defer a.free(seg);

            const mem = try self.encoder.encode(seg);
            defer _ = mlx.mlx_array_free(mem);

            var sess = try self.dec.startSession(mem);
            defer sess.deinit();

            var prefix_owned: ?[]u32 = null;
            defer if (prefix_owned) |p| a.free(p);
            var base_subbeat: u32 = 0;
            if (wi > 0) {
                if (try grammar.buildOverlapPrefix(a, stitched.items, win.start, win.prefix_end)) |ov| {
                    if (ov.tokens.len + 64 < self.dec.cfg.max_output_seq_len) {
                        prefix_owned = ov.tokens;
                        base_subbeat = ov.base_subbeat;
                    } else {
                        a.free(ov.tokens);
                    }
                }
            }
            const prefix: []const u32 = prefix_owned orelse &tok.FULL_PROMPT_PREFIX;

            var gstate: grammar.PromptGrammarState = .{};
            const out_idx = std.mem.indexOfScalar(u32, prefix, tok.OUT_TOKEN) orelse return error.MissingOutToken;
            for (prefix[out_idx + 1 ..]) |t| _ = try gstate.update(t);

            var seq: std.ArrayList(u32) = .empty;
            defer seq.deinit(a);
            try seq.appendSlice(a, prefix);

            try self.dec.step(&sess, prefix, logits);
            var steps: usize = prefix.len;
            while (steps < self.dec.cfg.max_output_seq_len) : (steps += 1) {
                const next_tok = gstate.argmaxAllowed(logits);
                try seq.append(a, next_tok);
                var finished = try gstate.update(next_tok);
                if (!finished) {
                    if (win.generation_stop) |stop_t| {
                        if (next_tok >= tok.TIME_START and next_tok < tok.TIME_END) {
                            const sec = @as(f64, @floatFromInt(next_tok - tok.TIME_START)) / @as(f64, tok.TIME_HZ);
                            if (sec >= stop_t) {
                                try seq.append(a, tok.EOS_TOKEN);
                                finished = true;
                            }
                        }
                    }
                }
                if (finished or steps + 1 >= self.dec.cfg.max_output_seq_len) break;
                if (steps % 64 == 0) try tick.at(wi + 1, windows.len);
                try self.dec.step(&sess, &.{next_tok}, logits);
            }
            if (seq.items[seq.items.len - 1] != tok.EOS_TOKEN) try seq.append(a, tok.EOS_TOKEN);

            var decoded = try tok.decodeSequence(a, seq.items);
            defer {
                for (decoded.items) |*e| e.deinit(a);
                decoded.deinit(a);
            }
            var tmap = try grammar.EventTimeMap.build(a, decoded.items, audio_mod.WINDOW_SECONDS);
            defer tmap.deinit(a);
            try grammar.appendStitchedWindow(a, &stitched, decoded.items, &tmap, win.start, win.accept_start, win.accept_end, duration, base_subbeat);
        }

        return notation.generateAbc(a, stitched.items, duration, melody_only);
    }
};

// ── tests ──

const testing = std.testing;

test "sheetsage2 transcribe: resolveMertDir finds sibling and in-pack layouts" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);

    try tmp.dir.createDirPath(io, "m-a-p/SheetSage2");
    const ss_dir = try std.fmt.allocPrint(testing.allocator, "{s}/m-a-p/SheetSage2", .{root});
    defer testing.allocator.free(ss_dir);
    try testing.expect((try resolveMertDir(io, testing.allocator, ss_dir)) == null);

    // Sibling `<root>/m-a-p/MERT-v2-FullSong`.
    try tmp.dir.createDirPath(io, "m-a-p/MERT-v2-FullSong");
    try tmp.dir.writeFile(io, .{ .sub_path = "m-a-p/MERT-v2-FullSong/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m-a-p/MERT-v2-FullSong/model.safetensors", .data = "x" });
    const found_sib = (try resolveMertDir(io, testing.allocator, ss_dir)).?;
    defer testing.allocator.free(found_sib);
    try testing.expect(std.mem.endsWith(u8, found_sib, "/m-a-p/MERT-v2-FullSong"));

    // In-pack `<ss_dir>/mert2` takes precedence when present.
    try tmp.dir.createDirPath(io, "m-a-p/SheetSage2/mert2");
    try tmp.dir.writeFile(io, .{ .sub_path = "m-a-p/SheetSage2/mert2/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m-a-p/SheetSage2/mert2/model.safetensors", .data = "x" });
    const found_in = (try resolveMertDir(io, testing.allocator, ss_dir)).?;
    defer testing.allocator.free(found_in);
    try testing.expect(std.mem.endsWith(u8, found_in, "/m-a-p/SheetSage2/mert2"));
}
