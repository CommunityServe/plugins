//! Each stage computes in its own scope. Its result is evaluated before its temporaries are freed, so the
//! transient peak is the largest stage's, not the sum.

const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const model_mod = @import("mlx_serve").weights.load;

const config = @import("config.zig");
const common = @import("common.zig");
const npz = @import("npz.zig");
const ref_audio = @import("ref_audio.zig");
const s2mel_mod = @import("s2mel.zig");
const dsp = @import("ref_fe/ref_dsp.zig");
const w2v_mod = @import("ref_fe/ref_w2v.zig");
const campplus_mod = @import("ref_fe/ref_campplus.zig");

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = mlx_scope.Scope;

/// The featurizer's and the fbank's rate (`REF_SR_W2V`).
const w2v_rate: u32 = 16000;
/// The log-mel's rate (`REF_SR_MEL`). It is the pack's `sample_rate`, which `config.Config.supportedLayout` pins.
const mel_rate: u32 = 22050;
/// The published `stats.npz` is 8.7 KiB. A file past this size is not one.
const stats_max_bytes: usize = 1 << 20;

/// What a WAV reference has to yield, the whole cache or `spk_cond_emb` alone. An emotion reference is read by
/// `spk_cond_emb` alone.
pub const Need = enum { full, speaker };

/// The cancel boundary, polled between the stages.
pub const Cancel = struct {
    probe: ?*const fn (ctx: ?*anyopaque) bool = null,
    ctx: ?*anyopaque = null,

    fn hit(self: Cancel) bool {
        const p = self.probe orelse return false;
        return p(self.ctx);
    }
};

pub const RefFrontend = struct {
    alloc: std.mem.Allocator,
    feat: dsp.Featurizer,
    fbank: dsp.Fbank,
    mel: dsp.Mel,
    /// The sinc resamplers for the last request's rate, one to 16 kHz and one to the mel rate. A request that
    /// brings another rate rebuilds them. Each kernel is at most 16 MiB (`dsp.max_kernel_taps`).
    to16: ?dsp.Resampler = null,
    to_mel: ?dsp.Resampler = null,
    w2v: w2v_mod.W2VBert,
    campplus: campplus_mod.CampPlus,
    /// From `stats.npz`: `mean`, and `sqrt(var)` as the converter takes it. Each is f32 [1024].
    mean: Array,
    std_: Array,

    /// Loads the three frontend files of `model_dir`, which `config.frontend_files` names, resident on `s`. The
    /// caller checked that they are all there. A tensor the models do not declare, or one of another dtype or
    /// shape, is refused by name (`MissingRefFeWeight`, `BadRefFeWeight`). `stats.npz` without `mean` and `var`
    /// as f32 [1024] is refused the same way (`BadFrontendStats`).
    pub fn load(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8, s: S) !RefFrontend {
        var feat = try dsp.Featurizer.init();
        errdefer feat.deinit();
        var fbank = try dsp.Fbank.init(alloc);
        errdefer fbank.deinit();
        var mel = try dsp.Mel.init(alloc);
        errdefer mel.deinit();

        var w2v_w = try model_mod.loadWeightsFile(alloc, model_dir, config.frontend_files[0]);
        defer w2v_w.deinit();
        var w2v = try w2v_mod.W2VBert.load(&w2v_w);
        errdefer w2v.deinit(alloc);
        var cp_w = try model_mod.loadWeightsFile(alloc, model_dir, config.frontend_files[1]);
        defer cp_w.deinit();
        var campplus = try campplus_mod.CampPlus.load(&cp_w);
        errdefer campplus.deinit(alloc);

        var stats: Stats = undefined;
        try loadStats(io, alloc, model_dir, s, &stats);
        return .{
            .alloc = alloc,
            .feat = feat,
            .fbank = fbank,
            .mel = mel,
            .w2v = w2v,
            .campplus = campplus,
            .mean = stats.mean,
            .std_ = stats.std,
        };
    }

    pub fn deinit(self: *RefFrontend) void {
        self.w2v.deinit(self.alloc);
        self.campplus.deinit(self.alloc);
        _ = mlx.mlx_array_free(self.mean);
        _ = mlx.mlx_array_free(self.std_);
        if (self.to16) |*r| r.deinit();
        if (self.to_mel) |*r| r.deinit();
        self.mel.deinit();
        self.fbank.deinit();
        self.feat.deinit();
        self.* = undefined;
    }

    /// Builds the speaker cache of a WAV reference, as `_ref_features` in `windextts_mlx/inference.py` does.
    /// `audio` is mono and cut. `lr` is the loaded pack's length regulator. The stages run in the reference's
    /// order. The result's host arrays belong to `alloc`.
    pub fn cacheFromWav(
        self: *RefFrontend,
        alloc: std.mem.Allocator,
        audio: ref_audio.Audio,
        lr: *const s2mel_mod.S2Mel,
        need: Need,
        cancel: Cancel,
        s: S,
    ) !npz.SpeakerCache {
        var cache = npz.SpeakerCache{};
        errdefer cache.deinit(alloc);

        var kept = Scope.init(alloc, s);
        defer kept.deinit();

        var sub = Scope.init(alloc, s);
        defer sub.deinit();
        const n: c_int = @intCast(audio.pcm.len);
        const a = try hand(&sub, &kept, try sub.fromF32(audio.pcm, &.{ 1, n }));

        const a16 = blk: {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            break :blk try hand(&sc, &kept, try self.audio16(&sc, a, audio.rate));
        };
        const feat: dsp.Featurizer.Out = blk: {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            const out = try self.feat.run(&sc, a16);
            break :blk .{ .out = try hand(&sc, &kept, out.out), .mask = try hand(&sc, &kept, out.mask) };
        };
        if (cancel.hit()) return error.Cancelled;
        const spk = blk: {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            break :blk try hand(&sc, &kept, try self.speaker(&sc, feat));
        };
        if (cancel.hit()) return error.Cancelled;
        const t: usize = @intCast(mlx.getShape(spk)[1]);
        cache.T = t;
        cache.spk_cond_emb = try hostF32(alloc, s, spk, t * @as(usize, @intCast(w2v_mod.hidden)));
        if (need == .speaker) return cache;

        const style_vec = blk: {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            const f = try self.spectrum(&sc, a16);
            break :blk try hand(&sc, &kept, try self.style(&sc, f));
        };
        cache.style = try hostF32(alloc, s, style_vec, @intCast(campplus_mod.embedding_size));
        const mel = blk: {
            var sc = Scope.init(alloc, s);
            defer sc.deinit();
            const am = try self.audioMel(&sc, a, audio.rate);
            break :blk try hand(&sc, &kept, try self.logMel(&sc, am));
        };
        const msh = mlx.getShape(mel);
        const bands: usize = @intCast(lr.cfg.mel_bands);
        if (msh.len != 3 or msh[1] != bands or msh[2] < 1) {
            log.err("[indextts] reference mel is {any}, expected [1, {d}, Tm]\n", .{ msh, bands });
            return error.UnsupportedIndexttsGeometry;
        }
        const tm: usize = @intCast(msh[2]);
        cache.mel_T = tm;
        cache.ref_mel = try hostF32(alloc, s, mel, bands * tm);
        if (cancel.hit()) return error.Cancelled;

        const pc = lr.promptCondition(spk, tm, s) catch |err| return fail("reference prompt_condition failed", .{}, err);
        defer _ = mlx.mlx_array_free(pc);
        cache.prompt_condition = try hostF32(alloc, s, pc, tm * @as(usize, @intCast(lr.cfg.length_channels)));
        return cache;
    }

    /// `extract_spk_cond` (`windextts_mlx/inference.py`). The featurizer's frames pass through w2v-bert-2.0's
    /// first 17 layers, then `(x - mean) / std`.
    fn speaker(self: *const RefFrontend, sc: *Scope, feat: dsp.Featurizer.Out) !Array {
        const h = try self.w2v.run(sc, feat.out, feat.mask);
        return sc.div(try sc.sub(h, self.mean), self.std_);
    }

    fn spectrum(self: *const RefFrontend, sc: *Scope, a16: Array) !Array {
        return self.fbank.run(sc, a16);
    }

    /// `extract_style` (`windextts_mlx/inference.py`). It runs CAMPPlus over the frame-mean-removed fbank and
    /// returns `[1, 192]`.
    fn style(self: *const RefFrontend, sc: *Scope, fb: Array) !Array {
        return self.campplus.run(sc, try campplus_mod.frameMeanRemoved(sc, fb));
    }

    fn logMel(self: *const RefFrontend, sc: *Scope, am: Array) !Array {
        return self.mel.run(sc, am);
    }

    fn audio16(self: *RefFrontend, sc: *Scope, a: Array, rate: u32) !Array {
        return (try self.resampler(&self.to16, rate, w2v_rate)).run(sc, a);
    }

    fn audioMel(self: *RefFrontend, sc: *Scope, a: Array, rate: u32) !Array {
        return (try self.resampler(&self.to_mel, rate, mel_rate)).run(sc, a);
    }

    fn resampler(self: *RefFrontend, slot: *?dsp.Resampler, rate: u32, to: u32) !*const dsp.Resampler {
        if (slot.* == null or slot.*.?.orig_hz != rate or slot.*.?.new_hz != to) {
            if (slot.*) |*old| old.deinit();
            slot.* = null;
            slot.* = try dsp.Resampler.init(self.alloc, rate, to);
        }
        return &slot.*.?;
    }
};

const Stats = struct { mean: Array, std: Array };

/// Reads `stats.npz` of `model_dir` on `s`. It returns the file's `mean` and the square root of its `var`, as
/// `w2v_std` in `windextts_mlx/inference.py` does. Each is f32 [1024] and is evaluated on `s`. The handles are
/// the caller's.
fn loadStats(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8, s: S, out: *Stats) !void {
    const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ model_dir, config.frontend_files[2] });
    defer alloc.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(stats_max_bytes)) catch |err|
        return fail("stats.npz unreadable", .{}, err);
    defer alloc.free(bytes);
    const n: usize = @intCast(w2v_mod.hidden);
    const mean = npz.f32Array(alloc, bytes, "mean", n) catch |err| return badStats(err);
    defer alloc.free(mean);
    const variance = npz.f32Array(alloc, bytes, "var", n) catch |err| return badStats(err);
    defer alloc.free(variance);

    var sc = Scope.init(alloc, s);
    defer sc.deinit();
    const mean_a = try sc.fromF32(mean, &.{@intCast(n)});
    var so = mlx.mlx_array_new();
    const std_a = try sc.res(mlx.mlx_sqrt(&so, try sc.fromF32(variance, &.{@intCast(n)}), s), &so);
    try mlx.check(mlx.mlx_array_eval(mean_a));
    try mlx.check(mlx.mlx_array_eval(std_a));
    out.* = .{ .mean = sc.out(mean_a), .std = sc.out(std_a) };
}

fn badStats(err: anyerror) anyerror {
    if (err == error.OutOfMemory) return err;
    log.err("[indextts] stats.npz is not the w2v-bert-2.0 statistics: want mean and var as float32 [1024]\n", .{});
    return error.BadFrontendStats;
}

fn hand(sub: *Scope, kept: *Scope, x: Array) !Array {
    try mlx.check(mlx.mlx_array_eval(x));
    return kept.keep(sub.out(x));
}

fn hostF32(alloc: std.mem.Allocator, s: S, x: Array, want: usize) ![]f32 {
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_contiguous(&dense, x, false, s));
    try mlx.check(mlx.mlx_array_eval(dense));
    if (mlx.mlx_array_size(dense) != want) {
        log.err("[indextts] reference tensor holds {d} samples, the cache wants {d}\n", .{ mlx.mlx_array_size(dense), want });
        return error.UnsupportedIndexttsGeometry;
    }
    const data = mlx.mlx_array_data_float32(dense) orelse return error.MlxFailure;
    return alloc.dupe(f32, data[0..want]);
}

const fail = common.fail;
