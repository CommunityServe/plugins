//! O(1) online verify-width auto-planner for batched DFlash2 decode groups (`W in {1, 2, 3, 4}`).
//!
//! Adapted from the `#1757` group planner discipline (`cost_kernel_compiled` cold-spike guard,
//! `MIN_SAMPLES = 3` trusted-sample gating, conservative upper-bound timing, and O(1) uniform-width
//! search for wide batches).
//!
//! Opt-in control:
//! - Controlled by `MLX_SERVE_QWEN4_GROUP_AUTO_W` (default `false` / OFF).
//! - While disabled, explicit manual pins (`MLX_SERVE_QWEN4_GROUP_W2`..`W64`) and static defaults
//!   take precedence. Only when `MLX_SERVE_QWEN4_GROUP_AUTO_W=1` (or `true`) is set does the
//!   auto-planner override per-bucket group width selection.

const std = @import("std");
pub const splash_budget = @import("splash_budget.zig");

comptime {
    _ = splash_budget;
}

pub const min_width: u8 = 1;
pub const max_width: u8 = 4;
pub const num_widths: usize = 4;
pub const num_buckets: usize = 7;

/// Splash group-planner extensions (`MLX_SERVE_QWEN4_SPLASH_GROUP_PLANNER=1`, default OFF).
pub const splash_max_width: u8 = 6;
pub const splash_num_widths: usize = 6;
pub const splash_max_lane_entries: usize = 64;

/// Wave 29D adaptive `W=4 <-> W=5` group-planner extensions
/// (`MLX_SERVE_QWEN4_GROUP_W45_ADAPT=1`, default OFF).
pub const w45_max_width: u8 = 5;
pub const w45_min_lanes: usize = 32;
pub const w45_default_thresh: f32 = 3.4;
pub const w45_hysteresis_drop: f32 = 0.2;
pub const w45_min_samples: u32 = 3;
pub const w45_ewma_alpha: f32 = 0.25;
pub const w45_max_lane_entries: usize = 64;

/// Minimum trusted (non-compiled) samples required per width before locking out any width
/// or confirming a periodic re-probe regime shift (matches `#1757` `MIN_SAMPLES = 3`).
pub const min_samples: u32 = 3;

/// Rolling ring-buffer length for median and MAD outlier protection.
pub const ring_len: usize = 5;

/// Steady-state EWMA smoothing factor (`alpha`) for round latency and accepted tokens/lane.
pub const ewma_alpha: f32 = 0.25;

/// Required relative throughput gain (`+5%`) before switching away from `current_w`.
pub const hysteresis_margin: f32 = 0.05;

/// Number of steady-state rounds in a bucket between lightweight periodic re-probes.
pub const reprobe_interval: u32 = 64;

/// Single-sample latency cap relative to rolling median when updating steady-state EWMA.
pub const outlier_clamp_ratio: f32 = 2.5;

/// Consistency scale factor converting MAD to Gaussian standard deviation (`1 / Phi^-1(0.75)`).
pub const mad_to_sigma: f32 = 1.4826;

/// Multiplicative low-`n` confidence cushion applied to `upper_ms` while `sample_count < min_samples`.
pub const low_n_cushion: f32 = 0.10;

/// Coarse batch-size buckets matching group decode regimes (`B2` through `B128`).
pub const BatchBucket = enum(usize) {
    b2 = 0, // 2..3 lanes
    b4 = 1, // 4..7 lanes
    b8 = 2, // 8..15 lanes
    b16 = 3, // 16..24 lanes
    b32 = 4, // 25..48 lanes
    b64 = 5, // 49..96 lanes
    b128 = 6, // 97..256 lanes
};

/// Maps an active group lane count to its `BatchBucket`, or `null` for solo (`< 2`) or `> 256`.
pub fn bucketForLanes(n_lanes: usize) ?BatchBucket {
    if (n_lanes < 2 or n_lanes > 256) return null;
    if (n_lanes <= 3) return .b2;
    if (n_lanes <= 7) return .b4;
    if (n_lanes <= 15) return .b8;
    if (n_lanes <= 24) return .b16;
    if (n_lanes <= 48) return .b32;
    if (n_lanes <= 96) return .b64;
    return .b128;
}

/// Sensible warmup starting verify width for each batch bucket, clamped to `[1, max_allowed_w]`.
/// (`W=4` for `B<=16`, `W=2` for `B=32/64`, `W=2` for `B=128`.)
pub fn priorWidth(bucket: BatchBucket, max_allowed_w: u8) u8 {
    const capped = clampAllowedWidth(max_allowed_w);
    const raw_prior: u8 = switch (bucket) {
        .b2, .b4, .b8, .b16 => 4,
        .b32, .b64, .b128 => 2,
    };
    return @min(raw_prior, capped);
}

fn clampAllowedWidth(max_allowed_w: u8) u8 {
    return std.math.clamp(max_allowed_w, min_width, max_width);
}

fn clampWidthRange(min_allowed_w: u8, max_allowed_w: u8) struct { min_w: u8, max_w: u8 } {
    const hi = clampAllowedWidth(max_allowed_w);
    const lo = @min(std.math.clamp(min_allowed_w, min_width, max_width), hi);
    return .{ .min_w = lo, .max_w = hi };
}

fn widthToIdx(w: u8) ?usize {
    if (w < min_width or w > max_width) return null;
    return @as(usize, w - min_width);
}

// -1 = unset, 0 = disabled, 1 = enabled.
var g_auto_enabled_cache: std.atomic.Value(i8) = .init(-1);
var g_splash_group_planner_cache: std.atomic.Value(i8) = .init(-1);
var g_splash_group_logged: std.atomic.Value(bool) = .init(false);
var g_splash_shadow_cache: std.atomic.Value(i8) = .init(-1);
var g_w45_adapt_cache: std.atomic.Value(i8) = .init(-1);
var g_w45_adapt_logged: std.atomic.Value(bool) = .init(false);
// 0 = unset, otherwise `@bitCast(f32)` of a strictly positive finite acceptance threshold.
var g_w45_thresh_cache: std.atomic.Value(u32) = .init(0);

/// Parses `MLX_SERVE_QWEN4_GROUP_AUTO_W` (`"1"` or case-insensitive `"true"` -> `true`, else `false`).
pub fn parseAutoPlannerFlag(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    return std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
}

/// Returns whether the O(1) group-width auto-planner is enabled (`MLX_SERVE_QWEN4_GROUP_AUTO_W`).
/// Default is `false` (OFF), so explicit `GROUP_W16`/`GROUP_W32`/`GROUP_W64` pins take precedence
/// unless `MLX_SERVE_QWEN4_GROUP_AUTO_W=1` is explicitly set.
pub fn isAutoPlannerEnabled() bool {
    const cached = g_auto_enabled_cache.load(.monotonic);
    if (cached >= 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_AUTO_W")) |raw|
        parseAutoPlannerFlag(std.mem.span(raw))
    else
        false;
    g_auto_enabled_cache.store(if (enabled) 1 else 0, .monotonic);
    return enabled;
}

/// Test-only override for `isAutoPlannerEnabled()` (`null` = unset cache, `false` = off, `true` = on).
/// Returns the previous override state so callers can restore it via `defer`.
pub fn setAutoPlannerEnabledForTest(val_opt: ?bool) ?bool {
    const next: i8 = if (val_opt) |v| (if (v) 1 else 0) else -1;
    const prev = g_auto_enabled_cache.swap(next, .monotonic);
    return switch (prev) {
        0 => false,
        1 => true,
        else => null,
    };
}

/// Opt-in Splash exact-`(active_lanes, realized_w)` conservative group planner
/// (`MLX_SERVE_QWEN4_SPLASH_GROUP_PLANNER=1`, default OFF — zero change to `GROUP_AUTO_W` when OFF).
pub fn splashGroupPlannerEnabled() bool {
    const cached = g_splash_group_planner_cache.load(.monotonic);
    const enabled = if (cached >= 0)
        cached == 1
    else blk: {
        const parsed = if (std.c.getenv("MLX_SERVE_QWEN4_SPLASH_GROUP_PLANNER")) |raw|
            parseAutoPlannerFlag(std.mem.span(raw))
        else
            false;
        g_splash_group_planner_cache.store(if (parsed) 1 else 0, .monotonic);
        break :blk parsed;
    };
    if (enabled and !g_splash_group_logged.swap(true, .monotonic)) {
        if (!@import("builtin").is_test) {
            std.log.info(
                "[qwen4_hint8] engaged Splash exact-shape conservative group planner (MLX_SERVE_QWEN4_SPLASH_GROUP_PLANNER=1, max_w={d})",
                .{splash_max_width},
            );
        }
    }
    return enabled;
}

/// Test-only override for `splashGroupPlannerEnabled()`.
pub fn setSplashGroupPlannerEnabledForTest(val_opt: ?bool) ?bool {
    const next: i8 = if (val_opt) |v| (if (v) 1 else 0) else -1;
    const prev = g_splash_group_planner_cache.swap(next, .monotonic);
    return switch (prev) {
        0 => false,
        1 => true,
        else => null,
    };
}

/// Opt-in Splash shadow planner (`MLX_SERVE_QWEN4_SPLASH_SHADOW=1`, default OFF).
/// Evaluates the Splash exact-shape planner alongside the incumbent without altering execution.
pub fn splashShadowEnabled() bool {
    const cached = g_splash_shadow_cache.load(.monotonic);
    if (cached >= 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_SPLASH_SHADOW")) |raw|
        parseAutoPlannerFlag(std.mem.span(raw))
    else
        false;
    g_splash_shadow_cache.store(if (enabled) 1 else 0, .monotonic);
    return enabled;
}

/// Test-only override for `splashShadowEnabled()`.
pub fn setSplashShadowEnabledForTest(val_opt: ?bool) ?bool {
    const next: i8 = if (val_opt) |v| (if (v) 1 else 0) else -1;
    const prev = g_splash_shadow_cache.swap(next, .monotonic);
    return switch (prev) {
        0 => false,
        1 => true,
        else => null,
    };
}

/// Parses `MLX_SERVE_QWEN4_GROUP_W45_THRESH` (strictly positive finite float, else `w45_default_thresh`).
pub fn parseW45Thresh(raw_opt: ?[]const u8) f32 {
    const raw = raw_opt orelse return w45_default_thresh;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return w45_default_thresh;
    const parsed = std.fmt.parseFloat(f32, trimmed) catch return w45_default_thresh;
    if (!std.math.isFinite(parsed) or parsed <= 0.0) return w45_default_thresh;
    return parsed;
}

/// Opt-in Wave 29D adaptive `W=4 <-> W=5` group planner
/// (`MLX_SERVE_QWEN4_GROUP_W45_ADAPT=1`, default OFF).
pub fn w45AdaptEnabled() bool {
    const cached = g_w45_adapt_cache.load(.monotonic);
    const enabled = if (cached >= 0)
        cached == 1
    else blk: {
        const parsed = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_W45_ADAPT")) |raw|
            parseAutoPlannerFlag(std.mem.span(raw))
        else
            false;
        g_w45_adapt_cache.store(if (parsed) 1 else 0, .monotonic);
        break :blk parsed;
    };
    if (enabled and !g_w45_adapt_logged.swap(true, .monotonic)) {
        if (!@import("builtin").is_test) {
            std.log.info(
                "[qwen4_hint8] engaged Wave 29D adaptive W=4<->W=5 group planner (MLX_SERVE_QWEN4_GROUP_W45_ADAPT=1, thresh={d:.2})",
                .{w45AdaptThresh()},
            );
        }
    }
    return enabled;
}

/// Test-only override for `w45AdaptEnabled()` (`null` = unset cache, `false` = off, `true` = on).
/// Returns the previous override state so callers can restore it via `defer`.
pub fn setW45AdaptOverrideForTest(val_opt: ?bool) ?bool {
    const next: i8 = if (val_opt) |v| (if (v) 1 else 0) else -1;
    const prev = g_w45_adapt_cache.swap(next, .monotonic);
    return switch (prev) {
        0 => false,
        1 => true,
        else => null,
    };
}

/// Promotion acceptance threshold for Wave 29D adaptive `W=4 <-> W=5` group planner
/// (`MLX_SERVE_QWEN4_GROUP_W45_THRESH`, default `3.4`; demotion hysteresis drop is `thresh - 0.2`).
pub fn w45AdaptThresh() f32 {
    const cached = g_w45_thresh_cache.load(.monotonic);
    if (cached != 0) return @bitCast(cached);
    const parsed = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_W45_THRESH")) |raw|
        parseW45Thresh(std.mem.span(raw))
    else
        w45_default_thresh;
    g_w45_thresh_cache.store(@bitCast(parsed), .monotonic);
    return parsed;
}

/// Test-only override for `w45AdaptThresh()` (`null` = unset cache).
/// Returns the previous override state so callers can restore it via `defer`.
pub fn setW45ThreshOverrideForTest(val_opt: ?f32) ?f32 {
    const next: u32 = if (val_opt) |v|
        (if (std.math.isFinite(v) and v > 0.0) @bitCast(v) else @bitCast(w45_default_thresh))
    else
        0;
    const prev = g_w45_thresh_cache.swap(next, .monotonic);
    return if (prev == 0) null else @as(f32, @bitCast(prev));
}

/// Effective maximum width supported by the currently active group planner
/// (`6` when Splash is ON, else `5` when Wave 29D W45 adapt is ON, else `4`).
pub fn effectiveMaxWidth() u8 {
    if (splashGroupPlannerEnabled()) return splash_max_width;
    if (w45AdaptEnabled()) return w45_max_width;
    return max_width;
}

/// Returns true if an adaptive group-width planner should govern `n_lanes`:
/// either `MLX_SERVE_QWEN4_GROUP_W_AUTO=1` (all group sizes) or standalone
/// `MLX_SERVE_QWEN4_GROUP_W45_ADAPT=1` (for `n_lanes in 32..256`).
pub fn isPlannerActiveForLanes(n_lanes: usize) bool {
    if (isAutoPlannerEnabled()) return true;
    return w45AdaptEnabled() and !splashGroupPlannerEnabled() and n_lanes >= 32 and n_lanes <= 256;
}

fn insertionSortAsc(buf: []f32) void {
    var i: usize = 1;
    while (i < buf.len) : (i += 1) {
        const key = buf[i];
        var j: usize = i;
        while (j > 0 and buf[j - 1] > key) : (j -= 1) {
            buf[j] = buf[j - 1];
        }
        buf[j] = key;
    }
}

fn medianOfSorted(sorted: []const f32) f32 {
    if (sorted.len == 0) return 0.0;
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/// Per-`(BatchBucket, W)` latency and acceptance statistics.
pub const WidthStats = struct {
    sample_count: u32 = 0,
    last_sampled_round: u64 = 0,

    recent_ms: [ring_len]f32 = @splat(0.0),
    recent_len: u8 = 0,
    recent_head: u8 = 0,

    median_ms: f32 = 0.0,
    ewma_ms: f32 = 0.0,
    upper_ms: f32 = 0.0,
    ewma_accepted: f32 = 0.0,

    pub fn isTrusted(self: *const WidthStats) bool {
        return self.sample_count >= min_samples;
    }

    /// Expected throughput per lane in tokens/ms (`E[tok/rd | W] / ewma_ms`).
    pub fn expectedRate(self: *const WidthStats) f32 {
        if (self.sample_count == 0 or self.ewma_ms <= 0.0) return 0.0;
        return self.ewma_accepted / self.ewma_ms;
    }

    /// Conservative throughput per lane in tokens/ms (`E[tok/rd | W] / upper_ms`).
    pub fn conservativeRate(self: *const WidthStats) f32 {
        if (self.sample_count == 0 or self.upper_ms <= 0.0) return 0.0;
        return self.ewma_accepted / self.upper_ms;
    }

    fn recomputeWindowMetrics(self: *WidthStats) f32 {
        const len: usize = @intCast(self.recent_len);
        var sorted: [ring_len]f32 = undefined;
        @memcpy(sorted[0..len], self.recent_ms[0..len]);
        insertionSortAsc(sorted[0..len]);
        const med = medianOfSorted(sorted[0..len]);
        self.median_ms = med;

        var devs: [ring_len]f32 = undefined;
        for (0..len) |k| {
            devs[k] = @abs(sorted[k] - med);
        }
        insertionSortAsc(devs[0..len]);
        const mad = medianOfSorted(devs[0..len]);
        return mad_to_sigma * mad;
    }

    fn updateUpperBound(self: *WidthStats, sigma_ms: f32) void {
        const n_f: f32 = @floatFromInt(@max(self.sample_count, 1));
        const se_ms: f32 = sigma_ms / @sqrt(n_f);
        const base_ms: f32 = @max(self.ewma_ms, self.median_ms);
        if (self.sample_count < min_samples) {
            self.upper_ms = base_ms * (1.0 + low_n_cushion / @sqrt(n_f)) + 2.0 * se_ms;
        } else {
            self.upper_ms = base_ms + 2.0 * se_ms;
        }
    }

    pub fn observe(self: *WidthStats, round_ms: f32, accepted_per_lane: f32, round_idx: u64) void {
        self.recent_ms[self.recent_head] = round_ms;
        self.recent_head = @intCast((@as(usize, self.recent_head) + 1) % ring_len);
        if (self.recent_len < ring_len) self.recent_len += 1;

        self.sample_count +|= 1;
        self.last_sampled_round = round_idx;

        const sigma_ms = self.recomputeWindowMetrics();

        if (self.sample_count == 1) {
            self.ewma_ms = round_ms;
            self.ewma_accepted = accepted_per_lane;
        } else if (self.sample_count <= min_samples) {
            // During initial warmup (`n <= MIN_SAMPLES`), anchor `ewma_ms` to the rolling median
            // so a single transient outlier among the first 3 samples never poisons the estimate.
            self.ewma_ms = self.median_ms;
            const n_f: f32 = @floatFromInt(self.sample_count);
            self.ewma_accepted += (accepted_per_lane - self.ewma_accepted) / n_f;
        } else {
            const clamped_ms = if (self.median_ms > 0.0)
                @min(round_ms, outlier_clamp_ratio * self.median_ms)
            else
                round_ms;
            self.ewma_ms = (1.0 - ewma_alpha) * self.ewma_ms + ewma_alpha * clamped_ms;
            self.ewma_accepted = (1.0 - ewma_alpha) * self.ewma_accepted + ewma_alpha * accepted_per_lane;
        }

        self.updateUpperBound(sigma_ms);
    }

    fn applyConfirmedReprobe(
        self: *WidthStats,
        samples_ms: [min_samples]f32,
        samples_acc: [min_samples]f32,
        round_idx: u64,
    ) void {
        self.recent_ms = @splat(0.0);
        for (0..min_samples) |k| {
            self.recent_ms[k] = samples_ms[k];
        }
        self.recent_len = @intCast(min_samples);
        self.recent_head = @intCast(min_samples % ring_len);
        self.sample_count +|= min_samples;
        self.last_sampled_round = round_idx;

        var sorted_acc: [min_samples]f32 = samples_acc;
        insertionSortAsc(&sorted_acc);
        const med_acc = medianOfSorted(&sorted_acc);

        const sigma_ms = self.recomputeWindowMetrics();
        self.ewma_ms = self.median_ms;
        self.ewma_accepted = med_acc;
        self.updateUpperBound(sigma_ms);
    }
};

pub const ReprobeState = struct {
    active: bool = false,
    target_w: u8 = 0,
    samples: u8 = 0,
    incumbent_rate: f32 = 0.0,
    last_rejected_w: u8 = 0,
    ms_buf: [min_samples]f32 = @splat(0.0),
    acc_buf: [min_samples]f32 = @splat(0.0),
};

pub const BucketState = struct {
    widths: [num_widths]WidthStats = @splat(.{}),
    total_rounds: u64 = 0,
    rounds_since_reprobe: u32 = 0,
    last_chosen_w: u8 = 0,
    reprobe: ReprobeState = .{},
};

/// O(1) uniform-width auto-planner across all 7 batch buckets and 4 candidate widths (`W in 1..4`).
pub const GroupPlanner = struct {
    buckets: [num_buckets]BucketState = @splat(.{}),

    pub fn init() GroupPlanner {
        return .{};
    }

    pub fn reset(self: *GroupPlanner) void {
        self.* = .{};
    }

    pub fn widthStats(self: *const GroupPlanner, bucket: BatchBucket, w: u8) ?*const WidthStats {
        const idx = widthToIdx(w) orelse return null;
        return &self.buckets[@intFromEnum(bucket)].widths[idx];
    }

    /// Records a completed group decode/verify round for `(bucket, w)`.
    ///
    /// - `accepted_toks_sum`: total tokens emitted/committed across all `n_lanes` in this round
    ///   (i.e. `sum(lane_path_lens) = n_lanes + sum(accepted_drafts)`, so plain decode `W=1`
    ///   passes `n_lanes`, yielding `1.0 tok/lane/rd`).
    /// - `compiled_or_repacked`: when `true`, skips recording completely so cold Metal PSO
    ///   compilation or weight-repack spikes never poison timing statistics (`#1757` guard).
    pub fn recordRound(
        self: *GroupPlanner,
        bucket: BatchBucket,
        w: u8,
        round_ms: f32,
        accepted_toks_sum: u32,
        n_lanes: u32,
        compiled_or_repacked: bool,
    ) void {
        if (compiled_or_repacked) return;
        const idx = widthToIdx(w) orelse return;
        if (n_lanes == 0 or !std.math.isFinite(round_ms) or round_ms <= 0.0) return;

        const raw_acc: f32 = @as(f32, @floatFromInt(accepted_toks_sum)) / @as(f32, @floatFromInt(n_lanes));
        if (!std.math.isFinite(raw_acc) or raw_acc < 0.0) return;
        const acc_per_lane = @min(raw_acc, @as(f32, @floatFromInt(w)));

        const bs = &self.buckets[@intFromEnum(bucket)];
        bs.total_rounds +|= 1;

        if (bs.reprobe.active and bs.reprobe.target_w == w) {
            const rp = &bs.reprobe;
            if (rp.samples == 0) {
                const instant_rate = acc_per_lane / round_ms;
                const threshold = rp.incumbent_rate * (1.0 + hysteresis_margin);
                if (instant_rate <= threshold) {
                    // No regime improvement: refresh this width with 1 sample and return to incumbent.
                    bs.widths[idx].observe(round_ms, acc_per_lane, bs.total_rounds);
                    rp.active = false;
                    rp.target_w = 0;
                    rp.samples = 0;
                    rp.last_rejected_w = w;
                    bs.rounds_since_reprobe = 0;
                    return;
                }
            }

            const slot: usize = @intCast(rp.samples);
            rp.ms_buf[slot] = round_ms;
            rp.acc_buf[slot] = acc_per_lane;
            rp.samples += 1;

            if (rp.samples >= min_samples) {
                bs.widths[idx].applyConfirmedReprobe(rp.ms_buf, rp.acc_buf, bs.total_rounds);
                const confirmed_rate = bs.widths[idx].expectedRate();
                if (confirmed_rate <= rp.incumbent_rate * (1.0 + hysteresis_margin)) {
                    rp.last_rejected_w = w;
                } else {
                    rp.last_rejected_w = 0;
                }
                rp.active = false;
                rp.target_w = 0;
                rp.samples = 0;
                bs.rounds_since_reprobe = 0;
            }
            return;
        }

        bs.widths[idx].observe(round_ms, acc_per_lane, bs.total_rounds);
        if (bs.last_chosen_w != 0 and !bs.reprobe.active) {
            bs.rounds_since_reprobe +|= 1;
        }
    }

    /// Selects the verify width `W in [1, clamp(max_allowed_w, 1, 4)]` in O(1) time.
    pub fn chooseWidth(
        self: *GroupPlanner,
        bucket: BatchBucket,
        current_w: u8,
        max_allowed_w: u8,
    ) u8 {
        return self.chooseWidthInRange(bucket, current_w, min_width, max_allowed_w);
    }

    /// Selects the verify width `W in [lo, hi]` (clamped to `[min_width, max_width]`) in O(1) time.
    ///
    /// 1. Warmup: probes unmeasured eligible widths (`sample_count < MIN_SAMPLES`), starting from
    ///    `max(lo, priorWidth(bucket, hi))`.
    /// 2. Re-probe continuation: if a multi-sample confirmation re-probe is active, keeps probing
    ///    that width until `MIN_SAMPLES` fresh samples complete.
    /// 3. Periodic re-probe: every `reprobe_interval` (64) steady-state rounds, probes the stalest
    ///    eligible width `!= incumbent` for 1 round (expanding to `MIN_SAMPLES` only if it beats
    ///    `incumbent * 1.05`).
    /// 4. Steady-state exploitation: picks `argmax_W (E[tok/rd | W] / ewma_ms(bucket, W))` with a
    ///    5% hysteresis margin before switching away from `current_w`.
    pub fn chooseWidthInRange(
        self: *GroupPlanner,
        bucket: BatchBucket,
        current_w: u8,
        min_allowed_w: u8,
        max_allowed_w: u8,
    ) u8 {
        const rng = clampWidthRange(min_allowed_w, max_allowed_w);
        const lo = rng.min_w;
        const capped = rng.max_w;
        const bs = &self.buckets[@intFromEnum(bucket)];

        // 1. Warmup: start with the bucket's sensible prior, then cover all eligible widths.
        const prior = @max(lo, priorWidth(bucket, capped));
        if (!bs.widths[@as(usize, prior - min_width)].isTrusted()) {
            return prior;
        }
        var cand_w: u8 = lo;
        while (cand_w <= capped) : (cand_w += 1) {
            if (!bs.widths[@as(usize, cand_w - min_width)].isTrusted()) {
                return cand_w;
            }
        }

        // 2. Continue an in-progress confirmation re-probe if still eligible.
        if (bs.reprobe.active) {
            if (bs.reprobe.target_w >= lo and bs.reprobe.target_w <= capped) {
                return bs.reprobe.target_w;
            }
            bs.reprobe.active = false;
            bs.reprobe.target_w = 0;
            bs.reprobe.samples = 0;
        }

        // Determine incumbent width (ignoring a just-rejected re-probe width passed back as current_w).
        var incumbent_w: u8 = 0;
        if (current_w >= lo and current_w <= capped) {
            if (current_w == bs.reprobe.last_rejected_w and
                bs.last_chosen_w >= lo and bs.last_chosen_w <= capped)
            {
                incumbent_w = bs.last_chosen_w;
            } else {
                incumbent_w = current_w;
            }
        } else if (bs.last_chosen_w >= lo and bs.last_chosen_w <= capped) {
            incumbent_w = bs.last_chosen_w;
        }
        bs.reprobe.last_rejected_w = 0;

        // 3. Steady-state argmax with 5% hysteresis around incumbent.
        var best_w: u8 = lo;
        var best_rate: f32 = -1.0;
        cand_w = lo;
        while (cand_w <= capped) : (cand_w += 1) {
            const rate = bs.widths[@as(usize, cand_w - min_width)].expectedRate();
            if (rate > best_rate) {
                best_rate = rate;
                best_w = cand_w;
            }
        }

        var chosen_w: u8 = best_w;
        if (incumbent_w != 0 and incumbent_w != best_w) {
            const inc_rate = bs.widths[@as(usize, incumbent_w - min_width)].expectedRate();
            if (best_rate <= inc_rate * (1.0 + hysteresis_margin)) {
                chosen_w = incumbent_w;
            }
        }
        bs.last_chosen_w = chosen_w;

        // 4. Lightweight periodic re-probe every `reprobe_interval` (64) steady-state rounds.
        if (capped > lo and bs.rounds_since_reprobe >= reprobe_interval) {
            var stale_w: u8 = 0;
            var oldest_round: u64 = std.math.maxInt(u64);
            cand_w = lo;
            while (cand_w <= capped) : (cand_w += 1) {
                if (cand_w == chosen_w) continue;
                const lr = bs.widths[@as(usize, cand_w - min_width)].last_sampled_round;
                if (stale_w == 0 or lr < oldest_round or (lr == oldest_round and cand_w == prior)) {
                    oldest_round = lr;
                    stale_w = cand_w;
                }
            }
            if (stale_w != 0) {
                bs.reprobe = .{
                    .active = true,
                    .target_w = stale_w,
                    .samples = 0,
                    .incumbent_rate = bs.widths[@as(usize, chosen_w - min_width)].expectedRate(),
                    .last_rejected_w = 0,
                    .ms_buf = @splat(0.0),
                    .acc_buf = @splat(0.0),
                };
                return stale_w;
            }
        }

        return chosen_w;
    }
};

fn splashClampWidthRange(min_allowed_w: u8, max_allowed_w: u8) struct { min_w: u8, max_w: u8 } {
    const hi = std.math.clamp(max_allowed_w, min_width, splash_max_width);
    const lo = @min(std.math.clamp(min_allowed_w, min_width, splash_max_width), hi);
    return .{ .min_w = lo, .max_w = hi };
}

fn splashWidthToIdx(w: u8) ?usize {
    if (w < min_width or w > splash_max_width) return null;
    return @as(usize, w - min_width);
}

fn splashPriorWidth(active_lanes: u16, max_allowed_w: u8) u8 {
    const capped = std.math.clamp(max_allowed_w, min_width, splash_max_width);
    const raw_prior: u8 = if (active_lanes <= 24) 4 else 2;
    return @min(raw_prior, capped);
}

pub const SplashLaneState = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    last_seen_seq: u64 = 0,
    seen_w_mask: u8 = 0,
    widths: [splash_num_widths]WidthStats = @splat(.{}),
    total_rounds: u64 = 0,
    rounds_since_reprobe: u32 = 0,
    last_chosen_w: u8 = 0,
    reprobe: ReprobeState = .{},
};

/// Shadow-mode comparison counters (zero per-token logging in timed intervals).
pub const SplashShadowStats = struct {
    rounds: u64 = 0,
    disagreements: u64 = 0,
    incumbent_w_sum: u64 = 0,
    shadow_w_sum: u64 = 0,
    last_incumbent_w: u8 = 0,
    last_shadow_w: u8 = 0,
};

/// Exact-`(active_lanes, realized_w)` conservative group planner backed by `splash_budget.StepCosts`.
/// Fixes Audit `D3`'s coarse `B=16..24` bucketing, selects via `conservativeRate` lower confidence
/// bound instead of optimistic `expectedRate`, supports widths up to `W=6` (clamped by caller
/// `max_allowed_w`), and rejects warm-up/compile spikes plus `>2.5x` post-trust latency spikes.
pub const SplashGroupPlanner = struct {
    lanes: [splash_max_lane_entries]SplashLaneState = @splat(.{}),
    step_costs: splash_budget.StepCosts = splash_budget.StepCosts.init(),
    seq: u64 = 0,

    pub fn init() SplashGroupPlanner {
        return .{};
    }

    pub fn reset(self: *SplashGroupPlanner) void {
        self.* = .{};
    }

    pub fn laneStateConst(self: *const SplashGroupPlanner, active_lanes: u16) ?*const SplashLaneState {
        for (&self.lanes) |*ls| {
            if (ls.occupied and ls.active_lanes == active_lanes) return ls;
        }
        return null;
    }

    fn getOrCreateLaneState(self: *SplashGroupPlanner, active_lanes: u16) *SplashLaneState {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.lanes, 0..) |*ls, idx| {
            if (ls.occupied) {
                if (ls.active_lanes == active_lanes) {
                    self.seq +|= 1;
                    ls.last_seen_seq = self.seq;
                    return ls;
                }
                if (ls.last_seen_seq < oldest_seq) {
                    oldest_seq = ls.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.seq +|= 1;
        self.lanes[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .last_seen_seq = self.seq,
        };
        return &self.lanes[dst_idx];
    }

    pub fn widthStats(self: *const SplashGroupPlanner, active_lanes: u16, w: u8) ?*const WidthStats {
        const idx = splashWidthToIdx(w) orelse return null;
        const ls = self.laneStateConst(active_lanes) orelse return null;
        return &ls.widths[idx];
    }

    /// Marks exact `(active_lanes, w)` as seen and returns `true` iff this is its first round.
    /// Unlike the legacy bucket mask, `(16, 4)` never masks first use of `(24, 4)`.
    pub fn markShapeSeen(self: *SplashGroupPlanner, active_lanes: u16, w: u8) bool {
        if (active_lanes < 2 or active_lanes > 256) return false;
        const w_idx = splashWidthToIdx(w) orelse return false;
        const ls = self.getOrCreateLaneState(active_lanes);
        const mask: u8 = @as(u8, 1) << @intCast(w_idx);
        const first = (ls.seen_w_mask & mask) == 0;
        ls.seen_w_mask |= mask;
        return first;
    }

    fn isWidthTrusted(self: *const SplashGroupPlanner, ls: *const SplashLaneState, w: u8) bool {
        const idx = splashWidthToIdx(w) orelse return false;
        return ls.widths[idx].isTrusted() and self.step_costs.hasTrusted(ls.active_lanes, w);
    }

    /// Lower-confidence throughput bound (`ewma_accepted / max(upper_ms, step_cost_ewma_ms)`).
    pub fn conservativeRateFor(self: *const SplashGroupPlanner, active_lanes: u16, w: u8) f32 {
        const ls = self.laneStateConst(active_lanes) orelse return 0.0;
        const idx = splashWidthToIdx(w) orelse return 0.0;
        return self.conservativeRateFromState(ls, idx, w);
    }

    fn conservativeRateFromState(
        self: *const SplashGroupPlanner,
        ls: *const SplashLaneState,
        idx: usize,
        w: u8,
    ) f32 {
        const st = &ls.widths[idx];
        if (st.sample_count == 0 or st.upper_ms <= 0.0) return 0.0;
        var denom = st.upper_ms;
        if (self.step_costs.entryFor(ls.active_lanes, w)) |sc_ent| {
            if (sc_ent.isTrusted() and sc_ent.ewma_ms > denom) {
                denom = sc_ent.ewma_ms;
            }
        }
        return st.ewma_accepted / denom;
    }

    pub fn recordRound(
        self: *SplashGroupPlanner,
        active_lanes: u16,
        realized_w: u8,
        round_ms: f32,
        accepted_toks_sum: u32,
        compiled_or_repacked: bool,
    ) void {
        if (active_lanes < 2 or active_lanes > 256) return;
        const idx = splashWidthToIdx(realized_w) orelse return;
        if (!std.math.isFinite(round_ms) or round_ms <= 0.0) return;

        const ls = self.getOrCreateLaneState(active_lanes);
        const was_sc_trusted = self.step_costs.hasTrusted(active_lanes, realized_w);
        const accepted_sample = self.step_costs.observe(active_lanes, realized_w, round_ms, compiled_or_repacked);
        if (!accepted_sample) {
            // If a post-trust spike (>2.5x EWMA) hit during an active reprobe, abort reprobe cleanly.
            if (!compiled_or_repacked and was_sc_trusted and ls.reprobe.active and ls.reprobe.target_w == realized_w) {
                ls.reprobe.active = false;
                ls.reprobe.target_w = 0;
                ls.reprobe.samples = 0;
                ls.reprobe.last_rejected_w = realized_w;
                ls.rounds_since_reprobe = 0;
            }
            return;
        }

        const raw_acc: f32 = @as(f32, @floatFromInt(accepted_toks_sum)) / @as(f32, @floatFromInt(active_lanes));
        if (!std.math.isFinite(raw_acc) or raw_acc < 0.0) return;
        const acc_per_lane = @min(raw_acc, @as(f32, @floatFromInt(realized_w)));

        ls.total_rounds +|= 1;

        if (ls.reprobe.active and ls.reprobe.target_w == realized_w) {
            const rp = &ls.reprobe;
            if (rp.samples == 0) {
                const instant_rate = acc_per_lane / round_ms;
                const threshold = rp.incumbent_rate * (1.0 + hysteresis_margin);
                if (instant_rate <= threshold) {
                    ls.widths[idx].observe(round_ms, acc_per_lane, ls.total_rounds);
                    rp.active = false;
                    rp.target_w = 0;
                    rp.samples = 0;
                    rp.last_rejected_w = realized_w;
                    ls.rounds_since_reprobe = 0;
                    return;
                }
            }

            const slot: usize = @intCast(rp.samples);
            rp.ms_buf[slot] = round_ms;
            rp.acc_buf[slot] = acc_per_lane;
            rp.samples += 1;

            if (rp.samples >= min_samples) {
                ls.widths[idx].applyConfirmedReprobe(rp.ms_buf, rp.acc_buf, ls.total_rounds);
                const confirmed_rate = self.conservativeRateFromState(ls, idx, realized_w);
                if (confirmed_rate <= rp.incumbent_rate * (1.0 + hysteresis_margin)) {
                    rp.last_rejected_w = realized_w;
                } else {
                    rp.last_rejected_w = 0;
                }
                rp.active = false;
                rp.target_w = 0;
                rp.samples = 0;
                ls.rounds_since_reprobe = 0;
            }
            return;
        }

        ls.widths[idx].observe(round_ms, acc_per_lane, ls.total_rounds);
        if (ls.last_chosen_w != 0 and !ls.reprobe.active) {
            ls.rounds_since_reprobe +|= 1;
        }
    }

    pub fn chooseWidthInRange(
        self: *SplashGroupPlanner,
        active_lanes: u16,
        current_w: u8,
        min_allowed_w: u8,
        max_allowed_w: u8,
    ) u8 {
        const rng = splashClampWidthRange(min_allowed_w, max_allowed_w);
        const lo = rng.min_w;
        const capped = rng.max_w;
        if (active_lanes < 2 or active_lanes > 256) return capped;

        const ls = self.getOrCreateLaneState(active_lanes);

        // 1. Warmup: probe sensible prior, then all eligible widths up to `capped` (<= 6).
        const prior = @max(lo, splashPriorWidth(active_lanes, capped));
        if (!self.isWidthTrusted(ls, prior)) {
            return prior;
        }
        var cand_w: u8 = lo;
        while (cand_w <= capped) : (cand_w += 1) {
            if (!self.isWidthTrusted(ls, cand_w)) {
                return cand_w;
            }
        }

        // 2. Continue an in-progress confirmation re-probe if still eligible.
        if (ls.reprobe.active) {
            if (ls.reprobe.target_w >= lo and ls.reprobe.target_w <= capped) {
                return ls.reprobe.target_w;
            }
            ls.reprobe.active = false;
            ls.reprobe.target_w = 0;
            ls.reprobe.samples = 0;
        }

        // Determine incumbent width.
        var incumbent_w: u8 = 0;
        if (current_w >= lo and current_w <= capped) {
            if (current_w == ls.reprobe.last_rejected_w and
                ls.last_chosen_w >= lo and ls.last_chosen_w <= capped)
            {
                incumbent_w = ls.last_chosen_w;
            } else {
                incumbent_w = current_w;
            }
        } else if (ls.last_chosen_w >= lo and ls.last_chosen_w <= capped) {
            incumbent_w = ls.last_chosen_w;
        }
        ls.reprobe.last_rejected_w = 0;

        // 3. Steady-state argmax on `conservativeRate` lower confidence bound + 5% hysteresis.
        var best_w: u8 = lo;
        var best_rate: f32 = -1.0;
        cand_w = lo;
        while (cand_w <= capped) : (cand_w += 1) {
            const idx = @as(usize, cand_w - min_width);
            const rate = self.conservativeRateFromState(ls, idx, cand_w);
            if (rate > best_rate) {
                best_rate = rate;
                best_w = cand_w;
            }
        }

        var chosen_w: u8 = best_w;
        if (incumbent_w != 0 and incumbent_w != best_w) {
            const inc_idx = @as(usize, incumbent_w - min_width);
            const inc_rate = self.conservativeRateFromState(ls, inc_idx, incumbent_w);
            if (best_rate <= inc_rate * (1.0 + hysteresis_margin)) {
                chosen_w = incumbent_w;
            }
        }
        ls.last_chosen_w = chosen_w;

        // 4. Lightweight periodic re-probe every `reprobe_interval` (64) steady-state rounds.
        if (capped > lo and ls.rounds_since_reprobe >= reprobe_interval) {
            var stale_w: u8 = 0;
            var oldest_round: u64 = std.math.maxInt(u64);
            cand_w = lo;
            while (cand_w <= capped) : (cand_w += 1) {
                if (cand_w == chosen_w) continue;
                const lr = ls.widths[@as(usize, cand_w - min_width)].last_sampled_round;
                if (stale_w == 0 or lr < oldest_round or (lr == oldest_round and cand_w == prior)) {
                    oldest_round = lr;
                    stale_w = cand_w;
                }
            }
            if (stale_w != 0) {
                const chosen_idx = @as(usize, chosen_w - min_width);
                ls.reprobe = .{
                    .active = true,
                    .target_w = stale_w,
                    .samples = 0,
                    .incumbent_rate = self.conservativeRateFromState(ls, chosen_idx, chosen_w),
                    .last_rejected_w = 0,
                    .ms_buf = @splat(0.0),
                    .acc_buf = @splat(0.0),
                };
                return stale_w;
            }
        }

        return chosen_w;
    }
};

pub const W45LaneState = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    last_seen_seq: u64 = 0,
    seen_w_mask: u8 = 0,
    cur_w: u8 = max_width,
    ewma_acc: f32 = 0.0,
    samples: u32 = 0,
    post_switch_samples: u32 = 0,
};

/// Wave 29D adaptive `W=4 <-> W=5` per-`n_lanes` planner (`MLX_SERVE_QWEN4_GROUP_W45_ADAPT=1`).
/// Starts cleanly at `W=4` with zero warmup probing of `W in {1, 2, 3, 6}`, ignores cold PSO /
/// graph-compile / repack rounds (`compiled_or_repacked == true`), promotes `4 -> 5` once
/// acceptance EWMA reaches `thresh` (`3.4`), and demotes `5 -> 4` with hysteresis (`thresh - 0.2`)
/// after at least `w45_min_samples` (`3`) trusted post-switch rounds.
pub const W45AdaptPlanner = struct {
    lanes: [w45_max_lane_entries]W45LaneState = @splat(.{}),
    seq: u64 = 0,

    pub fn init() W45AdaptPlanner {
        return .{};
    }

    pub fn reset(self: *W45AdaptPlanner) void {
        self.* = .{};
    }

    pub fn laneStateConst(self: *const W45AdaptPlanner, active_lanes: u16) ?*const W45LaneState {
        for (&self.lanes) |*ls| {
            if (ls.occupied and ls.active_lanes == active_lanes) return ls;
        }
        return null;
    }

    fn getOrCreateLaneState(self: *W45AdaptPlanner, active_lanes: u16) *W45LaneState {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.lanes, 0..) |*ls, idx| {
            if (ls.occupied) {
                if (ls.active_lanes == active_lanes) {
                    self.seq +|= 1;
                    ls.last_seen_seq = self.seq;
                    return ls;
                }
                if (ls.last_seen_seq < oldest_seq) {
                    oldest_seq = ls.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.seq +|= 1;
        self.lanes[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .last_seen_seq = self.seq,
        };
        return &self.lanes[dst_idx];
    }

    pub fn markShapeSeen(self: *W45AdaptPlanner, active_lanes: u16, w: u8) bool {
        if (active_lanes < w45_min_lanes or active_lanes > 256) return false;
        if (w < min_width or w > w45_max_width) return false;
        const ls = self.getOrCreateLaneState(active_lanes);
        const mask: u8 = @as(u8, 1) << @intCast(w - min_width);
        const first = (ls.seen_w_mask & mask) == 0;
        ls.seen_w_mask |= mask;
        return first;
    }

    pub fn chooseWidth(self: *W45AdaptPlanner, active_lanes: u16) u8 {
        if (active_lanes < w45_min_lanes or active_lanes > 256) return max_width;
        const ls = self.getOrCreateLaneState(active_lanes);
        return ls.cur_w;
    }

    pub fn recordRound(
        self: *W45AdaptPlanner,
        active_lanes: u16,
        realized_w: u8,
        accepted_toks_sum: u32,
        compiled_or_repacked: bool,
        thresh: f32,
    ) void {
        if (compiled_or_repacked) return;
        if (active_lanes < w45_min_lanes or active_lanes > 256) return;
        if (realized_w != max_width and realized_w != w45_max_width) return;

        const raw_acc: f32 = @as(f32, @floatFromInt(accepted_toks_sum)) / @as(f32, @floatFromInt(active_lanes));
        if (!std.math.isFinite(raw_acc) or raw_acc < 0.0) return;
        const mean_accepted = @min(raw_acc, @as(f32, @floatFromInt(realized_w)));

        const ls = self.getOrCreateLaneState(active_lanes);
        ls.samples +|= 1;
        ls.post_switch_samples +|= 1;

        if (ls.samples == 1) {
            ls.ewma_acc = mean_accepted;
        } else if (ls.samples <= w45_min_samples) {
            const n_f: f32 = @floatFromInt(ls.samples);
            ls.ewma_acc += (mean_accepted - ls.ewma_acc) / n_f;
        } else {
            ls.ewma_acc = w45_ewma_alpha * mean_accepted + (1.0 - w45_ewma_alpha) * ls.ewma_acc;
        }

        const promote_thresh = if (std.math.isFinite(thresh) and thresh > 0.0) thresh else w45_default_thresh;
        const demote_thresh = promote_thresh - w45_hysteresis_drop;

        if (ls.cur_w == max_width) {
            if (ls.samples >= w45_min_samples and ls.post_switch_samples >= w45_min_samples and ls.ewma_acc >= promote_thresh) {
                ls.cur_w = w45_max_width;
                ls.post_switch_samples = 0;
            }
        } else if (ls.cur_w == w45_max_width) {
            if (ls.post_switch_samples >= w45_min_samples and ls.ewma_acc < demote_thresh) {
                ls.cur_w = max_width;
                ls.post_switch_samples = 0;
            }
        }
    }
};

var g_planner_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_planner: GroupPlanner = GroupPlanner.init();
var g_seen_shape_mask: std.atomic.Value(u32) = .init(0);
var g_splash_planner: SplashGroupPlanner = SplashGroupPlanner.init();
var g_w45_planner: W45AdaptPlanner = W45AdaptPlanner.init();
var g_shadow_stats: SplashShadowStats = .{};

/// Thread-safe global width selector for `mtp.zig` (`n_lanes in 2..256`).
pub fn chooseGlobalWidth(n_lanes: usize, min_allowed_w: u8, max_allowed_w: u8) u8 {
    if (splashGroupPlannerEnabled()) {
        const srng = splashClampWidthRange(min_allowed_w, max_allowed_w);
        if (n_lanes < 2 or n_lanes > 256) return srng.max_w;
        _ = std.c.pthread_mutex_lock(&g_planner_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
        return g_splash_planner.chooseWidthInRange(@intCast(n_lanes), 0, srng.min_w, srng.max_w);
    }

    if (w45AdaptEnabled() and n_lanes >= w45_min_lanes and n_lanes <= 256 and
        max_allowed_w >= w45_max_width and min_allowed_w <= max_width)
    {
        _ = std.c.pthread_mutex_lock(&g_planner_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
        return g_w45_planner.chooseWidth(@intCast(n_lanes));
    }

    const rng = clampWidthRange(min_allowed_w, max_allowed_w);
    const bucket = bucketForLanes(n_lanes) orelse return rng.max_w;
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    const inc_w = g_planner.chooseWidthInRange(bucket, 0, rng.min_w, rng.max_w);
    if (splashShadowEnabled()) {
        const srng = splashClampWidthRange(min_allowed_w, max_allowed_w);
        const sh_w = g_splash_planner.chooseWidthInRange(@intCast(n_lanes), 0, srng.min_w, srng.max_w);
        g_shadow_stats.rounds +|= 1;
        if (sh_w != inc_w) g_shadow_stats.disagreements +|= 1;
        g_shadow_stats.incumbent_w_sum +|= inc_w;
        g_shadow_stats.shadow_w_sum +|= sh_w;
        g_shadow_stats.last_incumbent_w = inc_w;
        g_shadow_stats.last_shadow_w = sh_w;
    }
    return inc_w;
}

/// Marks `(bucket(n_lanes), w)` (or exact `(n_lanes, w)` when `SPLASH_GROUP_PLANNER=1` or
/// Wave 29D `GROUP_W45_ADAPT=1` at `n_lanes >= 32`) as seen and returns `true` iff this was its
/// first observed round (used to flag cold Metal PSO compile rounds).
pub fn markShapeSeenGlobal(n_lanes: usize, w: u8) bool {
    if (splashGroupPlannerEnabled()) {
        if (n_lanes < 2 or n_lanes > 256) return false;
        _ = std.c.pthread_mutex_lock(&g_planner_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
        return g_splash_planner.markShapeSeen(@intCast(n_lanes), w);
    }

    if (w45AdaptEnabled() and n_lanes >= w45_min_lanes and n_lanes <= 256) {
        _ = std.c.pthread_mutex_lock(&g_planner_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
        return g_w45_planner.markShapeSeen(@intCast(n_lanes), w);
    }

    const bucket = bucketForLanes(n_lanes) orelse return false;
    const w_idx = widthToIdx(w) orelse return false;
    const bit_idx: u5 = @intCast(@intFromEnum(bucket) * num_widths + w_idx);
    const mask: u32 = @as(u32, 1) << bit_idx;
    const prev = g_seen_shape_mask.fetchOr(mask, .acq_rel);
    return (prev & mask) == 0;
}

/// Thread-safe global round recorder for `mtp.zig` with explicit `realized_w` separation
/// (fixing Audit `D3` where requested width and realized physical width can diverge).
pub fn recordGlobalRoundRealized(
    n_lanes: usize,
    requested_w: u8,
    realized_w: u8,
    round_ms: f32,
    accepted_toks_sum: u32,
    compiled_or_repacked: bool,
) void {
    if (splashGroupPlannerEnabled()) {
        if (n_lanes < 2 or n_lanes > 256) return;
        _ = std.c.pthread_mutex_lock(&g_planner_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
        g_splash_planner.recordRound(@intCast(n_lanes), realized_w, round_ms, accepted_toks_sum, compiled_or_repacked);
        return;
    }

    if (w45AdaptEnabled() and n_lanes >= w45_min_lanes and n_lanes <= 256) {
        const thresh = w45AdaptThresh();
        _ = std.c.pthread_mutex_lock(&g_planner_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
        g_w45_planner.recordRound(@intCast(n_lanes), realized_w, accepted_toks_sum, compiled_or_repacked, thresh);
        return;
    }

    const bucket = bucketForLanes(n_lanes) orelse return;
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    g_planner.recordRound(bucket, requested_w, round_ms, accepted_toks_sum, @intCast(n_lanes), compiled_or_repacked);
    if (splashShadowEnabled()) {
        g_splash_planner.recordRound(@intCast(n_lanes), realized_w, round_ms, accepted_toks_sum, compiled_or_repacked);
    }
}

/// Thread-safe global round recorder for `mtp.zig`.
pub fn recordGlobalRound(
    n_lanes: usize,
    w: u8,
    round_ms: f32,
    accepted_toks_sum: u32,
    compiled_or_repacked: bool,
) void {
    recordGlobalRoundRealized(n_lanes, w, w, round_ms, accepted_toks_sum, compiled_or_repacked);
}

/// Snapshot of accumulated Splash shadow-mode statistics (`MLX_SERVE_QWEN4_SPLASH_SHADOW=1`).
pub fn splashShadowStatsGlobal() SplashShadowStats {
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    return g_shadow_stats;
}

/// Snapshot of Wave 29D adaptive `W=4 <-> W=5` per-`n_lanes` state (intended for unit tests).
pub fn w45LaneStateGlobalForTest(n_lanes: usize) ?W45LaneState {
    if (n_lanes < w45_min_lanes or n_lanes > 256) return null;
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    if (g_w45_planner.laneStateConst(@intCast(n_lanes))) |ls| {
        return ls.*;
    }
    return null;
}

/// Resets global planner state (intended for unit tests).
pub fn resetGlobalForTest() void {
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    g_planner.reset();
    g_seen_shape_mask.store(0, .release);
    g_splash_planner.reset();
    g_w45_planner.reset();
    g_shadow_stats = .{};
}

// ---------------------------------------------------------------------------
// Pure-Zig MLX-free unit tests
// ---------------------------------------------------------------------------

test "mtp: group_planner opt-in flag defaults off and parses 1/true cleanly" {
    try std.testing.expect(!parseAutoPlannerFlag(null));
    try std.testing.expect(!parseAutoPlannerFlag(""));
    try std.testing.expect(!parseAutoPlannerFlag("0"));
    try std.testing.expect(!parseAutoPlannerFlag("false"));
    try std.testing.expect(!parseAutoPlannerFlag("2"));
    try std.testing.expect(parseAutoPlannerFlag("1"));
    try std.testing.expect(parseAutoPlannerFlag(" 1\n"));
    try std.testing.expect(parseAutoPlannerFlag("true"));
    try std.testing.expect(parseAutoPlannerFlag(" TRUE "));

    const prev = setAutoPlannerEnabledForTest(false);
    defer _ = setAutoPlannerEnabledForTest(prev);
    try std.testing.expect(!isAutoPlannerEnabled());
    _ = setAutoPlannerEnabledForTest(true);
    try std.testing.expect(isAutoPlannerEnabled());
}

test "mtp: group_planner maps batch buckets and sensible priors" {
    try std.testing.expectEqual(@as(?BatchBucket, null), bucketForLanes(0));
    try std.testing.expectEqual(@as(?BatchBucket, null), bucketForLanes(1));
    try std.testing.expectEqual(@as(?BatchBucket, .b2), bucketForLanes(2));
    try std.testing.expectEqual(@as(?BatchBucket, .b2), bucketForLanes(3));
    try std.testing.expectEqual(@as(?BatchBucket, .b4), bucketForLanes(4));
    try std.testing.expectEqual(@as(?BatchBucket, .b4), bucketForLanes(7));
    try std.testing.expectEqual(@as(?BatchBucket, .b8), bucketForLanes(8));
    try std.testing.expectEqual(@as(?BatchBucket, .b8), bucketForLanes(15));
    try std.testing.expectEqual(@as(?BatchBucket, .b16), bucketForLanes(16));
    try std.testing.expectEqual(@as(?BatchBucket, .b16), bucketForLanes(24));
    try std.testing.expectEqual(@as(?BatchBucket, .b32), bucketForLanes(25));
    try std.testing.expectEqual(@as(?BatchBucket, .b32), bucketForLanes(48));
    try std.testing.expectEqual(@as(?BatchBucket, .b64), bucketForLanes(49));
    try std.testing.expectEqual(@as(?BatchBucket, .b64), bucketForLanes(96));
    try std.testing.expectEqual(@as(?BatchBucket, .b128), bucketForLanes(97));
    try std.testing.expectEqual(@as(?BatchBucket, .b128), bucketForLanes(256));
    try std.testing.expectEqual(@as(?BatchBucket, null), bucketForLanes(257));

    try std.testing.expectEqual(@as(u8, 4), priorWidth(.b2, 4));
    try std.testing.expectEqual(@as(u8, 4), priorWidth(.b16, 4));
    try std.testing.expectEqual(@as(u8, 2), priorWidth(.b32, 4));
    try std.testing.expectEqual(@as(u8, 2), priorWidth(.b64, 4));
    try std.testing.expectEqual(@as(u8, 2), priorWidth(.b128, 4));
    try std.testing.expectEqual(@as(u8, 2), priorWidth(.b16, 2));
    try std.testing.expectEqual(@as(u8, 1), priorWidth(.b32, 1));
}

test "mtp: group_planner cold-compile spike is completely ignored" {
    var planner = GroupPlanner.init();

    // Cold PSO compile spike on empty cell leaves stats untouched.
    planner.recordRound(.b16, 4, 850.0, 48, 16, true);
    const st4 = planner.widthStats(.b16, 4).?;
    try std.testing.expectEqual(@as(u32, 0), st4.sample_count);
    try std.testing.expectEqual(@as(f32, 0.0), st4.ewma_ms);
    try std.testing.expectEqual(@as(f32, 0.0), st4.upper_ms);
    try std.testing.expectEqual(@as(f32, 0.0), st4.ewma_accepted);

    // Record 3 clean warm samples, then inject a cold compile/repack spike: must not perturb stats.
    for (0..3) |_| {
        planner.recordRound(.b16, 4, 46.0, 50, 16, false);
    }
    const before_ms = st4.ewma_ms;
    const before_upper = st4.upper_ms;
    const before_acc = st4.ewma_accepted;
    planner.recordRound(.b16, 4, 999.0, 16, 16, true);
    try std.testing.expectEqual(@as(u32, 3), st4.sample_count);
    try std.testing.expectEqual(before_ms, st4.ewma_ms);
    try std.testing.expectEqual(before_upper, st4.upper_ms);
    try std.testing.expectEqual(before_acc, st4.ewma_accepted);
}

test "mtp: group_planner single-sample outlier cannot lock out a width" {
    var planner = GroupPlanner.init();

    // Prime W=1, W=2, W=3 with clean trusted samples.
    for (0..3) |_| {
        planner.recordRound(.b16, 1, 33.0, 20, 20, false); // 1.00 / 33ms = 0.0303
        planner.recordRound(.b16, 2, 40.0, 37, 20, false); // 1.85 / 40ms = 0.04625
        planner.recordRound(.b16, 3, 43.0, 50, 20, false); // 2.50 / 43ms = 0.05814
    }

    // Inject ONE massive transient latency outlier on W=4 (n=1 < MIN_SAMPLES=3).
    planner.recordRound(.b16, 4, 300.0, 62, 20, false);
    const st4 = planner.widthStats(.b16, 4).?;
    try std.testing.expectEqual(@as(u32, 1), st4.sample_count);
    try std.testing.expect(!st4.isTrusted());
    try std.testing.expect(st4.upper_ms > st4.ewma_ms);

    // Planner must STILL probe W=4 for samples 2 and 3 (never locked out by n=1 outlier).
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, 3, 4));
    planner.recordRound(.b16, 4, 46.0, 62, 20, false); // n=2
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, 3, 4));
    planner.recordRound(.b16, 4, 46.0, 62, 20, false); // n=3 -> median([300, 46, 46]) = 46ms

    try std.testing.expect(st4.isTrusted());
    try std.testing.expectApproxEqAbs(@as(f32, 46.0), st4.median_ms, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 46.0), st4.ewma_ms, 0.01);
    // W=4 (3.1 / 46ms = 0.0674) beats W=3 (2.5 / 43ms = 0.0581) by >15% -> wins cleanly.
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, 3, 4));
}

test "mtp: group_planner high-acceptance website workload locks onto W=4" {
    var planner = GroupPlanner.init();
    var cur_w: u8 = 0;

    // Warmup starts at sensible prior W=4 for B16.
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, cur_w, 4));

    // Simulate website workload through warmup + steady state:
    // W=1: 1.0/33ms, W=2: 1.85/40ms, W=3: 2.50/43ms, W=4: 3.1/46ms (n_lanes=20).
    for (0..20) |_| {
        const w = planner.chooseWidth(.b16, cur_w, 4);
        switch (w) {
            1 => planner.recordRound(.b16, 1, 33.0, 20, 20, false),
            2 => planner.recordRound(.b16, 2, 40.0, 37, 20, false),
            3 => planner.recordRound(.b16, 3, 43.0, 50, 20, false),
            4 => planner.recordRound(.b16, 4, 46.0, 62, 20, false),
            else => unreachable,
        }
        cur_w = w;
    }

    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, cur_w, 4));
}

test "mtp: group_planner low-acceptance coding workload locks onto W=1 or W=2" {
    // Subcase A: distinct coding where plain decode W=1 is fastest.
    // W=1: 1.0/33ms (0.0303), W=2: 1.25/48ms (0.0260), W=3: 1.40/56ms (0.0250), W=4: 1.55/65ms (0.0238).
    var planner_a = GroupPlanner.init();
    var cur_a: u8 = 0;
    for (0..20) |_| {
        const w = planner_a.chooseWidth(.b32, cur_a, 4);
        switch (w) {
            1 => planner_a.recordRound(.b32, 1, 33.0, 20, 20, false),
            2 => planner_a.recordRound(.b32, 2, 48.0, 25, 20, false),
            3 => planner_a.recordRound(.b32, 3, 56.0, 28, 20, false),
            4 => planner_a.recordRound(.b32, 4, 65.0, 31, 20, false),
            else => unreachable,
        }
        cur_a = w;
    }
    try std.testing.expectEqual(@as(u8, 1), planner_a.chooseWidth(.b32, cur_a, 4));

    // Subcase B: moderate coding where W=2 (1.65/42ms = 0.0393) beats W=1 (1.0/33ms = 0.0303).
    var planner_b = GroupPlanner.init();
    var cur_b: u8 = 0;
    for (0..20) |_| {
        const w = planner_b.chooseWidth(.b32, cur_b, 4);
        switch (w) {
            1 => planner_b.recordRound(.b32, 1, 33.0, 20, 20, false),
            2 => planner_b.recordRound(.b32, 2, 42.0, 33, 20, false),
            3 => planner_b.recordRound(.b32, 3, 54.0, 34, 20, false),
            4 => planner_b.recordRound(.b32, 4, 65.0, 35, 20, false),
            else => unreachable,
        }
        cur_b = w;
    }
    try std.testing.expectEqual(@as(u8, 2), planner_b.chooseWidth(.b32, cur_b, 4));
}

test "mtp: group_planner 5 percent hysteresis prevents flapping within 3 percent" {
    var planner = GroupPlanner.init();

    // W=1: 1.00/33.0ms = 0.03030
    // W=2: 1.60/40.0ms = 0.04000
    // W=3: 1.80/48.0ms = 0.03750
    // W=4: 2.06/50.0ms = 0.04120 (+3.0% over W=2 -> within 5% hysteresis margin!)
    for (0..3) |_| {
        planner.recordRound(.b16, 1, 33.0, 100, 100, false);
        planner.recordRound(.b16, 2, 40.0, 160, 100, false);
        planner.recordRound(.b16, 3, 48.0, 180, 100, false);
        planner.recordRound(.b16, 4, 50.0, 206, 100, false);
    }

    // Incumbent W=2 holds despite W=4 being +3.0% faster (<= 5% hysteresis).
    try std.testing.expectEqual(@as(u8, 2), planner.chooseWidth(.b16, 2, 4));
    // Incumbent W=4 also holds (no flapping in either direction).
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, 4, 4));

    // Once W=4 improves past the 5% margin (~+10% over W=2), planner switches cleanly from W=2 to W=4.
    for (0..12) |_| {
        planner.recordRound(.b16, 4, 46.0, 210, 100, false); // ~0.04565 (> 0.0400 * 1.05 = 0.0420)
    }
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, 2, 4));
}

test "mtp: group_planner workload regime shift triggers re-probe and switches cleanly" {
    var planner = GroupPlanner.init();
    var cur_w: u8 = 0;

    // Phase 1: distinct coding workload -> locks onto W=1.
    for (0..20) |_| {
        const w = planner.chooseWidth(.b16, cur_w, 4);
        switch (w) {
            1 => planner.recordRound(.b16, 1, 33.0, 20, 20, false),
            2 => planner.recordRound(.b16, 2, 48.0, 25, 20, false),
            3 => planner.recordRound(.b16, 3, 56.0, 28, 20, false),
            4 => planner.recordRound(.b16, 4, 65.0, 31, 20, false),
            else => unreachable,
        }
        cur_w = w;
    }
    try std.testing.expectEqual(@as(u8, 1), cur_w);

    // Phase 2: workload shifts to high-acceptance website.
    // After `reprobe_interval` (64) steady rounds, periodic re-probe discovers and confirms W=4.
    var switched_to_w4 = false;
    for (0..90) |_| {
        const w = planner.chooseWidth(.b16, cur_w, 4);
        switch (w) {
            1 => planner.recordRound(.b16, 1, 33.0, 20, 20, false),
            2 => planner.recordRound(.b16, 2, 40.0, 37, 20, false),
            3 => planner.recordRound(.b16, 3, 43.0, 50, 20, false),
            4 => planner.recordRound(.b16, 4, 46.0, 62, 20, false),
            else => unreachable,
        }
        cur_w = w;
        if (cur_w == 4 and !planner.buckets[@intFromEnum(BatchBucket.b16)].reprobe.active) {
            switched_to_w4 = true;
        }
    }
    try std.testing.expect(switched_to_w4);
    try std.testing.expectEqual(@as(u8, 4), planner.chooseWidth(.b16, cur_w, 4));

    // Phase 3: reverse shift (website -> coding) on active incumbent W=4 switches back to W=1 via EWMA.
    for (0..25) |_| {
        const w = planner.chooseWidth(.b16, cur_w, 4);
        switch (w) {
            1 => planner.recordRound(.b16, 1, 33.0, 20, 20, false),
            2 => planner.recordRound(.b16, 2, 48.0, 25, 20, false),
            3 => planner.recordRound(.b16, 3, 56.0, 28, 20, false),
            4 => planner.recordRound(.b16, 4, 65.0, 31, 20, false),
            else => unreachable,
        }
        cur_w = w;
    }
    try std.testing.expectEqual(@as(u8, 1), planner.chooseWidth(.b16, cur_w, 4));
}

test "mtp: group_planner rejects single lucky fluke during periodic re-probe" {
    var planner = GroupPlanner.init();
    var cur_w: u8 = 0;

    // Lock onto W=1 in distinct coding.
    for (0..20) |_| {
        const w = planner.chooseWidth(.b16, cur_w, 4);
        switch (w) {
            1 => planner.recordRound(.b16, 1, 33.0, 20, 20, false),
            2 => planner.recordRound(.b16, 2, 48.0, 25, 20, false),
            3 => planner.recordRound(.b16, 3, 56.0, 28, 20, false),
            4 => planner.recordRound(.b16, 4, 65.0, 31, 20, false),
            else => unreachable,
        }
        cur_w = w;
    }
    try std.testing.expectEqual(@as(u8, 1), cur_w);

    // Advance until periodic re-probe fires on W=4, feed 1 lucky fast sample then 2 slow samples.
    var fluke_injected = false;
    for (0..80) |_| {
        const w = planner.chooseWidth(.b16, cur_w, 4);
        if (w == 4 and !fluke_injected) {
            fluke_injected = true;
            planner.recordRound(.b16, 4, 42.0, 64, 20, false); // 1 lucky fluke
        } else {
            switch (w) {
                1 => planner.recordRound(.b16, 1, 33.0, 20, 20, false),
                2 => planner.recordRound(.b16, 2, 48.0, 25, 20, false),
                3 => planner.recordRound(.b16, 3, 56.0, 28, 20, false),
                4 => planner.recordRound(.b16, 4, 65.0, 31, 20, false),
                else => unreachable,
            }
        }
        cur_w = w;
    }

    try std.testing.expect(fluke_injected);
    // Fluke must not cause a switch away from W=1.
    try std.testing.expectEqual(@as(u8, 1), planner.chooseWidth(.b16, cur_w, 4));
}

test "mtp: group_planner global thread-safe wrappers track lane count and reset cleanly" {
    resetGlobalForTest();
    defer resetGlobalForTest();

    // Solo lane (n_lanes=1) falls back cleanly to clamped max_allowed_w.
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(1, 1, 4));
    try std.testing.expectEqual(@as(u8, 2), chooseGlobalWidth(1, 1, 2));
    try std.testing.expectEqual(@as(u8, 2), chooseGlobalWidth(1, 2, 2));

    // First-seen shape guard fires once per (bucket, W) and resets cleanly.
    try std.testing.expect(markShapeSeenGlobal(16, 4));
    try std.testing.expect(!markShapeSeenGlobal(16, 4));
    try std.testing.expect(markShapeSeenGlobal(16, 2));
    try std.testing.expect(!markShapeSeenGlobal(20, 4)); // same bucket .b16

    // Batched B16 with min_width=1 starts at prior W=4 and locks onto W=4 for high acceptance.
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(16, 1, 4));
    for (0..18) |_| {
        const w = chooseGlobalWidth(16, 1, 4);
        switch (w) {
            1 => recordGlobalRound(16, 1, 33.0, 16, false),
            2 => recordGlobalRound(16, 2, 40.0, 30, false),
            3 => recordGlobalRound(16, 3, 43.0, 40, false),
            4 => recordGlobalRound(16, 4, 46.0, 50, false),
            else => unreachable,
        }
    }
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(16, 1, 4));
}

test "mtp: group_planner min_width=2 never probes W=1 while min_width=1 still allows W=1" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_w45 = setW45AdaptOverrideForTest(false);
    defer _ = setW45AdaptOverrideForTest(prev_w45);
    resetGlobalForTest();
    defer resetGlobalForTest();

    // With min_width=2 (e.g. active DFlash2 context), warmup, steady state, and periodic re-probes
    // must NEVER emit W=1 even when W=2 has low acceptance.
    for (0..100) |_| {
        const w = chooseGlobalWidth(32, 2, 4);
        try std.testing.expect(w >= 2 and w <= 4);
        switch (w) {
            2 => recordGlobalRound(32, 2, 42.0, 40, false),
            3 => recordGlobalRound(32, 3, 55.0, 44, false),
            4 => recordGlobalRound(32, 4, 68.0, 48, false),
            else => unreachable,
        }
    }
    try std.testing.expectEqual(@as(u8, 2), chooseGlobalWidth(32, 2, 4));

    // When min_width=1 is permitted (e.g. non-DFlash2), planner can probe and select W=1.
    var saw_w1 = false;
    for (0..12) |_| {
        const w = chooseGlobalWidth(32, 1, 4);
        if (w == 1) saw_w1 = true;
        switch (w) {
            1 => recordGlobalRound(32, 1, 25.0, 32, false), // 1.0/25ms = 0.040 > W=2's 1.25/42ms = 0.0298
            2 => recordGlobalRound(32, 2, 42.0, 40, false),
            3 => recordGlobalRound(32, 3, 55.0, 44, false),
            4 => recordGlobalRound(32, 4, 68.0, 48, false),
            else => unreachable,
        }
    }
    try std.testing.expect(saw_w1);
    try std.testing.expectEqual(@as(u8, 1), chooseGlobalWidth(32, 1, 4));
}

test "mtp: group_planner splash flags default off and preserve unchanged incumbent when off" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_sh = setSplashShadowEnabledForTest(false);
    defer _ = setSplashShadowEnabledForTest(prev_sh);
    const prev_w45 = setW45AdaptOverrideForTest(false);
    defer _ = setW45AdaptOverrideForTest(prev_w45);
    resetGlobalForTest();
    defer resetGlobalForTest();

    try std.testing.expect(!splashGroupPlannerEnabled());
    try std.testing.expect(!splashShadowEnabled());
    try std.testing.expectEqual(@as(u8, max_width), effectiveMaxWidth());

    // When SPLASH_GROUP_PLANNER=0, incumbent clamps to max_width=4 and shares bucket .b16 across B16..B24.
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(16, 1, 6));
    try std.testing.expect(markShapeSeenGlobal(16, 4));
    try std.testing.expect(!markShapeSeenGlobal(24, 4)); // Legacy .b16 bucket behavior preserved.
}

test "mtp: group_planner splash mode isolates exact (lanes, w) shapes without B16..B24 pollution" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(true);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    resetGlobalForTest();
    defer resetGlobalForTest();

    try std.testing.expect(splashGroupPlannerEnabled());
    try std.testing.expectEqual(@as(u8, splash_max_width), effectiveMaxWidth());

    // First-seen shape guard is exact per (active_lanes, w): (16, 4) does NOT mask (24, 4)!
    try std.testing.expect(markShapeSeenGlobal(16, 4));
    try std.testing.expect(!markShapeSeenGlobal(16, 4));
    try std.testing.expect(markShapeSeenGlobal(24, 4));
    try std.testing.expect(!markShapeSeenGlobal(24, 4));

    // Train B=16 so W=4 clearly wins; B=24 must remain completely cold and independently warm up.
    for (0..30) |_| {
        const w16 = chooseGlobalWidth(16, 1, 4);
        switch (w16) {
            1 => recordGlobalRound(16, 1, 33.0, 16, false),
            2 => recordGlobalRound(16, 2, 40.0, 30, false),
            3 => recordGlobalRound(16, 3, 43.0, 40, false),
            4 => recordGlobalRound(16, 4, 46.0, 56, false),
            else => unreachable,
        }
    }
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(16, 1, 4));

    // Now train B=24 with a totally different workload where W=2 clearly wins (heavy verify cost at W=4).
    for (0..30) |_| {
        const w24 = chooseGlobalWidth(24, 1, 4);
        switch (w24) {
            1 => recordGlobalRound(24, 1, 36.0, 24, false), // 1.00 / 36 = 0.0278
            2 => recordGlobalRound(24, 2, 40.0, 44, false), // 1.83 / 40 = 0.0458
            3 => recordGlobalRound(24, 3, 62.0, 48, false), // 2.00 / 62 = 0.0323
            4 => recordGlobalRound(24, 4, 88.0, 52, false), // 2.17 / 88 = 0.0246
            else => unreachable,
        }
    }
    // B=16 stays locked on W=4 while B=24 independently locks on W=2!
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(16, 1, 4));
    try std.testing.expectEqual(@as(u8, 2), chooseGlobalWidth(24, 1, 4));
}

test "mtp: group_planner splash mode selects by conservativeRate lower confidence bound" {
    var sp = SplashGroupPlanner.init();

    // Helper: feed 2 warm-up samples then trusted samples for W=1..4 at lanes=16.
    // W=3 is rock-steady: 40.0ms, 2.40 tok/lane -> expectedRate = conservativeRate = 0.0600.
    // W=4 has higher mean (3.10 / 50.0 = 0.0620 > 0.0600) BUT high variance [30, 50, 70]ms:
    //   MAD = 20, sigma = 29.65, se = 17.12, upper_ms = 50 + 34.24 = 84.24ms
    //   conservativeRate = 3.10 / 84.24 = 0.0368 << 0.0600!
    const w_base = [_]struct { w: u8, ms: f32, acc: u32 }{
        .{ .w = 1, .ms = 35.0, .acc = 16 },
        .{ .w = 2, .ms = 38.0, .acc = 28 },
        .{ .w = 3, .ms = 40.0, .acc = 38 }, // 2.375 / 40.0 = 0.059375
    };
    for (w_base) |wb| {
        sp.recordRound(16, wb.w, 600.0, wb.acc, false);
        sp.recordRound(16, wb.w, 500.0, wb.acc, false);
        for (0..3) |_| sp.recordRound(16, wb.w, wb.ms, wb.acc, false);
    }

    // W=4 with 2 warmup spikes then noisy [30, 50, 70]ms and 50/16 = 3.125 tok/lane.
    sp.recordRound(16, 4, 700.0, 50, false);
    sp.recordRound(16, 4, 650.0, 50, false);
    sp.recordRound(16, 4, 30.0, 50, false);
    sp.recordRound(16, 4, 50.0, 50, false);
    sp.recordRound(16, 4, 70.0, 50, false);

    const st3 = sp.widthStats(16, 3).?;
    const st4 = sp.widthStats(16, 4).?;
    // Verify the exact separation: W=4 beats W=3 on optimistic expectedRate,
    // but W=3 decisively beats W=4 on conservativeRate!
    try std.testing.expect(st4.expectedRate() > st3.expectedRate());
    try std.testing.expect(sp.conservativeRateFor(16, 3) > sp.conservativeRateFor(16, 4));
    try std.testing.expectEqual(@as(u8, 3), sp.chooseWidthInRange(16, 0, 1, 4));
}

test "mtp: group_planner splash mode probes up to W=6 with 5 percent hysteresis and spike rejection" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(true);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    resetGlobalForTest();
    defer resetGlobalForTest();

    // High-acceptance workload where W=6 is clearly fastest (e.g. structured JSON/code output).
    // Note: first 2 samples per shape are warm-up (rejected), next 3 build trust -> 6 * 5 = 30 warmup rounds.
    var saw_w5 = false;
    var saw_w6 = false;
    for (0..45) |_| {
        const w = chooseGlobalWidth(16, 1, 6);
        try std.testing.expect(w >= 1 and w <= 6);
        if (w == 5) saw_w5 = true;
        if (w == 6) saw_w6 = true;
        switch (w) {
            1 => recordGlobalRound(16, 1, 33.0, 16, false), // 1.00 / 33 = 0.0303
            2 => recordGlobalRound(16, 2, 37.0, 31, false), // 1.94 / 37 = 0.0524
            3 => recordGlobalRound(16, 3, 41.0, 45, false), // 2.81 / 41 = 0.0686
            4 => recordGlobalRound(16, 4, 45.0, 58, false), // 3.63 / 45 = 0.0806
            5 => recordGlobalRound(16, 5, 48.0, 72, false), // 4.50 / 48 = 0.0938
            6 => recordGlobalRound(16, 6, 50.0, 88, false), // 5.50 / 50 = 0.1100
            else => unreachable,
        }
    }
    try std.testing.expect(saw_w5);
    try std.testing.expect(saw_w6);
    try std.testing.expectEqual(@as(u8, 6), chooseGlobalWidth(16, 1, 6));

    // Caller max_w clamp is respected: max_allowed_w=5 picks W=5 (never 6).
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(16, 1, 5));

    // Post-trust compile/OS spike (>2.5x EWMA = 250ms on W=6) must be rejected and never dislodge W=6.
    recordGlobalRound(16, 6, 250.0, 88, false);
    try std.testing.expectEqual(@as(u8, 6), chooseGlobalWidth(16, 1, 6));

    // Direct 5% hysteresis check on SplashGroupPlanner: W=6 beats W=5 by only +3% -> holds incumbent W=5.
    var sp_h = SplashGroupPlanner.init();
    const hp = [_]struct { w: u8, ms: f32, acc: u32 }{
        .{ .w = 1, .ms = 35.0, .acc = 100 },
        .{ .w = 2, .ms = 40.0, .acc = 150 },
        .{ .w = 3, .ms = 45.0, .acc = 200 },
        .{ .w = 4, .ms = 50.0, .acc = 250 },
        .{ .w = 5, .ms = 50.0, .acc = 400 }, // 4.00 / 50.0 = 0.08000
        .{ .w = 6, .ms = 50.0, .acc = 412 }, // 4.12 / 50.0 = 0.08240 (+3.0% over W=5 -> inside 5%)
    };
    for (hp) |h| {
        sp_h.recordRound(100, h.w, 500.0, h.acc, false);
        sp_h.recordRound(100, h.w, 400.0, h.acc, false);
        for (0..3) |_| sp_h.recordRound(100, h.w, h.ms, h.acc, false);
    }
    try std.testing.expectEqual(@as(u8, 5), sp_h.chooseWidthInRange(100, 5, 1, 6));
    try std.testing.expectEqual(@as(u8, 6), sp_h.chooseWidthInRange(100, 6, 1, 6));
}

test "mtp: group_planner splash shadow mode logs proposals without altering incumbent width" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_sh = setSplashShadowEnabledForTest(true);
    defer _ = setSplashShadowEnabledForTest(prev_sh);
    resetGlobalForTest();
    defer resetGlobalForTest();

    try std.testing.expect(!splashGroupPlannerEnabled());
    try std.testing.expect(splashShadowEnabled());

    // Run 15 rounds on B=16: incumbent width choices are returned while shadow stats accumulate.
    for (0..15) |_| {
        const w = chooseGlobalWidth(16, 1, 4);
        recordGlobalRoundRealized(16, w, w, 40.0, @as(u32, w) * 12, false);
    }
    const sh = splashShadowStatsGlobal();
    try std.testing.expectEqual(@as(u64, 15), sh.rounds);
    try std.testing.expect(sh.incumbent_w_sum > 0);
    try std.testing.expect(sh.shadow_w_sum > 0);
}

test "mtp: group_planner w45 adapt effectiveMaxWidth and threshold parsing" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_w45 = setW45AdaptOverrideForTest(false);
    defer _ = setW45AdaptOverrideForTest(prev_w45);
    const prev_th = setW45ThreshOverrideForTest(null);
    defer _ = setW45ThreshOverrideForTest(prev_th);

    // Default (both OFF) -> 4.
    try std.testing.expect(!splashGroupPlannerEnabled());
    try std.testing.expect(!w45AdaptEnabled());
    try std.testing.expectEqual(@as(u8, 4), effectiveMaxWidth());

    // W45_ADAPT=1 (Splash OFF) -> 5.
    _ = setW45AdaptOverrideForTest(true);
    try std.testing.expect(w45AdaptEnabled());
    try std.testing.expectEqual(@as(u8, 5), effectiveMaxWidth());

    // SPLASH_GROUP_PLANNER=1 takes precedence -> 6.
    _ = setSplashGroupPlannerEnabledForTest(true);
    try std.testing.expectEqual(@as(u8, 6), effectiveMaxWidth());
    _ = setW45AdaptOverrideForTest(false);
    try std.testing.expectEqual(@as(u8, 6), effectiveMaxWidth());

    // Threshold parser defaults to 3.4 on null/empty/bad/non-positive values and parses valid floats.
    try std.testing.expectApproxEqAbs(@as(f32, 3.4), parseW45Thresh(null), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.4), parseW45Thresh(""), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.4), parseW45Thresh("not-a-float"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.4), parseW45Thresh("0"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.4), parseW45Thresh("-1.5"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.65), parseW45Thresh(" 3.65 \n"), 1e-6);

    _ = setW45ThreshOverrideForTest(3.55);
    try std.testing.expectApproxEqAbs(@as(f32, 3.55), w45AdaptThresh(), 1e-6);
}

test "mtp: group_planner w45 adapt hard tui trace stays locked at W=4 forever" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_w45 = setW45AdaptOverrideForTest(true);
    defer _ = setW45AdaptOverrideForTest(prev_w45);
    const prev_th = setW45ThreshOverrideForTest(w45_default_thresh);
    defer _ = setW45ThreshOverrideForTest(prev_th);
    resetGlobalForTest();
    defer resetGlobalForTest();

    // n_lanes=40 so 116 / 40 = 2.9 exact; starts cleanly at W=4 and never probes W=2/3/5/6.
    const n_lanes: usize = 40;
    try std.testing.expect(markShapeSeenGlobal(n_lanes, 4));
    try std.testing.expect(!markShapeSeenGlobal(n_lanes, 4));
    for (0..64) |_| {
        const w = chooseGlobalWidth(n_lanes, 2, 5);
        try std.testing.expectEqual(@as(u8, 4), w);
        recordGlobalRoundRealized(n_lanes, w, w, 46.0, 116, false);
    }
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 2, 5));
    const st = w45LaneStateGlobalForTest(n_lanes).?;
    try std.testing.expectEqual(@as(u8, 4), st.cur_w);
    try std.testing.expectEqual(@as(u32, 64), st.samples);
    try std.testing.expectApproxEqAbs(@as(f32, 2.9), st.ewma_acc, 1e-4);
}

test "mtp: group_planner w45 adapt website trace ignores compiled rounds and promotes after 3 trusted rounds" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_w45 = setW45AdaptOverrideForTest(true);
    defer _ = setW45AdaptOverrideForTest(prev_w45);
    const prev_th = setW45ThreshOverrideForTest(w45_default_thresh);
    defer _ = setW45ThreshOverrideForTest(prev_th);
    resetGlobalForTest();
    defer resetGlobalForTest();

    // n_lanes=40 so 152 / 40 = 3.8 exact.
    const n_lanes: usize = 40;
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 1, 5));

    // Cold PSO / repack rounds are completely ignored (even with high acceptance).
    for (0..4) |_| {
        recordGlobalRoundRealized(n_lanes, 4, 4, 450.0, 152, true);
        try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 1, 5));
    }
    try std.testing.expectEqual(@as(u32, 0), w45LaneStateGlobalForTest(n_lanes).?.samples);

    // 1st and 2nd trusted rounds stay at W=4.
    recordGlobalRoundRealized(n_lanes, 4, 4, 46.0, 152, false);
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 1, 5));
    recordGlobalRoundRealized(n_lanes, 4, 4, 46.0, 152, false);
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 1, 5));

    // 3rd trusted round reaches samples==3 with ewma_acc==3.8 >= 3.4 -> promotes 4 -> 5.
    recordGlobalRoundRealized(n_lanes, 4, 4, 46.0, 152, false);
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 1, 5));
    const st = w45LaneStateGlobalForTest(n_lanes).?;
    try std.testing.expectEqual(@as(u8, 5), st.cur_w);
    try std.testing.expectEqual(@as(u32, 3), st.samples);
    try std.testing.expectEqual(@as(u32, 0), st.post_switch_samples);
    try std.testing.expectApproxEqAbs(@as(f32, 3.8), st.ewma_acc, 1e-5);

    // First-seen shape guard works independently for W=5 and per exact n_lanes (64 stays isolated at W=4).
    try std.testing.expect(markShapeSeenGlobal(n_lanes, 5));
    try std.testing.expect(!markShapeSeenGlobal(n_lanes, 5));
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(64, 1, 5));
}

test "mtp: group_planner w45 adapt regime shift holds hysteresis at 3.3 and demotes on 2.9 after 3 trusted rounds" {
    const prev_sp = setSplashGroupPlannerEnabledForTest(false);
    defer _ = setSplashGroupPlannerEnabledForTest(prev_sp);
    const prev_w45 = setW45AdaptOverrideForTest(true);
    defer _ = setW45AdaptOverrideForTest(prev_w45);
    const prev_th = setW45ThreshOverrideForTest(w45_default_thresh);
    defer _ = setW45ThreshOverrideForTest(prev_th);
    resetGlobalForTest();
    defer resetGlobalForTest();

    // n_lanes=40: 152 -> 3.8, 132 -> 3.3, 116 -> 2.9, 80 -> 2.0.
    const n_lanes: usize = 40;

    // Phase 1: promote 4 -> 5 with 3 trusted rounds of acc = 3.8.
    for (0..3) |_| {
        const w = chooseGlobalWidth(n_lanes, 2, 5);
        try std.testing.expectEqual(@as(u8, 4), w);
        recordGlobalRoundRealized(n_lanes, w, w, 46.0, 152, false);
    }
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));

    // Phase 2: shift to acc = 3.3 (between 3.2 demote threshold and 3.4 promote threshold).
    // Hysteresis keeps W=5 even over many rounds; verify with 3 rounds of 3.3 (ewma_acc ~= 3.511).
    for (0..3) |_| {
        const w = chooseGlobalWidth(n_lanes, 2, 5);
        try std.testing.expectEqual(@as(u8, 5), w);
        recordGlobalRoundRealized(n_lanes, w, w, 50.0, 132, false);
    }
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));

    // Phase 3: drop to acc = 2.9 -> EWMA crosses < 3.2 on the 3rd trusted round (3.358 -> 3.244 -> 3.158)
    // and demotes 5 -> 4 cleanly (with a compiled spike ignored mid-shift).
    recordGlobalRoundRealized(n_lanes, 5, 5, 50.0, 116, false);
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));
    recordGlobalRoundRealized(n_lanes, 5, 5, 300.0, 40, true); // compiled round ignored
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));
    recordGlobalRoundRealized(n_lanes, 5, 5, 50.0, 116, false);
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));
    recordGlobalRoundRealized(n_lanes, 5, 5, 50.0, 116, false);
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 2, 5));
    try std.testing.expectEqual(@as(u32, 0), w45LaneStateGlobalForTest(n_lanes).?.post_switch_samples);

    // Phase 4: verify 3-round post_switch_samples dwell guard directly on sharp drop (3.8 -> 2.0)
    // and verify sustained 3.3 hysteresis over 24 rounds on a separate lane count (n_lanes=64).
    resetGlobalForTest();
    for (0..3) |_| {
        recordGlobalRoundRealized(n_lanes, 4, 4, 46.0, 152, false);
    }
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));
    // Round 1 at W=5: ewma_acc = 3.35, post_switch_samples = 1 -> stays 5.
    recordGlobalRoundRealized(n_lanes, 5, 5, 50.0, 80, false);
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));
    // Round 2 at W=5: ewma_acc = 3.0125 (< 3.2), BUT post_switch_samples == 2 < 3 -> MUST stay 5!
    recordGlobalRoundRealized(n_lanes, 5, 5, 50.0, 80, false);
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(n_lanes, 2, 5));
    // Round 3 at W=5: post_switch_samples == 3 and ewma_acc < 3.2 -> demotes 5 -> 4.
    recordGlobalRoundRealized(n_lanes, 5, 5, 50.0, 80, false);
    try std.testing.expectEqual(@as(u8, 4), chooseGlobalWidth(n_lanes, 2, 5));

    // Sustained 3.3 over 24 rounds after promotion never demotes below W=5 (64 * 3.8 = 243.2 -> 244, 64 * 3.3 = 211.2 -> 212).
    for (0..3) |_| recordGlobalRoundRealized(64, 4, 4, 48.0, 244, false);
    try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(64, 2, 5));
    for (0..24) |_| {
        recordGlobalRoundRealized(64, 5, 5, 52.0, 212, false);
        try std.testing.expectEqual(@as(u8, 5), chooseGlobalWidth(64, 2, 5));
    }
}

