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

pub const min_width: u8 = 1;
pub const max_width: u8 = 4;
pub const num_widths: usize = 4;
pub const num_buckets: usize = 7;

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

var g_planner_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_planner: GroupPlanner = GroupPlanner.init();
var g_seen_shape_mask: std.atomic.Value(u32) = .init(0);

/// Thread-safe global width selector for `mtp.zig` (`n_lanes in 2..256`).
pub fn chooseGlobalWidth(n_lanes: usize, min_allowed_w: u8, max_allowed_w: u8) u8 {
    const rng = clampWidthRange(min_allowed_w, max_allowed_w);
    const bucket = bucketForLanes(n_lanes) orelse return rng.max_w;
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    return g_planner.chooseWidthInRange(bucket, 0, rng.min_w, rng.max_w);
}

/// Marks `(bucket(n_lanes), w)` as seen and returns `true` iff this was its first observed round
/// (used to flag cold Metal PSO compilation rounds via `compiled_or_repacked = true`).
pub fn markShapeSeenGlobal(n_lanes: usize, w: u8) bool {
    const bucket = bucketForLanes(n_lanes) orelse return false;
    const w_idx = widthToIdx(w) orelse return false;
    const bit_idx: u5 = @intCast(@intFromEnum(bucket) * num_widths + w_idx);
    const mask: u32 = @as(u32, 1) << bit_idx;
    const prev = g_seen_shape_mask.fetchOr(mask, .acq_rel);
    return (prev & mask) == 0;
}

/// Thread-safe global round recorder for `mtp.zig`.
pub fn recordGlobalRound(
    n_lanes: usize,
    w: u8,
    round_ms: f32,
    accepted_toks_sum: u32,
    compiled_or_repacked: bool,
) void {
    const bucket = bucketForLanes(n_lanes) orelse return;
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    g_planner.recordRound(bucket, w, round_ms, accepted_toks_sum, @intCast(n_lanes), compiled_or_repacked);
}

/// Resets global planner state (intended for unit tests).
pub fn resetGlobalForTest() void {
    _ = std.c.pthread_mutex_lock(&g_planner_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_planner_mu);
    g_planner.reset();
    g_seen_shape_mask.store(0, .release);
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

