//! Pure-Zig, MLX-free online calibration (`VerifyBudget`), exact-shape measured latency
//! table (`StepCosts`), and throughput-optimal width selector (`AdaptiveWidthPlan`).
//!
//! Design invariants:
//! - Zero allocations on hot paths (fixed-size ring buffers and fixed-capacity tables).
//! - Zero float atomics and strictly fixed chronological iteration order for 100%
//!   bit-for-bit deterministic calibration refits and predictions.
//! - Observed-label eligibility: only positions `0 .. min(accepted_drafts, drafted_len - 1)`
//!   are recorded (`i < accepted_drafts` -> accepted, `i == accepted_drafts` -> rejected).
//!   Unobserved descendants below a rejected parent are NEVER recorded.

const std = @import("std");

pub const max_pos: usize = 16;
pub const history_cap: usize = 4096;
pub const refit_interval: u32 = 64;
pub const min_fit_labels: usize = 64;
pub const irls_iters: usize = 4;
pub const irls_lambda: f64 = 1.0;
pub const prob_eps: f32 = 1e-5;
pub const min_slope: f32 = 0.25;
pub const max_slope: f32 = 4.0;
pub const min_bias: f32 = -4.0;
pub const max_bias: f32 = 4.0;

pub const step_cost_warmup_samples: u32 = 2;
pub const step_cost_min_trusted: u32 = 3;
pub const step_cost_spike_ratio: f32 = 2.5;
pub const step_cost_ewma_alpha: f32 = 0.25;
pub const step_cost_table_cap: usize = 256;

pub const default_hysteresis_margin: f32 = 0.05;

pub fn clampProb(raw_p: f32) f32 {
    if (!std.math.isFinite(raw_p)) return prob_eps;
    return std.math.clamp(raw_p, prob_eps, 1.0 - prob_eps);
}

pub fn logitF64(p_val: f64) f64 {
    const eps_f64: f64 = @floatCast(prob_eps);
    const pc = std.math.clamp(p_val, eps_f64, 1.0 - eps_f64);
    return @log(pc / (1.0 - pc));
}

pub fn sigmoidF64(x_val: f64) f64 {
    if (!std.math.isFinite(x_val)) return if (x_val > 0.0) 1.0 else 0.0;
    const xc = std.math.clamp(x_val, -30.0, 30.0);
    if (xc >= 0.0) {
        return 1.0 / (1.0 + @exp(-xc));
    }
    const ez = @exp(xc);
    return ez / (1.0 + ez);
}

pub fn logitF32(raw_p: f32) f32 {
    return @floatCast(logitF64(@floatCast(clampProb(raw_p))));
}

pub fn sigmoidF32(x_val: f32) f32 {
    return @floatCast(sigmoidF64(@floatCast(x_val)));
}

pub const ObservedLabel = struct {
    raw_logit: f32 = 0.0,
    pos: u8 = 0,
    accepted: u8 = 0,
};

/// Lightweight snapshot of fitted calibration parameters (`~72` bytes), safe to copy
/// out from under a mutex before scoring a tree or candidate width set.
pub const CalibParams = struct {
    fitted: bool = false,
    slope: f32 = 1.0,
    bias: [max_pos]f32 = @splat(0.0),

    /// Evaluates `sigmoid(slope * logit(clamp(raw_prob, 1e-5, 1-1e-5)) + bias[pos])`,
    /// falling back smoothly to the raw prior when cold (`!fitted`).
    pub fn calibratedProb(self: *const CalibParams, pos: usize, raw_prob: f32) f32 {
        if (!std.math.isFinite(raw_prob)) return 0.0;
        const p_bounded = std.math.clamp(raw_prob, 0.0, 1.0);
        if (!self.fitted) return p_bounded;
        const pos_idx = @min(pos, max_pos - 1);
        const x_logit = logitF64(@floatCast(clampProb(p_bounded)));
        const eta = @as(f64, @floatCast(self.slope)) * x_logit + @as(f64, @floatCast(self.bias[pos_idx]));
        return @floatCast(sigmoidF64(eta));
    }
};

/// Single-mode (greedy or sampled) rolling calibration history with deterministic
/// fixed-order L2-regularized Newton/IRLS fitting.
pub const CalibStream = struct {
    labels: [history_cap]ObservedLabel = @splat(.{}),
    head: usize = 0,
    len: usize = 0,
    total_cycles: u64 = 0,
    cycles_since_refit: u32 = 0,
    refit_count: u32 = 0,
    params: CalibParams = .{},

    pub fn reset(self: *CalibStream) void {
        self.* = .{};
    }

    /// Records ONLY observed eligible positions `0 .. min(accepted_drafts, raw_probs.len - 1)`:
    /// - `i < accepted_drafts` -> `accepted = true`
    /// - `i == accepted_drafts` (if `< raw_probs.len`) -> `accepted = false`
    /// - `i > accepted_drafts` -> NEVER recorded (unobserved descendants below a rejected parent).
    /// Returns the number of labels inserted into the circular buffer.
    pub fn recordOutcome(self: *CalibStream, raw_probs: []const f32, accepted_drafts: usize) usize {
        if (raw_probs.len == 0) return 0;
        const last_eligible = @min(@min(accepted_drafts, raw_probs.len - 1), max_pos - 1);
        var added: usize = 0;
        var p_idx: usize = 0;
        while (p_idx <= last_eligible) : (p_idx += 1) {
            const rp = raw_probs[p_idx];
            if (!std.math.isFinite(rp)) continue;
            const pc = clampProb(rp);
            self.labels[self.head] = .{
                .raw_logit = @floatCast(logitF64(@floatCast(pc))),
                .pos = @intCast(p_idx),
                .accepted = if (p_idx < accepted_drafts) 1 else 0,
            };
            self.head = (self.head + 1) % history_cap;
            if (self.len < history_cap) self.len += 1;
            added += 1;
        }

        if (added > 0) {
            self.total_cycles +|= 1;
            self.cycles_since_refit +|= 1;
            if (self.cycles_since_refit >= refit_interval and self.len >= min_fit_labels) {
                self.refit();
                self.cycles_since_refit = 0;
            }
        }
        return added;
    }

    /// Deterministic fixed-order L2-regularized Newton/IRLS (`irls_iters = 4`, `lambda = 1.0`).
    /// Solves the exact arrowhead Hessian `(slope, bias[0..15])` via Schur complement in `f64`
    /// iterating chronologically from oldest to newest observed label.
    pub fn refit(self: *CalibStream) void {
        if (self.len < min_fit_labels) return;
        const n_obs = self.len;
        const start = if (n_obs < history_cap) 0 else self.head;

        var s_cur: f64 = 1.0;
        var b_cur: [max_pos]f64 = @splat(0.0);

        var iter: usize = 0;
        while (iter < irls_iters) : (iter += 1) {
            var g_s: f64 = irls_lambda * (s_cur - 1.0);
            var h_ss: f64 = irls_lambda;
            var g_b: [max_pos]f64 = @splat(0.0);
            var h_sb: [max_pos]f64 = @splat(0.0);
            var h_bb: [max_pos]f64 = @splat(irls_lambda);

            for (0..max_pos) |pi| {
                g_b[pi] = irls_lambda * b_cur[pi];
            }

            var k_obs: usize = 0;
            while (k_obs < n_obs) : (k_obs += 1) {
                const slot = (start + k_obs) % history_cap;
                const lbl = self.labels[slot];
                const p_i: usize = @min(@as(usize, lbl.pos), max_pos - 1);
                const x_val: f64 = @floatCast(lbl.raw_logit);
                const y_val: f64 = if (lbl.accepted != 0) 1.0 else 0.0;
                const eta = s_cur * x_val + b_cur[p_i];
                const p_hat = sigmoidF64(eta);
                const resid = p_hat - y_val;
                const wt = p_hat * (1.0 - p_hat);

                g_s += resid * x_val;
                h_ss += wt * x_val * x_val;
                g_b[p_i] += resid;
                h_sb[p_i] += wt * x_val;
                h_bb[p_i] += wt;
            }

            // Exact Schur complement of the arrowhead Hessian: guaranteed >= lambda > 0.
            var schur: f64 = h_ss;
            var rhs_s: f64 = -g_s;
            for (0..max_pos) |pi| {
                const inv_hbb = 1.0 / h_bb[pi];
                schur -= (h_sb[pi] * h_sb[pi]) * inv_hbb;
                rhs_s += (h_sb[pi] * g_b[pi]) * inv_hbb;
            }

            if (!std.math.isFinite(schur) or schur < 1e-6 or !std.math.isFinite(rhs_s)) break;
            const delta_s = std.math.clamp(rhs_s / schur, -1.5, 1.5);
            if (!std.math.isFinite(delta_s)) break;

            const next_s = std.math.clamp(s_cur + delta_s, @as(f64, min_slope), @as(f64, max_slope));
            if (!std.math.isFinite(next_s)) break;
            const eff_delta_s = next_s - s_cur;

            var next_b: [max_pos]f64 = b_cur;
            var all_ok = true;
            for (0..max_pos) |pi| {
                const raw_db = (-g_b[pi] - h_sb[pi] * eff_delta_s) / h_bb[pi];
                if (!std.math.isFinite(raw_db)) {
                    all_ok = false;
                    break;
                }
                const delta_b = std.math.clamp(raw_db, -2.0, 2.0);
                next_b[pi] = std.math.clamp(b_cur[pi] + delta_b, @as(f64, min_bias), @as(f64, max_bias));
            }
            if (!all_ok) break;

            s_cur = next_s;
            b_cur = next_b;
        }

        if (!std.math.isFinite(s_cur)) return;
        for (0..max_pos) |pi| {
            if (!std.math.isFinite(b_cur[pi])) return;
        }

        self.params.slope = @floatCast(s_cur);
        for (0..max_pos) |pi| {
            self.params.bias[pi] = @floatCast(b_cur[pi]);
        }
        self.params.fitted = true;
        self.refit_count +|= 1;
    }
};

/// Online draft-acceptance calibrator maintaining separate rolling 4,096-label
/// circular histories for greedy and sampled verification streams.
pub const VerifyBudget = struct {
    greedy: CalibStream = .{},
    sampled: CalibStream = .{},
    slot_cycles: u32 = 0,
    slot_accepted_ewma: f32 = 0.0,

    pub fn init() VerifyBudget {
        return .{};
    }

    /// Resets lightweight per-slot state on request/slot reuse while preserving
    /// model-level global calibration histories.
    pub fn resetSlot(self: *VerifyBudget) void {
        self.slot_cycles = 0;
        self.slot_accepted_ewma = 0.0;
    }

    /// Resets all greedy, sampled, and per-slot state back to cold-start priors.
    pub fn resetAll(self: *VerifyBudget) void {
        self.* = .{};
    }

    pub fn streamConst(self: *const VerifyBudget, is_sampled: bool) *const CalibStream {
        return if (is_sampled) &self.sampled else &self.greedy;
    }

    pub fn streamMut(self: *VerifyBudget, is_sampled: bool) *CalibStream {
        return if (is_sampled) &self.sampled else &self.greedy;
    }

    pub fn isFitted(self: *const VerifyBudget, is_sampled: bool) bool {
        return self.streamConst(is_sampled).params.fitted;
    }

    pub fn paramsFor(self: *const VerifyBudget, is_sampled: bool) CalibParams {
        return self.streamConst(is_sampled).params;
    }

    /// Records observed eligible labels for one verification cycle and updates slot EWMA.
    pub fn recordOutcome(self: *VerifyBudget, raw_probs: []const f32, accepted_drafts: usize, is_sampled: bool) usize {
        const added = self.streamMut(is_sampled).recordOutcome(raw_probs, accepted_drafts);
        if (added > 0) {
            const acc_f: f32 = @floatFromInt(@min(accepted_drafts, raw_probs.len));
            self.slot_cycles +|= 1;
            if (self.slot_cycles == 1) {
                self.slot_accepted_ewma = acc_f;
            } else {
                self.slot_accepted_ewma = 0.75 * self.slot_accepted_ewma + 0.25 * acc_f;
            }
        }
        return added;
    }

    /// Calibrated acceptance probability for draft position `pos` given drafter `raw_prob`.
    /// Smoothly falls back to `raw_prob` when cold (`< min_fit_labels` or before first refit).
    pub fn calibratedProb(self: *const VerifyBudget, pos: usize, raw_prob: f32, is_sampled: bool) f32 {
        return self.streamConst(is_sampled).params.calibratedProb(pos, raw_prob);
    }

    /// Expected committed tokens for a linear draft chain of physical width `width`
    /// (anchor token + `width - 1` draft positions), multiplying conditional reach along the path.
    pub fn expectedCommittedTokens(
        self: *const VerifyBudget,
        raw_probs: []const f32,
        width: u8,
        is_sampled: bool,
    ) f32 {
        if (width == 0) return 0.0;
        var expected: f64 = 1.0; // Mandatory emitted token from anchor verification.
        var reach: f64 = 1.0;
        const n_drafts = @min(@as(usize, width - 1), raw_probs.len);
        var d_idx: usize = 0;
        while (d_idx < n_drafts) : (d_idx += 1) {
            const p_cal: f64 = @floatCast(self.calibratedProb(d_idx, raw_probs[d_idx], is_sampled));
            reach *= p_cal;
            expected += reach;
        }
        return @floatCast(expected);
    }
};

pub const StepCostEntry = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    physical_w: u8 = 0,
    warmup_seen: u32 = 0,
    trusted_count: u32 = 0,
    rejected_spikes: u32 = 0,
    ewma_ms: f32 = 0.0,
    min_ms: f32 = 0.0,
    last_seen_seq: u64 = 0,

    pub fn isTrusted(self: *const StepCostEntry) bool {
        return self.occupied and self.trusted_count >= step_cost_min_trusted and self.ewma_ms > 0.0;
    }
};

/// Fixed-capacity measured step-latency table keyed by exact `(active_lanes, physical_w)`.
/// Never conflates distinct lane counts (e.g. `B=16` vs `B=24`). Rejects the first 2
/// warm-up/compile samples per exact shape plus any post-trust spike `> 2.5 * ewma_ms`.
pub const StepCosts = struct {
    entries: [step_cost_table_cap]StepCostEntry = @splat(.{}),
    seq: u64 = 0,

    pub fn init() StepCosts {
        return .{};
    }

    pub fn reset(self: *StepCosts) void {
        self.* = .{};
    }

    pub fn entryFor(self: *const StepCosts, active_lanes: u16, physical_w: u8) ?*const StepCostEntry {
        for (&self.entries) |*ent| {
            if (ent.occupied and ent.active_lanes == active_lanes and ent.physical_w == physical_w) {
                return ent;
            }
        }
        return null;
    }

    fn getOrCreateEntry(self: *StepCosts, active_lanes: u16, physical_w: u8) *StepCostEntry {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.entries, 0..) |*ent, idx| {
            if (ent.occupied) {
                if (ent.active_lanes == active_lanes and ent.physical_w == physical_w) {
                    return ent;
                }
                if (ent.last_seen_seq < oldest_seq) {
                    oldest_seq = ent.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.entries[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .physical_w = physical_w,
        };
        return &self.entries[dst_idx];
    }

    pub fn hasTrusted(self: *const StepCosts, active_lanes: u16, physical_w: u8) bool {
        const ent = self.entryFor(active_lanes, physical_w) orelse return false;
        return ent.isTrusted();
    }

    pub fn hasAnyTrustedForLanes(self: *const StepCosts, active_lanes: u16) bool {
        for (&self.entries) |*ent| {
            if (ent.isTrusted() and ent.active_lanes == active_lanes) return true;
        }
        return false;
    }

    /// Observes a round latency sample for exact `(active_lanes, physical_w)`.
    /// Returns `true` iff the sample was accepted (not invalid, not compiled/repacked,
    /// not one of the first 2 warm-up samples, and not a `> 2.5 * ewma_ms` spike once trusted).
    pub fn observe(
        self: *StepCosts,
        active_lanes: u16,
        physical_w: u8,
        round_ms: f32,
        compiled_or_repacked: bool,
    ) bool {
        if (active_lanes == 0 or physical_w == 0 or !std.math.isFinite(round_ms) or round_ms <= 0.0) {
            return false;
        }

        const ent = self.getOrCreateEntry(active_lanes, physical_w);
        self.seq +|= 1;
        ent.last_seen_seq = self.seq;

        if (compiled_or_repacked) {
            ent.rejected_spikes +|= 1;
            return false;
        }

        // First 2 samples of any exact shape are flagged warm-up to absorb cold PSO compile spikes.
        if (ent.warmup_seen < step_cost_warmup_samples) {
            ent.warmup_seen += 1;
            return false;
        }

        if (ent.trusted_count >= step_cost_min_trusted and round_ms > step_cost_spike_ratio * ent.ewma_ms) {
            ent.rejected_spikes +|= 1;
            return false;
        }

        if (ent.trusted_count == 0) {
            ent.ewma_ms = round_ms;
            ent.min_ms = round_ms;
            ent.trusted_count = 1;
        } else if (ent.trusted_count < step_cost_min_trusted) {
            const next_n: u32 = ent.trusted_count + 1;
            const n_f: f32 = @floatFromInt(next_n);
            ent.ewma_ms += (round_ms - ent.ewma_ms) / n_f;
            ent.min_ms = @min(ent.min_ms, round_ms);
            ent.trusted_count = next_n;
        } else {
            ent.ewma_ms = (1.0 - step_cost_ewma_alpha) * ent.ewma_ms + step_cost_ewma_alpha * round_ms;
            ent.min_ms = @min(ent.min_ms, round_ms);
            ent.trusted_count +|= 1;
        }
        return true;
    }

    /// Predicts step latency in ms for exact `(active_lanes, physical_w)`:
    /// 1. Exact measured EWMA when `>= 3` trusted samples exist for `(active_lanes, physical_w)`.
    /// 2. Monotone linear interpolation between nearest trusted widths for the same `active_lanes`
    ///    (or monotone extrapolation from the nearest trusted width when one-sided).
    /// 3. Fallback `fallback_base_ms + fallback_step_ms * (w - 1)` when `active_lanes` has no trusted samples.
    pub fn predictMs(
        self: *const StepCosts,
        active_lanes: u16,
        physical_w: u8,
        fallback_base_ms: f32,
        fallback_step_ms: f32,
    ) f32 {
        const safe_base: f32 = if (std.math.isFinite(fallback_base_ms) and fallback_base_ms > 0.0) fallback_base_ms else 1.0;
        const safe_step: f32 = if (std.math.isFinite(fallback_step_ms) and fallback_step_ms >= 0.0) fallback_step_ms else 0.0;
        const w_eff: u8 = @max(physical_w, 1);

        if (self.entryFor(active_lanes, w_eff)) |exact| {
            if (exact.isTrusted()) return exact.ewma_ms;
        }

        // Find nearest trusted lower (`lo1`, `lo2`) and higher (`hi1`, `hi2`) widths for the SAME `active_lanes`.
        var has_lo1 = false;
        var lo1_w: u8 = 0;
        var lo1_ms: f32 = 0.0;
        var has_lo2 = false;
        var lo2_w: u8 = 0;
        var lo2_ms: f32 = 0.0;

        var has_hi1 = false;
        var hi1_w: u8 = 255;
        var hi1_ms: f32 = 0.0;
        var has_hi2 = false;
        var hi2_w: u8 = 255;
        var hi2_ms: f32 = 0.0;

        for (&self.entries) |*ent| {
            if (!ent.isTrusted() or ent.active_lanes != active_lanes) continue;
            if (ent.physical_w < w_eff) {
                if (!has_lo1 or ent.physical_w > lo1_w) {
                    if (has_lo1) {
                        has_lo2 = true;
                        lo2_w = lo1_w;
                        lo2_ms = lo1_ms;
                    }
                    has_lo1 = true;
                    lo1_w = ent.physical_w;
                    lo1_ms = ent.ewma_ms;
                } else if (!has_lo2 or ent.physical_w > lo2_w) {
                    has_lo2 = true;
                    lo2_w = ent.physical_w;
                    lo2_ms = ent.ewma_ms;
                }
            } else if (ent.physical_w > w_eff) {
                if (!has_hi1 or ent.physical_w < hi1_w) {
                    if (has_hi1) {
                        has_hi2 = true;
                        hi2_w = hi1_w;
                        hi2_ms = hi1_ms;
                    }
                    has_hi1 = true;
                    hi1_w = ent.physical_w;
                    hi1_ms = ent.ewma_ms;
                } else if (!has_hi2 or ent.physical_w < hi2_w) {
                    has_hi2 = true;
                    hi2_w = ent.physical_w;
                    hi2_ms = ent.ewma_ms;
                }
            }
        }

        if (has_lo1 and has_hi1) {
            const hi_mono = @max(hi1_ms, lo1_ms);
            const frac: f32 = @as(f32, @floatFromInt(w_eff - lo1_w)) / @as(f32, @floatFromInt(hi1_w - lo1_w));
            return lo1_ms + frac * (hi_mono - lo1_ms);
        }

        if (has_lo1) {
            const slope_ms: f32 = if (has_lo2 and lo1_w > lo2_w)
                @max(@as(f32, 0.0), (lo1_ms - lo2_ms) / @as(f32, @floatFromInt(lo1_w - lo2_w)))
            else
                safe_step;
            return lo1_ms + slope_ms * @as(f32, @floatFromInt(w_eff - lo1_w));
        }

        if (has_hi1) {
            const slope_ms: f32 = if (has_hi2 and hi2_w > hi1_w)
                @max(@as(f32, 0.0), (hi2_ms - hi1_ms) / @as(f32, @floatFromInt(hi2_w - hi1_w)))
            else
                safe_step;
            const dec = slope_ms * @as(f32, @floatFromInt(hi1_w - w_eff));
            return @max(hi1_ms - dec, 0.1 * hi1_ms);
        }

        return safe_base + safe_step * @as(f32, @floatFromInt(w_eff - 1));
    }
};

pub const AdaptiveWidthResult = struct {
    chosen_w: u8,
    best_w: u8,
    best_score: f32,
    current_score: f32,
    used_cold_fallback: bool,
    switched: bool,
};

/// Evaluates `score(w) = E[committed_tokens(w)] / predictMs(lanes, w)` across all legal
/// `w in [min_w, max_w]` with 5% hysteresis against `current_w` and cold-start preservation.
pub const AdaptiveWidthPlan = struct {
    fallback_base_ms: f32 = 9.0,
    fallback_step_ms: f32 = 1.4,
    hysteresis: f32 = default_hysteresis_margin,

    pub fn select(
        self: AdaptiveWidthPlan,
        lanes: u16,
        min_w: u8,
        max_w: u8,
        current_w: u8,
        raw_probs: []const f32,
        is_sampled: bool,
        budget: *const VerifyBudget,
        costs: *const StepCosts,
    ) AdaptiveWidthResult {
        const lo: u8 = @max(min_w, 1);
        const hi: u8 = @max(max_w, lo);
        const cur_clamped: u8 = if (current_w >= lo and current_w <= hi) current_w else lo;

        const is_warm = budget.isFitted(is_sampled) or costs.hasAnyTrustedForLanes(lanes);
        if (!is_warm) {
            const cur_ev = budget.expectedCommittedTokens(raw_probs, cur_clamped, is_sampled);
            const cur_ms = costs.predictMs(lanes, cur_clamped, self.fallback_base_ms, self.fallback_step_ms);
            const cur_sc: f32 = if (cur_ms > 0.0 and std.math.isFinite(cur_ms)) cur_ev / cur_ms else 0.0;
            return .{
                .chosen_w = cur_clamped,
                .best_w = cur_clamped,
                .best_score = cur_sc,
                .current_score = cur_sc,
                .used_cold_fallback = true,
                .switched = false,
            };
        }

        var best_w: u8 = lo;
        var best_score: f32 = -1.0;
        var current_score: f32 = 0.0;

        var cand_w: u8 = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            const ev_toks = budget.expectedCommittedTokens(raw_probs, cand_w, is_sampled);
            const pred_ms = costs.predictMs(lanes, cand_w, self.fallback_base_ms, self.fallback_step_ms);
            const sc: f32 = if (pred_ms > 0.0 and std.math.isFinite(pred_ms)) ev_toks / pred_ms else 0.0;
            if (cand_w == cur_clamped) current_score = sc;
            if (sc > best_score) {
                best_score = sc;
                best_w = cand_w;
            }
            if (cand_w == 255) break;
        }

        var chosen_w: u8 = best_w;
        if (current_w >= lo and current_w <= hi and best_w != cur_clamped) {
            if (best_score <= current_score * (1.0 + self.hysteresis)) {
                chosen_w = cur_clamped;
            }
        }

        return .{
            .chosen_w = chosen_w,
            .best_w = best_w,
            .best_score = best_score,
            .current_score = current_score,
            .used_cold_fallback = false,
            .switched = (chosen_w != cur_clamped),
        };
    }
};

// ---------------------------------------------------------------------------
// Pure-Zig MLX-free unit tests (matched by `mlx-free-test` filter "mtp:")
// ---------------------------------------------------------------------------

test "mtp: splash_budget observed-label eligibility never records descendants below rejected parent" {
    var vb = VerifyBudget.init();
    const raw = [_]f32{ 0.90, 0.80, 0.70, 0.60 };

    // Reject at pos 1 (`accepted_drafts = 1`): must record pos 0 = true, pos 1 = false, NEVER pos 2 or 3.
    const n1 = vb.recordOutcome(&raw, 1, false);
    try std.testing.expectEqual(@as(usize, 2), n1);
    try std.testing.expectEqual(@as(usize, 2), vb.greedy.len);
    try std.testing.expectEqual(@as(u8, 0), vb.greedy.labels[0].pos);
    try std.testing.expectEqual(@as(u8, 1), vb.greedy.labels[0].accepted);
    try std.testing.expectEqual(@as(u8, 1), vb.greedy.labels[1].pos);
    try std.testing.expectEqual(@as(u8, 0), vb.greedy.labels[1].accepted);
    try std.testing.expectEqual(@as(usize, 0), vb.sampled.len);

    // Reject at pos 0 (`accepted_drafts = 0`): must record ONLY pos 0 = false.
    const n0 = vb.recordOutcome(&raw, 0, false);
    try std.testing.expectEqual(@as(usize, 1), n0);
    try std.testing.expectEqual(@as(usize, 3), vb.greedy.len);
    try std.testing.expectEqual(@as(u8, 0), vb.greedy.labels[2].pos);
    try std.testing.expectEqual(@as(u8, 0), vb.greedy.labels[2].accepted);

    // Accept all 4 (`accepted_drafts = 4`): must record pos 0..3 all = true into sampled stream only.
    const n_all = vb.recordOutcome(&raw, 4, true);
    try std.testing.expectEqual(@as(usize, 4), n_all);
    try std.testing.expectEqual(@as(usize, 4), vb.sampled.len);
    try std.testing.expectEqual(@as(usize, 3), vb.greedy.len);
    for (0..4) |idx| {
        try std.testing.expectEqual(@as(u8, @intCast(idx)), vb.sampled.labels[idx].pos);
        try std.testing.expectEqual(@as(u8, 1), vb.sampled.labels[idx].accepted);
    }

    // Cold-start fallback returns raw probability prior cleanly.
    try std.testing.expect(!vb.isFitted(false));
    try std.testing.expectApproxEqAbs(@as(f32, 0.77), vb.calibratedProb(0, 0.77, false), 1e-6);

    // resetSlot clears slot stats while keeping global history; resetAll clears everything.
    try std.testing.expect(vb.slot_cycles > 0);
    vb.resetSlot();
    try std.testing.expectEqual(@as(u32, 0), vb.slot_cycles);
    try std.testing.expectEqual(@as(usize, 3), vb.greedy.len);
    vb.resetAll();
    try std.testing.expectEqual(@as(usize, 0), vb.greedy.len);
    try std.testing.expectEqual(@as(usize, 0), vb.sampled.len);
}

test "mtp: splash_budget online IRLS calibration converges on overconfident and underconfident streams deterministically" {
    var vb_a = VerifyBudget.init();
    var vb_b = VerifyBudget.init();

    // 1. Greedy stream: strongly overconfident drafter (`raw_p = 0.85` at pos 0, true acceptance ~35%).
    // Deterministic pattern: 7 of every 20 cycles accept pos 0 (35%), 0 accept pos 1.
    const raw_over = [_]f32{ 0.85, 0.80 };
    for (0..128) |cyc| {
        const acc: usize = if ((cyc % 20) < 7) 1 else 0;
        _ = vb_a.recordOutcome(&raw_over, acc, false);
        _ = vb_b.recordOutcome(&raw_over, acc, false);
    }

    try std.testing.expect(vb_a.isFitted(false));
    try std.testing.expect(!vb_a.isFitted(true)); // Sampled stream remains completely isolated.
    try std.testing.expectEqual(@as(u32, 2), vb_a.greedy.refit_count);

    const cal_over_p0 = vb_a.calibratedProb(0, 0.85, false);
    try std.testing.expect(std.math.isFinite(cal_over_p0));
    // True rate is 0.35 (well below overconfident raw 0.85).
    try std.testing.expect(cal_over_p0 > 0.25 and cal_over_p0 < 0.45);
    // Pos 1 was always rejected whenever reached -> calibrated prob must drop well below 0.20.
    const cal_over_p1 = vb_a.calibratedProb(1, 0.80, false);
    try std.testing.expect(cal_over_p1 < 0.20);

    // 2. Sampled stream: strongly underconfident drafter (`raw_p = 0.30` at pos 0, true acceptance 80%).
    const raw_under = [_]f32{0.30};
    for (0..128) |cyc| {
        const acc: usize = if ((cyc % 5) < 4) 1 else 0;
        _ = vb_a.recordOutcome(&raw_under, acc, true);
        _ = vb_b.recordOutcome(&raw_under, acc, true);
    }

    try std.testing.expect(vb_a.isFitted(true));
    const cal_under_p0 = vb_a.calibratedProb(0, 0.30, true);
    try std.testing.expect(std.math.isFinite(cal_under_p0));
    // True rate is 0.80 (well above underconfident raw 0.30).
    try std.testing.expect(cal_under_p0 > 0.70 and cal_under_p0 < 0.90);

    // 3. 100% bit-for-bit deterministic repeat between independent instances.
    try std.testing.expectEqual(@as(u32, @bitCast(vb_a.greedy.params.slope)), @as(u32, @bitCast(vb_b.greedy.params.slope)));
    try std.testing.expectEqual(@as(u32, @bitCast(vb_a.sampled.params.slope)), @as(u32, @bitCast(vb_b.sampled.params.slope)));
    for (0..max_pos) |pi| {
        try std.testing.expectEqual(
            @as(u32, @bitCast(vb_a.greedy.params.bias[pi])),
            @as(u32, @bitCast(vb_b.greedy.params.bias[pi])),
        );
        try std.testing.expectEqual(
            @as(u32, @bitCast(vb_a.sampled.params.bias[pi])),
            @as(u32, @bitCast(vb_b.sampled.params.bias[pi])),
        );
    }

    // 4. Non-finite inputs never produce NaN/Inf.
    const nan_f32 = std.math.nan(f32);
    try std.testing.expectEqual(@as(f32, 0.0), vb_a.calibratedProb(0, nan_f32, false));
    try std.testing.expect(std.math.isFinite(vb_a.calibratedProb(0, 0.0, false)));
    try std.testing.expect(std.math.isFinite(vb_a.calibratedProb(0, 1.0, false)));
}

test "mtp: splash_budget StepCosts exact (lanes, w) isolation, spike rejection, and monotone interpolation" {
    var sc = StepCosts.init();

    // First 2 samples for (16, 2) are warm-up / compile spikes and must be rejected.
    try std.testing.expect(!sc.observe(16, 2, 950.0, false));
    try std.testing.expect(!sc.observe(16, 2, 620.0, false));
    try std.testing.expect(!sc.hasTrusted(16, 2));

    // Next 3 clean samples establish trust for (16, 2) at 40.0 ms.
    try std.testing.expect(sc.observe(16, 2, 40.0, false));
    try std.testing.expect(sc.observe(16, 2, 40.0, false));
    try std.testing.expect(sc.observe(16, 2, 40.0, false));
    try std.testing.expect(sc.hasTrusted(16, 2));
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), sc.predictMs(16, 2, 10.0, 2.0), 1e-4);

    // Explicit compiled_or_repacked spike is always rejected.
    try std.testing.expect(!sc.observe(16, 2, 12.0, true));
    // Post-trust spike > 2.5 * ewma (2.5 * 40 = 100ms) is rejected.
    try std.testing.expect(!sc.observe(16, 2, 150.0, false));
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), sc.predictMs(16, 2, 10.0, 2.0), 1e-4);

    // Warm up (16, 4) at 46.0 ms.
    _ = sc.observe(16, 4, 800.0, false);
    _ = sc.observe(16, 4, 500.0, false);
    for (0..3) |_| {
        try std.testing.expect(sc.observe(16, 4, 46.0, false));
    }
    try std.testing.expectApproxEqAbs(@as(f32, 46.0), sc.predictMs(16, 4, 10.0, 2.0), 1e-4);

    // Monotone linear interpolation for (16, 3): exact midpoint 43.0 ms between (16, 2)=40 and (16, 4)=46.
    try std.testing.expectApproxEqAbs(@as(f32, 43.0), sc.predictMs(16, 3, 10.0, 2.0), 1e-4);

    // Exact (lanes, w) isolation: B=24 must NOT be polluted by warm B=16 samples!
    try std.testing.expect(!sc.hasAnyTrustedForLanes(24));
    // Falls back strictly to fallback_base + fallback_step * (4 - 1) = 10 + 2 * 3 = 16.0 ms.
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), sc.predictMs(24, 4, 10.0, 2.0), 1e-4);

    // Monotonicity guard: even if measured w=6 is slightly lower than w=4 due to noise,
    // interpolated w=5 must remain >= w=4's latency.
    _ = sc.observe(16, 6, 44.0, false);
    _ = sc.observe(16, 6, 44.0, false);
    for (0..3) |_| _ = sc.observe(16, 6, 44.0, false);
    const pred_w5 = sc.predictMs(16, 5, 10.0, 2.0);
    try std.testing.expect(pred_w5 >= 46.0);
}

test "mtp: splash_budget AdaptiveWidthPlan brute-force optimality, 5 percent hysteresis, and cold fallback" {
    var vb = VerifyBudget.init();
    var sc = StepCosts.init();
    const plan = AdaptiveWidthPlan{ .fallback_base_ms = 9.0, .fallback_step_ms = 1.4 };
    const probs = [_]f32{ 0.90, 0.85, 0.80, 0.30, 0.20 };

    // 1. Cold-start fallback preserves current_w cleanly.
    const cold = plan.select(16, 1, 6, 3, &probs, false, &vb, &sc);
    try std.testing.expect(cold.used_cold_fallback);
    try std.testing.expectEqual(@as(u8, 3), cold.chosen_w);
    try std.testing.expect(!cold.switched);

    // 2. Warm StepCosts across W=1..6 for lanes=16 where W=4 clearly wins on E[tok]/ms.
    const lat = [_]f32{ 33.0, 38.0, 41.0, 44.0, 56.0, 70.0 };
    for (lat, 0..) |ms, i| {
        const w_u8: u8 = @intCast(i + 1);
        _ = sc.observe(16, w_u8, 500.0, false);
        _ = sc.observe(16, w_u8, 400.0, false);
        for (0..3) |_| _ = sc.observe(16, w_u8, ms, false);
    }

    // Brute-force optimal check over W in 1..6.
    var bf_best_w: u8 = 1;
    var bf_best_sc: f32 = -1.0;
    var cand: u8 = 1;
    while (cand <= 6) : (cand += 1) {
        const score = vb.expectedCommittedTokens(&probs, cand, false) / sc.predictMs(16, cand, 9.0, 1.4);
        if (score > bf_best_sc) {
            bf_best_sc = score;
            bf_best_w = cand;
        }
    }

    const res_from_w1 = plan.select(16, 1, 6, 1, &probs, false, &vb, &sc);
    try std.testing.expect(!res_from_w1.used_cold_fallback);
    try std.testing.expectEqual(bf_best_w, res_from_w1.best_w);
    try std.testing.expectEqual(bf_best_w, res_from_w1.chosen_w);
    try std.testing.expect(res_from_w1.switched);

    // 3. 5% hysteresis test: craft W=2 and W=3 where W=3 beats W=2 by only +3%.
    var sc_hyst = StepCosts.init();
    const probs_hyst = [_]f32{ 0.60, 0.50 }; // E[tok]: W=1 -> 1.0, W=2 -> 1.60, W=3 -> 1.90
    // W=2: 1.60 / 40.0 = 0.04000; W=3: 1.90 / 46.1165 = 0.04120 (+3.0% over W=2 -> inside 5% margin)
    const hyst_pairs = [_]struct { w: u8, ms: f32 }{
        .{ .w = 1, .ms = 35.0 },
        .{ .w = 2, .ms = 40.0 },
        .{ .w = 3, .ms = 46.1165 },
    };
    for (hyst_pairs) |hp| {
        _ = sc_hyst.observe(8, hp.w, 100.0, false);
        _ = sc_hyst.observe(8, hp.w, 100.0, false);
        for (0..3) |_| _ = sc_hyst.observe(8, hp.w, hp.ms, false);
    }
    const hold = plan.select(8, 1, 3, 2, &probs_hyst, false, &vb, &sc_hyst);
    try std.testing.expectEqual(@as(u8, 3), hold.best_w);
    try std.testing.expectEqual(@as(u8, 2), hold.chosen_w); // Held by 5% hysteresis!
    try std.testing.expect(!hold.switched);

    // Make W=3 clearly faster (+12% over W=2): must switch cleanly from W=2 to W=3.
    var sc_sw = StepCosts.init();
    const sw_pairs = [_]struct { w: u8, ms: f32 }{
        .{ .w = 1, .ms = 35.0 },
        .{ .w = 2, .ms = 40.0 },
        .{ .w = 3, .ms = 42.0 }, // 1.90 / 42.0 = 0.04524 (+13.1% over W=2)
    };
    for (sw_pairs) |sp| {
        _ = sc_sw.observe(8, sp.w, 100.0, false);
        _ = sc_sw.observe(8, sp.w, 100.0, false);
        for (0..3) |_| _ = sc_sw.observe(8, sp.w, sp.ms, false);
    }
    const switched = plan.select(8, 1, 3, 2, &probs_hyst, false, &vb, &sc_sw);
    try std.testing.expectEqual(@as(u8, 3), switched.chosen_w);
    try std.testing.expect(switched.switched);
}
