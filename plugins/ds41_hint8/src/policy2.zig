//! Cut from mlx-serve src/engines/mlx/spec/dflash/policy2.zig by scripts/sync_ds41.py: only what the runner names.

const std = @import("std");
const policy = @import("mlx_serve").spec.rounds;

pub const MAX_ROWS = policy.MAX_ROWS;

pub const MAX_DRAFTS = policy.MAX_DRAFTS;

pub const Costs = policy.Costs;

pub const Choice = policy.Choice;

/// A DeepSeek-V4.1 round's wall ms by verify rows on an M5 Ultra, in plain steps: `BASE` for a drafted one-row round
/// (the draft forward and the trunk row), `ROW` for each further row; the line through adaptive requests' round ms
/// against their mean verify rows. Under Quicksilver Zero-MLX (`SPEC_SYNC` + `DSPARK_ATTN` + `HINT8_HEAD`), calibrated
/// to `BASE_QS=1.05, ROW_QS=0.16` (eliminates false 1-row backoffs: +1.1..+4.5 tok/s decode, 0-ULP greedy).
/// Overridable via `DS41_HINT8_POLICY_BASE` / `DS41_HINT8_POLICY_ROW` (or legacy `NVFP4_DS41_*`).
const BASE: f32 = 1.379;
const ROW: f32 = 0.225;
const BASE_QS: f32 = 1.05;
const ROW_QS: f32 = 0.16;

fn envFloatPrefixed(comptime suffix: []const u8, fallback: f32) f32 {
    const raw = std.c.getenv("DS41_HINT8_" ++ suffix) orelse std.c.getenv("NVFP4_DS41_" ++ suffix) orelse return fallback;
    const s = std.mem.span(raw);
    if (s.len == 0) return fallback;
    const v = std.fmt.parseFloat(f32, s) catch return fallback;
    return if (std.math.isFinite(v) and v > 0) v else fallback;
}

fn priorMs(plain_ms: f32, rows: usize) f32 {
    const qs = @import("mlx_serve").zeroMlxEnabled();
    const base = envFloatPrefixed("POLICY_BASE", if (qs) BASE_QS else BASE);
    const row = envFloatPrefixed("POLICY_ROW", if (qs) ROW_QS else ROW);
    return plain_ms * (base + row * @as(f32, @floatFromInt(rows -| 1)));
}

/// A drafted round's wall ms by rows: each width's own decayed mean, pulled toward the prior ladder (scaled by what every
/// width measured) by `PRIOR_WEIGHT` pseudo-rounds, so an unvisited width moves with the visited ones.
pub const RoundCost = struct {
    const PRIOR_WEIGHT: f32 = 4;
    const KEEP: f32 = 0.97;

    n: [MAX_ROWS + 1]f32 = @splat(0),
    sum: [MAX_ROWS + 1]f32 = @splat(0),
    scale: f32 = 1,

    pub fn ms(self: *const RoundCost, plain_ms: f32, rows: usize) f32 {
        return (self.sum[rows] + PRIOR_WEIGHT * self.scale * priorMs(plain_ms, rows)) / (self.n[rows] + PRIOR_WEIGHT);
    }

    /// Ms by rows (index = rows, 0 unused); a further row never costs less.
    pub fn costs(self: *const RoundCost, plain_ms: f32) Costs {
        var out: Costs = undefined;
        out[0] = 0;
        for (1..MAX_ROWS + 1) |r| out[r] = @max(if (r > 1) out[r - 1] else 0, self.ms(plain_ms, r));
        return out;
    }

    /// A drafted round of `rows` rows took `took` ms: bounded to a quarter either side of the guess, as `PlainCost`.
    pub fn sample(self: *RoundCost, plain_ms: f32, rows: usize, took: f32) void {
        if (rows < 1 or rows > MAX_ROWS or !std.math.isFinite(took) or took <= 0) return;
        const guess = self.ms(plain_ms, rows);
        const bounded = std.math.clamp(took, guess * 0.8, guess * 1.25);
        self.n[rows] = self.n[rows] * KEEP + 1;
        self.sum[rows] = self.sum[rows] * KEEP + bounded;
        const want = bounded / priorMs(plain_ms, rows);
        self.scale += 0.05 * (std.math.clamp(want, self.scale * 0.8, self.scale * 1.25) - self.scale);
    }
};

/// The request's decode tokens per ms over its drafted rounds and plain ticks, forgetting old rounds. Until it has
/// rounds it answers a prior of `PRIOR_TOKENS` tokens a round at `PRIOR_ROUND` plain steps.
pub const Rate = struct {
    const PRIOR_TOKENS: f32 = 2.6;
    const PRIOR_ROUND: f32 = 1.92;
    const PRIOR_WEIGHT: f32 = 4;
    const KEEP: f32 = 0.97;

    tokens: f32 = 0,
    ms: f32 = 0,

    pub fn perMs(self: *const Rate, plain_ms: f32) f32 {
        return (self.tokens + PRIOR_WEIGHT * PRIOR_TOKENS) / (self.ms + PRIOR_WEIGHT * PRIOR_ROUND * plain_ms);
    }

    pub fn add(self: *Rate, tokens: f32, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.tokens = self.tokens * KEEP + tokens;
        self.ms = self.ms * KEEP + ms;
    }
};

/// Within this share of a round's tokens of the best value, the fewer rows win.
const ROW_TIE: f32 = 0.02;

/// The rows with the best `tokens - rate * ms`, the long-run rate's optimum. `p[k]` is the probability that draft k is
/// accepted given drafts 0..k-1 were; `costs` the round's ms by rows; `rate` tokens per ms.
pub fn chooseRows(p: []const f32, costs: *const Costs, rate: f32) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    tokens[1] = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= if (pk >= 0) @min(pk, 1) else 0; // a NaN is no acceptance
        tokens[k + 2] = tokens[k + 1] + alive;
    }
    var best: usize = 1;
    for (1..n + 2) |r| if (tokens[r] - rate * costs[r] > tokens[best] - rate * costs[best]) {
        best = r;
    };
    const bar = tokens[best] - rate * costs[best] - ROW_TIE * tokens[best];
    for (1..best + 1) |r| if (tokens[r] - rate * costs[r] >= bar) return .{ .rows = @intCast(r), .tokens = tokens[r], .ms = costs[r] };
    return .{ .rows = @intCast(best), .tokens = tokens[best], .ms = costs[best] };
}

/// Acceptance by the DSpark confidence head, `policy.Calibration`'s bins split into the first draft and the rest (a
/// deep draft's misses must not set the first draft's price), each bin drifting back to the head's own estimate
/// by `RELAX` a round, so a bin nothing teaches still recovers.
pub const Calibration = struct {
    const BINS = 12;
    const PER_UNIT: f32 = 4;
    const PRIOR_WEIGHT: f32 = 3;
    const KEEP: f32 = 0.97;
    const RELAX: f32 = 0.995;

    hit: [2][BINS]f32 = @splat(@splat(0)),
    seen: [2][BINS]f32 = @splat(@splat(0)),

    fn bin(conf: f32) usize {
        const axis = -std.math.log10(@max(1 - std.math.clamp(conf, 0, 1), 1e-3));
        return @min(BINS - 1, @as(usize, @intFromFloat(axis * PER_UNIT)));
    }

    fn class(pos: usize) usize {
        return @intFromBool(pos > 0);
    }

    pub fn probability(self: *const Calibration, pos: usize, conf: f32) f32 {
        const c = class(pos);
        const b = bin(conf);
        return (self.hit[c][b] + PRIOR_WEIGHT * std.math.clamp(conf, 0, 1)) / (self.seen[c][b] + PRIOR_WEIGHT);
    }

    pub fn observe(self: *Calibration, pos: usize, conf: f32, accepted: bool) void {
        const c = class(pos);
        const b = bin(conf);
        self.hit[c][b] = self.hit[c][b] * KEEP + @as(f32, if (accepted) 1 else 0);
        self.seen[c][b] = self.seen[c][b] * KEEP + 1;
    }

    /// One round passed.
    pub fn relax(self: *Calibration) void {
        for (&self.hit, &self.seen) |*h, *s| for (h, s) |*hb, *sb| {
            hb.* *= RELAX;
            sb.* *= RELAX;
        };
    }
};

/// Whether this round drafts at all, as `policy.Drafting` (a round whose tokens are worth less than its time in plain
/// steps loses), except that the first drafted round after a skip stretch is judged on its own, not averaged with the
/// stretch's stale estimate, and a losing stretch waits at most `MAX_PERIOD` plain rounds.
pub const Drafting = struct {
    pub const MAX_PERIOD: u32 = 8;
    const ALPHA: f32 = 0.3;
    const STALL: f32 = 2;

    gain: f32 = 0,
    wall: f32 = 0,
    owed: u32 = 0,
    period: u32 = 1,
    skipped: u64 = 0,
    probes: u64 = 0,
    after_skip: bool = false,
    probing: bool = false,

    pub fn shouldDraft(self: *Drafting) bool {
        if (self.owed > 0) {
            self.owed -= 1;
            self.skipped += 1;
            self.after_skip = true;
            return false;
        }
        self.probing = self.after_skip;
        if (self.after_skip) self.probes += 1;
        self.after_skip = false;
        return true;
    }

    /// A drafted round: `gain` = the ms of plain rounds its tokens would have cost, `took` = what it took.
    pub fn record(self: *Drafting, gain: f32, took: f32) void {
        const wall = @min(took, STALL * if (self.wall > 0) self.wall else gain);
        if (self.wall <= 0 or self.probing) {
            self.gain = gain;
            self.wall = wall;
        } else {
            self.gain += ALPHA * (gain - self.gain);
            self.wall += ALPHA * (wall - self.wall);
        }
        self.probing = false;
        if (self.gain >= self.wall) {
            self.owed = 0;
            self.period = @max(1, self.period / 2);
        } else {
            self.owed = self.period;
            self.period = @min(self.period * 2, MAX_PERIOD);
        }
    }
};

/// The policy's state for one request.
pub const Policy = struct {
    cost: RoundCost = .{},
    rate: Rate = .{},
    calib: Calibration = .{},
    drafting: Drafting = .{},
    /// First unverified drafts the next token decided, and how many of those it took: the switch's engagement line.
    free_seen: u64 = 0,
    free_hit: u64 = 0,
    /// Time is the prior ladder in plain steps, never a stopwatch: the widths depend on the drafts and verdicts alone.
    modeled: bool = false,

    /// The unit time is priced in: a plain step under `modeled`, else ms.
    fn unit(self: *const Policy, plain_ms: f32) f32 {
        return if (self.modeled) 1 else plain_ms;
    }

    /// Drafts to verify of `conf_logits` (the confidence head's logits, one per draft).
    pub fn verifyDrafts(self: *const Policy, conf_logits: []const f32, plain_ms: f32) usize {
        var p: [MAX_DRAFTS]f32 = undefined;
        const n = @min(conf_logits.len, p.len);
        for (conf_logits[0..n], p[0..n], 0..) |c, *o, k| o.* = self.calib.probability(k, sigmoid(c));
        const costs = self.cost.costs(self.unit(plain_ms));
        return chooseRows(p[0..n], &costs, self.rate.perMs(self.unit(plain_ms))).rows - 1;
    }

    /// A drafted round verified `verified` of the drafts behind `conf_logits` and kept `accepted`. `next_hit`, when the
    /// round kept every verified draft and the next token decides the first one it did not verify (greedy), says whether
    /// that draft was the next token.
    pub fn learn(self: *Policy, conf_logits: []const f32, verified: usize, accepted: usize, next_hit: ?bool) void {
        self.calib.relax();
        for (conf_logits[0..@min(verified, conf_logits.len)], 0..) |c, k| {
            if (k > accepted) break;
            self.calib.observe(k, sigmoid(c), k < accepted);
        }
        const hit = next_hit orelse return;
        if (accepted != verified or verified >= conf_logits.len) return;
        self.calib.observe(verified, sigmoid(conf_logits[verified]), hit);
        self.free_seen += 1;
        self.free_hit += @intFromBool(hit);
    }

    /// A drafted round of `rows` rows committed `tokens` in `took` ms.
    pub fn roundDone(self: *Policy, plain_ms: f32, rows: usize, tokens: usize, took: f32) void {
        if (self.modeled) {
            const steps = priorMs(1, @min(@max(rows, 1), MAX_ROWS));
            self.rate.add(@floatFromInt(tokens), steps);
            self.drafting.record(@floatFromInt(tokens), steps);
            return;
        }
        if (!std.math.isFinite(took) or took <= 0) return;
        const guess = self.cost.ms(plain_ms, @min(@max(rows, 1), MAX_ROWS));
        self.cost.sample(plain_ms, rows, took);
        self.rate.add(@floatFromInt(tokens), std.math.clamp(took, 0.5 * guess, 2 * guess));
        self.drafting.record(@as(f32, @floatFromInt(tokens)) * plain_ms, took);
    }

    /// A plain tick took `took` ms.
    pub fn plainDone(self: *Policy, plain_ms: f32, took: f32) void {
        self.rate.add(1, if (self.modeled) 1 else std.math.clamp(took, 0.5 * plain_ms, 2 * plain_ms));
    }
};

pub fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

