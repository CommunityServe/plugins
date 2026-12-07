//! Cut from mlx-serve src/plugins/deepseek_v4/deepseek_v4.zig by scripts/sync_ds41.py: only what the runner names.

const std = @import("std");
const log = @import("mlx_serve").log;

pub const DsparkDraft = struct {
    ids: []u32, // [block+1]; ids[0] = the trunk token that seeded the draft
    /// Drafts actually SUBMITTED for verification: `ids[1..len+1]`. Below
    /// `block` when the confidence gate truncated the block (0 = draft
    /// nothing, i.e. this round verifies the trunk token alone).
    len: usize,
    logits: []f32, // [block * vocab] Markov-biased logits (row-major; live rows only)
    confidence: []f32, // [block] logits; positions past `len` are unevaluated
    /// Sequential Markov-loop time (ns) — 0 unless profiling is armed.
    markov_ns: u64 = 0,

    pub fn deinit(self: *DsparkDraft, alloc: std.mem.Allocator) void {
        alloc.free(self.ids);
        alloc.free(self.logits);
        alloc.free(self.confidence);
    }
};

/// One round's measured phases (ns) plus what it bought.
pub const DsparkPhases = struct {
    draft_ns: u64 = 0,
    /// Of `draft_ns`: the sequential Markov bigram loop (B host syncs).
    markov_ns: u64 = 0,
    snapshot_ns: u64 = 0,
    verify_ns: u64 = 0,
    /// Of `verify_ns`: the vocab head over all B+1 rows (the M=B+1 lane).
    verify_head_ns: u64 = 0,
    /// Of `verify_ns`: blocking per-layer compressor-input reads.
    verify_comp_sync_ns: u64 = 0,
    /// Restore + re-extend of the accepted prefix (0 on a full accept).
    rollback_ns: u64 = 0,
    accepted: u32 = 0,
    committed: u32 = 0,
    /// Drafts SUBMITTED this round (what the confidence gate let through).
    submitted: u32 = 0,
};

pub const DsparkProfile = struct {
    rounds: u64 = 0,
    draft_ns: u64 = 0,
    markov_ns: u64 = 0,
    snapshot_ns: u64 = 0,
    verify_ns: u64 = 0,
    verify_head_ns: u64 = 0,
    verify_comp_sync_ns: u64 = 0,
    rollback_ns: u64 = 0,
    accepted: u64 = 0,
    committed: u64 = 0,
    submitted: u64 = 0,

    pub fn observe(self: *DsparkProfile, r: DsparkPhases) void {
        self.rounds += 1;
        self.draft_ns += r.draft_ns;
        self.markov_ns += r.markov_ns;
        self.snapshot_ns += r.snapshot_ns;
        self.verify_ns += r.verify_ns;
        self.verify_head_ns += r.verify_head_ns;
        self.verify_comp_sync_ns += r.verify_comp_sync_ns;
        self.rollback_ns += r.rollback_ns;
        self.accepted += r.accepted;
        self.committed += r.committed;
        self.submitted += r.submitted;
    }

    pub const Summary = struct {
        round_ms: f64,
        draft_ms: f64,
        markov_ms: f64,
        snapshot_ms: f64,
        verify_ms: f64,
        verify_head_ms: f64,
        verify_comp_sync_ms: f64,
        rollback_ms: f64,
        accepts_per_round: f64,
        submitted_per_round: f64,
        /// THE arbiter: round cost per COMMITTED token. DSpark pays only
        /// while this sits below the serial step time on the same box.
        ms_per_token: f64,
    };

    pub fn summary(self: *const DsparkProfile) Summary {
        if (self.rounds == 0) return std.mem.zeroes(Summary);
        const r: f64 = @floatFromInt(self.rounds);
        const ms: f64 = @floatFromInt(std.time.ns_per_ms);
        const per = struct {
            fn f(ns: u64, rounds: f64, msn: f64) f64 {
                return @as(f64, @floatFromInt(ns)) / msn / rounds;
            }
        }.f;
        const total_ns = self.draft_ns + self.snapshot_ns + self.verify_ns + self.rollback_ns;
        const committed: f64 = @floatFromInt(self.committed);
        return .{
            .round_ms = per(total_ns, r, ms),
            .draft_ms = per(self.draft_ns, r, ms),
            .markov_ms = per(self.markov_ns, r, ms),
            .snapshot_ms = per(self.snapshot_ns, r, ms),
            .verify_ms = per(self.verify_ns, r, ms),
            .verify_head_ms = per(self.verify_head_ns, r, ms),
            .verify_comp_sync_ms = per(self.verify_comp_sync_ns, r, ms),
            .rollback_ms = per(self.rollback_ns, r, ms),
            .accepts_per_round = @as(f64, @floatFromInt(self.accepted)) / r,
            .submitted_per_round = @as(f64, @floatFromInt(self.submitted)) / r,
            .ms_per_token = if (self.committed == 0) 0 else @as(f64, @floatFromInt(total_ns)) / ms / committed,
        };
    }

    pub fn report(self: *const DsparkProfile) void {
        const s = self.summary();
        log.info(
            "[dspark-prof] rounds={d} sub/round={d:.2} accepts/round={d:.2} round={d:.1}ms (draft {d:.1} [markov {d:.1}] snap {d:.2} verify {d:.1} [head {d:.1} sync {d:.1}] rollback {d:.1}) -> {d:.1} ms/token\n",
            .{ self.rounds, s.submitted_per_round, s.accepts_per_round, s.round_ms, s.draft_ms, s.markov_ms, s.snapshot_ms, s.verify_ms, s.verify_head_ms, s.verify_comp_sync_ms, s.rollback_ms, s.ms_per_token },
        );
    }
};

pub const DsparkRound = struct {
    /// Tokens COMMITTED this round, in order: [t1, accepted drafts…].
    tokens: []u32,
    /// The next round's trunk token — the correction (partial accept) or the
    /// bonus token (full accept), always from the ORIGINAL verify logits at
    /// the acceptance point (the house partial-accept invariant).
    next_token: u32,
    /// Drafted tokens accepted (excludes the always-committed t1).
    accepted: u32,
    /// Measured phases — populated only while `Dsv4Model.ds_prof` is armed
    /// (the draft half is filled in by `dsparkRound`, which owns that call).
    phases: DsparkPhases = .{},

    pub fn deinit(self: *DsparkRound, alloc: std.mem.Allocator) void {
        alloc.free(self.tokens);
    }
};

