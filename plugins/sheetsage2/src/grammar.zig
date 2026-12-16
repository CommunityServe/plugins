//! SheetSage2 event grammar state machine, overlap prefix builder, and window stitching
//! (`generation_sheetsage2.py`).

const std = @import("std");
const tok = @import("tokenizer.zig");

const FIELD_TIMESTAMP: i8 = 0;
const FIELD_RHYTHM: i8 = 1;
const FIELD_STRUCTURE: i8 = 2;
const FIELD_KEY: i8 = 3;
const FIELD_CHORD: i8 = 4;
const FIELD_MELODY: i8 = 5;

pub const Incomplete = enum { none, rhythm_after_meter, melody_after_pitch };

/// Deterministic grammar state constraining each BART decoder step over the 31,678-token vocabulary.
pub const PromptGrammarState = struct {
    generated_events: usize = 0,
    in_shift: bool = true,
    shift_run: u32 = 0,
    payload_count: usize = 0,
    last_field_index: i8 = -1,
    incomplete: Incomplete = .none,

    /// Applies the allowed-token mask to `logits[0..VOCAB_SIZE]` in place, returning the argmax token id.
    pub fn argmaxAllowed(self: *const PromptGrammarState, logits: []const f32) u32 {
        var best_id: u32 = tok.EOS_TOKEN;
        var best_val: f32 = -std.math.inf(f32);

        const scan = struct {
            fn range(l: []const f32, lo: u32, hi: u32, bid: *u32, bval: *f32) void {
                var i: u32 = lo;
                while (i < hi) : (i += 1) {
                    const v = l[i];
                    if (v > bval.*) {
                        bval.* = v;
                        bid.* = i;
                    }
                }
            }
        }.range;

        switch (self.incomplete) {
            .rhythm_after_meter => {
                scan(logits, tok.EIGHTH_POS_START, tok.EIGHTH_POS_END, &best_id, &best_val);
                return best_id;
            },
            .melody_after_pitch => {
                scan(logits, tok.DURATION_START, tok.DURATION_END, &best_id, &best_val);
                scan(logits, tok.PITCH_START, tok.PITCH_END, &best_id, &best_val);
                return best_id;
            },
            .none => {},
        }
        const can_end = self.payload_count > 0;
        if (can_end) scan(logits, tok.EOS_TOKEN, tok.EOS_TOKEN + 1, &best_id, &best_val);
        if ((self.payload_count > 0 or self.in_shift) and self.shift_run < 4) {
            scan(logits, tok.SUBBEAT_SHIFT_START, tok.SUBBEAT_SHIFT_END, &best_id, &best_val);
        }
        if (self.last_field_index < FIELD_TIMESTAMP) scan(logits, tok.TIME_START, tok.TIME_END, &best_id, &best_val);
        if (self.last_field_index < FIELD_RHYTHM) {
            scan(logits, tok.METER_START, tok.METER_END, &best_id, &best_val);
            scan(logits, tok.EIGHTH_POS_START, tok.EIGHTH_POS_END, &best_id, &best_val);
        }
        if (self.last_field_index < FIELD_STRUCTURE) scan(logits, tok.STRUCTURE_START, tok.STRUCTURE_END, &best_id, &best_val);
        if (self.last_field_index < FIELD_KEY) scan(logits, tok.KEY_START, tok.KEY_END, &best_id, &best_val);
        if (self.last_field_index < FIELD_CHORD) scan(logits, tok.FULL_CHORD_START, tok.FULL_CHORD_END, &best_id, &best_val);
        if (self.last_field_index <= FIELD_MELODY) scan(logits, tok.PITCH_START, tok.PITCH_END, &best_id, &best_val);
        return best_id;
    }

    /// Advances the grammar state on `token`. Returns `true` when EOS ends the sequence.
    pub fn update(self: *PromptGrammarState, token: u32) !bool {
        if (token == tok.EOS_TOKEN) return true;
        const kind = tok.tokenKind(token);
        if (kind == .subbeat_shift) {
            if (!self.in_shift and self.payload_count > 0) {
                self.generated_events += 1;
                self.payload_count = 0;
                self.last_field_index = -1;
                self.incomplete = .none;
            }
            self.in_shift = true;
            self.shift_run += 1;
            return false;
        }
        self.in_shift = false;
        self.shift_run = 0;
        self.payload_count += 1;
        switch (kind) {
            .time => {
                self.last_field_index = FIELD_TIMESTAMP;
                self.incomplete = .none;
            },
            .meter => {
                self.last_field_index = FIELD_RHYTHM;
                self.incomplete = .rhythm_after_meter;
            },
            .eighth_position => {
                self.last_field_index = FIELD_RHYTHM;
                self.incomplete = .none;
            },
            .structure => {
                self.last_field_index = FIELD_STRUCTURE;
                self.incomplete = .none;
            },
            .key => {
                self.last_field_index = FIELD_KEY;
                self.incomplete = .none;
            },
            .chord_full => {
                self.last_field_index = FIELD_CHORD;
                self.incomplete = .none;
            },
            .pitch => {
                self.last_field_index = FIELD_MELODY;
                self.incomplete = .melody_after_pitch;
            },
            .duration => {
                self.last_field_index = FIELD_MELODY;
                self.incomplete = .none;
            },
            else => return error.UnexpectedGrammarToken,
        }
        return false;
    }
};

pub const TimeAnchor = struct { step: f64, time: f64 };

/// Piecewise-linear subbeat -> local-seconds map (`event_time_map`).
pub const EventTimeMap = struct {
    anchors: []TimeAnchor,
    step_seconds: f64,
    target_seconds: f64,

    pub fn build(a: std.mem.Allocator, events: []const tok.DecodedEvent, target_seconds: f64) !EventTimeMap {
        var map = std.AutoHashMap(u32, f64).init(a);
        defer map.deinit();
        for (events) |e| {
            if (e.timestamp) |t| try map.put(e.subbeat, t);
        }
        if (map.count() == 0) {
            return .{ .anchors = &.{}, .step_seconds = 0.125, .target_seconds = target_seconds };
        }
        const anchors = try a.alloc(TimeAnchor, map.count());
        var i: usize = 0;
        var it = map.iterator();
        while (it.next()) |e| : (i += 1) {
            anchors[i] = .{ .step = @floatFromInt(e.key_ptr.*), .time = e.value_ptr.* };
        }
        std.mem.sort(TimeAnchor, anchors, {}, struct {
            fn lt(_: void, x: TimeAnchor, y: TimeAnchor) bool {
                return x.step < y.step;
            }
        }.lt);
        var step_sec: f64 = 0.125;
        if (anchors.len >= 2) {
            const slopes = try a.alloc(f64, anchors.len - 1);
            defer a.free(slopes);
            for (0..anchors.len - 1) |k| {
                const ds = @max(anchors[k + 1].step - anchors[k].step, 1.0);
                slopes[k] = (anchors[k + 1].time - anchors[k].time) / ds;
            }
            std.mem.sort(f64, slopes, {}, std.sort.asc(f64));
            const mid = slopes.len / 2;
            const med = if (slopes.len % 2 == 1) slopes[mid] else 0.5 * (slopes[mid - 1] + slopes[mid]);
            if (std.math.isFinite(med) and med > 0) step_sec = med;
        }
        return .{ .anchors = anchors, .step_seconds = step_sec, .target_seconds = target_seconds };
    }

    pub fn deinit(self: *EventTimeMap, a: std.mem.Allocator) void {
        if (self.anchors.len > 0) a.free(self.anchors);
    }

    pub fn lookup(self: *const EventTimeMap, step_u: u32) f64 {
        const step: f64 = @floatFromInt(step_u);
        if (self.anchors.len == 0) return std.math.clamp(step * 0.125, 0.0, self.target_seconds);
        if (step <= self.anchors[0].step) {
            return std.math.clamp(self.anchors[0].time + (step - self.anchors[0].step) * self.step_seconds, 0.0, self.target_seconds);
        }
        const last = self.anchors[self.anchors.len - 1];
        if (step >= last.step) {
            return std.math.clamp(last.time + (step - last.step) * self.step_seconds, 0.0, self.target_seconds);
        }
        // Binary search for bracketing anchors.
        var lo: usize = 0;
        var hi: usize = self.anchors.len - 1;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.anchors[mid].step <= step) lo = mid else hi = mid;
        }
        const a0 = self.anchors[lo];
        const a1 = self.anchors[hi];
        const frac = (step - a0.step) / (a1.step - a0.step);
        return a0.time + frac * (a1.time - a0.time);
    }
};

/// Accepts events from one window into the stitched whole-song event timeline (`stitched_window_events`).
pub fn appendStitchedWindow(
    a: std.mem.Allocator,
    out: *std.ArrayList(tok.DecodedEvent),
    decoded: []const tok.DecodedEvent,
    tmap: *const EventTimeMap,
    window_start: f64,
    accept_start: f64,
    accept_end: f64,
    song_duration: f64,
    global_subbeat_base: u32,
) !void {
    const eps: f64 = 1e-4;
    for (decoded) |*ev| {
        const local_t = tmap.lookup(ev.subbeat);
        const abs_t = window_start + local_t;
        if (abs_t < accept_start - eps) continue;
        if (abs_t >= accept_end - eps or abs_t >= song_duration - eps) continue;

        var copy = try ev.clone(a);
        errdefer copy.deinit(a);
        copy.time = std.math.clamp(abs_t, 0.0, song_duration);
        copy.global_subbeat = global_subbeat_base + ev.subbeat;
        if (copy.timestamp != null) copy.timestamp = copy.time;
        for (copy.melody.items) |*note| {
            const local_end = tmap.lookup(ev.subbeat + note.duration_steps);
            const end_t = window_start + local_end;
            note.end_time = @min(song_duration, @max(copy.time + 0.04, end_t));
        }
        try out.append(a, copy);
    }
}

pub const OverlapPrefix = struct {
    tokens: []u32,
    base_subbeat: u32,
};

/// Re-encodes previously accepted events in `[window_start, prefix_end)` as a cached decoder prefix
/// for the next sliding window (`build_overlap_prefix_tokens`).
pub fn buildOverlapPrefix(
    a: std.mem.Allocator,
    stitched: []const tok.DecodedEvent,
    window_start: f64,
    prefix_end: f64,
) !?OverlapPrefix {
    const eps: f64 = 1e-4;
    var indices: std.ArrayList(usize) = .empty;
    defer indices.deinit(a);
    for (stitched, 0..) |ev, i| {
        if (ev.time >= window_start - eps and ev.time < prefix_end - eps) try indices.append(a, i);
    }
    if (indices.items.len == 0) return null;

    const SortCtx = struct { events: []const tok.DecodedEvent };
    std.mem.sort(usize, indices.items, SortCtx{ .events = stitched }, struct {
        fn lt(ctx: SortCtx, x: usize, y: usize) bool {
            const a_ev = ctx.events[x];
            const b_ev = ctx.events[y];
            if (a_ev.global_subbeat != b_ev.global_subbeat) return a_ev.global_subbeat < b_ev.global_subbeat;
            return a_ev.time < b_ev.time;
        }
    }.lt);

    // Find first beat/timestamp anchor in the overlap.
    var first_idx: ?usize = null;
    for (indices.items, 0..) |ev_i, pos| {
        const ev = stitched[ev_i];
        if (ev.timestamp != null or ev.meter_num != null or ev.eighth_pos != null) {
            first_idx = pos;
            break;
        }
    }
    const start_pos = first_idx orelse return null;
    const kept = indices.items[start_pos..];
    const first_ev = stitched[kept[0]];
    const base_subbeat = first_ev.global_subbeat;

    // Active context carried from before the first overlap event.
    var ctx_structure: ?u32 = null;
    var ctx_key: ?u32 = null;
    var ctx_chord: ?u32 = null;
    var ctx_meter: ?u32 = null;
    for (stitched) |ev| {
        if (ev.time > first_ev.time + 1e-6) continue;
        if (ev.structure_tok) |t| ctx_structure = t;
        if (ev.key_tok) |t| ctx_key = t;
        if (ev.chord_tok) |t| ctx_chord = t;
        if (ev.meter_tok) |t| ctx_meter = t;
    }

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, &tok.FULL_PROMPT_PREFIX);

    var prev_step: u32 = 0;
    for (kept, 0..) |ev_i, k| {
        const ev = stitched[ev_i];
        const step = ev.global_subbeat -| base_subbeat;
        const delta = step -| prev_step;
        try tok.appendSubbeatShift(a, &out, delta);
        prev_step = step;

        if (ev.timestamp_tok != null) {
            const local_t = ev.time - window_start;
            const raw: i64 = @intFromFloat(@round(local_t * @as(f64, tok.TIME_HZ)));
            const tid: u32 = @intCast(std.math.clamp(raw, 0, @as(i64, tok.N_TIME_TOKENS - 1)));
            try out.append(a, tok.TIME_START + tid);
        }
        const meter_tok = ev.meter_tok orelse (if (k == 0 and ev.eighth_tok != null) ctx_meter else null);
        if (meter_tok) |t| try out.append(a, t);
        if (ev.eighth_tok) |t| try out.append(a, t);
        const struct_tok = ev.structure_tok orelse (if (k == 0) ctx_structure else null);
        if (struct_tok) |t| try out.append(a, t);
        const key_tok = ev.key_tok orelse (if (k == 0) ctx_key else null);
        if (key_tok) |t| try out.append(a, t);
        const chord_tok = ev.chord_tok orelse (if (k == 0) ctx_chord else null);
        if (chord_tok) |t| try out.append(a, t);
        try out.appendSlice(a, ev.melody_toks.items);
    }
    return .{ .tokens = try out.toOwnedSlice(a), .base_subbeat = base_subbeat };
}

// ── tests ──

const testing = std.testing;

test "acemusic sheetsage grammar: state machine enforces field order and required completions" {
    var st: PromptGrammarState = .{};
    var logits: [tok.VOCAB_SIZE]f32 = @splat(-10.0);
    // At start (in_shift=true, payload=0), EOS is forbidden; meter is allowed.
    logits[tok.EOS_TOKEN] = 100.0;
    logits[tok.METER_START + 20] = 5.0;
    try testing.expectEqual(@as(u32, tok.METER_START + 20), st.argmaxAllowed(&logits));
    try testing.expect(!(try st.update(tok.METER_START + 20)));
    try testing.expectEqual(Incomplete.rhythm_after_meter, st.incomplete);

    // After meter, eighth_position is required (EOS/pitch/chord/time blocked).
    logits[tok.PITCH_START + 60] = 50.0;
    logits[tok.EIGHTH_POS_START + 2] = 1.0;
    try testing.expectEqual(@as(u32, tok.EIGHTH_POS_START + 2), st.argmaxAllowed(&logits));
    try testing.expect(!(try st.update(tok.EIGHTH_POS_START + 2)));
    try testing.expectEqual(Incomplete.none, st.incomplete);

    // After pitch, only duration or another pitch is allowed (EOS/key blocked).
    try testing.expect(!(try st.update(tok.PITCH_START + 60)));
    try testing.expectEqual(Incomplete.melody_after_pitch, st.incomplete);
    logits[tok.KEY_START + 0] = 99.0;
    logits[tok.DURATION_START + 3] = 2.0;
    logits[tok.PITCH_START + 60] = -10.0;
    try testing.expectEqual(@as(u32, tok.DURATION_START + 3), st.argmaxAllowed(&logits));
}
