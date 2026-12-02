//! Prefill reuse (`Switches.reuse`, default 0, exact; 0 or 3): a prompt forward's layers hold their buffers in MLX's
//! cache from its first layer to its last, instead of allocating each layer's working set afresh.
//!
//! The layers allocate like sizes within a forward, but the engine's prompt cache limit (2 GiB as served)
//! releases every buffer freed past it, and MLX reuses a cached buffer only near its request's size, so each layer
//! allocates its working set afresh. At the run's first layer (layer 0), MLX's cache limit goes up by `cap`
//! (`config.reuseCap`: a one-layer working set bound at the forward's rows and keys) and stays there
//! through the run: what a layer frees stays cached, and the run's next layer takes it back. The cache holds only what
//! the run's layers freed and did not take back, at most the cap; the limit is not lowered inside the run, since MLX
//! trims a cache over its limit from its oldest buffers, the held ones. At the run's end the limit goes back to the
//! value in force before it, and MLX trims the cache at its next allocation.
//!
//! Level 3 keys every layer alike (one kind), one run over the whole forward from layer 0, and the run goes on across a
//! prompt's consecutive prompt forwards (each of `min_rows` or more): the limit stays raised past a forward's end, so
//! the next chunk's layers (layer 0's dense MLP and indexed attention, layer 1's MoE, layer 2's sliding attention, the
//! first of its kind) take back the previous chunk's buffers. The prompt's length comes from
//! the engine's `CacheHooks.resume_prompt` before its first chunk (`promptStart`): the prompt's last chunk takes the
//! carried run and ends it at its own end (`Carry.into`), so no decode step, verify window or draft round runs under
//! the raised limit. Without the hook's length a forward's run ends with it (no carry). A carried run is also put back
//! at the begin of a forward that does not hold (a decode step, a verify window, a short tail chunk), at a slot's
//! release and at the unload, never inside a forward: a carried run's limit only rises (base + the largest cap of its
//! forwards), since a lowered limit trims the held buffers first (oldest first). Level 3's cap adds layer 0's dense
//! MLP set (`config.denseSet`), which no other layer reuses. The schedule (`Schedule`) keeps glm53f's runs of
//! same-kind layers: the plugin's one kind makes its one run.
//!
//! Only which buffer an array uses changes: the same kernels over the same rows, so the same words. Memory: the cache
//! holds at most `cap` more than the engine's limit through a run, and the bill's working set counts it
//! (`config.promptBytes` adds `config.reuseCap`, the same function): at an 8192-row chunk of a 16K prompt, `cap` is the
//! test's printed figure (`hy4f pf reuse: the cap ...`). MLX's peak memory is never reset here; the pass line at a
//! prompt forward's end prints what a run's first layer left and the most the cache held.
//! copied_from: CommunityServe/plugins plugins/glm53f/src/pf_reuse.zig (`Schedule`, `Mlx`, the module
//! schedule, the Fake and its tests); edits: a run keyed by a layer's kind (`u8`, two levels) in place of KDA, a run
//! may start at the layer that ends the previous one, the cap from the plugin's bill (`config.reuseCap`) for the
//! whole forward, `min_rows` a variable (the GPU proofs run 30-row prompts), Hy4's pattern in the tests; level 3's
//! run carried across prompt forwards (`Carry`, `release`) up to the prompt's last chunk (`promptStart`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const config = @import("../config.zig");

/// A forward's rows below this hold nothing (a decode or verify window, a short prompt); the GPU proofs lower it.
pub var min_rows: u64 = 2048;

/// A forward's counts (its pass line at its end).
pub const Stats = struct {
    rows: u64 = 0,
    cap: u64 = 0,
    /// Runs started (a run's first layer raised the limit), later layers of a run, runs ended (the limit put back).
    runs: u32 = 0,
    holds: u32 = 0,
    drops: u32 = 0,
    /// The bytes a run's first layer left in the cache, smallest and largest over the forward's runs, and the most the
    /// cache held at a later layer's start.
    held_min: u64 = std.math.maxInt(u64),
    held_max: u64 = 0,
    cache_max: u64 = 0,
    /// The highest limit set.
    limit_max: u64 = 0,
    /// Level 3: the forward went on with the previous prompt forward's run (`carried`), the cache's bytes at its begin
    /// (what the previous forward left held) and at its end (what it leaves held for the next forward, before its
    /// graph's last arrays are freed); 0 when the forward's run ends with it.
    carried: bool = false,
    carry_in: u64 = 0,
    carry_out: u64 = 0,
};

/// How a forward's run relates to the forwards around it: `through` it goes on with a carried run (or starts one) and
/// leaves it raised past its end (a prompt chunk before the last); `into` it goes on with a carried run (or starts one)
/// and ends it at its own end (the prompt's last chunk, or any forward when the prompt's length is not known).
pub const Carry = enum { through, into };

/// The schedule over a backend `B`: MLX's for the plugin (`Mlx`), a recording fake for the MLX-free tests. `B` has
/// `cacheBytes() usize`, `setCacheLimit(limit) usize` (the previous limit) and `peak() usize`.
pub fn Schedule(comptime B: type) type {
    return struct {
        const Self = @This();
        b: B,
        /// `begin` calls not yet ended (a forward inside a forward is left to the outer one).
        depth: u32 = 0,
        /// The forward holds (a prompt forward of `min_rows` or more with a cap).
        active: bool = false,
        /// The forward's run goes on past its end (level 3, `Carry.through`).
        carry: bool = false,
        /// The limit the run set (raised only while it lasts).
        limit: usize = 0,
        /// Carried runs put back outside a prompt forward (`release`, or a forward that does not hold).
        put_backs: u32 = 0,
        /// The limit in force before the run's raise, put back at its end; null outside a run.
        base: ?usize = null,
        /// The run's kind.
        run_key: u8 = 0,
        /// In a run's first layer: the cache's bytes when it started (what it left is measured at the next layer).
        first: bool = false,
        cache_at_first: usize = 0,
        stats: Stats = .{},
        engaged_said: bool = false,

        /// A forward's start: `prompt` a prompt forward of `rows` rows, `cap` the run's raise (bytes), `carry` how its
        /// run relates to the forwards around it. A run carried from the previous forward goes on when this forward
        /// holds, else it is put back here, before the forward's first layer.
        pub fn begin(self: *Self, prompt: bool, rows: u64, cap: u64, carry: Carry) void {
            self.depth += 1;
            if (self.depth != 1) return;
            const holds = prompt and rows >= min_rows and cap > 0;
            if (!holds) self.putBack(rows);
            self.active = holds;
            self.carry = carry == .through;
            self.first = false;
            self.stats = .{ .rows = rows, .cap = cap };
            const base = self.base orelse return;
            // the carried run goes on from layer 0: its limit only rises
            self.stats.carried = true;
            self.stats.carry_in = self.b.cacheBytes();
            const limit = base +| cap;
            if (limit > self.limit) {
                _ = self.b.setCacheLimit(limit);
                self.limit = limit;
            }
            self.stats.limit_max = self.limit;
        }

        /// Outside a forward (a slot's release, the unload): a carried run is put back.
        pub fn release(self: *Self) void {
            if (self.depth == 0) self.putBack(0);
        }

        /// A carried run put back before a forward that does not hold (`rows` its rows; 0 outside a forward).
        fn putBack(self: *Self, rows: u64) void {
            const base = self.base orelse return;
            const c = self.b.cacheBytes();
            const limit = self.limit;
            self.drop();
            self.put_backs += 1;
            log.info("hy4f: prefill reuse put back: the limit {d} MiB (from {d} MiB) before a forward of {d} rows (0: outside a forward), the cache {d} MiB\n", .{ base >> 20, limit >> 20, rows, c >> 20 });
        }

        /// Before layer `li`: `kind` its kind, `next` the forward's next layer's kind (null at the last layer).
        pub fn layer(self: *Self, li: usize, kind: u8, next: ?u8) void {
            if (!self.active or self.depth != 1) return;
            if (self.base) |base| {
                if (kind == self.run_key) {
                    // a later layer of the run: it takes back what the run's layers left under the run's limit
                    const c = self.b.cacheBytes();
                    self.stats.cache_max = @max(self.stats.cache_max, c);
                    self.stats.holds += 1;
                    if (!self.first) return;
                    self.first = false;
                    const held = c -| self.cache_at_first;
                    self.stats.held_min = @min(self.stats.held_min, held);
                    self.stats.held_max = @max(self.stats.held_max, held);
                    if (!self.engaged_said) {
                        self.engaged_said = true;
                        log.info("hy4f: prefill reuse engaged: a run's first layer left {d} MiB in MLX's cache for the run's later layers (at layer {d} the cache {d} MiB, the run's limit {d} MiB, {d} MiB before it)\n", .{ held >> 20, li, c >> 20, (base +| self.stats.cap) >> 20, base >> 20 });
                    }
                    return;
                }
                // the run is over at its first layer of another kind, which may start the next run
                self.drop();
            }
            if (next == null or next.? != kind) return;
            // a run's first layer: what the run's layers free stays cached, at most the cap (the limit in force read
            // by raising it: a raise never trims)
            const prev = self.b.setCacheLimit(std.math.maxInt(usize));
            const limit = prev +| self.stats.cap;
            _ = self.b.setCacheLimit(limit);
            self.stats.limit_max = @max(self.stats.limit_max, limit);
            self.limit = limit;
            self.base = prev;
            self.run_key = kind;
            self.cache_at_first = self.b.cacheBytes();
            self.first = true;
            self.stats.runs += 1;
        }

        /// The forward's end: a run still open ends (the limit put back) unless it carries, and the forward's pass line.
        pub fn end(self: *Self) void {
            if (self.depth == 0) return;
            self.depth -= 1;
            if (self.depth != 0 or !self.active) return;
            if (self.carry and self.base != null) self.stats.carry_out = self.b.cacheBytes() else self.drop();
            self.active = false;
            const st = self.stats;
            log.info("hy4f: prefill reuse pass rows={d}: runs={d} holds={d} drops={d} held_mb={d}..{d} cache_mb_max={d} cap_mb={d} limit_mb_max={d} carried={any} carry_in_mb={d} carry_out_mb={d} mlx_peak_mb={d}\n", .{ st.rows, st.runs, st.holds, st.drops, if (st.runs == 0 or st.held_min == std.math.maxInt(u64)) 0 else st.held_min >> 20, st.held_max >> 20, st.cache_max >> 20, st.cap >> 20, st.limit_max >> 20, st.carried, st.carry_in >> 20, st.carry_out >> 20, self.b.peak() >> 20 });
        }

        /// The run's end: the limit before it put back (MLX trims the cache at its next allocation).
        fn drop(self: *Self) void {
            const base = self.base orelse return;
            _ = self.b.setCacheLimit(base);
            self.base = null;
            self.limit = 0;
            self.first = false;
            self.stats.drops += 1;
        }
    };
}

/// MLX's backend.
pub const Mlx = struct {
    pub fn cacheBytes(_: *const Mlx) usize {
        var c: usize = 0;
        _ = mlx.mlx_get_cache_memory(&c);
        return c;
    }
    pub fn setCacheLimit(_: *const Mlx, limit: usize) usize {
        var prev: usize = 0;
        _ = mlx.mlx_set_cache_limit(&prev, limit);
        return prev;
    }
    pub fn peak(_: *const Mlx) usize {
        var p: usize = 0;
        _ = mlx.mlx_get_peak_memory(&p);
        return p;
    }
};

/// The plugin's schedule (forwards are serial); the GPU proofs read its stats.
pub var schedule: Schedule(Mlx) = .{ .b = .{} };

/// A prompt forward's raise (`config.reuseCap`: the working set the bill prices counts the same bytes).
pub fn capFor(c: *const config.Config, rows: u64, pos: u64) u64 {
    return config.reuseCap(c, rows, pos);
}

/// Level 3: the end position of the prompt the engine is prefilling (`CacheHooks.resume_prompt`'s whole prompt, before
/// its first chunk); null before the hook, after the prompt's last chunk or a forward that is not one of its chunks.
pub var prompt_end: ?u64 = null;

/// `CacheHooks.resume_prompt` (plugin.zig): the prompt of `len` tokens is about to be prefilled.
pub fn promptStart(c: *const config.Config, len: u64) void {
    prompt_end = if (c.sw.reuse == 3) len else null;
}

/// Level 3's carry for a forward of `rows` rows from `pos`: a chunk of the kept prompt before its last goes on past its
/// end; its last chunk (ending at or past the prompt's end), a forward that is not a prompt chunk, or any forward with
/// no prompt kept, ends its run with it (and a forward that is not one of its chunks drops the kept prompt).
pub fn carryOf(prompt: bool, rows: u64, pos: u64) Carry {
    const e = prompt_end orelse return .into;
    if (prompt and pos + rows < e) return .through;
    prompt_end = null;
    return .into;
}

/// `model.slot` at a forward's start (a defer'd `end` at its end): a prompt forward of `rows` rows from position `pos`.
pub fn begin(c: *const config.Config, prompt: bool, rows: u64, pos: u64) void {
    if (c.sw.reuse == 0) return schedule.release();
    schedule.begin(prompt, rows, if (prompt) capFor(c, rows, pos) else 0, carryOf(prompt, rows, pos));
}
/// A slot's release, the unload: a carried run is put back (no MLX call without one) and the kept prompt dropped.
pub fn release() void {
    prompt_end = null;
    schedule.release();
}
/// The layer loop, before layer `l` (every layer one kind, 0).
pub fn layer(c: *const config.Config, l: u32) void {
    if (c.sw.reuse == 0) return;
    const n = c.num_hidden_layers;
    schedule.layer(l, 0, if (l + 1 < n) 0 else null);
}
pub fn end(c: *const config.Config) void {
    if (c.sw.reuse == 0) return;
    schedule.end();
}

// ── tests (MLX-free) ──

const testing = std.testing;
const mib: usize = 1 << 20;

/// A backend that records the limits set; the cache's bytes a value the test moves, trimmed to a lowered limit (MLX
/// trims at its next allocation).
const Fake = struct {
    limit: usize = 2048 * mib,
    cache: usize = 0,
    sets: [128]usize = undefined,
    n: usize = 0,
    pub fn cacheBytes(self: *const Fake) usize {
        return self.cache;
    }
    pub fn setCacheLimit(self: *Fake, limit: usize) usize {
        const prev = self.limit;
        self.limit = limit;
        self.cache = @min(self.cache, limit);
        self.sets[self.n] = limit;
        self.n += 1;
        return prev;
    }
    pub fn peak(_: *const Fake) usize {
        return 0;
    }
};

fn packConfig() !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = config.pack_config }} };
    const dir = mem.packDir();
    var p: kit.abi.plugin.Parsed = .{};
    if (!config.parse(&dir, kit.abi.plugin.Str.of(config.pack_config), .{}, null, true, &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

/// A forward over `c`'s layers as the layer loop calls it (it carries its run past the end), the cache growing by
/// `freed` over a run's first layer (as far as the limit lets it) and by `more` over its later ones; `limits[li]` the
/// limit through layer `li`.
fn forward(s: *Schedule(Fake), c: *const config.Config, rows: u64, cap: u64, freed: usize, more: usize, limits: []usize) void {
    const n = c.num_hidden_layers;
    s.begin(true, rows, cap, .through);
    for (0..n) |li| {
        const l: u32 = @intCast(li);
        s.layer(li, 0, if (l + 1 < n) 0 else null);
        limits[li] = s.b.limit;
        if (s.base != null) s.b.cache = @min(s.b.cache + (if (s.first) freed else more), s.b.limit);
    }
    s.end();
}

test "hy4f pf reuse: no limit set outside a prompt forward of min_rows or more with a cap, or inside a nested forward; a forward that ends inside a run puts the limit back" {
    var s: Schedule(Fake) = .{ .b = .{} };
    s.begin(false, 16384, 1 * mib, .into);
    s.layer(2, 2, 2);
    s.end();
    s.begin(true, 2047, 1 * mib, .into);
    s.layer(2, 2, 2);
    s.end();
    s.begin(true, 16384, 0, .into);
    s.layer(2, 2, 2);
    s.end();
    try testing.expectEqual(@as(usize, 0), s.b.n);
    // a layer before another kind, the last layer: no run
    s.begin(true, 4096, 1 * mib, .into);
    s.layer(1, 1, 2);
    s.layer(41, 1, null);
    s.end();
    try testing.expectEqual(@as(usize, 0), s.b.n);
    // a nested forward changes nothing; the outer one's end inside a run puts the limit back
    s.begin(true, 4096, 1 * mib, .into);
    s.layer(2, 2, 2);
    s.begin(true, 4096, 1 * mib, .into);
    s.layer(2, 2, 2);
    s.end();
    try testing.expectEqual(@as(usize, 2), s.b.n);
    s.end();
    try testing.expectEqual(@as(usize, 3), s.b.n);
    try testing.expectEqual(2048 * mib, s.b.limit);
    try testing.expectEqual(@as(u32, 1), s.stats.drops);
}

test "hy4f pf reuse: the cap at the pack's geometry, a 16K prompt in 8192-row chunks (the memory a run may hold past the engine's limit)" {
    const c = try packConfig();
    const first = capFor(&c, 8192, 0);
    const second = capFor(&c, 8192, 8192);
    std.debug.print("hy4f pf reuse: the cap at 8192 rows: {d} MiB (keys 8192), {d} MiB (keys 16384)\n", .{ first >> 20, second >> 20 });
    try testing.expect(second >= first and first > 0);
    // off: the module schedule never starts (a call into MLX here would fail the MLX-free binary)
    try testing.expectEqual(@as(u8, 0), c.sw.reuse);
    begin(&c, true, 16384, 0);
    layer(&c, 2);
    end(&c);
    try testing.expectEqual(@as(u32, 0), schedule.depth);
}

test "hy4f pf reuse: level 3 keys every layer alike: one run over the pack's 42 layers from layer 0 (41 held layers), its raised limit held past the forward's end" {
    const c = try packConfig();
    var s: Schedule(Fake) = .{ .b = .{ .cache = 1500 * mib } };
    var limits: [42]usize = undefined;
    forward(&s, &c, 3584, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    try testing.expectEqual(@as(u32, 1), s.stats.runs);
    try testing.expectEqual(@as(u32, 41), s.stats.holds);
    try testing.expectEqual(@as(u32, 0), s.stats.drops);
    try testing.expect(!s.stats.carried);
    for (0..42) |li| try testing.expectEqual((2048 + 7000) * mib, limits[li]);
    // the forward ended inside its run: the limit stays raised, what the cache holds stays for the next forward
    try testing.expectEqual((2048 + 7000) * mib, s.b.limit);
    try testing.expectEqual(@as(?usize, 2048 * mib), s.base);
    try testing.expectEqual(@as(u64, s.b.cache), s.stats.carry_out);
    try testing.expect(s.b.cache > 2048 * mib);
    try testing.expect(!s.active and s.depth == 0);
    // the read (a raise to the most) and the raise; no drop
    try testing.expectEqual(@as(usize, 2), s.b.n);
}

test "hy4f pf reuse: level 3 carries its run across a prompt's chunks (the limit only rises) and puts it back at the first forward that does not hold: a verify window, a decode step, a short last chunk, a release outside a forward" {
    const c = try packConfig();
    var s: Schedule(Fake) = .{ .b = .{} };
    var limits: [42]usize = undefined;
    // chunk 1 starts the run at layer 0; chunk 2 (more keys, a larger cap) goes on with it from layer 0 and raises
    // the limit; chunk 3 (fewer rows, a smaller cap) keeps the higher limit
    forward(&s, &c, 3584, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    const left = s.b.cache;
    forward(&s, &c, 3584, 7100 * mib, 2500 * mib, 300 * mib, &limits);
    try testing.expect(s.stats.carried);
    try testing.expectEqual(@as(u64, left), s.stats.carry_in);
    try testing.expectEqual(@as(u32, 0), s.stats.runs);
    try testing.expectEqual(@as(u32, 42), s.stats.holds);
    try testing.expectEqual(@as(u32, 0), s.stats.drops);
    for (0..42) |li| try testing.expectEqual((2048 + 7100) * mib, limits[li]);
    try testing.expectEqual(@as(usize, 3), s.b.n);
    forward(&s, &c, 3125, 6400 * mib, 2500 * mib, 300 * mib, &limits);
    try testing.expect(s.stats.carried);
    for (0..42) |li| try testing.expectEqual((2048 + 7100) * mib, limits[li]);
    try testing.expectEqual(@as(usize, 3), s.b.n);
    try testing.expectEqual(@as(u64, (2048 + 7100) * mib), s.stats.limit_max);
    // the first verify window (6 rows, under min_rows): put back at its begin, before its first layer
    s.begin(true, 6, 9 * mib, .through);
    try testing.expectEqual(2048 * mib, s.b.limit);
    try testing.expect(s.base == null and !s.active);
    try testing.expectEqual(@as(u32, 1), s.put_backs);
    for (0..42) |li| {
        const l: u32 = @intCast(li);
        s.layer(li, 0, if (l + 1 < 42) 0 else null);
    }
    s.end();
    try testing.expectEqual(@as(usize, 4), s.b.n);
    // a decode step after it sets nothing
    s.begin(false, 1, 0, .through);
    s.layer(0, 0, 0);
    s.end();
    try testing.expectEqual(@as(usize, 4), s.b.n);
    try testing.expectEqual(2048 * mib, s.b.limit);
    // a decode step straight after a prompt's chunk puts the run back
    forward(&s, &c, 4096, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    try testing.expect(s.b.limit > 2048 * mib);
    s.begin(false, 1, 0, .through);
    try testing.expectEqual(2048 * mib, s.b.limit);
    s.end();
    try testing.expectEqual(@as(u32, 2), s.put_backs);
    // a last chunk under min_rows puts it back
    forward(&s, &c, 4096, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    s.begin(true, 31, 70 * mib, .through);
    try testing.expectEqual(2048 * mib, s.b.limit);
    s.end();
    try testing.expectEqual(@as(u32, 3), s.put_backs);
    // a release inside a forward waits for the forward; outside one it puts the run back
    forward(&s, &c, 4096, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    s.begin(true, 4096, 7000 * mib, .through);
    s.release();
    try testing.expect(s.base != null);
    s.end();
    s.release();
    try testing.expectEqual(2048 * mib, s.b.limit);
    try testing.expect(s.base == null);
    try testing.expectEqual(@as(u32, 4), s.put_backs);
    s.release();
    try testing.expectEqual(@as(u32, 4), s.put_backs);
}

test "hy4f pf reuse: level 3's last chunk (Carry.into) goes on with the carried run and ends it at its own end; carryOf keeps the run carried up to the prompt's last chunk from resume_prompt's length, and ends every run without it" {
    var c = try packConfig();
    var s: Schedule(Fake) = .{ .b = .{} };
    var limits: [42]usize = undefined;
    forward(&s, &c, 3584, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    forward(&s, &c, 3584, 7000 * mib, 2500 * mib, 300 * mib, &limits);
    try testing.expect(s.base != null and s.b.limit > 2048 * mib);
    s.begin(true, 3125, 6400 * mib, .into);
    try testing.expect(s.stats.carried and s.base != null);
    for (0..42) |li| {
        const l: u32 = @intCast(li);
        s.layer(li, 0, if (l + 1 < 42) 0 else null);
        try testing.expectEqual((2048 + 7000) * mib, s.b.limit);
    }
    s.end();
    try testing.expectEqual(@as(u32, 42), s.stats.holds);
    try testing.expectEqual(@as(u32, 1), s.stats.drops);
    try testing.expectEqual(2048 * mib, s.b.limit);
    try testing.expect(s.base == null and !s.active and s.depth == 0);
    try testing.expectEqual(@as(u32, 0), s.put_backs);
    // a decode step after it finds nothing to put back
    s.begin(false, 1, 0, .into);
    s.end();
    try testing.expectEqual(@as(u32, 0), s.put_backs);
    // the read and the raise of chunk 1's run, the last chunk's drop
    try testing.expectEqual(@as(usize, 3), s.b.n);
    // carryOf over a 17,492-token prompt: 3,584 x 4, then 3,125, then a 31-row tail
    defer prompt_end = null;
    c.sw.reuse = 0;
    promptStart(&c, 17492);
    try testing.expectEqual(@as(?u64, null), prompt_end);
    c.sw.reuse = 3;
    promptStart(&c, 17492);
    for (0..4) |i| try testing.expectEqual(Carry.through, carryOf(true, 3584, 3584 * i));
    try testing.expectEqual(Carry.through, carryOf(true, 3125, 14336));
    try testing.expectEqual(Carry.into, carryOf(true, 31, 17461));
    try testing.expectEqual(@as(?u64, null), prompt_end);
    // no prompt kept: every run ends with its forward
    try testing.expectEqual(Carry.into, carryOf(true, 3584, 0));
    // a forward that is not a chunk of the kept prompt ends the run and drops the prompt
    promptStart(&c, 8192);
    try testing.expectEqual(Carry.into, carryOf(false, 1, 4096));
    try testing.expectEqual(@as(?u64, null), prompt_end);
    // a single-chunk prompt is its own last chunk
    promptStart(&c, 3000);
    try testing.expectEqual(Carry.into, carryOf(true, 3000, 0));
    // a release (the slot gone mid-prompt) drops the kept prompt; with no run held it calls nothing
    promptStart(&c, 8192);
    release();
    try testing.expectEqual(@as(?u64, null), prompt_end);
}

test "hy4f pf reuse: level 3's cap is the bill's raise, the dense MLP's set in it, at a 3584-row chunk of a 17,492-token prompt (keys 3584 and 17492)" {
    const c = try packConfig();
    const dense = config.denseSet(&c, 3584);
    try testing.expectEqual(@as(u64, 3584 * 13824 * 4 * 3), dense);
    var no_dense = c;
    no_dense.dense_mlp = @splat(false);
    for ([_]u64{ 0, 17492 - 3584 }) |pos| {
        const l3 = capFor(&c, 3584, pos);
        std.debug.print("hy4f pf reuse: the cap at 3584 rows, keys {d}: {d} MiB (+{d} MiB dense MLP)\n", .{ pos + 3584, l3 >> 20, dense >> 20 });
        try testing.expectEqual(config.reuseCap(&c, 3584, pos), l3);
        try testing.expectEqual(capFor(&no_dense, 3584, pos) + dense, l3);
    }
}
