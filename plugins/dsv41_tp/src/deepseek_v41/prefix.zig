//! A tensor rank's half of a whole prompt boundary. Only committed rows cross requests.
//! The host owns the cache and pairs the two ranks' snapshots. A slot keeps at most one
//! completed capture until the host takes it or releases the slot.
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const dsv41 = @import("deepseek_v41.zig");
const dspark = @import("dspark.zig");
const images = @import("images.zig");
const trial = @import("trial.zig");

const A = mlx.mlx_array;
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

fn identity(ids: []const u32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids));
}

/// Every ring write replaces its MLX handle. Borrow the underlying buffers
/// through new handles and own the metadata that changes on append or rollback.
fn retain(sc: *dsv41.Scope, x: A) !A {
    if (x.ctx == null) return x;
    var out = mlx.mlx_array_new();
    return sc.res(mlx.mlx_array_set(&out, x), &out);
}

fn rows(src: ?dsv41.Rows, end: ?usize, use: dsv41.Rows.Use) !?dsv41.Rows {
    var r = src orelse return null;
    if (end) |n| r.used = n;
    return try r.hold(use);
}

/// A pending row can be a view into a whole prompt projection. A gather gives it its
/// own storage. mlx_copy and contiguous can both retain the entire source.
fn pending(sc: *dsv41.Scope, x: A, compact: bool, gathered: *std.ArrayList(A)) !A {
    if (!compact or x.ctx == null) return retain(sc, x);
    var tmp = dsv41.Scope.init(sc.a, sc.s);
    defer tmp.deinit();
    const out = try sc.take(x, try tmp.arange(0, @intCast(mlx.getShape(x)[0])), 0);
    try gathered.append(sc.a, out);
    return out;
}

fn clone(a: std.mem.Allocator, stream: mlx.mlx_stream, st: *const dsv41.State, compact: bool, use: dsv41.Rows.Use) !dsv41.State {
    if (st.n == 0 or st.decoder_stale or st.verify != null or st.late.items.len != 0) return error.UncommittedPrefix;
    if (st.hist.items.len != 0 and st.hist.items.len != st.n) return error.PrefixHistoryMismatch;
    const n = kept(st);
    const layers = try a.alloc(dsv41.LState, st.layers.len);
    errdefer a.free(layers);
    const ds = try a.alloc(dsv41.Ring, st.ds.len);
    errdefer a.free(ds);
    const hist = try a.dupe(u32, st.hist.items[0..@min(st.hist.items.len, n)]);
    errdefer a.free(hist);
    var sc = dsv41.Scope.init(a, stream);
    defer sc.deinit();
    var gathered: std.ArrayList(A) = .empty;
    defer gathered.deinit(a);
    for (layers, st.layers) |*dst, *src| dst.* = .{ .win = src.win };
    // The scope frees the rest.
    errdefer for (layers) |*l| l.dropRows();
    for (layers, st.layers, 0..) |*dst, *src, li| {
        const pool = if (st.cut) |c| c.pools[li] else null;
        const closed = if (pool) |p| p.closed else null;
        dst.comp = try rows(src.comp, closed, use);
        dst.idx_k = try rows(src.idx_k, closed, use);
        dst.pend_kv = try pending(&sc, if (pool) |p| p.kv else src.pend_kv, compact, &gathered);
        dst.pend_gate = try pending(&sc, if (pool) |p| p.gate else src.pend_gate, compact, &gathered);
        // The rows behind a cut stand in the window's slack.
        dst.win.buf = try retain(&sc, src.win.buf);
    }
    for (ds, st.ds) |*dst, src| {
        dst.* = src;
        dst.buf = try retain(&sc, src.buf);
    }
    const armed = if (st.ablation) |x| try x.retain() else null;
    errdefer if (armed) |x| x.deinit();
    if (gathered.items.len != 0) try dsv41.asyncEvalAll(gathered.items);
    sc.items.clearRetainingCapacity();
    // Per-chunk scorer hints, speculative work and asynchronous Engram reads are transient.
    return .{ .gpa = a, .n = n, .layers = layers, .ds = ds, .hist = .fromOwnedSlice(hist), .calib = st.calib, .draw_calib = st.draw_calib, .copies = st.copies, .ablation = armed, .pictures = st.pictures };
}

/// The rows of the state that `clone` makes.
fn kept(st: *const dsv41.State) usize {
    return if (st.cut) |c| c.at else st.n;
}

const Snapshot = struct {
    owner: *anyopaque,
    ids: []u32,
    st: dsv41.State,
    salt: u64,

    fn create(owner: *anyopaque, stream: mlx.mlx_stream, st: *const dsv41.State, ids: []const u32, compact: bool) !*Snapshot {
        if (kept(st) != ids.len) return error.PrefixBoundaryMismatch;
        const sn = try gpa.create(Snapshot);
        errdefer gpa.destroy(sn);
        const owned = try gpa.dupe(u32, ids);
        errdefer gpa.free(owned);
        sn.* = .{ .owner = owner, .ids = owned, .st = try clone(gpa, stream, st, compact, .kept), .salt = trial.salt() };
        return sn;
    }

    fn destroy(sn: *Snapshot) void {
        sn.st.deinit();
        gpa.free(sn.ids);
        gpa.destroy(sn);
    }

    fn bytes(sn: *const Snapshot, bill: dsv41.Bill) u64 {
        return @sizeOf(Snapshot) + sn.ids.len * @sizeOf(u32) + dsv41.stateBytes(&sn.st, bill);
    }
};

pub const Capture = struct {
    /// Kept only until begin_prompt checks the restored tokens against the new prompt.
    restored: []u32 = &.{},
    /// The upcoming prefill. Its tokens from `at` on run separately to produce fresh logits.
    prompt: []u32 = &.{},
    /// Where the prompt's state is captured.
    at: usize = 0,
    armed: bool = false,
    ready: ?*Snapshot = null,

    pub fn deinit(c: *Capture) void {
        gpa.free(c.restored);
        gpa.free(c.prompt);
        if (c.ready) |sn| sn.destroy();
        c.* = .{};
    }

    pub fn bytes(c: *const Capture, bill: dsv41.Bill) u64 {
        return (c.restored.len + c.prompt.len) * @sizeOf(u32) + if (c.ready) |sn| sn.bytes(bill) else 0;
    }

    pub fn finish(c: *Capture, owner: *anyopaque, s: mlx.mlx_stream, st: *const dsv41.State) !void {
        if (c.armed) c.ready = try Snapshot.create(owner, s, st, c.prompt[0..c.at], true);
        gpa.free(c.prompt);
        c.prompt = &.{};
        c.armed = false;
    }

    /// The rows of a prompt step `ids` at `pos` that run in chunks: up to the capture, else all but the last.
    pub fn body(c: *const Capture, pos: usize, ids: []const u32) usize {
        return if (c.prompt.len != 0) @min(c.at -| pos, ids.len - 1) else ids.len - 1;
    }
};

pub fn Hooks(comptime Model: type) type {
    return struct {
        pub const table: abi.AuxHooks = blk: {
            var t = required;
            // A server built before it captures before the last token alone, and bills the rows that kept states share to each of them.
            if (@hasField(abi.AuxHooks, "begin_prompt_at")) t.begin_prompt_at = &beginPromptAt;
            if (@hasField(abi.AuxHooks, "held_bytes")) t.held_bytes = &heldBytes;
            break :blk t;
        };
        const required: abi.AuxHooks = .{
            .enabled = &enabled,
            .reserve = &reserve,
            .commit = &commit,
            .begin_prompt = &beginPrompt,
            .prefix_key = &prefixKey,
            .snapshot = &snapshot,
            .describe = &describe,
            .restore_at = &restoreAt,
            .slice = &slice,
            .handoff = &handoff,
            .free = &free,
            .bytes = &bytes,
            .import_plan = &importPlan,
            .export_arrays = &exportArrays,
            .import_arrays = &importArrays,
        };

        fn enabled(_: *anyopaque) callconv(.c) bool {
            return true;
        }

        fn reserve(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
            return .ok;
        }

        fn commit(mp: *anyopaque, slot: u32, len: u64) callconv(.c) Verdict {
            const m: *Model = @ptrCast(@alignCast(mp));
            const st = m.slots.get(slot) orelse return .refuse(.failed, "dsv41_tp: no slot to commit");
            if (st.prefix.ready) |sn| if (sn.st.n == len) return .ok;
            if (st.n == len and st.verify == null and !st.decoder_stale) return .ok;
            return .refuse(.unsupported, "dsv41_tp: no completed boundary here");
        }

        /// The request's pictures come here on rank zero alone, so nothing is kept of them: each rank's state takes its
        /// own from the prompt's steps.
        fn beginPrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), _: abi.Array, pos: u64, capture: bool) callconv(.c) Verdict {
            return begin(mp, slot, prompt.slice(), pos, prompt.len -| 1, capture);
        }

        pub fn beginPromptAt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), _: abi.Array, pos: u64, at: u64) callconv(.c) Verdict {
            return begin(mp, slot, prompt.slice(), pos, at, true);
        }

        fn begin(mp: *anyopaque, slot: u32, ids: []const u32, pos: u64, at: u64, capture: bool) Verdict {
            const m: *Model = @ptrCast(@alignCast(mp));
            if (pos > at or at >= ids.len) return .refuse(.failed, "dsv41_tp: a prompt needs a final token");
            if (pos == 0 and (!capture or ids.len == 1)) {
                m.drop(slot);
                return .ok;
            }
            const st = if (pos == 0) m.start(slot) catch |e| return .named(.failed, @errorName(e)) else m.at(slot, pos) orelse return .refuse(.failed, "dsv41_tp: prompt and restored position differ");
            const c = &st.prefix;
            if (c.restored.len != 0 and !std.mem.eql(u32, c.restored, ids[0..pos]))
                return .refuse(.failed, "dsv41_tp: restored tokens differ from prompt");
            if (pos == at and !capture) {
                c.deinit();
                return .ok;
            }
            const owned = gpa.dupe(u32, ids) catch |e| return .named(.failed, @errorName(e));
            c.deinit();
            c.* = .{ .prompt = owned, .at = at, .armed = capture };
            // An exact hit or a decode-end checkpoint already stands at its boundary.
            if (pos == at) {
                dspark.catchUp(m.mdl, gpa, &.{st}) catch |e| return .named(.failed, @errorName(e));
                c.finish(mp, m.s, st) catch |e| return .named(.failed, @errorName(e));
            }
            return .ok;
        }

        /// `media`: the whole request's rows; the ones inside `ids` count.
        fn prefixKey(mp: *anyopaque, ids: abi.Span(u32), media: abi.Array, out: *u64) callconv(.c) Verdict {
            const m: *Model = @ptrCast(@alignCast(mp));
            var chain: images.Chain = .{};
            if (media.ctx != null) {
                var pics = m.pictures(ids.slice(), .{ .ctx = media.ctx }) catch |e| return .named(.failed, @errorName(e));
                defer pics.deinit(gpa);
                chain.add(pics.keys);
            }
            out.* = chain.mix(identity(ids.slice()) ^ trial.salt());
            return .ok;
        }

        fn snapshot(mp: *anyopaque, slot: u32, out: *abi.Handle) callconv(.c) Verdict {
            out.* = null;
            const m: *Model = @ptrCast(@alignCast(mp));
            const st = m.slots.get(slot) orelse return .ok;
            const ready = st.prefix.ready orelse return .ok;
            st.prefix.ready = null;
            if (trial.keeps(ready.ids.len)) out.* = ready else ready.destroy();
            return .ok;
        }

        fn get(mp: *anyopaque, handle: abi.Handle) ?*Snapshot {
            const sn: *Snapshot = @ptrCast(@alignCast(handle orelse return null));
            return if (sn.owner == mp) sn else null;
        }

        fn describe(mp: *anyopaque, handle: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) Verdict {
            if (out.size < @sizeOf(abi.AuxSnapshotInfo)) return .refuse(.unsupported, "dsv41_tp: short snapshot info");
            const sn = get(mp, handle) orelse return .refuse(.failed, "dsv41_tp: missing or foreign snapshot");
            out.* = .{ .n = sn.st.n, .ids = .of(sn.ids), .prefix_key = sn.st.pictures.mix(identity(sn.ids) ^ sn.salt) };
            return .ok;
        }

        fn restoreAt(mp: *anyopaque, slot: u32, handle: abi.Handle, pos: u64) callconv(.c) Verdict {
            const m: *Model = @ptrCast(@alignCast(mp));
            const sn = get(mp, handle) orelse return .refuse(.failed, "dsv41_tp: missing or foreign snapshot");
            if (sn.st.n != pos or sn.ids.len != pos) return .refuse(.unsupported, "dsv41_tp: restore needs the exact boundary");
            if (m.slots.get(slot)) |live| if (live.verify != null) return .refuse(.busy, "dsv41_tp: verify still open");
            install(m, slot, sn) catch |e| return .named(.failed, @errorName(e));
            return .ok;
        }

        fn install(m: *Model, slot: u32, sn: *const Snapshot) !void {
            if (!sn.st.whole()) return error.RowsGone;
            const fresh = try gpa.create(dsv41.State);
            errdefer gpa.destroy(fresh);
            fresh.* = try clone(gpa, m.s, &sn.st, false, .live);
            errdefer fresh.deinit();
            fresh.prefix.restored = try gpa.dupe(u32, sn.ids);
            const entry = try m.slots.getOrPut(gpa, slot);
            if (entry.found_existing) {
                entry.value_ptr.*.deinit();
                gpa.destroy(entry.value_ptr.*);
            }
            entry.value_ptr.* = fresh;
        }

        fn slice(mp: *anyopaque, handle: abi.Handle, len: u64, out: *abi.Handle) callconv(.c) Verdict {
            out.* = null;
            const m: *Model = @ptrCast(@alignCast(mp));
            const sn = get(mp, handle) orelse return .refuse(.failed, "dsv41_tp: missing or foreign snapshot");
            if (len < sn.st.n) return .refuse(.unsupported, "dsv41_tp: a tensor prefix cannot be cut");
            const cut = Snapshot.create(mp, m.s, &sn.st, sn.ids, false) catch |e| return .named(.failed, @errorName(e));
            cut.salt = sn.salt;
            out.* = cut;
            return .ok;
        }

        fn handoff(mp: *anyopaque, from: u32, to: u32) callconv(.c) Verdict {
            const m: *Model = @ptrCast(@alignCast(mp));
            const st = m.slots.get(from) orelse return .refuse(.failed, "dsv41_tp: missing handoff source");
            if (st.verify != null or m.slots.contains(to)) return .refuse(.busy, "dsv41_tp: handoff slot busy");
            _ = m.slots.remove(from);
            m.slots.putAssumeCapacity(to, st);
            return .ok;
        }

        fn free(mp: *anyopaque, handle: abi.Handle) callconv(.c) void {
            if (get(mp, handle)) |sn| sn.destroy();
        }

        fn bytes(mp: *anyopaque, handle: abi.Handle) callconv(.c) u64 {
            return if (get(mp, handle)) |sn| sn.bytes(.whole) else 0;
        }

        pub fn heldBytes(mp: *anyopaque, handle: abi.Handle) callconv(.c) u64 {
            return if (get(mp, handle)) |sn| sn.bytes(.once) else 0;
        }

        const ram_only = Verdict.refuse(.unsupported, "dsv41_tp: RAM prefix cache only");

        fn importPlan(_: *anyopaque, _: abi.Str, peak: *u64) callconv(.c) Verdict {
            peak.* = 0;
            return ram_only;
        }

        fn exportArrays(_: *anyopaque, _: abi.Handle, out: *abi.AuxExport) callconv(.c) Verdict {
            out.tensor_len = 0;
            out.names_len = 0;
            out.header_len = 0;
            return ram_only;
        }

        fn importArrays(_: *anyopaque, _: abi.Span(u32), _: abi.Str, _: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) Verdict {
            out.* = null;
            return ram_only;
        }
    };
}

test "dsv41_tp prefix: partial clones unwind on allocation failure and stale state cannot be captured" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var mdl: dsv41.Dsv41Model = undefined;
    mdl.cfg = .{ .head_dim = 4, .sliding_window = 3, .dsv41_kv_sources = 1, .dsv41_index_sources = 1, .dsv4_index_head_dim = 2 };
    mdl.n_layers = 1;
    mdl.act = .float32;
    mdl.s = s;
    mdl.dspark = null;
    var st = try dsv41.initState(&mdl, t.allocator);
    defer st.deinit();
    st.n = 3;
    try st.hist.appendSlice(t.allocator, &.{ 1, 2, 3 });
    var sc = dsv41.Scope.init(t.allocator, s);
    defer sc.deinit();
    const proj = try sc.ones(&.{ 512, 8 }, .float32);
    const last = try sc.slice(proj, 0, 511, 512);
    st.layers[0].pend_kv = sc.out(try sc.slice(last, 1, 0, 4));
    st.layers[0].pend_gate = sc.out(try sc.slice(last, 1, 4, 8));
    try st.layers[0].comp.?.append(st.layers[0].pend_kv, s);
    try st.layers[0].idx_k.?.append(try sc.ones(&.{ 1, 2 }, .float32), s);
    const Case = struct {
        fn run(a: std.mem.Allocator, stream: mlx.mlx_stream, src: *const dsv41.State) !void {
            var dst = try clone(a, stream, src, true, .kept);
            defer dst.deinit();
            try dsv41.evalAll(&.{ src.layers[0].pend_kv, dst.layers[0].pend_kv });
            try std.testing.expect(mlx.mlx_array_data_float32(src.layers[0].pend_kv) != mlx.mlx_array_data_float32(dst.layers[0].pend_kv));
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Case.run, .{ s, &st });
    st.decoder_stale = true;
    try t.expectError(error.UncommittedPrefix, clone(t.allocator, s, &st, false, .kept));
    st.decoder_stale = false;
    try st.keepLate(proj, 0, 3);
    try t.expectError(error.UncommittedPrefix, clone(t.allocator, s, &st, false, .kept));
    st.dropLate();
    st.n += 1;
    try t.expectError(error.PrefixHistoryMismatch, clone(t.allocator, s, &st, false, .kept));
}
