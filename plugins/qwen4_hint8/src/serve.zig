//! ModelTable lifecycle, slot state map, cache layout, and weight filtering for qwen4_hint8.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const log = kit.log;
const cfg_mod = @import("../config.zig");
const env_file = @import("env_file.zig");
const ple_table = @import("ple_table.zig");
const load_mod = @import("load.zig");
const model_mod = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const hessian = @import("hessian.zig");
const wide_reserve = @import("wide_reserve.zig");

const gpa = std.heap.c_allocator;

pub const Served = struct {
    loaded: load_mod.LoadedModel,
    caps: abi.Caps,
    slots: std.AutoHashMapUnmanaged(u32, *model_mod.SlotState) = .empty,
    mtp_slots: std.AutoHashMapUnmanaged(u32, *mtp_mod.MtpSlotState) = .empty,
    open_verify_slot: ?u32 = null,

    fn slotFor(self: *Served, id: u32) !*model_mod.SlotState {
        if (self.slots.get(id)) |st| return st;
        const st = try gpa.create(model_mod.SlotState);
        errdefer gpa.destroy(st);
        st.* = try model_mod.SlotState.init(gpa, self.loaded.layers.len);
        errdefer st.deinit();
        try self.slots.put(gpa, id, st);
        return st;
    }

    fn mtpSlotFor(self: *Served, id: u32) !*mtp_mod.MtpSlotState {
        if (self.mtp_slots.get(id)) |ms| return ms;
        const ms = try gpa.create(mtp_mod.MtpSlotState);
        errdefer gpa.destroy(ms);
        ms.* = .{};
        try self.mtp_slots.put(gpa, id, ms);
        return ms;
    }

    fn releaseSlot(self: *Served, id: u32) void {
        if (self.slots.fetchRemove(id)) |kv| {
            kv.value.deinit();
            gpa.destroy(kv.value);
        }
        if (self.mtp_slots.fetchRemove(id)) |kv| {
            kv.value.deinit();
            gpa.destroy(kv.value);
        }
        if (self.open_verify_slot) |os| if (os == id) {
            self.open_verify_slot = null;
        };
        // The released slot's GDN state handles are freed by the engine; their addresses can be recycled
        // by another slot's next state, so drop every batched GDN state cache entry (ABA guard). Cheap
        // no-op beyond an epoch bump when the cache is disabled/empty.
        self.loaded.gdn_scratch.invalidateBatCache();
    }

    fn deinit(self: *Served) void {
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&self.loaded));
        var it = self.slots.valueIterator();
        while (it.next()) |st| {
            st.*.deinit();
            gpa.destroy(st.*);
        }
        self.slots.deinit(gpa);
        var mit = self.mtp_slots.valueIterator();
        while (mit.next()) |ms| {
            ms.*.deinit();
            gpa.destroy(ms.*);
        }
        self.mtp_slots.deinit(gpa);
        self.loaded.deinit();
        wide_reserve.releaseAndDisarmIfLast();
    }
};

fn servedOf(mp: *anyopaque) *Served {
    return @ptrCast(@alignCast(mp));
}

pub fn keepKey(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    return !ple_table.isUnusedModelKey(key.slice());
}

pub fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
    const c = cfg_mod.of(p);
    // Leave the vision tower out of the total safetensors size and count the whole PLE n-gram table, which is always held
    // in memory, so the host memory planner sees the GPU footprint plus the table (ple_table.residentPackBytes).
    const rows: u64 = if (ple_table.NgramHash.init(c.vocab_size, c.ngram_size, c.heads_per_ngram, c.ngram_vocab_base, c.ngram_vocab_divisor, c.ngram_seed, 0, c.ngram_eos)) |h| h.total_rows else |_| 0;
    // A table outside the pack (its block, or MLX_SERVE_QWEN4_NGRAM_TABLE, which load.zig reads first) is not in `shards`.
    const external = c.ple_ngram_table.present or std.c.getenv("MLX_SERVE_QWEN4_NGRAM_TABLE") != null;
    out.* = ple_table.residentPackBytes(shards, c.ple_ngram_format, rows, external);
    return .ok;
}

pub fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = cfg_mod.of(p);
    out.* = .{
        .ssm_checkpoint = c.ssmCheckpointBytes(),
    };
}

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = cfg_mod.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    for (out[0..n], first..) |*l, li| {
        l.* = if (c.isFullLayer(@intCast(li)))
            .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim }
        else
            .{ .kind = .linear };
    }
    return n;
}

pub fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const c = cfg_mod.of(ctx.parsed);
    env_file.loadDefaultsForPack(c.hint8.is_hint4l_experts);
    const src = ctx.weights orelse {
        out.* = abi.Verdict.refuse(.failed, "qwen4_hint8: LoadCtx.weights is null");
        return null;
    };
    const s: mlx.mlx_stream = if (ctx.stream.ctx != null) .{ .ctx = ctx.stream.ctx } else mlx.gpuStream();

    const loaded = load_mod.load(gpa, c, ctx.model_dir.slice(), src, s) catch |e| {
        log.err("[qwen4_hint8] load failed: {s}\n", .{@errorName(e)});
        out.* = abi.Verdict.named(.failed, @errorName(e));
        return null;
    };
    if (std.c.getenv("MLX_SERVE_QWEN4_POOL_CAP_MB")) |raw| {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const cap_mb = std.fmt.parseInt(usize, trimmed, 10) catch 0;
        if (cap_mb > 0 and cap_mb <= 32768) {
            var prev_cap: usize = 0;
            if (mlx.mlx_set_cache_limit(&prev_cap, cap_mb * 1024 * 1024) == 0) {
                log.info("[qwen4_hint8] MLX buffer-pool cap set to {d} MB (was {d} MB)\n", .{ cap_mb, prev_cap >> 20 });
            }
        }
    }
    wide_reserve.acquireAndArmIfEnabled();
    @import("attn.zig").prewarmIfEnabled(s);
    @import("gdn.zig").prewarmIfEnabled(s);
    @import("hint8_moe.zig").prewarmIfEnabled(s);
    @import("hc.zig").prewarmIfEnabled(s);
    @import("ple.zig").prewarmIfEnabled(s);
    @import("mtp.zig").prewarmIfEnabled(s);

    // Move the model to its final heap address BEFORE any model-pointer prewarm: model.zig keys its
    // compile registry by `@intFromPtr(m)` and stores `m` inside each compiled closure, so prewarming
    // a stack temporary leaked dead-address entries that real requests never hit.
    const sv = gpa.create(Served) catch {
        var l = loaded;
        l.deinit();
        wide_reserve.releaseAndDisarmIfLast();
        out.* = abi.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };
    sv.* = .{ .loaded = loaded, .caps = ctx.parsed.caps };
    @import("gdn.zig").ensureScratch(c, &sv.loaded.gdn_scratch, s) catch {};
    if (sv.loaded.gdn_scratch.q_scale.ctx != null) {
        const sc_buf = [_]mlx.mlx_array{
            sv.loaded.gdn_scratch.q_scale,
            sv.loaded.gdn_scratch.k_scale,
            sv.loaded.gdn_scratch.ones_dk,
            sv.loaded.gdn_scratch.eps_arr,
        };
        const sc_ev = mlx.mlx_vector_array_new_data(&sc_buf, sc_buf.len);
        defer _ = mlx.mlx_vector_array_free(sc_ev);
        mlx.check(mlx.mlx_eval(sc_ev)) catch {};
    }
    @import("mtp.zig").prewarmVerifyDecodeIfEnabled(&sv.loaded, s);
    @import("model.zig").prewarmIfEnabled(&sv.loaded, s);
    out.* = .ok;
    return sv;
}

pub fn unload(mp: *anyopaque) callconv(.c) void {
    hessian.deinit();
    const sv = servedOf(mp);
    sv.deinit();
    gpa.destroy(sv);
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    if (!abi.declaresMode(sv.caps, f.mode)) {
        return abi.Verdict.refuse(.unsupported, "qwen4_hint8: forward mode not declared");
    }
    if (f.mode == .batched_rows) {
        if (f.rows != 1 or f.ids.ctx != null) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: batched_rows requires rows==1");
        }
        const n_slots = f.positions.len;
        if (n_slots == 0 or n_slots > mtp_mod.max_group_lanes) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: batched_rows supports 1..64 slots");
        }
        if (n_slots > 1) {
            var slots_buf: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
            var mtp_buf: [mtp_mod.max_group_lanes]?*mtp_mod.MtpSlotState = undefined;
            const has_mtp = (sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null;
            for (0..n_slots) |si| {
                const sid: u32 = if (f.slots.len > si) f.slots.slice()[si] else @intCast(si);
                slots_buf[si] = sv.slotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e));
                mtp_buf[si] = if (has_mtp)
                    sv.mtpSlotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e))
                else
                    null;
            }
            mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
            model_mod.forwardBatched(&sv.loaded, slots_buf[0..n_slots], mtp_buf[0..n_slots], f, out) catch |e| {
                return abi.Verdict.named(.failed, @errorName(e));
            };
            return .ok;
        }
    }
    const slot_id: u32 = if (f.slots.len > 0) f.slots.slice()[0] else 0;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const mtp_slot: ?*mtp_mod.MtpSlotState = if ((sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null)
        sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e))
    else
        null;
    mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
    model_mod.forward(&sv.loaded, slot, mtp_slot, f, out) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    return .ok;
}

pub fn releaseSlot(mp: *anyopaque, slot_id: u32) callconv(.c) void {
    servedOf(mp).releaseSlot(slot_id);
}

pub fn draftActive(mp: *anyopaque) callconv(.c) bool {
    const sv = servedOf(mp);
    return (sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null;
}

pub fn draftStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    const slot_id: u32 = if (f.slots.len > 0) f.slots.slice()[0] else 0;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const ms = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    mtp_mod.draftStep(&sv.loaded, mw_opt, slot, ms, f, out) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    return .ok;
}

pub fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    const slot_id: u32 = if (f.slots.len > 0) f.slots.slice()[0] else 0;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const ms = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    if (sv.open_verify_slot) |prev_sid| {
        if (prev_sid != slot_id) {
            if (sv.mtp_slots.get(prev_sid)) |prev_ms| {
                prev_ms.clearOpenVerify();
            }
            sv.open_verify_slot = null;
        }
    }
    sv.open_verify_slot = slot_id;
    mtp_mod.draftVerify(&sv.loaded, mw_opt, slot, ms, f, out) catch |e| {
        sv.open_verify_slot = null;
        return abi.Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

pub fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    const slot_id = sv.open_verify_slot orelse return abi.Verdict.named(.failed, "MtpNoOpenVerify");
    sv.open_verify_slot = null;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const ms = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    mtp_mod.draftFinish(&sv.loaded, mw_opt, slot, ms, accepted, out) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    return .ok;
}

pub fn draftGroupWidth(mp: *anyopaque) callconv(.c) u32 {
    const sv = servedOf(mp);
    if (sv.loaded.dflash2 == null) return 1;
    return mtp_mod.configuredGroupWidth();
}

pub fn draftStepGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no dflash2 drafter");
    if (n == 0) return .ok;
    if (n < 1 or n > mtp_mod.max_group_lanes) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported group size");
    if (sv.open_verify_slot) |prev_sid| {
        if (sv.mtp_slots.get(prev_sid)) |prev_ms| prev_ms.clearOpenVerify();
        sv.open_verify_slot = null;
    }
    const nu: usize = @intCast(n);
    var trunk_slots: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
    var mtp_slots: [mtp_mod.max_group_lanes]*mtp_mod.MtpSlotState = undefined;
    for (0..nu) |k| {
        const slot_id: u32 = if (fs[k].slots.len > 0) fs[k].slots.slice()[0] else 0;
        trunk_slots[k] = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        mtp_slots[k] = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    return mtp_mod.draftStepGroup(&sv.loaded, mw_opt, trunk_slots[0..nu], mtp_slots[0..nu], fs[0..nu], outs[0..nu]) catch |e|
        abi.Verdict.named(.failed, @errorName(e));
}

pub fn draftVerifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    if (n == 0) return .ok;
    if (n > mtp_mod.max_group_lanes) return abi.Verdict.named(.failed, "InvalidVerifyGroup");
    if (sv.open_verify_slot) |prev_sid| {
        if (sv.mtp_slots.get(prev_sid)) |prev_ms| prev_ms.clearOpenVerify();
        sv.open_verify_slot = null;
    }
    const nu: usize = @intCast(n);
    var trunk_slots: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
    var mtp_slots: [mtp_mod.max_group_lanes]*mtp_mod.MtpSlotState = undefined;
    for (0..nu) |k| {
        const slot_id: u32 = if (fs[k].slots.len > 0) fs[k].slots.slice()[0] else 0;
        trunk_slots[k] = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        mtp_slots[k] = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    if (nu == 1) {
        const slot_id: u32 = if (fs[0].slots.len > 0) fs[0].slots.slice()[0] else 0;
        sv.open_verify_slot = slot_id;
    }
    mtp_mod.draftVerifyGroup(&sv.loaded, mw_opt, trunk_slots[0..nu], mtp_slots[0..nu], fs[0..nu], outs[0..nu]) catch |e| {
        sv.open_verify_slot = null;
        return abi.Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

pub fn draftFinishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    if (n == 0) return .ok;
    if (n > mtp_mod.max_group_lanes) return abi.Verdict.named(.failed, "InvalidVerifyGroup");
    sv.open_verify_slot = null;
    const nu: usize = @intCast(n);
    var trunk_slots: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
    var mtp_slots: [mtp_mod.max_group_lanes]*mtp_mod.MtpSlotState = undefined;
    for (0..nu) |k| {
        const slot_id = slots[k];
        trunk_slots[k] = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        mtp_slots[k] = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    mtp_mod.draftFinishGroup(&sv.loaded, mw_opt, trunk_slots[0..nu], mtp_slots[0..nu], accepted[0..nu], outs[0..nu]) catch |e|
        return abi.Verdict.named(.failed, @errorName(e));
    return .ok;
}
