//! The one owner of a decode round's persistent writes.
//!
//! An MLX `async_eval` attaches its Metal shared event to every array it evaluates, and an array holds that event
//! until the array is freed or read again. A persistent slot array written lazily and never evaluated keeps its whole
//! graph, and every event in it, alive until the slot resets; long generations then run out of MTLSharedEvents
//! (about 65,535 per process) and abort with "Failed to create Metal shared event".
//!
//! The rule this type keeps: every array a round leaves in persistent slot state is evaluated by the end of the next
//! verify. The commit hands each such array to `put`; `seal` evaluates the `.now` set at the end of the commit (through
//! the commit's batch when it has one); the `.next_verify` set (`MLX_SERVE_QWEN4_DFLASH2_DEFER_COMMIT=1/2`) rides the
//! next verify's last async step (`evalWithNext`), when the layers before it have already scheduled the ones they read,
//! or is evaluated at the next plain forward's start, whichever comes first. The slot frees what is left when it resets.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const cmm = @import("common.zig");

const Array = cmm.Array;

pub const When = enum {
    /// Evaluated when the commit seals the round.
    now,
    /// Evaluated with the next verify's last async step (or at the next plain forward's start).
    next_verify,
};

pub const RoundWrites = struct {
    now: std.ArrayList(Array) = .empty,
    next: std.ArrayList(Array) = .empty,

    /// Record a persistent array. Null handles and arrays already evaluated (no graph, no event to pin) are skipped;
    /// the set holds its own handle to the rest.
    pub fn put(self: *RoundWrites, alloc: std.mem.Allocator, a: Array, when: When) !void {
        if (a.ctx == null) return;
        var avail = false;
        if (mlx._mlx_array_is_available(&avail, a) == 0 and avail) return;
        const list = switch (when) {
            .now => &self.now,
            .next_verify => &self.next,
        };
        try list.ensureUnusedCapacity(alloc, 1);
        list.appendAssumeCapacity(try cmm.cloneArr(a));
    }

    pub fn putAll(self: *RoundWrites, alloc: std.mem.Allocator, arrs: []const Array, when: When) !void {
        for (arrs) |a| try self.put(alloc, a, when);
    }

    /// End of the commit: the `.now` set is evaluated in this round. With `batch_items` (a group commit's batch, flushed
    /// once after every lane commits) the handles move into it; otherwise they are evaluated here.
    pub fn seal(self: *RoundWrites, alloc: std.mem.Allocator, batch_items: ?*std.ArrayList(Array)) !void {
        if (self.now.items.len == 0) return;
        if (batch_items) |b| {
            try b.ensureUnusedCapacity(alloc, self.now.items.len);
            b.appendSliceAssumeCapacity(self.now.items);
            self.now.clearRetainingCapacity();
            return;
        }
        evalAsync(self.now.items);
        freeAll(&self.now);
    }

    /// Evaluate the deferred set: an `async_eval` that encodes only the arrays not yet scheduled, then release them.
    pub fn flushNext(self: *RoundWrites) void {
        if (self.next.items.len == 0) return;
        evalAsync(self.next.items);
        freeAll(&self.next);
    }

    pub fn deinit(self: *RoundWrites, alloc: std.mem.Allocator) void {
        freeAll(&self.now);
        freeAll(&self.next);
        self.now.deinit(alloc);
        self.next.deinit(alloc);
        self.* = .{};
    }
};

/// A verify's last async step for the slots it verifies: `step` (that step's own outputs) and every slot's deferred
/// set evaluated via `async_eval` in fixed 2048-handle chunks (no allocation; 1 call whenever total <= 2048); the
/// deferred handles are released after all chunks are scheduled. Arrays the verify's earlier steps already scheduled
/// cost only a status check there.
pub fn evalWithNext(writes: []const *RoundWrites, step: []const Array) void {
    var buf: [2048]Array = undefined;
    var n: usize = step.len;
    for (writes) |wr| n += wr.next.items.len;
    if (n == step.len) {
        evalAsync(step);
        return;
    }
    var at: usize = 0;
    var step_off: usize = 0;
    while (step_off < step.len) {
        const take = @min(buf.len - at, step.len - step_off);
        @memcpy(buf[at .. at + take], step[step_off .. step_off + take]);
        at += take;
        step_off += take;
        if (at == buf.len) {
            evalAsync(buf[0..at]);
            at = 0;
        }
    }
    for (writes) |wr| {
        var wi: usize = 0;
        while (wi < wr.next.items.len) {
            const take = @min(buf.len - at, wr.next.items.len - wi);
            @memcpy(buf[at .. at + take], wr.next.items[wi .. wi + take]);
            at += take;
            wi += take;
            if (at == buf.len) {
                evalAsync(buf[0..at]);
                at = 0;
            }
        }
    }
    if (at > 0) evalAsync(buf[0..at]);
    for (writes) |wr| freeAll(&wr.next);
}

fn freeAll(list: *std.ArrayList(Array)) void {
    for (list.items) |a| _ = mlx.mlx_array_free(a);
    list.clearRetainingCapacity();
}

fn evalAsync(arrs: []const Array) void {
    if (arrs.len == 0) return;
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    const rc = mlx.mlx_async_eval(vec);
    if (rc != 0) kit.log.warn("[qwen4_hint8] mlx_async_eval returned rc={d}\n", .{rc});
}
