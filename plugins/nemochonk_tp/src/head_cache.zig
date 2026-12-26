//! The MTP head's keys and values of one request, behind the cache operations the attention layers use. The server's
//! caches hold the trunk's layers only, and the head's rows lag them by one.
const abi = @import("mlx_serve").abi.plugin;
const mlx = @import("mlx_serve").mlx;
const Array = mlx.mlx_array;
const Verdict = abi.Verdict;

const STEP = 1024;

pub const Cache = struct {
    k: Array = .{},
    v: Array = .{},
    /// Rows held. Rows past it are free to overwrite: a shorter `len` is all a rewind takes.
    len: u32 = 0,

    pub fn deinit(self: *Cache) void {
        for ([_]Array{ self.k, self.v }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        self.* = .{};
    }

    pub fn handle(self: *Cache) abi.Handle {
        return @ptrCast(self);
    }

    fn write(self: *Cache, buf: *Array, x: Array, s: mlx.mlx_stream) !Array {
        const sh = mlx.getShape(x)[0..4].*;
        const end: c_int = @as(c_int, @intCast(self.len)) + sh[2];
        const strides = [_]c_int{ 1, 1, 1, 1 };
        const have = if (buf.ctx == null) 0 else mlx.getShape(buf.*)[2];
        if (end > have) {
            const room = @divTrunc(end + @divTrunc(end, 2) + STEP - 1, STEP) * STEP;
            var grown = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(grown);
            try mlx.check(mlx.mlx_zeros(&grown, &[_]c_int{ sh[0], sh[1], room, sh[3] }, 4, mlx.mlx_array_dtype(x), s));
            if (self.len > 0) {
                const stop = [_]c_int{ sh[0], sh[1], @intCast(self.len), sh[3] };
                var old = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(old);
                try mlx.check(mlx.mlx_slice(&old, buf.*, &[_]c_int{ 0, 0, 0, 0 }, 4, &stop, 4, &strides, 4, s));
                var filled = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(filled);
                try mlx.check(mlx.mlx_slice_update(&filled, grown, old, &[_]c_int{ 0, 0, 0, 0 }, 4, &stop, 4, &strides, 4, s));
                _ = mlx.mlx_array_free(grown);
                grown = filled;
            }
            if (buf.ctx != null) _ = mlx.mlx_array_free(buf.*);
            buf.* = grown;
        }
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        const stop = [_]c_int{ sh[0], sh[1], end, sh[3] };
        try mlx.check(mlx.mlx_slice_update(&next, buf.*, x, &[_]c_int{ 0, 0, @intCast(self.len), 0 }, 4, &stop, 4, &strides, 4, s));
        var seen = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(seen);
        try mlx.check(mlx.mlx_slice(&seen, next, &[_]c_int{ 0, 0, 0, 0 }, 4, &stop, 4, &strides, 4, s));
        _ = mlx.mlx_array_free(buf.*);
        buf.* = next;
        return seen;
    }
};

fn of(h: abi.Handle) *Cache {
    return @ptrCast(@alignCast(h.?));
}

fn len(h: abi.Handle, _: u32) callconv(.c) u64 {
    return of(h).len;
}

fn append(h: abi.Handle, _: u32, k: abi.Array, v: abi.Array, _: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) Verdict {
    const c = of(h);
    const st: mlx.mlx_stream = .{ .ctx = s.ctx };
    const rows: u32 = @intCast(mlx.getShape(.{ .ctx = k.ctx })[2]);
    const seen_k = c.write(&c.k, .{ .ctx = k.ctx }, st) catch |e| return Verdict.named(.failed, @errorName(e));
    const seen_v = c.write(&c.v, .{ .ctx = v.ctx }, st) catch |e| {
        _ = mlx.mlx_array_free(seen_k);
        return Verdict.named(.failed, @errorName(e));
    };
    c.len += rows;
    out.k = .{ .ctx = seen_k.ctx };
    out.v = .{ .ctx = seen_v.ctx };
    out.owned = true;
    return .ok;
}

fn release(seen: *abi.KvView) callconv(.c) void {
    for ([_]*abi.Array{ &seen.k, &seen.v }) |x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
        x.* = .{};
    };
}

const no = "nemochonk_tp: the head's cache holds rows only";

fn appendRing(_: abi.Handle, _: u32, _: abi.Array, _: abi.Array, _: u32, _: u32, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, no);
}
fn view(_: abi.Handle, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, no);
}
fn appendRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, no);
}
fn state(_: abi.Handle, _: u32, _: abi.StateSlot) callconv(.c) abi.Array {
    return .{};
}
fn setState(_: abi.Handle, _: u32, _: abi.StateSlot, _: abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, no);
}
fn stateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
    return .{};
}
fn setStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, no);
}

pub const ops: abi.CacheOps = .{
    .len = &len,
    .append = &append,
    .append_ring = &appendRing,
    .view = &view,
    .release = &release,
    .append_rows = &appendRows,
    .state = &state,
    .set_state = &setState,
    .state_rows = &stateRows,
    .set_state_rows = &setStateRows,
};
