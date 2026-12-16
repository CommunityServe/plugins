//! copied_from: ddalcu/mlx-serve@4e554b68 src/sdk/media/job.zig (MIT): the request body reader and the job
//! verdicts the speech job uses. The kit does not carry the server's media-job module.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const mlx = kit.mlx;

const Verdict = abi.Verdict;

/// A request's JSON object. `parse` refuses anything but an object.
pub const Body = struct {
    parsed: std.json.Parsed(std.json.Value),

    pub fn parse(a: std.mem.Allocator, json: []const u8) ?Body {
        const p = std.json.parseFromSlice(std.json.Value, a, json, .{}) catch return null;
        if (p.value != .object) {
            p.deinit();
            return null;
        }
        return .{ .parsed = p };
    }

    pub fn deinit(b: *Body) void {
        b.parsed.deinit();
    }

    pub fn get(b: *const Body, key: []const u8) ?std.json.Value {
        return b.parsed.value.object.get(key);
    }

    pub fn str(b: *const Body, key: []const u8) ?[]const u8 {
        const v = b.get(key) orelse return null;
        return if (v == .string) v.string else null;
    }

    /// True only for the literal `true`.
    pub fn flag(b: *const Body, key: []const u8) bool {
        const v = b.get(key) orelse return false;
        return v == .bool and v.bool;
    }

    pub fn float(b: *const Body, key: []const u8) ?f64 {
        const v = b.get(key) orelse return null;
        return switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => null,
        };
    }

    /// A whole non-negative number: null when absent, `error.NotWhole` for any other value (4.9, -1, "4"), which the
    /// caller refuses by name.
    pub fn whole(b: *const Body, key: []const u8) error{NotWhole}!?u64 {
        const v = b.get(key) orelse return null;
        return if (v == .integer and v.integer >= 0) @intCast(v.integer) else error.NotWhole;
    }
};

/// A failed job: `busy` when it ran out of memory (the machine's capacity, as chat's 503), else `failed`.
pub fn failure(err: anyerror, comptime what: []const u8) Verdict {
    const oom = err == error.OutOfMemory or mlx.gpuContextLost() or
        if (mlx.peekErrorName()) |n| std.mem.eql(u8, n, "OutOfMemory") else false;
    return Verdict.refuse(if (oom) .busy else .failed, what);
}

pub const client_left = Verdict.refuse(.failed, "the client left");

/// A failure the GPU latched during the job, by class, else null: a stage read on the host comes back as zeros when its
/// command buffer failed.
pub fn latched() ?Verdict {
    return if (mlx.peekErrorName() != null) failure(error.MlxFailure, "generation failed") else null;
}
