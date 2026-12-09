//! Process-wide state under `-Dunits`. A plugin unit (`src/unit.zig`) compiles its own copy of whatever code it
//! reaches, globals included, so state the host sets or reads (CLI choices, memory accounting, the cluster, the MLX
//! error latch, the log sink) would split into one copy per unit. `Shared` keeps the storage in the host and hands a
//! unit the host's address, by an exported C function per name. Outside `-Dunits` it is a plain global.
//! `scripts/unit_globals.py` fails on a duplicated global that is neither shared nor listed as safe to duplicate.

/// True when compiled into a plugin unit: its root declares `mlx_serve_unit`.
pub const in_unit = @hasDecl(@import("root"), "mlx_serve_unit");

const std = @import("std");

// 26.12.2 names shared-cell symbols with a layout-hash suffix (the server exports
// the suffixed name); the hash must be computed identically here so a unit binds
// the server's cell instead of an unsuffixed name that no longer exists.
fn layoutHash(comptime T: type) u32 {
    @setEvalBranchQuota(1_000_000);
    return comptime std.hash.Fnv1a_32.hash(layout(T));
}

/// Size, alignment and every field's offset, through the structs, optionals, arrays and unions stored in place.
fn layout(comptime T: type) []const u8 {
    comptime var s: []const u8 = std.fmt.comptimePrint("{d}/{d}", .{ @sizeOf(T), @alignOf(T) });
    switch (@typeInfo(T)) {
        .@"struct" => |st| inline for (st.field_names, st.field_types, st.field_attrs) |n, F, a| {
            if (!a.@"comptime") s = s ++ std.fmt.comptimePrint("({d}:", .{@offsetOf(T, n)}) ++ layout(F) ++ ")";
        },
        .@"union" => |u| inline for (u.field_types) |F| {
            s = s ++ "|" ++ layout(F);
        },
        .optional => |o| s = s ++ "?" ++ layout(o.child),
        .array => |a| s = s ++ "[" ++ layout(a.child),
        else => {},
    }
    return s;
}

pub fn Shared(comptime T: type, comptime name: []const u8, comptime init: T) type {
    return struct {
        var storage: T = init;
        var cached: ?*T = null;
        const sym: [:0]const u8 = std.fmt.comptimePrint("mlx_serve_shared_{s}_{x:0>8}", .{ name, layoutHash(T) });

        fn addr() callconv(.c) *anyopaque {
            return &storage;
        }

        comptime {
            if (!in_unit) @export(&addr, .{ .name = sym });
        }

        pub inline fn get() *T {
            if (!in_unit) return &storage;
            if (cached) |p| return p;
            const f = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = sym });
            const p: *T = @ptrCast(@alignCast(f()));
            cached = p;
            return p;
        }
    };
}

/// A `threadlocal` the host and every unit share: the host holds the storage, and a unit takes the CURRENT thread's
/// slot from the host on every access (each thread's address differs, so nothing is cached).
pub fn SharedThreadLocal(comptime T: type, comptime name: []const u8, comptime init: T) type {
    return struct {
        threadlocal var storage: T = init;
        const sym: [:0]const u8 = std.fmt.comptimePrint("mlx_serve_shared_tls_{s}_{x:0>8}", .{ name, layoutHash(T) });

        fn addr() callconv(.c) *anyopaque {
            return @ptrCast(&storage);
        }

        comptime {
            if (!in_unit) @export(&addr, .{ .name = sym });
        }

        pub inline fn get() *T {
            if (!in_unit) return &storage;
            const f = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = sym });
            return @ptrCast(@alignCast(f()));
        }
    };
}

test "SharedThreadLocal: each thread starts at init and keeps its own value" {
    const S = SharedThreadLocal(u32, "test_shared_tls", 3);
    S.get().* = 9;
    var other: u32 = 0;
    const t = try @import("std").Thread.spawn(.{}, struct {
        fn run(out: *u32) void {
            out.* = S.get().*;
        }
    }.run, .{&other});
    t.join();
    try @import("std").testing.expectEqual(@as(u32, 3), other);
    try @import("std").testing.expectEqual(@as(u32, 9), S.get().*);
}

test "Shared: outside a unit the storage is the module's own and starts at init" {
    const S = Shared(u32, "test_shared_counter", 7);
    try @import("std").testing.expectEqual(@as(u32, 7), S.get().*);
    S.get().* += 1;
    try @import("std").testing.expectEqual(@as(u32, 8), S.get().*);
}
