//! The copied runner's own process state (scripts/sync_inkling2.py): mlx-serve's in-tree runner keeps it in `Shared`
//! cells, but a kit dylib binds every `Shared` to the server's cell of that name, and the server has none of the
//! runner's. Here each is a plain var of this dylib.

/// `name` keeps two vars of one type and initial value apart: Zig interns a returned struct by what its body captures.
pub fn Var(comptime T: type, comptime name: []const u8, comptime init: T) type {
    return struct {
        pub const var_name = name;
        var storage: T = init;

        pub inline fn get() *T {
            return &storage;
        }
    };
}
