//! A copied model's process-wide state, held by this plugin: the server shares its own model's cells across its
//! images (`kit.util.shared`), and this dylib's copy of the model is not the server's, so it keeps its own.

pub fn Cell(comptime T: type, comptime init: T) type {
    return struct {
        var storage: T = init;

        pub inline fn get() *T {
            return &storage;
        }
    };
}
