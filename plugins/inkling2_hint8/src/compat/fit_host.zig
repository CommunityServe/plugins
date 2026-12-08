const std = @import("std");
const builtin = @import("builtin");

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;

var chip_buf: [128]u8 = @splat(0);

pub fn chipBrand() []const u8 {
    if (comptime builtin.os.tag != .macos) return "unknown";
    var len: usize = chip_buf.len;
    if (sysctlbyname("machdep.cpu.brand_string", &chip_buf, &len, null, 0) != 0 or len == 0) {
        return "Apple";
    }
    const n = std.mem.indexOfScalar(u8, chip_buf[0..len], 0) orelse len;
    return chip_buf[0..n];
}

pub fn totalMemBytes() u64 {
    if (comptime builtin.os.tag != .macos) return 0;
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (sysctlbyname("hw.memsize", &mem, &len, null, 0) != 0) return 0;
    return mem;
}
