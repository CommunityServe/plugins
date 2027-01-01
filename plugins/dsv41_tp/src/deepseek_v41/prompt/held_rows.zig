//! The first Engram table's rows for the next prompt of a kept chat, copied from the page cache's own pages. The table lies there whole (`holdCodes`)
//! and a round's rows and a prompt's from position 0 come out of its mapping; a prompt that starts behind kept rows read each row with a `pread` on
//! 32 threads, which wait for each other at the file's lock, while layer 1 waits for the rows. The same bytes.
const std = @import("std");
const log = @import("mlx_serve").log;

/// The reads that went this way, counted on the reader's thread.
pub var ran: std.atomic.Value(u32) = .init(0);

pub fn note(rows: usize) void {
    if (ran.fetchAdd(1, .monotonic) == 0) log.info("[dsv41-held-rows] {d} table rows of a kept chat's next prompt copied from memory\n", .{rows});
}
