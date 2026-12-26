//! A prompt's last chunk that absorbs a wide tail. The engine's chunk loop and a model that reads ahead for its next
//! chunk both ask here, so they agree on that chunk's width.
//! copied_from: mlx-serve src/sdk/config/wide_tail.zig at 60ae12c3 (trimmed).

const std = @import("std");

pub const Mode = enum {
    off,
    /// Only a prompt that then runs as one chunk (a DeepSeek-V4.1 tensor pair's).
    first,

    /// The tail the chunk at `pos` absorbs as a prompt's last `chunk`-row one, where a chunk runs up to `max` rows:
    /// half a chunk, while the two stay one chunk.
    pub fn bound(mode: Mode, pos: usize, chunk: usize, max: usize) usize {
        if (mode == .off or (mode == .first and pos != 0)) return 0;
        return @min(chunk / 2, max -| chunk);
    }
};

/// Where the chunk that starts at `pos` ends when its last chunk absorbs a tail of up to `tail` rows (0: none): the
/// prompt's end where a full `chunk` would leave such a tail, else `own_end`, the engine's own choice.
pub fn end(pos: usize, prefix_len: usize, chunk: usize, own_end: usize, tail: usize) usize {
    return if (tail != 0 and own_end == pos + chunk and own_end < prefix_len and prefix_len - own_end <= tail) prefix_len else own_end;
}

/// A prompt's tail that runs as a chunk of its own under a wider chunk (`alone`): `min` to `max - 1` rows past the
/// prompt's last multiple of `grid` rows, as at `grid`-row chunks, where a model can run so short a chunk on other
/// kernels than a wider chunk's rows.
pub const Alone = struct {
    grid: usize,
    min: usize,
    max: usize,

    /// A DeepSeek-V4.1 tensor pair's, for `grid`-row chunks whose last one merges a tail under `merge` rows: up to the
    /// rows from which a GEMM over the `hidden` channels is MLX's regular kernel (K < 3 M). A chunk under them runs its
    /// router on MLX's split-K kernel.
    pub fn of(grid: usize, merge: usize, hidden: usize) Alone {
        return .{ .grid = grid, .min = merge, .max = hidden / 3 + 1 };
    }
};

/// Where the chunk that starts at `pos` ends: `own_end`, or where that is the prompt's and the chunk holds such a
/// tail after other rows, the prompt's last multiple of `a.grid` rows, so the tail is the next chunk. The grid counts
/// from the prompt's first row, as the `a.grid`-row chunks do, whatever the chunk's own start.
pub fn alone(a: ?Alone, pos: usize, prefix_len: usize, own_end: usize) usize {
    const r = a orelse return own_end;
    if (r.grid == 0 or own_end != prefix_len) return own_end;
    const cut = prefix_len / r.grid * r.grid;
    const tail = prefix_len - cut;
    return if (cut > pos and tail >= r.min and tail < r.max) cut else own_end;
}
