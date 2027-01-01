//! Whether a prompt's tail stays in the pass that holds it. The server's 8,192-row chunks ran a tail of 512 to 1,706 rows past a multiple of 8,192 of the
//! whole chat as a chunk of its own, with MLX's split-K product in the router. The 32,768-row passes cut it off there too (`wide_tail.alone`), to round
//! as those chunks did, and read all experts once more for it. Nothing runs 8,192-row chunks any more. Only a pass that would be
//! longer than a chunk still gives its tail away: a new prompt's first one, which takes a tail of up to 16,384 rows.
const log = @import("mlx_serve").log;

var logged = false;

/// Where a pass at `pos` ends that would end at `whole`, and at `cut` with its tail by itself; `chunk`: the rows of a full pass.
pub fn end(pos: usize, whole: usize, cut: usize, chunk: usize) usize {
    if (cut == whole or whole - pos > chunk) return cut;
    if (!logged) log.info("[dsv41-whole-tail] a pass of {d} rows keeps its last {d}\n", .{ whole - pos, whole - cut });
    logged = true;
    return whole;
}
