// The same settled ids go to freeAfter and the host, including the bonus.
const uint row = thread_position_in_grid.x, width = cfg[0], rows = cfg[2];
if (row < rows) {
    const uint r = row / (width + 1), i = row % (width + 1);
    const uint k = uint(decision[2 * r]), a = 2 * r, b = a + 2 * (rows / (width + 1));
    const float total = both[a] + both[b];
    const bool left = decision[a + 1] * total < both[a];
    // Both ranks see the same totals. Report failure in the usual id read.
    words[row] = metal::isnan(total) || metal::isnan(norms[row]) ? -2 : i < k ? drafts[row] :
        i == k && k < width && total > 0.0f ? int(both[(left ? a : b) + 1]) : ordinary[row];
}
