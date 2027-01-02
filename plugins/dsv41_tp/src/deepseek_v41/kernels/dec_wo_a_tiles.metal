// Eight neighbouring groups finish a tile. Five tiles per head.
// The first two own seven passes and the others six, each pass 32 rows.
const int task_id = int(threadgroup_position_in_grid.x);
const int hh = task_id % HPG, g = task_id / (5 * HPG), h = g * HPG + hh;
const int tile = (task_id / HPG) % 5;
const int passes = tile < 2 ? NP : NP - 1;
const int offset = (tile * (NP - 1) + metal::min(tile, 2)) * (NSG * NR);
const int rows = int(pacc_shape[0]), start = 0, live_rows = R;
constexpr int NTHR = NSG * 32, KW = HPG * D / 4, KG = HPG * D / 32, D4 = D / 4;
const int NT = NSG * NR * passes;
constexpr int PITCH = D + 8;
const uint row0 = uint(g * OL + offset) + sg * NR;
