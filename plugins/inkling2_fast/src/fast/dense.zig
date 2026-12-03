//! TRUNK_Q8 (lossy): the `dense` site. A dense trunk tensor inkling2 loads (an attention or dynamic-conv projection,
//! the embedding, the head) handed back as MLX's 8-bit affine at group 64, the values `tests/convert_inkling2.py --bits
//! 8` stores. Ported from mlx-serve's inkling2 `quant8` (plugin.zig at d163e053f).

const kit = @import("mlx_serve");
const launch = @import("launch.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const Array = ops.Array;

/// The group `tests/convert_inkling2.py` quantizes at.
pub const group = 64;

/// `a.w` `[out, in]` as 8-bit affine, evaluated; the caller (inkling2) frees its dense handle.
pub fn quant8(a: *const abi.Dense, s: mlx.mlx_stream) !abi.Weight {
    const w = launch.arr(a.w);
    if (w.ctx == null or ops.shape(w).len != 2 or @rem(ops.shape(w)[1], group) != 0) return error.Inkling2Int8DenseShape;
    var v = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_quantize(&v, w, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
    var parts: [3]Array = @splat(.{ .ctx = null });
    errdefer for (parts) |p| if (p.ctx != null) {
        _ = mlx.mlx_array_free(p);
    };
    for (&parts, 0..) |*p, k| {
        p.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(p, v, k));
    }
    try ops.evalMany(&parts);
    return .{ .w = launch.abiArr(parts[0]), .scales = launch.abiArr(parts[1]), .biases = launch.abiArr(parts[2]), .mode = .affine, .bits = 8, .group_size = group };
}
