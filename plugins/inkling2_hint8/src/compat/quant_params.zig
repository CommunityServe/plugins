const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;

pub const QuantParams = @FieldType(kit.bases.blocks.moe.Bank, "qp");
pub const QuantMode = @FieldType(QuantParams, "mode");

pub fn quantModeFromString(name: []const u8) ?QuantMode {
    return std.meta.stringToEnum(QuantMode, name);
}

pub fn affineParamsFromGeometry(w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: u32) ?QuantParams {
    if (sc.ctx == null or in_dim == 0) return null;
    const w_sh = mlx.getShape(w);
    const s_sh = mlx.getShape(sc);
    if (w_sh.len < 2 or s_sh.len < 2) return null;
    const w_cols: u32 = @intCast(w_sh[w_sh.len - 1]);
    const s_cols: u32 = @intCast(s_sh[s_sh.len - 1]);
    if (w_cols == 0 or s_cols == 0) return null;
    if ((w_cols * 32) % in_dim != 0 or in_dim % s_cols != 0) return null;
    const bits = (w_cols * 32) / in_dim;
    const gs = in_dim / s_cols;
    switch (bits) {
        2, 3, 4, 5, 6, 8 => {},
        else => return null,
    }
    switch (gs) {
        32, 64, 128 => {},
        else => return null,
    }
    return .{ .bits = bits, .group_size = gs, .mode = .affine };
}

fn fpQuantModeFor(bits: u32, group_size: u32) ?QuantMode {
    if (bits == 8 and group_size == 32) return .mxfp8;
    if (bits == 4 and group_size == 32) return .mxfp4;
    if (bits == 4 and group_size == 16) return .nvfp4;
    return null;
}

pub fn quantParamsFromGeometry(w: mlx.mlx_array, sc: mlx.mlx_array, biases_present: bool, in_dim: u32) ?QuantParams {
    if (sc.ctx == null or in_dim == 0) return null;
    if (biases_present or mlx.mlx_array_dtype(sc) != .uint8) {
        return affineParamsFromGeometry(w, sc, in_dim);
    }
    const w_sh = mlx.getShape(w);
    const s_sh = mlx.getShape(sc);
    if (w_sh.len < 2 or s_sh.len < 2) return null;
    const w_cols: u32 = @intCast(w_sh[w_sh.len - 1]);
    const s_cols: u32 = @intCast(s_sh[s_sh.len - 1]);
    if (w_cols == 0 or s_cols == 0) return null;
    if ((w_cols * 32) % in_dim != 0 or in_dim % s_cols != 0) return null;
    const mode = fpQuantModeFor((w_cols * 32) / in_dim, in_dim / s_cols) orelse return null;
    return .{ .bits = (w_cols * 32) / in_dim, .group_size = in_dim / s_cols, .mode = mode };
}

pub fn computeQuantParams(model: QuantParams, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) QuantParams {
    const w_sh = mlx.getShape(w);
    const s_sh = mlx.getShape(sc);
    const w_cols: u32 = if (w_sh.len >= 2) @intCast(w_sh[w_sh.len - 1]) else 0;
    const s_cols: u32 = if (s_sh.len >= 2) @intCast(s_sh[s_sh.len - 1]) else 0;

    if (mlx.mlx_array_dtype(sc) == .uint8) {
        if (model.mode != .affine) {
            if (in_dim) |ind| {
                if (w_cols > 0 and s_cols > 0 and ind > 0 and (w_cols * 32) % ind == 0 and ind % s_cols == 0) {
                    const b = (w_cols * 32) / ind;
                    const gs = ind / s_cols;
                    if (fpQuantModeFor(b, gs)) |m| return .{ .bits = b, .group_size = gs, .mode = m };
                }
            } else if (s_cols > 0 and (w_cols * 32) % s_cols == 0) {
                const per_group = (w_cols * 32) / s_cols;
                const b: u32 = if (per_group == 256) 8 else 4;
                const gs = per_group / b;
                if (fpQuantModeFor(b, gs)) |m| return .{ .bits = b, .group_size = gs, .mode = m };
            }
            return model;
        }
        const gs: u32 = if (w_cols > 0 and s_cols > 0) (w_cols * 32) / (s_cols * 8) else 32;
        return .{ .bits = 8, .group_size = gs, .mode = .mxfp8 };
    }

    if (in_dim) |ind| {
        if (affineParamsFromGeometry(w, sc, ind)) |qp| return qp;
    }
    if (w_cols > 0 and s_cols > 0) {
        const gs: u32 = if (model.group_size > 0) model.group_size else 64;
        const b: u32 = @max((w_cols * 32) / (s_cols * gs), 1);
        return .{ .bits = b, .group_size = gs, .mode = .affine };
    }
    return .{ .bits = 8, .group_size = 64, .mode = .affine };
}
