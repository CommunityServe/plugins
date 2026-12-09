const std = @import("std");

pub fn foreign(root: std.json.ObjectMap) bool {
    const qc = root.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    const m = qc.object.get("quant_method") orelse return false;
    return m != .null;
}
