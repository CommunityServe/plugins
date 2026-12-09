const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.quant;
const mlx = kit.mlx;
const log = kit.log;

pub const Weights = struct {
    map: std.StringHashMap(mlx.mlx_array),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Weights {
        return .{
            .map = std.StringHashMap(mlx.mlx_array).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Weights) void {
        var it = self.map.iterator();
        while (it.next()) |entry| {
            _ = mlx.mlx_array_free(entry.value_ptr.*);
            self.allocator.free(entry.key_ptr.*);
        }
        self.map.deinit();
    }

    pub fn get(self: *const Weights, name: []const u8) ?mlx.mlx_array {
        return self.map.get(name);
    }

    pub fn source(self: *const Weights) abi.Source {
        return .{ .ctx = @constCast(self), .get = getIn };
    }

    fn getIn(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
        const self: *const Weights = @ptrCast(@alignCast(ctx.?));
        return .{ .ctx = (self.get(name.slice()) orelse return .{}).ctx };
    }

    pub fn put(self: *Weights, name: []const u8, arr: mlx.mlx_array) !void {
        if (self.map.getPtr(name)) |p| {
            _ = mlx.mlx_array_free(p.*);
            p.* = arr;
            return;
        }
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        try self.map.put(key, arr);
    }

    pub fn remove(self: *Weights, name: []const u8) void {
        const kv = self.map.fetchRemove(name) orelse return;
        _ = mlx.mlx_array_free(kv.value);
        self.allocator.free(kv.key);
    }

    pub fn removeArray(self: *Weights, arr: mlx.mlx_array) bool {
        var it = self.map.iterator();
        while (it.next()) |e| if (e.value_ptr.ctx == arr.ctx) {
            self.remove(e.key_ptr.*);
            return true;
        };
        return false;
    }

    pub fn count(self: *const Weights) u32 {
        return @intCast(self.map.count());
    }
};

pub const Resident = struct {
    weights: Weights,

    pub fn adopt(weights: Weights) Resident {
        return .{ .weights = weights };
    }

    pub fn deinit(self: *Resident) void {
        self.weights.deinit();
    }

    pub fn source(self: *const Resident) abi.Source {
        return .{ .ctx = @constCast(self), .get = get, .resident = true, .release = release };
    }

    fn get(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
        const self: *const Resident = @ptrCast(@alignCast(ctx.?));
        const a = self.weights.get(name.slice()) orelse return .{};
        return .{ .ctx = a.ctx };
    }

    fn release(ctx: ?*anyopaque, a: abi.Array) callconv(.c) bool {
        const self: *Resident = @ptrCast(@alignCast(ctx.?));
        return self.weights.removeArray(.{ .ctx = a.ctx });
    }
};

/// One safetensors file into `weights`, read by the kit's weight reader (`kit.weights.load.loadSafetensorsFile`: its
/// f16 side tensors and 1-D tables narrowed to bf16, as a pack's load narrows them), then moved into the plugin's map.
/// Every tensor the file holds is kept, as the plugin's own reader kept them: the kit's reader drops a vision tower
/// (`model.visual.*`, Inkling 2's) and an audio tower unless `vision` and `audio_tower` are set.
/// The plugin reads no safetensors file itself (CommunityServe's lint), so it needs a kit that exports the reader.
pub fn loadSafetensorsFile(
    allocator: std.mem.Allocator,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    opts: anytype,
) !void {
    _ = opts;
    if (comptime !(@hasDecl(kit, "weights") and @hasDecl(kit.weights, "load") and @hasDecl(kit.weights.load, "loadSafetensorsFile")))
        @compileError("inkling2_hint8 needs a plugin kit that exports kit.weights.load (mlx-serve 71a4ef72 or later)");
    const kw_mod = kit.weights.resident;
    var kw = kw_mod.Weights.init(allocator);
    defer kw.deinit();
    try kit.weights.load.loadSafetensorsFile(allocator, &kw, path, s, .{ .vision = true, .audio_tower = true });
    var it = kw.map.iterator();
    while (it.next()) |e| {
        try weights.map.ensureUnusedCapacity(1);
        weights.map.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
    }
    // The map's keys and arrays now belong to `weights`: the kit's map is emptied before its deinit frees it.
    kw.map.clearRetainingCapacity();
}

pub fn loadWeightsSingleFile(allocator: std.mem.Allocator, abs_path: []const u8) !Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    const pathz = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(pathz);
    try loadSafetensorsFile(allocator, &weights, pathz, s, .{});
    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s}\n", .{abs_path});
        return error.NoWeightFiles;
    }
    return weights;
}

pub fn loadWeightsFile(allocator: std.mem.Allocator, model_dir: []const u8, file: []const u8) !Weights {
    const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, file });
    defer allocator.free(path);
    return loadWeightsSingleFile(allocator, path);
}
