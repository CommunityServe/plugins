//! No-op fallback bridge when `qwen4_hint8` is built without `-Dquicksilver=true`.
//! Guarantees `zig build` / `zig build test` / `mlx-free-test` / `gpu-test` work cleanly offline
//! even when the Quicksilver sibling repo is not supplied.

const raw_kit = @import("mlx_serve_raw");
const raw_mlx = raw_kit.mlx;

pub const ArenaDomain = enum { df2, trunk };

pub const QsGraph = struct {
    in_count: usize = 0,
    pub fn deinit(_: *QsGraph) void {}
    pub fn cmdCount(_: *const QsGraph) usize {
        return 0;
    }
    pub fn arenaHighWater(_: *const QsGraph) usize {
        return 0;
    }
    pub fn numOutputs(_: *const QsGraph) usize {
        return 0;
    }
    pub fn runIntoBuf(_: *QsGraph, _: []const raw_mlx.mlx_array, _: []raw_mlx.mlx_array, _: raw_mlx.mlx_stream) !usize {
        return error.PrecompiledGraphUnavailable;
    }
};

pub const DirectSession = struct {
    pub fn begin(_: ArenaDomain, _: raw_mlx.mlx_stream, _: usize) !*DirectSession {
        return error.PrecompiledGraphUnavailable;
    }
    pub fn spliceOrRecord(
        _: *DirectSession,
        _: u64,
        _: u64,
        _: bool,
        comptime CtxType: type,
        _: *CtxType,
        comptime _: fn (*CtxType, []const raw_mlx.mlx_array) anyerror![]raw_mlx.mlx_array,
        _: []const raw_mlx.mlx_array,
        _: []u8,
    ) ![]raw_mlx.mlx_array {
        return error.PrecompiledGraphUnavailable;
    }
    pub fn executeAndMaterialize(_: *DirectSession, _: []const *raw_mlx.mlx_array) !void {
        return error.PrecompiledGraphUnavailable;
    }
    pub fn abort(_: *DirectSession, _: []const *raw_mlx.mlx_array) void {}
};

pub inline fn directEnabled() bool {
    return false;
}

pub fn evictDirectSegCacheForModel(_: u64) void {}

pub fn compileGraph(
    comptime CtxType: type,
    _: *CtxType,
    comptime _: fn (*CtxType, []const raw_mlx.mlx_array) anyerror![]raw_mlx.mlx_array,
    _: []const raw_mlx.mlx_array,
    _: raw_mlx.mlx_stream,
    _: ArenaDomain,
) !*QsGraph {
    return error.PrecompiledGraphUnavailable;
}

pub inline fn enabledAll() bool {
    return false;
}
pub inline fn enabledDf2() bool {
    return false;
}
pub inline fn enabledTrunk() bool {
    return false;
}
pub inline fn anyEnabled() bool {
    return false;
}
pub fn logEnabled() bool {
    return false;
}
pub fn logFail(comptime _: []const u8, _: []const u8) c_int {
    return -1;
}
pub fn logFailErr(comptime _: []const u8, _: anyerror) c_int {
    return -1;
}
pub inline fn inSession() bool {
    return false;
}
pub inline fn isQsArray(_: raw_mlx.mlx_array) bool {
    return false;
}
pub inline fn isQsVec(_: raw_mlx.mlx_vector_array) bool {
    return false;
}
pub fn setAllOverrideForTest(_: u8) u8 {
    return 1;
}
pub fn setDf2OverrideForTest(_: u8) u8 {
    return 1;
}
pub fn setTrunkOverrideForTest(_: u8) u8 {
    return 1;
}
pub fn invalidateExternalRange(_: *const anyopaque, _: usize) void {}
pub const PinnedRange = struct {
    page_base: usize = 0,
    page_len: usize = 0,
};
pub fn pinPersistentArray(_: raw_mlx.mlx_array) void {}
pub fn unpinPersistentArray(_: raw_mlx.mlx_array) void {}
pub fn pinArraySpan(_: raw_mlx.mlx_array, _: *PinnedRange) bool {
    return false;
}
pub fn unpinArraySpan(_: *PinnedRange) void {}
pub fn commitPinnedResidency() void {}

pub fn recordKernelNew(_: raw_mlx.mlx_fast_metal_kernel, _: [*:0]const u8, _: raw_mlx.mlx_vector_string, _: raw_mlx.mlx_vector_string, _: [*:0]const u8, _: [*:0]const u8, _: bool, _: bool) void {}
pub fn recordKernelFree(_: raw_mlx.mlx_fast_metal_kernel) void {}
pub fn recordConfigNew(_: raw_mlx.mlx_fast_metal_kernel_config) void {}
pub fn recordConfigFree(_: raw_mlx.mlx_fast_metal_kernel_config) void {}
pub fn recordConfigSetGrid(_: raw_mlx.mlx_fast_metal_kernel_config, _: c_int, _: c_int, _: c_int) void {}
pub fn recordConfigSetThreadGroup(_: raw_mlx.mlx_fast_metal_kernel_config, _: c_int, _: c_int, _: c_int) void {}
pub fn recordConfigSetInitValue(_: raw_mlx.mlx_fast_metal_kernel_config, _: f32) void {}
pub fn recordConfigAddOutputArg(_: raw_mlx.mlx_fast_metal_kernel_config, _: [*]const c_int, _: usize, _: raw_mlx.mlx_dtype) void {}
pub fn recordConfigAddTemplateInt(_: raw_mlx.mlx_fast_metal_kernel_config, _: [*:0]const u8, _: c_int) void {}
pub fn recordConfigAddTemplateBool(_: raw_mlx.mlx_fast_metal_kernel_config, _: [*:0]const u8, _: bool) void {}
pub fn recordConfigAddTemplateDtype(_: raw_mlx.mlx_fast_metal_kernel_config, _: [*:0]const u8, _: raw_mlx.mlx_dtype) void {}

pub inline fn hookArrayNew() ?raw_mlx.mlx_array {
    return null;
}
pub inline fn hookArrayFree(_: raw_mlx.mlx_array) bool {
    return false;
}
pub inline fn hookArraySet(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookArrayNewData(_: ?*const anyopaque, _: [*]const c_int, _: c_int, _: raw_mlx.mlx_dtype) ?raw_mlx.mlx_array {
    return null;
}
pub inline fn hookArrayNewFloat(_: f32) ?raw_mlx.mlx_array {
    return null;
}
pub inline fn hookArrayNewInt(_: c_int) ?raw_mlx.mlx_array {
    return null;
}
pub inline fn hookArrayNewBool(_: bool) ?raw_mlx.mlx_array {
    return null;
}
pub inline fn hookArrayEval(_: raw_mlx.mlx_array) bool {
    return false;
}
pub inline fn hookEval(_: raw_mlx.mlx_vector_array) bool {
    return false;
}
pub inline fn hookTransposeAxes(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: [*]const c_int, _: usize) ?c_int {
    return null;
}
pub inline fn hookFull(_: *raw_mlx.mlx_array, _: [*]const c_int, _: usize, _: raw_mlx.mlx_array, _: raw_mlx.mlx_dtype) ?c_int {
    return null;
}
pub inline fn hookArrayDtype(_: raw_mlx.mlx_array) ?raw_mlx.mlx_dtype {
    return null;
}
pub inline fn hookArrayNdim(_: raw_mlx.mlx_array) ?usize {
    return null;
}
pub inline fn hookArraySize(_: raw_mlx.mlx_array) ?usize {
    return null;
}
pub inline fn hookArrayItemsize(_: raw_mlx.mlx_array) ?usize {
    return null;
}
pub inline fn hookArrayShape(_: raw_mlx.mlx_array) ?[*]const c_int {
    return null;
}
pub inline fn hookArrayStrides(_: raw_mlx.mlx_array) ?[*]const usize {
    return null;
}
pub inline fn hookArrayIsRowContiguous(_: raw_mlx.mlx_array) ?bool {
    return null;
}
pub inline fn hookVecNew() ?raw_mlx.mlx_vector_array {
    return null;
}
pub inline fn hookVecNewData(_: [*]const raw_mlx.mlx_array, _: usize) ?raw_mlx.mlx_vector_array {
    return null;
}
pub inline fn hookVecAppend(_: raw_mlx.mlx_vector_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookVecSize(_: raw_mlx.mlx_vector_array) ?usize {
    return null;
}
pub inline fn hookVecGet(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_vector_array, _: usize) ?c_int {
    return null;
}
pub inline fn hookVecFree(_: raw_mlx.mlx_vector_array) bool {
    return false;
}
pub inline fn hookDepends(_: *raw_mlx.mlx_vector_array, _: raw_mlx.mlx_vector_array, _: raw_mlx.mlx_vector_array) ?c_int {
    return null;
}
pub inline fn hookFastMetalKernelApply(_: *raw_mlx.mlx_vector_array, _: raw_mlx.mlx_fast_metal_kernel, _: raw_mlx.mlx_vector_array, _: raw_mlx.mlx_fast_metal_kernel_config) ?c_int {
    return null;
}
pub inline fn hookReshape(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: [*]const c_int, _: usize) ?c_int {
    return null;
}
pub inline fn hookView(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_dtype) ?c_int {
    return null;
}
pub inline fn hookSqueeze(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookExpandDims(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: c_int) ?c_int {
    return null;
}
pub inline fn hookSlice(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: [*]const c_int, _: usize, _: [*]const c_int, _: usize, _: [*]const c_int, _: usize) ?c_int {
    return null;
}
pub inline fn hookContiguous(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookCopy(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookTakeAxis(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: c_int) ?c_int {
    return null;
}
pub inline fn hookTile(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: [*]const c_int, _: usize) ?c_int {
    return null;
}
pub inline fn hookFastRmsNorm(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: f32) ?c_int {
    return null;
}
pub inline fn hookMatmul(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookQuantizedMatmul(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: bool, _: raw_mlx.mlx_optional_int, _: raw_mlx.mlx_optional_int, _: ?[*:0]const u8) ?c_int {
    return null;
}
pub inline fn hookConcatenateAxis(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_vector_array, _: c_int) ?c_int {
    return null;
}
pub inline fn hookAstype(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_dtype) ?c_int {
    return null;
}
pub inline fn hookZeros(_: *raw_mlx.mlx_array, _: [*]const c_int, _: usize, _: raw_mlx.mlx_dtype) ?c_int {
    return null;
}
pub inline fn hookAdd(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookSubtract(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookMultiply(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookDivide(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookSigmoid(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array) ?c_int {
    return null;
}
pub inline fn hookArgmaxAxis(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: c_int, _: bool) ?c_int {
    return null;
}
pub inline fn hookFastSdpa(_: *raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: raw_mlx.mlx_array, _: f32, _: ?[*:0]const u8) ?c_int {
    return null;
}
pub inline fn hookMoeRouteTopK(_: raw_mlx.mlx_array, _: c_int, _: raw_mlx.mlx_dtype) ?struct { inds: raw_mlx.mlx_array, scores: raw_mlx.mlx_array } {
    return null;
}
pub inline fn hookFusedSwigluJoined(_: raw_mlx.mlx_array) ?raw_mlx.mlx_array {
    return null;
}
