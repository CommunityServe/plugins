//! Builds hy4f with the mlx-serve plugin kit.
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build mlx-free-test` (plugin.json's `test_step`): those and the MLX-free tests rooted at the plugin: the
//!   config's, the float64 reference's own checks, the Engram module's (`src/engram/root.zig`, tests named
//!   `hy4f engram ...`), `src/idx_sel.zig`'s (`hy4f idxsel ...`), `src/kvb_mix.zig`'s (`hy4f kvbmix ...`),
//!   `src/vattn.zig`'s (`hy4f vattn ...`) and `src/router_nax.zig`'s (`hy4f routernax ...`).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: against the server's own MLX (the directory holding its libmlx.dylib and
//!   libmlxc.dylib), each process one at a time: the GPU tests (`hy4f gpu: ...`: the forward against the float64
//!   reference, each fused path against the composed chain, their red checks) with TF32 off; the proofs
//!   `tf32_filters` names again with TF32 on; the sparse-attention proofs again with the kept group keys on; the prompt
//!   attention kernel's proofs with TF32 on; then the GPU tests once more with the gate, SwiGLU and q_b rope finishes
//!   fused at load. Each process starts from every option off but its pass's (`Pass`, `src/gpu_tests.zig`
//!   `startPass`); a test turns on the options it proves.
//! - `zig build gpu-test -Dmlx-lib=<dir> -Dgpu-filter=<text>`: only the GPU tests whose names hold the text, each in the
//!   processes the whole suite runs it in: gpu-test (TF32 off) and the fused-finishes pass (TF32 off) on the text;
//!   gpu-test-tf32 (TF32 on), gpu-test-idxcache and gpu-test-sk (TF32 on) where the text names their proofs
//!   (`gpuFilterIn`); where neither TF32-on process does, the TF32-on-only proofs the text names
//!   (`tf32_rerun_filters`) once more with TF32 on (gpu-test-tf32-filter). Every process sets MLX_ENABLE_TF32.
//! - `zig build memory-census` (also in mlx-free-test): every call site that reads live memory, the ceiling or MLX's
//!   pool against `memory_census.tsv` (`tests/memory_census.py`).
//! - `zig build check`: the dylib's root and the GPU tests analysed, nothing emitted.
//! - `zig build t3-test -Dmlx-lib=<dir>`: turboexl3's own suite (the pin in build.zig.zon) over this plugin's `sdk` for
//!   it, linked to the server's MLX; TURBOEXL3_GPU=1 runs its GPU tests (a Metal run).
//! turboexl3 (build.zig.zon) is wired into every module graph over this plugin's `sdk` for it (src/turboexl3_sdk.zig),
//! as turboexl3_hy4f builds it: the fused finishes (src/gate_fused.zig, src/swiglu_fused.zig, src/qb_rope.zig,
//! src/norm_fused.zig) call it in process.
//! copied_from: CommunityServe/plugins plugins/inkling2/build.zig (names changed; the Engram filter added).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "hy4f" });
    const root = lib.root_module.import_table.get("plugin").?;
    wire(root);
    root.addImport("hy4f_test_pass", passModule(b, .{}));

    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &mlx_free_filters });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and those rooted at the plugin");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);
    // The memory census (memory_census.tsv): every call site that reads live memory or MLX's pool has a verdict.
    const census = b.addSystemCommand(&.{ "python3", "-I" });
    census.addFileArg(b.path("tests/memory_census.py"));
    census.addDirectoryArg(b.path("."));
    census.has_side_effects = true;
    b.step("memory-census", "Check every live-memory call site against memory_census.tsv").dependOn(&census.step);
    mlx_free.dependOn(&census.step);

    const check = b.step("check", "Analyse the dylib's root and the GPU tests, emitting nothing");
    check.dependOn(&b.addLibrary(.{ .name = "hy4f-check", .linkage = .dynamic, .root_module = lib.root_module }).step);
    const gpu_mod = gpuModule(b, root, null, .{});
    check.dependOn(&b.addTest(.{ .name = "gpu-check", .root_module = gpu_mod, .filters = &gpu_filters }).step);

    const run_step = b.step("gpu-test", "Run the forward against the float64 reference on the Metal device: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        run_step.dependOn(&b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>").step);
        return;
    };
    const gm = gpuModule(b, root, mlx_lib, .{});
    const gm_idx = gpuModule(b, root, mlx_lib, .{ .idx_cache = true });
    const gm_fused = gpuModule(b, root, mlx_lib, .{ .fused_finishes = true });
    // -Dgpu-filter=<text>: gpu-test runs only the GPU tests whose names hold the text, each in the processes the whole
    // suite runs it in, one at a time, and nothing else (a rerun of one change's proofs): gpu-test (TF32 off) and the
    // fused-finishes pass (TF32 off) on the filter; gpu-test-tf32 (TF32 on), gpu-test-idxcache (the kept group keys on)
    // and gpu-test-sk (TF32 on) on the filter where it names their proofs (`gpuFilterIn`). MLX_ENABLE_TF32 is set in
    // every process, as in the whole suite.
    if (b.option([]const u8, "gpu-filter", "gpu-test: only the GPU tests whose names hold this text, in each of its processes")) |f| {
        const fl = b.dupeStrings(&.{f});
        const r0 = b.addRunArtifact(b.addTest(.{ .name = "gpu-test", .root_module = gm, .filters = fl }));
        r0.setEnvironmentVariable("MLX_ENABLE_TF32", "0");
        var last = &r0.step;
        if (gpuFilterIn(b, f, &tf32_filters)) |tff| {
            const r1 = b.addRunArtifact(b.addTest(.{ .name = "gpu-test-tf32", .root_module = gm, .filters = tff }));
            r1.setEnvironmentVariable("MLX_ENABLE_TF32", "1");
            r1.step.dependOn(last);
            last = &r1.step;
        }
        if (gpuFilterIn(b, f, &sparse_filters)) |ixf| {
            const rix = b.addRunArtifact(b.addTest(.{ .name = "gpu-test-idxcache", .root_module = gm_idx, .filters = ixf }));
            rix.setEnvironmentVariable("MLX_ENABLE_TF32", "0");
            rix.step.dependOn(last);
            last = &rix.step;
        }
        var tf32_on = gpuFilterIn(b, f, &tf32_filters) != null;
        if (gpuFilterIn(b, f, &sk_filters)) |skf| {
            const rsk = b.addRunArtifact(b.addTest(.{ .name = "gpu-test-sk", .root_module = gm, .filters = skf }));
            rsk.setEnvironmentVariable("MLX_ENABLE_TF32", "1");
            rsk.step.dependOn(last);
            last = &rsk.step;
            tf32_on = true;
        }
        // Where no process above ran the text's tests with TF32 on: the TF32-on-only proofs the text names
        // (`tf32_rerun_filters`) once more with TF32 on (as served). Only those: a proof that holds the float64 bar with
        // TF32 off is not one to rerun with it on.
        if (!tf32_on) {
            if (gpuFilterIn(b, f, &tf32_rerun_filters)) |rrf| {
                const ron = b.addRunArtifact(b.addTest(.{ .name = "gpu-test-tf32-filter", .root_module = gm, .filters = rrf }));
                ron.setEnvironmentVariable("MLX_ENABLE_TF32", "1");
                ron.step.dependOn(last);
                last = &ron.step;
            }
        }
        const rgf = b.addRunArtifact(b.addTest(.{ .name = "gpu-test-fused", .root_module = gm_fused, .filters = fl }));
        rgf.setEnvironmentVariable("MLX_ENABLE_TF32", "0");
        rgf.step.dependOn(last);
        run_step.dependOn(&rgf.step);
        return;
    }
    const t = b.addTest(.{ .name = "gpu-test", .root_module = gm, .filters = &gpu_filters });
    const run = b.addRunArtifact(t);
    // TF32 off for the f32 proofs, set (MLX reads it once a process; every proof asserts it, gt.expectTf32State)
    run.setEnvironmentVariable("MLX_ENABLE_TF32", "0");
    run_step.dependOn(&run.step);
    // The proofs `tf32_filters` names again with TF32 on (the engine's default), after the first run (one GPU process
    // at a time): the paths that run MLX's NAX GEMMs or the reduced-precision kernels only with TF32 on.
    const t32 = b.addTest(.{ .name = "gpu-test-tf32", .root_module = gm, .filters = &tf32_filters });
    const run32 = b.addRunArtifact(t32);
    run32.setEnvironmentVariable("MLX_ENABLE_TF32", "1");
    run32.step.dependOn(&run.step);
    run_step.dependOn(&run32.step);
    // The sparse-attention proofs again with the indexer's group keys kept in the cache (the served form).
    const tix = b.addTest(.{ .name = "gpu-test-idxcache", .root_module = gm_idx, .filters = &sparse_filters });
    const runix = b.addRunArtifact(tix);
    runix.setEnvironmentVariable("MLX_ENABLE_TF32", "0");
    runix.step.dependOn(&run32.step);
    run_step.dependOn(&runix.step);
    // The prompt attention kernel's proofs (src/sk_test.zig and its drafter proof) with TF32 on (the engine's default),
    // where the kernel runs; in the first run (TF32 off) they check that the option leaves the f32 MLX route bit for bit.
    const tsk = b.addTest(.{ .name = "gpu-test-sk", .root_module = gm, .filters = &sk_filters });
    const runsk = b.addRunArtifact(tsk);
    runsk.setEnvironmentVariable("MLX_ENABLE_TF32", "1");
    runsk.step.dependOn(&runix.step);
    run_step.dependOn(&runsk.step);
    // The GPU proofs again with the gate, SwiGLU and q_b rope finishes fused at load, after the proofs above (one GPU
    // process at a time).
    const tgf = b.addTest(.{ .name = "gpu-test-fused", .root_module = gm_fused, .filters = &gpu_filters });
    const rungf = b.addRunArtifact(tgf);
    rungf.setEnvironmentVariable("MLX_ENABLE_TF32", "0");
    rungf.step.dependOn(&runsk.step);
    run_step.dependOn(&rungf.step);
    t3Tests(b, root, mlx_lib);
}

/// A process's test names narrowed by `-Dgpu-filter=<f>` (`own`: the names that process runs, as prefixes): `f` itself
/// where it holds one of them (every test whose name holds `f` is that process's), else those of them that hold `f`,
/// else null (the process has no test the filter names; a test filter cannot ask for both texts).
fn gpuFilterIn(b: *std.Build, f: []const u8, own: []const []const u8) ?[]const []const u8 {
    for (own) |p| if (std.mem.indexOf(u8, f, p) != null) return b.dupeStrings(&.{f});
    var keep: std.ArrayList([]const u8) = .empty;
    for (own) |p| if (std.mem.indexOf(u8, p, f) != null) keep.append(b.allocator, p) catch @panic("OOM");
    return if (keep.items.len == 0) null else keep.items;
}

/// turboexl3's modules over this plugin's `sdk` for it, made once and imported by every module graph.
var t3_mods: ?struct { dep: *std.Build.Dependency, sdk: *std.Build.Module, t3: *std.Build.Module, tkit: *std.Build.Module } = null;

/// The kit module's `mlx_steel_sources`, `turboexl3` and `turboexl3_kit` over `m`.
fn wire(m: *std.Build.Module) void {
    const kit = m.import_table.get("mlx_serve").?;
    const steel = kit.import_table.get("mlx_steel_sources").?;
    m.addImport("mlx_steel_sources", steel);
    if (t3_mods == null) {
        const b = m.owner;
        const target = m.resolved_target.?;
        const optimize = m.optimize.?;
        const dep = b.dependency("turboexl3", .{ .target = target, .optimize = optimize });
        const sdk = b.createModule(.{
            .root_source_file = b.path("src/turboexl3_sdk.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{ .{ .name = "mlx_serve", .module = kit }, .{ .name = "mlx_steel_sources", .module = steel } },
        });
        const tkit = b.createModule(.{
            .root_source_file = dep.path("kit/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "sdk", .module = sdk }, .{ .name = "mlx_serve", .module = kit } },
        });
        sdk.addImport("turboexl3_kit", tkit);
        const t3 = b.createModule(.{
            .root_source_file = dep.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "sdk", .module = sdk }},
        });
        t3_mods = .{ .dep = dep, .sdk = sdk, .t3 = t3, .tkit = tkit };
    }
    m.addImport("turboexl3", t3_mods.?.t3);
    m.addImport("turboexl3_kit", t3_mods.?.tkit);
}

/// `zig build t3-test -Dmlx-lib=<dir>`: turboexl3's own suite over this plugin's `sdk` (its kernels launched through
/// mlx-c, no host table), linked to the server's MLX; `-Dt3-filter=<text>` narrows it.
fn t3Tests(b: *std.Build, root: *std.Build.Module, lib_dir: []const u8) void {
    const step = b.step("t3-test", "turboexl3's suite over this plugin's sdk: -Dmlx-lib=<dir>");
    const mods = t3_mods.?;
    const target = root.resolved_target.?;
    const optimize = root.optimize.?;
    const host = b.createModule(.{ .root_source_file = b.path("tests/t3_host.zig"), .target = target, .optimize = optimize });
    const m = @import("turboexl3").testModule(b, mods.dep, target, optimize, mods.sdk, host);
    linkMlx(m, lib_dir);
    const filter = b.option([]const u8, "t3-filter", "Run only turboexl3's tests whose names hold this text (t3-test)");
    const run = b.addRunArtifact(b.addTest(.{ .name = "turboexl3-test", .root_module = m, .filters = if (filter) |f| b.dupeStrings(&.{f}) else &.{} }));
    run.has_side_effects = true;
    step.dependOn(&run.step);
}

/// The server's MLX and the frameworks a test executable links (the dylib reaches them through the server's process).
fn linkMlx(m: *std.Build.Module, dir: []const u8) void {
    m.addLibraryPath(.{ .cwd_relative = dir });
    m.addRPath(.{ .cwd_relative = dir });
    m.linkSystemLibrary("mlxc", .{});
    m.linkSystemLibrary("mlx", .{});
    if (m.resolved_target.?.result.os.tag == .macos) for ([_][]const u8{ "CoreFoundation", "IOKit", "Metal", "Foundation" }) |f| m.linkFramework(f, .{});
}

/// The tests `gpu-test-tf32` runs (TF32 on, the engine's default) after the first run: the proofs of the paths that run
/// MLX's NAX GEMMs or reduced-precision kernels only with TF32 on.
/// "hy4f gpu: idxsel pf host pfsel" (inside "hy4f gpu: idxsel") lets the one-word filter `pfsel` take its TF32-on run.
const tf32_filters = [_][]const u8{ "hy4f gpu: idxcache", "hy4f gpu: idxsel", "hy4f gpu: idxsel pf host pfsel", "hy4f gpu: kvbmix", "hy4f gpu: kvb dfly sparse", "hy4f gpu: dfly at Hy4 geometry", "hy4f gpu: engram gemv: Hy4's", "hy4f gpu: engram gemv: engram_gemv through", "hy4f gpu: vattn", "hy4f gpu: engahead", "hy4f gpu: gate fused:", "hy4f gpu: engram pf: Hy4's", "hy4f gpu: engram pf: engram_pf through", "hy4f gpu: routernax", "hy4f gpu: engadopt", "hy4f gpu: engscales" };

/// The proofs that run only with TF32 on (as served) and that no other TF32-on process takes: under
/// -Dgpu-filter, gpu-test-tf32-filter reruns these where the text names them.
const tf32_rerun_filters = [_][]const u8{ "hy4f gpu: sk skw", "hy4f gpu: kvbmix kvbocc", "hy4f gpu: idxsel idxs2", "hy4f gpu: idxsel idxqbf16", "hy4f gpu: idxsel idxpoolf", "hy4f gpu: kvbmix kvb16", "hy4f gpu: dfly kvb16", "hy4f gpu: idxsel idxpooli", "hy4f gpu: idxcache idxpooli" };

/// The sparse-attention proofs, by name (`gpu-test` runs them once more with the kept group keys on).
const sparse_filters = [_][]const u8{"hy4f gpu: sparse"};

/// The prompt attention kernel's proofs, by name (`gpu-test` runs them once more with TF32 on).
const sk_filters = [_][]const u8{"hy4f gpu: sk"};


/// The tests `mlx-free-test` runs rooted at the plugin, by name.
const mlx_free_filters = [_][]const u8{ "hy4f config", "hy4f reference", "hy4f engram", "hy4f pf reuse", "hy4f idxsel", "hy4f kvbmix", "hy4f vattn", "hy4f routernax" };

/// The tests `gpu-test` runs, by name (src/gpu_tests.zig, src/engram/gpu_test.zig).
const gpu_filters = [_][]const u8{"hy4f gpu:"};

/// The options a GPU test process starts from (`hy4f_test_pass`, applied by `src/gpu_tests.zig` before the process's
/// first proof): every option off but these.
const Pass = struct {
    /// the indexer's pooled group keys kept in the cache
    idx_cache: bool = false,
    /// the gate, SwiGLU and q_b rope finishes fused into their EXL3 linears
    fused_finishes: bool = false,
};

fn passModule(b: *std.Build, pass: Pass) *std.Build.Module {
    const o = b.addOptions();
    o.addOption(bool, "idx_cache", pass.idx_cache);
    o.addOption(bool, "fused_finishes", pass.fused_finishes);
    return o.createModule();
}

/// plugin.zig as its own module for the GPU tests (the dylib never links MLX; the tests link the server's), its
/// processes starting from `pass`.
fn gpuModule(b: *std.Build, root: *std.Build.Module, mlx_lib: ?[]const u8, pass: Pass) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
            .{ .name = "hy4f_test_pass", .module = passModule(b, pass) },
        },
    });
    wire(mod);
    const dir = mlx_lib orelse return mod;
    // The kit's device and system readings call IOKit and CoreFoundation, and turboexl3's launches Metal, which a test
    // executable links itself.
    linkMlx(mod, dir);
    return mod;
}
