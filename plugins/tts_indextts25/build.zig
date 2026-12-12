//! Builds this plugin with the mlx-serve plugin kit. `zig build` writes zig-out/lib/libtts_indextts25.dylib.
//! `zig build test` runs config.zig's MLX-free tests. `zig build mlx-free-test` runs those and the tests rooted
//! at the plugin. plugin.json's `test_step` names that step, and scripts/build.sh runs it. `mlx-serve plugin check`
//! runs the conformance suite on the dylib.
//!
//! The reference-audio front end's GPU steps link MLX through `-Dmlx-lib`, which defaults to the server app's
//! Frameworks folder. The steps are `dsp-parity`, `nn-parity`, `gpu-parity`, `fe-cache`, `synth`, `fe-bill` and
//! `emo`. They take the reference oracles, the front end's two weight files and the pack by option: `-Dparity-dir`,
//! `-Dfe-weights`, `-Dpack` and `-Doracle`. None of those files is in the repository, and none of these steps is
//! part of `zig build test`.

const std = @import("std");
const kit = @import("mlx_serve_kit");

/// A module rooted at `source` that links MLX: the `mlx_serve` module is imported, libmlxc is on the library
/// path, and `lib_dir` is on the run path.
fn gpuModule(b: *std.Build, source: []const u8, target: ?std.Build.ResolvedTarget, optimize: ?std.builtin.OptimizeMode, serve: *std.Build.Module, lib_dir: []const u8) *std.Build.Module {
    const m = b.createModule(.{
        .root_source_file = b.path(source),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = serve }},
    });
    m.addLibraryPath(.{ .cwd_relative = lib_dir });
    m.linkSystemLibrary("mlxc", .{ .use_pkg_config = .no });
    m.addRPath(.{ .cwd_relative = lib_dir });
    return m;
}

pub fn build(b: *std.Build) void {
    const lib = kit.plugin(b, .{ .name = "tts_indextts25" });
    const root = lib.root_module.import_table.get("plugin").?;
    const mlx_serve = root.import_table.get("mlx_serve").?;
    const target = root.resolved_target;
    const optimize = root.optimize;
    // The kit's test step roots config.zig, which cannot see the other files' tests. This step roots the plugin, so
    // every test in every file it reaches runs, config.zig's tests included, with MLX left undefined because no
    // test calls it. It sets no name filter. A filter lists what runs, so a test missing from one is skipped
    // without any message.
    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run every test the plugin's files declare, with MLX left undefined");
    mlx_free.dependOn(&b.addRunArtifact(tests).step);

    const parity_dir = b.option([]const u8, "parity-dir", "The reference oracles: the converter's caches (*.npz with a source_audio_sha256) beside their WAVs, stage/ and stage_py/");
    const parity_out = b.option([]const u8, "parity-out", "Where the DSP and NN harnesses write their raw outputs (relative to this folder)") orelse b.pathJoin(&.{ "zig-out", "parity" });
    const mlx_lib = b.option([]const u8, "mlx-lib", "Directory holding the libmlxc.dylib the front end's GPU steps link") orelse "/Applications/MLX-Serve.app/Contents/Frameworks";
    const pack = b.option([]const u8, "pack", "A pack directory with the three front end files inside");
    const oracle = b.option([]const u8, "oracle", "The Qwen emotion oracle JSON array (emo)");
    const fe_weights = b.option([]const u8, "fe-weights", "A directory holding w2v_bert.safetensors and campplus.safetensors (nn-parity)");
    const ref = b.option([]const u8, "wav", "fe-cache: the reference WAV; synth: the reference, a WAV or a speaker cache (.npz)");
    const out = b.option([]const u8, "out", "fe-cache: the .npz to write (default zig-out/ref_cache.npz); synth: the .wav to write (default zig-out/synth.wav)");
    const cache_expect = b.option([]const u8, "expect", "fe-cache: a cache to compare with");
    const synth_args = b.option([]const []const u8, "arg", "synth: one key=value of the synth command, repeatable");

    const gpu_harness = b.addExecutable(.{ .name = "gpu-harness", .root_module = gpuModule(b, "gpu_harness.zig", target, optimize, mlx_serve, mlx_lib) });

    {
        const step = b.step("dsp-parity", "Run the DSP port's stage harness (links MLX: -Dmlx-lib -Dparity-dir)");
        if (orFail(b, step, parity_dir, "parity-dir", "dsp-parity")) |dir| {
            const run = b.addRunArtifact(b.addExecutable(.{ .name = "dsp-parity", .root_module = gpuModule(b, "ref_fe/dsp_parity.zig", target, optimize, mlx_serve, mlx_lib) }));
            run.addArgs(&.{ "--stage", b.pathJoin(&.{ dir, "stage" }), "--out", b.pathJoin(&.{ parity_out, "dsp" }) });
            step.dependOn(&run.step);
        }
    }

    // The W2V-BERT and CAMPPlus stage walk, built as a test binary so that std.testing's allocator reports a leak.
    {
        const step = b.step("nn-parity", "Run the W2V-BERT and CAMPPlus stage harness (links MLX: -Dmlx-lib -Dparity-dir -Dfe-weights)");
        if (orFail(b, step, parity_dir, "parity-dir", "nn-parity")) |dir| {
            if (orFail(b, step, fe_weights, "fe-weights", "nn-parity")) |weights_dir| {
                const run = b.addRunArtifact(b.addTest(.{ .name = "nn-parity", .root_module = gpuModule(b, "ref_fe/nn_parity.zig", target, optimize, mlx_serve, mlx_lib) }));
                run.setEnvironmentVariable("PARITY_STAGE", b.pathJoin(&.{ dir, "stage" }));
                run.setEnvironmentVariable("PARITY_OUT", b.pathJoin(&.{ parity_out, "nn" }));
                run.setEnvironmentVariable("PARITY_WEIGHTS", weights_dir);
                step.dependOn(&run.step);
            }
        }
    }

    // The whole front end through the plugin's own engine. It rebuilds every reference cache in-process, and the
    // reference WAVs sit beside their caches, so wav_dir is parity_dir.
    {
        const step = b.step("gpu-parity", "Rebuild every reference cache in -Dparity-dir in-process and compare, tensor by tensor (links MLX: -Dmlx-lib -Dparity-dir -Dpack)");
        if (orFail(b, step, parity_dir, "parity-dir", "gpu-parity")) |dir| {
            if (orFail(b, step, pack, "pack", "gpu-parity")) |pack_dir| {
                const run = b.addRunArtifact(gpu_harness);
                run.addArgs(&.{ "parity", dir, dir, pack_dir });
                step.dependOn(&run.step);
            }
        }
    }

    {
        const step = b.step("fe-cache", "Build one WAV's cache in-process and write it as an .npz (links MLX: -Dmlx-lib -Dpack -Dwav [-Dout -Dexpect])");
        if (orFail(b, step, pack, "pack", "fe-cache") != null and orFail(b, step, ref, "wav", "fe-cache") != null) {
            const run = b.addRunArtifact(gpu_harness);
            run.addArgs(&.{ "cache", pack.?, ref.?, out orelse "zig-out/ref_cache.npz" });
            if (cache_expect) |expect| run.addArg(expect);
            step.dependOn(&run.step);
        }
    }

    {
        const step = b.step("synth", "Run one request in-process and write its WAV (links MLX: -Dmlx-lib -Dpack -Dwav [-Dout -Darg=key=value ...])");
        if (orFail(b, step, pack, "pack", "synth") != null and orFail(b, step, ref, "wav", "synth") != null) {
            const run = b.addRunArtifact(gpu_harness);
            run.addArgs(&.{ "synth", pack.?, ref.?, out orelse "zig-out/synth.wav" });
            if (synth_args) |args| run.addArgs(args);
            step.dependOn(&run.step);
        }
    }

    {
        const step = b.step("emo", "Run the Qwen emotion model against its mlx-lm oracle (links MLX: -Dmlx-lib -Dpack -Doracle)");
        if (orFail(b, step, pack, "pack", "emo")) |pack_dir| {
            if (orFail(b, step, oracle, "oracle", "emo")) |oracle_path| {
                const run = b.addRunArtifact(gpu_harness);
                run.addArgs(&.{ "emo", pack_dir, oracle_path });
                step.dependOn(&run.step);
            }
        }
    }

    {
        const step = b.step("fe-bill", "Measure the front end's transient memory per sample rate (links MLX: -Dmlx-lib -Dpack)");
        if (orFail(b, step, pack, "pack", "fe-bill")) |pack_dir| {
            const run = b.addRunArtifact(gpu_harness);
            run.addArgs(&.{ "bill", pack_dir });
            step.dependOn(&run.step);
        }
    }
}

/// Returns `value` when given. Otherwise `step` fails at build time and names the option, because the oracles and
/// the pack are not in the repository.
fn orFail(b: *std.Build, step: *std.Build.Step, value: ?[]const u8, comptime option: []const u8, comptime for_step: []const u8) ?[]const u8 {
    if (value) |v| return v;
    step.dependOn(&b.addFail(for_step ++ " needs -D" ++ option ++ "=<path>").step);
    return null;
}
