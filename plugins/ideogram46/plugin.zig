//! Ideogram 4.6 dev on the media table: text to image (and single-reference edits later)
//! over the Qwen3-VL encoder, the adaLN DiT and the Flux2 VAE. The result is a PNG.

const std = @import("std");
const kit = @import("mlx_serve");
const c = @import("mlx_c");
const abi = kit.abi.media;
const ig = @import("ideogram46.zig");
const te_mod = @import("text_encoder.zig");
const vae_mod = @import("vae.zig");
const png = @import("png.zig");
const tok_mod = @import("tokenizer.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &billLoad,
    .bill_request = &billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

const Engine = struct {
    s: c.mlx_stream,
    w: *ig.Weights,
    dit: ig.Dit,
    te: te_mod.TextEncoder,
    vae: vae_mod.Vae,
    tok: *tok_mod.Tokenizer,
    png_bytes: []u8 = &.{},
};

fn billLoad(_: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return config.billLoad();
}
fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    return config.billRequestBytes(body.slice());
}

const LoadError = error{
    TransformerMissing,
    TransformerLoad,
    TextEncoderLoad,
    VaeLoad,
    TokenizerMissing,
    TokenizerParse,
    UnsupportedFp8Layout,
    UnsupportedScaleLayout,
    MissingWeight,
    OutOfMemory,
};

fn loadEngine(ctx: *const abi.LoadCtx) LoadError!*Engine {
    const s: c.mlx_stream = .{ .ctx = ctx.stream.ctx };
    const cpu = c.mlx_default_cpu_stream_new();
    defer _ = c.mlx_stream_free(cpu);
    var wmap = ig.loadSafetensors(ctx.model_dir.slice(), "transformer", cpu) catch
        return error.TransformerMissing;
    const w = gpa.create(ig.Weights) catch {
        wmap.deinit();
        return error.OutOfMemory;
    };
    w.* = wmap;
    errdefer {
        w.deinit();
        gpa.destroy(w);
    }
    var dit = ig.Dit.load(w, s) catch |err| return switch (err) {
        error.UnsupportedFp8Layout => error.UnsupportedFp8Layout,
        error.UnsupportedScaleLayout => error.UnsupportedScaleLayout,
        error.MissingWeight => error.MissingWeight,
        else => error.TransformerLoad,
    };
    errdefer dit.deinit();
    var te = te_mod.TextEncoder.load(w, s) catch |err| return switch (err) {
        error.UnsupportedFp8Layout => error.UnsupportedFp8Layout,
        error.UnsupportedScaleLayout => error.UnsupportedScaleLayout,
        error.MissingWeight => error.MissingWeight,
        else => error.TextEncoderLoad,
    };
    errdefer te.deinit();
    const vae = vae_mod.Vae.load(w, s) catch return error.VaeLoad;
    const tj_buf = gpa.alloc(u8, 32 << 20) catch return error.OutOfMemory;
    defer gpa.free(tj_buf);
    var tj_len: usize = 0;
    if (ctx.dir.read(ctx.dir.ctx, abi.Str.of("tokenizer/tokenizer.json"), tj_buf.ptr, tj_buf.len, &tj_len).code != .ok)
        return error.TokenizerMissing;
    const tok = gpa.create(tok_mod.Tokenizer) catch return error.OutOfMemory;
    errdefer gpa.destroy(tok);
    tok.* = tok_mod.Tokenizer.load(gpa, tj_buf[0..tj_len]) catch return error.TokenizerParse;
    errdefer tok.deinit();
    const e = gpa.create(Engine) catch return error.OutOfMemory;
    e.* = .{ .s = s, .w = w, .dit = dit, .te = te, .vae = vae, .tok = tok };
    return e;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const e = loadEngine(ctx) catch |err| {
        kit.log.err("ideogram46: load failed: {s}\n", .{@errorName(err)});
        out.* = switch (err) {
            error.TransformerMissing => Verdict.refuse(.failed, "ideogram46: transformer weights missing"),
            error.TransformerLoad => Verdict.refuse(.failed, "ideogram46: transformer load failed"),
            error.TextEncoderLoad => Verdict.refuse(.failed, "ideogram46: text encoder load failed"),
            error.VaeLoad => Verdict.refuse(.failed, "ideogram46: vae load failed"),
            error.TokenizerMissing => Verdict.refuse(.failed, "ideogram46: tokenizer missing"),
            error.TokenizerParse => Verdict.refuse(.failed, "ideogram46: tokenizer parse failed"),
            error.UnsupportedFp8Layout => Verdict.refuse(.unsupported, "ideogram46: unsupported fp8 weight layout"),
            error.UnsupportedScaleLayout => Verdict.refuse(.unsupported, "ideogram46: unsupported fp8 scale layout"),
            error.MissingWeight => Verdict.refuse(.failed, "ideogram46: pack is missing a required weight"),
            error.OutOfMemory => Verdict.refuse(.failed, "ideogram46: out of memory"),
        };
        return null;
    };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.png_bytes.len > 0) gpa.free(e.png_bytes);
    e.dit.deinit();
    e.te.deinit();
    e.tok.deinit();
    gpa.destroy(e.tok);
    e.w.deinit();
    gpa.destroy(e.w);
    gpa.destroy(e);
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    ig.trackOn();
    defer ig.tmpDropAll();
    const body = req.body.slice();
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch
        return Verdict.refuse(.unsupported, "invalid JSON body");
    defer parsed.deinit();
    if (parsed.value != .object) return Verdict.refuse(.unsupported, "body must be a JSON object");
    const obj = parsed.value.object;
    const prompt = switch (obj.get("prompt") orelse return Verdict.refuse(.unsupported, "missing 'prompt'")) {
        .string => |sv| sv,
        else => return Verdict.refuse(.unsupported, "prompt must be a string"),
    };
    if (prompt.len == 0) return Verdict.refuse(.unsupported, "prompt must not be empty");
    if (prompt.len > config.MAX_PROMPT_BYTES) return Verdict.refuse(.too_large, "prompt exceeds the byte cap");
    const w_i: i64 = if (obj.get("width")) |v| switch (v) {
        .integer => |iv| iv,
        else => return Verdict.refuse(.unsupported, "width must be an integer"),
    } else 1024;
    const h_i: i64 = if (obj.get("height")) |v| switch (v) {
        .integer => |iv| iv,
        else => return Verdict.refuse(.unsupported, "height must be an integer"),
    } else 1024;
    const seed_i: i64 = if (obj.get("seed")) |v| switch (v) {
        .integer => |iv| iv,
        else => return Verdict.refuse(.unsupported, "seed must be an integer"),
    } else 0;
    if (w_i <= 0 or h_i <= 0)
        return Verdict.refuse(.unsupported, "width/height must be positive");
    if (w_i > config.max_dim or h_i > config.max_dim)
        return Verdict.refuse(.unsupported, "width/height exceed the 2048 px cap");
    if (@mod(w_i, @as(i64, ig.PX_PER_TOKEN)) != 0 or @mod(h_i, @as(i64, ig.PX_PER_TOKEN)) != 0)
        return Verdict.refuse(.unsupported, "width/height must be multiples of 16");
    if (seed_i < 0 or seed_i > std.math.maxInt(u32))
        return Verdict.refuse(.unsupported, "seed must fit in an unsigned 32-bit integer");
    const w: u32 = @intCast(w_i);
    const h: u32 = @intCast(h_i);
    const seed: u32 = @intCast(seed_i);

    const s = e.s;
    // caption JSON + chat wrapper, as server.py / pipeline._tokenize
    const caption = tok_mod.buildCaption(gpa, prompt) catch return Verdict.refuse(.failed, "caption failed");
    defer gpa.free(caption);
    if (caption.len > config.MAX_PROMPT_BYTES * 8) return Verdict.refuse(.too_large, "prompt exceeds the byte cap");
    const chat = tok_mod.wrapChat(gpa, caption) catch return Verdict.refuse(.failed, "caption failed");
    defer gpa.free(chat);
    const ids = e.tok.encode(chat) catch return Verdict.refuse(.failed, "tokenize failed");
    defer gpa.free(ids);
    const L: i64 = @intCast(ids.len);
    if (L > config.MAX_PROMPT_TOKENS) return Verdict.refuse(.unsupported, "prompt exceeds 2048 tokens");
    var id_buf = gpa.alloc(c_int, @intCast(L)) catch return Verdict.refuse(.failed, "oom");
    defer gpa.free(id_buf);
    for (ids, 0..) |id, i| id_buf[i] = @intCast(id);
    const ids_arr = i32Arr(id_buf.ptr, @intCast(L));
    defer _ = c.mlx_array_free(ids_arr);

    const gh = h / ig.PX_PER_TOKEN;
    const gw = w / ig.PX_PER_TOKEN;
    const n_img: i64 = @intCast(gh * gw);
    const total: i64 = L + n_img;

    // llm features from the 13-tap encoder: (1, L, 53248)
    const llm = e.te.encode(ids_arr, s) catch return Verdict.refuse(.failed, "text encode failed");
    defer _ = c.mlx_array_free(llm);

    // full packed indicator: text tokens LLM_TOK, image tokens OUT_IMG
    var ind_buf = gpa.alloc(i32, @intCast(total)) catch return Verdict.refuse(.failed, "oom");
    defer gpa.free(ind_buf);
    for (0..@intCast(L)) |i| ind_buf[i] = ig.LLM_TOK;
    for (@intCast(L)..@intCast(total)) |i| ind_buf[i] = ig.OUT_IMG;
    const ind_arr = i32Arr(ind_buf.ptr, @intCast(total));
    defer _ = c.mlx_array_free(ind_arr);

    const st = e.dit.staticPart(llm, ind_arr, s) catch return Verdict.refuse(.failed, "static part failed");
    defer _ = c.mlx_array_free(st.h);
    defer _ = c.mlx_array_free(st.m_out);

    // positions: text (p,p,p); images (OFF, h+OFF, w+OFF), row-major h then w
    var pos_buf = gpa.alloc(i32, @as(usize, @intCast(total)) * 3) catch return Verdict.refuse(.failed, "oom");
    defer gpa.free(pos_buf);
    for (0..@intCast(L)) |i| {
        pos_buf[i * 3] = @intCast(i);
        pos_buf[i * 3 + 1] = @intCast(i);
        pos_buf[i * 3 + 2] = @intCast(i);
    }
    for (0..@intCast(n_img)) |i| {
        const hi: i32 = @intCast(i / gw);
        const wi: i32 = @intCast(i % gw);
        const off = @as(usize, @intCast(L + @as(i64, @intCast(i))));
        pos_buf[off * 3] = ig.IMG_POS_OFFSET;
        pos_buf[off * 3 + 1] = hi + ig.IMG_POS_OFFSET;
        pos_buf[off * 3 + 2] = wi + ig.IMG_POS_OFFSET;
    }
    const pos_raw = i32Arr(pos_buf.ptr, @as(usize, @intCast(total)) * 3);
    defer _ = c.mlx_array_free(pos_raw);
    const pos_arr = reshape3(pos_raw, total, s) catch return Verdict.refuse(.failed, "reshape pos");
    defer _ = c.mlx_array_free(pos_arr);
    const rs = ig.ropeCosSin(pos_arr, s) catch return Verdict.refuse(.failed, "rope failed");
    defer _ = c.mlx_array_free(rs.cos);
    defer _ = c.mlx_array_free(rs.sin);

    // image latents: (1, n_img, 128)
    var z = randomLatents(n_img, seed, s) catch return Verdict.refuse(.failed, "latents failed");
    defer if (z.ctx != null) {
        _ = c.mlx_array_free(z);
    };

    const ts = gpa.alloc(f32, ig.NUM_STEPS * 2) catch return Verdict.refuse(.failed, "oom");
    defer gpa.free(ts);
    ig.stepTs(w, h, ig.NUM_STEPS, ts);
    // The pipeline walks i = num_steps-1 down to 0 (t: 0 = noise, 1 = clean).
    for (0..ig.NUM_STEPS) |step_i| {
        const i = ig.NUM_STEPS - 1 - step_i;
        if (progress.boundary(progress.ctx)) return abi.Verdict.refuse(.failed, "client left");
        const t_val = ts[i * 2];
        const s_val = ts[i * 2 + 1];
        const t_arr = c.mlx_array_new_float(t_val);
        defer _ = c.mlx_array_free(t_arr);
        const zsh2 = [_]c_int{ 1, @intCast(L), @intCast(ig.IN_CH) };
        var zl = c.mlx_array_new();
        if (c.mlx_zeros(&zl, &zsh2, 3, ig.DT_BF16, s) != 0) return Verdict.refuse(.failed, "zeros");
        defer _ = c.mlx_array_free(zl);
        // Reference MLXBridge casts x to bf16 for each forward pass; z itself stays f32.
        var z_bf = c.mlx_array_new();
        if (c.mlx_astype(&z_bf, z, ig.DT_BF16, s) != 0) return Verdict.refuse(.failed, "z cast");
        defer _ = c.mlx_array_free(z_bf);
        const pk = concatArr(&.{ zl, z_bf }, s) catch return Verdict.refuse(.failed, "concat");
        defer _ = c.mlx_array_free(pk);
        const out = e.dit.forward(pk, t_arr, st.h, st.m_out, rs.cos, rs.sin, s) catch
            return Verdict.refuse(.failed, "dit forward failed");
        defer _ = c.mlx_array_free(out);
        const v = sliceTokens(out, L, s) catch return Verdict.refuse(.failed, "slice tokens");
        defer _ = c.mlx_array_free(v);
        const delta = s_val - t_val;
        const znext = addScaled(z, v, delta, s) catch return Verdict.refuse(.failed, "add scaled");
        _ = c.mlx_array_free(z);
        z = znext;
        _ = c.mlx_array_eval(z);
        if (step_i + 1 < ig.NUM_STEPS) _ = progress.report(progress.ctx, .of("denoise"), @intCast(step_i + 1), ig.NUM_STEPS);
    }
    const verdict = finishImage(e, z, gh, gw, w, h, s);
    z = .{};
    return verdict;
}

/// Takes ownership of z: latent denorm, unpatchify, VAE decode, PNG encode.
fn finishImage(e: *Engine, z_in: c.mlx_array, gh: u32, gw: u32, w: u32, h: u32, s: c.mlx_stream) Verdict {
    ig.trackOn();
    var z = z_in;
    defer _ = c.mlx_array_free(z);
    // latent denorm: z * LATENT_SCALE + LATENT_SHIFT (128-d)
    {
        const scl_arr = f32Arr128(&vae_mod.LATENT_SCALE);
        const shf_arr = f32Arr128(&vae_mod.LATENT_SHIFT);
        defer _ = c.mlx_array_free(scl_arr);
        defer _ = c.mlx_array_free(shf_arr);
        const zm = mulArr(z, scl_arr, s) catch return Verdict.refuse(.failed, "denorm");
        defer _ = c.mlx_array_free(zm);
        const zn = addArr(zm, shf_arr, s) catch return Verdict.refuse(.failed, "denorm");
        _ = c.mlx_array_free(z);
        z = zn;
    }
    // unpatchify: (1, n_img, 128) -> (1, 32, gh*2, gw*2); decoder runs in bf16 as in the reference.
    const zc = unpatchify(z, gh, gw, s) catch return Verdict.refuse(.failed, "unpatchify failed");
    defer _ = c.mlx_array_free(zc);
    var zc_bf = c.mlx_array_new();
    if (c.mlx_astype(&zc_bf, zc, ig.DT_BF16, s) != 0) return Verdict.refuse(.failed, "vae input cast");
    defer _ = c.mlx_array_free(zc_bf);
    const pixels_bf = e.vae.decode(zc_bf, s) catch return Verdict.refuse(.failed, "vae decode failed");
    defer _ = c.mlx_array_free(pixels_bf);
    var pixels = c.mlx_array_new();
    if (c.mlx_astype(&pixels, pixels_bf, ig.DT_F32, s) != 0) return Verdict.refuse(.failed, "cast pixels");
    _ = c.mlx_array_eval(pixels);
    defer _ = c.mlx_array_free(pixels);

    const png_out = png.encode(gpa, pixels, w, h) catch return Verdict.refuse(.failed, "png failed");
    if (e.png_bytes.len > 0) gpa.free(e.png_bytes);
    e.png_bytes = png_out;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.png_bytes.len == 0) return Verdict.refuse(.failed, "ideogram46: no finished job");
    out.* = .of(e.png_bytes);
    return .ok;
}

// ── helpers ──

fn reshape3(x: c.mlx_array, L: i64, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    const sh = [_]c_int{ 1, @intCast(L), 3 };
    if (c.mlx_reshape(&o, x, &sh, 3, s) != 0) return error.Mlx;
    return o;
}
fn concatArr(arrs: []const c.mlx_array, s: c.mlx_stream) !c.mlx_array {
    const vec = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(vec);
    for (arrs) |a| _ = c.mlx_vector_array_append_value(vec, a);
    var o = c.mlx_array_new();
    if (c.mlx_concatenate_axis(&o, vec, 1, s) != 0) return error.Mlx;
    return o;
}
fn zerosLikeN(n: i64, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    const sh = [_]c_int{ 1, @intCast(n) };
    if (c.mlx_zeros(&o, &sh, 1, ig.DT_BF16, s) != 0) return error.Mlx;
    return o;
}
fn randomLatents(n: i64, seed: u32, s: c.mlx_stream) !c.mlx_array {
    var key = c.mlx_array_new();
    if (c.mlx_random_key(&key, seed) != 0) return error.Mlx;
    defer _ = c.mlx_array_free(key);
    var o = c.mlx_array_new();
    const sh = [_]c_int{ 1, @intCast(n), @intCast(ig.IN_CH) };
    if (c.mlx_random_normal(&o, &sh, 3, ig.DT_F32, 0, 1, key, s) != 0) return error.Mlx;
    return o;
}
fn sliceTokens(x: c.mlx_array, L: i64, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    const los = [_]c_int{ 0, @intCast(L), 0 };
    var shb: [8]c_int = undefined; const nsh = ig.shapeOf(x, &shb); const sh = shb[0..nsh];
    const his = [_]c_int{ 1, @intCast(sh[1]), @intCast(sh[2]) };
    const st = [_]c_int{ 1, 1, 1 };
    if (c.mlx_slice(&o, x, &los, 3, &his, 3, &st, 3, s) != 0) return error.Mlx;
    return o;
}
fn addScaled(z: c.mlx_array, v: c.mlx_array, d: f32, s: c.mlx_stream) !c.mlx_array {
    const dv = c.mlx_array_new_float(d);
    defer _ = c.mlx_array_free(dv);
    const scaled = try mulArr(v, dv, s);
    defer _ = c.mlx_array_free(scaled);
    return addArr(z, scaled, s);
}
fn mulArr(a: c.mlx_array, b: c.mlx_array, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    if (c.mlx_multiply(&o, a, b, s) != 0) return error.Mlx;
    return o;
}
fn addArr(a: c.mlx_array, b: c.mlx_array, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    if (c.mlx_add(&o, a, b, s) != 0) return error.Mlx;
    return o;
}
fn unpatchify(z: c.mlx_array, gh: u32, gw: u32, s: c.mlx_stream) !c.mlx_array {
    // (1, gh*gw, 128) -> (1, gh, gw, 2, 2, 32) -> (1, 32, gh*2, gw*2)
    const r0 = try reshapeArr(z, &.{ 1, @intCast(gh), @intCast(gw), 2, 2, @intCast(ig.AE_CH) }, s);
    defer _ = c.mlx_array_free(r0);
    const r1 = try transposeArr(r0, &.{ 0, 5, 1, 3, 2, 4 }, s);
    defer _ = c.mlx_array_free(r1);
    return reshapeArr(r1, &.{ 1, @intCast(ig.AE_CH), @intCast(gh * 2), @intCast(gw * 2) }, s);
}
fn reshapeArr(x: c.mlx_array, sh: []const c_int, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    if (c.mlx_reshape(&o, x, sh.ptr, sh.len, s) != 0) return error.Mlx;
    return o;
}
fn transposeArr(x: c.mlx_array, axes: []const c_int, s: c.mlx_stream) !c.mlx_array {
    var o = c.mlx_array_new();
    if (c.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s) != 0) return error.Mlx;
    return o;
}
/// Conformance fixture: the pack's real geometry is compile-time, so the suite's tiny pack
/// cannot exercise the full model; this hands it the file names and a 1-step body.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{
        .files = try a.dupe(kit.sdk.fixture.File, &.{
            .{ .name = "model_index.json", .bytes = "{\"_class_name\":\"Ideogram46Pipeline\"}" },
            .{ .name = "tokenizer/tokenizer.json", .bytes = "{}" },
            .{ .name = "transformer/config.json", .bytes = "{}" },
            .{ .name = "transformer/model.safetensors", .bytes = &.{} },
            .{ .name = "text_encoder/model.safetensors", .bytes = &.{} },
            .{ .name = "vae/model.safetensors", .bytes = &.{} },
        }),
        .body = "{\"prompt\":\"a red fox\",\"width\":256,\"height\":256,\"seed\":1}",
    };
}

fn i32Arr(ptr: [*]const i32, n: usize) c.mlx_array {
    const sh = [_]c_int{@intCast(n)};
    return c.mlx_array_new_data(ptr, &sh, 1, ig.DT_I32);
}

fn f32Arr128(vals: *const [128]f32) c.mlx_array {
    const sh = [_]c_int{128};
    return c.mlx_array_new_data(vals, &sh, 1, ig.DT_F32);
}
fn concatArr2(a: c.mlx_array, b: c.mlx_array, s: c.mlx_stream) !c.mlx_array {
    return concatArr(&.{ a, b }, s);
}
