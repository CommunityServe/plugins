//! copied_from: src/plugins/clef/plugin.zig@e64c777a
//! copied_from: src/sdk/decision/job.zig@d6aeb8e6
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const clef = @import("src/clef.zig");
const vision = @import("src/vision.zig");
const schema = @import("src/schema.zig");
const decision = @import("src/job.zig");
const Verdict = abi.Verdict;
pub const config = @import("config.zig");
pub const plugin = config.plugin;
pub const version = "0.3.0";
pub const conformanceFixture = @import("src/fixture.zig").make;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Job = struct {
    e: *clef.Engine,
    limits: decision.Limits,
    answer: []u8 = &.{},

    fn refusal(self: *Job, req: *const abi.Request, limit: usize, err: anyerror) Verdict {
        if (err == error.Cancelled) return Verdict.refuse(.failed, "the client left");
        if (err == error.TooManyInputTokens) return req.refuseFmt(.unsupported, "Clef schema and state exceed the context limit", "Clef schema and state exceed the {d}-token context limit", .{limit});
        return decision.refusal(req, self.limits, err, message);
    }
};

fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    var parsed = switch (decision.parse(gpa, body.slice(), pre)) {
        .ok => |b| b,
        .bad => return 0,
    };
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    // Billing runs before the loaded job supplies the server ceiling.
    const limit = decision.maxLength(parsed.get("max_length"), std.math.maxInt(usize)) catch return 0;
    const plan = vision.planImages(arena.allocator(), parsed.parsed.value, limit, null) catch return 0;
    if (plan.sources.len == 0) return 0;
    return config.billLoad(dir, m) +| plan.budget.bytes;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const e = clef.Engine.load(gpa, ctx) catch |err| {
        kit.log.err("[clef2] load failed: {s}\n", .{@errorName(err)});
        out.* = Verdict.named(.failed, @errorName(err));
        return null;
    };
    const j = gpa.create(Job) catch {
        e.deinit();
        out.* = Verdict.refuse(.failed, "clef2: out of memory");
        return null;
    };
    j.* = .{ .e = e, .limits = .parse(ctx.settings_json.slice()) };
    return j;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const j: *Job = @ptrCast(@alignCast(ep));
    gpa.free(j.answer);
    j.e.deinit();
    gpa.destroy(j);
}

fn message(err: anyerror) ?[]const u8 {
    return schema.errorMessage(err) orelse kit.decision.json.errorMessage(err);
}

fn pre(obj: std.json.ObjectMap) ?Verdict {
    const v = obj.get("truncate") orelse return null;
    return if (v == .bool) null else Verdict.refuse(.unsupported, "truncate must be a boolean");
}

fn step(ep: *anyopaque, r: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const j: *Job = @ptrCast(@alignCast(ep));
    var body = switch (decision.parse(gpa, r.body.slice(), pre)) {
        .ok => |b| b,
        .bad => |v| return v,
    };
    defer body.deinit();
    const limit = decision.maxLength(body.get("max_length"), j.limits.max_input_tokens) catch
        return r.refuseFmt(.unsupported, "invalid max_length", "max_length must be an integer from 1 to {d}", .{j.limits.max_input_tokens});
    var qs = schema.Questions.init(gpa, body.questions, j.limits.max_questions) catch |err| return j.refusal(r, limit, err);
    defer qs.deinit(gpa);
    const images = j.e.prepareImages(gpa, body.parsed.value, limit, progress) catch |err| return j.refusal(r, limit, err);
    defer {
        for (images) |im| gpa.free(im.pixels);
        gpa.free(images);
    }
    if (progress.boundary(progress.ctx)) return Verdict.refuse(.failed, "the client left");
    const truncate = if (body.get("truncate")) |v| v.bool else true;
    const answer = j.e.predict(gpa, r.model_id.slice(), body.state, &qs, limit, truncate, images, progress) catch |err| return j.refusal(r, limit, err);
    progress.report(progress.ctx, .of("decide"), 1, 1);
    gpa.free(j.answer);
    j.answer = answer;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const j: *Job = @ptrCast(@alignCast(ep));
    if (j.answer.len == 0) return Verdict.refuse(.failed, "clef2: no finished job to encode");
    out.* = .of(j.answer);
    return .ok;
}
