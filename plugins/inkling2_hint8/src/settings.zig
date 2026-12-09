//! inkling2_hint8's settings: the one owner of every configuration value the plugin reads, and of every use of one.
//!
//! The invariant: a path whose arithmetic or memory differs from the reference serves only through a declared row.
//! The row's one gate decides, on facts taken from the forward, and the registry records every outcome. Every value
//! either serves exactly what it names and says so on the load line, or the load is refused and the refusal names it.
//!
//! - **One table** (`rows`): each input's name, kind, accepted values, default, reader kind and gate. The default
//!   column is the `exact` preset; `presets/int8.env` is the `int8` preset. Nothing else in the plugin calls `getenv`,
//!   walks `environ` or parses `settings_json`.
//! - **One grammar per kind.** bool: `0|1|on|off|true|false`. choice: one of the row's spellings. int: a decimal
//!   integer in the row's range or set, or one of its named values (`auto`). bits: a decimal bitmask within the row's
//!   bits. path: `0|off|false|no` (off) or an absolute path. No trimming: a value with spaces is refused.
//! - **One channel, one order.** The host writes the plugin's options into the process environment over the shell's
//!   value before the plugin opens, so options and the environment are one channel (the option wins, because the
//!   host writes it last). The order is: the table's defaults (= `exact`), then the preset named by
//!   `INKLING2_HINT8_PRESET`, then every `INKLING2_HINT8_*` variable of the environment.
//! - **Refusals at parse:** an undeclared `INKLING2_HINT8_*` name; a name the plugin read before (renamed, naming its
//!   new name); a value outside its row's set; a value whose rule (`rules`) fails. A rule that fails on a value from
//!   the environment refuses; one that fails on a default or preset value resets that value to its default and the
//!   load line prints it as inert, with the rule's reason.
//! - **Five reader kinds** (`Use`), checked at compile time: a load row is read only by the load plan
//!   (`load_plan.zig`) and by this file's predicates; a plan component the same, then per call through the plan's
//!   handles; a lever only through `take`; a fixed row (exact class, no gate; a test shows its values bit-identical)
//!   only through `fixed`; a knob (order class, no gate, no record: a scheduling value that applies whenever it is
//!   set but changes an f32 sum's order) only through `knob`.
//! - **One handle per lever.** `take(.ID)` evaluates the row's one gate (`PerCall`: phase, rows, keys, sampling, a
//!   drafter's rounds and named predicates `Pred`) on the facts of the running forward (`Fwd`, set by the forward,
//!   never by a dispatch site), records "eligible" when it opens and returns the value. A kernel launch records
//!   "served" for the rows that own it (`launched`); a site that cannot serve names its refusal (`Lever.refused`).
//!   The unload line names, for each requested lever, whether it was never eligible, eligible and never served (a site
//!   bug), served, or refused and why.
//! - **One load at a time.** A second concurrent load is refused (`install`): the records, the scratch and the caches
//!   have one owner each.
const std = @import("std");
const builtin = @import("builtin");
const Hint8Mode = @import("hint8_types.zig").Hint8Mode;

pub const prefix = "INKLING2_HINT8_";

pub const Kind = enum { bool, choice, int, bits, path };
pub const Phase = enum { any, prompt, step };
pub const Source = enum(u8) { default, preset, env };

/// A spelling a choice accepts, or a named value an int accepts (`auto`).
pub const Spell = struct { t: []const u8, v: i32 };

/// Who reads a row (the five reader kinds). `fixed` rows are exact-class with no gate, `knob` rows order-class with no
/// gate (both checked at compile time, `useError`).
pub const Use = enum {
    /// Read by the load plan (`load_plan.zig`) and this file's predicates only.
    load,
    /// A load-time component: decided by the load plan, then per call through the plan's handles.
    plan,
    /// Read only through `take`, which evaluates the row's gate.
    lever,
    /// Read through `fixed` anywhere: an exact-class row (scheduling, layout, diagnostics) with no gate. Exact means
    /// shown: a test holds its values' outputs bit-identical (a pure layout or scheduling change).
    fixed,
    /// Read through `knob` anywhere: an order-class scheduling value with no gate and no served/refused record. It
    /// applies whenever it is set (no per-call condition) but changes an f32 sum's order (a split's combine, a GEMV
    /// block picked by M), so the load line prints it with its class like any order-class value.
    knob,
};

/// A named part of a per-call gate, declared once in the table, evaluated by `take` and printed by the load line. A
/// static predicate reads only the load's facts (`LoadFacts`), so `compare` evaluates it at load: a value the
/// environment set whose static predicate fails is refused, a preset value prints as inert with the predicate's name.
pub const Pred = union(enum) {
    /// static: the device has NAX (the M5 matrix units) on a GPU stream (the host's accel does not enter: it declines
    /// the int8 copies, not the plugin's bf16 NAX kernels).
    nax,
    /// static: the native int8 trunk serves (TRUNK=cached on its shapes).
    trunk_cached,
    /// static: the native int8 LM head serves.
    head_native,
    /// static: the int8 DFlash2 drafter serves.
    dflash_cached,
    /// static: an int8 RF GEMV serves (the trunk, the head or the drafter in int8).
    int8_gemv,
    /// static: chain verify (TREE=0).
    chain,
    /// static: a prompt's tail rides its last chunk (PROMPT_TAIL).
    prompt_tail,
    /// static: RELNAX_Q8 is one of the modes that read a pre-quantized Q (15..19, 21..24, 31, 54, 62).
    q8_pre_mode,
    /// static: hidden % n == 0.
    hidden_div: u32,
    /// static: hidden == n (the experts' gate_up K).
    hidden_is: u32,
    /// static: the experts' intermediate width == n (their down K).
    inter_is: u32,
    /// static: row X holds a requesting value (not its idle value).
    set: Id,
    /// static: row X holds its idle value (asks for nothing).
    unset: Id,
    /// dynamic: a few rows (2..64, or a verify's window).
    few,
    /// dynamic: a verify's rows (a drafter's open window).
    verify,
    /// dynamic: not a verify's rows.
    not_verify,
    /// dynamic: one slot.
    one_slot,
    /// dynamic: rows >= STREAM_VEC4_MIN_S.
    rows_min_s,
    /// dynamic: rows >= MOE_CONC_MIN_S (the concurrent step MoE's fewest rows).
    conc_min_s,
    /// dynamic: the int8 trunk routes these rows to its GEMV (rows below NARROW_MIN_M).
    gemv_rows,
    /// dynamic: the layer's attention slides.
    sliding,
    /// dynamic: the layer's attention is global.
    global,
    /// dynamic: the layer's routed experts are int8 RF banks.
    rf_banks,
    /// dynamic: the layer is not the loop's boundary.
    not_boundary,
    /// dynamic: the layer's sliding KV ring is in use.
    ring,
    /// dynamic: rows x top-k >= n.
    min_pairs: u32,
    /// dynamic: row X was taken in this forward (its path runs).
    on: Id,
    /// dynamic: a prompt chunk's rows > 64, or row X was taken in this forward.
    wide_or: Id,
    /// dynamic: the strided prep runs (PREP_STRIDED, PREP_VERIFY_STRIDED or PREP_VERIFY_WIDE taken in this forward).
    strided_prep,

    pub fn isStatic(p: Pred) bool {
        return switch (p) {
            .nax, .trunk_cached, .head_native, .dflash_cached, .int8_gemv, .chain, .prompt_tail, .q8_pre_mode, .hidden_div, .hidden_is, .inter_is, .set, .unset => true,
            else => false,
        };
    }
};

/// A per-call gate: the launch facts a lever's path needs, beyond the lever's own value. One predicate (`take`) reads
/// it on the forward's facts, and the load line prints it from the same declaration.
pub const PerCall = struct {
    phase: Phase = .any,
    /// rows >= min_rows (0 = any).
    min_rows: u32 = 0,
    /// rows <= max_rows (0 = any).
    max_rows: u32 = 0,
    /// In a step, rows <= step_max_rows in place of max_rows (0 = max_rows holds in steps too): a step's rows are its
    /// active slots' rows, so a kernel whose limit is wider than a prompt bound's declares its own step width here.
    step_max_rows: u32 = 0,
    /// n_slots >= min_slots / n_slots <= max_slots (0 = any): the active slots a kernel's limit counts.
    min_slots: u32 = 0,
    max_slots: u32 = 0,
    /// keys >= min_keys / keys <= max_keys (0 = any).
    min_keys: u32 = 0,
    max_keys: u32 = 0,
    /// A sampled request never takes it.
    greedy_only: bool = false,
    /// It runs only beside a drafter (verify rounds).
    drafter: bool = false,
    /// The value that asks for nothing: a lever at it is not requested (`take` returns null).
    idle: i32 = 0,
    /// The named rest of the gate.
    preds: []const Pred = &.{},
};

pub const Row = struct {
    id: Id,
    kind: Kind,
    /// The `exact` preset's value (the table's default).
    default: i32,
    spell: []const Spell = &.{},
    lo: i32 = 0,
    /// lo..hi, empty when hi < lo.
    hi: i32 = -1,
    step: i32 = 1,
    /// int: values outside lo..hi that it accepts.
    also: []const i32 = &.{},
    /// The component that reads it.
    reader: []const u8,
    /// Who may read it.
    use: Use = .fixed,
    /// The static facts (pack, machine, the host's accel) an engaging value needs, as the line prints them.
    needs: []const u8 = "",
    per_call: ?PerCall = null,
    /// A plugin option the app shows (`plugin.options`).
    option: bool = false,
    help: []const u8,
};

/// Every input, named by its variable's suffix after `prefix`.
pub const Id = enum {
    PRESET,
    CLAIM,
    // Load-time components (engine.loadModel, pf_int8.Plan).
    TRUNK,
    MOE,
    DFLASH,
    LM_HEAD,
    VISION,
    VISION_MIN_M,
    NARROW_MIN_M,
    PF_INT8,
    TRUNK_Q8,
    DFLASH_BITS,
    FUSED,
    PROMPT_TAIL,
    TREE,
    MARKOV_Q8,
    PIPELINES_AT_LOAD,
    PROFILE,
    ROUND_PROF,
    STEP_GROUP_SPLIT,
    // kernels.zig
    STREAM_VEC4,
    STREAM_VEC4_MIN_S,
    VERIFY_STREAM_TG,
    COMMIT_FUSE,
    MOE_FEW_FUSED_SUM,
    OPEN_WIN_COMPACT,
    FEW_TAIL_STRIDED,
    MOE_FEW_I8_8L,
    ROUTER_BF16,
    PREP_SIMD,
    GATE_IO_BF16,
    BLK_BF16,
    STATE_STRIDED,
    SUM_XM_TAIL,
    TOPK_SIMD,
    PREP_VEC4,
    PREP_VERIFY_VEC4,
    PREP_TG,
    NORM_ROT,
    CACHE_SPLIT_META,
    TOPK_GROUP_V3,
    GREEDY_ACCEPT_2K,
    HEAD_RAW_GREEDY,
    PREP_Q8,
    SLIDE_SUB_CAP,
    STREAM_CACHE_NB,
    SUM_CSTATE,
    GATE_NAX,
    GATE_NAX_BF16,
    VERIFY_ONE_TG,
    GATE_NO_BOTH,
    PREP_VERIFY_STRIDED,
    GATE_FP16,
    RELNAX_OPT,
    RELNAX_Q8,
    RELNAX_PV,
    RELNAX_GRID,
    RELNAX_LONG_BQ,
    RELNAX_PV_SKIP,
    RELNAX_PV_Q8_FAST,
    RELNAX_DT_PHASE2,
    RELSPLIT_OPT,
    SPLIT_KPS_SLIDE,
    SPLIT_KPS_GLOBAL,
    SKIP_DEAD_WRITES,
    SUM_TILED,
    SUM_STILE,
    ROUTE_SORT,
    ROUTE_ORDER,
    MOE_FEW_OPT,
    GATE_INLINE,
    // experts_i8.zig
    MOE_SCRATCH_SCOPE,
    PRECONV,
    MOE_TILE,
    MOE_GU_MODE,
    MOE_B64_V2,
    MOE_GATHER_V2,
    MOE_GU_SWZ,
    MOE_DN_SWZ,
    WIDEN_NONCORE,
    // engine.zig (rounds, prefill cadence)
    EVAL_EVERY,
    VERIFY_EVAL_EVERY,
    VERIFY_EARLY_FLUSH,
    FLUSH_COMMIT,
    FLUSH_VERIFY_TAIL,
    PRE_DRAFT,
    PRE_DRAFT_SPLIT_FLUSH,
    PRE_DRAFT_TREE,
    PRE_DRAFT_FIRST,
    TREE_MAX_CHILDREN,
    ASYNC_GREEDY_DRAFT,
    CMD_BUF_MB,
    // hint8_trunk.zig
    GEMV_NSG2,
    QKV_MULTI3,
    LM_HEAD_NARROW_MIN_M,
    O_NARROW_MIN_M,
    DFLASH_NARROW_MIN_M,
    // dflash2.zig
    DFLASH_SHARDS,
    DFLASH_SLIM,
    DFLASH_DIRECT,
    FLUSH_DRAFT_MID,
    TREE_OPT,
    // layers.zig
    PREFILL_RING,
    // The plugin's kernels where main has another (each row's off value serves main's path).
    ROUTER_NAX,
    WIDE_ONE_TG,
    GATE_MM,
    PREP_STRIDED,
    RELNAX_PATH,
    STREAM_ROW,
    GATHER_ROWMAP,
    GU_ACT,
    PREFILL_ASYNC,
    PROMPT_HEAD,
    // TurboNAX's choices, declared.
    GEMV_M_BLOCK,
    // Concurrent decode and prompt switches (every default is the reference value; a preset takes one by A/B).
    NARROW_MULTI3,
    PREFILL_CONC_RF,
    PREFILL_EVAL_1024,
    RELNAX_KCACHE,
    RELNAX_VCACHE,
    SPLIT_KPS_SLIDE_CONC,
    SPLIT_KPS_GLOBAL_CONC,
    ROUTE_SORT_BLOCKS,
    MOE_NARROW_V2,
    MOE_CONC_NAX,
    MOE_CONC_I8,
    MOE_CONC_MIN_S,
    FEW_TAIL_INV,
    MOE_DOWN_MODE,
    STEP_ROUTER_NAX,
    STEP_GATE_NO_BOTH,
    STEP_NORM_ROW,
    TOPK_GROUP_V3_WIDE,
    TOPK_ROUTE_SORT,
    PREP_VERIFY_WIDE,
    COMMIT_FUSE_CONC,
    PRE_DRAFT_CONC,
    TREE_WIDTH_B4,
    TREE_WIDTH_B8,
    DFLASH_BATCH,
    DFLASH_TREE_SIMD,
    DFLASH_TOP16_FAST,
    DFLASH_BATCH_NARROW_MIN_M,
    NARROW_MAX_M,
};

pub const n = std.enums.values(Id).len;

// ── the table ──

const h8_off = [_]Spell{ .{ .t = "off", .v = 0 }, .{ .t = "0", .v = 0 } };
const h8_otf = [_]Spell{ .{ .t = "otf", .v = 1 }, .{ .t = "otf_rf", .v = 2 } };
const h8_cached = [_]Spell{.{ .t = "cached", .v = 3 }};
const auto = [_]Spell{.{ .t = "auto", .v = -1 }};

/// The Hint8Mode codes the choices use (`hint8_types.Hint8Mode` order).
pub const mode_off: i32 = 0;
pub const mode_otf: i32 = 1;
pub const mode_otf_rf: i32 = 2;
pub const mode_cached: i32 = 3;
pub const mode_pf1: i32 = 4;

const accel_needs = "a GPU stream with NAX (M5), hidden and widths multiples of 256, and the host's accel (\"accel\":false declines it)";

fn flag(id: Id, default: bool, reader: []const u8, help: []const u8) Row {
    return .{ .id = id, .kind = .bool, .default = @intFromBool(default), .reader = reader, .help = help };
}

fn int(id: Id, lo: i32, hi: i32, default: i32, reader: []const u8, help: []const u8) Row {
    return .{ .id = id, .kind = .int, .lo = lo, .hi = hi, .default = default, .reader = reader, .help = help };
}

/// An int accepting only the values `set` (and its named values).
fn oneOf(id: Id, set: []const i32, default: i32, reader: []const u8, help: []const u8) Row {
    return .{ .id = id, .kind = .int, .also = set, .default = default, .reader = reader, .help = help };
}

fn choice(id: Id, spell: []const Spell, default: i32, reader: []const u8, help: []const u8) Row {
    return .{ .id = id, .kind = .choice, .spell = spell, .default = default, .reader = reader, .help = help };
}

fn named(r: Row, spell: []const Spell) Row {
    var x = r;
    x.spell = spell;
    return x;
}

fn call(r: Row, pc: PerCall) Row {
    var x = r;
    x.per_call = pc;
    x.use = .lever;
    return x;
}

/// A load row: read by the load plan only.
/// A knob: order class, no gate, read through `knob`.
fn knobRow(r: Row) Row {
    var x = r;
    x.use = .knob;
    return x;
}

fn ld(r: Row) Row {
    var x = r;
    x.use = .load;
    return x;
}

/// A load-time component (or one of its thresholds): decided by the load plan, then per call through its handles.
fn comp(r: Row) Row {
    var x = r;
    x.use = .plan;
    return x;
}

fn needing(r: Row, needs: []const u8) Row {
    var x = r;
    x.needs = needs;
    return x;
}

fn opt(r: Row) Row {
    var x = r;
    x.option = true;
    return x;
}

const prompt_wide = PerCall{ .phase = .prompt, .min_rows = 65, .preds = &.{.nax} };
const few_rows = PerCall{ .max_rows = 64, .preds = &.{.few} };
const round_gate = PerCall{ .phase = .step, .drafter = true };

pub const rows = [_]Row{
    ld(opt(choice(.PRESET, &.{ .{ .t = "exact", .v = 0 }, .{ .t = "int8", .v = 1 } }, 0, "settings.resolve", "exact (no precision-down step; order-class against the builtin) or int8 (the fastest stack, presets/int8.env)"))),
    ld(choice(.CLAIM, &.{ .{ .t = "hint8", .v = 0 }, .{ .t = "all", .v = 1 } }, 0, "config.claims (claimsEveryPack)", "the packs the plugin claims: hint8 (only packs with a hint8-rf marker block) or all (every inkling2_loop pack, the release included: a box's control, never beside inkling2_fast)")),
    comp(opt(needing(choice(.TRUNK, &(h8_off ++ h8_cached ++ [_]Spell{.{ .t = "pf1", .v = mode_pf1 }}), mode_off, "engine.loadModel, pf_int8.Plan", "the trunk's projections: off, cached (single int8 I8-H256-RF copy) or pf1 (pf_int8 dual copy for prompt chunks)"), accel_needs))),
    comp(opt(needing(choice(.MOE, &(h8_off ++ [_]Spell{.{ .t = "pf2", .v = 1 }}), 0, "engine.loadModel, experts_i8", "the routed experts: off or pf2 (int8 RF copies; the loop core keeps NVFP4 plus a prompt-chunk scratch)"), accel_needs))),
    comp(opt(needing(choice(.DFLASH, &(h8_off ++ h8_cached), mode_off, "engine.loadModel, dflash2.Drafter", "the DFlash2 drafter's projections: off or cached (int8 RF copies)"), "a DFlash2 drafter in drafter/ and " ++ accel_needs))),
    comp(opt(needing(choice(.LM_HEAD, &(h8_off ++ h8_otf ++ h8_cached), mode_off, "engine.loadModel, layers.Head", "the LM head: off, otf, otf_rf or cached (native int8 RF head with a DFlash2 drafter, else built on first use)"), accel_needs))),
    comp(opt(needing(choice(.VISION, &(h8_off ++ h8_otf ++ h8_cached), mode_off, "vision.Tower", "the vision tower's projections: off, otf, otf_rf or cached"), "a vision tower and " ++ accel_needs))),
    comp(opt(int(.VISION_MIN_M, 1, 1 << 20, 128, "the vision tower's routing (otf, otf_rf; load_plan.visionRoute)", "the fewest rows the otf vision path takes"))),
    comp(opt(int(.NARROW_MIN_M, 0, 32, 9, "the int8 trunk's routing (load_plan.trunkRoute) and the cached vision tower's", "the fewest rows the narrow 16x64 NAX GEMM takes on the int8 trunk (0: the w8a16 GEMV at M 1..16, no narrow GEMM)"))),
    ld(opt(needing(int(.PF_INT8, 0, 2, 0, "pf_int8.Plan", "the legacy accelerator level: 0, 1 (with TRUNK=pf1) or 2 (with TRUNK=pf1 and MOE=off: dual-copy experts)"), accel_needs))),
    ld(needing(flag(.TRUNK_Q8, false, "engine.loadModel", "the dense trunk at 8-bit affine from load (with TRUNK off or pf1)"), "Metal")),
    ld(opt(choice(.DFLASH_BITS, &(auto ++ [_]Spell{ .{ .t = "0", .v = 0 }, .{ .t = "16", .v = 0 }, .{ .t = "bf16", .v = 0 }, .{ .t = "4", .v = 4 }, .{ .t = "8", .v = 8 } }), -1, "engine.loadModel, dflash2.Drafter", "the DFlash2 drafter's projection width: auto (8), 0/16/bf16 (dense), 4 or 8; not with DFLASH=cached"))),
    ld(needing(flag(.FUSED, true, "config.parse, kernels", "the plugin's step kernels (off: MLX ops; no drafter, no batched slots)"), "Metal")),
    ld(needing(flag(.PROMPT_TAIL, true, "config.parse", "a prompt's tail rides its last chunk"), "Metal")),
    call(flag(.TREE, true, "engine.stepGroup", "the DFlash2 GPU draft tree and fused accept (off: chain verify)"), round_gate),
    ld(needing(flag(.MARKOV_Q8, false, "draft.Drafter (the bundled mtp drafter)", "the bundled drafter's Markov fold held as int8"), "the bundled mtp drafter serving (not DFlash2)")),
    ld(.{ .id = .PIPELINES_AT_LOAD, .kind = .path, .default = path_default, .reader = "engine.loadModel", .needs = "the step kernels (Metal)", .help = "a folder of recorded first launches replayed at load (0/off: none; unset: ~/.mlx-serve/inkling2)" }),
    flag(.PROFILE, false, "kernels.ForwardProfile", "per-forward timing lines (diagnostic)"),
    int(.ROUND_PROF, 0, 3, 0, "engine rounds", "per-round timing lines (diagnostic): 0..3"),
    flag(.STEP_GROUP_SPLIT, true, "engine.stepGroup", "a grouped step raises MLX's command-buffer MB split"),

    call(int(.STREAM_VEC4, 0, 2, 1, "kernels.streams", "the vec4 stream kernel: 0 off, 1 (TG 288), 2 (TG 192)"), .{ .preds = &.{.rows_min_s} }),
    ld(int(.STREAM_VEC4_MIN_S, 1, 1024, 64, "the rows_min_s predicate", "the fewest rows the vec4 stream kernels take")),
    call(named(.{ .id = .VERIFY_STREAM_TG, .kind = .int, .lo = 32, .hi = 1024, .step = 32, .also = &.{0}, .default = -1, .reader = "kernels.selectStreamTg", .help = "the stream's threadgroup at 16 rows or fewer: auto (256 at 9..16 rows), 0 off, or 32..1024 in steps of 32" }, &auto), .{ .max_rows = 16, .idle = 0 }),
    call(named(int(.COMMIT_FUSE, 0, 2, 0, "kernels.commit", "the fused commit: 0, 1 or 2 (all)"), &.{.{ .t = "all", .v = 2 }}), round_gate),
    call(flag(.MOE_FEW_FUSED_SUM, false, "kernels.moe (few rows)", "the 8-lane down tile: each pick's row stored once, few_tail sums a token's picks in pick order (with MOE_FEW_OPT=42)"), few_rows),
    call(flag(.OPEN_WIN_COMPACT, false, "kernels.open", "the compact open window"), .{ .phase = .step, .drafter = true, .preds = &.{.verify} }),
    call(flag(.FEW_TAIL_STRIDED, false, "kernels.moe (few rows)", "the strided few-row tail"), few_rows),
    call(flag(.MOE_FEW_I8_8L, false, "kernels.moe (few rows)", "the 8-lane down on int8 RF banks (with MOE_FEW_OPT=42)"), .{ .max_rows = 64, .preds = &.{ .few, .rf_banks } }),
    call(flag(.ROUTER_BF16, false, "kernels.router (few rows)", "the few-row router reads the bf16 router copy"), .{ .max_rows = 64 }),
    call(flag(.PREP_SIMD, true, "kernels.prep", "the strided prep's norms by simd_sum"), .{ .preds = &.{.strided_prep} }),
    call(flag(.GATE_IO_BF16, false, "kernels.streams", "the loop message gate's GEMM I/O in bf16 (with GATE_NAX)"), .{ .min_rows = 65, .preds = &.{ .nax, .{ .set = .GATE_NAX }, .{ .set = .GATE_MM } } }),
    call(flag(.BLK_BF16, false, "kernels.streams", "block-norm scratch in bf16"), .{ .min_rows = 65 }),
    flag(.STATE_STRIDED, true, "kernels.sum", "strided state reads in the sum"),
    flag(.SUM_XM_TAIL, true, "kernels.sum", "the sum's tail reads xm"),
    flag(.TOPK_SIMD, true, "kernels.topk", "the SIMD top-k"),
    call(flag(.PREP_VEC4, true, "kernels.prep", "the vec4 strided prep (past 64 rows, or at verify widths with PREP_VERIFY_VEC4)"), .{ .preds = &.{ .strided_prep, .{ .wide_or = .PREP_VERIFY_VEC4 } } }),
    call(flag(.PREP_VERIFY_VEC4, false, "kernels.prep", "vec4 prep at verify widths"), .{ .min_rows = 2, .preds = &.{.strided_prep} }),
    oneOf(.PREP_TG, &.{ 32, 64, 128, 256 }, 128, "kernels.prep", "the prep threadgroup: 32, 64, 128 or 256"),
    call(flag(.NORM_ROT, false, "kernels.norm", "the norm writes the rotated row the RF GEMV reads (with TRUNK=cached)"), .{ .max_rows = 16, .preds = &.{ .trunk_cached, .gemv_rows } }),
    flag(.CACHE_SPLIT_META, false, "kernels.relsplit", "cached split metadata"),
    call(flag(.TOPK_GROUP_V3, false, "kernels.topKGroup", "the v3 group top-k (and the index-free one with MOE_FEW_FUSED_SUM)"), .{ .max_rows = 16, .preds = &.{.few} }),
    call(flag(.GREEDY_ACCEPT_2K, false, "kernels.accept", "the 2K greedy accept"), .{ .phase = .step, .drafter = true, .greedy_only = true }),
    call(flag(.HEAD_RAW_GREEDY, false, "engine.stepGroup", "greedy accept by the raw head's argmax (with GREEDY_ACCEPT_2K and the native int8 head)"), .{ .phase = .step, .drafter = true, .greedy_only = true, .preds = &.{ .head_native, .{ .set = .GREEDY_ACCEPT_2K } } }),
    call(int(.PREP_Q8, 0, 2, 0, "kernels.prep", "the prep writes Q as int8 (1) and also on global layers (2); with RELNAX_Q8 15..19, 21..24, 31, 54 or 62"), .{ .phase = .prompt, .min_rows = 256, .preds = &.{ .q8_pre_mode, .{ .set = .RELNAX_PATH }, .{ .on = .PREP_VEC4 } } }),
    call(named(.{ .id = .SLIDE_SUB_CAP, .kind = .int, .lo = 2048, .hi = 32768, .also = &.{0}, .default = 0, .reader = "kernels.attend, engine prefill", .help = "the sliding KV ring's sub-chunk cap: 0 off, or 2048..32768" }, &.{}), .{ .phase = .prompt, .min_rows = 2048, .preds = &.{.ring} }),
    int(.STREAM_CACHE_NB, 0, 16, 0, "kernels.streams", "the stream cache's blocks: 0..16"),
    call(flag(.SUM_CSTATE, false, "kernels.sum", "the sum keeps the conv state"), .{ .min_rows = 65, .preds = &.{.not_verify} }),
    call(int(.GATE_NAX, 0, 5, 2, "kernels.gateAt", "the loop gate's NAX tiles: 0 off (GATE_MM's tiled gate serves), 1..5 tile shapes"), .{ .phase = .prompt, .min_rows = 65, .preds = &.{ .nax, .{ .set = .GATE_MM } } }),
    call(flag(.GATE_NAX_BF16, false, "kernels.gateAt", "the NAX gate's output in bf16 (with GATE_NAX)"), .{ .phase = .prompt, .min_rows = 65, .preds = &.{ .nax, .{ .on = .GATE_NAX } } }),
    call(flag(.VERIFY_ONE_TG, false, "kernels.streams", "one threadgroup a row below 64 rows (one row included)"), .{ .max_rows = 63 }),
    call(flag(.GATE_NO_BOTH, false, "kernels.mid", "the bf16 gate path writes neither copy (with GATE_IO_BF16 and GATE_NAX)"), .{ .min_rows = 65, .preds = &.{ .rows_min_s, .nax, .{ .set = .GATE_IO_BF16 }, .{ .set = .GATE_NAX }, .{ .set = .GATE_MM } } }),
    call(flag(.PREP_VERIFY_STRIDED, false, "kernels.prep", "the strided prep at verify widths"), .{ .phase = .step, .min_rows = 2, .max_rows = 16, .preds = &.{.nax} }),
    call(flag(.GATE_FP16, false, "kernels.prep", "the vec4 prep's attention output gate in float16 past 64 rows (the builtin keeps f32): lossy, on in the int8 preset only"), .{ .phase = .prompt, .min_rows = 65, .preds = &.{.{ .on = .PREP_VEC4 }} }),
    call(int(.RELNAX_OPT, 0, 2, 1, "kernels.relativeNaxStatesWithQ8 (bf16 read)", "the bf16 relnax read: 0, 1 (split plain) or 2 (and hold Q)"), .{ .phase = .prompt, .idle = -1, .preds = &.{.{ .on = .RELNAX_PATH }} }),
    call(oneOf(.RELNAX_Q8, &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 31, 54, 62 }, 0, "kernels.relativeNaxStatesWithQ8, relnax_q8", "int8 prompt attention: 0 off, modes 1..24 (kernels.zig), 31 (mode 23 with PAIR_K), 54 (mode 22 with the interior-tile loops), 62 (54 with PAIR_K)"), .{ .phase = .prompt, .min_rows = 256, .preds = &.{.{ .on = .RELNAX_PATH }} }),
    call(named(int(.RELNAX_PV, 0, 2, 0, "kernels.relativeNaxStatesWithQ8", "P*V precision: 0 (f32 S x bf16 V), 1/bf16, 2/q8; under RELNAX_Q8 modes that read it"), &.{ .{ .t = "bf16", .v = 1 }, .{ .t = "q8", .v = 2 } }), .{ .phase = .prompt, .min_rows = 256, .preds = &.{.{ .on = .RELNAX_Q8 }} }),
    call(int(.RELNAX_GRID, 0, 15, 0, "relnax_q8.runModeWithPreQ", "the int8 attention's grid order 0..15 (RELNAX_Q8 15..19, 21..24, 31, 54 or 62; 5..8: GQA strips of 4, 8, 64 or 128 q tiles; 9: single kv_head 16-Q swizzle; 10: 9 on global keys >= 65536 else 5; 11: 1 on global keys >= 65536 else 5; 12: GQA-packed BQ=32; 13: GQA-packed BQ=16; 14: 12 on global keys >= 65536 else 6; 15: 13 on global keys >= 65536 else 6)"), .{ .phase = .prompt, .min_rows = 256, .preds = &.{ .q8_pre_mode, .{ .on = .RELNAX_Q8 } } }),
    call(named(int(.RELNAX_LONG_BQ, 0, 2, 0, "relnax_q8.runModeWithPreQ", "int8 attention Q-tile rows: 0/64, 1/128, 2/long (128 on global keys >= 65536)"), &.{ .{ .t = "64", .v = 0 }, .{ .t = "128", .v = 1 }, .{ .t = "long", .v = 2 } }), .{ .phase = .prompt, .min_rows = 256, .preds = &.{ .q8_pre_mode, .{ .on = .RELNAX_Q8 } } }),
    call(flag(.RELNAX_PV_SKIP, false, "kernels.relativeNaxStatesWithQ8", "skip zero-weight (<2^-30) 32-key blocks during Phase 2 P*V (with RELNAX_Q8=62)"), .{ .phase = .prompt, .min_rows = 256, .preds = &.{ .q8_pre_mode, .{ .on = .RELNAX_Q8 } } }),
    call(named(int(.RELNAX_PV_Q8_FAST, 0, 3, 0, "kernels.relativeNaxStatesWithQ8", "fast paired INT8 P*V (PAIR_K_OPT + PV_Q8 + NO_PV_BAR + RESCALE_SKIP + PV_SKIP, with RELNAX_Q8=62): 0 off, 1/global, 2/all, 3/long (global keys >= 65536)"), &.{ .{ .t = "global", .v = 1 }, .{ .t = "all", .v = 2 }, .{ .t = "long", .v = 3 } }), .{ .phase = .prompt, .min_rows = 256, .preds = &.{ .q8_pre_mode, .{ .on = .RELNAX_Q8 } } }),
    call(flag(.RELNAX_DT_PHASE2, false, "kernels.relativeNaxStatesWithQ8", "direct-tensor MPP matmul2d Phase-2 loop in INT8 prompt attention (with RELNAX_Q8=62)"), .{ .phase = .prompt, .min_rows = 256, .preds = &.{ .q8_pre_mode, .{ .on = .RELNAX_Q8 } } }),
    call(oneOf(.RELSPLIT_OPT, &.{ 0, 1, 2, 5, 6 }, 0, "kernels.relsplit", "the tuned relsplit kernel (a verify's split read, and a prompt tail's of 4..16 rows): 0, 1, 2 (BK 64 on a dense KV cache), 5 (8-lane GQA-packed at 5..8 lanes; 1 at 2..4 lanes and where the 8-lane read refuses), 6 (8-lane tuned at 5..8 lanes; 1 elsewhere)"), .{ .preds = &.{.nax} }),
    call(oneOf(.SPLIT_KPS_SLIDE, &.{ 0, 64, 128, 256, 512, 1024, 2048 }, 0, "kernels.splitKpsFor", "keys a split on sliding layers: 0 (computed) or 64..2048, powers of 2"), .{ .max_keys = 1040, .preds = &.{.sliding} }),
    call(oneOf(.SPLIT_KPS_GLOBAL, &.{ 0, 128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768, 65536 }, 0, "kernels.splitKpsFor", "keys a split on global layers: 0 (computed) or 128..65536"), .{ .min_keys = 4097, .preds = &.{.global} }),
    call(flag(.SKIP_DEAD_WRITES, false, "kernels.streams", "skip writes no reader reads (each its own: a non-boundary layer's normed stream, the final stream's, rows only the int8 trunk or the router's NAX GEMM replaces)"), .{}),
    flag(.SUM_TILED, true, "kernels.sum", "the tiled sum"),
    oneOf(.SUM_STILE, &.{ 61, 53, 45, 29, 13 }, 61, "kernels.pickSumTiled", "the tiled sum's S tile: 61, 53, 45, 29 or 13 (29 at most on f32)"),
    call(int(.ROUTE_SORT, 0, 2, 0, "kernels.route", "the GPU route sort: 0, 1 or 2 (with tiles)"), .{ .phase = .prompt, .preds = &.{.{ .min_pairs = 64 }} }),
    flag(.ROUTE_ORDER, true, "kernels.route", "the route keeps MLX's argsort order"),
    call(oneOf(.MOE_FEW_OPT, &.{ 0, 42 }, 0, "kernels.moe (few rows)", "the few-row expert tiles: 0 or 42 (the 8-lane up; the down with MOE_FEW_FUSED_SUM)"), few_rows),
    call(flag(.GATE_INLINE, false, "pf_int8 gate", "the int8 gate inline"), .{ .phase = .prompt, .min_rows = 65 }),

    ld(needing(choice(.MOE_SCRATCH_SCOPE, &(h8_off ++ [_]Spell{ .{ .t = "core", .v = 1 }, .{ .t = "chunk", .v = 2 }, .{ .t = "all", .v = 3 } }), 1, "load_plan (scratch policy)", "the prompt-chunk int8 expert scratch: off, core, chunk or all (with MOE=pf2)"), "NVFP4 expert banks and MOE=pf2")),
    ld(choice(.PRECONV, &(h8_off ++ [_]Spell{ .{ .t = "upfront", .v = 1 }, .{ .t = "1", .v = 1 }, .{ .t = "staggered", .v = 2 }, .{ .t = "2", .v = 2 }, .{ .t = "cadence", .v = 3 }, .{ .t = "3", .v = 3 }, .{ .t = "load", .v = 4 }, .{ .t = "4", .v = 4 }, .{ .t = "ready", .v = 5 }, .{ .t = "5", .v = 5 } }), 0, "load_plan (scratch policy)", "when the core scratch is converted: off, upfront, staggered, cadence, load or ready (with MOE=pf2)")),
    call(choice(.MOE_TILE, &(auto ++ [_]Spell{.{ .t = "64", .v = 64 }}), -1, "experts_i8.selectGuMode", "the gate_up tile: auto or 64 (with MOE_GU_MODE=auto)"), .{ .idle = -1 }),
    call(choice(.MOE_GU_MODE, &(auto ++ [_]Spell{
        .{ .t = "map1_64", .v = 0 },            .{ .t = "map1_64_sg4", .v = 1 },          .{ .t = "map1_64_bn256_sg8", .v = 2 },
        .{ .t = "map1_64_bn256_sg4", .v = 3 },  .{ .t = "map0_64", .v = 4 },              .{ .t = "map0_64_sg8", .v = 4 },
        .{ .t = "map0_64_sg4", .v = 5 },        .{ .t = "map0_64_bn256_sg8", .v = 6 },    .{ .t = "map0_64_bn256_sg4", .v = 7 },
        .{ .t = "map0_128_sg8", .v = 8 },       .{ .t = "map0_128_sg16", .v = 9 },        .{ .t = "map0_128_bn256_sg8", .v = 10 },
        .{ .t = "map0_128_bn256_sg16", .v = 11 }, .{ .t = "map1_16_sg4", .v = 12 },     .{ .t = "map1_32_sg4", .v = 13 },
    }), -1, "experts_i8.selectGuMode", "the int8 gate_up kernel: auto or one of experts_i8.GuMode"), .{ .idle = -1 }),
    call(oneOf(.MOE_B64_V2, &.{ 0, 3, 4, 5 }, 0, "experts_i8.b64ToRf", "the B64F to RF re-scale: 0 (legacy), 3 (v3 TG 128), 4 (v3 TG 256), 5 (v3 TG 256 half4); expert down K 1152"), .{ .preds = &.{.{ .inter_is = 1152 }} }),
    call(int(.MOE_GATHER_V2, 0, 3, 0, "experts_i8.gatherXq", "the int8 activation gather: 0 (legacy), 1, 2, 3 (TG 256); gate_up K 2304"), .{ .phase = .prompt, .preds = &.{.{ .hidden_is = 2304 }} }),
    named(int(.MOE_GU_SWZ, 0, 64, -1, "experts_i8 gate_up grid", "the gate_up grid swizzle: auto, 0 (none) or 1..64 (a divisor of the tiles)"), &auto),
    named(int(.MOE_DN_SWZ, 0, 64, -1, "experts_i8 down grid", "the down grid swizzle: auto, 0 (none) or 1..64 (a divisor of the tiles)"), &auto),
    ld(int(.WIDEN_NONCORE, 0, 12, 0, "load_plan (layer builds)", "non-core NVFP4 layers converted to single-copy int8 (with MOE=pf2): 0..12")),

    named(int(.EVAL_EVERY, 0, 64, 4, "engine prefill", "a prompt chunk's eval cadence: auto (the host's, 2 under the expert scratch) or 0..64"), &auto),
    int(.VERIFY_EVAL_EVERY, 0, 64, 4, "engine rounds", "a verify's pipeline cadence: 0..64"),
    int(.VERIFY_EARLY_FLUSH, 0, 16, 2, "engine forward", "a step's early flush after this many visits: 0..16"),
    call(int(.FLUSH_COMMIT, 0, 3, 0, "engine rounds", "the commit's flush: 0..3"), round_gate),
    call(flag(.FLUSH_VERIFY_TAIL, false, "engine rounds", "the verify's tail flushes its logits async"), round_gate),
    call(flag(.PRE_DRAFT, false, "engine.stepGroup", "draft the next block before the commit (one slot, the block within the open window)"), .{ .phase = .step, .drafter = true, .max_rows = 16, .preds = &.{.one_slot} }),
    call(flag(.PRE_DRAFT_SPLIT_FLUSH, true, "engine rounds", "the pre-draft splits its flush (with PRE_DRAFT, PRE_DRAFT_FIRST=0)"), .{ .phase = .step, .drafter = true, .preds = &.{ .{ .unset = .PRE_DRAFT_FIRST }, .{ .on = .PRE_DRAFT } } }),
    call(flag(.PRE_DRAFT_TREE, false, "engine rounds", "the pre-draft drafts a tree (with PRE_DRAFT)"), .{ .phase = .step, .drafter = true, .greedy_only = true, .preds = &.{.{ .on = .PRE_DRAFT }} }),
    call(int(.PRE_DRAFT_FIRST, 0, 3, 0, "engine rounds", "the pre-draft's first block mode: 0..3 (with PRE_DRAFT)"), .{ .phase = .step, .drafter = true, .preds = &.{.{ .on = .PRE_DRAFT }} }),
    named(int(.TREE_MAX_CHILDREN, 1, 8, -1, "engine stepGroup", "a draft tree node's most children: auto (4) or 1..8 (and at most the block)"), &auto),
    call(flag(.ASYNC_GREEDY_DRAFT, false, "engine.adoptDrafted", "a greedy draft runs async behind the chain verify (the step rounds: TREE=0, and the bundled drafter's rounds of one slot)"), .{ .phase = .step, .drafter = true, .greedy_only = true }),
    int(.CMD_BUF_MB, 1, 65536, 2048, "engine BufferSplit", "MLX's command-buffer MB split for a step: 1..65536"),

    int(.GEMV_NSG2, 0, 3, 0, "hint8_trunk.gemvNsg (every int8 GEMV, Multi3 included)", "two SIMD groups in the int8 GEMV: 0, 1 (N <= 4096), 2 (N <= 10240), 3 (all)"),
    call(flag(.QKV_MULTI3, false, "hint8_trunk", "q, k and v in one int8 GEMV (with NORM_ROT)"), .{ .max_rows = 16, .preds = &.{ .trunk_cached, .gemv_rows, .{ .on = .NORM_ROT } } }),
    comp(int(.LM_HEAD_NARROW_MIN_M, 0, 32, 9, "the int8 head's routing, native and lazy (load_plan.headRoute)", "the fewest rows the head's narrow GEMM takes")),
    comp(named(int(.O_NARROW_MIN_M, 0, 32, -1, "the int8 trunk's o routing (load_plan.trunkOutRoute)", "the fewest rows o's narrow GEMM takes: auto (NARROW_MIN_M) or 0..32"), &auto)),
    comp(int(.DFLASH_NARROW_MIN_M, 0, 32, 17, "the int8 drafter's routing, RF and dense copies (load_plan.dflashRoute)", "the fewest rows the drafter's narrow GEMM takes (with DFLASH=cached)")),

    oneOf(.DFLASH_SHARDS, &.{ 16, 32 }, 16, "dflash2.topCandidates", "the drafter top-k's shards: 16 or 32"),
    call(flag(.DFLASH_SLIM, false, "dflash2", "shared activations across the int8 drafter and head (with DFLASH=cached and LM_HEAD=cached)"), .{ .phase = .step, .drafter = true, .preds = &.{ .dflash_cached, .head_native } }),
    call(flag(.DFLASH_DIRECT, true, "dflash2 attention", "single-split drafter attention normalizes directly"), round_gate),
    flag(.FLUSH_DRAFT_MID, false, "dflash2", "the drafter flushes mid-block (not with PROFILE)"),
    .{ .id = .TREE_OPT, .kind = .bits, .hi = 15, .default = 0, .reader = "dflash2 tree", .help = "the draft tree's bits: 1 RAW_Q, 2 WIDE_CH, 4 NO_CAP_LEFT, 8 SUBPROB" },
    call(flag(.PREFILL_RING, true, "layers.slidingRingFor", "wide prompt chunks tighten the sliding KV ring"), .{ .phase = .prompt, .min_rows = 2048 }),

    call(flag(.ROUTER_NAX, true, "kernels.router (wide rows)", "a prompt chunk's router scores by TurboNAX's bf16 GEMM (off: MLX's f32 matmul, as the builtin)"), prompt_wide),
    call(flag(.WIDE_ONE_TG, true, "kernels.streams", "the stream kernels take one threadgroup a row from 64 rows (off: main's D / TG threadgroups a row)"), .{ .min_rows = 64 }),
    call(flag(.GATE_MM, true, "kernels.gateAt", "a prompt chunk's message gates by the plugin's tiled f32 gate_mm kernel past 64 rows (off: main's gate kernel on two matmuls)"), prompt_wide),
    call(flag(.PREP_STRIDED, true, "kernels.prep", "a prompt chunk's prep reads its projections by their strides past 8 rows (off: main's prep on copies)"), .{ .phase = .prompt, .min_rows = 9, .preds = &.{.nax} }),
    call(flag(.RELNAX_PATH, true, "kernels.relativeNax", "a prompt's attention by the plugin's relative_attention_nax read (off: main's relattn_nax)"), .{ .phase = .prompt, .preds = &.{.nax} }),
    call(flag(.STREAM_ROW, true, "kernels.norm", "a prompt chunk's norm one threadgroup a row past 32 rows (off: main's threadgroups a row)"), .{ .phase = .prompt, .min_rows = 33, .preds = &.{.nax} }),
    call(flag(.GATHER_ROWMAP, true, "kernels.moe (prompt)", "a prompt chunk's experts read their rows through the NAX gather's row map (off: MLX's gather)"), .{ .phase = .prompt, .min_rows = 2, .preds = &.{.nax} }),
    call(flag(.GU_ACT, true, "kernels.moe (prompt)", "the row-mapped gate_up and its activation as one launch (off: two launches)"), .{ .phase = .prompt, .min_rows = 2, .preds = &.{ .nax, .{ .on = .GATHER_ROWMAP } } }),
    call(flag(.PREFILL_ASYNC, true, "engine prefill", "a prompt chunk's eval points run async (off: main's synchronous eval points)"), .{ .phase = .prompt, .min_rows = 2, .preds = &.{.nax} }),
    call(flag(.PROMPT_HEAD, true, "engine prefill", "a prompt's head over its last row only (off: main's head over every row, then the last)"), .{ .phase = .prompt, .min_rows = 2, .preds = &.{ .nax, .one_slot, .prompt_tail } }),
    call(.{ .id = .GEMV_M_BLOCK, .kind = .int, .lo = 1, .hi = 1, .default = 1, .reader = "TurboNAX's RF GEMV (hint8_gemv.resolveRowBBlk)", .help = "TurboNAX's RF GEMV sums 8-lane chunks from 4 rows (16-lane below): one row's f32 sum order depends on M; declared, not settable (1 only)" }, .{ .min_rows = 4, .preds = &.{.int8_gemv} }),
    // Concurrent decode and prompt switches (every default is the reference value; a preset takes one by A/B).
    call(flag(.NARROW_MULTI3, false, "hint8_trunk.projectionsWithPreRot", "q, k and v of a layer with three inputs in one narrow int8 NAX GEMM, on the narrow route's rows (with TRUNK=cached)"), .{ .min_rows = 9, .max_rows = 64, .step_max_rows = 64, .preds = &.{.trunk_cached} }),
    ld(flag(.PREFILL_CONC_RF, false, "load_plan.scratchFor (the core scratch's row floor)", "a looped core layer's prompt chunks of 1024 rows and more read the int8 expert scratch, not 2048 (with MOE=pf2 and a scratch scope)")),
    knobRow(int(.PREFILL_EVAL_1024, 0, 48, 0, "engine prefill (prefillEvalEvery)", "the eval cadence of a prompt run of at most 1024 rows when EVAL_EVERY is auto: 0 (auto's) or 1..48 (2 at most under the expert scratch)")),
    comp(flag(.RELNAX_KCACHE, false, "load_plan.SlotStore (the serving load's key store), relnax_q8's global prompt keys", "a global layer's int8 keys kept across one slot's prompt chunks, dropped when the slot starts another sequence (with RELNAX_Q8's pre-quantized modes). Not dropped: a slot cancelled and continued at its old end position without an adoption (the host sends no cancel event yet)")),
    comp(flag(.RELNAX_VCACHE, false, "load_plan.SlotStore (the serving load's key store), relnax_q8's global prompt values", "a global layer's int8 values kept across one slot's prompt chunks for RELNAX_PV_Q8_FAST, dropped when the slot starts another sequence (with RELNAX_KCACHE=1)")),
    call(oneOf(.SPLIT_KPS_SLIDE_CONC, &.{ 0, 64, 128, 192, 256, 384, 512 }, 0, "kernels.splitKpsFor", "keys a split on sliding layers in a launch of 4 lanes or more"), .{ .min_slots = 4, .max_keys = 1040, .preds = &.{ .nax, .sliding } }),
    call(oneOf(.SPLIT_KPS_GLOBAL_CONC, &.{ 0, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 32768, 65536 }, 0, "kernels.splitKpsFor", "keys a split on global layers in a launch of 4 lanes or more"), .{ .min_slots = 4, .min_keys = 4097, .preds = &.{ .nax, .global } }),
    int(.ROUTE_SORT_BLOCKS, 0, 64, 0, "kernels.routeSortBlocks", "the GPU route sort's threadgroups for 1024 pairs or fewer: 0 (64) or 1..64"),
    call(int(.MOE_NARROW_V2, 0, 6, 0, "kernels.moeNaxNarrowV2 (concurrent steps)", "the narrow NAX MoE's tile (MOE_CONC_NAX): 0 the 16 x 64 kernel, 1..6 the v2 kernel's tiles (kernels.moeNaxNarrowV2Config)"), .{ .phase = .step, .step_max_rows = 128, .min_slots = 2, .max_slots = 8, .preds = &.{ .nax, .{ .on = .MOE_CONC_NAX } } }),
    call(flag(.MOE_CONC_NAX, false, "kernels.concMoe (concurrent steps)", "a concurrent step's experts by the narrow bf16 NAX MoE on the pack's experts (layers MOE_CONC_I8 does not take)"), .{ .phase = .step, .step_max_rows = 128, .min_slots = 2, .max_slots = 8, .preds = &.{ .nax, .conc_min_s } }),
    call(named(int(.MOE_CONC_I8, 0, 4, 0, "kernels.concMoe (concurrent steps)", "a concurrent step's experts by the int8 RF GEMMs with int8 activations: 0 off, 1/bm64 (the prompt's tile), 2/bm16, 3/bm32, 4/core16 (BM 16 on layers with int8 experts only)"), &.{ .{ .t = "bm64", .v = 1 }, .{ .t = "bm16", .v = 2 }, .{ .t = "bm32", .v = 3 }, .{ .t = "core16", .v = 4 } }), .{ .phase = .step, .step_max_rows = 128, .min_slots = 2, .max_slots = 8, .preds = &.{ .nax, .conc_min_s } }),
    ld(int(.MOE_CONC_MIN_S, 4, 128, 48, "the conc_min_s predicate", "the fewest step rows the concurrent MoE takes (MOE_CONC_NAX, MOE_CONC_I8)")),
    call(flag(.FEW_TAIL_INV, false, "kernels.moe (concurrent verify tail)", "a concurrent verify's sum, conv and window in one few_tail launch over the sorted pairs (read back through INV), or over pairs MOE_NARROW_V2's down stored in pick order"), .{ .phase = .step, .step_max_rows = 128, .min_slots = 2, .max_slots = 8, .preds = &.{.verify} }),
    call(choice(.MOE_DOWN_MODE, &(auto ++ [_]Spell{ .{ .t = "rf_64_sg4", .v = 0 }, .{ .t = "rf_64_sg8", .v = 1 }, .{ .t = "rf_64_bn256_sg8", .v = 2 }, .{ .t = "rf_128_sg8", .v = 3 } }), -1, "experts_i8.runRfWithBanksWithTiles", "the int8 RF down's tile: auto (rf_64_sg4) or rf_64_sg4, rf_64_sg8, rf_64_bn256_sg8, rf_128_sg8"), .{ .idle = -1, .preds = &.{.rf_banks} }),
    call(.{ .id = .STEP_ROUTER_NAX, .kind = .int, .lo = 16, .hi = 128, .also = &.{0}, .default = 0, .reader = "kernels.router (steps)", .help = "a step's router scores by TurboNAX's bf16 GEMM (its small-M split-K config) from this many rows over 2 slots or more: 0 off or 16..128" }, .{ .phase = .step, .step_max_rows = 128, .min_slots = 2, .max_slots = 8, .min_rows = 16, .preds = &.{.nax} }),
    call(oneOf(.STEP_GATE_NO_BOTH, &.{ 0, 32, 48, 64 }, 0, "kernels.mid (steps)", "GATE_NO_BOTH's bf16 gate at step widths from this many rows: 0, 32, 48 or 64"), .{ .phase = .step, .step_max_rows = 128, .max_slots = 8, .min_rows = 32, .preds = &.{ .nax, .{ .set = .GATE_IO_BF16 }, .{ .set = .GATE_NAX }, .{ .set = .GATE_MM } } }),
    call(oneOf(.STEP_NORM_ROW, &.{ 0, 32, 48, 64 }, 0, "kernels.norm (steps)", "STREAM_ROW at step widths from this many rows: 0, 32, 48 or 64"), .{ .phase = .step, .step_max_rows = 128, .max_slots = 8, .min_rows = 32, .preds = &.{.nax} }),
    call(flag(.TOPK_GROUP_V3_WIDE, false, "kernels.topKGroup", "the v3 group top-k at a step of 17..64 rows, up to 512 picks (with TOPK_GROUP_V3)"), .{ .phase = .step, .min_rows = 17, .step_max_rows = 64, .preds = &.{ .few, .{ .set = .TOPK_GROUP_V3 } } }),
    call(flag(.TOPK_ROUTE_SORT, false, "kernels.topKRouteSortWithTiles (concurrent steps)", "a concurrent step's top-k, pair sort and expert tiles in one launch (128 experts, 1024 pairs or fewer, tiles of 16 or 32 rows)"), .{ .phase = .step, .step_max_rows = 128, .min_slots = 2, .max_slots = 8, .preds = &.{ .nax, .conc_min_s } }),
    call(flag(.PREP_VERIFY_WIDE, false, "kernels.prep", "the strided verify prep (with PREP_VERIFY_STRIDED) at 17..128 step rows"), .{ .phase = .step, .step_max_rows = 128, .max_slots = 8, .min_rows = 17, .preds = &.{ .nax, .{ .set = .PREP_VERIFY_STRIDED } } }),
    call(flag(.COMMIT_FUSE_CONC, false, "kernels.commit", "the fused commit for 2..8 slots (with COMMIT_FUSE)"), .{ .phase = .step, .drafter = true, .min_slots = 2, .max_slots = 8, .preds = &.{.{ .on = .COMMIT_FUSE }} }),
    call(flag(.PRE_DRAFT_CONC, false, "engine.stepGroup", "the group pre-draft for 2..8 greedy slots"), .{ .phase = .step, .drafter = true, .greedy_only = true, .min_slots = 2, .max_slots = 8 }),
    knobRow(.{ .id = .TREE_WIDTH_B4, .kind = .int, .lo = 4, .hi = 16, .also = &.{0}, .default = 0, .reader = "engine.treeWidth", .help = "verify rows a lane of a greedy round of 3..4 lanes: 0 (auto) or 4..16, within 64 rows a round" }),
    knobRow(.{ .id = .TREE_WIDTH_B8, .kind = .int, .lo = 4, .hi = 16, .also = &.{0}, .default = 0, .reader = "engine.treeWidth", .help = "verify rows a lane of a greedy round of 5..8 lanes: 0 (auto) or 4..16, within 64 rows a round" }),
    call(flag(.DFLASH_BATCH, false, "dflash2 batched drafts", "a draft of 2..8 lanes: the int8 drafter's TurboNAX GEMM configs picked by rows, keys a split by the lane count, and one rotary-angle launch"), .{ .phase = .step, .drafter = true, .min_slots = 2, .max_slots = 8 }),
    call(flag(.DFLASH_TREE_SIMD, false, "dflash2.finishTreeFromPrep", "the draft tree built by one SIMD group a lane (top-k <= 32; off: one thread a lane)"), round_gate),
    call(flag(.DFLASH_TOP16_FAST, false, "dflash2.topCandidatesWithTail", "the drafter top-k shard kernel that keeps four candidates a thread in registers and rescans exactly when a fifth could rank"), round_gate),
    comp(named(int(.DFLASH_BATCH_NARROW_MIN_M, 0, 32, -1, "the int8 drafter's routing of a draft of 2..8 lanes (load_plan.dflashRf)", "the fewest rows a batched draft's narrow GEMM takes: auto (DFLASH_NARROW_MIN_M) or 0..32"), &auto)),
    comp(oneOf(.NARROW_MAX_M, &.{ 32, 64 }, 32, "load_plan.mPath (every component's narrow route)", "the most rows an int8 projection routes to the narrow NAX GEMM: 32, or 64 (TurboNAX's BM 64 tile; rows 33..64 leave the W8A8 GEMM)")),
};

// ── precision classes ──

/// A row's precision class against the reference (the builtin inkling2 on the release pack), as the standard test
/// defines it: `lossy` = precision-down (int8, MXFP8 or 4-bit weights or activations where the reference had more
/// bits, bf16 where it keeps f32, a lower-bit drafter or KV); `order` = the same precision in another kernel, tiling or
/// schedule, which may change f32 summation order or a near-tie; `exact` = no arithmetic change (scheduling, memory,
/// diagnostics, drafting, or bit-identical by audit); `nondeterministic` = not reproducible run to run (a float
/// atomic accumulation), which no preset may use. An exact or order row must repeat bit for bit: one that owns a
/// kernel with float atomic outputs fails the build unless it is declared `nondeterministic` (`kernels.all_kernels`).
pub const Precision = enum { exact, order, lossy, nondeterministic };

pub const Class = struct {
    id: Id,
    class: Precision,
    /// The values that carry no class (the reference's own path); empty = the row's default.
    ok: []const i32 = &.{},
    why: []const u8,
};

pub const classes = [_]Class{
    .{ .id = .PRESET, .class = .exact, .why = "names a set of rows; each row carries its own class" },
    .{ .id = .CLAIM, .class = .exact, .why = "which packs the plugin claims; no arithmetic" },
    .{ .id = .TRUNK, .class = .lossy, .ok = &.{mode_off}, .why = "int8 HINT8 copies of the bf16 trunk projections; int8 activations at M >= NARROW_MIN_M" },
    .{ .id = .MOE, .class = .lossy, .ok = &.{0}, .why = "int8 RF copies of the NVFP4/MXFP8 experts and int8 activations" },
    .{ .id = .DFLASH, .class = .lossy, .ok = &.{mode_off}, .why = "int8 RF copies of the drafter's projections: a lower-bit drafter" },
    .{ .id = .LM_HEAD, .class = .lossy, .ok = &.{mode_off}, .why = "an int8 RF copy of the bf16 LM head" },
    .{ .id = .VISION, .class = .lossy, .ok = &.{mode_off}, .why = "int8 copies of the bf16 vision tower's projections" },
    .{ .id = .VISION_MIN_M, .class = .lossy, .why = "moves the rows VISION's int8 path takes (with VISION on)" },
    .{ .id = .NARROW_MIN_M, .class = .lossy, .why = "moves the rows that take int8 activations on the int8 trunk (with TRUNK=cached)" },
    .{ .id = .PF_INT8, .class = .lossy, .ok = &.{0}, .why = "the legacy int8 prompt copies of the trunk and experts" },
    .{ .id = .TRUNK_Q8, .class = .lossy, .ok = &.{0}, .why = "the dense trunk at 8-bit affine" },
    .{ .id = .DFLASH_BITS, .class = .lossy, .ok = &.{ -1, 0, 8 }, .why = "4 = a 4-bit drafter; auto and 8 are the builtin's 8-bit drafter, 0 is bf16" },
    .{ .id = .FUSED, .class = .order, .ok = &.{-1}, .why = "1 serves the plugin's step kernels, whose sources differ from the builtin's (kernel origin: plugin); 0 serves MLX ops; either sums in another f32 order" },
    .{ .id = .PROMPT_TAIL, .class = .order, .ok = &.{0}, .why = "an 8192-row forward where the builtin runs 8191 + 1: alignment and tile widths" },
    .{ .id = .TREE, .class = .exact, .why = "a draft tree or a chain: acceptance only, not the greedy text" },
    .{ .id = .MARKOV_Q8, .class = .lossy, .ok = &.{0}, .why = "the bundled drafter's Markov fold in int8: a lower-bit drafter" },
    .{ .id = .PIPELINES_AT_LOAD, .class = .exact, .why = "replays recorded pipelines at load" },
    .{ .id = .PROFILE, .class = .exact, .why = "timing lines (diagnostic)" },
    .{ .id = .ROUND_PROF, .class = .exact, .why = "timing lines (diagnostic)" },
    .{ .id = .STEP_GROUP_SPLIT, .class = .exact, .why = "command-buffer split" },
    .{ .id = .STREAM_VEC4, .class = .order, .ok = &.{0}, .why = "pre_vec4/mid_vec4 sum in f32 by float4 dot and simd_sum" },
    .{ .id = .STREAM_VEC4_MIN_S, .class = .order, .why = "moves the rows the vec4 stream kernels take" },
    .{ .id = .VERIFY_STREAM_TG, .class = .order, .ok = &.{0}, .why = "the verify stream's threadgroup width: reduction order" },
    .{ .id = .COMMIT_FUSE, .class = .exact, .why = "fuses the commit's copies; no arithmetic" },
    .{ .id = .MOE_FEW_FUSED_SUM, .class = .order, .ok = &.{0}, .why = "the 8-lane down tile stores each pick's row and few_tail sums them in pick order: f32 summation order" },
    .{ .id = .OPEN_WIN_COMPACT, .class = .exact, .why = "the open window's layout" },
    .{ .id = .FEW_TAIL_STRIDED, .class = .exact, .why = "strided reads, the same arithmetic" },
    .{ .id = .MOE_FEW_I8_8L, .class = .order, .ok = &.{0}, .why = "an 8-lane int8 down tile: accumulation order (int8 banks only)" },
    .{ .id = .ROUTER_BF16, .class = .lossy, .ok = &.{0}, .why = "the few-row router on the bf16 path where the builtin computes in f32" },
    .{ .id = .PREP_SIMD, .class = .order, .ok = &.{0}, .why = "q/k/v norms by simd_sum where the builtin sums serially, f32" },
    .{ .id = .GATE_IO_BF16, .class = .lossy, .ok = &.{0}, .why = "the message-gate GEMM's I/O in bf16 where the builtin keeps f32" },
    .{ .id = .BLK_BF16, .class = .lossy, .ok = &.{0}, .why = "block-norm scratch in bf16 where the builtin keeps f32" },
    .{ .id = .STATE_STRIDED, .class = .exact, .why = "the conv state copied by strides, f32 as state.metal (bit-identical)" },
    .{ .id = .SUM_XM_TAIL, .class = .exact, .why = "writes only the rows a reader reads (bit-identical)" },
    .{ .id = .TOPK_SIMD, .class = .exact, .why = "SIMD top-k with the same ties and weight order (bit-identical)" },
    .{ .id = .PREP_VEC4, .class = .order, .ok = &.{0}, .why = "prep_vec4: Q/K/V/REL bf16 as the builtin, norms in another f32 order; its f16 gate is GATE_FP16" },
    .{ .id = .PREP_VERIFY_VEC4, .class = .order, .ok = &.{0}, .why = "prep_vec4 at verify widths: f32 norm order" },
    .{ .id = .PREP_TG, .class = .exact, .why = "reductions stay inside one SIMD group (bit-identical)" },
    .{ .id = .NORM_ROT, .class = .exact, .why = "a rotation tail copies the rows the RF GEMV would rotate itself, the rows unchanged (bit-identical)" },
    .{ .id = .CACHE_SPLIT_META, .class = .exact, .why = "caches split metadata" },
    .{ .id = .TOPK_GROUP_V3, .class = .order, .ok = &.{0}, .why = "the v3 group top-k; with MOE_FEW_FUSED_SUM its weights sum in another order" },
    .{ .id = .GREEDY_ACCEPT_2K, .class = .exact, .why = "compares argmaxes; no logits arithmetic" },
    .{ .id = .HEAD_RAW_GREEDY, .class = .order, .ok = &.{0}, .why = "argmax of the raw head: differs only on ties at softcap saturation" },
    .{ .id = .PREP_Q8, .class = .lossy, .ok = &.{0}, .why = "the prep writes Q as int8 for the int8 attention" },
    .{ .id = .SLIDE_SUB_CAP, .class = .order, .ok = &.{0}, .why = "splits a prompt chunk's sliding attention into sub-chunks" },
    .{ .id = .STREAM_CACHE_NB, .class = .exact, .why = "the stream cache's size" },
    .{ .id = .SUM_CSTATE, .class = .exact, .why = "the sum keeps the conv state; the same arithmetic" },
    .{ .id = .GATE_NAX, .class = .order, .ok = &.{0}, .why = "gate_mm_nax: bf16 MMA into f32 where the builtin stages f32; products exact, f32 order" },
    .{ .id = .GATE_NAX_BF16, .class = .lossy, .ok = &.{0}, .why = "the NAX gate's output in bf16 where the builtin keeps f32" },
    .{ .id = .VERIFY_ONE_TG, .class = .order, .ok = &.{0}, .why = "one threadgroup a verify row: reduction order" },
    .{ .id = .GATE_NO_BOTH, .class = .lossy, .ok = &.{0}, .why = "a fused variant of the bf16 gate path (with GATE_IO_BF16)" },
    .{ .id = .PREP_VERIFY_STRIDED, .class = .exact, .why = "strided prep reads at verify widths" },
    .{ .id = .GATE_FP16, .class = .lossy, .ok = &.{0}, .why = "the attention output gate stored as f16 where the builtin keeps f32" },
    .{ .id = .RELNAX_OPT, .class = .order, .ok = &.{ 0, 1 }, .why = "1 is bit-identical; 2 holds Q in another order" },
    .{ .id = .RELNAX_Q8, .class = .lossy, .ok = &.{0}, .why = "prompt attention Q.K in int8" },
    .{ .id = .RELNAX_PV, .class = .lossy, .ok = &.{0}, .why = "P.V in bf16 or q8 where mode 0 keeps f32 S" },
    .{ .id = .RELNAX_GRID, .class = .exact, .why = "the int8 attention's grid order: scheduling" },
    .{ .id = .RELNAX_LONG_BQ, .class = .exact, .why = "Q-tile rows per threadgroup: scheduling and L1 reuse, bit-identical per row" },
    .{ .id = .RELNAX_PV_SKIP, .class = .lossy, .ok = &.{0}, .why = "drops Phase-2 32-key blocks whose max attention weight is below 2^-30" },
    .{ .id = .RELNAX_PV_Q8_FAST, .class = .lossy, .ok = &.{0}, .why = "paired INT8 P*V with direct row-max quantization and zero-block skipping" },
    .{ .id = .RELNAX_DT_PHASE2, .class = .order, .ok = &.{0}, .why = "direct-tensor MPP matmul2d Phase-2 loop: reduction order" },
    .{ .id = .RELSPLIT_OPT, .class = .order, .ok = &.{0}, .why = "the tuned decode attention kernels (BK 64, the 8-lane launches): reduction order" },
    .{ .id = .SPLIT_KPS_SLIDE, .class = .order, .ok = &.{0}, .why = "keys a split: the split softmax's combine order" },
    .{ .id = .SPLIT_KPS_GLOBAL, .class = .order, .ok = &.{0}, .why = "keys a split: the split softmax's combine order" },
    .{ .id = .SKIP_DEAD_WRITES, .class = .exact, .why = "skips writes no reader reads" },
    .{ .id = .SUM_TILED, .class = .exact, .why = "the same expression order as sum.metal (bit-identical)" },
    .{ .id = .SUM_STILE, .class = .exact, .why = "the tiled sum's row tile; per element as sum.metal (bit-identical)" },
    .{ .id = .ROUTE_SORT, .class = .exact, .why = "integer ordering of the pairs; the GEMMs stay row-local" },
    .{ .id = .ROUTE_ORDER, .class = .exact, .why = "integer bookkeeping of the sorted pairs (bit-identical)" },
    .{ .id = .MOE_FEW_OPT, .class = .order, .ok = &.{0}, .why = "few-row expert tiles: accumulation order" },
    .{ .id = .GATE_INLINE, .class = .lossy, .ok = &.{0}, .why = "the int8 gate inline (pf_int8)" },
    .{ .id = .MOE_SCRATCH_SCOPE, .class = .lossy, .why = "moves the prompt chunks that read int8 expert scratch instead of NVFP4 (with MOE=pf2)" },
    .{ .id = .PRECONV, .class = .exact, .why = "when the int8 scratch is built, not what it holds" },
    .{ .id = .MOE_TILE, .class = .order, .why = "the int8 gate_up tile: accumulation order" },
    .{ .id = .MOE_GU_MODE, .class = .order, .why = "the int8 gate_up kernel: accumulation order" },
    .{ .id = .MOE_B64_V2, .class = .lossy, .ok = &.{ 0, 3, 4 }, .why = "5 re-scales the down activation in half4 arithmetic" },
    .{ .id = .MOE_GATHER_V2, .class = .exact, .why = "gathers int8 activations; a copy" },
    .{ .id = .MOE_GU_SWZ, .class = .exact, .why = "the order tiles are dispatched; each tile's arithmetic is the same" },
    .{ .id = .MOE_DN_SWZ, .class = .exact, .why = "the order tiles are dispatched; each tile's arithmetic is the same" },
    .{ .id = .WIDEN_NONCORE, .class = .lossy, .why = "more NVFP4 layers converted to single-copy int8 (with MOE=pf2)" },
    .{ .id = .EVAL_EVERY, .class = .exact, .why = "async eval cadence" },
    .{ .id = .VERIFY_EVAL_EVERY, .class = .exact, .why = "pipeline cadence" },
    .{ .id = .VERIFY_EARLY_FLUSH, .class = .exact, .why = "flush cadence" },
    .{ .id = .FLUSH_COMMIT, .class = .exact, .why = "flush cadence" },
    .{ .id = .FLUSH_VERIFY_TAIL, .class = .exact, .why = "flush cadence" },
    .{ .id = .PRE_DRAFT, .class = .exact, .why = "drafting: acceptance only, not the greedy text" },
    .{ .id = .PRE_DRAFT_SPLIT_FLUSH, .class = .exact, .why = "flush cadence of the pre-draft" },
    .{ .id = .PRE_DRAFT_TREE, .class = .exact, .why = "drafting: acceptance only" },
    .{ .id = .PRE_DRAFT_FIRST, .class = .exact, .why = "drafting: acceptance only" },
    .{ .id = .TREE_MAX_CHILDREN, .class = .exact, .why = "drafting: acceptance only" },
    .{ .id = .ASYNC_GREEDY_DRAFT, .class = .exact, .why = "drafting schedule" },
    .{ .id = .CMD_BUF_MB, .class = .exact, .why = "command-buffer split" },
    .{ .id = .GEMV_NSG2, .class = .exact, .why = "SIMD groups only assign rows; TurboNAX's test holds NSG 2 bit-identical to NSG 4" },
    .{ .id = .QKV_MULTI3, .class = .order, .ok = &.{0}, .why = "q, k and v in one int8 GEMV: tiling" },
    .{ .id = .LM_HEAD_NARROW_MIN_M, .class = .lossy, .why = "moves the rows that take int8 activations on the int8 head" },
    .{ .id = .O_NARROW_MIN_M, .class = .lossy, .why = "moves the rows that take int8 activations on o" },
    .{ .id = .DFLASH_NARROW_MIN_M, .class = .lossy, .why = "moves the rows that take int8 activations on the int8 drafter" },
    .{ .id = .DFLASH_SHARDS, .class = .exact, .why = "the drafter top-k's shards: the same candidates" },
    .{ .id = .DFLASH_SLIM, .class = .order, .ok = &.{0}, .why = "one int8 activation shared by the int8 drafter and head" },
    .{ .id = .DFLASH_DIRECT, .class = .order, .ok = &.{0}, .why = "the drafter's single-split attention normalizes in another order" },
    .{ .id = .FLUSH_DRAFT_MID, .class = .exact, .why = "flush cadence" },
    .{ .id = .TREE_OPT, .class = .exact, .why = "the draft tree's shape: acceptance only" },
    .{ .id = .PREFILL_RING, .class = .exact, .why = "the sliding ring's memory; the view holds every key" },
    .{ .id = .ROUTER_NAX, .class = .order, .ok = &.{0}, .why = "TurboNAX's bf16 GEMM into f32 where the builtin runs MLX's f32 matmul: products exact, f32 order" },
    .{ .id = .WIDE_ONE_TG, .class = .order, .ok = &.{0}, .why = "one threadgroup a row: the stream sums' reduction order" },
    .{ .id = .GATE_MM, .class = .order, .ok = &.{0}, .why = "the tiled gate on the matrix units in f32 where the builtin runs two matmuls and its gate kernel: f32 order" },
    .{ .id = .PREP_STRIDED, .class = .order, .ok = &.{0}, .why = "the plugin's strided prep kernel: its norms' f32 order" },
    .{ .id = .RELNAX_PATH, .class = .order, .ok = &.{0}, .why = "the plugin's relative attention kernel: softmax and accumulation order" },
    .{ .id = .STREAM_ROW, .class = .order, .ok = &.{0}, .why = "one threadgroup a row: the norm's reduction order" },
    .{ .id = .GATHER_ROWMAP, .class = .order, .ok = &.{0}, .why = "the NAX gather's mapped GEMM where the builtin gathers rows for MLX's: accumulation order" },
    .{ .id = .GU_ACT, .class = .order, .ok = &.{0}, .why = "the gate_up's activation in its epilogue: the same roundings by audit, another kernel" },
    .{ .id = .PREFILL_ASYNC, .class = .exact, .why = "eval scheduling" },
    .{ .id = .PROMPT_HEAD, .class = .order, .ok = &.{0}, .why = "the head's GEMM over one row where the builtin's runs over every row: MLX may tile another way" },
    .{ .id = .GEMV_M_BLOCK, .class = .order, .ok = &.{0}, .why = "TurboNAX's RF GEMV reduces 8-lane chunks from 4 rows and 16-lane chunks below: one row's f32 order depends on M" },
    // Concurrent decode and prompt switches (a bit test holds each exact one; the standard A/B decides the presets).
    // An order-class one that wins the standard concurrency cell may enter the exact preset (and so the int8 preset);
    // a lossy one whose numerics depend on how many requests run is the int8 preset's only (the rules refuse it in
    // the exact preset).
    .{ .id = .NARROW_MULTI3, .class = .exact, .why = "q, k and v in one narrow int8 GEMM: each column's exact int32 sum folded as the separate GEMMs fold it (a test holds the bits)" },
    .{ .id = .PREFILL_CONC_RF, .class = .lossy, .ok = &.{0}, .why = "moves prompt rows onto int8 expert activations (with MOE=pf2)" },
    .{ .id = .RELNAX_KCACHE, .class = .exact, .why = "the kept int8 keys are the bits the same quantizer wrote: its 32-key blocks are independent, and a chunk starts on a block (a GPU test holds the bits)" },
    .{ .id = .RELNAX_VCACHE, .class = .exact, .why = "the kept int8 values are the bits the same quantizer wrote: its 32-key blocks are independent, and a chunk starts on a block (a GPU test holds the bits)" },
    .{ .id = .PREFILL_EVAL_1024, .class = .order, .why = "eval cadence of short prompt runs (no test holds it bit-identical yet)" },
    .{ .id = .SPLIT_KPS_SLIDE_CONC, .class = .order, .ok = &.{0}, .why = "keys a split: the split softmax's combine order" },
    .{ .id = .SPLIT_KPS_GLOBAL_CONC, .class = .order, .ok = &.{0}, .why = "keys a split: the split softmax's combine order" },
    .{ .id = .ROUTE_SORT_BLOCKS, .class = .exact, .why = "a pair's place inside its expert's run moves; every reader reads it back by INV, and the GEMMs stay row-local (a test holds the bits)" },
    .{ .id = .MOE_NARROW_V2, .class = .order, .ok = &.{0}, .why = "another narrow NAX tile: accumulation order" },
    .{ .id = .MOE_CONC_NAX, .class = .lossy, .ok = &.{0}, .why = "a request's experts leave the few-row path when the step's rows over all slots reach MOE_CONC_MIN_S: its numerics depend on how many requests run (bf16 NAX MMA into f32, another order)" },
    .{ .id = .MOE_CONC_I8, .class = .lossy, .ok = &.{0}, .why = "int8 activations on the experts at concurrent steps (the step rows that take it depend on how many requests run)" },
    .{ .id = .MOE_CONC_MIN_S, .class = .lossy, .why = "moves the step rows (over all slots) the concurrent MoE takes" },
    .{ .id = .FEW_TAIL_INV, .class = .exact, .why = "the picks add in pick order, the sum kernel's order (a test holds the bits against it)" },
    .{ .id = .MOE_DOWN_MODE, .class = .exact, .why = "the int8 RF down's tile: int32 sums and one epilogue, so every tile gives the same bits (a GPU test holds them)" },
    .{ .id = .STEP_ROUTER_NAX, .class = .order, .ok = &.{0}, .why = "TurboNAX's bf16 GEMM router at step widths: f32 order" },
    .{ .id = .STEP_GATE_NO_BOTH, .class = .lossy, .ok = &.{0}, .why = "GATE_NO_BOTH's bf16 gate path at step widths" },
    .{ .id = .STEP_NORM_ROW, .class = .order, .ok = &.{0}, .why = "one threadgroup a row at step widths: reduction order" },
    .{ .id = .TOPK_GROUP_V3_WIDE, .class = .order, .ok = &.{0}, .why = "the v3 group top-k at more rows: weight order" },
    .{ .id = .TOPK_ROUTE_SORT, .class = .exact, .why = "topK's picks and weights, and a pair order every reader reads back by INV (a test holds the bits)" },
    .{ .id = .PREP_VERIFY_WIDE, .class = .order, .ok = &.{0}, .why = "the verify prep at more rows: norm order" },
    .{ .id = .COMMIT_FUSE_CONC, .class = .exact, .why = "fuses the commit's copies; no arithmetic" },
    .{ .id = .PRE_DRAFT_CONC, .class = .exact, .why = "drafting: acceptance only" },
    .{ .id = .TREE_WIDTH_B4, .class = .order, .why = "verify rows: the GEMV and GEMM blocks are picked by M" },
    .{ .id = .TREE_WIDTH_B8, .class = .order, .why = "verify rows: the GEMV and GEMM blocks are picked by M" },
    .{ .id = .DFLASH_BATCH, .class = .lossy, .ok = &.{0}, .why = "a lane's drafts depend on how many lanes draft with it (the GEMM configs and attention splits follow the batch)" },
    .{ .id = .DFLASH_TREE_SIMD, .class = .order, .ok = &.{0}, .why = "the draft tree's sums by SIMD shuffles (drafting: acceptance only)" },
    .{ .id = .DFLASH_TOP16_FAST, .class = .order, .ok = &.{0}, .why = "the same candidates and logits; the tail's softmax sum in another order (drafting: acceptance only)" },
    .{ .id = .DFLASH_BATCH_NARROW_MIN_M, .class = .lossy, .ok = &.{-1}, .why = "moves the rows of a batched draft that take int8 activations on the int8 drafter" },
    .{ .id = .NARROW_MAX_M, .class = .lossy, .ok = &.{32}, .why = "rows 33..64 take the small-M int8 quantizer and the narrow GEMM where the W8A8 quantizer and GEMM served them" },
};

/// Each row's class, by Id; the table must name every row once.
pub const class_of: [n]Class = blk: {
    @setEvalBranchQuota(200_000);
    var a: [n]?Class = @splat(null);
    for (classes) |c| {
        if (a[@intFromEnum(c.id)] != null) @compileError("settings: two classes for " ++ @tagName(c.id));
        a[@intFromEnum(c.id)] = c;
    }
    var out: [n]Class = undefined;
    for (a, 0..) |c, i| out[i] = c orelse @compileError("settings: no class for " ++ @tagName(rows[i].id));
    break :blk out;
};

/// Row `id`'s class at value `v`: null when `v` carries none (a value of `ok`, or an exact row).
pub fn classAt(id: Id, v: i32) ?Precision {
    const c = class_of[@intFromEnum(id)];
    if (c.class == .exact) return null;
    const plain = if (c.ok.len > 0) std.mem.indexOfScalar(i32, c.ok, v) != null else v == rows[@intFromEnum(id)].default;
    return if (plain) null else c.class;
}

/// What the class lists held, for the claim.
const Listed = struct { lossy: bool = false, nondeterministic: bool = false };

/// The line's class lists: every value of `s` that carries one, defaults included, but a lever whose static gate
/// fails on this load (it never serves).
fn putClasses(s: *const Settings, f: *const LoadFacts, buf: []u8, w: *usize) Listed {
    var b1: [24]u8 = undefined;
    var got: Listed = .{};
    for ([_]Precision{ .nondeterministic, .lossy, .order }) |want| {
        putf(buf, w, " {s}:", .{@tagName(want)});
        var any = false;
        for (rows, 0..) |r, i| {
            if (r.id == .PRESET or s.inert[i] != null or leverDead(i, s, f)) continue;
            const c = classAt(r.id, s.v[i]) orelse continue;
            if (c != want) continue;
            putf(buf, w, " {s}={s}", .{ @tagName(r.id), s.text(r.id, &b1) });
            any = true;
            if (want == .lossy) got.lossy = true;
            if (want == .nondeterministic) got.nondeterministic = true;
        }
        if (!any) put(buf, w, " none");
    }
    return got;
}

/// PIPELINES_AT_LOAD's values: off, a path the setting names, or the default folder.
pub const path_off: i32 = 0;
pub const path_set: i32 = 1;
pub const path_default: i32 = 2;
pub const path_cap = 512;

comptime {
    @setEvalBranchQuota(100_000);
    if (rows.len != n) @compileError("settings: every Id needs one row");
    for (rows, 0..) |r, i| {
        if (@intFromEnum(r.id) != i) @compileError("settings: rows out of Id order at " ++ @tagName(r.id));
        if (useError(r.use, r.per_call != null, class_of[i].class)) |why| @compileError("settings: " ++ @tagName(r.id) ++ ": " ++ why);
    }
}

/// The reader kinds' rule: a lever has a gate and nothing else does; a fixed row is exact-class, a knob order-class.
/// Null = the row is well formed.
pub fn useError(use: Use, gated: bool, class: Precision) ?[]const u8 {
    return switch (use) {
        .lever => if (!gated) "a lever declares no gate" else null,
        .fixed => if (gated) "a fixed row has a gate: make it a lever" else if (class != .exact) "a fixed row is not exact-class: make it a knob (order) or a lever" else null,
        .knob => if (gated) "a knob has a gate: make it a lever" else if (class != .order) "a knob is order-class: an exact value is a fixed row, a lossy one a lever" else null,
        .load, .plan => if (gated) "a row read at load has a gate" else null,
    };
}

/// Each row's variable name.
pub const names: [n][]const u8 = blk: {
    var a: [n][]const u8 = undefined;
    for (rows, 0..) |r, i| a[i] = prefix ++ @tagName(r.id);
    break :blk a;
};

const defaults: [n]i32 = blk: {
    var a: [n]i32 = undefined;
    for (rows, 0..) |r, i| a[i] = r.default;
    break :blk a;
};

pub fn row(id: Id) *const Row {
    return &rows[@intFromEnum(id)];
}

pub fn name(id: Id) []const u8 {
    return names[@intFromEnum(id)];
}

// ── rules: a value that needs another ──

pub const Rule = struct {
    when: Id,
    /// The values of `when` that need `need`; empty = any value the environment sets (a default never asks).
    in: []const i32 = &.{},
    need: Id,
    need_in: []const i32,
    why: []const u8,
};

const q8_modes_pre = [_]i32{ 15, 16, 17, 18, 19, 21, 22, 23, 24, 31, 54, 62 };

pub const rules = [_]Rule{
    .{ .when = .PF_INT8, .in = &.{ 1, 2 }, .need = .TRUNK, .need_in = &.{mode_pf1}, .why = "PF_INT8 1 and 2 serve the trunk on pf_int8 (TRUNK=pf1)" },
    .{ .when = .PF_INT8, .in = &.{2}, .need = .MOE, .need_in = &.{0}, .why = "PF_INT8=2 holds dual-copy int8 experts; MOE=pf2 would serve single-copy ones" },
    .{ .when = .TRUNK_Q8, .in = &.{1}, .need = .TRUNK, .need_in = &.{ mode_off, mode_pf1 }, .why = "the native int8 trunk replaces the dense trunk TRUNK_Q8 would quantize" },
    .{ .when = .DFLASH, .in = &.{mode_cached}, .need = .DFLASH_BITS, .need_in = &.{-1}, .why = "DFLASH_BITS sets the drafter's width, so its int8 copy is not made" },
    .{ .when = .VISION_MIN_M, .need = .VISION, .need_in = &.{ mode_otf, mode_otf_rf }, .why = "only the otf vision paths read a row threshold" },
    .{ .when = .DFLASH_SLIM, .in = &.{1}, .need = .DFLASH, .need_in = &.{mode_cached}, .why = "slim shares the int8 drafter's activations" },
    .{ .when = .DFLASH_SLIM, .in = &.{1}, .need = .LM_HEAD, .need_in = &.{mode_cached}, .why = "slim shares the int8 head's activations with the selector" },
    .{ .when = .MOE_FEW_FUSED_SUM, .in = &.{1}, .need = .MOE_FEW_OPT, .need_in = &.{42}, .why = "the 8-lane down tile serves only with the 42 tiles" },
    .{ .when = .RELNAX_KCACHE, .in = &.{1}, .need = .RELNAX_Q8, .need_in = &q8_modes_pre, .why = "the key store keeps the keys of RELNAX_Q8's pre-quantized modes" },
    .{ .when = .RELNAX_VCACHE, .in = &.{1}, .need = .RELNAX_KCACHE, .need_in = &.{1}, .why = "RELNAX_VCACHE shares the RELNAX_KCACHE SlotStore" },
    .{ .when = .RELNAX_VCACHE, .in = &.{1}, .need = .RELNAX_PV_Q8_FAST, .need_in = &.{ 1, 2, 3 }, .why = "only RELNAX_PV_Q8_FAST reads quantized INT8 V across chunks" },
    // A lossy row whose arithmetic depends on how many requests share a step (the concurrent MoE, the batched draft,
    // the step-width bf16 gate) is the int8 preset's only: the exact preset's output never depends on load. An
    // order-class concurrency row (SPLIT_KPS_*_CONC, RELSPLIT_OPT 5 and 6, the order STEP_* rows, the tree widths) may
    // enter the exact preset, and so the int8 preset, once it wins the standard concurrency cell.
    .{ .when = .MOE_CONC_NAX, .in = &.{1}, .need = .PRESET, .need_in = &.{@intFromEnum(Preset.int8)}, .why = "the concurrent MoE's numerics depend on the slots that run, so only the int8 preset serves it" },
    .{ .when = .MOE_CONC_I8, .in = &.{ 1, 2, 3, 4 }, .need = .PRESET, .need_in = &.{@intFromEnum(Preset.int8)}, .why = "the concurrent MoE's numerics depend on the slots that run, so only the int8 preset serves it" },
    .{ .when = .DFLASH_BATCH, .in = &.{1}, .need = .PRESET, .need_in = &.{@intFromEnum(Preset.int8)}, .why = "a batched draft's numerics depend on the lanes that draft with it, so only the int8 preset serves it" },
    .{ .when = .STEP_GATE_NO_BOTH, .in = &.{ 32, 48, 64 }, .need = .PRESET, .need_in = &.{@intFromEnum(Preset.int8)}, .why = "the step-width bf16 gate engages by the rows of every slot, so only the int8 preset serves it" },
    .{ .when = .MOE_FEW_I8_8L, .in = &.{1}, .need = .MOE_FEW_OPT, .need_in = &.{42}, .why = "the int8 8-lane down serves only with the 42 tiles" },
    .{ .when = .HEAD_RAW_GREEDY, .in = &.{1}, .need = .GREEDY_ACCEPT_2K, .need_in = &.{1}, .why = "the raw-head accept is a GREEDY_ACCEPT_2K path" },
    .{ .when = .HEAD_RAW_GREEDY, .in = &.{1}, .need = .LM_HEAD, .need_in = &.{mode_cached}, .why = "the raw-head accept reads the native int8 head" },
    .{ .when = .PREP_Q8, .in = &.{ 1, 2 }, .need = .RELNAX_Q8, .need_in = &q8_modes_pre, .why = "only RELNAX_Q8 15..19, 21..24, 31, 54 and 62 read a pre-quantized Q" },
    .{ .when = .RELNAX_GRID, .in = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .need = .RELNAX_Q8, .need_in = &q8_modes_pre, .why = "only RELNAX_Q8 15..19, 21..24, 31, 54 and 62 read the grid order" },
    .{ .when = .RELNAX_LONG_BQ, .in = &.{ 1, 2 }, .need = .RELNAX_Q8, .need_in = &q8_modes_pre, .why = "only RELNAX_Q8 15..19, 21..24, 31, 54 and 62 read RELNAX_LONG_BQ" },
    .{ .when = .RELNAX_PV_SKIP, .in = &.{1}, .need = .RELNAX_Q8, .need_in = &.{62}, .why = "RELNAX_PV_SKIP serves only RELNAX_Q8=62 (NO_PV_BAR + PAIR_K + TRIM_PTILE)" },
    .{ .when = .RELNAX_PV_Q8_FAST, .in = &.{ 1, 2, 3 }, .need = .RELNAX_Q8, .need_in = &.{62}, .why = "RELNAX_PV_Q8_FAST serves only RELNAX_Q8=62" },
    .{ .when = .RELNAX_DT_PHASE2, .in = &.{1}, .need = .RELNAX_Q8, .need_in = &.{62}, .why = "RELNAX_DT_PHASE2 serves only RELNAX_Q8=62" },
    .{ .when = .RELNAX_PV, .in = &.{1}, .need = .RELNAX_Q8, .need_in = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .why = "only RELNAX_Q8 1..8 read RELNAX_PV=1" },
    .{ .when = .RELNAX_PV, .in = &.{2}, .need = .RELNAX_Q8, .need_in = &.{ 5, 6, 7, 8, 15 }, .why = "only RELNAX_Q8 5..8 and 15 read RELNAX_PV=2" },
    .{ .when = .GATE_NAX_BF16, .in = &.{1}, .need = .GATE_NAX, .need_in = &.{ 1, 2, 3, 4, 5 }, .why = "the bf16 output is the NAX gate's" },
    .{ .when = .GATE_IO_BF16, .in = &.{1}, .need = .GATE_NAX, .need_in = &.{ 1, 2, 3, 4, 5 }, .why = "the bf16 gate I/O feeds the NAX gate" },
    .{ .when = .GATE_NO_BOTH, .in = &.{1}, .need = .GATE_IO_BF16, .need_in = &.{1}, .why = "no-both is a path of the bf16 gate I/O" },
    .{ .when = .MOE_TILE, .in = &.{64}, .need = .MOE_GU_MODE, .need_in = &.{-1}, .why = "MOE_GU_MODE names the gate_up kernel itself" },
    .{ .when = .PRECONV, .in = &.{ 1, 2, 3, 4, 5 }, .need = .MOE, .need_in = &.{1}, .why = "the scratch it converts is MOE=pf2's" },
    .{ .when = .PRECONV, .in = &.{ 1, 2, 3, 4, 5 }, .need = .MOE_SCRATCH_SCOPE, .need_in = &.{ 1, 2, 3 }, .why = "MOE_SCRATCH_SCOPE=off keeps no scratch to convert" },
    .{ .when = .MOE_SCRATCH_SCOPE, .need = .MOE, .need_in = &.{1}, .why = "the scratch is MOE=pf2's" },
    .{ .when = .WIDEN_NONCORE, .in = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, .need = .MOE, .need_in = &.{1}, .why = "the widened layers are MOE=pf2's int8 copies" },
    .{ .when = .PRE_DRAFT_FIRST, .in = &.{ 1, 2, 3 }, .need = .PRE_DRAFT, .need_in = &.{1}, .why = "it is a PRE_DRAFT mode" },
    .{ .when = .PRE_DRAFT_TREE, .in = &.{1}, .need = .PRE_DRAFT, .need_in = &.{1}, .why = "it is a PRE_DRAFT mode" },
    .{ .when = .PRE_DRAFT_SPLIT_FLUSH, .in = &.{0}, .need = .PRE_DRAFT_FIRST, .need_in = &.{0}, .why = "the split flush is read only with PRE_DRAFT_FIRST=0" },
    .{ .when = .FLUSH_DRAFT_MID, .in = &.{1}, .need = .PROFILE, .need_in = &.{0}, .why = "PROFILE syncs every launch, so the mid flush is not taken" },
    .{ .when = .PREP_VERIFY_VEC4, .in = &.{1}, .need = .PREP_VEC4, .need_in = &.{1}, .why = "it is the vec4 prep at verify widths" },
    .{ .when = .QKV_MULTI3, .in = &.{1}, .need = .NORM_ROT, .need_in = &.{1}, .why = "the fused q, k and v GEMV reads the norm's rotated rows" },
    .{ .when = .O_NARROW_MIN_M, .need = .TRUNK, .need_in = &.{mode_cached}, .why = "only the native int8 trunk routes o by rows" },
    .{ .when = .DFLASH_NARROW_MIN_M, .need = .DFLASH, .need_in = &.{mode_cached}, .why = "only the int8 drafter routes its projections by rows" },
    .{ .when = .DFLASH_BATCH_NARROW_MIN_M, .need = .DFLASH, .need_in = &.{mode_cached}, .why = "only the int8 drafter routes its projections by rows" },
    .{ .when = .LM_HEAD_NARROW_MIN_M, .need = .LM_HEAD, .need_in = &.{ mode_otf, mode_otf_rf, mode_cached }, .why = "only an int8 head routes by rows" },
};

// ── names the plugin read before ──

pub const Renamed = struct { old: []const u8, new: Id };

/// The host's `MLX_SERVE_*` namespace and `INKLING2_*` fixtures are not the plugin's: each name it served from there
/// moved under `prefix`, and the old name is refused naming the new one.
pub const renamed = [_]Renamed{
    .{ .old = "MLX_SERVE_INKLING2_FUSED", .new = .FUSED },
    .{ .old = "MLX_SERVE_INKLING2_MARKOV_Q8", .new = .MARKOV_Q8 },
    .{ .old = "MLX_SERVE_INKLING2_PF_INT8", .new = .PF_INT8 },
    .{ .old = "MLX_SERVE_INKLING2_PIPELINES_AT_LOAD", .new = .PIPELINES_AT_LOAD },
    .{ .old = "MLX_SERVE_INKLING2_PROMPT_TAIL", .new = .PROMPT_TAIL },
    .{ .old = "MLX_SERVE_INKLING2_TREE", .new = .TREE },
    .{ .old = "MLX_SERVE_INKLING2_TRUNK_Q8", .new = .TRUNK_Q8 },
    .{ .old = "INKLING2_STEP_GROUP_SPLIT", .new = .STEP_GROUP_SPLIT },
};

/// Suffixes under `prefix` with no path any more (removed switches and the min_m thresholds no mode reads); `*` = any rest.
pub const removed = [_][]const u8{
    "TRUNK_MIN_M",        "DFLASH_MIN_M",        "ATTN",              "MOE_W4A8*",          "MOE_RF",             "MOE_SWZ",
    "MOE_DOWN_SCATTER",    "MOE_DOWN_UNSORT",   "MOE_ER_HALF",        "MOE_CACHE_SLOTS",    "MOE_FEW_DET",
    "MOE_WIDEN_FP4",      "WIDEN_FP4",           "MOE_SCRATCH_MIN_M", "GEMV_BBLK",          "GEMV_FUSED",         "GEMV_RPL*",
    "GEMV_SGM8",          "GEMV_XROT_F32",       "W8A16_NAX*",        "NARROW_BN",          "NARROW_NSG",         "NARROW_MIN_N",
    "NARROW_FUSED",       "HEAD_ARGMAX_TG",      "HEAD_GREEDY_FUSED", "LM_HEAD_FUSED",      "GEMM_OPT",           "QKV_NAX_I8",
    "PREFILL_QKV_MULTI3", "PREFILL_DIRECT_OFF0", "RELCOMB_ROT",       "RELNAX_BQ",          "RELNAX_Q8_OPT",      "MOE_CONC_DOWN_1PASS", "STEP_RQ",            "RELCOMB_RQ",
    "ROUTER_FEW",         "ROUTER_TOPK_FUSED",   "SUM_2PASS",         "SUM_V2",             "TOPK_GROUP_V2",      "TOPK_HEAVY_FIRST",
    "VERIFY_FUSE",        "VERIFY_LOOP_FUSE",    "GATE_FEW",          "GATE_DOWN_FEW",      "GATE_DOWN_NAX",      "GATE_MM_NORM",
    "COMMIT_OVERLAY",     "COMMIT_STREAM",       "COPY_*",            "CMD_BUF_OPS",        "BATCH_ROT3",         "DFLASH_EDGE_W",
    "DFLASH_HEAD_Q4",     "NONCORE_*",         "PLUGIN_COPY",        "PRECONV_NONCORE",    "RELEASE_TAIL_CORE",
    "TREE_CALIB_*",       "TREE_FULL_Z",         "TREE_WIDTH",        "RQ_VEC4",
};

/// Test fixtures (a test skips without them); never settings, never refused. `INKLING2_PACK_OUT` and
/// `INKLING2_PACK_SOURCE`: the pack-hint8 step's output folder and the `source` its marker names.
pub const Fixture = enum { INKLING2_PACK, INKLING2_DFLASH2_DIR, INKLING2_DFLASH2_FIXTURES, INKLING2_PACK_OUT, INKLING2_PACK_SOURCE };

// ── presets ──

pub const Preset = enum(i32) { exact = 0, int8 = 1 };

/// The preset a resolved settings value serves (PRESET's reader outside the load plan).
pub fn presetOf(s: *const Settings) Preset {
    return @enumFromInt(s.get(.PRESET));
}

/// Each preset's `NAME=VALUE` lines (`#` comments). `exact` names the table's defaults, so it changes nothing.
pub const preset_text = [_][]const u8{ @embedFile("presets/exact.env"), @embedFile("presets/int8.env") };

// ── the resolved value ──

pub const Settings = struct {
    v: [n]i32 = defaults,
    src: [n]Source = @splat(Source.default),
    /// A default or preset value a rule reset to its default: the rule's reason (the line prints it).
    inert: [n]?[]const u8 = @splat(null),
    /// The value the reset replaced.
    was: [n]i32 = defaults,
    path_len: u16 = 0,
    path: [path_cap]u8 = @splat(0),

    pub fn get(s: *const Settings, id: Id) i32 {
        return s.v[@intFromEnum(id)];
    }

    pub fn on(s: *const Settings, id: Id) bool {
        return s.get(id) != 0;
    }

    /// A non-negative value as u32 (`auto` = -1 reads as 0: ask `get` where auto differs).
    pub fn u(s: *const Settings, id: Id) u32 {
        const x = s.get(id);
        return if (x < 0) 0 else @intCast(x);
    }

    pub fn mode(s: *const Settings, id: Id) Hint8Mode {
        return @enumFromInt(@as(u8, @intCast(s.get(id))));
    }

    /// Whether the environment set it (an explicit request), not a default or the preset.
    pub fn explicit(s: *const Settings, id: Id) bool {
        return s.src[@intFromEnum(id)] == .env;
    }

    pub fn preset(s: *const Settings) Preset {
        return @enumFromInt(s.get(.PRESET));
    }

    /// PIPELINES_AT_LOAD's folder when it names one.
    pub fn pathText(s: *const Settings) []const u8 {
        return s.path[0..s.path_len];
    }

    pub fn same(a: *const Settings, b: *const Settings) bool {
        return std.mem.eql(i32, &a.v, &b.v) and std.mem.eql(u8, a.pathText(), b.pathText());
    }

    /// The first value two settings differ in.
    pub fn firstDiff(a: *const Settings, b: *const Settings) ?Id {
        for (0..n) |i| if (a.v[i] != b.v[i]) return @enumFromInt(i);
        if (!std.mem.eql(u8, a.pathText(), b.pathText())) return .PIPELINES_AT_LOAD;
        return null;
    }

    pub fn digest(s: *const Settings) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(std.mem.sliceAsBytes(&s.v));
        h.update(s.pathText());
        var d: [32]u8 = undefined;
        h.final(&d);
        return d;
    }

    /// The value's text as its row spells it.
    pub fn text(s: *const Settings, id: Id, buf: []u8) []const u8 {
        if (row(id).kind == .path and s.get(id) == path_set) return s.pathText();
        return valueText(id, s.get(id), buf);
    }
};

/// `v` as row `id` spells it (a path row: off, a path, default).
pub fn valueText(id: Id, v: i32, buf: []u8) []const u8 {
    const r = row(id);
    switch (r.kind) {
        .bool => return if (v != 0) "1" else "0",
        .path => return switch (v) {
            path_off => "off",
            path_set => "a path",
            else => "default",
        },
        .choice, .int, .bits => {
            for (r.spell) |sp| if (sp.v == v) return sp.t;
            return std.fmt.bufPrint(buf, "{d}", .{v}) catch "?";
        },
    }
}

// ── grammar ──

/// A decimal integer: an optional `-`, then digits; nothing else.
pub fn decimal(t: []const u8) ?i32 {
    if (t.len == 0 or t.len > 11) return null;
    var i: usize = 0;
    var neg = false;
    if (t[0] == '-') {
        if (t.len == 1) return null;
        neg = true;
        i = 1;
    }
    var acc: i64 = 0;
    while (i < t.len) : (i += 1) {
        const c = t[i];
        if (c < '0' or c > '9') return null;
        acc = acc * 10 + @as(i64, c - '0');
        if (acc > std.math.maxInt(i32)) return null;
    }
    const out: i32 = @intCast(if (neg) -acc else acc);
    return out;
}

fn intOk(r: *const Row, v: i32) bool {
    for (r.also) |a| if (a == v) return true;
    if (r.hi < r.lo) return false;
    return v >= r.lo and v <= r.hi and @rem(v - r.lo, r.step) == 0;
}

/// `t` read under row `id`'s kind; null = not a value of it. A path row writes its path to `path`.
pub fn parseValue(id: Id, t: []const u8, path: ?*Settings) ?i32 {
    const r = row(id);
    switch (r.kind) {
        .bool => {
            if (std.mem.eql(u8, t, "1") or std.mem.eql(u8, t, "on") or std.mem.eql(u8, t, "true")) return 1;
            if (std.mem.eql(u8, t, "0") or std.mem.eql(u8, t, "off") or std.mem.eql(u8, t, "false")) return 0;
            return null;
        },
        .choice => {
            for (r.spell) |sp| if (std.mem.eql(u8, t, sp.t)) return sp.v;
            return null;
        },
        .int => {
            for (r.spell) |sp| if (std.mem.eql(u8, t, sp.t)) return sp.v;
            const v = decimal(t) orelse return null;
            return if (intOk(r, v)) v else null;
        },
        .bits => {
            const v = decimal(t) orelse return null;
            if (v < 0) return null;
            const bits: u32 = @intCast(r.hi);
            const x: u32 = @intCast(v);
            return if (x & ~bits == 0) v else null;
        },
        .path => {
            for ([_][]const u8{ "0", "off", "false", "no" }) |o| if (std.mem.eql(u8, t, o)) return path_off;
            if (t.len == 0 or t[0] != '/' or t.len >= path_cap) return null;
            if (path) |s| {
                @memcpy(s.path[0..t.len], t);
                s.path_len = @intCast(t.len);
            }
            return path_set;
        },
    }
}

/// What row `id` accepts, as a refusal or the app's option help prints it.
pub const accepted: [n][]const u8 = blk: {
    @setEvalBranchQuota(400_000);
    var a: [n][]const u8 = undefined;
    for (rows, 0..) |r, i| {
        var s: []const u8 = "";
        switch (r.kind) {
            .bool => s = "0|1|on|off|true|false",
            .path => s = "0|off|false|no or an absolute path",
            .bits => s = std.fmt.comptimePrint("a bitmask within {d}", .{r.hi}),
            .choice => {
                for (r.spell, 0..) |sp, k| {
                    if (k > 0) s = s ++ "|";
                    s = s ++ sp.t;
                }
            },
            .int => {
                for (r.spell) |sp| s = s ++ sp.t ++ "|";
                for (r.also, 0..) |x, k| {
                    if (k > 0) s = s ++ "|";
                    s = s ++ std.fmt.comptimePrint("{d}", .{x});
                }
                if (r.hi >= r.lo) {
                    if (r.also.len > 0) s = s ++ "|";
                    s = s ++ std.fmt.comptimePrint("{d}..{d}", .{ r.lo, r.hi });
                    if (r.step != 1) s = s ++ std.fmt.comptimePrint(" in steps of {d}", .{r.step});
                }
            },
        }
        a[i] = s;
    }
    break :blk a;
};

// ── refusal text ──

var msg_ring: [16][512]u8 = undefined;
var msg_next = std.atomic.Value(u32).init(0);

/// A refusal's text, kept until 16 later refusals (the host reads a verdict's text after the call returns).
pub fn say(comptime fmt: []const u8, args: anytype) []const u8 {
    const i = msg_next.fetchAdd(1, .monotonic) % msg_ring.len;
    return std.fmt.bufPrint(&msg_ring[i], fmt, args) catch blk: {
        const tail = "...";
        @memcpy(msg_ring[i][msg_ring[i].len - tail.len ..], tail);
        break :blk &msg_ring[i];
    };
}

fn refuseValue(id: Id, t: []const u8, from: []const u8) []const u8 {
    return say("{s}={s}{s} is not a value of it (accepted: {s})", .{ name(id), t, from, accepted[@intFromEnum(id)] });
}

fn sourceName(src: Source) []const u8 {
    return switch (src) {
        .default => "the default",
        .preset => "the preset",
        .env => "set",
    };
}

// ── resolve ──

pub const Resolved = union(enum) {
    ok: Settings,
    refused: []const u8,
};

fn indexOfName(nm: []const u8) ?Id {
    for (names, 0..) |x, i| if (std.mem.eql(u8, x, nm)) return @enumFromInt(i);
    return null;
}

fn removedName(suffix: []const u8) bool {
    for (removed) |r| {
        if (r[r.len - 1] == '*') {
            if (std.mem.startsWith(u8, suffix, r[0 .. r.len - 1])) return true;
        } else if (std.mem.eql(u8, suffix, r)) return true;
    }
    return false;
}

fn renamedTo(nm: []const u8) ?Id {
    for (renamed) |r| if (std.mem.eql(u8, nm, r.old)) return r.new;
    return null;
}

fn splitEntry(e: []const u8) ?[2][]const u8 {
    const eq = std.mem.indexOfScalar(u8, e, '=') orelse return null;
    return .{ e[0..eq], e[eq + 1 ..] };
}

fn apply(s: *Settings, id: Id, t: []const u8, src: Source, from: []const u8) ?[]const u8 {
    if (t.len == 0) return say("{s} is set empty{s}: unset it, or set one of {s}", .{ name(id), from, accepted[@intFromEnum(id)] });
    const v = parseValue(id, t, s) orelse return refuseValue(id, t, from);
    s.v[@intFromEnum(id)] = v;
    s.src[@intFromEnum(id)] = src;
    return null;
}

/// The process's settings from `env` (`NAME=VALUE` entries; the process's own through `resolveProcess`): the defaults,
/// the preset `INKLING2_HINT8_PRESET` names, then every `INKLING2_HINT8_*` entry; then the rules. Test and release
/// builds both resolve here.
pub fn resolve(env: []const []const u8) Resolved {
    return resolveFor(env, .exact);
}

/// `resolve` with the preset a pack selects when the environment names none: a `hint8-rf` pack serves `int8`.
pub fn resolveFor(env: []const []const u8, pack_preset: Preset) Resolved {
    var s: Settings = .{};
    var preset_v: ?[]const u8 = null;
    for (env) |e| {
        const kv = splitEntry(e) orelse continue;
        if (renamedTo(kv[0])) |new| return .{ .refused = say("{s} was renamed to {s}: set that name instead", .{ kv[0], name(new) }) };
        if (!std.mem.startsWith(u8, kv[0], prefix)) continue;
        const id = indexOfName(kv[0]) orelse {
            if (removedName(kv[0][prefix.len..])) return .{ .refused = say("{s} was removed (no path serves it): unset it", .{kv[0]}) };
            return .{ .refused = say("{s} is not a setting of inkling2_hint8 (its README lists them)", .{kv[0]}) };
        };
        if (id == .PRESET) preset_v = kv[1];
    }
    if (preset_v) |t| {
        if (apply(&s, .PRESET, t, .env, "")) |why| return .{ .refused = why };
    } else if (pack_preset != .exact) {
        if (apply(&s, .PRESET, @tagName(pack_preset), .preset, " (the pack's)")) |why| return .{ .refused = why };
    }
    var lines = std.mem.splitScalar(u8, preset_text[@intCast(s.get(.PRESET))], '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        const kv = splitEntry(line) orelse return .{ .refused = say("the preset line '{s}' is not NAME=VALUE", .{line}) };
        const id = indexOfName(kv[0]) orelse return .{ .refused = say("the preset names {s}, which is not a setting", .{kv[0]}) };
        if (id == .PRESET) return .{ .refused = say("a preset cannot name {s}", .{kv[0]}) };
        if (apply(&s, id, kv[1], .preset, " (the preset)")) |why| return .{ .refused = why };
    }
    for (env) |e| {
        const kv = splitEntry(e) orelse continue;
        const id = indexOfName(kv[0]) orelse continue;
        if (id == .PRESET) continue;
        if (apply(&s, id, kv[1], .env, "")) |why| return .{ .refused = why };
    }
    if (applyRules(&s)) |why| return .{ .refused = why };
    return .{ .ok = s };
}

fn contains(set: []const i32, v: i32) bool {
    return std.mem.indexOfScalar(i32, set, v) != null;
}

fn setText(id: Id, set: []const i32, buf: []u8) []const u8 {
    var w: usize = 0;
    for (set, 0..) |v, k| {
        var vb: [24]u8 = undefined;
        const t = valueText(id, v, &vb);
        const sep: []const u8 = if (k == 0) "" else "|";
        if (w + sep.len + t.len > buf.len) break;
        @memcpy(buf[w..][0..sep.len], sep);
        w += sep.len;
        @memcpy(buf[w..][0..t.len], t);
        w += t.len;
    }
    return buf[0..w];
}

/// Each rule over `s`: a value the environment set refuses; a default or preset value is reset to its default, and
/// `inert` keeps the reason.
fn applyRules(s: *Settings) ?[]const u8 {
    var pass: usize = 0;
    while (pass <= rules.len) : (pass += 1) {
        var changed = false;
        for (rules) |r| {
            const w = @intFromEnum(r.when);
            const asked = if (r.in.len == 0) s.src[w] == .env else contains(r.in, s.v[w]);
            if (!asked or contains(r.need_in, s.v[@intFromEnum(r.need)])) continue;
            if (s.src[w] == .env) {
                var b1: [24]u8 = undefined;
                var b2: [24]u8 = undefined;
                var b3: [160]u8 = undefined;
                return say("{s}={s} needs {s} in {{{s}}}, which is {s} ({s}): {s}", .{
                    name(r.when),          s.text(r.when, &b1), name(r.need),  setText(r.need, r.need_in, &b3),
                    s.text(r.need, &b2), sourceName(s.src[@intFromEnum(r.need)]), r.why,
                });
            }
            if (s.v[w] == rows[w].default) continue; // a default never asks (tested)
            s.was[w] = s.v[w];
            s.v[w] = rows[w].default;
            s.inert[w] = r.why;
            changed = true;
        }
        if (!changed) return null;
    }
    return null;
}

// ── the process ──

/// The process environment's entries (`NAME=VALUE`), read here only; the caller frees the list (`c_allocator`).
fn processEnv() std.ArrayList([]const u8) {
    var list: std.ArrayList([]const u8) = .empty;
    if (comptime builtin.os.tag == .windows) return list;
    var i: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) list.append(std.heap.c_allocator, std.mem.span(e)) catch break;
    return list;
}

/// `resolve` of the process environment.
pub fn resolveProcess() Resolved {
    var list = processEnv();
    defer list.deinit(std.heap.c_allocator);
    return resolve(list.items);
}

var proc_mu: std.c.pthread_mutex_t = .{};
/// The serving load's settings, facts and record. With no load serving (a kernel test), the defaults (the `exact`
/// preset) or a test's (`testSet`), and no record.
var live: Settings = .{};
var live_facts: LoadFacts = .{};
var live_record: ?*Record = null;
var live_loads: u32 = 0;

/// Parse's resolve of the process environment.
pub fn forParse() Resolved {
    return forParseFor(.exact);
}

/// `forParse` for a pack whose marker selects a preset (`resolveFor`).
pub fn forParseFor(pack_preset: Preset) Resolved {
    _ = std.c.pthread_mutex_lock(&proc_mu);
    defer _ = std.c.pthread_mutex_unlock(&proc_mu);
    var list = processEnv();
    defer list.deinit(std.heap.c_allocator);
    return resolveFor(list.items, pack_preset);
}

/// Whether the plugin claims every inkling2_loop pack (`CLAIM=all`, a box's control on the release pack) and not only
/// `hint8-rf` packs.
pub fn claimsEveryPack(s: *const Settings) bool {
    return s.get(.CLAIM) == 1;
}

/// A load's settings, facts and record become the serving ones; null, or the refusal when a load already serves.
/// One load at a time: the records, the expert scratch and the linear cache each have one owner.
pub fn install(s: *const Settings, f: LoadFacts, rec: *Record) ?[]const u8 {
    _ = std.c.pthread_mutex_lock(&proc_mu);
    defer _ = std.c.pthread_mutex_unlock(&proc_mu);
    if (live_loads > 0) return say("inkling2_hint8 serves one load at a time: a second concurrent load is refused (unload the serving model first)", .{});
    live = s.*;
    live_facts = f;
    rec.* = .{};
    live_record = rec;
    live_loads = 1;
    return null;
}

/// The serving load ends: its record is no longer written.
pub fn uninstall() void {
    _ = std.c.pthread_mutex_lock(&proc_mu);
    defer _ = std.c.pthread_mutex_unlock(&proc_mu);
    live_loads = 0;
    live_record = null;
}

/// A fixed row's value (an exact-class row with no gate: scheduling, layout, diagnostics).
pub fn fixed(comptime id: Id) i32 {
    comptime if (rows[@intFromEnum(id)].use != .fixed) @compileError("settings: " ++ @tagName(id) ++ " is not a fixed row: read it through take or the load plan");
    return live.v[@intFromEnum(id)];
}

pub fn fixedOn(comptime id: Id) bool {
    return fixed(id) != 0;
}

/// A knob's value (order class, no gate, no record): it applies wherever its reader runs.
pub fn knob(comptime id: Id) i32 {
    comptime if (rows[@intFromEnum(id)].use != .knob) @compileError("settings: " ++ @tagName(id) ++ " is not a knob: read it through its own kind's reader");
    return live.v[@intFromEnum(id)];
}

pub fn knobOn(comptime id: Id) bool {
    return knob(id) != 0;
}

/// A load row's or a plan component's value as the serving load resolved it: for the load plan (`load_plan.zig`) and
/// its handles only (every other file reads rows through `take` and `fixed`).
pub fn planned(comptime id: Id) i32 {
    comptime if (rows[@intFromEnum(id)].use != .load and rows[@intFromEnum(id)].use != .plan) @compileError("settings: " ++ @tagName(id) ++ " is not a load row or a plan component");
    return live.v[@intFromEnum(id)];
}

/// The serving load's facts (the load plan's handles read them).
pub fn facts() *const LoadFacts {
    return &live_facts;
}

/// A test fixture's value (a path); null = unset, the test skips.
pub fn fixture(f: Fixture) ?[]const u8 {
    return if (std.c.getenv(@tagName(f))) |p| std.mem.span(p) else null;
}

/// `$HOME` (PIPELINES_AT_LOAD's default folder).
pub fn home() ?[]const u8 {
    return if (std.c.getenv("HOME")) |p| std.mem.span(p) else null;
}

/// The pipelines record's composition key: the resolved settings and the MLX variables observed (MLX's own and the
/// host's change which kernels a launch builds), in any order; never the raw spellings of the plugin's own.
pub fn composition(s: *const Settings) [32]u8 {
    var acc = s.digest();
    var list = processEnv();
    defer list.deinit(std.heap.c_allocator);
    for (list.items) |e| {
        if (!std.mem.startsWith(u8, e, "MLX_") or std.mem.indexOf(u8, e, "DIAG") != null) continue;
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(e, &d, .{});
        for (&acc, d) |*x, y| x.* ^= y;
    }
    return acc;
}

/// The MLX variables observed (MLX's own and the host's): the plugin cannot refuse them, so the line names them.
pub fn observed(buf: []u8) []const u8 {
    var w: usize = 0;
    var list = processEnv();
    defer list.deinit(std.heap.c_allocator);
    for (list.items) |e| {
        if (!std.mem.startsWith(u8, e, "MLX_")) continue;
        if (w + e.len + 1 > buf.len) break;
        if (w > 0) {
            buf[w] = ' ';
            w += 1;
        }
        @memcpy(buf[w..][0..e.len], e);
        w += e.len;
    }
    return buf[0..w];
}

// ── the model's settings (settings_json) ──

/// LoopCD contrastive decoding from recurrent states (arXiv:2610.02185): contrasts the final recurrent pass
/// against an earlier pass (`ref_pass`, 1-indexed, default 1 = `h_1`) before the coda (`hidden`, Eq. 2) or after
/// the coda and LM head (`logits` fixed Eq. 3, `adaptive` margin-gated Eq. 4).
pub const LoopCd = struct {
    pub const Mode = enum(u8) { off, hidden, logits, adaptive };

    mode: Mode = .off,
    /// Fixed strength `omega` (`hidden`/`logits`) or adaptive cap `omega_max` (`adaptive`); finite and >= 0.
    omega: f32 = 0.0,
    /// 1-indexed reference recurrent pass `b` in `1 .. passes - 1` (default 1 = `h_1`).
    ref_pass: u32 = 1,

    pub fn defaultOmega(m: Mode) f32 {
        return switch (m) {
            .off => 0.0,
            .hidden, .logits => 0.3,
            .adaptive => 0.5,
        };
    }
};

/// A model's own settings, from the host's `settings_json` (launch flags and Model Settings that shape a load). Its
/// keys mix the host's and the plugin's, so only the plugin's keys are read and typed; another key is the host's.
pub const Model = struct {
    /// `"accel"`: false = the host declined the accelerators (they do not fit): every int8 copy stays unbuilt.
    accel: bool = true,
    accel_set: bool = false,
    /// `"loopcd"`: a mode name, or `{"mode", "omega", "ref_pass"}`.
    loopcd: LoopCd = .{},
    loopcd_set: bool = false,
};

pub const ModelResolved = union(enum) {
    ok: Model,
    refused: []const u8,
};

/// The plugin's keys this registry reads from `settings_json`.
pub const model_keys = [_][]const u8{ "accel", "loopcd" };

fn jsonFloat(v: std.json.Value) ?f64 {
    const f: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

fn jsonU32(v: std.json.Value) ?u32 {
    if (v != .integer) return null;
    return std.math.cast(u32, v.integer);
}

/// `settings_json` read once for a model: malformed JSON, a non-object, `accel` that is not a JSON bool, and a
/// `loopcd` that is not a mode or `{mode, omega, ref_pass}` are refused by name. The bill and the load call it on the
/// `settings_json` they get (the host re-bills under `"accel":false`), so both read one decision.
pub fn resolveModel(settings_json: []const u8) ModelResolved {
    var out: Model = .{};
    if (settings_json.len == 0) return .{ .ok = out };
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), settings_json, .{}) catch
        return .{ .refused = "inkling2_hint8: the model settings are not JSON" };
    if (doc != .object) return .{ .refused = "inkling2_hint8: the model settings are not a JSON object" };
    if (doc.object.get("accel")) |a| {
        if (a != .bool) return .{ .refused = "inkling2_hint8: the model setting accel is not true or false" };
        out.accel = a.bool;
        out.accel_set = true;
    }
    if (doc.object.get("loopcd")) |v| {
        out.loopcd = readLoopCd(v) orelse return .{ .refused = "inkling2_loop: the loopcd model setting is not a mode or {mode, omega, ref_pass}" };
        out.loopcd_set = true;
    }
    return .{ .ok = out };
}

fn readLoopCd(v: std.json.Value) ?LoopCd {
    var out: LoopCd = .{};
    var tuned = false;
    switch (v) {
        .string => |s| {
            out.mode = std.meta.stringToEnum(LoopCd.Mode, s) orelse return null;
            out.omega = LoopCd.defaultOmega(out.mode);
        },
        .object => |o| {
            var it = o.iterator();
            while (it.next()) |kv| {
                const k = kv.key_ptr.*;
                const x = kv.value_ptr.*;
                if (std.mem.eql(u8, k, "mode")) {
                    if (x != .string) return null;
                    out.mode = std.meta.stringToEnum(LoopCd.Mode, x.string) orelse return null;
                } else if (std.mem.eql(u8, k, "omega")) {
                    const f = jsonFloat(x) orelse return null;
                    out.omega = @floatCast(f);
                    if (!std.math.isFinite(out.omega) or out.omega < 0) return null;
                    tuned = true;
                } else if (std.mem.eql(u8, k, "ref_pass")) {
                    out.ref_pass = jsonU32(x) orelse return null;
                    if (out.ref_pass == 0) return null;
                    tuned = true;
                } else return null;
            }
            if (o.get("omega") == null) out.omega = LoopCd.defaultOmega(out.mode);
        },
        else => return null,
    }
    if (out.mode == .off and tuned) return null;
    return out;
}

// ── engagement: what a load serves ──

/// What a load-time component served for a row: the value, and why it differs from the request when it does.
pub const Served = struct {
    id: Id,
    v: i32,
    /// The static fact that turned the request off, as the line prints it.
    why: []const u8 = "",
    /// The host's `"accel":false` turned it off: the host's memory decision, declared on every int8 copy, so it
    /// prints even for a value the environment set.
    declined: bool = false,
    /// How it serves, beside its value (native, lazy, a count).
    note: []const u8 = "",
};

/// The comparison of a load's request with what it served, and the one load line built from it.
pub const Report = struct {
    line: []const u8,
    refused: ?[]const u8 = null,
};

fn put(buf: []u8, w: *usize, t: []const u8) void {
    const k = @min(t.len, buf.len - w.*);
    @memcpy(buf[w.*..][0..k], t[0..k]);
    w.* += k;
}

fn putf(buf: []u8, w: *usize, comptime fmt: []const u8, args: anytype) void {
    const got = std.fmt.bufPrint(buf[w.*..], fmt, args) catch {
        w.* = buf.len;
        return;
    };
    w.* += got.len;
}

/// A predicate as the line prints it.
fn predText(p: Pred, buf: []u8) []const u8 {
    return switch (p) {
        .hidden_div => |x| std.fmt.bufPrint(buf, "hidden%{d}", .{x}) catch "hidden_div",
        .hidden_is => |x| std.fmt.bufPrint(buf, "hidden={d}", .{x}) catch "hidden_is",
        .inter_is => |x| std.fmt.bufPrint(buf, "inter={d}", .{x}) catch "inter_is",
        .min_pairs => |x| std.fmt.bufPrint(buf, "pairs>={d}", .{x}) catch "min_pairs",
        .set => |x| std.fmt.bufPrint(buf, "set({s})", .{@tagName(x)}) catch "set",
        .unset => |x| std.fmt.bufPrint(buf, "unset({s})", .{@tagName(x)}) catch "unset",
        .on => |x| std.fmt.bufPrint(buf, "on({s})", .{@tagName(x)}) catch "on",
        .wide_or => |x| std.fmt.bufPrint(buf, "prompt-rows>64|on({s})", .{@tagName(x)}) catch "wide_or",
        else => @tagName(p),
    };
}

/// What the line says of the per-call gate `pc`.
fn gateText(pc: PerCall, buf: []u8) []const u8 {
    var w: usize = 0;
    switch (pc.phase) {
        .any => {},
        .prompt => put(buf, &w, "prompt "),
        .step => put(buf, &w, "step "),
    }
    if (pc.min_rows > 0) putf(buf, &w, "rows>={d} ", .{pc.min_rows});
    if (pc.max_rows > 0) putf(buf, &w, "rows<={d} ", .{pc.max_rows});
    if (pc.step_max_rows > 0) putf(buf, &w, "step-rows<={d} ", .{pc.step_max_rows});
    if (pc.min_slots > 0) putf(buf, &w, "slots>={d} ", .{pc.min_slots});
    if (pc.max_slots > 0) putf(buf, &w, "slots<={d} ", .{pc.max_slots});
    if (pc.min_keys > 0) putf(buf, &w, "keys>={d} ", .{pc.min_keys});
    if (pc.max_keys > 0) putf(buf, &w, "keys<={d} ", .{pc.max_keys});
    if (pc.greedy_only) put(buf, &w, "greedy ");
    if (pc.drafter) put(buf, &w, "drafter ");
    for (pc.preds) |p| {
        var pb: [48]u8 = undefined;
        put(buf, &w, predText(p, &pb));
        put(buf, &w, " ");
    }
    while (w > 0 and buf[w - 1] == ' ') w -= 1;
    return buf[0..w];
}

/// The load's facts a gate's static part reads. `known` = false (a test of the line alone): every static predicate
/// holds.
pub const LoadFacts = struct {
    /// The context the host asks the load to serve; 0 = the model's largest.
    served_context: u64 = 0,
    drafter: bool = false,
    known: bool = false,
    nax: bool = true,
    hidden: u32 = 0,
    inter: u32 = 0,
    top_k: u32 = 0,
    trunk_cached: bool = false,
    head_native: bool = false,
    dflash_cached: bool = false,
    int8_gemv: bool = false,
    /// LoopCD changes the logits (the claim is lossy).
    loopcd: bool = false,
    /// The load serves the plugin's step kernels (FUSED on a Metal build).
    fused: bool = true,
    /// A prompt's tail rides its last chunk (PROMPT_TAIL on a Metal build).
    prompt_tail: bool = true,
    /// The plugin's kernels by origin (`kernels.all_kernels`): plugin-origin of all, for the claim.
    kernels_plugin: u32 = 0,
    kernels_all: u32 = 0,
};

/// The value at which row `id` asks for nothing: a lever's `idle`, else 0.
fn idleOf(id: Id) i32 {
    return if (rows[@intFromEnum(id)].per_call) |pc| pc.idle else 0;
}

/// Whether RELNAX_Q8's value `v` is a mode that reads a pre-quantized Q (15..19, 21..24, 31, 54, 62): the one statement of
/// the set (the rules, the q8_pre_mode predicate and the int8 attention's dispatch read it).
pub fn q8PreQ(v: i32) bool {
    return std.mem.indexOfScalar(i32, &q8_modes_pre, v) != null;
}

/// Static predicate `p` on `s` and `f`.
fn staticHolds(p: Pred, s: *const Settings, f: *const LoadFacts) bool {
    if (!f.known) return true;
    return switch (p) {
        .nax => f.nax,
        .trunk_cached => f.trunk_cached,
        .head_native => f.head_native,
        .dflash_cached => f.dflash_cached,
        .int8_gemv => f.int8_gemv,
        .chain => s.get(.TREE) == 0,
        .prompt_tail => s.get(.PROMPT_TAIL) != 0,
        .q8_pre_mode => q8PreQ(s.get(.RELNAX_Q8)),
        .hidden_div => |x| f.hidden == 0 or f.hidden % x == 0,
        .hidden_is => |x| f.hidden == 0 or f.hidden == x,
        .inter_is => |x| f.inter == 0 or f.inter == x,
        .set => |x| s.get(x) != idleOf(x),
        .unset => |x| s.get(x) == idleOf(x),
        else => true,
    };
}

/// Why a per-call gate can never open on this load (a static predicate, a drafter's rounds without one, rows past the
/// served context); null = it can.
pub fn staticFail(pc: PerCall, s: *const Settings, f: *const LoadFacts, buf: []u8) ?[]const u8 {
    if (pc.drafter and !f.drafter) return "the pack serves no drafter";
    if (pc.min_rows > 0 and f.served_context > 0 and pc.min_rows > f.served_context) return "its rows exceed the served context";
    for (pc.preds) |p| if (p.isStatic() and !staticHolds(p, s, f)) {
        var pb: [48]u8 = undefined;
        return std.fmt.bufPrint(buf, "{s} does not hold", .{predText(p, &pb)}) catch "a static predicate";
    };
    return null;
}

/// Whether row `i` of `s` is a requested lever that can never serve on this load (its static gate fails).
fn leverDead(i: usize, s: *const Settings, f: *const LoadFacts) bool {
    const pc = rows[i].per_call orelse return false;
    if (s.v[i] == pc.idle) return false;
    var b: [96]u8 = undefined;
    return staticFail(pc, s, f, &b) != null;
}

/// The builtin inkling2 the claim compares against (mlx-serve core, the shipped composition).
pub const audited_builtin = "e8470383";

/// The claim the code can back: `lossy` when a value is precision-down (or LoopCD changes the logits); otherwise
/// `order-class`, since the plugin's own kernels serve where the builtin has others (their origin digests are tested,
/// their precision is not audited).
fn claimText(lossy: bool, f: *const LoadFacts, buf: []u8) []const u8 {
    if (lossy) return "lossy";
    if (f.kernels_all == 0) return std.fmt.bufPrint(buf, "order-class vs builtin {s} (the plugin's kernels serve; not audited)", .{audited_builtin}) catch "order-class";
    return std.fmt.bufPrint(buf, "order-class vs builtin {s} ({d} of {d} kernels are the plugin's sources, not the builtin's; not audited)", .{ audited_builtin, f.kernels_plugin, f.kernels_all }) catch "order-class";
}

/// `s` against what the load served (`served`) and the static gates: a value the environment set that does not serve
/// refuses (but the host's `"accel":false`, declared on every int8 copy); a default or preset one prints as inert with
/// its reason. The line lists the preset, every value that is not the default, what each component served, the inert
/// values, the per-call gates of the levers asked for, the class lists and the claim.
pub fn compare(s: *const Settings, served: []const Served, f: LoadFacts, buf: []u8) Report {
    var w: usize = 0;
    var b1: [24]u8 = undefined;
    var b2: [24]u8 = undefined;
    var sb: [192]u8 = undefined;
    const dg = s.digest();
    const hex = std.fmt.bytesToHex(dg[0..4].*, .lower);
    putf(buf, &w, "[inkling2_hint8] settings preset={s} digest={s}:", .{ @tagName(s.preset()), &hex });
    for (served) |e| {
        const i = @intFromEnum(e.id);
        if (s.v[i] != e.v and s.src[i] == .env and !e.declined) {
            return .{ .line = buf[0..w], .refused = say("{s}={s} was set and {s} serves {s}: {s}", .{ name(e.id), s.text(e.id, &b1), rows[i].reader, valueText(e.id, e.v, &b2), e.why }) };
        }
    }
    for (rows, 0..) |r, i| {
        const id: Id = @enumFromInt(i);
        const pc = r.per_call orelse continue;
        if (s.v[i] == pc.idle or s.src[i] != .env) continue;
        if (staticFail(pc, s, &f, &sb)) |why| return .{ .line = buf[0..w], .refused = say("{s}={s} can never serve on this load: {s}", .{ name(id), s.text(id, &b1), why }) };
    }
    // What each load-time component served.
    put(buf, &w, " served:");
    for (served) |e| {
        putf(buf, &w, " {s}={s}", .{ @tagName(e.id), valueText(e.id, e.v, &b1) });
        if (e.note.len > 0) putf(buf, &w, "({s})", .{e.note});
        if (s.get(e.id) != e.v) {
            putf(buf, &w, "[asked {s}: {s}]", .{ s.text(e.id, &b2), e.why });
        } else if (s.inert[@intFromEnum(e.id)]) |why| {
            putf(buf, &w, "[inert {s}: {s}]", .{ valueText(e.id, s.was[@intFromEnum(e.id)], &b2), why });
        }
        if (classAt(e.id, e.v)) |c| putf(buf, &w, "[{s}]", .{@tagName(c)});
    }
    // Every other value that is not the default.
    put(buf, &w, " set:");
    for (rows, 0..) |r, i| {
        const id: Id = @enumFromInt(i);
        // A requested lever prints at its default too, with its gate.
        const asked_call = if (r.per_call) |pc| s.v[i] != pc.idle else false;
        if (id == .PRESET or (s.v[i] == r.default and s.inert[i] == null and !asked_call)) continue;
        var dup = false;
        for (served) |e| dup = dup or e.id == id;
        if (dup) continue;
        if (s.inert[i]) |why| {
            putf(buf, &w, " {s}={s}[inert: {s}]", .{ @tagName(id), valueText(id, s.was[i], &b1), why });
            continue;
        }
        if (r.per_call) |pc| if (staticFail(pc, s, &f, &sb)) |why| {
            // A default that can never serve here is left out; a preset value prints as inert, by its predicate.
            if (s.v[i] != r.default) putf(buf, &w, " {s}={s}[inert: {s}]", .{ @tagName(id), s.text(id, &b1), why });
            continue;
        };
        putf(buf, &w, " {s}={s}", .{ @tagName(id), s.text(id, &b1) });
        if (r.per_call) |pc| if (s.v[i] != pc.idle) {
            var gb: [256]u8 = undefined;
            putf(buf, &w, "(when {s})", .{gateText(pc, &gb)});
        };
        if (classAt(id, s.v[i])) |c| putf(buf, &w, "[{s}]", .{@tagName(c)});
    }
    const listed = putClasses(s, &f, buf, &w);
    put(buf, &w, " claim=");
    put(buf, &w, if (listed.nondeterministic) "nondeterministic (not reproducible run to run)" else claimText(listed.lossy or f.loopcd, &f, &sb));
    return .{ .line = buf[0..w] };
}

// ── per-call levers: the forward's facts, the handle, the record ──

/// The facts of the running forward a gate reads. A forward (`engine` sequence, a drafter's block, a round) sets
/// one at entry (`enter`); a launch over fewer rows, or one layer's facts, narrows it (`narrow`). No dispatch site
/// passes a fact of its own.
pub const Fwd = struct {
    phase: Phase = .any,
    rows: u32 = 0,
    keys: u32 = 0,
    /// The forward's active slots (lanes): a prompt's 1, a batched step's or a round's lanes. `rows` counts all of
    /// their rows.
    n_slots: u32 = 1,
    sampled: bool = false,
    verify: bool = false,
    global: bool = false,
    sliding: bool = false,
    rf_banks: bool = false,
    boundary: bool = false,
    ring: bool = false,
    /// The rows taken in this forward, and those served or refused (kept on the outermost record).
    taken: [taken_words]u64 = @splat(0),
    done: [taken_words]u64 = @splat(0),
    /// The record this one narrows, or the forward it runs inside (a round's model forward).
    up: ?*Fwd = null,
};

const taken_words = (n + 63) / 64;

threadlocal var cur: ?*Fwd = null;

/// `f` becomes the running forward's record; returns the one it replaces (hand it to `leave`). A record entered inside
/// another (a narrowed record, or a round's model forward) reads the outer records' taken rows while keeping its own
/// taken rows scoped until `leave`.
pub fn enter(f: *Fwd) ?*Fwd {
    const prev = cur;
    // A record entered again (a variable a forward reuses) takes the running one as its outer record anew; one that
    // is already outside the running record keeps its place, so the chain never loops.
    var outside = false;
    var p = prev;
    while (p) |x| : (p = x.up) {
        if (x == f) {
            outside = true;
            break;
        }
    }
    if (!outside) f.up = prev;
    cur = f;
    return prev;
}

/// Leaves the running record for `prev`. Leaving an owned record checks it (either the outermost forward or a narrowed
/// child leaving to its parent `f.up`): a lever taken in it and neither served nor refused is a site bug, printed once
/// a row (`[inkling2_hint8] ... a site bug`) while it serves.
pub fn leave(prev: ?*Fwd) void {
    if (cur) |f| if (prev == null or prev == f.up) checkForward(f);
    cur = prev;
}

fn checkForward(f: *const Fwd) void {
    const rec = live_record orelse return;
    for (f.taken, f.done, 0..) |t, d, wi| {
        var bugs = t & ~d;
        while (bugs != 0) {
            const b: usize = @ctz(bugs);
            bugs &= bugs - 1;
            const i = wi * 64 + b;
            if (i >= n or rec.bug_told[i]) continue;
            rec.bug_told[i] = true;
            var b1: [24]u8 = undefined;
            told_log("[inkling2_hint8] {s}={s} was eligible in a forward and neither served nor refused: a site bug\n", .{ names[i], live.text(@enumFromInt(i), &b1) });
        }
    }
}

/// The running forward's record, or null outside one.
pub fn current() ?*Fwd {
    return cur;
}

/// What a narrowed record changes.
pub const Narrow = struct {
    rows: ?u32 = null,
    keys: ?u32 = null,
    global: ?bool = null,
    sliding: ?bool = null,
    rf_banks: ?bool = null,
    boundary: ?bool = null,
    ring: ?bool = null,
};

/// A copy of the running record with `c`'s facts, for one launch or one layer (enter it, then leave). Outside a
/// forward, a record of `c`'s facts alone.
pub fn narrow(c: Narrow) Fwd {
    var f: Fwd = if (cur) |p| p.* else .{};
    f.up = cur;
    f.taken = @splat(0);
    f.done = @splat(0);
    if (c.rows) |x| f.rows = x;
    if (c.keys) |x| f.keys = x;
    if (c.global) |x| f.global = x;
    if (c.sliding) |x| f.sliding = x;
    if (c.rf_banks) |x| f.rf_banks = x;
    if (c.boundary) |x| f.boundary = x;
    if (c.ring) |x| f.ring = x;
    return f;
}

fn takenIn(f: *const Fwd, i: usize) bool {
    const wi = i / 64;
    const bit = @as(u64, 1) << @intCast(i % 64);
    var p: ?*const Fwd = f;
    var hops: u32 = 0;
    while (p) |u| : (hops += 1) {
        if (u.taken[wi] & bit != 0) return true;
        if (hops >= 64) break;
        p = u.up;
    }
    return false;
}

fn markTaken(f: *Fwd, i: usize) void {
    f.taken[i / 64] |= @as(u64, 1) << @intCast(i % 64);
}

/// Dynamic predicate `p` on the forward `f`.
fn dynamicHolds(p: Pred, f: *Fwd) bool {
    return switch (p) {
        .few => f.rows > 1 or f.verify,
        .verify => f.verify,
        .not_verify => !f.verify,
        .one_slot => f.n_slots == 1,
        .rows_min_s => f.rows >= @as(u32, @intCast(@max(live.get(.STREAM_VEC4_MIN_S), 0))),
        .conc_min_s => f.rows >= @as(u32, @intCast(@max(live.get(.MOE_CONC_MIN_S), 0))),
        .gemv_rows => gemvRows(f.rows),
        .sliding => f.sliding,
        .global => f.global,
        .rf_banks => f.rf_banks,
        .not_boundary => !f.boundary,
        .ring => f.ring,
        .min_pairs => |x| @as(u64, f.rows) * live_facts.top_k >= x,
        .on => |x| takenIn(f, @intFromEnum(x)),
        .wide_or => |x| (f.rows > 64 and f.phase != .step) or takenIn(f, @intFromEnum(x)),
        .strided_prep => takenIn(f, @intFromEnum(Id.PREP_STRIDED)) or takenIn(f, @intFromEnum(Id.PREP_VERIFY_STRIDED)) or takenIn(f, @intFromEnum(Id.PREP_VERIFY_WIDE)),
        else => true,
    };
}

/// The int8 trunk's one M routing rule for its GEMV: 1..16 rows below NARROW_MIN_M (0: every row up to 16).
pub fn gemvRows(m: u32) bool {
    const nm: u32 = @intCast(@max(live.get(.NARROW_MIN_M), 0));
    return m >= 1 and m <= 16 and (nm == 0 or m < nm);
}

/// Gate `pc` on the forward `f` (null: outside a forward, where only a static gate is read; `take` never reads a
/// dynamic gate there).
fn holds(pc: PerCall, f: ?*Fwd) bool {
    if (pc.drafter and live_facts.known and !live_facts.drafter) return false;
    for (pc.preds) |p| if (p.isStatic() and !staticHolds(p, &live, &live_facts)) return false;
    const fw = f orelse return true;
    if (pc.phase != .any and fw.phase != .any and pc.phase != fw.phase) return false;
    if (pc.min_rows > 0 and fw.rows < pc.min_rows) return false;
    const rows_cap = if (fw.phase == .step and pc.step_max_rows > 0) pc.step_max_rows else pc.max_rows;
    if (rows_cap > 0 and fw.rows > rows_cap) return false;
    if (pc.min_slots > 0 and fw.n_slots < pc.min_slots) return false;
    if (pc.max_slots > 0 and fw.n_slots > pc.max_slots) return false;
    if (pc.min_keys > 0 and fw.keys < pc.min_keys) return false;
    if (pc.max_keys > 0 and fw.keys > pc.max_keys) return false;
    if (pc.greedy_only and fw.sampled) return false;
    for (pc.preds) |p| if (!p.isStatic() and !dynamicHolds(p, fw)) return false;
    return true;
}

fn phaseIndex(f: *const Fwd) usize {
    return if (f.phase == .prompt) 0 else 1;
}

/// The levers whose path launches no plugin kernel (TurboNAX, MLX ops, scheduling): their site records "served"
/// by hand (`Lever.served`) after the path ran. Every other lever is recorded by the launches it owns.
const served_by_hand = [_]Id{
    .TREE,          .FLUSH_COMMIT,    .FLUSH_VERIFY_TAIL, .PRE_DRAFT,     .PRE_DRAFT_SPLIT_FLUSH, .PRE_DRAFT_TREE,
    .PRE_DRAFT_FIRST, .ASYNC_GREEDY_DRAFT, .PREFILL_RING, .SLIDE_SUB_CAP, .PREFILL_ASYNC,         .ROUTER_NAX,
    .QKV_MULTI3,    .GEMV_M_BLOCK,    .DFLASH_SLIM,       .HEAD_RAW_GREEDY, .GATHER_ROWMAP,       .GU_ACT,
    .PROMPT_HEAD,   .SKIP_DEAD_WRITES, .OPEN_WIN_COMPACT, .COMMIT_FUSE,   .GREEDY_ACCEPT_2K,      .ROUTE_SORT,
    .NORM_ROT,      .RELNAX_PATH,     .RELNAX_OPT,        .RELNAX_Q8,     .RELNAX_PV,             .RELNAX_GRID,
    .PREP_STRIDED,  .MOE_TILE,        .MOE_GU_MODE,       .STEP_ROUTER_NAX,   .PRE_DRAFT_CONC,    .DFLASH_BATCH,
    .NARROW_MULTI3,
};

fn byHand(comptime id: Id) bool {
    for (served_by_hand) |x| if (x == id) return true;
    return false;
}

/// A lever's handle: its value, on a launch whose gate opened. Its path's launches record "served"; a site that
/// cannot serve names why (`refused`).
pub fn Lever(comptime id: Id) type {
    return struct {
        v: i32,

        const Self = @This();
        pub const row_id = id;

        pub fn on(l: Self) bool {
            return l.v != 0;
        }

        /// A non-negative value as u32 (`auto` = -1 reads as 0).
        pub fn u(l: Self) u32 {
            return if (l.v < 0) 0 else @intCast(l.v);
        }

        /// The site could not serve this launch: the reason, recorded and printed once.
        pub fn refused(l: Self, comptime why: []const u8) void {
            _ = l;
            noteRefused(@intFromEnum(id), reasonOf(why));
        }

        /// The path ran (a lever whose path launches no plugin kernel; `served_by_hand`).
        pub fn served(l: Self) void {
            comptime if (!byHand(id)) @compileError("settings: " ++ @tagName(id) ++ "'s launches record it: add the row to its kernels' owners, not a hand record");
            _ = l;
            noteServed(@intFromEnum(id));
        }
    };
}

/// Row `id`'s handle when its gate opens on the running forward's facts; null when the lever asks for nothing (its
/// idle value) or the gate is closed. An open gate records "eligible" and marks the row taken in this forward.
/// A lever whose gate has a per-call part (`dynamicGate`) is taken only in a forward: with no record there are no
/// facts to read, so a test build panics naming the lever and its caller, and a release build refuses it and logs
/// the site bug once. A lever whose gate is static alone reads the same outside a forward.
pub fn take(comptime id: Id) ?Lever(id) {
    const i = @intFromEnum(id);
    const pc = comptime blk: {
        const r = rows[i];
        if (r.use != .lever) @compileError("settings: " ++ @tagName(id) ++ " is not a lever: read it through fixed or the load plan");
        break :blk r.per_call.?;
    };
    const v = live.v[i];
    if (v == pc.idle) return null;
    const fw = cur orelse {
        if (comptime dynamicGate(pc)) {
            outsideForward(i, @returnAddress());
            return null;
        }
        if (!holds(pc, null)) return null;
        return .{ .v = v };
    };
    if (!holds(pc, fw)) return null;
    markTaken(fw, i);
    if (live_record) |rec| _ = @atomicRmw(u64, &rec.eligible[i][phaseIndex(fw)], .Add, 1, .monotonic);
    return .{ .v = v };
}

/// Whether gate `pc` reads a forward's facts: its phase, rows, keys, sampling or a dynamic predicate.
pub fn dynamicGate(comptime pc: PerCall) bool {
    if (pc.phase != .any or pc.min_rows > 0 or pc.max_rows > 0 or pc.step_max_rows > 0 or pc.min_keys > 0 or pc.max_keys > 0 or pc.greedy_only) return true;
    if (pc.min_slots > 0 or pc.max_slots > 0) return true;
    for (pc.preds) |p| if (!p.isStatic()) return true;
    return false;
}

/// The rows a release build has logged as taken outside a forward (once each).
var outside_told: [n]bool = @splat(false);

/// A lever with a per-call gate taken with no forward record: a site bug. A test build panics naming the lever and
/// the caller's return address; a release build refuses the lever (main's path serves) and logs the site bug once.
fn outsideForward(i: usize, caller: usize) void {
    if (builtin.is_test) std.debug.panic("inkling2_hint8: {s} was taken outside a forward (caller at 0x{x}): its gate reads a forward's facts; the caller must enter a record (registry.enter)", .{ names[i], caller });
    if (@atomicRmw(bool, &outside_told[i], .Xchg, true, .monotonic)) return;
    told_log("[inkling2_hint8] {s} was taken outside a forward and refused: a site bug\n", .{names[i]});
}

/// The most refusal reasons a row keeps.
pub const max_reasons = 4;

/// One load's record of every lever: eligible, served and refused launches by phase (prompt, step), and the refusal
/// reasons. The load owns it; `install` makes it the one written.
pub const Record = struct {
    eligible: [n][2]u64 = @splat(@splat(0)),
    served: [n][2]u64 = @splat(@splat(0)),
    refused: [n][2]u64 = @splat(@splat(0)),
    /// `reasonOf` pointers (0 = empty).
    reasons: [n][max_reasons]usize = @splat(@splat(0)),
    /// A forward's site bug was printed for the row.
    bug_told: [n]bool = @splat(false),
};

/// A stable pointer to the reason `why` (one per distinct text).
fn reasonOf(comptime why: []const u8) *const []const u8 {
    const R = struct {
        const text: []const u8 = why;
    };
    return &R.text;
}

fn markDone(f: *Fwd, i: usize) void {
    const wi = i / 64;
    const bit = @as(u64, 1) << @intCast(i % 64);
    var p: ?*Fwd = f;
    var hops: u32 = 0;
    while (p) |u| : (hops += 1) {
        u.done[wi] |= bit;
        if (hops >= 64) break;
        p = u.up;
    }
}

fn noteServed(i: usize) void {
    const f = cur orelse return;
    markDone(f, i);
    const rec = live_record orelse return;
    _ = @atomicRmw(u64, &rec.served[i][phaseIndex(f)], .Add, 1, .monotonic);
}

fn noteRefused(i: usize, why: *const []const u8) void {
    const f = cur orelse return;
    markDone(f, i);
    const rec = live_record orelse return;
    _ = @atomicRmw(u64, &rec.refused[i][phaseIndex(f)], .Add, 1, .monotonic);
    const key = @intFromPtr(why);
    for (&rec.reasons[i]) |*slot| {
        const got = @cmpxchgStrong(usize, slot, 0, key, .monotonic, .monotonic);
        if (got == null) {
            told_log("[inkling2_hint8] {s} refused: {s}\n", .{ names[i], why.* });
            return;
        }
        if (got.? == key) return;
    }
}

/// The log line writer (`kit log`, bound by the plugin at open); null = silent (an MLX-free test).
pub var log_fn: ?*const fn (msg: []const u8) void = null;

fn told_log(comptime fmt: []const u8, args: anytype) void {
    const lf = log_fn orelse return;
    var b: [256]u8 = undefined;
    lf(std.fmt.bufPrint(&b, fmt, args) catch return);
}

/// A plugin kernel's launch: "served" for the rows that own it (one of them must be taken in the running forward
/// when every owner is a lever; a test build panics otherwise) and for each row a template argument was built from.
/// Outside a forward (a load-time launch, a kernel test, the pipeline replay) nothing is recorded or checked.
pub fn launched(owners: []const Id, tags: []const Id) void {
    const f = cur orelse return;
    var any_taken = owners.len == 0;
    var any_fixed = false;
    for (owners) |id| {
        const i = @intFromEnum(id);
        if (rows[i].use != .lever) {
            any_fixed = true;
            noteServed(i);
        } else if (takenIn(f, i)) {
            any_taken = true;
            noteServed(i);
        }
    }
    if (!any_taken and !any_fixed and builtin.is_test) {
        std.debug.panic("inkling2_hint8: a launch owned by {s} ran in a forward that took none of its owners", .{name(owners[0])});
    }
    for (tags) |id| noteServed(@intFromEnum(id));
}

/// The unload line: for each lever the serving settings ask for, never eligible, eligible and never served (a site
/// bug), served, or refused and why ("" = none asked).
pub fn unloadLine(rec: *const Record, buf: []u8) []const u8 {
    var w: usize = 0;
    var b1: [24]u8 = undefined;
    var sb: [96]u8 = undefined;
    put(buf, &w, "[inkling2_hint8] levers at unload:");
    for (rows, 0..) |r, i| {
        if (r.use == .plan) {
            const prf = rec.refused[i][0] + rec.refused[i][1];
            if (prf == 0) continue;
            putf(buf, &w, " {s} fell back[", .{@tagName(r.id)});
            for (rec.reasons[i], 0..) |x, k| {
                if (x == 0) break;
                if (k > 0) put(buf, &w, "; ");
                put(buf, &w, @as(*const []const u8, @ptrFromInt(x)).*);
            }
            putf(buf, &w, " x{d}];", .{prf});
            continue;
        }
        const pc = r.per_call orelse continue;
        if (live.v[i] == pc.idle or live.inert[i] != null) continue;
        const id: Id = @enumFromInt(i);
        putf(buf, &w, " {s}={s}", .{ @tagName(id), live.text(id, &b1) });
        const el = rec.eligible[i][0] + rec.eligible[i][1];
        const sv = rec.served[i][0] + rec.served[i][1];
        const rf = rec.refused[i][0] + rec.refused[i][1];
        if (sv > 0) {
            putf(buf, &w, " served(prompt {d}, step {d})", .{ rec.served[i][0], rec.served[i][1] });
        } else if (rf > 0) {
            put(buf, &w, " refused");
        } else if (el > 0) {
            put(buf, &w, " eligible-never-served(a site bug)");
        } else if (staticFail(pc, &live, &live_facts, &sb)) |why| {
            putf(buf, &w, " never-eligible({s})", .{why});
        } else {
            put(buf, &w, " never-eligible");
        }
        if (rf > 0) {
            put(buf, &w, "[");
            for (rec.reasons[i], 0..) |x, k| {
                if (x == 0) break;
                if (k > 0) put(buf, &w, "; ");
                put(buf, &w, @as(*const []const u8, @ptrFromInt(x)).*);
            }
            putf(buf, &w, " x{d}]", .{rf});
        }
        put(buf, &w, ";");
    }
    return buf[0..w];
}

/// A plan component's per-call fallback on this launch (a TurboNAX refusal sends the int8 GEMM to w8a8's, the cached
/// trunk to the dense projection, the lazy head to the dense head): recorded with its reason, printed once, and listed
/// at unload.
pub fn componentRefused(comptime id: Id, comptime why: []const u8) void {
    comptime if (rows[@intFromEnum(id)].use != .plan) @compileError("settings: " ++ @tagName(id) ++ " is not a plan component");
    noteRefused(@intFromEnum(id), reasonOf(why));
}

/// A plan component served a launch on its int8 path (its handle's site records it).
pub fn componentServed(comptime id: Id) void {
    comptime if (rows[@intFromEnum(id)].use != .plan) @compileError("settings: " ++ @tagName(id) ++ " is not a plan component");
    noteServed(@intFromEnum(id));
}

/// The serving load's record (the unload line reads it); null with no load serving.
pub fn record() ?*Record {
    return live_record;
}

/// Whether the record shows a site bug: a lever eligible on some launch and never served or refused.
pub fn siteBug(rec: *const Record) ?Id {
    for (rows, 0..) |r, i| {
        if (r.use != .lever) continue;
        const el = rec.eligible[i][0] + rec.eligible[i][1];
        const sv = rec.served[i][0] + rec.served[i][1];
        const rf = rec.refused[i][0] + rec.refused[i][1];
        if (el > 0 and sv == 0 and rf == 0) return @enumFromInt(i);
    }
    return null;
}

// ── test builds ──

var test_over: [n]?[]const u8 = @splat(null);
var test_num: [n][24]u8 = undefined;

/// A test's settings scope: `end` puts back the settings and overrides it found.
pub const TestScope = struct {
    live: Settings,
    facts: LoadFacts,
    over: [n]?[]const u8,

    pub fn end(t: *const TestScope) void {
        live = t.live;
        live_facts = t.facts;
        test_over = t.over;
        cur = null;
    }
};

/// A test ends with no forward record running, even when an expectation returned early before its `leave` (the
/// record lived in the test's frame).
pub fn testReset() void {
    if (!builtin.is_test) @compileError("settings.testReset is for tests");
    cur = null;
}

pub fn testScope() TestScope {
    if (!builtin.is_test) @compileError("settings.testScope is for tests");
    return .{ .live = live, .facts = live_facts, .over = test_over };
}

/// A test's value for row `id` (null = back to the default): the test's whole override set goes through `resolve`,
/// as an environment would, and the result serves; a set `resolve` refuses fails the test.
pub fn testSet(id: Id, value: ?[]const u8) void {
    if (!builtin.is_test) @compileError("settings.testSet is for tests");
    test_over[@intFromEnum(id)] = value;
    var bufs: [n][160]u8 = undefined;
    var entries: [n][]const u8 = undefined;
    var k: usize = 0;
    for (test_over, 0..) |o, i| if (o) |val| {
        entries[k] = std.fmt.bufPrint(&bufs[k], "{s}={s}", .{ names[i], val }) catch unreachable;
        k += 1;
    };
    switch (resolve(entries[0..k])) {
        .ok => |s| live = s,
        .refused => |why| std.debug.panic("test settings refused: {s}", .{why}),
    }
}

/// A test that sets a row only the int8 preset serves (a lossy row whose numerics follow the load: the `rules` that
/// need PRESET=int8) selects that preset first, as a load would, so its override set resolves with the preset's lines;
/// the refusal under the exact preset stays. Call it before the first `testSet` of such a row (and before computing
/// any baseline the test compares against), inside the test's `testScope`.
pub fn testInt8Preset() void {
    if (!builtin.is_test) @compileError("settings.testInt8Preset is for tests");
    testSet(.PRESET, "int8");
}

pub fn testBool(id: Id, v: ?bool) void {
    testSet(id, if (v) |x| (if (x) "1" else "0") else null);
}

pub fn testInt(id: Id, v: ?i64) void {
    const x = v orelse return testSet(id, null);
    const t = std.fmt.bufPrint(&test_num[@intFromEnum(id)], "{d}", .{x}) catch unreachable;
    testSet(id, t);
}

// ── the app's options ──

fn spellOf(r: *const Row, v: i32) ?[]const u8 {
    for (r.spell) |sp| if (sp.v == v) return sp.t;
    return null;
}

/// The rows the app shows as plugin options, each a `(name, kind, default, help)` the kit's `Option` takes.
pub const OptionKind = enum { bool, number, text };
pub const OptionRow = struct { name: []const u8, kind: OptionKind, default: []const u8, help: []const u8 };

pub const option_rows = blk: {
    @setEvalBranchQuota(400_000);
    var count: usize = 0;
    for (rows) |r| count += @intFromBool(r.option);
    var a: [count]OptionRow = undefined;
    var k: usize = 0;
    for (rows, 0..) |r, i| {
        if (!r.option) continue;
        const def_text: []const u8 = switch (r.kind) {
            .bool => if (r.default != 0) "1" else "0",
            .path => "",
            .choice, .int, .bits => spellOf(&r, r.default) orelse std.fmt.comptimePrint("{d}", .{r.default}),
        };
        const kind: OptionKind = switch (r.kind) {
            .bool => .bool,
            .int, .bits => if (r.spell.len == 0) .number else .text,
            .choice, .path => .text,
        };
        a[k] = .{ .name = names[i], .kind = kind, .default = def_text, .help = r.help ++ " [" ++ accepted[i] ++ "]" };
        k += 1;
    }
    break :blk a;
};

// ── tests ──

const testing = std.testing;

fn ok(env: []const []const u8) !Settings {
    return switch (resolve(env)) {
        .ok => |s| s,
        .refused => |why| {
            std.debug.print("refused: {s}\n", .{why});
            return error.TestUnexpectedResult;
        },
    };
}

fn refusedWith(env: []const []const u8, needle: []const u8) !void {
    switch (resolve(env)) {
        .ok => return error.TestUnexpectedResult,
        .refused => |why| if (std.mem.indexOf(u8, why, needle) == null) {
            std.debug.print("refusal '{s}' does not name '{s}'\n", .{ why, needle });
            return error.TestUnexpectedResult;
        },
    }
}

test "mlx-free: settings: a dynamic gate reads the forward, a static one does not" {
}

test "mlx-free: settings: the reader kinds: a lever has a gate, a fixed row is exact, a knob is order-class with no gate" {
    // `useError` is the compile-time check every row passes (the comptime block above runs it on the table).
    try testing.expect(useError(.lever, true, .order) == null);
    try testing.expect(useError(.lever, false, .order) != null);
    try testing.expect(useError(.fixed, false, .exact) == null);
    try testing.expect(useError(.fixed, false, .order) != null);
    try testing.expect(useError(.fixed, true, .exact) != null);
    try testing.expect(useError(.knob, false, .order) == null);
    try testing.expect(useError(.knob, false, .exact) != null);
    try testing.expect(useError(.knob, false, .lossy) != null);
    try testing.expect(useError(.knob, true, .order) != null);
    try testing.expect(useError(.load, true, .exact) != null);
    // Every row of the table passes it, and every fixed row is exact, every knob order.
    for (rows, 0..) |r, i| {
        try testing.expect(useError(r.use, r.per_call != null, class_of[i].class) == null);
        if (r.use == .knob) try testing.expectEqual(Precision.order, class_of[i].class);
        if (r.use == .fixed) try testing.expectEqual(Precision.exact, class_of[i].class);
    }
}

test "mlx-free: settings: a step gate may declare its own width and its active slots, past a prompt's 64 rows" {
    // A few-row kernel whose limit is 64 rows in a prompt and 128 in a step of up to 8 active slots.
    const pc: PerCall = .{ .max_rows = 64, .step_max_rows = 128, .max_slots = 8 };
    try testing.expect(dynamicGate(pc));
    try testing.expect(dynamicGate(.{ .max_slots = 4 }));
    try testing.expect(dynamicGate(.{ .step_max_rows = 72 }));
    var prompt: Fwd = .{ .phase = .prompt, .rows = 64 };
    try testing.expect(holds(pc, &prompt));
    prompt.rows = 65;
    try testing.expect(!holds(pc, &prompt));
    // 8 slots of a 9-row verify: 72 rows, past the prompt bound, within the step's.
    var step: Fwd = .{ .phase = .step, .rows = 72, .n_slots = 8, .verify = true };
    try testing.expect(holds(pc, &step));
    step.rows = 129;
    try testing.expect(!holds(pc, &step));
    step.rows = 72;
    step.n_slots = 9;
    try testing.expect(!holds(pc, &step));
    // A gate with no step width keeps its rows bound in steps (the B=1 bound until a kernel's limit says otherwise).
    var few: Fwd = .{ .phase = .step, .rows = 72, .n_slots = 8 };
    try testing.expect(!holds(few_rows, &few));
    few.rows = 9;
    few.n_slots = 1;
    try testing.expect(holds(few_rows, &few));
    // min_slots: a batched-only path.
    var one: Fwd = .{ .phase = .step, .rows = 9, .n_slots = 1 };
    try testing.expect(!holds(.{ .min_slots = 2 }, &one));
    one.n_slots = 2;
    try testing.expect(holds(.{ .min_slots = 2 }, &one));
    // The load line prints the widths.
    var gb: [128]u8 = undefined;
    try testing.expectEqualStrings("rows<=64 step-rows<=128 slots<=8", gateText(pc, &gb));
}

// N=1 keeps its path: a concurrent step's MoE levers (MOE_CONC_NAX, MOE_CONC_I8, MOE_NARROW_V2, FEW_TAIL_INV,
// TOPK_ROUTE_SORT) never open at one slot, whatever its rows, so a single stream runs the few-row or wide path it ran
// before them; at two slots and MOE_CONC_MIN_S rows they open.
test "mlx-free: settings: the concurrent MoE levers never open at one slot, and open at two" {
    defer testReset();
    const scope = testScope();
    defer scope.end();
    testInt8Preset();
    testSet(.MOE_CONC_NAX, "1");
    testSet(.MOE_CONC_I8, "bm16");
    testSet(.MOE_NARROW_V2, "6");
    testSet(.FEW_TAIL_INV, "1");
    testSet(.TOPK_ROUTE_SORT, "1");
    testSet(.MOE_CONC_MIN_S, "16");
    var rec: Record = .{};
    try testing.expect(install(&live, miniFacts(true), &rec) == null);
    defer uninstall();
    for ([_]u32{ 16, 48, 64, 128 }) |r| {
        var one: Fwd = .{ .phase = .step, .rows = r, .n_slots = 1, .verify = true };
        const prev = enter(&one);
        try testing.expect(take(.MOE_CONC_NAX) == null);
        try testing.expect(take(.MOE_CONC_I8) == null);
        try testing.expect(take(.MOE_NARROW_V2) == null);
        try testing.expect(take(.FEW_TAIL_INV) == null);
        try testing.expect(take(.TOPK_ROUTE_SORT) == null);
        leave(prev);
    }
    var two: Fwd = .{ .phase = .step, .rows = 16, .n_slots = 2, .verify = true };
    var prev = enter(&two);
    try testing.expect(take(.MOE_CONC_NAX) != null);
    try testing.expect(take(.MOE_CONC_I8) != null);
    try testing.expect(take(.MOE_NARROW_V2) != null);
    try testing.expect(take(.FEW_TAIL_INV) != null);
    try testing.expect(take(.TOPK_ROUTE_SORT) != null);
    leave(prev);
    // Fewer rows than MOE_CONC_MIN_S, or a prompt, keep the levers closed.
    var few: Fwd = .{ .phase = .step, .rows = 15, .n_slots = 2, .verify = true };
    prev = enter(&few);
    try testing.expect(take(.MOE_CONC_NAX) == null);
    try testing.expect(take(.MOE_CONC_I8) == null);
    leave(prev);
    var prompt: Fwd = .{ .phase = .prompt, .rows = 64, .n_slots = 2 };
    prev = enter(&prompt);
    try testing.expect(take(.MOE_CONC_NAX) == null);
    leave(prev);
}

test "mlx-free: settings: a lever with a per-call gate is taken only in a forward; a static gate reads the same outside one" {
    defer testReset();
    const scope = testScope();
    defer scope.end();
    // Which gates read a forward's facts (the rule `take` enforces with no record: a test panic, a release refusal).
    try testing.expect(comptime dynamicGate(rows[@intFromEnum(Id.VERIFY_STREAM_TG)].per_call.?));
    try testing.expect(comptime dynamicGate(rows[@intFromEnum(Id.GATE_IO_BF16)].per_call.?));
    try testing.expect(comptime dynamicGate(rows[@intFromEnum(Id.STREAM_VEC4)].per_call.?));
    try testing.expect(comptime dynamicGate(rows[@intFromEnum(Id.DFLASH_DIRECT)].per_call.?));
    try testing.expect(comptime !dynamicGate(rows[@intFromEnum(Id.SKIP_DEAD_WRITES)].per_call.?));
    try testing.expect(comptime !dynamicGate(rows[@intFromEnum(Id.MOE_B64_V2)].per_call.?));
    // A static gate: the same value outside a forward and in one.
    testBool(.SKIP_DEAD_WRITES, true);
    try testing.expect(cur == null);
    try testing.expect(take(.SKIP_DEAD_WRITES) != null);
    var f: Fwd = .{ .phase = .prompt, .rows = 128 };
    const prev = enter(&f);
    defer leave(prev);
    try testing.expect(take(.SKIP_DEAD_WRITES) != null);
    // In a forward the dynamic part is read: the verify stream TG serves 16 rows or fewer, not a 128-row chunk.
    try testing.expect(take(.VERIFY_STREAM_TG) == null);
    var few: Fwd = .{ .phase = .step, .rows = 12 };
    const p2 = enter(&few);
    defer leave(p2);
    try testing.expect(take(.VERIFY_STREAM_TG) != null);
}

test "mlx-free: settings: no env serves the exact preset, every row its default" {
    const s = try ok(&.{});
    try testing.expectEqual(Preset.exact, s.preset());
    for (rows, 0..) |r, i| {
        try testing.expectEqual(r.default, s.v[i]);
        try testing.expect(s.inert[i] == null);
    }
    // No default asks for another value (a rule that a default trips would print the exact preset inert).
    for (rules) |r| if (r.in.len > 0) try testing.expect(!contains(r.in, rows[@intFromEnum(r.when)].default));
}

/// The int8 preset's lines (`presets/int8.env`), as typed values.
const int8_env = [_][2][]const u8{
    .{ "TRUNK", "cached" },          .{ "MOE", "pf2" },                .{ "MOE_TILE", "auto" },
    .{ "LM_HEAD", "cached" },        .{ "PRECONV", "ready" },          .{ "CMD_BUF_MB", "2048" },       .{ "PREFILL_RING", "1" },
    .{ "SLIDE_SUB_CAP", "3072" },    .{ "MOE_SCRATCH_SCOPE", "core" }, .{ "WIDEN_NONCORE", "7" },       .{ "EVAL_EVERY", "4" },
    .{ "RELNAX_Q8", "31" },          .{ "RELNAX_GRID", "7" },          .{ "SUM_STILE", "61" },          .{ "SUM_CSTATE", "1" },
    .{ "GATE_NAX_BF16", "1" },       .{ "GATE_IO_BF16", "1" },         .{ "GATE_NO_BOTH", "1" },        .{ "GATE_INLINE", "1" },
    .{ "BLK_BF16", "1" },            .{ "MOE_B64_V2", "5" },          .{ "MOE_GATHER_V2", "3" },
    .{ "MOE_GU_MODE", "map0_64_sg4" }, .{ "MOE_GU_SWZ", "0" },         .{ "MOE_DN_SWZ", "0" },          .{ "ROUTE_SORT", "2" },
    .{ "SKIP_DEAD_WRITES", "1" },    .{ "STATE_STRIDED", "1" },        .{ "SUM_XM_TAIL", "1" },         .{ "TOPK_SIMD", "1" },
    .{ "PREP_VEC4", "1" },           .{ "PREP_TG", "128" },            .{ "PREP_Q8", "2" },             .{ "NORM_ROT", "1" },
    .{ "QKV_MULTI3", "1" },          .{ "DFLASH_BITS", "4" },          .{ "DFLASH_SHARDS", "32" },
    .{ "PREP_VERIFY_STRIDED", "1" }, .{ "FEW_TAIL_STRIDED", "1" },     .{ "MOE_FEW_OPT", "42" },        .{ "MOE_FEW_I8_8L", "1" },
    .{ "MOE_FEW_FUSED_SUM", "0" },   .{ "ROUTER_BF16", "1" },          .{ "GEMV_NSG2", "1" },           .{ "RELSPLIT_OPT", "1" },
    .{ "SPLIT_KPS_GLOBAL", "512" },  .{ "CACHE_SPLIT_META", "1" },     .{ "TOPK_GROUP_V3", "1" },       .{ "TREE_OPT", "2" },
    .{ "TREE_MAX_CHILDREN", "8" },   .{ "ASYNC_GREEDY_DRAFT", "1" },   .{ "VERIFY_EARLY_FLUSH", "1" },  .{ "VERIFY_EVAL_EVERY", "2" },
    .{ "COMMIT_FUSE", "2" },         .{ "OPEN_WIN_COMPACT", "1" },     .{ "PRE_DRAFT", "1" },           .{ "PRE_DRAFT_FIRST", "3" },
    .{ "PRE_DRAFT_TREE", "1" },     .{ "FLUSH_COMMIT", "0" },        .{ "FLUSH_VERIFY_TAIL", "1" },
    .{ "FLUSH_DRAFT_MID", "1" },     .{ "GREEDY_ACCEPT_2K", "1" },     .{ "HEAD_RAW_GREEDY", "1" },
    .{ "GATE_FP16", "1" },
};

/// The exact preset's lines (`presets/exact.env`), as typed values.
const exact_env = [_][2][]const u8{
    .{ "TRUNK", "off" },           .{ "MOE", "off" },           .{ "DFLASH", "off" },          .{ "LM_HEAD", "off" },
    .{ "RELNAX_Q8", "0" },         .{ "PREFILL_RING", "1" },    .{ "EVAL_EVERY", "4" },        .{ "SUM_STILE", "61" },
    .{ "VERIFY_EARLY_FLUSH", "2" }, .{ "STATE_STRIDED", "1" },  .{ "SUM_XM_TAIL", "1" },       .{ "TOPK_SIMD", "1" },
    .{ "PREP_VEC4", "1" },         .{ "PREP_TG", "128" },       .{ "CMD_BUF_MB", "2048" },     .{ "GATE_FP16", "0" },
};

fn expectPresetIs(s: *const Settings, want: []const [2][]const u8) !void {
    for (want) |kv| {
        var nb: [64]u8 = undefined;
        const nm = try std.fmt.bufPrint(&nb, "{s}{s}", .{ prefix, kv[0] });
        const id = indexOfName(nm) orelse return error.TestUnexpectedResult;
        const v = parseValue(id, kv[1], null) orelse return error.TestUnexpectedResult;
        const i = @intFromEnum(id);
        const got = if (s.inert[i] != null) s.was[i] else s.v[i];
        if (got != v) {
            std.debug.print("{s}: preset {d}, file {d}\n", .{ nm, got, v });
            return error.TestUnexpectedResult;
        }
    }
    // Every value the preset moves from the default is a line of the file.
    for (rows, 0..) |r, i| {
        const got = if (s.inert[i] != null) s.was[i] else s.v[i];
        if (r.id == .PRESET or got == r.default) continue;
        var found = false;
        for (want) |kv| found = found or std.mem.eql(u8, kv[0], @tagName(r.id));
        if (!found) {
            std.debug.print("{s} moved by the preset but not in the file\n", .{names[i]});
            return error.TestUnexpectedResult;
        }
    }
}

test "mlx-free: settings presets: int8 and exact resolve to their files' lines, with no inert value" {
    const exact = try ok(&.{});
    try expectPresetIs(&exact, &exact_env);
    const int8 = try ok(&.{prefix ++ "PRESET=int8"});
    try testing.expectEqual(Preset.int8, int8.preset());
    try expectPresetIs(&int8, &int8_env);
    // Every line of the preset serves: none resolves inert.
    for (int8.inert) |why| try testing.expect(why == null);
    try testing.expectEqual(mode_off, int8.get(.DFLASH));
    try testing.expectEqual(@as(i32, 4), int8.get(.DFLASH_BITS));
    // The deterministic 8-lane down sum stays opt-in: its standard-cell A/B flipped the text and lowered greedy
    // decode (an order-class lever that does both is not folded into a preset), so the int8 preset leaves it off
    // beside the 42 tiles it needs.
    try testing.expectEqual(@as(i32, 0), int8.get(.MOE_FEW_FUSED_SUM));
    try testing.expectEqual(@as(i32, 42), int8.get(.MOE_FEW_OPT));
    // GATE_FP16: off in exact (the builtin's f32 gate), on in int8, and the int8 load line marks it lossy.
    try testing.expect(!exact.on(.GATE_FP16) and int8.on(.GATE_FP16));
    var lb: [8192]u8 = undefined;
    const line = compare(&int8, &.{}, .{ .drafter = true }, &lb).line;
    // The int8 line marks each precision-down value and lists them; the exact line lists none, and names its
    // order-class kernels.
    const lossy_at = std.mem.indexOf(u8, line, " lossy:") orelse return error.TestUnexpectedResult;
    for ([_][]const u8{ "GATE_FP16=1(when prompt rows>=65 on(PREP_VEC4))[lossy]", "RELNAX_Q8=31(when prompt rows>=256 on(RELNAX_PATH))[lossy]" }) |want| {
        if (std.mem.indexOf(u8, line, want) == null) {
            std.debug.print("line '{s}' lacks '{s}'\n", .{ line, want });
            return error.TestUnexpectedResult;
        }
    }
    for ([_][]const u8{ "TRUNK=cached", "MOE=pf2", "LM_HEAD=cached", "RELNAX_Q8=31", "DFLASH_BITS=4", "BLK_BF16=1", "GATE_IO_BF16=1", "GATE_NAX_BF16=1", "ROUTER_BF16=1", "GATE_FP16=1", "PREP_Q8=2", "MOE_B64_V2=5" }) |want| {
        if (std.mem.indexOfPos(u8, line, lossy_at, want) == null) {
            std.debug.print("lossy list lacks '{s}': {s}\n", .{ want, line[lossy_at..] });
            return error.TestUnexpectedResult;
        }
    }
    const el = compare(&exact, &.{}, .{ .drafter = true }, &lb).line;
    try testing.expect(std.mem.indexOf(u8, el, " nondeterministic: none lossy: none order:") != null);
    try testing.expect(std.mem.indexOf(u8, el, " claim=order-class vs builtin " ++ audited_builtin) != null);
    // The exact preset's order-class paths, the router's NAX GEMM and main's-kernel rows included (B4, P1).
    for ([_][]const u8{ "STREAM_VEC4=1", "PREP_SIMD=1", "PREP_VEC4=1", "GATE_NAX=2", "PROMPT_TAIL=1", "FUSED=1", "ROUTER_NAX=1", "GATE_MM=1", "WIDE_ONE_TG=1", "DFLASH_DIRECT=1" }) |want| {
        if (std.mem.indexOfPos(u8, el, std.mem.indexOf(u8, el, " order:").?, want) == null) {
            std.debug.print("exact order list lacks '{s}': {s}\n", .{ want, el });
            return error.TestUnexpectedResult;
        }
    }
    try testing.expect(std.mem.indexOf(u8, el, "GATE_FP16") == null);
    // The same lines exported as explicit variables resolve to the same values as the preset.
    var entries: [int8_env.len][]const u8 = undefined;
    var bufs: [int8_env.len][96]u8 = undefined;
    for (int8_env, 0..) |kv, i| entries[i] = try std.fmt.bufPrint(&bufs[i], "{s}{s}={s}", .{ prefix, kv[0], kv[1] });
    const explicit = try ok(&entries);
    try expectPresetIs(&explicit, &int8_env);
    // Every value but PRESET itself (the explicit lines name no preset).
    try testing.expectEqualSlices(i32, int8.v[1..], explicit.v[1..]);
    try testing.expect(@intFromEnum(Id.PRESET) == 0);
}

test "mlx-free: settings: TRUNK/MOE/DFLASH/LM_HEAD/VISION accept only values with a path; MIN_M switches without a reader are refused" {
    // Rows 2, 3, 12-14, 20, 26 (otf/otf_rf/pf1 with no path), 7, 16 (TRUNK_MIN_M, DFLASH_MIN_M).
    for ([_][]const u8{
        prefix ++ "TRUNK=otf",     prefix ++ "TRUNK=otf_rf", prefix ++ "DFLASH=otf",     prefix ++ "DFLASH=otf_rf",
        prefix ++ "DFLASH=pf1",    prefix ++ "LM_HEAD=pf1",  prefix ++ "VISION=pf1",     prefix ++ "MOE=scratch",
        prefix ++ "TRUNK=cache",
    }) |e| try refusedWith(&.{e}, "is not a value");
    try refusedWith(&.{prefix ++ "TRUNK_MIN_M=256"}, "was removed");
    try refusedWith(&.{prefix ++ "DFLASH_MIN_M=128"}, "was removed");
    try refusedWith(&.{prefix ++ "ATTN=off"}, "was removed");
    try refusedWith(&.{prefix ++ "TRUNKQ8=1"}, "not a setting");
    const s = try ok(&.{ prefix ++ "TRUNK=cached", prefix ++ "LM_HEAD=otf_rf", prefix ++ "VISION=otf", prefix ++ "VISION_MIN_M=64" });
    try testing.expectEqual(Hint8Mode.cached, s.mode(.TRUNK));
    try testing.expectEqual(Hint8Mode.otf_rf, s.mode(.LM_HEAD));
    try testing.expectEqual(@as(u32, 64), s.u(.VISION_MIN_M));
    // Row 28: VISION_MIN_M under cached has no reader.
    try refusedWith(&.{ prefix ++ "VISION=cached", prefix ++ "VISION_MIN_M=64" }, "otf");
}

test "mlx-free: settings: PF_INT8 has one name, one grammar and no silent override of TRUNK or MOE" {
    // Rows 1, 8: PF_INT8 no longer takes the trunk or the experts from an explicit TRUNK/MOE.
    try refusedWith(&.{ prefix ++ "PF_INT8=1", prefix ++ "TRUNK=off" }, "TRUNK");
    try refusedWith(&.{ prefix ++ "PF_INT8=2", prefix ++ "TRUNK=pf1", prefix ++ "MOE=pf2" }, "MOE");
    const lv2 = try ok(&.{ prefix ++ "PF_INT8=2", prefix ++ "TRUNK=pf1" });
    try testing.expectEqual(@as(u32, 2), lv2.u(.PF_INT8));
    try testing.expectEqual(@as(i32, 0), lv2.get(.MOE));
    // Rows 32, 34: out-of-set levels are refused, not read as 0.
    for ([_][]const u8{ "3", "-1", "1.5", "x", "1e0", " 2", "2 " }) |t| {
        var b: [64]u8 = undefined;
        try refusedWith(&.{try std.fmt.bufPrint(&b, "{s}PF_INT8={s}", .{ prefix, t })}, "PF_INT8");
    }
    // Rows 35-37: the host's old name is refused naming the new one; there is one name and one precedence.
    try refusedWith(&.{"MLX_SERVE_INKLING2_PF_INT8=2"}, "renamed to " ++ prefix ++ "PF_INT8");
    // Rows 35, 36: MOE=pf2 or TRUNK=pf1 alone sets no PF_INT8 level (the test build's aliases are gone).
    try testing.expectEqual(@as(i32, 0), (try ok(&.{prefix ++ "MOE=pf2"})).get(.PF_INT8));
    try testing.expectEqual(@as(i32, 0), (try ok(&.{prefix ++ "TRUNK=pf1"})).get(.PF_INT8));
}

test "mlx-free: settings: one bool grammar; the host's old names are refused naming the new ones" {
    for (renamed) |r| {
        var b: [96]u8 = undefined;
        try refusedWith(&.{try std.fmt.bufPrint(&b, "{s}=1", .{r.old})}, name(r.new));
    }
    for ([_][]const u8{ "no", "none", "disable", "2", "enable", "y", "yes", "TRUE", "Off" }) |t| {
        var b: [64]u8 = undefined;
        try refusedWith(&.{try std.fmt.bufPrint(&b, "{s}FUSED={s}", .{ prefix, t })}, "FUSED");
    }
    for ([_][]const u8{ "0", "off", "false" }) |t| {
        var b: [64]u8 = undefined;
        try testing.expect(!(try ok(&.{try std.fmt.bufPrint(&b, "{s}FUSED={s}", .{ prefix, t })})).on(.FUSED));
    }
    for ([_][]const u8{ "TRUNK_Q8=no", "PROMPT_TAIL=no", "TREE=no", "MARKOV_Q8=none", "STEP_GROUP_SPLIT=no" }) |e| {
        var b: [64]u8 = undefined;
        try refusedWith(&.{try std.fmt.bufPrint(&b, "{s}{s}", .{ prefix, e })}, splitEntry(e).?[0]);
    }
    // Row 39: TRUNK_Q8 beside the native trunk is refused, not dropped.
    try refusedWith(&.{ prefix ++ "TRUNK_Q8=1", prefix ++ "TRUNK=cached" }, "TRUNK");
    try testing.expect((try ok(&.{prefix ++ "TRUNK_Q8=1"})).on(.TRUNK_Q8));
    // Rows 47, 48: PIPELINES_AT_LOAD reserves the off words; a relative or other word is refused, never a folder.
    for ([_][]const u8{ "0", "off", "false", "no" }) |t| {
        var b: [96]u8 = undefined;
        try testing.expectEqual(path_off, (try ok(&.{try std.fmt.bufPrint(&b, "{s}PIPELINES_AT_LOAD={s}", .{ prefix, t })})).get(.PIPELINES_AT_LOAD));
    }
    try refusedWith(&.{prefix ++ "PIPELINES_AT_LOAD=disable"}, "PIPELINES_AT_LOAD");
    const p = try ok(&.{prefix ++ "PIPELINES_AT_LOAD=/tmp/pipes"});
    try testing.expectEqualStrings("/tmp/pipes", p.pathText());
    try testing.expectEqual(path_default, (try ok(&.{})).get(.PIPELINES_AT_LOAD));
}

test "mlx-free: settings: accel and loopcd are typed JSON; a string, a typo of JSON or a bad loopcd refuses" {
    defer testReset();
    try testing.expect((resolveModel("")).ok.accel);
    try testing.expect(!(resolveModel("{\"accel\":false}")).ok.accel);
    try testing.expect(!(resolveModel("{\"mtp\":false,\"accel\":false}")).ok.accel);
    try testing.expect((resolveModel("{\"mtp\":false}")).ok.accel);
    for ([_][]const u8{ "{\"accel\":\"false\"}", "{\"accel\":0}", "{\"accel\":false", "[1]", "{\"loopcd\":\"bogus\"}" }) |bad| {
        switch (resolveModel(bad)) {
            .ok => return error.TestUnexpectedResult,
            .refused => {},
        }
    }
    const lc = (resolveModel("{\"loopcd\":{\"mode\":\"adaptive\",\"omega\":0.75,\"ref_pass\":2}}")).ok.loopcd;
    try testing.expect(lc.mode == .adaptive and lc.omega == 0.75 and lc.ref_pass == 2);
}

test "mlx-free: settings: RELNAX_Q8 is a set, PV/GRID/PREP_Q8 only under modes that read them" {
    // Rows 54-56: non-numeric, remapped and masked values are refused.
    for ([_][]const u8{ "O", "off", "25", "26", "30", "33", "40", "55", "63", "256", "3 " }) |t| {
        var b: [64]u8 = undefined;
        try refusedWith(&.{try std.fmt.bufPrint(&b, "{s}RELNAX_Q8={s}", .{ prefix, t })}, "RELNAX_Q8");
    }
    try testing.expectEqual(@as(i32, 31), (try ok(&.{prefix ++ "RELNAX_Q8=31"})).get(.RELNAX_Q8));
    for ([_]i32{ 54, 62 }) |v| {
        var b: [64]u8 = undefined;
        try testing.expectEqual(v, (try ok(&.{try std.fmt.bufPrint(&b, "{s}RELNAX_Q8={d}", .{ prefix, v })})).get(.RELNAX_Q8));
    }
    // Row 58: PV=2 under plain modes, PV=1 under 15..24.
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=3", prefix ++ "RELNAX_PV=2" }, "RELNAX_Q8");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=16", prefix ++ "RELNAX_PV=bf16" }, "RELNAX_Q8");
    try testing.expectEqual(@as(i32, 2), (try ok(&.{ prefix ++ "RELNAX_Q8=6", prefix ++ "RELNAX_PV=q8" })).get(.RELNAX_PV));
    // Row 60: GRID under a plain mode has no reader; 0..15 valid under pre-Q modes, 16 refused.
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=3", prefix ++ "RELNAX_GRID=6" }, "grid");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=3", prefix ++ "RELNAX_GRID=7" }, "grid");
    try refusedWith(&.{ prefix ++ "RELNAX_GRID=16" }, "RELNAX_GRID");
    for ([_]i32{ 7, 8, 9, 10, 11, 12, 13, 14, 15 }) |gord| {
        var gb: [64]u8 = undefined;
        try testing.expectEqual(gord, (try ok(&.{ prefix ++ "RELNAX_Q8=62", try std.fmt.bufPrint(&gb, "{s}RELNAX_GRID={d}", .{ prefix, gord }) })).get(.RELNAX_GRID));
    }
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=3", prefix ++ "RELNAX_LONG_BQ=1" }, "RELNAX_LONG_BQ");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_LONG_BQ=3" }, "RELNAX_LONG_BQ");
    try testing.expectEqual(@as(i32, 0), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_LONG_BQ=64" })).get(.RELNAX_LONG_BQ));
    try testing.expectEqual(@as(i32, 1), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_LONG_BQ=128" })).get(.RELNAX_LONG_BQ));
    try testing.expectEqual(@as(i32, 2), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_LONG_BQ=long" })).get(.RELNAX_LONG_BQ));
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=31", prefix ++ "RELNAX_PV_SKIP=1" }, "RELNAX_PV_SKIP");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=22", prefix ++ "RELNAX_PV_SKIP=1" }, "RELNAX_PV_SKIP");
    try testing.expectEqual(@as(i32, 1), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_PV_SKIP=1" })).get(.RELNAX_PV_SKIP));
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=31", prefix ++ "RELNAX_PV_Q8_FAST=1" }, "RELNAX_PV_Q8_FAST");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_PV_Q8_FAST=4" }, "RELNAX_PV_Q8_FAST");
    try testing.expectEqual(@as(i32, 1), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_PV_Q8_FAST=global" })).get(.RELNAX_PV_Q8_FAST));
    try testing.expectEqual(@as(i32, 2), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_PV_Q8_FAST=all" })).get(.RELNAX_PV_Q8_FAST));
    try testing.expectEqual(@as(i32, 3), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_PV_Q8_FAST=long" })).get(.RELNAX_PV_Q8_FAST));
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_PV_Q8_FAST=1", prefix ++ "RELNAX_VCACHE=1" }, "RELNAX_VCACHE");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_KCACHE=1", prefix ++ "RELNAX_VCACHE=1" }, "RELNAX_VCACHE");
    try testing.expectEqual(@as(i32, 1), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_KCACHE=1", prefix ++ "RELNAX_PV_Q8_FAST=1", prefix ++ "RELNAX_VCACHE=1" })).get(.RELNAX_VCACHE));
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=31", prefix ++ "RELNAX_DT_PHASE2=1" }, "RELNAX_DT_PHASE2");
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=22", prefix ++ "RELNAX_DT_PHASE2=1" }, "RELNAX_DT_PHASE2");
    try testing.expectEqual(@as(i32, 1), (try ok(&.{ prefix ++ "RELNAX_Q8=62", prefix ++ "RELNAX_DT_PHASE2=1" })).get(.RELNAX_DT_PHASE2));
    // Row 83: PREP_Q8 under a mode without a pre-quantized Q.
    try refusedWith(&.{ prefix ++ "RELNAX_Q8=3", prefix ++ "PREP_Q8=2" }, "pre-quantized");
    // Row 59: RELNAX_OPT out of set.
    try refusedWith(&.{prefix ++ "RELNAX_OPT=3"}, "RELNAX_OPT");
}

test "mlx-free: settings: every lever's grammar refuses what it used to default, clamp or mask" {
    const bad = [_][]const u8{
        "RELSPLIT_OPT=7",           "SPLIT_KPS_SLIDE=100",    "SPLIT_KPS_GLOBAL=64",     "MOE_TILE=128",
        "MOE_GU_MODE=map2_64",      "MOE_GU_SWZ=x",           "MOE_DN_SWZ=-2",           "MOE_B64_V2=1",
        "MOE_B64_V2=2",             "MOE_GATHER_V2=4",        "MOE_SCRATCH_SCOPE=yes",   "PRECONV=on",
        "EVAL_EVERY=65",            "VERIFY_EVAL_EVERY=abc",  "VERIFY_EARLY_FLUSH=17",   "CMD_BUF_MB=0",
        "STEP_GROUP_SPLIT=no",      "WIDEN_NONCORE=13",       "SLIDE_SUB_CAP=1024",      "PREFILL_RING=yes",
        "STREAM_VEC4=on",           "STREAM_VEC4_MIN_S=0",    "VERIFY_STREAM_TG=abc",    "VERIFY_STREAM_TG=48",
        "PREP_TG=96",               "PREP_Q8=yes",            "GATE_NAX=6",              "GATE_NAX=yes",
        "COMMIT_FUSE=on",           "MOE_FEW_OPT=8",          "MOE_FEW_OPT=41",          "MOE_FEW_OPT=47",
        "MOE_FEW_FUSED_SUM=no",     "MOE_FEW_I8_8L=disable",  "TOPK_GROUP_V3=2",         "ROUTE_SORT=yes",
        "SUM_STILE=60",             "HEAD_RAW_GREEDY=none",   "DFLASH_BITS=6",           "DFLASH_SHARDS=64",
        "TREE_OPT=16",              "TREE_OPT=0x2",           "TREE_MAX_CHILDREN=12",    "TREE_MAX_CHILDREN=0",
        "PRE_DRAFT_FIRST=4",        "PRE_DRAFT=enable",       "FLUSH_COMMIT=4",          "FLUSH_DRAFT_MID=yes",
        "GATE_INLINE=2",            "SUM_CSTATE=disable",     "QKV_MULTI3=2",            "ASYNC_GREEDY_DRAFT=y",
        "GEMV_NSG2=yes",            "GEMV_NSG2=4",            "LM_HEAD_NARROW_MIN_M=33", "DFLASH_NARROW_MIN_M=x",
        "O_NARROW_MIN_M=-1",        "NARROW_MIN_M=33",        "ROUND_PROF=4",            "PROFILE=yes",
    };
    for (bad) |e| {
        var b: [96]u8 = undefined;
        const kv = splitEntry(e).?;
        try refusedWith(&.{try std.fmt.bufPrint(&b, "{s}{s}", .{ prefix, e })}, kv[0]);
    }
    const good = try ok(&.{
        prefix ++ "VERIFY_STREAM_TG=0", prefix ++ "TREE_MAX_CHILDREN=auto", prefix ++ "EVAL_EVERY=auto",
        prefix ++ "MOE_GU_SWZ=0",       prefix ++ "TREE_OPT=10",            prefix ++ "COMMIT_FUSE=all",
        prefix ++ "SLIDE_SUB_CAP=0",
    });
    try testing.expectEqual(@as(i32, 0), good.get(.VERIFY_STREAM_TG));
    try testing.expectEqual(@as(i32, -1), good.get(.TREE_MAX_CHILDREN));
    try testing.expectEqual(@as(i32, 10), good.get(.TREE_OPT));
    try testing.expectEqual(@as(i32, 2), good.get(.COMMIT_FUSE));
}

test "mlx-free: settings: couplings are refused when set, inert (and named) when a preset carries them" {
    try refusedWith(&.{prefix ++ "MOE_FEW_FUSED_SUM=1"}, "MOE_FEW_OPT");
    try refusedWith(&.{ prefix ++ "MOE_FEW_I8_8L=1" }, "MOE_FEW_OPT");
    try refusedWith(&.{prefix ++ "HEAD_RAW_GREEDY=1"}, "GREEDY_ACCEPT_2K");
    try refusedWith(&.{ prefix ++ "HEAD_RAW_GREEDY=1", prefix ++ "GREEDY_ACCEPT_2K=1" }, "LM_HEAD");
    try refusedWith(&.{ prefix ++ "GATE_NAX=0", prefix ++ "GATE_NAX_BF16=1" }, "GATE_NAX");
    try refusedWith(&.{prefix ++ "GATE_NO_BOTH=1"}, "GATE_IO_BF16");
    try refusedWith(&.{ prefix ++ "MOE_TILE=64", prefix ++ "MOE_GU_MODE=map0_64_sg4" }, "MOE_GU_MODE");
    try refusedWith(&.{prefix ++ "PRECONV=ready"}, "MOE");
    try refusedWith(&.{prefix ++ "MOE_SCRATCH_SCOPE=core"}, "MOE");
    try refusedWith(&.{prefix ++ "WIDEN_NONCORE=7"}, "MOE");
    try refusedWith(&.{prefix ++ "PRE_DRAFT_FIRST=3"}, "PRE_DRAFT");
    try refusedWith(&.{prefix ++ "PRE_DRAFT_TREE=1"}, "PRE_DRAFT");
    try refusedWith(&.{ prefix ++ "DFLASH=cached", prefix ++ "DFLASH_BITS=4" }, "DFLASH_BITS");
    try refusedWith(&.{ prefix ++ "DFLASH=cached", prefix ++ "DFLASH_BITS=8" }, "DFLASH_BITS");
    try refusedWith(&.{ prefix ++ "FLUSH_DRAFT_MID=1", prefix ++ "PROFILE=1" }, "PROFILE");
    // The int8 preset with one explicit value: the preset's values that need what it turns off go inert, by name.
    const t = try ok(&.{ prefix ++ "PRESET=int8", prefix ++ "MOE_FEW_OPT=0" });
    try testing.expectEqual(@as(i32, 0), t.get(.MOE_FEW_OPT));
    try testing.expect(t.inert[@intFromEnum(Id.MOE_FEW_I8_8L)] != null);
    // MOE_FEW_FUSED_SUM is off in the preset, so the rule has nothing to turn off there.
    try testing.expect(t.inert[@intFromEnum(Id.MOE_FEW_FUSED_SUM)] == null);
    // A dense drafter on the int8 preset (DFLASH_BITS=0): the preset carries no DFLASH line, so nothing goes inert.
    const b = try ok(&.{ prefix ++ "PRESET=int8", prefix ++ "DFLASH_BITS=0" });
    try testing.expectEqual(@as(i32, 0), b.get(.DFLASH_BITS));
    for (b.inert) |why| try testing.expect(why == null);
    try testing.expect(b.get(.DFLASH) == mode_off);
    // A user turning the experts off on the int8 preset: the expert levers the preset set go inert, by name.
    const x = try ok(&.{ prefix ++ "PRESET=int8", prefix ++ "MOE=off" });
    for ([_]Id{ .PRECONV, .WIDEN_NONCORE }) |id| try testing.expect(x.inert[@intFromEnum(id)] != null);
}

test "mlx-free: settings: the concurrent step MoE is refused in the exact preset and taken in the int8 preset" {
    try refusedWith(&.{prefix ++ "MOE_CONC_NAX=1"}, "MOE_CONC_NAX");
    try refusedWith(&.{ prefix ++ "PRESET=exact", prefix ++ "MOE_CONC_I8=2" }, "MOE_CONC_I8");
    const i = try ok(&.{ prefix ++ "PRESET=int8", prefix ++ "MOE_CONC_NAX=1", prefix ++ "MOE_CONC_I8=4" });
    try testing.expectEqual(@as(i32, 1), i.get(.MOE_CONC_NAX));
    try testing.expectEqual(@as(i32, 4), i.get(.MOE_CONC_I8));
    // The other lossy rows whose numerics depend on how many requests run.
    try refusedWith(&.{prefix ++ "DFLASH_BATCH=1"}, "DFLASH_BATCH");
    try refusedWith(&.{ prefix ++ "PRESET=exact", prefix ++ "STEP_GATE_NO_BOTH=32" }, "STEP_GATE_NO_BOTH");
    const j = try ok(&.{ prefix ++ "PRESET=int8", prefix ++ "DFLASH_BATCH=1", prefix ++ "STEP_GATE_NO_BOTH=48" });
    try testing.expectEqual(@as(i32, 1), j.get(.DFLASH_BATCH));
    try testing.expectEqual(@as(i32, 48), j.get(.STEP_GATE_NO_BOTH));
    // An order-class concurrency row is not refused in the exact preset (it may enter it by A/B).
    _ = try ok(&.{prefix ++ "SPLIT_KPS_GLOBAL_CONC=2048"});
}

test "mlx-free: settings: an undeclared name under the prefix, an empty value and a preset typo are refused" {
    try refusedWith(&.{prefix ++ "SUMSTILE=61"}, "not a setting");
    try refusedWith(&.{prefix ++ "TRUNK="}, "empty");
    try refusedWith(&.{prefix ++ "PRESET=fast"}, "PRESET");
    // Host-owned and fixture names are never the registry's.
    _ = try ok(&.{ "MLX_ENABLE_TF32=1", "MLX_SERVE_ANYTHING=1", "INKLING2_PACK=/x", "INKLING2_DFLASH2_DIR=/y", "INKLING2_PACK_OUT=/w", "QWEN4_TEST_MODEL=/z" });
}

test "mlx-free: settings: the load line names what served, what is inert and each per-call gate; a set value that does not serve refuses" {
    var buf: [8192]u8 = undefined;
    const s = try ok(&.{prefix ++ "PRESET=int8"});
    const served = [_]Served{
        .{ .id = .TRUNK, .v = mode_cached, .note = "native" },
        .{ .id = .DFLASH, .v = mode_off },
        .{ .id = .LM_HEAD, .v = mode_off, .why = "the pack has no DFlash2 drafter" },
    };
    const r = compare(&s, &served, .{ .drafter = true }, &buf);
    try testing.expect(r.refused == null);
    for ([_][]const u8{ "preset=int8", "TRUNK=cached(native)", "LM_HEAD=off[asked cached", "DFLASH=off", "PREFILL_RING=1(when prompt rows>=2048", "SLIDE_SUB_CAP=3072(when prompt rows>=2048 ring)", "MOE_FEW_OPT=42(when rows<=64 few)" }) |want| {
        if (std.mem.indexOf(u8, r.line, want) == null) {
            std.debug.print("line '{s}' lacks '{s}'\n", .{ r.line, want });
            return error.TestUnexpectedResult;
        }
    }
    // The int8 preset carries no DFLASH line (its drafter is DFLASH_BITS=4), so DFLASH prints served, not inert.
    try testing.expect(std.mem.indexOf(u8, r.line, "DFLASH=off[inert") == null);
    // The same mismatch on an explicit value refuses.
    const e = try ok(&.{prefix ++ "LM_HEAD=cached"});
    try testing.expect(compare(&e, &served, .{ .drafter = true }, &buf).refused != null);
    // The host's accel decline prints even on an explicit value.
    const dec = [_]Served{.{ .id = .LM_HEAD, .v = mode_off, .why = "accel:false", .declined = true }};
    try testing.expect(compare(&e, &dec, .{}, &buf).refused == null);
    // A per-call lever that can never serve on this load refuses when set (no drafter for a verify-only lever).
    const pd = try ok(&.{prefix ++ "PRE_DRAFT=1"});
    try testing.expect(compare(&pd, &.{}, .{ .drafter = false }, &buf).refused != null);
    try testing.expect(compare(&pd, &.{}, .{ .drafter = true }, &buf).refused == null);
    try testing.expect(compare(&pd, &.{}, .{ .drafter = true, .served_context = 1024 }, &buf).refused == null);
    // PREFILL_RING=1 set with a served context under its 2048 rows can never serve: refused.
    const ring = try ok(&.{prefix ++ "PREFILL_RING=1"});
    try testing.expect(compare(&ring, &.{}, .{ .drafter = true, .served_context = 1024 }, &buf).refused != null);
}

/// Inkling 2 Mini's load facts on an M5 with the DFlash2 drafter: the int8 preset's (`int8`) or the exact one's.
fn miniFacts(int8: bool) LoadFacts {
    return .{ .known = true, .drafter = true, .nax = true, .hidden = 2304, .inter = 1152, .top_k = 8, .trunk_cached = int8, .head_native = int8, .dflash_cached = false, .int8_gemv = int8 };
}

test "mlx-free: settings: a value whose static gate fails is refused when set, inert from a preset, and off the class lists" {
    var buf: [8192]u8 = undefined;
    // NORM_ROT without the native int8 trunk has no path (map A): refused when set, by its predicate.
    const nr = try ok(&.{prefix ++ "NORM_ROT=1"});
    const r = compare(&nr, &.{}, miniFacts(false), &buf);
    try testing.expect(r.refused != null and std.mem.indexOf(u8, r.refused.?, "trunk_cached") != null);
    try testing.expect(compare(&nr, &.{}, miniFacts(true), &buf).refused == null);
    // The pre-draft's split flush is read only with PRE_DRAFT_FIRST=0: set beside another first mode it is refused.
    try testing.expect(compare(&(try ok(&.{ prefix ++ "PRE_DRAFT=1", prefix ++ "PRE_DRAFT_FIRST=3", prefix ++ "PRE_DRAFT_SPLIT_FLUSH=1" })), &.{}, miniFacts(true), &buf).refused != null);
    try testing.expect(compare(&(try ok(&.{ prefix ++ "PRE_DRAFT=1", prefix ++ "PRE_DRAFT_SPLIT_FLUSH=1" })), &.{}, miniFacts(true), &buf).refused == null);
    // Thresholds with no path are refused by rule (map A).
    try refusedWith(&.{prefix ++ "DFLASH_NARROW_MIN_M=9"}, "DFLASH");
    try refusedWith(&.{prefix ++ "O_NARROW_MIN_M=9"}, "TRUNK");
    try refusedWith(&.{prefix ++ "QKV_MULTI3=1"}, "NORM_ROT");
    // TurboNAX's M-variant RF GEMV block (B6) is on the int8 line's order list, not the exact line's.
    const int8 = try ok(&.{prefix ++ "PRESET=int8"});
    const il = compare(&int8, &.{}, miniFacts(true), &buf).line;
    try testing.expect(std.mem.indexOf(u8, il[std.mem.indexOf(u8, il, " order:").?..], "GEMV_M_BLOCK=1") != null);
    const exact = try ok(&.{});
    const el = compare(&exact, &.{}, miniFacts(false), &buf).line;
    try testing.expect(std.mem.indexOf(u8, el, "GEMV_M_BLOCK") == null);
    try testing.expect(std.mem.indexOf(u8, el, " claim=order-class vs builtin ") != null);
    // The claim names how many kernels are the plugin's own sources, never "precision-exact": nothing audits them.
    var kf = miniFacts(false);
    kf.kernels_plugin = 96;
    kf.kernels_all = 123;
    const kl = compare(&exact, &.{}, kf, &buf).line;
    try testing.expect(std.mem.indexOf(u8, kl, "(96 of 123 kernels are the plugin's sources, not the builtin's; not audited)") != null);
    try testing.expect(std.mem.indexOf(u8, kl, "precision-exact") == null);
    // LoopCD changes the logits: the claim is lossy even on the exact preset.
    var lf = miniFacts(false);
    lf.loopcd = true;
    try testing.expect(std.mem.indexOf(u8, compare(&exact, &.{}, lf, &buf).line, " claim=lossy") != null);
}

/// Whether row `id` accepts the value `v`.
fn accepts(id: Id, v: i32) bool {
    const r = row(id);
    return switch (r.kind) {
        .bool => v == 0 or v == 1,
        .choice => for (r.spell) |sp| {
            if (sp.v == v) break true;
        } else false,
        .int => intOk(r, v) or for (r.spell) |sp| {
            if (sp.v == v) break true;
        } else false,
        .bits => v >= 0 and v <= r.hi,
        .path => false,
    };
}

/// A value of lever `id` that asks for its path: its default when that requests, else the first accepted other one.
fn requesting(id: Id) i32 {
    const r = row(id);
    const pc = r.per_call.?;
    if (r.default != pc.idle) return r.default;
    for ([_]i32{ 1, 42, 2, 3, 5, 64, 512, 2048, 3072, 15, 31 }) |x| if (x != pc.idle and accepts(id, x)) return x;
    return r.default;
}

/// A forward's record on which lever `id`'s declared gate opens (each dynamic predicate made true).
fn openFwd(comptime id: Id) Fwd {
    const pc = rows[@intFromEnum(id)].per_call.?;
    var f: Fwd = .{ .phase = if (pc.phase == .any) .prompt else pc.phase, .rows = @max(pc.min_rows, 1), .keys = @max(pc.min_keys, 1), .n_slots = @max(pc.min_slots, 1) };
    if (pc.max_rows > 0 and pc.min_rows == 0) f.rows = @min(pc.max_rows, 2);
    for (pc.preds) |p| switch (p) {
        .few => f.rows = @max(f.rows, 2),
        .verify => f.verify = true,
        .sliding => f.sliding = true,
        .global => f.global = true,
        .rf_banks => f.rf_banks = true,
        .ring => f.ring = true,
        .rows_min_s => f.rows = @max(f.rows, @as(u32, @intCast(rows[@intFromEnum(Id.STREAM_VEC4_MIN_S)].default))),
        .conc_min_s => f.rows = @max(f.rows, @as(u32, @intCast(rows[@intFromEnum(Id.MOE_CONC_MIN_S)].default))),
        .min_pairs => |x| f.rows = @max(f.rows, x),
        .on => |x| markTaken(&f, @intFromEnum(x)),
        .wide_or => |x| markTaken(&f, @intFromEnum(x)),
        .strided_prep => markTaken(&f, @intFromEnum(Id.PREP_STRIDED)),
        else => {},
    };
    if (pc.max_rows > 0) f.rows = @min(f.rows, pc.max_rows);
    return f;
}

test "mlx-free: settings: every lever's gate opens on facts its declaration names and closes past each bound" {
    @setEvalBranchQuota(400_000);
    const scope = testScope();
    defer scope.end();
    var rec: Record = .{};
    try testing.expect(install(&(try ok(&.{})), miniFacts(true), &rec) == null);
    defer uninstall();
    live_facts.known = false;
    inline for (rows) |r| {
        if (r.use == .lever) try checkLeverGate(r.id, &rec);
    }
}

fn checkLeverGate(comptime id: Id, rec: *const Record) !void {
    const pc = comptime rows[@intFromEnum(id)].per_call.?;
    const i = @intFromEnum(id);
    live.v[i] = requesting(id);
    defer live.v[i] = rows[i].default;
    var f = openFwd(id);
    const prev = enter(&f);
    defer leave(prev);
    if (take(id) == null) {
        std.debug.print("{s}: the gate did not open on its own facts\n", .{@tagName(id)});
        return error.TestUnexpectedResult;
    }
    try testing.expect(rec.eligible[i][phaseIndex(&f)] == 1);
    if (pc.phase != .any) {
        var g = f;
        g.phase = if (pc.phase == .prompt) .step else .prompt;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    if (pc.max_rows > 0 and !(f.phase == .step and pc.step_max_rows > 0)) {
        var g = f;
        g.rows = pc.max_rows + 1;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    if (pc.step_max_rows > 0 and f.phase == .step) {
        var g = f;
        g.rows = pc.step_max_rows + 1;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    if (pc.max_slots > 0) {
        var g = f;
        g.n_slots = pc.max_slots + 1;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    if (pc.min_slots > 1) {
        var g = f;
        g.n_slots = pc.min_slots - 1;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    if (pc.min_rows > 1) {
        var g = f;
        g.rows = pc.min_rows - 1;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    if (pc.greedy_only) {
        var g = f;
        g.sampled = true;
        const p2 = enter(&g);
        defer leave(p2);
        try testing.expect(take(id) == null);
    }
    live.v[i] = pc.idle;
    try testing.expect(take(id) == null);
}

test "mlx-free: settings: gates are the code's: few-row MoE levers on prompt tails, the verify stream TG on prompts, none past their rows" {
    defer testReset();
    const scope = testScope();
    defer scope.end();
    testSet(.PRESET, "int8");
    var rec: Record = .{};
    try testing.expect(install(&live, miniFacts(true), &rec) == null);
    defer uninstall();
    // A 4-row last prompt chunk takes the few-row tiles (map B3: the line now says rows<=64 few, any phase).
    var tail: Fwd = .{ .phase = .prompt, .rows = 4 };
    var prev = enter(&tail);
    try testing.expect(take(.MOE_FEW_OPT) != null);
    try testing.expect(take(.VERIFY_STREAM_TG) != null);
    try testing.expect(take(.GATE_NAX) == null);
    leave(prev);
    // A grouped verify past 64 rows takes the wide stream levers, never the few-row ones.
    var wide: Fwd = .{ .phase = .step, .rows = 88, .verify = true };
    prev = enter(&wide);
    try testing.expect(take(.MOE_FEW_OPT) == null);
    try testing.expect(take(.BLK_BF16) != null);
    try testing.expect(take(.SUM_CSTATE) == null);
    try testing.expect(take(.GATE_NAX) == null);
    leave(prev);
    // Split keys: a sliding layer's lever on a global layer is closed.
    var glob: Fwd = .{ .phase = .step, .rows = 1, .keys = 8192, .global = true };
    prev = enter(&glob);
    try testing.expect(take(.SPLIT_KPS_GLOBAL) != null);
    try testing.expect(take(.SPLIT_KPS_SLIDE) == null);
    leave(prev);
    // A narrowed record for a sub-chunk keeps the forward's taken rows.
    var big: Fwd = .{ .phase = .prompt, .rows = 4096, .ring = true };
    prev = enter(&big);
    try testing.expect(take(.SLIDE_SUB_CAP) != null);
    var sub = narrow(.{ .rows = 3072 });
    const p2 = enter(&sub);
    try testing.expect(takenIn(&sub, @intFromEnum(Id.SLIDE_SUB_CAP)));
    leave(p2);
    leave(prev);
}

test "mlx-free: settings: narrowed record taken rows do not leak to sibling scopes" {
    defer testReset();
    const scope = testScope();
    defer scope.end();
    testSet(.PRESET, "int8");
    var rec: Record = .{};
    try testing.expect(install(&live, miniFacts(true), &rec) == null);
    defer uninstall();

    var outer: Fwd = .{ .phase = .step, .rows = 8 };
    const p0 = enter(&outer);
    defer leave(p0);

    // Global layer takes both RELSPLIT_OPT and SPLIT_KPS_GLOBAL; launch serves both.
    var glob = narrow(.{ .global = true, .keys = 8192 });
    const pg = enter(&glob);
    try testing.expect(take(.RELSPLIT_OPT) != null);
    try testing.expect(take(.SPLIT_KPS_GLOBAL) != null);
    launched(&.{ .RELSPLIT_OPT, .SPLIT_KPS_GLOBAL, .SPLIT_KPS_SLIDE }, &.{});
    leave(pg);

    // Global's taken row must not leak back onto the outer forward or into a sibling sliding layer.
    try testing.expect(!takenIn(&outer, @intFromEnum(Id.SPLIT_KPS_GLOBAL)));

    var slide = narrow(.{ .sliding = true, .keys = 4096 });
    const ps = enter(&slide);
    try testing.expect(take(.RELSPLIT_OPT) != null);
    try testing.expect(take(.SPLIT_KPS_GLOBAL) == null);
    launched(&.{ .RELSPLIT_OPT, .SPLIT_KPS_GLOBAL, .SPLIT_KPS_SLIDE }, &.{});
    leave(ps);

    try testing.expectEqual(@as(u64, 1), rec.served[@intFromEnum(Id.SPLIT_KPS_GLOBAL)][1]);
    try testing.expectEqual(@as(u64, 2), rec.served[@intFromEnum(Id.RELSPLIT_OPT)][1]);
    try testing.expect(siteBug(&rec) == null);
}

test "mlx-free: settings: the record names a lever eligible and never served, a refusal and its reason, and launches serve their owners" {
    defer testReset();
    const scope = testScope();
    defer scope.end();
    testSet(.PRESET, "int8");
    var rec: Record = .{};
    try testing.expect(install(&live, miniFacts(true), &rec) == null);
    defer uninstall();
    var f: Fwd = .{ .phase = .prompt, .rows = 4096 };
    const prev = enter(&f);
    defer leave(prev);
    // Eligible and never served: a site bug, by name.
    _ = take(.BLK_BF16).?;
    try testing.expectEqual(@as(?Id, .BLK_BF16), siteBug(&rec));
    // A launch it owns serves it.
    launched(&.{ .BLK_BF16, .FUSED }, &.{});
    try testing.expect(siteBug(&rec) == null);
    try testing.expectEqual(@as(u64, 1), rec.served[@intFromEnum(Id.BLK_BF16)][0]);
    // A refusal is recorded with its reason, once a reason.
    const lv = take(.GATE_INLINE).?;
    lv.refused("the fused o projection does not serve");
    lv.refused("the fused o projection does not serve");
    try testing.expectEqual(@as(u64, 2), rec.refused[@intFromEnum(Id.GATE_INLINE)][0]);
    try testing.expect(rec.reasons[@intFromEnum(Id.GATE_INLINE)][1] == 0);
    var lb: [16384]u8 = undefined;
    const line = unloadLine(&rec, &lb);
    for ([_][]const u8{ "BLK_BF16=1 served(prompt 1, step 0)", "GATE_INLINE=1 refused[the fused o projection does not serve x2]", "GREEDY_ACCEPT_2K=1 never-eligible" }) |want| {
        if (std.mem.indexOf(u8, line, want) == null) {
            std.debug.print("unload line '{s}' lacks '{s}'\n", .{ line, want });
            return error.TestUnexpectedResult;
        }
    }
}

test "mlx-free: settings: a second concurrent load is refused, even with equal settings; tests resolve their overrides" {
    const scope = testScope();
    defer scope.end();
    const a = try ok(&.{});
    var ra: Record = .{};
    var rb: Record = .{};
    {
        try testing.expect(install(&a, .{}, &ra) == null);
        defer uninstall();
        try testing.expect(install(&a, .{}, &rb) != null);
    }
    {
        try testing.expect(install(&a, .{}, &rb) == null);
        defer uninstall();
    }
    testInt(.PREP_TG, 64);
    try testing.expectEqual(@as(i32, 64), fixed(.PREP_TG));
    testSet(.PREP_TG, null);
    try testing.expectEqual(@as(i32, 128), fixed(.PREP_TG));
}

test "mlx-free: settings: every row has a precision class, and the coordinator's precision-down rows are lossy" {
    var count = [_]u32{ 0, 0, 0, 0 };
    for (class_of) |c| count[@intFromEnum(c.class)] += 1;
    try testing.expectEqual(@as(u32, n), count[0] + count[1] + count[2] + count[3]);
    for ([_]Id{ .TRUNK, .LM_HEAD, .VISION, .DFLASH, .MOE, .WIDEN_NONCORE, .MOE_SCRATCH_SCOPE, .RELNAX_Q8, .DFLASH_BITS, .BLK_BF16, .GATE_IO_BF16, .GATE_NAX_BF16, .ROUTER_BF16, .GATE_FP16 }) |id|
        try testing.expectEqual(Precision.lossy, class_of[@intFromEnum(id)].class);
    // Every default is plain except the order-class kernels the exact path runs by design.
    for (rows) |r| if (classAt(r.id, r.default)) |c| try testing.expectEqual(Precision.order, c);
    try testing.expect(classAt(.DFLASH_BITS, 8) == null and classAt(.DFLASH_BITS, 4).? == .lossy);
}

test "mlx-free: settings: no preset serves a value that does not repeat bit for bit" {
    // Exact and order rows must repeat run to run; a float atomic accumulation is `nondeterministic`, which no preset
    // may use (the kernel enumeration holds each float-atomic kernel's owners to that class).
    for ([_][]const []const u8{ &.{}, &.{prefix ++ "PRESET=int8"} }) |env| {
        const s = try ok(env);
        for (rows, 0..) |r, i| {
            if (classAt(r.id, s.v[i]) != .nondeterministic) continue;
            var b1: [24]u8 = undefined;
            std.debug.print("preset {s} serves {s}={s}, which is nondeterministic: {s}\n", .{ @tagName(s.preset()), names[i], s.text(r.id, &b1), class_of[i].why });
            return error.TestUnexpectedResult;
        }
    }
}

test "mlx-free: settings: the app's options come from the table" {
    for (option_rows) |o| {
        try testing.expect(std.mem.startsWith(u8, o.name, prefix));
        try testing.expect(o.help.len > 0);
    }
    try testing.expect(option_rows.len >= 9);
}

// ── the warm key ──

/// Whether row `i` chooses a kernel or an arithmetic path, so a load's warm-up must run again when it changes: every
/// row of class order, lossy or nondeterministic, and every exact-class lever (it picks a kernel); never a path row,
/// the preset name (its lines are the values it sets), or an exact fixed, load or plan row (scheduling, diagnostics,
/// timing lines).
pub fn warmKeyed(i: usize) bool {
    const r = rows[i];
    if (r.id == .PRESET or r.kind == .path) return false;
    if (class_of[i].class != .exact) return true;
    return r.use == .lever;
}

/// The host's warm key for a load with settings `s` (`ModelTable.warm_key`): 0 when every keyed row holds its
/// default (the warm-up the default composition owes), else a hash of the keyed rows that differ, by name and value.
pub fn warmKey(s: *const Settings) u64 {
    var h = std.hash.Wyhash.init(0x696e6b6c696e6732);
    var any = false;
    for (rows, 0..) |r, i| {
        if (!warmKeyed(i) or s.v[i] == r.default) continue;
        any = true;
        h.update(names[i]);
        h.update(std.mem.asBytes(&s.v[i]));
    }
    if (!any) return 0;
    const k = h.final();
    return if (k == 0) 1 else k;
}

test "mlx-free: settings: the warm key is 0 at the defaults and moves only with rows that pick a kernel or path" {
    var s: Settings = .{};
    try testing.expectEqual(@as(u64, 0), warmKey(&s));
    // Diagnostics and scheduling-only rows do not move it.
    s.v[@intFromEnum(Id.PROFILE)] = 1;
    s.v[@intFromEnum(Id.ROUND_PROF)] = 2;
    try testing.expectEqual(@as(u64, 0), warmKey(&s));
    // A lever does, and two values of it give two keys.
    s.v[@intFromEnum(Id.RELSPLIT_OPT)] = 1;
    const k1 = warmKey(&s);
    try testing.expect(k1 != 0);
    s.v[@intFromEnum(Id.RELSPLIT_OPT)] = 2;
    try testing.expect(warmKey(&s) != 0 and warmKey(&s) != k1);
    // The int8 preset's resolved values key a load apart from the defaults.
    const r = resolve(&.{prefix ++ "PRESET=int8"});
    switch (r) {
        .ok => |p| try testing.expect(warmKey(&p) != 0),
        .refused => |why| {
            std.debug.print("{s}\n", .{why});
            return error.TestUnexpectedResult;
        },
    }
}
