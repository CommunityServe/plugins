//! What a load builds and serves, decided once from the parse's settings, the pack's expert-bank formats and the
//! load's facts: the one decider the bill (`engine.residentBytes`) and the load (`engine.loadModel`) both call. The plan
//! lists every conversion and every byte before the load: one `LayerBuild` per layer, the prompt-chunk scratch policy
//! (`Scratch`), the copies the load makes and the bytes of each. The bill sums the list; the load builds the list and
//! refuses a bank whose format differs from it; every build after the load checks its bytes against its item
//! (`admit`). MLX-free: the facts come in as values.

const std = @import("std");
const config = @import("../../config.zig");
const registry = config.registry;
const Config = config.Config;
const Hint8Mode = config.Hint8Mode;
const pad64 = @import("../hint8_types.zig").pad64;

/// What a load knows about where it runs. The bill sees the device and the host's decline, not the stream, so it
/// assumes a GPU stream: a CPU load bills a plan it does not build (an over-bill, never an under-bill).
pub const Facts = struct {
    /// The device has NAX (the M5 matrix units).
    nax: bool = true,
    gpu: bool = true,
    /// The host's `"accel"` (`registry.Model.accel`): false = it declined the accelerators (they do not fit).
    accel: bool = true,
    /// A Metal build with the step kernels' device generation (Apple9+): only then does a drafter load.
    drafts: bool = true,
    darwin: bool = true,
};

/// Exclusive load-time trunk weight owner (`none`, legacy `pf_int8`, or `hint8_trunk` cached RF).
pub const TrunkOwner = enum { none, pf_int8, hint8_cached };

/// The int8 accelerator's plan (`pf_int8`): an exclusive trunk owner and/or expert int8 copies; nothing when off or
/// inert.
pub const Plan = struct {
    level: u32 = 0,
    trunk: TrunkOwner = .none,
    experts: bool = false,
    inert: ?[]const u8 = null,

    /// The plan of the settings `s` (TRUNK, MOE and the legacy PF_INT8 level; `registry.rules` keep them consistent)
    /// on `f`.
    pub fn forSettings(s: *const registry.Settings, f: Facts) Plan {
        const lv: u32 = s.u(.PF_INT8);
        const want_trunk: TrunkOwner = switch (s.mode(.TRUNK)) {
            .cached => .hint8_cached,
            .pf1 => .pf_int8,
            .off, .otf, .otf_rf => .none,
        };
        const want_experts = s.get(.MOE) == 1 or lv == 2;
        const eff_lv: u32 = if (lv != 0) lv else if (want_experts) 2 else if (want_trunk == .pf_int8) 1 else 0;
        if (want_trunk == .none and !want_experts) return .{};
        const why: ?[]const u8 = if (!f.accel)
            "the host declined the accelerators (\"accel\":false: they do not fit)"
        else if (!f.nax)
            "it needs NAX (the M5 matrix units)"
        else if (!f.gpu)
            "it needs a GPU stream"
        else
            null;
        if (why != null) return .{ .level = eff_lv, .inert = why };
        return .{ .level = eff_lv, .trunk = want_trunk, .experts = want_experts };
    }
};

/// The LM head as a load serves it.
pub const Head = enum {
    /// The checkpoint's dense head.
    dense,
    /// A single int8 RF copy made at load, the dense head freed (a DFlash2 drafter reads it).
    native_rf,
    /// The dense head plus an int8 RF copy built on its first use (`hint8_trunk.projectLinear`, cached).
    lazy_rf,
    /// The dense head, quantized at each use (otf / otf_rf).
    per_use,
};

/// The drafter a load serves: DFlash2 from `drafter/`, the bundled mtp head, or none.
pub const Drafter = enum { none, dflash2, bundled };

// ── the pack's expert banks ──

/// How a bank's weights are stored, as the load reads them.
pub const Mode = enum { dense, nvfp4, mxfp4, mxfp8, affine, other };

/// A bank's storage: its mode, bits a weight, its scale group, and whether it carries biases.
pub const BankFacts = struct {
    mode: Mode = .other,
    bits: u32 = 0,
    group: u32 = 0,
    biased: bool = false,
};

/// What a bank's (or a layer's two banks') format means for the load. `wide`: unquantized or 8 bits and more, so the
/// native experts convert it to int8 RF in place. `nvfp4`: 4-bit NVFP4 of group 16 with no biases, which WIDEN_NONCORE
/// widens and the prompt-chunk scratch converts. `narrow`: another format below 8 bits (widened, no scratch).
/// `unknown`: not read (a stub parse, a pack with no safetensors headers): priced at the most it can cost.
/// `rf_pack`: a `hint8-rf` pack's int8 RF bank (I8 codes, F32 row scales), read as it is.
pub const BankClass = enum { unknown, wide, nvfp4, narrow, rf_pack };

/// The one rule that decides a bank's class: the parse (from the safetensors headers) and the load (from the bank it
/// read) both call it.
pub fn bankClass(b: BankFacts) BankClass {
    if (b.mode == .dense or b.bits >= 8) return .wide;
    if (b.mode == .nvfp4 and b.bits == 4 and b.group == 16 and !b.biased) return .nvfp4;
    return .narrow;
}

/// A layer's class from its two banks: `wide` when both are, `nvfp4` when both are, else `narrow`.
pub fn layerClass(gate_up: BankClass, down: BankClass) BankClass {
    if (gate_up == .unknown or down == .unknown) return .unknown;
    // A layer whose two banks are not both a pack's int8 RF ones is not served half from the pack: the load refuses it.
    if (gate_up == .rf_pack or down == .rf_pack) return if (gate_up == down) .rf_pack else .unknown;
    if (gate_up == .wide and down == .wide) return .wide;
    if (gate_up == .nvfp4 and down == .nvfp4) return .nvfp4;
    return .narrow;
}

/// The packed float mode a (bits, group) pair names with byte scales, as `engine.At.bank` reads it.
fn fpMode(bits: u32, group: u32) Mode {
    if (bits == 4 and group == 16) return .nvfp4;
    if (bits == 4 and group == 32) return .mxfp4;
    if (bits == 8 and group == 32) return .mxfp8;
    return .other;
}

/// A bank's storage from its safetensors shapes, read as `engine.At.bank` reads the tensors: `w_cols` the weight's
/// last dimension in 32-bit words (0 = no weight), `s_cols` the scales' last dimension (0 = no scales), `s_bytes` =
/// the scales are one byte each (the packed float formats), `biased` = biases ship, `in_dim` the bank's input width.
pub fn bankFromGeometry(w_cols: u64, s_cols: u64, s_bytes: bool, biased: bool, in_dim: u32) BankFacts {
    if (s_cols == 0) return .{ .mode = .dense, .bits = 16 };
    if (in_dim == 0 or w_cols == 0) return .{};
    const bits: u32 = @intCast((w_cols * 32) / in_dim);
    const group: u32 = @intCast(in_dim / s_cols);
    if (s_bytes and !biased) return .{ .mode = fpMode(bits, group), .bits = bits, .group = group };
    return .{ .mode = .affine, .bits = bits, .group = group, .biased = biased };
}

/// One layer's expert banks as the parse read them.
pub const LayerBanks = struct {
    gate_up: BankClass = .unknown,
    down: BankClass = .unknown,
    /// The bytes of both banks' weights, scales and biases in the pack (0 = unknown).
    packed_bytes: u64 = 0,
    /// The layer's relative projection `[rows, cols]` in the pack and its dtype's bytes (0 = unknown).
    rel_rows: u64 = 0,
    rel_cols: u64 = 0,
    rel_dt: u64 = 0,
};

// ── what each layer builds ──

/// A layer's routed experts as the load builds them: the pack's banks kept, a 4-bit layer widened to int8 RF
/// (WIDEN_NONCORE), an 8-bit or unquantized one converted to int8 RF in place, or a `hint8-rf` pack's int8 RF banks
/// read as they are (`pack_rf`: no copy, no transient).
pub const ExpertBuild = enum { kept, widened, converted, pack_rf };

/// The one rule that decides a layer's experts: the plan calls it on the parse's classes, and the load on the banks it
/// read when the parse could not read them. `widened_before` = the non-core layers widened before this one.
pub fn expertBuild(native_moe: bool, is_core: bool, class: BankClass, widened_before: u32, widen_max: u32) ExpertBuild {
    if (class == .rf_pack) return .pack_rf;
    if (!native_moe) return .kept;
    if (class == .wide) return .converted;
    if (!is_core and widened_before < widen_max) return .widened;
    return .kept;
}

pub const LayerBuild = struct {
    /// The format the plan expects (`unknown`: the load decides by `expertBuild` on the banks it reads).
    class: BankClass = .unknown,
    experts: ExpertBuild = .kept,
    /// The trunk's projections as one int8 RF copy (the packed weights freed).
    trunk_rf: bool = false,
    /// A looped core layer (its scratch is the core item).
    looped: bool = false,
    /// The layer's packed NVFP4 banks feed a prompt-chunk scratch.
    scratch: bool = false,
    /// The experts' int8 RF copy, both banks.
    rf_bytes: u64 = 0,
    /// The pack's bank bytes (0 = unknown).
    packed_bytes: u64 = 0,

    /// The bytes a converted layer adds past the pack's banks it replaces (never below 0); an unknown pack is priced at
    /// the whole copy.
    pub fn netBytes(b: LayerBuild) u64 {
        if (b.experts == .kept or b.experts == .pack_rf) return 0;
        return b.rf_bytes -| b.packed_bytes;
    }

    /// The bytes held while the layer converts: its packed banks beside their int8 copy (an unknown pack: the copy
    /// and a sixteenth, which bounds MXFP8's block scales).
    pub fn convertPeak(b: LayerBuild) u64 {
        if (b.experts == .kept or b.experts == .pack_rf) return 0;
        return if (b.packed_bytes > 0) b.packed_bytes else b.rf_bytes + b.rf_bytes / 16;
    }
};

// ── the prompt-chunk expert scratch ──

/// MOE_SCRATCH_SCOPE's values (`registry.rows`).
pub const ScratchScope = enum(u8) { off, core, chunk, all };
/// PRECONV's values: when the core scratch is converted.
pub const Preconv = enum(u8) { off = 0, upfront = 1, staggered = 2, cadence = 3, load = 4, ready = 5 };

/// How long a scratch layer lives: one call (built and freed in the visit), one prompt chunk, until the next step
/// forward, or resident (built at load or ready and kept).
pub const Lifetime = enum { none, per_call, per_chunk, until_step, resident };

/// The prompt-chunk int8 expert scratch: which layers have one, the rows each takes it from, when it is built, how long
/// it lives and its bytes. The one owner of the policy: the forward, the load, `loadReady`, `experts_i8.takesRfScratch`
/// and `experts_i8.precompileRfConvert` read it.
pub const Scratch = struct {
    /// A prompt chunk can take it: the experts served as MOE=pf2 and a scope.
    takes: bool = false,
    scope: ScratchScope = .off,
    preconv: Preconv = .off,
    /// The fewest rows a looped core layer (or one with a resident scratch) takes it from.
    min_rows_core: u32 = 2048,
    /// The fewest rows another layer takes it from (scope `all`).
    min_rows_noncore: u32 = 4096,
    /// Converted at load (PRECONV=load under the native experts).
    at_load: bool = false,
    /// Converted once the load is ready (PRECONV=ready).
    at_ready: bool = false,
    /// What a prompt forward converts ahead (upfront, staggered, cadence; off = on first use).
    in_forward: Preconv = .off,
    core_layers: u32 = 0,
    noncore_layers: u32 = 0,
    core_life: Lifetime = .none,
    noncore_life: Lifetime = .none,
    /// One layer's scratch (both banks' int8 RF copies).
    layer_bytes: u64 = 0,

    /// A step forward keeps the scratch (it was converted at load or ready).
    pub fn keepsAcrossSteps(s: Scratch) bool {
        return s.preconv == .load or s.preconv == .ready;
    }

    /// Every chunk frees the scratch at its end.
    pub fn freesEachChunk(s: Scratch) bool {
        return s.scope == .chunk and !s.keepsAcrossSteps();
    }

    /// A layer's scratch is released after its last pass.
    pub fn releasesAtLastPass(s: Scratch) bool {
        return s.scope == .chunk;
    }

    /// The layers a load-time or ready conversion covers: every layer under scope `all`, else the loop core.
    pub fn convertsAll(s: Scratch) bool {
        return s.scope == .all;
    }

    pub fn coreBytes(s: Scratch) u64 {
        return s.layer_bytes * s.core_layers;
    }

    pub fn noncoreBytes(s: Scratch) u64 {
        return s.layer_bytes * s.noncore_layers;
    }

    /// The resident bytes (kept across requests).
    pub fn residentBytes(s: Scratch) u64 {
        return (if (s.core_life == .resident) s.coreBytes() else 0) + (if (s.noncore_life == .resident) s.noncoreBytes() else 0);
    }

    /// The bytes a prompt forward holds at most beside the resident ones.
    pub fn forwardBytes(s: Scratch) u64 {
        const c: u64 = if (s.core_life != .resident and s.core_life != .none) s.coreBytes() else 0;
        const n: u64 = if (s.noncore_life != .resident and s.noncore_life != .none) s.noncoreBytes() else 0;
        return c + n;
    }
};

/// The copies a load makes beside the pack's weights, in bytes.
pub const Copies = struct {
    /// Every layer's router in bf16 (`Layer.router_bf16`).
    router_bf16: u64 = 0,
    /// Every layer's relative projection transposed, padded in bf16 and reversed in f32.
    rel: u64 = 0,
    /// Every layer's gate_up epilogue constants (`Layer.gate_up_aux`).
    gate_up_aux: u64 = 0,
    /// The int8 RF head built on its first use beside the dense head.
    lazy_head: u64 = 0,
    /// The DFlash2 drafter's int8 RF copies.
    drafter: u64 = 0,
    /// The vision tower's cached int8 copies (built on first use).
    vision: u64 = 0,
    /// The legacy PF_INT8 trunk copy, or a cached trunk beside the packed weights.
    pf_trunk: u64 = 0,
    /// The legacy dual-copy experts (PF_INT8=2, or MOE=pf2 off the native shapes).
    pf_experts: u64 = 0,

    pub fn loadTime(c: Copies) u64 {
        return c.router_bf16 + c.rel + c.gate_up_aux + c.drafter + c.pf_trunk + c.pf_experts;
    }

    pub fn total(c: Copies) u64 {
        return c.loadTime() + c.lazy_head + c.vision;
    }
};

/// PIPELINES_AT_LOAD's three states.
pub const Pipelines = enum { off, set, default };

/// The zero columns `kernels.relPadArray` puts around a relative projection (`relp_before` 192 + `relp_after` 64).
pub const rel_pad_cols: u64 = 256;

/// One layer's int8 RF expert copy, both banks (`experts_i8.copyBytes` of one layer).
pub fn layerRfBytes(c: *const Config) u64 {
    const h: u64 = c.hidden_size;
    const i: u64 = c.moe_intermediate_size;
    return @as(u64, c.num_experts) * ((2 * i) * (h + 4) + h * (i + 4));
}

/// What a load builds and serves.
pub const Load = struct {
    pf: Plan,
    /// The trunk's projections as one int8 RF copy each, the packed weights freed.
    native_trunk: bool,
    /// The routed experts as int8 RF copies (the loop core keeps NVFP4 plus a scratch).
    native_moe: bool,
    /// The routed experts serve as MOE=pf2 (single-copy native or the dual copy).
    moe_served: bool = false,
    /// The trunk's mode as it serves (cached, pf1 or off).
    trunk_mode: Hint8Mode = .off,
    head: Head,
    /// The mode the head's int8 path takes (`headRoute`).
    head_mode: Hint8Mode,
    /// The drafter's projections as int8 RF copies (`dflash2.Drafter.h8_mode`).
    dflash_mode: Hint8Mode,
    /// The DFlash2 drafter's projection width (affine bits; 0 = dense).
    dflash_bits: u32,
    /// The vision tower's projections (`vision.Tower.h8_mode`).
    vision_mode: Hint8Mode,
    trunk_q8: bool,
    drafter: Drafter,
    /// The bundled drafter holds its Markov fold as int8 (MARKOV_Q8; `draft.Drafter.load`).
    markov_q8: bool = false,
    /// WIDEN_NONCORE: the most non-core 4-bit layers to widen to single-copy int8 (under the native experts).
    widen_noncore: u32,
    /// The plugin's step kernels serve (FUSED on a Metal build).
    fused: bool = true,
    /// A prompt's tail rides its last chunk (PROMPT_TAIL on a Metal build).
    prompt_tail: bool = true,
    pipelines: Pipelines = .default,
    /// The parse read every layer's bank formats.
    formats_known: bool = false,
    n_layers: u32 = 0,
    layers: [config.max_layers]LayerBuild = @splat(.{}),
    /// Layers the plan widens and converts (unknown formats: the most the budget allows, nothing converted).
    widened: u32 = 0,
    converted: u32 = 0,
    scratch: Scratch = .{},
    copies: Copies = .{},

    fn hiddenOk(c: *const Config) bool {
        return c.hidden_size >= 256 and c.hidden_size % 256 == 0;
    }

    /// The decision, from the parse's settings (`c.settings`), the pack's bank formats (`c.banks`) and the facts.
    pub fn decide(c: *const Config, f: Facts) Load {
        const s = &c.settings;
        const pf = Plan.forSettings(s, f);
        const moe_req = s.get(.MOE) == 1;
        const head_req = s.mode(.LM_HEAD);
        const q_w = c.num_attention_heads * c.head_dim;
        const gpu_nax = f.gpu and f.nax and f.accel;
        const native_trunk = pf.trunk == .hint8_cached and gpu_nax and hiddenOk(c) and q_w >= 256 and q_w % 256 == 0;
        const native_moe = pf.experts and moe_req and hiddenOk(c) and c.moe_intermediate_size >= 64 and c.moe_intermediate_size % 64 == 0;
        const drafter: Drafter = if (!f.drafts) .none else if (c.dflash2 != null) .dflash2 else if (c.draft != null) .bundled else .none;
        const native_head = head_req == .cached and gpu_nax and hiddenOk(c) and (c.dflash2 != null or c.draft == null);
        const head: Head = if (native_head) .native_rf else switch (head_req) {
            .off, .pf1 => .dense,
            .cached => if (gpu_nax) .lazy_rf else .dense,
            .otf, .otf_rf => if (gpu_nax) .per_use else .dense,
        };
        const bits_req = s.get(.DFLASH_BITS);
        const dflash_native = drafter == .dflash2 and s.mode(.DFLASH) == .cached and gpu_nax and hiddenOk(c) and bits_req < 0;
        const vision_on = c.vision != null and gpu_nax and s.mode(.VISION) != .off;
        var l: Load = .{
            .pf = pf,
            .native_trunk = native_trunk,
            .native_moe = native_moe,
            .moe_served = pf.experts and moe_req,
            .trunk_mode = switch (pf.trunk) {
                .hint8_cached => .cached,
                .pf_int8 => .pf1,
                .none => .off,
            },
            .head = head,
            .head_mode = if (head == .dense) .off else head_req,
            .dflash_mode = if (dflash_native) .cached else .off,
            .dflash_bits = if (bits_req < 0) 8 else @intCast(bits_req),
            .vision_mode = if (vision_on) s.mode(.VISION) else .off,
            .trunk_q8 = f.darwin and s.on(.TRUNK_Q8) and !native_trunk,
            .drafter = drafter,
            .markov_q8 = s.on(.MARKOV_Q8),
            // A hint8-rf pack carries the layers WIDEN_NONCORE widens: the load widens none of its own.
            .widen_noncore = if (native_moe and c.hint8_rf == null) s.u(.WIDEN_NONCORE) else 0,
            .fused = fusedOn(s, f.darwin),
            .prompt_tail = promptTailOn(s, f.darwin),
            .pipelines = switch (s.get(.PIPELINES_AT_LOAD)) {
                registry.path_off => .off,
                registry.path_set => .set,
                else => .default,
            },
            .formats_known = c.banks_read,
            .n_layers = c.num_hidden_layers,
        };
        // The layers: each one's experts by `expertBuild` on the format the parse read.
        const rf = layerRfBytes(c);
        for (0..l.n_layers) |i| {
            const is_core = c.core() > 0 and i >= c.core_start and i < c.core_end;
            const banks = if (c.banks_read) c.banks[i] else LayerBanks{};
            const class = layerClass(banks.gate_up, banks.down);
            const ex = expertBuild(native_moe, is_core, class, l.widened, l.widen_noncore);
            switch (ex) {
                .widened => l.widened += 1,
                .converted => l.converted += 1,
                .kept, .pack_rf => {},
            }
            l.layers[i] = .{ .class = class, .experts = ex, .trunk_rf = native_trunk, .looped = looped(c, i), .rf_bytes = rf, .packed_bytes = banks.packed_bytes };
        }
        // Each item is decided into a local, then stored: `l.x = f(c, &l)` would make `l.x` the call's result location
        // while the callee reads and writes `l` through its pointer.
        const scratch = scratchFor(c, &l);
        l.scratch = scratch;
        const copies = copiesFor(c, &l);
        l.copies = copies;
        return l;
    }

    /// Whether a layer visit is a looped core layer's (`experts_i8.isLoopedCoreLayer`).
    fn looped(c: *const Config, i: usize) bool {
        return c.core() > 0 and c.passes > 1 and i >= c.core_start and i < c.core_end;
    }

    /// The scratch's lifetimes, core and other layers', from the scope, PRECONV and the layers that take one: a scratch
    /// converted at load or ready is kept; a chunk-scoped core one goes after each layer's last pass; else a core
    /// scratch lives until the next step, and another layer's for the call that converts it.
    pub fn lifetimes(scope: ScratchScope, preconv: Preconv, core_layers: u32, noncore_layers: u32) [2]Lifetime {
        const keeps = preconv == .load or preconv == .ready;
        const core: Lifetime = if (core_layers == 0) .none else if (scope == .chunk) .per_chunk else if (keeps) .resident else .until_step;
        const other: Lifetime = if (noncore_layers == 0) .none else if (keeps) .resident else .per_call;
        return .{ core, other };
    }

    pub fn scratchFor(c: *const Config, l: *Load) Scratch {
        const s = &c.settings;
        // Each value is mapped by its row's own codes, never cast: an out-of-range value is a registry bug, named.
        // Zig 0.17.0 at ReleaseFast compared `@enumFromInt(@as(u2, @intCast(v)))` (ScratchScope was enum(u2)) unequal
        // to .chunk while the byte stored from it read chunk: v was 2 (this switch did not panic), so it was the
        // cast, not the value (gates 377 and 383).
        const scope_raw = s.get(.MOE_SCRATCH_SCOPE);
        const scope: ScratchScope = switch (scope_raw) {
            0 => .off,
            1 => .core,
            2 => .chunk,
            3 => .all,
            else => std.debug.panic("load_plan: MOE_SCRATCH_SCOPE resolved to {d}, not a value of its row", .{scope_raw}),
        };
        const preconv_raw = s.get(.PRECONV);
        const preconv: Preconv = switch (preconv_raw) {
            0 => .off,
            1 => .upfront,
            2 => .staggered,
            3 => .cadence,
            4 => .load,
            5 => .ready,
            else => std.debug.panic("load_plan: PRECONV resolved to {d}, not a value of its row", .{preconv_raw}),
        };
        var sc: Scratch = .{
            .takes = l.moe_served and scope != .off,
            .scope = scope,
            .preconv = preconv,
            .at_load = l.native_moe and c.core() > 0 and scope != .off and preconv == .load,
            .at_ready = preconv == .ready and l.moe_served and c.core() > 0 and scope != .off,
            .in_forward = if (c.core() > 0 and scope != .off) preconv else .off,
            .layer_bytes = layerRfBytes(c),
            // PREFILL_CONC_RF: a looped core layer's prompt chunks of 1024 rows and more take the scratch (a batch of
            // several requests' prompt rows reaches it sooner); 2048 otherwise.
            .min_rows_core = if (s.get(.PREFILL_CONC_RF) != 0) 1024 else 2048,
        };
        if (!sc.takes) return sc;
        // A layer has a scratch where its banks stay packed NVFP4 (unknown: any packed layer, the most it can cost):
        // the loop core's, and every other layer's under scope `all`. The dual copy holds int8 banks in every layer,
        // so it takes none.
        if (l.native_moe) {
            for (l.layers[0..l.n_layers], 0..) |*b, i| {
                if (b.experts != .kept or (b.class != .nvfp4 and b.class != .unknown)) continue;
                if (looped(c, i)) {
                    b.scratch = true;
                    sc.core_layers += 1;
                } else if (scope == .all) {
                    b.scratch = true;
                    sc.noncore_layers += 1;
                }
            }
        }
        // A scratch converted at load or ready is kept; a chunk-scoped one goes after each layer's last pass; else a
        // core scratch lives until the next step, and another layer's for the call that converts it.
        const lives = lifetimes(scope, preconv, sc.core_layers, sc.noncore_layers);
        sc.core_life = lives[0];
        sc.noncore_life = lives[1];
        return sc;
    }

    fn copiesFor(c: *const Config, l: *const Load) Copies {
        var cp: Copies = .{};
        const e: u64 = c.num_experts;
        const h: u64 = c.hidden_size;
        for (0..l.n_layers) |i| {
            cp.router_bf16 += e * h * 2;
            cp.gate_up_aux += (4 + e) * 4;
            // The projection's shape and dtype from the pack's header; unknown: d_rel rows, the wider of the global and
            // sliding reach and one, in f32 (the widest). The transposed copy keeps its dtype, the padded one is bf16 and
            // the reversed one f32.
            const known = c.banks_read and c.banks[i].rel_dt > 0;
            const rows: u64 = if (known) c.banks[i].rel_rows else c.d_rel;
            const cols: u64 = if (known) c.banks[i].rel_cols else @as(u64, @max(c.rel_extent, c.sliding_window)) + 1;
            const dt: u64 = if (known) c.banks[i].rel_dt else 4;
            cp.rel += rows * cols * dt + rows * (cols + rel_pad_cols) * 2 + rows * cols * 4;
        }
        if (l.pf.inert == null) {
            if (l.pf.trunk == .pf_int8 or (l.pf.trunk == .hint8_cached and !l.native_trunk)) cp.pf_trunk = config.hint8TrunkCachedBytes(c);
            if (l.pf.experts and !l.native_moe and dualShapes(c)) cp.pf_experts = @as(u64, c.num_hidden_layers) * layerRfBytes(c);
        }
        if (l.head == .lazy_rf) cp.lazy_head = config.hint8RfBytes(pad64(@as(u64, c.vocab_size)), c.hidden_size);
        if (l.dflash_mode == .cached) cp.drafter = config.hint8DflashCachedBytes(c);
        if (l.vision_mode == .cached) cp.vision = config.hint8VisionCachedBytes(c);
        return cp;
    }

    /// The RF tiles' shape rule (`experts_i8.takesShapes`) as far as an MLX-free plan can read it: a width the tiles
    /// do not take bills the dual copy anyway (an over-bill, never an under-bill).
    fn dualShapes(c: *const Config) bool {
        return c.hidden_size % 256 == 0 and c.moe_intermediate_size % 64 == 0;
    }

    /// The bytes every layer conversion adds past the pack's banks it replaces.
    pub fn layersBytes(l: *const Load) u64 {
        var t: u64 = 0;
        for (l.layers[0..l.n_layers]) |b| t += b.netBytes();
        return t;
    }

    /// The bytes the load and its builds keep beside the pack's shards: the layer conversions, the copies (load-time
    /// and first-use) and the resident scratch.
    pub fn extraBytes(l: *const Load) u64 {
        return l.layersBytes() + l.copies.total() + l.scratch.residentBytes();
    }

    /// The most bytes held for a while past the resident ones: a layer converting at load (its packed banks beside
    /// the copy), or a prompt forward's scratch that is not resident.
    pub fn peakBytes(l: *const Load) u64 {
        var conv: u64 = 0;
        for (l.layers[0..l.n_layers]) |b| conv = @max(conv, b.convertPeak());
        return @max(conv, l.scratch.forwardBytes());
    }

    /// What the plan priced for a build after the load.
    pub fn itemBytes(l: *const Load, item: Item) u64 {
        return switch (item) {
            .lazy_head => l.copies.lazy_head,
            .vision => l.copies.vision,
            .drafter_dense => l.copies.drafter,
            .core_scratch => l.scratch.coreBytes(),
            .noncore_scratch => l.scratch.noncoreBytes(),
        };
    }

    /// The load's facts the registry's static predicates read (`registry.install`, `registry.compare`).
    pub fn loadFacts(l: *const Load, c: *const Config, f: Facts, served_context: u64, drafter: bool) registry.LoadFacts {
        return .{
            .served_context = served_context,
            .drafter = drafter,
            .known = true,
            .nax = f.nax and f.gpu,
            .hidden = c.hidden_size,
            .inter = c.moe_intermediate_size,
            .top_k = c.top_k,
            .trunk_cached = l.pf.trunk == .hint8_cached,
            .head_native = l.head == .native_rf,
            .dflash_cached = l.dflash_mode == .cached,
            .int8_gemv = l.pf.trunk == .hint8_cached or l.head == .native_rf or l.head == .lazy_rf or l.dflash_mode == .cached,
            .loopcd = c.loopcd.mode != .off,
            .fused = l.fused,
            .prompt_tail = l.prompt_tail,
        };
    }

    /// Why a component that was asked for does not serve, by the first fact that turned it off.
    fn whyOff(f: Facts, c: *const Config) []const u8 {
        if (!f.accel) return "the host declined the accelerators (\"accel\":false: they do not fit)";
        if (!f.nax) return "it needs NAX (the M5 matrix units)";
        if (!f.gpu) return "it needs a GPU stream";
        if (!hiddenOk(c)) return "the hidden width is not a multiple of 256";
        return "the model's shapes";
    }

    /// What each load-time component served, for `registry.compare`, from what the load built (`built`). `tower` = the
    /// pack shipped the vision tower's weights; `bundled` = the bundled drafter loaded.
    pub fn served(l: *const Load, c: *const Config, f: Facts, tower: bool, bundled: bool, built: *const Built, out: *[24]registry.Served) []const registry.Served {
        const s = &c.settings;
        const trunk_req = s.mode(.TRUNK);
        const moe_req = s.get(.MOE) == 1;
        const declined = !f.accel;
        var k: usize = 0;
        const off_why = whyOff(f, c);
        // TRUNK
        out[k] = switch (trunk_req) {
            .cached => if (l.native_trunk)
                .{ .id = .TRUNK, .v = registry.mode_cached, .note = "native single copy" }
            else if (l.pf.trunk == .hint8_cached)
                .{ .id = .TRUNK, .v = registry.mode_cached, .note = "beside the packed weights (shapes)" }
            else
                .{ .id = .TRUNK, .v = registry.mode_off, .why = l.pf.inert orelse off_why, .declined = declined },
            .pf1 => if (l.pf.trunk == .pf_int8)
                .{ .id = .TRUNK, .v = registry.mode_pf1, .note = "pf_int8 dual copy" }
            else
                .{ .id = .TRUNK, .v = registry.mode_off, .why = l.pf.inert orelse off_why, .declined = declined },
            else => .{ .id = .TRUNK, .v = registry.mode_off },
        };
        k += 1;
        // MOE, with the rows its per-call routing takes the int8 scratch from.
        out[k] = if (moe_req)
            (if (l.native_moe)
                .{ .id = .MOE, .v = 1, .note = if (l.scratch.core_layers + l.scratch.noncore_layers == 0)
                    "single-copy int8 RF; packed layers serve their stored format"
                else if (l.scratch.noncore_layers == 0)
                    "single-copy int8 RF; the loop core's NVFP4 layers take an int8 scratch at >= 2048 rows"
                else
                    "single-copy int8 RF; the loop core's NVFP4 layers take an int8 scratch at >= 2048 rows, the others at >= 4096" }
            else if (l.pf.experts)
                .{ .id = .MOE, .v = 1, .note = "dual copy (shapes)" }
            else
                .{ .id = .MOE, .v = 0, .why = l.pf.inert orelse off_why, .declined = declined })
        else
            .{ .id = .MOE, .v = 0, .note = if (l.pf.experts) "PF_INT8=2 holds the experts' copies" else "" };
        k += 1;
        // PF_INT8
        out[k] = if (s.get(.PF_INT8) == 0 or l.pf.inert == null)
            .{ .id = .PF_INT8, .v = s.get(.PF_INT8) }
        else
            .{ .id = .PF_INT8, .v = 0, .why = l.pf.inert.?, .declined = declined };
        k += 1;
        // LM_HEAD
        out[k] = switch (l.head) {
            .native_rf => .{ .id = .LM_HEAD, .v = registry.mode_cached, .note = "native single copy" },
            .lazy_rf => .{ .id = .LM_HEAD, .v = registry.mode_cached, .note = "built on first use beside the dense head" },
            .per_use => .{ .id = .LM_HEAD, .v = s.get(.LM_HEAD), .note = "quantized at each use" },
            .dense => .{ .id = .LM_HEAD, .v = registry.mode_off, .why = off_why, .declined = declined },
        };
        k += 1;
        // DFLASH, DFLASH_BITS
        if (s.mode(.DFLASH) == .cached) {
            out[k] = if (l.dflash_mode == .cached)
                .{ .id = .DFLASH, .v = registry.mode_cached, .note = "int8 RF drafter" }
            else if (l.drafter != .dflash2)
                .{ .id = .DFLASH, .v = registry.mode_off, .why = "no DFlash2 drafter loads (drafter/, the step kernels)" }
            else
                .{ .id = .DFLASH, .v = registry.mode_off, .why = off_why, .declined = declined };
        } else out[k] = .{ .id = .DFLASH, .v = registry.mode_off };
        k += 1;
        out[k] = if (l.drafter == .dflash2 or s.get(.DFLASH_BITS) < 0)
            .{ .id = .DFLASH_BITS, .v = s.get(.DFLASH_BITS), .note = if (l.drafter != .dflash2) "" else if (l.dflash_mode == .cached) "int8 RF" else if (l.dflash_bits == 0) "dense" else if (l.dflash_bits == 4) "4-bit affine" else "8-bit affine" }
        else
            .{ .id = .DFLASH_BITS, .v = -1, .why = "no DFlash2 drafter loads" };
        k += 1;
        // VISION
        out[k] = if (s.mode(.VISION) == .off)
            .{ .id = .VISION, .v = registry.mode_off }
        else if (l.vision_mode != .off and tower)
            .{ .id = .VISION, .v = @intFromEnum(l.vision_mode), .note = if (l.vision_mode == .cached) "built on first use" else "quantized at each use" }
        else if (c.vision == null or !tower)
            .{ .id = .VISION, .v = registry.mode_off, .why = "the pack ships no vision tower" }
        else
            .{ .id = .VISION, .v = registry.mode_off, .why = off_why, .declined = declined };
        k += 1;
        // TRUNK_Q8
        out[k] = if (!s.on(.TRUNK_Q8) or l.trunk_q8)
            .{ .id = .TRUNK_Q8, .v = @intFromBool(l.trunk_q8) }
        else
            .{ .id = .TRUNK_Q8, .v = 0, .why = "it needs a Metal build" };
        k += 1;
        // MARKOV_Q8
        out[k] = if (!s.on(.MARKOV_Q8) or (l.drafter == .bundled and bundled))
            .{ .id = .MARKOV_Q8, .v = s.get(.MARKOV_Q8) }
        else
            .{ .id = .MARKOV_Q8, .v = 0, .why = "the bundled mtp drafter does not serve this pack (DFlash2 does, or none)" };
        k += 1;
        // The expert scratch's conversion, served only under the native experts with a scope.
        const scratch_on = l.native_moe and c.core() > 0 and l.scratch.scope != .off;
        out[k] = if (s.get(.PRECONV) == 0 or scratch_on)
            .{ .id = .PRECONV, .v = s.get(.PRECONV) }
        else
            .{ .id = .PRECONV, .v = 0, .why = "the native int8 experts (MOE=pf2) with a scratch scope do not serve", .declined = declined };
        k += 1;
        // WIDEN_NONCORE: the count the load built.
        out[k] = if (s.get(.WIDEN_NONCORE) == 0)
            .{ .id = .WIDEN_NONCORE, .v = 0 }
        else if (!l.native_moe)
            .{ .id = .WIDEN_NONCORE, .v = 0, .why = "the native int8 experts (MOE=pf2) do not serve", .declined = declined }
        else if (built.widened == s.u(.WIDEN_NONCORE))
            .{ .id = .WIDEN_NONCORE, .v = @intCast(built.widened), .note = "built" }
        else
            .{ .id = .WIDEN_NONCORE, .v = @intCast(built.widened), .why = "fewer non-core layers hold 4-bit banks" };
        k += 1;
        // FUSED, PROMPT_TAIL: a Metal build's.
        out[k] = if (!s.on(.FUSED) or f.darwin) .{ .id = .FUSED, .v = s.get(.FUSED) } else .{ .id = .FUSED, .v = 0, .why = "it needs a Metal build" };
        k += 1;
        out[k] = if (!s.on(.PROMPT_TAIL) or f.darwin) .{ .id = .PROMPT_TAIL, .v = s.get(.PROMPT_TAIL) } else .{ .id = .PROMPT_TAIL, .v = 0, .why = "it needs a Metal build" };
        k += 1;
        return out[0..k];
    }

    /// Whether the load serves a drafter's rounds (a per-call gate's `drafter`).
    pub fn drafts(l: *const Load, bundled: bool) bool {
        return l.drafter == .dflash2 or (l.drafter == .bundled and bundled);
    }

    /// The refusal when a load's builds differ from the plan or exceed what it priced; null = within it.
    pub fn checkBuilt(l: *const Load, b: *const Built) ?[]const u8 {
        if (b.mismatch) |i| return registry.say("inkling2_hint8: layer {d}'s expert banks are not the format the plan priced", .{i});
        if (l.formats_known and (b.widened != l.widened or b.converted != l.converted))
            return registry.say("inkling2_hint8: the load widened {d} and converted {d} expert layers; the plan priced {d} and {d}", .{ b.widened, b.converted, l.widened, l.converted });
        if (b.layers > l.layersBytes())
            return registry.say("inkling2_hint8: the expert layers built {d} bytes past the pack's banks, past the {d} the plan priced", .{ b.layers, l.layersBytes() });
        // A pack whose headers were not read has its copies priced by a bound, not checked.
        const copies = l.copies.router_bf16 + l.copies.rel + l.copies.gate_up_aux;
        if (l.formats_known and b.copies > copies)
            return registry.say("inkling2_hint8: the router, relative-projection and gate_up copies built {d} bytes, past the {d} the plan priced", .{ b.copies, copies });
        return null;
    }

    /// Why this plan cannot serve a `hint8-rf` pack, or null (any other pack: null). The pack serves the native int8
    /// trunk, head and experts, and the load makes no int8 copy from it: a layer the plan would widen or convert is
    /// one the pack does not carry.
    pub fn packRefusal(l: *const Load, c: *const Config) ?[]const u8 {
        if (c.hint8_rf == null) return null;
        if (!l.native_trunk or l.head != .native_rf or !l.native_moe)
            return "inkling2_hint8: a hint8-rf pack serves the native int8 trunk, head and experts: a GPU with NAX and the int8 preset";
        for (l.layers[0..l.n_layers], 0..) |b, i| if (b.experts == .widened or b.experts == .converted)
            return registry.say("inkling2_hint8: the hint8-rf pack does not carry layer {d}'s int8 experts (a load makes no copy from a pack)", .{i});
        return null;
    }
};

/// What a load built, measured from the arrays it made: the bytes the expert conversions added past the pack's
/// banks they replace, the per-layer copies, and the layers widened and converted.
pub const Built = struct {
    layers: u64 = 0,
    copies: u64 = 0,
    widened: u32 = 0,
    converted: u32 = 0,
    /// The first layer whose banks were not the format the plan priced.
    mismatch: ?u32 = null,

    pub fn total(b: *const Built) u64 {
        return b.layers + b.copies;
    }
};

/// FUSED on a Metal build: the plugin's step kernels serve.
pub fn fusedOn(s: *const registry.Settings, darwin: bool) bool {
    return darwin and s.on(.FUSED);
}

/// PROMPT_TAIL on a Metal build: a prompt's tail rides its last chunk.
pub fn promptTailOn(s: *const registry.Settings, darwin: bool) bool {
    return darwin and s.on(.PROMPT_TAIL);
}

/// A build after the load (`item`, `bytes` more): null when it stays within the serving plan's item, else the refusal
/// naming it (the bytes are not counted; the caller does not build). With no load serving (a kernel test), null.
pub fn admit(item: Item, bytes: u64) ?[]const u8 {
    const l = if (serving) |*p| p else return null;
    const i = @intFromEnum(item);
    const now = @atomicRmw(u64, &serving_built[i], .Add, bytes, .monotonic) + bytes;
    const cap = l.itemBytes(item);
    if (now <= cap) return null;
    _ = @atomicRmw(u64, &serving_built[i], .Sub, bytes, .monotonic);
    return registry.say("inkling2_hint8: {s} would hold {d} bytes after the load, past the {d} the plan priced", .{ @tagName(item), now, cap });
}

/// A build after the load freed `bytes` of `item` (a scratch layer released).
pub fn released(item: Item, bytes: u64) void {
    if (serving == null) return;
    const i = @intFromEnum(item);
    var cur = @atomicLoad(u64, &serving_built[i], .monotonic);
    while (true) {
        const next = cur -| bytes;
        cur = @cmpxchgWeak(u64, &serving_built[i], cur, next, .monotonic, .monotonic) orelse return;
    }
}

/// The load `l` serves from here on (one load at a time: `registry.install` refuses a second); null clears it.
pub fn serve(l: ?Load) void {
    serving = l;
    serving_built = @splat(0);
}

// ── the serving load ──

/// The serving load's plan: what each per-call handle routes by (one load at a time, `registry.install`). Null with no
/// load serving; a kernel test sets one.
pub var serving: ?Load = null;

/// A build after the load (the lazy head's int8 copy, the vision tower's copies, the DFlash2 drafter's copies built on
/// first use, the prompt-chunk expert scratch).
pub const Item = enum { lazy_head, vision, drafter_dense, core_scratch, noncore_scratch };

// ── state kept across a slot's forwards ──
//
// A lever that keeps buffers from one forward to the next keeps them here, in the serving load's store, keyed by the
// slot (its cache handle) and the slot's sequence epoch. The engine bumps a slot's epoch on every event that starts
// another sequence on it (a prompt at position 0, a request that adopts another's prefix, a decode or verify that ends
// its prompt), so an entry never outlives its sequence. Its bytes are billed per token of context and slot
// (`kcacheStatePerToken`, in `Bill.state_per_token`), and a store refuses an entry past that price.

/// RELNAX_KCACHE's bytes per token of one slot's context: each global visit's int8 keys (kv_heads x head_dim) and their
/// f32 scale per 32-key block, bounded by one scale a key; doubled when RELNAX_VCACHE keeps values too. 0 when off.
pub fn kcacheStatePerToken(c: *const Config) u64 {
    if (c.settings.get(.RELNAX_KCACHE) == 0) return 0;
    var globals: u64 = 0;
    for (0..c.cacheEntries()) |v| {
        if (c.global[c.visit(@intCast(v)).layer]) globals += 1;
    }
    const mult: u64 = if (c.settings.get(.RELNAX_VCACHE) != 0) 2 else 1;
    return globals * @as(u64, c.num_key_value_heads) * (@as(u64, c.head_dim) + 4) * mult;
}

/// RELNAX_KCACHE's price of one kept key of one global visit (the store's `bytes_per_key`); 0 when the row is off.
pub fn kcacheBytesPerKey(c: *const Config) u64 {
    if (c.settings.get(.RELNAX_KCACHE) == 0) return 0;
    return @as(u64, c.num_key_value_heads) * (@as(u64, c.head_dim) + 4);
}

/// The store of one load (`A`: the array type, `free`: its release). Entries are keyed by (cache handle, epoch, visit);
/// `bytes_per_key` is the plan's price of one entry's key.
pub fn SlotStore(comptime A: type, comptime free: fn (A) void) type {
    return struct {
        const Self = @This();
        pub const max_entries = 256;
        pub const max_slots = 64;
        pub const Entry = struct { used: bool = false, cache: usize = 0, epoch: u64 = 0, visit: u32 = 0, keys: c_int = 0, kind: u32 = 0, a: A = undefined, b: A = undefined, bytes: u64 = 0 };
        const Epoch = struct { cache: usize = 0, epoch: u64 = 0 };

        entries: [max_entries]Entry = @splat(.{}),
        epochs: [max_slots]Epoch = @splat(.{}),
        next_epoch: u64 = 1,
        bytes_per_key: u64 = 0,
        mu: std.c.pthread_mutex_t = .{},

        /// The slot `cache`'s current epoch (0: none yet, which no entry carries).
        pub fn epochOf(st: *Self, cache: usize) u64 {
            for (st.epochs) |e| if (e.cache == cache) return e.epoch;
            return 0;
        }

        /// Starts another sequence on the slot `cache`: its entries are dropped and its epoch moves on.
        pub fn bump(st: *Self, cache: usize) void {
            if (cache == 0) return;
            _ = std.c.pthread_mutex_lock(&st.mu);
            defer _ = std.c.pthread_mutex_unlock(&st.mu);
            for (&st.entries) |*e| if (e.used and e.cache == cache) st.drop(e);
            const ep = st.next_epoch;
            st.next_epoch += 1;
            for (&st.epochs) |*e| if (e.cache == cache) {
                e.epoch = ep;
                return;
            };
            for (&st.epochs) |*e| if (e.cache == 0) {
                e.* = .{ .cache = cache, .epoch = ep };
                return;
            };
            // Full: the oldest epoch's slot leaves the table (its entries can no longer match).
            var old = &st.epochs[0];
            for (&st.epochs) |*e| if (e.epoch < old.epoch) {
                old = e;
            };
            for (&st.entries) |*e| if (e.used and e.cache == old.cache) st.drop(e);
            old.* = .{ .cache = cache, .epoch = ep };
        }

        /// The entry for (`cache`, its current epoch, `visit`) holding `keys` keys of `kind`, or null.
        pub fn find(st: *Self, cache: usize, visit: u32, keys: c_int, kind: u32) ?*const Entry {
            const ep = st.epochOf(cache);
            if (ep == 0) return null;
            for (&st.entries) |*e| if (e.used and e.cache == cache and e.epoch == ep and e.visit == visit and e.keys == keys and e.kind == kind) return e;
            return null;
        }

        /// Keeps `a`, `b` (`bytes` together) for (`cache`, its current epoch, `visit`), replacing that visit's entry;
        /// refused (the arrays released, false) when the slot has no epoch yet or the bytes pass the plan's price.
        pub fn put(st: *Self, cache: usize, visit: u32, keys: c_int, kind: u32, a: A, b: A, bytes: u64) bool {
            _ = std.c.pthread_mutex_lock(&st.mu);
            defer _ = std.c.pthread_mutex_unlock(&st.mu);
            const ep = st.epochOf(cache);
            if (ep == 0 or keys < 1 or bytes > st.bytes_per_key * @as(u64, @intCast(keys))) {
                free(a);
                free(b);
                return false;
            }
            var dst: ?*Entry = null;
            for (&st.entries) |*e| if (e.used and e.cache == cache and e.visit == visit and e.kind == kind) {
                dst = e;
                break;
            };
            if (dst == null) for (&st.entries) |*e| if (!e.used) {
                dst = e;
                break;
            };
            if (dst == null) {
                // Full: the entry of the oldest epoch goes.
                var old = &st.entries[0];
                for (&st.entries) |*e| if (e.epoch < old.epoch) {
                    old = e;
                };
                dst = old;
            }
            st.drop(dst.?);
            dst.?.* = .{ .used = true, .cache = cache, .epoch = ep, .visit = visit, .keys = keys, .kind = kind, .a = a, .b = b, .bytes = bytes };
            return true;
        }

        fn drop(_: *Self, e: *Entry) void {
            if (!e.used) return;
            free(e.a);
            free(e.b);
            e.* = .{};
        }

        /// Every entry released (the load's end).
        pub fn deinit(st: *Self) void {
            for (&st.entries) |*e| st.drop(e);
            st.epochs = @splat(.{});
        }
    };
}


/// What the serving load has built of each item so far, against what its plan priced.
pub var serving_built: [std.enums.values(Item).len]u64 = @splat(0);

// ── per-call handles ──
//
// A plan component's per-call routing: the trunk, the LM head, the vision tower and the DFlash2 drafter ask here how
// an int8 projection of M rows runs, and record here when it falls back. Each component's threshold rows are read only
// below (`registry.planned`), and one rule routes M for all four (`mPath`).

/// The most rows NARROW_MAX_M may route to the narrow NAX GEMM (TurboNAX's `narrow_max_m`, which `hint8_trunk` checks).
/// The plan's bound is NARROW_MAX_M (`narrowMax`): 32, or 64 when set; rows past it take the int8 GEMM.
pub const narrow_max_m: u32 = 64;

/// The most rows an int8 projection routes to the narrow GEMM on this load: NARROW_MAX_M (32 by default).
pub fn narrowMax() u32 {
    return @min(plannedU(.NARROW_MAX_M), narrow_max_m);
}

/// A plan component that routes an int8 projection by its rows.
pub const Comp = enum { trunk, lm_head, vision, dflash };

/// The path an int8 RF projection of M rows takes.
pub const MPath = enum {
    /// TurboNAX's w8a16 RF GEMV on rotated bf16 rows.
    gemv,
    /// The small-M int8 quantizer and the narrow 16x64 NAX GEMM.
    narrow,
    /// The W8A8 quantizer and the int8 GEMM.
    gemm,
};

/// The one M routing rule of an int8 RF projection: the narrow GEMM from `narrow_min` rows to the plan's bound
/// (`narrowMax`: NARROW_MAX_M), else the GEMV at 1..16 rows, else the int8 GEMM. `narrow_min` 0: no narrow GEMM (the
/// GEMV serves 1..16 rows).
pub fn mPath(m: u32, narrow_min: u32) MPath {
    if (narrow_min > 0 and m >= narrow_min and m <= narrowMax()) return .narrow;
    if (m >= 1 and m <= 16) return .gemv;
    return .gemm;
}

/// A component's routing handle: the mode its dense weights take, its threshold, and where its fallbacks are recorded.
pub const Route = struct {
    comp: Comp,
    /// The mode a dense weight takes (otf, otf_rf, cached); a weight the load already holds in int8 RF takes `cached`.
    mode: Hint8Mode = .cached,
    /// The fewest rows the narrow GEMM takes (0: none).
    narrow_min: u32,
    /// The fewest rows the per-use modes (otf, otf_rf) take (VISION_MIN_M for the tower; 1 elsewhere).
    min_m: u32 = 1,

    pub fn path(r: Route, m: c_int) MPath {
        return mPath(if (m < 0) 0 else @intCast(m), r.narrow_min);
    }

    pub fn gemv(r: Route, m: c_int) bool {
        return r.path(m) == .gemv;
    }

    pub fn narrow(r: Route, m: c_int) bool {
        return r.path(m) == .narrow;
    }

    /// This launch fell back from the component's int8 path (`why` names the refusal and what serves instead).
    pub fn refused(r: Route, comptime why: []const u8) void {
        switch (r.comp) {
            inline else => |c| registry.componentRefused(idOf(c), why),
        }
    }

    /// This launch served on the component's int8 path.
    pub fn served(r: Route) void {
        switch (r.comp) {
            inline else => |c| registry.componentServed(idOf(c)),
        }
    }
};

fn idOf(comptime c: Comp) registry.Id {
    return switch (c) {
        .trunk => .TRUNK,
        .lm_head => .LM_HEAD,
        .vision => .VISION,
        .dflash => .DFLASH,
    };
}

/// Component `c`'s fallback on a launch that holds no route (a twin producer's threadgroup refusal, a legacy PF_INT8
/// GEMM): recorded with its reason.
pub fn refusedBy(comptime c: Comp, comptime why: []const u8) void {
    registry.componentRefused(idOf(c), why);
}

fn plannedU(comptime id: registry.Id) u32 {
    const v = registry.planned(id);
    return if (v < 0) 0 else @intCast(v);
}

/// The int8 trunk's routing (TRUNK=cached): null unless the serving load's plan holds the cached int8 trunk.
pub fn trunkRoute() ?Route {
    const l = serving orelse return null;
    if (l.pf.trunk != .hint8_cached) return null;
    return .{ .comp = .trunk, .narrow_min = plannedU(.NARROW_MIN_M) };
}

/// The int8 trunk's routing of o: O_NARROW_MIN_M, or NARROW_MIN_M at auto.
pub fn trunkOutRoute() ?Route {
    var r = trunkRoute() orelse return null;
    const o = registry.planned(.O_NARROW_MIN_M);
    if (o >= 0) r.narrow_min = @intCast(o);
    return r;
}

/// The LM head's routing when the plan serves an int8 head (native, lazy or per use): its mode and
/// LM_HEAD_NARROW_MIN_M, in either storage. Null: the dense head serves.
pub fn headRoute() ?Route {
    const l = serving orelse return null;
    if (l.head == .dense or l.head_mode == .off or l.head_mode == .pf1) return null;
    return .{ .comp = .lm_head, .mode = l.head_mode, .narrow_min = plannedU(.LM_HEAD_NARROW_MIN_M) };
}

/// The vision tower's routing when the plan serves int8 projections: its mode, VISION_MIN_M (the per-use modes'
/// fewest rows) and NARROW_MIN_M (the cached mode's narrow GEMM). Null: the bf16 projections serve.
pub fn visionRoute() ?Route {
    const l = serving orelse return null;
    if (l.vision_mode == .off or l.vision_mode == .pf1) return null;
    return .{ .comp = .vision, .mode = l.vision_mode, .narrow_min = plannedU(.NARROW_MIN_M), .min_m = plannedU(.VISION_MIN_M) };
}

/// The DFlash2 drafter's routing when the plan serves its int8 copies: DFLASH_NARROW_MIN_M. Null: its projections
/// serve as loaded.
pub fn dflashRoute() ?Route {
    const l = serving orelse return null;
    if (l.dflash_mode == .off or l.dflash_mode == .pf1) return null;
    return .{ .comp = .dflash, .mode = l.dflash_mode, .narrow_min = plannedU(.DFLASH_NARROW_MIN_M) };
}

/// The routing of a weight component `c` holds in int8 RF by construction (the native head, the drafter's RF copies):
/// the component's threshold, whether or not a plan serves (a kernel test builds one by hand).
pub fn heldRf(comptime c: Comp) Route {
    return switch (c) {
        .trunk => .{ .comp = .trunk, .narrow_min = plannedU(.NARROW_MIN_M) },
        .lm_head => .{ .comp = .lm_head, .narrow_min = plannedU(.LM_HEAD_NARROW_MIN_M) },
        .vision => .{ .comp = .vision, .narrow_min = plannedU(.NARROW_MIN_M), .min_m = plannedU(.VISION_MIN_M) },
        .dflash => .{ .comp = .dflash, .narrow_min = plannedU(.DFLASH_NARROW_MIN_M) },
    };
}

/// The drafter's int8 RF routing for a draft of `lanes` lanes: `heldRf(.dflash)`, except that a draft of 2..8 lanes
/// takes DFLASH_BATCH_NARROW_MIN_M as its narrow threshold when that row is set (auto: the same threshold). The rows
/// past the narrow bound follow `mPath` as for every component.
pub fn dflashRf(lanes: usize) Route {
    var r = heldRf(.dflash);
    if (lanes >= 2 and lanes <= 8) {
        const b = registry.planned(.DFLASH_BATCH_NARROW_MIN_M);
        if (b >= 0) r.narrow_min = @intCast(b);
    }
    return r;
}

/// A test's serving plan: `end` puts back the one it found.
pub const TestServing = struct {
    was: ?Load,

    pub fn end(t: *const TestServing) void {
        serving = t.was;
    }
};

/// `serving` set to a plan of `init`'s fields, the rest at their zero (dense, off) values: a kernel test that serves
/// int8 components with no load.
pub fn testServing(init: anytype) TestServing {
    if (!@import("builtin").is_test) @compileError("load_plan.testServing is for tests");
    const t: TestServing = .{ .was = serving };
    serving = std.mem.zeroInit(Load, init);
    return t;
}

/// The int8 preset's components as a kernel test serves them: the cached trunk, the native head, the int8 drafter.
pub const test_int8 = .{ .pf = .{ .trunk = TrunkOwner.hint8_cached, .experts = true }, .native_trunk = true, .native_moe = true, .head = Head.native_rf, .head_mode = Hint8Mode.cached, .dflash_mode = Hint8Mode.cached, .drafter = Drafter.dflash2 };

test "mlx-free: load plan: one M rule routes the trunk, o, the head in both storages, the drafter and the vision tower, each by its own threshold" {
    const t = std.testing;
    const scope = registry.testScope();
    defer scope.end();
    // No load serving, or a dense plan: no component routes, while a weight held in int8 RF keeps its threshold.
    {
        const none = testServing(.{});
        defer none.end();
        try t.expect(trunkRoute() == null and trunkOutRoute() == null and headRoute() == null and visionRoute() == null and dflashRoute() == null);
        try t.expectEqual(@as(u32, 9), heldRf(.lm_head).narrow_min);
    }
    const sv = testServing(.{ .pf = .{ .trunk = TrunkOwner.hint8_cached }, .head = Head.lazy_rf, .head_mode = Hint8Mode.cached, .dflash_mode = Hint8Mode.cached, .vision_mode = Hint8Mode.otf });
    defer sv.end();
    // The defaults: GEMV at 1..8, narrow at 9..32, the int8 GEMM past 32.
    const tr = trunkRoute().?;
    try t.expectEqual(MPath.gemm, tr.path(0));
    try t.expectEqual(MPath.gemv, tr.path(8));
    try t.expectEqual(MPath.narrow, tr.path(9));
    try t.expectEqual(MPath.narrow, tr.path(16));
    try t.expectEqual(MPath.narrow, tr.path(32));
    try t.expectEqual(MPath.gemm, tr.path(33));
    // NARROW_MAX_M=64 moves rows 33..64 onto the narrow GEMM; 65 and more keep the int8 GEMM.
    registry.testInt(.NARROW_MAX_M, 64);
    try t.expectEqual(MPath.narrow, tr.path(33));
    try t.expectEqual(MPath.narrow, tr.path(64));
    try t.expectEqual(MPath.gemm, tr.path(65));
    registry.testInt(.NARROW_MAX_M, null);
    try t.expectEqual(MPath.gemm, tr.path(33));
    // The registry's GEMV predicate (`gemv_rows`, which QKV_MULTI3 and NORM_ROT open on) is the same rule.
    for ([_]i64{ 0, 5, 9, 17, 32 }) |nm| {
        registry.testInt(.NARROW_MIN_M, nm);
        for (0..40) |m| try t.expectEqual(registry.gemvRows(@intCast(m)), trunkRoute().?.gemv(@intCast(m)));
    }
    registry.testInt(.NARROW_MIN_M, 0);
    try t.expectEqual(MPath.gemv, trunkRoute().?.path(16));
    try t.expectEqual(MPath.gemm, trunkRoute().?.path(17));
    registry.testInt(.NARROW_MIN_M, 9);
    // o: auto reads NARROW_MIN_M; a value of its own moves only o.
    try t.expectEqual(@as(u32, 9), trunkOutRoute().?.narrow_min);
    registry.testSet(.TRUNK, "cached");
    registry.testInt(.O_NARROW_MIN_M, 0);
    try t.expectEqual(@as(u32, 0), trunkOutRoute().?.narrow_min);
    try t.expectEqual(@as(u32, 9), trunkRoute().?.narrow_min);
    // LM_HEAD_NARROW_MIN_M routes the head in both storages: the lazy copy (which read NARROW_MIN_M through a copy) and
    // the native one.
    registry.testSet(.LM_HEAD, "cached");
    registry.testInt(.LM_HEAD_NARROW_MIN_M, 5);
    try t.expectEqual(MPath.narrow, headRoute().?.path(5));
    try t.expectEqual(MPath.gemv, trunkRoute().?.path(5));
    try t.expectEqual(@as(u32, 5), heldRf(.lm_head).narrow_min);
    try t.expectEqual(Hint8Mode.cached, headRoute().?.mode);
    // The drafter reads DFLASH_NARROW_MIN_M (17 by default), in both storages.
    try t.expectEqual(MPath.gemv, dflashRoute().?.path(16));
    try t.expectEqual(MPath.narrow, dflashRoute().?.path(17));
    try t.expectEqual(@as(u32, 17), heldRf(.dflash).narrow_min);
    // The tower's per-use modes take VISION_MIN_M rows and more.
    try t.expectEqual(@as(u32, 128), visionRoute().?.min_m);
    registry.testSet(.VISION, "otf");
    registry.testInt(.VISION_MIN_M, 64);
    try t.expectEqual(@as(u32, 64), visionRoute().?.min_m);
    try t.expectEqual(Hint8Mode.otf, visionRoute().?.mode);
}

test "mlx-free: load plan: a component's fallback is recorded with its reason on the serving load's record and printed at unload" {
    defer registry.testReset();
    const t = std.testing;
    const scope = registry.testScope();
    defer scope.end();
    var rec: registry.Record = .{};
    const s: registry.Settings = .{};
    try t.expect(registry.install(&s, .{}, &rec) == null);
    defer registry.uninstall();
    // Outside a forward nothing is recorded.
    heldRf(.lm_head).refused("TurboNAX refuses the narrow GEMM: the dense head serves");
    try t.expectEqual(@as(u64, 0), rec.refused[@intFromEnum(registry.Id.LM_HEAD)][1]);
    var f: registry.Fwd = .{ .phase = .step, .rows = 4 };
    const prev = registry.enter(&f);
    defer registry.leave(prev);
    heldRf(.lm_head).refused("TurboNAX refuses the narrow GEMM: the dense head serves");
    heldRf(.lm_head).refused("TurboNAX refuses the narrow GEMM: the dense head serves");
    refusedBy(.trunk, "the twin producer's threadgroup is past the pipeline limit: the unfused quantize serves");
    heldRf(.trunk).served();
    try t.expectEqual(@as(u64, 2), rec.refused[@intFromEnum(registry.Id.LM_HEAD)][1]);
    try t.expectEqual(@as(u64, 1), rec.refused[@intFromEnum(registry.Id.TRUNK)][1]);
    try t.expectEqual(@as(u64, 1), rec.served[@intFromEnum(registry.Id.TRUNK)][1]);
    var buf: [4096]u8 = undefined;
    const line = registry.unloadLine(&rec, &buf);
    try t.expect(std.mem.indexOf(u8, line, "LM_HEAD fell back[TurboNAX refuses the narrow GEMM: the dense head serves x2]") != null);
    try t.expect(std.mem.indexOf(u8, line, "TRUNK fell back[") != null);
}

// ── tests ──

const testing = std.testing;

/// Inkling 2 Mini's text shapes with a DFlash2 drafter and the settings `env` resolves to; the bank formats unread
/// (a stub parse).
fn mini(env: []const []const u8, dflash2: bool) !Config {
    var c: Config = undefined;
    c.vocab_size = 201024;
    c.hidden_size = 2304;
    c.num_hidden_layers = 24;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.d_rel = 16;
    c.rel_extent = 8192;
    c.sliding_window = 512;
    c.sconv_kernel = 4;
    c.global = @splat(false);
    c.num_experts = 128;
    c.top_k = 8;
    c.moe_intermediate_size = 1152;
    c.core_start = 6;
    c.core_end = 18;
    c.passes = 3;
    c.quant = .{};
    c.loopcd = .{};
    c.vision = .{};
    c.draft = null;
    c.banks = @splat(.{});
    c.banks_read = false;
    c.hint8_rf = null;
    c.dflash2 = if (dflash2) config.readDflash2(config.dflash2_release, 2304, 48) else null;
    c.settings = switch (registry.resolve(env)) {
        .ok => |s| s,
        .refused => return error.TestUnexpectedResult,
    };
    return c;
}

/// One NVFP4 bank's bytes at Mini's shapes: 4-bit codes and a byte scale per 16.
fn nvfp4Bytes(n: u64, k: u64, e: u64) u64 {
    return e * (n * k / 2 + n * k / 16);
}

/// One MXFP8 bank's bytes: 8-bit codes and a byte scale per 32.
fn mxfp8Bytes(n: u64, k: u64, e: u64) u64 {
    return e * (n * k + n * k / 32);
}

/// The release pack's expert formats (`hf_quant_config.json`): NVFP4 in layers 0-19, MXFP8 in layers 20-23.
fn releaseFormats(c: *Config) void {
    const e: u64 = c.num_experts;
    const h: u64 = c.hidden_size;
    const i: u64 = c.moe_intermediate_size;
    for (0..c.num_hidden_layers) |li| {
        const fp8 = li >= 20;
        c.banks[li] = .{
            .gate_up = if (fp8) .wide else .nvfp4,
            .down = if (fp8) .wide else .nvfp4,
            .packed_bytes = if (fp8) mxfp8Bytes(2 * i, h, e) + mxfp8Bytes(h, i, e) else nvfp4Bytes(2 * i, h, e) + nvfp4Bytes(h, i, e),
        };
    }
    c.banks_read = true;
    // The release names ModelOpt, so its quantization block is empty (quant.bits == 0).
    c.quant = .{};
}

test "mlx-free: load plan: the slot store drops a sequence's entries on its reset, adoption and cancel, and refuses past the price" {
    const Free = struct {
        var freed: u32 = 0;
        fn f(_: u32) void {
            freed += 1;
        }
    };
    var st: SlotStore(u32, Free.f) = .{ .bytes_per_key = 100 };
    defer st.deinit();
    const slot: usize = 0x1000;
    // No epoch yet (no sequence started): nothing is kept.
    try testing.expect(!st.put(slot, 3, 256, 0, 1, 2, 10));
    // A prompt at position 0 starts a sequence; a later chunk finds the keys its first chunk kept.
    st.bump(slot);
    try testing.expect(st.put(slot, 3, 256, 0, 1, 2, 256 * 100));
    try testing.expect(st.find(slot, 3, 256, 0) != null);
    try testing.expect(st.find(slot, 4, 256, 0) == null);
    try testing.expect(st.find(slot + 1, 3, 256, 0) == null);
    // Past the plan's price: refused, released.
    const before = Free.freed;
    try testing.expect(!st.put(slot, 5, 256, 0, 7, 8, 256 * 100 + 1));
    try testing.expectEqual(before + 2, Free.freed);
    // Each event that starts another sequence on the slot (a reset at position 0, a request that adopts a prefix, a
    // cancel followed by the slot's next request, a decode that ends the prompt) bumps its epoch: the entry is gone.
    for (0..3) |_| {
        try testing.expect(st.put(slot, 3, 256, 0, 1, 2, 256 * 100));
        try testing.expect(st.find(slot, 3, 256, 0) != null);
        st.bump(slot);
        try testing.expect(st.find(slot, 3, 256, 0) == null);
    }
}

test "mlx-free: load plan: a bank's class is the one rule for the parse and the load" {
    // The release's NVFP4 bank as its headers give it: codes [E, 2304, 1152 bytes] (288 words), scales [E, 2304, 144].
    try testing.expectEqual(BankClass.nvfp4, bankClass(bankFromGeometry(288, 144, true, false, 2304)));
    // Its MXFP8 bank: codes [E, 2304, 2304 bytes] (576 words), scales [E, 2304, 72].
    try testing.expectEqual(BankClass.wide, bankClass(bankFromGeometry(576, 72, true, false, 2304)));
    // mlx-lm's affine 4-bit, group 64: narrow (widened, no scratch); affine 8-bit: wide; no scales: dense, wide.
    try testing.expectEqual(BankClass.narrow, bankClass(bankFromGeometry(288, 36, false, true, 2304)));
    try testing.expectEqual(BankClass.wide, bankClass(bankFromGeometry(576, 36, false, true, 2304)));
    try testing.expectEqual(BankClass.wide, bankClass(bankFromGeometry(1152, 0, false, false, 2304)));
    // The loader's view of a bank: the same rule on the same facts.
    try testing.expectEqual(BankClass.nvfp4, bankClass(.{ .mode = .nvfp4, .bits = 4, .group = 16 }));
    try testing.expectEqual(BankClass.wide, bankClass(.{ .mode = .mxfp8, .bits = 8, .group = 32 }));
    try testing.expectEqual(BankClass.narrow, bankClass(.{ .mode = .mxfp4, .bits = 4, .group = 32 }));
    // A layer is wide only when both banks are, NVFP4 only when both are.
    try testing.expectEqual(BankClass.narrow, layerClass(.wide, .nvfp4));
    try testing.expectEqual(BankClass.unknown, layerClass(.unknown, .wide));
}

test "mlx-free: load plan: the release pack's formats bill its seven widened layers, which the old bill priced at 0" {
    var c = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    releaseFormats(&c);
    const l = Load.decide(&c, .{});
    try testing.expect(l.native_moe and l.formats_known);
    // Layers 0-5 and 18 widen (the first seven non-core NVFP4 layers), 20-23 convert in place, 19 and the core stay packed.
    for (0..24) |i| {
        const want: ExpertBuild = if (i < 6 or i == 18) .widened else if (i >= 20) .converted else .kept;
        try testing.expectEqual(want, l.layers[i].experts);
    }
    try testing.expectEqual(@as(u32, 7), l.widened);
    try testing.expectEqual(@as(u32, 4), l.converted);
    // Each widened layer adds its int8 copy less its NVFP4 banks (1.02 GB less 573 MB); MXFP8 layers add nothing.
    const rf = layerRfBytes(&c);
    const nv = nvfp4Bytes(2304, 2304, 128) + nvfp4Bytes(2304, 1152, 128);
    try testing.expectEqual(@as(u64, 1_021_575_168), rf);
    try testing.expectEqual(@as(u64, 448_266_240), rf - nv);
    try testing.expectEqual(7 * (rf - nv), l.layersBytes());
    // The old bill counted widened layers only when the pack-level quant.bits was 1..4: 0 here (review B1).
    try testing.expectEqual(@as(u8, 0), c.quant.bits);
    // The bill: the widened layers, the resident core scratch (PRECONV=ready, scope core: the 12 NVFP4 core layers),
    // the copies; the peak is one MXFP8 layer converting.
    try testing.expectEqual(@as(u32, 12), l.scratch.core_layers);
    try testing.expectEqual(Lifetime.resident, l.scratch.core_life);
    try testing.expectEqual(7 * (rf - nv) + 12 * rf + l.copies.total(), l.extraBytes());
    try testing.expectEqual(mxfp8Bytes(2304, 2304, 128) + mxfp8Bytes(2304, 1152, 128), l.peakBytes());
    try testing.expect(l.extraBytes() >= 7 * (rf - nv) + 12 * rf);
}

test "mlx-free: load plan: a hint8-rf pack's int8 banks are read as they are: no copy, no transient, and nothing left to convert" {
    var c = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    releaseFormats(&c);
    // The pack carries the eleven layers the release's int8 preset builds (0-5 and 18 widened, 20-23 converted).
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 18, 20, 21, 22, 23 }) |li| {
        c.banks[li].gate_up = .rf_pack;
        c.banks[li].down = .rf_pack;
    }
    c.hint8_rf = .{};
    const l = Load.decide(&c, .{});
    for (0..24) |i| {
        const pack = i < 6 or i == 18 or i >= 20;
        try testing.expectEqual(if (pack) ExpertBuild.pack_rf else ExpertBuild.kept, l.layers[i].experts);
        try testing.expectEqual(@as(u64, 0), l.layers[i].netBytes());
        try testing.expectEqual(@as(u64, 0), l.layers[i].convertPeak());
    }
    try testing.expectEqual(@as(u32, 0), l.widened);
    try testing.expectEqual(@as(u32, 0), l.converted);
    try testing.expectEqual(@as(u64, 0), l.layersBytes());
    try testing.expect(l.packRefusal(&c) == null);
    // The release's bill holds the copies; the pack's does not (its shards carry them).
    var r = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    releaseFormats(&r);
    const lr = Load.decide(&r, .{});
    try testing.expect(lr.extraBytes() - l.extraBytes() == lr.layersBytes());
    // A pack missing one converted layer (20, MXFP8): the plan would convert it, so the load refuses; one missing a
    // widened layer (5, NVFP4) keeps it packed (the pack widens nothing at load), as layer 19 is.
    c.banks[20] = r.banks[20];
    const short = Load.decide(&c, .{});
    try testing.expect(short.packRefusal(&c) != null);
    c.banks[20] = .{ .gate_up = .rf_pack, .down = .rf_pack };
    c.banks[5] = r.banks[5];
    try testing.expectEqual(ExpertBuild.kept, Load.decide(&c, .{}).layers[5].experts);
    // A layer with one bank from the pack and one from the release is not served half from the pack.
    try testing.expectEqual(BankClass.unknown, layerClass(.rf_pack, .nvfp4));
    try testing.expectEqual(BankClass.rf_pack, layerClass(.rf_pack, .rf_pack));
    // Without NAX the pack has no path: refused by name.
    c.banks[5] = .{ .gate_up = .rf_pack, .down = .rf_pack };
    const no_nax = Load.decide(&c, .{ .nax = false });
    try testing.expect(no_nax.packRefusal(&c) != null);
    // Another pack: never refused here.
    try testing.expect(lr.packRefusal(&r) == null);
}

test "mlx-free: load plan: a stub parse (no bank formats) bills the most the load can build" {
    const c = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    const l = Load.decide(&c, .{});
    try testing.expect(!l.formats_known);
    const rf = layerRfBytes(&c);
    // Seven non-core layers priced as widened at their whole copy, every core layer with a scratch.
    try testing.expectEqual(@as(u32, 7), l.widened);
    try testing.expectEqual(7 * rf, l.layersBytes());
    try testing.expectEqual(@as(u32, 12), l.scratch.core_layers);
    // At least what the release pack's formats bill.
    var r = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    releaseFormats(&r);
    const lr = Load.decide(&r, .{});
    try testing.expect(l.extraBytes() >= lr.extraBytes());
    try testing.expect(l.peakBytes() >= lr.peakBytes());
    // The exact preset converts nothing and bills only the copies every load makes.
    const x = try mini(&.{}, true);
    const lx = Load.decide(&x, .{});
    try testing.expectEqual(@as(u64, 0), lx.layersBytes());
    try testing.expectEqual(@as(u64, 0), lx.peakBytes());
    try testing.expectEqual(lx.copies.router_bf16 + lx.copies.rel + lx.copies.gate_up_aux, lx.extraBytes());
}

test "mlx-free: load plan: the scratch's lifetime and bytes for each PRECONV and MOE_SCRATCH_SCOPE value" {
    const scopes = [_][]const u8{ "core", "chunk", "all" };
    const preconvs = [_][]const u8{ "off", "upfront", "staggered", "cadence", "load", "ready" };
    inline for (scopes) |sc| inline for (preconvs) |pc| {
        errdefer std.debug.print("the failing case: MOE_SCRATCH_SCOPE={s} PRECONV={s}\n", .{ sc, pc });
        // Each case's entries are comptime text: no buffer is shared between them.
        var c = try mini(&.{
            registry.prefix ++ "PRESET=int8",
            registry.prefix ++ "MOE_SCRATCH_SCOPE=" ++ sc,
            registry.prefix ++ "PRECONV=" ++ pc,
        }, true);
        releaseFormats(&c);
        const l = Load.decide(&c, .{});
        const s = l.scratch;
        const rf = layerRfBytes(&c);
        const keeps = comptime (std.mem.eql(u8, pc, "load") or std.mem.eql(u8, pc, "ready"));
        const all = comptime std.mem.eql(u8, sc, "all");
        const chunk = comptime std.mem.eql(u8, sc, "chunk");
        // The case resolved as written: a failure below is then the policy's, not the case's.
        try testing.expectEqual(@field(ScratchScope, sc), s.scope);
        try testing.expectEqual(@field(Preconv, pc), s.preconv);
        try testing.expect(s.takes);
        // The 12 NVFP4 core layers; under scope all also layer 19, the one non-core NVFP4 layer left packed.
        try testing.expectEqual(@as(u32, 12), s.core_layers);
        try testing.expectEqual(@as(u32, if (all) 1 else 0), s.noncore_layers);
        const want_core: Lifetime = if (chunk) .per_chunk else if (keeps) .resident else .until_step;
        // The rule at compile time (the compiler's evaluation) and at run time, then what decide stored.
        comptime std.debug.assert(Load.lifetimes(@field(ScratchScope, sc), @field(Preconv, pc), 12, 0)[0] == want_core);
        const at_run = Load.lifetimes(s.scope, s.preconv, s.core_layers, s.noncore_layers);
        if (at_run[0] != want_core or s.core_life != want_core) {
            std.debug.print("scope {s} ({d}, settings {d}) preconv {s} ({d}, settings {d}) core_layers {d}: rule at run time {s}, decide stored {s}, want {s}\n", .{ @tagName(s.scope), @intFromEnum(s.scope), c.settings.get(.MOE_SCRATCH_SCOPE), @tagName(s.preconv), @intFromEnum(s.preconv), c.settings.get(.PRECONV), s.core_layers, @tagName(at_run[0]), @tagName(s.core_life), @tagName(want_core) });
        }
        // The old form, the call's result stored straight into the load it reads through `&l`: if only this differs,
        // the cause was the aliased result location, not the rule.
        var aliased = l;
        aliased.scratch = Load.scratchFor(&c, &aliased);
        if (aliased.scratch.core_life != want_core) std.debug.print("aliased store gives {s} (want {s}) for scope {s} preconv {s}\n", .{ @tagName(aliased.scratch.core_life), @tagName(want_core), sc, pc });
        try testing.expectEqual(want_core, at_run[0]);
        try testing.expectEqual(want_core, s.core_life);
        try testing.expectEqual(@as(Lifetime, if (!all) .none else if (keeps) .resident else .per_call), s.noncore_life);
        try testing.expectEqual(keeps, s.keepsAcrossSteps());
        try testing.expectEqual(chunk and !keeps, s.freesEachChunk());
        try testing.expectEqual(std.mem.eql(u8, pc, "load"), s.at_load);
        try testing.expectEqual(std.mem.eql(u8, pc, "ready"), s.at_ready);
        // Resident scratch is in the extra bytes, the rest in the forward's peak: every byte is billed either way
        // (the old bill priced only load and ready).
        const resident: u64 = (if (s.core_life == .resident) 12 * rf else 0) + (if (s.noncore_life == .resident) rf else 0);
        const forward: u64 = (if (s.core_life != .resident) 12 * rf else 0) + (if (all and s.noncore_life != .resident) rf else 0);
        try testing.expectEqual(resident, s.residentBytes());
        try testing.expectEqual(forward, s.forwardBytes());
        try testing.expect(l.extraBytes() + l.peakBytes() >= 12 * rf);
    };
    // Scope off: no scratch, nothing billed for it.
    var o = try mini(&.{ registry.prefix ++ "PRESET=int8", registry.prefix ++ "PRECONV=off", registry.prefix ++ "MOE_SCRATCH_SCOPE=off" }, true);
    releaseFormats(&o);
    const lo = Load.decide(&o, .{});
    try testing.expect(!lo.scratch.takes);
    try testing.expectEqual(@as(u64, 0), lo.scratch.residentBytes() + lo.scratch.forwardBytes());
}

test "mlx-free: load plan: a build after the load is admitted within its item and refused past it" {
    var c = try mini(&.{ registry.prefix ++ "LM_HEAD=cached", registry.prefix ++ "PRESET=int8" }, false);
    c.draft = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .intermediate = 2, .window = 2, .block = 2, .rank = 1, .tap_count = 2 };
    const l = Load.decide(&c, .{});
    try testing.expectEqual(Head.lazy_rf, l.head);
    const prev = serving;
    defer serve(prev);
    serve(l);
    try testing.expect(admit(.lazy_head, l.copies.lazy_head) == null);
    const why = admit(.lazy_head, 1) orelse return error.TestUnexpectedResult;
    try testing.expect(std.mem.indexOf(u8, why, "lazy_head") != null);
    // A scratch layer released makes room for the next.
    try testing.expect(admit(.core_scratch, l.scratch.coreBytes()) == null);
    try testing.expect(admit(.core_scratch, l.scratch.layer_bytes) != null);
    released(.core_scratch, l.scratch.layer_bytes);
    try testing.expect(admit(.core_scratch, l.scratch.layer_bytes) == null);
    // No load serving: nothing to check.
    serve(null);
    try testing.expect(admit(.vision, 1 << 40) == null);
}

test "mlx-free: load plan: accel:false reaches the head, the drafter and the vision copies, and the served list says so" {
    const c = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    const on = Load.decide(&c, .{});
    try testing.expect(on.native_trunk and on.native_moe and on.head == .native_rf);
    const off = Load.decide(&c, .{ .accel = false });
    try testing.expect(!off.native_trunk and !off.native_moe and off.head == .dense and off.head_mode == .off);
    try testing.expectEqual(Hint8Mode.off, off.dflash_mode);
    try testing.expectEqual(Hint8Mode.off, off.vision_mode);
    try testing.expect(off.pf.inert != null);
    try testing.expectEqual(@as(u64, 0), off.layersBytes() + off.scratch.residentBytes() + off.peakBytes());
    var buf: [24]registry.Served = undefined;
    for (off.served(&c, .{ .accel = false }, true, false, &.{}, &buf)) |e| {
        if (e.id == .TRUNK or e.id == .LM_HEAD or e.id == .MOE) try testing.expect(e.declined and e.v == 0);
    }
    // Without the drafter (the bundled mtp head in the pack), the cached head is the lazy copy, served and named.
    var nd = try mini(&.{registry.prefix ++ "LM_HEAD=cached"}, false);
    nd.draft = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .intermediate = 2, .window = 2, .block = 2, .rank = 1, .tap_count = 2 };
    const lz = Load.decide(&nd, .{});
    try testing.expectEqual(Head.lazy_rf, lz.head);
    try testing.expectEqual(Hint8Mode.cached, lz.head_mode);
}

test "mlx-free: load plan: what serves is reported, and an explicit value that does not serve refuses" {
    var line: [4096]u8 = undefined;
    // TRUNK=cached explicit on a machine without NAX: refused by name, not served as the packed trunk.
    const c = try mini(&.{registry.prefix ++ "TRUNK=cached"}, true);
    const f: Facts = .{ .nax = false };
    const l = Load.decide(&c, f);
    var buf: [24]registry.Served = undefined;
    const r = registry.compare(&c.settings, l.served(&c, f, true, false, &.{}, &buf), l.loadFacts(&c, f, 0, true), &line);
    try testing.expect(r.refused != null);
    try testing.expect(std.mem.indexOf(u8, r.refused.?, "NAX") != null);
    // The int8 preset on that machine: inert, named on the line.
    const p = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    const lp = Load.decide(&p, f);
    const rp = registry.compare(&p.settings, lp.served(&p, f, true, false, &.{}, &buf), lp.loadFacts(&p, f, 0, true), &line);
    try testing.expect(rp.refused == null);
    try testing.expect(std.mem.indexOf(u8, rp.line, "TRUNK=off[asked cached") != null);
    // DFLASH=cached explicit with the drafter: served as the int8 drafter.
    const d = try mini(&.{registry.prefix ++ "DFLASH=cached"}, true);
    const ld = Load.decide(&d, .{});
    try testing.expectEqual(Hint8Mode.cached, ld.dflash_mode);
    // DFLASH=cached explicit without a drafter in the pack: refused.
    const nd = try mini(&.{registry.prefix ++ "DFLASH=cached"}, false);
    const lnd = Load.decide(&nd, .{});
    try testing.expect(registry.compare(&nd.settings, lnd.served(&nd, .{}, true, false, &.{}, &buf), lnd.loadFacts(&nd, .{}, 0, false), &line).refused != null);
}

test "mlx-free: load plan: per-use heads, the vision tower and the bundled drafter's MARKOV_Q8 report what serves" {
    var buf: [24]registry.Served = undefined;
    var line: [4096]u8 = undefined;
    // LM_HEAD=otf on NAX: quantized at each use, named.
    const h = try mini(&.{registry.prefix ++ "LM_HEAD=otf"}, true);
    const lh = Load.decide(&h, .{});
    try testing.expectEqual(Head.per_use, lh.head);
    try testing.expectEqual(Hint8Mode.otf, lh.head_mode);
    const rh = registry.compare(&h.settings, lh.served(&h, .{}, true, false, &.{}, &buf), lh.loadFacts(&h, .{}, 0, true), &line);
    try testing.expect(rh.refused == null);
    try testing.expect(std.mem.indexOf(u8, rh.line, "LM_HEAD=otf(quantized at each use)") != null);
    // VISION=otf_rf on a pack whose tower did not load: refused by name.
    const v = try mini(&.{registry.prefix ++ "VISION=otf_rf"}, true);
    const lv = Load.decide(&v, .{});
    const rv = registry.compare(&v.settings, lv.served(&v, .{}, false, false, &.{}, &buf), lv.loadFacts(&v, .{}, 0, true), &line);
    try testing.expect(rv.refused != null and std.mem.indexOf(u8, rv.refused.?, "vision tower") != null);
    // MARKOV_Q8=1 with the DFlash2 drafter serving: the bundled drafter's fold does not run, refused by name.
    const mk = try mini(&.{registry.prefix ++ "MARKOV_Q8=1"}, true);
    const lm = Load.decide(&mk, .{});
    try testing.expect(registry.compare(&mk.settings, lm.served(&mk, .{}, true, false, &.{}, &buf), lm.loadFacts(&mk, .{}, 0, true), &line).refused != null);
}

test "mlx-free: load plan: WIDEN_NONCORE serves the count the load built, and a build off the plan is refused" {
    var c = try mini(&.{registry.prefix ++ "PRESET=int8"}, true);
    releaseFormats(&c);
    const l = Load.decide(&c, .{});
    var buf: [24]registry.Served = undefined;
    var line: [4096]u8 = undefined;
    const good: Built = .{ .widened = 7, .converted = 4, .layers = l.layersBytes() };
    try testing.expect(l.checkBuilt(&good) == null);
    const rep = registry.compare(&c.settings, l.served(&c, .{}, true, false, &good, &buf), l.loadFacts(&c, .{}, 0, true), &line);
    try testing.expect(rep.refused == null);
    try testing.expect(std.mem.indexOf(u8, rep.line, "WIDEN_NONCORE=7(built)") != null);
    // A load that widened one layer fewer than priced, built past the price, or met another format, is refused.
    try testing.expect(l.checkBuilt(&.{ .widened = 6, .converted = 4 }) != null);
    try testing.expect(l.checkBuilt(&.{ .widened = 7, .converted = 4, .layers = l.layersBytes() + 1 }) != null);
    try testing.expect(l.checkBuilt(&.{ .widened = 7, .converted = 4, .mismatch = 20 }) != null);
    // WIDEN_NONCORE=12 set on a pack with 8 non-core NVFP4 layers: 8 built, refused by name.
    var w = try mini(&.{ registry.prefix ++ "PRESET=int8", registry.prefix ++ "WIDEN_NONCORE=12" }, true);
    releaseFormats(&w);
    const lw = Load.decide(&w, .{});
    try testing.expectEqual(@as(u32, 8), lw.widened);
    const rw = registry.compare(&w.settings, lw.served(&w, .{}, true, false, &.{ .widened = 8, .converted = 4 }, &buf), lw.loadFacts(&w, .{}, 0, true), &line);
    try testing.expect(rw.refused != null and std.mem.indexOf(u8, rw.refused.?, "WIDEN_NONCORE") != null);
}

test "mlx-free: load plan: a batched draft's narrow threshold (DFLASH_BATCH_NARROW_MIN_M) never moves a one-lane draft's routing" {
    const t = std.testing;
    const scope = registry.testScope();
    defer scope.end();
    const sv = testServing(test_int8);
    defer sv.end();
    registry.testSet(.DFLASH, "cached");
    // auto: every lane count routes by DFLASH_NARROW_MIN_M.
    for ([_]usize{ 1, 2, 4, 8 }) |lanes| try t.expectEqual(heldRf(.dflash).narrow_min, dflashRf(lanes).narrow_min);
    registry.testInt(.DFLASH_BATCH_NARROW_MIN_M, 9);
    // One lane (and a count past the batched draft's 8) keeps the drafter's own threshold, at every row count.
    for ([_]usize{ 1, 9 }) |lanes| {
        try t.expectEqual(heldRf(.dflash).narrow_min, dflashRf(lanes).narrow_min);
        for (0..65) |m| try t.expectEqual(heldRf(.dflash).path(@intCast(m)), dflashRf(lanes).path(@intCast(m)));
    }
    for ([_]usize{ 2, 4, 8 }) |lanes| try t.expectEqual(@as(u32, 9), dflashRf(lanes).narrow_min);
}

test "mlx-free: load plan: SlotStore separates K and V entries by kind and doubles kcacheStatePerToken under RELNAX_VCACHE" {
    const H = struct {
        var frees: usize = 0;
        fn freeU64(x: u64) void {
            _ = x;
            frees += 1;
        }
    };
    const Store = SlotStore(u64, H.freeU64);
    H.frees = 0;
    var st: Store = .{ .bytes_per_key = 132 };
    defer st.deinit();
    st.bump(1);
    // K and V kinds coexist for the same (cache, visit) without clobbering, and >64 entries fit in 128 slots.
    try testing.expect(st.put(1, 0, 32, 0x001, 10, 11, 32 * 132));
    try testing.expect(st.put(1, 0, 32, 0x10000, 20, 21, 32 * 129));
    try testing.expectEqual(@as(u64, 10), st.find(1, 0, 32, 0x001).?.a);
    try testing.expectEqual(@as(u64, 20), st.find(1, 0, 32, 0x10000).?.a);
    try testing.expectEqual(@as(usize, 0), H.frees);
    for (1..40) |v| {
        try testing.expect(st.put(1, @intCast(v), 32, 0x001, v * 2, v * 2 + 1, 32 * 132));
        try testing.expect(st.put(1, @intCast(v), 32, 0x10000, v * 2 + 1000, v * 2 + 1001, 32 * 129));
    }
    try testing.expectEqual(@as(u64, 20), st.find(1, 0, 32, 0x10000).?.a);
    st.bump(1);
    try testing.expect(st.find(1, 0, 32, 0x001) == null);
    try testing.expect(st.find(1, 0, 32, 0x10000) == null);

    var k_only = try mini(&.{ registry.prefix ++ "RELNAX_Q8=62", registry.prefix ++ "RELNAX_KCACHE=1" }, false);
    k_only.global[0] = true;
    var kv = try mini(&.{
        registry.prefix ++ "RELNAX_Q8=62",
        registry.prefix ++ "RELNAX_KCACHE=1",
        registry.prefix ++ "RELNAX_PV_Q8_FAST=1",
        registry.prefix ++ "RELNAX_VCACHE=1",
    }, false);
    kv.global[0] = true;
    const k_tok = kcacheStatePerToken(&k_only);
    try testing.expect(k_tok > 0);
    try testing.expectEqual(k_tok * 2, kcacheStatePerToken(&kv));
}
