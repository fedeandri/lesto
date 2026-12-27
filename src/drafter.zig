//! Gemma 4 assistant drafter — speculative-decoding head.
//!
//! Mirrors upstream Python at
//! `mlx-vlm/speculative/drafters/gemma4_assistant/{gemma4_assistant,masked_embedder,masks}.py`.
//!
//! Mechanism:
//!   1. Drafter input per step: `concat([target.embed(prev_tok) * sqrt(target.hidden), h_prev], -1)`
//!      — shape `[1, 1, 2*backbone_hidden]`.
//!   2. `pre_projection` projects 5120 → drafter hidden 256.
//!   3. 4 cross-attention DecoderLayers (`kv_shared_only=True` — no K/V projections,
//!      no own KV cache; each layer reads layer-type-matching K/V from target).
//!   4. `model.norm` + `post_projection` → 2560 (next-step h_prev).
//!   5. Masked LM head (centroid-routed top-K sparse logits) → token logits.
//!
//! Position is constant across all `block_size - 1` drafter steps in a round.
//! Q rotates at the last cached token's position (`cache.step` before it, kept by
//! LESTO_DRAFTER_CACHE_VIEW_OFF=1); K is already RoPE'd by target.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const transformer_mod = @import("transformer.zig");
const io_util = @import("io_util.zig");
const decode_attn_onerow = @import("decode_attn_onerow_served.zig");
const drafter_ahead = @import("drafter_ahead.zig");
const low_rank_head = @import("drafter_low_rank_head.zig");

const Weights = model_mod.Weights;
const ModelConfig = model_mod.ModelConfig;
const Transformer = transformer_mod.Transformer;
const KVCache = transformer_mod.KVCache;

/// `model_type` strings that identify a Gemma 4 assistant drafter
/// checkpoint. `gemma4_assistant` is the original per-target flavor
/// (E2B/E4B/26B-A4B/31B). `gemma4_unified_assistant` ships with the 12B
/// drafter and is a unified architecture spanning dense + MoE targets.
/// Mirrors the Swift-side `DownloadManager.drafterModelTypes` set — keep
/// both in lockstep when adding a new drafter family.
const supported_drafter_model_types = [_][]const u8{
    "gemma4_assistant",
    "gemma4_unified_assistant",
};

/// Default block_size used when neither `--draft-block-size` nor the per-target
/// auto-detect table picks a value. 4 = 3 drafter forwards + 1 verify token,
/// matches vLLM PR #41745's default for E4B/26B-A4B.
pub const DEFAULT_BLOCK_SIZE: u32 = 4;

/// Per-target block_size recommendation. Mirrors vLLM PR #41745
/// (Google's reference Gemma 4 assistant-drafter implementation):
///
///   E2B    (dense, ~30 layers):    2
///   E4B    (dense, ~42 layers):    4
///   26B-A4B (MoE,   ~30 layers):   3   (the drafter's measured best on this target, with the gate off)
///   31B    (dense, ~60 layers):    8   ← bigger model amortizes verify cost
///   default Gemma 4:                4
///   non-Gemma 4:                    4   (drafter rejects non-Gemma4 anyway)
///
/// Heuristic: dense models with deep stacks benefit from bigger blocks because
/// the verify forward's cost is dominated by per-token weight reads (~linear in
/// layer count) and the drafter's per-step cost is fixed; the larger the verify
/// budget the more we amortize that fixed cost. MoE stays small because
/// expert-routing variance lowers per-draft acceptance.
///
/// We tested block_size=2 on 26B-A4B-MoE to halve the verify-forward expert-
/// load penalty (S=2 → up to 16 experts vs 32 at S=4). Echo did improve
/// (~+19%), but creative decode regressed ~-27% because the runtime
/// acceptance gate trips on per-draft probability — at block_size=2 the
/// single draft per round has high enough acceptance (~50%) to stay above
/// the 0.50 threshold even on creative content, so the gate never fires and
/// drafter overhead bleeds into every round. bs=4's averaging across 3
/// drafts pulls the per-draft below 0.50 on creative and lets the gate
/// disable drafter cleanly.
///
/// That measurement predates the row-exact verify that is now the default on
/// the MoE target. With it, block 2 (one draft a round) beat block 3 only while
/// the runtime gate stayed on: at two drafts a round the gate's 5-round warm-up
/// stops drafting on requests that later accept well. With the gate off by
/// default at two or more drafts a round (`drafterNoGate`), block 3 decodes
/// faster than block 2 with identical replies, so the MoE default is 3.
/// `--draft-block-size` still overrides it.
///
/// `target_config.num_hidden_layers` is the actual decoder depth; the
/// model-size proxy is more reliable than parsing nominal parameter counts
/// out of the model dir name.
pub fn recommendedBlockSize(target_config: *const ModelConfig) u32 {
    const is_gemma4 = std.mem.eql(u8, target_config.model_type, "gemma4");
    if (!is_gemma4) return DEFAULT_BLOCK_SIZE;

    if (target_config.isMoe()) {
        // 26B-A4B (the only Gemma 4 MoE today). 3 (two drafts a round, gate off) is the drafter's measured
        // best on this target with the row-exact verify (see doc-comment above).
        return 3;
    }

    // Dense Gemma 4: pick based on depth. E2B has ~30 layers, E4B ~42, 31B ~60.
    // Cutoffs chosen to match vLLM PR #41745's per-model table.
    const layers = target_config.num_hidden_layers;
    if (layers >= 56) return 8;     // 31B class
    if (layers >= 36) return 4;     // E4B class
    return 2;                       // E2B class (and smaller)
}

/// Returns null when the startup conditions known at `resolveBlockSize` allow
/// draft-ahead to run, or a short fixed reason when they rule it out.
pub fn draftAheadInactiveReason(
    block: u32,
    cache_view_off: bool,
    onerow_on: bool,
    sdpa_override_set: bool,
    gpu_arch: ?[]const u8,
) ?[]const u8 {
    if (block != 3) return "block size is not 3";
    if (cache_view_off) return "LESTO_DRAFTER_CACHE_VIEW_OFF=1";
    if (!onerow_on) return "LESTO_DECODE_ATTN_ONEROW=0";
    if (sdpa_override_set) return "MLX_SDPA_BLOCKS or MLX_SDPA_D512_MIN_KL is set";
    const arch = gpu_arch orelse return "unsupported GPU architecture";
    if (arch.len == 0 or arch[arch.len - 1] != 's') return "unsupported GPU architecture";
    return null;
}

fn draftAheadStartupReason(block: u32) ?[]const u8 {
    var arch_buf: [128]u8 = undefined;
    const gpu_arch: ?[]const u8 = if (mlx.noGpuBackend()) null else transformer_mod.gpuArchitecture(&arch_buf);
    const cache_view_off = drafter_cache_view_off_cached orelse envIsOne("LESTO_DRAFTER_CACHE_VIEW_OFF");
    const onerow_on = decode_attn_onerow.test_on orelse decode_attn_onerow.switchOnFrom(std.c.getenv("LESTO_DECODE_ATTN_ONEROW"));
    const sdpa_override = std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null;
    return draftAheadInactiveReason(block, cache_view_off, onerow_on, sdpa_override, gpu_arch);
}

/// The block size a Gemma 4 assistant drafter serves: an explicit
/// `--draft-block-size` wins as given; otherwise the per-target recommendation
/// (`recommendedBlockSize`). The scheduler sets `drafter_block_size` from this.
pub fn resolveBlockSize(target_config: *const ModelConfig, cli_block_size: u32, explicit: bool) u32 {
    const block = if (explicit) cli_block_size else recommendedBlockSize(target_config);
    // The scheduler resolves the actual served block just after a successful bind.
    if (draftAheadOn() and !draft_ahead_logged) {
        draft_ahead_logged = true;
        if (draftAheadStartupReason(block)) |reason| {
            log.info("[draft-ahead] inactive: {s}\n", .{reason});
        } else {
            log.info("[draft-ahead] on block={d}\n", .{block});
        }
    }
    return block;
}

pub const LayerType = enum {
    sliding_attention,
    full_attention,

    pub fn fromString(s: []const u8) !LayerType {
        if (std.mem.eql(u8, s, "sliding_attention")) return .sliding_attention;
        if (std.mem.eql(u8, s, "full_attention")) return .full_attention;
        return error.UnknownLayerType;
    }
};

pub const RopeKind = enum {
    /// Standard RoPE — fixed `theta`, full rotation across head_dim.
    default,
    /// Proportional RoPE — per-frequency scaling table; full layers in
    /// gemma-4-E4B drafter use this (partial_rotary_factor=0.25).
    proportional,
};

pub const DrafterRopeConfig = struct {
    kind: RopeKind = .default,
    theta: f32 = 10000.0,
    /// Used only when kind == .proportional.
    partial_rotary_factor: f32 = 0.25,
};

pub const DrafterConfig = struct {
    backbone_hidden_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    head_dim: u32,
    /// 0 → same as `head_dim`. 512 for E4B drafter (full layer).
    global_head_dim: u32 = 0,
    intermediate_size: u32,
    sliding_window: u32,
    layer_types: []LayerType, // owned
    rope_sliding: DrafterRopeConfig,
    rope_full: DrafterRopeConfig,
    rms_norm_eps: f32,
    vocab_size: u32,
    tie_word_embeddings: bool,
    use_ordered_embeddings: bool,
    num_centroids: u32,
    centroid_top_k: u32,
    block_size: u32 = 4,

    pub fn deinit(self: *DrafterConfig, allocator: std.mem.Allocator) void {
        allocator.free(self.layer_types);
    }

    pub fn layerHeadDim(self: *const DrafterConfig, layer_idx: u32) u32 {
        if (layer_idx >= self.layer_types.len) return self.head_dim;
        if (self.layer_types[layer_idx] == .full_attention and self.global_head_dim > 0) {
            return self.global_head_dim;
        }
        return self.head_dim;
    }
};

/// Per-layer drafter weights. Cross-attention only — no K/V projections.
/// Linear weights are stored pre-transposed as `[in, out]` so `step()` can
/// use plain `mlx_matmul(out, x, w_t)` instead of paying a transpose per call.
pub const DrafterLayer = struct {
    layer_type: LayerType,
    head_dim: u32,
    n_heads: u32,

    // RMS norms
    input_norm: mlx.mlx_array,
    post_attn_norm: mlx.mlx_array,
    pre_ff_norm: mlx.mlx_array,
    post_ff_norm: mlx.mlx_array,

    // Q-only attention (q_w pre-transposed)
    q_w_t: mlx.mlx_array, // [hidden, n_heads*head_dim]
    q_norm: mlx.mlx_array,
    o_w_t: mlx.mlx_array, // [n_heads*head_dim, hidden]

    // MLP (pre-transposed)
    gate_w_t: mlx.mlx_array, // [hidden, intermediate]
    up_w_t: mlx.mlx_array, // [hidden, intermediate]
    down_w_t: mlx.mlx_array, // [intermediate, hidden]

    layer_scalar: mlx.mlx_array, // [1]

    // LESTO_DRAFTER_LAYERS_4BIT=1: the same projections kept 4-bit; null serves the dense ones.
    q_q4: ?QLin = null,
    o_q4: ?QLin = null,
    gate_q4: ?QLin = null,
    up_q4: ?QLin = null,
    down_q4: ?QLin = null,
};

/// Centroid-routed sparse LM head. Mirrors `MaskedEmbedder` in
/// `masked_embedder.py`. Scores num_centroids clusters, picks top-K,
/// materializes K * (vocab/num_centroids) token logits densely, scatters
/// back into a dense `[B, L, vocab]` tensor with `min(selected_logits) − 1`
/// at non-selected positions.
pub const MaskedEmbedding = struct {
    /// `centroids.weight` pre-transposed → `[hidden, num_centroids]`.
    centroids_w_t: mlx.mlx_array,
    /// `token_ordering` reshaped to `[num_centroids, vocab_per_centroid]` (i32).
    ordering_2d: mlx.mlx_array,
    num_centroids: u32,
    top_k: u32,
    vocab_size: u32,
    vocab_per_centroid: u32,
};

pub const DrafterModel = struct {
    config: DrafterConfig,
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,

    // bf16 weights
    embed_w: mlx.mlx_array, // [vocab, hidden]
    norm_w: mlx.mlx_array, // [hidden]
    pre_proj_w_t: mlx.mlx_array, // [2*backbone, hidden]
    post_proj_w_t: mlx.mlx_array, // [hidden, backbone]

    layers: []DrafterLayer,
    masked: ?MaskedEmbedding,

    /// Reference to target's `embed_tokens` — refcount-shared. Set in `bind`.
    target_embed_w: mlx.mlx_array,
    target_embed_scale: f32,

    /// Proportional-RoPE freqs for layers that use kind=proportional.
    rope_freqs_full: ?mlx.mlx_array = null,

    /// Map: layer_type → target KV-cache layer index. Filled in `bind`.
    target_kv_layer_for_type: [2]?u32 = .{ null, null },

    // Test only: observe the actual SDPA operands before the layer releases its views.
    ring_probe: if (builtin.is_test) ?*@import("draft_ahead_test.zig").RingProbe else void = if (builtin.is_test) null else {},

    /// Optional 4-bit pre/post projections (LESTO_DRAFTER_LAYERS_4BIT=1).
    pre_q4: ?QLin = null,
    post_q4: ?QLin = null,
    /// When a 4-bit tied head is bound, head_idx maps kept rows to token ids.
    /// A null index means all rows are already in vocabulary order.
    head_q4: ?QLin = null,
    head_idx: mlx.mlx_array = .{},
    /// The cheaper greedy pick over head_q4's rows (LESTO_DRAFTER_LOW_RANK_HEAD); null scores the whole head.
    head_low_rank: ?low_rank_head.Head = null,

    pub fn deinit(self: *DrafterModel) void {
        const allocator = self.allocator;
        _ = mlx.mlx_array_free(self.embed_w);
        _ = mlx.mlx_array_free(self.norm_w);
        _ = mlx.mlx_array_free(self.pre_proj_w_t);
        _ = mlx.mlx_array_free(self.post_proj_w_t);

        for (self.layers) |*lw| {
            _ = mlx.mlx_array_free(lw.input_norm);
            _ = mlx.mlx_array_free(lw.post_attn_norm);
            _ = mlx.mlx_array_free(lw.pre_ff_norm);
            _ = mlx.mlx_array_free(lw.post_ff_norm);
            _ = mlx.mlx_array_free(lw.q_w_t);
            _ = mlx.mlx_array_free(lw.q_norm);
            _ = mlx.mlx_array_free(lw.o_w_t);
            _ = mlx.mlx_array_free(lw.gate_w_t);
            _ = mlx.mlx_array_free(lw.up_w_t);
            _ = mlx.mlx_array_free(lw.down_w_t);
            _ = mlx.mlx_array_free(lw.layer_scalar);
            inline for (.{ "q_q4", "o_q4", "gate_q4", "up_q4", "down_q4" }) |f| {
                if (@field(lw, f)) |*q| q.deinit();
            }
        }
        allocator.free(self.layers);
        inline for (.{ "pre_q4", "post_q4", "head_q4" }) |f| {
            if (@field(self, f)) |*q| q.deinit();
        }
        if (self.head_idx.ctx != null) _ = mlx.mlx_array_free(self.head_idx);
        if (self.head_low_rank) |*h| h.deinit();

        if (self.masked) |*m| {
            _ = mlx.mlx_array_free(m.centroids_w_t);
            _ = mlx.mlx_array_free(m.ordering_2d);
        }
        if (self.rope_freqs_full) |f| _ = mlx.mlx_array_free(f);

        self.config.deinit(allocator);
    }

    /// Bind the drafter to a target Transformer. Captures `embed_tokens` (via
    /// refcount) and the `embed_scale`, computes per-layer-type KV mapping,
    /// and validates compatibility:
    ///   - `backbone_hidden_size == target.hidden_size`
    ///   - `vocab_size == target.vocab_size` (token-id alignment — drafter
    ///     samples from a vocab that must match the target's so the verify
    ///     argmax-compare and EOS-id checks make sense)
    ///   - per-layer-type target K/V source layer exists
    ///   - partial dry-run of input-concat + pre_projection succeeds
    ///     (catches embed-lookup / dtype / shape bugs at startup, before
    ///     the first request — the deeper cross-attention path needs a
    ///     populated target K/V cache and is exercised on the first prefill).
    pub fn bind(self: *DrafterModel, target: *Transformer) !void {
        if (self.config.backbone_hidden_size != target.config.hidden_size) {
            log.err("[drafter] config mismatch: backbone_hidden_size={d}, target.hidden_size={d}\n", .{
                self.config.backbone_hidden_size, target.config.hidden_size,
            });
            return error.DrafterTargetMismatch;
        }

        // Vocab-size compatibility. A mismatched vocab means the drafter's
        // sampled token-ids reference a different token table than the
        // target's verify forward — silent corruption otherwise. Most common
        // trigger: trying to pair a Gemma 4 drafter with a non-Gemma target.
        if (self.config.vocab_size != target.config.vocab_size) {
            log.err("[drafter] vocab_size mismatch: drafter={d}, target={d}\n", .{
                self.config.vocab_size, target.config.vocab_size,
            });
            return error.DrafterTargetMismatch;
        }

        // Refcount-share the target's embed_w. The target's emb_w is
        // dequantized to bf16 lazily by the target's own `embedding`; for the
        // drafter input concat we want the same already-dequantized bf16
        // values. The drafter therefore re-runs the target's embedding lookup
        // path through its own copy of `embed_w` (== target's embed weight).
        // Actually simpler: just take the target's emb_w via `mlx_array_set`
        // — same buffer, two refcounts. The drafter dequantizes itself in
        // `embedTargetToken`.
        _ = mlx.mlx_array_free(self.target_embed_w);
        var owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&owned, target.emb_w));
        self.target_embed_w = owned;
        self.target_embed_scale = if (target.emb_scale != null)
            @sqrt(@as(f32, @floatFromInt(target.config.hidden_size)))
        else
            1.0;

        // Per-layer-type KV mapping. We want the *last* target layer of each
        // type within the kv-source region (layers 0..N-num_kv_shared, where
        // num_kv_shared > 0 means the last K layers alias earlier ones).
        const tcfg = &target.config;
        const num_shared = tcfg.num_kv_shared_layers;
        const N = tcfg.num_hidden_layers;
        const kv_source_end: u32 = if (num_shared > 0) N - num_shared else N;
        var saw_sliding: ?u32 = null;
        var saw_full: ?u32 = null;
        var li: u32 = 0;
        while (li < kv_source_end) : (li += 1) {
            if (tcfg.isGlobalLayer(li)) saw_full = li else saw_sliding = li;
        }
        self.target_kv_layer_for_type[@intFromEnum(LayerType.sliding_attention)] = saw_sliding;
        self.target_kv_layer_for_type[@intFromEnum(LayerType.full_attention)] = saw_full;

        for (self.config.layer_types) |lt| {
            if (self.target_kv_layer_for_type[@intFromEnum(lt)] == null) {
                log.err("[drafter] no target layer of type {s} found (target has {d} hidden layers, {d} kv-shared)\n", .{
                    @tagName(lt), N, num_shared,
                });
                return error.DrafterTargetMismatch;
            }
        }

        // Partial dry-run: input concat + pre_projection. Catches embed
        // lookup, dequant, and pre_proj shape/dtype bugs *before* the first
        // request. We can't run the full `step()` here because the
        // cross-attention layers read from `target.cache.entries[…]`, which
        // hasn't been populated yet (no prefill at bind time) and would
        // bail with `error.TargetCacheUninitialized`. The cross-attn path
        // is exercised on the first prefill anyway.
        try self.dryRunInputPath(target);
        try self.drafterQuant4BindHead(target);
    }

    /// Replace the rows and their index together only after both are ready.
    fn replaceQuant4Head(self: *DrafterModel, q: QLin, idx: mlx.mlx_array) void {
        if (self.head_q4) |*old| old.deinit();
        if (self.head_idx.ctx != null) _ = mlx.mlx_array_free(self.head_idx);
        self.head_q4 = q;
        self.head_idx = idx;
        // The projected rows belong to the replaced head.
        if (self.head_low_rank) |*old| old.deinit();
        self.head_low_rank = null;
    }

    /// Unless LESTO_DRAFTER_LOW_RANK_HEAD is 0 or empty, project `rows` (the dense rows behind head_q4, in its order) for the
    /// cheaper greedy pick. Whatever stops it leaves the whole head serving, with one line that says why.
    fn bindLowRankHead(self: *DrafterModel, rows: mlx.mlx_array) void {
        const source = low_rank_head.sourceFrom(std.c.getenv("LESTO_DRAFTER_LOW_RANK_HEAD"));
        if (source == .off) return;
        self.bindLowRankHeadFrom(source, rows);
    }

    pub fn bindLowRankHeadFrom(self: *DrafterModel, source: low_rank_head.Source, rows: mlx.mlx_array) void {
        var why: []const u8 = "";
        // An error still pending from earlier would hide one raised here, and it is not this head's to clear.
        const had_error = mlx.errorPending();
        defer {
            // A failed command buffer reports late: wait for it, so its error is dropped here and not met by a request.
            _ = mlx.mlx_synchronize(self.s);
            mlx.dropLatchedErrorUnless(had_error);
        }
        self.head_low_rank = if (had_error) blk: {
            why = "an earlier MLX error is still pending";
            break :blk null;
        } else self.buildLowRankHead(source, rows, &why) catch |err| blk: {
            why = @errorName(err);
            break :blk null;
        };
        // A draft step has no way back to the whole head, so the pick runs here once before any request relies on it.
        if (self.head_low_rank) |*h| {
            const hq = self.head_q4.?;
            low_rank_head.probe(h, .{ .w = hq.w, .sc = hq.sc, .bi = hq.bi }, self.head_idx, @intCast(self.config.vocab_size), self.s) catch |err| {
                why = switch (err) {
                    error.TokenOutsideVocabulary, error.MaskedTokenDrawn => "its kernels pick a wrong token on this GPU",
                    else => "its kernels do not run on this GPU",
                };
                h.deinit();
                self.head_low_rank = null;
            };
        }
        if (self.head_low_rank) |h| {
            log.info("[drafter-low-rank-head] on: {d} rows projected on {d} directions, {d} rescored (LESTO_DRAFTER_LOW_RANK_HEAD={s})\n", .{ h.rows, low_rank_head.DIRECTIONS, low_rank_head.RESCORED, source.name() });
        } else {
            log.warn("[drafter-low-rank-head] off, the whole head serves: {s} (LESTO_DRAFTER_LOW_RANK_HEAD={s})\n", .{ why, source.name() });
        }
    }

    fn buildLowRankHead(self: *DrafterModel, source: low_rank_head.Source, rows: mlx.mlx_array, why: *[]const u8) !?low_rank_head.Head {
        const s = self.s;
        const shape = mlx.getShape(rows);
        if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) {
            why.* = "it needs the GPU";
            return null;
        }
        if (shape.len != 2 or shape[1] != low_rank_head.HIDDEN or !low_rank_head.rowsServed(shape[0])) {
            why.* = "this drafter's head has another shape";
            return null;
        }
        const projection = low_rank_head.projectionOf(source, why) orelse return null;
        errdefer _ = mlx.mlx_array_free(projection);
        const n = shape[0];
        var pf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pf);
        try mlx.check(mlx.mlx_astype(&pf, projection, .float32, s));
        const parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        // Projected in float32 a slice at a time, so the whole head never sits in memory as float32.
        const slice_rows: c_int = 32768;
        var lo: c_int = 0;
        while (lo < n) : (lo += slice_rows) {
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_slice(&part, rows, &.{ lo, 0 }, 2, &.{ @min(lo + slice_rows, n), low_rank_head.HIDDEN }, 2, &.{ 1, 1 }, 2, s));
            var wide = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wide);
            try mlx.check(mlx.mlx_astype(&wide, part, .float32, s));
            var y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_matmul(&y, wide, pf, s));
            var narrow = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(narrow);
            try mlx.check(mlx.mlx_astype(&narrow, y, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(narrow));
            try mlx.check(mlx.mlx_vector_array_append_value(parts, narrow));
        }
        var all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(all);
        try mlx.check(mlx.mlx_concatenate_axis(&all, parts, 0, s));
        var q = try quantizeRows(all, s);
        errdefer q.deinit();
        try low_rank_head.gpuSettled(s);
        return .{ .projection = projection, .low = .{ .w = q.w, .sc = q.sc, .bi = q.bi }, .rows = n };
    }

    /// A target's Latin keep list takes precedence over the full-vocabulary default.
    /// As in latinHeadScatterFull, the cut head keeps every other id at -1e30.
    fn drafterQuant4BindHead(self: *DrafterModel, target: *Transformer) !void {
        // An explicit keep list never falls back to another head; every skip below is an error with it
        const keep_path = drafterKeepListKeepPath();
        if (!drafterQuant4Head(target.config.isMoe())) {
            if (keep_path != null) {
                log.err("[drafter-keep-list] LESTO_DRAFTER_HEAD_KEEP_LIST needs LESTO_DRAFTER_HEAD_4BIT=1\n", .{});
                return error.DrafterKeepListNeedsHead;
            }
            return;
        }
        if (self.masked != null or !self.config.tie_word_embeddings) {
            log.warn("[drafter-4bit] head arm skipped: the drafter's head is not the tied embedding\n", .{});
            if (keep_path != null) return error.DrafterKeepListNoTiedHead;
            return;
        }
        switch (drafterQuant4HeadRows(target.latin_head_idx.ctx != null, keep_path != null)) {
            .full_vocab => {
                const q = try quantizeRows(self.embed_w, self.s);
                self.replaceQuant4Head(q, .{});
                if (!drafter_quant4_head_full_vocab_logged) {
                    drafter_quant4_head_full_vocab_logged = true;
                    log.info("[drafter-4bit] head: {d} rows of the tied embedding, the whole vocabulary, 4-bit group 64 (LESTO_DRAFTER_HEAD_4BIT_FULL_VOCAB)\n", .{mlx.getShape(self.embed_w)[0]});
                }
                self.bindLowRankHead(self.embed_w);
                return;
            },
            .skip => {
                log.warn("[drafter-4bit] head arm skipped: the target carries no Latin keep list\n", .{});
                if (keep_path != null) return error.DrafterKeepListNoLatinList;
                return;
            },
            .latin => {},
        }
        // LESTO_DRAFTER_HEAD_KEEP_LIST=<path> names a shorter keep list (a .npy of ascending uint32 ids, each in the
        // target's Latin list); the head then holds only those rows, and the scatter keeps every other id at -1e30.
        var keep_own = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(keep_own);
        if (keep_path) |p| try drafterKeepListLoadKeep(&keep_own, p, target.latin_head_idx, self.config.vocab_size);
        const keep: mlx.mlx_array = if (keep_path != null) keep_own else target.latin_head_idx;
        var cut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cut);
        try mlx.check(mlx.mlx_take_axis(&cut, self.embed_w, keep, 0, self.s));
        var q = try quantizeRows(cut, self.s);
        errdefer q.deinit();
        var idx = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_array_set(&idx, keep));
        self.replaceQuant4Head(q, idx);
        if (keep_path) |p| {
            log.info("[drafter-keep-list] head: {d} rows of the keep list {s}, 4-bit group 64 (LESTO_DRAFTER_HEAD_KEEP_LIST)\n", .{ mlx.getShape(cut)[0], std.mem.span(p) });
        } else {
            log.info("[drafter-4bit] head: {d} Latin rows of the tied embedding, 4-bit group 64 (LESTO_DRAFTER_HEAD_4BIT=1)\n", .{mlx.getShape(cut)[0]});
        }
        self.bindLowRankHead(cut);
    }

    /// Run the input-concat + pre_projection portion of `step()` with a
    /// stub `target_hidden = zeros([1,1,backbone_hidden])` and prev_token = 1
    /// (a benign in-vocab id; vocab matched above). Validates the resulting
    /// `[1, 1, drafter.hidden_size]` shape and frees all temporaries.
    fn dryRunInputPath(self: *DrafterModel, target: *Transformer) !void {
        const tok_embed = try embedTargetToken(self, target, 1);
        defer _ = mlx.mlx_array_free(tok_embed);

        // Zeros stub for target_hidden. bf16 to match the embed dtype.
        var stub_hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stub_hidden);
        const stub_shape = [_]c_int{ 1, 1, @intCast(self.config.backbone_hidden_size) };
        try mlx.check(mlx.mlx_zeros(&stub_hidden, &stub_shape, 3, .bfloat16, self.s));

        var inputs_embeds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inputs_embeds);
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, tok_embed);
            _ = mlx.mlx_vector_array_append_value(vec, stub_hidden);
            try mlx.check(mlx.mlx_concatenate_axis(&inputs_embeds, vec, 2, self.s));
        }

        const projected = try linFn(inputs_embeds, self.pre_proj_w_t, self.pre_q4, self.s);
        defer _ = mlx.mlx_array_free(projected);

        // Force eval to surface any deferred shape/dtype errors here, not
        // on the first user request.
        try mlx.check(mlx.mlx_array_eval(projected));

        const out_shape = mlx.getShape(projected);
        if (out_shape.len != 3 or out_shape[2] != @as(c_int, @intCast(self.config.hidden_size))) {
            log.err("[drafter] dry-run: pre_proj output shape unexpected (got [{d}, {d}, {d}], expected [1, 1, {d}])\n", .{
                if (out_shape.len > 0) out_shape[0] else 0,
                if (out_shape.len > 1) out_shape[1] else 0,
                if (out_shape.len > 2) out_shape[2] else 0,
                self.config.hidden_size,
            });
            return error.DrafterTargetMismatch;
        }
    }
};

// ── Configuration parsing ──

pub fn parseConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !DrafterConfig {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);

    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);

    var read_buf: [4096]u8 = undefined;
    var reader_state = file.reader(io, &read_buf);
    const content = try reader_state.interface.allocRemaining(allocator, .limited(1 << 20));
    defer allocator.free(content);

    return parseConfigFromJson(allocator, content);
}

pub fn parseConfigFromJson(allocator: std.mem.Allocator, content: []const u8) !DrafterConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const model_type = if (root.get("model_type")) |v| v.string else "";
    const is_supported_drafter = blk: {
        for (supported_drafter_model_types) |t| {
            if (std.mem.eql(u8, model_type, t)) break :blk true;
        }
        break :blk false;
    };
    if (!is_supported_drafter) {
        log.err("[drafter] unsupported drafter model_type='{s}' (expected one of: gemma4_assistant, gemma4_unified_assistant)\n", .{model_type});
        return error.UnsupportedDrafterArch;
    }

    const backbone = if (root.get("backbone_hidden_size")) |v| @as(u32, @intCast(v.integer)) else 0;
    if (backbone == 0) return error.MissingBackboneHiddenSize;

    const num_centroids: u32 = if (root.get("num_centroids")) |v| @intCast(v.integer) else 0;
    const top_k: u32 = if (root.get("centroid_intermediate_top_k")) |v| @intCast(v.integer) else 0;
    const use_ordered: bool = if (root.get("use_ordered_embeddings")) |v| v.bool else false;
    const tie: bool = if (root.get("tie_word_embeddings")) |v| v.bool else true;

    const tc_val = root.get("text_config") orelse return error.MissingTextConfig;
    const tc = tc_val.object;

    const hidden_size: u32 = if (tc.get("hidden_size")) |v| @intCast(v.integer) else 0;
    const num_layers: u32 = if (tc.get("num_hidden_layers")) |v| @intCast(v.integer) else 0;
    const n_heads: u32 = if (tc.get("num_attention_heads")) |v| @intCast(v.integer) else 0;
    const head_dim: u32 = if (tc.get("head_dim")) |v| @intCast(v.integer) else 0;
    const global_head_dim: u32 = if (tc.get("global_head_dim")) |v| @intCast(v.integer) else 0;
    const intermediate: u32 = if (tc.get("intermediate_size")) |v| @intCast(v.integer) else 0;
    const sliding: u32 = if (tc.get("sliding_window")) |v| @intCast(v.integer) else 0;
    const vocab_size: u32 = if (tc.get("vocab_size")) |v| @intCast(v.integer) else 0;
    const eps_val = tc.get("rms_norm_eps") orelse return error.MissingRmsNormEps;
    const eps: f32 = jsonFloat(eps_val);
    if (hidden_size == 0 or num_layers == 0 or n_heads == 0 or head_dim == 0 or vocab_size == 0)
        return error.IncompleteTextConfig;

    const lt_val = tc.get("layer_types") orelse return error.MissingLayerTypes;
    const lt_arr = switch (lt_val) {
        .array => |a| a,
        else => return error.InvalidLayerTypes,
    };
    if (lt_arr.items.len != num_layers) {
        log.err("[drafter] layer_types length {d} != num_hidden_layers {d}\n", .{ lt_arr.items.len, num_layers });
        return error.LayerTypesLengthMismatch;
    }
    const layer_types = try allocator.alloc(LayerType, num_layers);
    errdefer allocator.free(layer_types);
    for (lt_arr.items, 0..) |elem, i| {
        const name = switch (elem) {
            .string => |s| s,
            else => return error.InvalidLayerTypeEntry,
        };
        layer_types[i] = try LayerType.fromString(name);
    }

    var rope_sliding: DrafterRopeConfig = .{ .kind = .default, .theta = 10000.0 };
    var rope_full: DrafterRopeConfig = .{ .kind = .default, .theta = 10000.0 };
    if (tc.get("rope_parameters")) |rp_val| {
        if (rp_val == .object) {
            if (rp_val.object.get("sliding_attention")) |slid| if (slid == .object) {
                if (slid.object.get("rope_theta")) |t| rope_sliding.theta = jsonFloat(t);
            };
            if (rp_val.object.get("full_attention")) |full| if (full == .object) {
                if (full.object.get("rope_theta")) |t| rope_full.theta = jsonFloat(t);
                if (full.object.get("rope_type")) |rt| if (rt == .string) {
                    if (std.mem.eql(u8, rt.string, "proportional")) rope_full.kind = .proportional;
                };
                if (full.object.get("partial_rotary_factor")) |pf| {
                    rope_full.partial_rotary_factor = jsonFloat(pf);
                }
            };
        }
    }

    return DrafterConfig{
        .backbone_hidden_size = backbone,
        .hidden_size = hidden_size,
        .num_hidden_layers = num_layers,
        .num_attention_heads = n_heads,
        .head_dim = head_dim,
        .global_head_dim = global_head_dim,
        .intermediate_size = intermediate,
        .sliding_window = sliding,
        .layer_types = layer_types,
        .rope_sliding = rope_sliding,
        .rope_full = rope_full,
        .rms_norm_eps = eps,
        .vocab_size = vocab_size,
        .tie_word_embeddings = tie,
        .use_ordered_embeddings = use_ordered,
        .num_centroids = num_centroids,
        .centroid_top_k = top_k,
        .block_size = 4,
    };
}

fn jsonFloat(v: std.json.Value) f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => 0.0,
    };
}

// ── Helpers ──

/// Take ownership of a weight by refcount-share. The original is freed when
/// `Weights.deinit` runs; the returned array survives independently.
fn ownWeight(w: *const Weights, key: []const u8) !mlx.mlx_array {
    const arr = w.get(key) orelse {
        log.err("[drafter] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingDrafterWeight;
    };
    var owned = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&owned, arr));
    return owned;
}

/// Like `ownWeight`, but a QUANTIZED weight (packed u32 + `.scales` sibling)
/// is dequantized to dense bf16 at load — the drafter's forward is plain bf16
/// matmuls, so a packed weight crashes the first one (issue #109). Params
/// re-solve per weight from the packed geometry against the KNOWN in-dim,
/// since QAT checkpoints mix bit widths per layer.
fn ownWeightDense(w: *const Weights, key: []const u8, in_dim: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const suffix = ".weight";
    if (!std.mem.endsWith(u8, key, suffix)) return ownWeight(w, key);
    const base = key[0 .. key.len - suffix.len];
    var sibling_buf: [256]u8 = undefined;
    const scales = w.get(try std.fmt.bufPrint(&sibling_buf, "{s}.scales", .{base})) orelse
        return ownWeight(w, key);

    const raw = w.get(key) orelse {
        log.err("[drafter] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingDrafterWeight;
    };
    if (mlx.mlx_array_dtype(scales) == .uint8) {
        // fp-mode (mxfp/nvfp) scales would silently mis-dequantize as affine.
        log.err("[drafter] non-affine quantized drafter checkpoint not supported ({s})\n", .{key});
        return error.UnsupportedDrafterQuant;
    }
    const qp = transformer_mod.affineParamsFromGeometry(raw, scales, in_dim) orelse {
        log.err("[drafter] unsupported quantized geometry for {s} (in_dim={d})\n", .{ key, in_dim });
        return error.UnsupportedDrafterQuant;
    };
    const biases = w.get(try std.fmt.bufPrint(&sibling_buf, "{s}.biases", .{base})) orelse mlx.mlx_array_new();

    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_dequantize(
        &out,
        raw,
        scales,
        biases,
        mlx.mlx_optional_int.some(@intCast(qp.group_size)),
        mlx.mlx_optional_int.some(@intCast(qp.bits)),
        qp.mode.cstr(),
        .{}, // global_scale
        .{ .value = .bfloat16, .has_value = true },
        s,
    ));
    return out;
}

/// Pre-transpose a 2-D weight stored as `[out, in]` to `[in, out]` so
/// `mlx_matmul(y, x, w_t)` computes `y = x @ w.T`. Frees the input array.
/// `in_dim` is the weight's LOGICAL input dim, for the quantized-checkpoint
/// dequant in `ownWeightDense`.
fn ownAndTranspose2D(w: *const Weights, key: []const u8, in_dim: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = try ownWeightDense(w, key, in_dim, s);
    defer _ = mlx.mlx_array_free(raw);
    var transposed = mlx.mlx_array_new();
    const perm = [_]c_int{ 1, 0 };
    try mlx.check(mlx.mlx_transpose_axes(&transposed, raw, &perm, 2, s));
    return transposed;
}

fn freeAll(arrs: []const mlx.mlx_array) void {
    for (arrs) |a| _ = mlx.mlx_array_free(a);
}

// ── A 4-bit drafter and tied head ──

/// Affine 4-bit, group 64: the scheme of mlx-vlm's `nn.quantize(drafter, 64, 4)`.
pub const DRAFTER_QUANT4_GROUP: c_int = 64;
pub const DRAFTER_QUANT4_BITS: c_int = 4;

/// A weight kept quantized as `[out, in]` rows: packed uint32, scales and biases.
pub const QLin = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,

    pub fn deinit(self: *QLin) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.sc);
        _ = mlx.mlx_array_free(self.bi);
    }
};

/// The draft step's scalars (the target embed scale, the GeGLU constants) are bf16 arrays, as the
/// target's own (`bf16Scalar` in transformer.zig), so a bf16 activation stays bf16. A float32 scalar array promotes it to
/// float32, and every later dense matmul then promotes its bf16 weight too. LESTO_DRAFTER_BF16_SCALARS_OFF=1 keeps the float32 scalars.
pub fn drafterBf16ScalarsOn() bool {
    const raw = std.c.getenv("LESTO_DRAFTER_BF16_SCALARS_OFF") orelse return true;
    return std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0");
}

/// A scalar for the draft step: bf16, or float32 under LESTO_DRAFTER_BF16_SCALARS_OFF=1.
fn stepScalar(val: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const f = mlx.mlx_array_new_float(val);
    if (!drafterBf16ScalarsOn()) return f;
    defer _ = mlx.mlx_array_free(f);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&b, f, .bfloat16, s));
    return b;
}

var drafter_quant4_layers_cached: ?EnvValue = null;
var drafter_quant4_head_cached: ?EnvValue = null;
var drafter_quant4_head_full_vocab_cached: ?EnvValue = null;
var drafter_quant4_head_full_vocab_logged: bool = false;

/// Every drafter projection (pre and post projection, q, o, gate, up, down) runs 4-bit: on for a drafter on the MoE target
/// unless LESTO_DRAFTER_LAYERS_4BIT=0; a dense target keeps it off unless the variable is 1.
pub fn drafterQuant4Layers(target_is_moe: bool) bool {
    const env = drafter_quant4_layers_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_LAYERS_4BIT");
        drafter_quant4_layers_cached = e;
        break :blk e;
    };
    return switchOn(env, target_is_moe);
}

/// The keep list's path, or null when LESTO_DRAFTER_HEAD_KEEP_LIST is unset or empty.
fn drafterKeepListKeepPath() ?[*:0]const u8 {
    const raw = std.c.getenv("LESTO_DRAFTER_HEAD_KEEP_LIST") orelse return null;
    if (raw[0] == 0) return null;
    return raw;
}

/// Every id of `keep` (ascending) is in `latin` (ascending); both are walked once.
fn drafterKeepListIsSubset(keep: []const u32, latin: []const u32) bool {
    var j: usize = 0;
    for (keep) |id| {
        while (j < latin.len and latin[j] < id) j += 1;
        if (j == latin.len or latin[j] != id) return false;
        j += 1;
    }
    return true;
}

/// Load the keep list (a .npy, 1-D uint32, ascending, in range; `validateKeepList`, as the target's own list
/// is checked) on the CPU stream and require it to be a subset of the target's Latin list. Any failure stops the bind: a
/// run that asked for a shorter head never serves the full one silently.
fn drafterKeepListLoadKeep(out: *mlx.mlx_array, path: [*:0]const u8, latin: mlx.mlx_array, vocab: u32) !void {
    const cs = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cs);
    try mlx.check(mlx.mlx_load(out, path, cs));
    try transformer_mod.validateKeepList(out.*, vocab);
    try mlx.check(mlx.mlx_array_eval(latin));
    if (mlx.mlx_array_dtype(latin) != .uint32) return error.DrafterKeepListLatinDtype;
    const kn = mlx.mlx_array_size(out.*);
    const ln = mlx.mlx_array_size(latin);
    const kd = (mlx.mlx_array_data_uint32(out.*) orelse return error.DrafterKeepListUnreadable)[0..kn];
    const ld = (mlx.mlx_array_data_uint32(latin) orelse return error.DrafterKeepListUnreadable)[0..ln];
    if (kn >= ln or !drafterKeepListIsSubset(kd, ld)) {
        log.err("[drafter-keep-list] keep list {s} is not a strict subset of the target's Latin list ({d} ids against {d})\n", .{ std.mem.span(path), kn, ln });
        return error.DrafterKeepListNotSubset;
    }
}

test "drafterKeepListIsSubset walks two ascending lists" {
    try std.testing.expect(drafterKeepListIsSubset(&.{ 2, 5 }, &.{ 1, 2, 3, 5, 8 }));
    try std.testing.expect(drafterKeepListIsSubset(&.{}, &.{ 1, 2 }));
    try std.testing.expect(!drafterKeepListIsSubset(&.{ 2, 4 }, &.{ 1, 2, 3, 5, 8 }));
    try std.testing.expect(!drafterKeepListIsSubset(&.{9}, &.{ 1, 2, 3, 5, 8 }));
    try std.testing.expect(!drafterKeepListIsSubset(&.{ 2, 2 }, &.{ 1, 2, 3 }));
}

/// The 4-bit tied head: on for a drafter on the MoE target unless
/// LESTO_DRAFTER_HEAD_4BIT=0; a dense target keeps it off unless the variable is 1.
pub fn drafterQuant4Head(target_is_moe: bool) bool {
    const env = drafter_quant4_head_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_HEAD_4BIT");
        drafter_quant4_head_cached = e;
        break :blk e;
    };
    return switchOn(env, target_is_moe);
}

const Quant4HeadRows = enum { latin, full_vocab, skip };

fn drafterQuant4HeadRows(has_latin: bool, has_keep_path: bool) Quant4HeadRows {
    if (has_latin) return .latin;
    if (has_keep_path) return .skip;
    const env = drafter_quant4_head_full_vocab_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_HEAD_4BIT_FULL_VOCAB");
        drafter_quant4_head_full_vocab_cached = e;
        break :blk e;
    };
    return if (switchOn(env, true)) .full_vocab else .skip;
}

/// Quantize `[rows, in]` (any layout) to 4-bit affine rows, evaluated now so the source can be freed.
fn quantizeRows(w: mlx.mlx_array, s: mlx.mlx_stream) !QLin {
    var wc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wc);
    try mlx.check(mlx.mlx_contiguous(&wc, w, false, s));
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, wc, mlx.mlx_optional_int.some(DRAFTER_QUANT4_GROUP), mlx.mlx_optional_int.some(DRAFTER_QUANT4_BITS), "affine", .{ .ctx = null }, s));
    if (mlx.mlx_vector_array_size(parts) != 3) return error.DrafterQuant4Quantize;
    var q = QLin{ .w = mlx.mlx_array_new(), .sc = mlx.mlx_array_new(), .bi = mlx.mlx_array_new() };
    errdefer q.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&q.w, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q.sc, parts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&q.bi, parts, 2));
    const ev = [_]mlx.mlx_array{ q.w, q.sc, q.bi };
    const vec = mlx.mlx_vector_array_new_data(&ev, ev.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    return q;
}

/// Quantize a pre-transposed `[in, out]` weight back into `[out, in]` rows.
fn quantizeT(w_t: mlx.mlx_array, s: mlx.mlx_stream) !QLin {
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    const perm = [_]c_int{ 1, 0 };
    try mlx.check(mlx.mlx_transpose_axes(&w, w_t, &perm, 2, s));
    return quantizeRows(w, s);
}

/// `x @ w` for a pre-transposed dense weight, or the 4-bit rows when the arm holds them.
fn linFn(x: mlx.mlx_array, w_t: mlx.mlx_array, q: ?QLin, s: mlx.mlx_stream) !mlx.mlx_array {
    const ql = q orelse return matmulFn(x, w_t, s);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out); // a failed op frees its own output
    try mlx.check(mlx.mlx_quantized_matmul(&out, x, ql.w, ql.sc, ql.bi, true, mlx.mlx_optional_int.some(DRAFTER_QUANT4_GROUP), mlx.mlx_optional_int.some(DRAFTER_QUANT4_BITS), "affine", s));
    return out;
}

// ── LESTO_DRAFT_UBENCH_PARTS=1: the draft step's matmuls timed in isolation ──

/// Zeros `[1, 1, n]` bf16: a one-row input of the right width (timing only).
fn draftPartsUbenchZeros(n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var z = mlx.mlx_array_new();
    const sh = [_]c_int{ 1, 1, n };
    try mlx.check(mlx.mlx_zeros(&z, &sh, 3, .bfloat16, s));
    return z;
}

const DRAFT_PARTS_UBENCH_OPS = 32;

/// ms per matmul for `DRAFT_PARTS_UBENCH_OPS` independent one-row products evaluated together (one sync amortized over all of them).
fn draftPartsUbenchTime(tio: std.Io, x: mlx.mlx_array, w_t: mlx.mlx_array, q: ?QLin, s: mlx.mlx_stream) !f64 {
    var outs: [DRAFT_PARTS_UBENCH_OPS]mlx.mlx_array = undefined;
    var ns: u64 = 0;
    for (0..4) |round| {
        var made: usize = 0;
        defer for (outs[0..made]) |o| {
            _ = mlx.mlx_array_free(o);
        };
        var sw = io_util.Stopwatch.init(tio);
        while (made < DRAFT_PARTS_UBENCH_OPS) : (made += 1) outs[made] = try linFn(x, w_t, q, s);
        const vec = mlx.mlx_vector_array_new_data(&outs, made);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        if (round > 0) ns += sw.read(); // round 0 warms the kernel
    }
    return @as(f64, @floatFromInt(ns)) / 1.0e6 / @as(f64, @floatFromInt(3 * DRAFT_PARTS_UBENCH_OPS));
}

/// The three layouts of one dense projection as the loader keeps it: `ownAndTranspose2D` leaves a transposed VIEW of the
/// checkpoint's `[out, in]` rows (strides [1, in]), which MLX's `check_transpose` reads as transposed, so the step already runs
/// the plain gemv kernel (as loaded); the same weight copied to contiguous `[in, out]` (MLX's gemv_t at one row); and 4-bit.
/// Adds each to `acc`.
fn draftPartsUbenchProjection(tio: std.Io, w_t: mlx.mlx_array, s: mlx.mlx_stream, acc: *[3]f64) !void {
    const in_dim = mlx.getShape(w_t)[0];
    const x = try draftPartsUbenchZeros(in_dim, s);
    defer _ = mlx.mlx_array_free(x);
    acc[0] += try draftPartsUbenchTime(tio, x, w_t, null, s);
    var wc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wc);
    try mlx.check(mlx.mlx_contiguous(&wc, w_t, false, s));
    try mlx.check(mlx.mlx_array_eval(wc));
    acc[1] += try draftPartsUbenchTime(tio, x, wc, null, s);
    var q = try quantizeT(w_t, s);
    defer q.deinit();
    acc[2] += try draftPartsUbenchTime(tio, x, w_t, q, s);
}

/// Logs the draft step's matmuls by part: the tied head (dense through the per-step transposed view, as `stepArr` takes
/// it, and 4-bit when bound) and every projection summed over the drafter (pre and post projection plus each
/// layer's q, o, gate, up, down) in its three layouts (`draftPartsUbenchProjection`). What the parts do not cover of a timed draft is attention and glue.
pub fn draftPartsUbenchParts(dp: *DrafterModel) !void {
    const s = dp.s;
    const tio = std.Io.Threaded.global_single_threaded.io();
    const x = try draftPartsUbenchZeros(@intCast(dp.config.hidden_size), s);
    defer _ = mlx.mlx_array_free(x);
    var ew_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ew_t);
    try mlx.check(mlx.mlx_transpose_axes(&ew_t, dp.embed_w, &[_]c_int{ 1, 0 }, 2, s));
    const head_dense = try draftPartsUbenchTime(tio, x, ew_t, null, s);
    const head_q4: f64 = if (dp.head_q4) |hq| try draftPartsUbenchTime(tio, x, .{}, hq, s) else -1;
    var acc = [3]f64{ 0, 0, 0 };
    try draftPartsUbenchProjection(tio, dp.pre_proj_w_t, s, &acc);
    try draftPartsUbenchProjection(tio, dp.post_proj_w_t, s, &acc);
    for (dp.layers) |*lw| {
        inline for (.{ "q_w_t", "o_w_t", "gate_w_t", "up_w_t", "down_w_t" }) |f| try draftPartsUbenchProjection(tio, @field(lw, f), s, &acc);
    }
    const head_scope: []const u8 = if (dp.head_q4 != null and dp.head_idx.ctx == null) "full vocabulary" else "Latin";
    log.info("[draft-parts] head: dense through the transposed view {d:.3} ms, 4-bit {s} {d:.3} ms (-1: not bound)\n", .{ head_dense, head_scope, head_q4 });
    log.info("[draft-parts] projections, {d} layers plus pre and post: dense as loaded (a transposed view, plain gemv) {d:.3} ms, dense contiguous [in, out] (gemv_t) {d:.3} ms, 4-bit {d:.3} ms\n", .{ dp.layers.len, acc[0], acc[1], acc[2] });
}

/// The cut head's `[.., K]` logits scattered into a `[.., vocab]` row, every other id at -1e30.
fn drafterQuant4ScatterHead(yk: mlx.mlx_array, idx: mlx.mlx_array, vocab: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const ys = mlx.getShape(yk);
    var full_shape: [8]c_int = undefined;
    @memcpy(full_shape[0..ys.len], ys);
    full_shape[ys.len - 1] = @intCast(vocab);
    const neg_val: f32 = -1.0e30;
    const one = [_]c_int{1};
    const neg = mlx.mlx_array_new_data(&neg_val, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(neg);
    var full = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(full);
    try mlx.check(mlx.mlx_full(&full, &full_shape, ys.len, neg, mlx.mlx_array_dtype(yk), s));
    var ib = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ib);
    try mlx.check(mlx.mlx_broadcast_to(&ib, idx, ys.ptr, ys.len, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_put_along_axis(&out, full, ib, yk, -1, s));
    return out;
}

// ── Weight loading ──

/// Load a drafter from `model_dir`. After loading, call `bind(target)`.
pub fn loadDrafter(
    io: std.Io,
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    model_dir: []const u8,
    /// whether the target is the MoE model: the 4-bit layers switch defaults on for it only
    target_is_moe: bool,
) !DrafterModel {
    var cfg = try parseConfig(io, allocator, model_dir);
    errdefer cfg.deinit(allocator);

    var weights = try model_mod.loadWeights(io, allocator, model_dir);
    defer weights.deinit();

    if (weights.get("pre_projection.scales") != null) {
        log.info("[drafter] quantized checkpoint - dequantizing to bf16\n", .{});
    }

    // Globals — embed/norm don't need transposing (used in matmul-as-take and rmsnorm).
    const embed_w = try ownWeightDense(&weights, "model.embed_tokens.weight", cfg.hidden_size, s);
    errdefer _ = mlx.mlx_array_free(embed_w);
    const norm_w = try ownWeight(&weights, "model.norm.weight");
    errdefer _ = mlx.mlx_array_free(norm_w);
    const pre_proj_w_t = try ownAndTranspose2D(&weights, "pre_projection.weight", 2 * cfg.backbone_hidden_size, s);
    errdefer _ = mlx.mlx_array_free(pre_proj_w_t);
    const post_proj_w_t = try ownAndTranspose2D(&weights, "post_projection.weight", cfg.hidden_size, s);
    errdefer _ = mlx.mlx_array_free(post_proj_w_t);

    const layers = try allocator.alloc(DrafterLayer, cfg.num_hidden_layers);
    errdefer allocator.free(layers);
    var layers_inited: u32 = 0;
    errdefer {
        var i: u32 = 0;
        while (i < layers_inited) : (i += 1) {
            const lw = &layers[i];
            _ = mlx.mlx_array_free(lw.input_norm);
            _ = mlx.mlx_array_free(lw.post_attn_norm);
            _ = mlx.mlx_array_free(lw.pre_ff_norm);
            _ = mlx.mlx_array_free(lw.post_ff_norm);
            _ = mlx.mlx_array_free(lw.q_w_t);
            _ = mlx.mlx_array_free(lw.q_norm);
            _ = mlx.mlx_array_free(lw.o_w_t);
            _ = mlx.mlx_array_free(lw.gate_w_t);
            _ = mlx.mlx_array_free(lw.up_w_t);
            _ = mlx.mlx_array_free(lw.down_w_t);
            _ = mlx.mlx_array_free(lw.layer_scalar);
            inline for (.{ "q_q4", "o_q4", "gate_q4", "up_q4", "down_q4" }) |f| {
                if (@field(lw, f)) |*q| q.deinit();
            }
        }
    }

    var key_buf: [256]u8 = undefined;
    var li: u32 = 0;
    while (li < cfg.num_hidden_layers) : (li += 1) {
        const lt = cfg.layer_types[li];
        const layer_hd = cfg.layerHeadDim(li);

        layers[li] = .{
            .layer_type = lt,
            .head_dim = layer_hd,
            .n_heads = cfg.num_attention_heads,
            .input_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.input_layernorm.weight", .{li})),
            .post_attn_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.post_attention_layernorm.weight", .{li})),
            .pre_ff_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.pre_feedforward_layernorm.weight", .{li})),
            .post_ff_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.post_feedforward_layernorm.weight", .{li})),
            .q_w_t = try ownAndTranspose2D(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.q_proj.weight", .{li}), cfg.hidden_size, s),
            .q_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.q_norm.weight", .{li})),
            .o_w_t = try ownAndTranspose2D(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.o_proj.weight", .{li}), cfg.num_attention_heads * layer_hd, s),
            .gate_w_t = try ownAndTranspose2D(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.gate_proj.weight", .{li}), cfg.hidden_size, s),
            .up_w_t = try ownAndTranspose2D(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.up_proj.weight", .{li}), cfg.hidden_size, s),
            .down_w_t = try ownAndTranspose2D(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.down_proj.weight", .{li}), cfg.intermediate_size, s),
            .layer_scalar = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.layer_scalar", .{li})),
        };
        layers_inited += 1;
    }

    // Masked LM head
    var masked: ?MaskedEmbedding = null;
    errdefer if (masked) |*m| {
        _ = mlx.mlx_array_free(m.centroids_w_t);
        _ = mlx.mlx_array_free(m.ordering_2d);
    };
    if (cfg.use_ordered_embeddings) {
        if (cfg.num_centroids == 0 or cfg.vocab_size % cfg.num_centroids != 0) {
            log.err("[drafter] invalid centroid config: num_centroids={d}, vocab_size={d}\n", .{ cfg.num_centroids, cfg.vocab_size });
            return error.InvalidCentroidConfig;
        }
        const centroids_w_t = try ownAndTranspose2D(&weights, "masked_embedding.centroids.weight", cfg.hidden_size, s);
        errdefer _ = mlx.mlx_array_free(centroids_w_t);

        const ordering_raw = try ownWeight(&weights, "masked_embedding.token_ordering");
        defer _ = mlx.mlx_array_free(ordering_raw);

        var ordering_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ordering_i32);
        try mlx.check(mlx.mlx_astype(&ordering_i32, ordering_raw, .int32, s));

        const vpc = cfg.vocab_size / cfg.num_centroids;
        const reshape_shape = [_]c_int{ @intCast(cfg.num_centroids), @intCast(vpc) };
        var ordering_2d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&ordering_2d, ordering_i32, &reshape_shape, 2, s));

        masked = .{
            .centroids_w_t = centroids_w_t,
            .ordering_2d = ordering_2d,
            .num_centroids = cfg.num_centroids,
            .top_k = cfg.centroid_top_k,
            .vocab_size = cfg.vocab_size,
            .vocab_per_centroid = vpc,
        };
    }

    // Proportional-RoPE freqs for the full layer (matches transformer.zig:1072-1126).
    var rope_freqs_full: ?mlx.mlx_array = null;
    errdefer if (rope_freqs_full) |f| {
        _ = mlx.mlx_array_free(f);
    };
    if (cfg.rope_full.kind == .proportional) {
        const ghd = if (cfg.global_head_dim > 0) cfg.global_head_dim else cfg.head_dim;
        const rotated_dims: u32 = @intFromFloat(@as(f32, @floatFromInt(ghd)) * cfg.rope_full.partial_rotary_factor);
        const n_rotated: u32 = rotated_dims / 2;
        const n_pad: u32 = (ghd - rotated_dims) / 2;

        var arange_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(arange_arr);
        try mlx.check(mlx.mlx_arange(&arange_arr, 0, @floatFromInt(rotated_dims), 2, .float32, s));

        const ghd_scalar = mlx.mlx_array_new_float(@floatFromInt(ghd));
        defer _ = mlx.mlx_array_free(ghd_scalar);
        var exponents = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(exponents);
        try mlx.check(mlx.mlx_divide(&exponents, arange_arr, ghd_scalar, s));

        const base_scalar = mlx.mlx_array_new_float(cfg.rope_full.theta);
        defer _ = mlx.mlx_array_free(base_scalar);
        var base_pow = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(base_pow);
        try mlx.check(mlx.mlx_power(&base_pow, base_scalar, exponents, s));

        var freqs_arr = mlx.mlx_array_new();
        if (n_pad > 0) {
            const pad_shape = [_]c_int{@intCast(n_pad)};
            const inf_val = mlx.mlx_array_new_float(std.math.inf(f32));
            defer _ = mlx.mlx_array_free(inf_val);
            var inf_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(inf_arr);
            try mlx.check(mlx.mlx_full(&inf_arr, &pad_shape, 1, inf_val, .float32, s));
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, base_pow);
            _ = mlx.mlx_vector_array_append_value(vec, inf_arr);
            try mlx.check(mlx.mlx_concatenate_axis(&freqs_arr, vec, 0, s));
        } else {
            const total_shape = [_]c_int{@intCast(n_rotated + n_pad)};
            try mlx.check(mlx.mlx_reshape(&freqs_arr, base_pow, &total_shape, 1, s));
        }
        rope_freqs_full = freqs_arr;
    }

    // The projections kept 4-bit beside the dense ones (which stay for the off path).
    var pre_q4: ?QLin = null;
    errdefer if (pre_q4) |*q| q.deinit();
    var post_q4: ?QLin = null;
    errdefer if (post_q4) |*q| q.deinit();
    if (drafterQuant4Layers(target_is_moe)) {
        pre_q4 = try quantizeT(pre_proj_w_t, s);
        post_q4 = try quantizeT(post_proj_w_t, s);
        for (layers) |*lw| {
            lw.q_q4 = try quantizeT(lw.q_w_t, s);
            lw.o_q4 = try quantizeT(lw.o_w_t, s);
            lw.gate_q4 = try quantizeT(lw.gate_w_t, s);
            lw.up_q4 = try quantizeT(lw.up_w_t, s);
            lw.down_q4 = try quantizeT(lw.down_w_t, s);
        }
        log.info("[drafter-4bit] layers: pre and post projection and {d} layers' q, o, gate, up, down at 4-bit group 64 (LESTO_DRAFTER_LAYERS_4BIT=1)\n", .{layers.len});
    }

    // Eagerly evaluate all weights so they're materialized on the GPU.
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, embed_w);
        _ = mlx.mlx_vector_array_append_value(eval_vec, norm_w);
        _ = mlx.mlx_vector_array_append_value(eval_vec, pre_proj_w_t);
        _ = mlx.mlx_vector_array_append_value(eval_vec, post_proj_w_t);
        for (layers) |lw| {
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.input_norm);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.post_attn_norm);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.pre_ff_norm);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.post_ff_norm);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.q_w_t);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.q_norm);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.o_w_t);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.gate_w_t);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.up_w_t);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.down_w_t);
            _ = mlx.mlx_vector_array_append_value(eval_vec, lw.layer_scalar);
        }
        if (masked) |m| {
            _ = mlx.mlx_vector_array_append_value(eval_vec, m.centroids_w_t);
            _ = mlx.mlx_vector_array_append_value(eval_vec, m.ordering_2d);
        }
        if (rope_freqs_full) |f| _ = mlx.mlx_vector_array_append_value(eval_vec, f);
        _ = mlx.mlx_eval(eval_vec);
    }

    log.info("[drafter] loaded {d} layers, vocab={d}, hidden={d} → backbone {d}\n", .{
        cfg.num_hidden_layers, cfg.vocab_size, cfg.hidden_size, cfg.backbone_hidden_size,
    });

    return DrafterModel{
        .config = cfg,
        .allocator = allocator,
        .s = s,
        .embed_w = embed_w,
        .norm_w = norm_w,
        .pre_proj_w_t = pre_proj_w_t,
        .post_proj_w_t = post_proj_w_t,
        .layers = layers,
        .masked = masked,
        .target_embed_w = mlx.mlx_array_new(),
        .target_embed_scale = 1.0,
        .rope_freqs_full = rope_freqs_full,
        .pre_q4 = pre_q4,
        .post_q4 = post_q4,
    };
}

// ── Forward step ──

pub const DrafterStepOut = struct {
    /// Logits over the full vocab, `[1, 1, vocab_size]`; null when `token` holds the draw instead. Caller frees.
    logits: mlx.mlx_array = .{},
    /// The greedy draw itself, uint32 `[1, 1]`: only under `Draw.greedy`, and only with a low-rank head. Caller frees.
    token: mlx.mlx_array = .{},
    /// Next-step h_prev — `[1, 1, backbone_hidden_size]`. Caller frees.
    h_prev_next: mlx.mlx_array,
};

/// The first low-rank pick of the process logs once.
var low_rank_head_logged = false;

/// What the caller does with a step: anything with its logits, or only their argmax under a mask of ids never drawn (bool
/// `[vocab]`). Under `greedy` a step may return the token without the logits.
pub const Draw = union(enum) { logits, greedy: ?mlx.mlx_array };

/// Lookup the embedding for a single token id from a quantized weight.
/// Mirrors `Transformer.embedding` but produces a `[1, 1, hidden]` bf16 array
/// for a single token (the drafter only ever embeds one token per step).
fn embedSingleToken(
    embed_w: mlx.mlx_array,
    quant_group_size: u32,
    quant_bits: u32,
    token_id: u32,
    target_hidden_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const id_i32: i32 = @intCast(token_id);
    const id_shape = [_]c_int{1};
    const id_arr = mlx.mlx_array_new_data(&id_i32, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(id_arr);

    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_axis(&taken, embed_w, id_arr, 0, s));

    // Reshape to [1, 1, H]. If embed_w was bf16 (drafter checkpoint), `taken`
    // is already `[1, H]` bf16. If embed_w is quantized (target's emb_w), we
    // can't just reshape — we need to dequantize. The path used here is for
    // the drafter's *own* embed_w, which is bf16, so the reshape suffices.
    _ = quant_group_size;
    _ = quant_bits;

    var out = mlx.mlx_array_new();
    const out_shape = [_]c_int{ 1, 1, @intCast(target_hidden_size) };
    try mlx.check(mlx.mlx_reshape(&out, taken, &out_shape, 3, s));
    return out;
}

/// Embed a single token using the *target's* possibly-quantized embed_w.
/// Returns shape `[1, 1, target.hidden_size]` in bf16.
fn embedTargetToken(
    self: *const DrafterModel,
    target: *Transformer,
    token_id: u32,
) !mlx.mlx_array {
    // Mirror Transformer.embedding (src/transformer.zig:1808): take_axis on each
    // of (w, s, b) by token_id, then dequantize to bf16. The target's emb_w
    // is quantized; emb_s / emb_b are its scales and biases.
    const id_i32: i32 = @intCast(token_id);
    const id_shape = [_]c_int{1};
    const id_arr = mlx.mlx_array_new_data(&id_i32, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(id_arr);
    return embedTargetTokenArr(self, target, id_arr);
}

/// Like `embedTargetToken` but accepts the indexer as a caller-owned mlx_array
/// of shape [1] (int32). Used by the lazy drafter sample chain in
/// `nextDrafter`: each sample step's output (a 1-element argmax) is fed
/// directly to the next step without a CPU sync. The shape and dtype of
/// `id_arr` must match what `mlx_take_axis` expects on `target.emb_w`.
fn embedTargetTokenArr(
    self: *const DrafterModel,
    target: *Transformer,
    id_arr: mlx.mlx_array,
) !mlx.mlx_array {
    const emb = try embedTableRow(self.s, target.emb_w, target.emb_s, target.emb_b, &target.config, id_arr);
    // Owned until returned or freed below (the success paths return after their own free of it).
    errdefer _ = mlx.mlx_array_free(emb);

    // Apply embed_scale (Gemma 4: sqrt(target.hidden_size)).
    if (self.target_embed_scale != 1.0) {
        const sc = try stepScalar(self.target_embed_scale, self.s);
        defer _ = mlx.mlx_array_free(sc);
        var scaled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, emb, sc, self.s));
        _ = mlx.mlx_array_free(emb);
        return scaled;
    }
    return emb;
}

/// Gather one row of a possibly-quantized embed table and return it as
/// `[1, 1, hidden]` bf16, unscaled — the caller applies any embed scale.
/// Embeds target tokens: a DENSE (bf16) table has null-ctx scales
/// and the gathered row IS the embedding (the unconditional emb_s take_axis
/// was a fatal "expected a non-empty mlx_array" at drafter load on bf16
/// targets); a quantized table resolves its OWN params from geometry, never
/// the config globals (mixed-precision checkpoints quantize the table at
/// different bits than the trunk).
fn embedTableRow(
    s: mlx.mlx_stream,
    emb_w: mlx.mlx_array,
    emb_s: mlx.mlx_array,
    emb_b: mlx.mlx_array,
    config: *const ModelConfig,
    id_arr: mlx.mlx_array,
) !mlx.mlx_array {
    const out_shape = [_]c_int{ 1, 1, @intCast(config.hidden_size) };

    var tw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tw);
    try mlx.check(mlx.mlx_take_axis(&tw, emb_w, id_arr, 0, s));

    if (emb_s.ctx == null) {
        var cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, tw, .bfloat16, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out); // owned until returned
        try mlx.check(mlx.mlx_reshape(&out, cast, &out_shape, 3, s));
        return out;
    }

    var ts = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ts);
    try mlx.check(mlx.mlx_take_axis(&ts, emb_s, id_arr, 0, s));

    // Bias-less trunk quant modes (nvfp4 etc.) have a null-ctx emb_b.
    var tb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tb);
    if (emb_b.ctx != null) {
        try mlx.check(mlx.mlx_take_axis(&tb, emb_b, id_arr, 0, s));
    }

    const emb_qp = transformer_mod.computeQuantParams(config, emb_w, emb_s, config.hidden_size);
    var dequant = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dequant);
    try mlx.check(mlx.mlx_dequantize(
        &dequant,
        tw,
        ts,
        tb,
        mlx.mlx_optional_int.some(@intCast(emb_qp.group_size)),
        mlx.mlx_optional_int.some(@intCast(emb_qp.bits)),
        emb_qp.mode.cstr(),
        .{}, // global_scale
        .{ .value = .bfloat16, .has_value = true },
        s,
    ));

    var emb = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(emb); // owned until returned
    try mlx.check(mlx.mlx_reshape(&emb, dequant, &out_shape, 3, s));
    return emb;
}

inline fn rmsNormFn(x: mlx.mlx_array, w: mlx.mlx_array, eps: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out); // a failed op frees its own output
    try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, eps, s));
    return out;
}

inline fn matmulFn(x: mlx.mlx_array, w_t: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out); // a failed op frees its own output
    try mlx.check(mlx.mlx_matmul(&out, x, w_t, s));
    return out;
}

/// Approximate GeGLU (matches `geglu` in upstream gemma4 language.py):
/// `gelu_approx(gate) * up`.
fn geglu(gate: mlx.mlx_array, up: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    // mlx_lm uses `gelu_approx(g) * x`. The `gelu_approx` op exists in mlx-c
    // as `mlx_gelu_approx` (commonly), but our FFI may not expose it — fall
    // back to `0.5 * gate * (1 + tanh(sqrt(2/pi) * (gate + 0.044715 * gate^3)))`.
    // Simpler exact-equivalent path: use `mlx_gelu_fast_approx` if present.
    // For robust correctness we compute manually with mlx ops.
    const c0 = try stepScalar(0.7978845608028654, s); // sqrt(2/pi)
    defer _ = mlx.mlx_array_free(c0);
    const c1 = try stepScalar(0.044715, s);
    defer _ = mlx.mlx_array_free(c1);
    const half = try stepScalar(0.5, s);
    defer _ = mlx.mlx_array_free(half);
    const one = try stepScalar(1.0, s);
    defer _ = mlx.mlx_array_free(one);

    var g3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g3);
    var g_sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sq);
    try mlx.check(mlx.mlx_multiply(&g_sq, gate, gate, s));
    try mlx.check(mlx.mlx_multiply(&g3, g_sq, gate, s));

    var c1_g3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c1_g3);
    try mlx.check(mlx.mlx_multiply(&c1_g3, g3, c1, s));

    var inner = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inner);
    try mlx.check(mlx.mlx_add(&inner, gate, c1_g3, s));

    var inner_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inner_scaled);
    try mlx.check(mlx.mlx_multiply(&inner_scaled, inner, c0, s));

    var tanh_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tanh_out);
    try mlx.check(mlx.mlx_tanh(&tanh_out, inner_scaled, s));

    var one_plus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one_plus);
    try mlx.check(mlx.mlx_add(&one_plus, tanh_out, one, s));

    var half_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(half_g);
    try mlx.check(mlx.mlx_multiply(&half_g, gate, half, s));

    var gelu_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gelu_out);
    try mlx.check(mlx.mlx_multiply(&gelu_out, half_g, one_plus, s));

    var prod = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(prod); // a failed op frees its own output
    try mlx.check(mlx.mlx_multiply(&prod, gelu_out, up, s));
    return prod;
}

// ── Fused draft seams (LESTO_DRAFTER_FUSED_SEAMS=1) ──
//
// A draft runs about 95 small kernels for almost no bytes: per layer five RMS norms, two residual adds, the layer scalar's
// multiply, the ten-op GeGLU chain and the four scalar casts that chain builds on every call. With the switch on:
//   - the attention seam (post-attention norm, residual add, pre-MLP norm) and the MLP seam (post-MLP norm, residual add,
//     layer scalar, then the next layer's input norm or the final norm) each run as one `fusedResidualNorm` dispatch, the
//     target's seam kernel, which rounds where MLX's separate kernels round and keeps their reduction tree;
//   - the GeGLU chain runs as one elementwise kernel that applies the same ten operations in the same order to the same
//     bf16 values, each result held in the activation's type, so every intermediate rounds where the chain's kernels do;
//   - the GeGLU constants are cast once and kept.
// So a draft is meant to be bit-identical to the composed path's (the tests below pin each piece); a seam or kernel that
// declines its inputs (another dtype, a shape it does not take) leaves the composed ops in place. On by default for a drafter on the MoE target (LESTO_DRAFTER_FUSED_SEAMS=0 turns it off).

var drafter_fused_seams_cached: ?EnvValue = null;
/// Test seam: forces the switch without touching the process environment.
pub var drafter_fused_seams_test_force: ?bool = null;
var drafter_fused_seams_logged = [3]bool{ false, false, false };

/// On for a drafter on the MoE target unless LESTO_DRAFTER_FUSED_SEAMS=0 (any value other than 1 is off); a dense
/// target keeps it off unless the variable is 1.
pub fn drafterFusedSeamsOn(target_is_moe: bool) bool {
    if (drafter_fused_seams_test_force) |v| return v;
    const env = drafter_fused_seams_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_FUSED_SEAMS");
        drafter_fused_seams_cached = e;
        break :blk e;
    };
    return switchOn(env, target_is_moe);
}

/// The RMS norm eps as the 0-dim float32 array the seam kernel takes, made once per eps value.
var drafter_eps_arr: mlx.mlx_array = .{ .ctx = null };
var drafter_eps_val: f32 = 0;
fn drafterEpsArr(eps: f32) mlx.mlx_array {
    if (drafter_eps_arr.ctx == null or drafter_eps_val != eps) {
        if (drafter_eps_arr.ctx != null) _ = mlx.mlx_array_free(drafter_eps_arr);
        drafter_eps_arr = mlx.mlx_array_new_float(eps);
        drafter_eps_val = eps;
    }
    return drafter_eps_arr;
}

/// The GeGLU chain's four constants, cast and evaluated once for the dtype `stepScalar` gives (bf16, or float32 under
/// LESTO_DRAFTER_BF16_SCALARS_OFF=1). Borrowed: never freed by the caller.
const GegluConsts = struct { c0: mlx.mlx_array, c1: mlx.mlx_array, half: mlx.mlx_array, one: mlx.mlx_array };
var geglu_consts: ?GegluConsts = null;
var geglu_consts_bf16: bool = true;
fn gegluConsts(s: mlx.mlx_stream) !GegluConsts {
    // kept per scalar mode: `stepScalar` reads LESTO_DRAFTER_BF16_SCALARS_OFF on every call (Codex round 1)
    const bf16 = drafterBf16ScalarsOn();
    if (geglu_consts) |c| {
        if (geglu_consts_bf16 == bf16) return c;
        for ([_]mlx.mlx_array{ c.c0, c.c1, c.half, c.one }) |a| _ = mlx.mlx_array_free(a);
        geglu_consts = null;
    }
    const c0 = try stepScalar(0.7978845608028654, s);
    errdefer _ = mlx.mlx_array_free(c0);
    const c1 = try stepScalar(0.044715, s);
    errdefer _ = mlx.mlx_array_free(c1);
    const half = try stepScalar(0.5, s);
    errdefer _ = mlx.mlx_array_free(half);
    const one = try stepScalar(1.0, s);
    errdefer _ = mlx.mlx_array_free(one);
    for ([_]mlx.mlx_array{ c0, c1, half, one }) |a| try mlx.check(mlx.mlx_array_eval(a));
    geglu_consts = .{ .c0 = c0, .c1 = c1, .half = half, .one = one };
    geglu_consts_bf16 = bf16;
    return geglu_consts.?;
}

/// The chain `geglu` builds, as one kernel: the same operations on the same operands in the same order, each result
/// stored in T (the activation's type), so each rounds where the separate kernels round. `metal::precise::tanh` as MLX's
/// Tanh.
const GEGLU_FUSED_SOURCE =
    \\    uint i = thread_position_in_grid.x;
    \\    T g = gate[i];
    \\    T g_sq = g * g;
    \\    T g3 = g_sq * g;
    \\    T c1_g3 = g3 * c1;
    \\    T inner = g + c1_g3;
    \\    T inner_scaled = inner * c0;
    \\    T tanh_out = metal::precise::tanh(inner_scaled);
    \\    T one_plus = tanh_out + one;
    \\    T half_g = g * hf;
    \\    T gelu_out = half_g * one_plus;
    \\    out[i] = gelu_out * up[i];
;
var geglu_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
// keyed on the whole output shape, which the config holds (Codex round 1: [1, 1, n] and [1, n] share a count)
const GegluCfgKey = struct { ndim: usize, shape: [8]c_int, dtype: mlx.mlx_dtype };
var geglu_fused_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var geglu_fused_cfg_key: GegluCfgKey = .{ .ndim = 0, .shape = @splat(0), .dtype = .bfloat16 };

/// `geglu(gate, up)` in one dispatch, or null (the caller keeps the chain) when the operands are not one shape and one
/// float dtype with the constants in that dtype too (the chain would promote).
fn gegluFused(gate: mlx.mlx_array, up: mlx.mlx_array, k: GegluConsts, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(gate);
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(up) != dt) return null;
    for ([_]mlx.mlx_array{ k.c0, k.c1, k.half, k.one }) |c| {
        // 0-d: MLX binds a 0-d input as a scalar reference (metal_kernel.cpp:103), which the source reads unsubscripted
        if (mlx.mlx_array_dtype(c) != dt or mlx.mlx_array_ndim(c) != 0) return null;
    }
    const gsh = mlx.getShape(gate);
    const ush = mlx.getShape(up);
    if (gsh.len != ush.len or gsh.len == 0 or gsh.len > 8) return null;
    for (gsh, ush) |a, b| if (a != b) return null; // no broadcasting
    const n_usize = mlx.mlx_array_size(gate);
    if (n_usize == 0 or n_usize > std.math.maxInt(i32)) return null;
    const n: c_int = @intCast(n_usize);
    const kernel = geglu_fused_kernel orelse blk: {
        const input_names = [_][*:0]const u8{ "gate", "up", "c0", "c1", "hf", "one" };
        const output_names = [_][*:0]const u8{"out"};
        const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kk = mlx.mlx_fast_metal_kernel_new("lesto_drafter_geglu", in_vec, out_vec, GEGLU_FUSED_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        geglu_fused_kernel = kk;
        break :blk kk;
    };
    var key = GegluCfgKey{ .ndim = gsh.len, .shape = @splat(0), .dtype = dt };
    for (gsh, 0..) |d, i| key.shape[i] = d;
    if (geglu_fused_cfg == null or !std.meta.eql(geglu_fused_cfg_key, key)) {
        if (geglu_fused_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        geglu_fused_cfg = null; // never left pointing at a freed config
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, gsh.ptr, gsh.len, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(n, 256), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        geglu_fused_cfg = cfg;
        geglu_fused_cfg_key = key;
    }
    const inputs_arr = [_]mlx.mlx_array{ gate, up, k.c0, k.c1, k.half, k.one };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, geglu_fused_cfg.?, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

/// The GeGLU for a draft: the fused kernel with the switch on, else (or when it declines) the composed chain.
fn draftGeglu(gate: mlx.mlx_array, up: mlx.mlx_array, fused: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    if (fused) {
        const k = try gegluConsts(s);
        if (try gegluFused(gate, up, k, s)) |y| {
            logFusedSeamsOnce("GeGLU");
            return y;
        }
    }
    return geglu(gate, up, s);
}

/// One line per fused piece the first time it runs (Codex round 2: one line for the first seam alone left the others unproven).
fn logFusedSeamsOnce(seam: []const u8) void {
    const i: usize = if (std.mem.eql(u8, seam, "attention")) 0 else if (std.mem.eql(u8, seam, "MLP")) 1 else 2;
    if (drafter_fused_seams_logged[i]) return;
    drafter_fused_seams_logged[i] = true;
    log.info("[drafter-fused-seams] engaged: {s} (LESTO_DRAFTER_FUSED_SEAMS=1)\n", .{seam});
}

// ── The drafter's query position and sliding view ──
//
// Two port defects against mlx-vlm 0.7.10's gemma4_assistant (`speculative/mtp.py` `_mtp_rounds`,
// `drafters/gemma4_assistant/masks.py` `make_drafter_masks`):
//   1. The sliding mask compared the query's ABSOLUTE position with the row index of the target's
//      sliding view, which is a TAIL of the cache (its last row is the newest token). Past about
//      two windows of context every key was masked, MLX's SDPA returned zeros, and the drafter's three
//      sliding layers saw no context; between one and two windows they saw only part of it.
//      Fixed: keep the view's newest `sliding_window` rows, no mask (the query sits on the newest
//      cached row, so those rows are exactly its bidirectional window).
//   2. The query rotated at `cache.step`, the position of the token being drafted from, one past
//      the position mlx-vlm uses (`_mtp_draft_position` = kv length - 1, the token whose hidden is
//      h_prev). Fixed: the target's own RoPE anchor minus one.
// LESTO_DRAFTER_CACHE_VIEW_OFF=1 restores both old behaviours.

var drafter_cache_view_off_cached: ?bool = null;
var drafter_no_gate_cached: ?EnvValue = null;
var drafts_early_submit_off_cached: ?bool = null;
var drafter_round_log_cached: ?bool = null;
var draft_ahead_logged = false;
var draft_ahead_cached: ?bool = null;
var round_time_cached: ?bool = null;

/// Both draft-ahead switches: unset or exact "1" is on; every other value is off.
pub fn draftAheadOnFrom(raw: ?[*:0]const u8) bool {
    return switchOn(parseEnv(raw), true);
}

pub fn draftAheadOn() bool {
    if (draft_ahead_cached == null) draft_ahead_cached = draftAheadOnFrom(std.c.getenv("LESTO_DRAFT_AHEAD"));
    return draft_ahead_cached.?;
}

pub var draft_ahead_short_test_force: ?bool = null;

fn draftAheadShortOn() bool {
    // Short attention bypasses deviceKeysRoute, but must honor the same
    // GPU class and routing switches. Probe them once, not every round.
    const Cache = struct {
        var enabled: ?bool = null;
        var supported: ?bool = null;
    };
    if (Cache.enabled == null) Cache.enabled = draftAheadOnFrom(std.c.getenv("LESTO_DRAFT_AHEAD_SHORT"));
    if (!(draft_ahead_short_test_force orelse Cache.enabled.?)) return false;
    if (Cache.supported == null) Cache.supported = draftAheadStartupReason(3) == null;
    return Cache.supported.?;
}

pub fn drafterRoundTime() bool {
    if (round_time_cached == null) round_time_cached = envIsOne("LESTO_DRAFTER_ROUND_TIME");
    return round_time_cached.?;
}

fn envIsOne(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1");
}

/// What a switch's environment variable says: absent, "0", "1", or anything else.
pub const EnvValue = enum { unset, off, on, other };

pub fn parseEnv(raw: ?[*:0]const u8) EnvValue {
    const r = raw orelse return .unset;
    const v = std.mem.sliceTo(r, 0);
    if (std.mem.eql(u8, v, "0")) return .off;
    if (std.mem.eql(u8, v, "1")) return .on;
    return .other;
}

/// A drafter switch that defaults on with a drafter on the MoE target: unset takes `drafter_default`, "1" is on, "0" and
/// any other value is off.
pub fn switchOn(env: EnvValue, drafter_default: bool) bool {
    return switch (env) {
        .unset => drafter_default,
        .on => true,
        .off, .other => false,
    };
}

fn envValue(name: [*:0]const u8) EnvValue {
    return parseEnv(std.c.getenv(name));
}

test "drafter-defaults: switchOn" {
    for ([_]bool{ true, false }) |d| {
        try std.testing.expectEqual(d, switchOn(.unset, d));
        try std.testing.expect(!switchOn(.off, d));
        try std.testing.expect(switchOn(.on, d));
        try std.testing.expect(!switchOn(.other, d));
    }
}

test "drafter-defaults: full-vocab head without a Latin keep list" {
    const saved = drafter_quant4_head_full_vocab_cached;
    defer drafter_quant4_head_full_vocab_cached = saved;

    const Case = struct { raw: ?[*:0]const u8, expected: Quant4HeadRows };
    for ([_]Case{
        .{ .raw = null, .expected = .full_vocab },
        .{ .raw = "0", .expected = .skip },
        .{ .raw = "1", .expected = .full_vocab },
        .{ .raw = "yes", .expected = .skip },
        .{ .raw = "", .expected = .skip },
    }) |case| {
        drafter_quant4_head_full_vocab_cached = parseEnv(case.raw);
        try std.testing.expectEqual(case.expected, drafterQuant4HeadRows(false, false));
        try std.testing.expectEqual(Quant4HeadRows.skip, drafterQuant4HeadRows(false, true));
    }
}

test "drafter-defaults: full-vocab head never overrides a Latin keep list" {
    const saved = drafter_quant4_head_full_vocab_cached;
    defer drafter_quant4_head_full_vocab_cached = saved;
    for ([_]?[*:0]const u8{ null, "0", "1", "yes", "" }) |raw| {
        drafter_quant4_head_full_vocab_cached = parseEnv(raw);
        try std.testing.expectEqual(Quant4HeadRows.latin, drafterQuant4HeadRows(true, false));
        try std.testing.expectEqual(Quant4HeadRows.latin, drafterQuant4HeadRows(true, true));
    }
}

test "drafter-defaults: the drafter readers follow the target" {
    inline for (.{ "LESTO_DRAFTER_FUSED_SEAMS", "LESTO_DRAFTER_LAYERS_4BIT", "LESTO_DRAFTER_HEAD_4BIT" }) |name| {
        if (std.c.getenv(name) != null) {
            std.debug.print("skipped: {s} set\n", .{name});
            return error.SkipZigTest;
        }
    }
    const saved = drafter_fused_seams_test_force;
    defer drafter_fused_seams_test_force = saved;
    drafter_fused_seams_test_force = null;
    try std.testing.expect(drafterFusedSeamsOn(true));
    try std.testing.expect(drafterQuant4Layers(true));
    try std.testing.expect(drafterQuant4Head(true));
    try std.testing.expect(!drafterFusedSeamsOn(false));
    try std.testing.expect(!drafterQuant4Layers(false));
    try std.testing.expect(!drafterQuant4Head(false));
    // a forced value wins over the default for the opposite case
    drafter_fused_seams_test_force = false;
    try std.testing.expect(!drafterFusedSeamsOn(true));
    drafter_fused_seams_test_force = true;
    try std.testing.expect(drafterFusedSeamsOn(false));
}

test "drafter-defaults: the no-snapshot switch follows the target" {
    const saved_force = drafter_no_snapshot_test_force;
    defer drafter_no_snapshot_test_force = saved_force;
    const saved_env = drafter_no_snapshot_cached;
    defer drafter_no_snapshot_cached = saved_env;
    // the reads below log the first use; a later round in this process must still see the flag it started with
    const saved_logged = drafter_no_snapshot_logged;
    defer drafter_no_snapshot_logged = saved_logged;
    drafter_no_snapshot_test_force = null;
    // the cache is seeded directly, so the process environment cannot change the outcome
    drafter_no_snapshot_cached = .unset;
    try std.testing.expect(drafterNoSnapshotOn(true));
    try std.testing.expect(!drafterNoSnapshotOn(false));
    drafter_no_snapshot_cached = .off;
    try std.testing.expect(!drafterNoSnapshotOn(true));
    drafter_no_snapshot_cached = .other;
    try std.testing.expect(!drafterNoSnapshotOn(true));
    drafter_no_snapshot_cached = .on;
    try std.testing.expect(drafterNoSnapshotOn(false));
}

test "drafter-defaults: the call sites pass the target" {
    const self_src = @embedFile("drafter.zig");
    // the guards are pinned whole, so a dropped or added `!` changes the text and fails here
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, self_src, "\n        if (!drafterQuant4Head(target.config" ++ ".isMoe())) {\n"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, self_src, "\n    if (drafterQuant4Layers(target_is" ++ "_moe)) {\n"));
    // both stages that read the switch (stepArr and layerForward) pass their target, so the two always agree
    // (each binds the plain result, so neither can negate or override it)
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, self_src, "\n    const fused = drafterFusedSeams" ++ "On(target.config.isMoe());\n"));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, self_src, "drafterFusedSeamsOn(target.config" ++ ".isMoe())"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("scheduler.zig"), "\n        d.* = drafter_mod.loadDrafter(sch.io, sch.allocator, mlx.gpuStream(), drafter_dir, xfm_ptr.config" ++ ".isMoe()) catch |err| {\n"));
}

test "drafter-defaults: recommendedBlockSize gives 3 on the MoE target" {
    var moe = ModelConfig{};
    moe.model_type = "gemma4";
    moe.num_hidden_layers = 30;
    moe.num_experts = 128;
    try std.testing.expectEqual(@as(u32, 3), recommendedBlockSize(&moe));
    // the MoE branch decides it, not depth: a dense 60-layer target gets 8, so a deep MoE fixture shows the branch
    var moe_deep = moe;
    moe_deep.num_hidden_layers = 60;
    try std.testing.expectEqual(@as(u32, 3), recommendedBlockSize(&moe_deep));
    // the dense rows are unchanged
    var dense = ModelConfig{};
    dense.model_type = "gemma4";
    dense.num_hidden_layers = 60;
    try std.testing.expectEqual(@as(u32, 8), recommendedBlockSize(&dense));
}

test "drafter-defaults: resolveBlockSize takes block 3 on the MoE target unless the block is explicit" {
    var moe = ModelConfig{};
    moe.model_type = "gemma4";
    moe.num_hidden_layers = 30;
    moe.num_experts = 128;
    // unset: main.zig passes DEFAULT_BLOCK_SIZE with explicit = false, and the MoE default is 3
    try std.testing.expectEqual(@as(u32, 3), resolveBlockSize(&moe, DEFAULT_BLOCK_SIZE, false));
    var moe_deep = moe;
    moe_deep.num_hidden_layers = 60; // a dense target this deep gets 8: the MoE branch gives 3
    try std.testing.expectEqual(@as(u32, 3), resolveBlockSize(&moe_deep, DEFAULT_BLOCK_SIZE, false));
    // an explicit --draft-block-size wins as given, 2 (the old default) and 3 alike
    try std.testing.expectEqual(@as(u32, 3), resolveBlockSize(&moe, 3, true));
    try std.testing.expectEqual(@as(u32, 2), resolveBlockSize(&moe, 2, true));
    try std.testing.expectEqual(@as(u32, 4), resolveBlockSize(&moe, 4, true));
    // the dense rows are unchanged
    var dense = ModelConfig{};
    dense.model_type = "gemma4";
    dense.num_hidden_layers = 60;
    try std.testing.expectEqual(@as(u32, 8), resolveBlockSize(&dense, DEFAULT_BLOCK_SIZE, false));
    try std.testing.expectEqual(@as(u32, 3), resolveBlockSize(&dense, 3, true));
    // the scheduler's Gemma drafter load sets the served block from this function, once, as a whole line,
    // and nothing there reads the recommendation directly
    const sched_src = @embedFile("scheduler.zig");
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sched_src, "\n        sch.drafter_block_size = drafter_mod.resolveBlock" ++ "Size(params.config, params.draft_block_size, params.draft_block_size_explicit);\n"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sched_src, "drafter_mod.resolveBlock" ++ "Size("));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, sched_src, "drafter_mod.recommendedBlock" ++ "Size("));
    // from that line to the end of the Gemma drafter's load nothing assigns the block again, and the load publishes it
    const at = std.mem.indexOf(u8, sched_src, "\n        sch.drafter_block_size = drafter_mod.resolveBlock" ++ "Size(").?;
    const end = at + std.mem.indexOf(u8, sched_src[at..], "\n    params.config.row_exact_" ++ "covered = xfm_ptr.config.row_exact_covered;\n").?;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sched_src[at..end], "drafter_block_size " ++ "="));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sched_src, "\n    entry.drafter_block_size = " ++ "sch.drafter_block_size;\n"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sched_src, "entry.drafter_block_" ++ "size ="));
    // main.zig starts the block unset and marks it explicit only in the branch that parses --draft-block-size
    const main_src = @embedFile("main.zig");
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, main_src, "\n        } else if (std.mem.eql(u8, args[i], \"--draft-block-" ++ "size\") and i + 1 < args.len) {\n" ++
        "            i += 1;\n            draft_block_size = try std.fmt.parseInt(u32, args[i], 10);\n            draft_block_size_explicit = " ++ "true;\n        } else if ("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, main_src, "draft_block_size_explicit = " ++ "true"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, main_src, "\n    var draft_block_size_explicit: bool = " ++ "false; // user passed --draft-block-size?\n"));
}

test "drafter-defaults: parseEnv" {
    try std.testing.expectEqual(EnvValue.unset, parseEnv(null));
    try std.testing.expectEqual(EnvValue.off, parseEnv("0"));
    try std.testing.expectEqual(EnvValue.on, parseEnv("1"));
    try std.testing.expectEqual(EnvValue.other, parseEnv("yes"));
    try std.testing.expectEqual(EnvValue.other, parseEnv(""));
}

/// True when LESTO_DRAFTER_CACHE_VIEW_OFF=1 keeps the pre-row-153d drafter path. Logs one `[drafter-cache-view]` line the
/// first time it is read with the fix on.
pub fn drafterCacheViewOff() bool {
    if (drafter_cache_view_off_cached) |v| return v;
    const off = envIsOne("LESTO_DRAFTER_CACHE_VIEW_OFF");
    drafter_cache_view_off_cached = off;
    if (!off) log.info("[drafter-cache-view] Gemma assistant drafter: query at the last cached position, sliding layers read the newest window of the target's view (LESTO_DRAFTER_CACHE_VIEW_OFF=1 restores the old path)\n", .{});
    return off;
}

/// Measurement aid for the acceptance job (not part of the fix): LESTO_DRAFTER_NO_GATE=1 keeps the
/// drafter's per-draft runtime gate from switching drafting off.
/// A drafter round submits its draft chain before it builds the verify, so the GPU runs the drafts while
/// the host builds the verify's graph. LESTO_DRAFTS_EARLY_SUBMIT_OFF=1 keeps the single submit of the whole round.
pub fn draftsEarlySubmitOff() bool {
    if (drafts_early_submit_off_cached) |v| return v;
    const off = envIsOne("LESTO_DRAFTS_EARLY_SUBMIT_OFF");
    drafts_early_submit_off_cached = off;
    if (!off) log.info("[drafts-early-submit] drafter round: the drafts are submitted before the verify is built (LESTO_DRAFTS_EARLY_SUBMIT_OFF=1 keeps one submit)\n", .{});
    return off;
}

/// Whether the drafter's runtime gate is skipped. Unset, it follows `default_off`: skipped on the MoE target at two or
/// more drafts a round, where its 5-round warm-up stops drafting on requests that later accept well; at one draft a
/// round the gate stays. LESTO_DRAFTER_NO_GATE=1 skips it everywhere, =0 keeps it everywhere.
pub fn drafterNoGate(default_off: bool) bool {
    const env = drafter_no_gate_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_NO_GATE");
        drafter_no_gate_cached = e;
        break :blk e;
    };
    return switchOn(env, default_off);
}

/// The gate's default: off on the MoE target at two or more drafts a round.
pub fn drafterGateDefaultOff(target_is_moe: bool, drafts_per_round: u32) bool {
    return target_is_moe and drafts_per_round >= 2;
}

test "drafter-defaults: the runtime gate defaults off on the MoE target at two or more drafts a round" {
    try std.testing.expect(drafterGateDefaultOff(true, 2));
    try std.testing.expect(drafterGateDefaultOff(true, 3));
    try std.testing.expect(!drafterGateDefaultOff(true, 1));
    try std.testing.expect(!drafterGateDefaultOff(false, 2));
    // the environment overrides the default both ways
    try std.testing.expect(switchOn(.on, false));
    try std.testing.expect(!switchOn(.off, true));
    // the gate reads its default through this function, once, as a whole line
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("generate.zig"), "if (drafter_mod.drafterNoGate(drafter_mod.drafterGateDefaultOff(self.xfm.config" ++ ".isMoe(), drafts_per_round))) return;"));
}

/// Measurement aid: LESTO_DRAFTER_ROUND_LOG=1 logs one `[drafter-round]` line per drafter round.
var drafter_round_trace_cached: ?bool = null;
var drafter_rollback_off_cached: ?bool = null;

/// A drafter round skips its cache snapshot when the rollback can serve the round (`KVCache.truncateServesAfterWrite` at
/// the anchor), so no second reference to the K/V buffers exists during the verify's write. On by default for a drafter
/// on the MoE target (LESTO_DRAFTER_NO_SNAPSHOT=0, or any value other than 1, turns it off; 1 turns it on for any
/// target). A round the rollback cannot serve takes a snapshot, so the switch never fails a request. Logs one
/// `[drafter-no-snapshot]` line the first time it returns true.
var drafter_no_snapshot_cached: ?EnvValue = null;
/// Test seam: forces the switch without touching the process environment.
pub var drafter_no_snapshot_test_force: ?bool = null;
var drafter_no_snapshot_logged: bool = false;
pub fn drafterNoSnapshotOn(drafter_round_on_moe: bool) bool {
    if (drafter_no_snapshot_test_force) |v| return v;
    const env = drafter_no_snapshot_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_NO_SNAPSHOT");
        drafter_no_snapshot_cached = e;
        break :blk e;
    };
    const on = switchOn(env, drafter_round_on_moe);
    if (on and !drafter_no_snapshot_logged) {
        drafter_no_snapshot_logged = true;
        log.info("[drafter-no-snapshot] a round the rollback can serve takes no cache snapshot\n", .{});
    }
    return on;
}

/// Test seam: forces `drafterRollbackOff` without touching the process environment (the accept fault sweep runs both arms).
pub var drafter_rollback_off_test_force: ?bool = null;

/// A partial accept keeps the verify's own K/V (an offset rollback) and takes the next round's
/// hidden from the verify's capture at the accepted row, so no restore and no re-forward run. LESTO_DRAFTER_ROLLBACK_OFF=1 keeps
/// the restore and the re-forward. Logs one `[drafter-rollback]` line the first time it is read with the change on.
pub fn drafterRollbackOff() bool {
    if (drafter_rollback_off_test_force) |v| return v;
    if (drafter_rollback_off_cached) |v| return v;
    const off = envIsOne("LESTO_DRAFTER_ROLLBACK_OFF");
    drafter_rollback_off_cached = off;
    if (!off) log.info("[drafter-rollback] a partial accept rolls the cache back to the kept rows and reuses the verify's hidden (LESTO_DRAFTER_ROLLBACK_OFF=1 restores and re-runs the target)\n", .{});
    return off;
}

/// Measurement aid (a probe): LESTO_DRAFTER_ROUND_TRACE=1 times each drafter round on the host, the drafts and
/// verify to their sync, the partial-accept re-forward forced to its own sync, and whether the round follows a `restore`;
/// one `[drafter-round-time]` line a round. The forced sync changes the overlap a plain round has, so it is never on in a timed pair.
pub fn drafterRoundTraceOn() bool {
    if (drafter_round_trace_cached) |v| return v;
    const on = envIsOne("LESTO_DRAFTER_ROUND_TRACE");
    drafter_round_trace_cached = on;
    if (on) log.info("[drafter-round-time] drafter round times on (probe; forces a sync after the partial-accept re-forward)\n", .{});
    return on;
}

var drafter_ids_log_cached: ?bool = null;
/// Measurement aid: LESTO_DRAFTER_IDS_LOG=1 logs each round's proposed draft token ids, so two runs' drafts
/// can be compared id for id. The ids are generated text: the log stays where the server runs.
pub fn drafterIdsLog() bool {
    if (drafter_ids_log_cached) |v| return v;
    const on = envIsOne("LESTO_DRAFTER_IDS_LOG");
    drafter_ids_log_cached = on;
    return on;
}

pub fn drafterRoundLog() bool {
    if (drafter_round_log_cached) |v| return v;
    const on = envIsOne("LESTO_DRAFTER_ROUND_LOG");
    drafter_round_log_cached = on;
    return on;
}

var drafter_loop_guard_per_token_cached: ?EnvValue = null;
var drafter_loop_guard_per_token_logged: bool = false;
/// LESTO_DRAFTER_LOOP_GUARD_PER_TOKEN: a drafter round runs the repetition-loop guard on each kept token
/// and ends at the first length the guard convicts (`generate.roundStopCut`), so a drafting request stops
/// a loop at the token one-row decode stops it at. The same scan covers the tick's thinking budget and forced
/// tool call and `checkStop`'s three-pad stop. On by default for a drafter on the MoE target since lab row c19rel
/// (`switchOn`: "0" or any value other than "1" is off, "1" turns it on for any target); off elsewhere, where rounds
/// keep the once-a-round cadence.
pub fn drafterLoopGuardPerToken(target_is_moe: bool) bool {
    const env = drafter_loop_guard_per_token_cached orelse blk: {
        const e = envValue("LESTO_DRAFTER_LOOP_GUARD_PER_TOKEN");
        drafter_loop_guard_per_token_cached = e;
        break :blk e;
    };
    const on = switchOn(env, target_is_moe);
    if (on and !drafter_loop_guard_per_token_logged) {
        drafter_loop_guard_per_token_logged = true;
        log.info("[drafter-loop-guard] on: a drafter round ends at the first kept token the loop guard convicts\n", .{});
    }
    return on;
}

/// The drafter's RoPE position for a round: the last cached token's, whose hidden is h_prev
/// (mlx-vlm `_mtp_draft_position(kv_valid_len)` = `max(kv_valid_len - 1, 0)`). `anchor` is the
/// number of cached tokens as the target's RoPE counts them.
pub fn drafterCacheViewQueryPos(anchor: usize) c_int {
    return @intCast(if (anchor > 0) anchor - 1 else 0);
}

/// Rows of a sliding layer's view the drafter query attends: the newest `window`. The view ends at
/// the newest cached row, which is the query's own position, so a key `window` or more rows back is
/// outside the bidirectional window (HF and mlx-vlm: `|q - k| < window`).
pub fn drafterCacheViewSlidingRows(kv_len: c_int, window: c_int) c_int {
    if (window <= 0 or kv_len <= window) return kv_len;
    return window;
}

/// The last `rows` entries of a `[B, H, T, D]` array along axis 2. Caller frees.
pub fn sliceTailRows(s: mlx.mlx_stream, arr: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    if (shape.len != 4 or rows > shape[2]) return error.DrafterKvShape;
    const start = [_]c_int{ 0, 0, shape[2] - rows, 0 };
    const stop = [_]c_int{ shape[0], shape[1], shape[2], shape[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, 4, &stop, 4, &strides, 4, s));
    return out;
}

/// Build a bidirectional sliding-window mask of shape `[1, 1, query_len, kv_len]`.
/// For drafter cross-attn we have query_len=1 and the query position lives at
/// `query_offset`, so this reduces to `bias[0, k] = 0 if (q-k > -W) and (q-k < W)
/// and (k <= query_offset)` else `-inf`.
/// Returns null when no masking is needed (entire KV fits in the window).
fn buildSwaMask(
    query_offset: c_int,
    kv_len: c_int,
    window: c_int,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    // Skip when KV fits entirely inside the bidirectional window for the query.
    if (kv_len <= window and query_offset + 1 <= kv_len + window) return null;

    // q_idx = query_offset (scalar); k_idx = arange(kv_len)
    var k_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_idx);
    try mlx.check(mlx.mlx_arange(&k_idx, 0, @floatFromInt(kv_len), 1, .int32, s));

    const q_scalar = mlx.mlx_array_new_int(query_offset);
    defer _ = mlx.mlx_array_free(q_scalar);

    var dist = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dist);
    try mlx.check(mlx.mlx_subtract(&dist, q_scalar, k_idx, s));

    const neg_w = mlx.mlx_array_new_int(-window);
    defer _ = mlx.mlx_array_free(neg_w);
    const w_scalar = mlx.mlx_array_new_int(window);
    defer _ = mlx.mlx_array_free(w_scalar);
    const off_scalar = mlx.mlx_array_new_int(query_offset);
    defer _ = mlx.mlx_array_free(off_scalar);

    var dist_gt_negw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dist_gt_negw);
    try mlx.check(mlx.mlx_greater(&dist_gt_negw, dist, neg_w, s));

    var dist_lt_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dist_lt_w);
    try mlx.check(mlx.mlx_less(&dist_lt_w, dist, w_scalar, s));

    var k_le_off = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_le_off);
    try mlx.check(mlx.mlx_less_equal(&k_le_off, k_idx, off_scalar, s));

    var inside = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inside);
    try mlx.check(mlx.mlx_logical_and(&inside, dist_gt_negw, dist_lt_w, s));
    var inside2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inside2);
    try mlx.check(mlx.mlx_logical_and(&inside2, inside, k_le_off, s));

    const zero_v = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_v);
    const ninf_v = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf_v);

    var bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias);
    try mlx.check(mlx.mlx_where(&bias, inside2, zero_v, ninf_v, s));

    var bias_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias_bf);
    try mlx.check(mlx.mlx_astype(&bias_bf, bias, .bfloat16, s));

    var out = mlx.mlx_array_new();
    const reshape = [_]c_int{ 1, 1, 1, kv_len };
    try mlx.check(mlx.mlx_reshape(&out, bias_bf, &reshape, 4, s));
    return out;
}

/// Build a full-attention mask `[1, 1, 1, kv_len]` allowing positions `0..=query_offset`.
/// Returns null when query_offset+1 == kv_len (no masking needed).
fn buildFullMask(
    query_offset: c_int,
    kv_len: c_int,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (query_offset + 1 >= kv_len) return null;

    var k_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_idx);
    try mlx.check(mlx.mlx_arange(&k_idx, 0, @floatFromInt(kv_len), 1, .int32, s));

    const off_scalar = mlx.mlx_array_new_int(query_offset);
    defer _ = mlx.mlx_array_free(off_scalar);

    var inside = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inside);
    try mlx.check(mlx.mlx_less_equal(&inside, k_idx, off_scalar, s));

    const zero_v = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_v);
    const ninf_v = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf_v);

    var bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias);
    try mlx.check(mlx.mlx_where(&bias, inside, zero_v, ninf_v, s));

    var bias_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias_bf);
    try mlx.check(mlx.mlx_astype(&bias_bf, bias, .bfloat16, s));

    var out = mlx.mlx_array_new();
    const reshape = [_]c_int{ 1, 1, 1, kv_len };
    try mlx.check(mlx.mlx_reshape(&out, bias_bf, &reshape, 4, s));
    return out;
}

/// Cross-attention forward through one drafter layer. Reads K/V from
/// `target.cache.entries[kv_layer_idx]` (refcount-shared via key_view/value_view).
/// A drafter layer's output: the hidden state, and with the fused seams the next stage's normed input (the next layer's
/// input norm or the final norm of `h`), null-ctx when that norm was not fused. Both owned by the caller.
const LayerOut = struct { h: mlx.mlx_array, next_normed: mlx.mlx_array = .{ .ctx = null } };

fn layerForward(
    self: *const DrafterModel,
    layer: *const DrafterLayer,
    h: mlx.mlx_array,
    target: *Transformer,
    cache: *const KVCache,
    view: anytype,
    /// `rms_norm(h, layer.input_norm)` already made by the previous layer's seam (borrowed), or null-ctx
    pre_normed: mlx.mlx_array,
    /// the norm the MLP seam applies to this layer's output for the next stage (borrowed), or null-ctx
    next_norm_w: mlx.mlx_array,
) !LayerOut {
    const eps = self.config.rms_norm_eps;
    const s = self.s;
    const n_heads: c_int = @intCast(layer.n_heads);
    const head_dim: c_int = @intCast(layer.head_dim);
    const fused = drafterFusedSeamsOn(target.config.isMoe());

    // ── Pre-attn norm ──
    const residual = h; // borrowed; caller must NOT free until we return
    const x_normed = if (pre_normed.ctx != null) pre_normed else try rmsNormFn(h, layer.input_norm, eps, s);
    defer if (pre_normed.ctx == null) {
        _ = mlx.mlx_array_free(x_normed);
    };

    // ── Q projection + Q norm + RoPE ──
    const q_proj = try linFn(x_normed, layer.q_w_t, layer.q_q4, s);
    defer _ = mlx.mlx_array_free(q_proj);

    const q_shape = [_]c_int{ 1, 1, n_heads, head_dim };
    var q_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_r);
    try mlx.check(mlx.mlx_reshape(&q_r, q_proj, &q_shape, 4, s));

    const q_normed = try rmsNormFn(q_r, layer.q_norm, eps, s);
    defer _ = mlx.mlx_array_free(q_normed);

    // [B, S, H, D] → [B, H, S, D]
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var q_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_t);
    try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, s));

    // RoPE
    // Specialize the ordinary step on c_int, with no dynamic offset or mask work.
    const ahead = @TypeOf(view) == AheadView;
    const rope = if (ahead) mlx.mlx_fast_rope_dynamic else mlx.mlx_fast_rope;
    const rope_offset = if (ahead) view.rope else view;
    var q_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_rope);
    if (layer.layer_type == .full_attention and self.rope_freqs_full != null) {
        // Proportional RoPE: freqs is the precomputed table; base is unused.
        try mlx.check(rope(&q_rope, q_t, head_dim, false, .{}, 1.0, rope_offset, self.rope_freqs_full.?, s));
    } else {
        const theta = if (layer.layer_type == .full_attention) self.config.rope_full.theta else self.config.rope_sliding.theta;
        try mlx.check(rope(&q_rope, q_t, head_dim, false, mlx.mlx_optional_float.some(theta), 1.0, rope_offset, .{ .ctx = null }, s));
    }

    // ── Read shared K/V from target ──
    const kv_layer_idx = self.target_kv_layer_for_type[@intFromEnum(layer.layer_type)] orelse
        return error.DrafterTargetMismatch;
    const tgt_entry = &cache.entries[kv_layer_idx];
    if (!tgt_entry.initialized) return error.TargetCacheUninitialized;

    // `denseView` is a const-method-like read — but cache is a `*const KVCache`
    // here. The `denseView` impl does not mutate `self` in dense mode (just
    // returns aliased handles). For the quant variant, dequantization
    // allocates fresh arrays without touching cache state. Cast away const
    // for the call; SDPA below consumes the returned dense pair.
    var tgt_dense = try @constCast(cache).denseView(kv_layer_idx, s);
    defer tgt_dense.deinit();
    const full_k = tgt_dense.k;
    const full_v = tgt_dense.v;

    // Build mask
    const k_shape = mlx.getShape(full_k);
    const kv_len = k_shape[2];
    var mask_owned: ?mlx.mlx_array = null;
    defer if (mask_owned) |m| {
        _ = mlx.mlx_array_free(m);
    };
    // The view's rows are relative to its tail, not absolute positions. A sliding
    // layer keeps the newest `sliding_window` rows and needs no mask; a full layer's view holds
    // exactly the cached rows, so it needs none either (mlx-vlm `bidirectional_full_mask` is None
    // when every key is inside the valid length).
    var tail_k: mlx.mlx_array = .{ .ctx = null };
    defer if (tail_k.ctx != null) {
        _ = mlx.mlx_array_free(tail_k);
    };
    var tail_v: mlx.mlx_array = .{ .ctx = null };
    defer if (tail_v.ctx != null) {
        _ = mlx.mlx_array_free(tail_v);
    };
    if (ahead) {
        const rows: c_int = @intCast(self.config.sliding_window + 2);
        if (view.short) {
            if (kv_len != view.n_lo + 2 or mlx.mlx_array_dtype(q_rope) != .bfloat16 or mlx.mlx_array_strides(q_rope)[3] != 1)
                return error.DraftAheadRoute;
        } else if (layer.layer_type == .sliding_attention and kv_len != rows) {
            tail_k = try sliceTailRows(s, full_k, rows);
            tail_v = try sliceTailRows(s, full_v, rows);
        }
    } else if (!drafterCacheViewOff()) {
        if (layer.layer_type == .sliding_attention) {
            const keep_rows = drafterCacheViewSlidingRows(kv_len, @intCast(self.config.sliding_window));
            if (keep_rows < kv_len) {
                tail_k = try sliceTailRows(s, full_k, keep_rows);
                tail_v = try sliceTailRows(s, full_v, keep_rows);
            }
        }
    } else {
        // A decode/verify tail is already the identical view in both layouts.
        // After a rewind the view spans storage, so translate the legacy mask
        // by the missing prefix only in that case. RoPE stays absolute.
        const view_start: c_int = if (tgt_entry.base != 0 and kv_len == cache.residentLen(kv_layer_idx))
            @intCast(tgt_entry.base)
        else
            0;
        mask_owned = if (layer.layer_type == .sliding_attention)
            try buildSwaMask(rope_offset - view_start, kv_len, @intCast(self.config.sliding_window), s)
        else
            try buildFullMask(rope_offset, kv_len, s);
    }
    const att_k = if (tail_k.ctx != null) tail_k else full_k;
    const att_v = if (tail_v.ctx != null) tail_v else full_v;

    // SDPA
    const scale: f32 = 1.0; // Gemma 4 uses scale=1.0 (q_norm absorbs it)
    var attn_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_out);
    if (ahead) {
        if (view.short or layer.layer_type == .sliding_attention) {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, att_k, att_v, scale, "array", view.mask, .{ .ctx = null }, false, s));
        } else {
            // A decline cannot fall back to maskless attention on the longer view.
            const out = (try decode_attn_onerow.sdpaDeviceKeys(s, q_rope, att_k, att_v, scale, &transformer_mod.gpuArchitecture, view.n_lo, view.a)) orelse return error.DraftAheadRoute;
            _ = mlx.mlx_array_free(attn_out);
            attn_out = out;
        }
    } else if (mask_owned) |mask| {
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, att_k, att_v, scale, "array", mask, .{ .ctx = null }, false, s));
    } else if (try decode_attn_onerow.sdpa(s, q_rope, att_k, att_v, scale, &transformer_mod.gpuArchitecture)) |out| {
        _ = mlx.mlx_array_free(attn_out);
        attn_out = out;
    } else {
        const none_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(none_mask);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, att_k, att_v, scale, "", none_mask, .{ .ctx = null }, false, s));
    }

    if (builtin.is_test) {
        if (self.ring_probe) |probe| try probe.observe(layer.layer_type, q_rope, att_k, att_v, attn_out, view, s);
    }

    // [B, H, S, D] → [B, S, H*D]
    const perm_back = [_]c_int{ 0, 2, 1, 3 };
    var attn_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_t);
    try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, s));
    const flat_shape = [_]c_int{ 1, 1, n_heads * head_dim };
    var attn_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_flat);
    try mlx.check(mlx.mlx_reshape(&attn_flat, attn_t, &flat_shape, 3, s));

    // O projection
    const o_proj = try linFn(attn_flat, layer.o_w_t, layer.o_q4, s);
    defer _ = mlx.mlx_array_free(o_proj);

    // post_attn_norm + residual add, then the pre-MLP norm: one seam dispatch with the switch on
    const seam_a: ?transformer_mod.AddNormResult = if (!fused) null else try transformer_mod.fusedResidualNorm(s, residual, o_proj, .{
        .w1 = layer.post_attn_norm,
        .eps1 = drafterEpsArr(eps),
        .w_post = layer.pre_ff_norm,
        .eps = drafterEpsArr(eps),
    });
    var h_attn = mlx.mlx_array_new();
    // H_attn is freed below once the MLP's residual add has read it; until then a failing op frees it.
    var h_attn_live = true;
    errdefer if (h_attn_live) {
        _ = mlx.mlx_array_free(h_attn);
    };
    var ff_in: mlx.mlx_array = .{ .ctx = null };
    defer if (ff_in.ctx != null) {
        _ = mlx.mlx_array_free(ff_in);
    };
    if (seam_a) |r| {
        _ = mlx.mlx_array_free(h_attn);
        h_attn = r.sum;
        ff_in = r.normed;
        logFusedSeamsOnce("attention");
    } else {
        const o_normed = try rmsNormFn(o_proj, layer.post_attn_norm, eps, s);
        defer _ = mlx.mlx_array_free(o_normed);
        try mlx.check(mlx.mlx_add(&h_attn, residual, o_normed, s));
    }

    // ── MLP ──
    const ff_residual = h_attn;
    if (ff_in.ctx == null) ff_in = try rmsNormFn(h_attn, layer.pre_ff_norm, eps, s);

    const gate = try linFn(ff_in, layer.gate_w_t, layer.gate_q4, s);
    defer _ = mlx.mlx_array_free(gate);
    const up = try linFn(ff_in, layer.up_w_t, layer.up_q4, s);
    defer _ = mlx.mlx_array_free(up);

    const act = try draftGeglu(gate, up, fused, s);
    defer _ = mlx.mlx_array_free(act);
    const down = try linFn(act, layer.down_w_t, layer.down_q4, s);
    defer _ = mlx.mlx_array_free(down);

    // post_ff_norm, residual add, layer scalar and the next stage's norm: one seam dispatch with the switch on
    const seam_b: ?transformer_mod.AddNormResult = if (!fused) null else try transformer_mod.fusedResidualNorm(s, ff_residual, down, .{
        .w1 = layer.post_ff_norm,
        .eps1 = drafterEpsArr(eps),
        .scale = layer.layer_scalar,
        .w_post = next_norm_w,
        .eps = drafterEpsArr(eps),
    });
    if (seam_b) |r| {
        _ = mlx.mlx_array_free(ff_residual);
        h_attn_live = false;
        logFusedSeamsOnce("MLP");
        return .{ .h = r.sum, .next_normed = r.normed };
    }

    const ff_normed = try rmsNormFn(down, layer.post_ff_norm, eps, s);
    defer _ = mlx.mlx_array_free(ff_normed);

    var h_ff = mlx.mlx_array_new();
    var h_ff_live = true;
    errdefer if (h_ff_live) {
        _ = mlx.mlx_array_free(h_ff);
    };
    try mlx.check(mlx.mlx_add(&h_ff, ff_residual, ff_normed, s));
    _ = mlx.mlx_array_free(ff_residual);
    h_attn_live = false;

    // Layer scalar (broadcast multiply).
    var h_scaled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h_scaled);
    try mlx.check(mlx.mlx_multiply(&h_scaled, h_ff, layer.layer_scalar, s));
    _ = mlx.mlx_array_free(h_ff);
    h_ff_live = false;

    return .{ .h = h_scaled };
}

/// Compute logits via the masked LM head.
/// Returns a `[1, 1, vocab]` bf16 array with `min(selected) - 1` everywhere
/// except the K * vocab_per_centroid materialized positions.
fn maskedLmHead(
    self: *const DrafterModel,
    h: mlx.mlx_array,
) !mlx.mlx_array {
    const m = self.masked.?;
    const s = self.s;
    const top_k: c_int = @intCast(m.top_k);
    const vpc: c_int = @intCast(m.vocab_per_centroid);
    const n_selected: c_int = top_k * vpc;

    // h: [1, 1, hidden]
    // centroid_logits = h @ centroids.T: [1, 1, num_centroids]
    const centroid_logits = try matmulFn(h, m.centroids_w_t, s);
    defer _ = mlx.mlx_array_free(centroid_logits);

    // top-K indices via argpartition along last axis.
    var topk_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(topk_idx);
    try mlx.check(mlx.mlx_argpartition_axis(&topk_idx, centroid_logits, -top_k, -1, s));

    // Slice last K → [1, 1, top_k]
    const ci_shape = mlx.getShape(centroid_logits);
    const start = [_]c_int{ 0, 0, ci_shape[2] - top_k };
    const stop = [_]c_int{ ci_shape[0], ci_shape[1], ci_shape[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var topk_idx_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(topk_idx_sl);
    try mlx.check(mlx.mlx_slice(&topk_idx_sl, topk_idx, &start, 3, &stop, 3, &strides, 3, s));

    // selected_canonical[b,l,k,j] = ordering_2d[topk_idx_sl[b,l,k], j]
    // — gather rows. Use take_axis on axis 0 with flattened indices.
    // Flatten topk_idx_sl: [1*1*K] = [K]
    const flat_k_shape = [_]c_int{top_k};
    var flat_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_idx);
    try mlx.check(mlx.mlx_reshape(&flat_idx, topk_idx_sl, &flat_k_shape, 1, s));

    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_take_axis(&rows, m.ordering_2d, flat_idx, 0, s));
    // rows: [K, vpc]

    // selected_canonical: [1, 1, K*vpc]
    const sc_shape = [_]c_int{ 1, 1, n_selected };
    var selected_canonical = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(selected_canonical);
    try mlx.check(mlx.mlx_reshape(&selected_canonical, rows, &sc_shape, 3, s));

    // selected_emb: gather `embed_w` at selected_canonical (flat).
    const flat_n = [_]c_int{n_selected};
    var sc_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_flat);
    try mlx.check(mlx.mlx_reshape(&sc_flat, selected_canonical, &flat_n, 1, s));

    var sel_emb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_emb);
    try mlx.check(mlx.mlx_take_axis(&sel_emb, self.embed_w, sc_flat, 0, s));
    // sel_emb: [K*vpc, hidden]

    // Reshape to [1, 1, K*vpc, hidden] then transpose last two to multiply with h.
    // selected_logits = (h[..., None, :] @ sel_emb.T).squeeze(-2)
    // Equivalent: h_flat [1, hidden] @ sel_emb.T [hidden, K*vpc] → [1, K*vpc].
    const h_shape = mlx.getShape(h);
    const hidden = h_shape[2];

    // h reshape to [1, hidden]
    const h2_shape = [_]c_int{ 1, hidden };
    var h_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_flat);
    try mlx.check(mlx.mlx_reshape(&h_flat, h, &h2_shape, 2, s));

    // sel_emb.T → [hidden, K*vpc]
    const perm2 = [_]c_int{ 1, 0 };
    var sel_emb_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_emb_t);
    try mlx.check(mlx.mlx_transpose_axes(&sel_emb_t, sel_emb, &perm2, 2, s));

    var sel_logits_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_logits_2d);
    try mlx.check(mlx.mlx_matmul(&sel_logits_2d, h_flat, sel_emb_t, s));
    // [1, K*vpc] → [1, 1, K*vpc]
    const sl3_shape = [_]c_int{ 1, 1, n_selected };
    var sel_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_logits);
    try mlx.check(mlx.mlx_reshape(&sel_logits, sel_logits_2d, &sl3_shape, 3, s));

    // mask_value = min(sel_logits) - 1
    var min_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(min_arr);
    try mlx.check(mlx.mlx_min_axis(&min_arr, sel_logits, -1, true, s));
    const one_v = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one_v);
    var mask_val = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_val);
    try mlx.check(mlx.mlx_subtract(&mask_val, min_arr, one_v, s));
    // mask_val shape: [1, 1, 1] — `mlx_full` needs a scalar broadcast. Use
    // multiply-with-ones to broadcast to [1, 1, vocab].
    const ones_shape = [_]c_int{ 1, 1, @intCast(m.vocab_size) };
    var ones_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_arr);
    const one_f = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one_f);
    try mlx.check(mlx.mlx_full(&ones_arr, &ones_shape, 3, one_f, .bfloat16, s));

    var mask_val_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_val_bf);
    try mlx.check(mlx.mlx_astype(&mask_val_bf, mask_val, .bfloat16, s));

    var bg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bg);
    try mlx.check(mlx.mlx_multiply(&bg, ones_arr, mask_val_bf, s));

    // sel_logits is bf16 already (drafter weights are bf16), no cast needed.
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out); // a failed op frees its own output
    try mlx.check(mlx.mlx_put_along_axis(&out, bg, selected_canonical, sel_logits, -1, s));
    return out;
}

/// One drafter forward pass.
///
/// Inputs:
///   `prev_token_id` — token we're drafting from (initial t1, then last sampled draft).
///   `target_hidden` — `[1, 1, backbone_hidden]` from target (post-final-norm
///       captured via `forwardCaptureHidden`).
///   `target` — pointer to target Transformer (we read embed weights and
///       config). The KV cache to read from is supplied separately as `cache`.
///   `cache` — KV cache to cross-attend into. Phase 2 makes this per-slot;
///       legacy single-slot callers pass `&target.cache`.
///   `rope_offset`: Q rotation position, the last cached token's;
///       `cache.step` under LESTO_DRAFTER_CACHE_VIEW_OFF=1). Every draft in a round
///       uses the SAME offset (per upstream `set_shared_kv`).
///
/// Output: `DrafterStepOut` — caller frees both arrays.
pub fn step(
    self: *DrafterModel,
    target: *Transformer,
    cache: *const KVCache,
    prev_token_id: u32,
    target_hidden: mlx.mlx_array,
    rope_offset: c_int,
) !DrafterStepOut {
    const id_i32: i32 = @intCast(prev_token_id);
    const id_shape = [_]c_int{1};
    const id_arr = mlx.mlx_array_new_data(&id_i32, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(id_arr);
    return stepArr(self, target, cache, id_arr, target_hidden, rope_offset, .logits);
}

/// Like `step` but accepts `prev_token_arr` as a caller-owned 1-element int32
/// `mlx_array` (NOT a u32). Used by `nextDrafter`'s lazy sample chain: each
/// step's sampled token (a [1]-shaped argmax output) is passed directly to
/// the next step without a CPU sync. With `block_size=N`, this collapses
/// `N - 1` GPU→CPU sync points (one per drafter step) into zero — drafter,
/// verify, and any lazy postprocessing run as a single async graph that
/// evaluates once at the end of the round.
pub fn stepArr(
    self: *DrafterModel,
    target: *Transformer,
    cache: *const KVCache,
    prev_token_arr: mlx.mlx_array,
    target_hidden: mlx.mlx_array,
    rope_offset: c_int,
    draw: Draw,
) !DrafterStepOut {
    return stepArrImpl(self, target, cache, prev_token_arr, target_hidden, rope_offset, draw);
}

/// Check the views left by verify, including any buffer growth. Short views
/// must start at zero; a long sliding ring must expose the newest window + 2
/// rows without counting the separate sink. Global keys always start at zero.
pub fn canDraftAhead(self: *const DrafterModel, target: *const Transformer, cache: *const KVCache, anchor: usize) bool {
    if (anchor == 0 or anchor > std.math.maxInt(c_int) - 3 or self.config.sliding_window != 1024) return false;
    const short = anchor + 3 <= drafter_ahead.short_max_rows;
    // At anchors 1021 and 1022 the verify is too long for the short mask
    // but the smallest possible kept prefix is still below 1024 keys. The
    // device-count kernel's plan declines 1023: its block count changes past 1024 keys.
    if (!short and anchor < 1023) return false;
    if (drafterCacheViewOff() or !mlx.mlx_stream_equal(self.s, target.s)) return false;
    if (short and (!draftAheadShortOn() or !mlx.streamIsGpu(self.s) or cache.config.scheme != .off)) return false;
    const n_lo: c_int = @intCast(anchor + 1);
    var global = false;
    for (self.layers) |*layer| {
        const idx = self.target_kv_layer_for_type[@backingInt(layer.layer_type)] orelse return false;
        if (idx >= cache.entries.len) return false;
        const entry = &cache.entries[idx];
        if (!entry.initialized or entry.offset != anchor + 3) return false;
        if (short) {
            const full = layer.layer_type == .full_attention;
            const heads: c_int = if (full) 2 else 8;
            const dim: c_int = if (full) 512 else 256;
            if (entry.base != 0 or layer.n_heads != 16 or layer.head_dim != dim) return false;
            for ([_]mlx.mlx_array{ entry.key_view, entry.value_view }) |arr| {
                if (arr.ctx == null or mlx.mlx_array_dtype(arr) != .bfloat16) return false;
                if (!std.mem.eql(c_int, mlx.getShape(arr), &.{ 1, heads, n_lo + 2, dim })) return false;
                if (mlx.mlx_array_strides(arr)[3] != 1) return false;
            }
            if (full) global = true;
        } else if (layer.layer_type == .full_attention) {
            if (entry.base != 0) return false;
            _ = decode_attn_onerow.deviceKeysRoute(self.s, entry.key_view, entry.value_view, &transformer_mod.gpuArchitecture, n_lo, @intCast(layer.n_heads), @intCast(layer.head_dim)) orelse return false;
            global = true;
        } else {
            if (layer.n_heads != 16 or layer.head_dim != 256) return false;
            for ([_]mlx.mlx_array{ entry.key_view, entry.value_view }) |arr| {
                if (arr.ctx == null or mlx.mlx_array_dtype(arr) != .bfloat16) return false;
                const sh = mlx.getShape(arr);
                if (sh.len != 4 or sh[0] != 1 or sh[1] != 8 or sh[2] < 1026 or sh[3] != 256) return false;
                if (mlx.mlx_array_strides(arr)[3] != 1) return false;
            }
            if (mlx.getShape(entry.key_view)[2] != mlx.getShape(entry.value_view)[2]) return false;
        }
    }
    return global;
}

const AheadView = struct {
    n_lo: c_int,
    a: mlx.mlx_array,
    rope: mlx.mlx_array,
    mask: mlx.mlx_array,
    short: bool,
};

/// Borrow the round's short mask for every layer, or make the long
/// sliding mask for this step. Both steps use the same count and position.
pub fn stepArrAhead(
    self: *DrafterModel,
    target: *Transformer,
    cache: *const KVCache,
    prev_token_arr: mlx.mlx_array,
    target_hidden: mlx.mlx_array,
    n_lo: c_int,
    a: mlx.mlx_array,
    rope: mlx.mlx_array,
    short_mask: ?mlx.mlx_array,
    draw: Draw,
) !DrafterStepOut {
    const mask = short_mask orelse try drafter_ahead.slidingKeepMask(self.s, a, @intCast(self.config.sliding_window));
    defer if (short_mask == null) {
        _ = mlx.mlx_array_free(mask);
    };
    return stepArrImpl(self, target, cache, prev_token_arr, target_hidden, AheadView{
        .n_lo = n_lo,
        .a = a,
        .rope = rope,
        .mask = mask,
        .short = short_mask != null,
    }, draw);
}

fn stepArrImpl(
    self: *DrafterModel,
    target: *Transformer,
    cache: *const KVCache,
    prev_token_arr: mlx.mlx_array,
    target_hidden: mlx.mlx_array,
    view: anytype,
    draw: Draw,
) !DrafterStepOut {
    const s = self.s;

    // ── Build input: concat([target.embed(prev_tok)*scale, target_hidden], -1) ──
    const tok_embed = try embedTargetTokenArr(self, target, prev_token_arr);
    defer _ = mlx.mlx_array_free(tok_embed);

    // Concat along axis=-1 → [1, 1, 2*backbone]
    var inputs_embeds = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inputs_embeds);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_vector_array_append_value(vec, tok_embed));
        try mlx.check(mlx.mlx_vector_array_append_value(vec, target_hidden));
        try mlx.check(mlx.mlx_concatenate_axis(&inputs_embeds, vec, 2, s));
    }

    // ── pre_projection: 2*backbone → drafter hidden ──
    var h = try linFn(inputs_embeds, self.pre_proj_w_t, self.pre_q4, s);
    // Every intermediate is owned until it is freed or returned, so a failing later op leaks none of them.
    var h_owned = true;
    errdefer if (h_owned) {
        _ = mlx.mlx_array_free(h);
    };

    // ── Forward through drafter layers (cross-attn into target's KV) ──
    // With the fused seams each layer's MLP seam also makes the next layer's normed input, the last one the final norm.
    const fused = drafterFusedSeamsOn(target.config.isMoe());
    var pre: mlx.mlx_array = .{ .ctx = null };
    errdefer if (pre.ctx != null) {
        _ = mlx.mlx_array_free(pre);
    };
    for (self.layers, 0..) |*lw, li| {
        const next_w: mlx.mlx_array = if (!fused) .{ .ctx = null } else if (li + 1 < self.layers.len) self.layers[li + 1].input_norm else self.norm_w;
        const out = try layerForward(self, lw, h, target, cache, view, pre, next_w);
        _ = mlx.mlx_array_free(h);
        h = out.h;
        if (pre.ctx != null) _ = mlx.mlx_array_free(pre);
        pre = out.next_normed;
    }

    // ── Final norm + post_projection (next-step h_prev) ──
    const h_normed = if (pre.ctx != null) pre else try rmsNormFn(h, self.norm_w, self.config.rms_norm_eps, s);
    pre = .{ .ctx = null }; // owned as h_normed now
    _ = mlx.mlx_array_free(h);
    h_owned = false;
    // Also freed explicitly below on the success path, right before the return, which nothing fallible precedes.
    errdefer _ = mlx.mlx_array_free(h_normed);
    const h_post = try linFn(h_normed, self.post_proj_w_t, self.post_q4, s);
    errdefer _ = mlx.mlx_array_free(h_post);

    // ── LM head ──
    if (draw == .greedy and self.head_low_rank != null and mlx.mlx_array_dtype(h_normed) == .bfloat16) {
        const hq = self.head_q4.?;
        const token = try low_rank_head.pick(&self.head_low_rank.?, h_normed, .{ .w = hq.w, .sc = hq.sc, .bi = hq.bi }, self.head_idx, draw.greedy, s);
        if (!low_rank_head_logged) {
            low_rank_head_logged = true;
            log.info("[drafter-low-rank-head] engaged: a greedy draft took its token from the low-rank pick (LESTO_DRAFTER_LOW_RANK_HEAD)\n", .{});
        }
        _ = mlx.mlx_array_free(h_normed);
        return .{ .token = token, .h_prev_next = h_post };
    }
    const logits = if (self.head_q4) |hq| blk: {
        const yk = try linFn(h_normed, .{}, hq, s);
        if (self.head_idx.ctx == null) break :blk yk;
        defer _ = mlx.mlx_array_free(yk);
        break :blk try drafterQuant4ScatterHead(yk, self.head_idx, self.config.vocab_size, s);
    } else if (self.masked != null)
        try maskedLmHead(self, h_normed)
    else if (self.config.tie_word_embeddings) blk: {
        // Tied: logits = h_normed @ embed_w.T. embed_w is [vocab, hidden] so
        // we need its transpose — do it once here (slow path; the masked path
        // is the production case for E4B).
        const perm = [_]c_int{ 1, 0 };
        var ew_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ew_t);
        try mlx.check(mlx.mlx_transpose_axes(&ew_t, self.embed_w, &perm, 2, s));
        break :blk try matmulFn(h_normed, ew_t, s);
    } else return error.DrafterMissingLmHead;

    _ = mlx.mlx_array_free(h_normed);
    return .{ .logits = logits, .h_prev_next = h_post };
}

// ── Tests ──

const testing = std.testing;

test "drafter: embedTableRow handles dense bf16 and mixed-quant target tables (bf16-target crash)" {
    // A dense bf16 target (gemma-4-12B-it-bf16) has NULL-ctx emb_s/emb_b —
    // the unconditional scales take_axis was a fatal "expected a non-empty
    // mlx_array" at drafter load (the dry-run runs this path). The gathered
    // row IS the embedding; nothing to dequantize. Mirrors
    // the target-token embedding helper, which already carries both branches.
    const s = mlx.gpuStream();
    const V = 8;
    const H = 64;

    var table_f32: [V * H]f32 = undefined;
    for (0..V) |r| {
        for (0..H) |c| table_f32[r * H + c] = @as(f32, @floatFromInt(r)) + @as(f32, @floatFromInt(c)) * 0.01;
    }
    const tshape = [_]c_int{ V, H };
    const table_raw = mlx.mlx_array_new_data(&table_f32, &tshape, 2, .float32);
    defer _ = mlx.mlx_array_free(table_raw);
    var table = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(table);
    try mlx.check(mlx.mlx_astype(&table, table_raw, .bfloat16, s));

    const id_i32: i32 = 3;
    const id_shape = [_]c_int{1};
    const id_arr = mlx.mlx_array_new_data(&id_i32, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(id_arr);

    var cfg = ModelConfig{};
    cfg.hidden_size = H;
    cfg.quant_bits = 0; // dense checkpoint: no quantization key

    const null_s = mlx.mlx_array_new();
    const null_b = mlx.mlx_array_new();
    const emb = try embedTableRow(s, table, null_s, null_b, &cfg, id_arr);
    defer _ = mlx.mlx_array_free(emb);
    try mlx.check(mlx.mlx_array_eval(emb));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(emb));
    const eshape = mlx.getShape(emb);
    try testing.expectEqual(@as(c_int, 1), eshape[0]);
    try testing.expectEqual(@as(c_int, 1), eshape[1]);
    try testing.expectEqual(@as(c_int, H), eshape[2]);
    var emb_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb_f32);
    try mlx.check(mlx.mlx_astype(&emb_f32, emb, .float32, s));
    try mlx.check(mlx.mlx_array_eval(emb_f32));
    const vals = mlx.mlx_array_data_float32(emb_f32).?;
    try testing.expect(@abs(vals[0] - 3.0) < 0.05); // the fourth row, first column
    try testing.expect(@abs(vals[10] - 3.10) < 0.05); // the fourth row, eleventh column

    // Mixed-precision target: the table quantized 8-bit/gs32 while the
    // config declares 4-bit/gs64 (the OptiQ class). Config-global
    // dequant reads the row at the wrong width (128 values from a 64-wide
    // row) and dies in the reshape; params must come from the table's own
    // geometry via computeQuantParams.
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, table, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{}, s));
    var qw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qw);
    var qs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qs);
    var qb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qb);
    try mlx.check(mlx.mlx_vector_array_get(&qw, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qs, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&qb, triple, 2));

    cfg.quant_bits = 4;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;

    const emb_q = try embedTableRow(s, qw, qs, qb, &cfg, id_arr);
    defer _ = mlx.mlx_array_free(emb_q);
    var emb_q_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb_q_f32);
    try mlx.check(mlx.mlx_astype(&emb_q_f32, emb_q, .float32, s));
    try mlx.check(mlx.mlx_array_eval(emb_q_f32));
    const qvals = mlx.mlx_array_data_float32(emb_q_f32).?;
    try testing.expect(@abs(qvals[0] - 3.0) < 0.1); // 8-bit quant is near-lossless here
    try testing.expect(@abs(qvals[10] - 3.10) < 0.1);
}

test "drafter: loadDrafter dequantizes a QAT-quantized checkpoint to dense bf16 (issue #109)" {
    // A QAT-4bit drafter ships packed-u32 weights + .scales/.biases siblings.
    // The loader must hand back DENSE bf16 — feeding the packed weight to the
    // drafter's plain matmuls was a boot crash (matmul shape mismatch,
    // issue #109; only the bf16 drafter worked).
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];

    // hidden 64, backbone 128 (pre_proj in = 256), 1 sliding layer,
    // 2 heads x hd 32, inter 128, vocab 64 — every quantized in-dim % 32 == 0.
    try tmp_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data =
    \\{
    \\  "model_type": "gemma4_assistant",
    \\  "backbone_hidden_size": 128,
    \\  "tie_word_embeddings": true,
    \\  "text_config": {
    \\    "hidden_size": 64,
    \\    "intermediate_size": 128,
    \\    "num_hidden_layers": 1,
    \\    "num_attention_heads": 2,
    \\    "head_dim": 32,
    \\    "sliding_window": 64,
    \\    "vocab_size": 64,
    \\    "rms_norm_eps": 1e-6,
    \\    "layer_types": ["sliding_attention"]
    \\  }
    \\}
    });

    const st_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dir_path}, 0);
    defer allocator.free(st_path);

    {
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);

        const H = struct {
            fn bf16Arr(rows: usize, cols: usize, st: mlx.mlx_stream) !mlx.mlx_array {
                const total = rows * @max(cols, 1);
                const data = try std.testing.allocator.alloc(f32, total);
                defer std.testing.allocator.free(data);
                for (data, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) * 0.1 - 0.6;
                const shape2 = [_]c_int{ @intCast(rows), @intCast(cols) };
                const shape1 = [_]c_int{@intCast(rows)};
                const f32_arr = if (cols > 0)
                    mlx.mlx_array_new_data(data.ptr, &shape2, 2, .float32)
                else
                    mlx.mlx_array_new_data(data.ptr, &shape1, 1, .float32);
                defer _ = mlx.mlx_array_free(f32_arr);
                var bf = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(bf);
                try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, st));
                try mlx.check(mlx.mlx_array_eval(bf));
                return bf;
            }
            fn putDense(m: mlx.mlx_map_string_to_array, key: [*:0]const u8, rows: usize, cols: usize, st: mlx.mlx_stream) !void {
                const bf = try bf16Arr(rows, cols, st);
                defer _ = mlx.mlx_array_free(bf);
                _ = mlx.mlx_map_string_to_array_insert(m, key, bf);
            }
            fn putQuant(m: mlx.mlx_map_string_to_array, base: []const u8, rows: usize, cols: usize, st: mlx.mlx_stream) !void {
                const bf = try bf16Arr(rows, cols, st);
                defer _ = mlx.mlx_array_free(bf);
                var triple = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(triple);
                try mlx.check(mlx.mlx_quantize(&triple, bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "affine", .{}, st));
                const parts = [_][]const u8{ "weight", "scales", "biases" };
                for (parts, 0..) |part, i| {
                    var arr = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(arr);
                    try mlx.check(mlx.mlx_vector_array_get(&arr, triple, i));
                    try mlx.check(mlx.mlx_array_eval(arr));
                    const key = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}.{s}", .{ base, part }, 0);
                    defer std.testing.allocator.free(key);
                    _ = mlx.mlx_map_string_to_array_insert(m, key.ptr, arr);
                }
            }
        };

        try H.putQuant(map, "model.embed_tokens", 64, 64, s);
        try H.putQuant(map, "pre_projection", 64, 256, s);
        try H.putQuant(map, "post_projection", 128, 64, s);
        try H.putQuant(map, "model.layers.0.self_attn.q_proj", 64, 64, s);
        try H.putQuant(map, "model.layers.0.self_attn.o_proj", 64, 64, s);
        try H.putQuant(map, "model.layers.0.mlp.gate_proj", 128, 64, s);
        try H.putQuant(map, "model.layers.0.mlp.up_proj", 128, 64, s);
        try H.putQuant(map, "model.layers.0.mlp.down_proj", 64, 128, s);
        try H.putDense(map, "model.norm.weight", 64, 0, s);
        try H.putDense(map, "model.layers.0.input_layernorm.weight", 64, 0, s);
        try H.putDense(map, "model.layers.0.post_attention_layernorm.weight", 64, 0, s);
        try H.putDense(map, "model.layers.0.pre_feedforward_layernorm.weight", 64, 0, s);
        try H.putDense(map, "model.layers.0.post_feedforward_layernorm.weight", 64, 0, s);
        try H.putDense(map, "model.layers.0.self_attn.q_norm.weight", 32, 0, s);
        try H.putDense(map, "model.layers.0.layer_scalar", 1, 0, s);

        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    var d = try loadDrafter(io, allocator, s, dir_path, false);
    defer d.deinit();

    // Every weight must be dense bf16 at its LOGICAL shape, not packed u32.
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(d.embed_w));
    const emb_shape = mlx.getShape(d.embed_w);
    try testing.expectEqual(@as(c_int, 64), emb_shape[0]);
    try testing.expectEqual(@as(c_int, 64), emb_shape[1]);

    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(d.pre_proj_w_t));
    const pp_shape = mlx.getShape(d.pre_proj_w_t);
    try testing.expectEqual(@as(c_int, 256), pp_shape[0]);
    try testing.expectEqual(@as(c_int, 64), pp_shape[1]);

    const down_shape = mlx.getShape(d.layers[0].down_w_t);
    try testing.expectEqual(@as(c_int, 128), down_shape[0]);
    try testing.expectEqual(@as(c_int, 64), down_shape[1]);

    // Values: the loaded pre_proj must equal the reference dequant of the
    // saved triple (transposed). Re-read the file so no fixture state has to
    // outlive the save block.
    var ref_weights = try model_mod.loadWeightsSingleFile(allocator, st_path);
    defer ref_weights.deinit();
    const rw = ref_weights.get("pre_projection.weight").?;
    const rs = ref_weights.get("pre_projection.scales").?;
    const rb = ref_weights.get("pre_projection.biases").?;
    var ref_deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_deq);
    try mlx.check(mlx.mlx_dequantize(&ref_deq, rw, rs, rb, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "affine", .{}, .{ .value = .bfloat16, .has_value = true }, s));
    var ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f32);
    try mlx.check(mlx.mlx_astype(&ref_f32, ref_deq, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ref_f32));
    const ref_vals = mlx.mlx_array_data_float32(ref_f32).?;

    // Flat-reshape the transposed loaded weight before the raw data read
    // (reshape materializes row-major; a transposed view's pointer lies).
    var got_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_f32);
    try mlx.check(mlx.mlx_astype(&got_f32, d.pre_proj_w_t, .float32, s));
    var got_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_flat);
    const flat_shape = [_]c_int{256 * 64};
    try mlx.check(mlx.mlx_reshape(&got_flat, got_f32, &flat_shape, 1, s));
    try mlx.check(mlx.mlx_array_eval(got_flat));
    const got_vals = mlx.mlx_array_data_float32(got_flat).?;
    for (0..64) |r| {
        for (0..256) |c| {
            // ref is [64, 256]; loaded is transposed [256, 64].
            try testing.expect(@abs(ref_vals[r * 256 + c] - got_vals[c * 64 + r]) < 1e-3);
        }
    }
}

test "DrafterConfig parses gemma-4-E4B drafter config.json shape" {
    const json =
        \\{
        \\  "model_type": "gemma4_assistant",
        \\  "backbone_hidden_size": 2560,
        \\  "num_centroids": 2048,
        \\  "centroid_intermediate_top_k": 32,
        \\  "use_ordered_embeddings": true,
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "hidden_size": 256,
        \\    "intermediate_size": 2048,
        \\    "num_hidden_layers": 4,
        \\    "num_attention_heads": 4,
        \\    "head_dim": 256,
        \\    "global_head_dim": 512,
        \\    "sliding_window": 512,
        \\    "vocab_size": 262144,
        \\    "rms_norm_eps": 1e-6,
        \\    "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\    "rope_parameters": {
        \\      "sliding_attention": {"rope_theta": 10000.0},
        \\      "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
        \\    }
        \\  }
        \\}
    ;
    var cfg = try parseConfigFromJson(testing.allocator, json);
    defer cfg.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 2560), cfg.backbone_hidden_size);
    try testing.expectEqual(@as(u32, 256), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 4), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 4), cfg.num_attention_heads);
    try testing.expectEqual(@as(u32, 256), cfg.head_dim);
    try testing.expectEqual(@as(u32, 512), cfg.global_head_dim);
    try testing.expectEqual(@as(u32, 2048), cfg.intermediate_size);
    try testing.expectEqual(@as(u32, 512), cfg.sliding_window);
    try testing.expectEqual(@as(u32, 262144), cfg.vocab_size);
    try testing.expect(cfg.tie_word_embeddings);
    try testing.expect(cfg.use_ordered_embeddings);
    try testing.expectEqual(@as(u32, 2048), cfg.num_centroids);
    try testing.expectEqual(@as(u32, 32), cfg.centroid_top_k);
    try testing.expectEqual(@as(usize, 4), cfg.layer_types.len);
    try testing.expectEqual(LayerType.sliding_attention, cfg.layer_types[0]);
    try testing.expectEqual(LayerType.full_attention, cfg.layer_types[3]);
    try testing.expectEqual(RopeKind.default, cfg.rope_sliding.kind);
    try testing.expectEqual(@as(f32, 10000.0), cfg.rope_sliding.theta);
    try testing.expectEqual(RopeKind.proportional, cfg.rope_full.kind);
    try testing.expectEqual(@as(f32, 1000000.0), cfg.rope_full.theta);
    try testing.expectEqual(@as(f32, 0.25), cfg.rope_full.partial_rotary_factor);
}

test "DrafterConfig accepts gemma4_unified_assistant model_type" {
    // Unified-architecture drafter (shipped with Gemma 4 12B) — same config
    // shape as the per-target gemma4_assistant; only the model_type string
    // differs. Backbone/vocab/layer-type compatibility is still enforced
    // structurally at bind time.
    const json =
        \\{
        \\  "model_type": "gemma4_unified_assistant",
        \\  "backbone_hidden_size": 3840,
        \\  "num_centroids": 2048,
        \\  "centroid_intermediate_top_k": 32,
        \\  "use_ordered_embeddings": true,
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "hidden_size": 256,
        \\    "intermediate_size": 2048,
        \\    "num_hidden_layers": 4,
        \\    "num_attention_heads": 4,
        \\    "head_dim": 256,
        \\    "global_head_dim": 512,
        \\    "sliding_window": 512,
        \\    "vocab_size": 262144,
        \\    "rms_norm_eps": 1e-6,
        \\    "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\    "rope_parameters": {
        \\      "sliding_attention": {"rope_theta": 10000.0},
        \\      "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
        \\    }
        \\  }
        \\}
    ;
    var cfg = try parseConfigFromJson(testing.allocator, json);
    defer cfg.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 3840), cfg.backbone_hidden_size);
    try testing.expectEqual(@as(u32, 262144), cfg.vocab_size);
}

test "DrafterConfig rejects unknown drafter model_type" {
    // Truly unsupported types still 400 at parse time. Kept as a tripwire
    // for typos in the supported_drafter_model_types set.
    const json =
        \\{"model_type": "made_up_arch", "backbone_hidden_size": 2560, "text_config": {}}
    ;
    const err = parseConfigFromJson(testing.allocator, json);
    try testing.expectError(error.UnsupportedDrafterArch, err);
}

test "DrafterModel.bind vocab/hidden compatibility checks (pure helper)" {
    // The compatibility predicate used inside `bind()`. Kept in sync with the
    // checks in `bind` so a divergence is loud in tests.
    const Drafter = struct { backbone: u32, vocab: u32 };
    const Target = struct { hidden: u32, vocab: u32 };
    const fn_compatible = struct {
        fn check(d: Drafter, t: Target) bool {
            if (d.backbone != t.hidden) return false;
            if (d.vocab != t.vocab) return false;
            return true;
        }
    }.check;

    // Matched: gemma-4-E4B drafter vs gemma-4-E4B target.
    try testing.expect(fn_compatible(.{ .backbone = 2560, .vocab = 262144 }, .{ .hidden = 2560, .vocab = 262144 }));
    // Mismatch: vocab_size differs (the real reproducer).
    try testing.expect(!fn_compatible(.{ .backbone = 2560, .vocab = 262144 }, .{ .hidden = 2560, .vocab = 248320 }));
    // Mismatch: backbone_hidden differs.
    try testing.expect(!fn_compatible(.{ .backbone = 2560, .vocab = 262144 }, .{ .hidden = 4096, .vocab = 262144 }));
}

test "DrafterConfig.layerHeadDim respects per-layer-type" {
    var layer_types = [_]LayerType{ .sliding_attention, .full_attention };
    const cfg = DrafterConfig{
        .backbone_hidden_size = 2560,
        .hidden_size = 256,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .head_dim = 256,
        .global_head_dim = 512,
        .intermediate_size = 2048,
        .sliding_window = 512,
        .layer_types = layer_types[0..],
        .rope_sliding = .{},
        .rope_full = .{ .kind = .proportional, .theta = 1000000.0 },
        .rms_norm_eps = 1e-6,
        .vocab_size = 262144,
        .tie_word_embeddings = true,
        .use_ordered_embeddings = true,
        .num_centroids = 2048,
        .centroid_top_k = 32,
    };
    try testing.expectEqual(@as(u32, 256), cfg.layerHeadDim(0));
    try testing.expectEqual(@as(u32, 512), cfg.layerHeadDim(1));
}

test "drafter-cache-view: the drafter query sits on the last cached token (mlx-vlm _mtp_draft_position)" {
    try testing.expectEqual(@as(c_int, 0), drafterCacheViewQueryPos(0));
    try testing.expectEqual(@as(c_int, 0), drafterCacheViewQueryPos(1));
    try testing.expectEqual(@as(c_int, 7999), drafterCacheViewQueryPos(8000));
}

test "drafter-cache-view: a sliding layer keeps the newest window of its view" {
    try testing.expectEqual(@as(c_int, 500), drafterCacheViewSlidingRows(500, 1024));
    try testing.expectEqual(@as(c_int, 1024), drafterCacheViewSlidingRows(1024, 1024));
    // A verify of 6 rows leaves a view of window + 5 rows.
    try testing.expectEqual(@as(c_int, 1024), drafterCacheViewSlidingRows(1029, 1024));
    // No window configured: the whole view.
    try testing.expectEqual(@as(c_int, 5000), drafterCacheViewSlidingRows(5000, 0));
}

test "drafter-cache-view: the old absolute-position sliding mask hides every key of a long context's tail view" {
    // The defect the drafter cache view fixes: at 8,000 cached tokens the target's sliding view holds its newest
    // 1,029 rows (window 1,024 plus a 6-row verify), indexed 0 to 1,028, while the old mask placed
    // the query at absolute position 8,000. Every key fell outside the window, so MLX's SDPA
    // returned zeros for all three sliding layers.
    const s = mlx.gpuStream();
    const mask = (try buildSwaMask(8000, 1029, 1024, s)) orelse return error.TestExpectedMask;
    defer _ = mlx.mlx_array_free(mask);
    var mask_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_f32);
    try mlx.check(mlx.mlx_astype(&mask_f32, mask, .float32, s));
    try mlx.check(mlx.mlx_array_eval(mask_f32));
    const vals = mlx.mlx_array_data_float32(mask_f32).?;
    for (vals[0..1029]) |v| try testing.expect(std.math.isInf(v) and v < 0);
    // Short context (whole history in the view): the old mask was a no-op, as it should be.
    try testing.expect((try buildSwaMask(500, 500, 1024, s)) == null);
}

test "drafter-cache-view: sliceTailRows keeps the newest rows of a [B, H, T, D] view" {
    const s = mlx.gpuStream();
    var data: [1 * 2 * 6 * 4]f32 = undefined;
    for (0..2) |hh| {
        for (0..6) |t| {
            for (0..4) |d| data[(hh * 6 + t) * 4 + d] = @floatFromInt(t);
        }
    }
    const shape = [_]c_int{ 1, 2, 6, 4 };
    const arr = mlx.mlx_array_new_data(&data, &shape, 4, .float32);
    defer _ = mlx.mlx_array_free(arr);
    const tail = try sliceTailRows(s, arr, 3);
    defer _ = mlx.mlx_array_free(tail);
    const tshape = mlx.getShape(tail);
    try testing.expectEqual(@as(c_int, 3), tshape[2]);
    try testing.expectEqual(@as(c_int, 4), tshape[3]);
    // Reshape materializes row-major before the raw read.
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const flat_shape = [_]c_int{2 * 3 * 4};
    try mlx.check(mlx.mlx_reshape(&flat, tail, &flat_shape, 1, s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const vals = mlx.mlx_array_data_float32(flat).?;
    try testing.expectEqual(@as(f32, 3.0), vals[0]); // head 0, oldest kept row = the fourth row
    try testing.expectEqual(@as(f32, 5.0), vals[2 * 4]); // head 0, newest row
    try testing.expectEqual(@as(f32, 3.0), vals[3 * 4]); // head 1, oldest kept row
    try testing.expectError(error.DrafterKvShape, sliceTailRows(s, arr, 7));
}

test "LayerType.fromString" {
    try testing.expectEqual(LayerType.sliding_attention, try LayerType.fromString("sliding_attention"));
    try testing.expectEqual(LayerType.full_attention, try LayerType.fromString("full_attention"));
    try testing.expectError(error.UnknownLayerType, LayerType.fromString("bogus"));
}

test "recommendedBlockSize per-target table (Gemma 4 family)" {
    // E2B class — small, ~30 layers in the Gemma 4 family.
    var c_e2b = ModelConfig{};
    c_e2b.model_type = "gemma4";
    c_e2b.num_hidden_layers = 30;
    c_e2b.num_experts = 0;
    try testing.expectEqual(@as(u32, 2), recommendedBlockSize(&c_e2b));

    // E4B class — middle weight, ~42 layers.
    var c_e4b = ModelConfig{};
    c_e4b.model_type = "gemma4";
    c_e4b.num_hidden_layers = 42;
    c_e4b.num_experts = 0;
    try testing.expectEqual(@as(u32, 4), recommendedBlockSize(&c_e4b));

    // 31B class — deep stack, ~60 layers; vLLM uses 8.
    var c_31b = ModelConfig{};
    c_31b.model_type = "gemma4";
    c_31b.num_hidden_layers = 60;
    c_31b.num_experts = 0;
    try testing.expectEqual(@as(u32, 8), recommendedBlockSize(&c_31b));

    // 26B-A4B MoE pins to 3 (its measured best with the gate off); its 30 layers would give 2 by depth and a
    // 60-layer MoE fixture 8, so both show the MoE branch decides.
    var c_26b_moe = ModelConfig{};
    c_26b_moe.model_type = "gemma4";
    c_26b_moe.num_hidden_layers = 30;
    c_26b_moe.num_experts = 128;
    try testing.expectEqual(@as(u32, 3), recommendedBlockSize(&c_26b_moe));
    var c_deep_moe = c_26b_moe;
    c_deep_moe.num_hidden_layers = 60;
    try testing.expectEqual(@as(u32, 3), recommendedBlockSize(&c_deep_moe));

    // Edge: cutoff boundaries.
    var c_55 = ModelConfig{};
    c_55.model_type = "gemma4";
    c_55.num_hidden_layers = 55;
    try testing.expectEqual(@as(u32, 4), recommendedBlockSize(&c_55));
    var c_56 = ModelConfig{};
    c_56.model_type = "gemma4";
    c_56.num_hidden_layers = 56;
    try testing.expectEqual(@as(u32, 8), recommendedBlockSize(&c_56));

    // Non-Gemma4: drafter rejects these at load time, but the helper
    // still returns a sane default (4) rather than crashing.
    var c_other = ModelConfig{};
    c_other.model_type = "qwen3";
    c_other.num_hidden_layers = 60;
    try testing.expectEqual(DEFAULT_BLOCK_SIZE, recommendedBlockSize(&c_other));
}

test "drafter-quant4: a 4-bit projection tracks the dense one, and the cut head scatters back to its ids" {
    const s = mlx.gpuStream();
    const IN = 128;
    const OUT = 64;
    var wf: [IN * OUT]f32 = undefined;
    for (0..IN) |i| {
        for (0..OUT) |o| wf[i * OUT + o] = @sin(@as(f32, @floatFromInt(i * 7 + o * 3))) * 0.05;
    }
    const wsh = [_]c_int{ IN, OUT };
    const w_raw = mlx.mlx_array_new_data(&wf, &wsh, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var w_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_t);
    try mlx.check(mlx.mlx_astype(&w_t, w_raw, .bfloat16, s));
    var xf: [IN]f32 = undefined;
    for (0..IN) |i| xf[i] = @cos(@as(f32, @floatFromInt(i))) * 0.5;
    const xsh = [_]c_int{ 1, 1, IN };
    const x_raw = mlx.mlx_array_new_data(&xf, &xsh, 3, .float32);
    defer _ = mlx.mlx_array_free(x_raw);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, x_raw, .bfloat16, s));

    const dense = try linFn(x, w_t, null, s);
    defer _ = mlx.mlx_array_free(dense);
    var q = try quantizeT(w_t, s);
    defer q.deinit();
    const quant = try linFn(x, w_t, q, s);
    defer _ = mlx.mlx_array_free(quant);
    try testing.expectEqual(@as(c_int, OUT), mlx.getShape(quant)[2]);
    var df = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(df);
    try mlx.check(mlx.mlx_astype(&df, dense, .float32, s));
    try mlx.check(mlx.mlx_array_eval(df));
    var qf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qf);
    try mlx.check(mlx.mlx_astype(&qf, quant, .float32, s));
    try mlx.check(mlx.mlx_array_eval(qf));
    const dv = mlx.mlx_array_data_float32(df).?;
    const qv = mlx.mlx_array_data_float32(qf).?;
    // Orientation: the 4-bit path equals x times its own dequantized rows, transposed (tight); against the dense
    // weight it only tracks within 4-bit error (loose).
    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_dequantize(&deq, q.w, q.sc, q.bi, mlx.mlx_optional_int.some(DRAFTER_QUANT4_GROUP), mlx.mlx_optional_int.some(DRAFTER_QUANT4_BITS), "affine", .{}, .{ .value = .bfloat16, .has_value = true }, s));
    var deq_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq_t);
    try mlx.check(mlx.mlx_transpose_axes(&deq_t, deq, &[_]c_int{ 1, 0 }, 2, s));
    const ref = try linFn(x, deq_t, null, s);
    defer _ = mlx.mlx_array_free(ref);
    var rf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rf);
    try mlx.check(mlx.mlx_astype(&rf, ref, .float32, s));
    try mlx.check(mlx.mlx_array_eval(rf));
    const rv = mlx.mlx_array_data_float32(rf).?;
    var max_ref: f32 = 0;
    var max_err_dense: f32 = 0;
    var max_err_deq: f32 = 0;
    for (0..OUT) |o| {
        // @max drops a NaN, so a nonfinite output would pass the tolerances below: reject it first (Codex).
        try testing.expect(std.math.isFinite(qv[o]) and std.math.isFinite(dv[o]) and std.math.isFinite(rv[o]));
        max_ref = @max(max_ref, @abs(dv[o]));
        max_err_dense = @max(max_err_dense, @abs(dv[o] - qv[o]));
        max_err_deq = @max(max_err_deq, @abs(rv[o] - qv[o]));
    }
    try testing.expect(max_ref > 0.01);
    try testing.expect(max_err_deq < 0.02 * max_ref + 1.0e-3);
    try testing.expect(max_err_dense < 0.5 * max_ref);

    // Cut head: K = 3 kept ids {5, 0, 7} of a vocab of 8.
    const ykf = [_]f32{ 1.0, 2.0, 3.0 };
    const yksh = [_]c_int{ 1, 1, 3 };
    const yk = mlx.mlx_array_new_data(&ykf, &yksh, 3, .float32);
    defer _ = mlx.mlx_array_free(yk);
    const ids = [_]i32{ 5, 0, 7 };
    const idsh = [_]c_int{3};
    const idx = mlx.mlx_array_new_data(&ids, &idsh, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    const full = try drafterQuant4ScatterHead(yk, idx, 8, s);
    defer _ = mlx.mlx_array_free(full);
    try mlx.check(mlx.mlx_array_eval(full));
    const fsh = mlx.getShape(full);
    try testing.expectEqual(@as(c_int, 8), fsh[2]);
    const fv = mlx.mlx_array_data_float32(full).?;
    try testing.expectEqual(@as(f32, 2.0), fv[0]);
    try testing.expectEqual(@as(f32, 1.0), fv[5]);
    try testing.expectEqual(@as(f32, 3.0), fv[7]);
    for ([_]usize{ 1, 2, 3, 4, 6 }) |i| try testing.expect(fv[i] < -1.0e29);
}

test "drafter-bf16-scalars: a float32 scalar array promotes a bf16 activation, the step's bf16 scalars keep GeGLU in bf16" {
    const s = mlx.gpuStream();
    const N = 64;
    var gf: [N]f32 = undefined;
    for (0..N) |i| gf[i] = @sin(@as(f32, @floatFromInt(i))) * 2.0;
    const sh = [_]c_int{ 1, 1, N };
    const g_raw = mlx.mlx_array_new_data(&gf, &sh, 3, .float32);
    defer _ = mlx.mlx_array_free(g_raw);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_astype(&g, g_raw, .bfloat16, s));

    // The mechanism: bf16 times a float32 0-d array is float32 in MLX.
    const f = mlx.mlx_array_new_float(0.5);
    defer _ = mlx.mlx_array_free(f);
    var promoted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(promoted);
    try mlx.check(mlx.mlx_multiply(&promoted, g, f, s));
    try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(promoted));

    // The fix (default, LESTO_DRAFTER_BF16_SCALARS_OFF unset in tests): the step scalar is bf16 and GeGLU stays bf16.
    if (!drafterBf16ScalarsOn()) return error.SkipZigTest;
    const sc = try stepScalar(0.5, s);
    defer _ = mlx.mlx_array_free(sc);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(sc));
    const out = try geglu(g, g, s);
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(out));
}

fn fusedSeamsTestBitsEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b)) return false;
    var va = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(va);
    var vb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vb);
    try mlx.check(mlx.mlx_view(&va, a, .uint16, s));
    try mlx.check(mlx.mlx_view(&vb, b, .uint16, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, va, vb, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

fn fusedSeamsTestBf16(rnd: std.Random, n: usize, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
    const sh = [_]c_int{ 1, 1, @intCast(n) };
    const raw = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

test "drafter-fused-seams: the GeGLU kernel equals the composed chain bit for bit" {
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!drafterBf16ScalarsOn()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x173F);
    const rnd = prng.random();
    // the drafter's MLP width, and gate ranges from the small values to the tanh's saturation
    for ([_]f32{ 0.05, 1.0, 4.0, 12.0 }) |scale| {
        const gate = try fusedSeamsTestBf16(rnd, 2112 * 3, scale, s);
        defer _ = mlx.mlx_array_free(gate);
        const up = try fusedSeamsTestBf16(rnd, 2112 * 3, 3.0, s);
        defer _ = mlx.mlx_array_free(up);
        const ref = try geglu(gate, up, s);
        defer _ = mlx.mlx_array_free(ref);
        const k = try gegluConsts(s);
        const got = (try gegluFused(gate, up, k, s)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        try testing.expect(try fusedSeamsTestBitsEqual(got, ref, s));
    }
    // a float32 operand declines (the chain would run in another type)
    const g32 = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(g32);
    const gate = try fusedSeamsTestBf16(rnd, 16, 1.0, s);
    defer _ = mlx.mlx_array_free(gate);
    try testing.expect((try gegluFused(gate, g32, try gegluConsts(s), s)) == null);
}

test "drafter-fused-seams: both residual-norm seams equal the composed norms, adds and layer scalar bit for bit" {
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x173F5);
    const rnd = prng.random();
    const D: usize = 2816;
    const eps: f32 = 1e-6;
    const residual = try fusedSeamsTestBf16(rnd, D, 4.0, s);
    defer _ = mlx.mlx_array_free(residual);
    const branch = try fusedSeamsTestBf16(rnd, D, 2.0, s);
    defer _ = mlx.mlx_array_free(branch);
    // norm weights are [D]
    var w1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1);
    var w2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2);
    {
        const a = try fusedSeamsTestBf16(rnd, D, 1.5, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try fusedSeamsTestBf16(rnd, D, 1.5, s);
        defer _ = mlx.mlx_array_free(b);
        const flat = [_]c_int{@intCast(D)};
        try mlx.check(mlx.mlx_reshape(&w1, a, &flat, 1, s));
        try mlx.check(mlx.mlx_reshape(&w2, b, &flat, 1, s));
    }
    var scalar = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scalar);
    {
        const f = mlx.mlx_array_new_float(0.6171875);
        defer _ = mlx.mlx_array_free(f);
        const one = [_]c_int{1};
        var f1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f1);
        try mlx.check(mlx.mlx_reshape(&f1, f, &one, 1, s));
        try mlx.check(mlx.mlx_astype(&scalar, f1, .bfloat16, s));
    }
    for ([_]bool{ false, true }) |scaled| {
        // composed: h = residual + rms_norm(branch, w1) [* scalar]; normed = rms_norm(h, w2)
        const bn = try rmsNormFn(branch, w1, eps, s);
        defer _ = mlx.mlx_array_free(bn);
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, residual, bn, s));
        var h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h);
        if (scaled) try mlx.check(mlx.mlx_multiply(&h, sum, scalar, s)) else try mlx.check(mlx.mlx_array_set(&h, sum));
        const normed = try rmsNormFn(h, w2, eps, s);
        defer _ = mlx.mlx_array_free(normed);
        const r = (try transformer_mod.fusedResidualNorm(s, residual, branch, .{
            .w1 = w1,
            .eps1 = drafterEpsArr(eps),
            .scale = if (scaled) scalar else .{ .ctx = null },
            .w_post = w2,
            .eps = drafterEpsArr(eps),
        })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(r.sum);
        defer _ = mlx.mlx_array_free(r.normed);
        try testing.expect(try fusedSeamsTestBitsEqual(r.sum, h, s));
        try testing.expect(try fusedSeamsTestBitsEqual(r.normed, normed, s));
    }
}
