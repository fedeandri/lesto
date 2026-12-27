//! Refuse old environment switches instead of silently running on defaults.
const std = @import("std");

const prefix = "MLX_SERVE_";

// Only a flag the parser will act on immediately can bypass the check.
// In particular, --prompt --help is a request to run a prompt.
pub fn isInfoRequest(argv: []const [*:0]const u8) bool {
    if (argv.len < 2) return false;
    const i: usize = if (std.mem.eql(u8, std.mem.span(argv[1]), "serve")) 2 else 1;
    if (argv.len <= i) return false;
    const flag = std.mem.span(argv[i]);
    return std.mem.eql(u8, flag, "--version") or std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h");
}

fn contains(suffixes: []const []const u8, suffix: []const u8) bool {
    for (suffixes) |s| if (std.mem.eql(u8, s, suffix)) return true;
    return false;
}

/// Takes only keys, never values. Report every problem before refusing startup.
pub fn check(names: []const []const u8, out: *std.Io.Writer) !bool {
    var ok = true;
    for (names) |name| {
        if (!std.mem.startsWith(u8, name, prefix)) continue;
        ok = false;
        const suffix = name[prefix.len..];
        try out.print("lesto: cannot start: {f} ", .{std.zig.fmtString(name)});
        if (contains(&renamed, suffix)) {
            try out.print("was renamed to LESTO_{s}\n", .{suffix});
        } else if (contains(&removed, suffix)) {
            try out.writeAll("was removed\n");
        } else {
            try out.writeAll("is unknown\n");
        }
    }
    return ok;
}

// Suffixes only. tests/test_old_names.py checks these against the engine reads.
const renamed = [_][]const u8{
    "ANSWER_MASK_OFF",
    "BONSAI_INT8_PREFILL",
    "BUDGET_TRIM_NO_COPY",
    "CACHE_LIMIT",
    "COMPILE_FORWARD",
    "DECODE_ASYNC_LADDER",
    "DECODE_ATTN_ONEROW",
    "DECODE_ATTN_ONEROW_MIN_KEYS",
    "DECODE_FWD_UBENCH",
    "DECODE_FWD_UBENCH_KV",
    "DECODE_FWD_UBENCH_S",
    "DECODE_FWD_UBENCH_TREE",
    "DECODE_GRAPH_DUMP",
    "DECODE_LANES",
    "DECODE_LANES_N",
    "DECODE_OPS_ONLY_COMMIT_OFF",
    "DECODE_PROFILE",
    "DEFERRED_CACHE_COMMIT",
    "DEFERRED_TURN_CLEAR",
    "DENSE_ON_NE",
    "DFLASH",
    "DFLASH_CHOOSER",
    "DFLASH_DRAFT_HEAD_BITS",
    "DFLASH_MARKOV",
    "DFLASH_QUANT_BITS",
    "DFLASH_SAMPLED_DRAFTS",
    "DFLASH_SELECTOR",
    "DFLASH_TRACE",
    "DISPATCH_PROBE",
    "DOWNRED_ROWS_SPLIT",
    "DRAFTER_BF16_SCALARS_OFF",
    "DRAFTER_CACHE_VIEW_OFF",
    "DRAFTER_FUSED_SEAMS",
    "DRAFTER_HEAD_4BIT",
    "DRAFTER_HEAD_4BIT_FULL_VOCAB",
    "DRAFTER_HEAD_KEEP_LIST",
    "DRAFTER_IDS_LOG",
    "DRAFTER_LAYERS_4BIT",
    "DRAFTER_LOOP_GUARD_PER_TOKEN",
    "DRAFTER_LOW_RANK_HEAD",
    "DRAFTER_NO_GATE",
    "DRAFTER_NO_SNAPSHOT",
    "DRAFTER_OPS_LIMIT_COMMIT",
    "DRAFTER_ROLLBACK_OFF",
    "DRAFTER_ROUND_LOG",
    "DRAFTER_ROUND_TIME",
    "DRAFTER_ROUND_TRACE",
    "DRAFTS_EARLY_SUBMIT_OFF",
    "DRAFT_AHEAD",
    "DRAFT_AHEAD_SHORT",
    "DRAFT_UBENCH",
    "DRAFT_UBENCH_PARTS",
    "DUMP_RESTORE",
    "F16_NARROW_1D",
    "FIRST_TOKEN_PREBUILD_OFF",
    "FORCE_BATCHED",
    "FORCE_GPU_FAMILY_FALLBACK",
    "FUSED_256",
    "FUSED_256_BUDGET",
    "FUSED_256_CAUSAL",
    "GATEUP_ROWS_SWAP",
    "GATEUP_ROWS_UNION",
    "GPU_CEILING_MB",
    "GQMM_UBENCH",
    "HEAD_SHORTLIST",
    "HEAD_SHORTLIST_ARGMAX_OFF",
    "HEAD_SHORTLIST_CHECK",
    "HEAD_SHORTLIST_SELECT_OFF",
    "HEAD_SHORTLIST_THRESHOLD_OFF",
    "HEAD_SHORTLIST_TOPK",
    "HEAD_TAIL_OFF",
    "HEAD_WIDE_ROWS",
    "INT8_QK",
    "KEEP_RESIDENT_S",
    "KEEP_WARM_MS",
    "KEEP_WARM_OFF",
    "KERNEL_TABLE",
    "KROW_FORWARD_PROBE",
    "KROW_FORWARD_PROBE_BOTH_K",
    "KROW_FORWARD_PROBE_KMAX",
    "KROW_FORWARD_PROBE_REPS",
    "KVQ_UBENCH",
    "KV_ATTN_FUSED",
    "KV_ATTN_KERNEL",
    "KV_ATTN_MIN_TK",
    "KV_ATTN_VERIFY",
    "KV_GROW",
    "KV_RESERVE",
    "KV_REUSE_OFF",
    "KV_WRITE_IN_PLACE_OFF",
    "LATIN_HEAD_OFF",
    "LAYER_CAP",
    "LAYER_PREFETCH_OFF",
    "LOOP_TRIM",
    "MLX_ERROR_LATCH",
    "MLX_FAULT_CHUNK",
    "MLX_FAULT_KIND",
    "MLX_FAULT_STEP",
    "MOE_AFFINE4",
    "MOE_BATCHED_DECODE",
    "MOE_DOWN_REDUCE_FUSED",
    "MOE_DOWN_ROWS4_OFF",
    "MOE_GATEUP_FUSED",
    "MOE_GATHER_DECODE",
    "MOE_GATHER_QMV_OFF",
    "MOE_GATHER_TRACE",
    "MOE_GATHER_UBENCH",
    "MOE_PREFILL_FUSED_CHECK",
    "MOE_PREFILL_FUSED_OFF",
    "MOE_PREFILL_REDUCE_2816_OFF",
    "MOE_ROUTER_FUSED",
    "MOE_ROWS_FUSED",
    "MOE_ROWS_GELU_OFF",
    "MOE_ROWS_LAYOUT",
    "MOE_ROWS_LAYOUT_DOWN",
    "MOE_ROWS_LAYOUT_GATEUP",
    "MOE_SHORT_PREFILL_ONE_EVAL_OFF",
    "MOE_VERIFY_ROWS",
    "MOE_WSUM_UBENCH",
    "MTP_DEPTH_POLICY",
    "MTP_EV_COSTS",
    "MTP_TRACE",
    "NAX_SDPA",
    "PLD_ROUND_LOG",
    "PLD_ROW_EXACT",
    "PREFILL_CHUNK",
    "PREFILL_CHUNK_ADAPTIVE",
    "PREFILL_CHUNK_CTX_BAR",
    "PREFILL_CHUNK_PER_REQUEST",
    "PREFILL_DECODE_SHARE",
    "PREFILL_DQ_GEMM",
    "PREFILL_INTERLEAVE",
    "PREFILL_LAST_EVAL_SKIP_OFF",
    "PREFILL_QMM_UBENCH",
    "PREFILL_TRACE",
    "PREFIX_SSD_FIRST",
    "QK_JOINED_OFF",
    "QK_NORM_ROPE_FUSED",
    "QMV_H2",
    "RAW_DUMP_FILE",
    "RESTORE_MOVE",
    "ROUND_COST_PERSIST",
    "ROUTER_KERNEL_CHECK",
    "ROUTER_KERNEL_OFF",
    "ROUTER_SPLIT_PIN",
    "ROW_PROBE",
    "ROW_PROBE_COUNT",
    "ROW_PROBE_ROWS",
    "SDPA_SPLIT",
    "SEAM_ROUTER_NORM_OFF",
    "SIMD_QMM_DECODE",
    "SLIDING_BLOCK_TRIM",
    "SLIDING_RING",
    "SLIDING_RING_SINK",
    "SSD_CHUNK_SHARE",
    "SSD_WRITE_THROUGH",
    "STEP_TRACE",
    "SUPPRESS_MASK_NATIVE_DTYPE_OFF",
    "SUPPRESS_RESERVED",
    "SWIGLU_FUSED",
    "TOPK_SCHEDULE",
    "TOPK_SCHEDULE_VERIFY_ADVANCE_OFF",
    "TUNE_FAKE_SIGNALS",
    "VERIFY_ATTN_PASS1_PAIRED",
    "VERIFY_ATTN_ROWS",
    "VERIFY_BLOCK_KV_OFF",
    "VERIFY_BLOCK_QK_OFF",
    "VERIFY_BLOCK_SDPA_OFF",
    "VERIFY_COMMIT_MB",
    "VERIFY_HEAD_READ_ONCE",
    "VERIFY_QMM",
    "VERIFY_QMM_CROSSROW",
    "VERIFY_QMM_MIXED_PLAIN",
    "VERIFY_QMM_NAX",
    "VERIFY_QMM_NAX_MIN_M",
    "VERIFY_QMM_NAX_MIXED",
    "VERIFY_QMV_ROWS",
    "VERIFY_ROUTER_ROWS",
    "VERIFY_ROUTER_SPLITK",
    "VERIFY_ROW_ATTN",
    "VERIFY_ROW_HEAD",
    "VERIFY_ROW_MOE",
    "VERIFY_ROW_MOE_FUSED",
    "VERIFY_ROW_QMM",
    "VERIFY_SEAMS",
    "VERIFY_WIDTH_UBENCH",
    "VQMM_BN",
    "VQMM_FN_UBENCH",
    "VQMM_KPARTS",
    "VQMM_MIXED_UBENCH",
    "VQMM_PARITY_DEBUG",
    "VQMM_UBENCH",
    "WIRED",
    "WIRED_SLACK_MB",

    // Test harness, not read by the engine.
    "BINARY",
    "MODEL_ROOTS",
    "TEST_EXTRA_ARGS",
    "TEST_MODEL",
};

const removed = [_][]const u8{
    "ADD_RMSNORM_FUSED",
    "ATTN_GATE_FUSED",
    "DECODE_ATTN_QUANT",
    "DECODE_ATTN_QUANT_NVFP4_FROM",
    "DECODE_ATTN_QUANT_REQUANT",
    "DFLASH_COPY",
    "DFLASH_ROWS",
    "FUSED_QKV",
    "HC_PREFILL",
    "MOE_BANK_VIEWS",
    "QSA_HISTORY_SHARE",
    "SKIP_MEM_PREFLIGHT",
    "VISION_CHUNKED",
};

test "only help and version requests bypass the environment check" {
    const expect = std.testing.expect;
    try expect(isInfoRequest(&.{ "lesto", "--version" }));
    try expect(isInfoRequest(&.{ "lesto", "--help" }));
    try expect(isInfoRequest(&.{ "lesto", "serve", "--help" }));
    try expect(isInfoRequest(&.{ "lesto", "-h" }));
    try expect(isInfoRequest(&.{ "lesto", "serve", "-h" }));
    try expect(!isInfoRequest(&.{"lesto"}));
    try expect(!isInfoRequest(&.{ "lesto", "serve" }));
    try expect(!isInfoRequest(&.{ "lesto", "tune", "--background" }));
    try expect(!isInfoRequest(&.{ "lesto", "tune", "--help" }));
    try expect(!isInfoRequest(&.{ "lesto", "clear-dense-ne" }));
    try expect(!isInfoRequest(&.{ "lesto", "--prompt", "--help" }));
}

test "no old prefix allows startup without output" {
    var buf: [128]u8 = undefined;
    var out = std.Io.Writer.fixed(&buf);
    try std.testing.expect(try check(&.{}, &out));
    try std.testing.expect(try check(&.{ "LESTO_PREFILL_CHUNK", "MLX_SERVE", "X_MLX_SERVE_X", "mlx_serve_x", "MLX_LESTO_X" }, &out));
    try std.testing.expectEqualStrings("", out.buffered());
}

test "a single old name is enough to refuse startup" {
    for ([_][]const u8{ "MLX_SERVE_VERIFY_BLOCK_KV_OFF", "MLX_SERVE_QSA_HISTORY_SHARE", "MLX_SERVE_UNKNOWN" }) |name| {
        var buf: [128]u8 = undefined;
        var out = std.Io.Writer.fixed(&buf);
        try std.testing.expect(!try check(&.{name}, &out));
        try std.testing.expect(std.mem.indexOf(u8, out.buffered(), name) != null);
    }
}

test "old keys refuse startup together, even beside their replacements" {
    var buf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&buf);
    const ok = try check(&.{
        "MLX_SERVE_PREFILL_CHUNK",
        "LESTO_PREFILL_CHUNK",
        "MLX_SERVE_DFLASH_ROWS",
        "MLX_SERVE_TIMING_TESTS",
        "MLX_SERVE_BINARY",
        "HOME",
        "MLX_SERVE_",
        "MLX_SERVE_FOO\nBAR",
    }, &out);
    try std.testing.expect(!ok);
    try std.testing.expectEqualStrings(
        \\lesto: cannot start: MLX_SERVE_PREFILL_CHUNK was renamed to LESTO_PREFILL_CHUNK
        \\lesto: cannot start: MLX_SERVE_DFLASH_ROWS was removed
        \\lesto: cannot start: MLX_SERVE_TIMING_TESTS is unknown
        \\lesto: cannot start: MLX_SERVE_BINARY was renamed to LESTO_BINARY
        \\lesto: cannot start: MLX_SERVE_ is unknown
        \\lesto: cannot start: MLX_SERVE_FOO\nBAR is unknown
        \\
    , out.buffered());
}
