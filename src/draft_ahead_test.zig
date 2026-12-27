const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const ahead = @import("drafter_ahead.zig");
const drafter = @import("drafter.zig");
const onerow = @import("decode_attn_onerow_served.zig");
const bit_identity = @import("bit_identity.zig");
const transformer = @import("transformer.zig");
const model = @import("model.zig");
const tokenizer = @import("tokenizer.zig");
const Generator = @import("generate.zig").Generator;

fn randomBf16(rnd: std.Random, shape: [4]c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const lo = mlx.mlx_array_new_float(-scale);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(hi);
    var vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals);
    try mlx.check(mlx.mlx_random_uniform(&vals, lo, hi, &shape, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, vals, .bfloat16, s));
    return out;
}

fn expectCount(expected: i32, a: mlx.mlx_array) !void {
    try testing.expectEqual(mlx.mlx_dtype.int32, mlx.mlx_array_dtype(a));
    try mlx.check(mlx.mlx_array_eval(a));
    var got: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&got, a));
    try testing.expectEqual(expected, got);
}

test "draft-ahead clamp: out-of-range counts give the exact endpoint attention" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var buf: [128]u8 = undefined;
    const arch = transformer.gpuArchitecture(&buf) orelse return error.TestArchitectureLookupFailed;
    if (!std.mem.endsWith(u8, arch, "s")) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const saved = onerow.test_on;
    defer onerow.test_on = saved;
    onerow.test_on = true;
    var prng = std.Random.DefaultPrng.init(0xadda10);
    const n_lo = 2046;
    for ([_]i32{ 3, -1 }, [_]i32{ 2, 0 }) |input, expected| {
        const raw = mlx.mlx_array_new_data(&input, &.{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(raw);
        const endpoint = mlx.mlx_array_new_int(expected);
        defer _ = mlx.mlx_array_free(endpoint);
        var tally: bit_identity.Bf16Tally = .{};
        while (tally.elements < bit_identity.MIN_ELEMENTS) {
            const q = try randomBf16(prng.random(), .{ 1, 16, 1, 512 }, 1.0, s);
            defer _ = mlx.mlx_array_free(q);
            const kv = try randomBf16(prng.random(), .{ 1, 2, n_lo + 2, 512 }, 0.1, s);
            defer _ = mlx.mlx_array_free(kv);
            const a = try ahead.clampDeviceCount(s, raw);
            defer _ = mlx.mlx_array_free(a);
            const got = (try onerow.sdpaDeviceKeys(s, q, kv, kv, 1, &transformer.gpuArchitecture, n_lo, a)) orelse return error.TestUnexpectedDecline;
            defer _ = mlx.mlx_array_free(got);
            const ref = (try onerow.sdpaDeviceKeys(s, q, kv, kv, 1, &transformer.gpuArchitecture, n_lo, endpoint)) orelse return error.TestUnexpectedDecline;
            defer _ = mlx.mlx_array_free(ref);
            try tally.add(got, ref, s);
            if (tally.calls == 1) try expectCount(expected, a);
        }
        try tally.expectIdentical("draft-ahead clamped global keys");
    }
}

test "draft-ahead accepted count: only the longest matching prefix counts" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const rows = [_]u32{ 17, 29, 41 };
    const verify = mlx.mlx_array_new_data(&rows, &.{ 1, 3 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(verify);
    for ([_]bool{ false, true }) |first| {
        for ([_]bool{ false, true }) |second| {
            const x: u32 = if (first) 17 else 5;
            const y: u32 = if (second) 29 else 41;
            const d0 = mlx.mlx_array_new_data(&x, &.{ 1, 1 }, 2, .uint32);
            defer _ = mlx.mlx_array_free(d0);
            const d1 = mlx.mlx_array_new_data(&y, &.{ 1, 1 }, 2, .uint32);
            defer _ = mlx.mlx_array_free(d1);
            const a = try ahead.deviceAccepted(s, .{ d0, d1 }, verify);
            defer _ = mlx.mlx_array_free(a);
            try testing.expectEqualSlices(c_int, &.{1}, mlx.getShape(a));
            try expectCount(if (!first) 0 else if (!second) 1 else 2, a);
        }
    }
}

test "draft-ahead host table bound: dispatch covers the highest device N without crossing partitions" {
    for ([_]c_int{ 1025, 2046, 4095, 8190, 8193, 32766, 32769, 65534, 65537 }) |n_lo| {
        const p = onerow.deviceKeysPlan(n_lo) orelse return error.TestUnexpectedDecline;
        try testing.expectEqual(n_lo + 2, p.table()[1]);
    }
    for ([_]c_int{ 1023, 1024, 8191, 8192, 32767, 32768, 65535, 65536 }) |n_lo| {
        try testing.expect(onerow.deviceKeysPlan(n_lo) == null);
    }
}

test "draft-ahead sliding rows: masked post-verify view equals the truncated cache tail" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(0xadda11);
    const window = 1024;
    const anchor = window + 37;
    for ([_]i32{ 0, 1, 2 }) |accepted| {
        const a = mlx.mlx_array_new_data(&accepted, &.{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(a);
        var tally: bit_identity.Bf16Tally = .{};
        var elements: usize = 0;
        while (elements < bit_identity.MIN_ELEMENTS) {
            const q = try randomBf16(prng.random(), .{ 1, 16, 1, 256 }, 1.0, s);
            defer _ = mlx.mlx_array_free(q);
            const k = try randomBf16(prng.random(), .{ 1, 8, anchor + 3, 256 }, 0.1, s);
            defer _ = mlx.mlx_array_free(k);
            const v = try randomBf16(prng.random(), .{ 1, 8, anchor + 3, 256 }, 1.0, s);
            defer _ = mlx.mlx_array_free(v);
            var cache = try transformer.KVCache.init(testing.allocator, 1);
            defer cache.deinit();
            var post = try cache.update(0, k, v, s, window + 2);
            defer post.deinit();
            try testing.expectEqual(@as(c_int, window + 2), mlx.getShape(post.k)[2]);
            const mask = try ahead.slidingKeepMask(s, a, window);
            defer _ = mlx.mlx_array_free(mask);
            var got = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&got, q, post.k, post.v, 1, "array", mask, .{}, false, s));

            try cache.truncate(@intCast(anchor + 1 + accepted), s);
            var kept = try cache.denseView(0, s);
            defer kept.deinit();
            const n = drafter.drafterCacheViewSlidingRows(mlx.getShape(kept.k)[2], window);
            const kt = try drafter.sliceTailRows(s, kept.k, n);
            defer _ = mlx.mlx_array_free(kt);
            const vt = try drafter.sliceTailRows(s, kept.v, n);
            defer _ = mlx.mlx_array_free(vt);
            var ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref);
            const none = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(none);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref, q, kt, vt, 1, "", none, .{}, false, s));
            try testing.expectEqualSlices(c_int, mlx.getShape(q), mlx.getShape(ref));
            try testing.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
            elements += mlx.mlx_array_size(got);
            if (accepted == 0) {
                try tally.add(got, ref, s);
                continue;
            }

            // Post-verify row zero is at anchor + 1 - window. Compare every
            // mask bit with the absolute range of the truncated key tail.
            try testing.expectEqualSlices(c_int, &.{ 1, 1, 1, window + 2 }, mlx.getShape(mask));
            try mlx.check(mlx.mlx_array_eval(mask));
            const keep = mlx.mlx_array_data_bool(mask) orelse return error.MlxArrayDataNull;
            const first = cache.step - @as(usize, @intCast(mlx.getShape(kt)[2]));
            for (anchor + 1 - window..anchor + 3, 0..) |pos, row| {
                try testing.expectEqual(pos >= first and pos < cache.step, keep[row]);
            }

            // Shifting the window can change the reduction order and thus bf16
            // rounding. On an M4 Pro at accepted = 1, 77 of 245 calls differed
            // (87 of 1,003,520 elements). Allow 1% relative error for one bf16
            // step (at most 1/128), plus 1e-6 absolute for cancellation near zero.
            try mlx.check(mlx.mlx_array_eval(got));
            try mlx.check(mlx.mlx_array_eval(ref));
            const g = mlx.mlx_array_data_bfloat16(got) orelse return error.MlxArrayDataNull;
            const r = mlx.mlx_array_data_bfloat16(ref) orelse return error.MlxArrayDataNull;
            const gs = mlx.mlx_array_strides(got);
            const rs = mlx.mlx_array_strides(ref);
            for (0..16) |head| {
                for (0..256) |col| {
                    const actual: f32 = @bitCast(@as(u32, g[head * gs[1] + col * gs[3]]) << 16);
                    const expected: f32 = @bitCast(@as(u32, r[head * rs[1] + col * rs[3]]) << 16);
                    try testing.expect(@abs(actual - expected) <= 1e-6 + 0.01 * @abs(expected));
                }
            }
        }
        if (accepted == 0) try tally.expectIdentical("draft-ahead sliding tail");
    }
}

test "draft-ahead drafts equal today: greedy Gemma rounds match with and without ahead" {
    const path = std.c.getenv("DRAFT_AHEAD_TEST_MODEL") orelse return error.SkipZigTest;
    const dir = std.mem.span(path);
    if (dir.len == 0) return error.SkipZigTest;
    const io = testing.io;
    const alloc = testing.allocator;
    var cfg = try model.parseConfig(io, alloc, dir);
    defer cfg.deinit(alloc);
    var weights = try model.loadWeights(io, alloc, dir);
    defer weights.deinit();
    model.resolveWeightPrefix(&cfg, &weights);
    var xfm = try transformer.Transformer.init(io, alloc, cfg, &weights);
    defer xfm.deinit();
    var tok = try tokenizer.loadTokenizer(io, alloc, dir);
    defer tok.deinit();
    const sidecar = try std.fmt.allocPrint(alloc, "{s}/drafter", .{dir});
    defer alloc.free(sidecar);
    var assistant = try drafter.loadDrafter(io, alloc, xfm.s, sidecar, cfg.isMoe());
    defer assistant.deinit();
    try assistant.bind(&xfm);

    const line = try tok.encode(alloc, "The quick brown fox jumps over the lazy dog.\n");
    defer alloc.free(line);
    try testing.expect(line.len > 0);
    var prompt = std.ArrayList(u32).empty;
    defer prompt.deinit(alloc);
    while (prompt.items.len < 4100) try prompt.appendSlice(alloc, line);
    const budget = 36;
    var tokens: [budget]u32 = undefined;
    var drafts: [budget][2]u32 = undefined;
    var rounds: usize = 0;
    var adoptions: usize = 0;
    for ([_]bool{ false, true }) |enabled| {
        try xfm.resetCache();
        var gen = try Generator.initWithOptions(io, alloc, &xfm, &tok, prompt.items, budget, .{ .temperature = 0 }, &.{}, .{
            .drafter_enabled = true,
            .drafter = &assistant,
            .drafter_block_size = 3,
        });
        defer gen.deinit(alloc);
        gen.draft_ahead_on = enabled;
        var pos: usize = 0;
        var round: usize = 0;
        while (pos < budget) : (round += 1) {
            const result = (try gen.nextDrafter(alloc)) orelse return error.EarlyStop;
            defer alloc.free(result.tokens);
            try testing.expectEqual(round + 1, gen.drafter_attempted);
            const end = pos + result.tokens.len;
            try testing.expect(end > pos and end <= budget);
            if (!enabled) {
                try testing.expect(!gen.draft_test_round.adopted);
                @memcpy(tokens[pos..end], result.tokens);
                drafts[round] = gen.draft_test_round.ids;
            } else {
                try testing.expect(round < rounds);
                try testing.expectEqualSlices(u32, tokens[pos..end], result.tokens);
                try testing.expectEqualSlices(u32, &drafts[round], &gen.draft_test_round.ids);
                if (gen.draft_test_round.adopted) adoptions += 1;
            }
            pos = end;
        }
        try testing.expect(round >= 12);
        if (enabled) try testing.expectEqual(rounds, round) else rounds = round;
    }
    try testing.expect(adoptions > 0);
}

// A small tied head and MLP, but the real sliding and global attention shapes.
// The model borrows these arrays so the test needs no checkpoint.
const RingWeights = struct {
    s: mlx.mlx_stream,
    rnd: std.Random,
    arrays: std.ArrayList(mlx.mlx_array) = .empty,
    types: [2]drafter.LayerType = .{ .sliding_attention, .full_attention },
    layers: [2]drafter.DrafterLayer = undefined,

    fn deinit(self: *RingWeights) void {
        for (self.arrays.items) |arr| _ = mlx.mlx_array_free(arr);
        self.arrays.deinit(testing.allocator);
    }

    fn matrix(self: *RingWeights, rows: c_int, cols: c_int) !mlx.mlx_array {
        const values = try randomBf16(self.rnd, .{ 1, 1, rows, cols }, 0.1, self.s);
        defer _ = mlx.mlx_array_free(values);
        var arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_reshape(&arr, values, &.{ rows, cols }, 2, self.s));
        try self.arrays.append(testing.allocator, arr);
        return arr;
    }

    fn ones(self: *RingWeights, n: c_int) !mlx.mlx_array {
        var arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_ones(&arr, &.{n}, 1, .bfloat16, self.s));
        try self.arrays.append(testing.allocator, arr);
        return arr;
    }

    fn makeDrafter(self: *RingWeights, xfm: *transformer.Transformer, window: u32) !drafter.DrafterModel {
        const norm = try self.ones(64);
        for (&self.layers, self.types, [_]c_int{ 256, 512 }) |*layer, kind, dim| {
            layer.* = .{
                .layer_type = kind,
                .head_dim = @intCast(dim),
                .n_heads = 16,
                .input_norm = norm,
                .post_attn_norm = norm,
                .pre_ff_norm = norm,
                .post_ff_norm = norm,
                .q_norm = try self.ones(dim),
                .q_w_t = try self.matrix(64, 16 * dim),
                .o_w_t = try self.matrix(16 * dim, 64),
                .gate_w_t = try self.matrix(64, 128),
                .up_w_t = try self.matrix(64, 128),
                .down_w_t = try self.matrix(128, 64),
                .layer_scalar = try self.ones(1),
            };
        }
        xfm.s = self.s;
        xfm.config = .{ .model_type = "gemma4", .hidden_size = 64, .vocab_size = 128, .sliding_window = window, .sliding_ring = true };
        xfm.emb_w = try self.matrix(128, 64);
        xfm.emb_s = .{};
        xfm.emb_b = .{};
        return .{
            .s = self.s,
            .allocator = testing.allocator,
            .config = .{
                .backbone_hidden_size = 64,
                .hidden_size = 64,
                .num_hidden_layers = 2,
                .num_attention_heads = 16,
                .head_dim = 256,
                .global_head_dim = 512,
                .intermediate_size = 128,
                .sliding_window = window,
                .layer_types = &self.types,
                .rope_sliding = .{},
                .rope_full = .{},
                .rms_norm_eps = 1e-6,
                .vocab_size = 128,
                .tie_word_embeddings = true,
                .use_ordered_embeddings = false,
                .num_centroids = 0,
                .centroid_top_k = 0,
            },
            .layers = &self.layers,
            .norm_w = norm,
            .embed_w = try self.matrix(128, 64),
            .pre_proj_w_t = try self.matrix(128, 64),
            .post_proj_w_t = try self.matrix(64, 64),
            .masked = null,
            .target_embed_w = xfm.emb_w,
            .target_embed_scale = 1,
            .target_kv_layer_for_type = .{ 0, 1 },
        };
    }
};

fn ringDraftPair(assistant: *drafter.DrafterModel, xfm: *transformer.Transformer, a: ?mlx.mlx_array) ![2]u32 {
    const s = xfm.s;
    const cache = &xfm.cache;
    // At a = 0 the next round starts just after the first verify row.
    const n_lo = if (a != null) cache.step - 2 else cache.step;
    const pos = drafter.drafterCacheViewQueryPos(n_lo);
    const rope = mlx.mlx_array_new_data(&pos, &.{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(rope);
    const t1: i32 = 17;
    var prev = mlx.mlx_array_new_data(&t1, &.{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(prev);
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_ones(&h, &.{ 1, 1, 64 }, 3, .bfloat16, s));
    var ids: [2]u32 = undefined;
    for (&ids) |*id| {
        const out = if (a) |count|
            try drafter.stepArrAhead(assistant, xfm, cache, prev, h, @intCast(n_lo), count, rope, null, .logits)
        else
            try drafter.stepArr(assistant, xfm, cache, prev, h, pos, .logits);
        defer _ = mlx.mlx_array_free(out.logits);
        _ = mlx.mlx_array_free(h);
        h = out.h_prev_next;
        _ = mlx.mlx_array_free(prev);
        prev = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_argmax_axis(&prev, out.logits, -1, false, s));
        try mlx.check(mlx.mlx_array_eval(prev));
        id.* = (mlx.mlx_array_data_uint32(prev) orelse return error.MlxArrayDataNull)[0];
    }
    return ids;
}

// Check the selected K/V rows themselves, not the floating-point attention
// result. Rewind in descending order so we finish at the a = 0 reference.
fn checkRingRollbacks(cache: *transformer.KVCache, s: mlx.mlx_stream, anchor: usize, comptime window: c_int) !void {
    const sliding = &cache.entries[0];
    // Keep our own handles: truncate replaces the cache's views.
    const k = try drafter.sliceTailRows(s, sliding.key_view, window + 2);
    defer _ = mlx.mlx_array_free(k);
    const v = try drafter.sliceTailRows(s, sliding.value_view, window + 2);
    defer _ = mlx.mlx_array_free(v);
    for ([_]i32{ 2, 1, 0 }) |accepted| {
        const a = mlx.mlx_array_new_data(&accepted, &.{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(a);
        const mask = try ahead.slidingKeepMask(s, a, window);
        defer _ = mlx.mlx_array_free(mask);
        try mlx.check(mlx.mlx_array_eval(mask));
        try testing.expectEqualSlices(c_int, &.{ 1, 1, 1, window + 2 }, mlx.getShape(mask));
        const keep = mlx.mlx_array_data_bool(mask) orelse return error.MlxArrayDataNull;
        var indices: [window]i32 = undefined;
        var n: usize = 0;
        for (0..window + 2) |row| {
            if (!keep[row]) continue;
            try testing.expect(n < indices.len);
            indices[n] = @intCast(row);
            n += 1;
        }
        try testing.expectEqual(indices.len, n);
        const idx = mlx.mlx_array_new_data(&indices, &.{window}, 1, .int32);
        defer _ = mlx.mlx_array_free(idx);

        const keys = anchor + 1 + @as(usize, @intCast(accepted));
        try cache.truncate(keys, s);
        try testing.expectEqual(@as(c_int, @intCast(keys)), mlx.getShape(cache.entries[1].key_view)[2]);
        const rows = drafter.drafterCacheViewSlidingRows(mlx.getShape(sliding.key_view)[2], window);
        for ([_]mlx.mlx_array{ k, v }, [_]mlx.mlx_array{ sliding.key_view, sliding.value_view }) |post, kept| {
            var selected = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(selected);
            try mlx.check(mlx.mlx_take_axis(&selected, post, idx, 2, s));
            const ordinary = try drafter.sliceTailRows(s, kept, rows);
            defer _ = mlx.mlx_array_free(ordinary);
            try testing.expect(try transformer.moeRowsLayoutBitsEqual(selected, ordinary, s));
        }
    }
}

test "draft-ahead ring: both greedy drafts at a = 0 match after compaction with or without a sink" {
    // (a) The sink is separate (transformer.zig:3028), and verify and rollback
    // both end their views at offset - base (transformer.zig:4214,4634).
    // In the newest W+2 rows (drafter.zig:2175), mask [a,a+W) (drafter_ahead.zig:64)
    // ends at anchor+1+a, exactly the ordinary tail (drafter.zig:2183).
    // Global keys start at zero and use that same count (drafter.zig:2497-2505,2214).
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var buf: [128]u8 = undefined;
    const arch = transformer.gpuArchitecture(&buf) orelse return error.TestArchitectureLookupFailed;
    if (!std.mem.endsWith(u8, arch, "s")) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const old_on = onerow.test_on;
    const old_sink = transformer.sliding_ring_sink_override;
    defer {
        onerow.test_on = old_on;
        transformer.sliding_ring_sink_override = old_sink;
    }
    onerow.test_on = true;

    var prng = std.Random.DefaultPrng.init(0xadda12);
    var weights = RingWeights{ .s = s, .rnd = prng.random() };
    defer weights.deinit();
    const window = 1024;
    var xfm: transformer.Transformer = undefined;
    var assistant = try weights.makeDrafter(&xfm, window);

    const anchor = 8192 + 37;
    const zero: i32 = 0;
    const a = mlx.mlx_array_new_data(&zero, &.{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    for ([_]bool{ false, true }) |sink| {
        transformer.sliding_ring_sink_override = sink;
        xfm.cache = try transformer.KVCache.init(testing.allocator, 2);
        const cache = &xfm.cache;
        defer cache.deinit();
        cache.setRingChunk(&xfm.config, anchor);
        const sliding = &cache.entries[0];
        sliding.keep = xfm.config.slidingRingKeep();
        sliding.window = window;
        // One wide prefill, then the three verify rows. Only the sliding layer compacts.
        for ([_]c_int{ anchor, 3 }) |width| {
            for ([_]c_int{ 8, 2 }, [_]c_int{ 256, 512 }, 0..) |heads, dim, i| {
                const k = try randomBf16(prng.random(), .{ 1, heads, width, dim }, 0.1, s);
                defer _ = mlx.mlx_array_free(k);
                const v = try randomBf16(prng.random(), .{ 1, heads, width, dim }, 1.0, s);
                defer _ = mlx.mlx_array_free(v);
                const span = if (i == 0 and width == 3) transformer.slidingTailSpan(window, 3, transformer.SLIDING_TRIM_UNBOUNDED) else 0;
                var view = try cache.update(@intCast(i), k, v, s, span);
                defer view.deinit();
            }
            if (width == anchor) try cache.compactAfterPrefill(s);
        }
        try testing.expect(sliding.base > 0);
        try testing.expectEqual(sink, sliding.sinkBytes() != 0);
        try testing.expectEqual(@as(c_int, window + 2), mlx.getShape(sliding.key_view)[2]);
        try testing.expect(drafter.canDraftAhead(&assistant, &xfm, cache, anchor));
        const built = try ringDraftPair(&assistant, &xfm, a);
        try checkRingRollbacks(cache, s, anchor, window);
        const ordinary = try ringDraftPair(&assistant, &xfm, null);
        try testing.expectEqualSlices(u32, &ordinary, &built);
    }
}

test "draft-ahead swallowed error: drop only the optional step's latch" {
    var buf: [128]u8 = undefined;
    _ = mlx.takeError(&buf);
    defer _ = mlx.takeError(&buf);
    defer mlx.armLatchingFaultForTest(0);
    for ([_]bool{ false, true }) |prior| {
        if (prior) mlx.latchErrorForTest("verify failed");
        // Make the next checked op both latch and fail, without a GPU.
        mlx.armLatchingFaultForTest(1);
        const had_error = mlx.errorPending();
        mlx.check(0) catch {
            try testing.expect(mlx.errorPending());
            mlx.dropLatchedErrorUnless(had_error);
        };
        try testing.expect(mlx.latchingFaultFiredForTest());
        try testing.expectEqual(prior, mlx.errorPending());
        if (prior) try testing.expectEqualStrings("verify failed", mlx.takeError(&buf).?);
    }
    try testing.expect(!mlx.errorPending());
}

const GemmaPrompt = struct {
    const budget = 36;
    xfm: *transformer.Transformer,
    tok: *const tokenizer.Tokenizer,
    assistant: *drafter.DrafterModel,
    ids: []const u32,

    fn start(self: GemmaPrompt, enabled: bool) !Generator {
        try self.xfm.resetCache();
        var gen = try Generator.initWithOptions(testing.io, testing.allocator, self.xfm, self.tok, self.ids, budget, .{ .temperature = 0 }, &.{}, .{
            .drafter_enabled = true,
            .drafter = self.assistant,
            .drafter_block_size = 3,
        });
        gen.draft_ahead_on = enabled;
        return gen;
    }
};

fn withGemmaPrompt(min_tokens: usize, run: anytype) !void {
    const path = std.c.getenv("DRAFT_AHEAD_TEST_MODEL") orelse return error.SkipZigTest;
    const dir = std.mem.span(path);
    if (dir.len == 0) return error.SkipZigTest;
    const io = testing.io;
    const alloc = testing.allocator;
    var cfg = try model.parseConfig(io, alloc, dir);
    defer cfg.deinit(alloc);
    var weights = try model.loadWeights(io, alloc, dir);
    defer weights.deinit();
    model.resolveWeightPrefix(&cfg, &weights);
    var xfm = try transformer.Transformer.init(io, alloc, cfg, &weights);
    defer xfm.deinit();
    var tok = try tokenizer.loadTokenizer(io, alloc, dir);
    defer tok.deinit();
    const sidecar = try std.fmt.allocPrint(alloc, "{s}/drafter", .{dir});
    defer alloc.free(sidecar);
    var assistant = try drafter.loadDrafter(io, alloc, xfm.s, sidecar, cfg.isMoe());
    defer assistant.deinit();
    try assistant.bind(&xfm);
    defer {
        // bind retains a separate handle to the target table, not a drafter weight.
        _ = mlx.mlx_array_free(assistant.target_embed_w);
        assistant.target_embed_w = .{};
    }

    const line = try tok.encode(alloc, "The quick brown fox jumps over the lazy dog.\n");
    defer alloc.free(line);
    try testing.expect(line.len > 0);
    var prompt = std.ArrayList(u32).empty;
    defer prompt.deinit(alloc);
    while (prompt.items.len < min_tokens) try prompt.appendSlice(alloc, line);
    try run(GemmaPrompt{ .xfm = &xfm, .tok = &tok, .assistant = &assistant, .ids = prompt.items });
}

fn servedRingRounds(prompt: GemmaPrompt) !void {
    const alloc = testing.allocator;
    const sliding = prompt.assistant.target_kv_layer_for_type[@backingInt(drafter.LayerType.sliding_attention)] orelse return error.NoSlidingLayer;
    var reference: [GemmaPrompt.budget]u32 = undefined;
    var adopted = false;
    for ([_]bool{ false, true }) |enabled| {
        var gen = try prompt.start(enabled);
        defer gen.deinit(alloc);
        // Check the actual layer the drafter reads, not just the requested context length.
        try testing.expect(gen.ctx.cache.entries[sliding].base > 0);
        var pos: usize = 0;
        var round: usize = 0;
        while (pos < reference.len) : (round += 1) {
            const result = (try gen.nextDrafter(alloc)) orelse return error.EarlyStop;
            defer alloc.free(result.tokens);
            try testing.expectEqual(round + 1, gen.drafter_attempted);
            const end = pos + result.tokens.len;
            try testing.expect(end > pos and end <= reference.len);
            // Acceptance can move the round boundaries. Compare the reply by token position.
            if (enabled) {
                try testing.expectEqualSlices(u32, reference[pos..end], result.tokens);
                adopted = adopted or gen.draft_test_round.adopted;
            } else {
                try testing.expect(!gen.draft_test_round.adopted);
                @memcpy(reference[pos..end], result.tokens);
            }
            pos = end;
        }
    }
    try testing.expect(adopted);
}

test "draft-ahead served ring: greedy replies match after the sliding cache drops rows" {
    try withGemmaPrompt(5400, servedRingRounds);
}

fn faultRounds(prompt: GemmaPrompt) !void {
    const alloc = testing.allocator;
    var buf: [128]u8 = undefined;
    _ = mlx.takeError(&buf);
    defer _ = mlx.takeError(&buf);
    var gen = try prompt.start(true);
    defer gen.deinit(alloc);
    for ([_]@TypeOf(gen.draft_test_fault){ .prepare, .submit }) |stage| {
        gen.draft_test_fault = stage;
        defer mlx.armLatchingFaultForTest(0);
        try testing.expect(!mlx.errorPending());
        const result = (try gen.nextDrafter(alloc)) orelse return error.EarlyStop;
        defer alloc.free(result.tokens);
        // The real reshape (prepare) or hidden gather (submit) fails and latches.
        try testing.expect(mlx.latchingFaultFiredForTest());
        try testing.expect(mlx.errorPending());
        _ = mlx.takeError(&buf);
        try testing.expect(gen.draft_ahead_reason == .@"error");
        try testing.expect(gen.queued_drafts == null);
        try testing.expect(result.tokens.len > 0);
    }
}

test "draft-ahead: an MLX error during prepare or submit stays latched" {
    try withGemmaPrompt(4100, faultRounds);
}

const ring_window = 1024;
const ring_chunk = 2048;
const ring_anchor = 3 * ring_chunk - 1;

fn bf16Bits(value: f32) u16 {
    return @truncate(@as(u32, @bitCast(value)) >> 16);
}

// Make the peak independent of the random weights. With an all-ones hidden
// input the pre-projection gives a large positive residual. Each head then
// has a positive, constant Q before Q norm. Keep only the slowest RoPE pair:
// its angle here is under one radian, so the sum stays positive after rotation.
fn setPeakQueries(weights: *RingWeights, assistant: *drafter.DrafterModel) !void {
    for ([_]*mlx.mlx_array{ &assistant.pre_proj_w_t, &assistant.layers[0].q_w_t, &assistant.layers[1].q_w_t }) |projection| {
        const shape = mlx.getShape(projection.*);
        var ones = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, shape.ptr, shape.len, .bfloat16, weights.s));
        try weights.arrays.append(testing.allocator, ones);
        projection.* = ones;
    }
    for (assistant.layers) |*layer| {
        var gain: [512]u16 = @splat(0);
        gain[layer.head_dim / 2 - 1] = bf16Bits(1);
        gain[layer.head_dim - 1] = bf16Bits(1);
        const norm = mlx.mlx_array_new_data(&gain, &.{@intCast(layer.head_dim)}, 1, .bfloat16);
        errdefer _ = mlx.mlx_array_free(norm);
        try weights.arrays.append(testing.allocator, norm);
        layer.q_norm = norm;
    }
}

// Each row carries its absolute position as a distinct, finite bf16 bit pattern.
// At a = 0 the last legal key wins outright. A one-row overread admits a
// still larger key, changing the result from exactly 1 to exactly 2.
fn rowTag(pos: usize, key: bool) u16 {
    return switch (pos) {
        ring_anchor => bf16Bits(if (key) 128 else 1),
        ring_anchor + 1 => bf16Bits(if (key) 256 else 2),
        else => @as(u16, if (key) 0x1800 else 0x2000) + @as(u16, @intCast(pos)),
    };
}

fn taggedRows(s: mlx.mlx_stream, start: usize, shape: [4]c_int, key: bool) !mlx.mlx_array {
    const tags = try testing.allocator.alloc(u16, @intCast(shape[2]));
    defer testing.allocator.free(tags);
    for (tags, start..) |*tag, pos| tag.* = rowTag(pos, key);
    const col = mlx.mlx_array_new_data(tags.ptr, &.{ 1, 1, shape[2], 1 }, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(col);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_broadcast_to(&out, col, &shape, 4, s));
    return out;
}

fn appendRingRows(xfm: *transformer.Transformer, width: usize) !void {
    const start = xfm.cache.step;
    for ([_]c_int{ 8, 2 }, [_]c_int{ 256, 512 }, 0..) |heads, dim, i| {
        const shape = [4]c_int{ 1, heads, @intCast(width), dim };
        const k = try taggedRows(xfm.s, start, shape, true);
        defer _ = mlx.mlx_array_free(k);
        const v = try taggedRows(xfm.s, start, shape, false);
        defer _ = mlx.mlx_array_free(v);
        const span = if (i == 0 and width == 3) transformer.slidingTailSpan(ring_window, width, transformer.SLIDING_TRIM_UNBOUNDED) else 0;
        var view = try xfm.cache.update(@intCast(i), k, v, xfm.s, span);
        defer view.deinit();
    }
}

// Observe the operands borrowed at SDPA, not a reconstruction from the cache.
// Every head of both K and V must spell the entire expected interval, including
// global row zero. Only the a = 0 spike case also compares attention bits.
pub const RingProbe = struct {
    accepted: i32,
    seen: [2]u8 = .{ 0, 0 },
    outputs: [2]mlx.mlx_array = @splat(.{}),

    fn deinit(self: *RingProbe) void {
        for (self.outputs) |out| if (out.ctx != null) {
            _ = mlx.mlx_array_free(out);
        };
    }

    pub fn observe(self: *RingProbe, kind: drafter.LayerType, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, out: mlx.mlx_array, view: anytype, s: mlx.mlx_stream) !void {
        const built = @TypeOf(view) != c_int;
        const sliding = kind == .sliding_attention;
        const i = @backingInt(kind);
        try testing.expectEqual(@as(u8, if (built) 0 else 1), self.seen[i]);
        self.seen[i] += 1;
        const end: usize = ring_anchor + 1 + @as(usize, @intCast(self.accepted));
        const first = if (sliding) end - ring_window else 0;
        const available: usize = @intCast(mlx.getShape(k)[2]);
        try testing.expectEqualSlices(c_int, mlx.getShape(k), mlx.getShape(v));
        var rows = available;
        var mask: ?[*]const bool = null;
        if (built) {
            if (sliding) {
                try testing.expectEqual(available, mlx.mlx_array_size(view.mask));
                try mlx.check(mlx.mlx_array_eval(view.mask));
                mask = mlx.mlx_array_data_bool(view.mask) orelse return error.MlxArrayDataNull;
            } else {
                try expectCount(self.accepted, view.a);
                rows = @intCast(view.n_lo + self.accepted);
                try testing.expect(rows <= available);
            }
        }
        for ([_]mlx.mlx_array{ k, v }, [_]bool{ true, false }) |arr, key| {
            try mlx.check(mlx.mlx_array_eval(arr));
            const data = mlx.mlx_array_data_bfloat16(arr) orelse return error.MlxArrayDataNull;
            const strides = mlx.mlx_array_strides(arr);
            const heads: usize = @intCast(mlx.getShape(arr)[1]);
            var pos = first;
            for (0..rows) |row| {
                if (mask) |keep| if (!keep[row]) continue;
                try testing.expect(pos < end);
                for (0..heads) |head| {
                    try testing.expectEqual(rowTag(pos, key), data[head * strides[1] + row * strides[2]]);
                }
                pos += 1;
            }
            try testing.expectEqual(end, pos);
        }
        if (self.accepted != 0) return;
        if (built) {
            try self.checkPeak(kind, q, k, v, out, view.n_lo, s);
        } else {
            try testing.expect(try transformer.moeRowsLayoutBitsEqual(self.outputs[i], out, s));
        }
    }

    fn checkPeak(self: *RingProbe, kind: drafter.LayerType, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, out: mlx.mlx_array, n_lo: c_int, s: mlx.mlx_stream) !void {
        const i = @backingInt(kind);
        self.outputs[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&self.outputs[i], out));

        // Change just the mask or global count, holding even the rotated query
        // fixed so a sliding error cannot masquerade as a global difference.
        const one: i32 = 1;
        const shifted = mlx.mlx_array_new_data(&one, &.{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(shifted);
        const wrong = if (kind == .sliding_attention) blk: {
            const moved = try ahead.slidingKeepMask(s, shifted, ring_window);
            defer _ = mlx.mlx_array_free(moved);
            var result = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&result, q, k, v, 1, "array", moved, .{}, false, s));
            break :blk result;
        } else (try onerow.sdpaDeviceKeys(s, q, k, v, 1, &transformer.gpuArchitecture, n_lo, shifted)) orelse return error.TestUnexpectedDecline;
        defer _ = mlx.mlx_array_free(wrong);
        try testing.expect(!try transformer.moeRowsLayoutBitsEqual(out, wrong, s));
        for ([_]mlx.mlx_array{ out, wrong }, [_]f32{ 1, 2 }) |result, expected| {
            try mlx.check(mlx.mlx_array_eval(result));
            const values = mlx.mlx_array_data_bfloat16(result) orelse return error.MlxArrayDataNull;
            for (0..16) |head| try testing.expectEqual(bf16Bits(expected), values[head * mlx.mlx_array_strides(result)[1]]);
        }
    }
};

fn probeRingRound(xfm: *transformer.Transformer, assistant: *drafter.DrafterModel, accepted: i32) !void {
    var probe = RingProbe{ .accepted = accepted };
    defer probe.deinit();
    assistant.ring_probe = &probe;
    defer assistant.ring_probe = null;
    const s = xfm.s;
    const n_lo = ring_anchor + 1;
    const kept = n_lo + @as(usize, @intCast(accepted));
    const pos = drafter.drafterCacheViewQueryPos(kept);
    const rope = mlx.mlx_array_new_data(&pos, &.{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(rope);
    const a = mlx.mlx_array_new_data(&accepted, &.{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    const token: i32 = 17;
    const prev = mlx.mlx_array_new_data(&token, &.{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(prev);
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_ones(&h, &.{ 1, 1, 64 }, 3, .bfloat16, s));
    const built = try drafter.stepArrAhead(assistant, xfm, &xfm.cache, prev, h, n_lo, a, rope, null, .logits);
    defer _ = mlx.mlx_array_free(built.logits);
    defer _ = mlx.mlx_array_free(built.h_prev_next);
    var ordinary = try xfm.cache.shadowClone();
    defer ordinary.deinit();
    try ordinary.truncate(kept, s);
    const ref = try drafter.stepArr(assistant, xfm, &ordinary, prev, h, pos, .logits);
    defer _ = mlx.mlx_array_free(ref.logits);
    defer _ = mlx.mlx_array_free(ref.h_prev_next);
    try testing.expectEqualSlices(u8, &.{ 2, 2 }, &probe.seen);
}

fn exerciseRing(steady: bool) !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var buf: [128]u8 = undefined;
    const arch = transformer.gpuArchitecture(&buf) orelse return error.TestArchitectureLookupFailed;
    if (!std.mem.endsWith(u8, arch, "s")) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const old_on = onerow.test_on;
    const old_sink = transformer.sliding_ring_sink_override;
    defer {
        onerow.test_on = old_on;
        transformer.sliding_ring_sink_override = old_sink;
    }
    onerow.test_on = true;
    var prng = std.Random.DefaultPrng.init(0xadda13);
    var weights = RingWeights{ .s = s, .rnd = prng.random() };
    defer weights.deinit();
    var xfm: transformer.Transformer = undefined;
    var assistant = try weights.makeDrafter(&xfm, ring_window);
    try setPeakQueries(&weights, &assistant);
    for ([_]bool{ false, true }) |sink| {
        transformer.sliding_ring_sink_override = sink;
        xfm.cache = try transformer.KVCache.init(testing.allocator, 2);
        const cache = &xfm.cache;
        defer cache.deinit();
        const sliding = &cache.entries[0];
        sliding.keep = xfm.config.slidingRingKeep();
        sliding.window = ring_window;
        if (steady) {
            // Prefill past keep + chunk, leaving seven slots. Two full accepts
            // then leave only one slot for the three-row verify under test.
            cache.setRingChunk(&xfm.config, ring_chunk);
            for ([_]usize{ ring_chunk, ring_chunk, ring_chunk - 7 }) |width| try appendRingRows(&xfm, width);
            try testing.expect(cache.step > sliding.keep + ring_chunk);
        } else {
            cache.setRingChunk(&xfm.config, ring_anchor);
            try appendRingRows(&xfm, ring_anchor);
        }
        try cache.compactAfterPrefill(s);
        const base = sliding.base;
        try testing.expect(base > 0);
        try testing.expectEqual(sink, sliding.sinkBytes() != 0);
        while (cache.step < ring_anchor) try appendRingRows(&xfm, 3);
        try testing.expectEqual(base, sliding.base);
        try testing.expectEqual(@as(usize, ring_anchor), cache.step);
        if (steady) try testing.expectEqual(sliding.keep + ring_chunk - 1, cache.residentLen(0));
        try appendRingRows(&xfm, 3);
        try testing.expectEqual(steady, sliding.base > base);
        try testing.expectEqual(sink, sliding.sinkBytes() != 0);
        try testing.expect(drafter.canDraftAhead(&assistant, &xfm, cache, ring_anchor));
        try probeRingRound(&xfm, &assistant, 0);
        if (steady) {
            try probeRingRound(&xfm, &assistant, 1);
            try probeRingRound(&xfm, &assistant, 2);
        }
    }
}

test "draft-ahead ring negative control: a one-row shift changes sliding and global attention" {
    try exerciseRing(false);
}

test "draft-ahead ring steady state: verify drops rows with and without a sink" {
    try exerciseRing(true);
}

test "draft-ahead default switch: absent and 1 are on, 0 and other values are off" {
    const Case = struct { raw: ?[*:0]const u8, expected: bool };
    for ([_]Case{
        .{ .raw = null, .expected = true },
        .{ .raw = "1", .expected = true },
        .{ .raw = "0", .expected = false },
        .{ .raw = "false", .expected = false },
        .{ .raw = "off", .expected = false },
        .{ .raw = "no", .expected = false },
        .{ .raw = "00", .expected = false },
        .{ .raw = "", .expected = false },
        .{ .raw = " 1", .expected = false },
        .{ .raw = "1 ", .expected = false },
        .{ .raw = " 0", .expected = false },
        .{ .raw = "0 ", .expected = false },
        .{ .raw = "true", .expected = false },
        .{ .raw = "yes", .expected = false },
        .{ .raw = "on", .expected = false },
        .{ .raw = "2", .expected = false },
    }) |c| {
        try testing.expectEqual(c.expected, drafter.draftAheadOnFrom(c.raw));
    }
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("drafter.zig"), "draftAheadOnFrom(std.c.getenv(\"LESTO_DRAFT_AHEAD\"))"));
}

test "draft-ahead startup record: active only at block 3 with one-row kernel conditions met" {
    try testing.expect(drafter.draftAheadInactiveReason(3, false, true, false, "applegpu_g16s") == null);
    try testing.expect(drafter.draftAheadInactiveReason(3, false, true, false, "applegpu_g15s") == null);

    try testing.expectEqualStrings("block size is not 3", drafter.draftAheadInactiveReason(2, false, true, false, "applegpu_g16s").?);
    try testing.expectEqualStrings("block size is not 3", drafter.draftAheadInactiveReason(4, false, true, false, "applegpu_g16s").?);
    try testing.expectEqualStrings("block size is not 3", drafter.draftAheadInactiveReason(8, false, true, false, "applegpu_g16s").?);
    try testing.expectEqualStrings("LESTO_DRAFTER_CACHE_VIEW_OFF=1", drafter.draftAheadInactiveReason(3, true, true, false, "applegpu_g16s").?);
    try testing.expectEqualStrings("LESTO_DECODE_ATTN_ONEROW=0", drafter.draftAheadInactiveReason(3, false, false, false, "applegpu_g16s").?);
    try testing.expectEqualStrings("MLX_SDPA_BLOCKS or MLX_SDPA_D512_MIN_KL is set", drafter.draftAheadInactiveReason(3, false, true, true, "applegpu_g16s").?);
    try testing.expectEqualStrings("unsupported GPU architecture", drafter.draftAheadInactiveReason(3, false, true, false, null).?);
    try testing.expectEqualStrings("unsupported GPU architecture", drafter.draftAheadInactiveReason(3, false, true, false, "").?);
    try testing.expectEqualStrings("unsupported GPU architecture", drafter.draftAheadInactiveReason(3, false, true, false, "applegpu_g16d").?);
    try testing.expectEqualStrings("unsupported GPU architecture", drafter.draftAheadInactiveReason(3, false, true, false, "applegpu_g16g").?);
}

const short_lengths = [_]c_int{ 4, 5, 17, 255, 256, 257, 512, 769, 1022, 1023 };

test "draft-ahead short mask: keep the prefix through the last accepted row" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]i32{ 0, 1, 2 }) |accepted| {
        const a = mlx.mlx_array_new_data(&accepted, &.{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(a);
        for (short_lengths) |rows| {
            const mask = try ahead.shortKeepMask(s, a, rows);
            defer _ = mlx.mlx_array_free(mask);
            try testing.expectEqual(mlx.mlx_dtype.bool_, mlx.mlx_array_dtype(mask));
            try testing.expectEqualSlices(c_int, &.{ 1, 1, 1, rows }, mlx.getShape(mask));
            try mlx.check(mlx.mlx_array_eval(mask));
            const bits = mlx.mlx_array_data_bool(mask) orelse return error.MlxArrayDataNull;
            const anchor: usize = @intCast(rows - 3);
            for (0..anchor + 3) |i| try testing.expectEqual(i <= anchor + @as(usize, @intCast(accepted)), bits[i]);
        }
        try testing.expectError(error.InvalidShortLength, ahead.shortKeepMask(s, a, 1024));
    }
}

fn requireShortGpu() !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var buf: [128]u8 = undefined;
    const arch = transformer.gpuArchitecture(&buf) orelse return error.TestArchitectureLookupFailed;
    if (!std.mem.endsWith(u8, arch, "s")) return error.SkipZigTest;
}

test "draft-ahead short attention: both shapes match a rewind bit for bit and detect an extra dropped row" {
    try requireShortGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(0xadda14);
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    for ([_]c_int{ 8, 2 }, [_]c_int{ 256, 512 }) |heads, dim| {
        for ([_]i32{ 0, 1, 2 }) |accepted| {
            const a = mlx.mlx_array_new_data(&accepted, &.{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(a);
            var tally: bit_identity.Bf16Tally = .{};
            while (tally.elements < bit_identity.MIN_ELEMENTS) {
                const rows = short_lengths[tally.calls % short_lengths.len];
                const q = try randomBf16(prng.random(), .{ 1, 16, 1, dim }, 1.0, s);
                defer _ = mlx.mlx_array_free(q);
                const k = try randomBf16(prng.random(), .{ 1, heads, rows, dim }, 0.1, s);
                defer _ = mlx.mlx_array_free(k);
                const v = try randomBf16(prng.random(), .{ 1, heads, rows, dim }, 1.0, s);
                defer _ = mlx.mlx_array_free(v);
                var cache = try transformer.KVCache.init(testing.allocator, 1);
                defer cache.deinit();
                var post = try cache.update(0, k, v, s, 0);
                defer post.deinit();
                const mask = try ahead.shortKeepMask(s, a, rows);
                defer _ = mlx.mlx_array_free(mask);
                var got = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(got);
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&got, q, post.k, post.v, 1, "array", mask, .{}, false, s));

                const kept: usize = @intCast(rows - 2 + accepted);
                try cache.truncate(kept, s);
                var prefix = try cache.denseView(0, s);
                defer prefix.deinit();
                var ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref);
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref, q, prefix.k, prefix.v, 1, "", none, .{}, false, s));
                try tally.add(got, ref, s);
                if (tally.calls == 1) {
                    try cache.truncate(kept - 1, s);
                    var shorter = try cache.denseView(0, s);
                    defer shorter.deinit();
                    var wrong = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wrong);
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&wrong, q, shorter.k, shorter.v, 1, "", none, .{}, false, s));
                    var control: bit_identity.Bf16Tally = .{};
                    try control.add(got, wrong, s);
                    try testing.expect(control.elements_differing > 0);
                }
            }
            try tally.expectIdentical("draft-ahead short prefix");
        }
    }
}

fn shortRounds(prompt: GemmaPrompt) !void {
    const alloc = testing.allocator;
    const saved = drafter.draft_ahead_short_test_force;
    defer drafter.draft_ahead_short_test_force = saved;
    for ([_]usize{ 12, 244, 1011 }) |len| {
        var input = prompt;
        input.ids = prompt.ids[0..len];
        var reference: [GemmaPrompt.budget]u32 = undefined;
        // A rejected draft leaves no trace in the reply, so the drafts are compared too.
        var drafts: [GemmaPrompt.budget][2]u32 = undefined;
        var rounds: usize = 0;
        for ([_]bool{ false, true }) |enabled| {
            drafter.draft_ahead_short_test_force = enabled;
            var gen = try input.start(true);
            defer gen.deinit(alloc);
            var previous: ?usize = null;
            var short_adopted = false;
            var long_adopted = false;
            var grew = false;
            var pos: usize = 0;
            var round: usize = 0;
            while (pos < reference.len) : (round += 1) {
                const anchor = gen.ctx.moe_seq_offset.*;
                try testing.expectEqual(len + pos, anchor);
                const grows = transformer.KVCache.kv_cap_buf_grows;
                const result = (try gen.nextDrafter(alloc)) orelse return error.EarlyStop;
                defer alloc.free(result.tokens);
                try testing.expectEqual(round + 1, gen.drafter_attempted);
                const end = pos + result.tokens.len;
                try testing.expect(end > pos and end <= reference.len);
                if (enabled) {
                    try testing.expect(round < rounds);
                    try testing.expectEqualSlices(u32, reference[pos..end], result.tokens);
                    try testing.expectEqualSlices(u32, &drafts[round], &gen.draft_test_round.ids);
                } else {
                    @memcpy(reference[pos..end], result.tokens);
                    drafts[round] = gen.draft_test_round.ids;
                }
                // Adoption belongs to the previous verify. A pair built at
                // 1020 can land anywhere in the gap, 1021 to 1023.
                if (gen.draft_test_round.adopted) {
                    const from = previous orelse return error.UnexpectedAdoption;
                    if (from <= 1020) {
                        short_adopted = true;
                    } else {
                        try testing.expect(from >= 1024);
                        long_adopted = true;
                    }
                }
                if ((anchor >= 1021 and anchor <= 1023) or (!enabled and anchor <= 1020))
                    try testing.expect(gen.draft_ahead_reason == .route);
                if (len == 244 and transformer.KVCache.kv_cap_buf_grows > grows) {
                    // This verify crossed the 256-row capacity. The new
                    // views must be usable immediately, not one round later.
                    grew = true;
                    try testing.expectEqual(enabled, gen.queued_drafts != null);
                }
                previous = anchor;
                pos = end;
            }
            if (enabled) try testing.expectEqual(rounds, round) else rounds = round;
            try testing.expectEqual(enabled, short_adopted);
            if (len == 244) try testing.expect(grew);
            if (len == 1011) try testing.expect(long_adopted);
        }
    }
}

test "draft-ahead short rounds: greedy replies from a prompt under 20 tokens and across 256 and 1023" {
    try requireShortGpu();
    try withGemmaPrompt(1023, shortRounds);
}

test "draft-ahead short switch: only unset and exact 1 enable the short range" {
    try testing.expect(drafter.draftAheadOnFrom(null));
    try testing.expect(drafter.draftAheadOnFrom("1"));
    for ([_][*:0]const u8{ "0", "00", "01", "2", "true", "on", "", " 1", "1 " }) |raw| {
        try testing.expect(!drafter.draftAheadOnFrom(raw));
    }
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("drafter.zig"), "draftAheadOnFrom(std.c.getenv(\"LESTO_DRAFT_AHEAD_SHORT\"))"));
}
