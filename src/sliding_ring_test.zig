const std = @import("std");
const t = std.testing;
const tf = @import("transformer.zig");
const mlx = @import("mlx.zig");
const ModelConfig = @import("model.zig").ModelConfig;
const HotPrefixCache = @import("prefix_cache.zig").HotPrefixCache;
const server = @import("server.zig");

const gemma = ModelConfig{
    .model_type = "gemma4",
    .num_hidden_layers = 30,
    .head_dim = 256,
    .num_key_value_heads = 8,
    .global_head_dim = 512,
    .num_global_key_value_heads = 2,
    .sliding_window = 1024,
    .sliding_window_pattern = 6,
    .pinned_prefill_chunk = 2048,
};

test "sliding ring refuses each missing prerequisite and names it" {
    const saved = tf.sliding_ring_override;
    defer tf.sliding_ring_override = saved;
    tf.sliding_ring_override = false;
    try t.expect(!tf.slidingRingEnabled());
    try t.expectEqualStrings("LESTO_SLIDING_RING is off", tf.slidingRingBlocker(&gemma, tf.slidingRingEnabled(), true, true, true).?);
    tf.sliding_ring_override = true;
    try t.expect(tf.slidingRingEnabled());
    try t.expect(tf.slidingRingBlocker(&gemma, true, true, true, true) == null);
    try t.expectEqualStrings("LESTO_FUSED_256 is off", tf.slidingRingBlocker(&gemma, true, false, true, true).?);
    try t.expectEqualStrings("LESTO_SLIDING_BLOCK_TRIM is off", tf.slidingRingBlocker(&gemma, true, true, false, true).?);
    try t.expectEqualStrings("hd-256 band kernel failed to compile", tf.slidingRingBlocker(&gemma, true, true, true, false).?);
    var cfg = gemma;
    cfg.model_type = "other";
    try t.expectEqualStrings("not Gemma 4", tf.slidingRingBlocker(&cfg, true, true, true, true).?);
    cfg = gemma;
    cfg.head_dim = 128;
    try t.expectEqualStrings("sliding head dim is not 256", tf.slidingRingBlocker(&cfg, true, true, true, true).?);
    cfg = gemma;
    cfg.sliding_window_pattern = 1;
    try t.expectEqualStrings("no sliding layers", tf.slidingRingBlocker(&cfg, true, true, true, true).?);
}

test "sliding ring bills a fixed tail plus global rows and preserves the old bill when off" {
    const seq = 16 * 1024;
    const old = 30 * 8 * 256 * 4;
    const global = 5 * 2 * 512 * 4;
    const fixed = 25 * 8 * 256 * 4 * 5120;
    try t.expectEqual(@as(u64, old), gemma.kvBytesPerToken());
    try t.expectEqual(@as(u64, 0), gemma.kvFixedBytes(2048));
    try t.expectEqual(@as(u64, old * seq), server.oneSessionEntryBytes(&gemma, 16, seq));

    var cfg = gemma;
    cfg.sliding_ring = true;
    try t.expectEqual(@as(u64, global), cfg.kvBytesPerToken());
    try t.expectEqual(@as(u64, fixed), cfg.kvFixedBytes(2048));
    const session = server.oneSessionEntryBytes(&cfg, 16, seq);
    try t.expectEqual(@as(u64, fixed + global * seq), session);
    try t.expect(session < server.PREFIX_CACHE_MEM_DEFAULT);
    try t.expectEqual(@as(u64, global), server.oneSessionEntryBytes(&cfg, 16, seq + 1) - session);
    try t.expectEqual(server.kvBytesPerTokenAtBits(session, 8), server.oneSessionEntryBytes(&cfg, 8, seq));
    const plan = server.planHotCache(&cfg, 16, 32 << 30, 8 << 30, seq, 0, server.PREFIX_CACHE_MEM_DEFAULT, 2048);
    try t.expectEqual(session, plan.ctx_kv);
    const before = server.prefillNeededAtChunk(&gemma, seq, 256, 16, 2048, .{});
    const after = server.prefillNeededAtChunk(&cfg, seq, 256, 16, 2048, .{});
    try t.expectEqual((old * seq - session) * 5 / 4, before - after);
}

// Narrow rows keep the cache walk cheap. Every write has fresh data,
// including writes to rejected positions. Values are the negatives of keys.
const row_bytes = 2 * 2 * 4 * @sizeOf(f32);

fn appendPair(ring: *tf.KVCache, full: *tf.KVCache, rows: usize, seed: *usize, s: mlx.mlx_stream) !void {
    const n = rows * 2 * 4;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_arange(&flat, @floatFromInt(seed.*), @floatFromInt(seed.* + n), 1, .float32, s));
    seed.* += n;
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    const shape = [_]c_int{ 1, 2, @intCast(rows), 4 };
    try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s));
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_negative(&v, k, s));

    const span = tf.slidingViewFor(&gemma, @intCast(full.step + rows), @intCast(rows)).span;
    for ([_]*tf.KVCache{ ring, full }) |cache| {
        if (rows == 1) {
            try tf.KVCache.appendFromStacked(k, v, &.{cache}, 0, s, span, true);
        } else {
            var view = try cache.update(0, k, v, s, span);
            view.deinit();
        }
    }
    try checkResident(ring, full, s);
    const skipped: c_int = if (span == 0) @intCast(ring.entries[0].base) else 0;
    try t.expectEqual(mlx.getShape(full.entries[0].key_view)[2] - skipped, mlx.getShape(ring.entries[0].key_view)[2]);
}

fn sliceRows(x: mlx.mlx_array, start: usize, end: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const lo = [_]c_int{ 0, 0, @intCast(start), 0 };
    const hi = [_]c_int{ 1, 2, @intCast(end), 4 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &lo, 4, &hi, 4, &strides, 4, s));
    return out;
}

fn checkResident(ring: *const tf.KVCache, full: *const tf.KVCache, s: mlx.mlx_stream) !void {
    const e = ring.entries[0];
    const f = full.entries[0];
    try t.expectEqual(@as(usize, 0), f.base);
    try t.expectEqual(f.offset, e.offset);
    try t.expectEqual(full.step, ring.step);
    try t.expectEqual(e.offset, ring.step);
    try t.expect(e.base % 32 == 0);
    try t.expectEqual(@as(usize, 3072), e.keep);
    try t.expectEqual(@as(usize, 1024), e.window);
    try t.expect(ring.residentLen(0) >= @min(e.offset, e.window));
    inline for (.{ "keys", "values" }) |field| {
        try t.expect(mlx.getShape(@field(e, field))[2] <= 5120);
        const got = try sliceRows(@field(e, field), 0, e.offset - e.base, s);
        defer _ = mlx.mlx_array_free(got);
        const ref = try sliceRows(@field(f, field), e.base, e.offset, s);
        defer _ = mlx.mlx_array_free(ref);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, got, ref, false, s));
        try mlx.check(mlx.mlx_array_eval(eq));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try t.expect(same);
    }
}

test "sliding ring KV stays within 5120 rows through verify rewinds and ragged prefix restores" {
    const s = mlx.gpuStream();
    var ring = try tf.KVCache.init(t.allocator, 1);
    defer ring.deinit();
    var full = try tf.KVCache.init(t.allocator, 1);
    defer full.deinit();
    var cfg = gemma;
    cfg.num_hidden_layers = 1;
    cfg.sliding_ring = true;
    ring.configureSlidingRing(&cfg);
    ring.reserve(65536);
    var seed: usize = 1;
    for (0..8) |_| try appendPair(&ring, &full, 2048, &seed, s);
    try t.expectEqual(@as(c_int, 5120), mlx.getShape(ring.entries[0].keys)[2]);
    try t.expect(ring.kvInPlaceTarget(0, 2, 4, .float32, 8) == null);
    for (0..11) |_| try appendPair(&ring, &full, 1, &seed, s);
    const target = ring.kvInPlaceTarget(0, 2, 4, .float32, 8) orelse return error.MissingTarget;
    try t.expectEqual(@as(i32, @intCast(ring.residentLen(0))), target.row);
    for ([_]usize{ 8, 15, 2, 7 }) |width| {
        const keep = ring.step + 1;
        try t.expect(ring.truncateServesAfterWrite(keep, width));
        try appendPair(&ring, &full, width, &seed, s);
        try ring.truncate(keep, s);
        try full.truncate(keep, s);
        try checkResident(&ring, &full, s);
    }
    // Dropping only the 15 excess rows would restart the band mid-tile.
    const previous_base = ring.entries[0].base;
    try appendPair(&ring, &full, 2048, &seed, s);
    try t.expectEqual(previous_base + 32, ring.entries[0].base);
    var snap = try ring.snapshot();
    defer snap.deinit();
    var ref_snap = try full.snapshot();
    defer ref_snap.deinit();
    const floor = snap.ringFloor();
    try t.expect(floor > 0);
    try t.expectError(error.SlidingRowsDropped, ring.truncate(floor - 1, s));
    try checkResident(&ring, &full, s);
    for ([_]usize{ floor, floor + 1, floor + 1317, floor + 2049, snap.step - 17, snap.step }) |pos| {
        try ring.restore(&snap);
        try full.restore(&ref_snap);
        try ring.truncate(pos, s);
        try full.truncate(pos, s);
        try checkResident(&ring, &full, s);
        try appendPair(&ring, &full, 2048, &seed, s);
        try appendPair(&ring, &full, 1, &seed, s);
        try appendPair(&ring, &full, 2048 + 357, &seed, s);
    }

    // Force a budget trim. The prefix (plus its default sink) fits only if discarded rows are free.
    try ring.restore(&snap);
    try t.expectEqual(if (tf.slidingRingSinkEnabled()) tf.SLIDING_RING_SINK_ROWS else @as(usize, 0), snap.sinkRows());
    const limit = snap.step - 93;
    var hot = HotPrefixCache.initWithMem(t.allocator, 1, (limit - snap.entries[0].base + snap.sinkRows()) * row_bytes);
    defer hot.deinit();
    const ids = try t.allocator.alloc(u32, snap.step);
    defer t.allocator.free(ids);
    @memset(ids, 42);
    const status = try hot.commit(&ring, ids, false);
    try t.expect(status == .ok);
    try t.expectEqual(limit, status.ok);
    var offset: usize = 0;
    const miss = try hot.lookupAndRestore(&ring, &offset, s, ids[0..floor], false, &.{}, null);
    try t.expectEqual(@as(usize, 0), miss.matched);
    const hit = try hot.lookupAndRestore(&ring, &offset, s, ids[0 .. floor + 1], false, &.{}, null);
    try t.expectEqual(floor, hit.matched);
    try t.expectEqual(floor, offset);
    try full.restore(&ref_snap);
    try full.truncate(floor, s);
    try checkResident(&ring, &full, s);
    try appendPair(&ring, &full, 2048, &seed, s);
}
