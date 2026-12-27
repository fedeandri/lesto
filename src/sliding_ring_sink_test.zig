const std = @import("std");
const t = std.testing;
const tf = @import("transformer.zig");
const mlx = @import("mlx.zig");
const ModelConfig = @import("model.zig").ModelConfig;
const HotPrefixCache = @import("prefix_cache.zig").HotPrefixCache;
const Bf16Tally = @import("bit_identity.zig").Bf16Tally;
const storage = .{ "keys", "values", "keys_scales", "keys_biases", "values_scales", "values_biases" };

const Switches = struct {
    ring: ?bool,
    sink: ?bool,
    fused: ?bool,

    fn install(enabled: bool) Switches {
        const saved = Switches{
            .ring = tf.sliding_ring_override,
            .sink = tf.sliding_ring_sink_override,
            .fused = tf.fused256_override,
        };
        tf.sliding_ring_override = true;
        tf.sliding_ring_sink_override = enabled;
        tf.fused256_override = true;
        return saved;
    }

    fn restore(self: Switches) void {
        tf.sliding_ring_override = self.ring;
        tf.sliding_ring_sink_override = self.sink;
        tf.fused256_override = self.fused;
    }
};

fn makeRing(layers: u32, chunk: usize, quant: tf.KVQuantConfig) !tf.KVCache {
    const cfg = ModelConfig{
        .model_type = "gemma4",
        .num_hidden_layers = layers,
        .sliding_ring = true,
        .sliding_window = 1024,
        .sliding_window_pattern = 3,
    };
    var cache = try tf.KVCache.initWithConfig(t.allocator, layers, quant);
    cache.configureSlidingRing(&cfg);
    cache.setRingChunk(&cfg, chunk);
    return cache;
}

fn randomBf16(rnd: std.Random, shape: [4]c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &shape, 4, .float32, 0, 0.25, key, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, x, .bfloat16, s));
    return out;
}

fn append(caches: []const *tf.KVCache, width: c_int, dim: c_int, rnd: std.Random, s: mlx.mlx_stream) !void {
    const k = try randomBf16(rnd, .{ 1, 2, width, dim }, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try randomBf16(rnd, .{ 1, 2, width, dim }, s);
    defer _ = mlx.mlx_array_free(v);
    for (caches) |cache| {
        for (0..cache.entries.len) |i| {
            var view = try cache.update(@intCast(i), k, v, s, 0);
            view.deinit();
        }
    }
}

fn expectRows(got: mlx.mlx_array, original: mlx.mlx_array, start: usize, s: mlx.mlx_stream) !void {
    const sh = mlx.getShape(got);
    const lo: c_int = @intCast(start);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_slice(&want, original, &[_]c_int{ 0, 0, lo, 0 }, 4, &[_]c_int{ sh[0], sh[1], lo + sh[2], sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, got, want, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try t.expect(same);
}

test "sliding ring sink peekMatchedTokens and lookup agree at both edges of the gap" {
    const saved = Switches.install(true);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(1234);
    var ring = try makeRing(3, 2048, tf.KVQuantConfig.dense);
    defer ring.deinit();
    try append(&.{&ring}, 4096, 64, prng.random(), s);
    var first = try ring.snapshot();
    defer first.deinit();
    try t.expectEqual(@as(usize, 0), first.sinkRows());
    try append(&.{&ring}, 2048, 64, prng.random(), s);
    var snap = try ring.snapshot();
    defer snap.deinit();
    const floor = snap.ringFloor();
    try t.expectEqual(@as(usize, 2048), floor);
    try t.expectEqual(@as(usize, 256), snap.sinkRows());
    try t.expectEqual(@as(u64, 0), snap.entries[2].sinkBytes());

    var hot = HotPrefixCache.initWithMem(t.allocator, 1, 0);
    defer hot.deinit();
    var ids: [6144]u32 = @splat(42);
    try t.expect((try hot.commit(&ring, &ids, false)) == .ok);
    const row_bytes = 2 * 2 * 64 * 2;
    const billed: u64 = (2 * (5120 + 256) + 6144) * row_bytes;
    try t.expectEqual(billed, hot.residentBytes());
    try t.expectEqual(billed, ring.residentBytes());

    // A full hit backs up one position. A diverging prompt does not.
    try t.expectEqual(@as(usize, 257), hot.peekMatchedTokens(ids[0..257], false, ring.config));
    try t.expectEqual(@as(usize, 0), hot.peekMatchedTokens(ids[0..258], false, ring.config));
    try t.expectEqual(@as(usize, 0), hot.peekMatchedTokens(ids[0..floor], false, ring.config));
    try t.expectEqual(floor + 1, hot.peekMatchedTokens(ids[0 .. floor + 1], false, ring.config));
    ids[257] = 9;
    try t.expectEqual(@as(usize, 0), hot.peekMatchedTokens(&ids, false, ring.config));
    ids[256] = 9;
    try t.expectEqual(@as(usize, 256), hot.peekMatchedTokens(&ids, false, ring.config));
    ids[256] = 42;
    ids[257] = 42;

    var offset: usize = 0;
    const hit = try hot.lookupAndRestore(&ring, &offset, s, ids[0..257], false, &.{}, null);
    try t.expectEqual(@as(usize, 256), hit.matched);
    try t.expectEqual(hit.matched, offset);
    try t.expectEqual(offset, ring.step);
    for (ring.entries, first.entries) |e, orig| {
        try t.expectEqual(@as(usize, 0), e.base);
        try t.expectEqual(offset, e.offset);
        try t.expectEqual(@as(u64, 0), e.sinkBytes());
        try expectRows(e.key_view, orig.keys, 0, s);
        try expectRows(e.value_view, orig.values, 0, s);
    }
    try append(&.{&ring}, 2048, 64, prng.random(), s);
    try t.expectEqual(@as(usize, 2304), ring.step);
    const tail = try hot.lookupAndRestore(&ring, &offset, s, ids[0 .. floor + 1], false, &.{}, null);
    try t.expectEqual(floor, tail.matched);
    try t.expectEqual(snap.entries[0].base, ring.entries[0].base);
    try t.expectEqual(snap.entries[0].sinkBytes(), ring.entries[0].sinkBytes());
    try t.expectError(error.SlidingRowsDropped, ring.truncate(257, s));
    try t.expectEqual(floor, ring.step);
}

test "sliding ring sink trimmedCopy and shadow clone keep affine triples and charge them once" {
    const saved = Switches.install(true);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(721);
    var ring = try makeRing(1, 2048, tf.KVQuantConfig.affine(8));
    defer ring.deinit();
    try append(&.{&ring}, 4096, 64, prng.random(), s);
    var first = try ring.snapshot();
    defer first.deinit();
    for (0..2) |_| try append(&.{&ring}, 2048, 64, prng.random(), s);
    var snap = try ring.snapshot();
    defer snap.deinit();
    const limit = snap.step - 111;
    try t.expectError(error.SlidingRowsDropped, snap.trimmedCopy(snap.ringFloor() - 1, s));
    var trimmed = try snap.trimmedCopy(limit, s);
    defer trimmed.deinit();
    try t.expectEqual(tf.SLIDING_RING_SINK_ROWS, trimmed.sinkRows());
    // Each of two heads stores 64 one-byte codes and a bf16 scale and bias, for both K and V.
    const per_row = 2 * 2 * (64 + 4);
    const budget = (limit - snap.entries[0].base + tf.SLIDING_RING_SINK_ROWS) * per_row;
    var hot = HotPrefixCache.initWithMem(t.allocator, 1, budget);
    defer hot.deinit();
    const ids: [8192]u32 = @splat(11);
    const status = try hot.commit(&ring, &ids, false);
    try t.expect(status == .ok);
    try t.expectEqual(limit, status.ok);
    try t.expectEqual(budget, hot.residentBytes());

    // Not even the floor fits. The sink itself is still a usable prefix.
    var tiny = HotPrefixCache.initWithMem(t.allocator, 1, 256 * per_row);
    defer tiny.deinit();
    const short = try tiny.commit(&ring, &ids, false);
    try t.expect(short == .ok);
    try t.expectEqual(@as(usize, 256), short.ok);
    try t.expectEqual(@as(u64, 256 * per_row), tiny.residentBytes());
    try t.expectEqual(@as(usize, 256), tiny.peekMatchedTokens(&ids, false, ring.config));

    try ring.restore(&trimmed);
    var shadow = try ring.shadowClone();
    defer shadow.deinit();
    try t.expect(ring.sameStateAs(&shadow));
    trimmed.releaseHandles();
    snap.releaseHandles();
    try ring.truncate(0, s);
    try shadow.truncate(173, s);
    try t.expectEqual(@as(usize, 0), shadow.entries[0].base);
    inline for (storage) |f| {
        const a = @field(shadow.entries[0], f);
        try t.expectEqual(@as(c_int, 173), mlx.getShape(a)[2]);
        try expectRows(a, @field(first.entries[0], f), 0, s);
    }
    try append(&.{&shadow}, 1024, 64, prng.random(), s);
    try t.expectEqual(@as(usize, 1197), shadow.step);
    var offset: usize = 0;
    const restored = try hot.lookupAndRestore(&ring, &offset, s, ids[0..174], false, &.{}, null);
    try t.expectEqual(@as(usize, 173), restored.matched);
}

test "sliding ring sink a branch captures its own prefix on its next first drop" {
    const saved = Switches.install(true);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(942);
    var ring = try makeRing(1, 2048, tf.KVQuantConfig.dense);
    defer ring.deinit();
    for (0..3) |_| try append(&.{&ring}, 2048, 64, prng.random(), s);
    try ring.truncate(93, s);
    for (0..2) |_| try append(&.{&ring}, 2048, 64, prng.random(), s);
    var branch = try ring.snapshot();
    defer branch.deinit();
    try t.expectEqual(@as(usize, 0), branch.sinkRows());
    try t.expect(ring.truncateServesAfterWrite(256, 2048));
    try t.expect(!ring.truncateServesAfterWrite(257, 2048));
    try append(&.{&ring}, 2048, 64, prng.random(), s);
    try t.expect(ring.entries[0].base > 0);
    try ring.truncate(256, s);
    try expectRows(ring.entries[0].keys, branch.entries[0].keys, 0, s);
    try expectRows(ring.entries[0].values, branch.entries[0].values, 0, s);
}

fn compareBand(ring: *tf.KVCache, full: *tf.KVCache, tally: *Bf16Tally, rnd: std.Random, s: mlx.mlx_stream) !void {
    try append(&.{ ring, full }, 1024, 256, rnd, s);
    const q = try randomBf16(rnd, .{ 1, 4, 1024, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const r = ring.entries[0];
    const f = full.entries[0];
    const got = (try tf.fusedSdpa256Prefill(s, q, r.key_view, r.value_view, 1.0, 1024)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(got);
    const ref = (try tf.fusedSdpa256Prefill(s, q, f.key_view, f.value_view, 1.0, 1024)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(ref);
    try tally.add(got, ref, s);
}

test "sliding ring sink regrowth and post-prefill tail give bit-identical band outputs" {
    const saved = Switches.install(true);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(917);
    var ring = try makeRing(1, 8192, tf.KVQuantConfig.dense);
    defer ring.deinit();
    var full = try tf.KVCache.init(t.allocator, 1);
    defer full.deinit();
    try append(&.{ &ring, &full }, 8179, 256, prng.random(), s);
    try ring.compactAfterPrefill(s);
    var snap = try ring.snapshot();
    defer snap.deinit();
    var original = try full.snapshot();
    defer original.deinit();
    try t.expectEqual(tf.SLIDING_RING_SINK_ROWS, snap.sinkRows());
    var tally = Bf16Tally{};
    try compareBand(&ring, &full, &tally, prng.random(), s);
    for ([_]usize{ 1, 173, 256 }) |len| {
        try ring.restore(&snap);
        try full.restore(&original);
        try ring.truncate(len, s);
        try full.truncate(len, s);
        try t.expectEqual(@as(c_int, @intCast(len)), mlx.getShape(ring.entries[0].keys)[2]);
        try compareBand(&ring, &full, &tally, prng.random(), s);
        try tally.add(ring.entries[0].key_view, full.entries[0].key_view, s);
        try tally.add(ring.entries[0].value_view, full.entries[0].value_view, s);
    }
    try tally.expectIdentical("sliding ring sink and compacted tail vs full cache");
}

test "sliding ring post-prefill 2048 keeps every handle, view and position unchanged" {
    const saved = Switches.install(false);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(815);
    var ring = try makeRing(1, 2048, tf.KVQuantConfig.dense);
    defer ring.deinit();
    for (0..8) |_| try append(&.{&ring}, 2048, 64, prng.random(), s);
    ring.evalState();
    try t.expectEqual(@as(usize, 5120), ring.residentLen(0));
    var before = try ring.shadowClone();
    defer before.deinit();
    var snap = try ring.snapshot();
    defer snap.deinit();
    try t.expectEqual(@as(usize, 0), snap.sinkRows());
    const grows = tf.KVCache.kv_cap_buf_grows;
    try ring.compactAfterPrefill(s);
    try t.expectEqual(grows, tf.KVCache.kv_cap_buf_grows);
    try t.expect(ring.sameStateAs(&before));
    var after = try ring.snapshot();
    defer after.deinit();
    try t.expectEqual(snap.ringFloor(), after.ringFloor());
    try t.expectEqual(tf.arrayId(snap.entries[0].keys), tf.arrayId(after.entries[0].keys));
    try t.expectEqual(tf.arrayId(snap.entries[0].values), tf.arrayId(after.entries[0].values));
}

// A request served at chunk 2048 can restore an entry committed at chunk 8192, which holds more than
// keep + 2048 rows; only the chunk guard keeps the compaction off there, so this test fails without it.
test "sliding ring post-prefill 2048 leaves a wider entry restored from chunk 8192 unchanged" {
    const saved = Switches.install(false);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(2048);
    var wide = try makeRing(1, 8192, tf.KVQuantConfig.dense);
    defer wide.deinit();
    try append(&.{&wide}, 8192, 64, prng.random(), s);
    wide.evalState();
    var snap = try wide.snapshot();
    defer snap.deinit();
    try t.expectEqual(@as(usize, 8192), snap.entries[0].offset - snap.entries[0].base);

    var ring = try makeRing(1, 2048, tf.KVQuantConfig.dense);
    defer ring.deinit();
    try ring.restore(&snap);
    try t.expect(ring.residentLen(0) > 3072 + 2048);
    var before = try ring.shadowClone();
    defer before.deinit();
    const grows = tf.KVCache.kv_cap_buf_grows;
    try ring.compactAfterPrefill(s);
    try t.expectEqual(grows, tf.KVCache.kv_cap_buf_grows);
    try t.expect(ring.sameStateAs(&before));
    try t.expectEqual(@as(usize, 8192), ring.residentLen(0));
}

test "sliding ring post-prefill 8192 drops whole tiles, evaluates fresh storage and leaves globals alone" {
    const saved = Switches.install(false);
    defer saved.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(123);
    for ([_]tf.KVQuantConfig{ tf.KVQuantConfig.dense, tf.KVQuantConfig.affine(8) }) |quant| {
        var ring = try makeRing(3, 8192, quant);
        defer ring.deinit();
        try append(&.{&ring}, 8192, 64, prng.random(), s);
        try append(&.{&ring}, 8179, 64, prng.random(), s);
        var before = try ring.snapshot();
        defer before.deinit();
        try t.expectEqual(@as(usize, 5120), before.entries[0].base);
        try ring.compactAfterPrefill(s);
        try t.expectEqual(before.step, ring.step);
        try t.expectEqual(tf.arrayId(before.entries[2].keys), tf.arrayId(ring.entries[2].keys));
        try t.expectEqual(tf.arrayId(before.entries[2].values), tf.arrayId(ring.entries[2].values));
        for (ring.entries[0..2], before.entries[0..2]) |e, orig| {
            try t.expectEqual(@as(usize, 13312), e.base);
            try t.expectEqual(before.step, e.offset);
            try t.expectEqual(@as(usize, 3059), e.offset - e.base);
            try t.expectEqual(@as(u64, 0), e.sinkBytes());
            inline for (storage) |f| {
                const a = @field(e, f);
                if (a.ctx != null) {
                    try t.expectEqual(@as(c_int, 5120), mlx.getShape(a)[2]);
                    var ready = false;
                    try mlx.check(mlx._mlx_array_is_available(&ready, a));
                    try t.expect(ready);
                }
            }
            try expectRows(e.key_view, orig.keys, e.base - orig.base, s);
            try expectRows(e.value_view, orig.values, e.base - orig.base, s);
        }
        var once = try ring.shadowClone();
        defer once.deinit();
        try ring.compactAfterPrefill(s);
        try t.expect(ring.sameStateAs(&once));
        try append(&.{&ring}, 1, 64, prng.random(), s);
        try t.expectEqual(@as(usize, 3060), ring.residentLen(0));
    }
}
