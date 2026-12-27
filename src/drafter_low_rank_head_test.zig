//! Tests of the drafter's low-rank greedy pick (`drafter_low_rank_head.zig`) against plain MLX ops: random heads, tied rows,
//! reserved ids, the switch, the built-in matrix, the projection file, and (LOW_RANK_HEAD_DATA=<safetensors>) a real head with real drafter states.
const std = @import("std");
const mlx = @import("mlx.zig");
const lr = @import("drafter_low_rank_head.zig");
const drafter = @import("drafter.zig");
const Array = mlx.mlx_array;
const testing = std.testing;

const VOCAB: c_int = 262144;

/// Where the running test stands: the build runner hides a failed test's error name.
var at: []const u8 = "start";

fn report(name: []const u8, e: anyerror) anyerror {
    if (e != error.SkipZigTest) std.debug.print("\n[low-rank-head-test] FAILED {s} at={s} err={s}\n", .{ name, at, @errorName(e) });
    return e;
}

fn free(a: Array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

fn freeBank(b: lr.Bank) void {
    for ([_]Array{ b.w, b.sc, b.bi }) |a| free(a);
}

fn uniform(rnd: std.Random, shape: []const c_int, lo: f32, hi: f32, s: mlx.mlx_stream) !Array {
    var key = mlx.mlx_array_new();
    defer free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const a = mlx.mlx_array_new_float(lo);
    defer free(a);
    const b = mlx.mlx_array_new_float(hi);
    defer free(b);
    var u = mlx.mlx_array_new();
    defer free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, a, b, shape.ptr, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    errdefer free(out);
    try mlx.check(mlx.mlx_astype(&out, u, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// `a` stacked on itself: row r and row r + rows / 2 are the same.
fn twice(a: Array, s: mlx.mlx_stream) !Array {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (0..2) |_| try mlx.check(mlx.mlx_vector_array_append_value(vec, a));
    var out = mlx.mlx_array_new();
    errdefer free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn randBank(rnd: std.Random, rows: c_int, cols: c_int, s: mlx.mlx_stream) !lr.Bank {
    var key = mlx.mlx_array_new();
    defer free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    var w = mlx.mlx_array_new();
    errdefer free(w);
    try mlx.check(mlx.mlx_random_bits(&w, &[_]c_int{ rows, @divExact(cols, 8) }, 2, 4, key, s));
    try mlx.check(mlx.mlx_array_eval(w));
    const sc = try uniform(rnd, &.{ rows, @divExact(cols, 64) }, 0.01, 0.06, s);
    errdefer free(sc);
    const bi = try uniform(rnd, &.{ rows, @divExact(cols, 64) }, -0.5, 0.0, s);
    return .{ .w = w, .sc = sc, .bi = bi };
}

/// `x` through the 4-bit rows with MLX's own matmul, on the host.
fn scoresOf(alloc: std.mem.Allocator, x: Array, b: lr.Bank, s: mlx.mlx_stream) ![]f32 {
    var y = mlx.mlx_array_new();
    defer free(y);
    try mlx.check(mlx.mlx_quantized_matmul(&y, x, b.w, b.sc, b.bi, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
    var f = mlx.mlx_array_new();
    defer free(f);
    try mlx.check(mlx.mlx_astype(&f, y, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const p = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return alloc.dupe(f32, p[0..mlx.mlx_array_size(f)]);
}

fn byScore(scores: []const f32, a: u32, b: u32) bool {
    return scores[a] > scores[b] or (scores[a] == scores[b] and a < b);
}

const Case = struct { head: *const lr.Head, x: Array, served: lr.Bank, ids: ?[]const u32, ids_arr: Array, mask: ?[]const bool, mask_arr: ?Array };

fn idOf(c: *const Case, row: u32) u32 {
    return if (c.ids) |ids| ids[row] else row;
}

/// The definition: the 256 best rows by the projected score, then the best served score among those not masked, the lowest
/// row winning a tie.
fn reference(alloc: std.mem.Allocator, c: *const Case, s: mlx.mlx_stream) !u32 {
    var z = mlx.mlx_array_new();
    defer free(z);
    try mlx.check(mlx.mlx_matmul(&z, c.x, c.head.projection, s));
    const first = try scoresOf(alloc, z, c.head.low, s);
    defer alloc.free(first);
    const served = try scoresOf(alloc, c.x, c.served, s);
    defer alloc.free(served);
    const order = try alloc.alloc(u32, first.len);
    defer alloc.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, order, @as([]const f32, first), byScore);
    var best: ?u32 = null;
    for (order[0..@intCast(lr.RESCORED)]) |row| {
        if (c.mask) |m| if (m[idOf(c, row)]) continue;
        if (best == null or byScore(served, row, best.?)) best = row;
    }
    return idOf(c, best orelse return error.AllMasked);
}

fn picked(c: *const Case, s: mlx.mlx_stream) !u32 {
    const t = try lr.pick(c.head, c.x, c.served, c.ids_arr, c.mask_arr, s);
    defer free(t);
    try testing.expectEqualSlices(c_int, &.{ 1, 1 }, mlx.getShape(t));
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(t));
    try mlx.check(mlx.mlx_array_eval(t));
    return (mlx.mlx_array_data_uint32(t) orelse return error.NoData)[0];
}

test "drafter low-rank head: the pick is the plain ops' pick, over tied rows and reserved ids" {
    randomHeads() catch |e| return report("random", e);
}

fn randomHeads() !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x10A3);
    const rnd = prng.random();
    // The two served heads, then one whose second half repeats its first, so every score is tied.
    for ([_]struct { rows: c_int, cut: bool, tied: bool }{
        .{ .rows = VOCAB, .cut = false, .tied = false },
        .{ .rows = 162489, .cut = true, .tied = false },
        .{ .rows = 65536, .cut = true, .tied = true },
        .{ .rows = lr.MIN_ROWS, .cut = false, .tied = true },
    }) |k| {
        at = "banks";
        const made = if (k.tied) @divExact(k.rows, 2) else k.rows;
        var head = lr.Head{ .projection = try uniform(rnd, &.{ lr.HIDDEN, lr.DIRECTIONS }, -0.05, 0.05, s), .low = .{ .w = .{}, .sc = .{}, .bi = .{} }, .rows = k.rows };
        defer head.deinit();
        head.low = try randBank(rnd, made, lr.DIRECTIONS, s);
        var served = try randBank(rnd, made, lr.HIDDEN, s);
        defer freeBank(served);
        if (k.tied) inline for (.{ "w", "sc", "bi" }) |f| {
            inline for (.{ &head.low, &served }) |b| {
                const t = try twice(@field(b, f), s);
                free(@field(b, f));
                @field(b, f) = t;
            }
        };
        const ids = try alloc.alloc(u32, @intCast(k.rows));
        defer alloc.free(ids);
        for (ids, 0..) |*v, i| v.* = @intCast(i + i / 2); // ascending, below the vocabulary size
        const ids_arr: Array = if (k.cut) mlx.mlx_array_new_data(ids.ptr, &.{k.rows}, 1, .uint32) else .{};
        defer free(ids_arr);
        const mask = try alloc.alloc(bool, @intCast(VOCAB));
        defer alloc.free(mask);

        const calls = 24;
        var same: u32 = 0;
        var same_masked: u32 = 0;
        for (0..calls) |_| {
            const x = try uniform(rnd, &.{ 1, 1, lr.HIDDEN }, -1.0, 1.0, s);
            defer free(x);
            var c = Case{ .head = &head, .x = x, .served = served, .ids = if (k.cut) ids else null, .ids_arr = ids_arr, .mask = null, .mask_arr = null };
            at = "pick";
            const got = try picked(&c, s);
            same += @intFromBool(got == try reference(alloc, &c, s));
            // Of two equal rows the lower one, as an argmax over the whole head takes
            if (k.tied) try testing.expect(got < idOf(&c, @intCast(made)));
            at = "masked pick";
            @memset(mask, false);
            mask[got] = true;
            const mask_arr = mlx.mlx_array_new_data(mask.ptr, &.{VOCAB}, 1, .bool_);
            defer free(mask_arr);
            c.mask = mask;
            c.mask_arr = mask_arr;
            const other = try picked(&c, s);
            try testing.expect(other != got);
            same_masked += @intFromBool(other == try reference(alloc, &c, s));
        }
        std.debug.print("\n[low-rank-head-test] rows={d} cut={} tied={} calls={d} same={d} same_masked={d}\n", .{ k.rows, k.cut, k.tied, calls, same, same_masked });
        at = "agreement";
        // The first pass sums in another order than MLX's matmul, so one row at the edge of the 256 may differ
        try testing.expect(same + 1 >= calls and same_masked + 1 >= calls);
    }
}

fn saveProjection(path: [*:0]const u8, name: [*:0]const u8, shape: []const c_int, dtype: mlx.mlx_dtype) !void {
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var a = mlx.mlx_array_new();
    defer free(a);
    try mlx.check(mlx.mlx_ones(&a, shape.ptr, shape.len, dtype, cpu));
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    try mlx.check(mlx.mlx_map_string_to_array_insert(map, name, a));
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_save_safetensors(path, map, meta));
}

test "drafter low-rank head: a missing, broken or wrong-size projection file is refused with a reason, a right one loads" {
    projectionFiles() catch |e| return report("files", e);
}

fn projectionFiles() !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    mlx.installErrorHandler(); // as the server does: MLX's own handler exits on a broken file
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPathFile(io, ".", &buf)];
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/p.safetensors", .{dir}, 0);
    defer testing.allocator.free(path);
    var why: []const u8 = "";
    at = "missing";
    try testing.expect(lr.loadProjection(path, &why) == null);
    try testing.expectEqualStrings("the file is missing", why);
    // A refusal never leaves an MLX error behind: the scheduler would stop the server's start on it.
    try testing.expect(!mlx.errorPending());
    at = "not safetensors";
    try tmp.dir.writeFile(io, .{ .sub_path = "p.safetensors", .data = "not a safetensors file, only some text" });
    why = "";
    try testing.expect(lr.loadProjection(path, &why) == null);
    try testing.expectEqualStrings("it is not a safetensors file with a `projection` tensor", why);
    try testing.expect(!mlx.errorPending());
    at = "wrong shape";
    for ([_]struct { [*:0]const u8, []const c_int, mlx.mlx_dtype }{
        .{ "projection", &.{ 1024, 256 }, .bfloat16 },
        .{ "projection", &.{ 1024, 320 }, .float32 },
        .{ "other", &.{ 1024, 320 }, .bfloat16 },
    }) |bad| {
        try saveProjection(path, bad[0], bad[1], bad[2]);
        why = "";
        try testing.expect(lr.loadProjection(path, &why) == null);
        try testing.expect(why.len != 0);
        try testing.expect(!mlx.errorPending());
    }
    at = "right";
    try saveProjection(path, "projection", &.{ lr.HIDDEN, lr.DIRECTIONS }, .bfloat16);
    const p = lr.loadProjection(path, &why) orelse return error.RightFileRefused;
    free(p);
}

test "drafter low-rank head: on by default; the switch reads 0 and empty as off, 1 as the built-in matrix, anything else as a file" {
    try testing.expectEqual(lr.Source.built_in, lr.sourceFrom(null));
    for ([_][*:0]const u8{ "", "0" }) |v| try testing.expectEqual(lr.Source.off, lr.sourceFrom(v));
    try testing.expectEqual(lr.Source.built_in, lr.sourceFrom("1"));
    for ([_][*:0]const u8{ "2", "on", "01", " 1", "/no/such/file" }) |v| {
        const source = lr.sourceFrom(v);
        try testing.expect(source == .file);
        try testing.expectEqualStrings(std.mem.span(v), source.name());
    }
    var why: []const u8 = "";
    try testing.expect(lr.projectionOf(lr.sourceFrom("/no/such/file"), &why) == null);
    try testing.expectEqualStrings("the file is missing", why);
}

test "drafter low-rank head: the built-in matrix is the recorded one, its directions are orthonormal, and it loads as its bytes" {
    builtIn() catch |e| return report("built-in", e);
}

fn builtIn() !void {
    at = "sha256";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(lr.builtInBytes(), &digest, .{});
    try testing.expectEqualStrings(lr.BUILT_IN_SHA256, &std.fmt.bytesToHex(digest, .lower));
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const s = mlx.gpuStream();
    at = "load";
    var why: []const u8 = "";
    const p = lr.projectionOf(.built_in, &why) orelse return error.BuiltInRefused;
    defer free(p);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(p));
    try testing.expectEqualSlices(c_int, &.{ lr.HIDDEN, lr.DIRECTIONS }, mlx.getShape(p));
    at = "same bits";
    try mlx.check(mlx.mlx_array_eval(p));
    const got = mlx.mlx_array_data_bfloat16(p) orelse return error.NoData;
    try testing.expectEqualSlices(u8, lr.builtInBytes(), std.mem.sliceAsBytes(got[0..@intCast(lr.HIDDEN * lr.DIRECTIONS)]));
    // Orthonormal columns: a transposed or shifted matrix would not have them.
    at = "orthonormal";
    var f = mlx.mlx_array_new();
    defer free(f);
    try mlx.check(mlx.mlx_astype(&f, p, .float32, s));
    var t = mlx.mlx_array_new();
    defer free(t);
    try mlx.check(mlx.mlx_transpose(&t, f, s));
    var g = mlx.mlx_array_new();
    defer free(g);
    try mlx.check(mlx.mlx_matmul(&g, t, f, s));
    try mlx.check(mlx.mlx_array_eval(g));
    const gram = mlx.mlx_array_data_float32(g) orelse return error.NoData;
    const d: usize = @intCast(lr.DIRECTIONS);
    for (0..d) |i| for (0..d) |j| {
        try testing.expectApproxEqAbs(@as(f32, if (i == j) 1 else 0), gram[i * d + j], 0.01);
    };
}

/// Device memory in use once everything submitted has run and nothing is cached.
fn settledBytes(s: mlx.mlx_stream) !usize {
    try mlx.check(mlx.mlx_synchronize(s));
    try mlx.check(mlx.mlx_clear_cache());
    var active: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&active));
    return active;
}

test "drafter low-rank head: a pick that fails its probe leaves the whole head serving, no pending error, nothing leaked" {
    failedProbes() catch |e| return report("probe", e);
}

fn failedProbes() !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    mlx.installErrorHandler(); // as the server does: MLX's own handler exits on the first failure
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9B0E);
    const rnd = prng.random();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPathFile(io, ".", &buf)];
    const path = try std.fmt.allocPrintSentinel(alloc, "{s}/p.safetensors", .{dir}, 0);
    defer alloc.free(path);
    at = "inputs";
    try saveProjection(path, "projection", &.{ lr.HIDDEN, lr.DIRECTIONS }, .bfloat16);
    const n: c_int = 2 * lr.MIN_ROWS;
    const rows = try uniform(rnd, &.{ n, lr.HIDDEN }, -0.05, 0.05, s);
    defer free(rows);
    const served = try randBank(rnd, n, lr.HIDDEN, s);
    defer freeBank(served);
    var ids: [2 * lr.MIN_ROWS]u32 = undefined;
    for (&ids, 1..) |*v, id| v.* = @intCast(id);
    const ids_arr = mlx.mlx_array_new_data(&ids, &.{n}, 1, .uint32);
    defer free(ids_arr);
    const x = try uniform(rnd, &.{ 1, 1, lr.HIDDEN }, -1.0, 1.0, s);
    defer free(x);
    const whole = try scoresOf(alloc, x, served, s);
    defer alloc.free(whole);

    // Only the fields the binding reads; the model is never freed as a whole.
    var dm: drafter.DrafterModel = undefined;
    dm.s = s;
    dm.config.vocab_size = @intCast(n + 1);
    dm.head_q4 = .{ .w = served.w, .sc = served.sc, .bi = served.bi };
    dm.head_idx = ids_arr;
    dm.head_low_rank = null;
    defer if (dm.head_low_rank) |*h| h.deinit();
    defer lr.failPicksForTest(.none);

    const before = try settledBytes(s);
    // The last case's kernels run and pick a token beyond a one-token vocabulary: every id here is 1 or more.
    for ([_]struct { how: lr.TestFailure, vocab: c_int, serves: bool, at: []const u8 }{
        .{ .how = .none, .vocab = n + 1, .serves = true, .at = "working" },
        .{ .how = .compile, .vocab = n + 1, .serves = false, .at = "compile" },
        .{ .how = .threads, .vocab = n + 1, .serves = false, .at = "threads" },
        .{ .how = .none, .vocab = 1, .serves = false, .at = "wrong token" },
        .{ .how = .none, .vocab = n + 1, .serves = true, .at = "working again" },
    }) |c| {
        at = c.at;
        lr.failPicksForTest(c.how);
        dm.config.vocab_size = @intCast(c.vocab);
        dm.bindLowRankHeadFrom(.{ .file = path }, rows);
        try testing.expect(!mlx.errorPending());
        try testing.expect(dm.head_idx.ctx == ids_arr.ctx); // the whole head keeps its ids
        try testing.expectEqual(c.serves, dm.head_low_rank != null);
        if (dm.head_low_rank) |*h| {
            h.deinit();
            dm.head_low_rank = null;
        }
        try testing.expectEqual(before, try settledBytes(s));
        const hq = dm.head_q4.?;
        const now = try scoresOf(alloc, x, .{ .w = hq.w, .sc = hq.sc, .bi = hq.bi }, s);
        defer alloc.free(now);
        try testing.expectEqualSlices(f32, whole, now);
    }

    at = "built in";
    dm.config.vocab_size = @intCast(n + 1);
    dm.bindLowRankHeadFrom(.built_in, rows);
    try testing.expect(dm.head_low_rank != null and !mlx.errorPending());
    dm.head_low_rank.?.deinit();
    dm.head_low_rank = null;
    try testing.expectEqual(before, try settledBytes(s));

    at = "an earlier error";
    var bad = mlx.mlx_array_new();
    defer free(bad);
    try testing.expect(mlx.mlx_matmul(&bad, rows, rows, s) != 0); // [n, 1024] by [n, 1024]
    try testing.expect(mlx.errorPending());
    dm.bindLowRankHeadFrom(.{ .file = path }, rows);
    const kept = mlx.errorPending();
    mlx.dropLatchedErrorUnless(false);
    try testing.expect(kept);
    try testing.expect(dm.head_low_rank == null);
}

test "drafter low-rank head data: a real head on real drafter states (LOW_RANK_HEAD_DATA)" {
    realHead() catch |e| return report("data", e);
}

/// The file holds `head_w/sc/bi`, `low_w/sc/bi_320`, `p_320`, `ids`, `x` [n, 1024] and `served` [n], the served head's own picks.
fn realHead() !void {
    const path = std.c.getenv("LOW_RANK_HEAD_DATA") orelse return error.SkipZigTest;
    const s = mlx.gpuStream();
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    at = "load";
    try mlx.check(mlx.mlx_load_safetensors(&map, &meta, path, cpu));
    const names = [_][*:0]const u8{ "head_w", "head_sc", "head_bi", "low_w_320", "low_sc_320", "low_bi_320", "p_320", "ids", "x", "served" };
    var a: [names.len]Array = @splat(.{});
    defer for (a) |v| free(v);
    for (names, &a) |name, *v| {
        v.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_map_string_to_array_get(v, map, name));
        try mlx.check(mlx.mlx_array_eval(v.*));
    }
    const rows = mlx.getShape(a[0])[0];
    const head = lr.Head{ .projection = a[6], .low = .{ .w = a[3], .sc = a[4], .bi = a[5] }, .rows = rows };
    // The whole vocabulary's file holds one placeholder id, a cut head's one id a row.
    const cut = rows != VOCAB;
    at = "fixture";
    try testing.expectEqual(@as(usize, if (cut) @intCast(rows) else 1), mlx.mlx_array_size(a[7]));
    try testing.expectEqualSlices(c_int, &.{ 512, lr.HIDDEN }, mlx.getShape(a[8]));
    try testing.expectEqual(@as(usize, 512), mlx.mlx_array_size(a[9]));
    const ids: ?[]const u32 = if (cut) (mlx.mlx_array_data_uint32(a[7]) orelse return error.NoData)[0..@intCast(rows)] else null;
    const served = (mlx.mlx_array_data_uint32(a[9]) orelse return error.NoData)[0..mlx.mlx_array_size(a[9])];
    var same: u32 = 0;
    var same_served: u32 = 0;
    at = "picks";
    for (served, 0..) |want, i| {
        var x = mlx.mlx_array_new();
        defer free(x);
        const r: c_int = @intCast(i);
        try mlx.check(mlx.mlx_slice(&x, a[8], &.{ r, 0 }, 2, &.{ r + 1, lr.HIDDEN }, 2, &.{ 1, 1 }, 2, s));
        const c = Case{ .head = &head, .x = x, .served = .{ .w = a[0], .sc = a[1], .bi = a[2] }, .ids = ids, .ids_arr = if (cut) a[7] else .{}, .mask = null, .mask_arr = null };
        const got = try picked(&c, s);
        same += @intFromBool(got == try reference(testing.allocator, &c, s));
        same_served += @intFromBool(got == want);
    }
    std.debug.print("\n[low-rank-head-test] data rows={d} cut={} calls={d} same={d} same_as_served={d}\n", .{ rows, cut, served.len, same, same_served });
    at = "agreement";
    try testing.expect(same + 1 >= served.len);
}
