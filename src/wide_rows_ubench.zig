//! MLX's qmv_wide under Lesto's wide-rows flag (`mlx_lesto_quantized_matmul_wide_rows`): 1 to 5 transposed affine
//! rows run in one tile of exactly M vectors, one row included. The identity test checks that each row of a 2- and
//! 3-row call equals the one-row call bit for bit at the 2-bit head shortlist shape (N 162489, K 2816) and a 4-bit
//! projection shape. The env-gated microbench times, on the head shape: plain one-row qmv, wide at 1 row, wide at
//! 3 rows, and three one-row qmv calls, so the cost sheet's head numbers are measured, not inferred.
//!   WIDE_ROWS_UBENCH=1 zig build test -Doptimize=ReleaseFast -Dtest-filter="wide rows"

const std = @import("std");
const mlx = @import("mlx.zig");
const io_util = @import("io_util.zig");

const GS: u32 = 64;
const WARM = 5;
const BATCHES = 21;
// A large batch takes about 45 ms on the head shape, so a timed step (21 batches) lasts about 1 s, several macmon
// samples (lab lesson 55: read each comparison within one GPU clock state).
const CALLS_SMALL = 8;
const CALLS_LARGE = 64;

const Bank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    n: c_int,
    k: c_int,
    bits: u32,

    fn deinit(b: Bank) void {
        _ = mlx.mlx_array_free(b.w);
        _ = mlx.mlx_array_free(b.sc);
        _ = mlx.mlx_array_free(b.bi);
    }

    /// Bytes one call reads from the bank: packed words plus bf16 scale and bias per group.
    fn bytes(b: Bank) f64 {
        const n: f64 = @floatFromInt(b.n);
        const k: f64 = @floatFromInt(b.k);
        return n * (k * @as(f64, @floatFromInt(b.bits)) / 8.0 + k / @as(f64, @floatFromInt(GS)) * 4.0);
    }
};

fn randUniformBf16(rnd: std.Random, shape: []const c_int, lo: f32, hi: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const lo_a = mlx.mlx_array_new_float(lo);
    defer _ = mlx.mlx_array_free(lo_a);
    const hi_a = mlx.mlx_array_new_float(hi);
    defer _ = mlx.mlx_array_free(hi_a);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo_a, hi_a, shape.ptr, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, u, .bfloat16, s));
    return out;
}

/// Any bit pattern is a valid affine row, so the packed words come straight from the RNG.
fn bank(rnd: std.Random, n: c_int, k: c_int, bits: u32, s: mlx.mlx_stream) !Bank {
    const words: c_int = @intCast(@divExact(@as(u32, @intCast(k)) * bits, 32));
    const groups: c_int = @divExact(k, @as(c_int, @intCast(GS)));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const w_shape = [_]c_int{ n, words };
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_random_bits(&w, &w_shape, 2, 4, key, s));
    const g_shape = [_]c_int{ n, groups };
    const sc = try randUniformBf16(rnd, &g_shape, 0.01, 0.06, s);
    errdefer _ = mlx.mlx_array_free(sc);
    const bi = try randUniformBf16(rnd, &g_shape, -0.5, 0.5, s);
    const b = Bank{ .w = w, .sc = sc, .bi = bi, .n = n, .k = k, .bits = bits };
    const all = [_]mlx.mlx_array{ w, sc, bi };
    try evalAll(&all);
    return b;
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (outs) |o| _ = mlx.mlx_vector_array_append_value(vec, o);
    try mlx.check(mlx.mlx_eval(vec));
}

/// y = x @ dequant(w).T, built with the wide-rows flag set as asked (the flag is read when the op is built).
fn qmm(x: mlx.mlx_array, b: Bank, wide: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    _ = mlx.mlx_lesto_quantized_matmul_wide_rows(wide);
    defer _ = mlx.mlx_lesto_quantized_matmul_wide_rows(false);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_quantized_matmul(&y, x, b.w, b.sc, b.bi, true, mlx.mlx_optional_int.some(@intCast(GS)), mlx.mlx_optional_int.some(@intCast(b.bits)), "affine", s));
    return y;
}

fn bitsEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var ua = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ua);
    var ub = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ub);
    try mlx.check(mlx.mlx_view(&ua, a, .uint16, s));
    try mlx.check(mlx.mlx_view(&ub, b, .uint16, s));
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_array_equal(&e, ua, ub, false, s));
    try mlx.check(mlx.mlx_array_eval(e));
    var v: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&v, e));
    return v;
}

fn rowOf(x: mlx.mlx_array, r: c_int, cols: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var xr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xr);
    try mlx.check(mlx.mlx_slice(&xr, x, &.{ r, 0 }, 2, &.{ r + 1, cols }, 2, &.{ 1, 1 }, 2, s));
    var xc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&xc, xr, false, s));
    return xc;
}

// Bar: under the flag, each row of a 2- and 3-row call equals the one-row call bit for bit, at the 2-bit head shape
// and a 4-bit projection shape (N 2048, K 2816), over three random inputs per width.
test "wide rows: each row of a 2- and 3-row qmv_wide call equals the one-row wide call bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x3A1D);
    const rnd = prng.random();
    const Shape = struct { n: c_int, k: c_int, bits: u32 };
    // The 2-bit head, a 4-bit part, and the six 4-bit projection shapes one-row decode serves (joined where served).
    for ([_]Shape{
        .{ .n = 162489, .k = 2816, .bits = 2 }, .{ .n = 2048, .k = 2816, .bits = 4 }, .{ .n = 8192, .k = 2816, .bits = 4 },
        .{ .n = 2816, .k = 4096, .bits = 4 },   .{ .n = 9216, .k = 2816, .bits = 4 }, .{ .n = 2816, .k = 8192, .bits = 4 },
        .{ .n = 4224, .k = 2816, .bits = 4 },   .{ .n = 2816, .k = 2112, .bits = 4 },
    }) |sh| {
        const b = try bank(rnd, sh.n, sh.k, sh.bits, s);
        defer b.deinit();
        // Three random inputs per width: over 1M compared values on the head shape (lab lesson 52).
        for ([_]c_int{ 2, 3, 2, 3, 2, 3 }) |rows| {
            const x = try randUniformBf16(rnd, &[_]c_int{ rows, sh.k }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(x);
            const block = try qmm(x, b, true, s);
            defer _ = mlx.mlx_array_free(block);
            var r: c_int = 0;
            while (r < rows) : (r += 1) {
                const xr = try rowOf(x, r, sh.k, s);
                defer _ = mlx.mlx_array_free(xr);
                const one = try qmm(xr, b, true, s);
                defer _ = mlx.mlx_array_free(one);
                const got = try rowOf(block, r, sh.n, s);
                defer _ = mlx.mlx_array_free(got);
                std.testing.expect(try bitsEqual(got, one, s)) catch |e| {
                    std.debug.print("\n[wide-rows] n={d} k={d} bits={d} rows={d} row={d} differs\n", .{ sh.n, sh.k, sh.bits, rows, r });
                    return e;
                };
            }
        }
    }
}

const Arm = enum { qmv1, wide1, wide3, qmv1x3 };

/// One unit of work for the arm: one call (three one-row calls for qmv1x3, on rows prepared outside the timed loop),
/// returned for the batch's eval.
fn unit(b: Bank, arm: Arm, x1: mlx.mlx_array, x3: mlx.mlx_array, rows3: [3]mlx.mlx_array, out: []mlx.mlx_array, s: mlx.mlx_stream) !usize {
    switch (arm) {
        .qmv1 => out[0] = try qmm(x1, b, false, s),
        .wide1 => out[0] = try qmm(x1, b, true, s),
        .wide3 => out[0] = try qmm(x3, b, true, s),
        .qmv1x3 => {
            for (0..3) |i| out[i] = try qmm(rows3[i], b, false, s);
            return 3;
        },
    }
    return 1;
}

/// Median wall time of a batch of `n` units (one eval per batch, fresh activations per unit), after WARM batches.
fn batchMedian(b: Bank, arm: Arm, n: usize, rnd: std.Random, s: mlx.mlx_stream) !f64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var times: [BATCHES]u64 = undefined;
    var outs: [3 * CALLS_LARGE]mlx.mlx_array = undefined;
    var xs1: [CALLS_LARGE]mlx.mlx_array = undefined;
    var xs3: [CALLS_LARGE]mlx.mlx_array = undefined;
    var rows3: [CALLS_LARGE][3]mlx.mlx_array = undefined;
    for (0..n) |i| {
        xs1[i] = try randUniformBf16(rnd, &[_]c_int{ 1, b.k }, -1.0, 1.0, s);
        xs3[i] = try randUniformBf16(rnd, &[_]c_int{ 3, b.k }, -1.0, 1.0, s);
        for (0..3) |r| rows3[i][r] = try rowOf(xs3[i], @intCast(r), b.k, s);
    }
    defer for (0..n) |i| {
        _ = mlx.mlx_array_free(xs1[i]);
        _ = mlx.mlx_array_free(xs3[i]);
        for (rows3[i]) |a| _ = mlx.mlx_array_free(a);
    };
    try evalAll(xs1[0..n]);
    try evalAll(xs3[0..n]);
    for (0..n) |i| try evalAll(&rows3[i]);
    for (0..WARM + BATCHES) |bi| {
        var sw = io_util.Stopwatch.init(io);
        var used: usize = 0;
        for (0..n) |i| used += try unit(b, arm, xs1[i], xs3[i], rows3[i], outs[used..], s);
        try evalAll(outs[0..used]);
        if (bi >= WARM) times[bi - WARM] = sw.read();
        for (outs[0..used]) |o| _ = mlx.mlx_array_free(o);
    }
    std.mem.sort(u64, &times, {}, std.sort.asc(u64));
    return @floatFromInt(times[BATCHES / 2]);
}

// Bar: prints, per arm on the head shape, the marginal time a unit (the slope between CALLS_SMALL and CALLS_LARGE
// units a batch, which cancels the fixed eval cost), over three rounds with the arm order rotating.
test "wide rows: microbench on the 2-bit head shape (WIDE_ROWS_UBENCH=1)" {
    if (std.c.getenv("WIDE_ROWS_UBENCH") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x3A1E);
    const rnd = prng.random();
    const b = try bank(rnd, 162489, 2816, 2, s);
    defer b.deinit();
    const arms = [_]Arm{ .qmv1, .wide1, .wide3, .qmv1x3 };
    std.debug.print("\n[wide-rows-ubench] start shape n=162489 k=2816 bits=2 gs=64 bank_mb={d:.1} unit=us_marginal_wall\n", .{b.bytes() / 1e6});
    for (0..3) |round| {
        for (0..arms.len) |j| {
            const arm = arms[(j + round) % arms.len];
            const small = try batchMedian(b, arm, CALLS_SMALL, rnd, s);
            const large = try batchMedian(b, arm, CALLS_LARGE, rnd, s);
            const marg_us = (large - small) / @as(f64, CALLS_LARGE - CALLS_SMALL) / 1000.0;
            // qmv1x3 reads the bank three times a unit.
            const passes: f64 = if (arm == .qmv1x3) 3.0 else 1.0;
            const t_ms = io_util.nowMs(std.Io.Threaded.global_single_threaded.io());
            std.debug.print("[wide-rows-ubench] t_ms={d} round={d} arm={s} marginal_us={d:.1} gbps={d:.0}\n", .{ t_ms, round, @tagName(arm), marg_us, passes * b.bytes() / (marg_us * 1e3) });
        }
    }
}
