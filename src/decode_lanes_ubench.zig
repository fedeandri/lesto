//! Env-gated microbench of MLX_SERVE_DECODE_LANES on the projection shapes one-row decode really serves: the joined
//! Q|K|V, global Q|K and shared gate|up matmuls, plus O and down, each called through the served entry point
//! `qmatmulBits` with the switch off (MLX's one-row qmv or qmv_fast) and on (the verify lanes' split-K kernel), and the
//! joined shapes also as their separate parts. The earlier lab bench timed only the separate parts, which decode does
//! not run at one row.
//!   DECODE_LANES_UBENCH=1 zig build test -Doptimize=ReleaseFast -Dtest-filter="decode lanes ubench"

const std = @import("std");
const mlx = @import("mlx.zig");
const xfm = @import("transformer.zig");
const io_util = @import("io_util.zig");

const GS: u32 = 64;
// Weight copies cycled per shape so they total at least 64 MB, past the M4 Pro's caches, and a call never finds its
// weights cached.
const MAX_COPIES = 24;
fn copiesFor(n: c_int, k: c_int) usize {
    const bytes: f64 = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k)) * (0.5 + 4.0 / 64.0);
    return std.math.clamp(@as(usize, @intFromFloat(@ceil(64e6 / bytes))), 2, MAX_COPIES);
}
const WARM = 3;
const BATCHES = 15;
const CALLS_SMALL = 8;
const CALLS_LARGE = 48;

/// One served projection: out N, in K, calls per decode token, and the parts it splits into when not joined.
const Proj = struct { name: []const u8, n: c_int, k: c_int, per_token: u32, parts: []const c_int };

const PROJS = [_]Proj{
    .{ .name = "sl_qkv", .n = 8192, .k = 2816, .per_token = 25, .parts = &.{ 4096, 2048, 2048 } },
    .{ .name = "sl_o", .n = 2816, .k = 4096, .per_token = 25, .parts = &.{2816} },
    .{ .name = "gl_qk", .n = 9216, .k = 2816, .per_token = 5, .parts = &.{ 8192, 1024 } },
    .{ .name = "gl_o", .n = 2816, .k = 8192, .per_token = 5, .parts = &.{2816} },
    .{ .name = "sh_gu", .n = 4224, .k = 2816, .per_token = 30, .parts = &.{ 2112, 2112 } },
    .{ .name = "sh_down", .n = 2816, .k = 2112, .per_token = 30, .parts = &.{2816} },
};

const Bank = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };

fn randBf16(rnd: std.Random, shape: []const c_int, lo: f32, hi: f32, s: mlx.mlx_stream) !mlx.mlx_array {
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

fn bank(rnd: std.Random, n: c_int, k: c_int, s: mlx.mlx_stream) !Bank {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const ws = [_]c_int{ n, @divExact(k * 4, 32) };
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_bits(&w, &ws, 2, 4, key, s));
    const gs_shape = [_]c_int{ n, @divExact(k, @as(c_int, GS)) };
    const sc = try randBf16(rnd, &gs_shape, 0.01, 0.06, s);
    const bi = try randBf16(rnd, &gs_shape, -0.5, 0.5, s);
    const all = [_]mlx.mlx_array{ w, sc, bi };
    try evalAll(&all);
    return .{ .w = w, .sc = sc, .bi = bi };
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (outs) |o| _ = mlx.mlx_vector_array_append_value(vec, o);
    try mlx.check(mlx.mlx_eval(vec));
}

/// x + 0 * out[0, 0]: the next call depends on this one, as in a served forward, at the cost of two tiny ops that both
/// arms pay alike.
fn chainNext(x0: mlx.mlx_array, y: mlx.mlx_array, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_slice(&e, y, &.{ 0, 0 }, 2, &.{ 1, 1 }, 2, &.{ 1, 1 }, 2, s));
    _ = n;
    // A bf16 zero, so the chained activation stays bf16 (a float32 scalar would promote it and the lanes would refuse it).
    const zero_f = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_f);
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, zero_f, .bfloat16, s));
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_multiply(&z, e, zero, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&out, x0, z, s));
    return out;
}

/// Wall ns of one batch: `calls` dependent units, each the projection joined (one call of N) or as its parts.
/// When set, each call is MLX's quantized_matmul built under the wide-rows flag (qmv_wide, one tile of the call's rows)
/// instead of the served qmatmulBits.
var wide_mode: bool = false;

fn call(x: mlx.mlx_array, b: Bank, s: mlx.mlx_stream) !mlx.mlx_array {
    if (!wide_mode) return xfm.qmatmulBits(x, b.w, b.sc, b.bi, 4, GS, .affine, s);
    _ = mlx.mlx_lesto_quantized_matmul_wide_rows(true);
    defer _ = mlx.mlx_lesto_quantized_matmul_wide_rows(false);
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_quantized_matmul(&y, x, b.w, b.sc, b.bi, true, mlx.mlx_optional_int.some(@intCast(GS)), mlx.mlx_optional_int.some(4), "affine", s));
    return y;
}

fn batch(banks: []const []const Bank, ns: []const c_int, x0: mlx.mlx_array, calls: usize, s: mlx.mlx_stream) !u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = io_util.Stopwatch.init(io);
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&x, x0));
    defer _ = mlx.mlx_array_free(x);
    // Only the first output feeds the chain (the same chain ops in every arm); the other parts' outputs are kept and
    // evaluated with the batch, so they are computed, each after the unit's input exists.
    var extra: [2 * CALLS_LARGE + 1]mlx.mlx_array = undefined;
    var n_extra: usize = 0;
    defer for (extra[0..n_extra]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for (0..calls) |c| {
        // No bank: the chain ops alone, timed so every arm can subtract them.
        var first: mlx.mlx_array = mlx.mlx_array_new();
        if (banks.len == 0) try mlx.check(mlx.mlx_array_set(&first, x)) else _ = mlx.mlx_array_free(first);
        for (banks, 0..) |copies, i| {
            const b = copies[c % copies.len];
            const y = try call(x, b, s);
            if (i == 0) first = y else {
                extra[n_extra] = y;
                n_extra += 1;
            }
        }
        defer _ = mlx.mlx_array_free(first);
        const nx = try chainNext(x0, first, ns[0], s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    extra[n_extra] = x;
    try evalAll(extra[0 .. n_extra + 1]);
    return sw.read();
}

fn median(b: []const []const Bank, ns: []const c_int, x0: mlx.mlx_array, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [BATCHES]u64 = undefined;
    for (0..WARM + BATCHES) |i| {
        const v = try batch(b, ns, x0, calls, s);
        if (i >= WARM) t[i - WARM] = v;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[BATCHES / 2]);
}

/// Marginal us per unit: the slope between CALLS_SMALL and CALLS_LARGE units a batch, which cancels the fixed eval cost.
fn marginalUs(b: []const []const Bank, ns: []const c_int, x0: mlx.mlx_array, s: mlx.mlx_stream) !f64 {
    const small = try median(b, ns, x0, CALLS_SMALL, s);
    const large = try median(b, ns, x0, CALLS_LARGE, s);
    return (large - small) / @as(f64, CALLS_LARGE - CALLS_SMALL) / 1000.0;
}

// Bar: prints per served shape the marginal us of one unit with the switch off and on, joined and as parts, and the
// per-token totals; the numbers are the measurement.
test "decode lanes ubench: served one-row projections, joined and as parts, switch off and on (DECODE_LANES_UBENCH=1)" {
    if (std.c.getenv("DECODE_LANES_UBENCH") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var prng = std.Random.DefaultPrng.init(0xDEC1);
    const rnd = prng.random();
    defer xfm.decode_lanes_override = null;
    var tot = [4]f64{ 0, 0, 0, 0 }; // off joined, on joined, off parts, on parts
    var wide_tot = [3]f64{ 0, 0, 0 }; // wide 1 row, wide 3 rows, lanes 3 rows (joined)
    std.debug.print("\n[decode-lanes-ubench] start unit=us_marginal_wall max_copies={d}\n", .{MAX_COPIES});
    for (PROJS) |p| {
        const x0 = try randBf16(rnd, &[_]c_int{ 1, p.k }, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(x0);
        try evalAll(&[_]mlx.mlx_array{x0});
        const jc = copiesFor(p.n, p.k);
        var joined_buf: [MAX_COPIES]Bank = undefined;
        const joined = joined_buf[0..jc];
        for (joined) |*j| j.* = try bank(rnd, p.n, p.k, s);
        var parts_buf: [3][MAX_COPIES]Bank = undefined;
        var parts: [3][]Bank = undefined;
        for (p.parts, 0..) |pn, i| parts[i] = parts_buf[i][0..copiesFor(pn, p.k)];
        for (p.parts, 0..) |pn, i| for (parts[i]) |*j| {
            j.* = try bank(rnd, pn, p.k, s);
        };
        // Each arm is one matmul per unit on its own dependent chain, minus the chain ops' own time; the parts arm sums
        // its parts, each timed alone, so every part finishes before the next unit as in a served forward.
        const chain_us = try marginalUs(&.{}, &[_]c_int{p.k}, x0, s);
        const jb = [_][]const Bank{joined};
        var r: [4]f64 = undefined;
        for ([_]bool{ false, true }, 0..) |on, a| {
            xfm.decode_lanes_override = on;
            r[a] = try marginalUs(&jb, &[_]c_int{p.n}, x0, s) - chain_us;
            if (p.parts.len > 1) {
                var sum: f64 = 0;
                for (p.parts, 0..) |pn, i| {
                    const one = [_][]const Bank{parts[i]};
                    sum += try marginalUs(&one, &[_]c_int{pn}, x0, s) - chain_us;
                }
                r[2 + a] = sum;
            } else r[2 + a] = r[a];
        }
        // Wide rows at 1 row (decode) and at 3 rows (verify), against the lanes at 3 rows, joined shapes only.
        const x3 = try randBf16(rnd, &[_]c_int{ 3, p.k }, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(x3);
        try evalAll(&[_]mlx.mlx_array{x3});
        const chain3_us = try marginalUs(&.{}, &[_]c_int{p.k}, x3, s);
        xfm.decode_lanes_override = true;
        const lanes3 = try marginalUs(&jb, &[_]c_int{p.n}, x3, s) - chain3_us;
        xfm.decode_lanes_override = false;
        wide_mode = true;
        const wide1 = try marginalUs(&jb, &[_]c_int{p.n}, x0, s) - chain_us;
        const wide3 = try marginalUs(&jb, &[_]c_int{p.n}, x3, s) - chain3_us;
        wide_mode = false;
        wide_tot[0] += wide1 * @as(f64, @floatFromInt(p.per_token));
        wide_tot[1] += wide3 * @as(f64, @floatFromInt(p.per_token));
        wide_tot[2] += lanes3 * @as(f64, @floatFromInt(p.per_token));
        std.debug.print("[decode-lanes-ubench] shape={s} chain_us={d:.1} chain3_us={d:.1} wide1_us={d:.1} wide3_us={d:.1} lanes3_us={d:.1}\n", .{ p.name, chain_us, chain3_us, wide1, wide3, lanes3 });
        const cnt: f64 = @floatFromInt(p.per_token);
        for (0..4) |i| tot[i] += r[i] * cnt;
        std.debug.print("[decode-lanes-ubench] t_ms={d} shape={s} n={d} k={d} per_token={d} joined_off_us={d:.1} joined_on_us={d:.1} parts_sum_off_us={d:.1} parts_sum_on_us={d:.1}\n", .{ io_util.nowMs(io), p.name, p.n, p.k, p.per_token, r[0], r[1], r[2], r[3] });
        for (joined) |j| {
            _ = mlx.mlx_array_free(j.w);
            _ = mlx.mlx_array_free(j.sc);
            _ = mlx.mlx_array_free(j.bi);
        }
        for (0..p.parts.len) |i| for (parts[i]) |j| {
            _ = mlx.mlx_array_free(j.w);
            _ = mlx.mlx_array_free(j.sc);
            _ = mlx.mlx_array_free(j.bi);
        };
    }
    std.debug.print("[decode-lanes-ubench] per_token_ms joined_off={d:.3} joined_on={d:.3} parts_sum_off={d:.3} parts_sum_on={d:.3} on_minus_off_joined={d:.3} on_parts_sum_minus_off_joined={d:.3}\n", .{ tot[0] / 1000, tot[1] / 1000, tot[2] / 1000, tot[3] / 1000, (tot[1] - tot[0]) / 1000, (tot[3] - tot[0]) / 1000 });
    std.debug.print("[decode-lanes-ubench] per_token_ms wide1={d:.3} wide1_minus_off={d:.3} wide3={d:.3} lanes3={d:.3} wide3_minus_lanes3={d:.3}\n", .{ wide_tot[0] / 1000, (wide_tot[0] - tot[0]) / 1000, wide_tot[1] / 1000, wide_tot[2] / 1000, (wide_tot[1] - wide_tot[2]) / 1000 });
}
