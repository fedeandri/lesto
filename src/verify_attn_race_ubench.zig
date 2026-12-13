//! The verify attention pass 1 race (`verify_attn_race.zig`): its identity test and its timing ubench. Both turn the test
//! switch `verify_attn_rows.race_override` on only around the race arm's calls, and off again before they return.
//!
//!   - identity (filter `vasrace identity`): for 2 and 3 rows, on the global layer shape (head dim 512, 16 q heads over 2
//!     KV heads) and the sliding one (head dim 256, 16 over 8, window 1,024), at last-row contexts 1,000, 1,023 to 1,028,
//!     4,096, 8,191 to 8,196 and 16,384 keys, fresh random inputs each call: the race hook's pass 1 against the current
//!     kernel (partials, sums and maxs of every block a row defines), and the whole verify attention through
//!     `verify_attn_rows.sdpa` with the switch on against it off, each folded into a Bf16Tally that needs a million
//!     elements per shape. Sliding rows inside the window take the one-pass kernel and global rows under 1,024 keys decline
//!     to the per-row path: neither reaches pass 1, and both are counted, not compared.
//!       zig build test -Doptimize=ReleaseFast -Dtest-filter="vasrace identity" --summary all
//!   - timing ubench (filter `vasrace ubench`, VASRACE_UBENCH=1, else skipped): 3 rows, global and sliding, at last-row
//!     contexts 1,027 and 8,192; arms `cur` (the current pass 1) and `race` (the hook), forms `p1` (pass 1 alone) and `p12`
//!     (pass 1 then pass 2); dependent chains (each unit's q waits on every output of the one before) over KV copies that
//!     total at least 64 MB; arms interleaved within each round, their order flipped every round; every record timestamped
//!     (t0_ms, t1_ms) so the lab's reader classifies each window's GPU clock state from the clock samples taken beside it.
//!     VASRACE_ROUNDS sets the rounds (1 to 64, default 9).
//!       VASRACE_UBENCH=1 zig build test -Doptimize=ReleaseFast -Dtest-filter="vasrace ubench" --summary all
const std = @import("std");
const mlx = @import("mlx.zig");
const xfm = @import("transformer.zig");
const vr = @import("verify_attn_rows.zig");
const bit_identity = @import("bit_identity.zig");
const io_util = @import("io_util.zig");

const HQ: c_int = 16;
const W: c_int = 1024; // the sliding window

const Shape = struct {
    name: []const u8,
    hd: c_int,
    hk: c_int,
    window: c_int,
    rows: c_int,

    fn kl(self: Shape, abs_last: c_int) c_int {
        // a sliding layer's view holds window + rows - 1 keys once past the window, as the served cache hands it over
        return if (self.window > 0) @min(abs_last, self.window + self.rows - 1) else abs_last;
    }
    fn masked(self: Shape, abs_last: c_int) bool {
        return self.window > 0 and abs_last > self.window;
    }
};

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const lo = mlx.mlx_array_new_float(-scale);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, shape.ptr, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, u, .bfloat16, s));
    return out;
}

/// A [1, hk, kl, hd] strided view into a wider cache buffer, as the live KV cache hands it to attention.
fn kvView(rnd: std.Random, hk: c_int, kl: c_int, hd: c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const buf = try randBf16(rnd, &[_]c_int{ 1, hk, kl + 37, hd }, scale, s);
    defer _ = mlx.mlx_array_free(buf);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, buf, &.{ 0, 0, 5, 0 }, 4, &.{ 1, hk, kl + 5, hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    return out;
}

/// q [1, HQ, rows, hd], contiguous or a transposed view of [1, rows, HQ, hd] (the served layout).
fn qArray(rnd: std.Random, rows: c_int, hd: c_int, transposed: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    if (!transposed) return randBf16(rnd, &[_]c_int{ 1, HQ, rows, hd }, 1.0, s);
    const b = try randBf16(rnd, &[_]c_int{ 1, rows, HQ, hd }, 1.0, s);
    defer _ = mlx.mlx_array_free(b);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, b, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    return out;
}

/// Decode's all-zero sliding mask [1, 1, 1, window]: contiguous or a stride-0 broadcast.
fn zeroMask(window: c_int, contiguous: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    const zf = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zf);
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, zf, .bfloat16, s));
    var b = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_broadcast_to(&b, zero, &[_]c_int{ 1, 1, 1, window }, 4, s));
    if (!contiguous) return b;
    defer _ = mlx.mlx_array_free(b);
    var c = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&c, b, false, s));
    return c;
}

/// Whether the GPU is MLX's `s` class (M4 Pro, M3 Pro), the only class `verify_attn_rows.plan` accepts. A failed lookup is
/// an error, never a skip.
fn gpuClassS() !bool {
    var buf: [128]u8 = undefined;
    const arch = xfm.gpuArchitecture(&buf) orelse return error.TestArchitectureLookupFailed;
    if (arch.len == 0) return error.TestArchitectureLookupFailed;
    return arch[arch.len - 1] == 's';
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// Row r's defined blocks of a pass 1 output ([hq, rows, max_blocks, d] with `d` > 0, or [hq, rows, max_blocks]), made
/// contiguous; a float32 array is then viewed as bf16 halves, so the tally compares its 32-bit patterns exactly.
fn rowBlocks(a: mlx.mlx_array, r: c_int, blocks: c_int, hq: c_int, d: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sl);
    if (d > 0) {
        try mlx.check(mlx.mlx_slice(&sl, a, &.{ 0, r, 0, 0 }, 4, &.{ hq, r + 1, blocks, d }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    } else {
        try mlx.check(mlx.mlx_slice(&sl, a, &.{ 0, r, 0 }, 3, &.{ hq, r + 1, blocks }, 3, &.{ 1, 1, 1 }, 3, s));
    }
    var c = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&c, sl, false, s));
    if (mlx.mlx_array_dtype(c) == .bfloat16) return c;
    defer _ = mlx.mlx_array_free(c);
    var v = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_view(&v, c, .bfloat16, s));
    return v;
}

/// Folds every defined block of `got` against `ref` (partials into `parts`, sums and maxs into `stats`).
fn tallyPass1(got: *const vr.Pass1Out, ref: *const vr.Pass1Out, in: *const vr.Pass1In, parts: *bit_identity.Bf16Tally, stats: *bit_identity.Bf16Tally, s: mlx.mlx_stream) !void {
    var r: c_int = 0;
    while (r < in.rows) : (r += 1) {
        const blocks = in.tab[@intCast(r * 4 + 2)];
        const pairs = [_][2]mlx.mlx_array{ .{ got.partials, ref.partials }, .{ got.sums, ref.sums }, .{ got.maxs, ref.maxs } };
        for (pairs, 0..) |pr, i| {
            const d: c_int = if (i == 0) in.d else 0;
            const g = try rowBlocks(pr[0], r, blocks, in.hq, d, s);
            defer _ = mlx.mlx_array_free(g);
            const f = try rowBlocks(pr[1], r, blocks, in.hq, d, s);
            defer _ = mlx.mlx_array_free(f);
            try (if (i == 0) parts else stats).add(g, f, s);
        }
    }
}

const SHAPES = [_]Shape{
    .{ .name = "global_r2", .hd = 512, .hk = 2, .window = 0, .rows = 2 },
    .{ .name = "global_r3", .hd = 512, .hk = 2, .window = 0, .rows = 3 },
    .{ .name = "sliding_r2", .hd = 256, .hk = 8, .window = W, .rows = 2 },
    .{ .name = "sliding_r3", .hd = 256, .hk = 8, .window = W, .rows = 3 },
};
/// The last row's key count: under, at and past 1,024 (the window, MLX's two-pass threshold and the head-dim-512 floor),
/// 4,096, around 8,192 (where a global row's block count goes from 128 to 256) and 16,384.
const CONTEXTS = [_]c_int{ 1000, 1023, 1024, 1025, 1026, 1027, 1028, 4096, 8191, 8192, 8193, 8194, 8195, 8196, 16384 };
const MAX_ROUNDS = 64;

test "vasrace identity: the race hook's pass 1 and the verify attention it feeds equal the current kernel's bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (!try gpuClassS()) return error.SkipZigTest;
    // MLX's routing switches make the fused path decline every block: nothing would reach the hook
    if (std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null) return error.TestRoutingSwitchSet;
    const s = mlx.gpuStream();
    defer vr.race_override = false;
    var prng = std.Random.DefaultPrng.init(0x7A5_ACE);
    const rnd = prng.random();
    var taken_all: u64 = 0;
    for (SHAPES) |sh| {
        var outs = bit_identity.Bf16Tally{};
        var parts = bit_identity.Bf16Tally{};
        var stats = bit_identity.Bf16Tally{};
        var n_two: u64 = 0;
        var n_one: u64 = 0;
        var n_decl: u64 = 0;
        const taken0 = vr.race_taken;
        const declined0 = vr.race_declined;
        var round: usize = 0;
        while (round < 2 or outs.elements < bit_identity.MIN_ELEMENTS + bit_identity.MIN_ELEMENTS / 10) : (round += 1) {
            if (round >= MAX_ROUNDS) return error.TestTooFewTwoPassCalls;
            for (CONTEXTS, 0..) |abs_last, ci| {
                const rep = round + ci;
                const kl = sh.kl(abs_last);
                const q = try qArray(rnd, sh.rows, sh.hd, rep % 2 == 1, s);
                defer _ = mlx.mlx_array_free(q);
                const k = try kvView(rnd, sh.hk, kl, sh.hd, if ((rep / 4) % 2 == 0) 0.05 else 0.2, s);
                defer _ = mlx.mlx_array_free(k);
                const v = try kvView(rnd, sh.hk, kl, sh.hd, 1.0, s);
                defer _ = mlx.mlx_array_free(v);
                var zm = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(zm);
                if (sh.masked(abs_last)) {
                    _ = mlx.mlx_array_free(zm);
                    zm = try zeroMask(sh.window, rep % 3 != 2, s);
                }
                // the served call passes Gemma 4's scale 1.0; 0.0625 covers a scale that changes the products
                const scale: f32 = if ((rep / 2) % 2 == 0) 1.0 else 0.0625;
                const p = vr.plan(s, q, k, v, abs_last, sh.window, zm, &xfm.gpuArchitecture) orelse {
                    n_decl += 1;
                    continue;
                };
                if (p.route == .one_pass) {
                    n_one += 1;
                    continue;
                }
                n_two += 1;
                // pass 1 alone: the hook against the current kernel, on the same inputs
                const b = vr.Bound.init(&p, scale);
                defer b.deinit();
                const in = vr.pass1In(s, q, k, v, scale, zm, &p, &b);
                var ref = vr.Pass1Out.init();
                defer ref.deinit();
                vr.race_override = false;
                try vr.runPass1(&in, &ref);
                var got = vr.Pass1Out.init();
                defer got.deinit();
                vr.race_override = true;
                try vr.runPass1(&in, &got);
                vr.race_override = false;
                try tallyPass1(&got, &ref, &in, &parts, &stats, s);
                // the whole verify attention through the served entry, switch on against off
                const want = (try vr.sdpa(s, q, k, v, scale, abs_last, sh.window, zm, &xfm.gpuArchitecture, null)) orelse return error.TestUnexpectedDecline;
                defer _ = mlx.mlx_array_free(want);
                vr.race_override = true;
                const have = (try vr.sdpa(s, q, k, v, scale, abs_last, sh.window, zm, &xfm.gpuArchitecture, null)) orelse return error.TestUnexpectedDecline;
                vr.race_override = false;
                defer _ = mlx.mlx_array_free(have);
                try outs.add(have, want, s);
            }
        }
        const taken = vr.race_taken - taken0;
        const declined = vr.race_declined - declined0;
        taken_all += taken;
        std.debug.print("[vasrace] identity shape={s} rounds={d} two_pass_calls={d} one_pass_calls={d} declined_to_per_row={d} hook_taken={d} hook_declined={d}\n", .{ sh.name, round, n_two, n_one, n_decl, taken, declined });
        // every two-pass call offered the hook twice (pass 1 alone, then through sdpa)
        if (taken + declined != 2 * n_two) return error.TestHookCallsMismatch;
        var label_buf: [96]u8 = undefined;
        try outs.expectIdentical(try std.fmt.bufPrint(&label_buf, "vasrace {s} verify attention output", .{sh.name}));
        try parts.expectIdentical(try std.fmt.bufPrint(&label_buf, "vasrace {s} pass 1 partials", .{sh.name}));
        try stats.expectIdentical(try std.fmt.bufPrint(&label_buf, "vasrace {s} pass 1 sums and maxs (32-bit patterns)", .{sh.name}));
    }
    // a hook that declines every call compares the current kernel with itself
    if (taken_all == 0) return error.TestRaceHookTookNoCall;
}

// ------------------------------------------------------------------------------------------------- timing ubench

const UB_ROWS: c_int = 3;
const UB = [_]struct { name: []const u8, shape: Shape, abs_last: c_int }{
    .{ .name = "global_1k", .shape = .{ .name = "global", .hd = 512, .hk = 2, .window = 0, .rows = UB_ROWS }, .abs_last = 1027 },
    .{ .name = "global_8k", .shape = .{ .name = "global", .hd = 512, .hk = 2, .window = 0, .rows = UB_ROWS }, .abs_last = 8192 },
    .{ .name = "sliding_1k", .shape = .{ .name = "sliding", .hd = 256, .hk = 8, .window = W, .rows = UB_ROWS }, .abs_last = 1027 },
    .{ .name = "sliding_8k", .shape = .{ .name = "sliding", .hd = 256, .hk = 8, .window = W, .rows = UB_ROWS }, .abs_last = 8192 },
};
const MAX_COPIES = 48;
const WARM = 2;
const BATCHES = 9;
const CALLS_SMALL = 8;
const CALLS_LARGE = 40;
/// Units one marginalUs call builds.
const UNITS_PER_MARGINAL: u64 = (WARM + BATCHES) * (CALLS_SMALL + CALLS_LARGE);

const Form = enum { p1, p12 };
const ArmT = enum { cur, race };

/// KV copies cycled per shape so they total at least 64 MB, past the M4 Pro's caches.
fn copiesFor(sh: Shape, kl: c_int) usize {
    const bytes: f64 = @as(f64, @floatFromInt(sh.hk)) * @as(f64, @floatFromInt(kl + 37)) * @as(f64, @floatFromInt(sh.hd)) * 2.0 * 2.0;
    return std.math.clamp(@as(usize, @intFromFloat(@ceil(64e6 / bytes))), 2, MAX_COPIES);
}

const Bench = struct {
    q0: mlx.mlx_array,
    ks: []mlx.mlx_array,
    vs: []mlx.mlx_array,
    mask: mlx.mlx_array,
    plan: vr.Plan,
    bound: vr.Bound,
};

/// The next copy: one rotation over every batch, so a short batch does not keep the first copies warm.
var rot: usize = 0;

/// The first element of `a` (any rank), as bf16.
fn firstElem(a: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    const start: [4]c_int = .{ 0, 0, 0, 0 };
    const stop: [4]c_int = .{ 1, 1, 1, 1 };
    const step: [4]c_int = .{ 1, 1, 1, 1 };
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_slice(&e, a, &start, sh.len, &stop, sh.len, &step, sh.len, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, e, .bfloat16, s));
    return out;
}

/// q0 + 0 * (sum of each output's first element): the next unit waits on every output of this one.
fn chainNext(q0: mlx.mlx_array, outs: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var acc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(acc);
    for (outs, 0..) |y, i| {
        const e = try firstElem(y, s);
        defer _ = mlx.mlx_array_free(e);
        if (i == 0) try mlx.check(mlx.mlx_array_set(&acc, e)) else {
            var sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, acc, e, s));
            try mlx.check(mlx.mlx_array_set(&acc, sum));
        }
    }
    const zf = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zf);
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, zf, .bfloat16, s));
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_multiply(&z, acc, zero, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&out, q0, z, s));
    return out;
}

/// Wall ns of one batch of `calls` dependent units (`arm` null: the chain ops alone). Only the chain's end is evaluated.
fn batch(b: *const Bench, arm: ?ArmT, form: Form, calls: usize, s: mlx.mlx_stream) !u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = io_util.Stopwatch.init(io);
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&x, b.q0));
    defer _ = mlx.mlx_array_free(x);
    for (0..calls) |_| {
        const c = rot;
        rot +%= 1;
        const a = arm orelse {
            const nx = try chainNext(b.q0, &[_]mlx.mlx_array{x}, s);
            _ = mlx.mlx_array_free(x);
            x = nx;
            continue;
        };
        const in = vr.pass1In(s, x, b.ks[c % b.ks.len], b.vs[c % b.vs.len], 1.0, b.mask, &b.plan, &b.bound);
        var parts = vr.Pass1Out.init();
        defer parts.deinit();
        vr.race_override = a == .race;
        defer vr.race_override = false;
        try vr.runPass1(&in, &parts);
        const nx = switch (form) {
            .p1 => try chainNext(b.q0, &[_]mlx.mlx_array{ parts.partials, parts.sums, parts.maxs }, s),
            .p12 => blk: {
                const o = try vr.runPass2(&in, &parts);
                defer _ = mlx.mlx_array_free(o);
                break :blk try chainNext(b.q0, &[_]mlx.mlx_array{o}, s);
            },
        };
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    try evalAll(&[_]mlx.mlx_array{x});
    return sw.read();
}

fn median(b: *const Bench, arm: ?ArmT, form: Form, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [BATCHES]u64 = undefined;
    for (0..WARM + BATCHES) |i| {
        const v = try batch(b, arm, form, calls, s);
        if (i >= WARM) t[i - WARM] = v;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[BATCHES / 2]);
}

/// Marginal us per unit: the slope between CALLS_SMALL and CALLS_LARGE units, which cancels the fixed eval cost.
fn marginalUs(b: *const Bench, arm: ?ArmT, form: Form, s: mlx.mlx_stream) !f64 {
    const small = try median(b, arm, form, CALLS_SMALL, s);
    const large = try median(b, arm, form, CALLS_LARGE, s);
    return (large - small) / @as(f64, CALLS_LARGE - CALLS_SMALL) / 1000.0;
}

fn roundsFromEnv() usize {
    if (std.c.getenv("VASRACE_ROUNDS")) |p| {
        const v = std.fmt.parseInt(usize, std.mem.span(p), 10) catch 0;
        if (v >= 1 and v <= 64) return v;
    }
    return 9;
}

// Records: `[vasrace] chain round= shape= t0_ms= t1_ms= us=` (the chain ops alone), then one a measured arm,
// `[vasrace] rec round= shape= arm= form= t0_ms= t1_ms= us= hook_taken= hook_declined= ok=` (us: the marginal wall us of
// one unit, the chain ops subtracted). ok is false when the cur arm reached the hook or the race arm's hook calls do not
// add up to its units; a race arm with hook_declined above 0 timed the current kernel on those calls. The reader classifies
// each (round, shape) window by the GPU clock state and takes paired per-round differences, race against cur, in one state.
test "vasrace ubench: verify attention pass 1 at 3 rows, the current kernel against the race hook (VASRACE_UBENCH=1)" {
    const gate = std.c.getenv("VASRACE_UBENCH") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(gate), "1")) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (!try gpuClassS()) return error.SkipZigTest;
    if (std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null) return error.TestRoutingSwitchSet;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    defer vr.race_override = false;
    var prng = std.Random.DefaultPrng.init(0x7A5_BE4C);
    const rnd = prng.random();
    const rounds = roundsFromEnv();

    var kbuf: [UB.len][MAX_COPIES]mlx.mlx_array = undefined;
    var vbuf: [UB.len][MAX_COPIES]mlx.mlx_array = undefined;
    var benches: [UB.len]Bench = undefined;
    var built: usize = 0;
    defer for (benches[0..built]) |b| {
        _ = mlx.mlx_array_free(b.q0);
        for (b.ks) |a| _ = mlx.mlx_array_free(a);
        for (b.vs) |a| _ = mlx.mlx_array_free(a);
        if (b.mask.ctx != null) _ = mlx.mlx_array_free(b.mask);
        b.bound.deinit();
    };
    for (UB, 0..) |u, i| {
        const sh = u.shape;
        const kl = sh.kl(u.abs_last);
        const n = copiesFor(sh, kl);
        for (0..n) |c| {
            kbuf[i][c] = try kvView(rnd, sh.hk, kl, sh.hd, 0.05, s);
            vbuf[i][c] = try kvView(rnd, sh.hk, kl, sh.hd, 1.0, s);
        }
        try evalAll(kbuf[i][0..n]);
        try evalAll(vbuf[i][0..n]);
        const q0 = try qArray(rnd, sh.rows, sh.hd, true, s);
        // no mask: a null array, which plan never reads for an unmasked row (as the served call passes it)
        const mask = if (sh.masked(u.abs_last)) try zeroMask(sh.window, true, s) else mlx.mlx_array{ .ctx = null };
        if (mask.ctx != null) try evalAll(&[_]mlx.mlx_array{mask});
        try evalAll(&[_]mlx.mlx_array{q0});
        const p = vr.plan(s, q0, kbuf[i][0], vbuf[i][0], u.abs_last, sh.window, mask, &xfm.gpuArchitecture) orelse return error.TestUnexpectedDecline;
        if (p.route != .two_pass) return error.TestUnexpectedRoute;
        benches[i] = .{ .q0 = q0, .ks = kbuf[i][0..n], .vs = vbuf[i][0..n], .mask = mask, .plan = p, .bound = vr.Bound.init(&p, 1.0) };
        built += 1;
        std.debug.print("[vasrace] shape {s} abs_last={d} kl={d} copies={d} max_blocks={d} masked={}\n", .{ u.name, u.abs_last, kl, n, p.max_blocks, p.any_mask });
    }
    std.debug.print("\n[vasrace] start rounds={d} shapes={d} unit=us_marginal_wall\n", .{ rounds, UB.len });
    var failed: usize = 0;
    var race_declined_total: u64 = 0;
    for (0..rounds) |round| {
        for (UB, 0..) |u, i| {
            const b = &benches[i];
            const c0 = io_util.nowMs(io);
            const chain = try marginalUs(b, null, .p1, s);
            const c1 = io_util.nowMs(io);
            std.debug.print("[vasrace] chain round={d} shape={s} t0_ms={d} t1_ms={d} us={d:.3}\n", .{ round, u.name, c0, c1, chain });
            const order = if (round % 2 == 0) [_]ArmT{ .cur, .race } else [_]ArmT{ .race, .cur };
            for ([_]Form{ .p1, .p12 }) |form| for (order) |a| {
                const tk0 = vr.race_taken;
                const dc0 = vr.race_declined;
                const t0 = io_util.nowMs(io);
                const us = try marginalUs(b, a, form, s) - chain;
                const t1 = io_util.nowMs(io);
                const tk = vr.race_taken - tk0;
                const dc = vr.race_declined - dc0;
                const ok = switch (a) {
                    .cur => tk == 0 and dc == 0,
                    .race => tk + dc == UNITS_PER_MARGINAL,
                };
                if (!ok) failed += 1;
                if (a == .race) race_declined_total += dc;
                std.debug.print("[vasrace] rec round={d} shape={s} arm={s} form={s} t0_ms={d} t1_ms={d} us={d:.3} hook_taken={d} hook_declined={d} ok={}\n", .{ round, u.name, @tagName(a), @tagName(form), t0, t1, us, tk, dc, ok });
            };
        }
    }
    std.debug.print("[vasrace] done rounds={d} checks_failed={d} race_declined_total={d}\n", .{ rounds, failed, race_declined_total });
    try std.testing.expectEqual(@as(usize, 0), failed);
}
