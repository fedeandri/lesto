//! Test helper: a bit-identity claim for a new kernel, counted over enough output elements to mean something.
//!
//! A kernel whose float32 sum order differs from the reference's usually rounds to the same bf16 value: in the lab's row
//! 175dri count, the verify router's split-K tile differed from MLX's `qmv_wide` in 273 of 1,382,400 bf16 outputs over 400
//! random calls at each of 2 to 7 rows, about one in 5,000, so a bit-identity test over 12 calls (about 5,000 outputs) passed
//! while served replies changed in 23 of 150 turns. A unit test that claims "bit for bit" therefore folds every call into a
//! `Bf16Tally` and calls `expectIdentical`, which also refuses a tally under `MIN_ELEMENTS`. The floor means something only
//! when each call gets fresh random inputs, and the miss estimate assumes outputs differ independently: at one differing
//! output in 5,000, a million independent outputs miss such a kernel with probability about e^-200. Differences that cluster
//! in a few calls raise that probability (row 175dri's ran 1.04 to 1.10 differing outputs a differing call; independence
//! itself was not measured), and one call repeated many times is still one chance.
const std = @import("std");
const mlx = @import("mlx.zig");

/// The smallest number of output elements a bit-identity claim may rest on.
pub const MIN_ELEMENTS: u64 = 1_000_000;
/// The largest call `add` takes: its per-call count is an int32 reduction.
pub const MAX_CALL_ELEMENTS: usize = std.math.maxInt(i32);

pub const Bf16Tally = struct {
    calls: u64 = 0,
    calls_differing: u64 = 0,
    elements: u64 = 0,
    elements_differing: u64 = 0,

    /// Compares `got` with `ref` as 16-bit patterns (a -0 against a +0 counts, as does any NaN payload) and adds the call.
    /// Both must be bf16 or f16 arrays of one shape (dimension by dimension, so nothing broadcasts); anything else is an
    /// error, never a pass.
    pub fn add(self: *Bf16Tally, got: mlx.mlx_array, ref: mlx.mlx_array, s: mlx.mlx_stream) !void {
        const dg = mlx.mlx_array_dtype(got);
        const dr = mlx.mlx_array_dtype(ref);
        if (dg != dr or (dg != .bfloat16 and dg != .float16)) return error.BitIdentityDtype;
        const gsh = mlx.getShape(got);
        const rsh = mlx.getShape(ref);
        if (gsh.len != rsh.len) return error.BitIdentityShape;
        for (gsh, rsh) |a, b| if (a != b) return error.BitIdentityShape;
        const n = mlx.mlx_array_size(got);
        if (n == 0) return error.BitIdentityShape;
        try checkCallSize(n);
        var vg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vg);
        var vr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vr);
        try mlx.check(mlx.mlx_view(&vg, got, .uint16, s));
        try mlx.check(mlx.mlx_view(&vr, ref, .uint16, s));
        var gi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gi);
        var ri = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ri);
        try mlx.check(mlx.mlx_astype(&gi, vg, .int32, s));
        try mlx.check(mlx.mlx_astype(&ri, vr, .int32, s));
        var d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d);
        try mlx.check(mlx.mlx_subtract(&d, gi, ri, s));
        var ad = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ad);
        try mlx.check(mlx.mlx_abs(&ad, d, s));
        const zero = mlx.mlx_array_new_int(0);
        defer _ = mlx.mlx_array_free(zero);
        var gt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt);
        try mlx.check(mlx.mlx_greater(&gt, ad, zero, s));
        var cnt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cnt);
        try mlx.check(mlx.mlx_sum(&cnt, gt, false, s));
        var cnt32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cnt32);
        try mlx.check(mlx.mlx_astype(&cnt32, cnt, .int32, s));
        try mlx.check(mlx.mlx_array_eval(cnt32));
        var k: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&k, cnt32));
        try checkCount(k, n);
        self.calls += 1;
        self.elements += n;
        if (k > 0) {
            self.calls_differing += 1;
            self.elements_differing += @intCast(k);
        }
    }

    /// Prints the tally under `label`, then fails unless no element differed and at least `MIN_ELEMENTS` were compared.
    pub fn expectIdentical(self: Bf16Tally, label: []const u8) !void {
        std.debug.print("[bit-identity] {s}: {d} of {d} calls differ, {d} of {d} elements\n", .{ label, self.calls_differing, self.calls, self.elements_differing, self.elements });
        if (self.elements_differing != 0 or self.calls_differing != 0) return error.BitIdentityDiffers;
        if (self.elements < MIN_ELEMENTS) return error.BitIdentityTooFewElements;
    }
};

/// A call whose element count the int32 reduction in `add` cannot count is refused.
fn checkCallSize(n: usize) !void {
    if (n > MAX_CALL_ELEMENTS) return error.BitIdentityCallTooLarge;
}

/// The reduction's count must lie in 0..n; anything else means it wrapped or failed.
fn checkCount(k: i32, n: usize) !void {
    if (k < 0 or @as(u64, @intCast(k)) > n) return error.BitIdentityBadCount;
}

const testing = std.testing;

test "bit identity: the floor is a million, a call over int32's range is refused, and a count outside 0..n is an error" {
    try testing.expectEqual(@as(u64, 1_000_000), MIN_ELEMENTS);
    try checkCallSize(2_147_483_647);
    try testing.expectError(error.BitIdentityCallTooLarge, checkCallSize(2_147_483_648));
    try checkCount(0, 10);
    try checkCount(10, 10);
    try testing.expectError(error.BitIdentityBadCount, checkCount(-1, 10));
    try testing.expectError(error.BitIdentityBadCount, checkCount(11, 10));
}

fn arrayFrom(vals: []const f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = [_]c_int{@intCast(vals.len)};
    const a = mlx.mlx_array_new_data(vals.ptr, &shape, 1, .float32);
    defer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&b, a, dt, s));
    try mlx.check(mlx.mlx_array_eval(b));
    return b;
}

test "bit identity: the floor sits exactly at a million elements, and a difference fails whatever the count" {
    try testing.expectError(error.BitIdentityTooFewElements, (Bf16Tally{ .calls = 1, .elements = MIN_ELEMENTS - 1 }).expectIdentical("one under the floor"));
    try (Bf16Tally{ .calls = 1, .elements = MIN_ELEMENTS }).expectIdentical("at the floor");
    try testing.expectError(error.BitIdentityDiffers, (Bf16Tally{ .calls = 2, .calls_differing = 1, .elements = 4 * MIN_ELEMENTS, .elements_differing = 1 }).expectIdentical("one element differs"));
    try testing.expectError(error.BitIdentityDiffers, (Bf16Tally{ .calls = 1, .calls_differing = 1, .elements = 10, .elements_differing = 1 }).expectIdentical("few and different"));
}

test "bit identity: identical arrays pass once the tally reaches the floor, in bf16 and in f16" {
    const s = mlx.gpuStream();
    var buf: [4096]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xB17);
    for (&buf) |*v| v.* = (prng.random().float(f32) - 0.5) * 8.0;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const a = try arrayFrom(&buf, dt, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try arrayFrom(&buf, dt, s);
        defer _ = mlx.mlx_array_free(b);
        var t = Bf16Tally{};
        for (0..(MIN_ELEMENTS / buf.len) + 1) |_| try t.add(a, b, s);
        try t.expectIdentical("identical arrays");
        try testing.expectEqual(@as(u64, (MIN_ELEMENTS / buf.len + 1) * buf.len), t.elements);
        try testing.expectEqual(@as(u64, 0), t.elements_differing);
    }
}

test "bit identity: each call's differences add up, a signed zero counts, and a later identical call erases nothing" {
    const s = mlx.gpuStream();
    var buf: [4096]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 97)) * 0.25;
    const a = try arrayFrom(&buf, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a);
    buf[1234] += 0.5;
    buf[0] = -0.0; // buf[0] was +0: a sign flip alone
    const b = try arrayFrom(&buf, .bfloat16, s);
    defer _ = mlx.mlx_array_free(b);
    var t = Bf16Tally{};
    try t.add(a, b, s); // 2 differ
    try t.add(a, a, s); // 0 differ
    try t.add(a, b, s); // 2 differ
    try testing.expectEqual(@as(u64, 3), t.calls);
    try testing.expectEqual(@as(u64, 2), t.calls_differing);
    try testing.expectEqual(@as(u64, 4), t.elements_differing);
    try testing.expectEqual(@as(u64, 3 * buf.len), t.elements);
    try testing.expectError(error.BitIdentityDiffers, t.expectIdentical("two calls differ"));
}

test "bit identity: other dtypes, mismatched shapes and broadcastable shapes are errors" {
    const s = mlx.gpuStream();
    const v = [_]f32{ 1, 2, 3, 4 };
    const a = try arrayFrom(&v, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a);
    const short = try arrayFrom(v[0..2], .bfloat16, s);
    defer _ = mlx.mlx_array_free(short);
    const f32a = try arrayFrom(&v, .float32, s);
    defer _ = mlx.mlx_array_free(f32a);
    const f32b = try arrayFrom(&v, .float32, s);
    defer _ = mlx.mlx_array_free(f32b);
    const h = try arrayFrom(&v, .float16, s);
    defer _ = mlx.mlx_array_free(h);
    var col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(col);
    try mlx.check(mlx.mlx_reshape(&col, a, &[_]c_int{ 4, 1 }, 2, s));
    var t = Bf16Tally{};
    try testing.expectError(error.BitIdentityShape, t.add(a, short, s));
    try testing.expectError(error.BitIdentityShape, t.add(col, a, s)); // [4, 1] against [4]: same count, would broadcast
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_reshape(&row, a, &[_]c_int{ 1, 4 }, 2, s));
    try testing.expectError(error.BitIdentityShape, t.add(col, row, s)); // [4, 1] against [1, 4]: same rank and count
    try testing.expectError(error.BitIdentityDtype, t.add(f32a, f32b, s)); // equal but not bf16 or f16
    try testing.expectError(error.BitIdentityDtype, t.add(a, h, s));
    try testing.expectEqual(@as(u64, 0), t.calls);
}
