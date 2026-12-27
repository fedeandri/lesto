//! Lab row lrx1: the drafter's 2- and 3-row verify projections on MLX's row-exact multi-row qmv kernels at 1, 2 and 4
//! results per simdgroup (rps), against one-row decode with the decode lanes off (C0's projections).
//!
//! The decode lanes make one-row decode match the verify by moving decode onto the verify's split-K tile, which changes
//! decode's rounding (lab rows lanes9f and wtc9). The other way round keeps decode on MLX's qmv and qmv_fast and gives the
//! verify a kernel whose every row runs qmv's own per-output reduction (lane blocks in K order, qdot, one simd_sum):
//! `qmv_rows` / `qmv_fast_rows` (lib/mlx-src kernels/quantized.h), with rps setting only how many output columns a
//! simdgroup owns. This file holds
//!   - the identity test: each row of a 2- and 3-row call at every rps equals one-row decode bit for bit, folded into a
//!     Bf16Tally per shape and rps (at least a million outputs each, lesson 52 of the lab), with the dispatch counter
//!     proving the multi-row kernel at that rps ran on every call;
//!   - lab row lrx2: rps 2's load-once variant (in the full lane blocks, each weight halfword loaded and unpacked once
//!     for all rows; the plain path's last block keeps qdot_safe per row), at group size 64 only, in the identity test
//!     (with the plain or fast kernel checked against the path one-row qmv takes) and as the ubench's rx3_lo arm;
//!   - the timing ubench (QMV_ROWS_RPS_UBENCH=1): dependent chains on the served shapes, arms interleaved in rounds,
//!     each record timestamped so the lab's reader can classify the GPU clock state of each round:
//!       QMV_ROWS_RPS_UBENCH=1 zig build test -Doptimize=ReleaseFast -Dtest-filter="qmv rows rps ubench"

const std = @import("std");
const mlx = @import("mlx.zig");
const xfm = @import("transformer.zig");
const bit_identity = @import("bit_identity.zig");
const io_util = @import("io_util.zig");

const GS: u32 = 64;

/// A served projection: out N, in K, and calls a forward (Gemma 4 26B-A4B, 25 sliding and 5 global layers).
const Proj = struct { name: []const u8, n: c_int, k: c_int, calls: u32 };

/// The verify's shapes with the decode lanes on (C9): joined Q|K|V, global Q|K and shared gate|up, plus O and down.
/// PARTS[i] holds, for JOINED[i] (paired by position: keep both tables in the same order), the separate shapes a lanes-off
/// verify runs today.
const JOINED = [_]Proj{
    .{ .name = "sl_qkv", .n = 8192, .k = 2816, .calls = 25 },
    .{ .name = "sl_o", .n = 2816, .k = 4096, .calls = 25 },
    .{ .name = "gl_qk", .n = 9216, .k = 2816, .calls = 5 },
    .{ .name = "gl_o", .n = 2816, .k = 8192, .calls = 5 },
    .{ .name = "sh_gu", .n = 4224, .k = 2816, .calls = 30 },
    .{ .name = "sh_down", .n = 2816, .k = 2112, .calls = 30 },
};
/// The separate shapes of each JOINED entry, in calls of that entry (sl_qkv: q 4096, k 2048, v 2048).
const PARTS = [_][]const c_int{
    &.{ 4096, 2048, 2048 },
    &.{2816},
    &.{ 8192, 1024 },
    &.{2816},
    &.{ 2112, 2112 },
    &.{2816},
};

/// Every distinct (N, K) a verify serves, lanes on or off: the identity test's shapes.
const IDENT = [_]struct { n: c_int, k: c_int }{
    .{ .n = 8192, .k = 2816 }, .{ .n = 4096, .k = 2816 }, .{ .n = 2048, .k = 2816 }, .{ .n = 1024, .k = 2816 },
    .{ .n = 9216, .k = 2816 }, .{ .n = 4224, .k = 2816 }, .{ .n = 2112, .k = 2816 }, .{ .n = 2816, .k = 4096 },
    .{ .n = 2816, .k = 8192 }, .{ .n = 2816, .k = 2112 },
};
/// The multi-row arms the identity test checks: rps 1, 2 and 4, and rps 2's load-once variant (lab row lrx2).
const ROWS_ARMS = [_]Arm{ .rx3_r1, .rx3_r2, .rx3_r4, .rx3_lo, .rx3_inl, .rx3_tail, .rx3_lo4, .rx3_lo4t };

const Bank = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };

fn freeBank(b: Bank) void {
    _ = mlx.mlx_array_free(b.w);
    _ = mlx.mlx_array_free(b.sc);
    _ = mlx.mlx_array_free(b.bi);
}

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

/// A random 4-bit affine weight [n, k] with bf16 scales and biases at group size 64.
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
    try evalAll(&[_]mlx.mlx_array{ w, sc, bi });
    return .{ .w = w, .sc = sc, .bi = bi };
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (outs) |o| try mlx.check(mlx.mlx_vector_array_append_value(vec, o));
    try mlx.check(mlx.mlx_eval(vec));
}

/// How a projection runs. Every arm keeps the row-exact verify switches on, as the drafter serves them.
const Arm = enum {
    /// One-row decode, lanes off: MLX's qmv or qmv_fast (C0's projection).
    one1,
    /// One-row decode on the decode lanes' split-K tile (C9's decode).
    lanes1,
    /// The 3-row verify on the split-K tile (C9's verify).
    lanes3,
    /// The 3-row verify, lanes off, one qmv threadgroup grid row per input row (C9 with LESTO_DECODE_LANES=0 today).
    grid3,
    /// The 3-row verify, lanes off, on the multi-row qmv kernel at 4, 2 or 1 results per simdgroup.
    rx3_r4,
    rx3_r2,
    rx3_r1,
    /// Lab row lrx2: rps 2 with each weight halfword loaded and unpacked once for all rows (MLX_LESTO_QMV_ROWS_LOAD_ONCE).
    rx3_lo,
    /// Lab row lrx2k's cause-check arms of rx3_lo: its helper forced inline; the plain path's whole last block through the
    /// load-once body; the lrx2 kernel at rps 4; and 2-row arms of rps 2 and rx3_lo (the per-row slope).
    rx3_inl,
    rx3_tail,
    rx3_lo4,
    rx2_r2,
    rx2_lo,
    /// Lab row lrx2r: the split-K tile at 3 rows with one K part (a reference, not row-exact); rx3_tail at 2 rows (the
    /// 2-to-3-row step at one tail policy); rx3_lo4 with rx3_tail's whole last plain block (load-once override 5).
    lanes3_kp1,
    rx2_tail,
    rx3_lo4t,

    fn rows(a: Arm) c_int {
        return switch (a) {
            .one1, .lanes1 => 1,
            .rx2_r2, .rx2_lo, .rx2_tail => 2,
            else => 3,
        };
    }
    fn rps(a: Arm) c_int {
        return switch (a) {
            .rx3_r4, .rx3_lo4, .rx3_lo4t => 4,
            .rx3_r2, .rx3_lo, .rx3_inl, .rx3_tail, .rx2_r2, .rx2_lo, .rx2_tail => 2,
            .rx3_r1 => 1,
            else => 0,
        };
    }
};

fn setArm(a: Arm) void {
    xfm.verify_row_qmm_override = true;
    xfm.row_exact_verify = true;
    xfm.decode_lanes_override = (a == .lanes1 or a == .lanes3 or a == .lanes3_kp1);
    xfm.vqmm_kparts_test_override = if (a == .lanes3_kp1) 1 else 0;
    // The lab arms are C9's switch set (no C14), whatever the environment says.
    xfm.verify_qmv_rows_override = false;
    const r = a.rps();
    _ = mlx.mlx_lesto_qmv_rows_override(if (r != 0) 1 else 0, r);
    _ = mlx.mlx_lesto_qmv_rows_load_once_override(switch (a) {
        .rx3_lo, .rx2_lo => 1,
        .rx3_inl => 2,
        .rx3_tail, .rx2_tail => 3,
        .rx3_lo4 => 4,
        .rx3_lo4t => 5,
        else => 0,
    });
}

fn clearArm() void {
    xfm.verify_row_qmm_override = null;
    xfm.row_exact_verify = false;
    xfm.decode_lanes_override = null;
    xfm.verify_qmv_rows_override = null;
    xfm.vqmm_kparts_test_override = 0;
    _ = mlx.mlx_lesto_qmv_rows_override(-1, 0);
    _ = mlx.mlx_lesto_qmv_rows_load_once_override(-1);
}

fn project(x: mlx.mlx_array, b: Bank, s: mlx.mlx_stream) !mlx.mlx_array {
    return xfm.qmatmulBits(x, b.w, b.sc, b.bi, 4, GS, .affine, s);
}

fn sliceRow(x: mlx.mlx_array, r: c_int, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_slice(&row, x, &.{ r, 0 }, 2, &.{ r + 1, n }, 2, &.{ 1, 1 }, 2, s));
    var c = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&c, row, false, s));
    return c;
}

fn dispatched() [3]u64 {
    return .{ mlx.mlx_lesto_qmv_rows_dispatches(1), mlx.mlx_lesto_qmv_rows_dispatches(2), mlx.mlx_lesto_qmv_rows_dispatches(4) };
}

/// The multi-row dispatches by rps and the split-K tile launches, so an arm can prove which kernel each call took.
/// `stock`: MLX's own qmv / qmv_fast dispatches (mlx_lesto_qmv_rows_dispatches(0)); `lo`: the load-once variant's
/// dispatches (lab row lrx2) on the plain kernel (index 0) and the fast kernel (index 1), which the rps counters do not include.
/// `lok[kind][path]`: lab row lrx2k's per-kind load-once counters (kind 0 is also `lo`).
/// `sf`: of `stock`, the qmv_fast dispatches (lab row lrx2k: the one-row reference's path is checked too).
/// `served`: C14's served multi-row dispatches (LESTO_VERIFY_QMV_ROWS) by path, each also counted in `lok`.
/// `kp1`: of `splitk`, the launches at one K part (lab row lrx2r). `lok[4]`: lrx2r's rps 4 whole-last-block kind.
const LO_KINDS = 5;
const Counts = struct { rows: [3]u64, splitk: u64, kp1: u64, stock: u64, sf: u64, lo: [2]u64, lok: [LO_KINDS][2]u64, served: [2]u64 };
fn loKinds() [LO_KINDS][2]u64 {
    var out: [LO_KINDS][2]u64 = undefined;
    for (0..LO_KINDS) |k| for (0..2) |f| {
        out[k][f] = mlx.mlx_lesto_qmv_rows_lo_kind_dispatches(@intCast(k), @intCast(f));
    };
    return out;
}
fn counts() Counts {
    return .{
        .rows = dispatched(),
        .splitk = xfm.vqmm_splitk_launches,
        .kp1 = xfm.vqmm_splitk_kp1_launches,
        .stock = mlx.mlx_lesto_qmv_rows_dispatches(0),
        .sf = mlx.mlx_lesto_qmv_stock_fast_dispatches(),
        .lo = .{ mlx.mlx_lesto_qmv_rows_load_once_dispatches(0), mlx.mlx_lesto_qmv_rows_load_once_dispatches(1) },
        .lok = loKinds(),
        .served = .{ mlx.mlx_lesto_qmv_rows_served_dispatches(0), mlx.mlx_lesto_qmv_rows_served_dispatches(1) },
    };
}
fn zeroCounts() Counts {
    return .{ .rows = .{ 0, 0, 0 }, .splitk = 0, .kp1 = 0, .stock = 0, .sf = 0, .lo = .{ 0, 0 }, .lok = .{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } }, .served = .{ 0, 0 } };
}
fn moved(a: Counts, b: Counts) Counts {
    return .{
        .rows = .{ b.rows[0] - a.rows[0], b.rows[1] - a.rows[1], b.rows[2] - a.rows[2] },
        .splitk = b.splitk - a.splitk,
        .kp1 = b.kp1 - a.kp1,
        .stock = b.stock - a.stock,
        .sf = b.sf - a.sf,
        .lo = .{ b.lo[0] - a.lo[0], b.lo[1] - a.lo[1] },
        .lok = blk: {
            var d: [LO_KINDS][2]u64 = undefined;
            for (0..LO_KINDS) |k| for (0..2) |f| {
                d[k][f] = b.lok[k][f] - a.lok[k][f];
            };
            break :blk d;
        },
        .served = .{ b.served[0] - a.served[0], b.served[1] - a.served[1] },
    };
}
/// The path one-row qmv takes for a 4-bit [n, k] weight, which the multi-row kernels follow: qmv_fast when n % 8 == 0 and
/// k % 512 == 0 (quantized.cpp qmv_fast_k_alignment), else plain qmv.
fn fastPath(n: c_int, k: c_int) bool {
    return @mod(n, 8) == 0 and @mod(k, 512) == 0;
}
/// Whether `m` is exactly the kernel `a` names on `calls` projections: the multi-row kernel at its rps (and nothing else)
/// for an rx arm, its load-once variant on the path `fast` names for rx3_lo, the split-K tile for a lanes arm, MLX's stock
/// qmv for one1 and grid3 (one grid row per input row).
fn armTook(a: Arm, m: Counts, calls: u64, fast: bool) bool {
    var want = zeroCounts();
    const f: usize = if (fast) 1 else 0;
    switch (a) {
        .rx3_r1, .rx3_r2, .rx3_r4, .rx2_r2 => want.rows[rpsIndex(a.rps())] = calls,
        .rx3_lo, .rx2_lo => {
            want.lo[f] = calls;
            want.lok[0][f] = calls;
        },
        .rx3_inl => want.lok[1][f] = calls,
        .rx3_tail, .rx2_tail => want.lok[2][f] = calls,
        .rx3_lo4 => want.lok[3][f] = calls,
        .rx3_lo4t => want.lok[4][f] = calls,
        .lanes1, .lanes3 => want.splitk = calls,
        .lanes3_kp1 => {
            want.splitk = calls;
            want.kp1 = calls;
        },
        .one1, .grid3 => {
            want.stock = calls;
            want.sf = if (fast) calls else 0;
        },
    }
    // The other split-K arms run at two or four K parts (vqmmKParts' default for every shape here), at one only when the
    // environment's LESTO_VQMM_KPARTS is 1; read independently of the selector and its test override (Codex rounds 1 to 3).
    if (a == .lanes1 or a == .lanes3) want.kp1 = if (envKParts1()) calls else 0;
    return std.meta.eql(want, m);
}

/// Whether the environment pins the split-K tile at one K part (LESTO_VQMM_KPARTS=1), read here without the selector.
fn envKParts1() bool {
    const v = std.c.getenv("LESTO_VQMM_KPARTS") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

fn rpsIndex(r: c_int) usize {
    return switch (r) {
        1 => 0,
        2 => 1,
        else => 2,
    };
}

test "qmv rows rps: each row of a 2- and 3-row multi-row qmv at 1, 2 and 4 results per simdgroup, and rps 2 load-once, equals one-row decode bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer clearArm();
    var prng = std.Random.DefaultPrng.init(0x1A41);
    const rnd = prng.random();
    for (IDENT) |sh| for (ROWS_ARMS) |arm| {
        const r = arm.rps();
        var tally = bit_identity.Bf16Tally{};
        var b = try bank(rnd, sh.n, sh.k, s);
        defer freeBank(b);
        var call_i: usize = 0;
        while (tally.elements < bit_identity.MIN_ELEMENTS) : (call_i += 1) {
            // Fresh weights every 8 calls, fresh activations every call; 2 and 3 rows alternate.
            if (call_i > 0 and call_i % 8 == 0) {
                const nb = try bank(rnd, sh.n, sh.k, s);
                freeBank(b);
                b = nb;
            }
            const m: c_int = if (call_i % 2 == 0) 3 else 2;
            const x = try randBf16(rnd, &[_]c_int{ m, sh.k }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(x);
            try evalAll(&[_]mlx.mlx_array{x});

            const sk0 = xfm.vqmm_splitk_launches;
            const before = counts();
            setArm(arm);
            const got = try project(x, b, s);
            defer _ = mlx.mlx_array_free(got);
            try evalAll(&[_]mlx.mlx_array{got});
            // Exactly one dispatch of the arm's kernel (this rps, or the load-once variant) and no other counted kernel.
            const mv = moved(before, counts());
            if (!armTook(arm, mv, 1, fastPath(sh.n, sh.k))) {
                std.debug.print("\n[qmv-rows-rps] n={d} k={d} arm={s} rows={d}: moved rows={any} lo={any} lok={any} splitk={d} stock={d}\n", .{ sh.n, sh.k, @tagName(arm), m, mv.rows, mv.lo, mv.lok, mv.splitk, mv.stock });
                return error.TestUnexpectedResult;
            }
            setArm(.one1);
            var row: c_int = 0;
            while (row < m) : (row += 1) {
                const xr = try sliceRow(x, row, sh.k, s);
                defer _ = mlx.mlx_array_free(xr);
                const ref_before = dispatched();
                const ref_lo = [2]u64{ mlx.mlx_lesto_qmv_rows_load_once_dispatches(0), mlx.mlx_lesto_qmv_rows_load_once_dispatches(1) };
                const ref_st = mlx.mlx_lesto_qmv_rows_dispatches(0);
                const ref_sf = mlx.mlx_lesto_qmv_stock_fast_dispatches();
                const ref = try project(xr, b, s);
                defer _ = mlx.mlx_array_free(ref);
                try evalAll(&[_]mlx.mlx_array{ref});
                const ref_after = dispatched();
                for (0..3) |i| try std.testing.expectEqual(ref_before[i], ref_after[i]);
                try std.testing.expectEqual(ref_lo[0], mlx.mlx_lesto_qmv_rows_load_once_dispatches(0));
                try std.testing.expectEqual(ref_lo[1], mlx.mlx_lesto_qmv_rows_load_once_dispatches(1));
                try std.testing.expectEqual(sk0, xfm.vqmm_splitk_launches);
                // the oracle is MLX's stock one-row qmv / qmv_fast, one dispatch
                try std.testing.expectEqual(ref_st + 1, mlx.mlx_lesto_qmv_rows_dispatches(0));
                // on the stock kernel the shape's path names: qmv_fast or plain qmv
                try std.testing.expectEqual(ref_sf + @as(u64, if (fastPath(sh.n, sh.k)) 1 else 0), mlx.mlx_lesto_qmv_stock_fast_dispatches());
                const gr = try sliceRow(got, row, sh.n, s);
                defer _ = mlx.mlx_array_free(gr);
                try tally.add(gr, ref, s);
            }
        }
        var label_buf: [64]u8 = undefined;
        const label = try std.fmt.bufPrint(&label_buf, "qmv rows n={d} k={d} rps={d} arm={s}", .{ sh.n, sh.k, r, @tagName(arm) });
        try tally.expectIdentical(label);
    };
}

/// C15's served kernel for a JOINED shape (LESTO_VERIFY_QMV_ROWS on row/c14s2, quantized.cpp qmv_fast_rows), lab row
/// lrx2r's per-path pick: on the fast path rps 2 with the whole last block through the load-once body (load-once kind 2),
/// on the plain path rps 4 with it (kind 4; on down, K 2112, the last block is partial and the kernel runs as kind 3 did).
fn servedKind(n: c_int, k: c_int) usize {
    return if (fastPath(n, k)) 2 else 4;
}

/// The counters one call of C14's served kernel moves on this shape, and nothing else.
fn servedWant(n: c_int, k: c_int) Counts {
    var want = zeroCounts();
    const f: usize = if (fastPath(n, k)) 1 else 0;
    want.lok[servedKind(n, k)][f] = 1;
    want.served[f] = 1;
    return want;
}

/// The served state: a row-exact drafter verify with C14's switch on and the decode lanes off. `adverse` also sets the lab's
/// test overrides to another arm (rps 1, load-once kind 0), which the served choice must not follow.
fn setServed(on: bool, adverse: bool) void {
    xfm.verify_row_qmm_override = true;
    xfm.row_exact_verify = true;
    xfm.decode_lanes_override = false;
    xfm.verify_qmv_rows_override = on;
    _ = mlx.mlx_lesto_qmv_rows_override(if (adverse) 1 else -1, if (adverse) 1 else 0);
    _ = mlx.mlx_lesto_qmv_rows_load_once_override(if (adverse) 1 else -1);
}

fn printMoved(tag: []const u8, n: c_int, k: c_int, m: c_int, mv: Counts) void {
    std.debug.print("\n[qmv-rows-rps] {s} n={d} k={d} rows={d}: moved rows={any} lo={any} lok={any} served={any} splitk={d} stock={d} sf={d}\n", .{ tag, n, k, m, mv.rows, mv.lo, mv.lok, mv.served, mv.splitk, mv.stock, mv.sf });
}

// Filter `qmv rows rps: each row` runs this test and the identity test above.
test "qmv rows rps: each row of C14's served verify (LESTO_VERIFY_QMV_ROWS=1) on the six joined shapes takes the chosen load-once kernel, no split-K, and equals one-row decode bit for bit; switch off keeps the old dispatch" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer clearArm();
    var prng = std.Random.DefaultPrng.init(0xC14);
    const rnd = prng.random();

    // The environment's switch, read with no override: unset turns it on for a drafter on the MoE target (lab row c19rel),
    // so a drafting request there takes no decode lanes, and leaves it off for any other target and outside a MoE verify
    // (this test runs with no verify, `row_exact_verify_moe` false); exactly "1" turns it on everywhere.
    xfm.verify_qmv_rows_override = null;
    if (std.c.getenv("LESTO_VERIFY_QMV_ROWS")) |raw| {
        const one = std.mem.eql(u8, std.mem.span(raw), "1");
        try std.testing.expectEqual(one, xfm.verifyQmvRows());
        try std.testing.expectEqual(one, xfm.verifyQmvRowsSwitch(true));
    } else {
        try std.testing.expect(!xfm.verifyQmvRows());
        try std.testing.expect(xfm.verifyQmvRowsSwitch(true));
        try std.testing.expect(!xfm.verifyQmvRowsSwitch(false));
        try std.testing.expect(!xfm.decodeLanesSwitch(true));
        if (std.c.getenv("LESTO_DECODE_LANES") == null) try std.testing.expect(!xfm.decodeLanesSwitch(false));
    }
    // The switch turns the decode lanes off for a drafting request on the MoE target.
    xfm.verify_qmv_rows_override = true;
    try std.testing.expect(!xfm.decodeLanesSwitch(true));
    try std.testing.expect(!xfm.decodeLanesSwitch(false));

    for (JOINED) |p| {
        var tally = bit_identity.Bf16Tally{};
        var b = try bank(rnd, p.n, p.k, s);
        defer freeBank(b);

        // The join decision (`joinedServes`' lanes-off branch is verifyQmvRowsFor on the joined weight): the joined shape
        // serves at 2 and 3 verify rows under the switch, and not at 1 row, with the switch off, or outside a verify.
        for ([_]c_int{ 1, 2, 3 }) |m| {
            const xj = try randBf16(rnd, &[_]c_int{ m, p.k }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(xj);
            setServed(true, false);
            try std.testing.expectEqual(m >= 2, xfm.verifyQmvRowsFor(xj, b.w, 4, GS));
            xfm.row_exact_verify = false;
            try std.testing.expect(!xfm.verifyQmvRowsFor(xj, b.w, 4, GS));
            setServed(false, false);
            try std.testing.expect(!xfm.verifyQmvRowsFor(xj, b.w, 4, GS));
        }
        var call_i: usize = 0;
        while (tally.elements < bit_identity.MIN_ELEMENTS) : (call_i += 1) {
            if (call_i > 0 and call_i % 8 == 0) {
                const nb = try bank(rnd, p.n, p.k, s);
                freeBank(b);
                b = nb;
            }
            // 3 and 2 rows alternate; every other pair of calls with the lab's test overrides set to another arm.
            const m: c_int = if (call_i % 2 == 0) 3 else 2;
            const adverse = call_i % 4 >= 2;
            const x = try randBf16(rnd, &[_]c_int{ m, p.k }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(x);
            try evalAll(&[_]mlx.mlx_array{x});

            setServed(true, adverse);
            const before = counts();
            const got = try project(x, b, s);
            defer _ = mlx.mlx_array_free(got);
            try evalAll(&[_]mlx.mlx_array{got});
            const mv = moved(before, counts());
            if (!std.meta.eql(servedWant(p.n, p.k), mv)) {
                printMoved("served", p.n, p.k, m, mv);
                return error.TestUnexpectedResult;
            }

            // The reference: one-row decode as C14 serves it (switch on, lanes off): MLX's stock qmv / qmv_fast, one dispatch.
            setServed(true, false);
            var row: c_int = 0;
            while (row < m) : (row += 1) {
                const xr = try sliceRow(x, row, p.k, s);
                defer _ = mlx.mlx_array_free(xr);
                const rb = counts();
                const ref = try project(xr, b, s);
                defer _ = mlx.mlx_array_free(ref);
                try evalAll(&[_]mlx.mlx_array{ref});
                const rm = moved(rb, counts());
                var want = zeroCounts();
                want.stock = 1;
                want.sf = if (fastPath(p.n, p.k)) 1 else 0;
                if (!std.meta.eql(want, rm)) {
                    printMoved("one-row reference", p.n, p.k, 1, rm);
                    return error.TestUnexpectedResult;
                }
                const gr = try sliceRow(got, row, p.n, s);
                defer _ = mlx.mlx_array_free(gr);
                try tally.add(gr, ref, s);
            }
        }
        var label_buf: [64]u8 = undefined;
        const label = try std.fmt.bufPrint(&label_buf, "c14 served n={d} k={d} kind={d}", .{ p.n, p.k, servedKind(p.n, p.k) });
        try tally.expectIdentical(label);

        // Switch off, the same 2- and 3-row calls dispatch as before: lanes off (C4), MLX's stock grid; lanes on (C9), the
        // split-K tile. Switch on outside a row-exact verify (a plain multi-row forward): no served dispatch.
        for ([_]c_int{ 2, 3 }) |m| {
            const x = try randBf16(rnd, &[_]c_int{ m, p.k }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(x);
            try evalAll(&[_]mlx.mlx_array{x});
            for ([_]Arm{ .grid3, .lanes3 }) |a| {
                setArm(a);
                // C4 and C9 with the switch unset: the environment's value, not the override setArm puts.
                if (std.c.getenv("LESTO_VERIFY_QMV_ROWS") == null) {
                    xfm.verify_qmv_rows_override = null;
                    try std.testing.expect(!xfm.verifyQmvRows());
                }
                const bc = counts();
                const y = try project(x, b, s);
                defer _ = mlx.mlx_array_free(y);
                try evalAll(&[_]mlx.mlx_array{y});
                const mv = moved(bc, counts());
                if (!armTook(a, mv, 1, fastPath(p.n, p.k))) {
                    printMoved(@tagName(a), p.n, p.k, m, mv);
                    return error.TestUnexpectedResult;
                }
            }
            // C0: no drafter (no row-exact verify, lanes off), switch unset: a plain multi-row forward on the split-K
            // tile as before, nothing on the multi-row qmv kernels.
            // The switch is read from the environment here (no override); a run with it set exports it on purpose.
            clearArm();
            xfm.decode_lanes_override = false;
            const env_unset = std.c.getenv("LESTO_VERIFY_QMV_ROWS") == null;
            if (env_unset) try std.testing.expect(!xfm.verifyQmvRows()) else xfm.verify_qmv_rows_override = false;
            const c0_before = counts();
            const c0_y = try project(x, b, s);
            defer _ = mlx.mlx_array_free(c0_y);
            try evalAll(&[_]mlx.mlx_array{c0_y});
            const c0_mv = moved(c0_before, counts());
            var c0_want = zeroCounts();
            c0_want.splitk = 1;
            // C0 runs at one K part only when the environment asks for it, read independently of the selector (Codex rounds 1 to 3).
            c0_want.kp1 = if (envKParts1()) 1 else 0;
            if (!std.meta.eql(c0_want, c0_mv)) {
                printMoved("C0 switch unset", p.n, p.k, m, c0_mv);
                return error.TestUnexpectedResult;
            }
            // The same with the switch on: still no served dispatch outside a row-exact verify.
            setServed(true, false);
            xfm.row_exact_verify = false;
            const plain_before = counts();
            const plain_y = try project(x, b, s);
            defer _ = mlx.mlx_array_free(plain_y);
            try evalAll(&[_]mlx.mlx_array{plain_y});
            const plain_mv = moved(plain_before, counts());
            if (!std.meta.eql(c0_want, plain_mv)) {
                printMoved("no row-exact verify", p.n, p.k, m, plain_mv);
                return error.TestUnexpectedResult;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------- timing ubench

/// Weight copies cycled per shape so they total at least 64 MB, past the M4 Pro's caches (decode_lanes_ubench's rule).
const MAX_COPIES = 48;
fn copiesFor(n: c_int, k: c_int) usize {
    const bytes: f64 = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k)) * (0.5 + 4.0 / 64.0);
    return std.math.clamp(@as(usize, @intFromFloat(@ceil(64e6 / bytes))), 2, MAX_COPIES);
}
const WARM = 2;
const BATCHES = 9;
const CALLS_SMALL = 8;
const CALLS_LARGE = 40;

/// The next bank copy: one rotation over every batch, so a short batch does not keep the first copies warm.
var rot: usize = 0;

/// x0 + 0 * (sum of every output's [0, 0]): the next unit depends on every output of this one, as the next layer of a served
/// forward depends on all of Q, K and V; a unit of k outputs pays k slices, k - 1 adds, one multiply and one add.
fn chainNext(x0: mlx.mlx_array, outs: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var acc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(acc);
    for (outs, 0..) |y, i| {
        var e = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e);
        try mlx.check(mlx.mlx_slice(&e, y, &.{ 0, 0 }, 2, &.{ 1, 1 }, 2, &.{ 1, 1 }, 2, s));
        if (i == 0) try mlx.check(mlx.mlx_array_set(&acc, e)) else {
            var sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, acc, e, s));
            try mlx.check(mlx.mlx_array_set(&acc, sum));
        }
    }
    const zero_f = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_f);
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, zero_f, .bfloat16, s));
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_multiply(&z, acc, zero, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&out, x0, z, s));
    return out;
}

/// Wall ns of one batch: `calls` dependent units; a unit runs every bank group once (one group: a joined call; several:
/// the separate parts) and the next unit waits on all of its outputs. No group: the chain ops on x alone. Only the chain's
/// end is evaluated, so every arm builds the same one-array eval.
fn batch(groups: []const []const Bank, x0: mlx.mlx_array, calls: usize, s: mlx.mlx_stream) !u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = io_util.Stopwatch.init(io);
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&x, x0));
    defer _ = mlx.mlx_array_free(x);
    for (0..calls) |_| {
        const c = rot;
        rot +%= 1;
        var ys: [3]mlx.mlx_array = undefined;
        var n: usize = 0;
        defer for (ys[0..n]) |y| {
            _ = mlx.mlx_array_free(y);
        };
        for (groups) |copies| {
            ys[n] = try project(x, copies[c % copies.len], s);
            n += 1;
        }
        const nx = if (n == 0) try chainNext(x0, &[_]mlx.mlx_array{x}, s) else try chainNext(x0, ys[0..n], s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    try evalAll(&[_]mlx.mlx_array{x});
    return sw.read();
}

fn median(groups: []const []const Bank, x0: mlx.mlx_array, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [BATCHES]u64 = undefined;
    for (0..WARM + BATCHES) |i| {
        const v = try batch(groups, x0, calls, s);
        if (i >= WARM) t[i - WARM] = v;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[BATCHES / 2]);
}

/// Marginal us per unit: the slope between CALLS_SMALL and CALLS_LARGE units, which cancels the fixed eval cost.
fn marginalUs(groups: []const []const Bank, x0: mlx.mlx_array, s: mlx.mlx_stream) !f64 {
    const small = try median(groups, x0, CALLS_SMALL, s);
    const large = try median(groups, x0, CALLS_LARGE, s);
    return (large - small) / @as(f64, CALLS_LARGE - CALLS_SMALL) / 1000.0;
}

/// Projections one marginalUs call builds for each bank group.
const CALLS_PER_MARGINAL: u64 = (WARM + BATCHES) * (CALLS_SMALL + CALLS_LARGE);

fn makeCopies(rnd: std.Random, n: c_int, k: c_int, buf: []Bank, s: mlx.mlx_stream) ![]Bank {
    const c = copiesFor(n, k);
    for (buf[0..c]) |*b| b.* = try bank(rnd, n, k, s);
    return buf[0..c];
}

fn roundsFromEnv() usize {
    if (std.c.getenv("QMV_ROWS_RPS_ROUNDS")) |p| {
        const v = std.fmt.parseInt(usize, std.mem.span(p), 10) catch 0;
        if (v >= 1 and v <= 64) return v;
    }
    return 9;
}

// One record a measured arm: `[qmv-rows-rps] rec round= shape= arm= form= t0_ms= t1_ms= us=` (form joined or parts; us is
// the marginal wall us of one unit, the chain ops subtracted). The reader classifies each (round, shape) window by the
// GPU clock state and takes paired per-round differences against lanes3 in one state (lesson 55 of the lab).
test "qmv rows rps ubench: verify projections at 3 rows, split-K lanes against the row-exact multi-row qmv at 1, 2 and 4 results per simdgroup (QMV_ROWS_RPS_UBENCH=1)" {
    const gate = std.c.getenv("QMV_ROWS_RPS_UBENCH") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(gate), "1")) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    defer clearArm();
    var prng = std.Random.DefaultPrng.init(0x1A42);
    const rnd = prng.random();
    const rounds = roundsFromEnv();

    var joined_buf: [JOINED.len][MAX_COPIES]Bank = undefined;
    var joined: [JOINED.len][]Bank = undefined;
    for (JOINED, 0..) |p, i| joined[i] = try makeCopies(rnd, p.n, p.k, &joined_buf[i], s);
    defer for (JOINED, 0..) |_, i| {
        for (joined[i]) |b| freeBank(b);
    };
    std.debug.print("\n[qmv-rows-rps] start rounds={d} shapes={d} unit=us_marginal_wall\n", .{ rounds, JOINED.len });

    // Joined form only; one-row qmv, the split-K lanes, rps 2 and rx3_lo as references, then one arm per
    // candidate cause of the load-once kernel's small saving, and the 2-row arms for the per-row slope.
    // Lab row lrx2r adds lanes3_kp1, rx2_tail and rx3_lo4t; rx3_inl, a null arm in lrx2k, is dropped.
    const arms_joined = [_]Arm{ .one1, .lanes3, .lanes3_kp1, .rx3_r2, .rx3_lo, .rx3_tail, .rx3_lo4, .rx3_lo4t, .rx2_r2, .rx2_lo, .rx2_tail };
    var failed: usize = 0;
    for (0..rounds) |round| {
        for (JOINED, 0..) |p, i| {
            // Activations of this shape's K, 1, 2 and 3 rows.
            var xs: [3]mlx.mlx_array = undefined;
            for ([_]c_int{ 1, 2, 3 }, 0..) |m, mi| xs[mi] = try randBf16(rnd, &[_]c_int{ m, p.k }, -1.0, 1.0, s);
            defer for (xs) |a| {
                _ = mlx.mlx_array_free(a);
            };
            try evalAll(&xs);
            setArm(.one1);
            const c0 = io_util.nowMs(io);
            const chain = [_]f64{ try marginalUs(&.{}, xs[0], s), try marginalUs(&.{}, xs[1], s), try marginalUs(&.{}, xs[2], s) };
            const c1 = io_util.nowMs(io);
            std.debug.print("[qmv-rows-rps] chain round={d} shape={s} t0_ms={d} t1_ms={d} chain1_us={d:.3} chain2_us={d:.3} chain3_us={d:.3}\n", .{ round, p.name, c0, c1, chain[0], chain[1], chain[2] });
            for (arms_joined) |a| {
                setArm(a);
                const xi: usize = @intCast(a.rows() - 1);
                const before = counts();
                const t0 = io_util.nowMs(io);
                const us = try marginalUs(&[_][]const Bank{joined[i]}, xs[xi], s) - chain[xi];
                const t1 = io_util.nowMs(io);
                const m = moved(before, counts());
                // Every one of the arm's projections took the arm's kernel, and no other counted kernel ran.
                const ok = armTook(a, m, CALLS_PER_MARGINAL, fastPath(p.n, p.k));
                if (!ok) failed += 1;
                std.debug.print("[qmv-rows-rps] rec round={d} shape={s} arm={s} form=joined calls={d} t0_ms={d} t1_ms={d} us={d:.3} rows_r1={d} rows_r2={d} rows_r4={d} lo_plain={d} lo_fast={d} k_inl={d} k_tail={d} k_r4={d} k_r4t={d} splitk={d} kp1={d} stock={d} ok={}\n", .{ round, p.name, @tagName(a), p.calls, t0, t1, us, m.rows[0], m.rows[1], m.rows[2], m.lo[0], m.lo[1], m.lok[1][0] + m.lok[1][1], m.lok[2][0] + m.lok[2][1], m.lok[3][0] + m.lok[3][1], m.lok[4][0] + m.lok[4][1], m.splitk, m.kp1, m.stock, ok });
            }
        }
    }
    std.debug.print("[qmv-rows-rps] done rounds={d} checks_failed={d}\n", .{ rounds, failed });
    try std.testing.expectEqual(@as(usize, 0), failed);
}

// ------------------------------------------------------------------------------------------------- word head read-once

const HEAD_K: c_int = xfm.VERIFY_HEAD_K;
const HEAD_VOCAB: c_int = xfm.VERIFY_HEAD_NS[0];
const HEAD_SHAPES = [_]struct { n: c_int, latin: bool }{
    .{ .n = xfm.VERIFY_HEAD_NS[0], .latin = false },
    .{ .n = xfm.VERIFY_HEAD_NS[1], .latin = true },
};

const HeadTestState = struct {
    verify_row_qmm: ?bool,
    row_exact_verify: bool,
    row_exact_verify_moe: bool,
    decode_lanes: ?bool,
    verify_qmv_rows: ?bool,
    verify_head_read_once: ?bool,
    verify_row_head: ?bool,
    head_wide_rows: ?bool,
    vqmm_kparts: c_int,

    fn save() HeadTestState {
        return .{
            .verify_row_qmm = xfm.verify_row_qmm_override,
            .row_exact_verify = xfm.row_exact_verify,
            .row_exact_verify_moe = xfm.row_exact_verify_moe,
            .decode_lanes = xfm.decode_lanes_override,
            .verify_qmv_rows = xfm.verify_qmv_rows_override,
            .verify_head_read_once = xfm.verify_head_read_once_override,
            .verify_row_head = xfm.verify_row_head_override,
            .head_wide_rows = xfm.head_wide_rows_override,
            .vqmm_kparts = xfm.vqmm_kparts_test_override,
        };
    }

    fn restore(self: HeadTestState) void {
        xfm.verify_row_qmm_override = self.verify_row_qmm;
        xfm.row_exact_verify = self.row_exact_verify;
        xfm.row_exact_verify_moe = self.row_exact_verify_moe;
        xfm.decode_lanes_override = self.decode_lanes;
        xfm.verify_qmv_rows_override = self.verify_qmv_rows;
        xfm.verify_head_read_once_override = self.verify_head_read_once;
        xfm.verify_row_head_override = self.verify_row_head;
        xfm.head_wide_rows_override = self.head_wide_rows;
        xfm.vqmm_kparts_test_override = self.vqmm_kparts;
        _ = mlx.mlx_lesto_qmv_rows_override(-1, 0);
        _ = mlx.mlx_lesto_qmv_rows_load_once_override(-1);
    }
};

fn setHeadServed(head_on: bool, adverse: bool) void {
    setServed(true, adverse);
    xfm.row_exact_verify_moe = true;
    xfm.verify_head_read_once_override = head_on;
}

fn disableManualMultiRowOverrides() void {
    _ = mlx.mlx_lesto_qmv_rows_override(0, 0);
    _ = mlx.mlx_lesto_qmv_rows_load_once_override(0);
}

fn noMultiRowRan(mv: Counts) bool {
    if (mv.rows[0] != 0 or mv.rows[1] != 0 or mv.rows[2] != 0) return false;
    if (mv.lo[0] != 0 or mv.lo[1] != 0) return false;
    if (mv.served[0] != 0 or mv.served[1] != 0) return false;
    for (mv.lok) |row| {
        if (row[0] != 0 or row[1] != 0) return false;
    }
    return true;
}

fn bankWith(rnd: std.Random, n: c_int, k: c_int, bits: u32, gs: u32, s: mlx.mlx_stream) !Bank {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const ws = [_]c_int{ n, @divExact(k * @as(c_int, @intCast(bits)), 32) };
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_random_bits(&w, &ws, 2, 4, key, s));
    const gs_shape = [_]c_int{ n, @divExact(k, @as(c_int, @intCast(gs))) };
    const sc = try randBf16(rnd, &gs_shape, 0.01, 0.06, s);
    errdefer _ = mlx.mlx_array_free(sc);
    const bi = try randBf16(rnd, &gs_shape, -0.5, 0.5, s);
    errdefer _ = mlx.mlx_array_free(bi);
    try evalAll(&[_]mlx.mlx_array{ w, sc, bi });
    return .{ .w = w, .sc = sc, .bi = bi };
}

fn headKeepIdx(alloc: std.mem.Allocator, n: c_int) !mlx.mlx_array {
    const len: usize = @intCast(n);
    const ids = try alloc.alloc(u32, len);
    defer alloc.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(i + i / 2);
    const shape = [_]c_int{n};
    const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 1, .uint32);
    if (arr.ctx == null) return error.MlxError;
    errdefer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.mlx_array_eval(arr));
    return arr;
}

fn headTransformer(s: mlx.mlx_stream, b: Bank, bits: u32, gs: u32, latin_idx: mlx.mlx_array) xfm.Transformer {
    var t: xfm.Transformer = undefined;
    t.s = s;
    t.config = .{
        .model_type = "gemma4",
        .vocab_size = @intCast(HEAD_VOCAB),
        .hidden_size = @intCast(HEAD_K),
        .num_experts = 128,
        .quant_mode = .affine,
        .quant_bits = bits,
        .quant_group_size = gs,
    };
    t.bits_cache = .{};
    t.rht = null;
    t.ternary_2bit = false;
    t.head_shortlist_w = .{};
    t.head_shortlist_s = .{};
    t.head_shortlist_b = .{};
    t.head_shortlist_topk = 64;
    t.head_shortlist_bits = 0;
    t.head_shortlist_gs = 0;
    t.softcap_scalar = null;
    t.compiled_softcap = null;
    t.lm_head_w = b.w;
    t.lm_head_s = b.sc;
    t.lm_head_b = b.bi;
    t.latin_head_idx = latin_idx;
    if (latin_idx.ctx != null) {
        t.latin_head_w = b.w;
        t.latin_head_s = b.sc;
        t.latin_head_b = b.bi;
    } else {
        t.latin_head_w = .{};
        t.latin_head_s = .{};
        t.latin_head_b = .{};
    }
    return t;
}

fn sliceRow3(x: mlx.mlx_array, r: c_int, cols: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_slice(&row, x, &.{ 0, r, 0 }, 3, &.{ 1, r + 1, cols }, 3, &.{ 1, 1, 1 }, 3, s));
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, row, false, s));
    return c;
}

fn takeContig0(a: mlx.mlx_array, idx: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_axis(&taken, a, idx, 0, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, taken, false, s));
    return out;
}

fn takeLastAxis(row: mlx.mlx_array, idx: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_take_axis(&out, row, idx, 2, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn concatAxis1(parts: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, out, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    return c;
}

fn expectArrayEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try std.testing.expect(same);
}

fn argmaxWord(row_logits: mlx.mlx_array, s: mlx.mlx_stream) !u32 {
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, row_logits, -1, false, s));
    var am32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am32);
    try mlx.check(mlx.mlx_astype(&am32, am, .int32, s));
    try mlx.check(mlx.mlx_array_eval(am32));
    const p = mlx.mlx_array_data_int32(am32) orelse return error.TestUnexpectedResult;
    if (p[0] < 0) return error.TestUnexpectedResult;
    return @intCast(p[0]);
}

fn bf16Order(u: u16) i32 {
    return if ((u & 0x8000) == 0) @as(i32, u) else -@as(i32, u & 0x7fff);
}

const TopTwo = struct { best_id: u32, gap: i32 };

fn topTwoOf(row_logits: mlx.mlx_array) !TopTwo {
    try mlx.check(mlx.mlx_array_eval(row_logits));
    const n = mlx.mlx_array_size(row_logits);
    if (n < 2) return error.TestUnexpectedResult;
    const data = (mlx.mlx_array_data_bfloat16(row_logits) orelse return error.TestUnexpectedResult)[0..n];
    var best1: i32 = std.math.minInt(i32);
    var best2: i32 = std.math.minInt(i32);
    var best_id: u32 = 0;
    for (data, 0..) |bits, i| {
        if ((bits & 0x7f80) == 0x7f80 and (bits & 0x007f) != 0) return error.TestUnexpectedResult;
        const ord = bf16Order(bits);
        if (ord > best1) {
            best2 = best1;
            best1 = ord;
            best_id = @intCast(i);
        } else if (ord > best2) {
            best2 = ord;
        }
    }
    return .{ .best_id = best_id, .gap = best1 - best2 };
}

/// Builds three [1, 1, HEAD_K] bf16 input rows whose two best words in `b` are `row_a` and `row_b`:
/// row 0 puts `row_b` ahead by one bf16 step, row 1 ties them exactly, and row 2 puts `row_a` ahead by one bf16 step.
fn makeNearTieRows(b: Bank, row_a: c_int, row_b: c_int, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    const ids = [_]u32{ @intCast(row_a), @intCast(row_b), 0, 1, 2, 3, 4, 5 };
    const id_shape = [_]c_int{8};
    const idx = mlx.mlx_array_new_data(&ids, &id_shape, 1, .uint32);
    if (idx.ctx == null) return error.MlxError;
    defer _ = mlx.mlx_array_free(idx);
    const w8 = try takeContig0(b.w, idx, s);
    defer _ = mlx.mlx_array_free(w8);
    const s8 = try takeContig0(b.sc, idx, s);
    defer _ = mlx.mlx_array_free(s8);
    const b8 = try takeContig0(b.bi, idx, s);
    defer _ = mlx.mlx_array_free(b8);
    try evalAll(&[_]mlx.mlx_array{ w8, s8, b8 });

    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_dequantize(
        &deq,
        w8,
        s8,
        b8,
        mlx.mlx_optional_int.some(@intCast(GS)),
        mlx.mlx_optional_int.some(4),
        "affine",
        .{ .ctx = null },
        .{ .value = .float32, .has_value = true },
        s,
    ));
    try mlx.check(mlx.mlx_array_eval(deq));
    const wf = mlx.mlx_array_data_float32(deq) orelse return error.TestUnexpectedResult;
    const k_usize: usize = @intCast(HEAD_K);
    const gs_usize: usize = @intCast(GS);
    const wa = wf[0..k_usize];
    const wb = wf[k_usize .. 2 * k_usize];

    var base: [k_usize]f32 = undefined;
    var diff: [k_usize]f32 = undefined;
    var max_abs: f32 = 0.0;
    var g: usize = 0;
    while (g < k_usize) : (g += gs_usize) {
        var ma: f32 = 0.0;
        var mb: f32 = 0.0;
        for (0..gs_usize) |j| {
            ma += wa[g + j];
            mb += wb[g + j];
        }
        ma /= @as(f32, @floatFromInt(GS));
        mb /= @as(f32, @floatFromInt(GS));
        for (0..gs_usize) |j| {
            const ca = wa[g + j] - ma;
            const cb = wb[g + j] - mb;
            base[g + j] = ca + cb;
            diff[g + j] = ca - cb;
            max_abs = @max(max_abs, @abs(base[g + j]));
        }
    }
    const scale: f32 = if (max_abs > 0.0) 0.08 / max_abs else 1.0;

    const PairEval = struct {
        const Bracket = struct { lo: f32, hi: f32 };
        base: *const [k_usize]f32,
        diff: *const [k_usize]f32,
        scale: f32,
        w8: mlx.mlx_array,
        s8: mlx.mlx_array,
        b8: mlx.mlx_array,
        s: mlx.mlx_stream,

        fn buildX(self: @This(), t: f32) !mlx.mlx_array {
            var buf: [k_usize]f32 = undefined;
            for (&buf, 0..) |*v, i| v.* = (self.base[i] + t * self.diff[i]) * self.scale;
            const shape = [_]c_int{ 1, 1, HEAD_K };
            const xf = mlx.mlx_array_new_data(&buf, &shape, 3, .float32);
            if (xf.ctx == null) return error.MlxError;
            defer _ = mlx.mlx_array_free(xf);
            var xb = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(xb);
            try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, self.s));
            try mlx.check(mlx.mlx_array_eval(xb));
            return xb;
        }

        fn delta(self: @This(), t: f32) !i32 {
            const xb = try self.buildX(t);
            defer _ = mlx.mlx_array_free(xb);
            var y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_quantized_matmul(
                &y,
                xb,
                self.w8,
                self.s8,
                self.b8,
                true,
                mlx.mlx_optional_int.some(@intCast(GS)),
                mlx.mlx_optional_int.some(4),
                "affine",
                self.s,
            ));
            try mlx.check(mlx.mlx_array_eval(y));
            const d = mlx.mlx_array_data_bfloat16(y) orelse return error.TestUnexpectedResult;
            return bf16Order(d[0]) - bf16Order(d[1]);
        }

        fn bsearch(self: @This(), target: i32) !Bracket {
            var lo: f32 = -0.5;
            var hi: f32 = 0.5;
            for (0..28) |_| {
                const mid = 0.5 * (lo + hi);
                if (try self.delta(mid) < target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return .{ .lo = lo, .hi = hi };
        }
        fn findDelta(self: @This(), center: f32, want: i32) !f32 {
            if (try self.delta(center) == want) return center;
            for ([_]f32{ 1e-5, 5e-5, 2e-4, 1e-3, 5e-3 }) |step| {
                var k: i32 = -16;
                while (k <= 16) : (k += 1) {
                    const t = center + @as(f32, @floatFromInt(k)) * step;
                    if (try self.delta(t) == want) return t;
                }
            }
            return error.TestUnexpectedResult;
        }
    };

    const pe = PairEval{ .base = &base, .diff = &diff, .scale = scale, .w8 = w8, .s8 = s8, .b8 = b8, .s = s };
    const b0 = try pe.bsearch(0);
    const b1 = try pe.bsearch(1);
    const t_neg = try pe.findDelta(b0.lo, -1);
    const t_eq = try pe.findDelta(if (try pe.delta(b0.hi) == 0) b0.hi else b1.lo, 0);
    const t_pos = try pe.findDelta(b1.hi, 1);

    var rows: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    errdefer for (rows) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    rows[0] = try pe.buildX(t_neg);
    rows[1] = try pe.buildX(t_eq);
    rows[2] = try pe.buildX(t_pos);
    return rows;
}

fn evalHead(model: *xfm.Transformer, x: mlx.mlx_array) !mlx.mlx_array {
    return model.lmHeadForDraft(x);
}

fn checkHeadBlock(
    model: *xfm.Transformer,
    x: mlx.mlx_array,
    m: c_int,
    n_words: c_int,
    latin_idx: mlx.mlx_array,
    tally: *bit_identity.Bf16Tally,
    adverse: bool,
    s: mlx.mlx_stream,
    expected_gaps: ?[]const i32,
) !void {
    setHeadServed(true, adverse);
    const before = counts();
    const got = try model.lmHeadForDraft(x);
    defer _ = mlx.mlx_array_free(got);
    try evalAll(&[_]mlx.mlx_array{got});
    const mv = moved(before, counts());
    if (!std.meta.eql(servedWant(n_words, HEAD_K), mv)) {
        printMoved("head-read-once", n_words, HEAD_K, m, mv);
        return error.TestUnexpectedResult;
    }

    setHeadServed(true, false);
    var r: c_int = 0;
    while (r < m) : (r += 1) {
        const xr = try sliceRow3(x, r, HEAD_K, s);
        defer _ = mlx.mlx_array_free(xr);
        try evalAll(&[_]mlx.mlx_array{xr});
        const rb = counts();
        const ref = try model.lmHeadForDraft(xr);
        defer _ = mlx.mlx_array_free(ref);
        try evalAll(&[_]mlx.mlx_array{ref});
        const rm = moved(rb, counts());
        var stock_want = zeroCounts();
        stock_want.stock = 1;
        if (!std.meta.eql(stock_want, rm)) {
            printMoved("head-read-once one-row ref", n_words, HEAD_K, 1, rm);
            return error.TestUnexpectedResult;
        }

        const gr = try sliceRow3(got, r, HEAD_VOCAB, s);
        defer _ = mlx.mlx_array_free(gr);
        const pick_got = try argmaxWord(gr, s);
        const pick_ref = try argmaxWord(ref, s);
        try std.testing.expectEqual(pick_ref, pick_got);
        if (expected_gaps) |gaps| {
            const tt = try topTwoOf(ref);
            try std.testing.expectEqual(gaps[@intCast(r)], tt.gap);
            try std.testing.expectEqual(tt.best_id, pick_ref);
        }

        if (latin_idx.ctx != null) {
            try expectArrayEqual(gr, ref, s);
            const gk = try takeLastAxis(gr, latin_idx, s);
            defer _ = mlx.mlx_array_free(gk);
            const rk = try takeLastAxis(ref, latin_idx, s);
            defer _ = mlx.mlx_array_free(rk);
            try tally.add(gk, rk, s);
        } else {
            try tally.add(gr, ref, s);
        }
    }
}

test "head read once: both word-head shapes at 2 and 3 rows match one-row decode bit for bit through the engine head, including near-tie and equal top words" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const saved = HeadTestState.save();
    defer saved.restore();
    var prng = std.Random.DefaultPrng.init(0x4EAD1);
    const rnd = prng.random();

    for (HEAD_SHAPES) |sh| {
        const latin_idx: mlx.mlx_array = if (sh.latin) try headKeepIdx(alloc, sh.n) else .{};
        defer if (latin_idx.ctx != null) {
            _ = mlx.mlx_array_free(latin_idx);
        };

        for ([_]c_int{ 2, 3 }) |m| {
            var b = try bankWith(rnd, sh.n, HEAD_K, 4, GS, s);
            defer freeBank(b);
            var model = headTransformer(s, b, 4, GS, latin_idx);

            // Two distinct words, including the last word of the head (the partial pull-back tile for 162,489).
            const tie_rows = try makeNearTieRows(b, 17, sh.n - 1, s);
            defer for (tie_rows) |a| {
                _ = mlx.mlx_array_free(a);
            };

            var tally = bit_identity.Bf16Tally{};
            if (m == 3) {
                const tie3 = try concatAxis1(&[_]mlx.mlx_array{ tie_rows[0], tie_rows[1], tie_rows[2] }, s);
                defer _ = mlx.mlx_array_free(tie3);
                try checkHeadBlock(&model, tie3, 3, sh.n, latin_idx, &tally, false, s, &[_]i32{ 1, 0, 1 });
            } else {
                const tie2a = try concatAxis1(&[_]mlx.mlx_array{ tie_rows[0], tie_rows[1] }, s);
                defer _ = mlx.mlx_array_free(tie2a);
                const tie2b = try concatAxis1(&[_]mlx.mlx_array{ tie_rows[1], tie_rows[2] }, s);
                defer _ = mlx.mlx_array_free(tie2b);
                try checkHeadBlock(&model, tie2a, 2, sh.n, latin_idx, &tally, false, s, &[_]i32{ 1, 0 });
                try checkHeadBlock(&model, tie2b, 2, sh.n, latin_idx, &tally, true, s, &[_]i32{ 0, 1 });
            }

            var call_i: usize = 0;
            while (call_i < 2 or tally.elements < bit_identity.MIN_ELEMENTS) : (call_i += 1) {
                if (call_i == 1) {
                    const nb = try bankWith(rnd, sh.n, HEAD_K, 4, GS, s);
                    freeBank(b);
                    b = nb;
                    model = headTransformer(s, b, 4, GS, latin_idx);
                }
                const x = try randBf16(rnd, &[_]c_int{ 1, m, HEAD_K }, -1.0, 1.0, s);
                defer _ = mlx.mlx_array_free(x);
                try evalAll(&[_]mlx.mlx_array{x});
                try checkHeadBlock(&model, x, m, sh.n, latin_idx, &tally, call_i % 2 == 1, s, null);
            }
            var label_buf: [64]u8 = undefined;
            const label = try std.fmt.bufPrint(&label_buf, "head read once n={d} k={d} rows={d}", .{ sh.n, HEAD_K, m });
            try tally.expectIdentical(label);
        }
    }
}

test "head read once: switch off, one row, four rows, other group sizes, other bit widths, non-verify, non-MoE, decode lanes, and shortlist do not run the read-once kernel" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const saved = HeadTestState.save();
    defer saved.restore();
    var prng = std.Random.DefaultPrng.init(0x4EAD2);
    const rnd = prng.random();

    const x1 = try randBf16(rnd, &[_]c_int{ 1, 1, HEAD_K }, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(x1);
    const x2 = try randBf16(rnd, &[_]c_int{ 1, 2, HEAD_K }, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(x2);
    const x3 = try randBf16(rnd, &[_]c_int{ 1, 3, HEAD_K }, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(x3);
    const x4 = try randBf16(rnd, &[_]c_int{ 1, 4, HEAD_K }, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(x4);
    try evalAll(&[_]mlx.mlx_array{ x1, x2, x3, x4 });

    var stock_want = zeroCounts();
    stock_want.stock = 1;

    // A trunk projection stays on the served multi-row kernel when only the head switch is off.
    const trunk_b = try bankWith(rnd, 8192, HEAD_K, 4, GS, s);
    defer freeBank(trunk_b);
    setHeadServed(false, false);
    disableManualMultiRowOverrides();
    {
        const before = counts();
        const y = try project(x3, trunk_b, s);
        defer _ = mlx.mlx_array_free(y);
        try evalAll(&[_]mlx.mlx_array{y});
        const mv = moved(before, counts());
        if (!std.meta.eql(servedWant(8192, HEAD_K), mv)) {
            printMoved("head-off trunk", 8192, HEAD_K, 3, mv);
            return error.TestUnexpectedResult;
        }
    }

    for (HEAD_SHAPES) |sh| {
        const latin_idx: mlx.mlx_array = if (sh.latin) try headKeepIdx(alloc, sh.n) else .{};
        defer if (latin_idx.ctx != null) {
            _ = mlx.mlx_array_free(latin_idx);
        };
        const b = try bankWith(rnd, sh.n, HEAD_K, 4, GS, s);
        defer freeBank(b);
        var model = headTransformer(s, b, 4, GS, latin_idx);

        // Switch off: 2 and 3 rows stay on stock qmv.
        setHeadServed(false, false);
        disableManualMultiRowOverrides();
        for ([_]mlx.mlx_array{ x2, x3 }) |x| {
            const before = counts();
            const y = try evalHead(&model, x);
            defer _ = mlx.mlx_array_free(y);
            try evalAll(&[_]mlx.mlx_array{y});
            const mv = moved(before, counts());
            if (!std.meta.eql(stock_want, mv)) {
                printMoved("switch off", sh.n, HEAD_K, mlx.getShape(x)[1], mv);
                return error.TestUnexpectedResult;
            }
        }

        // One row and four rows with the switch on: stock qmv, no read-once kernel.
        setHeadServed(true, false);
        disableManualMultiRowOverrides();
        for ([_]mlx.mlx_array{ x1, x4 }) |x| {
            const before = counts();
            const y = try evalHead(&model, x);
            defer _ = mlx.mlx_array_free(y);
            try evalAll(&[_]mlx.mlx_array{y});
            const mv = moved(before, counts());
            if (!std.meta.eql(stock_want, mv)) {
                printMoved("1 or 4 rows", sh.n, HEAD_K, mlx.getShape(x)[1], mv);
                return error.TestUnexpectedResult;
            }
        }

        // Plain forward (no drafter verify / prompt reading): no multi-row qmv dispatch.
        setHeadServed(true, false);
        disableManualMultiRowOverrides();
        xfm.row_exact_verify = false;
        {
            const before = counts();
            const y = try evalHead(&model, x3);
            defer _ = mlx.mlx_array_free(y);
            try evalAll(&[_]mlx.mlx_array{y});
            const mv = moved(before, counts());
            if (!noMultiRowRan(mv)) {
                printMoved("non-verify", sh.n, HEAD_K, 3, mv);
                return error.TestUnexpectedResult;
            }
        }

        // Non-MoE target with default switches: no multi-row qmv dispatch.
        if (std.c.getenv("LESTO_VERIFY_QMV_ROWS") == null and std.c.getenv("LESTO_VERIFY_ROW_QMM") == null) {
            xfm.row_exact_verify = true;
            xfm.row_exact_verify_moe = false;
            xfm.verify_qmv_rows_override = null;
            xfm.verify_row_qmm_override = null;
            xfm.decode_lanes_override = false;
            xfm.verify_head_read_once_override = true;
            disableManualMultiRowOverrides();
            const before = counts();
            const y = try evalHead(&model, x3);
            defer _ = mlx.mlx_array_free(y);
            try evalAll(&[_]mlx.mlx_array{y});
            const mv = moved(before, counts());
            if (!noMultiRowRan(mv)) {
                printMoved("non-MoE", sh.n, HEAD_K, 3, mv);
                return error.TestUnexpectedResult;
            }
        }

        // Decode-lanes setting: must not serve the head at 1 row or 3 rows.
        xfm.verify_row_qmm_override = true;
        xfm.row_exact_verify = true;
        xfm.row_exact_verify_moe = true;
        xfm.decode_lanes_override = true;
        xfm.verify_qmv_rows_override = false;
        xfm.verify_head_read_once_override = true;
        disableManualMultiRowOverrides();
        for ([_]mlx.mlx_array{ x1, x3 }) |x| {
            const before = counts();
            const y = try evalHead(&model, x);
            defer _ = mlx.mlx_array_free(y);
            try evalAll(&[_]mlx.mlx_array{y});
            const mv = moved(before, counts());
            if (!std.meta.eql(stock_want, mv)) {
                printMoved("decode-lanes", sh.n, HEAD_K, mlx.getShape(x)[1], mv);
                return error.TestUnexpectedResult;
            }
        }

        // 2-bit shortlist active on the Latin-script head: the shortlist stays on its own path, no read-once dispatch.
        if (sh.latin) {
            const b2 = try bankWith(rnd, sh.n, HEAD_K, 2, GS, s);
            defer freeBank(b2);
            model.head_shortlist_w = b2.w;
            model.head_shortlist_s = b2.sc;
            model.head_shortlist_b = b2.bi;
            model.head_shortlist_topk = 64;
            model.head_shortlist_bits = 4;
            model.head_shortlist_gs = GS;
            for ([_]bool{ true, false }) |wide_on| {
                setHeadServed(true, false);
                disableManualMultiRowOverrides();
                xfm.verify_row_head_override = true;
                xfm.head_wide_rows_override = wide_on;
                const before = counts();
                const y = try evalHead(&model, x3);
                defer _ = mlx.mlx_array_free(y);
                try evalAll(&[_]mlx.mlx_array{y});
                const mv = moved(before, counts());
                if (!noMultiRowRan(mv)) {
                    printMoved("shortlist", sh.n, HEAD_K, 3, mv);
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // Other group sizes (32 and 128 at 4 bits) and other bit widths (2 and 8 at group 64): no read-once kernel.
    const latin_n = xfm.VERIFY_HEAD_NS[1];
    const latin_idx = try headKeepIdx(alloc, latin_n);
    defer _ = mlx.mlx_array_free(latin_idx);
    const other_quants = [_]struct { bits: u32, gs: u32 }{
        .{ .bits = 4, .gs = 32 },
        .{ .bits = 4, .gs = 128 },
        .{ .bits = 2, .gs = 64 },
        .{ .bits = 8, .gs = 64 },
    };
    for (other_quants) |oq| {
        const b = try bankWith(rnd, latin_n, HEAD_K, oq.bits, oq.gs, s);
        defer freeBank(b);
        var model = headTransformer(s, b, oq.bits, oq.gs, latin_idx);
        setHeadServed(true, false);
        disableManualMultiRowOverrides();
        for ([_]mlx.mlx_array{ x2, x3 }) |x| {
            const before = counts();
            const y = try evalHead(&model, x);
            defer _ = mlx.mlx_array_free(y);
            try evalAll(&[_]mlx.mlx_array{y});
            const mv = moved(before, counts());
            if (!std.meta.eql(stock_want, mv)) {
                printMoved("other quant", latin_n, HEAD_K, mlx.getShape(x)[1], mv);
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "head read once real data: every group of three neighbouring input rows matches one-row decode bit for bit (HEAD_READ_ONCE_REAL)" {
    const dir_raw = std.c.getenv("HEAD_READ_ONCE_REAL") orelse {
        std.debug.print("skipped: HEAD_READ_ONCE_REAL is unset\n", .{});
        return error.SkipZigTest;
    };
    const dir_path = std.mem.span(dir_raw);
    if (dir_path.len == 0) {
        std.debug.print("skipped: HEAD_READ_ONCE_REAL is unset\n", .{});
        return error.SkipZigTest;
    }
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const io = std.testing.io;
    const file_alloc = std.heap.c_allocator;
    const saved = HeadTestState.save();
    defer saved.restore();

    const dir = if (std.fs.path.isAbsolute(dir_path))
        try std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const w_cols: c_int = @divExact(HEAD_K * 4, 32);
    const w_row_bytes: usize = @as(usize, @intCast(w_cols)) * @sizeOf(u32);
    const sb_cols: c_int = @divExact(HEAD_K, @as(c_int, GS));
    const in_row_bytes: usize = @as(usize, @intCast(HEAD_K)) * @sizeOf(u16);

    var n_words_usize: usize = 0;
    const w = blk: {
        const w_bytes = try dir.readFileAlloc(io, "weight.bin", file_alloc, .unlimited);
        defer file_alloc.free(w_bytes);
        if (w_bytes.len == 0 or w_bytes.len % w_row_bytes != 0) return error.InvalidHeadWeightSize;
        n_words_usize = w_bytes.len / w_row_bytes;
        const arr = mlx.mlx_array_new_data(w_bytes.ptr, &[_]c_int{ @intCast(n_words_usize), w_cols }, 2, .uint32);
        if (arr.ctx == null) return error.MlxError;
        break :blk arr;
    };
    defer _ = mlx.mlx_array_free(w);
    const n_words: c_int = @intCast(n_words_usize);

    const sb_expected = n_words_usize * @as(usize, @intCast(sb_cols)) * @sizeOf(u16);
    const sc = blk: {
        const sc_bytes = try dir.readFileAlloc(io, "scales.bin", file_alloc, .unlimited);
        defer file_alloc.free(sc_bytes);
        if (sc_bytes.len != sb_expected) return error.InvalidHeadScalesSize;
        const arr = mlx.mlx_array_new_data(sc_bytes.ptr, &[_]c_int{ n_words, sb_cols }, 2, .bfloat16);
        if (arr.ctx == null) return error.MlxError;
        break :blk arr;
    };
    defer _ = mlx.mlx_array_free(sc);

    const bi = blk: {
        const bi_bytes = try dir.readFileAlloc(io, "biases.bin", file_alloc, .unlimited);
        defer file_alloc.free(bi_bytes);
        if (bi_bytes.len != sb_expected) return error.InvalidHeadBiasesSize;
        const arr = mlx.mlx_array_new_data(bi_bytes.ptr, &[_]c_int{ n_words, sb_cols }, 2, .bfloat16);
        if (arr.ctx == null) return error.MlxError;
        break :blk arr;
    };
    defer _ = mlx.mlx_array_free(bi);

    var n_rows: c_int = 0;
    const inputs = blk: {
        const in_bytes = try dir.readFileAlloc(io, "inputs.bin", file_alloc, .unlimited);
        defer file_alloc.free(in_bytes);
        if (in_bytes.len == 0 or in_bytes.len % in_row_bytes != 0) return error.InvalidHeadInputsSize;
        n_rows = @intCast(in_bytes.len / in_row_bytes);
        if (n_rows < 3) return error.TooFewHeadInputRows;
        const arr = mlx.mlx_array_new_data(in_bytes.ptr, &[_]c_int{ 1, n_rows, HEAD_K }, 3, .bfloat16);
        if (arr.ctx == null) return error.MlxError;
        break :blk arr;
    };
    defer _ = mlx.mlx_array_free(inputs);

    try evalAll(&[_]mlx.mlx_array{ w, sc, bi, inputs });

    const latin_idx: mlx.mlx_array = if (n_words == xfm.VERIFY_HEAD_NS[0])
        .{}
    else if (n_words == xfm.VERIFY_HEAD_NS[1])
        try headKeepIdx(std.testing.allocator, n_words)
    else
        return error.UnsupportedHeadShape;
    defer if (latin_idx.ctx != null) {
        _ = mlx.mlx_array_free(latin_idx);
    };

    var model = headTransformer(s, .{ .w = w, .sc = sc, .bi = bi }, 4, GS, latin_idx);
    var tally = bit_identity.Bf16Tally{};
    var r: c_int = 0;
    while (r + 3 <= n_rows) : (r += 1) {
        var sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, inputs, &.{ 0, r, 0 }, 3, &.{ 1, r + 3, HEAD_K }, 3, &.{ 1, 1, 1 }, 3, s));
        var x3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x3);
        try mlx.check(mlx.mlx_contiguous(&x3, sl, false, s));
        try evalAll(&[_]mlx.mlx_array{x3});
        try checkHeadBlock(&model, x3, 3, n_words, latin_idx, &tally, false, s, null);
    }
    var label_buf: [96]u8 = undefined;
    const label = try std.fmt.bufPrint(&label_buf, "head read once real n={d} k={d} rows={d}", .{ n_words, HEAD_K, n_rows });
    try tally.expectIdentical(label);
}

