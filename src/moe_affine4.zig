//! MoE decode over 4-bit AFFINE expert banks (routed experts), read in
//! place: one dispatch for gate+up+SwiGLU across the top-k experts, one for down and the
//! score-weighted sum. The shape is `moe_fp4`'s: a simdgroup owns ROWS output rows and keeps
//! its 16 values of x in registers across them, loads are 8 bytes a lane, no threadgroup
//! memory, and the down kernel accumulates every expert of a token in registers. The affine
//! bias rides a per-group sum of x: `sum((s*q + b) * x) = s * dot(q, x) + b * sum(x)`.
//!
//! Gate-up race seam: `decodeRowsAct` runs its gate-up dispatch through `gateupRowsRun`, which offers the call to
//! `moe_gateup_race.zig`'s `gateupRowsRace` only while the test switch `race_override` is on (never in serving), and
//! otherwise dispatches `gateupRowsCurrent` (the row-exact gate-up kernel on the grid serving picks). The down dispatch is
//! the same either way.
//!
//! Down race seam: `decodeRowsAct` runs its down dispatch through `downredRowsRun`, which offers the call to
//! `moe_downred_race.zig`'s `downredRowsRace` only while the test switch `drrace_override` is on (never in serving), and
//! otherwise dispatches `downredRowsCurrent` (the row-exact down and reduce kernel). The gate-up dispatch is the same
//! either way.
const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const bit_identity = @import("bit_identity.zig");
const race = @import("moe_gateup_race.zig");
const drrace = @import("moe_downred_race.zig");

/// One output row a simdgroup: more rows share the x registers but their live state cuts occupancy.
const ROWS: c_int = 1;
const SGS: c_int = 2;

/// The down kernel at 4 output rows a simdgroup (one activation load serves four rows;
/// bit-exact, each row keeps its own sum order). Gate-up stays at ROWS. MLX_SERVE_MOE_DOWN_ROWS4_OFF=1 restores ROWS for down.
const MOE_DOWN_ROWS: c_int = 4;
var moe_down_rows4_off: ?bool = null;
var moe_down_rows4_logged = false;

fn moeDownRows4Off() bool {
    if (moe_down_rows4_off) |v| return v;
    const raw = std.c.getenv("MLX_SERVE_MOE_DOWN_ROWS4_OFF");
    moe_down_rows4_off = raw != null and raw.?[0] == '1';
    return moe_down_rows4_off.?;
}

/// The row-exact verify's gate-up kernel on the gather qmv's grid: (32, NT*TOPK, N/ROWS) with 4 simdgroups a
/// threadgroup, in place of (32, N/ROWS, NT*TOPK) with SGS. Only the grid axis a thread reads its row and its
/// (token, slot) from changes; every thread's arithmetic and sum order are GATEUP_ROWS_SOURCE's, so the output is
/// bit-identical (lab rows 175dr3vgu3, 175dr3vgs: -4.9% of the kernel's time at 3 tokens x top 8 on the M4 Pro).
/// On by default since lab row c19rel (its only callers are the multi-token MoE kernels of the row-exact verify, and the
/// output is the served grid's bit for bit); MLX_SERVE_GATEUP_ROWS_SWAP=0 keeps the served grid.
const GATEUP_ROWS_SWAP_SGS: c_int = 4;
var gateup_rows_swap_on: ?bool = null;
pub var gateup_rows_swap_override: ?bool = null;
var gateup_rows_swap_logged = false;

fn gateupRowsSwapOn() bool {
    if (gateup_rows_swap_override) |v| return v;
    if (gateup_rows_swap_on) |v| return v;
    gateup_rows_swap_on = gateupRowsSwapValue(std.c.getenv("MLX_SERVE_GATEUP_ROWS_SWAP"));
    return gateup_rows_swap_on.?;
}

/// The switch's value: on when unset or starting with '1'; off when empty, "0" or anything else.
fn gateupRowsSwapValue(raw: ?[*:0]const u8) bool {
    return raw == null or raw.?[0] == '1';
}

test "MLX_SERVE_GATEUP_ROWS_SWAP: on when unset or 1, off when empty or 0" {
    try testing.expect(gateupRowsSwapValue("1"));
    try testing.expect(gateupRowsSwapValue(null));
    try testing.expect(!gateupRowsSwapValue(""));
    try testing.expect(!gateupRowsSwapValue("0"));
}

/// Serving's switch for the row-exact gate-up's union grid (MLX_SERVE_GATEUP_ROWS_UNION, on by default: unset or exactly
/// "1" is on; empty, "0" or anything else is off), read once. Its only caller is the row-exact MoE verify
/// (`decodeRowsAct`), and the output is the current kernel's bit for bit, so the default changes no reply;
/// MLX_SERVE_GATEUP_ROWS_UNION=0 keeps the current kernel. While on, `gateupRowsRun` offers each call to the race hook's
/// kernel (`moe_gateup_race_kernel.zig`) with the union grid alone: an expert two rows picked is streamed once and
/// computed for both rows, each output bit-identical to `gateupRowsCurrent`; the kernel declines every shape but 2 and 3
/// rows at top 8 of Gemma 4 26B-A4B's gate-up in bf16 with the activation table, and those calls run the current kernel.
var gateup_rows_union_on: ?bool = null;
pub var gateup_rows_union_override: ?bool = null;
var gateup_rows_union_logged = false;
/// Calls the served union grid took since the process started; read by the tests.
pub var gateup_rows_union_taken: u64 = 0;

fn gateupRowsUnionOn() bool {
    if (gateup_rows_union_override) |v| return v;
    if (gateup_rows_union_on) |v| return v;
    gateup_rows_union_on = gateupRowsUnionValue(std.c.getenv("MLX_SERVE_GATEUP_ROWS_UNION"));
    return gateup_rows_union_on.?;
}

/// The switch's value: on when unset or exactly "1"; off when empty, "0" or anything else.
fn gateupRowsUnionValue(raw: ?[*:0]const u8) bool {
    const v = raw orelse return true;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

test "MLX_SERVE_GATEUP_ROWS_UNION: on when unset or exactly 1, off when empty, 0 or anything else" {
    try testing.expect(gateupRowsUnionValue("1"));
    try testing.expect(gateupRowsUnionValue(null));
    for ([_][*:0]const u8{ "", "0", "10", "true", " 1", "1 " }) |v| try testing.expect(!gateupRowsUnionValue(v));
    // the reader resolves through this function (whole line pinned)
    const src = @embedFile("moe_affine4.zig");
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "\n    gateup_rows_union_on = gateupRowsUnionValue(std.c.getenv(\"MLX_SERVE_GATEUP_ROWS_UNION\"));\n"));
}

/// One template argument of a custom kernel: its name and value.
pub const TmplArg = struct { [*:0]const u8, c_int };

const ROWS_GRID_SERVED = "const int row0 = int(thread_position_in_grid.y) * ROWS;\n" ++
    "const int t = int(thread_position_in_grid.z) / TOPK;\n" ++
    "const int e = int(thread_position_in_grid.z) % TOPK;\n";
const ROWS_GRID_SWAP = "const int row0 = int(thread_position_in_grid.z) * ROWS;\n" ++
    "const int t = int(thread_position_in_grid.y) / TOPK;\n" ++
    "const int e = int(thread_position_in_grid.y) % TOPK;\n";

/// `src` with its one served grid block replaced by the swapped one; a compile error unless the block occurs once.
fn swapRowsGrid(comptime src: []const u8) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(200_000);
        const i = std.mem.indexOf(u8, src, ROWS_GRID_SERVED) orelse @compileError("the served grid lines moved");
        if (std.mem.indexOfPos(u8, src, i + 1, ROWS_GRID_SERVED) != null) @compileError("the served grid lines occur twice");
        const out = src[0..i] ++ ROWS_GRID_SWAP ++ src[i + ROWS_GRID_SERVED.len ..];
        const z = out ++ [_]u8{0};
        return z[0..out.len :0];
    }
}

/// The header `makeKernel` puts before every kernel's source: the 16-value dot product of one lane's 8 bytes of weights.
pub const DOT16 =
    \\inline float mlxserve_a4_dot16(uint2 w, thread const float* x) {
    \\  float a = 0.0f, b = 0.0f;
    \\  for (int j = 0; j < 8; ++j) {
    \\    a += x[j] * float((w.x >> (4 * j)) & 0xFu);
    \\    b += x[8 + j] * float((w.y >> (4 * j)) & 0xFu);
    \\  }
    \\  return a + b;
    \\}
;

// grid (32, N/ROWS, TOPK + SE), threadgroup (32, SGS, 1): one token, slot e = its e-th expert;
// slots past TOPK are N-row slices of the ungated shared expert (`sg_*`/`su_*`, SE = its rows / N).
// GS >= 16 and 16 | GS, so a lane's 16 values share one scale and bias.
const GATEUP_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int row0 = int(thread_position_in_grid.y) * ROWS;
    \\const uint e = thread_position_in_grid.z;
    \\constexpr int KW2 = K / 16;
    \\constexpr int KG = K / GS;
    \\const bool sh = int(e) >= TOPK;
    \\const size_t row = sh ? size_t(int(e) - TOPK) * N + row0 : size_t(inds[e]) * N + row0;
    \\const device uint2* gw = (const device uint2*)(sh ? sg_q : wg_q) + row * KW2 + lane;
    \\const device uint2* uw = (const device uint2*)(sh ? su_q : wu_q) + row * KW2 + lane;
    \\const device T* gsc = sh ? sg_scales : g_scales;
    \\const device T* gbi = sh ? sg_biases : g_biases;
    \\const device T* usc = sh ? su_scales : u_scales;
    \\const device T* ubi = sh ? su_biases : u_biases;
    \\float ag[ROWS] = {0.0f};
    \\float au[ROWS] = {0.0f};
    \\for (int k = 0; k < K; k += 512) {
    \\  const int kk = k + int(lane) * 16;
    \\  if (kk < K) {
    \\    float xr[16];
    \\    float xs = 0.0f;
    \\    for (int i = 0; i < 16; ++i) { xr[i] = float(x[kk + i]); xs += xr[i]; }
    \\    const int gi = kk / GS;
    \\    for (int r = 0; r < ROWS; ++r) {
    \\      const size_t sg = (row + r) * KG + gi;
    \\      ag[r] += float(gsc[sg]) * mlxserve_a4_dot16(gw[r * KW2 + k / 16], xr) + float(gbi[sg]) * xs;
    \\      au[r] += float(usc[sg]) * mlxserve_a4_dot16(uw[r * KW2 + k / 16], xr) + float(ubi[sg]) * xs;
    \\    }
    \\  }
    \\}
    \\for (int r = 0; r < ROWS; ++r) {
    \\  const float g = simd_sum(ag[r]);
    \\  const float u = simd_sum(au[r]);
    \\  if (lane == 0) {
    \\    const T gt = T(g);
    \\    // ACT_TABLE 0: sigtab holds sigmoid, the epilogue is SwiGLU. 1: the table holds the activation
    \\    // itself (GELU-tanh for Gemma 4), as the chain's tableGateMul applies it.
    \\    y[size_t(e) * N + row0 + r] = (ACT_TABLE != 0 ? sigtab[as_type<ushort>(gt)] : (gt * sigtab[as_type<ushort>(gt)])) * T(u);
    \\  }
    \\}
;

// grid (32, H/ROWS, 1), threadgroup (32, SGS, 1): every expert's down row, weighted by its
// routing score, accumulated in the same registers. SHARED: the gated shared expert's output
// (`sdown`, gate logit `glog`) is added in the epilogue. SI > 0: the ungated shared expert's
// down row (`sd_*`, SI inputs after the routed activations) joins the sum at weight 1.
const DOWNRED_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int row0 = int(thread_position_in_grid.y) * ROWS;
    \\constexpr int KW2 = I / 16;
    \\constexpr int KG = I / GS;
    \\float acc[ROWS] = {0.0f};
    \\for (int e = 0; e < TOPK; ++e) {
    \\  const size_t row = size_t(inds[e]) * H + row0;
    \\  const device uint2* dw = (const device uint2*)wd_q + row * KW2 + lane;
    \\  const float sc = PES != 0 ? float(T(float(scores[e]) * float(pes[inds[e]]))) : float(scores[e]);
    \\  for (int k = 0; k < I; k += 512) {
    \\    const int kk = k + int(lane) * 16;
    \\    if (kk < I) {
    \\      float xr[16];
    \\      float xs = 0.0f;
    \\      for (int i = 0; i < 16; ++i) { xr[i] = float(act[size_t(e) * I + kk + i]); xs += xr[i]; }
    \\      const int gi = kk / GS;
    \\      for (int r = 0; r < ROWS; ++r) {
    \\        const size_t sg = (row + r) * KG + gi;
    \\        acc[r] += sc * (float(d_scales[sg]) * mlxserve_a4_dot16(dw[r * KW2 + k / 16], xr) + float(d_biases[sg]) * xs);
    \\      }
    \\    }
    \\  }
    \\}
    \\if (SI > 0) {
    \\  constexpr int SW2 = SI / 16;
    \\  constexpr int SG = SI / GS;
    \\  const device uint2* sw = (const device uint2*)sd_q + size_t(row0) * SW2 + lane;
    \\  for (int k = 0; k < SI; k += 512) {
    \\    const int kk = k + int(lane) * 16;
    \\    if (kk < SI) {
    \\      float xr[16];
    \\      float xs = 0.0f;
    \\      for (int i = 0; i < 16; ++i) { xr[i] = float(act[size_t(TOPK) * I + kk + i]); xs += xr[i]; }
    \\      const int gi = kk / GS;
    \\      for (int r = 0; r < ROWS; ++r) {
    \\        const size_t sg = size_t(row0 + r) * SG + gi;
    \\        acc[r] += float(sd_scales[sg]) * mlxserve_a4_dot16(sw[r * SW2 + k / 16], xr) + float(sd_biases[sg]) * xs;
    \\      }
    \\    }
    \\  }
    \\}
    \\for (int r = 0; r < ROWS; ++r) {
    \\  const float v = simd_sum(acc[r]);
    \\  if (lane == 0) {
    \\    T out = T(v);
    \\    if (SHARED != 0) {
    \\      // The gated shared expert joins as the chain does it: sigmoid in T (MLX's Sigmoid op), the
    \\      // product rounded to T, the sum rounded to T.
    \\      const T gl = glog[0];
    \\      auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
    \\      const T sig = (gl < 0) ? sy : 1 - sy;
    \\      const T gated = T(float(sig) * float(sdown[row0 + r]));
    \\      out = T(float(out) + float(gated));
    \\    }
    \\    y[row0 + r] = out;
    \\  }
    \\}
;

// Row-exact verify: GATEUP_SOURCE for NT tokens in one dispatch. grid (32, N/ROWS, NT*TOPK), TOPK the widest
// token's count; token t = z / TOPK owns slots t*TOPK .. t*TOPK + ks[t] - 1 and skips the rest. Per (token, slot,
// row) the arithmetic is GATEUP_SOURCE's (same loads, same order), so each token's activations are bit-identical to
// its one-token dispatch. No ungated shared expert (SE = 0).
const GATEUP_ROWS_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int row0 = int(thread_position_in_grid.y) * ROWS;
    \\const int t = int(thread_position_in_grid.z) / TOPK;
    \\const int e = int(thread_position_in_grid.z) % TOPK;
    \\if (e >= int(ks[t])) return;
    \\constexpr int KW2 = K / 16;
    \\constexpr int KG = K / GS;
    \\const size_t row = size_t(inds[size_t(t) * TOPK + e]) * N + row0;
    \\const device uint2* gw = (const device uint2*)wg_q + row * KW2 + lane;
    \\const device uint2* uw = (const device uint2*)wu_q + row * KW2 + lane;
    \\const device T* xt = x + size_t(t) * K;
    \\float ag[ROWS] = {0.0f};
    \\float au[ROWS] = {0.0f};
    \\for (int k = 0; k < K; k += 512) {
    \\  const int kk = k + int(lane) * 16;
    \\  if (kk < K) {
    \\    float xr[16];
    \\    float xs = 0.0f;
    \\    for (int i = 0; i < 16; ++i) { xr[i] = float(xt[kk + i]); xs += xr[i]; }
    \\    const int gi = kk / GS;
    \\    for (int r = 0; r < ROWS; ++r) {
    \\      const size_t sg = (row + r) * KG + gi;
    \\      ag[r] += float(g_scales[sg]) * mlxserve_a4_dot16(gw[r * KW2 + k / 16], xr) + float(g_biases[sg]) * xs;
    \\      au[r] += float(u_scales[sg]) * mlxserve_a4_dot16(uw[r * KW2 + k / 16], xr) + float(u_biases[sg]) * xs;
    \\    }
    \\  }
    \\}
    \\for (int r = 0; r < ROWS; ++r) {
    \\  const float g = simd_sum(ag[r]);
    \\  const float u = simd_sum(au[r]);
    \\  if (lane == 0) {
    \\    const T gt = T(g);
    \\    y[(size_t(t) * TOPK + e) * N + row0 + r] = (ACT_TABLE != 0 ? sigtab[as_type<ushort>(gt)] : (gt * sigtab[as_type<ushort>(gt)])) * T(u);
    \\  }
    \\}
;

// Row-exact verify: DOWNRED_SOURCE for NT tokens. grid (32, H/ROWS, NT): token t sums its own ks[t] experts in
// slot order, then adds its gated shared expert (`sdown` row t, `glog[t]`), as DOWNRED_SOURCE does for one token.
const DOWNRED_ROWS_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int row0 = int(thread_position_in_grid.y) * ROWS;
    \\const int t = int(thread_position_in_grid.z);
    \\const int kt = int(ks[t]);
    \\constexpr int KW2 = I / 16;
    \\constexpr int KG = I / GS;
    \\float acc[ROWS] = {0.0f};
    \\for (int e = 0; e < kt; ++e) {
    \\  const uint ie = inds[size_t(t) * TOPK + e];
    \\  const size_t row = size_t(ie) * H + row0;
    \\  const device uint2* dw = (const device uint2*)wd_q + row * KW2 + lane;
    \\  const float sc = PES != 0 ? float(T(float(scores[size_t(t) * TOPK + e]) * float(pes[ie]))) : float(scores[size_t(t) * TOPK + e]);
    \\  const device T* at = act + (size_t(t) * TOPK + e) * I;
    \\  for (int k = 0; k < I; k += 512) {
    \\    const int kk = k + int(lane) * 16;
    \\    if (kk < I) {
    \\      float xr[16];
    \\      float xs = 0.0f;
    \\      for (int i = 0; i < 16; ++i) { xr[i] = float(at[kk + i]); xs += xr[i]; }
    \\      const int gi = kk / GS;
    \\      for (int r = 0; r < ROWS; ++r) {
    \\        const size_t sg = (row + r) * KG + gi;
    \\        acc[r] += sc * (float(d_scales[sg]) * mlxserve_a4_dot16(dw[r * KW2 + k / 16], xr) + float(d_biases[sg]) * xs);
    \\      }
    \\    }
    \\  }
    \\}
    \\for (int r = 0; r < ROWS; ++r) {
    \\  const float v = simd_sum(acc[r]);
    \\  if (lane == 0) {
    \\    T out = T(v);
    \\    if (SHARED != 0) {
    \\      const T gl = glog[t];
    \\      auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
    \\      const T sig = (gl < 0) ? sy : 1 - sy;
    \\      const T gated = T(float(sig) * float(sdown[size_t(t) * H + row0 + r]));
    \\      out = T(float(out) + float(gated));
    \\    }
    \\    y[size_t(t) * H + row0 + r] = out;
    \\  }
    \\}
;

const GATEUP_ROWS_SWAP_SOURCE = swapRowsGrid(GATEUP_ROWS_SOURCE);

var gateup_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gateup_rows_swap_kernel: ?mlx.mlx_fast_metal_kernel = null;
var downred_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rows_engaged = false;

/// Per-token shared expert for `decodeRowsAct`: `down` [NT, hidden], `logit` [NT], both in x's dtype.
pub const SharedRows = struct { down: mlx.mlx_array, logit: mlx.mlx_array };

/// Swapped-grid gate-up dispatches since the process started (each `gateupRowsAct` with `swap`); read by the tests.
var gateup_rows_swap_dispatches: u64 = 0;

/// The row-exact gate-up activations [NT*TOPK, inter] in one dispatch, on the served grid or, with `swap`, the swapped
/// one (the caller checks NT*TOPK % GATEUP_ROWS_SWAP_SGS == 0). Slots past a token's count are left unwritten.
fn gateupRowsAct(s: mlx.mlx_stream, x: mlx.mlx_array, bound: Views, inds: mlx.mlx_array, ks: mlx.mlx_array, sigtab: mlx.mlx_array, nt: c_int, topk: c_int, inter: c_int, hidden: c_int, gs: c_int, act_table: bool, dt: mlx.mlx_dtype, swap: bool) !mlx.mlx_array {
    const ins = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "ks", "sigtab" };
    const gu_in = [_]mlx.mlx_array{ x, bound.gate.w, bound.gate.s, bound.gate.b, bound.up.w, bound.up.s, bound.up.b, inds, ks, sigtab };
    const gu_tmpl = [_]TmplArg{ .{ "K", hidden }, .{ "N", inter }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "ACT_TABLE", @intFromBool(act_table) } };
    if (!swap) {
        if (gateup_rows_kernel == null) gateup_rows_kernel = try makeKernel("mlxserve_moe_a4_gateup_rows", &ins, GATEUP_ROWS_SOURCE);
        return apply(gateup_rows_kernel.?, &gu_in, &.{ nt * topk, inter }, dt, .{ 32, @divExact(inter, ROWS), nt * topk }, ROWS, &gu_tmpl, s);
    }
    if (gateup_rows_swap_kernel == null) gateup_rows_swap_kernel = try makeKernel("mlxserve_moe_a4_gateup_rows_swap", &ins, GATEUP_ROWS_SWAP_SOURCE);
    const a = try applyTg(gateup_rows_swap_kernel.?, &gu_in, &.{ nt * topk, inter }, dt, .{ 32, nt * topk, @divExact(inter, ROWS) }, GATEUP_ROWS_SWAP_SGS, ROWS, &gu_tmpl, s);
    gateup_rows_swap_dispatches += 1;
    if (!gateup_rows_swap_logged) {
        gateup_rows_swap_logged = true;
        log.info("[gateup-rows-swap] swapped gate-up grid engaged: tokens={d} topk={d} simdgroups={d}\n", .{ nt, topk, GATEUP_ROWS_SWAP_SGS });
    }
    return a;
}

/// The three changes a gate-up race version may make, one flag each (`moe_gateup_race.zig` says what each one means).
/// The hook receives the subset a call may use; the test switch `race_ideas` sets it.
pub const RaceIdeas = struct { rows2: bool = false, wide_loads: bool = false, union_grid: bool = false };

/// Every input of one row-exact gate-up dispatch, all borrowed (the callee frees none of them and writes none of them).
pub const GateupRowsIn = struct {
    s: mlx.mlx_stream,
    /// [nt, hidden] in `dt`, the rows' expert inputs (row t is token t).
    x: mlx.mlx_array,
    /// Gate and up banks: `w` [E, inter, hidden / 8] uint32 (4-bit, 8 values a word, low nibble first), `s` and `b`
    /// [E, inter, hidden / gs] in `dt`. A bank may be a one-expert view whose buffer is the whole bank (`bindViews`):
    /// expert e's rows are addressed from the buffer pointer, never bounded by the array's shape.
    gate: Bank,
    up: Bank,
    /// [nt, topk] uint32: row t's experts in slots 0 .. ks_host[t] - 1, distinct within a row; slots at or past ks_host[t]
    /// hold anything (an index past the bank included) and are never read.
    inds: mlx.mlx_array,
    /// [nt] uint32 on the device, equal to `ks_host`.
    ks: mlx.mlx_array,
    /// Each row's expert count, 1 .. topk.
    ks_host: []const u32,
    /// [65536] in `dt`: indexed by a gate value's 16-bit pattern; act_table: the activation itself, else the sigmoid.
    sigtab: mlx.mlx_array,
    nt: c_int,
    topk: c_int,
    inter: c_int,
    hidden: c_int,
    gs: c_int,
    act_table: bool,
    dt: mlx.mlx_dtype,
};

/// The current gate-up dispatch: `gateupRowsAct` on the grid serving picks (the swapped grid when its switch is on and
/// nt * topk tiles it). Returns [nt * topk, inter] in `dt`; slot t * topk + e for e < ks_host[t] holds row t's expert
/// e activations, the other slots are left unwritten.
pub fn gateupRowsCurrent(in: *const GateupRowsIn) !mlx.mlx_array {
    const swap = gateupRowsSwapOn() and @rem(in.nt * in.topk, GATEUP_ROWS_SWAP_SGS) == 0;
    // gateupRowsAct reads only the gate and up banks of its views
    const bound = Views{ .gate = in.gate, .up = in.up, .down = in.gate };
    return gateupRowsAct(in.s, in.x, bound, in.inds, in.ks, in.sigtab, in.nt, in.topk, in.inter, in.hidden, in.gs, in.act_table, in.dt, swap);
}

/// Test switch for the gate-up race: while on, `gateupRowsRun` offers each call to `race.gateupRowsRace` with the ideas in
/// `race_ideas`. Off in serving; only the race's identity test and timing ubench (`moe_gateup_race_ubench.zig`) set it.
pub var race_override: bool = false;
pub var race_ideas: RaceIdeas = .{};
/// Calls the race hook took and declined since the process started; read by the tests.
pub var race_taken: u64 = 0;
pub var race_declined: u64 = 0;

/// The gate-up dispatch of `decodeRowsAct`: the race hook when the test switch is on and it takes the call (with the
/// test's ideas), else the race hook's kernel with the union grid alone when serving's MLX_SERVE_GATEUP_ROWS_UNION is on
/// and it takes the call, else `gateupRowsCurrent`.
pub fn gateupRowsRun(in: *const GateupRowsIn) !mlx.mlx_array {
    if (race_override) {
        if (try race.gateupRowsRace(in, race_ideas)) |a| {
            race_taken += 1;
            return a;
        }
        race_declined += 1;
    } else if (gateupRowsUnionOn()) {
        if (try race.gateupRowsRace(in, .{ .union_grid = true })) |a| {
            gateup_rows_union_taken += 1;
            if (!gateup_rows_union_logged) {
                gateup_rows_union_logged = true;
                log.info("[gateup-rows-union] a {d}-row block's MoE gate-up runs the union grid (MLX_SERVE_GATEUP_ROWS_UNION=0 restores the current kernel)\n", .{in.nt});
            }
            return a;
        }
    }
    return gateupRowsCurrent(in);
}

/// The three changes a down race version may make, one flag each (`moe_downred_race.zig` says what each one means).
/// The hook receives the subset a call may use; the test switch `drrace_ideas` sets it.
pub const DownRaceIdeas = struct { union_rows: bool = false, split_slots: bool = false, wide_loads: bool = false };

/// Every input of one row-exact down dispatch, all borrowed (the callee frees none of them and writes none of them).
pub const DownredRowsIn = struct {
    s: mlx.mlx_stream,
    /// [nt * topk, inter] in `dt`: row t * topk + e holds row t's slot-e activations for e < ks_host[t]; the other rows
    /// hold anything and are never read.
    act: mlx.mlx_array,
    /// Down bank: `w` [E, hidden, inter / 8] uint32 (4-bit, 8 values a word, low nibble first), `s` and `b`
    /// [E, hidden, inter / gs] in `dt`. It may be a one-expert view whose buffer is the whole bank (`bindViews`): expert
    /// e's rows are addressed from the buffer pointer, never bounded by the array's shape.
    down: Bank,
    /// [nt, topk] uint32: row t's experts in slots 0 .. ks_host[t] - 1, distinct within a row; slots at or past ks_host[t]
    /// hold anything (an index past the bank included) and are never read.
    inds: mlx.mlx_array,
    /// [nt] uint32 on the device, equal to `ks_host`.
    ks: mlx.mlx_array,
    /// Each row's expert count, 1 .. topk.
    ks_host: []const u32,
    /// [nt, topk] in `dt`: row t's routing score of each slot.
    scores: mlx.mlx_array,
    /// [E] in `dt`, the per-expert scale folded into each score (`T(score * pes[expert])`), or null.
    pes: ?mlx.mlx_array,
    /// The gated shared expert's output [nt, hidden] and gate logit [nt], added in the epilogue, or null.
    shared: ?SharedRows,
    nt: c_int,
    topk: c_int,
    inter: c_int,
    hidden: c_int,
    gs: c_int,
    dt: mlx.mlx_dtype,
};

/// The current down dispatch: `DOWNRED_ROWS_SOURCE` at MOE_DOWN_ROWS output rows a simdgroup (ROWS when its switch is
/// off or hidden does not tile), grid (32, hidden / rows, nt). Returns [nt, hidden] in `dt`.
pub fn downredRowsCurrent(in: *const DownredRowsIn) !mlx.mlx_array {
    if (downred_rows_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "wd_q", "d_scales", "d_biases", "inds", "ks", "scores", "pes", "sdown", "glog" };
        downred_rows_kernel = try makeKernel("mlxserve_moe_a4_downred_rows", &ins, DOWNRED_ROWS_SOURCE);
    }
    const dr: c_int = if (!moeDownRows4Off() and @rem(in.hidden, MOE_DOWN_ROWS * SGS) == 0) MOE_DOWN_ROWS else ROWS;
    const sh = in.shared orelse SharedRows{ .down = in.scores, .logit = in.scores };
    return apply(downred_rows_kernel.?, &.{ in.act, in.down.w, in.down.s, in.down.b, in.inds, in.ks, in.scores, in.pes orelse in.scores, sh.down, sh.logit }, &.{ in.nt, in.hidden }, in.dt, .{ 32, @divExact(in.hidden, dr), in.nt }, dr, &.{ .{ "I", in.inter }, .{ "H", in.hidden }, .{ "GS", in.gs }, .{ "TOPK", in.topk }, .{ "SHARED", @intFromBool(in.shared != null) }, .{ "PES", @intFromBool(in.pes != null) } }, in.s);
}

/// Test switch for the down race: while on, `downredRowsRun` offers each call to `drrace.downredRowsRace` with the ideas
/// in `drrace_ideas`. Off in serving; only the race's identity test and timing ubench (`moe_downred_race_ubench.zig`)
/// set it.
pub var drrace_override: bool = false;
pub var drrace_ideas: DownRaceIdeas = .{};
/// Calls the race hook took and declined since the process started; read by the tests.
pub var drrace_taken: u64 = 0;
pub var drrace_declined: u64 = 0;

/// Serving's switch for the row-exact down's split slots (MLX_SERVE_DOWNRED_ROWS_SPLIT, on by default: unset or exactly
/// "1" is on; empty, "0" or anything else is off), read once. Its only caller is the row-exact MoE verify
/// (`decodeRowsAct`), and the output is the current kernel's bit for bit, so the default changes no reply;
/// MLX_SERVE_DOWNRED_ROWS_SPLIT=0 keeps the current kernel. While on, `downredRowsRun` offers each call to the down race
/// hook's kernel (`moe_downred_race_kernel.zig`) with split_slots alone: a row's 8 slots spread over 11 simdgroups of
/// one threadgroup, their products added in slot order, each output bit-identical to `downredRowsCurrent`; the kernel
/// declines every shape but full top-8 rows at 2 and 3 rows of Gemma 4 26B-A4B's down in bf16 with the per-expert scale
/// and no shared expert, and those calls run the current kernel.
var downred_rows_split_on: ?bool = null;
pub var downred_rows_split_override: ?bool = null;
var downred_rows_split_logged = false;
/// Calls the served split-slots kernel took since the process started; read by the tests.
pub var downred_rows_split_taken: u64 = 0;

fn downredRowsSplitOn() bool {
    if (downred_rows_split_override) |v| return v;
    if (downred_rows_split_on) |v| return v;
    downred_rows_split_on = downredRowsSplitValue(std.c.getenv("MLX_SERVE_DOWNRED_ROWS_SPLIT"));
    return downred_rows_split_on.?;
}

/// The switch's value: on when unset or exactly "1"; off when empty, "0" or anything else.
fn downredRowsSplitValue(raw: ?[*:0]const u8) bool {
    const v = raw orelse return true;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

test "MLX_SERVE_DOWNRED_ROWS_SPLIT: on when unset or exactly 1, off when empty, 0 or anything else" {
    try testing.expect(downredRowsSplitValue("1"));
    try testing.expect(downredRowsSplitValue(null));
    for ([_][*:0]const u8{ "", "0", "10", "true", " 1", "1 " }) |v| try testing.expect(!downredRowsSplitValue(v));
    // the reader resolves through this function (whole line pinned)
    const src = @embedFile("moe_affine4.zig");
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "\n    downred_rows_split_on = downredRowsSplitValue(std.c.getenv(\"MLX_SERVE_DOWNRED_ROWS_SPLIT\"));\n"));
}

/// The down dispatch of `decodeRowsAct`: the race hook when the test switch is on and it takes the call (with the test's
/// ideas), else the race hook's kernel with split_slots alone when serving's MLX_SERVE_DOWNRED_ROWS_SPLIT is on and it
/// takes the call, else `downredRowsCurrent`.
pub fn downredRowsRun(in: *const DownredRowsIn) !mlx.mlx_array {
    if (drrace_override) {
        if (try drrace.downredRowsRace(in, drrace_ideas)) |a| {
            drrace_taken += 1;
            return a;
        }
        drrace_declined += 1;
    } else if (downredRowsSplitOn()) {
        if (try drrace.downredRowsRace(in, .{ .split_slots = true })) |a| {
            downred_rows_split_taken += 1;
            if (!downred_rows_split_logged) {
                downred_rows_split_logged = true;
                log.info("[downred-rows-split] a {d}-row block's MoE down runs the split-slots kernel (MLX_SERVE_DOWNRED_ROWS_SPLIT=0 restores the current kernel)\n", .{in.nt});
            }
            return a;
        }
    }
    return downredRowsCurrent(in);
}

/// `decodeAct` for NT (2..8) tokens in two dispatches: `x` [NT, hidden], `inds` [NT, KMAX] u32 and `scores` [NT, KMAX]
/// (row t valid in its first `ks[t]` slots; the rest is never read), `ks` [NT] u32. Returns [NT, hidden], row t
/// bit-identical to `decodeAct` on token t alone with its first ks[t] slots. Null outside the kernels' set; the
/// ungated shared expert is not served here.
pub fn decodeRowsAct(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?SharedRows, inds: mlx.mlx_array, scores: mlx.mlx_array, ks_host: []const u32, sigtab: mlx.mlx_array, group_size: u32, act_table: bool, pes: ?mlx.mlx_array) !?mlx.mlx_array {
    if (!enabled() or !mlx.streamIsGpu(s)) return null;
    if (group_size < 16 or group_size % 16 != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(inds) != .uint32 or mlx.mlx_array_dtype(scores) != dt) return null;
    if (mlx.mlx_array_dtype(sigtab) != dt or mlx.mlx_array_size(sigtab) != 65536) return null;
    inline for (.{ gate, up, down }) |bk| {
        if (bk.s.ctx == null or bk.b.ctx == null or mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return null;
    }
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    if (gsh.len != 3 or dsh.len != 3 or !std.mem.eql(c_int, gsh, mlx.getShape(up.w))) return null;
    const inter = gsh[1];
    const hidden = gsh[2] * 8;
    const gs: c_int = @intCast(group_size);
    if (dsh[0] != gsh[0] or dsh[1] != hidden or dsh[2] * 8 != inter) return null;
    if (@rem(hidden, gs) != 0 or @rem(inter, gs) != 0 or @rem(inter, ROWS * SGS) != 0 or @rem(hidden, ROWS * SGS) != 0) return null;
    if (@rem(hidden, 16) != 0 or @rem(inter, 16) != 0) return null;
    // Scales and biases [E, out, in / GS] at the requested group size, for every bank.
    inline for (.{ .{ gate, inter, hidden }, .{ up, inter, hidden }, .{ down, hidden, inter } }) |bo| {
        inline for (.{ bo[0].s, bo[0].b }) |a| {
            const ash = mlx.getShape(a);
            if (ash.len != 3 or ash[0] != gsh[0] or ash[1] != bo[1] or ash[2] != @divExact(bo[2], gs)) return null;
        }
    }
    const xsh = mlx.getShape(x);
    if (xsh.len != 2 or xsh[1] != hidden or xsh[0] < 2 or xsh[0] > 8) return null;
    const nt = xsh[0];
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != nt or !std.mem.eql(c_int, ish, mlx.getShape(scores))) return null;
    if (ks_host.len != @as(usize, @intCast(nt))) return null;
    if (pes) |p| {
        if (mlx.mlx_array_dtype(p) != dt or mlx.getShape(p).len != 1 or mlx.getShape(p)[0] != gsh[0]) return null;
    }
    const topk: c_int = ish[1];
    // Each token's count bounds its slots: 1 .. TOPK, so no token reads past its own row.
    for (ks_host) |kt| if (kt < 1 or kt > @as(u32, @intCast(topk))) return null;
    if (shared) |sh| {
        if (mlx.mlx_array_dtype(sh.down) != dt or mlx.mlx_array_dtype(sh.logit) != dt) return null;
        if (mlx.mlx_array_size(sh.logit) != @as(usize, @intCast(nt)) or mlx.mlx_array_size(sh.down) != @as(usize, @intCast(nt * hidden))) return null;
    }
    const ks = mlx.mlx_array_new_data(ks_host.ptr, &[_]c_int{nt}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ks);
    const bound = views orelse Views{ .gate = gate, .up = up, .down = down };
    // The swapped grid tiles NT*TOPK by GATEUP_ROWS_SWAP_SGS; any other count keeps the served grid (gateupRowsCurrent).
    const gin = GateupRowsIn{ .s = s, .x = x, .gate = bound.gate, .up = bound.up, .inds = inds, .ks = ks, .ks_host = ks_host, .sigtab = sigtab, .nt = nt, .topk = topk, .inter = inter, .hidden = hidden, .gs = gs, .act_table = act_table, .dt = dt };
    const act = try gateupRowsRun(&gin);
    defer _ = mlx.mlx_array_free(act);
    // The down dispatch (downredRowsCurrent, the race hook under its test switch, or the split-slots kernel while
    // MLX_SERVE_DOWNRED_ROWS_SPLIT is on, its default).
    const din = DownredRowsIn{ .s = s, .act = act, .down = bound.down, .inds = inds, .ks = ks, .ks_host = ks_host, .scores = scores, .pes = pes, .shared = shared, .nt = nt, .topk = topk, .inter = inter, .hidden = hidden, .gs = gs, .dt = dt };
    const y = try downredRowsRun(&din);
    if (!rows_engaged) {
        rows_engaged = true;
        log.info("[verify-row-moe] multi-token affine-4 MoE kernels engaged: tokens={d} topk<={d} inter={d} hidden={d}\n", .{ nt, topk, inter, hidden });
    }
    return y;
}

var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var downred_kernel: ?mlx.mlx_fast_metal_kernel = null;
var engaged = false;
var env_enabled: ?bool = null;
pub var override: ?bool = null;

/// `MLX_SERVE_MOE_AFFINE4=0` keeps the per-slot gather kernels.
fn enabled() bool {
    if (override) |v| return v;
    if (env_enabled) |v| return v;
    const raw = std.c.getenv("MLX_SERVE_MOE_AFFINE4");
    env_enabled = raw == null or raw.?[0] != '0';
    return env_enabled.?;
}

/// Compiles a custom kernel over `source` with the `DOT16` header; inputs row-contiguous (MLX copies any other layout),
/// one output `y`.
pub fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, DOT16, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn apply(kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, out_shape: []const c_int, dt: mlx.mlx_dtype, grid: [3]c_int, rows: c_int, tmpl: []const TmplArg, s: mlx.mlx_stream) !mlx.mlx_array {
    return applyTg(kernel, inputs, out_shape, dt, grid, SGS, rows, tmpl, s);
}

/// `apply` with `sgs` simdgroups a threadgroup (32, sgs, 1).
pub fn applyTg(kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, out_shape: []const c_int, dt: mlx.mlx_dtype, grid: [3]c_int, sgs: c_int, rows: c_int, tmpl: []const TmplArg, s: mlx.mlx_stream) !mlx.mlx_array {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, out_shape.ptr, out_shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", rows));
    for (tmpl) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
    const v = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, kernel, v, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
    return y;
}

pub const Bank = struct { w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array };

/// One-expert views of a layer's banks, bound in place of them: MLX bills a command buffer for the
/// `data_size` of every array a kernel binds, and a whole bank (419 MB) forced a commit per kernel.
/// The kernels address experts from the buffer pointer, so the view only changes the billing.
pub const Views = struct { gate: Bank, up: Bank, down: Bank };

var views_enabled: ?bool = null;

/// `MLX_SERVE_MOE_BANK_VIEWS=0` binds the whole banks.
fn viewsOn() bool {
    if (views_enabled) |v| return v;
    const raw = std.c.getenv("MLX_SERVE_MOE_BANK_VIEWS");
    views_enabled = raw == null or raw.?[0] != '0';
    return views_enabled.?;
}

fn oneExpert(a: mlx.mlx_array, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    if (sh.len != 3) return a;
    var v = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try owned.append(allocator, v);
    return v;
}

/// Views for quantized banks (null for dense ones); fp banks carry no biases and their views none.
/// The caller keeps `owned` alive as long as the banks.
pub fn bindViews(gate: Bank, up: Bank, down: Bank, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !?Views {
    if (!viewsOn()) return null;
    inline for (.{ gate, up, down }) |bk| {
        if (bk.s.ctx == null) return null;
    }
    var out: Views = undefined;
    inline for (.{ "gate", "up", "down" }, .{ gate, up, down }) |name, bk| {
        @field(out, name) = .{ .w = try oneExpert(bk.w, owned, allocator, s), .s = try oneExpert(bk.s, owned, allocator, s), .b = if (bk.b.ctx == null) bk.b else try oneExpert(bk.b, owned, allocator, s) };
    }
    return out;
}

/// The shared expert's down output [hidden] and its gate logit [1], both in x's dtype: the down
/// kernel adds `sigmoid(logit) * down` to the routed sum.
pub const Shared = struct { down: mlx.mlx_array, logit: mlx.mlx_array };

/// An UNGATED shared expert : 2-D affine-4 weights at the routed banks' group size, run
/// as extra gate+up slices and joined to the down sum at weight 1. Its rows are a multiple of N.
pub const Ungated = struct { gate: Bank, up: Bank, down: Bank };

/// y [hidden] = sum_k scores[k] * down_k(silu(gate_k(x)) * up_k(x)) for ONE token. `x` [hidden]
/// bf16/f16, banks [E, out, in/8] u32 with scales and biases [E, out, in/GS] in x's dtype,
/// `inds` [TOPK] u32, `scores` [TOPK] in x's dtype, `sigtab` the SwiGLU table. Null outside
/// the kernels' set (caller keeps its path). `views` (of the same banks) are what the kernels bind.
pub fn decode(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?Shared, ungated: ?Ungated, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32) !?mlx.mlx_array {
    return decodeAct(s, x, gate, up, down, views, shared, ungated, inds, scores, sigtab, group_size, false, null);
}

/// `decode` with the activation chosen by the table: `act_table` false reads `table` as SwiGLU's
/// sigmoid (silu(g) = g * table[g]), true as the activation itself (act(g) = table[g], the
/// GELU-tanh table of `Transformer.geluTanhTable`), so y = down(act(gate x) * up x) per expert.
pub fn decodeAct(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?Shared, ungated: ?Ungated, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32, act_table: bool, pes: ?mlx.mlx_array) !?mlx.mlx_array {
    if (!enabled() or !mlx.streamIsGpu(s)) return null;
    if (group_size < 16 or group_size % 16 != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(inds) != .uint32 or mlx.mlx_array_dtype(scores) != dt) return null;
    inline for (.{ gate, up, down }) |bk| {
        if (bk.s.ctx == null or bk.b.ctx == null or mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return null;
    }
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    if (gsh.len != 3 or dsh.len != 3 or !std.mem.eql(c_int, gsh, mlx.getShape(up.w))) return null;
    const inter = gsh[1];
    const hidden = gsh[2] * 8;
    const gs: c_int = @intCast(group_size);
    if (dsh[1] != hidden or dsh[2] * 8 != inter) return null;
    if (@rem(hidden, gs) != 0 or @rem(inter, gs) != 0 or @rem(inter, ROWS * SGS) != 0 or @rem(hidden, ROWS * SGS) != 0) return null;
    if (@rem(hidden, 16) != 0 or @rem(inter, 16) != 0) return null;
    // The down kernel's rows a simdgroup.
    const dr: c_int = if (!moeDownRows4Off() and @rem(hidden, MOE_DOWN_ROWS * SGS) == 0) MOE_DOWN_ROWS else ROWS;
    const xsh = mlx.getShape(x);
    if (xsh.len != 1 or xsh[0] != hidden) return null;
    const ish = mlx.getShape(inds);
    if (ish.len != 1 or !std.mem.eql(c_int, ish, mlx.getShape(scores))) return null;
    // A folded per-expert scale is a [E] vector in x's dtype, or the composed chain applies it.
    if (pes) |p| {
        if (mlx.mlx_array_dtype(p) != dt or mlx.getShape(p).len != 1 or mlx.getShape(p)[0] != gsh[0]) return null;
    }
    const topk: c_int = ish[0];
    if (shared) |sh| {
        if (mlx.mlx_array_dtype(sh.down) != dt or mlx.mlx_array_dtype(sh.logit) != dt or mlx.mlx_array_size(sh.logit) != 1) return null;
        if (mlx.mlx_array_size(sh.down) != @as(usize, @intCast(hidden))) return null;
    }
    var si: c_int = 0;
    if (ungated) |u| {
        if (shared != null) return null;
        inline for (.{ u.gate, u.up, u.down }) |bk| {
            if (bk.s.ctx == null or bk.b.ctx == null or mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return null;
        }
        const ush = mlx.getShape(u.gate.w);
        const udsh = mlx.getShape(u.down.w);
        if (ush.len != 2 or udsh.len != 2 or !std.mem.eql(c_int, ush, mlx.getShape(u.up.w))) return null;
        si = ush[0];
        if (ush[1] * 8 != hidden or udsh[0] != hidden or udsh[1] * 8 != si) return null;
        if (@rem(si, inter) != 0 or @rem(si, gs) != 0) return null;
        // One group size for the whole layer: the scales' width says it.
        if (mlx.getShape(u.gate.s)[1] * gs != hidden or mlx.getShape(u.down.s)[1] * gs != si) return null;
    }

    if (gateup_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" };
        gateup_kernel = try makeKernel("mlxserve_moe_a4_gateup", &ins, GATEUP_SOURCE);
    }
    if (downred_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "wd_q", "d_scales", "d_biases", "inds", "scores", "pes", "sdown", "glog", "sd_q", "sd_scales", "sd_biases" };
        downred_kernel = try makeKernel("mlxserve_moe_a4_downred", &ins, DOWNRED_SOURCE);
    }
    const bound = views orelse Views{ .gate = gate, .up = up, .down = down };
    // Without a shared expert its operands are never read; any array of the right type binds.
    const ug = ungated orelse Ungated{ .gate = bound.gate, .up = bound.up, .down = bound.down };
    const se = @divExact(si, inter);
    const act = try apply(gateup_kernel.?, &.{ x, bound.gate.w, bound.gate.s, bound.gate.b, bound.up.w, bound.up.s, bound.up.b, inds, sigtab, ug.gate.w, ug.gate.s, ug.gate.b, ug.up.w, ug.up.s, ug.up.b }, &.{ topk + se, inter }, dt, .{ 32, @divExact(inter, ROWS), topk + se }, ROWS, &.{ .{ "K", hidden }, .{ "N", inter }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "ACT_TABLE", @intFromBool(act_table) } }, s);
    defer _ = mlx.mlx_array_free(act);
    const sh = shared orelse Shared{ .down = scores, .logit = scores };
    const y = try apply(downred_kernel.?, &.{ act, bound.down.w, bound.down.s, bound.down.b, inds, scores, pes orelse scores, sh.down, sh.logit, ug.down.w, ug.down.s, ug.down.b }, &.{hidden}, dt, .{ 32, @divExact(hidden, dr), 1 }, dr, &.{ .{ "I", inter }, .{ "H", hidden }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "SHARED", @intFromBool(shared != null) }, .{ "SI", si }, .{ "PES", @intFromBool(pes != null) } }, s);
    if (dr == MOE_DOWN_ROWS and !moe_down_rows4_logged) {
        moe_down_rows4_logged = true;
        log.info("[moe-down-rows4] MoE down at ROWS=4: hidden={d} threadgroups={d} gate-up at ROWS={d} (MLX_SERVE_MOE_DOWN_ROWS4_OFF=1 restores ROWS=1)\n", .{ hidden, @divExact(hidden, dr * SGS), ROWS });
    }
    if (!engaged) {
        engaged = true;
        log.info("[moe] affine-4 decode kernels engaged: topk={d} inter={d} hidden={d} gs={d} ungated_shared={d} act_table={d} (MLX_SERVE_MOE_AFFINE4=0 restores the per-slot gather kernels)\n", .{ topk, inter, hidden, gs, si, @intFromBool(act_table) });
    }
    return y;
}

const testing = std.testing;

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0 * scale;
    const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

fn quant(w: mlx.mlx_array, s: mlx.mlx_stream) !struct { b: Bank, deq: mlx.mlx_array } {
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var b: Bank = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
    try mlx.check(mlx.mlx_vector_array_get(&b.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b.s, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&b.b, triple, 2));
    var deq = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_dequantize(&deq, b.w, b.s, b.b, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    return .{ .b = b, .deq = deq };
}

fn freeBank(b: Bank) void {
    _ = mlx.mlx_array_free(b.w);
    _ = mlx.mlx_array_free(b.s);
    _ = mlx.mlx_array_free(b.b);
}

fn readF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try testing.allocator.alloc(f32, n);
    @memcpy(out, (mlx.mlx_array_data_float32(f) orelse return error.Unreadable)[0..n]);
    return out;
}

test "moe affine-4 decode: no worse than the per-slot gather kernels against the f32 truth (Flash Next geometry, K not a whole block)" {
    const s = mlx.gpuStream();
    const xfm = @import("transformer.zig");
    var prng = std.Random.DefaultPrng.init(0xA4E0);
    const rnd = prng.random();
    override = true;
    defer override = null;
    xfm.gqmv_gateup_override = true;
    defer xfm.gqmv_gateup_override = null;
    xfm.downred_override = true;
    defer xfm.downred_override = null;

    const E: c_int = 16;
    const H: c_int = 2560; // hidden: 5 whole blocks
    const I: c_int = 640; // intermediate: 1.25 blocks, the predicated tail
    const TOPK: c_int = 10;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const g = try quant(gw, s);
    defer {
        freeBank(g.b);
        _ = mlx.mlx_array_free(g.deq);
    }
    const u = try quant(uw, s);
    defer {
        freeBank(u.b);
        _ = mlx.mlx_array_free(u.deq);
    }
    const d = try quant(dw, s);
    defer {
        freeBank(d.b);
        _ = mlx.mlx_array_free(d.deq);
    }
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    var idx: [10]u32 = .{ 3, 15, 0, 7, 9, 1, 12, 5, 14, 2 };
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scf = [_]f32{ 0.3, 0.2, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05, 0.03, 0.02 };
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try xfm.swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    const ours = (try decode(s, x, g.b, u.b, d.b, null, null, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(ours);
    // The shipped per-slot kernels on the same inputs.
    const act = (try xfm.gatherQmvGateUp(s, x, g.b.w, g.b.s, g.b.b, u.b.w, u.b.s, u.b.b, inds, 4, 64, .affine, 0)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(act);
    const stock = (try xfm.gatherQmvDownReduce(s, act, d.b.w, d.b.s, d.b.b, inds, scores, 4, 64, .affine)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);

    // f32 truth over the dequantized experts.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const gd = try readF32(g.deq, s);
    defer testing.allocator.free(gd);
    const ud = try readF32(u.deq, s);
    defer testing.allocator.free(ud);
    const dd = try readF32(d.deq, s);
    defer testing.allocator.free(dd);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const act_e = try testing.allocator.alloc(f64, @intCast(I));
    defer testing.allocator.free(act_e);
    for (idx, scf) |e, w| {
        for (0..@intCast(I)) |n| {
            var gs: f64 = 0;
            var us: f64 = 0;
            for (0..@intCast(H)) |k| {
                const base = (e * @as(usize, @intCast(I)) + n) * @as(usize, @intCast(H)) + k;
                gs += @as(f64, gd[base]) * xh[k];
                us += @as(f64, ud[base]) * xh[k];
            }
            act_e[n] = gs / (1.0 + @exp(-gs)) * us;
        }
        for (0..@intCast(H)) |h| {
            var acc: f64 = 0;
            for (0..@intCast(I)) |n| acc += @as(f64, dd[(e * @as(usize, @intCast(H)) + h) * @as(usize, @intCast(I)) + n]) * act_e[n];
            truth[h] += w * acc;
        }
    }
    const ho = try readF32(ours, s);
    defer testing.allocator.free(ho);
    const hs = try readF32(stock, s);
    defer testing.allocator.free(hs);
    var se_o: f64 = 0;
    var se_s: f64 = 0;
    for (ho, hs, truth) |o, st, tr| {
        try testing.expect(std.math.isFinite(o));
        se_o += (o - tr) * (o - tr);
        se_s += (st - tr) * (st - tr);
    }
    const rms_o = @sqrt(se_o / @as(f64, @floatFromInt(H)));
    const rms_s = @sqrt(se_s / @as(f64, @floatFromInt(H)));
    testing.expect(rms_o <= rms_s * 1.15 + 1e-6) catch |e| {
        std.debug.print("\n[moe-a4] ours_rms={e:.4} per-slot_rms={e:.4}\n", .{ rms_o, rms_s });
        return e;
    };

    // The shared-expert epilogue is the chain's own rounding: sigmoid, product and sum each in bf16.
    const sd = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(sd);
    const logit = try randBf16(rnd, &.{1}, 4.0, s);
    defer _ = mlx.mlx_array_free(logit);
    const joined = (try decode(s, x, g.b, u.b, d.b, null, .{ .down = sd, .logit = logit }, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(joined);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, logit, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_multiply(&gated, sig, sd, s));
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_add(&want, ours, gated, s));
    const hj = try readF32(joined, s);
    defer testing.allocator.free(hj);
    const hw = try readF32(want, s);
    defer testing.allocator.free(hw);
    try testing.expectEqualSlices(f32, hw, hj);

    // The views production binds: one expert wide, the banks' own buffers, the same bits out.
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(testing.allocator);
    }
    const views = (try bindViews(g.b, u.b, d.b, &owned, testing.allocator, s)) orelse return error.NoViews;
    for (owned.items) |a| try mlx.check(mlx.mlx_array_eval(a));
    inline for (.{ .{ views.gate, g.b }, .{ views.up, u.b }, .{ views.down, d.b } }) |pair| {
        inline for (.{ "w", "s", "b" }) |f| {
            const v = @field(pair[0], f);
            const bank = @field(pair[1], f);
            try testing.expectEqual(mlx.mlx_array_size(bank) / @as(usize, @intCast(E)), mlx.mlx_array_size(v));
            try testing.expectEqual(@intFromPtr(mlx.mlx_array_data_uint32(bank)), @intFromPtr(mlx.mlx_array_data_uint32(v)));
        }
    }
    const viewed = (try decode(s, x, g.b, u.b, d.b, views, null, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(viewed);
    const hv = try readF32(viewed, s);
    defer testing.allocator.free(hv);
    try testing.expectEqualSlices(f32, ho, hv);
}

test "moe affine-4 decode: an ungated shared expert folded into both kernels is no worse than the separate chain against the f32 truth (three real geometries)" {
    override = true;
    defer override = null;
    try ungatedFoldCase(2048, 512, 1024, 6);
    try ungatedFoldCase(2560, 512, 512, 6);
    try ungatedFoldCase(4096, 1536, 1536, 8);
}

fn ungatedFoldCase(comptime H: c_int, comptime I: c_int, comptime SI: c_int, comptime TOPK: c_int) !void {
    const s = mlx.gpuStream();
    const xfm = @import("transformer.zig");
    var prng = std.Random.DefaultPrng.init(0xF117 + @as(u64, @intCast(H)));
    const rnd = prng.random();
    const E: c_int = TOPK + 2;
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var banks: [3]Q = undefined;
    var shared: [3]Q = undefined;
    for (&banks, [_][3]c_int{ .{ E, I, H }, .{ E, I, H }, .{ E, H, I } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    for (&shared, [_][2]c_int{ .{ SI, H }, .{ SI, H }, .{ H, SI } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    defer for (banks ++ shared) |bk| {
        freeBank(bk.b);
        _ = mlx.mlx_array_free(bk.deq);
    };
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    // The top-k experts, out of order, and scores summing to 1.
    var idx: [TOPK]u32 = undefined;
    var scf: [TOPK]f32 = undefined;
    for (&idx, &scf, 0..) |*e, *w, i| {
        e.* = @intCast((i * 3 + 1) % @as(usize, @intCast(E)));
        w.* = @as(f32, @floatFromInt(TOPK - i)) / @as(f32, @floatFromInt(TOPK * (TOPK + 1) / 2));
    }
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try xfm.swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    const folded = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, .{ .gate = shared[0].b, .up = shared[1].b, .down = shared[2].b }, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(folded);
    // Today's arm: the routed kernels, then the shared expert as MLX's quantized matmuls in bf16.
    const routed = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(routed);
    var gu: [2]mlx.mlx_array = undefined;
    for (&gu, shared[0..2]) |*o, bk| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_quantized_matmul(o, x, bk.b.w, bk.b.s, bk.b.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
    }
    defer for (gu) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gu[0], s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, gu[0], sig, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, gu[1], s));
    var sdown = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sdown);
    try mlx.check(mlx.mlx_quantized_matmul(&sdown, act, shared[2].b.w, shared[2].b.s, shared[2].b.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
    var chain = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_add(&chain, routed, sdown, s));

    // f32 truth over the dequantized weights: routed experts weighted by score, plus the shared one.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const Mlp = struct {
        fn add(out: []f64, xv: []const f32, g: []const f32, u: []const f32, d: []const f32, e: usize, n_in: usize, n_mid: usize, w: f64) !void {
            const a = try testing.allocator.alloc(f64, n_mid);
            defer testing.allocator.free(a);
            for (0..n_mid) |n| {
                var gs: f64 = 0;
                var us: f64 = 0;
                const base = (e * n_mid + n) * n_in;
                for (0..n_in) |k| {
                    gs += @as(f64, g[base + k]) * xv[k];
                    us += @as(f64, u[base + k]) * xv[k];
                }
                a[n] = gs / (1.0 + @exp(-gs)) * us;
            }
            for (0..n_in) |h| {
                var acc: f64 = 0;
                for (0..n_mid) |n| acc += @as(f64, d[(e * n_in + h) * n_mid + n]) * a[n];
                out[h] += w * acc;
            }
        }
    };
    var deq: [6][]f32 = undefined;
    for (&deq, banks ++ shared) |*o, bk| o.* = try readF32(bk.deq, s);
    defer for (deq) |d| testing.allocator.free(d);
    for (idx, scf) |e, w| try Mlp.add(truth, xh, deq[0], deq[1], deq[2], e, @intCast(H), @intCast(I), w);
    try Mlp.add(truth, xh, deq[3], deq[4], deq[5], 0, @intCast(H), @intCast(SI), 1.0);

    const hf = try readF32(folded, s);
    defer testing.allocator.free(hf);
    const hc = try readF32(chain, s);
    defer testing.allocator.free(hc);
    var se_f: f64 = 0;
    var se_c: f64 = 0;
    for (hf, hc, truth) |f, c, t| {
        try testing.expect(std.math.isFinite(f));
        se_f += (f - t) * (f - t);
        se_c += (c - t) * (c - t);
    }
    const rms_f = @sqrt(se_f / @as(f64, @floatFromInt(H)));
    const rms_c = @sqrt(se_c / @as(f64, @floatFromInt(H)));
    std.debug.print("\n[moe-a4 ungated shared] H={d} I={d} SI={d}: folded_rms={e:.4} chain_rms={e:.4}\n", .{ H, I, SI, rms_f, rms_c });
    try testing.expect(rms_f <= rms_c * 1.15 + 1e-6);
}

test "moe affine-4 decode, GELU-tanh table (Gemma 4 26B-A4B geometry): matches the f32 truth" {
    // `decodeAct` with the activation table. Truth is
    // down(gelu_tanh(gate x) * up x) over the dequantized experts in f64; the bf16 table and output
    // bound the error to a small fraction of the output's own size.
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x6E1A);
    const rnd = prng.random();
    override = true;
    defer override = null;

    const E: c_int = 16;
    const H: c_int = 2816; // hidden: 5.5 blocks of 512, the predicated tail
    const I: c_int = 704; // expert intermediate: 1.375 blocks
    const TOPK: c_int = 8;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const g = try quant(gw, s);
    defer {
        freeBank(g.b);
        _ = mlx.mlx_array_free(g.deq);
    }
    const u = try quant(uw, s);
    defer {
        freeBank(u.b);
        _ = mlx.mlx_array_free(u.deq);
    }
    const d = try quant(dw, s);
    defer {
        freeBank(d.b);
        _ = mlx.mlx_array_free(d.deq);
    }
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    var idx: [8]u32 = .{ 3, 15, 0, 7, 9, 1, 12, 5 };
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scf = [_]f32{ 0.3, 0.2, 0.15, 0.1, 0.09, 0.07, 0.05, 0.04 };
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));

    // The GELU-tanh table over every bf16 pattern, computed in f64 and rounded once to bf16.
    const NT: usize = 1 << 16;
    const tb = try testing.allocator.alloc(f32, NT);
    defer testing.allocator.free(tb);
    for (tb, 0..) |*v, i| {
        const xv: f64 = @floatCast(@as(f32, @bitCast(@as(u32, @intCast(i)) << 16)));
        const gv = 0.5 * xv * (1.0 + std.math.tanh(0.7978845608028654 * (xv + 0.044715 * xv * xv * xv)));
        v.* = if (std.math.isFinite(gv)) @floatCast(gv) else @floatCast(xv);
    }
    const t32 = mlx.mlx_array_new_data(tb.ptr, &[_]c_int{@intCast(NT)}, 1, .float32);
    defer _ = mlx.mlx_array_free(t32);
    var table = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(table);
    try mlx.check(mlx.mlx_astype(&table, t32, .bfloat16, s));

    const ours = (try decodeAct(s, x, g.b, u.b, d.b, null, null, null, inds, scores, table, 64, true, null)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(ours);

    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const gd = try readF32(g.deq, s);
    defer testing.allocator.free(gd);
    const ud = try readF32(u.deq, s);
    defer testing.allocator.free(ud);
    const dd = try readF32(d.deq, s);
    defer testing.allocator.free(dd);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const act_e = try testing.allocator.alloc(f64, @intCast(I));
    defer testing.allocator.free(act_e);
    for (idx, scf) |e, w| {
        for (0..@intCast(I)) |n| {
            var gs: f64 = 0;
            var us: f64 = 0;
            for (0..@intCast(H)) |k| {
                const base = (e * @as(usize, @intCast(I)) + n) * @as(usize, @intCast(H)) + k;
                gs += @as(f64, gd[base]) * xh[k];
                us += @as(f64, ud[base]) * xh[k];
            }
            act_e[n] = 0.5 * gs * (1.0 + std.math.tanh(0.7978845608028654 * (gs + 0.044715 * gs * gs * gs))) * us;
        }
        for (0..@intCast(H)) |h| {
            var acc: f64 = 0;
            for (0..@intCast(I)) |n| acc += @as(f64, dd[(e * @as(usize, @intCast(H)) + h) * @as(usize, @intCast(I)) + n]) * act_e[n];
            truth[h] += w * acc;
        }
    }
    const ho = try readF32(ours, s);
    defer testing.allocator.free(ho);
    var se: f64 = 0;
    var st: f64 = 0;
    for (ho, truth) |o, tr| {
        try testing.expect(std.math.isFinite(o));
        se += (o - tr) * (o - tr);
        st += tr * tr;
    }
    const rel = @sqrt(se / st);
    std.debug.print("\n[moe-a4 gelu] H={d} I={d} TOPK={d}: rel_rms_err={e:.4}\n", .{ H, I, TOPK, rel });
    // A SwiGLU epilogue on the same inputs is far from GELU-tanh; bf16 rounding of the activation,
    // the products and the output stays near 1e-2 of the output size.
    try testing.expect(rel < 2e-2);

    // The per-expert scale folded into the down kernel equals the scale applied first, bit for bit.
    const pf = [_]f32{ 1.5, 0.75, 2.0, 0.5, 1.25, 0.9, 1.1, 0.6, 1.3, 0.8, 1.7, 0.95, 1.05, 0.7, 1.4, 0.85 };
    const p32 = mlx.mlx_array_new_data(&pf, &[_]c_int{E}, 1, .float32);
    defer _ = mlx.mlx_array_free(p32);
    var pes = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pes);
    try mlx.check(mlx.mlx_astype(&pes, p32, .bfloat16, s));
    var sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel);
    try mlx.check(mlx.mlx_take(&sel, pes, inds, s));
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, scores, sel, s));
    const first = (try decodeAct(s, x, g.b, u.b, d.b, null, null, null, inds, scaled, table, 64, true, null)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(first);
    const folded = (try decodeAct(s, x, g.b, u.b, d.b, null, null, null, inds, scores, table, 64, true, pes)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(folded);
    const hf = try readF32(first, s);
    defer testing.allocator.free(hf);
    const hd = try readF32(folded, s);
    defer testing.allocator.free(hd);
    try testing.expectEqualSlices(f32, hf, hd);
    std.debug.print("[moe-a4 pes fold] H={d} TOPK={d}: bit-identical to the scale applied first\n", .{ H, TOPK });
}

fn sliceRow(a: mlx.mlx_array, t: c_int, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ t, 0 }, 2, &[_]c_int{ t + 1, n }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_reshape(&f, v, &[_]c_int{n}, 1, s));
    var c = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    return c;
}

test "moe affine-4 rows: each token of a 3-token dispatch equals its one-token decodeAct bit for bit (Gemma 4 geometry, own top-k per token, shared expert, per-expert scale)" {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x7A3B);
    const rnd = prng.random();
    override = true;
    defer override = null;
    const E: c_int = 16;
    const H: c_int = 2816;
    const I: c_int = 704;
    const NTOK: c_int = 3;
    const KMAX: c_int = 8;
    const ksv = [_]u32{ 6, 8, 4 };
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const g = try quant(gw, s);
    defer {
        freeBank(g.b);
        _ = mlx.mlx_array_free(g.deq);
    }
    const u = try quant(uw, s);
    defer {
        freeBank(u.b);
        _ = mlx.mlx_array_free(u.deq);
    }
    const d = try quant(dw, s);
    defer {
        freeBank(d.b);
        _ = mlx.mlx_array_free(d.deq);
    }
    const x = try randBf16(rnd, &.{ NTOK, H }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const sdown = try randBf16(rnd, &.{ NTOK, H }, 0.5, s);
    defer _ = mlx.mlx_array_free(sdown);
    const glog = try randBf16(rnd, &.{NTOK}, 3.0, s);
    defer _ = mlx.mlx_array_free(glog);
    const pes = try randBf16(rnd, &.{E}, 1.0, s);
    defer _ = mlx.mlx_array_free(pes);
    // Distinct experts per token; slots past ks[t] hold an index no bank has, which the kernels must never read.
    var idx: [3 * 8]u32 = .{ 3, 15, 0, 7, 9, 1, 99, 99, 2, 4, 6, 8, 10, 12, 14, 0, 5, 11, 13, 1, 99, 99, 99, 99 };
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{ NTOK, KMAX }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scores = try randBf16(rnd, &.{ NTOK, KMAX }, 0.3, s);
    defer _ = mlx.mlx_array_free(scores);
    const xfm = @import("transformer.zig");
    const table = try xfm.swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    for ([_]bool{ false, true }) |use_pes| {
        const rows_out = (try decodeRowsAct(s, x, g.b, u.b, d.b, null, .{ .down = sdown, .logit = glog }, inds, scores, &ksv, table, 64, false, if (use_pes) pes else null)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(rows_out);
        var t: c_int = 0;
        while (t < NTOK) : (t += 1) {
            const k: c_int = @intCast(ksv[@intCast(t)]);
            const xt = try sliceRow(x, t, H, s);
            defer _ = mlx.mlx_array_free(xt);
            const it = try sliceRow(inds, t, k, s);
            defer _ = mlx.mlx_array_free(it);
            const st = try sliceRow(scores, t, k, s);
            defer _ = mlx.mlx_array_free(st);
            const sdt = try sliceRow(sdown, t, H, s);
            defer _ = mlx.mlx_array_free(sdt);
            var lt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(lt);
            try mlx.check(mlx.mlx_slice(&lt, glog, &[_]c_int{t}, 1, &[_]c_int{t + 1}, 1, &[_]c_int{1}, 1, s));
            const one = (try decodeAct(s, xt, g.b, u.b, d.b, null, .{ .down = sdt, .logit = lt }, null, it, st, table, 64, false, if (use_pes) pes else null)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(one);
            const got = try sliceRow(rows_out, t, H, s);
            defer _ = mlx.mlx_array_free(got);
            const a = try readF32(got, s);
            defer testing.allocator.free(a);
            const b = try readF32(one, s);
            defer testing.allocator.free(b);
            // Bits, not values: bf16 widens to f32 exactly, so equal f32 bit patterns are equal bf16 patterns (+0 and -0 kept apart).
            testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b), std.mem.sliceAsBytes(a)) catch |e| {
                std.debug.print("\n[moe-a4 rows] token {d} (k={d}, pes={}) differs from its one-token dispatch\n", .{ t, k, use_pes });
                return e;
            };
        }
    }
}

/// A bf16 table over every 16-bit pattern: GELU-tanh (Gemma 4's activation, computed in f64 and rounded once, as the
/// GELU test above builds it) or, with `identity`, each pattern mapped to itself, so no two gate values collapse.
fn testActTable(s: mlx.mlx_stream, identity: bool) !mlx.mlx_array {
    const NT: usize = 1 << 16;
    const tb = try testing.allocator.alloc(f32, NT);
    defer testing.allocator.free(tb);
    for (tb, 0..) |*v, i| {
        const xf: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        if (identity) {
            v.* = xf;
            continue;
        }
        const xv: f64 = @floatCast(xf);
        const gv = 0.5 * xv * (1.0 + std.math.tanh(0.7978845608028654 * (xv + 0.044715 * xv * xv * xv)));
        v.* = if (std.math.isFinite(gv)) @floatCast(gv) else xf;
    }
    const t32 = mlx.mlx_array_new_data(tb.ptr, &[_]c_int{@intCast(NT)}, 1, .float32);
    defer _ = mlx.mlx_array_free(t32);
    var table = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(table);
    try mlx.check(mlx.mlx_astype(&table, t32, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(table));
    return table;
}

test "moe affine-4 rows: the swapped gate-up grid (MLX_SERVE_GATEUP_ROWS_SWAP) equals the served grid bit for bit (Gemma 4 geometry, 2 to 8 tokens, over a million outputs)" {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x175D3);
    const rnd = prng.random();
    override = true;
    defer override = null;
    defer gateup_rows_swap_override = null;
    // the union grid (on by default) would take decodeRowsAct's 2- and 3-row top-8 calls ahead of gateupRowsCurrent,
    // whose swap dispatches this test counts
    gateup_rows_union_override = false;
    defer gateup_rows_union_override = null;
    // The swapped source is the served one with its grid block replaced, byte for byte everywhere else.
    {
        const i = std.mem.indexOf(u8, GATEUP_ROWS_SOURCE, ROWS_GRID_SERVED) orelse return error.TestUnexpectedResult;
        const n = ROWS_GRID_SERVED.len;
        try testing.expectEqual(GATEUP_ROWS_SOURCE.len, GATEUP_ROWS_SWAP_SOURCE.len);
        try testing.expectEqualStrings(GATEUP_ROWS_SOURCE[0..i], GATEUP_ROWS_SWAP_SOURCE[0..i]);
        try testing.expectEqualStrings(ROWS_GRID_SWAP, GATEUP_ROWS_SWAP_SOURCE[i .. i + n]);
        try testing.expectEqualStrings(GATEUP_ROWS_SOURCE[i + n ..], GATEUP_ROWS_SWAP_SOURCE[i + n ..]);
    }
    const E: c_int = 16;
    const H: c_int = 2816;
    const I: c_int = 704;
    const KMAX: c_int = 8;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const g = try quant(gw, s);
    defer {
        freeBank(g.b);
        _ = mlx.mlx_array_free(g.deq);
    }
    const u = try quant(uw, s);
    defer {
        freeBank(u.b);
        _ = mlx.mlx_array_free(u.deq);
    }
    const d = try quant(dw, s);
    defer {
        freeBank(d.b);
        _ = mlx.mlx_array_free(d.deq);
    }
    const gelu = try testActTable(s, false);
    defer _ = mlx.mlx_array_free(gelu);
    const ident = try testActTable(s, true);
    defer _ = mlx.mlx_array_free(ident);
    const bound = Views{ .gate = g.b, .up = u.b, .down = d.b };
    // `acts`: the gate-up activations themselves, every slot active; `outs`: decodeRowsAct end to end, own counts per token.
    var acts = bit_identity.Bf16Tally{};
    var outs = bit_identity.Bf16Tally{};
    var call_i: usize = 0;
    while (acts.elements < bit_identity.MIN_ELEMENTS or outs.elements < bit_identity.MIN_ELEMENTS) : (call_i += 1) {
        const nt: c_int = @intCast(2 + call_i % 7);
        const table = if (call_i % 2 == 0) gelu else ident;
        var ksv: [8]u32 = undefined;
        var idx: [8 * 8]u32 = undefined;
        var idx_full: [8 * 8]u32 = undefined;
        var t: usize = 0;
        while (t < @as(usize, @intCast(nt))) : (t += 1) {
            ksv[t] = if (call_i % 3 == 0) 8 else @intCast(1 + rnd.uintLessThan(u32, 8));
            var perm: [16]u32 = undefined;
            for (&perm, 0..) |*p, j| p.* = @intCast(j);
            rnd.shuffle(u32, &perm);
            for (0..8) |j| {
                idx[t * 8 + j] = if (j < ksv[t]) perm[j] else 99;
                idx_full[t * 8 + j] = perm[j];
            }
        }
        const x = try randBf16(rnd, &.{ nt, H }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        const scores = try randBf16(rnd, &.{ nt, KMAX }, 0.3, s);
        defer _ = mlx.mlx_array_free(scores);

        // the activations, every slot of every token active, both grids called explicitly
        const inds_full = mlx.mlx_array_new_data(&idx_full, &[_]c_int{ nt, KMAX }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds_full);
        const k8: [8]u32 = .{ 8, 8, 8, 8, 8, 8, 8, 8 };
        const ks8 = mlx.mlx_array_new_data(&k8, &[_]c_int{nt}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ks8);
        const d0 = gateup_rows_swap_dispatches;
        const a_ref = try gateupRowsAct(s, x, bound, inds_full, ks8, table, nt, KMAX, I, H, 64, true, .bfloat16, false);
        defer _ = mlx.mlx_array_free(a_ref);
        try testing.expectEqual(d0, gateup_rows_swap_dispatches);
        const a_got = try gateupRowsAct(s, x, bound, inds_full, ks8, table, nt, KMAX, I, H, 64, true, .bfloat16, true);
        defer _ = mlx.mlx_array_free(a_got);
        try testing.expectEqual(d0 + 1, gateup_rows_swap_dispatches);
        try acts.add(a_got, a_ref, s);

        // end to end through decodeRowsAct, the switch read per call through its override
        const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{ nt, KMAX }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        gateup_rows_swap_override = false;
        const d1 = gateup_rows_swap_dispatches;
        const ref = (try decodeRowsAct(s, x, g.b, u.b, d.b, null, null, inds, scores, ksv[0..@intCast(nt)], table, 64, true, null)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref);
        try testing.expectEqual(d1, gateup_rows_swap_dispatches);
        gateup_rows_swap_override = true;
        const got = (try decodeRowsAct(s, x, g.b, u.b, d.b, null, null, inds, scores, ksv[0..@intCast(nt)], table, 64, true, null)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(d1 + 1, gateup_rows_swap_dispatches);
        try outs.add(got, ref, s);
    }
    try acts.expectIdentical("swapped gate-up grid activations against the served grid");
    try outs.expectIdentical("decodeRowsAct with the swapped gate-up grid against the served grid");
}
