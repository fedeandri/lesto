//! IDEAS USED: union_rows=no split_slots=yes wide_loads=yes
//!
//! Both kernels take full top-8 bf16 rows (2 or 3 tokens, H=2816, I=704,
//! GS=64, per-expert scale, no shared expert). Other calls, including any
//! short row, go back to the current kernel before we touch the picks.
//!
//! split_slots: one threadgroup does four adjacent outputs of one token.
//! Flatten [8 slots, 44 chunks of 16] onto exactly 11 full simdgroups.
//! A producer reads its activations once for all four outputs. This replaces
//! eight full and eight 12-lane passes by eleven full passes in parallel.
//! The price is 5664 bytes of threadgroup storage and one barrier. The
//! first four simdgroups then finish one output each. Tokens are the fast
//! grid dimension so overlapping picks can hit cache, but there is no
//! union, pick matching or communication between tokens.
//!
//! With split_slots off, the serial kernel keeps four accumulators in one
//! simdgroup and visits one slot at a time on the original grid. In either
//! kernel wide_loads selects two uint4 activation loads instead of sixteen
//! bf16 loads. It also distributes the four scale/bias pairs over the four
//! lanes of a quantization group and exchanges each pair as one word. Off,
//! each lane loads each scale and bias itself. Weights stay uint2: one
//! already coalesced load for exactly one dot16 per output.
//!
//! Only the independent affine expressions move. Each uses the same float
//! sum in ascending input order and makeKernel's DOT16. The exchange stores
//! full floats BEFORE multiplying by the score, not rounded slot sums. Lane
//! l replays chunk l and, only for l < 12, chunk 32+l of each successive
//! slot. Both kernels round score*pes to T, use the same acc += sc * term,
//! and end with the same 32-lane simd_sum and conversion to T.

const std = @import("std");
const mlx = @import("mlx.zig");
const ma = @import("moe_affine4.zig");

const rows = 4;
const inter = 704;
const topk = 8;
const split_sgs = @divExact(topk * (inter / 16), 32);

const COMMON =
    \\constexpr uint CHUNKS = I / 16;
    \\constexpr uint GROUPS = I / 64;
    \\const uint lane = thread_index_in_simdgroup;
;

// Write the four terms for chunk c of pick p to v. The row addresses the
// bank, not the logical extent of the possibly one-expert view.
const PROJECT =
    \\{
    \\  const uint row = ie * H + row0;
    \\  const device T* x = act + (p * CHUNKS + c) * 16;
    \\  const device uint2* w = (const device uint2*)wd_q + row * CHUNKS + c;
    \\  const uint g = row * GROUPS + c / 4;
    \\  uint sb = 0;
    \\  if (WIDE) {
    \\    const uint j = g + (lane & 3u) * GROUPS;
    \\    sb = as_type<uint>(vec<T, 2>(d_scales[j], d_biases[j]));
    \\  }
    \\  float xr[16];
    \\  if (WIDE) {
    \\    const device uint4* xv = (const device uint4*)x;
    \\    #pragma unroll
    \\    for (int i = 0; i < 2; ++i) {
    \\      const uint4 words = xv[i];
    \\      #pragma unroll
    \\      for (int j = 0; j < 4; ++j) {
    \\        const vec<T, 2> pair = as_type<vec<T, 2>>(words[j]);
    \\        xr[8 * i + 2 * j] = float(pair.x);
    \\        xr[8 * i + 2 * j + 1] = float(pair.y);
    \\      }
    \\    }
    \\  } else {
    \\    for (int i = 0; i < 16; ++i) xr[i] = float(x[i]);
    \\  }
    \\  float xs = 0.0f;
    \\  for (int i = 0; i < 16; ++i) xs += xr[i];
    \\  #pragma unroll
    \\  for (uint r = 0; r < ROWS; ++r) {
    \\    float scale, bias;
    \\    if (WIDE) {
    \\      // A slot is 44 chunks, so no aligned four-lane set straddles slots.
    \\      const uint bits = simd_shuffle(sb, ushort((lane & ~3u) + r));
    \\      const vec<T, 2> pair = as_type<vec<T, 2>>(bits);
    \\      scale = float(pair.x);
    \\      bias = float(pair.y);
    \\    } else {
    \\      scale = float(d_scales[g + r * GROUPS]);
    \\      bias = float(d_biases[g + r * GROUPS]);
    \\    }
    \\    v[r] = scale * mlxserve_a4_dot16(w[r * CHUNKS], xr) + bias * xs;
    \\  }
    \\}
;

// Inline the same block at both use sites. Metal on macOS 14 has no lambdas.
fn withProjection(comptime body: []const u8) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(20_000);
        const before, const after = std.mem.cut(u8, body, "PROJECT;") orelse @compileError("missing PROJECT;");
        return COMMON ++ "\n" ++ before ++ PROJECT ++ after ++ "\n";
    }
}

const SPLIT_SOURCE = withProjection(
    \\const uint t = threadgroup_position_in_grid.y;
    \\const uint row0 = threadgroup_position_in_grid.z * ROWS;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint job = sg * 32 + lane;
    \\const uint slot = job / CHUNKS;
    \\const uint c = job - slot * CHUNKS;
    \\const uint p = t * TOPK + slot;
    \\const uint ie = inds[p];
    \\threadgroup float terms[ROWS][TOPK * CHUNKS];
    \\threadgroup float coeff[TOPK];
    \\// Keep the loads in straight-line code; predicate just the single writer.
    \\const float score = float(T(float(scores[p]) * float(pes[ie])));
    \\float4 v;
    \\PROJECT;
    \\#pragma unroll
    \\for (uint r = 0; r < ROWS; ++r) terms[r][job] = v[r];
    \\if (c == 0) coeff[slot] = score;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg >= ROWS) return;
    \\
    \\// Give both loads a valid address in every lane, including slot 7,
    \\// so only the second multiply-add needs to be conditional.
    \\const bool has_tail = lane < CHUNKS - 32;
    \\const uint second = has_tail ? lane + 32 : lane;
    \\float acc = 0.0f;
    \\#pragma unroll
    \\for (uint e = 0; e < TOPK; ++e) {
    \\  const float sc = coeff[e];
    \\  const float a = terms[sg][e * CHUNKS + lane];
    \\  const float b = terms[sg][e * CHUNKS + second];
    \\  acc += sc * a;
    \\  if (has_tail) acc += sc * b;
    \\}
    \\const float sum = simd_sum(acc);
    \\if (lane == 0) y[t * H + row0 + sg] = T(sum);
);

const SERIAL_SOURCE = withProjection(
    \\const uint t = thread_position_in_grid.z;
    \\const uint row0 = thread_position_in_grid.y * ROWS;
    \\float acc[ROWS] = {0.0f};
    \\for (uint e = 0; e < TOPK; ++e) {
    \\  const uint p = t * TOPK + e;
    \\  const uint ie = inds[p];
    \\  const float sc = float(T(float(scores[p]) * float(pes[ie])));
    \\  for (uint c = lane; c < CHUNKS; c += 32) {
    \\    float4 v;
    \\    PROJECT;
    \\    for (uint r = 0; r < ROWS; ++r) acc[r] += sc * v[r];
    \\  }
    \\}
    \\for (uint r = 0; r < ROWS; ++r) {
    \\  const float sum = simd_sum(acc[r]);
    \\  if (lane == 0) y[t * H + row0 + r] = T(sum);
    \\}
);

var split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var serial_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn run(in: *const ma.DownredRowsIn, ideas: ma.DownRaceIdeas) !?mlx.mlx_array {
    if ((in.nt != 2 and in.nt != 3) or in.topk != topk or in.inter != inter or
        in.hidden != 2816 or in.gs != 64 or in.dt != .bfloat16 or in.shared != null) return null;
    const pes = in.pes orelse return null;
    for (in.ks_host) |k| if (k != topk) return null;

    const names = [_][*:0]const u8{ "act", "wd_q", "d_scales", "d_biases", "inds", "scores", "pes" };
    const split = ideas.split_slots;
    const kernel = if (split) &split_kernel else &serial_kernel;
    if (kernel.* == null) {
        kernel.* = if (split)
            try ma.makeKernel("mlxserve_a4_downred_split", &names, SPLIT_SOURCE)
        else
            try ma.makeKernel("mlxserve_a4_downred_serial", &names, SERIAL_SOURCE);
    }
    const tiles = @divExact(in.hidden, rows);
    const grid: [3]c_int = if (split) .{ 32, in.nt * split_sgs, tiles } else .{ 32, tiles, in.nt };
    return try ma.applyTg(
        kernel.*.?,
        &.{ in.act, in.down.w, in.down.s, in.down.b, in.inds, in.scores, pes },
        &.{ in.nt, in.hidden },
        in.dt,
        grid,
        if (split) split_sgs else 2,
        rows,
        &.{ .{ "I", inter }, .{ "H", in.hidden }, .{ "TOPK", topk }, .{ "WIDE", @intFromBool(ideas.wide_loads) } },
        in.s,
    );
}
