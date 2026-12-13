//! IDEAS USED: rows2=yes wide_loads=yes union_grid=yes
//!
//! One dispatch for 2 or 3 tokens, all eight slots live, Gemma's 2816 -> 704
//! affine-4 banks (GS 64), bf16 and activation table. Decline everything
//! else before looking at any picks. Keep the swapped grid's four SIMD
//! groups per threadgroup and fast traversal of picks at a given output.
//!
//! rows2 pairs adjacent intermediate rows. For an expert used by one token,
//! one SIMD group loads, widens and sums x once for both rows. Off: a
//! one-row tile, so twice as many tiles along z.
//!
//! union_grid builds a sparse union in registers. One lane per pick reads
//! the small routing table; a SIMD reduction yields the bit set of slots
//! selecting this expert. For a shared expert, transpose the tile: one
//! SIMD group now does ONE intermediate row for ALL the selecting tokens.
//! The rank of the pick within the set assigns that group its row in the
//! tile. Excess ranks exit. In particular with two tokens and rows2, both
//! groups of a shared expert still do two outputs each, but on disjoint
//! weights. No compaction pass, scratch, barrier or duplicate weight work.
//! Off: just read this pick, and always take the single-token path.
//!
//! wide_loads replaces 16 scalar x reads by two uint4 reads per lane.
//! Keep the naturally coalesced uint2 weights and scalar group metadata:
//! consecutive chunks for the same lane are 512 inputs apart. Off: scalar
//! bf16 reads as in the original. All three switches are independent.
//!
//! This targets both input-side instruction count and weight traffic.
//! At 13 experts in 16 picks it removes three experts' loads AND nibble
//! decodes, even if those loads would have hit cache. The only change to
//! a dot is what other dot it runs alongside. Lanes keep their ascending
//! 512-strided chunks, including the half-full last one. The shared path
//! spells out DOT16 with one float component per token: two independent
//! eight-term sums, then their sum. Each x sum runs through both halves
//! in order. The scalar affine updates, simd_sum, bf16 rounds, table
//! index and product are the same in both paths and in the current kernel.
const mlx = @import("mlx.zig");
const ma = @import("moe_affine4.zig");

const ROUTE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint pick = thread_position_in_grid.y;
    \\const uint n0 = thread_position_in_grid.z * ROWS;
    \\constexpr uint KW2 = K / 16;
    \\constexpr uint KG = K / GS;
    \\uint expert;
    \\uint members = 0, rank = 0, fan = 1;
    \\if (JOIN != 0) {
    \\  constexpr uint picks = NT * TOPK;
    \\  const uint candidate = inds[min(lane, picks - 1u)];
    \\  expert = simd_shuffle(candidate, ushort(pick));
    \\  // Each contributing lane owns a different bit, so addition is OR.
    \\  members = simd_sum(lane < picks && candidate == expert ? (1u << lane) : 0u);
    \\  rank = popcount(members & ((1u << pick) - 1u));
    \\  if (rank >= ROWS) return;
    \\  fan = popcount(members);
    \\} else {
    \\  expert = inds[pick];
    \\}
;

// Specialize both multiplicities so that a pair in a three-token dispatch
// doesn't need a third set of x loads or a conditional inside the dot.
const SHARED =
    \\if (JOIN != 0 && NT >= FANOUT && fan == FANOUT) {
    \\  typedef vec<float, FANOUT> V;
    \\  const uint n = n0 + rank;
    \\  const uint row = expert * N + n;
    \\  uint slots[FANOUT];
    \\  uint bits = members;
    \\  for (int m = 0; m < FANOUT; ++m) {
    \\    slots[m] = ctz(bits);
    \\    bits &= bits - 1u;
    \\  }
    \\  float ag[FANOUT] = {0.0f};
    \\  float au[FANOUT] = {0.0f};
    \\  for (int k = 0; k < K; k += 512) {
    \\    const int kk = k + int(lane) * 16;
    \\    if (kk < K) {
    \\      const uint wi = row * KW2 + lane + k / 16;
    \\      const uint2 gw = ((const device uint2*)wg_q)[wi];
    \\      const uint2 uw = ((const device uint2*)wu_q)[wi];
    \\      const uint sg = row * KG + kk / GS;
    \\      const float gs = float(g_scales[sg]), gb = float(g_biases[sg]);
    \\      const float us = float(u_scales[sg]), ub = float(u_biases[sg]);
    \\      V xs = V(0.0f);
    \\      V dg[2], du[2];
    \\      #pragma unroll
    \\      for (int h = 0; h < 2; ++h) {
    \\        V xr[8];
    \\        #pragma unroll
    \\        for (int m = 0; m < FANOUT; ++m) {
    \\          const device T* xp = x + (slots[m] / TOPK) * K + kk + h * 8;
    \\          if (WIDE != 0) {
    \\            const uint4 pack = *(const device uint4*)xp;
    \\            for (int j = 0; j < 4; ++j) {
    \\              const ushort2 pair = as_type<ushort2>(pack[j]);
    \\              xr[2*j][m] = float(as_type<T>(pair.x));
    \\              xr[2*j+1][m] = float(as_type<T>(pair.y));
    \\            }
    \\          } else {
    \\            for (int j = 0; j < 8; ++j) xr[j][m] = float(xp[j]);
    \\          }
    \\        }
    \\        V g = V(0.0f), u = V(0.0f);
    \\        #pragma unroll
    \\        for (int j = 0; j < 8; ++j) {
    \\          xs += xr[j];
    \\          g += xr[j] * float((gw[h] >> (4 * j)) & 0xFu);
    \\          u += xr[j] * float((uw[h] >> (4 * j)) & 0xFu);
    \\        }
    \\        dg[h] = g;
    \\        du[h] = u;
    \\      }
    \\      for (int m = 0; m < FANOUT; ++m) {
    \\        ag[m] += gs * (dg[0][m] + dg[1][m]) + gb * xs[m];
    \\        au[m] += us * (du[0][m] + du[1][m]) + ub * xs[m];
    \\      }
    \\    }
    \\  }
    \\  for (int m = 0; m < FANOUT; ++m) {
    \\    const float g = simd_sum(ag[m]);
    \\    const float u = simd_sum(au[m]);
    \\    if (lane == 0) {
    \\      const T gt = T(g);
    \\      y[slots[m] * N + n] = sigtab[as_type<ushort>(gt)] * T(u);
    \\    }
    \\  }
    \\  return;
    \\}
;

const SINGLE =
    \\const uint row = expert * N + n0;
    \\const device uint2* gw = (const device uint2*)wg_q + row * KW2 + lane;
    \\const device uint2* uw = (const device uint2*)wu_q + row * KW2 + lane;
    \\const device T* xt = x + (pick / TOPK) * K;
    \\float ag[ROWS] = {0.0f};
    \\float au[ROWS] = {0.0f};
    \\for (int k = 0; k < K; k += 512) {
    \\  const int kk = k + int(lane) * 16;
    \\  if (kk < K) {
    \\    float xr[16];
    \\    if (WIDE != 0) {
    \\      for (int h = 0; h < 2; ++h) {
    \\        const uint4 pack = *(const device uint4*)(xt + kk + h * 8);
    \\        for (int j = 0; j < 4; ++j) {
    \\          const ushort2 pair = as_type<ushort2>(pack[j]);
    \\          xr[8*h + 2*j] = float(as_type<T>(pair.x));
    \\          xr[8*h + 2*j+1] = float(as_type<T>(pair.y));
    \\        }
    \\      }
    \\    } else {
    \\      for (int i = 0; i < 16; ++i) xr[i] = float(xt[kk + i]);
    \\    }
    \\    float xs = 0.0f;
    \\    for (int i = 0; i < 16; ++i) xs += xr[i];
    \\    for (int r = 0; r < ROWS; ++r) {
    \\      const uint sg = (row + r) * KG + kk / GS;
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
    \\    y[pick * N + n0 + r] = sigtab[as_type<ushort>(gt)] * T(u);
    \\  }
    \\}
;

const SOURCE = ROUTE ++
    "\n#define FANOUT 2\n" ++ SHARED ++ "\n#undef FANOUT\n" ++
    "#define FANOUT 3\n" ++ SHARED ++ "\n#undef FANOUT\n" ++ SINGLE;

var kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn dispatch(in: *const ma.GateupRowsIn, ideas: ma.RaceIdeas) !?mlx.mlx_array {
    if ((in.nt != 2 and in.nt != 3) or in.topk != 8 or in.hidden != 2816 or
        in.inter != 704 or in.gs != 64 or in.dt != .bfloat16 or !in.act_table) return null;
    for (in.ks_host) |k| if (k != 8) return null;

    if (kernel == null) {
        const names = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab" };
        kernel = try ma.makeKernel("mlxserve_moe_a4_gateup_race", &names, SOURCE);
    }
    const inputs = [_]mlx.mlx_array{ in.x, in.gate.w, in.gate.s, in.gate.b, in.up.w, in.up.s, in.up.b, in.inds, in.sigtab };
    const tmpl = [_]ma.TmplArg{
        .{ "K", in.hidden }, .{ "N", in.inter }, .{ "GS", in.gs }, .{ "TOPK", in.topk },
        .{ "NT", in.nt }, .{ "WIDE", @intFromBool(ideas.wide_loads) }, .{ "JOIN", @intFromBool(ideas.union_grid) },
    };
    const rows: c_int = if (ideas.rows2) 2 else 1;
    const picks = in.nt * in.topk;
    return try ma.applyTg(kernel.?, &inputs, &.{ picks, in.inter }, in.dt, .{ 32, picks, @divExact(in.inter, rows) }, 4, rows, &tmpl, in.s);
}
