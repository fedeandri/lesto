//! Race hook for the row-exact verify's MoE gate-up dispatch (`moe_affine4.zig`), reached only through the test switch
//! `moe_affine4.race_override` (false in serving; the identity test and the timing ubench in `moe_gateup_race_ubench.zig`
//! turn it on). In the race base the hook dispatches the current kernel unchanged.
//!
//! A contestant changes exactly three things: the BODY of `gateupRowsRace` and the BODY of `ideasUsed` below (everything
//! else in this file stays byte for byte as it is), and one new file, `src/moe_gateup_race_kernel.zig`, which holds the
//! new kernel's Metal source and any Zig helpers it needs (imported from inside a body:
//! `const kern = @import("moe_gateup_race_kernel.zig");`). `tools/gurace_check.py` checks all three on the laptop.
//!
//! The three ideas (`moe_affine4.RaceIdeas`), each a change against the current kernel (`GATEUP_ROWS_SOURCE` on the grid
//! `gateupRowsCurrent` picks):
//!   - rows2: a simdgroup computes two or more output rows (rows of `inter`) instead of one, sharing each loaded and
//!     converted chunk of x (and its sum) between them.
//!   - wide_loads: fewer, wider memory loads per lane than the current kernel issues for the same bytes (it loads x one
//!     bf16 value at a time, 8 bytes of weights a lane per matrix, and each scale and bias as one 2-byte value).
//!   - union_grid: the grid is sized and indexed by the distinct experts across the rows instead of by (row, slot): each
//!     distinct expert's gate and up rows are loaded once and serve every row that picked it, so no unit of work repeats
//!     an expert another row also picked. The rows' picks are read on the device only.
const mlx = @import("mlx.zig");
const ma = @import("moe_affine4.zig");

/// The row-exact gate-up activations for one verify block, in place of `ma.gateupRowsCurrent(in)`.
///
/// Inputs: `in` (see `ma.GateupRowsIn`; all borrowed, never freed, never written). The shapes served: Gemma 4 26B-A4B,
/// hidden 2,816, inter 704, group size 64, 128 experts, bf16, `act_table` true (the table holds GELU-tanh), top 8 at 2
/// rows (the default verify) and 3 rows; `ks_host` all equal to topk there. Other shapes (2 to 8 rows, top 1 to 8, mixed
/// counts, float16) reach the hook too and may be declined.
///
/// `ideas`: the subset of `ideasUsed()` this call may apply; every idea whose flag is false is not applied (the call
/// computes as the current kernel does in that respect). The tests call with every subset of `ideasUsed()`, the empty
/// one included, and time the full set and each single idea; a subset the version cannot run on its own is declined.
///
/// Output: a new [nt * topk, inter] array in `in.dt`. For every row t and slot e < ks_host[t], row t * topk + e holds row
/// t's activations for expert inds[t, e], equal BIT FOR BIT to what `ma.gateupRowsCurrent` writes there: per output, the
/// same 16 values of x accumulated by each of the 32 lanes of its simd_sum in the same order (ascending k, the
/// `mlxserve_a4_dot16` products and partial sums, scale times dot plus bias times the 16-value sum, in float32), then
/// the simd_sum, the rounding to `in.dt`, the table lookup and the product with the rounded up value. Slots at or past
/// ks_host[t] are never read and may hold anything.
///
/// Return the array when this call wrote it; null to decline this call, and the caller then runs `ma.gateupRowsCurrent`.
/// Dispatch on `in.s` only, never evaluate or synchronize (no eval, no host read of an array: the picks stay on the
/// device), read no environment, and keep no state between calls other than compiled kernels.
pub fn gateupRowsRace(in: *const ma.GateupRowsIn, ideas: ma.RaceIdeas) !?mlx.mlx_array {
    const kern = @import("moe_gateup_race_kernel.zig");
    return kern.dispatch(in, ideas);
}

/// The ideas this version uses: exactly one of the eight literal forms `return .{ .rows2 = <true|false>, .wide_loads =
/// <true|false>, .union_grid = <true|false> };` (all three fields, in this order), matching the `IDEAS USED` line that
/// opens `src/moe_gateup_race_kernel.zig`. The race base uses none.
pub fn ideasUsed() ma.RaceIdeas {
    return .{ .rows2 = true, .wide_loads = true, .union_grid = true };
}
