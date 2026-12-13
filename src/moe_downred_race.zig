//! Race hook for the row-exact verify's MoE down and reduce dispatch (`moe_affine4.zig`), reached only through the test
//! switch `moe_affine4.drrace_override` (false in serving; the identity test and the timing ubench in
//! `moe_downred_race_ubench.zig` turn it on). In the race base the hook dispatches the current kernel unchanged.
//!
//! A contestant changes exactly three things: the BODY of `downredRowsRace` and the BODY of `ideasUsed` below (everything
//! else in this file stays byte for byte as it is), and one new file, `src/moe_downred_race_kernel.zig`, which holds the
//! new kernel's Metal source and any Zig helpers it needs (imported from inside a body:
//! `const kern = @import("moe_downred_race_kernel.zig");`). `tools/drrace_check.py` checks all three on the laptop.
//!
//! The three ideas (`moe_affine4.DownRaceIdeas`), each a change against the current kernel (`DOWNRED_ROWS_SOURCE` as
//! `downredRowsCurrent` launches it: 4 output rows of `hidden` a simdgroup, one verify row per grid z, every slot of that
//! row walked in slot order by the one simdgroup):
//!   - union_rows: one unit of work computes its output rows for every verify row, so an expert two rows picked has its
//!     down rows, scales and biases loaded once and applied to each picking row's activations (each row still sums its own
//!     slots in its own slot order).
//!   - split_slots: a verify row's slots are spread over more than one simdgroup (or more lanes), each computing its
//!     slots' per-lane products, which are then added in slot order, so one output row has more parallel work and fewer
//!     serial steps per simdgroup.
//!   - wide_loads: fewer, wider memory loads per lane than the current kernel issues for the same bytes (it loads the
//!     activations one bf16 value at a time, 8 bytes of weights a lane a row, and each scale and bias as one 2-byte value).
const mlx = @import("mlx.zig");
const ma = @import("moe_affine4.zig");

/// The row-exact MoE down output for one verify block, in place of `ma.downredRowsCurrent(in)`.
///
/// Inputs: `in` (see `ma.DownredRowsIn`; all borrowed, never freed, never written). The shapes served: Gemma 4 26B-A4B,
/// hidden 2,816, inter 704, group size 64, 128 experts, bf16, the per-expert scale on (`in.pes` set), no shared expert
/// (`in.shared` null), top 8 at 2 rows (the default verify) and 3 rows; `ks_host` all equal to topk there. Other shapes
/// (2 to 8 rows, top 1 to 8, mixed counts, the shared expert on, no per-expert scale, float16) reach the hook too and may
/// be declined.
///
/// `ideas`: the subset of `ideasUsed()` this call may apply; every idea whose flag is false is not applied (the call
/// computes as the current kernel does in that respect). The tests call with every subset of `ideasUsed()`, the empty
/// one included, and time the full set and each single idea; a subset the version cannot run on its own is declined.
///
/// Output: a new [nt, hidden] array in `in.dt`, row t equal BIT FOR BIT to what `ma.downredRowsCurrent` writes: per output
/// row, each of the 32 lanes of its simd_sum accumulates the same 16 values a step in float32 in the same order (slots
/// 0 .. ks_host[t] - 1 in slot order, and within a slot ascending k), each term `sc * (scale * dot16 + bias * sum16)` with
/// `sc` the slot's score (times the per-expert scale and rounded to `in.dt` when `in.pes` is set); then the simd_sum, the
/// rounding to `in.dt` and, with `in.shared`, the gated shared expert added as the current kernel adds it.
///
/// Return the array when this call wrote it; null to decline this call, and the caller then runs `ma.downredRowsCurrent`.
/// Dispatch on `in.s` only, never evaluate or synchronize (no eval, no host read of an array: the picks stay on the
/// device), read no environment, and keep no state between calls other than compiled kernels.
pub fn downredRowsRace(in: *const ma.DownredRowsIn, ideas: ma.DownRaceIdeas) !?mlx.mlx_array {
    const kern = @import("moe_downred_race_kernel.zig");
    return kern.run(in, ideas);
}

/// The ideas this version uses: exactly one of the eight literal forms `return .{ .union_rows = <true|false>,
/// .split_slots = <true|false>, .wide_loads = <true|false> };` (all three fields, in this order), matching the
/// `IDEAS USED` line that opens `src/moe_downred_race_kernel.zig`. The race base uses none.
pub fn ideasUsed() ma.DownRaceIdeas {
    return .{ .union_rows = false, .split_slots = true, .wide_loads = true };
}
