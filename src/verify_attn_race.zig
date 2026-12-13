//! Race hook for the verify attention's pass 1 (`verify_attn_rows.zig`), reached only through the test switch
//! `verify_attn_rows.race_override` (false in serving; the identity test and the timing ubench in
//! `verify_attn_race_ubench.zig` turn it on). In the race base the hook dispatches the current pass 1 kernel unchanged.
//!
//! A contestant changes exactly two things: the BODY of `verifyAttnPass1Race` below (everything else in this file stays
//! byte for byte as it is), and one new file, `src/verify_attn_race_kernel.zig`, which holds the new kernel's Metal source
//! and any Zig helpers it needs (imported from inside the body: `const kern = @import("verify_attn_race_kernel.zig");`).
//! `tools/vasrace_check.py` checks both on the laptop.
const vr = @import("verify_attn_rows.zig");

/// Pass 1 for one two-pass verify block, in place of `vr.pass1Current`.
///
/// Inputs (`in`, all borrowed; never freed, never written): q [1, hq, rows, d] bf16, read through its strides (it may be a
/// transposed view); k and v [1, hk, kL, d] bf16 strided views of the KV cache, separate buffers; fmask (decode's
/// [1, 1, 1, window] zero mask, contiguous or a stride-0 broadcast, when `in.masked`, else q standing in); rowtab and
/// `in.tab` (the same int32 row table on device and host: per row r, [r * 4 + 0] key start in the view, [+1] N_r, [+2]
/// blocks_r, [+3] 1 when the row reads the mask; [rows * 4] max_blocks); scale (f32 and as a scalar array); hq, hk,
/// gqa = hq / hk, rows (2 to 8), d (256 sliding, 512 global), max_blocks. The two shapes served: sliding layers d 256,
/// 16 q heads over 8 KV heads (gqa 2), every row past the 1,024 window (N_r 1,024, masked, 64 blocks); global layers
/// d 512, 16 q heads over 2 KV heads (gqa 8), N_r >= 1,024 keys, no mask, 64, 128 or 256 blocks per row (rows of one
/// block may differ in blocks_r, for example across 1,024 or 8,192 keys).
///
/// Outputs (`out`, owned by the caller, each an empty array on entry): set out.partials [hq, rows, max_blocks, d] bf16,
/// out.sums and out.maxs [hq, rows, max_blocks] float32 (index (q_head * rows + row) * max_blocks + block), equal BIT FOR
/// BIT to what `vr.pass1Current` writes for every block below that row's blocks_r: row r's block b covers keys
/// start_r + b, start_r + b + blocks_r, ... below start_r + N_r, accumulated in that order with the same float32
/// arithmetic (scaled q, dot product, simd_sum, online max and exp rescale, the bf16 rounding of each partial). Blocks at or
/// past blocks_r are never read and may hold anything. Pass 2 is unchanged, so the attention output is identical.
///
/// Return true when this call wrote all three outputs; false to decline this call, and the caller then runs
/// `vr.pass1Current` (which overwrites anything written here). Dispatch on `in.s` only, never evaluate or synchronize
/// (no eval, no host read of an array), read no environment, and keep no state between calls other than compiled kernels.
pub fn verifyAttnPass1Race(in: *const vr.Pass1In, out: *vr.Pass1Out) !bool {
    const kern = @import("verify_attn_race_kernel.zig");
    return kern.dispatch(in, out);
}
