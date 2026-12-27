//! Software-pipelined, head-sharing pass 1 for one-row global attention layers
//! (Gemma 4 26B-A4B: D=512, 16 query heads over 2 KV heads, GQA 8, unmasked,
//! 1 row, N >= 1,024 keys).
//!
//! What the kernel does:
//!   One threadgroup of 128 threads (4 simdgroups of 32 lanes) owns a single
//!   (kv_head, block) and computes all 8 query heads belonging to that KV head
//!   together, with `block` on the fastest-varying grid axis (X) and `kv_head`
//!   on Y so neighboring threadgroups stream contiguous 1 KB key/value vectors
//!   from DRAM and write contiguous partial outputs.
//!
//!   Each simdgroup owns two adjacent query heads (h0 = kv*8 + 2*sg, h0 + 1)
//!   and holds their scaled float32 queries q0[16], q1[16] and float32 output
//!   accumulators o0[16], o1[16] in registers, with lane l owning head dims
//!   l*16 .. l*16 + 15. Keys assigned to the block (start + block + k*blocks
//!   below start + N) are processed in double-buffered pairs (BK = 2 keys per
//!   buffer, 8 KB total threadgroup memory: tg_k[2][2][4][32] and
//!   tg_v[2][2][4][32] of uint2).
//!
//!   All 128 threads cooperatively load each 512-bf16 (1 KB) key and value
//!   vector once from device memory as 128 contiguous 8-byte `packed_ushort4`
//!   loads (256 contiguous bytes = 2 full cache lines per simdgroup, 100%
//!   coalesced and 2-byte-alignment safe) and store them into XOR-swizzled
//!   threadgroup slots [p_q][p_lane ^ (p_q << 2)] with zero bank conflicts on
//!   both producer writes and consumer reads. While computing the current pair
//!   of keys from buffer `cur`, every thread keeps the next pair's K and V
//!   loads in flight in 8 prefetch registers (overlapping DRAM latency with two
//!   full keys of ALU work, and similarly overlapping the prologue K/V fetch
//!   with query loading and any odd tail key fetch with the final pair).
//!
//!   Within each pair of keys, both dot products for both heads run interleaved
//!   across 4 independent FP32 accumulation chains, followed by back-to-back
//!   `simd_sum` reductions and a single lane-packed `fast::exp` that evaluates
//!   all 8 exponentials (2 keys x 2 heads x {factor, exp_score}) across lanes
//!   0..7 in one SFU instruction before broadcasting them to all lanes. Value
//!   updates ping-pong two `uint2` threadgroup loads ahead of arithmetic so
//!   threadgroup read latency stays hidden behind FP32 work. Final bf16
//!   partials are packed and written as aligned 16-byte `uint4` stores.
//!
//! Which calls it takes and declines:
//!   Takes every GPU call with rows == 1, hq == 16, hk == 2, gqa == 8, d == 512,
//!   masked == false, N >= 1,024, 1 <= blocks <= max_blocks <= 65,536, valid
//!   non-masked 5-entry int32 rowtab, float32 scalar scale, 4D bf16 q/k/v views
//!   in bounds with last-dimension stride 1 -- including both shared-buffer and
//!   separate-buffer K/V layouts and both 16-byte-aligned and unaligned K/V
//!   views (4-byte, 8-byte, or any 2-byte offset, and arbitrary head/sequence
//!   strides). Declines any call outside this shape or layout by returning
//!   false so the caller falls back to `vr.pass1Current`. Never inspects buffer
//!   handles or pointer addresses and never branches on whether K and V alias.
//!
//! Why it should beat `vr.pass1Current` on M4 Pro:
//!   1. 8x fewer device/L1 KV loads with full coalescing: `vr.pass1Current`
//!      has all 8 simdgroups independently issue 16 strided (32-byte-spaced)
//!      scalar bf16 loads per K and per V vector, saturating the load/store
//!      unit at 46-96 GB/s. Here each K and V vector is fetched once per block
//!      for all 8 query heads using contiguous 64-bit `packed_ushort4` vector
//!      loads, and K/V loads for the same key issue back-to-back (coalescing
//!      into one L1 miss when K and V share a buffer and overlapping both DRAM
//!      fetches when separate).
//!   2. 2x fewer threadgroup reads and bf16-to-f32 conversions plus 4-way FMA
//!      ILP: pairing 2 query heads per simdgroup halves threadgroup bandwidth
//!      (10 KB/KV-key, well under the ALU and DRAM ceilings) and halves
//!      bf16-to-f32 unpacking, while interleaving 2 keys x 2 heads gives 4
//!      independent FP32 chains to saturate the M4 Pro FP32 pipeline.
//!   3. 8x fewer SFU instructions: lane-packing both keys and both heads into
//!      one `fast::exp` cuts SFU work from 16 `fast::exp`s per KV-key down to
//!      2 across all 8 query heads.
//!   4. Software-pipelined double buffering at high occupancy: keeping
//!      threadgroup memory at 8 KB and live registers around ~88/thread avoids
//!      spilling and fits 4+ threadgroups/core (16+ simdgroups/core) while
//!      hiding DRAM latency behind compute and requiring only 1 barrier per 2
//!      keys. Vectorized 16-byte `uint4` stores cut partial output store
//!      instructions 4x.
//!
//! Why every partial, max and sum stays bit-identical to `vr.pass1Current`:
//!   - Identical lane ownership and dot order: lane l owns dims l*16 .. l*16+15
//!     and accumulates `score += q[j] * static_cast<float>(k[j])` sequentially
//!     for j = 0..15 starting from 0.0f before calling 32-lane `simd_sum`.
//!   - Identical query scaling and key visitation order: `q[j] = float(scale)
//!     * float(queries[j])` and every block visits keys start + block + i*blocks
//!     in strictly ascending order below start + N.
//!   - Exact non-finite (+Inf, -Inf, NaN, signed zero) behavior: we never
//!     rewrite `fast::exp(max - new_max)` or `fast::exp(score - new_max)` into
//!     a conditional `1.0f`. Instead, lanes 0..7 evaluate the literal same
//!     `max(max_score, score)` chain and literal same `fast::exp(prev_max -
//!     new_max)` and `fast::exp(score - new_max)` expressions and copy the
//!     exact 32-bit float bit patterns via `simd_broadcast`. Thus a +Inf score
//!     produces the exact same `fast::exp(+Inf - +Inf) = NaN` and propagates
//!     identically through subsequent keys in `sum` and `o[j]`.
//!   - Exact value recurrence and bf16 rounding: each key updates `sum = sum *
//!     factor + exp_score` and `o[j] = o[j] * factor + exp_score * v[j]` in
//!     strict key order (key a fully before key b, never merging factors across
//!     keys), and casts each `o[j]` once via `static_cast<T>(o[j])`.
//!   - Safe unaligned views: all device loads from `qin`, `kin`, and `vin` use
//!     `packed_ushort4` (alignment 2 bytes = `alignof(bfloat16_t)`), so views
//!     starting 4, 8, or any multiple of 2 bytes into a 16-byte line load the
//!     exact same bf16 elements with zero alignment UB.
const mlx = @import("mlx.zig");
const vr = @import("verify_attn_rows.zig");

const ONEROW =
    \\  constexpr int D = 512;
    \\  constexpr int W = 16;
    \\  typedef float U;
    \\
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const uint sg = simdgroup_index_in_threadgroup;
    \\  const uint tid = sg * 32u + lane;
    \\  const int block = int(threadgroup_position_in_grid.x);
    \\  const int kv = int(threadgroup_position_in_grid.y);
    \\
    \\  const int start = rowtab[0];
    \\  const int N = rowtab[1];
    \\  const int blocks = rowtab[2];
    \\  const int max_blocks = rowtab[4];
    \\  if (block >= blocks) return;
    \\
    \\  const int cnt = (N > block) ? ((N - 1 - block) / blocks + 1) : 0;
    \\  const int num_pairs = cnt >> 1;
    \\  const bool has_tail = (cnt & 1) != 0;
    \\
    \\  const int64_t k_seq_stride = kin_strides[2];
    \\  const int64_t v_seq_stride = vin_strides[2];
    \\  const int64_t k_block_step = int64_t(blocks) * k_seq_stride;
    \\  const int64_t v_block_step = int64_t(blocks) * v_seq_stride;
    \\  const int64_t k_step2 = k_block_step + k_block_step;
    \\  const int64_t v_step2 = v_block_step + v_block_step;
    \\
    \\  const device T* k_load_ptr = kin
    \\      + int64_t(kv) * kin_strides[1]
    \\      + int64_t(start + block) * k_seq_stride
    \\      + int64_t(tid) * 4;
    \\  const device T* v_load_ptr = vin
    \\      + int64_t(kv) * vin_strides[1]
    \\      + int64_t(start + block) * v_seq_stride
    \\      + int64_t(tid) * 4;
    \\
    \\  // Issue prologue KV loads first so DRAM fetch overlaps with query load.
    \\  uint2 nk0 = uint2(0u), nv0 = uint2(0u), nk1 = uint2(0u), nv1 = uint2(0u);
    \\  if (num_pairs > 0) {
    \\    const ushort4 ku0 = *(const device packed_ushort4*)(k_load_ptr);
    \\    const ushort4 vu0 = *(const device packed_ushort4*)(v_load_ptr);
    \\    const ushort4 ku1 = *(const device packed_ushort4*)(k_load_ptr + k_block_step);
    \\    const ushort4 vu1 = *(const device packed_ushort4*)(v_load_ptr + v_block_step);
    \\    nk0 = as_type<uint2>(ku0);
    \\    nv0 = as_type<uint2>(vu0);
    \\    nk1 = as_type<uint2>(ku1);
    \\    nv1 = as_type<uint2>(vu1);
    \\    k_load_ptr += k_step2;
    \\    v_load_ptr += v_step2;
    \\  } else if (has_tail) {
    \\    const ushort4 ku0 = *(const device packed_ushort4*)(k_load_ptr);
    \\    const ushort4 vu0 = *(const device packed_ushort4*)(v_load_ptr);
    \\    nk0 = as_type<uint2>(ku0);
    \\    nv0 = as_type<uint2>(vu0);
    \\  }
    \\
    \\  const int h0 = kv * 8 + int(sg << 1);
    \\  const device T* qa = qin + int64_t(h0) * qin_strides[1] + lane * W;
    \\  const device T* qb = qa + qin_strides[1];
    \\  const U sc = static_cast<U>(scale);
    \\  thread U q0[W], q1[W];
    \\#pragma unroll
    \\  for (int j = 0; j < 4; ++j) {
    \\    const ushort4 qu0 = *(const device packed_ushort4*)(qa + j * 4);
    \\    const ushort4 qu1 = *(const device packed_ushort4*)(qb + j * 4);
    \\    q0[4 * j + 0] = sc * static_cast<U>(as_type<T>(qu0.x));
    \\    q0[4 * j + 1] = sc * static_cast<U>(as_type<T>(qu0.y));
    \\    q0[4 * j + 2] = sc * static_cast<U>(as_type<T>(qu0.z));
    \\    q0[4 * j + 3] = sc * static_cast<U>(as_type<T>(qu0.w));
    \\    q1[4 * j + 0] = sc * static_cast<U>(as_type<T>(qu1.x));
    \\    q1[4 * j + 1] = sc * static_cast<U>(as_type<T>(qu1.y));
    \\    q1[4 * j + 2] = sc * static_cast<U>(as_type<T>(qu1.z));
    \\    q1[4 * j + 3] = sc * static_cast<U>(as_type<T>(qu1.w));
    \\  }
    \\
    \\  thread U o0[W] = {0}, o1[W] = {0};
    \\  U max0 = Limits<U>::finite_min, max1 = Limits<U>::finite_min;
    \\  U sum0 = 0.0f, sum1 = 0.0f;
    \\
    \\  // 8 KB double-buffered XOR-swizzled KV staging: bank-conflict-free on
    \\  // both 128-thread uint2 producer writes and 32-lane uint2 consumer reads.
    \\  threadgroup uint2 tg_k[2][2][4][32];
    \\  threadgroup uint2 tg_v[2][2][4][32];
    \\
    \\  const ushort p_q = ushort(tid & 3u);
    \\  const ushort p_col = ushort((tid >> 2) ^ ((tid & 3u) << 2));
    \\  const ushort c_cols[4] = {
    \\    ushort(lane),
    \\    ushort(lane ^ 4u),
    \\    ushort(lane ^ 8u),
    \\    ushort(lane ^ 12u)
    \\  };
    \\  const bool lane_b0 = (lane & 1u) != 0u;
    \\  const bool lane_b1 = (lane & 2u) != 0u;
    \\  const bool lane_b2 = (lane & 4u) != 0u;
    \\
    \\  if (num_pairs > 0) {
    \\    tg_k[0][0][p_q][p_col] = nk0;
    \\    tg_v[0][0][p_q][p_col] = nv0;
    \\    tg_k[0][1][p_q][p_col] = nk1;
    \\    tg_v[0][1][p_q][p_col] = nv1;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  } else if (has_tail) {
    \\    tg_k[0][0][p_q][p_col] = nk0;
    \\    tg_v[0][0][p_q][p_col] = nv0;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  int cur = 0;
    \\  for (int pair = 0; pair < num_pairs; ++pair) {
    \\    const int nxt = cur ^ 1;
    \\    const bool load_pair = (pair + 1 < num_pairs);
    \\    const bool load_tail = (!load_pair) && has_tail;
    \\
    \\    uint2 pk_a = uint2(0u), pv_a = uint2(0u), pk_b = uint2(0u), pv_b = uint2(0u);
    \\    if (load_pair) {
    \\      const ushort4 ku0 = *(const device packed_ushort4*)(k_load_ptr);
    \\      const ushort4 vu0 = *(const device packed_ushort4*)(v_load_ptr);
    \\      const ushort4 ku1 = *(const device packed_ushort4*)(k_load_ptr + k_block_step);
    \\      const ushort4 vu1 = *(const device packed_ushort4*)(v_load_ptr + v_block_step);
    \\      pk_a = as_type<uint2>(ku0);
    \\      pv_a = as_type<uint2>(vu0);
    \\      pk_b = as_type<uint2>(ku1);
    \\      pv_b = as_type<uint2>(vu1);
    \\      k_load_ptr += k_step2;
    \\      v_load_ptr += v_step2;
    \\    } else if (load_tail) {
    \\      const ushort4 ku0 = *(const device packed_ushort4*)(k_load_ptr);
    \\      const ushort4 vu0 = *(const device packed_ushort4*)(v_load_ptr);
    \\      pk_a = as_type<uint2>(ku0);
    \\      pv_a = as_type<uint2>(vu0);
    \\    }
    \\
    \\    // Interleaved dot products for key a (slot 0) and key b (slot 1).
    \\    U score0_a = 0.0f, score1_a = 0.0f;
    \\    U score0_b = 0.0f, score1_b = 0.0f;
    \\#pragma unroll
    \\    for (int qi = 0; qi < 4; ++qi) {
    \\      const ushort col = c_cols[qi];
    \\      const uint2 ka = tg_k[cur][0][qi][col];
    \\      const uint2 kb = tg_k[cur][1][qi][col];
    \\      const int base = qi * 4;
    \\      {
    \\        const vec<T, 2> pa0 = as_type<vec<T, 2>>(ka.x);
    \\        const vec<T, 2> pb0 = as_type<vec<T, 2>>(kb.x);
    \\        const U fa0 = static_cast<U>(pa0.x), fa1 = static_cast<U>(pa0.y);
    \\        const U fb0 = static_cast<U>(pb0.x), fb1 = static_cast<U>(pb0.y);
    \\        score0_a += q0[base + 0] * fa0; score1_a += q1[base + 0] * fa0;
    \\        score0_b += q0[base + 0] * fb0; score1_b += q1[base + 0] * fb0;
    \\        score0_a += q0[base + 1] * fa1; score1_a += q1[base + 1] * fa1;
    \\        score0_b += q0[base + 1] * fb1; score1_b += q1[base + 1] * fb1;
    \\      }
    \\      {
    \\        const vec<T, 2> pa1 = as_type<vec<T, 2>>(ka.y);
    \\        const vec<T, 2> pb1 = as_type<vec<T, 2>>(kb.y);
    \\        const U fa2 = static_cast<U>(pa1.x), fa3 = static_cast<U>(pa1.y);
    \\        const U fb2 = static_cast<U>(pb1.x), fb3 = static_cast<U>(pb1.y);
    \\        score0_a += q0[base + 2] * fa2; score1_a += q1[base + 2] * fa2;
    \\        score0_b += q0[base + 2] * fb2; score1_b += q1[base + 2] * fb2;
    \\        score0_a += q0[base + 3] * fa3; score1_a += q1[base + 3] * fa3;
    \\        score0_b += q0[base + 3] * fb3; score1_b += q1[base + 3] * fb3;
    \\      }
    \\    }
    \\
    \\    // Overlap initial V threadgroup loads with simd_sum and fast::exp.
    \\    uint2 v0 = tg_v[cur][0][0][c_cols[0]];
    \\    uint2 v1 = tg_v[cur][0][1][c_cols[1]];
    \\
    \\    score0_a = simd_sum(score0_a);
    \\    score1_a = simd_sum(score1_a);
    \\    score0_b = simd_sum(score0_b);
    \\    score1_b = simd_sum(score1_b);
    \\
    \\    const U next0_a = max(max0, score0_a);
    \\    const U next1_a = max(max1, score1_a);
    \\    const U next0_b = max(next0_a, score0_b);
    \\    const U next1_b = max(next1_a, score1_b);
    \\
    \\    // Evaluate all 8 exponentials (2 keys x 2 heads x {factor, exp_score})
    \\    // across lanes 0..7 in one fast::exp, preserving exact NaN/Inf bits.
    \\    const U m0 = lane_b2 ? next0_a : max0;
    \\    const U m1 = lane_b2 ? next1_a : max1;
    \\    const U s0 = lane_b2 ? score0_b : score0_a;
    \\    const U s1 = lane_b2 ? score1_b : score1_a;
    \\    const U n0 = lane_b2 ? next0_b : next0_a;
    \\    const U n1 = lane_b2 ? next1_b : next1_a;
    \\    const U lhs0 = lane_b0 ? s0 : m0;
    \\    const U lhs1 = lane_b0 ? s1 : m1;
    \\    const U ev = fast::exp((lane_b1 ? lhs1 : lhs0) - (lane_b1 ? n1 : n0));
    \\
    \\    max0 = next0_b;
    \\    max1 = next1_b;
    \\
    \\    // Key a (slot 0) value accumulation, pre-issuing subsequent V loads.
    \\    {
    \\      const U fac0 = simd_broadcast(ev, ushort(0));
    \\      const U w0 = simd_broadcast(ev, ushort(1));
    \\      const U fac1 = simd_broadcast(ev, ushort(2));
    \\      const U w1 = simd_broadcast(ev, ushort(3));
    \\      sum0 = sum0 * fac0 + w0;
    \\      sum1 = sum1 * fac1 + w1;
    \\
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v0.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v0.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        v0 = tg_v[cur][0][2][c_cols[2]];
    \\        o0[0] = o0[0] * fac0 + w0 * f0; o1[0] = o1[0] * fac1 + w1 * f0;
    \\        o0[1] = o0[1] * fac0 + w0 * f1; o1[1] = o1[1] * fac1 + w1 * f1;
    \\        o0[2] = o0[2] * fac0 + w0 * f2; o1[2] = o1[2] * fac1 + w1 * f2;
    \\        o0[3] = o0[3] * fac0 + w0 * f3; o1[3] = o1[3] * fac1 + w1 * f3;
    \\      }
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v1.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v1.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        v1 = tg_v[cur][0][3][c_cols[3]];
    \\        o0[4] = o0[4] * fac0 + w0 * f0; o1[4] = o1[4] * fac1 + w1 * f0;
    \\        o0[5] = o0[5] * fac0 + w0 * f1; o1[5] = o1[5] * fac1 + w1 * f1;
    \\        o0[6] = o0[6] * fac0 + w0 * f2; o1[6] = o1[6] * fac1 + w1 * f2;
    \\        o0[7] = o0[7] * fac0 + w0 * f3; o1[7] = o1[7] * fac1 + w1 * f3;
    \\      }
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v0.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v0.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        v0 = tg_v[cur][1][0][c_cols[0]];
    \\        o0[8]  = o0[8]  * fac0 + w0 * f0; o1[8]  = o1[8]  * fac1 + w1 * f0;
    \\        o0[9]  = o0[9]  * fac0 + w0 * f1; o1[9]  = o1[9]  * fac1 + w1 * f1;
    \\        o0[10] = o0[10] * fac0 + w0 * f2; o1[10] = o1[10] * fac1 + w1 * f2;
    \\        o0[11] = o0[11] * fac0 + w0 * f3; o1[11] = o1[11] * fac1 + w1 * f3;
    \\      }
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v1.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v1.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        v1 = tg_v[cur][1][1][c_cols[1]];
    \\        o0[12] = o0[12] * fac0 + w0 * f0; o1[12] = o1[12] * fac1 + w1 * f0;
    \\        o0[13] = o0[13] * fac0 + w0 * f1; o1[13] = o1[13] * fac1 + w1 * f1;
    \\        o0[14] = o0[14] * fac0 + w0 * f2; o1[14] = o1[14] * fac1 + w1 * f2;
    \\        o0[15] = o0[15] * fac0 + w0 * f3; o1[15] = o1[15] * fac1 + w1 * f3;
    \\      }
    \\    }
    \\
    \\    // Key b (slot 1) value accumulation.
    \\    {
    \\      const U fac0 = simd_broadcast(ev, ushort(4));
    \\      const U w0 = simd_broadcast(ev, ushort(5));
    \\      const U fac1 = simd_broadcast(ev, ushort(6));
    \\      const U w1 = simd_broadcast(ev, ushort(7));
    \\      sum0 = sum0 * fac0 + w0;
    \\      sum1 = sum1 * fac1 + w1;
    \\
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v0.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v0.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        v0 = tg_v[cur][1][2][c_cols[2]];
    \\        o0[0] = o0[0] * fac0 + w0 * f0; o1[0] = o1[0] * fac1 + w1 * f0;
    \\        o0[1] = o0[1] * fac0 + w0 * f1; o1[1] = o1[1] * fac1 + w1 * f1;
    \\        o0[2] = o0[2] * fac0 + w0 * f2; o1[2] = o1[2] * fac1 + w1 * f2;
    \\        o0[3] = o0[3] * fac0 + w0 * f3; o1[3] = o1[3] * fac1 + w1 * f3;
    \\      }
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v1.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v1.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        v1 = tg_v[cur][1][3][c_cols[3]];
    \\        o0[4] = o0[4] * fac0 + w0 * f0; o1[4] = o1[4] * fac1 + w1 * f0;
    \\        o0[5] = o0[5] * fac0 + w0 * f1; o1[5] = o1[5] * fac1 + w1 * f1;
    \\        o0[6] = o0[6] * fac0 + w0 * f2; o1[6] = o1[6] * fac1 + w1 * f2;
    \\        o0[7] = o0[7] * fac0 + w0 * f3; o1[7] = o1[7] * fac1 + w1 * f3;
    \\      }
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v0.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v0.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        o0[8]  = o0[8]  * fac0 + w0 * f0; o1[8]  = o1[8]  * fac1 + w1 * f0;
    \\        o0[9]  = o0[9]  * fac0 + w0 * f1; o1[9]  = o1[9]  * fac1 + w1 * f1;
    \\        o0[10] = o0[10] * fac0 + w0 * f2; o1[10] = o1[10] * fac1 + w1 * f2;
    \\        o0[11] = o0[11] * fac0 + w0 * f3; o1[11] = o1[11] * fac1 + w1 * f3;
    \\      }
    \\      {
    \\        const vec<T, 2> vp0 = as_type<vec<T, 2>>(v1.x);
    \\        const vec<T, 2> vp1 = as_type<vec<T, 2>>(v1.y);
    \\        const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\        const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\        o0[12] = o0[12] * fac0 + w0 * f0; o1[12] = o1[12] * fac1 + w1 * f0;
    \\        o0[13] = o0[13] * fac0 + w0 * f1; o1[13] = o1[13] * fac1 + w1 * f1;
    \\        o0[14] = o0[14] * fac0 + w0 * f2; o1[14] = o1[14] * fac1 + w1 * f2;
    \\        o0[15] = o0[15] * fac0 + w0 * f3; o1[15] = o1[15] * fac1 + w1 * f3;
    \\      }
    \\    }
    \\
    \\    if (load_pair) {
    \\      tg_k[nxt][0][p_q][p_col] = pk_a;
    \\      tg_v[nxt][0][p_q][p_col] = pv_a;
    \\      tg_k[nxt][1][p_q][p_col] = pk_b;
    \\      tg_v[nxt][1][p_q][p_col] = pv_b;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      cur = nxt;
    \\    } else if (load_tail) {
    \\      tg_k[nxt][0][p_q][p_col] = pk_a;
    \\      tg_v[nxt][0][p_q][p_col] = pv_a;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      cur = nxt;
    \\    }
    \\  }
    \\
    \\  if (has_tail) {
    \\    U score0 = 0.0f, score1 = 0.0f;
    \\#pragma unroll
    \\    for (int qi = 0; qi < 4; ++qi) {
    \\      const uint2 ka = tg_k[cur][0][qi][c_cols[qi]];
    \\      const vec<T, 2> pa0 = as_type<vec<T, 2>>(ka.x);
    \\      const vec<T, 2> pa1 = as_type<vec<T, 2>>(ka.y);
    \\      const U f0 = static_cast<U>(pa0.x), f1 = static_cast<U>(pa0.y);
    \\      const U f2 = static_cast<U>(pa1.x), f3 = static_cast<U>(pa1.y);
    \\      const int base = qi * 4;
    \\      score0 += q0[base + 0] * f0; score1 += q1[base + 0] * f0;
    \\      score0 += q0[base + 1] * f1; score1 += q1[base + 1] * f1;
    \\      score0 += q0[base + 2] * f2; score1 += q1[base + 2] * f2;
    \\      score0 += q0[base + 3] * f3; score1 += q1[base + 3] * f3;
    \\    }
    \\    score0 = simd_sum(score0);
    \\    score1 = simd_sum(score1);
    \\
    \\    const U next0 = max(max0, score0);
    \\    const U next1 = max(max1, score1);
    \\    const U lhs0 = lane_b0 ? score0 : max0;
    \\    const U lhs1 = lane_b0 ? score1 : max1;
    \\    const U ev = fast::exp((lane_b1 ? lhs1 : lhs0) - (lane_b1 ? next1 : next0));
    \\    const U fac0 = simd_broadcast(ev, ushort(0));
    \\    const U w0 = simd_broadcast(ev, ushort(1));
    \\    const U fac1 = simd_broadcast(ev, ushort(2));
    \\    const U w1 = simd_broadcast(ev, ushort(3));
    \\    max0 = next0;
    \\    max1 = next1;
    \\    sum0 = sum0 * fac0 + w0;
    \\    sum1 = sum1 * fac1 + w1;
    \\
    \\#pragma unroll
    \\    for (int qi = 0; qi < 4; ++qi) {
    \\      const uint2 va = tg_v[cur][0][qi][c_cols[qi]];
    \\      const vec<T, 2> vp0 = as_type<vec<T, 2>>(va.x);
    \\      const vec<T, 2> vp1 = as_type<vec<T, 2>>(va.y);
    \\      const U f0 = static_cast<U>(vp0.x), f1 = static_cast<U>(vp0.y);
    \\      const U f2 = static_cast<U>(vp1.x), f3 = static_cast<U>(vp1.y);
    \\      const int base = qi * 4;
    \\      o0[base + 0] = o0[base + 0] * fac0 + w0 * f0; o1[base + 0] = o1[base + 0] * fac1 + w1 * f0;
    \\      o0[base + 1] = o0[base + 1] * fac0 + w0 * f1; o1[base + 1] = o1[base + 1] * fac1 + w1 * f1;
    \\      o0[base + 2] = o0[base + 2] * fac0 + w0 * f2; o1[base + 2] = o1[base + 2] * fac1 + w1 * f2;
    \\      o0[base + 3] = o0[base + 3] * fac0 + w0 * f3; o1[base + 3] = o1[base + 3] * fac1 + w1 * f3;
    \\    }
    \\  }
    \\
    \\  const int a = h0 * max_blocks + block;
    \\  const int b = a + max_blocks;
    \\  if (lane == 0u) {
    \\    sums[a] = sum0;
    \\    sums[b] = sum1;
    \\    maxs[a] = max0;
    \\    maxs[b] = max1;
    \\  }
    \\  device uint4* out0 = (device uint4*)(partials + int64_t(a) * D + lane * W);
    \\  device uint4* out1 = (device uint4*)(partials + int64_t(b) * D + lane * W);
    \\  uint4 p0, p1;
    \\#pragma unroll
    \\  for (int j = 0; j < 4; ++j) {
    \\    p0[j] = as_type<uint>(vec<T, 2>(static_cast<T>(o0[2 * j]), static_cast<T>(o0[2 * j + 1])));
    \\    p1[j] = as_type<uint>(vec<T, 2>(static_cast<T>(o1[2 * j]), static_cast<T>(o1[2 * j + 1])));
    \\  }
    \\  out0[0] = p0;
    \\  out1[0] = p1;
    \\#pragma unroll
    \\  for (int j = 0; j < 4; ++j) {
    \\    p0[j] = as_type<uint>(vec<T, 2>(static_cast<T>(o0[8 + 2 * j]), static_cast<T>(o0[8 + 2 * j + 1])));
    \\    p1[j] = as_type<uint>(vec<T, 2>(static_cast<T>(o1[8 + 2 * j]), static_cast<T>(o1[8 + 2 * j + 1])));
    \\  }
    \\  out0[1] = p0;
    \\  out1[1] = p1;
;

var onerow_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn dispatch(in: *const vr.Pass1In, out: *vr.Pass1Out) !bool {
    if (!mlx.streamIsGpu(in.s)) return false;
    if (in.rows != 1 or in.hq != 16 or in.hk != 2 or in.gqa != 8 or in.d != 512 or in.masked) return false;
    if (in.max_blocks < 1 or in.max_blocks > 65536) return false;
    if (in.tab.len < 5) return false;

    const start = in.tab[0];
    const n = in.tab[1];
    const blocks = in.tab[2];
    const mask_flag = in.tab[3];
    const tab_max_blocks = in.tab[4];
    if (start < 0 or n < 1024 or blocks < 1 or blocks > in.max_blocks or mask_flag != 0 or tab_max_blocks != in.max_blocks) return false;

    if (mlx.mlx_array_ndim(in.q) != 4 or mlx.mlx_array_ndim(in.k) != 4 or mlx.mlx_array_ndim(in.v) != 4) return false;
    if (mlx.mlx_array_dtype(in.q) != .bfloat16 or mlx.mlx_array_dtype(in.k) != .bfloat16 or mlx.mlx_array_dtype(in.v) != .bfloat16) return false;
    if (mlx.mlx_array_ndim(in.rowtab) != 1 or mlx.mlx_array_dtype(in.rowtab) != .int32) return false;
    if (mlx.mlx_array_ndim(in.scale_arr) != 0 or mlx.mlx_array_dtype(in.scale_arr) != .float32) return false;

    const qs = mlx.getShape(in.q);
    const ks = mlx.getShape(in.k);
    const vs = mlx.getShape(in.v);
    if (qs[0] != 1 or qs[1] != 16 or qs[2] != 1 or qs[3] != 512) return false;
    if (ks[0] != 1 or ks[1] != 2 or ks[3] != 512) return false;
    if (vs[0] != 1 or vs[1] != 2 or vs[3] != 512) return false;
    if (mlx.mlx_array_size(in.rowtab) < 5) return false;
    if (@as(i64, start) + @as(i64, n) > @as(i64, ks[2]) or @as(i64, start) + @as(i64, n) > @as(i64, vs[2])) return false;

    const qst = mlx.mlx_array_strides(in.q);
    const kst = mlx.mlx_array_strides(in.k);
    const vst = mlx.mlx_array_strides(in.v);
    if (qst[3] != 1 or kst[3] != 1 or vst[3] != 1) return false;

    const p1 = try vr.kernel(
        &onerow_kernel,
        "lesto_decode_attn_onerow_2p1",
        &.{ "qin", "kin", "vin", "rowtab", "scale" },
        &.{ "partials", "sums", "maxs" },
        ONEROW,
    );
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks, in.d }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * in.max_blocks, in.hk, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));

    const ins = [_]mlx.mlx_array{ in.q, in.k, in.v, in.rowtab, in.scale_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, p1, in_vec, cfg, in.s));
    try mlx.check(mlx.mlx_vector_array_get(&out.partials, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.sums, parts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.maxs, parts, 2));
    return true;
}
