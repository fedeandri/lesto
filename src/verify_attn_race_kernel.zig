//! Paired-head pass 1 for two or three verify rows. A SIMD group owns two adjacent
//! queries of the same KV head and row. Each lane loads its slice of K and V once
//! for both queries, issuing V loads early to overlap them with the dot products.
//! Pairing halves the KV loads even on cache hits and gives the scheduler two
//! independent dot products. The other SIMD groups in the threadgroup walk the
//! same physical block where possible, to reuse cache lines without copies to
//! threadgroup memory or barriers.
//!
//! Sliding (D=256): one threadgroup covers both heads and all rows. For physical
//! column c, row r computes block (c-r) mod 64. With starts advancing by one this
//! makes the first key start_0+c, or start_0+c+64 for r>c. The latter groups must
//! skip the expired key and include the new last one. This is just a permutation
//! of the 64 blocks, not a rotation of the keys *within* a block. Decode's zero
//! mask admits every key; one read of its zero suffices for the score additions.
//!
//! Global (D=512): two neighboring threadgroups split the eight heads, each
//! covering four heads and all rows. This keeps groups at most 192 threads even
//! with the wider per-lane accumulators. Equal starts and block counts give the
//! same KV addresses up to the tail. Each SIMD group uses its own row's count
//! and step, so even a change of block count within a verify needs no special tail.
//!
//! Only the loads are shared. Each query keeps pass1Current's lane assignment,
//! scaled float query, scalar dot order, simd_sum and online float max, exp,
//! sum and value updates, visiting start+b+i*blocks in increasing i. Lane zero
//! stores each float sum/max and each partial is cast to bf16 once, at its
//! original logical block index.
const mlx = @import("mlx.zig");
const vr = @import("verify_attn_rows.zig");

const PAIRED =
    \\  constexpr int W = D / 32;
    \\  constexpr bool sliding = D == 256;
    \\  typedef float U;
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const int head = 2 * int(thread_position_in_grid.x / 32);
    \\  const int kv = head / G;
    \\  const int row = thread_position_in_grid.y;
    \\  const int column = thread_position_in_grid.z;
    \\  const int rows = threads_per_grid.y;
    \\  const int max_blocks = threads_per_grid.z;
    \\  const int block = sliding ? ((column + 64 - row) & 63) : column;
    \\  const int start = rowtab[row * 4];
    \\  const int N = rowtab[row * 4 + 1];
    \\  const int blocks = rowtab[row * 4 + 2];
    \\  if (block >= blocks) return;
    \\
    \\  const device T* qa = qin + head * qin_strides[1] + row * qin_strides[2] + lane * W;
    \\  const device T* qb = qa + qin_strides[1];
    \\  const device T* keys = kin + kv * kin_strides[1] + (start + block) * kin_strides[2] + lane * W;
    \\  const device T* values = vin + kv * vin_strides[1] + (start + block) * vin_strides[2] + lane * W;
    \\  const int k_step = blocks * int(kin_strides[2]);
    \\  const int v_step = blocks * int(vin_strides[2]);
    \\  const U bias = sliding ? static_cast<U>(fmask[0]) : 0.0f;
    \\  thread U q0[W], q1[W];
    \\  thread U o0[W] = {0}, o1[W] = {0};
    \\#pragma unroll
    \\  for (int j = 0; j < W; j++) {
    \\    q0[j] = static_cast<U>(scale) * qa[j];
    \\    q1[j] = static_cast<U>(scale) * qb[j];
    \\  }
    \\  U max0 = Limits<U>::finite_min, max1 = Limits<U>::finite_min;
    \\  U sum0 = 0, sum1 = 0;
    \\  for (int i = block; i < N; i += blocks) {
    \\    thread T k[W], v[W];
    \\#pragma unroll
    \\    for (int j = 0; j < W; j++) {
    \\      k[j] = keys[j];
    \\      v[j] = values[j];
    \\    }
    \\    keys += k_step;
    \\    values += v_step;
    \\    U score0 = 0, score1 = 0;
    \\#pragma unroll
    \\    for (int j = 0; j < W; j++) {
    \\      score0 += q0[j] * k[j];
    \\      score1 += q1[j] * k[j];
    \\    }
    \\    score0 = simd_sum(score0);
    \\    score1 = simd_sum(score1);
    \\    if (sliding) {
    \\      score0 += bias;
    \\      score1 += bias;
    \\    }
    \\    U next0 = max(max0, score0);
    \\    U next1 = max(max1, score1);
    \\    U factor0 = fast::exp(max0 - next0);
    \\    U factor1 = fast::exp(max1 - next1);
    \\    U weight0 = fast::exp(score0 - next0);
    \\    U weight1 = fast::exp(score1 - next1);
    \\    max0 = next0;
    \\    max1 = next1;
    \\    sum0 = sum0 * factor0 + weight0;
    \\    sum1 = sum1 * factor1 + weight1;
    \\#pragma unroll
    \\    for (int j = 0; j < W; j++) {
    \\      o0[j] = o0[j] * factor0 + weight0 * v[j];
    \\      o1[j] = o1[j] * factor1 + weight1 * v[j];
    \\    }
    \\  }
    \\  const int a = (head * rows + row) * max_blocks + block;
    \\  const int b = a + rows * max_blocks;
    \\  if (lane == 0) {
    \\    sums[a] = sum0;
    \\    sums[b] = sum1;
    \\    maxs[a] = max0;
    \\    maxs[b] = max1;
    \\  }
    \\  device T* out0 = partials + a * D + lane * W;
    \\  device T* out1 = partials + b * D + lane * W;
    \\#pragma unroll
    \\  for (int j = 0; j < W; j++) {
    \\    out0[j] = static_cast<T>(o0[j]);
    \\    out1[j] = static_cast<T>(o1[j]);
    \\  }
;

var paired_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn dispatch(in: *const vr.Pass1In, out: *vr.Pass1Out) !bool {
    if (in.hq != 16 or (in.rows != 2 and in.rows != 3)) return false;
    const sliding = in.d == 256 and in.hk == 8 and in.gqa == 2 and in.masked and in.max_blocks == 64;
    const global = in.d == 512 and in.hk == 2 and in.gqa == 8 and !in.masked;
    if (!sliding and !global) return false;

    const p1 = try vr.kernel(&paired_kernel, "lesto_verify_attn_paired", &.{ "qin", "kin", "vin", "fmask", "rowtab", "scale" }, &.{ "partials", "sums", "maxs" }, PAIRED);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks, in.d }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks }, 3, .float32));
    // X spans head pairs, Y spans the rows sharing a column, Z spans columns.
    const pairs_per_group: c_int = if (sliding) 1 else 2;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * @divExact(in.hq, 2), in.rows, in.max_blocks));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * pairs_per_group, in.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", in.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", in.gqa));
    const ins = [_]mlx.mlx_array{ in.q, in.k, in.v, in.fmask, in.rowtab, in.scale_arr };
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
