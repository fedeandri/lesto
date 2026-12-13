// Copyright © 2023-2024 Apple Inc.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define instantiate_quantized(name, type, group_size, bits)     \
  instantiate_kernel(                                                    \
      #name "_" #type "_gs_" #group_size "_b_" #bits,                    \
      name,                                                              \
      type,                                                              \
      group_size,                                                        \
      bits)

#define instantiate_quantized_batched(name, type, group_size, bits, batched)     \
  instantiate_kernel(                                                    \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_batch_" #batched, \
      name,                                                              \
      type,                                                              \
      group_size,                                                        \
      bits,                                                              \
      batched)

#define instantiate_quantized_aligned(name, type, group_size, bits, aligned)     \
  instantiate_kernel(                                                                     \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned, \
      name,                                                                  \
      type,                                                                  \
      group_size,                                                            \
      bits,                                                                  \
      aligned)

#define instantiate_quantized_aligned_batched(name, type, group_size, bits, aligned, batched)     \
  instantiate_kernel(                                                                     \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned "_batch_" #batched, \
      name,                                                                  \
      type,                                                                  \
      group_size,                                                            \
      bits,                                                                  \
      aligned,                                                               \
      batched)

#define instantiate_quantized_quad(name, type, group_size, bits, D, batched)     \
  instantiate_kernel(                                                            \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_d_" #D "_batch_" #batched, \
      name,                                                         \
      type,                                                         \
      group_size,                                                   \
      bits,                                                         \
      D,                                                            \
      batched)

#define instantiate_quantized_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, batched)               \
  instantiate_kernel(                                                                                          \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_kl_" #k_lanes "_batch_" #batched,   \
      name,                                                         \
      type,                                                         \
      group_size,                                                   \
      bits,                                                         \
      vecs_per_tg,                                                  \
      k_lanes,                                                      \
      batched)

#define instantiate_quantized_split_k(name, type, group_size, bits, split_k)     \
  instantiate_kernel(                                                            \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_spk_" #split_k, \
      name,                                                         \
      type,                                                         \
      group_size,                                                   \
      bits,                                                         \
      split_k)

#define instantiate_gather_qmm_rhs(func, name, type, group_size, bits, bm, bn, bk, wm, wn, transpose)        \
  instantiate_kernel(                                                                                        \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_bm_" #bm "_bn_" #bn "_bk_" #bk "_wm_" #wm "_wn_" #wn, \
      func,                                                         \
      type,                                                         \
      group_size,                                                   \
      bits,                                                         \
      bm,                                                           \
      bn,                                                           \
      bk,                                                           \
      wm,                                                           \
      wn,                                                           \
      transpose)

#define instantiate_quantized_batched_wrap(name, type, group_size, bits) \
  instantiate_quantized_batched(name, type, group_size, bits, 1)      \
  instantiate_quantized_batched(name, type, group_size, bits, 0)

#define instantiate_quantized_all_batched(type, group_size, bits) \
  instantiate_quantized_batched_wrap(affine_qmv_fast, type, group_size, bits)     \
  instantiate_quantized_batched_wrap(affine_qmv, type, group_size, bits)     \
  instantiate_quantized_batched_wrap(affine_qvm, type, group_size, bits)     \
  instantiate_quantized_batched_wrap(affine_qmm_n, type, group_size, bits)

#define instantiate_quantized_all_single(type, group_size, bits) \
  instantiate_quantized(affine_quantize, type, group_size, bits) \
  instantiate_quantized(affine_dequantize, type, group_size, bits)     \
  instantiate_quantized(affine_gather_qmv_fast, type, group_size, bits)     \
  instantiate_quantized(affine_gather_qmv, type, group_size, bits)     \
  instantiate_quantized(affine_gather_qvm, type, group_size, bits)     \
  instantiate_quantized(affine_gather_qmm_n, type, group_size, bits)

#define instantiate_quantized_all_aligned(type, group_size, bits)   \
  instantiate_quantized_aligned(affine_gather_qmm_t, type, group_size, bits, true) \
  instantiate_quantized_aligned(affine_gather_qmm_t, type, group_size, bits, false) \
  instantiate_quantized_aligned_batched(affine_qmm_t, type, group_size, bits, true, 1) \
  instantiate_quantized_aligned_batched(affine_qmm_t, type, group_size, bits, true, 0) \
  instantiate_quantized_aligned_batched(affine_qmm_t, type, group_size, bits, false, 1) \
  instantiate_quantized_aligned_batched(affine_qmm_t, type, group_size, bits, false, 0)

#define instantiate_quantized_all_quad(type, group_size, bits)   \
  instantiate_quantized_quad(affine_qmv_quad, type, group_size, bits, 64, 1)   \
  instantiate_quantized_quad(affine_qmv_quad, type, group_size, bits, 64, 0)   \
  instantiate_quantized_quad(affine_qmv_quad, type, group_size, bits, 128, 1)  \
  instantiate_quantized_quad(affine_qmv_quad, type, group_size, bits, 128, 0)

// vecs_per_tg (input-vector tile) 2..5, and 1 for Lesto's wide rows (affine
// only); affine uses k_lanes=8 (more rows per simdgroup) where the fp path uses
// 16.
#define instantiate_quantized_wide_wrap(name, type, group_size, bits, vecs_per_tg, k_lanes) \
  instantiate_quantized_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, 0)         \
  instantiate_quantized_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, 1)

#define instantiate_quantized_all_wide(type, group_size, bits) \
  instantiate_quantized_wide_wrap(affine_qmv_wide, type, group_size, bits, 1, 8) \
  instantiate_quantized_wide_wrap(affine_qmv_wide, type, group_size, bits, 2, 8) \
  instantiate_quantized_wide_wrap(affine_qmv_wide, type, group_size, bits, 3, 8) \
  instantiate_quantized_wide_wrap(affine_qmv_wide, type, group_size, bits, 4, 8) \
  instantiate_quantized_wide_wrap(affine_qmv_wide, type, group_size, bits, 5, 8)

// Lesto row-exact qmv_fast and qmv for 2 to 8 vectors.
#define instantiate_quantized_fast_rows(type, group_size, bits, nv)              \
  instantiate_kernel(                                                          \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv, \
      affine_qmv_fast_rows,                                                    \
      type,                                                                    \
      group_size,                                                              \
      bits,                                                                    \
      nv)                                                                      \
  instantiate_kernel(                                                          \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv,      \
      affine_qmv_rows,                                                         \
      type,                                                                    \
      group_size,                                                              \
      bits,                                                                    \
      nv)

#define instantiate_quantized_all_fast_rows(type, group_size, bits) \
  instantiate_quantized_fast_rows(type, group_size, bits, 2)        \
  instantiate_quantized_fast_rows(type, group_size, bits, 3)        \
  instantiate_quantized_fast_rows(type, group_size, bits, 4)        \
  instantiate_quantized_fast_rows(type, group_size, bits, 5)        \
  instantiate_quantized_fast_rows(type, group_size, bits, 6)        \
  instantiate_quantized_fast_rows(type, group_size, bits, 7)        \
  instantiate_quantized_fast_rows(type, group_size, bits, 8)

#define instantiate_quantized_all_splitk(type, group_size, bits)   \
  instantiate_quantized_split_k(affine_qvm_split_k, type, group_size, bits, 8)   \
  instantiate_quantized_split_k(affine_qvm_split_k, type, group_size, bits, 32)  \

#define instantiate_quantized_splitk_qmm(name, type, group_size, bits, aligned) \
  instantiate_kernel(                                                           \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned,         \
      name,                                                                     \
      type,                                                                     \
      group_size,                                                               \
      bits,                                                                     \
      aligned)

#define instantiate_quantized_all_splitk_qmm(type, group_size, bits)                    \
  instantiate_quantized_splitk_qmm(affine_qmm_t_splitk, type, group_size, bits, true)  \
  instantiate_quantized_splitk_qmm(affine_qmm_t_splitk, type, group_size, bits, false)

#define instantiate_quantized_all_rhs(type, group_size, bits) \
  instantiate_gather_qmm_rhs(affine_gather_qmm_rhs, affine_gather_qmm_rhs_nt, type, group_size, bits, 16, 32, 32, 1, 2, true) \
  instantiate_gather_qmm_rhs(affine_gather_qmm_rhs, affine_gather_qmm_rhs_nn, type, group_size, bits, 16, 32, 32, 1, 2, false)

#define instantiate_quantized_funcs(type, group_size, bits) \
  instantiate_quantized_all_single(type, group_size, bits)  \
  instantiate_quantized_all_batched(type, group_size, bits) \
  instantiate_quantized_all_aligned(type, group_size, bits) \
  instantiate_quantized_all_quad(type, group_size, bits)    \
  instantiate_quantized_all_wide(type, group_size, bits)    \
  instantiate_quantized_all_fast_rows(type, group_size, bits) \
  instantiate_quantized_all_splitk(type, group_size, bits)  \
  instantiate_quantized_all_splitk_qmm(type, group_size, bits) \
  instantiate_quantized_all_rhs(type, group_size, bits)

#define instantiate_quantized_types(group_size, bits)       \
  instantiate_quantized_funcs(float, group_size, bits)      \
  instantiate_quantized_funcs(float16_t, group_size, bits)  \
  instantiate_quantized_funcs(bfloat16_t, group_size, bits)

#define instantiate_quantized_groups(bits) \
  instantiate_quantized_types(128, bits)   \
  instantiate_quantized_types(64, bits)    \
  instantiate_quantized_types(32, bits)

#define instantiate_quantized_all() \
  instantiate_quantized_groups(2) \
  instantiate_quantized_groups(3) \
  instantiate_quantized_groups(4) \
  instantiate_quantized_groups(5) \
  instantiate_quantized_groups(6) \
  instantiate_quantized_groups(8)

instantiate_quantized_all()

// Lesto row lrx1: the row-exact multi-row kernels at 1 and 2 results per
// simdgroup (more threadgroups, the same per-output reduction), for the
// drafter's 2- and 3-row verify on bf16 4-bit weights only.
#define instantiate_quantized_rows_rps(type, group_size, bits, nv, rps)                    \
  instantiate_kernel(                                                                    \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_" #rps, \
      affine_qmv_fast_rows, type, group_size, bits, nv, rps)                             \
  instantiate_kernel(                                                                    \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_" #rps,      \
      affine_qmv_rows, type, group_size, bits, nv, rps)

// lab row lrx2: rps 2 with each weight halfword loaded and unpacked once for all nv vectors
#define instantiate_quantized_rows_rps_lo(type, group_size, bits, nv)                         \
  instantiate_kernel(                                                                        \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_2_lo",    \
      affine_qmv_fast_rows, type, group_size, bits, nv, 2, true)                             \
  instantiate_kernel(                                                                        \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_2_lo",         \
      affine_qmv_rows, type, group_size, bits, nv, 2, true)

#define instantiate_quantized_rows_rps_gs(group_size)                  \
  instantiate_quantized_rows_rps(bfloat16_t, group_size, 4, 2, 1)     \
  instantiate_quantized_rows_rps(bfloat16_t, group_size, 4, 2, 2)     \
  instantiate_quantized_rows_rps(bfloat16_t, group_size, 4, 3, 1)     \
  instantiate_quantized_rows_rps(bfloat16_t, group_size, 4, 3, 2)

instantiate_quantized_rows_rps_gs(32)
instantiate_quantized_rows_rps_gs(64)
// lab row lrx2: the load-once variant at the served group size only (the host selects it at 64 only)
instantiate_quantized_rows_rps_lo(bfloat16_t, 64, 4, 2)
instantiate_quantized_rows_rps_lo(bfloat16_t, 64, 4, 3)
// lab row lrx2k: the cause-check arms of the load-once kernel (helper forced inline, whole last plain block through the
// load-once body, the load-once kernel at rps 4), served only by the test override
#define instantiate_quantized_rows_lo_check(type, group_size, bits, nv)                                \
  instantiate_kernel(                                                                                \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_2_lo_inl",          \
      affine_qmv_fast_rows, type, group_size, bits, nv, 2, true, 1)                                  \
  instantiate_kernel(                                                                                \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_2_lo_inl",               \
      affine_qmv_rows, type, group_size, bits, nv, 2, true, 1)                                       \
  instantiate_kernel(                                                                                \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_2_lo_tail",         \
      affine_qmv_fast_rows, type, group_size, bits, nv, 2, true, 2)                                  \
  instantiate_kernel(                                                                                \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_2_lo_tail",              \
      affine_qmv_rows, type, group_size, bits, nv, 2, true, 2)                                       \
  instantiate_kernel(                                                                                \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_4_lo",              \
      affine_qmv_fast_rows, type, group_size, bits, nv, 4, true)                                     \
  instantiate_kernel(                                                                                \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_4_lo",                   \
      affine_qmv_rows, type, group_size, bits, nv, 4, true)

instantiate_quantized_rows_lo_check(bfloat16_t, 64, 4, 2)
instantiate_quantized_rows_lo_check(bfloat16_t, 64, 4, 3)
// lab row lrx2r: the load-once kernel at rps 4 with the whole last plain block through the load-once body (lrx2k's tail
// at rps 4), served only by the test override
#define instantiate_quantized_rows_lo4_tail(type, group_size, bits, nv)                               \
  instantiate_kernel(                                                                                \
      "affine_qmv_fast_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_4_lo_tail",         \
      affine_qmv_fast_rows, type, group_size, bits, nv, 4, true, 2)                                  \
  instantiate_kernel(                                                                                \
      "affine_qmv_rows_" #type "_gs_" #group_size "_b_" #bits "_nv_" #nv "_r_4_lo_tail",              \
      affine_qmv_rows, type, group_size, bits, nv, 4, true, 2)

instantiate_quantized_rows_lo4_tail(bfloat16_t, 64, 4, 2)
instantiate_quantized_rows_lo4_tail(bfloat16_t, 64, 4, 3)
instantiate_quantized_rows_rps_gs(128) // clang-format on
