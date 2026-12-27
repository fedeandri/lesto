// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>

#include "mlx/api.h"

namespace mlx::core::metal {

/* Check if the Metal backend is available. */
MLX_API bool is_available();

/** Capture a GPU trace, saving it to an absolute file `path` */
MLX_API void start_capture(std::string path = "");
MLX_API void stop_capture();

/** Get information about the GPU and system settings. */
MLX_API const
    std::unordered_map<std::string, std::variant<std::string, size_t>>&
    device_info();

/* Set a custom path to mlx.metallib. Must be called before any MLX operation.
 */
MLX_API void set_metallib_path(const std::string& path);
MLX_API const std::string& get_metallib_path();

/** Lesto: process-wide count of honored quantized matmul pins, including unsplit (1). */
MLX_API uint64_t qmm_split_k_pin_dispatches();

/** Lesto (lab row lrx1): the row-exact multi-row qmv kernels' switches for a test or a microbench. enabled -1
 * reads MLX_LESTO_QMV_FAST_ROWS, 0 off, 1 on; rps 0 reads MLX_LESTO_QMV_ROWS_RPS, else 1, 2 or 4 results per
 * simdgroup (other values read as 4). Process-wide, read when a quantized matmul is evaluated. */
MLX_API void set_qmv_rows_override(int enabled, int rps);
/** Lesto (lab row lrx1): dispatches so far: rps 1, 2 or 4 the multi-row qmv at that rps, rps 0 MLX's stock qmv and
 * qmv_fast (one grid row of threadgroups per input row); 0 for any other value. */
MLX_API uint64_t qmv_rows_dispatches(int rps);
/** Lesto (lab row lrx2): the rps 2 multi-row qmv's load-once variant: on -1 uses MLX_LESTO_QMV_ROWS_LOAD_ONCE (exactly
 * "1" is on) as read once, at the first eligible multi-row dispatch at any rps (MLX_LESTO_QMV_FAST_ROWS on, 2 to 8 rows), 0 off, 1 on; it applies only where rps 2 is served at
 * group size 64. Process-wide. */
MLX_API void set_qmv_rows_load_once_override(int on);
/** Lesto (lab row lrx2): load-once dispatches so far on the plain qmv_rows kernel (fast 0) or the qmv_fast_rows kernel
 * (fast 1); not counted in qmv_rows_dispatches. */
MLX_API uint64_t qmv_rows_load_once_dispatches(int fast);
/** Lesto (lab row lrx2): MLX's stock qmv_fast dispatches so far (a part of qmv_rows_dispatches(0)). */
MLX_API uint64_t qmv_stock_fast_dispatches();
/** Lesto (lab row lrx2k): load-once dispatches by kind (0 the lrx2 kernel at rps 2, 1 its helper forced inline, 2 the
 * whole last plain block through the load-once body, 3 the lrx2 kernel at rps 4) and path (fast 0 plain, 1 fast); 0 for
 * any other kind. The load-once override's values 2 and 3 serve kinds 1 and 2 at rps 2; value 4 at rps 4 serves kind 3.
 * Lab row lrx2r: value 5 at rps 4 serves kind 4, kind 3 with kind 2's whole last plain block. */
MLX_API uint64_t qmv_rows_lo_kind_dispatches(int kind, int fast);
/** Lesto (configuration C14): dispatches so far of the served multi-row choice (set_quantized_matmul_served_rows), on
 * the plain (fast 0) or the fast (fast 1) path; each is also counted in qmv_rows_lo_kind_dispatches. */
MLX_API uint64_t qmv_rows_served_dispatches(int fast);

} // namespace mlx::core::metal
