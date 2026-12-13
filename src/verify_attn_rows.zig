//! Fused per-row verify attention (lab row 175dr3va, MLX_SERVE_VERIFY_ATTN_ROWS, on by default in a drafter verify on the MoE target): every row of a 2-to-8-row
//! verify block gets exactly the attention the one-row decode step computes at its position, in one or two dispatches
//! for all rows instead of one MLX call a row (`sdpaRowsAsDecode` in transformer.zig, which stays the fallback).
//!
//! The kernel bodies are MLX's `sdpa_vector` (one pass) and `sdpa_vector_2pass_1` / `_2` (two passes) from
//! `lib/mlx-src/mlx/backend/metal/kernels/sdpa_vector.h`, copied statement for statement. What changes is only where
//! each threadgroup reads and writes: a per-row table gives each row its key window start in the KV view, its key
//! count `N_r`, its block count `blocks_r` (MLX's host formula at the decode call's `n_simds = gqa`) and whether it
//! carries decode's float mask. Each row thus assigns the same keys to the same blocks, in the same order, with the
//! same bf16 partial rounding and the same merge as its own decode call.
//!
//! Gate (narrow, after Codex's three rounds): only the shapes lab row 175dr3va's served-forward trace shows, on an `s`
//! class GPU (M4 Pro, M3 Pro) with MLX's routing switches unset: sliding layers (head dim 256, gqa 2, window 1,024) with
//! every row past the window (two-pass, float mask) or every row inside it (one-pass), and global layers (head dim 512,
//! gqa 8) with every row at 1,024 keys or more (two-pass). Every other block declines to the per-row path.
//!
//! Route (MLX `ScaledDotProductAttention::eval_gpu`, vector mode): a decode call with `N_r` keys takes the 2-pass
//! kernels on an `s`/`d` GPU when `N_r >= 1024`, or on any GPU when there are fewer kv heads than q heads and
//! `N_r >= 4096`; otherwise the one-pass kernel. A block whose rows all take the 2-pass route runs the fused 2-pass
//! pair; one whose rows all take the one-pass route, unmasked, runs the fused one-pass kernel; anything else (rows
//! straddling the boundary, a mask on a one-pass row, a shape MLX sends to its `_gqa_` pass-1 variant, a head-dim-512
//! row MLX serves with its composed fallback, below MLX_SDPA_D512_MIN_KL keys) returns null and the caller keeps the
//! per-row path.
//!
//! Pass 1 race seam: `sdpa` is `plan` (the gate and the row table, host only) then `run`; on the two-pass route `run` calls
//! `runPass1`, which offers the call to `verify_attn_race.zig`'s `verifyAttnPass1Race` only while the test switch
//! `race_override` is on (never in serving), and otherwise dispatches `pass1Current`. Pass 2 is the same either way.
const std = @import("std");
const mlx = @import("mlx.zig");
const race = @import("verify_attn_race.zig");

pub const MAX_ROWS = 8;

// Per-row table, int32: [r * 4 + 0] key start in the view, [+1] N_r, [+2] blocks_r (0 on the one-pass route),
// [+3] 1 when the row reads decode's float mask; [rows * 4] the largest blocks_r (the partials' block stride).

// MLX sdpa_vector_2pass_1, one threadgroup per (kv head, row, block); a block at or past its row's blocks_r exits.
const PASS1 =
    \\  constexpr int BD = 32;
    \\  constexpr int qk_per_thread = D / BD;
    \\  constexpr int v_per_thread = V / BD;
    \\  typedef float U;
    \\  thread U q[qk_per_thread];
    \\  thread U o[v_per_thread] = {0};
    \\  const int kv_head_idx = threadgroup_position_in_grid.x;
    \\  const int row = threadgroup_position_in_grid.y;
    \\  const int block_idx = threadgroup_position_in_grid.z;
    \\  const int rows = threadgroups_per_grid.y;
    \\  const int start = rowtab[row * 4 + 0];
    \\  const int N = rowtab[row * 4 + 1];
    \\  const int blocks = rowtab[row * 4 + 2];
    \\  const bool masked = MASK && rowtab[row * 4 + 3] != 0;
    \\  const int max_blocks = rowtab[rows * 4];
    \\  if (block_idx >= blocks) return;
    \\  const uint simd_lid = thread_index_in_simdgroup;
    \\  const int q_head_idx = G * kv_head_idx + int(thread_position_in_threadgroup.y);
    \\  const int o_offset = q_head_idx * rows + row;
    \\  const device T* queries = qin + q_head_idx * qin_strides[1] + row * qin_strides[2] + simd_lid * qk_per_thread;
    \\  const device T* keys = kin + kv_head_idx * kin_strides[1] + (start + block_idx) * kin_strides[2] + simd_lid * qk_per_thread;
    \\  const device T* values = vin + kv_head_idx * vin_strides[1] + (start + block_idx) * vin_strides[2] + simd_lid * v_per_thread;
    \\  const int k_seq_stride = int(kin_strides[2]);
    \\  const int v_seq_stride = int(vin_strides[2]);
    \\  const int mask_kv_seq_stride = fmask_shape[3] > 1 ? int(fmask_strides[3]) : 0;
    \\  const device T* fm = fmask + block_idx * mask_kv_seq_stride;
    \\  device T* out = partials + (o_offset * max_blocks + block_idx) * V + simd_lid * v_per_thread;
    \\  device float* sp = sums + o_offset * max_blocks + block_idx;
    \\  device float* mp = maxs + o_offset * max_blocks + block_idx;
    \\
    \\  for (int i = 0; i < qk_per_thread; i++) {
    \\    q[i] = static_cast<U>(scale) * queries[i];
    \\  }
    \\  U max_score = Limits<U>::finite_min;
    \\  U sum_exp_score = 0;
    \\  for (int i = block_idx; i < N; i += blocks) {
    \\    bool use_key = true;
    \\    if (masked) {
    \\      use_key = (fm[0] >= Limits<T>::finite_min);
    \\    }
    \\    if (use_key) {
    \\      U score = 0;
    \\      for (int j = 0; j < qk_per_thread; j++) {
    \\        score += q[j] * keys[j];
    \\      }
    \\      score = simd_sum(score);
    \\      if (masked) {
    \\        score += fm[0];
    \\      }
    \\      U new_max = max(max_score, score);
    \\      U factor = fast::exp(max_score - new_max);
    \\      U exp_score = fast::exp(score - new_max);
    \\      max_score = new_max;
    \\      sum_exp_score = sum_exp_score * factor + exp_score;
    \\      for (int j = 0; j < v_per_thread; j++) {
    \\        o[j] = o[j] * factor + exp_score * values[j];
    \\      }
    \\    }
    \\    keys += blocks * k_seq_stride;
    \\    values += blocks * v_seq_stride;
    \\    if (masked) {
    \\      fm += blocks * mask_kv_seq_stride;
    \\    }
    \\  }
    \\  if (simd_lid == 0) {
    \\    sp[0] = sum_exp_score;
    \\    mp[0] = max_score;
    \\  }
    \\  for (int i = 0; i < v_per_thread; i++) {
    \\    out[i] = static_cast<T>(o[i]);
    \\  }
;

// MLX sdpa_vector_2pass_2, one threadgroup of 1024 per (q head, row), merging that row's blocks_r partials.
const PASS2 =
    \\  constexpr int BN = 32;
    \\  constexpr int BD = 32;
    \\  constexpr int elem_per_thread = D / BD;
    \\  typedef float U;
    \\  thread U o[elem_per_thread] = {0};
    \\  threadgroup U outputs[BN * BD];
    \\  const uint simd_gid = simdgroup_index_in_threadgroup;
    \\  const uint simd_lid = thread_index_in_simdgroup;
    \\  const int head_idx = threadgroup_position_in_grid.x;
    \\  const int row = threadgroup_position_in_grid.y;
    \\  const int rows = threadgroups_per_grid.y;
    \\  const int blocks = rowtab[row * 4 + 2];
    \\  const int max_blocks = rowtab[rows * 4];
    \\  const int q_offset = head_idx * rows + row;
    \\  const device T* pp = partials + q_offset * max_blocks * D + simd_gid * D + simd_lid * elem_per_thread;
    \\  const device float* sp = sums + q_offset * max_blocks;
    \\  const device float* mp = maxs + q_offset * max_blocks;
    \\  device T* op = out + q_offset * D + simd_gid * elem_per_thread;
    \\
    \\  U sum_exp_score = 0.0;
    \\  U max_score = Limits<U>::finite_min;
    \\  for (int b = 0; b < blocks / BN; ++b) {
    \\    max_score = max(max_score, mp[simd_lid + BN * b]);
    \\  }
    \\  max_score = simd_max(max_score);
    \\  for (int b = 0; b < blocks / BN; ++b) {
    \\    U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
    \\    sum_exp_score += factor * sp[simd_lid + BN * b];
    \\  }
    \\  sum_exp_score = simd_sum(sum_exp_score);
    \\  for (int b = 0; b < blocks / BN; ++b) {
    \\    U factor = fast::exp(mp[simd_gid] - max_score);
    \\    for (int i = 0; i < elem_per_thread; i++) {
    \\      o[i] += factor * static_cast<U>(pp[i]);
    \\    }
    \\    mp += BN;
    \\    sp += BN;
    \\    pp += BN * D;
    \\  }
    \\  for (int i = 0; i < elem_per_thread; i++) {
    \\    outputs[simd_lid * BD + simd_gid] = o[i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    \\    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (simd_lid == 0) {
    \\    for (int i = 0; i < elem_per_thread; i++) {
    \\      op[i] = static_cast<T>(o[i]);
    \\    }
    \\  }
;

// MLX sdpa_vector (one pass, no mask), one threadgroup of 1024 per (q head, row).
const ONEPASS =
    \\  constexpr int BN = 32;
    \\  constexpr int BD = 32;
    \\  constexpr int qk_per_thread = D / BD;
    \\  constexpr int v_per_thread = V / BD;
    \\  typedef float U;
    \\  thread U q[qk_per_thread];
    \\  thread U k[qk_per_thread];
    \\  thread U o[v_per_thread];
    \\  threadgroup U outputs[BN * BD];
    \\  threadgroup U max_scores[BN];
    \\  threadgroup U sum_exp_scores[BN];
    \\  const uint simd_gid = simdgroup_index_in_threadgroup;
    \\  const uint simd_lid = thread_index_in_simdgroup;
    \\  const int q_head_idx = threadgroup_position_in_grid.x;
    \\  const int row = threadgroup_position_in_grid.y;
    \\  const int rows = threadgroups_per_grid.y;
    \\  const int start = rowtab[row * 4 + 0];
    \\  const int N = rowtab[row * 4 + 1];
    \\  const int kv_head_idx = q_head_idx / G;
    \\  const int k_seq_stride = int(kin_strides[2]);
    \\  const int v_seq_stride = int(vin_strides[2]);
    \\  const int inner_k_stride = BN * k_seq_stride;
    \\  const int inner_v_stride = BN * v_seq_stride;
    \\  const device T* queries = qin + q_head_idx * qin_strides[1] + row * qin_strides[2] + simd_lid * qk_per_thread;
    \\  const device T* keys = kin + kv_head_idx * kin_strides[1] + (start + int(simd_gid)) * kin_strides[2] + simd_lid * qk_per_thread;
    \\  const device T* values = vin + kv_head_idx * vin_strides[1] + (start + int(simd_gid)) * vin_strides[2] + simd_lid * v_per_thread;
    \\  device T* op = out + (q_head_idx * rows + row) * V + simd_gid * v_per_thread;
    \\
    \\  for (int i = 0; i < qk_per_thread; i++) {
    \\    q[i] = static_cast<U>(scale) * queries[i];
    \\  }
    \\  for (int i = 0; i < v_per_thread; i++) {
    \\    o[i] = 0;
    \\  }
    \\  U max_score = Limits<U>::finite_min;
    \\  U sum_exp_score = 0;
    \\  for (int i = simd_gid; i < N; i += BN) {
    \\    for (int j = 0; j < qk_per_thread; j++) {
    \\      k[j] = keys[j];
    \\    }
    \\    U score = 0;
    \\    for (int j = 0; j < qk_per_thread; j++) {
    \\      score += q[j] * k[j];
    \\    }
    \\    score = simd_sum(score);
    \\    U new_max = max(max_score, score);
    \\    U factor = fast::exp(max_score - new_max);
    \\    U exp_score = fast::exp(score - new_max);
    \\    max_score = new_max;
    \\    sum_exp_score = sum_exp_score * factor + exp_score;
    \\    for (int j = 0; j < v_per_thread; j++) {
    \\      o[j] = o[j] * factor + exp_score * values[j];
    \\    }
    \\    keys += inner_k_stride;
    \\    values += inner_v_stride;
    \\  }
    \\  if (simd_lid == 0) {
    \\    max_scores[simd_gid] = max_score;
    \\    sum_exp_scores[simd_gid] = sum_exp_score;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  max_score = max_scores[simd_lid];
    \\  U new_max = simd_max(max_score);
    \\  U factor = fast::exp(max_score - new_max);
    \\  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);
    \\  for (int i = 0; i < v_per_thread; i++) {
    \\    outputs[simd_lid * BD + simd_gid] = o[i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    \\    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (simd_lid == 0) {
    \\    for (int i = 0; i < v_per_thread; i++) {
    \\      op[i] = static_cast<T>(o[i]);
    \\    }
    \\  }
;

var pass1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var pass2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var onepass_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Compiles (once, cached in `slot`) a Metal kernel MLX builds from `src`; q, k and v are read in place through their strides.
pub fn kernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    // never row-contiguous: q, k and v are read in place through their strides (a copy of the KV view would be the
    // very cost this path removes)
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// MLX `sdpa_vector_2pass` block count for one decode call (`n_simds` = gqa x 1) with `n` keys, on GPU class `devc`
/// (the last character of the architecture string), with MLX_SDPA_BLOCKS's override already read (0 = unset).
pub fn decodeBlocks(devc: u8, gqa: c_int, n: c_int, blocks_env: c_int) c_int {
    const n_simds = gqa;
    var blocks: c_int = undefined;
    if (devc == 's') {
        blocks = 64;
        if (n > 1024 and n_simds > 4) {
            if (n <= 8192) {
                blocks = 128;
            } else if (n <= 32768) {
                blocks = 256;
            } else if (n <= 65536) {
                blocks = 512;
            } else {
                blocks = 1024;
            }
        }
    } else if (devc == 'd') {
        blocks = 128;
        if (n_simds <= 2 and n > 8192) {
            blocks = 256;
        } else if (n_simds >= 6) {
            if (n >= 16384 and n < 65536) {
                blocks = 512;
            } else if (n >= 65536) {
                blocks = 1024;
            }
        }
    } else {
        blocks = if (n_simds >= 4) 64 else 32;
    }
    if (blocks_env > 0) blocks = @divTrunc(blocks_env + 31, 32) * 32;
    return blocks;
}

/// MLX's vector-mode route for one decode call: true = the 2-pass kernels.
pub fn decodeTakesTwoPass(devc: u8, hq: c_int, hk: c_int, n: c_int) bool {
    return ((devc == 'd' or devc == 's') and n >= 1024) or (hk < hq and n >= 4096);
}

/// MLX's `_gqa_` pass-1 variant (no mask, q_len 1): its decode call does not run the body copied here.
pub fn decodeTakesGqaVariant(gqa: c_int, d: c_int, n: c_int, masked: bool) bool {
    const gqa_dims = (gqa == 8 and (d == 64 or d == 128)) or ((gqa == 12 or gqa == 16) and d == 128);
    return !masked and gqa_dims and n >= 8192;
}

var devc_cache: ?u8 = null;
var blocks_env_cache: ?c_int = null;
pub var devc_override: ?u8 = null; // test seam

/// The last character of the GPU's architecture string, which MLX's routing reads; null (never cached) when the lookup
/// fails, so the caller declines rather than guess a route.
fn gpuClass(arch_fn: *const fn ([]u8) ?[]const u8) ?u8 {
    if (devc_override) |c| return c;
    if (devc_cache) |c| return c;
    var buf: [128]u8 = undefined;
    const arch = arch_fn(&buf) orelse return null;
    if (arch.len == 0) return null;
    devc_cache = arch[arch.len - 1];
    return devc_cache;
}

fn sdpaBlocksEnv() c_int {
    if (blocks_env_cache) |v| return v;
    var v: c_int = 0;
    if (std.c.getenv("MLX_SDPA_BLOCKS")) |p| v = std.fmt.parseInt(c_int, std.mem.sliceTo(p, 0), 10) catch 0;
    blocks_env_cache = v;
    return v;
}

var d512_min_kl_cache: ?c_int = null;

fn sdpaD512MinKl() c_int {
    if (d512_min_kl_cache) |v| return v;
    var v: c_int = 1024;
    if (std.c.getenv("MLX_SDPA_D512_MIN_KL")) |p| v = std.fmt.parseInt(c_int, std.mem.sliceTo(p, 0), 10) catch 1024;
    d512_min_kl_cache = v;
    return v;
}

/// MLX `has_fused_kernel` for a head-dim-512 decode call (one query row): the vector kernels serve it only at gqa 8,
/// without an array mask, from `min_kl` keys, unless `min_kl` is 0.
pub fn decodeD512TakesVector(gqa: c_int, n: c_int, masked: bool, min_kl: c_int) bool {
    const always = min_kl == 0;
    if (!always and gqa != 8) return false;
    if (!always and masked) return false;
    return n >= min_kl;
}

pub const Route = enum { two_pass, one_pass };

/// One fused attention for every row of `q` [1, Hq, rows, D] (read in place, last stride 1) against the layer's KV
/// view `k`/`v` [1, Hk, kL, D] whose last key is the block's last row; `abs_last` is that row's absolute key count.
/// `window` > 0 is a sliding layer (a row reads its last min(abs, window) keys, with `zero_mask` [1, 1, 1, window]
/// once abs > window); 0 reads every key. Same contract as transformer.zig's `sdpaRowsAsDecode`; null declines.
pub fn sdpa(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    abs_last: c_int,
    window: c_int,
    zero_mask: mlx.mlx_array,
    arch_fn: *const fn ([]u8) ?[]const u8,
    route_out: ?*Route,
) !?mlx.mlx_array {
    const p = plan(s, q, k, v, abs_last, window, zero_mask, arch_fn) orelse return null;
    if (route_out) |ro| ro.* = p.route;
    return try run(s, q, k, v, scale, zero_mask, &p);
}

/// What `plan` decides for one verify block, all host data: the route, the per-row table (layout above the kernels) and
/// the launch sizes.
pub const Plan = struct {
    route: Route,
    tab: [MAX_ROWS * 4 + 1]i32,
    hq: c_int,
    hk: c_int,
    gqa: c_int,
    rows: c_int,
    d: c_int,
    max_blocks: c_int,
    /// Some row reads decode's float mask (pass 1's MASK template argument).
    any_mask: bool,

    /// The table's used entries: rows * 4 + 1.
    pub fn table(self: *const Plan) []const i32 {
        return self.tab[0..@intCast(self.rows * 4 + 1)];
    }
};

/// The gate and the per-row table of `sdpa`, without a dispatch: null declines (the caller keeps the per-row path).
pub fn plan(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    abs_last: c_int,
    window: c_int,
    zero_mask: mlx.mlx_array,
    arch_fn: *const fn ([]u8) ?[]const u8,
) ?Plan {
    if (!mlx.streamIsGpu(s)) return null;
    for ([_]mlx.mlx_array{ q, k, v }) |a| if (mlx.mlx_array_dtype(a) != .bfloat16) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (qs.len != 4 or ks.len != 4 or vs.len != 4 or qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
    const hq = qs[1];
    const rows = qs[2];
    const d = qs[3];
    const hk = ks[1];
    const kl = ks[2];
    if (rows < 2 or rows > MAX_ROWS) return null;
    if (ks[3] != d or vs[3] != d or vs[1] != hk or vs[2] != kl) return null;
    if (d != 256 and d != 512) return null;
    if (hk < 1 or @rem(hq, hk) != 0) return null;
    const gqa = @divExact(hq, hk);
    if (32 * gqa > 1024) return null;
    const qst = mlx.mlx_array_strides(q);
    const kst = mlx.mlx_array_strides(k);
    const vst = mlx.mlx_array_strides(v);
    if (qst[3] != 1 or kst[3] != 1 or vst[3] != 1) return null;

    // The narrow gate: only the shapes the served-forward trace shows, on the GPU class it ran on. Sliding layers: head dim
    // 256, gqa 2, window 1,024; global layers: head dim 512, gqa 8, every key. MLX's routing switches
    // (MLX_SDPA_BLOCKS, MLX_SDPA_D512_MIN_KL) set at all decline too. Everything else keeps the per-row path.
    const devc = gpuClass(arch_fn) orelse return null;
    if (devc != 's') return null;
    const sliding = d == 256 and gqa == 2 and window == 1024;
    const global = d == 512 and gqa == 8 and window == 0;
    if (!sliding and !global) return null;
    if (std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null) return null;
    const blocks_env = sdpaBlocksEnv();
    var tab: [MAX_ROWS * 4 + 1]i32 = undefined;
    var n_two: c_int = 0;
    var any_mask = false;
    var max_blocks: c_int = 0;
    var r: c_int = 0;
    while (r < rows) : (r += 1) {
        const behind = rows - 1 - r;
        const abs_r = abs_last - behind;
        const end = kl - behind;
        const n = if (window > 0) @min(abs_r, window) else abs_r;
        if (n < 1 or n > end) return null;
        const masked = window > 0 and abs_r > window;
        if (masked) {
            if (zero_mask.ctx == null or mlx.mlx_array_dtype(zero_mask) != .bfloat16) return null;
            const ms = mlx.getShape(zero_mask);
            if (ms.len != 4 or ms[0] != 1 or ms[1] != 1 or ms[2] != 1 or ms[3] != n) return null;
            any_mask = true;
        }
        // Narrow gate, per row: the two-pass shapes are a sliding row past the window (decode's float mask, N 1,024) and a
        // global row with N >= 1,024 (no mask); the one-pass shape is a sliding row inside the window (N < 1,024, no mask).
        // A global row under 1,024 keys (MLX's composed fallback serves head dim 512 there) and a sliding row at exactly
        // N 1,024 without the mask decline.
        const narrow_two = (sliding and masked and n == window) or (global and !masked and n >= 1024);
        const narrow_one = sliding and !masked and n < 1024;
        if (!narrow_two and !narrow_one) return null;
        // MLX serves a head-dim-512 decode call with the vector kernels only at gqa 8, without an array mask, from
        // MLX_SDPA_D512_MIN_KL keys (default 1,024; 0 always), else with its composed fallback (`has_fused_kernel`)
        if (d == 512 and !decodeD512TakesVector(gqa, n, masked, sdpaD512MinKl())) return null;
        const two = decodeTakesTwoPass(devc, hq, hk, n);
        if (two != narrow_two) return null; // MLX's route and the narrow shape must agree
        if (two) {
            if (decodeTakesGqaVariant(gqa, d, n, masked)) return null;
            n_two += 1;
        } else if (masked) return null; // the one-pass copy carries no mask
        const blocks: c_int = if (two) decodeBlocks(devc, gqa, n, blocks_env) else 0;
        if (two and @rem(blocks, 32) != 0) return null; // pass 2 reads blocks in 32s
        max_blocks = @max(max_blocks, blocks);
        const ru: usize = @intCast(r);
        tab[ru * 4 + 0] = end - n;
        tab[ru * 4 + 1] = n;
        tab[ru * 4 + 2] = blocks;
        tab[ru * 4 + 3] = if (masked) 1 else 0;
    }
    if (n_two != 0 and n_two != rows) return null; // rows straddle MLX's route boundary: the per-row path serves them
    const route: Route = if (n_two == rows) .two_pass else .one_pass;
    const ru: usize = @intCast(rows);
    tab[ru * 4] = max_blocks;
    return .{ .route = route, .tab = tab, .hq = hq, .hk = hk, .gqa = gqa, .rows = rows, .d = d, .max_blocks = max_blocks, .any_mask = any_mask };
}

/// The per-call arrays one plan's dispatches read: the row table on the device and the scale.
pub const Bound = struct {
    rowtab: mlx.mlx_array,
    scale_arr: mlx.mlx_array,

    pub fn init(p: *const Plan, scale: f32) Bound {
        const t = p.table();
        return .{
            .rowtab = mlx.mlx_array_new_data(@ptrCast(t.ptr), &[_]c_int{@intCast(t.len)}, 1, .int32),
            .scale_arr = mlx.mlx_array_new_float(scale),
        };
    }

    pub fn deinit(self: Bound) void {
        _ = mlx.mlx_array_free(self.rowtab);
        _ = mlx.mlx_array_free(self.scale_arr);
    }
};

/// Every input pass 1 reads, for one two-pass block. All arrays are borrowed (the callee frees none of them).
pub const Pass1In = struct {
    s: mlx.mlx_stream,
    /// [1, hq, rows, d] bf16, read in place through its strides (last stride 1; may be a transposed view).
    q: mlx.mlx_array,
    /// [1, hk, kL, d] bf16 strided views of the KV cache (last stride 1). K and V are separate buffers.
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    /// Decode's all-zero sliding mask [1, 1, 1, window] (contiguous or stride-0 broadcast) when `masked`; otherwise
    /// `q` stands in and is never read as a mask.
    fmask: mlx.mlx_array,
    /// The device copy of `tab` (int32, rows * 4 + 1 entries).
    rowtab: mlx.mlx_array,
    /// `scale` as a float32 scalar array.
    scale_arr: mlx.mlx_array,
    scale: f32,
    /// The host row table: [r * 4 + 0] key start in the view, [+1] N_r, [+2] blocks_r, [+3] 1 when the row reads the
    /// mask; [rows * 4] max_blocks.
    tab: []const i32,
    hq: c_int,
    hk: c_int,
    gqa: c_int,
    rows: c_int,
    d: c_int,
    max_blocks: c_int,
    masked: bool,
};

/// Pass 1's outputs, owned by the caller (created empty by `init`, freed by `deinit`): partials [hq, rows, max_blocks, d]
/// bf16, sums and maxs [hq, rows, max_blocks] float32, at index ((q_head * rows + row) * max_blocks + block). Only blocks
/// below each row's blocks_r are defined; pass 2 reads nothing else.
pub const Pass1Out = struct {
    partials: mlx.mlx_array,
    sums: mlx.mlx_array,
    maxs: mlx.mlx_array,

    pub fn init() Pass1Out {
        return .{ .partials = mlx.mlx_array_new(), .sums = mlx.mlx_array_new(), .maxs = mlx.mlx_array_new() };
    }

    pub fn deinit(self: *Pass1Out) void {
        _ = mlx.mlx_array_free(self.partials);
        _ = mlx.mlx_array_free(self.sums);
        _ = mlx.mlx_array_free(self.maxs);
    }
};

/// Test seam for the pass 1 race (`verify_attn_race.zig`): false in serving, where nothing sets it; only the race's identity
/// test and timing ubench turn it on. While it is on, `runPass1` offers each call to the race hook first.
pub var race_override: bool = false;
/// Calls the race hook took (returned true) and declined (returned false), for the race tests' route checks.
pub var race_taken: u64 = 0;
pub var race_declined: u64 = 0;

/// Serving's switch for the paired-head pass 1 (transformer.zig `verifyAttnPass1Paired`, MLX_SERVE_VERIFY_ATTN_PASS1_PAIRED):
/// set before each served `sdpa` call and cleared after it; while on, `runPass1` offers each call to the race hook's kernel,
/// as `race_override` does in the tests.
pub var served_pass1_paired: bool = false;

/// Pass 1 for one two-pass block: the race hook when `race_override` or `served_pass1_paired` is on and it takes the call,
/// else the current kernel.
pub fn runPass1(in: *const Pass1In, out: *Pass1Out) !void {
    if (race_override or served_pass1_paired) {
        if (try race.verifyAttnPass1Race(in, out)) {
            race_taken += 1;
            return;
        }
        race_declined += 1;
    }
    try pass1Current(in, out);
}

/// The current pass 1 kernel (MLX sdpa_vector_2pass_1 with the per-row table): grid (32 * hk, gqa * rows, max_blocks),
/// threadgroup (32, gqa, 1).
pub fn pass1Current(in: *const Pass1In, out: *Pass1Out) !void {
    const p1 = try kernel(&pass1_kernel, "lesto_verify_attn_rows_2p1", &.{ "qin", "kin", "vin", "fmask", "rowtab", "scale" }, &.{ "partials", "sums", "maxs" }, PASS1);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks, in.d }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ in.hq, in.rows, in.max_blocks }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * in.hk, in.gqa * in.rows, in.max_blocks));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, in.gqa, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", in.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", in.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", in.gqa));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "MASK", in.masked));
    const ins = [_]mlx.mlx_array{ in.q, in.k, in.v, in.fmask, in.rowtab, in.scale_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, p1, in_vec, cfg, in.s));
    try mlx.check(mlx.mlx_vector_array_get(&out.partials, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.sums, parts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.maxs, parts, 2));
}

/// Pass 2 (MLX sdpa_vector_2pass_2): merges each row's blocks_r partials into out [1, hq, rows, d] bf16 (caller frees).
pub fn runPass2(in: *const Pass1In, parts: *const Pass1Out) !mlx.mlx_array {
    const p2 = try kernel(&pass2_kernel, "lesto_verify_attn_rows_2p2", &.{ "partials", "sums", "maxs", "rowtab" }, &.{"out"}, PASS2);
    const cfg2 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg2);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg2, &[_]c_int{ 1, in.hq, in.rows, in.d }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg2, 1024 * in.hq, in.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg2, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg2, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "D", in.d));
    const ins2 = [_]mlx.mlx_array{ parts.partials, parts.sums, parts.maxs, in.rowtab };
    const in2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
    defer _ = mlx.mlx_vector_array_free(in2);
    var res = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(res);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&res, p2, in2, cfg2, in.s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, res, 0));
    return out;
}

/// Pass 1's inputs for a two-pass plan, borrowing `b`'s arrays.
pub fn pass1In(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, zero_mask: mlx.mlx_array, p: *const Plan, b: *const Bound) Pass1In {
    return .{
        .s = s,
        .q = q,
        .k = k,
        .v = v,
        // decode's mask when a row reads it; otherwise any bf16 array stands in (MASK = false never reads it)
        .fmask = if (p.any_mask) zero_mask else q,
        .rowtab = b.rowtab,
        .scale_arr = b.scale_arr,
        .scale = scale,
        .tab = p.table(),
        .hq = p.hq,
        .hk = p.hk,
        .gqa = p.gqa,
        .rows = p.rows,
        .d = p.d,
        .max_blocks = p.max_blocks,
        .masked = p.any_mask,
    };
}

/// The dispatches for a block `plan` accepted: the one-pass kernel, or pass 1 then pass 2. Returns [1, hq, rows, d] bf16.
pub fn run(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, zero_mask: mlx.mlx_array, p: *const Plan) !mlx.mlx_array {
    const b = Bound.init(p, scale);
    defer b.deinit();
    if (p.route == .one_pass) {
        const ok = try kernel(&onepass_kernel, "lesto_verify_attn_rows_1p", &.{ "qin", "kin", "vin", "rowtab", "scale" }, &.{"out"}, ONEPASS);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, p.hq, p.rows, p.d }, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1024 * p.hq, p.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1024, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", p.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", p.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", p.gqa));
        const ins = [_]mlx.mlx_array{ q, k, v, b.rowtab, b.scale_arr };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var res = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(res);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&res, ok, in_vec, cfg, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, res, 0));
        return out;
    }
    const in = pass1In(s, q, k, v, scale, zero_mask, p, &b);
    var parts = Pass1Out.init();
    defer parts.deinit();
    try runPass1(&in, &parts);
    return runPass2(&in, &parts);
}

test "verify-attn-rows: the block count and route follow MLX's host formula" {
    const testing = std.testing;
    // M4 Pro / M3 Pro class ('s'): decode at gqa 2 is 64 blocks at any N; gqa 8 is 64 at N 1024, 128 to 8192, 256 above
    try testing.expectEqual(@as(c_int, 64), decodeBlocks('s', 2, 1024, 0));
    try testing.expectEqual(@as(c_int, 64), decodeBlocks('s', 2, 50000, 0));
    try testing.expectEqual(@as(c_int, 64), decodeBlocks('s', 8, 1024, 0));
    try testing.expectEqual(@as(c_int, 128), decodeBlocks('s', 8, 1025, 0));
    try testing.expectEqual(@as(c_int, 128), decodeBlocks('s', 8, 8192, 0));
    try testing.expectEqual(@as(c_int, 256), decodeBlocks('s', 8, 8193, 0));
    try testing.expectEqual(@as(c_int, 96), decodeBlocks('s', 8, 8193, 70));
    try testing.expect(decodeTakesTwoPass('s', 16, 8, 1024));
    try testing.expect(!decodeTakesTwoPass('s', 16, 8, 1023));
    try testing.expect(!decodeTakesTwoPass('g', 16, 8, 4095));
    try testing.expect(decodeTakesTwoPass('g', 16, 8, 4096));
    try testing.expect(!decodeD512TakesVector(8, 1023, false, 1024));
    try testing.expect(decodeD512TakesVector(8, 1024, false, 1024));
    try testing.expect(!decodeD512TakesVector(4, 5000, false, 1024));
    try testing.expect(!decodeD512TakesVector(8, 5000, true, 1024));
    try testing.expect(decodeD512TakesVector(4, 3, true, 0));
    try testing.expect(!decodeTakesGqaVariant(8, 512, 9000, false));
    try testing.expect(decodeTakesGqaVariant(8, 128, 9000, false));
}
