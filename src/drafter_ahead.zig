//! Draft-ahead attention helpers driven by a device-side accepted count `a`
//! (int32 shape [] or [1] holding 0, 1 or 2), with no host read, eval or sync.
const std = @import("std");
const mlx = @import("mlx.zig");

/// One comparison against a verify row. Both greedy [1,1] and [1] drafts
/// have one element; normalize the result to [1] for take_axis and RoPE.
fn rowMatches(s: mlx.mlx_stream, draft: mlx.mlx_array, ids: mlx.mlx_array, row: c_int) !mlx.mlx_array {
    // The row indices here are static: use views, not two extra gathers.
    var id = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(id);
    try mlx.check(mlx.mlx_slice(&id, ids, &.{row}, 1, &.{row + 1}, 1, &.{1}, 1, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_equal(&eq, draft, id, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, eq, &.{1}, 1, s));
    return out;
}

/// Length of the matching prefix, not the number of matching positions.
/// The verify's last (bonus) row never participates in the comparison.
pub fn deviceAccepted(s: mlx.mlx_stream, drafts: [2]mlx.mlx_array, ids: mlx.mlx_array) !mlx.mlx_array {
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, ids, &.{-1}, 1, s));
    const first = try rowMatches(s, drafts[0], flat, 0);
    defer _ = mlx.mlx_array_free(first);
    const second = try rowMatches(s, drafts[1], flat, 1);
    defer _ = mlx.mlx_array_free(second);
    const zero = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero);
    const one = mlx.mlx_array_new_int(1);
    defer _ = mlx.mlx_array_free(one);
    const two = mlx.mlx_array_new_int(2);
    defer _ = mlx.mlx_array_free(two);
    var matched = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(matched);
    try mlx.check(mlx.mlx_where(&matched, second, two, one, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_where(&out, first, matched, zero, s));
    return out;
}

/// Bound the index before *any* gather, offset, mask or key-count use.
pub fn clampDeviceCount(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    if (a.ctx == null or mlx.mlx_array_dtype(a) != .int32 or mlx.mlx_array_size(a) != 1) return error.InvalidDeviceCount;
    const zero = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero);
    const two = mlx.mlx_array_new_int(2);
    defer _ = mlx.mlx_array_free(two);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_clip(&out, a, zero, two, s));
    return out;
}

// At 1024 rows masked SDPA can already round differently from the kept prefix.
pub const short_max_rows = 1023;

/// All layers start at row zero. Number the rows relative to anchor + 1
/// (= rows - 2), so only the last two indices, 0 and 1, can fail index < a.
/// These are ordinary lazy MLX ops: changing rows needs no kernel or config.
pub fn shortKeepMask(s: mlx.mlx_stream, a: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
    if (rows < 4 or rows > short_max_rows) return error.InvalidShortLength;
    if (a.ctx == null or mlx.mlx_array_dtype(a) != .int32 or mlx.mlx_array_size(a) != 1) return error.InvalidDeviceCount;
    var relative = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(relative);
    try mlx.check(mlx.mlx_arange(&relative, @floatFromInt(2 - rows), 2, 1, .int32, s));
    var keep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keep);
    try mlx.check(mlx.mlx_less(&keep, relative, a, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, keep, &.{ 1, 1, 1, rows }, 4, s));
    return out;
}

const SLIDING_KEEP_MASK_SOURCE =
    \\  const int i = int(thread_position_in_grid.x);
    \\  if (i < win + 2) {
    \\    const int lo = a1[0];
    \\    mask[i] = (i >= lo) && (i < lo + win);
    \\  }
;

var sliding_mask_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sliding_mask_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var sliding_mask_cfg_window: c_int = 0;

fn slidingKeepMaskGpu(s: mlx.mlx_stream, a: mlx.mlx_array, window: c_int) !mlx.mlx_array {
    const n = window + 2;
    const k = sliding_mask_kernel orelse blk: {
        const input_names = [_][*:0]const u8{ "a1", "win" };
        const output_names = [_][*:0]const u8{"mask"};
        const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kk = mlx.mlx_fast_metal_kernel_new("lesto_drafter_sliding_keep_mask", in_vec, out_vec, SLIDING_KEEP_MASK_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        sliding_mask_kernel = kk;
        break :blk kk;
    };
    if (sliding_mask_cfg == null or sliding_mask_cfg_window != window) {
        if (sliding_mask_cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
        sliding_mask_cfg = null;
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ 1, 1, 1, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, out_shape.len, .bool_));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(n, @as(c_int, 256)), 1, 1));
        sliding_mask_cfg = c;
        sliding_mask_cfg_window = window;
    }

    var a_reshaped: mlx.mlx_array = .{ .ctx = null };
    defer if (a_reshaped.ctx != null) {
        _ = mlx.mlx_array_free(a_reshaped);
    };
    const a1 = if (mlx.mlx_array_ndim(a) == 0) blk: {
        a_reshaped = mlx.mlx_array_new();
        const one = [_]c_int{1};
        try mlx.check(mlx.mlx_reshape(&a_reshaped, a, &one, 1, s));
        break :blk a_reshaped;
    } else a;

    const win = mlx.mlx_array_new_int(window);
    defer _ = mlx.mlx_array_free(win);

    const ins = [_]mlx.mlx_array{ a1, win };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, in_vec, sliding_mask_cfg.?, s));
    var mask = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_vector_array_get(&mask, outs, 0));
    return mask;
}

fn slidingKeepMaskOps(s: mlx.mlx_stream, a: mlx.mlx_array, window: c_int) !mlx.mlx_array {
    const n = window + 2;
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_arange(&idx, 0, @floatFromInt(n), 1, .int32, s));

    var ge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ge);
    try mlx.check(mlx.mlx_greater_equal(&ge, idx, a, s));

    const win = mlx.mlx_array_new_int(window);
    defer _ = mlx.mlx_array_free(win);
    var hi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hi);
    try mlx.check(mlx.mlx_add(&hi, a, win, s));

    var lt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lt);
    try mlx.check(mlx.mlx_less(&lt, idx, hi, s));

    var keep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keep);
    try mlx.check(mlx.mlx_logical_and(&keep, ge, lt, s));

    const out_shape = [_]c_int{ 1, 1, 1, n };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, keep, &out_shape, out_shape.len, s));
    return out;
}

/// Index the verify tail, not the ring buffer: row zero is at anchor + 1 - window.
/// Returns a bool array [1, 1, 1, window + 2], true at indices a .. a + window - 1
/// and false at the other 2, built on `s` from the device int32 value `a` (shape []
/// or [1]) with no host read, eval or sync, usable as the "array" mask of
/// mlx_fast_scaled_dot_product_attention.
pub fn slidingKeepMask(s: mlx.mlx_stream, a: mlx.mlx_array, window: c_int) !mlx.mlx_array {
    if (window < 1 or window > std.math.maxInt(c_int) - 2) return error.InvalidSlidingWindow;
    if (a.ctx == null or mlx.mlx_array_dtype(a) != .int32) return error.InvalidDeviceCount;
    const ash = mlx.getShape(a);
    if (!(ash.len == 0 or (ash.len == 1 and ash[0] == 1))) return error.InvalidDeviceCount;
    if (mlx.streamIsGpu(s)) return slidingKeepMaskGpu(s, a, window);
    return slidingKeepMaskOps(s, a, window);
}
