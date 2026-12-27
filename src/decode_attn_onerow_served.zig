//! Opt-in served route for one-row global decode attention (Gemma 4 26B-A4B:
//! D=512, 16 query heads over 2 KV heads, GQA 8, unmasked, 1 row).
//!
//! What serves:
//!   Two call sites only: the target model's one-row global decode branch in
//!   `gemma4MoeAttnWith` (`src/transformer.zig`), and the drafter's unmasked
//!   one-row cross-attention over the target's KV (`src/drafter.zig`). When
//!   taken, pass 1 runs `decode_attn_onerow_kernel.dispatch` and pass 2 runs
//!   `verify_attn_rows.runPass2`, returning a [1, 16, 1, 512] bf16 array owned
//!   by the caller. Any declined call runs MLX's stock
//!   `mlx_fast_scaled_dot_product_attention` unchanged.
//!
//! The gate:
//!   Takes a call only when the switch is on, the stream is a GPU stream, the
//!   GPU architecture class (last byte of the architecture string) is 's',
//!   neither MLX_SDPA_BLOCKS nor MLX_SDPA_D512_MIN_KL is set, q is
//!   [1, 16, 1, 512] and k/v are [1, 2, kL, 512] all bfloat16 with last stride
//!   1, reading all N = kL keys from start 0, N >= 1024 and N >= min_keys
//!   (default 5120), and MLX's block count `vr.decodeBlocks('s', 8, N, 0)` is
//!   in bounds and a multiple of 32. Never inspects buffer handles or pointer
//!   addresses and never evaluates or synchronizes on the stream.
//!
//! The switch:
//!   LESTO_DECODE_ATTN_ONEROW is on by default and off only when equal to
//!   "0" (measured faster at 8k and 16k keys with identical replies, and level
//!   below the gate). LESTO_DECODE_ATTN_ONEROW_MIN_KEYS accepts a whole decimal integer
//!   in 1024..1048576 (unset defaults to 5120; any other value is refused and
//!   5120 is used). Both are read once per process; when off, `sdpa` returns
//!   null immediately with no environment read and no dispatch.
//!
//! Log records:
//!   `logAtLoad` logs once per process from `Transformer.init` under
//!   `[decode-attn-onerow]` reporting switch off or on with min_keys (plus a
//!   refused line when the gate env value was invalid). The first call taken
//!   logs once under `[decode-attn-onerow]` with its key count N.
//!
//! Why the result is bit for bit the MLX call's:
//!   For D=512, GQA 8, unmasked, 1 query row at N >= 1024 on an 's' class GPU
//!   with MLX's routing overrides unset, MLX dispatches `sdpa_vector_2pass_1`
//!   and `sdpa_vector_2pass_2` with `blocks = vr.decodeBlocks('s', 8, N, 0)`.
//!   `decode_attn_onerow_kernel.dispatch` preserves identical lane ownership,
//!   sequential dot order, strict ascending key order, exact `fast::exp`
//!   difference expressions (preserving NaN/+Inf bit patterns), bf16 partial
//!   rounding, and 2-byte-safe packed loads for unaligned or aliased views,
//!   producing pass-1 partials, sums and maxs bit-identical to `vr.pass1Current`
//!   (a copy of `sdpa_vector_2pass_1`); `vr.runPass2` is a statement-for-
//!   statement copy of `sdpa_vector_2pass_2` over the same block count.
const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const vr = @import("verify_attn_rows.zig");
const kernel = @import("decode_attn_onerow_kernel.zig");
const bit_identity = @import("bit_identity.zig");
const io_util = @import("io_util.zig");

const HQ: c_int = 16;
const HK: c_int = 2;
const HD: c_int = 512;
const GQA: c_int = 8;

const DEFAULT_MIN_KEYS: c_int = 5120;
const MIN_KEYS_LO: c_int = 1024;
const MIN_KEYS_HI: c_int = 1_048_576;

pub const MinKeys = struct {
    value: c_int,
    refused: bool,
};

/// Test-only overrides (never set in serving).
pub var test_on: ?bool = null;
pub var test_min_keys: ?c_int = null;

/// Calls taken and declined while the switch is on.
pub var taken: u64 = 0;
pub var declined: u64 = 0;

/// Device-key-count calls taken and declined while the switch is on.
pub var dk_taken: u64 = 0;
pub var dk_declined: u64 = 0;

var env_on: ?bool = null;
var env_min_keys: ?MinKeys = null;
var routing_override_cache: ?bool = null;
var devc_cache: ?u8 = null;
var devc_cache_fn: ?*const fn ([]u8) ?[]const u8 = null;
var load_logged: bool = false;
var first_take_logged: bool = false;

/// Parses LESTO_DECODE_ATTN_ONEROW: on unless exactly "0".
pub fn switchOnFrom(raw: ?[*:0]const u8) bool {
    const v = raw orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// Parses LESTO_DECODE_ATTN_ONEROW_MIN_KEYS: a whole decimal integer in
/// 1024..1048576 with nothing else in it; unset means 5120 (not refused);
/// any other value is refused and 5120 is used.
pub fn minKeysFrom(raw: ?[*:0]const u8) MinKeys {
    const p = raw orelse return .{ .value = DEFAULT_MIN_KEYS, .refused = false };
    const s = std.mem.span(p);
    if (s.len == 0) return .{ .value = DEFAULT_MIN_KEYS, .refused = true };
    var acc: u64 = 0;
    for (s) |c| {
        if (c < '0' or c > '9') return .{ .value = DEFAULT_MIN_KEYS, .refused = true };
        acc = acc * 10 + @as(u64, c - '0');
        if (acc > @as(u64, @intCast(MIN_KEYS_HI))) return .{ .value = DEFAULT_MIN_KEYS, .refused = true };
    }
    const v: c_int = @intCast(acc);
    if (v < MIN_KEYS_LO or v > MIN_KEYS_HI) return .{ .value = DEFAULT_MIN_KEYS, .refused = true };
    return .{ .value = v, .refused = false };
}

fn envSwitchOn() bool {
    if (env_on) |v| return v;
    env_on = switchOnFrom(std.c.getenv("LESTO_DECODE_ATTN_ONEROW"));
    return env_on.?;
}

fn envMinKeys() MinKeys {
    if (env_min_keys) |v| return v;
    env_min_keys = minKeysFrom(std.c.getenv("LESTO_DECODE_ATTN_ONEROW_MIN_KEYS"));
    return env_min_keys.?;
}

fn switchOn() bool {
    if (test_on) |v| return v;
    return envSwitchOn();
}

fn activeMinKeys() c_int {
    if (test_min_keys) |v| return v;
    return envMinKeys().value;
}

fn mlxRoutingOverrideSet() bool {
    if (routing_override_cache) |v| return v;
    const v = std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null;
    routing_override_cache = v;
    return v;
}

fn gpuClass(arch_fn: *const fn ([]u8) ?[]const u8) ?u8 {
    if (devc_cache_fn) |cached_fn| {
        if (cached_fn == arch_fn) return devc_cache;
    }
    var buf: [128]u8 = undefined;
    const arch = arch_fn(&buf) orelse return null;
    if (arch.len == 0) return null;
    const c = arch[arch.len - 1];
    devc_cache_fn = arch_fn;
    devc_cache = c;
    return c;
}

/// Logs the switch and gate state once per process at the first model load.
pub fn logAtLoad() void {
    if (load_logged) return;
    load_logged = true;
    const on = envSwitchOn();
    const mk = envMinKeys();
    if (on) {
        log.info("[decode-attn-onerow] switch on (default; LESTO_DECODE_ATTN_ONEROW=0 turns it off; min_keys={d})\n", .{mk.value});
    } else {
        log.info("[decode-attn-onerow] switch off (LESTO_DECODE_ATTN_ONEROW=0)\n", .{});
    }
    if (mk.refused) {
        log.info("[decode-attn-onerow] LESTO_DECODE_ATTN_ONEROW_MIN_KEYS refused: min_keys={d}\n", .{DEFAULT_MIN_KEYS});
    }
}

fn logFirstTakeOnce(n: c_int) void {
    if (first_take_logged) return;
    first_take_logged = true;
    log.info("[decode-attn-onerow] a one-row global decode call at {d} keys runs the one-row pass 1 kernel\n", .{n});
}

/// Pure host shape and length gate for the one-row global decode route.
pub fn gateTakes(devc: u8, hq: c_int, hk: c_int, rows: c_int, d: c_int, n: c_int, min_keys: c_int) bool {
    if (devc != 's') return false;
    if (hq != HQ or hk != HK or rows != 1 or d != HD) return false;
    if (n < MIN_KEYS_LO or n < min_keys) return false;
    const blocks = vr.decodeBlocks(devc, GQA, n, 0);
    if (blocks < 1 or blocks > 65536 or @rem(blocks, 32) != 0) return false;
    return true;
}

fn oneRowPlan(n: c_int) vr.Plan {
    var p: vr.Plan = .{
        .route = .two_pass,
        .tab = undefined,
        .hq = HQ,
        .hk = HK,
        .gqa = GQA,
        .rows = 1,
        .d = HD,
        .max_blocks = 0,
        .any_mask = false,
    };
    const blocks = vr.decodeBlocks('s', GQA, n, 0);
    p.tab[0] = 0;
    p.tab[1] = n;
    p.tab[2] = blocks;
    p.tab[3] = 0;
    p.tab[4] = blocks;
    p.max_blocks = blocks;
    return p;
}

/// One-row unmasked global decode attention on stream `s`. Returns null to
/// decline (caller runs MLX's stock SDPA); otherwise returns [1, 16, 1, 512]
/// bf16 owned by the caller. Dispatches asynchronously on `s` with no eval or
/// sync.
pub fn sdpa(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    arch_fn: *const fn ([]u8) ?[]const u8,
) !?mlx.mlx_array {
    if (!switchOn()) return null;
    if (!mlx.streamIsGpu(s) or mlxRoutingOverrideSet()) {
        declined += 1;
        return null;
    }
    const devc = gpuClass(arch_fn) orelse {
        declined += 1;
        return null;
    };
    if (devc != 's') {
        declined += 1;
        return null;
    }
    if (q.ctx == null or k.ctx == null or v.ctx == null) {
        declined += 1;
        return null;
    }
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16) {
        declined += 1;
        return null;
    }
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (qs.len != 4 or ks.len != 4 or vs.len != 4) {
        declined += 1;
        return null;
    }
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) {
        declined += 1;
        return null;
    }
    const hq = qs[1];
    const rows = qs[2];
    const d = qs[3];
    const hk = ks[1];
    const kl = ks[2];
    if (ks[3] != d or vs[1] != hk or vs[2] != kl or vs[3] != d) {
        declined += 1;
        return null;
    }
    const qst = mlx.mlx_array_strides(q);
    const kst = mlx.mlx_array_strides(k);
    const vst = mlx.mlx_array_strides(v);
    if (qst[3] != 1 or kst[3] != 1 or vst[3] != 1) {
        declined += 1;
        return null;
    }
    if (!gateTakes(devc, hq, hk, rows, d, kl, activeMinKeys())) {
        declined += 1;
        return null;
    }

    const p = oneRowPlan(kl);
    const b = vr.Bound.init(&p, scale);
    defer b.deinit();
    const in = vr.pass1In(s, q, k, v, scale, q, &p, &b);
    var parts = vr.Pass1Out.init();
    defer parts.deinit();
    if (!try kernel.dispatch(&in, &parts)) {
        declined += 1;
        return null;
    }
    const out = try vr.runPass2(&in, &parts);
    taken += 1;
    logFirstTakeOnce(kl);
    return out;
}

const DK_ROWTAB_SOURCE =
    \\  if (thread_position_in_grid.x == 0u) {
    \\    rowtab[0] = 0;
    \\    rowtab[1] = meta[0] + a1[0];
    \\    rowtab[2] = meta[1];
    \\    rowtab[3] = 0;
    \\    rowtab[4] = meta[1];
    \\  }
;

var dk_rowtab_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dk_rowtab_cfg: ?mlx.mlx_fast_metal_kernel_config = null;

fn buildDeviceRowtab(s: mlx.mlx_stream, n_lo: c_int, blocks: c_int, a: mlx.mlx_array) !mlx.mlx_array {
    const k = dk_rowtab_kernel orelse blk: {
        const input_names = [_][*:0]const u8{ "a1", "meta" };
        const output_names = [_][*:0]const u8{"rowtab"};
        const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kk = mlx.mlx_fast_metal_kernel_new("lesto_decode_attn_dk_rowtab", in_vec, out_vec, DK_ROWTAB_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        dk_rowtab_kernel = kk;
        break :blk kk;
    };
    const cfg = dk_rowtab_cfg orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{5}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 1, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 1, 1, 1));
        dk_rowtab_cfg = c;
        break :blk c;
    };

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

    const meta_vals = [_]i32{ @intCast(n_lo), @intCast(blocks) };
    const meta_shape = [_]c_int{2};
    const meta = mlx.mlx_array_new_data(&meta_vals, &meta_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(meta);

    const ins = [_]mlx.mlx_array{ a1, meta };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, in_vec, cfg, s));
    var rowtab = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rowtab);
    try mlx.check(mlx.mlx_vector_array_get(&rowtab, outs, 0));
    return rowtab;
}

/// The host table is a bound for dispatch and sizing. Only the device
/// rowtab supplies the actual N. All three possible lengths must use
/// exactly the same partitioning as a separate call at that length.
pub fn deviceKeysPlan(n_lo: c_int) ?vr.Plan {
    if (n_lo < MIN_KEYS_LO or n_lo > std.math.maxInt(c_int) - 2) return null;
    const n_hi = n_lo + 2;
    if (!gateTakes('s', HQ, HK, 1, HD, n_lo, MIN_KEYS_LO)) return null;
    const p = oneRowPlan(n_hi);
    if (vr.decodeBlocks('s', GQA, n_lo, 0) != p.max_blocks) return null;
    return p;
}

/// Preflight on the post-verify views, before the next query exists. The
/// 4096 speed gate for ordinary decode does not apply to device counts.
pub fn deviceKeysRoute(
    s: mlx.mlx_stream,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    arch_fn: *const fn ([]u8) ?[]const u8,
    n_lo: c_int,
    hq: c_int,
    d: c_int,
) ?vr.Plan {
    if (!switchOn() or hq != HQ or d != HD) return null;
    const p = deviceKeysPlan(n_lo) orelse return null;
    if (!mlx.streamIsGpu(s) or mlxRoutingOverrideSet()) return null;
    if ((gpuClass(arch_fn) orelse return null) != 's') return null;
    for ([_]mlx.mlx_array{ k, v }) |arr| {
        if (arr.ctx == null or mlx.mlx_array_dtype(arr) != .bfloat16) return null;
        if (!std.mem.eql(c_int, mlx.getShape(arr), &.{ 1, HK, n_lo + 2, HD })) return null;
        if (mlx.mlx_array_strides(arr)[3] != 1) return null;
    }
    return p;
}

/// One-row unmasked global decode attention on stream `s` over the first
/// `n_lo + a` keys of [1, 2, n_lo + 2, 512] views `k` and `v`, where `a` is an
/// int32 device array of shape [] or [1] holding 0, 1 or 2. Never reads `a` on
/// the host, never evaluates or synchronizes, and only enqueues work on `s`.
/// Returns null to decline (counted in `dk_declined` while the switch is on);
/// otherwise returns [1, 16, 1, 512] bf16 owned by the caller (counted in
/// `dk_taken`).
pub fn sdpaDeviceKeys(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    arch_fn: *const fn ([]u8) ?[]const u8,
    n_lo: c_int,
    a: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!switchOn()) return null;
    if (q.ctx == null or a.ctx == null or mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(a) != .int32) {
        dk_declined += 1;
        return null;
    }
    const ash = mlx.getShape(a);
    const qs = mlx.getShape(q);
    if (!(ash.len == 0 or (ash.len == 1 and ash[0] == 1)) or
        qs.len != 4 or qs[0] != 1 or qs[2] != 1 or mlx.mlx_array_strides(q)[3] != 1)
    {
        dk_declined += 1;
        return null;
    }
    const p = deviceKeysRoute(s, k, v, arch_fn, n_lo, qs[1], qs[3]) orelse {
        dk_declined += 1;
        return null;
    };
    const rowtab = try buildDeviceRowtab(s, n_lo, p.max_blocks, a);
    defer _ = mlx.mlx_array_free(rowtab);
    const scale_arr = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(scale_arr);
    const b = vr.Bound{
        .rowtab = rowtab,
        .scale_arr = scale_arr,
    };
    const in = vr.pass1In(s, q, k, v, scale, q, &p, &b);
    var parts = vr.Pass1Out.init();
    defer parts.deinit();
    if (!try kernel.dispatch(&in, &parts)) {
        dk_declined += 1;
        return null;
    }
    const out = try vr.runPass2(&in, &parts);
    dk_taken += 1;
    return out;
}

// -----------------------------------------------------------------------------
// Tests (every test name starts with `decode-attn-onerow`)
// -----------------------------------------------------------------------------

const TestCursor = struct {
    step: []const u8 = "init",
    kind: []const u8 = "-",
    keys: c_int = 0,

    fn at(self: *TestCursor, step: []const u8, kind: []const u8, keys: c_int) void {
        self.step = step;
        self.kind = kind;
        self.keys = keys;
    }
};

const MAX_ROUNDS: usize = 64;
const MAX_COPIES: usize = 48;
/// bf16 2^127: q element 0 of 2.0 times it overflows the float32 score to +Inf.
const SPIKE: f32 = 0x1p127;
const SHARED_SPIKE_KEY: c_int = 100;
const KEY0: c_int = 5;

fn testGpuArchitecture(buf: []u8) ?[]const u8 {
    var dev = mlx.mlx_device{ .ctx = null };
    if (mlx.mlx_get_default_device(&dev) != 0) return null;
    defer _ = mlx.mlx_device_free(dev);
    var info = mlx.mlx_device_info_new();
    defer _ = mlx.mlx_device_info_free(info);
    if (mlx.mlx_device_info_get(&info, dev) != 0) return null;
    var cstr: [*:0]const u8 = undefined;
    if (mlx.mlx_device_info_get_string(&cstr, info, "architecture") != 0) return null;
    const arch = std.mem.span(cstr);
    if (arch.len == 0 or arch.len > buf.len) return null;
    @memcpy(buf[0..arch.len], arch);
    return buf[0..arch.len];
}

fn testGpuClassS() !bool {
    var buf: [128]u8 = undefined;
    const arch = testGpuArchitecture(&buf) orelse return error.TestArchitectureLookupFailed;
    if (arch.len == 0) return error.TestArchitectureLookupFailed;
    return arch[arch.len - 1] == 's';
}

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const lo = mlx.mlx_array_new_float(-scale);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, shape.ptr, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, u, .bfloat16, s));
    return out;
}

fn fullBf16(shape: []const c_int, val: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const v = mlx.mlx_array_new_float(val);
    defer _ = mlx.mlx_array_free(v);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_full(&out, shape.ptr, shape.len, v, .bfloat16, s));
    return out;
}

fn setBox(src: mlx.mlx_array, start: [4]c_int, stop: [4]c_int, val: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const upd_shape = [_]c_int{ stop[0] - start[0], stop[1] - start[1], stop[2] - start[2], stop[3] - start[3] };
    const upd = try fullBf16(&upd_shape, val, s);
    defer _ = mlx.mlx_array_free(upd);
    const step = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice_update(&out, src, upd, &start, 4, &stop, 4, &step, 4, s));
    return out;
}

/// A [1, HK, kl, HD] view into a [1, HK, kl + 37, width] cache buffer starting
/// at key KEY0 and last-dim offset `off` (head stride exceeds kl * HD as in
/// serving). When `spike >= 0`, that key's element 0 is SPIKE in both KV heads.
fn kvView(rnd: std.Random, kl: c_int, scale: f32, width: c_int, off: c_int, spike: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var buf = try randBf16(rnd, &[_]c_int{ 1, HK, kl + 37, width }, scale, s);
    defer _ = mlx.mlx_array_free(buf);
    if (spike >= 0) {
        const at = KEY0 + spike;
        const nb = try setBox(buf, .{ 0, 0, at, off }, .{ 1, HK, at + 1, off + 1 }, SPIKE, s);
        _ = mlx.mlx_array_free(buf);
        buf = nb;
    }
    const start = [_]c_int{ 0, 0, KEY0, off };
    const stop = [_]c_int{ 1, HK, kl + KEY0, off + HD };
    const step = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, buf, &start, 4, &stop, 4, &step, 4, s));
    return out;
}

/// q [1, HQ, 1, HD] as the served transposed view of [1, 1, HQ, HD]; when
/// `with_spike` is true, element 0 of every head is 2.0.
fn qArray(rnd: std.Random, with_spike: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    var b = try randBf16(rnd, &[_]c_int{ 1, 1, HQ, HD }, 1.0, s);
    defer _ = mlx.mlx_array_free(b);
    if (with_spike) {
        const nb = try setBox(b, .{ 0, 0, 0, 0 }, .{ 1, 1, HQ, 1 }, 2.0, s);
        _ = mlx.mlx_array_free(b);
        b = nb;
    }
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_transpose_axes(&out, b, &perm, 4, s));
    return out;
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

fn mlxSdpaRef(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32) !mlx.mlx_array {
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k, v, scale, "", none_mask, .{ .ctx = null }, false, s));
    return out;
}

fn servedCall(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32) !mlx.mlx_array {
    if (try sdpa(s, q, k, v, scale, &testGpuArchitecture)) |out| return out;
    return mlxSdpaRef(s, q, k, v, scale);
}

const Kind = enum { random_sep, random_kv, inf_shared, inf_tail, misaligned4, misaligned8 };

fn spiked(kind: Kind) bool {
    return kind == .inf_shared or kind == .inf_tail;
}

const KV = struct {
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    shared: bool,

    fn make(rnd: std.Random, kind: Kind, kl: c_int, rep: usize, s: mlx.mlx_stream) !KV {
        const ks: f32 = if (rep % 2 == 0) 0.05 else 0.2;
        return switch (kind) {
            .random_sep => blk: {
                const ka = try kvView(rnd, kl, ks, HD, 0, -1, s);
                errdefer _ = mlx.mlx_array_free(ka);
                const va = try kvView(rnd, kl, 1.0, HD, 0, -1, s);
                break :blk .{ .k = ka, .v = va, .shared = false };
            },
            .random_kv => .{ .k = try kvView(rnd, kl, ks, HD, 0, -1, s), .v = .{}, .shared = true },
            .inf_shared => .{ .k = try kvView(rnd, kl, 0.05, HD, 0, SHARED_SPIKE_KEY, s), .v = .{}, .shared = true },
            .inf_tail => .{ .k = try kvView(rnd, kl, 0.05, HD, 0, kl - 1, s), .v = .{}, .shared = true },
            // 520-element rows are 16-byte aligned; offset 2 starts 4 bytes in, offset 4 starts 8 bytes in.
            .misaligned4 => .{ .k = try kvView(rnd, kl, ks, 520, 2, -1, s), .v = .{}, .shared = true },
            .misaligned8 => blk: {
                const ka = try kvView(rnd, kl, ks, 520, 4, -1, s);
                errdefer _ = mlx.mlx_array_free(ka);
                const va = try kvView(rnd, kl, 1.0, 520, 4, -1, s);
                break :blk .{ .k = ka, .v = va, .shared = false };
            },
        };
    }

    fn vArr(self: *const KV) mlx.mlx_array {
        return if (self.shared) self.k else self.v;
    }

    fn deinit(self: *KV) void {
        _ = mlx.mlx_array_free(self.k);
        if (!self.shared) _ = mlx.mlx_array_free(self.v);
    }
};

// 1. Identity test

const ID_KEYS = [_]c_int{ 1024, 1025, 4095, 4096, 4097, 5119, 5120, 5121, 8192, 8193, 12288, 16384 };
/// 14 rounds x 12 lengths = 168 calls per kind; 168 x 8,192 = 1,376,256 elements >= 1,000,000.
const ID_ROUNDS = 14;

fn runIdentityPass(cur: *TestCursor, rnd: std.Random, s: mlx.mlx_stream, min_keys: c_int) !void {
    const kinds = comptime std.enums.values(Kind);
    var tallies: [kinds.len]bit_identity.Bf16Tally = @splat(.{});
    test_on = true;
    test_min_keys = min_keys;
    const tk0 = taken;
    const dc0 = declined;
    var want_tk: u64 = 0;
    var want_dc: u64 = 0;
    var calls: u64 = 0;
    for (0..ID_ROUNDS) |round| {
        for (ID_KEYS, 0..) |n, ni| {
            for (kinds, 0..) |kind, ki| {
                const kname = @tagName(kind);
                const rep = round + ni + ki;
                cur.at("make_kv", kname, n);
                var kv = try KV.make(rnd, kind, n, rep, s);
                defer kv.deinit();
                cur.at("make_q", kname, n);
                const q = try qArray(rnd, spiked(kind), s);
                defer _ = mlx.mlx_array_free(q);
                const scale: f32 = if (spiked(kind) or rep % 3 != 2) 1.0 else 0.0625;

                cur.at("mlx_ref", kname, n);
                const want = try mlxSdpaRef(s, q, kv.k, kv.vArr(), scale);
                defer _ = mlx.mlx_array_free(want);

                const expect_take = gateTakes('s', HQ, HK, 1, HD, n, min_keys);
                if (expect_take) want_tk += 1 else want_dc += 1;

                cur.at("served_sdpa", kname, n);
                const got_opt = try sdpa(s, q, kv.k, kv.vArr(), scale, &testGpuArchitecture);
                if (expect_take and got_opt == null) return error.TestUnexpectedDecline;
                if (!expect_take and got_opt != null) {
                    _ = mlx.mlx_array_free(got_opt.?);
                    return error.TestUnexpectedTake;
                }
                cur.at("served_fallback", kname, n);
                const have = got_opt orelse try mlxSdpaRef(s, q, kv.k, kv.vArr(), scale);
                defer _ = mlx.mlx_array_free(have);

                cur.at("tally_add", kname, n);
                try tallies[ki].add(have, want, s);
                calls += 1;
            }
        }
    }
    const tk = taken - tk0;
    const dc = declined - dc0;
    std.debug.print("[decode-attn-onerow] identity min_keys={d} rounds={d} calls={d} taken={d} declined={d}\n", .{ min_keys, @as(usize, ID_ROUNDS), calls, tk, dc });
    cur.at("check_counts", "-", min_keys);
    try std.testing.expectEqual(want_tk, tk);
    try std.testing.expectEqual(want_dc, dc);
    if (min_keys == MIN_KEYS_LO) {
        try std.testing.expectEqual(calls, tk);
        try std.testing.expectEqual(@as(u64, 0), dc);
    } else if (min_keys == DEFAULT_MIN_KEYS) {
        // Six lengths below 5120 and six at or above it.
        const expected_each: u64 = @intCast(@as(usize, ID_ROUNDS) * 6 * kinds.len);
        try std.testing.expectEqual(expected_each, tk);
        try std.testing.expectEqual(expected_each, dc);
    }
    var label_buf: [128]u8 = undefined;
    var failed: usize = 0;
    for (kinds, 0..) |kind, ki| {
        const kname = @tagName(kind);
        cur.at("expect_identical", kname, min_keys);
        const lbl = try std.fmt.bufPrint(&label_buf, "decode-attn-onerow min_keys={d} {s}", .{ min_keys, kname });
        tallies[ki].expectIdentical(lbl) catch {
            failed += 1;
        };
    }
    cur.at("expect_zero_failed", "-", min_keys);
    try std.testing.expectEqual(@as(usize, 0), failed);
}

fn runIdentityTest(cur: *TestCursor) !void {
    cur.at("check_gpu_backend", "-", 0);
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    cur.at("check_gpu_class", "-", 0);
    if (!try testGpuClassS()) return error.SkipZigTest;
    cur.at("check_routing_switch", "-", 0);
    if (mlxRoutingOverrideSet()) return error.TestRoutingSwitchSet;

    const prev_on = test_on;
    const prev_min = test_min_keys;
    defer {
        test_on = prev_on;
        test_min_keys = prev_min;
    }

    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xD3C_01E);
    const rnd = prng.random();

    try runIdentityPass(cur, rnd, s, MIN_KEYS_LO);
    try runIdentityPass(cur, rnd, s, DEFAULT_MIN_KEYS);

    // Switch forced off: declines without touching counters.
    cur.at("switch_off_setup", "random_kv", DEFAULT_MIN_KEYS);
    var kv = try KV.make(rnd, .random_kv, DEFAULT_MIN_KEYS, 0, s);
    defer kv.deinit();
    const q = try qArray(rnd, false, s);
    defer _ = mlx.mlx_array_free(q);
    test_on = false;
    test_min_keys = MIN_KEYS_LO;
    const tk0 = taken;
    const dc0 = declined;
    cur.at("switch_off_sdpa", "random_kv", DEFAULT_MIN_KEYS);
    const off_out = try sdpa(s, q, kv.k, kv.vArr(), 1.0, &testGpuArchitecture);
    if (off_out) |a| {
        _ = mlx.mlx_array_free(a);
        return error.TestSwitchOffTook;
    }
    try std.testing.expectEqual(tk0, taken);
    try std.testing.expectEqual(dc0, declined);
}

test "decode-attn-onerow identity: served route matches MLX SDPA bit for bit across all six kinds at min_keys 1024 and 5120" {
    var cur: TestCursor = .{};
    runIdentityTest(&cur) catch |e| {
        if (e != error.SkipZigTest) {
            std.debug.print("[decode-attn-onerow] identity failed step={s} kind={s} keys={d} err={s}\n", .{ cur.step, cur.kind, cur.keys, @errorName(e) });
        }
        return e;
    };
}

// 2. Gate edge and parser test (host only)

fn runGateEdgeTest(cur: *TestCursor) !void {
    const testing = std.testing;

    const GateCase = struct {
        label: []const u8,
        devc: u8,
        hq: c_int,
        hk: c_int,
        rows: c_int,
        d: c_int,
        n: c_int,
        min_keys: c_int,
        want: bool,
    };
    const gate_cases = [_]GateCase{
        // Default min_keys = 5120 edges and the start of the newly declined band
        .{ .label = "default_4096", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 4096, .min_keys = DEFAULT_MIN_KEYS, .want = false },
        .{ .label = "default_4097", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 4097, .min_keys = DEFAULT_MIN_KEYS, .want = false },
        .{ .label = "default_5119", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 5119, .min_keys = DEFAULT_MIN_KEYS, .want = false },
        .{ .label = "default_5120", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 5120, .min_keys = DEFAULT_MIN_KEYS, .want = true },
        .{ .label = "default_5121", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 5121, .min_keys = DEFAULT_MIN_KEYS, .want = true },
        // min_keys = 1024 edges
        .{ .label = "mk1024_1023", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 1023, .min_keys = 1024, .want = false },
        .{ .label = "mk1024_1024", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 1024, .min_keys = 1024, .want = true },
        .{ .label = "mk1024_1025", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 1025, .min_keys = 1024, .want = true },
        // min_keys = 8192 edges
        .{ .label = "mk8192_8191", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 8191, .min_keys = 8192, .want = false },
        .{ .label = "mk8192_8192", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 8192, .min_keys = 8192, .want = true },
        .{ .label = "mk8192_8193", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 8193, .min_keys = 8192, .want = true },
        // 1023 never taken regardless of min_keys
        .{ .label = "never_1023_mk0", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 1023, .min_keys = 0, .want = false },
        .{ .label = "never_1023_mk1023", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 1023, .min_keys = 1023, .want = false },
        .{ .label = "never_0_mk0", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 0, .min_keys = 0, .want = false },
        // Each shape field off by one value (and sliding shape)
        .{ .label = "hq_15", .devc = 's', .hq = 15, .hk = 2, .rows = 1, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "hq_17", .devc = 's', .hq = 17, .hk = 2, .rows = 1, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "hk_1", .devc = 's', .hq = 16, .hk = 1, .rows = 1, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "hk_3", .devc = 's', .hq = 16, .hk = 3, .rows = 1, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "rows_0", .devc = 's', .hq = 16, .hk = 2, .rows = 0, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "rows_2", .devc = 's', .hq = 16, .hk = 2, .rows = 2, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "d_511", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 511, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "d_513", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 513, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "sliding_shape", .devc = 's', .hq = 16, .hk = 8, .rows = 1, .d = 256, .n = 4096, .min_keys = 1024, .want = false },
        // Non-'s' GPU classes declined
        .{ .label = "devc_d", .devc = 'd', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "devc_g", .devc = 'g', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 4096, .min_keys = 4096, .want = false },
        .{ .label = "devc_d_16k", .devc = 'd', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 16384, .min_keys = 1024, .want = false },
        .{ .label = "devc_g_16k", .devc = 'g', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 16384, .min_keys = 1024, .want = false },
        // Large valid lengths
        .{ .label = "valid_16384", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 16384, .min_keys = 4096, .want = true },
        .{ .label = "valid_max", .devc = 's', .hq = 16, .hk = 2, .rows = 1, .d = 512, .n = 1048576, .min_keys = 1048576, .want = true },
    };
    for (gate_cases) |gc| {
        cur.at("gateTakes", gc.label, gc.n);
        try testing.expectEqual(gc.want, gateTakes(gc.devc, gc.hq, gc.hk, gc.rows, gc.d, gc.n, gc.min_keys));
    }

    const SwitchCase = struct { raw: ?[*:0]const u8, label: []const u8, want: bool };
    const switch_cases = [_]SwitchCase{
        .{ .raw = null, .label = "null", .want = true },
        .{ .raw = "", .label = "empty", .want = true },
        .{ .raw = "0", .label = "0", .want = false },
        .{ .raw = "1", .label = "1", .want = true },
        .{ .raw = " 0", .label = "space_0", .want = true },
        .{ .raw = "0 ", .label = "0_space", .want = true },
        .{ .raw = "false", .label = "false", .want = true },
        .{ .raw = "00", .label = "00", .want = true },
    };
    for (switch_cases) |sc| {
        cur.at("switchOnFrom", sc.label, 0);
        try testing.expectEqual(sc.want, switchOnFrom(sc.raw));
    }

    const MinKeysCase = struct { raw: ?[*:0]const u8, label: []const u8, value: c_int, refused: bool };
    const min_keys_cases = [_]MinKeysCase{
        .{ .raw = null, .label = "null", .value = 5120, .refused = false },
        .{ .raw = "1024", .label = "1024", .value = 1024, .refused = false },
        .{ .raw = "1023", .label = "1023", .value = 5120, .refused = true },
        .{ .raw = "4096", .label = "4096", .value = 4096, .refused = false },
        .{ .raw = "1048576", .label = "1048576", .value = 1048576, .refused = false },
        .{ .raw = "1048577", .label = "1048577", .value = 5120, .refused = true },
        .{ .raw = "", .label = "empty", .value = 5120, .refused = true },
        .{ .raw = "-4096", .label = "-4096", .value = 5120, .refused = true },
        .{ .raw = "+4096", .label = "+4096", .value = 5120, .refused = true },
        .{ .raw = "4096 ", .label = "4096_space", .value = 5120, .refused = true },
        .{ .raw = "0x1000", .label = "0x1000", .value = 5120, .refused = true },
        .{ .raw = "abc", .label = "abc", .value = 5120, .refused = true },
    };
    for (min_keys_cases) |mc| {
        cur.at("minKeysFrom", mc.label, mc.value);
        const got = minKeysFrom(mc.raw);
        try testing.expectEqual(mc.value, got.value);
        try testing.expectEqual(mc.refused, got.refused);
    }
}

test "decode-attn-onerow gate edge: gateTakes and the switch and min_keys parsers on the closed table" {
    var cur: TestCursor = .{};
    runGateEdgeTest(&cur) catch |e| {
        std.debug.print("[decode-attn-onerow] gate edge failed step={s} kind={s} keys={d} err={s}\n", .{ cur.step, cur.kind, cur.keys, @errorName(e) });
        return e;
    };
}

test "decode-attn-onerow default gate: the served shape is taken from 5120 keys" {
    const testing = std.testing;
    const mk = minKeysFrom(null);
    try testing.expect(!mk.refused);
    try testing.expectEqual(@as(c_int, 5120), DEFAULT_MIN_KEYS);
    try testing.expectEqual(DEFAULT_MIN_KEYS, mk.value);

    try testing.expect(!gateTakes('s', 16, 2, 1, 512, 4096, mk.value));
    try testing.expect(!gateTakes('s', 16, 2, 1, 512, 4097, mk.value));
    try testing.expect(!gateTakes('s', 16, 2, 1, 512, 5119, mk.value));
    try testing.expect(gateTakes('s', 16, 2, 1, 512, 5120, mk.value));
    try testing.expect(gateTakes('s', 16, 2, 1, 512, 5121, mk.value));
    try testing.expect(gateTakes('s', 16, 2, 1, 512, 16384, mk.value));
}

// 3. Source pin test (host only)

fn runSourcePinTest(cur: *TestCursor) !void {
    const testing = std.testing;
    const src = @embedFile("decode_attn_onerow_served.zig");
    cur.at("pin_switch_getenv", "LESTO_DECODE_ATTN_ONEROW", 0);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "std.c.getenv(\"LESTO_DECODE_ATTN_ONEROW\")"));
    cur.at("pin_switch_line", "LESTO_DECODE_ATTN_ONEROW", 0);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "\n    env_on = switchOnFrom(std.c.getenv(\"LESTO_DECODE_ATTN_ONEROW\"));\n"));
    cur.at("pin_min_keys_getenv", "LESTO_DECODE_ATTN_ONEROW_MIN_KEYS", 0);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "std.c.getenv(\"LESTO_DECODE_ATTN_ONEROW_MIN_KEYS\")"));
    cur.at("pin_min_keys_line", "LESTO_DECODE_ATTN_ONEROW_MIN_KEYS", 0);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "\n    env_min_keys = minKeysFrom(std.c.getenv(\"LESTO_DECODE_ATTN_ONEROW_MIN_KEYS\"));\n"));
}

test "decode-attn-onerow source pin: each switch is read exactly once through its parser" {
    var cur: TestCursor = .{};
    runSourcePinTest(&cur) catch |e| {
        std.debug.print("[decode-attn-onerow] source pin failed step={s} kind={s} keys={d} err={s}\n", .{ cur.step, cur.kind, cur.keys, @errorName(e) });
        return e;
    };
}

// 4. Served ubench

const UB_WARM = 1;
const UB_BATCHES = 5;
const UB_SMALL = 4;
const UB_LARGE = 20;
const UB_UNITS: u64 = (UB_WARM + UB_BATCHES) * (UB_SMALL + UB_LARGE);

const UbArm = enum { mlx, served };

const UbCell = struct {
    tag: []const u8,
    keys: c_int,
};

const UB_CELLS = [_]UbCell{
    .{ .tag = "1024", .keys = 1024 },
    .{ .tag = "4095", .keys = 4095 },
    .{ .tag = "4096", .keys = 4096 },
    .{ .tag = "8192", .keys = 8192 },
    .{ .tag = "8193", .keys = 8193 },
    .{ .tag = "12288", .keys = 12288 },
    .{ .tag = "15001", .keys = 15001 },
    .{ .tag = "16384", .keys = 16384 },
};

const UbVar = struct {
    name: []const u8,
    arm: UbArm,
    keys: c_int,
    cell_idx: usize,
};

const UB_VARS: [UB_CELLS.len * 2]UbVar = blk: {
    @setEvalBranchQuota(200_000);
    var arr: [UB_CELLS.len * 2]UbVar = undefined;
    for (UB_CELLS, 0..) |cell, ci| {
        arr[ci * 2 + 0] = .{
            .name = std.fmt.comptimePrint("{s}_mlx", .{cell.tag}),
            .arm = .mlx,
            .keys = cell.keys,
            .cell_idx = ci,
        };
        arr[ci * 2 + 1] = .{
            .name = std.fmt.comptimePrint("{s}_served", .{cell.tag}),
            .arm = .served,
            .keys = cell.keys,
            .cell_idx = ci,
        };
    }
    break :blk arr;
};

const UbBench = struct {
    q0: mlx.mlx_array,
    ks: []mlx.mlx_array,
};

var ub_rot: usize = 0;

fn parseServedRounds(raw: ?[*:0]const u8) !usize {
    const p = raw orelse return 6;
    const s = std.mem.span(p);
    if (s.len == 0) return error.TestBadServedRounds;
    for (s) |c| {
        if (c < '0' or c > '9') return error.TestBadServedRounds;
    }
    const n = std.fmt.parseInt(usize, s, 10) catch return error.TestBadServedRounds;
    if (n < 1 or n > MAX_ROUNDS) return error.TestBadServedRounds;
    return n;
}

/// Copies of a K/V view so K alone totals at least 64 MB when timing (2..MAX_COPIES),
/// or 1 copy for the setup check.
fn copiesFor(kl: c_int, timing: bool) usize {
    if (!timing) return 1;
    const bytes: f64 = @as(f64, @floatFromInt(HK)) * @as(f64, @floatFromInt(kl)) * @as(f64, @floatFromInt(HD)) * 2.0;
    return std.math.clamp(@as(usize, @intFromFloat(@ceil(64e6 / bytes))), 2, MAX_COPIES);
}

fn firstElem(a: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    const start = [_]c_int{ 0, 0, 0, 0 };
    const stop = [_]c_int{ 1, 1, 1, 1 };
    const step = [_]c_int{ 1, 1, 1, 1 };
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_slice(&e, a, &start, sh.len, &stop, sh.len, &step, sh.len, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, e, .bfloat16, s));
    return out;
}

/// q0 + 0 * firstElem(y): makes the next unit wait on `y` without changing q0.
fn chainNext(q0: mlx.mlx_array, y: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const e = try firstElem(y, s);
    defer _ = mlx.mlx_array_free(e);
    const zf = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zf);
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, zf, .bfloat16, s));
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_multiply(&z, e, zero, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, q0, z, s));
    return out;
}

/// Wall ns of one dependent chain of `calls` units (`arm` null: chain ops alone).
fn ubBatch(b: *const UbBench, arm: ?UbArm, calls: usize, s: mlx.mlx_stream) !u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const sw = io_util.Stopwatch.init(io);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_set(&x, b.q0));
    for (0..calls) |_| {
        const a = arm orelse {
            const nx = try chainNext(b.q0, x, s);
            _ = mlx.mlx_array_free(x);
            x = nx;
            continue;
        };
        const c = ub_rot;
        ub_rot +%= 1;
        const kv = b.ks[c % b.ks.len];
        const y = switch (a) {
            .mlx => try mlxSdpaRef(s, x, kv, kv, 1.0),
            .served => try servedCall(s, x, kv, kv, 1.0),
        };
        defer _ = mlx.mlx_array_free(y);
        const nx = try chainNext(b.q0, y, s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    try evalAll(&[_]mlx.mlx_array{x});
    return sw.read();
}

fn medianNs(b: *const UbBench, arm: ?UbArm, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [UB_BATCHES]u64 = undefined;
    for (0..UB_WARM + UB_BATCHES) |i| {
        const v = try ubBatch(b, arm, calls, s);
        if (i >= UB_WARM) t[i - UB_WARM] = v;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[UB_BATCHES / 2]);
}

/// Marginal us per call: slope between UB_SMALL and UB_LARGE cancels fixed eval cost.
fn marginalUs(b: *const UbBench, arm: ?UbArm, s: mlx.mlx_stream) !f64 {
    const small = try medianNs(b, arm, UB_SMALL, s);
    const large = try medianNs(b, arm, UB_LARGE, s);
    return (large - small) / @as(f64, UB_LARGE - UB_SMALL) / 1000.0;
}

fn runServedUbench(cur: *TestCursor) !void {
    cur.at("check_gpu_backend", "-", 0);
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    cur.at("check_gpu_class", "-", 0);
    if (!try testGpuClassS()) return error.SkipZigTest;
    cur.at("check_routing_switch", "-", 0);
    if (mlxRoutingOverrideSet()) return error.TestRoutingSwitchSet;

    const timing = blk: {
        const g = std.c.getenv("ONEROW_SERVED_UBENCH") orelse break :blk false;
        break :blk std.mem.eql(u8, std.mem.span(g), "1");
    };
    cur.at("parse_rounds", "-", 0);
    const rounds: usize = if (timing) try parseServedRounds(std.c.getenv("ONEROW_SERVED_ROUNDS")) else 1;

    const prev_on = test_on;
    const prev_min = test_min_keys;
    defer {
        test_on = prev_on;
        test_min_keys = prev_min;
    }
    test_on = true;
    test_min_keys = DEFAULT_MIN_KEYS;

    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var prng = std.Random.DefaultPrng.init(0x0E1_5E4);
    const rnd = prng.random();

    var cell_ks: [UB_CELLS.len][MAX_COPIES]mlx.mlx_array = undefined;
    var cell_nk: [UB_CELLS.len]usize = @splat(0);
    var cell_q0: [UB_CELLS.len]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (0..UB_CELLS.len) |ci| {
        if (cell_q0[ci].ctx != null) _ = mlx.mlx_array_free(cell_q0[ci]);
        for (cell_ks[ci][0..cell_nk[ci]]) |a| _ = mlx.mlx_array_free(a);
    };

    var benches: [UB_CELLS.len]UbBench = undefined;
    var setup_failed: usize = 0;

    for (UB_CELLS, 0..) |cell, ci| {
        const n_copies = copiesFor(cell.keys, timing);
        cur.at("setup_kv", cell.tag, cell.keys);
        for (0..n_copies) |c| {
            cell_ks[ci][c] = try kvView(rnd, cell.keys, 0.05, HD, 0, -1, s);
            cell_nk[ci] += 1;
        }
        try evalAll(cell_ks[ci][0..cell_nk[ci]]);
        cur.at("setup_q", cell.tag, cell.keys);
        cell_q0[ci] = try qArray(rnd, false, s);
        try evalAll(&[_]mlx.mlx_array{cell_q0[ci]});
        benches[ci] = .{ .q0 = cell_q0[ci], .ks = cell_ks[ci][0..cell_nk[ci]] };

        const blocks = vr.decodeBlocks('s', GQA, cell.keys, 0);
        for ([_]usize{ ci * 2 + 0, ci * 2 + 1 }) |vi| {
            const v = UB_VARS[vi];
            std.debug.print("[onerow-served] variant name={s} arm={s} keys={d} copies={d} blocks={d}\n", .{ v.name, @tagName(v.arm), v.keys, n_copies, blocks });
        }

        // Setup check for this cell: both arms once, exact route and bit identity.
        cur.at("setup_mlx", cell.tag, cell.keys);
        const tk_m0 = taken;
        const dc_m0 = declined;
        const mlx_out = try mlxSdpaRef(s, cell_q0[ci], cell_ks[ci][0], cell_ks[ci][0], 1.0);
        defer _ = mlx.mlx_array_free(mlx_out);
        if (taken != tk_m0 or declined != dc_m0) {
            setup_failed += 1;
            std.debug.print("[decode-attn-onerow] setup mlx arm touched counters cell={s} taken={d} declined={d}\n", .{ cell.tag, taken - tk_m0, declined - dc_m0 });
        }

        cur.at("setup_served", cell.tag, cell.keys);
        const tk_s0 = taken;
        const dc_s0 = declined;
        const srv_out = try servedCall(s, cell_q0[ci], cell_ks[ci][0], cell_ks[ci][0], 1.0);
        defer _ = mlx.mlx_array_free(srv_out);
        const tk_s = taken - tk_s0;
        const dc_s = declined - dc_s0;
        const route_ok = if (cell.keys >= DEFAULT_MIN_KEYS) (tk_s == 1 and dc_s == 0) else (tk_s == 0 and dc_s == 1);
        if (!route_ok) {
            setup_failed += 1;
            std.debug.print("[decode-attn-onerow] setup served route mismatch cell={s} keys={d} taken={d} declined={d}\n", .{ cell.tag, cell.keys, tk_s, dc_s });
        }

        cur.at("setup_identity", cell.tag, cell.keys);
        var check_tally = bit_identity.Bf16Tally{};
        try check_tally.add(srv_out, mlx_out, s);
        if (check_tally.elements_differing != 0) {
            setup_failed += 1;
            std.debug.print("[decode-attn-onerow] setup bit mismatch cell={s} keys={d} differing={d}\n", .{ cell.tag, cell.keys, check_tally.elements_differing });
        }
    }

    cur.at("setup_verify", "-", 0);
    if (setup_failed != 0) return error.TestOnerowServedSetupFailed;
    if (!timing) {
        std.debug.print("[onerow-served] setup check passed variants={d}\n", .{UB_VARS.len});
        return;
    }

    std.debug.print("[onerow-served] start rounds={d} variants={d} units={d} unit=us_marginal_wall\n", .{ rounds, UB_VARS.len, UB_UNITS });
    var checks_failed: usize = 0;
    for (0..rounds) |round| {
        for (0..UB_VARS.len) |j| {
            const idx = if (round % 2 == 0) j else UB_VARS.len - 1 - j;
            const v = UB_VARS[idx];
            const b = &benches[v.cell_idx];
            const t0 = io_util.nowMs(io);
            cur.at("time_chain", v.name, v.keys);
            const chain_us = try marginalUs(b, null, s);
            const tk0 = taken;
            const dc0 = declined;
            cur.at("time_arm", v.name, v.keys);
            const us = try marginalUs(b, v.arm, s) - chain_us;
            const t1 = io_util.nowMs(io);
            const tk = taken - tk0;
            const dc = declined - dc0;
            const ok = switch (v.arm) {
                .mlx => tk == 0 and dc == 0,
                .served => if (v.keys >= DEFAULT_MIN_KEYS) (tk == UB_UNITS and dc == 0) else (tk == 0 and dc == UB_UNITS),
            };
            if (!ok) checks_failed += 1;
            std.debug.print("[onerow-served] rec round={d} var={s} t0_ms={d} t1_ms={d} us={d:.3} chain_us={d:.3} taken={d} declined={d} ok={}\n", .{ round, v.name, t0, t1, us, chain_us, tk, dc, ok });
        }
    }
    std.debug.print("[onerow-served] done rounds={d} checks_failed={d}\n", .{ rounds, checks_failed });
    cur.at("done_check", "-", 0);
    try std.testing.expectEqual(@as(usize, 0), checks_failed);
}

test "decode-attn-onerow served ubench: whole one-row global attention, mlx against served (ONEROW_SERVED_UBENCH=1 times; otherwise a setup check)" {
    var cur: TestCursor = .{};
    runServedUbench(&cur) catch |e| {
        if (e != error.SkipZigTest) {
            std.debug.print("[decode-attn-onerow] served ubench failed step={s} kind={s} keys={d} err={s}\n", .{ cur.step, cur.kind, cur.keys, @errorName(e) });
        }
        return e;
    };
}
