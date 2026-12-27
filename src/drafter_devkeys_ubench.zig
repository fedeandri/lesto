//! Drafter device-key-count attention probes, identity checks and timing ubench:
//! checks `decode_attn_onerow_served.sdpaDeviceKeys` and `drafter_ahead.slidingKeepMask`
//! against today's one-row drafter attention calls on Gemma 4 26B-A4B's shapes.
const std = @import("std");
const mlx = @import("mlx.zig");
const onerow = @import("decode_attn_onerow_served.zig");
const ahead = @import("drafter_ahead.zig");
const bit_identity = @import("bit_identity.zig");
const io_util = @import("io_util.zig");

const HQ: c_int = 16;
const HK_GLOBAL: c_int = 2;
const HD_GLOBAL: c_int = 512;
const HK_SLIDING: c_int = 8;
const HD_SLIDING: c_int = 256;
const SLIDING_WINDOW: c_int = 1024;
const DEFAULT_MIN_KEYS: c_int = 4096;
const EXTRA: c_int = 2;
const KEY0: c_int = 5;
const PAD: c_int = 37;
const MAX_COPIES: usize = 48;
const DEFAULT_ROUNDS: usize = 24;
const MAX_ROUNDS: usize = 128;
const WARMUP_MS: i64 = 2000;

const UB_WARM = 1;
const UB_BATCHES = 5;
const UB_SMALL = 4;
const UB_LARGE = 20;
const UB_UNITS: u64 = (UB_WARM + UB_BATCHES) * (UB_SMALL + UB_LARGE);

const Probe = struct {
    n_lo: c_int,
    expected: bool,
};

const PROBES = [_]Probe{
    .{ .n_lo = 1022, .expected = false },
    .{ .n_lo = 1024, .expected = false },
    .{ .n_lo = 1025, .expected = true },
    .{ .n_lo = 8190, .expected = true },
    .{ .n_lo = 8191, .expected = false },
    .{ .n_lo = 32766, .expected = true },
    .{ .n_lo = 32767, .expected = false },
};

const GlobalCell = struct {
    tag: []const u8,
    n_lo: c_int,
};

const GLOBAL_CELLS = [_]GlobalCell{
    .{ .tag = "g2046", .n_lo = 2046 },
    .{ .tag = "g8188", .n_lo = 8188 },
    .{ .tag = "g16380", .n_lo = 16380 },
};

const VarKind = enum {
    g_today,
    g_devkeys,
    g_step_today,
    g_step_dev,
    s_today,
    s_devmask,
};

const Variant = struct {
    name: []const u8,
    kind: VarKind,
    g_idx: usize,
    n_lo: c_int,
};

const VARS = [_]Variant{
    .{ .name = "g2046_today", .kind = .g_today, .g_idx = 0, .n_lo = 2046 },
    .{ .name = "g2046_devkeys", .kind = .g_devkeys, .g_idx = 0, .n_lo = 2046 },
    .{ .name = "g2046_step_today", .kind = .g_step_today, .g_idx = 0, .n_lo = 2046 },
    .{ .name = "g2046_step_dev", .kind = .g_step_dev, .g_idx = 0, .n_lo = 2046 },
    .{ .name = "g8188_today", .kind = .g_today, .g_idx = 1, .n_lo = 8188 },
    .{ .name = "g8188_devkeys", .kind = .g_devkeys, .g_idx = 1, .n_lo = 8188 },
    .{ .name = "g8188_step_today", .kind = .g_step_today, .g_idx = 1, .n_lo = 8188 },
    .{ .name = "g8188_step_dev", .kind = .g_step_dev, .g_idx = 1, .n_lo = 8188 },
    .{ .name = "g16380_today", .kind = .g_today, .g_idx = 2, .n_lo = 16380 },
    .{ .name = "g16380_devkeys", .kind = .g_devkeys, .g_idx = 2, .n_lo = 16380 },
    .{ .name = "g16380_step_today", .kind = .g_step_today, .g_idx = 2, .n_lo = 16380 },
    .{ .name = "g16380_step_dev", .kind = .g_step_dev, .g_idx = 2, .n_lo = 16380 },
    .{ .name = "s1024_today", .kind = .s_today, .g_idx = 0, .n_lo = SLIDING_WINDOW },
    .{ .name = "s1024_devmask", .kind = .s_devmask, .g_idx = 0, .n_lo = SLIDING_WINDOW },
};

const Cursor = struct {
    step: []const u8 = "init",
    name: []const u8 = "-",
    n_lo: c_int = 0,
    a: c_int = 0,

    fn at(self: *Cursor, step: []const u8, name: []const u8, n_lo: c_int, a: c_int) void {
        self.step = step;
        self.name = name;
        self.n_lo = n_lo;
        self.a = a;
    }
};

fn gpuArch(buf: []u8) ?[]const u8 {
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

fn gpuClassS() !bool {
    var buf: [128]u8 = undefined;
    const arch = gpuArch(&buf) orelse return error.TestArchitectureLookupFailed;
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

/// A [1, hk, kl, hd] strided view starting at key KEY0 of a [1, hk, kl + PAD, hd] buffer.
fn kvView(rnd: std.Random, hk: c_int, kl: c_int, hd: c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const buf = try randBf16(rnd, &[_]c_int{ 1, hk, kl + PAD, hd }, scale, s);
    defer _ = mlx.mlx_array_free(buf);
    const start = [_]c_int{ 0, 0, KEY0, 0 };
    const stop = [_]c_int{ 1, hk, KEY0 + kl, hd };
    const step = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, buf, &start, 4, &stop, 4, &step, 4, s));
    return out;
}

fn sliceRows(a: mlx.mlx_array, row_start: c_int, row_stop: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    const start = [_]c_int{ 0, 0, row_start, 0 };
    const stop = [_]c_int{ sh[0], sh[1], row_stop, sh[3] };
    const step = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, a, &start, 4, &stop, 4, &step, 4, s));
    return out;
}

/// q [1, HQ, 1, hd] as the transposed view of [1, 1, HQ, hd], as the drafter feeds it.
fn qArray(rnd: std.Random, hd: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const b = try randBf16(rnd, &[_]c_int{ 1, 1, HQ, hd }, 1.0, s);
    defer _ = mlx.mlx_array_free(b);
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_transpose_axes(&out, b, &perm, 4, s));
    return out;
}

fn makeDeviceA(val: i32) mlx.mlx_array {
    const v: i32 = val;
    const one = [_]c_int{1};
    return mlx.mlx_array_new_data(&v, &one, 1, .int32);
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

fn sdpaNoMask(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array) !mlx.mlx_array {
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k, v, 1.0, "", none, .{ .ctx = null }, false, s));
    return out;
}

fn sdpaMasked(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, mask: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k, v, 1.0, "array", mask, .{ .ctx = null }, false, s));
    return out;
}

fn servedCall(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array) !mlx.mlx_array {
    if (try onerow.sdpa(s, q, k, v, 1.0, &gpuArch)) |out| return out;
    return sdpaNoMask(s, q, k, v);
}

fn routeOk(v: Variant, min_keys: c_int, tk: u64, dc: u64, dkt: u64, dkd: u64, n: u64) bool {
    return switch (v.kind) {
        .g_today, .g_step_today => blk: {
            if (v.n_lo + 1 >= min_keys) break :blk tk == n and dc == 0 and dkt == 0 and dkd == 0;
            break :blk tk == 0 and dc == n and dkt == 0 and dkd == 0;
        },
        .g_devkeys, .g_step_dev => tk == 0 and dc == 0 and dkt == n and dkd == 0,
        .s_today, .s_devmask => tk == 0 and dc == 0 and dkt == 0 and dkd == 0,
    };
}

const GlobalBench = struct {
    cell: GlobalCell,
    q0: mlx.mlx_array = .{ .ctx = null },
    ks: [MAX_COPIES]mlx.mlx_array = undefined,
    k1: [MAX_COPIES]mlx.mlx_array = undefined,
    n: usize = 0,
    rot: usize = 0,

    fn deinit(b: *GlobalBench) void {
        for (0..b.n) |i| {
            _ = mlx.mlx_array_free(b.ks[i]);
            _ = mlx.mlx_array_free(b.k1[i]);
        }
        b.n = 0;
        if (b.q0.ctx != null) {
            _ = mlx.mlx_array_free(b.q0);
            b.q0 = .{ .ctx = null };
        }
    }
};

const SlidingBench = struct {
    q0: mlx.mlx_array = .{ .ctx = null },
    ks: [MAX_COPIES]mlx.mlx_array = undefined,
    vs: [MAX_COPIES]mlx.mlx_array = undefined,
    k1: [MAX_COPIES]mlx.mlx_array = undefined,
    v1: [MAX_COPIES]mlx.mlx_array = undefined,
    n: usize = 0,
    rot: usize = 0,

    fn deinit(b: *SlidingBench) void {
        for (0..b.n) |i| {
            _ = mlx.mlx_array_free(b.ks[i]);
            _ = mlx.mlx_array_free(b.vs[i]);
            _ = mlx.mlx_array_free(b.k1[i]);
            _ = mlx.mlx_array_free(b.v1[i]);
        }
        b.n = 0;
        if (b.q0.ctx != null) {
            _ = mlx.mlx_array_free(b.q0);
            b.q0 = .{ .ctx = null };
        }
    }
};

const Ctx = struct {
    globals: [GLOBAL_CELLS.len]GlobalBench = undefined,
    g_made: usize = 0,
    sliding: SlidingBench = .{},

    fn deinit(self: *Ctx) void {
        for (self.globals[0..self.g_made]) |*g| g.deinit();
        self.g_made = 0;
        self.sliding.deinit();
    }
};

fn copiesFor(hk: c_int, kl: c_int, hd: c_int, timing: bool, min_setup: usize) usize {
    if (!timing) return min_setup;
    const kb: f64 = @as(f64, @floatFromInt(hk)) * @as(f64, @floatFromInt(kl)) * @as(f64, @floatFromInt(hd)) * 2.0;
    return std.math.clamp(@as(usize, @intFromFloat(@ceil(64e6 / kb))), @max(@as(usize, 2), min_setup), MAX_COPIES);
}

fn setupGlobalBench(b: *GlobalBench, rnd: std.Random, timing: bool, s: mlx.mlx_stream) !void {
    const kl_long = b.cell.n_lo + EXTRA;
    const nc = copiesFor(HK_GLOBAL, kl_long, HD_GLOBAL, timing, 1);
    for (0..nc) |i| {
        const k = try kvView(rnd, HK_GLOBAL, kl_long, HD_GLOBAL, 0.1, s);
        errdefer _ = mlx.mlx_array_free(k);
        const k_one = try sliceRows(k, 0, b.cell.n_lo + 1, s);
        b.ks[i] = k;
        b.k1[i] = k_one;
        b.n = i + 1;
    }
    b.q0 = try qArray(rnd, HD_GLOBAL, s);
    var all: [2 * MAX_COPIES + 1]mlx.mlx_array = undefined;
    var na: usize = 0;
    for (0..b.n) |i| {
        all[na] = b.ks[i];
        all[na + 1] = b.k1[i];
        na += 2;
    }
    all[na] = b.q0;
    na += 1;
    try evalAll(all[0..na]);
}

fn setupSlidingBench(b: *SlidingBench, rnd: std.Random, timing: bool, s: mlx.mlx_stream) !void {
    const kl_long = SLIDING_WINDOW + EXTRA;
    const nc = copiesFor(HK_SLIDING, kl_long, HD_SLIDING, timing, 3);
    for (0..nc) |i| {
        const k = try kvView(rnd, HK_SLIDING, kl_long, HD_SLIDING, 0.1, s);
        errdefer _ = mlx.mlx_array_free(k);
        const v = try kvView(rnd, HK_SLIDING, kl_long, HD_SLIDING, 1.0, s);
        errdefer _ = mlx.mlx_array_free(v);
        const k_one = try sliceRows(k, 1, 1 + SLIDING_WINDOW, s);
        errdefer _ = mlx.mlx_array_free(k_one);
        const v_one = try sliceRows(v, 1, 1 + SLIDING_WINDOW, s);
        b.ks[i] = k;
        b.vs[i] = v;
        b.k1[i] = k_one;
        b.v1[i] = v_one;
        b.n = i + 1;
    }
    b.q0 = try qArray(rnd, HD_SLIDING, s);
    var all: [4 * MAX_COPIES + 1]mlx.mlx_array = undefined;
    var na: usize = 0;
    for (0..b.n) |i| {
        all[na] = b.ks[i];
        all[na + 1] = b.vs[i];
        all[na + 2] = b.k1[i];
        all[na + 3] = b.v1[i];
        na += 4;
    }
    all[na] = b.q0;
    na += 1;
    try evalAll(all[0..na]);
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

/// q0 + 0 * first element of y: the next unit waits on y without changing q0.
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

fn chainStartQ(ctx: *const Ctx, v: Variant) mlx.mlx_array {
    return switch (v.kind) {
        .g_today, .g_devkeys => ctx.globals[v.g_idx].q0,
        .g_step_today, .g_step_dev, .s_today, .s_devmask => ctx.sliding.q0,
    };
}

/// Advances one unit in the dependent chain (`run_ops` false runs the chain ops alone).
fn chainStep(ctx: *Ctx, v: Variant, x: mlx.mlx_array, run_ops: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    switch (v.kind) {
        .g_today => {
            const gb = &ctx.globals[v.g_idx];
            if (!run_ops) return chainNext(gb.q0, x, s);
            const gi = gb.rot;
            gb.rot = (gi + 1) % gb.n;
            const y = try servedCall(s, x, gb.k1[gi], gb.k1[gi]);
            defer _ = mlx.mlx_array_free(y);
            return chainNext(gb.q0, y, s);
        },
        .g_devkeys => {
            const gb = &ctx.globals[v.g_idx];
            if (!run_ops) return chainNext(gb.q0, x, s);
            const gi = gb.rot;
            gb.rot = (gi + 1) % gb.n;
            const a_dev = makeDeviceA(1);
            defer _ = mlx.mlx_array_free(a_dev);
            const y = (try onerow.sdpaDeviceKeys(s, x, gb.ks[gi], gb.ks[gi], 1.0, &gpuArch, gb.cell.n_lo, a_dev)) orelse return error.TestUnexpectedDecline;
            defer _ = mlx.mlx_array_free(y);
            return chainNext(gb.q0, y, s);
        },
        .s_today => {
            const sb = &ctx.sliding;
            if (!run_ops) return chainNext(sb.q0, x, s);
            const si = sb.rot;
            sb.rot = (si + 1) % sb.n;
            const y = try sdpaNoMask(s, x, sb.k1[si], sb.v1[si]);
            defer _ = mlx.mlx_array_free(y);
            return chainNext(sb.q0, y, s);
        },
        .s_devmask => {
            const sb = &ctx.sliding;
            if (!run_ops) return chainNext(sb.q0, x, s);
            const si = sb.rot;
            sb.rot = (si + 1) % sb.n;
            const a_dev = makeDeviceA(1);
            defer _ = mlx.mlx_array_free(a_dev);
            const mask = try ahead.slidingKeepMask(s, a_dev, SLIDING_WINDOW);
            defer _ = mlx.mlx_array_free(mask);
            const y = try sdpaMasked(s, x, sb.ks[si], sb.vs[si], mask);
            defer _ = mlx.mlx_array_free(y);
            return chainNext(sb.q0, y, s);
        },
        .g_step_today => {
            const gb = &ctx.globals[v.g_idx];
            const sb = &ctx.sliding;
            if (!run_ops) {
                const qs1 = try chainNext(sb.q0, x, s);
                defer _ = mlx.mlx_array_free(qs1);
                const qs2 = try chainNext(sb.q0, qs1, s);
                defer _ = mlx.mlx_array_free(qs2);
                const qg = try chainNext(gb.q0, qs2, s);
                defer _ = mlx.mlx_array_free(qg);
                return chainNext(sb.q0, qg, s);
            }
            const gi = gb.rot;
            gb.rot = (gi + 1) % gb.n;
            const s0 = sb.rot;
            const s1 = (s0 + 1) % sb.n;
            const s2 = (s0 + 2) % sb.n;
            sb.rot = (s0 + 3) % sb.n;
            const ys0 = try sdpaNoMask(s, x, sb.k1[s0], sb.v1[s0]);
            defer _ = mlx.mlx_array_free(ys0);
            const qs1 = try chainNext(sb.q0, ys0, s);
            defer _ = mlx.mlx_array_free(qs1);
            const ys1 = try sdpaNoMask(s, qs1, sb.k1[s1], sb.v1[s1]);
            defer _ = mlx.mlx_array_free(ys1);
            const qs2 = try chainNext(sb.q0, ys1, s);
            defer _ = mlx.mlx_array_free(qs2);
            const ys2 = try sdpaNoMask(s, qs2, sb.k1[s2], sb.v1[s2]);
            defer _ = mlx.mlx_array_free(ys2);
            const qg = try chainNext(gb.q0, ys2, s);
            defer _ = mlx.mlx_array_free(qg);
            const yg = try servedCall(s, qg, gb.k1[gi], gb.k1[gi]);
            defer _ = mlx.mlx_array_free(yg);
            return chainNext(sb.q0, yg, s);
        },
        .g_step_dev => {
            const gb = &ctx.globals[v.g_idx];
            const sb = &ctx.sliding;
            if (!run_ops) {
                const qs1 = try chainNext(sb.q0, x, s);
                defer _ = mlx.mlx_array_free(qs1);
                const qs2 = try chainNext(sb.q0, qs1, s);
                defer _ = mlx.mlx_array_free(qs2);
                const qg = try chainNext(gb.q0, qs2, s);
                defer _ = mlx.mlx_array_free(qg);
                return chainNext(sb.q0, qg, s);
            }
            const gi = gb.rot;
            gb.rot = (gi + 1) % gb.n;
            const s0 = sb.rot;
            const s1 = (s0 + 1) % sb.n;
            const s2 = (s0 + 2) % sb.n;
            sb.rot = (s0 + 3) % sb.n;
            const a_dev = makeDeviceA(1);
            defer _ = mlx.mlx_array_free(a_dev);
            const mask = try ahead.slidingKeepMask(s, a_dev, SLIDING_WINDOW);
            defer _ = mlx.mlx_array_free(mask);
            const ys0 = try sdpaMasked(s, x, sb.ks[s0], sb.vs[s0], mask);
            defer _ = mlx.mlx_array_free(ys0);
            const qs1 = try chainNext(sb.q0, ys0, s);
            defer _ = mlx.mlx_array_free(qs1);
            const ys1 = try sdpaMasked(s, qs1, sb.ks[s1], sb.vs[s1], mask);
            defer _ = mlx.mlx_array_free(ys1);
            const qs2 = try chainNext(sb.q0, ys1, s);
            defer _ = mlx.mlx_array_free(qs2);
            const ys2 = try sdpaMasked(s, qs2, sb.ks[s2], sb.vs[s2], mask);
            defer _ = mlx.mlx_array_free(ys2);
            const qg = try chainNext(gb.q0, ys2, s);
            defer _ = mlx.mlx_array_free(qg);
            const yg = (try onerow.sdpaDeviceKeys(s, qg, gb.ks[gi], gb.ks[gi], 1.0, &gpuArch, gb.cell.n_lo, a_dev)) orelse return error.TestUnexpectedDecline;
            defer _ = mlx.mlx_array_free(yg);
            return chainNext(sb.q0, yg, s);
        },
    }
}

/// Wall ns of one dependent chain of `calls` units (`run_ops` false: the chain ops alone).
fn batchNs(ctx: *Ctx, v: Variant, run_ops: bool, calls: usize, s: mlx.mlx_stream) !u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const sw = io_util.Stopwatch.init(io);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_set(&x, chainStartQ(ctx, v)));
    for (0..calls) |_| {
        const nx = try chainStep(ctx, v, x, run_ops, s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    try evalAll(&[_]mlx.mlx_array{x});
    return sw.read();
}

fn medianNs(ctx: *Ctx, v: Variant, run_ops: bool, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [UB_BATCHES]u64 = undefined;
    for (0..UB_WARM + UB_BATCHES) |i| {
        const val = try batchNs(ctx, v, run_ops, calls, s);
        if (i >= UB_WARM) t[i - UB_WARM] = val;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[UB_BATCHES / 2]);
}

/// Marginal us per unit: slope between UB_SMALL and UB_LARGE cancels the fixed eval cost.
fn marginalUs(ctx: *Ctx, v: Variant, run_ops: bool, s: mlx.mlx_stream) !f64 {
    const small = try medianNs(ctx, v, run_ops, UB_SMALL, s);
    const large = try medianNs(ctx, v, run_ops, UB_LARGE, s);
    return (large - small) / @as(f64, UB_LARGE - UB_SMALL) / 1000.0;
}

fn parseMinKeys(raw: ?[*:0]const u8) !c_int {
    const p = raw orelse return DEFAULT_MIN_KEYS;
    if (!std.mem.eql(u8, std.mem.span(p), "1024")) return error.TestBadMinKeys;
    return 1024;
}

fn parseRounds(raw: ?[*:0]const u8) !usize {
    const p = raw orelse return DEFAULT_ROUNDS;
    const str = std.mem.span(p);
    if (str.len == 0) return error.TestBadRounds;
    for (str) |ch| {
        if (ch < '0' or ch > '9') return error.TestBadRounds;
    }
    const n = std.fmt.parseInt(usize, str, 10) catch return error.TestBadRounds;
    if (n < 1 or n > MAX_ROUNDS) return error.TestBadRounds;
    return n;
}

fn runProbes(cur: *Cursor, rnd: std.Random, s: mlx.mlx_stream) !usize {
    const max_kl: c_int = PROBES[PROBES.len - 1].n_lo + EXTRA;
    cur.at("probe_setup", "-", max_kl, 0);
    const buf = try randBf16(rnd, &[_]c_int{ 1, HK_GLOBAL, max_kl + PAD, HD_GLOBAL }, 0.1, s);
    defer _ = mlx.mlx_array_free(buf);
    const q = try qArray(rnd, HD_GLOBAL, s);
    defer _ = mlx.mlx_array_free(q);
    const a0 = makeDeviceA(0);
    defer _ = mlx.mlx_array_free(a0);
    try evalAll(&[_]mlx.mlx_array{ buf, q, a0 });

    var failed: usize = 0;
    for (PROBES) |p| {
        cur.at("probe", "probe", p.n_lo, 0);
        const kl = p.n_lo + EXTRA;
        const kv = try sliceRows(buf, KEY0, KEY0 + kl, s);
        defer _ = mlx.mlx_array_free(kv);
        const out_opt = try onerow.sdpaDeviceKeys(s, q, kv, kv, 1.0, &gpuArch, p.n_lo, a0);
        const got_taken = out_opt != null;
        if (out_opt) |out| {
            defer _ = mlx.mlx_array_free(out);
            try evalAll(&[_]mlx.mlx_array{out});
        }
        const ok = got_taken == p.expected;
        if (!ok) failed += 1;
        std.debug.print("[drafter-devkeys] probe n_lo={d} taken={} expected={} ok={}\n", .{ p.n_lo, got_taken, p.expected, ok });
    }
    return failed;
}

fn printIdent(cell: []const u8, a_val: c_int, tally: bit_identity.Bf16Tally) void {
    std.debug.print("[drafter-devkeys] ident cell={s} a={d} elements={d} elements_differing={d}\n", .{ cell, a_val, tally.elements, tally.elements_differing });
}

fn runIdentity(cur: *Cursor, ctx: *const Ctx, s: mlx.mlx_stream) !void {
    for (GLOBAL_CELLS, 0..) |cell, ci| {
        const gb = &ctx.globals[ci];
        for ([_]c_int{ 0, 1, 2 }) |a_val| {
            cur.at("ident_global", cell.tag, cell.n_lo, a_val);
            const a_dev = if (a_val == 0) mlx.mlx_array_new_int(0) else makeDeviceA(@intCast(a_val));
            defer _ = mlx.mlx_array_free(a_dev);
            const got = (try onerow.sdpaDeviceKeys(s, gb.q0, gb.ks[0], gb.ks[0], 1.0, &gpuArch, cell.n_lo, a_dev)) orelse return error.TestUnexpectedDecline;
            defer _ = mlx.mlx_array_free(got);
            const k_ref = try sliceRows(gb.ks[0], 0, cell.n_lo + a_val, s);
            defer _ = mlx.mlx_array_free(k_ref);
            const ref = try servedCall(s, gb.q0, k_ref, k_ref);
            defer _ = mlx.mlx_array_free(ref);
            var tally = bit_identity.Bf16Tally{};
            try tally.add(got, ref, s);
            printIdent(cell.tag, a_val, tally);
        }
    }

    const sb = &ctx.sliding;
    for ([_]c_int{ 0, 1, 2 }) |a_val| {
        cur.at("ident_sliding", "s1024", SLIDING_WINDOW, a_val);
        const a_dev = if (a_val == 0) mlx.mlx_array_new_int(0) else makeDeviceA(@intCast(a_val));
        defer _ = mlx.mlx_array_free(a_dev);
        const mask = try ahead.slidingKeepMask(s, a_dev, SLIDING_WINDOW);
        defer _ = mlx.mlx_array_free(mask);
        const got = try sdpaMasked(s, sb.q0, sb.ks[0], sb.vs[0], mask);
        defer _ = mlx.mlx_array_free(got);
        const k_ref = try sliceRows(sb.ks[0], a_val, a_val + SLIDING_WINDOW, s);
        defer _ = mlx.mlx_array_free(k_ref);
        const v_ref = try sliceRows(sb.vs[0], a_val, a_val + SLIDING_WINDOW, s);
        defer _ = mlx.mlx_array_free(v_ref);
        const ref = try sdpaNoMask(s, sb.q0, k_ref, v_ref);
        defer _ = mlx.mlx_array_free(ref);
        var tally = bit_identity.Bf16Tally{};
        try tally.add(got, ref, s);
        printIdent("s1024", a_val, tally);
    }
}

fn body(cur: *Cursor) !void {
    cur.at("parse_min_keys", "-", 0, 0);
    const min_keys = try parseMinKeys(std.c.getenv("DRAFTER_DEVKEYS_MIN_KEYS"));
    std.debug.print("[drafter-devkeys] min_keys={d}\n", .{min_keys});

    cur.at("check_gpu_backend", "-", 0, 0);
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    cur.at("check_gpu_class", "-", 0, 0);
    if (!try gpuClassS()) return error.SkipZigTest;
    cur.at("check_routing_switch", "-", 0, 0);
    if (std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null) return error.TestRoutingSwitchSet;

    const timing = blk: {
        const g = std.c.getenv("DRAFTER_DEVKEYS_UBENCH") orelse break :blk false;
        break :blk std.mem.eql(u8, std.mem.span(g), "1");
    };
    cur.at("parse_rounds", "-", 0, 0);
    const rounds: usize = if (timing) try parseRounds(std.c.getenv("DRAFTER_DEVKEYS_ROUNDS")) else 1;

    onerow.test_on = true;
    onerow.test_min_keys = min_keys;
    defer {
        onerow.test_on = null;
        onerow.test_min_keys = null;
    }

    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var prng = std.Random.DefaultPrng.init(0xDAB1_D001);
    const rnd = prng.random();

    const probe_failed = try runProbes(cur, rnd, s);

    var ctx: Ctx = .{};
    defer ctx.deinit();

    for (GLOBAL_CELLS, 0..) |cell, ci| {
        cur.at("setup_global", cell.tag, cell.n_lo, 0);
        ctx.globals[ci] = .{ .cell = cell };
        ctx.g_made = ci + 1;
        try setupGlobalBench(&ctx.globals[ci], rnd, timing, s);
    }
    cur.at("setup_sliding", "s1024", SLIDING_WINDOW, 0);
    try setupSlidingBench(&ctx.sliding, rnd, timing, s);

    try runIdentity(cur, &ctx, s);

    var setup_failed: usize = 0;
    for (VARS) |v| {
        cur.at("setup_route", v.name, v.n_lo, 1);
        const tk0 = onerow.taken;
        const dc0 = onerow.declined;
        const dkt0 = onerow.dk_taken;
        const dkd0 = onerow.dk_declined;
        _ = try batchNs(&ctx, v, true, 1, s);
        const tk = onerow.taken - tk0;
        const dc = onerow.declined - dc0;
        const dkt = onerow.dk_taken - dkt0;
        const dkd = onerow.dk_declined - dkd0;
        const ok = routeOk(v, min_keys, tk, dc, dkt, dkd, 1);
        if (!ok) setup_failed += 1;
        std.debug.print("[drafter-devkeys] setup route var={s} taken={d} declined={d} dk_taken={d} dk_declined={d} ok={}\n", .{ v.name, tk, dc, dkt, dkd, ok });
    }

    cur.at("setup_verify", "-", 0, 0);
    if (probe_failed != 0 or setup_failed != 0) return error.TestDrafterDevkeysSetupFailed;
    std.debug.print("[drafter-devkeys] setup check passed variants={d}\n", .{VARS.len});
    if (!timing) return;

    const warm_t0 = io_util.nowMs(io);
    var warm_units: u64 = 0;
    while (true) {
        for (VARS) |v| {
            cur.at("warmup", v.name, v.n_lo, 1);
            _ = try batchNs(&ctx, v, true, 1, s);
            warm_units += 1;
        }
        if (io_util.nowMs(io) - warm_t0 >= WARMUP_MS) break;
    }
    const warm_ms = @max(@as(i64, 0), io_util.nowMs(io) - warm_t0);
    std.debug.print("[drafter-devkeys] warmup ms={d} units={d}\n", .{ warm_ms, warm_units });

    std.debug.print("[drafter-devkeys] start rounds={d} variants={d} units={d} unit=us_marginal_wall\n", .{ rounds, VARS.len, UB_UNITS });
    var checks_failed: usize = 0;
    for (0..rounds) |round| {
        for (0..VARS.len) |j| {
            const v = VARS[if (round % 2 == 0) j else VARS.len - 1 - j];
            const t0 = io_util.nowMs(io);
            cur.at("time_chain", v.name, v.n_lo, 1);
            const chain_us = try marginalUs(&ctx, v, false, s);
            const tk0 = onerow.taken;
            const dc0 = onerow.declined;
            const dkt0 = onerow.dk_taken;
            const dkd0 = onerow.dk_declined;
            cur.at("time_var", v.name, v.n_lo, 1);
            const us = try marginalUs(&ctx, v, true, s) - chain_us;
            const t1 = io_util.nowMs(io);
            const tk = onerow.taken - tk0;
            const dc = onerow.declined - dc0;
            const dkt = onerow.dk_taken - dkt0;
            const dkd = onerow.dk_declined - dkd0;
            const ok = routeOk(v, min_keys, tk, dc, dkt, dkd, UB_UNITS);
            if (!ok) checks_failed += 1;
            std.debug.print("[drafter-devkeys] rec round={d} var={s} t0_ms={d} t1_ms={d} us={d:.3} chain_us={d:.3} ok={}\n", .{ round, v.name, t0, t1, us, chain_us, ok });
        }
    }
    std.debug.print("[drafter-devkeys] done rounds={d} checks_failed={d}\n", .{ rounds, checks_failed });
    cur.at("done_check", "-", 0, 0);
    if (checks_failed != 0) return error.TestDrafterDevkeysChecksFailed;
}

test "drafter-devkeys ubench: one-row global sdpaDeviceKeys and slidingKeepMask against today (DRAFTER_DEVKEYS_UBENCH=1 times; otherwise probes, identity and setup)" {
    var cur: Cursor = .{};
    body(&cur) catch |e| {
        if (e != error.SkipZigTest) {
            std.debug.print("[drafter-devkeys] failed step={s} var={s} n_lo={d} a={d} err={s}\n", .{ cur.step, cur.name, cur.n_lo, cur.a, @errorName(e) });
        }
        return e;
    };
}
